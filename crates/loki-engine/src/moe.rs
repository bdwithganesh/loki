//! Shared top-k MoE routing semantics (pure Rust; used by the CPU and GPU paths).
//!
//! Both backends obtain router logits (CPU matvec or GPU matvec + readback) and
//! apply the exact same post-processing: softmax over all experts, rank
//! descending with a deterministic tie-break on the lower expert index, keep
//! the top `top_k` experts, and renormalize their weights by their sum. The
//! GPU path additionally groups the selected `(token, expert)` pairs by expert
//! so a chunk only uploads/computes each touched expert once.

/// Softmax over `v` in place, using the max-subtraction trick.
///
/// Deterministic non-finite semantics (documented contract shared by CPU
/// attention and MoE routing):
/// * any NaN entry -> all zeros;
/// * otherwise any `+inf` entries share the full probability mass equally and
///   every finite/`-inf` entry becomes zero;
/// * otherwise if no finite maximum exists (empty or all `-inf`) -> all zeros;
/// * otherwise standard finite max-subtraction softmax (`-inf` contributes 0).
pub(crate) fn softmax_in_place(v: &mut [f32]) {
    if v.iter().any(|x| x.is_nan()) {
        v.fill(0.0);
        return;
    }
    let mut pos_inf = 0usize;
    let mut m = f32::NEG_INFINITY;
    for &x in v.iter() {
        if x == f32::INFINITY {
            pos_inf += 1;
        } else if x > m {
            m = x;
        }
    }
    if pos_inf > 0 {
        let w = 1.0 / pos_inf as f32;
        for x in v.iter_mut() {
            *x = if *x == f32::INFINITY { w } else { 0.0 };
        }
        return;
    }
    if !m.is_finite() {
        v.fill(0.0);
        return;
    }
    let mut s = 0f32;
    for x in v.iter_mut() {
        let e = (*x - m).exp();
        *x = e;
        s += e;
    }
    if s > 0.0 {
        let inv = 1.0 / s;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Route one token's `logits` (modified in place by softmax).
///
/// Semantics:
/// * Any NaN in the row zeroes every logit before softmax. Softmax of the
///   all-zero row is uniform (`1 / n_expert`), so after the lower-index
///   tie-break and top-k truncation (for `top_k > 0`) only the lowest
///   `min(top_k, n_expert)` expert indices are selected, each with the same
///   renormalized weight `1 / min(top_k, n_expert)`; NaN never survives into
///   weights.
/// * `softmax_in_place` then applies the deterministic `+inf` / `-inf` rules
///   documented above (e.g. a row containing `+inf` without NaN gives each
///   `+inf` expert an equal share, and finite logits rank accordingly).
/// * Experts are ranked by descending probability using a total-order
///   comparison (`total_cmp`), breaking ties deterministically by lower expert
///   index; the ranking is truncated to `top_k` (clamped to the number of
///   experts) and kept weights are renormalized by their sum (when positive).
/// * `out` is cleared and receives `(expert, weight)` pairs in ranked order;
///   `top_k == 0` or an empty row leaves `out` empty.
pub(crate) fn route_logits(logits: &mut [f32], top_k: usize, out: &mut Vec<(u32, f32)>) {
    out.clear();
    let ne = logits.len();
    if ne == 0 {
        return;
    }
    if logits.iter().any(|x| x.is_nan()) {
        logits.fill(0.0);
    }
    softmax_in_place(logits);
    if top_k == 0 {
        return;
    }
    let mut ranked: Vec<(u32, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .map(|(i, w)| (i as u32, w))
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(top_k.min(ne));
    let wsum: f32 = ranked.iter().map(|&(_, w)| w).sum();
    if wsum > 0.0 {
        for item in ranked.iter_mut() {
            item.1 /= wsum;
        }
    }
    out.extend_from_slice(&ranked);
}

/// One expert's slice of grouped `(token, expert)` pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MoeExpertGroup {
    pub expert: u32,
    pub pair_start: u32,
    pub pair_len: u32,
}

/// Routing plan for one MoE layer chunk of `tokens` tokens.
///
/// * `topk` — effective experts per token (`min(top_k, n_expert)`),
/// * `tokens` — number of tokens in the chunk,
/// * `pairs` — `tokens * topk`,
/// * `token_ids` — length `pairs`, grouped by expert then ascending token;
///   index `pair` holds the token index of grouped pair `pair`,
/// * `pair_of` — length `pairs`, indexed `[token * topk + rank]` -> grouped
///   pair index in `token_ids` (and in the expert activation buffers),
/// * `weights` — length `pairs`, indexed `[token * topk + rank]` -> normalized
///   routing weight,
/// * `groups` — non-empty experts in ascending expert order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MoeLayerRoutes {
    pub topk: u32,
    pub tokens: u32,
    pub pairs: u32,
    pub token_ids: Vec<u32>,
    pub pair_of: Vec<u32>,
    pub weights: Vec<f32>,
    pub groups: Vec<MoeExpertGroup>,
}

/// Route `tokens` rows of `router_logits` (`[tokens, n_expert]`) and group the
/// selected pairs by expert. Pure host-side planning used by both backends.
pub(crate) fn plan_layer_routes(
    router_logits: &[f32],
    tokens: usize,
    n_expert: usize,
    top_k: usize,
) -> MoeLayerRoutes {
    let topk = top_k.min(n_expert);
    let pairs = tokens.saturating_mul(topk);
    let mut routes = MoeLayerRoutes {
        topk: topk as u32,
        tokens: tokens as u32,
        pairs: pairs as u32,
        token_ids: Vec::with_capacity(pairs),
        pair_of: vec![0; pairs],
        weights: vec![0.0; pairs],
        groups: Vec::new(),
    };
    if tokens == 0 || topk == 0 || n_expert == 0 {
        return routes;
    }
    // Per-token ranked selections (at most topk per token).
    let mut selected: Vec<Vec<(u32, f32)>> = Vec::with_capacity(tokens);
    let mut scratch = vec![0f32; n_expert];
    for t in 0..tokens {
        let base = t * n_expert;
        let src = &router_logits[base..base + n_expert];
        scratch.copy_from_slice(src);
        let mut picks: Vec<(u32, f32)> = Vec::with_capacity(topk);
        route_logits(&mut scratch, topk, &mut picks);
        selected.push(picks);
    }
    for expert in 0..n_expert {
        let start = routes.token_ids.len() as u32;
        for (t, picks) in selected.iter().enumerate() {
            for (rank, &(e, w)) in picks.iter().enumerate() {
                if e as usize == expert {
                    let orig = t * topk + rank;
                    let pos = routes.token_ids.len() as u32;
                    routes.token_ids.push(t as u32);
                    routes.pair_of[orig] = pos;
                    routes.weights[orig] = w;
                }
            }
        }
        let pair_len = routes.token_ids.len() as u32 - start;
        if pair_len > 0 {
            routes.groups.push(MoeExpertGroup {
                expert: expert as u32,
                pair_start: start,
                pair_len,
            });
        }
    }
    routes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference implementation of the historical CPU routing sequence.
    fn reference_route(logits: &mut [f32], top_k: usize) -> Vec<(u32, f32)> {
        softmax_in_place(logits);
        let mut ranked: Vec<(u32, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .map(|(i, w)| (i as u32, w))
            .collect();
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(top_k.min(logits.len()));
        let wsum: f32 = ranked.iter().map(|&(_, w)| w).sum();
        if wsum > 0.0 {
            for item in ranked.iter_mut() {
                item.1 /= wsum;
            }
        }
        ranked
    }

    #[test]
    fn route_logits_matches_reference_sequence_for_distinct_logits() {
        let raw = [0.7f32, -1.2, 2.1, 0.3, -0.04, 1.7, 0.9, -2.0, 1.6000001];
        for top_k in [0usize, 1, 2, 3, 8, 12] {
            let mut a = raw.to_vec();
            let mut b = raw.to_vec();
            let mut out = Vec::new();
            route_logits(&mut a, top_k, &mut out);
            let expected = reference_route(&mut b, top_k);
            assert_eq!(a, b, "softmax mutation must match for top_k={top_k}");
            assert_eq!(out, expected, "routing mismatch for top_k={top_k}");
        }
    }

    #[test]
    fn route_logits_ties_break_on_lower_expert_index() {
        let mut logits = vec![1.0f32; 6];
        let mut out = Vec::new();
        route_logits(&mut logits, 3, &mut out);
        assert_eq!(
            out.iter().map(|&(e, _)| e).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        for &(_, w) in &out {
            assert!(
                (w - 1.0 / 3.0).abs() < 1e-6,
                "weights must renormalize, got {w}"
            );
        }

        // Partial tie: two experts share the maximum, lower index wins first.
        let mut logits = vec![0.2f32, 5.0, 0.2, 5.0, 0.2];
        let mut out = Vec::new();
        route_logits(&mut logits, 2, &mut out);
        assert_eq!(out.iter().map(|&(e, _)| e).collect::<Vec<_>>(), vec![1, 3]);
        assert!((out[0].1 - 0.5).abs() < 1e-6 && (out[1].1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn route_logits_edge_cases() {
        // Zero top_k, empty logits, and above-len top_k.
        let mut out = vec![(99u32, 99.0f32)];
        let mut empty: [f32; 0] = [];
        route_logits(&mut empty, 2, &mut out);
        assert!(out.is_empty());
        let mut logits = vec![1.0f32, 2.0, 3.0];
        route_logits(&mut logits, 0, &mut out);
        assert!(out.is_empty());
        route_logits(&mut logits, 10, &mut out);
        assert_eq!(out.len(), 3);
        let total: f32 = out.iter().map(|&(_, w)| w).sum();
        assert!((total - 1.0).abs() < 1e-6);

        // Mixed NaN + finite: the entire row degenerates to zeros before
        // softmax, giving uniform weights with lower-index tie-breaking and no
        // NaN anywhere.
        let mut out = Vec::new();
        let mut logits = vec![f32::NAN, 1.0, 2.0, -3.0];
        route_logits(&mut logits, 2, &mut out);
        assert_eq!(logits, vec![0.25; 4]);
        assert_eq!(out, vec![(0, 0.5), (1, 0.5)]);

        // +inf entries share the mass equally; finite and -inf entries are 0.
        let mut logits = vec![f32::INFINITY, 1.0, f32::INFINITY, f32::NEG_INFINITY];
        route_logits(&mut logits, 2, &mut out);
        assert_eq!(logits, vec![0.5, 0.0, 0.5, 0.0]);
        assert_eq!(out, vec![(0, 0.5), (2, 0.5)]);
        let mut logits = vec![f32::INFINITY, 1.0, f32::INFINITY, f32::NEG_INFINITY];
        route_logits(&mut logits, 3, &mut out);
        assert_eq!(out, vec![(0, 0.5), (2, 0.5), (1, 0.0)]);

        // All -inf (no finite maximum) fills zeros while all-NaN degenerates
        // to a zero row before softmax (uniform weights); no NaN reaches the
        // ranked output.
        let mut logits = vec![f32::NEG_INFINITY; 4];
        route_logits(&mut logits, 2, &mut out);
        assert_eq!(logits, vec![0.0; 4]);
        assert_eq!(out, vec![(0, 0.0), (1, 0.0)]);
        let mut logits = vec![f32::NAN; 3];
        route_logits(&mut logits, 2, &mut out);
        assert!(logits.iter().all(|&x| (x - 1.0 / 3.0).abs() < 1e-6));
        assert_eq!(out, vec![(0, 0.5), (1, 0.5)]);
    }

    #[test]
    fn softmax_mixed_nonfinite_semantics() {
        // Mixed NaN always zeros, even with large finite values.
        let mut v = [1.0f32, f32::NAN, f32::INFINITY, -2.0];
        softmax_in_place(&mut v);
        assert_eq!(v, [0.0; 4]);
        // Multiple +inf: equal share; -inf and finite zero.
        let mut v = [f32::NEG_INFINITY, f32::INFINITY, 3.0, f32::INFINITY];
        softmax_in_place(&mut v);
        assert_eq!(v, [0.0, 0.5, 0.0, 0.5]);
        // Single +inf: probability 1.
        let mut v = [f32::INFINITY, 0.0];
        softmax_in_place(&mut v);
        assert_eq!(v, [1.0, 0.0]);
        // All -inf: zeros.
        let mut v = [f32::NEG_INFINITY; 3];
        softmax_in_place(&mut v);
        assert_eq!(v, [0.0; 3]);
        // Empty slice is a no-op.
        let mut empty: [f32; 0] = [];
        softmax_in_place(&mut empty);
    }

    #[test]
    fn plan_layer_routes_single_token_groups() {
        let logits = [0.1f32, 3.0, -1.0, 0.5, 2.0, 0.2, 0.7, 1.9];
        let routes = plan_layer_routes(&logits, 1, 8, 2);
        assert_eq!(routes.topk, 2);
        assert_eq!(routes.tokens, 1);
        assert_eq!(routes.pairs, 2);
        assert_eq!(routes.token_ids, vec![0, 0]);
        assert_eq!(
            routes.groups,
            vec![
                MoeExpertGroup {
                    expert: 1,
                    pair_start: 0,
                    pair_len: 1
                },
                MoeExpertGroup {
                    expert: 4,
                    pair_start: 1,
                    pair_len: 1
                },
            ]
        );
        // Ranked order: expert 1 then expert 4.
        assert_eq!(routes.pair_of, vec![0, 1]);
        assert!(routes.weights[0] > routes.weights[1]);
        assert!((routes.weights[0] + routes.weights[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn plan_layer_routes_batch_mapping_and_groups() {
        // Deterministic synthetic logits: token t favors expert (t % 8) and
        // (t*3 + 1) % 8, giving both hits and repeated experts across tokens.
        let tokens = 32usize;
        let n_expert = 8usize;
        let topk = 2usize;
        let mut logits = vec![0f32; tokens * n_expert];
        for t in 0..tokens {
            for e in 0..n_expert {
                logits[t * n_expert + e] =
                    -((e as f32) * 0.1) + (((t * 7 + e * 3) % 11) as f32) * 0.05;
            }
            logits[t * n_expert + (t % n_expert)] = 4.0;
            logits[t * n_expert + ((t * 3 + 1) % n_expert)] = 3.0;
        }
        let routes = plan_layer_routes(&logits, tokens, n_expert, topk);
        assert_eq!(routes.topk, topk as u32);
        assert_eq!(routes.tokens, tokens as u32);
        assert_eq!(routes.pairs, (tokens * topk) as u32);
        assert_eq!(routes.token_ids.len(), tokens * topk);
        assert_eq!(routes.pair_of.len(), tokens * topk);
        assert_eq!(routes.weights.len(), tokens * topk);

        // Groups: ascending expert, contiguous pair ranges covering all pairs.
        let mut next_start = 0u32;
        let mut prev_expert = None;
        for g in &routes.groups {
            assert!(g.pair_len > 0);
            assert_eq!(g.pair_start, next_start, "groups must be contiguous");
            next_start += g.pair_len;
            if let Some(pe) = prev_expert {
                assert!(g.expert > pe, "groups must be ascending");
            }
            prev_expert = Some(g.expert);
            // token_ids within a group ascend (strictly: one pair per token).
            let ids =
                &routes.token_ids[g.pair_start as usize..(g.pair_start + g.pair_len) as usize];
            for w in ids.windows(2) {
                assert!(w[0] < w[1], "token ids within an expert group must ascend");
            }
        }
        assert_eq!(next_start, routes.pairs);

        // Mapping: each (t, k) points to its own grouped pair holding token t
        // and a distinct expert; weights per token sum to ~1; groups match
        // the routed expert.
        let mut seen_positions = vec![false; routes.pairs as usize];
        for t in 0..tokens {
            let mut experts = Vec::new();
            let mut wsum = 0.0f32;
            for k in 0..topk {
                let orig = t * topk + k;
                let pos = routes.pair_of[orig] as usize;
                assert!(!seen_positions[pos], "each pair mapped once");
                seen_positions[pos] = true;
                assert_eq!(routes.token_ids[pos], t as u32);
                wsum += routes.weights[orig];
                let group = routes
                    .groups
                    .iter()
                    .find(|g| (g.pair_start..g.pair_start + g.pair_len).contains(&(pos as u32)))
                    .expect("pair position must belong to a group");
                assert_eq!(routes.token_ids[pos], t as u32);
                experts.push(group.expert);
            }
            assert!((wsum - 1.0).abs() < 1e-5, "weights sum {wsum}");
            assert_ne!(experts[0], experts[1], "top-k experts must be distinct");
            // Ranked order: first selected expert has >= weight than second.
            assert!(routes.weights[t * topk] >= routes.weights[t * topk + 1]);
        }
        assert!(seen_positions.iter().all(|&x| x), "all pairs covered");
    }

    #[test]
    fn plan_layer_routes_empty_and_clamped_inputs() {
        let routes = plan_layer_routes(&[], 0, 8, 2);
        assert_eq!(routes.pairs, 0);
        assert!(routes.groups.is_empty());
        // top_k larger than n_expert clamps to n_expert.
        let logits = [0.5f32, 1.5, -0.5, 2.5];
        let routes = plan_layer_routes(&logits, 1, 4, 10);
        assert_eq!(routes.topk, 4);
        assert_eq!(routes.pairs, 4);
        assert_eq!(routes.groups.len(), 4);
        for (i, g) in routes.groups.iter().enumerate() {
            assert_eq!(g.expert, i as u32);
            assert_eq!(g.pair_len, 1);
        }
    }
}
