//! Operator-level golden tests for the `glm5-next` math kernels plus state
//! layout/size unit tests.

use serde_json::Value;

use loki_engine::glm5_next::config::{
    Glm5NextConfig, IndexerConfig, KdaConfig, MixerKind, MlaConfig, MoeConfig,
};
use loki_engine::glm5_next::ops::{
    attended_positions, hc_collapse, hc_combine, hc_plan, indexer_compress, indexer_scores,
    kda_decay, kda_gated_norm, kda_normalize_qk, kda_step, layer_norm, mla_attention, mla_q_absorb,
    mla_v_project, moe_route, select_groups, swiglu_clamped,
};
use loki_engine::glm5_next::state::SlotState;
use loki_engine::qwen4exp::ops::{sigmoid, silu};

const OPS_GOLDENS: &str = include_str!("fixtures/glm5_next/ops_goldens.json");

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap_or_else(|| panic!("expected array, got {v}"))
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length");
    let mut max_diff = 0.0f32;
    let mut worst = 0usize;
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let d = (a - e).abs();
        if d > max_diff {
            max_diff = d;
            worst = i;
        }
    }
    assert!(
        max_diff <= tol,
        "{ctx}: max abs diff {max_diff} at index {worst} (got {}, want {})",
        actual[worst],
        expected[worst]
    );
}

#[test]
fn glm5_ops_hc_matches_reference_goldens() {
    let ops: Value = serde_json::from_str(OPS_GOLDENS).unwrap();
    let cases = ops["hc"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for (ci, case) in cases.iter().enumerate() {
        let stack = f32s(&case["stack"]);
        let proj = f32s(&case["proj"]);
        let base = f32s(&case["base"]);
        let scale = f32s(&case["scale"]);
        let hidden = case["hidden"].as_u64().unwrap() as usize;
        let iters = case["iters"].as_u64().unwrap() as usize;
        let eps = case["eps"].as_f64().unwrap() as f32;
        let plan = hc_plan(&proj, &base, &scale, eps, iters);
        assert_close(
            &plan.pre,
            &f32s(&case["pre"]),
            1e-5,
            &format!("hc[{ci}] pre"),
        );
        assert_close(
            &plan.post,
            &f32s(&case["post"]),
            1e-5,
            &format!("hc[{ci}] post"),
        );
        let comb_flat: Vec<f32> = plan
            .comb
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        assert_close(
            &comb_flat,
            &f32s(&case["comb"]),
            1e-5,
            &format!("hc[{ci}] comb"),
        );
        // With the full 20-iteration schedule both row and column sums are
        // close to 1 (more iterations converge; the epsilon floor keeps them
        // very slightly above one).
        if iters >= 10 {
            for r in 0..4 {
                let row_sum: f32 = plan.comb[r].iter().sum();
                assert!((row_sum - 1.0).abs() < 3e-2, "row {r} sum {row_sum}");
            }
            for c in 0..4 {
                let col_sum: f32 = (0..4).map(|r| plan.comb[r][c]).sum();
                assert!((col_sum - 1.0).abs() < 3e-2, "col {c} sum {col_sum}");
            }
        }
        assert!(plan.pre.iter().all(|v| *v > eps));
        assert!(plan.post.iter().all(|v| *v > 0.0 && *v < 2.0));
        let mut collapsed = vec![0.0f32; hidden];
        hc_collapse(&stack, &plan.pre, hidden, &mut collapsed);
        assert_close(
            &collapsed,
            &f32s(&case["collapsed"]),
            1e-5,
            &format!("hc[{ci}] collapse"),
        );
        let block_out = f32s(&case["block_out"]);
        let mut combined = stack.clone();
        hc_combine(&mut combined, &block_out, &plan.post, &plan.comb, hidden);
        assert_close(
            &combined,
            &f32s(&case["combined"]),
            1e-5,
            &format!("hc[{ci}] combine"),
        );
    }
}

#[test]
fn glm5_ops_kda_matches_reference_goldens() {
    let ops: Value = serde_json::from_str(OPS_GOLDENS).unwrap();

    // Forget gate: f = f_b(f_a(x)); g = lower_bound * sigmoid((-ssm_a) * (f + dt_bias)).
    let d = &ops["kda_decay"];
    let heads = d["heads"].as_u64().unwrap() as usize;
    let dim = d["dim"].as_u64().unwrap() as usize;
    let x = f32s(&d["x"]);
    let f_a_w = f32s(&d["f_a_w"]);
    let f_b_w = f32s(&d["f_b_w"]);
    let dt_bias = f32s(&d["dt_bias"]);
    let ssm_a = f32s(&d["ssm_a"]);
    assert_eq!(ssm_a.len(), heads);
    assert!(ssm_a.iter().all(|v| *v < 0.0));
    let hidden = x.len();
    let mut fa = vec![0.0f32; dim];
    for r in 0..dim {
        let row = &f_a_w[r * hidden..(r + 1) * hidden];
        fa[r] = row.iter().zip(x.iter()).map(|(w, v)| w * v).sum();
    }
    let qkv = heads * dim;
    let mut f = vec![0.0f32; qkv];
    for r in 0..qkv {
        let row = &f_b_w[r * dim..(r + 1) * dim];
        f[r] = row.iter().zip(fa.iter()).map(|(w, v)| w * v).sum();
    }
    let mut g = vec![0.0f32; qkv];
    kda_decay(
        &ssm_a,
        &f,
        &dt_bias,
        d["lower_bound"].as_f64().unwrap() as f32,
        &mut g,
    );
    assert_close(&g, &f32s(&d["expected"]), 1e-5, "kda_decay");

    // Recurrence with per-token L2 normalization + query scale.
    let s = &ops["kda_step"];
    let heads = s["heads"].as_u64().unwrap() as usize;
    let dim = s["dim"].as_u64().unwrap() as usize;
    let seq = s["seq"].as_u64().unwrap() as usize;
    let raw_q = f32s(&s["raw_q"]);
    let raw_k = f32s(&s["raw_k"]);
    let v = f32s(&s["v"]);
    let g = f32s(&s["g"]);
    let beta = f32s(&s["beta"]);
    let mut state = f32s(&s["init_state"]);
    let expected_out = s["expected_out"].as_array().unwrap();
    for t in 0..seq {
        let mut q = raw_q[t * heads * dim..(t + 1) * heads * dim].to_vec();
        let mut k = raw_k[t * heads * dim..(t + 1) * heads * dim].to_vec();
        kda_normalize_qk(&mut q, &mut k, heads, dim, 1e-6);
        let vt = &v[t * heads * dim..(t + 1) * heads * dim];
        let gt = &g[t * heads * dim..(t + 1) * heads * dim];
        let bt = &beta[t * heads..(t + 1) * heads];
        let mut out = vec![0.0f32; heads * dim];
        kda_step(&q, &k, vt, gt, bt, &mut state, &mut out, heads, dim);
        assert_close(
            &out,
            &f32s(&expected_out[t]),
            1e-5,
            &format!("kda_step token {t} output"),
        );
    }
    assert_close(
        &state,
        &f32s(&s["expected_state"]),
        1e-4,
        "kda_step final state",
    );

    // Gated norm.
    let n = &ops["kda_gated_norm"];
    let heads = n["heads"].as_u64().unwrap() as usize;
    let dim = n["dim"].as_u64().unwrap() as usize;
    let mut out = vec![0.0f32; heads * dim];
    kda_gated_norm(
        &f32s(&n["core"]),
        &f32s(&n["gate"]),
        &f32s(&n["weight"]),
        n["eps"].as_f64().unwrap() as f32,
        &mut out,
        heads,
        dim,
    );
    assert_close(&out, &f32s(&n["expected"]), 1e-5, "kda_gated_norm");
}

#[test]
fn glm5_ops_indexer_layer_norm_compress_scores_match_goldens() {
    let ops: Value = serde_json::from_str(OPS_GOLDENS).unwrap();

    let ln = &ops["layer_norm"];
    let dim = ln["dim"].as_u64().unwrap() as usize;
    let rows = ln["rows"].as_u64().unwrap() as usize;
    let x = f32s(&ln["x"]);
    let weight = f32s(&ln["weight"]);
    let bias = f32s(&ln["bias"]);
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        layer_norm(
            &x[r * dim..(r + 1) * dim],
            &weight,
            &bias,
            ln["eps"].as_f64().unwrap() as f32,
            &mut out[r * dim..(r + 1) * dim],
        );
    }
    assert_close(&out, &f32s(&ln["expected"]), 1e-5, "indexer layer_norm");

    let c = &ops["indexer_compress"];
    let kpool = c["kpool"].as_u64().unwrap() as usize;
    let dim = c["dim"].as_u64().unwrap() as usize;
    let mut out = vec![0.0f32; dim];
    indexer_compress(
        &f32s(&c["keys"]),
        &f32s(&c["gates"]),
        &f32s(&c["ape"]),
        kpool,
        dim,
        &mut out,
    );
    assert_close(&out, &f32s(&c["expected"]), 1e-5, "indexer_compress");

    let sc = &ops["indexer_scores"];
    let heads = sc["heads"].as_u64().unwrap() as usize;
    let dim = sc["dim"].as_u64().unwrap() as usize;
    let groups = sc["groups"].as_u64().unwrap() as usize;
    let q = f32s(&sc["q"]);
    let keys = f32s(&sc["keys"]);
    let mut weights = f32s(&sc["raw_weights"]);
    let w_scale = 1.0 / (heads as f32).sqrt();
    for w in weights.iter_mut() {
        *w *= w_scale;
    }
    assert_close(
        &weights,
        &f32s(&sc["scaled_weights"]),
        1e-6,
        "indexer weight scale",
    );
    let mut scores = vec![0.0f32; groups];
    indexer_scores(&q, &keys, &weights, heads, dim, &mut scores);
    assert_close(&scores, &f32s(&sc["expected"]), 1e-5, "indexer_scores");

    for (i, case) in sc["selection_expectations"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let budget = case["budget"].as_u64().unwrap() as usize;
        let values = f32s(&case["scores"]);
        let selected = select_groups(&values, budget);
        assert_eq!(selected, usizes(&case["selected"]), "selection case {i}");
        assert!(selected.len() <= budget);
        assert!(selected.windows(2).all(|w| w[0] < w[1]));
    }
}

#[test]
fn glm5_ops_moe_route_and_swiglu_match_goldens() {
    let ops: Value = serde_json::from_str(OPS_GOLDENS).unwrap();

    let m = &ops["moe_route"];
    let used = m["used"].as_u64().unwrap() as usize;
    let scale = m["scale"].as_f64().unwrap() as f32;
    let (mut idx, weights) = moe_route(&f32s(&m["logits"]), &f32s(&m["bias"]), used, scale, true);
    assert_eq!(idx.len(), used);
    assert_eq!(weights.len(), used);
    let mut pairs: Vec<(u64, f32)> = idx
        .iter()
        .zip(weights.iter())
        .map(|(&i, &w)| (i as u64, w))
        .collect();
    pairs.sort_by_key(|p| p.0);
    idx.sort_unstable();
    let expected = m["expected_sorted"].as_array().unwrap();
    assert_eq!(pairs.len(), expected.len());
    for (pair, exp) in pairs.iter().zip(expected.iter()) {
        assert_eq!(pair.0, exp[0].as_u64().unwrap());
        assert!((pair.1 - exp[1].as_f64().unwrap() as f32).abs() < 1e-5);
    }
    let sum: f32 = weights.iter().sum();
    assert!((sum - scale).abs() < 1e-5, "normalized weights sum {sum}");

    // Ties in the biased choice score prefer lower expert indices, while the
    // weight uses the unbiased sigmoid score (so the top choice expert can
    // receive a smaller weight than a lower-ranked expert).
    let (idx, weights) = moe_route(&[0.0, 2.0, 2.0, 2.0], &[1.0, 0.0, 0.0, 0.0], 2, 2.5, true);
    assert_eq!(idx, vec![0, 1]);
    assert!(weights[0] < weights[1]);
    assert!((weights[0] - 0.5 / (0.5 + sigmoid(2.0)) * 2.5).abs() < 1e-6);
    assert!((weights[1] - sigmoid(2.0) / (0.5 + sigmoid(2.0)) * 2.5).abs() < 1e-6);

    let s = &ops["swiglu"];
    let gate = f32s(&s["gate"]);
    let up = f32s(&s["up"]);
    let mut out = vec![0.0f32; gate.len()];
    swiglu_clamped(&gate, &up, s["limit"].as_f64().unwrap() as f32, &mut out);
    assert_close(&out, &f32s(&s["expected"]), 1e-6, "swiglu");

    // Asymmetric clamp: gate has no lower clamp, up is clamped on both sides.
    let gate = [-20.0f32, 20.0];
    let up = [-20.0f32, 20.0];
    let mut out = [0.0f32; 2];
    swiglu_clamped(&gate, &up, 1.5, &mut out);
    let want0 = silu(-20.0) * -1.5;
    let want1 = silu(1.5) * 1.5;
    assert!(
        (out[0] - want0).abs() < 1e-7,
        "gate below -limit must not clamp"
    );
    assert!((out[1] - want1).abs() < 1e-6);
    assert!(out[0] > 0.0 && out[0] < 1e-6);
}

#[test]
fn glm5_ops_mla_absorption_matches_explicit_expansion_goldens() {
    let ops: Value = serde_json::from_str(OPS_GOLDENS).unwrap();
    let m = &ops["mla_absorption"];
    let heads = m["heads"].as_u64().unwrap() as usize;
    let nope = m["nope"].as_u64().unwrap() as usize;
    let kv_lora = m["kv_lora"].as_u64().unwrap() as usize;
    let v_dim = m["v_dim"].as_u64().unwrap() as usize;
    let positions = m["positions"].as_u64().unwrap() as usize;
    let scale = m["scale"].as_f64().unwrap() as f32;
    let q = f32s(&m["q"]);
    let k_b = f32s(&m["k_b"]);
    let v_b = f32s(&m["v_b"]);
    let latents = f32s(&m["latents"]);
    assert_eq!(latents.len(), positions * kv_lora);
    assert_eq!(k_b.len(), heads * kv_lora * nope);
    assert_eq!(v_b.len(), heads * v_dim * kv_lora);
    for (ci, case) in m["cases"].as_array().unwrap().iter().enumerate() {
        let attended = usizes(&case["attended"]);
        let mut q_abs = vec![0.0f32; heads * kv_lora];
        for h in 0..heads {
            let kb_head = &k_b[h * kv_lora * nope..(h + 1) * kv_lora * nope];
            mla_q_absorb(
                &q[h * nope..(h + 1) * nope],
                kb_head,
                kv_lora,
                nope,
                &mut q_abs[h * kv_lora..(h + 1) * kv_lora],
            );
        }
        let mut agg = vec![0.0f32; heads * kv_lora];
        mla_attention(&q_abs, &latents, &attended, heads, kv_lora, scale, &mut agg);
        let expected = case["expected"].as_array().unwrap();
        for h in 0..heads {
            let vb_head = &v_b[h * v_dim * kv_lora..(h + 1) * v_dim * kv_lora];
            let mut out = vec![0.0f32; v_dim];
            mla_v_project(
                &agg[h * kv_lora..(h + 1) * kv_lora],
                vb_head,
                v_dim,
                kv_lora,
                &mut out,
            );
            assert_close(
                &out,
                &f32s(&expected[h]),
                1e-4,
                &format!("mla case {ci} head {h}"),
            );
        }
    }
}

#[test]
fn glm5_indexer_selection_dense_budget_tail_and_ties() {
    // Tiny geometry: budget 2 groups, kpool 2.
    let budget = 2usize;
    let kpool = 2usize;
    for pos in 0..=4usize {
        let complete = (pos + 1) / kpool;
        let tail = (pos + 1) % kpool;
        let scores = vec![0.0f32; complete];
        let selected = select_groups(&scores, budget);
        assert_eq!(selected, (0..complete).collect::<Vec<_>>());
        let attended = attended_positions(&selected, complete, tail, kpool, true);
        assert_eq!(attended, (0..=pos).collect::<Vec<_>>(), "dense pos {pos}");
    }
    // 9 tokens (pos 8): 4 complete groups + tail 1; only 2 groups fit budget.
    let scores = [0.1f32, 0.9, 0.5, 0.8];
    let selected = select_groups(&scores, budget);
    assert_eq!(selected, vec![1, 3]);
    assert_eq!(
        attended_positions(&selected, 4, 1, kpool, true),
        vec![2, 3, 6, 7, 8]
    );
    assert_eq!(
        attended_positions(&selected, 4, 1, kpool, false),
        vec![2, 3, 6, 7]
    );
    // Zero budget selects no groups; the tail is still appended when enabled.
    assert!(select_groups(&scores, 0).is_empty());
    assert_eq!(attended_positions(&[], 0, 1, kpool, true), vec![0]);
    assert!(attended_positions(&[], 0, 1, kpool, false).is_empty());
    // Ties choose lower group indices; result is returned ascending.
    let ties = [1.0f32, 3.0, 3.0, 2.0, 3.0];
    assert_eq!(select_groups(&ties, 2), vec![1, 2]);
    assert_eq!(select_groups(&ties, 3), vec![1, 2, 4]);
    assert_eq!(select_groups(&ties, 5), vec![0, 1, 2, 3, 4]);

    // Real geometry boundary: budget 512 groups, kpool 4.
    let dense = vec![0.5f32; 512];
    let selected = select_groups(&dense, 512);
    assert_eq!(selected.len(), 512);
    for tail in 0..4usize {
        let attended = attended_positions(&selected, 512, tail, 4, true);
        assert_eq!(attended, (0..2048 + tail).collect::<Vec<_>>());
    }
    let mut sparse = vec![0.0f32; 513];
    sparse[17] = -1.0;
    let selected = select_groups(&sparse, 512);
    assert_eq!(selected.len(), 512);
    assert!(!selected.contains(&17));
    let attended = attended_positions(&selected, 513, 2, 4, true);
    assert_eq!(attended.len(), 512 * 4 + 2);
    assert!(!attended.contains(&68));
    assert!(attended.contains(&0));
    assert!(attended.contains(&2052) && attended.contains(&2053));
    assert_eq!(attended.last().copied(), Some(2053));
    // The from-scratch device-budget tail is outside the token budget.
    let no_tail = attended_positions(&selected, 513, 2, 4, false);
    assert_eq!(no_tail.len(), 512 * 4);
    assert!(!no_tail.contains(&2052));
}

#[test]
fn glm5_kda_helpers_formula_boundaries() {
    // kda_decay: g = lower_bound * sigmoid((-ssm_a) * (f + dt_bias)).
    let mut out = [0.0f32; 2];
    kda_decay(&[-1.0, -2.0], &[1.0, 0.0], &[1.0, 0.0], -5.0, &mut out);
    assert!((out[0] - (-5.0 * sigmoid(2.0))).abs() < 1e-6);
    assert!((out[1] - (-2.5)).abs() < 1e-6);

    // Query/key normalization: L2 with eps inside sqrt, then query scale.
    let mut q = [3.0f32, 4.0, 0.0, 0.0];
    let mut k = [0.0f32, 2.0, 0.0, 0.0];
    kda_normalize_qk(&mut q, &mut k, 2, 2, 1e-6);
    let inv_q = 1.0 / (25.0f32 + 1e-6).sqrt();
    let inv_k = 1.0 / (4.0f32 + 1e-6).sqrt();
    let qscale = 1.0 / 2.0f32.sqrt();
    assert!((q[0] - 3.0 * inv_q * qscale).abs() < 1e-6);
    assert!((q[1] - 4.0 * inv_q * qscale).abs() < 1e-6);
    assert!((k[1] - 2.0 * inv_k).abs() < 1e-6);
    assert_eq!(q[2], 0.0);
}

fn state_cfg() -> Glm5NextConfig {
    Glm5NextConfig {
        name: "tiny-state".into(),
        n_vocab: 32,
        n_embd: 16,
        block_count: 4,
        text_layers: 4,
        nextn_layers: 0,
        context_length: 64,
        rms_eps: 1e-5,
        layer_norm_eps: 1e-6,
        hc_eps: 1e-6,
        hc_iters: 3,
        gate_lower_bound: -5.0,
        layer_types: vec![
            MixerKind::Kda,
            MixerKind::Kda,
            MixerKind::Kda,
            MixerKind::Mla,
        ],
        mtp_layer: None,
        dense_layers: 2,
        dense_ff: 8,
        kda: KdaConfig {
            heads: 2,
            head_dim: 4,
            conv_kernel: 4,
            qkv_dim: 8,
        },
        mla: MlaConfig {
            heads: 2,
            q_lora: 4,
            kv_lora: 4,
            nope_dim: 4,
            v_head_dim: 4,
        },
        indexer: IndexerConfig {
            heads: 2,
            dim: 4,
            top_k: 4,
            kpool: 2,
            always_select_tail: true,
            share_mtp: false,
        },
        moe: MoeConfig {
            experts: 4,
            used: 2,
            ff: 4,
            shared_ff: 4,
            shared_count: 1,
            group_count: 1,
            group_used: 1,
            gating_func: 2,
            scale: 2.5,
            weights_norm: true,
        },
        clamp_exp: vec![10.0; 4],
        clamp_shexp: vec![10.0; 4],
        eos_token_id: 31,
        eot_token_id: 30,
        eom_token_id: 29,
        bos_token_id: 0,
        pad_token_id: 31,
        unk_token_id: 31,
        file_type: None,
    }
}

#[test]
fn glm5_slot_state_layout_lazy_growth_and_byte_size() {
    let cfg = state_cfg();
    cfg.validate_layout().unwrap();
    let mut state = SlotState::new(&cfg);
    assert_eq!(state.kda.len(), 4);
    assert_eq!(state.mla.len(), 4);
    assert!(state.kda[0].is_some() && state.kda[2].is_some() && state.kda[3].is_none());
    assert!(state.mla[3].is_some() && state.mla[0].is_none());
    assert_eq!(state.kda.iter().flatten().count(), 3);
    assert_eq!(state.mla.iter().flatten().count(), 1);
    assert!(state.tokens.is_empty());

    let kda = state.kda[0].as_ref().unwrap();
    assert_eq!(kda.conv.len(), 3 * cfg.kda.qkv_dim * 3); // 72
    assert_eq!(
        kda.ssm.len(),
        cfg.kda.heads * cfg.kda.head_dim * cfg.kda.head_dim
    ); // 32
    let mla = state.mla[3].as_ref().unwrap();
    assert!(mla.latent.is_empty() && mla.idx_keys.is_empty());
    assert_eq!(mla.tail_k.len(), cfg.indexer.kpool * cfg.indexer.dim);
    assert_eq!(mla.tail_gate.len(), cfg.indexer.kpool * cfg.indexer.dim);
    assert_eq!(mla.tail_count, 0);
    assert_eq!(mla.tokens(&cfg), 0);
    assert_eq!(mla.complete_groups(&cfg), 0);

    // Exact byte size: 3 KDA layers x ((72 + 32) * 4) + 1 MLA layer x
    // ((capacity*kv_lora + ceil(capacity/kpool)*dim + 2*kpool*dim) * 4).
    let kda_bytes = 3 * ((72 + 32) * 4);
    assert_eq!(kda_bytes, 1248);
    for capacity in [1usize, 9, 16, 100] {
        let groups = capacity.div_ceil(cfg.indexer.kpool);
        let mla_bytes = (capacity * cfg.mla.kv_lora
            + groups * cfg.indexer.dim
            + 2 * cfg.indexer.kpool * cfg.indexer.dim)
            * 4;
        assert_eq!(
            state.byte_size(&cfg, capacity),
            kda_bytes + mla_bytes,
            "capacity {capacity}"
        );
    }
    assert_eq!(state.byte_size(&cfg, 16), 1696);
    assert_eq!(state.byte_size(&cfg, 9), 1536);
    // The estimate does not preallocate capacity-sized buffers.
    assert_eq!(state.mla[3].as_ref().unwrap().latent.capacity(), 0);

    // Dirty every state piece, then reset.
    for k in state.kda.iter_mut().flatten() {
        k.conv.fill(1.0);
        k.ssm.fill(1.0);
    }
    {
        let m = state.mla[3].as_mut().unwrap();
        m.latent.extend_from_slice(&[1.0; 8]);
        m.idx_keys.extend_from_slice(&[1.0; 4]);
        m.tail_k.fill(2.0);
        m.tail_gate.fill(2.0);
        m.tail_count = 1;
    }
    state.tokens.extend_from_slice(&[1, 2, 3]);
    state.reset();
    for k in state.kda.iter().flatten() {
        assert!(k.conv.iter().all(|v| *v == 0.0));
        assert!(k.ssm.iter().all(|v| *v == 0.0));
    }
    let m = state.mla[3].as_ref().unwrap();
    assert!(m.latent.is_empty() && m.idx_keys.is_empty());
    assert!(m.tail_k.iter().all(|v| *v == 0.0));
    assert!(m.tail_gate.iter().all(|v| *v == 0.0));
    assert_eq!(m.tail_count, 0);
    assert!(state.tokens.is_empty());
}

#[test]
fn glm5_real_geometry_state_byte_formula() {
    // Real geometry state estimate at 8K, 128K and 1M positions.
    let kda_layers = 34usize;
    let mla_layers = 11usize;
    let kda_layer = (3 * 8192 * 3 + 64 * 128 * 128) * 4;
    assert_eq!(kda_layer, 4_489_216);
    let mla_layer = |cap: usize| (cap * 512 + cap.div_ceil(4) * 128 + 2 * 4 * 128) * 4;
    let total = |cap: usize| kda_layers * kda_layer + mla_layers * mla_layer(cap);
    assert_eq!(total(8192), 348_762_112);
    // ~332.6 MiB at 8K positions, ~3.06 GiB at 128K, ~23.5 GiB at 1M.
    assert_eq!(total(128 * 1024), 3_290_017_792);
    assert_eq!(total(1_048_576), 25_251_393_536);
}
