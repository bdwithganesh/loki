//! CPU MoE grouped expert execution and exact batched projections.
//!
//! The CPU MoE path is the semantic oracle for GPU MoE and the fallback
//! backend, so every optimization here stays bit-exact with the historical
//! per-token reference sequence:
//!
//! * projections call the same runtime [`dot_row`] quantized kernels per
//!   `(row, token)` pair as the single-token decode path;
//! * each routed expert's gate/up/SiLU/down is evaluated row-wise with the same
//!   per-row accumulation order, grouped by expert across all tokens routed to
//!   it in the chunk;
//! * per-token expert outputs are combined in ranked top-k order
//!   (`weights[t * topk + k]`, ascending `k`) and added to the residual;
//! * parallel tasks only write disjoint output elements (no float atomics or
//!   cross-thread reductions), so results do not depend on scheduling.
//!
//! Grouped execution has two fused parallel phases per layer: (1) gate + up +
//! SiLU*up for every `(routed pair, ffe row)` and (2) down for every
//! `(routed pair, n_embd row)`. This replaces the per-expert sequential
//! gate/up/down matvec dispatches of the token-by-token path.

use std::sync::Mutex;

use loki_gguf::quant::dot_row;
use loki_gguf::GgufFile;

use crate::forward::{
    mat_view, mat_view_from_bytes, matvec_view, silu, MatView, SendPtr, CPU_BATCH_MAX,
    PARALLEL_MIN_BYTES,
};
use crate::moe::{plan_layer_routes, MoeLayerRoutes};
use crate::par::parallel_for;
use crate::EngineError;

/// Minimum estimated weight bytes in one fused MoE phase before using the
/// low-latency pool. Set above the dense matvec threshold because fused phases
/// have short per-task inputs and tiny synthetic matrices are faster without
/// waking workers (a 64x128 F32 expert pair stays serial on single-token
/// decode, while larger experts fan out across the pool).
const MOE_PARALLEL_MIN_BYTES: usize = PARALLEL_MIN_BYTES + PARALLEL_MIN_BYTES / 2;

#[inline]
fn infer_err(msg: impl Into<String>) -> EngineError {
    EngineError::Inference(msg.into())
}

/// Run `f(0..tasks)` either serially or via the low-latency pool.
///
/// The pool serializes submissions with a non-reentrant lock, so callers must
/// never invoke `parallel_for` from inside `f`; this helper is the only place
/// MoE phases enter the pool, and each task is plain sequential `dot_row` work.
fn run_tasks<F>(tasks: usize, parallel: bool, f: F) -> Result<(), EngineError>
where
    F: Fn(usize) -> Result<(), EngineError> + Sync,
{
    if parallel && tasks > 1 {
        let err_slot: Mutex<Option<EngineError>> = Mutex::new(None);
        parallel_for(tasks, |idx| {
            if let Err(e) = f(idx) {
                let mut slot = err_slot.lock().unwrap_or_else(|p| p.into_inner());
                if slot.is_none() {
                    *slot = Some(e);
                }
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
    } else {
        for idx in 0..tasks {
            f(idx)?;
        }
    }
    Ok(())
}

/// Exact batched matmul for MoE chunks.
///
/// `x` is laid out `[batch, cols]` and `out` as token-major `[batch, rows]`
/// (`out[b * rows + o]` is the dot product of matrix row `row_start + o` with
/// token `b`). Every value is computed by calling [`dot_row`] on the same
/// quantized row and f32 input as the single-token [`matvec_view`] path, so
/// results are bit-identical to running `matvec_view` once per token. Only
/// independent output rows are parallelized.
pub(crate) fn matmul_batch_exact_view(
    view: &MatView<'_>,
    row_start: usize,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
) -> Result<(), EngineError> {
    if batch == 0 {
        return Err(infer_err("matmul_batch_exact_view: batch must be non-zero"));
    }
    if out.len() % batch != 0 {
        return Err(infer_err(format!(
            "matmul_batch_exact_view: output length {} is not divisible by batch {batch}",
            out.len()
        )));
    }
    let rows = out.len() / batch;
    let row_end = row_start.checked_add(rows);
    if row_end.is_none() || row_end.unwrap() > view.rows {
        return Err(infer_err(format!(
            "matmul_batch_exact_view rows {row_start}..{} exceed matrix rows {}",
            row_start.saturating_add(rows),
            view.rows
        )));
    }
    let expected_x = batch
        .checked_mul(view.cols)
        .ok_or_else(|| infer_err("matmul_batch_exact_view: input size overflow"))?;
    if x.len() != expected_x {
        return Err(infer_err(format!(
            "matmul_batch_exact_view input length {} does not match batch {batch} * columns {}",
            x.len(),
            view.cols
        )));
    }
    if rows == 0 {
        if row_start < view.rows {
            return Err(infer_err(format!(
                "matmul_batch_exact_view: output has zero rows but matrix rows {row_start}..{} are not exhausted",
                view.rows
            )));
        }
        return Ok(());
    }
    if batch == 1 {
        return matvec_view(view, row_start, x, out);
    }

    let cols = view.cols;
    let rb = view.row_bytes;
    let ty = view.ty;
    let bytes = view.bytes;
    let work_bytes = rows.saturating_mul(rb);
    let compute_row = |o: usize, out_ptr: &SendPtr| -> Result<(), EngineError> {
        let start = (row_start + o) * rb;
        let row = &bytes[start..start + rb];
        for b in 0..batch {
            let xb = &x[b * cols..(b + 1) * cols];
            let v = dot_row(ty, row, xb)?;
            // SAFETY: row `o` is processed exactly once within this call, so
            // `b * rows + o` is a unique, in-bounds output index for every b.
            unsafe { out_ptr.write(b * rows + o, v) };
        }
        Ok(())
    };
    let out_ptr = SendPtr(out.as_mut_ptr());
    if work_bytes >= PARALLEL_MIN_BYTES && rows > 1 {
        let err_slot: Mutex<Option<EngineError>> = Mutex::new(None);
        parallel_for(rows, |o| {
            if let Err(e) = compute_row(o, &out_ptr) {
                let mut slot = err_slot.lock().unwrap_or_else(|p| p.into_inner());
                if slot.is_none() {
                    *slot = Some(e);
                }
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
    } else {
        for o in 0..rows {
            compute_row(o, &out_ptr)?;
        }
    }
    Ok(())
}

/// Exact batched matmul by tensor name (see [`matmul_batch_exact_view`]).
pub(crate) fn matmul_batch_exact_ex(
    gguf: &GgufFile,
    name: &str,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
) -> Result<(), EngineError> {
    let view = mat_view(gguf, name)?;
    let expected = view
        .rows
        .checked_mul(batch)
        .ok_or_else(|| infer_err(format!("matmul '{name}': output size overflow")))?;
    if out.len() != expected {
        return Err(infer_err(format!(
            "matmul '{name}': output length {} does not match batch {batch} * rows {}",
            out.len(),
            view.rows
        )));
    }
    matmul_batch_exact_view(&view, 0, x, batch, out)
}

/// Block sizes of the MoE batch scratch buffers for `cfg` (`None` for dense).
///
/// Returns `(pairs_max, router_len, act_len, tmp_len)`. All products are
/// checked so absurd configurations fail with `EngineError::Inference`.
pub(crate) fn batch_scratch_lens(
    cfg: &crate::config::ModelConfig,
) -> Result<Option<(usize, usize, usize, usize)>, EngineError> {
    if !cfg.is_moe() {
        return Ok(None);
    }
    let topk = cfg.n_expert_used.min(cfg.n_expert);
    let pairs = CPU_BATCH_MAX
        .checked_mul(topk)
        .ok_or_else(|| infer_err("MoE scratch size overflow (batch pairs)"))?;
    let router_len = CPU_BATCH_MAX
        .checked_mul(cfg.n_expert)
        .ok_or_else(|| infer_err("MoE scratch size overflow (router)"))?;
    let act_len = pairs
        .checked_mul(cfg.n_ff_expert)
        .ok_or_else(|| infer_err("MoE scratch size overflow (expert activations)"))?;
    let tmp_len = pairs
        .checked_mul(cfg.n_embd)
        .ok_or_else(|| infer_err("MoE scratch size overflow (expert outputs)"))?;
    Ok(Some((pairs, router_len, act_len, tmp_len)))
}

/// Reusable MoE buffers for one batched chunk (`CPU_BATCH_MAX` tokens).
pub(crate) struct MoeBatchScratch {
    pub(crate) router: Vec<f32>,
    pub(crate) pair_expert: Vec<u32>,
    pub(crate) act: Vec<f32>,
    pub(crate) tmp: Vec<f32>,
}

impl MoeBatchScratch {
    pub(crate) fn new(cfg: &crate::config::ModelConfig) -> Result<Self, EngineError> {
        match batch_scratch_lens(cfg)? {
            Some((pairs, router_len, act_len, tmp_len)) => Ok(Self {
                router: vec![0.0; router_len],
                pair_expert: vec![0u32; pairs],
                act: vec![0.0; act_len],
                tmp: vec![0.0; tmp_len],
            }),
            None => Ok(Self {
                router: Vec::new(),
                pair_expert: Vec::new(),
                act: Vec::new(),
                tmp: Vec::new(),
            }),
        }
    }
}

/// Compute gate+up+SiLU and down for a group of routed `(token, expert)` pairs.
///
/// `pair_expert[p]` is the expert index for pair `p`, `pair_token[p]` the
/// token row in `norm` (`[tokens, n_embd]`), and `act`/`tmp` are disjoint
/// scratch outputs receiving `[pairs, ffe]` and `[pairs, n_embd]`.
///
/// Arithmetic matches the historical per-token path element-for-element:
/// every value is `dot_row(weight_row, input_row)` followed by
/// `silu(gate) * up` and the down dot with the pair's activation row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expert_pairs_ffn(
    gate: &MatView<'_>,
    up: &MatView<'_>,
    down: &MatView<'_>,
    n_embd: usize,
    ffe: usize,
    norm: &[f32],
    tokens: usize,
    pair_expert: &[u32],
    pair_token: &[u32],
    act: &mut [f32],
    tmp: &mut [f32],
) -> Result<(), EngineError> {
    if n_embd == 0 || ffe == 0 {
        return Err(infer_err(
            "MoE expert FFN requires non-zero n_embd and n_ff_expert",
        ));
    }
    if gate.cols != n_embd || up.cols != n_embd || down.cols != ffe {
        return Err(infer_err(format!(
            "MoE expert matrices have unexpected widths: gate {}, up {}, down {} (expected n_embd {n_embd}, n_ff_expert {ffe})",
            gate.cols, up.cols, down.cols
        )));
    }
    if gate.rows % ffe != 0 || up.rows != gate.rows {
        return Err(infer_err(format!(
            "MoE gate/up expert rows {} / {} are inconsistent with n_ff_expert {ffe}",
            gate.rows, up.rows
        )));
    }
    let n_exp = gate.rows / ffe;
    let expected_down = n_exp
        .checked_mul(n_embd)
        .ok_or_else(|| infer_err("MoE expert matrix size overflow"))?;
    if down.rows != expected_down {
        return Err(infer_err(format!(
            "MoE down expert rows {} do not match {n_exp} experts * n_embd {n_embd}",
            down.rows
        )));
    }
    if pair_expert.len() != pair_token.len() {
        return Err(infer_err(format!(
            "MoE pair arrays differ in length: experts {}, tokens {}",
            pair_expert.len(),
            pair_token.len()
        )));
    }
    let pairs = pair_expert.len();
    if tokens == 0 {
        return Err(infer_err("MoE expert FFN requires at least one token"));
    }
    let norm_expected = tokens
        .checked_mul(n_embd)
        .ok_or_else(|| infer_err("MoE norm buffer size overflow"))?;
    if norm.len() != norm_expected {
        return Err(infer_err(format!(
            "MoE norm buffer has {} values, expected {tokens} tokens * {n_embd}",
            norm.len()
        )));
    }
    let act_expected = pairs
        .checked_mul(ffe)
        .ok_or_else(|| infer_err("MoE activation scratch size overflow"))?;
    if act.len() < act_expected {
        return Err(infer_err(format!(
            "MoE activation scratch has {} values, expected {act_expected}",
            act.len()
        )));
    }
    let tmp_expected = pairs
        .checked_mul(n_embd)
        .ok_or_else(|| infer_err("MoE expert output scratch size overflow"))?;
    if tmp.len() < tmp_expected {
        return Err(infer_err(format!(
            "MoE expert output scratch has {} values, expected {tmp_expected}",
            tmp.len()
        )));
    }
    if pairs == 0 {
        return Ok(());
    }
    for p in 0..pairs {
        if pair_expert[p] as usize >= n_exp {
            return Err(infer_err(format!(
                "MoE expert index {} out of range for {n_exp} experts",
                pair_expert[p]
            )));
        }
        if pair_token[p] as usize >= tokens {
            return Err(infer_err(format!(
                "MoE token index {} out of range for {tokens} tokens",
                pair_token[p]
            )));
        }
    }

    // --- Phase 1: gate + up + SiLU*up, one task per (pair, ffe row) ---
    let gate_rb = gate.row_bytes;
    let gate_ty = gate.ty;
    let gate_bytes = gate.bytes;
    let up_rb = up.row_bytes;
    let up_ty = up.ty;
    let up_bytes = up.bytes;
    let tasks1 = pairs
        .checked_mul(ffe)
        .ok_or_else(|| infer_err("MoE gate/up task size overflow"))?;
    let work1 = pairs.saturating_mul(
        ffe.saturating_mul(gate_rb)
            .saturating_add(ffe.saturating_mul(up_rb)),
    );
    let act_ptr = SendPtr(act.as_mut_ptr());
    let phase1 = |idx: usize| -> Result<(), EngineError> {
        let p = idx / ffe;
        let o = idx - p * ffe;
        let e = pair_expert[p] as usize;
        let t = pair_token[p] as usize;
        let x = &norm[t * n_embd..(t + 1) * n_embd];
        let row = e * ffe + o;
        let g = dot_row(gate_ty, &gate_bytes[row * gate_rb..(row + 1) * gate_rb], x)?;
        let u = dot_row(up_ty, &up_bytes[row * up_rb..(row + 1) * up_rb], x)?;
        // SAFETY: task index `idx = p * ffe + o` is unique in this call and
        // below `pairs * ffe <= act.len()`.
        unsafe { act_ptr.write(idx, silu(g) * u) };
        Ok(())
    };
    run_tasks(
        tasks1,
        tasks1 > 1 && work1 >= MOE_PARALLEL_MIN_BYTES,
        phase1,
    )?;

    // --- Phase 2: down projection, one task per (pair, n_embd row) ---
    let down_rb = down.row_bytes;
    let down_ty = down.ty;
    let down_bytes = down.bytes;
    let tasks2 = pairs
        .checked_mul(n_embd)
        .ok_or_else(|| infer_err("MoE down task size overflow"))?;
    let work2 = pairs.saturating_mul(n_embd.saturating_mul(down_rb));
    let tmp_ptr = SendPtr(tmp.as_mut_ptr());
    let act_slice = &act[..act_expected];
    let phase2 = |idx: usize| -> Result<(), EngineError> {
        let p = idx / n_embd;
        let o = idx - p * n_embd;
        let e = pair_expert[p] as usize;
        let a = &act_slice[p * ffe..(p + 1) * ffe];
        let row = e * n_embd + o;
        let v = dot_row(down_ty, &down_bytes[row * down_rb..(row + 1) * down_rb], a)?;
        // SAFETY: task index `idx = p * n_embd + o` is unique in this call and
        // below `pairs * n_embd <= tmp.len()`.
        unsafe { tmp_ptr.write(idx, v) };
        Ok(())
    };
    run_tasks(
        tasks2,
        tasks2 > 1 && work2 >= MOE_PARALLEL_MIN_BYTES,
        phase2,
    )
}

/// Per-pair single-expert view FFN for the tiered MoE path.
///
/// Same math/accumulation order as [`expert_pairs_ffn`], but each routed pair
/// carries its own single-expert matrices (exact raw slices fetched from the
/// host RAM/disk expert tier). All `pairs * ffe` / `pairs * n_embd` tasks are
/// dispatched together so tiered decode keeps the same cross-pair parallelism
/// as the mmap path and remains bit-identical to it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expert_pairs_ffn_views(
    views: &[(MatView<'_>, MatView<'_>, MatView<'_>)],
    n_embd: usize,
    ffe: usize,
    norm: &[f32],
    tokens: usize,
    pair_token: &[u32],
    act: &mut [f32],
    tmp: &mut [f32],
) -> Result<(), EngineError> {
    if n_embd == 0 || ffe == 0 {
        return Err(infer_err(
            "MoE expert FFN requires non-zero n_embd and n_ff_expert",
        ));
    }
    let pairs = views.len();
    if pair_token.len() != pairs {
        return Err(infer_err(format!(
            "MoE pair views {} differ from token pair count {}",
            pairs,
            pair_token.len()
        )));
    }
    if pairs == 0 {
        return Ok(());
    }
    if tokens == 0 {
        return Err(infer_err("MoE expert FFN requires at least one token"));
    }
    if norm.len() != tokens * n_embd {
        return Err(infer_err(format!(
            "MoE norm buffer has {} values, expected {tokens} tokens * {n_embd}",
            norm.len()
        )));
    }
    if act.len() < pairs * ffe {
        return Err(infer_err(format!(
            "MoE activation scratch has {} values, expected {}",
            act.len(),
            pairs * ffe
        )));
    }
    if tmp.len() < pairs * n_embd {
        return Err(infer_err(format!(
            "MoE expert output scratch has {} values, expected {}",
            tmp.len(),
            pairs * n_embd
        )));
    }
    for (p, (gate, up, down)) in views.iter().enumerate() {
        if gate.cols != n_embd || up.cols != n_embd || down.cols != ffe {
            return Err(infer_err(format!(
                "tiered MoE view {p} has widths gate {}, up {}, down {} (expected {n_embd}/{n_embd}/{ffe})",
                gate.cols, up.cols, down.cols
            )));
        }
        if gate.rows != ffe || up.rows != ffe || down.rows != n_embd {
            return Err(infer_err(format!(
                "tiered MoE view {p} has rows gate {}, up {}, down {} (expected {ffe}/{ffe}/{n_embd})",
                gate.rows, up.rows, down.rows
            )));
        }
        if pair_token[p] as usize >= tokens {
            return Err(infer_err(format!(
                "MoE token index {} out of range for {tokens} tokens",
                pair_token[p]
            )));
        }
    }

    let tasks1 = pairs
        .checked_mul(ffe)
        .ok_or_else(|| infer_err("MoE gate/up task size overflow"))?;
    let work1: usize = views
        .iter()
        .map(|(g, u, _)| {
            ffe.saturating_mul(g.row_bytes)
                .saturating_add(ffe.saturating_mul(u.row_bytes))
        })
        .sum();
    let act_ptr = SendPtr(act.as_mut_ptr());
    let phase1 = |idx: usize| -> Result<(), EngineError> {
        let p = idx / ffe;
        let o = idx - p * ffe;
        let (gate, up, _) = &views[p];
        let t = pair_token[p] as usize;
        let x = &norm[t * n_embd..(t + 1) * n_embd];
        let g_rb = gate.row_bytes;
        let g = dot_row(gate.ty, &gate.bytes[o * g_rb..(o + 1) * g_rb], x)?;
        let u_rb = up.row_bytes;
        let u = dot_row(up.ty, &up.bytes[o * u_rb..(o + 1) * u_rb], x)?;
        // SAFETY: task index `idx = p * ffe + o` is unique in this call and
        // below `pairs * ffe <= act.len()`.
        unsafe { act_ptr.write(idx, silu(g) * u) };
        Ok(())
    };
    run_tasks(
        tasks1,
        tasks1 > 1 && work1 >= MOE_PARALLEL_MIN_BYTES,
        phase1,
    )?;

    let tasks2 = pairs
        .checked_mul(n_embd)
        .ok_or_else(|| infer_err("MoE down task size overflow"))?;
    let work2: usize = views
        .iter()
        .map(|(_, _, d)| n_embd.saturating_mul(d.row_bytes))
        .sum();
    let tmp_ptr = SendPtr(tmp.as_mut_ptr());
    let act_slice = &act[..pairs * ffe];
    let phase2 = |idx: usize| -> Result<(), EngineError> {
        let p = idx / n_embd;
        let o = idx - p * n_embd;
        let (_, _, down) = &views[p];
        let a = &act_slice[p * ffe..(p + 1) * ffe];
        let d_rb = down.row_bytes;
        let v = dot_row(down.ty, &down.bytes[o * d_rb..(o + 1) * d_rb], a)?;
        // SAFETY: task index `idx = p * n_embd + o` is unique in this call and
        // below `pairs * n_embd <= tmp.len()`.
        unsafe { tmp_ptr.write(idx, v) };
        Ok(())
    };
    run_tasks(
        tasks2,
        tasks2 > 1 && work2 >= MOE_PARALLEL_MIN_BYTES,
        phase2,
    )
}

/// Combine per-pair expert outputs into per-token FFN outputs in ranked order.
///
/// `weights` and `pair_of` are laid out `[tokens, topk]`; for token `t` the
/// accumulation is `0.0 + w0 * tmp[pair0] + w1 * tmp[pair1] + ...` ascending
/// rank, matching the per-token path exactly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn combine_ranked(
    tokens: usize,
    n_embd: usize,
    topk: usize,
    weights: &[f32],
    pair_of: &[u32],
    tmp: &[f32],
    ffn_out: &mut [f32],
) -> Result<(), EngineError> {
    let lanes = tokens
        .checked_mul(topk)
        .ok_or_else(|| infer_err("MoE combine size overflow"))?;
    if weights.len() != lanes || pair_of.len() != lanes {
        return Err(infer_err(format!(
            "MoE combine route arrays have lengths {} / {} for {tokens} tokens * topk {topk}",
            weights.len(),
            pair_of.len()
        )));
    }
    let out_len = tokens
        .checked_mul(n_embd)
        .ok_or_else(|| infer_err("MoE combine output size overflow"))?;
    if ffn_out.len() != out_len {
        return Err(infer_err(format!(
            "MoE combine output has {} values, expected {out_len}",
            ffn_out.len()
        )));
    }
    // Validate all pair indices once so the hot loop can index directly.
    for &p in pair_of {
        let end = (p as usize)
            .checked_mul(n_embd)
            .and_then(|base| base.checked_add(n_embd))
            .ok_or_else(|| infer_err("MoE combine pair index overflow"))?;
        if end > tmp.len() {
            return Err(infer_err(format!(
                "MoE combine pair {p} references expert output end {end} beyond tmp length {}",
                tmp.len()
            )));
        }
    }
    for t in 0..tokens {
        let w_row = &weights[t * topk..(t + 1) * topk];
        let p_row = &pair_of[t * topk..(t + 1) * topk];
        let dst = &mut ffn_out[t * n_embd..(t + 1) * n_embd];
        for i in 0..n_embd {
            let mut acc = 0.0f32;
            for k in 0..topk {
                let p = p_row[k] as usize;
                acc += w_row[k] * tmp[p * n_embd + i];
            }
            dst[i] = acc;
        }
    }
    Ok(())
}

/// Defensive invariants for a `plan_layer_routes` result before it is used to
/// index expert/activation scratch. A valid plan always satisfies these; a
/// violation returns `EngineError::Inference` instead of panicking or reading
/// stale scratch slots.
fn validate_batch_routes(
    routes: &MoeLayerRoutes,
    batch: usize,
    n_expert: usize,
) -> Result<(), EngineError> {
    if routes.tokens as usize != batch {
        return Err(infer_err(format!(
            "MoE batch routes cover {} tokens, expected {batch}",
            routes.tokens
        )));
    }
    let topk = routes.topk as usize;
    let pairs = routes.pairs as usize;
    let lanes = batch
        .checked_mul(topk)
        .ok_or_else(|| infer_err("MoE batch route lane count overflow"))?;
    if pairs != lanes {
        return Err(infer_err(format!(
            "MoE batch routes have {pairs} pairs, expected {batch} tokens * topk {topk} = {lanes}"
        )));
    }
    if routes.token_ids.len() != pairs {
        return Err(infer_err(format!(
            "MoE batch route token_ids has {} entries, expected {pairs}",
            routes.token_ids.len()
        )));
    }
    if routes.pair_of.len() != lanes || routes.weights.len() != lanes {
        return Err(infer_err(format!(
            "MoE batch route maps have lengths {}/{} for {lanes} token*topk lanes",
            routes.pair_of.len(),
            routes.weights.len()
        )));
    }
    for &t in &routes.token_ids {
        if t as usize >= batch {
            return Err(infer_err(format!(
                "MoE batch route token index {t} out of range for {batch} tokens"
            )));
        }
    }
    for &p in &routes.pair_of {
        if p as usize >= pairs {
            return Err(infer_err(format!(
                "MoE batch route pair index {p} out of range for {pairs} pairs"
            )));
        }
    }
    let mut covered = 0u32;
    for g in &routes.groups {
        if g.expert as usize >= n_expert {
            return Err(infer_err(format!(
                "MoE batch route expert {} out of range for {n_expert} experts",
                g.expert
            )));
        }
        if g.pair_len == 0 {
            return Err(infer_err(format!(
                "MoE batch route group for expert {} is empty",
                g.expert
            )));
        }
        if g.pair_start != covered {
            return Err(infer_err(format!(
                "MoE batch route group for expert {} starts at {} but expected contiguous start {covered}",
                g.expert, g.pair_start
            )));
        }
        covered = g
            .pair_start
            .checked_add(g.pair_len)
            .ok_or_else(|| infer_err("MoE batch route group size overflow"))?;
        if covered as usize > pairs {
            return Err(infer_err(format!(
                "MoE batch route group for expert {} ends at {covered} beyond {pairs} pairs",
                g.expert
            )));
        }
    }
    if covered as usize != pairs {
        return Err(infer_err(format!(
            "MoE batch route groups cover {covered} of {pairs} pairs"
        )));
    }
    Ok(())
}

/// Batched MoE layer FFN for `batch` tokens (up to [`CPU_BATCH_MAX`]).
///
/// Computes router logits for every token with exact row-wise matmul, plans the
/// shared routing groups, runs all selected experts grouped by expert (each
/// expert once per chunk), then combines per token in ranked order into
/// `ffn_out` (`[batch, n_embd]`). `x` is not modified; the caller adds the
/// residual.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_batch_ffn(
    gguf: &GgufFile,
    layer_prefix: &str,
    cfg: &crate::config::ModelConfig,
    norm: &[f32],
    batch: usize,
    moe: &mut MoeBatchScratch,
    ffn_out: &mut [f32],
    expert_tier: Option<&crate::expert_tier::ExpertTier>,
) -> Result<(), EngineError> {
    let n_embd = cfg.n_embd;
    let ne = cfg.n_expert;
    let ffe = cfg.n_ff_expert;
    if batch == 0 || batch > CPU_BATCH_MAX {
        return Err(infer_err(format!(
            "MoE batch FFN requires 1..={CPU_BATCH_MAX} tokens, got {batch}"
        )));
    }
    let norm_expected = batch
        .checked_mul(n_embd)
        .ok_or_else(|| infer_err("MoE batch norm size overflow"))?;
    if norm.len() != norm_expected {
        return Err(infer_err(format!(
            "MoE batch norm has {} values, expected {batch} * {n_embd}",
            norm.len()
        )));
    }
    let router_len = batch
        .checked_mul(ne)
        .ok_or_else(|| infer_err("MoE batch router size overflow"))?;
    let out_len = batch
        .checked_mul(n_embd)
        .ok_or_else(|| infer_err("MoE batch output size overflow"))?;
    if ffn_out.len() != out_len {
        return Err(infer_err(format!(
            "MoE batch output has {} values, expected {out_len}",
            ffn_out.len()
        )));
    }
    if moe.router.len() < router_len {
        return Err(infer_err(format!(
            "MoE batch router scratch has {} values, expected {router_len}",
            moe.router.len()
        )));
    }
    matmul_batch_exact_ex(
        gguf,
        &format!("{layer_prefix}ffn_gate_inp.weight"),
        norm,
        batch,
        &mut moe.router[..router_len],
    )?;
    let routes = plan_layer_routes(&moe.router[..router_len], batch, ne, cfg.n_expert_used);
    validate_batch_routes(&routes, batch, ne)?;
    let pairs = routes.pairs as usize;
    if pairs > 0 {
        if moe.pair_expert.len() < pairs {
            return Err(infer_err(format!(
                "MoE batch pair scratch has {} values, expected {pairs}",
                moe.pair_expert.len()
            )));
        }
        for g in &routes.groups {
            let start = g.pair_start as usize;
            let end = start + g.pair_len as usize;
            if end > pairs {
                return Err(infer_err("MoE route group exceeds pair count"));
            }
            for slot in &mut moe.pair_expert[start..end] {
                *slot = g.expert;
            }
        }
        let act_len = pairs
            .checked_mul(ffe)
            .ok_or_else(|| infer_err("MoE activation scratch size overflow"))?;
        let tmp_len = pairs
            .checked_mul(n_embd)
            .ok_or_else(|| infer_err("MoE expert output scratch size overflow"))?;
        if moe.act.len() < act_len || moe.tmp.len() < tmp_len {
            return Err(infer_err(
                "MoE batch expert scratch is smaller than routed pairs require",
            ));
        }
        if let Some(tier) = expert_tier {
            let layer = layer_prefix
                .strip_prefix("blk.")
                .and_then(|s| s.strip_suffix('.'))
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| {
                    infer_err(format!(
                        "MoE batch expert tier could not parse layer from prefix '{layer_prefix}'"
                    ))
                })?;
            let experts: Vec<u32> = routes.groups.iter().map(|g| g.expert).collect();
            tier.prefetch(layer, &experts)?;
            // Fetch each unique routed expert once, then dispatch all pairs
            // together through per-pair single-expert views (same cross-pair
            // task dispatch and bit-exact accumulation as the mmap path).
            let mut records = Vec::with_capacity(experts.len());
            let mut slot_of_expert = std::collections::HashMap::with_capacity(experts.len());
            for (slot, &e) in experts.iter().enumerate() {
                records.push(tier.get(layer, e as usize)?);
                slot_of_expert.insert(e, slot);
            }
            let unique_views: Vec<(MatView<'_>, MatView<'_>, MatView<'_>)> = records
                .iter()
                .map(|rec| {
                    Ok((
                        mat_view_from_bytes(rec.gate_ty, n_embd, rec.gate())?,
                        mat_view_from_bytes(rec.up_ty, n_embd, rec.up())?,
                        mat_view_from_bytes(rec.down_ty, ffe, rec.down())?,
                    ))
                })
                .collect::<Result<Vec<_>, EngineError>>()?;
            let mut pair_views = Vec::with_capacity(pairs);
            for p in 0..pairs {
                let e = moe.pair_expert[p];
                let slot = *slot_of_expert.get(&e).ok_or_else(|| {
                    infer_err(format!("MoE pair expert {e} missing from routing groups"))
                })?;
                pair_views.push(unique_views[slot]);
            }
            expert_pairs_ffn_views(
                &pair_views,
                n_embd,
                ffe,
                norm,
                batch,
                &routes.token_ids[..pairs],
                &mut moe.act[..act_len],
                &mut moe.tmp[..tmp_len],
            )?;
        } else {
            let gate_view = mat_view(gguf, &format!("{layer_prefix}ffn_gate_exps.weight"))?;
            let up_view = mat_view(gguf, &format!("{layer_prefix}ffn_up_exps.weight"))?;
            let down_view = mat_view(gguf, &format!("{layer_prefix}ffn_down_exps.weight"))?;
            expert_pairs_ffn(
                &gate_view,
                &up_view,
                &down_view,
                n_embd,
                ffe,
                norm,
                batch,
                &moe.pair_expert[..pairs],
                &routes.token_ids[..pairs],
                &mut moe.act[..act_len],
                &mut moe.tmp[..tmp_len],
            )?;
        }
        combine_ranked(
            batch,
            n_embd,
            routes.topk as usize,
            &routes.weights,
            &routes.pair_of,
            &moe.tmp[..tmp_len],
            ffn_out,
        )?;
    } else {
        ffn_out.fill(0.0);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use loki_gguf::quant_convert::encode_f32;
    use loki_gguf::GgmlType;

    use crate::config::KvCacheType;
    use crate::forward::Runner;
    use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};

    fn make_values(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = ((i.wrapping_mul(37).wrapping_add(seed * 13)) % 101) as f32;
                (v - 50.0) / 50.0
            })
            .collect()
    }

    /// The runner sums up norms and attention in another order than the reference.
    fn assert_close(actual: &[f32], expected: &[f32], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "{ctx}[{i}]: actual {a} != expected {b}"
            );
        }
    }

    fn assert_bits_eq(actual: &[f32], expected: &[f32], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{ctx}[{i}]: actual {a} ({:#010x}) != expected {b} ({:#010x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    fn prompt_of(len: usize, n_vocab: usize) -> Vec<u32> {
        (0..len).map(|i| ((i * 7 + 3) % n_vocab) as u32).collect()
    }

    #[test]
    fn matmul_batch_exact_matches_per_token_matvec_bits() {
        let cols = 256usize;
        let rows = 1024usize;
        let row_start = 12usize;
        let out_rows = 1000usize;
        for (ti, ty) in [GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q4_K]
            .into_iter()
            .enumerate()
        {
            let weights = make_values(rows * cols, 10 + ti);
            let bytes = encode_f32(&weights, ty).unwrap();
            let rb = cols / ty.block_size() * ty.type_size();
            assert_eq!(bytes.len(), rows * rb, "{ty:?}");
            let view = MatView {
                bytes: &bytes,
                rows,
                cols,
                ty,
                row_bytes: rb,
            };
            for &batch in &[1usize, 2, 7, 16] {
                let x = make_values(batch * cols, 20 + batch);
                let mut out = vec![0.0f32; batch * out_rows];
                matmul_batch_exact_view(&view, row_start, &x, batch, &mut out).unwrap();
                let mut expected = vec![0.0f32; batch * out_rows];
                for b in 0..batch {
                    matvec_view(
                        &view,
                        row_start,
                        &x[b * cols..(b + 1) * cols],
                        &mut expected[b * out_rows..(b + 1) * out_rows],
                    )
                    .unwrap();
                }
                assert_bits_eq(&out, &expected, &format!("{ty:?} batch {batch}"));
            }
        }

        // Small serial view (< PARALLEL_MIN_BYTES) also matches exactly.
        let cols = 256usize;
        let rows = 6usize;
        let weights = make_values(rows * cols, 31);
        for ty in [GgmlType::F32, GgmlType::Q8_0] {
            let bytes = encode_f32(&weights, ty).unwrap();
            let rb = cols / ty.block_size() * ty.type_size();
            let view = MatView {
                bytes: &bytes,
                rows,
                cols,
                ty,
                row_bytes: rb,
            };
            let batch = 5usize;
            let x = make_values(batch * cols, 32);
            let mut out = vec![0.0f32; batch * 3];
            matmul_batch_exact_view(&view, 2, &x, batch, &mut out).unwrap();
            let mut expected = vec![0.0f32; batch * 3];
            for b in 0..batch {
                matvec_view(
                    &view,
                    2,
                    &x[b * cols..(b + 1) * cols],
                    &mut expected[b * 3..(b + 1) * 3],
                )
                .unwrap();
            }
            assert_bits_eq(&out, &expected, &format!("small {ty:?}"));
        }
    }

    #[test]
    fn matmul_batch_exact_rejects_bad_shapes() {
        let cols = 64usize;
        let rows = 4usize;
        let weights = make_values(rows * cols, 5);
        let bytes = encode_f32(&weights, GgmlType::F32).unwrap();
        let view = MatView {
            bytes: &bytes,
            rows,
            cols,
            ty: GgmlType::F32,
            row_bytes: cols * 4,
        };
        let x_ok = vec![0.0f32; 2 * cols];
        let mut out_ok = vec![0.0f32; 2 * 2];
        assert!(matmul_batch_exact_view(&view, 0, &x_ok, 0, &mut []).is_err());
        assert!(matmul_batch_exact_view(&view, 0, &x_ok, 2, &mut vec![0.0f32; 5]).is_err());
        assert!(matmul_batch_exact_view(&view, 0, &vec![0.0f32; cols], 2, &mut out_ok).is_err());
        assert!(matmul_batch_exact_view(&view, 2, &x_ok, 2, &mut vec![0.0f32; 6]).is_err());
        // Zero output rows are rejected unless row_start is exactly at the end
        // of the matrix (an exhausted range, not silently "compute nothing").
        assert!(matmul_batch_exact_view(&view, 0, &x_ok, 2, &mut []).is_err());
        assert!(matmul_batch_exact_view(&view, 3, &x_ok, 2, &mut []).is_err());
        matmul_batch_exact_view(&view, rows, &x_ok, 2, &mut []).unwrap();
        // Valid boundary: last two rows.
        matmul_batch_exact_view(&view, 2, &x_ok, 2, &mut out_ok).unwrap();
    }

    /// Naive per-token, per-expert reference using `matvec_view` in ranked
    /// order (the historical CPU MoE FFN sequence).
    #[allow(clippy::too_many_arguments)]
    fn naive_ffn(
        gate: &MatView<'_>,
        up: &MatView<'_>,
        down: &MatView<'_>,
        n_embd: usize,
        ffe: usize,
        norm: &[f32],
        tokens: usize,
        routes: &[Vec<(u32, f32)>],
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; tokens * n_embd];
        let mut gate_buf = vec![0.0f32; ffe];
        let mut up_buf = vec![0.0f32; ffe];
        let mut act_buf = vec![0.0f32; ffe];
        let mut tmp = vec![0.0f32; n_embd];
        for t in 0..tokens {
            let x = &norm[t * n_embd..(t + 1) * n_embd];
            for &(e, w) in &routes[t] {
                let e = e as usize;
                matvec_view(gate, e * ffe, x, &mut gate_buf).unwrap();
                matvec_view(up, e * ffe, x, &mut up_buf).unwrap();
                for i in 0..ffe {
                    act_buf[i] = silu(gate_buf[i]) * up_buf[i];
                }
                matvec_view(down, e * n_embd, &act_buf, &mut tmp).unwrap();
                for i in 0..n_embd {
                    out[t * n_embd + i] += w * tmp[i];
                }
            }
        }
        out
    }

    #[test]
    fn grouped_expert_ffn_matches_naive_per_token_reference_bits() {
        // (n_embd, ffe, n_expert, source type, tokens, topk)
        let cases = [
            (64usize, 128usize, 8usize, GgmlType::F32, 1usize, 2usize),
            (64, 128, 8, GgmlType::F32, 8, 2),
            (64, 128, 8, GgmlType::F32, 8, 4),
            (64, 128, 8, GgmlType::Q8_0, 8, 2),
            (64, 128, 8, GgmlType::F16, 3, 4),
            (256, 256, 4, GgmlType::Q4_K, 1, 2),
            (256, 256, 4, GgmlType::Q4_K, 8, 2),
            (256, 256, 4, GgmlType::Q4_K, 8, 4),
            // Single-token case large enough for both fused phases to cross
            // MOE_PARALLEL_MIN_BYTES (exercises the parallel fused path with
            // tokens=1; compared against the serial naive reference below).
            (256, 512, 4, GgmlType::F32, 1, 2),
        ];
        let mut single_token_parallel_cases = 0usize;
        for (ci, &(n_embd, ffe, ne, ty, tokens, topk)) in cases.iter().enumerate() {
            let gate_w = make_values(ne * ffe * n_embd, 100 + ci);
            let up_w = make_values(ne * ffe * n_embd, 200 + ci);
            let down_w = make_values(ne * n_embd * ffe, 300 + ci);
            let gate_b = encode_f32(&gate_w, ty).unwrap();
            let up_b = encode_f32(&up_w, ty).unwrap();
            let down_b = encode_f32(&down_w, ty).unwrap();
            let row_e = n_embd / ty.block_size() * ty.type_size();
            let row_ffe = ffe / ty.block_size() * ty.type_size();
            let gate = MatView {
                bytes: &gate_b,
                rows: ne * ffe,
                cols: n_embd,
                ty,
                row_bytes: row_e,
            };
            let up = MatView {
                bytes: &up_b,
                rows: ne * ffe,
                cols: n_embd,
                ty,
                row_bytes: row_e,
            };
            let down = MatView {
                bytes: &down_b,
                rows: ne * n_embd,
                cols: ffe,
                ty,
                row_bytes: row_ffe,
            };
            let norm = make_values(tokens * n_embd, 400 + ci);

            // Ranked routes with distinct experts per token and weights that
            // are normalized in ranked order.
            let mut routes: Vec<Vec<(u32, f32)>> = Vec::with_capacity(tokens);
            for t in 0..tokens {
                let mut picks: Vec<(u32, f32)> = (0..topk)
                    .map(|k| {
                        let e = ((t * 3 + k * 5 + ci) % ne) as u32;
                        let w = 1.0 / (k as f32 + 1.0);
                        (e, w)
                    })
                    .collect();
                let wsum: f32 = picks.iter().map(|&(_, w)| w).sum();
                for item in picks.iter_mut() {
                    item.1 /= wsum;
                }
                routes.push(picks);
            }
            // Group pairs by ascending expert then ascending token (the
            // `plan_layer_routes` layout).
            let pairs = tokens * topk;
            let mut pair_expert = Vec::with_capacity(pairs);
            let mut pair_token = Vec::with_capacity(pairs);
            let mut weights = vec![0.0f32; pairs];
            let mut pair_of = vec![0u32; pairs];
            for e in 0..ne {
                for (t, picks) in routes.iter().enumerate() {
                    for (rank, &(pe, w)) in picks.iter().enumerate() {
                        if pe as usize == e {
                            let pos = pair_expert.len() as u32;
                            pair_expert.push(e as u32);
                            pair_token.push(t as u32);
                            let orig = t * topk + rank;
                            pair_of[orig] = pos;
                            weights[orig] = w;
                        }
                    }
                }
            }
            assert_eq!(pair_expert.len(), pairs);

            // Track that at least one single-token case actually triggers both
            // parallel fused phases (same work formula as expert_pairs_ffn).
            let work1 = pairs.saturating_mul(
                ffe.saturating_mul(row_e)
                    .saturating_add(ffe.saturating_mul(row_e)),
            );
            let work2 = pairs.saturating_mul(n_embd.saturating_mul(row_ffe));
            if tokens == 1
                && pairs > 1
                && work1 >= MOE_PARALLEL_MIN_BYTES
                && work2 >= MOE_PARALLEL_MIN_BYTES
            {
                single_token_parallel_cases += 1;
            }

            let mut act = vec![0.0f32; pairs * ffe];
            let mut tmp = vec![0.0f32; pairs * n_embd];
            expert_pairs_ffn(
                &gate,
                &up,
                &down,
                n_embd,
                ffe,
                &norm,
                tokens,
                &pair_expert,
                &pair_token,
                &mut act,
                &mut tmp,
            )
            .unwrap();
            let mut grouped = vec![0.0f32; tokens * n_embd];
            combine_ranked(tokens, n_embd, topk, &weights, &pair_of, &tmp, &mut grouped).unwrap();
            let expected = naive_ffn(&gate, &up, &down, n_embd, ffe, &norm, tokens, &routes);
            assert_bits_eq(
                &grouped,
                &expected,
                &format!("case {ci} {ty:?} tokens={tokens} topk={topk}"),
            );

            // Single-token decode layout: pairs in ranked order with identity
            // `pair_of` must match the same reference bitwise.
            if tokens == 1 {
                let mut dec_expert = Vec::new();
                let mut dec_weights = Vec::new();
                for &(e, w) in &routes[0] {
                    dec_expert.push(e);
                    dec_weights.push(w);
                }
                let dec_token = vec![0u32; dec_expert.len()];
                let dec_pair_of: Vec<u32> = (0..dec_expert.len() as u32).collect();
                let mut dec_act = vec![0.0f32; dec_expert.len() * ffe];
                let mut dec_tmp = vec![0.0f32; dec_expert.len() * n_embd];
                expert_pairs_ffn(
                    &gate,
                    &up,
                    &down,
                    n_embd,
                    ffe,
                    &norm,
                    1,
                    &dec_expert,
                    &dec_token,
                    &mut dec_act,
                    &mut dec_tmp,
                )
                .unwrap();
                let mut decode_out = vec![0.0f32; n_embd];
                combine_ranked(
                    1,
                    n_embd,
                    dec_expert.len(),
                    &dec_weights,
                    &dec_pair_of,
                    &dec_tmp,
                    &mut decode_out,
                )
                .unwrap();
                assert_bits_eq(
                    &decode_out,
                    &expected[..n_embd],
                    &format!("decode layout case {ci} {ty:?}"),
                );
            }
        }
        assert!(
            single_token_parallel_cases >= 1,
            "expected at least one single-token parallel fused-phase case"
        );
        eprintln!(
            "grouped expert FFN cases passed; single-token parallel fused-phase cases: {single_token_parallel_cases}"
        );
    }

    #[test]
    fn expert_ffn_and_combine_validate_bounds() {
        let n_embd = 64usize;
        let ffe = 128usize;
        let ne = 4usize;
        let ty = GgmlType::F32;
        let gate_b = encode_f32(&make_values(ne * ffe * n_embd, 1), ty).unwrap();
        let up_b = encode_f32(&make_values(ne * ffe * n_embd, 2), ty).unwrap();
        let down_b = encode_f32(&make_values(ne * n_embd * ffe, 3), ty).unwrap();
        let gate = MatView {
            bytes: &gate_b,
            rows: ne * ffe,
            cols: n_embd,
            ty,
            row_bytes: n_embd * 4,
        };
        let up = MatView {
            bytes: &up_b,
            rows: ne * ffe,
            cols: n_embd,
            ty,
            row_bytes: n_embd * 4,
        };
        let down = MatView {
            bytes: &down_b,
            rows: ne * n_embd,
            cols: ffe,
            ty,
            row_bytes: ffe * 4,
        };
        let norm = vec![0.5f32; n_embd];
        let mut act = vec![0.0f32; ffe];
        let mut tmp = vec![0.0f32; n_embd];

        // Expert index out of range.
        assert!(expert_pairs_ffn(
            &gate,
            &up,
            &down,
            n_embd,
            ffe,
            &norm,
            1,
            &[ne as u32],
            &[0],
            &mut act,
            &mut tmp,
        )
        .is_err());
        // Token index out of range.
        assert!(expert_pairs_ffn(
            &gate,
            &up,
            &down,
            n_embd,
            ffe,
            &norm,
            1,
            &[0],
            &[1],
            &mut act,
            &mut tmp,
        )
        .is_err());
        // Scratch / norm length errors.
        assert!(expert_pairs_ffn(
            &gate,
            &up,
            &down,
            n_embd,
            ffe,
            &norm[..n_embd - 1],
            1,
            &[0],
            &[0],
            &mut act,
            &mut tmp,
        )
        .is_err());
        assert!(expert_pairs_ffn(
            &gate,
            &up,
            &down,
            n_embd,
            ffe,
            &norm,
            1,
            &[0],
            &[0],
            &mut act[..ffe - 1],
            &mut tmp,
        )
        .is_err());
        // Pair arrays with different lengths.
        assert!(expert_pairs_ffn(
            &gate,
            &up,
            &down,
            n_embd,
            ffe,
            &norm,
            1,
            &[0, 1],
            &[0],
            &mut act,
            &mut tmp,
        )
        .is_err());

        // Zero routed pairs is a no-op only after the token/norm/scratch
        // contract has been validated.
        let no_pairs: [u32; 0] = [];
        assert!(expert_pairs_ffn(
            &gate,
            &up,
            &down,
            n_embd,
            ffe,
            &[],
            1,
            &no_pairs,
            &no_pairs,
            &mut [],
            &mut [],
        )
        .is_err());
        assert!(expert_pairs_ffn(
            &gate,
            &up,
            &down,
            n_embd,
            ffe,
            &norm,
            0,
            &no_pairs,
            &no_pairs,
            &mut [],
            &mut [],
        )
        .is_err());
        assert!(expert_pairs_ffn(
            &gate,
            &up,
            &down,
            n_embd,
            ffe,
            &norm[..n_embd - 1],
            1,
            &no_pairs,
            &no_pairs,
            &mut [],
            &mut [],
        )
        .is_err());
        expert_pairs_ffn(
            &gate,
            &up,
            &down,
            n_embd,
            ffe,
            &norm,
            1,
            &no_pairs,
            &no_pairs,
            &mut [],
            &mut [],
        )
        .unwrap();

        // Combine bounds: pair index beyond tmp, wrong route array lengths,
        // wrong output length.
        let mut out = vec![0.0f32; n_embd];
        assert!(combine_ranked(1, n_embd, 1, &[1.0], &[2], &tmp, &mut out).is_err());
        assert!(combine_ranked(1, n_embd, 1, &[1.0, 2.0], &[0], &tmp, &mut out).is_err());
        assert!(combine_ranked(1, n_embd, 1, &[1.0], &[0], &tmp, &mut out[..n_embd - 1]).is_err());
        combine_ranked(1, n_embd, 1, &[1.0], &[0], &tmp, &mut out).unwrap();
    }

    #[test]
    fn validate_batch_routes_rejects_inconsistent_plans() {
        use crate::moe::MoeExpertGroup;

        // batch=2, topk=2, 4 experts:
        // token0 -> [2, 0], token1 -> [2, 1]
        // grouped pairs: expert0:[t0], expert1:[t1], expert2:[t0,t1]
        let valid = MoeLayerRoutes {
            topk: 2,
            tokens: 2,
            pairs: 4,
            token_ids: vec![0, 1, 0, 1],
            pair_of: vec![2, 0, 3, 1],
            weights: vec![0.6, 0.4, 0.7, 0.3],
            groups: vec![
                MoeExpertGroup {
                    expert: 0,
                    pair_start: 0,
                    pair_len: 1,
                },
                MoeExpertGroup {
                    expert: 1,
                    pair_start: 1,
                    pair_len: 1,
                },
                MoeExpertGroup {
                    expert: 2,
                    pair_start: 2,
                    pair_len: 2,
                },
            ],
        };
        validate_batch_routes(&valid, 2, 4).unwrap();

        let mut bad = valid.clone();
        bad.tokens = 1;
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.topk = 1;
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.pairs = 3;
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.token_ids.pop();
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.pair_of.pop();
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.weights.pop();
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.token_ids[2] = 2; // out of range for batch=2
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.pair_of[0] = 4; // out of range for 4 pairs
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.groups[1].pair_start = 2; // gap / non-contiguous
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.groups[2].pair_len = 1; // leaves pair 3 uncovered
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.groups[2].expert = 4; // out of range for 4 experts
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.groups[0].pair_len = 0; // empty group
        assert!(validate_batch_routes(&bad, 2, 4).is_err());

        let mut bad = valid.clone();
        bad.groups[2].pair_len = 3; // overruns pair count
        assert!(validate_batch_routes(&bad, 2, 4).is_err());
    }

    fn ref_rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let n = x.len();
        let mut ss = 0f32;
        for &v in x {
            ss += v * v;
        }
        let scale = 1.0 / (ss / n as f32 + eps).sqrt();
        (0..n).map(|i| x[i] * scale * w[i]).collect()
    }

    fn ref_silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn ref_rope(
        v: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freqs: &[f32],
        adjacent_pairs: bool,
    ) {
        let half = rope_dim / 2;
        if adjacent_pairs {
            for head in v.chunks_exact_mut(head_dim) {
                let source = head.to_vec();
                for i in 0..half {
                    head[i] = source[2 * i];
                    head[i + half] = source[2 * i + 1];
                }
            }
        }
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..half {
                let theta = pos as f64 * freqs[i] as f64;
                let (sin, cos) = theta.sin_cos();
                let c = cos as f32;
                let s = sin as f32;
                let x0 = v[base + i];
                let x1 = v[base + i + half];
                v[base + i] = x0 * c - x1 * s;
                v[base + i + half] = x0 * s + x1 * c;
            }
        }
    }

    fn ref_softmax(v: &mut [f32]) {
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

    /// Independent full-forward reference implementing the historical
    /// token-by-token CPU MoE sequence directly from GGUF rows (`matvec_view`
    /// per projection, old per-expert FFN loop, manual f16 KV attention,
    /// ranked `ffn_out += w * tmp`, output norm/head and logit transforms).
    /// Shares no Runner wiring, so a bug common to the optimized single-token
    /// and batched paths still fails the test.
    fn ref_forward_logits(
        gguf: &loki_gguf::GgufFile,
        cfg: &crate::config::ModelConfig,
        tokens: &[u32],
    ) -> Vec<Vec<f32>> {
        let n_embd = cfg.n_embd;
        let n_layer = cfg.n_layer;
        let kd = cfg.key_len;
        let vd = cfg.value_len;
        let kv_dim = cfg.n_head_kv * kd;
        let v_dim = cfg.n_head_kv * vd;
        let q_dim = cfg.n_head * kd;
        let o_dim = cfg.n_head * vd;
        let ffe = cfg.n_ff_expert;
        let ne = cfg.n_expert;
        let (freqs, _) = crate::forward::build_rope_freqs(cfg);
        let mut k_cache: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_layer];
        let mut v_cache: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_layer];
        let mut out = Vec::with_capacity(tokens.len());
        for (pos, &token) in tokens.iter().enumerate() {
            let mut x = gguf
                .tensor_row_f32("token_embd.weight", token as usize)
                .unwrap();
            assert_eq!(x.len(), n_embd);
            for l in 0..n_layer {
                let lp = format!("blk.{l}.");
                let attn_norm = gguf.tensor_f32(&format!("{lp}attn_norm.weight")).unwrap();
                let norm = ref_rmsnorm(&x, &attn_norm, cfg.rms_eps);
                let mut q = vec![0f32; q_dim];
                let mut k = vec![0f32; kv_dim];
                let mut v = vec![0f32; v_dim];
                let qv = mat_view(gguf, &format!("{lp}attn_q.weight")).unwrap();
                let kv = mat_view(gguf, &format!("{lp}attn_k.weight")).unwrap();
                let vv = mat_view(gguf, &format!("{lp}attn_v.weight")).unwrap();
                matvec_view(&qv, 0, &norm, &mut q).unwrap();
                matvec_view(&kv, 0, &norm, &mut k).unwrap();
                matvec_view(&vv, 0, &norm, &mut v).unwrap();
                ref_rope(
                    &mut q,
                    cfg.n_head,
                    kd,
                    cfg.rope_dim,
                    pos,
                    &freqs,
                    cfg.rope_adjacent_pairs,
                );
                ref_rope(
                    &mut k,
                    cfg.n_head_kv,
                    kd,
                    cfg.rope_dim,
                    pos,
                    &freqs,
                    cfg.rope_adjacent_pairs,
                );
                k_cache[l].push(
                    k.iter()
                        .map(|&val| half::f16::from_f32(val).to_f32())
                        .collect(),
                );
                v_cache[l].push(
                    v.iter()
                        .map(|&val| half::f16::from_f32(val).to_f32())
                        .collect(),
                );
                let scale = 1.0 / (kd as f32).sqrt();
                let n = pos + 1;
                let group = cfg.gqa_group();
                let mut attn = vec![0f32; o_dim];
                for h in 0..cfg.n_head {
                    let kvh = h / group;
                    let qh = &q[h * kd..(h + 1) * kd];
                    let mut scores = vec![0f32; n];
                    for t in 0..n {
                        let kb = &k_cache[l][t][kvh * kd..(kvh + 1) * kd];
                        let mut dot = 0f32;
                        for i in 0..kd {
                            dot += qh[i] * kb[i];
                        }
                        scores[t] = dot * scale;
                    }
                    ref_softmax(&mut scores);
                    let oh = &mut attn[h * vd..(h + 1) * vd];
                    oh.fill(0.0);
                    for t in 0..n {
                        let w = scores[t];
                        if w == 0.0 {
                            continue;
                        }
                        let vb = &v_cache[l][t][kvh * vd..(kvh + 1) * vd];
                        for i in 0..vd {
                            oh[i] += w * vb[i];
                        }
                    }
                }
                let mut attn_out = vec![0f32; n_embd];
                let ov = mat_view(gguf, &format!("{lp}attn_output.weight")).unwrap();
                matvec_view(&ov, 0, &attn, &mut attn_out).unwrap();
                for i in 0..n_embd {
                    x[i] += attn_out[i];
                }

                let ffn_norm = gguf.tensor_f32(&format!("{lp}ffn_norm.weight")).unwrap();
                let norm2 = ref_rmsnorm(&x, &ffn_norm, cfg.rms_eps);
                let mut router_logits = vec![0f32; ne];
                let rv = mat_view(gguf, &format!("{lp}ffn_gate_inp.weight")).unwrap();
                matvec_view(&rv, 0, &norm2, &mut router_logits).unwrap();
                let mut routes: Vec<(u32, f32)> = Vec::new();
                crate::moe::route_logits(&mut router_logits, cfg.n_expert_used, &mut routes);
                let gate_view = mat_view(gguf, &format!("{lp}ffn_gate_exps.weight")).unwrap();
                let up_view = mat_view(gguf, &format!("{lp}ffn_up_exps.weight")).unwrap();
                let down_view = mat_view(gguf, &format!("{lp}ffn_down_exps.weight")).unwrap();
                let mut gate_buf = vec![0f32; ffe];
                let mut up_buf = vec![0f32; ffe];
                let mut act_buf = vec![0f32; ffe];
                let mut tmp = vec![0f32; n_embd];
                let mut ffn_out = vec![0f32; n_embd];
                for &(e, w) in &routes {
                    let e = e as usize;
                    matvec_view(&gate_view, e * ffe, &norm2, &mut gate_buf).unwrap();
                    matvec_view(&up_view, e * ffe, &norm2, &mut up_buf).unwrap();
                    for i in 0..ffe {
                        act_buf[i] = ref_silu(gate_buf[i]) * up_buf[i];
                    }
                    matvec_view(&down_view, e * n_embd, &act_buf, &mut tmp).unwrap();
                    for i in 0..n_embd {
                        ffn_out[i] += w * tmp[i];
                    }
                }
                for i in 0..n_embd {
                    x[i] += ffn_out[i];
                }
            }
            let output_norm = gguf.tensor_f32("output_norm.weight").unwrap();
            let norm = ref_rmsnorm(&x, &output_norm, cfg.rms_eps);
            let head_name = if gguf.tensor("output.weight").is_some() {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            let head_view = mat_view(gguf, head_name).unwrap();
            let mut logits = vec![0f32; cfg.n_vocab];
            matvec_view(&head_view, 0, &norm, &mut logits).unwrap();
            if let Some(s) = cfg.logit_scale {
                for val in logits.iter_mut() {
                    *val *= s;
                }
            }
            if let Some(cap) = cfg.final_logit_softcap {
                for val in logits.iter_mut() {
                    *val = cap * (*val / cap).tanh();
                }
            }
            out.push(logits);
        }
        out
    }

    #[test]
    fn moe_cpu_independent_full_forward_reference_matches_runner() {
        let tiny = |tied: bool, scale: Option<f32>, softcap: Option<f32>| TinyMoeSpec {
            n_layer: 1,
            n_expert: 4,
            n_expert_used: 2,
            n_embd: 8,
            n_ff_expert: 16,
            n_head: 1,
            n_head_kv: 1,
            key_len: 8,
            value_len: 8,
            rope_dim: 8,
            n_vocab: 16,
            context_length: 32,
            tied_output: tied,
            logit_scale: scale,
            final_logit_softcap: softcap,
            ..TinyMoeSpec::small("mixtral", GgmlType::F32)
        };
        for (tag, spec) in [
            ("tiny-plain", tiny(false, None, None)),
            ("tiny-tied-transforms", tiny(true, Some(0.75), Some(10.0))),
        ] {
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            let gguf = Arc::new(gguf);
            if spec.tied_output {
                assert!(gguf.tensor("output.weight").is_none());
            } else {
                assert!(gguf.tensor("output.weight").is_some());
            }
            assert_eq!(cfg.logit_scale, spec.logit_scale);
            assert_eq!(cfg.final_logit_softcap, spec.final_logit_softcap);
            let prompt = vec![1u32, 2, 3, 4, 5];
            let expected = ref_forward_logits(&gguf, &cfg, &prompt);
            let capacity = 32usize;

            // Single-token decode loop vs independent reference.
            let mut dec =
                Runner::new(Arc::clone(&gguf), cfg.clone(), capacity, KvCacheType::F16).unwrap();
            for (i, &token) in prompt.iter().enumerate() {
                let logits = dec.forward_token(token, i).unwrap();
                assert_close(
                    logits,
                    &expected[i],
                    &format!("{tag} independent ref decode pos {i}"),
                );
            }
            // Batched prefill last logits vs independent reference.
            let mut pre =
                Runner::new(Arc::clone(&gguf), cfg.clone(), capacity, KvCacheType::F16).unwrap();
            let last = pre.prefill_batch(&prompt, 0, true).unwrap().unwrap();
            assert_close(
                &last,
                expected.last().unwrap(),
                &format!("{tag} independent ref prefill"),
            );
            // Batched verify rows vs independent reference.
            let mut ver =
                Runner::new(Arc::clone(&gguf), cfg.clone(), capacity, KvCacheType::F16).unwrap();
            let rows = ver.verify_batch(&prompt, 0).unwrap();
            let flat: Vec<f32> = expected.iter().flatten().copied().collect();
            assert_close(&rows, &flat, &format!("{tag} independent ref verify"));
        }
    }

    #[test]
    fn moe_cpu_tied_output_and_logit_transforms_match_reference_bits() {
        for (tag, mut spec) in [
            (
                "qwen3moe-tied-f32",
                TinyMoeSpec::small("qwen3moe", GgmlType::F32),
            ),
            (
                "mixtral-tied-q8",
                TinyMoeSpec::small("mixtral", GgmlType::Q8_0),
            ),
        ] {
            spec.tied_output = true;
            spec.logit_scale = Some(0.8);
            spec.final_logit_softcap = Some(15.0);
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            assert!(gguf.tensor("output.weight").is_none());
            assert_eq!(cfg.logit_scale, Some(0.8));
            assert_eq!(cfg.final_logit_softcap, Some(15.0));
            let gguf = Arc::new(gguf);
            let prompt = prompt_of(40, cfg.n_vocab);
            for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
                assert_prefill_matches_reference(
                    &gguf,
                    &cfg,
                    kv_type,
                    &prompt,
                    &format!("{tag} {kv_type:?}"),
                );
                assert_prefix_matches_reference(
                    &gguf,
                    &cfg,
                    kv_type,
                    1,
                    &prompt,
                    &format!("{tag} {kv_type:?} prefix"),
                );
            }
        }
    }

    fn assert_prefill_matches_reference(
        gguf: &Arc<loki_gguf::GgufFile>,
        cfg: &crate::config::ModelConfig,
        kv_type: KvCacheType,
        prompt: &[u32],
        tag: &str,
    ) {
        let capacity = 192usize;
        let last = {
            let mut cand = Runner::new(Arc::clone(gguf), cfg.clone(), capacity, kv_type).unwrap();
            let last = cand.prefill_batch(prompt, 0, true).unwrap().unwrap();
            let cand_kv = cand.snapshot_kv_prefix(prompt.len()).unwrap();
            let mut reference =
                Runner::new(Arc::clone(gguf), cfg.clone(), capacity, kv_type).unwrap();
            let mut ref_last = Vec::new();
            for (i, &token) in prompt.iter().enumerate() {
                ref_last = reference.forward_token(token, i).unwrap().to_vec();
            }
            assert_bits_eq(&last, &ref_last, &format!("{tag} prefill logits"));
            assert_eq!(
                cand_kv,
                reference.snapshot_kv_prefix(prompt.len()).unwrap(),
                "{tag} prefill KV snapshot"
            );
            assert_eq!(cand.position(), prompt.len());
            last
        };
        let _ = last;

        // verify_batch returns every row; compare against per-token logits.
        let mut cand_v = Runner::new(Arc::clone(gguf), cfg.clone(), capacity, kv_type).unwrap();
        let rows = cand_v.verify_batch(prompt, 0).unwrap();
        let cand_v_kv = cand_v.snapshot_kv_prefix(prompt.len()).unwrap();
        let mut reference_v =
            Runner::new(Arc::clone(gguf), cfg.clone(), capacity, kv_type).unwrap();
        let mut expected = Vec::with_capacity(prompt.len() * cfg.n_vocab);
        for (i, &token) in prompt.iter().enumerate() {
            let logits = reference_v.forward_token(token, i).unwrap();
            assert_eq!(logits.len(), cfg.n_vocab);
            expected.extend_from_slice(logits);
        }
        assert_bits_eq(&rows, &expected, &format!("{tag} verify logits"));
        assert_eq!(
            cand_v_kv,
            reference_v.snapshot_kv_prefix(prompt.len()).unwrap(),
            "{tag} verify KV snapshot"
        );
    }

    fn assert_prefix_matches_reference(
        gguf: &Arc<loki_gguf::GgufFile>,
        cfg: &crate::config::ModelConfig,
        kv_type: KvCacheType,
        n_layers: usize,
        prompt: &[u32],
        tag: &str,
    ) {
        let capacity = 192usize;
        let mut cand = Runner::new(Arc::clone(gguf), cfg.clone(), capacity, kv_type).unwrap();
        let hidden = cand
            .forward_prefix_hidden_batch(prompt, 0, n_layers)
            .unwrap();
        let cand_kv = cand.snapshot_kv_prefix(prompt.len()).unwrap();
        let mut reference = Runner::new(Arc::clone(gguf), cfg.clone(), capacity, kv_type).unwrap();
        let mut expected = Vec::with_capacity(prompt.len() * cfg.n_embd);
        for (i, &token) in prompt.iter().enumerate() {
            let h = reference.forward_prefix_hidden(token, i, n_layers).unwrap();
            expected.extend_from_slice(&h);
        }
        assert_bits_eq(&hidden, &expected, &format!("{tag} prefix hidden"));
        assert_eq!(
            cand_kv,
            reference.snapshot_kv_prefix(prompt.len()).unwrap(),
            "{tag} prefix KV snapshot"
        );
        assert_eq!(cand.position(), prompt.len());
    }

    #[test]
    fn moe_cpu_batch_prefill_verify_and_prefix_match_per_token_bits() {
        let mut combos = 0usize;
        for arch in ["qwen3moe", "mixtral"] {
            for ty in [GgmlType::F32, GgmlType::Q8_0, GgmlType::Q4_K] {
                let spec = if ty == GgmlType::Q4_K {
                    TinyMoeSpec::q4k(arch)
                } else {
                    TinyMoeSpec::small(arch, ty)
                };
                let (gguf, cfg) =
                    write_tiny_moe_model_in_memory(&format!("cpu-moe-{arch}-{ty:?}"), &spec);
                let gguf = Arc::new(gguf);
                for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
                    let lengths: &[usize] = if ty == GgmlType::Q4_K {
                        &[1, 33, 40]
                    } else {
                        &[1, 7, 32, 33, 65]
                    };
                    for &len in lengths {
                        let prompt = prompt_of(len, cfg.n_vocab);
                        let tag = format!("{arch} {ty:?} {kv_type:?} len={len}");
                        assert_prefill_matches_reference(&gguf, &cfg, kv_type, &prompt, &tag);
                        combos += 1;
                    }
                    let prompt = prompt_of(33, cfg.n_vocab);
                    for n_layers in [0usize, 1, cfg.n_layer] {
                        assert_prefix_matches_reference(
                            &gguf,
                            &cfg,
                            kv_type,
                            n_layers,
                            &prompt,
                            &format!("{arch} {ty:?} {kv_type:?} prefix layers={n_layers}"),
                        );
                        combos += 1;
                    }
                }
            }
        }
        eprintln!("checked {combos} MoE fixture prefill/verify/prefix parity combos");
    }

    #[test]
    fn moe_cpu_prefix_cache_and_decode_match_reference_bits() {
        // Exercise nonzero start positions / chunked tails after a prefix, and
        // single-token decode vs batch/verify on every source quant type.
        for (arch, ty, spec) in [
            (
                "qwen3moe",
                GgmlType::F32,
                TinyMoeSpec::small("qwen3moe", GgmlType::F32),
            ),
            (
                "mixtral",
                GgmlType::Q8_0,
                TinyMoeSpec::small("mixtral", GgmlType::Q8_0),
            ),
            ("qwen3moe", GgmlType::Q4_K, TinyMoeSpec::q4k("qwen3moe")),
        ] {
            let (gguf, cfg) =
                write_tiny_moe_model_in_memory(&format!("cpu-moe-prefix-{arch}-{ty:?}"), &spec);
            let gguf = Arc::new(gguf);
            let prefix = prompt_of(5, cfg.n_vocab);
            let tail = prompt_of(40, cfg.n_vocab);
            for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
                let capacity = 192usize;
                let mut cand =
                    Runner::new(Arc::clone(&gguf), cfg.clone(), capacity, kv_type).unwrap();
                let mut reference =
                    Runner::new(Arc::clone(&gguf), cfg.clone(), capacity, kv_type).unwrap();
                for (i, &token) in prefix.iter().enumerate() {
                    cand.forward_token_no_logits(token, i).unwrap();
                    reference.forward_token_no_logits(token, i).unwrap();
                }
                let last = cand
                    .prefill_batch(&tail, prefix.len(), true)
                    .unwrap()
                    .unwrap();
                let mut ref_last = Vec::new();
                for (j, &token) in tail.iter().enumerate() {
                    ref_last = reference
                        .forward_token(token, prefix.len() + j)
                        .unwrap()
                        .to_vec();
                }
                let tag = format!("{arch} {ty:?} {kv_type:?}");
                assert_bits_eq(&last, &ref_last, &format!("{tag} prefix+prefill logits"));
                assert_eq!(
                    cand.snapshot_kv_prefix(prefix.len() + tail.len()).unwrap(),
                    reference
                        .snapshot_kv_prefix(prefix.len() + tail.len())
                        .unwrap(),
                    "{tag} prefix+prefill KV snapshot"
                );

                // Single-token decode at the next position vs verify_batch and
                // prefill_batch for the same token.
                let pos = prefix.len() + tail.len();
                let tok = prompt_of(1, cfg.n_vocab)[0];
                let dec = cand.forward_token(tok, pos).unwrap().to_vec();
                let mut cand_verify =
                    Runner::new(Arc::clone(&gguf), cfg.clone(), capacity, kv_type).unwrap();
                for (i, &token) in prefix.iter().chain(tail.iter()).enumerate() {
                    cand_verify.forward_token_no_logits(token, i).unwrap();
                }
                let rows = cand_verify.verify_batch(&[tok], pos).unwrap();
                assert_bits_eq(&dec, &rows, &format!("{tag} decode vs verify row"));
                let mut cand_prefill =
                    Runner::new(Arc::clone(&gguf), cfg.clone(), capacity, kv_type).unwrap();
                for (i, &token) in prefix.iter().chain(tail.iter()).enumerate() {
                    cand_prefill.forward_token_no_logits(token, i).unwrap();
                }
                let p_last = cand_prefill
                    .prefill_batch(&[tok], pos, true)
                    .unwrap()
                    .unwrap();
                assert_bits_eq(&dec, &p_last, &format!("{tag} decode vs prefill single"));

                // A reference decode at the same position must agree too.
                let mut ref_dec_runner =
                    Runner::new(Arc::clone(&gguf), cfg.clone(), capacity, kv_type).unwrap();
                for (i, &token) in prefix.iter().chain(tail.iter()).enumerate() {
                    ref_dec_runner.forward_token_no_logits(token, i).unwrap();
                }
                let ref_dec = ref_dec_runner.forward_token(tok, pos).unwrap().to_vec();
                assert_bits_eq(&dec, &ref_dec, &format!("{tag} decode reference"));
            }
        }
    }

    #[test]
    fn moe_cpu_topk4_all_experts_and_small_expert_counts_match_reference() {
        // topk=4 over 8 experts, all-experts topk=4 over 4 experts, and
        // topk=2 over 2 experts (every token hits both experts).
        let mut topk4_f32 = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        topk4_f32.n_expert_used = 4;
        let mut topk4_q8 = TinyMoeSpec::small("mixtral", GgmlType::Q8_0);
        topk4_q8.n_expert_used = 4;
        let mut all4 = TinyMoeSpec::small_for_graph(GgmlType::F32, 64, 128, 4);
        all4.n_expert_used = 4;
        let mut ne2 = TinyMoeSpec::small("qwen3moe", GgmlType::Q8_0);
        ne2.n_expert = 2;
        ne2.n_expert_used = 2;
        for (tag, spec) in [
            ("topk4-f32", topk4_f32),
            ("topk4-q8", topk4_q8),
            ("all4-f32", all4),
            ("ne2-q8", ne2),
        ] {
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            let gguf = Arc::new(gguf);
            assert_eq!(cfg.n_expert_used.min(cfg.n_expert), spec.n_expert_used);
            let prompt = prompt_of(40, cfg.n_vocab);
            for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
                assert_prefill_matches_reference(
                    &gguf,
                    &cfg,
                    kv_type,
                    &prompt,
                    &format!("{tag} {kv_type:?}"),
                );
                assert_prefix_matches_reference(
                    &gguf,
                    &cfg,
                    kv_type,
                    1,
                    &prompt,
                    &format!("{tag} {kv_type:?} prefix"),
                );
            }
        }
    }

    #[test]
    fn moe_scratch_sizing_detects_overflow_and_dense_is_none() {
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (_gguf, cfg) = write_tiny_moe_model_in_memory("scratch-size", &spec);
        assert!(batch_scratch_lens(&cfg).unwrap().is_some());
        let mut dense = cfg.clone();
        dense.n_expert = 0;
        dense.n_expert_used = 0;
        dense.n_ff_expert = 0;
        assert!(batch_scratch_lens(&dense).unwrap().is_none());

        let mut huge_act = cfg.clone();
        huge_act.n_ff_expert = usize::MAX / 2;
        let err = batch_scratch_lens(&huge_act).unwrap_err();
        assert!(
            matches!(err, EngineError::Inference(ref m) if m.contains("overflow")),
            "unexpected error: {err}"
        );
        let mut huge_router = cfg.clone();
        huge_router.n_expert = usize::MAX / 2;
        let err = batch_scratch_lens(&huge_router).unwrap_err();
        assert!(
            matches!(err, EngineError::Inference(ref m) if m.contains("overflow")),
            "unexpected error: {err}"
        );
    }

    /// Writes the synthetic Q4_K MoE fixture used for CLI CPU MoE timing
    /// (baseline vs optimized binary). Not run by default:
    /// `cargo test --release -p loki-engine write_synthetic_moe_bench_fixture -- --ignored --nocapture`
    #[test]
    #[ignore = "writes a synthetic MoE GGUF for manual CLI benchmarking"]
    fn write_synthetic_moe_bench_fixture() {
        let spec = TinyMoeSpec {
            n_layer: 4,
            n_expert: 8,
            n_expert_used: 2,
            n_embd: 256,
            n_ff_expert: 768,
            n_head: 4,
            n_head_kv: 2,
            key_len: 64,
            value_len: 64,
            rope_dim: 64,
            n_vocab: 128,
            context_length: 256,
            byte_vocab: true,
            ..TinyMoeSpec::q4k("qwen3moe")
        };
        let path = std::env::var_os("LOKI_SYNTH_MOE_OUT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("loki-synth-moe-q4k-bench.gguf"));
        crate::test_support::write_tiny_moe_model_to(&path, &spec);
        eprintln!("wrote synthetic MoE bench fixture: {}", path.display());
    }
}
