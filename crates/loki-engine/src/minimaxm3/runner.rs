//! CPU forward pass for MiniMax-M3.1-Flash (`minimaxm31_sakura`).

use std::sync::Arc;

use loki_gguf::{GgufFile, TensorInfo};
use serde::{Deserialize, Serialize};

use crate::config::KvCacheType;
use crate::cpu_moe::matmul_batch_exact_view;
use crate::forward::{mat_view, matvec_view};
use crate::host_experts::{
    default_host_expert_budget_mib, release_mapping, EvalScratch, ExpertActivation, ExpertLayer,
    HostExperts, RoutedExpert,
};
use crate::keeps::{as_bytes, HostRows, InMemory, Keeps, Marks, Memory};
#[cfg(feature = "gpu")]
use crate::keeps::{InVram, Rows, Vram};
use crate::memory::{effective_low_memory, HostMemory};
use crate::minimaxm3::config::MinimaxM3Config;
#[cfg(feature = "gpu")]
use crate::minimaxm3::gpu::{DenseGpu, ExpertInputs, GpuCache};
use crate::minimaxm3::ops::{
    msa_attention, partial_rope_inplace, rms_norm, rms_norm_heads_inplace, rms_norm_inplace,
    rope_inv_freq, route_moe, select_blocks, swiglu_oai_value,
};
use crate::minimaxm3::state::{state_bytes, MsaLayerState, SlotState};
use crate::planner::MIB;
use crate::EngineError;

/// Tokens processed per prefill chunk.
pub const PREFILL_CHUNK: usize = 32;

struct LayerNorms {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
}

/// Counters of the RAM tier that holds routed experts.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExpertCacheStats {
    pub cache_mib: u64,
    /// Experts the tier holds when full.
    pub capacity_slots: usize,
    pub entries: usize,
    pub resident_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

/// Expert budget used when the caller does not set one: the memory left after
/// the system reserve and the weights that every token reads.
/// With `dense_on_gpu` those are only the token embeddings.
pub fn default_expert_cache_mib(gguf: &GgufFile, dense_on_gpu: bool, low_memory: bool) -> u64 {
    if effective_low_memory(&HostMemory::cached(), low_memory) {
        return default_host_expert_budget_mib(true);
    }
    let dense: u64 = gguf
        .tensors()
        .iter()
        .filter(|tensor| {
            if dense_on_gpu {
                tensor.name == "token_embd.weight"
            } else {
                !tensor.name.ends_with("_exps.weight")
            }
        })
        .map(|tensor| tensor.byte_len)
        .sum();
    default_host_expert_budget_mib(false).saturating_sub(dense.div_ceil(MIB))
}

fn read_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>, EngineError> {
    let values = gguf.tensor_f32(name)?;
    if values.len() != expected {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

/// Loaded model-wide MiniMax-M3 CPU state shared by all sequence slots.
pub struct MinimaxM3Model {
    gguf: Arc<GgufFile>,
    cfg: MinimaxM3Config,
    /// RAM tier of the routed experts; `None` reads them from the mapped file.
    experts: Option<HostExperts>,
    expert_cache_mib: u64,
    layer_norms: Vec<LayerNorms>,
    router_bias: Vec<Option<Vec<f32>>>,
    output_norm: Vec<f32>,
    inv_freq: Vec<f32>,
    /// Dense weights in VRAM; `None` runs them on the CPU.
    #[cfg(feature = "gpu")]
    dense: Option<DenseGpu>,
}

impl MinimaxM3Model {
    /// A model that runs entirely on the CPU.
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: MinimaxM3Config,
        cache_mib: u64,
    ) -> Result<Self, EngineError> {
        Self::load(gguf, cfg, cache_mib, |tensor| {
            !tensor.name.ends_with("_exps.weight")
        })
    }

    /// A model whose dense weights live in VRAM. Attention and routed experts
    /// stay on the CPU. Results equal the CPU backend up to rounding.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(
        gguf: Arc<GgufFile>,
        cfg: MinimaxM3Config,
        cache_mib: u64,
        vram_budget_mib: Option<u64>,
    ) -> Result<Self, EngineError> {
        let dense = DenseGpu::new(&gguf, &cfg, vram_budget_mib)?;
        let mut model = Self::load(gguf, cfg, cache_mib, |tensor| {
            tensor.name == "token_embd.weight"
        })?;
        model.dense = Some(dense);
        Ok(model)
    }

    /// `(adapter, bytes)` of the dense weights in VRAM.
    #[cfg(feature = "gpu")]
    pub fn gpu_weights(&self) -> Option<(&str, u64)> {
        let dense = self.dense.as_ref()?;
        Some((dense.adapter(), dense.weight_bytes()))
    }

    /// `keep` selects the tensors that the forward pass reads from memory.
    fn load(
        gguf: Arc<GgufFile>,
        cfg: MinimaxM3Config,
        cache_mib: u64,
        keep: impl Fn(&TensorInfo) -> bool,
    ) -> Result<Self, EngineError> {
        if cache_mib > crate::minimaxm3::config::MAX_EXPERT_CACHE_MIB {
            return Err(EngineError::UnsupportedFeature(format!(
                "minimaxm3 expert cache budget {cache_mib} MiB exceeds the supported maximum {} MiB",
                crate::minimaxm3::config::MAX_EXPERT_CACHE_MIB
            )));
        }
        let hidden = cfg.n_embd;
        let mut layer_norms = Vec::with_capacity(cfg.n_layer);
        let mut router_bias = Vec::with_capacity(cfg.n_layer);
        let mut expert_layers = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            let base = format!("blk.{layer}.");
            layer_norms.push(LayerNorms {
                attn_norm: read_vec(&gguf, &format!("{base}attn_norm.weight"), hidden)?,
                ffn_norm: read_vec(&gguf, &format!("{base}ffn_norm.weight"), hidden)?,
                q_norm: read_vec(&gguf, &format!("{base}attn_q_norm.weight"), cfg.head_dim)?,
                k_norm: read_vec(&gguf, &format!("{base}attn_k_norm.weight"), cfg.head_dim)?,
                idx_q_norm: read_vec(
                    &gguf,
                    &format!("{base}indexer.q_norm.weight"),
                    cfg.indexer_head_dim,
                )?,
                idx_k_norm: read_vec(
                    &gguf,
                    &format!("{base}indexer.k_norm.weight"),
                    cfg.indexer_head_dim,
                )?,
            });
            if cfg.is_dense_layer(layer) {
                router_bias.push(None);
                expert_layers.push(None);
            } else {
                router_bias.push(Some(read_vec(
                    &gguf,
                    &format!("{base}exp_probs_b.bias"),
                    cfg.n_expert,
                )?));
                expert_layers.push(Some(ExpertLayer::split_tensors(
                    &gguf,
                    layer,
                    hidden,
                    cfg.n_ff_expert,
                    ExpertActivation::OaiClamped,
                )?));
            }
        }
        let budget = cache_mib * MIB;
        let min_bytes = HostExperts::min_budget_bytes(&gguf, &expert_layers)?;
        if budget > 0 && budget < min_bytes {
            return Err(EngineError::UnsupportedFeature(format!(
                "minimaxm3 expert cache budget {cache_mib} MiB is smaller than one routed expert ({min_bytes} bytes); increase --moe-expert-cache-mib or pass 0 to disable the cache"
            )));
        }
        let output_norm = read_vec(&gguf, "output_norm.weight", hidden)?;
        // Without a RAM tier the experts themselves are read from the mapping.
        let gguf = if budget > 0 && min_bytes > 0 {
            release_mapping(&gguf, keep)?
        } else {
            gguf
        };
        let experts =
            HostExperts::new(Arc::clone(&gguf), expert_layers, cfg.n_expert, budget, true)?;
        let inv_freq = rope_inv_freq(cfg.rope_theta, cfg.rope_dim);
        Ok(Self {
            gguf,
            cfg,
            experts,
            expert_cache_mib: cache_mib,
            layer_norms,
            router_bias,
            output_norm,
            inv_freq,
            #[cfg(feature = "gpu")]
            dense: None,
        })
    }

    pub fn config(&self) -> &MinimaxM3Config {
        &self.cfg
    }

    /// Whether the attention runs on the GPU, too.
    pub fn gpu_attention(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.dense.as_ref().is_some_and(DenseGpu::attends)
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    /// Whether routed experts are kept in RAM instead of read from the mapping.
    pub fn expert_cache_enabled(&self) -> bool {
        self.experts.is_some()
    }

    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        let Some(tier) = &self.experts else {
            return ExpertCacheStats::default();
        };
        let stats = tier.stats();
        ExpertCacheStats {
            cache_mib: self.expert_cache_mib,
            capacity_slots: tier.capacity(),
            entries: stats.resident as usize,
            resident_bytes: stats.bytes,
            hits: stats.hits,
            misses: stats.misses,
            evictions: stats.evictions,
        }
    }
}

fn matmul_by_name(
    gguf: &GgufFile,
    name: &str,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
) -> Result<(), EngineError> {
    let view = mat_view(gguf, name)?;
    let expected = batch
        .checked_mul(view.rows)
        .ok_or_else(|| EngineError::Inference(format!("'{name}': output size overflow")))?;
    if out.len() != expected {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' batch matmul output has {} values, expected {expected}",
            out.len()
        )));
    }
    matmul_batch_exact_view(&view, 0, x, batch, out)
}

fn swiglu_rows_in_place(gate: &mut [f32], up: &[f32], width: usize) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len() % width, 0);
    for ((g_slot, &u), _) in gate.iter_mut().zip(up.iter()).zip(0..) {
        let g = *g_slot;
        *g_slot = swiglu_oai_value(g, u);
    }
}

/// Routed experts of one layer read from the mapped file, grouped by expert.
fn mapped_experts(
    model: &MinimaxM3Model,
    layer: usize,
    x: &[f32],
    routes: &[RoutedExpert],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let (hidden, ff) = (model.cfg.n_embd, model.cfg.n_ff_expert);
    let gate_view = mat_view(&model.gguf, &format!("blk.{layer}.ffn_gate_exps.weight"))?;
    let up_view = mat_view(&model.gguf, &format!("blk.{layer}.ffn_up_exps.weight"))?;
    let down_view = mat_view(&model.gguf, &format!("blk.{layer}.ffn_down_exps.weight"))?;
    for group in routes.chunk_by(|a, b| a.expert == b.expert) {
        let expert = group[0].expert as usize;
        let count = group.len();
        let mut rows = vec![0.0f32; count * hidden];
        for (row, route) in rows.chunks_exact_mut(hidden).zip(group) {
            let token = route.token as usize;
            row.copy_from_slice(&x[token * hidden..(token + 1) * hidden]);
        }
        let mut gate = vec![0.0f32; count * ff];
        let mut up = vec![0.0f32; count * ff];
        let mut down = vec![0.0f32; count * hidden];
        matmul_batch_exact_view(&gate_view, expert * ff, &rows, count, &mut gate)?;
        matmul_batch_exact_view(&up_view, expert * ff, &rows, count, &mut up)?;
        swiglu_rows_in_place(&mut gate, &up, ff);
        matmul_batch_exact_view(&down_view, expert * hidden, &gate, count, &mut down)?;
        for (src, route) in down.chunks_exact(hidden).zip(group) {
            let token = route.token as usize;
            let dst = &mut out[token * hidden..(token + 1) * hidden];
            for (sum, &value) in dst.iter_mut().zip(src) {
                *sum += route.weight * value;
            }
        }
    }
    Ok(())
}

/// Predict the routes of the layer after `layer` from its residual stream `x`
/// and start loading the experts that are not in RAM. The residual changes
/// little from one layer to the next, so most predictions are right.
fn prefetch_experts(
    model: &MinimaxM3Model,
    tier: &HostExperts,
    layer: usize,
    x: &[f32],
) -> Result<(), EngineError> {
    let cfg = &model.cfg;
    let next = layer + 1;
    if next >= cfg.n_layer || model.router_bias[next].is_none() {
        return Ok(());
    }
    let tokens = x.len() / cfg.n_embd;
    let normed = norm_rows(x, &model.layer_norms[next].ffn_norm, cfg.rms_eps);
    let mut router = vec![0.0f32; tokens * cfg.n_expert];
    let name = format!("blk.{next}.ffn_gate_inp.weight");
    matmul_by_name(&model.gguf, &name, &normed, tokens, &mut router)?;
    prefetch_routed(model, tier, next, &router)
}

/// Start loading the experts that the scores `router` select in `layer`.
fn prefetch_routed(
    model: &MinimaxM3Model,
    tier: &HostExperts,
    layer: usize,
    router: &[f32],
) -> Result<(), EngineError> {
    let mut experts: Vec<u32> = route_tokens(model, layer, router)?
        .iter()
        .map(|route| route.expert)
        .collect();
    experts.dedup();
    tier.prefetch(layer, &experts);
    Ok(())
}

/// Routes of every token, grouped by ascending expert.
fn route_tokens(
    model: &MinimaxM3Model,
    layer: usize,
    router: &[f32],
) -> Result<Vec<RoutedExpert>, EngineError> {
    let cfg = &model.cfg;
    let bias = model.router_bias[layer]
        .as_ref()
        .ok_or_else(|| EngineError::Inference(format!("missing router bias for layer {layer}")))?;
    let topk = cfg.n_expert_used;
    let (mut ids, mut weights) = (vec![0usize; topk], vec![0.0f32; topk]);
    let mut routes = Vec::with_capacity(router.len() / cfg.n_expert * topk);
    for (token, logits) in router.chunks_exact(cfg.n_expert).enumerate() {
        let scale = cfg.expert_weights_scale;
        route_moe(logits, bias, topk, scale, &mut ids, &mut weights)?;
        for (&expert, &weight) in ids.iter().zip(&weights) {
            routes.push(RoutedExpert {
                token: token as u32,
                expert: expert as u32,
                weight,
            });
        }
    }
    routes.sort_by_key(|route| (route.expert, route.token));
    Ok(routes)
}

/// Weighted sum of the routed experts for the normed rows `x`.
fn routed_experts(
    model: &MinimaxM3Model,
    layer: usize,
    x: &[f32],
    routes: &[RoutedExpert],
    scratch: &mut EvalScratch,
) -> Result<Vec<f32>, EngineError> {
    let mut routed = vec![0.0f32; x.len()];
    if let Some(tier) = &model.experts {
        let ids: Vec<u32> = routes.iter().map(|route| route.expert).collect();
        tier.touch(layer, &ids);
        tier.evaluate(layer, x, routes, &mut routed, scratch)?;
    } else {
        mapped_experts(model, layer, x, routes, &mut routed)?;
    }
    Ok(routed)
}

fn norm_rows(x: &[f32], weights: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (src, dst) in x
        .chunks_exact(weights.len())
        .zip(out.chunks_exact_mut(weights.len()))
    {
        rms_norm(src, weights, eps, dst);
    }
    out
}

/// Attention inputs of a chunk, one row per token.
pub(crate) struct Projections {
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) idx_q: Vec<f32>,
    pub(crate) idx_k: Vec<f32>,
}

impl Projections {
    fn new(cfg: &MinimaxM3Config, tokens: usize) -> Self {
        Self {
            q: vec![0.0; tokens * cfg.q_dim()],
            k: vec![0.0; tokens * cfg.kv_dim()],
            v: vec![0.0; tokens * cfg.kv_dim()],
            idx_q: vec![0.0; tokens * cfg.indexer_q_dim()],
            idx_k: vec![0.0; tokens * cfg.indexer_head_dim],
        }
    }
}

/// Normalise and rotate the projections, append them to the K/V cache and run
/// the MSA indexed attention.
fn attend(
    model: &MinimaxM3Model,
    layer_state: &mut MsaLayerState,
    layer: usize,
    start_pos: usize,
    inputs: &mut Projections,
    blocks: &mut [Vec<usize>],
) -> Result<Vec<f32>, EngineError> {
    let cfg = &model.cfg;
    let norms = &model.layer_norms[layer];
    let (hd, idx_dim, eps) = (cfg.head_dim, cfg.indexer_head_dim, cfg.rms_eps);
    let (q_dim, kv_dim, idx_q_dim) = (cfg.q_dim(), cfg.kv_dim(), cfg.indexer_q_dim());
    let tokens = inputs.q.len() / q_dim;
    for t in 0..tokens {
        let pos = start_pos + t;
        let q_row = &mut inputs.q[t * q_dim..(t + 1) * q_dim];
        rms_norm_heads_inplace(q_row, &norms.q_norm, eps, hd);
        partial_rope_inplace(q_row, pos, cfg.rope_dim, hd, &model.inv_freq);
        let k_row = &mut inputs.k[t * kv_dim..(t + 1) * kv_dim];
        rms_norm_heads_inplace(k_row, &norms.k_norm, eps, hd);
        partial_rope_inplace(k_row, pos, cfg.rope_dim, hd, &model.inv_freq);
        let v_row = &inputs.v[t * kv_dim..(t + 1) * kv_dim];
        for (h, (k, v)) in k_row
            .chunks_exact(hd)
            .zip(v_row.chunks_exact(hd))
            .enumerate()
        {
            layer_state.store_k(pos, h, k, cfg);
            layer_state.store_v(pos, h, v, cfg);
        }
        let iq_row = &mut inputs.idx_q[t * idx_q_dim..(t + 1) * idx_q_dim];
        rms_norm_heads_inplace(iq_row, &norms.idx_q_norm, eps, idx_dim);
        partial_rope_inplace(iq_row, pos, cfg.rope_dim, idx_dim, &model.inv_freq);
        let ik_row = &mut inputs.idx_k[t * idx_dim..(t + 1) * idx_dim];
        rms_norm_inplace(ik_row, &norms.idx_k_norm, eps);
        partial_rope_inplace(ik_row, pos, cfg.rope_dim, idx_dim, &model.inv_freq);
        layer_state.store_idx_k(pos, ik_row, cfg);
    }
    let visible = &layer_state.idx_k[..(start_pos + tokens) * idx_dim];
    select_blocks(&inputs.idx_q, visible, start_pos, cfg, blocks)?;
    let mut out = vec![0.0f32; tokens * q_dim];
    msa_attention(&inputs.q, start_pos, layer_state, blocks, cfg, &mut out)?;
    Ok(out)
}

/// Gate, up and down product of a dense or shared expert block on the CPU.
fn feed_forward(
    gguf: &GgufFile,
    [gate, up, down]: [&str; 3],
    x: &[f32],
    tokens: usize,
    width: usize,
) -> Result<Vec<f32>, EngineError> {
    let mut act = vec![0.0f32; tokens * width];
    let mut gated = vec![0.0f32; tokens * width];
    matmul_by_name(gguf, gate, x, tokens, &mut act)?;
    matmul_by_name(gguf, up, x, tokens, &mut gated)?;
    swiglu_rows_in_place(&mut act, &gated, width);
    let mut out = vec![0.0f32; x.len()];
    matmul_by_name(gguf, down, &act, tokens, &mut out)?;
    Ok(out)
}

/// Layers on the CPU, from the embedded tokens `x`; fills the logits of the last
/// token (or of every token with `all_logits`) if they are wanted.
fn forward_cpu(
    model: &MinimaxM3Model,
    state: &mut SlotState,
    mut x: Vec<f32>,
    start_pos: usize,
    logits: Option<&mut Vec<f32>>,
    all_logits: bool,
) -> Result<(), EngineError> {
    let (cfg, gguf) = (&model.cfg, &model.gguf);
    let hidden = cfg.n_embd;
    let tokens = x.len() / hidden;
    let mut inputs = Projections::new(cfg, tokens);
    let mut blocks = vec![Vec::new(); tokens * cfg.indexer_heads];
    let mut scratch = EvalScratch::default();
    for layer in 0..cfg.n_layer {
        let tensor = |name: &str| format!("blk.{layer}.{name}.weight");
        let normed = norm_rows(&x, &model.layer_norms[layer].attn_norm, cfg.rms_eps);
        for (name, out) in [
            ("attn_q", &mut inputs.q),
            ("attn_k", &mut inputs.k),
            ("attn_v", &mut inputs.v),
            ("indexer.q_proj", &mut inputs.idx_q),
            ("indexer.k_proj", &mut inputs.idx_k),
        ] {
            matmul_by_name(gguf, &tensor(name), &normed, tokens, out)?;
        }
        let layer_state = &mut state.layers[layer];
        let attention = attend(
            model,
            layer_state,
            layer,
            start_pos,
            &mut inputs,
            &mut blocks,
        )?;
        let mut added = vec![0.0f32; x.len()];
        matmul_by_name(gguf, &tensor("attn_output"), &attention, tokens, &mut added)?;
        for (dst, &add) in x.iter_mut().zip(&added) {
            *dst += add;
        }

        if let Some(tier) = model.experts.as_ref().filter(|tier| tier.wants_prefetch()) {
            prefetch_experts(model, tier, layer, &x)?;
        }

        let normed = norm_rows(&x, &model.layer_norms[layer].ffn_norm, cfg.rms_eps);
        if cfg.is_dense_layer(layer) {
            let names = [tensor("ffn_gate"), tensor("ffn_up"), tensor("ffn_down")];
            let names = [&*names[0], &*names[1], &*names[2]];
            let out = feed_forward(gguf, names, &normed, tokens, cfg.n_ff)?;
            for (dst, &add) in x.iter_mut().zip(&out) {
                *dst += add;
            }
        } else {
            let mut router = vec![0.0f32; tokens * cfg.n_expert];
            let name = tensor("ffn_gate_inp");
            matmul_by_name(gguf, &name, &normed, tokens, &mut router)?;
            let routes = route_tokens(model, layer, &router)?;
            let names = [
                tensor("ffn_gate_shexp"),
                tensor("ffn_up_shexp"),
                tensor("ffn_down_shexp"),
            ];
            let names = [&*names[0], &*names[1], &*names[2]];
            let shared = feed_forward(gguf, names, &normed, tokens, cfg.n_ff_expert)?;
            let routed = routed_experts(model, layer, &normed, &routes, &mut scratch)?;
            for ((dst, &routed), &shared) in x.iter_mut().zip(&routed).zip(&shared) {
                *dst += routed + shared;
            }
        }
    }

    if let Some(logits) = logits {
        let rows = if all_logits { tokens } else { 1 };
        let mut normed = vec![0.0f32; rows * hidden];
        for (dst, src) in normed
            .chunks_exact_mut(hidden)
            .zip(x[(tokens - rows) * hidden..].chunks_exact(hidden))
        {
            rms_norm(src, &model.output_norm, cfg.rms_eps, dst);
        }
        let view = mat_view(gguf, "output.weight")?;
        if view.rows != cfg.n_vocab {
            return Err(EngineError::Inference(format!(
                "output.weight has {} rows, expected vocabulary {}",
                view.rows, cfg.n_vocab
            )));
        }
        logits.resize(rows * cfg.n_vocab, 0.0);
        if rows == 1 {
            matvec_view(&view, 0, &normed, logits)?;
        } else {
            matmul_by_name(gguf, "output.weight", &normed, rows, logits)?;
        }
    }
    Ok(())
}

/// [`forward_cpu`] with the dense weights on the GPU. Returns `false` if the
/// request was cancelled midway.
#[cfg(feature = "gpu")]
fn forward_gpu(
    model: &MinimaxM3Model,
    dense: &DenseGpu,
    state: &mut SlotState,
    capacity: usize,
    x: &[f32],
    start_pos: usize,
    logits: Option<&mut Vec<f32>>,
) -> Result<bool, EngineError> {
    let cfg = &model.cfg;
    let tokens = x.len() / cfg.n_embd;
    let on_cpu = if dense.attends() { 0 } else { tokens };
    let mut inputs = Projections::new(cfg, on_cpu);
    let mut blocks = vec![Vec::new(); on_cpu * cfg.indexer_heads];
    let mut scratch = EvalScratch::default();
    let mut experts = ExpertInputs::default();
    if dense.attends() && state.gpu.is_none() {
        state.gpu = Some(GpuCache::new(dense, capacity)?);
    }
    let tier = model.experts.as_ref();
    let long = is_scan(tokens);
    // Experts that the previous layer needed.
    let mut needed = 0;
    let mut pass = dense.begin(x, start_pos, tier)?;
    for layer in 0..cfg.n_layer {
        if crate::cancel::requested() {
            pass.finish()?;
            return Ok(false);
        }
        if let Some(tier) = tier.filter(|_| long && !cfg.is_dense_layer(layer)) {
            // The disk works while the attention runs.
            tier.prefetch_scan(layer, needed);
        }
        let predict = tier.filter(|tier| !long && tier.wants_prefetch());
        if let Some(cache) = &state.gpu {
            if cfg.is_dense_layer(layer) {
                pass.dense_layer(layer, cache);
                continue;
            }
            pass.sparse_layer(layer, cache, predict.is_some(), &mut experts)?;
        } else {
            pass.project(layer, &mut inputs)?;
            let layer_state = &mut state.layers[layer];
            let attention = attend(
                model,
                layer_state,
                layer,
                start_pos,
                &mut inputs,
                &mut blocks,
            )?;
            if cfg.is_dense_layer(layer) {
                pass.dense_feed_forward(layer, &attention);
                continue;
            }
            pass.feed_forward(layer, &attention, predict.is_some(), &mut experts)?;
        }
        if let Some(tier) = predict.filter(|_| !experts.predicted.is_empty()) {
            prefetch_routed(model, tier, layer + 1, &experts.predicted)?;
        }
        let routes = route_tokens(model, layer, &experts.router)?;
        if let Some(tier) = tier {
            if let Some(count) = pass.run_routed(tier, layer, &experts.x, &routes)? {
                needed = count;
                continue;
            }
        }
        needed = routes.chunk_by(|a, b| a.expert == b.expert).count();
        let routed = routed_experts(model, layer, &experts.x, &routes, &mut scratch)?;
        pass.add_routed(&routed);
    }
    if let Some(logits) = logits {
        pass.logits(logits)?;
    }
    pass.finish()?;
    Ok(true)
}

/// Whether a pass over `tokens` tokens needs nearly every expert.
fn is_scan(tokens: usize) -> bool {
    tokens > PREFILL_CHUNK
}

#[allow(clippy::too_many_arguments)]
fn forward_chunk(
    model: &MinimaxM3Model,
    state: &mut SlotState,
    logits_out: &mut Vec<f32>,
    capacity: usize,
    tokens: &[u32],
    start_pos: usize,
    need_logits: bool,
    embeds: &[(usize, &[f32])],
    all_logits: bool,
) -> Result<(), EngineError> {
    let cfg = &model.cfg;
    let gguf = &model.gguf;
    let t_len = tokens.len();
    if t_len == 0 {
        return Ok(());
    }
    if start_pos != state.pos {
        return Err(EngineError::Inference(format!(
            "minimaxm3 position mismatch: expected {start_pos}, runner is at {}",
            state.pos
        )));
    }
    let end = start_pos
        .checked_add(t_len)
        .ok_or_else(|| EngineError::Inference("minimaxm3 position overflow".into()))?;
    if end > capacity {
        return Err(EngineError::ContextLengthExceeded {
            needed: end,
            capacity,
        });
    }
    for &token in tokens {
        if token as usize >= cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
    }
    let hidden = cfg.n_embd;
    match &model.experts {
        Some(tier) if is_scan(t_len) => tier.begin_scan(),
        Some(tier) => tier.begin_pass(),
        None => {}
    }

    let work = (|| -> Result<bool, EngineError> {
        // Image rows replace the token embedding at their position.
        let mut x = Vec::with_capacity(t_len * hidden);
        for (i, &token) in tokens.iter().enumerate() {
            if let Ok(e) = embeds.binary_search_by_key(&(start_pos + i), |&(p, _)| p) {
                x.extend_from_slice(embeds[e].1);
                continue;
            }
            let row = gguf.tensor_row_f32("token_embd.weight", token as usize)?;
            if row.len() != hidden {
                return Err(EngineError::Inference(format!(
                    "token_embd.weight row has {} values, expected {hidden}",
                    row.len()
                )));
            }
            x.extend(row);
        }
        let logits = need_logits.then_some(logits_out);
        #[cfg(feature = "gpu")]
        if let Some(dense) = &model.dense {
            return forward_gpu(model, dense, state, capacity, &x, start_pos, logits);
        }
        forward_cpu(model, state, x, start_pos, logits, all_logits)?;
        Ok(true)
    })();

    match work {
        Ok(true) => {
            state.pos = start_pos + t_len;
            Ok(())
        }
        // The caller sees that the position has not moved.
        Ok(false) => state.truncate(start_pos),
        Err(err) => {
            // Restore the position so partial chunk state is never observed;
            // positions written before the failure are overwritten on retry.
            let _ = state.truncate(start_pos);
            Err(err)
        }
    }
}

/// CPU runner for one MiniMax-M3 sequence slot.
pub struct MinimaxM3Runner {
    model: Arc<MinimaxM3Model>,
    state: SlotState,
    capacity: usize,
    logits: Vec<f32>,
}

impl InMemory for MinimaxM3Runner {
    fn rows(&mut self) -> Vec<HostRows<'_>> {
        let cfg = self.model.config();
        let half = cfg.n_head_kv * cfg.head_dim * 2;
        let keys = cfg.indexer_head_dim * 4;
        let layers = self.state.layers.iter_mut().flat_map(|layer| {
            [
                HostRows::Fixed(as_bytes(&mut layer.k), half),
                HostRows::Fixed(as_bytes(&mut layer.v), half),
                HostRows::Fixed(as_bytes(&mut layer.idx_k), keys),
            ]
        });
        layers.collect()
    }

    fn state(&mut self, _pos: usize, _marks: Marks) -> Option<Vec<&mut [u8]>> {
        None
    }

    fn at(&self) -> usize {
        self.state.pos
    }

    fn go_on(&mut self, tokens: &[u32], _marks: Marks) {
        self.state.pos = tokens.len();
    }

    fn winds_back(&self, _pos: usize) -> bool {
        true
    }
}

#[cfg(feature = "gpu")]
impl InVram for MinimaxM3Runner {
    fn gpu(&self) -> (&wgpu::Device, &wgpu::Queue) {
        let dense = self.model.dense.as_ref();
        dense.expect("the attention runs on the GPU").gpu()
    }

    fn rows(&self) -> Vec<Rows<'_>> {
        let cache = self.state.gpu.as_ref();
        cache.map_or_else(Vec::new, |cache| cache.rows(self.model.config()))
    }

    fn at(&self) -> usize {
        self.state.pos
    }

    fn go_on(&mut self, tokens: &[u32], _known: usize, _marks: Marks) {
        self.state.pos = tokens.len();
    }
}

impl MinimaxM3Runner {
    /// Copies of the conversation, for which the cache on the GPU has to be there.
    pub(crate) fn keeps<R>(&mut self, then: impl FnOnce(&mut dyn Keeps) -> R) -> Option<R> {
        #[cfg(feature = "gpu")]
        if let Some(dense) = self.model.dense.as_ref().filter(|dense| dense.attends()) {
            if self.state.gpu.is_none() {
                self.state.gpu = Some(GpuCache::new(dense, self.capacity).ok()?);
            }
            return Some(then(&mut Vram(self)));
        }
        Some(then(&mut Memory(self)))
    }

    pub fn new(model: Arc<MinimaxM3Model>, capacity: usize) -> Result<Self, EngineError> {
        let state = if model.gpu_attention() {
            model.config().validate_capacity(capacity)?;
            SlotState::without_layers()
        } else {
            SlotState::new(model.config(), capacity)?
        };
        let logits = vec![0.0f32; model.config().n_vocab];
        Ok(Self {
            model,
            state,
            capacity,
            logits,
        })
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Rewind to an earlier position. The state is purely position-indexed, so
    /// no token replay is required.
    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        self.state.truncate(pos)
    }

    pub fn position(&self) -> usize {
        self.state.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Make room for `capacity` positions, keeping the current sequence.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity == self.capacity || capacity < self.state.pos {
            return Ok(());
        }
        let cfg = self.model.config();
        let bytes = cfg.validate_capacity(capacity)?;
        #[cfg(feature = "gpu")]
        if let Some(dense) = self.model.dense.as_ref().filter(|dense| dense.attends()) {
            if let Some(cache) = &mut self.state.gpu {
                self.capacity = self.capacity.min(capacity);
                cache.resize(dense, capacity, self.state.pos)?;
            }
            self.capacity = capacity;
            return Ok(());
        }
        // One layer at a time exists twice.
        let layer = bytes / cfg.n_layer.max(1);
        let more = bytes.saturating_sub(self.kv_bytes()).saturating_add(layer);
        crate::context::require_host_memory(more as u64)?;
        let old = self.capacity;
        // While shrinking, some layers may already be small.
        self.capacity = old.min(capacity);
        self.state.resize(cfg, capacity)?;
        self.capacity = capacity;
        Ok(())
    }

    pub fn config(&self) -> &MinimaxM3Config {
        self.model.config()
    }

    pub fn model(&self) -> &Arc<MinimaxM3Model> {
        &self.model
    }

    /// Whether the attention and its cache are on the GPU.
    pub fn gpu_attention(&self) -> bool {
        self.model.gpu_attention()
    }

    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F16
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f16"
    }

    pub fn kv_bytes(&self) -> usize {
        self.state_bytes_at(self.capacity)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        state_bytes(self.model.config(), capacity).unwrap_or(usize::MAX)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.model.expert_cache_stats()
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if token as usize >= self.model.config().n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "minimaxm3 position mismatch: expected {pos}, runner is at {}",
                self.state.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        forward_chunk(
            &self.model,
            &mut self.state,
            &mut self.logits,
            self.capacity,
            &[token],
            pos,
            true,
            &[],
            false,
        )?;
        Ok(&self.logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        self.prefill_batch_with_embeddings(tokens, start_pos, need_last_logits, &[])
    }

    /// Prompt prefill that replaces the token-embedding row at selected
    /// absolute positions with externally computed embeddings (image tokens).
    /// `embeds` must be sorted by absolute position; each embedding has
    /// `n_embd` values.
    pub fn prefill_batch_with_embeddings(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
        embeds: &[(usize, &[f32])],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "minimaxm3 position mismatch: expected {start_pos}, runner is at {}",
                self.state.pos
            )));
        }
        for pair in embeds.windows(2) {
            if pair[0].0 >= pair[1].0 {
                return Err(EngineError::Inference(
                    "minimaxm3 embedding overrides must have strictly ascending positions".into(),
                ));
            }
        }
        if tokens.is_empty() {
            if !embeds.is_empty() {
                return Err(EngineError::Inference(
                    "minimaxm3 embedding overrides provided for empty prefill".into(),
                ));
            }
            if need_last_logits {
                return Err(EngineError::Inference(
                    "minimaxm3 prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("minimaxm3 position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        for (i, &token) in tokens.iter().enumerate() {
            if token as usize >= self.model.config().n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
            let _ = i;
        }
        for &(pos, embed) in embeds {
            if pos < start_pos || pos >= end {
                return Err(EngineError::Inference(format!(
                    "minimaxm3 embedding override position {pos} outside prefill {start_pos}..{end}"
                )));
            }
            if embed.len() != self.model.config().n_embd {
                return Err(EngineError::Inference(format!(
                    "minimaxm3 embedding override at {pos} has {} values, expected {}",
                    embed.len(),
                    self.model.config().n_embd
                )));
            }
        }
        let chunk = self.prompt_chunk();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_end = (offset + chunk).min(tokens.len());
            let want_logits = need_last_logits && chunk_end == tokens.len();
            if let Err(err) = forward_chunk(
                &self.model,
                &mut self.state,
                &mut self.logits,
                self.capacity,
                &tokens[offset..chunk_end],
                start_pos + offset,
                want_logits,
                embeds,
                false,
            ) {
                let _ = self.state.truncate(start_pos);
                self.state.pos = start_pos;
                return Err(err);
            }
            if self.state.pos != start_pos + chunk_end {
                // Cancelled.
                return Ok(None);
            }
            offset = chunk_end;
        }
        if need_last_logits {
            Ok(Some(self.logits.clone()))
        } else {
            Ok(None)
        }
    }

    /// Prompt tokens per pass over the layers.
    pub(crate) fn prompt_chunk(&self) -> usize {
        #[cfg(feature = "gpu")]
        if let Some(dense) = &self.model.dense {
            return dense.chunk();
        }
        PREFILL_CHUNK
    }

    /// Whether the dense layers run on the GPU, which returns the logits of the
    /// last position only.
    pub fn uses_gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.model.dense.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    /// Greedy-verification batch: feed `tokens` at `start_pos..` in one
    /// batched forward pass and return the target logits for every token
    /// position as a row-major `[tokens.len(), n_vocab]` buffer. Validation
    /// happens before any KV mutation; the runner is left at
    /// `start_pos + tokens.len()` and the caller rewinds to the accepted
    /// prefix.
    pub fn verify_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if start_pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "minimaxm3 position mismatch: expected {start_pos}, runner is at {}",
                self.state.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("minimaxm3 position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        for &token in tokens {
            if token as usize >= self.model.config().n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        if self.uses_gpu() {
            return Err(EngineError::UnsupportedFeature(
                "minimaxm3 speculative verification is not implemented on the GPU backend".into(),
            ));
        }
        let n_vocab = self.model.config().n_vocab;
        let out_len = tokens
            .len()
            .checked_mul(n_vocab)
            .ok_or_else(|| EngineError::Inference("minimaxm3 verify size overflow".into()))?;
        let mut rows = vec![0.0f32; out_len];
        forward_chunk(
            &self.model,
            &mut self.state,
            &mut rows,
            self.capacity,
            tokens,
            start_pos,
            true,
            &[],
            true,
        )?;
        Ok(rows)
    }
}
