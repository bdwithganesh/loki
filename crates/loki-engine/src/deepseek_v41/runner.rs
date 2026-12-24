//! CPU forward pass for DeepSeek-V4.1-Flash (`deepseek_v41`).
//!
//! Tokens are processed sequentially so chunked prefill, single-token decode
//! and rewind replay share one exact state machine (window rings, compressor
//! partial groups, compressed KV caches, indexer key caches, shared top-k and
//! candidate masks, mHC stream mixes and Engram n-gram history).
//!
//! Routed experts and dense weights are read directly from the virtual GGUF
//! mmap (demand paging); Engram table rows come from the companion mmap with an
//! optional hot-row raw-byte cache.

use std::sync::Arc;

use loki_gguf::quant::dequantize_row;
use loki_gguf::GgufFile;

use crate::config::KvCacheType;
use crate::deepseek_v41::config::DeepSeekV41Config;
use crate::deepseek_v41::engram::EngramTable;
use crate::deepseek_v41::ops::{
    engram_gate_dot, engram_hash_rows, engram_signed_sqrt_gate, hc_mixes, hc_post, hc_pre,
    identity_pre_mix, qd_fp4_16_e4m3, qd_fp4_32_e8m0, qd_fp8_32, rms_norm, rope_inv_freq,
    rope_tail, route_weights, select_candidate_mask, select_experts, silu, sqrt_softplus_scores,
    topk_sorted_indices, YarnParams,
};
use crate::deepseek_v41::state::SlotState;
use crate::forward::{mat_view, matvec_view};
use crate::keeps::{as_bytes, HostRows, InMemory, Marks};
use crate::prompt_images::PromptImages;
use crate::EngineError;

fn mv(
    gguf: &GgufFile,
    name: &str,
    row_start: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let view = mat_view(gguf, name)?;
    matvec_view(&view, row_start, x, out)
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

struct LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_a_norm: Vec<f32>,
    kv_a_norm: Vec<f32>,
    hc_attn_base: Vec<f32>,
    hc_attn_scale: Vec<f32>,
    hc_ffn_base: Vec<f32>,
    hc_ffn_scale: Vec<f32>,
    attn_sinks: Vec<f32>,
    router_bias: Vec<f32>,
    compressor_norm: Option<Vec<f32>>,
    indexer_k_norm: Option<Vec<f32>>,
    engram_gate: Option<Vec<f32>>,
    swiglu_exp: f32,
    swiglu_shexp: f32,
}

struct RunnerWeights {
    layers: Vec<LayerWeights>,
    output_norm: Vec<f32>,
    /// Per-layer RoPE inverse frequencies (YaRN for compressed-attention
    /// layers, plain base theta for window-only layers).
    inv_freq: Vec<Vec<f32>>,
    pad_compressed: u32,
}

impl RunnerWeights {
    fn load(gguf: &GgufFile, cfg: &DeepSeekV41Config) -> Result<Self, EngineError> {
        let hidden = cfg.n_embd;
        let mix = cfg.hc_mix_count();
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut inv_freq = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            let p = format!("blk.{layer}.");
            let ratio = cfg.compress_ratios[layer];
            inv_freq.push(if ratio > 0 {
                rope_inv_freq(
                    cfg.compress_rope_theta,
                    cfg.rope_dim,
                    Some(YarnParams {
                        orig_ctx: cfg.rope_orig_ctx,
                        factor: cfg.rope_factor,
                        beta_fast: cfg.rope_beta_fast,
                        beta_slow: cfg.rope_beta_slow,
                    }),
                )
            } else {
                rope_inv_freq(cfg.rope_theta, cfg.rope_dim, None)
            });
            let compressor_norm = if cfg.is_kv_source(layer) {
                Some(read_vec(
                    gguf,
                    &format!("{p}attn_compressor_norm.weight"),
                    cfg.head_dim,
                )?)
            } else {
                None
            };
            let indexer_k_norm = if cfg.owns_index_key(layer) {
                Some(read_vec(
                    gguf,
                    &format!("{p}indexer.k_norm.weight"),
                    cfg.index_head_dim,
                )?)
            } else {
                None
            };
            let engram_gate = if cfg.engram_layers.contains(&layer) {
                Some(read_vec(
                    gguf,
                    &format!("{p}engram_gate.weight"),
                    cfg.hc_mult * hidden,
                )?)
            } else {
                None
            };
            layers.push(LayerWeights {
                attn_norm: read_vec(gguf, &format!("{p}attn_norm.weight"), hidden)?,
                ffn_norm: read_vec(gguf, &format!("{p}ffn_norm.weight"), hidden)?,
                q_a_norm: read_vec(gguf, &format!("{p}attn_q_a_norm.weight"), cfg.q_lora_rank)?,
                kv_a_norm: read_vec(gguf, &format!("{p}attn_kv_a_norm.weight"), cfg.head_dim)?,
                hc_attn_base: read_vec(gguf, &format!("{p}hc_attn_base.weight"), mix)?,
                hc_attn_scale: read_vec(gguf, &format!("{p}hc_attn_scale.weight"), 3)?,
                hc_ffn_base: read_vec(gguf, &format!("{p}hc_ffn_base.weight"), mix)?,
                hc_ffn_scale: read_vec(gguf, &format!("{p}hc_ffn_scale.weight"), 3)?,
                attn_sinks: read_vec(gguf, &format!("{p}attn_sinks.weight"), cfg.n_head)?,
                router_bias: read_vec(gguf, &format!("{p}exp_probs_b.bias"), cfg.n_expert)?,
                compressor_norm,
                indexer_k_norm,
                engram_gate,
                swiglu_exp: cfg.swiglu_clamp_exp[layer],
                swiglu_shexp: cfg.swiglu_clamp_shexp[layer],
            });
        }
        let output_norm = read_vec(gguf, "output_norm.weight", hidden)?;
        let pad_compressed = 0;
        Ok(Self {
            layers,
            output_norm,
            inv_freq,
            pad_compressed,
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum RowRef {
    Window(usize),
    Compressed(usize),
}

/// Reusable per-runner scratch buffers (sized once for the config).
struct Scratch {
    stack: Vec<f32>,
    next_stack: Vec<f32>,
    xin: Vec<f32>,
    xin2: Vec<f32>,
    qr: Vec<f32>,
    q_tmp: Vec<f32>,
    kv_tmp: Vec<f32>,
    q: Vec<f32>,
    kv: Vec<f32>,
    attn_out: Vec<f32>,
    o_concat: Vec<f32>,
    a: Vec<f32>,
    m: Vec<f32>,
    hc_proj: Vec<f32>,
    pre: Vec<f32>,
    post: Vec<f32>,
    comb: Vec<f32>,
    attn_pre: Vec<f32>,
    router: Vec<f32>,
    scores: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    h: Vec<f32>,
    moe_y: Vec<f32>,
    down: Vec<f32>,
    sh_gate: Vec<f32>,
    sh_up: Vec<f32>,
    sh_h: Vec<f32>,
    latent: Vec<f32>,
    pooled: Vec<f32>,
    comp_score: Vec<f32>,
    idx_q: Vec<f32>,
    idx_k: Vec<f32>,
    idx_tmp: Vec<f32>,
    idx_scores: Vec<f32>,
    idx_weights: Vec<f32>,
    shared_topk: Vec<i32>,
    shared_candidates: Vec<bool>,
    row_refs: Vec<RowRef>,
    row_scores: Vec<f32>,
    comp_row: Vec<f32>,
    emb: Vec<f32>,
    engram_kv: Vec<f32>,
    engram_rows: Vec<u64>,
    head_logits: Vec<f32>,
    w_attn_pre: Vec<f32>,
    w_attn_post: Vec<f32>,
    w_attn_comb: Vec<f32>,
    w_ffn_pre: Vec<f32>,
    w_ffn_post: Vec<f32>,
    w_ffn_comb: Vec<f32>,
    /// Test-only capture of the layer-0 mHC pre-mix used by the latest token.
    #[cfg(test)]
    layer0_pre_mix_trace: Vec<f32>,
}

impl Scratch {
    fn new(cfg: &DeepSeekV41Config) -> Self {
        let hidden = cfg.n_embd;
        let hc = cfg.hc_mult;
        let mix = cfg.hc_mix_count();
        let hash_in = cfg.engram_hash_cols() * cfg.engram_head_dim;
        Self {
            stack: vec![0.0; hc * hidden],
            next_stack: vec![0.0; hc * hidden],
            xin: vec![0.0; hidden],
            xin2: vec![0.0; hidden],
            qr: vec![0.0; cfg.q_lora_rank],
            q_tmp: vec![0.0; cfg.q_lora_rank],
            kv_tmp: vec![0.0; cfg.head_dim],
            q: vec![0.0; cfg.q_dim()],
            kv: vec![0.0; cfg.head_dim],
            attn_out: vec![0.0; cfg.q_dim()],
            o_concat: vec![0.0; cfg.o_groups * cfg.o_lora_rank],
            a: vec![0.0; hidden],
            m: vec![0.0; hidden],
            hc_proj: vec![0.0; mix],
            pre: vec![0.0; hc],
            post: vec![0.0; hc],
            comb: vec![0.0; hc * hc],
            attn_pre: vec![0.0; hc],
            router: vec![0.0; cfg.n_expert],
            scores: vec![0.0; cfg.n_expert],
            gate: vec![0.0; cfg.moe_inter],
            up: vec![0.0; cfg.moe_inter],
            h: vec![0.0; cfg.moe_inter],
            moe_y: vec![0.0; hidden],
            down: vec![0.0; hidden],
            sh_gate: vec![0.0; cfg.moe_inter],
            sh_up: vec![0.0; cfg.moe_inter],
            sh_h: vec![0.0; cfg.moe_inter],
            latent: vec![0.0; cfg.head_dim],
            pooled: vec![0.0; cfg.head_dim],
            comp_score: vec![0.0; giant_or(cfg.head_dim)],
            idx_q: vec![0.0; cfg.index_heads * cfg.index_head_dim],
            idx_k: vec![0.0; cfg.index_head_dim],
            idx_tmp: vec![0.0; cfg.index_head_dim],
            idx_scores: Vec::new(),
            idx_weights: vec![0.0; cfg.index_heads],
            shared_topk: Vec::new(),
            shared_candidates: Vec::new(),
            row_refs: Vec::with_capacity(cfg.window + cfg.index_topk),
            row_scores: Vec::with_capacity(cfg.window + cfg.index_topk),
            comp_row: vec![0.0; cfg.head_dim],
            emb: vec![0.0; hash_in],
            engram_kv: vec![0.0; (hc + 1) * hidden],
            engram_rows: vec![0u64; cfg.engram_hash_cols()],
            head_logits: vec![0.0; cfg.n_head],
            w_attn_pre: vec![0.0; hc],
            w_attn_post: vec![0.0; hc],
            w_attn_comb: vec![0.0; hc * hc],
            w_ffn_pre: vec![0.0; hc],
            w_ffn_post: vec![0.0; hc],
            w_ffn_comb: vec![0.0; hc * hc],
            #[cfg(test)]
            layer0_pre_mix_trace: Vec::new(),
        }
    }

    fn byte_size(&self, _cfg: &DeepSeekV41Config) -> usize {
        let f32b = std::mem::size_of::<f32>();
        let f32s = [
            &self.stack,
            &self.next_stack,
            &self.xin,
            &self.xin2,
            &self.qr,
            &self.q_tmp,
            &self.kv_tmp,
            &self.q,
            &self.kv,
            &self.attn_out,
            &self.o_concat,
            &self.a,
            &self.m,
            &self.hc_proj,
            &self.pre,
            &self.post,
            &self.comb,
            &self.attn_pre,
            &self.router,
            &self.scores,
            &self.gate,
            &self.up,
            &self.h,
            &self.moe_y,
            &self.down,
            &self.sh_gate,
            &self.sh_up,
            &self.sh_h,
            &self.latent,
            &self.pooled,
            &self.comp_score,
            &self.idx_q,
            &self.idx_k,
            &self.idx_tmp,
            &self.idx_scores,
            &self.idx_weights,
            &self.row_scores,
            &self.comp_row,
            &self.emb,
            &self.engram_kv,
            &self.head_logits,
            &self.w_attn_pre,
            &self.w_attn_post,
            &self.w_attn_comb,
            &self.w_ffn_pre,
            &self.w_ffn_post,
            &self.w_ffn_comb,
        ];
        let mut bytes: usize = f32s.iter().map(|v| v.capacity() * f32b).sum();
        bytes = bytes.saturating_add(self.shared_topk.capacity() * std::mem::size_of::<i32>());
        bytes = bytes.saturating_add(self.shared_candidates.capacity());
        bytes = bytes.saturating_add(self.row_refs.capacity() * std::mem::size_of::<RowRef>());
        bytes = bytes.saturating_add(self.engram_rows.capacity() * std::mem::size_of::<u64>());
        bytes
    }
}

fn giant_or(n: usize) -> usize {
    n.max(1)
}

/// Approximate resident bytes of the runner's reusable scratch buffers.
pub(crate) fn scratch_bytes(cfg: &DeepSeekV41Config) -> usize {
    Scratch::new(cfg).byte_size(cfg)
}

/// CPU runner for one sequence slot of DeepSeek-V4.1-Flash.
pub struct DeepSeekV41Runner {
    gguf: Arc<GgufFile>,
    cfg: DeepSeekV41Config,
    capacity: usize,
    pos: usize,
    tokens: Vec<u32>,
    state: SlotState,
    logits: Vec<f32>,
    weights: RunnerWeights,
    scratch: Scratch,
    engram: Option<Arc<EngramTable>>,
    token_map: Vec<u32>,
    prefill_chunk: usize,
    images: PromptImages,
}

impl InMemory for DeepSeekV41Runner {
    fn rows(&mut self) -> Vec<HostRows<'_>> {
        let cfg = &self.cfg;
        let state = &mut self.state;
        let caches = [
            (&mut state.compress_kv, cfg.head_dim),
            (&mut state.index_k, cfg.index_head_dim),
        ];
        let mut all = Vec::new();
        for (layers, width) in caches {
            for (cache, &ratio) in layers.iter_mut().zip(&cfg.compress_ratios) {
                let group = (ratio as usize).max(1);
                all.extend(
                    cache
                        .as_mut()
                        .map(|rows| HostRows::Growing(rows, width, group)),
                );
            }
        }
        all
    }

    fn state(&mut self, _pos: usize, _marks: Marks) -> Option<Vec<&mut [u8]>> {
        let state = &mut self.state;
        let mut parts = vec![as_bytes(&mut state.window)];
        let groups = state.compressor.iter_mut().flatten();
        parts
            .extend(groups.flat_map(|group| [as_bytes(&mut group.kv), as_bytes(&mut group.score)]));
        Some(parts)
    }

    /// The Engram history.
    fn marks(&self) -> Marks {
        self.state.engram_history
    }

    fn at(&self) -> usize {
        self.pos
    }

    fn go_on(&mut self, tokens: &[u32], marks: Marks) {
        self.state.engram_history = marks;
        self.pos = tokens.len();
        self.tokens = tokens.to_vec();
        self.images = PromptImages::default();
    }

    fn winds_back(&self, _pos: usize) -> bool {
        false
    }
}

impl DeepSeekV41Runner {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: DeepSeekV41Config,
        capacity: usize,
        engram: Option<Arc<EngramTable>>,
        prefill_chunk: usize,
    ) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "deepseek_v41 context capacity must be positive".into(),
            ));
        }
        let mut weights = RunnerWeights::load(&gguf, &cfg)?;
        let token_map = if !cfg.engram_layers.is_empty() {
            let raw = gguf.tensor_bytes("engram_token_map")?;
            if raw.len() < cfg.n_vocab * 4 {
                return Err(EngineError::Inference(format!(
                    "deepseek_v41 engram_token_map has {} bytes, expected {}",
                    raw.len(),
                    cfg.n_vocab * 4
                )));
            }
            let mut map = Vec::with_capacity(cfg.n_vocab);
            for chunk in raw[..cfg.n_vocab * 4].chunks_exact(4) {
                map.push(u32::from_le_bytes(chunk.try_into().expect("4 bytes")));
            }
            if let Some(&pad) = map.get(cfg.engram_pad_token_id as usize) {
                if u64::from(pad) >= cfg.engram_compressed_vocab {
                    return Err(EngineError::Inference(format!(
                        "engram_token_map[pad={}] = {pad} is outside the compressed vocab",
                        cfg.engram_pad_token_id
                    )));
                }
                weights.pad_compressed = pad;
            }
            for (i, &v) in map.iter().enumerate() {
                if u64::from(v) >= cfg.engram_compressed_vocab {
                    return Err(EngineError::Inference(format!(
                        "engram_token_map[{i}] = {v} is outside the compressed vocab {}",
                        cfg.engram_compressed_vocab
                    )));
                }
            }
            map
        } else {
            Vec::new()
        };
        if let Some(table) = &engram {
            if table.rows() != cfg.engram_table_rows {
                return Err(EngineError::Inference(format!(
                    "Engram table has {} rows, config expects {}",
                    table.rows(),
                    cfg.engram_table_rows
                )));
            }
        }
        let state = SlotState::new(&cfg, weights.pad_compressed);
        let logits = vec![0.0f32; cfg.n_vocab];
        let scratch = Scratch::new(&cfg);
        Ok(Self {
            gguf,
            cfg,
            capacity,
            pos: 0,
            tokens: Vec::new(),
            state,
            logits,
            weights,
            scratch,
            engram,
            token_map,
            prefill_chunk: prefill_chunk.max(1),
            images: PromptImages::default(),
        })
    }

    pub fn reset(&mut self) {
        self.state.reset(&self.cfg, self.weights.pad_compressed);
        self.pos = 0;
        self.tokens.clear();
        self.images = PromptImages::default();
    }

    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Inference(format!(
                "deepseek_v41 rewind position {pos} exceeds current position {}",
                self.pos
            )));
        }
        if pos == self.pos {
            return Ok(());
        }
        if pos == 0 {
            self.reset();
            return Ok(());
        }
        let prefix: Vec<u32> = self
            .tokens
            .get(..pos)
            .ok_or_else(|| {
                EngineError::Inference(format!(
                    "deepseek_v41 rewind prefix of {pos} tokens is unavailable"
                ))
            })?
            .to_vec();
        let mut images = std::mem::take(&mut self.images);
        images.truncate(pos);
        self.reset();
        self.images = images;
        for (i, &token) in prefix.iter().enumerate() {
            if let Err(error) = self.forward_inner(token, i, false) {
                self.reset();
                return Err(error);
            }
        }
        Ok(())
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Allow `capacity` positions. Their memory is taken as they fill up.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity >= self.pos {
            let more = self
                .state_bytes_at(capacity)
                .saturating_sub(self.state_bytes_at(self.pos));
            crate::context::require_host_memory(more as u64)?;
            self.capacity = capacity;
        }
        Ok(())
    }

    pub fn config(&self) -> &DeepSeekV41Config {
        &self.cfg
    }

    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F32
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f32 (latent)"
    }

    pub fn kv_bytes(&self) -> usize {
        self.state_bytes_at(self.capacity)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        self.state.byte_size(&self.cfg, capacity)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn engram_table(&self) -> Option<&Arc<EngramTable>> {
        self.engram.as_ref()
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "deepseek_v41 position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        self.forward_inner(token, pos, true)?;
        Ok(&self.logits)
    }

    /// Start a prompt whose image tokens take `embeds` for their embeddings and
    /// `router_bias` (`[layer, expert]`) for the choice of their experts.
    pub fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
        embeds: &[(usize, &[f32])],
        router_bias: &[f32],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != 0 || self.pos != 0 {
            return Err(EngineError::Inference(
                "deepseek_v41 images need a prompt that starts at position 0".into(),
            ));
        }
        let cfg = &self.cfg;
        self.images = PromptImages::new(embeds, &[], cfg.n_embd)?.with_router_bias(
            router_bias,
            cfg.n_layer,
            cfg.n_expert,
        )?;
        self.prefill_batch(tokens, start_pos, need_last_logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "deepseek_v41 position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(EngineError::Inference(
                    "deepseek_v41 prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("deepseek_v41 position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        for &token in tokens {
            if token as usize >= self.cfg.n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        // Chunked prefill: split into `prefill_chunk`-sized chunks. The state
        // machine is token-sequential, so chunk boundaries cannot change results.
        let mut idx = 0usize;
        while idx < tokens.len() {
            let chunk_end = (idx + self.prefill_chunk).min(tokens.len());
            for local in idx..chunk_end {
                let want = need_last_logits && local + 1 == tokens.len();
                self.forward_inner(tokens[local], start_pos + local, want)?;
            }
            idx = chunk_end;
        }
        Ok(if need_last_logits {
            Some(self.logits.clone())
        } else {
            None
        })
    }

    /// Greedy-verification batch: feed `tokens` at `start_pos..` and return
    /// the target logits for every token position as a row-major
    /// `[tokens.len(), n_vocab]` buffer. Validation happens before any KV
    /// mutation; the runner is left at `start_pos + tokens.len()` and the
    /// caller rewinds to the accepted prefix.
    pub fn verify_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "deepseek_v41 position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("deepseek_v41 position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        for &token in tokens {
            if token as usize >= self.cfg.n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let n_vocab = self.cfg.n_vocab;
        let out_len = tokens
            .len()
            .checked_mul(n_vocab)
            .ok_or_else(|| EngineError::Inference("deepseek_v41 verify size overflow".into()))?;
        let mut rows = vec![0.0f32; out_len];
        for (i, &token) in tokens.iter().enumerate() {
            self.forward_inner(token, start_pos + i, true)?;
            rows[i * n_vocab..(i + 1) * n_vocab].copy_from_slice(&self.logits);
        }
        Ok(rows)
    }

    fn forward_inner(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        if token as usize >= self.cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "deepseek_v41 position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        let c_new = if self.token_map.is_empty() {
            0
        } else {
            self.token_map[token as usize]
        };
        forward_core(
            &self.gguf,
            &self.cfg,
            &self.weights,
            &mut self.state,
            &mut self.scratch,
            self.engram.as_deref(),
            token,
            self.images
                .row(pos)
                .map(|row| (row, self.images.router_bias())),
            c_new,
            pos,
            need_logits,
            &mut self.logits,
        )?;
        self.pos = pos + 1;
        self.tokens.push(token);
        Ok(())
    }
}

/// Apply the Engram layer contribution to the residual stack in place.
#[allow(clippy::too_many_arguments)]
fn engram_forward(
    gguf: &GgufFile,
    cfg: &DeepSeekV41Config,
    weights: &RunnerWeights,
    layer: usize,
    layer_index: usize,
    engram: &EngramTable,
    scratch: &mut Scratch,
    cvals: &[u32],
) -> Result<(), EngineError> {
    let hash_cols = cfg.engram_hash_cols();
    let hidden = cfg.n_embd;
    let hc = cfg.hc_mult;
    let base = &weights.layers[layer];
    let layer_base: u64 = cfg.engram_num_embeddings[..layer_index].iter().sum();
    let m_start = layer_index * cfg.engram_max_ngram;
    let p_start = layer_index * hash_cols;
    engram_hash_rows(
        layer_base,
        cvals,
        &cfg.engram_multipliers[m_start..m_start + cfg.engram_max_ngram],
        &cfg.engram_primes[p_start..p_start + hash_cols],
        &cfg.engram_offsets[p_start..p_start + hash_cols],
        cfg.engram_n_heads,
        cfg.engram_max_ngram,
        &mut scratch.engram_rows,
    );
    engram.lookup(&scratch.engram_rows, &mut scratch.emb)?;
    mv(
        gguf,
        &format!("blk.{layer}.engram_kv.weight"),
        0,
        &scratch.emb,
        &mut scratch.engram_kv,
    )?;
    let gate = base
        .engram_gate
        .as_ref()
        .ok_or_else(|| EngineError::Inference("missing engram gate weights".into()))?;
    let inv_sqrt = 1.0 / (hidden as f32).sqrt();
    let value_start = hc * hidden;
    for s in 0..hc {
        let gate_s = &gate[s * hidden..(s + 1) * hidden];
        let key_s = &scratch.engram_kv[s * hidden..(s + 1) * hidden];
        let value = &scratch.engram_kv[value_start..value_start + hidden];
        let h_s = &mut scratch.stack[s * hidden..(s + 1) * hidden];
        let dot = engram_gate_dot(h_s, key_s, gate_s, cfg.rms_eps, inv_sqrt);
        let g = engram_signed_sqrt_gate(dot);
        for d in 0..hidden {
            h_s[d] += g * value[d];
        }
    }
    Ok(())
}

/// Compressor step for a KV-source layer: writes a completed group's latent
/// into `scratch.latent` and returns whether a latent was produced.
#[allow(clippy::too_many_arguments)]
fn compressor_step_with_norm(
    gguf: &GgufFile,
    cfg: &DeepSeekV41Config,
    weights: &RunnerWeights,
    state: &mut SlotState,
    scratch: &mut Scratch,
    layer: usize,
    xin: &[f32],
    pos: usize,
) -> Result<bool, EngineError> {
    let hd = cfg.head_dim;
    let ratio = cfg.compress_ratios[layer] as usize;
    let norm = weights.layers[layer]
        .compressor_norm
        .as_ref()
        .ok_or_else(|| EngineError::Inference("missing compressor norm weights".into()))?;
    if ratio == 1 {
        mv(
            gguf,
            &format!("blk.{layer}.attn_compressor_kv.weight"),
            0,
            xin,
            &mut scratch.latent,
        )?;
        let mut tmp = std::mem::take(&mut scratch.pooled);
        rms_norm(&scratch.latent, norm, cfg.rms_eps, &mut tmp);
        scratch.latent.copy_from_slice(&tmp);
        scratch.pooled = tmp;
        return Ok(true);
    }
    // ratio > 1: fill slot `pos % ratio`; pool when the group completes.
    let slot = pos % ratio;
    mv(
        gguf,
        &format!("blk.{layer}.attn_compressor_kv.weight"),
        0,
        xin,
        &mut scratch.kv,
    )?;
    mv(
        gguf,
        &format!("blk.{layer}.attn_compressor_gate.weight"),
        0,
        xin,
        &mut scratch.pooled,
    )?;
    let comp_state = state.compressor[layer]
        .as_mut()
        .ok_or_else(|| EngineError::Inference("missing compressor state".into()))?;
    comp_state.kv[slot * hd..(slot + 1) * hd].copy_from_slice(&scratch.kv);
    comp_state.score[slot * hd..(slot + 1) * hd].copy_from_slice(&scratch.pooled);
    let completed = (pos + 1) % ratio == 0;
    if completed {
        // Softmax over the ratio slots for each feature dimension.
        let mut pooled = std::mem::take(&mut scratch.comp_score);
        for d in 0..hd {
            let mut max = f32::NEG_INFINITY;
            for s in 0..ratio {
                let v = comp_state.score[s * hd + d];
                if v > max {
                    max = v;
                }
            }
            let mut sum = 0.0f32;
            let mut acc = 0.0f32;
            for s in 0..ratio {
                let w = (comp_state.score[s * hd + d] - max).exp();
                sum += w;
                acc += w * comp_state.kv[s * hd + d];
            }
            pooled[d] = acc / sum;
        }
        let mut tmp = std::mem::take(&mut scratch.comp_row);
        rms_norm(&pooled, norm, cfg.rms_eps, &mut tmp);
        scratch.latent.copy_from_slice(&tmp);
        scratch.comp_score = pooled;
        scratch.comp_row = tmp;
    }
    Ok(completed)
}

/// Indexer query/key scoring and top-k selection for an index-source layer.
#[allow(clippy::too_many_arguments)]
fn indexer_topk(
    gguf: &GgufFile,
    cfg: &DeepSeekV41Config,
    weights: &RunnerWeights,
    state: &SlotState,
    scratch: &mut Scratch,
    layer: usize,
    xin: &[f32],
    pos: usize,
) -> Result<(), EngineError> {
    let inv = &weights.inv_freq[layer];
    let ih = cfg.index_heads;
    let id = cfg.index_head_dim;
    let rd = cfg.rope_dim;
    let q_dim = ih * id;
    // q = wq_b_idx . qr, per-head RoPE at pos then FP4 (32, E8M0).
    mv(
        gguf,
        &format!("blk.{layer}.indexer.attn_q_b.weight"),
        0,
        &scratch.qr,
        &mut scratch.idx_q,
    )?;
    for h in 0..ih {
        let head = &mut scratch.idx_q[h * id..(h + 1) * id];
        rope_tail(head, rd, pos, inv, false);
    }
    qd_fp4_32_e8m0(&mut scratch.idx_q[..q_dim]);
    // Per-head weights = proj_w . xin * (index_head_dim^-0.5 * index_heads^-0.5).
    mv(
        gguf,
        &format!("blk.{layer}.indexer.proj.weight"),
        0,
        xin,
        &mut scratch.idx_weights,
    )?;
    let w_scale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
    for w in scratch.idx_weights.iter_mut() {
        *w *= w_scale;
    }
    // Latest owner of the index-key cache at or before this layer.
    let owner = cfg
        .index_key_owner(layer)
        .ok_or_else(|| EngineError::Inference(format!("layer {layer} has no index key owner")))?;
    let owner_cache = state.index_k[owner].as_ref().ok_or_else(|| {
        EngineError::Inference(format!("missing index_k cache for layer {owner}"))
    })?;
    let n_idx = owner_cache.len() / id;
    scratch.shared_topk.clear();
    if n_idx == 0 {
        return Ok(());
    }
    scratch.idx_scores.clear();
    scratch.idx_scores.resize(n_idx, 0.0f32);
    for t in 0..n_idx {
        let k_t = &owner_cache[t * id..(t + 1) * id];
        let mut total = 0.0f32;
        for h in 0..ih {
            let q_h = &scratch.idx_q[h * id..(h + 1) * id];
            let mut dot = 0.0f32;
            for d in 0..id {
                dot += q_h[d] * k_t[d];
            }
            if dot > 0.0 {
                total += dot * scratch.idx_weights[h];
            }
        }
        scratch.idx_scores[t] = total;
    }
    let candidate_enabled = cfg.candidate_topk_blocks > 0
        && cfg
            .index_source_layers
            .contains(&cfg.candidate_source_layer);
    if candidate_enabled && layer == cfg.candidate_source_layer {
        let nblocks_cap = n_idx;
        scratch.shared_candidates.clear();
        scratch.shared_candidates.resize(nblocks_cap, false);
        let mut mask = vec![false; nblocks_cap];
        select_candidate_mask(
            &scratch.idx_scores,
            n_idx,
            cfg.candidate_topk_blocks,
            cfg.candidate_block_size,
            &mut mask,
        );
        scratch.shared_candidates = mask;
    } else if candidate_enabled && layer > cfg.candidate_source_layer {
        let candidates = &scratch.shared_candidates;
        for (t, score) in scratch.idx_scores.iter_mut().enumerate() {
            let keep = candidates.get(t).copied().unwrap_or(false);
            if !keep {
                *score = f32::NEG_INFINITY;
            }
        }
    }
    let topk = cfg.index_topk.min(n_idx);
    let picked = topk_sorted_indices(&scratch.idx_scores, topk);
    scratch.shared_topk.reserve(picked.len());
    for idx in picked {
        scratch.shared_topk.push((idx + cfg.window) as i32);
    }
    Ok(())
}

/// Sparse attention with attention sinks over window ring rows and selected
/// compressed rows, writing the per-head output to `attn_out`.
#[allow(clippy::too_many_arguments)]
fn sparse_attend(
    cfg: &DeepSeekV41Config,
    layer: usize,
    q: &[f32],
    sinks: &[f32],
    row_refs: &[RowRef],
    row_scores: &mut Vec<f32>,
    window: &[f32],
    comp_cache: &[f32],
    attn_out: &mut [f32],
) {
    let hd = cfg.head_dim;
    let nh = cfg.n_head;
    let scale = (hd as f32).sqrt().recip();
    let window_base = layer * cfg.window * hd;
    for h in 0..nh {
        let q_h = &q[h * hd..(h + 1) * hd];
        row_scores.clear();
        for row in row_refs.iter() {
            let kv = match *row {
                RowRef::Window(slot) => {
                    &window[window_base + slot * hd..window_base + (slot + 1) * hd]
                }
                RowRef::Compressed(t) => &comp_cache[t * hd..(t + 1) * hd],
            };
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += q_h[d] * kv[d];
            }
            row_scores.push(dot * scale);
        }
        let out_h = &mut attn_out[h * hd..(h + 1) * hd];
        out_h.fill(0.0);
        if row_scores.is_empty() {
            continue;
        }
        let mut max = f32::NEG_INFINITY;
        for &v in row_scores.iter() {
            if v > max {
                max = v;
            }
        }
        if !max.is_finite() {
            continue;
        }
        let sink_w = (sinks[h] - max).exp();
        let mut denom = sink_w;
        for v in row_scores.iter_mut() {
            *v = (*v - max).exp();
            denom += *v;
        }
        if denom == f32::INFINITY || denom <= 0.0 {
            // Sink dominates (`w / inf -> 0`) or empty weights: all-zero output.
            continue;
        }
        let inv_denom = 1.0 / denom;
        for (row, &w) in row_refs.iter().zip(row_scores.iter()) {
            let w = w * inv_denom;
            if w == 0.0 {
                continue;
            }
            let kv = match *row {
                RowRef::Window(slot) => {
                    &window[window_base + slot * hd..window_base + (slot + 1) * hd]
                }
                RowRef::Compressed(t) => &comp_cache[t * hd..(t + 1) * hd],
            };
            for d in 0..hd {
                out_h[d] += w * kv[d];
            }
        }
    }
}

/// Run one token through the whole network (single-token sequential state).
/// An `image` token brings its embedding and router bias (`[layer, expert]`). It
/// takes no part in the n-grams of the Engram table.
#[allow(clippy::too_many_arguments)]
fn forward_core(
    gguf: &GgufFile,
    cfg: &DeepSeekV41Config,
    weights: &RunnerWeights,
    state: &mut SlotState,
    scratch: &mut Scratch,
    engram: Option<&EngramTable>,
    token: u32,
    image: Option<(&[f32], &[f32])>,
    c_new: u32,
    pos: usize,
    need_logits: bool,
    logits: &mut [f32],
) -> Result<(), EngineError> {
    let hidden = cfg.n_embd;
    let hc = cfg.hc_mult;
    let hd = cfg.head_dim;
    let rd = cfg.rope_dim;
    let eps = cfg.rms_eps;

    // Embedding row -> stack (identity copy in all streams).
    let emb = &mut scratch.xin;
    if let Some((row, _)) = image {
        emb.copy_from_slice(row);
    } else {
        let view = mat_view(gguf, "token_embd.weight")?;
        if token as usize >= view.rows {
            return Err(EngineError::InvalidToken(token));
        }
        let start = token as usize * view.row_bytes;
        let row = view
            .bytes
            .get(start..start + view.row_bytes)
            .ok_or_else(|| EngineError::Inference("embedding row out of range".into()))?;
        dequantize_row(view.ty, row, emb)?;
    }
    for s in 0..hc {
        scratch.stack[s * hidden..(s + 1) * hidden].copy_from_slice(emb);
    }
    // Official `Transformer.forward` starts every token's mHC collapse from
    // the identity stream mix `[1, 0, ...]`; a previous token's final FFN pre
    // mix must never leak into the next token's layer-0 attention.
    let mut pre_mix = identity_pre_mix(hc);
    let max_ngram = cfg.engram_max_ngram;
    let mut cvals = [weights.pad_compressed; 8];
    if !cfg.engram_layers.is_empty() {
        cvals[0] = c_new;
        for i in 1..max_ngram.min(8) {
            cvals[i] = state.engram_history[i - 1];
        }
    }

    for layer in 0..cfg.n_layer {
        // Engram injection before this layer's attention.
        if let Some(li) = cfg.engram_layer_index(layer) {
            if let Some(table) = engram.filter(|_| image.is_none()) {
                engram_forward(
                    gguf,
                    cfg,
                    weights,
                    layer,
                    li,
                    table,
                    scratch,
                    &cvals[..max_ngram],
                )?;
            }
        }
        let lw = &weights.layers[layer];
        let inv = &weights.inv_freq[layer];

        // ---- Attention sub-block ----
        mv(
            gguf,
            &format!("blk.{layer}.hc_attn_fn.weight"),
            0,
            &scratch.stack,
            &mut scratch.hc_proj,
        )?;
        hc_mixes(
            &scratch.hc_proj,
            &scratch.stack,
            &lw.hc_attn_base,
            &lw.hc_attn_scale,
            hc,
            cfg.hc_iters,
            eps,
            cfg.hc_eps,
            &mut scratch.w_attn_pre,
            &mut scratch.w_attn_post,
            &mut scratch.w_attn_comb,
        );
        hc_pre(&scratch.stack, hc, hidden, &pre_mix, &mut scratch.xin);
        #[cfg(test)]
        if layer == 0 {
            scratch.layer0_pre_mix_trace.clear();
            scratch.layer0_pre_mix_trace.extend_from_slice(&pre_mix);
        }
        rms_norm(&scratch.xin, &lw.attn_norm, eps, &mut scratch.xin2);
        scratch.xin.copy_from_slice(&scratch.xin2); // xin = normalized attention input

        // qr = q_norm(wq_a . xin); q = wq_b . qr
        mv(
            gguf,
            &format!("blk.{layer}.attn_q_a.weight"),
            0,
            &scratch.xin,
            &mut scratch.qr,
        )?;
        rms_norm(&scratch.qr, &lw.q_a_norm, eps, &mut scratch.q_tmp);
        scratch.qr.copy_from_slice(&scratch.q_tmp);
        mv(
            gguf,
            &format!("blk.{layer}.attn_q_b.weight"),
            0,
            &scratch.qr,
            &mut scratch.q,
        )?;
        for h in 0..cfg.n_head {
            let head = &mut scratch.q[h * hd..(h + 1) * hd];
            rope_tail(head, rd, pos, inv, false);
        }

        // Window KV: kv_norm(wkv . xin) -> rope -> FP8 qd -> ring write.
        {
            let mut kv = std::mem::take(&mut scratch.kv);
            let res = mv(
                gguf,
                &format!("blk.{layer}.attn_kv.weight"),
                0,
                &scratch.xin,
                &mut kv,
            );
            if let Err(e) = res {
                scratch.kv = kv;
                return Err(e);
            }
            rms_norm(&kv, &lw.kv_a_norm, eps, &mut scratch.kv_tmp);
            kv.copy_from_slice(&scratch.kv_tmp);
            rope_tail(&mut kv, rd, pos, inv, false);
            qd_fp8_32(&mut kv);
            let slot = pos % cfg.window;
            let base = (layer * cfg.window + slot) * hd;
            state.window[base..base + hd].copy_from_slice(&kv);
            scratch.kv = kv;
        }
        scratch.row_refs.clear();
        let window_rows = (pos + 1).min(cfg.window);
        let oldest_slot = if pos + 1 >= cfg.window {
            (pos + 1) % cfg.window
        } else {
            0
        };
        for i in 0..window_rows {
            let slot = (oldest_slot + i) % cfg.window;
            scratch.row_refs.push(RowRef::Window(slot));
        }

        // Compressed KV / indexer.
        if cfg.compress_ratios[layer] > 0 {
            let ratio = cfg.compress_ratios[layer] as usize;
            // `xin` is read by the compressor/indexer while `scratch` is
            // mutably borrowed for its buffers; move it aside for the block.
            let xin_attn = std::mem::take(&mut scratch.xin);
            let comp_res = (|| -> Result<(), EngineError> {
                let mut latent_ready = false;
                if cfg.is_kv_source(layer) {
                    latent_ready = compressor_step_with_norm(
                        gguf, cfg, weights, state, scratch, layer, &xin_attn, pos,
                    )?;
                }
                // Index key owner builds its key from the unrotated latent before
                // attention RoPE/quantization touches it.
                if latent_ready && cfg.owns_index_key(layer) {
                    let norm = lw.indexer_k_norm.as_ref().ok_or_else(|| {
                        EngineError::Inference("missing indexer k_norm weights".into())
                    })?;
                    let mut k = std::mem::take(&mut scratch.idx_k);
                    let res = mv(
                        gguf,
                        &format!("blk.{layer}.indexer.attn_k.weight"),
                        0,
                        &scratch.latent,
                        &mut k,
                    );
                    if let Err(e) = res {
                        scratch.idx_k = k;
                        return Err(e);
                    }
                    rms_norm(&k, norm, eps, &mut scratch.idx_tmp);
                    k.copy_from_slice(&scratch.idx_tmp);
                    let group_pos = pos + 1 - ratio;
                    rope_tail(&mut k, rd, group_pos, inv, false);
                    qd_fp4_32_e8m0(&mut k);
                    let cache = state.index_k[layer]
                        .as_mut()
                        .ok_or_else(|| EngineError::Inference("missing index_k cache".into()))?;
                    cache.extend_from_slice(&k);
                    scratch.idx_k = k;
                }
                if cfg.is_index_source(layer) {
                    indexer_topk(gguf, cfg, weights, state, scratch, layer, &xin_attn, pos)?;
                }
                if latent_ready {
                    let group_pos = pos + 1 - ratio;
                    rope_tail(&mut scratch.latent, rd, group_pos, inv, false);
                    qd_fp4_16_e4m3(&mut scratch.latent);
                    let cache = state.compress_kv[layer].as_mut().ok_or_else(|| {
                        EngineError::Inference("missing compress_kv cache".into())
                    })?;
                    cache.extend_from_slice(&scratch.latent);
                }
                let src = cfg.kv_source_for(layer).ok_or_else(|| {
                    EngineError::Inference(format!("no kv source for layer {layer}"))
                })?;
                let src_cache = state.compress_kv[src].as_ref().ok_or_else(|| {
                    EngineError::Inference(format!("missing compress_kv for source {src}"))
                })?;
                for &idx in scratch.shared_topk.iter() {
                    if idx < 0 {
                        continue;
                    }
                    let idx = idx as usize;
                    if idx < cfg.window {
                        continue;
                    }
                    let t = idx - cfg.window;
                    if t < src_cache.len() / hd {
                        scratch.row_refs.push(RowRef::Compressed(t));
                    }
                }
                Ok(())
            })();
            scratch.xin = xin_attn;
            comp_res?;
        }

        // Sparse attention (window + compressed + sink).
        {
            let src = cfg.kv_source_for(layer);
            let comp_cache: &[f32] = match (cfg.compress_ratios[layer] > 0, src) {
                (true, Some(s)) => state.compress_kv[s].as_deref().unwrap_or(&[]),
                _ => &[],
            };
            sparse_attend(
                cfg,
                layer,
                &scratch.q,
                &lw.attn_sinks,
                &scratch.row_refs,
                &mut scratch.row_scores,
                &state.window,
                comp_cache,
                &mut scratch.attn_out,
            );
        }
        // Inverse RoPE on each head, then grouped FP8 output projection.
        for h in 0..cfg.n_head {
            let head = &mut scratch.attn_out[h * hd..(h + 1) * hd];
            rope_tail(head, rd, pos, inv, true);
        }
        let group_dim = cfg.output_group_dim();
        let o_lora = cfg.o_lora_rank;
        for g in 0..cfg.o_groups {
            {
                let group = &mut scratch.attn_out[g * group_dim..(g + 1) * group_dim];
                qd_fp8_32(group);
            }
            mv(
                gguf,
                &format!("blk.{layer}.attn_output_a.weight"),
                g * o_lora,
                &scratch.attn_out[g * group_dim..(g + 1) * group_dim],
                &mut scratch.o_concat[g * o_lora..(g + 1) * o_lora],
            )?;
        }
        mv(
            gguf,
            &format!("blk.{layer}.attn_output_b.weight"),
            0,
            &scratch.o_concat,
            &mut scratch.a,
        )?;
        hc_post(
            &scratch.a,
            &scratch.stack,
            &scratch.w_attn_post,
            &scratch.w_attn_comb,
            hc,
            hidden,
            &mut scratch.next_stack,
        );
        std::mem::swap(&mut scratch.stack, &mut scratch.next_stack);

        // ---- FFN (MoE) sub-block ----
        mv(
            gguf,
            &format!("blk.{layer}.hc_ffn_fn.weight"),
            0,
            &scratch.stack,
            &mut scratch.hc_proj,
        )?;
        hc_mixes(
            &scratch.hc_proj,
            &scratch.stack,
            &lw.hc_ffn_base,
            &lw.hc_ffn_scale,
            hc,
            cfg.hc_iters,
            eps,
            cfg.hc_eps,
            &mut scratch.w_ffn_pre,
            &mut scratch.w_ffn_post,
            &mut scratch.w_ffn_comb,
        );
        hc_pre(
            &scratch.stack,
            hc,
            hidden,
            &scratch.w_attn_pre,
            &mut scratch.xin,
        );
        rms_norm(&scratch.xin, &lw.ffn_norm, eps, &mut scratch.xin2);
        scratch.xin.copy_from_slice(&scratch.xin2);

        // MoE routing.
        mv(
            gguf,
            &format!("blk.{layer}.ffn_gate_inp.weight"),
            0,
            &scratch.xin,
            &mut scratch.router,
        )?;
        sqrt_softplus_scores(&scratch.router, &mut scratch.scores);
        let bias = match image {
            Some((_, bias)) => &bias[layer * cfg.n_expert..(layer + 1) * cfg.n_expert],
            None => &lw.router_bias,
        };
        let selected = select_experts(&scratch.scores, bias, cfg.n_expert_used);
        let route_w = route_weights(&scratch.scores, &selected, cfg.routed_scale);
        let inter = cfg.moe_inter;
        let lim = lw.swiglu_exp;
        scratch.moe_y.fill(0.0);
        let mut gate = std::mem::take(&mut scratch.gate);
        let mut up = std::mem::take(&mut scratch.up);
        let mut hbuf = std::mem::take(&mut scratch.h);
        let mut down = std::mem::take(&mut scratch.down);
        for (rank, &e) in selected.iter().enumerate() {
            let row_gate = e * 2 * inter;
            let res = mv(
                gguf,
                &format!("blk.{layer}.ffn_gate_up_exps.weight"),
                row_gate,
                &scratch.xin,
                &mut gate,
            )
            .and_then(|_| {
                mv(
                    gguf,
                    &format!("blk.{layer}.ffn_gate_up_exps.weight"),
                    row_gate + inter,
                    &scratch.xin,
                    &mut up,
                )
            })
            .and_then(|_| {
                for i in 0..inter {
                    let u = up[i].clamp(-lim, lim);
                    let g = gate[i].min(lim);
                    hbuf[i] = silu(g) * u;
                }
                mv(
                    gguf,
                    &format!("blk.{layer}.ffn_down_exps.weight"),
                    e * hidden,
                    &hbuf,
                    &mut down,
                )
            });
            if let Err(err) = res {
                scratch.gate = gate;
                scratch.up = up;
                scratch.h = hbuf;
                scratch.down = down;
                return Err(err);
            }
            let w = route_w[rank];
            for i in 0..hidden {
                scratch.moe_y[i] += w * down[i];
            }
        }
        scratch.gate = gate;
        scratch.up = up;
        scratch.h = hbuf;
        scratch.down = down;

        // Shared expert (always active, no routing weight).
        let lim_s = lw.swiglu_shexp;
        mv(
            gguf,
            &format!("blk.{layer}.ffn_gate_shexp.weight"),
            0,
            &scratch.xin,
            &mut scratch.sh_gate,
        )?;
        mv(
            gguf,
            &format!("blk.{layer}.ffn_up_shexp.weight"),
            0,
            &scratch.xin,
            &mut scratch.sh_up,
        )?;
        for i in 0..inter {
            let u = scratch.sh_up[i].clamp(-lim_s, lim_s);
            let g = scratch.sh_gate[i].min(lim_s);
            scratch.sh_h[i] = silu(g) * u;
        }
        mv(
            gguf,
            &format!("blk.{layer}.ffn_down_shexp.weight"),
            0,
            &scratch.sh_h,
            &mut scratch.down,
        )?;
        for i in 0..hidden {
            scratch.moe_y[i] += scratch.down[i];
        }
        hc_post(
            &scratch.moe_y,
            &scratch.stack,
            &scratch.w_ffn_post,
            &scratch.w_ffn_comb,
            hc,
            hidden,
            &mut scratch.next_stack,
        );
        std::mem::swap(&mut scratch.stack, &mut scratch.next_stack);
        pre_mix.copy_from_slice(&scratch.w_ffn_pre);
    }

    // Final collapse + norm (+ head).
    hc_pre(&scratch.stack, hc, hidden, &pre_mix, &mut scratch.xin);
    rms_norm(&scratch.xin, &weights.output_norm, eps, &mut scratch.xin2);
    if need_logits {
        mv(gguf, "output.weight", 0, &scratch.xin2, logits)?;
    }
    if !cfg.engram_layers.is_empty() && max_ngram > 1 {
        let hist = state.engram_history;
        state.engram_history = match image {
            // No n-gram reaches over an image.
            Some(_) => [weights.pad_compressed; 3],
            None => [c_new, hist[0], hist[1]],
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek_v41::config::DeepSeekV41Config;
    use crate::deepseek_v41::test_fixture::tiny_gguf;
    use crate::deepseek_v41::test_fixture::*;

    fn small_config() -> DeepSeekV41Config {
        DeepSeekV41Config {
            name: "tiny-ds41".into(),
            n_layer: LAYERS,
            n_vocab: VOCAB as usize,
            n_embd: HIDDEN as usize,
            context_length: 64,
            n_head: HEADS as usize,
            n_head_kv: 1,
            head_dim: HEAD_DIM as usize,
            rope_dim: ROPE_DIM as usize,
            rope_theta: 10000.0,
            compress_rope_theta: 160000.0,
            rope_factor: 16.0,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            rope_orig_ctx: 65536,
            rms_eps: 1e-20,
            q_lora_rank: Q_LORA as usize,
            o_lora_rank: O_LORA as usize,
            o_groups: O_GROUPS as usize,
            window: WINDOW as usize,
            compress_ratios: vec![0, 2, 1, 1],
            kv_source_layers: vec![1, 2],
            index_source_layers: vec![1, 2, 3],
            candidate_source_layer: CAND_SOURCE as usize,
            index_heads: INDEX_HEADS as usize,
            index_head_dim: INDEX_HEAD_DIM as usize,
            index_topk: INDEX_TOPK as usize,
            candidate_block_size: CAND_BLOCK_SIZE as usize,
            candidate_topk_blocks: CAND_BLOCKS as usize,
            n_expert: EXPERTS as usize,
            n_expert_used: EXPERTS_USED as usize,
            moe_inter: MOE_INTER as usize,
            n_expert_shared: 1,
            expert_weights_norm: true,
            routed_scale: 1.5,
            swiglu_clamp_exp: vec![10.0; LAYERS],
            swiglu_clamp_shexp: vec![10.0; LAYERS],
            hc_mult: HC as usize,
            hc_iters: HC_ITER as usize,
            hc_eps: 1e-6,
            engram_layers: vec![ENGRAM_LAYER as usize],
            engram_num_embeddings: vec![ENGRAM_TABLE_ROWS],
            engram_max_ngram: ENGRAM_NGRAM as usize,
            engram_n_heads: ENGRAM_HEADS as usize,
            engram_head_dim: ENGRAM_HEAD_DIM as usize,
            engram_pad_token_id: 2,
            engram_compressed_vocab: 16,
            engram_multipliers: vec![3, 5, 7],
            engram_primes: vec![5, 7, 11, 13],
            engram_offsets: vec![0, 5, 12, 23],
            engram_table_rows: ENGRAM_TABLE_ROWS,
            engram_hot_profile: false,
            table_attached: true,
            dspark: None,
        }
    }

    #[test]
    fn every_token_starts_layer0_from_identity_pre_mix() {
        // Regression for C1: the official Transformer.forward resets the mHC
        // pre-mix to [1, 0, ...] on every forward, so token 1, 2, ... must not
        // inherit the previous token's layer-39 FFN pre-mix at layer 0.
        let gguf = Arc::new(tiny_gguf());
        let cfg = small_config();
        let mut runner = DeepSeekV41Runner::new(gguf, cfg, 16, None, 2).unwrap();
        for (pos, token) in [3u32, 7, 11, 5, 9].into_iter().enumerate() {
            runner.forward_token(token, pos).unwrap();
            assert_eq!(
                runner.scratch.layer0_pre_mix_trace,
                vec![1.0, 0.0],
                "layer-0 pre_mix at token position {pos}"
            );
            assert!(runner.logits().iter().all(|v| v.is_finite()));
        }
        // Rewind replay and fresh reset also restart from identity on every
        // token, with the same trace invariant.
        runner.rewind(2).unwrap();
        runner.forward_token(11, 2).unwrap();
        assert_eq!(runner.scratch.layer0_pre_mix_trace, vec![1.0, 0.0]);
        runner.reset();
        runner.forward_token(3, 0).unwrap();
        assert_eq!(runner.scratch.layer0_pre_mix_trace, vec![1.0, 0.0]);
        runner.forward_token(7, 1).unwrap();
        assert_eq!(runner.scratch.layer0_pre_mix_trace, vec![1.0, 0.0]);
    }
}
