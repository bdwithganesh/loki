//! High-level engine API: loading, chat rendering, generation and streaming.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use loki_gguf::GgufFile;
use loki_tokenizer::{ModelKind, StreamDecoder, Tokenizer};
use serde::{Deserialize, Serialize};

use crate::chat::{render_chat_template, ChatMessage, ChatOptions, ThinkChannel, ThinkParser};
use crate::config::{Device, GpuLayers, GpuWeightFormat, KvCacheType, ModelConfig};
use crate::forward::Runner;
use crate::grammar::{JsonConstraint, JsonState, JsonTokenMasker};
use crate::planner::{plan_gpu_layers, DEFAULT_VRAM_BUDGET_MIB, MIB};
use crate::sampler::{greedy_token, is_deterministic_greedy, sample_token, Rng, SamplingParams};
use crate::speculative::{
    is_strong_acceptance, prompt_lookup, round_is_profitable, verify_greedy, DraftGate,
    SpeculativeMode, DEFAULT_DRAFT_MAX, SPEC_MAX_DRAFTS,
};
use crate::EngineError;

/// Default KV-cache capacity when `context_size` is not given explicitly.
pub const DEFAULT_CONTEXT_CAP: usize = 8192;

#[derive(Debug, Clone)]
pub struct EngineOptions {
    /// KV cache capacity in tokens. Defaults to `min(model.context_length, 8192)`.
    pub context_size: Option<usize>,
    /// Compute backend: Auto (GPU when available), Cpu, or Gpu.
    pub device: Device,
    /// Number of concurrent sequence slots (`>= 1`). Each slot owns one KV cache.
    pub max_slots: usize,
    /// Reuse matching prompt prefixes from each slot's previous KV cache.
    pub prompt_cache: bool,
    /// Weight precision stored on the GPU (`f16` default, or `f32`).
    pub gpu_weights: GpuWeightFormat,
    /// Number of transformer layers to offload to the GPU.
    ///
    /// `All` (default) = all layers (full GPU offload); `Fixed(0)` = CPU only;
    /// `Fixed(n)` with `0 < n < n_layer` = hybrid, last `n` layers plus the
    /// output head on the GPU and the first `n_layer - n` layers on the CPU;
    /// `Fixed(n)` with `n >= n_layer` = full GPU offload; `Auto` = largest
    /// number of GPU layers that fits `vram_budget_mib`.
    pub gpu_layers: GpuLayers,
    /// KV cache element format (`f16` default, or `int8`).
    pub kv_type: KvCacheType,
    /// VRAM budget in MiB for `gpu_layers == GpuLayers::Auto`
    /// (`None` uses [`DEFAULT_VRAM_BUDGET_MIB`]).
    pub vram_budget_mib: Option<u64>,
    /// Speculative decoding mode for deterministic greedy requests.
    /// `Auto` uses prompt-lookup drafting, or the draft GGUF model when
    /// `draft_model` is set; `Prompt` forces prompt-lookup; `Draft` requires
    /// `draft_model`.
    pub speculative: SpeculativeMode,
    /// Optional draft GGUF model used by `Auto` (when set) and `Draft` modes.
    /// Loaded on a CPU runner with its own KV cache.
    pub draft_model: Option<PathBuf>,
    /// Maximum draft tokens proposed per speculative round (`1..=8`).
    pub draft_max: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            context_size: None,
            device: Device::Auto,
            max_slots: 1,
            prompt_cache: true,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::All,
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            speculative: SpeculativeMode::default(),
            draft_model: None,
            draft_max: DEFAULT_DRAFT_MAX,
        }
    }
}

/// Per-slot status exposed by [`Engine::slot_statuses`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SlotStatus {
    pub id: usize,
    pub busy: bool,
    pub cached_tokens: usize,
}

/// Hybrid CPU/GPU execution backend for partial layer offload.
///
/// The first `gpu.first_layer()` transformer layers run on the CPU (mmapped
/// GGUF weights) and the remaining layers plus the output head run on the GPU.
/// CPU and GPU each own a KV cache slice and advance in lockstep.
#[cfg(feature = "gpu")]
struct HybridRunner {
    cpu: Runner,
    gpu: crate::gpu::GpuRunner,
    logits: Vec<f32>,
}

#[cfg(feature = "gpu")]
impl HybridRunner {
    fn new(cpu: Runner, gpu: crate::gpu::GpuRunner) -> Self {
        Self {
            cpu,
            gpu,
            logits: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.cpu.reset();
        self.gpu.reset();
    }

    fn rewind(&mut self, pos: usize) {
        self.cpu.rewind(pos);
        self.gpu.rewind(pos);
    }

    fn position(&self) -> usize {
        debug_assert_eq!(self.cpu.position(), self.gpu.position());
        self.gpu.position()
    }

    fn kv_bytes(&self) -> usize {
        self.cpu.kv_bytes() + self.gpu.kv_bytes()
    }

    fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        let hidden = self
            .cpu
            .forward_prefix_hidden(token, pos, self.gpu.first_layer())?;
        let result = match self.gpu.forward_from_hidden(&hidden, pos, true) {
            Ok(Some(logits)) => {
                self.logits.clear();
                self.logits.extend_from_slice(logits);
                Ok(())
            }
            Ok(None) => Err(EngineError::Inference(
                "GPU backend did not return logits".to_string(),
            )),
            Err(e) => Err(e),
        };
        if let Err(e) = result {
            // Keep CPU and GPU KV positions in sync after a GPU failure.
            self.cpu.rewind(pos);
            self.gpu.rewind(pos);
            return Err(e);
        }
        Ok(&self.logits)
    }

    /// Hybrid prompt prefill: batch the CPU-resident prefix layers in chunks,
    /// then run the GPU-resident suffix token-by-token from each hidden state.
    fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let cpu_pos = self.cpu.position();
        let gpu_pos = self.gpu.position();
        if cpu_pos != start_pos || gpu_pos != start_pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {start_pos}",
                cpu_pos
            )));
        }
        if tokens.is_empty() {
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("KV cache position overflow".to_string()))?;
        let capacity = self.cpu.capacity().min(self.gpu.capacity());
        if end > capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity,
            });
        }
        let n_vocab = self.cpu.config().n_vocab;
        for &token in tokens {
            if token as usize >= n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let n_layers = self.gpu.first_layer();
        let n_embd = self.cpu.config().n_embd;
        let mut pos = start_pos;
        let mut idx = 0usize;
        let mut result: Option<Vec<f32>> = None;
        while idx < tokens.len() {
            let b = (tokens.len() - idx).min(crate::forward::CPU_BATCH_MAX);
            let chunk = &tokens[idx..idx + b];
            let last_chunk = idx + b == tokens.len();
            let hidden = match self.cpu.forward_prefix_hidden_batch(chunk, pos, n_layers) {
                Ok(h) => h,
                Err(e) => {
                    // Keep CPU and GPU KV positions in lockstep after an error.
                    self.cpu.rewind(pos);
                    self.gpu.rewind(pos);
                    return Err(e);
                }
            };
            for j in 0..b {
                let want = need_last_logits && last_chunk && j + 1 == b;
                let h = &hidden[j * n_embd..(j + 1) * n_embd];
                match self.gpu.forward_from_hidden(h, pos + j, want) {
                    Ok(Some(logits)) => {
                        if want {
                            result = Some(logits.to_vec());
                        }
                    }
                    Ok(None) => {
                        if want {
                            self.cpu.rewind(pos);
                            self.gpu.rewind(pos);
                            return Err(EngineError::Inference(
                                "GPU backend did not return logits".to_string(),
                            ));
                        }
                    }
                    Err(e) => {
                        // GPU failed mid-chunk: roll both caches back to the
                        // chunk start so the pair stays consistent.
                        self.cpu.rewind(pos);
                        self.gpu.rewind(pos);
                        return Err(e);
                    }
                }
            }
            pos += b;
            idx += b;
        }
        if need_last_logits && result.is_none() {
            return Err(EngineError::Inference(
                "GPU backend did not return logits".to_string(),
            ));
        }
        Ok(result)
    }

    /// Hybrid speculative verification: run the CPU-resident prefix layers for
    /// the whole batch at once, then run the GPU-resident suffix
    /// token-by-token from each hidden state, collecting the logits row for
    /// every candidate position (`[tokens.len(), n_vocab]`).
    fn verify_tokens(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>, EngineError> {
        let cpu_pos = self.cpu.position();
        let gpu_pos = self.gpu.position();
        if cpu_pos != start_pos || gpu_pos != start_pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {start_pos}",
                cpu_pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("KV cache position overflow".to_string()))?;
        let capacity = self.cpu.capacity().min(self.gpu.capacity());
        if end > capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity,
            });
        }
        let n_vocab = self.cpu.config().n_vocab;
        for &token in tokens {
            if token as usize >= n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let n_embd = self.cpu.config().n_embd;
        let n_layers = self.gpu.first_layer();
        let hidden = match self
            .cpu
            .forward_prefix_hidden_batch(tokens, start_pos, n_layers)
        {
            Ok(h) => h,
            Err(e) => {
                self.cpu.rewind(start_pos);
                self.gpu.rewind(start_pos);
                return Err(e);
            }
        };
        let mut out = vec![0.0f32; tokens.len() * n_vocab];
        for (j, row) in out.chunks_mut(n_vocab).enumerate() {
            let h = &hidden[j * n_embd..(j + 1) * n_embd];
            match self.gpu.forward_from_hidden(h, start_pos + j, true) {
                Ok(Some(logits)) => row.copy_from_slice(logits),
                Ok(None) => {
                    self.cpu.rewind(start_pos);
                    self.gpu.rewind(start_pos);
                    return Err(EngineError::Inference(
                        "GPU backend did not return logits".to_string(),
                    ));
                }
                Err(e) => {
                    // Roll both caches back to the batch start so the pair
                    // stays consistent after a suffix failure.
                    self.cpu.rewind(start_pos);
                    self.gpu.rewind(start_pos);
                    return Err(e);
                }
            }
        }
        Ok(out)
    }
}

/// CPU, full-GPU or hybrid execution backend behind one engine slot.
enum RunnerBackend {
    Cpu(Runner),
    #[cfg(feature = "gpu")]
    Gpu(crate::gpu::GpuRunner),
    #[cfg(feature = "gpu")]
    Hybrid(HybridRunner),
}

impl RunnerBackend {
    fn reset(&mut self) {
        match self {
            RunnerBackend::Cpu(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.reset(),
        }
    }

    fn rewind(&mut self, pos: usize) {
        match self {
            RunnerBackend::Cpu(r) => r.rewind(pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.rewind(pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.rewind(pos),
        }
    }

    fn position(&self) -> usize {
        match self {
            RunnerBackend::Cpu(r) => r.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.position(),
        }
    }

    fn kv_bytes(&self) -> usize {
        match self {
            RunnerBackend::Cpu(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.kv_bytes(),
        }
    }

    fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        match self {
            RunnerBackend::Cpu(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.forward_token(token, pos),
        }
    }

    fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        match self {
            RunnerBackend::Cpu(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => {
                if g.has_embed_step() {
                    g.prefill_tokens(tokens, start_pos, need_last_logits)
                } else {
                    prefill_sequential(tokens, start_pos, need_last_logits, |token, pos, want| {
                        if want {
                            Ok(Some(g.forward_token(token, pos)?.to_vec()))
                        } else {
                            g.forward_token_no_logits(token, pos)?;
                            Ok(None)
                        }
                    })
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.prefill_tokens(tokens, start_pos, need_last_logits),
        }
    }

    /// Feed a batch of candidate tokens at `start_pos..` and return the
    /// vocabulary logits for every candidate position as a row-major
    /// `[tokens.len(), n_vocab]` buffer. On success the runner position is
    /// `start_pos + tokens.len()`; callers rewind to the accepted prefix.
    fn verify_tokens(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>, EngineError> {
        match self {
            RunnerBackend::Cpu(r) => r.verify_batch(tokens, start_pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => {
                if g.has_embed_step() {
                    g.verify_tokens(tokens, start_pos)
                } else {
                    Err(EngineError::Inference(
                        "GPU runner has no embedding step for speculative verification".to_string(),
                    ))
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.verify_tokens(tokens, start_pos),
        }
    }
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn prefill_sequential<F>(
    tokens: &[u32],
    start_pos: usize,
    need_last_logits: bool,
    mut forward: F,
) -> Result<Option<Vec<f32>>, EngineError>
where
    F: FnMut(u32, usize, bool) -> Result<Option<Vec<f32>>, EngineError>,
{
    let mut last = None;
    for (i, &token) in tokens.iter().enumerate() {
        let want = need_last_logits && i + 1 == tokens.len();
        if let Some(logits) = forward(token, start_pos + i, want)? {
            last = Some(logits);
        }
    }
    Ok(last)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
        }
    }
}

impl std::fmt::Display for FinishReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub tokens_per_second: f64,
    pub finish_reason: FinishReason,
    pub seed: u64,
    /// The caller-supplied stop string that ended generation, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    /// Prompt tokens served from the slot's cached KV prefix instead of prefill.
    #[serde(default)]
    pub cached_prompt_tokens: usize,
    /// Number of speculative verification rounds executed for this request.
    #[serde(default)]
    pub speculative_rounds: usize,
    /// Draft tokens proposed by the drafter and verified by the target.
    #[serde(default)]
    pub draft_tokens_offered: usize,
    /// Draft tokens accepted by the target (verified greedy match).
    #[serde(default)]
    pub draft_tokens_accepted: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationOutput {
    pub content: String,
    pub reasoning: String,
    pub finish_reason: FinishReason,
    pub stats: GenerationStats,
    /// Generated token ids in order (excluding the terminating stop token).
    #[serde(default)]
    pub tokens: Vec<u32>,
}

impl GenerationOutput {
    pub fn text(&self) -> &str {
        &self.content
    }
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta { text: String, reasoning: bool },
    Done(GenerationStats),
}

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    /// Raw prompt text. Ignored when `prompt_tokens` is set.
    pub prompt: String,
    /// Pre-tokenized prompt IDs; bypasses tokenization of `prompt`.
    pub prompt_tokens: Option<Vec<u32>>,
    pub params: SamplingParams,
    /// Split `...` reasoning out of the content stream.
    pub parse_reasoning: bool,
    /// Optional constrained-decoding grammar (JSON object/schema).
    pub json_constraint: Option<JsonConstraint>,
}

impl GenerateRequest {
    pub fn new(prompt: impl Into<String>, params: SamplingParams) -> Self {
        Self {
            prompt: prompt.into(),
            prompt_tokens: None,
            params,
            parse_reasoning: true,
            json_constraint: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub architecture: String,
    pub path: String,
    pub n_params: u64,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub is_moe: bool,
    pub context_length: usize,
    pub context_capacity: usize,
    pub rope_freq_base: f32,
    pub rope_dim: usize,
    pub rope_scaling: String,
    pub rms_eps: f32,
    pub file_type: Option<u32>,
    pub quantization: Vec<String>,
    pub tensor_bytes: u64,
    pub kv_cache_bytes: usize,
    pub tokenizer_kind: String,
    pub tokenizer_pre: String,
    pub chat_template: bool,
    /// Active compute backend, e.g. `"cpu"` or `"gpu: NVIDIA GeForce RTX 4080 (Vulkan, DiscreteGpu)"`.
    #[serde(default)]
    pub backend: String,
    /// Number of concurrent sequence slots.
    #[serde(default)]
    pub max_slots: usize,
    /// KV cache element format (`"f16"` or `"int8"`).
    #[serde(default)]
    pub kv_type: String,
    /// Effective speculative decoding mode (`off`, `prompt` or `draft`).
    #[serde(default)]
    pub speculative: String,
    /// Draft GGUF model path when a draft model is loaded.
    #[serde(default)]
    pub draft_model: Option<String>,
    /// Maximum draft tokens proposed per speculative round.
    #[serde(default)]
    pub draft_max: usize,
}

struct SlotPool {
    free: Vec<usize>,
    busy: Vec<bool>,
    /// Token prefix currently resident in each slot's KV cache.
    cache_tokens: Vec<Vec<u32>>,
}

/// Mutable state of the optional draft GGUF model (CPU runner, own KV cache).
struct DraftRunner {
    runner: Runner,
    /// Accepted token prefix currently resident in the draft KV cache.
    /// `committed.len() == runner.position()` outside of draft proposal.
    committed: Vec<u32>,
    /// Draft logits for the next token after `committed`.
    logits: Vec<f32>,
    logits_ok: bool,
}

impl DraftRunner {
    /// Start a request: reuse the longest cached draft prefix (when prompt
    /// caching is enabled) and prefill the remaining prompt tokens.
    fn begin_request(&mut self, prompt_ids: &[u32], prompt_cache: bool) -> Result<(), EngineError> {
        let mut reused = 0usize;
        if prompt_cache && !self.committed.is_empty() {
            let lcp = common_prefix_len(&self.committed, prompt_ids);
            reused = lcp
                .min(prompt_ids.len().saturating_sub(1))
                .min(self.runner.position());
        }
        self.runner.rewind(reused);
        self.committed.truncate(reused);
        self.logits_ok = false;
        let tail = &prompt_ids[reused..];
        let last = self.runner.prefill_batch(tail, reused, true)?;
        self.committed.extend_from_slice(tail);
        match last {
            Some(l) => {
                self.logits = l;
                self.logits_ok = true;
                Ok(())
            }
            None => Err(EngineError::Inference(
                "draft model prefill did not produce logits".to_string(),
            )),
        }
    }

    /// Feed accepted history tokens `history[committed.len()..up_to]` into the
    /// draft KV cache (skipped for tokens already resident).
    fn sync_to(&mut self, history: &[u32], up_to: usize) -> Result<(), EngineError> {
        if up_to < self.committed.len() || history.len() < up_to {
            return Err(EngineError::Inference(format!(
                "draft model sync out of range: committed {}, target {up_to}, history {}",
                self.committed.len(),
                history.len()
            )));
        }
        if up_to == self.committed.len() {
            if !self.logits_ok {
                // Recompute the logits of the last committed token so the
                // draft distribution corresponds to position `up_to`.
                let pos = up_to.checked_sub(1).ok_or_else(|| {
                    EngineError::Inference("draft model has no prompt tokens".to_string())
                })?;
                let tok = history[pos];
                self.runner.rewind(pos);
                self.committed.truncate(pos);
                let l = self.runner.forward_token(tok, pos)?.to_vec();
                self.committed.push(tok);
                self.logits = l;
                self.logits_ok = true;
            }
            return Ok(());
        }
        for i in self.committed.len()..up_to {
            let tok = history[i];
            let l = self.runner.forward_token(tok, i)?.to_vec();
            self.committed.push(tok);
            self.logits = l;
        }
        self.logits_ok = true;
        Ok(())
    }

    /// Propose up to `max_drafts` greedy draft tokens starting at `pos` (the
    /// draft must already be synced to `pos`). Every proposed draft is fed
    /// into the draft KV cache, so accepted drafts remain resident and
    /// rejected ones are discarded by [`DraftRunner::accept_and_rewind`].
    fn propose(&mut self, pos: usize, max_drafts: usize) -> Result<Vec<u32>, EngineError> {
        let params = SamplingParams::greedy(1);
        let mut drafts = Vec::with_capacity(max_drafts);
        for i in 0..max_drafts {
            let draft = greedy_token(&mut self.logits, &[], &params)?;
            drafts.push(draft);
            let l = self.runner.forward_token(draft, pos + i)?.to_vec();
            self.logits = l;
        }
        self.logits_ok = false;
        Ok(drafts)
    }

    /// After target verification accepted `accepted_drafts` (out of the
    /// proposed batch fed into the draft KV), commit those tokens and rewind
    /// the draft KV past the rejected draft rows.
    fn accept_and_rewind(&mut self, accepted_drafts: &[u32], keep: usize) {
        debug_assert_eq!(self.committed.len() + accepted_drafts.len(), keep);
        self.committed.extend_from_slice(accepted_drafts);
        let keep = keep.min(self.committed.len());
        self.committed.truncate(keep);
        self.runner.rewind(keep);
        self.logits_ok = false;
    }

    /// Shrink the committed draft prefix (used when generation stops before
    /// every accepted draft was forwarded) and discard trailing draft rows.
    fn truncate_to(&mut self, keep: usize) {
        let keep = keep.min(self.committed.len());
        self.committed.truncate(keep);
        self.runner.rewind(keep);
        self.logits_ok = false;
    }
}

/// Shared draft model handle (single CPU runner + KV cache, mutex-protected).
struct DraftModel {
    runner: Mutex<DraftRunner>,
    path: String,
}

impl DraftModel {
    fn load(
        path: &Path,
        target_tokenizer: &Tokenizer,
        target_vocab: usize,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        let err = |msg: String| EngineError::DraftModel(msg);
        let gguf = Arc::new(GgufFile::open(path).map_err(|e| {
            err(format!(
                "failed to open draft model '{}': {e}",
                path.display()
            ))
        })?);
        let tokenizer = Tokenizer::from_gguf(&gguf).map_err(|e| {
            err(format!(
                "failed to load draft tokenizer '{}': {e}",
                path.display()
            ))
        })?;
        let config = ModelConfig::from_gguf(&gguf).map_err(|e| {
            err(format!(
                "failed to read draft model config '{}': {e}",
                path.display()
            ))
        })?;
        if tokenizer.vocab_size() != config.n_vocab {
            return Err(err(format!(
                "draft model '{}': tokenizer has {} tokens but the embedding table has {} rows",
                path.display(),
                tokenizer.vocab_size(),
                config.n_vocab
            )));
        }
        if config.n_vocab != target_vocab {
            return Err(err(format!(
                "draft model '{}' is incompatible with the target model: vocabulary size {} differs from target vocabulary size {}",
                path.display(),
                config.n_vocab,
                target_vocab
            )));
        }
        if let Some(reason) = target_tokenizer.vocab_mismatch(&tokenizer) {
            return Err(err(format!(
                "draft model '{}' is incompatible with the target model tokenizer: {reason}",
                path.display()
            )));
        }
        // The draft model runs on a CPU runner with an f16 KV cache: int8 KV
        // would only add quantization noise to proposals that the target
        // verifies exactly anyway.
        let runner =
            Runner::new(Arc::clone(&gguf), config, capacity, KvCacheType::F16).map_err(|e| {
                err(format!(
                    "failed to initialize draft model '{}': {e}",
                    path.display()
                ))
            })?;
        Ok(Self {
            runner: Mutex::new(DraftRunner {
                runner,
                committed: Vec::new(),
                logits: Vec::new(),
                logits_ok: false,
            }),
            path: path.display().to_string(),
        })
    }
}

struct Inner {
    slots: Vec<Mutex<RunnerBackend>>,
    pool: Mutex<SlotPool>,
    pool_cv: Condvar,
    prompt_cache: bool,
    capacity: usize,
    tokenizer: Tokenizer,
    config: ModelConfig,
    chat_template: Option<String>,
    info: ModelInfo,
    /// Effective speculative mode (`Off`, `Prompt` or `Draft`).
    speculative: SpeculativeMode,
    draft_max: usize,
    /// Draft GGUF model; present only when the effective mode is `Draft`.
    draft: Option<Arc<DraftModel>>,
}

/// Thread-safe handle to a loaded model. Generation requests are serialized.
#[derive(Clone)]
pub struct Engine {
    inner: Arc<Inner>,
}

static SEED_COUNTER: AtomicU64 = AtomicU64::new(0);

fn random_seed() -> u64 {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let c = SEED_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
    (t ^ c.wrapping_mul(0x9E37_79B9_7F4A_7C15)).rotate_left(17) | 1
}

fn extract_template(gguf: &GgufFile) -> Option<String> {
    if let Some(t) = gguf.get_str("tokenizer.chat_template") {
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    for (k, v) in gguf.metadata() {
        if k.starts_with("tokenizer.chat_template.") {
            if let Some(s) = v.as_str() {
                if !s.is_empty() {
                    return Some(s.to_string());
                }
            }
        }
    }
    None
}

struct WeightStats {
    n_params: u64,
    tensor_bytes: u64,
    quantization: Vec<String>,
}

fn cpu_backends(
    gguf: &Arc<GgufFile>,
    config: &ModelConfig,
    capacity: usize,
    slots: usize,
    kv_type: KvCacheType,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let mut runners = Vec::with_capacity(slots);
    for _ in 0..slots {
        runners.push(RunnerBackend::Cpu(Runner::new(
            Arc::clone(gguf),
            config.clone(),
            capacity,
            kv_type,
        )?));
    }
    let label = if kv_type == KvCacheType::Int8 {
        "cpu, kv int8".to_string()
    } else {
        "cpu".to_string()
    };
    Ok((runners, label))
}

fn kv_label_suffix(kv_type: KvCacheType) -> &'static str {
    if kv_type == KvCacheType::Int8 {
        ", kv int8"
    } else {
        ""
    }
}

#[cfg(feature = "gpu")]
fn load_gpu_backends(
    gguf: &Arc<GgufFile>,
    config: &ModelConfig,
    capacity: usize,
    slots: usize,
    required: bool,
    gpu_weights: GpuWeightFormat,
    gpu_layers: GpuLayers,
    kv_type: KvCacheType,
    plan: Option<&crate::planner::GpuPlan>,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let total_layers = config.n_layer;
    let count = match gpu_layers {
        GpuLayers::All | GpuLayers::Auto => total_layers,
        GpuLayers::Fixed(n) => n.min(total_layers),
    };
    if count == 0 {
        return cpu_backends(gguf, config, capacity, slots, kv_type);
    }
    let kv_suffix = kv_label_suffix(kv_type);
    let result = if count >= total_layers {
        crate::gpu::create_gpu_runners(gguf.as_ref(), config, capacity, slots, gpu_weights, kv_type)
            .map(|(runners, label)| {
                let backends: Vec<RunnerBackend> =
                    runners.into_iter().map(RunnerBackend::Gpu).collect();
                let backend = if let Some(p) = plan {
                    format!(
                        "gpu(auto): {} GPU layers on {label} within {} MiB budget [{}]{}",
                        p.gpu_layers,
                        p.budget_bytes / MIB,
                        p.breakdown(),
                        kv_suffix
                    )
                } else {
                    format!("gpu: {label}{kv_suffix}")
                };
                (backends, backend)
            })
    } else {
        crate::gpu::create_gpu_runners_partial(
            gguf.as_ref(),
            config,
            capacity,
            slots,
            gpu_weights,
            count,
            kv_type,
        )
        .and_then(|(gpu_runners, label)| {
            let cpu_layers = total_layers - count;
            let mut backends = Vec::with_capacity(gpu_runners.len());
            for gpu in gpu_runners {
                let cpu = Runner::new_with_kv_layers(
                    Arc::clone(gguf),
                    config.clone(),
                    capacity,
                    kv_type,
                    cpu_layers,
                )
                .map_err(|e| e.to_string())?;
                backends.push(RunnerBackend::Hybrid(HybridRunner::new(cpu, gpu)));
            }
            let backend = if let Some(p) = plan {
                format!(
                    "hybrid(auto): {count} GPU layers (last) + {cpu_layers} CPU layers on {label} within {} MiB budget [{}]{}",
                    p.budget_bytes / MIB,
                    p.breakdown(),
                    kv_suffix
                )
            } else {
                format!(
                    "hybrid: {count} GPU layers (last) + {cpu_layers} CPU layers on {label}{kv_suffix}"
                )
            };
            Ok((backends, backend))
        })
    };
    match result {
        Ok(v) => Ok(v),
        Err(msg) if required => Err(EngineError::Inference(format!(
            "GPU backend requested but failed to initialize: {msg}"
        ))),
        Err(msg) => Err(EngineError::Inference(msg)),
    }
}

#[cfg(not(feature = "gpu"))]
fn load_gpu_backends(
    _gguf: &Arc<GgufFile>,
    _config: &ModelConfig,
    _capacity: usize,
    _slots: usize,
    required: bool,
    _gpu_weights: GpuWeightFormat,
    _gpu_layers: GpuLayers,
    _kv_type: KvCacheType,
    _plan: Option<&crate::planner::GpuPlan>,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let msg =
        "GPU support is not compiled in (build loki-engine with the `gpu` feature)".to_string();
    if required {
        Err(EngineError::Inference(format!(
            "GPU backend requested but unavailable: {msg}"
        )))
    } else {
        Err(EngineError::Inference(msg))
    }
}

#[allow(clippy::too_many_arguments)]
fn load_backends(
    gguf: &Arc<GgufFile>,
    config: &ModelConfig,
    capacity: usize,
    slots: usize,
    device: Device,
    gpu_weights: GpuWeightFormat,
    gpu_layers: GpuLayers,
    kv_type: KvCacheType,
    vram_budget_mib: Option<u64>,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let slots = slots.max(1);
    if gpu_layers == GpuLayers::Fixed(0) || device == Device::Cpu {
        return cpu_backends(gguf, config, capacity, slots, kv_type);
    }
    // Resolve `auto` before initializing the GPU so the plan is deterministic
    // and `Device::Gpu` can report a clear error when nothing fits.
    let mut plan: Option<crate::planner::GpuPlan> = None;
    let resolved = match gpu_layers {
        GpuLayers::Auto => {
            let budget_mib = vram_budget_mib.unwrap_or(DEFAULT_VRAM_BUDGET_MIB);
            let p = plan_gpu_layers(
                gguf.as_ref(),
                config,
                capacity,
                slots,
                gpu_weights,
                kv_type,
                budget_mib,
            )?;
            if p.gpu_layers == 0 {
                if device == Device::Gpu {
                    return Err(EngineError::Inference(format!(
                        "auto GPU layer planner selected 0 GPU layers ({}); use --device cpu or raise --vram-budget-mib",
                        p.summary()
                    )));
                }
                let (runners, _) = cpu_backends(gguf, config, capacity, slots, kv_type)?;
                let next = p
                    .next_total_bytes
                    .map(|b| format!("{:.1} MiB", b as f64 / MIB as f64))
                    .unwrap_or_else(|| "an unknown amount".to_string());
                let label = format!(
                    "cpu (auto: 0/{} GPU layers fit within {} MiB budget; 1 layer would need {}{})",
                    config.n_layer,
                    budget_mib,
                    next,
                    kv_label_suffix(kv_type)
                );
                return Ok((runners, label));
            }
            let layers = p.gpu_layers;
            plan = Some(p);
            GpuLayers::Fixed(layers)
        }
        other => other,
    };
    match device {
        Device::Cpu => cpu_backends(gguf, config, capacity, slots, kv_type),
        Device::Gpu => load_gpu_backends(
            gguf,
            config,
            capacity,
            slots,
            true,
            gpu_weights,
            resolved,
            kv_type,
            plan.as_ref(),
        ),
        Device::Auto => {
            match load_gpu_backends(
                gguf,
                config,
                capacity,
                slots,
                false,
                gpu_weights,
                resolved,
                kv_type,
                plan.as_ref(),
            ) {
                Ok(gpu) => Ok(gpu),
                Err(_) => cpu_backends(gguf, config, capacity, slots, kv_type),
            }
        }
    }
}

fn collect_weight_stats(gguf: &GgufFile) -> WeightStats {
    let mut n_params = 0u64;
    let mut tensor_bytes = 0u64;
    let mut quant = BTreeSet::new();
    for t in gguf.tensors() {
        n_params = n_params.saturating_add(t.numel);
        tensor_bytes = tensor_bytes.saturating_add(t.byte_len as u64);
        quant.insert(format!("{:?}", t.ty));
    }
    WeightStats {
        n_params,
        tensor_bytes,
        quantization: quant.into_iter().collect(),
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

struct SlotGuard<'a> {
    inner: &'a Inner,
    index: usize,
    runner: MutexGuard<'a, RunnerBackend>,
    cached: Vec<u32>,
    kv_tokens: Vec<u32>,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        let tokens = std::mem::take(&mut self.kv_tokens);
        let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        if self.inner.prompt_cache {
            pool.cache_tokens[self.index] = tokens;
        } else {
            pool.cache_tokens[self.index].clear();
        }
        pool.busy[self.index] = false;
        pool.free.push(self.index);
        drop(pool);
        self.inner.pool_cv.notify_one();
    }
}

fn acquire_slot<'a>(inner: &'a Inner, prompt_ids: &[u32]) -> SlotGuard<'a> {
    let mut pool = inner.pool.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if !pool.free.is_empty() {
            let mut best_pos = 0usize;
            if inner.prompt_cache {
                let mut best_lcp = 0usize;
                for (pos, &idx) in pool.free.iter().enumerate() {
                    let lcp = common_prefix_len(&pool.cache_tokens[idx], prompt_ids);
                    if lcp > best_lcp {
                        best_lcp = lcp;
                        best_pos = pos;
                    }
                }
            }
            let slot_idx = pool.free.remove(best_pos);
            pool.busy[slot_idx] = true;
            let cached = if inner.prompt_cache {
                pool.cache_tokens[slot_idx].clone()
            } else {
                Vec::new()
            };
            drop(pool);
            let runner = inner.slots[slot_idx]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            return SlotGuard {
                inner,
                index: slot_idx,
                runner,
                cached,
                kv_tokens: Vec::new(),
            };
        }
        pool = inner.pool_cv.wait(pool).unwrap_or_else(|e| e.into_inner());
    }
}

impl Engine {
    pub fn load(path: impl AsRef<Path>, options: EngineOptions) -> Result<Self, EngineError> {
        let path = path.as_ref();
        let gguf = Arc::new(GgufFile::open(path)?);
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let config = ModelConfig::from_gguf(&gguf)?;
        if tokenizer.vocab_size() != config.n_vocab {
            return Err(EngineError::VocabMismatch {
                tokenizer: tokenizer.vocab_size(),
                embedding: config.n_vocab,
            });
        }
        let capacity = options
            .context_size
            .unwrap_or_else(|| config.context_length.min(DEFAULT_CONTEXT_CAP));
        if options.draft_max == 0 || options.draft_max > SPEC_MAX_DRAFTS {
            return Err(EngineError::InvalidSpeculative(format!(
                "draft_max must be between 1 and {SPEC_MAX_DRAFTS}, got {}",
                options.draft_max
            )));
        }
        let mode = match options.speculative {
            SpeculativeMode::Off => SpeculativeMode::Off,
            SpeculativeMode::Auto => {
                if options.draft_model.is_some() {
                    SpeculativeMode::Draft
                } else {
                    SpeculativeMode::Prompt
                }
            }
            SpeculativeMode::Prompt => {
                if options.draft_model.is_some() {
                    return Err(EngineError::InvalidSpeculative(
                        "--draft-model cannot be combined with --speculative prompt; use --speculative auto or draft".to_string(),
                    ));
                }
                SpeculativeMode::Prompt
            }
            SpeculativeMode::Draft => {
                if options.draft_model.is_none() {
                    return Err(EngineError::InvalidSpeculative(
                        "--speculative draft requires --draft-model <path>".to_string(),
                    ));
                }
                SpeculativeMode::Draft
            }
        };
        let draft = match (mode, options.draft_model.as_deref()) {
            (SpeculativeMode::Draft, Some(path)) => Some(Arc::new(DraftModel::load(
                path,
                &tokenizer,
                config.n_vocab,
                capacity,
            )?)),
            _ => None,
        };
        let stats = collect_weight_stats(&gguf);
        let chat_template = extract_template(&gguf);
        let max_slots = options.max_slots.max(1);
        let (runners, backend_label) = load_backends(
            &gguf,
            &config,
            capacity,
            max_slots,
            options.device,
            options.gpu_weights,
            options.gpu_layers,
            options.kv_type,
            options.vram_budget_mib,
        )?;
        let slot_count = runners.len();
        let kv_cache_bytes = runners[0].kv_bytes();

        let tokenizer_kind = match tokenizer.kind() {
            ModelKind::Bpe => "gpt2",
            ModelKind::SentencePiece => "llama",
        }
        .to_string();
        let info = ModelInfo {
            name: config.name.clone(),
            architecture: config.arch.clone(),
            path: path.display().to_string(),
            n_params: stats.n_params,
            n_vocab: config.n_vocab,
            n_embd: config.n_embd,
            n_layer: config.n_layer,
            n_head: config.n_head,
            n_head_kv: config.n_head_kv,
            key_length: config.key_len,
            value_length: config.value_len,
            n_ff: config.n_ff,
            n_expert: config.n_expert,
            n_expert_used: config.n_expert_used,
            is_moe: config.is_moe(),
            context_length: config.context_length,
            context_capacity: capacity,
            rope_freq_base: config.rope_freq_base,
            rope_dim: config.rope_dim,
            rope_scaling: config.rope_scaling.kind().to_string(),
            rms_eps: config.rms_eps,
            file_type: config.file_type,
            quantization: stats.quantization,
            tensor_bytes: stats.tensor_bytes,
            kv_cache_bytes,
            tokenizer_kind,
            tokenizer_pre: tokenizer.pre_type().to_string(),
            chat_template: chat_template.is_some(),
            backend: backend_label,
            max_slots: slot_count,
            kv_type: options.kv_type.to_string(),
            speculative: mode.as_str().to_string(),
            draft_model: draft.as_ref().map(|d| d.path.clone()),
            draft_max: options.draft_max,
        };
        let slots = runners.into_iter().map(Mutex::new).collect();
        let pool = SlotPool {
            free: (0..slot_count).collect(),
            busy: vec![false; slot_count],
            cache_tokens: vec![Vec::new(); slot_count],
        };
        Ok(Self {
            inner: Arc::new(Inner {
                slots,
                pool: Mutex::new(pool),
                pool_cv: Condvar::new(),
                prompt_cache: options.prompt_cache,
                capacity,
                tokenizer,
                config,
                chat_template,
                info,
                speculative: mode,
                draft_max: options.draft_max,
                draft,
            }),
        })
    }

    /// Effective speculative decoding mode configured for this engine
    /// (`off`, `prompt` or `draft`).
    pub fn speculative_mode(&self) -> SpeculativeMode {
        self.inner.speculative
    }

    /// Maximum draft tokens proposed per speculative round.
    pub fn draft_max(&self) -> usize {
        self.inner.draft_max
    }

    /// Per-slot busy/cache status (used by `/slots`).
    pub fn slot_statuses(&self) -> Vec<SlotStatus> {
        let pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        (0..self.inner.slots.len())
            .map(|i| SlotStatus {
                id: i,
                busy: pool.busy[i],
                cached_tokens: pool.cache_tokens[i].len(),
            })
            .collect()
    }

    /// Number of concurrent sequence slots.
    pub fn max_slots(&self) -> usize {
        self.inner.slots.len()
    }

    /// Forget every cached prompt prefix. Call while no request is running.
    pub fn clear_prompt_cache(&self) {
        let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        for tokens in pool.cache_tokens.iter_mut() {
            tokens.clear();
        }
    }

    pub fn info(&self) -> &ModelInfo {
        &self.inner.info
    }

    pub fn config(&self) -> &ModelConfig {
        &self.inner.config
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.inner.tokenizer
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.inner.chat_template.as_deref()
    }

    /// Tokenize text. Special tokens in `text` are recognized; BOS is optional.
    pub fn tokenize(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.inner
            .tokenizer
            .encode_with_flags(text, true, add_bos, false)
    }

    pub fn detokenize(&self, ids: &[u32], skip_special: bool) -> Result<String, EngineError> {
        for &id in ids {
            if id as usize >= self.inner.config.n_vocab {
                return Err(EngineError::InvalidToken(id));
            }
        }
        Ok(self.inner.tokenizer.decode(ids, skip_special))
    }

    /// Render chat messages using the model's embedded template (or ChatML fallback).
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        opts: &ChatOptions,
    ) -> Result<String, EngineError> {
        render_chat_template(
            self.inner.chat_template.as_deref(),
            &self.inner.tokenizer,
            messages,
            opts,
        )
    }

    /// Non-streaming convenience wrapper around [`Engine::generate`].
    pub fn generate_text(&self, req: &GenerateRequest) -> Result<GenerationOutput, EngineError> {
        self.generate(req, None, |_| {})
    }

    /// Run a full completion: prefill the prompt, then decode until a stop
    /// condition, the token budget, the KV-cache limit or cancellation.
    pub fn generate<F>(
        &self,
        req: &GenerateRequest,
        cancel: Option<&AtomicBool>,
        mut on_event: F,
    ) -> Result<GenerationOutput, EngineError>
    where
        F: FnMut(StreamEvent),
    {
        req.params.validate()?;
        if req.json_constraint.is_some() && !req.params.stop.is_empty() {
            return Err(EngineError::InvalidSampling(
                "stop strings cannot be combined with a JSON constraint".to_string(),
            ));
        }
        let inner: &Inner = &self.inner;
        let tok = &inner.tokenizer;
        let n_vocab = inner.config.n_vocab;
        let capacity = inner.capacity;

        let prompt_ids: Vec<u32> = match &req.prompt_tokens {
            Some(ids) => ids.clone(),
            None => tok.encode_raw(&req.prompt),
        };
        if prompt_ids.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        for &id in &prompt_ids {
            if id as usize >= n_vocab {
                return Err(EngineError::InvalidToken(id));
            }
        }
        if prompt_ids.len() > capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: prompt_ids.len(),
                capacity,
            });
        }

        let limit = if req.params.max_tokens == 0 {
            usize::MAX
        } else {
            req.params.max_tokens
        }
        .min(capacity - prompt_ids.len());
        // Speculation only runs for deterministic greedy requests; everything
        // else (including every JSON-constrained request, whose logits must go
        // through the token masker before each sample) takes the original
        // decode loop untouched.
        let spec_mode = if inner.speculative != SpeculativeMode::Off
            && req.json_constraint.is_none()
            && is_deterministic_greedy(&req.params)
        {
            inner.speculative
        } else {
            SpeculativeMode::Off
        };

        let mut slot = acquire_slot(inner, &prompt_ids);
        let runner_pos = slot.runner.position();
        let mut reused = 0usize;
        if inner.prompt_cache && !slot.cached.is_empty() && slot.cached.len() == runner_pos {
            let lcp = common_prefix_len(&slot.cached, &prompt_ids);
            reused = lcp.min(prompt_ids.len().saturating_sub(1));
        }
        if reused > 0 {
            slot.runner.rewind(reused);
            slot.kv_tokens.clear();
            slot.kv_tokens.extend_from_slice(&prompt_ids[..reused]);
        } else {
            slot.runner.reset();
            slot.kv_tokens.clear();
        }

        let seed = req.params.seed.unwrap_or_else(random_seed);
        let mut rng = Rng::new(seed);
        let is_cancelled = || {
            cancel
                .map(|c| c.load(AtomicOrdering::Relaxed))
                .unwrap_or(false)
        };

        // --- Prefill (reusing `reused` tokens already in the slot KV cache) ---
        let prefill_start = Instant::now();
        let mut logits: Vec<f32> = Vec::with_capacity(n_vocab);
        let mut cancelled = false;
        let mut draft_guard: Option<MutexGuard<'_, DraftRunner>> = None;
        if is_cancelled() {
            cancelled = true;
        } else {
            let tail = &prompt_ids[reused..];
            let last = slot.runner.prefill_tokens(tail, reused, true)?;
            slot.kv_tokens.extend_from_slice(tail);
            if is_cancelled() {
                cancelled = true;
            } else if let Some(l) = last {
                logits.extend_from_slice(&l);
            } else {
                return Err(EngineError::Inference(
                    "prefill did not produce logits".to_string(),
                ));
            }
            if !cancelled && limit > 1 && spec_mode == SpeculativeMode::Draft {
                let draft = inner.draft.as_ref().ok_or_else(|| {
                    EngineError::DraftModel("draft model is not loaded".to_string())
                })?;
                let mut guard = draft.runner.lock().unwrap_or_else(|e| e.into_inner());
                guard.begin_request(&prompt_ids, inner.prompt_cache)?;
                draft_guard = Some(guard);
            }
        }
        let prompt_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        let prompt_tokens = prompt_ids.len();

        // --- Decode state ---
        let stop_ids: Vec<u32> = {
            let mut v = req.params.stop_token_ids.clone();
            if !req.params.ignore_eos {
                v.extend_from_slice(tok.eos_token_ids());
                if let Some(e) = tok.eos_token_id() {
                    v.push(e);
                }
            }
            v.sort_unstable();
            v.dedup();
            v
        };
        let stops: Vec<String> = req
            .params
            .stop
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let constraint = req.json_constraint.as_ref();
        let mut counts: Vec<u32> = vec![0u32; n_vocab];
        for &id in &prompt_ids {
            counts[id as usize] = counts[id as usize].saturating_add(1);
        }
        let mut sink = TokenSink::new(
            tok,
            req.parse_reasoning && constraint.is_none(),
            constraint,
            &stop_ids,
            n_vocab,
        );
        let mut finish_reason = FinishReason::Length;
        let mut speculative_rounds = 0usize;
        let mut draft_tokens_offered = 0usize;
        let mut draft_tokens_accepted = 0usize;

        let decode_start = Instant::now();
        if cancelled {
            finish_reason = FinishReason::Cancelled;
        } else if limit == 0 {
            finish_reason = FinishReason::Length;
        } else if spec_mode == SpeculativeMode::Off || limit < 2 {
            // Non-speculative decode: also the path for every JSON-constrained
            // request (speculation is disabled when a constraint is present).
            let mut pos = prompt_ids.len();
            for step in 0..limit {
                if is_cancelled() {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                sink.mask_logits(&mut logits)?;
                let next = sample_token(&mut logits, &counts, &req.params, &mut rng)?;
                match sink.consume(next, &mut counts, &stop_ids, &stops, &mut on_event)? {
                    TokenAction::StopToken | TokenAction::StoppedByString => {
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                    TokenAction::Continue => {}
                }
                if sink.grammar_complete {
                    finish_reason = FinishReason::Stop;
                    break;
                }
                if step + 1 == limit {
                    finish_reason = FinishReason::Length;
                    break;
                }
                if is_cancelled() {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                {
                    let l = slot.runner.forward_token(next, pos)?;
                    logits.clear();
                    logits.extend_from_slice(l);
                }
                slot.kv_tokens.push(next);
                pos += 1;
            }
        } else {
            // Speculative greedy decode. Invariant at the top of each round:
            // `pos == slot.kv_tokens.len() == runner.position()`, the KV cache
            // holds prompt + every emitted token, and `logits` is the target
            // distribution for position `pos`.
            let mode = spec_mode;
            let mut pos = prompt_ids.len();
            let mut gate = DraftGate::new();
            let mut draft = draft_guard.as_mut();
            // EMA of single-token target forward time, used by the gate to
            // decide whether a verification round saved time.
            let mut single_forward_ms: Option<f64> = None;
            'decode: loop {
                if sink.completion_tokens >= limit {
                    finish_reason = FinishReason::Length;
                    break 'decode;
                }
                if is_cancelled() {
                    finish_reason = FinishReason::Cancelled;
                    break 'decode;
                }
                let remaining = limit - sink.completion_tokens;
                let mut drafts: Vec<u32> = Vec::new();
                let mut drafter_start: Option<Instant> = None;
                if remaining >= 2 && gate.allows_draft() {
                    let k_cap = inner.draft_max.min(remaining - 1);
                    match mode {
                        SpeculativeMode::Prompt => {
                            let t = Instant::now();
                            let d = prompt_lookup(&slot.kv_tokens, k_cap);
                            if !d.is_empty() {
                                drafter_start = Some(t);
                            }
                            drafts = d;
                        }
                        SpeculativeMode::Draft => {
                            let d = draft.as_deref_mut().ok_or_else(|| {
                                EngineError::DraftModel("draft runner missing".to_string())
                            })?;
                            let t = Instant::now();
                            d.sync_to(&slot.kv_tokens, pos)?;
                            drafts = d.propose(pos, k_cap)?;
                            drafter_start = Some(t);
                        }
                        _ => {}
                    }
                }
                if drafts.is_empty() {
                    // No drafts this step: ordinary greedy token.
                    let next = sample_token(&mut logits, &counts, &req.params, &mut rng)?;
                    match sink.consume(next, &mut counts, &stop_ids, &stops, &mut on_event)? {
                        TokenAction::StopToken | TokenAction::StoppedByString => {
                            finish_reason = FinishReason::Stop;
                            break 'decode;
                        }
                        TokenAction::Continue => {}
                    }
                    if sink.completion_tokens >= limit {
                        finish_reason = FinishReason::Length;
                        break 'decode;
                    }
                    if is_cancelled() {
                        finish_reason = FinishReason::Cancelled;
                        break 'decode;
                    }
                    let fwd_start = Instant::now();
                    {
                        let l = slot.runner.forward_token(next, pos)?;
                        logits.clear();
                        logits.extend_from_slice(l);
                    }
                    let forward_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;
                    if let Some(ema) = single_forward_ms.as_mut() {
                        *ema = *ema * 0.7 + forward_ms * 0.3;
                    }
                    slot.kv_tokens.push(next);
                    pos += 1;
                    gate.note_single_token();
                    continue 'decode;
                }

                // --- Verify drafts in one batched target pass ---
                let proposed = drafts.len();
                let round_start = drafter_start.unwrap_or_else(Instant::now);
                let rows = slot.runner.verify_tokens(&drafts, pos)?;
                let outcome =
                    verify_greedy(&mut logits, &counts, &drafts, &rows, &req.params, n_vocab)?;
                let round_compute_ms = round_start.elapsed().as_secs_f64() * 1000.0;
                let accepted = outcome.accepted;
                let pending = outcome.tokens;
                debug_assert_eq!(pending.len(), accepted + 1);
                debug_assert_eq!(&pending[..accepted], &drafts[..accepted]);
                speculative_rounds += 1;
                draft_tokens_offered += proposed;
                draft_tokens_accepted += accepted;

                // Keep the accepted draft rows in the KV cache; rejected rows
                // are discarded by rewinding to `pos + accepted`.
                slot.runner.rewind(pos + accepted);
                slot.kv_tokens.truncate(pos);
                slot.kv_tokens.extend_from_slice(&drafts[..accepted]);
                if let Some(d) = draft.as_deref_mut() {
                    d.accept_and_rewind(&drafts[..accepted], pos + accepted);
                }

                // Emit the verified tokens in order through the regular
                // per-token stop/stream/count pipeline. Accepted drafts are
                // already in the KV cache; only the final correction/bonus
                // token still needs a forward pass.
                let mut terminated_at: Option<usize> = None;
                for (j, &tok_id) in pending.iter().enumerate() {
                    if is_cancelled() {
                        finish_reason = FinishReason::Cancelled;
                        terminated_at = Some(j);
                        break;
                    }
                    match sink.consume(tok_id, &mut counts, &stop_ids, &stops, &mut on_event)? {
                        TokenAction::StopToken | TokenAction::StoppedByString => {
                            finish_reason = FinishReason::Stop;
                            terminated_at = Some(j);
                            break;
                        }
                        TokenAction::Continue => {}
                    }
                    if sink.completion_tokens >= limit {
                        finish_reason = FinishReason::Length;
                        terminated_at = Some(j);
                        break;
                    }
                    if is_cancelled() {
                        finish_reason = FinishReason::Cancelled;
                        terminated_at = Some(j);
                        break;
                    }
                }
                if let Some(j) = terminated_at {
                    // Like the non-speculative loop, only the tokens before
                    // the terminating step were forwarded into the KV cache.
                    let keep = pos + j;
                    slot.runner.rewind(keep);
                    slot.kv_tokens.truncate(keep);
                    if let Some(d) = draft.as_deref_mut() {
                        d.truncate_to(keep);
                    }
                    break 'decode;
                }
                let last_tok = pending[accepted];
                let fwd_start = Instant::now();
                {
                    let l = slot.runner.forward_token(last_tok, pos + accepted)?;
                    logits.clear();
                    logits.extend_from_slice(l);
                }
                let forward_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;
                slot.kv_tokens.push(last_tok);
                pos += accepted + 1;
                let single_est = match single_forward_ms {
                    Some(ema) => {
                        let next = ema * 0.7 + forward_ms * 0.3;
                        single_forward_ms = Some(next);
                        next
                    }
                    None => {
                        single_forward_ms = Some(forward_ms);
                        forward_ms
                    }
                };
                let productive =
                    round_is_profitable(accepted, proposed, round_compute_ms, single_est);
                gate.record_round(productive, is_strong_acceptance(accepted, proposed));
            }
        }
        if let Some(d) = draft_guard.as_mut() {
            // Drop any trailing rejected draft rows so the draft KV cache
            // holds only the committed prefix.
            let keep = d.committed.len();
            d.truncate_to(keep);
        }

        if !sink.stopped_by_string {
            let tail = sink.decoder.finish();
            if !tail.is_empty() {
                sink.all_text.push_str(&tail);
            }
        }
        // Flush text held back as a possible stop-string prefix.
        if !sink.stopped_by_string && sink.emitted_text < sink.all_text.len() {
            let piece = sink.all_text[sink.emitted_text..].to_string();
            emit_segments(
                &mut sink.parser,
                &piece,
                &mut sink.content,
                &mut sink.reasoning,
                &mut on_event,
            );
        }
        for (channel, piece) in sink.parser.finish() {
            match channel {
                ThinkChannel::Reasoning => {
                    sink.reasoning.push_str(&piece);
                    on_event(StreamEvent::Delta {
                        text: piece,
                        reasoning: true,
                    });
                }
                ThinkChannel::Content => {
                    sink.content.push_str(&piece);
                    on_event(StreamEvent::Delta {
                        text: piece,
                        reasoning: false,
                    });
                }
            }
        }
        let TokenSink {
            content,
            reasoning,
            completion_tokens,
            generated_tokens,
            matched_stop,
            ..
        } = sink;
        drop(slot);

        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let tokens_per_second = if decode_ms > 0.0 {
            completion_tokens as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let stats = GenerationStats {
            prompt_tokens,
            completion_tokens,
            prompt_ms,
            decode_ms,
            tokens_per_second,
            finish_reason,
            seed,
            stop_sequence: matched_stop,
            cached_prompt_tokens: reused,
            speculative_rounds,
            draft_tokens_offered,
            draft_tokens_accepted,
        };
        on_event(StreamEvent::Done(stats.clone()));
        Ok(GenerationOutput {
            content,
            reasoning,
            finish_reason,
            stats,
            tokens: generated_tokens,
        })
    }
}

enum TokenAction {
    /// The token is a stop token id: generation stops without emitting it.
    StopToken,
    /// The token was emitted and completed a stop string.
    StoppedByString,
    /// The token was emitted and generation continues.
    Continue,
}

/// Per-token stop/count/streaming pipeline shared by the speculative and
/// non-speculative decode loops so streamed output, stop strings, stop tokens
/// and completion counts are identical for the same greedy token sequence.
struct TokenSink<'a> {
    tok: &'a Tokenizer,
    decoder: StreamDecoder<'a>,
    parser: ThinkParser,
    content: String,
    reasoning: String,
    all_text: String,
    emitted_text: usize,
    completion_tokens: usize,
    generated_tokens: Vec<u32>,
    stopped_by_string: bool,
    matched_stop: Option<String>,
    /// Optional JSON grammar state for constrained decoding (speculation is
    /// disabled whenever a constraint is present, so this only runs in the
    /// non-speculative loop).
    grammar_constraint: Option<&'a JsonConstraint>,
    grammar_masker: Option<JsonTokenMasker<'a>>,
    grammar_state: Option<JsonState>,
    first_piece: bool,
    grammar_complete: bool,
}

impl<'a> TokenSink<'a> {
    fn new(
        tok: &'a Tokenizer,
        parse_reasoning: bool,
        constraint: Option<&'a JsonConstraint>,
        stop_ids: &[u32],
        n_vocab: usize,
    ) -> Self {
        let grammar_masker = constraint.map(|c| JsonTokenMasker::new(c, tok, stop_ids, n_vocab));
        let grammar_state = constraint.map(|c| c.initial_state());
        Self {
            tok,
            decoder: tok.stream_decoder(),
            parser: ThinkParser::new(parse_reasoning),
            content: String::new(),
            reasoning: String::new(),
            all_text: String::new(),
            emitted_text: 0,
            completion_tokens: 0,
            generated_tokens: Vec::new(),
            stopped_by_string: false,
            matched_stop: None,
            grammar_constraint: constraint,
            grammar_masker,
            grammar_state,
            first_piece: true,
            grammar_complete: false,
        }
    }

    /// Apply the JSON grammar mask to `logits` before sampling (no-op for
    /// unconstrained requests).
    fn mask_logits(&mut self, logits: &mut [f32]) -> Result<(), EngineError> {
        if let (Some(masker), Some(state)) =
            (self.grammar_masker.as_mut(), self.grammar_state.as_ref())
        {
            masker
                .mask_logits(state, self.first_piece, logits)
                .map_err(EngineError::Inference)?;
        }
        Ok(())
    }

    fn consume<F: FnMut(StreamEvent)>(
        &mut self,
        next: u32,
        counts: &mut [u32],
        stop_ids: &[u32],
        stops: &[String],
        on_event: &mut F,
    ) -> Result<TokenAction, EngineError> {
        self.grammar_complete = false;
        if stop_ids.binary_search(&next).is_ok() {
            return Ok(TokenAction::StopToken);
        }
        self.completion_tokens += 1;
        self.generated_tokens.push(next);
        counts[next as usize] = counts[next as usize].saturating_add(1);
        if let (Some(masker), Some(state), Some(constraint)) = (
            self.grammar_masker.as_mut(),
            self.grammar_state.as_mut(),
            self.grammar_constraint,
        ) {
            let bytes = self.tok.token_bytes(next, self.first_piece);
            if !masker.advance(state, bytes) {
                return Err(EngineError::Inference(
                    "sampled token violates JSON constraint".to_string(),
                ));
            }
            self.first_piece = false;
            self.grammar_complete = constraint.is_complete(state);
        }

        let delta = self.decoder.push(next);
        let mut stop_hit = false;
        if !delta.is_empty() {
            self.all_text.push_str(&delta);
            if let Some((stop_pos, _)) = find_first_stop(&self.all_text, stops) {
                self.matched_stop = stops
                    .iter()
                    .find(|s| self.all_text[stop_pos..].starts_with(s.as_str()))
                    .cloned();
                let target = stop_pos.max(self.emitted_text);
                if target > self.emitted_text {
                    let piece = self.all_text[self.emitted_text..target].to_string();
                    self.emitted_text = target;
                    emit_segments(
                        &mut self.parser,
                        &piece,
                        &mut self.content,
                        &mut self.reasoning,
                        on_event,
                    );
                }
                stop_hit = true;
            } else {
                let hold = stop_prefix_withhold(&self.all_text, stops);
                let safe_end = self.all_text.len() - hold;
                if safe_end > self.emitted_text {
                    let piece = self.all_text[self.emitted_text..safe_end].to_string();
                    self.emitted_text = safe_end;
                    emit_segments(
                        &mut self.parser,
                        &piece,
                        &mut self.content,
                        &mut self.reasoning,
                        on_event,
                    );
                }
            }
        }
        if stop_hit {
            self.stopped_by_string = true;
            Ok(TokenAction::StoppedByString)
        } else {
            Ok(TokenAction::Continue)
        }
    }
}

fn emit_segments<F: FnMut(StreamEvent)>(
    parser: &mut ThinkParser,
    text: &str,
    content: &mut String,
    reasoning: &mut String,
    on_event: &mut F,
) {
    for (channel, piece) in parser.feed(text) {
        match channel {
            ThinkChannel::Reasoning => {
                reasoning.push_str(&piece);
                on_event(StreamEvent::Delta {
                    text: piece,
                    reasoning: true,
                });
            }
            ThinkChannel::Content => {
                content.push_str(&piece);
                on_event(StreamEvent::Delta {
                    text: piece,
                    reasoning: false,
                });
            }
        }
    }
}

fn find_first_stop(text: &str, stops: &[String]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            if best.map(|(bp, _)| pos < bp).unwrap_or(true) {
                best = Some((pos, s.len()));
            }
        }
    }
    best
}

/// Length of the longest suffix of `text` that is a proper prefix of any stop string.
fn stop_prefix_withhold(text: &str, stops: &[String]) -> usize {
    if stops.is_empty() || text.is_empty() {
        return 0;
    }
    let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut best = 0usize;
    for (idx, _) in text.char_indices().rev() {
        let tail_len = text.len() - idx;
        if tail_len > max_len {
            break;
        }
        let tail = &text[idx..];
        if stops
            .iter()
            .any(|s| s.len() > tail_len && s.starts_with(tail))
        {
            best = best.max(tail_len);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_prefix_holding() {
        let stops = vec!["<|end|>".to_string(), "STOP".to_string()];
        assert_eq!(stop_prefix_withhold("hello <|en", &stops), 4);
        assert_eq!(stop_prefix_withhold("hello ST", &stops), 2);
        assert_eq!(stop_prefix_withhold("hello", &stops), 0);
        assert_eq!(stop_prefix_withhold("abc<|end|>", &stops), 0);
    }

    #[test]
    fn finds_earliest_stop() {
        let stops = vec!["bc".to_string(), "ab".to_string()];
        assert_eq!(find_first_stop("xxabcxx", &stops), Some((2, 2)));
        assert_eq!(find_first_stop("xx", &stops), None);
    }

    #[test]
    fn finish_reason_display() {
        assert_eq!(FinishReason::Stop.to_string(), "stop");
        assert_eq!(FinishReason::Length.as_str(), "length");
    }

    #[test]
    fn common_prefix_len_works() {
        assert_eq!(common_prefix_len(&[], &[1, 2]), 0);
        assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 3]), 3);
        assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2]), 2);
        assert_eq!(common_prefix_len(&[5], &[6]), 0);
    }

    #[test]
    fn prefill_sequential_requests_logits_only_for_last() {
        let tokens = [5u32, 6, 7];
        let mut calls = Vec::new();
        let out = prefill_sequential(&tokens, 10, true, |tok, pos, want| {
            calls.push((tok, pos, want));
            Ok(if want { Some(vec![tok as f32]) } else { None })
        })
        .unwrap();
        assert_eq!(calls, vec![(5, 10, false), (6, 11, false), (7, 12, true)]);
        assert_eq!(out, Some(vec![7.0]));

        let mut calls = Vec::new();
        let out = prefill_sequential(&tokens, 0, false, |tok, pos, want| {
            calls.push((tok, pos, want));
            Ok(if want { Some(vec![tok as f32]) } else { None })
        })
        .unwrap();
        assert_eq!(calls, vec![(5, 0, false), (6, 1, false), (7, 2, false)]);
        assert_eq!(out, None);
    }
}
