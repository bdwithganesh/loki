//! High-level engine API: loading, chat rendering, generation and streaming.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use loki_gguf::GgufFile;
use loki_tokenizer::{ModelKind, Tokenizer};
use serde::{Deserialize, Serialize};

use crate::chat::{render_chat_template, ChatMessage, ChatOptions, ThinkChannel, ThinkParser};
use crate::config::{Device, ModelConfig};
use crate::forward::Runner;
use crate::sampler::{sample_token, Rng, SamplingParams};
use crate::EngineError;

/// Default KV-cache capacity when `context_size` is not given explicitly.
pub const DEFAULT_CONTEXT_CAP: usize = 8192;

#[derive(Debug, Clone, Default)]
pub struct EngineOptions {
    /// KV cache capacity in tokens. Defaults to `min(model.context_length, 8192)`.
    pub context_size: Option<usize>,
    /// Compute backend: Auto (GPU when available), Cpu, or Gpu.
    pub device: Device,
}

/// CPU or GPU execution backend behind the engine mutex.
enum RunnerBackend {
    Cpu(Runner),
    #[cfg(feature = "gpu")]
    Gpu(crate::gpu::GpuRunner),
}

impl RunnerBackend {
    fn reset(&mut self) {
        match self {
            RunnerBackend::Cpu(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.reset(),
        }
    }

    fn capacity(&self) -> usize {
        match self {
            RunnerBackend::Cpu(r) => r.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.capacity(),
        }
    }

    fn kv_bytes(&self) -> usize {
        match self {
            RunnerBackend::Cpu(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.kv_bytes(),
        }
    }

    fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        match self {
            RunnerBackend::Cpu(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.forward_token(token, pos),
        }
    }

    fn forward_token_no_logits(&mut self, token: u32, pos: usize) -> Result<(), EngineError> {
        match self {
            RunnerBackend::Cpu(r) => r.forward_token_no_logits(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.forward_token_no_logits(token, pos),
        }
    }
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
}

impl GenerateRequest {
    pub fn new(prompt: impl Into<String>, params: SamplingParams) -> Self {
        Self {
            prompt: prompt.into(),
            prompt_tokens: None,
            params,
            parse_reasoning: true,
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
}

struct Inner {
    runner: Mutex<RunnerBackend>,
    tokenizer: Tokenizer,
    config: ModelConfig,
    chat_template: Option<String>,
    info: ModelInfo,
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

#[cfg(feature = "gpu")]
fn load_gpu_backend(
    gguf: &GgufFile,
    config: &ModelConfig,
    capacity: usize,
    required: bool,
) -> Result<(RunnerBackend, String), EngineError> {
    match crate::gpu::GpuRunner::new(gguf, config.clone(), capacity) {
        Ok(gpu) => {
            let label = format!("gpu: {}", gpu.adapter_label());
            Ok((RunnerBackend::Gpu(gpu), label))
        }
        Err(msg) if required => Err(EngineError::Inference(format!(
            "GPU backend requested but failed to initialize: {msg}"
        ))),
        Err(msg) => Err(EngineError::Inference(msg)),
    }
}

#[cfg(not(feature = "gpu"))]
fn load_gpu_backend(
    _gguf: &GgufFile,
    _config: &ModelConfig,
    _capacity: usize,
    required: bool,
) -> Result<(RunnerBackend, String), EngineError> {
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

impl Engine {
    pub fn load(path: impl AsRef<Path>, options: EngineOptions) -> Result<Self, EngineError> {
        let path = path.as_ref();
        let gguf = GgufFile::open(path)?;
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
        let stats = collect_weight_stats(&gguf);
        let chat_template = extract_template(&gguf);
        let (runner, backend_label) = match options.device {
            Device::Cpu => (
                RunnerBackend::Cpu(Runner::new(gguf, config.clone(), capacity)?),
                "cpu".to_string(),
            ),
            Device::Gpu => load_gpu_backend(&gguf, &config, capacity, true)?,
            Device::Auto => match load_gpu_backend(&gguf, &config, capacity, false) {
                Ok(gpu) => gpu,
                Err(_) => (
                    RunnerBackend::Cpu(Runner::new(gguf, config.clone(), capacity)?),
                    "cpu".to_string(),
                ),
            },
        };
        let kv_cache_bytes = runner.kv_bytes();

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
        };
        Ok(Self {
            inner: Arc::new(Inner {
                runner: Mutex::new(runner),
                tokenizer,
                config,
                chat_template,
                info,
            }),
        })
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
        let mut runner = self
            .inner
            .runner
            .lock()
            .map_err(|_| EngineError::LockPoisoned)?;
        runner.reset();
        let tok = &self.inner.tokenizer;
        let n_vocab = self.inner.config.n_vocab;
        let capacity = runner.capacity();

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

        let seed = req.params.seed.unwrap_or_else(random_seed);
        let mut rng = Rng::new(seed);
        let is_cancelled = || {
            cancel
                .map(|c| c.load(AtomicOrdering::Relaxed))
                .unwrap_or(false)
        };

        // --- Prefill ---
        let prefill_start = Instant::now();
        let mut logits: Vec<f32> = Vec::with_capacity(n_vocab);
        let mut cancelled = false;
        for (i, &id) in prompt_ids.iter().enumerate() {
            if i % 8 == 0 && is_cancelled() {
                cancelled = true;
                break;
            }
            if i + 1 == prompt_ids.len() {
                let l = runner.forward_token(id, i)?;
                logits.extend_from_slice(l);
            } else {
                runner.forward_token_no_logits(id, i)?;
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
        let mut counts: Vec<u32> = vec![0u32; n_vocab];
        for &id in &prompt_ids {
            counts[id as usize] = counts[id as usize].saturating_add(1);
        }

        let mut decoder = tok.stream_decoder();
        let mut parser = ThinkParser::new(req.parse_reasoning);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut all_text = String::new();
        let mut emitted_text = 0usize;
        let mut completion_tokens = 0usize;
        let mut stopped_by_string = false;
        let mut matched_stop: Option<String> = None;
        let mut generated_tokens: Vec<u32> = Vec::new();
        let mut finish_reason = FinishReason::Length;

        let limit = if req.params.max_tokens == 0 {
            usize::MAX
        } else {
            req.params.max_tokens
        }
        .min(capacity - prompt_ids.len());

        let decode_start = Instant::now();
        if cancelled {
            finish_reason = FinishReason::Cancelled;
        } else if limit == 0 {
            finish_reason = FinishReason::Length;
        } else {
            let mut pos = prompt_ids.len();
            for step in 0..limit {
                if is_cancelled() {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                let next = sample_token(&mut logits, &counts, &req.params, &mut rng)?;
                if stop_ids.binary_search(&next).is_ok() {
                    finish_reason = FinishReason::Stop;
                    break;
                }
                completion_tokens += 1;
                generated_tokens.push(next);
                counts[next as usize] = counts[next as usize].saturating_add(1);

                let delta = decoder.push(next);
                let mut stop_hit = false;
                if !delta.is_empty() {
                    all_text.push_str(&delta);
                    if let Some((stop_pos, _)) = find_first_stop(&all_text, &stops) {
                        matched_stop = stops
                            .iter()
                            .find(|s| all_text[stop_pos..].starts_with(s.as_str()))
                            .cloned();
                        let target = stop_pos.max(emitted_text);
                        if target > emitted_text {
                            let piece = all_text[emitted_text..target].to_string();
                            emitted_text = target;
                            emit_segments(
                                &mut parser,
                                &piece,
                                &mut content,
                                &mut reasoning,
                                &mut on_event,
                            );
                        }
                        stop_hit = true;
                    } else {
                        let hold = stop_prefix_withhold(&all_text, &stops);
                        let safe_end = all_text.len() - hold;
                        if safe_end > emitted_text {
                            let piece = all_text[emitted_text..safe_end].to_string();
                            emitted_text = safe_end;
                            emit_segments(
                                &mut parser,
                                &piece,
                                &mut content,
                                &mut reasoning,
                                &mut on_event,
                            );
                        }
                    }
                }
                if stop_hit {
                    stopped_by_string = true;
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
                let l = runner.forward_token(next, pos)?;
                pos += 1;
                logits.clear();
                logits.extend_from_slice(l);
            }
        }

        if !stopped_by_string {
            let tail = decoder.finish();
            if !tail.is_empty() {
                all_text.push_str(&tail);
            }
        }
        // Flush text held back as a possible stop-string prefix.
        if !stopped_by_string && emitted_text < all_text.len() {
            let piece = all_text[emitted_text..].to_string();
            emit_segments(
                &mut parser,
                &piece,
                &mut content,
                &mut reasoning,
                &mut on_event,
            );
        }
        for (channel, piece) in parser.finish() {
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
        drop(runner);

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
}
