# Porting status: `ninfer-all` → Loki

Reference upstream: <https://github.com/iamwavecut/ninfer-all> at commit
`7367b5a1adffe853d64d2d995ba090412004baf4`.

Loki is a **pure-Rust** implementation (no C++, no CUDA, no FFI). Upstream is a large CUDA/C++
engine built around its own `.ninfer` artifacts and hardware-specific kernels. Loki targets a
different but real subset: **native GGUF loading + CPU inference + a compatible HTTP serving
surface**. This document records what is actually implemented versus what is not, so the port can be
used and judged honestly.

## Summary

| Area | Status |
|---|---|
| Native file format | Upstream `.ninfer` (v3/v4) is **not** read. Loki reads **GGUF v1–v3** natively with mmap. |
| Execution device | Upstream: custom CUDA/C++ engine with sm75–sm120a kernels and multi-GPU. Loki: **CPU** (Rayon + AVX2/FMA kernels) and a **pure-Rust GPU backend via wgpu/WGSL** (Vulkan/DX12/Metal) for dense `llama`/`mistral`/`qwen2`/`qwen3` models. Device selection: `--device auto|cpu|gpu` / `LOKI_DEVICE` / `LOKI_GPU_ADAPTER`, and `loki devices` lists adapters. MoE models are CPU-only on the GPU path. |
| Multi-tier offload (GPU/CPU/RAM/disk) | **Partially ported.** CPU mode uses mmap so weights are demand-paged between disk and RAM and shared across CPU slots; GPU mode shares one f16/f32/Q8_0 weight copy per process across slots with per-slot packed f16 KV; `--gpu-layers N` keeps the last N layers + output head on the GPU and runs the first layers on the CPU via a hybrid runner (separate CPU/GPU KV in lockstep); `--device auto` falls back to CPU when GPU init fails. **Not ported:** direct GGML-block GPU storage (GPU formats are re-encoded at load time), pinned host caches, expert RAM/disk tiers, paged KV tiers. |
| Inference engine | Working dense + top-k MoE transformer forward pass, f16 KV cache, GQA, RoPE (none/linear/yarn), RMSNorm, SwiGLU, QK-norm, q/k/v/o biases, tied embeddings. |
| Speculative decoding | **Partially ported (Loki-specific).** Greedy-only (`temperature <= 0` or `top_k == 1`) speculation with exact-equivalence verification: (1) model-agnostic **prompt-lookup n-gram** drafter (last 2–4 accepted tokens, most recent earlier match, up to K following tokens, K default 6 / `--draft-max 1..8`); (2) optional **draft GGUF model** on a single CPU runner with its own KV cache and prompt-prefix reuse, strict tokenizer-vocabulary equality check (size, model kind, pre-tokenizer, per-id token string/type, special tokens), draft KV kept in sync with accepted/corrected tokens. Verification is one batched target pass returning logits for every candidate row: CPU (`Runner::verify_batch` with batched output norm/head and AVX2 dequant wideners in the row-reuse path), full GPU (batch kernels + batched vocabulary-head matvec into a batch logits region + one staging readback; f16/f32/q8_0), hybrid (batched CPU prefix + token-by-token GPU suffix). Cost-based adaptive gating (measured round time vs accepted × single-forward time; cooldown 48→96→128 non-speculative tokens, disabled after 4 consecutive unproductive rounds; spike tolerance for ≥75% acceptance). Non-greedy requests use the original decode loop byte-identically. Stats/metrics counters (`speculative_rounds`, `draft_tokens_offered`, `draft_tokens_accepted`). **Not ported:** upstream's MTP / dflash / dflash2 / dspine / lm-head-draft schemes, tree/Medusa/EAGLE verification, GPU-resident draft models, draft-model batching, non-greedy speculation. Default is `off` (opt-in via `--speculative auto|prompt|draft`). |
| Sampling | temperature, top-k, top-p, min-p, repetition/frequency/presence penalties, seeds, stop strings/token ids, `ignore_eos`. |
| Tokenizer | GPT-2 byte-level BPE and SentencePiece (`llama`), streaming UTF-8 decode. |
| Chat templates | minijinja rendering with `raise_exception` and `strftime_now`; ChatML fallback; `enable_thinking` and tool definitions passed to templates. |
| HTTP server | OpenAI Chat/Completions, Anthropic Messages/Count Tokens, llama.cpp completion/tokenizer/props/slots/metrics, SSE, API key, readiness 503, request IDs. |
| CLI | `run`, `serve`, `download`, `models`, `info`, `tokenize`, `chat`, `bench`. |
| Catalog/downloads | Curated small GGUF catalog + resumable Hugging Face downloader (rustls + ring). |

The test suite (`cargo test --workspace`) covers GGUF parsing/bounds, quant kernels, tokenizer
round-trips, chat/thinking/stop parsing, sampling, and the downloader. Real-model checks are
described in [Verification](#verification).

## Architecture support

Implemented (`loki-engine/src/config.rs`):

- `llama`
- `mistral`
- `qwen2`
- `qwen3` (per-head QK RMSNorm, explicit `attention.key_length`/`value_length`)
- `qwen3moe` (top-k routed experts)
- `mixtral` (top-k routed experts)

Rejected at load time with `UnsupportedArchitecture` or `UnsupportedFeature`:

- Gemma / Gemma 2 / Gemma 4, DeepSeek (V2/V3/V4), Mistral 3/5, Flint, Inkling 2, Muse Glimmer,
  Qwen3.5/Qwen4 hybrid and other families in upstream's documentation.
- Fused QKV projections (`attn_qkv.weight`).
- Shared-expert tensors (`ffn_*_shexp.weight`).
- Per-layer varying `attention.head_count_kv` (only uniform GQA is accepted).
- RoPE scaling types other than `none`, `linear`, `yarn`.
- Non-SwiGLU feed-forward variants and non-RMSNorm normalization.

GGUF quantization types supported for matrix/vector tensors (`loki-gguf/src/quant.rs`): every live
GGML type — `F32`, `F16`, `BF16`, `I8`, `I16`, `I32`, `I64`, `F64`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
`Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`,
`IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`,
`Q1_0`, `Q2_0`, `PTQ1_0` (id 143). Lookup tables for the IQ/TQ/FP4 grids live in
`loki-gguf/src/quant_tables.rs` (generated from ggml-common.h); dequantizers were written against
`ggml-quants.c`/`ggml-impl.h`; `quant_convert.rs::encode_f32` also encodes every live type into
structurally valid blocks (simple affine min/max + grid-search encoders for fixtures/tooling, not
llama.cpp's imatrix-quality quantizers). The only rejected GGML ids are the legacy repacked layouts
removed from current ggml/GGUF (`Q4_0_4_4`/`4_8`/`8_8`, `IQ4_NL_4_4`/`4_8`/`8_8`), which are
neither decodable nor encodable. `loki quantize <model> --to <type> [--output PATH] [--force]`
(`loki-gguf/src/quantize.rs::quantize_gguf`) rewrites a GGUF into one live target type, preserves all
metadata, copies 1-D tensors and matrices whose row length is not divisible by the target block size
unchanged (reported in the summary), row-parallelizes re-encoding with Rayon, refuses
input==output and existing output without `--force`, and streams the output GGUF v3. Single-type
targets only (no llama.cpp multi-type recipes like `Q4_K_M` or imatrix calibration); source
`general.file_type`/`general.quantization_version` metadata is left unchanged; peak RAM ≈ output
tensor bytes; IQ/ternary encoders are brute-force and slow on large models.

## Feature parity table

### Inference & formats

| Upstream feature | Loki status |
|---|---|
| `.ninfer` artifact format (v3/v4) and conversion tools | **Not ported.** GGUF v1–v3 is the native format. |
| GGUF loading | Partially matches llama.cpp's GGUF reader: v1–v3 metadata, aligned tensor data, mmap. |
| CUDA kernels, tensor cores, CUDA graphs, multi-GPU, NVLink | **Not ported.** CPU forward pass plus portable wgpu/WGSL compute kernels for dense architectures only (fused gate+up+SwiGLU, fused attention scores+softmax+V, fused residual+RMSNorm, packed f16/f32/Q8_0 GPU weights, packed f16 KV, 32-token batched GPU prompt prefill with 8-token weight-reuse tiles on the full-GPU path, and 32-token batched CPU prefill with row-reuse matmuls / AVX2+FMA f32 dots). No CUDA-specific or GSQ-RCO kernels, no Qwen4/DeepSeek-V4.1 executors. |
| CPU SIMD/threading | Runtime-dispatched AVX2+FMA dot kernels (x86_64) for Q4_0, Q4_K, Q5_0, Q6_K, Q8_0; portable scalar/autovectorized fallback for all other supported types. Decode matvec parallelizes only large projections (heuristic: ≥4 MiB of weight bytes), since waking the pool costs more than a small layer matrix. Batched prefill (32-token chunks, dense models) dequantizes each weight row once into a reusable f32 buffer and dots it against all chunk tokens via a runtime AVX2+FMA f32 kernel (8-way unrolled scalar fallback), with Rayon across rows when `rows*row_bytes ≥ 4 MiB` or `rows*batch*cols*4 ≥ 32 MiB`; batches `< 8` on AVX2-fused quant types use the per-token fused SIMD kernels instead, except speculative verification which opts into row reuse (`prefer_reuse`). The row-reuse path dequantizes weights with AVX2 wideners for Q4_0/Q5_0/Q8_0/Q4_K/Q6_K (bit-identical to the scalar dequantizers; other types fall back to scalar). Hybrid `--gpu-layers N` uses this for its CPU prefix; MoE CPU prefill stays sequential. |
| KV cache quantization (`int8`, etc.) | **Partially ported.** CPU KV is f16; GPU KV is packed f16 pairs (2 bytes/value, matching CPU precision). No int8/fp8/fp4 KV formats. |
| Prefix/context cache, slot save/restore persistence, host cache, disk tier | **Partially ported.** Each sequence slot keeps a KV prefix cache across requests and reuses the longest matching token prefix (reported in usage/metrics/`slots`), and `/v1/cache/clear` clears it. **Not ported:** cross-slot prefix sharing, host-memory KV images, disk KV tier, save/restore persistence, eviction policies, prompt-cache keys/markers. |
| Speculative decoding (`mtp`, `dflash`, `dflash2`, `dspine`, draft tokens, lm-head draft) | **Partially ported, Loki-specific.** Greedy speculative decoding via prompt-lookup n-gram drafting or an optional draft GGUF model, verified in one batched target pass (CPU, full GPU or hybrid) with exact greedy equivalence, adaptive cost-based gating and stats/metrics counters. `--speculative off|auto|prompt|draft` (default `off`), `--draft-model <path|id>`, `--draft-max N`; strict draft-tokenizer compatibility check; single CPU draft KV slot. **Not ported:** upstream's `mtp`/`dflash`/`dflash2`/`dspine`/lm-head-draft mechanisms, tree/Medusa/EAGLE drafts, GPU draft models, speculative decoding for non-greedy sampling. |
| LoRA adapters, control vectors, prompt grafts | **Not ported.** |
| Model suspend/resume (`--model-suspend`) | **Not ported.** `/v1/models/{id}/residency` reports `resident`, `suspend_supported: false`. |
| Continuous batching / parallel slots / admission queue | **Partially ported.** Up to `--max-concurrency` (default 6 for `loki serve`) independent sequence slots with their own KV/scratch buffers run concurrently; GPU slots share one uploaded copy of the weights. Requests waiting when all slots are busy block in a slot queue. **Not ported:** fused multi-sequence batch kernels, shared/page-aligned KV pools, admission/overload responses, queue timeouts. |
| Structured output (JSON schema, grammars, guided decoding, banned scripts/words) | **Not ported.** Requests asking for non-text `response_format`, `grammar`, or `json_schema` are rejected with `400 unsupported_parameter`. |
| `logit_bias`, logprobs / prompt logprobs | **Not supported.** Non-zero `logit_bias` and `logprobs > 0` are rejected where handled; chat `logprobs: true` is rejected. |
| Vision / video / audio / media URLs / embeddings | **Not ported.** Content parts of image/video/audio type are rejected with a clear text-only error. |
| Reranking (`/v1/rerank`, `/rerank`) | **Not ported.** |
| Typed decisions / System One (`/v1/systemone`, `/v1/decisions`) | **Not ported.** |
| Responses API (`/v1/responses*`) | **Not ported.** |
| `/v1/answer_now` | **Not ported.** |
| Multi-model router (`/models` load/unload/sse) | **Not ported.** One model per server process. |
| WebUI serving and `/cors-proxy` | **Not ported.** |
| Prompt cache keys, shared prefix batching, stable prefill | **Not ported.** |

### Sampling & generation

| Upstream feature | Loki status |
|---|---|
| temperature, top_k, top_p, min_p | Implemented (top_k clamped to 64 where OpenAI-compatible; 0 disables in engine). |
| presence/frequency/repetition penalties | Implemented. |
| deterministic seeds | Implemented (SplitMix64). Negative/omitted request seed draws a fresh random seed reported in stats. |
| stop strings and stop token ids | Implemented, including partial-prefix withholding while streaming. |
| `ignore_eos` | Implemented on OpenAI Chat/Completions and llama.cpp `/completion`. |
| Thinking/reasoning stream split (`...`, newline markers) | Implemented (`ThinkParser`). |
| `thinking_budget` early-close guidance, reasoning-loop guard, `post_thinking` sampling, `preserve_thinking` behavior | **Not ported.** Some fields are accepted/passed as template hints only. |
| mirostat, typical_p, tfs_z, dynatemp, xtc, DRY, dynamic temperature, `logit_bias`, `top_n_sigma` | **Not ported.** |
| `n > 1`, `best_of` | Rejected with `400`; one completion per request. |
| Assistant prefill (Chat Completions trailing assistant, Anthropic prefill) | Anthropic final text-only assistant message is treated as prefill; Chat Completions prefill is not special-cased. |
| Tool-call parsing (Qwen `<tool_call>` markup, malformed recovery, code-fence handling, streaming tool deltas) | **Partially ported.** `crates/loki-serve/src/tools.rs` parses `<tool_call>` blocks containing one or more `{"name","arguments"}` JSON objects (compact/pretty JSON, nested braces, escaped quotes, multiple blocks; malformed blocks stay literal text) into OpenAI `message.tool_calls` + `finish_reason:"tool_calls"` (stream `delta.tool_calls`) and Anthropic `tool_use` blocks with `input` objects + `stop_reason:"tool_use"` (stream `content_block_start`/`input_json_delta`/`content_block_stop`). Enabled only when `tools` are present and `tool_choice != "none"`. Streaming emits text live but holds tool blocks and emits arguments in one delta at finish. **Not ported:** bare JSON without tags, Llama-3 `python_tag`/Mistral `[TOOL_CALLS]` formats, code-fence-wrapped JSON, per-token argument delta streaming. |
| Grammar/tool-constraint enforcement on `tool_choice` | **Not ported.** `tool_choice: "none"` disables tool-call parsing; otherwise `tool_choice` is passed to the template as a hint but does not constrain generation. |

### Tokenizer & chat templates

| Upstream feature | Loki status |
|---|---|
| GGUF tokenizer metadata (`tokenizer.ggml.*`) | Implemented for `gpt2` (BPE) and `llama` (SentencePiece). |
| GPT-2 byte-level BPE with merges | Implemented. |
| Pre-tokenizer patterns | Embedded regexes chosen by `tokenizer.ggml.pre`: GPT-2, Llama-3, Qwen2/Qwen3. Other custom pre-tokenizers fall back to GPT-2 pattern. |
| SentencePiece (UGM) tokenization | Implemented for llama-style SPM (merge/score ranking, byte-fallback tokens, added-space prefix). |
| Streaming decode with split UTF-8 | Implemented. |
| Jinja chat templates | Implemented via minijinja (`raise_exception`, `strftime_now`; `tojson` via minijinja `json`). The serve layer retries failed renders when the error is a missing `.strip()`/`.lstrip()`/`.rstrip()` method by rewriting those calls to `trim` (slightly stronger than Python's newline-only strip; needed for Qwen3 tool-history templates). Other unsupported Jinja/Python methods fail with `Template` error. |
| ChatML fallback when no template | Implemented. |
| Tool templates (`tools`, `tool_choice` variables) | `tools` is passed to the template; `tool_choice` is not interpreted by the engine (serve disables call parsing for `"none"`). Generated `<tool_call>` markup is parsed by the serve layer into OpenAI/Anthropic tool-call structures. |

### Server endpoints

Implemented (see `loki-serve/src/lib.rs` for routing):

- `GET /health`, `GET /props`, `GET /metrics`, `GET /slots`, `GET /stats`, `GET /v1/load`
- `POST /v1/cache/clear`
- `GET /v1/models`, `GET /v1/models/{id}`, `GET /v1/models/{id}/residency`
- `POST /v1/chat/completions` (JSON + SSE; `stream_options.include_usage`; reasoning_content)
- `POST /v1/completions` (JSON + SSE; `echo`; stop; `stream_options.include_usage`)
- `POST /completion`, `POST /completions` (llama.cpp shape; string/token/mixed prompt; JSON + SSE)
- `POST /v1/messages` (Anthropic JSON + SSE with thinking/text blocks; stop sequences)
- `POST /v1/messages/count_tokens`
- `POST /tokenize`, `POST /detokenize` (`with_pieces`, `parse_special`, `add_special`)
- `POST /apply-template`
- Doubled `/v1/v1/...` aliases for `/v1/chat/completions`, `/v1/completions`, `/v1/models`,
  `/v1/models/{id}`, `/v1/load`, `/v1/cache/clear`, `/v1/messages`, `/v1/messages/count_tokens`,
  and `/v1/apply-template`.

Middleware behavior:

- Readiness gate before model load: every request gets `503` with `Retry-After: 2`; OpenAI-shape
  `{"error":{"type":"service_unavailable","code":"model_loading",...}}` or Anthropic error envelope
  on paths containing `/v1/messages`. After a load failure the code is `model_load_failed` and the
  server process exits with an error.
- Optional API key via `--api-key`; accepts `Authorization: Bearer <key>` or `x-api-key: <key>`;
  `/health` stays unauthenticated; `OPTIONS` returns `204`.
- `x-request-id` on all responses; `request-id` additionally on Anthropic paths and errors.

Not implemented server features:

- `/v1/responses*`, `/v1/rerank`, `/rerank`, `/v1/systemone`, `/v1/decisions`, `/v1/answer_now`.
- Router `/models` lifecycle and `/models/sse`.
- Anthropic SSE `ping` events (Loki emits standard SSE keep-alive comments every 5 seconds).
- Slot save/restore/erase (`POST /slots/{id}?action=...` returns `404` from the fallback).
- Usage-chunk shape options, `response_fields`, `return_progress`.
- CORS headers (no browser WebUI); `OPTIONS` only returns `204`.
- Request queueing/overload `429/529` (single serialized lane; requests wait on the mutex).

### CLI & tooling

Implemented: `loki run`, `loki serve`, `loki download`, `loki models`, `loki devices`,
`loki info`, `loki tokenize`, `loki chat`, `loki bench` (raw prompt or `--messages`/`--system`
chat mode, `--json`), `loki quantize <model> --to <type> [--output PATH] [--force]`; global
`--device auto|cpu|gpu`, `--gpu-weights f16|f32|q8_0`, `--gpu-layers N`, `--speculative
off|auto|prompt|draft`, `--draft-model <path|id>`, `--draft-max N` (plus `LOKI_DEVICE`,
`LOKI_GPU_ADAPTER`, `LOKI_GPU_WEIGHTS`, `LOKI_GPU_LAYERS`, `LOKI_SPECULATIVE`, `LOKI_DRAFT_MODEL`,
`LOKI_DRAFT_MAX`).

Not ported from upstream CLI/options: `.ninfer` launch files, `--spec`, `--kv-dtype`, `--vision`,
`--reasoning-loop`, `--thinking-budget`, `--structured-output`, `--slot-save-path`, `--disk-kv-path`,
`--host-cache-mib`, `--devices`, `--tensor-split`, `--flash-attn`, `--memory-plan`, `--metrics`
toggles (Loki's GPU flags are `--device`, `--gpu-weights f16|f32|q8_0`, `--gpu-layers N`), WebUI flags,
config file loading, and upstream model conversion/quantization commands (Loki has `loki quantize`
for single-target re-encoding, not upstream's recipes/imatrix tooling).

## Verification

- `cargo test --workspace`: 143 unit tests pass (GGUF 55, CLI 6, tokenizer 5, engine 36, registry 4,
  server 37). Speculative-decoding tests cover prompt-lookup suffix search (longest/most-recent
  match, shorter-ngram fallback, no match, tail never matched against itself, K cap), greedy
  verification with synthetic logits rows (all accepted + bonus, mismatch at first/middle position,
  penalty counts applied only for accepted tokens, bad shapes, original counts untouched),
  measured-cost profitability and the adaptive gate (cooldown doubling, probe, disable-for-request,
  productive-round reset, timing-spike tolerance, immediate backoff on weak rounds), greedy
  `greedy_token` equivalence with `sample_token`, AVX2 dequant bit-parity with scalar
  `dequantize_row` for Q4_0/Q5_0/Q8_0/Q4_K/Q6_K, CLI speculative flag parsing/validation, and server
  speculative counter accumulation. Other tests include AVX2-vs-scalar equivalence for the five SIMD
  dot kernels plus the batch f32 AVX2 kernel, batched matmul vs per-token parity across quant
  types/batch sizes (including the parallel+transpose path), hand-derived
  dequantizer tests for all newly added quant types (Q8_1, Q8_K, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S,
  TQ1_0, TQ2_0, PTQ1_0, MXFP4, NVFP4, Q1_0, Q2_0) plus table sanity and `dot_row` parity checks,
  round-trip encode→dequantize tests with relative-RMSE tolerances for every supported type, exact
  packing tests for K-quants / ternary / FP4 / IQ blocks and even-parity sign masks, Q5_K/Q6_K
  regression tests, GGUF re-quantizer tests (metadata/tensor preservation, overwrite and same-path
  protection, row-parallel order, strict incompatibility, streaming writer parity), CLI quantize
  target parsing, tokenizer round-trips (including streaming special-token preservation),
  chat/thinking/stop parsing, resumable local downloads, server message/block conversion, sampling
  validation, readiness/auth middleware, prompt-cache/prefill helpers, and device parsing.
- **`loki quantize` verified on real models:** converting `smollm2-135m-instruct` Q4_K_M → Q8_0 took
  0.52 s (100.57 → 138.10 MiB; 196 tensors re-encoded, 76 copied unchanged [15 already Q8_0 + 61
  non-matrix], 0 kept incompatible; 272 tensors total) and greedy output matched the original model
  (` Paris.\n\nThe capital of France.\n\n\nThe capital of France`). Converting
  `qwen2.5-0.5b-instruct` → Q4_K took 0.60 s (468.64 → 455.78 MiB): 12 matrices re-encoded, 133
  copied unchanged, 146 kept incompatible because row length 896 is not divisible by 256 (including
  `token_embd.weight`, `output.weight`, q/k/v/o and gate/up; FFN-down rows of 4864 were converted);
  the mixed-type output loaded and produced coherent greedy text. CLI failure cases verified:
  existing output without `--force`, unknown target (lists valid types), input==output with
  `--force` (file unchanged), and `--force` overwrite with hyphen/case alias (`--to Q8-0`).
- **GPU backend verified on NVIDIA GeForce RTX 4080 (Vulkan, release build):** after kernel fusion
  and packed f16 GPU weights — SmolLM2-135M ~198 tok/s decode (f16) / ~179 (f32); Qwen2.5-0.5B
  ~115–155 tok/s; Qwen3-0.6B ~105–116 tok/s (64-token greedy bench, ctx 512, spot/variable runs).
  Greedy 16-token raw outputs on all three models were byte-identical between CPU, full GPU
  (`--gpu-weights f16` and `f32`) and hybrid backends. The full OpenAI/Anthropic/llama.cpp server
  test suite passed with `--device gpu` and with 6 slots. GPU load times were 0.8–1.7 s; weights are
  dequantized once on the GPU to f16 (default, ~2 bytes/parameter) or f32 and shared across slots;
  per-slot GPU KV is packed f16 (2 bytes/value).
- **Partial GPU offload verified (`--gpu-layers`):** `--gpu-layers 8` (f32 and f16 weights) on
  smollm2-135m, qwen2.5-0.5b and qwen3-0.6b produced greedy output identical to CPU and full GPU;
  `--gpu-layers 0` ran CPU, `--gpu-layers 99` ran full GPU; `--device auto --gpu-layers 8` selected
  the hybrid backend. A 6-slot hybrid server (`qwen2.5-0.5b`, `--gpu-layers 8 --gpu-weights f32`)
  reported the hybrid backend in `/props`, answered two completions with HTTP 200 (`" Paris. It is"`),
  and the second call reported `cached_tokens: 4`. Measured qwen2.5-0.5b decode: CPU ~11.5 tok/s,
  hybrid 8 layers ~18–20 tok/s, hybrid 16 layers ~31 tok/s, full GPU f32 ~119–121 tok/s.
- **Packed Q8_0 GPU weights verified (`--gpu-weights q8_0`, RTX 4080, Vulkan, release):** weights are
  re-encoded at load time into per-row Q8_0 blocks (32 int8 quants + f32 scale = 9 bits/value,
  ~1.78x smaller than f16, ~3.56x smaller than f32) with dedicated WGSL matvec/gate+up+SwiGLU/embed
  kernels. Greedy 16-token raw completion matched CPU/f16 exactly on Qwen2.5-0.5B and
  SmolLM2-135M (SmolLM2 also at 48 tokens), including Qwen2.5-0.5B `--gpu-layers 8/16` hybrid and
  `--device auto`. Qwen3-0.6B matched for 12 tokens then picked `country` vs `Republic` in a near-tie
  phrase (other prompts matched exactly), consistent with 8-bit quantization noise. Steady-state
  64-token decode (ctx 512, 4 runs): Qwen2.5-0.5B f16 ~147–153 tok/s, q8_0 ~156–159 tok/s, f32
  ~114–125 tok/s; SmolLM2-135M f16 ~140–148 tok/s, q8_0 ~142–148 tok/s, f32 ~135–138 tok/s. Upload
  quantization is now parallelized across rows with Rayon: Qwen2.5-0.5B q8_0 load dropped from
  ~8.8 s (serial) to ~3.1 s, comparable to ~3.4 s for f16 upload. A 6-slot Q8_0 server
  (`qwen2.5-0.5b`, ctx 512) reported 6 slots in `/props`, answered both completions with HTTP 200,
  and reported `cached_tokens: 4` on the repeat call.
- **Batched GPU prompt prefill verified (full-GPU path, RTX 4080, Vulkan, release):** full-GPU
  prefill processes up to 32 tokens per chunk with 8-token weight-reuse tiles in batched matvec,
  gate+up+SwiGLU, embedding, RMSNorm, RoPE and KV kernels; attention runs per token and only the
  last prompt token runs the vocabulary head. Short-prompt (16-token) and 221-token greedy outputs
  matched the previous token-by-token GPU binary exactly for f16, f32 and q8_0 across all three
  models; Qwen2.5-0.5B's 221-token output also matched CPU (` Which of the following is true about
  Paris`) and hybrid `--gpu-layers 8` (f16/f32/q8_0) still matched. Qwen2.5-0.5B 221-token prefill
  (3 runs, ctx 1024): f16 ~256–267 tok/s (~828–861 ms) → ~429–612 tok/s (~361–516 ms, ~2.2x);
  q8_0 ~241–256 tok/s (~864–916 ms) → ~483–701 tok/s (~315–458 ms, ~2.4x); f32 197 → 551 tok/s
  (~2.8x, single runs). Single-run long-prompt prefill: SmolLM2-135M f16 871→225 ms, q8_0 871→459 ms;
  Qwen3-0.6B f16 1353→359 ms, q8_0 1115→401 ms. A 6-slot q8_0 server with the 221-token prompt
  reported `cached_tokens: 0` then `220` (prompt-1) on repeated non-stream requests with HTTP 200,
  streamed SSE with HTTP 200, and showed cached prefixes in `/slots`; a 118-token prompt reusing 110
  tokens also returned HTTP 200. Hybrid batches its CPU prefix only (GPU suffix token-by-token).
- **Batched CPU + hybrid prefill verified (release, Ryzen 9 7950X / RTX 4080, long prompt 156–164
  tokens, ctx 1024, max-tokens 8, temp 0):** dense CPU prefill output stayed identical to the
  previous token-by-token binary on all three models: SmolLM2-135M 33.1–34.3 → 75.6–77.5 tok/s
  (~2.2–2.3×), Qwen2.5-0.5B 12.1–12.2 → 54.1–53.1 tok/s (~4.4×), Qwen3-0.6B 10.9–10.8 → 32.4–29.5
  tok/s (~2.8×). Short-prompt CPU outputs identical and speed matched baseline (batches < 8 use
  per-token SIMD kernels on fused types). Hybrid `--gpu-layers 8` Qwen2.5-0.5B long prompt: f16
  16.3–17.0 → 64.0–66.9 tok/s (~4×), q8_0 17.1 → 69.1 tok/s (~4× single run), outputs identical and
  decode works. A 2-slot CPU server repeating a 5-token completion gave HTTP 200 twice with
  `cached_tokens` 0 → 4. MoE CPU prefill remains sequential; `BatchScratch` adds a few MB per dense
  slot.
- **Speculative decoding verified (release, RTX 4080 Vulkan + Ryzen 9 7950X):** greedy outputs of
  `--speculative off` vs `prompt`/`auto` are identical on all three models for the 16-token
  `The capital of France is` prompt on CPU, GPU f16 and GPU q8_0, and for a 64-token repeat prompt
  (raw and chat) on all three backends; GPU f32 (Qwen2.5-0.5B short + repeat, 30/30 drafts accepted,
  140.1 → 320.0 tok/s on the 36-token chat repeat) and hybrid `--gpu-layers 8` f16/f32 (identical
  outputs, 12/12 drafts accepted over 2 rounds, 20.95 → 21.16 tok/s before the cost-based gate backed
  off because the GPU suffix verifies token-by-token) also matched; `--speculative draft
  --draft-model smollm2-135m-instruct` (self-draft, 100% draft acceptance, 2–3 rounds; slower: CPU
  short 46.8 → 35.9 tok/s, GPU short 197.6 → 50.7 tok/s because the CPU draft costs as much as the
  target and its prefill is counted in prompt time) is identical on CPU and GPU; `max_tokens` 1–7, stop strings
  cutting inside verified batches, immediate EOS, greedy penalties and non-greedy `temperature 0.8
  --seed 42` (byte-identical, speculation disabled) all match `off`. Draft-model compatibility is
  strict: SmolLM2 works only with itself; Qwen2.5-0.5B + Qwen3-0.6B is rejected (token 151665
  `[PAD151665]` vs `<tool_response>`) and SmolLM2 + Qwen is rejected on vocabulary size. On the
  repeat-heavy chat request (Qwen2.5-0.5B, 64 tokens, default K=6, 5-run median) `prompt` raised
  decode from 182.0 → 396.2 tok/s on GPU f16 (2.18×), 13.55 → 26.57 tok/s on CPU f16 (1.96×) and
  195.0 → 405.5 tok/s on GPU q8_0 (2.08×), with 9 rounds and 53/53 drafts accepted (5.89 per round);
  K=8 reached 2.56× / 2.24× / 2.33×. On the generic 64-token prompt `The city of Paris is known for`
  `prompt` was −3.2% (Qwen2.5 GPU f16) / −3.0% (Qwen2.5 CPU) / −9.1% (Qwen3 GPU f16, one
  unproductive 6-draft probe) / +1.1% (Qwen3 CPU) / +18.7% (SmolLM2 GPU, repetitive output, 5/8 drafts
  accepted) / −3.1% (SmolLM2 CPU), so speculation stays opt-in (default `off`). Server smoke
  (`qwen2.5-0.5b`, GPU, `--speculative prompt --max-concurrency 2`): `/props` exposed speculative
  mode/draft_max; `/v1/completions` and repeat `/v1/chat/completions` text, usage and finish_reason
  matched an `off` server; repeated chat reported `cached_tokens: 79`; SSE stream text and chunk
  boundaries were identical (36 chunks); `/stats`, `/metrics` (`loki:speculative_rounds_total`,
  `loki:draft_tokens_offered_total`, `loki:draft_tokens_accepted_total`) and `/v1/load` counters
  accumulated (5 rounds, 30/30 drafts on the last generation).
- CPU/GPU quantization note: `e8m0_half` returns `2^(e-128)` (so `e=127 → 0.5`, `e=128 → 1.0`),
  matching ggml's `ggml_e8m0_to_fp32_half`; NVFP4 scales use `ggml_ue4m3_to_fp32` (×0.5).
- **Tool-call parsing verified (Qwen3-0.6B, GPU, release, 2 slots, ctx 1024):** OpenAI
  `/v1/chat/completions` with a `get_weather` tool returned HTTP 200 `finish_reason:"tool_calls"`,
  `content:null`, and `tool_calls:[{"id":"call_...","type":"function","function":{"name":
  "get_weather","arguments":"{\"city\":\"Paris\"}"}}]` (`completion_tokens:19`); streaming returned
  role chunk → `delta.tool_calls` chunk → finish_reason `tool_calls` → usage chunk with
  `cached_tokens:163` → `[DONE]`, with no `<tool_call>` markup leaked. Anthropic `/v1/messages`
  returned a `tool_use` block (`input:{"city":"Paris"}`, `stop_reason:"tool_use"`), and streaming
  produced `message_start` → `content_block_start(tool_use)` → `input_json_delta` →
  `content_block_stop` → `message_delta(stop_reason:"tool_use")` → `message_stop`. Two-turn
  histories (assistant tool call + tool result) returned HTTP 200 final answers on both APIs; plain
  no-tool chat and `/v1/completions` were unchanged. Serve tests: 36 pass (23 new parser/API/SSE
  tests). A serve-side template fallback rewrites `.strip()/.lstrip()/.rstrip()` to `trim` when
  minijinja reports the missing method (needed for Qwen3 tool-history templates).
- **Prompt cache & 6-agent concurrency verified (Qwen2.5-0.5B, GPU, 6 slots, ctx 1024):** repeated
  completion reused 4 cached prompt tokens; multi-turn chat reused 40; Anthropic reported
  `cache_read_input_tokens: 35`; `/v1/cache/clear` cleared slot caches; six concurrent agents all
  succeeded (round 2 reused 186 cached prompt tokens, ~110 completion tok/s on a tiny workload).
  CPU 6-slot concurrency and prefix reuse also verified; Qwen3-0.6B ran with 6 slots at 8192 context.
- If a model uses an unsupported architecture/feature/quant type, loading fails with a specific
  error naming the missing tensor or architecture rather than producing garbage output.
- `cargo check --workspace` is warning-free.
- Real-model smoke tests:
  - **SmolLM2-135M-Instruct Q4_K_M** (`llama`, tied output, Q5_0/Q6_K/Q8_0/Q4_K): raw completion
    `The capital of France is` → ` Paris. ...`; ~38 tok/s decode, ~49 tok/s for a 40-token prefill on
    Ryzen 9 7950X (release build, Windows 11). Its chat responses were weak/repetitive, which is a
    limitation of the tiny instruct model (raw completions are coherent); documented in README.
  - **Qwen2.5-0.5B-Instruct Q4_K_M** (`qwen2`, Q/K/V biases, untied output): raw and chat prompt
    answer `The capital of France is Paris.` (~15 tok/s decode/prefill). Verified all HTTP endpoints
    including streaming OpenAI Chat, Anthropic Messages (block lifecycle), llama.cpp `/completion`,
    tokenizer round-trips, auth, metrics, slots/load/stats, and error shapes.
  - **Qwen3-0.6B Q4_K_M** (unsloth, `qwen3`, QK-norm, explicit key/value length 128): raw
    completion `The capital of France is` → ` Paris. ...`; chat with thinking disabled answers
    `The capital of France is **Paris**.`; thinking mode emits `...` reasoning separately
    (CLI stderr, OpenAI `reasoning_content`, Anthropic `thinking` content block) followed by the
    answer content; ~12–15 tok/s decode.
- The Q6_K dequantizer originally cast signed `i8` scales as `u8`, which made SmolLM2 (and any model
  with Q6_K `ffn_down` weights) incoherent; fixed and covered by `q6_k_negative_scales_are_signed`.
- The Q5_K dequantizer sliced its 32-byte `qh` high-bit mask per 64-value pair (out of bounds for
  sub-blocks ≥ 2); fixed to read `qh[l] & (1 << j)` for all eight sub-blocks like ggml, covered by
  `q5_k_high_bits_use_all_groups` and the Q5_K encoder round-trip tests. Previously Q5_K inference
  would panic; no earlier test model used Q5_K.
- The initial streaming decoder silently dropped all special tokens, including Qwen3's ``
  and ``, so the reasoning parser never saw them. The decoder now emits special-token text and the
  engine strips the markers; covered by `streaming_decoder_emits_special_token_text` and verified
  with Qwen3 thinking output.
- If a model uses an unsupported architecture/feature/quant type, loading fails with a specific
  error naming the missing tensor or architecture rather than producing garbage output.

## Notes on upstream compatibility

- Upstream uses CUDA-specific numerics (fp16/bf16/int8 attention, custom quantization) and a
  different KV layout. Loki computes attention in f32 with an f16 KV cache and scalar CPU kernels, so
  token-for-token equality with upstream is not expected; greedy outputs should be coherent and
  close for standard F16/Q4_K_M GGUFs.
- Upstream's OpenAI/Anthropic compatibility layer is much broader (tools, media, structured output,
  prompt caching). Loki implements the text-only subset described above and returns explicit errors
  for unsupported request features rather than silently ignoring them where practical.
- `loki-registry` relies on crates.io `reqwest` + `rustls` (ring provider). On Windows, HTTPS works
  after `rustls::crypto::ring::default_provider()` is installed once (done automatically by
  `loki_registry::install_crypto_provider`).
