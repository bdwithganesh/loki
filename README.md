# Loki

**A pure-Rust GGUF LLM inference engine, OpenAI/Anthropic/llama.cpp-compatible server, and CLI.**

Loki is an original, pure-Rust port of the concepts and serving surface of
[`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all) (pinned reference commit
`7367b5a1adffe853d64d2d995ba090412004baf4`). Upstream is a CUDA/C++ engine that consumes its own
`.ninfer` format; Loki instead reads **GGUF** files natively on the CPU and has **no C++, CUDA, or
FFI dependencies**. It is a real, working inference engine and server, but it is not a line-by-line
port of all ~800K LOC of upstream: see [docs/PORTING.md](docs/PORTING.md) for the exact parity map.

## Features

- **Native GGUF v1–v3** parser (mmap-backed) with validation and full live GGML quantization
  coverage: `F32`, `F16`, `BF16`, `I8`, `I16`, `I32`, `I64`, `F64`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
  `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`,
  `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`,
  `Q1_0`, `Q2_0`, and `PTQ1_0`. Only the legacy repacked ids (`Q4_0_4_4`/`4_8`/`8_8`,
  `IQ4_NL_4_4`/`4_8`/`8_8`, removed from current ggml/GGUF files) are rejected.
- **CPU inference** with f16 KV cache and GQA, RoPE (none/linear/yarn), RMSNorm, SwiGLU, QK-norm
  (Qwen3), optional Q/K/V/O biases (Qwen2), tied embeddings, and top-k MoE routing (Qwen3-MoE /
  Mixtral). Runtime-dispatched **AVX2+FMA** dot kernels (x86_64) for Q4_0/Q4_K/Q5_0/Q6_K/Q8_0 with
  portable scalar fallbacks; Rayon is used only for large projections such as the vocabulary head.
- **GPU inference (pure Rust, wgpu + WGSL)** for dense `llama`/`mistral`/`qwen2`/`qwen3` models:
  full transformer forward pass on the GPU (embedding, RMSNorm, projections, RoPE, KV cache,
  attention, SwiGLU, residuals, output head), with only logits copied back for sampling. Kernels are
  fused to cut dispatches and memory traffic: gate+up+SwiGLU, scores+softmax+weighted-V attention,
  and residual-add+RMSNorm. **Batched GPU prompt prefill (full-GPU path)** processes up to 32 prompt
  tokens per chunk with 8-token weight-reuse tiles in the batched matvec, gate+up+SwiGLU, embedding,
  RMSNorm, RoPE and KV kernels; attention still runs per token and only the last prompt token runs
  the vocabulary head. Dense CPU prefill is also batched in 32-token chunks (row-reuse matmuls with
  AVX2+FMA f32 dots, see below); hybrid batches its CPU prefix layers and runs the GPU suffix
  token-by-token; MoE CPU prefill stays sequential. Runtime
  backend selection via `--device auto|cpu|gpu` (default `auto`
  tries GPU and falls back to CPU), `--device` / `LOKI_DEVICE`, `LOKI_GPU_ADAPTER=<name>` adapter
  selection, and `loki devices` to list Vulkan/DX12/Metal adapters exposed by wgpu. GPU weights are
  stored as packed **f16 by default** (half the VRAM and bandwidth; f32 accumulation), full f32 with
  `--gpu-weights f32`, or per-row **Q8_0** with `--gpu-weights q8_0` (32-value blocks of 32 int8
  quants + one f32 scale = 9 bits/value, ~1.78x smaller than f16; dedicated Q8_0 matvec,
  gate+up+SwiGLU and embedding shaders; uploaded matrix widths must be multiples of 32). MoE models
  currently stay on the CPU backend.
- **Partial GPU layer offload (`--gpu-layers N`):** keep the last N transformer layers plus the
  output head on the GPU and run the first `n_layer - N` layers on the CPU from mmapped weights
  (hybrid CPU+GPU runner, one shared GPU weight copy across slots, separate per-slot CPU and GPU KV
  caches kept in lockstep). `--gpu-layers 0` forces pure CPU; omitted or `>= n_layer` means full GPU.
  Backend labels show `hybrid: N GPU layers (last) + M CPU layers on <adapter>`. Vector/dense
  layers offload; MoE layers remain CPU-only.
- **Batched CPU prompt prefill:** dense CPU prefill processes up to 32 prompt tokens per chunk;
  each weight row is dequantized once into a reusable f32 row buffer and dotted against all chunk
  tokens (runtime AVX2+FMA f32 dot kernel with unrolled scalar fallback), parallelized across rows
  with Rayon for large matrices. `batch == 1` and small batches (`< 8`) on quant types that already
  have fused SIMD dequant+dot kernels use the existing per-token kernels. Batched scratch is a few
  MB per dense slot (lazy, never allocated for MoE); MoE CPU prefill stays sequential. Hybrid
  `--gpu-layers N` batches its CPU prefix with the same kernel and runs the GPU suffix per token.
  Short-prompt CPU speed is unchanged; long-prompt prefill is ~2.2–4.4× faster (numbers below).
- **Speculative decoding (opt-in: `--speculative off|auto|prompt|draft`):** deterministic greedy
  requests (`temperature <= 0` or `top_k == 1`) draft tokens ahead and verify them with the target in
  one batched forward pass. A draft is accepted only when it equals the target's greedy token under
  the exact same logits and penalties, so output text/tokens, streaming chunks, stop tokens/strings,
  finish reasons and usage are **identical** to non-speculative decoding; non-greedy requests take
  the original decode loop byte-for-byte and never invoke a drafter. Drafters:
  - `prompt` (model-agnostic): **prompt-lookup n-gram** drafter — finds the most recent earlier
    occurrence of the last 2–4 accepted tokens (prompt + generated history, never matching the tail
    against itself) and proposes up to K following tokens (default K = 6, `--draft-max 1..8`).
    **Adaptive cost-based gating** measures each verification round (`batched verify + proposal`
    time vs `accepted × single-token forward` time, with a looser margin and spike tolerance for
    ≥75%-acceptance rounds): a 0-accepted or unprofitable round backs off for 48 non-speculative
    tokens, doubling to 128, and drafting stops for the rest of the request after 4 consecutive
    unproductive rounds.
  - `draft` (or `auto` with `--draft-model`): **draft GGUF model** (path, catalog id, or file name
    in `--models-dir`), loaded on a single CPU runner with its own KV cache and prompt-prefix reuse
    (no VRAM competition). Loading rejects a draft model whose vocabulary size, pre-tokenizer,
    token-by-token strings/types or special tokens differ from the target tokenizer (`draft model
    error: ...`), so token ids always map identically. After verification the accepted drafts and the
    correction/bonus token are fed into the draft KV cache and rejected draft rows are rewound;
    draft-mode requests serialize on the single draft slot.
  - `auto`: prompt-lookup, or the draft model when `--draft-model` is set. **Default is `off`**
    because even one unproductive probe costs measurable time on short non-repetitive prompts
    (measurements below); enable with `--speculative auto` / `LOKI_SPECULATIVE=auto`.
  - Verification feeds the K drafts from the current position in one batched pass and returns logits
    for every row: CPU (`Runner::verify_batch`: batched output RMSNorm + batched output-head matmul,
    with AVX2 dequant wideners for Q4_0/Q5_0/Q8_0/Q4_K/Q6_K in the row-reuse path and
    `prefer_reuse` row sharing even for small batches), full GPU (`GpuRunner::verify_tokens`: the
    existing batch kernels plus a batched vocabulary-head matvec into a batch logits region and one
    staging readback of the K rows, for f16/f32/q8_0 weights), and hybrid (`--gpu-layers N`: batched
    CPU prefix layers + token-by-token GPU suffix rows). Rejected KV rows are discarded by rewinding
    the target runner (and draft runner) to `pos + accepted`.
  - Counters: `GenerationStats` / CLI stats line / `loki bench` (`speculative_rounds`,
    `draft_tokens_offered`, `draft_tokens_accepted`), `/stats` (`last_generation`), `/metrics`
    (`loki:speculative_rounds_total`, `loki:draft_tokens_offered_total`,
    `loki:draft_tokens_accepted_total`), `/v1/load` counters, and `/props`
    (`speculative`, `speculative_mode`, `draft_model`, `draft_max`).
- **Concurrency & prompt caching:** the engine owns a pool of sequence slots (`--max-concurrency`,
  default **6** for `loki serve`; `--slots` alias). GPU slots share one uploaded copy of the model
  weights; each slot has its own KV cache and scratch buffers. CPU slots share one mmap of the GGUF
  file. GPU KV caches store packed f16 pairs (2 bytes/value), matching CPU KV precision. Each slot
  caches its token prefix in KV and automatically reuses the longest matching prefix on later
  requests. Cache hits are reported in OpenAI `usage.prompt_tokens_details.cached_tokens`, Anthropic
  `usage.cache_read_input_tokens`, llama.cpp `tokens_cached`, `/v1/load`
  `counters.reused_prompt_tokens`, `/metrics` (`loki:prefix_cache_hit_tokens_total`), and `/slots`.
  `POST /v1/cache/clear` clears all slot prefix caches.
- **Offload tiers today:** CPU mode reads the GGUF through mmap (demand-paged from disk to RAM, with
  shared page cache across slots); GPU mode keeps shared f16, f32 or q8_0 weights and per-slot packed
  f16 KV in VRAM; `--gpu-layers N` splits layers between CPU and GPU for hybrid offload; `--device
  auto` falls back to CPU when full/hybrid GPU initialization fails. GPU quantized storage is Q8_0
  per-row blocks (re-encoded from the dequantized weights at load time); explicit host-memory caches
  and disk expert tiers are not yet implemented (tracked in `docs/PORTING.md`).
- **Architectures:** `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral`.
- **Tokenizers:** GPT-2 byte-level BPE (with GPT-2 / Llama-3 / Qwen pre-tokenizer patterns) and
  SentencePiece (`llama`) vocabularies, including streaming UTF-8-safe decode.
- **Chat:** minijinja chat templates embedded in the GGUF (ChatML fallback), `thinking` reasoning
  parsing for Qwen3-style `...` output, and tool definitions passed to templates.
- **Tool calling (Qwen/Hermes `<tool_call>` markup):** parses generated
  `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blocks (one or more calls, pretty or
  compact JSON, nested braces, escaped quotes; malformed blocks stay literal text) into OpenAI
  `message.tool_calls` with `finish_reason: "tool_calls"` and streaming `delta.tool_calls` chunks,
  and Anthropic `tool_use` content blocks with `stop_reason: "tool_use"` and streaming
  `content_block_start` / `input_json_delta` / `content_block_stop` events. Parsing only runs when
  the request supplies non-empty `tools` and `tool_choice` is not `"none"`; assistant tool calls
  plus `role:"tool"`/`tool_call_id` (OpenAI) and `tool_use`/`tool_result` (Anthropic) history
  round-trips through the chat templates. A serve-side compatibility fallback rewrites
  `.strip()`/`.lstrip()`/`.rstrip()` used by some templates (e.g. Qwen3 tool history) to Jinja
  `trim` when minijinja reports the missing string method.
- **Sampling:** temperature, top-k, top-p, min-p, repetition / frequency / presence penalties,
  deterministic seeds, stop strings and stop token ids, `ignore_eos`.
- **Server:** OpenAI `/v1/chat/completions`, `/v1/completions`; Anthropic `/v1/messages`,
  `/v1/messages/count_tokens`; llama.cpp `/completion`, `/completions`, `/tokenize`, `/detokenize`,
  `/apply-template`, `/props`, `/slots`, `/metrics`, `/health`, `/v1/models`, `/v1/load`, `/stats`,
  `/v1/cache/clear`. SSE streaming with keep-alive, optional API-key auth, request-id headers, and
  `503 model_loading` while weights load.
- **CLI:** `loki run | serve | download | models | info | tokenize | chat | bench | quantize`, with
  a curated catalog of small GGUF models, a resumable Hugging Face downloader, and a GGUF
  re-quantizer (`loki quantize <model> --to <type> [--output PATH] [--force]`) covering every live
  GGML target type.

## Quick start

Requirements: Rust 1.85+ and Cargo. Build with:

```powershell
cargo build --release
```

The binary is `target/release/loki.exe` (Windows) or `target/release/loki`.

```powershell
# See the built-in catalog (SmolLM2-135M, Qwen2.5-0.5B, Qwen3-0.6B, Llama-3.2-1B, TinyLlama)
.\target\release\loki.exe models

# Download a model (resumable; stored under .\models)
.\target\release\loki.exe download smollm2-135m-instruct

# List GPU adapters visible to the wgpu backend
.\target\release\loki.exe devices

# One-shot raw completion (auto: GPU when available, otherwise CPU)
.\target\release\loki.exe run smollm2-135m-instruct --prompt "The capital of France is" --max-tokens 32 --temperature 0
# Force a backend (all layers on GPU, or only the last 8 layers + head on GPU)
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --prompt "The capital of France is" --max-tokens 32 --temperature 0
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --gpu-layers 8 --gpu-weights f32 --prompt "The capital of France is" --max-tokens 32 --temperature 0
.\target\release\loki.exe run qwen3-0.6b --device cpu --prompt "The capital of France is" --max-tokens 32 --temperature 0

# Chat via the embedded template
.\target\release\loki.exe run qwen2.5-0.5b-instruct --prompt "Explain prefix reuse in one sentence." --max-tokens 64

# Interactive chat
.\target\release\loki.exe chat smollm2-135m-instruct

# Tokenizer and metadata
.\target\release\loki.exe info smollm2-135m-instruct
.\target\release\loki.exe tokenize smollm2-135m-instruct "Hello world"

# Throughput benchmark (raw prompt, or chat: --messages '[...]' --system "...")
.\target\release\loki.exe bench smollm2-135m-instruct --max-tokens 64
.\target\release\loki.exe --speculative auto bench qwen2.5-0.5b-instruct --device gpu --messages '[{"role":"user","content":"Repeat exactly: ..."}]' --max-tokens 64 --temperature 0

# Speculative decoding for greedy requests (opt-in; default is off)
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --speculative auto --prompt "Repeat exactly: ..." --max-tokens 64 --temperature 0
# Draft GGUF model (must share the target's tokenizer vocabulary; SmolLM2 drafting for itself)
.\target\release\loki.exe run smollm2-135m-instruct --device gpu --speculative draft --draft-model smollm2-135m-instruct --prompt "The capital of France is" --max-tokens 32 --temperature 0
# Optional draft length (1-8, default 6)
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --speculative prompt --draft-max 8 --prompt "Repeat exactly: ..." --max-tokens 64 --temperature 0

# Re-quantize a model to another live GGML type (writes <stem>-<type>.gguf by default)
.\target\release\loki.exe quantize smollm2-135m-instruct --to q8_0
.\target\release\loki.exe quantize qwen2.5-0.5b-instruct --to q4_k --output .\models\qwen-q4k.gguf --force
```

`loki quantize` copies all metadata, keeps 1-D tensors and matrices whose row length isn't divisible
by the target block size unchanged (reported in the summary), and defaults to a new output file;
`--force` overwrites. IQ/ternary encoders are brute-force and slow on large models; K-quant/Q8
encoders are fast.

Custom files can be downloaded with
`loki download --repo owner/repo --file model.gguf [--revision main] [--output path]`.
`--models-dir DIR` (or `LOKI_MODELS_DIR`) changes the model directory.

## Server

```powershell
.\target\release\loki.exe serve smollm2-135m-instruct --port 8080 --ctx-size 2048
# optional: --device auto|cpu|gpu   --gpu-weights f16|f32|q8_0   --gpu-layers N
#           --speculative off|auto|prompt|draft   --draft-model PATH|ID   --draft-max N
#           --max-concurrency 6   --api-key secret   --model-id my-model   --host 127.0.0.1
```

Global flags (`--device`, `--gpu-weights`, `--gpu-layers`, `--speculative`, `--draft-model`,
`--draft-max`) also read `LOKI_DEVICE`, `LOKI_GPU_WEIGHTS`, `LOKI_GPU_LAYERS`, `LOKI_SPECULATIVE`,
`LOKI_DRAFT_MODEL`, `LOKI_DRAFT_MAX`; `--draft-model` accepts a path, catalog id, or file name inside
`--models-dir` (resolved before the server config is built). `loki serve` defaults to 6 concurrent slots. Each slot holds
one KV cache of `--ctx-size` tokens; size `--ctx-size` and `--max-concurrency` together to fit
VRAM/RAM (GPU KV is 2 bytes/value; CPU KV is f16). Requests sharing a prompt prefix on the same slot
skip prefill for the cached prefix. With `--gpu-layers N` only the last N layers and the output head
occupy VRAM, so larger models/contexts can fit across GPU + CPU.

`GET /props` and `GET /v1/models` report the active backend (for example
`gpu: NVIDIA GeForce RTX 4080 (Vulkan, DiscreteGpu)` or `cpu`).

The port is bound before the model finishes loading. Until ready, every request receives
`503` with `Retry-After: 2` and an error code of `model_loading` (OpenAI shape) or an Anthropic
error envelope on `/v1/messages*`. Poll `GET /health`.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"my-model","messages":[{"role":"user","content":"Hi!"}],"max_tokens":32}'

curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count to 5."}],"stream":true,"max_tokens":32}'

curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"my-model","max_tokens":32,"messages":[{"role":"user","content":"Hi!"}]}'

curl http://127.0.0.1:8080/completion \
  -d '{"prompt":"The capital of France is","n_predict":16,"temperature":0}'
```

| Method & path | Behavior |
|---|---|
| `GET /health` | `{"status":"ok","version":...}` once ready |
| `GET /props` | llama.cpp-shaped server properties and default sampling |
| `GET /metrics` | Prometheus text (`llamacpp:` and `loki:` series) |
| `GET /slots` | per-slot busy state, cached prefix token count and retained flag |
| `GET /v1/load`, `GET /stats` | load snapshot and last-generation stats |
| `POST /v1/cache/clear` | clears all slot prefix caches (returns `409` while a request is running) |
| `GET /v1/models`, `GET /v1/models/{id}` | model alias, context limits, modalities, `meta` |
| `GET /v1/models/{id}/residency` | reports the model as `resident` (suspend unsupported) |
| `POST /v1/chat/completions` | OpenAI chat, JSON or SSE, `stream_options.include_usage` |
| `POST /v1/completions` | OpenAI legacy completions (`echo`, stop, SSE) |
| `POST /completion`, `/completions` | llama.cpp native completion (string or token prompt, SSE) |
| `POST /v1/messages` | Anthropic Messages (text/thinking blocks, SSE, stop sequences) |
| `POST /v1/messages/count_tokens` | token count of the rendered Anthropic prompt |
| `POST /tokenize`, `POST /detokenize` | tokenizer in llama.cpp shape |
| `POST /apply-template` | renders a chat body to `{"prompt": ...}` |

Every `/v1/...` path also answers under a doubled `/v1/v1/...` prefix for clients that append
`/v1` to an OpenAI-style base URL. Responses carry `x-request-id`; Anthropic endpoints also carry
`request-id`. `Authorization: Bearer <key>` and `x-api-key: <key>` are accepted when `--api-key`
is configured.

## Workspace

| Crate | Role |
|---|---|
| `loki-gguf` | GGUF parser, tensor views, quantization dequant/dot kernels, GGUF builder |
| `loki-tokenizer` | BPE (`gpt2`) and SentencePiece (`llama`) tokenizer + streaming decoder |
| `loki-engine` | config extraction, weight validation, CPU forward pass, wgpu GPU backend + WGSL shaders, KV cache, sampler, chat templates, generation loop |
| `loki-registry` | curated catalog + resumable Hugging Face downloader (rustls/ring) |
| `loki-serve` | Axum server, OpenAI/Anthropic/llama.cpp handlers, SSE streaming |
| `loki-cli` | `loki` binary |
| `loki` | facade crate re-exporting the library crates |

## Verified configurations

Measured on Windows 11 / Ryzen 9 7950X (release build, greedy, spot measurements):

| Model | Arch / quant | Result |
|---|---|---|
| SmolLM2-135M-Instruct (bartowski Q4_K_M, 100 MiB) | `llama`, tied output, Q5_0/Q6_K/Q8_0/Q4_K | Raw completion `The capital of France is` → ` Paris. ...`; ~38 tok/s decode and ~49 tok/s prefill on CPU; **~198 tok/s decode on GPU f16 weights** (~179 tok/s f32), fused kernels (RTX 4080, Vulkan). The 135M instruct model's chat replies were weak/repetitive in testing; its raw completions and tokenizer round-trips are correct. |
| Qwen2.5-0.5B-Instruct (official Q4_K_M, 469 MiB) | `qwen2`, Q/K/V biases, untied output, Q4_K/Q6_K | Raw and chat `What is the capital of France?` → `The capital of France is Paris.`; ~11–15 tok/s on CPU; **~115–155 tok/s decode on GPU** (64/128-token greedy bench, ctx 512, run-to-run variance); hybrid `--gpu-layers 8` ~18–20 tok/s, `--gpu-layers 16` ~31 tok/s. All server endpoint tests below pass on both CPU and GPU. |
| Qwen3-0.6B (unsloth Q4_K_M, 378 MiB) | `qwen3`, QK-norm, explicit key/value length 128 | Raw completion `The capital of France is` → ` Paris. ...`; `--no-thinking` chat answers `The capital of France is **Paris**.`; thinking mode returns reasoning separately (CLI stderr, OpenAI `reasoning_content`, Anthropic `thinking` block) followed by the answer; ~12–15 tok/s on CPU, **~105–116 tok/s decode on GPU**. |

GPU greedy outputs (16 tokens) for all three models were verified to match the CPU backend exactly,
including after packed f16 GPU weights and kernel fusion. GPU load times in release are
~0.8–1.7 s for these models. By default the GPU backend dequantizes weights once at load time to
packed f16 (~2 bytes/parameter; Qwen2.5-0.5B ≈1.25 GB VRAM) and shares that single copy across all
slots; `--gpu-weights f32` keeps full f32 (~2.5 GB for Qwen2.5-0.5B); `--gpu-weights q8_0` uses
per-row Q8_0 blocks (9 bits/value, ~0.70 GB for Qwen2.5-0.5B) with native Q8_0 GPU matvec kernels.
Per-slot GPU KV uses packed
f16 pairs (2 bytes/value); for example Qwen3-0.6B with 8192-token context uses ~0.94 GB KV per slot,
so 6 slots (~5.6 GB) fit on a 16 GB RTX 4080. MoE checkpoints (`qwen3moe`, `mixtral`) fall back to
CPU under `--device auto` and fail with a clear error under `--device gpu`.

Partial GPU layer offload was verified on all three models: `--gpu-layers 8` with `--gpu-weights
f32` and `f16` produced greedy output identical to the CPU and full-GPU backends; `--gpu-layers 0`
ran pure CPU; `--gpu-layers 99` clamped to full GPU. With a 6-slot hybrid server
(`qwen2.5-0.5b-instruct --device gpu --gpu-weights f32 --gpu-layers 8 --max-concurrency 6`), `/props`
reported the hybrid backend and 6 slots, both completions returned HTTP 200, and the repeated prompt
reported `cached_tokens: 4` (0 on the first call).

Packed Q8_0 GPU weights (`--gpu-weights q8_0`) were verified on the RTX 4080 (Vulkan, release):
- Greedy 16-token raw completion `The capital of France is` matched CPU/f16 output exactly on
  Qwen2.5-0.5B (` Paris. It is the largest city in Europe and the second largest in the world`) and
  SmolLM2-135M (also identical at 48 tokens). Qwen2.5-0.5B hybrid `--gpu-layers 8`, `16` and
  `--device auto` also matched. On Qwen3-0.6B the Q8_0 output matched CPU/f16 for the first 12 tokens
  then chose `country` instead of `Republic` in a near-tie phrase (other prompts such as
  `The largest planet in the solar system is` matched exactly) — expected 8-bit quantization noise.
- Q8_0 stores 9 bits/value (~1.78x smaller than f16, ~3.56x smaller than f32). Upload quantization
  is parallelized across rows with Rayon: Qwen2.5-0.5B q8_0 load dropped from ~8.8 s (serial) to
  ~3.1 s, comparable to ~3.4 s for f16 upload.
- Steady-state decode (`bench --max-tokens 64 --ctx-size 512`, 4 runs, 64 tokens): Qwen2.5-0.5B
  f16 ~147–153 tok/s, **q8_0 ~156–159 tok/s**, f32 ~114–125 tok/s; SmolLM2-135M f16 ~140–148 tok/s,
  q8_0 ~142–148 tok/s, f32 ~135–138 tok/s. Prompt prefill (5 tokens, warmed) was ~210–315 tok/s for
  Q8_0 vs ~220–281 tok/s f16. A 6-slot Q8_0 server (`qwen2.5-0.5b-instruct --device gpu
  --gpu-weights q8_0 --ctx-size 512 --max-concurrency 6`) reported 6 slots in `/props`, returned HTTP
  200 for both completions, and reported `cached_tokens: 4` on the second call.

`loki quantize` was verified on real models: SmolLM2-135M Q4_K_M → Q8_0 took 0.52 s
(100.6 MiB → 138.1 MiB; 196 tensors re-encoded, 76 copied unchanged, 0 kept incompatible) and its
greedy output was identical to the original model (` Paris.\n\nThe capital of France...`).
Qwen2.5-0.5B → Q4_K re-encoded 12 matrices and kept 146 matrices with row length 896 unchanged
(not divisible by 256); the resulting mixed-type GGUF loaded and generated coherent text.

Batched GPU prompt prefill (full-GPU path, 32-token chunks) was verified on the RTX 4080 (Vulkan,
release):
- Greedy outputs for the short prompt `The capital of France is` (16 tokens) and a 221-token
  repeated-paragraph prompt matched the previous token-by-token GPU binary exactly for f16, f32 and
  q8_0 on all three models; Qwen2.5-0.5B's long-prompt output also matched CPU
  (` Which of the following is true about Paris`), and hybrid `--gpu-layers 8` (f16/f32/q8_0) still
  matched. Long-prompt outputs were coherent on all three models (`smollm2` / `qwen3` identical to
  the baseline binary).
- Prefill speed on Qwen2.5-0.5B with the 221-token prompt (`--max-tokens 8 --ctx-size 1024`, 3
  runs): f16 went from ~828–861 ms (~256–267 tok/s) token-by-token to ~361–516 ms (~429–612 tok/s;
  median ~578 tok/s), ~2.2x; q8_0 from ~864–916 ms (~241–256 tok/s) to ~315–458 ms (~483–701 tok/s;
  median ~615 tok/s), ~2.4x; f32 went from 1122 ms (197 tok/s) to 402 ms (551 tok/s), ~2.8x.
  Single-run long-prompt prefill also improved on SmolLM2-135M (f16 871→225 ms, q8_0 871→459 ms) and
  Qwen3-0.6B (f16 1353→359 ms, q8_0 1115→401 ms).
- A 6-slot Q8_0 server (`qwen2.5-0.5b-instruct --device gpu --gpu-weights q8_0 --ctx-size 1024
  --max-concurrency 6`) reported the GPU backend and 6 slots in `/props`; the first 221-token
  completion reported `cached_tokens: 0`, a repeated completion reported `cached_tokens: 220`
  (prompt-1), both returned HTTP 200 with identical coherent text, and a streaming SSE request
  returned HTTP 200. A 118-token prompt sharing 110 cached tokens also returned HTTP 200, and
  `/slots` showed the cached prefixes.

Dense CPU prompt prefill (`--device cpu`, 156–164-token prompt, ctx 1024, max-tokens 8, 2 runs) was
verified against the previous token-by-token binary: greedy outputs stayed identical and prefill
sped up on all three models — SmolLM2-135M 33.1–34.3 → 75.6–77.5 tok/s (~2.2–2.3×); Qwen2.5-0.5B
12.1–12.2 → 54.1–53.1 tok/s (~4.4×); Qwen3-0.6B 10.9–10.8 → 32.4–29.5 tok/s (~2.8×). Short-prompt
CPU speed matched baseline (SmolLM2 ~153 ms vs ~155–157 ms; Qwen2.5 ~460–478 ms vs ~473–485 ms) and
short-prompt outputs were identical. Hybrid `--gpu-layers 8` on Qwen2.5-0.5B with a long prompt:
f16 16.3–17.0 → 64.0–66.9 tok/s (~4×), q8_0 17.1 → 69.1 tok/s (~4×, single run), outputs identical
to baseline and decode still working. A 2-slot CPU server repeating a 5-token completion reported
`cached_tokens: 0` then `4` with HTTP 200 on both calls.

Speculative decoding was verified on the RTX 4080 and CPU (release build, greedy, ctx 1024):
- **Correctness:** greedy 16-token `The capital of France is` outputs are identical between
  `--speculative off` and `--speculative prompt` / `auto` for SmolLM2-135M, Qwen2.5-0.5B and
  Qwen3-0.6B on `--device cpu`, GPU f16 and GPU q8_0; 64-token repeat (raw and chat) outputs are
  identical on all three models and backends. GPU f32 was checked on Qwen2.5-0.5B (short + repeat
  prompt, 30/30 drafts accepted, 36-token chat repeat 140.1 → 320.0 tok/s, 2.29×). Hybrid
  `--gpu-layers 8` (f16 and f32) also matched: 12/12 drafts accepted over 2 rounds before the
  cost-based gate backed off, 20.95 → 21.16 tok/s (hybrid verifies the CPU prefix in a batch but
  runs the GPU suffix token-by-token, so gains are small). Draft-model self-draft (SmolLM2-135M as
  its own draft, CPU and GPU target) is identical with 100% acceptance (2 rounds, 12/12). Edge cases
  matched `off` exactly:
  `max_tokens` 1–7 cutting a verified batch, stop strings (`Paris`, `It is`, `Europe`,
  `largest city in Europe`, `HTTP`) ending inside a verified batch, immediate EOS (0 tokens,
  `finish: stop`), greedy penalties (`frequency 0.6 / presence 0.4 / repetition 1.15`), and
  non-greedy `temperature 0.8 --seed 42` (byte-identical output, speculation disabled, zero rounds).
- **Server smoke** (`loki serve qwen2.5-0.5b-instruct --device gpu --models-dir E:\loki\models
  --speculative prompt --port 18100 --ctx-size 1024 --max-concurrency 2`): `/props` reported
  `speculative: true`, `speculative_mode: "prompt"`, `draft_max: 6`; plain `/v1/completions` and a
  repeat-prompt `/v1/chat/completions` returned text, `usage`, `finish_reason` identical to an `off`
  server on the same model; the repeated chat call reported `cached_tokens: 79`; SSE streaming
  produced identical text and identical chunk boundaries (36 chunks); `/stats` `last_generation`
  showed `speculative_rounds: 5, draft_tokens_offered: 30, draft_tokens_accepted: 30`; `/metrics`
  and `/v1/load` accumulated the speculative counters.
- **Draft-model compatibility:** among the three local models only SmolLM2-135M shares a tokenizer
  vocabulary with another model (itself). Qwen2.5-0.5B + Qwen3-0.6B fails the strict check (token
  151665 differs: `[PAD151665]` vs `<tool_response>`), and SmolLM2 + Qwen fails on vocabulary size
  (49152 vs 151936); both report a clear `draft model error` at load. No distinct compatible
  draft/target pair exists locally, so no draft-model speedup is claimed; self-draft is slower by
  design (SmolLM2 16-token short prompt: CPU 46.8 → 35.9 tok/s, GPU 197.6 → 50.7 tok/s because the
  CPU draft prefill/proposals cost as much as the target, and the cost-based gate stops drafting
  when it is not paying).
- **Prompt-lookup speedup** on a repeat-heavy chat request (Qwen2.5-0.5B asks the model to repeat a
  ~60-token paragraph verbatim; 64 generated tokens, default `--draft-max 6`, 5 runs, median):

  | Backend / weights | Mode | Decode tok/s | Decode ms | Rounds | Drafts offered/accepted | Avg accepted/round | Speedup |
  |---|---|---:|---:|---:|---:|---:|---:|
  | GPU f16 | off | 182.0 | 351.6 | – | – | – | 1.00× |
  | GPU f16 | `prompt` (K=6) | **396.2** | 161.5 | 9 | 53 / 53 | 5.89 | **2.18×** |
  | CPU f16 | off | 13.55 | 4724.6 | – | – | – | 1.00× |
  | CPU f16 | `prompt` (K=6) | **26.57** | 2408.6 | 9 | 53 / 53 | 5.89 | **1.96×** |
  | GPU q8_0 | off | 195.0 | 328.2 | – | – | – | 1.00× |
  | GPU q8_0 | `prompt` (K=6) | **405.5** | 157.9 | 9 | 53 / 53 | 5.89 | **2.08×** |

  With `--draft-max 8` the same request reached 466.2 tok/s (2.56×) on GPU f16, 30.35 tok/s (2.24×)
  on CPU f16 and 454.8 tok/s (2.33×) on GPU q8_0. On CPU the row-reuse verification path benefits
  from AVX2 dequant wideners (Q4_0/Q5_0/Q8_0/Q4_K/Q6_K) that keep row dequantization bit-identical
  to the scalar path.
- **Non-repetitive prompts** (`The city of Paris is known for`, 64 raw tokens, 5 runs, median,
  `--speculative prompt`; `auto` equals `prompt` without a draft model): Qwen2.5-0.5B GPU f16
  197.4 → 191.1 tok/s (−3.2%) and CPU 15.26 → 14.81 tok/s (−3.0%); Qwen3-0.6B GPU f16 154.8 → 140.6
  tok/s (−9.1%, one unproductive 6-draft probe) and CPU 13.82 → 13.97 tok/s (+1.1%); SmolLM2-135M
  GPU f16 174.4 → 207.1 tok/s (+18.7%: its output repeats phrases and 5 of 8 drafts were accepted
  over 2 rounds) and CPU 46.09 → 44.67 tok/s (−3.1%). After the single unproductive probe the gate
  backed off for the remaining tokens. A failed probe costs about one batched verification, which is
  a larger relative share of very short CPU completions (e.g. SmolLM2 CPU 16-token
  `The capital of France is`: ~37 → ~36 tok/s with one 2/5 round before backoff); this is why
  speculation is **off by default**.

Prompt-cache and concurrency verification (Qwen2.5-0.5B, GPU, 6 slots, ctx 1024):
- Repeated `/v1/completions` prompt: `cached_tokens` went `0 → 4` (all but the last prompt token);
  `/completion` reported `tokens_cached: 4`; `/metrics` and `/v1/load` counters increased.
- Multi-turn chat turn 2 reused 40 prompt tokens; Anthropic Messages reported
  `cache_read_input_tokens: 35`; `POST /v1/cache/clear` reset all slot caches.
- Six concurrent agents all returned HTTP 200 with correct per-agent replies (`okay0`…`okay5`);
  round 2 reused 186 cached prompt tokens across the six slots and aggregated ~110 completion
  tokens/s on a tiny 12-token-per-agent workload (~0.11 s wall). CPU 6-slot concurrency and prefix
  reuse were also verified.
- Qwen3-0.6B with 6 GPU slots at 8192 context loaded and ran; a repeated chat reused 18 of 19
  prompt tokens.

Server verification against Qwen2.5-0.5B (and spot checks of Qwen3 thinking output over HTTP) covered: API-key auth (`Bearer` and `x-api-key`), `health`,
`props`, `models` + doubled `/v1/v1` prefix, tokenize/detokenize round-trips, `apply-template`,
non-stream and SSE chat completions (including `include_usage`), `/v1/completions` (`echo`),
llama.cpp `/completion` (non-stream and SSE final object with tokens), Anthropic `/v1/messages`
(non-stream, SSE block lifecycle, stop sequences, model-label echo), `count_tokens`, error shapes
(404 model, 400 image/JSON-mode/max_tokens=0), `/slots`, `/v1/load`, `/stats`, `/metrics`,
`/v1/cache/clear`, `OPTIONS`, and the 404 fallback. Readiness `503 model_loading` /
`model_load_failed` paths are covered by unit tests with a not-yet-loaded state.

## Known limitations (short list)

- **No CUDA backend.** The GPU path is portable wgpu/WGSL (Vulkan/DX12/Metal), supporting only dense
  `llama`/`mistral`/`qwen2`/`qwen3` models; MoE models remain CPU-only. GPU weights are re-encoded at
  load time to packed f16 (default), f32, or per-row Q8_0 (32-value blocks with a shared f32 scale,
  9 bits/value) with dedicated WGSL kernels; GGUF blocks are not consumed directly by the GPU and
  there is no multi-GPU support or multi-sequence batched decode/continuous batching (prompt prefill
  is batched only on the full-GPU path). Pure-Rust wgpu performance is below hand-tuned CUDA for
  large models.
- **No `.ninfer` reader and no DeepSeek-V4.1/Qwen4/Gemma4 architectures.** `C:\ninfer-all\models`
  contains `.ninfer` artifacts and a Qwen4 GGUF; none of those are loadable by Loki today.
- **Concurrency is slot-based, not continuous batching:** up to `--max-concurrency` requests each
  run an independent sequence on their own KV/scratch buffers (GPU weights shared). GPU kernels from
  different requests serialize through one wgpu queue; there is no fused multi-sequence batch kernel
  or attention page sharing yet.
- **Prompt cache is per-slot, in-memory/VRAM only:** no disk persistence across restarts, no
  cross-slot sharing, no host-memory KV images, and no eviction policy beyond overwriting a slot.
- **Speculative decoding caveats:** deterministic greedy requests only (`temperature <= 0` or
  `top_k == 1`; non-greedy requests never speculate). Batches are linear candidate chains of at most
  8 drafts (no tree attention, medusa/EAGLE heads or verification of multiple branches). Prompt-lookup
  only helps when text repeats earlier tokens (verbatim repeats, code edits, repetitive output); on
  generic text the first unproductive probe adds measurable overhead, so the feature is off by
  default. The draft-model path uses one CPU runner and one KV cache for the whole engine, so
  concurrent draft-mode requests serialize on it (prompt lookup keeps all slots concurrent), and the
  draft vocabulary must match the target tokenizer exactly (Qwen2.5-0.5B and Qwen3-0.6B are *not*
  compatible). Hybrid `--gpu-layers N` verification batches only the CPU prefix and runs the GPU
  suffix token-by-token, so its upside is smaller than full GPU/CPU speculation. Speculative
  verification compares logits computed by the batched kernels; on the test models greedy outputs
  matched non-speculative decoding exactly, but a near-tie whose argmax differs between batched and
  single-token kernels (e.g. under aggressive quantization) could pick a different token.
- **Partial offload, Q8_0 and prefill batching have caveats:** `--gpu-layers N` runs the last N
  layers + head on the GPU (f16/f32/q8_0 weights in VRAM, packed f16 KV per slot) and earlier layers
  on the CPU (mmap weights, f16 KV). The CPU runner in hybrid mode still allocates KV for all layers
  (only prefix layers are written). Batched prefill (32-token chunks) covers full-GPU, full-CPU and
  the CPU prefix of hybrid runners; the hybrid GPU suffix and MoE CPU prefill remain token-by-token.
  CPU batching amortizes dequantization but uses scalar `dequantize_row` per weight row (a few MB
  extra scratch per dense slot). Q8_0 GPU upload requires every uploaded matrix width to be a
  multiple of 32 (all
  three test models satisfy this; otherwise loading fails with a clear error suggesting f16/f32), is
  quantized on the CPU in parallel at load time (Qwen2.5-0.5B ~3.1 s vs ~8.8 s serial), and can shift
  greedy tokens on close logit ties (observed once on Qwen3-0.6B). There is no pinned host cache or
  expert disk tier.
- **Quantization encode + decode + `loki quantize` are complete for all live GGML types:**
  `quant.rs` dequantizes every live type (the legacy repacked ids `Q4_0_4_4/4_8/8_8` and
  `IQ4_NL_4_4/4_8/8_8` are rejected as removed from current GGML), `quant_convert.rs::encode_f32`
  encodes every live type into structurally valid blocks, and `loki quantize` rewrites a GGUF into
  one target type (metadata preserved, 1-D tensors and block-incompatible matrices kept unchanged
  and reported, row-parallel re-encode). Caveats: the encoders are simple affine/grid-search
  tooling encoders — valid layouts, not llama.cpp's imatrix-tuned quantizers — so compression
  quality is lower on outlier-heavy blocks; IQ/ternary brute-force encoders are slow on large
  models; `general.file_type`/`general.quantization_version` metadata is copied from the source
  unchanged; output is always GGUF v3; peak RAM ≈ output tensor bytes (input is mmap'd, output is
  streamed). No SIMD kernels yet for the newer IQ/TQ/MXFP4/NVFP4/Q1/Q2/PTQ types (they use the
  portable dequantize+dot path).
- No KV quantization beyond f16 (GPU packed f16, CPU f16), slot save/restore, speculative decoding,
  LoRA, structured-output grammars, logprobs, reranking, vision/audio, Responses API, embeddings,
  multi-model router, or WebUI.
- Models outside `llama`/`mistral`/`qwen2`/`qwen3`/`qwen3moe`/`mixtral` are rejected with an explicit
  `UnsupportedArchitecture` error (for example Gemma, DeepSeek, Mistral 3/5, Flint, Inkling, Qwen4).
- **Tool-call parsing covers `<tool_call>` blocks only:** markup from Qwen2.5/Qwen3/Hermes-style
  templates is parsed into OpenAI `tool_calls` / Anthropic `tool_use`; bare JSON without tags,
  Llama-3 `<|python_tag|>` / Mistral `[TOOL_CALLS]` native formats, code-fence-wrapped JSON, and
  grammar/`tool_choice` constraint enforcement are not implemented (`tool_choice: "none"` disables
  parsing; other `tool_choice` values do not constrain the model). Streaming holds tool-call payloads
  until the block/stream ends (text around calls streams live) and emits each call's arguments in a
  single delta rather than incremental argument JSON deltas. Malformed blocks are returned as text.

See [docs/PORTING.md](docs/PORTING.md) for the full list of ported and unported upstream features.

## Testing

```powershell
cargo test --workspace
```

Unit tests (123 workspace tests) cover GGUF round-trips and bounds checks, dequantizers and encoders
for every supported quant type, the GGUF re-quantizer (metadata/tensor preservation, overwrite/same-
path protection, row-parallel order, strict incompatibility), CLI target parsing, AVX2-vs-scalar dot
kernels (including batch f32 dot), batched matmul vs per-token parity for several quant types,
BPE/SPM tokenizers, sampling, thinking parsing, stop-prefix withholding, chat templates, tool-call
parsing/SSE, prompt-cache/prefill helpers, and the resumable downloader.

## License

Apache-2.0. See [LICENSE](LICENSE). Upstream `ninfer-all` is also Apache-2.0; Loki is an independent
reimplementation and shares no compiled code with it.
