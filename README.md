<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/loki-banner-dark.svg">
  <img src="assets/loki-banner-light.svg" alt="LOKI" width="860">
</picture>

**One native Rust binary for GGUF, SafeTensors, PyTorch, and legacy v3 LLM inference — AVX-512 CPU + wgpu/WGSL GPU + RAM + Gen5 NVMe.**

No Python, Node, C++ runtime, or vendor GPU SDK.

[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square)](LICENSE)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange?style=flat-square)](Cargo.toml)
[![CPU: AVX-512 · AVX2](https://img.shields.io/badge/CPU-AVX--512%20%C2%B7%20AVX2-0078d4?style=flat-square)](docs/CPU_AVX512.md)
[![GPU: wgpu + WGSL](https://img.shields.io/badge/GPU-wgpu%20%2B%20WGSL-5b4bff?style=flat-square)](docs/PORTING.md)
[![Storage: Gen5 NVMe · IOCP](https://img.shields.io/badge/storage-Gen5%20NVMe%20%C2%B7%20IOCP-2ea44f?style=flat-square)](docs/NATIVE_IO.md)
[![Verified: Windows 11 · RTX 4080](https://img.shields.io/badge/verified-Windows%2011%20%C2%B7%20RTX%204080-0078d4?style=flat-square)](docs/STORAGE_KINGSTON_GEN5.md)
[![GitHub stars](https://img.shields.io/github/stars/bdwithganesh/loki?style=flat-square&label=stars)](https://github.com/bdwithganesh/loki)

[Highlights](#highlights) · [Models](#supported-models) · [Performance](#performance) · [Quick Start](#quick-start) · [Server](#server) · [Offloading](#full-stack-offloading) · [Architecture](#architecture) · [Documentation](#documentation) · [Roadmap](#roadmap--honest-limits)

</div>

---

LOKI runs dense and mixture-of-experts (MoE) transformer models from **GGUF** files, split GGUF shard
sets, Hugging Face **SafeTensors** / PyTorch `.bin` checkpoints, and canonical legacy v3
(`.ninfer`) containers on consumer hardware. It executes the whole forward pass in Rust — on the
CPU with runtime-dispatched **AVX-512 / AVX2+FMA** kernels, and on the GPU through
**wgpu + WGSL** compute shaders (Vulkan on Windows) — then serves the model through
**OpenAI- and Anthropic-compatible** HTTP APIs plus local-inference endpoints.

LOKI is developed on a Windows 11 desktop (Ryzen 9 7950X, 96 GiB DDR5, RTX 4080 16 GB, Gen5 NVMe)
with **native Windows performance as a first-class goal**: unbuffered aligned I/O, an overlapped
IOCP backend, CCD-aware thread affinity, multi-block paged-KV I/O, disk-backed MoE expert caches,
host-RAM expert tiers, and an NVMe expert streaming pipeline — all in safe-first Rust with only
minimal Win32 kernel32 bindings.

> **Project status:** active development, pre-1.0. Windows 11 x64 is the verified platform; Linux
> and macOS have build/packaging scaffolding and portability fallbacks but have not been tested
> end-to-end yet. See [Roadmap & honest limits](#roadmap--honest-limits).

## Highlights

- **One binary, zero runtime zoo.** Pure Rust (MSRV 1.89), MIT licensed, single `loki` CLI and
  server. No Python, Node, C++ runtime, or vendor SDK dependency.
- **Full native hardware stack.** AVX-512/AVX2 CPU kernels, wgpu/WGSL GPU compute, RAM-aware
  host-RAM tiering, and Gen5 NVMe streaming through 4 KiB-aligned unbuffered I/O and Windows
  overlapped IOCP - with a roofline-aware planner that picks the best tier mix.
- **Speed by design.** Small dense models run at **300+ tok/s** on the RTX 4080
  (SmolLM2-135M **~690–850**, Qwen2.5-0.5B **~385–450**, Qwen3-0.6B **~325–370 tok/s**);
  GPU/hybrid backends accelerate large sparse models; batched prefill, fused kernels,
  paged KV, speculative decoding, and offload tiers keep the pipeline busy.
- **Formats without conversion walls.** Load GGUF, split GGUF shard sets, SafeTensors, PyTorch
  `.bin`, Hugging Face directories, and legacy v3 `.ninfer` containers directly; inspect legacy
  GGML/ONNX; convert and re-quantize with `loki convert` / `loki quantize`.
- **Deep model coverage.** Dedicated adapters for `qwen4exp`, `mimo2`, `muse-glimmer`,
  `deepseek_v41`, `glm5-next`, and `minimaxm31_sakura`, plus dense/MoE families
  (`llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral`). See [Supported Models](#supported-models).
- **Multimodal image input.** `--mmproj PATH` / `LOKI_MMPROJ` loads a validated `clip`
  projection GGUF for `minimaxm31_sakura`; `--image` and OpenAI/Anthropic image content
  (`data:` URL or local PNG/JPEG path) run the pure-Rust CPU MiniMax-M3 vision tower with
  bounded 12 GB-friendly limits and inject projected embeddings at image-token positions;
  other towers and video remain deferred. See [`docs/VISION.md`](docs/VISION.md).
- **Serving built in.** OpenAI `/v1/chat/completions`, `/v1/completions`, Anthropic `/v1/messages`,
  SSE streaming, tools, JSON-schema constrained decoding, `logprobs`, `logit_bias`, slots,
  snapshots, prompt autosave, metrics, and health endpoints.
- **Honest engineering.** Every performance row labels warm/cold, synthetic vs real, and
  shared-machine caveats. Deferred features are rejected cleanly with clear errors, and target
  matrices show what this hardware can and cannot physically reach.

## Supported Models

| Architecture ID | Model | Backends | Formats & notes |
|---|---|---|---|
| `qwen4exp` | Qwen4-35B-A3B | CPU + wgpu hybrid GPU | GGUF and canonical legacy v3 `.ninfer`; 35B total / ~3.3B active; 40 layers, PLE n-gram table, 256-expert top-8 + shared MoE; GPU path runs up to 8-token batched prefill and a VRAM expert LRU |
| `mimo2` | MiMo-V2.6-Flash | CPU + wgpu GPU/hybrid | Single GGUF (151.6 GB Q3_K_M); 48 text layers + 3 validated NextN blocks (execution deferred); full/SWA attention with sinks; 256-expert top-8; 16-token batched GPU prefill + host-RAM expert cache |
| `muse-glimmer` | Muse-Glimmer 1.5 30B | CPU + wgpu GPU/hybrid | Dense 52-layer IQ4_XS/Q5_K/Q6_K/F32 GGUF, plus Hugging Face SafeTensors/PyTorch text or multimodal-wrapper checkpoints (direct load + `loki convert`); 39 sliding + 13 full NoPE layers; untied head + logit softcap; all 52 layers on a 16 GB GPU, prefix-hybrid split for smaller budgets |
| `deepseek_v41` | DeepSeek-V4.1-Flash-1214 | CPU + wgpu hybrid GPU | Legacy v3 `.ninfer` pair: main text model (137.9 GiB) + Engram table companion (103.3 GiB); sparse compressed attention + indexer, mHC, 384-expert top-6, Engram lookups; full 40-layer GPU forward with host expert/Engram tiers |
| `glm5-next` | GLM-5.3-Flash | CPU + wgpu GPU/hybrid | Split GGUF (4 shards, 147.5 GB Q3_K_XL); 45 text layers: 34 KDA + 11 MLA/DSA indexer, mHC Sinkhorn, 288-expert top-8 MoE; MTP block 45 validated/skipped; GPU/hybrid with a VRAM expert cache and a CPU-evaluated RAM tier; real-weight PyTorch parity probes |
| `minimaxm31_sakura` | MiniMax-M3.1-Flash | CPU + wgpu hybrid GPU | Split GGUF (5 shards, 203.5 GB Q3_K_M); 60-layer MSA sparse indexed attention, 3 dense + 57 MoE layers (128 experts top-4 + shared), f16 K/V + f32 indexer state; NFC tokenizer, XML tool parser; vision `mmproj` (`minimax_m3` tower) image input via `--mmproj`/`--image` and OpenAI/Anthropic image parts |
| `llama`, `mistral`, `qwen2`, `qwen3` | Dense transformer families | CPU + wgpu GPU/hybrid | GGUF; SafeTensors / PyTorch `.bin` / HF directories load directly via virtual GGUF; 34 quant types; paged KV; speculative decoding; offload tiers |
| `qwen3moe`, `mixtral` | MoE families | CPU + wgpu GPU/hybrid | GGUF and SafeTensors/PyTorch/HF direct load; raw GPU expert cache (28 GGML types), pinned partial fast path, multi-row batch kernels, offload tiers |

Unsupported architectures inspect cleanly with `loadable: false` and a hint, and split shard sets
can be merged into one GGUF with `loki convert`. Full per-model validation, parity records, and
measured runs are in each model's document under [`docs/`](docs/); the complete architecture ×
backend × format × command capability registry and deferred-option matrix is in
[`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md).

## Detailed Engine, Model & Format Notes

<details>
<summary><b>Engine, model, format, serving, and storage notes</b> — click to expand</summary>

### Engine & models
- **Native GGUF** (mmap-backed) with validation — dense **`llama`, `mistral`, `qwen2`, `qwen3`** and
  MoE **`qwen3moe`, `mixtral`**, plus **`qwen4exp`** (Qwen4-35B-A3B, CPU and wgpu hybrid GPU backend),
  **`mimo2`** (hybrid sliding-window/full-attention MoE, CPU + GPU/hybrid backend), **`glm5-next`**
  (GLM-5.3-Flash, CPU + wgpu hybrid GPU backend; split GGUF shard sets), **`minimaxm31_sakura`**
  (MiniMax-M3.1-Flash, CPU backend, including split GGUF shard sets), **`deepseek_v41`**
  (DeepSeek-V4.1-Flash CPU and wgpu hybrid GPU backends from two legacy v3 `.ninfer`
  containers: main text model plus Engram table companion; DSpark/vision deferred) and
  **`muse-glimmer`** (Muse-Glimmer 1.5 30B dense text, CPU + wgpu GPU/hybrid prefix backend).
  Unsupported architectures are rejected with clear errors.
- **Split GGUF shard sets** (`<prefix>-NNNNN-of-MMMMM.gguf`): open zero-copy from any shard path or
  a directory containing the shards, with validated `split.no`/`split.count`/`split.tensors.count`
  metadata, duplicate-tensor and per-shard data-bounds checks, and clear missing/extra/truncated
  shard errors naming the offending file. All existing `GgufFile` accessors and the engine consume
  the merged view unchanged; `loki inspect` reports merged tensor/dtype/byte totals plus the shard
  list, and `loki convert` merges a split shard set into a single canonical GGUF. Split
  checkpoints whose architecture has no adapter yet inspect cleanly with `loadable: false` and a
  clear hint; shard directories ignore non-matching companions (such as single-file `mmproj-*.gguf`),
  1-of-1 single-file names, download caches and `*.incomplete` files, group prefixes
  case-insensitively, and reject split-named companion shard sets as ambiguous.
- **Multi-format loading (`loki-formats`):** Hugging Face **SafeTensors** and **PyTorch `.bin`**
  checkpoints — a single file, indexed shards, or a model directory with `config.json` + tokenizer
  files — load directly for `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral` and
  `muse-glimmer` by synthesizing a read-only **virtual GGUF view** (dense weights are zero-copy
  mmap slices; non-adjacent MoE expert stacking, fused `gate_up_proj` splits, Muse-Glimmer Q/K
  row interleave / centered-norm `+1` / synthesized Q/K norm vectors and non-contiguous PyTorch
  views materialize within `--max-materialize-mib`, whose default is RAM-aware:
  `min(16 GiB, 25% of physical RAM)`, about 3 GiB on a 12 GiB machine). Dedicated HF configs for
  `mimo2`/`glm5-next`/`minimaxm31_sakura`/`qwen4exp` are recognized by `loki inspect`
  (`loadable: false` with an adapter-specific hint; their GGUF/legacy-v3 paths stay supported).
  Muse-Glimmer multimodal HF directories skip vision-tower tensors with a warning, map the
  `llama4` tokenizer/chat template and convert with `loki convert` (norms stay F32 under
  `--quant`). PyTorch `.bin` reading uses a
  hand-written ZIP/ZIP64 reader (stored zero-copy, deflate via pure-Rust `flate2`, lazy payload CRC32
  and zip-bomb guards) and a strict allowlisted arena-based pickle VM (no Python execution, O(1)
  DUP/memo with no clone amplification, shared/cyclic containers handled safely; quantized/
  pre-quantized, scripted, encrypted, big-endian and legacy non-zip checkpoints are rejected
  clearly). Deflated storage decompression and non-contiguous PyTorch gathers are charged against
  `--max-materialize-mib` **before** each allocation (no partial extras), in both direct loading and
  `loki convert`; `loki inspect` uses a metadata-only PyTorch view that never decompresses or gathers
  storage payloads (reports required bytes/loadability from metadata). Real
  per-expert-interleaved Qwen3-MoE/Mixtral checkpoints do not coalesce zero-copy: their
  expert stacks are materialized within the budget (the RAM-aware default may reject large
  checkpoints; raise the budget or run `loki convert`). GPTQ/AWQ/FP8/bitsandbytes checkpoints,
  sliding-window attention, RoPE scaling other than linear/yarn, shared experts and non-SiLU
  activations are rejected clearly.
  **`loki inspect <file|dir> [--json]`** summarizes GGUF (single file or split shard set/shard
  directory, including shard names/sizes/tensor counts), SafeTensors, PyTorch `.bin`, legacy v3
  (`.ninfer`) and HF directories from headers/metadata without loading weights, and inspects legacy
  pre-GGUF **GGML** (`ggml`/`ggmf`/`ggjt`/`ggla`) and **ONNX** models as inspect-only summaries
  (unknown STRING/sub-byte/external initializer sizes are excluded rather than fabricated);
  `run`/`chat`/`bench`/`serve`/`info`/`tokenize` accept files or directories. **`loki convert <src>
  -o out.gguf [--quant copy|f32|f16|bf16|q8_0|q4_k_m|...] [--force]`** streams SafeTensors,
  PyTorch `.bin`, split GGUF shard sets and canonical Qwen4 `.ninfer` inputs into a canonical GGUF
  (byte-identical `copy`
  or row-wise casts/quantization; block-incompatible already-quantized source rows keep their
  block-aligned source type, e.g. the Q8_0 PLE table under K-quant recipes, while unquantized
  rows fall back to F32, with fallbacks reported and a preflight size estimate printed before
  writing; rows whose source/target/f32-scratch exceed 8 MiB are rejected clearly; unique temp
  file + atomic force-replace rename or no-replace hard link, never pre-deleting the old target).
  **Legacy v3 containers (`.ninfer`)** are parsed header-only (32-byte header, inline payload
  aligned to 4 KiB, JSON metadata capped at 64 MiB, packed tensor objects, parameter bindings with
  element-range parts, embedded tokenizer/chat-template resources). Canonical Qwen4-35B-A3B
  containers load directly into the `qwen4exp` backend through the same virtual GGUF view: all 912
  GGUF tensors are mapped from the container's runtime layout (head/row reorderings, HC concats,
  BF16→F32 casts, `+1` gain offsets, `-exp` decay conversion, gate/up de-interleave, MTP
  `eh_proj` row interleave) with 14,611,213,824 bytes (13.61 GiB) materialized (an explicit
  higher `--max-materialize-mib` is required on machines whose RAM-aware default is smaller; the
  full budget is documented in MODEL_FORMATS.md) while the 21.76 GiB Q8_0 PLE table and routed
  down experts stay zero-copy; the
  tokenizer and chat template come from the container resources and reproduce the GGUF tokenizer.
  DeepSeek-V4.1-Flash-1214 containers load directly into the `deepseek_v41` backend as a
  zero-copy two-mmap virtual GGUF (1037 consumed bindings -> 1039 tensors: 962 text, 2 virtual
  Engram table/token-map, 75 inert DSpark; 299 vision bindings ignored) with a companion Engram
  table container resolved once by strict sibling discovery (ambiguous matches rejected, declared
  `table_sha256` must match) or `--engram-table`/env (env applies only to DeepSeek mains, and
  `--no-engram` skips companion resolution entirely); other legacy-v3 text
  architectures and standalone component-only tables are inspect-only with a clear hint, and
  `loki convert` does not convert DeepSeek-V4.1 legacy v3 containers. `loki convert` streams the
  same Qwen4 transforms to GGUF without whole-tensor copies. See
  [`docs/MODEL_FORMATS.md`](docs/MODEL_FORMATS.md).
- **34 GGML quantization types** on CPU (dequant/dot kernels, AVX-512 with automatic per-type
  AVX2 fallback, scalar fallback), plus a `loki quantize` re-quantizer with single types and mixed
  `q4_k_m`/`q4_k_s`/`q5_k_m`/`q5_k_s`/`q3_k_m`/`q3_k_s` recipes and `--fallback`.
- **GPU weights:** packed `f16` (default), `f32`, and native `q8_0`; **KV cache:** `f16` or `int8`
  (roughly half the bytes, with documented small-drift caveat).
- **CPU performance:** 32-token batched prefill, fused QKV / gate+up projections, custom
  low-latency worker pool with CCD-aware affinity, and **bit-exact** CPU MoE grouped batch
  prefill/verify + fused decode.
- **GPU performance:** fused decode kernels for QKV, RoPE+KV store, Q3 QK-norm, gate+up+SwiGLU,
  attention, and residual+RMSNorm; batched prompt prefill; **continuous multi-slot batching**
  (up to 8 rows per step, bit-identical greedy results); `--gpu-layers N|auto` hybrid offload and
  `--vram-budget-mib` planner.
- **MoE on GPU:** host-orchestrated routing with a sharded LRU expert cache backed by the GGUF
  mmap, direct raw-format upload across **28 GGML types** (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q5_0,
  Q4_1, Q5_1, Q8_1, Q8_K, Q2_0, Q1_0, IQ4_NL, TQ1_0, TQ2_0, NVFP4, PTQ1_0, plus low-bit Q2_K,
  Q3_K, MXFP4, IQ2_XXS, IQ2_XS, IQ2_S, IQ4_XS, IQ1_S, IQ1_M, IQ3_XXS, IQ3_S; mixed gate/up + down
  types), mapped upload ring, and cache-aware VRAM budgeting. **Phase 2B-2 fast path** moves
  routing on-device (`moe_route.wgsl`) and executes a fully resident model with **one submit per
  token** instead of one sync per layer.
  **Phase 2C-1 layer-pinned partial fast path** pins a deterministic prefix of GPU layers as
  eagerly preloaded static expert blocks when the complete cache does not fit or cannot be
  layer-aligned, runs that prefix device-routed (no host syncs or cache lock) and keeps the
  remaining layers on the host-routed legacy loop; `/props.moe_perf` reports startup preload
  time/slots/bytes, and `--moe-fast-path off` disables partial pinning/preload and the fast path.
  **Phase 2C-2 multi-row host-routed batch kernels** (`ROW_TILE = 4`) decode each expert weight
  once per tile and reuse it across up to 4 token pairs of a routing group on the legacy batch
  path; rows-on vs rows-off outputs are verified bit-exact per pair on the tested RTX 4080
  Vulkan adapter (the rows-on/rows-off tests are the per-platform oracle; other WGSL
  backends/drivers may contract/reassociate differently by a few ULP). `/props.moe_perf` adds
  `batch_pair_groups`/`batch_pairs`/`batch_weight_passes` (solo decode, `moe_batch_fast`, and the
  pinned fast prefix of `moe_batch_mixed` contribute 0; mixed-call legacy suffix layers count
  normally, and the CPU-hybrid GPU-suffix runner is unchanged; fast-path grouping remains
  deferred as 2C-2b).
- **Speculative decoding:** Qwen4-35B-A3B on the GPU predicts the token after next with the model's
  own draft block, by default and for every kind of request, with unchanged output. For greedy
  requests to other models (opt-in): prompt-lookup n-grams plus an optional draft GGUF
  model (tokenizer-compatible), adaptive cost gate, batched verification on CPU/GPU/hybrid,
  disabled automatically for constrained/logprobs/bias requests.
- **Qwen4-35B-A3B (`qwen4exp`) CPU and wgpu hybrid GPU backends:** validation of the required geometry/schedule/
  tokenizer metadata and the 912-tensor inventory (including full byte-range bounds; optional
  auxiliary/split keys are ignored and unknown `qwen4exp.*` keys rejected);
  30 gated-delta-rule linear-attention layers + 10 indexed sparse-attention layers (partial
  RoPE, 4-head indexer, top-512 compressed blocks), 4-stream hyper-connections, 16-head hashed
  n-gram PLE table (Q5_0 in GGUF or Q8_0 from legacy v3 containers), 256-expert top-8 + shared MoE
  over Q4_K/Q5_K/Q6_K, BF16 indexer/PLE
  projections, Qwen4 pre-tokenizer and native chat rendering with template-compatible JSON for
  tools/tool calls, and f32 per-slot recurrent/KV/indexer/PLE state reported as `f32` KV.
  The wgpu/WGSL **hybrid GPU runner** (`--device gpu|auto`, `--gpu-layers all|auto|N>=40`, default
  on machines with an adapter) executes embedding, hyper-connections, GDN recurrence, QSA
  attention/indexer (including GPU top-k indexer block selection and attended-position
  construction), PLE projections, shared expert and rank-batched raw Q4_K/Q5_K/Q6_K/Q8_0
  routed experts on the GPU through VRAM-resident dense weights, f32 state and a
  GPU-managed routed-expert VRAM cache (`--moe-expert-cache-mib` / `--vram-budget-mib`).
  Router softmax/top-k/renormalization also runs on the GPU with only a compact top-k index
  readback per layer; batched prompt prefill processes up to 8-token chunks with batched dense
  GEMMs, hyper-connection/GDN/QSA/attention/combine dispatches and batched routed-expert ranks
  (dense indexer budget only; sparse positions fall back sequentially). The 14.08 GB PLE n-gram
  table stays in host RAM/mmap and is gathered on the CPU. Current decode
  is **159–226 tok/s** depending on the text ([`docs/DECODE_PERFORMANCE.md`](docs/DECODE_PERFORMANCE.md)). Earlier versions on the RTX 4080:
  warm France decode **~37 tok/s** (26.6-27.0 ms; baseline 33-35 tok/s) vs ~9.4 CPU, warm France
  prefill **~58 tok/s** (597-600 ms; baseline 874-890 ms, ~32% faster), Eiffel prefill ~23-25 tok/s
  (~22% faster), 15-token Eiffel decode ~20.6 tok/s uncontended (one contended 14.3 tok/s; overlapping/unchanged, miss/upload-bound), with identical
  greedy tokens (run range; shared-GPU caveat); full coverage, layout, caveats and limits are in
  [`docs/QWEN4EXP_GPU.md`](docs/QWEN4EXP_GPU.md). `--device cpu` keeps this CPU backend
  unchanged. Partial per-layer offload (`N < 40`), paged KV, snapshots, int8
  KV and vision remain deferred and rejected with clear errors; see
  [`docs/QWEN4EXP_CPU.md`](docs/QWEN4EXP_CPU.md) and
  [`docs/QWEN4EXP_GPU.md`](docs/QWEN4EXP_GPU.md).
- **Muse-Glimmer 1.5 30B (`muse-glimmer`) CPU + wgpu GPU/hybrid backend:** strict validation of the 14 required
  architecture keys + tokenizer keys and the exact 731-tensor inventory (52 layers × 14 + 3
  globals, IQ4_XS/Q5_K/Q6_K/F32 and other supported GGML matrix types, F32 norms, full checked
  byte ranges, unknown `muse-glimmer.*` keys rejected); 39 sliding-window layers (window 2048,
  interleaved RoPE theta 500k, centered RMSNorm gains stored as `1+w`) and 13 full-attention
  NoPE layers, per-head QK norm (3.87/1.0), sigmoid attention gate, SwiGLU MLP, post-norm eps
  1e-8, untied head with logit scale + tanh softcap 20, f32 KV with bounded sliding rings
  (2,112 rows) and safe rewind / engine full-prefill fallback. The wgpu/WGSL **GPU/hybrid
  runner** (`--device gpu|auto`, `--gpu-layers N|auto|all`, `--vram-budget-mib`) executes token
  embedding, raw IQ4_XS/Q5_K/Q6_K/F32 dense GEMVs (Q/K/V and gate/up fused when storage types
  match), centered/weightless RMSNorm, per-head QK norm, interleaved RoPE on sliding layers
  only, f32 full/sliding-ring GQA attention, sigmoid gate, SwiGLU, post-norm residuals and
  final norm + untied Q6_K head + softcap in WGSL, with an automatic VRAM planner (default
  15,360 MiB for 16 GB cards, 10% headroom, weights/KV for all slots/scratch plus per-buffer
  adapter-limit checks for embedding, per-layer/fused matrices and the full-GPU head; real
  IQ4_XS artifact selects 52/52 GPU layers, 13.49 GiB weights) and a **prefix-hybrid** CPU tail
  that finishes remaining layers + final norm/head with the unchanged CPU kernels. Loads use
  bounded 256 MiB upload flushes (no multi-GiB write staging); shared, per-slot and forward GPU
  work runs in validation/OOM error scopes returning clean `EngineError`s, `ModelInfo.offload`
  stays `None` for Muse, and an omitted-budget `Device::Auto` OOM retries with a halved prefix
  while a persistent/assigned OOM reports the 16 GB-card mismatch. Synthetic F32 and quantized
  parity tests assert `< 1e-4` (measured ~5.9e-7 F32 / ~2.2e-6 quantized, including odd-row and
  multi-block embed/head fixtures), plus hybrid split/ring-rewind/multi-slot/budget/planner
  tests, serve `/props` `muse_glimmer.gpu` layout and an env-gated real-checkpoint GPU/CPU
  greedy + speed test. Current decode is **34.8 tok/s** ([`docs/DECODE_PERFORMANCE.md`](docs/DECODE_PERFORMANCE.md)).
  Earlier RTX 4080 release runs (single runs, shared machine, ctx 512):
  hybrid 50/52 layers load 8.8-18.1 s (latest 12.85 s); raw France greedy first run prompt
  1.14-3.78 s (2.7-13.1 tok/s) / decode 0.568-0.595 s (11.8-12.3 tok/s decode; warm cached
  rerun 7.8-12.7 tok/s) vs CPU ~1.5-3.7 tok/s decode (latest 2.85); 166-token chat prompt
  9.44-10.22 s (16.2-17.6 tok/s), decode 12.8-14.7 tok/s;
  `--vram-budget-mib 12288` selects 42/52 layers and ran ~8.3-9.4 tok/s decode; honest limits
  and roofline in [`docs/MUSE_GLIMMER_GPU.md`](docs/MUSE_GLIMMER_GPU.md). Muse-Glimmer Hugging
  Face checkpoints (`muse_glimmer_text` or a multimodal `muse_glimmer` wrapper) also load directly
  and convert through streaming virtual-GGUF synthesis (Q/K split-half -> interleaved row reorder,
  centered norm `+1`, synthesized 3.87/1.0 Q/K norm vectors, F32 final norm, `llama4` tokenizer
  pre-classification, vision tensors skipped with a warning); q8_0 conversion preserves F32 norms.
  The `llama4`
  (GPT-4o/o200k) pre-tokenizer, BOS dedup, EOS+`<|eot|>` stops (not `<|eom|>`) and a native
  renderer for the embedded `<|start|>`/`to=RECIPIENT` template (reasoning strengths
  8/32/256/512, no-thinking low-strength closed self message, tools/ATEM markup,
  `response_format`, escaping) are implemented, and `loki serve` parses native Muse ATEM
  output (reasoning/content recipients, end-turn, ATEM tool calls into OpenAI/Anthropic
  tool calls, malformed passthrough) in streaming and non-streaming modes. Batched prompt
  prefill/GEMM, vision (`mmproj`), DFlash2 drafting, paged KV, snapshots, persistent prompt
  caches and int8/F16 KV are deferred and rejected explicitly; raw CLI/engine output still
  shows the ATEM markup; see
  [`docs/MUSE_GLIMMER_CPU.md`](docs/MUSE_GLIMMER_CPU.md) and
  [`docs/MUSE_GLIMMER_GPU.md`](docs/MUSE_GLIMMER_GPU.md).
- **`minimaxm31_sakura` (MiniMax-M3.1-Flash) CPU backend + GPU hybrid:** split Q3_K_M GGUF support (1188
  tensors across 5 shards; F32 595 / Q3_K 355 / Q4_K 232 / Q5_K 5 / Q6_K 1), strict
  `minimax-m3.*` metadata and tensor-inventory validation, 60 layers of MSA sparse indexed
  attention (64 Q / 4 KV heads x 128, partial RoPE 64, per-layer 4-head indexer with 128-token
  blocks, top-16 blocks total including 1 forced local block), 3 leading dense SwiGLU-OAI
  layers + 57 layers of
  128-expert top-4 sigmoid-routed MoE (selection bias, unbiased normalized weights scaled 2.0,
  one shared expert), untied Q6_K 200064-token head, f16 K/V + f32 indexer state
  (153,600 B/token; 8192-token default = 1,258,291,200 B per slot), a shared routed-expert
  RAM tier (`--moe-expert-cache-mib`, automatic by default), dense weights on the GPU with
  `--device auto|gpu`, `minimax-m2` two-stage
  pre-tokenizer with NFC normalization, MiniMax chat-template compatibility
  (tojson/Python string methods/OpenAI tool-call argument normalization),
  `<mm:think>`/`</mm:think>` thinking parser and MiniMax XML tool-call parsing (streaming).
  Multimodal image input is implemented through the `minimax_m3` vision tower loaded from a
  `--mmproj`/`LOKI_MMPROJ` sidecar (`--image`, OpenAI `image_url`/`input_image`, Anthropic image
  blocks; CPU-first, PNG/JPEG, bounded 12 GB-safe limits, core/projector parity tested against
  the transformers reference; see [`docs/VISION.md`](docs/VISION.md)). DSpark drafting,
  GPU/hybrid, paged KV, slot snapshots, int8 KV, speculative decoding, video input and other
  vision towers are deferred and rejected with clear errors;
  see [`docs/MINIMAX_M3_CPU.md`](docs/MINIMAX_M3_CPU.md).
- **`mimo2` (hybrid sliding-window/full-attention MoE) CPU + GPU/hybrid backend:** strict validation of 22
  `mimo2.*` geometry/schedule keys, tokenizer metadata and the derived 508-tensor inventory
  including checked full-file byte-range bounds (51 blocks: 48 text layers + 3 validated,
  non-executed NextN/MTP blocks; 9 full-attention layers with 4 KV heads + 39 main sliding-window
  layers with 8 KV heads and attention sinks; 64 query heads, 192/128 QK/V head dims, partial
  RoPE on 64 dims with theta 1e7 full / 1e4 sliding, fused QKV projection, sliding window 128
  previous tokens = 129-position span, value scale 0.707, dense SwiGLU on block 0 and 256-expert
  top-8 sigmoid+bias MoE on blocks 1..47 with Q3_K/Q4_K/Q5_K experts), `qwen2` pre-tokenizer and
  minijinja chat rendering with a Python-compatible `tojson(ensure_ascii=False)` filter (golden
  France/thinking-off/tools/assistant-history renders and token ids), f32 KV with full-attention
  caches + 129-row sliding rings reported as `f32` KV, and NextN warning on load. The GPU/hybrid
  backend (`--device gpu|auto`, `--gpu-layers all|auto|N|0`, `--vram-budget-mib`,
  `--moe-expert-cache-mib`, `--host-expert-cache-mib`, `--mimo2-prefill-chunk`, `--moe-expert-format auto|raw`,
  `--moe-fast-path auto|off`) runs embeddings, fused QKV, partial RoPE, full/SWA GQA attention
  with sinks, dense SwiGLU FFN, router matvec + GPU top-8 selection, output head and routed raw
  Q3_K/Q4_K/Q5_K experts in wgpu/WGSL, with a sharded VRAM expert cache + a host-RAM
  expert tier that the CPU evaluates (default: available RAM minus a reserve), batched chunked prompt prefill (16-token default chunks, batched projections/
  attention/dense FFN and grouped raw-expert waves), fused RoPE+KV store, and a prefix-hybrid
  mode where the first N layers run on the GPU and the CPU tail finishes the model;
  `ModelInfo.mimo2_gpu` reports the layout, host-cache and effective `prefill_chunk` honestly
  (`gpu (mimo2, ...)` / `hybrid (mimo2, ...)`). The CPU path
  (`--device cpu` / `--gpu-layers 0`) is unchanged. CPU speculative decoding (prompt-lookup /
  draft GGUF) is supported; GPU/hybrid backends fall back to standard decode. NextN/MTP
  execution, paged KV, snapshots, int8 KV, packed expert formats, vision/audio input and Hugging
  Face/SafeTensors conversion are deferred and rejected with clear errors; see
  [`docs/MIMO2_CPU.md`](docs/MIMO2_CPU.md), [`docs/MIMO2_GPU.md`](docs/MIMO2_GPU.md) and
  [`docs/SPECULATION.md`](docs/SPECULATION.md).
- **DeepSeek-V4.1-Flash-1214 (`deepseek_v41`) CPU + wgpu hybrid GPU backends:** two-container legacy v3 loading
  (main 40-layer text model + DSpark + ignored vision, and the ~103 GiB Engram table companion),
  zero-copy virtual GGUF with 1039 tensors and 0 bytes materialized, strict geometry/schedule/
  Engram-hash validation, per-token identity-reset mHC 4-stream Sinkhorn blocks, sparse compressed
  attention with a two-level indexer/candidate-block prefilter and attention sinks, 384-expert
  top-6 + shared MoE with sqrt-softplus routing and SwiGLU clamps, Engram n-gram lookups at
  layers 1/14 with an exact-budget hot-row cache seeded from the companion `NFNGHOT1` profile
  (ambiguity/digest-enforcing companion resolution; `--no-engram` skips it entirely), shared
  multi-regex DeepSeek pre-tokenizer, generic minijinja chat rendering with method-callback
  `.items()` support (no template rewrite) and chat-gated `ThinkParser` initial reasoning.
  The explicit wgpu hybrid backend (`--device gpu|auto`, `--gpu-layers all|auto`) runs the full
  text forward on the GPU with dense raw/F32 GEMVs, mHC, norms/RoPE, FP8/FP4 quant-dequant,
  compressors, indexer scoring, sparse attention with sinks, raw `IQ1_M`/`IQ2_XXS`/`IQ2_XS`
  routed expert kernels, shared expert, Engram projection/gate and output head; router/indexer
  candidate-topk selection run on the host from compact readbacks, the Engram table is gathered
  on the host and routed experts are evaluated by the CPU from a host-RAM tier or on the GPU from a
  VRAM cache; measured decode 7.5–9.1 tok/s ([`docs/DECODE_PERFORMANCE.md`](docs/DECODE_PERFORMANCE.md))
  vs ~0.63 tok/s on the CPU path, which is unchanged.
  The Engram companion requirement, DSpark execution, vision, speculative decoding on the GPU, paged KV,
  snapshots, int8 KV, persistent caches, partial layer offload, batched dense prefill/expert
  grouping and `loki convert` remain deferred and rejected/recorded
  cleanly; see [`docs/DEEPSEEK_V41_CPU.md`](docs/DEEPSEEK_V41_CPU.md) and
  [`docs/DEEPSEEK_V41_GPU.md`](docs/DEEPSEEK_V41_GPU.md).
- **GLM-5.3-Flash (`glm5-next`) CPU + wgpu hybrid GPU backend:** loads split (or single-file) GGUF shard sets with
  strict validation of the 41 `glm5-next.*` geometry keys and 12 tokenizer keys (reference
  46-block checkpoint: hidden 4,096, vocab 154,880, context 1,048,576; text-only 45-block
  conversions with `nextn_predict_layers = 0` are accepted; unknown `glm5-next.*` keys rejected)
  and the exact **1,412-tensor** inventory (1,383 without the validated-but-skipped NextN/MTP
  block 45, reported in `warnings`). 45 text layers: 34 KDA linear-attention layers (64 heads x
  128, causal depthwise conv kernel 4, bounded forget gate, delta-rule state) + 11 NoPE MLA/DSA
  layers at 3, 7, ..., 43 (q-LoRA 1,536, 512-dim latent cache, absorbed attention, 32-head x 128
  indexer with 4-token key pools, 2,048-token / 512-group budget and always-selected unfinished
  tail), 4-stream mHC hyper-connections (20-pass Sinkhorn mixing), dense leading MLP layers 0-2
  and 288-expert top-8 sigmoid MoE (+1 shared expert, normalized weights scaled by 2.5, clamped
  SwiGLU) for layers 3-44; F32/Q8_0/Q3_K/Q4_K/Q6_K/IQ3_XXS/IQ4_XS weights, `glm4` pre-tokenizer,
  native chat-template rendering (reasoning effort, `clear_thinking`, tools, tool-call history
  sorting), thinking-aware streaming parser and stop tokens 154820/154827/154829. Per-slot f32
  KDA recurrent + latent/indexer state is reported as `f32` KV (`KvCacheType::F32` from
  `kv_type()`, `loki info` adds a `glm5_next` summary). Real-weight parity probes against
  PyTorch/transformers pinned in [`docs/GLM5_NEXT_CPU.md`](docs/GLM5_NEXT_CPU.md) cover mHC, KDA,
  MLA absorption, sparse indexer selection, MoE routing/experts, dense MLP, final norm and head
  (max abs delta 8.6e-6; top-20 identical). The wgpu/WGSL GPU backend runs all dense
  projections, mHC/KDA/MLA/indexer/MoE compute and per-slot state on the GPU (raw
  `Q8_0`/`F32`/`Q3_K`/`Q4_K`/`Q6_K`/`IQ3_XXS`/`IQ4_XS` kernels; full GPU `--gpu-layers all` or
  prefix-hybrid `--gpu-layers N` with the CPU tail), keeps routed experts in a
  host-RAM tier evaluated by the CPU and the most used ones in VRAM
  (`--vram-budget-mib`, `--moe-expert-cache-mib`, `--host-expert-cache-mib` /
  `--moe-host-cache-mib`), reports layout in `ModelInfo.glm5_next.gpu`, and matches CPU greedy
  tokens top-3/logprob on the real checkpoint; it is bandwidth/expert-streaming-bound rather
  than a full-GPU claim (see [`docs/GLM5_GPU.md`](docs/GLM5_GPU.md)). CPU speculative decoding
  (prompt-lookup / draft GGUF) is supported; the GPU/hybrid runner falls back to standard
  decode. MTP/NextN block 45 execution/drafting, paged KV, snapshots, int8 KV, packed GPU weight
  formats, GPU+disk expert packs and multimodal inputs remain deferred and rejected with clear
  errors. See [`docs/SPECULATION.md`](docs/SPECULATION.md).

### Serving & structured output
- **OpenAI:** `/v1/chat/completions`, `/v1/completions`, `/v1/models` (+ streaming SSE, tools,
  **JSON object and JSON Schema** constrained decoding via `response_format`, **`logprobs`** /
  `top_logprobs`, and **`logit_bias`**).
- **Anthropic:** `/v1/messages` and `/v1/messages/count_tokens` (thinking blocks, tool use, SSE).
- **Local-inference API:** `/completion`, `/tokenize`, `/detokenize`, `/apply-template`, `/props`, `/metrics`,
  `/slots`, `/health`, `/stats`.
- **Concurrency:** 6 slots by default, per-slot prefix prompt cache, per-slot KV persistence
  (`--prompt-cache-dir`), manual slot snapshot API (`POST /slots/{id}?action=save|restore|erase`
  with `--slot-save-path`), atomic `LOKI-KV1` snapshots with fingerprint/checksum validation.
  Autosave runs on a background worker off the request path (eventual persistence:
  `Engine::flush_persistence()` waits for queued snapshots; a draining slot reports
  `is_processing` until its snapshot finishes, while save/restore/erase coordinate with pending
  autosaves—manual save waits for the autosave, restore/erase supersede it, and a woken waiter can
  still get `409 slot_busy` if another request claims the slot first; the request-path latency win
  applies to multi-slot/idle-slot workloads).
- **Streaming, cancellation, stop strings/IDs**, deterministic greedy sampling, and a full
  sampling stack (temperature, top-k/p, min-p, penalties, seeds).

### Storage, memory & offload
- **`loki-io`** — dependency-free pure-Rust block I/O engine: 4 KiB-aligned `AlignedFile` with
  `FILE_FLAG_NO_BUFFERING` and a per-caller handle pool; two-stage batched wave I/O with
  per-request statuses and replay; and a **native Windows IOCP/overlapped backend**
  (`OverlappedFile`/`OverlappedLink`) for multi-block page I/O, with a synchronous fallback on
  other platforms or setup failure.
- **Paged GPU KV cache with a disk tier** (`--kv-page-dir`, `--kv-pool-mib`, `--kv-page-kib`):
  resident-slot mode (one submit per step) and layer-streamed mode when a single context exceeds
  the GPU pool. Host-authoritative LRU page manager, 4 KiB-aligned container file, multi-block
  page transfers, canonical `LOKI-KV1` snapshot compatibility. The disk container engine is
  selected by `LOKI_KV_PAGE_IO=auto` (default: 4 KiB pages keep the single-block `IoLink` worker
  pipeline; 16/64 KiB pages use one multi-block `OverlappedFile` request per page, with all pages
  of a batch submitted together; synchronous fallback on non-Windows or setup failure; explicit
  `iolink`/`iocp`/`overlapped`/`sync`/`sync_fallback`; invalid values are rejected), and `/props`
  `kv_paging.io_engine` reports `iolink`, `iocp`, or `sync-multiblock`. Write-heavy 16 KiB
  workloads can force `iolink` (Auto-IOCP 16 KiB writes: 1,236 → 819 MiB/s; reads 943 → 2,042 MiB/s).
- **ssd/HDD-friendly**: multi-megabyte aligned transfers reach **13.7 GiB/s** on the test machine's
  2 TB Kingston Gen5 NVMe; `loki-io` benchmarks and comparisons live in
  [`docs/STORAGE_KINGSTON_GEN5.md`](docs/STORAGE_KINGSTON_GEN5.md) and
  [`crates/loki-io/README.md`](crates/loki-io/README.md).

### Native storage & caching
LOKI's storage/caching stack is implemented for **Windows + Rust + wgpu** without kernel drivers,
raw physical-drive takeover, or GPU doorbells. Windows memory, NVMe, and GPU drivers are used
normally and are never replaced. See [`docs/NATIVE_IO.md`](docs/NATIVE_IO.md) and
[`docs/PAGED_KV.md`](docs/PAGED_KV.md).

</details>

## Performance

### Speed targets & roofline (this hardware class)

| Workload class | Target | Current reality on this machine |
|---|---:|---|
| Dense **≤2B**, fully VRAM-resident | **300+ tok/s** | **Achieved on RTX 4080:** SmolLM2-135M **~690–850**, Qwen2.5-0.5B **~385–450**, Qwen3-0.6B **~325–370 tok/s** (64-token decode, `f16`; `q8_0` up to ~715) |
| Dense **7–14B** | 300+ tok/s | Raw single-stream memory-bandwidth ceiling is below 300 tok/s on a 16 GB RTX 4080 at 4-bit; needs speculative/MTP drafting, lower-bit weights, or multi-token weight reuse |
| Dense **30–70B** (e.g. `muse-glimmer` 30B) | 300+ tok/s | Not physically plausible on this card (~10–60 tok/s memory-bandwidth ceiling). `muse-glimmer` hybrid measured **~11.8–14.7 tok/s** decode across 50/52 GPU layers (15.2 GB weights/token) |
| MoE **≤70B**, tiny active set (~1–3B) | 300+ tok/s stretch | `qwen4exp` hybrid with next-token prediction: **159–226 tok/s** decode depending on the text, 128–136 without it. 3.2 GB of weights per token bound decode without speculation at ~225 tok/s on this card |
| MoE **>70B** local | **150-200 tok/s** stretch | Aspirational: requires active-parameter reduction/adaptive compute + speculative batching + full-stack cache/prefetch tiers. Current: `deepseek_v41` GPU warm **~3.5-4.8 tok/s** decode; `mimo2` GPU ~1-1.8 tok/s warm loop; `glm5-next` CPU ~0.7-1.4 s/forward (GPU ~0.74-1.18 tok/s warm decode); `minimaxm31_sakura` CPU ~1.2 tok/s warm decode |
| Trillion-scale / 1.5 TB+ MoE (100B+ active) | 150–200 tok/s | Not local on this workstation: total weights exceed free disk, and active bytes/token cap a single Gen5 NVMe stream below 0.3 tok/s — multi-drive/multi-GPU cluster or API is the practical route |

These are engineering targets, not claims: RTX 4080 ~600 GB/s effective VRAM bandwidth, DDR5 ~55 GB/s
effective host bandwidth, Gen5 NVMe 13.7 GiB/s sequential. Roofline math and per-model measured
ranges live in [`docs/DENSE_GPU_SPEED.md`](docs/DENSE_GPU_SPEED.md),
[`docs/RESEARCH_TRILLION_SCALE.md`](docs/RESEARCH_TRILLION_SCALE.md), and the model GPU documents.

### Recorded measurements

Measured on the development machine (Windows 11, Ryzen 9 7950X, 96 GiB DDR5, RTX 4080 16 GB
Vulkan, Kingston Gen5 NVMe). Shared desktop; decode throughput varies with clocks, prompt,
context, and host load. Full tables and methodology are in [`docs/`](docs/).

| Workload | Result | Notes |
|---|---:|---|
| Current single-stream decode, default settings (2026-12-23) | SmolLM2 **661** · Qwen3-0.6B **330** · Qwen2.5-0.5B **364–411** · Qwen4-35B-A3B **159–226** (next-token prediction; 128–136 without) · Muse-Glimmer 30B **34.8** · DeepSeek-V4.1-Flash **7.5–9.1** · GLM-5.3-Flash **4.5–8.3** · MiMo-V2.6-Flash **7.2–8.1** · MiniMax-M3.1-Flash **5.0–5.8** tok/s | before/after comparison, method and bandwidth bounds in [`docs/DECODE_PERFORMANCE.md`](docs/DECODE_PERFORMANCE.md); the model rows below are older recorded runs |
| SmolLM2-135M Q4_K_M, GPU `f16`, 64-token decode | **~690–850 tok/s** | paired median 692 (was ~216); `q8_0` ~715; details in [`docs/DENSE_GPU_SPEED.md`](docs/DENSE_GPU_SPEED.md) |
| Qwen2.5-0.5B Q4_K_M, GPU `f16`, 64-token decode | **~385–450 tok/s** | paired median 385.5 (was ~189); `q8_0` ~478–514; 128-token ~420; details in [`docs/DENSE_GPU_SPEED.md`](docs/DENSE_GPU_SPEED.md) |
| Qwen3-0.6B Q4_K_M, GPU `f16`, 64-token decode | **~325–352 tok/s** | paired median 325 (was ~146); `q8_0` ~437; 128-token ~342; details in [`docs/DENSE_GPU_SPEED.md`](docs/DENSE_GPU_SPEED.md) |
| 6 concurrent requests, Qwen2.5 GPU `f16` | **~880–930 tok/s aggregate** (~3.15× single-stream baseline) | recorded before dense-solo speedups; continuous multi-slot batching (`md_*` path unchanged); responses identical to baseline |
| Speculative decoding, repeat-heavy greedy prompt | **~405–423 tok/s** (1.83–1.89×; K=8 **~490**) | recorded before dense-solo speedups; `--speculative prompt|auto|draft`, default off |
| Qwen2.5-0.5B CPU decode | **~87 → 107 tok/s** (AVX-512 auto vs baseline) | AVX2 fallback ~86 tok/s; bit-identical greedy outputs |
| CPU MoE (synthetic Q4_K fixture) | **3.65× prefill / 2.69× decode** vs per-token baseline | bit-exact; synthetic fixture |
| GPU MoE fast path (synthetic complete cache) | **1559 tok/s** (tiny, 1.34×) · **686 tok/s** (mid, 1.46×) | prefill 1.58×, multi-slot 1.69–1.75×; device-routed single-submit; synthetic |
| GPU MoE pinned partial fast path (synthetic mid, 50% cache) | prefill **30.70 vs 39.02 ms** · decode wall **83.88 vs 85.05 ms** | Auto vs Off, identical tokens; pure decode 303 vs 325 tok/s (remaining-legacy tradeoff); synthetic |
| Paged KV streamed mode (Qwen2.5 GPU, 64 tok) | **10.65 → 8.35 ms/token** (+27.5%) | Gen5 multi-block container (Auto: 64 KiB pages → `OverlappedFile`) |
| Paged KV 4 KiB pages (Auto → `IoLink`) | **957 / 1,136 MiB/s** container read/write | restores single-block pipeline (vs 523 / 178 MiB/s multi-block-only) |
| Gen5 NVMe (64 KiB paged I/O) | **up to 5.9×** over the 4 KiB wave baseline | 1 MiB × 4-thread sequential read **13.7 GiB/s** |
| Qwen4-35B-A3B (`qwen4exp`) CPU, 40 layers, 64-token greedy | **~8.8 tok/s decode · ~7.0 tok/s prefill** (warm OS cache; cold first touch ~1 tok/s) | single slot, f32 state, sequential prefill; MTP deferred; details in [`docs/QWEN4EXP_CPU.md`](docs/QWEN4EXP_CPU.md) |
| Qwen4-35B-A3B (`qwen4exp`) **wgpu hybrid GPU** (RTX 4080 16 GB, 40 layers), single-session before/after | France warm cache: prefill **~58 tok/s** (597-600 ms, ~32% faster than baseline 874-890 ms), decode **~37 tok/s** (26.6-27.0 ms vs 28.5-30.0 ms baseline); Eiffel 16-token decode **~20.6 tok/s** uncontended (one contended 14.3 tok/s; overlapping/unchanged, miss/upload-bound); France cold cache prefill ~11 tok/s (~10% faster) | dense 2.89 GiB + 8.00 GiB exact expert cache (3731 slots) + 147 MB batched-prefill expert buffer in VRAM, 19.08 GiB routed experts host mmap, 14.08 GB PLE table host RAM; GPU routing/indexer selection with compact index readback; output tokens identical to CPU (16/16); GPU only, no full-GPU claim; run range and shared-GPU caveat in [`docs/QWEN4EXP_GPU.md`](docs/QWEN4EXP_GPU.md) |
| Muse-Glimmer 1.5 30B (`muse-glimmer`) CPU, ctx 512, release | **Chat 166-token prompt + 8 greedy: 63.94 s first run, 2.89 s cached rerun (3.17 tok/s decode stat) · Raw 15-token prompt: 5.89 s prefill / 1.85 s decode (3.78 tok/s), output `Paris`** | single slot, f32 KV, sequential prefill; raw CLI output (serve parses ATEM); synthetic HF oracle parity ≤1.8e-6; see [`docs/MUSE_GLIMMER_CPU.md`](docs/MUSE_GLIMMER_CPU.md) |
| Muse-Glimmer 1.5 30B (`muse-glimmer`) **wgpu hybrid GPU**, RTX 4080 16 GB, ctx 512, release (single runs, shared machine) | Default 14,336 MiB: **50/52 GPU layers** (12.65 GiB weights, 50 MiB KV/slot), load 8.8-18.1 s (latest 12.85 s); raw France first run prompt **1.14-3.78 s (2.7-13.1 tok/s)** / decode **0.568-0.595 s (11.8-12.3 tok/s)**, warm cached decode 7.8-12.7 tok/s; 166-token chat prompt **9.44-10.22 s (16.2-17.6 tok/s)** / decode 12.8-14.7 tok/s; `--vram-budget-mib 12288`: **42/52 layers**, ~8.3-9.4 tok/s decode | identical greedy tokens to CPU (`Paris`, chat golden); 2-layer CPU tail + final norm/head; sequential prefill (no batched GEMM); CPU baseline 1.5-3.7 tok/s in same runs; full coverage, roofline and single-run caveats in [`docs/MUSE_GLIMMER_GPU.md`](docs/MUSE_GLIMMER_GPU.md) |
| GLM-5.3-Flash (`glm5-next`) CPU, 45 layers, 137.4 GiB split Q3_K_XL | load **0.26-0.28 s**; raw 1-token prompt forward **6.3-7.3 s** warm (23.8 s one diagnostic); 17-token chat prefill **53.4 s** (3.1 s/token avg), following warm forward ~**0.7-1.4 s**; 19-token R1 chat prompt **81.9 s** cold / **36.3 s** warm prefill and 24-token France prompt **18.4 s** warm (4-token reasoning prefix `The user is asking`) | single slot, f32 recurrent/latent state, sequential prefill, demand-paged split GGUF shards; MTP deferred; raw `Hi` predicts `[gMASK]` while chat prompts generate `The user is asking`; real-weight parity and single-run measurements in [`docs/GLM5_NEXT_CPU.md`](docs/GLM5_NEXT_CPU.md) |
| GLM-5.3-Flash (`glm5-next`) wgpu GPU/hybrid, RTX 4080 16 GB, 45/45 GPU layers, ctx 64, 2 GiB host cache | load **9.7-15.8 s**; raw `Hi` **4.5-7.5 s** (CPU same-session **2.2-7.3 s**); 19-token R1 chat prompt cold **38.7-77.6 s** prefill / warm **21.2-42.9 s** prefill; 4-token decode **0.74-1.18 tok/s warm** (**0.57-0.77 tok/s cold**), prefix `The user is asking`; CPU same-session R1 warm prefill 15.0 s + 4-token decode 1.91 s (2.10 tok/s) | sparse-prefix hybrid design: dense 8.82 GiB + aux 15.4 MiB + bounded VRAM expert LRU (195 slots/2.87 GiB) in VRAM, 147.5 GB routed experts streamed from host mmap/host-RAM LRU (135 slots/1.99 GiB at the tested 2 GiB host cache) via parallel staging; GPU routing with top-8 index readback per MoE layer; synthetic quantized GPU/hybrid parity max abs 5.6e-5 and kernel units; exact-size uniform-arena reservations + error scopes did not reach the 3-10 tok/s target — expert-streaming/PCIe-bound at tested cache budget and slower than the CPU page-cache path, not a full-GPU resident claim; details and tuning in [`docs/GLM5_GPU.md`](docs/GLM5_GPU.md) |
| `minimaxm31_sakura` (MiniMax-M3.1-Flash) Q3_K_M split (203.5 GB), CPU, 5-token prompt + greedy decode | **13.7 s warm / 60.1 s cold-ish** total; decode **~1.2 tok/s warm (~0.36 tok/s cold-ish)** from 7.7 s/48.9 s prompt | single slot, f16 K/V, raw expert cache disabled (`--moe-expert-cache-mib 0`); ~13.3 GB active reads/token, 203.5 GB disk-bound; first 3 greedy tokens ` a ___ of` match pinned reference runtime; details in [`docs/MINIMAX_M3_CPU.md`](docs/MINIMAX_M3_CPU.md) |
| MiMo-V2.6-Flash (`mimo2`) 151.6 GB Q3_K_M, RTX 4080 16 GB, 48 GPU layers, ctx 128 | **previous-pass real measurement (checkpoint externally removed before pass 2; not re-measured):** load **3.3-9.5 s**; 21-token chat prompt prefill **15.5-19.8 s warm** (1.1-1.4 tok/s; 33-44 s first-touch); decode **~1.0 tok/s** CLI-reported with `--ignore-eos --max-tokens 5` (warm loop **0.55-0.95 s/token**); CPU baseline recorded **136.9 s cold prefill (~0.15 tok/s) / ~0.2 tok/s** | pass 1: sharded VRAM LRU expert cache (388 slots / 4801 MiB default) + host mmap parallel staging; 48/48 layers GPU, `--gpu-layers auto` and hybrid `--gpu-layers 47` returned `Paris`; synthetic parity 2.68e-7/4.47e-8, real single-token GPU-vs-CPU cosine 0.9999999995. **Pass 2 (batched 16-token prefill, GPU router selection, fused RoPE+KV, explicit default-32 GiB host-RAM expert cache + threaded prefetch):** synthetic 32-token microbench **release test binary sequential 14.45 ms (2,215 tok/s) vs batched-16 1.95 ms (16,430 tok/s), 7.42x** (debug test binary 7.6-8.1x; max logit diff 1.49e-8), batched parity vs sequential/CPU 1.49e-8/2.98e-8, F32-dense batch 7.45e-9, host cache and cache-disabled outputs bit-identical; real-model timing could not be re-run without the absent checkpoint; details in [`docs/MIMO2_GPU.md`](docs/MIMO2_GPU.md) |

Synthetic fixtures are labeled as such: no real MoE checkpoints were on disk when those numbers
were recorded. See [`docs/MOE_GPU.md`](docs/MOE_GPU.md), [`docs/MOE_CPU.md`](docs/MOE_CPU.md),
[`docs/CPU_AVX512.md`](docs/CPU_AVX512.md), [`docs/DENSE_GPU_SPEED.md`](docs/DENSE_GPU_SPEED.md),
[`docs/PAGED_KV.md`](docs/PAGED_KV.md), and [`docs/PORTING.md`](docs/PORTING.md) for every recorded
run and the small-model dense GPU speed roofline/target matrix.

## Quick Start

**Requirements:** Rust **1.89+** and Cargo ([MSRV note](Cargo.toml)), plus a Vulkan-capable GPU
for GPU inference (CPU works without one). No vendor GPU SDK is needed.

```powershell
git clone https://github.com/bdwithganesh/loki.git
cd loki
cargo build --release

# Catalog, download, and adapters
.\target\release\loki.exe models
.\target\release\loki.exe download qwen2.5-0.5b-instruct   # resumable; stored under .\models
.\target\release\loki.exe devices

# Raw completion (auto: GPU when available, else CPU)
.\target\release\loki.exe run qwen2.5-0.5b-instruct --prompt "The capital of France is" --max-tokens 32 --temperature 0
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --prompt "The capital of France is" --max-tokens 32 --temperature 0

# Hybrid offload, int8 KV, auto VRAM planner
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --gpu-layers 8 --kv-type int8 --prompt "The capital of France is"

# Paged GPU KV with disk tier
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --ctx-size 512 --kv-page-dir .\kv-pages --kv-pool-mib 16 --prompt "The capital of France is"

# Full-stack tiered offload (VRAM + host RAM + Gen5 NVMe expert tiers)
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --offload-mode gpu+ram --vram-budget-mib 12288 --ram-budget-mib 32768 --prompt "The capital of France is"
.\target\release\loki.exe run .\models\moe.gguf --device gpu --offload-mode cpu+gpu --moe-host-cache-mib 8192 --moe-expert-dir .\expert-store --prefetch-slots 3 --prompt "The capital of France is"

# Throughput benchmark, chat, metadata, tokenizer
.\target\release\loki.exe bench qwen2.5-0.5b-instruct --device gpu --max-tokens 64 --ctx-size 512
.\target\release\loki.exe chat smollm2-135m-instruct
.\target\release\loki.exe info qwen2.5-0.5b-instruct
.\target\release\loki.exe tokenize qwen2.5-0.5b-instruct "Hello world"

# Re-quantize to another GGML type or mixed recipe
.\target\release\loki.exe quantize qwen2.5-0.5b-instruct --to q4_k_m --fallback q5_0 --output .\models\qwen-q4km.gguf

# Inspect a model header and run a Hugging Face SafeTensors / PyTorch .bin directory directly
.\target\release\loki.exe inspect .\models\hf-model --json
.\target\release\loki.exe run .\models\hf-model --prompt "The capital of France is" --max-tokens 32 --temperature 0
.\target\release\loki.exe convert .\models\hf-model -o .\models\hf-model.gguf            # byte-identical copy
.\target\release\loki.exe convert .\models\hf-model -o .\models\hf-q8.gguf --quant q8_0
.\target\release\loki.exe inspect .\models\old.ggml      # legacy GGML / ONNX: inspect-only
.\target\release\loki.exe inspect .\models\model.onnx --json
.\target\release\loki.exe inspect .\models\qwen4.ninfer --json   # legacy v3: Qwen4 loads directly; other architectures inspect-only
.\target\release\loki.exe run .\models\qwen4.ninfer --prompt "The capital of France is" --max-tokens 32 --temperature 0
.\target\release\loki.exe convert .\models\qwen4.ninfer -o .\models\qwen4.gguf --quant copy
.\target\release\loki.exe inspect .\models\split-model-00001-of-00004.gguf --json   # split GGUF shard set
.\target\release\loki.exe run .\models\split-dir --prompt "The capital of France is" --max-tokens 32
.\target\release\loki.exe convert .\models\split-dir -o .\models\split-merged.gguf
```

Local GGUF paths (single files or split shard paths/directories), SafeTensors or PyTorch `.bin`
files, canonical Qwen4 legacy v3 `.ninfer` containers and Hugging Face model directories all work
(`loki run .\models\model.gguf ...`, `loki run .\models\split-dir ...`, `loki run .\models\hf-model ...`,
`loki run .\models\pytorch_model.bin ...` or `loki run .\models\qwen4.ninfer ...`), and
`--models-dir DIR` /
`LOKI_MODELS_DIR` changes the model directory. On Linux/macOS use `./target/release/loki`.
See [`packaging/`](packaging/) and [`docs/PACKAGING.md`](docs/PACKAGING.md) for native
installers (Windows ZIP/MSI/NSIS, Linux `.tar.gz`/`.deb`/`.rpm`, macOS `.pkg`/`.dmg` packaging
scaffolding and CI).

## Server

```bash
./target/release/loki serve qwen2.5-0.5b-instruct --port 8080 --ctx-size 2048 \
  --device auto --kv-type f16 --prompt-cache-dir ./kv-cache --max-concurrency 6

curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-0.5b-instruct","messages":[{"role":"user","content":"Explain KV caching in one sentence."}],"max_tokens":64}'
```

Also supported: SSE streaming (`"stream": true`), OpenAI `/v1/completions`, Anthropic
`/v1/messages`, `/completion`, `response_format` (`json_object` / JSON Schema subset), tool calls,
`logprobs` / `logit_bias`, `/slots` management, `/props`, `/metrics`, `/health`, optional
`--api-key`. Key serve flags:

```text
--device auto|cpu|gpu       --gpu-weights f16|f32|q8_0     --gpu-layers N|auto
--kv-type f16|int8          --vram-budget-mib MIB
--speculative default|off|mtp|auto|prompt|draft   --draft-model PATH|ID   --draft-max N
--prompt-cache-dir DIR      --slot-save-path DIR
--kv-page-dir DIR           --kv-pool-mib MIB              --kv-page-kib KIB
--moe-expert-cache-mib MIB  --host-expert-cache-mib MIB
--offload-mode auto|cpu|gpu|gpu+ram|cpu+gpu|gpu+disk|cpu+disk
--ram-budget-mib MIB        --moe-host-cache-mib MIB
--moe-expert-dir DIR        --prefetch-slots N
--low-memory
--mimo2-prefill-chunk N     --moe-expert-format auto|raw|f16|f32|q8_0
--moe-fast-path auto|off    --max-materialize-mib MIB
--max-concurrency N         --api-key SECRET
```

Full endpoint/flag/status-code reference: [`docs/REFERENCE.md`](docs/REFERENCE.md).

## Full-Stack Offloading

LOKI treats VRAM, host RAM, and the Gen5 NVMe drive as one tiered memory hierarchy instead of
forcing a model to fit one device.

| `--offload-mode` | Execution / placement |
|---|---|
| `auto` | Roofline-aware planner picks a valid placement from geometry and budgets |
| `cpu` | AVX-512/AVX2/scalar CPU weights and compute |
| `gpu` | Full-GPU path when weights/state fit the VRAM budget |
| `gpu+ram` | GPU-resident weights plus explicit host-RAM tier: MoE expert LRU (full-GPU or hybrid prefix) and dense host weight LRU with budget accounting |
| `cpu+gpu` | GPU prefix/suffix layers with the remaining layers on the CPU (shared host/disk expert tier for MoE) |
| `gpu+disk` | GPU compute with paged-KV disk tier (dense) or NVMe MoE expert streaming through the overlapped prefetch ring into GPU expert slots (hot pool in leftover VRAM, optional host LRU) |
| `cpu+disk` | CPU compute with mmap and NVMe-backed expert pack streaming (dense explicit host LRU when budgeted) |

**Building blocks**

- **`offload.rs`** — `OffloadMode`, `OffloadPolicy`, `TierGeometry`/`TierPlan`, active-byte route
  split (VRAM / RAM / stream + PCIe), GPU-format-aware residency checks, roofline estimates, and
  `TierPlan.executed` reconciliation from the actual loaded backend. Reported in
  `ModelInfo.offload`, `loki info`, and serve `/props.offload`.
- **`host_cache.rs`** — fallible byte-budgeted host-RAM LRU tier with shared `Arc` entries,
  bypass/eviction stats, thread-safe `get_or_load`, and 4 KiB-aligned staging slabs.
- **`dense_tier.rs`** — explicit bounded host-RAM LRU for dense weight tensors (fallible exact-byte
  copies, shared across slots, oversize bypass without copy, prefetch API) wired into dense
  decode/prefill/output-head matvecs for `gpu+ram`/`cpu+disk` budgets; `/props.dense_tier` reports
  counters.
- **`ram_budget.rs`** — physical-RAM detection (Windows/Linux/macOS), RAM-aware automatic host
  budgets (`RAM/8` normal, `RAM/16` `--low-memory`, capped 16 GiB / 2 GiB; 1536 / 768 MiB on 12 GB),
  explicit-budget safety caps (50% / 25% of RAM) and a process-wide `GlobalHostBudget` claim
  coordinator with RAII release on engine drop.
- **`disk_stream.rs`** — block-aligned NVMe `RecordStore` over `loki-io::OverlappedFile`
  (IOCP/unbuffered where available) and a bounded 2–4-slot `PrefetchRing` worker with batched
  overlapped reads, FIFO delivery, cancellation/shutdown, and bounded staging bytes.
- **`expert_tier.rs`** — shared `Arc<ExpertTier>` for standard MoE routed experts: host-RAM LRU,
  on-disk `loki-experts.lokipack` v2 (built on first use; carries model source identity, per-tensor
  quant types, and payload checksum; stale/foreign/corrupt packs are rejected), and mmap fallback.
  Wired into CPU single-token/grouped batch, hybrid CPU prefixes and the standard GPU MoE engine
  (`gpu+disk` streaming, full-GPU host cache, deferred first-use pack build) with bit-identical
  tokens vs the mmap CPU/GPU paths.
- **Per-architecture tiers** — dedicated GPU/hybrid backends add their own caches and planners:
  `qwen4exp` VRAM expert LRU + 8-token batched prefill; `mimo2` sharded VRAM expert LRU + explicit
  host-RAM expert cache/read-ahead + prefix hybrid; `muse-glimmer` prefix-hybrid planner (50/52
  layers on 16 GB); `deepseek_v41` host-RAM expert LRU + positioned Engram reads. `--device`,
  `--gpu-layers`, `--vram-budget-mib`, `--moe-expert-cache-mib`, `--host-expert-cache-mib`
  (MiMo2/DeepSeek GPU), `--moe-host-cache-mib` (standard MoE tier), `--moe-expert-dir`, and
  `--prefetch-slots` are validated per architecture and deferred combinations fail with clear
  `EngineError`s.

**Measured snapshot (honest):** dense GPU decode reaches 300+ tok/s on small VRAM-resident models
(see [Performance](#performance)); the synthetic MoE `offload_bench` shows disk+host-cache reads
recovering warm-mmap-class throughput on tiny fixtures (NVMe no-cache ~250–284 tok/s → ~2,500–4,700
tok/s with a 32 MiB host cache) and durable gains on larger working sets (mid fixture with 512 MiB
host cache: disk-only ~56–68 tok/s → disk+host ~330–508 tok/s warm vs ~435–526 tok/s mmap), and now
also measures GPU+disk MoE expert streaming versus the full-GPU mmap baseline and the
`--low-memory` automatic host-cache default (fresh measured tables in
[`docs/OFFLOADING.md`](docs/OFFLOADING.md)). Shared machine variance is documented; the host tier
adds copy overhead over warm mmap for tiny fixtures. Remaining limits: GPU+disk MoE streaming
covers the standard llama-family MoE GPU engine; expert pack first-use build/validation is
synchronous (deferred until first disk use on GPU paths) and standard tensor naming only; dense
host tiering is an explicit lazy LRU with no background overlapped dense prefetch worker or
hardware pinning; global host-RAM coordination is in-process across loaded engines. Full design,
flags, RAM-aware budgets, minimum-memory table, benchmarks, and limits:
[`docs/OFFLOADING.md`](docs/OFFLOADING.md).

## Architecture

```mermaid
flowchart LR
    U["CLI / HTTP clients"] --> CLI["loki CLI"]
    CLI --> S["loki-serve · OpenAI · Anthropic · local endpoints"]
    S --> E["loki-engine · slots · batching · KV · sampler · grammar · speculative"]
    F["loki-formats · GGUF / SafeTensors / PyTorch / legacy v3"] --> E
    E --> C["CPU kernels · AVX-512 / AVX2 / scalar"]
    E --> G["GPU kernels · wgpu + WGSL"]
    E --> M["MoE runtime · raw expert kernels · expert caches"]
    E --> T["Tiering · offload planner · host RAM LRU · NVMe prefetch ring"]
    E --> K["KV cache · f16/int8 · paged disk tier"]
    K --> IO["loki-io · 4 KiB aligned · IOCP overlapped · wave batches"]
    M --> IO
    T --> IO
    T --> R[("Host RAM")]
    IO --> D[("Gen5 NVMe / model containers")]
```

| Crate | Role |
|---|---|
| `loki-gguf` | GGUF parser/builder, split GGUF multi-shard discovery/mmap backing, virtual GGUF backing, streaming writer, 34 GGML quantization encode/decode/dot kernels (AVX-512, AVX2, scalar) |
| `loki-formats` | format detection/inspection, split GGUF inspect/merge, SafeTensors + PyTorch `.bin` readers (single/sharded/HF dir; ZIP/ZIP64 + restricted pickle + pure-Rust `flate2`), legacy v3 `.ninfer` reader + Qwen4/DeepSeek-V4.1 virtual GGUF mapping + Engram companion, HF config/tensor/tokenizer → virtual GGUF synthesis, streaming `loki convert`, legacy GGML/ONNX inspect |
| `loki-tokenizer` | BPE (`gpt2`) and SentencePiece (`llama`) tokenizers, `qwen2`/`qwen4`/`llama4`/`glm4` pre-tokenizers, two-stage `minimax-m2` + NFC, DeepSeek-V4.1 three-stage split, streaming decoder |
| `loki-engine` | model config/validation, CPU/GPU forward pass, dedicated architecture adapters, unified tiered offload (`offload`, `host_cache`, `dense_tier`, `ram_budget`, `disk_stream`, `expert_tier`), MoE runtime, KV cache, paged KV, sampler, grammar, speculative decoding |
| `loki-io` | 4 KiB block I/O engine: aligned buffers, unbuffered files, wave batching, Windows IOCP/overlapped backend |
| `loki-registry` | model catalog + resumable Hugging Face downloader |
| `loki-serve` | HTTP server, SSE streaming, OpenAI/Anthropic/local API handlers, slot API |
| `loki-cli` | the `loki` binary |
| `loki` | facade crate re-exporting the workspace |

## Documentation

| Document | What's inside |
|---|---|
| [`docs/REFERENCE.md`](docs/REFERENCE.md) | Detailed feature, CLI, server API, and verification reference |
| [`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md) | Engine compatibility registry: architecture × backend × format × CLI/HTTP command matrix, deferred-option acceptance/rejection per adapter, `ModelInfo`/`/props` consistency, and compatibility-gate tests |
| [`docs/MODEL_FORMATS.md`](docs/MODEL_FORMATS.md) | Multi-format support matrix, split GGUF shard discovery/validation/inspect/merge, SafeTensors/PyTorch `.bin`/HF and legacy v3 `.ninfer` direct loading, virtual GGUF view, config/tensor/tokenizer mapping, `loki convert`, legacy GGML/ONNX inspect, limits, dependency/license notes |
| [`docs/SPECULATION.md`](docs/SPECULATION.md) | Lossless greedy speculative decoding for dense/MoE and dedicated adapters: prompt-lookup, draft GGUF, verification coverage, rewind/gate semantics, MTP/NextN/DSpark/DFlash2 status and roadmap, 12 GB notes, measured synthetic benchmark |
| [`docs/PORTING.md`](docs/PORTING.md) | Architecture mapping, supported features/limits, full verification history |
| [`docs/MOE_GPU.md`](docs/MOE_GPU.md) | GPU MoE routing, raw expert cache, complete + layer-pinned partial fast paths, benchmarks, limits |
| [`docs/MOE_PHASE2C_DESIGN.md`](docs/MOE_PHASE2C_DESIGN.md) | Phase 2C-1 layer-pinned partial fast path design and implementation record |
| [`docs/MOE_CPU.md`](docs/MOE_CPU.md) | CPU MoE grouped batching/fused decode, parity, benchmarks |
| [`docs/CPU_AVX512.md`](docs/CPU_AVX512.md) | AVX-512 kernels for all 34 types, auto fallback policy, microbenchmarks |
| [`docs/DECODE_PERFORMANCE.md`](docs/DECODE_PERFORMANCE.md) | Current decode speed of every local model, bandwidth bounds, expert RAM tier, reproducibility |
| [`docs/DENSE_GPU_SPEED.md`](docs/DENSE_GPU_SPEED.md) | Small-model dense GPU decode speed: single-pass + prefetch encoding, warp-per-row kernels, measured before/after numbers, roofline speed target matrix and limits |
| [`docs/PAGED_KV.md`](docs/PAGED_KV.md) | Paged/streamed GPU KV with disk tier, snapshots, metrics, limits |
| [`docs/NATIVE_IO.md`](docs/NATIVE_IO.md) | Windows IOCP/overlapped I/O, multi-block pages, affinity, benchmarks |
| [`docs/LOW_MEMORY.md`](docs/LOW_MEMORY.md) | 12 GB RAM baseline: RAM-aware default budget formulas, low-memory profile (`--low-memory`/`LOKI_LOW_MEMORY`), per-model/backend/quant tables, memory plan (`ModelInfo.memory`), safe state/convert guards and examples |
| [`docs/OFFLOADING.md`](docs/OFFLOADING.md) | Unified tiered offload: `--offload-mode` (`cpu`, `gpu`, `gpu+ram`, `cpu+gpu`, `gpu+disk`, `cpu+disk`), MoE host RAM LRU/disk pack + prefetch ring and GPU+disk expert streaming, dense host LRU, RAM-aware/`--low-memory` budgets and global coordination, roofline planner, minimum-memory table, measured dense/synthetic benchmarks, limits |
| [`docs/STORAGE_KINGSTON_GEN5.md`](docs/STORAGE_KINGSTON_GEN5.md) | Gen5 vs Gen4 NVMe measurements |
| [`docs/PACKAGING.md`](docs/PACKAGING.md) | Native installer/Packaging builds, signing, notarization |
| [`docs/RESEARCH_TRILLION_SCALE.md`](docs/RESEARCH_TRILLION_SCALE.md) | Feasibility of 150+ tok/s at trillion-parameter scale on consumer hardware |
| [`docs/QWEN4EXP_CPU.md`](docs/QWEN4EXP_CPU.md) | Qwen4-35B-A3B (`qwen4exp`) CPU backend: metadata/tensor validation, math, state, parity and measured performance |
| [`docs/QWEN4EXP_GPU.md`](docs/QWEN4EXP_GPU.md) | Qwen4-35B-A3B (`qwen4exp`) wgpu/WGSL hybrid GPU backend: coverage, VRAM/host layout, options, design, parity tests, measured speed and remaining TODOs |
| [`docs/MUSE_GLIMMER_CPU.md`](docs/MUSE_GLIMMER_CPU.md) | Muse-Glimmer 1.5 30B (`muse-glimmer`) CPU backend: geometry, tensor conventions, math, KV rings, tokenizer/chat, verification and deferred features |
| [`docs/MUSE_GLIMMER_GPU.md`](docs/MUSE_GLIMMER_GPU.md) | Muse-Glimmer 1.5 30B (`muse-glimmer`) wgpu/WGSL GPU/hybrid backend: coverage table, VRAM/planner layout, options, parity tests, measured RTX 4080 speed, roofline and remaining limits |
| [`docs/VISION.md`](docs/VISION.md) | Multimodal vision `mmproj`: MiniMax-M3 tower coverage/limits, PNG/JPEG decoding, preprocessing, embedding injection, CLI/HTTP usage and parity tests |
| [`docs/MINIMAX_M3_CPU.md`](docs/MINIMAX_M3_CPU.md) | `minimaxm31_sakura` (MiniMax-M3.1-Flash) CPU backend: split GGUF inventory, MSA/MoE math, state, expert cache, tokenizer/chat/tools, parity and measured performance |
| [`docs/MIMO2_CPU.md`](docs/MIMO2_CPU.md) | `mimo2` (hybrid sliding-window/full-attention MoE) CPU backend: metadata/tensor validation, math, state, chat/tokenizer goldens, limits |
| [`docs/MIMO2_GPU.md`](docs/MIMO2_GPU.md) | `mimo2` GPU/hybrid backend: WGSL dense/attention + raw Q3_K/Q4_K/Q5_K expert kernels, batched chunked prefill, GPU router selection, fused RoPE+KV, VRAM LRU expert cache + explicit host-RAM cache/read-ahead, option validation, parity and measured RTX 4080 performance |
| [`docs/GLM5_NEXT_CPU.md`](docs/GLM5_NEXT_CPU.md) | GLM-5.3-Flash (`glm5-next`) CPU backend: split-shard metadata/tensor validation, KDA/MLA/indexer/mHC/MoE math, state, tokenizer/chat goldens, real-weight parity and measured performance |
| [`docs/GLM5_GPU.md`](docs/GLM5_GPU.md) | GLM-5.3-Flash (`glm5-next`) wgpu/WGSL GPU + prefix-hybrid backend: coverage, VRAM/host tiering, options, kernel/state design, parity and budget tests, measured RTX 4080 speed and limits |
| [`docs/DEEPSEEK_V41_CPU.md`](docs/DEEPSEEK_V41_CPU.md) | DeepSeek-V4.1-Flash (`deepseek_v41`) CPU backend: two-container `.ninfer` + Engram companion mapping, math, tokenizer/chat goldens, state, memory/streaming, real-run validation and measured performance |
| [`docs/DEEPSEEK_V41_GPU.md`](docs/DEEPSEEK_V41_GPU.md) | DeepSeek-V4.1-Flash (`deepseek_v41`) wgpu/hybrid GPU backend: coverage table, raw/F32 WGSL dense + raw IQ expert kernels, VRAM/host-tier layout and budget, host expert LRU + positioned reads, options, parity tests, measured cold/warm RTX 4080 speed and limits |
| [`docs/ROADMAP_MODELS.md`](docs/ROADMAP_MODELS.md) | Roadmap: MoE models, installers, platform support |

## Development

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo test --workspace          # 1102 unit/integration tests and doctests passed (2 ignored helpers; real-model tests are env-gated, incl. LOKI_MUSE_GLIMMER_MODEL, the qwen4exp wgpu hybrid smoke/speed test via LOKI_QWEN4EXP_MODEL, the deepseek_v41 wgpu hybrid smoke/speed test via LOKI_DEEPSEEK_V41_MODEL/LOKI_DEEPSEEK_V41_ENGRAM, and LOKI_GLM5_MODEL); GPU tests require an adapter (RTX 4080 verified, zero GPU adapter skips), otherwise skip (174 skip lines with real-model env vars unset and --nocapture)
LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture   # verify clean GPU-skip behavior (same 1080 pass, 174 skip lines)
cargo build --release -p loki-cli
```

The compatibility gate (`crates/loki-engine/tests/compat_matrix.rs`, `crates/loki-cli/tests/compat_matrix.rs`,
`crates/loki-serve/tests/compat_matrix.rs`) verifies every adapter's inspect/option-validation/CLI/HTTP consistency
using tiny synthetic fixtures (see [docs/COMPATIBILITY.md](COMPATIBILITY.md)).
GPU tests run on the real adapter when available and print skip messages when none is present.
`LOKI_SIMD=avx512|avx2|scalar` can override the CPU backend for testing/benchmarking.

## Roadmap & Honest Limits

- **Verified vs scaffolded:** Windows 11 + Vulkan is verified end-to-end. Linux/macOS have
  portability fallbacks and packaging scripts/CI, but native installers on those OSes have not
  been built/tested here yet.
- **Speed targets & full-stack execution:** current targets are **300+ tok/s for ≤70B models** and
  **150–200 tok/s for >70B models**. On this hardware, 300+ is achieved for small VRAM-resident
  dense models and is a stretch case for tiny-active MoE; dense 30–70B is physically
  bandwidth-limited well below 300, and >70B 150–200 requires active-parameter reduction/adaptive
  compute, speculative/MTP drafting, and full-stack caching. Dedicated GPU/hybrid paths currently
  cover `qwen4exp`, `mimo2`, `muse-glimmer`, `deepseek_v41`, and `glm5-next`;
  `minimaxm31_sakura` runs on CPU today and rejects GPU-only flags cleanly. Unified tiering
  (`--offload-mode`, host RAM LRU, `.lokipack` v2 expert packs, NVMe prefetch ring, `--low-memory`
  RAM-aware budgets, global multi-engine host coordinator) covers standard dense/MoE engines,
  including GPU+disk MoE expert streaming and full-GPU MoE host tiers; remaining work is bounded
  denser prefetch overlap/pinning and background/incremental pack builds. See
  [`docs/OFFLOADING.md`](docs/OFFLOADING.md),
  [`docs/DENSE_GPU_SPEED.md`](docs/DENSE_GPU_SPEED.md), and
  [`docs/RESEARCH_TRILLION_SCALE.md`](docs/RESEARCH_TRILLION_SCALE.md).
- **Models:** `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral`, `qwen4exp`
  (Qwen4-35B-A3B, CPU and wgpu hybrid GPU backends), `mimo2` (hybrid sliding-window/full-attention MoE, CPU +
  GPU/hybrid backend), `glm5-next` (GLM-5.3-Flash, CPU + wgpu hybrid GPU backend, split GGUF
  shard sets),
  `minimaxm31_sakura` (MiniMax-M3.1-Flash, CPU backend only, split GGUF shard sets),
  `deepseek_v41` (DeepSeek-V4.1-Flash from legacy v3 `.ninfer` main + Engram companion
  containers, CPU and wgpu hybrid GPU backends) and `muse-glimmer` (Muse-Glimmer 1.5 30B dense text, CPU + wgpu
  GPU/hybrid prefix backend) are supported. Additional MoE architectures need dedicated adapters; split GGUF
  checkpoints for architectures without an adapter still inspect cleanly (merged
  tensors/dtypes/bytes, shard list, `loadable: false` with a hint) and can be merged to a single
  GGUF with `loki convert`; `muse-glimmer` Hugging Face SafeTensors/PyTorch checkpoints also
  load directly and convert (multimodal vision tower skipped with a warning). Dedicated HF configs
  for `mimo2`, `glm5-next`, `minimaxm31_sakura` and `qwen4exp` inspect with `loadable: false`
  and adapter-specific hints (their tensor synthesis is deferred; GGUF/legacy-v3 paths remain
  supported); canonical
  Qwen4-35B-A3B
  legacy v3 `.ninfer` containers load directly into the `qwen4exp` backend (13.61 GiB
  materialized; use an explicit `--max-materialize-mib` where the RAM-aware default is smaller,
  or stream `loki convert`; the embedded tokenizer/chat template reproduce
  the GGUF tokenizer) and convert to GGUF with `loki convert`; other legacy v3 architectures and
  component-only tables, legacy GGML and ONNX are inspect-only — see
  [`docs/MODEL_FORMATS.md`](docs/MODEL_FORMATS.md). `loki inspect` for PyTorch `.bin` is
  metadata-only (no payload decompression/gathers); direct loading and `loki convert` charge
  PyTorch deflated storage + non-contiguous gathers against `--max-materialize-mib` before each
  allocation (default `min(16 GiB, 25% physical RAM)`, floored at 512 MiB; ~3 GiB on 12 GiB). `loki convert` casts/quants rows with F32 fallback when a row is
  not block-aligned (reported per tensor) and rejects rows whose source/target/f32 scratch exceed
  8 MiB; `copy` is byte-identical but does not fuse or reorder tensors beyond the standard
  HF→GGUF mapping. Output commits use a unique temp file and atomic replace (force) / no-replace
  hard link (without force). For
  `qwen4exp`, GPU/hybrid execution is implemented as the wgpu hybrid runner (dense weights,
  f32 state, batched dense GEMMs and batched routed-expert ranks with an LRU routed-expert
  VRAM cache on the GPU; GPU-side router/indexer selection with compact index readback, PLE
  n-gram table gather and cache staging on the CPU - see
  [`docs/QWEN4EXP_GPU.md`](docs/QWEN4EXP_GPU.md)); partial per-layer
  offload (`--gpu-layers N` with `1 <= N < 40`), paged KV, snapshots, int8 KV and vision
  remain deferred and rejected cleanly at load. For `mimo2` (GGUF-only, no
  Hugging Face conversion), GPU/hybrid execution is implemented (see
  [`docs/MIMO2_GPU.md`](docs/MIMO2_GPU.md)); CPU speculative decoding (prompt-lookup / draft
  GGUF) is supported with NextN/MTP execution, paged KV, snapshots, int8 KV, packed expert
  formats, vision/audio input and Hugging Face/SafeTensors conversion deferred and rejected
  cleanly at load. Its real-checkpoint tests are
  env-gated (`LOKI_MIMO2_MODEL`): the header-only check ran on the real header (including a
  partial download prefix) and the complete 151,608,437,152-byte file's greedy France check
  returns `Paris` (`[59604]`, stop) on both CPU and the GPU/hybrid backend, with release CLI
  `inspect`/`info`/`tokenize`/`run` verified. The recorded CPU cold run prefilled the 21-token
  prompt in 136.9 s (~0.15 tok/s, single cold correctness run); the RTX 4080 GPU/hybrid path
  measured 15.5-19.8 s warm prompt prefill (33-44 s first-touch), ~1.0 tok/s CLI decode
  (`--ignore-eos --max-tokens 5`) and 0.55-0.95 s/token in warm repeated loops on the same
  141 GiB file (not a controlled cold-cache benchmark); details and per-run labels are in
  [`docs/MIMO2_CPU.md`](docs/MIMO2_CPU.md) and
  [`docs/MIMO2_GPU.md`](docs/MIMO2_GPU.md). For `muse-glimmer`, GPU/hybrid execution is
  implemented in a wgpu/WGSL runner with raw IQ4_XS/Q5_K/Q6_K/F32 dense GEMV kernels, f32 GPU
  KV tables/rings, GQA attention, centered norms/RoPE/gate/SwiGLU and an automatic VRAM planner;
  the 16 GB RTX 4080 cannot hold all 15.2 GB of weights + KV/scratch, so the default 14,336 MiB
  budget places a 50/52-layer prefix on the GPU and finishes the 2-layer tail + final norm/head
  with the unchanged CPU kernels (hybrid), while `--vram-budget-mib 12288` selects 42/52 layers.
  Measured release runs (single runs, ctx 512): load 8.8-18.1 s (latest 12.85 s), raw France
  prompt+8 greedy first run prompt 1.14-3.78 s / decode 0.568-0.595 s (11.8-12.3 tok/s decode;
  warm cached rerun 7.8-12.7 tok/s), 166-token chat prompt 9.44-10.22 s (16.2-17.6 tok/s); exact CPU/GPU greedy
  tokens (raw France `Paris`, chat golden). Prompt prefill is token-sequential (no batched GEMM
  yet), keeping the honest
  hybrid target around ~10-17 tok/s decode on this class of card — 300+ tok/s is not physically
  plausible for dense 30B. Vision (`mmproj`), DFlash2 drafting, batched prefill, paged KV,
  snapshots, persistent prompt caches and int8/F16 KV remain deferred (serve-side ATEM output
  parsing is implemented; raw CLI output remains); coverage table/roofline in
  [`docs/MUSE_GLIMMER_GPU.md`](docs/MUSE_GLIMMER_GPU.md).
  The complete IQ4_XS artifact loaded and passed the gated inspect/tokenizer/template/greedy
  sanity tests (166-token prompt, 8-token greedy 63.94 s first run / 2.89 s cached rerun on CPU;
  see [`docs/MUSE_GLIMMER_CPU.md`](docs/MUSE_GLIMMER_CPU.md)). For `glm5-next`, the wgpu hybrid GPU
  backend is implemented (dense/state/expert compute and GPU routing on the GPU, VRAM + host-RAM
  expert LRU caches, `--gpu-layers all|auto|N`); CPU speculative decoding is supported (GPU
  falls back to standard decode), while MTP/NextN execution (block 45 validated but skipped),
  paged KV, snapshots, int8 KV, packed GPU weight formats, GPU+disk expert packs and multimodal
  inputs are deferred and rejected cleanly; real-checkpoint
  tests are env-gated (`LOKI_GLM5_MODEL` + `LOKI_GLM5_RUN_SMOKE=1`, optional
  `LOKI_GLM5_GPU_CPU_CHAT=1`) and pin independent real-weight layer parity plus the verified raw
  greedy token (`[gMASK]`), GPU-vs-CPU parity and chat-template behavior; details in
  [`docs/GLM5_NEXT_CPU.md`](docs/GLM5_NEXT_CPU.md) and [`docs/GLM5_GPU.md`](docs/GLM5_GPU.md). No
  other real large MoE checkpoint benchmarks are claimed beyond the measured CPU/GPU numbers in
  [`docs/QWEN4EXP_CPU.md`](docs/QWEN4EXP_CPU.md), the GPU numbers in
  [`docs/MIMO2_GPU.md`](docs/MIMO2_GPU.md) and the single-run evidence above; other GPU MoE
  numbers are from deterministic synthetic fixtures. See
  [`docs/MIMO2_CPU.md`](docs/MIMO2_CPU.md) for the `mimo2` synthetic golden parity, validation,
  real-checkpoint evidence and deferred list. For `deepseek_v41` the Engram table companion
  container is required for non-degraded loading (strict sibling discovery rejecting ambiguity and
  digest mismatches, `--engram-table`, or `LOKI_ENGRAM_TABLE`/`LOKI_DEEPSEEK_V41_ENGRAM` only for
  DeepSeek mains; `--no-engram` skips companion resolution and runs degraded with zero
  contributions); for `deepseek_v41`, GPU/hybrid execution is implemented as an explicit
  wgpu hybrid runner (`--device gpu|auto`, `--gpu-layers all|auto`, `--vram-budget-mib`,
  `--host-expert-cache-mib`/`--expert-cache-mib`; full 40-layer GPU text forward with
  host Engram gather, host router/indexer selection readbacks and host expert LRU/mmap staging;
  see [`docs/DEEPSEEK_V41_GPU.md`](docs/DEEPSEEK_V41_GPU.md)). CPU speculative decoding
  (prompt-lookup / draft GGUF) is supported; GPU hybrid falls back to standard decode. DSpark
  execution, vision, partial layer offload, paged KV, snapshots, int8 KV, batched prefill and a
  VRAM-resident expert LRU are deferred (rejected/recorded cleanly; the CPU path keeps mmap
  demand paging). Real-model tests are env-gated (`LOKI_DEEPSEEK_V41_MODEL`,
  `LOKI_DEEPSEEK_V41_ENGRAM`); the release CLI inspect/info/tokenize/run smoke and measured
  low-tokens-per-second CPU demand-paging numbers are in
  [`docs/DEEPSEEK_V41_CPU.md`](docs/DEEPSEEK_V41_CPU.md), and the GPU hybrid coverage, cold/warm
  measured speed and roofline limits are in
  [`docs/DEEPSEEK_V41_GPU.md`](docs/DEEPSEEK_V41_GPU.md), not a full-GPU claim.
- **MoE fast path** runs all layers device-routed when the complete expert keyspace is resident in
  a layer-aligned cache, or a deterministic prefix of GPU layers when a partial cache (or a
  complete key space that cannot be layer-aligned) fits at least one whole layer plus one dynamic
  slot (pinned layers are eagerly preloaded; remaining layers stay host-routed). Partial caches too
  small for one whole layer stay on the legacy path; legacy-batch multi-row weight reuse (2C-2
  Scope A) is implemented for host-routed batch groups, while fast-path device grouping (2C-2b),
  MoE multi-slot batching (2C-3), and trace-driven hot-set/LFU expert selection remain deferred.
- **Raw GPU expert types:** 28 GGML block types are supported (see the MoE bullet above); the
  remaining GGML types are the legacy repacked layout variants (`Q4_0_4_4`, `Q4_0_4_8`,
  `Q4_0_8_8`, `IQ4_NL_4_4`, `IQ4_NL_4_8`, `IQ4_NL_8_8`, SIMD-layout variants of Q4_0/IQ4_NL) and
  non-quant float/int types; mixed gate/up raw types and per-layer mixed raw types fall back to
  packed storage in `auto` and error in explicit `raw`. Raw expert parity is verified only on
  synthetic MoE fixtures until real checkpoints are benchmarked.
- **GPU compute:** wgpu 0.20/WGSL has no tensor-core access; batch-1 decode is memory-bandwidth
  bound. CPU↔GPU greedy outputs are verified on real models with measured tolerances, while
  cache-invariance is bit-exact; CPU and GPU paths are not claimed bit-identical to each other.
- **No driver replacement:** LOKI uses normal Windows memory, NVMe, and GPU drivers; there is no
  raw physical-drive takeover, kernel driver, proprietary compute SDK, or GPU-initiated NVMe
  doorbell path.
- **150+ tok/s at trillion scale** is physically feasible on this class of hardware only for
  extremely sparse MoE regimes (tiny active parameter counts + low-bit weights + high VRAM hit
  rate + multi-token weight reuse). See the quantified analysis in
  [`docs/RESEARCH_TRILLION_SCALE.md`](docs/RESEARCH_TRILLION_SCALE.md).

## License

[MIT](LICENSE) © 2026 LOKI contributors. LOKI is an independent clean-room implementation;
third-party names and references remain the property of their respective owners.
