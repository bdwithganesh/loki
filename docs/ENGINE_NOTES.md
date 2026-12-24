# Engine, format and storage notes

What each part of Loki does, in detail. The [README](../README.md) has the short version.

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
measured runs are in each model's document under this folder; the complete architecture ×
backend × format × command capability registry and deferred-option matrix is in
[`COMPATIBILITY.md`](COMPATIBILITY.md).

### Engine & models
- **Native GGUF** (mmap-backed) with validation — dense **`llama`, `mistral`, `qwen2`, `qwen3`** and
  MoE **`qwen3moe`, `mixtral`**, plus **`qwen4exp`** (Qwen4-35B-A3B, CPU and wgpu hybrid GPU backend),
  **`mimo2`** (hybrid sliding-window/full-attention MoE, CPU + GPU/hybrid backend), **`glm5-next`**
  (GLM-5.3-Flash, CPU + wgpu hybrid GPU backend; split GGUF shard sets), **`minimaxm31_sakura`**
  (MiniMax-M3.1-Flash, CPU and GPU hybrid, including split GGUF shard sets), **`deepseek_v41`**
  (DeepSeek-V4.1-Flash CPU and wgpu hybrid GPU backends from two legacy v3 `.ninfer`
  containers: main text model plus Engram table companion; image input; DSpark deferred) and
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
  Engram table/token-map, 75 inert DSpark; 299 vision bindings open apart, for image input) with a companion Engram
  table container resolved once by strict sibling discovery (ambiguous matches rejected, declared
  `table_sha256` must match) or `--engram-table`/env (env applies only to DeepSeek mains, and
  `--no-engram` skips companion resolution entirely); other legacy-v3 text
  architectures and standalone component-only tables are inspect-only with a clear hint, and
  `loki convert` does not convert DeepSeek-V4.1 legacy v3 containers. `loki convert` streams the
  same Qwen4 transforms to GGUF without whole-tensor copies. See
  [`MODEL_FORMATS.md`](MODEL_FORMATS.md).
- **34 GGML quantization types** on CPU (dequant/dot kernels, AVX-512 with automatic per-type
  AVX2 fallback, scalar fallback), plus a `loki quantize` re-quantizer with single types and mixed
  `q4_k_m`/`q4_k_s`/`q5_k_m`/`q5_k_s`/`q3_k_m`/`q3_k_s` recipes and `--fallback`.
- **GPU weights:** the types of the file (`auto`, default), or converted to `f16`, `f32` or `q8_0`; **KV cache:** `f16` or `int8`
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
  is **159–226 tok/s** depending on the text ([`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md)). Earlier versions on the RTX 4080:
  warm France decode **~37 tok/s** (26.6-27.0 ms; baseline 33-35 tok/s) vs ~9.4 CPU, warm France
  prefill **~58 tok/s** (597-600 ms; baseline 874-890 ms, ~32% faster), Eiffel prefill ~23-25 tok/s
  (~22% faster), 15-token Eiffel decode ~20.6 tok/s uncontended (one contended 14.3 tok/s; overlapping/unchanged, miss/upload-bound), with identical
  greedy tokens (run range; shared-GPU caveat); full coverage, layout, caveats and limits are in
  [`QWEN4EXP_GPU.md`](QWEN4EXP_GPU.md). `--device cpu` keeps this CPU backend
  unchanged. Partial per-layer offload (`N < 40`), paged KV, snapshots and int8
  KV remain deferred and rejected with clear errors; see
  [`QWEN4EXP_CPU.md`](QWEN4EXP_CPU.md) and
  [`QWEN4EXP_GPU.md`](QWEN4EXP_GPU.md).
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
  greedy + speed test. Current decode is **34.8 tok/s** ([`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md)).
  Earlier RTX 4080 release runs (single runs, shared machine, ctx 512):
  hybrid 50/52 layers load 8.8-18.1 s (latest 12.85 s); raw France greedy first run prompt
  1.14-3.78 s (2.7-13.1 tok/s) / decode 0.568-0.595 s (11.8-12.3 tok/s decode; warm cached
  rerun 7.8-12.7 tok/s) vs CPU ~1.5-3.7 tok/s decode (latest 2.85); 166-token chat prompt
  9.44-10.22 s (16.2-17.6 tok/s), decode 12.8-14.7 tok/s;
  `--vram-budget-mib 12288` selects 42/52 layers and ran ~8.3-9.4 tok/s decode; honest limits
  and roofline in [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md). Muse-Glimmer Hugging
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
  prefill/GEMM, DFlash2 drafting, paged KV, snapshots, persistent prompt
  caches and int8/F16 KV are deferred and rejected explicitly; raw CLI/engine output still
  shows the ATEM markup; see
  [`MUSE_GLIMMER_CPU.md`](MUSE_GLIMMER_CPU.md) and
  [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md).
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
  Image input works through a `--mmproj` sidecar ([`VISION.md`](VISION.md)). DSpark
  drafting, paged KV, slot snapshots, int8 KV and video input are deferred and rejected with
  clear errors; see [`MINIMAX_M3_CPU.md`](MINIMAX_M3_CPU.md).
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
  execution, paged KV, snapshots, int8 KV, packed expert formats, audio input and Hugging
  Face/SafeTensors conversion are deferred and rejected with clear errors; see
  [`MIMO2_CPU.md`](MIMO2_CPU.md), [`MIMO2_GPU.md`](MIMO2_GPU.md) and
  [`SPECULATION.md`](SPECULATION.md).
- **DeepSeek-V4.1-Flash-1214 (`deepseek_v41`) CPU + wgpu hybrid GPU backends:** two-container legacy v3 loading
  (main 40-layer text model + DSpark + vision tower, and the ~103 GiB Engram table companion),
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
  VRAM cache; measured decode 7.5–9.1 tok/s ([`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md))
  vs ~0.63 tok/s on the CPU path, which is unchanged.
  The Engram companion requirement, DSpark execution, speculative decoding on the GPU, paged KV,
  snapshots, int8 KV, persistent caches, partial layer offload, batched dense prefill/expert
  grouping and `loki convert` remain deferred and rejected/recorded
  cleanly; see [`DEEPSEEK_V41_CPU.md`](DEEPSEEK_V41_CPU.md) and
  [`DEEPSEEK_V41_GPU.md`](DEEPSEEK_V41_GPU.md).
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
  PyTorch/transformers pinned in [`GLM5_NEXT_CPU.md`](GLM5_NEXT_CPU.md) cover mHC, KDA,
  MLA absorption, sparse indexer selection, MoE routing/experts, dense MLP, final norm and head
  (max abs delta 8.6e-6; top-20 identical). The wgpu/WGSL GPU backend runs all dense
  projections, mHC/KDA/MLA/indexer/MoE compute and per-slot state on the GPU (raw
  `Q8_0`/`F32`/`Q3_K`/`Q4_K`/`Q6_K`/`IQ3_XXS`/`IQ4_XS` kernels; full GPU `--gpu-layers all` or
  prefix-hybrid `--gpu-layers N` with the CPU tail), keeps routed experts in a
  host-RAM tier evaluated by the CPU and the most used ones in VRAM
  (`--vram-budget-mib`, `--moe-expert-cache-mib`, `--host-expert-cache-mib` /
  `--moe-host-cache-mib`), reports layout in `ModelInfo.glm5_next.gpu`, and matches CPU greedy
  tokens top-3/logprob on the real checkpoint; it is bandwidth/expert-streaming-bound rather
  than a full-GPU claim (see [`GLM5_GPU.md`](GLM5_GPU.md)). CPU speculative decoding
  (prompt-lookup / draft GGUF) is supported; the GPU/hybrid runner falls back to standard
  decode. MTP/NextN block 45 execution/drafting, paged KV, snapshots, int8 KV, packed GPU weight
  formats, GPU+disk expert packs and multimodal inputs remain deferred and rejected with clear
  errors. See [`SPECULATION.md`](SPECULATION.md).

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
  [`STORAGE_KINGSTON_GEN5.md`](STORAGE_KINGSTON_GEN5.md) and
  [`crates/loki-io/README.md`](../crates/loki-io/README.md).

### Native storage & caching
LOKI's storage/caching stack is implemented for **Windows + Rust + wgpu** without kernel drivers,
raw physical-drive takeover, or GPU doorbells. Windows memory, NVMe, and GPU drivers are used
normally and are never replaced. See [`NATIVE_IO.md`](NATIVE_IO.md) and
[`PAGED_KV.md`](PAGED_KV.md).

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
[`OFFLOADING.md`](OFFLOADING.md)). Shared machine variance is documented; the host tier
adds copy overhead over warm mmap for tiny fixtures. Remaining limits: GPU+disk MoE streaming
covers the standard llama-family MoE GPU engine; expert pack first-use build/validation is
synchronous (deferred until first disk use on GPU paths) and standard tensor naming only; dense
host tiering is an explicit lazy LRU with no background overlapped dense prefetch worker or
hardware pinning; global host-RAM coordination is in-process across loaded engines. Full design,
flags, RAM-aware budgets, minimum-memory table, benchmarks, and limits:
[`OFFLOADING.md`](OFFLOADING.md).
