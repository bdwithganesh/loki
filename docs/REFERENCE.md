# Loki — Detailed Reference

> **This is the detailed feature, API and verification reference** (retained from the development
> README). Start with the project overview in [`../README.md`](../README.md).

**A pure-Rust GGUF LLM inference engine, OpenAI/Anthropic/llama.cpp-compatible server, and CLI.**

Loki is an original, pure-Rust GGUF LLM inference engine and server. It reads **GGUF** files
natively on the CPU and GPU (wgpu/WGSL) without C++ or vendor SDK dependencies — single files and
**split GGUF shard sets** (`<prefix>-NNNNN-of-MMMMM.gguf`, opened from any shard or the shard
directory with one zero-copy mmap per shard) — and also loads
Hugging Face **SafeTensors** and **PyTorch `.bin`** checkpoints (single file, indexed shards, or a
model directory with `config.json` + tokenizer files) directly for
`llama`/`mistral`/`qwen2`/`qwen3`/`qwen3moe`/`mixtral` via a read-only virtual GGUF view
(`loki-formats`), plus canonical Qwen4-35B-A3B **legacy v3 containers** (`.ninfer`) directly for
`qwen4exp`, and GGUF checkpoints directly for `muse-glimmer` (Muse-Glimmer 1.5 30B
dense text, CPU + wgpu GPU/hybrid prefix backend) and `mimo2` (hybrid sliding-window/full-attention MoE,
CPU + GPU/hybrid backend). `loki convert` streams those checkpoints (and split GGUF shard sets, merged into one
single-file GGUF) into canonical GGUF; `loki inspect`
also summarizes legacy GGML and ONNX files (inspect-only), legacy v3 containers for other
architectures (inspect-only), split GGUF shard sets whose architecture adapter is still pending
(for split shards without an adapter: merged tensors/bytes/shards with `loadable: false`
hint; GLM-5.3-Flash and MiniMax-M3.1 split shards are loadable on the `glm5-next`
(CPU + wgpu hybrid GPU) / `minimaxm3` backends), and
uses a metadata-only PyTorch view (no storage decompression or tensor gathers). See
[docs/PORTING.md](PORTING.md) for the feature and implementation status map and
[docs/MODEL_FORMATS.md](MODEL_FORMATS.md) for the format matrix and mapping rules.

## Features

- **Native GGUF v1–v3** parser (mmap-backed) with validation and full live GGML quantization
  coverage: `F32`, `F16`, `BF16`, `I8`, `I16`, `I32`, `I64`, `F64`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
  `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`,
  `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`,
  `Q1_0`, `Q2_0`, and `PTQ1_0`. Only the legacy repacked ids (`Q4_0_4_4`/`4_8`/`8_8`,
  `IQ4_NL_4_4`/`4_8`/`8_8`, removed from current ggml/GGUF files) are rejected.
- **Split GGUF shard sets** (`split.count > 1`): `GgufFile::open` resolves siblings from any
  standard-named shard path or scans a directory for the shard set (ignoring non-matching
  companions, cache subdirectories and `*.incomplete` files), validates `split.no`/`split.count`/
  `split.tensors.count` consistency, unique tensor names and per-shard data bounds, and exposes
  the merged view through the unchanged accessors backed by one mmap per shard
  (`FileStorage::Sharded`, `is_sharded()`, `shards() -> &[GgufShardInfo]`,
  `tensor_backing_range`). Missing shards report `SplitMissingShard` naming every absent
  `-NNNNN-of-MMMMM.gguf` file; extra/conflicting sets report `SplitDiscovery`; truncated/empty
  shards report `SplitShard` with the path; metadata/tensor-count problems report `SplitMetadata`/
  `SplitTensorCount`. Single-file GGUF parsing, validation, errors and fingerprints are unchanged.
  `loki inspect` reports merged totals plus one `shards[]` entry per shard (`container:
  "gguf-sharded"`); `loki convert` merges a split shard set into one canonical GGUF and strips
  `split.*` metadata; `loki quantize` on a split input also writes a single GGUF. Slot-cache
  fingerprints are stable across which shard is opened and across shard directory/prefix renames
  (metadata from shard 0 + per-shard tensor layout + summed shard bytes, never paths).
- **Multi-format loading (`loki-formats`)** — Hugging Face **SafeTensors** and **PyTorch `.bin`**
  (single file, sharded with `model.safetensors.index.json` / `pytorch_model.bin.index.json`, or a
  model directory) for `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral` map
  `config.json`, tensor names/dims and tokenizer files into a read-only virtual `GgufFile` consumed
  by the unchanged engine/tokenizer/GPU/MoE/slot-cache code. Dense weights are zero-copy mmap
  slices; non-adjacent MoE expert stacking, fused `gate_up_proj` splits and non-contiguous PyTorch
  views (gathered up to 256 MiB per tensor) materialize within `--max-materialize-mib`
  (`LOKI_MAX_MATERIALIZE_MIB`, RAM-aware default min(16 GiB, RAM/4); 1 GiB low-memory cap; explicit 16384 MiB remains allowed). PyTorch deflated storage decompression and
  non-contiguous gathers are charged against the remaining budget **before** each allocation
  (cumulative decompressed + gathered bytes across shards) and fail immediately with
  `MaterializationRequired` without partial extras; the hint points to `--max-materialize-mib` or
  `loki convert <src> -o model.gguf`. PyTorch `.bin` files are parsed with a hand-written ZIP/ZIP64
  reader (stored zero-copy, raw deflate via pure-Rust `flate2`, lazy payload CRC32/size checks,
  ratio/total zip-bomb guards, encryption/traversal/multi-disk rejection) and an arena-based
  restricted pickle VM with a strict global allowlist (no Python execution, O(1) DUP/memo without
  deep-clone amplification, shared/cyclic containers handled safely with visited/depth guards,
  structural depth preserved across mutation opcodes, cumulative string/bytes and node caps;
  quantized `_rebuild_qtensor`, unknown storage classes, EXT opcodes and arbitrary REDUCE/BUILD
  rejected). Unsupported configs (sliding window, RoPE scaling other than linear/yarn, shared
  experts, non-SiLU activations, non-BPE tokenizers, unknown pre-tokenizer regexes) and
  pre-quantized GPTQ/AWQ/bitsandbytes/FP8 checkpoints are rejected with explicit errors (also
  `qwen3moe` without `norm_topk_prob=true`); padded tokenizer vocabularies get UNUSED `[PAD{id}]`
  entries up to `vocab_size`, and EOS ids are unioned from tokenizer/config/generation config
  metadata. `loki inspect <file|dir> [--json]` reports GGUF/SafeTensors/PyTorch `.bin`/HF/legacy v3
  (`.ninfer`: Qwen4 adapter plan or inspect-only summary) summaries
  from headers/config/tokenizer metadata without loading weights (PyTorch inspection is
  metadata-only: no storage decompression or gathers, required materialization bytes reported as
  warnings/loadability) and covers legacy GGML (`ggml`/`ggmf`/`ggjt`/`ggla`, inspect-only) and ONNX
  (bounded protobuf wire summary with repeated-field caps; variable-width/external/sub-byte
  initializers excluded from byte totals, inspect-only) plus file-size-only metadata for
  `.tflite`/`.pb`/HDF5/`.npz`/`.msgpack`. `loki convert <src> -o out.gguf [--quant copy|f32|f16|
  bf16|q8_0|q4_k_m|...] [--force]` streams the same synthesis plan into a canonical GGUF via
  `GgufStreamBuilder` (copy is byte-identical; casts/quantization convert row batches, keep the
  block-aligned source quantization for incompatible already-quantized rows such as the Q8_0 PLE
  table under K-quant recipes, and fall back to F32 only for block-incompatible unquantized rows;
  rows whose source/target/f32 scratch exceed 8 MiB are rejected; a preflight line prints the
  estimated output size and fallback estimates before writing; container materialization applies
  the global `--max-materialize-mib` budget; output uses a unique `.partial` temp file and atomic
  force-replace rename or no-replace hard link + unlink, never pre-deleting the old target).
  **Legacy v3 containers** (`.ninfer`, magic `NINFER\0\x03`) are parsed header-only (32-byte
  header with 16-byte digest recorded but not verified, JSON metadata capped at 64 MiB, 4 KiB-aligned
  inline payload, packed tensor objects in GGUF block layouts or contiguous
  element layouts, raw-byte resources, and bindings with whole objects or element-range parts
  concatenated when contiguous). Canonical Qwen4-35B-A3B containers load directly into
  `qwen4exp` via the same virtual GGUF view: both text markers
  (`architectures[0] = Qwen4ExpForCausalLM` and `model_type = qwen4_exp_text`) must match; the
  embedded tokenizer/chat-template resources synthesize the Qwen4 tokenizer metadata (the embedded
  `generation_config.json` is intentionally ignored so EOS stays scalar 248046); all 912 GGUF
  tensors are mapped with the legacy container's layout transforms (value/z head and QSA
  query/gate head reorders, beta/alpha row permutation, `a_log` de-interleave + `-exp`, `dt_bias`
  de-interleave, GDN conv channel/tap reorder, HC `down+inject` concats, gate/up expert
  de-interleave, MTP `eh_proj` row interleave, BF16→F32 casts and `+1` gain offsets),
  materializing 14,611,213,824 bytes (13.61 GiB) inside an explicit `--max-materialize-mib 16384`
  budget (the RAM-aware default is a quarter of the RAM) while the Q8_0 PLE table (21.76 GiB) and routed down experts stay zero-copy. `loki
  inspect` reports components/objects/bindings/resources, adapter plan (consumed bindings,
  ignored vision/proposal bindings, output GGUF tensor count, materialization), loadability and
  warnings for every `.ninfer` (including the digest `(recorded, not verified)` caveat and a
  deterministic name/config-matched sibling Engram container note); unsupported text architectures
  (`UnsupportedArchitecture`, inspect-only hint) and component-only tables (`NotLoadable`) are
  inspect-only. `loki convert` streams the same legacy transforms (including `F32Op`
  casts/`-exp`/convolution reorder) into GGUF without materializing whole tensors. Details:
  [docs/MODEL_FORMATS.md](MODEL_FORMATS.md).
- **CPU inference** with f16 (default) or int8 KV cache and GQA, RoPE (none/linear/yarn), RMSNorm, SwiGLU, QK-norm
  (Qwen3), optional Q/K/V/O biases (Qwen2), tied embeddings, and top-k MoE routing (Qwen3-MoE /
  Mixtral). Runtime-dispatched **AVX-512** and **AVX2+FMA** dot kernels (x86_64; AVX-512 requires
  `avx512f`/`avx512bw`/`avx512dq`/`avx512vl` + AVX2/FMA, auto-selected ahead of AVX2+FMA, with a
  `LOKI_SIMD=avx512|avx2|scalar` override) cover every block-quantized type
  (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`Q8_1`/`Q8_K`, `Q2_K`–`Q6_K`, `IQ1_S`/`IQ1_M`,
  `IQ2_XXS`/`IQ2_XS`/`IQ2_S`, `IQ3_XXS`/`IQ3_S`, `IQ4_NL`/`IQ4_XS`, `MXFP4`/`NVFP4`, `Q1_0`/`Q2_0`,
  `TQ1_0`/`TQ2_0`, `PTQ1_0`) plus element-wise `F32`/`F16`/`BF16`/`I8`/`I16`/`I32` (all 34 types are
  implementable on AVX-512, with F16 native via `vcvtph2ps`; AVX2 F16 remains F16C-gated). In
  automatic mode, types that measured neutral/slower with 512-bit kernels on Zen 4
  (`NVFP4`, `F16`, `BF16`, `I16`, `I32`; `IQ3_XXS` without VBMI) dispatch to
  AVX2+FMA, while `LOKI_SIMD=avx512` forces AVX-512 for all 34 (`simd_backend_for(ty)` reports the
  concrete choice). AVX-512 bit-exact dequantize-row wideners (`Q4_0`/`Q5_0`/`Q8_0`/`Q4_K`/`Q6_K`,
  1.49–2.31× microbench) serve the batched row-reuse path, which also has an AVX-512 f32 batch-dot
  variant (near parity with AVX2 on Zen 4; no standalone prefill speedup is claimed from it). Only
  `I64`/`F64` remain scalar. 64-bit ARM has **NEON** kernels for `F32`/`F16`/`BF16`, `Q4_0`–`Q8_0`,
  `Q2_K`–`Q6_K`, `IQ4_NL`/`IQ4_XS` and `MXFP4`, and dot products of bytes for all formats with blocks of
  256 values where the processor has them. Everything else uses the portable scalar fallback.
  See [docs/CPU_AVX512.md](CPU_AVX512.md) for design, per-type coverage, auto/forced policy,
  and benchmarks. Rayon is used only for large projections such as the vocabulary head.
- **GPU inference (pure Rust, wgpu + WGSL)** for dense `llama`/`mistral`/`qwen2`/`qwen3` models:
  full transformer forward pass on the GPU (embedding, RMSNorm, projections, RoPE, KV cache,
  attention, SwiGLU, residuals, output head), with only logits copied back for sampling. Kernels are
  fused to cut dispatches and memory traffic: decode fuses Q+K+V projections into one dispatch,
  RoPE with KV store, Q/K RMSNorm (Qwen3), gate+up+SwiGLU, scores+softmax+weighted-V attention and
  residual-add+RMSNorm — 8 decode passes per layer (9 for Qwen3), 27–30% fewer dispatches per token
  than unfused decode and ~1.15–1.40× faster full-GPU decode. **Small-model dense decode speed:**
  the dense solo decode step is encoded as one compute pass and the next token's command buffer
  is prefetched while the current token runs on the GPU (the per-token position/token uniform is
  written just before submit), hiding host encoding; single-pass ordering relies on wgpu-core's
  per-dispatch tracker barriers (pinned wgpu-core 0.21.1; re-verify on upgrades/backends). Decode
  matvec, fused QKV and fused gate+up+SwiGLU kernels compute 8 rows per workgroup (one warp per
  row, 32-lane partial sums, 5 shared-memory reduction steps) for f16/f32/Q8_0; these shaders and
  `matvec_grid` are installed in the shared runner builder, so dense/router steps of paged KV,
  hybrid suffixes and GPU MoE runners use the new reduction order too while keeping their
  per-step encoding; only multi-slot `md_*` and batched prefill/verify keep the old 256-lane
  reduction. On the RTX 4080 this moves warm 64-token decode (ctx 512, greedy, `f16`) from
  ~216→~692 tok/s (SmolLM2-135M), ~189→~385 tok/s (Qwen2.5-0.5B) and ~146→~325 tok/s
  (Qwen3-0.6B), with outputs/hashes unchanged; measurements, roofline speed target matrix and
  limits are in [docs/DENSE_GPU_SPEED.md](DENSE_GPU_SPEED.md). **Batched GPU prompt prefill (full-GPU path)** processes up to 32 prompt
  tokens per chunk with 8-token weight-reuse tiles in the batched matvec, gate+up+SwiGLU, embedding,
  RMSNorm, RoPE and KV kernels; attention still runs per token and only the last prompt token runs
  the vocabulary head. Dense CPU prefill is also batched in 32-token chunks (row-reuse matmuls with
  AVX2+FMA f32 dots, see below); **MoE CPU prefill/verify/hybrid-prefix are batched** in 32-token
  chunks too with grouped-token expert execution that stays bit-exact with the per-token oracle, and
  single-token MoE decode fuses gate+up+SiLU/down across all routed experts in fewer parallel
  phases (see [docs/MOE_CPU.md](MOE_CPU.md)); hybrid batches its CPU prefix layers and runs
  the GPU suffix token-by-token. Runtime
  backend selection via `--device auto|cpu|gpu` (default `auto`
  tries GPU and falls back to CPU), `--device` / `LOKI_DEVICE`, `LOKI_GPU_ADAPTER=<name>` adapter
  selection, and `loki devices` to list Vulkan/DX12/Metal adapters exposed by wgpu. GPU weights are
  stored as packed **f16 by default** (half the VRAM and bandwidth; f32 accumulation), full f32 with
  `--gpu-weights f32`, or per-row **Q8_0** with `--gpu-weights q8_0` (32-value blocks of 32 int8
  quants + one f32 scale = 9 bits/value, ~1.78x smaller than f16; dedicated Q8_0 matvec,
  gate+up+SwiGLU and embedding shaders; uploaded matrix widths must be multiples of 32). **MoE GPU
  execution (Phase 1 + Phase 2A raw experts, merged at `9bc5e3f`):** `qwen3moe`/`mixtral` checkpoints run on the GPU
  with host-orchestrated routing (GPU router matvec -> readback logits -> shared
  `moe::plan_layer_routes`) and a host-authoritative LRU expert cache in a sharded GPU pool
  (`--moe-expert-cache-mib` / default remaining VRAM budget after weights/KV/scratch; `0` disables
  GPU MoE). **Raw GGML expert storage** is the `auto` default when every layer's expert tensors are
  supported and block-aligned: gate/up `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q4_0`/`Q5_0`, low-bit
  `Q2_K`/`Q3_K`/`MXFP4`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ4_XS`/`IQ1_S`/`IQ1_M`, batch-2 `Q4_1`/
  `Q5_1`/`Q8_1`/`Q8_K`/`Q2_0`/`Q1_0`/`IQ4_NL`/`IQ3_XXS`/`IQ3_S`, and batch-3 `TQ1_0`/`TQ2_0`/
  `NVFP4`/`PTQ1_0` (28 raw types) sharing
  one type and down any supported raw type (e.g. Q4_K_M: gate/up `Q4_K` + down `Q6_K`), copied
  verbatim from the GGUF mmap into word-aligned raw row slots (padding only at row ends) and
  decoded by dedicated `moe_raw_*` WGSL `gate_up`/`down` (host) and `gate_up_dev`/`down_dev`
  (device-routed fast path) kernels. `--moe-expert-format auto|raw|f16|f32|q8_0` selects raw vs
  Phase-1 packed storage: `auto` falls back to packed `--gpu-weights` for unsupported/misaligned
  experts, `raw` errors clearly, and `f16`/`f32`/`q8_0` force packed storage. Planner cache budgets
  and labels use the selected raw slot bytes; `moe_combine` and cache wave/pinning/fail-stop
  logic are shared. Solo decode, chunked batch prefill, speculative verify rows, hybrid GPU suffix,
  f16/int8 KV, multi-slot (MD disabled for MoE), and KV snapshots/prompt caches are supported. MoE +
  paged KV (`--kv-page-dir`) is rejected in Phase 1/2A; remaining raw GGML types are only legacy
  repacked layout variants (Q4_0_4_4/4_8/8_8, IQ4_NL_4_4/4_8/8_8) and non-quant float/int; Phase 2C-2
  Scope A legacy host-routed multi-row batch kernels (`ROW_TILE = 4`, per-pair bit-exact on the
  tested RTX 4080 Vulkan adapter; rows-on/rows-off tests are the per-platform oracle and other
  WGSL backends/drivers may differ by a few ULP, additive `batch_*` counters; `docs/MOE_PHASE2C_DESIGN.md` §12) are implemented; 2C-2b fast-path grouping,
  2C-3 MoE MD batching, trace-driven hot-set/LFU policy, disk expert tiers, and
  real-arch MoE adapters remain deferred, along with CPU MoE AVX2-fused gate+up, multi-token quant
  row-reuse, and real-model benchmarks; see
  [docs/MOE_GPU.md](MOE_GPU.md). CPU MoE grouped/batched prefill+verify, hybrid-prefix batching
  and fused decode are implemented (`b8ab804`; see
  [docs/MOE_CPU.md](MOE_CPU.md)). **Phase 2B-1** (including audit follow-ups) adds 8-row x 32-lane raw WGSL kernels with grouped block-header
decode, a persistent mapped expert-upload ring (single host copy for misses; copies submitted in a
dedicated copy-only submission tracked by copy `SubmissionIndex` before the compute encoder;
`LOKI_MOE_UPLOAD_RING=0` or oversized waves use the `pack_scratch`+`write_buffer` fallback),
pool-only expert-cache budget with the ring (`min(pool slots, 8)` slots = additional bytes)
accounted separately in planner/breakdown/labels/stats/bench, host-stage perf counters
(`Engine::moe_perf_stats`, `/props.moe_perf`, `LOKI_MOE_PROFILE` timers), and the synthetic
fixture/benchmark tooling (`--features fixtures`, `moe_cache_bench`, v2 fingerprinted fixture
caches). **Phase 2B-2** adds a layer-aligned complete-cache plan
(global slot == key, no eviction), device-side routing (`moe_route.wgsl`, 4-section route buffer)
and device-addressed `gate_up_dev`/`down_dev` kernels for all 28 raw + 3 packed storage families,
single-encoder/single-submit fast paths for solo decode and batch prefill/verify when the entire
expert key space is resident, `--moe-fast-path auto|off` (`LOKI_MOE_FAST_PATH`), `fast_*` perf
counters and `/props.moe_fast_path`; legacy host routing stays bit-identical when `Off` or
ineligible (partial cache with < one whole layer + one dynamic slot, or unsupported dims).
**Phase 2C-1** adds the layer-pinned partial fast path under the same flag: partial pools with
room for `P >= 1` whole layers plus `D >= 1` dynamic slots (and complete keyspaces that fail
layer alignment, e.g. more than `MAX_MOE_SHARDS` aligned shards, when whole layers fit) eagerly
preload a deterministic prefix of GPU layers into static blocks (`pinned_layers`/`pinned_slots` in
`/props.moe_cache`), run that prefix device-routed (solo mixed and batch mixed with no host
syncs/cache lock), and keep the remaining layers on the legacy loop; legacy waves are capped to `D`
slots; `/props.moe_perf` reports startup `preload_ns`/`preload_slots`/`preload_bytes`; see
[`docs/MOE_PHASE2C_DESIGN.md`](MOE_PHASE2C_DESIGN.md).
- **Partial GPU layer offload (`--gpu-layers N`):** keep the last N transformer layers plus the
  output head on the GPU and run the first `n_layer - N` layers on the CPU from mmapped weights
  (hybrid CPU+GPU runner, one shared GPU weight copy across slots, separate per-slot CPU and GPU KV
  caches kept in lockstep). `--gpu-layers 0` forces pure CPU; omitted or `>= n_layer` means full GPU.
  Backend labels show `hybrid: N GPU layers (last) + M CPU layers on <adapter>`. Vector/dense
  layers and MoE layers offload; hybrid MoE batches its CPU prefix (`forward_prefix_hidden_batch`,
  bit-exact grouped MoE) and runs the GPU suffix via the same MoE router/expert-cache path.
- **Auto GPU-layer planner (`--gpu-layers auto` + `--vram-budget-mib`):** wgpu does not expose the
  adapter's physical VRAM, so `auto` plans against an explicit budget (`--vram-budget-mib` /
  `LOKI_VRAM_BUDGET_MIB`, default **12288 MiB**). A pure-Rust estimator sums uploaded weights for the
  chosen weight format (per-layer matrices, output head, and `token_embd` for full offload), aux
  vectors, per-slot KV for the GPU-resident layers in the selected KV format, decode/prefill scratch
  (including `VERIFY_MAX` staging/batch logits and the 4096-byte uniform-alignment arena bound) and
  a 10% safety margin, then picks the largest `n` in `0..=n_layer` that fits (full GPU, hybrid,
  or CPU). **MoE plans are cache-aware:** the same `--vram-budget-mib` bounds dense/attention/router
  weights + KV + scratch + headroom + the expert cache pool + its mapped upload ring; explicit
  `--moe-expert-cache-mib` is a **pool-only** reserve budgeted inside that budget (validated for
  both `auto` and fixed layer counts; budget 0 is rejected), the default pool uses the remaining
  budget capped at the MoE key space, and the ring (`min(pool slots, 8)` slots) is reserved
  separately in the same total (infeasible plans show the minimum one pool + one ring slot). If no
  `n >= 1` is feasible, `--device auto` falls back to CPU with an explanatory label and
  `--device gpu` errors and suggests `--device cpu` or a larger budget. Fixed MoE layer plans
  (`all`/`N`) validate the same budget up front and propagate budget errors even with
  `--device auto` (no silent CPU fallback), while `--vram-budget-mib` 0/overflow is rejected on
  every path including `--device cpu`, `--gpu-layers 0`, and disabled-cache early returns. Labels
  include the choice and breakdown,
  e.g. `gpu(auto): 24 GPU layers on ... within 14000 MiB budget [24/24 layers on GPU (weights
  1201.8 MiB, kv 51.0 MiB int8, ...)]`, `hybrid(auto): 18 GPU layers (last) + 6 CPU layers on ...`.
- **KV cache quantization (`--kv-type f16|int8`, `LOKI_KV_TYPE`):** default `f16` keeps previous
  outputs byte-identical. `int8` stores symmetric signed 8-bit K/V (`scale = max_abs / 127`,
  `q = round(x / scale).clamp(-127, 127)`, one f32 scale per layer/position/KV-head for K and V):
  roughly half the KV memory plus small scales — measured **53.1%** of f16 bytes on all three test
  models (Qwen2.5-0.5B 96 → 51 MiB, SmolLM2-135M 180 → 95.6 MiB, Qwen3-0.6B 896 → 462 MiB per
  8192-token slot). Supported on CPU decode, batched CPU prefill and hybrid CPU prefix, and on GPU
  decode + full-GPU batched prefill (dedicated WGSL shaders pack 4×i8 per u32 plus f32 per-head
  absmax scales; hybrid CPU prefix and GPU suffix use the same KV format). GPU int8 requires
  `key_length`/`value_length` divisible by 4 (all three test models are 64/64 or 128/128; otherwise
  loading fails with a clear error suggesting `--kv-type f16` or CPU); CPU int8 accepts any head
  dims. `/props` reports `kv_type` and backend labels append `, kv int8`; `kv_cache_bytes` / startup
  logs reflect the actual format.
- **Paged / streamed GPU KV cache with disk tier (`--kv-page-dir`, `--kv-pool-mib`, `--kv-page-kib`):**
  GPU KV pages live in a bounded page pool addressed through a logical page table, with a
  host-authoritative LRU residency manager (`KvPageManager`), dirty write-back, and a disk container
  built on `loki-io` `AlignedFile`/`IoBatch`/`IoLink` (configured by `--kv-page-dir` /
  `LOKI_KV_PAGE_DIR`, optional `--kv-pool-mib` / `LOKI_KV_POOL_MIB`, optional `--kv-page-kib` /
  `LOKI_KV_PAGE_KIB`, default 64, range 4–16384). When all active layer-pages fit the pool
  (resident mode) a step ensures/marks dirty once and submits once; when the context exceeds the
  pool (streamed mode) each layer is ensured, marked, encoded and submitted in turn, loading and
  writing back pages as the pool cycles. Works with f16 and int8 KV, full-GPU and hybrid GPU suffix
  (`--gpu-layers N`), batched prefill, speculative verification, snapshot/restore, prompt-cache
  persistence and `/slots` save/restore. The disk container engine is selected by
  `LOKI_KV_PAGE_IO`: `auto` (default) uses the single-block `IoLink`/`IoBatch` worker pipeline
  for 4 KiB pages (preserving 4 KiB read/write throughput) and multi-block `OverlappedFile` for
  16/64 KiB pages (one `K`-block request per page, all pages of a batch submitted together; native
  Windows IOCP with synchronous `AlignedFile` fallback); `iolink`, `iocp`/`overlapped`, and
  `sync`/`sync_fallback` force the engine, and invalid non-empty values fail container creation.
  Dedicated paged WGSL kernels preserve the exact FP expressions and ordering of the non-paged
  kernels (only KV address arithmetic changes), so greedy outputs are bit-exact with the
  non-paged path. `GET /props` includes `kv_paging` counters (`pool_pages`, `logical_pages`,
  `pages_resident`, `page_hits`, `page_loads`, `evictions`, `writebacks`, `bytes_read`,
  `bytes_written`, `streamed_layer_submits`, `table_updates`, `io_engine`) when paging is enabled. GPU backend only: `--device cpu` or `--gpu-layers 0` with paging errors, and
  `--device auto` does not silently fall back to CPU. Continuous-batching/MD coordination is
  disabled while paging is enabled; the non-paged path is unchanged and keeps batching. The
  `.bin` container is preallocated for full logical KV (`logical_pages * page_bytes`, independent
  of `--kv-pool-mib`), so `--kv-page-dir` needs that much free disk space; paging bounds GPU
  residency, not disk scratch. `--gpu-layers auto` is rejected with paging (use `--gpu-layers all`
  + `--kv-pool-mib`, or a fixed `--gpu-layers N` for hybrid suffix paging). See
  [docs/PAGED_KV.md](PAGED_KV.md) for layout, modes, stats, verification numbers and limits.
- **Batched CPU prompt prefill:** dense CPU prefill processes up to 32 prompt tokens per chunk;
  each weight row is dequantized once into a reusable f32 row buffer and dotted against all chunk
  tokens (runtime AVX-512 or AVX2+FMA f32 dot kernel with unrolled scalar fallback), parallelized across rows
  with Rayon for large matrices. `batch == 1` and small batches (`< 8`) on quant types that already
  have fused SIMD dequant+dot kernels use the existing per-token kernels. Batched scratch is a few
  MB per dense slot (lazy, never allocated for MoE). **MoE CPU batching:** chunks route every token
  with the exact batched router projection + shared `moe::plan_layer_routes`, compute Q/K/V/O
  projections with exact per-row `dot_row` matmuls (bit-exact with single-token decode), run all
  selected experts grouped by expert in two fused row-parallel phases (gate+up+SiLU then down),
  and combine per token in ranked top-k order; the same pipeline backs `verify_batch` (all rows +
  exact batched output head) and `forward_prefix_hidden_batch` (hybrid prefix). Single-token MoE
  decode likewise fuses gate+up+SiLU across all routed experts and down across all pairs, reusing
  per-pair scratch with no per-expert allocations. Everything is bit-exact (`f32::to_bits`) with
  the historical per-token MoE sequence across F32/Q8_0/Q4_K sources, `qwen3moe`/`mixtral`, f16/int8
  KV, `prefill_batch`/`verify_batch`/`forward_prefix_hidden_batch`, speculative verify, prompt-cache
  and snapshot paths (see [docs/MOE_CPU.md](MOE_CPU.md)). Hybrid `--gpu-layers N` batches its
  CPU prefix and runs the GPU suffix per token. Short-prompt CPU speed is unchanged; long-prompt
  dense prefill is ~1.4–2.8× faster (numbers below); synthetic Q4_K MoE benchmark vs the master
  `40ccd0c` binary: prefill ~3.65× faster (165.30 → 45.34 ms for 147 tokens), decode ~2.69× faster
  (74.39 → 27.66 ms for 64 tokens), 16 greedy tokens identical (synthetic fixture only).
- **Fast CPU/hybrid decode:** decode matvecs are row-parallel above 128 KiB on a dedicated
  low-latency persistent worker pool (`engine/src/par.rs`; caller + workers, one thread per physical core, at least 12 and at most 16 (fewer if there are fewer logical CPUs);
  override with `LOKI_THREADS`), which spins briefly between jobs and parks on a timer when
  idle. Independent Q/K/V and gate/up projections share one parallel region (`matvec_many`). AVX2/FMA
  dot kernels cover all block-quantized types plus `F32`/`F16` (F16C)/`BF16`/`I8`/`I16`/`I32` (only
  `I64`/`F64` remain scalar) and use 4 independent accumulators (broken FMA dependency chains),
  a 256-entry Q5 high-bit mask LUT, `vpshufb` nibble/codebook LUTs, table-lookup IQ grids and
  packed-arithmetic ternary decode. Attention converts each KV head's f16 cache once
  per layer-step using F16C (`_mm256_cvtph_ps`, scalar fallback) and reuses the f32 rows across the
  GQA query-head group. Measured ~4× faster CPU decode and ~4.4–4.8× faster hybrid decode with
  identical greedy outputs (details below); full-GPU decode code paths are unchanged.
- **Next-token prediction (`--speculative default|mtp`):** Qwen4-35B-A3B on the GPU guesses the
  token after next with the model's own draft block and forwards both in one pass. This is on by
  default and works for every request, including sampling, penalties, `logit_bias`, logprobs and JSON
  constraints: the sampler sees the same logits in the same order, so output is identical to
  `--speculative off`. `--draft-max` (default 6) limits the tokens per pass, of which those after the
  first are copied from repeated text. For all other models `default` means `off`.
- **Speculative decoding for greedy requests (opt-in: `--speculative auto|prompt|draft`):** deterministic greedy
  requests (`temperature <= 0` or `top_k == 1`) draft tokens ahead and verify them with the target in
  one verification call. A draft is accepted only when it equals the target's greedy token under
  the exact same logits and penalties, so output text/tokens, streaming chunks, stop tokens/strings,
  finish reasons and usage are **identical** to non-speculative decoding; non-greedy requests take
  the original decode loop byte-for-byte and never invoke a drafter. This applies to standard
  dense/MoE models and to the dedicated adapter CPU runners (`qwen4exp`, `mimo2`, `muse-glimmer`,
  `deepseek_v41`, `glm5-next`, `minimaxm31_sakura`); dedicated GPU/hybrid runners accept the
  options and fall back cleanly to standard greedy decode (`speculative_rounds: 0`). See
  `docs/SPECULATION.md` for the coverage table, rewrite/replay semantics and 12 GB notes. Drafters:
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
  - `auto`: next-token prediction if the model supports it, the draft model when `--draft-model` is
    set, or prompt-lookup. **These drafters are off by default**
    because even one unproductive probe costs measurable time on short non-repetitive prompts
    (measurements below); enable with `--speculative auto` / `LOKI_SPECULATIVE=auto`. Speculation is
    automatically disabled for JSON-constrained requests (`response_format`), which always run the
    masked non-speculative decode loop byte-identically to `--speculative off` with zero speculative
    rounds.
  - Verification feeds the K drafts from the current position and returns logits for every row:
    CPU dense/MoE (`Runner::verify_batch`: batched output RMSNorm + batched output-head matmul;
    the row-reuse path runs on the low-latency decode pool with a thread-local dequantized row and
    AVX-512/AVX2 dequant wideners for Q4_0/Q5_0/Q8_0/Q4_K/Q6_K, and uses the active KV type — f16 or int8 —
    through the same attention helpers as batched prefill), full GPU (`GpuRunner::verify_tokens`: the
    existing batch kernels with the batch KV/attention shaders and KV layout selected for the active
    `--kv-type` (f16 or int8), plus a batched vocabulary-head matvec into a batch logits region and
    one staging readback of the K rows, for f16/f32/q8_0 weights), hybrid (`--gpu-layers N`:
    batched CPU prefix layers + token-by-token GPU suffix rows, f16 or int8 KV), and dedicated
    adapter CPUs (per-runner `verify_batch`: sequential validated rows for `qwen4exp`, `mimo2`,
    `muse-glimmer`, `deepseek_v41`, `glm5-next`; one true batched forward with all-row output
    projection for `minimaxm31_sakura`). Rejected KV rows
    are discarded by rewinding the target runner (and draft runner) to `pos + accepted`, and the
    decode loop checks the runner position; rewind time is included in the cost-gate measurement
    (all-accepted rounds skip replay rewinds). Speculation
    combines with `--gpu-layers N|auto`, `--vram-budget-mib` and `--kv-type f16|int8` on the
    standard dense/MoE path. MTP/NextN, DSpark and DFlash2 block execution remain deferred and
    validated tensors stay inert; the roadmap is in `docs/SPECULATION.md`.
  - Counters: `GenerationStats` / CLI stats line / `loki bench` (`speculative_rounds`,
    `draft_tokens_offered`, `draft_tokens_accepted`), `/stats` (`last_generation`), `/metrics`
    (`loki:speculative_rounds_total`, `loki:draft_tokens_offered_total`,
    `loki:draft_tokens_accepted_total`), `/v1/load` counters, and `/props`
    (`speculative`, `speculative_mode`, `draft_model`, `draft_max`).
- **Concurrency & prompt caching:** the engine owns a pool of sequence slots (`--max-concurrency`,
  `--slots` alias). Without a number `loki serve` takes as many as leave every layer on the GPU, up
  to 6, and 2 for models with experts. If you name the slots and not the context, the context is as
  long as the memory allows, and at least 2048. Standard models without experts compute up to 32
  answers in one step on the GPU; other models take turns. A conversation that has to leave its slot
  is kept in the main memory (`--parking-mib`), and prompts that begin alike are read once.
  GPU slots share one uploaded copy of the model
  weights; each slot has its own KV cache and scratch buffers. CPU slots share one mmap of the GGUF
  file. GPU KV caches store packed f16 pairs (2 bytes/value) or symmetric int8 (`--kv-type int8`),
  matching the CPU KV format. Each slot
  caches its token prefix in KV and automatically reuses the longest matching prefix on later
  requests. Cache hits are reported in OpenAI `usage.prompt_tokens_details.cached_tokens`, Anthropic
  `usage.cache_read_input_tokens`, llama.cpp `tokens_cached`, `/v1/load`
  `counters.reused_prompt_tokens`, `/metrics` (`loki:prefix_cache_hit_tokens_total`), and `/slots`.
  `POST /v1/cache/clear` clears all slot prefix caches and (when automatic persistence is enabled)
  removes the model's on-disk auto-persist snapshot files.
  - **Disk-persistent prompt cache + slot save/restore:** `--prompt-cache-dir DIR`
    (`LOKI_PROMPT_CACHE_DIR`, serve) automatically persists each slot's token prefix + KV rows after
    every completed generation to `<DIR>/<model-fingerprint>-slot-<id>.lokikv` (atomic temp file +
    fsync + rename) and reloads matching files best-effort at startup; missing files are ignored,
    while corrupt/mismatched files log a warning, leave the slot empty, and never fail startup.
    Autosave is skipped when the slot ends with the same token prefix already persisted on disk
    (for example identical repeated requests, or a cancelled request that never touched the cache);
    snapshot writes replace an existing file via `fs::rename` (atomic
    `MoveFileExW(MOVEFILE_REPLACE_EXISTING)` on Windows, with retries for transient sharing
    violations) and never delete the previous snapshot before the replacement is in place. The
    token table and KV payload are streamed to the temp file without extra full-payload copies.
    Slot save/restore/erase operations are panic-safe: a failing backend still releases the slot's
    busy/free-list reservation. JSON snapshot metadata reports `payload_bytes` as the payload in
    the file (4 bytes per cached token id + KV rows, i.e. `bytes - 80`).
    **Background autosave:** when the cache changed, snapshot readback/checksum/fsync/rename no
    longer run on the request thread. `SlotGuard::drop` hands the completed KV state to an
    engine-owned `loki-autosave` worker (started at `Engine::load` when `prompt_cache_dir` is set
    **and** `prompt_cache` is enabled) and returns immediately; the slot stays reserved
    (`SlotStatus.busy` / `/slots` `is_processing` true, out of the free list) while the worker
    snapshots it, then is released with `persisted_tokens` updated. There is at most one queued job
    per slot (queue length bounded by the slot count), the single worker drains jobs in order, and
    other slots keep serving concurrently. Auto-persist files are therefore **eventually
    consistent**: they reflect every completed request after the worker finishes, after
    `Engine::flush_persistence()` returns, or after the engine is dropped (drop drains pending jobs,
    then joins the worker). `clear_prompt_cache` enters a clearing epoch and increments a monotonic
    clear generation under the pool mutex that prevents completions from enqueueing old-epoch jobs
    or resurrecting files, cancels queued jobs, waits until the queue and active job are empty and
    any request-thread synchronous fallback write has finished, removes the auto files, wipes any
    cache tokens written by requests admitted during clearing, and ends the epoch atomically with
    that final wipe under the same pool lock (a panic-safe guard still resets the flag on unwind;
    concurrent direct clear callers serialize on the epoch); `/v1/cache/clear` serializes against
    request admission with an async admission mutex (409 `cache_busy` while a request is active)
    and runs the blocking clear on `spawn_blocking`. Manual `save_slot_to` waits for the
    slot's queued/in-flight autosave to finish (preserving completed-request persistence) and then
    captures the same latest completed state. `restore_slot_from` validates the snapshot file
    against the engine layout **before** reserving the slot or touching pending autosaves, so
    validation errors leave the slot and queued autosave intact; a successful restore supersedes a
    queued autosave (or waits for an in-flight one), removes the slot's auto-persist file so a
    restart cannot resurrect pre-restore cache, and marks persisted state known-empty/unknown (the
    next completed request writes a fresh snapshot); a non-invalidating backend restore failure
    leaves slot state unchanged and requeues a canceled queued autosave only if no clear claimed a
    new epoch since reservation. `erase_slot_cache`
    supersedes a queued autosave (cancels it), waits for an in-flight one, resets the slot and
    removes its auto file. Worker
    write failures and caught panics (including a panic while holding the slot runner lock, whose
    poisoned mutex is recovered) are recorded in `persistence_warnings()`, leave `persisted_tokens`
    unknown so the next completion retries, and release the slot without failing the completed
    request. An exit guard on the worker thread atomically recovers reserved slots, marks the
    worker exited (recording the warning under the pool mutex), and wakes parked waiters with
    `notify_all` even while the thread unwinds; liveness checks consult both
    `JoinHandle::is_finished()` and that flag. Dead-worker recovery releases reserved slots even
    when other free slots exist (including for a clear waiting on an active job),
    `flush_persistence()` returns `Err` on unexpected worker death, completion falls back to
    synchronous persistence if the worker is unavailable (and `clear_prompt_cache` waits for such
    in-flight synchronous writes, preventing auto-file resurrection), and `PersistenceWorker::drop`
    checks the join result, records a warning on worker panic, and synchronously flushes any
    still-reserved snapshots with per-slot `catch_unwind` panic guards. Measured on the RTX 4080 +
    Gen5 `C:` live server (Qwen2.5-0.5B f16 KV, 440-token prompt, 8-token completion, 5,494,604-byte /
    447-token snapshots, 15 changed-cache requests x 3 alternating trials, 6 slots, `/slots` idle
    wait between requests): request latency median **73.05 ms** (mean 73.98, range 68.64–92.85 ms;
    trial medians 73.44/73.81/71.16) for the synchronous `757bee3` baseline vs **65.38 ms** (mean
    67.06, range 61.98–85.39 ms; trial medians 68.39/64.66/64.83) with the background worker
    (**-7.67 ms / -10.5%**; background snapshot completion lag median 10.9–19.2 ms across trials
    vs 0.56–0.62 ms poll overhead); identical-repeat latency 47.8–49.3 ms (baseline) / 52.1–60.0 ms
    (async) with all auto files untouched in every trial; live restart restored the cached slot
    (`cached_tokens: 439`, identical output), `erase` removed its auto file and cleared the slot,
    `/v1/cache/clear` removed all auto files and cleared all slots, restart after clear restored
    zero cached tokens, and no prompt-cache warnings were logged. **Scope:** this request-path win
    applies to multi-slot workloads or when slots are available while a snapshot runs. With
    `max_slots=1`, back-to-back sequential requests wait for the draining slot before the next
    request can acquire it, so total sequential wall time is essentially unchanged (same setup,
    15 back-to-back changed requests x 3 trials: baseline median 70.19 ms/request, total wall
    1044–1130 ms; async median 68.60 ms/request, total wall 1033–1077 ms, worker tail lag
    10.8–23.7 ms after the final response). An isolated single-slot changed request on an idle slot
    still returns before its snapshot (async median 62.47 ms vs baseline 70.50 ms, but the
    background snapshot then finishes ~10.8–23.7 ms after the response). A single worker also
    bounds background throughput: bursts of changed requests can queue behind one snapshot writer
    while slots drain.
    `--slot-save-path DIR` (`LOKI_SLOT_SAVE_PATH`, serve) enables manual
    `POST /slots/{id}?action=save|restore|erase` (optional `{"filename":"name.lokikv"}` body or
    `filename` query parameter, default `slot-<id>.lokikv`). Snapshots use a versioned `LOKI-KV1`
    format: 80-byte header (magic/version, CPU/GPU/hybrid backend kind + CPU-layer split, KV type,
    FNV-1a model/layout fingerprint, dimensions, source capacity, token count, payload size,
    FNV-1a checksum over header+payload), cached token ids and canonical per-layer f16/int8 KV rows
    for `0..tokens` (int8 scales stored per KV head; reliable for f32/f16/int8 KV on CPU, full GPU
    and hybrid). Filenames are sanitized to a single relative `[A-Za-z0-9._-]` name (no path
    separators or `..`); restores reject truncated/corrupt/oversized/mismatched files with clear
    errors without touching the slot, and validate model fingerprint, KV type, backend kind, layer
    split, dimensions, token ids, checksum and token count against engine capacity. Slot
    save/restore/erase require an idle non-empty slot: a request-owned slot returns
    `409 slot_busy`, an empty slot `409 slot_cache_empty`, `404` unknown slot, `400` invalid
    filename/snapshot/action or if `--slot-save-path` is not configured. A slot draining for
    background autosave is not immediately `409`: `save` waits for the queued/in-flight autosave to
    finish (preserving completed-request persistence), while `restore` (after validating the file)
    and `erase` cancel a queued autosave or wait for an in-flight one and supersede it (`restore`
    removes the slot's stale auto file). Because the worker releases the slot to the shared free
    list and wakes all waiters, a woken manual operation can still return `409 slot_busy` if
    another request or waiter claims the slot first. On the
    shared full-GPU KV pool, snapshots read/write only the target slot's slice (`kv_slot_off`).
  - **Continuous multi-slot batched GPU decode (full-GPU path):** when multiple full-GPU slots decode
    concurrently, their KV caches live in one shared pool (`slots × per-slot KV`) and their activation
    arena is shared; a condvar coordinator coalesces each decode step from 2–8 active slots into one
    multi-row forward (one leader encodes a single compute pass of ~195 dispatches for Qwen2.5 — the
    same pass count as solo decode — and all rows share each weight read). Per-row metadata (token,
    position, slot KV word offset) drives multi-row RoPE+KV-store, attention (f16 and int8 KV) and Qwen3
    Q/K RMSNorm shaders, plus fused multi-row Q/K/V and 256-thread gate+up+SwiGLU kernels whose per-row
    accumulation/reduction order retains the pre-`feat/dense-gpu-speed` 256-lane tree. Batched greedy
    outputs are byte-identical to the pre-change unbatched baseline on recorded prompts (the
    `md_*` shaders were not changed); solo decode now uses 32-lane warp-per-row reductions, so
    multi-slot `md_*` and solo decode are each deterministic but not bit-identical to each other at
    the logits level. A lone active slot runs the existing solo fused path immediately; a leader waits
    for a peer's in-flight solo step to finish so it joins the next batch, and peers that finish are aged
    out. Batching is enabled only for full-GPU runners when `--max-concurrency > 1` and the shared KV
    pool fits device buffer limits (`min(max_buffer_size, max_storage_buffer_binding_size)`,
    `kv_words × slots ≤ u32::MAX`); CPU, hybrid (`--gpu-layers N|auto`), single-slot runs (CLI `run`/
    `bench`) and oversized pools silently keep the unbatched per-slot path. Prompt caches stay per-slot.
- **Offload tiers today:** CPU mode reads the GGUF through mmap (demand-paged from disk to RAM, with
  shared page cache across slots); GPU mode keeps shared f16, f32 or q8_0 weights and per-slot packed
  f16 or int8 KV in VRAM, or a bounded GPU KV page pool with a disk tier when `--kv-page-dir` is
  set; `--gpu-layers N` splits layers between CPU and GPU for hybrid offload and
  `--gpu-layers auto` fits the most layers under `--vram-budget-mib`; `--device auto` falls back to
  CPU when full/hybrid GPU initialization fails (unless KV paging is requested). GPU quantized
  storage is Q8_0 per-row blocks (re-encoded from the dequantized weights at load time); MoE experts
  live in a sharded GPU pool backed by a host-authoritative LRU cache (`--moe-expert-cache-mib`):
  raw GGML blocks (28 types: original `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q4_0`/`Q5_0`, low-bit
  `Q2_K`/`Q3_K`/`MXFP4`/`IQ*`/`IQ1_*`/`IQ4_NL`, batch-2 `Q4_1`/`Q5_1`/`Q8_1`/`Q8_K`/`Q2_0`/`Q1_0`/
  `IQ3_XXS`/`IQ3_S`, batch-3 `TQ1_0`/`TQ2_0`/`NVFP4`/`PTQ1_0`; gate/up same type + any supported down type) are copied directly from the GGUF
  mmap on misses when `--moe-expert-format auto` (or
  `raw`) selects raw storage, otherwise experts are packed into `f16`/`f32`/`q8_0` (`auto` fallback
  or explicit packed format). Layer-pinned partial fast paths are implemented (Phase 2C-1);
  generic host RAM/disk expert tiers cover the standard CPU/hybrid/full-GPU MoE backends via the
  unified offload layer below, and GPU+disk MoE expert streaming is implemented in the standard
  GPU MoE engine (routers select experts; non-resident layer experts are prefetched from the NVMe
  pack through the overlapped prefetch ring into raw/packed GPU slots with I/O overlapped with
  compute and fail-stop error handling; see `docs/OFFLOADING.md`).
- **Unified tiered offload (`--offload-mode`, host RAM LRU, NVMe expert pack):** `offload.rs`
  provides `OffloadMode` (`auto|cpu|gpu|gpu+ram|cpu+gpu|gpu+disk|cpu+disk`), `OffloadPolicy`,
  `TierGeometry`/`TierPlan` and a pure roofline planner (active-byte route split across VRAM / host
  RAM / mmap-disk tiers, budget validation with clean `impossible offload plan (<mode>): ...`
  errors, 600 GB/s VRAM / 55 GB/s RAM / 32 GB/s PCIe / 14.7 GB/s NVMe constants, full-GPU MoE
  secondary host/disk tier planning and post-load reconciliation with actual MoE pool/ring
  residency). Every `ModelInfo` carries `offload: Option<TierPlan>` (also printed by `loki info`),
  and `serve /props` exposes `offload`, `offload_runtime` (MoE host/disk tier) and `dense_tier`
  (dense host LRU) when active.
  `host_cache.rs` adds a fallible byte-budgeted thread-safe LRU (`HostCache`, shared `Arc` entries,
  hit/miss/eviction/bypass stats) and a fallibly pre-allocated 4 KiB-aligned `HostSlabPool`.
  `dense_tier.rs` adds an explicit bounded host-RAM LRU for dense weight tensors (fallible exact
  copies, oversize bypass without copy, shared across slots, prefetch API) wired into dense
  decode/prefill/output-head matvecs for `gpu+ram`/`cpu+disk`/budgeted dense runs; without a budget
  dense still uses mmap/OS page cache and there is no background dense overlapped prefetch worker.
  `ram_budget.rs` detects physical RAM, derives RAM-aware automatic host budgets (`RAM/8` normal,
  `RAM/16` `--low-memory`, capped 16 GiB / 2 GiB; 1536/768 MiB on 12 GB), validates explicit
  budgets (50% / 25% caps), and coordinates process-wide host-tier claims across loaded engines via
  `GlobalHostBudget` (claims released on engine drop; 50% / 25% cap, hard cap 32 GiB, fallback
  8 GiB if RAM is unknown).
  `disk_stream.rs` adds block-aligned fixed-record `RecordStore` over `loki-io::OverlappedFile` and
  a bounded `PrefetchRing` (2–4 staging buffers, worker thread, batched overlapped IOCP reads, FIFO
  delivery, recycle-on-drop, cancel/shutdown). `expert_tier.rs` composes them into a shared
  `Arc<ExpertTier>` for standard MoE routed experts: exact raw `gate/up/down` slices from the host
  RAM LRU, or from a block-aligned `loki-experts.lokipack` in `--moe-expert-dir` through the
  prefetch ring, or from the GGUF mmap fallback; `new_deferred_disk` defers pack build/open on GPU
  paths until first disk prefetch/fetch. The standard GPU MoE engine (`gpu_moe.rs`) consumes the
  shared tier for `gpu+disk`, full-GPU `gpu`/`gpu+ram`/auto MoE host tiers, and hybrid GPU/CPU
  suffixes, prefetching non-resident layer experts in ascending route order and loading misses
  through identical slice packers (`pack_expert_slices`/`copy_expert_raw_slices`) for raw and
  packed storage. New global flags: `--offload-mode` (`LOKI_OFFLOAD_MODE`), `--ram-budget-mib`
  (`LOKI_RAM_BUDGET_MIB`), `--moe-host-cache-mib` (`LOKI_MOE_HOST_CACHE_MIB`, 0 disables),
  `--moe-expert-dir` (`LOKI_MOE_EXPERT_DIR`), `--prefetch-slots` (`LOKI_PREFETCH_SLOTS`, 2..=4)
  and `--low-memory` (`LOKI_LOW_MEMORY`). Explicit CPU-only modes reject `--device gpu` and GPU
  modes reject `--device cpu`; `--moe-expert-dir`/`--moe-host-cache-mib` require MoE; dense
  `gpu+disk` uses the existing paged-KV disk tier, while MoE `gpu+disk` requires `--moe-expert-dir`
  and streams experts from NVMe. Single-token decode, grouped batch prefill/verify (plus hybrid CPU
  prefixes) and GPU MoE waves dispatch routed experts through the tier with bit-identical tokens
  versus the mmap CPU/GPU paths. See [docs/OFFLOADING.md](OFFLOADING.md) for modes, pack format,
  minimum-RAM/VRAM/disk table, benchmarks and limits.
- **GPU page-cache & concurrency primitives (MFlashKV-inspired, pure Rust/WGSL):** `loki-engine`
  adds `gpu_lru` (a single-dispatch, single-workgroup GPU LRU directory with a device-side count,
  full-`u32` keys, replayable persistent buffers, and a read-only `view()`, equivalent to
  MFlashKV's PureLRU) and `page_cache` (a mapped staging ring with per-slot completion tracking,
  a fixed-size GPU page pool, a page-table consumer kernel, and serial / overlapped /
  prefetch-overlapped upload→compute pipelines). Disk pages are served by `loki-io`-backed
  fetchers: `BlockFileFetcher` reads one page (= 1..N contiguous 4 KiB blocks) per
  `AlignedFile::read_at`, `BlockWaveFetcher` batches pages through `IoLink`/`IoBatch`
  two-stage submit/finish waves with per-request `IoStatus` checks, and the native Windows
  `OverlappedPageFetcher` submits one multi-block overlapped read per page through
  `loki-io`'s IOCP `OverlappedFile` (fetch-only ~1.36 GB/s for 16 KiB pages and ~3.62 GB/s
  for 64 KiB pages on the Gen5 drive vs ~0.66 / ~0.62 GB/s for single-block waves); all feed
  `PagePipeline::overlapped_prefetch` on a prefetch thread. `loki-io` also provides an
  `OverlappedLink` wave engine and `OverlappedFile` async batch API (user-mode Win32 IOCP,
  zero extra dependencies; no kernel driver). MFlashKV/CUDA-style
  GPU-initiated NVMe I/O and CUDA-graph replay remain out of reach on Windows/wgpu (I/O is
  host-mediated, command buffers are re-encoded). See
  [docs/MFLASHKV_WINDOWS.md](MFLASHKV_WINDOWS.md) for semantics, design, the `loki-io`
  integration architecture, and RTX 4080 benchmarks (`cargo run --release -p loki-engine
  --example gpu_lru_bench`, `--example page_cache_bench`), and
  [docs/NATIVE_IO.md](NATIVE_IO.md) for the native IOCP/affinity layer, ownership
  invariants and measured IOCP-vs-threads numbers. The staging ring and `loki-io`
  container path also power the real paged/streamed KV cache above; see
  [docs/PAGED_KV.md](PAGED_KV.md).
- **Architectures:** `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral`, `qwen4exp`
  (Qwen4-35B-A3B, CPU and wgpu hybrid GPU backends; see the Qwen4exp note below and
  [docs/QWEN4EXP_CPU.md](QWEN4EXP_CPU.md) / [docs/QWEN4EXP_GPU.md](QWEN4EXP_GPU.md)), `mimo2` (hybrid sliding-window/full-attention MoE,
  GGUF-only; CPU backend and full-GPU/hybrid prefix backend; see the `mimo2` note below and
  [docs/MIMO2_CPU.md](MIMO2_CPU.md) / [docs/MIMO2_GPU.md](MIMO2_GPU.md)), `glm5-next` (GLM-5.3-Flash, CPU and
  wgpu hybrid GPU/prefix-hybrid backend, split GGUF shard sets; see the GLM5-next note below and
  [docs/GLM5_NEXT_CPU.md](GLM5_NEXT_CPU.md) / [docs/GLM5_GPU.md](GLM5_GPU.md)),
  `minimaxm31_sakura` (MiniMax-M3.1-Flash, CPU and GPU-hybrid backend, split GGUF shard sets; see the
  MiniMax-M3 note below and [docs/MINIMAX_M3_CPU.md](MINIMAX_M3_CPU.md)), `deepseek_v41`
  (DeepSeek-V4.1-Flash-1214 from legacy v3 `.ninfer` main + Engram companion containers, CPU
  (DeepSeek-V4.1-Flash-1214 from legacy v3 `.ninfer` main + Engram companion containers, CPU
  and explicit wgpu hybrid GPU backends; see the `deepseek_v41` note below and
  [docs/DEEPSEEK_V41_CPU.md](DEEPSEEK_V41_CPU.md) /
  [docs/DEEPSEEK_V41_GPU.md](DEEPSEEK_V41_GPU.md)), and `muse-glimmer` (Muse-Glimmer 1.5 30B
  dense text, CPU + wgpu GPU/hybrid prefix backend; see
  [docs/MUSE_GLIMMER_CPU.md](MUSE_GLIMMER_CPU.md) and
  [docs/MUSE_GLIMMER_GPU.md](MUSE_GLIMMER_GPU.md)).
- **Tokenizers:** GPT-2 byte-level BPE (with GPT-2 / Llama-3 / Llama-4/GPT-4o `llama4` / Qwen
  / GLM-4 / DeepSeek-V4.1 three-stage pre-tokenizer patterns) and `minimax-m2` two-stage patterns
  + optional NFC (plus BOS-literal dedup for templates that render BOS themselves), and
  SentencePiece (`llama`) vocabularies, including streaming UTF-8-safe decode.
- **Chat:** minijinja chat templates embedded in the GGUF (ChatML fallback) with a Python
  `json.dumps`-compatible `tojson` filter (arch-aware MiniMax default, explicit kwargs win) and
  loop controls, native rendering for the Qwen4, GLM-5.3-Flash, MiniMax and Muse-Glimmer
  `<|start|>`/`to=RECIPIENT` templates (Muse: reasoning strengths, no-thinking mode,
  tools/ATEM markup, `response_format`), Python method-callback mapping `.items()`/string methods
  without template rewriting, `ThinkParser` reasoning parsing for `...`, `<mm:think>...</mm:think>`
  and chat-gated initial reasoning (DeepSeek-V4.1 ` thinking`, GLM open thinking token), MiniMax
  XML tool-call parsing, and tool definitions passed to templates. `loki serve` adds native
  Muse-Glimmer ATEM output parsing (reasoning/content/end-turn/tool-call framing) and
  DeepSeek-V4.1 DSML tool-call parsing; the output of the engine itself remains markup.
- **Tool calling (Qwen/Hermes JSON, Qwen4/MiMo/GLM tagged arguments, MiniMax XML, Muse ATEM, DeepSeek DSML):**
  parses generated `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blocks (one or
  more calls, pretty or compact JSON, nested braces, escaped quotes; malformed blocks stay literal
  text) into OpenAI `message.tool_calls` with `finish_reason: "tool_calls"` and streaming
  `delta.tool_calls` chunks, and Anthropic `tool_use` content blocks with `stop_reason:
  "tool_use"` and streaming `content_block_start` / `input_json_delta` / `content_block_stop`
  events. The same block is accepted with tagged arguments, as Qwen4 and MiMo
  (`<function=NAME><parameter=KEY>VALUE</parameter></function>`) and GLM
  (`NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>`) write it, and with the doubled outer
  braces that Qwen2.5 copies from its template; values take the type of the tool's JSON schema.
  Architecture dispatch selects the other formats: `minimaxm31_sakura` uses the MiniMax XML
  parser (`<invoke name="...">` parameter elements, nested XML depth capped at 64),
  `deepseek_v41` uses the DSML parser (`<｜DSML｜ calls>`/`<｜DSML｜ function_calls>` with
  `<｜DSML｜ invoke name="...">` and `<｜DSML｜ parameter name="..." string="true|false">`;
  values are XML-entity unescaped, `string="true"` stays text and other parameters decode JSON
  with string fallback; malformed/unclosed blocks stay literal), and `muse-glimmer` uses the native
  ATEM output parser (`<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>/<|eot|>`):
  `to=self` bodies become reasoning (`reasoning_content` / Anthropic `thinking` blocks),
  other recipients become content, `<|eot|>` records end_turn, and valid
  `<atem:function_calls>` blocks become tool calls (invokes and parameters parsed leniently;
  malformed frames/blocks pass through literally; tools-disabled requests still strip ATEM
  framing and reasoning while keeping ATEM markup as content). `src/output.rs` implements both
  new parsers as one incremental state machine used for both streaming and non-streaming, so
  results agree across arbitrary chunk boundaries; tool-call blocks are buffered up to 1 MiB
  (larger blocks pass through literally), parameter/call counts are capped, and XML recursion is
  depth-limited where applicable. Parsing only runs when the request supplies non-empty `tools`
  and `tool_choice` is not `"none"` (except Muse envelope parsing, which always runs); assistant
  tool calls plus `role:"tool"`/`tool_call_id` (OpenAI) and `tool_use`/`tool_result` (Anthropic)
  history round-trips through the chat templates. Streaming and non-stream parsing produce the
  same remaining text whitespace: interior whitespace around stripped blocks is preserved, outer
  whitespace is trimmed when calls are found, and malformed blocks stay literal. A serve-side
  compatibility fallback rewrites supported Python string-strip calls (`.strip`, `.lstrip`, or
  `.rstrip` with no argument or one literal `'\n'`, `"\n"`, `' '`, or `" "` argument, outside Jinja
  string literals and `{# ... #}` comments) to the Jinja `trim` filter when minijinja reports the
  missing string method; `trim` is stronger than Python's exact strip (it trims all surrounding
  whitespace, and both ends for `lstrip`/`rstrip`), and other method/argument forms still fail with
  a template error.
- **Constrained JSON output:** OpenAI `/v1/chat/completions` accepts `response_format`
  `{"type":"text"}` (default/unchanged), `{"type":"json_object"}` (exactly one top-level JSON
  object), and `{"type":"json_schema","json_schema":{"name":...,"schema":{...},"strict":...}}`
  (or the schema object directly under `json_schema` when no `schema` key is present). Generation
  masks logits at each step against a compiled incremental JSON parser/validator
  (`loki-engine/src/grammar.rs`), using cached raw per-token byte pieces from the tokenizer and
  per-grammar-state allowed-token bitsets (`JsonConstraint`, `JsonState`, `JsonTokenMasker`).
  Supported schema keywords: `type` (`object`/`array`/`string`/`integer`/`number`/`boolean`/`null`
  or a union array of those), `properties`, `required`, `additionalProperties` (boolean, default
  true), `items` (single schema), and primitive-only `enum`/`const`; `title`, `description`,
  `$schema`, `default`, and `examples` annotations are ignored. Unsupported keywords (`$ref`,
  `$defs`, `pattern`, `format`, `anyOf`/`oneOf`/`allOf`, numeric/length/item bounds, etc.),
  non-primitive `enum`/`const`, non-object schemas, conflicting `required`/`additionalProperties`,
  more than 64 properties or required keys per object, property or `required` names longer than
  256 UTF-8 bytes, `enum`/`const` literals longer than 4096 canonical bytes (or `enum` literals
  totaling more than 64 KiB of canonical bytes in one schema), and nesting beyond 32 levels return
  `400 invalid_request_error` listing the supported keywords. A thinking model thinks first:
  the constraint starts after its closing thinking tag, the thinking is returned as
  `reasoning_content` and counts towards `max_tokens`; `enable_thinking: false` answers at
  once. EOS/stop tokens are masked until the
  value is complete; standalone structural whitespace tokens are also masked so models cannot stall
  on newlines/indentation, and generation stops immediately with `finish_reason: "stop"` once the
  top-level value completes (`length` if the token budget truncates before completion). Structured
  requests cannot be combined with `tools`, non-empty `stop`, or `max_tokens: 0` (all `400`). Muse-Glimmer and
  DeepSeek-V4.1 also read the schema in their system message; other models only follow the
  constraint, so name the wanted fields in the prompt. Both non-stream and SSE streaming are supported.
  Constrained requests ignore the prompt-lookup and draft-model drafters (they take the masked non-speculative loop, so
  `--speculative prompt|auto|draft` still works transparently and produces the same output as
  `--speculative off`, with `speculative_rounds: 0`).
- **OpenAI logprobs + `logit_bias`:** `/v1/chat/completions` accepts `logprobs: true` with optional
  `top_logprobs` (`0..=20`, requires `logprobs: true`), and `/v1/completions` accepts legacy
  `logprobs` (`0..=20`; `0` = chosen token only, `N` = top N). Non-stream and SSE streaming both
  return per-generated-token chosen token text/bytes, log probability, and top-N alternatives
  (chat `choices[0].logprobs.content` entries `{token, logprob, bytes, top_logprobs}`; legacy
  completions `{tokens, token_logprobs, top_logprobs: [map token→logprob], text_offset}` with
  `text_offset` as Unicode scalar (character) offsets into the choice text, including the echoed
  prompt when `echo:true`, matching legacy OpenAI/vLLM `len(str)` semantics). Logprobs are the
  **log-softmax of the effective logits after logit bias, JSON
  grammar mask, and repetition/frequency/presence penalties, before temperature/top-k/top-p/min-p
  truncation**; the chosen token is always included in the top list when `N > 0` (replacing the
  lowest-ranked entry if it ranks below N; sorted descending, ties by ascending token id).
  `logit_bias` on OpenAI chat and completions is a JSON object mapping canonical decimal token-id
  keys (ASCII digits, no leading zeros except `"0"`, so `"01"` cannot alias id 1) to finite numeric
  biases in `[-100, 100]`; ids are validated against the vocabulary, and biases are applied to raw
  logits before JSON grammar masking (**mask-after-bias**, so a positive bias cannot resurrect a
  grammar-disallowed token) and before penalties/sampling. Invalid/non-canonical keys, invalid
  values/ranges, out-of-range token ids, and invalid `top_logprobs`/`logprobs` return
  `400 invalid_request_error`. The engine's `GenerateRequest.logit_bias` validation likewise
  rejects non-finite/out-of-range values and duplicate token ids (which could otherwise stack past
  ±100).
  The prompt-lookup and draft-model drafters are disabled when `logit_bias` is non-empty or
  logprobs are requested; next-token prediction is not.
  Streaming logprob entries are attached to content/reasoning chunks (or emitted in a dedicated
  logprobs-only chunk when token text is swallowed by tool markup) without changing content text.
- **Sampling:** temperature, top-k, top-p, min-p, repetition / frequency / presence penalties,
  deterministic seeds, stop strings and stop token ids, `ignore_eos`, `logit_bias`.
- **Server:** OpenAI `/v1/chat/completions`, `/v1/completions`; Anthropic `/v1/messages`,
  `/v1/messages/count_tokens`; llama.cpp `/completion`, `/completions`, `/tokenize`, `/detokenize`,
  `/apply-template`, `/props`, `/slots`, `/metrics`, `/health`, `/v1/models`, `/v1/load`, `/stats`,
  `/v1/cache/clear`. SSE streaming with keep-alive, optional API-key auth, request-id headers, and
  `503 model_loading` while weights load.
- **CLI:** `loki run | serve | download | models | devices | info | inspect | tokenize | chat |
  bench | quantize | convert`, with a curated catalog of small GGUF models, a resumable Hugging
  Face downloader, and a GGUF re-quantizer (`loki quantize <model> --to <type|recipe> [--fallback
  TYPE] [--output PATH] [--force]`) covering every live GGML target type plus mixed recipes
  (`q4_k_m`, `q4_k_s`, `q5_k_m`, `q5_k_s`, `q3_k_m`, `q3_k_s`).
  `run`/`serve`/`bench`/`info`/`tokenize`/`chat` accept a GGUF file (single or split shard path),
  a split GGUF shard directory, a SafeTensors file, a PyTorch
  `.bin` file, a Qwen4 legacy v3 `.ninfer` container, or a Hugging Face model directory (plus
  catalog ids/file names for GGUF entries).
  `loki inspect <path> [--json]` prints a JSON-serializable `ModelReport` (format, container,
  architecture, name, tensor/param counts, dtype histogram, shards, resources, loadable, hint,
  warnings) using headers only, including split GGUF (`container: "gguf-sharded"`, shard list,
  merged totals, `loadable: false` hint for architectures without adapters such as
  `minimaxm31_sakura`; `glm5-next` reports `loadable: true`),
  legacy v3 `.ninfer`, legacy GGML and ONNX report variants.
  `loki convert <src> -o out.gguf [--to gguf] [--quant copy|f32|f16|bf16|q8_0|q4_k_m|...]
  [--force]` converts SafeTensors/PyTorch `.bin` files, HF directories, split GGUF shard
  sets/shard directories (merged into a single GGUF) or canonical Qwen4
  `.ninfer` containers into a single GGUF with streaming writes; `copy` is byte-identical, other
  targets cast/re-encode rows (rows whose source/target/f32 scratch exceed 8 MiB are rejected
  clearly), keep the block-aligned source quantization for incompatible quantized rows, fall back
  to F32 only for incompatible unquantized rows, and print preflight size/fallback estimates before
  writing plus fallback records (`requested`/`actual`/`reason`). Single-file GGUF inputs remain
  rejected as already-GGUF (use `loki quantize`); split GGUF inputs are accepted and merged.
  Global `--max-materialize-mib MIB` sets the direct-load and convert budget for PyTorch deflated
  storage / non-contiguous gathers and legacy v3 materialized transforms (planned convert tensors
  stream without materializing).
  `ModelInfo` (and `/props`) include `format`
  (`"gguf"`/`"safetensors"`/`"torch_bin"`/`"legacy_v3"`/`"hf-dir"`)
  and synthesis `warnings` (each container warning included once).
- **Qwen4exp (`qwen4exp`, Qwen4-35B-A3B) CPU and wgpu hybrid GPU backends:** validation of the required
  geometry/schedule/tokenizer metadata (53 keys; optional `general.name`/`file_type`/
  `quantization_version` validated when present, other auxiliary/split keys ignored, unknown
  `qwen4exp.*` keys rejected) and the 912-tensor layout including checked full-file byte-range
  checks, 40 text layers (30 gated-delta-rule linear-attention + 10 indexed
  sparse-attention at 3, 7, ..., 39) plus the parsed/validated nextn block 40, hidden 2048,
  vocab 248,320, context 1,048,576, 16 query / 2 KV heads at head dim 256 with partial RoPE on
  64 dims, 256 routed experts top-8 + shared expert per block, 4-stream hyper-connections
  (low-rank 256), and a 16-head hashed n-gram PLE table (Q5_0 in GGUF files or Q8_0 from legacy
  v3 containers, 160,003,584 rows) on block 1.
  The CPU runner uses the existing quantization kernels for Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/BF16/F32,
  f32 per-slot GDN conv/delta state, f32 sparse KV + indexer block pools and PLE history.
  The wgpu hybrid runner (`--device gpu|auto`, `--gpu-layers all|auto|N>=40`; default on machines
  with an adapter) executes embedding, hyper-connections, GDN recurrence, QSA attention/indexer
  (including GPU top-k block selection and attended-position construction), PLE projections/gating/
  convolution, shared expert and rank-batched raw Q4_K/Q5_K/Q6_K/Q8_0 routed experts on the GPU
  through VRAM-resident dense weights (2.89 GiB), f32 state (83.73 MiB at capacity 512), an LRU
  routed-expert VRAM cache (default exact 8.00 GiB / 3,731 slots via `--moe-expert-cache-mib` or
  `--vram-budget-mib`; default budget 12,288 MiB) and a batched-prefill expert buffer
  (`batch_active_expert_bytes`, 147.3 MB at 8 tokens x top-8). Router softmax/top-k/renormalization
  runs on the GPU with only a compact top-k index readback per layer; batched prompt prefill
  processes up to 8-token chunks with batched dense GEMMs, batched hyper-connection/GDN/QSA/
  attention/combine kernels and batched routed-expert ranks (dense indexer budget only; sparse
  positions fall back to the sequential path). The 14.08 GB PLE n-gram table stays in host
  RAM/mmap and is gathered on the CPU together with expert-cache staging decisions.
  `ModelInfo.qwen4exp.gpu` reports the layout honestly (`full_gpu: false`, `hybrid: true`, exact
  VRAM/host bytes, per-slot state/scratch/active-expert/batch-active-expert bytes and GPU/CPU op
  lists). Exact-size cache chunks, full budget accounting, device buffer/binding/u32-limit
  validation and wgpu error-scope handling convert oversize/invalid configurations into clean
  `UnsupportedFeature` errors. Measured RTX 4080 release (same-session before/after): warm France
  prefill **~58 tok/s** (597-600 ms vs 874-890 ms baseline, ~32% faster), warm France decode
  **~37 tok/s** (26.6-27.0 ms vs 28.5-30.0 ms baseline), Eiffel prefill ~23-25 tok/s (~22% faster),
  15-token Eiffel decode ~20.6 tok/s uncontended (one contended 14.3 tok/s; overlapping/unchanged, miss/upload-bound) with identical greedy tokens
  (run range; shared-GPU caveat); details and remaining TODOs in
  [docs/QWEN4EXP_GPU.md](QWEN4EXP_GPU.md).
  Canonical Qwen4 legacy v3 `.ninfer` containers load directly through `loki-formats` into the
  same validated `qwen4exp` backend (`ModelInfo.format = "legacy_v3"`, 13.61 GiB materialized;
  measured release parity with the Q5_0 GGUF checkpoint: identical greedy France `Paris` + stop
  248,046 and identical 64-token Eiffel stream) and convert with `loki convert`; other legacy v3
  architectures are inspect-only.
  `loki info` adds a `qwen4exp` summary and `file_bytes` and reports the actual `f32` KV type
  (serve `/props` follows); `loki run`/`serve` work with the
  default CPU path (backend label `cpu (qwen4exp)`), the `qwen4` tokenizer pre-tokenizer and
  native chat-template rendering (thinking-off prefix, reasoning/tool handling, and
  template-compatible JSON spacing/key-order/literal UTF-8 for tools and tool calls), and stop
  ids 248,046 + 248,044. `--device cpu` keeps the CPU path (backend label `cpu (qwen4exp)`);
  `--device auto` selects the wgpu hybrid runner when an adapter is visible and falls back to
  CPU otherwise. `--kv-type int8`, paged KV, `--prompt-cache-dir`/snapshots,
  separate draft models on the GPU, MoE expert format/fast-path and
  non-default GPU weight-format flags, and partial GPU offload (`--gpu-layers N` with `1 <= N < 40`)
  remain deferred and rejected with clear `UnsupportedFeature` errors. `loki info`/
  `loki tokenize` validate on CPU and clear GPU-only flags; the hybrid layout is reported by
  `run`/`serve` `/props`. Verification results, measured CPU throughput and the documented
  near-tie divergence are in [docs/QWEN4EXP_CPU.md](QWEN4EXP_CPU.md); the hybrid GPU coverage
  table, options, layout and measured GPU-vs-CPU numbers are in
  [docs/QWEN4EXP_GPU.md](QWEN4EXP_GPU.md).
- **Muse-Glimmer 1.5 30B (`muse-glimmer`, dense text) CPU + wgpu GPU/hybrid backend:** strict validation of the 14
  required `muse-glimmer.*` architecture keys plus tokenizer metadata (`gpt2`, `llama4`, token
  array length) and the exact `3 + 14 * 52 = 731`-tensor inventory (names/shapes/F32 norms,
  supported quantized matrix types, full-file byte ranges; unknown `muse-glimmer.*` rejected,
  optional `atomic.*`/`quantize.*` ignored). 52 blocks: 39 sliding-window attention layers
  (window 2,048, interleaved RoPE theta 500k in stored GGUF layout) and 13 full-attention NoPE
  layers at 3, 7, ..., 51; GQA 32 query / 2 KV heads × 128, per-head QK scaleless RMSNorm with
  stored 3.87/1.0 gains, sigmoid attention gate, centered RMSNorm gains stored as `1+w`, post
  norms eps 1e-8, SwiGLU FFN, untied head with logit scale 0.1961161345243454 then 20·tanh
  softcap. The CPU runner uses f32 activations/residual/KV with bounded sliding rings
  (`min(capacity, 2048+64)` rows per sliding layer) and safe rewind; a refused far rewind falls
  back to a full prefill. The unchanged CPU path reports `ModelInfo.muse_glimmer` geometry,
  `kv_type = "f32"` and backend `cpu (muse-glimmer)`. The wgpu/WGSL **GPU/hybrid runner**
  (`crates/loki-engine/src/muse_glimmer/gpu.rs` + `shaders/muse_*.wgsl`, `--device gpu|auto`,
  `--gpu-layers N|auto|all`, `--vram-budget-mib`) executes token embedding, raw
  IQ4_XS/Q5_K/Q6_K/F32 dense GEMVs (Q/K/V and gate/up fused when storage types match), norms,
  per-head QK norm, interleaved RoPE on sliding layers only, f32 full/sliding-ring GQA
  attention, sigmoid gate, SwiGLU, post-norm residuals and (full GPU) final norm + untied Q6_K
  head + softcap; a hybrid prefix hands the residual stream to `MuseGlimmerRunner` owning only
  tail-layer KV and the unchanged CPU tail/final head. The automatic planner accounts padded
  weights + aux + KV for all slots + per-slot scratch with 10% headroom (default 14,336 MiB for
  Muse-Glimmer; real IQ4_XS artifact selects 50/52 layers ≈12.65 GiB weights on a 16 GB card;
  `--vram-budget-mib 12288` selects 42/52), checks per-buffer adapter limits for the embedding,
  per-layer/fused matrices and the full-GPU head (falling back to a shorter prefix when the head
  does not fit), flushes wgpu weight-upload staging every 256 MiB, and reports a clean
  `EngineError` on budget/OOM failures via validation/OOM error scopes around shared, per-slot
  and forward GPU work (omitted-budget `Device::Auto` automatic-plan OOM retries with a halved
  prefix; persistent OOM names the 16 GB-card default mismatch); CPU fallback for `--device auto`
  happens only on adapter unavailability. `ModelInfo.muse_glimmer.gpu` reports the `gpu`/`hybrid` layout (`kv_bytes_gpu`
  per slot, `kv_bytes_gpu_total` × slots, `kv_bytes_cpu`, scratch/aux, budget, ops) and serve
  `/props` includes it; `kv_cache_bytes_at` matches the exact GPU+CPU per-slot allocations.
  `ModelInfo.offload` stays `None` for Muse and `RunnerBackend::gpu_layers` reports the actual
  GPU prefix; `--gpu-layers all`/omitted/`auto` all use the Muse planner (`all` is the
  default-compatible CPU no-op), while explicit `N` forces a prefix/full GPU.
  `loki info`/`tokenize` use the CPU validation probe (GPU flags cleared, no GPU layout);
  `loki-cli` removed GPU-capable architectures (`qwen4exp`, `mimo2`, `muse-glimmer`,
  `deepseek_v41`, `glm5-next`) from the explicit `--gpu-layers` CPU-only guard (only
  `minimaxm31_sakura` remains). Synthetic F32/quantized parity tests
  assert `< 1e-4` (measured ~5.9e-7 F32 / ~2.2e-6 quantized; odd-row vocab-65/FFN-49 and
  hidden-512 multi-block quantized embed/head fixtures; planner matrix/head buffer-limit test;
  error-scope and card-mismatch OOM unit tests); real RTX 4080 release runs (single runs, ctx 512) measured hybrid 50/52 layers decode
  ~11.8-12.3 tok/s cold / ~7.8-12.7 tok/s warm cached rerun, chat prompt 16.2-17.6 tok/s, exact
  CPU/GPU greedy tokens; see [docs/MUSE_GLIMMER_GPU.md](MUSE_GLIMMER_GPU.md). The `llama4` pre-tokenizer, BOS-literal dedup, EOS
  200001 + EOT 200008 stops (EOM 200007 is not a stop), and a native renderer for the embedded
  Muse-Glimmer chat template (reasoning strength 8/32/256/512 with `minimal`/`max` aliases,
  no-thinking level 8 with closed empty `to=self` message, system rewrite, tools/ATEM/namespaces,
  `response_format`, escaping, tool results) are implemented. Prompts go through the layers in
  passes of up to 256 tokens on the GPU and 128 on the processor. `loki serve` parses ATEM
  output into reasoning/content/tool calls, and `loki run` and `loki chat` into thoughts (stderr)
  and answer (stdout) unless `--raw` is given. DFlash2 drafting, speculation on the GPU,
  int8 KV and HF SafeTensors/PyTorch mapping are deferred.
  Verification details, tiny-model HF parity, measured real-artifact timings and gated tests are
  in [docs/MUSE_GLIMMER_CPU.md](MUSE_GLIMMER_CPU.md) and
  [docs/MUSE_GLIMMER_GPU.md](MUSE_GLIMMER_GPU.md).
- **`mimo2` (hybrid sliding-window/full-attention MoE) CPU + GPU/hybrid backend:** strict validation of 32
  required metadata keys (22 `mimo2.*` architecture keys, 8 tokenizer keys + `general.architecture`/
  `general.type`; optional `general.name`/`file_type`/`quantization_version` and optional
  `add_bos_token`/`add_eos_token` default false) covering 51 blocks = 48 text layers + 3 validated,
  non-executed NextN/MTP blocks; 9 full-attention blocks with 4 KV heads and 39 main
  sliding-window blocks with 8 KV heads + attention sinks; hidden 4096, vocab 152,576, dense FF
  16,384, 64 query heads, 192/128 QK/V head dims, partial RoPE on 64 dims with theta 1e7 full /
  1e4 sliding, sliding window 128 previous tokens = 129-position span, value scale 0.707, 256
  routed experts top-8 with sigmoid gating + selection bias, expert width 2,048, no shared expert.
  The GGUF header is authoritative where older published configs diverge (RMS epsilon 1e-6, not
  1e-5; full RoPE theta 1e7, not 5e6); unknown `mimo2.*` keys (the reference header has exactly
  the 22 keys, no vision/audio keys) are rejected; tokenizer metadata requires GPT-2 BPE, `qwen2`
  pre-tokenizer, 152,576 tokens, 151,387 merges, eos 151,645, pad 151,643, add_bos/eos false,
  special tokens, non-empty chat template. The derived 508-tensor inventory (fused `attn_qkv` rows
  `[Q | K | V]`; norms/sinks/router F32; supported block-aligned matrix storage types with Q3_K
  gate/up + Q4_K/Q5_K down experts in the reference file; checked full-file byte-range bounds;
  `validate_tensor_directory` for header-only validation). `loki info` adds a `mimo2` summary,
  `file_bytes`, a warning that NextN blocks are not executed and the actual `f32` KV type (serve
  `/props` follows; `Mimo2Runner::kv_type()` returns `KvCacheType::F32`, an internal variant not
  accepted by `--kv-type`); CPU backend label `cpu (mimo2)`, GPU/hybrid labels
  `gpu (mimo2, ...)` / `hybrid (mimo2, ...)` with `ModelInfo.mimo2_gpu`. The tokenizer uses the existing `qwen2`
  pre-tokenizer; chat templates render via minijinja with a custom Python-compatible `tojson`
  filter registered globally (defaults follow Python `json.dumps` `ensure_ascii=true` for
  non-MiniMax templates; MiniMax-M3 templates default bare `tojson` to `ensure_ascii=false`,
  with explicit kwargs winning for both, literal
  `<>&'` with no HTML escaping, Python separators; `indent` accepts none/bools-as-int/widths) and
  match the golden France (19 ids), thinking-off (21 ids), tools (92 ids) and assistant-history
  (36 ids) renders. Goldens: tiny fp32 reference logits match to 2.38e-7 max abs error across 8
  positions crossing the sliding ring; quantized synthetic coverage runs Q8_0/Q3_K/Q4_K/Q5_K
  weights against a dequantized F32 twin (max diff 0) and an independent f64 expert-slicing
  reference across all four experts (hidden 512 / expert width 256 row-stride check with
  per-expert perturbations); `Mimo2Runner::new` rejects invalid hand-built configs. The GPU/hybrid
  backend (`--device gpu|auto`, `--gpu-layers all|auto|N|0`, `--vram-budget-mib`,
  `--moe-expert-cache-mib`, `--host-expert-cache-mib`, `--mimo2-prefill-chunk`, `--moe-expert-format auto|raw`,
  `--moe-fast-path auto|off`) runs
  embeddings, QKV/attention/RoPE/KV/dense FFN/output head in WGSL on raw Q8_0/F32 weights and
  routed raw Q3_K gate/up + Q4_K/Q5_K down experts through a sharded VRAM cache +
  a host-RAM expert tier that the CPU evaluates (default: available RAM minus a reserve, see
  [DECODE_PERFORMANCE.md](DECODE_PERFORMANCE.md)), with batched chunked prompt prefill (16-token default,
  `prefill_chunk` 1..=32), GPU top-k router selection (`mimo2_route.wgsl`) and fused RoPE+KV
  store; synthetic GPU parity is 2.68e-7 (tiny F32) / 4.47e-8 (quantized) max abs
  logits, batched prefill matches sequential within 1.49e-8 (and CPU 2.98e-8; hybrid batch
  0.0; F32-dense batch 7.45e-9), real single-token GPU vs CPU cosine 0.9999999995 (max diff
  7.95e-4), and greedy France returns `Paris` on full GPU, `--gpu-layers auto`, and hybrid
  `--gpu-layers 47`; previous-pass measured on RTX 4080: load 3.3-9.5 s, 21-token prompt
  prefill 15.5-19.8 s warm (33-44 s first-touch), decode ~1.0 tok/s reported with
  `--ignore-eos --max-tokens 5` (warm loop 0.55-0.95 s/token), vs the recorded CPU 136.9 s
  cold prefill / ~0.2 tok/s (the real checkpoint was externally removed before the pass-2
  batched-prefill/host-cache work, so pass-2 real-model timing was not re-run; pass-2
  synthetic 32-token microbench is release-test-binary 14.45 ms (2,215 tok/s) sequential vs
  1.95 ms (16,430 tok/s) batched-16 (7.42x; debug test binary 7.6-8.1x)). `--kv-type int8`, paged KV,
  `--prompt-cache-dir`/snapshots and audio remain deferred and rejected with clear
  `UnsupportedFeature` errors; CPU speculative decoding (prompt-lookup / draft GGUF) is
  supported while GPU/hybrid falls back to standard decode. NextN/MTP blocks are validated but
  not executed. Real-checkpoint tests are env-gated by `LOKI_MIMO2_MODEL`: a header-only test runs on the final file or a header-complete
  `.incomplete` download (raw 22-key metadata/values, 508-tensor directory, real tokenizer/chat
  goldens, option rejection; verified on a partial prefix during download and on the complete
  file), while complete-file tests require the exact 151,608,437,152-byte file (Engine load,
  summary, greedy France `Paris` check; verified with token `[59604]` / `"Paris"` / `Stop` and
  release CLI inspect/info/tokenize/run sanity; plus an env-gated GPU greedy test that reports
  prompt/decode statistics). Details in [docs/MIMO2_CPU.md](MIMO2_CPU.md) and
  [docs/MIMO2_GPU.md](MIMO2_GPU.md).
- **GLM5-next (`glm5-next`, GLM-5.3-Flash) CPU + wgpu hybrid GPU backend:** loads split or
  single-file GGUF checkpoints through the split-aware `GgufFile`; validates 41 `glm5-next.*`
  geometry keys and 12 tokenizer keys (reference 46 blocks, hidden 4,096, vocab 154,880, context
  1,048,576, 45 text layers + validated NextN/MTP block 45; text-only 45-block conversions with
  `nextn_predict_layers = 0` and 45-entry per-block tables are accepted, layer mixer schedule 34
  KDA / 11 MLA, KDA 64x128 conv kernel 4 lower bound -5, MLA q-LoRA 1,536 / kv-LoRA 512 / NoPE
  256+256, 32x128 indexer kpool 4 top-k 2,048, mHC 4 streams 20 Sinkhorn iterations eps 1e-6, 288
  experts top-8 + 1 shared expert width 2,048, gating function 2, scale 2.5, normalized weights,
  group count 1, 46-entry clamp tables; unknown `glm5-next.*` keys rejected) and the exact
  1,412-tensor inventory (1,383 for text-only conversions; F32-only norms/small
  vectors/conv/router/aux tensors, supported matrix quantization with block-aligned columns,
  expert gate/up same type, split-aware byte-range checks). The CPU runner executes 4-stream mHC
  collapse/Sinkhorn/combine, KDA recurrent layers, absorbed NoPE MLA attention with the DSA
  indexer (4-token learned key pooling, top-512 groups, always-selected unfinished tail), dense
  clamped SwiGLU on layers 0-2 and MoE on layers 3-44; block 45 is validated but skipped and
  reported in `warnings`. `loki info` adds a `glm5_next` summary, backend `cpu (glm5-next)`,
  `file_bytes` and `f32` KV type (`Glm5NextRunner::kv_type()` returns `KvCacheType::F32`) for the
  per-slot f32 KDA/latent/indexer state; tokenizer pre-tokenizer `glm4`, native chat template
  rendering (reasoning effort, `clear_thinking`, tools, tool-call history sorting, numeric/string
  tool-call id matching, template-like errors for invalid function/name), thinking-aware
  streaming parser and stop ids 154,820 + 154,827 + 154,829 are wired into the normal
  engine/CLI/serve paths. The wgpu/WGSL GPU and prefix-hybrid backend
  (`crates/loki-engine/src/glm5_next/gpu.rs`, shaders `glm5_gemv.wgsl`/`glm5_ops.wgsl`) adds
  `--device auto|gpu`, `--gpu-layers all|auto|N|0` (first N layers on GPU + unchanged CPU tail),
  `--vram-budget-mib`, `--moe-expert-cache-mib`, `--host-expert-cache-mib` (or the
  `--moe-host-cache-mib` alias), `--moe-expert-format auto|raw` and `--moe-fast-path auto|off`:
  raw `Q8_0`/`F32`/`Q3_K`/`Q4_K`/`Q6_K`/`IQ3_XXS`/`IQ4_XS` dense/per-head/head kernels, all
  mHC/KDA/MLA/indexer/MoE/router/combine ops and per-slot state on the GPU (exact
  `SlotState::layer_byte_size` layout), VRAM expert cache + host-RAM expert tier evaluated by the CPU, GPU route selection with top-8 index readback per MoE layer, reported in
  `ModelInfo.glm5_next.gpu`, serve `/props` `glm5_next`, and the `gpu (glm5-next gpu: ...)` /
  `hybrid (glm5-next ...)` labels; `ModelInfo.offload` is `None` for `glm5-next` (matching
  Muse/DeepSeek); `--device auto` falls back to the CPU runner only when no adapter is available
  (rejecting explicit GPU-only budget/cache/format flags on fallback). Real-checkpoint parity:
  GPU/CPU greedy raw `Hi` token `[154822]`,
  identical top-3 `[154822, 315, 304]` and logprob ≈ -0.000108; R1 19-token chat prompt greedy
  prefix `[785, 1196, 374, 10156]`. On the CPU path (`--device cpu` / `--gpu-layers 0`) explicit
  GPU layers, `Auto`, GPU budget/cache/format options and `--host-expert-cache-mib` are rejected
  with `UnsupportedFeature` errors prefixed `glm5-next:`. Deferred on both paths: int8 KV, paged
  KV, snapshots, MTP/NextN block 45 execution/drafting, packed GPU weight formats and GPU+disk
  expert packs. CPU speculative decoding (prompt-lookup / draft GGUF) is supported;
  the GPU/hybrid runner falls back to standard decode. Verification, reference tiny-model parity, operator goldens, synthetic
  quantized GPU/hybrid parity, kernel-unit tests, budget/eviction/rewind tests, **independent
  real-weight parity** (pinned fixture `tests/fixtures/glm5_next/real_weight_parity.json`;
  layer-0 mHC/KDA, layer-3 MLA absorption + sparse indexer selection + MoE router/8 experts,
  dense MLP, final norm/head; max abs <= 8.6e-6, top-20 head ids identical), `[gMASK]`
  raw-prompt diagnosis, state-size formulas and measured CPU/GPU timings are in
  [docs/GLM5_NEXT_CPU.md](GLM5_NEXT_CPU.md) and [docs/GLM5_GPU.md](GLM5_GPU.md).
- **DeepSeek-V4.1-Flash-1214 (`deepseek_v41`) CPU backend:** legacy v3 text container
  (`DeepseekV41ForCausalLM`/`deepseek_v41`) plus an externally attached Engram table companion
  (`DeepseekV41EngramTable`/`deepseek_v41_engram`, IQ4_NL 768,022,850 rows x 256, `NFNGHOT1`
  hot profile) synthesize one read-only virtual GGUF over two mmaps: 1037 consumed bindings
  (962 text + 75 inert DSpark) + 2 virtual Engram tensors = 1039 tensors, 0 bytes materialized,
  the 299 vision bindings open apart, for image input. Container/engine validation enforces canonical geometry (40
  layers, hidden 5120, vocab 129,280, 64 heads x 512 with rope tail 64, q/o LoRA 1280/1024 with
  8 groups, window 128, ratios `[0,0,2x18,1x20]`, KV sources 2/8/14/20, index sources
  2/8/14/20/24/28/32/36, candidate source 20 / 2048 blocks of 8, indexer 32x128 top-512, 384
  experts top-6 + shared, mHC 4 streams / 20 Sinkhorn iterations, Engram layers 1/14 with
  validated primes/offsets/multipliers summing to 384,006,168 + 384,016,682 rows, RoPE theta
  10000 / compressed 160000 YaRN 16x) and rejects unknown config keys or `engram_max_ngram_size=0`
  even with `engram_layer_ids: []`. Companion resolution validates `engram/table`
  shape/type/bytes and the `NFNGHOT1` profile, collects all valid matching siblings (more than one
  is an ambiguity error naming candidates), requires the companion `table_sha256` to match when
  declared by the main container (missing/mismatched rejected; the real pair shares digest
  `7deeffdb...267407e`), and carries the validated `EngramCompanionInfo` in
  `OpenedModel.engram_companion` so the hot-profile scan runs once. `--no-engram` skips companion
  discovery/validation entirely (even an explicit path); ambient `LOKI_ENGRAM_TABLE`/
  `LOKI_DEEPSEEK_V41_ENGRAM`/`LOKI_NO_ENGRAM` apply only to DeepSeek-V4.1 mains (explicit
  `--engram-table` on GGUF/Qwen4 still errors). The CPU runner implements mHC Sinkhorn blocks with
  identity layer-0 `pre_mix` reset on every token, sparse compressed attention (ratio 1/2
  compressors, shared latent KV sources, FP8 window KV, FP4 compressed/index keys), two-level
  indexer + candidate-block prefilter + top-k reuse, attention sinks, grouped FP8 output
  projection, sqrt-softplus top-6 MoE with clamps and shared expert, Engram hash/lookup/gate at
  layers 1/14 with a raw hot-row cache (default 2048 MiB budget; exact fallible reservation,
  clamped to table rows/`u32::MAX`, FIFO slot reuse), and f32 latent slot state with no
  persistent `pre_mix` (~61.3 MiB at 8192). `Engine::load_with_engram(path, options,
  &DeepSeekLoadExtras { engram_table, engram_cache_mib, expert_cache_mib, no_engram,
  prefill_chunk, expert_io_threads })` keeps `EngineOptions` unchanged; `KvCacheType::F32` is
  reported internally (`kv_type="f32"`, label `f32 (latent)`; default `--kv-type f16` accepted,
  int8 rejected). CLI adds `--engram-table`/`LOKI_ENGRAM_TABLE`/`LOKI_DEEPSEEK_V41_ENGRAM`,
  `--no-engram`, `--engram-cache-mib`, `--expert-cache-mib`, `--prefill-chunk`,
  `--expert-io-threads` (on the CPU path expert budget/threads are recorded only: routed
  experts use mmap demand paging). `loki info` adds a `deepseek_v41` summary. The explicit
  wgpu hybrid GPU runner (`DeepSeekV41GpuRunner`, selectable with `--device gpu|auto` and
  `--gpu-layers all|auto`; `--gpu-layers 0`/`--device cpu` keep the unchanged CPU runner)
  executes the full 40-layer text forward in WGSL: dense raw/F32 GEMVs, mHC/Sinkhorn, norms,
  plain/YaRN RoPE, FP8/FP4 quant-dequant, compressors, indexer scoring (`indexer_scores`),
  sparse attention with sinks, raw `IQ1_M`/`IQ2_XXS`/`IQ2_XS` routed-expert kernels with the
  per-layer SwiGLU clamp, shared expert, Engram projection/gate and the output head. Router
  softmax/top-k and indexer candidate/top-k selection stay on the host from compact readbacks,
  the Engram table is gathered on the host (companion mmap + hot-row cache) and routed experts
  are kept in a host-RAM tier and evaluated by the CPU, the most used ones in VRAM (default:
  available RAM minus a reserve; `0` streams all of them to the GPU).
  `ModelInfo` adds `deepseek_v41_gpu` (`DeepSeekV41GpuSummary`: adapter/API, dense/state/scratch/active
  bytes, host cache slots/bytes, budget headroom, prefill chunk, GPU/CPU op lists) and the
  backend label starts with `gpu (deepseek_v41 hybrid:`; `kv_type` stays `f32` and
  `kv_cache_bytes_at` returns the exact per-slot state formula recomputed for the queried
  capacity (state + capacity-specific scratch + ids + expert intermediate + readback).
  VRAM budget is preflight-checked from metadata before device/buffer allocation and includes
  dense + aux + raw tables + dummy + arena + slots; shared and per-runner allocations run under
  RAII wgpu validation/OOM scopes. Options: `--vram-budget-mib` (default 14,336),
  `--host-expert-cache-mib`/`--expert-cache-mib` (RAM-aware default; 0 disables, max 1 TiB;
  explicit budgets below one packed slot rejected), `--gpu-layers 1..39` rejected (no partial
  tail), deferred paged/snapshot/int8 and GPU MoE-cache/packed-format/non-default
  weight flags rejected; CPU speculative decoding (prompt-lookup / draft GGUF) is supported
  while the hybrid GPU runner falls back to standard decode; explicit fullstack offload flags rejected and `ModelInfo.offload` stays
  `None` (dedicated layout in `deepseek_v41_gpu`/summary, matching Muse-Glimmer). Tests cover
  primitive WGSL-vs-CPU parity (including
  indexer 2D grid at 524,289 positions and direct Q8_0/Q5_K GEMV), a tiny F32 fixture and a
  block-aligned `Q5_K`/`Q8_0`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS` quantized fixture (measured <=6.1e-5,
  test bound <1e-4; tiny (<1e-6); cache enabled/disabled bit-identical, rollback + concurrent
  slots, arena-wrap wait, budget preflight boundary, capacity != configured scratch, runner
  allocation scope error, RAM-aware host-cache default), synthetic Engine load/generate layout
  checks and an env-gated real GPU greedy/speed test (`The capital of France is` ->
  `[11111, 16]` / `" Paris."` pinned; 4-token run pinned `[11111, 16, 455, 6102]` /
  `" Paris. The capital"`; measured load ~4.2-7.6 s, warm host-cache 2.66-3.72 tok/s prompt /
  3.49-4.77 tok/s reported decode (~0.28-0.38 s per forward), cold 0.48-0.80 / 1.68-1.75 tok/s
  reported (~0.76-0.80 s per forward) vs CPU ~0.63 tok/s reported decode). Matching this GPU path is not
  full-GPU: no VRAM-resident expert LRU/prefetch overlap, no batched prefill, ~2000
  dispatches/~49 syncs per token and scalar GGML block decode loops leave it below the
  5-11 tok/s target; see [docs/DEEPSEEK_V41_GPU.md](DEEPSEEK_V41_GPU.md). Chat uses generic minijinja
  rendering with shared Python `tojson` semantics and a generic unknown-method callback for
  mapping `.items()`/Python string methods (no textual template rewrite; literal `.items()`
  preserved); `Engine::render_chat_for_generation` returns `RenderedChat { prompt,
  starts_in_reasoning }` and chat callers propagate that flag into
  `GenerateRequest.starts_in_reasoning` (raw prompts ending literal `<think>` stay content-only).
  `loki inspect` on a standalone companion validates its table/hot profile and keeps
  `loadable: false`. `--device gpu|auto` selects the explicit wgpu hybrid runner
  (`--gpu-layers all|auto`, `--vram-budget-mib`, `--host-expert-cache-mib`/`--expert-cache-mib`,
  GPU host tier defaults to the available RAM minus a reserve / 1 GiB low-memory cap; CPU
  `--expert-cache-mib` default min(57,344 MiB, RAM/8) recorded); `--device cpu`/`--gpu-layers 0` keep this CPU
  runner bit-identical. Partial `--gpu-layers 1..39`, `--kv-type int8`, paged KV,
  `--prompt-cache-dir`/snapshots, DSpark execution, `--moe-expert-cache-mib`,
  `--moe-fast-path off`, packed `--moe-expert-format`, non-default `--gpu-weights` and vision
  remain rejected; CPU speculative decoding (prompt-lookup / draft GGUF) is supported and the
  hybrid GPU runner falls back to standard decode. `loki convert` rejects DeepSeek-V4.1 with a two-container hint. Verification
  results, CPU post-fix real output (` Paris. The capital` for the France prompt, greedy 4
  tokens; `[11111, 16]` -> `" Paris."` pinned for 2 tokens; warm demand-paging timings) and CPU
  limits are in [docs/DEEPSEEK_V41_CPU.md](DEEPSEEK_V41_CPU.md); GPU coverage, real measured
  cold/warm numbers and remaining limits are in
  [docs/DEEPSEEK_V41_GPU.md](DEEPSEEK_V41_GPU.md).
- **MiniMax-M3.1-Flash (`minimaxm31_sakura`) CPU backend + GPU hybrid:** strict validation of the 25
  `minimax-m3.*` keys (unknown keys rejected) and the 1188-tensor layout of the real 5-shard
  Q3_K_M checkpoint (F32 595 / Q3_K 355 / Q4_K 232 / Q5_K 5 / Q6_K 1; tokenizer `minimax-m2`
  + NFC, bos 200019 / eos 200020 / pad 200000 / vocab 200064, embedded 11,629-byte chat
  template), 60 layers of MSA sparse indexed attention (64 Q / 4 KV heads x 128, partial RoPE
  64 dims, per-layer 4x128 indexer with 128-token blocks, top-16 blocks total including 1
  forced local block),
  3 leading dense SwiGLU-OAI layers + 57 MoE layers (128 experts, top-4 sigmoid selection with
  `exp_probs_b.bias`, unbiased normalized weights scaled 2.0, one shared expert), untied Q6_K
  200064-token output head, f16 K/V + f32 indexer per-slot state (153,600 B/token; default 8192
  context = 1,258,291,200 B), 32768-token per-slot context cap and 64 GiB state cap, and a
  shared routed-expert RAM tier controlled by `--moe-expert-cache-mib` (default: available RAM
  minus a reserve, `0` disables, bit-exact on the CPU, `ExpertCacheStats`). With `--device auto|gpu`
  the dense weights run on the GPU (`gpu (minimaxm3 hybrid: ...)`); otherwise the backend is
  `cpu (minimaxm3)` with `kv_type="f16"`, a `minimaxm3` summary in `ModelInfo`/`/props`, and
  `Engine::kv_cache_bytes_at` state accounting. Tokenizer pre-tokenizer `minimax-m2` is two
  sequential regex stages with NFC; chat rendering runs the embedded MiniMax template in
  minijinja with `preserve_order`, a reference-compatible `tojson` filter, Python string/map
  method callbacks and tool-call argument normalization; `ThinkParser` handles
  `<mm:think>`/`</mm:think>` and stray closing markers; serve `/v1/chat/completions` and
  `/v1/messages` switch to the MiniMax XML tool-call parser for this architecture (streaming and
  non-streaming). Image input for this model, Qwen4, GLM-5.3-Flash, MiMo-V2.6-Flash and Muse-Glimmer goes through a
  `clip` `mmproj` sidecar (DeepSeek-V4.1-Flash has its tower in its container): `--mmproj PATH`/`LOKI_MMPROJ` validates the tower and its width
  against the text model at load; `--image`, OpenAI `image_url`/`input_image` and Anthropic image
  blocks (data: URL or local PNG/JPEG path, strict size/pixel/request caps) are encoded on the GPU or CPU
  and replace the embeddings of the prompt's image tokens; `ModelInfo.vision` and `/props` report
  the tower and `modalities.vision`, and `loki inspect` validates a projector file. Other projector
  types and video are rejected with clear errors. Deferred and rejected clearly:
  DSpark drafting/speculation, persistent prompt-cache snapshots, slot snapshots, paged KV,
  int8 KV, GPU MoE options and DSpark safetensors (inspect-only). Details, parity tolerances,
  limits and measured throughput are in [docs/MINIMAX_M3_CPU.md](MINIMAX_M3_CPU.md) and
  [docs/VISION.md](VISION.md).

## Quick start

Requirements: Rust 1.89+ and Cargo (the x86_64 AVX-512 target features/intrinsics used by the
CPU backend were stabilized in Rust 1.89; stable toolchains are recommended). Build with:

```powershell
cargo build --release
```

The binary is `target/release/loki.exe` (Windows) or `target/release/loki`.

Releases for Windows, Linux and macOS are built and tested by
`.github/workflows/release.yml`. See [docs/PACKAGING.md](PACKAGING.md) for the files, install
paths, signing notes and the scripts for further kinds of installers.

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
# Auto-plan GPU layers for a VRAM budget; int8 KV roughly halves per-slot KV memory
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --gpu-layers auto --vram-budget-mib 900 --kv-type int8 --prompt "The capital of France is" --max-tokens 32 --temperature 0
# Paged GPU KV with a disk tier (resident when the pool fits; streamed per layer when it does not)
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --ctx-size 512 --kv-page-dir .\kv-pages --kv-pool-mib 16 --prompt "The capital of France is" --max-tokens 32 --temperature 0
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --ctx-size 512 --kv-type int8 --kv-page-dir .\kv-pages --kv-pool-mib 1 --kv-page-kib 128 --prompt "The capital of France is" --max-tokens 32 --temperature 0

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

# Speculative decoding for greedy requests (opt-in; Qwen4 on the GPU predicts tokens by default)
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --speculative auto --prompt "Repeat exactly: ..." --max-tokens 64 --temperature 0
# Draft GGUF model (must share the target's tokenizer vocabulary; SmolLM2 drafting for itself)
.\target\release\loki.exe run smollm2-135m-instruct --device gpu --speculative draft --draft-model smollm2-135m-instruct --prompt "The capital of France is" --max-tokens 32 --temperature 0
# Optional draft length (1-8, default 6)
.\target\release\loki.exe run qwen2.5-0.5b-instruct --device gpu --speculative prompt --draft-max 8 --prompt "Repeat exactly: ..." --max-tokens 64 --temperature 0

# Re-quantize a model to another live GGML type (writes <stem>-<type|recipe>.gguf by default)
.\target\release\loki.exe quantize smollm2-135m-instruct --to q8_0
.\target\release\loki.exe quantize qwen2.5-0.5b-instruct --to q4_k --output .\models\qwen-q4k.gguf --force
# Convert a SafeTensors or PyTorch .bin checkpoint / HF directory into a single GGUF
.\target\release\loki.exe convert .\models\hf-model -o .\models\hf.gguf
.\target\release\loki.exe convert .\models\hf-model -o .\models\hf-q8_0.gguf --quant q8_0
.\target\release\loki.exe convert .\models\pytorch_model.bin -o .\models\pytorch-model.gguf --quant f16 --force

# Mixed Q4_K_M-style recipe; fallback encodes block-256-incompatible matrices (e.g. row 896) instead of keeping them
.\target\release\loki.exe quantize qwen2.5-0.5b-instruct --to q4_k_m --fallback q5_0 --output .\models\qwen-q4km.gguf
```

`loki convert` streams through `GgufStreamBuilder` to a unique sibling temp file
(`<output>.<pid>.<nanos>.<seq>.partial`, created with `create_new`), syncs and commits atomically:
with `--force` via rename/replace (`MoveFileExW(REPLACE_EXISTING)` on Windows, `rename(2)` on
Unix; the old target is never deleted first), without `--force` via an atomic no-replace hard
link + unlink (existing targets are refused with `OutputExists`, including targets that appear
after the pre-check; filesystems without hard links return a clear error rather than an
overwriting fallback). A failed run removes its temp file via a guard and leaves any existing
output untouched. `loki convert` copies metadata/tensor order/dims, keeps `copy` byte-identical,
applies `--max-materialize-mib` to PyTorch deflated storage / non-contiguous gathers before each
allocation, and for f16/bf16/f32/quant targets converts rows with rayon batches (source and
target batches ≤ 8 MiB, f32 scratch row ≤ 8 MiB per worker), falling back to F32 (with a reported
reason) when a tensor's row length is not divisible by the target block size and rejecting rows
whose source/target/f32 scratch exceed 8 MiB. `--to` accepts only `gguf`; GGUF inputs are rejected
in favor of `loki quantize`.

`loki quantize` copies all metadata, defaults to a new output file, and overwrites only with
`--force`. `--to` accepts any live GGML type or a Loki heuristic mixed recipe (`q4_k_m`, `q4_k_s`,
`q5_k_m`, `q5_k_s`, `q3_k_m`, `q3_k_s`; case/hyphen-insensitive). `_s` recipes encode all matrices
with `Q4_K`/`Q5_K`/`Q3_K`; `_m` recipes use the base type for ordinary matrices and promote
`output.weight`, `token_embd.weight`, and `blk.<l>.attn_v.weight` / `blk.<l>.ffn_down.weight` for
second-half layers (`l >= n_layer / 2`, layer count inferred from `blk.<l>.*` names) to `Q6_K`
(for `q4_k_m`/`q5_k_m`) or `Q4_K` (for `q3_k_m`). 1-D tensors and tensors already in their selected
type are copied unchanged. Matrices whose row length or element count is not divisible by the
selected type's block size are kept unchanged and reported unless `--fallback <live-type>` is
given: when the fallback type fits the tensor (and differs from the selected type), the tensor is
encoded with that fallback (reported as a fallback count and `Fallback` status), even under strict
library mode; otherwise it is kept, or the library errors with `keep_incompatible(false)`. Fallback
never applies to 1-D or already-target tensors. IQ/ternary encoders are brute-force and slow on
large models; K-quant/Q8 encoders are fast.

> These recipes are sane `Q4_K_M`-style Loki policies (Loki heuristic; no imatrix calibration), not
> byte-exact llama.cpp recipe reproductions; `general.file_type` metadata is copied from the source.

Custom files can be downloaded with
`loki download --repo owner/repo --file model.gguf [--revision main] [--output path]`.
`--models-dir DIR` (or `LOKI_MODELS_DIR`) changes the model directory.

Everyday commands:

```sh
loki doctor                                   # hardware, and which models in the folder fit
loki run MODEL "question"                     # asks as a chat message
loki run MODEL --prompt "text"                # continues the text as it is
loki chat MODEL                               # a conversation in the terminal
loki serve MODEL --open                       # chat page and API
loki download owner/name --list               # what a repository offers
loki download owner/name:Q4_K_M [--vision]    # with the file for image input
loki bench MODEL --prompt-tokens 1500 --max-tokens 200 --runs 7
```

`run`, `chat`, `serve` and `bench` download a repository or catalog model that is not there yet.

Environment variables for the GPU: `LOKI_GPU_ADAPTER` picks a GPU by a part of its name,
`LOKI_GPU_BACKEND=vulkan|dx12|metal` the graphics interface. Models with an engine of their own
(Qwen4, Muse-Glimmer, GLM, MiMo, MiniMax, DeepSeek) need Vulkan or Metal; the others also run on
Direct3D 12, where loading and the first prompt take about ten seconds longer because the shaders
are compiled in every process.

## Server

```powershell
.\target\release\loki.exe serve smollm2-135m-instruct --open
# optional: --device auto|cpu|gpu   --gpu-weights auto|f16|f32|q8_0   --gpu-layers N|auto
#           --kv-type f16|int8     --vram-budget-mib 12288
#           --mmproj PATH          (vision projector of the model, see VISION.md; LOKI_MMPROJ)
#           --image-max-pixels N   (scale larger images down to N pixels; default 1003520 for Qwen4, 602112 for DeepSeek, 200704 otherwise; LOKI_IMAGE_MAX_PIXELS)
#           --speculative default|off|mtp|auto|prompt|draft   --draft-model PATH|ID   --draft-max N
#           --prompt-cache-dir DIR --slot-save-path DIR
#           --kv-page-dir DIR --kv-pool-mib MIB --kv-page-kib KIB
#           --moe-expert-cache-mib MIB   (pool-only; upload ring budgeted additionally; 0 disables GPU MoE; default uses remaining VRAM budget)
#           --host-expert-cache-mib MIB  (MiMo2/DeepSeek-V4.1/GLM-5 GPU host-RAM packed-expert LRU; omitted = unified default available RAM minus a reserve of RAM/6 (at least 8 GiB); 1 GiB low-memory cap; 0 disables heap tier)
#           --low-memory                 (12 GB baseline profile: <=1 GiB host/Engram caches, <=1 GiB materialization, <=8 GiB default VRAM, smaller prefill chunks; auto on <=12 GiB RAM; env LOKI_LOW_MEMORY)
#           --mimo2-prefill-chunk N      (mimo2 GPU batched-prefill chunk 1..=32; default 16; 1 = sequential)
#           --moe-fast-path auto|off     (auto: device-routed complete fast path or layer-pinned partial prefix; off: legacy host routing, no pinning/preload)
#           --moe-expert-format auto|raw|f16|f32|q8_0   (auto: raw expert blocks when supported)
#           --max-concurrency N    (requests at the same time; chosen from the free memory without it)
#           --max-queue 128        (requests that may wait for a slot; further ones get 503 with Retry-After)
#           --max-body-mib 96      (largest request, images included)
#           --port 8080   --host 127.0.0.1   --api-key secret   --model-id my-model
#           --allowed-hosts NAMES  (host names that browsers may use without an API key)
```

Global flags (`--device`, `--gpu-weights`, `--gpu-layers`, `--kv-type`, `--vram-budget-mib`,
`--speculative`, `--draft-model`, `--draft-max`, `--kv-page-dir`, `--kv-pool-mib`,
`--kv-page-kib`, `--moe-expert-cache-mib`, `--host-expert-cache-mib`, `--mimo2-prefill-chunk`, `--moe-expert-format`, `--mmproj`, `--image-max-pixels`) also read `LOKI_DEVICE`,
`LOKI_GPU_WEIGHTS`, `LOKI_GPU_LAYERS`, `LOKI_KV_TYPE`, `LOKI_VRAM_BUDGET_MIB`,
`LOKI_SPECULATIVE`, `LOKI_DRAFT_MODEL`, `LOKI_DRAFT_MAX`, `LOKI_KV_PAGE_DIR`, `LOKI_KV_POOL_MIB`,
`LOKI_KV_PAGE_KIB`, `LOKI_MOE_EXPERT_CACHE_MIB`, `LOKI_HOST_EXPERT_CACHE_MIB`, `LOKI_MIMO2_PREFILL_CHUNK`, `LOKI_MOE_EXPERT_FORMAT`, `LOKI_MMPROJ`, `LOKI_IMAGE_MAX_PIXELS`; `loki run` also accepts repeatable `--image PATH` (PNG/JPEG; one `U+FFFC` placeholder per image; placeholders are prepended when omitted); `--draft-model` accepts
a path, catalog id, or file name inside `--models-dir`
(resolved before the server config is built). Serve-only `--prompt-cache-dir DIR` and
`--slot-save-path DIR` read `LOKI_PROMPT_CACHE_DIR` and `LOKI_SLOT_SAVE_PATH`; the startup log
prints configured directories. Without `--max-concurrency`, `loki serve` takes as many slots as
leave every layer on the GPU, up to 6, and 2 for models with experts, whose cache would shrink. Each
slot has a KV cache of its own, which for the six large models grows with the conversation
([`LONG_CONTEXT.md`](LONG_CONTEXT.md)). Size `--ctx-size` and `--max-concurrency` together to fit
VRAM/RAM (GPU/CPU KV is 2 bytes/value in `f16` or ~1 byte/value + small per-head scales in `int8`).
Requests sharing a prompt prefix on the same slot skip prefill for the cached prefix. With
`--gpu-layers N` only the last N layers and the output head occupy VRAM, so larger models/contexts
can fit across GPU + CPU; `--gpu-layers auto` picks the largest N (or full GPU / CPU) fitting
`--vram-budget-mib` for the requested context, slots, weight format and KV type (speculation
combines with both fixed and auto plans and with both KV formats).

`GET /props` and `GET /v1/models` report the active backend (for example
`gpu: NVIDIA GeForce RTX 4080 (Vulkan, DiscreteGpu)` or `cpu`) and `kv_type`; `format`
(`"gguf"`, `"safetensors"`, `"torch_bin"` or `"hf-dir"`, or `"loading"` before load),
`architecture`/`architecture_name`, and `warnings` (model synthesis warnings, `[]` normally).
`/props` attaches every present architecture summary (`qwen4exp`, `mimo2`/`mimo2_gpu`,
`minimaxm3`, `muse_glimmer`, `glm5_next`, `deepseek_v41`/`deepseek_v41_gpu`); dedicated
backends keep `offload` absent (`ModelInfo.offload = None`) and report layout in those summaries.
Generic `offload` plans are exposed only for standard dense/MoE models (see
[`docs/COMPATIBILITY.md`](COMPATIBILITY.md)). Auto-planned backends
include `(auto)` and the memory breakdown in the backend label. When KV paging is enabled the
backend label appends the effective pool (`paged kv N pages x K KiB (...)`) and `/props` adds a
`kv_paging` object with live residency, load/eviction/write-back and I/O byte counters (and
`io_engine`: `iolink`, `iocp`, or `sync-multiblock`). For GPU
MoE engines the backend label appends the expert-cache layout (`moe expert cache N slots / S
shards`) and `/props` adds a `moe_cache` object with hits/misses/evictions/uploads/uploaded_bytes/
waves, `pinned_layers`/`pinned_slots` (Phase 2C-1 plan fields; 0 for legacy equal split), and
`poisoned` after a pack failure; `/props.moe_perf` adds always-on `preload_ns`/`preload_slots`/
`preload_bytes` for the eager pinned-layer preload. Dense and CPU engines omit `moe_cache`.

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
| `GET /health` | `{"status":"ok","version":...,"model":...,"architecture":...,"context_capacity":...,"max_slots":...,"slots_busy":...,"uptime_seconds":...}` once ready (503 while loading/failed) |
| `GET /props` | llama.cpp-shaped server properties, default sampling, `max_slots`/`context_capacity`, `memory` estimate (per-slot/total KV bytes, physical RAM, `gpu_backed`, `within_budget`, warnings), `warnings`, and per-adapter summaries: `qwen4exp` (with nested `gpu`), `mimo2`/`mimo2_gpu`, `minimaxm3`, `muse_glimmer` (with nested `gpu`), `glm5_next` (with nested `gpu`), `deepseek_v41`/`deepseek_v41_gpu`, and `offload` |
| `GET /metrics` | Prometheus text (`llamacpp:` and `loki:` series), including live `kv_cache_usage_ratio`/`kv_cache_tokens`, `requests_processing`, `slots_busy`/`slots_total`, counters and uptime |
| `GET /slots` | per-slot busy state, cached prefix token count and retained flag |
| `POST /slots/{id}?action=save|restore|erase` | manual slot KV snapshot save/restore/erase under `--slot-save-path`; optional `{"filename":"name.lokikv"}` body or `filename` query parameter (default `slot-<id>.lokikv`); `200` JSON with slot/tokens/bytes, `400` invalid filename/snapshot/action or no save path, `404` unknown slot or missing snapshot, `409 slot_busy` for a request-owned slot or `409 slot_cache_empty` for an empty slot (a draining autosave slot is not immediately `409`: save waits for its queued/in-flight autosave, restore/erase cancel a queued autosave or wait for an in-flight one; a woken waiter can still return `409 slot_busy` if another request claims the slot first); filename sanitized to a single relative `[A-Za-z0-9._-]` name, checksum/model/backend/KV validation before restore (validation errors preserve pending autosaves); erase removes the slot's auto-persist file and a successful restore removes its stale auto-persist file |
| `GET /v1/load`, `GET /stats` | load snapshot and last-generation stats |
| `POST /v1/cache/clear` | serialized against request admission and run on `spawn_blocking`; returns `409 cache_busy` while a request is running; enters a clearing epoch, cancels queued autosaves, waits out an in-flight snapshot, clears all slot prefix caches and (when `--prompt-cache-dir` is set) removes the model's auto-persist files |
| `GET /v1/models`, `GET /v1/models/{id}` | model alias, context limits, modalities, `meta`, backend, architecture name, `format`, `kv_type`, `warnings` |
| `GET /v1/models/{id}/residency` | reports the model as `resident` (suspend unsupported) |
| `POST /v1/chat/completions` | OpenAI chat, JSON or SSE, `stream_options.include_usage`, `logprobs`/`top_logprobs`, `logit_bias`, `response_format` JSON subset; `image_url`/`input_image`/`image` content parts (data URL or local path) when the model has a vision tower |
| `POST /v1/completions` | OpenAI legacy completions (`echo`, stop, legacy `logprobs`, `logit_bias`, SSE) |
| `POST /completion`, `/completions` | llama.cpp native completion (string or token prompt, SSE) |
| `POST /v1/messages` | Anthropic Messages (text/thinking/image blocks, SSE, stop sequences); image blocks accept base64/url data URLs or local paths when the model has a vision tower |
| `POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent`, `:countTokens` | Gemini API: text, images, function calls, JSON schemas, thoughts. Every model name is answered by the loaded model. The key may be in `x-goog-api-key`. Tools that run on servers of Google, such as `googleSearch`, are refused |
| `POST /v1/responses` | OpenAI Responses, JSON or SSE: text, images, reasoning, function and custom tools. The latest conversations are kept in memory for `previous_response_id`, unless `store` is false |
| `POST /v1/messages/count_tokens` | token count of the rendered Anthropic prompt |
| `POST /tokenize`, `POST /detokenize` | tokenizer in llama.cpp shape |
| `POST /apply-template` | renders a chat body to `{"prompt": ...}` |

Earlier tool calls may carry their arguments as JSON text, as OpenAI clients send them, or as an
object. `reasoning_effort` (Anthropic: `output_config.effort`) takes `none`, `minimal`, `low`,
`medium`, `high`, `xhigh` and `max`; for Qwen4 and DeepSeek-V4.1 a level that the model does not
know counts as the next higher one, and an effort is ignored when thinking is off.

Every `/v1/...` path also answers under a doubled `/v1/v1/...` prefix for clients that append
`/v1` to an OpenAI-style base URL. Responses carry `x-request-id`; Anthropic endpoints also carry
`request-id`. `Authorization: Bearer <key>`, `x-api-key: <key>` and `x-goog-api-key: <key>` are
accepted when `--api-key` is configured. Without a limit from the client an answer in a conversation
may have 32,768 tokens. Malformed JSON returns `400 invalid_json` in the endpoint's error envelope;
oversized bodies (over Axum's 2 MiB JSON limit) return `413 payload_too_large` (Anthropic
`request_too_large`) and missing/wrong `Content-Type` returns `415 unsupported_media_type`.
Request admission is bounded by a slot semaphore matching `--max-slots` so excess requests wait
instead of piling up blocking workers; a panicking generation worker is caught and converted to
an error response while releasing request counters, and client disconnect/drop cancels the
generation loop. Startup/runtime memory guardrails estimate per-slot KV/state against physical
RAM (see the `/props` row above): >85% of physical RAM rejects CPU-path configs with a clear
`--max-slots`/`--ctx-size` message (unless paged KV is enabled), >60% logs and reports warnings
in `/props.warnings`/`memory`, and `--max-slots` is capped at 256. Internal engine failures are
mapped to a generic API error rather than exposing backend details inline; slot/snapshot errors
use 404/409/400 as documented above.

`POST /v1/chat/completions` also supports constrained JSON via `response_format`
(`json_object` or `json_schema` with the schema subset listed under Features); the constraint is
compiled and validated before generation starts, so unsupported keywords and incompatible options
(`tools`, non-empty `stop`, `max_tokens: 0`) return `400 invalid_request_error` rather than being
silently ignored. Output is always a single JSON value matching the constraint (or a truncated
partial value with `finish_reason: "length"` if the token budget runs out before completion).
Constrained requests coexist with `--speculative prompt|auto|draft`: drafting is disabled for them
(they use the masked non-speculative loop and report zero speculative rounds), while unconstrained
requests on the same server keep speculating.

Both `/v1/chat/completions` and `/v1/completions` support OpenAI `logprobs` and `logit_bias`
(see Features for the exact definition, response shapes, validation, and masks/penalties ordering).
Non-stream and SSE streaming are supported; requests that do not ask for logprobs keep the
existing `"logprobs": null` fields and unchanged content/stream chunk sequence. `/v1/chat/completions`
takes `logprobs: true` with `top_logprobs: 0..=20`, while `/v1/completions` takes legacy
`logprobs: 0..=20` (`0` = chosen token only). `logit_bias` maps canonical decimal token-id strings
(no leading zeros except `"0"`; duplicate/aliased ids are rejected) to finite biases in
`[-100, 100]`; malformed/non-canonical keys/values, out-of-range token ids, invalid
`top_logprobs`/`logprobs`, and `top_logprobs` without `logprobs: true` return
`400 invalid_request_error`. `--speculative prompt|auto|draft` has no effect on requests with logprobs or non-empty
`logit_bias`.

### Agent interface

`POST /v1/agent` lets the model work with tools until the task is done, see [`AGENT.md`](AGENT.md).
The server keeps nothing: send all `messages` of the conversation (as for
`/v1/chat/completions`) each time, and add the ones that come back.

| Field | Meaning |
|---|---|
| `chat` | Name of the folder with the files of this conversation. |
| `web`, `page` | Allow the web; the client can show pages and draw. |
| `skills`, `check`, `opinions`, `helpers`, `memory` | Switch these parts on or off. |
| `plain` | The model alone. |
| `without` | Names of tools and skills that must not be used. |
| `trust_changes`, `trust_commands` | Do not ask before changes of files, before commands. |
| `approved`, `denied` | Ids of calls that the user has agreed to, or not. |
| `steps`, `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `reasoning_effort` | Limits and sampling. |
| `listener`, `run` | Send the events to a listener instead, see below. |
| `ahead` | Only read what a new conversation with these choices begins with, so that its first answer comes sooner. `messages` may be empty. The answer is 202, or 204 if the server has other things to do. |

The answer is a stream of `data: {"type": ...}`: `thought`, `text`, `skill`, `project`, `memory`,
`today`, `call`, `result`, `message` (add it to the conversation), `usage`, `checking`, `helper`, and at the
end one of
`done` (`text`, `doubts`, `confirmed`), `ask` (the client has to do a call or the user has to
agree), `stopped` and `error`. Keep the text of `project`, `memory` and `today` and the name of `skill` in
fields of the same name of the last user message, so that the next request begins with the same
text and nothing has to be read again. A message with `covers` is a summary: it stands for that many
messages at the beginning, which stay in the list all the same.

Browsers allow few connections, so many agents can share one: `GET /v1/agent/events` begins with
`{"type":"hello","listener":...}`. Requests with that `listener` and a `run` of your choice are
answered with 202, and their events arrive there. `POST /v1/agent/stop` with both ends a run, and
closing the connection ends all of them.

### Settings while the server runs

`GET /v1/server` tells the models on this computer, the one in use and how it is loaded.
`POST /v1/server` with `model` and `choices` (`context`, `slots`, `device`, `gpu_layers`,
`vram_mib`, `kv_type`, `parking_mib`, `disk_mib`, `vision`) loads another one; if that fails, the one from
before comes back and `problem` says why. `POST` and `DELETE /v1/server/download` get a model from
Hugging Face. `GET /v1/skills`, `PUT` and `DELETE /v1/skills/{name}` are for your own skills.
`GET /v1/memory` lists what is remembered, `POST /v1/memory/{name}` with `text` keeps a note, and
`DELETE /v1/memory/{name}` or `/v1/memory/{name}/{id}` forgets it all or one entry; `name` is `chats`, or
`project` for the workspace.

Changes need a server that only this computer can reach, or an `--api-key`. They are kept in
`server.json` of the data folder. What the command line says for itself comes first at the next
start. `loki serve` without a model starts the last one, or waits until one is chosen.

## Workspace

| Crate | Role |
|---|---|
| `loki-gguf` | GGUF parser, tensor views, virtual GGUF backing, streaming GGUF writer (`GgufStreamBuilder`), quantization dequant/dot kernels, GGUF builder |
| `loki-formats` | format detection/inspection, SafeTensors + PyTorch `.bin` readers (ZIP/ZIP64, restricted pickle, pure-Rust `flate2`), legacy v3 `.ninfer` reader + Qwen4 `qwen4exp` mapping, Hugging Face config/tensor/tokenizer -> virtual GGUF synthesis, materialization budget, `loki convert`, legacy GGML/ONNX inspect |
| `loki-tokenizer` | BPE (`gpt2`) and SentencePiece (`llama`) tokenizer + streaming decoder |
| `loki-engine` | config extraction, weight validation, CPU forward pass, wgpu GPU backend + WGSL shaders, KV cache, sampler, chat templates, generation loop |
| `loki-io` | pure-Rust 4 KiB block I/O engine: Windows unbuffered positional I/O, native overlapped/IOCP async backend (`OverlappedFile`/`OverlappedLink`), MFlashKV-style two-stage batched wave pipeline, per-request statuses, multi-link scheduling |
| `loki-registry` | curated catalog + resumable Hugging Face downloader (rustls/ring) |
| `loki-serve` | Axum server, OpenAI/Anthropic/llama.cpp handlers, SSE streaming |
| `loki-cli` | `loki` binary |
| `loki` | facade crate re-exporting the library crates |

### Block I/O engine (`loki-io`)

`loki-io` is a dependency-free, pure-Rust storage engine adapted from
[MFlashKV](https://github.com/MiniMax-AI/MFlashKV)'s batched I/O model to Windows
without C++/CUDA/FFI. It opens a preallocated container file with
`FILE_FLAG_NO_BUFFERING`, moves 4096-byte-aligned `AlignedBuffer`s through
reusable `IoBatch`es (`block`, buffer, `count`, per-request `IoStatus`) and
executes them on independent `IoLink`s with per-link worker pools:

* `submit_batches(links, batches, op)` launches each link's first wave (up to
  `max(queue_depth - 1, 1)` requests) and returns with those slots `Pending`;
  `finish_batches(links, batches, op)` waits wave by wave, restores buffers and
  writes `Success`/`IoError { os_code, message }`, halting a link's later waves
  on the first `IoError` while other links continue. Zero count leaves a link
  idle; `count > capacity` rejects the batch (`NotCompleted`); out-of-range
  blocks or non-1-block buffers are never submitted (`NotCompleted`).
* Batches and links are reused across replays by changing `count`, block
  numbers and buffers — no per-round reallocation.
* `AlignedFile` (preallocated container file; not a raw disk), `MemoryBlocks`
  (in-memory) and the `BlockBackend` trait for custom backends, plus POD
  `DeviceIoRequest`/`DeviceIoStatus`/`DeviceIoBatchHeader` mirrors for future
  device uploads.
* **Native overlapped/IOCP backend (Windows, zero extra deps):**
  `OverlappedFile` opens `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` and
  associates the handle with a process-wide completion port
  (`CreateIoCompletionPort` / `GetQueuedCompletionStatus` / `CancelIoEx` /
  overlapped `ReadFile`/`WriteFile` through minimal `kernel32` FFI, 64-bit
  offsets); `submit` queues multi-block owned `AlignedBuffer` requests and
  returns an `OverlappedBatch` (`poll` exposes partial completions, `wait`,
  `cancel` verifies batch ownership by `Arc` identity against reused-address
  ABA, Drop cancels-and-drains with no use-after-free; `flush` uses a dedicated
  open handle that survives rename/unlink); `OverlappedLink` +
  `submit/finish_overlapped_batch(es)` expose the same `IoBatch` wave semantics
  without worker threads and share the port for wait-any multi-link progress.
  Non-Windows, IOCP setup failure or `OverlappedEngine::SyncFallback` use the
  synchronous `AlignedFile` engine. Benchmark (`examples/iocp_bench.rs`):
  4 KiB random/sequential read/write at depths 1/16/64/128/256 on the Gen5
  drive — IOCP wins depth-1 latency (+5-17%) with modestly lower CPU (≤~1.5x:
  359-391 ms vs 422-594 ms process CPU per row); at high queue depth the
  thread pool keeps 3-19 cores busy (up to ~6x more total process CPU, ~15-35
  µs/op vs ~4-7 µs/op) while the 32-worker thread pool wins high-QD 4 KiB IOPS
  (~425-605k vs ~97-143k); multi-block page reads are where IOCP wins
  throughput (see [docs/NATIVE_IO.md](NATIVE_IO.md)).
* **Scope:** host-issued I/O only — no GPU-initiated NVMe doorbells, kernel
  driver or raw physical-drive access. The GPU page-cache pipeline in
  `loki-engine` consumes containers through `BlockFileFetcher` (direct
  multi-block `read_at` per page), `BlockWaveFetcher` (`IoLink`/`IoBatch`
  single-block waves) and `OverlappedPageFetcher` (one multi-block IOCP read
  per page); the paged KV `KvContainer` selects its engine by page size:
  `LOKI_KV_PAGE_IO=auto` (default) uses the single-block `IoLink` worker pipeline for 4 KiB pages
  and multi-block `OverlappedFile` for 16/64 KiB pages (one `K`-block request per page, all pages
  of a batch submitted together, zero-copy page-buffer move/restore); `iolink`, `iocp`/`overlapped`
  and `sync`/`sync_fallback` force the engine and `KvPagingStats.io_engine` reports the active
  one in `/props`. `examples/paged_io_bench.rs` compares `IoLink4K`, `Auto(policy)`,
  `SyncMultiBlock` and `OverlappedIOCP` for 4/16/64 KiB pages: on Gen5 `C:` Auto restores 4 KiB
  read/write (`957`/`1,136` MiB/s vs `523`/`178` for multi-block-only), 16 KiB read is 943 ->
  2,042 MiB/s (2.2x) but 16 KiB write regresses 1,236 -> 819 MiB/s (1.5x; force `iolink` for
  write-heavy 16 KiB), 64 KiB read 1,050 -> 5,624 MiB/s (5.4x) and write 1,356 -> 3,446 MiB/s
  (2.5x); see [docs/MFLASHKV_WINDOWS.md](MFLASHKV_WINDOWS.md),
  [docs/PAGED_KV.md](PAGED_KV.md) and [docs/NATIVE_IO.md](NATIVE_IO.md).
* **Measured (Windows 11, Ryzen 9 7950X, 64 MiB container, release):** on the
  1 TB `CT1000P3PSSD8` Gen4 NVMe (`E:`) 4 KiB random reads scale from ~14.5k
  IOPS at depth 1 to ~326k IOPS at depth 256 (32 workers); random 4 KiB
  unbuffered writes from ~40k to ~672k IOPS; sequential 128 MiB reads/writes
  reach ~206k / ~630k IOPS (~0.8 / ~2.5 GiB/s). On this machine's 2 TB
  **Kingston FURY Renegade G5** (`KINGSTON SFYR2S2T0`, `C:`, PCIe 5.0 x4) the
  same bench reached **472k random-read IOPS / 1.84 GiB/s** at depth 256 with
  default 32 workers and **636k IOPS / 2.49 GiB/s** with `--workers 64`
  (sequential 4 KiB 650k IOPS / 2.54 GiB/s); a large-block `AlignedFile`
  sequential test reached **7.8 GiB/s single-thread and 13.7 GiB/s with 4
  threads** for 1 MiB reads (vs 2.8-4.8 GiB/s on the Gen4 drive).
  See [`docs/STORAGE_KINGSTON_GEN5.md`](STORAGE_KINGSTON_GEN5.md) and
  [`crates/loki-io/README.md`](../crates/loki-io/README.md) for full tables, the
  MFlashKV mapping, batch semantics, benchmark table and limitations, and
  `cargo run --release -p loki-io --example bench` to reproduce.

## Verified configurations

Measured on Windows 11 / Ryzen 9 7950X (release build, greedy, spot measurements):

| Model | Arch / quant | Result |
|---|---|---|
| SmolLM2-135M-Instruct (bartowski Q4_K_M, 100 MiB) | `llama`, tied output, Q5_0/Q6_K/Q8_0/Q4_K | Raw completion `The capital of France is` → ` Paris. ...`; **~128–137 tok/s decode on CPU** (was ~31–38 before decode optimization) and **~160–175 tok/s decode on GPU f16** (median 169.1 after decode fusion; baseline 136.5), fused kernels (RTX 4080, Vulkan). The 135M instruct model's chat replies were weak/repetitive in testing; its raw completions and tokenizer round-trips are correct. |
| Qwen2.5-0.5B-Instruct (official Q4_K_M, 469 MiB) | `qwen2`, Q/K/V biases, untied output, Q4_K/Q6_K | Raw and chat `What is the capital of France?` → `The capital of France is Paris.`; **~46–56 tok/s on CPU** (was ~12–15); **~176–190 tok/s decode on GPU f16** / ~180–193 q8_0 / ~128–135 f32 (median 180.6 / 186.2 / 129.0 after decode fusion; 64-token greedy bench, ctx 512, run-to-run variance); **hybrid `--gpu-layers 8` ~78–87 tok/s** f16 / ~76–83 tok/s q8_0 (CPU prefix dominates). All server endpoint tests below pass on both CPU and GPU. |
| Qwen3-0.6B (unsloth Q4_K_M, 378 MiB) | `qwen3`, QK-norm, explicit key/value length 128 | Raw completion `The capital of France is` → ` Paris. ...`; `--no-thinking` chat answers `The capital of France is **Paris**.`; thinking mode returns reasoning separately (CLI stderr, OpenAI `reasoning_content`, Anthropic `thinking` block) followed by the answer; **~45–51 tok/s on CPU** (was ~12–15), **~126–136 tok/s decode on GPU f16** (median 127.7 after decode fusion; baseline 91.0). |

GPU greedy outputs (16 tokens) for all three models were verified to match the CPU backend exactly,
including after packed f16 GPU weights and kernel fusion. GPU load times in release are
~0.8–1.7 s for these models. By default the GPU backend dequantizes weights once at load time to
packed f16 (~2 bytes/parameter; Qwen2.5-0.5B ≈1.25 GB VRAM) and shares that single copy across all
slots; `--gpu-weights f32` keeps full f32 (~2.5 GB for Qwen2.5-0.5B); `--gpu-weights q8_0` uses
per-row Q8_0 blocks (9 bits/value, ~0.70 GB for Qwen2.5-0.5B) with native Q8_0 GPU matvec kernels.
Per-slot GPU KV uses packed
f16 pairs (2 bytes/value); for example Qwen3-0.6B with 8192-token context uses ~0.94 GB KV per slot,
so 6 slots (~5.6 GB) fit on a 16 GB RTX 4080. MoE checkpoints (`qwen3moe`, `mixtral`) run on the
GPU via host-orchestrated routing + a sharded expert cache (`--moe-expert-cache-mib`, see
[docs/MOE_GPU.md](MOE_GPU.md)); raw GGML expert storage (`--moe-expert-format auto|raw`,
28 raw types: Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0, low-bit Q2_K/Q3_K/MXFP4/IQ2_XXS/IQ2_XS/IQ2_S/
IQ4_XS/IQ1_S/IQ1_M, batch-2 Q4_1/Q5_1/Q8_1/Q8_K/Q2_0/Q1_0/IQ4_NL/IQ3_XXS/IQ3_S, and batch-3
TQ1_0/TQ2_0/NVFP4/PTQ1_0, gate/up same
type + any supported down type, e.g. Q4_K_M or Q8_K/IQ4_NL) copies expert
blocks directly from the GGUF mmap into raw slots and decodes them with `moe_raw_*` WGSL host
and device-routed kernels, falling back to packed `--gpu-weights` for unsupported/mixed layouts. Phase 1/2A verification uses synthetic tiny MoE fixtures, not real
large MoE files; no real-model MoE throughput numbers are claimed. `--moe-expert-cache-mib 0`
disables GPU MoE (Auto falls back to CPU, explicit `--device gpu` errors). The CPU MoE path
(oracle/fallback) uses bit-exact grouped batch prefill/verify/hybrid-prefix + fused decode;
synthetic CPU MoE timing and parity details are in [docs/MOE_CPU.md](MOE_CPU.md).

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

Mixed recipes + fallback were verified on Qwen2.5-0.5B-Instruct (release):
`loki quantize qwen2.5-0.5b-instruct --to q4_k_m --fallback q5_0` took 0.63 s and produced
468.64 → 419.46 MiB with 16 tensors re-encoded to Q4_K/Q6_K (8 already target), 146 fallback
matrices encoded to Q5_0, 129 copied unchanged (121 F32 norms) and 0 kept incompatible. The output
contained 12×Q4_K (`blk.0..11.ffn_down.weight`), 12×Q6_K (`blk.12..23.ffn_down.weight`), 146×Q5_0
(row-896 attention/gate/up matrices including `output.weight`/`token_embd.weight`) and 121×F32;
CPU greedy 16 tokens produced ` Paris. It is the largest city in the world. It is also the capital`.
Without `--fallback`: 16 quantized, 129 copied, **146 kept incompatible** (row length 896 not
divisible by 256), file size unchanged at 468.64 MiB, and the output still loaded and produced
` Paris. It is the largest city in Europe and the second largest in the world`.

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

CPU MoE grouped batch/verify/hybrid-prefix + fused decode (merged from `feat/cpu-moe` `b8ab804`
at `9bc5e3f`; synthetic Q4_K
`qwen3moe` fixture: 4 layers, 8 experts top-2, `n_embd=256`, `n_ff_expert=768`, 11.1 MB, 147-token
byte prompt (147 ASCII bytes, 5 chunks: 32+32+32+32+19), `--max-tokens 64 --ctx-size 256 --runs 5`,
default 12 total threads = caller + 11 pool workers; baseline = master `40ccd0c` release binary):
prefill median 165.304 → 45.339 ms (**3.65×**; 1.125 → 0.308 ms/token), decode median 74.393 →
27.657 ms (**2.69×**; 860.3 → 2314.1 tok/s), and 16 greedy tokens identical between baseline and new
binaries. All CPU MoE parity assertions are bit-exact (`f32::to_bits`) across `qwen3moe`/`mixtral`,
F32/Q8_0/Q4_K sources, f16/int8 KV, prompt chunks/tails, speculative verify, prompt-cache and
snapshots; final merged workspace: 592 unit/integration tests + 2 `loki-io` doctests = 594 passing
test cases (2 ignored helpers; engine 363 passed + 1 ignored, 95 no-adapter skip lines; see
Testing below). Synthetic numbers
only — no real MoE checkpoint is on disk yet. Dense regression `bench qwen2.5-0.5b-instruct
--device cpu --max-tokens 64 --ctx-size 512 --runs 3` (two baseline-vs-new pairs on a noisy shared
machine): prompt median 96.862 → 96.705 ms / decode 88.47 → 86.68 tok/s; repeat pair 91.528 →
94.384 ms prompt / 87.19 → 86.92 tok/s decode (all within run-to-run noise; dense paths
unchanged); dense GPU 24-token greedy output unchanged. See [docs/MOE_CPU.md](MOE_CPU.md).

INT8 KV cache (`--kv-type int8`) and the auto GPU-layer planner were verified on the RTX 4080
(Vulkan, release) with all three models:
- **KV bytes:** `kv_cache_bytes` (per 8192-token slot, default context) dropped from 96.00 → 51.00 MiB
  (Qwen2.5-0.5B), 180.00 → 95.62 MiB (SmolLM2-135M), 896.00 → 462.00 MiB (Qwen3-0.6B) — 53.1% of
  f16 on each, including the f32 per-head scales. Hybrid backends now report the true single-slot
  total (the CPU prefix runner allocates KV only for its layers).
- **Short prompt (16 greedy tokens, `The capital of France is`):** Qwen2.5-0.5B f16 CPU = GPU
  ` Paris. It is the largest city in Europe and the second largest in the world`; int8 CPU = GPU
  ` Paris. It is the largest city in the world. It is also the capital`. SmolLM2-135M was identical
  across CPU/GPU × f16/int8 (` Paris.  The capital of France.   The capital of France`). Qwen3-0.6B
  f16 CPU = GPU (` Paris. The capital of France is also the capital of the Republic of France.`);
  int8 CPU (`... which other country? A`) and int8 GPU (`... the country of the same`) drifted at
  near-ties (CPU uses `round` half-away-from-zero with `1/(amax/127)`; GPU uses WGSL round-to-even
  and `127/amax`, so quantized integers can differ by 1 at boundaries). All outputs were coherent;
  no NaN/garbage.
- **Long prompt (180 tokens, 24 greedy tokens, `Question: What river runs through Paris?`):**
  Qwen2.5-0.5B f16 was identical across CPU, full GPU and hybrid 8/16
  (`The river that runs through Paris is the Seine. The answer is: The Seine.<|endoftext|>...`);
  int8 was identical across CPU, full GPU and hybrid 8/16
  (`The river that runs through Paris is the Seine. The Seine is a major river in France that flows through the`).
  SmolLM2-135M gave the same answer on CPU int8 / GPU f16 / GPU int8 (`The city, and the city`);
  CPU f16 added a trailing comma. Qwen3-0.6B f16 CPU = GPU (`A) The Seine B) The Rhine C) The Nile
  D) The Mississippi Answer: A) The`), CPU int8 differed only by a space, and GPU int8 changed
  distractors (`... C) The Tiber D) The Nile ...`) — coherent, near-tie drift. Hybrid int8 matched
  the full-GPU/CPU int8 output exactly on Qwen2.5.
- **Speed (honest):** int8 KV is a memory/capacity feature, not a speed feature. Steady-state
  Qwen2.5-0.5B GPU decode (`bench --max-tokens 64 --ctx-size 512 --runs 3`): f16 ~140.6–146.7 tok/s
  vs int8 ~131.9–138.0 tok/s (~5–9% slower); 180-token GPU prefill 722 tok/s f16 vs 514 tok/s int8
  (~29% slower; the int8 batch KV store does a per-head max reduction); CPU int8 prefill was faster
  in that run (68.6 vs 51.4 tok/s) and CPU decode ~12.1 vs 10.8 tok/s.
- **6-slot int8 server + auto planner (`qwen2.5-0.5b-instruct --kv-type int8 serve ... --device gpu
  --gpu-layers auto --vram-budget-mib 14000 --ctx-size 1024 --max-concurrency 6`):** `/props`
  reported `total_slots: 6`, `kv_type: "int8"` and backend `gpu(auto): 24 GPU layers ... [24/24
  layers on GPU (weights 1201.8 MiB, kv 38.2 MiB int8, scratch 16.0 MiB, aux 280.0 KiB, headroom 10%
  125.6 MiB = 1381.9 MiB of 14000.0 MiB budget, 6 slots, f16 weights)], kv int8`; two identical
  `/v1/completions` calls returned HTTP 200 with the CLI int8 output and `cached_tokens` 0 → 4.
- **Auto planner on Qwen2.5-0.5B (f16 weights, 1 slot, default ctx 8192, greedy 16 tokens):** budget
  14000 MiB → full GPU 24/24 (est. 1431.7 MiB); 900 MiB → `hybrid(auto): 17 GPU layers + 7 CPU`
  (894.3 MiB; 18 layers would need 930.0); 700 MiB → 11 GPU layers (680.2 MiB); 400 MiB → 3 GPU
  layers (394.8 MiB); 250 MiB on `--device gpu` errored with 0 GPU layers fit and next layer needing
  323.4 MiB (exit 1); 100 MiB with `--device auto` fell back to CPU with label `cpu (auto: 0/24 GPU
  layers fit within 100 MiB budget; 1 layer would need 323.4 MiB)`. All f16 full/hybrid outputs were
  identical to the CPU/GPU reference. With `--kv-type int8` under the same budgets the planner chose
  **18** GPU layers at 900 MiB (892.9 MiB) and **12** at 700 MiB (691.1 MiB), versus 17 and 11 for
  f16; all int8 outputs matched the full-GPU int8 output. `--gpu-weights q8_0 --gpu-layers auto
  --vram-budget-mib 800` chose 23 GPU layers (668.7 MiB; full offload would need 853.3 MiB) and
  matched the full-GPU q8_0 output. `LOKI_KV_TYPE=int8 LOKI_GPU_LAYERS=auto
  LOKI_VRAM_BUDGET_MIB=900` produced the same 18-layer hybrid plan.
- **Capacity demonstration (Qwen3-0.6B, 6 slots, ctx 16384, `--gpu-layers auto`,
  `--vram-budget-mib 12000`):** f16 planned `hybrid(auto): 25 GPU layers (last) + 3 CPU layers`
  (weights 1046.8 MiB, kv 9600.0 MiB f16, total estimate 11726.3 MiB) and answered a completion;
  int8 planned **full** `gpu(auto): 28 GPU layers` (weights 1136.8 MiB, kv 5544.0 MiB int8, total
  estimate 7381.5 MiB) and ran on the 16 GB RTX 4080.
CPU/hybrid decode optimization (paired runs, baseline `81190dc` vs optimized release binary,
64 decode tokens, ctx 512, temp 0):
- CPU decode tok/s: SmolLM2-135M 31.3–32.6 → **127.6–136.6** (~4.1×); Qwen2.5-0.5B 11.9–12.0 →
  **46.2–56.0** (~4.3×); Qwen3-0.6B 11.7–11.4 → **44.9–46.7** (~4.0×). Short 16-token outputs
  matched baseline exactly on all three models.
- Hybrid (`qwen2.5-0.5b-instruct --gpu-layers 8`): f16 17.6–18.1 → **84.1–86.6 tok/s** (~4.8×);
  q8_0 17.4–18.3 → **77.8–80.1 tok/s** (~4.4×), outputs identical and decode works. Full-GPU f16
  decode is unchanged within run-to-run noise (no GPU decode path changed outside an error-rollback
  fix).
- Long CPU prompt (168 tokens, ctx 1024): prompt ~48.7–50.9 → **68.2–76.0 tok/s** (~1.4–1.5×);
  F16C/GQA attention gather also helps batched prefill. A live manager check with all changes:
  Qwen2.5 CPU 52.8 tok/s, hybrid-8 84.0 tok/s, greedy output identical.
- A 2-slot CPU server repeating a 5-token completion returned HTTP 200 twice with `cached_tokens`
  0 → 4. Attention dot/softmax loops remain scalar; f16→f32 KV conversion uses F16C when available
  and the f32 KV buffers add ~`capacity * (key_len + value_len) * 4` bytes per active scratch
  (e.g. ~8 MB at 8192 ctx for a 128/128-head-dim model).

Quantized AVX2/FMA dot kernels (release, CPU decode 64 tokens, ctx 512, temp 0, median of 3 paired
runs; models converted with `loki quantize`):
- Qwen3-0.6B → Q5_K 9.51→**38.66 tok/s** (4.07×), Q3_K 7.36→**44.49** (6.04×), Q2_K 7.87→**42.61**
  (5.41×), IQ4_XS 8.14→**52.58** (6.46×).
- Qwen2.5-0.5B → Q4_1 13.19→**54.04 tok/s** (4.10×), Q5_1 9.54→**47.37** (4.97×), IQ4_NL
  10.20→**59.03** (5.79×), MXFP4 10.26→**78.73** (7.67×), NVFP4 11.09→**61.13** (5.51×).
- Greedy 16-token raw outputs were byte-identical between the scalar-fallback baseline and the new
  kernels for all nine converted formats (Q2_K's degraded 2-bit text included); the batch `< 8`
  per-token fallback allow-list in `engine/src/forward.rs` is synchronized via
  `quant::dot_simd_supported` (`F16` included only when F16C is detected).

AVX-512 CPU kernels (release, Ryzen 9 7950X; full commands/tables in
[docs/CPU_AVX512.md](CPU_AVX512.md); shared machine, trial results reported):
- Per-type dot microbenchmark (working set row+x ≤256 KiB, L2-resident; GB/s counts combined
  row+4*n bytes): Q4_K 34.72→**65.13** (1.88×), Q5_K 26.44→**61.57** (2.33×), Q6_K 38.24→**62.82**
  (1.64×), Q8_0 53.46→**94.33** (1.76×), Q4_0 39.09→**70.77** (1.81×), IQ4_NL 38.87→**70.03**
  (1.80×). 27 of 34 types measure ≥1.00× and 7 below 1.00× (`nvfp4` 0.95×, `iq2_xxs` 0.94×,
  `iq2_xs` 0.95×, `iq3_xxs` 0.85×, `iq1_m` 0.89×, `bf16` 0.998×, `i32` 0.99×; `iq1_s`/`f16`/`i16`
  neutral ~1.00×, `f32` 1.03×, `i8` 1.08×). Dequantize-row wideners are bit-exact and 1.49–2.31×
  faster (`Q4_0`/`Q5_0`/`Q8_0`/`Q4_K`/`Q6_K`). Auto mode routes the five slower quant types plus
  `F16`/`BF16`/`I16`/`I32` to AVX2; `LOKI_SIMD=avx512` forces all 34 onto AVX-512.
- Qwen2.5-0.5B Q4_K_M CPU decode (64 tokens, ctx 512, `--runs 3`, two alternating trials;
  trial medians → mean): baseline `8f69344` 85.31/88.64 → 86.97 tok/s; new auto 110.27/104.05 →
  **107.16 tok/s** (1.23× baseline, 1.25× same-binary AVX2); `LOKI_SIMD=avx2` 85.24/86.53 → 85.88;
  `LOKI_SIMD=avx512` 108.43/103.85 → 106.14 (1.22× baseline). Prompt (5-token) medians: baseline
  59.7/56.8 ms, auto 42.9/49.4 ms.
- Synthetic Q4_K MoE fixture (147-token prompt, 64 decode tokens, `--runs 5`, two alternating
  trials, synthetic only; trial medians → mean): baseline 48.020/48.268 → 48.144 ms prefill and
  28.034/28.245 → 28.139 ms decode; auto 41.151/41.446 → **41.298 ms** (1.17×) and 25.461/24.121 →
  **24.791 ms** (1.14×); `LOKI_SIMD=avx2` 49.922 / 28.671 ms; forced `avx512` 40.230 / 24.957 ms
  (1.20× / 1.13× baseline). vs same-binary AVX2: auto 1.21× prefill / 1.16× decode.
- Greedy CPU outputs byte-identical across baseline, auto, `LOKI_SIMD=avx2`, and
  `LOKI_SIMD=avx512` on Qwen2.5-0.5B, Qwen3-0.6B, and SmolLM2-135M (32- and 48-token prompts) and
  the synthetic MoE fixture (16 tokens); GPU 32-token output unchanged. At that verification all
  475 unit/integration + 2 doctests = 477 tests passed (2 ignored) with default auto,
  `LOKI_SIMD=avx2`, and `LOKI_SIMD=scalar`.

GPU decode dispatch fusion (paired release runs, Qwen2.5-0.5B, 64 tokens, ctx 512, shared machine
so medians/ranges; baseline `c8ca8ed` vs fused `a805ea7`):
- Per-layer decode passes: 11 → **8** (13 → 9 for Qwen3) by fusing Q/K/V projections, RoPE + KV store,
  and Qwen3 Q/K RMSNorm. Dispatches per token: Qwen2.5 267→195 (−27.0%), Qwen3 367→255 (−30.5%),
  SmolLM2 333→243 (−27.0%), hybrid `--gpu-layers 8` 90→66 (−26.7%).
- Full-GPU decode medians: Qwen2.5 f16 143.1→**180.6 tok/s** (~1.26×), f32 112.0→**129.0** (~1.15×),
  q8_0 146.0→**186.2** (~1.28×); SmolLM2 f16 136.5→**169.1** (~1.24×); Qwen3 f16 91.0→**127.7**
  (~1.40×). Hybrid 8 f16 stayed ~flat (73.5→72.9; the CPU prefix dominates the GPU suffix).
- Greedy 16-token outputs stayed identical to baseline on all 3 models × f16/f32/q8_0, hybrid 8
  f16/q8_0, INT8 KV (Qwen2.5 and Qwen3), auto-planned hybrid, and the 169-token batched-prefill
  prompt. Engine tests +2 (row-grid coverage up to the 65535 boundary, fused host/WGSL uniform
  layout sizes); at that commit workspace 195 tests passed with grammar and speculative decoding
  included.

Dense GPU small-model decode speed (branch `feat/dense-gpu-speed`, based on merged master
`0497988`; RTX 4080 Vulkan release, shared machine, warm medians over two alternating trials of
3 runs after 1 discarded warm-up run each, ctx 512, greedy, 64 tokens,
`The capital of France is`, `f16` weights):
- Full-GPU paired before→after: SmolLM2-135M **216.2→691.5 tok/s** (3.20×, range 642.9–800.5),
  Qwen2.5-0.5B **188.6→385.5 tok/s** (2.04×, range 345.7–404.0), Qwen3-0.6B **145.9→325.1 tok/s**
  (2.23×, range 308.1–341.6). Separate warm runs reached ~850 / ~450 / ~345 tok/s; final
  merged-tree recheck (release, 5 runs, first discarded) medians were **845.0 / 449.6 / 369.5
  tok/s** (ranges 834.2–857.2 / 420.1–451.9 / 360.4–370.1; first-run shared-GPU outliers
  803.8 / 212.0 / 257.1), confirming the speedup on merged master `0497988`. 128-token
  medians were 662.3 / 420.4 / 341.6 tok/s (all >300); `q8_0` 64-token medians were 714.9 /
  477.7 / 436.8 tok/s. Prefill batch kernels were not changed: 43-token prompt prefill measured
  ~1,020 tok/s (SmolLM2), ~1,050 tok/s (Qwen2.5), ~810 tok/s (Qwen3) warm; 5-token prompts are
  fixed-overhead dominated (~10–18 ms).
- What changed: (1) dense solo decode dispatches in one compute pass (host encode ~1.2–1.4 ms →
  ~0.45–0.62 ms/token; correctness relies on wgpu-core per-dispatch tracker barriers, not a
  WGSL/WebGPU guarantee) plus next-token command-buffer prefetch hidden under GPU execution,
  with per-token `ForwardState` written before submit; (2) warp-per-row 8-rows-per-workgroup
  decode matvec/QKV/gate-up kernels for f16/f32/Q8_0 (`matvec_grid`), installed in the shared
  runner builder. Shader per-element arithmetic is unchanged; the reduction order changed to
  deterministic 32-lane warp trees wherever that shared builder is used — solo decode, paged KV
  (`forward_paged`/`encode_step`), hybrid GPU suffixes (`forward_from_hidden`) and dense/router
  steps of GPU MoE runners — so future bit-exact comparisons/tolerances against pre-change
  logits must account for it. Paged KV, multi-slot `md_*`, hybrid and MoE keep their existing
  multi-pass/per-step encoding (only solo decode is single-pass + prefetched); only multi-slot
  `md_*` shaders and batched prefill/verify kernels retain the pre-change 256-lane reduction
  order (paged 16-token hash unchanged and byte-identical to dense; paged vs non-paged GPU
  logits remain bit-exact because both use the new shared kernels).
- Honest limits: small dense models <=~2B fully VRAM-resident can reach 300+ tok/s; dense 7–14B
  is bandwidth-limited below 300, dense 30–70B and >70B are physically impossible at 300 tok/s
  on the RTX 4080 (~0.72 TB/s; 4-bit 35B is ~18 GB/token → 5.4 TB/s needed), and 150–200 tok/s
  for >70B is only an aspirational tiny-active MoE case (active set must fit in VRAM/cache).
  Full methodology, q8/128-token results, target matrix and deferred work are in
  [docs/DENSE_GPU_SPEED.md](DENSE_GPU_SPEED.md). Verification: `cargo fmt --all -- --check` clean;
  `cargo check --workspace --all-targets` and `--features fixtures` zero warnings; `cargo test
  --workspace` and no-adapter skip counts below; dense 32-token stdout SHA-256
  `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` (296 bytes) and dense/paged
  16-token SHA-256 `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8` (158 bytes)
  unchanged; greedy 32-token outputs byte-identical to the pre-change master `e09a119` binary on all
  three models with f16 and q8_0 weights; `cargo test --workspace` on merged tree `a65211b` + fullstack offload/fixes =
  **1041 passed, 0 failed, 2 ignored** (1039 unit/integration + 2 `loki-io` doctests; RTX 4080 zero
  GPU skips; `loki-engine` lib 491 passed + 1 ignored incl. new `matvec_grid_maps_every_row_once`
  and `dense_gpu_weight_formats_and_row_tails_match_reference`); no-adapter skip counts in
  [docs/PORTING.md](PORTING.md); release `loki-cli` and `loki-engine --features fixtures --examples`
  builds succeed; behavior-preserving reproduction script added at `scripts/bench_dense_gpu.ps1`.

Continuous multi-slot batched GPU decode was verified on branch `feat/continuous-batch` (release,
RTX 4080 Vulkan; Qwen2.5-0.5B unless noted; shared machine, medians/ranges):
- **Solo/prefill unchanged:** 64-token ctx-512 f16 bench (3 runs × 2 interleaved): baseline median
  234.4 tok/s (221.4–236.6) vs new 231.8 (222.7–235.3, −1.1% within noise); q8_0 +0.3%, int8 KV
  +0.3%, f32 −0.7%; steady prompt bench ~350 tok/s both. Short-prompt output and a 157-token prompt
  output are identical (prefill 248 → 228 ms).
- **6-agent server** (`--max-concurrency 6 --ctx-size 1024`, six distinct prompts × 64 tokens,
  greedy, 7 rounds; aggregate tok/s baseline → new): n=1 200.0 → 189.9 (noise; same solo path),
  n=2 258.2 → 386.8 (1.50×), n=4 259.4 → 637.7 (2.46×), n=6 291.4 → 915.9 (3.14×; per-request
  median latency 1296 → 415 ms, wall median 1318 → 419 ms), shared-prompt n=6 292.1 → 929.7 (3.18×,
  `cached_tokens` 4 on all 6 slots). Every response text, finish reason, usage and completion-token
  count was identical in all rounds for n=1/2/4/6 and the shared-prompt round; all rounds were
  deterministic.
- **Formats/architectures, 6 concurrent, baseline vs new identical outputs:** int8 KV 2.27× wall,
  q8_0 2.25×, f32 1.92× (24 tokens), Qwen3-0.6B 2.14× (Q/K-norm shader), SmolLM2-135M 1.84×,
  `--speculative prompt` 1.64–2.08× (byte-identical to `--speculative off`; `/stats` shows
  speculative rounds), int8 + `--speculative prompt` 2.37×, auto-planned hybrid (`--gpu-layers auto
  --vram-budget-mib 900`, 19 GPU + 5 CPU layers) 1.02× (unbatched fallback). Repeated shared 47-token
  prompt reported `cached_tokens` 46 on all 6 slots with identical output.
- **Interaction checks (new == baseline):** mixed max_tokens 8–64 with stop strings and a second
  wave entering freed slots; 20 rapid sequential requests; 4 concurrent SSE streams whose concatenated
  text equals non-stream; cancelling a long stream after 2 chunks then serving normal and concurrent
  requests; seeded non-greedy sampling (temperature 0.7, top_p 0.9, seed 42, 4/4 byte-identical,
  repeat deterministic except per-slot prompt-cache hits); concurrent schema-constrained JSON under
  `--speculative prompt` (all valid, `finish_reason: "stop"`, byte-identical).
- **Tests:** 6 new coordinator unit tests (solo fast path, convergence from an in-flight solo peer,
  late arrival, panic/error recovery, >8-slot capping); 295 unit/integration tests + 2 `loki-io`
  doctests passed at that merge point, the audit-fix tree had 308 unit/integration tests + 2
  doctests, and the later audit-fix + paged-KV + hardening + follow-up tree reached 343
  unit/integration tests + 2 doctests at that point (final workspace counts are in Testing below).
- **Post-merge (`4a51f03`) integration verified (release, RTX 4080 Vulkan, Qwen2.5-0.5B):**
  - *Slot persistence on the 6-slot shared KV pool:* with `--prompt-cache-dir` (f16 and int8),
    repeating `The capital of France is` gave `cached_tokens` 0 → 4 and identical ` Paris. It is`;
    after filling all 6 slots concurrently, stopping and restarting with the same directory, `/slots`
    showed cached tokens restored on all 6 slots (f16 and int8), and repeating the 6 prompts returned
    identical responses with per-slot `cached_tokens` > 0; 6 auto snapshot files were written
    (f16 98–172 KB, int8 52–92 KB per slot). Manual `POST /slots/{id}?action=save|restore|erase` with
    `--slot-save-path` worked for f16 and int8 on the shared pool: saving an idle slot while another
    slot was decoding returned 200, save/restore of the busy slot returned 409, `erase` cleared the
    slot cache (`cached_tokens` 0) and `restore` brought the cached prefix back (`cached_tokens` 4)
    with identical output.
  - *Logprobs + batching:* under `--speculative prompt` 6-slot servers, 6 concurrent chat requests
    (`logprobs:true, top_logprobs:2`, max_tokens 16, temp 0) and 3 concurrent `/v1/completions`
    (`logprobs:2`) matched the master baseline exactly — content, token lists/bytes/offsets and all
    logprob/top_logprob values had **max absolute difference 0.0** (chat wall 434 vs 854 ms).
    Concurrent `logit_bias` requests mixed with normal requests matched baseline; bias `-100` on the
    ` Paris` token flipped `Paris.` → `Lyon.`.
  - *Non-regression:* 5-round 6-slot f16 bench n=6 294.8 → **927.4 tok/s** (3.15×), n=4 2.25×,
    n=2 1.46×, shared-prompt n=6 292.0 → **947.2 tok/s** (3.24×), all rounds byte-identical to
    baseline; int8 KV 2.14× identical; `--speculative prompt` identical to baseline off (1.95× wall);
    constrained JSON 4-way valid/identical; solo short prompt and auto-planned hybrid outputs
    identical.

Paged / streamed GPU KV cache was verified on the RTX 4080 (Vulkan, release) against the master
`5f6ae77` baseline binary; full details and stats are in [docs/PAGED_KV.md](PAGED_KV.md):
- **Non-paged regression:** Qwen2.5-0.5B f16/int8 greedy outputs unchanged; `bench --max-tokens 64
  --ctx-size 512 --runs 3` f16 tok/s baseline 110.0 / 171.5 / 183.3 vs new non-paged 109.0 / 173.9 /
  179.7 vs paged resident (`--kv-pool-mib 16`) 107.8 / 167.1 / 179.1 (cold first run; within noise).
- **Resident parity:** Qwen2.5 f16/int8 raw and chat outputs byte-identical to baseline;
  `--speculative prompt` identical to `off` and baseline; resident stats showed 24 loaded pages,
  `streamed_layer_submits: 0`, zero disk bytes, and 1512 page hits over 64 tokens.
- **6-slot eviction server** (`--max-concurrency 6 --ctx-size 1024 --kv-pool-mib 8`, pool 128 of
  1152 logical f16 pages): six concurrent distinct prompts × 24 tokens all byte-identical to
  baseline; `/props` `kv_paging` reported `evictions: 3472`, `writebacks: 3456`, `page_loads: 3600`,
  `bytes_read: bytes_written: 226492416`; prompt-cache repeat returned `tokens_cached: 4` with
  identical output; `/slots` save/erase/restore (28 tokens, 344,256-byte snapshot) and a fresh
  server restart with `--prompt-cache-dir` (slot 0 restored, 28 cached tokens, lazy 24-page reload,
  `tokens_cached: 4`, identical output) both worked.
- **Streamed mode (outputs identical to baseline):** Qwen2.5 f16 pool 1 MiB (16 pages of 64 KiB)
  19.24 ms/token vs 8.64 baseline, 94.5 MiB read / 95.0 MiB written over 64 tokens (1536 layer
  submits); Qwen2.5 int8 `--kv-page-kib 128` (68 KiB pages, 15 pages) 18.79 vs 10.85 ms/token,
  100.4 / 101.0 MiB; Qwen3 f16 pool 4 MiB (64 pages) 21.61 vs 8.76 ms/token, 224.6 / 65.7 MiB and
  1008 streamed layer submits (resident for early positions, streamed once active pages exceed 64).
  Qwen2.5 `--kv-page-kib 8` page-boundary runs and hybrid `--gpu-layers 8` resident/streamed/spec
  runs also matched baseline.
- **Limit notes:** Qwen3 int8 default 64 KiB pages need 32 pages/layer; `--kv-pool-mib 1` is
  rejected clearly and `--kv-pool-mib 2` (56 × 36 KiB) streamed 64 tokens identically to baseline.
  Paged mode disables MD/continuous batching (no coalesced multi-row pass), uses host-mediated
  synchronous page I/O, and streams whole layers rather than sub-page tiles.
- **Audit hardening (post-merge):** independent audit fixes were verified on the RTX 4080:
  logical KV buffer limits (32-bit words / 64 GiB / `max_buffer_size`) are skipped in paged mode
  (H1); mid-restore paged container write failures invalidate the slot, reset runner position and
  clear engine cached tokens/persisted tracking so the next request full-prefills correctly (H2);
  clean evictions preserve `disk_valid` and never-written re-allocations do no disk I/O (M1);
  mutex poison/panic unwinds mark the manager poisoned and surface `poisoned`/`last_error` in
  `/props`, readback uses an RAII unmap guard (M2); `ensure_layer` uses a free-slot stack,
  resident-prefix fast path and reused scratch buffers (M3: 64-token f16 bench non-paged median
  234.8 tok/s vs paged resident 64 KiB median 233.9 and 4 KiB page target 231.6 — no regression);
  staging/readback slots derive from a 1 MiB per-class budget (16 MiB pages: 1+1 = 32 MiB
  overhead, M4); snapshot/restore lock per layer and `/props`/`Engine::kv_paging_stats()` return
  cached non-blocking stats (during a 96-token streamed request `/props` averaged 4.0 ms, max
  19.2 ms, M5). Container create cleanup removes both partial files (L1); docs/contracts updated
  (L2). 6-slot eviction parity (`evictions 2176`, `page_loads 2304`), resident/streamed/int8/
  hybrid parity, autosave skip (auto-file hash/mtime unchanged), prompt-cache restart with lazy
  24-page reload, `/slots` save/erase/restore and audit API fixes (canonical `logit_bias`, oversized
  schema 400, valid JSON schema `finish_reason: stop`, non-ASCII completion logprob offsets)
  re-passed on the merged tree. Focused follow-up: `--gpu-layers auto` + paging rejects clearly
  before backend setup; container create failures report required bytes/GiB + path + free-space
  hint and clean partial `.bin`/`.meta`; mid-loop restore failure at layer 1 verified in GPU and
  engine tests (layer-0 container bytes written, slot invalidated, pos/cache reset, retry works);
  shared RAII unmap guard covers all paged and non-paged readback paths.

Speculative decoding was verified on the merged tree (RTX 4080 Vulkan + Ryzen 9 7950X, release,
greedy, ctx 1024):
- **Correctness:** greedy 16-token `The capital of France is` outputs are identical between
  `--speculative off` and `--speculative prompt` / `auto` for SmolLM2-135M, Qwen2.5-0.5B and
  Qwen3-0.6B on `--device cpu`, GPU f16 and GPU q8_0, and match the known baselines (qwen3 q8_0
  keeps its near-tie `country` wording in both modes). 64-token repeat (raw and chat) outputs are
  identical on all three models and backends; edge cases match `off` exactly: `max_tokens` 1–7
  cutting a verified batch, stop strings (`Paris`, `It is`, `Europe`, `largest city in Europe`,
  `HTTP`) ending inside a verified batch, immediate EOS (0 tokens, `finish: stop`), greedy penalties
  (`frequency 0.6 / presence 0.4 / repetition 1.15`), and non-greedy `temperature 0.8 --seed 42`
  (byte-identical output, speculation disabled, zero rounds).
- **KV formats and planner:** with `--kv-type int8 --device gpu` the 16-token short prompt matches
  the int8 baseline (` Paris. It is the largest city in the world. It is also the capital`), and a
  64-token repeat chat is identical between `off` and `prompt` on full GPU int8 (184.5 → 342.0
  tok/s, 9 rounds, 53/53 drafts), CPU int8 (74.7 → 105.8 tok/s) and hybrid `--gpu-layers 8` int8
  (103.1 → 107.6 tok/s, 2 rounds, 12/12 before the gate backed off). Hybrid f16 `--gpu-layers 8`
  (116.2 → 111.2 tok/s, 2 rounds, 12/12) and the auto planner (`--gpu-layers auto
  --vram-budget-mib 900 --ctx-size 1024`, label `hybrid(auto): 19 GPU layers (last) + 5 CPU layers`,
  both f16 and int8) are also output-identical; after the master CPU-prefix speedups, hybrid
  verification (CPU prefix batch + token-by-token GPU suffix rows) is no longer clearly profitable,
  so the cost gate backs off after two rounds.
- **Server smoke** (`loki serve qwen2.5-0.5b-instruct --device gpu --models-dir E:\loki\models
  --speculative prompt --port 18101 --ctx-size 1024 --max-concurrency 2`): `/props` reported
  `speculative: true`, `speculative_mode: "prompt"`, `draft_max: 6`, `kv_type: "f16"`; a repeat
  `/v1/chat/completions` returned identical text twice with `cached_tokens: 79` on the second call;
  `/stats` `last_generation` showed `speculative_rounds: 5, draft_tokens_offered: 30,
  draft_tokens_accepted: 30`; `/metrics` and `/v1/load` accumulated the speculative counters.
- **Grammar + speculation (re-checked after the JSON-constraint merge):** servers with
  `--speculative prompt` (port 18110) and `--speculative off` (port 18111) on CPU, Qwen2.5-0.5B,
  ctx 1024: a `response_format` `json_schema` request (`city:string`,
  `population_millions:number`, `capital:boolean`, all required, `additionalProperties:false`,
  `max_tokens: 96`, temp 0, seed 7) returned HTTP 200 with `finish_reason: "stop"` and
  schema-valid JSON (`{"capital": true, "city": "Paris", "population_millions": -7.85599E+05}`),
  byte-identical to the `off` server and to a repeated request; `/stats` `last_generation` showed
  `speculative_rounds: 0, draft_tokens_offered: 0, draft_tokens_accepted: 0` and `/v1/load`
  speculative counters stayed 0. A streaming `json_object` request concatenated to valid JSON
  (`finish_reason: "stop"`), an unsupported schema keyword returned `400`, and plain chat on the
  same `--speculative prompt` server still speculated (5 rounds, 30/30 drafts) with content
  identical to the `off` server. GPU f16 short prompt and 3-run repeat chat were re-checked too
  (identical output; off 221.3 → `prompt` 405.0 tok/s, 1.83×, 9 rounds, 53/53 accepted).
- **Draft-model self-check:** SmolLM2-135M drafting for itself (`--speculative draft --draft-model
  smollm2-135m-instruct`) is identical on CPU and GPU with 100% acceptance (2 rounds, 12/12 on the
  16-token short prompt: CPU 243.7 → 152.5 tok/s, GPU 274.7 → 172.1 tok/s). No distinct compatible
  draft/target pair exists locally (Qwen2.5-0.5B + Qwen3-0.6B fails the strict check: token 151665
  differs `[PAD151665]` vs `<tool_response>`), so no draft-model speedup is claimed; self-draft is
  slower because the CPU draft costs as much as the target and its prefill is counted in prompt
  time.
- **Prompt-lookup speedup** on a repeat-heavy chat request (Qwen2.5-0.5B asks the model to repeat a
  ~60-token paragraph verbatim; 64 generated tokens, default `--draft-max 6`; GPU 5 runs, CPU/q8_0 3
  runs, median):

  | Backend / weights | Mode | Decode tok/s | Decode ms | Rounds | Drafts offered/accepted | Avg accepted/round | Speedup |
  |---|---|---:|---:|---:|---:|---:|---:|
  | GPU f16 | off | 224.1 | 285.6 | – | – | – | 1.00× |
  | GPU f16 | `prompt` (K=6) | **423.2** | 151.2 | 9 | 53 / 53 | 5.89 | **1.89×** |
  | CPU f16 | off | 79.40 | 806.1 | – | – | – | 1.00× |
  | CPU f16 | `prompt` (K=6) | **107.74** | 594.0 | 9 | 53 / 53 | 5.89 | **1.36×** |
  | GPU q8_0 | off | 239.9 | 266.8 | – | – | – | 1.00× |
  | GPU q8_0 | `prompt` (K=6) | **421.9** | 151.7 | 9 | 53 / 53 | 5.89 | **1.76×** |

  With `--draft-max 8` the same request reached 490.5 tok/s (2.19×) on GPU f16, 119.6 tok/s (1.51×)
  on CPU f16 and 442.9 tok/s (1.85×) on GPU q8_0. On CPU the row-reuse verification path runs on the
  low-latency decode pool with a thread-local dequantized row buffer and AVX2 dequant wideners
  (Q4_0/Q5_0/Q8_0/Q4_K/Q6_K, bit-identical to the scalar path); master's faster CPU decode raised
  the baseline ~6×, so the relative CPU speculative gain is smaller than before the merge while
  absolute throughput is much higher.
- **Non-repetitive prompt** (`The city of Paris is known for`, 64 raw tokens, 5 runs, median):
  Qwen2.5-0.5B GPU f16 off 240.9 → `prompt` 231.3 tok/s (−4.0%, `auto` 228.1) and CPU off 94.0 →
  `prompt` 88.2 tok/s (−6.2%): one unproductive 6-draft probe after which the gate backs off for the
  remaining tokens. A failed probe costs about one batched verification, a larger share on short
  completions, which is why speculation stays **off by default** (`--speculative auto` / `prompt` /
  `draft` enables it).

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

Disk-persistent prompt cache + slot save/restore API verified (Qwen2.5-0.5B, release, ctx 512,
`temperature: 0`):
- **CPU auto persistence (`--prompt-cache-dir`):** first request `cached_tokens: 0`, repeat `4`;
  slot 0 auto-saved to `<fingerprint>-slot-0.lokikv` (98,416 bytes for 8 cached tokens including
  token ids). Restarting the same server/dir restored `/slots` `n_prompt_tokens_cache: 8` and the
  first request after restart reported `cached_tokens: 4` with identical output ` Paris. It is`.
  Repeated chat reused `33` tokens after restart; a 4×paragraph prompt (59 cached tokens) reused
  `55`. Corrupting the auto file and restarting still started the server, logged
  `prompt cache warning: ... truncated (23 bytes, header needs 80)`, showed zero cached tokens and
  produced `cached_tokens: 0`. `POST /v1/cache/clear` returned 200, emptied `/slots`, deleted the
  auto file, and a further restart had `cached_tokens: 0`.
- **Background autosave (async) vs master `757bee3` (sync) — audit re-run:** live release
  `loki serve` on the RTX 4080 + Gen5 `C:`, Qwen2.5-0.5B f16 KV, ctx 1024, `--prompt-cache-dir`,
  440-token prompt + 8 `ignore_eos` completion tokens, changed suffix each request (421–425 cached
  tokens reused, full snapshot rewritten), 15 timed requests per trial x 3 alternating trials.
  **6 slots, waiting for `/slots` idle between requests (slots available; excludes queueing behind
  prior autosave):** baseline changed-cache latency median **73.05 ms** (mean 73.98, range
  68.64–92.85, trial medians 73.44 / 73.81 / 71.16) vs async median **65.38 ms** (mean 67.06,
  range 61.98–85.39, trial medians 68.39 / 64.66 / 64.83), i.e. **-7.67 ms median (-10.5%)**;
  background worker completion lag median 10.9–19.2 ms per trial (max 28.2–34.8 ms) vs 0.56–0.62 ms
  `/slots` poll overhead. Snapshot files: 5,494,604 bytes for 447 cached tokens (12,288 B/token f16
  KV + 4 B token ids + 80 B header). Identical repeat: 47.8–49.3 ms baseline / 52.1–60.0 ms async,
  auto-file SHA-256/mtime/size unchanged in all trials. (The earlier commit benchmark on the same
  hardware/methodology measured 82.90 vs 68.90 ms = -14.0 ms / -16.9% with 25 requests/trial; the
  shared-machine run-to-run spread is real, so both are reported honestly.) **Single-slot
  (`--max-concurrency 1`) back-to-back sequential changed requests (no idle wait):** baseline
  median 70.19 ms/request (mean 72.22, range 66.41–95.24; total wall 1129.7 / 1076.4 / 1044.3 ms
  for 15 requests) vs async median 68.60 ms/request (mean 70.13, range 64.93–85.33; total wall
  1076.9 / 1046.8 / 1032.6 ms; worker tail lag 23.7 / 22.8 / 10.8 ms after the last response):
  sequential critical-path time is effectively unchanged because request `i+1` waits on the
  draining slot while request `i`'s snapshot runs. Isolated single-slot changed requests on an idle
  slot (5 per trial x 3, idle wait before each): baseline median 70.50 ms (67.24–85.77) vs async
  median 62.47 ms (58.94–81.14), with the snapshot finishing ~10.8–23.7 ms after the response.
  **Live restart/erase/clear (async release):** restart with the same cache dir restored the cached
  slot (`cached_tokens: 439`, byte-identical output, 176 ms request), `POST /slots/0?action=erase`
  removed its auto file and left the slot at 0 cached tokens, `POST /v1/cache/clear` returned 200
  and left zero auto files and all slots at 0 cached tokens, a restart after clear restored zero
  cached tokens and the next request reported `cached_tokens: 0`, with no prompt-cache warnings.
  **Tests:** 34 background-autosave engine tests (12 initial + 12 audit-round tests: mixed-waiter
  `notify_all` wakeup, successful-restore queued supersede/stale-file removal, restart
  non-resurrection, validation-failed restore preserving pending autosave, clearing-epoch concurrent
  admitted request leaving no auto files, concurrent flush callers, dead-worker recovery with free
  slots, `flush_persistence` error on worker death, shutdown join-Err warning + synchronous pending
  flush, spawn-failure sync fallback, snapshot-write panic runner-poison recovery, worker runner-lock
  independence for another slot's decode [not actual snapshot-readback overlap]; the manual-save
  preservation case is an extended initial test, plus 10 follow-up regressions: worker-death exit
  guard waking parked flush/save waiters, worker-death exit guard waking parked acquire and
  recovering multiple reserved slots, clear with dead-worker active job, clear waiting for a
  synchronous fallback write and preventing auto-file resurrection, panic-safe clearing-epoch reset,
  concurrent direct clear serialization, save wake-race `SlotBusy`, non-invalidating restore failure
  requeuing a canceled autosave, final wipe ending the clearing epoch atomically before a post-clear
  completion, restore failure after a concurrent clear not requeueing the stale old-epoch autosave)
  plus 2 serve tests for `/v1/cache/clear` admission
  serialization/409/spawn_blocking and concurrent `begin_request` non-serialization; all pass and
  existing autosave tests call `flush_persistence()` before asserting files.
- **GPU f16 + int8 KV + hybrid auto persistence:** full GPU f16 and `--kv-type int8` both saved and
  restored (98,416 and 52,336 byte files), reporting `cached_tokens: 4` with identical output after
  restart (`n_prompt_tokens_cache: 8`); hybrid `--gpu-layers 8` saved a 147,584-byte combined
  CPU-prefix + GPU-suffix snapshot and restored `cached_tokens: 4` with identical output after
  restart (`n_prompt_tokens_cache: 12`).
- **Manual API:** on CPU and GPU f16, a 16-token prompt (` Paris. It is the largest city in Europe
  and the second largest in the world`, 20 cached tokens, 245,920-byte snapshot) → `save` 200
  `saved: true` + file exists (JSON filename, query filename, and default `slot-0.lokikv` forms);
  `erase` 200 cleared the slot (`cached_tokens: 0` on recompute, identical output); `restore` 200
  `tokens: 20`, next request reported `cached_tokens: 4` and byte-identical output. `../x`,
  `sub/x`, `..`, `a\\b`, `.hidden`, empty filename → `400 invalid_filename`; invalid JSON → `400`;
  corrupt/truncated file → `400 invalid_snapshot` (server stayed healthy, existing cache intact);
  missing file → `404 snapshot_not_found`; slot 99 → `404` for save/restore/erase; unknown/missing
  action → `400`; saving a busy slot during an in-flight request → `409 slot_busy`; save/restore
  without `--slot-save-path` → `400 slot_save_not_configured` with
  `slot save path not configured (--slot-save-path)`.
- **Regression:** `--max-concurrency 6` server reported `total_slots: 6` in `/props` and six
  `/slots` entries, repeated completion gave `cached_tokens` `0 → 4`, and `/v1/cache/clear`
  returned 200 and reset the cache.

Server verification against Qwen2.5-0.5B (and spot checks of Qwen3 thinking output over HTTP) covered: API-key auth (`Bearer` and `x-api-key`), `health`,
`props`, `models` + doubled `/v1/v1` prefix, tokenize/detokenize round-trips, `apply-template`,
non-stream and SSE chat completions (including `include_usage`), `/v1/completions` (`echo`),
llama.cpp `/completion` (non-stream and SSE final object with tokens), Anthropic `/v1/messages`
(non-stream, SSE block lifecycle, stop sequences, model-label echo), `count_tokens`, error shapes
(404 model, 400 image/JSON-mode/max_tokens=0), `/slots`, `/v1/load`, `/stats`, `/metrics`,
`/v1/cache/clear`, `OPTIONS`, and the 404 fallback. Readiness `503 model_loading` /
`model_load_failed` paths are covered by unit tests with a not-yet-loaded state.

Constrained JSON output (`response_format`) was live-verified on CPU (release, Qwen2.5-0.5B-Instruct,
ctx 1024, `temperature: 0`):
- Non-stream `json_object` (`"List three colors as JSON."`) returned HTTP 200,
  `finish_reason: "stop"`, and a parseable object (e.g. `{"colors":[{"name":"Red","hex":"#FF0000"},
  {"name":"Blue","hex":"#0000FF"},{"name":"Green","hex":"#00FF00"}]}`); streaming `json_object`
  concatenated to a valid object and ended with `finish_reason: "stop"`/`[DONE]`.
- Non-stream `json_schema` (`city:string`, `population_millions:number`, `capital:boolean`, all
  required, `additionalProperties:false`) returned `finish_reason: "stop"` and
  `{"capital": true, "population_millions": -1, "city": "Paris"}` (schema-valid; values are
  model-dependent). The same schema with `stream:true` + `include_usage` sent 28 SSE events whose
  concatenated content parsed to the same valid object, ended with `finish_reason: "stop"`, a usage
  chunk (`completion_tokens: 24`), and `[DONE]`.
- An `enum`/`const`/`items` schema (`answer` in `yes`/`no`, `confidence` const `1`, string-array
  `tags`) returned `{"answer": "yes", "confidence": 1, "tags": ["capital", "France"]}` with
  `finish_reason: "stop"`.
- Unsupported `pattern` returned `400 invalid_request_error`:
  `invalid response_format json_schema: unsupported JSON schema keyword 'pattern' (supported:
  type, properties, required, additionalProperties, items, enum, const; ignored annotations:
  title, description, $schema, default, examples)`. `tools` + `response_format`, non-empty `stop`
  + `response_format`, and `max_tokens: 0` + `response_format` each returned `400` with a specific
  message. `{"type":"text"}` and requests without `response_format` returned normal text (`200`).
- On Qwen3-0.6B (CPU), the same schema with `enable_thinking` omitted, `true`, or `false` all
  returned valid JSON with `finish_reason: "stop"` (standalone newline/indentation loops are
  prevented by the structural-whitespace mask), and a `get_weather` tool request still parsed to
  `finish_reason: "tool_calls"` with `tool_calls[0].function = {"name":"get_weather",
  "arguments":"{\"city\":\"Paris\"}"}` (reasoning stayed in `reasoning_content`).
- On the merged tree, the same `json_schema` request against a `--speculative prompt` server
  produced valid JSON, `finish_reason: "stop"`, `speculative_rounds: 0` in `/stats`, byte-identical
  content to a `--speculative off` server, and valid streaming `json_object` output, while plain
  chat on that server still used prompt-lookup speculation.

OpenAI logprobs + `logit_bias` were live-verified on CPU (release, Qwen2.5-0.5B-Instruct, ctx 1024,
`temperature: 0`, `enable_thinking: false`); streaming and non-stream checks passed:
- Chat non-stream `logprobs: true, top_logprobs: 3, max_tokens: 8` returned HTTP 200,
  `finish_reason: "stop"`, content `'The capital of France is Paris.'`, and 7 `logprobs.content`
  entries matching `completion_tokens: 7`; entry 0 was `The` (`bytes:[84,104,101]`,
  `logprob:-0.2176`) with top 3 `The -0.2176`, `Paris -1.9228`, `the -5.0660`, descending and
  containing the chosen token; concatenated entry bytes reproduced the content, and a deterministic
  repeat returned identical content + logprobs. Chunked SSE with `include_usage` returned the same
  content and 7 entries attached to content chunks, `finish_reason: "stop"`, usage chunk
  (`completion_tokens: 7`), and `[DONE]`. `top_logprobs: 0` returned chosen-only entries with empty
  top lists; `logprobs: false` returned `logprobs: null`; invalid `top_logprobs` (`21`, `-1`, or
  supplied without `logprobs: true`) returned `400 invalid_request_error`.
- `/v1/completions` with `logprobs: 3` (`"The capital of France is"`, 8 tokens) returned
  `text: " Paris. It is the largest city in"`, tokens `[" Paris", ".", " It", " is", " the",
  " largest", " city", " in"]`, `token_logprobs` starting `[-0.8372, -0.6115, -1.5361, ...]`,
  `top_logprobs` maps containing the chosen token with matching logprob, and `text_offset`
  `[0, 6, 7, 10, 13, 17, 25, 30]`; streaming returned the same text/tokens/logprobs/offsets plus
  usage chunk and `[DONE]`. `logprobs: 21`/`-1` returned `400`; omitted logprobs preserved
  `"logprobs": null`; `echo: true` offsets started after the prompt (`"Hi"` -> `[2, 4, 5]`).
- `logit_bias`: chat baseline content `'The capital of France is Paris'`; boosting token id `19846`
  (`" Berlin"`) by `+100` made the first generated token `" Berlin"` with logprob `0.0` (top
  alternative `The -84.35`) and content `' Berlin Berlin Berlin Berlin Berlin'`. In legacy
  completions, baseline first token was `" Paris"` (token `12095`); biasing `12095` by `-100`
  changed the first token to `" ______"` and the text to `' ______. A. London B'`. Boundary biases
  `-100`, `{ }`, `0`, and `null` were accepted. Malformed keys (`x`, `-1`, `1.5`), non-number
  values (`"x"`), out-of-range values (`101`, `-101`), token id `999999` (vocab 151936), and
  non-object biases each returned `400 invalid_request_error` with a specific message. A greedy
  request with `frequency_penalty: 0.5`, `presence_penalty: 0.3`, and bias `+25` repeated
  deterministically with matching logprobs.
- Grammar + logprobs: `response_format: {"type":"json_object"}` with `logprobs: true,
  top_logprobs: 2` returned `finish_reason: "stop"`, content
  `{\n "color1": "red",\n "color2": "blue"\n}`, and 16 entries matching
  `completion_tokens: 16`. A constrained schema request (`capital: boolean`,
  `additionalProperties: false`) with `+100` bias on token `14990` (`"hello"`, disallowed
  everywhere by that schema) still produced `{\n"capital": true\n}` with `finish_reason: "stop"`,
  7 entries, and no `hello` token, confirming bias-before-mask ordering.
- Regressions: plain chat with logprobs omitted vs `logprobs: false` had identical non-stream
  content and identical stream chunk sequences with all `"logprobs": null`; prompt cache reuse
  increased `cached_tokens` `24 -> 40` and `/slots` returned HTTP 200; Qwen3-0.6B `get_weather`
  tool calls (with and without `logprobs: true, top_logprobs: 2`) returned
  `finish_reason: "tool_calls"` with `function.name: "get_weather"`, arguments
  `{"city":"Paris"}`, and 19 logprob entries matching `completion_tokens: 19`. A
  `--speculative prompt` server produced prompt-lookup stats
  (`speculative_rounds: 1`, `draft_tokens_offered: 6`, `draft_tokens_accepted: 6`) and identical
  stream/non-stream text for plain greedy completions; requests with logprobs or non-empty
  `logit_bias` reported `speculative_rounds: 0` and still matched the baseline text/logprob shapes.

## Known limitations (short list)

- **No CUDA backend.** The GPU path is portable wgpu/WGSL (Vulkan/DX12/Metal), supporting dense
  `llama`/`mistral`/`qwen2`/`qwen3` models and `qwen3moe`/`mixtral` MoE models (Phase 1 + Phase 2A
  raw experts) via host-orchestrated routing + a sharded expert cache; shared-expert tensors and
  other MoE architectures are not yet supported (the `qwen4exp` architecture has its own wgpu
  hybrid runner documented below, `mimo2` has CPU + full-GPU/prefix-hybrid backends,
  `deepseek_v41` has an explicit wgpu hybrid runner with host-gathered Engram and host-staged
  routed experts, `muse-glimmer` has a wgpu GPU/hybrid prefix runner, and `glm5-next` has CPU +
  wgpu hybrid GPU/prefix-hybrid backends). `minimaxm31_sakura` runs on the CPU or as a wgpu hybrid
  (image input through an `mmproj` works with every dedicated backend, and DeepSeek-V4.1 needs none; DSpark/MTP/NextN drafting,
  paged/int8 KV, snapshots and speculation on the GPU (except Qwen4) are deferred; GLM-5.3-Flash block 45 is skipped; MiniMax rejects contexts above
  32768 tokens). `muse-glimmer` has a
  CPU backend and a wgpu GPU/hybrid prefix runner (see [docs/MUSE_GLIMMER_GPU.md](MUSE_GLIMMER_GPU.md)). Dense weights are re-encoded at load time to
  packed f16 (default), f32, or per-row Q8_0 (32-value blocks with a shared f32 scale, 9 bits/value)
  with dedicated WGSL kernels. MoE experts default (`--moe-expert-format auto`) to raw GGML block
  storage for 28 raw types (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q4_0`/`Q5_0`, low-bit `Q2_K`/`Q3_K`/
  `MXFP4`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ4_XS`/`IQ1_S`/`IQ1_M`, batch-2 `Q4_1`/`Q5_1`/`Q8_1`/`Q8_K`/
  `Q2_0`/`Q1_0`/`IQ4_NL`/`IQ3_XXS`/`IQ3_S`, batch-3 `TQ1_0`/`TQ2_0`/`NVFP4`/`PTQ1_0`; gate/up same
  type, down any supported raw type; e.g.
  Q4_K_M, Q8_K/IQ4_NL) copied verbatim from the GGUF mmap and decoded by `moe_raw_*` WGSL kernels;
  other/misaligned expert sources fall back to packed `f16`/`f32`/`q8_0` (or force packed via
  `--moe-expert-format f16|f32|q8_0`). GGUF blocks for dense weights are not consumed directly by
  the GPU and there is no multi-GPU support; multi-sequence batched decode covers full-GPU dense
  slots only (MD is disabled for MoE) and prompt prefill is batched only on the full-GPU path.
  Pure-Rust wgpu performance is below hand-tuned CUDA for large models.
- **No Gemma4 runtime architecture; legacy-v3 direct load covers canonical Qwen4-35B-A3B and
  DeepSeek-V4.1-Flash main + Engram companion containers.** GGUF files for the supported
  architectures (including `glm5-next`, `minimaxm31_sakura`, `deepseek_v41` CPU + wgpu hybrid
  GPU; `muse-glimmer` CPU + GPU/hybrid; `mimo2` CPU + GPU/hybrid), SafeTensors/PyTorch `.bin`/HF directories for
  `llama`/`mistral`/`qwen2`/`qwen3`/`qwen3moe`/`mixtral`, canonical Qwen4 legacy v3 `.ninfer`
  containers (`qwen4exp`) and DeepSeek-V4.1 main + Engram companion containers (`deepseek_v41`)
  are loadable by Loki today. Other legacy v3 architectures (standalone component-only Engram
  tables or non-DeepSeek text containers), legacy GGML and ONNX files and split GGUF checkpoints
  without an adapter are inspect-only with clear hints; `loki convert` supports the same Qwen4
  legacy v3 containers and rejects the DeepSeek two-container pair with a clear hint.
  `minimaxm31_sakura` keeps its dense weights in VRAM and shares the routed experts between a
  VRAM cache and the CPU, or runs on the CPU alone; `qwen4exp` adds
  the wgpu hybrid runner (dense weights/state/routed-expert cache in VRAM, PLE table/routing on
  the CPU, no full-GPU claim), `mimo2` supports CPU and GPU/hybrid execution, `deepseek_v41` adds
  an explicit wgpu hybrid runner (GPU dense/attention/indexer/mHC/raw-expert/Engram projection +
  host Engram gather and expert staging; see [docs/DEEPSEEK_V41_GPU.md](DEEPSEEK_V41_GPU.md)),
  `glm5-next` adds a wgpu GPU/hybrid prefix runner (expert-streaming hybrid, see
  [docs/GLM5_GPU.md](GLM5_GPU.md)),
  and `muse-glimmer` supports CPU plus a wgpu GPU/hybrid prefix runner (see
  [docs/MIMO2_GPU.md](MIMO2_GPU.md), [docs/QWEN4EXP_GPU.md](QWEN4EXP_GPU.md) and
  [docs/MUSE_GLIMMER_GPU.md](MUSE_GLIMMER_GPU.md)); GPU/hybrid execution for the other
  dedicated backends, MTP/NextN/DSpark drafting (including the validated GLM-5.3-Flash block
  45), paged KV, snapshots, int8 KV, partial per-layer
  offload for the non-prefix backends and video are deferred and rejected at load
  (`mimo2` and `muse-glimmer` are GGUF-only; MiniMax-M3 rejects contexts above 32768 tokens
  per slot).
- **Continuous batching caveats:** full-GPU slots batch decode steps of up to 8 active slots into one
  multi-row step when `--max-concurrency > 1` and the shared KV pool fits device buffer limits
  (`pool_bytes ≤ min(max_buffer_size, max_storage_buffer_binding_size)`, `kv_words × slots ≤ u32::MAX`);
  extra active slots beyond 8 run in additional batches. CPU and hybrid (`--gpu-layers N|auto`) slots,
  `--max-concurrency 1`, and oversized full-GPU pools silently use the legacy unbatched per-slot paths.
  Prompt prefill, speculative `verify_tokens` and non-decode operations are not coalesced across slots
  (they serialize through the one wgpu queue); constrained requests decode normally through the
  coordinator. The planner estimate does not include the shared multi-row activation arena and logits
  staging buffers (a few MiB extra scratch, growing with context). Slots still have no cross-slot
  prompt-cache prefix sharing or admission preemption; paged KV is available separately via
  `--kv-page-dir` (see below), and while paging is enabled the MD/coordinator is disabled so slots
  run independent solo paged steps. Prompt/prefix persistence is per-slot snapshot files as
  described next.
- **Prompt cache persistence is per-slot snapshot files, not a shared disk KV tier:** each slot
  automatically hands its token prefix + KV rows to the engine-owned background `loki-autosave`
  worker after every completed generation when `--prompt-cache-dir` is set (and `prompt_cache` is
  enabled); files are eventually consistent: use `Engine::flush_persistence()` or drop the engine
  to guarantee every queued snapshot is on disk; `/slots` `is_processing` stays true while a slot
  is draining for its snapshot, and manual `POST /slots/{id}?action=save|restore` uses
  `--slot-save-path`. Snapshots restore only into the same backend family (CPU, full GPU or
  hybrid), KV type and CPU/GPU layer split; CPU↔GPU/hybrid conversions and different hybrid layer
  counts are rejected even for f16 because the header records the backend/layout and int8 scale
  semantics are backend-specific. There is still no cross-slot sharing or prefix deduplication, no
  host-memory KV images, no eviction policy beyond overwriting a slot, no compression of snapshot
  files, and no resumable/partial snapshot loading (the whole file is validated and read before a
  restore). Corrupt/mismatched auto-persist files are logged and ignored at startup; manual
  restore validation errors leave the slot and any pending autosave untouched (the file is
  validated before reserving the slot), while a failure after backend restore has begun (for
  example a paged container write failure) invalidates the backend slot, resets the runner
  position and clears that slot's cached tokens/persisted tracking so the next request
  full-prefills (the slot remains usable). `POST /v1/cache/clear` serializes with request
  admission, enters a clearing epoch and increments a monotonic clear generation (completions
  during clearing skip old-epoch autosave jobs), cancels queued autosaves, waits until queued/active
  jobs and request-thread synchronous fallback writes are empty, then removes in-memory caches and
  the current model's auto-persist files; the final wipe and epoch end are atomic under the pool
  lock (manual snapshot files under `--slot-save-path` are untouched); it runs on `spawn_blocking`.
  `erase` cancels a queued autosave
  or waits for an in-flight one, resets the slot and removes that slot's auto-persist file.
  Saving an empty slot is rejected (`409 slot_cache_empty`), and a request-owned slot returns
  `409 slot_busy`; a slot draining for background autosave is not immediately `409`: `save_slot_to`
  waits for the queued/in-flight autosave to finish (preserving completed-request persistence) and
  captures the latest completed state, while a validated `restore_slot_from` supersedes a queued
  autosave (or waits for an in-flight one), removes the stale auto-persist file so a restart cannot
  resurrect pre-restore cache, and marks the on-disk state known-empty/unknown (the next completion
  writes a fresh snapshot); a non-invalidating backend restore failure leaves slot state unchanged
  and requeues a canceled queued autosave only if no clear claimed a new epoch since reservation.
  Because the worker releases the slot to the shared free
  list and wakes all waiters, a woken manual operation can still return `409 slot_busy` if another
  request or waiter claims the slot first. With full-GPU multi-slot batching, each snapshot
  reads/writes only that slot's slice of the shared KV pool. Auto-persist snapshot work runs on the
  single background worker without holding the slot pool mutex; the request thread only enqueues
  the job, so a very large cached prefix no longer adds readback/checksum/fsync/rename latency to
  the request that produced it.
  A slot stays draining until its snapshot finishes, so bursts of changed requests can queue
  behind the single worker (queue bounded by the slot count), and **with `max_slots=1` the next
  sequential request waits for the draining slot to be snapshotted** before it can run (the
  request-path latency win therefore applies to multi-slot/idle-slot workloads, not single-slot
  back-to-back sequences; see the benchmark notes). Worker write failures/panics (including a
  panic holding the slot runner lock, whose poisoned mutex is recovered) are warned and retried
  on the next completion; a worker exit guard recovers reserved slots, marks the worker exited
  (recording the warning under the pool mutex), and `notify_all`s parked flush/save/acquire/clear
  waiters even while the thread unwinds, and liveness checks consult both
  `JoinHandle::is_finished()` and that flag. Dead-worker recovery runs under the pool mutex even
  when free slots exist, `flush_persistence()` returns `Err` if the worker died, completion falls
  back to synchronous persistence if the worker is unavailable (clear waits for such in-flight
  synchronous writes so they cannot resurrect auto files), and engine drop checks the join result,
  warns on worker panic, and synchronously flushes still-reserved snapshots with per-slot
  `catch_unwind` panic guards (normal shutdown waits for the worker to drain; there is no
  forced-kill timeout if the backend blocks).
- **MoE GPU execution (Phase 1 + Phase 2A raw experts) caveats:** `qwen3moe`/`mixtral` run on the
  GPU with a host-authoritative LRU expert cache (`--moe-expert-cache-mib`, default remaining VRAM
  budget after dense/attention/router weights, KV and scratch at 10% headroom; `0` disables GPU MoE
  so Auto falls back to CPU while explicit GPU errors). Each MoE layer copies `n_expert` router
  logits back to the host (blocking map/poll sync) and dispatches expert groups in waves capped by
  both pool slots and the uniform-buffer binding limit; expect host-routing sync/upload costs on
  large 35B-A3B-class models (see `docs/MOE_GPU.md`). With `--moe-expert-format auto` (default),
  gate/up `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q4_0`/`Q5_0`/low-bit `Q2_K`/`Q3_K`/`MXFP4`/`IQ2_XXS`/
  `IQ2_XS`/`IQ2_S`/`IQ4_XS`/`IQ1_S`/`IQ1_M`/batch-2 `Q4_1`/`Q5_1`/`Q8_1`/`Q8_K`/`Q2_0`/`Q1_0`/
  `IQ4_NL`/`IQ3_XXS`/`IQ3_S` sharing one type plus any supported raw down
  type (e.g. Q4_K_M: `Q4_K` gate/up + `Q6_K` down) are copied verbatim from the GGUF mmap into
  row-padded raw pool slots and decoded by `moe_raw_*` WGSL kernels (mixed Q4_K/Q6_K fixture slot
  128000 B vs 393216 B packed f16 at e=256; at multi-block e=512/ffe=768 it is 765952 B vs
  2359296 B, 3.08x smaller); unsupported/misaligned/mixed-layout experts fall back to packed
  `f16`/`f32`/`q8_0` (`--gpu-weights`), explicit `--moe-expert-format raw` errors clearly, and
  `f16`/`f32`/`q8_0` force packed Phase-1 storage. Shared-expert tensors are rejected, MoE +
  `--kv-page-dir` is rejected in Phase 1/2A, and MD/continuous batching is disabled for MoE
  (multi-slot runs legacy per-slot runners sharing the expert cache mutex; KV snapshots and prompt
  caches still work). Expert cache stats appear on `/props`
  `moe_cache` for GPU MoE engines (including `poisoned` after a pack/copy failure, plus `storage`,
  `expert_format`, `gate_type`, `down_type`, `slot_bytes`, `pinned_layers`, `pinned_slots`), and
  `/props.moe_perf` includes always-on `preload_ns`/`preload_slots`/`preload_bytes` for the
  eager Phase 2C-1 preload (0 when no partial preload ran). Raw misses copy GGML blocks from
  the GGUF mmap into row-padded slots while packed misses repack into exact sharded pool buffers
  (`total_bytes <= budget`). Raw mode covers all 28 types listed above (the binding-6 table holds
  8,480 u32 words = 33,920 B of IQ2/IQ1/IQ3 grids/signs; batch-3 adds no table entries); remaining
  GGML types are the legacy repacked SIMD-layout variants (`Q4_0_4_4`/`Q4_0_4_8`/`Q4_0_8_8`,
  `IQ4_NL_4_4`/`IQ4_NL_4_8`/`IQ4_NL_8_8`) and non-quant float/int types, which fall back to packed in `auto` and error in explicit `raw`. Note: engine unit tests share
  one wgpu test device to avoid a Windows/Vulkan per-process device-creation limit; production still
  creates one device per engine (serialized by an initialization lock), covered by the serve tests
  and a fresh-device lifecycle smoke test (see `docs/MOE_GPU.md`). Phase 2B-1 adds a mapped upload
  ring (`min(pool slots,8)` mapped buffers; copy-only submissions queued before each wave's compute
  encoder and tracked by copy `SubmissionIndex`; waves with more misses than ring slots or
  `LOKI_MOE_UPLOAD_RING=0` use the `pack_scratch`+`write_buffer` fallback counted in
  `upload_ring_fallbacks`; `upload_ring_slots`/`upload_ring_bytes` appear in cache stats as the
  actually allocated ring (`0` when disabled/failed), while the plan/labels carry the separately
  budgeted reserve for the pool-only `--moe-expert-cache-mib`), 8-row raw
  kernel dispatch, and `moe_perf` stats (`upload_submits`, thresholded `upload_ring_stalls`,
  `upload_ring_inflight_reuses`, `upload_ring_stall_ns`); synthetic bench results are labeled
  synthetic and no real MoE throughput is claimed. Phase 2B-2 adds a layer-aligned complete-cache
  plan (dedicated slot == key, no eviction) and a device-routed resident fast path (`--moe-fast-path
  auto|off`, default auto): `moe_route.wgsl` writes a 4-section route buffer; `gate_up_dev`/`down_dev`
  kernels address experts in the read-only pool directly for all 28 raw types (Q4_K/Q5_K/Q6_K/
  Q8_0/Q4_0/Q5_0, low-bit Q2_K/Q3_K/MXFP4/IQ2_XXS/IQ2_XS/IQ2_S/IQ4_XS/IQ1_S/IQ1_M, batch-2 Q4_1/
  Q5_1/Q8_1/Q8_K/Q2_0/Q1_0/IQ4_NL/IQ3_XXS/IQ3_S, batch-3 TQ1_0/TQ2_0/NVFP4/PTQ1_0) and
  packed f16/f32/q8_0; solo decode and chunked prefill/verify encode all layers + route + experts +
  combine in one encoder/submit when complete (hybrid suffix solo included), with
  `fast_layers`/`fast_calls`/`fast_submits` counters and fast routed-pair hits folded into
  `moe_cache.hits`; `/props` echoes `moe_fast_path`. Batch-3 WGSL uses low-risk optimizations only
  (16-entry `var<private>` `KVALUES_FP4` lookup, TQ1_0 tail `p_lo`/`p_hi` hoist + `select`, PTQ1_0
  tail constant-select pow3 chain), re-verified bit-exact; decode stays correctness-first
  per-element f32 and batch-3 kernel throughput is unmeasured (no perf claim). A dedicated
  full-scale (`expert_value_scale = 1.0`) solo parity check covers TQ1_0/TQ2_0/NVFP4/PTQ1_0
  (prefill 0.00343-0.00389 / decode max 0.00494-0.00570, argmax 7/7). Phase 2C-1 adds the layer-pinned partial fast
  path (`docs/MOE_PHASE2C_DESIGN.md`): partial plans with `P >= 1` whole layers + `D >= 1` dynamic
  slots (and complete keyspaces that fail layer alignment but can hold whole layers, e.g. 17
  aligned shards > `MAX_MOE_SHARDS=16`) pin a deterministic prefix eagerly preloaded into static
  blocks (`moe_cache.pinned_layers`/`pinned_slots`), run it device-routed in solo/batch mixed calls
  (`fast_calls/fast_layers/fast_submits` with `fast_layers == P*fast_calls`, and
  `moe_perf.preload_ns`/`preload_slots`/`preload_bytes` for the one-time startup preload), and keep
  `P..L` layers host-routed with `legacy_wave_cap()` capped to `D` (D=1 stress safe); static slots
  are never free-list/LRU/eviction targets; pinning can change `shards`/`shard_slots`/`shard_bytes`
  while `total_bytes`/upload ring stay fixed; `--moe-fast-path off` disables pinning/preload and
  stays bit-identical equal-split. Partial caches without room for one whole layer + one dynamic
  slot, `cap_per_shard < E` fallbacks, unsupported top-k/experts, or poisoned states fall back/fail
  closed to the bit-identical legacy path. GPU `exp`/sum order differs from host routing so fast/mixed vs legacy logits are not
  bit-exact (complete worst 4.334e-4 across all 58 storage cases x f16/int8 KV; partial mixed tests
  use 2e-3 synthetic tolerance + greedy argmax equality, measured solo partial diffs
  2.4e-7..1.2e-5; fast-vs-fast and multishard vs single-shard partial are bit-exact); host-router
  readback still dominates legacy partial-cache runs. Phase 2C-2 Scope A legacy host-routed
  multi-row batch kernels are implemented (`ROW_TILE = 4`; packed + all 28 raw `gate_up_rows`/
  `down_rows`; per-pair bit-exact on the tested RTX 4080 Vulkan adapter, rows-on/rows-off tests
  are the per-platform oracle and other WGSL backends/drivers may differ by a few ULP;
  `batch_pair_groups`/`batch_pairs`/`batch_weight_passes` in `/props.moe_perf` and bench
  JSON/label as per-run medians with min/max range fields, `"phase": "2C-2"`; synthetic
  weight-pass reduction ~2.9-3.0x on legacy-batch layers, no consistent synthetic end-to-end wall
  gain). Remaining raw GGML types are only legacy repacked layout variants
  (Q4_0_4_4/4_8/8_8, IQ4_NL_4_4/4_8/8_8) and non-quant float/int; 28 raw types are implemented.
  Deferred: 2C-2b fast-path grouping, 2C-3 MoE MD batching, LFU/prefetch/disk tier, and
  real-arch adapters (shared experts, sigmoid/group routing, MLA, dense lead layers, per-layer
  expert widths). CPU MoE grouped/batched prefill+verify, hybrid-prefix batching
  and fused decode are implemented (`docs/MOE_CPU.md`, merged `b8ab804`/`9bc5e3f`); only the
  AVX2-fused gate+up kernel, multi-token quant row-reuse, and real-model benchmarks remain deferred.
- **Paged KV cache caveats:** `--kv-page-dir` (with optional `--kv-pool-mib`/`--kv-page-kib`)
  requires the GPU backend; CPU KV paging is not implemented, `--gpu-layers 0` with paging errors,
  and `--device auto` errors instead of falling back to CPU when GPU init fails. Paged mode skips
  the non-paged logical KV buffer limits (32-bit words / 64 GiB / `max_buffer_size`) because that
  buffer is never allocated; pool/page-table/staging/readback buffers are validated instead.
  Auxiliary GPU buffers derive from a 1 MiB budget per class capped at 16 slots (64 KiB pages:
  16 staging + 16 readback = 2 MiB; 16 MiB pages: 1 + 1 = 32 MiB instead of 512 MiB). Continuous-
  batching / MD coordination is disabled while paging is enabled (concurrent slots serialize paged
  steps on the page-manager mutex; non-paged MD stays unchanged). `--gpu-layers auto` with paging
  is rejected with a clear error (the planner sizes logical full-capacity KV and hybrid would
  allocate full-capacity CPU prefix KV); use `--gpu-layers all` with `--kv-pool-mib` or an
  explicit fixed layer count for hybrid suffix paging. Streaming is per whole layer-pages, not tiled
  sub-page attention: when active layer pages exceed the pool, every token may load and write back
  pages per layer (see the honest streamed ms/token and byte numbers above). Uploads/downloads are
  host-mediated and synchronous within a step (staging ring waits + mapped readback with an RAII
  unmap guard). The disk container engine is selected by `LOKI_KV_PAGE_IO=auto` (default): 4 KiB
  pages use the single-block `IoLink` worker pipeline (restoring 4 KiB read/write throughput) and
  16/64 KiB pages use multi-block `OverlappedFile` (one `K`-block request per page, all pages of a
  batch submitted together, up to 512 blocks = 2 MiB in flight; exact-page manager buffers moved
  through the batch with missing/wrong-size completions replaced and scratch repaired/cleared on
  error; native Windows IOCP with synchronous `AlignedFile` fallback). `iolink`, `iocp`/`overlapped`
  and `sync`/`sync_fallback` force the engine (invalid values fail container creation), and
  `/props` `kv_paging.io_engine` reports `iolink`, `iocp`, or `sync-multiblock`. Gen5 `C:`
  `paged_io_bench` Auto results: 4 KiB read/write 957/1,136 MiB/s (restored vs 523/178 for
  multi-block-only), 16 KiB read 943 -> 2,042 MiB/s (2.2x) but 16 KiB write 1,236 -> 819 MiB/s
  (1.5x regression; force `iolink` for write-heavy 16 KiB), 64 KiB read 1,050 -> 5,624 MiB/s
  (5.4x) and write 1,356 -> 3,446 MiB/s (2.5x). Live Qwen2.5-0.5B RTX 4080 streamed 64-token
  bench (`--kv-pool-mib 1`) median 93.9 -> 119.8 tok/s (10.65 -> 8.35 ms/token) with
  byte-identical output across baseline/non-paged/resident/streamed/16 KiB/4 KiB/4 KiB
  streamed/`sync_fallback`/`iolink`; `/props` observed `io_engine` `iolink` (4 KiB Auto), `iocp`
  (64 KiB Auto) and `sync-multiblock` (`sync_fallback`). There is still no GPU-initiated NVMe path
  or background prefetch thread overlapping disk I/O with compute in this path. Forward/
  prefill/verify hold the paged lock across a full step; snapshot/restore release it per layer, and
  `/props`/`Engine::kv_paging_stats()` return cached non-blocking stats. Container files are
  per-process residency scratch under `--kv-page-dir` (removed on create failure/drop unless
  `LOKI_KEEP_KV_PAGES=1`; the `.meta` header is diagnostic only) and are preallocated for the full
  logical KV (`logical_pages * page_bytes`, independent of `--kv-pool-mib`), so `--kv-page-dir`
  needs that much free disk space (paging bounds GPU residency, not disk scratch; create errors
  report required bytes/GiB, path and a free-space hint). Restart persistence uses
  prompt-cache/slot snapshots, which restore into fresh pages. Fresh never-written pages skip disk
  I/O but are not zeroed (pool slots may hold stale bytes; every read position is written by the KV
  store first); clean evictions preserve `disk_valid`, and only completed dirty write-backs set it.
  Restore validation errors leave the slot untouched; a mid-restore write failure invalidates the
  slot and clears runner position/cached tokens (next request full-prefills; slot remains usable).
  Stats are exposed on `/props` `kv_paging` (not `/metrics`) with `poisoned`/`last_error`; GPU
  upload/table failures or panics through the paged lock poison the manager for the process
  lifetime. The planner/pool checks require the pool to hold at least `pages_per_layer`; a pool
  smaller than the requested MiB can result after floor-dividing by page bytes. With very small
  pages (e.g. `--kv-page-kib 4`) the all-hit fast path avoids directory scans but still touches
  every active page in LRU order per layer per step, so very long contexts can pay host-side LRU
  touch overhead (ctx 512 bench showed no regression: 4 KiB 231.6 vs 64 KiB 233.9 tok/s). See
  [docs/PAGED_KV.md](PAGED_KV.md).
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
- **Partial offload, Q8_0, INT8 KV, auto planning and prefill batching have caveats:** `--gpu-layers
  N` runs the last N layers + head on the GPU (f16/f32/q8_0 weights in VRAM, packed f16 or int8 KV
  per slot) and earlier layers on the CPU (mmap weights, KV in the same format; the hybrid CPU
  runner allocates KV only for its prefix layers). Batched prefill (32-token chunks) covers full-GPU (dense and
  MoE), full-CPU and the CPU prefix of hybrid runners, including MoE CPU prefill/verify/hybrid-prefix
  (grouped-token experts, bit-exact with the per-token oracle; `docs/MOE_CPU.md`); the hybrid GPU
  suffix remains token-by-token.
  CPU batching amortizes dequantization but uses scalar `dequantize_row` per weight row (a few MB
  extra scratch per dense slot, plus f32 attention KV gather buffers). CPU decode uses a dedicated
  low-latency pool (one thread per physical core, at least 12 and at most 16 (fewer if there are fewer logical CPUs);
  override with `LOKI_THREADS`,
  no `--threads` CLI flag). Its workers spin briefly between jobs and park on a 5 ms timer when idle,
  and Rayon remains the pool for batched prefill (`RAYON_NUM_THREADS`). Attention dot/softmax loops
  are scalar (f16→f32 conversion is F16C-accelerated where available). Q8_0 GPU upload requires
  every uploaded matrix width to be a multiple of 32 (all
  three test models satisfy this; otherwise loading fails with a clear error suggesting f16/f32), is
  quantized on the CPU in parallel at load time (Qwen2.5-0.5B ~3.1 s vs ~8.8 s serial), and can shift
  greedy tokens on close logit ties (observed once on Qwen3-0.6B). There is no pinned host cache or
  expert disk tier.
- **Quantization encode + decode + `loki quantize` are complete for all live GGML types:**
  `quant.rs` dequantizes every live type (the legacy repacked ids `Q4_0_4_4/4_8/8_8` and
  `IQ4_NL_4_4/4_8/8_8` are rejected as removed from current GGML), `quant_convert.rs::encode_f32`
  encodes every live type into structurally valid blocks, and `loki quantize` rewrites a GGUF into
  one target type or a mixed Loki heuristic recipe (`q4_k_m`/`q4_k_s`/`q5_k_m`/`q5_k_s`/`q3_k_m`/
  `q3_k_s`; metadata preserved, 1-D tensors and already-target tensors copied unchanged,
  row-parallel re-encode). A 2-D+ matrix incompatible with its selected type is kept and reported,
  or encoded with `--fallback <live-type>` when that type fits (even under strict library mode);
  otherwise strict mode errors. Caveats: the recipes are Loki heuristics (base K-quant everywhere;
  `_m` promotes `output.weight`, `token_embd.weight` and second-half `attn_v`/`ffn_down` layers) —
  not byte-exact llama.cpp recipes; the encoders are simple affine/grid-search
  tooling encoders — valid layouts, not llama.cpp's imatrix-tuned quantizers — so compression
  quality is lower on outlier-heavy blocks; IQ/ternary brute-force encoders are slow on large
  models; `general.file_type`/`general.quantization_version` metadata is copied from the source
  unchanged; output is always GGUF v3. Peak RAM is roughly the output tensor bytes: input is
  mmap'd and the output is streamed to disk, but encoded tensors are held in memory until written;
  tensors whose source rows are misaligned to the source block size fall back to whole-tensor f32
  dequantization + re-encoding, adding a temporary spike of ~4 bytes per value for that tensor.
  Small tensors use a serial encode path with one reused row buffer; larger tensors are
  row-parallelized with Rayon, and `loki quantize` can produce any live target type listed above.
  CPU dot kernels cover every live block-quantized type; only `I64`/`F64` remain scalar.
- **INT8 KV quality/speed caveats:** `--kv-type int8` uses symmetric per-head absmax quantization
  (no outlier-channel handling or residual window), so greedy tokens can drift from f16 on
  near-ties (observed on Qwen3-0.6B, including small CPU-vs-GPU differences from rounding order);
  outputs stayed coherent with no NaN/garbage. On GPU it is slightly slower than f16 (~5–9% decode,
  ~29% longer-prompt prefill) — its win is ~47% smaller KV and fitting more context/layers/slots.
  GPU int8 requires `key_length % 4 == 0 && value_length % 4 == 0` (f16 requires even dims); other
  dims fail on `--device gpu` with a clear error (CPU int8 works for any dims; `--device auto` falls
  back to CPU on GPU init failure). `--gpu-layers auto` is only as good as its explicit budget:
  wgpu exposes no VRAM size, the default `--vram-budget-mib` is 12288 MiB, and the estimate adds
  10% headroom with 256-byte per-buffer alignment, so choose a budget below usable VRAM on your
  card; `--device gpu` with a plan of 0 layers is an error, `--device auto` runs CPU. For MoE plans
  the planner validates dense weights/KV/scratch + headroom + expert cache pool + mapped upload
  ring (`min(pool slots, 8)` extra slots) against the same budget and rejects explicit reserves
  larger than the budget or plans with no room for one pool slot plus one ring slot (naming
  `--vram-budget-mib` / `--moe-expert-cache-mib`); budget 0/overflow is
  rejected before CPU/0-layer/disabled-cache early returns, and fixed MoE layer plans propagate
  budget errors even with `--device auto`. `--moe-expert-format auto` sizes the cache with raw GGML
  slot bytes (e.g. Q4_K/Q6_K mixed slot 128000 B vs 393216 B packed f16 at e=ffe=256, ~3.07x smaller
  and fewer bytes uploaded per miss) and falls back to packed `--gpu-weights`; explicit `raw` errors
  on unsupported/misaligned experts, explicit `f16`/`f32`/`q8_0` force packed. Scratch includes
  `VERIFY_MAX` staging/logits and the MoE/batch uniform arena at the supported 4096-byte alignment
  bound (all GPU runners reject `min_uniform_buffer_offset_alignment > 4096` bytes up front in
  `GpuShared::new`).
- No KV quantization beyond f16/int8 (no fp8/fp4/KIVI), LoRA, reranking, audio, embeddings, or
  several models at the same time. Of a video the chat page gives single pictures to the model.
  Image input covers Qwen4, GLM-5.3-Flash, MiniMax-M3.1, MiMo-V2.6, Muse-Glimmer (`--mmproj`/`--image`) and DeepSeek-V4.1 (`--image`,
  OpenAI/Anthropic image content); other models and the llama-compatible completion endpoint
  are text-only.
- **Structured output is a constrained-decoding subset (OpenAI `/v1/chat/completions` only):**
  `response_format` supports `json_object` and the JSON Schema subset listed under Features.
  General context-free grammars/regex, banned scripts/words, `$ref`/`$defs`, `pattern`, `format`,
  `anyOf`/`oneOf`/`allOf`/`not`, numeric/string/array length bounds, sub-schema
  `additionalProperties`, tuple `items`, non-primitive `enum`/`const`, >64 properties per object,
  >32 nesting levels, and escaped/non-UTF-8 extra property keys when `additionalProperties` is true
  are not supported (declared property keys match canonical JSON encoding; `enum`/`const` values
  use compact canonical JSON). Masking rejects standalone structural whitespace tokens, so output
  may contain whitespace only when it is attached to a token that also emits punctuation/content
  (not an indentation guarantee); once the root value completes, generation stops immediately
  without consuming trailing tokens. Allowed-token bitsets are cached per grammar state/first-token
  flag/vocab length (up to 2048 entries; ~19 KB per bitset at vocab 151,936, cleared when full),
  so only cache misses scan the vocabulary. `max_tokens` truncation before completion returns
  partial invalid JSON with `finish_reason: "length"`; constrained requests reject non-empty
  `stop`, `tools`, and `max_tokens: 0`; reasoning parsing is disabled while constrained, and
  thinking-mode templates are forced to emit JSON directly rather than a separate reasoning channel.
  `/v1/completions`, Anthropic `/v1/messages`, and llama.cpp endpoints do not accept these
  constraints.
- **OpenAI logprobs/`logit_bias` scope and semantics:** logprobs are generated-token only (no
  prompt/input logprobs) and use log-softmax of effective logits after logit bias, grammar mask
  and repetition/frequency/presence penalties, before temperature/top-k/top-p/min-p; top lists
  guarantee chosen-token inclusion (replacing the lowest-ranked entry if it ranks below N), sorted
  descending with deterministic token-id tie-breaks. Supported on `/v1/chat/completions`
  (`logprobs: true`, `top_logprobs: 0..=20`) and `/v1/completions` (legacy `logprobs: 0..=20`);
  Anthropic `/v1/messages` and llama.cpp `/completion` have no logprobs (llama.cpp still rejects
  non-zero `logit_bias`). `logit_bias` values are limited to `[-100, 100]`, token ids must be in
  the vocabulary, and `--speculative prompt|auto|draft` has no effect when logprobs are requested or `logit_bias` is
  non-empty. Chat streaming attaches entries to content/reasoning deltas or emits a dedicated
  logprobs-only chunk for swallowed text (e.g. stripped tool markup); with tools, non-stream
  `logprobs.content` still contains entries for all generated tokens even when tool markup is
  removed from `message.content`. `token` strings are lossy UTF-8 decodes of raw token-piece
  `bytes` (partial multi-byte tokens show a replacement character in `token` while `bytes` stays
  exact). Legacy completion `text_offset` uses Unicode scalar (character) offsets into the choice
  text, counting the decoded token text of each entry (including the echoed prompt when
  `echo:true`); stop-string truncation mid-token can make the triggering token entry extend past
  the truncated text. Zero-completion streaming chunks keep `logprobs: null`.
- Models outside
  `llama`/`mistral`/`qwen2`/`qwen3`/`qwen3moe`/`mixtral`/`qwen4exp`/`mimo2`/`glm5-next`/`minimaxm31_sakura`/`deepseek_v41`/`muse-glimmer`
  are rejected with an explicit `UnsupportedArchitecture` error (for example Gemma, DeepSeek
  V2/V3, Mistral 3/5, Flint, Inkling, or other Qwen4/MiMo/GLM/MiniMax/DeepSeek/Muse geometries
  outside the validated layouts).
- **Tool-call parsing covers `<tool_call>` blocks with JSON or tagged arguments, MiniMax XML,
  Muse ATEM and DeepSeek DSML:** markup from Qwen2.5/Qwen3/Qwen4/MiMo/GLM/Hermes-style templates is parsed into OpenAI `tool_calls` /
  Anthropic `tool_use`; `minimaxm31_sakura` dispatches to the MiniMax XML format
  (`]<]minimax[>[<tool_call>` with `<invoke name="...">` / parameter elements; see
  [docs/MINIMAX_M3_CPU.md](MINIMAX_M3_CPU.md)), `deepseek_v41` to DSML blocks, and
  `muse-glimmer` to native ATEM frames (see above; streaming and non-streaming, malformed blocks
  passed through). Bare JSON without tags, Llama-3 `<|python_tag|>` / Mistral `[TOOL_CALLS]`
  native formats, code-fence-wrapped JSON, and grammar/`tool_choice` constraint enforcement are
  not implemented (`tool_choice: "none"` disables parsing; other `tool_choice` values do not
  constrain the model). Streaming holds tool-call payloads until the block/stream ends (text
  around calls streams live; Muse reasoning streams in the reasoning channel immediately) and
  emits each call's arguments in a single delta rather than incremental argument JSON deltas.
  Malformed blocks are returned as text; unclosed blocks/partial tags are emitted at stream end,
  streamed remaining text matches non-stream parsing (interior whitespace preserved, outer
  whitespace trimmed when calls exist), and parser buffers are bounded to 1 MiB per tool block so
  pathological or unbounded markup cannot grow memory without limit.

See [docs/PORTING.md](PORTING.md) for the full list of ported and unported upstream features.

## Testing

```powershell
cargo test --workspace
```

1235 unit tests, integration tests and doctests pass and 2 helpers are ignored (with them: `loki-engine` 771,
`loki-formats` 127, `loki-gguf` 106, `loki-serve` 104, `loki-io` 74 and 2 doctests, `loki-cli` 33,
`loki-tokenizer` 16, `loki-registry` 4). Tests that need a GPU skip without an adapter, and tests
that need a real model skip without its environment variable (for example `LOKI_QWEN4EXP_MODEL`).

The following historical baseline summary records the earlier phase counts (627 at the time) and the AVX-512/SIMD dispatch,
parity, dequant-exactness, masked-tail, and env-override tests (auto vs forced AVX-512
per-type fallback, subprocess `LOKI_SIMD` integration test, all 34 dot kernels on
encoded/edge/zero-scale rows, 5 bit-exact dequant kernels, F16/BF16 special values,
active-backend dequant, AVX-512 f32 row dot/selector, ignored `bench_dot_backends`), the
native I/O layer (9 `loki-io` overlapped unit tests + 16 IOCP/`OverlappedLink`/audit-fix
integration tests, `OverlappedPageFetcher` 4/8/16/64 KiB + later-window-failure +
forced-fallback tests and a 64 KiB GPU pipeline case, 6 `par` affinity/topology tests; see
[docs/NATIVE_IO.md](NATIVE_IO.md)), paged KV container engine tests (13 new `kv_page` tests,
29 `kv_page` tests total: `LOKI_KV_PAGE_IO` parsing including `iolink`/`iocp`/`overlapped`/
`sync_fallback`/invalid values and Auto policy, 4/16/64 KiB multi-block round-trips across all
file engines, 36 KiB/68 KiB non-divisor-K round-trips, exact/oversized buffers, pre-I/O
validation, shared-file disjoint concurrency, cancelled/dropped batches, failed/missing/short
completions restored with valid buffers, `ensure_host_buffers` scratch repair and scratch clear on
container error, truncated-file overlapped read failure, partial-batch `BlockBackend` failure
injection, single and two-dirty-victim partial write-back failure/retry, and `io_engine`
stats/serde; see [docs/PAGED_KV.md](PAGED_KV.md)), 34 background-autosave engine tests (12 initial
+ 12 audit-round tests [mixed-waiter `notify_all` wakeup, restore supersede/removal/restart
non-resurrection, validation-failed restore preservation, clearing-epoch race, concurrent flush
callers, dead-worker recovery with free slots, flush error on worker death, shutdown join-Err
synchronous flush, spawn-failure fallback, snapshot-panic runner-poison recovery, worker
runner-lock independence for other-slot decode; manual-save preservation is an extended initial
test] + 10 follow-up regressions [worker-death exit guard waking parked flush/save/acquire waiters,
multiple reserved-slot recovery, clear with dead-worker active job, clear waiting for synchronous
fallback write, panic-safe clearing-epoch reset, concurrent direct clear serialization, save
wake-race `SlotBusy`, non-invalidating restore-failure requeue, final wipe ending the clearing
epoch atomically before a post-clear completion, restore failure after a concurrent clear not
requeueing the stale old-epoch autosave], plus scheduling/flush waiting,
bounded multi-slot queue, manual save waiting/latest state, restore/erase coordination,
write-failure retry, worker panic/poison recovery, engine-drop flush + restart, 3-slot concurrent
flush + restart, snapshot parity across speculative/logprobs/stop paths, zero-token cancel removal)
plus 2 serve tests for `/v1/cache/clear` admission serialization/409/spawn_blocking and concurrent
`begin_request` non-serialization, and
**12 runnable CPU MoE tests**
(merged from `feat/cpu-moe` `b8ab804` at `9bc5e3f`; plus 1 ignored bench-fixture writer: exact grouped batch
prefill/verify/hybrid-prefix and fused decode vs per-token reference bits across F32/F16/Q8_0/Q4_K,
independent full-forward oracle, tied-output/logit-scale/softcap fixtures, 88 fixture combos, CPU
MoE Engine greedy/cache/snapshot/speculative parity) and **126 new MoE tests (Phase 1 + Phase 2A/2B-1/2B-2 + low-bit + batch-2 + batch-3 raw + batch-3 follow-up)**
(7 `moe` routing semantics/NaN+inf rules/grouping tests; 23 `moe_cache`
slot-layout/exact-shard-distribution/planning/LRU+pinning/randomized-oracle/q8-row-pack/full-slot
pack_expert-F32-Q8_0-Q4_K/Stats-serde + Phase 2A raw layout/row-padding/slot-size/copy/resolve/
storage-stats/malformed-metadata/up-only-K-dims + pool/ring plan + `reserved_bytes` + layer-aligned complete-cache plan/dedicated-slot tests; 10 MoE-aware planner + cache-aware-auto boundary +
scratch-lower-bound (incl. `n_expert_used=0` top-k clamp, raw-format slot-budget/breakdown,
0-GPU-layer raw-plan, and `default_moe_pool_slots` B=0/1/2/15/16 + fixed-plan ring boundary) tests;
54 `gpu_moe`/gpu/audit tests - 45 RTX 4080 GPU tests covering
bit-exact packed cache invariance, 40-token chunked prefill + verify rows 1..=8, hybrid suffix,
forced multi-wave/multi-shard, Q4_K+int8 KV snapshot, `top_k > n_expert`, calibrated quantized
parity, CPU<->GPU parity/tolerance, poison fail-stop, production device smoke, plus Phase 2A raw
multi-block (e=512/ffe=768) and padded-row (e=ffe=96) solo cache invariance + tightened CPU parity
for Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0, the nine low-bit types Q2_K/Q3_K/MXFP4/IQ2_XXS/IQ2_XS/
IQ2_S/IQ4_XS/IQ1_S/IQ1_M, the nine batch-2 types Q4_1/Q5_1/Q8_1/Q8_K/Q2_0/Q1_0/IQ4_NL/
IQ3_XXS/IQ3_S, and the four batch-3 types TQ1_0/TQ2_0/NVFP4/PTQ1_0 plus mixed pairs and odd-block
Q2_0/Q1_0/TQ1_0/TQ2_0/NVFP4/PTQ1_0 fixtures (52 RAW_CASES), raw batch prefill/verify with f16/int8 KV +
CPU verify-row/chunked-prefill parity, raw forced multi-wave/multi-shard all types, raw mixed
hybrid suffix + int8-KV snapshot, raw poison + copy-failure-after-acquire poisoning (hit-only
waves leave the hook armed), Q6_K negative-scale multi-block, handcrafted edge-block
kernel-vs-`quant.rs` parity (per layer/expert/tensor block phase, all 52 cases; measured
prefill <=0.0037, decode max <=0.0066 including extended MXFP4 E8M0/nibble edges, negative-scale
batch-2/batch-3 blocks and IQ3 end-of-table probes; bounds 8e-3/1.5e-2; argmax 7/7), CPU-only low-bit + batch-2 + batch-3 tests (exhaustive
`RawQuantType::ALL` 28 variants/name/GGML mapping, handcrafted `quant.rs` dequant
finiteness/edges + exact batch-2/batch-3 edge values, nonzero sparse NVFP4 0x38 and mixed
[0x80,0x81,0x7F,0xFF] edge phases with independent E4M3 anchors, TQ1_0/TQ2_0/PTQ1_0 base-3
packing identity + hard-coded trit anchors, batch-3 shader wiring/constants, IQ table layout/WGSL-constant match for 11
regions / 8,480 words = 33,920 B incl. IQ3XXS_OFF/IQ3S_OFF unchanged by batch-3, fast IQ fixture zero/extreme scale
nibbles incl. IQ3), a batch-3 follow-up full-scale (`expert_value_scale = 1.0`) RTX solo parity
test (fixed tokens; TQ1_0/TQ2_0/NVFP4/PTQ1_0 prefill 0.00343-0.00389 / decode max
0.00494-0.00570, argmax 7/7; avoids the full-scale default-token PTQ1_0 near-tie outlier ~0.155),
re-verified low-risk WGSL LUT/tail optimizations, multi-slot
interleaved raw decode + sibling poison, finite-checked `max_abs_diff`/logit assertions, plus 6 CPU helper tests (wave-cap formula, packed/raw
param layouts + Stats serde, override-guard panic safety, >4096 alignment bound)); Phase 2B-1 adds
18 tests: 9 RTX 4080 GPU upload-ring tests inside the `gpu_moe`/audit group (lifecycle/copy, multi-miss
wrap/fallback parity, mixed ring+fallback waves in one forward, post-acquire/mid-wave
staging/post-copy-submit error poisoning incl. in-flight count and multi-wave error `ffn_submits`,
panic mutex recovery/unmap, concurrent runners vs serial, packed parity, atomic-disable override
path, profile off/on), 2 planner fixed-plan/default-slot boundary tests, plus 7 additional tests
(2 `moe_perf` counters/serde/profile-env incl. `upload_submits`/inflight/stall-ns, 2 `synth_moe`
v2-fingerprint/preset-size/loadable-fixture smoke, 3 `moe_upload` pure depth/env/`validate_ring_args`/
stall-threshold tests); Phase 2B-2 adds 18 tests: 13 fast-path tests inside the
`gpu_moe`/audit group (12 RTX 4080 GPU: route kernel vs host semantics, route
boundaries/max-geometry/stress, solo fast vs legacy + counters, all 58 storage cases (28 raw
incl. low-bit + batch-2 + batch-3, 4 batch-3 multi-block solo fixtures, 10 odd-block fixtures, 13 mixed, 3 packed) x f16/int8 KV with exact per-chunk prefill/decode
counters, multi-block raw mixed, chunked prefill+verify rows with exact per-prefix/verify counter
deltas, hybrid suffix + concurrent 2-slot runners, fast-vs-fast bit-exact across shard layouts,
poison fail-stop at entry, ineligible partial cache (P=0) stays legacy, ready gate/legacy->fast transition/rewind,
full-GPU forward_from_hidden fast+poison; plus 1 CPU `moe_fast_dims_ok` predicate test) + 2
`moe_cache` layer-aligned tests + 1 `MoeFastPath` lowercase serde/parse test; plus 1 GPU engine
integration test (Auto vs Off/default planner/fast counters, extended with Auto prompt-cache
repeat, snapshot save/erase/restore, and speculative prompt-lookup verify) and 1 CLI
`--moe-fast-path` parse/help test; the fast tests assert measured tolerance (worst 4.334e-4 across
all 58 storage cases; bounds: all-families sweep 2e-3, solo fast-vs-legacy 2e-2 [measured ~3.6e-7],
batch/verify/hybrid/multiblock raw 1e-4) and bit-exact fast-vs-fast; the low-bit + batch-2 + batch-3 work
adds 1 GPU hybrid/snapshot/poison test (`moe_gpu_fast_lowbit_hybrid_snapshot_and_poison`), 1
batch-3 follow-up full-scale RTX solo parity test (`moe_gpu_raw_batch3_full_scale_solo_parity`), and 6
low-bit + 2 batch-2 + 3 batch-3 CPU-only tests, extends RAW_CASES to 52 (odd-block Q2_0/Q1_0 padded-row fixtures, negative-scale handcrafted blocks, IQ3 end-of-table probes, TQ1_0/TQ2_0/NVFP4/PTQ1_0 edges) and the fast sweep to 58 storage cases,
and leaves all 45 GPU tests skipping
cleanly with messages under `LOKI_GPU_ADAPTER=__no_such_adapter__` (82 skip lines at batch-2/3, 83 with the batch-3 follow-up full-scale test;
91 after Phase 2C-1's 8 new GPU tests); **Phase 2C-1 adds 16 tests** (8 CPU-only `moe_cache` partial
plan/property/complete-unaligned/edge + pinned-cache LRU oracle/preload/wave-cap/slot-not-key
mapping/stats-serde tests; 7 RTX GPU `tests_pinned` solo packed+raw Q4_K/Q6_K+Q8_0+low-bit
IQ2_S/Q6_K, chunked prefill+verify rows with f16/int8 KV and strict D=1 wave-cap deltas, hybrid
suffix + forced multi-shard vs single-shard bit-exact same-P/D, poison+int8 snapshot+concurrent
two-slot vs single reference + Off same-budget checks, forced cap=10 slot!=key execution, eager
preload failure naming layer/expert, and mid-call legacy-suffix failure/poison preserving pinned
blocks; 1 RTX engine 3-layer 1-MiB fixture `P=2,D=5` Auto vs Off tokens/stats/preload stats/
prompt-cache/snapshot test) plus planner partial fast-params bound and serve `/props`
pinned-fields/preload-stats assertions inside existing tests; 11 engine MoE
tests - 7
GPU-gated integration tests (multi-slot, cache-aware Auto plans, Auto raw vs explicit packed
labels/stats/hybrid, hybrid engine cache/snapshot/speculative, poisoned stats/JSON, fast path
Auto vs Off, partial pinned Auto vs Off/default planner) plus 4 CPU error-path tests (paging/zero/shared-expert/budget, early budget 0/overflow,
Auto+Fixed(1) budget errors, explicit raw rejection on F32 experts); 3 CLI parse tests
(`--moe-expert-cache-mib` with help-text pool-only/ring assertions, `--moe-expert-format`,
`--moe-fast-path`); 2 serve `/props` tests (presence/absence + storage fields, raw-engine
storage fields, `moe_fast_path` echo)), including 13 audit-fix regression tests:
grammar oversized property/required names and enum/const limits with incremental key-trie masks;
serve rejection of 100 KB property-name schemas, Unicode-scalar `text_offset` for non-ASCII and
streaming (including split UTF-8), canonical/no-leading-zero `logit_bias` keys; engine duplicate
`logit_bias` rejection, panic-safe slot-operation guard release, autosave skip/reconcile/dirty
rewrite tracking, `SlotSnapshotInfo.payload_bytes` token-table+KV consistency, unrolled FNV-1a
vectors, streamed snapshot parts vs. reference encoding plus repeated atomic overwrite, concurrent
snapshot writers/readers integrity, multi-slot uniform-alignment fallback check, `PageTransform`
dispatch-group limit rejection, and the prefetch-scope consumer-panic deadlock regression; 20
paged-KV tests (11 `kv_page` CPU layout/container/manager/fault tests, 1 `gpu_paged` parameter-size
test, 5 paged GPU bit-exact parity tests run on the RTX 4080 and skipped cleanly when no adapter
exists, 2 engine paging validation tests, 1 CLI paging flag test); and 13 paged-KV audit-hardening
tests (4 new `kv_page` tests: table/partial-upload poisoning, mid-restore write-failure
invalidation, container create cleanup, 250-step randomized reference parity with free-slot/
resident-prefix/LRU/content checks; 2 `gpu_paged` planning tests: pool floor/clamp/limits and
16 MiB aux budget; 5 new GPU tests: logical-limit helper gating, 16 MiB `PagedKv::new` budget,
partial-tail/asymmetric-dim snapshot parity, restore write-failure runner reset, poison +
non-blocking cached stats + Drop cleanup; 2 engine follow-up tests: `--gpu-layers auto` rejection
with paging + fixed-N acceptance and container required-size/create-failure cleanup; 1 engine
end-to-end paged restore-failure test; 1 serve `/props` `kv_paging` presence/absence test); and
6 coordinator tests for
multi-slot batched decode (solo fast path, batching/convergence from an in-flight solo peer, late
arrival, panic/error recovery, >8-slot capping) and 25 GPU page-cache tests: 12
`gpu_lru` tests (single-workgroup WGSL LRU vs. the O(1) `CpuLruRef` oracle on handcrafted cases,
capacities 1–64 randomized, 10k-key stress runs at capacities 256/512/1024, capacity 4096,
`u32::MAX` keys, zero/prefix counts, replay and device-written inputs, `view()` read-only checks,
invalid-input rejection, plus 3 CPU-only reference tests) and 13 `page_cache` tests (staging-ring
wrap/`SubmissionIndex` waits, 4 KiB page pool upload/download at 256 B/4 KiB/64 KiB, batch uploads
larger than ring depth, `PageTransform` vs. CPU reference, serial/overlapped/prefetch pipelines
across five configs, fetch-error propagation and recovery, config validation, and 4 `loki-io`
block-file fetcher tests: direct `BlockFileFetcher` reads for 4 KiB/8 KiB/16 KiB pages,
`BlockWaveFetcher` `IoLink`/`IoBatch` windows in scrambled key order plus reset/plan errors, config
validation, and real containers feeding the GPU pipeline in every mode with out-of-range error
propagation — the 3 file-only fetcher tests run without a GPU, the 17 GPU tests skip cleanly when
no adapter exists); on top of 10 logprobs/logit_bias tests: sampler
log-softmax/top-N values/masks/ties/chosen
inclusion, bias+penalty effective logprobs, and logit-bias validation; engine bias-before-JSON-mask
ordering and end-to-end logprob capture/stream events/serde defaults; serve logit_bias
parsing/validation plus chat/completions response and streaming chunk shapes; and the 10
slot-cache tests from the previous merge: snapshot header/checksum/truncation/oversized validation,
KV-cache f16+int8 snapshot round-trip/exact scale bits, synthetic engine save/restore/erase/busy/
auto-persist/int8/corrupt-file tests, fingerprint determinism/sensitivity, and filename sanitizer
cases) cover GGUF round-trips/bounds and size-overflow rejection,
dequantizers and encoders for every supported quant type, builder alignment validation, the GGUF
re-quantizer (metadata/tensor preservation, overwrite/same-path protection, row-parallel order,
small/large serial-parallel parity, recipe type promotion, fallback precedence/validation, strict
incompatibility), CLI target/flag/recipe/fallback parsing, AVX-512/AVX2-vs-scalar
dot kernels (all 34 types = 28 block-quant types on encoded random/edge/zero-scale blocks plus 6
element-wise types with masked remainder lengths 1..131; `MXFP4` smallest-scale semantics and
`F16`/`BF16` ±0/subnormal/±inf/NaN parity), bit-exact AVX-512/AVX2 dequantize-row kernels
(1-block and 3-block rows for all five types, active-backend and public wrapper), AVX-512 f32 row
dot and backend selector, auto-vs-forced per-type fallback dispatch, subprocess-isolated
`LOKI_SIMD` env integration test, and batch f32 dots, batched matmul vs per-token parity for several quant types,
the low-latency parallel pool, int8 KV quantization/dequantization bounds and zero/non-finite
safety, CPU int8 attention parity vs f16, KV byte accounting for f16/int8, GPU-layer planner
synthetic budgets/boundaries/format/KV-type effects, BPE/SPM tokenizers (including cached raw
token-byte pieces matching streaming decode and the SentencePiece first-token space prefix),
sampling, thinking parsing, stop-prefix withholding, chat templates, tool-call parsing/SSE
(streaming/non-stream whitespace parity and pathological markup), prompt-cache/prefill helpers,
constrained JSON decoding (incremental parser/validator for JSON-object mode and the schema subset,
UTF-8/escape handling across token splits, unsupported keyword/type errors, duplicate-key/comma
pruning, structural-whitespace masking, synthetic-vocabulary greedy generation and token masks),
logprobs/logit_bias (full-vocab log-softmax/top-N selection with chosen-token inclusion and
deterministic tie ordering, masked `-inf` handling, bias-before-mask ordering,
bias/penalty effective-logit consistency, stream event capture, response/stream chunk shapes and
validation), the multi-slot decode coordinator (solo fast path, batching/convergence from an in-flight
solo peer, late arrival, panic/error recovery, >8-slot capping), and the resumable downloader.

`loki-io`'s 74 unit/integration tests (9 library unit tests: 3 portable + 6
Windows-only; 65 integration tests) and 2 doctests cover: portable unit tests
for shared request validation (range / zero-block / `u32::MAX` transfer-length
on 64-bit / offset overflow), `status_to_backend_result` mapping, and
inline/sorted forced `SyncFallback` semantics; Windows-only unit tests for
64-bit `OVERLAPPED` offset encoding above 4 GiB, the reused-address
cancel-ownership (ABA) filter + id-tagged `unreaped` marker checks, injected
IOCP-factory failure fallback, deterministic partial-poll visibility via the
completion-delay hook, engine-registry pruning/stale-id lookup, and the
slow+fast two-link shared-port scheduler progress test (condvar-synchronized
with early release of held slow completions); 11 aligned-buffer invariants and
allocator/concurrency stress, 9 memory-backend round-trip/concurrency tests, 8
container-file tests including an OS-level check that `FILE_FLAG_NO_BUFFERING`
rejects misaligned buffers/offsets/lengths with error 87, 4 device POD layout
tests, 17 engine tests covering pending transitions, zero/excess counts,
invalid requests, fault injection in first/middle/last waves, multi-link
independence, replay without reallocation, atomic host-level validation errors,
backend panics, drop mid-flight, an orphaned batch, a 4-thread stress test and
an `AlignedFile` replay round-trip, and 16 overlapped/IOCP tests
(create/open/validation, multi-block random round-trips vs `AlignedFile`,
batch sizes up to 256 multi-block requests and `poll`/`wait`, 4-thread stress,
cancel/drop cleanup and dropping the file while a batch is live,
out-of-range/truncated-container EOF errors including `BlockBackend::read_at`
error mapping, portable partial-completion `poll()` visibility and
poll+wait/cancel consistency (branching on `is_native_iocp()`), a 4-thread
mixed wait/poll+cancel/drop stress test, a 4-thread × 12-round × 255-request
concurrent submit+poll stress test, flush after rename/unlink, forced
`OverlappedEngine::SyncFallback`, and `OverlappedLink`
wave semantics/multi-link/failure-halt/drop tests); `examples/bench.rs`,
`examples/iocp_bench.rs` and `examples/paged_io_bench.rs` add the benchmarks.

## License

MIT. See [LICENSE](../LICENSE).
