# GLM-5.3-Flash (`glm5-next`) wgpu GPU / hybrid backend

Status: **wgpu/WGSL GPU and prefix-hybrid execution implemented** in
`crates/loki-engine/src/glm5_next/gpu.rs` with shaders
`crates/loki-engine/src/shaders/glm5_gemv.wgsl` and `glm5_ops.wgsl`. The
existing CPU runner (`--device cpu`, `--gpu-layers 0`,
`crates/loki-engine/src/glm5_next/runner.rs`) is unchanged and remains
bit-compatible; the CPU tail of a prefix-hybrid run reuses the same CPU layer
kernels in `Glm5NextCpuTailRunner`.

This is an explicit **hybrid** runner, not a full-GPU-resident claim: all dense
projections, attention/recurrent/MoE compute and GPU state live on the GPU, the
routed experts are kept in a host-RAM tier and evaluated there by the CPU, the most
used ones in a bounded VRAM cache, and the CPU host orchestrates loading, the compact router-index readback,
sampling and readbacks. Block 45 (MTP) is validated but skipped. MTP drafting,
paged KV, snapshots, int8 KV, speculative decoding on the GPU, packed GPU weight formats,
GPU+disk expert packs and multimodal input remain deferred and are rejected
with clear `UnsupportedFeature` errors. CPU speculative decoding is supported;
the GPU/hybrid runner falls back to standard decode. See [`SPECULATION.md`](SPECULATION.md).

## Coverage (what runs where)

| Stage | GPU | CPU | Notes |
|---|---|---|---|
| Token embedding + 4-stream expansion | Yes | - | raw `token_embd` Q8_0 or F32 `embed_*` kernel; writes all four residual streams |
| Dense projections | Yes | - | raw `Q8_0` / `F32` / `Q3_K` / `Q4_K` / `Q6_K` / `IQ3_XXS` / `IQ4_XS` GEMV kernels: mHC fn, KDA q/k/v/f_a/f_b/g_a/g_b/beta/output, MLA q_a/q_b/kv_a/output, per-head `attn_k_b`/`attn_v_b`, indexer q/k/proj/compressor-gate, shared experts, router logits, dense FFN layers 0–2 and the untied Q6_K output head |
| mHC hyper-connections | Yes | - | unweighted 16,384 RMSNorm, projection, 20-iteration Sinkhorn `hc_plan`, collapse, weighted RMSNorm, 4-stream combine (two reads/writes per block) |
| KDA recurrent layers (34) | Yes | - | q/k/v projections, causal depthwise conv kernel 4 + SiLU, per-head L2 norm + query scale, forget gate `-5*sigmoid((-ssm_a)*(f+dt_bias))`, delta-rule recurrence over `[64,128,128]` state, gated per-head RMSNorm, output projection |
| MLA + DSA indexer layers (11 at 3,7,...,43) | Yes | - | NoPE q-LoRA/kv-LoRA RMS norms, latent cache append, indexer LayerNorm key, compressor tail grouping/compression (every 4th token), indexer scores, **GPU radix top-k group selection + ascending attended-position construction** (no score readback), exact absorption (`q_abs = k_b^T q`), softmax attention over selected latents (dense through 2,048 tokens, sparse top-512 groups + always-selected tail), `v_b` expansion and output projection |
| Dense leading MLP (layers 0–2) | Yes | - | gate/up GEMV, asymmetric clamped SwiGLU (`gate <= L`, `up in [-L,L]`), down GEMV; per-layer `swiglu_clamp_exp` |
| MoE router + shared expert (layers 3–44) | Yes | - | F32 router GEMV, sigmoid + bias top-8 selection with lower-index tie-break and unbiased normalized `x2.5` weights on GPU; shared expert gate/up + clamped SwiGLU (`swiglu_clamp_shexp`) + down on GPU |
| Routed experts (288, top-8, width 2,048) | Yes | host staging | rank-batched raw IQ3_XXS / IQ4_XS / Q3_K / Q4_K / Q6_K / Q8_0 / F32 `experts_gate_up` (fused clamped SwiGLU) + `experts_down` over 8 staged expert slots; weighted combine on GPU |
| Routed expert cache lookup / upload | - | Yes | LRU slot choice, VRAM hit copies, parallel host-RAM LRU / mmap pack into a per-layer staging arena, single upload for an all-miss layer |
| Router index staging | - | Yes | only top-8 expert ids (`8 u32` per MoE layer) are read back to drive staging; weights stay in GPU scratch |
| Host-RAM CPU tail (`--gpu-layers N`, `1 <= N < 45`) | - | Yes | GPU runs embedding + layers `0..N`, returns the 4-stream residual stack; CPU executes layers `N..45` plus output norm/head with the unchanged CPU kernels |
| Sampling / tokenizer / chat / final logits readback | - | Yes | `n_vocab` logits copied back once per final requested token |

There is no silent fallback of a "GPU" op to the CPU: `ModelInfo.glm5_next.gpu`
reports the layout and both operation lists.

## Memory tiering and budget

Reported in `ModelInfo.glm5_next.gpu` (`Glm5NextGpuLayout` in
`glm5_next/config.rs`) and in the backend label
`gpu (glm5-next gpu: <adapter> <api>; 45/45 GPU layers; dense X GiB + aux Y MiB +
expert cache N slots/Z GiB in VRAM, host cache S slots/H GiB, GPU routing)` (or
the corresponding `hybrid (glm5-next ...)` label with `N GPU layers (first) + M
CPU layers`).

| Tier | Contents | Reference checkpoint measurement |
|---|---|---|
| VRAM - dense | All non-routed-expert matrices for the GPU layer prefix (raw GGUF bytes) + embedding + output head for full GPU | **8.82 GiB** (`dense_vram_bytes` ≈ 9.47 GB), plus **15.4 MiB** aux tables |
| VRAM - aux | Norms, mHC base/scale, KDA conv taps / `ssm_a` / `dt_bias` / `ssm_norm`, MLA/ indexer norms and APE, router biases | 15.4 MiB |
| VRAM - state per slot | KDA conv history `3*8192*3` f32 + delta state `64*128*128` f32 per KDA layer (145.56 MiB fixed), plus capacity-sized MLA latent / indexer key / tail state for GPU layers | same formula as `SlotState::byte_size`; ~146.9 MiB at ctx 64, ~332.6 MiB at ctx 8192 |
| VRAM - scratch per slot | activation arena (`stack`, KDA/MLA/indexer buffers, logits) | ≈ 1.6 MiB at the reference geometry |
| VRAM - active experts per slot | rank-8 staging buffer (`top_k * slot_bytes`) | ~83 MiB (uniform slot sized to the largest MoE layer) |
| VRAM - routed-expert cache | sharded LRU of complete gate+up+down expert slots (256 MiB target chunks, exact-size final chunk) | default 12,288 MiB budget → **195 slots / 2.87 GiB** on the RTX 4080; configurable with `--moe-expert-cache-mib` (`0` streams every expert) |
| Host RAM tier | routed experts in checkpoint row layout, evaluated by the CPU (`host_experts.rs`) | default: available RAM minus one sixth of the installed RAM (at least 8 GiB); 6,804 experts / 70.49 GiB on the idle 96 GB machine. `--host-expert-cache-mib`/`--moe-host-cache-mib` override, `0` streams every expert to the GPU |
| Host mmap / NVMe | full routed-expert pool (147.5 GB checkpoint; ~3.6–4 GB touched per token) | OS page cache / Gen5 NVMe streaming on cache misses |
| Uniform arena | dynamic-offset uniform parameters (32 MiB, 256-byte-aligned slots, 2048 dispatch slots per batch) | 32 MiB |

**Budget accounting.** `--vram-budget-mib` (default 12,288 MiB) bounds dense +
aux + uniform arena + readback buffers + `slots x (state + scratch + active
experts + readback)` + the explicit VRAM expert cache. Explicit
`--moe-expert-cache-mib M` (0..131,072 MiB; `0` streams experts with no VRAM
cache) must fit the leftover and hold at least `min(top_k, total_keys)` slots;
the cache allocation is exactly `slots * slot_bytes` capped by the routed key
count. Allocation/validation failures return clean `UnsupportedFeature` /
`Inference` errors naming the breakdown instead of wgpu panics; buffer sizes are
checked against the adapter limits. `--host-expert-cache-mib` (and the
`--moe-host-cache-mib` alias on this architecture, up to 1 TiB) sets the
host-RAM heap budget; explicit positive values smaller than one packed expert
slot, or on a dense-only GPU prefix, are rejected. Slot snapshot save/restore
returns `UnsupportedFeature("glm5-next slot snapshots are not implemented on
the GPU/hybrid backend")` and leaves no file behind.

**Current roofline.** With the RAM tier the experts no longer cross PCIe: about 8.2 GB
of dense weights from VRAM (~11 ms) plus ~3.7 GB of experts from RAM at ~52 GB/s
(~70 ms) bound decode to about 12 tok/s; 4.5–8.3 tok/s are measured. See
[`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md).

**Roofline of the streaming path** (`--host-expert-cache-mib 0`, and every version
before the tier). Per token the GPU reads ~9.5 GB of dense weights from VRAM
(≈13 ms at 700 GB/s theoretical, more with raw-quant decoding/instruction
overhead) plus ~3.6–4 GB of routed-expert weights. The VRAM expert cache holds
only ~1–2% of the 12,096 routed experts at the default budget, so most expert
accesses must come from host RAM / OS page cache / NVMe and cross PCIe. At a
~20 GB/s PCIe transfer ceiling a 3.6 GB/token expert stream alone is ~180 ms
before host packing, synchronous per-layer readbacks and kernel overhead; warm
GPU decode is therefore bandwidth/tier-bound at ~1 tok/s in the release
measurement below, not compute-bound. Raising `--host-expert-cache-mib` (96 GB
host) and/or `--vram-budget-mib` (up to the card's free VRAM) raises the hit
rate; the routed working set (~132 GB of expert tensors) still exceeds 16 GB
VRAM and 96 GB RAM.

## Options and validation

- `--device cpu` or `--gpu-layers 0`: unchanged CPU runner (`cpu (glm5-next)`).
- `--device gpu`: requires the wgpu runner; errors clearly if the `gpu` feature
  is absent or no adapter matches `LOKI_GPU_ADAPTER`.
- `--device auto` (CLI default): tries the GPU/hybrid runner when an adapter is
  available; falls back to the CPU runner only when adapter probing fails or the
  auto planner selects 0 layers (`cpu (glm5-next; auto: GPU unavailable: ...)`).
  The fallback validates the CPU-cloned options and rejects explicit GPU-only
  budget/cache/format/fast-path flags instead of silently ignoring them.
- `--gpu-layers all` (default): all 45 text layers + output head on GPU; else
  `--gpu-layers N` (`1..=45`) runs the **first** N layers on the GPU and the
  CPU tail on layers `N..45`; `--gpu-layers auto` selects the largest prefix
  fitting `--vram-budget-mib` (including the arena, per-slot state/scratch/
  active experts and the minimum top-k expert cache), returning 0/45 only when
  nothing fits (CPU fallback on auto, clear error on explicit GPU). Values above
  45 are rejected.
- `--vram-budget-mib B`, `--moe-expert-cache-mib M` (0..131,072),
  `--host-expert-cache-mib H` / `--moe-host-cache-mib H` (0..1,048,576),
  `--moe-expert-format auto|raw` (packed formats rejected), `--moe-fast-path
  auto|off` (`off` disables the host-cache prefetch worker; staging still stages misses in
  parallel — outputs are identical).
- Deferred on both paths: `--kv-type int8` (runner reports `kv_type = "f32"`),
  paged KV (`--kv-page-dir*`), persistent prompt caches, snapshots,
  MTP block 45 execution, non-default `--gpu-weights`, packed
  expert formats and GPU+disk expert packs. CPU speculative decoding is
  supported; GPU/hybrid accepts speculative options and falls back to standard decode.
  The CPU path keeps rejecting
  all GPU/expert-cache/VRAM options. `loki info`/`tokenize` keep using the CPU
  validation path and clear GPU-only flags, so `loki --vram-budget-mib N info`
  works and reports the CPU-probe `ModelInfo`; `run`/`chat`/`serve`/`bench`
  report the actual loaded GPU/hybrid backend and layout, and serve `/props`
  serializes `info.glm5_next` (including `gpu` when active) as `glm5_next`.
- Full-stack offload flags (`--offload-mode`, `--ram-budget-mib`,
  `--moe-expert-dir`, `--prefetch-slots`) remain standard-architecture-only;
  `glm5-next` accepts `--moe-host-cache-mib` as its host expert-cache budget
  (must not conflict with `--host-expert-cache-mib`). `ModelInfo.offload` is
  `None` for `glm5-next` (matching the dedicated Muse/DeepSeek GPU backends)
  because the dedicated runner does not execute the generic offload policy;
  the GPU placement is reported honestly in `glm5_next.gpu`.
- The CLI `--gpu-layers` guard no longer rejects `glm5-next` (nor the other
  GPU-capable backends); only `minimaxm31_sakura` remains CPU-only.

## Execution design

- **Shared context + per-slot runners**: one `Glm5NextGpuShared` per loaded
  model owns device/queue, raw dense weight buffers, the aux table buffer, the
  288-word IQ3_XXS table, compiled pipelines, the uniform arena, bind-group
  cache, VRAM expert cache, host-RAM cache and prefetch worker. Each engine slot
  owns its scratch, GPU state, active-expert buffer, readbacks, staging arena
  and token history; dropping a runner purges its cached bind groups.
- **Raw quant kernels**: `glm5_gemv.wgsl` implements `gemv_*`, `head_gemv_*`
  (per-head MLA projections), and rank-batched `experts_gate_up_*` / `experts_down_*`
  for the seven storage types observed in the checkpoint plus F32 synthetic
  fixtures. One warp handles a row; expert kernels fuse clamped SwiGLU in the
  gate+up epilogue (clamp limit passed as a uniform). Dense uploads are raw GGUF
  bytes (no re-encoding); row strides are validated to be 4-byte word aligned.
- **Ops kernels**: `glm5_ops.wgsl` holds embedding, all norms,
  KDA conv/gate/delta/gated-norm, indexer update/scores/selection, absorbed MLA
  attention, mHC plan/collapse/combine, router selection, clamped SwiGLU, MoE
  combine, copy/zero/stream-mean. All kernels share one 32-word uniform layout
  packed into a 32 MiB dynamic-offset arena; `Batch` encodes up to 2048
  dispatches per compute pass with cached bind groups. The uniform region is
  allocated only at submit from the exact `records.len() * stride` bytes (never
  while a slot stages host/NVMe experts), serialized under a device-op lock so
  arena wrapping waits for all prior submissions before reusing space (no
  per-batch 2048-slot over-reservation and no drains except on wrap).
  Validation/OOM error scopes wrap the whole forward, state reset, readback and
  initialization paths so wgpu errors become clean `EngineError`s (runner reset
  to position 0) rather than uncaptured-error panics. The CPU tail allocates
  only layers `N..45` via `SlotState::new_range`.
- **MoE loop**: router GEMV + `moe_route` run on the GPU; the batch is
  submitted and only the top-8 ids are read back (one 32-byte readback per MoE
  layer). VRAM cache hits are copied GPU-side into the active buffer and skip
  host staging entirely; misses are staged in parallel (rayon over the 8 ranks)
  from the host-RAM cache or the mmap into a contiguous per-layer arena, then
  uploaded (single `write_buffer` when all 8 miss) and mirrored into the VRAM
  cache slot if one was assigned. Gate/up, down, weighted combine and the FFN
  mHC combine are encoded in one routed batch. The cache mutex is held through
  encoding and `queue.submit`; staging/submit errors invalidate residency
  metadata and roll the slot back with `reset()`.
- **Hybrid boundary**: the GPU prefix returns the 4-stream residual stack
  (64 KiB readback); `Glm5NextCpuTailRunner` runs the remaining layers and head
  with the unchanged CPU kernels. Both tiers own only their own state: the CPU
  tail allocates `SlotState::new_range(start_layer)` for layers `N..45` (prefix
  entries stay `None` with no heap allocation), matching
  `state_bytes_at`/`Glm5NextGpuLayout.cpu_state_bytes_per_slot` exactly; reset
  and rewind replay both; a CPU-tail error resets both so positions cannot skew.
- **State and rewind**: `state_bytes_at(capacity)` is the exact sum of
  `SlotState::layer_byte_size` over the GPU layers; the hybrid wrapper sums GPU
  prefix + CPU tail, which equals the full CPU state formula. Rewind replays the
  retained token prefix token-by-token on the GPU (and CPU tail); replay errors
  leave the runner reset at position 0.

## Tests

- `tests/glm5_next.rs`:
  - `glm5_tiny_gpu_runner_smoke`: F32 tiny oracle (4 layers: KDA dense, KDA
    dense, KDA MoE, MLA+indexer MoE; 10 tokens exercising dense + sparse top-k
    indexer selection and tail): GPU full forwards match the reference logits
    within **0.000000** printed max abs (argmax identical) and hybrid GPU prefix
    (`--gpu-layers 2`) matches within **0.000000**.
  - `glm5_quantized_gpu_and_hybrid_parity_and_cache_eviction`: deterministic
    raw-block synthetic fixture (hidden 512, 2 dense + 4 MoE layers) covering
    Q8_0, F32, Q3_K, Q4_K, Q6_K, IQ3_XXS and IQ4_XS across dense GEMV, per-head
    MLA projections, routed/shared expert gate/up/down (routed experts include
    IQ3_XXS/IQ4_XS, Q3_K/Q4_K, Q6_K/Q8_0 and F32/F32 gate+up/down pairs). GPU vs
    CPU max abs logits **5.6e-5** over 10 tokens (identical argmax), hybrid GPU
    prefix + CPU tail **5.6e-5**; exercises VRAM cache eviction (12 MiB cache ->
    4 slots < 8 keys), host-RAM cache hits, rewind replay, hybrid
    prefill_batch, exact GPU+CPU state formula, CPU tail allocation only for
    layers 2..6, two slots sharing one context with identical outputs, concurrent
    wrapped-arena slots matching the CPU oracle, prefetch-disabled invariance,
    and injected wgpu validation error capture/rollback/retry.
  - `glm5_gpu_budget_capacity_and_multislot_validation`: budget breakdown error
    below the arena, explicit cache cap rejection, dense-only prefix cache
    rejection, streaming (`cache 0`) parity, runner capacity limits, injected
    router-readback failure rollback/retry and the pure auto planner.
  - `glm5_gpu_planner_preserves_structural_errors`: missing tensor,
    unsupported dense storage type and misaligned Q3_K row surface
    `MissingTensor`/`UnsupportedFeature` instead of selecting 0 layers.
  - `glm5_gpu_arena_wrap_concurrent_and_error_scope_recovery`: two concurrent
    slots with a forced uniform-arena wrap match the tiny oracle; injected GPU
    validation error rolls back to position 0 and the retry matches.
  - `glm5_gpu_option_validation_accepts_and_rejects_expected_combinations`:
    direct non-env `validate_glm5_next_options` coverage for GPU acceptance,
    alias conflict, expert/host cache caps, packed format rejection, zero
    budget, >45 layers, deferred features and CPU-path option rejection.
- `generate` unit test `glm5_auto_cpu_fallback_rejects_explicit_gpu_only_options`:
  Auto fallback accepts defaults/layer choices and rejects explicit GPU
  budget/cache/format/fast-path flags.
- `glm5_next/gpu.rs` unit tests (zero RTX 4080 skips; clean skip without an
  adapter): `gpu_hc_plan_matches_cpu_sinkhorn` (20 iterations),
  `gpu_kda_delta_and_decay_match_cpu`, `gpu_mla_attention_matches_cpu_dense_and_sparse`,
  `gpu_indexer_select_matches_cpu_ties_and_tails`,
  `gpu_moe_route_matches_cpu_ties_bias_and_extremes`,
  `gpu_experts_gate_up_clamped_swiglu_matches_cpu`.
- `loki-serve` unit test `props_attach_includes_glm5_next_summary_and_gpu_layout_synthetic`:
  `/props` serialization includes the `glm5_next` summary and nested GPU layout
  without requiring a GPU.
- `tests/glm5_next_real.rs` (env-gated by `LOKI_GLM5_MODEL`, no hardcoded
  paths): tokenizer/chat/inspect checks, GPU load layout assertions,
  `ModelInfo.glm5_next.gpu` fields, `kv_cache_bytes_at` consistency (at the
  actual loaded capacity, including 16), raw `Hi` GPU greedy diagnostic
  (`[gMASK]`, top-3 `[154822, 315, 304]`, logprob ≈ -0.000108) with CPU parity
  assertion (same token/top-3/logprob within 1e-2), R1 chat 19-token prompt
  4-token greedy GPU prefix `[785, 1196, 374, 10156]` (`The user is asking`)
  with cold/warm measured timings, optional CPU R1 parity via
  `LOKI_GLM5_GPU_CPU_CHAT=1`, plus the existing CPU real-weight parity/smoke
  tests.
- `tests/glm5_next_real_hybrid.rs` (same `LOKI_GLM5_MODEL` env gate, separate
  test process so the full-GPU and hybrid engines are never live together on a
  16 GB card): loads `--gpu-layers 40` (40 GPU + 5 CPU tail layers), asserts
  the hybrid label/layout, `ModelInfo.offload = None`, exact GPU+CPU state sum
  and `kv_cache_bytes_at`, runs raw `Hi` greedy (`[154822]`, top-3
  `[154822, 315, 304]`, logprob ≈ -0.000108), and checks hybrid slot-snapshot
  rejection (`glm5-next slot snapshots are not implemented on the
  GPU/hybrid backend`) with no file left behind.

## Measured performance (RTX 4080 16 GB Vulkan, Ryzen 9 7950X, 96 GiB RAM)

**Current (2026-12-23): 4.5–8.3 tok/s decode** with default settings, against 0.81
tok/s for commit `e4030b1` on the same prompt; see
[`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md). The rest of this section records
older versions, in which the GPU path was slower than the CPU path.

Release test, one slot, context capacity 64, default 12,288 MiB VRAM budget,
`--host-expert-cache-mib 2048` in the test (135 host-cache slots), sequential
prefill (no batched prefill), greedy. The local 147.5 GB split checkpoint was
used through `LOKI_GLM5_MODEL`; numbers are single sessions on a shared
workstation and expert I/O strongly depends on OS page cache/NVMe and
concurrent GPU load (one later hybrid attempt hit a transient `request_device`
OOM while another worktree's GPU test held ~8 GiB; the first hybrid run below
completed before that contention). The GPU path is slower than the CPU
page-cache path on this checkpoint at the tested 2 GiB host cache.

| Measurement | Final audit run (exact-size arena + scopes, full GPU) | Earlier runs (pre-audit, 2 sessions) | CPU baseline (same final session / recorded in GLM5_NEXT_CPU.md) |
|---|---|---|---|
| Load | 15.8 s (validate 1,412 tensors, upload 8.82 GiB dense + aux, compile WGSL) | 9.7–15.4 s | `loki info`/load validation ~0.15–0.28 s (no weight upload) |
| Raw `Hi` 1-token prompt | 4.51 s (same token/top-3/logprob as CPU) | 5.65–7.76 s | 2.23 s same final session (4.66–7.29 s earlier) |
| R1 19-token chat prompt cold | 38.7 s prefill (~0.49 tok/s), 5.19 s for 4 tokens (0.771 tok/s) | 41.4–77.6 s prefill, 0.572–0.651 tok/s decode | 81.9 s prefill first recorded run (cold-ish) |
| R1 19-token chat prompt warm | 21.2 s prefill (~0.90 tok/s), 3.39 s for 4 tokens (**1.181 tok/s**) | 22.7–42.9 s prefill, 0.740–1.114 tok/s decode | **15.0 s warm prefill, 1.91 s for 4 tokens (2.096 tok/s)** same final session |
| Hybrid 40 GPU + 5 CPU layers | load 4.3 s (7.52 GiB dense + 4.19 GiB VRAM expert cache), raw `Hi` 3.73 s, same token/top-3/logprob | - | - |

Honest reading: exact-size uniform reservations remove the per-batch 2048-slot
over-reservation and only drain on arena wrap, and error scopes turn wgpu
failures into `EngineError`s, but the checkpoint remains dominated by routing
~3.6–4 GB of experts per token from the 132 GB host pool across PCIe/NVMe at
the tested 2 GiB host cache. In the final same-session comparison the CPU
page-cache path was **faster** (raw `Hi` 2.23 s vs 4.51 s; warm R1 prefill
15.0 s vs 21.2 s; 4-token decode 1.91 s vs 3.39 s), and neither path reaches
the 3–10 tok/s target. A single-session earlier range showed GPU warm decode
0.74–1.18 tok/s and warm prefill 21–43 s; raising `--host-expert-cache-mib`
(the test only used 2 GiB of the default 12 GiB / 96 GiB machine) and/or
`--vram-budget-mib`, or using `--gpu-layers N` on a smaller card, is the
supported tuning axis. Reported figures are a small number of runs, not a
controlled benchmark.

## Remaining TODOs / limits

- **Sequential prefill**: prompt tokens are processed one at a time (no chunked
  dense GEMM / grouped expert batching); prefill throughput is decode-like.
- **Expert loading**: experts that are neither in RAM nor in VRAM are read from the
  drive while the layer waits; routes are not predicted ahead of time.
- **Router readback**: one 8-word router-index readback (plus a separate
  readback submit) per MoE layer per token; weights never leave the GPU.
- **Dense decode throughput**: `glm5_gemv.wgsl` is a straightforward raw-block
  warp-per-row decoder (no vectorized/repacked weights, no fused projections);
  dispatch/encode count is still significant.
- **Hybrid tail**: the CPU tail allocates only the tail layers' state
  (`SlotState::new_range`) and runs the unchanged CPU kernels for layers
  `N..45` plus the head; hybrid runs are meant for small-context
  testing/smaller GPUs.
- **Deferred**: MTP block 45 execution/drafting, paged KV,
  slot snapshots/persistent prompt caches, int8/f16 KV selection, packed GPU
  weight/expert formats, and on-disk expert packs for GPU streaming. Image input is
  described in [VISION.md](VISION.md).
  CPU speculative decoding is supported; GPU/hybrid falls back to standard decode.

## Verification (this pass)

- `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets`,
  `cargo check -p loki-engine --features fixtures --all-targets` and
  `cargo check -p loki-engine --no-default-features --all-targets` zero warnings.
- `cargo test --workspace` = **1080 passed, 0 failed, 2 ignored** (1078
  unit/integration tests + 2 `loki-io` doctests): `loki-engine` 689 passed + 1
  ignored helper (`lib` 552 passed + 1 ignored including the six GLM-5 GPU
  kernel unit tests and the auto-fallback validation test; `glm5_next` 12;
  `glm5_next_config` 6; `glm5_next_ops` 9; `glm5_next_real` 6;
  `glm5_next_real_hybrid` 1), formats 101, CLI 27, gguf 101 + 1 ignored,
  tokenizer 16, registry 4, serve 66, io 74 + 2 doctests. RTX 4080 Vulkan
  present: zero GPU adapter skips.
- `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture`
  passes the same 1080 with **174 skip lines** (master 162 + 6 GPU kernel unit
  tests + 4 GPU integration tests + 2 env-gated real GPU tests) and no
  warnings.
- Release builds: `cargo build --release -p loki-cli` and
  `cargo build --release -p loki-engine --features fixtures --examples` succeed.
- Dense/paged regression on the release CLI (Qwen2.5-0.5B GPU f16 ctx 512
  greedy `The capital of France is`): 32-token stdout SHA-256
  `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` (296
  bytes), 16-token dense and paged (`--kv-page-dir --kv-pool-mib 16`) both
  SHA-256 `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`
  (158 bytes) — unchanged.
- Real-checkpoint release tests (`LOKI_GLM5_MODEL` + `LOKI_GLM5_RUN_SMOKE=1`,
  optional `LOKI_GLM5_GPU_CPU_CHAT=1`; RTX 4080 Vulkan) passed: all 6
  `glm5_next_real` tests (inspect/config/tokenizer/CPU smoke/deferred-option
  rejection/full-GPU parity+speed incl. CPU raw + CPU R1 parity) and
  `glm5_next_real_hybrid` (40 GPU + 5 CPU tail layers, raw `Hi` token
  `[154822]`/top-3 `[154822,315,304]`/logprob -0.000108, `ModelInfo.offload =
  None`, exact GPU+CPU state sum, hybrid snapshot rejection); release
  `LOKI_GLM5_MODEL` lib `glm5_real_weight_parity` (1 passed) and
  `loki-formats` `split_gguf` with `LOKI_GLM_SPLIT_PART1` and
  `LOKI_GLM_SPLIT_DIR` (7 passed each, incl.
  `real_glm_split_inspect_env_gated`) also pass; CPU path and CPU CLI option
  rejections are unchanged.
- Hygiene: banned project-name matches 0 repo-wide; no hardcoded local model
  paths in new code, tests or docs (checkpoint passed only via
  `LOKI_GLM5_MODEL`).
