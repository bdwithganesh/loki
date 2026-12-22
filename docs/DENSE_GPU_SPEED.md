# Dense GPU Decode Speed (Small Models, RTX 4080)

Status: implemented on branch `feat/dense-gpu-speed` (merged master `0497988`), pure Rust +
wgpu/WGSL, no new dependencies, no vendor compute SDKs. This document covers the small-model
dense GPU decode path (`llama`/`mistral`/`qwen2`/`qwen3` architectures on the full-GPU runner),
the host/kernel optimizations that made 300+ tok/s reachable on the local models, honest
before/after measurements, and the physical speed ceilings by model class.

## TL;DR

- **300+ tok/s single-stream is achieved for small dense models fully resident in VRAM** on the
  RTX 4080 16 GB: paired warm medians improved from **~216 to ~692 tok/s** on SmolLM2-135M,
  **~189 to ~385 tok/s** on Qwen2.5-0.5B, and **~146 to ~325 tok/s** on Qwen3-0.6B (64-token
  greedy decode, ctx 512, `f16` GPU weights). Separate warm runs reached 850 / 450 / 352 tok/s.
- The gains are lossless for the benchmarked models: dense 32-token stdout SHA-256 stays
  `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` (296 bytes), dense and
  paged 16-token stdout SHA-256 stay
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8` (158 bytes).
- Two changes drove almost all of the gain:
  1. **Host encoding + overlap (dense solo decode path):** all dense solo decode dispatches are
     encoded in a single compute pass, and the next token's command buffer is pre-encoded while
     the current token's GPU work is in flight (the position/token uniform is written just before
     submit). This cut host encode from ~1.2 ms/token to ~0.45 ms/token and hid the rest behind
     GPU execution. Paged KV, multi-slot coordinated decode, hybrid `forward_from_hidden`, MoE
     host-orchestrated paths and batched prefill/verify keep their previous multi-pass/per-step
     encoding.
  2. **Warp-per-row decode kernels:** f16/f32/Q8_0 `matvec`, fused QKV, and fused gate+up+SwiGLU
     now compute 8 rows per workgroup (one row per warp, 32-lane partial sums + 5 shared-memory
     barriers) instead of one row per 256-thread workgroup (8 barriers). This removes most of the
     narrow-row reduction/occupancy overhead and reduces workgroup counts 8x.
- **Small dense models can hit 300+ tok/s; large dense models cannot** on this GPU. A dense 35B
  model at 4 bits needs ~18 GB of weight reads per token; 300 tok/s would require 5.4 TB/s, far
  above the RTX 4080's ~0.72 TB/s peak memory bandwidth. The target matrix below gives the
  honest roofline by class.

## Measured results

### Environment and methodology

Machine: Windows 11, Ryzen 9 7950X, 96 GiB DDR5, RTX 4080 16 GB (Vulkan backend, discrete GPU),
Kingston Gen5 NVMe. Shared desktop: other work was running on the same machine during measurements,
so warm run-to-run spread is reported. Real local GGUF checkpoints:

| Local model | File | Quantization | Layers / hidden / vocab |
|---|---|---:|---|
| SmolLM2-135M-Instruct | `SmolLM2-135M-Instruct-Q4_K_M.gguf` | Q4_K_M | 30 / 576 / 49152 |
| Qwen2.5-0.5B-Instruct | `qwen2.5-0.5b-instruct-q4_k_m.gguf` | Q4_K_M | 24 / 896 / 151936 |
| Qwen3-0.6B | `Qwen3-0.6B-Q4_K_M.gguf` | Q4_K_M | 28 / 1024 / 151936 |

Benchmark command shape (release binary, greedy `temperature 0`, ctx 512):

```powershell
.\target\release\loki.exe bench <model.gguf> --device gpu --max-tokens 64 --ctx-size 512 `
  --runs 4 --prompt "The capital of France is" --json
```

The helper script [`scripts/bench_dense_gpu.ps1`](../scripts/bench_dense_gpu.ps1) reproduces the
decode, short-prompt prefill, longer-prompt prefill and CPU/GPU matrix (median of warm runs,
optional JSON output):

```powershell
.\scripts\bench_dense_gpu.ps1 -Loki .\target\release\loki.exe -ModelsDir .\models `
  -CtxSize 512 -MaxTokens 64 -Runs 5 -WarmupRuns 1 -JsonOut dense-gpu.json
```

For the paired before/after table below, both binaries were run alternately in two trials; each
invocation ran 1 discarded warm-up run plus 3 measured runs (`--runs 4`), and the table reports
the median of the 6 warm runs per binary/model (the first run of a fresh process is consistently
slower on the shared GPU and is discarded).

### Dense GPU decode, before vs after (f16 GPU weights, 64 tokens, ctx 512, greedy)

Baseline binary: master `e09a119` release build. New binary: this branch, release build.

| Model | Baseline median tok/s (range) | New median tok/s (range) | Speedup |
|---|---:|---:|---:|
| SmolLM2-135M-Instruct | 216.2 (202.0-226.5) | **691.5** (642.9-800.5) | **3.20x** |
| Qwen2.5-0.5B-Instruct | 188.6 (176.1-201.0) | **385.5** (345.7-404.0) | **2.04x** |
| Qwen3-0.6B | 145.9 (139.9-156.1) | **325.1** (308.1-341.6) | **2.23x** |

Separate warm run after the final kernel update (5 runs, steady medians): SmolLM2-135M
**~850 tok/s**, Qwen2.5-0.5B **~450 tok/s**, Qwen3-0.6B **~345 tok/s**. The shared GPU changes
clocks/contention between runs; the paired table is the conservative same-session comparison.

Final merged-tree confirmation (release binary after merging master `0497988`, 5 runs with the
first run discarded): SmolLM2-135M **845.0 tok/s** (834.2-857.2), Qwen2.5-0.5B **449.6 tok/s**
(420.1-451.9), Qwen3-0.6B **369.5 tok/s** (360.4-370.1) warm medians — at or above the
conservative paired medians above, confirming the speedup survives the merge (first-run values on
the shared GPU were 803.8 / 212.0 / 257.1 tok/s).

### Additional GPU measurements (new binary, f16 unless noted)

| Workload | Result | Notes |
|---|---:|---|
| Qwen2.5-0.5B GPU `q8_0`, 64 tok | **477.7 tok/s** median (430.7-490.2) | earlier warm run 510-514 tok/s |
| SmolLM2-135M GPU `q8_0`, 64 tok | **714.9 tok/s** median (641.4-741.6) | f16 is slightly faster at this size (Q8_0 shader math/dispatch floor) |
| Qwen3-0.6B GPU `q8_0`, 64 tok | **436.8 tok/s** median (436.5-442.6) | Q8_0 halves weight bytes vs f16 |
| SmolLM2-135M GPU f16, 128 tok | **662.3 tok/s** median (645.4-713.9) | ctx grows with 128-token output; still >>300 |
| Qwen2.5-0.5B GPU f16, 128 tok | **420.4 tok/s** median (418.9-428.9) | 64-token median 385.5 was under heavier shared load |
| Qwen3-0.6B GPU f16, 128 tok | **341.6 tok/s** median (341.3-351.3) | 128 tokens still >300 |
| 43-token prompt prefill, f16 | Smol **~1,020 tok/s** (~42 ms); Qwen2.5 **~1,050 tok/s** (~41 ms); Qwen3 **~810 tok/s** (~53 ms) | warm runs 2-3 of 3; first run in a process includes GPU pipeline warm-up (70-417 ms) |
| 5-token prompt prefill, f16 | ~10-18 ms (fixed overhead dominated) | unchanged batch path; prompt time noisy on the shared GPU |
| CPU decode, 64 tok, same binary | Smol ~94-105 tok/s; Qwen2.5 ~40-45 tok/s; Qwen3 ~35-39 tok/s | CPU path unchanged; shared desktop CPU load was high during this run (see `docs/CPU_AVX512.md` for less-contended Qwen2.5 ~107 tok/s) |

Prefill is **not** the target of this change and its batch kernels were not modified. Decode gains
come from the single-token path (`forward_solo` + decode shaders). Batched prompt prefill and
verify keep their existing kernels and numerics.

## What changed

### 1. Single-pass decode encoding + next-token command-buffer prefetch (`crates/loki-engine/src/gpu.rs`)

Profiling the baseline Qwen2.5-0.5B decode step (64-token run, steady state) showed roughly:

- ~1.2-1.4 ms/token CPU host encoding of 195 separate compute passes (24 layers x 8 + embed +
  pre-norm + head); ~6 us per `begin_compute_pass`/set-pipeline/dispatch/end sequence in wgpu.
- ~0.08-0.15 ms submit, ~2.9 ms GPU execution + readback wait (poll), ~0.03 ms logits copy.

Changes:

- `GpuRunner::encode_decode_cb` encodes the entire decode step (embedding, layer steps, optional
  output head and logits copy) inside **one** compute pass. wgpu-core still inserts the required
  storage-buffer barriers between dispatches with hazard tracking; only per-pass setup/validation
  overhead is removed. Measured encode dropped to ~0.45-0.62 ms/token. This ordering safety relies
  on wgpu-core's per-dispatch bind-group tracker (`flush_states`/`drain_barriers` before every
  dispatch, verified in the pinned wgpu-core 0.21.1), not on a WGSL/WebGPU language guarantee;
  re-verify on wgpu upgrades or other backends (WebGPU/Dawn). Paged KV keeps the per-step
  `encode_step` path.
- `GpuRunner::forward_solo` keeps a `prefetch_cmd: Option<wgpu::CommandBuffer>`. After submitting
  the current token it immediately encodes the next token's command buffer while the GPU is busy,
  before blocking on the logits readback. The command buffer only binds static buffers/params;
  the per-token `ForwardState { pos, token }` uniform is written with `write_buffer` immediately
  before each submit, so one pre-encoded buffer serves any token/position. The encode cost is
  hidden behind GPU execution (and for very small models it overlaps almost entirely). A prefetch
  is encoded for the last token of a sequence too (the runner cannot know which call is last); it
  is simply never submitted and drops with the runner. A `need_logits == false` call keeps any
  pending prefetch for the next logits decode.

Scope of the encoding change: single-stream decode and solo slots in the dense full-GPU runner.
Paged KV (`forward_paged`), multi-slot coordinated batching, hybrid `forward_from_hidden` (also
reached from CPU-prefix hybrid), MoE host-orchestrated paths, and batched prefill/verify keep
their previous multi-pass/per-step encoding. The **shader/grid change applies more broadly**,
because it is installed in the shared runner builder (see next section).

### 2. Warp-per-row decode kernels (`crates/loki-engine/src/shaders/`)

Old decode `matvec`/`qkv_fused`/`gate_up_silu` kernels launched one 256-thread workgroup per
output row. For the small local hidden widths (576/896/1024) most threads were idle or did one
load, then every row paid an 8-step shared-memory reduction tree; the vocabulary head launched
151,936 workgroups for Qwen2.5/Qwen3.

New kernels (f16, f32 and Q8_0 variants of `matvec_*`, `qkv_fused_*`, `gate_up_silu_*`):

- One workgroup of 256 threads computes **8 rows**: each of the 8 warps owns one row.
- Lanes stride the row by 32 (instead of 256), load word/quant chunks, and accumulate 32 lane
  partials; reduction is 5 shared-memory steps over 32 lanes, shared by all 8 warps in parallel.
- Grid mapping is `blocks = ceil(rows / 8)` with the existing `gx/gy` 65535-fold convention
  (`matvec_grid` in `gpu.rs`, applied to every decode `Matvec`/`Qkv`/`GateUp` step including the
  QKV projection, attention output, FFN down, router matvec, gate+up+SwiGLU and vocabulary head).
- Binding layouts, parameter structs, bias/activation handling, SwiGLU formula, f16 unpacking and
  Q8_0 block decoding are unchanged. Per-element arithmetic is unchanged; the reduction
  parenthesization changes (deterministic 32-lane warp tree instead of 256-lane tree), which is
  why greedy regression hashes and outputs are re-verified below.

Scope of the reduction-order change: the new 8-row/32-lane `matvec`/`qkv_fused`/`gate_up_silu`
shaders and `matvec_grid` are used everywhere the shared runner builder builds dense
`StepKind::{Matvec,Qkv,GateUp}` steps. That includes dense solo decode, **paged KV**
(`forward_paged` through `encode_step`), **hybrid GPU suffixes** (`forward_from_hidden` through
`encode_layers`), and the dense/router steps of **GPU MoE** runners. Therefore those paths no
longer have the pre-change 256-lane reduction order either; future bit-exact comparisons or
parity tolerances against pre-change logits/snapshots must account for the new deterministic
32-lane warp-tree rounding. Only multi-slot coordinated decode (`md_*` shaders) and the batched
prefill/verify kernels still use the old 256-lane reduction order. Their separate kernels
(embeddings, attention, RoPE, RMSNorm, int8 KV, MoE expert kernels, batch prefill/verify) are
otherwise unchanged. Paged vs non-paged parity remains bit-exact because both use the same new
shared decode kernels.

## Correctness and verification

- Dense 32-token GPU stdout (Qwen2.5-0.5B, `The capital of France is`, greedy, `f16`):
  SHA-256 `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`, 296 bytes
  (unchanged). Verified also with `--gpu-weights q8_0` (same hash/output).
- Dense 16-token and paged 16-token (`--kv-page-dir <dir> --kv-pool-mib 16`) stdout:
  SHA-256 `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`, 158 bytes
  (unchanged, byte-identical between dense and paged).
- Greedy 32-token stdout compared byte-for-byte against the master `e09a119` release binary on
  all three local models with both `f16` and `q8_0` GPU weights: SmolLM2-135M (`eacf0e2a...`,
  228 bytes UTF-16LE, f16 and q8 identical), Qwen2.5-0.5B (`0668393e...`, 296 bytes, f16 and q8
  identical), Qwen3-0.6B (`e7f3745e...` 320 bytes f16, `f23e10ed...` 316 bytes q8; Qwen3 q8 text
  differs slightly from f16 but matches the baseline q8 output). All six comparisons were
  byte-identical to the baseline binary.
- Engine/GPU tests cover paged vs non-paged bit-exact parity (single-pass + prefetch vs per-step
  paged encoding), int8 KV, multi-chunk prefill/verify, snapshots, and MoE synthetic paths.
  The added `dense_gpu_weight_formats_and_row_tails_match_reference` test runs F16, F32 and
  Q8_0 GPU weights on a tiny model with `n_vocab = 67` and (for F16/F32) `n_ff = 130` — rows not
  divisible by the 8-row workgroup tile (Q8_0 requires inner widths divisible by 32, so its
  `n_ff` stays 128 while `n_vocab = 67` still exercises the partial output-head workgroup) — and
  asserts dense-vs-paged logits bit-exact plus finite logits within F32/F16/Q8_0 tolerances of a
  CPU f32 `Runner` reference. `dispatch_step` and `encode_step` now share one
  `resolve_step_pipeline` helper (including paged-KV pipeline selection), removing the duplicate
  resolver that previously ignored `paged_kv`; prefetch lifetime and final-token behavior are
  documented on `prefetch_cmd`, and `need_logits == false` no longer discards a pending prefetch.
  `matvec_grid_maps_every_row_once` now asserts the exact `(gx, gy)` grid (and kernel row/tail
  coverage relies on the GPU format test).
- No new test-only shortcuts, hardcoded model paths, or placeholder code.
- Verification on merged tree `a65211b` + fullstack offload audit fixes: `cargo fmt --all -- --check`
  clean; `cargo check --workspace --all-targets` and `--features fixtures` and
  `-p loki-engine --no-default-features --all-targets` zero warnings; `cargo test --workspace` =
  **1080 passed, 0 failed, 2 ignored** (1078 unit/integration tests + 2 `loki-io` doctests; RTX
  4080 zero adapter skip lines; `loki-engine` lib 552 passed + 1 ignored, including the 6 GLM-5
  GPU kernel unit tests, GLM validation/fallback tests, plus
  `matvec_grid_maps_every_row_once` exact-grid test and
  `dense_gpu_weight_formats_and_row_tails_match_reference` covering F16/F32/Q8_0 dense-vs-paged
  bit-exact parity, non-multiple-of-8 n_vocab=67 (and n_ff=130 for F16/F32; Q8_0 keeps n_ff=128
  because inner widths must be multiples of 32) row tails, and CPU f32 reference tolerances);
  `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` passes the same
  1080 with **174 skip lines** (master 162 + 6 GLM-5 GPU kernel unit tests + 4 GPU integration
  tests + 2 env-gated real GPU tests); release `loki-cli`
  and `loki-engine --features fixtures --examples` builds succeed. (Historical master `0497988`
  verification was 997 passed / 143 skip lines.)

## Roofline and speed target matrix

Single-stream decode is memory-bandwidth bound on weight reads for models that fit in VRAM:
each generated token must stream every active weight matrix once. A dense model with `W` weight
bytes per token has a hard bandwidth floor of `t >= W / BW`; the RTX 4080 16 GB has ~716.8 GB/s
peak memory bandwidth (roughly 0.6-0.72 TB/s practical). Fixed per-layer dispatch/reduction
overhead adds ~0.7-1.3 ms/token in this wgpu/WGSL implementation for the small shapes, which is
why the 135M model lands around ~1.2 ms/token rather than its ~0.4 ms bandwidth floor.

| Model class (fully VRAM-resident unless noted) | Weight bytes/token (examples) | Bandwidth floor at ~0.65 TB/s | 300+ tok/s achievable? | Outcome / note |
|---|---|---:|---|---|
| <=0.2B dense (e.g. 135M f16/q8) | 0.08-0.27 GB | ~1.3-3.8 ms -> ~260-750 tok/s floor by bytes | Yes | **Measured 690-850 tok/s**; kernel/dispatch latency is the limiter, not bandwidth |
| 0.5-0.6B dense | 0.53 GB q8; 0.99 GB f16 | ~0.8 ms / ~1.5 ms -> ~650-1200 tok/s | Yes | **Measured 385-450 tok/s f16, 450-510 tok/s q8**; dispatch and non-matvec layer work cost ~1.5-2 ms |
| 1-2B dense | ~0.6-1.3 GB 4-bit/q8; 2-4 GB f16 | ~1.0-2.0 ms / ~3-6 ms -> ~160-650 tok/s | Achievable for low-bit/VRAM-resident, not for f16 at the top end | Needs 4-bit/q8 or better plus optimized kernels; f16 2B is bandwidth-limited below 300 |
| 7-14B dense | ~3.5-8 GB at 4-bit | ~5.5-12.5 ms -> ~80-185 tok/s | **No** | 300 tok/s would need ~1.1-2.5 TB/s; 150+ is only possible near the 7B/4-bit end in the ideal bandwidth limit |
| 30-70B dense | ~16-40 GB at 4-bit | ~25-60 ms -> ~16-40 tok/s | **No (physically impossible)** | 35B 4-bit ~18 GB/token exceeds 16 GB VRAM (needs hybrid/offload) and 300 tok/s needs 5.4 TB/s; 150-200 also impossible. Streaming from DDR5/NVMe is slower still |
| >70B dense | >40 GB at 4-bit | >60 ms -> <16 tok/s | **No (physically impossible)** | Does not fit VRAM; memory/DDR5/NVMe bandwidth caps far below 150 |
| >70B MoE, tiny active set | active bytes = active params x bytes/param | to hit 150-200 tok/s need <=~3.2-4.3 GB active/token at ~0.65 TB/s, or much less with cache reuse | Not for typical active sets; only tiny-active (roughly <=4-8B active at 4-bit) fully VRAM-resident plus cache hits | **Aspirational 150-200 tok/s** only with aggressive low-bit quant, tiny active set resident in 16 GB, active/expert pruning, and speculative/lookahead reuse; NVMe (13.7 GB/s measured) cannot feed 150-200 tok/s if weights miss VRAM. See also `docs/RESEARCH_TRILLION_SCALE.md` |

Important caveats for the matrix:

- "300+ tok/s for models <=70B" in the user target is only physically achievable for the
  **small dense class** (<=~2B dense fully VRAM-resident with low-bit/q8 weights, and MoE with a
  tiny active set). Dense 30-70B and dense >70B cannot reach 300 tok/s on this hardware; dense
  30-70B cannot reach 150-200 tok/s either. 150-200 tok/s for >70B is an aspirational MoE-only
  case, not a general guarantee.
- Speculative/prompt-lookup decoding can multiply throughput on repeat-heavy/predictable greedy
  prompts (see `README.md` and `docs/REFERENCE.md`), and is lossless for greedy outputs, but it
  does not change the single-stream random-text roofline above and is off by default.
- All numbers here are single-stream, one request; multi-slot continuous batching amortizes
  weight reads across concurrent requests (see `docs/REFERENCE.md`) but has different
  per-request latency tradeoffs.

## Limits and deferred work

- **Per-dispatch/barrier floor in WGSL:** each layer still needs sequential dispatches (QKV,
  QK-norm, RoPE+KV, attention, output projection, residual+norm, gate+up+SwiGLU, down projection,
  residual+norm: 8 dispatches/layer, 9 for Qwen3). WGSL has no subgroup/warp-shuffle operations in
  this stack, so reductions use shared memory and each dispatch has an implicit storage hazard
  barrier. Further large gains for tiny models would need fewer sequential dispatches (for
  example fusing QK-norm/RoPE/attention or residual+norm across a grid) or an in-GPU persistent
  scheduling mechanism; neither is implemented here.
- **Logits readback:** one `map_async` + blocking poll of the full vocabulary logits per token
  remains necessary for CPU sampling and stop/grammar handling. A GPU argmax fast path for plain
  greedy decoding was not added; the measured copy+sample cost is small (~0.03-0.05 ms) relative
  to GPU compute at these sizes.
- **Path scope:** single-pass encoding + prefetch applies to the dense full-GPU solo decode path.
  Paged KV (`--kv-page-dir`), multi-slot coordinated `md_*` decode, hybrid `--gpu-layers N|auto`
  CPU prefix + GPU suffix, and MoE host-orchestrated paths keep their existing multi-pass/per-step
  encoding and are not covered by these speed claims. They do share the new 8-row/32-lane decode
  matvec/QKV/gate-up shaders and `matvec_grid` through the shared builder (so their dense/router
  steps use the new reduction order); only `md_*` and batched prefill/verify keep the old 256-lane
  reduction. Paged KV still passes the unchanged dense/paged regression hash.
- **Numeric contract:** kernel arithmetic is unchanged per element, but reduction order changed
  in the shared decode matvec/QKV/gate-up shaders (solo, paged, hybrid suffix, GPU-MoE dense/router
  steps); `md_*` and batched prefill/verify keep the old order. CPU/GPU logits are not claimed
  bit-identical to each other, and greedy outputs are verified against the baseline on the local
  models. Paged vs non-paged GPU outputs remain bit-exact in the engine tests, and the new
  weight-format test covers F16/F32/Q8_0 with non-multiple-of-8 vocabulary/FFN rows against a CPU
  f32 reference plus dense-vs-paged bit-exact parity.
- **Prefill:** batched prefill/verify kernels were not optimized; measured prefill is reported
  above for completeness and was unchanged by this work.
