# CPU AVX-512 Acceleration

Status: implemented on branch `feat/avx512` (pure Rust `core::arch::x86_64` intrinsics, no C/C++,
no FFI, no new crates). Adds a runtime-dispatched AVX-512 backend ahead of the existing AVX2+FMA
backend for all 34 GGML types Loki supports on the CPU, plus AVX-512 dequantize-row wideners for
the five types that already had AVX2 wideners. The AVX2 and scalar paths are kept intact.

## Runtime dispatch and `LOKI_SIMD`

`loki_gguf::quant` now exposes:

```rust
pub enum SimdBackend { Scalar, Avx2, Avx512 }
pub fn simd_backend() -> SimdBackend;
```

The backend is resolved lazily once per process and cached in an atomic (`SimdBackend` is also
re-exported from the `loki_gguf` crate root):

1. **CPU capability detection** via `std::arch::is_x86_feature_detected!`:
   - `Avx512` requires `avx512f`, `avx512bw`, `avx512dq`, `avx512vl`, `avx2`, and `fma`.
     `F16` works without F16C on this backend because `_mm512_cvtph_ps` is part of AVX-512F.
   - `Avx2` requires `avx2` + `fma`; `F16` additionally requires `f16c` (unchanged from master).
   - Otherwise `Scalar` (portable fallback, also used on non-x86_64 targets).
2. **Optional override** `LOKI_SIMD` (trimmed, case-insensitive; read once at resolution):
   - `avx512` / `avx-512` / `avx512f` selects AVX-512 when the CPU supports it.
   - `avx2` / `avx2+fma` selects AVX2+FMA when the CPU supports it (lets one binary benchmark
     AVX2 vs AVX-512, e.g. `LOKI_SIMD=avx2`).
   - `scalar` / `none` / `off` / `0` forces the scalar fallback.
   - Invalid values or requests for an unsupported backend fall back to automatic selection
     (AVX-512 when supported, else AVX2+FMA, else scalar). An override can only downgrade, never
     enable an instruction set the CPU lacks.
   - Changing `LOKI_SIMD` after the first SIMD call has no effect (parsed once per process).

Dispatch safety: every AVX-512 kernel is an `unsafe fn` with
`#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]`; the only ways to
reach them are `try_dot`/`try_dequantize_row` on the resolved `Avx512` backend or the test-only
explicit-backend helpers (`try_dot_at`/`try_dequantize_row_at`), which re-check CPU support first.
On CPUs without AVX-512 the kernels are never called, so no AVX-512 instruction is executed.
`forward.rs` selects its batched f32 dot kernel from `simd_backend()` as well
(`Avx512 -> dot_f32_row_avx512`, `Avx2 -> dot_f32_row_avx2`, `Scalar -> scalar`), and
`quant::dot_simd_supported` reflects the active backend.

Files changed:

- `crates/loki-gguf/src/quant_simd_avx512.rs` (new): all AVX-512 dot and dequant kernels.
- `crates/loki-gguf/src/quant_simd.rs`: backend enum resolution, override parsing, dispatch,
  retained AVX2 kernels, expanded tests + ignored microbenchmark.
- `crates/loki-gguf/src/quant.rs`: `SimdBackend`, `simd_backend()`, updated docs.
- `crates/loki-gguf/src/lib.rs`: module wiring and re-exports.
- `crates/loki-engine/src/forward.rs`: `dot_f32_row_avx512` for the dense batched prefill
  dequantize-once path, backend-driven selection, AVX-512 parity test.

## Kernel design

- **512-bit width with 4 independent accumulators:** each loop iteration processes 16 f32 lanes
  per `zmm` register. 32-value blocks use two vectors assigned to alternating accumulator pairs
  (`a0/a1` vs `a2/a3`) across blocks so the 4-cycle FMA latency is hidden at full throughput;
  256-value blocks map 16 vectors round-robin across the four accumulators.
- **Horizontal sum:** `hsum512` extracts the two 256-bit halves (`vextractf32x8`, AVX-512DQ), adds
  them, then uses the same 128-bit shuffle reduction as `hsum256`. Two `vaddps` levels combine
  `(a0 + a1) + (a2 + a3)` so accumulation order differs slightly from AVX2 (validated by tests).
- **Unpacking:** `_mm512_cvtepu8_epi32` / `_mm512_cvtepi8_epi32` convert 16 bytes to 16 i32 lanes
  in one instruction (Q4/Q5 nibble planes, Q8 i8 blocks, K-quant sub-blocks); `_mm512_cvtph_ps`
  widens 16 f16 values; bf16 widens via `vpmovzxwd` + `vpslld 16`; i16 via `vpmovsxwd`.
- **Q5_0 / Q5_1 high bits:** 16-bit masks from `qh` (`lo = qh & 0xFFFF`, `hi = qh >> 16`) feed
  `_mm512_maskz_mov_epi32` to inject 16 where the high bit is set, avoiding a LUT.
- **Nibble codebooks (IQ4_NL, IQ4_XS, MXFP4, NVFP4):** 16-byte `pshufb` LUTs followed by signed
  byte-to-dword widening into 16 lanes (no 256-bit broadcast LUT needed).
- **IQ2/IQ3/IQ1 grid formats:** two adjacent 8-value packed grids are concatenated into one
  16-byte `__m128i` and widened to 16 lanes; sign bytes become a `__mmask16` for
  `_mm512_mask_blend_ps(±1)` (or `±0.125` delta vectors for IQ1_M), evaluated per 32-value
  sub-block.
- **Q1_0/Q2_0/TQ1_0/TQ2_0/PTQ1_0:** sign bits packed into masks (`Q1_0`), `vpsrlvd` + mask for
  2-bit codes (`Q2_0`, `TQ2_0`), and 512-bit packed base-3 ternary arithmetic (`TQ1_0`, `PTQ1_0`).
  PTQ1_0's 8-value tail slices use the existing 256-bit AVX2 helpers mixed with `zmm` accumulators
  because the format emits 8 values per slice there.
- **Element-wise `F32/F16/BF16/I8/I16/I32`:** 64 values per loop iteration (four 16-lane vectors),
  scalar tail for the remainder.
- **Dequantize-row kernels:** `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K` are implemented with 512-bit
  wideners and use separate multiply/subtract operations (no FMA contraction) so every element is
  bit-identical to the scalar dequantizer, matching the existing AVX2 guarantee. Used by the dense
  batched prefill / speculative row-reuse path via `dequantize_row_simd`.

No VNNI/BF16-dot/VBMI/GNFI instructions are required or used; keeping the required feature set to
`avx512f+bw+dq+vl (+avx2+fma)` makes the backend available on all AVX-512 server/desktop CPUs since
Skylake-X/Zen 4 while preserving fp32 accumulation semantics.

## Coverage: all 34 supported types

| Type | Values/block | Bytes/block | AVX-512 kernel strategy |
|---|---:|---:|---|
| `Q4_0` | 32 | 18 | two 16-lane nibble vectors, offset-8, alternating accumulator pairs |
| `Q4_1` | 32 | 20 | two 16-lane nibble vectors, `q*d + m` |
| `Q5_0` | 32 | 22 | nibble vectors + `__mmask16` high-bit injection, `-16` |
| `Q5_1` | 32 | 24 | nibble vectors + `__mmask16` high-bit injection, `q*d + m` |
| `Q8_0` | 32 | 34 | two 16-lane signed byte blocks scaled by f16 `d` |
| `Q8_1` | 32 | 36 | same as `Q8_0` with the 36-byte layout |
| `Q2_K` | 256 | 84 | 16 sub-blocks of 16 values, 4-bit scale/min pairs |
| `Q3_K` | 256 | 110 | 16 sub-blocks of 16 signed 3-bit values, high-bit masks |
| `Q4_K` | 256 | 144 | 8 sub-blocks × 2 vectors, 6-bit packed scales/mins |
| `Q5_K` | 256 | 176 | 8 sub-blocks × 2 vectors, mask-driven high bits |
| `Q6_K` | 256 | 210 | 16 sub-blocks of 16 values from 4-bit low + 2-bit high planes |
| `Q8_K` | 256 | 292 | 16 vectors of 16 signed bytes, f32 block scale |
| `IQ4_NL` | 32 | 18 | 16-byte `pshufb` codebook, two 16-lane halves |
| `IQ4_XS` | 256 | 136 | 8 sub-blocks × 2 codebook vectors with 6-bit scales |
| `MXFP4` | 32 | 17 | E8M0 scale + 16-byte `pshufb` FP4 codebook, two halves |
| `NVFP4` | 64 | 36 | 4 sub-blocks of 16, E4M3 scales, unpacked 16-byte codebook lookup |
| `Q1_0` | 128 | 18 | 8 vectors of 16 sign lanes from 16-byte sign mask pairs |
| `Q2_0` | 64 | 18 | 4 vectors of 16 2-bit codes via `vpsrlvd` |
| `TQ2_0` | 256 | 66 | 16 vectors of 16 2-bit codes (2 chunks × 4 shifts × 2 halves) |
| `TQ1_0` | 256 | 54 | 240 values in 15 512-bit ternary vectors; 16-value scalar tail |
| `PTQ1_0` | 128 | 28 | 80 values in 5 512-bit ternary vectors, 40 in 256-bit, 8 scalar tail |
| `IQ2_XXS` | 256 | 66 | 16-value paired grids/signs × 16, grid+sign LUTs, 16 values/vector |
| `IQ2_XS` | 256 | 74 | same paired-grid layout with 9-bit grid indexes |
| `IQ2_S` | 256 | 82 | paired-grid layout with 10-bit indexes from qh bits |
| `IQ3_XXS` | 256 | 98 | paired 64-bit grids from two 4-byte table entries |
| `IQ3_S` | 256 | 110 | paired grids + sign byte table, 9-bit indexes |
| `IQ1_S` | 256 | 50 | paired signed grids + per-group `±0.125` delta |
| `IQ1_M` | 256 | 56 | paired signed grids + per-half delta mask, packed f16 scale |
| `F32` | 1 | 4 | 64 floats/loop via four `zmm` FMAs, scalar tail |
| `F16` | 1 | 2 | 64 values/loop via `vcvtph2ps` (16 at a time), scalar tail |
| `BF16` | 1 | 2 | 64 values/loop via `vpmovzxwd` + `vpslld 16`, scalar tail |
| `I8` | 1 | 1 | 64 values/loop via `vpmovsxbd`, scalar tail |
| `I16` | 1 | 2 | 64 values/loop via `vpmovsxwd`, scalar tail |
| `I32` | 1 | 4 | 64 values/loop via `vpmovsxdq`-free 16-lane loads + `vcvtdq2ps`, scalar tail |

`I64` and `F64` remain scalar (no dot kernel in either SIMD backend), as do legacy repacked types.

## Correctness

- **Dot kernels vs scalar:** every one of the 34 types is compared against the scalar
  dequantize+dot reference on encoded random vectors (relative tolerance `1e-4 * (1 + |ref|)`),
  all-zero rows, edge rows (`0x00/0xFF/0xA5/0x5A` fill, random payload, odd block counts), and
  zero-scale rows (`1e-6` tolerance), for both AVX2 and AVX-512 backends explicitly on this host.
  Element-wise types cover lengths `1, 3, 7, 8, 9, 16, 31, 32, 33, 63, 64, 65, 67, 129, 130, 131`
  plus the empty row.
- **Dequant kernels:** `Q4_0/Q5_0/Q8_0/Q4_K/Q6_K` are compared bit-for-bit
  (`f32::to_bits`) with the scalar row dequantizer for both backends, including 1/3-block rows.
- **Dispatch tests:** pure auto-priority/override parser tests; unsupported/invalid override
  fallback tests; an env test (serialized and restoring `LOKI_SIMD` and the cached backend on
  drop) verifies `scalar`, `avx2`, `avx512`, invalid values, and dispatch disable.
- **End-to-end greedy parity (CPU):** 32-token short prompt (`The capital of France is`) and
  48-token long prompt (`Explain in detail how quantized matrix multiplication kernels work on
  modern CPUs with SIMD.`) outputs were byte-identical across baseline master `8f69344`,
  same-binary `LOKI_SIMD=avx2`, and same-binary `LOKI_SIMD=avx512` on Qwen2.5-0.5B-Instruct
  Q4_K_M, Qwen3-0.6B Q4_K_M, and SmolLM2-135M-Instruct Q4_K_M (12/12 output files identical by
  SHA-256). Synthetic Q4_K MoE fixture 16-token greedy output was also byte-identical across
  baseline/AVX2/AVX-512.
- **GPU output:** dense Qwen2.5-0.5B `--device gpu --greedy --max-tokens 32` output is identical
  between baseline and the new binary; all GPU/paged GPU tests pass in the workspace runs.
- **Workspace tests:** `cargo test --workspace` passes with the default (AVX-512) backend, with
  `LOKI_SIMD=avx2`, and with `LOKI_SIMD=scalar`: **453 unit/integration tests + 2 `loki-io`
  doctests = 455 passing test cases**, 2 ignored helpers (engine synthetic MoE fixture writer and
  the new GGUF microbenchmark). Per crate: `loki-engine` 255 passed + 1 ignored, `loki-gguf`
  72 passed + 1 ignored, `loki-cli` 12, `loki-serve` 54, `loki-tokenizer` 7, `loki-registry` 4,
  `loki-io` 49, `loki` 0, plus 2 `loki-io` doctests.

## Benchmarks

Machine: AMD Ryzen 9 7950X (Zen 4, 16C/32T, AVX-512), Windows 11 x86_64 GNU, Rust 1.100.1,
release profile (`opt-level = 3`, thin LTO, codegen-units 1). Shared machine: background work
from other agents causes run-to-run variance; ranges/trial medians are reported. Baseline binary
is master `8f69344` (`loki_baseline_8f69344.exe`), built from the same profile. "AVX2" and
"AVX-512" are the same new binary with `LOKI_SIMD=avx2` / `LOKI_SIMD=avx512`.

### Microbenchmark: per-type dot throughput

Command (single-threaded, ~64 KiB row fitting L2, 5 timing rounds × 2000 dots, median per type;
GB/s = weight row bytes / time, `x` vector bytes not counted; max rel diff = |avx2 - avx512| /
(1 + |avx2|)):

```powershell
cargo test --release -p loki-gguf --lib -- --ignored --nocapture bench_dot_backends
```

| Type | Row bytes | AVX2 GB/s | AVX-512 GB/s | 512/2 | max rel diff |
|---|---:|---:|---:|---:|---:|
| q4_0 | 65520 | 4.85 | 8.74 | **1.80×** | 1.26e-6 |
| q4_1 | 65520 | 4.47 | 7.66 | **1.71×** | 0 |
| q5_0 | 65516 | 4.91 | 8.44 | **1.72×** | 5.66e-6 |
| q5_1 | 65520 | 4.54 | 8.02 | **1.77×** | 0 |
| q8_0 | 65518 | 11.29 | 19.55 | **1.73×** | 1.72e-6 |
| q8_1 | 65520 | 11.91 | 21.19 | **1.78×** | 1.72e-6 |
| q2_K | 65520 | 2.63 | 3.63 | **1.38×** | 5.51e-7 |
| q3_K | 65450 | 4.19 | 5.52 | **1.32×** | 1.05e-7 |
| q4_K | 65520 | 4.28 | 7.84 | **1.83×** | 1.02e-5 |
| q5_K | 65472 | 3.88 | 9.02 | **2.33×** | 1.35e-6 |
| q6_K | 65520 | 6.52 | 10.52 | **1.61×** | 1.47e-7 |
| q8_K | 65408 | 31.82 | 36.77 | 1.16× | 7.88e-7 |
| iq4_nl | 65520 | 4.80 | 8.70 | **1.81×** | 1.87e-6 |
| iq4_xs | 65416 | 6.62 | 9.46 | **1.43×** | 1.61e-6 |
| mxfp4 | 65535 | 7.09 | 8.08 | 1.14× | 4.00e-6 |
| nvfp4 | 65520 | 0.93 | 0.86 | 0.93× | 0 |
| q1_0 | 65520 | 2.48 | 3.53 | **1.42×** | 2.40e-7 |
| q2_0 | 65520 | 2.59 | 3.79 | **1.46×** | 1.17e-7 |
| tq2_0 | 65472 | 4.58 | 5.64 | **1.23×** | 3.46e-7 |
| tq1_0 | 65502 | 1.53 | 1.96 | **1.28×** | 0 |
| ptq1_0 | 65520 | 1.47 | 1.78 | **1.21×** | 7.20e-8 |
| iq2_xxs | 65472 | 2.06 | 1.99 | 0.97× | 3.40e-6 |
| iq2_xs | 65490 | 2.06 | 1.99 | 0.97× | 1.53e-6 |
| iq2_s | 65518 | 2.21 | 2.41 | 1.09× | 5.57e-7 |
| iq3_xxs | 65464 | 2.35 | 2.07 | 0.88× | 6.89e-7 |
| iq3_s | 65450 | 1.66 | 1.96 | **1.18×** | 2.06e-6 |
| iq1_s | 65500 | 1.69 | 1.70 | 1.00× | 7.26e-6 |
| iq1_m | 65520 | 1.17 | 1.06 | 0.91× | 6.44e-7 |
| f32 | 65536 | 80.13 | 81.37 | 1.02× | 2.53e-7 |
| f16 | 65536 | 54.63 | 54.07 | 0.99× | 2.09e-7 |
| bf16 | 65536 | 55.93 | 54.87 | 0.98× | 5.88e-7 |
| i8 | 65536 | 31.59 | 32.56 | 1.03× | 6.76e-7 |
| i16 | 65536 | 55.38 | 53.82 | 0.97× | 0 |
| i32 | 65536 | 83.69 | 81.04 | 0.97× | 4.22e-7 |

Quantized hot types gain strongly (Q4_K 1.83×, Q5_K 2.33×, Q8_0 1.73×, Q4_0 1.80×, Q6_K 1.61×,
IQ4_NL 1.81×, Q8_1 1.78×). The row is L2-resident in this microbenchmark; on memory-bound model
sizes the kernel is bandwidth-limited, hence smaller end-to-end gains. Slower/near-parity cases:
Zen 4 executes 512-bit ops as double-pumped 256-bit uops, so 256-bit elementwise `F32/F16/BF16/I16/I32`
kernels have no throughput advantage over AVX2, and some LUT/grid-heavy low-bit formats
(`NVFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_M`) are 3–12% slower with 512-bit widening/masking
than their 256-bit AVX2 counterparts. They remain on AVX-512 by default because the quantized
model types that dominate real checkpoints (`Q4_K/Q6_K/Q8_0`, etc.) are much faster; `LOKI_SIMD=avx2`
restores the faster path for these types if desired.

### Dense CPU decode: Qwen2.5-0.5B-Instruct Q4_K_M

Command:

```powershell
loki bench E:\loki\models\qwen2.5-0.5b-instruct-q4_k_m.gguf --device cpu --max-tokens 64 `
  --ctx-size 512 --runs 3 --json
```

Three alternating trials per configuration (each trial = one `--runs 3` invocation after a warm-up;
baseline and new binaries interleaved base/avx2/avx512 and avx512/avx2/base):

| Config | Decode trial-median tok/s | Trial range tok/s | Prompt (5 tok) trial-median ms |
|---|---:|---:|---:|
| Baseline `8f69344` | 89.02 | 83.77–90.18 | 52.6 |
| Same binary `LOKI_SIMD=avx2` | 84.22 | 65.38–87.51 | 57.4 |
| Same binary `LOKI_SIMD=avx512` | **103.36** | 80.21–105.64 | 44.4 |

AVX-512 is ~1.16× the baseline median in this noisy trial set (best trial 105.64 vs 90.18 baseline;
an earlier quieter two-round ABBA run measured baseline 83.69, AVX2 83.42, AVX-512 100.64 tok/s,
i.e. ~1.20× over both baseline and same-binary AVX2, and an isolated first run 108.9–109.9 vs
82.7–83.6 AVX2). No AVX-512-specific frequency regression was observed; the variance is
shared-machine background load, and baseline/AVX2 decode medians are within noise of each other.

### Synthetic CPU MoE fixture (Q4_K, explicitly synthetic only)

Fixture generated by:

```powershell
$env:LOKI_SYNTH_MOE_OUT="$env:TEMP\loki-synth-moe-q4k-bench-avx512.gguf"
cargo test --release -p loki-engine --lib write_synthetic_moe_bench_fixture -- --ignored --nocapture
```

Fixture: 4 layers, 8 experts top-2, `n_embd=256`, `n_ff_expert=768`, 147-token prompt, byte vocab,
Q4_K matrices (`write_synthetic_moe_bench_fixture`). Command:

```powershell
loki bench $env:TEMP\loki-synth-moe-q4k-bench-avx512.gguf --device cpu `
  --prompt "The capital of France is the city of Paris. It is the largest city in Europe and the second largest in the world, and it has many famous landmarks." `
  --max-tokens 64 --ctx-size 256 --runs 5 --json
```

Three alternating trials per configuration (each = `--runs 5`, after warm-up; median of 5 runs per
trial, then trial median):

| Config | Prompt 147 tok ms (trial median) | Trial range ms | Decode 64 tok ms (trial median) | Trial range ms | vs baseline |
|---|---:|---:|---:|---:|---:|
| Baseline `8f69344` | 48.514 | 44.503–48.939 | 28.265 | 27.962–29.035 | — |
| Same binary `LOKI_SIMD=avx2` | 46.672 | 46.306–46.713 | 28.023 | 27.752–28.539 | ~1.0× / ~1.0× |
| Same binary `LOKI_SIMD=avx512` | **38.643** | 37.709–40.134 | **24.388** | 23.925–25.330 | **1.26× prefill / 1.16× decode** (vs AVX2: 1.21× / 1.15×) |

The synthetic fixture's small matrices expose dispatch/pool overhead more than real large MoE
models, and these numbers are synthetic only (no real 35B-class MoE checkpoint exists on disk);
they should not be extrapolated to real-model MoE speedups. Earlier noisy runs on the shared
machine were broadly consistent (AVX-512 prefill 39.1–40.6 ms, decode 25.2–26.0 ms vs baseline
47.2–48.0 / 27.6–27.8 ms).

## Limitations / deferred work

- AVX-512 dequantize-row wideners cover the same five types as AVX2 (`Q4_0`, `Q5_0`, `Q8_0`,
  `Q4_K`, `Q6_K`); other types use the scalar dequantizer in the batched row-reuse path. Dot
  kernels cover all 34 SIMD-supported types.
- VNNI (`vpdpbusd`) and BF16 dot-product instructions are not used: activation vectors are f32 and
  quantized inputs are decoded on the fly, so fp32 FMA maintains the existing numeric contract and
  tolerance behavior. No FP8/FP4 arithmetic acceleration is claimed.
- On Zen 4 some elementwise and LUT/grid-bound low-bit types are equal or slightly slower than
  AVX2 (see table); `LOKI_SIMD=avx2` is available as an escape hatch. No large-scale real-model
  MoE benchmark is included (none available); dense real-model numbers above are Qwen2.5-0.5B
  Q4_K_M on a shared machine.
- The frequency/thermal impact was not instrumented with hardware counters; end-to-end dense CPU
  decode improved and no throttling regression was observed from wall-clock timings.
- Non-x86_64 targets remain scalar (same as AVX2); `LOKI_SIMD` is parsed once per process.
