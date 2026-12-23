# CPU AVX-512 Acceleration

Status: implemented on branch `feat/avx512` (pure Rust `core::arch::x86_64` intrinsics, no C/C++,
no FFI, no new crates), merged with master `e2231ba` (Phase 2B-2 GPU MoE fast path + docs).
Adds a runtime-dispatched AVX-512 backend ahead of the existing AVX2+FMA backend for all 34 GGML
types Loki supports on the CPU, plus AVX-512 dequantize-row wideners for the five types that
already had AVX2 wideners. The AVX2 and scalar paths are kept intact.

**MSRV:** workspace `rust-version = "1.89"` (root `Cargo.toml`). The x86_64 AVX-512 target
features, intrinsics, and `is_x86_feature_detected!("avx512*")` stabilized in Rust 1.89; Rust 1.85
cannot build the AVX-512 code. Packaging/CI uses stable Rust; an MSRV check with Rust 1.89 is
recommended when touching dependencies or SIMD code.

## Runtime dispatch and `LOKI_SIMD`

`loki_gguf::quant` exposes (also re-exported from the `loki_gguf` crate root):

```rust
pub enum SimdBackend { Scalar, Avx2, Avx512 }
pub fn simd_backend() -> SimdBackend;
pub fn simd_backend_for(ty: GgmlType) -> SimdBackend;
```

The dispatch mode is resolved lazily once per process and cached in an atomic:

1. **CPU capability detection** via `std::arch::is_x86_feature_detected!`:
   - `Avx512` requires `avx512f`, `avx512bw`, `avx512dq`, `avx512vl`, `avx2`, and `fma`.
   - `Avx2` requires `avx2` + `fma`; `F16` additionally requires `f16c` (unchanged from master).
   - Otherwise `Scalar` (portable fallback, also used on non-x86_64 targets).
2. **Optional override** `LOKI_SIMD` (trimmed, case-insensitive; read once at resolution):
   - `avx512` / `avx-512` / `avx512f` forces AVX-512 for **all 34** types when the CPU supports it.
   - `avx2` / `avx2+fma` selects AVX2+FMA when the CPU supports it (one binary can benchmark
     AVX2 vs AVX-512, e.g. `LOKI_SIMD=avx2`).
   - `scalar` / `none` / `off` / `0` forces the scalar fallback.
   - Invalid values or requests for an unsupported backend fall back to automatic selection
     (AVX-512 when supported, else AVX2+FMA, else scalar). An override can only downgrade, never
     enable an instruction set the CPU lacks.
   - Changing `LOKI_SIMD` after the first SIMD call has no effect (parsed once per process).
3. **Auto vs forced AVX-512:** automatic AVX-512 mode (CPU supports AVX-512 and `LOKI_SIMD` is
   unset/invalid) keeps AVX-512 for the hot quantized types (`Q4_K`, `Q6_K`, `Q8_0`, `Q5_K`,
   `Q4_0`, `IQ4_NL`, etc.) but dispatches types that measured equal or slower with 512-bit
   kernels on Zen 4 to AVX2+FMA instead: **`NVFP4`, `BF16`, `I16`, `I32`, `F16`**, and `IQ3_XXS`
   on CPUs without `avx512vbmi` (F16 only when F16C is available; otherwise it stays on
   AVX-512 `vcvtph2ps`). `LOKI_SIMD=avx512` bypasses this list and forces AVX-512 for every type;
   `simd_backend_for(ty)` reports the concrete per-type backend (or `Scalar` when no SIMD kernel
   applies). `simd_backend()` reports `Avx512` in both auto and forced AVX-512 modes.

Dispatch safety: every AVX-512 kernel is an `unsafe fn` with the full feature set
`#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]`; the f32 batch-dot
kernel in `forward.rs` (`dot_f32_row_avx512`) also enables that full set (even though it only
needs F+DQ) so the gate and attributes match. The only ways to reach AVX-512 kernels are
`try_dot`/`try_dequantize_row` on the resolved backend or the test-only explicit-backend helpers
(`try_dot_at`/`try_dequantize_row_at`), which re-check CPU support first. On CPUs without
AVX-512 the kernels are never called, so no AVX-512 instruction is executed. `forward.rs` selects
its batched f32 dot kernel through a pure `select_dot_f32_fn_for(SimdBackend)` helper driven by
`simd_backend()`, and `quant::dot_simd_supported` reflects the resolved per-type dispatch.

Files changed:

- `crates/loki-gguf/src/quant_simd_avx512.rs` (new): all AVX-512 dot and dequant kernels.
- `crates/loki-gguf/src/quant_simd.rs`: mode resolution/override parsing, per-type auto fallback,
  dispatch, retained AVX2 kernels, expanded tests + ignored microbenchmark.
- `crates/loki-gguf/src/quant.rs`: `SimdBackend`, `simd_backend()`, `simd_backend_for()`, docs.
- `crates/loki-gguf/src/lib.rs`: module wiring and re-exports.
- `crates/loki-gguf/tests/simd_env.rs` (new): subprocess-isolated `LOKI_SIMD` env tests.
- `crates/loki-engine/src/forward.rs`: `dot_f32_row_avx512` for the dense batched prefill
  dequantize-once path, pure backend selector, AVX-512 parity/selector tests.
- `Cargo.toml`, `docs/PACKAGING.md`, `README.md`, `docs/PORTING.md`, `docs/ROADMAP_MODELS.md`:
  MSRV 1.89 and AVX-512 documentation/benchmarks.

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
  then masked 16-lane AVX-512 remainder vectors (`_mm512_maskz_loadu_epi32/ps`,
  `_mm256_maskz_loadu_epi16`, `_mm_maskz_loadu_epi8`) cover the 1..63 tail with no scalar loop
  (so e.g. `n = 48` uses three masked/all-lane vector chunks instead of falling back to scalar).
- **Dequantize-row kernels:** `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K` are implemented with 512-bit
  wideners and use separate multiply/subtract operations (no FMA contraction) so every element is
  bit-identical to the scalar dequantizer, matching the existing AVX2 guarantee. Used by the dense
  batched prefill / speculative row-reuse path via `dequantize_row_simd`.

VBMI is used by the fast `IQ3_XXS` kernel when the CPU has it; VNNI, BF16-dot and GFNI are not
used, and none of them is required; keeping the required feature set to
`avx512f+bw+dq+vl (+avx2+fma)` makes the backend available on all AVX-512 server/desktop CPUs since
Skylake-X/Zen 4 while preserving fp32 accumulation semantics.

## Coverage: all 34 supported types

`auto` is the per-type backend chosen by automatic AVX-512 mode on an AVX-512+F16C CPU
(`LOKI_SIMD=avx512` forces `avx512` for every row; `LOKI_SIMD=avx2` forces `avx2`).

| Type | Values/block | Bytes/block | Auto | AVX-512 kernel strategy |
|---|---:|---:|---|---|
| `Q4_0` | 32 | 18 | avx512 | two 16-lane nibble vectors, offset-8, alternating accumulator pairs |
| `Q4_1` | 32 | 20 | avx512 | two 16-lane nibble vectors, `q*d + m` |
| `Q5_0` | 32 | 22 | avx512 | nibble vectors + `__mmask16` high-bit injection, `-16` |
| `Q5_1` | 32 | 24 | avx512 | nibble vectors + `__mmask16` high-bit injection, `q*d + m` |
| `Q8_0` | 32 | 34 | avx512 | two 16-lane signed byte blocks scaled by f16 `d` |
| `Q8_1` | 32 | 36 | avx512 | same as `Q8_0` with the 36-byte layout |
| `Q2_K` | 256 | 84 | avx512 | 16 sub-blocks of 16 values, 4-bit scale/min pairs |
| `Q3_K` | 256 | 110 | avx512 | 16 sub-blocks of 16 signed 3-bit values, high-bit masks |
| `Q4_K` | 256 | 144 | avx512 | 8 sub-blocks × 2 vectors, 6-bit packed scales/mins |
| `Q5_K` | 256 | 176 | avx512 | 8 sub-blocks × 2 vectors, mask-driven high bits |
| `Q6_K` | 256 | 210 | avx512 | 16 sub-blocks of 16 values from 4-bit low + 2-bit high planes |
| `Q8_K` | 256 | 292 | avx512 | 16 vectors of 16 signed bytes, f32 block scale |
| `IQ4_NL` | 32 | 18 | avx512 | 16-byte `pshufb` codebook, two 16-lane halves |
| `IQ4_XS` | 256 | 136 | avx512 | 8 sub-blocks × 2 codebook vectors with 6-bit scales |
| `MXFP4` | 32 | 17 | avx512 | E8M0 scale + 16-byte `pshufb` FP4 codebook, two halves |
| `NVFP4` | 64 | 36 | **avx2** | 4 sub-blocks of 16, E4M3 scales, unpacked 16-byte codebook lookup |
| `Q1_0` | 128 | 18 | avx512 | 8 vectors of 16 sign lanes from 16-byte sign mask pairs |
| `Q2_0` | 64 | 18 | avx512 | 4 vectors of 16 2-bit codes via `vpsrlvd` |
| `TQ2_0` | 256 | 66 | avx512 | 16 vectors of 16 2-bit codes (2 chunks × 4 shifts × 2 halves) |
| `TQ1_0` | 256 | 54 | avx512 | 240 values in 15 512-bit ternary vectors; 16-value scalar tail |
| `PTQ1_0` | 128 | 28 | avx512 | 80 values in 5 512-bit ternary vectors, 40 in 256-bit, 8 scalar tail |
| `IQ2_XXS` | 256 | 66 | avx512 | 16-value paired grids/signs × 16, grid+sign LUTs, 16 values/vector |
| `IQ2_XS` | 256 | 74 | avx512 | same paired-grid layout with 9-bit grid indexes |
| `IQ2_S` | 256 | 82 | avx512 | paired-grid layout with 10-bit indexes from qh bits |
| `IQ3_XXS` | 256 | 98 | avx512 with VBMI, else **avx2** | paired 64-bit grids from two 4-byte table entries |
| `IQ3_S` | 256 | 110 | avx512 | paired grids + sign byte table, 9-bit indexes |
| `IQ1_S` | 256 | 50 | avx512 | paired signed grids + per-group `±0.125` delta |
| `IQ1_M` | 256 | 56 | avx512 | paired signed grids + per-half delta mask, packed f16 scale |
| `F32` | 1 | 4 | avx512 | 64 floats/loop via four `zmm` FMAs + masked 16-lane remainder |
| `F16` | 1 | 2 | **avx2** (non-F16C host: avx512) | 64 values/loop via `vcvtph2ps` (16 at a time) + masked remainder |
| `BF16` | 1 | 2 | **avx2** | 64 values/loop via `vpmovzxwd` + `vpslld 16` + masked remainder |
| `I8` | 1 | 1 | avx512 | 64 values/loop via `vpmovsxbd` + masked remainder |
| `I16` | 1 | 2 | **avx2** | 64 values/loop via `vpmovsxwd` + masked remainder |
| `I32` | 1 | 4 | **avx2** | 64 values/loop via 16-lane loads + `vcvtdq2ps` + masked remainder |

`I64` and `F64` remain scalar (no dot kernel in either SIMD backend), as do legacy repacked types.
Dequantize-row AVX-512 kernels cover `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K` (all bit-exact).

## Correctness

- **Dot kernels vs scalar:** every one of the 34 types is compared against the scalar
  dequantize+dot reference on encoded random vectors (relative tolerance `1e-4 * (1 + |ref|)`),
  all-zero rows, edge rows (`0x00/0xFF/0xA5/0x5A` fill, random payload, odd block counts), and
  zero-scale rows (`1e-6` tolerance), for both AVX2 and AVX-512 backends explicitly on this host.
  `MXFP4` has no zero E8M0 scale (byte 0 = `2^-128`), so its edge case asserts the tiny non-zero
  smallest-scale result matches scalar within `1e-3` relative instead of claiming a zero scale;
  `NVFP4` and the other formats exercise true zero scales.
- **Element-wise types:** lengths `1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 80,
  131` plus `67, 129, 130` and the empty row, covering the masked 16-lane remainder paths.
- **F16/BF16 special values:** `±0`, an f16 subnormal (`2^-20`), `±inf`, and `NaN` at positions
  across the main/remainder chunks (`n = 17, 48, 63, 65`) are compared with scalar semantics
  (NaN classified with `is_nan`; infinity sign exact; finite within tolerance).
- **Dequant kernels:** `Q4_0/Q5_0/Q8_0/Q4_K/Q6_K` are compared bit-for-bit
  (`f32::to_bits`) with the scalar row dequantizer for both backends, with 1-block and 3-block
  rows for every type (including `Q4_K`/`Q6_K`), plus active-backend `try_dequantize_row` and
  public `dequantize_row_simd` parity checks.
- **Dispatch tests:** pure auto-priority/override parser tests; auto-vs-forced per-type fallback
  tests over all 34 types; unsupported/invalid override fallback tests. Environment override is
  tested in the dedicated integration test binary `crates/loki-gguf/tests/simd_env.rs`, which
  spawns fresh child processes with `LOKI_SIMD` unset/`not-a-backend`/`avx512`/`avx2`/`scalar`
  (no parallel unit test mutates process-global env or resets cached state).
- **End-to-end greedy parity (CPU):** 32-token short prompt (`The capital of France is`) and
  48-token long prompt (`Explain in detail how quantized matrix multiplication kernels work on
  modern CPUs with SIMD.`) outputs were byte-identical across baseline master `8f69344`, default
  auto mode, `LOKI_SIMD=avx2`, and `LOKI_SIMD=avx512` on Qwen2.5-0.5B-Instruct Q4_K_M, Qwen3-0.6B
  Q4_K_M, and SmolLM2-135M-Instruct Q4_K_M (12/12 prompt/model combinations, all four configs
  identical by SHA-256). Synthetic Q4_K MoE fixture 16-token greedy output was also byte-identical
  across all four configs.
- **GPU output:** dense Qwen2.5-0.5B `--device gpu --greedy --max-tokens 32` output is identical
  between baseline and the new binary; all GPU/paged GPU tests pass in the workspace runs with
  the RTX 4080 present.
- **Workspace tests (after merging master `e2231ba`):** `cargo test --workspace` passes with
  default auto mode, `LOKI_SIMD=avx2`, and `LOKI_SIMD=scalar`: **475 unit/integration tests +
  2 `loki-io` doctests = 477 passing test cases**, 2 ignored helpers (engine synthetic MoE
  fixture writer and the GGUF microbenchmark). Per crate: `loki-engine` 273 passed + 1 ignored,
  `loki-gguf` 74 unit passed + 1 ignored + 1 integration (`simd_env`) = 75 passed + 1 ignored,
  `loki-cli` 13, `loki-serve` 54, `loki-tokenizer` 7, `loki-registry` 4, `loki-io` 49, `loki` 0,
  plus 2 `loki-io` doctests.

## Benchmarks

Machine: AMD Ryzen 9 7950X (Zen 4, 16C/32T, AVX-512), Windows 11 x86_64 GNU, Rust 1.100.1,
release profile (`opt-level = 3`, thin LTO, codegen-units 1). Shared machine: background work
from other agents causes run-to-run variance; trial results/ranges are reported. Baseline binary
is master `8f69344` (`loki_baseline_8f69344.exe`), built from the same profile. "auto", "avx2",
and "avx512" are the same new binary with `LOKI_SIMD` unset/`avx2`/`avx512`.

### Microbenchmark: per-type dot throughput

Command (single-threaded; working set `row + 4*n <= 256 KiB` so both operands stay L2-resident;
5 timing rounds × 2000 dots, median per type; **GB/s = combined `row + 4*n` bytes read / time**,
not weight bytes alone, and max rel diff = `|avx2 - avx512| / (1 + |avx2|)`):

```powershell
cargo test --release -p loki-gguf --lib -- --ignored --nocapture bench_dot_backends
```

| Type | row KiB | x KiB | total KiB | auto | avx2 GB/s | avx512 GB/s | 512/2 | max rel diff |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| q4_0 | 31.6 | 224.4 | 255.9 | avx512 | 39.09 | 70.77 | **1.81×** | 1.37e-7 |
| q4_1 | 34.6 | 221.4 | 256.0 | avx512 | 32.97 | 56.46 | **1.71×** | 3.76e-7 |
| q5_0 | 37.5 | 218.4 | 255.9 | avx512 | 33.21 | 57.09 | **1.72×** | 1.11e-5 |
| q5_1 | 40.4 | 215.5 | 255.9 | avx512 | 28.88 | 50.58 | **1.75×** | 9.75e-7 |
| q8_0 | 53.7 | 202.2 | 256.0 | avx512 | 53.46 | 94.33 | **1.76×** | 1.72e-6 |
| q8_1 | 56.2 | 199.8 | 255.9 | avx512 | 48.89 | 96.18 | **1.97×** | 2.10e-6 |
| q2_K | 19.4 | 236.0 | 255.4 | avx512 | 35.24 | 47.93 | **1.36×** | 1.96e-6 |
| q3_K | 24.8 | 231.0 | 255.8 | avx512 | 41.83 | 58.45 | **1.40×** | 1.38e-7 |
| q4_K | 31.5 | 224.0 | 255.5 | avx512 | 34.72 | 65.13 | **1.88×** | 1.31e-6 |
| q5_K | 37.5 | 218.0 | 255.5 | avx512 | 26.44 | 61.57 | **2.33×** | 1.17e-6 |
| q6_K | 43.5 | 212.0 | 255.5 | avx512 | 38.24 | 62.82 | **1.64×** | 1.16e-6 |
| q8_K | 56.7 | 199.0 | 255.7 | avx512 | 143.14 | 159.26 | 1.11× | 1.24e-6 |
| iq4_nl | 31.6 | 224.4 | 255.9 | avx512 | 38.87 | 70.03 | **1.80×** | 5.35e-7 |
| iq4_xs | 29.9 | 225.0 | 254.9 | avx512 | 56.42 | 81.56 | **1.45×** | 9.90e-7 |
| mxfp4 | 30.0 | 225.9 | 255.9 | avx512 | 59.92 | 70.33 | 1.17× | 6.70e-7 |
| nvfp4 | 31.5 | 224.2 | 255.8 | **avx2** | 7.44 | 7.07 | 0.95× | 6.57e-7 |
| q1_0 | 8.7 | 247.0 | 255.7 | avx512 | 77.49 | 108.55 | **1.40×** | 2.12e-7 |
| q2_0 | 16.8 | 239.0 | 255.8 | avx512 | 39.55 | 59.85 | **1.51×** | 9.59e-8 |
| tq2_0 | 15.5 | 240.0 | 255.5 | avx512 | 80.55 | 97.60 | **1.21×** | 3.29e-7 |
| tq1_0 | 12.8 | 243.0 | 255.8 | avx512 | 31.60 | 40.67 | **1.29×** | 0 |
| ptq1_0 | 13.3 | 242.5 | 255.8 | avx512 | 29.10 | 35.43 | **1.22×** | 1.34e-7 |
| iq2_xxs | 15.5 | 240.0 | 255.5 | **avx2** | 35.22 | 33.27 | 0.94× | 6.84e-7 |
| iq2_xs | 17.2 | 238.0 | 255.2 | **avx2** | 31.20 | 29.58 | 0.95× | 9.21e-8 |
| iq2_s | 19.0 | 237.0 | 256.0 | avx512 | 30.22 | 32.29 | 1.07× | 1.01e-6 |
| iq3_xxs | 22.3 | 233.0 | 255.3 | **avx2** | 27.08 | 22.98 | 0.85× | 2.67e-6 |
| iq3_s | 24.8 | 231.0 | 255.8 | avx512 | 17.52 | 20.14 | **1.15×** | 6.44e-7 |
| iq1_s | 11.9 | 244.0 | 255.9 | avx512 | 36.78 | 36.79 | 1.00× | 3.05e-7 |
| iq1_m | 13.2 | 242.0 | 255.2 | **avx2** | 22.80 | 20.26 | 0.89× | 1.81e-6 |
| f32 | 128.0 | 128.0 | 256.0 | avx512 | 160.90 | 166.04 | 1.03× | 3.20e-7 |
| f16 | 85.3 | 170.7 | 256.0 | **avx2** | 165.81 | 166.00 | 1.00× | 5.25e-7 |
| bf16 | 85.3 | 170.7 | 256.0 | **avx2** | 166.55 | 166.30 | 1.00× | 1.05e-6 |
| i8 | 51.2 | 204.8 | 256.0 | avx512 | 153.98 | 166.17 | 1.08× | 1.13e-6 |
| i16 | 85.3 | 170.7 | 256.0 | **avx2** | 164.96 | 165.93 | 1.01× | 4.87e-7 |
| i32 | 128.0 | 128.0 | 256.0 | **avx2** | 167.72 | 166.31 | 0.99× | 2.64e-5 |

Quantized hot types gain strongly (Q4_K 1.88×, Q5_K 2.33×, Q8_0 1.76×, Q4_0 1.81×, Q6_K 1.64×,
IQ4_NL 1.80×, Q8_1 1.97×). Counting the measured ratios: **27 of 34 types are ≥1.00× and 7 are
below 1.00×** — `nvfp4` 0.95×, `iq2_xxs` 0.94×, `iq2_xs` 0.95×, `iq3_xxs` 0.85×, `iq1_m` 0.89×,
`bf16` 0.998×, and `i32` 0.99×; `iq1_s`, `f16`, and `i16` are effectively neutral (1.00–1.01×),
while `f32` is 1.03× and `i8` 1.08× in this L2-resident combined-byte measurement. Zen 4 executes
512-bit ops as double-pumped 256-bit uops, so element-wise kernels and LUT/grid-heavy low-bit
formats do not gain from 512-bit width; automatic mode therefore routes the nine listed types to
AVX2+FMA (their AVX2 benchmark columns are what auto uses), while `LOKI_SIMD=avx512` forces the
512-bit kernels for all 34.

### Microbenchmark: dequantize-row wideners

Same command / working-set budget; GB/s = combined `row + 4*out` bytes/s; bit-exact = AVX2 output
bits equal AVX-512 output bits (both match scalar exactly):

| Type | row KiB | out KiB | AVX2 GB/s | AVX-512 GB/s | 512/2 | bit-exact |
|---|---:|---:|---:|---:|---:|---|
| q4_0 | 31.6 | 224.4 | 48.88 | 73.68 | **1.51×** | yes |
| q5_0 | 37.5 | 218.4 | 28.85 | 66.70 | **2.31×** | yes |
| q8_0 | 53.7 | 202.2 | 71.29 | 106.57 | **1.49×** | yes |
| q4_K | 31.5 | 224.0 | 36.56 | 62.26 | **1.70×** | yes |
| q6_K | 43.5 | 212.0 | 40.24 | 63.97 | **1.59×** | yes |

### Dense CPU decode: Qwen2.5-0.5B-Instruct Q4_K_M

Command:

```powershell
loki bench E:\loki\models\qwen2.5-0.5b-instruct-q4_k_m.gguf --device cpu --max-tokens 64 `
  --ctx-size 512 --runs 3 --json
```

Two alternating trials per configuration (each = one `--runs 3` invocation after a warm-up;
order base/auto/avx2/avx512 then avx512/avx2/auto/base; values are trial medians and their mean):

| Config | Decode trial medians tok/s | Decode mean tok/s | Prompt (5 tok) medians ms |
|---|---:|---:|---:|
| Baseline `8f69344` | 85.31, 88.64 | 86.97 | 59.7, 56.8 |
| New auto (AVX-512 per type) | 110.27, 104.05 | **107.16** | 42.9, 49.4 |
| New `LOKI_SIMD=avx2` | 85.24, 86.53 | 85.88 | 58.8, 55.0 |
| New `LOKI_SIMD=avx512` forced | 108.43, 103.85 | 106.14 | 41.0, 47.1 |

Auto mode is **1.23×** the baseline and **1.25×** same-binary AVX2; forced AVX-512 is 1.22×
baseline and 1.24× AVX2 (Qwen2.5 Q4_K_M uses Q4_K/Q6_K, so auto and forced AVX-512 both use
512-bit kernels throughout). Prompt times improve ~20% (5-token prompt, dominated by the output
head). No AVX-512-specific frequency regression was observed; baseline and AVX2 are within noise.

### Synthetic CPU MoE fixture (Q4_K, explicitly synthetic only)

Fixture regenerated by the doc command in `docs/MOE_CPU.md`:

```powershell
$env:LOKI_SYNTH_MOE_OUT="$env:TEMP\loki-synth-moe-q4k-bench-avx512.gguf"
cargo test --release -p loki-engine --lib write_synthetic_moe_bench_fixture -- --ignored --nocapture
```

Fixture: 4 layers, 8 experts top-2, `n_embd=256`, `n_ff_expert=768`, 147-token prompt, byte vocab,
Q4_K matrices. Command:

```powershell
loki bench $env:TEMP\loki-synth-moe-q4k-bench-avx512.gguf --device cpu `
  --prompt "The capital of France is the city of Paris. It is the largest city in Europe and the second largest in the world, and it has many famous landmarks." `
  --max-tokens 64 --ctx-size 256 --runs 5 --json
```

Two alternating trials per configuration (each = `--runs 5` after warm-up; median of 5 runs per
trial, then mean of the two trial medians):

| Config | Prompt 147 tok ms (trials → mean) | Decode 64 tok ms (trials → mean) | vs baseline |
|---|---:|---:|---:|
| Baseline `8f69344` | 48.020, 48.268 → 48.144 | 28.034, 28.245 → 28.139 | — |
| New auto (AVX-512 per type) | 41.151, 41.446 → **41.298** | 25.461, 24.121 → **24.791** | **1.17× / 1.14×** |
| New `LOKI_SIMD=avx2` | 48.884, 50.961 → 49.922 | 28.647, 28.696 → 28.671 | 0.96× / 0.98× |
| New `LOKI_SIMD=avx512` forced | 39.621, 40.840 → **40.230** | 24.897, 25.016 → **24.957** | **1.20× / 1.13×** |

vs same-binary AVX2: auto 1.21× prefill / 1.16× decode; forced AVX-512 1.24× / 1.15×. The fixture
uses only Q4_K, so auto and forced AVX-512 are effectively the same within noise. These numbers are
synthetic only (no real 35B-class MoE checkpoint exists on disk); the tiny matrices expose
dispatch/pool overhead more than real large MoE models and should not be extrapolated.

## F32 batch-dot qualification

`dot_f32_row_avx512` is selected for the dense batched prefill dequantize-once path when the
resolved backend is AVX-512 (auto or forced). On Zen 4 the standalone F32 dot microbenchmark is
essentially at parity (1.03× vs AVX2 in the combined-byte table above), so **no isolated prefill
speedup is claimed from the f32 kernel itself**; the measured batched-prefill benefit comes from
the AVX-512 dequantize-row wideners (1.49–2.31× microbench) that prepare rows for that dot. The
kernel carries the full `avx512f/bw/dq/vl+avx2/fma` target-feature set to match the dispatch gate.

## Limitations / deferred work

- AVX-512 dequantize-row wideners cover the same five types as AVX2 (`Q4_0`, `Q5_0`, `Q8_0`,
  `Q4_K`, `Q6_K`); other types use the scalar dequantizer in the batched row-reuse path. Dot
  kernels cover all 34 SIMD-supported types (28 block-quantized + 6 element-wise).
- VNNI (`vpdpbusd`) and BF16 dot-product instructions are not used: activation vectors are f32 and
  quantized inputs are decoded on the fly, so fp32 FMA maintains the existing numeric contract and
  tolerance behavior. No FP8/FP4 arithmetic acceleration is claimed.
- The microbench above predates the current `IQ1_M`, `IQ2_XXS`, `IQ2_XS` and `IQ3_XXS` kernels, which
  automatic mode now runs with AVX-512 (`IQ3_XXS` only with VBMI).
- Seven types measured below 1.00× in that microbench (`NVFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`,
  `IQ1_M`, `BF16`, `I32`); `IQ1_S`/`F16` are neutral at 1.00× and `I16` 1.01×. Automatic mode
  routes the remaining neutral/slower types (`NVFP4`, `F16`, `BF16`, `I16`, `I32`) to AVX2 for per-type best performance; `LOKI_SIMD=avx512` forces AVX-512
  for all 34 (useful for benchmarking/tests), and `LOKI_SIMD=avx2` downgrades everything.
- No real large-model MoE checkpoint is available; MoE numbers are synthetic only. Dense
  real-model numbers are Qwen2.5-0.5B Q4_K_M on a shared machine with trial ranges reported.
- The frequency/thermal impact was not instrumented with hardware counters; end-to-end dense CPU
  decode improved and no throttling regression was observed from wall-clock timings.
- Non-x86_64 targets remain scalar (same as AVX2); `LOKI_SIMD` is parsed once per process.
- MSRV is Rust 1.89+ (stable toolchains recommended); Rust 1.89 MSRV check is recommended when
  touching dependencies or SIMD code.
