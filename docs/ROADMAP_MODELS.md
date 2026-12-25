# Planned Model Targets (remember for later)

User note (recorded): the following models are being downloaded in the background or already
downloaded; the goal is to **highly optimize them on the Loki stack** (pure-Rust CPU + wgpu GPU,
MoE hybrid GPU/expert cache tiering, paged KV disk tier, quantized ggml formats) once the files
are available. This file is a reminder/roadmap note — no work started until the actual model
files/format/architectures are inspected.

**All target models are MoE-based** (mixture-of-experts — sparse expert FFN, likely with shared
experts/MLA or GQA attention; verify per-file metadata). Implication: the critical path for
these models is full **MoE support in Loki**, especially GPU MoE + expert cache tiering (host
RAM + `loki-io` disk tier). Phase 1 GPU MoE, Phase 2A raw expert storage, and grouped/batched CPU
MoE are merged at `9bc5e3f`; real target checkpoints are still not downloaded or benchmarked.

**Update - Phase 1 merged at `9bc5e3f` (from `40ccd0c`; see `docs/MOE_GPU.md`):** GPU MoE execution
for `qwen3moe`/`mixtral` plus a host-authoritative LRU GPU expert cache (`--moe-expert-cache-mib`,
sharded pool, wave pinning, pack-from-mmap on misses, `/props` `moe_cache`), verified bit-exactly
on synthetic tiny MoE fixtures for f16/f32/q8_0 GPU formats (F32/Q8_0/Q4_K sources), f16/int8 KV,
solo decode, chunked batch prefill, speculative verify rows, hybrid suffix, multi-slot + prompt
cache/snapshot. Still deferred for real targets after Phase 2A below: raw WGSL expert kernels for
other GGML types, device-side routing/resident fast path, prefetch/prediction, disk expert tier,
real-model CPU MoE benchmarks, and real-arch adapters (shared experts, sigmoid/group routing, MLA,
dense lead layers, per-layer expert widths). MoE + paged KV is rejected in Phase 1/2A. The model
files are still not downloaded, so format/arch inspection remains the first step below.
Attention/KV, tokenizer and quant-type support for each specific arch follow once the real files
are inspected.

**Update - CPU MoE optimizations merged at `9bc5e3f` (from `b8ab804`; see
`docs/MOE_CPU.md`):** CPU MoE (the semantic oracle/fallback) now batches `prefill_batch`,
`verify_batch` and `forward_prefix_hidden_batch` in 32-token chunks with exact per-row batched
projections, shared `plan_layer_routes`, grouped-by-expert FFN in two fused row-parallel phases
(gate+up+SiLU, down) and ranked top-k combine order; single-token decode fuses gate+up+SiLU/down
across all routed experts with reusable scratch. Bit-exact (`f32::to_bits`) vs the historical
per-token path on synthetic fixtures across `qwen3moe`/`mixtral`, F32/Q8_0/Q4_K sources, f16/int8
KV, chunks/tails, speculative verify, prompt cache and snapshots. Synthetic Q4_K MoE fixture
(4 layers, 8 experts top-2, 256/768, 147-token prompt): prefill 165.30 -> 45.34 ms (3.65x), decode
74.39 -> 27.66 ms (2.69x), 16 greedy tokens identical; dense Qwen2.5-0.5B CPU/GPU outputs unchanged
(CPU decode within noise). Still deferred: real 35B-class checkpoints/benchmarks, real-arch
adapters, exact multi-token quant row-reuse for MoE prefill, raw K-quant WGSL GPU expert kernels
for types beyond Phase 2A below, device-side routing, disk expert tier.

**Update - CPU AVX-512 acceleration on `feat/avx512` (see `docs/CPU_AVX512.md`):** runtime-dispatched
AVX-512/AVX2+FMA kernels (AVX-512 requires `avx512f`/`avx512bw`/`avx512dq`/`avx512vl` + AVX2/FMA,
`LOKI_SIMD=avx512|avx2|scalar` override; MSRV Rust 1.89+) cover all 34 SIMD GGML types (28
block-quantized + 6 element-wise). Auto AVX-512 mode keeps 512-bit kernels for hot types but routes
9 measured neutral/slower types (`NVFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_M`, `F16`, `BF16`,
`I16`, `I32`) to AVX2; `LOKI_SIMD=avx512` forces all 34 onto AVX-512 (`simd_backend_for(ty)` reports
the choice). Bit-exact AVX-512 dequant wideners for Q4_0/Q5_0/Q8_0/Q4_K/Q6_K are 1.49-2.31x faster;
an AVX-512 f32 batch-dot variant is at near parity on Zen 4 (no standalone prefill gain claimed).
Per-type dot microbench (working set row+x <=256 KiB, combined row+4*n bytes/s): Q4_K 1.88x,
Q5_K 2.33x, Q6_K 1.64x, Q8_0 1.76x, Q4_0 1.81x, IQ4_NL 1.80x; 27 of 34 types >=1.00x and 7 below
1.00x (nvfp4 0.95x, iq2_xxs 0.94x, iq2_xs 0.95x, iq3_xxs 0.85x, iq1_m 0.89x, bf16 0.998x, i32
0.99x). Dense Qwen2.5-0.5B Q4_K_M CPU decode (two alternating trials, trial-mean): baseline 86.97
tok/s vs auto **107.16 tok/s** (1.23x) and forced avx512 106.14 (1.22x); avx2 85.88. Synthetic Q4_K
MoE fixture (147/64 tokens, synthetic only): baseline 48.14/28.14 ms vs auto **41.30/24.79 ms**
(1.17x prefill / 1.14x decode) and forced avx512 40.23/24.96 ms. Greedy CPU outputs byte-identical
across baseline/auto/avx2/avx512 on Qwen2.5-0.5B, Qwen3-0.6B, SmolLM2-135M and the synthetic MoE
fixture; GPU output unchanged; full workspace passes under default auto, `LOKI_SIMD=avx2`, and
`LOKI_SIMD=scalar` with env override isolated in a subprocess test (475 unit/integration + 2
doctests = 477 passing, 2 ignored helpers). Deferred: VNNI/BF16 dot kernels, AVX-512 dequant
wideners beyond the 5 types, per-type env overrides (auto handles the 9 slower/neutral types),
real large-model MoE benchmarks, ARM NEON.

**Update - native Windows I/O / paged KV container (`feat/paged-native-io`, audited revision; see
`docs/NATIVE_IO.md` and `docs/PAGED_KV.md`):** `KvContainer` (paged KV disk
tier) chooses its engine via `LOKI_KV_PAGE_IO=auto` default: 4 KiB pages keep the single-block
`IoLink`/`IoBatch` worker pipeline (restoring 4 KiB read/write throughput), 16/64 KiB pages use
one multi-block `OverlappedFile` request per logical page (all pages of a chunk submitted together,
up to 512 blocks = 2 MiB; exact-page `AlignedBuffer`s moved/restored, missing/wrong-size completions
replaced and reported), Windows IOCP with synchronous fallback (`LOKI_KV_PAGE_IO=iolink|iocp|
overlapped|sync|sync_fallback`; invalid values rejected). `KvPagingStats.io_engine` (`serde(default)`)
exposes `iolink`/`iocp`/`sync-multiblock` (`block` test seam) in `/props`; unchanged `.meta`/
`LOKI_KEEP_KV_PAGES`/failure semantics; multi-block `BlockBackend` test seam. Benchmark (`paged_io_bench`,
Auto policy) Gen5 `C:`: 4 KiB read/write 957/1,136 MiB/s (IoLink restored vs 523/178 multi-block-only),
16 KiB read 943 -> 2,042 MiB/s (2.2x) but write regresses 1,236 -> 819 MiB/s (1.5x; force `iolink`),
64 KiB read 1,050 -> 5,624 MiB/s (5.4x), write 1,356 -> 3,446 MiB/s (2.5x); Gen4 `E:` 64 KiB read
653 -> 2,936 MiB/s (4.5x), write 1,427 -> 3,433 MiB/s (2.4x). Live Qwen2.5-0.5B RTX 4080 parity:
byte-identical 32-token output vs baseline for 4 KiB resident/64 KiB streamed/16 KiB/4 KiB/
`sync_fallback`/`iolink`, 4 KiB streamed (128 tokens) identical, `/props io_engine` observed
`iolink`/`iocp`/`sync-multiblock`, invalid env rejected; prior streamed 64-token bench median
93.9 -> 119.8 tok/s (10.65 -> 8.35 ms/token), 6-slot eviction server outputs/`kv_paging` counters
identical, snapshot/auto-persist restart parity unchanged. Full workspace at that merge:
**520 unit/integration tests + 2 doctests (2 ignored helpers)** pass, including 29 `kv_page` tests (5 new audit tests:
36/68 KiB non-divisor-K all-engine round-trips, `io_engine` stats/serde, missing/wrong-size
completion replacement, scratch repair, two-dirty-victim partial write-back failure/retry), 9 paged
GPU tests with zero skips on the RTX 4080 (clean skip messages under `LOKI_GPU_ADAPTER=__no_such_adapter__`),
and 74 `loki-io` tests. No MoE fast-path/AVX/par or autosave files were touched.
**Update - Phase 2A raw GGML expert storage merged at `9bc5e3f` (see
`docs/MOE_GPU.md`):** `--moe-expert-format auto|raw|f16|f32|q8_0` selects raw GGML expert pool slots
(`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0`; gate/up same type, down any supported raw type,
e.g. Q4_K_M gate/up `Q4_K` + down `Q6_K`) copied verbatim from the GGUF mmap and decoded by
`moe_raw_*` WGSL `gate_up`/`down` kernels. Planner/cache budgets use raw slot bytes (planner
e=ffe=256 mixed Q4_K/Q6_K fixture: 128000 B vs 393216 B packed f16, 3.07x smaller; multi-block
e=512/ffe=768 fixture: 765952 B vs 2359296 B, 3.08x; Q4_K 3.56x, Q6_K 2.44x, Q8_0 1.85x, Q4_0
3.43x, Q5_0 2.82x at multi-block/padded-row fixture dims); labels/breakdown and `/props`
`moe_cache` (`storage`, `expert_format`, `gate_type`, `down_type`, `slot_bytes`) report the mode;
0-GPU-layer Auto plans carry no raw storage. `auto` falls back to packed `--gpu-weights` for
unsupported/misaligned/mixed-layout experts; explicit `raw` errors clearly. Verified on synthetic
fixtures (the six raw types then supported + mixed Q4_K/Q6_K with multi-block and padded rows: bit-exact cache
invariance full vs tiny/topk, batch prefill/verify with f16/int8 KV + CPU verify-row/chunked
parity, forced multi-wave and `[2,2,1]` multi-shard, int8 KV snapshot, hybrid suffix, real
raw-copy-failure poison/fail-stop (hit-only waves leave the copy hook armed), Q6_K negative scales
and handcrafted edge blocks vs `quant.rs` dequant (measured prefill 0.000882-0.002981, decode
max 0.001209-0.005166; bounds 8e-3/1.5e-2; argmax 7/7, floor >=6/7), non-finite-rejecting
parity diffs, multi-slot interleaved decode/sibling poison, tightened CPU parity; engine
Auto raw vs explicit packed labels/stats; serve `/props` raw stats). Still deferred:
raw kernels for remaining GGML types (legacy repacked SIMD-layout variants Q4_0_4_4/Q4_0_4_8/Q4_0_8_8, IQ4_NL_4_4/IQ4_NL_4_8/IQ4_NL_8_8 and non-quant float/int; 28 raw types are implemented per the updates below), real model downloads/benchmarks,
device-side routing/resident fast path, expert prefetch/disk tier, real-arch adapters (shared
experts, sigmoid/group routing, MLA, dense lead layers, per-layer expert widths). MoE + paged KV
remains rejected.

**Update - Low-bit raw GGML experts implemented (see `docs/MOE_GPU.md` Low-bit section):** nine
new raw expert types - `Q2_K`, `Q3_K`, `MXFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ4_XS`, `IQ1_S`,
`IQ1_M` - added to `RawQuantType`, `ExpertSlotLayout`/`copy_expert_raw`, planner/stats labels and
dedicated WGSL raw modules with both host-path `gate_up`/`down` and Phase 2B-2
`gate_up_dev`/`down_dev` entries. IQ2/IQ1 grid/sign tables are uploaded once per GPU MoE context
to a read-only storage buffer at binding 6 (extended to 8,480 u32 words = 33,920 B by the
batch-2 IQ3 grids; 7,712 words = 30,848 B at that point); the planner accounts
`MOE_RAW_TABLES_BYTES` once in shared aux bytes; all math is f32 and exact to `quant.rs`.
Explicit-raw errors build their supported-types list from `RawQuantType::ALL`. Synthetic fixtures
(`TinyMoeSpec` encoders + fast deterministic IQ fixture encoder + handcrafted edge blocks) cover
all raw cases via legacy and fast paths (RAW_CASES is now 52 after the batch-2 audit and batch-3 fixtures), f16/int8 KV, multiwave/multishard,
batch/verify, hybrid suffix/snapshot/poison; Q2_K/Q3_K/IQ4_XS fixtures use reduced expert weight
scale 0.5. Slot savings vs f16 at e=512/ffe=768: Q2_K 6.10x, Q3_K 4.65x, IQ2_XXS 7.73x, IQ2_XS
6.90x, IQ2_S 6.23x, IQ4_XS 3.76x, IQ1_S 10.19x, IQ1_M 9.14x; MXFP4 3.69x at e=ffe=96 (4.25
bits/value vs Q4_K 4.5); mixed Q8_0/MXFP4 2.22x. CPU parity measured new types prefill
0.0011-0.0024 / decode 0.0021-0.0037 (bounds unchanged 1e-2/1.5e-2; greedy 6/6; >4x decode
headroom); handcrafted edge blocks (including MXFP4 E8M0 edge bytes 0/1/2/127/128/254/255 +
zero/0xFF nibbles and IQ2 scale nibbles 0/15) prefill 0.0009-0.0022 / decode max 0.0010-0.0066
(argmax 7/7); fast all-storage sweep (24 cases at that point, 41 after batch-2, 58 after batch-3) x f16/int8 worst
4.334e-4; hybrid suffix Auto vs Off
all nine new types <=1e-4 + int8 snapshot bit-exact + poison fail-stop (IQ2_XXS/IQ1_M). CPU-only
tests add the IQ table layout/WGSL-constant check, exhaustive `RawQuantType::ALL`/name/mapping
completeness, Auto/Raw resolution for all supported types (now 28), explicit-raw error text names, handcrafted
`quant.rs` dequant finiteness/edge checks, and IQ fixture scale-nibble coverage. Full workspace at final
verification (low-bit batch): RTX 4080 zero skips; `LOKI_GPU_ADAPTER=__no_such_adapter__` emits
82 skip lines with all tests passing, including the 6 new CPU-only low-bit tests (workspace
totals are consolidated under the batch-2 update below). Deferred at that point (before batch-2
and batch-3 below): remaining GGML types (the nine batch-2 and four batch-3 types, legacy
repacked layout variants and non-quant float/int), real low-bit checkpoint benchmarks and
low-bit synthetic decode/prefill bench presets.

**Update - Batch-2 raw GGML experts implemented (24 raw types total at that point; 28 after batch-3; see `docs/MOE_GPU.md` Batch-2
section):** adds `Q4_1`, `Q5_1`, `Q8_1`, `Q8_K`, `Q2_0`, `Q1_0`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S` to
`RawQuantType::ALL` (now 24), layout/copy/auto-resolution/planner labels, nine new 4-entry-point
WGSL modules, and IQ3 grid tables appended to the binding-6 buffer (8,480 words = 33,920 B;
IQ3XXS at 7712..7968, IQ3S at 7968..8480). `RAW_CASES` 22 -> 39 (24 solo types + 2 odd-block
3-block Q2_0/Q1_0 solo fixtures + 13 mixed pairs incl. `Q4_1/Q5_1`, `Q8_K/IQ4_NL`, `Q2_0/Q1_0`,
`IQ3_XXS/IQ3_S` plus odd-block 3-block and 1-block Q2_0/Q1_0 mixed fixtures), fast storage sweep
24 -> 41 cases (adds the same 4 odd-block Q2_0/Q1_0 fixtures),
hybrid/snapshot/poison loop extended to all 18 low-bit + batch-2 types. Conditioned fixtures
`Q8_K`/`Q2_0`/`Q1_0` (and mixed pairs containing them) use expert weight scale 0.5. Slot savings
vs f16 at e=512/ffe=768: Q4_1 3.20x, Q5_1 2.67x, Q8_1 1.78x, Q8_K 1.75x, Q2_0 7.11x, Q1_0
14.22x, IQ4_NL 3.56x, IQ3_XXS 5.21x, IQ3_S 4.65x; 32-block types at e=96/ffe=96: Q4_1 3.20x,
Q5_1 2.67x, Q8_1 1.78x, IQ4_NL 3.43x (54 B -> 14 words), mixed Q4_1/Q5_1 3.00x. Measured CPU
parity prefill 0.00095-0.00309 / decode 0.00096-0.00452 including odd-block padded-row fixtures
(bounds unchanged 1e-2/1.5e-2; greedy 6/6); handcrafted edge blocks (negative f16/f32 `d` blocks,
IQ3 end-of-table probes 255/511/256, odd-block rows) prefill 0.00090-0.00232 / decode max
0.00085-0.00351 (argmax 7/7); fast sweep worst 4.334e-4 unchanged. CPU-only tests add batch-2
handcrafted finiteness/exact-value checks (including negative-scale and IQ3 boundary probes) and
extend the IQ table layout/WGSL-constant, slot padding, raw copy, ALL/name/mapping,
Auto/Raw resolution (all 24 + error names) and fast IQ fixture nibble tests. Final workspace at
batch-2 merge (with background autosave): **565 unit/integration tests + 2 `loki-io` doctests =
567 passing test cases, 2 ignored helpers** (engine 336 passed + 1 ignored; GGUF 75 passed + 1
ignored microbenchmark; CLI 13; tokenizer 7; registry 4; server 56; loki-io 74); RTX 4080 zero
skips; `LOKI_GPU_ADAPTER=__no_such_adapter__` emits 82 skip lines at that point with all tests
passing, including the 2 new CPU-only batch-2 tests. (After Phase 2C-2 Scope A + batch-3 merge +
batch-3 follow-ups: 592 + 2 doctests = 594, engine 363 passed + 1 ignored, 95 skip lines - see the
Phase 2C-1/2C-2 and batch-3 updates below.) Deferred at that point: remaining GGML types
(TQ1_0/TQ2_0/PTQ1_0/NVFP4 were implemented by the batch-3 update below, leaving only legacy
repacked layout variants and non-quant float/int), real batch-2 checkpoint benchmarks.

**Update - Batch-3 final standard raw GGML experts implemented (28 raw types total; see
`docs/MOE_GPU.md` Batch-3 section):** adds the last four standard GGML expert types - `TQ1_0`
(256 values / 54 B, base-3 trits), `TQ2_0` (256 / 66 B, 2-bit planes), `NVFP4` (64 / 36 B,
UE4M3 sub-block scales + E2M1 values) and `PTQ1_0` (128 / 28 B, base-3 trits) - to
`RawQuantType::ALL` (now 28), layout/copy/auto-resolution/planner labels, and four new
4-entry-point WGSL modules (`moe_raw_{tq1_0,tq2_0,nvfp4,ptq1_0}.wgsl`). No binding-6 table
entries are needed (trits are computed arithmetically via pow3/trit_value; NVFP4 embeds the
16-entry E2M1 table + UE4M3 math), so the shared table buffer stays 8,480 u32 words = 33,920 B
and the `>= 6` storage buffers/stage requirement is unchanged. `RAW_CASES` 39 -> 52 (adds four
solo types at e=512/ffe=768, three mixed pairs `TQ1_0/PTQ1_0`, `NVFP4/TQ2_0`, `PTQ1_0/NVFP4`,
and six odd-block fixtures: TQ1_0/TQ2_0 3-block 768 rows, TQ1_0/TQ2_0 1-block 256 rows, PTQ1_0
1-block 128, NVFP4 3-block 192 and mixed NVFP4/PTQ1_0 192/128), fast storage sweep 41 -> 58 cases,
hybrid/snapshot/poison loop extended to all 22 low-bit + batch-2 + batch-3 types (nine low-bit +
nine batch-2 + four batch-3; NVFP4 added to
the int8 snapshot representatives). All shared batch-3 fixtures use expert weight scale 0.5; a
follow-up full-scale (`expert_value_scale = 1.0`) solo parity test covers the four solo types
(below). Slot bytes
vs f16 at e=512/ffe=768: TQ1_0 249,856 B (9.44x), TQ2_0 305,152 B (7.73x), NVFP4 663,552 B
(3.56x), PTQ1_0 258,048 B (9.14x); mixed 9.37x/4.33x/6.00x; odd-block fixtures 3.56x-9.37x
(rows pad 54->56 B / 66->68 B for 1 block and 162->164 B / 198->200 B for 3 blocks; NVFP4 36 B
and PTQ1_0 28 B are 4-aligned). Measured CPU solo parity prefill 0.00137-0.00397 / decode
0.00163-0.00535 (greedy 6/6); handcrafted edge blocks (all-zero/all-ones trits, TQ2 0xE4 planes,
NVFP4 10-phase edge set incl. sparse 0x38 (0.5) and mixed [0x80,0x81,0x7F,0xFF] nonzero phases
plus all 16 E2M1 codes, negative f16 d, exact value checks) prefill 0.00122-0.00366 / decode max
0.00159-0.00488 (NVFP4 re-run 0.001796/0.002923; argmax 7/7); fast sweep worst 4.3344498e-4
unchanged, re-verified after low-risk WGSL tail/LUT simplifications (NVFP4 `var<private>`
`KVALUES_FP4` LUT, TQ1_0 tail pow3 hoist/`select`, PTQ1_0 tail constant `select` chain; decode
remains correctness-first per-element f32, throughput unmeasured/no perf claim). Full-scale
(scale 1.0) fixed-token solo check (prompt [6,12,18,24,30,36], decode [42,48,54,0,6,12]; avoids
the default-token PTQ1_0 near-tie outlier ~0.155): TQ1_0 0.0038888454/0.0049403906; TQ2_0
0.0038895607/0.0049397945; NVFP4 0.00376077/0.0057020187; PTQ1_0 0.0034253597/0.004953146;
argmax 7/7 everywhere. CPU-only tests add the batch-3 handcrafted finiteness/exact-value tests
(independent E4M3 anchors + base-3 packing identity + nonzero sparse NVFP4 edge phases), a
shader wiring/constant test (4 entry points, no binding-6/table offsets, exact block strides),
and a follow-up full-scale RTX GPU solo parity test; they also extend exhaustive ALL/name/mapping
(28), Auto/Raw resolution all 28 + error names, 1/2/3-block padding/slot math, unaligned width
rejection, raw copy exact rows/padding, and planner labels. Workspace at batch-3 merge:
**568 unit/integration tests + 2 `loki-io` doctests = 570 passing test cases, 2 ignored helpers**
(engine 339 passed + 1 ignored; GGUF 75 passed + 1 ignored microbenchmark; CLI 13; tokenizer 7;
registry 4; server 56; loki-io 74); RTX 4080 zero skips; `LOKI_GPU_ADAPTER=__no_such_adapter__`
emits 82 skip lines with all tests passing, including the 3 new CPU-only batch-3 tests. Current
after Phase 2C-2 Scope A: **592 + 2 = 594, engine 363 passed + 1 ignored, 95 skip lines**.
Remaining unsupported GGML types are only the legacy
repacked SIMD-layout variants (`Q4_0_4_4`/`Q4_0_4_8`/`Q4_0_8_8`, `IQ4_NL_4_4`/`IQ4_NL_4_8`/
`IQ4_NL_8_8`) and non-quant float/int types; real checkpoints and real-model benchmarks remain
unavailable (all evidence synthetic).

**Update - Phase 2B-2 implemented (see `docs/MOE_GPU.md` Phase 2B-2 section):** layer-aligned
complete-cache plan (global slot==key, no eviction) with legacy equal-split fallback;
`moe_route.wgsl` device routing (host-identical non-finite/tie semantics, 4-section route buffer)
and `gate_up_dev`/`down_dev` kernels for all 28 raw + 3 packed storage families; `--moe-fast-path auto|off` single-encoder/submit resident solo decode and batch
prefill/verify fast path (hybrid suffix included), `fast_*` counters and `/props.moe_fast_path`;
planner accounts for 4-section route + fast uniform params. Audit fixes: H1 shared-memory
barrier/distinct per-stage arrays in `moe_route.wgsl`, `pair < p.cap` write guard + fail-safe
dimension clamps, unified `fast_plan_eligible`/`moe_fast_dims_ok` readiness gate (unsupported
dims never fast-ready), lowercase `MoeFastPath` serde, concrete fallback mapping assertions, and
exact batch/prefill/verify/decode fast-counter assertions plus route boundary/stress, ready
transition/rewind, full-GPU forward_from_hidden+poison, and Auto prompt-cache/snapshot/speculative
coverage. Fast vs legacy logits measured within 4.334e-4 worst across all 58 storage cases x
f16/int8 KV (route weights 2.98e-8 edge / 5.96e-8 stress; GPU exp/sum order differs; fast-vs-fast
bit-exact across shard layouts);
synthetic bench auto vs off recorded in `docs/MOE_GPU.md`; 2C-1 layer-pinned partial fast path
was subsequently implemented (see next update); remaining 2C: MoE MD batching, LFU/prefetch/disk
tier, fast-path grouping (2C-2b; the 2C-2 Scope A host-routed multi-row kernels were subsequently
implemented).

**Update - Phase 2C-1 implemented (layer-pinned partial fast path; see
`docs/MOE_PHASE2C_DESIGN.md` and `docs/MOE_GPU.md` Phase 2C-1 section):** `MoeCachePlan`
`pinned_layers`/`pinned_slots` + deterministic prefix `P = min((wanted-1)/E, gpu_layers-1,
MAX_MOE_SHARDS*(cap/E))` (also applied when the complete keyspace fails layer alignment but
`cap >= E`, e.g. 17 aligned shards > 16), block-mapped static slots (global slot may differ from
key), pinned slots never free-list/LRU/evicted, `preload_pinned()` + eager `GpuMoe::new` preload
(no new buffers/VRAM), `pinned_ready`/`fast_prefix_layers`, `legacy_wave_cap()` capped to `D`
(D=1 safe), `forward_moe_mixed`/`moe_batch_mixed` dispatch (no WGSL/pipeline/param/planner-math/
raw changes), optional `MoeCacheStats.pinned_layers`/`pinned_slots` (`/props`), `MoePerfStats`
preload observability (`preload_ns`/`preload_slots`/`preload_bytes`, serde-defaulted, in
`/props.moe_perf`), `preload` failure aborts naming source layer/expert, `--moe-fast-path off`
disables pinning/preload, `moe_cache_bench` phase `2C-1` + pinned/preload fields. Tests: 16 new
(8 CPU `moe_cache` plan/property/complete-unaligned/edge/preload/slot-not-key/LRU-oracle/wave-cap/
serde; 7 RTX GPU `tests_pinned` packed f16 + raw Q4_K/Q6_K/Q8_0/IQ2_S/Q6_K solo counters/parity,
chunked prefill+verify f16/int8 KV with strict D=1 wave-cap deltas, hybrid suffix + forced
multishard vs single-shard same-P/D bit-exact, poison/int8 snapshot/two concurrent slots vs
reference/Off same budget, forced cap=10 slot!=key execution, eager preload failure naming
layer/expert, mid-call legacy-suffix failure/poison preserving pinned blocks; 1 RTX engine
3-layer 1-MiB fixture `P=2,D=5` Auto vs Off tokens/stats/preload-stats/prompt-cache/snapshot),
plus planner partial bound and serve `/props` pinned/preload assertions inside existing tests.
Measured synthetic solo mixed vs Off diffs 2.4e-7..1.2e-5 (bound 2e-3 + argmax equal); multishard
vs single-shard partial bit-exact; mid bench Auto vs Off tokens identical, prefill 30.70 vs 39.02
ms (50% cache) / 36.80 vs 39.86 ms (25%), decode wall 83.88 vs 85.05 ms / 98.52 vs 100.62 ms, pure
decode 303.4 vs 325.0 / 256.3 vs 263.2 tok/s (honest remaining-legacy dynamic-slot tradeoff;
synthetic only; benchmark numbers unchanged by the audit fixes, bench JSON now also reports
startup preload stats). Final merged workspace: **592 unit/integration tests + 2 `loki-io` doctests = 594
passing test cases, 2 ignored helpers** (engine 363 passed + 1 ignored; GGUF 75 passed + 1 ignored
microbenchmark; CLI 13; tokenizer 7; registry 4; server 56; loki-io 74); RTX 4080 zero skips;
`LOKI_GPU_ADAPTER=__no_such_adapter__` emits 95 skip lines with all tests passing; dense/paged
regression (release `loki.exe` Qwen2.5-0.5B GPU f16 32-token SHA-256
`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`, paged smoke byte-identical
to dense) passes. Remaining deferred after Phase 2C-2 Scope A (below): 2C-2b fast-path grouping,
2C-3 MoE MD batching, LFU/prefetch/disk tier, remaining GGML types (legacy repacked layout
variants + non-quant float/int), real-model benchmarks/arch adapters.

**Update - Phase 2C-2 Scope A implemented (multi-row weight reuse for host-routed batch; see
`docs/MOE_PHASE2C_DESIGN.md` §12 and `docs/MOE_GPU.md` Phase 2C-2 section):** `ROW_TILE = 4`
host `MOE_ROW_TILE`; `gate_up_rows`/`down_rows` appended to the 6 packed and all 28 raw shaders
(raw helpers use `PairRows4`/`SumRows4`, scalar row bases, and pre-decoded 8-entry weight arrays
with per-row dot loops for bit-exactness under Naga 0.20/driver FP contraction on the tested
RTX 4080 Vulkan adapter; rows-on/rows-off tests are the per-platform oracle and other WGSL
backends/drivers may differ by a few ULP); `run_moe_ffn`
dispatches rows entries with `z = ceil(pair_len/4)` for legacy host-routed batch groups with
`pair_len > 1`, writing at original grouped pair indices (combine/weights/`pair_of` untouched);
`MoePipelines` adds the two rows pipelines and `GpuMoe::new` shares one ShaderModule per unique
source (1-2 module compiles per context); no new GPU buffers/params/bind layouts/planner math/
flags; solo decode, `moe_batch_fast`, and the pinned fast prefix of `moe_batch_mixed` keep
single-row paths while mixed-call legacy suffix layers use rows/count `batch_*`; CPU-hybrid
GPU-suffix runner (`forward_from_hidden`, no batch runner), dense and paged paths unchanged.
`MoePerfStats` adds serde-defaulted `batch_pair_groups`/`batch_pairs`/`batch_weight_passes`
(per submitted batch wave; rows-off equality; solo decode, `moe_batch_fast`, and pinned mixed
fast prefix contribute 0; mixed legacy suffix layers and `Off` count normally; CPU-hybrid
suffix runner contributes 0; `/props.moe_perf`, bench JSON/label reports per-run medians with
min/max range fields/agreement check and phase `2C-2`). 7 new engine tests (3 CPU: tile ceiling/shader presence, route tile math
including 4 synthetic cases, perf counters/serde defaults; 4 RTX GPU: packed f16/f32/q8 + raw
Q4_K/Q6_K, Q8_0, Q1_0, IQ2_S + batch-3 NVFP4/TQ1_0/PTQ1_0 rows-on vs `TestMoeMultiRowOff`
bit-exact on the tested RTX 4080 Vulkan adapter + exact counters + solo decode 0 +
uploads==misses; all 52 RAW_CASES f16 + 6 int8 bit-exact on the tested adapter; partial-pinned
Auto `L=3,E=8,P=2,D=2`/Off fallback/complete-cache Auto fast batch `batch_*=0`; chunked 32+8/forced multishard+wave cap 2/int8 snapshot restore/injected pre-submit
poison single- and two-wave counter semantics/hybrid solo), plus extended `moe_perf` test and
updated batch-3 shader-wiring expectations (6 entries, 4 block-stride sites). Workspace final:
**592 unit/integration + 2 `loki-io` doctests = 594 passing, 2 ignored helpers**; engine 363
passed + 1 ignored; RTX 4080 zero skips; no-adapter 95 skip lines (91 + 4 new GPU tests; 3 new
CPU tests pass without adapter); dense/paged regression SHA-256 `0668393e...` and paged 16-token
smoke (158 B) identical to dense. Synthetic bench (baseline rows-off vs new rows-on, tokens and
cache stats identical): `batch_pairs/batch_weight_passes` ~2.94-2.96x (mid raw/f16 prefill/decode
auto 50/25 and off) and 2.87-2.91x (tiny); complete-cache Auto prefill (`tiny`, prompt 128)
reports `batch_* = 0/0/0` with fast counters 20/80/20; end-to-end wall/prompt medians show no
consistent gain (within ±3-8% noise; legacy path dominated by router sync/encode and partial-cache
pack/upload) - weight-pass reduction is legacy-batch-layer-only and synthetic-only, no real-model
claim. Remaining deferred: 2C-2b fast-path device grouping/dedupe, 2C-3 MoE MD batching,
LFU/prefetch/disk tier, real-model benchmarks/arch adapters.

**Update - Phase 2B-1 implemented (with audit follow-ups; see `docs/MOE_GPU.md` Phase 2B-1
section):** added lock-free `MoePerfStats` counters
(router syncs, FFN/wave submits, copy-only `upload_submits`, upload-ring misses/fallbacks/
inflight reuses/stalls/stall-ns, reserved `fast_*` fields) with `LOKI_MOE_PROFILE`-gated
host-stage timers exposed via `Engine::moe_perf_stats()` and `/props.moe_perf`; pool-only
expert-cache reserve with separately budgeted mapped upload ring (`min(pool_slots,8)` slots,
included in planner/breakdown/labels/stats/benchmark accounting); synthetic deterministic
`qwen3moe` fixtures (`tiny` 4x16 top-2 e256/ffe512 ~255 KB/slot 64 keys ~15.6 MiB, `mid` 8x32
top-4 e1024/ffe512 ~1.02 MB/slot 256 keys ~249 MiB, optional `large` with RAM warning; v2
fingerprinted filenames) + `examples/moe_cache_bench.rs` (`fixtures` feature); rewrote the six
original `moe_raw_*.wgsl` kernels (now twenty-eight with the low-bit, batch-2 and batch-3 types) to 8 rows x 32 lanes x 8
values/workgroup with shared 8-row tree
reduction and `row_grid(rows.div_ceil(8))` raw dispatch (packed kernels untouched; CPU<->GPU
parity re-measured within existing bounds, cache invariance bit-exact); added the persistent
mapped upload ring (`Mapped/Idle/InFlight(copy SubmissionIndex)` states, copies submitted in a
dedicated copy-only submission before compute, `LOKI_MOE_UPLOAD_RING=0`/oversized-wave fallback,
poison/panic fail-stop cleanup). RTX 4080 synthetic results (synthetic-only, no real-model
claims): mid raw 64-token prefill 32.50 -> 25.68 -> 24.21 ms across historical old-kernels
+fallback -> historical new-kernels+fallback -> current ring S2'; mid partial-cache decode
3.656 -> 3.479 -> 2.866 ms/tok at 50% and 4.515 -> 4.762 -> 3.669 ms/tok at 25% (current ring
18.7%/22.0% faster than same-binary fallback, upload host stage 11.18 -> 7.56 and 19.59 ->
10.45 ms/run); small-cache mid (1/2/3 pool slots, ring depth 1/2/3) ring 5.609/4.931/4.878 vs
fallback 5.162/5.190/5.140 ms/tok with 16/188/166 real stalls (honest 1-slot ring regression);
fully resident decode within ±5% noise / small gains (mid raw 2.176 -> 2.095 -> 2.025 ms/tok)
because host router readback sync and dense attention dominate; multi-slot mid e2e 341 -> 388 ->
377 tok/s at 1 slot, 465 -> 522 -> 522 at 4 slots, with pure decode (`completion/sum(slot
decode_ms)`) reported separately. 2B-2 device routing/resident fast path, 2C-1 layer-pinned
partial fast path, and 2C-2 Scope A legacy host-routed multi-row batch kernels are covered by the
updates above; remaining 2C items: 2C-2b fast-path grouping, 2C-3 MoE MD/coordinator batching,
LFU/prefetch/disk expert tier, real-model benchmarks/arch adapters. The `qwen3moe`/`mixtral`
host-routed path is otherwise unchanged.

## Target list

| Model | Status | Notes |
|---|---|---|
| **DeepSeek-V4.1-Flash-1214** | **CPU and wgpu hybrid GPU backends implemented (`deepseek_v41`)** | Two legacy v3 containers: main text+DSpark (138 GiB) + Engram table companion (103 GiB). Zero-copy synthetic virtual GGUF (1037 consumed bindings -> 1039 tensors, 0 B materialized, 299 vision bindings open apart for image input); strict canonical geometry/schedule/Engram-prime validation; per-token identity-reset mHC 4-stream Sinkhorn blocks; sparse compressed attention (ratio 1/2 compressors, shared KV sources, FP8 window KV, FP4 compressed/index keys), two-level indexer + candidate blocks + top-512, attention sinks, grouped FP8 output projection; 384-expert top-6 + shared MoE (sqrt-softplus, clamps, scale 1.5); Engram layers 1/14 with validated hash constants and exact-budget hot-row raw cache (default 2048 MiB budget; FIFO, clamped rows/u32; ambiguity/digest-enforcing companion resolution, `--no-engram` skips it); shared multi-regex DeepSeek tokenizer and chat/tokenizer goldens (thinking/non-thinking/reasoning effort/tools/DSML/multi-turn); method-callback `.items()` without template rewrite; chat-gated `ThinkParser` initial reasoning; f32 latent slot state (~61.3 MiB at 8192). CPU path unchanged: inspect ~0.39 s warm / engram ~0.15 s (table+hot-profile validated), info ~0.55 s, tokenize France exact, greedy `The capital of France is` -> ` Paris. The capital` (4 tokens; warm ~0.63 tok/s decode, ~0.3 tok/s prefill via mmap demand paging), thinking chat -> reasoning `"The user asks"` prefix. Explicit wgpu hybrid GPU runner (`--device gpu|auto`, `--gpu-layers all|auto`; CPU remains for `--device cpu`/`--gpu-layers 0`) executes the full 40-layer text forward (dense raw/F32 GEMVs, mHC, norms/RoPE, FP8/FP4 quant-dequant, compressors, indexer scoring, sparse attention with sinks, raw IQ1_M/IQ2_XXS/IQ2_XS routed-expert kernels with clamps, shared expert, Engram projection/gate, output head) with host Engram table gather, host router/indexer selection readbacks, host expert LRU/mmap staging (RAM-aware default min(57,344 MiB, physical RAM/2), 8,192 MiB fallback, `--host-expert-cache-mib`/`--expert-cache-mib`, `--vram-budget-mib`), 6.16 GiB dense weights in VRAM and `ModelInfo.deepseek_v41_gpu` layout; synthetic kernel/fixture parity (measured <=6.1e-5, test bound <1e-4; tiny <1e-6) and real greedy `[11111, 16]` -> `" Paris."` / pinned 4-token `[11111, 16, 455, 6102]` -> `" Paris. The capital"`; measured real GPU load 4.2-7.6 s, warm host-cache 2.66-3.72 tok/s prompt / 3.49-4.77 tok/s reported decode (~0.28-0.38 s per forward), cold 0.48-0.80 / 1.68-1.75 tok/s reported (~0.76-0.80 s per forward) vs CPU ~0.63 tok/s decode (honest hybrid, below the 5-11 tok/s target). DSpark execution, partial layer offload, speculative, paged KV, snapshots, int8 KV, persistent caches, batched prefill, VRAM expert LRU/prefetch overlap and `loki convert` remain deferred (rejected/recorded cleanly). Full NLL/perplexity parity sweep not run; near-tie divergence accepted. See `docs/DEEPSEEK_V41_CPU.md` and `docs/DEEPSEEK_V41_GPU.md`. |
| **MiMo-V2.6-Flash** | **CPU + GPU/hybrid backend implemented (`mimo2`)** | CPU: 32-key metadata (22 `mimo2.*` + 8 tokenizer + general; optional add_bos/eos default false) + derived 508-tensor inventory/byte-range validation (51 blocks = 48 text + 3 validated non-executed NextN; 9 full-attention + 39 main sliding-window layers; 4/8 KV heads; fused QKV `[Q|K|V]`; partial 64-dim RoPE theta 1e7/1e4; attention sinks; value scale 0.707; dense block 0 + 47 MoE blocks, 256 experts top-8 sigmoid+bias, no shared expert), f32 full KV + 129-row sliding rings (`swa_prev=128` previous tokens + query), `qwen2` tokenizer and minijinja chat with Python-compatible `tojson`. Tiny fp32 golden parity max abs 2.38e-7; quantized Q8_0/Q3_K/Q4_K/Q5_K vs F32 twin max diff 0 + independent f64 expert-slicing reference across all four experts; chat/tokenizer goldens (France 19 / no-think 21 / tools 92 / history 36 ids) pass; header-only real test (`GgufFile::open_header_only`) verified on the real checkpoint header (raw 22-key values incl. GGUF eps 1e-6/theta 1e7 vs older published 1e-5/5e6, 508-tensor directory with Q8_0 119/F32 248/Q3_K 94/Q4_K 45/Q5_K 2, real tokenizer/chat goldens, deferred-option rejection). Complete-file `Engine::load` + 8-token greedy France check verified on the complete 151,608,437,152-byte file: token `[59604]`, text `"Paris"`, finish `Stop`, first-token logprob -0.000557; release CLI `inspect --json`/`info --device cpu`/`tokenize "Paris"` -> `[59604]`/`run --messages ... --no-thinking --greedy --max-tokens 1 --raw` -> `Paris` (21-token prompt prefill 136.9 s cold disk; single cold correctness run, no steady-state CPU throughput claim). GPU/hybrid implemented (wgpu/WGSL dense/attention/RoPE/KV/head + raw Q3_K/Q4_K/Q5_K expert kernels, sharded VRAM LRU expert cache + parallel host mmap staging, full 48-layer GPU and prefix-hybrid CPU tail): synthetic parity 2.68e-7/4.47e-8, real single-token GPU-vs-CPU cosine 0.9999999995 (max diff 7.95e-4), greedy France `Paris` on full GPU/auto/hybrid-47; measured RTX 4080 load 3.3-9.5 s, 21-token prompt prefill 15.5-19.8 s warm (33-44 s first-touch), decode ~1.0 tok/s CLI (`--ignore-eos --max-tokens 5`) / 0.55-0.95 s per warm token loop vs CPU 136.9 s cold prefill / ~0.2 tok/s. NextN/MTP execution, speculative, paged KV, snapshots, int8 KV, packed expert formats, vision/audio and HF/SafeTensors conversion deferred (rejected cleanly). See `docs/MIMO2_CPU.md` and `docs/MIMO2_GPU.md`. |
| **MiniMax-M3.1-Flash** | **CPU text backend implemented (`minimaxm31_sakura`)** | 5-shard Q3_K_M GGUF (1188 tensors, 203.53 GB payload; F32 595/Q3_K 355/Q4_K 232/Q5_K 5/Q6_K 1), 60 layers of MSA sparse indexed attention (4-head indexer, 128-token blocks, top-16 blocks total including 1 forced local block), 3 dense SwiGLU-OAI + 57 MoE layers (128 experts top-4 sigmoid routing with selection bias, normalized unbiased weights x2, shared expert), f16 K/V + f32 indexer state (153,600 B/token), shared raw-expert LRU cache (default 32 GiB, bit-exact), `minimax-m2` pre-tokenizer + NFC, MiniMax template/thinking/XML tool-call support; tiny fixture parity max abs 7.02e-4 vs PyTorch. DSpark draft, vision `mmproj`, GPU/hybrid, paged/int8 KV, snapshots/speculation and >32K contexts deferred and rejected. See `docs/MINIMAX_M3_CPU.md`. |
| **GLM-5.3-Flash** | **CPU + wgpu hybrid GPU backend implemented (`glm5-next`)** | Split GGUF loading, 41-key geometry + 12-key tokenizer validation (text-only 45-block conversions with `nextn_predict_layers = 0` accepted), exact 1,412-tensor inventory (1,383 without block 45 NextN/MTP, which is validated but skipped), 34 KDA + 11 NoPE MLA/DSA indexer layers, 4-stream mHC, 3 dense + 42 MoE blocks (288 top-8 + shared, clamped SwiGLU), `glm4` pre-tokenizer, native chat rendering, `f32` recurrent/latent state reported as `f32` KV. Structural real-model checks, a reference tiny-model logits oracle, op goldens, independent real-weight layer parity (pinned fixture; max abs <= 8.6e-6, top-20 head ids identical) and a strengthened real forward smoke (verified greedy token ids/top-k) are in `docs/GLM5_NEXT_CPU.md`. wgpu/WGSL GPU + prefix-hybrid runner (`glm5_next/gpu.rs`, `glm5_gemv.wgsl`/`glm5_ops.wgsl`): raw F32/Q8_0/Q3_K/Q4_K/Q6_K/IQ3_XXS/IQ4_XS dense/per-head/head kernels, all mHC/KDA/MLA/indexer/router/MoE-combine ops and exact per-slot state on the GPU (`--gpu-layers all|auto|N|0`), rank-batched raw expert kernels over a rank-8 staging buffer with VRAM expert LRU + threaded host-RAM LRU / mmap cold fallback, GPU route selection (top-8 index readback per MoE layer), `ModelInfo.glm5_next.gpu`, budget/cache flags, synthetic quantized GPU/hybrid parity max abs 5.6e-5 (6-layer/4-MoE fixture including Q6_K/Q8_0/F32 routed experts), kernel units, budget/eviction/rewind/multi-slot tests, exact-size uniform-arena wrap/concurrency and error-scope rollback tests, planner structural-error tests, non-env option-validation/auto-fallback tests, serve `/props` synthetic test, and env-gated real GPU-vs-CPU parity (raw `Hi` token `[154822]`/top-3 `[154822,315,304]`/logprob ≈ -0.000108; R1 chat greedy prefix `[785,1196,374,10156]`; separate hybrid 40-GPU/5-CPU binary load 4.3 s / raw Hi 3.73 s); measured RTX 4080 load 9.7-15.8 s, raw `Hi` 4.5-7.8 s, R1 19-token prompt cold 38.7-77.6 s / warm 21.2-42.9 s prefill and 0.74-1.18 tok/s warm 4-token decode at a 2 GiB host cache — slower than the same-session CPU page-cache path (15.0 s warm prefill, 2.10 tok/s decode), expert-streaming/PCIe-bound and not reaching the 3-10 tok/s target (tuning via `--host-expert-cache-mib`/`--vram-budget-mib`). MTP/NextN execution, speculative, paged KV, snapshots, int8 KV, packed GPU weight formats, GPU+disk expert packs and vision deferred (rejected cleanly). See `docs/GLM5_NEXT_CPU.md` and `docs/GLM5_GPU.md`. |
| **Qwen4-35B-A3B** | **CPU and wgpu hybrid GPU backends implemented (`qwen4exp`)** | Required geometry/schedule/tokenizer metadata + 912-tensor inventory/byte-range validation (optional auxiliary/split keys ignored, unknown `qwen4exp.*` rejected), 30 GDN + 10 sparse attention, 4-stream HC, 16-head PLE, 256-expert top-8 + shared MoE, template-compatible JSON chat rendering, actual f32 KV reported; France greedy matches `Paris<|im_end|>`, Eiffel first 15 tokens match before a documented near-tie divergence; ~7 tok/s warm prefill / ~8.8 tok/s warm decode; wgpu hybrid runner (dense weights, f32 state and LRU routed-expert cache in VRAM, 14 GB PLE table in host RAM, rank-batched raw Q4_K/Q5_K/Q6_K/Q8_0 experts) measures ~24-35 tok/s warm France decode and ~16-21 tok/s 15-token Eiffel decode vs ~10 tok/s CPU with identical greedy tokens (single-run ranges; honest hybrid split, no full-GPU claim). MTP drafting, partial per-layer offload, paged KV, snapshots, int8 KV and vision remain deferred. See `docs/QWEN4EXP_CPU.md` and `docs/QWEN4EXP_GPU.md`. |
| **Muse-Glimmer 1.5 30B** (dense text) | **CPU + wgpu GPU/hybrid backend implemented (`muse-glimmer`)** | Strict 14-key geometry + tokenizer metadata and 731-tensor inventory/byte-range validation (F32 norms, IQ4_XS/Q5_K/Q6_K/F32 and other supported quant types; unknown `muse-glimmer.*` rejected, `atomic.*`/`quantize.*` ignored); 39 sliding-window RoPE layers + 13 full NoPE layers, GQA 32/2 × 128, 3.87/1.0 QK norm, gate, centered norms, SwiGLU, untied head with logit scale + softcap; f32 KV sliding rings (2,112 rows) with safe rewind/full-prefill fallback; `llama4` pre-tokenizer + BOS dedup; native chat renderer (effort mapping, no-thinking, tools/ATEM, `response_format`); actual `f32` KV reported; synthetic tiny HF oracle parity ≤1.8e-6; complete IQ4_XS artifact (15,218,454,464 bytes) loaded and verified: `loki inspect` 731 tensors/loadable, `loki info` f32 KV 386,793,472 bytes, France chat prompt 166 token ids exact, greedy 8-token sanity (3.17 tok/s decode stat; first 166-token prefill+decode 63.9 s, cached rerun 2.9 s), raw CLI prompt returns `Paris`. GPU/hybrid implemented: wgpu/WGSL raw F32/IQ4_XS/Q5_K/Q6_K dense GEMV (fused QKV/gate-up), centered/weightless norms, per-head QK norm, sliding-only RoPE, f32 full/sliding-ring GQA attention, sigmoid gate, SwiGLU, post-norm residuals, full-GPU final norm/untied head/softcap, prefix hybrid with CPU tail and automatic VRAM planner (default 14,336 MiB; real artifact 50/52 GPU layers ~12.65 GiB weights; `--vram-budget-mib 12288` 42/52), per-buffer adapter limits for embedding/per-layer-fused matrices/full-GPU head (shortened prefix fallback), bounded 256 MiB weight-upload flushes, validation/OOM error scopes over shared/per-slot/forward GPU work (omitted-budget Device::Auto OOM retries with halved prefix; persistent OOM reports the 16 GB-card default mismatch), `ModelInfo.offload = None` for Muse, multi-slot-safe scratch/KV, `/props` `muse_glimmer.gpu`; synthetic parity tests assert `<1e-4` (measured ~5.9e-7 F32 / ~2.2e-6 quantized; odd-row + multi-block embed/head fixtures); RTX 4080 release single runs (ctx 512) hybrid 50/52: load 8.8-18.1 s (latest 12.85 s), raw France prompt 1.14-3.78 s / decode 0.568-0.595 s (11.8-12.3 tok/s cold; 7.8-12.7 tok/s warm cached rerun), 166-token chat prompt 9.44-10.22 s (16.2-17.6 tok/s), exact CPU/GPU greedy tokens. `--gpu-layers all`/omitted/`auto` all use the planner (3 MiB synthetic `all` test plans 1-layer hybrid); CPU `--device cpu --gpu-layers all` stays accepted. Batched prompt prefill/GEMM, vision `mmproj`, DFlash2, paged KV, snapshots, int8/F16 KV, HF mapping and native ATEM output parser deferred. See `docs/MUSE_GLIMMER_CPU.md` and `docs/MUSE_GLIMMER_GPU.md`. |

## First steps when files arrive
1. Locate files (e.g. `E:\loki\models` currently has only Qwen2.5-0.5B, Qwen3-0.6B, SmolLM2-135M;
   downloads may land in `%USERPROFILE%\Downloads`, HF cache, or another drive).
2. Inspect actual format: GGUF vs safetensors vs custom runtime artifacts; read GGUF metadata
   (architecture, layers, experts, n_expert_used/top-k, shared experts, expert intermediate
   sizes, head dims, quant types, tokenizer, context).
3. Map gaps against Loki's supported archs (`llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`,
   `mixtral`, `qwen4exp`, `mimo2`, `glm5-next`, `minimaxm31_sakura`, `deepseek_v41`,
   `muse-glimmer`) and quant types; plan new arch/quant/loader work only for actual observed
   formats.
4. Optimization priorities (all-MoE target set): **MoE hybrid GPU + expert cache tiering**
   (GPU-resident attention/router + expert weights in host RAM/`loki-io` disk pages, LRU/pinned
   hot experts, batched expert matmuls, prefetch overlapped with compute), paged KV cache,
   quant kernels (AVX-512/AVX2 + WGSL) for expert/attention quant types, continuous batching,
   speculative decode, low-bit MoE/attention kernels where applicable, runtime planning for
   16 GB VRAM (RTX 4080) with 100 GB host RAM + NVMe disk tier. CPU MoE already has bit-exact
   grouped batch prefill/verify/hybrid-prefix and fused decode (`docs/MOE_CPU.md`); real-model
   CPU benchmark + exact multi-token quant row-reuse kernels are follow-ups.
5. Verify honestly with real greedy parity + benchmark numbers; never claim support before
   loading and running the actual files.

## Future roadmap: native installers (Windows, Linux, macOS) — remember for later

User note (recorded): after the core engine/model work, the plan is to **compile native
installers for Windows, Linux, and macOS**. Keep this in mind while changing the codebase
(avoid OS-locked assumptions, keep pure-Rust/no-FFI portability where practical).

Planned packaging targets (to refine when we get there):

| OS | Native installer / artifact ideas | Portability notes |
|---|---|---|
| **Windows** | `.msi` (WiX) and/or NSIS `.exe`, portable zip; optional winget manifest | Primary dev machine (x86_64-pc-windows-gnu/MSVC); `loki-io` uses Windows `FILE_FLAG_NO_BUFFERING` + handle pool; wgpu Vulkan/DX12. |
| **Linux** | `.deb`, `.rpm`, `.tar.gz`, optional AppImage | `loki-io` falls back to std positional I/O on Unix (no `O_DIRECT` without libc/FFI); wgpu Vulkan. |
| **macOS** | `.pkg` and/or `.dmg` (universal or separate arm64/x86_64), optional Homebrew formula | wgpu Metal backend; Apple Silicon needs aarch64 CPU path (AVX-512/AVX2 kernels are x86_64-only - add NEON/scalar fallback); `loki-io` buffered/positional fallback. |

Also needed for installers: release build/signing/notarization steps (Windows Authenticode,
Apple codesign/notarize, Linux package signing), CI matrix builds, version metadata, `loki`
binary + bundled docs/licenses, and install-path smoke tests on each OS.

**Update - packaging scaffolding committed (branch `feat/installers`; see `docs/PACKAGING.md`):**
cross-platform CLI + docs packaging scaffolding now exists: `packaging/windows/`
(`build-windows.ps1`, `loki.wxs`, `loki.nsi`), `packaging/linux/` (`build-linux.sh`, `loki.spec`,
`deb-control`), `packaging/macos/` (`build-macos.sh`) and `.github/workflows/release.yml`
(Windows x64, Linux x86_64, macOS arm64/x86_64; artifacts + SHA256, no release publishing).
Verified locally on Windows 11 x86_64 GNU: the portable ZIP + SHA256 is built and smoke-tested
(zip listing/extraction, `loki --version`/`--help`), the script skips missing MSI/NSIS tools
cleanly, and the PowerShell script parses with 0 errors; the Linux/macOS shell scripts pass
`bash -n`; the workflow YAML parses. **Not yet built or tested:** MSI (WiX not installed), NSIS
(`makensis` not installed), `.deb`/`.rpm` (no `dpkg-deb`/`rpmbuild`, no Linux host), `.pkg`/`.dmg`
(no macOS host), and the CI workflow has not run. Deferred: winget manifest, Homebrew formula,
AppImage, Inno Setup, Authenticode signing, Apple Developer ID signing/notarization (hooks exposed
via env vars) and Linux GPG/debsign/rpm-sign, plus install/uninstall tests on real Linux/macOS
runners.
