# MoE Phase 2B — GPU Throughput Optimizations Blueprint

Status: design blueprint for master `4f34a51` (Phase 1 MoE GPU + Phase 2A raw GGML experts +
CPU MoE optimizations landed).

**Implementation status:** 2B-1 is implemented, including its independent-audit follow-ups: `moe_perf.rs` counters + `LOKI_MOE_PROFILE` timers,
`synth_moe.rs` + `moe_cache_bench`, the 8-row x 32-lane raw WGSL rewrite, and `moe_upload.rs`
mapped ring with fallback; see `docs/MOE_GPU.md` Phase 2B-1 section for fresh parity measurements,
synthetic before/after tables and small-cache runs. Audit-fix deltas from the original blueprint
below: the cache reserve is **pool-only** and the ring (`min(pool_slots, 8)` slots =
`min(pool_slots, 8) * slot_bytes`) is budgeted separately in planner/breakdown/labels/stats/benchmark
accounting; ring copies are submitted in a **dedicated copy-only command buffer before the wave
compute encoder** and `mark_submitted` tracks that copy `SubmissionIndex` (not the compute
submission); perf adds `upload_submits`, `upload_ring_inflight_reuses` and
`upload_ring_stall_ns`, with `upload_ring_stalls` counting only measured `wait_for` waits >= 50 µs
(queue-empty reuses skip waiting); `ffn_submits` increments once per `run_moe_ffn` after the wave
loop; post-acquire errors/panics poison fail-stop and unmap/clean ring slots, and mutex-poison
recovery marks poisoned + unmaps mapped slots; `validate_ring_args` has a pure unit test;
multi-slot bench reports pure decode `completion/sum(slot decode_ms)` separately from
wall/e2e; fixture cache filenames include a v2 schema/fingerprint and the `large` preset warns
about RAM. Second audit round (N1-N7): `GpuMoe::stats()` reports the actually allocated ring
(`0/0` when disabled or allocation failed) while `MoeCachePlan`/planner keep the budgeted reserve;
fixed-plan budget math is a pure helper with `default_moe_pool_slots` B=0/1/2/15/16 + ring-exact
boundary tests; `is_ring_stall` has 49,999/50,000/50,001 ns tests; post-copy errors assert the
in-flight slot count; error-after-wave `ffn_submits` is counted and tested; ring disable in tests
uses the atomic override consulted by `upload_ring_disabled()` (env strings remain pure-tested, no
process env mutation); CLI help documents pool-only budget + separately budgeted ring.

**2B-2 implementation status:** implemented as specified below: `MoeCachePlan.layer_aligned/layer_blocks` with dedicated slot==key complete cache
and legacy equal-split fallback; `moe_route.wgsl` (one WG/token, shared arrays <=512 experts/topk
<=64, host-identical NaN/+inf/-inf semantics, lower-index tie-break, 4-section route buffer);
`MoeDevParams`/`MoeRouteParams` 64 B offsets; `gate_up_dev`/`down_dev` for all 28 raw + 3
packed shaders (the six original raw types, low-bit Q2_K/Q3_K/MXFP4/IQ2_XXS/IQ2_XS/IQ2_S/
IQ4_XS/IQ1_S/IQ1_M, batch-2 Q4_1/Q5_1/Q8_1/Q8_K/Q2_0/Q1_0/IQ4_NL/IQ3_XXS/IQ3_S, and batch-3
TQ1_0/TQ2_0/NVFP4/PTQ1_0; IQ lookups use a binding-6 read-only table buffer, batch-3 needs no
table entries); `MoeFastPath::{Auto,Off}` (`--moe-fast-path`, `LOKI_MOE_FAST_PATH`, `EngineOptions`,
`ServerConfig`, `/props.moe_fast_path`, bench `--fast-path`; serde lowercase `"auto"`/`"off"`);
single-encoder/submit solo + batch fast paths with `fast_layers/calls/submits` counters and fast
hits folded into cache hits; planner scratch accounts for the 4-section route buffer and
`(1+5*n_layer)*4096` fast params upper bound; test helpers use `Off` for legacy suites. Audit
fixes: `moe_route.wgsl` uses distinct per-stage shared arrays plus a barrier immediately after
the Pass-1 stats read (H1 WAR race fix), removes dead scratch, guards route writes with
`pair < p.cap`, and clamps dimensions fail-safe; eligibility is unified in
`fast_plan_eligible`/`moe_fast_dims_ok` so unsupported dims never publish `fast_ready`, with
fast-path tests asserting exact counters for batch prefill chunks, per-token decode, verify
prefix/rows, and target prefill in all-family/raw tests. Measured synthetic RTX 4080
fast-vs-legacy worst logit diff 4.334e-4 across all 58 storage cases (28 raw incl. low-bit +
batch-2 + batch-3, 4 batch-3 multi-block solo fixtures, 10 odd-block fixtures, 13 mixed, 3 packed) x f16/int8 KV (route
weights 2.98e-8 edge / 5.96e-8 boundaries+stress; solo ~3.6e-7); fast-vs-fast bit-exact across
1/2-shard layer-aligned layouts; see `docs/MOE_GPU.md` Phase 2B-2 section for bench numbers and
contract. **2C-1 (layer-pinned partial fast path) is implemented on branch
`feat/moe-2c-pinned` (including complete keyspaces that fail layer alignment but can hold whole
layers, eager-preload `preload_ns`/`preload_slots`/`preload_bytes` observability, and audit
follow-up fixes) — see [`docs/MOE_PHASE2C_DESIGN.md`](MOE_PHASE2C_DESIGN.md); 2C-2 Scope A
legacy host-routed multi-row batch kernels (`ROW_TILE = 4`, per-pair bit-exact on the tested
RTX 4080 Vulkan adapter; rows-on/rows-off tests are the per-platform oracle and other WGSL
backends/drivers may differ by a few ULP, additive `batch_*` counters; see section 12 of the
same document) are implemented on branch
`feat/moe-2c2-rows`; 2C-2b fast-path grouping, 2C-3 MoE MD batching, LFU/trace-driven hot set,
disk tier, and remaining 2C work remain deferred.**

## 1. Bottleneck analysis (code-grounded; synthetic bench confirms)

Per-layer host-routed decode today (`gpu_moe.rs` `forward_moe_core`):
1. Submit prefix + attention + ResNorm + router matvec → copy logits to `router_staging`.
2. Blocking readback (`read_moe_router_logits`: map_async + `Maintain::Wait`); host
   `plan_layer_routes`.
3. `run_moe_ffn`: cache mutex per wave → `acquire_wave`; per miss pack/copy → `pack_scratch`
   then `queue.write_buffer` (two host copies: mmap→Vec + staging copy); params arena;
   gate_up + down + (last wave) combine passes; submit.
4. Next layer repeats → readback waits for FFN_l + attn_{l+1} + router_{l+1}.

Cost split (35B-A3B-class estimate: 48 layers × top-8 → 384 expert pairs/token; raw slot
~2.9 MiB for e=2048/ffe=768 mixed Q4_K/Q6_K):
- Resident expert compute bytes ~1.1 GB/token (≥ ~1.6 ms HBM ideal; 3–6 ms at 25–50 % kernel
  efficiency).
- Sync overhead ~5–10 ms/token (48 layers × readback/submit gaps).
- **Partial-cache misses dominate:** 10 GB cache ≈ 3,400 raw slots; keyspace 6,144 → ~56 %
  capacity (12,288 → ~28 %). At 50 % hits ≈ 192 misses × 2.9 MiB = 557 MiB/token → ~22 ms
  PCIe + if serialized host copies much more. At 90 % hits ~11 ms uploads.
- Raw WGSL kernels (`moe_raw_*.wgsl`) are correctness-first per-element f32 decode loops with
  extra `byte_at`/scale recomputation and 8 barrier tree steps per row; ~20 instr/weight vs
  ~5 for f16 dense kernels. For `pair_len > 1` (batch/verify), rows are re-read per pair with
  no weight reuse.

Consequences:
- **Fully-resident models:** sync + kernel efficiency dominate → device-side route + resident
  fast path + faster raw kernels (2–4× decode possible).
- **Partial-cache 35B on 16 GB:** host copies + PCIe bytes dominate → upload ring (drop second
  host copy), kernel time (10–25 %), multi-slot dedupe/sync amortization. Fast path does not
  trigger (probability all 8 selected resident at 50 % capacity ≈ 0.4 %/layer). Prefetch/
  prediction likely negative (scarce bandwidth, inexact). f16-dequant scratch rejected.
- **Measure first**: stage counters + synthetic benchmark before/after every optimization.

## 2. Milestones

### 2B-1 (next agent, one worktree): measure + faster raw kernels + single-copy upload ring

**A. Instrumentation (`src/moe_perf.rs`, new):**
```rust
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoePerfStats {
    pub router_syncs: u64, pub ffn_submits: u64, pub wave_submits: u64,
    pub host_router_sync_ns: u64, pub host_plan_ns: u64, pub host_pack_copy_ns: u64,
    pub host_upload_submit_ns: u64, pub host_ffn_encode_submit_ns: u64,
    pub upload_ring_misses: u64, pub upload_ring_fallbacks: u64, pub upload_ring_stalls: u64,
    // optional fast-path counters for 2B-2
    pub fast_layers: u64, pub fast_calls: u64, pub fast_submits: u64,
}
```
Event counts always on; `Instant` timing gated by `LOKI_MOE_PROFILE` env read once. Add
`MoePerfAccum` (atomics/array or mutex) on `GpuMoe`, `GpuShared::moe_perf_stats()`,
`Engine::moe_perf_stats()`, optional `/props.moe_perf`. Instrument `forward_moe_core`,
`moe_batch_layers`, `run_moe_ffn` around submit/readback/plan/pack+copy/ring/arena/encoder/
submit.

**B. Synthetic benchmark (`src/synth_moe.rs` + `examples/moe_cache_bench.rs`):**
- `SyntheticMoeSpec` + `write_synthetic_moe(path, &spec)` via `GgufBuilder` +
  `quant_convert::encode_f32` (byte vocab, dense F16 attn/router, mixed expert types; cap memory
  by encoding one expert at a time).
- Presets (`qwen3moe`, byte-tokenized ASCII prompts, deterministic seeds):
  - `tiny`: 4 layers × 16 experts top-2, e=256/ffe=512, raw ~255 KB/slot, 64 keys (~15.6 MiB) —
    fully resident eligible.
  - `mid`: 8 layers × 32 experts top-4, e=1024/ffe=512, raw ~1.02 MB/slot, 256 keys (~249 MiB)
    — cache fractions 100/50/25 %; S=1 at full.
  - optional `large`: 16 × 64 top-8, e=1024/ffe=512, 1024 keys.
- Example flags: `--preset`, `--mode decode|prefill|multi-slot`, `--slots`, `--format ra|f16`,
  `--cache-frac`, `--json`, `--fast-path` (2B-2). Prints synthetic-labeled tables with
  generation stats, `moe_cache_stats`, `moe_perf_stats`.
- Baseline measurements to record in `docs/MOE_GPU.md`: resident ms/token + sync share; raw vs
  f16 kernel delta (isolate raw compute); miss cost at cache fractions (misses/token,
  uploaded_bytes/token, pack-copy vs upload-submit ns); prefill chunk behavior; multi-slot
  1/2/4/6 aggregate.
- Cargo: feature `fixtures = []`, `[[example]] name = "moe_cache_bench"
  required-features = ["gpu", "fixtures"]` (plus `loki-engine` existing examples).

**C. Raw WGSL kernel rewrite (all 6 shaders: `moe_raw_{q4k,q5k,q6k,q8_0,q4_0,q5_0}.wgsl`):**
Mapping: 256 threads = **8 rows × 32 lanes**, each lane handles **8 consecutive values** per
256-value chunk (`lane = lid & 31`, `r = lid >> 5`, `row = (wg.x + wg.y*65535)*8 + r`,
`gidx = chunk*256 + lane*8`, `chunks = cols.div_ceil(256)` for K types / 32-block handling as
appropriate). Decode block header (`d`, `dmin`, 6-bit scale/min, signed Q6_K scale, qh) once
per 8-value group; per-value `w` expression identical to current kernels; `sum += w*x` within
chunk order. Helpers `dot8_pair` (gate+up) / `dot8` (down) return partial sums; shared
`red_g/red_u: array<f32,256>`; write then **one barrier**, then 5 lane-tree steps
(stride 16,8,4,2,1) reducing all 8 rows in parallel; `lane == 0 && valid` writes SiLU/dot
output. Guards (`row >= rows`, `wg.z >= pair_len`) must NOT early-return before barriers —
guard loads/stores with valid flags, all threads hit barriers.
- Gate_up grid for raw: `row_grid(ffe.div_ceil(8))` × z `pair_len`; down
  `row_grid(e.div_ceil(8))` × z `pair_len` (see `row_grid` helper for >65535 rows).
- Per-type decode formulas verified in current kernels/`loki-gguf/src/quant.rs` (keep exact
  same arithmetic, only loop grouping changes):
  - Q4_K: 36 words/block; sub-block `j=lane>>2`, `lpos=(lane&3)*8`; nibble shift; scales
    `s0/s1/s2` words `blk+1..3` with `get_scale_min_k4` bit layout; `w=dsc*q - dmn`.
  - Q5_K: 44 words/block; scales same; qh words at `blk+4..`; `w=dsc*(q | hi<<4) - dmn`.
  - Q6_K: 210 bytes/block; byte helpers `u16_at`/`u32_at`/`i8_at` (2-mod-4 block offsets);
    quarter/half/q/lpos mapping; `ql` 128 B, `qh` 64 B, scales i8 16, `d` at 208; signed
    `q-32`; `D=d*sc_signed`.
  - Q8_0: 34 B/block (f16 d + 32 i8); Q4_0: 18 B (d + 16 nibbles, `(q-8)*d`);
    Q5_0: 22 B (d + qh u32 LE + 16 nibbles, qh bits `idx`/`idx+16`, `(q-16)*d`).
- Determinism: row result depends only on slot bytes/x/lane-chunk order → bit-exact cache
  invariance unchanged (independent of slot/shard/wave/pair_len). Re-measure CPU↔GPU parity
  for every raw fixture; update calibrated bounds only with measured justification; if a
  regression appears in one type, revert that shader only.
- Keep entry names `gate_up`/`down` and `MoeRawParams` layout unchanged.

**D. Upload ring (`MoeUploadRing` in `gpu_moe.rs` or `moe_upload.rs`):**
- Persistent mapped ring (`MAP_WRITE | COPY_SRC`, `mapped_at_creation: true`), slots default 8
  (min(total_slots, 8)); states `Mapped | Idle | InFlight(SubmissionIndex)`; reuse mechanics
  from `page_cache.rs::StagingRing` (wait only on wrap via `Maintain::WaitForSubmissionIndex`/
  `Wait`; stalls counted in `upload_ring_stalls`).
- API: `acquire(device) -> (idx, &mut [u8])`; `finish(idx)` (unmap); `abort(device, idx)` on
  error (unmap/return clean); `encode_copy(encoder, idx, dst_shard, dst_off)`;
  `mark_submitted(idx, submission_index)`.
- In `run_moe_ffn` per wave: acquire ring slot per miss, call `copy_expert_raw`/`pack_expert`
  writing directly into mapped slice (validation/poison behavior unchanged; abort on error);
  encode `copy_buffer_to_buffer(ring[idx] → shard, local*slot_bytes, slot_bytes)` at top of
  wave encoder before compute passes (wgpu inserts copy→dispatch barriers; queue ordering
  preserved for eviction safety); after `queue.submit` returns `SubmissionIndex`, count upload
  + `mark_submitted`. Fallback to existing `pack_scratch` + `queue.write_buffer` if ring
  creation fails or `LOKI_MOE_UPLOAD_RING=0` (count `upload_ring_fallbacks`). Keep injected
  copy-failure tests working; verify `uploads == misses`, `uploaded_bytes == misses*slot_bytes`
  on success and 0 uploads on injected failure; ring recovers after abort.

**E. Small cleanups:** reuse wave `keys` Vec / pack_scratch across waves where trivial.
Optional: avoid route buffer tail writes only if cheap (not required).

**2B-1 files:** new `src/moe_perf.rs`, `src/synth_moe.rs`, `examples/moe_cache_bench.rs`,
`moe_upload.rs` (optional); modify `gpu_moe.rs`, the six original raw WGSL shaders (now 28 with
the low-bit, batch-2 and batch-3 types), `lib.rs`, `generate.rs`
(`Engine::moe_perf_stats`), serve `/props` optional `moe_perf` + tests, `Cargo.toml`
(fixtures feature + example), docs `MOE_GPU.md`/ROADMAP/tests counts.

**2B-1 verification:** existing 432 tests pass (adjusted perf counters where needed); new unit
tests for perf stats serde/counters, ring lifecycle/fallback/poison, bench fixture smoke;
GPU raw tests all pass on RTX 4080 zero skips, no-adapter skip clean; dense/paged regressions
identical; release bench numbers synthetic-labeled.

### 2B-2 (later): device-side routing + fully-resident fast path

- **Layer-aligned complete cache:** when `wanted == keys` (budget fits entire expert keyspace),
  try layer-aligned sharding: each layer's `n_expert` keys occupy a contiguous block in a
  single shard; global slot index == key `layer*n_expert + expert`; `MoeCachePlan.layer_aligned`
  + `layer_blocks: Vec<MoeLayerBlock>{shard, local_base}>`; plan fails eligibility → keep
  current equal split + `layer_aligned=false` (legacy behavior bit-identical). In
  `ExpertCache`, when `layer_aligned`, `insert_new` uses dedicated `slot = key` (no free-list
  pop/victim, never evicts), `is_complete()`; LRU/hits/stats unchanged.
- **`moe_route.wgsl`:** one WG per token, 256 threads, shared arrays up to 512 experts,
  top-k ≤ 64: shared-memory NaN/±inf/max handling matching host `moe.rs` semantics; top-k
  ranked order with lower-index tie-break (stable selection by scanning strided indices with
  weight desc then index asc; zero probabilities work); renormalize ranked weights; write
  route buffer `[experts=pair idx][pair_of=identity][weights bits][token ids]` (4*cap words).
  New numeric contract: GPU `exp`/sum order differs from host Rust routing (not bit-exact
  across host vs fast path; deterministic/bit-exact within fast path; expert selection equal
  except ULP ties; weights tolerance measured ~1e-5). Unit test random + edge rows.
- **Dev kernels (`moe_*_dev` entry points):** new 64B `MoeDevParams`; expert id from
  route buffer pair index; gate/up/down base computed as
  `layer_base_word + expert*slot_words + mat_off`; raw dev kernels reuse 8-row WG rewrite;
  packed f16/f32/q8 dev kernels wrap existing 256-thread dot body with expert-dependent base.
  Keep existing host-path entry names/bodies for `MoeFastPath::Off`.
- **Fast-path encode (`--moe-fast-path auto|off`, default auto):** enabled only when
  `plan.layer_aligned` + Auto; gate `fast_ready` once `is_complete()` after legacy completion
  under cache lock; `ensure_healthy()` at call entry (poison fail-stop). Solo decode: one
  encoder for all layers: embed/pre → per layer (post_{l-1} + attention/router steps + route
  pass + gate_up_dev + down_dev + combine) → final post + out steps + logits copy → one submit
  → read logits. Prefill/verify: one encoder per chunk across all layers (route grid.x=b,
  dev grid.z=b*topk, combine grid.x=b), caller tails unchanged. Prebuilt public
  `fast_params` buffer `(1 + 5*gpu_layers)*param_stride` (route block rewritten per call;
  solo/batch dev/combine blocks static). No cache lock per layer in fast path (complete cache
  read-only pool; queue ordering safe). Fallback legacy when ineligible (`Off`, not
  layer_aligned, not complete, hybrid works with solo only, unsupported n_expert>512/topk>64).
  `MoePerfStats` fast counters; `/props` flag echo; test helpers pass `Off` so existing
  bit-exact tests keep proving legacy path unchanged; new fast tests (`Auto`): route kernel
  cases, fast-vs-legacy logits tolerance/tokens, fast-vs-fast bit-exact across shard layouts,
  all 9 original storage families (now 58 cases incl. 28 raw solo types: six original + nine low-bit +
  nine batch-2 + four batch-3, 4 batch-3 multi-block solo fixtures, 10 odd-block fixtures, 13 mixed pairs, 3 packed),
KV f16/int8, hybrid, verify rows, chunked prefill, multi-slot
  concurrent fast, poison fail-stop.
- **Planner:** update MoE scratch accounting for 4-section route buffer and fast params bytes
  `(1 + 5*gpu_layers) * MAX_UNIFORM_ALIGNMENT_BYTES`; update lower-bound tests. Low-bit and
  batch-2 add the shared 33,920-byte IQ2/IQ1/IQ3 lookup-table buffer once in `aux_bytes`
  (`MOE_RAW_TABLES_BYTES`; 8,480 u32 words); batch-3 adds no table regions (same 8,480 words /
  33,920 B).

### 2C deferred (2C-1 and 2C-2 Scope A implemented separately; 2C-2b/2C-3 below still deferred)
Layer-pinned partial fast path (pinned layers in layer-aligned static blocks, remaining cache
LRU; same kernels) was implemented as Phase 2C-1 in `docs/MOE_PHASE2C_DESIGN.md`; Phase 2C-2
Scope A (row-tile-4 multi-row `gate_up_rows`/`down_rows` kernels for legacy host-routed batch
groups, per-pair bit-exact on the tested RTX 4080 Vulkan adapter; rows-on/rows-off tests are the
per-platform oracle and other WGSL backends/drivers may differ by a few ULP; `batch_*` counters)
was implemented in section 12 of the same
document on branch `feat/moe-2c2-rows`. Remaining: 2C-2b fast-path device grouping/dedupe
(`moe_group.wgsl`, 6-section route buffer, `gate_up_dev_rows`/`down_dev_rows`),
multi-slot MoE MD batching (shared arena + coordinator + run_moe_wave_ffn), LFU/hot pinning
(needs real traces), disk expert tier (`loki-io`), real-arch adapters (shared experts, sigmoid/
group routing, MLA, dense lead layers, per-layer widths).

## 3. Do-not-do (rejected for 2B)
- Speculative next-layer expert prefetch/prediction (wrong guesses waste scarce PCIe BW).
- Global f16-dequant scratch or f16 expert cache hybrid (raw is 3–3.6× smaller; scratch adds
  more traffic than optimized raw kernels; revisit only if raw kernel efficiency stays <25 %
  of f16).
- Speculative device-miss readback (same sync count, only µs saved).
- MoE MD batching / LFU in 2B-1; measure first.

## 4. Execution order (2B-1)
1. `synth_moe.rs` + `moe_cache_bench.rs`; write baseline fixture (tiny/mid) + run baseline
   raw/f16/cache fractions/multi-slot — record numbers.
2. `moe_perf.rs` + instrumentation + rerun bench → stage split; confirm assumptions.
3. Rewrite raw WGSL kernels starting Q4_K + Q6_K (8×32×8 mapping, shared tree, uniform
   barriers), update raw dispatch `row_grid`; run all raw GPU tests; record parity diffs.
4. Apply to Q5_K, Q8_0, Q4_0, Q5_0; rerun raw + GPU tests; bench.
5. Add `MoeUploadRing` + fallback + poison tests; rerun raw/multi-slot/bench partial cache.
6. Docs (`MOE_GPU.md` Phase 2B-1 numbers/limits, test counts), workspace verify, commit.
