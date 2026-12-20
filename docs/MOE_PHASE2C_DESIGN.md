# MoE Phase 2C-1 Design — Layer-Pinned Partial Fast Path

Status: **implemented** on branch `feat/moe-2c-pinned` (based on master `27ddc15`; blueprint
grounded in `d5565d6`, whose plan/cache/fast-path code was unchanged by the batch-2 raw-type
merge). This document is both the design blueprint and the implementation record. Phase 2C-1 adds
a layer-pinned partial fast path under the existing `--moe-fast-path auto|off`; it does **not**
change WGSL shaders, raw quant tables, bind-group/parameter layouts, dense/paged paths, planner
VRAM math, autosave/persistence, or the 28 supported raw expert types.

## 1. Summary

Before 2C-1 the device-routed fast path was all-or-nothing: `fast_plan_eligible` required
`plan.layer_aligned`, which only exists when the entire `gpu_layers * n_expert` keyspace fits in
the expert pool. Partial-cache workloads therefore stayed on the host-routed legacy path forever.

2C-1 pins a deterministic prefix of GPU layers `0..P-1` into dedicated static expert blocks when
the complete keyspace does not fit, or fits completely but cannot be layer-aligned (e.g. more than
`MAX_MOE_SHARDS` aligned shards would be needed), while at least one whole layer plus one dynamic
slot fits. The pinned prefix is eagerly preloaded at `GpuMoe::new` (timed and reported via
`MoePerfStats::preload_*`), runs device-routed from token 0 (zero host syncs and no cache lock for
the pinned prefix), and the remaining layers `P..L-1` run the unchanged host-routed legacy loop
over the remaining `D >= 1` dynamic LRU slots. The existing `moe_route.wgsl`, `gate_up_dev`/
`down_dev`, and `combine` pipelines/bind groups/parameter blocks are reused as-is; pinning only
partitions the existing `total_slots` pool slots (no new GPU buffers or VRAM; the shard split can
change, see §2).

## 2. Plan and layout (`crates/loki-engine/src/moe_cache.rs`)

`MoeCachePlan` (`moe_cache.rs:405`) adds:

- `pinned_layers: u32` — leading GPU layers with static dedicated blocks (complete layer-aligned:
  `gpu_layers`; partial pinned: `P`; legacy equal-split: `0`).
- `pinned_slots: u32` — `pinned_layers * n_expert`.
- `layer_blocks: Vec<MoeLayerBlock>` — len `gpu_layers` when `layer_aligned`, len `pinned_layers`
  for partial pinned plans, empty otherwise. `layer_aligned` stays true iff the complete keyspace
  is layer-aligned (`pinned_layers == gpu_layers`).

Helpers: `dynamic_slots() = total_slots - pinned_slots`; `is_partial_pinned() =
pinned_layers > 0 && pinned_layers < gpu_layers`; `shard_slot_base(shard)`; `pinned_slot(layer,
expert)`; `pinned_global_slot(layer, expert) = shard_slot_base(block.shard) + block.local_base +
expert`; `legacy_wave_cap(wave_cap)`.

`plan_expert_cache_storage_pinned(cfg, storage, gpu_layers, cache_budget_bytes, limits,
allow_partial_pin)` is the new planner; `plan_expert_cache_storage` delegates with
`allow_partial_pin = false` (bit-identical legacy behavior/tests). Existing `wanted`,
`cap_per_shard`, base-shard, and complete `layer_aligned` logic is unchanged:

- `wanted == keys`: complete layer-aligned path first. On success `pinned_layers = gpu_layers`,
  `pinned_slots = keys`. If layer alignment is not possible (for example `aligned_shards >
  MAX_MOE_SHARDS`) and `allow_partial_pin` is set, the complete pool falls through to the
  prefix-pinning branch below when `cap_per_shard >= n_expert` (for `wanted == keys`,
  `(wanted - 1) / e == gpu_layers - 1`, so `D >= e >= 1`); `cap_per_shard < n_expert` keeps the
  legacy equal-split fallback with `pinned_layers = pinned_slots = 0`, empty blocks. Example:
  `L=17, E=128, cap=192, wanted=2176` (complete keyspace; 17 aligned shards > 16) → `P=16,
  pinned_slots=2048, D=128`, 16 shards `[192,192,128 x14]`.
- `allow_partial_pin` (partial or complete-unaligned keyspace): `e = n_expert`,
  `max_layers_per_shard = cap_per_shard / e` (requires `cap_per_shard >= e`); `P = min((wanted -
  1) / e, gpu_layers - 1, MAX_MOE_SHARDS * max_layers_per_shard)`. `pinned_shards = ceil(P /
  max_layers_per_shard)`, `shards = max(base_shards, pinned_shards)` (`<= MAX_MOE_SHARDS`); layers
  are distributed evenly over shards `0..pinned_shards` (`base + (s < rem)`), `local_base = k * e`,
  contiguous whole layers in one shard; `shard_slots[s] = layers_s * e` for pinned shards (0 for
  extra shards), then the dynamic remainder `D = wanted - P*e >= 1` fills sequentially into
  remaining shard capacity (`take = min(d_rem, cap_per_shard - shard_slots[s])`); the candidate is
  accepted only if every shard has `1..=cap_per_shard` slots and the sum is `wanted`.
  `pinned_layers = P`, `pinned_slots = P*e`, `layer_aligned = false`. Pinning recomputes
  `shards`/`shard_slots`/`shard_bytes` (for example `L=10,E=4,cap=8,wanted=25` → partial
  `[8,8,8,1]` with an 8-slot shard vs legacy `[7,6,6,6]` with a 7-slot shard;
  `L=8,E=4,cap=10,wanted=29` → `[9,8,8,4]` with `pinned_shards=4 > base_shards=3`);
  `total_slots`/`total_bytes`/upload-ring fields are unchanged because `wanted` is unchanged.
- Global slot index may differ from key for pinned layers. Examples: `L=5, E=4, cap=10,
  wanted=17`: `shard_slots = [9, 8]`; layer 2 block is `(shard 1, local 0)` = global slot 9 while
  its key is 8, and global slot 8 is the dynamic slot in shard 0 local 8. `L=8,E=4,cap=10,wanted=29`:
  `[9,8,8,4]`, layer 2 key 8 → global slot 9. `L=3,E=8,cap=10,wanted=18` (GPU test):
  `[10,8]`, layer 1 key 8 → global slot 10. All cache/device code uses the block mapping, never
  `slot == key`.

`GpuMoe::new` passes `allow_partial_pin = fast_path == MoeFastPath::Auto &&
moe_fast_dims_ok(cfg)`. `--moe-fast-path off` therefore disables partial pinning/preload and keeps
the equal-split LRU plan.

## 3. Expert cache, pinning, preload, readiness (`moe_cache.rs`, `gpu_moe.rs`)

`ExpertCache` (`moe_cache.rs:961`) adds `slot_static: Vec<bool>` and `pinned_layer_resident:
Vec<u32>`:

- `new` marks static slots from the pinned layer blocks (`global_slot = shard_slot_base +
  local_base + expert`). `free_slots` is `(0..total_slots).rev().filter(!static)`, preserving the
  exact legacy free-slot order when there are no pinned layers. Static slots are never linked into
  the LRU list (`push_front`/`touch` are skipped) and never in `free_slots`.
- `insert_new` (`moe_cache.rs:1087`): keys in a pinned layer use `plan.pinned_global_slot(layer,
  expert)`, validate static/unoccupied, increment `resident`/`pinned_layer_resident[layer]`, set
  `key_slot`/`slot_key`/`slot_pin`, and return without a free-list pop or victim. Other keys keep
  the existing free-list/LRU path; `pick_victim` can only see dynamic slots.
- `acquire_wave` (`moe_cache.rs:1155`): early capacity check uses `total_slots` for layer-aligned
  complete plans and `dynamic_slots()` for non-aligned plans (`keys.len() > dynamic_slots()` is
  rejected before mutating `wave_gen`/counters); static hits skip LRU `touch`.
- `preload_pinned()` (`moe_cache.rs:1230`): no-op unless `is_partial_pinned`; inserts every pinned
  layer/expert via `insert_new(key, 0)`, increments `misses`, returns misses in layer/expert order
  from `slot_location`; `waves` stays 0; calling twice errors on occupied static slots. Execution
  tests cover the slot != key case directly: CPU cache/preload/LRU on `L=5,E=4,cap=10,wanted=17`
  (key 8 preloaded at `(shard 1, local 0)`/global 9; dynamic global 8 at `(0,8)` stays the LRU
  slot; pinned mapping survives eviction) and GPU `L=3,E=8,cap=10,wanted=18` (layer 1 key 8 →
  global 10).
- `legacy_wave_cap()` on `GpuMoe` (`gpu_moe.rs:1298`) = `plan.legacy_wave_cap(wave_cap) =
  wave_cap.min(if layer_aligned { total_slots } else { dynamic_slots }.max(1))`, used by
  `run_moe_ffn` (`gpu_moe.rs:2899`). This prevents a legacy layer with more unique experts than
  `D` from pinning every dynamic slot and poisoning the cache. `keys_scratch` already resizes on
  demand.
- `MoeCacheStats` (`moe_cache.rs:886`) adds optional serde-defaulted `pinned_layers: Option<u32>`
  and `pinned_slots: Option<u32>` filled from the plan in `ExpertCache::stats()` (`Some(0)` for
  legacy equal-split plans, `Some(gpu_layers)`/`Some(keys)` for complete plans, `Some(P)`/
  `Some(P*e)` for partial pinned plans). Legacy JSON without these fields deserializes as `None`.

**Eager preload** in `GpuMoe::new` (`gpu_moe.rs:771`; now takes `queue: &wgpu::Queue`; only call
site `gpu.rs`): after shards/cache exist, a partial pinned plan calls `cache.preload_pinned()`, then
packs/copies every pinned expert (`source_layer = first_layer + key / n_expert`, `expert = key %
n_expert`) using the existing `pack_expert`/`copy_expert_raw` and `pack_scratch`, writes it with
`queue.write_buffer` into its dedicated shard/local slot, and calls `cache.note_upload(slot_bytes)`.
Any error returns `Err("MoE pinned expert preload failed (layer L expert E): ...")` from
`GpuMoe::new` and aborts context creation (`L = first_layer + key / n_expert`, so hybrid errors
name the source model layer). No extra GPU buffers are allocated. Rationale: lazy per-layer
readiness would rarely engage on short runs (e.g. `E=128, topk=8` rarely visits every expert of a
layer); eager preload makes pinned layers fast from token 0 deterministically. Cost is a one-time
startup copy of `P*E*slot_bytes` (bounded by the pool budget; `Off` avoids it). The preload is
timed and exposed in `MoePerfStats` as always-collected, serde-defaulted `preload_ns`/
`preload_slots`/`preload_bytes` (`/props.moe_perf`; 0 for non-partial plans; bench JSON/label),
without gating on `LOKI_MOE_PROFILE`. A cfg(test)-only thread-local hook
(`TestMoePreloadFailure::after_slots`) makes preload fail deterministically after N slots so tests
verify the error names the source layer/expert and no partial context is published.

Readiness/predicates (`gpu_moe.rs:1254`):

- `fast_plan_eligible`: Auto && `moe_fast_dims_ok` && `gpu_layers >= 1` && `layer_blocks.len() ==
  pinned_layers` && (`layer_aligned && len == gpu_layers` || `is_partial_pinned()`).
- `fast_enabled`: `fast_plan_eligible && layer_aligned && fast_ready` (unchanged complete-plan
  semantics; `mark_fast_ready_if_complete` now also requires `layer_aligned`, so a partially
  loaded partial plan can never publish `fast_ready`).
- `pinned_ready: AtomicBool` = true only after successful eager preload for a partial pinned plan.
- `fast_prefix_layers(cfg) -> usize`: `0` if ineligible; `gpu_layers` if layer-aligned &&
  `fast_ready`; `pinned_layers` if partial && `pinned_ready`.

## 4. Dispatch, params, bind groups, WGSL

**No WGSL, pipeline, bind-group layout, or parameter struct changes.** `gate_up_dev`/`down_dev`
already address `layer_base_word + expert * slot_words + mat_off + row * row_words` with
`layer_base_word = block.local_base * layout.slot_words`, which works unchanged for partial-plan
blocks.

- `MoeRunnerState::new` fills static fast blocks when `pinned_layers > 0 &&
  layer_blocks.len() == pinned_layers && pinned_layers <= gpu_layers`, looping
  `0..layer_blocks.len()` (partial plans fill blocks `0..P`; complete plans are unchanged). The
  fast-params buffer stays `(1 + 5*gpu_layers) * stride` (within the existing
  `moe_fast_params_bytes_upper` planner bound). `fast_decode_bgs`/`fast_batch_bgs` already exist for
  every shard.
- Solo mixed (`GpuRunner::forward_moe_mixed`, `gpu_moe.rs:2204`; dispatched from
  `forward_moe_core` after `ensure_healthy`): writes state/hidden like `forward_moe_fast`, writes
  route params block 0 with solo `router_off`/`tokens = 1`, then one encoder runs embed/pre, each
  pinned layer `0..P` (post/layer steps, route pass 1 WG, `gate_up_dev` grid `gu_gx, gu_gy,
  topk`, `down_dev`, `combine` 1 WG), plus the first legacy layer `P` attention/router steps and
  `act.router -> router_staging` copy; submits once. After that submit it accounts
  `fast_calls +1`, `fast_layers +P`, `fast_submits +1`, `fast_hits += P*topk`. Then the legacy loop
  `P..num_layers` runs exactly the existing body (new encoder + router copy for `idx > P`, blocking
  `read_moe_router_logits(1)`, `plan_layer_routes`, `run_moe_ffn(idx, 1, &routes, false, norm,
  ffn_out)`), counting `router_syncs`/`ffn_submits`/`wave_submits` normally. Final encoder runs
  `post_steps.last()`, optional out steps + logits copy; position rollback on read error. Works for
  full-GPU and hybrid `from_hidden`.
- Batch mixed (`GpuRunner::moe_batch_mixed`, `gpu_moe.rs:2613`; dispatched from `moe_batch_layers`
  after batch state/tokens are written): route params block 0 use `router_off = batch.layout.router`,
  `tokens = b`; one encoder runs pinned layers `0..P` (`ops_embed`/`ops_pre`/`post_ops`,
  `layer_ops`, `router_ops`, route grid `(b,1,1)`, `gate_up_dev` grid z=`b*topk`, `down_dev`,
  `combine` grid x=`b`, batch blocks `1+5*idx+2/+1/+4`) plus first legacy layer `P` ops and
  `b*n_expert*4`-byte router copy; submits once. Counters: `fast_calls +1`, `fast_layers +P`,
  `fast_submits +1`, `fast_hits += P*b*topk`. Legacy loop `P..num_layers` mirrors the existing
  legacy batch loop (`read_moe_router_logits(b)`, `plan_layer_routes(logits, b, ...)`,
  `run_moe_ffn(idx, b, &routes, true, batch.layout.norm, batch.layout.ffn_out)`). Caller tails
  (`prefill_chunk_moe`, `verify_tokens_moe`) are unchanged. Hybrid has no batch runner; hybrid uses
  solo mixed only.
- Counters/stats: `MoePerfStats` keeps the 2B-2 fields and adds serde-defaulted `preload_ns`/
  `preload_slots`/`preload_bytes` for the one-time eager preload; mixed-call meanings are documented
  in `moe_perf.rs`. Invariant for pure mixed calls with `P>0`: `fast_layers == P * fast_calls`,
  `fast_submits == fast_calls`. `GpuMoe::stats()` folds `fast_hits` into `hits` as before. A
  complete keyspace that failed layer alignment is a partial plan (`layer_aligned=false`,
  `pinned_layers = P < gpu_layers`), so it also runs through mixed solo/batch dispatch with
  `P = gpu_layers - 1` fast layers and `fast_ready` stays false.

## 5. Parity contract (honest)

- `Off`: bit-exact cache invariance for any pool size `>= 1` slot (unchanged; equal split, no
  pinning, no preload, no fast calls).
- `Auto`, complete layer-aligned: unchanged 2B-2 behavior (legacy before complete → fast after;
  deterministic; fast-vs-fast bit-exact across shard layouts; not bit-exact fast vs legacy, worst
  synthetic `4.334e-4`).
- `Auto`, partial pinned: layers `0..P-1` are always device-routed, layers `P..L-1` always
  host-routed legacy. For fixed `P` and shard layout, any dynamic-region size `D >= 1` gives
  bit-exact identical logits across runs/eviction patterns and across shard layouts (fast kernels
  depend only on slot bytes; legacy layers stay cache-invariant). Changing the budget can change
  `P`, which changes the fast/legacy split; **mixed vs all-legacy is not claimed bit-exact**. Mixed
  vs `Off` differs only by existing fast-vs-legacy arithmetic (device `exp`/sum order and kernel
  reductions); tests use the `2e-3` synthetic tolerance plus greedy argmax equality, and measured
  synthetic diffs are far smaller (solo packed f16 `5.13e-6` prefill / `1.20e-5` decode; raw
  `2.4e-7..1.7e-6`; hybrid/multishard/verify bounds all pass). CPU remains semantic oracle via the
  shared routing rules.

## 6. Flags, observability, planner, failure edges

- No new CLI/config flags. `--moe-fast-path auto` (default) now also enables partial pinning when
  the pool fits `>= 1` whole layer plus `>= 1` dynamic slot and routing dims pass
  `moe_fast_dims_ok`; `off` disables partial pinning/preload and the fast path. Help/config docs
  updated (`loki-cli` flag help, `MoeFastPath` docs, serve `ServerConfig` docs).
- `/props.moe_cache` automatically gains `pinned_layers`/`pinned_slots`; `/props.moe_perf` gains
  `preload_ns`/`preload_slots`/`preload_bytes` (serde-defaulted to 0 for legacy JSON). Bench
  (`moe_cache_bench`) prints `pinned_layers`/`pinned_slots` and preload stats, labels partial-auto
  runs, and emits `"phase": "2C-1"`; benchmark timings are unchanged by the observability fields.
- Planner/VRAM: **no math change**. `total_slots = wanted = min(budget/slot_bytes, keys)` and ring
  slots are unchanged; pinning only partitions existing pool slots. Preload reuses
  `pack_scratch`/`shards`, so no new GPU allocations. `moe_fast_params_bytes_upper` and scratch
  lower-bound tests remain valid (doc comments updated and the scratch test asserts a partial
  pinned plan's fast-params capacity fits the existing bound).
- Failure/capacity edges: `wanted <= E` or `E+1 > wanted` → `P=0` equal-split legacy (even Auto);
  `cap_per_shard < E` → no blocks; `gpu_layers == 1` → `P=0`; `n_expert=1` works (`P =
  min(L-1, wanted-1, ...)`). `P` is capped so `pinned_shards <= MAX_MOE_SHARDS` (planner already
  rejected `base_shards > MAX`). A complete keyspace can be partial-pinned when alignment fails
  but `cap_per_shard >= E`; the `cap_per_shard < E` fallback remains legacy. Preload failures abort
  `GpuMoe::new` naming source layer/expert; mid-call legacy-suffix failures poison the cache and
  preserve pinned block slots (tested with acquire/upload/compute and raw-copy hooks).
- Eviction: pinned slots are never in `free_slots` or the LRU list; `pick_victim` only sees dynamic
  slots; dynamic uploads only target dynamic slots (`MoeMiss` from `slot_location`), so pinned bytes
  are write-once. Legacy wave cap uses `dynamic_slots()` to avoid poisoning when `D < n_expert`.
- Poison: `ensure_healthy()` at entry of `forward_moe_core`/`moe_batch_layers`/`run_moe_ffn` still
  fail-stops mixed calls before encoding/KV mutation/counter change; a poison during a later legacy
  layer errors that call as today (position not advanced); subsequent calls fail closed.
- KV/snapshots/persistence: attention/router steps and KV layout are untouched; f16 and int8 KV
  work. Snapshot/restore, prompt-cache reuse/erase and slot snapshots only cover KV/position; the
  expert cache persists across them and remains preloaded. No expert-cache clear API exists.
- Concurrency: preload happens single-threaded before `Arc<GpuShared>` is published. Multiple
  runners share pinned shard regions read-only; their route/fast_params/activations are per-runner.
  Legacy dynamic waves serialize on the cache mutex; fast prefix takes no cache lock after
  `ensure_healthy`. `fast_hits` is atomic.
- Hybrid: pins a prefix of GPU layers (`first_layer..first_layer+P`); works in solo mixed
  `from_hidden`; no batch runner for hybrid.

## 7. File-by-file implementation anchors

| File | Changes |
|---|---|
| `crates/loki-engine/src/moe_cache.rs` | `MoeCachePlan` fields/helpers (`:405`), `plan_expert_cache_storage_pinned` (`:582`, complete-unaligned fall-through + all-shards-nonempty guard), legacy delegate (`:558`), `MoeCacheStats` pinned fields (`:886`), `ExpertCache` static mask/preload/LRU exclusion/wave capacity/`slot_of_key` (`:961`, `:1087`, `:1155`, `:1230`), 8 new CPU tests (`:4179`-`:5641`). |
| `crates/loki-engine/src/gpu_moe.rs` | `TestMoePreloadFailure` thread-local hook (`:185`); `GpuMoe::new` queue param + pinned planner + timed eager preload + `pinned_ready` (`:771`); predicates/`legacy_wave_cap`/`mark_fast_ready_if_complete` (`:1254`); `MoeRunnerState` static blocks for pinned prefix (`:1601`); `forward_moe_mixed` (`:2204`) + dispatch; `moe_batch_mixed` (`:2613`) + dispatch; `run_moe_ffn` wave cap (`:2899`); new `tests_pinned` module with 7 RTX 4080 tests (`:10362`-`:11437`). |
| `crates/loki-engine/src/gpu.rs` | `&shared.queue` passed to `GpuMoe::new`; no other changes. |
| `crates/loki-engine/src/planner.rs` | Doc comments only (`moe_fast_params_bytes_upper`, scratch comment) plus partial-plan bound assertion inside the existing scratch test; no math change. |
| `crates/loki-engine/src/moe_perf.rs` | Mixed-call `fast_*` docs plus `MoePerfStats` (`:25`) `preload_ns`/`preload_slots`/`preload_bytes` (serde-defaulted, `note_preload` at `:207`), covered in the existing accum/serde test. |
| `crates/loki-engine/src/config.rs`, `crates/loki-cli/src/main.rs`, `crates/loki-serve/src/state.rs` | Docs/help wording for `--moe-fast-path auto|off` partial pinning incl. complete-unaligned caches; no new flags. |
| `crates/loki-engine/src/generate.rs` | 1 extended RTX 4080 engine integration test (`:9483`): 3-layer fixture, 1 MiB pool → `P=2, D=5`, Auto vs Off greedy tokens, stats/counters/preload stats, prompt-cache repeat + slot snapshot. |
| `crates/loki-serve/src/lib.rs` | Existing `/props` GPU MoE tests extended with `pinned_layers`/`pinned_slots`/preload-perf assertions plus a partial-pinned F32 engine (`P=1, D=2`) `/props` check; no new test function. |
| `crates/loki-engine/examples/moe_cache_bench.rs` | Label/JSON include `pinned_layers`/`pinned_slots` and startup preload stats; `"phase": "2C-1"`. |
| Unchanged | All WGSL shaders, raw tables, `MoePipelines`, bind-group layouts, param structs, engine/CLI/serve options, dense/paged paths, planner byte math, 28 raw types. |

## 8. Deterministic test plan and results (implemented)

New tests: **16** (8 CPU-only `moe_cache::tests`, 7 RTX 4080
`gpu_moe::tests_ring::tests_pinned`, 1 RTX 4080 `generate` engine integration; planner/serve
assertions extend existing tests). The first 11 landed in the initial implementation commit; the
remaining 5 (2 CPU + 3 GPU) are the independent-audit follow-up additions listed in §10.

CPU-only (`moe_cache::tests`):

1. `partial_plan_pins_prefix_layers_and_shares_shards` — concrete `L=5, E=4, cap=8, wanted=19`
   → `P=4`, shards 3, `shard_slots=[8,8,3]`, blocks `[(0,0),(0,4),(1,0),(1,4)]`,
   `layer_aligned=false`; `L=5, E=4, cap=10, wanted=17` → `[9,8]`, layer 2 expert 0 key 8 maps to
   global slot 9 ≠ key (global 8 is the dynamic slot), block mapping round-trips; property loop
   over `wanted=1..=keys`, caps `{E, E+1, 2E, 10, huge}` and `allow_partial_pin` true/false,
   widened to `(L,E)` configs including `E=1/2`, `L=4..17`, checking sums/caps/disjoint whole-layer
   blocks/dynamic slots/fallback equality with legacy.
2. `partial_plan_pinning_disabled_matches_equal_split_and_fallbacks` — `allow=false` reproduces
   legacy `[7,6,6]`/empty blocks; `wanted<=E`, `cap<E`, `gpu_layers=1`, `E=1`; `MAX_MOE_SHARDS`
   cap case `E=6, cap=10, wanted=160, gpu_layers=27` → `P=16, shard_slots=[10;16]`; complete plan
   still sets `layer_aligned && pinned_layers == gpu_layers`; `cap_per_shard < E` complete
   fallback has no pinned prefix (complete-unaligned with `cap >= E` is covered by test 7).
3. `expert_cache_pinned_blocks_never_evicted_and_lru_oracle` — partial `P=2,D=2`: static slots
   never enter free list/LRU; 300 deterministic waves match a naive 2-slot LRU oracle (slots,
   hits/misses/evictions/waves/resident); pinned keys always resident at dedicated global slots;
   every dynamic miss targets the dynamic shard; `D+1` dynamic wave errors before mutating any
   counter; static hit wave adds hits without touches/evictions; legacy `P=0` plan behavior
   unchanged.
4. `expert_cache_preload_pinned_counts_and_order` — preload returns `P*E` misses in layer/expert
   order, `resident=misses=P*E`, `waves=0`, `pinned_layer_resident` full, free list exactly `D`
   slots; second preload errors without counter changes; pinned hit wave adds hits/no evictions;
   dynamic fill consumes remaining D slots; non-partial plans no-op.
5. `legacy_wave_cap_respects_dynamic_slots` — `min(wave_cap, total)` for layer-aligned/legacy,
   `min(wave_cap, D)` for partial; `D=1` always caps to 1; legacy `P=0` uses total slots.
6. `moe_cache_stats_pinned_serde_defaults_and_roundtrip` — legacy JSON without pinned fields
   deserializes `None` and omits them on serialize; partial stats serialize `Some(P)`/`Some(P*E)`
   and round-trip; legacy plan stats report `Some(0)`.
7. `partial_plan_complete_unaligned_and_pinned_shards_edge_cases` (audit) — complete unaligned
   `L=17,E=128,cap=192,wanted=2176` → `P=16, pinned_slots=2048, D=128`, shards
   `[192,192,128x14]`, all 16 shards nonempty ≤ cap, layer 1 key 128 → global 192 ≠ key, allow=false
   stays legacy equal-split `[182x4,181x8]`; `L=8,E=4,cap=10,wanted=29` → `[9,8,8,4]` with
   `pinned_shards=4 > base_shards=3`, blocks contiguous, layer 2 key 8 → global 9, global 8 is
   dynamic; `L=10,E=4,cap=8,wanted=25` → partial `[8,8,8,1]`/8-slot shard vs legacy
   `[7,6,6,6]`/7-slot shard (shard_bytes differs; total_bytes/upload ring equal); sanity
   `L=8,E=4,cap=10,wanted=32` stays layer-aligned (`[8,8,8,8]`).
8. `expert_cache_preload_maps_slot_not_equal_key` (audit) — `L=5,E=4,cap=10,wanted=17`:
   `slot_static[..8]` + `slot_static[9..]`, free list `[8]`, preload key 8 at `(1,0)`/global 9,
   dynamic keys 16/17 at global 8 `(0,8)` with LRU eviction while key 8 stays at global 9
   (`slot_of_key`), static hit skips LRU touch, dynamic capacity `D=1` error before mutation,
   pinned mapping survives eviction.

RTX 4080 GPU (`tests_pinned`, all skip cleanly with no adapter):

1. `moe_gpu_pinned_partial_solo_matches_legacy_and_counts` — packed f16 `L=3,E=8,P=2,D=2` plus raw
   Q4_K/Q6_K mixed, Q8_0, and low-bit IQ2_S/Q6_K (`P=1,D=2`): startup plan/stats/preload
   assertions (`resident=misses=uploads=P*E`, `uploaded_bytes=P*E*slot`, `waves=0`,
   `pinned_ready`, `fast_prefix_layers=P`, `preload_slots=P*E`, `preload_bytes=P*E*slot`,
   `preload_ns>0`, unchanged after calls; Off preload counters 0), Auto vs Off greedy
   tokens/logits (`<=2e-3`), exact per-decode-token counter deltas (`fast_calls+1, fast_layers+P,
   fast_submits+1, router_syncs+(L-P), ffn_submits+(L-P), wave_submits+(L-P)`), evictions > 0,
   uploads == misses, `uploaded_bytes == misses*slot`, all pinned keys resident at dedicated block
   slots (`slot_of_key`), no poison; Off same budget pinned=0, equal split, legacy counters only,
   zero fast calls; after work `fast_ready` stays false. Measured diffs: packed f16 prefill
   `5.13e-6`/decode `1.20e-5`; Q4_K/Q6_K `9.54e-7`/`1.67e-6`; Q8_0 `2.38e-7`/`2.38e-7`; IQ2_S/Q6_K
   `7.15e-7`/`8.34e-7`.
2. `moe_gpu_pinned_partial_chunked_prefill_verify_and_kv_types_match_legacy` — `L=2,E=8,P=1,D=1`
   with f16 and int8 KV: 40-token chunked prefill (32+8) exact fast/legacy counters and preload
   stats; per-token decode deltas with strict D=1 wave-cap (`legacy_wave_cap()==1`, decode
   wave_submits delta exactly 2 for topk=2 distinct groups), prefill wave delta within per-chunk
   group bounds `4..=2E`, verify rows `1..=8` fresh-runner prefix + verify calls exact per-call
   counters with prefix waves `2..=E`, rows=1 exactly 2, and logits/argmax vs Off; no poison;
   `!fast_ready`/`pinned_ready`/prefix=1 after all work.
3. `moe_gpu_pinned_partial_hybrid_suffix_and_multishard_bit_exact` — 3-layer model with 2 GPU
   layers (`first_layer=1`), `P=1,D=1` hybrid `from_hidden` mixed vs Off with exact per-position
   counters/logits/argmax, pinned resident, preload stats, `!fast_ready`; forced
   `TestMoeShardCapOverride` multi-shard partial plan (`shards=3, shard_slots=[8,8,2], blocks
   [(0,0),(1,0)]`) vs single-shard partial plan (`shards=1, shard_slots=[18], blocks
   [(0,0),(0,8)]`) with the same `P=2,D=2`: all prefill/decode logits bit-exact (`f32::to_bits`),
   concrete layout assertions, exact fast counters, preload stats, `!fast_ready`, no poison.
4. `moe_gpu_pinned_partial_poison_snapshot_and_multislot` — poison fail-stop at entry for
   forward/prefill/verify (position/KV/counters unchanged, stats poisoned); Off same budget equal
   split/zero fast calls; int8 KV `snapshot_kv_prefix`/`restore_kv_prefix` across two shared Auto
   partial contexts bit-exact next-token logits; two concurrent slots on one partial pinned context
   match a single-slot reference (prefix + decode logits `<=2e-3`, greedy argmax equal, no poison,
   no deadlock); pinned keys resident.
5. `moe_gpu_pinned_partial_slot_not_key_matches_legacy_and_counts` (audit) — forced cap=10
   `L=3,E=8,budget=18*slot`: `[10,8]`, blocks `[(0,0),(1,0)]`, layer 1 key 8 → global 10 ≠ key,
   dynamic slots 8/9 at `(0,8)/(0,9)`, layer 1 experts map 10..17; preload stats, Auto vs Off
   parity/counters/evictions/pinned residency (mapping checked), Off `[9,9]` equal split; diff
   `5.13e-6` prefill / `1.20e-5` decode.
6. `moe_gpu_pinned_partial_preload_failure_names_layer_expert_and_aborts` (audit) — cfg(test)
   thread-local `TestMoePreloadFailure` in hybrid 3-layer/2-GPU-layer context (`first_layer=1`):
   fail after 1 slot → `GpuShared::new`/`GpuMoe::new` Err contains
   `MoE pinned expert preload failed`, `layer 1 expert 1`, and marker; next load without hook
   succeeds with full preload/stats/pinned residency; fail-first-slot (`skip=0`) names
   `layer 1 expert 0`; hook resets after guard drop.
7. `moe_gpu_pinned_partial_midcall_failure_poisons_and_preserves_pinned` (audit) — packed
   `fail_after_acquire`, `fail_before_compute_submit` and raw Q8_0 `copy_failure_after` on partial
   `P=1,D=1` contexts: error contains marker, position stays 0, pinned-prefix encoder counters
   (`fast_calls+1, fast_layers+1, fast_submits+1, router_syncs+1`, no `ffn_submits`/`wave_submits`)
   exact, `stats.poisoned` contains marker, pinned keys still resident at block slots
   (`slot_of_key`), next forward/prefill/verify fail closed with unchanged counters/position.

Engine integration (`generate.rs`): `moe_gpu_pinned_partial_fast_path_engine_and_prompt_cache` —
3-layer tiny fixture with 1 MiB pool → `slots=21/24, P=2, D=5, pinned_slots=16`; Auto startup
stats preload (`resident=misses=uploads=16, waves=0`) and preload perf
(`preload_slots=16, preload_bytes=16*49152, preload_ns>0`, unchanged after calls), Off
`pinned_layers=Some(0)`, `pinned_slots=Some(0)`, resident/misses/uploads/preload 0; Auto vs Off
greedy tokens equal; counters `fast_layers == 2*fast_calls`, `fast_submits == fast_calls`,
`router_syncs == ffn_submits == fast_calls`; prompt-cache repeat reuse + slot snapshot
save/erase/restore reuse all token-equal and fast counters advance; evictions > 0, uploads ==
misses, no poison.

Serve `/props`: existing `props_reports_moe_cache_only_for_gpu_moe_engine` asserts complete-plan
`pinned_layers=2, pinned_slots=16` and zero preload perf/last counters, and adds a partial-pinned
F32 engine (`slots=10/16, P=1, pinned_slots=8, D=2, resident=misses=uploads=8, waves=0`) asserting
the JSON fields plus `/props.moe_perf` `preload_slots=8`, `preload_bytes=8*slot_bytes`,
`preload_ns>0`; raw `/props` test asserts `pinned_layers=2, pinned_slots=16` and zero preload
fields too. `moe_perf::tests::perf_accum_counts_ns_and_serde_roundtrip` (extended) covers
`note_preload` counts, JSON fields, and legacy JSON defaulting preload fields to 0.

Verification totals (merged tree after Phase 2C-1 + batch-3 + batch-3 follow-ups):

- `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets` and
  `cargo check -p loki-engine --features fixtures --all-targets` zero warnings.
- `cargo test --workspace`: **585 unit/integration tests passed + 2 `loki-io` doctests = 587
  passing test cases, 2 ignored helpers** (engine 356 passed + 1 ignored; GGUF 74 unit + 1
  integration passed + 1 ignored microbenchmark; CLI 13; tokenizer 7; registry 4; server 56;
  loki-io 74). RTX 4080: zero skips. `LOKI_GPU_ADAPTER=__no_such_adapter__`: all pass with **91
  skip lines** (82 prior + 8 new 2C-1 GPU tests + 1 batch-3 follow-up full-scale GPU test;
  batch-3 itself adds 3 CPU-only tests), including all 8 new CPU-only 2C-1 tests and batch-3's
  CPU-only tests.
- `cargo build --release -p loki-cli` and `cargo build --release -p loki-engine --features
  fixtures --examples` succeed.
- Dense/paged regression (release `loki.exe`, RTX 4080): Qwen2.5-0.5B-Instruct Q4_K_M GPU f16 ctx
  512 greedy prompt `The capital of France is`, 32-token stdout byte-identical to baseline SHA-256
  `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` (296-byte UTF-16LE); paged
  16-token smoke (`--kv-page-dir <tmp> --kv-pool-mib 16`) byte-identical to dense 16-token output
  (158 bytes).

## 9. Synthetic measurement (`moe_cache_bench`, release, RTX 4080 Vulkan)

Mid preset (8 layers x 32 experts top-4, raw Q4_K/Q6_K, ~1.02 MB/slot, 256 keys), prompt length 32,
decode 16, context 512, 3 runs after 1 warmup, partial cache fractions 50% (`slots=128`, `P=3`,
`pinned_slots=96`, `D=32`) and 25% (`slots=64`, `P=1`, `pinned_slots=32`, `D=32`), Auto vs Off.
Synthetic-labeled only; no real MoE checkpoint claims.

| Mode | Frac | Config | Wall/prompt median | Pure decode | E2E tokens/s | Tokens vs Off | Fast counters |
|---|---:|---|---:|---:|---:|---|---|
| prefill | 50% | Auto | **30.70 ms** | — | 32.6 | identical (`[34]`) | calls 4, layers 12 (`3*4`), submits 4, router/ffn/wave 20 |
| prefill | 50% | Off | 39.02 ms | — | 25.6 | baseline | fast 0, router/ffn/wave 32 |
| prefill | 25% | Auto | **36.80 ms** | — | 27.2 | identical (`[34]`) | calls 4, layers 4 (`1*4`), submits 4, router/ffn/wave 28 |
| prefill | 25% | Off | 39.86 ms | — | 25.1 | baseline | fast 0, router/ffn/wave 32 |
| decode | 50% | Auto | **83.88 ms** (prompt 30.99) | 303.4 tok/s | 190.8 | identical | calls 64, layers 192 (`3*64`), submits 64, router/ffn/wave 320 |
| decode | 50% | Off | 85.05 ms (prompt 35.82) | 325.0 tok/s | 188.1 | baseline | fast 0, router/ffn/wave 512 |
| decode | 25% | Auto | **98.52 ms** (prompt 36.00) | 256.3 tok/s | 162.4 | identical | calls 64, layers 64 (`1*64`), submits 64, router/ffn/wave 448 |
| decode | 25% | Off | 100.62 ms (prompt 39.83) | 263.2 tok/s | 159.0 | baseline | fast 0, router/ffn/wave 512 |

Honest reading: tokens are identical in every case; prefill wall time improves (1.27x at 50%,
1.08x at 25%) because pinned layers no longer do per-layer host router syncs; overall decode wall
and E2E tok/s improve modestly (~1.4–2.1%) because prefill is part of the run, while **pure
decode** is slightly slower at these cache fractions (303.4 vs 325.0 tok/s at 50%, 256.3 vs 263.2 at
25%). The tradeoff is visible in the counters: partial pinning shrinks the dynamic pool (`D=32` vs
128/64 total slots for Off), so the remaining legacy layers have fewer dynamic slots and cause more
dynamic misses/evictions (Auto cache_after 1614 misses/1486 evictions vs Off 1461/1333 at 50%;
2125/2061 vs 2039/1975 at 25%). This is a synthetic smoke metric, not a real-checkpoint or
end-to-end performance claim; `Off` remains available and avoids the startup preload cost. The
audit follow-up did not change hot-path code, so these timings are unchanged; bench JSON/label now
also expose the run's startup `preload_ns`/`preload_slots`/`preload_bytes` (Auto only; Off zeros).
Follow-up smoke on the same mid fixture: 50% Auto (`P=3`) preloaded 96 slots / 97,910,784 B in
~38.9-40.3 ms; 25% Auto (`P=1`) preloaded 32 slots / 32,636,928 B in ~13.6-13.8 ms; Off reported
0/0/0 (single-run confirmations, not new timing-table claims).

## 10. Independent-audit follow-up (post-`aabb1f9`)

The independent audit found no Critical/High defects (exhaustive Python plan simulation over
`E=1..16, L=1..9`, caps and both `allow` values had zero invariant violations; static mask/LRU/
preload, GPU preload, mixed solo/batch flow, wave cap and counters checked out). All Medium/Low
findings were addressed in a follow-up commit on `feat/moe-2c-pinned`:

- **M1 complete-unaligned keyspace now partial-pinnable:** planner condition is now
  `else if allow_partial_pin`; a complete pool that fails layer alignment (e.g.
  `L=17,E=128,cap=192,wanted=2176`, `aligned_shards=17 > 16`) falls through to the prefix formula
  (`P=16, D=128`; `cap_per_shard >= E` guard preserves the `cap < E` legacy fallback; candidate
  acceptance also checks every shard `>= 1`). Added exact planner test + widened property sweep
  (`E=1/2`, larger `L`) + `pinned_shards > base_shards` and `base_shards > pinned_shards`
  (extra-shard fill) cases; updated docs/tests that assumed all complete-unaligned fallbacks have
  zero pinned layers. Note `L=8,E=4,cap=10,wanted=32` is actually layer-aligned (tested as a sanity
  assertion); the complete-unaligned example uses `L=17,E=128,cap=192`.
- **M2 slot != key execution coverage:** added CPU cache/preload/LRU test on
  `L=5,E=4,cap=10,wanted=17` (key 8 at `(1,0)`/global 9, dynamic global 8 `(0,8)`, LRU stays on
  global 8, mapping survives eviction, `D=1` capacity error) and GPU test with `cap=10` on
  `L=3,E=8,budget=18*slot` (`[10,8]`, layer 1 key 8 → global 10 ≠ key) with Auto vs Off parity,
  preload stats, exact counters, evictions, and pinned residency/mapping.
- **M3 eager preload failure path:** added cfg(test)-only thread-local RAII hook
  `TestMoePreloadFailure::after_slots` in the preload loop; test fails after 1 slot and on the
  first slot, asserts `GpuShared::new` (`GpuMoe::new`) returns an error naming source
  `layer 1 expert N` (hybrid `first_layer=1`), and verifies the next load without the hook
  succeeds with full preload/residency (no partial context published; parallel tests unaffected).
- **L4 preload observability:** `GpuMoe::new` times eager preload and `MoePerfStats` gains
  serde-defaulted, always-collected `preload_ns`/`preload_slots`/`preload_bytes` via
  `MoePerfAccum::note_preload`; `/props.moe_perf`, bench JSON/label and engine/GPU/serve tests
  assert them (0 for Off/non-partial). Docs document the worst-case `P*E*slot_bytes` cost
  (bounded by pool budget) and `--moe-fast-path off` as the avoidance.
- **L5 shard layout docs:** planner doc/design/GPU docs now state that pinning recomputes
  `shards`/`shard_slots`/`shard_bytes` (concrete `[8,8,8,1]` vs `[7,6,6,6]` example) while only
  `total_slots`/`total_bytes`/upload-ring fields are unchanged.
- **L6 stale wording:** `EngineOptions.moe_fast_path` doc, `MoeFastPath` doc, `moe_perf.rs` module
  doc, `MoeRunnerState` static-block comment, CLI/serve help, REFERENCE CLI excerpt, and historical
  “partial-cache stays legacy” test lists now describe complete+partial fast paths and qualify the
  legacy case as ineligible (`P=0`).
- **L7 `P=0` Auto test assertions:** `moe_gpu_fast_ineligible_partial_cache_stays_legacy` now
  asserts `pinned_layers=0`, `pinned_slots=0`, empty blocks, `!pinned_ready()`,
  `fast_prefix_layers(cfg)==0`, `legacy_wave_cap()==total_slots`, stats pinned `Some(0)` and zero
  preload stats; adds `cap<E` complete fallback and `gpu_layers==1` partial cases with the same
  assertions and legacy-only counters.
- **L8 mid-call poison:** new GPU test exercises packed `fail_after_acquire`,
  `fail_before_compute_submit` and raw `copy_failure_after` on partial contexts after the pinned
  prefix encoder submits; asserts error marker, position unchanged, exact fast/router deltas, no
  legacy FFN/wave submit, poisoned stats, pinned keys still at dedicated block slots, and next
  calls fail closed with unchanged counters.
- **L9 property/edge planner coverage:** added `L=8,E=4,cap=10,wanted=29` → `shards=4,
  shard_slots=[9,8,8,4]`, `L=10,E=4,cap=8,wanted=25` → `[8,8,8,1]`, complete-unaligned case and
  widened property sweeps (`E=1/2`, `L=1..17`, caps).
- **L10 strict D=1 wave assertions:** decode tokens assert exactly 2 waves (topk=2 distinct
  experts at cap 1), prefill chunk delta in `4..=2*n_expert`, verify prefix in
  `2..=n_expert`, verify rows=1 exactly 2; plus optional `!fast_ready()` assertions after waves/
  evictions in solo/chunked/hybrid/multishard tests.

## 11. Remaining deferred 2C candidates

- **2C-2 multi-pair/multi-token weight reuse:** `moe_batch_fast`/`moe_batch_mixed` still dispatch
  one workgroup per pair (`grid z = b*topk`); repeated experts re-read and re-decode weights per
  pair. A legacy-only first increment could add multi-row `gate_up_rows`/`down_rows` entries
  (reusing one weight decode across R token rows with the same pair-indexed output so `combine` is
  unchanged); fast-path bucket grouping needs device-side grouping/prefix sums and is riskier.
  Deferred.
- **2C-3 MoE multi-slot decode batching:** `try_enable_md` still returns for MoE; MoE MD needs
  shared KV arena/attention integration, cross-slot barriers, and cross-slot expert grouping.
  Deferred.
- LFU/prefetch/prediction/disk tier, dynamic pin-count policy or non-prefix layer selection, raw
  kernels for remaining GGML types beyond 28 (only legacy repacked SIMD-layout variants and
  non-quant float/int remain), real-architecture adapters (shared experts,
  sigmoid/group routing, MLA, dense lead layers, per-layer expert widths), and real-checkpoint
  MoE benchmarks remain deferred. No planner VRAM math change or new buffers were introduced.
