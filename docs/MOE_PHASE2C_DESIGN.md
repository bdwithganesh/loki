# MoE Phase 2C-1 Design — Layer-Pinned Partial Fast Path

Status: **implemented** on branch `feat/moe-2c-pinned` (based on master `27ddc15`; blueprint
grounded in `d5565d6`, whose plan/cache/fast-path code was unchanged by the batch-2 raw-type
merge). This document is both the design blueprint and the implementation record. Phase 2C-1 adds
a layer-pinned partial fast path under the existing `--moe-fast-path auto|off`; it does **not**
change WGSL shaders, raw quant tables, bind-group/parameter layouts, dense/paged paths, planner
VRAM math, autosave/persistence, or the 24 supported raw expert types.

## 1. Summary

Before 2C-1 the device-routed fast path was all-or-nothing: `fast_plan_eligible` required
`plan.layer_aligned`, which only exists when the entire `gpu_layers * n_expert` keyspace fits in
the expert pool. Partial-cache workloads therefore stayed on the host-routed legacy path forever.

2C-1 pins a deterministic prefix of GPU layers `0..P-1` into dedicated static expert blocks when
the full keyspace does not fit but at least one whole layer plus one dynamic slot fits. The pinned
prefix is eagerly preloaded at `GpuMoe::new`, runs device-routed from token 0 (zero host syncs and
no cache lock for the pinned prefix), and the remaining layers `P..L-1` run the unchanged
host-routed legacy loop over the remaining `D >= 1` dynamic LRU slots. The existing `moe_route.wgsl`,
`gate_up_dev`/`down_dev`, and `combine` pipelines/bind groups/parameter blocks are reused as-is;
pinning only partitions existing pool slots (no new GPU buffers or VRAM).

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

- `wanted == keys`: complete layer-aligned path. On success `pinned_layers = gpu_layers`,
  `pinned_slots = keys`; on fallback (`cap_per_shard < n_expert`, etc.) `pinned_layers =
  pinned_slots = 0`, empty blocks.
- `wanted < keys && allow_partial_pin`: `e = n_expert`, `max_layers_per_shard = cap_per_shard / e`
  (requires `cap_per_shard >= e`); `P = min((wanted - 1) / e, gpu_layers - 1, MAX_MOE_SHARDS *
  max_layers_per_shard)`. `pinned_shards = ceil(P / max_layers_per_shard)`, `shards =
  max(base_shards, pinned_shards)` (`<= MAX_MOE_SHARDS`); layers are distributed evenly over
  shards `0..pinned_shards` (`base + (s < rem)`), `local_base = k * e`, contiguous whole layers
  in one shard; `shard_slots[s] = layers_s * e`, then the dynamic remainder `D = wanted - P*e >= 1`
  fills sequentially into remaining shard capacity (`take = min(d_rem, cap_per_shard -
  shard_slots[s])`). `pinned_layers = P`, `pinned_slots = P*e`, `layer_aligned = false`.
  `shard_bytes`/`total_bytes`/`upload_ring_*` are unchanged.
- Global slot index may differ from key for pinned layers. Example `L=5, E=4, cap=10,
  wanted=17`: `shard_slots = [9, 8]`; layer 2 block is `(shard 1, local 0)` = global slot 9 while
  its key is 8, and global slot 8 is the dynamic slot in shard 0 local 8. All cache/device code uses
  the block mapping, never `slot == key`.

`GpuMoe::new` passes `allow_partial_pin = fast_path == MoeFastPath::Auto &&
moe_fast_dims_ok(cfg)`. `--moe-fast-path off` therefore disables partial pinning/preload and keeps
the equal-split LRU plan.

## 3. Expert cache, pinning, preload, readiness (`moe_cache.rs`, `gpu_moe.rs`)

`ExpertCache` (`moe_cache.rs:950`) adds `slot_static: Vec<bool>` and `pinned_layer_resident:
Vec<u32>`:

- `new` marks static slots from the pinned layer blocks (`global_slot = shard_slot_base +
  local_base + expert`). `free_slots` is `(0..total_slots).rev().filter(!static)`, preserving the
  exact legacy free-slot order when there are no pinned layers. Static slots are never linked into
  the LRU list (`push_front`/`touch` are skipped) and never in `free_slots`.
- `insert_new` (`moe_cache.rs:1076`): keys in a pinned layer use `plan.pinned_global_slot(layer,
  expert)`, validate static/unoccupied, increment `resident`/`pinned_layer_resident[layer]`, set
  `key_slot`/`slot_key`/`slot_pin`, and return without a free-list pop or victim. Other keys keep
  the existing free-list/LRU path; `pick_victim` can only see dynamic slots.
- `acquire_wave` (`moe_cache.rs:1144`): early capacity check uses `total_slots` for layer-aligned
  complete plans and `dynamic_slots()` for non-aligned plans (`keys.len() > dynamic_slots()` is
  rejected before mutating `wave_gen`/counters); static hits skip LRU `touch`.
- `preload_pinned()` (`moe_cache.rs:1219`): no-op unless `is_partial_pinned`; inserts every pinned
  layer/expert via `insert_new(key, 0)`, increments `misses`, returns misses in layer/expert order
  from `slot_location`; `waves` stays 0; calling twice errors on occupied static slots.
- `legacy_wave_cap()` on `GpuMoe` (`gpu_moe.rs:1230`) = `plan.legacy_wave_cap(wave_cap) =
  wave_cap.min(if layer_aligned { total_slots } else { dynamic_slots }.max(1))`, used by
  `run_moe_ffn` (`gpu_moe.rs:2832`). This prevents a legacy layer with more unique experts than
  `D` from pinning every dynamic slot and poisoning the cache. `keys_scratch` already resizes on
  demand.
- `MoeCacheStats` (`moe_cache.rs:875`) adds optional serde-defaulted `pinned_layers: Option<u32>`
  and `pinned_slots: Option<u32>` filled from the plan in `ExpertCache::stats()` (`Some(0)` for
  legacy equal-split plans, `Some(gpu_layers)`/`Some(keys)` for complete plans, `Some(P)`/
  `Some(P*e)` for partial pinned plans). Legacy JSON without these fields deserializes as `None`.

**Eager preload** in `GpuMoe::new` (`gpu_moe.rs:721`; now takes `queue: &wgpu::Queue`; only call
site `gpu.rs`): after shards/cache exist, a partial pinned plan calls `cache.preload_pinned()`, then
packs/copies every pinned expert (`source_layer = first_layer + key / n_expert`, `expert = key %
n_expert`) using the existing `pack_expert`/`copy_expert_raw` and `pack_scratch`, writes it with
`queue.write_buffer` into its dedicated shard/local slot, and calls `cache.note_upload(slot_bytes)`.
Any error returns `Err("MoE pinned expert preload failed (layer L expert E): ...")` from
`GpuMoe::new` and aborts context creation. No extra GPU buffers are allocated. Rationale: lazy
per-layer readiness would rarely engage on short runs (e.g. `E=128, topk=8` rarely visits every
expert of a layer); eager preload makes pinned layers fast from token 0 deterministically. Cost is
a one-time startup copy of `P*E*slot_bytes`; `Off` avoids it.

Readiness/predicates (`gpu_moe.rs:1186`):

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
- Solo mixed (`GpuRunner::forward_moe_mixed`, `gpu_moe.rs:2137`; dispatched from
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
- Batch mixed (`GpuRunner::moe_batch_mixed`, `gpu_moe.rs:2546`; dispatched from `moe_batch_layers`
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
- Counters/stats: `MoePerfStats` shape is unchanged; mixed-call meanings are documented in
  `moe_perf.rs`. Invariant for pure mixed calls with `P>0`: `fast_layers == P * fast_calls`,
  `fast_submits == fast_calls`. `GpuMoe::stats()` folds `fast_hits` into `hits` as before.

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
- `/props.moe_cache` automatically gains `pinned_layers`/`pinned_slots`; `MoePerfStats` JSON shape
  is unchanged. Bench (`moe_cache_bench`) prints `pinned_layers`/`pinned_slots`, labels partial-auto
  runs, and emits `"phase": "2C-1"`.
- Planner/VRAM: **no math change**. `total_slots = wanted = min(budget/slot_bytes, keys)` and ring
  slots are unchanged; pinning only partitions existing pool slots. Preload reuses
  `pack_scratch`/`shards`, so no new GPU allocations. `moe_fast_params_bytes_upper` and scratch
  lower-bound tests remain valid (doc comments updated and the scratch test asserts a partial
  pinned plan's fast-params capacity fits the existing bound).
- Failure/capacity edges: `wanted <= E` or `E+1 > wanted` → `P=0` equal-split legacy (even Auto);
  `cap_per_shard < E` → no blocks; `gpu_layers == 1` → `P=0`; `n_expert=1` works (`P =
  min(L-1, wanted-1, ...)`). `P` is capped so `pinned_shards <= MAX_MOE_SHARDS` (planner already
  rejected `base_shards > MAX`). Preload failures abort `GpuMoe::new` naming layer/expert.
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
| `crates/loki-engine/src/moe_cache.rs` | `MoeCachePlan` fields/helpers (`:405`), `plan_expert_cache_storage_pinned` (`:579`), legacy delegate (`:558`), `MoeCacheStats` pinned fields (`:875`), `ExpertCache` static mask/preload/LRU exclusion/wave capacity (`:950`, `:1076`, `:1144`, `:1219`), 6 new CPU tests (`:4160`–`:5083`). |
| `crates/loki-engine/src/gpu_moe.rs` | `GpuMoe::new` queue param + pinned planner + eager preload + `pinned_ready` (`:721`); predicates/`legacy_wave_cap`/`mark_fast_ready_if_complete` (`:1186`); `MoeRunnerState` static blocks for pinned prefix (`:1534`); `forward_moe_mixed` (`:2137`) + dispatch; `moe_batch_mixed` (`:2546`) + dispatch; `run_moe_ffn` wave cap (`:2832`); new `tests_pinned` module with 4 RTX 4080 tests (`:10171`–`:10712`). |
| `crates/loki-engine/src/gpu.rs` | `&shared.queue` passed to `GpuMoe::new`; no other changes. |
| `crates/loki-engine/src/planner.rs` | Doc comments only (`moe_fast_params_bytes_upper`, scratch comment) plus partial-plan bound assertion inside the existing scratch test; no math change. |
| `crates/loki-engine/src/moe_perf.rs` | Doc comments for mixed-call `fast_*` counters; no shape/code change. |
| `crates/loki-engine/src/config.rs`, `crates/loki-cli/src/main.rs`, `crates/loki-serve/src/state.rs` | Docs/help wording for `--moe-fast-path auto|off` partial pinning; no new flags. |
| `crates/loki-engine/src/generate.rs` | 1 new RTX 4080 engine integration test (`:9481`): 3-layer fixture, 1 MiB pool → `P=2, D=5`, Auto vs Off greedy tokens, stats/counters, prompt-cache repeat + slot snapshot. |
| `crates/loki-serve/src/lib.rs` | Existing `/props` GPU MoE tests extended with `pinned_layers`/`pinned_slots` assertions plus a partial-pinned F32 engine (`P=1, D=2`) `/props` check; no new test function. |
| `crates/loki-engine/examples/moe_cache_bench.rs` | Label/JSON include `pinned_layers`/`pinned_slots`; `"phase": "2C-1"`. |
| Unchanged | All WGSL shaders, raw tables, `MoePipelines`, bind-group layouts, param structs, engine/CLI/serve options, dense/paged paths, planner byte math, 24 raw types. |

## 8. Deterministic test plan and results (implemented)

New tests: **11** (6 CPU-only `moe_cache::tests`, 4 RTX 4080 `gpu_moe::tests_ring::tests_pinned`,
1 RTX 4080 `generate` engine integration; planner/serve assertions extend existing tests).

CPU-only (`moe_cache::tests`):

1. `partial_plan_pins_prefix_layers_and_shares_shards` — concrete `L=5, E=4, cap=8, wanted=19`
   → `P=4`, shards 3, `shard_slots=[8,8,3]`, blocks `[(0,0),(0,4),(1,0),(1,4)]`,
   `layer_aligned=false`; `L=5, E=4, cap=10, wanted=17` → `[9,8]`, layer 2 expert 0 key 8 maps to
   global slot 9 ≠ key (global 8 is the dynamic slot), block mapping round-trips; property loop
   over `wanted=1..=keys`, caps `{E, E+1, 2E, 10, huge}` and `allow_partial_pin` true/false
   checking sums/caps/disjoint whole-layer blocks/dynamic slots/fallback equality with legacy.
2. `partial_plan_pinning_disabled_matches_equal_split_and_fallbacks` — `allow=false` reproduces
   legacy `[7,6,6]`/empty blocks; `wanted<=E`, `cap<E`, `gpu_layers=1`, `E=1`; `MAX_MOE_SHARDS`
   cap case `E=6, cap=10, wanted=160, gpu_layers=27` → `P=16, shard_slots=[10;16]`; complete plan
   still sets `layer_aligned && pinned_layers == gpu_layers`; complete fallback has no pinned
   prefix.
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

RTX 4080 GPU (`tests_pinned`, all skip cleanly with no adapter):

1. `moe_gpu_pinned_partial_solo_matches_legacy_and_counts` — packed f16 `L=3,E=8,P=2,D=2` plus raw
   Q4_K/Q6_K mixed, Q8_0, and low-bit IQ2_S/Q6_K (`P=1,D=2`): startup plan/stats/preload
   assertions (`resident=misses=uploads=P*E`, `uploaded_bytes=P*E*slot`, `waves=0`,
   `pinned_ready`, `fast_prefix_layers=P`), Auto vs Off greedy tokens/logits (`<=2e-3`), exact
   per-decode-token counter deltas (`fast_calls+1, fast_layers+P, fast_submits+1, router_syncs+(L-P),
   ffn_submits+(L-P), wave_submits+(L-P)`), evictions > 0, uploads == misses,
   `uploaded_bytes == misses*slot`, all pinned keys resident, no poison; Off same budget pinned=0,
   equal split, legacy counters only, zero fast calls. Measured diffs: packed f16 prefill
   `5.13e-6`/decode `1.20e-5`; Q4_K/Q6_K `9.54e-7`/`1.67e-6`; Q8_0 `2.38e-7`/`2.38e-7`; IQ2_S/Q6_K
   `7.15e-7`/`8.34e-7`.
2. `moe_gpu_pinned_partial_chunked_prefill_verify_and_kv_types_match_legacy` — `L=2,E=8,P=1,D=1`
   with f16 and int8 KV: 40-token chunked prefill (32+8) exact fast/legacy counters, per-token
   decode deltas, `D=1` wave-cap stress (`legacy_wave_cap()==1`, wave_submits 1–2 per token) with
   no poison, verify rows `1..=8` fresh-runner prefix + verify calls exact per-call counters and
   logits/argmax vs Off.
3. `moe_gpu_pinned_partial_hybrid_suffix_and_multishard_bit_exact` — 3-layer model with 2 GPU
   layers (`first_layer=1`), `P=1,D=1` hybrid `from_hidden` mixed vs Off with exact per-position
   counters/logits/argmax and pinned resident; forced `TestMoeShardCapOverride` multi-shard partial
   plan (`shards=3, shard_slots=[8,8,2], blocks [(0,0),(1,0)]`) vs single-shard partial plan
   (`shards=1, shard_slots=[18], blocks [(0,0),(0,8)]`) with the same `P=2,D=2`: all prefill/decode
   logits bit-exact (`f32::to_bits`), concrete layout assertions, exact fast counters, no poison.
4. `moe_gpu_pinned_partial_poison_snapshot_and_multislot` — poison fail-stop at entry for
   forward/prefill/verify (position/KV/counters unchanged, stats poisoned); Off same budget equal
   split/zero fast calls; int8 KV `snapshot_kv_prefix`/`restore_kv_prefix` across two shared Auto
   partial contexts bit-exact next-token logits; two concurrent slots on one partial pinned context
   match a single-slot reference (prefix + decode logits `<=2e-3`, greedy argmax equal, no poison,
   no deadlock); pinned keys resident.

Engine integration (`generate.rs`): `moe_gpu_pinned_partial_fast_path_engine_and_prompt_cache` —
3-layer tiny fixture with 1 MiB pool → `slots=21/24, P=2, D=5, pinned_slots=16`; Auto startup
stats preload (`resident=misses=uploads=16, waves=0`), Off `pinned_layers=Some(0)`,
`pinned_slots=Some(0)`, resident/misses/uploads 0; Auto vs Off greedy tokens equal; counters
`fast_layers == 2*fast_calls`, `fast_submits == fast_calls`, `router_syncs == ffn_submits ==
fast_calls`; prompt-cache repeat reuse + slot snapshot save/erase/restore reuse all token-equal
and fast counters advance; evictions > 0, uploads == misses, no poison.

Serve `/props`: existing `props_reports_moe_cache_only_for_gpu_moe_engine` asserts complete-plan
`pinned_layers=2, pinned_slots=16` and adds a partial-pinned F32 engine (`slots=10/16, P=1,
pinned_slots=8, D=2, resident=misses=uploads=8, waves=0`) asserting the JSON fields; raw `/props`
test asserts `pinned_layers=2, pinned_slots=16` too.

Verification totals (this branch):

- `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets` and
  `cargo check -p loki-engine --features fixtures --all-targets` zero warnings.
- `cargo test --workspace`: **576 unit/integration tests passed + 2 `loki-io` doctests = 578
  passing test cases, 2 ignored helpers** (engine 347 passed + 1 ignored; GGUF 74 unit + 1
  integration passed + 1 ignored microbenchmark; CLI 13; tokenizer 7; registry 4; server 56;
  loki-io 74). RTX 4080: zero skips. `LOKI_GPU_ADAPTER=__no_such_adapter__`: all pass with **87
  skip lines** (82 prior + 5 new GPU tests), including all 6 new CPU-only tests.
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
end-to-end performance claim; `Off` remains available and avoids the startup preload cost.

## 10. Remaining deferred 2C candidates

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
  kernels for remaining GGML types beyond 24, real-architecture adapters (shared experts,
  sigmoid/group routing, MLA, dense lead layers, per-layer expert widths), and real-checkpoint
  MoE benchmarks remain deferred. No planner VRAM math change or new buffers were introduced.
