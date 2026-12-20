# MoE Hybrid GPU Execution + Host-Authoritative Expert Cache (Phase 1)

Status: **implemented in `feat/moe-gpu`** (Phase 1). Covers existing `qwen3moe` and `mixtral`
semantics on the GPU backend for the existing GPU weight formats `f16`, `f32`, and `q8_0` from GGUF
sources including `F32`/`Q8_0`/`Q4_K` (and any other live GGUF tensor type that Loki's CPU
dequantizers support). The target large MoE checkpoints (DeepSeek / MiMo / MiniMax / GLM / Qwen4)
are not downloaded yet; verification is against synthetic tiny MoE fixtures whose weights come from
the same GGUF builder/quantizers a real checkpoint uses. Everything below is deliberately explicit
about what Phase 1 does **not** do yet.

## Design summary

```
token(s) ──► GPU embedding / attention layers ──► GPU router matvec (ffn_gate_inp.weight)
                                                        │ copy n_expert logits to readback buffer
                                                        ▼
                                              host readback (map + poll)
                                                        │
                                         moe::plan_layer_routes (shared Rust routing)
                                                        │
                     ┌──────────────────────────────────┴──────────────────────────────────┐
                     │ host-authoritative LRU ExpertCache (sharded GPU expert pool, mutex)  │
                     │  per wave of ≤ wave_cap groups: acquire/pin slots → pack+upload      │
                     │  misses from GGUF mmap → encode gate_up/down (+combine) → submit    │
                     └──────────────────────────────────┬──────────────────────────────────┘
                                                        ▼
                                        GPU expert kernels ↔ activations
                                                        ▼
                                   GPU combine → residual add + next RMSNorm
```

### 1. Shared routing semantics (`crates/loki-engine/src/moe.rs`)

- `softmax_in_place` (shared by CPU attention and routing) has documented deterministic
  non-finite semantics: any NaN -> all zeros; otherwise any `+inf` entries share the probability
  mass equally (other entries zero); otherwise no finite maximum (all `-inf`) -> zeros; otherwise
  standard finite max-subtraction softmax (`-inf` contributes 0).
- `route_logits(logits, top_k, out)`: if any logit in the row is NaN the whole row is zeroed
  before softmax, so softmax is uniform (`1/n_expert`); ranking uses `total_cmp` with a
  deterministic lower-expert-index tie-break and truncates to `min(top_k, n_expert)`. For
  `top_k > 0`, after truncation only the lowest `min(top_k, n_expert)` expert indices are selected,
  each with equal renormalized weight `1/min(top_k, n_expert)` (NaN never reaches weights).
  Otherwise softmax runs in place and kept weights are renormalized by their positive sum.
  Conditioned finite rows behave identically to the previous CPU routing.
- `plan_layer_routes(router_logits, tokens, n_expert, top_k) -> MoeLayerRoutes`: routes every token,
  then groups `(token, expert)` pairs by ascending expert and ascending token within a group.
  `token_ids` is in grouped pair order; `pair_of`/`weights` are indexed `[token*topk + rank]`;
  `groups` lists non-empty experts with contiguous `pair_start .. pair_start + pair_len`.
- The CPU `forward.rs` MoE path shares the exact same routing rule: single-token decode calls
  `route_logits`, while the grouped batch prefill/verify/hybrid-prefix path (`cpu_moe.rs`, see
  `docs/MOE_CPU.md`) calls `plan_layer_routes` on exact batched router logits. GPU logits are
  copied to the host and routed by `plan_layer_routes`.

### 2. Expert slot layout, cache plan, LRU, packing (`crates/loki-engine/src/moe_cache.rs`)

- `ExpertSlotLayout::new(cfg, format)`: validates width constraints for expert matrices:
  - `F16`: `n_embd` and `n_ff_expert` must be even;
  - `Q8_0`: both must be divisible by 32;
  - `F32`: any width.
  A slot stores gate `[n_ff_expert, n_embd]`, up `[n_ff_expert, n_embd]`, down
  `[n_embd, n_ff_expert]` contiguously; all offsets are u32 words.
  `row_words_embd` / `row_words_ff` (F16: cols/2, F32: cols, Q8_0: (cols/32)*9), `gate_words`,
  `up_words`, `down_words`, `slot_words`, `slot_bytes`.
- `plan_expert_cache(cfg, format, gpu_layers, cache_budget_bytes, MoePoolLimits)`:
  - `wanted = min(cache_budget_bytes / slot_bytes, keys)` where `keys = gpu_layers * n_expert`,
    capped so at most `MAX_MOE_SHARDS = 16` shards of `min(max_buffer_size,
    max_storage_buffer_binding_size) / slot_bytes` slots are needed.
  - `shards = ceil(wanted / cap_per_shard)`; slots are distributed **exactly** across shards:
    `shard_slots[s] = floor(wanted / shards) + (s < wanted % shards)` so
    `sum(shard_slots) == total_slots == wanted`, every shard has `1..=cap_per_shard` slots, and
    `total_bytes = wanted * slot_bytes <= cache_budget_bytes` (no shard-rounding over-budget).
    `shard_bytes` records the largest shard buffer; each GPU buffer is allocated at its exact
    `shard_byte_size(s)` and `slot_location(slot)` maps global slots to `(shard, local)`. Small
    budgets (< 1 slot) and oversized slots return clear errors.
- `ExpertCache`: key→slot and slot→key maps, intrusive LRU doubly-linked list, free-slot stack,
  per-wave pin generations, and counters (slots, shards, keys, resident, hits, misses, evictions,
  uploads, uploaded_bytes, waves, poisoned). `acquire_wave(keys)` takes a distinct key set no larger
  than `total_slots`; hits are touched MRU, misses take a free slot or evict the LRU slot that is
  **not pinned in this wave**, and every acquired slot is pinned for the wave so later keys in the
  same wave can never evict it. Unit tests cover 1-slot, multi-shard, pinning within a wave, and a
  randomized oracle comparison.
- `pack_expert(cfg, fmt, layout, expert, ExpertTensors, dst)`: resolves `ffn_{gate,up,down}_exps.weight`
  rows (`expert * rows_per_expert ..`), dequantizes each row with `dequantize_row_simd` (scalar
  fallback), and packs it into the destination slot with the same row helpers as dense weight
  uploads. `pack_q8_0_row` is the single implementation shared with `gpu.rs::quantize_q8_0`, so a
  cached expert's bytes are bit-identical to a fresh dense-format upload of the same rows.

### 3. GPU MoE resources & kernels (`crates/loki-engine/src/gpu_moe.rs` + shaders)

- Shared `GpuShared.moe: Option<GpuMoe>` (present iff the model is MoE):
  - `MoePipelines { gate_up, down, combine }` compiled from
    `shaders/moe_gate_up_{f16,f32,q8}.wgsl`, `shaders/moe_down_{f16,f32,q8}.wgsl`,
    `shaders/moe_combine.wgsl`.
  - sharded storage buffers (`plan.shards` × `shard_bytes`, `STORAGE | COPY_DST`), cache plan,
    retained `Arc<GgufFile>` source mmap, `Mutex<MoeCacheState { ExpertCache, pack_scratch,
    poisoned }>`, `first_layer`, `gpu_layers`, `wave_cap`, `param_stride`, `max_wave_params`.
  - `moe_bgl`: binding 0 `act` (rw storage), 1 `route` (ro storage), 2 `params` (uniform, dynamic
    offset, 64 B view), 3 `pool` (ro storage, one shard), 4 `moe_act` (rw storage), 5 `moe_tmp` (rw
    storage). Requires `max_storage_buffers_per_shader_stage >= 5`.
  - Params structs are 64 B (`bytemuck::Pod`, 16 u32 words, mirrored field-for-field in WGSL):
    `MoeGateUpParams { rows, cols, in_off, out_off, gate_off, up_off, pair_start, pair_len,
    token_ids_off, _p0.._p6 }`, `MoeDownParams { rows, cols, down_off, pair_start, pair_len,
    _p0.._p10 }`, `MoeCombineParams { n_embd, out_off, topk, tokens, map_off, w_off, _p0.._p9 }`.
- Per-runner `GpuRunner.moe: Option<MoeRunnerState>`:
  - `route` buffer: `3 * pairs_cap` u32 words `[token_ids | pair_of | weight bits]`, with
    `pairs_cap = BATCH_MAX * topk`;
  - `moe_act` (`pairs_cap * n_ff_expert` f32), `moe_tmp` (`pairs_cap * n_embd` f32),
    `router_staging` (`MAP_READ | COPY_DST`, `BATCH_MAX * n_expert * 4` bytes), per-runner uniform
    `params` buffer (`(2*wave_cap + 1) * param_stride` bytes), route/param host scratch;
  - `decode_bgs` and (when full GPU) `batch_bgs`: one bind group per shard binding the runner's
    solo/batch activation buffer, route buffer, params buffer (64 B view), pool shard, `moe_act`,
    `moe_tmp`.
- Kernels match dense 256-thread workgroup / tree-reduction order where applicable:
  - `moe_gate_up_*`: dispatch `(rows.min(65535), ceil(rows/65535), pair_len)`; each workgroup
    computes output row for pair `pair_start + wgid.z`, reads `tok = route[token_ids_off + pair]`,
    dots gate and up rows from the slot against token `tok`'s normalized hidden state, and writes
    `moe_act[pair*rows + row] = silu(gate) * up`.
  - `moe_down_*`: dispatch `(n_embd tiled, pair_len)`; dot down row against
    `moe_act[pair*cols..]` and write `moe_tmp[pair*n_embd + row]`.
  - `moe_combine`: one workgroup per token; for each `i < n_embd`, accumulates
    `sum_{k=0..topk} weight[t,k] * moe_tmp[pair_of[t,k]*n_embd + i]` in ranked order (matching CPU
    accumulation order) into `act[out_off + t*n_embd + i]`.

### 4. Execution flows

- **Solo decode (`forward_moe_core`)**: per GPU layer, encode attention steps (plus embed/pre on
  layer 0 or the previous layer's post-FFN ResNorm before the current layer) ending with the
  router matvec into `act.router`, copy logits → `router_staging`, submit; blocking map/readback;
  `plan_layer_routes(&logits, 1, n_expert, topk)`; `run_moe_ffn`; after the last layer encode its
  post-FFN ResNorm + output head + logits copy and read logits. `self.pos` advances only after the
  final submit and rolls back on read failure. Hybrid GPU suffix uses `forward_from_hidden` with the
  CPU prefix hidden state (no embed step; `layer_aux[0]` corresponds to the first GPU layer).
- **Batch prefill & speculative verify (`moe_batch_layers`, `prefill_chunk_moe`,
  `verify_tokens_moe`)**: batch attention prefix + ResNorm(`ffn_norm`) + router batch matvec, copy
  `b * n_expert` logits to staging, readback, `plan_layer_routes(&logits, b, n_expert, topk)`,
  `run_moe_ffn(..., batch_mode=true)` using the batch activation bind groups. Per-layer router ops
  and post-FFN ResNorm ops live in `BatchRunner.router_ops` / `BatchRunner.post_ops`;
  `BatchLayout.router` holds `BATCH_MAX * n_expert` logits. Prefill returns only the last-token
  logits via `ops_copy` + solo head; verify runs the batched head for all `b` rows and
  `read_logits_rows(b)`. Chunked prefill (32-token chunks) works across chunks.
- **Multi-slot**: runners share `Arc<GpuShared>` and the cache mutex; MD/continuous batching and
  the coordinator are disabled for MoE (`try_enable_md` returns immediately), so each slot runs the
  legacy per-slot path while sharing the expert pool and weights. KV snapshots/prompt-cache
  persistence are unchanged and work for MoE GPU runners.

### 5. Cache waves & uniform-arena cap

Each layer's non-empty expert groups are split into waves of at most:

```
wave_cap = min(
    ((floor((max_uniform_buffer_binding_size - 64) / param_stride) + 1) - 1) / 2,
    total_slots,
    MOE_WAVE_GROUP_CAP (= 64),
)
```

where `param_stride = max(64, min_uniform_buffer_offset_alignment)` and the `-1` reserves one
parameter block for the combine kernel on the last wave (two blocks per group: gate_up + down).
`max_wave_params = 2*wave_cap + 1`; the params buffer is sized accordingly and each dynamic
binding uses a 64-byte view, so `offset + 64 <= max_uniform_buffer_binding_size` is enforced by
construction. A dedicated unit test checks the formula at small uniform limits, and a GPU test
forces `wave_cap = 2` to exercise multi-wave layers against the full-cache output bit-for-bit.

Per wave, `run_moe_ffn` holds the cache mutex across: poisoned check → `acquire_wave` → pack misses
into `pack_scratch` + `queue.write_buffer` to each miss slot → `note_upload` → build/write params
arena → encode per-group gate_up/down passes (+ combine on the last wave) → `queue.submit`.
Queue ordering makes slot reuse after eviction safe. Any pack/acquire error poisons the cache
(`poisoned: Some(msg)`). A poisoned cache is checked by `GpuMoe::ensure_healthy()` **at entry to
solo decode (`forward_moe_core`) and batch prefill/verify (`moe_batch_layers`) as well as
`run_moe_ffn`** (inner per-wave check remains a second barrier), so subsequent calls fail cleanly
(fail-stop) before encoding attention/router kernels, writing state, or mutating KV. Devices with
`min_uniform_buffer_offset_alignment > 4096` bytes are rejected up front by `GpuShared::new`
(before any weight/pipeline allocation) for **all** GPU runners, dense and paged included
(`GpuMoe::new` repeats the check); this matches the planner's 4096-byte uniform-arena bound.

## Flags and engine integration

- CLI global `--moe-expert-cache-mib <MIB>` (env `LOKI_MOE_EXPERT_CACHE_MIB`), `0` allowed:
  - `0` disables GPU MoE: `--device auto` falls back to CPU; explicit `--device gpu` errors with a
    clear message naming the flag; `--gpu-layers 0`/`--device cpu` are unaffected. An explicit
    `--vram-budget-mib` is still validated (0/overflow rejected) before this early return.
  - `> 0`: explicit expert-cache reserve in MiB, counted inside `--vram-budget-mib` (below).
- **VRAM budget contract (cache-aware for MoE):** `--vram-budget-mib` (or default 12288 MiB)
  bounds dense/attention/router weights + aux + KV + scratch + **expert cache** + headroom for MoE
  plans, for both `--gpu-layers auto` and fixed layer counts.
  - `--gpu-layers auto` uses `planner::plan_moe_gpu_layers`: with explicit `Some(m)` it reserves
    exactly `m*MiB` and picks the largest `n` with
    `dense_subtotal(n) + headroom(n) + reserve <= budget` (reserve must hold one slot and fit the
    budget even at `n=0`, else error naming both flags); with `None` it picks the largest `n` with
    `remaining = usable - dense_subtotal(n) >= slot_bytes` (else infeasible) and
    `dense_subtotal(n) + headroom(n) + min(remaining, keys(n)*slot_bytes) <= budget`, where
    `usable = floor(budget * 100 / (100 + 10))`. If no `n >= 1` is feasible the plan is 0 layers:
    explicit `Device::Gpu` errors clearly and `Device::Auto` falls back to CPU (documented as no
    feasible GPU MoE plan; the planner evaluates every layer count, so a smaller feasible `n`
    would have been chosen). `GpuPlan.moe_cache_bytes`/`total_bytes` include the cache reserve and
    the breakdown label shows `moe cache ...`.
  - Fixed layer counts (`all`, `N`) validate with `plan_moe_cache_bytes`: explicit `Some(m)`
    requires `dense_subtotal(n) + headroom(n) + m*MiB <= budget` (error naming `--vram-budget-mib`
    and `--moe-expert-cache-mib` otherwise, including reserve > budget and budget 0); `None`
    requires `remaining >= slot_bytes` and returns `min(remaining, keys*slot_bytes)`; budget errors
    on fixed plans propagate rather than silently over-committing.
  - **`--device auto` + fixed plan budget errors:** explicit/fixed MoE plans (`--gpu-layers N` or
    `all`) run `plan_moe_cache_bytes` before device dispatch, so budget failures (reserve > budget,
    dense+headroom+reserve > budget, no room for one expert slot, budget 0/overflow) propagate as
    `EngineError::Inference` even with `--device auto`, naming `--vram-budget-mib` and
    `--moe-expert-cache-mib` (and suggesting `--device cpu`). Auto does not silently fall back to
    CPU for these fixed-plan budget errors. The `Device::Auto` CPU fallback applies only to: an
    Auto layer plan with 0 feasible GPU layers (`--gpu-layers auto`), non-budget GPU backend
    initialization failures, and `--moe-expert-cache-mib 0` (unless `--device gpu`).
    `--vram-budget-mib` 0/overflow is validated up front in `load_backends` for every path (CPU,
    `--gpu-layers 0`, disabled cache, Auto/fixed), matching dense behavior.
- `planner.rs` is MoE-aware and its scratch estimates cover the actual allocated buffers:
  - MoE layer GPU weights are `attn_{q,k,v,output}` + `ffn_gate_inp` (5 tensors);
  - decode `ActLayout` counts `4*n_embd` (x, norm, attn_out, ffn_out) + router `n_expert` floats;
  - staging is `n_vocab * 4 * VERIFY_MAX` (`VERIFY_MAX = GPU_VERIFY_ROWS = 8`);
  - `BatchLayout.logits` is `VERIFY_MAX * n_vocab` floats and MoE `BatchLayout.router` is
    `BATCH_MAX * n_expert`; batch uniform arena is bounded by
    `(n_layer*(16+BATCH_TOKENS)+16) * 4096`;
  - MoE per-runner params arena bound is `4096 * (2*64 + 1)` bytes
    (`_upper = MAX_UNIFORM_ALIGNMENT_BYTES * (2*MOE_WAVE_GROUP_CAP + 1)`), covering concrete
    device alignments 64..4096 (including >256) and the 64-group wave cap; devices above 4096 are
    rejected. The 64 KiB MoE per-runner router/activation buffers are estimated using
    `pairs_cap = BATCH_TOKENS * topk` with `topk = n_expert_used.min(n_expert).max(1)`, matching
    runtime `MoeRunnerState::new` (a configured `n_expert_used == 0` still budgets one pair per
    batch token).
  - Dense planner math changes only by the corrected scratch accounting (`staging` VERIFY_MAX,
    batch logits VERIFY_MAX*n_vocab, batch params alignment bound); synthetic dense planner tests
    are unchanged.
  - APIs: `plan_moe_gpu_layers`, `plan_moe_from_components` (pure synthetic), `plan_moe_cache_bytes`,
    `plan_gpu_layers` (dense/generic).
- `EngineOptions.moe_expert_cache_mib: Option<u64>`; `Engine::moe_cache_stats() ->
  Option<MoeCacheStats>` returns stats for GPU MoE engines (CPU/paged-dense return `None`).
- Serve `ServerConfig.moe_expert_cache_mib` and `/props`: when the engine runs GPU MoE,
  `/props` adds `"moe_cache": { "slots", "shards", "keys", "resident", "hits", "misses",
  "evictions", "uploads", "uploaded_bytes", "waves", optionally "poisoned" }`; omitted for dense and
  CPU engines.
- Backend labels append `, moe expert cache <N> slots / <S> shards (<K> KiB)`.
- Explicit Phase 1 errors:
  - MoE + paged KV (`--kv-page-dir`) is rejected at `Engine::load` (`EngineError::KvPaging`), in
    `load_backends`/`load_gpu_backends`, and again in `GpuShared::new` before any GPU page directory
    is created. Message: "MoE models are not supported with paged KV in Phase 1; omit
    --kv-page-dir" (paging requires the GPU backend, so it never suggests `--gpu-layers 0`/CPU).
  - Shared-expert tensors (`ffn_*_shexp.weight`) remain rejected by `validate_model`.
  - Unsupported GPU expert widths: `f16` requires even `n_embd`/`n_ff_expert`; `q8_0` requires
    both divisible by 32; errors name `--gpu-weights f16/f32/q8_0` alternatives.
  - Cache budget below one expert slot is rejected with a clear message.

## Stopping/pinning invariants

1. **Cache invariance (bit-exact):** same model/device/KV type/execution mode yields
   bit-identical (`f32::to_bits`) GPU logits for any cache size ≥ 1 slot, including forced
   eviction/reload every access, multi-wave layers, chunked prefill, verify rows, and hybrid GPU
   suffix. This holds because every resident slot is packed with the same row arithmetic as a fresh
   upload and the same kernels read the same layout.
2. **CPU oracle:** CPU and GPU share `route_logits`/`plan_layer_routes`. CPU↔GPU logits are not
   claimed bit-exact (different floating-point reductions and f16/q8 weight quantization); synthetic
   tests assert greedy-token parity on well-conditioned fixtures and tolerance bounds (`f16` ≤ 2e-2,
   `f32` ≤ 1e-3; measured max diffs are reported below).

## Limitations / deferred (Phase 2+)

- No raw K-quant WGSL expert kernels: source `Q4_K`/`Q6_K`/... experts are dequantized on the CPU
  and re-encoded into `f16`/`f32`/`q8_0` GPU pools (a `Q4_K` source cannot be stored raw in Phase
  1). This is the main memory/bandwidth lever for real checkpoints.
- Host-orchestrated routing: every MoE layer does a GPU→host readback sync for its router logits
  (and the host schedules/dispatches experts). No device-side routing/resident fast path yet.
- No multi-slot MD/coordinator batching for MoE (`try_enable_md` disabled) — slots serialize
  through the shared queue/cache mutex and use the legacy per-slot KV buffers. No speculative
  drafting path change beyond using existing verify rows.
- No expert prefetch/prediction, LFU/pinning policy, or disk expert tier (`--moe-expert-dir` / MMAP
  offload); experts are packed from the GGUF mmap into GPU pool slots only.
- No real-architecture MoE adapters yet: shared experts, sigmoid/group-limited routing, MLA, dense
  lead layers, per-layer expert widths, expert scales, etc. `qwen3moe` and `mixtral` top-k routing
  only.
- CPU MoE optimizations are tracked separately in `docs/MOE_CPU.md` (landed on `feat/cpu-moe`:
  bit-exact grouped-token batch prefill/verify/hybrid-prefix + fused gate+up/down decode, synthetic
  fixtures only; real-model benchmarks deferred). The GPU MoE Phase 1 path itself is unchanged.
- MoE + paged KV not supported in Phase 1; MD/coordinator is disabled for MoE.

## Honest performance expectations

Phase 1 is a correctness/cache foundation. Host routing adds two submits plus a blocking readback
per MoE layer; on a 48-layer model that is an estimated 5–10 ms/token of synchronization overhead
even at 100% cache hits. Miss cost is pack + upload per untouched expert (e.g. ~6.3 MB per f16
expert for a 35B-A3B-class model, ~3.5 MB q8_0; a raw Q4_K expert would be ~1.8 MB but is not
usable by Phase 1 WGSL). With a 10 GB cache, roughly 13% of 12k f16 keys fit (~23% q8_0). Expect
Phase 1 to be synchronization/upload-bound and potentially slower than an optimized CPU path on
35B-class MoE models; it should help fully-resident smaller MoE models and batched prefill. No
claims are made for real target models yet — they are not downloaded. Synthetic tiny-fixture
measurements (if any) are only smoke indicators and are labeled as synthetic in the test report;
they are not representative of 35B-class MoE performance. Phase 2 levers: raw-quant WGSL expert
kernels, device-side routing + slot table, MD batching, prefetch/prediction, LFU/pinning, disk
tier via `loki-io`, real-model benchmarks (CPU MoE grouped batch/fused decode has landed separately
on `feat/cpu-moe`, see `docs/MOE_CPU.md`).

## Test coverage (Phase 1)

CPU-only unit tests:

1. `moe::tests`: routing vs reference sequence, deterministic tie-break, mixed NaN/finite/+inf/-inf
   semantics and total-order ties, softmax non-finite rules, single-token/32-token route
   grouping/mapping invariants, clamping (`top_k > n_expert`).
2. `moe_cache::tests`: slot layout words/bytes per format, width errors, cache planning budgets/
   shards/slot-limit caps, exact shard distribution + per-budget boundaries (`total_slots <=
   wanted`, `total_bytes <= budget`, shard capacity, `slot_location` round-trip), 1-slot LRU,
   randomized oracle comparison, multi-shard/asymmetric-shard slots, q8_0 row pack bit-equality,
   full-slot word-for-word `pack_expert` parity for F32/Q8_0/Q4_K sources × F32/F16/Q8_0 formats
   (Q8_0→F32 included) over two experts and all gate/up/down rows, pack error cases, `MoeCacheStats`
   serde `poisoned` presence/omission.
3. `planner::tests`: MoE layer weight set (attention + router), MoE scratch/planner selection,
   cache-aware Auto boundary tests (`plan_moe_from_components` n feasible / n+1 infeasible, key
   space cap, explicit reserve boundaries/errors), `plan_moe_cache_bytes` explicit override/zero/
   too-small/over-budget/budget-0/auto-remaining/no-room errors, scratch lower-bound tests
   covering `VERIFY_MAX` staging + batch logits, `4*n_embd` decode regions and the MoE params arena
   upper bound for alignments 64..4096 including >256, and `n_expert_used == 0` clamping top-k to 1
   (matching runtime `MoeRunnerState::new` scratch).
4. `gpu_moe`/`gpu` CPU tests: uniform-limit wave-cap formula, RAII override-guard reset on drop and
   panic unwinding, and the `min_uniform_buffer_offset_alignment > 4096` shared bound helper.
5. CLI flag parse/overflow tests; serve `/props` `moe_cache` presence/absence tests.

RTX 4080 GPU tests (skip cleanly when no adapter is available, and pass under
`LOKI_GPU_ADAPTER=__no_such_adapter__` with skip messages):

- Solo decode cache invariance (bit-exact) across `qwen3moe` + `mixtral`, f16/int8 KV, GPU formats
  f16/f32/q8_0 plus Q4_K source; cache sizes 1 slot and topk for every combination, plus half and
  all-but-one for the primary case; stats invariants (misses > 0, evictions > 0, uploads ==
  misses, uploaded_bytes == misses × slot_bytes).
- Chunked batch prefill (40 tokens crossing 32-token chunks) full vs 1-slot vs topk cache
  bit-exact, f16/int8 KV; `verify_tokens` rows 1..=8 full vs 1-slot bit-exact.
- Hybrid GPU suffix (1 of 2 and 2 of 3 layers) full vs 1-slot cache bit-exact; hybrid greedy
  tokens equal all-GPU on a conditioned fixture.
- Forced `wave_cap = 2` multi-wave layers bit-exact vs full cache (1-slot cache still caps waves
  at 1 slot); forced multi-shard pools (cap 2 slots/shard → 8 shards × 2, and exact `[2,2,1]`
  3-shard pool for 5 slots) bit-exact vs single-shard baseline, checking exact shard buffer sizes.
- 64-byte/offset layout tests for `MoeGateUpParams`, `MoeDownParams`, `MoeCombineParams`.
- Quantized-source GPU parity: Q4_K source vs F32 source (`f16` GPU weights) calibrated against
  the CPU F32-vs-Q4_K reference (`prefill <= ref.max(0.02)*2+0.02`,
  `decode <= ref.max(0.02)*4+0.05`); Q8_0 source vs F32 source with calibrated bound
  `min(ref.max(0.02)*3+0.02, 0.1)` and greedy-token equality + Q8_0→Q8_0 cache invariance; full-slot
  pack parity CPU tests cover every source × format. Q4_K source + int8 KV snapshot restore is
  bit-exact. `top_k > n_expert` clamps to all experts and matches `top_k = n_expert` bit-exactly.
- CPU↔GPU greedy-token parity and logit tolerance (measured max diffs below).
- Cache poison fail-stop: injected pack failure returns an error, marks stats poisoned, and later
  calls on the same/other slot fail cleanly before attention/router encoding, without advancing
  position or mutating KV (verified via `snapshot_kv_prefix` before/after forward/prefill/verify/
  forward_from_hidden); stats `poisoned` serialization matches `/props` shape.
- Production device lifecycle smoke (fresh `create_gpu_device` + real buffer-copy submit + poll
  result check + mapped readback verification + drop).
- Explicit errors: f16 odd expert width, q8_0 non-×32 width, cache budget < 1 slot, MoE + paged KV
  (message omits any `--gpu-layers 0` suggestion), shared-expert fixture.
- Engine integration: MoE+paging rejection (clear `KvPaging`, no page dir), `--moe-expert-cache-mib
  0` Auto→CPU / Gpu→error, budget below slot, shared-expert rejection, multi-slot concurrent
  requests against single-slot reference with a tiny cache, prompt-cache prefix reuse, manual slot
  snapshot save/erase/restore/extension parity; cache-aware Auto load with default and explicit
  cache (label/breakdown/total ≤ budget/stats slots match planner) and hybrid Auto; explicit cache
  over-budget/fixed/auto/zero-budget errors; Auto 0-layer CPU fallback vs explicit GPU error;
  hybrid engine prompt-cache/snapshot/extension and hybrid-vs-all-GPU tokens; speculative
  prompt-lookup verify parity on both full-GPU and hybrid MoE (`speculative_rounds >= 1`); engine
  poisoned stats/JSON schema; upfront budget 0/overflow validation on CPU/`--gpu-layers 0`/
  disabled-cache early-return paths; fixed-layer budget failures under `--device auto` propagate
  with flag-naming errors.

Measured on the RTX 4080 (Vulkan) synthetic fixture tests: CPU↔GPU greedy tokens matched on the
conditioned `qwen3moe`/`mixtral` fixtures; measured max logit differences were ~8.9e-4 (`f16` GPU
weights, `qwen3moe`), ~1.1e-3 (`f16`, `mixtral`), and ~4.2e-7 (`f32`, `qwen3moe`), well inside the
2e-2 / 1e-3 test tolerances. Quantized-source GPU parity against F32-source fixtures matched the
CPU quantization error scale: Q4_K→F16 max prefill diff 0.726 (CPU F32-vs-Q4_K reference 0.723;
decode max diff 1.441, greedy tokens 5/7 on the random fixture); Q8_0→F16 max diff 0.0245 (CPU
reference 0.0102; calibrated bound 0.08 = min(0.02*3+0.02, 0.1); greedy tokens matched on the
conditioned small fixture). Cache invariance was
bit-exact across all tested formats/caches, including Q4_K/Q8_0 sources, multi-shard pools,
chunked prefill, verify rows, hybrid suffix, forced wave caps and int8-KV snapshots. Synthetic-only:
no real MoE model files were available, so no real-model throughput numbers are claimed. The 54
new tests since master bring the workspace total to 397 unit/integration tests + 2 `loki-io`
doctests (399 test cases); all pass with `cargo test --workspace` and with
`LOKI_GPU_ADAPTER=__no_such_adapter__` (GPU tests skip cleanly with skip messages). Dense/paged
regression checks on the release binary: see the commit report (dense Qwen2.5 greedy output
identical to the master baseline, paged smoke identical, dense bench median within noise).

### Test device sharing & production device lifecycle

The engine unit-test binary originally created one fresh wgpu device per `GpuShared` context. On
this Windows/Vulkan RTX 4080 environment, after roughly 72 `request_device` calls in one process
the driver starts failing new initializations with "Connection to device was lost during
initialization" permanently. This is a test-process scale artifact of creating many short-lived
devices, not an engine production behavior. Therefore, under `#[cfg(test)]` only:

- `GpuShared::new` obtains its `Arc<Device>`/`Arc<Queue>` from a process-wide `OnceLock` shared
  test device (`gpu::test_shared_device`, initialized via the same `create_gpu_device()` helper as
  production). Each `GpuShared` still owns all buffers (weights, KV, activations, expert-cache
  shards, pipelines, bind groups) independently; tests share only the device/queue handle.
- GPU MoE test skip guards probe `gpu::gpu_test_available()` (initializes that shared device) and
  print the same `skipping <test>: no usable wgpu adapter` messages under
  `LOKI_GPU_ADAPTER=__no_such_adapter__`.
- `GPU_DEVICE_INIT_LOCK` serializes device creation across threads (also in production).
- `moe_gpu_wave_cap_from_uniform` / wave-cap override and shard-cap override are test-only;
  overrides are wrapped in RAII guards that reset the atomics to 0 on drop/unwind.

Production builds (`cfg(not(test))`) create one fresh device per `GpuShared` via
`create_gpu_device()` (one per engine); the `loki-engine` unit-test binary tests a fresh
production `create_gpu_device()` create/copy-submit/poll/readback/drop cycle explicitly
(`gpu_production_device_create_and_release_smoke`), while the `loki-serve` test binary compiles
`loki-engine` without `cfg(test)` and exercises the full production `GpuShared::new` lifecycle
when loading and dropping GPU MoE / paged engines (`/props` tests). Residual risk: the engine unit
test binary does not hold multiple independent production devices concurrently; that path is
covered only by the serve tests' sequential engine loads (which are well under the driver limit).

### Implementation notes / deviations from `docs/MOE_GPU_DESIGN.md`

- `MoeCacheStats` includes optional `poisoned` (serde-omitted when `None`) in addition to the
  designed counters; `Engine::moe_cache_stats` and `/props` include it when poisoned.
- Shard distribution is exact (`shard_slots`, possibly unequal) instead of uniform
  `slots_per_shard * shards`, so `total_bytes <= cache_budget_bytes` always; GPU shard buffers use
  per-shard sizes.
- Wave cap uses the exact fixed 64-byte dynamic uniform view formula
  `max_params = floor((max_uniform_buffer_binding_size - 64) / param_stride) + 1`,
  `wave_cap_uniform = (max_params - 1) / 2`, capped by `total_slots` and 64 groups; devices with
  alignment > 4096 bytes are rejected with a clear error in `GpuShared::new` for all GPU runners
  (planner bound 4096), with `GpuMoe::new` repeating the check.
- MoE Auto planning is cache-aware via `plan_moe_gpu_layers`/`plan_moe_from_components`;
  `GpuPlan` carries `moe_cache_bytes` and the total/breakdown include the cache reserve. Fixed
  layer plans are also validated against `--vram-budget-mib` (including explicit cache reserves).
  Budget 0/overflow is rejected up front in `load_backends` (including `--device cpu`,
  `--gpu-layers 0`, and `--moe-expert-cache-mib 0` early returns). Fixed-plan budget errors
  propagate even under `--device auto` (no silent CPU fallback); Auto fallback remains for Auto
  layer plans with 0 feasible layers, non-budget GPU init failures, and cache 0 without
  `--device gpu`.
- `pack_expert` takes `ExpertTensors` resolved by `expert_tensors(gguf, layer)`; `BatchRunner`
  stores `router_ops: Vec<BatchOp>` + `post_ops: Vec<Vec<BatchOp>>` + `layout`.
- Routing non-finite semantics documented above (NaN row → zeros before softmax; +inf equal
  share; NaN row -> all-zero logits -> uniform softmax -> lowest min(top_k, n_expert) experts
  selected with equal renormalized weights; total_cmp ordering).
- No optional `examples/moe_cache_bench.rs` was added; no synthetic/real MoE throughput numbers
  are claimed.
- Engine unit tests share one test wgpu device (see above); production still creates one device
  per `GpuShared`.
