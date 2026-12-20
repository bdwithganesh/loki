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

- `softmax_in_place` (moved verbatim from the CPU forward pass).
- `route_logits(logits, top_k, out)`: softmax in place over all `n_expert` logits, rank descending
  with a deterministic tie-break on the lower expert index, truncate to `min(top_k, n_expert)`,
  renormalize kept weights by their sum (when positive). Non-tied logits behave identically to the
  previous CPU routing.
- `plan_layer_routes(router_logits, tokens, n_expert, top_k) -> MoeLayerRoutes`: routes every token,
  then groups `(token, expert)` pairs by ascending expert and ascending token within a group.
  `token_ids` is in grouped pair order; `pair_of`/`weights` are indexed `[token*topk + rank]`;
  `groups` lists non-empty experts with contiguous `pair_start .. pair_start + pair_len`.
- The CPU `forward.rs` MoE block now calls `route_logits`, so CPU and GPU share the exact same
  routing rule. GPU logits are copied to the host and routed by `plan_layer_routes`.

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
  - `shards = ceil(wanted / cap_per_shard)`, `slots_per_shard = ceil(wanted / shards)`,
    `total_slots = shards * slots_per_shard`. Shard sizing guarantees each shard fits GPU storage
    buffer limits; small budgets (< 1 slot) and oversized slots return clear errors.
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
(`poisoned: Some(msg)`) so every later MoE step fails cleanly (fail-stop) instead of using stale
data.

## Flags and engine integration

- CLI global `--moe-expert-cache-mib <MIB>` (env `LOKI_MOE_EXPERT_CACHE_MIB`), `0` allowed:
  - `0` disables GPU MoE: `--device auto` falls back to CPU; explicit `--device gpu` errors with a
    clear message naming the flag; `--gpu-layers 0`/`--device cpu` are unaffected.
  - `> 0`: explicit expert-cache budget in MiB.
  - unset: `plan_moe_cache_bytes` computes the usable VRAM budget
    `floor(vram_budget_mib * 100 / (100 + 10))` (where `vram_budget_mib = --vram-budget-mib` or
    default 12288 MiB), subtracts the planner's dense/attention/router/KV/scratch subtotal for the
    selected GPU layer count, and uses the remainder for the expert cache. If less than one expert
    slot remains, loading fails with an error naming `--vram-budget-mib`, `--moe-expert-cache-mib`,
    and `--device cpu`.
- `planner.rs` is MoE-aware: MoE layer GPU weights are `attn_{q,k,v,output}` +
  `ffn_gate_inp` (5 tensors) and scratch estimates include `ActLayout.router`, `BatchLayout.router`,
  `router_staging`, `route`, `moe_act`, `moe_tmp`, and the params arena. Non-MoE planner math is
  unchanged. Exposed API: `planner::plan_moe_cache_bytes(gguf, cfg, capacity, slots,
  weight_format, kv_type, gpu_layers, budget_mib, requested_mib) -> Result<u64, EngineError>`.
- `EngineOptions.moe_expert_cache_mib: Option<u64>`; `Engine::moe_cache_stats() ->
  Option<MoeCacheStats>` returns stats for GPU MoE engines (CPU/paged-dense return `None`).
- Serve `ServerConfig.moe_expert_cache_mib` and `/props`: when the engine runs GPU MoE,
  `/props` adds `"moe_cache": { "slots", "shards", "keys", "resident", "hits", "misses",
  "evictions", "uploads", "uploaded_bytes", "waves", optionally "poisoned" }`; omitted for dense and
  CPU engines.
- Backend labels append `, moe expert cache <N> slots / <S> shards (<K> KiB)`.
- Explicit Phase 1 errors:
  - MoE + paged KV (`--kv-page-dir`) is rejected at `Engine::load` (`EngineError::KvPaging`) and
    again in `GpuShared::new` before any GPU page directory is created.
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
- No CPU MoE AVX2/batched-prefill optimizations; CPU MoE prefill remains token-by-token.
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
tier via `loki-io`, CPU MoE optimizations.

## Test coverage (Phase 1)

CPU-only unit tests:

- `moe::tests`: routing vs reference sequence, deterministic tie-break, edge cases (empty/zero
  top_k/NaN), single-token/32-token route grouping/mapping invariants, clamping.
- `moe_cache::tests`: slot layout words/bytes per format, width errors, cache planning budgets/
  shards/slot-limit caps, 1-slot LRU, randomized oracle comparison, multi-shard slots, q8_0 row
  pack bit-equality, `pack_expert` parity for F32/Q8_0/Q4_K sources × F32/F16/Q8_0 formats,
  pack error cases.
- `planner::tests`: MoE layer weight set (attention + router), MoE scratch/planner selection,
  `plan_moe_cache_bytes` explicit override/zero/too-small/auto-remaining/no-room errors.
- `gpu_moe` helper test: uniform-limit wave-cap formula.
- CLI flag parse/overflow tests; serve `/props` `moe_cache` presence/absence tests.

RTX 4080 GPU tests (skip cleanly when no adapter is available, and pass under
`LOKI_GPU_ADAPTER=__no_such_adapter__` with skip messages):

- Solo decode cache invariance (bit-exact) across `qwen3moe` + `mixtral`, f16/int8 KV, GPU formats
  f16/f32/q8_0 plus Q4_K source; cache sizes 1 slot, topk, half and all-but-one for the primary
  case; stats invariants (misses > 0, evictions > 0, uploads == misses, uploaded_bytes ==
  misses × slot_bytes).
- Chunked batch prefill (40 tokens crossing 32-token chunks) full vs 1-slot vs topk cache
  bit-exact, f16/int8 KV; `verify_tokens` rows 1..=8 full vs 1-slot bit-exact.
- Hybrid GPU suffix (1 of 2 and 2 of 3 layers) full vs 1-slot cache bit-exact; hybrid greedy
  tokens equal all-GPU on a conditioned fixture.
- Forced `wave_cap = 2` multi-wave layers bit-exact vs full cache (1-slot cache still caps waves
  at 1 slot).
- CPU↔GPU greedy-token parity and logit tolerance (measured max diffs below).
- Cache poison fail-stop: injected pack failure returns an error, marks stats poisoned, and later
  calls (same and other slot) fail cleanly.
- Explicit errors: f16 odd expert width, q8_0 non-×32 width, cache budget < 1 slot, MoE + paged KV,
  shared-expert fixture.
- Engine integration: MoE+paging rejection (clear `KvPaging`, no page dir), `--moe-expert-cache-mib
  0` Auto→CPU / Gpu→error, budget below slot, shared-expert rejection, multi-slot concurrent
  requests against single-slot reference with a tiny cache, prompt-cache prefix reuse, manual slot
  snapshot save/erase/restore/extension parity.

Measured on the RTX 4080 (Vulkan) synthetic fixture tests: CPU↔GPU greedy tokens matched on the
conditioned `qwen3moe`/`mixtral` fixtures; measured max logit differences were ~8.9e-4 (`f16` GPU
weights, `qwen3moe`), ~1.1e-3 (`f16`, `mixtral`), and ~4.2e-7 (`f32`, `qwen3moe`), well inside the
2e-2 / 1e-3 test tolerances. Cache invariance was bit-exact across all tested formats/caches.
Synthetic-only: no real MoE model files were available, so no real-model throughput numbers are
claimed. The 34 new tests bring the workspace total to 377 unit/integration tests + 2 `loki-io`
doctests (379 test cases); all pass with `cargo test --workspace` and with
`LOKI_GPU_ADAPTER=__no_such_adapter__` (GPU tests skip cleanly with skip messages). Dense/paged
regression checks on the release binary: see the commit report (dense Qwen2.5 greedy output
identical to the master baseline, paged smoke identical, dense bench median within noise).
