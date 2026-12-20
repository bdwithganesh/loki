# MoE Hybrid GPU Execution + Host-Authoritative Expert Cache (Phase 1 + Phase 2A Raw Experts + Phase 2B-1)

Status: **Phase 1 (`40ccd0c`), Phase 2A raw GGML expert storage, and CPU MoE grouped/batched
prefill + fused decode (`b8ab804`, `docs/MOE_CPU.md`) are merged at master `9bc5e3f`. Phase 2B-1
(performance counters/profiling, synthetic MoE bench fixtures, 8-row x 32-lane x 8-value raw WGSL
kernels, and the mapped upload ring) is implemented on branch `feat/moe-2b1`; Phase 2B-2
(device-side routing + fully-resident fast path) remains deferred.** Phase 1
covers existing `qwen3moe` and `mixtral` semantics on the GPU
backend with packed `f16`/`f32`/`q8_0` expert storage. Phase 2A adds raw GGML expert slots
(`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0`; same gate/up type, any supported down type —
e.g. Q4_K_M gate/up `Q4_K` + down `Q6_K`) copied verbatim from the GGUF mmap and decoded in
dedicated WGSL kernels, selected with `--moe-expert-format auto|raw|f16|f32|q8_0` (default
`auto`). The target large MoE checkpoints (DeepSeek / MiMo / MiniMax / GLM / Qwen4) are not
downloaded yet; verification is against synthetic tiny MoE fixtures whose weights come from the
same GGUF builder/quantizers a real checkpoint uses. Everything below is explicit about what is
implemented and what is **not** done yet.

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

## Phase 2A — Raw GGML expert storage and kernels

### Storage modes and supported raw types

`ExpertStorageMode` is either `Packed(GpuWeightFormat)` (Phase 1: dequantize on the host and
re-encode to dense `f16`/`f32`/`q8_0` slot words) or `Raw(RawExpertKind { gate_ty, down_ty })`.
Raw mode copies GGML quantized blocks verbatim from the GGUF mmap into the slot; gate and up must
share one raw type, while down may be any supported raw type (e.g. Q4_K_M: gate/up `Q4_K`, down
`Q6_K`). Supported raw types (verified against `loki-gguf`'s `quant.rs` block layouts):

| Raw type | Block values | Block bytes | Bits/value | Notes |
|---|---:|---:|---:|---|
| `Q4_K` | 256 | 144 | 4.5 | d/dmin f16, 6-bit packed scales/mins, 4-bit quants |
| `Q5_K` | 256 | 176 | 5.5 | Q4_K + 32-byte `qh` high-bit plane |
| `Q6_K` | 256 | 210 | 6.5625 | ql[128], qh[64], signed i8 sc[16], d f16 (block bytes not 4-aligned) |
| `Q8_0` | 32 | 34 | 8.5 | d f16 + 32 i8 (block bytes not 4-aligned) |
| `Q4_0` | 32 | 18 | 4.5 | d f16 + 16 nibble bytes, `(q-8)*d` |
| `Q5_0` | 32 | 22 | 5.5 | d f16 + u32 `qh` + 16 nibble bytes, `(q-16)*d` |

`ExpertSlotLayout::from_storage(cfg, mode)` computes word offsets for gate `[ffe][row]`, up
`[ffe][row]`, down `[e][row]`. For raw rows:
`raw_row_bytes = (cols / block_size) * block_bytes`; `row_words = ceil(raw_row_bytes / 4)` so every
row starts on a `u32` word boundary. Bytes between `raw_row_bytes` and `row_words * 4` are zeroed
(row-end padding only — raw blocks themselves are never repacked; block byte offsets may still be
2 mod 4 within a row, e.g. odd Q8_0/Q4_0/Q5_0 blocks or Q6_K blocks). `row_words_embd` is the gate/up
row stride and `row_words_ff` the down row stride; `slot_bytes = 4 * (2*ffe*row_words_embd +
e*row_words_ff)`. `ExpertSlotLayout` also carries `storage`, `gate_ty`, `down_ty`; `MoeCachePlan`
carries `storage`. Raw layouts exist only when widths are block-aligned:
`n_embd % gate_ty.block_size == 0` and `n_ff_expert % down_ty.block_size == 0`; otherwise layout,
planning, `GpuMoe::new`, and raw copy return clear errors naming the type, width and block size.

`MoeCachePlan`/`ExpertCache` planning, sharding, wave pinning, LRU and budget accounting are shared
unchanged; only `slot_bytes` differs. Smaller raw slots fit more experts in the same cache budget
(and in each phase-1 full-cache slot). `copy_expert_raw` validates every tensor's shape
(`[e, ffe, ne]` gate/up, `[ffe, e, ne]` down), raw GGML type, row width, `byte_len`/slice length and
expert range, zeroes the destination, then copies raw row slices verbatim (one contiguous copy per
matrix when `raw_row_bytes == row_stride`, otherwise row copies with zeroed padding). On any
error/panic-free failure it returns `EngineError::Inference`, which the wave loop turns into the
same fail-stop `poisoned` state as packed pack errors before any upload/compute. No host
dequantization or recombination happens for raw misses.

### Mode resolution and flags

`--moe-expert-format auto|raw|f16|f32|q8_0` (env `LOKI_MOE_EXPERT_FORMAT`, default `auto`);
`EngineOptions.moe_expert_format` and `ServerConfig.moe_expert_format` carry the same enum.

- `auto`: scans every layer's `ffn_{gate,up,down}_exps.weight`. Selects `Raw` only if all layers
  have a supported raw gate type, identical up type, supported raw down type, aligned widths,
  valid shapes and byte sizes, and the same gate/down types across all layers. Otherwise falls back
  to packed storage with `--gpu-weights` (existing Phase-1 behavior). F32/F16 sources, gate/up type
  mismatch, unsupported down types, unaligned widths and mixed per-layer raw types therefore stay
  packed automatically.
- `raw`: requires the same conditions and otherwise errors with `EngineError::Inference` naming
  `--moe-expert-format raw`, the offending tensor/type/width, and the supported raw types; it
  never silently falls back.
- `f16`/`f32`/`q8_0`: force Phase-1 packed storage of that GPU format (existing behavior).
- Dense attention/router/head/embedding weights always use `--gpu-weights` as before.
- Resolution happens before planning (`planner::resolve_expert_storage`); explicit/fixed plans
  propagate raw-mode errors under `Device::Auto` just like budget errors.

### Planner, labels and stats with raw storage

- `planner::plan_moe_gpu_layers_with_format` and `plan_moe_cache_bytes_with_format` resolve the
  storage mode from the GGUF tensor types, use the raw layout's `slot_bytes` for cache-budget math,
  and return/size the same raw slot count that `GpuMoe::new` later allocates. The legacy
  `plan_moe_gpu_layers`/`plan_moe_cache_bytes` wrappers default to `MoeExpertFormat::Auto`.
- `GpuPlan.moe_storage: Option<ExpertStorageMode>` carries the resolved mode; MoE-auto breakdowns
  append `, moe experts raw Q4_K/Q6_K` (0-GPU-layer Auto plans set it to `None` and make no raw
  expert claim). `ExpertSlotLayout.storage` is the single source of truth; `GpuMoe.plan.layout.storage`
  drives raw copying/pipeline entry selection/stats/labels (there is no duplicate field on
  `GpuShared` or `MoeCachePlan`). Backend labels append
  `, moe experts raw Q4_K/Q6_K (<slot_bytes> B/slot)` before the existing
  `, moe expert cache N slots / S shards (K KiB)` text.
- `MoeCacheStats` adds optional serde fields (all `#[serde(default, skip_serializing_if =
  "Option::is_none")]` so legacy Phase-1 JSON still deserializes): `storage` (`"packed"`/`"raw"`),
  `expert_format` (`"f16"`/`"f32"`/`"q8_0"` or `"Q4_K/Q6_K"`), `gate_type`, `down_type` (raw
  only), and `slot_bytes`. `/props` `moe_cache` exposes them automatically.

### Raw WGSL kernels (`shaders/moe_raw_<type>.wgsl`)

Six shader modules (`moe_raw_q4k.wgsl`, `moe_raw_q5k.wgsl`, `moe_raw_q6k.wgsl`,
`moe_raw_q8_0.wgsl`, `moe_raw_q4_0.wgsl`, `moe_raw_q5_0.wgsl`) share the MoE bindings (0 act, 1
route, 2 uniform params 64 B, 3 pool, 4 moe_act, 5 moe_tmp), workgroup size 256, and the same
64-byte `MoeRawParams` uniform (`rows, cols, gate_off, up_off, pair_start, pair_len, token_ids_off,
in_off, out_off, row_words, _p0.._p5`; for `down`, `gate_off` carries the down word offset and
`row_words` the down row stride). Each has two compute entry points: `gate_up` (two dots + SwiGLU
into `moe_act`) and `down`. Phase 2B-1 maps each 256-thread workgroup to **8 rows x 32 lanes**, each
lane handling **8 consecutive values per 256-value chunk** (`lane = lid & 31`, `r = lid >> 5`, `row
= (wgid.x + wgid.y*65535)*8 + r`, `gidx = c*256 + lane*8`); the block header (`d`/`dmin`, 6-bit
scale/min, signed Q6_K scale, qh words) is decoded once per 8-value group (lanes read two u32 words
for 8 consecutive payload bytes via `u16_at`/`u32_at` helpers), and `dot8_pair`/`dot8` accumulate in
chunk-then-k order. All 256 threads write `red_g`/`red_u` (or `red`), hit one barrier, then 5
barrier-separated lane-tree steps (stride 16,8,4,2,1) reduce all 8 rows in parallel (6 barriers
total instead of the old 9); `lane == 0 && valid` writes the row output. Invalid rows/pairs and
tail 32-block lanes write zeros and never skip barriers; all loads/stores are valid-guarded. Raw
dispatch uses `row_grid(ffe.div_ceil(8))` for `gate_up` and `row_grid(e.div_ceil(8))` for `down`
with `z = pair_len`; packed kernels keep their one-row-per-workgroup dispatch.

Dequantization matches `loki-gguf::quant::dequantize_block` in f32 before multiplying by `act` /
`moe_act`:
- `Q4_K`/`Q5_K`: `unpack2x16float` block word 0 for d/dmin, 6-bit `get_scale_min_k4` unpacking from
  the 12 scale bytes, 4-bit nibbles (`Q4_K`: `(d*sc)*q - dmin*m`), `Q5_K` high bits from bit `j`
  of `qh[ql]`, `(d*sc)*(nib | hi<<4) - dmin*m`.
- `Q6_K`: ql/qh bit extraction per quarter/half (quarter `ql_shift` 0/4, `qh_shift` 0/2/4/6),
  6-bit signed `q-32`, signed i8 sub-block scale, d f16 via word helper; blocks are located with
  byte offsets (`blk*210`) relative to the word-aligned row base through `byte_at`/`u16_at`
  helpers that handle 2-mod-4 block offsets.
- `Q8_0`: f16 d at block byte 0 + signed i8 `q` at bytes `2..34`; `q*d`.
- `Q4_0`: f16 d + 16 nibble bytes; low nibble = index `j`, high nibble = `j+16`;
  `(q - 8)*d`.
- `Q5_0`: f16 d, little-endian u32 `qh` at bytes 2..6 (loaded with a word-crossing helper), 16 qs
  bytes at 6..22; 5th bit from `qh` bit `j` / `j+16`; `(q - 16)*d`.
- Phase 2B-1 grouping: every lane's 8 consecutive values lie inside one GGML block (a 256-value
  K block or a 32-value 32-block-type chunk); K lanes use sub-block `j = lane >> 2` and positions
  `lpos = (lane & 3) * 8` with 8-byte ql/qh/qs strips loaded as two u32 words (Q6_K via `u32_at`
  at 2-mod-4 block offsets), while 32-block types map `bi = gidx >> 5`, `l = gidx & 31 in
  {0,8,16,24}` with tail lanes guarded by `gidx < cols`. Dequant arithmetic/association per value
  is unchanged (`(d*sc)*q - dmin*m`, Q6_K `(d*sc)*(q-32)`, Q5_0 qh bit `l+k`, etc.); only the loop
  grouping/reduction order changed. All arithmetic is f32; no f16 accumulation exists.

## Flags and engine integration

- CLI global `--moe-expert-cache-mib <MIB>` (env `LOKI_MOE_EXPERT_CACHE_MIB`), `0` allowed:
  - `0` disables GPU MoE: `--device auto` falls back to CPU; explicit `--device gpu` errors with a
    clear message naming the flag; `--gpu-layers 0`/`--device cpu` are unaffected. An explicit
    `--vram-budget-mib` is still validated (0/overflow rejected) before this early return.
  - `> 0`: explicit expert-cache reserve in MiB, counted inside `--vram-budget-mib` (below).
- `--moe-expert-format auto|raw|f16|f32|q8_0` (env `LOKI_MOE_EXPERT_FORMAT`, default `auto`)
  selects raw GGML expert storage vs packed `f16`/`f32`/`q8_0` storage as described in Phase 2A
  above; `EngineOptions.moe_expert_format` and `ServerConfig.moe_expert_format` expose it.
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
  - APIs: `plan_moe_gpu_layers`, `plan_moe_gpu_layers_with_format`, `plan_moe_from_components`
    (pure synthetic), `plan_moe_cache_bytes`, `plan_moe_cache_bytes_with_format`, `plan_gpu_layers`
    (dense/generic). The `_with_format` variants resolve `MoeExpertFormat` from the GGUF tensor
    types and size MoE caches from the resulting raw or packed slot bytes; `GpuPlan.moe_storage`
    records the resolved mode.
- `EngineOptions.moe_expert_cache_mib: Option<u64>` and `EngineOptions.moe_expert_format:
  MoeExpertFormat`; `Engine::moe_cache_stats() -> Option<MoeCacheStats>` returns stats for GPU MoE
  engines (CPU/paged-dense return `None`).
- Serve `ServerConfig.moe_expert_cache_mib` / `moe_expert_format` and `/props`: when the engine runs
  GPU MoE, `/props` adds `"moe_cache": { "slots", "shards", "keys", "resident", "hits", "misses",
  "evictions", "uploads", "uploaded_bytes", "waves", optionally "poisoned", "storage",
  "expert_format", "gate_type", "down_type", "slot_bytes" }`; omitted for dense and CPU engines.
  Legacy JSON without the optional storage fields deserializes with `None`.
- Backend labels append `, moe expert cache <N> slots / <S> shards (<K> KiB)`; raw-storage labels
  prepend `, moe experts raw <gate>/<down> (<slot_bytes> B/slot)`.
- Explicit Phase 1 errors:
  - MoE + paged KV (`--kv-page-dir`) is rejected at `Engine::load` (`EngineError::KvPaging`), in
    `load_backends`/`load_gpu_backends`, and again in `GpuShared::new` before any GPU page directory
    is created. Message: "MoE models are not supported with paged KV in Phase 1; omit
    --kv-page-dir" (paging requires the GPU backend, so it never suggests `--gpu-layers 0`/CPU).
  - Shared-expert tensors (`ffn_*_shexp.weight`) remain rejected by `validate_model`.
  - Unsupported GPU expert widths: `f16` requires even `n_embd`/`n_ff_expert`; `q8_0` requires
    both divisible by 32; errors name `--gpu-weights f16/f32/q8_0` alternatives.
  - Raw expert storage errors: `--moe-expert-format raw` with unsupported types (e.g. F32/F16
    expert tensors), gate/up type mismatch, per-layer type mismatch, unaligned widths
    (`n_embd % gate_block != 0` or `n_ff_expert % down_block != 0`), or bad tensor shape/byte size
    returns `EngineError::Inference` naming the offending tensor/type/width and the supported raw
    types; `auto` falls back to packed `--gpu-weights` in those cases.
  - Cache budget below one expert slot is rejected with a clear message.

## Stopping/pinning invariants

1. **Cache invariance (bit-exact):** same model/device/KV type/execution mode yields
   bit-identical (`f32::to_bits`) GPU logits for any cache size ≥ 1 slot, including forced
   eviction/reload every access, multi-wave layers, chunked prefill, verify rows, and hybrid GPU
   suffix. This holds for both packed and raw slots because every resident slot is filled with
   deterministic bytes (packed row arithmetic or verbatim raw row copy) and the same kernels read
   the same layout.
2. **CPU oracle:** CPU and GPU share `route_logits`/`plan_layer_routes`. CPU↔GPU logits are not
   claimed bit-exact (different floating-point reductions; packed mode also quantizes weights);
   synthetic tests assert greedy/argmax parity on conditioned fixtures and measured tolerances;
   raw tests use tightened prefill/decode bounds (solo <=1e-2/<=1.5e-2; batch verify
   <=1e-2/<=1.5e-2; mixed chunked prefill <=2e-2; hybrid <=1e-2/<=2e-2; handcrafted
   <=8e-3/<=1.5e-2) with a near-tie argmax allowance (both CPU/GPU top-2 margins <=
   min(5e-3, 2*diff); `f16` packed <=2e-2, `f32` <=1e-3; measured max diffs are reported below).

## Limitations / deferred (Phase 2A+)

- Raw GGML expert storage covers `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0` (gate/up same
  type, down any supported raw type, uniform across all layers). Other GGML types (`Q2_K`/`Q3_K`,
  `Q4_1`/`Q5_1`, IQ*/TQ*/MXFP4/etc.) and mixed gate/up or per-layer raw types fall back to packed
  storage in `auto` and error in explicit `raw`; they are not decoded by raw WGSL kernels yet.
- Raw kernels remain correctness-first per-element f32 dequant+dot scalar math, now grouped as
  8 rows x 32 lanes x 8 values/workgroup with one shared-head barrier chain and tile-vector helper
  reads; they are not block-dot SIMD/DP4A-style WGSL. No real-model benchmark has been run (none
  on disk). Dense attention/router/head tensors still use packed `--gpu-weights`.
- Host-orchestrated routing: every MoE layer does a GPU→host readback sync for its router logits
  (and the host schedules/dispatches experts). No device-side routing/resident fast path yet.
- No multi-slot MD/coordinator batching for MoE (`try_enable_md` disabled) — slots serialize
  through the shared queue/cache mutex and use the legacy per-slot KV buffers. No speculative
  drafting path change beyond using existing verify rows.
- No expert prefetch/prediction, LFU/pinning policy, or disk expert tier (`--moe-expert-dir` / MMAP
  offload); raw experts are copied from the GGUF mmap into GPU pool slots on cache misses only.
  Phase 2B-1's mapped upload ring removes the second host copy for misses when the wave fits in
  the ring (default 8 slots, capped at cache slots); waves with more misses than ring slots and
  ring-disabled/unavailable contexts use the `pack_scratch` + `queue.write_buffer` fallback
  (counted in `upload_ring_fallbacks`). No device-side routing/resident fast path yet (2B-2).
- No real-architecture MoE adapters yet: shared experts, sigmoid/group-limited routing, MLA, dense
  lead layers, per-layer expert widths, expert scales, etc. `qwen3moe` and `mixtral` top-k routing
  only.
- CPU MoE optimizations are tracked separately in `docs/MOE_CPU.md` (merged at `9bc5e3f` from
  `b8ab804`: bit-exact grouped-token batch prefill/verify/hybrid-prefix + fused gate+up/down
  decode, synthetic fixtures only). Remaining CPU MoE deferrals: AVX2-fused gate+up kernel,
  multi-token quant row-reuse, and real-model benchmarks. The GPU MoE Phase 1/2A path is unchanged
  by them.
- MoE + paged KV not supported in Phase 1/2A; MD/coordinator is disabled for MoE.

## Honest performance expectations

Phase 1 + Phase 2A are a correctness/cache foundation. Host routing adds two submits plus a
blocking readback per MoE layer; on a 48-layer model that is an estimated 5-10 ms/token of
synchronization overhead even at 100% cache hits. Miss cost is raw/repacked fill + upload per
untouched expert: packed f16 ~6.3 MB per expert for a 35B-A3B-class model, packed q8_0 ~3.5 MB,
raw Q4_K ~1.8 MB, raw Q6_K ~2.6 MB, mixed Q4_K/Q6_K ~2.1 MB (formula scales with e*ffe; phase 2A
raw slots cut upload bytes ~2.4-3.6x vs f16 and remove host dequantization but still copy blocks
into the GPU pool). With a 10 GB cache, roughly 13% of 12k f16 keys fit (~23% q8_0; more keys for
smaller raw slots). Expect phases 1/2A to remain synchronization-bound on 35B-class MoE models;
they should help fully-resident smaller MoE models and batched prefill. No claims are made for real
target models yet -- they are not downloaded. Synthetic tiny-fixture measurements are only smoke
indicators and are labeled as synthetic in the test report; they are not representative of
35B-class MoE performance. Next levers: faster/block-dot raw WGSL kernels and more raw GGML types,
device-side routing + slot table, MD batching, prefetch/prediction, LFU/pinning, disk tier via
`loki-io`, and real-model CPU MoE benchmarks (`docs/MOE_CPU.md`).

## Test coverage (Phase 1 + Phase 2A)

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
   serde `poisoned` presence/omission and new optional storage fields (`storage`, `expert_format`,
   `gate_type`, `down_type`, `slot_bytes`) including legacy JSON defaults; raw slot layout/row
   padding/sizes for all six raw types (incl. non-4B-aligned rows), raw width/zero-expert errors,
   `resolve_expert_storage` auto/raw/explicit packed resolution + gate/up mismatch, unsupported
   down type, width misalignment fallback/errors, per-layer mixed raw types Auto->packed / explicit
   Raw clear error, up-only K-quant `TinyMoeSpec::raw_moe` dimensions (`Q8_0` gate + `Q4_K` up +
   `Q8_0` down builds at K-aligned dims and reports the gate/up mismatch), raw slot stats;
   `RawQuantType::ALL` metadata consistency; raw `copy_expert_raw`
   exact row bytes + zeroed padding for all six types/mixed Q4_K/Q6_K at multi-block (e=512/ffe=768,
   Q6_K 3 blocks 630B->158 words) and padded 32-block (e=96) dims, contiguous fast path,
   out-of-range/wrong-size/packed-layout errors, malformed-metadata (wrong dims/type/byte_len/
   short slice/row width not block-aligned) -> clear `EngineError::Inference`; raw
   `plan_expert_cache_storage` smaller slots vs f16.
3. `planner::tests`: MoE layer weight set (attention + router), MoE scratch/planner selection,
   cache-aware Auto boundary tests (`plan_moe_from_components` n feasible / n+1 infeasible, key
   space cap, explicit reserve boundaries/errors), `plan_moe_cache_bytes` explicit override/zero/
   too-small/over-budget/budget-0/auto-remaining/no-room errors, scratch lower-bound tests
   covering `VERIFY_MAX` staging + batch logits, `4*n_embd` decode regions and the MoE params arena
   upper bound for alignments 64..4096 including >256, and `n_expert_used == 0` clamping top-k to 1
   (matching runtime `MoeRunnerState::new` scratch); raw format-aware Auto/explicit planner tests
   (`plan_moe_gpu_layers_with_format`/`plan_moe_cache_bytes_with_format` use raw 128000 B slots
   vs packed f16 393216 B at e=ffe=256, keyspace/cache math, breakdown `moe experts raw Q4_K/Q6_K`,
   F32-source fallback, explicit-Raw error, and a 0-GPU-layer Auto plan that carries no raw
   `moe_storage`, no raw breakdown text and no moe cache claim).
4. `gpu_moe`/`gpu` CPU tests: uniform-limit wave-cap formula, RAII override-guard reset on drop and
   panic unwinding, the `min_uniform_buffer_offset_alignment > 4096` shared bound helper, and
   64-byte `MoeRawParams` size/offset layout.
5. CLI flag parse/overflow tests (`--moe-expert-cache-mib`, `--moe-expert-format` values/aliases/
   invalid); serve `/props` `moe_cache` presence/absence and storage-field tests, including a
   raw-expert (Q8_0) engine whose HTTP JSON reports `storage:"raw"`, `expert_format:"Q8_0/Q8_0"`,
   `gate_type`/`down_type:"Q8_0"` and `slot_bytes`.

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
- **Phase 2A raw experts:** for all six raw types (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q5_0) plus the
  mixed Q4_K gate/up + Q6_K down fixture, using multi-block K rows (e=512, ffe=768: gate/up 2
  blocks, down 3 blocks; Q6_K rows 420B/630B) and padded 32-block rows (e=ffe=96: Q8_0/Q4_0/Q5_0
  rows 102/54/66B padded to words): raw slot layout/stats (`storage=raw`, gate/down types,
  slot_bytes), bit-exact solo cache invariance full vs 1-slot/top-k, CPU-reference prefill/decode
  parity with tightened bounds (prefill <=1e-2, decode <=1.5e-2), greedy floor >=5/6 and near-tie
  rule (mismatch allowed only when both CPU and GPU top-2 margins <= min(5e-3, 2*measured diff));
  raw chunked batch prefill (40 tokens) + `verify_tokens` rows 1..=8 full vs 1-slot bit-exact for
  f16 and int8 KV, plus CPU parity on batch verify rows (4 rows: prefill <=1e-2, rows <=1.5e-2)
  and mixed 40-token chunked CPU batch prefill (measured 0.01193, bound 2e-2); raw forced
  `wave_cap=2` and forced 2-slot shards (`[2,2,1]` for 5 slots, exact shard buffer sizes) bit-exact
  for all six raw types; raw mixed hybrid GPU suffix parity/greedy vs all-GPU raw (measured
  prefill 0.00527, decode max 0.01380, greedy 6/6; bounds 1e-2/2e-2); raw mixed + int8 KV
  snapshot/restore bit-exact across shared contexts; raw poison fail-stop plus raw copy-failure
  hook after cache acquire poisoning with zero uploads and sibling-slot rejection (regression
  verifies hit-only waves leave the hook armed); Q6_K
  negative-scale (sc bytes >=128) multi-block parity; handcrafted raw GGML blocks (zero-d blocks,
  negative Q6_K scales, high qh bits, extreme i8/nibbles, reduced extreme scales; independent of
  the in-repo encoder with per layer/expert/tensor block phase) parity vs CPU `quant.rs`
  dequantization + bit-exact 1-slot cache (measured/bounds below); all parity paths reject
  non-finite logits/diffs via the finite-checking `max_abs_diff` helper, `assert_argmax_close`
  and `top2_margin`; two-slot interleaved raw
  decode sharing a 3-slot cache (bit-exact vs full single-slot reference, accounting, sibling
  poison visibility); raw Auto in engine chooses raw slots (8 keys at 128000 B vs packed 5 at
  393216 B with a 2 MiB cache; multi-block fixture) and explicit f16/q8_0 force packed
  stats/labels; explicit raw on F32 experts errors; Auto on F32 stays packed.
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

Measured on the RTX 4080 (Vulkan) synthetic fixture tests: CPU<->GPU greedy tokens matched on
the conditioned `qwen3moe`/`mixtral` packed fixtures; measured max packed logit differences were
~8.9e-4 (`f16` GPU weights, `qwen3moe`), ~1.1e-3 (`f16`, `mixtral`), and ~4.2e-7 (`f32`,
`qwen3moe`), well inside the 2e-2 / 1e-3 test tolerances. Packed quantized-source GPU parity
against F32-source fixtures matched the CPU quantization error scale: Q4_K->F16 max prefill diff
0.726 (CPU F32-vs-Q4_K reference 0.723; decode max diff 1.441, greedy tokens 5/7 on the random
fixture); Q8_0->F16 max diff 0.0245 (CPU reference 0.0102; calibrated bound 0.08 =
min(0.02*3+0.02, 0.1); greedy tokens matched on the conditioned small fixture). Cache invariance
was bit-exact across all tested packed formats/caches, including Q4_K/Q8_0 sources, multi-shard
pools, chunked prefill, verify rows, hybrid suffix, forced wave caps and int8-KV snapshots.

Phase 2A raw-expert measurements (RTX 4080 Vulkan, synthetic `qwen3moe` fixtures; F32 attention/
router/head with raw expert tensors; 2 layers; K-block fixture dims e=512, ffe=768, n_expert=4
(gate/up 2 blocks; down 3 blocks; Q6_K gate/up rows 420 B = 105 words, down rows 630 B -> 158
words with 2 B padding; Q4_K row 576 B = 144 words); 32-block fixture dims e=96, ffe=96,
n_expert=8 (Q8_0/Q4_0/Q5_0 rows 102/54/66 B padded to 26/14/17 words); packed comparison is
packed f16 `--gpu-weights`):

| Raw gate/up + down | Fixture | Raw slot bytes | Packed f16 slot bytes | Size ratio | CPU prefill max diff | CPU decode max diff | Greedy tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K + Q4_K | K-block e512/ffe768 | 663552 | 2359296 | 3.56x smaller | 0.005901 | 0.009636 | 6/6 |
| Q5_K + Q5_K | K-block e512/ffe768 | 811008 | 2359296 | 2.91x smaller | 0.006162 | 0.010081 | 6/6 |
| Q6_K + Q6_K | K-block e512/ffe768 | 968704 | 2359296 | 2.44x smaller | 0.006595 | 0.009362 | 6/6 |
| Q4_K + Q6_K (mixed) | K-block e512/ffe768 | 765952 | 2359296 | 3.08x smaller | 0.005778 | 0.009707 | 6/6 |
| Q8_0 + Q8_0 | 32-block e96/ffe96 | 29952 | 55296 | 1.85x smaller | 0.001513 | 0.002125 | 6/6 |
| Q4_0 + Q4_0 | 32-block e96/ffe96 | 16128 | 55296 | 3.43x smaller | 0.001459 | 0.002216 | 6/6 |
| Q5_0 + Q5_0 | 32-block e96/ffe96 | 19584 | 55296 | 2.82x smaller | 0.001343 | 0.001941 | 6/6 |

All solo parity draws use prefill <=1e-2 and decode <=1.5e-2 (1.5-2.3x the largest measured K-block
values and ~4-5x the 32-block values). Argmax/greedy mismatches are accepted only when both the
CPU and GPU top-2 logit margins are <= min(5e-3, 2 * measured max diff); the greedy floor is >=5/6
per fixture. All seven current fixtures measured 6/6 greedy matches. (At the earlier e=256/e=64
dims Q8_0 had one 5/6 near-tie at CPU margin 0.000391 and max diff 0.001027, which the rule
covers.) Additional raw measurements: Q6_K negative-scale multi-block (all sub-block scale bytes
patched to negative i8 values >=128) prefill diff 0.002788 / decode max 0.004466 (Phase 2B-1
kernels); handcrafted edge-block fixtures independent of the in-repo encoder (zero-d every 4th
block, negative Q6_K scales, high qh bits, extreme i8/nibble values, reduced extreme scales; block
phases seeded per layer/expert/tensor) measured prefill diffs 0.000882-0.002981 and decode max
0.001211-0.005175 across all seven fixtures (Q4_K 0.000882/0.001211, Q5_K 0.001513/0.003086, Q6_K
0.002002/0.005175, mixed Q4_K/Q6_K 0.002981/0.004344, Q8_0 0.001480/0.002614, Q4_0
0.001058/0.001372, Q5_0 0.001038/0.001457); bounds 8e-3 prefill / 1.5e-2 decode (~2.7-2.9x the
worst measured values; >=5x for the 32-block Q8_0/Q4_0/Q5_0 types), argmax matches 7/7 on all seven fixtures (floor
>=6/7, same near-tie rule), cache invariance bit-exact; raw mixed hybrid suffix prefill 0.005275, greedy decode max
0.013807, 6/6; raw batch verify-row CPU parity prefill <=1e-2/rows <=1.5e-2 and mixed chunked 40-token
CPU batch prefill (bound 2e-2; Phase 2B-1 measured values stay within the same bounds, parity table
above is the exact fresh run). Raw cache invariance (bit-exact) passed across all
six types/mixed for full vs 1-slot/top-k solo caches, chunked batch prefill, verify rows 1..=8,
forced wave cap 2, forced multi-shard `[2,2,1]` pools, mixed hybrid suffix, int8 KV, multi-slot
interleaved decode, and raw snapshot restore.

Slot/upload savings are exactly `slot_bytes` per expert miss (stats `uploaded_bytes == misses *
slot_bytes`). Formula: raw slot = `4 * (2*ffe*row_words_embd + e*row_words_ff)` bytes with
`row_words = ceil(((cols / block_size) * block_bytes) / 4)`; packed f16 = `6*e*ffe` bytes; packed
f32 = `12*e*ffe`; packed q8_0 (block-aligned) = `27*e*ffe/8` bytes. For the mixed Q4_K/Q6_K
K-block fixture that is 765952 B vs 2359296 B f16 (saves 1593344 B = 67.5% per expert upload) and
vs 1327104 B packed q8_0 (saves 561152 B = 42.3%); Q4_K/Q4_K raw saves 1695744 B (71.9%) vs f16.
At the smaller planner fixture (e=ffe=256) mixed raw is 128000 B vs 393216 B f16 (3.07x smaller,
saves 265216 B = 67.4%). Q8_0 raw (29952 B at e=ffe=96) is 3.7% smaller than packed q8_0
(31104 B) and removes host dequantization/repacking.

Synthetic-only: no real MoE model files were available, so no real-model throughput/tok-s numbers
are claimed. The tree has 85 new MoE tests relative to the pre-MoE master (54 Phase 1 tests already
in `40ccd0c` + 23 from the Phase 2A/polish branch + 8 from Phase 2B-1: 2 `moe_perf`, 2 `synth_moe`,
2 `moe_upload` pure tests, 2 GPU upload-ring tests), and the merged `b8ab804` CPU MoE
optimizations add 12 runnable CPU MoE tests (+1 ignored manual bench-fixture writer). Workspace:
**440 unit/integration tests pass + 2 `loki-io` doctests = 442 passing test cases, 1 ignored
helper** (engine 244 passed of 245, CLI 12, GGUF 70, tokenizer 7, registry 4, serve 54, loki-io
49); all pass with `cargo test --workspace` and with `LOKI_GPU_ADAPTER=__no_such_adapter__` (GPU
tests skip cleanly with skip messages; GPU-gated MoE tests: 24 `gpu_moe`/audit + 5 engine
integration = 29; no-adapter skip lines include the 2 new upload-ring GPU tests).
Dense/paged regression checks on the merged release binary: Qwen2.5-0.5B GPU f16 32-token raw
output byte-identical to the master baseline (` Paris. It is the largest city in Europe and the
second largest in the world. It is also the capital of the department of Paris. It is located
in`), paged smoke output identical to dense, dense 64-token GPU bench ctx 512 (5 runs) baseline
median 235.93 tok/s vs merged 240.85 tok/s (both runs include a cold first-run outlier; warm runs
overlap, within noise). Phase 2B-1 re-verified the same dense/paged quick checks (see below).

## Phase 2B-1 - Instrumentation, synthetic bench, fast raw kernels, upload ring

Status: implemented on branch `feat/moe-2b1` (on top of master `4f34a51`); Phase 2B-2
(device-side routing + fully-resident fast path) is not started. All numbers in this section are
**synthetic** (`tiny`/`mid` fixtures below); no real MoE checkpoint has been benchmarked.

### Perf counters and profiling (`crates/loki-engine/src/moe_perf.rs`)

`MoePerfStats` (`Debug + Clone + Default + PartialEq + Eq + Serialize + Deserialize`, serde default
for forward compatibility) is stored lock-free in `MoePerfAccum` on `GpuMoe` and exposed by
`GpuShared::moe_perf_stats()`, `Engine::moe_perf_stats()` and (for GPU MoE engines only)
`/props.moe_perf`:

- Event counts (always on, relaxed atomics): `router_syncs` (one per MoE layer router readback),
  `ffn_submits` (`run_moe_ffn` calls with routed work), `wave_submits` (wave queue submissions;
  `>= ffn_submits`), `upload_ring_misses` (misses staged through the mapped ring),
  `upload_ring_fallbacks` (misses using `pack_scratch` + `queue.write_buffer`),
  `upload_ring_stalls` (ring acquisitions that waited for an in-flight copy), and reserved 2B-2
  counters `fast_layers`/`fast_calls`/`fast_submits` (always 0 on the host-routed path).
- Host stage nanoseconds, populated **only** when `LOKI_MOE_PROFILE` is set at process start
  (non-empty and not `0`/`false`/`off`; read once via `OnceLock`):
  `host_router_sync_ns` (map/poll/readback wait), `host_plan_ns` (`plan_layer_routes`),
  `host_pack_copy_ns` (pack/copy into scratch or ring, including ring remap waits),
  `host_upload_submit_ns` (ring copy encoding or fallback `write_buffer` calls), and
  `host_ffn_encode_submit_ns` (params arena build/write, compute pass encoding and wave submit).
  Without `LOKI_MOE_PROFILE` these fields stay 0 and only counts/scalar work are recorded.
- `router_syncs`, `ffn_submits`, `wave_submits`, `host_router_sync_ns`, `host_plan_ns`,
  `host_pack_copy_ns`, `host_upload_submit_ns` and `host_ffn_encode_submit_ns` are instrumented in
  `forward_moe_core` / `moe_batch_layers` / `run_moe_ffn`. Host timers are CPU-side measurements;
  because FFN waves are submitted asynchronously and the next layer's router readback blocks, GPU
  FFN compute latency is largely reflected inside `host_router_sync_ns` (and `ffn_submit` host
  time covers encoding/submission only). `/props` omits `moe_perf` for dense/CPU engines and emits
  it next to `moe_cache` for GPU MoE; serve tests assert presence/absence and zeroed-at-load
  fields.

### Synthetic fixtures and benchmark (`src/synth_moe.rs`, `examples/moe_cache_bench.rs`)

`synth_moe.rs` is compiled under `#[cfg(test)]` or the new `fixtures` Cargo feature (the example
has `required-features = ["gpu", "fixtures"]`). `SyntheticMoeSpec` + `write_synthetic_moe(path,
&spec)` build a deterministic `qwen3moe` GGUF through `loki_gguf::builder` and
`quant_convert::encode_f32`: byte-tokenized ASCII vocab (256 tokens, one token per ASCII byte),
dense F16 attention/router/embedding tensors, F32 1-D norms, and mixed raw experts (Q4_K gate/up +
Q6_K down). Expert tensors are generated/quantized **one expert at a time** and appended to the
per-tensor buffer, capping f32 working memory; output is written atomically.

| Preset | Layers x experts (top-k) | e / ffe | Raw slot bytes | Keys | Raw expert pool |
|---|---|---:|---:|---:|---:|
| `tiny` | 4 x 16 (top-2) | 256 / 512 | 254976 | 64 | 16,318,464 B (15.6 MiB) |
| `mid` | 8 x 32 (top-4) | 1024 / 512 | 1,019,904 | 256 | 261,095,424 B (249.0 MiB) |
| `large` (optional) | 16 x 64 (top-8) | 1024 / 512 | 1,019,904 | 1024 | ~996 MiB (not benchmarked here) |

`moe_cache_bench` flags: `--preset tiny|mid|large`, `--mode decode|prefill|multi-slot`, `--slots
N[,N]`, `--format raw|f16`, `--cache-frac PCT[,PCT]` (percent of key space, mapped to an integer
MiB cache budget and reported with requested/effective slots), `--runs N`, `--prompt-len N`,
`--decode-tokens N`, `--context N`, `--fixture-dir DIR` (default `%TEMP%\loki-moe-bench`),
`--json`, and `--fast-path auto|off` (accepted; 2B-1 always runs the legacy host-routed path).
Fixtures are reused from the cache directory; generation prints a `[synthetic]` line to stderr.
Each config runs one warmup request before measured runs; `--json` emits synthetic-labeled config
metadata, per-run cache/perf deltas, and summary medians including host-stage ms and ring
counters. Example:

```text
LOKI_MOE_PROFILE=1 cargo run --release -p loki-engine --features fixtures --example moe_cache_bench -- \
  --preset mid --mode decode --format raw --cache-frac 100,50,25 --runs 5 --prompt-len 16 --decode-tokens 16 --json
```

### Raw WGSL kernel rewrite

All six `moe_raw_*.wgsl` shaders (entry names `gate_up`/`down`, `MoeRawParams` unchanged at
64 B) were rewritten from one-row-per-workgroup/256-thread tree reduction to **8 rows x 32 lanes x
8 consecutive values per lane per 256-value chunk** (see the raw-kernel section above for the
mapping and per-type header/helper details). One barrier after the per-lane sums is followed by 5
barrier-separated lane-tree steps reducing all 8 rows in parallel; every thread reaches every
barrier and invalid rows/pairs/tail lanes are load/store-guarded. Raw dispatch now uses
`row_grid(rows.div_ceil(8))` (`ffe` for gate_up, `e` for down) with `z = pair_len`; packed kernels
and dispatch are untouched. Summation order changed (chunk -> k -> lane-tree), so CPU<->GPU parity
was re-measured while cache invariance stays bit-exact across slot/shard/wave/pair layouts.

Fresh RTX 4080 parity after the rewrite (same fixtures/bounds as the Phase 2A table above;
measured max diffs): K-block solo prefill 0.005778-0.006595 / decode max 0.009362-0.010081;
32-block solo prefill 0.001343-0.001513 / decode max 0.001941-0.002216; all seven fixtures 6/6
greedy matches. Q6_K negative-scale multi-block prefill 0.002788 / decode 0.004466; handcrafted
edge-block prefill 0.000882-0.002981 / decode max 0.001211-0.005175 (bounds 8e-3/1.5e-2, argmax
7/7, floor >=6/7); mixed Q4_K/Q6_K hybrid suffix prefill 0.005275 / greedy decode max 0.013807,
greedy 6/6 (bounds 1e-2/2e-2). Batch/verify (f16+int8 KV), chunked mixed batch prefill (bound
2e-2), forced multi-wave/multi-shard, Q6_K negative scales, handcrafted edge blocks, hybrid
snapshot, multi-slot interleaved decode, and poison/copy-failure tests all pass unchanged; no
calibrated bound needed loosening. Raw kernel compute improvements are visible mainly when FFN
work is a larger share (mid prefill below); fully resident decode is dominated by router readback
sync and dense attention.

### Mapped upload ring (`crates/loki-engine/src/moe_upload.rs`)

`MoeUploadRing` keeps `min(cache_total_slots, 8)` persistent buffers (`MAP_WRITE | COPY_SRC`,
created mapped) of one expert slot each with states `Mapped -> Idle -> InFlight(SubmissionIndex)`.
In `run_moe_ffn`, when a wave's misses fit in the ring (each wave has at most `wave_cap` groups and
the ring depth is `min(total_slots, 8)`):

1. For each miss, acquire the next ring slot (mapping/remapping it; if it was `InFlight`, wait with
   `Maintain::wait_for(submission)` and count `upload_ring_stalls`), pack/copy the expert directly
   into the mapped slice (`pack_expert`/`copy_expert_raw` validation and poison behavior
   unchanged; injected copy-failure hook fires on raw misses after cache acquire before ring
   acquire), and unmap (`finish`).
2. Encode `copy_buffer_to_buffer(ring[slot] -> shard, local*slot_bytes, slot_bytes)` at the top of
   the wave command encoder before any compute dispatch passes.
3. Submit the wave, then `mark_submitted(slot, submission)`, call `note_upload(slot_bytes)` per
   miss and increment `upload_ring_misses`.

Errors abort/unmap any mapped slots, poison the cache as before, and leave zero in-flight ring
slots/zero uploads on the injected failure. Fallback to the existing `pack_scratch` +
`queue.write_buffer` path (same shard bytes, per-miss `upload_ring_fallbacks`) happens when
`LOKI_MOE_UPLOAD_RING=0/false/off`, when ring creation fails (invalid/oversized slot), or when a
wave has more misses than ring slots (e.g. large prefill waves: a 16-expert layer wave with ring
depth 8 uses fallback). Invariants verified on success: `uploads == misses`,
`uploaded_bytes == misses * slot_bytes`, `upload_ring_misses + upload_ring_fallbacks == misses`
(on pure ring/fallback runs each one equals misses), and ring vs fallback logits are bit-exact
(`moe_raw_upload_ring_multimiss_wrap_and_fallback_parity`, tiny 2-slot cache forcing multi-miss
waves and ring wraps, `upload_ring_stalls > 0`). `moe_upload_ring_lifecycle_wrap_abort_and_copy`
covers initial-map/Idle/InFlight transitions, wrap waits/stalls, abort/unmap recovery, copy
contents, and invalid constructor arguments; fallback parity uses a RAII test override
(`TestUploadRingDisabled`) to disable the ring at context creation.

### Synthetic before/after measurements (RTX 4080 Vulkan)

Saved bench binaries with identical instrumentation: **S0** = old raw kernels + fallback
(`LOKI_MOE_UPLOAD_RING=0`), **S1** = new raw kernels + fallback (`LOKI_MOE_UPLOAD_RING=0`), **S2**
= new raw kernels + mapped ring (default). `LOKI_MOE_PROFILE=1` on all runs; fixture `seed` and
prompt bytes deterministic; one warmup request per config; medians over `--runs` measured runs.
Decode rows use `--prompt-len 16 --decode-tokens 32` (runs=9 tiny, 5 mid) for fully resident and
`--decode-tokens 16` (runs=9 tiny, 5 mid) for partial cache; f16 rows use `--format f16`.

Fully resident decode (raw and f16; f16 path/code unchanged across S0-S2, so its spread shows the
synthetic run-to-run noise floor):

| Fixture | Format | S0 ms/tok | S1 ms/tok | S2 ms/tok | S2 tok/s |
|---|---|---:|---:|---:|---:|
| tiny | raw | 0.8316 | 0.8678 | 0.8133 | 1229.6 |
| tiny | f16 | 0.8109 | 0.8479 | 0.8159 | 1225.6 |
| mid | raw | 2.1761 | 2.0952 | 2.0996 | 476.3 |
| mid | f16 | 2.1074 | 2.0915 | 2.1108 | 473.7 |

Prefill, 64-token prompt, raw, 100% cache (`--mode prefill --prompt-len 64 --decode-tokens 1`;
runs=9 tiny, 5 mid):

| Fixture | S0 prompt ms (tok/s) | S1 prompt ms (tok/s) | S2 prompt ms (tok/s) |
|---|---|---|---|
| tiny | 7.925 (8076) | 7.316 (8748) | 6.419 (9970) |
| mid | 32.499 (1969) | 25.681 (2492) | 23.341 (2742) |

The raw kernel rewrite's cleanest signal is prefill where FFN compute is a larger share: S1 vs S0
is ~1.08x on tiny and ~1.27x on mid (S2 has no misses at 100% hits, so its extra delta is run
noise). Fully resident decode is within ~?5% run noise / small (~4% mid raw) kernel gain because
host routing readback sync and dense attention dominate; f16 vs raw at 100% hits differs by only
a few percent at these fixture sizes.

Partial-cache decode, raw (`--cache-frac 50,25 --prompt-len 16 --decode-tokens 16`; runs=9 tiny,
5 mid; misses/token and uploaded KiB/token are identical across S0/S1/S2 by construction):

| Fixture | Cache | Eff. slots | Misses/tok | KiB/tok | S0 ms/tok | S1 ms/tok | S2 ms/tok | S1 upload ms | S2 upload ms | S2 ring m/f/stalls per run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tiny | 50% | 32/64 | 1.562 | 389.1 | 0.8355 | 0.8044 | 0.8008 | 0.569 | 0.267 | 31 / 19 / 31 |
| tiny | 25% | 16/64 | 2.844 | 708.1 | 0.9246 | 0.8591 | 0.8394 | 1.033 | 0.488 | 59 / 32 / 59 |
| mid | 50% | 128/256 | 9.531 | 9493.1 | 3.6564 | 3.4785 | 3.2151 | 12.344 | 7.503 | 177 / 128 / 177 |
| mid | 25% | 64/256 | 15.250 | 15189.0 | 4.5154 | 4.7619 | 4.0765 | 19.562 | 7.710 | 317 / 171 / 317 |

`upload ms` is the median per-run `host_upload_submit_ns` (ring copy encoding vs fallback
`write_buffer` calls). Ring misses + fallbacks per run exactly equals misses (e.g. mid 50%:
177+128=305 = 9.531 misses/tok x 32 processed tokens; mid 25%: 317+171=488 = 15.250 x 32); the
fallback share is from prefill waves with more than 8 groups (large prefill) while single-token
decode waves always fit. S2 vs S1 partial-cache decode improves 7.6% (mid 50%), 14.4% (mid 25%),
and 2.0-2.3% on tiny 25%; `host_upload_submit_ns` drops ~2.1-2.5x. `host_pack_copy_ns` rises (e.g.
mid 25% 22.918 -> 26.641 ms/run) because ring acquisition waits for in-flight copies
(`upload_ring_stalls`, 177 and 317 per run) are included in that stage timer; ring stalls equal
ring misses in these evenly-wrapping runs.

Multi-slot aggregate decode, fully resident raw tok/s (`--mode multi-slot --prompt-len 16
--decode-tokens 16`; tiny runs=5, mid runs=3; ring inactive at 100% hits):

| Fixture | Slots | S0 tok/s | S1 tok/s | S2 tok/s |
|---|---:|---:|---:|---:|
| tiny | 1 | 997.3 | 990.8 | 1067.0 |
| tiny | 2 | 1338.1 | 1324.6 | 1254.1 |
| tiny | 4 | 1351.1 | 1427.4 | 1351.2 |
| tiny | 6 | 1344.5 | 1437.4 | 1437.2 |
| mid | 1 | 341.2 | 388.4 | 402.3 |
| mid | 2 | 452.9 | 514.6 | 497.2 |
| mid | 4 | 464.5 | 522.4 | 532.2 |

Mid multi-slot gains ~11-14% from the kernel rewrite (S1 vs S0); tiny is within run noise; S2 vs
S1 at 100% hits is noise (ring unused). Aggregate throughput plateaus (~1.35k tok/s tiny, ~0.52k
tok/s mid) because multi-slot MoE still uses legacy per-slot runners serialized on the shared
cache mutex with host routing sync per layer; MD batching for MoE is deferred.

Stage split from `moe_perf_stats` (S2 medians per run, ms; wall covers the full measured request):

| Config | Wall ms | router_sync | plan | pack_copy | upload_submit | ffn_encode_submit | ring m/f/stalls |
|---|---:|---:|---:|---:|---:|---:|---|
| tiny raw decode 100% | 28.41 | 9.951 | 0.177 | 0 | 0 | 6.454 | 0 / 0 / 0 |
| mid raw decode 100% | 76.06 | 31.497 | 0.524 | 0 | 0 | 20.154 | 0 / 0 / 0 |
| mid raw decode 50% | 78.79 | 27.863 | 0.326 | 16.674 | 7.503 | 12.690 | 177 / 128 / 177 |
| mid raw decode 25% | 95.72 | 34.010 | 0.329 | 26.641 | 7.710 | 13.129 | 317 / 171 / 317 |

Fully resident decode is dominated by router/attn sync + FFN compute wait in `router_sync` and
host encoder submit time; at 50%/25% cache, per-run misses upload ~10/15 MiB/token-equivalent
(9.5/15.3 MiB x 32 tokens) and ring stalls + pack/copy become the largest host stage. These are
synthetic small/mid fixtures; no real 35B-class throughput is claimed.

Dense/paged regression checks on the Phase 2B-1 release `loki.exe`: Qwen2.5-0.5B GPU f16
32-token raw output byte-identical to the `53f4833` baseline (` Paris. It is the largest city in
Europe and the second largest in the world. It is also the capital of the department of Paris. It
is located in`); paged smoke (`--ctx-size 512 --kv-page-dir ... --kv-pool-mib 16`) identical to
dense; dense 64-token GPU bench ctx 512 (5 runs, two trials) baseline medians 238.72 / 233.70
tok/s vs Phase 2B-1 234.65 / 233.25 tok/s (overlapping warm runs, within noise; dense/paged code
paths untouched).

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
- Phase 2A raw storage: `ExpertStorageMode::{Packed,Raw}` + `RawExpertKind{gate_ty,down_ty}` +
  `RawQuantType::{Q4_K,Q5_K,Q6_K,Q8_0,Q4_0,Q5_0}`; `ExpertSlotLayout::from_storage` supports both
  modes, `copy_expert_raw` copies verbatim raw rows with zeroed 4-byte row padding, and
  `resolve_expert_storage` implements auto/raw/packed resolution with per-layer scan and
  shape/byte-size validation. `MoeRawParams` (64 B) drives six raw WGSL modules with `gate_up` and
  `down` entry points (same bindings/256-thread tree reduction). `GpuPlan.moe_storage`,
  `GpuMoe.plan.layout.storage` (single source of truth `ExpertSlotLayout.storage`) and
  `MoeCacheStats` storage fields carry/report the mode; 0-GPU-layer Auto plans set
  `moe_storage = None` and print no raw claim. Planner `_with_format` variants size caches from
  the resolved slot bytes.
- Routing non-finite semantics documented above (NaN row → zeros before softmax; +inf equal
  share; NaN row -> all-zero logits -> uniform softmax -> lowest min(top_k, n_expert) experts
  selected with equal renormalized weights; total_cmp ordering).
- **Raw-expert audit follow-ups:** multi-block K-quant rows (e=512/ffe=768: gate/up 2 blocks,
  down 3 blocks, Q6_K rows 420B/630B) and padded 32-block rows (e=ffe=96: Q8_0/Q4_0/Q5_0 rows
  102/54/66B) exercise unaligned byte offsets and row padding; Q6_K negative-scale patching and
  handcrafted raw GGML blocks independent of the in-repo encoder validate kernel dequant against
  `quant.rs` (zero d, negative scales, high qh bits); per-layer mixed raw types, malformed tensor
  metadata/row widths, and a raw copy-failure hook after cache acquire verify clear
  `EngineError::Inference` and wave-loop poison/fail-stop (zero uploads, sibling slot blocked);
  parity bounds tightened to prefill <=1e-2 / decode <=1.5e-2 with near-tie argmax rule requiring
  both CPU and GPU top-2 margins <= min(5e-3, 2 * measured diff), greedy floor >=5/6, plus CPU
  parity on batch verify rows and chunked mixed batch prefill; a 0-GPU-layer Auto plan carries no
  raw storage/breakdown text; duplicate `GpuShared.moe_storage` / `MoeCachePlan.storage` fields
  were removed (`ExpertSlotLayout.storage` is the single source of truth); serve `/props` raw
  engine stats and two-slot interleaved raw decode/sibling poison tests added.
- **Polish follow-ups (merged at `9bc5e3f`):** raw copy-failure hook now consumed only in the
  raw miss branch immediately before `copy_expert_raw` (hit-only waves leave it armed; regression
  warms all keys then checks an armed hook survives a hit-only step); `max_abs_diff` and
  `assert_argmax_close`/`top2_margin` reject non-finite inputs/diffs and every compared raw
  CPU/GPU row asserts finiteness (solo, batch, verify rows, hybrid, Q6_K negative-scale,
  handcrafted, plus packed parity folds); `TinyMoeSpec::raw_moe` includes `up_ty.block_size()` in
  its K-quant dimension choice (regression builds Q8_0 gate + Q4_K up + Q8_0 down at e=ffe=256 and
  checks the clear gate/up mismatch error); handcrafted edge-block scales reduced and block phases
  seeded per layer/expert/tensor (measured prefill 0.000882-0.002981, decode max
  0.001209-0.005166; bounds 8e-3/1.5e-2; argmax 7/7, floor >=6/7).
- Phase 2B-1 adds `examples/moe_cache_bench.rs` (synthetic fixtures only), `src/synth_moe.rs`,
  `src/moe_perf.rs`, and `src/moe_upload.rs`; no real MoE throughput numbers are claimed.
- Engine unit tests share one test wgpu device (see above); production still creates one device
  per `GpuShared`.
