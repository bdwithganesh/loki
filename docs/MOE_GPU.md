# MoE Hybrid GPU Execution + Host-Authoritative Expert Cache (Phase 1 + Phase 2A Raw Experts + Phase 2B-1/2B-2 + Low-Bit and Batch-2/3 Raw Experts + Phase 2C-1 Layer-Pinned Partial Fast Path + Phase 2C-2 Multi-Row Host-Routed Batch Kernels)

Status: **Phase 1, Phase 2A raw GGML expert storage (28 raw types: six original + nine low-bit +
nine batch-2 + four batch-3), Phase 2B-1 (performance counters/profiling, synthetic MoE bench fixtures, 8-row x
32-lane x 8-value raw WGSL kernels, and the mapped upload ring, including audit follow-ups),
Phase 2B-2 (device-side routing + fully-resident fast path), Phase 2C-1 (layer-pinned partial
fast path under the existing `--moe-fast-path auto|off`), and Phase 2C-2 Scope A (row-tile-4
multi-row kernels for legacy host-routed batch groups, per-pair bit-exact on the tested RTX 4080
Vulkan adapter, with additive `batch_*` perf counters) are implemented.** Phase 2C-1 pins a
deterministic prefix of GPU layers as eagerly preloaded static blocks when the complete expert
cache does not fit or cannot be layer-aligned, runs that prefix device-routed with no host sync /
no cache lock, and leaves the remaining layers on the unchanged host-routed legacy path; `/props.moe_perf`
reports startup `preload_ns`/`preload_slots`/`preload_bytes`; no WGSL/raw/param/planner-math changes.
Phase 2C-2 Scope A appends `ROW_TILE = 4` `gate_up_rows`/`down_rows` entries to the packed and all
28 raw shaders and dispatches them for host-routed batch groups with `pair_len > 1` (outputs stay
at the original grouped pair index, so combine/weights/params/bind groups are untouched; solo
decode, `moe_batch_fast`, the pinned fast prefix of `moe_batch_mixed`, and the CPU-hybrid
GPU-suffix runner keep existing single-row paths, while mixed-call legacy suffix layers use rows
and count `batch_*`); `batch_pair_groups`/`batch_pairs`/`batch_weight_passes` report the
weight-pass reduction (`~2.9-3.0x` fewer passes on legacy-batch layers in synthetic fixtures;
end-to-end synthetic wall results are within noise because host router syncs/uploads dominate).
Rows-on vs rows-off outputs are verified bit-exact on the tested RTX 4080 Vulkan adapter; the
shipped rows-on/rows-off tests are the per-platform oracle (other WGSL backends/drivers may
contract/reassociate differently by a few ULP).
Phase 1 covers existing `qwen3moe` and `mixtral` semantics on the GPU
backend with packed `f16`/`f32`/`q8_0` expert storage. Phase 2A adds raw GGML expert slots
(`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0`, low-bit `Q2_K`, `Q3_K`, `MXFP4`, `IQ2_XXS`,
`IQ2_XS`, `IQ2_S`, `IQ4_XS`, `IQ1_S`, `IQ1_M`, batch-2 `Q4_1`, `Q5_1`, `Q8_1`, `Q8_K`,
`Q2_0`, `Q1_0`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, and batch-3 `TQ1_0`, `TQ2_0`, `NVFP4`, `PTQ1_0`;
same gate/up type, any supported down type -
e.g. Q4_K_M gate/up `Q4_K` + down `Q6_K`) copied verbatim from the GGUF mmap and decoded in
dedicated WGSL kernels, selected with `--moe-expert-format auto|raw|f16|f32|q8_0` (default
`auto`). The target large MoE checkpoints (DeepSeek / MiMo / MiniMax / GLM / Qwen4) are not
downloaded yet; verification is against synthetic tiny MoE fixtures whose weights come from the
same GGUF builder/quantizers a real checkpoint uses. Everything below is explicit about what is
implemented and what is **not** done yet.

**Low-bit raw expansion:** adds nine low-bit GGML
expert types - `Q2_K`, `Q3_K`, `MXFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ4_XS`, `IQ1_S`, `IQ1_M`
- to the raw GGML expert pool, host-path kernels, and Phase 2B-2 device-routed dev kernels. All
nine implement exact `quant.rs`-verified dequantization in WGSL (including IQ grid/sign lookup
tables in a read-only storage buffer at binding 6), raw layout/copy/auto-resolution, synthetic
parity/cache-invariance/fast-path tests, and pure-type slot-byte reductions of 3.69x-10.19x vs
f16 (1.56-4.25 bits/value; the 2.22x value is the mixed Q8_0/MXFP4 pair).

**Batch-2 raw expansion (24 total):** adds nine more raw GGML expert types - `Q4_1`, `Q5_1`,
`Q8_1`, `Q8_K`, `Q2_0`, `Q1_0`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S` - with the same raw storage, auto
resolution, 8-row kernels, dev entry points, and binding-6 tables (extended with the IQ3_XXS and
IQ3_S grid words) as the prior 15 types. Pure-type slot-byte reductions span 1.75x-14.22x vs f16
at `e=512/ffe=768` (5.0-9.125 bits/value for Q4_1/Q5_1/Q8_1/Q8_K, plus 1.125-4.5 bits/value for
Q1_0/Q2_0/IQ4_NL/IQ3_XXS/IQ3_S); row word padding is exact (e.g. 18 B IQ4_NL rows at e=96 pad
54 B to 14 words). Remaining GGML types after batch-2 were the four batch-3 types
(`TQ1_0`, `TQ2_0`, `NVFP4`, `PTQ1_0`) and the legacy repacked layout variants; no real MoE
checkpoint is on disk, so all measurements are synthetic. See "Batch-2 raw GGML expert types"
below for its per-type slots, WGSL notes, table offsets, and measured RTX 4080 parity.

**Batch-3 raw expansion (28 total):** adds the final four standard GGML expert types -
`TQ1_0` (256 values / 54 B), `TQ2_0` (256 / 66 B), `NVFP4` (64 / 36 B), `PTQ1_0` (128 / 28 B) -
with exact `quant.rs` WGSL decode, raw slot layouts, auto/explicit resolution, four new shaders
with host `gate_up`/`down` and device-routed `gate_up_dev`/`down_dev` entries, and handcrafted
edge-block fixtures. No binding-6 tables are needed (ternary trits are computed arithmetically,
NVFP4 embeds the 16-entry E2M1 table and UE4M3 scale math), so the table buffer stays 8,480 u32
words / 33,920 B. Remaining unsupported types are now only the legacy repacked SIMD-layout
variants (`Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`, `IQ4_NL_4_4`, `IQ4_NL_4_8`, `IQ4_NL_8_8`) and
non-quant float/int types; mixed gate/up or per-layer mixed raw types still fall back/error.
All batch-3 evidence is synthetic; see "Batch-3 raw GGML expert types" below.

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
    budgets (< 1 slot) and oversized slots return clear errors. The cache budget is **pool-only**:
    every plan also records the persistent mapped upload ring sized independently as
    `upload_ring_slots = min(total_slots, 8)` slots and
    `upload_ring_bytes = upload_ring_slots * slot_bytes` (`reserved_bytes() = total_bytes +
    upload_ring_bytes`); `total_bytes` itself stays the pool-byte sum. These plan fields are the
    budgeted reserve; runtime `MoeCacheStats.upload_ring_slots/bytes` (filled by `GpuMoe::stats()`)
    report the actually allocated ring and are `0/0` when disabled or allocation failed.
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
    retained `Arc<GgufFile>` source mmap, `Mutex<MoeCacheState { experts, pack_scratch,
    upload_ring: Option<MoeUploadRing>, poisoned }>`, `first_layer`, `gpu_layers`, `wave_cap`,
    `param_stride`, `max_wave_params`. All cache-state locks go through `lock_moe_state`: a
    poisoned mutex is recovered only to record the permanent `poisoned` failure and unmap mapped
    ring slots (then callers fail-stop).
  - `moe_bgl`: binding 0 `act` (rw storage), 1 `route` (ro storage), 2 `params` (uniform, dynamic
    offset, 64 B view), 3 `pool` (ro storage, one shard), 4 `moe_act` (rw storage), 5 `moe_tmp` (rw
    storage), 6 `raw_tables` (ro storage, shared 8,480-word IQ2/IQ1/IQ3 lookup tables =
    33,920 B). Requires `max_storage_buffers_per_shader_stage >= 6`.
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

Per wave, `run_moe_ffn` acquires the cache state through `lock_moe_state` (a poisoned mutex is
recovered only to mark `poisoned` and unmap mapped ring slots), checks poison → `acquire_wave` →
stages misses → builds/writes the parameter arena → encodes per-group gate_up/down passes (+
combine on the last wave) → `queue.submit`. If the wave's misses fit in the mapped upload ring
(`misses.len() <= ring.slots()`), each miss is packed directly into a mapped ring slot
(`acquire` / `with_mapped_mut` / `finish`), the copies are encoded in a separate copy-only
command buffer and submitted **before** the compute encoder; `mark_submitted(ridx,
copy_submission)` tracks that copy submission, not the later compute submit (queue FIFO order
guarantees the copy executes before compute reads the slot). `upload_submits` counts these
copy-only submits, `wave_submits` counts compute submits, and `ffn_submits` is incremented once
per `run_moe_ffn` call after the wave loop if at least one wave submitted. Fallback waves (ring
disabled/missing or more misses than ring slots) pack into `pack_scratch` and call
`queue.write_buffer` per miss (counted in `upload_ring_fallbacks`). Queue ordering makes slot
reuse after eviction safe. Any error after `acquire_wave` is contained in a wave-result closure:
it poisons the cache (`poisoned: Some(msg)`), unmaps mapped ring slots and clears staged
bookkeeping; if the copy-only submission already happened, uploads stay counted and the tracked
copy remains in flight. A worker panic while holding the cache mutex poisons it; the next
`lock_moe_state` recovers the guard, sets `poisoned` to `"MoE expert cache state mutex poisoned
by worker panic"` and unmaps mapped ring slots. A poisoned cache is checked by
`GpuMoe::ensure_healthy()` **at entry to solo decode (`forward_moe_core`) and batch
prefill/verify (`moe_batch_layers`) as well as `run_moe_ffn`** (inner per-wave check remains a
second barrier), so subsequent calls fail cleanly (fail-stop) before encoding attention/router
kernels, writing state, or mutating KV. Devices with `min_uniform_buffer_offset_alignment >
4096` bytes are rejected up front by `GpuShared::new` (before any weight/pipeline allocation)
for **all** GPU runners, dense and paged included (`GpuMoe::new` repeats the check); this
matches the planner's 4096-byte uniform-arena bound.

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
| `Q2_K` | 256 | 84 | 2.625 | 16 scale/min bytes (4-bit each), 64 qs bytes (4x2-bit per byte), d/dmin f16 |
| `Q3_K` | 256 | 110 | 3.4375 | hm[32], qs[64], raw[12] (16 signed 6-bit scales via aux shuffle), d f16 (block bytes 2 mod 4) |
| `MXFP4` | 32 | 17 | 4.25 | E8M0 scale byte + 16 nibble bytes (`KVALUES_FP4`; 17 B block = 1 mod 4; 3-block row 51 B = 3 mod 4 padded to 52 B) |
| `IQ2_XXS` | 256 | 66 | 2.0625 | d f16 + 64 qs bytes; 256x8-byte grid table + 128-entry sign table (block bytes 2 mod 4) |
| `IQ2_XS` | 256 | 74 | 2.3125 | d f16 + 64 qs bytes + 8 scale bytes; 512x8-byte grid + sign table |
| `IQ2_S` | 256 | 82 | 2.5625 | d f16 + 64 qs (32 low index + 32 signs) + 8 qh + 8 scales; 1024x8-byte grid + sign table |
| `IQ4_XS` | 256 | 136 | 4.25 | d f16 + u16 scales_h + 4 scales_l bytes + 128 qs nibble bytes (`KVALUES_IQ4NL`) |
| `IQ1_S` | 256 | 50 | 1.5625 | d f16 + 32 qs + 16 qh bytes (u16 scales/deltas); 2048x8-byte signed grid table |
| `IQ1_M` | 256 | 56 | 1.75 | qs[32] + qh[16] + 4 scale u16 words (f16 d packed in high nibbles, 3-bit scales low 12); 2048x8-byte signed grid table |
| `Q4_1` | 32 | 20 | 5.0 | d f16 + m f16 + 16 nibble bytes, `q*d + m` |
| `Q5_1` | 32 | 24 | 6.0 | d f16 + m f16 + u32 qh + 16 nibble bytes, `(nib | hi<<4)*d + m` |
| `Q8_1` | 32 | 36 | 9.0 | d f16 + s f16 (unused) + 32 i8, `d*q` |
| `Q8_K` | 256 | 292 | 9.125 | d f32 + 256 i8 qs + 16 i16 bsums (unused for dequant), `d*q` (73 words exact) |
| `Q2_0` | 64 | 18 | 2.25 | d f16 + 16 qs bytes (4x2-bit per byte), `(q-1)*d` |
| `Q1_0` | 128 | 18 | 1.125 | d f16 + 16 sign-bit bytes, `bit ? +d : -d` |
| `IQ4_NL` | 32 | 18 | 4.5 | d f16 + 16 nibble bytes (`KVALUES_IQ4NL`), 18 B block = 2 mod 4 |
| `IQ3_XXS` | 256 | 98 | 3.0625 | d f16 + 64 grid-index bytes + 8 u32 scales_and_signs; 256x4-byte grid + sign table (block bytes 2 mod 4) |
| `IQ3_S` | 256 | 110 | 3.4375 | d f16 + qs[64] + qh[8] + signs[32] + 4 scale bytes; 512x4-byte grid table (block bytes 2 mod 4) |
| `TQ1_0` | 256 | 54 | 1.6875 | qs[48] + qh[4] + d f16, base-3 trit packing (`trit_value`/pow3; stages 32x5, 16x5, 4x4; block bytes 2 mod 4) |
| `TQ2_0` | 256 | 66 | 2.0625 | 2 chunks x 32 qs bytes x 4 2-bit planes, `(q-1)*d`, d f16 (block bytes 2 mod 4) |
| `NVFP4` | 64 | 36 | 4.5 | 4 UE4M3 scale bytes (x0.5; 0x00/0x7F -> 0) + 32 nibble bytes (`KVALUES_FP4`, 4 sub-blocks of 16: low then high nibbles) |
| `PTQ1_0` | 128 | 28 | 1.75 | qs[24] + qh[2] + d f16, base-3 trit packing (stage 16 on qs[0..16], stage 8 on qs[16..24], tail qh 2x4) |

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
  only), `slot_bytes`, `upload_ring_slots` and `upload_ring_bytes`. The two ring fields
  report the **actually allocated** runtime mapped ring from `GpuMoe::stats()`
  (`min(pool slots, 8)` slots and `slots * slot_bytes` when created; `Some(0)` when
  `LOKI_MOE_UPLOAD_RING` disabled it or ring allocation failed). The planned/budgeted ring
  reserve remains on `MoeCachePlan.upload_ring_slots/bytes` (`reserved_bytes()`) and the
  planner/breakdown/label fields. `/props` `moe_cache` exposes the stats automatically.

### Raw WGSL kernels (`shaders/moe_raw_<type>.wgsl`)

Twenty-eight shader modules (`moe_raw_{q4k,q5k,q6k,q8_0,q4_0,q5_0}.wgsl`, the low-bit
`moe_raw_{q2k,q3k,mxfp4,iq2_xxs,iq2_xs,iq2_s,iq4_xs,iq1_s,iq1_m}.wgsl`, the batch-2
`moe_raw_{q4_1,q5_1,q8_1,q8_k,q2_0,q1_0,iq4_nl,iq3_xxs,iq3_s}.wgsl`, and the batch-3
`moe_raw_{tq1_0,tq2_0,nvfp4,ptq1_0}.wgsl`) share the MoE bindings
(0 act, 1 route, 2 uniform params 64 B, 3 pool, 4 moe_act, 5 moe_tmp; IQ2/IQ1/IQ3 modules
additionally declare read-only storage binding 6 for the lookup-table buffer), workgroup size 256,
and the same
64-byte `MoeRawParams` uniform (`rows, cols, gate_off, up_off, pair_start, pair_len, token_ids_off,
in_off, out_off, row_words, _p0.._p5`; for `down`, `gate_off` carries the down word offset and
`row_words` the down row stride). Each module has four compute entry points: host-path `gate_up`
(two dots + SwiGLU into `moe_act`) and `down`, plus Phase 2B-2 `gate_up_dev`/`down_dev` with
64-byte `DevParams` at binding 2 for the single-submit device-routed fast path (binding 6 binds
the shared 8,480-word = 33,920 B raw IQ table: 32 sign words, IQ2_XXS 2x256, IQ2_XS 2x512,
IQ2_S 2x1024, IQ1_S 2x2048, IQ3_XXS 256 u32, IQ3_S 512 u32 words; the binding is present in
`moe.bgl` for all MoE pipelines and unused by non-IQ shaders). Phase 2B-1 maps each 256-thread
workgroup to **8 rows x 32 lanes**, each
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
- `Q2_K`: scale byte `sc` (low nibble scale, high nibble min), `dl = d*(sc&15)`,
  `ml = dmin*(sc>>4)`; output group `g = lane>>1`, half `n=g>>3`, `k=g&7`,
  `shift=(k>>1)*2`, 2-bit quants in `qs[16 + n*32 + (k&1)*16 + l]`; `dl*q - ml`.
- `Q3_K`: 12 raw scale bytes shuffled into four u32 aux words exactly like `quant.rs`
  (`((a0>>4)&0x0f0f0f0f)|(((tmp>>4)&0x03030303)<<4)` etc.), signed scale byte minus 32;
  `hm` bit `mask=1<<(g>>1)` selects `hb=0` when set else 4; `dl*(((q>>shift)&3)-hb)`.
- `MXFP4`: E8M0 byte `v` -> `bitcast<f32>(if v<2 {0x00200000<<v} else {(v-1)<<23})`;
  nibble low = value `j`, high = `j+16`, decoded via exact 16-entry `KVALUES_FP4`
  `{0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12}` multiplied by d.
- `IQ2_XXS`: `d f16`, per 32-value sub-block u32 `a0` (4 grid indices), u32 `a1` (4x7-bit sign
  indices + 4-bit scale), `db=d*(0.5+(a1>>28))*0.25`; grid byte (u64 table low/high u32 words)
  multiplied by sign `(signs & (1<<j)) != 0 ? -1 : 1`.
- `IQ2_XS`: same grid/sign decode with 16-bit words `w=u16_at(qs,(4*ib32+l)*2)`, `idx=w&511`,
  `signs=w>>9`, scale byte nibble selected by `l<2` (low) / `l>=2` (high).
- `IQ2_S`: `idx = qs[4*ib32+l] | ((qh[ib32]>>(2*l)&3)<<8)`, signs in `qs[32+4*ib32+l]`, scale
  byte at 74+`ib32` (low/high nibble by `l`), grid table 1024 entries.
- `IQ4_XS`: 6-bit `ls` from `scales_h` 2-bit field and `scales_l` nibble, `dl=d*(ls-32)`,
  `KVALUES_IQ4NL` exact table `[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]`.
- `IQ1_S`: u16 `qhw=u16_at(block,34+2*ib)` gives `dl=d*(2*((qhw>>12)&7)+1)`,
  `delta = ?0.125` (bit15), `idx = qs[4*ib+l] | (((qhw>>(3*l))&7)<<8)`; grid bytes are signed i8
  (`-1/0/1`), value `dl*(v+delta)`.
- `IQ1_M`: f16 scale packed across high nibbles of four u16 scale words (48..56), 3-bit scales in
  low 12 bits (`sh=6*(ib&1)`), `dl1/dl2` selected by `l<2`, qh bytes 32..48 high bits + delta
  bits (0x08/0x80) form index 0..2047 and signed grid value `dl*(v+delta)`.
- `Q4_1`: f16 d at 0 / m at 2, 16 nibble bytes at 4..20; low nibble = value `j`, high = `j+16`;
  `q*d + m`.
- `Q5_1`: f16 d/m, u32 `qh` at 4..8, 16 nibble bytes at 8..24; high bit from `qh` bit `j` / `j+16`;
  `(nib | hi<<4)*d + m`.
- `Q8_1`: f16 d at 0, f16 `s` at 2 (ignored), 32 i8 at 4..36; sign-extended `q*d`.
- `Q8_K`: f32 d at 0..4 (via `bitcast<f32>(u32_at)`), 256 i8 at 4..260, 16 i16 bsums at 260..292
  (unused); `d*q`. Block stride 292 B = 73 words (always word-aligned).
- `Q2_0`: f16 d at 0, 16 qs bytes at 2..18 (4 x 2-bit per byte, low bits first); each lane reads one
  u16 (8 codes) via the `sh == 0/8/16` fast-cased `u16_at` (only `sh == 24` crosses into the next word); `(q - 1)*d`.
- `Q1_0`: f16 d at 0, 16 sign bytes at 2..18 (bit `j%8` of byte `j/8`); each lane reads one sign
  byte and selects `+d`/`-d`.
- `IQ4_NL`: f16 d at 0, 16 nibble bytes at 2..18; low/high nibble selects the exact 16-entry
  `KVALUES_IQ4NL` inline table (`-127..113`), multiplied by d; 18 B blocks use byte/u32 helpers.
- `IQ3_XXS`: f16 d at 0; qs[0..64) grid index bytes at 2..66; qs[64..96) eight u32 aux words at
  66..98: `db = d*(0.5+(aux>>28))*0.5`, signs from table index `(aux>>(7*l))&127`, grid1/grid2 =
  `iq_tables[IQ3XXS_OFF + qs[8*ib32+2*l / +1]]`; bytes 0..3 / 4..7 sign-multiplied.
- `IQ3_S`: f16 d at 0; qs[64] at 2..66, qh[8] at 66..74, signs[32] at 74..106, scales[4] at
  106..110; `sc=(scales[g/2]>>4*(g%2))&15`, `db=d*(1+2*sc)`, 9-bit indices from qs + qh bits
  `2*l`/`2*l+1`, grid words at `iq_tables[IQ3S_OFF + idx]`, sign byte `signs[4*g+l]`, bytes 0..3 /
  4..7 sign-multiplied.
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
- **VRAM budget contract (cache-aware for MoE; `--moe-expert-cache-mib` is pool-only):**
  `--vram-budget-mib` (or default 12288 MiB) bounds dense/attention/router weights + aux + KV +
  scratch + **expert cache pool** + **mapped upload ring** + headroom for MoE plans, for both
  `--gpu-layers auto` and fixed layer counts. The upload ring (`R = min(pool slots, 8)` slots ×
  `slot_bytes`, additional to the pool budget) is budgeted inside the same total and reported by
  `GpuPlan.moe_upload_ring_slots/bytes`, `MoeAutoPlan.upload_ring_slots/bytes`, the breakdown
  `, moe upload ring R slots (X)` and startup labels as the **planned reserve**; runtime
  `MoeCacheStats.upload_ring_slots/bytes` report the **actually allocated** ring (`0` when
  disabled/failed) while the plan's reserve remains budgeted in `--vram-budget-mib`.
  - `--gpu-layers auto` uses `planner::plan_moe_gpu_layers`: with explicit `Some(m)` it reserves
    `reserve = m*MiB` for the expert pool (`pool_slots = min(floor(reserve/slot_bytes), keys(n))`,
    `ring_slots = min(pool_slots, 8)`, `ring_bytes = ring_slots*slot_bytes`) and picks the largest
    `n` with `dense_subtotal(n) + headroom(n) + reserve + ring_bytes <= budget` (reserve must
    hold one slot and fit the budget even at `n=0`, else error naming both flags); with `None` it
    uses `usable = floor(budget * 100 / (100 + 10))`, `remaining = usable - dense_subtotal(n)`,
    `B = floor(remaining / slot_bytes)`, pool slots
    `W = min(keys(n), B - 8)` when `B >= 16` else `min(keys(n), floor(B / 2))` (`W == 0`
    infeasible), `ring_slots = min(W, 8)`, and picks the largest `n` with
    `dense_subtotal(n) + headroom(n) + W*slot_bytes + ring_slots*slot_bytes <= budget`. If no
    `n >= 1` is feasible the plan is 0 layers: explicit `Device::Gpu` errors clearly and
    `Device::Auto` falls back to CPU (documented as no feasible GPU MoE plan; the planner
    evaluates every layer count, so a smaller feasible `n` would have been chosen).
    `GpuPlan.moe_cache_bytes` is the pool budget; `GpuPlan.total_bytes` includes dense +
    headroom + pool + ring, and the breakdown label shows `moe cache ...` and `moe upload ring
    ...`. For an infeasible next candidate `next_total_bytes` displays the minimum 1 pool + 1
    ring slot (`2 * slot_bytes`).
  - Fixed layer counts (`all`, `N`) validate with `plan_moe_cache_bytes`: explicit `Some(m)`
    requires `dense_subtotal(n) + headroom(n) + m*MiB + min(min(floor(m*MiB/slot_bytes), keys(n)),
    8)*slot_bytes <= budget` (error naming `--vram-budget-mib` and `--moe-expert-cache-mib`
    otherwise, including reserve > budget and budget 0) and returns `m*MiB` as the pool budget;
    `None` applies the same `usable`/`remaining`/`B -> W` rule and requires `W >= 1` (error
    reports that one pool slot + one ring slot = `2*slot_bytes` are needed), returning
    `W*slot_bytes` while the ring (`min(W,8)*slot_bytes`) is additionally reserved inside
    `remaining`; budget errors on fixed plans propagate rather than silently over-committing.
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
  `moe_expert_cache_mib` defaults to pool-only; ring slots/bytes are additional.
- Serve `ServerConfig.moe_expert_cache_mib` / `moe_expert_format` and `/props`: when the engine runs
  GPU MoE, `/props` adds `"moe_cache": { "slots", "shards", "keys", "resident", "hits", "misses",
  "evictions", "uploads", "uploaded_bytes", "waves", "upload_ring_slots", "upload_ring_bytes",
  optionally "poisoned", "storage", "expert_format", "gate_type", "down_type", "slot_bytes" }`;
  omitted for dense and CPU engines. Legacy JSON without the optional fields deserializes with
  `None`.
- Backend labels append `, moe expert cache <N> slots / <S> shards (<K> KiB), moe upload ring <R>
  slots (<Q> KiB)`; raw-storage labels prepend `, moe experts raw <gate>/<down> (<slot_bytes>
  B/slot)`.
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

- Raw GGML expert storage covers 28 types: `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0`, low-bit
  `Q2_K`, `Q3_K`, `MXFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ4_XS`, `IQ1_S`, `IQ1_M`, batch-2
  `Q4_1`, `Q5_1`, `Q8_1`, `Q8_K`, `Q2_0`, `Q1_0`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, and batch-3
  `TQ1_0`, `TQ2_0`, `NVFP4`, `PTQ1_0` (gate/up same type, down any supported raw type, uniform
  across all layers). Remaining GGML types are the legacy repacked SIMD-layout variants
  (`Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`, `IQ4_NL_4_4`, `IQ4_NL_4_8`, `IQ4_NL_8_8`) and non-quant
  float/int types; mixed gate/up or per-layer raw types fall back to packed storage in `auto` and
  error in explicit `raw`.
- Raw kernels remain correctness-first per-element f32 dequant+dot scalar math, now grouped as
  8 rows x 32 lanes x 8 values/workgroup with one shared-head barrier chain and tile-vector helper
  reads; they are not block-dot SIMD/DP4A-style WGSL. No real-model benchmark has been run (none
  on disk). Dense attention/router/head tensors still use packed `--gpu-weights`.
- Host-orchestrated routing: every MoE layer does a GPU→host readback sync for its router logits
  (and the host schedules/dispatches experts). This applies to partial caches; the Phase 2B-2
  device-routed resident fast path applies only when the complete layer-aligned key space is resident.
- No multi-slot MD/coordinator batching for MoE (`try_enable_md` disabled) — slots serialize
  through the shared queue/cache mutex and use the legacy per-slot KV buffers. No speculative
  drafting path change beyond using existing verify rows.
- No expert prefetch/prediction, LFU/pinning policy, or disk expert tier (`--moe-expert-dir` / MMAP
  offload); raw experts are copied from the GGUF mmap into GPU pool slots on cache misses only.
  Phase 2B-1's mapped upload ring (`min(pool slots, 8)` slots, budgeted separately from the
  pool-only expert-cache reserve) removes the second host copy for misses when the wave fits in
  the ring; ring copies are submitted in a dedicated copy-only submission before compute and
  slots track the copy `SubmissionIndex`. Waves with more misses than ring slots and
  ring-disabled/unavailable contexts use the `pack_scratch` + `queue.write_buffer` fallback
  (counted in `upload_ring_fallbacks`). The Phase 2B-2 device-routed resident fast path is separate
  (complete layer-aligned cache only; see the Phase 2B-2 section).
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
   upload-ring plan fields/reserved_bytes (pool + `min(pool slots, 8)` ring bytes) and Stats
   serde including `upload_ring_slots/bytes`,
   full-slot word-for-word `pack_expert` parity for F32/Q8_0/Q4_K sources × F32/F16/Q8_0 formats
   (Q8_0→F32 included) over two experts and all gate/up/down rows, pack error cases, `MoeCacheStats`
   serde `poisoned` presence/omission and new optional storage fields (`storage`, `expert_format`,
   `gate_type`, `down_type`, `slot_bytes`) including legacy JSON defaults; raw slot layout/row
   padding/sizes for all 28 raw types incl. low-bit, batch-2 and batch-3 (see Low-bit, Batch-2 and Batch-3 sections;
   incl. non-4B-aligned rows and 1/2/3-block 18 B padded rows), raw width/zero-expert errors,
   `resolve_expert_storage` auto/raw/explicit packed resolution + gate/up mismatch, unsupported
   down type, width misalignment fallback/errors, per-layer mixed raw types Auto->packed / explicit
   Raw clear error, up-only K-quant `TinyMoeSpec::raw_moe` dimensions (`Q8_0` gate + `Q4_K` up +
   `Q8_0` down builds at K-aligned dims and reports the gate/up mismatch), raw slot stats;
   `RawQuantType::ALL` metadata consistency; raw `copy_expert_raw`
   exact row bytes + zeroed padding for all 28 types and mixed pairs at multi-block (e=512/ffe=768,
   Q6_K 3 blocks 630B->158 words, Q8_K 292 B blocks, IQ3_XXS 294 B -> 74 words, IQ3_S 330 B -> 83
   words) and padded 32-block (e=96, IQ4_NL 54 B -> 14 words) dims, contiguous fast path,
   out-of-range/wrong-size/packed-layout errors, malformed-metadata (wrong dims/type/byte_len/
   short slice/row width not block-aligned) -> clear `EngineError::Inference`; raw
   `plan_expert_cache_storage` smaller slots vs f16.
3. `planner::tests`: MoE layer weight set (attention + router), MoE scratch/planner selection,
   cache-aware Auto boundary tests (`plan_moe_from_components` n feasible / n+1 infeasible, key
   space cap, explicit reserve boundaries/errors including pool-only reserve + ring bytes budget
   and minimum 1 pool + 1 ring next-total display), `plan_moe_cache_bytes` explicit
   override/zero/too-small/over-budget/budget-0/auto-remaining/no-room errors (ring included),
   pure `default_moe_pool_slots` B=0/1/2/15/16 + key cap, and `plan_fixed_moe_cache_bytes` /
   `plan_moe_cache_bytes_with_format` exact `dense+headroom+reserve+ring` vs `-1` and B=15/16
   fixed-plan boundary tests, scratch lower-bound tests
   covering `VERIFY_MAX` staging + batch logits, `4*n_embd` decode regions and the MoE params arena
   upper bound for alignments 64..4096 including >256, and `n_expert_used == 0` clamping top-k to 1
   (matching runtime `MoeRunnerState::new` scratch); raw format-aware Auto/explicit planner tests
   (`plan_moe_gpu_layers_with_format`/`plan_moe_cache_bytes_with_format` use raw 128000 B slots
   vs packed f16 393216 B at e=ffe=256, keyspace/cache math, breakdown `moe experts raw Q4_K/Q6_K`,
   F32-source fallback, explicit-Raw error, and a 0-GPU-layer Auto plan that carries no raw
   `moe_storage`, no raw breakdown text and no moe cache claim).
4. `gpu_moe`/`gpu` CPU tests: uniform-limit wave-cap formula, RAII override-guard reset on drop and
   panic unwinding, the `min_uniform_buffer_offset_alignment > 4096` shared bound helper, 64-byte
   `MoeRawParams` size/offset layout, `moe_upload` pure ring depth/env parsing, pure
   `validate_ring_args` (slots=0, zero/non-multiple-of-4/oversized slot) and `is_ring_stall`
   threshold boundaries (49,999/50,000/50,001 ns), and `moe_perf` counters/serde/profile-env
   including `upload_submits`, `upload_ring_inflight_reuses` and `upload_ring_stall_ns`.
5. CLI flag parse/overflow tests (`--moe-expert-cache-mib`, `--moe-expert-format` values/aliases/
   invalid); serve `/props` `moe_cache`/`moe_perf` presence/absence, storage-field and
   `upload_ring_slots/bytes`/`upload_submits`/inflight/stall-nanosecond-field tests, including a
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
- **Phase 2A raw experts (28 raw types incl. low-bit + batch-2 + batch-3, see Low-bit, Batch-2 and
  Batch-3 sections):** for the six original raw types (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q5_0), the nine
  low-bit types, the nine batch-2 types, the four batch-3 types (TQ1_0, TQ2_0, NVFP4, PTQ1_0),
  mixed pairs (e.g. Q4_K/Q6_K, Q4_1/Q5_1, Q8_K/IQ4_NL, Q2_0/Q1_0, IQ3_XXS/IQ3_S, TQ1_0/PTQ1_0,
  NVFP4/TQ2_0, PTQ1_0/NVFP4), and odd-block Q2_0/Q1_0/TQ1_0/TQ2_0/NVFP4/PTQ1_0 padded-row fixtures,
  using multi-block K
  rows (e=512, ffe=768: gate/up 2 blocks, down 3 blocks; Q6_K rows 420B/630B) and padded
  32-block rows (e=ffe=96: Q8_0/Q4_0/Q5_0 rows 102/54/66B padded to words; batch-2 32-block
  types also at e=ffe=96): raw slot layout/stats (`storage=raw`, gate/down types,
  slot_bytes), bit-exact solo cache invariance full vs 1-slot/top-k, CPU-reference prefill/decode
  parity with tightened bounds (prefill <=1e-2, decode <=1.5e-2), greedy floor >=5/6 and near-tie
  rule (mismatch allowed only when both CPU and GPU top-2 margins <= min(5e-3, 2*measured diff));
  raw chunked batch prefill (40 tokens) + `verify_tokens` rows 1..=8 full vs 1-slot bit-exact for
  f16 and int8 KV, plus CPU parity on batch verify rows (4 rows: prefill <=1e-2, rows <=1.5e-2)
  and mixed 40-token chunked CPU batch prefill (measured 0.01193, bound 2e-2); raw forced
  `wave_cap=2` and forced 2-slot shards (`[2,2,1]` for 5 slots, exact shard buffer sizes) bit-exact
  for all 52 raw cases; raw mixed hybrid GPU suffix parity/greedy vs all-GPU raw (measured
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
- **Phase 2B-1 GPU tests:** perf counters/forward profiling (profile off -> host ns zero; on ->
  populated), upload-ring lifecycle (Mapped/Idle/InFlight wrap reuse/stall accounting, abort/unmap,
  copy contents, invalid constructors), tiny 2-slot cache multi-miss wrap parity vs disabled ring,
  mixed ring/fallback waves in one forward (4-slot cache + forced 2-slot ring, bit-exact,
  `ring_misses + fallbacks == misses`), error paths (after-acquire, mid-wave staging failure after
  a finalized slot, post-copy-submit/pre-compute: poison or accounting, clean mapped/in-flight
  ring; post-copy-submit errors assert `in_flight_count() == uploads` and mapped_count 0),
  error in a second wave after an earlier wave submitted compute (asserts `wave_submits == 1`,
  `ffn_submits == 1`, `upload_submits == 2`, uploads == 2 and both copies tracked in flight),
  panic poison/mutex recovery (after acquire and while a ring slot is mapped, both unmap slots and
  fail closed), concurrent runners sharing a cache/ring bit-exact vs serial, packed
  ring-vs-fallback parity, and the disabled-ring override path bit-exact vs ring (atomic test
  override; the `LOKI_MOE_UPLOAD_RING` env string parser is pure-tested and tests never mutate
  process env). Stats assert actual allocated ring depth/bytes (`0` when disabled, forced 2 vs
  planned 4 in the mixed test); `upload_submits`/ring counter fields are asserted, and
  `ffn_submits` is asserted `< wave_submits` on multi-wave layers.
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
| Q4_K + Q4_K | K-block e512/ffe768 | 663552 | 2359296 | 3.56x smaller | 0.005900 | 0.009693 | 6/6 |
| Q5_K + Q5_K | K-block e512/ffe768 | 811008 | 2359296 | 2.91x smaller | 0.006169 | 0.010135 | 6/6 |
| Q6_K + Q6_K | K-block e512/ffe768 | 968704 | 2359296 | 2.44x smaller | 0.006620 | 0.009367 | 6/6 |
| Q4_K + Q6_K (mixed) | K-block e512/ffe768 | 765952 | 2359296 | 3.08x smaller | 0.005767 | 0.009806 | 6/6 |
| Q8_0 + Q8_0 | 32-block e96/ffe96 | 29952 | 55296 | 1.85x smaller | 0.001511 | 0.002125 | 6/6 |
| Q4_0 + Q4_0 | 32-block e96/ffe96 | 16128 | 55296 | 3.43x smaller | 0.001458 | 0.002216 | 6/6 |
| Q5_0 + Q5_0 | 32-block e96/ffe96 | 19584 | 55296 | 2.82x smaller | 0.001343 | 0.001938 | 6/6 |

All solo parity draws use prefill <=1e-2 and decode <=1.5e-2 (~1.5x the largest measured
original K-block values and ~6.6-7.7x the 32-block values; low-bit fixtures are conditioned for
wider headroom, see Low-bit section). Argmax/greedy mismatches are accepted only when both the
CPU and GPU top-2 logit margins are <= min(5e-3, 2 * measured max diff); the greedy floor is >=5/6
per fixture. All 52 current fixtures measured 6/6 greedy matches. (At the earlier e=256/e=64
dims Q8_0 had one 5/6 near-tie at CPU margin 0.000391 and max diff 0.001027, which the rule
covers.) Additional raw measurements: Q6_K negative-scale multi-block (all sub-block scale bytes
patched to negative i8 values >=128) prefill diff 0.002788 / decode max 0.004466; handcrafted
edge-block fixtures independent of the in-repo encoder (zero-d every 4th block, negative Q6_K
scales, high qh bits, extreme i8/nibble values, reduced extreme scales; block phases seeded per
layer/expert/tensor; low-bit, batch-2 and batch-3 edge patterns detailed below) measured across all 52
fixtures prefill 0.000881-0.003664 and decode max 0.000849-0.006555 (batch-3 values in its section) (Q4_K 0.000881/0.001206, Q5_K
0.001513/0.003077, Q6_K 0.001999/0.005159, mixed Q4_K/Q6_K 0.002991/0.004284, Q8_0
0.001480/0.002610, Q4_0 0.001053/0.001372, Q5_0 0.001039/0.001458; low-bit, batch-2 and batch-3
values in their sections); bounds 8e-3 prefill / 1.5e-2 decode, argmax matches 7/7 on all 52 fixtures
(floor >=6/7, same near-tie rule), cache invariance bit-exact; raw mixed hybrid suffix prefill
0.005275, greedy decode max 0.013807, 6/6; raw batch verify-row CPU parity prefill <=1e-2/rows
<=1.5e-2 and mixed chunked 40-token CPU batch prefill (bound 2e-2; parity table above is the exact
fresh run). Raw cache invariance (bit-exact) passed across all 28 raw types and mixed pairs for
full vs 1-slot/top-k solo caches, chunked batch prefill, verify rows 1..=8, forced wave cap 2,
forced multi-shard `[2,2,1]` pools, mixed hybrid suffix, int8 KV, multi-slot interleaved decode,
and raw snapshot restore.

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
are claimed. The tree has 126 new MoE tests relative to the pre-MoE master (54 Phase 1 tests
already in `40ccd0c` + 23 from the Phase 2A/polish branch + 18 from Phase 2B-1 + 18 from Phase
2B-2 [2 `moe_cache` layer-aligned plan/dedicated-slot tests, 1 config `MoeFastPath` serde/parse
test, 13 `gpu_moe::tests_fast` tests (12 RTX GPU: route kernel vs host semantics, route
boundaries/max-geometry/stress, solo fast vs legacy + counters, all 58 storage cases x f16/int8
KV with exact prefill/decode/verify counters, multi-block raw mixed, chunked prefill + verify
rows, hybrid suffix + concurrent two-slot runners, fast-vs-fast bit-exact across shard layouts,
poison fail-stop, partial-cache stays legacy, ready gate/transition/rewind, full-GPU
forward_from_hidden + poison, low-bit + batch-2 + batch-3 hybrid/snapshot/poison; plus 1 CPU
`moe_fast_dims_ok` predicate test), 1 engine fast Auto/Off/default-planner integration test
[extended with Auto prompt-cache/snapshot/speculative], 1 CLI `--moe-fast-path` test] + 1 low-bit
hybrid GPU test + 6 low-bit review CPU-only tests + 2 batch-2 handcrafted CPU-only tests + 3
batch-3 CPU-only tests + 1 batch-3 follow-up full-scale solo GPU test), and the low-bit, batch-2
and batch-3 work also extends raw layout/copy/solo/parity/handcrafted/batch/verify/multiwave
tests to 28 raw types / 52 RAW_CASES and adds CPU-only exhaustive `RawQuantType::ALL`/name/GGML
mapping, IQ table layout/WGSL-constant (now including IQ3), handcrafted `quant.rs` dequant
finiteness/edge checks (low-bit + batch-2 + batch-3 exact edge-value blocks) and IQ fixture
scale-nibble coverage; see Phase 2B-2 below and the Low-bit, Batch-2 and Batch-3 sections.
The merged `b8ab804` CPU MoE optimizations add 12 runnable CPU MoE tests (+1
ignored manual bench-fixture writer) plus master's AVX-512/native-I/O/paged-KV/background-autosave
tests. Workspace at that phase 2A/2B-2 merge: **565 unit/integration tests pass + 2 `loki-io`
doctests = 567 passing test cases, 2 ignored helpers** (engine 336 passed of 337, CLI 13, GGUF 75
passed + 1 ignored microbenchmark, tokenizer 7, registry 4, serve 56, loki-io 74); all pass with
`cargo test --workspace` and with `LOKI_GPU_ADAPTER=__no_such_adapter__` (zero skips on the RTX
4080; under no adapter 82 skip lines were emitted at that point, 83 after batch-3's follow-up GPU
test, 91 after Phase 2C-1's 8 new GPU tests; current merged totals after Phase 2C-1 + batch-3 +
follow-ups: 585 + 2 = 587, engine 356 passed + 1 ignored; GPU-gated MoE tests at that point: 45
`gpu_moe`/audit + 6 engine integration = 51, including all 9 upload-ring and 13 fast-path GPU tests,
plus Phase 2C-1's 7 `tests_pinned` + 1 engine test).
Dense/paged regression checks on the merged release binary: Qwen2.5-0.5B GPU f16 32-token raw
output byte-identical to the master baseline (` Paris. It is the largest city in Europe and the
second largest in the world. It is also the capital of the department of Paris. It is located
in`), paged smoke output identical to dense, dense 64-token GPU bench ctx 512 (5 runs) baseline
median 235.93 tok/s vs merged 240.85 tok/s (both runs include a cold first-run outlier; warm runs
overlap, within noise). Phase 2B-1 and the batch-2 update re-verified the same dense/paged quick
checks (see below).

## Phase 2B-1 - Instrumentation, synthetic bench, fast raw kernels, upload ring

Status: implemented; Phase 2B-2 (device-side routing + fully-resident fast path) is implemented
(see the Phase 2B-2 section below). All numbers in this section are **synthetic** (`tiny`/`mid` fixtures
below); no real MoE checkpoint has been benchmarked.

### Perf counters and profiling (`crates/loki-engine/src/moe_perf.rs`)

`MoePerfStats` (`Debug + Clone + Default + PartialEq + Eq + Serialize + Deserialize`, serde default
for forward compatibility) is stored lock-free in `MoePerfAccum` on `GpuMoe` and exposed by
`GpuShared::moe_perf_stats()`, `Engine::moe_perf_stats()` and (for GPU MoE engines only)
`/props.moe_perf`:

- Event counts (always on, relaxed atomics): `router_syncs` (one per MoE layer router readback),
  `ffn_submits` (once per `run_moe_ffn` call that submitted at least one compute wave;
  counted after the wave loop, including the error path when earlier waves had already
  submitted), `wave_submits` (compute command-buffer submissions; each submitted compute wave,
  not a failing wave before its compute submit), `upload_submits` (separate copy-only queue
  submissions for ring-staged uploads; counted once the copy submission commits even if that
  wave later fails before compute), `upload_ring_misses` (misses staged through the mapped ring),
  `upload_ring_fallbacks` (misses using `pack_scratch` + `queue.write_buffer`),
  `upload_ring_inflight_reuses` (every ring acquisition that reused an InFlight slot, regardless
  of whether its copy had already completed), `upload_ring_stalls` (those acquisitions whose
  timed `Maintain::wait_for(copy_submission)` blocked for at least the 50 µs threshold), the
  fast-path counters `fast_layers`/`fast_calls`/`fast_submits` (0 on pure host-routed calls; mixed
  partial calls count the pinned prefix in `fast_*` and the legacy suffix in
  `router_syncs`/`ffn_submits`/`wave_submits`), and the Phase 2C-1 eager-preload fields
  `preload_ns` (host wall nanoseconds for the one-time preload at context creation),
  `preload_slots` (`P*E` slots) and `preload_bytes` (`P*E*slot_bytes`), all always collected
  (serde-defaulted to 0 for legacy JSON). A queue already empty at a reuse skips the wait (0 ns),
  so a short/no wait is never reported as a stall; `upload_ring_stalls <= upload_ring_inflight_reuses`.
- Host stage nanoseconds, populated **only** when `LOKI_MOE_PROFILE` is set at process start
  (non-empty and not `0`/`false`/`off`; read once via `OnceLock`; unit tests use a cfg(test)-only
  override):
  `host_router_sync_ns` (map/poll/readback wait), `host_plan_ns` (`plan_layer_routes`),
  `host_pack_copy_ns` (pack/copy into scratch or mapped ring, including ring remap waits),
  `host_upload_submit_ns` (ring copy encoding + copy-only submit, or fallback `write_buffer`
  calls), and `host_ffn_encode_submit_ns` (params arena build/write, compute pass encoding and
  compute wave submit). Without `LOKI_MOE_PROFILE` these fields stay 0 and only counts/scalar
  work are recorded. `upload_ring_stall_ns` always accumulates actual `wait_for` nanoseconds
  (even sub-threshold waits) independently of profiling.
- `router_syncs`, `ffn_submits`, `wave_submits`, `upload_submits`, upload-ring
  misses/fallbacks/stalls/inflight-reuses/stall-nanoseconds, `host_router_sync_ns`,
  `host_plan_ns`, `host_pack_copy_ns`, `host_upload_submit_ns` and
  `host_ffn_encode_submit_ns` are instrumented in `forward_moe_core` / `moe_batch_layers` /
  `run_moe_ffn` / `MoeUploadRing`. Host timers are CPU-side measurements; because FFN waves are
  submitted asynchronously and the next layer's router readback blocks, GPU FFN compute latency is
  largely reflected inside `host_router_sync_ns` (and `host_ffn_encode_submit_ns` covers
  params/encoding/submission only; ring copy encoding+submit is in `host_upload_submit_ns`).
  `/props` omits `moe_perf` for dense/CPU engines and emits it next to `moe_cache` for GPU MoE;
  serve tests assert presence/absence, zeroed-at-load fields, and the new upload-ring/perf keys.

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
N[,N]`, `--format raw|f16`, `--cache-frac PCT[,PCT]` (percent of key space mapped to an integer
MiB **pool** cache budget; `cache_mib`/`pool_cache_mib` is pool-only and the runtime upload ring
is reported separately with `upload_ring_slots`/`upload_ring_bytes` from the engine's cache stats
— actual allocated depth/bytes, e.g. `0` when `LOKI_MOE_UPLOAD_RING=0` disables the ring, while the
planner still budgets the planned reserve — plus `effective_pool_slots`, `requested_pool_slots` and
`total_cache_mib = pool + allocated ring`), `--runs N`, `--prompt-len N`,
`--decode-tokens N`, `--context N`, `--fixture-dir DIR` (default `%TEMP%\loki-moe-bench`),
`--json`, and `--fast-path auto|off` (accepted; 2B-1 always runs the legacy host-routed path).
Fixture cache filenames include a schema version and a fingerprint of all geometry/quant/dense/
head/seed fields (`synth-moe-v2-...-<fnv64>.gguf`), so a stale cached fixture cannot be reused
for a changed spec; generating the `large` preset prints an explicit ~1 GiB RAM/disk warning.
Fixtures are reused from the cache directory; generation prints a `[synthetic]` line to stderr.
Each config runs one warmup request before measured runs. `--json` emits synthetic-labeled config
metadata, per-run cache/perf deltas (including `upload_submits`,
`upload_ring_inflight_reuses`, `upload_ring_stall_ns`, `e2e_tok_per_s`), and summary medians
including host-stage ms. Multi-slot metrics are split: `decode_tok_per_s`/`decode_ms_per_tok` use
`completion / sum(per-slot decode_ms)` (pure decode, excluding prefill), while
`e2e_tok_per_s = completion / wall_ms` includes prompt/scheduling; top-level `prompt_tokens` /
`decode_tokens` are totals across slots with `prompt_tokens_per_slot`/`decode_tokens_per_slot`
alongside. Example:

```text
LOKI_MOE_PROFILE=1 cargo run --release -p loki-engine --features fixtures --example moe_cache_bench -- \
  --preset mid --mode decode --format raw --cache-frac 100,50,25 --runs 5 --prompt-len 16 --decode-tokens 16 --json
```

### Raw WGSL kernel rewrite

The six original `moe_raw_*.wgsl` shaders (now twenty-eight with the low-bit, batch-2 and batch-3 types; entry names
`gate_up`/`down`, `MoeRawParams` unchanged at 64 B) were rewritten from
one-row-per-workgroup/256-thread tree reduction to **8 rows x 32 lanes x
8 consecutive values per lane per 256-value chunk** (see the raw-kernel section above for the
mapping and per-type header/helper details). One barrier after the per-lane sums is followed by 5
barrier-separated lane-tree steps reducing all 8 rows in parallel; every thread reaches every
barrier and invalid rows/pairs/tail lanes are load/store-guarded. Raw dispatch now uses
`row_grid(rows.div_ceil(8))` (`ffe` for gate_up, `e` for down) with `z = pair_len`; packed kernels
and dispatch are untouched. Summation order changed (chunk -> k -> lane-tree), so CPU<->GPU parity
was re-measured while cache invariance stays bit-exact across slot/shard/wave/pair layouts.

Fresh RTX 4080 parity after the rewrite (same fixtures/bounds as the Phase 2A table above;
measured max diffs on the final fixture set): K-block solo prefill 0.005767-0.006620 / decode max
0.009367-0.010135; 32-block solo prefill 0.001343-0.001511 / decode max 0.001938-0.002215; all
fixtures greedy 6/6; low-bit types are covered in the Low-bit section below. Q6_K negative-scale
multi-block prefill 0.002788 / decode 0.004466; handcrafted edge-block prefill
0.000882-0.002981 / decode max 0.001205-0.006555 (bounds 8e-3/1.5e-2, argmax 7/7, floor >=6/7);
mixed Q4_K/Q6_K hybrid suffix prefill 0.005275 / greedy decode max 0.013807, greedy 6/6 (bounds
1e-2/2e-2). Batch/verify (f16+int8 KV), chunked mixed batch prefill (bound 2e-2), forced
multi-wave/multi-shard, Q6_K negative scales, handcrafted edge blocks, hybrid snapshot,
multi-slot interleaved decode, and poison/copy-failure tests all pass unchanged; no calibrated
bound needed loosening. Raw kernel compute improvements are visible mainly when FFN
work is a larger share (mid prefill below); fully resident decode is dominated by router readback
sync and dense attention.

### Mapped upload ring (`crates/loki-engine/src/moe_upload.rs`)

`MoeUploadRing` owns `plan.upload_ring_slots = min(pool slots, 8)` persistent buffers
(`MAP_WRITE | COPY_SRC`, created mapped) of one expert slot each, with states `Mapped -> Idle ->
InFlight(SubmissionIndex)`. Ring depth is budgeted separately from the pool (see the VRAM budget
contract above); invalid arguments (`slots == 0`, non-positive/non-4-byte-multiple slot size, or
slot larger than `max_buffer_size`) are rejected by pure `validate_ring_args`, and
`GpuMoe::new` leaves the ring `None` (fallback path) if creation fails. `GpuMoe::stats()` reports
the actually allocated ring depth/bytes from the live `MoeUploadRing` (`0` when `None`), while
`MoeCachePlan`/planner fields keep the budgeted reserve. Context creation disables the ring via
`moe_upload::upload_ring_disabled()`: production reads `LOKI_MOE_UPLOAD_RING` through the pure
`upload_ring_env_value` parser; tests use the process-wide atomic `TEST_UPLOAD_RING_DISABLED`
override (`TestUploadRingDisabled`) and never mutate the process env. The 50 µs stall predicate is
`is_ring_stall(ns)` and is unit-tested at 49,999 / 50,000 / 50,001 ns (plus GPU small-cache runs
observing real waits).

In `run_moe_ffn`, a wave whose misses fit in the ring (`misses.len() <= ring.slots()`) is
staged as:

1. For each miss, acquire the next ring slot (initial-mapped or remapped; if `InFlight(copy_sub)`,
   increment `upload_ring_inflight_reuses`, skip waiting when `device.poll(Poll).is_queue_empty()`,
   otherwise time `device.poll(Maintain::wait_for(copy_sub))` into `upload_ring_stall_ns` and
   increment `upload_ring_stalls` only if that wait was >= 50 µs), pack/copy the expert directly
   into the mapped slice (`pack_expert`/`copy_expert_raw` validation and poison behavior
   unchanged; the test-only copy-failure hook fires on raw misses after cache acquire before ring
   acquire), and unmap (`finish`).
2. Encode `copy_buffer_to_buffer(ring[slot] -> shard, local*slot_bytes, slot_bytes)` for all
   staged slots in a dedicated copy-only command encoder and submit it **before** the wave's
   compute encoder; this increments `upload_submits` and records `host_upload_submit_ns`. Then
   `mark_submitted(slot, copy_submission)` on each staged slot so later reuse waits only for the
   copy submission, not the compute submission; `note_upload(slot_bytes)` per miss and
   `upload_ring_misses` are recorded once that copy submission is committed.
3. Build/write the params arena, encode gate_up/down (+ combine on the last wave) and submit the
   compute encoder (`wave_submits`); queue FIFO order guarantees the copy executes before compute
   reads the slot. `ffn_submits` increments once per `run_moe_ffn` call after the wave loop.

Any error after `acquire_wave` (pack/copy failure, pre-compute error, or a worker panic) poisons
the cache fail-stop, clears staged bookkeeping and unmaps mapped ring slots; mid-wave staging
failures leave zero uploads/ring submissions and no mapped/in-flight slots. A post-copy-submit
error keeps the committed uploads counted and the tracked copy `InFlight`, while the poisoned
cache rejects further work. Mutex-poison recovery (`lock_moe_state`) marks the cache poisoned and
unmaps mapped ring slots (`abort_all_mapped`) before failing closed. Fallback to `pack_scratch` +
`queue.write_buffer` (`upload_ring_fallbacks` per miss) happens when
`LOKI_MOE_UPLOAD_RING=0/false/off`, ring creation fails (invalid/oversized slot), or a wave has
more misses than ring slots (e.g. 16-expert prefill waves with ring depth 8). Invariants verified
on success: `uploads == misses`, `uploaded_bytes == misses * slot_bytes`,
`upload_ring_misses + upload_ring_fallbacks == misses` (pure ring/fallback runs each one equals
misses), and ring vs fallback logits are bit-exact.

GPU ring tests: `moe_upload_ring_lifecycle_wrap_abort_and_copy` (initial-map/Idle/InFlight
transitions, wrap reuse/stall accounting, abort/unmap recovery, copy contents, invalid
constructor arguments), `moe_raw_upload_ring_multimiss_wrap_and_fallback_parity` (tiny 2-slot
cache forcing multi-miss waves and ring wraps, bit-exact vs disabled ring),
`moe_raw_upload_ring_mixed_ring_and_fallback_waves` (4-slot cache + forced 2-slot ring: prefill
multi-miss waves fall back while single-token decode waves use the ring; bit-exact and
`ring_misses + fallbacks == misses`), `moe_gpu_upload_ring_error_paths_poison_cleanly`
(after-acquire, mid-wave second-miss staging failure with the first slot already finalized, and
post-copy-submit/pre-compute failure: poison, ring clean, upload/ring accounting),
`moe_gpu_ring_panic_poisons_cache_and_unmaps_slots` (mutex poison after acquire and while a ring
slot is mapped in copy), `moe_gpu_upload_ring_concurrent_runners_match_serial` (two threads
sharing a 4-slot cache/ring bit-exact vs serial), `moe_gpu_packed_upload_ring_vs_fallback_parity`,
`moe_gpu_upload_ring_disabled_override_end_to_end` (atomic test override of the
`LOKI_MOE_UPLOAD_RING=0` disable path, stats report 0 allocated ring slots/bytes, bit-exact vs
ring), and `moe_gpu_profile_env_off_zero_on_nonzero` (profile forced off -> host ns zero; on ->
populated in a real forward). The error-path test also asserts post-copy in-flight count and
error-after-earlier-wave `ffn_submits`; mixed-ring stats assert actual 2 slots vs planned 4.

### Synthetic measurements (RTX 4080 Vulkan)

Benchmark stages: **S0** = historical saved binary with the old raw kernels + fallback,
**S1** = historical saved binary with the rewritten raw kernels + fallback, and **S2'** = the
current audit-fixed binary with rewritten raw kernels + mapped ring (default). The pre-audit S2
binary (ring copy encoded inside the compute submission and tracked by the compute
`SubmissionIndex`) is superseded by S2' (copy-only ring submission tracked by the copy
`SubmissionIndex`, corrected stall accounting, updated bench metrics); fresh S2'-fallback runs
(`LOKI_MOE_UPLOAD_RING=0` on the same binary) isolate the ring effect. `LOKI_MOE_PROFILE=1` on
all runs; fixture `seed` and prompt bytes deterministic; one warmup request per config; medians
over `--runs` measured runs; fixtures are the v2 fingerprinted files. Decode rows use
`--prompt-len 16 --decode-tokens 32` (runs=9 tiny, 5 mid) for fully resident and
`--decode-tokens 16` (runs=9 tiny, 5 mid) for partial cache; f16 rows use `--format f16`.

Fully resident decode (raw and f16; S0/S1 historical saved binaries, S2' fresh run; the f16
path/code is unchanged across S0/S1/S2', so its spread shows the synthetic run-to-run noise
floor):

| Fixture | Format | S0 ms/tok | S1 ms/tok | S2' ms/tok | S2' tok/s |
|---|---|---:|---:|---:|---:|
| tiny | raw | 0.8316 | 0.8678 | 0.8551 | 1169.5 |
| tiny | f16 | 0.8109 | 0.8479 | 0.8028 | 1245.6 |
| mid | raw | 2.1761 | 2.0952 | 2.0247 | 493.9 |
| mid | f16 | 2.1074 | 2.0915 | 2.0705 | 483.0 |

Prefill, 64-token prompt, raw, 100% cache (`--mode prefill --prompt-len 64 --decode-tokens 1`;
runs=9 tiny, 5 mid):

| Fixture | S0 prompt ms (tok/s) | S1 prompt ms (tok/s) | S2' prompt ms (tok/s) |
|---|---|---|---|
| tiny | 7.925 (8076) | 7.316 (8748) | 6.608 (9686) |
| mid | 32.499 (1969) | 25.681 (2492) | 24.207 (2644) |

The raw kernel rewrite's cleanest signal is prefill where FFN compute is a larger share: S1 vs S0
is ~1.08x on tiny and ~1.27x on mid (S2' ring is inactive at 100% hits after warmup; its delta is
run noise). Fully resident decode is within ±5% run noise / small (~4% mid raw) kernel gain because
host routing readback sync and dense attention dominate; f16 vs raw at 100% hits differs by only a
few percent at these fixture sizes.

Partial-cache decode, raw (`--cache-frac 50,25 --prompt-len 16 --decode-tokens 16`; runs=9 tiny,
5 mid; misses/token and uploaded KiB/token are identical across all variants by construction):

| Fixture | Cache | Eff. slots | Misses/tok | KiB/tok | S0 ms/tok | S1 ms/tok | S2' ms/tok | S2' fallback ms/tok | S2' upload ms | fallback upload ms | S2' ring m/f/stalls/inflight per run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tiny | 50% | 32/64 | 1.562 | 389.1 | 0.8355 | 0.8044 | 0.8070 | 0.8099 | 0.632 | 0.577 | 31 / 19 / 0 / 31 |
| tiny | 25% | 16/64 | 2.844 | 708.1 | 0.9246 | 0.8591 | 0.9129 | 0.9724 | 1.333 | 1.084 | 59 / 32 / 0 / 59 |
| mid | 50% | 128/256 | 9.531 | 9493.1 | 3.6564 | 3.4785 | 2.8657 | 3.5254 | 7.558 | 11.178 | 177 / 128 / 0 / 177 |
| mid | 25% | 64/256 | 15.250 | 15189.0 | 4.5154 | 4.7619 | 3.6686 | 4.7011 | 10.450 | 19.592 | 317 / 171 / 0 / 317 |

`upload ms` is the median per-run `host_upload_submit_ns` (copy-only ring submit encoding vs
fallback `write_buffer` calls). Ring misses + fallbacks per run exactly equals misses (e.g. mid
50%: 177+128=305 = 9.531 misses/tok x 32 processed tokens; mid 25%: 317+171=488 = 15.250 x 32).
Against the same-binary fallback, S2' cuts mid partial-cache decode latency ~18.7% at 50% and
~22.0% at 25% (~1.23x/1.28x throughput) and tiny 25% ~6.1% (tiny 50% is within noise); upload
host stage drops ~1.5x/1.9x on mid. `host_pack_copy_ns` rises slightly on mid 25% (23.090 ms
fallback -> 26.013 ms ring) because ring acquisition/mapping timing is included in that stage.
The partial runs record 177/317 `upload_ring_inflight_reuses` but 0 `upload_ring_stalls` and 0 ns
`upload_ring_stall_ns`: layer router readbacks already drained the queue before those ring
acquisitions, so the corrected L1 metric does not report reuse as a stall (the pre-audit S2
table's "stalls" equaled every InFlight reuse).

Small-cache decode, mid raw (`--cache-frac 0.3,0.4,1 --prompt-len 16 --decode-tokens 16 --runs 5`;
fractions map to 1/2/3 effective pool slots and ring depths 1/2/3; cache pool/total MiB =
1/1.97, 2/3.95, 3/5.92):

| Eff. pool slots | Ring slots | Misses/tok | Ring ms/tok | Fallback ms/tok | Ring upload ms | Fallback upload ms | Ring pack ms | Fallback pack ms | Ring m/f/stalls/inflight per run | Stall ns/run |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 1 | 20.562 | 5.6094 | 5.1624 | 17.857 | 25.100 | 54.224 | 31.297 | 658 / 0 / 16 / 658 | 18,042,400 |
| 2 | 2 | 20.562 | 4.9306 | 5.1898 | 10.608 | 24.541 | 49.938 | 31.517 | 658 / 0 / 188 / 658 | 13,210,800 |
| 3 | 3 | 20.562 | 4.8780 | 5.1399 | 8.945 | 26.984 | 52.731 | 30.404 | 658 / 0 / 166 / 658 | 16,390,900 |

Every wave misses in the 1-3-slot caches (658 misses/run, 20.562 misses/tok = 20,480.2 KiB/tok).
With ring depth 2-3 the ring beats fallback by ~5% latency (upload stage 2.3-3.0x lower); at depth
1 the ring wraps on every wave and is ~8.7% slower than fallback despite a lower upload stage,
because each wrap waits for its prior copy before the next wave can stage. These runs are where
real stalls appear: 16/188/166 acquisitions blocked >= 50 µs (13-18 ms total `wait_for` per run
out of 658 InFlight reuses), demonstrating both the copy-only submission tracking (waiting on the
copy, not compute) and the thresholded L1 stall counters. Tiny 4-slot small cache
(`--cache-frac 1`, ring 4 slots, 5.062 misses/tok) is within noise: ring 1.0068 ms/tok vs fallback
0.9487 ms/tok, ring 162/0/0/162 (0.131 ms stall total).

Multi-slot decode, fully resident raw (`--mode multi-slot --prompt-len 16 --decode-tokens 16`;
tiny runs=5, mid runs=3; ring inactive at 100% hits). S0/S1 historical and S2' e2e columns are
`completion / wall_ms` (aggregate, includes prompt/scheduling); S2' pure-decode columns are
`completion / sum(per-slot decode_ms)` (excludes prefill; overlapping slot decode times are summed,
so ms/tok is a per-slot decode-latency rate, not aggregate wall throughput):

| Fixture | Slots | S0 e2e tok/s | S1 e2e tok/s | S2' e2e tok/s | S2' pure decode ms/tok | S2' pure decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| tiny | 1 | 997.3 | 990.8 | 1011.2 | 0.8084 | 1237.0 |
| tiny | 2 | 1338.1 | 1324.6 | 1330.9 | 1.2352 | 809.6 |
| tiny | 4 | 1351.1 | 1427.4 | 1310.8 | 2.5000 | 400.0 |
| tiny | 6 | 1344.5 | 1437.4 | 1433.1 | 3.4498 | 289.9 |
| mid | 1 | 341.2 | 388.4 | 377.0 | 2.1220 | 471.3 |
| mid | 2 | 452.9 | 514.6 | 513.4 | 3.0444 | 328.5 |
| mid | 4 | 464.5 | 522.4 | 522.1 | 5.9903 | 166.9 |

Mid multi-slot e2e gains ~11-14% from the kernel rewrite (S1 vs S0); S2' vs S1 at 100% hits is
noise (ring unused). Aggregate e2e throughput plateaus (~1.0-1.4k tok/s tiny, ~0.38-0.52k tok/s
mid) because multi-slot MoE still uses legacy per-slot runners serialized on the shared cache
mutex with host routing sync per layer; MD batching for MoE is deferred. Pure-decode rates fall
with slot count because each slot's `decode_ms` measures the same overlapped wall interval under
contention; both metrics are reported separately (L6) rather than conflating them.

Stage split from `moe_perf_stats` (S2' medians per run, ms; wall covers the full measured request):

| Config | Wall ms | router_sync | plan | pack_copy | upload_submit | ffn_encode_submit | ring m/f/stalls |
|---|---:|---:|---:|---:|---:|---:|---|
| tiny raw decode 100% | 30.00 | 10.887 | 0.178 | 0 | 0 | 6.697 | 0 / 0 / 0 |
| mid raw decode 100% | 72.76 | 29.991 | 0.532 | 0 | 0 | 20.814 | 0 / 0 / 0 |
| mid raw decode 50% | 71.14 | 21.951 | 0.327 | 15.883 | 7.558 | 11.288 | 177 / 128 / 0 |
| mid raw decode 25% | 90.95 | 26.693 | 0.341 | 26.013 | 10.450 | 13.120 | 317 / 171 / 0 |
| mid raw decode 1-slot | 119.77 | 11.771 | 0.347 | 54.224 | 17.857 | 21.860 | 658 / 0 / 16 |
| mid raw decode 2-slot | 103.44 | 14.220 | 0.346 | 49.938 | 10.608 | 15.437 | 658 / 0 / 188 |

Fully resident decode is dominated by router/attn sync + FFN compute wait in `router_sync` and
host encoder submit time; at 50%/25% cache, per-run misses upload ~10/15 MiB/token-equivalent
(9.5/15.3 MiB x 32 tokens) and pack/copy + upload stages dominate host-side work; at 1-2 pool
slots every wave misses and pack/copy plus real ring waits dominate. These are synthetic
small/mid fixtures; no real 35B-class throughput is claimed.

Dense/paged regression checks on the audit-fixed Phase 2B-1 release `loki.exe` (RTX 4080):
Qwen2.5-0.5B GPU f16 32-token raw stdout bytes are identical to the saved pre-2B master baseline
(` Paris. It is the largest city in Europe and the second largest in the world. It is also the
capital of the department of Paris. It is located in`); paged smoke (16 tokens, `--ctx-size 512
--kv-page-dir <tmp> --kv-pool-mib 16`) is identical to dense; dense 64-token GPU bench ctx 512
(5 runs, two trials) medians 232.76 / 236.48 tok/s vs historical baseline 238.72 / 233.70 tok/s
(both include a cold first-run outlier; warm runs 232.6-239.7 tok/s overlap the baseline, within
noise — dense/paged code paths are untouched).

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
  overrides are wrapped in RAII guards that reset the atomics to 0 on drop/unwind. Upload-ring
  test overrides (`TEST_UPLOAD_RING_DISABLED`, `TEST_UPLOAD_RING_SLOTS_OVERRIDE`) and the
  cfg(test)-only profile override follow the same reset discipline; `upload_ring_disabled()`
  consults the atomic disable override under `cfg(test)` so parallel GPU tests never mutate the
  process environment. The `LOKI_MOE_UPLOAD_RING` env-value parser is pure-tested for
  None/1/true/0/false/OFF.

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
  `GpuPlan` carries `moe_cache_bytes` (pool-only) plus `moe_upload_ring_slots/bytes`, and the
  total/breakdown include the cache reserve **and** separately budgeted ring reserve. Fixed
  layer plans are also validated against `--vram-budget-mib` (including explicit cache reserves
  and the ring). Budget 0/overflow is rejected up front in `load_backends` (including
  `--device cpu`, `--gpu-layers 0`, and `--moe-expert-cache-mib 0` early returns). Fixed-plan
  budget errors propagate even under `--device auto` (no silent CPU fallback); Auto fallback
  remains for Auto layer plans with 0 feasible layers, non-budget GPU init failures, and cache 0
  without `--device gpu`.
- **Phase 2B-1 audit follow-ups (round 1):** expert-cache reserve is pool-only; ring
  (`min(pool_slots, 8)` slots = extra bytes) is budgeted separately in planner
  (`B = floor(remaining/slot_bytes)`, `W = B - 8` if `B >= 16` else `floor(B/2)`, next-total
  display minimum 2 slots), breakdown `, moe upload ring R slots (X)`, startup labels,
  `MoeCachePlan.reserved_bytes()` and planner/plan fields. Ring copies use a dedicated copy-only
  command encoder/submission queued before the compute encoder and `mark_submitted` tracks the copy
  `SubmissionIndex`; perf adds `upload_submits`, `upload_ring_inflight_reuses`,
  `upload_ring_stall_ns` and thresholds `upload_ring_stalls` at 50 µs via pure
  `is_ring_stall(ns)` (skipping waits on empty queues). Post-acquire errors/panics poison
  fail-stop, unmap mapped slots, and preserve committed upload accounting on post-copy errors;
  `lock_moe_state` recovers panicked mutexes by marking poisoned + `abort_all_mapped`.
  `validate_ring_args` is pure/tested. Bench reports pool-only MiB + ring accounting, multi-slot
  pure decode `completion/sum(slot decode_ms)` separately from wall/e2e, fixture v2 fingerprint
  filenames and a large-preset RAM warning.
- **Phase 2B-1 audit follow-ups (round 2, N1-N7):** `GpuMoe::stats()` now reports the actually
  allocated upload ring from `MoeCacheState.upload_ring` (`slots()`/`slot_bytes()`; `0/0` when
  disabled or allocation failed) while `MoeCachePlan`/planner fields keep the budgeted reserve
  (mixed forced-ring stats show actual 2 vs planned 4; disabled contexts show 0). Fixed-plan
  budget math is factored into pure `plan_fixed_moe_cache_bytes` and covered by tests for
  `default_moe_pool_slots` at B=0/1/2/15/16 + key cap, exact `dense+headroom+reserve+ring`
  succeeds while `-1` errors naming both flags, B=15/16 fixed-layers straddle, and a
  `plan_moe_cache_bytes_with_format` MiB-boundary test on a synthetic fixture. `fn is_ring_stall`
  has 49,999/50,000/50,001 ns unit tests. Post-copy error tests assert the copied slots remain
  tracked `InFlight` (`in_flight_count() == uploads`) before `wait_all`. `ffn_submits` is also
  counted on the error path when an earlier wave submitted (tested with forced multi-wave error:
  `wave_submits=1`, `ffn_submits=1`, `upload_submits=2`). Tests disable the ring via the atomic
  `TEST_UPLOAD_RING_DISABLED` override consulted by `upload_ring_disabled()` instead of mutating
  `LOKI_MOE_UPLOAD_RING`; env strings stay pure-tested. CLI `--help` for
  `--moe-expert-cache-mib` documents pool-only MiB, additional ring reserve and 0 disabling GPU
  MoE (asserted by the CLI test). Fresh small-cache (1-3 slots) and updated bench tables are
  above.
- `pack_expert` takes `ExpertTensors` resolved by `expert_tensors(gguf, layer)`; `BatchRunner`
  stores `router_ops: Vec<BatchOp>` + `post_ops: Vec<Vec<BatchOp>>` + `layout`.
- Phase 2A raw storage: `ExpertStorageMode::{Packed,Raw}` + `RawExpertKind{gate_ty,down_ty}` +
  `RawQuantType::{Q4_K,Q5_K,Q6_K,Q8_0,Q4_0,Q5_0,Q2_K,Q3_K,IQ2_XXS,IQ2_XS,MXFP4,IQ2_S,IQ4_XS,IQ1_S,IQ1_M,Q4_1,Q5_1,Q8_1,Q8_K,Q2_0,Q1_0,IQ4_NL,IQ3_XXS,IQ3_S,TQ1_0,TQ2_0,NVFP4,PTQ1_0}`;
  `ExpertSlotLayout::from_storage` supports both
  modes, `copy_expert_raw` copies verbatim raw rows with zeroed 4-byte row padding, and
  `resolve_expert_storage` implements auto/raw/packed resolution with per-layer scan and
  shape/byte-size validation. `MoeRawParams` (64 B) drives the twenty-eight raw WGSL modules with
  host `gate_up`/`down` and device-routed `gate_up_dev`/`down_dev` entry points. `GpuPlan.moe_storage`,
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


## Phase 2B-2 - Device-side routing + fully-resident fast path

Status: implemented. All performance numbers in
this section are **synthetic** (`tiny`/`mid` fixtures; not real checkpoints).

### Layer-aligned complete cache (`crates/loki-engine/src/moe_cache.rs`)

- `MoeCachePlan` carries `layer_aligned: bool` and `layer_blocks: Vec<MoeLayerBlock>` where
  `MoeLayerBlock { shard: u32, local_base: u32 }`. A layer-aligned complete plan is attempted
  only when the pool fits the entire key space (`wanted == keys`), each shard can hold at least
  `n_expert` slots, `shards <= gpu_layers`, and `shards <= MAX_MOE_SHARDS`: whole layers are
  assigned to shards with even distribution (`max_layers_per_shard = cap_per_shard / n_expert`,
  `aligned_shards = ceil(layers / max_layers_per_shard)`), each layer's experts occupy a
  contiguous block in one shard, and the global slot index equals the key
  (`layer * n_expert + expert`). Otherwise planning falls back to the existing equal-split
  non-aligned plan (`layer_aligned = false`; legacy behavior bit-identical).
- `ExpertCache::insert_new` uses dedicated `slot = key` for layer-aligned plans (no free-list pop
  or victim; never evicts); LRU/hit/miss/eviction stats are otherwise unchanged.
- `ExpertCache::is_complete()` (`resident == plan.keys`) gates the fast path: the device-routed
  path assumes every expert of every layer is already resident and takes no per-layer cache lock
  or upload path. `GpuMoe::fast_ready` is published once under the cache lock after a successful
  legacy wave makes a layer-aligned cache complete (`mark_fast_ready_if_complete`) and is never
  cleared. `MoeFastPath::Auto` therefore uses the fast path only after every key has actually
  been touched/uploaded; `Off` never does.

### Device router (`crates/loki-engine/src/shaders/moe_route.wgsl`)

- One workgroup per token, 256 threads, shared arrays for up to 512 experts and top-k <= 64
  (`ceil`-padded to the workgroup size): shared-memory NaN / `+inf` / `-inf` / all-equal
  handling matches host `moe::route_logits` semantics (any NaN -> all zero probabilities;
  otherwise `+inf` entries share probability equally when present; all `-inf` -> all zero; finite
  `max`-subtracted softmax otherwise), top-k selected by a deterministic strided scan + shared
  tree reduction (weight descending, lower expert index wins ties), chosen weights
  renormalized sequentially in ranked order.
- NaN/`+inf`/`-inf` classification uses bit-level checks (`(bits & 0x7fffffffu) > 0x7f800000u`,
  `bits == 0x7f800000u`, `bits == 0xff800000u`): a float `v != v` NaN test failed on Vulkan/SPIR-V
  for the mixed NaN route test and was replaced.
- Route buffer layout is 4 sections `[experts(layer-local id) | pair_of(identity) | weights bits |
  token_ids]` of `pairs * 4 * 4` bytes (`pairs = BATCH_MAX * topk`). The legacy host path still
  writes its 3-section layout into the first three sections. A separate `route_bgl`
  (binding 0 activation read, binding 1 route read-write, binding 2 dynamic-uniform route params)
  and `route_pipeline` were added; the existing host-path `moe.bgl`, bind groups and shaders stay
  read-only on binding 1 and are unchanged. `MoeRouteParams` is 64 bytes / 16 `u32` words
  (`n_expert, topk, tokens, router_off, cap, experts_off, pair_of_off, weights_off,
  token_ids_off`, padding), offsets asserted in the existing param layout test.
- Shared-memory reductions use distinct per-stage arrays (`sh_nan`, `sh_inf`, `sh_max` for Pass 1,
  `sh_sum` for Pass 2, `sh_sel_w`/`sh_sel_i` for selection); the dead scratch array (`sh_f32b`)
  was removed. A uniform `workgroupBarrier()` immediately after all lanes read the Pass-1
  reduced statistics separates the stats-read phase from all later workgroup writes; every
  reduction step ends with a uniform barrier, and the uniform Pass-2 branch/selection loops keep
  all lanes synchronized. This closes the Pass-1 stats read -> Pass-2 shared-array write race
  (previously a fast warp could overwrite `sh_f32` with `local_sum` before slower warps read
  `max_v`, corrupting max/NaN/inf statistics and potentially producing `0xffffffff` expert ids).
- Defensive bounds/fail-safety: the kernel clamps `n_expert` to `MAX_EXPERT` (512) and effective
  top-k to `min(p.topk, n, MAX_TOPK=64)`, and guards every route write with `pair < p.cap`
  (`RouteParams.cap` = per-section pair capacity), so an undersized cap/buffer never writes out of
  range. Host fast-path eligibility (`moe_fast_dims_ok`) rejects out-of-range models before they
  can become fast-ready, keeping them on legacy; the kernel clamp is a fail-safe for direct
  callers.

### Device expert kernels (all 28 raw + 3 packed storage families)

- All twenty-eight raw shaders (`moe_raw_{q4k,q5k,q6k,q8_0,q4_0,q5_0}.wgsl`, the nine low-bit
  modules `moe_raw_{q2k,q3k,mxfp4,iq2_xxs,iq2_xs,iq2_s,iq4_xs,iq1_s,iq1_m}.wgsl`, the nine
  batch-2 modules `moe_raw_{q4_1,q5_1,q8_1,q8_k,q2_0,q1_0,iq4_nl,iq3_xxs,iq3_s}.wgsl`, and the
  four batch-3 modules `moe_raw_{tq1_0,tq2_0,nvfp4,ptq1_0}.wgsl`) and all three packed shaders
  (`moe_gate_up_{f16,f32,q8_0}.wgsl`, `moe_down_{f16,f32,q8_0}.wgsl`) gained a second dynamic
  uniform `@group(0) @binding(2) var<uniform> dp: DevParams` plus `gate_up_dev` / `down_dev`
  entry points; the host-path entries and bodies are unchanged. `MoeDevParams` is 64 bytes
  (`rows, cols, in_off, out_off, experts_off, slot_words, layer_base_word, mat_off_words,
  row_words, topk`, padding; Naga resolves per-entry-point bindings so `dp` and legacy `p`
  coexist). Raw dev kernels reuse the 8-row/WG helper functions with a `topk`-strided grid-z per
  routed pair (`row_grid(rows.div_ceil(8))` for gate/up with `n_ff_expert` rows and down with
  `n_embd` rows); packed dev kernels mirror the existing 256-thread row body with one row per
  workgroup (`row_grid(rows)`) and grid-z = pairs. Expert addressing is
  `layer_base_word + expert_slot * slot_words + mat_off_words + row * row_words`.
- The raw dev `dot8_pair` call was corrected to the 4-argument signature used by the grouped
  helpers (5-argument call failed WGSL validation on 32-block types at runtime).

### Fast-path encode and dispatch (`crates/loki-engine/src/gpu_moe.rs`)

- Per-runner `fast_params` uniform buffer has `(1 + 5 * gpu_layers) * param_stride` bytes: block
  0 is the route params (rewritten per call), followed per GPU layer by five static blocks
  `[gate_up solo, down shared, gate_up batch, combine solo, combine batch]`. Dynamic offsets are
  `(1 + 5 * layer + slot) * param_stride`; dev/combine bind groups point at `fast_params` with
  buf size `MOE_PARAM_BYTES` (64). Prebuilt solo/batch/route bind groups for every shard and
  activation buffer are created in `MoeRunnerState::new`.
- Eligibility is the unified predicate `fast_plan_eligible(cfg)`: `MoeFastPath::Auto`,
  `plan.layer_aligned`, `moe_fast_dims_ok(cfg)` (`1 <= n_expert <= 512`, effective
  `topk = min(n_expert_used, n_expert)` in `1..=64`; `n_expert_used > n_expert` clamps,
  `n_expert_used == 0` rejects), `gpu_layers >= 1`, and layer block count == GPU layers.
  `fast_enabled` adds `fast_ready`; `mark_fast_ready_if_complete` uses the same predicate, so a
  complete cache with unsupported dimensions never publishes `fast_ready`. `ensure_healthy()` is
  always called at entry, so a poisoned state fails closed before touching buffers (position is
  not advanced).
- **Solo fast decode** (`forward_moe_fast`, full-GPU or hybrid suffix): one command encoder and
  one queue submit for all layers: embed (unless `from_hidden`) + initial norm `pre_steps` (for
  both token and hidden-state inputs; the hidden-state path originally skipped the initial norm
  and was fixed), then per layer `[post_{l-1} + attention/router steps, moe_route (1 WG),
  gate_up_dev (grid z=topk), down_dev (grid z=topk), combine]`, then final post + output steps +
  logits copy when requested. One logits readback only when needed; fast counter
  `fast_calls += 1`, `fast_layers += num_layers`, `fast_submits += 1`, routed-pair hits
  `num_layers * topk`.
- **Batch fast prefill/verify** (`moe_batch_fast`, full-GPU only; hybrid has no batch runner):
  one encoder/submit across all layers; batch state/tokens written by `moe_batch_layers` before
  dispatch; route pass runs `grid.x = b`, `gate_up_dev`/`down_dev` run `grid.z = b * topk`
  (`pairs` routed across tokens), `combine` runs `grid.x = b`; chunk/verify tails unchanged.
  Counters add `fast_calls += 1`, `fast_layers += num_layers`, `fast_submits += 1`, and
  `num_layers * b * topk` routed-pair hits.
- Fast routed-pair hits are accumulated in a lock-free `GpuMoe.fast_hits` atomic and folded into
  `MoeCacheStats.hits` in `GpuMoe::stats()` (reported by `Engine::moe_cache_stats` and `/props`);
  `fast_layers/fast_calls/fast_submits` are in `MoePerfStats` / `LOKI_MOE_PROFILE` JSON and
  `/props.moe_perf`. Note: legacy cache `hits` count wave-key hits (deduplicated across batched
  tokens), whereas fast hits count routed pairs (`layers * tokens * topk`), so the same workload
  can report more `hits` on the fast path.
- Ineligible paths stay on the legacy host-routed path: `Off`, non-layer-aligned plan (partial
  cache/cap smaller than keyspace), not complete (`fast_ready` false), unsupported routing
  dimensions, or hybrid batch. Legacy path remains read-only on binding 1 of `moe.bgl` and
  bit-identical for `Off` / existing cache-invariance tests (which construct contexts with
  `MoeFastPath::Off` via test helpers).
- Planner scratch (`crates/loki-engine/src/planner.rs`): route buffer reservation updated to
  4 sections (`pairs * 4 * 4`); added
  `moe_fast_params_bytes_upper(gpu_layers) = (1 + 5 * gpu_layers) * MAX_UNIFORM_ALIGNMENT_BYTES`
  (`4096` max align), added per-runner to decode scratch. Lower-bound and top-k-zero tests
  updated accordingly.

### Flags, config, server

- `MoeFastPath { Auto, Off }` in `crates/loki-engine/src/config.rs` (Default = `Auto`,
  Serialize/Deserialize/Display/FromStr, re-exported from `loki_engine`).
- CLI global `--moe-fast-path auto|off` (env `LOKI_MOE_FAST_PATH`, default `auto`) on all
  commands; help text documents device-side routing/resident fast path. `EngineOptions.moe_fast_path`
  defaults to `Auto`; all explicit test literals use `Off` so existing tests keep exercising the
  legacy path. `ServerConfig.moe_fast_path` defaults to `Auto`, forwards to `EngineOptions`, and
  `GET /props` echoes `"moe_fast_path": "auto"|"off"`.
- `moe_cache_bench --fast-path auto|off` sets the real `MoeFastPath`, prints `fast_path=` in its
  label, emits `"fast_path"` and `"phase": "2B-2"` in JSON. Legacy benchmark labels/JSON are
  unchanged otherwise.

### Numeric contract and measured tolerances

- Fast path is deterministic and bit-identical to itself across shard layouts: synthetic tests
  assert `assert_bits_eq` (f32 bits) for fast-vs-fast between a 1-shard and a 2-shard
  layer-aligned complete-cache plan (prefill logits and all decode logits).
- Host/legacy vs fast is **not** claimed bit-exact: routing runs on the GPU with different
  `exp`/sum order and expert-kernel reductions; expert selection is equal to host/legacy except
  possible ULP ties (route kernel test compares against host `route_logits` across finite, NaN,
  `+inf`, `-inf`, all-equal, near-tie, large-magnitude and zero cases).
- Measured on the RTX 4080 (Vulkan, synthetic fixtures; final audit-fix rerun):
  - route kernel vs host: expert ids exact, weights max abs diff **2.9802322e-8** on the edge-case
    test and **5.9604645e-8** across max-geometry/boundary/stress rows (test bound 2e-4);
    `pair_of` identity and `token_ids` sections exact;
  - solo fast vs legacy: prefill **2.9802322e-7**, decode max **3.5762787e-7** (solo test bound
    2e-2 for final logits; greedy argmax equal);
  - fast vs legacy across **all 58 storage cases** (raw cases include the 28 solo types Q4_K,
    Q5_K, Q6_K, Q8_0, Q4_0, Q5_0, low-bit Q2_K, Q3_K, MXFP4, IQ2_XXS, IQ2_XS, IQ2_S, IQ4_XS,
    IQ1_S, IQ1_M, batch-2 Q4_1, Q5_1, Q8_1, Q8_K, Q2_0, Q1_0, IQ4_NL, IQ3_XXS, IQ3_S, and batch-3
    TQ1_0, TQ2_0, NVFP4, PTQ1_0; 4 batch-3 multi-block solo fixtures; 4 odd-block Q2_0/Q1_0
    fixtures [solo Q2_0, solo Q1_0, mixed 3-block and mixed 1-block] plus 6 batch-3 odd-block
    fixtures [solo TQ1_0 3-block, solo TQ2_0 3-block, mixed TQ1_0/TQ2_0 1-block, solo PTQ1_0
    1-block, solo NVFP4 3-block, mixed NVFP4/PTQ1_0 odd]; 13 mixed raw pairs incl. Q2_K/Q6_K,
    Q8_0/MXFP4, IQ2_XXS/IQ2_S, IQ1_S/IQ1_M, Q4_1/Q5_1, Q8_K/IQ4_NL, Q2_0/Q1_0, IQ3_XXS/IQ3_S,
    TQ1_0/PTQ1_0, NVFP4/TQ2_0, PTQ1_0/NVFP4; packed f16/f32/q8_0) x **f16 and int8 KV**: worst
    logit diff **4.3344498e-4** (test bound 2e-3;
    greedy argmax equal in every case; per-chunk fast prefill and per-token decode counters exact;
    evictions = 0, complete cache);
  - raw multi-block mixed Q4_K/Q6_K (e=512/ffe=768): warmed complete cache then measured fresh
    runner 40-token prefill (32+8 chunks -> exactly +2 fast_calls / +2*layers / +2 submits) and
    per-token decode (+1 / +n_layer / +1); chunked prefill/verify test asserts exact counters per
    decode token, per fresh-runner prefix prefill (+1 each), and per `verify_tokens` call (+1
    fast_call / +n_layer fast_layers / +1 fast_submit; 8 prefix + 8 verify = +16 total);
    all logit diffs <= 1e-4 (measured well below; argmax equal); hybrid suffix + concurrent
    two-slot runners <= 1e-4;
  - ineligible partial-cache Auto (P=0, e.g. 1 slot): stays legacy (`fast_layers/fast_calls/fast_submits == 0`), evictions > 0 (Phase 2C-1 pins eligible partial pools; see below);
    poison fail-stop at entry for complete and partial contexts (no position advance, no fast
    counters); full-GPU `forward_from_hidden` fast vs legacy (<=1e-4, argmax equal) and poison
    fail-stop at entry;
  - engine integration: `Auto` vs `Off` greedy tokens equal, Auto fast counters > 0, Off zero,
    complete cache (slots = layers * experts) with zero evictions, default planner (no explicit
    cache MiB) also fits the complete key space and reaches the fast path; `Off` stays zero even
    on a complete cache; Auto prompt-cache repeat, slot snapshot save/erase/restore and
    prompt-lookup speculative verify all keep identical greedy tokens with fast counters
    advancing.

### Synthetic measurements (RTX 4080 Vulkan, release, `LOKI_MOE_PROFILE=1`)

Final rerun after the H1 route-barrier/shared-array fix (barrier-only change; numbers within
normal synthetic run-to-run noise of the pre-fix run). Caveat: `tiny` = 4 layers x 16 experts
top-2, `mid` = 8 layers x 32 experts top-4, both raw Q4_K/Q6_K unless noted; no real MoE
checkpoint exists on disk. `auto` engages the fast path only once `is_complete()` (all keys
resident); short deterministic runs that never touch every key stay on legacy even at 100% cache
fraction (shown below), so auto-vs-off differences there are run-order clock noise, not fast-path
gains.

**Initial 100%-cache matrix (short runs: 16-token prompt + 32 decode; prefill 64; multi-slot 16+16).**
`eff` = pool slots / keys. All runs `--cache-frac 100`, tokens identical between auto/off.

| case | slots | eff | fast calls (auto) | off decode tok/s | auto decode tok/s | off prompt ms | auto prompt ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny raw decode | 1 | 64/64 | 0 (56 resident) | 1204.8 | 1225.5* | 2.463 | 2.393 |
| tiny f16 decode | 1 | 64/64 | 0 (56 resident) | 1187.3 | 1237.4* | 2.663 | 2.466 |
| tiny raw prefill 64 | 1 | 64/64 | 0 (60 resident) | - | - | 6.417 (9974 tok/s) | 6.902 (9273 tok/s) |
| mid raw decode | 1 | 256/256 | 0 (233 resident) | 476.5 | 479.7* | 8.212 | 8.445 |
| mid f16 decode | 1 | 256/256 | 0 (233 resident) | 459.8 | 467.9* | 9.451 | 9.694 |
| mid raw prefill 64 | 1 | 256/256 | 0 (239 resident) | - | - | 23.804 (2689 tok/s) | 23.056 (2776 tok/s) |

`*` no fast calls: differences are within run-to-run/clock noise. `fast_calls/fast_layers/
fast_submits` are 0 on both sides; `Off` and `Auto` follow the identical legacy path.

**Partial cache (mid raw, 16-token prompt + 16 decode, 5 runs):** auto stays legacy on 50% and
25% pools (`fast_* = 0`), evictions occur. 50% (128/256 slots): off decode 339.9 tok/s, prompt
25.811 ms; auto 338.0 tok/s, prompt 25.287 ms; hits 2076 / misses 1872 / evictions 1744. 25%
(64/256): off 264.5 tok/s, prompt 31.461 ms; auto 270.0 tok/s, prompt 30.988 ms; hits 1013 /
misses 2935 / evictions 2871. Tokens equal.

**Complete-cache fast-path runs (long enough for every key to be touched and `fast_ready` set).**
Raw Q4_K/Q6_K, single slot, 100% cache, `--fast-path off|auto`.

| case | runs | off | auto | speedup | fast counters (auto) |
|---|---:|---|---|---|---|
| tiny decode: p16 + d160 | 7 | **1166.3 tok/s** (0.8574 ms/tok), prompt 6715.6 tok/s, e2e 1146.4 | **1559.4 tok/s** (0.6413 ms/tok), prompt 8891.9 tok/s, e2e 1532.4 | **1.34x** decode, 1.32x prompt | 1209 calls / 4836 layers / 1209 submits; router_syncs 5120 -> 284, ffn_submits 5120 -> 284 |
| mid decode: p12 + d200 | 5 | **470.4 tok/s** (2.1257 ms/tok), prompt 1523.2 tok/s, e2e 461.9 | **686.0 tok/s** (1.4576 ms/tok), prompt 2042.2 tok/s, e2e 672.0 | **1.46x** decode | 1063 / 8504 / 1063; router_syncs 9600 -> 1096, ffn_submits 9600 -> 1096; last measured run: 200 calls / 1600 layers / 200 submits with router_syncs = ffn_submits = wave_submits = 0 |
| tiny prefill p128 | 7 | prompt **14.369 ms** (8908.1 tok/s) | prompt **9.111 ms** (14049.4 tok/s) | **1.58x** prefill | 28 calls / 112 layers / 28 submits (7 runs x 4 chunks of 32 x 4 layers); router_syncs 128 -> 16 |

Tokens are identical between auto and off in every row. Cache state in all complete cases:
resident = keys (64/64 or 256/256), misses = keys (warm-up only), evictions = 0. Auto `cache.hits`
exceeds off (e.g. mid 40030 vs 38900, tiny decode 11050 vs 10448) because fast routed-pair hits
are folded into `hits`.

**Tiny multi-slot raw, 100% cache (1, 2, 4, 6 slots; 16 prompt + 16 decode per slot, 5 runs):**
slots 1 and 2 stayed legacy (50/64 and 63/64 resident, `fast_* = 0`); with 4 and 6 concurrent slots
the union of prompts routes every key (64/64 resident) and the fast path engages (tokens equal):

| slots | off pure decode tok/s | auto pure decode tok/s | off e2e tok/s | auto e2e tok/s | off prompt ms | auto prompt ms | fast calls/layers/submits | router_syncs off -> auto |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 4 | 395.7 | **667.2** | 1338.7 | **2122.5** | 27.751 | 21.393 | 380 / 1520 / 380 | 1536 -> 16 |
| 6 | 278.6 | **488.9** | 1394.8 | **2280.2** | 60.249 | 43.510 | 569 / 2276 / 569 | 2304 -> 28 |

Fast counters for the multi-slot rows vary slightly run-to-run because the completion/transition
point during warm-up depends on thread scheduling; the counter invariant `fast_layers ==
n_gpu_layers * fast_calls` and `fast_submits == fast_calls` holds.

**Active expert bytes/token (raw):** tiny = 4 layers x top-2 x 254,976 B = **2,039,808 B (~2.04
MB/token)**; mid = 8 layers x top-4 x 1,019,904 B = **32,636,928 B (~32.64 MB/token)**; both far
below 3.4 GB. Synthetic complete-cache decode is above 150 tok/s on both presets (tiny 1559.4, mid
686.0); these are synthetic smoke indicators, not claims for real checkpoints (e.g. 35B-class
MoE models with host/disk cache misses are not covered by the resident fast path).

### Phase 2B-2 tests (18 new)

- 2 `moe_cache::tests`: layer-aligned complete plan (whole layers per shard, even distribution,
  dedicated slot == key) and fallback equal-split non-aligned plan when layer-aligned constraints
  do not hold. The fallback assertion is concrete: `assert_ne!(plan.shard_slots,
  fallback.shard_slots)`, exactly 17 of 20 keys have a different `(shard, local)` mapping, and
  keys 8/19 are checked against explicit aligned vs fallback `MoeSlot` values.
- 1 `config` test: `MoeFastPath` has `#[serde(rename_all = "lowercase")]`; `"auto"`/`"off"`
  round-trip through serde and match `as_str`/`Display`/FromStr/CLI, while serde rejects
  `"Auto"`/`"Off"`.
- 13 fast-path tests in `gpu::moe_gpu::tests_ring::tests_fast` (12 RTX 4080 GPU tests skip
  cleanly when no adapter; 1 CPU-only predicate test):
  1. `moe_fast_route_kernel_matches_host_semantics` - 10 routing edge rows (finite, NaN mix,
     `+inf`/`-inf`, all `-inf`, all equal, all NaN, more `+inf` than top-k, large magnitudes,
     near-ties, zeros/negatives) vs host `route_logits`, verified 4-section layout.
  2. `moe_gpu_fast_solo_matches_legacy_and_counts` - 40-token prompt (chunked 32+8 legacy, fills
     cache) + decode: fast counters/cache hits, logits diff bounds, argmax equal.
  3. `moe_gpu_fast_all_storage_families_and_kv_types_match_legacy` - all 58 storage cases (28 raw
     solo types + 4 batch-3 multi-block solo fixtures + 10 odd-block fixtures + 13 mixed + 3 packed) x f16/int8 KV: warmed complete cache; measured fresh-runner
     40-token fast prefill has exact
     +2 fast_calls/+2*n_layer fast_layers/+2 fast_submits (32+8 chunks), each decode token has
     exact +1/+n_layer/+1 counters; no poison/evictions, hits, logits bound 2e-3 and argmax equal.
  4. `moe_gpu_fast_raw_multiblock_mixed_matches_legacy` - Q4_K/Q4_K gate/up + Q6_K down at
     e=512/ffe=768 (multi-block rows), warmed complete cache with exact 2-chunk prefill and
     per-token decode counters.
  5. `moe_gpu_fast_batch_chunked_prefill_and_verify_rows_match_legacy` - prewarmed complete cache,
     chunked 40-token prefill exact +2/+2*n_layer/+2 counters, decode per-token exact counters,
     verify rows 1..=8 (fresh runners) with exact per-iteration assertions: prefix prefill +1
     call/+n_layer layers/+1 submit, each `verify_tokens` call +1/+n_layer/+1 (total +16 each
     over 8 iterations), f16/int8 KV.
  6. `moe_gpu_fast_hybrid_suffix_and_multislot_concurrent` - hybrid 1-of-2 GPU-layer suffix fast
     solo vs legacy; two concurrent slots on one complete-cache context (no poison/evictions).
  7. `moe_gpu_fast_vs_fast_bit_exact_across_shard_layouts` - forced 1-shard vs 2-shard
     layer-aligned plans: all logits bit-exact (`f32::to_bits`).
  8. `moe_gpu_fast_poison_failstop_at_entry` - injected poison on complete and partial contexts:
     clear error at entry for forward/prefill/verify, position unchanged, no fast counters.
  9. `moe_gpu_fast_ineligible_partial_cache_stays_legacy` - 1-slot partial cache: not
     layer-aligned, `fast_ready` false, legacy counters nonzero, fast counters zero, evictions > 0.
  10. `moe_fast_route_kernel_boundaries_and_stress` - `n_expert=1/topk=1` with nonzero
      `router_off`; `p.topk > n_expert` clamps to effective top-k (including a tie row);
      `n_expert=512/topk=64` with a finite row and an all-NaN uniform row; `pair < p.cap` guard
      (cap=2 with 4 tokens only writes the first two pairs); 24 stress iterations x 64 tokens x
      32 experts/top-4 across finite, all-equal and NaN rows vs host semantics.
  11. `moe_fast_dims_predicate_boundaries` (CPU) - `moe_fast_dims_ok` boundary matrix: (1,1),
      (1,2 clamp), (8,99 clamp), (64,64), (128,64), (512,64) true; (512,65), (513,1), (8,0),
      (1,0), (0,0) false; constants match 512/64 kernel limits.
  12. `moe_fast_ready_gate_and_ready_transition` - complete layer-aligned cache marked with
      unsupported configs (n_expert=513, effective top-k 65, top-k 0) never publishes
      `fast_ready`/`fast_enabled`, valid config does; sequential transition with two runners:
      runner B's partial forward before completion is legacy (fast_calls 0, router/ffn counters
      > 0), runner A's 40-token prefill completes the cache and publishes `fast_ready`, then
      runner B (created before readiness, rewound) takes exact fast prefill/decode deltas vs
      legacy; rewind + replay of the same 8-token prefix is bit-exact.
  13. `moe_gpu_fast_forward_from_hidden_and_poison` - full-GPU (`first_layer == 0`)
      `forward_from_hidden` fast vs legacy over 8 CPU embedding rows with exact per-position
      fast counters and logits <=1e-4/argmax equal; poison on the fast-ready context fails
      closed at entry (position 0, counters unchanged, poisoned status reported).
- 1 engine integration test (extended assertions):
  `moe_gpu_fast_path_auto_vs_off_engine_and_default_planner` - Auto vs Off token equality,
  fast/legacy counters, complete cache slots/no evictions, Off stays zero, default planner (no
  explicit cache MiB) fits complete cache and reaches fast path; Auto prompt-cache repeat reuse,
  slot snapshot save/erase/restore reuse (cached prefix > 0, fast counters advance), and
  prompt-lookup speculative verify on a warmed Engine (speculative_rounds >= 1, tokens equal to
  plain, fast counters advance).
- 1 CLI test `moe_fast_path_flag_parses_defaults_and_rejects_invalid`: `auto`/`off` on
  `run`/`serve`, default, invalid rejection, help text.
- Server `/props` tests extended to assert `"moe_fast_path": "auto"` (no new test count).

### Limitations at Phase 2B-2 (partly superseded by Phase 2C-1 below)

- At Phase 2B-2 the complete fast path required the entire key space resident (`resident ==
  plan.keys`), so partial-cache workloads stayed on the legacy path indefinitely. Phase 2C-1
  (below) adds a layer-pinned partial prefix fast path when at least one whole layer plus one
  dynamic slot fits; partial caches too small for one whole layer still stay legacy.
- WGSL route kernel limits: `n_expert <= 512`, `topk <= 64`; larger routing dimensions stay
  legacy. Only `qwen3moe`/`mixtral` top-k softmax routing is supported.
- Fast batch path is full-GPU only (hybrid has no batch runner; hybrid suffix uses fast solo);
  MoE multi-slot MD/coordinator batching remains disabled (multi-slot runners interleave
  submissions through the queue and work on the fast path individually).
- No LFU/prefetch/prediction, disk tier (`--moe-expert-dir`), raw kernels for remaining GGML types beyond the 28 supported (legacy repacked layout variants + non-quant float/int),
  or real-architecture adapters (shared experts, sigmoid/group routing, MLA, dense lead layers,
  per-layer widths). No real MoE checkpoint benchmark is available.
- Host/legacy vs fast logits are not bit-exact (measured worst 4.334e-4 across all 58 storage
  cases x f16/int8 KV; bounds above); fast-vs-fast is bit-exact. GPU/CPU parity remains on the shared
  host routing semantics and existing tests. Models outside `moe_fast_dims_ok` (`n_expert > 512`,
  effective `topk > 64`, `topk == 0`) stay legacy; the route kernel clamps/guards are fail-safe
  only.

### Dense / paged regressions (final release `loki.exe`, RTX 4080)

Qwen2.5-0.5B-Instruct Q4_K_M, GPU f16, ctx 512, greedy, prompt `The capital of France is`:
32-token stdout bytes are identical to the saved master baseline `loki_moe_baseline.exe`
(` Paris. It is the largest city in Europe and the second largest in the world. It is also the
capital of the department of Paris. It is located in`, 296-byte UTF-16LE stdout, SHA-256
`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`). Paged smoke (16 tokens,
`--kv-page-dir <tmp> --kv-pool-mib 16`) is byte-identical to dense (158 bytes). Dense 64-token GPU
bench ctx 512 (5 runs, two trials) medians **232.05 / 233.25 tok/s** vs same-session saved-baseline
**231.73 / 229.69 tok/s** (Phase 2B-1 historical 238.72 / 233.70; cold first run excluded, warm
ranges 231.10-235.94 vs baseline 224.57-236.90 tok/s) - within run-to-run noise; dense and paged
paths are untouched by 2B-2.


## Low-bit raw GGML expert types

Status: implemented all nine requested low-bit raw expert types - `Q2_K`, `Q3_K`, `MXFP4`,
`IQ2_XXS`, `IQ2_XS`, plus `IQ2_S`, `IQ4_XS`, `IQ1_S`, `IQ1_M` - in the shared raw expert pool,
host-routed kernels, and Phase 2B-2 device-routed fast path. No real low-bit MoE checkpoint is on
disk; verification uses synthetic tiny fixtures (encoders/crafted blocks) and measures parity.

### Slot bytes and savings (synthetic fixtures, RTX-independent layout math)

For 256-value-block types at `e=512, ffe=768, n_expert=4, n_layer=2` (gate/up 2 blocks/row, down 3
blocks/row; f16 slot `2,359,296 B`; `Q4_K/Q4_K` raw slot `663,552 B`):

| Raw gate/up (+ down) | Slot bytes | vs f16 | vs Q4_K/Q4_K | Bits/value (blocks only) |
|---|---:|---:|---:|---:|
| `Q4_K`/`Q4_K` (baseline) | 663,552 | 3.56x smaller | 1.000x | 4.5 |
| `Q2_K`/`Q2_K` | 387,072 | **6.10x smaller** | **0.583x** | 2.625 |
| `Q3_K`/`Q3_K` | 507,904 | **4.65x smaller** | 0.765x | 3.4375 |
| `IQ2_XXS`/`IQ2_XXS` | 305,152 | **7.73x smaller** | 0.460x | 2.0625 |
| `IQ2_XS`/`IQ2_XS` | 342,016 | **6.90x smaller** | 0.515x | 2.3125 |
| `IQ2_S`/`IQ2_S` | 378,880 | **6.23x smaller** | 0.571x | 2.5625 |
| `IQ4_XS`/`IQ4_XS` | 626,688 | **3.76x smaller** | 0.944x | 4.25 |
| `IQ1_S`/`IQ1_S` | 231,424 | **10.19x smaller** | 0.349x | 1.5625 |
| `IQ1_M`/`IQ1_M` | 258,048 | **9.14x smaller** | 0.389x | 1.75 |
| `Q2_K`/`Q6_K` (mixed) | 581,632 | 4.06x smaller | 0.877x | mixed |
| `Q4_K`/`IQ4_XS` (mixed) | 651,264 | 3.62x smaller | 0.981x | mixed |
| `IQ2_XXS`/`IQ2_XS` (mixed) | 317,440 | 7.43x smaller | 0.478x | mixed |
| `IQ2_XXS`/`IQ2_S` (mixed) | 329,728 | 7.16x smaller | 0.497x | mixed |
| `IQ1_S`/`IQ1_M` (mixed) | 239,616 | 9.85x smaller | 0.361x | mixed |

- `MXFP4` is a 32-value/17-byte block: at `e=96, ffe=96` (3 blocks/row, 51 B rows padded to 13
  words = 52 B) slot = **14,976 B** vs f16 55,296 B (**3.69x smaller**; mixed `Q8_0` gate/up +
  `MXFP4` down 24,960 B = 2.22x smaller). Per element (4.25 bits/value; 4.33 incl. row padding) it
  is 0.963x of Q4_K's 4.5 bits/value; normalized to e=512/ffe=768, MXFP4 would be 626,688 B
  (0.944x Q4_K, 3.765x smaller than f16).
- At `e=ffe=256` (1 block per row, `moe_cache` unit-test fixture, f16 slot 393,216 B): `Q2_K`
  64,512 B, `Q3_K` 86,016 B, `IQ2_XXS` 52,224 B, `IQ2_XS` 58,368 B, `IQ2_S` 64,512 B, `IQ4_XS`
  104,448 B, `IQ1_S` 39,936 B, `IQ1_M` 43,008 B; `MXFP4` at e=96/ffe=128 is 19,840 B vs 73,728 B
  f16 (3.72x smaller). Raw slots beat packed f16 for every new type; planner/cache budgets, miss
  uploads and labels use these slot bytes automatically.

### WGSL implementation notes

- Nine new shaders: `moe_raw_q2k.wgsl` (84 B blocks), `moe_raw_q3k.wgsl` (110 B, aux scale
  shuffle), `moe_raw_mxfp4.wgsl` (17 B, E8M0 + `KVALUES_FP4`), `moe_raw_iq2_xxs.wgsl` (66 B),
  `moe_raw_iq2_xs.wgsl` (74 B), `moe_raw_iq2_s.wgsl` (82 B), `moe_raw_iq4_xs.wgsl` (136 B),
  `moe_raw_iq1_s.wgsl` (50 B), `moe_raw_iq1_m.wgsl` (56 B). Each contains host-path `gate_up` and
  `down` plus device-routed `gate_up_dev`/`down_dev` entries using the 8-row x 32-lane x 8-value
  mapping, raw card/row-word helpers, and barrier-uniform row reductions. All block offsets
  (including non-word-aligned blocks: 17 B MXFP4 blocks = 1 mod 4, and 18/22/34/50/66/74/82/110 B
  blocks = 2 mod 4) use byte/u16/u32 unaligned helpers with row-end word padding; for MXFP4 a
  3-block row is 51 B = 3 mod 4 padded to 52 B (13 words), and no block reads past row/block
  bounds beyond the full word already covered by the padded row stride.
- IQ2/IQ1/IQ3 grid and sign tables (sourced from `loki-gguf`'s quant tables) are uploaded once per
  shared `GpuMoe` context into a read-only storage buffer (`raw_tables`, now **8,480 u32 words =
  33,920 B** after the batch-2 IQ3 grids were appended; see the Batch-2 section for the full
  region map) bound at binding 6 in `moe.bgl`; the host-path and dev IQ shaders read it, other
  shaders leave it unused. Table words are built from `loki-gguf`'s
  `quant_tables::{KSIGNS_IQ2XS,IQ2XXS_GRID,IQ2XS_GRID,IQ2S_GRID,IQ1S_GRID,IQ3XXS_GRID,IQ3S_GRID}`
  (single source of truth; `quant_tables` is `pub mod` with those constants public). `GpuMoe::new`
  requires `max_storage_buffers_per_shader_stage >= 6` (act, route, pool, moe_act, moe_tmp,
  raw_tables). Planner `aux_bytes` includes `MOE_RAW_TABLES_BYTES` (33,920 B) once per shared MoE
  context (not per runner slot). Route/combine shaders keep their existing layouts; `route_bgl`
  unchanged. A CPU-only unit test checks contiguous non-overlapping table intervals (total 8,480
  words / 33,920 B), lo/hi word packing vs `grid_byte_u64` at index 0 and last, verbatim IQ3 grid
  words, and parses every IQ shader's `const *_OFF: u32 = Nu;` literals against the Rust offsets.
- `f16_at`/`unpack2x16float` is used for Q2_K d/dmin, Q3_K d, Q4_K/Q5_K/Q6_K, IQ2/IQ4 d, IQ1_S d
  and IQ1_M packed scale bits; arithmetic and association match `quant.rs` in f32 (no f16
  accumulation). `Q3_K` aux-word shuffle and signed scale minus 32 matches `quant.rs` exactly;
  `MXFP4` E8M0 special values `v<2` and `KVALUES_FP4` exact values (including signed zero cases)
  match; Q2_K scale/min order (`dl=f32(sc&15)*d`, `ml=f32(sc>>4)*dmin`, `dl*q - ml`) matches.
- `RawQuantType::ALL` now has 28 variants (15 low-bit/original + 9 batch-2 + 4 batch-3); `from_ggml`/`ggml`/
  `name`/Display cover all; explicit `--moe-expert-format raw` accepts them, `auto` resolves any
  layer-uniform supported gate/up + down combination (e.g. `Q2_K`/`Q6_K`, `Q8_0`/`MXFP4`,
  `IQ1_S`/`IQ1_M`, `Q8_K`/`IQ4_NL`, `IQ3_XXS`/`IQ3_S`), width validation uses each type's block
  size (256, 128, 64 or 32), and slot stats/labels report e.g. `IQ2_XXS/IQ2_S`, `MXFP4/MXFP4` or
  `Q8_K/IQ4_NL`. The explicit-raw error message builds its supported-types list from
  `RawQuantType::ALL` (covering all 28 names); a CPU-only exhaustive-match test checks every
  variant's name/GGML mapping and ALL membership, and Auto/Raw resolution is exercised for all 28
  types. Unsupported remaining types (only legacy repacked layout variants and non-quant
  float/int after batch-3) fall back to packed in `auto` and error in `raw`.
- Synthetic fixture support (low-bit batch; batch-2 additions below): `TinyMoeSpec::raw_moe*`
  uses existing `quant_convert` encoders for Q2_K/Q3_K/MXFP4/IQ4_XS and a deterministic
  valid-block fast fixture encoder for the exhaustive-search IQ2/IQ1 types (bounded scales,
  random valid grid/sign indices with scale nibbles cycling through 0, 1, 7, 8, 14 and 15;
  dequantized by the same CPU `quant.rs` for parity). For the low-bit batch, Q2_K/Q3_K/IQ4_XS
  fixtures (including mixed pairs containing them) seed expert weights at scale 0.5 so CPU/GPU
  accumulation-order differences stay well inside the fixed solo-parity bounds; the other
  low-bit fixtures use scale 1.0. (Batch-2 extends the fast encoder to IQ3_XXS/IQ3_S and
  conditions Q8_K/Q2_0/Q1_0 plus mixed pairs containing them at scale 0.5; see the Batch-2
  section.) For the low-bit batch, the handcrafted edge-block generator covers all nine low-bit
  types with zero-d blocks, extreme/negative Q3_K scales, IQ2 scale nibbles including 0 and 15
  (IQ2_XXS codes, IQ2_XS/IQ2_S scale bytes), MXFP4 E8M0 edge bytes 0/1/2/127/128/254/255 with
  all-zero and all-0xFF nibble patterns (254/255 use zero nibbles to keep downstream values
  finite), and patterned grid/sign/stride bytes. (Batch-2 extends the same generator to the nine
  new types with negative f16/f32 `d` blocks, IQ3 end-of-table grid probes, and odd-block
  fixtures; see the Batch-2 section.) CPU-only unit tests dequantize the handcrafted blocks for
  all nine low-bit types through `quant::dequantize_block`, verify finiteness/zero/nonzero
  coverage and the E8M0 formulas (including 254/255 with value 1.0 and 255*2 overflow), and check
  the fast IQ fixture's zero/extreme scale nibbles. Fast determinism/fixture encoding changes are
  test-only; production quantize/quant.rs untouched except exposing quant_tables constants.

### Verification and measured parity (RTX 4080 Vulkan, synthetic fixtures)

Existing bounds are unchanged (no loosening): CPU parity solo prefill <=1e-2 / decode <=1.5e-2 /
greedy >=5/6; handcrafted edge blocks <=8e-3 / <=1.5e-2 / argmax 7/7; fast all-storage sweep
<=2e-3; fast solo/hybrid/batch <=1e-4/2e-2 as documented. Measured for the new types:

- **Solo cache invariance + CPU parity (`moe_gpu_raw_all_types_solo_cache_invariance_and_cpu_parity`,
  low-bit batch dims: e=512/ffe=768 for 256-block types, e=ffe=96 for MXFP4; f16 KV; batch-2
  adds 32-block types at e=ffe=96 and odd-block Q2_0/Q1_0 fixtures):** bit-exact full vs 1-slot
  and top-k slots for every case; greedy 6/6 everywhere. Measured CPU prefill / decode max diffs
  on the final conditioned low-bit fixture set (Q2_K/Q3_K/IQ4_XS and mixed pairs containing them
  seed expert values at scale 0.5): Q2_K 0.002242 / 0.003215; Q3_K 0.002359 / 0.003382; MXFP4 0.001065 /
  0.002093; IQ2_XXS 0.001650 / 0.003275; IQ2_XS 0.001707 / 0.002906; IQ2_S 0.002055 / 0.003268;
  IQ4_XS 0.002227 / 0.003005; IQ1_S 0.002102 / 0.003557; IQ1_M 0.001892 / 0.003191. Mixed pairs
  (Q2_K/Q6_K 0.002297/0.003231; Q8_0/MXFP4 0.001539/0.001934; IQ2_XXS/IQ2_XS
  0.001915/0.003353; Q4_K/IQ4_XS 0.002348/0.003048; IQ2_XXS/IQ2_S 0.001948/0.003644; IQ1_S/IQ1_M
  0.002099/0.003114) all <=1.5e-2/greedy 6/6. For the low-bit batch the largest decode diff is
  0.003644 vs the 0.015 bound (>4x headroom); batch-2 adds fixtures up to 0.004521 decode (still
  >3.3x headroom; see the Batch-2 section). The six original raw types remain unchanged (max
  prefill 0.006620, decode 0.010135, greedy 6/6).
- **Handcrafted edge blocks vs `quant.rs` (`moe_gpu_raw_handcrafted_edge_blocks_vs_quant_dequant_all_types`,
  all 52 RAW_CASES (batch-3 values in the Batch-3 section; batch-2 list here is historical), including the extended MXFP4 E8M0/nibble
  patterns, IQ2 scale nibbles, negative-scale batch-2 blocks and IQ3 end-of-table probes):**
  low-bit batch fixtures measured prefill 0.000894-0.002176, decode max 0.001025-0.006555 (MXFP4
  with all-0xFF nibbles at E8M0 scale 128; all other low-bit fixtures <=0.003308), argmax 7/7
  everywhere (bounds 8e-3 / 1.5e-2 / 7/7); all finite. Batch-2 edge-block results are in the
  Batch-2 section.
- **Legacy batch/verify/multiwave/multishard (`moe_gpu_raw_batch_prefill_verify_all_types_and_int8_kv`,
  `moe_gpu_raw_forced_multiwave_and_multishard_all_types`):** bit-exact full vs 1-slot and forced
  wave_cap=2 / multi-shard [2,2,1] layouts for all 52 cases (28 solo types + 6 odd-block solo
  fixtures + 18 mixed pairs), both f16 and int8 KV, including CPU verify-row/chunked-prefill
  parity; raw copy tests cover exact GGUF rows + zeroed padding for all 28 types and mixed pairs.
- **Fast path dev kernels (`moe_gpu_fast_all_storage_families_and_kv_types_match_legacy`,
  `moe_gpu_fast_lowbit_hybrid_snapshot_and_poison`):** all 58 storage cases (28 raw solo types incl.
  all nine low-bit + all nine batch-2 + four batch-3 types, 4 batch-3 multi-block solo fixtures,
  10 odd-block fixtures, 13 mixed raw pairs, 3 packed) x f16/int8 KV pass with warmed complete cache, exact 2-chunk prefill/per-token decode
  fast counters, evictions 0, greedy argmax equal, worst logit diff **4.3344498e-4** (unchanged
  2e-3 bound). The hybrid/snapshot/poison
  test exercises hybrid GPU suffix (1 GPU layer) across all 22 low-bit + batch-2 + batch-3 types
  (nine low-bit + nine batch-2 + four batch-3) Auto vs Off
  (logits <=1e-4, argmax equal, exact fast counters, Off zero), plus int8-KV hybrid fast snapshot
  restore bit-exact (`assert_bits_eq`) and poison fail-stop at entry (position/counters unchanged)
  for IQ2_XXS, IQ1_M and NVFP4; batch-2 extended the Auto-vs-Off hybrid loop to its nine types and batch-3 to the final four.
- **Test counts (final merged tree):** low-bit added 1 new GPU test
  (`moe_gpu_fast_lowbit_hybrid_snapshot_and_poison`, +1 RTX skip line under no adapter) and 6
  CPU-only tests (exhaustive `RawQuantType::ALL` / name / GGML mapping, IQ table layout + WGSL
  constants, handcrafted dequant finiteness/edges, E8M0/nibble edge patterns, IQ2 scale nibbles,
  fast IQ fixture scale nibbles); batch-2 adds 2 CPU-only tests (handcrafted batch-2
  finiteness/sizes, exact edge-value blocks across all nine new types); batch-3 adds 3 CPU-only
  tests (two handcrafted-block tests + shader wiring/constants) and 1 follow-up full-scale
  (`expert_value_scale = 1.0`) RTX GPU solo parity test. Together they extend the raw
  layout/copy/solo/parity/handcrafted/batch/verify/multiwave/multishard/fast-sweep tests from 15
  to 28 raw types (batch-2: RAW_CASES 22 -> 39, fast sweep 24 -> 41; batch-3: RAW_CASES 39 -> 52,
  fast sweep 41 -> 58; `RawQuantType::ALL` 15 -> 28; table 7,712 -> 8,480 words). Workspace:
  **585 unit/integration tests passed + 2 `loki-io` doctests = 587 passing test cases, 2 ignored
  helpers** (engine 356 passed + 1 ignored; GGUF 75 passed + 1 ignored microbenchmark; CLI 13;
  tokenizer 7; registry 4; server 56; loki-io 74). RTX 4080: zero skips;
  `LOKI_GPU_ADAPTER=__no_such_adapter__`: 91 skip lines, all tests pass, and all new CPU-only
  tests run and pass without an adapter.

### Regressions (dense/paged, final release `loki.exe`)

Final post-merge (`531e332` + low-bit review) quick regression on the release binary:
Qwen2.5-0.5B-Instruct Q4_K_M, GPU f16, ctx 512, greedy, prompt `The capital of France is`:
32-token stdout bytes are identical to the saved pre-master baseline `loki_moe_baseline.exe`
(` Paris. It is the largest city in Europe and the second largest in the world. It is also the
capital of the department of Paris. It is located in`, 296-byte UTF-16LE stdout, SHA-256
`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`). Paged smoke (16 tokens,
`--kv-page-dir <tmp> --kv-pool-mib 16`) is byte-identical to dense (158 bytes). Prior full
low-bit verification also ran dense 64-token GPU bench ctx 512 (5 runs, two trials) medians
**232.96 / 234.73 tok/s** vs same-session saved-baseline **233.46 / 231.97 tok/s** (within
run-to-run noise; cold first run excluded); dense and paged paths are untouched by the low-bit
change (only raw MoE modules/table/enum/planner-aux/tests/docs changed).

### Limitations / deferred

- No real low-bit MoE checkpoint was available: all parity/slot/performance evidence is synthetic
  tiny fixtures; real-model quantization/noise and kernel throughput are not claimed. Optional
  low-bit synthetic decode/prefill bench presets were not added/run; slot-byte savings are exact
  layout math verified by tests.
- Remaining GGML types after batch-3 are only the legacy repacked SIMD-layout variants
  (`Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`, `IQ4_NL_4_4`, `IQ4_NL_4_8`, `IQ4_NL_8_8`) and non-quant
  float/int types (see the Batch-3 section; batch-2 below added the next nine types and batch-3
  the final four). Mixed gate/up or per-layer raw types still fall back to packed in `auto` and
  error in explicit `raw`.
- `MXFP4` has 32-value blocks with 17-byte blocks: rows pad to 4-byte words (51 B -> 52 B for 3
  blocks), so the exact slot saving depends on width alignment; this is reflected in the table.
- IQ1/IQ2/IQ3 grid decode is correctness-first per-lane lookup in f32 (not block-dot/SIMD WGSL);
  the table buffer adds one read-only storage binding (6) to `moe.bgl` and requires the GPU to
  expose at least 6 storage buffers per compute stage. No real-architecture adapters, disk tier,
  or non-qwen3moe/mixtral routing.

## Batch-2 raw GGML expert types (24 total at that point; 28 after Batch-3)

Status: implemented the nine additional raw expert types - `Q4_1`, `Q5_1`, `Q8_1`, `Q8_K`,
`Q2_0`, `Q1_0`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S` - in the shared raw expert pool, host-routed kernels,
and Phase 2B-2 device-routed fast path, bringing `RawQuantType::ALL` to **24** at that point
(28 after the four batch-3 types below). All nine decode
exactly per `loki-gguf`'s `quant.rs` in WGSL; the binding-6 table buffer is extended with the IQ3
grids. No real MoE checkpoint is on disk: every parity/slot/speed number below is synthetic.

### Slot bytes and savings (synthetic fixtures, RTX-independent layout math)

For 256-value and larger-block types at `e=512, ffe=768, n_expert=4, n_layer=2` (gate/up 2
blocks/row for 256-value blocks, down 3 blocks/row; f16 slot `2,359,296 B`; `Q4_K/Q4_K` raw slot
`663,552 B`). Row words `ceil(row_bytes/4)`; slot = `4 * (2*768*row_words_embd + 512*row_words_ff)`.

| Raw gate/up (+ down) | Gate row B (words) | Down row B (words) | Slot bytes | vs f16 | vs Q4_K/Q4_K | Bits/value (blocks only) |
|---|---:|---:|---:|---:|---:|---:|
| `Q4_K`/`Q4_K` (baseline) | 288 (72) | 432 (108) | 663,552 | 3.56x smaller | 1.000x | 4.5 |
| `Q4_1`/`Q4_1` | 320 (80) | 480 (120) | 737,280 | **3.20x smaller** | 1.111x | 5.0 |
| `Q5_1`/`Q5_1` | 384 (96) | 576 (144) | 884,736 | **2.67x smaller** | 1.333x | 6.0 |
| `Q8_1`/`Q8_1` | 576 (144) | 864 (216) | 1,327,104 | **1.78x smaller** | 2.000x | 9.0 |
| `Q8_K`/`Q8_K` | 584 (146) | 876 (219) | 1,345,536 | **1.75x smaller** | 2.028x | 9.125 |
| `Q2_0`/`Q2_0` | 144 (36) | 216 (54) | 331,776 | **7.11x smaller** | 0.500x | 2.25 |
| `Q1_0`/`Q1_0` | 72 (18) | 108 (27) | 165,888 | **14.22x smaller** | 0.250x | 1.125 |
| `IQ4_NL`/`IQ4_NL` | 288 (72) | 432 (108) | 663,552 | **3.56x smaller** | 1.000x | 4.5 |
| `IQ3_XXS`/`IQ3_XXS` | 196 (49) | 294→296 (74) | 452,608 | **5.21x smaller** | 0.682x | 3.0625 |
| `IQ3_S`/`IQ3_S` | 220 (55) | 330→332 (83) | 507,904 | **4.65x smaller** | 0.765x | 3.4375 |
| `Q8_K`/`IQ4_NL` (mixed) | 584 (146) | 432 (108) | 1,118,208 | 2.11x smaller | 1.685x | mixed |
| `Q2_0`/`Q1_0` (mixed) | 144 (36) | 108 (27) | 276,480 | 8.53x smaller | 0.417x | mixed |
| `IQ3_XXS`/`IQ3_S` (mixed) | 196 (49) | 330→332 (83) | 471,040 | 5.01x smaller | 0.710x | mixed |

- 32-value-block types at `e=96, ffe=96` (3 blocks/row, f16 slot `55,296 B`): `Q4_1`/`Q4_1`
  **17,280 B** (60 B = 15 words/row, 3.20x smaller), `Q5_1`/`Q5_1` **20,736 B** (72 B = 18 words,
  2.67x), `Q8_1`/`Q8_1` **31,104 B** (108 B = 27 words, 1.78x), `IQ4_NL`/`IQ4_NL` **16,128 B**
  (54 B -> 14 words = 56 B with 2 B row padding, 3.43x; at aligned e=512/ffe=768 it is 663,552 B
  = 3.56x, equal to Q4_K bytes), mixed `Q4_1`/`Q5_1` **18,432 B** (3.00x).
- At `e=ffe=256` (`moe_cache` unit-test fixture, f16 slot `393,216 B`): `Q4_1` 122,880 B, `Q5_1`
  147,456 B, `Q8_1` 221,184 B, `Q8_K` 224,256 B, `Q2_0` 55,296 B, `Q1_0` 27,648 B, `IQ4_NL`
  110,592 B, `IQ3_XXS` 76,800 B, `IQ3_S` 86,016 B (all smaller than f16; raw slots beat packed
  f16 for every supported type and the planner/cache/labels use these bytes automatically).
- Odd-block padded-row fixtures: `raw-q2_0-3blk-odd` at e=ffe=192 (3 Q2_0 blocks/row, 54 B ->
  14 words = 56 B with 2 B padding) slot 32,256 B vs f16 221,184 B (6.86x); `raw-q1_0-3blk-odd`
  at e=ffe=384 (3 Q1_0 blocks/row, 54 B -> 56 B) slot 64,512 B vs f16 884,736 B (13.71x); mixed
  Q2_0/Q1_0 3-block at e=192/ffe=384 slot 53,760 B vs f16 442,368 B (8.23x); mixed Q2_0/Q1_0
  1-block at e=64/ffe=128 (18 B -> 5 words = 20 B with 2 B padding each) slot 6,400 B vs f16
  49,152 B (7.68x).
- Word padding math verified in `moe_cache` unit tests for 1/2/3-block rows: 18 B blocks pad 1
  block to 5 words (20 B), 2 blocks = 9 words exact, 3 blocks = 14 words (56 B) for `IQ4_NL`
  (32-value), `Q2_0` (64-value: 64/128/192 columns) and `Q1_0` (128-value: 128/256/384 columns);
  `Q4_1` 20 B (5/10/15 words), `Q5_1` 24 B (6/12/18), `Q8_1` 36 B (9/18/27), `Q8_K` 292 B = 73
  words (73/146/219), `IQ3_XXS` 98 B (25/49/74 words; 294 B -> 296 B), `IQ3_S` 110 B (28/55/83
  words; 330 B -> 332 B). Raw copy tests verify exact row bytes and zeroed padding for all nine
  types (e.g. `IQ4_NL` 54 B -> 14 words at e=96; `Q8_K` 584/876 B; `IQ3_XXS` 196 B/294 B;
  `IQ3_S` 220 B/330 B) and mixed pairs.

### WGSL implementation notes

- Nine new shaders (same four entry points `gate_up`/`down`/`gate_up_dev`/`down_dev`, 64-byte
  `MoeRawParams`/`DevParams`, 8 rows x 32 lanes x 8 values, 6 barriers, uniform control flow):
  `moe_raw_q4_1.wgsl` (20 B: f16 d/m + nibbles, `q*d+m`), `moe_raw_q5_1.wgsl` (24 B: d/m + u32
  `qh` + nibbles, high bit `qh[l+k]`), `moe_raw_q8_1.wgsl` (36 B: f16 d, f16 `s` ignored, 32 i8),
  `moe_raw_q8_k.wgsl` (292 B = 73 words: f32 d via `bitcast<f32>(u32_at)`, 256 i8, 16 i16 bsums
  ignored), `moe_raw_q2_0.wgsl` (18 B: 64 2-bit codes read as one u16 per lane, `(q-1)*d`),
  `moe_raw_q1_0.wgsl` (18 B: 128 sign bits, one byte per lane, `bit ? +d : -d`),
  `moe_raw_iq4_nl.wgsl` (18 B: inline `KVALUES_IQ4NL` table), `moe_raw_iq3_xxs.wgsl` (98 B:
  binding-6 `IQ_SIGNS_OFF=0`, `IQ3XXS_OFF=7712`; `db=d*(0.5+(aux>>28))*0.5`, 4-byte grid words),
  `moe_raw_iq3_s.wgsl` (110 B: binding-6 `IQ3S_OFF=7968`, 9-bit indices from qs + qh bits,
  `db=d*(1+2*sc)`).
- Shared helpers `byte_at`/`u16_at`/`u32_at`/`f16_at` handle 2-mod-4 block offsets and row-end
  word padding; all new `u16_at` helpers fast-case `sh == 0` (low half), `sh == 8` (middle two
  bytes) and `sh == 16` (high half) of the current word, so only `sh == 24` reads `pool[w+1]`.
  This keeps `Q2_0` u16 reads inside the padded row for every block count (e.g. even 2-block
  rows = 36 B = 9 words where the last byte offset is 34, and odd 1/3-block rows). Block bases
  are exact byte strides (`bo = b * block_bytes`), and no read passes the row's padded word
  count. `dot8_pair`/`dot8` take only `(row, x_base, gidx)` and derive all intra-block offsets
  from `gidx` (no redundant `lane` parameter): Q4_1/Q5_1/Q8_1/Q8_K/IQ4_NL load 8 consecutive
  payload bytes as two `u32` loads (`u32_at` at +0 and +4; Q8_K reads its f32 `d` the same way);
  Q2_0 loads a single `u16_at` (eight 2-bit codes from two qs bytes); Q1_0 loads a single
  `byte_at` (eight sign bits from one qs byte); IQ3_XXS/IQ3_S read index/sign/scale bytes with
  `byte_at`/`u32_at` and per-lane u32 grid words from binding-6 tables in f32.
- Binding-6 table buffer layout (`raw_iq2_table_words`, now **8,480 u32 words = 33,920 B**;
  `MOE_RAW_TABLES_BYTES = 33_920`, asserted equal to `MOE_RAW_IQ2_TABLE_WORDS * 4`; planner
  `aux_bytes` includes it once per shared MoE context):

| Region | Words [start, end) | Length |
|---|---|---:|
| `KSIGNS_IQ2XS` (4 bytes/word) | [0, 32) | 32 |
| `IQ2_XXS_GRID` lo / hi | [32, 288) / [288, 544) | 256 + 256 |
| `IQ2_XS_GRID` lo / hi | [544, 1056) / [1056, 1568) | 512 + 512 |
| `IQ2_S_GRID` lo / hi | [1568, 2592) / [2592, 3616) | 1024 + 1024 |
| `IQ1_S_GRID` lo / hi | [3616, 5664) / [5664, 7712) | 2048 + 2048 |
| `IQ3XXS_GRID` (u32 entries, `MOE_RAW_IQ3XXS_OFF`) | [7712, 7968) | 256 |
| `IQ3S_GRID` (u32 entries, `MOE_RAW_IQ3S_OFF`) | [7968, 8480) | 512 |

  `loki-gguf::quant_tables::IQ3XXS_GRID`/`IQ3S_GRID` are now `pub` and copied verbatim into the
  buffer; the CPU-only table test checks 11 contiguous non-overlapping intervals, exact offsets
  (0, 32, 288, 544, 1056, 1568, 2592, 3616, 5664, 7712, 7968), total 8,480 words / 33,920 B,
  source lengths (128 sign bytes, 256/512/1024/2048 u64 grids, 256/512 u32 IQ3 grids), lo/hi
  packing vs `grid_byte_u64` and verbatim IQ3 words vs `grid_byte_u32`, and parses every IQ
  shader's `const *_OFF: u32 = Nu;` literals (now including `IQ3XXS_OFF` and `IQ3S_OFF`) against
  the Rust offsets. `GpuMoe::new` keeps the `>= 6` storage-buffers-per-shader-stage requirement
  (binding 6 is the sixth buffer; no new binding was added).
- `RawQuantType::ALL` had 24 variants after batch-2 (`Q4_1`, `Q5_1`, `Q8_1`, `Q8_K`, `Q2_0`,
  `Q1_0`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S` appended) and has 28 after batch-3; `from_ggml`/`ggml`/
  `name`/Display, layout width gates (32/64/128/256-value block sizes), auto/explicit resolution,
  slot stats and labels, and the explicit-`raw` error list (built from ALL, checked to name all
  28 types) cover them; mixed pairs `Q4_1/Q5_1`, `Q8_K/IQ4_NL`, `Q2_0/Q1_0`, `IQ3_XXS/IQ3_S`
  resolve automatically.
- Synthetic fixture support: `TinyMoeSpec::raw_moe` selects e=ffe=256 for any block size > 32
  (Q8_K/IQ3 256, Q1_0 128, Q2_0 64) and e=64/ffe=128 otherwise; production `quant_convert`
  encoders build Q4_1/Q5_1/Q8_1/Q8_K/Q2_0/Q1_0/IQ4_NL fixtures; a deterministic fast valid-block
  encoder was added for the exhaustive-search IQ3_XXS/IQ3_S types (bounded f16 scales, random
  valid grid indices/sign bytes, scale codes/nibbles cycling 0,1,7,8,14,15; decoded by the same
  CPU `quant.rs` for parity). `Q8_K`/`Q2_0`/`Q1_0` fixtures (and mixed pairs containing them)
  seed expert weights at scale 0.5 like Q2_K/Q3_K/IQ4_XS so parity keeps >=3x headroom; all other
  new fixtures use 1.0. Handcrafted edge blocks (zero-d every 4th block, negative f16/f32 `d`
  when `block_idx % 8 == 4`, all-zero/all-0xFF nibbles and sign bits, min/max i8, extreme bsums
  ignored, IQ3 scale codes/nibbles 0..15, deterministic IQ3 grid indices 0/1 plus end-of-table
  probes `IQ3XXS_GRID[255]` at `block_idx % 8 == 0`, `IQ3S_GRID[511]` at `% 8 == 0` and
  `IQ3S_GRID[256]` at `% 8 == 1` [table word 8,479], sign-table 0x81) are independent of the
  encoders and chosen with small scales (Q8_K d=0.00015, IQ3_XXS d=0.00004, IQ3_S d=0.00003) so
  row magnitudes stay comparable and finite. Q2_0/Q1_0 block bytes include a block-group XOR
  tweak so adjacent rows are not short-period repeats (without it the handcrafted Q2_0/Q1_0
  gate/up rows produced period-2 activations orthogonal to the Q1_0 down rows, zeroing the down
  output and making mixed Q2_0/Q1_0 coincide with solo Q1_0). Full-scale direct checks are not
  needed: handcrafted blocks independently cover structural edges and the WGSL decode is verified
  exact vs `quant.rs`.
- CPU-only tests added in this batch (both run under `LOKI_GPU_ADAPTER=__no_such_adapter__`):
  `handcrafted_batch2_blocks_dequantize_finite_and_sizes` (all nine types across 18 block phases:
  exact `type_size`, finite, includes all-zero and nonzero outputs, asserts every `idx % 8 == 4`
  block has the f16/f32 scale sign bit set and decodes nonzero) and
  `handcrafted_batch2_edge_blocks_exact_values` (exact `quant::dequantize_block` values for
  Q4_1 d/m/nibbles, Q5_1 qh split, Q8_1 ignoring `s`, Q8_K ignoring bsums, Q2_0 codes 0..3, Q1_0
  sign bits, IQ4_NL full table, IQ3_XXS scale/sign/grid combinations, IQ3_S scale nibble/qh-bit
  indexing; negative-f16/f32-`d` exact checks for all nine types; deterministic IQ3 end-of-table
  probes against `IQ3XXS_GRID[255]`, `IQ3S_GRID[511]` and `IQ3S_GRID[256]`). Existing CPU-only tests were extended: exhaustive `RawQuantType::ALL`/name/GGML
  mapping (28), slot layout 1/2/3-block padding and concrete sizes for all types, unaligned
  width rejection per block size, Auto+Raw resolution over all 28 and explicit-raw error names,
  raw copy exact rows/padding for all nine types, IQ table layout/WGSL constants (11 regions,
  8,480 words), fast IQ fixture scale-nibble coverage (IQ3_XXS/IQ3_S).

### Verification and measured parity (RTX 4080 Vulkan, synthetic fixtures)

`RAW_CASES` is now 52 (batch-2 had 39: 26 solo-type fixtures incl. Q2_0/Q1_0 odd-block plus 13
mixed pairs; batch-3 adds 4 solo types, 3 mixed pairs and 6 odd-block fixtures). Bounds are
unchanged: solo prefill <=1e-2, decode <=1.5e-2, greedy
>=5/6 (near-tie rule); handcrafted edge <=8e-3 / <=1.5e-2 / argmax 7/7; fast all-storage sweep
<=2e-3; hybrid fast suffix <=1e-4. Measured solo parity (f16 KV, full vs 1-slot/top-k cache
invariance bit-exact, greedy 6/6 everywhere):

| Fixture | Fixture dims | Slot bytes | vs f16 | CPU prefill max diff | CPU decode max diff | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `Q4_1`/`Q4_1` | 32-block e96/ffe96 | 17,280 | 3.20x | 0.001397 | 0.002099 | 6/6 |
| `Q5_1`/`Q5_1` | 32-block e96/ffe96 | 20,736 | 2.67x | 0.001681 | 0.002265 | 6/6 |
| `Q8_1`/`Q8_1` | 32-block e96/ffe96 | 31,104 | 1.78x | 0.001511 | 0.002125 | 6/6 |
| `IQ4_NL`/`IQ4_NL` | 32-block e96/ffe96 | 16,128 | 3.43x | 0.001173 | 0.002319 | 6/6 |
| `Q4_1`/`Q5_1` (mixed) | 32-block e96/ffe96 | 18,432 | 3.00x | 0.001533 | 0.001972 | 6/6 |
| `Q8_K`/`Q8_K` | 256-block e512/ffe768 | 1,345,536 | 1.75x | 0.002289 | 0.002864 | 6/6 |
| `Q2_0`/`Q2_0` | 64-block e512/ffe768 | 331,776 | 7.11x | 0.003087 | 0.004521 | 6/6 |
| `Q1_0`/`Q1_0` | 128-block e512/ffe768 | 165,888 | 14.22x | 0.002233 | 0.003061 | 6/6 |
| `Q2_0`/`Q1_0` (mixed) | e512/ffe768 | 276,480 | 8.53x | 0.002827 | 0.003677 | 6/6 |
| `IQ3_XXS`/`IQ3_XXS` | 256-block e512/ffe768 | 452,608 | 5.21x | 0.001859 | 0.003291 | 6/6 |
| `IQ3_S`/`IQ3_S` | 256-block e512/ffe768 | 507,904 | 4.65x | 0.001803 | 0.003414 | 6/6 |
| `IQ3_XXS`/`IQ3_S` (mixed) | 256-block e512/ffe768 | 471,040 | 5.01x | 0.001895 | 0.003462 | 6/6 |
| `Q8_K`/`IQ4_NL` (mixed) | e512/ffe768 | 1,118,208 | 2.11x | 0.002295 | 0.002794 | 6/6 |
| `Q2_0`/`Q2_0` 3-block odd | e192/ffe192 (54->56 B rows) | 32,256 | 6.86x | 0.001903 | 0.001986 | 6/6 |
| `Q1_0`/`Q1_0` 3-block odd | e384/ffe384 (54->56 B rows) | 64,512 | 13.71x | 0.001953 | 0.002873 | 6/6 |
| `Q2_0`/`Q1_0` 3-block odd | e192/ffe384 | 53,760 | 8.23x | 0.001778 | 0.002133 | 6/6 |
| `Q2_0`/`Q1_0` 1-block odd | e64/ffe128 (18->20 B rows) | 6,400 | 7.68x | 0.000949 | 0.000964 | 6/6 |

All new-type fixtures (including the odd-block padded-row fixtures): prefill 0.000949-0.003087
(<=1e-2, ~3.2x headroom), decode 0.000964-0.004521 (<=1.5e-2, ~3.3x headroom); the conditioned
Q8_K/Q2_0/Q1_0 fixtures halved
their initial decode diffs (Q8_K 0.00967 -> 0.00286, Q2_0 0.00966 -> 0.00452, Q1_0 0.00649 ->
0.00306, Q2_0/Q1_0 mixed 0.01414 -> 0.00368, Q8_K/IQ4_NL mixed 0.00910 -> 0.00279) and bring
every new type under the <=~0.008 decode / <=~0.005 prefill target. Unconditioned low-bit/original
types are unchanged.

- **Handcrafted edge blocks vs `quant.rs` (batch-2 39 `RAW_CASES`; fresh RTX 4080 rerun with the
  negative-scale and IQ3 end-of-table probes, de-periodized Q2_0/Q1_0 blocks and odd-block
  fixtures):** batch-2/new-type fixtures measured prefill 0.000897-0.002325, decode max
  0.000849-0.003510, argmax 7/7 everywhere (bounds 8e-3 / 1.5e-2 / 7/7), all finite:
  Q4_1 0.0011053979 / 0.0014858246; Q5_1 0.0010479987 / 0.0015772879; Q8_1 0.0013325214 /
  0.0017417073; IQ4_NL 0.0010794997 / 0.0015292764; mixed Q4_1/Q5_1 0.0010328889 /
  0.0014387965; Q8_K 0.0016677678 / 0.0033878088; Q2_0 0.0016989708 / 0.0030312538; Q1_0
  0.0018697977 / 0.0034211874; mixed Q2_0/Q1_0 0.0019205809 / 0.0035102367; IQ3_XXS
  0.0019754171 / 0.003030777; IQ3_S 0.001926437 / 0.0030226707; mixed IQ3_XXS/IQ3_S
  0.0018845797 / 0.0028414726; mixed Q8_K/IQ4_NL 0.0017595291 / 0.0027148724; odd-block
  3-block Q2_0 0.0019598007 / 0.0017746687; odd-block 3-block Q1_0 0.0018453598 / 0.0027486086;
  odd-block 3-block mixed Q2_0/Q1_0 0.0023245811 / 0.0017677844; odd-block 1-block mixed
  Q2_0/Q1_0 0.0008967519 / 0.00084865093. (Handcrafted blocks cover structure/edges
  independently of the encoders; the WGSL decode is verified exact against `quant.rs`.)
- **Legacy batch/verify/multiwave/multishard** tests iterate all 52 `RAW_CASES`: bit-exact full
  vs 1-slot caches, chunked 40-token batch prefill + `verify_tokens` rows 1..=8 with f16 and int8
  KV, forced `wave_cap=2`, forced multi-shard `[2,2,1]`, raw mixed hybrid + int8 KV snapshot,
  poison fail-stop all pass.
- **Fast path sweep (`moe_gpu_fast_all_storage_families_and_kv_types_match_legacy`):** 58 storage
  cases (28 raw solo types incl. batch-2/batch-3, 4 batch-3 multi-block solo fixtures, 10 odd-block
  fixtures, 13 mixed pairs, 3 packed) x f16/int8 KV pass with exact prefill/decode counters, evictions 0, argmax
  equal; worst logit diff remains **4.3344498e-4** (2e-3 bound). `moe_gpu_fast_lowbit_hybrid_snapshot_and_poison` now loops all
  nine new types (hybrid GPU suffix Auto vs Off logits <=1e-4, argmax equal, exact fast counters,
  Off zero, evictions 0) in addition to the prior nine low-bit types.
- **Test counts (final merged tree):** workspace **585 unit/integration tests + 2 `loki-io` doctests = 587
  passing test cases, 2 ignored helpers** (engine 356 passed + 1 ignored; GGUF 74 unit + 1
  integration = 75 passed + 1 ignored microbenchmark; CLI 13; tokenizer 7; registry 4; serve 56;
  loki-io 74). RTX 4080: zero skips; `LOKI_GPU_ADAPTER=__no_such_adapter__`: all 587 pass with 91
  skip lines, including the new CPU-only batch-2 tests and the later batch-3/2C-1 tests.
- **Regressions (dense/paged, final release `loki.exe`):** Qwen2.5-0.5B-Instruct Q4_K_M, GPU
  f16, ctx 512, greedy, prompt `The capital of France is`: 32-token stdout is byte-identical to
  the saved baseline (296-byte UTF-16LE stdout, SHA-256
  `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`). Paged 16-token smoke
  (`--kv-page-dir <tmp> --kv-pool-mib 16`) is byte-identical to dense (158 bytes, SHA-256
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`). Dense and paged paths were
  not modified (only raw MoE enum/layout/table/shaders/tests/docs changed).

### Limitations / deferred

- No real batch-2/type checkpoint exists on disk: all parity/slot evidence is synthetic tiny
  fixtures; real-model quantization noise and kernel throughput are not claimed. No synthetic
  batch-2 decode/prefill benchmark preset was added or run.
- Remaining GGML types after batch-3 (below) are only the legacy repacked SIMD-layout variants
  (`Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`, `IQ4_NL_4_4`, `IQ4_NL_4_8`, `IQ4_NL_8_8`) and non-quant
  float/int types; mixed gate/up raw types and per-layer mixed raw types still fall back to
  packed in `auto` and error in explicit `raw`.
- 18 B blocks (`IQ4_NL`, `Q2_0`, `Q1_0`) and 98/110 B IQ3 blocks are not 4-aligned: rows pad to
  whole words (e.g. 54 B -> 56 B for 3 IQ4_NL blocks, 54 B -> 56 B for 3 Q2_0/Q1_0 blocks and
  18 B -> 20 B for 1-block Q2_0/Q1_0 rows, 294 B -> 296 B and 330 B -> 332 B for 3 IQ3 blocks),
  so exact savings depend on width alignment; all formulas/tables above include padding. GPU
  parity fixtures include odd-block 3-block and 1-block Q2_0/Q1_0 rows so row-end padding is
  exercised on both legacy and fast paths with f16/int8 KV.
- Q8_1 (9 bits/value) and Q8_K (9.125 bits/value) beat f16 by only 1.75-1.78x and are larger than
  Q4_K; they are supported for format coverage (e.g. Q8_K-used K-quant models), not for maximum
  compression. `Q8_1`'s `s` field and `Q8_K`'s `bsums` are ignored for dequantization (matching
  `quant.rs`). IQ3 grid decode is correctness-first per-lane table lookup in f32 (not block-dot
  WGSL); no real-architecture adapters, disk tier, or non-qwen3moe/mixtral routing.

# Batch-3 raw GGML expert types (28 total)

Status: implemented the final four standard GGML raw expert types - `TQ1_0` (256 values / 54 B),
`TQ2_0` (256 / 66 B), `NVFP4` (64 / 36 B), `PTQ1_0` (128 / 28 B) - in the shared raw expert
pool, host-routed kernels, and Phase 2B-2 device-routed fast path, bringing `RawQuantType::ALL`
to **28**. All four decode exactly per `loki-gguf`'s `quant.rs` in WGSL. **No binding-6 table
changes are needed**: ternary trits are computed arithmetically (`trit_value` / pow3) and NVFP4
embeds the 16-entry E2M1 table plus the UE4M3 scale math in WGSL, so the shared table buffer
stays **8,480 u32 words = 33,920 B** (`MOE_RAW_TABLES_BYTES`, planner aux, and `moe.bgl` binding 6
unchanged; the `>= 6` storage-buffers-per-stage requirement still applies). Remaining GGML types
are now only the legacy repacked SIMD-layout variants (`Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`,
`IQ4_NL_4_4`, `IQ4_NL_4_8`, `IQ4_NL_8_8`, layout variants of `Q4_0`/`IQ4_NL`) and non-quant
float/int types. All evidence is synthetic; no real checkpoint exists on disk.

### Slot bytes and savings (layout math)

Raw block sizes/bytes: `TQ1_0` 256/54 (1.6875 b/v), `TQ2_0` 256/66 (2.0625 b/v), `NVFP4` 64/36
(4.5 b/v), `PTQ1_0` 128/28 (1.75 b/v). Row layout is unchanged:
`raw_row_bytes = (cols / block_size) * block_bytes`, `row_words = ceil(raw_row_bytes / 4)`
(zero-filled row-end padding), `slot_bytes = 4 * (2*ffe*row_words_embd + e*row_words_ff)`; packed
f16 = `6*e*ffe` bytes.

At `e=512, ffe=768` (fixture gate/up 2 blocks for 256-value types / 4 or 8 blocks for
PTQ1_0/NVFP4, down 3 / 6 or 12 blocks; f16 slot `2,359,296 B`):

| Raw gate/up (down) | Gate row B (words) | Down row B (words) | Slot bytes | vs f16 | Notes |
|---|---|---:|---:|---:|---|
| `TQ1_0`/`TQ1_0` | 2x54 = 108 (27, exact) | 3x54 = 162 (41, 164 B) | 249,856 | 9.44x | 2 B row padding on down rows |
| `TQ2_0`/`TQ2_0` | 2x66 = 132 (33, exact) | 3x66 = 198 (50, 200 B) | 305,152 | 7.73x | 2 B row padding on down rows |
| `NVFP4`/`NVFP4` | 8x36 = 288 (72, exact) | 12x36 = 432 (108, exact) | 663,552 | 3.56x | 36 B is 4-aligned: no padding |
| `PTQ1_0`/`PTQ1_0` | 4x28 = 112 (28, exact) | 6x28 = 168 (42, exact) | 258,048 | 9.14x | 28 B is 4-aligned: no padding |
| `TQ1_0`/`PTQ1_0` (mixed) | 108 (27) | 168 (42) | 251,904 | 9.37x | all rows exact |
| `NVFP4`/`TQ2_0` (mixed) | 288 (72) | 198 (50) | 544,768 | 4.33x | TQ2_0 down 2 B pad |
| `PTQ1_0`/`NVFP4` (mixed) | 112 (28) | 432 (108) | 393,216 | 6.00x | all rows exact |

At `e=ffe=256` (planner/cache unit-test geometry; 1 block/row for TQ1_0/TQ2_0, 2 for PTQ1_0, 4
for NVFP4; f16 slot `393,216 B`): `TQ1_0` 54 B -> 14 words (56 B), slot **43,008 B** (9.14x);
`TQ2_0` 66 B -> 17 words (68 B), slot **52,224 B** (7.53x); `NVFP4` 144 B = 36 words, slot
**110,592 B** (3.56x); `PTQ1_0` 56 B = 14 words, slot **43,008 B** (9.14x). (The batch-2 32-value
`e=96` geometry does not apply to batch-3 block sizes 64/128/256: widths must be block-aligned;
odd-block padding is exercised at e/ffe 128-768 instead.)

Odd-block fixtures (row padding effects explicit):
- `TQ1_0` 3-block e=ffe=768: 162 -> 164 B (41 words, 2 B zero padding): slot 377,856 B vs f16
  3,538,944 B (9.37x).
- `TQ2_0` 3-block e=ffe=768: 198 -> 200 B (50 words, 2 B padding): slot 460,800 B vs 3,538,944 B
  (7.68x).
- mixed `TQ1_0`/`TQ2_0` 1-block e=ffe=256: 54 -> 56 B (14 words) gate + 66 -> 68 B (17 words)
  down, slot 46,080 B vs 393,216 B (8.53x).
- `PTQ1_0` 1-block e=ffe=128: 28 B = 7 words exact, slot 10,752 B vs 98,304 B (9.14x).
- `NVFP4` 3-block e=ffe=192: 108 B = 27 words exact, slot 62,208 B vs 221,184 B (3.56x).
- mixed `NVFP4`/`PTQ1_0` e=192/ffe=128 (3 gate blocks / 1 down block): 108 B = 27 words +
  28 B = 7 words, slot 33,024 B vs 147,456 B (4.47x).

### WGSL implementation notes

- Four new shaders: `moe_raw_tq1_0.wgsl`, `moe_raw_tq2_0.wgsl`, `moe_raw_nvfp4.wgsl`,
  `moe_raw_ptq1_0.wgsl`. Each has host `gate_up`/`down` and device-routed `gate_up_dev`/`down_dev`
  entry points, the unchanged 64-byte `MoeRawParams`/`DevParams`, 8 rows x 32 lanes x 8 values per
  workgroup, 6 barriers and uniform control flow. `chunks = (cols + 255) >> 8`; a lane's `gidx`
  maps to block `gidx >> block_shift` and intra-block start `gidx & (block_size-1)` (block 256 =
  one block per chunk, PTQ1_0 block 128 = two blocks, NVFP4 block 64 = four blocks). `dot8_pair`
  and `dot8` take only `(row(s), x_base, gidx)` (no redundant `lane` parameter).
- Helpers match batch-2 conventions: `byte_at`, `u16_at` with `sh == 0/8/16` fast cases (only
  `sh == 24` reads `pool[w+1]`), `u32_at` with `sh == 0` fast case, `f16_at` via
  `unpack2x16float`. Block bases are exact `bo = b * block_bytes`; row-end word padding is zeroed,
  and all reads stay inside the padded row (including 2-mod-4 TQ1_0/TQ2_0 blocks and unaligned
  row starts).
- `TQ1_0` (54 B): `qs[48]` at 0..48, `qh[4]` at 48..52, `d` f16 at 52..54. Stage 1 (`r < 160`:
  5 pow3 positions x 32 values) and stage 2 (`r < 240`: 5 x 16 values) load 8 `qs` bytes per lane
  as two `u32_at` loads and apply one pow3 per lane group; tail (`r >= 240`: 4 pow3 x 4 `qh`
  values) reads `qh` with `byte_at` and precomputes `p_lo = pow3_at(u >> 2)` / `p_hi =
  pow3_at((u >> 2) + 1)` once per 8-value lane chunk, selecting `select(p_hi, p_lo, k < 4)` per
  value. `pow3_at` is an if-chain (1,3,9,27,81) used by the stages; `trit_value` is
  `q = (byte * p) & 0xff; xi = (q * 3) >> 8; (xi - 1)` as f32, matching `quant.rs` including
  wrapping-u8 products, all-zero/all-0xFF bytes and 0x80 zero-trit bytes.
- `TQ2_0` (66 B): `qs[64]` at 0..64, `d` f16 at 64..66. Two 32-byte chunks x four 2-bit planes;
  lane picks `l = (r >> 5) & 3`, `chunk = r >> 7`, `m = r & 31`, loads 8 bytes with two `u32_at`
  loads at `bo + chunk*32 + m`, and extracts `((byte >> (2*l)) & 3) - 1` times `d`.
- `NVFP4` (36 B): four UE4M3 sub-block scale bytes at 0..4, 32 nibble bytes at 4..36 (4
  sub-blocks of 16; low nibble -> values j 0..7, high nibble -> j+8). One `byte_at` scale read per
  lane (`s = r >> 4`), `shift = select(0, 4, (r & 8) != 0)`, two `u32_at` loads of the
  sub-block's 8 bytes. `ue4m3_scale` matches `quant.rs::ue4m3_to_fp32`: `x == 0 || x == 0x7F ->
  0`; `e = (x >> 3) & 0xF`; subnormal `man * 2^-10`; normal `(1 + man/8) * 2^(e-8)` built by
  bitcasting `(117 << 23)` / `((e + 119) << 23)`. `fp4_value` indexes a module-scope
  `var<private> KVALUES_FP4: array<f32, 16>` lookup table (`0,1,2,3,4,6,8,12` and negated
  `0,-1,-2,-3,-4,-6,-8,-12`; code 8 is +0.0), replacing the 7-branch magnitude if-chain;
  `var<private>` (not `const`) is required because naga rejects runtime indexing of const arrays
  ("The expression may only be indexed by a constant"). `ue4m3_scale` remains computed per lane
  sub-block (once for gate and once for up in `dot8_pair`, shared over the lane's 8 values; once
  in `dot8`). CPU-only exact tests cover independent E4M3 anchors 0x00/0x01/0x07/0x08/0x38/0x40/
  0x78/0x7E/0x7F/0x80/0x81/0xFF, extreme 0xFF * code 7 = 2880, and nonzero sparse edge phases.
- `PTQ1_0` (28 B): `qs[24]` at 0..24, `qh[2]` at 24..26, `d` f16 at 26..28. Stage 16
  (`r < 80`: `qs[0..16)` x 5 pow3 x 16 values), stage 8 (`r < 120`: `qs[16..24)` x 5 x 8), tail
  `qh[0..2)` x 4 pow3 (1,3,9,27) = 8 values with the constant `select` chain
  `select(select(27, 9, k < 6), select(3, 1, k < 2), k < 4)` for `p3` (no per-value `pow3_at`).
  Stage loads use two `u32_at`; tail uses `byte_at`
  (word aligned block bases, `bo = b * 28`). Same `trit_value` as TQ1_0.
- Performance posture: these low-risk tail/LUT simplifications were re-verified bit-exact through
  the solo/handcrafted parity and 58-case fast sweep (numbers below unchanged); the kernels remain
  correctness-first per-element f32 decode (not block-dot/SIMD WGSL), and kernel throughput is
  unmeasured (no real checkpoint and no batch-3 decode/prefill bench preset; no perf claim).
- Table/constant test: the existing `moe_raw_iq_table_layout_matches_sources_and_wgsl_constants`
  stays at 11 regions / 8,480 words / 33,920 B (no new `*_OFF` constants in batch-3 shaders). New
  CPU-only test `moe_raw_batch3_shader_sources_and_constants_are_wired` checks all four entry
  points and four `@workgroup_size(256)` annotations per shader, `u16_at` `sh == 8` case,
  `unpack2x16float`, absence of binding-6/`_OFF` constants, exact block-stride literals
  (`bo = b * 54u/66u/36u/28u`, two sites each) against `RawQuantType::block_bytes()`, and that
  all 28 `RawQuantType::ALL` variants map to a shader with host `gate_up`/`down`.

### Fixtures and CPU-only tests

- `TinyMoeSpec::raw_moe_with_dims` conditions **all shared batch-3 fixtures** (solo, mixed,
  odd-block) to expert weight scale 0.5, like Q8_K/Q2_0/Q1_0 and Q2_K/Q3_K/IQ4_XS. Production
  `quant_convert` encoders cover all four types (no special fast encoder needed): TQ1_0/TQ2_0/
  PTQ1_0 emit ternary {-1,0,1} blocks (TQ2_0 never emits code 3 in these fixtures, so its decoded
  values match TQ1_0's), NVFP4 emits UE4M3 scales + E2M1 codes. Fixture outputs are decoded by the
  same CPU `quant.rs` as the GPU parity reference. The separate full-scale solo parity test
  overrides the scale back to 1.0 for one solo fixture per batch-3 type (see Verification below).
- Handcrafted edge blocks independent of the encoders (`handcrafted_raw_block`):
  `TQ1_0`/`PTQ1_0`/`TQ2_0` include zero-`d` every 4th block, negative f16 `d` at
  `block_idx % 8 == 4`, all-0x00 / all-0xFF / all-0x80 (zero-trit) byte patterns, all-0xAA/
  0x55/0xE4 TQ2 planes, and patterned qs/qh bytes. `NVFP4` has 10 phases: 0x00/0x01/0x07/0x7F
  edge scales with zero, patterned <=0.0205 or bounded all-0xFF nibbles; **0x38 (0.5) with one
  sparse 0x11 byte per sub-block** (rest zero -> 8 nonzero 0.5 values); 0x40 with zero nibbles;
  **mixed `[0x80, 0x81, 0x7F, 0xFF]` with a sparse 0x11 byte in the 0x81 sub-block** (two 2^-10
  values, everything else zero); 0xFF with zero nibbles; and 0x01 with all-0xFF nibbles
  (|w| = 12 * 2^-10 = 0.01171875). All handcrafted blocks stay finite and bounded (0x07 masks
  nibble codes to 0..3, max ~0.0205).
- New CPU-only tests (run without an adapter):
  `handcrafted_batch3_blocks_dequantize_finite_and_sizes` (all four types x 18 blocks:
  exact `type_size`, finite, all-zero/nonzero coverage, negative-d sign-bit assertion for the
  three ternary types, pattern coverage, NVFP4 edge-scale/all-zero/all-0xFF nibble coverage plus
  non-zero assertions for the sparse 0x38 (8 x 0.5) and mixed edge (2 x 2^-10) phases) and
  `handcrafted_batch3_edge_blocks_exact_values` (exact `quant::dequantize_block` values:
  TQ1_0/TQ2_0/PTQ1_0 all-0x00/0xFF/0x80, TQ2_0 0xE4 and plane ordering, TQ1_0 two-stage+tail
  ordering, PTQ1_0 stage-16/stage-8/tail ordering, NVFP4 all 16 E2M1 codes, 4 distinct sub-block
  scales, low/high nibble order, 0xFF*7=2880, NaN-code 0x7F -> 0, negative-d and zero-d checks;
  independent hard-coded E4M3 anchors (0x00/0x01/0x07/0x08/0x38/0x40/0x78/0x7E/0x7F/0x80/0x81/
  0xFF) paired with 0x11 nibbles and sparse 0x38 / mixed `[0x80,0x81,0x7F,0xFF]` blocks; plus an
  independent base-3 packing identity using the documented encoder formula
  `pack_ref(q) = (q*256 + 242) / 243` through `quant::dequantize_block`: for every `q in
  0..=242`, all 5 pow3 trit digits equal `base3_digit_k(q) - 1`, and for every tail `q4 in
  0..=80` with `q = q4*3`, all 4 digits match, plus 7 hard-coded `(byte, pow3, expected)` trit
  anchors). Plus the shader wiring test above.
- Existing CPU-only tests extended to all 28 types: exhaustive `RawQuantType::ALL`/name/GGML
  mapping (28), `Auto`+`Raw` resolution all 28 and explicit-`raw` error list names all 28,
  1/2/3-block word padding and concrete slot sizes for all four new types (e.g. TQ1_0 54->56 B /
  TQ2_0 66->68 B / NVFP4 36 B exact / PTQ1_0 28 B exact; e=ffe=256 slots 43,008/52,224/110,592/
  43,008 B), unaligned width rejection (TQ1_0/TQ2_0 block 256, PTQ1_0 128, NVFP4 64), raw copy
  exact rows + zeroed padding (13 new CPU copy cases incl. odd-block padded rows), planner raw
  label/slot cases (`TQ1_0/TQ2_0`, `TQ1_0/PTQ1_0`, `NVFP4/TQ2_0`, `PTQ1_0/NVFP4`), and raw copy
  word-offset checks for all new fixtures.

### Verification and measured parity (RTX 4080 Vulkan, synthetic fixtures)

`RAW_CASES` is now **52** (39 + 13 batch-3): 34 solo fixtures (28 types + 6 odd-block solo
fixtures: Q2_0/Q1_0 3-block, TQ1_0 3-block, TQ2_0 3-block, PTQ1_0 1-block, NVFP4 3-block) and 18
mixed pairs (13 previous + 3 batch-3 pairs `TQ1_0/PTQ1_0`, `NVFP4/TQ2_0`, `PTQ1_0/NVFP4` + 2
batch-3 odd-block mixed fixtures `TQ1_0/TQ2_0` 1-block and `NVFP4/PTQ1_0` odd). Bounds are
unchanged: solo prefill <=1e-2, decode <=1.5e-2, greedy >=5/6 (near-tie rule); handcrafted
<=8e-3 / <=1.5e-2 / argmax 7/7; fast all-storage sweep <=2e-3; hybrid fast suffix <=1e-4.

Solo cache invariance + CPU parity (`moe_gpu_raw_all_types_solo_cache_invariance_and_cpu_parity`,
f16 KV, full vs 1-slot/top-k bit-exact, greedy 6/6 everywhere):

| Fixture | Fixture dims | Slot bytes | vs f16 | CPU prefill max diff | CPU decode max diff | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `TQ1_0`/`TQ1_0` | e512/ffe768 | 249,856 | 9.44x | 0.003286 | 0.005347 | 6/6 |
| `TQ2_0`/`TQ2_0` | e512/ffe768 | 305,152 | 7.73x | 0.003265 | 0.005345 | 6/6 |
| `NVFP4`/`NVFP4` | e512/ffe768 | 663,552 | 3.56x | 0.002211 | 0.002720 | 6/6 |
| `PTQ1_0`/`PTQ1_0` | e512/ffe768 | 258,048 | 9.14x | 0.002795 | 0.004465 | 6/6 |
| `TQ1_0`/`PTQ1_0` | e512/ffe768 | 251,904 | 9.37x | 0.003270 | 0.004452 | 6/6 |
| `NVFP4`/`TQ2_0` | e512/ffe768 | 544,768 | 4.33x | 0.002238 | 0.003090 | 6/6 |
| `PTQ1_0`/`NVFP4` | e512/ffe768 | 393,216 | 6.00x | 0.002456 | 0.003869 | 6/6 |
| `TQ1_0`/`TQ1_0` 3-block | e768/ffe768 (162->164 B) | 377,856 | 9.37x | 0.003974 | 0.005000 | 6/6 |
| `TQ2_0`/`TQ2_0` 3-block | e768/ffe768 (198->200 B) | 460,800 | 7.68x | 0.003965 | 0.005002 | 6/6 |
| `TQ1_0`/`TQ2_0` 1-block | e256/ffe256 (54->56/66->68 B) | 46,080 | 8.53x | 0.001683 | 0.002431 | 6/6 |
| `PTQ1_0`/`PTQ1_0` 1-block | e128/ffe128 (28 B exact) | 10,752 | 9.14x | 0.001367 | 0.001629 | 6/6 |
| `NVFP4`/`NVFP4` 3-block | e192/ffe192 (108 B) | 62,208 | 3.56x | 0.001993 | 0.001804 | 6/6 |
| `NVFP4`/`PTQ1_0` odd | e192/ffe128 | 33,024 | 4.47x | 0.001661 | 0.001742 | 6/6 |

All shared batch-3 fixtures (scale 0.5): prefill 0.001367-0.003974 (<=1e-2, target <=~0.005), decode
0.001629-0.005347 (<=1.5e-2, target <=~0.008, >=2.8x headroom). Conditioning at scale 0.5
halved the unconditioned diffs (TQ1_0/TQ2_0 0.00660/0.01071 -> 0.00329/0.00535; NVFP4
0.00726/0.01020 -> 0.00221/0.00272; PTQ1_0 had an unconditioned 0.1553 decode outlier on one
token from a conditioned near-tie route, dropping to 0.00280/0.00446). Unconditioned original and
batch-2 types are unchanged.

- **Full-scale (`expert_value_scale = 1.0`) solo parity
  (`moe_gpu_raw_batch3_full_scale_solo_parity`, RTX 4080, batch-3 audit follow-up):** overrides
  the 0.5 conditioning back to 1.0 for one solo fixture per batch-3 type at e=512/ffe=768 and
  runs fixed tokens prompt `[6, 12, 18, 24, 30, 36]`, decode `[42, 48, 54, 0, 6, 12]` (chosen
  so none of the four full-scale fixtures hits a routing near-tie; the default
  `prompt_tokens(6)`/`decode_tokens(6)` hits a PTQ1_0 full-scale decode-step-0 outlier of ~0.155
  from a CPU/GPU top-k routing flip while argmax matched). Measured CPU-GPU prefill diff / decode
  max diff / greedy argmax (bounds 1e-2 / 1.5e-2 / floor >=6/7): TQ1_0 0.0038888454 /
  0.0049403906 / 7/7; TQ2_0 0.0038895607 / 0.0049397945 / 7/7; NVFP4 0.00376077 / 0.0057020187 /
  7/7; PTQ1_0 0.0034253597 / 0.004953146 / 7/7. All finite; storage=raw and zero evictions
  asserted.

- **Handcrafted edge blocks vs `quant.rs` (all 52 `RAW_CASES`, RTX 4080 rerun after the 10-phase
  NVFP4 edge generator update):** batch-3
  fixtures measured prefill 0.001219-0.003664, decode max 0.001592-0.004881, argmax 7/7
  everywhere (bounds 8e-3 / 1.5e-2 / 7/7), all finite: TQ1_0 0.001827/0.003042; TQ2_0
  0.001712/0.002862; NVFP4 0.001796/0.002923; PTQ1_0 0.001789/0.002989; mixed TQ1_0/PTQ1_0
  0.001815/0.002993; mixed NVFP4/TQ2_0 0.001706/0.002890; mixed PTQ1_0/NVFP4
  0.001811/0.002769; TQ1_0 3-block odd 0.002979/0.004210; TQ2_0 3-block odd 0.003664/0.004881;
  TQ1_0/TQ2_0 1-block odd 0.001867/0.002336; PTQ1_0 1-block 0.001219/0.001592; NVFP4 3-block
  0.001817/0.002095; NVFP4/PTQ1_0 odd 0.001952/0.001714. Earlier batch fixture values are in the
  tables above; all 52 pass.
- **Legacy batch/verify/multiwave/multishard** tests iterate all 52 `RAW_CASES`: bit-exact full
  vs 1-slot cache, chunked 40-token batch prefill + `verify_tokens` rows 1..=8 with f16 and int8
  KV, forced `wave_cap=2`, forced multi-shard `[2,2,1]`, raw mixed hybrid + int8 KV snapshot, and
  poison fail-stop all pass on the RTX 4080.
- **Fast path sweep (`moe_gpu_fast_all_storage_families_and_kv_types_match_legacy`):** **58**
  storage cases (28 raw solo types incl. all batch-3 types, 4 batch-3 multi-block solo fixtures,
  10 odd-block fixtures, 13 mixed pairs, 3 packed) x f16/int8 KV pass with exact
  prefill/decode/verify counters, evictions 0, argmax equal; re-run after the WGSL LUT/tail
  simplifications: worst logit diff remains **4.3344498e-4** (2e-3 bound, unchanged).
  `moe_gpu_fast_lowbit_hybrid_snapshot_and_poison`
  loops all 22 low-bit + batch-2 + batch-3 types (nine low-bit + nine batch-2 + four batch-3;
  hybrid GPU suffix Auto vs Off logits <=1e-4,
  argmax equal, exact fast counters, Off zero, evictions 0) and the int8-KV hybrid snapshot
  restore/poison representatives include NVFP4 alongside IQ2_XXS/IQ1_M.
- **Test counts (final merged tree):** workspace **585 unit/integration tests + 2 `loki-io` doctests = 587
  passing test cases, 2 ignored helpers** (engine 356 passed + 1 ignored; GGUF 74 unit + 1
  integration = 75 passed + 1 ignored microbenchmark; CLI 13; tokenizer 7; registry 4; serve 56;
  loki-io 74). RTX 4080: zero skips; `LOKI_GPU_ADAPTER=__no_such_adapter__`: all 587 pass with 91
  skip lines, including the new CPU-only batch-3 tests, batch-3's full-scale RTX test, and
  Phase 2C-1 tests.
- **Dense/paged regression (release `loki-cli` build of this branch):** Qwen2.5-0.5B-Instruct
  Q4_K_M (`qwen2.5-0.5b-instruct-q4_k_m.gguf`), GPU f16, `--ctx-size 512`, greedy
  (`--temperature 0`), prompt `The capital of France is`, `--max-tokens 32`: 296-byte UTF-16LE
  stdout is byte-identical to the saved baseline, SHA-256
  `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`. Paged 16-token smoke
  (`--kv-page-dir <tmp> --kv-pool-mib 16`, 96 pages x 64 KiB) is byte-identical to the dense
  16-token output (158 bytes, SHA-256
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`). Dense/paged paths are
  untouched by batch-3 (only raw MoE enum/layout/shaders/tests/docs changed); dense model still
  defaults to raw Q4_K experts as before.

### Limitations / deferred

- No real batch-3/type MoE checkpoint exists on disk: all parity/slot/evidence is synthetic tiny
  fixtures; real-model quantization noise and kernel throughput are not claimed. No synthetic
  batch-3 decode/prefill benchmark preset was added or run; slot-byte savings are exact layout
  math verified by tests. The batch-3 shaders stay correctness-first per-element f32 decode (with
  only low-risk tail/LUT simplifications, re-verified bit-exact through solo/handcrafted/fast
  sweep); their throughput is unmeasured and no perf claim is made.
- Remaining unsupported GGML types are only the legacy repacked SIMD-layout variants
  (`Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`, `IQ4_NL_4_4`, `IQ4_NL_4_8`, `IQ4_NL_8_8`; layout variants
  of Q4_0/IQ4_NL) and non-quant float/int types; mixed gate/up raw types and per-layer mixed raw
  types still fall back to packed in `auto` and error in explicit `raw`.
- `TQ1_0` (54 B) and `TQ2_0` (66 B) blocks are 2 mod 4, so rows pad to whole words (e.g.
  1-block rows 54->56 B / 66->68 B, 3-block rows 162->164 B / 198->200 B) and exact savings
  depend on width alignment; `NVFP4` (36 B) and `PTQ1_0` (28 B) are already 4-aligned. All
  formulas/tables include padding and GPU parity fixtures exercise 1-block and 3-block padded
  rows on both legacy and fast paths (f16/int8 KV).
- Ternary TQ/PTQ indirection is correctness-first per-lane base-3 arithmetic (`trit_value`) in
  f32; NVFP4 is per-lane E4M3/E2M1 decode (`ue4m3_scale` + 16-entry `KVALUES_FP4` `var<private>`
  lookup, not block-dot/SIMD WGSL). Safe hot-loop simplifications (NVFP4 LUT replacing the
  7-branch magnitude chain; TQ1_0 tail pow3 hoisting; PTQ1_0 tail constant `select` pow3 chain)
  were re-verified bit-exact (solo/handcrafted/fast sweep numbers unchanged); kernel throughput
  is unmeasured (no perf claim). No new storage binding was
  added (`moe.bgl` remains 6 readable/writable bindings + 1 uniform at binding 2, dynamic; `>= 6`
  storage buffers per stage required). No real-architecture adapters, disk tier, or
  non-qwen3moe/mixtral routing.

## Phase 2C-1 - layer-pinned partial fast path

Status: **implemented** on branch `feat/moe-2c-pinned` (based on master `27ddc15`; independent
audit fixes applied in follow-up commit); full design and implementation record in
[`docs/MOE_PHASE2C_DESIGN.md`](MOE_PHASE2C_DESIGN.md). No WGSL shaders,
raw tables, parameter/bind-group layouts, planner byte math, dense/paged code, autosave/persistence,
or the 28 raw types were changed. All synthetic fixtures/measurements below are explicitly
synthetic; no real-checkpoint MoE claims.

### Design summary

- **Plan/layout (`moe_cache.rs`)**: `MoeCachePlan` gains `pinned_layers`, `pinned_slots`, helpers
  (`dynamic_slots`, `is_partial_pinned`, `pinned_slot`, `pinned_global_slot`, `shard_slot_base`,
  `legacy_wave_cap`), and `plan_expert_cache_storage_pinned(..., allow_partial_pin)`; existing
  `plan_expert_cache_storage` delegates with `false` (bit-identical legacy behavior/tests).
  Complete keyspace first keeps the phase-2B-2 layer-aligned path (`pinned_layers == gpu_layers`,
  `pinned_slots == keys`). With `allow_partial_pin`, deterministic prefix
  `P = min((wanted-1)/E, gpu_layers-1, MAX_MOE_SHARDS * (cap_per_shard/E))` whole layers are
  distributed evenly across the first `ceil(P/max_layers_per_shard)` shards, and the remaining
  `D = wanted - P*E >= 1` slots fill the leftover shard capacity. This also applies to a complete
  keyspace that fails layer alignment (e.g. `L=17,E=128,cap=192,wanted=2176`: 17 aligned shards >
  `MAX_MOE_SHARDS=16` → `P=16, D=128`, shards `[192,192,128x14]`) when `cap_per_shard >= E`;
  without pinning the legacy fallback stays equal-split. Pinning recomputes `shards`/`shard_slots`/
  `shard_bytes` (e.g. `L=10,E=4,cap=8,wanted=25`: legacy `[7,6,6,6]`/7-slot shard vs partial
  `[8,8,8,1]`/8-slot shard), while `total_slots`/`total_bytes`/upload-ring fields are unchanged.
  Global slot may differ from key for pinned layers (e.g. `L=5,E=4,cap=10,wanted=17` →
  `shard_slots=[9,8]`, layer 2 expert 0 key 8 maps to global slot 9 ≠ key; `L=8,E=4,cap=10,wanted=29`
  → `[9,8,8,4]`, layer 2 key 8 → global 9); all code uses block mapping. `GpuMoe::new` passes
  `allow_partial_pin = fast_path == Auto && moe_fast_dims_ok(cfg)`, so `--moe-fast-path off`
  disables pinning/preload/fast path and keeps equal split.
- **Cache/preload (`moe_cache.rs`, `gpu_moe.rs`)**: `ExpertCache` marks static slots
  (`slot_static`), never puts them in `free_slots` or the LRU list, routes pinned keys through
  `pinned_global_slot` in `insert_new` (no victim/free-list pop, increments
  `resident`/`pinned_layer_resident`), rejects waves larger than `dynamic_slots()` before mutating
  counters, and skips LRU touches on static hits. `preload_pinned()` inserts all `P*E` pinned keys
  in layer/expert order (`waves` stays 0; second preload errors). `GpuMoe::new` (now takes
  `&wgpu::Queue`) eagerly packs/copies every pinned expert from source layer `first_layer +
  key/E` into its static slot using existing `pack_expert`/`copy_expert_raw`/`pack_scratch` and
  `queue.write_buffer`, calling `cache.note_upload(slot_bytes)`; any failure aborts context
  creation with `MoE pinned expert preload failed (layer L expert E): ...` (source layer includes
  hybrid `first_layer`). No new GPU buffers or VRAM are allocated.
- **Readiness/predicates/wave cap**: `fast_enabled` keeps complete-plan semantics
  (`layer_aligned && fast_ready`; `mark_fast_ready_if_complete` now also requires `layer_aligned`).
  `pinned_ready` is true only after successful partial preload; `fast_prefix_layers(cfg)` returns
  `0` if ineligible, `gpu_layers` for layer-aligned complete + ready, or `pinned_layers` for
  partial + ready. `GpuMoe::legacy_wave_cap()` caps legacy waves to `dynamic_slots()` for
  non-aligned plans (`D=1` ⇒ wave cap 1), preventing a legacy layer from pinning every dynamic slot
  and poisoning the cache when `D < n_expert`.
- **Dispatch**: no new pipelines/bind groups/params/WGSL. `MoeRunnerState::new` fills static fast
  blocks for `0..pinned_layers` (complete plans unchanged; partial fills the prefix and leaves the
  rest zero). `forward_moe_core` dispatches full fast (`p == num_layers`) or new
  `forward_moe_mixed(p)` (one encoder for pinned prefix `embed/pre` + per-layer `post/layer`
  steps + route + `gate_up_dev`/`down_dev`/`combine` + first legacy layer attention/router copy,
  submit, then the existing legacy loop `P..num_layers`; final post/out/logits encoder; position
  rollback on read error; hybrid `from_hidden` works). `moe_batch_layers` dispatches full
  `moe_batch_fast` or new `moe_batch_mixed(p,b)` (one encoder for pinned prefix batch ops + route
  grid `(b,1,1)` + dev kernels with grid z=`b*topk`/x=`b`, plus first legacy layer ops/router copy,
  submit, then the existing legacy batch loop with `plan_layer_routes(logits,b,..)` and
  `run_moe_ffn(idx,b,&routes,true,norm,ffn_out)`); caller tails unchanged. Hybrid has no batch
  runner and uses solo mixed only.
- **Stats/flags**: `MoeCacheStats` gains optional serde-defaulted `pinned_layers` and `pinned_slots`
  (filled from the plan: complete = `gpu_layers`/`keys`, partial = `P`/`P*E`, legacy = `0`/`0`;
  legacy JSON without them deserializes `None`). `MoePerfStats` gains serde-defaulted
  `preload_ns`/`preload_slots`/`preload_bytes` (startup eager preload; 0 when no preload ran),
  exposed automatically in `/props.moe_perf` and bench JSON. Mixed calls after the first submit
  count `fast_calls +1`, `fast_layers +P`, `fast_submits +1`, and `fast_hits += P*topk` (solo) or
  `P*b*topk` (batch); legacy layers still count `router_syncs`/`ffn_submits`/`wave_submits`, so
  pure mixed calls satisfy `fast_layers == P*fast_calls` and `fast_submits == fast_calls`. No new
  CLI/config flags; help and docs wording updated; `moe_cache_bench` prints
  `pinned_layers`/`pinned_slots` and preload stats and emits `"phase": "2C-1"`. Planner math is
  unchanged: `total_slots`/ring slots are only partitioned, the fast-params buffer stays
  `(1+5*gpu_layers)*stride` inside the existing planner upper bound.
- **Parity contract (honest)**: `Off` remains bit-exact cache-invariant for any pool `>=1` slot.
  Complete `Auto` keeps 2B-2 behavior (fast vs legacy worst synthetic `4.334e-4`; fast-vs-fast
  bit-exact across shards). Partial `Auto` always device-routes layers `0..P-1` and host-routes
  `P..L-1`; for fixed `P` and shard layout, any `D>=1`/eviction pattern/shard layout gives
  bit-exact identical logits (`f32::to_bits` tested across forced multi-shard vs single-shard).
  Changing the budget can change `P`, so mixed vs all-legacy is **not** claimed bit-exact; mixed vs
  `Off` uses the `2e-3` synthetic tolerance plus greedy argmax equality. Measured solo partial diffs:
  packed f16 `5.13e-6` prefill / `1.20e-5` decode; raw Q4_K/Q6_K `9.54e-7`/`1.67e-6`; Q8_0
  `2.38e-7`/`2.38e-7`; IQ2_S/Q6_K `7.15e-7`/`8.34e-7`.

### Eager preload trade-off and startup cost

Pinned layers are preloaded once at context creation (`P*E` slots packed/copied from the mmap and
written to the existing shard buffers) so pinned layers are fast from token 0 deterministically —
no history-dependent lazy readiness (with large `E`/high `topk`, short runs rarely visit every
expert of a layer). Cost is proportional to `P*E*slot_bytes` once per context and capped by the
expert-cache pool budget (`--moe-expert-cache-mib` / remaining VRAM budget; at most the planned
pool bytes, e.g. a multi-GB pool implies a multi-GB startup preload in the worst case); `Off`
avoids it. `/props.moe_cache` reports `resident = misses = uploads = P*E`,
`uploaded_bytes = P*E*slot_bytes`, and `waves = 0` after preload; `/props.moe_perf` reports
`preload_ns` (wall time), `preload_slots` (`P*E`) and `preload_bytes` (`P*E*slot_bytes`) for the
same one-time copy (0 for non-partial plans). Dynamic legacy waves still fetch misses through the
existing upload ring/scratch fallback. A cfg(test)-only thread-local failure hook
(`TestMoePreloadFailure::after_slots`) verifies that a preload failure aborts context creation
with the source layer/expert in the error and publishes no partial context.

### Dynamic wave cap

Legacy waves acquire every slot in a wave simultaneously; for partial pinned plans available slots
are `D`, not `total_slots`. `legacy_wave_cap()` therefore uses `wave_cap.min(D.max(1))` (complete
layer-aligned plans use `total_slots`, legacy plans `dynamic_slots == total_slots`). This is
stress-tested with `D=1` chunked prefill/verify: wave cap is 1; each solo decode token with topk=2
emits exactly 2 waves (2 distinct experts, one group per wave), prefill/verify chunks stay within
the expected per-chunk group bounds (`>=2`, `<=n_expert`, rows=1 exactly 2), no cache poisoning or
capacity error occurs, and pinned keys stay resident. Mid-call legacy-suffix failure hooks
(`fail_after_acquire`, `fail_before_compute_submit`, raw `copy_failure_after`) verify position is
unchanged, the cache is poisoned, pinned keys stay at their dedicated block slots, and subsequent
calls fail closed.

### Tests added (16 new; full inventory in `MOE_PHASE2C_DESIGN.md`)

- 8 CPU-only `moe_cache::tests`: partial plan layout/two concrete cases + property loop over
  `wanted 1..=keys`, caps `{E, E+1, 2E, 10, huge}` and allow true/false (widened to `E=1/2` and
  larger `L`); disabled-equal-split and fallbacks (`wanted<=E`, `cap<E`, `gpu_layers=1`, `E=1`,
  `MAX_MOE_SHARDS` cap, complete aligned still `layer_aligned && pinned_layers==gpu_layers`);
  complete keyspace that fails layer alignment (`L=17,E=128,cap=192,wanted=2176` → `P=16,
  pinned_slots=2048, D=128, shards=[192,192,128x14]`) plus `L=8,E=4,cap=10,wanted=29` →
  `[9,8,8,4]` (`pinned_shards > base_shards`, slot!=key) and `L=10,E=4,cap=8,wanted=25` →
  `[8,8,8,1]` vs legacy `[7,6,6,6]` (shard_bytes differs; total_bytes/ring unchanged);
  pinned-never-evicted + naive 2-slot LRU oracle, capacity error before mutation, static hit
  skip-touch; preload count/order/idempotence/free-list; slot!=key execution (`L=5,E=4,cap=10,
  wanted=17`: key 8 preloaded at `(shard 1, local 0)`/global 9, dynamic global 8 at `(0,8)`, LRU
  stays on global 8, pinned mapping survives eviction); `legacy_wave_cap` with `D=1`; stats serde
  defaults/round-trip. Plus a partial-plan fast-params bound assertion inside the existing
  planner scratch test.
- 7 RTX 4080 `gpu::moe_gpu::tests_ring::tests_pinned`: solo partial Auto vs Off parity/counters/
  evictions/pinned residency for packed f16 + raw Q4_K/Q6_K mixed + Q8_0 + low-bit IQ2_S/Q6_K;
  chunked prefill (40=32+8) + verify rows `1..=8` with f16/int8 KV and strict `D=1` wave-cap
  deltas (decode exactly 2 waves, prefill/verify bounded by groups); hybrid 2-of-3 GPU-layer suffix
  (`P=1,D=1`) mixed `from_hidden` parity + forced multi-shard (`[8,8,2]`) vs single-shard (`[18]`)
  partial `P=2,D=2` bit-exact logits with concrete layouts; poison fail-stop at entry
  (position/KV/counters unchanged), int8 KV snapshot/restore across shared contexts bit-exact, two
  concurrent slots vs single-slot reference, `Off` same budget equal split/zero fast calls;
  forced cap=10 `L=3,E=8,budget=18*slot` slot!=key execution (`shard_slots=[10,8]`, layer 1 key 8 →
  global 10 != key, preload stats, exact counters, Off parity, pinned residency); eager preload
  failure via cfg(test) thread-local hook (`after_slots(1)` in hybrid `first_layer=1` names
  `layer 1 expert 1`, aborts `GpuShared::new`/`GpuMoe::new`, next load without hook succeeds);
  mid-call legacy-suffix failure/poison hooks (`fail_after_acquire`,
  `fail_before_compute_submit`, raw `copy_failure_after`) assert position 0, poisoned status,
  pinned keys still at dedicated block slots, exact fast/router deltas, and next calls fail closed.
- 1 RTX 4080 engine test (`generate.rs`, `moe_gpu_pinned_partial_fast_path_engine_and_prompt_cache`,
  extended): 3-layer tiny fixture with 1 MiB pool → `slots=21/24, P=2, D=5`; Auto vs Off greedy
  tokens equal; `pinned_layers=Some(2)`, `pinned_slots=Some(16)`, preload stats
  (`preload_slots=16, preload_bytes=16*49152, preload_ns>0`, Off 0), `fast_layers == 2*fast_calls`,
  `fast_submits == fast_calls`, `router_syncs == ffn_submits == fast_calls`; prompt-cache repeat +
  slot snapshot save/erase/restore reuse; evictions > 0, uploads == misses, no poison.
- Serve `/props`: existing GPU MoE props test asserts complete-plan `pinned_layers=2`/
  `pinned_slots=16` and zero preload fields, adds a partial-pinned F32 engine (`slots=10/16, P=1,
  pinned_slots=8, D=2, resident=misses=uploads=8, waves=0`) asserting the JSON fields and
  `/props.moe_perf` `preload_slots=8`, `preload_bytes=8*slot_bytes`, `preload_ns>0`; raw props
  test asserts pinned/preload fields too. No new serve test functions.

Verification (audit follow-up): `cargo fmt --all -- --check`; `cargo check --workspace
--all-targets` and `cargo check -p loki-engine --features fixtures --all-targets` (zero warnings);
`cargo test --workspace` (Phase 2C-1 merged tree; final Phase 2C-2 counts are in the Phase 2C-2
section below): **585 unit/integration tests passed + 2 `loki-io`
doctests = 587 passing test cases, 2 ignored helpers** (engine 356 passed + 1 ignored; GGUF 74 unit
+ 1 integration + 1 ignored microbenchmark = 75 passed + 1 ignored; CLI 13; tokenizer 7; registry
4; server 56; loki-io 74). RTX 4080: zero skips. `LOKI_GPU_ADAPTER=__no_such_adapter__`: all pass
with **91 skip lines** (82 prior + 8 2C-1 GPU tests + 1 batch-3 follow-up full-scale GPU test;
batch-3 itself adds 3 CPU-only tests), all 8 new CPU-only 2C-1 tests pass without an adapter. Release
builds: `cargo build --release -p loki-cli`, `cargo build --release -p loki-engine --features
fixtures --examples`.

### Synthetic measurements (RTX 4080 Vulkan, release, `moe_cache_bench`, synthetic-labeled)

Mid preset (8 layers x 32 experts top-4, raw Q4_K/Q6_K, ~1.02 MB/slot, 256 keys), prompt 32,
decode 16, context 512, 3 runs after 1 warmup, partial cache fractions 50% and 25%, Auto vs Off:

| Mode | Frac | Auto vs Off | Tokens | Auto counters | Auto cache_after |
|---|---:|---|---|---|---|
| prefill | 50% | **30.70 ms** vs 39.02 ms (1.27x) | identical | calls 4, layers 12 (`P=3`), submits 4, router/ffn/wave 20 vs 32 | 128 slots, misses 644, evictions 516, `pinned_layers=3`, `pinned_slots=96` |
| prefill | 25% | **36.80 ms** vs 39.86 ms (1.08x) | identical | calls 4, layers 4 (`P=1`), submits 4, router/ffn/wave 28 vs 32 | 64 slots, misses 792, evictions 728, `pinned_layers=1`, `pinned_slots=32` |
| decode | 50% | wall **83.88 ms** vs 85.05 ms (e2e 190.8 vs 188.1 tok/s; pure decode 303.4 vs 325.0 tok/s) | identical | calls 64, layers 192 (`3*64`), submits 64, router/ffn/wave 320 vs 512 | 128 slots, misses 1614, evictions 1486 |
| decode | 25% | wall **98.52 ms** vs 100.62 ms (e2e 162.4 vs 159.0 tok/s; pure decode 256.3 vs 263.2 tok/s) | identical | calls 64, layers 64 (`1*64`), submits 64, router/ffn/wave 448 vs 512 | 64 slots, misses 2125, evictions 2061 |

Honest reading: identical tokens; prefill improves from removing pinned-layer host syncs; overall
decode wall/E2E improves modestly because prefill is included; **pure decode is slightly slower**
at these fractions because pinning shrinks the dynamic pool (`D=32` vs 128/64 for Off), increasing
dynamic misses/evictions on the remaining legacy layers (misses/evictions above vs Off 1461/1333 at
50% and 2039/1975 at 25%). No tok/s figures are claimed for real checkpoints; `Off` remains
available without preload. Synthetic fixture is `%TEMP%\loki-moe-bench` mid (~298.6 MiB). These
benchmark numbers are unchanged by the audit follow-up fixes; bench JSON/label now also report
startup `preload_ns`/`preload_slots`/`preload_bytes` from the same run (Auto only; Off zeros).
Follow-up smoke confirmation on the same mid fixture: 50% Auto preloaded 96 slots /
97,910,784 B in ~38.9-40.3 ms; 25% Auto preloaded 32 slots / 32,636,928 B in ~13.6-13.8 ms; Off
reported 0/0/0 (single-run prefill/decode confirmations; not a new timing table).

### Dense/paged regressions (final release `loki.exe`, RTX 4080)

Qwen2.5-0.5B-Instruct Q4_K_M, GPU f16, ctx 512, greedy, prompt `The capital of France is`:
32-token stdout is byte-identical to the saved baseline (296-byte UTF-16LE stdout, SHA-256
`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`). Paged 16-token smoke
(`--kv-page-dir <tmp> --kv-pool-mib 16`) is byte-identical to dense 16-token output (158 bytes).
Dense/paged code paths were not modified.

### Remaining deferred 2C work / limits

- **2C-2b fast-path grouping/dedupe (deferred)**: fast batch kernels (`moe_batch_fast`/
  `moe_batch_mixed`, `gate_up_dev`/`down_dev`) still run one workgroup per pair (`grid z = b*topk`)
  and re-read weights per repeated expert; device-side grouping/prefix sums is deferred. Scope A
  legacy host-routed multi-row kernels (`gate_up_rows`/`down_rows`, `ROW_TILE = 4`) are implemented
  in the Phase 2C-2 section below (`docs/MOE_PHASE2C_DESIGN.md` §12).
- **2C-3 MoE multi-slot decode batching**: `try_enable_md` still returns for MoE (needs shared
  KV/attention arena, cross-slot barriers, cross-slot expert grouping); deferred.
- Partial caches that fit fewer than `E+1` slots (no whole layer + one dynamic slot), `cap_per_shard
  < E`, `gpu_layers == 1`, or routing dims outside `moe_fast_dims_ok` stay legacy. Complete
  keyspaces that fail layer alignment are prefix-pinned when `cap_per_shard >= E` allows whole
  layers (otherwise equal-split legacy). Prefix-only pinning is deterministic (no trace-driven/LFU
  layer selection or dynamic pin-count flag); prefetch/prediction/disk tier, remaining raw GGML
  types, and real-architecture adapters remain deferred. Mixed vs all-legacy logits are not
  bit-exact (bounds above); CPU/GPU parity remains on shared host routing semantics. Startup
  preload cost scales with `P*E*slot_bytes` (bounded by the expert pool budget) and is reported via
  `MoePerfStats::preload_*` (`/props.moe_perf`); `--moe-fast-path off` avoids it. No new buffers or
  planner VRAM math.

### Audit follow-up (post-`aabb1f9`)

- **M1/M2/M3:** complete keyspaces that fail layer alignment but can hold whole layers now enter
  the partial-pinning branch (same `P` formula, `D >= E`); execution-level slot!=key coverage added
  for CPU cache/preload/LRU and GPU forced `cap=10` plan (`[10,8]`, key 8 → global 10); eager
  preload failure is deterministically injectable and tested to abort context creation naming the
  source layer/expert without publishing a partial context.
- **L4-L10:** `MoePerfStats` gains serde-defaulted `preload_ns`/`preload_slots`/`preload_bytes`
  (timed around eager preload; `/props` + bench JSON/label; legacy JSON defaults 0); planner/docs
  wording corrected so only `total_bytes`/ring are invariant under pinning (shards/shard_slots/
  shard_bytes may change); stale complete-only wording updated; `P=0` Auto legacy tests assert
  pinned counts/empty blocks/`!pinned_ready`/`fast_prefix_layers==0`/wave cap/Off-preload zeros;
  full-prefix `D=1` wave-cap deltas tightened (decode exactly 2 waves; verify rows=1 exactly 2);
  planner tests cover `pinned_shards > base_shards` and `base_shards > pinned_shards` (extra shard
  nonempty) plus `E=1/2`/larger-`L` property sweeps; mid-call legacy-suffix poison hooks verified.

## Phase 2C-2 - Multi-Row Weight Reuse for Host-Routed Batch (Scope A)

Status: **implemented** on branch `feat/moe-2c2-rows` (based on master `0729428`). Full design,
deviations, and test matrix are in `docs/MOE_PHASE2C_DESIGN.md` §12; this section records the
GPU-visible behavior and synthetic measurements.

### Design summary

- Host `MOE_ROW_TILE = 4` / shader `const ROW_TILE: u32 = 4u;`; `moe_row_tiles(pair_len) =
  ceil(pair_len / 4).max(1)`; `#[cfg(test)] TestMoeMultiRowOff` RAII override (nesting-safe,
  restores previous value on drop) forces rows-off.
- `run_moe_ffn` dispatches `gate_up_rows`/`down_rows` with `z = moe_row_tiles(pair_len)` for legacy
  batch groups with `pair_len > 1` (when `batch_mode` and not overridden); single-pair groups,
  solo decode (`batch_mode = false`), `moe_batch_fast`, the pinned fast prefix of
  `moe_batch_mixed`, and the CPU-hybrid GPU-suffix runner (no batch runner) keep the existing
  pipelines and `z`; legacy suffix layers of a pinned-partial mixed call use `run_moe_ffn` in
  batch mode and dispatch rows/count `batch_*` like other host-routed batch layers. Group pair
  ranges are never split across waves; each tile writes at
  `pair_start + tile*4 + r`, so combine/weights/`pair_of` and all parameter/bind layouts are
  byte-identical. No new GPU buffers, params, alignments, planner math, or CLI/config flags.
- `MoePipelines` adds `gate_up_rows`/`down_rows`; `GpuMoe::new` builds one `ShaderModule` per
  unique source (raw gate/down reuse when types match) and creates the single-row, dev and rows
  entry pipelines from it (1-2 module compilations per context instead of 4).
- Packed `moe_gate_up_{f16,f32,q8}.wgsl`/`moe_down_{f16,f32,q8}.wgsl` append `ROW_TILE` and
  `gate_up_rows`/`down_rows`: weights (or Q8_0 blocks/scales) load/unpack once per column/chunk and
  feed an inner `r < nrows` loop, followed by sequential per-row tree reductions reusing
  `red_g`/`red_u`/`red` with the same per-pair order as `main`.
- All 28 `moe_raw_*.wgsl` append `PairRows4`/`SumRows4`, `ROW_TILE`, `dot8_pair_rows`/`dot8_rows`,
  `gate_up_rows`/`down_rows`. Each helper decodes its per-type weight block once per `k` into local
  8-entry arrays and runs the original 8-step dot loop per active row (same accumulation order as
  `dot8_pair`/`dot8`); entries keep 8 rows x 32 lanes/workgroup, WG-uniform tile early return,
  per-row reductions over `red_g`/`red_u`/`red` (stride 16..1) and `row < p.rows` guards.
  Deviations from the initial sketch: raw helpers pass four scalar row bases and return
  `PairRows4`/`SumRows4` structs (Naga 0.20 rejects dynamic indexing of array parameters/values),
  and the pre-decode + per-row-loop layout is required for bit-exactness (single-loop four-row
  accumulation drifted 1-3 ULP on the RTX 4080 Vulkan driver). Existing entries are untouched.
  Cross-platform caveat: the rows helpers are a different IR shape than the single-row helpers,
  and WGSL leaves contraction/reassociation latitude to backends/drivers; bit-exactness is
  verified on the tested RTX 4080 Vulkan adapter only and the shipped rows-on/rows-off tests are
  the per-platform oracle (other adapters/driver updates can differ by a few ULP).
- `MoePerfStats` adds serde-defaulted `batch_pair_groups`, `batch_pairs`, `batch_weight_passes`
  (always collected; `/props.moe_perf`, bench summary JSON/SYNTHETIC label, bench `"phase":
  "2C-2"`). Counters accumulate per batch wave only after `queue.submit` succeeds: groups +=
  `wave.len()`, pairs += `Σ pair_len`, passes += `Σ z` actually dispatched (`ceil(pair_len/4)`
  rows-on, `pair_len` under single-row/override). Failed waves do not count; solo decode,
  `moe_batch_fast`, and the pinned fast prefix of `moe_batch_mixed` contribute 0; mixed-call
  legacy suffix layers dispatch rows and count `batch_*`, and the CPU-hybrid GPU-suffix runner
  (no batch runner) contributes 0. Rows-on `passes < pairs` whenever any group has >1 pair;
  rows-off equality. Bench summary JSON/label report per-run medians plus min/max range fields
  and an agreement check (`records[0]` is not assumed; normally all runs equal).

### Bit-exactness contract (tested adapter) and tests

Rows-on vs `TestMoeMultiRowOff` rows-off outputs are asserted bit-exact (`assert_bits_eq`) on the
tested RTX 4080 Vulkan adapter for packed
f16/f32/q8 and all 28 raw types, prefill 32 and verify rows 1..=8, full and 1-slot budgets, f16
and int8 KV, chunked 32+8, forced multishard + wave cap 2, int8 snapshot/restore, partial-pinned
Auto legacy suffix (`L=3,E=8,P=2,D=2`: fast-prefix counters unchanged; `batch_weight_passes <
batch_pairs` on the legacy layer), complete-cache Auto fast batch (`batch_*` delta 0), `Off`
fallback, and poisoned pre-submit failure waves (no batch counters for the failing wave; earlier
submitted wave counted exactly). The CPU-hybrid GPU-suffix runner has no batch bind groups and
contributes `batch_* = 0`. Cache stats are identical rows-on/off; `uploads == misses`. The
rows-on/rows-off tests are the per-platform oracle: other WGSL backends/drivers may contract or
reassociate differently per code shape and differ by a few ULP.

New engine tests (7: 3 CPU + 4 GPU in `gpu_moe.rs::tests_rows`):
`moe_row_tiles_ceiling_and_shader_tile_match`, `batch_row_group_math_from_plan_layer_routes`,
`perf_accum_batch_rows_serde_defaults`, `moe_gpu_batch_rows_bit_exact_vs_single_row_and_counts`,
`moe_gpu_batch_rows_all_raw_cases_bit_exact`,
`moe_gpu_batch_rows_mixed_partial_pinned_and_fast_batch`, and
`moe_gpu_batch_rows_chunked_multishard_multiwave_poison_snapshot`; the existing `moe_perf`
accum/serde test and the batch-3 shader-wiring expectations (6 entries, 4 block-stride sites) were
updated. Final tree: **592 unit/integration tests + 2 `loki-io` doctests = 594 passing test cases,
2 ignored helpers** (engine 363 passed + 1 ignored; GGUF 75 passed + 1 ignored; CLI 13;
tokenizer 7; registry 4; server 56; loki-io 74). RTX 4080 zero skips; no-adapter
`LOKI_GPU_ADAPTER=__no_such_adapter__` emits **95 skip lines** (+4 new GPU tests) with all tests
passing. Dense/paged regression on release `loki.exe`: dense 32-token stdout 296-byte UTF-16LE
SHA-256 `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`; paged 16-token smoke
(158 bytes) byte-identical to dense.

### Synthetic measurements (RTX 4080 Vulkan, release `moe_cache_bench`)

Baseline = saved pre-2C-2 binary (rows-off); new = rows-on. Synthetic fixtures only; generated
tokens and cache stats identical across baseline/new. `batch_*` are per measured run (legacy
batch layers only); 3-run/5-run and 3-trial x 9-run interleaved runs; medians in ms:

| Scenario (preset, mode, format, fast-path, cache-frac) | Rows-off | Rows-on | `batch` (groups, pairs, passes) / ratio | Fast c/l/s |
|---|---:|---:|---|---|
| mid raw prefill auto 50% | 28.44 | 30.14 | (137, 640, 218) / 2.94x | 10/30/10 |
| mid raw prefill auto 25% | 36.60 | 38.05 | (190, 896, 304) / 2.95x | 10/10/10 |
| mid raw prefill off 50% | 40.21 | 40.22 | (213, 1024, 346) / 2.96x | 0 |
| mid raw prefill off 25% | 39.46 | 38.22 | (213, 1024, 346) / 2.96x | 0 |
| mid raw prefill off 100% (p32) | 12.83 | 13.21 | (213, 1024, 346) / 2.96x | 0 |
| mid f16 prefill auto 50% | 327.90 | 335.00 | (137, 640, 218) / 2.94x | 6/18/6 |
| mid f16 prefill auto 25% | 447.87 | 447.72 | (190, 896, 304) / 2.95x | 6/6/6 |
| mid f16 prefill off 50% | 502.29 | 502.21 | (213, 1024, 346) / 2.96x | 0 |
| mid f16 prefill off 25% | 500.24 | 500.84 | (213, 1024, 346) / 2.96x | 0 |
| mid raw decode auto 50% | 84.44 | 82.47 | (137, 640, 218) / 2.94x | 96/288/96 |
| mid raw decode auto 25% | 98.58 | 97.22 | (190, 896, 304) / 2.95x | 96/96/96 |
| mid raw decode off 50% | 83.69 | 82.53 | (213, 1024, 346) / 2.96x | 0 |
| mid raw decode off 25% | 96.85 | 97.05 | (213, 1024, 346) / 2.96x | 0 |
| tiny raw prefill auto 100% (p128, complete) | 12.34 | 12.81 | (0, 0, 0) | 20/80/20 |
| tiny raw prefill off 100% (p128) | 14.35 | 15.45 | (220, 1024, 357) / 2.87x | 0 |
| tiny f16 prefill auto 100% (p128, complete) | 14.45 | 14.88 | (0, 0, 0) | 20/80/20 |
| tiny f16 prefill off 100% (p128) | 16.27 | 16.34 | (220, 1024, 357) / 2.87x | 0 |

Cache misses == uploads in every case and identical between baseline/new: mid raw prefill
auto 50% 1466/evict 1338, auto 25% 1932/evict 1868, off 50% 2130/evict 2002, off 25%
2130/evict 2066; mid f16 prefill auto 50% 918/evict 790, auto 25% 1172/evict 1108, off both
1278/evict 1150 and 1214; mid raw decode auto 50% 2372/evict 2244, auto 25% 3171/evict 3107,
off 50% 2173/evict 2045, off 25% 3055/evict 2991; tiny complete 64/evict 0. Complete-cache Auto
prefill (`tiny`, prompt 128) runs `moe_batch_fast` and reports `batch_* = 0` (fast counters
20/80/20), as documented. Decode per-token regression was within noise across rows-on/off
(mid raw auto 50% 3.34→3.18 ms/tok, auto 25% 3.71→3.75, off 50% 3.10→3.02, off 25% 3.53→3.71).

Honest reading: the deterministic effect is **~2.9-3.0x fewer weight passes on legacy-batch
layers only** (2.94-2.96x mid, 2.87-2.91x tiny); synthetic end-to-end wall/prompt time showed
no consistent gain because legacy host-routed execution is dominated by per-layer router
readback/encode and, at partial cache, pack/upload; repeated/interleaved runs varied ±3-8% in
both directions. Bench `batch_*` summary values are per-run medians with min/max range fields
(all measured runs agreed in these runs). Synthetic-only smoke evidence; no real-checkpoint
claim. Bit-exactness is a tested-adapter oracle only (see caveat above).

### Deferred 2C-2b and non-goals

Fast-path device grouping/dedupe (`moe_group.wgsl` with route_bgl bindings 0/1/2, route buffer
4→6 sections, `sorted_pairs`/`tile_len`, `gate_up_dev_rows`/`down_dev_rows`, one extra dispatch
per fast layer; trigger only after Scope A + batch-3 merge if fast-batch weight passes matter) is
deferred with 2C-3 MoE MD batching; see `docs/MOE_PHASE2C_DESIGN.md` §12.6-12.7. Non-goals: no
fast-path/solo multi-row or grouping, no MoE MD, no new quant types/arithmetic, no buffers/params/
bind-group/planner-math/flags changes, no real-arch adapters/MTP/disk tier/LFU, no real-checkpoint
claims, no dense/paged changes.

### Audit follow-up (post-`08b376b`)

Qualified the cross-platform bit-exactness caveat across README/docs/shader headers/comments
(verified on tested RTX 4080 Vulkan adapter; rows-on/rows-off tests are the per-platform oracle;
other WGSL backends/drivers may differ by a few ULP), documented the actual WG-uniform early
return + `nrows = min(ROW_TILE, pair_len - tile_base)` tail behavior, corrected `batch_*` wording
for pinned-partial mixed calls (legacy suffix layers count; fast pinned prefix, solo decode,
`moe_batch_fast`, and the CPU-hybrid GPU-suffix runner contribute 0), made `TestMoeMultiRowOff`
nesting-safe with panic/nested-scope test coverage, and made the bench report per-run `batch_*`
medians with min/max range fields/agreement warning (`records[0]` not assumed). Counts, timings
and synthetic bench numbers are unchanged.
