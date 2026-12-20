# MoE Hybrid GPU Execution + Expert Cache Tiering — Phase 1 Blueprint

Design for Loki (pure-Rust GGUF engine, wgpu 0.20/WGSL, Windows 11 + RTX 4080 16 GB, 100 GB RAM,
NVMe). Target: MoE models (`qwen3moe`, `mixtral` now; later real target files DeepSeek /
MiMo-V2.6-Flash / MiniMax-M3.1-Flash / GLM-5.3-Flash / Qwen4-35B-A3B once formats are known).
Status: Phase 1 (`40ccd0c`), Phase 2A raw GGML expert storage (28 raw types including the nine
low-bit, nine batch-2 and four batch-3 types), CPU MoE grouped/batched prefill + fused decode (`b8ab804`,
`docs/MOE_CPU.md`), Phase 2B-1 (instrumentation, synthetic bench fixtures, 8-row raw WGSL rewrite,
mapped upload ring with its audit follow-ups: pool-only cache reserve + separately budgeted ring,
copy-only ring submission tracked by copy `SubmissionIndex`, corrected stall/poison accounting;
see `docs/MOE_GPU.md`), Phase 2B-2 (device-side routing + fully-resident fast path:
layer-aligned complete cache, `moe_route.wgsl`, `gate_up_dev`/`down_dev` for 28 raw + 3 packed
storage families, single-submit solo/batch fast paths, `--moe-fast-path auto|off`, `fast_*`
counters, planner scratch), Phase 2C-1 (layer-pinned partial fast path; see
`docs/MOE_PHASE2C_DESIGN.md`), and Phase 2C-2 Scope A (row-tile-4 multi-row kernels for legacy
host-routed batch groups, per-pair bit-exact on the tested RTX 4080 Vulkan adapter, additive
`batch_*` perf counters; see `docs/MOE_PHASE2C_DESIGN.md` §12) are implemented. Remaining deferred: 2C-2b fast-path device
grouping, 2C-3 MoE MD batching, LFU/prefetch/disk tier, and real-arch adapters. This Phase 1
blueprint is kept for design rationale and history.

## Scope (Phase 1, one agent worktree)

**MoE GPU execution + host-authoritative GPU expert cache backed by the GGUF mmap**, for
existing `qwen3moe`/`mixtral` semantics and existing GPU weight formats `f16`/`f32`/`q8_0`:

- Host-orchestrated routing per layer: GPU router matvec → readback `n_expert` logits →
  shared Rust routing (`moe::route_logits`/`plan_layer_routes`, identical to CPU semantics) →
  LRU expert cache in a globally shared GPU pool (sharded buffers, slot-addressed WGSL expert
  kernels) → misses packed from GGUF mmap to GPU format and uploaded via `queue.write_buffer`.
- Works for: solo decode, `prefill_tokens` chunked (tokens grouped by expert per chunk so each
  expert uploads once), `verify_tokens` (speculative verify rows), hybrid GPU suffix
  (`--gpu-layers N`), f16/int8 KV, multi-slot concurrency (cache mutex serializes waves; MD/coordinator
  disabled for MoE), KV slot snapshots/prompt cache (unchanged).
- Explicit clear errors for: paged KV (`--kv-page-dir`) + MoE in Phase 1; shared-expert tensors
  (already rejected by `validate_model`); unsupported GPU weight widths (e.g. q8_0 requires
  cols % 32 == 0, f16 requires even cols).
- Deferred (post-2C-2 Scope A): raw WGSL expert kernels for remaining GGML types beyond the 28 supported
  (only legacy repacked SIMD-layout variants `Q4_0_4_4`/`Q4_0_4_8`/`Q4_0_8_8`/`IQ4_NL_4_4`/
  `IQ4_NL_4_8`/`IQ4_NL_8_8` and non-quant float/int remain), 2C-2b fast-path device grouping,
  2C-3 MoE MD multi-slot batching, prefetch/prediction, LFU/trace-driven hot-set policy, disk tier
  (`--moe-expert-dir`), real-arch adapters (shared experts, sigmoid/group routing, MLA, dense lead
  layers, per-layer expert widths, etc.). CPU MoE grouped/batched prefill+verify and fused decode
  are implemented (`docs/MOE_CPU.md`, merged from `b8ab804`); remaining CPU MoE deferrals are
  AVX2-fused gate+up, multi-token quant row-reuse, and real-model benchmarks.

### Parity contract
1. **Cache invariance (bit-exact):** same model/device/KV type/execution mode → GPU MoE logits
   bit-identical for any cache size ≥ 1 slot, including forced eviction/reload every access and
   multi-wave steps (same kernels/order/packed weights).
2. CPU remains semantic oracle via shared `route_logits`; CPU↔GPU not claimed bit-exact
   (different FP reductions/weights formats); synthetic tests assert greedy-token parity on
   well-conditioned fixtures and logits within tolerance.
3. Eviction/reload uses same per-row packing as dense weights (`dequantize_row_simd`/row →
   f16/f32/q8_0 pack) so resident expert bytes == fresh upload bytes.

## Verified current facts (at master ~`04cc1f4`)

- Supported archs: `llama, mistral, qwen2, qwen3, qwen3moe, mixtral` (`config.rs:8-9`);
  `ModelConfig` MoE fields `n_expert, n_expert_used, n_ff_expert` (`config.rs:241-243`),
  `is_moe()` (`250-252`). Metadata keys `<arch>.expert_count`, `<arch>.expert_used_count`
  (default 1, validated 1..=n_expert), `<arch>.expert_feed_forward_length`;
  `<arch>.feed_forward_length` defaults to `n_ff_expert` (`config.rs:559-586`). No shared
  expert / per-layer layout / gating function / expert scales read.
- `validate_model` (`weights.rs:111-171`) for `is_moe` requires `blk.N.ffn_gate_inp.weight`
  `[n_embd,n_expert]`, `ffn_gate_exps` `[n_embd,n_ff_expert,n_expert]`, `ffn_up_exps`,
  `ffn_down_exps` `[n_ff_expert,n_embd,n_expert]`; rejects `ffn_*_shexp.weight`; dense
  `ffn_{gate,up,down}.weight` not required for MoE layers.
- ggml layout: `TensorInfo::cols()=dims[0]`, `rows()=product(dims[1..])`; `GgufFile::matrix`
  flattens `[ne0,ne1,ne2]` to rows=`n_ff_expert*n_expert`/cols=`n_embd` (down rows=`n_embd*n_expert`, cols=`n_ff_expert`).
  `GgufFile` mmap-backed; `tensor_bytes_of` slices.
- CPU MoE (`forward.rs` `forward_layers` ~2007-2204): router matvec on `ffn_norm` state →
  `softmax_in_place` over all n_expert → rank descending `sort_unstable_by` → truncate
  topk=`n_expert_used.min(n_expert)` → renormalize top-k weights by their sum. Expert loop
  sequential ranked top-k: gate/up rows `[e*ffe..(e+1)*ffe)` of flattened `[ne*ffe,n_embd]`,
  `silu(gate)*up`, down rows `[e*n_embd..(e+1)*n_embd)` of `[ne*n_embd,ffe]`, accumulate
  `ffn_out[i] += w*expert_tmp[i]` in ranked order; post-FFN residual add. `matvec_view` →
  `dot_row` (AVX2/quant SIMD kernels, row-parallel ≥128 KiB via `par`). Same routing rule for
  both archs (no per-arch branch). Prefill/verify/forward_prefix_hidden_batch fall back to
  per-token for MoE; `run_batch_chunk` asserts `!is_moe`.
- GPU (`gpu.rs`): `GpuShared::new` rejects MoE (~2252); weights `Vec<wgpu::Buffer>` via
  `weight_index: HashMap<String,usize>`, dense suffixes `attn_{q,k,v,output}` +
  `ffn_{gate,up,down}` per GPU layer + embd/head, dequant whole tensor then pack to
  `GpuWeightFormat` (`F16/F32/Q8_0`: q8_0 = 32-value blocks, 8 words packed i8 + 1 f32 word
  `scale*127`; width constraints: F16 even cols, Q8_0 cols%32==0).
- Bind-group layout `bgl` bindings 0 act(rw),1 aux(ro f32),2 params(uniform),3 state(uniform),
  4 weight ro,5 kv rw,6/7 extra ro weights. `StepKind::{Matvec,Qkv,RmsNorm,QkNorm,Embed,RopeKv,Attn,GateUp,ResNorm}`.
  Runner fields: `act` (ActLayout), `staging` (logits readback), `pre_step/layer_steps/out_steps`,
  `batch: Option<BatchRunner>` with `BatchLayout`, per-op `BatchOp` + `BatchBgKey`, uniform
  params arena (stride `max(64, min_uniform_buffer_offset_alignment)`).
- `prefill_chunk` encodes embed/pre/all layer_ops + copy last norm + out_steps + logits copy,
  submits once, reads logits. `verify_tokens` encodes b rows into `layout.logits`, copies
  `b*n_vocab*4`. MD multi-slot batching (`MdResources`, `try_enable_md`) only dense full-GPU
  non-paged.
- Planner `planner.rs`: `LAYER_WEIGHT_SUFFIXES` dense-only; `build_input` loops suffixes per
  layer (would fail MoE `MissingTensor`); `ff = n_ff.max(n_ff_expert)`; `plan_gpu_layers`.
- `GpuShared::new` / `create_gpu_runners*` signatures currently do not get GGUF source; CPU
  runner holds `Arc<GgufFile>`.
- Engine: `EngineOptions` explicit struct literals at `generate.rs` tests + CLI `load_model` +
  serve `state.rs` / `lib.rs` tests; `load_gpu_backends`, `Engine::load` paging validation
  (`validate_paging_options`), `Engine::kv_paging_stats` → `/props` `kv_paging`; CLI global
  flags in `loki-cli/src/main.rs`; `ServerConfig` in `loki-serve/src/state.rs`.

## Architecture

### 1. Routing (`crates/loki-engine/src/moe.rs`, pure Rust, no wgpu)
```rust
pub(crate) fn softmax_in_place(v: &mut [f32]); // moved verbatim from forward.rs
/// Mutates logits in place (softmax), ranks descending with deterministic tie-break on lower
/// expert index, truncates top_k, renormalizes by sum. Writes (expert, weight) pairs.
pub(crate) fn route_logits(logits: &mut [f32], top_k: usize, out: &mut Vec<(u32, f32)>);

pub(crate) struct MoeExpertGroup { pub expert: u32, pub pair_start: u32, pub pair_len: u32 }
pub(crate) struct MoeLayerRoutes {
    pub topk: u32, pub tokens: u32, pub pairs: u32,
    pub token_ids: Vec<u32>, // len pairs, grouped by expert then ascending token
    pub pair_of: Vec<u32>,   // len pairs, indexed [t*topk + k] -> grouped pair index
    pub weights: Vec<f32>,   // len pairs, indexed [t*topk + k] -> normalized weight
    pub groups: Vec<MoeExpertGroup>, // ascending expert
}
pub(crate) fn plan_layer_routes(router_logits: &[f32], tokens: usize, n_expert: usize, top_k: usize) -> MoeLayerRoutes;
```
CPU `forward.rs` replaces its routing block with `route_logits` (add `routes` to `Scratch`);
remove local softmax. Non-tied logits identical to old behavior.

### 2. Expert slot layout, cache plan, LRU, packing (`crates/loki-engine/src/moe_cache.rs`, pure Rust)
```rust
pub(crate) struct ExpertSlotLayout {
    pub row_words_embd: u32, pub row_words_ff: u32,
    pub gate_words: u32, pub up_words: u32, pub down_words: u32,
    pub slot_words: u32, pub slot_bytes: u64,
}
// new(): validate width constraints (F16 even e & ffe; Q8_0 e%32==0 & ffe%32==0; F32 any);
// gate/up rows = n_ff_expert × row_words(e); down rows = n_embd × row_words(ffe).
pub(crate) struct MoePoolLimits { pub max_buffer_size: u64, pub max_storage_binding_size: u64 }
pub(crate) const MAX_MOE_SHARDS: u32 = 16;
pub(crate) struct MoeCachePlan { layout, shards, slots_per_shard, total_slots, shard_bytes, total_bytes, keys, gpu_layers, n_expert }
/// wanted = min(cache_budget/slot_bytes, keys); cap_per_shard = min(limits)/slot_bytes;
/// shards = ceil(wanted/cap_per_shard) <= MAX_MOE_SHARDS; slots_per_shard = ceil(wanted/shards);
/// total_slots = shards*slots_per_shard.
pub(crate) fn plan_expert_cache(cfg, fmt, gpu_layers, cache_budget_bytes, limits) -> Result<MoeCachePlan, String>;
pub struct MoeCacheStats { slots, shards, keys, resident, hits, misses, evictions, uploads, uploaded_bytes, waves } // serde
pub(crate) struct MoeSlot { shard, local } ; pub(crate) struct MoeMiss { key, shard, local }
pub(crate) struct ExpertCache { /* key_slot[keys], slot_key[slots], prev/next, lru head/tail,
   free_slots, pool pins per wave, wave_gen, stats */ }
// acquire_wave(keys distinct, len <= total_slots): hit -> touch MRU; miss -> take free slot or
// evict LRU unpinned slot (never pinned in this wave), insert MRU, pin for wave, record miss.
pub(crate) fn pack_expert(cfg, fmt, layout, expert, gate, up, down, dst: &mut [u8]) -> Result<(), EngineError>;
```
- Key space: local GPU layer `idx = l - first_layer`; `key = idx * n_expert + expert`.
  Upload map: `idx = key / n_expert`, `l = first_layer + idx`.
- Rows packed with shared row helpers matching dense GPU format exactly (factor a
  `pack_q8_0_row` reused by `gpu.rs::quantize_q8_0`); parallel over rows (`rayon` or existing
  pattern, threshold-guarded).
- **Wave algorithm (cache can be smaller than one layer's unique experts, even 1 slot):**
  split `groups` into waves of ≤ `wave_cap` groups where `wave_cap = min(total_slots,
  uniform-arena capacity, sensible dispatch cap)` — **IMPORTANT:** cap wave size by
  `max_uniform_buffer_binding_size` (each group needs 2 param slots × `param_stride`; plus
  combine), e.g. `wave_cap = max(1, (max_uniform_buffer_binding_size / param_stride - 1) / 2)`
  capped by total_slots; do NOT build an arena for all `total_slots` groups blindly.
  Per wave under cache mutex: `acquire_wave` (pins wave slots) → pack+`queue.write_buffer`
  misses → encode gate_up/down per group → (last wave) combine → submit; release.
  Queue ordering makes slot reuse after eviction safe; host mmap is read-only source (no
  write-back). On pack error poison cache state so later calls error (fail-stop).
- `acquire_wave` pins each acquired slot for the wave so earlier keys in the same wave cannot
  be evicted by later keys; victim selection must skip wave-pinned slots.

### 3. GPU resources & kernels (`crates/loki-engine/src/gpu_moe.rs`, included from `gpu.rs` as `#[path="gpu_moe.rs"] mod moe_gpu;`)
**Shared `GpuShared.moe: Option<GpuMoe>`:**
- `MoePipelines { gate_up, down, combine }` compiled from `weight_format`:
  `shaders/moe_gate_up_{f16,f32,q8}.wgsl`, `moe_down_{f16,f32,q8}.wgsl`, `moe_combine.wgsl`.
- `shards: Vec<wgpu::Buffer>` (STORAGE|COPY_DST, `shard_bytes`), `plan`, `source: Arc<GgufFile>`,
  `state: Mutex<MoeCacheState { experts: ExpertCache, pack_scratch: Vec<u8>, poisoned: Option<String> }>`,
  `first_layer`, `gpu_layers`, `n_expert`.
- New bind group layout `moe_bgl` for expert kernels (7 bindings, 6 storage): 0 `act` (rw
  storage), 1 `route` (ro storage u32), 2 params (uniform, dynamic offset, 64 B), 3 `pool` (ro
  storage, a shard), 4 `moe_act` (rw f32), 5 `moe_tmp` (rw f32), 6 `raw_tables` (ro storage,
  shared 8,480-word IQ2/IQ1/IQ3 lookup tables = 33,920 B). Check
  `limits.max_storage_buffers_per_shader_stage >= 6`.
- Params structs 64 B (`#[repr(C)] Pod`, `size_of==64` tests, mirrored field-for-field WGSL):
  - `MoeGateUpParams { rows: u32, cols: u32, in_off: u32, out_off: u32, gate_off: u32, up_off: u32, pair_start: u32, pair_len: u32, token_ids_off: u32, _p0.._p6 }`
  - `MoeDownParams { rows: u32, cols: u32, down_off: u32, pair_start: u32, pair_len: u32, _p0.._p10 }`
  - `MoeCombineParams { n_embd: u32, out_off: u32, topk: u32, tokens: u32, map_off: u32, w_off: u32, _p0.._p9 }`
  Offsets are f32 element offsets into `act`/`moe_act`/`moe_tmp`; pool offsets are u32 words.

**Per-runner `GpuRunner.moe: Option<MoeRunnerState>`:**
- `route: Buffer` (`u32`, 3*pairs_cap words: `[token_ids | pair_of | weights bits]`),
  `moe_act: Buffer` (`f32, pairs_cap * n_ff_expert`), `moe_tmp: Buffer` (`f32, pairs_cap * n_embd`),
  `params: Buffer` (`UNIFORM|COPY_DST`, `param_stride * max_wave_params`), `router_staging: Buffer`
  (`MAP_READ|COPY_DST`, `BATCH_MAX * n_expert * 4`), `pairs_cap = BATCH_MAX * topk`,
  `max_unique = min(n_expert, BATCH_MAX*topk)`, `decode_bgs: Vec<BindGroup>` per shard
  (bindings act=runner.act, route, params, pool=shards[s], moe_act, moe_tmp),
  `batch_bgs: Vec<BindGroup>` per shard using `batch.act` (empty if no batch).
  `map_off = pairs_cap`, `w_off = 2*pairs_cap`, `token_ids_off = 0`.
- WGSL kernels (same thread count/reduction order as dense kernels: 256 threads, tree reduce):
  1. `moe_gate_up_{f16,f32,q8}.wgsl`: grid `(rows, 1, pair_len)` or `(rows, ceil, pair_len)`
     row-tiled like dense gate_up; workgroup computes output row `row` for pair
     `pair = pair_start + gz`: `tok = route[token_ids_off + pair]`; input `act[in_off + tok*cols..]`;
     gate weights `pool[gate_off + row*row_words + ...]`, up `pool[up_off + row*row_words + ...]`;
     `moe_act[pair*rows + row] = silu(g)*u`.
  2. `moe_down_{f16,f32,q8}.wgsl`: workgroup `(row, gz)` over `rows = n_embd`, `cols = ffe`:
     dot `pool[down_off + row*row_words + ...]` with `moe_act[(pair_start+gz)*cols + ...]`,
     write `moe_tmp[(pair_start+gz)*rows + row]`.
  3. `moe_combine.wgsl`: one workgroup per token `t`, 256 threads over `i < n_embd`:
     `acc=0; for k in 0..topk { p = route[map_off + t*topk + k]; w = bitcast<f32>(route[w_off + t*topk + k]); acc += w * moe_tmp[p*n_embd + i]; }`
     `act[out_off + t*n_embd + i] = acc` — ranked order matching CPU accumulation.

**Dispatch `run_moe_ffn(layer_idx, tokens, routes, batch_mode, in_off, ffn_out_off)`**:
1. `queue.write_buffer(route, 0, token_ids ++ pair_of ++ weights_bits)` (once per layer/index).
2. For each wave of groups (≤ wave_cap): lock state (poison check), `acquire_wave(keys)` →
   for each miss pack into `slot_bytes` scratch & `queue.write_buffer(shards[miss.shard],
   miss.local*slot_bytes, scratch)`; build params arena for wave (gate_up+down per group;
   combine params only on last wave) → one encoder/compute pass dispatch with dynamic offsets;
   submit; release lock.
3. `act` regions: router logits written by router matvec (`act.router`), retained across
   `run_moe_ffn`; `ffn_out` written by combine.

**Solo decode `forward_moe_core(pos, need_logits, from_hidden)`** per GPU layer `idx`:
1. New encoder: (idx==0: embed + `pre_steps` or from_hidden copy) + `layer_attn` steps
   (QKV→…→ResNorm(ffn_norm) producing `act.norm`) + pending previous layer's post ResNorm
   (if any) ordered before this layer's attn? Careful ordering: post-FFN ResNorm of layer
   idx−1 adds `ffn_out` to residual and produces `act.norm` for layer idx; place it at start
   of layer idx's encoder before attn; initial pre_steps handle layer 0 norm; final post of
   last layer goes in final encoder) + router matvec `StepKind::Matvec { rows: n_expert,
   cols: n_embd, in_off: act_layout.norm, out_off: act_layout.router, bias: NO_BIAS }`
   (weight = per-layer `ffn_gate_inp.weight`) + `copy_buffer_to_buffer` router logits →
   `router_staging`; submit.
2. Blocking map `router_staging` (`n_expert*4`), `plan_layer_routes(&logits, 1, n_expert, topk)`.
3. `run_moe_ffn(idx, 1, &routes, false, act_layout.norm, act_layout.ffn_out)` (mask `need_logits`
   irrelevant until final).
4. Final: post ResNorm of last layer + `out_steps` + logits→staging copy; submit; set
   `self.pos = pos + 1`; `read_logits()` if `need_logits`; on read failure roll back `pos`.
`forward()` branches to MoE when `cfg.is_moe()`; `forward_from_hidden` (hybrid) calls
`forward_moe_core` with the hidden input.

**Batch prefill/verify `prefill_chunk_moe` / `verify_tokens_moe`** (requires `self.batch`;
MD disabled for MoE):
1. Write `BatchState{start_pos, tokens: b, kv_off: self.kv_slot_off}` + tokens buf.
2. Per GPU layer idx: encoder: pending post op from prev layer → (idx==0: `ops_embed`, `ops_pre`)
   → batch attention prefix ops incl. ResNorm(ffn_norm) → router batch op
   (`BatchStepKind::Matvec` rows=n_expert, cols=n_embd, in_off=batch_layout.norm,
   out_off=batch_layout.router, weight router) → copy `b*n_expert*4` → `router_staging`;
   submit; blocking read; `plan_layer_routes(&logits, b, n_expert, topk)`;
   `run_moe_ffn(idx, b, &routes, true, batch_layout.norm, batch_layout.ffn_out)`; remember
   pending post op for layer idx.
3. Final encoder: pending post of last layer → prefill (`ops_copy` last token into solo act.norm
   → `out_steps` → logits copy → staging → read_logits) or verify (`ops_head` batch vocab →
   `b*n_vocab*4` copy → staging → `read_logits_rows(b)`); submit; `self.pos = start_pos + b`.
- `BatchRunner` additions: `router_ops: Vec<BatchOp>` (per layer), `post_ops: Vec<Vec<BatchOp>>`
  (per layer single ResNorm), `is_moe: bool`; `BatchLayout.router: u32` (`BATCH_MAX*n_expert`
  floats when MoE else 0); `ActLayout.router: u32` (`n_expert` floats when MoE else 0).
- `try_enable_md` returns immediately if `cfg.is_moe()` (legacy per-slot KV runners; slots
  share `Arc<GpuShared>` and cache mutex; safe).

### 4. Engine / planner / CLI / serve
- `GpuShared::new` / `create_gpu_runners*` take `gguf: &Arc<GgufFile>` (retain `source` when
  MoE); remove `is_moe` rejection; reject `cfg.is_moe() && paging.is_some()` with clear
  `EngineError::KvPaging`; per-layer GPU weight list for MoE: `attn_q, attn_k, attn_v,
  attn_output, ffn_gate_inp` (no dense ffn); `ff = max(n_ff, n_ff_expert)`; create `GpuMoe`
  after device creation with budget; backend label includes cache slots/sharding.
- `planner.rs`: MoE-aware `build_input` (suffix list + router tensor), MoE scratch estimates
  (`router` float regions, router_staging, route/moe_act/moe_tmp/params buffers), new:
  `plan_moe_cache_bytes(gguf, cfg, capacity, slots, fmt, kv_type, gpu_layers, budget_mib,
  requested_mib) -> Result<u64, EngineError>`: explicit `Some(m)`: m==0 error/disable, else
  m MiB; `None`: usable = floor(budget * 100/(100+VRAM_HEADROOM_PERCENT)); remaining =
  usable - dense_subtotal; error if < slot_bytes naming flags (`--vram-budget-mib`,
  `--moe-expert-cache-mib`, `--device cpu`).
- `EngineOptions` new field `moe_expert_cache_mib: Option<u64>`. `load_gpu_backends`: if MoE
  and GPU layers>0: `Some(0)` → error for Device::Gpu / fall through to CPU for Auto; else
  compute budget via `plan_moe_cache_bytes` (using `options.vram_budget_mib.unwrap_or(DEFAULT_VRAM_BUDGET_MIB)`)
  and pass into runner creation. Update all EngineOptions literals.
- `Engine::load`: `if paging.is_some() && config.is_moe()` → clear `KvPaging` error. `Inner`
  keeps `moe_shared: Option<Arc<GpuShared>>` (cfg gpu) and `Engine::moe_cache_stats() ->
  Option<MoeCacheStats>` (locks cache state briefly; include poisoned error if poisoned).
- CLI global flag `--moe-expert-cache-mib <MIB>` env `LOKI_MOE_EXPERT_CACHE_MIB` (u64 MiB,
  overflow checked; 0 = disable GPU MoE), `RuntimeFlags`, pass to EngineOptions/`cmd_serve`.
- Serve `ServerConfig.moe_expert_cache_mib: Option<u64>` default None; `/props` adds
  `"moe_cache"` when `engine.moe_cache_stats()` Some (omit for CPU/dense). Update test
  literals; add `/props` presence/absence tests.
- Docs: new `docs/MOE_GPU.md` (design, flags, cache/wave algorithm, stats, limits, test
  results, deferred phases); update `docs/PORTING.md`, `README.md`, `docs/ROADMAP_MODELS.md`
  (MoE status), test counts.

## Files
**New:** `engine/src/moe.rs`, `engine/src/moe_cache.rs`, `engine/src/gpu_moe.rs`,
`engine/src/shaders/moe_gate_up_{f16,f32,q8}.wgsl`,
`engine/src/shaders/moe_down_{f16,f32,q8}.wgsl`, `engine/src/shaders/moe_combine.wgsl`,
`engine/src/test_support.rs` (`#[cfg(test)]` tiny MoE GGUF builder), optional
`examples/moe_cache_bench.rs`, `docs/MOE_GPU.md`.
**Modify:** engine `lib.rs`, `forward.rs`, `gpu.rs`, `generate.rs`, `planner.rs`; CLI
`main.rs`; serve `state.rs`, `compat.rs`, `lib.rs`; docs `README.md`, `docs/PORTING.md`,
`docs/ROADMAP_MODELS.md`.
**Avoid conflicts:** master now has paged KV (`kv_page.rs`, `gpu_paged.rs`, `kv_page` tests,
paged flags); preserve all paged/dense behavior; do not edit paged files except where engine
interfaces require (e.g. `load_gpu_backends` signature callers, `EngineOptions` literals,
`generate.rs` validation); non-paged dense path must stay bit-identical/perf unchanged.

## Ordered steps
1. `moe.rs` + refactor `forward.rs` MoE block to shared routing; tests pass.
2. `moe_cache.rs`: layout, plan, ExpertCache, pack_expert (+ factor q8 row pack from gpu.rs);
   unit tests.
3. Planner MoE-aware + `plan_moe_cache_bytes` + tests.
4. WGSL kernels + `gpu_moe.rs` scaffolding (pipelines, buffers, bind groups, param structs).
5. `gpu.rs` structural changes: `&Arc<GgufFile>` in `GpuShared::new`/creators, MoE weight
   list, `LayerPlan`/MoE runner state, `BatchRunner` MoE fields, `try_enable_md` skip,
   `ActLayout.router`/`BatchLayout.router`, paging+MoE error, label.
6. Decode: `forward_moe_core`, router readback, `run_moe_ffn`, post ResNorm placement,
   `forward`/`forward_from_hidden` branches. Test full-cache vs 1-slot-cache logits bit-exact.
7. Batch: `prefill_chunk_moe` + `verify_tokens_moe`, `prefill_chunk`/`verify_tokens` branches;
   batch bit-exact tests (cache invariance + verify rows).
8. Engine wiring: options field, budget/skip logic, `moe_cache_stats`, paging+MoE error; update
   literals.
9. CLI/serve flag + `/props` + tests.
10. `test_support.rs` tiny MoE fixtures; full test matrix; docs; fmt/check/clippy/tests.
11. Optional bench example + honest measured numbers on synthetic/real MoE if available.

## Test matrix
**Fixtures:** `test_support::write_tiny_moe_model` via `loki_gguf::builder`: arch
`qwen3moe`/`mixtral`, 2–3 layers, n_expert 8, topk 2 (and topk 4 case), e=64, ffe=128,
n_head 2, n_head_kv 2, key/value_len 32, rope_dim 32, vocab 64, ctx 64; source tensor types
F32/Q8_0/Q4_K; distinct seeded weights per expert/layer. GPU tests skip via
`gpu_headless::open()` guard printing skip.
**CPU unit tests:** route_logits vs old sequence/tie-break/renorm edge cases; plan_layer_routes
tokens=1 & 32 mapping/group invariants; layout widths/bytes/errors; plan_expert_cache budgets/
shards/limits/errors; ExpertCache LRU/pinning/waves vs naive oracle (1-slot cache, waves==slots,
stats); pack_expert F32/F16/Q8_0 from F32/Q8_0/Q4_K matches dense dequant + q8 row packing
bit-equal to `quantize_q8_0`; planner MoE layer bytes + budget boundary/override/errors;
CLI flag parse; `/props` absence (CPU/dense).
**GPU tests (RTX 4080):**
1. Solo decode cache invariance for f16/f32/q8_0 GPU formats (+Q4_K source), KV f16/int8,
   both archs: full-cache vs slots {1, topk, total/2, total−1} bit-identical prefill last logits +
   ~12 decode logits; assert misses>0/evictions>0/uploads==misses/uploaded_bytes.
2. Batch/verify: 40-token prompt crossing >BATCH_MAX chunks; full vs 1-slot vs topk cache
   bit-identical; `verify_tokens` 1..=8 drafts bit-identical rows full vs tiny cache.
3. Hybrid MoE suffix (`gpu_layers=1` of 2; 2 of 3): full vs tiny cache logits bit-identical;
   tokens equal all-GPU on conditioned fixture.
4. Multi-slot engine (2 slots, concurrent requests tiny cache): each request greedy tokens
   equal single-slot reference; no deadlock/poison.
5. CPU↔GPU parity: well-conditioned fixture greedy tokens equal; logits within tolerance
   (f16 ≤2e-2, f32 ≤1e-3) — not bit-exact.
6. Prompt-cache/slot snapshot MoE GPU engine: restored prefix identical output.
7. Errors: paging+MoE error; q8_0 width error (e%32≠0 / odd ffe f16); budget below 1 slot;
   `--moe-expert-cache-mib 0` Auto→CPU / Gpu→error; shared-expert fixture still unsupported;
   cache poisoning on pack error fails subsequent calls cleanly.
8. `/props` `moe_cache` presence on GPU MoE (GPU-gated test if feasible) / absence CPU.

## Honest performance expectation (Phase 1)
Host routing needs 2 submits + 1 readback sync per layer (48 layers → est. 5–10 ms/token sync
overhead even at 100% hits; small fully-resident MoE ≈ 60–120 tok/s ceiling). Miss cost:
pack+upload an expert from mmap — f16 ~6.3 MB (for a 35B-A3B-class expert), q8_0 ~3.5 MB,
raw Q4_K would be ~1.8 MB but not usable by Phase-1 WGSL (needs Phase-2 raw-quant kernels).
With 10 GB cache: ~13% of 12k keys fit in f16, ~23% in q8_0. Expect Phase 1 to be sync/upload
bound and potentially slower than optimized CPU on 35B; it is the correctness/cache foundation
and wins on fully-resident smaller MoE and batched prefill. Phase 2 levers: raw-quant WGSL
expert kernels, device-side routing + slot table for resident fast path, MD batching, prefetch/
prediction, LFU/pinning, disk tier via `loki-io`, CPU MoE optimizations. Report real measured
numbers only.

## Key risks
- Uniform arena capacity: wave_cap MUST respect `max_uniform_buffer_binding_size` and
  `param_stride`; add tests with small forced uniform limit/wave cap.
- Refactor `GpuShared::new` signature/Arc<GgufFile> across tests/creators carefully.
- Format width constraints & row packing parity with dense kernels (q8_0 block words/scales).
- Cache poison on partial upload/pack error; hold cache mutex across acquire→write→submit.
- MoE + paged KV rejected in Phase 1 (clear error); MD disabled for MoE.
- Cargo env for worktree: prefix `$env:CARGO_HTTP_MULTIPLEXING="false";
  $env:CARGO_HTTP_TIMEOUT="60"; $env:CARGO_HTTP_LOW_SPEED_LIMIT="0";` (full path
  `C:\Program Files\Rust stable GNU 1.100\bin\cargo.exe` if needed; ignore other toolchain paths).

## Implementation notes / audit fixes (post-`b11c9f9`)

This blueprint above is retained as the original Phase 1 design. Implementation refinements made
during integration and the independent audit:

- **Cache-aware `--gpu-layers auto` for MoE:** `planner::plan_moe_gpu_layers` /
  `plan_moe_from_components` choose the largest layer count whose dense subtotal + headroom +
  expert-cache reserve fits `--vram-budget-mib` (default 12288 MiB). Explicit
  `--moe-expert-cache-mib` reserves exactly that MiB and is validated against the budget for
  Auto and fixed layer counts (`plan_moe_cache_bytes`); 0 disables GPU MoE (Auto -> CPU, explicit
  GPU -> error); budget 0 is rejected even with explicit cache. `GpuPlan.moe_cache_bytes` and
  `total_bytes` include the cache reserve. No feasible GPU MoE plan selects 0 layers (explicit
  GPU errors; Auto falls back to CPU).
- **Exact shard distribution:** `MoeCachePlan.shard_slots` holds exact (possibly unequal) per-shard
  slot counts; `sum == total_slots == wanted` and `total_bytes == wanted * slot_bytes <= budget`.
  GPU shard buffers use per-shard byte sizes and `slot_location` maps global slots to
  `(shard, local)`. (Replaces uniform `slots_per_shard` rounding.)
- **Honest scratch estimates:** planner staging is `n_vocab*4*VERIFY_MAX`; batch layout includes
  `VERIFY_MAX*n_vocab` logits; decode `ActLayout` counts `4*n_embd`; MoE params arena upper bound
  is `4096 * (2*64 + 1)` bytes (`MAX_UNIFORM_ALIGNMENT_BYTES = 4096`; `GpuShared::new` rejects
  devices above the bound for all GPU runners); batch uniform arena uses the same alignment bound.
  MoE pair scratch uses `topk = n_expert_used.min(n_expert).max(1)`, matching runtime runner
  buffers when a config sets `n_expert_used == 0`. Verified by planner lower-bound tests including
  alignments >256.
- **Deterministic non-finite routing:** any NaN logit row -> all logits zeroed before softmax
  (uniform softmax); after top-k truncation and the lower-index tie-break only the lowest
  `min(top_k, n_expert)` expert indices are selected, each with equal renormalized weights;
  `+inf` entries share probability equally; all `-inf` -> zeros; `total_cmp` ranking with
  lower-index ties. Shared by CPU and GPU `route_logits`.
- **Fail-stop poison barrier:** `GpuMoe::ensure_healthy()` is checked at entry to solo decode and
  batch prefill/verify (before attention/router encoding, state writes, or KV mutation) as well as
  inside `run_moe_ffn` per wave. Poisoned `Engine::moe_cache_stats()`/`/props` expose `poisoned`.
- **MoE + paged KV error wording:** "MoE models are not supported with paged KV in Phase 1; omit
  --kv-page-dir" (paging requires the GPU backend; no misleading `--gpu-layers 0`/CPU hint).
- **Test-only shared wgpu device:** under `#[cfg(test)]`, `GpuShared::new` shares one process-wide
  `Arc<Device>`/`Arc<Queue>` (created by the production `create_gpu_device()` helper) because
  Windows/Vulkan starts failing the ~72nd fresh device initialization in one test process. Each
  context still owns all buffers/pipelines/bind groups; `GPU_DEVICE_INIT_LOCK` serializes
  creation. Production (`cfg(not(test))`) still creates one device per `GpuShared`; the serve test
  binary compiles the engine without `cfg(test)` and loads/drops GPU MoE/paged engines through the
  production path, and an engine unit test exercises fresh `create_gpu_device()`
  create/copy-submit/poll/readback/release. MoE GPU test skip guards probe `gpu::gpu_test_available()`
  and print the same no-adapter skip messages.
- **Docs/test claims:** full-slot pack parity is asserted for every source
  (`F32`/`Q8_0`/`Q4_K`) x GPU format (`F32`/`F16`/`Q8_0`), including `Q8_0 -> F32`, multiple
  experts and all gate/up/down rows. GPU quantized-source parity is calibrated against CPU
  reference quantization error: Q4_K prefill `<= ref.max(0.02)*2+0.02`, decode
  `<= ref.max(0.02)*4+0.05`; Q8_0 `<= min(ref.max(0.02)*3+0.02, 0.1)` with greedy-token equality.
  64-byte `size_of`/`offset_of` tests cover the three MoE params structs. No optional bench example
  was added.
- **Follow-up low-risk hardening:** `--vram-budget-mib` is validated via `budget_bytes_from_mib`
  at the top of `load_backends` (0/overflow rejected even on CPU, `--gpu-layers 0`,
  `--moe-expert-cache-mib 0`, and Auto early returns). Fixed MoE layer plans validate/plan budgets
  before device dispatch, so `--device auto` propagates budget failures with flag-naming errors
  instead of falling back to CPU. `GpuShared::new` enforces the 4096-byte uniform alignment bound
  for every GPU runner (dense and MoE); test wave/shard overrides use RAII guards reset on
  drop/unwind; the fresh-device smoke submits a real buffer copy and checks the poll result plus
  mapped readback; Q8_0 source parity uses the widened calibrated bound and keeps greedy-token
  assertions.

## Phase 2A implementation notes (raw GGML expert pool + WGSL kernels)

- **Storage modes:** `ExpertStorageMode::{Packed(GpuWeightFormat), Raw(RawExpertKind)}` with
  `RawExpertKind { gate_ty, down_ty }` over the 28 `RawQuantType` variants: original `Q4_K, Q5_K,
  Q6_K, Q8_0, Q4_0, Q5_0`, low-bit `Q2_K, Q3_K, IQ2_XXS, IQ2_XS, MXFP4, IQ2_S, IQ4_XS, IQ1_S,
  IQ1_M`, batch-2 `Q4_1, Q5_1, Q8_1, Q8_K, Q2_0, Q1_0, IQ4_NL, IQ3_XXS, IQ3_S`, and batch-3
  `TQ1_0, TQ2_0, NVFP4, PTQ1_0` (256-value
  blocks: Q4_K 144 B, Q5_K 176 B, Q6_K 210 B, Q2_K 84 B, Q3_K 110 B, IQ2_XXS 66 B, IQ2_XS 74 B,
  IQ2_S 82 B, IQ4_XS 136 B, IQ1_S 50 B, IQ1_M 56 B, Q8_K 292 B, IQ3_XXS 98 B, IQ3_S 110 B,
  TQ1_0 54 B, TQ2_0 66 B; 128-value: Q1_0 18 B, PTQ1_0 28 B; 64-value: Q2_0 18 B, NVFP4 36 B;
  32-value: Q8_0 34 B, Q4_0 18 B, Q5_0 22 B, MXFP4 17 B, Q4_1 20 B, Q5_1 24 B, Q8_1 36 B,
  IQ4_NL 18 B). Gate and up share one type; down may be
  any supported raw type (Q4_K_M: gate/up Q4_K + down Q6_K; e.g. Q8_K/IQ4_NL, Q2_0/Q1_0,
  IQ3_XXS/IQ3_S). The shared IQ2/IQ1/IQ3 lookup-table buffer at binding 6 is 8,480 u32 words
  (33,920 B; IQ3XXS grid at words 7712..7968 and IQ3S grid at 7968..8480) and is accounted once
  in planner `aux_bytes` (`MOE_RAW_TABLES_BYTES`). Batch-3 adds no table regions: ternary trits
  are computed arithmetically and NVFP4 embeds E2M1/UE4M3 math, so the buffer size is unchanged.
  `ExpertSlotLayout::from_storage` carries `storage`, `gate_ty`, `down_ty`, `row_words_embd`,
  `row_words_ff`, gate/up/down word offsets and `slot_bytes`; `ExpertSlotLayout.storage` is the
  single source of truth (no duplicate `storage` field on `GpuShared` or `MoeCachePlan`), and
  0-GPU-layer Auto plans carry/print no raw expert storage.
- **Raw slot layout:** gate `[ffe][row]`, up `[ffe][row]`, down `[e][row]`, each row containing
  `(cols / block_size) * block_bytes` verbatim GGML bytes padded to `ceil(raw_bytes/4)` u32 words
  (row-end padding zeroed; block bytes are not repacked). `copy_expert_raw` validates every layer's
  tensor shape/type/row width/byte length and copies rows verbatim (contiguous matrix memcpy when
  no padding is needed); packed mode keeps `pack_expert` unchanged. Raw copy failures feed the same
  wave poison/fail-stop path as pack failures.
- **Resolution (`resolve_expert_storage`):** `auto` scans every layer and selects raw iff gate/up
  types match and are supported, down is supported, widths are block-aligned, tensor shapes/bytes
  validate, and types are uniform across layers; otherwise packed `--gpu-weights`. `raw` errors
  clearly naming the tensor/type/width instead of falling back; `f16`/`f32`/`q8_0` force packed.
  `--moe-expert-format` / `LOKI_MOE_EXPERT_FORMAT` / `EngineOptions.moe_expert_format` /
  `ServerConfig.moe_expert_format` expose the request.
- **Planner/labels/stats:** `plan_moe_gpu_layers_with_format`/`plan_moe_cache_bytes_with_format`
  resolve storage before sizing and use raw slot bytes; legacy planner names wrap `auto`.
  `GpuPlan.moe_storage` carries the resolved mode; breakdown appends `, moe experts raw X/Y`; GPU
  backend labels prepend `, moe experts raw X/Y (B/slot)`. `MoeCacheStats` adds optional
  serde-defaulted `storage`, `expert_format`, `gate_type`, `down_type`, `slot_bytes` (legacy JSON
  deserializes `None`); `/props` includes them when present.
- **Raw kernels:** all 28 `shaders/moe_raw_*.wgsl` modules (six original, nine low-bit, nine
  batch-2 `moe_raw_{q4_1,q5_1,q8_1,q8_k,q2_0,q1_0,iq4_nl,iq3_xxs,iq3_s}.wgsl`, and four batch-3
  `moe_raw_{tq1_0,tq2_0,nvfp4,ptq1_0}.wgsl`) each define
  `gate_up`/`down` plus device-routed `gate_up_dev`/`down_dev` compute entry points over the
  existing 6-binding MoE layout, 8-row x 32-lane x 8-value workgroup mapping and tree reduction;
  `MoeRawParams`/`MoeDevParams` are 64 B. Gate/up compiles the gate-type module with entry
  `gate_up`; down compiles the down-type module with entry `down`. Dequant math matches
  `loki-gguf` in f32: original Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0, low-bit Q2_K/Q3_K/MXFP4/IQ2/IQ4_XS/
  IQ1, and batch-2 Q4_1 (`q*d+m`), Q5_1 (d/m + qh bit), Q8_1 (d*i8, `s` ignored), Q8_K (f32 d*i8,
  bsums ignored), Q2_0 ((q-1)*d), Q1_0 (±d sign bits), IQ4_NL (`KVALUES_IQ4NL`), IQ3_XXS/IQ3_S
  (u32 grid tables at binding 6 + sign tables); batch-3 TQ1_0/TQ2_0/PTQ1_0 use base-3
  `trit_value` x pow3 stages and NVFP4 uses UE4M3 scale x0.5 / E2M1 `KVALUES_FP4`. Safe
  tail/LUT simplifications: `KVALUES_FP4` is a module-scope `var<private>` 16-entry lookup
  (naga rejects runtime indexing of `const` arrays), TQ1_0's tail hoists `pow3_at` to `p_lo`/
  `p_hi` with a per-`k` `select`, and PTQ1_0's tail uses a constant `select` pow3 chain; decode
  stays correctness-first per-element f32 and kernel throughput is unmeasured (no perf claim).
  Unaligned
  block bytes use byte/u16/u32 row-base helpers for 2-mod-4 block offsets; `u16_at` fast-cases
  `sh == 0/8/16` (only `sh == 24` reads `pool[w+1]`) so reads never leave the padded row.
- **Verification/tests (merged; Phase 2B-1 implementation):** the Phase 2A/polish
  branch added 23 tests over `40ccd0c` (21 engine incl. 6 audit follow-ups and 1 polish regression
  for `raw_moe` up-type K dims, 1 CLI, 1 serve), and Phase 2B-1 adds 18 tests (2 `moe_perf`
  counters/serde/profile-env incl. `upload_submits`/inflight/stall-ns, 2 `synth_moe` v2-fingerprint/
  preset-size/loadable-fixture smoke, 3 `moe_upload` pure depth/env/`validate_ring_args`/stall-
  threshold tests, 2 planner `default_moe_pool_slots`/fixed-plan ring boundary tests, and 9 RTX
  4080 GPU upload-ring tests: 2 original lifecycle/parity + 7 audit follow-ups covering mixed
  ring/fallback waves, mid-wave staging cleanup, post-acquire/post-copy-submit error poisoning
  (mapped clean + in-flight count), error-after-earlier-wave `ffn_submits`, panic mutex
  recovery/unmap, concurrent runners, packed parity, atomic disable-override path and profile
  off/on). Phase 2B-2 adds 18 tests: 2 `moe_cache` layer-aligned plan/dedicated-slot tests (concrete
  mapping-difference assertions), 13 fast-path tests in `tests_fast` (12 RTX 4080 GPU: route
  kernel vs host semantics incl. NaN/inf/tie cases, route boundaries/max-geometry/stress
  [512 experts/top-64, cap guard, n_expert=1], solo fast vs legacy + exact counters, all
  storage families x f16/int8 KV (now 58 cases: 28 raw solo types incl. nine low-bit + nine
  batch-2 + four batch-3 types, 4 batch-3 multi-block solo fixtures, 10 odd-block fixtures,
  13 mixed pairs, 3 packed) with exact 2-chunk prefill and per-token counters, multi-block
  raw mixed, chunked prefill + verify rows with exact per-prefix/per-verify counter deltas, hybrid
  suffix + concurrent two-slot runners, fast-vs-fast bit-exact across 1/2 shard layouts, poison
  fail-stop at entry, ineligible partial cache (P=0) stays legacy, ready gate/transition/rewind, full-GPU
  forward_from_hidden fast+poison; plus 1 CPU `moe_fast_dims_ok` predicate test), 1 config
  `MoeFastPath` lowercase serde/parse test, 1 GPU engine integration test (Auto vs Off
  tokens/counters, complete cache, default planner; extended with Auto prompt-cache repeat,
  snapshot save/erase/restore, speculative prompt-lookup verify) and 1 CLI `--moe-fast-path` test;
  server `/props` tests now assert `moe_fast_path` echo. H1 shared-memory barrier race fixed with
  distinct per-stage arrays + barrier after Pass-1 stats read; eligibility unified in
  `fast_plan_eligible`/`moe_fast_dims_ok` (unsupported dims never publish `fast_ready`). Combined
  with the 54 Phase 1 MoE tests already in `40ccd0c`, the tree has 126 MoE tests (Phase 1 + 2A +
  2B-1 + 2B-2 + low-bit + batch-2 + batch-3 + batch-3 full-scale follow-up) plus Phase 2C-1's 16
  new tests and master's 12
  runnable CPU MoE tests (+1 ignored bench writer). Workspace with Phase 2B-2 + Phase 2C-1 +
  low-bit + batch-2 + batch-3 raw + background autosave:
  **592 unit/integration tests pass + 2 `loki-io` doctests = 594 passing test cases, 2 ignored
  helpers** (engine 363 passed of 364, CLI 13, GGUF 75 passed + 1 ignored, tokenizer 7,
  registry 4, serve 56, loki-io 74; RTX 4080 zero skips, no-adapter 95 skip lines; Phase 2C-2
  Scope A adds 7 engine tests: 3 CPU + 4 GPU, rows-on vs rows-off bit-exact on the tested RTX
  4080 Vulkan adapter for packed + all 28 raw types (rows-on/rows-off tests are the per-platform
  oracle; other backends/drivers may differ by a few ULP), partial-pinned/fast-batch/chunked/
  multishard/multiwave/poison/snapshot, plus `batch_*` counters; see `docs/MOE_PHASE2C_DESIGN.md` §12). Fast vs
  legacy logits measured worst 4.334e-4 across all 58 storage cases (28 raw incl. nine low-bit +
  nine batch-2 + four batch-3, 4 batch-3 multi-block solo fixtures, 10 odd-block fixtures,
  13 mixed pairs, 3 packed) x f16/int8 KV (route weights 2.98e-8 edge / 5.96e-8 stress;
  solo ~3.6e-7); fast-vs-fast across shard layouts is bit-exact; seated complete fast path requires
  the layer-aligned cache to be complete (`resident == keys`); Phase 2C-1 adds the layer-pinned
  partial prefix fast path (16 new tests: 8 CPU `moe_cache`, 7 RTX GPU `tests_pinned`, 1 GPU engine
  integration; pinned prefix warmed from token 0, `fast_layers == P*fast_calls`, mixed vs Off
  2e-3 synthetic tolerance + argmax equal, multishard vs single-shard partial bit-exact, complete
  keyspaces that fail layer alignment also prefix-pinned, slot!=key execution covered, eager
  preload failure/mid-call poison tested, preload stats in `moe_perf`; see
  `docs/MOE_PHASE2C_DESIGN.md`). Low-bit added 1 GPU test
  (`moe_gpu_fast_lowbit_hybrid_snapshot_and_poison`) plus 6 CPU-only review tests; batch-2 adds 2
  CPU-only handcrafted-block tests; batch-3 adds 2 handcrafted CPU-only tests + 1 shader
  wiring/constant CPU-only test + 1 follow-up full-scale (`expert_value_scale = 1.0`) RTX GPU
  solo parity test, and extends raw coverage to 28 types / 52 RAW_CASES / 58 fast
  storage cases (including odd-block TQ1_0/TQ2_0/NVFP4/PTQ1_0 padded-row fixtures, negative-scale
  and all-zero/all-ones trit handcrafted blocks, E4M3/E2M1 edge values, deterministic IQ3
  end-of-table probes); 54 `gpu_moe`/gpu/audit tests incl. 45 RTX GPU tests; no-adapter
  skip lines 82 then, 83 with the batch-3 follow-up, 91 with Phase 2C-1 (which adds 7 `tests_pinned` RTX tests plus 1 GPU engine
  integration test).
  Phase 2B-1 also rewrote the six original raw shaders (now twenty-eight with the low-bit,
  batch-2 and batch-3 types) to the 8-row/32-lane/8-value mapping (dispatch `row_grid(rows.div_ceil(8))`), added
  `LOKI_MOE_PROFILE` host-stage timers (`/props.moe_perf`), the synthetic `tiny`/`mid` fixtures and
  `moe_cache_bench` example, and the mapped upload ring with `LOKI_MOE_UPLOAD_RING=0` / oversized-
  wave fallback (copy-only submissions tracked by copy `SubmissionIndex`, pool-only cache budget
  with ring accounted separately, actual allocated ring stats in `MoeCacheStats` via
  `GpuMoe::stats()` vs budgeted reserve in plan/labels, thresholded `is_ring_stall`, error-wave
  `ffn_submits`, atomic test override for disable, pure env parser, poison/stall cleanup; audit
  follow-ups listed in `docs/MOE_GPU.md` Phase 2B-1 implementation notes); synthetic before/after
  tables, small-cache runs and fresh parity measurements are in `docs/MOE_GPU.md` (Phase 2B-1
  section). New
  Phase 2A + audit tests cover raw layout/padding/sizes at multi-block (e=512/ffe=768) and padded
  32-block (e=96/96) rows, raw copy exactness + malformed metadata/row-width errors, per-layer
  mixed-type Auto fallback / explicit Raw errors, `raw_moe` K dims including `up_ty`, auto/raw/packed
  resolution, raw stats/serde legacy, raw planner slot budgets/breakdown and 0-GPU-layer plans,
  RTX 4080 raw solo cache invariance + tightened CPU parity (prefill <=1e-2, decode <=1.5e-2;
  near-tie rule both CPU+GPU margins <= min(5e-3, 2*diff); greedy floor >=5/6), finite-checked
  `max_abs_diff`/`assert_argmax_close`/`top2_margin` with per-row CPU/GPU finiteness assertions,
  batch prefill/verify with f16/int8 KV + CPU verify-row/chunked parity, forced multi-wave/shard
  all types, mixed hybrid suffix + int8 snapshot, poison + copy-failure-after-acquire poisoning
  (hook stays armed on hit-only waves), Q6_K negative-scale and handcrafted edge-block
  kernel-vs-`quant.rs` parity (per layer/expert/tensor block phase, reduced extreme scales),
  multi-slot interleaved decode/sibling poison, engine Auto raw vs explicit packed labels/stats, CLI
  `--moe-expert-format`, and serve `/props` raw stats. Measured merged-fixture slots: mixed
  Q4_K/Q6_K 765952 B vs 2359296 B f16 (3.08x smaller; Q4_K 3.56x, Q5_K 2.91x, Q6_K 2.44x, Q8_0
  1.85x, Q4_0 3.43x, Q5_0 2.82x); planner e=256 fixture remains 128000 B vs 393216 B (3.07x);
  CPU prefill diffs 0.0013-0.0066, decode max 0.0022-0.0101; handcrafted edge blocks measured
  prefill 0.000882-0.002981 and decode max 0.001209-0.005166 (bounds 8e-3 prefill / 1.5e-2 decode,
  ~2.7-2.9x worst-case headroom; argmax 7/7, floor >=6/7). Batch-2 adds nine raw types (Q4_1,
  Q5_1, Q8_1, Q8_K, Q2_0, Q1_0, IQ4_NL, IQ3_XXS, IQ3_S), four mixed pairs, table extension to
  8,480 words / 33,920 B, slot savings 1.75x-14.22x vs f16 at e=512/ffe=768 (32-block types at
  e=96/ffe=96 1.78x-3.43x, mixed Q4_1/Q5_1 3.00x), measured solo prefill 0.0012-0.0031 / decode
  0.0020-0.0045 (conditioned Q8_K/Q2_0/Q1_0 fixtures, greedy 6/6) and handcrafted prefill
  0.00098-0.00208 / decode max 0.0013-0.0034 (argmax 7/7). Batch-3 adds four raw types
  (TQ1_0/TQ2_0/NVFP4/PTQ1_0), no table extension, slot savings 3.56x-9.44x vs f16 at
  e=512/ffe=768 (1.75-4.5 bits/value), measured solo prefill 0.00137-0.00397 / decode
  0.00163-0.00535 and handcrafted prefill 0.00122-0.00366 / decode max 0.00159-0.00488
  (argmax 7/7); full-scale (`expert_value_scale = 1.0`) solo check with fixed near-tie-free
  tokens prefill 0.00343-0.00389 / decode max 0.00494-0.00570 (argmax 7/7); fast sweep worst
  4.3344498e-4 across 58 storage cases (re-verified after the low-risk NVFP4 LUT / TQ tail
  simplifications; solo/handcrafted numbers unchanged); batch-3 handcrafted tests include
  nonzero sparse NVFP4 edge phases, independent E4M3 anchors and a base-3 packing identity. No
  real MoE model throughput claims (batch-3 kernel throughput is unmeasured and correctness-first;
  no perf claim); raw kernels for remaining GGML types (legacy repacked layout variants +
  non-quant float/int only) remain deferred.
