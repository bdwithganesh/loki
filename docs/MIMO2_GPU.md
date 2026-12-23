# MiMo-V2.6-Flash (`mimo2`) GPU / hybrid backend

Status: **full GPU forward, prefix-hybrid execution, batched chunked prompt
prefill, GPU router selection, fused RoPE+KV and an explicit host-RAM expert
cache with threaded read-ahead implemented** in
`crates/loki-engine/src/mimo2/gpu.rs` with WGSL kernels in
`crates/loki-engine/src/shaders/mimo2_*.wgsl`. The existing CPU runner
(`--device cpu` / `--gpu-layers 0`) is unchanged. CPU speculative decoding
(prompt-lookup / draft GGUF) is supported; the GPU/hybrid backend accepts the options and
falls back to standard decode. NextN/MTP execution, paged KV, slot snapshots, selectable
int8 KV and vision/audio input remain deferred and are rejected explicitly. See
[`SPECULATION.md`](SPECULATION.md).

## Coverage

| Stage | Implementation | Location |
|---|---|---|
| Token embedding | GPU (raw GGUF Q8_0 blocks or F32); decode single-token + batched `[tokens][hidden]` | `mimo2_embed_q8.wgsl`, `mimo2_embed_f32.wgsl`, `mimo2_embed_batch.wgsl` |
| Pre-attention RMSNorm | GPU f32 (batched prefill reuses the same kernel with one workgroup per token) | existing `rmsnorm.wgsl` |
| Fused `attn_qkv` projection | GPU raw Q8_0/F32 GEMV decode; batched GEMV reuses each weight across a 4-token tile | `mimo2_gemv_q8.wgsl`, `mimo2_gemv_f32.wgsl`, `mimo2_gemv_batch_q8.wgsl`, `mimo2_gemv_batch_f32.wgsl` |
| Partial RoPE (first 64 dims, per-layer theta), V `value_scale` + KV store | GPU, **fused into one dispatch** on decode; batched variant writes full-attention KV directly and sliding-window rows into a per-chunk temp buffer committed to the ring after attention | `mimo2_rope_kv.wgsl`, `mimo2_rope_kv_batch.wgsl` |
| KV cache store | GPU-resident f32: full caches `[pos][kv][192]` / `[pos][kv][128]`; SWA `min(capacity, 129)`-row rings | `mimo2_rope_kv*.wgsl` |
| GQA attention (full causal + sliding window 129 + raw `attn_sinks` logits dropped from probabilities) | GPU decode; batched causal attention with per-`(token, head)` scratch and chunk-temp/ring source selection | `mimo2_attn.wgsl`, `mimo2_attn_batch.wgsl` |
| `attn_output` projection + residual | GPU GEMV with residual add (decode and batched) | `mimo2_gemv_*.wgsl` |
| Dense SwiGLU FFN (block 0; any non-MoE text block) | GPU gate/up + SiLU-mul + down with residual (decode and batched) | existing `silu_mul.wgsl`, `mimo2_silu_batch.wgsl` + GEMV |
| MoE router matrix (`ffn_gate_inp.weight`) | GPU f32 GEMV (decode and batched) | `mimo2_gemv_f32.wgsl`, `mimo2_gemv_batch_f32.wgsl` |
| Router selection (sigmoid + bias, top-8, lower-index tie-break, ascending ids, unbiased normalization) | **GPU kernel** matching CPU `moe_route` semantics; returns compact top-k ids (+ GPU-resident normalized weights) | `mimo2_route.wgsl` |
| Routed raw experts: Q3_K gate/up + Q4_K/Q5_K down (Q3_K down also supported) | GPU via existing raw expert `gate_up_dev`/`down_dev` kernels over a contiguous active-expert wave; batched prefill routes all chunk tokens per layer, greedily packs contiguous token waves whose expert union fits the active buffer, stages each unique expert once, and references it for every selecting `(token, rank)` pair; SiLU-mul fused in gate/up; weighted combine uses batched combine | `moe_raw_q3k.wgsl`, `moe_raw_q4k.wgsl`, `moe_raw_q5k.wgsl`, `mimo2_expert_combine.wgsl`, `mimo2_expert_combine_batch.wgsl` |
| F32 expert tensors (synthetic/tiny fixtures only) | Resident GPU f32 decode path; batched prefill falls back to the sequential per-token path (preserves tiny golden bit-for-bit parity) | `mimo2_gemv_f32.wgsl`, `mimo2_scale_add.wgsl` |
| Final RMSNorm + untied output head | GPU (raw Q8_0 or F32 GEMV); batched prefill projects only the last chunk token's hidden state for logits; logits read back to CPU for sampling | `mimo2_gemv_*.wgsl` |
| NextN/MTP blocks 48..50 | validated and loaded, not executed (deferred) | CPU parser |

All RNG/sampling, tokenizer, chat-template and token accounting stay on the
CPU. Router selection is now on the GPU (`mimo2_route.wgsl`): one invocation
per token computes sigmoid logits, ranks by `sigmoid + bias` with lower-index
tie-breaking, emits the selected expert ids in ascending order and writes the
unbiased normalized weights directly in GPU storage (decode `expert_w`, batch
`batch.route_weights`). The host reads back only the `topk` u32 expert ids
(32 bytes for the reference top-8 vs. 1024 bytes of router logits before this
pass; one readback per MoE layer per decode token or per prefill chunk). The
selection kernel is unit-tested against host `moe_route` (including ties,
bias promotion, finite infinities/signed zero and very negative logits).
Ordering uses an IEEE-754 total-order key matching Rust's `f32::total_cmp`
(including signed zero and NaN payload order). Router logits/bias are expected
to be finite in normal operation; NaN payload/sign canonicalization differs
between host libm and WGSL `exp`, so non-finite NaN inputs are outside the
cross-engine bit-parity contract (the GPU kernel remains deterministic and
still returns sorted distinct valid ids).

## Batched prompt prefill

`prefill_batch` processes prompts in chunks of up to **16 tokens by default**
(`Mimo2GpuOptions::prefill_chunk` / `--mimo2-prefill-chunk` accepts `1..=32`;
`1` forces the original sequential per-token path). Batched prefill is enabled
only when **every** MoE layer in the GPU prefix uses raw packed experts;
F32-expert layers (including mixed raw + F32-expert synthetic models),
single-token requests, prefill chunk 1, batch scratch buffers that do not fit
the adapter's `max_buffer_size` / `max_storage_buffer_binding_size`, and
configurations whose batch reservations cannot fit the VRAM budget or active
storage-binding limit fall back to sequential decode automatically (the summary
reports the effective `prefill_chunk = 1` on fallback).

- **Dense/attention pass per chunk:** embedding, RMSNorm, QKV, batched GEMV
  for all projections, fused batched RoPE+KV, causal full/SWA attention with
  `sinks`, output projection + residual, dense SwiGLU and router projection +
  GPU route selection are submitted once per layer for the whole chunk.
  Batched GEMV uses one workgroup per output row and up to four tokens per
  tile so each weight load is reused across the tile while keeping the same
  per-token accumulation/reduction order as the decode GEMV.
- **Causal masking and SWA correctness:** full-attention layers write the
  chunk's new K/V rows directly into their per-position cache. Sliding-window
  layers write scaled K/V rows into per-chunk temp buffers; batched attention
  reads old positions (`j < chunk_start`) from the ring and new positions
  from the temp buffers, and after attention the host encodes copies of the
  chunk rows into the ring in token order. This prevents later chunk positions
  from overwriting ring rows that earlier chunk queries still need when the
  chunk size exceeds (or approaches) the ring span.
- **MoE waves:** after the per-layer router kernel, the host reads back the
  chunk's `tokens * topk` expert ids and greedily packs contiguous token waves
  whose union of selected experts fits the wave cap
  (`min(active_slots, VRAM cache slots)`, with `active_slots = 2 * topk`
  when batching is enabled, else `topk`). Each unique expert is staged once
  into the active buffer, hit/miss accounting is shared with decode, and the
  existing raw `gate_up_dev`/`down_dev` kernels run over all pairs of the wave
  (input/output offsets use the contiguous chunk activation layout); a
  batched combine kernel accumulates each token's weighted expert outputs.
  If a cache is enabled, the wave cap never exceeds cache slots so entries
  committed for one wave cannot evict another entry still being uploaded in
  the same wave.
- **Hybrid runners:** the GPU prefix processes each chunk in batch mode and
  returns one hidden vector per token; `Mimo2HybridRunner::prefill_batch`
  feeds those hidden vectors through the CPU tail in order. Mixed
  batched-prefix + decode/rewind replay is covered by tests.
- **Wave splitting / fallback:** any capacity or wave-count limit is handled
  by splitting into smaller contiguous token waves; if any batch scratch
  buffer exceeds the adapter's buffer/binding limits or the batch reservations
  would exceed the VRAM budget, the shared context disables batching and uses
  the sequential path (the planner/loader check batch scratch sizes before
  allocating them).

## Host-RAM expert cache and read-ahead

- **Budget:** `--host-expert-cache-mib N` / `LOKI_HOST_EXPERT_CACHE_MIB`
  (also `Mimo2GpuOptions::host_expert_cache_mib`, and `EngineOptions::
  host_expert_cache_mib`) sets the explicit host-heap LRU budget for packed
  expert slots. `None` uses `min(32 GiB, physical host RAM / 8)` (12 GiB on a
  96 GiB host, capped at 32 GiB; 8 GiB conservative fallback when physical RAM
  cannot be queried), so multiple models or smaller hosts do not blindly
  reserve 32 GiB each; explicit budgets can opt in up to the 1 TiB maximum
  (`--host-expert-cache-mib`). `Some(0)` disables the explicit heap tier (mmap
  staging only). Values above 1 TiB are rejected by `validate_mimo2_options`;
  the CPU `mimo2` path rejects explicit host-cache options like the other GPU
  expert-cache flags, and non-`mimo2` architectures reject
  `--host-expert-cache-mib` / `--mimo2-prefill-chunk` explicitly.
  An explicit positive budget smaller than one packed expert slot (or on a
  model with no raw-cached MoE experts) is an error rather than a silent
  disable.
- **Storage:** each cache slot holds one complete packed expert slot (the
  exact same byte layout as the VRAM active wave / cache slot, 12,976,128 B
  for the reference checkpoint), allocated lazily with fallible
  `try_reserve_exact`; allocation failure or a too-small automatic budget
  simply degrades/disables the host cache without panicking and never affects
  inference correctness (explicit undersized budgets are rejected earlier).
  Slots are capped by `total_keys` (raw MoE layers x experts). LRU eviction
  reuses allocated slot buffers.
- **Hit/miss path:** foreground staging checks the host cache first and copies
  a hit directly into the staging slab. On a host miss it packs from the GGUF
  mmap into staging (parallel rayon staging with `--moe-fast-path auto`,
  serial with `off`) and inserts the packed slot into the host cache
  afterwards. Misses that a background prefetch has already claimed are
  awaited (condvar) and then copied, avoiding duplicate reads; a failed
  prefetch releases the claim so the foreground packs it itself.
- **Threaded read-ahead:** when prefetch is enabled, a dedicated
  `mimo2-host-prefetch` worker receives wave/layer hint lists (the next
  batched MoE wave while the current wave stages/runs, and previous-token
  routes on decode) and materializes missing slots into the host cache while
  the main thread/GPU continues. `--moe-fast-path off` disables the prefetch
  worker as well as parallel staging. Prefetch claims are RAII-guarded (a
  worker panic/unwind releases the pending marker and wakes foreground
  waiters), and shutdown sets an atomic stop flag checked between keys so a
  dropping prefetcher does not drain queued hints before joining. This is a
  threaded read-ahead over the
  GGUF mmap; `loki-io`'s block-container overlapped I/O is not used because
  GGUF expert tensors are non-contiguous slices of an mmap rather than a
  fixed-block container.
- **Accounting/reporting:** `Mimo2ExpertCacheStats` adds
  `host_slots`, `host_resident`, `host_allocated_bytes`, `host_hits`,
  `host_misses`, `host_evictions`, `host_prefetches`;
  `ModelInfo.mimo2_gpu` adds `host_expert_cache_slots`,
  `host_expert_cache_bytes`, `host_expert_cache_slot_bytes` and
  `prefill_chunk`; the backend label appends
  `host cache <slots> slots / <MiB> MiB` (or `host cache disabled`).
  Cache hit/miss/upload/eviction counters are **unique packed-expert key**
  counts: decode top-k ids are distinct so this is per rank, while a batched
  MoE wave deduplicates experts selected by multiple tokens/ranks and counts
  each unique key once; host hit/miss counters similarly count unique keys per
  foreground phase, and prefetch completions are counted in `host_prefetches`.
- **Invariance:** host cache enabled/disabled, hit/miss/eviction and
  prefetch completion are pure performance tiers. Tests cover bit-exact cache
  hits/LRU eviction and deterministic condvar handshakes in
  `mimo2/host_cache.rs`, bit-exact prefetcher output in `mimo2/gpu.rs`, and
  bit-identical batched outputs across host cache disabled/enabled/replayed
  runs in `tests/mimo2.rs`.

## Memory tiering

Reference checkpoint: 151,608,437,152 bytes (508 tensors; Q8_0 119 / F32 248 /
Q3_K 94 / Q4_K 45 / Q5_K 2) on an RTX 4080 16 GB + 96 GB RAM.

- **VRAM (dense):** non-expert matrices are uploaded once at load in raw GGUF
  storage (Q8_0 raw blocks for embeddings/head/attention/dense FFN, F32 for
  norms/sinks/router, F32 or Q8_0 for synthetic fixtures). For the reference
  checkpoint the executed non-expert weights are about **6.50 GB** (attention
  + block-0 dense FFN + routers + embeddings + untied head; NextN glue is not
  uploaded).
- **VRAM (KV):** f32 KV aligned to the CPU layout: 9 full-attention layers
  (`capacity` rows, 4 KV heads x `(192 + 128)` f32) and 39 sliding-window
  rings (`min(capacity, 129)` rows, 8 KV heads x `(192 + 128)` f32) per slot.
  That is **27.19 MiB at ctx 64**, **54.38 MiB at ctx 128** and
  **409.1 MiB at ctx 8192** per slot. Every engine slot owns its own GPU KV
  buffer and the VRAM budget accounts `kv_bytes_gpu * slots`; the CPU
  `SlotState` allocates the same `min(capacity, swa_span)` ring rows, and
  `Engine::kv_cache_bytes_at(capacity, _)` returns this exact per-slot formula
  for the CPU, full-GPU and hybrid runners (`ModelInfo.kv_cache_bytes` matches
  it). The whole GPU KV lives in one storage buffer per slot; it must fit the
  device storage-binding limit (2 GiB on the tested Vulkan adapter, roughly
  46k context tokens for the full layers) or load returns a clear error
  suggesting `--ctx-size`; the Auto planner also rejects prefixes whose
  per-slot KV would exceed that binding limit.
- **VRAM (experts, LRU):** a bounded LRU cache of uniform expert slots
  (`2 x Q3_K gate/up + max down` packed rows, **12,976,128 B/slot** for the
  reference model). It is sharded into <=2 GiB buffers to respect the storage
  binding limit. By default the cache fills the remaining VRAM budget after
  dense weights, KV (for all engine slots), scratch, active wave and 10%
  headroom; `--vram-budget-mib` changes the budget and
  `--moe-expert-cache-mib` sets/limits the cache explicitly (`0` disables the
  VRAM cache and streams every expert).
- **Batched-prefill reservation:** batched prefill doubles the active wave
  buffer to `2 * topk = 16` slots (reference **207.6 MB**) and allocates batch
  activations, batch attention score scratch (`chunk * heads * capacity`),
  batch MoE act/tmp buffers, route index/weight/slot buffers and chunk K/V
  temp buffers. At ctx 128 the reference extra reservation is roughly
  **+109 MiB** total (8 extra active slots = 99 MiB plus ~10 MiB batch
  scratch), so the reference default 12288 MiB budget shrinks the VRAM cache
  from the previously recorded 388 slots / 4801 MiB to roughly **379 slots /
  ~4690 MiB**. Exact values are computed from the checkpoint at load and
  reported in `ModelInfo.mimo2_gpu`; the planner's fixed-byte estimate includes
  the default batch reservation. If the budget cannot fit the batch
  reservation it automatically falls back to sequential prefill and the
  smaller single-wave active buffer. On the reference budget slack remains
  well above one token's 376-slot working set, avoiding decode cache thrash.
- **Active wave:** the routed experts of the current decode layer (or current
  batch wave) are copied into a contiguous buffer. Cache hits are copied
  VRAM-to-VRAM; misses are materialized on the host and uploaded once, then
  copied into the cache shard if a slot was assigned.
- **Host RAM (explicit heap LRU):** packed slots live in the fallible heap
  cache described above (default `min(32 GiB, physical RAM / 8)`); misses materialize from the
  mmap-backed GGUF tensors into a reusable host staging slab (parallel rayon
  when prefetch is on). OS page cache still backs the mmap reads on a host
  cache miss. Thus hot experts do not fault mmap pages on repeated accesses,
  and a bounded host budget prevents unbounded heap growth on 96 GB+ hosts.
- **Scope:** per token the fixed GPU-resident weights cost no disk reads; only
  expert misses touch host memory/storage (at most 8 x ~12.4 MiB per MoE
  layer; ~4.5 GB/token if every access misses).

## Options and engine integration

- `--device auto` (default): tries the GPU/hybrid backend, falls back to the
  unchanged CPU backend when no adapter/initialization is available.
  `--device gpu` requires the GPU backend and reports initialization errors.
  `--device cpu` (or `--gpu-layers 0`) uses the original CPU runner with
  unchanged options and output.
- `--gpu-layers all`: all 48 text layers plus output norm/head on the GPU.
- `--gpu-layers N` (`1..47`): **hybrid prefix** — GPU executes text layers
  `0..N-1` and returns the 4096-value residual stream; the CPU runner executes
  layers `N..47` plus output norm/head with the exact CPU kernels. GPU and CPU
  each own KV for the layers they execute and advance in lockstep (`reset`,
  `rewind`, `prefill_batch` replay work; a CPU-tail failure resets both tiers so
  positions can never skew). `--gpu-layers 0` is the CPU-only path; values
  above 48 are rejected explicitly instead of being clamped.
- `--gpu-layers auto`: picks the largest GPU prefix whose dense weights (plus
  embedding, KV for **all slots**, scratch, batch reservation and active wave),
  per-slot KV binding limit and any explicit `--moe-expert-cache-mib` budget
  fit `--vram-budget-mib` (default 12288 MiB) with 10% headroom; the aux
  estimate counts the exact per-layer norm/sink/router-bias/inv-freq floats.
  On the reference checkpoint at ctx <= 8192, one slot, it selects all 48
  layers. A 0-layer plan from budget alone falls back to CPU for
  `--device auto` (with an explicit `cpu (mimo2 auto: 0/48 ...)` label) and
  errors clearly for `--device gpu`; option-driven planner/init errors
  (explicit cache budget too large, KV binding overflow, invalid options) are
  returned as errors rather than silently falling back to CPU. `--device auto`
  falls back to CPU only when no usable GPU adapter is available.
- `--vram-budget-mib N`: budget for GPU weights/KV for all slots/scratch/
  batch scratch/active wave/cache (validated positive; 10% headroom reserved).
  Fixed GPU allocations plus the expert cache must fit; errors name the
  weights/KV/scratch/cache breakdown and slot count. All storage allocations
  are checked against the adapter's `max_buffer_size` and
  `max_storage_buffer_binding_size` and fail with a clear error instead of a
  validation panic.
- `--moe-expert-cache-mib N`: VRAM expert LRU budget in MiB (`0` = streaming
  without a VRAM cache; omitted = auto-fill leftover; a positive value smaller
  than one slot/top-k wave or exceeding `--vram-budget-mib` errors, as does a
  planner prefix that cannot fit the requested cache). Maximum accepted value
  matches the 256 GiB option bound.
- `--host-expert-cache-mib N`: explicit host-RAM packed-expert LRU budget in
  MiB (`0` disables the heap tier; omitted = `min(32768, physical RAM / 8)`;
  maximum 1048576 MiB; explicit positive budget below one packed expert slot
  or for a model without raw MoE experts errors). Independent of the VRAM
  budget; rejected on the CPU `mimo2` backend and on non-`mimo2` architectures.
- `--mimo2-prefill-chunk N`: MiMo2 GPU batched-prefill chunk size in tokens
  (`1..=32`; omitted = 16; `1` forces sequential prefill). Rejected on the CPU
  `mimo2` backend and on non-`mimo2` architectures; parsed/validated in
  `EngineOptions::mimo2_prefill_chunk`, CLI, and serve config.
- `--moe-expert-format auto|raw`: raw GGUF expert storage is used. Forced
  `f16`/`f32`/`q8_0` packed expert formats are rejected for `mimo2`.
- `--moe-fast-path auto|off`: `auto` = parallel host staging and background
  host-cache prefetch worker; `off` = serial staging and no prefetch worker.
  Both produce identical tokens.
- `--gpu-weights` must stay at the default (`f16` is the raw-GGUF-storage
  marker); `f32`/`q8_0` are rejected. `--kv-type int8`/`f32` are rejected
  (the backend reports `kv_type = "f32"`). NextN/MTP drafting,
  `--prompt-cache-dir` snapshots, paged KV flags (`--kv-page-dir`,
  `--kv-pool-mib`, `--kv-page-kib`) and vision/audio remain rejected with
  `mimo2:` `UnsupportedFeature` errors on both CPU and GPU paths. CPU speculative
  decoding is supported; GPU/hybrid speculative options fall back to standard decode.
- `ModelInfo.backend` reports `gpu (mimo2, <adapter>, 48/48 layers, kv f32,
  experts raw Q3_K gate/up + Q4_K/Q5_K down, expert cache <slots> slots /
  <MiB> MiB (<shards> shards), host cache <slots> slots / <MiB> MiB, vram
  budget 12288 MiB, prefetch on)` or `hybrid (mimo2, ..., N GPU layers (first)
  + M CPU layers, ...)`; the CPU backend keeps `cpu (mimo2)`.
  `ModelInfo.mimo2_gpu` carries the structured layout summary (`backend`,
  `adapter`, `gpu_layers`, `cpu_layers`, `slots`, per-slot `kv_bytes_gpu`,
  total `kv_bytes_gpu_total = kv_bytes_gpu * slots`, per-slot `kv_bytes_cpu`,
  `dense_weight_bytes`, `expert_format`, cache slots/bytes/shards, host
  cache slots/bytes/slot bytes, `prefill_chunk`, `vram_budget_mib`,
  `prefetch`); `ModelInfo.mimo2` and `kv_type = "f32"` are unchanged, and
  `kv_cache_bytes` is the per-slot f32 KV bytes (GPU prefix + CPU tail)
  matching `kv_cache_bytes_at` at the reported capacity. NextN warning text
  now says "text-only runner". `loki-info` keeps its existing CPU-probe
  behavior; `run`/`chat`/`bench`/`serve` report the actual loaded GPU/hybrid
  backend.
- `Mimo2GpuOptions` exposes tuning/test knobs on the public runner constructors
  (`vram_budget_mib`, `expert_cache_mib`, `host_expert_cache_mib`,
  `prefill_chunk`, `fast_path`, plus optional cache-slot and per-shard slot
  caps used by the eviction/sharding tests).
- At the time of this branch the CLI `--gpu-layers` guard still rejected explicit GPU layers for
  `qwen4exp`, `minimaxm31_sakura` and `glm5-next`; `mimo2` was no longer rejected.
  After the Qwen4 GPU branch also merged, the final guard rejects only
  `minimaxm31_sakura`, `glm5-next`, `muse-glimmer` and `deepseek_v41`, accepting explicit
  `--gpu-layers` for both `mimo2` and `qwen4exp`. `loki inspect` is unchanged.

## Correctness and parity

- **Tiny fp32 golden fixture** (2 layers: full+dense, sliding+MoE with F32
  experts, hidden 16, ring window 5): GPU sequential logits match the committed
  CPU golden within **2.68e-7** max abs (argmax identical at all 8 positions),
  `prefill_batch` falls back to the sequential path for F32 experts and equals
  sequential forward bit-for-bit, reset/replay is deterministic, and hybrid
  split=1 matches within **1.19e-7**.
- **Quantized synthetic fixture** (3 layers, hidden 256: full dense + 2 sliding
  MoE with Q8_0 dense, Q3_K gate/up, Q4_K/Q5_K down, F32 norms/sinks/router):
  GPU decode vs CPU max abs logit difference **4.47e-8** across 7 positions
  (argmax identical), repeated GPU runs bit-identical, hybrid splits 1 and 2
  match within **2.24e-8 / 3.73e-8**. The default batched prefill path matches
  the sequential GPU output within **1.49e-8** (and CPU within **2.98e-8**)
  with identical argmax; hybrid batched GPU-prefix + CPU-tail matches the
  sequential hybrid output bit-for-bit (**0.0**).
- **Batched prefill chunks, ring wraparound, mixed paths:** a 24-token prompt
  crossing the 5-row synthetic sliding ring matches sequential GPU output
  within **1.49e-8** for default chunk 16 and explicit chunks 4/8/16, follows
  with a decode token, and rewind(8) replaying a decode prefix + batched tail
  also matches within **1.49e-8**; hybrid batched prefill and rewind+batch
  match sequential hybrid within **1e-4** bound (measured ~0 / <=1.5e-8).
- **Batched F32 dense path:** a mixed fixture with all dense/embedding/head
  tensors converted to F32 and raw experts matches sequential GPU within
  **7.45e-9** on the batched path, exercising the F32 batched GEMV residual
  and F32 batch embedding kernels.
- **Host-cache/GPU-router unit tests:** host-cache LRU/eviction/hit/miss
  copies are bit-exact, disabled/too-small budgets disable cleanly, a pending
  prefetch blocks waiters until completion and releases on failure, the
  prefetch worker materializes slots byte-identically to `pack_expert_slot`,
  and the GPU route kernel matches CPU `moe_route` ids exactly and weights
  within 1e-5 across 256-expert top-8, all-ties, bias-promoted, mixed and
  extreme-negative cases.
- **Prior real checkpoint measurements (retained from the previous pass; not
  re-run in this pass):** single-token forward parity token 59604 at ctx 32
  full 48-layer GPU vs CPU max abs diff **7.95e-4**, cosine **0.9999999995**,
  identical top-5 tokens; real greedy France chat returned `Paris` on full GPU
  (`--gpu-layers auto`) and hybrid `--gpu-layers 47`. The real MiMo GGUF file
  was externally removed from the local models directory before this pass, so real
  model timing and France re-verification could not be re-run; synthetic
  fixtures and microbenchmarks above are the measured evidence for this pass.

## Measured performance (RTX 4080 16 GB, Vulkan, Ryzen 9 7950X, 96 GB RAM)

Reference file: 151,608,437,152 bytes. Numbers in the table below are single-slot,
ctx 128, default GPU full config recorded in the **previous pass** (48 layers,
388-slot/4801 MiB expert cache, prefetch on). The reference checkpoint was
externally removed before this pass, so those real-model numbers are historical
baseline evidence, **not re-measured** here.

| Measurement (previous pass, not re-run) | CPU (existing recorded single run) | GPU/hybrid measured |
|---|---|---|
| Load | `info` 0.38 s (no tensor payload upload) | 3.3-9.5 s (validates 508 tensors + uploads ~6.5 GB dense weights + compiles WGSL) |
| 21-token chat prompt prefill | **136.9 s cold disk** (~0.15 tok/s) | full GPU: **15.5-19.8 s warm** (1.1-1.4 tok/s), **33-44 s first-touch** (0.6-0.8 tok/s); hybrid 47: 15.4 s warm prefill; auto: 15.5 s |
| Decode throughput | **~0.2 tok/s** (single cold sanity run) | CLI `--ignore-eos --max-tokens 5`: prompt 16.78 s (1.25 tok/s), decode 5 tokens 5.02 s (CLI reports **1.00 tok/s**; 4 post-prefill forwards ≈ 1.25 s/step); 30-token ignore-eos decode earlier: 64.0 s for 30 tokens (~0.47 tok/s reported, 2.1 s/token cold-ish); warm repeated GPU runner loop after expert pages are cached: **0.55-0.95 s/token** (~1.1-1.8 tok/s) |
| Relative | baseline | ~**7-9x faster prompt prefill** (warm) and ~**3-5x faster decode** than the recorded CPU run; large run-to-run variance is expert NVMe/OS-cache miss dominated |

**This pass measured on RTX 4080 (synthetic 3-layer quant fixture, 32 tokens,
warm caches):** release test binary sequential prefill `14.45 ms` (2,215 tok/s)
vs batched chunk-16 `1.95 ms` (16,430 tok/s), a **7.42x synthetic speedup**
(debug test binary: sequential `~21.6-24.1 ms` vs batched `~2.85-2.97 ms`,
7.6-8.1x); max logit diff `1.49e-8`. The synthetic
fixture is tiny enough that removing one submit/sync per MoE layer per token
and batching projections dominates; absolute times do not represent the real
151.6 GB checkpoint. Release-binary and real-model re-measurement was blocked
by the missing artifact. Expected real-model effect (honest estimate, not
measured): warm prompt prefill should improve from eliminating
per-token/per-layer synchronization (47 router readbacks per token become 47
per 16-token chunk), batching dense projections/attention/dense FFN and
running two-token expert waves; however expert NVMe/mmap/I/O remains dominant
when cold, and a 16-slot active-wave union can only group a few tokens per
wave, so first-touch gains are expected to be modest (roughly 1.1-1.6x) and
warm gains larger (roughly 1.5-3x, mostly from synchronisation/launch
elimination and helper-kernel reuse). Decode gains are expected to be smaller
(roughly 5-20%): fused RoPE+KV removes one dispatch and redundant K/V traffic
per layer on dense layers and removes a dispatch per layer versus the old
two-dispatch RoPE/KV store (a tiny GPU route-selection dispatch replaces the
host sort, while the readback shrinks from 1024 B of logits to 32 B of ids),
host-RAM LRU hits replace mmap page faults with heap copies, and ~109 MiB less
VRAM cache headroom is the trade-off.

Dispatch/command accounting for the reference topology (48 text layers: 1
dense + 47 MoE, 9 full + 39 sliding): decode executes **529** compute
dispatches/token with logits (was 530; dense layer 10 vs 11, each MoE layer
still 11 = norm1, QKV, fused RoPE+KV, attention, attn_out, norm2, router,
route-select, gate_up, down, combine), with one router sync/readback of 8 u32
per MoE layer instead of 256 f32; batched prefill submits one
embedding submit + one dense/attention/router submit per chunk-layer plus one
submit per MoE wave; all bind groups and parameter buffers for batch ops are
prebuilt at load and per-layer uniforms are written once per wave/layer rather
than per token.

## Limits and deferred work

- **Not yet GPU-resident / deferred:** NextN/MTP blocks 48-50 are validated
  but not executed; MTP verify, paged KV, slot snapshots/
  prompt-cache persistence, int8/f16 KV selection (the GPU runner keeps the
  f32 KV semantics), packed GPU weight/expert formats, vision/audio input and
  Hugging Face/SafeTensors conversion remain rejected/deferred. CPU speculative
  decoding is supported; GPU/hybrid falls back to standard decode.
- **Batched prefill scope:** all MoE layers in the GPU prefix must be raw
  (F32-expert synthetic models, mixed raw/F32-expert models, and
  `prefill_chunk = 1` use sequential per-token prefill); default
  chunk is 16 (option supports 1..32); wave grouping is limited to contiguous
  token ranges and the active-wave slot cap, so experts shared only across
  non-contiguous tokens or across waves are not deduplicated within a layer;
  F32 dense/embedding/head and F32 router batches are supported and tested.
- **Router sync:** router selection is on the GPU, but the host still reads
  back the compact top-k expert ids once per MoE layer per token/chunk because
  the host-mmap and host-RAM staging tiers need expert ids; weights never
  round-trip through the CPU.
- **KV buffer limit:** one GPU KV buffer must fit the device storage binding
  (2 GiB on the tested adapter); very large `--ctx-size` values fail with a
  clear error rather than paging (paged KV is deferred).
- **Host tier:** explicit heap LRU + threaded read-ahead (not IOCP, because
  experts are non-contiguous GGUF mmap slices). Prefetch hints are the next
  batched wave and previous-token routes; there is no cross-token speculative
  expert predictor.
- **Hybrid direction:** `--gpu-layers N` puts the **first** N layers on the
  GPU (opposite of the dense last-N suffix convention); the CPU tail owns its
  own state (full caches grow lazily, sliding rings allocate the same
  `min(capacity, swa_span)` rows) while reporting only its used layers in
  `kv_bytes_cpu`/`kv_cache_bytes`. A CPU-tail error resets both GPU and CPU
  tiers.
- **Model info command:** `loki info` still loads with the CPU probe path to
  validate weights without uploading them; use `run`/`serve` or
  `Engine::load(Device::Gpu)` to see the GPU/hybrid backend label and
  `mimo2_gpu` summary.

## Tests and verification

Added/updated in this branch:

- `tests/mimo2.rs`: `mimo2_tiny_golden_gpu_parity_determinism_and_hybrid`,
  `mimo2_quantized_synthetic_gpu_parity_and_hybrid` (now also checks batched
  prefill vs sequential GPU/CPU parity),
  `mimo2_gpu_batched_prefill_chunks_ring_cache_and_options` (24 tokens,
  chunks 4/8/16/default, SWA ring wrap, post-prefill decode, rewind+batch
  mixed replay, host cache disabled/enabled/replay bit-identity and stats,
  hybrid batched prefill and rewind),
  `mimo2_gpu_batched_prefill_f32_dense_path_parity`,
  `mimo2_gpu_batched_prefill_microbench` (asserts sequential summary chunk 1,
  batched summary chunk 16 and host-cache residency/miss counters before timing),
  `mimo2_gpu_prefill_chunk_edges_multiwave_and_fallbacks` (chunks
  2/3/5/15/32/default, `prefill_chunk=1` summary, `start_pos>0` split
  continuation, cache-limited multi-wave splitting with 2-slot cap, streaming
  stats `uploads == misses`, invalid chunk rejection),
  `mimo2_gpu_mixed_raw_f32_experts_use_sequential_prefill_fallback`,
  `mimo2_gpu_budget_fallback_disables_batching_when_batch_scratch_does_not_fit`
  (finds a budget where sequential fixed allocations fit but batch scratch
  does not, asserts `prefill_chunk=1`, and a larger budget re-enables 16),
  `mimo2_gpu_kv_accounting_matches_cpu_for_capacities` (CPU/GPU/hybrid
  `kv_bytes_at` equality at ctx 3/4/5/16/64/128/8192 including
  capacity-below-ring), `mimo2_gpu_cache_eviction_sharding_streaming_and_serial_staging`
  (3-slot/3-shard evictions, `expert_cache_mib=0` streaming, parallel vs serial
  staging bitwise, replay determinism; eviction replay uses `prefill_chunk=1`
  to preserve its bitwise decode-replay assertion),
  `mimo2_gpu_runner_new_rejects_invalid_hand_built_configs`, and
  `mimo2_real_gpu_greedy_reports_speed` (env-gated by `LOKI_MIMO2_MODEL`; runs
  the 21-token France prompt with `max_tokens=4, ignore_eos`, asserts `Paris`
  and prints prompt/decode stats, then loads hybrid `--gpu-layers 47`, checks
  `kv_cache_bytes_at`/GPU+CPU KV consistency, asserts `Paris`, and skips
  cleanly when no GPU adapter is available). All GPU tests are gated on the
  `gpu` feature. Option/guard helpers were updated for GPU/hybrid acceptance,
  `--gpu-layers 49` rejection and continued deferred-feature rejection.
- `mimo2/gpu.rs` unit tests: storage-limit and exact aux-count helpers,
  batch scratch-size/device-limit and host-cache slot-budget helpers,
  multi-wave planner splitting/mapping, raw/F32 completeness, prefetch claim
  drop releasing pending keys, explicit host-cache rejection on dense-only
  models and invalid `prefill_chunk` rejection, planner multi-slot KV /
  KV-binding / explicit-cache-budget checks, shared multi-slot VRAM budget +
  summary totals on the GPU, induced staging failure leaving the cache
  untouched before a successful retry, hybrid CPU-tail error resetting both
  tiers (`forward_hidden` on a full runner errors), GPU route-selection parity
  vs CPU `moe_route` on ties/bias/256-expert top-8/extreme/infinite logits
  (NaN inputs assert deterministic sorted distinct GPU ids; finite-logit
  precondition documented), and the host prefetch worker materializing slots
  bit-exactly.
- `mimo2/host_cache.rs` unit tests: bit-exact hits/LRU eviction, disabled or
  too-small/overflowing budgets, rejection of wrong-sized data, fallible
  allocation failure leaving the cache empty, automatic default cap from
  physical RAM (`min(32 GiB, RAM/8)`, 8 GiB unknown-RAM fallback), and the
  condvar waiter handshake on prefetch finish/failure (deterministic
  blocked-waiter observation, no fixed sleep).
- `tests/formats.rs`: non-`mimo2` architecture rejects
  `--host-expert-cache-mib` and `--mimo2-prefill-chunk` with a clear
  `UnsupportedFeature` error before backend selection.
- `generate.rs` unit test
  `validate_mimo2_options_accepts_gpu_hybrid_and_rejects_deferred_features`
  (extended for host-cache acceptance/maximum, `mimo2_prefill_chunk` accepted
  in range and rejected out of range/on CPU); `loki-cli` guard/CLI parse tests
  cover `--host-expert-cache-mib` (0/positive/overflow/bad values and help
  text), `--mimo2-prefill-chunk` (1..=32 parse, 0/33/bad rejection, help text),
  and the guard now rejects only
  `qwen4exp`/`minimaxm31_sakura`/`glm5-next`/`muse-glimmer`/`deepseek_v41`
  and accepts explicit `--gpu-layers` for `mimo2`.
- Existing CPU golden/quantized/chat parity tests are unchanged and still pass
  bit-for-bit; dense/paged GPU regression hashes remain unchanged
  (`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` /
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`).

Workspace verification in this pass: `cargo test --workspace` = **990
unit/integration + 2 doctests = 992 passed** (2 ignored helpers; RTX 4080
adapter, zero GPU skips), `cargo check --workspace --all-targets` and
`cargo check -p loki-engine --features fixtures --all-targets` report zero
warnings, `cargo check -p loki-engine --no-default-features --all-targets`
compiles with zero warnings, and release `loki-cli` + `loki-engine
--features fixtures --examples` builds succeed. With
`LOKI_GPU_ADAPTER=__no_such_adapter__` the GPU tests skip cleanly (see the
counts recorded in the repository test log and README/REFERENCE); `--device
auto` CPU fallback occurs only because adapter probing fails. No-adapter
`mimo2` tests print explicit `skipping ...` lines and the suite still passes.
