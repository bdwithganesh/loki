# Full-stack tiered offloading (`--offload-mode`)

This document describes Loki's unified offload planner and the reusable
host-RAM / NVMe expert tiers added for standard llama-family models (`llama`,
`mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral`). It covers the mode model,
CLI flags/budgets, runtime components, the on-disk expert pack format, roofline
estimates, measured results, and honest limits.

Related docs: [MOE_GPU.md](MOE_GPU.md) (GPU MoE caches/upload rings),
[PAGED_KV.md](PAGED_KV.md) (GPU paged KV disk tier),
[NATIVE_IO.md](NATIVE_IO.md) (overlapped/IOCP I/O), [MOE_CPU.md](MOE_CPU.md),
[CPU_AVX512.md](CPU_AVX512.md), [STORAGE_KINGSTON_GEN5.md](STORAGE_KINGSTON_GEN5.md),
[RESEARCH_TRILLION_SCALE.md](RESEARCH_TRILLION_SCALE.md).

## 1. What was added

| Component | File | Responsibility |
|---|---|---|
| Unified planner / roofline | `crates/loki-engine/src/offload.rs` | `OffloadMode`, `OffloadPolicy`, `TierGeometry`, `TierPlan`, `plan_offload`, `geometry_from_gguf`; pure (no GPU/I/O) |
| Host RAM LRU tier | `crates/loki-engine/src/host_cache.rs` | fallible byte-budgeted LRU (`HostCache`) with shared `Arc` entries and LRU/BTree recency; `HostSlabPool` (fallibly pre-allocated 4 KiB-aligned staging slabs) |
| NVMe record store + prefetch | `crates/loki-engine/src/disk_stream.rs` | `RecordStore` (fixed block-aligned records over `loki-io::OverlappedFile`) and `PrefetchRing` (2-4 aligned staging buffers, worker thread, batched overlapped reads, FIFO delivery, recycle-on-drop, cancellation/shutdown) |
| CPU MoE expert tier | `crates/loki-engine/src/expert_tier.rs` | shared `Arc<ExpertTier>` combining `HostCache` + optional disk pack/`PrefetchRing` + mmap fallback; exact raw `gate/up/down` slices for standard MoE routed experts |
| Engine wiring | `crates/loki-engine/src/{generate.rs,forward.rs,cpu_moe.rs}` | options validation/resolution, `ModelInfo.offload` plan, `Engine::expert_tier_stats()`, CPU and hybrid CPU-prefix expert dispatch (single-token decode and grouped batch prefill/verify) |
| CLI / server | `crates/loki-cli/src/main.rs`, `crates/loki-serve/src/{state.rs,compat.rs}` | new global flags, `/props.offload` (plan) and `/props.offload_runtime` (tier counters) |
| Benchmark fixture | `crates/loki-engine/examples/offload_bench.rs` | synthetic MoE baseline vs host-RAM vs disk-pack (cold/warm) benchmark with token-equality assertion |

All cached/streamed bytes are exact raw copies of the GGUF tensor slices, so
tiered execution is **bit-identical** to the untiered CPU path (verified for
host-RAM, disk-pack, and reloaded-pack modes in `moe_cpu_host_and_disk_expert_tiers_are_bit_exact`).

## 2. Modes

`--offload-mode <auto|cpu|gpu|gpu+ram|cpu+gpu|gpu+disk|cpu+disk>` (env
`LOKI_OFFLOAD_MODE`, default `auto`; `+` or `-` spelling is accepted).

| Mode | What executes today | Requirements / notes |
|---|---|---|
| `cpu` | AVX-512 CPU forward pass, mmap weights. MoE routed experts use the shared host RAM LRU when `--moe-host-cache-mib`/`--ram-budget-mib` > 0 and/or the disk pack when `--moe-expert-dir` is set. | Dense CPU weights stay mmap-backed (OS page cache is the RAM tier). |
| `gpu` | Existing full GPU offload: all layers + output head resident in VRAM. | Must fit `--vram-budget-mib` (default 12288 MiB, 10% headroom + 32 MiB planning scratch) using GPU-format weight sizes; impossible budgets return an explicit error. Rejects `--moe-expert-dir`/`--moe-host-cache-mib` because full-GPU mode does not consume a host tier. |
| `cpu+gpu` | Existing hybrid layer split: last `N` layers + head on GPU, CPU prefix on CPU. With `--gpu-layers auto`/unspecified the existing GPU planner chooses `N` from `--vram-budget-mib`; explicit `--gpu-layers N` is honoured. | Requires GPU; conflicts with `--device cpu` / `--gpu-layers 0`. For MoE models the CPU prefix can also use the host/disk expert tier (shared `ExpertTier`). |
| `gpu+ram` | GPU suffix in VRAM + host RAM tier for the CPU prefix: MoE CPU-prefix routed experts are cached in the shared host RAM LRU (and optionally the disk pack); dense models use the host RAM budget check for the mmap-backed CPU prefix. | Requires `--ram-budget-mib` or `--moe-host-cache-mib` > 0. Dense prefix weights + CPU KV must fit the RAM budget; MoE prefixes may stream remaining experts through mmap/disk when the cache is smaller than the expert set. |
| `gpu+disk` | Dense models: existing GPU compute + paged/streamed KV disk tier (`--kv-page-dir`/`--kv-pool-mib`/`--kv-page-kib`, Windows IOCP). Planner excludes logical full-capacity KV from the VRAM need, so KV-heavy models fit; `auto` selects `GpuDisk` for dense paged-KV configs when weights+scratch fit. | Dense requires `--kv-page-dir`; MoE GPU+disk expert streaming is **not implemented** on the GPU MoE engine and is rejected up front (before budget/pack validation) with a clear unsupported-mode error (use `cpu+disk` or the existing GPU MoE cache options). |
| `cpu+disk` | CPU forward pass + NVMe expert record pack (`--moe-expert-dir`), streamed through the double/triple-buffered overlapped prefetch ring, with an optional host RAM LRU in front. Dense models use the mmap page cache as their demand-paged disk tier. | MoE requires `--moe-expert-dir`. |
| `auto` | No runtime override for default options (existing `--gpu-layers`/`--device` behavior is preserved). When explicit host/disk budgets are given, auto resolves to the best feasible plan (`gpu` if the whole model fits VRAM, otherwise `cpu+gpu`/`gpu+ram`, `cpu+disk` when a disk expert dir is set, or `cpu`). | Diagnostic plan is always recorded in `ModelInfo.offload`. |

`--offload-mode auto` with only `--vram-budget-mib`/`--gpu-layers` keeps the
previous semantic (the existing GPU planner decides layers); the new planner is
advisory in that case. Explicit modes and explicit host/disk flags are
validated strictly. Every standard-architecture `ModelInfo.offload` is
**reconciled after backend load** with the actual GPU layer count, actual MoE
pool/upload-ring residency and any CPU fallback (`executed = true`, notes
describe the resolved backend). Dedicated architectures (`qwen4exp`, `mimo2`,
`minimaxm31_sakura`, `glm5-next`, `muse-glimmer`, `deepseek_v41`) do not
execute the generic offload policy and report `ModelInfo.offload = None`;
their layout is reported in the architecture-specific summaries. MoE GPU modes
(`cpu+gpu`, `gpu+ram`) defer the exact layer split to the existing cache-aware
GPU MoE planner and include the min two-slot expert-cache reserve in planning;
the first-use expert pack is built lazily only if a CPU/hybrid prefix runner is
actually created (never for a full-GPU outcome or a rejected configuration).

Dedicated backends (`qwen4exp`, `mimo2`, `minimaxm31_sakura`, `glm5-next`,
`muse-glimmer`, `deepseek_v41`) keep their own options and reject the new
fullstack offload flags with a clear error (glm5-next additionally accepts
`--moe-host-cache-mib` as its GPU host-RAM expert-cache alias). All dedicated
backends report `ModelInfo.offload = None` rather than synthesizing a
misleading generic advisory plan; their actual layout lives in
`qwen4exp.gpu`, `mimo2_gpu`, `muse_glimmer.gpu`, `glm5_next.gpu` and
`deepseek_v41_gpu` (or the CPU summary fields).

## 3. Flags and budgets

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--offload-mode` | `LOKI_OFFLOAD_MODE` | `auto` | Tier mode above. |
| `--vram-budget-mib` | `LOKI_VRAM_BUDGET_MIB` | `12288` in planner/auto | Existing VRAM budget (MiB, must be >= 1). Used by the planner and existing GPU planner. |
| `--ram-budget-mib` | `LOKI_RAM_BUDGET_MIB` | unset | General host RAM tier budget (MiB, must be >= 1). Also used as the expert cache budget when `--moe-host-cache-mib` is unset. |
| `--moe-host-cache-mib` | `LOKI_MOE_HOST_CACHE_MIB` | unset | Host RAM LRU cache budget for **standard llama-family MoE** routed experts (MiB; `0` disables caching; overrides `--ram-budget-mib` for the expert tier). Rejected on dense models. Distinct from the pre-existing MiMo2-only `--host-expert-cache-mib` (`LOKI_HOST_EXPERT_CACHE_MIB`, GPU host packed-expert heap) and `--mimo2-prefill-chunk`; standard MoE rejects the MiMo2 flag and MiMo2 rejects the standard-MoE flags (each is validated by architecture, with reconciled 0/default/MAX semantics). |
| `--moe-expert-dir` | `LOKI_MOE_EXPERT_DIR` | unset | Directory for the on-disk expert record pack `loki-experts.lokipack` (MoE only). Built on first use, validated/reused afterwards. |
| `--prefetch-slots` | `LOKI_PREFETCH_SLOTS` | `2` | Prefetch ring depth (2 = double-buffered, 3/4 = triple/quad-buffered staging). Values outside 2..=4 are rejected. |
| `--kv-page-dir`, `--kv-pool-mib`, `--kv-page-kib` | existing | - | Existing GPU paged-KV disk tier; satisfies the dense `gpu+disk` mode. |

Validation failures are clean `EngineError::Inference`/`UnsupportedFeature`
errors before any GPU/pack allocation (for example: `--moe-expert-dir requires
an MoE model`, `--moe-host-cache-mib requires an MoE model`, `impossible
offload plan (gpu): ... exceeding the VRAM budget ...`, `cpu+gpu conflicts with
--device cpu`, `gpu+disk MoE expert streaming is not implemented`, invalid
prefetch slots, zero budgets/overflow). Explicit CPU-only modes reject
`--device gpu`; explicit GPU modes reject `--device cpu`.

## 4. Host RAM LRU tier (`host_cache.rs`)

* **Byte-budgeted**: `HostCache::new(budget_bytes)` / `with_mib(mib)` tracks
  `used_bytes`, evicts LRU entries until the new entry fits, and bypasses
  entries larger than the whole budget (`bypassed_oversize`); a disabled cache
  (`0`) bypasses everything (`bypassed_disabled`).
* **Fallible**: `try_alloc_packed`/`try_pack_bytes` use
  `Vec::try_reserve_exact`; `HostSlabPool::new(slots, slab_bytes)` allocates
  every 4 KiB-aligned slab up front with `AlignedBuffer::try_new_blocks` so an
  oversized budget fails cleanly at construction instead of aborting.
* **Shared across slots**: `HostCache` is `Send + Sync`; `get_or_load` loads
  outside the lock and inserts a shared `Arc` handle (duplicate concurrent
  loads are allowed, one canonical entry remains), and never fails if another
  thread evicts the entry before the caller returns.
* **Stats**: budget/used bytes, entries, hits, misses, inserts, evictions,
  evicted bytes, loaded bytes, oversize/disabled bypasses
  (`HostCacheStats`). `HostSlabPool` reports slots, free/checked-out, slab
  size, allocations, returns (drops that returned a slab), and reuses
  (checkouts that re-issued a previously returned slab); the slab pool is an
  experimental reusable primitive, not yet wired into the production
  prefetch ring.
* **Cache invariance**: cached bytes are exact copies; the thread-safe test
  searches/loads/validates identical bytes across 8 concurrent threads while
  remaining bounded by the 4 KiB budget (32 x 128-byte slots).

The expert tier stores one packed `gate|up|down` record per `(layer, expert)`
under key `layer * n_expert + expert`.

## 5. NVMe record store, prefetch ring, and expert pack

### `RecordStore` and `PrefetchRing` (`disk_stream.rs`)

* **Record file**: block-aligned file read through `loki_io::OverlappedFile`
  (`open`/`open_with_engine`); `record_bytes` must be a positive multiple of
  4096. Optional header blocks precede fixed-size records; `read_blocks` reads
  headers through the same overlapped engine; `read_record` is a blocking
  single-record read.
* **Ring**: `PrefetchRing::new(Arc<RecordStore>, slots)` (`slots` 2..=4)
  allocates `slots` aligned buffers fallibly. Total live staging memory is
  bounded by `slots * record_bytes` (`staging_bound_bytes` in `PrefetchStats`).
  `prefetch(&[indices])` validates indices and queues them without I/O on the
  caller thread; a background worker (`loki-disk-prefetch`) gathers as many
  queued records as free buffers allow, submits them in one
  `OverlappedFile::submit(Operation::Read, ...)` batch (native Windows IOCP
  when available, synchronous aligned fallback otherwise), polls cooperatively
  so cancellation is prompt, and pushes completions in **request (FIFO) order**
  into a ready deque keyed by record index.
* **Consumption**: `next_record()` blocks until the next FIFO completion is
  ready and returns `PrefetchedRecord { index, buffer }`; dropping it recycles
  the aligned staging buffer back to the free pool (bounded memory holds under
  arbitrary consumer compute order). `cancel()` sets cancellation, cancels and
  drains any in-flight overlapped batch, wakes waiters with
  `DiskStreamError::Canceled`, and joins the worker; `Drop` does the same with
  shutdown. Invalid slot counts/out-of-range indices/bad layouts return
  `DiskStreamError`.
* **Stats**: slots, record bytes, staging bound, requested, completed, failed,
  bytes read, batches, canceled, `native_iocp`.

### Expert pack (`expert_tier.rs`, `--moe-expert-dir`)

`loki-experts.lokipack` is a single block-aligned file:

* block 0 (4096 bytes, little-endian): magic `LOKIEXP1`, version `u32`
  (`2`), `n_layer` `u32`, `n_expert` `u32`, reserved `u32`, `record_bytes`
  `u64`, `source_identity [u8; 32]`, `payload_checksum [u8; 32]`, 32 reserved
  bytes, then per layer `gate_len`/`up_len`/`down_len` as `u32` triples plus
  `gate_ty`/`up_ty`/`down_ty` as `u8` GGML type ids (16 bytes per layer;
  header capacity is **248 layers** [`MAX_PACK_LAYERS`], enforced with a
  clear error in both layout parsing and header validation);
* blocks `1..`: one `record_bytes` record per `(layer, expert)` in layer-major
  order; each record is the raw `ffn_gate_exps`, `ffn_up_exps`,
  `ffn_down_exps` expert slices concatenated and zero-padded to
  `record_bytes = align_up(max(gate+up+down), 4096)`.

**Identity, types, and integrity (v2):**

* `source_identity` is a deterministic 256-bit content hash (four FNV-1a
  lanes, integrity hash -- not a cryptographic signature) over model
  metadata/config, every tensor's name/type/dims/byte length (so quant-type
  changes are detected even when slice lengths coincide), and all routed
  expert bytes from the source GGUF. Packs from a different fine-tune,
  different quant types, or different tensor layout are rejected with
  `belongs to a different model or quantization (source identity mismatch)`.
* `payload_checksum` is the same 256-bit hash over every record payload byte
  in layer-major/expert-major order. On reuse the full payload is read through
  the prefetch ring and verified; a modified/corrupted byte is rejected with
  `payload checksum mismatch`. (Freshly built packs are trusted after
  `sync_all`; subsequent loads always verify.)
* Per-layer slice sizes **and quant types** are compared in
  `validate_header`; malformed/crafted headers (wrong length, version,
  invalid type ids, `n_layer > MAX_PACK_LAYERS`, out-of-range offsets) are
  rejected without panicking.

**Build/publish safety:** the pack is written on first use to a unique
temporary file (`loki-experts.lokipack.tmp.<pid>.<counter>`, opened with
`create_new`), header placeholder written first and rewritten after the
payload checksum is computed, then `flush` + `sync_all` (plus best-effort
directory sync) and an atomic rename-over (never delete-first). A drop guard
removes the temp file on any error, symlinks at the pack/temp path are
rejected, and concurrent first-use builders each write their own temp and
publish a complete pack (one atomic rename wins; the other replaces with an
identical validated pack). The build is synchronous and proportional to total
routed-expert bytes; hashing/validating the source identity and payload adds
one sequential read pass over the expert bytes/pack at load, so first/next
loads on a large MoE should use the Gen5 volume (`docs/STORAGE_KINGSTON_GEN5.md`).

`ExpertTier` flow for `(layer, expert)`:

1. hit in `HostCache` (exact raw bytes);
2. otherwise disk path (if `--moe-expert-dir`): use the FIFO prefetch ring;
   records read ahead for other prefetched keys are parked in the host cache
   (if enabled and fitting) or a bounded pending map until their `get`; host
   cache hits avoid disk entirely;
3. otherwise copy from the mmap-backed GGUF slices into a fallible packed
   buffer.

Before each MoE layer, the runner prefetches all unique routed experts for
that layer (`tier.prefetch(layer, &experts)`), fetches each unique expert record
once, builds per-pair single-expert `MatView`s over the exact raw slices, and
dispatches all pairs together through `cpu_moe::expert_pairs_ffn_views` (same
cross-pair parallelism and accumulation order as the mmap path). This applies
to both single-token decode (`forward_layers`) and grouped batched
prefill/verify (`cpu_moe::moe_batch_ffn`), and to the CPU prefix of hybrid
`cpu+gpu` / `gpu+ram` runs. Disk fetches are serialized on one mutex (single
NVMe queue); cache hits only touch the cache lock. `ExpertTier` is shared via
`Arc` across all engine slots.

`--moe-host-cache-mib 0` disables RAM caching while still using the disk
stream (each expert is copied out of the staging buffer and the ring recycles
it immediately); `--moe-expert-dir` without a host budget behaves the same
(streaming). Setting both gives a cold disk fill followed by RAM hits.

## 6. Planner and roofline (`offload.rs`)

`TierPlan` (serialized into `ModelInfo.offload`, `loki info`, and
`/props.offload`) contains:

* `requested_mode`, `resolved_mode`, architecture/is_moe/layer counts,
  `n_gpu_layers`, `active_bytes_per_token`, `total_weight_bytes`;
* budgets: `vram_budget_bytes`, `ram_budget_bytes`;
* active-byte route split per token: `vram_active_bytes` (VRAM-resident
  weights), `ram_active_bytes` (pinned host RAM LRU), `stream_active_bytes`
  (mmap/OS page cache/disk tier; the three sum to `active_bytes_per_token`),
  and `pcie_transfer_bytes` (subset of RAM+stream bytes uploaded host->GPU per
  token);
* residency footprint estimates: `vram_resident_bytes`, `ram_resident_bytes`,
  `disk_pack_bytes`, `staging_bytes`, `prefetch_slots`;
* `estimate: RooflineEstimate { vram_bw_gbps, ram_bw_gbps, pcie_bw_gbps,
  disk_bw_gbps, tokens_per_sec_upper, tokens_per_sec_disk_bound, bound }`;
* `notes`: human-readable assumptions, tier sizes, and caveats.

Active bytes per token use quantized tensor byte sizes from the GGUF for
host/CPU/disk bytes and GPU-format sizes (`--gpu-weights` f16/f32/q8_0; via
`planner::tensor_gpu_bytes`) for VRAM-resident/uploaded bytes: dense = all
layers + head; MoE = non-expert weights + `n_expert_used/n_expert` of each
layer's routed-expert bytes + head (KV-cache reads are not included in the
active-byte weight roofline). Because a 4-bit Q4_K_M file expands to ~f16 on
GPU, GPU-mode active bytes/rooflines are larger than the on-disk bytes; each
row's `vram/ram/stream` split in `TierPlan` uses the matching format.
GPU residency checks sum GPU-format layer weights, the GPU-format head, KV for
the GPU layers (unless `--kv-page-dir` paged KV is active, in which case the
logical full-capacity KV is excluded because paged KV lives on disk/in the
bounded GPU pool), a 32 MiB scratch reserve, 10% headroom and -- for GPU MoE
modes -- at least two expert-cache slots (pool + upload ring). `TierPlan` also
records `moe_expert_cache_bytes` / `moe_upload_ring_bytes` included in
`vram_resident_bytes`; after load these are replaced by the actual backend
`slots * slot_bytes` pool and `upload_ring_bytes`, and active GPU-expert bytes
beyond the pool's resident fraction are attributed to PCIe/stream bandwidth.
`executed` distinguishes reconciled live plans from pure/advisory plans.

Default bandwidth constants (GB/s, decimal):

| Tier | Constant | Basis |
|---|---|---|
| VRAM | `TIER_VRAM_BW_GBPS = 600` | RTX 4080 16 GB class |
| Host RAM | `TIER_RAM_BW_GBPS = 55` | DDR5 dual-channel effective |
| Host<->GPU streaming | `TIER_PCIE_BW_GBPS = 32` | practical PCIe upload bandwidth |
| NVMe | `TIER_DISK_BW_GBPS = 14.7` | ~13.7 GiB/s Gen5 sequential (see STORAGE_KINGSTON_GEN5.md) |

Roofline formulas for one decoded token:

```
t_upper = vram_active/VRAM + (ram_active + stream_active)/RAM + pcie_transfer/PCIE
t_disk  = vram_active/VRAM + ram_active/RAM + stream_active/NVMe + pcie_transfer/PCIE
tokens_per_sec_upper      = 1 / t_upper     (streamed bytes assumed prefetched into RAM)
tokens_per_sec_disk_bound = 1 / t_disk      (streamed bytes paid at NVMe bandwidth)
```

`tokens_per_sec_upper` is a **bandwidth upper bound** assuming perfect
residency/prefetch and ignoring kernel efficiency, routing skew, KV traffic,
latency, and prefill; `tokens_per_sec_disk_bound` is the NVMe-limited bound
for the bytes assigned to the stream tier. CPU compute throughput and kernel
efficiency can only make actual tok/s lower. Model-specific planner output is
available via `loki info <model>` (`offload` JSON), `/props` (`offload`,
`offload_runtime`), and `Engine::offload_plan()` /
`Engine::expert_tier_stats()`.

`ModelInfo.backend` also appends a one-line offload summary when a host/disk
expert tier is active (mode, usable host cache budget, entries/used bytes,
disk tier on/off, whether the pack was built on this load).

## 7. Target classes and honest roofline limits

The targets in the task are <=70B at 300+ tok/s and >70B at 150-200 tok/s. On
this workstation class (RTX 4080 16 GB ~600 GB/s, 96 GB DDR5 ~55 GB/s, Gen5
NVMe ~13.7 GiB/s) bandwidth alone makes those targets **impossible for dense
models unless the active parameter set is small enough**. The levers are tier
placement, sparsity/active-parameter pruning, quantization (including raw
low-bit GPU kernels vs f16 upload doubles), and speculative decoding -- never
faked numbers.

Illustrative bandwidth rooflines (`tokens_per_sec_upper` with VRAM or RAM
only; 1 GB = 1e9 bytes):

| Class / geometry | Active bytes/token | VRAM roof (600 GB/s) | RAM roof (55 GB/s) | NVMe roof (14.7 GB/s) | Notes |
|---|---:|---:|---:|---:|---|
| Dense 0.5B Q4 (0.4 GB quantized; ~1.2 GB f16 GPU) | 0.4 GB CPU / 1.2 GB GPU | ~500 (f16) | ~137 | ~37 | Full GPU observed 185-240 tok/s (kernel/launch-bound); 300+ is not reached by 0.5B on this GPU in practice |
| Dense 7B Q4 (~4.1 GB quantized; ~14 GB f16 GPU) | 4.1 GB CPU / 14 GB GPU | ~43 (f16; barely fits 16 GB with KV/scratch) | ~13.4 | ~3.6 | 300+ not reachable on this GPU; full f16 offload may need reduced context/headroom |
| Dense 70B Q4 (~40 GB quantized; ~140 GB f16) | 40 GB CPU / 140 GB GPU | does not fit 16 GB | ~1.4 | ~0.37 | Hybrid 12 GB VRAM (f16) + 28 GB CPU (quantized): 1/(12/600+28/55) = 1.9 tok/s upper bound; 150-300 physically impossible here |
| MoE <=70B sparse (30B-A3B class Q4: ~1-2 GB active quantized, ~3-4 GB active f16) | 1-2 GB CPU / 3-4 GB GPU | ~150-200 (f16) or up to ~600 (4-bit raw) | ~27-55 | ~7-15 | 300+ needs active VRAM-resident bytes <= ~2 GB/token (or speculative amortization): e.g. ~1B active params f16 or raw 4-bit GPU kernels; RAM/disk tiers alone cannot reach 300 |
| MoE >70B sparse (70-140 GB total, top-8, ~4 GB active quantized / ~8+ GB f16) | 4 GB CPU / 8+ GB GPU | ~75-150 (f16) | ~13.7 | ~3.7 | 150-200 only with VRAM-resident hot experts, lower-bit/raw GPU experts or smaller active set, locality-aware cache, and/or speculative decoding; CPU-RAM or NVMe alone is far below target |

Planning examples verified in unit tests (`offload::tests`):

* `gpu_disk_requires_a_disk_resource_and_models_modes` -- dense paged-KV
  `gpu+disk` keeps all layers in VRAM while attributing KV bytes to the disk
  tier; MoE `gpu+disk` models hot experts in leftover VRAM and streams the
  rest with PCIe transfer accounting.
* `cpu_dense_uses_mmap_page_cache_and_roofline_is_honest` -- CPU dense upper
  bound is `55 GB/s / active_bytes`, cold bound is `14.7 GB/s / active_bytes`;
  a 70B-class dense geometry cannot even load `gpu` into 16 GB and its CPU
  roofline is <5 tok/s.
* `moe_sparsity_roofline_demonstrates_active_parameter_lever` -- a 64-layer,
  128-expert top-8 ~41 GiB MoE has ~4 GiB active bytes/token; with a 16 GiB
  host cache only ~40% of active routed experts are RAM-resident, giving
  <50 tok/s upper and <10 tok/s NVMe-limited rooflines. Getting to 150-300
  requires a much smaller active set / higher cache hit rate or higher
  bandwidth than this workstation provides.

## 8. Measured results

### Real dense models (`loki bench`, release build, RTX 4080 Vulkan + 7950X)

Committed local models: `qwen2.5-0.5b-instruct-q4_k_m.gguf` (Qwen2.5-0.5B),
`Qwen3-0.6B-Q4_K_M.gguf` (Qwen3-0.6B), `SmolLM2-135M-Instruct-Q4_K_M.gguf`
(SmolLM2-135M). Benchmark shape: `loki --models-dir <models> <global flags>
bench <file> --max-tokens 64 --runs 3 --json`; decode tok/s taken from the
generated stats. Warm runs (page cache warm), single-machine spot measurements
on a shared workstation; expect run-to-run variance.

Median decode tok/s over 3 warm runs (64-token greedy completion, default
context capacity `min(model.context, 8192)`, prompt `The capital of France
is`); GPU weights `f16`; RTX 4080 Vulkan. `cpu+gpu` uses the existing GPU
planner with the stated `--vram-budget-mib`; `gpu+ram` additionally passes
`--ram-budget-mib 8192` and uses the new planner's suffix count (dense host tier
is mmap/OS page-cache backed, not an explicit pinning cache).

| Model (Q4_K_M) | Mode / flags | Backend label (layers) | Median tok/s (merged tree, two runs) |
|---|---|---|---:|
| SmolLM2-135M | `--device cpu --offload-mode cpu` | `cpu` | 124.7-261.9 |
| SmolLM2-135M | `--device gpu --gpu-weights f16` | `gpu` (30 layers) | 745.7-852.2 |
| SmolLM2-135M | `--offload-mode cpu+gpu --vram-budget-mib 128` | `hybrid(auto): 4 GPU + 26 CPU` | 158.5-232.9 |
| SmolLM2-135M | `--offload-mode gpu+ram --vram-budget-mib 128 --ram-budget-mib 8192` | `hybrid: 2 GPU + 28 CPU` | 203.9-227.9 |
| Qwen2.5-0.5B | `--device cpu --offload-mode cpu` | `cpu` | 48.6-57.3 |
| Qwen2.5-0.5B | `--device gpu --gpu-weights f16` | `gpu` (24 layers) | 371.3-404.5 |
| Qwen2.5-0.5B | `--offload-mode cpu+gpu --vram-budget-mib 768` | `hybrid(auto): 13 GPU + 11 CPU` | 56.6-140.5 |
| Qwen2.5-0.5B | `--offload-mode gpu+ram --vram-budget-mib 768 --ram-budget-mib 8192` | `hybrid: 12 GPU + 12 CPU` | 68.7-118.6 |
| Qwen3-0.6B | `--device cpu --offload-mode cpu` | `cpu` | 40.2-43.3 |
| Qwen3-0.6B | `--device gpu --gpu-weights f16` | `gpu` (28 layers) | 341.7-353.4 |
| Qwen3-0.6B | `--offload-mode cpu+gpu --vram-budget-mib 896` | `hybrid(auto): 8 GPU + 20 CPU` | 82.9-105.2 |
| Qwen3-0.6B | `--offload-mode gpu+ram --vram-budget-mib 896 --ram-budget-mib 8192` | `hybrid: 7 GPU + 21 CPU` | 70.0-105.7 |

Merged-tree measurements include master `a65211b`'s dense-GPU single-pass
prefetched decode/warp-per-row kernels: full-GPU small models now run
~342-852 tok/s (SmolLM2 ~0.75-0.85k, Qwen2.5 ~0.37-0.40k, Qwen3 ~0.34-0.35k;
the master `docs/DENSE_GPU_SPEED.md` trials report ~845/449.6/369.5 tok/s).
The host was under background contention (another VM/agent workload) during
these offload spot runs, so CPU and hybrid rows swing widely; they validate
mode wiring/layer splits, not peak CPU performance. Full-GPU small models are
now launch/bandwidth-bound rather than strictly kernel-bound; hybrid modes are
dominated by the CPU prefix; `gpu+ram`'s planner continued to use its own/auto
layer split (e.g. 12 GPU + 12 CPU on Qwen2.5, 7 + 21 on Qwen3) with throughput
in the same hybrid range. No numbers are extrapolated to large dense models.
Regression smoke on
Qwen2.5-0.5B GPU f16 ctx 512 greedy reproduced the exact saved baseline hashes
(32-token stdout 296-byte UTF-16LE SHA-256
`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`;
16-token dense and paged (`--kv-page-dir --kv-pool-mib 16`) both 158-byte
SHA-256 `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`).

Note: dense `cpu+gpu` uses the existing hybrid layer split; `gpu+ram` on dense
models plans the host-RAM prefix budget and uses the mmap-backed CPU prefix
(OS page cache performs the RAM residency; there is no explicit dense pinning
cache). Dense `cpu` and `cpu+disk` are both mmap demand-paged on the CPU; the
expert `--moe-expert-dir` pack is MoE-only.

### Synthetic MoE fixture (`examples/offload_bench.rs`, release, `--features fixtures`)

This is a synthetic `qwen3moe` fixture (byte-tokenized ASCII vocab, dense F16
attention/router, raw Q4_K/Q6_K experts), **not** a real checkpoint. Command:
`cargo run --release --features fixtures --example offload_bench -- <preset>
<tokens> <host_mib>`. Every mode asserts identical greedy token ids to the
baseline.

Measured on the merged tree (release `offload_bench.exe`, single spot runs;
`tiny`/`mid` presets as defined in `synth_moe.rs`; all runs greedy and
token-identical to baseline). The shared host was under background contention
during these runs (wide variance); the same fixture/pattern held across the
branch-base and merged runs:

| Preset (GGUF) | Host cache | Mode | Decode tok/s (merged spot) | Notes |
|---|---:|---|---:|---|
| tiny (17 MiB, 4x16 top-2) | 32 MiB | CPU baseline (mmap) | 2475.7 (branch-base 4000.5) | 16-token decode, 6.46 ms; small-fixture overhead |
| tiny | 32 MiB | CPU + host RAM LRU | 1187.0 (branch-base 3827.7) | 51 entries; host is a copy+lookup on top of warm mmap |
| tiny | 0 | CPU+disk pack, 3-slot ring, no RAM cache | 250.2 (branch-base 283.6) | 43 MB disk reads over 16 tokens |
| tiny | 32 MiB | CPU+disk pack + host cache | cold 2557.5 / warm 4705.7 | cold fills RAM; warm hits; v2 pack builds atomically |
| mid (298 MiB, 8x32 top-4) | 64 MiB | CPU baseline (mmap) | branch-base 576.6 | 8-token decode |
| mid | 64 MiB | CPU + host RAM LRU | branch-base 296.8 | cache smaller than working set (~256 MB) -> LRU thrash |
| mid | 0 | CPU+disk pack, 3-slot ring, no RAM cache | branch-base 67.4 / merged 56.2 | 1.02 MB records |
| mid | 64 MiB | CPU+disk pack + host cache | branch-base cold 116.1 / warm 120.1 | working set exceeds 64 MiB cache |
| mid | 512 MiB | CPU baseline (mmap) | merged 435.4 (branch-base 526.0) | 8-token decode, 18.38 ms |
| mid | 512 MiB | CPU + host RAM LRU | merged 391.4 (branch-base 398.1) | 223 entries, 0 evictions, 657 hits |
| mid | 0 | CPU+disk pack, 3-slot ring, no RAM cache | merged 56.2 (branch-base 68.3) | 142 ms decode |
| mid | 512 MiB | CPU+disk pack + host cache | merged cold 396.5 / warm 329.0 (branch-base cold 373.5 / warm 508.0) | host contention made warm spot lower than cold in the merged run; branch-base warm recovers ~97% of warm mmap baseline |

Honest interpretation: on these small synthetic fixtures the mmap baseline is
already warm in the OS page cache and the expert matrices are tiny, so the host
RAM tier **does not beat the warm mmap baseline** (it adds a copy on first
touch plus lookup/Arc overhead; for `mid` with a 64 MiB cache smaller than the
working set, LRU thrash makes it clearly slower). The measured value of the
tier is (a) when the source is the **NVMe pack**, where the 3-slot overlapped
ring without caching is ~56-284 tok/s and adding a sufficient host RAM cache
recovers warm-mmap-class throughput (mid 512 MiB: 56-68 -> 396-508; tiny:
250-284 -> 2557-4706 warm), and (b) avoiding demand-paging misses/copy
overhead for large models whose active working set exceeds the OS page cache
(not representable with these small fixtures). v2 source-identity hashing adds
one sequential expert-byte pass at load (included in these load+decode spot
runs). The pack build/staging accounting is visible in the benchmark JSON
(`pack_bytes`, `record_bytes`, `prefetch.staging_bound_bytes`,
`native_iocp=true`). No claim of a speedup on warm mmap-resident checkpoints is
made.

Cold/warm note: the host-RAM tier benchmark loads from the mmap-backed GGUF on
its first request (the OS page cache may already be warm from model load) and
hits the LRU thereafter; the disk-tier benchmark reads the unbuffered IOCP
pack file for every miss, and with a host cache the first request is cold disk
and the second is RAM-resident. Use the synthetic numbers to compare tier
mechanics, not to predict real-model throughput.

## 9. Verification

* `cargo fmt --all -- --check`
* `cargo check --workspace --all-targets` and `--features fixtures` (zero
  warnings); `cargo check -p loki-engine --no-default-features --all-targets`
* Unit tests (40 in `host_cache`/`disk_stream`/`offload`/`expert_tier`):
  LRU eviction/byte accounting/replace/bypass/overflow/thread-safety/slab
  pool (reuse counted on re-issue); record store layout/reads, prefetch ring
  exact records for 2/3/4 slots, out-of-range/slot validation, cancel waking
  waiters + worker shutdown, drop buffer recycling; planner modes, budget
  validation (`ram_budget 0` rejected, MoE host cache 0 allowed), roofline
  honesty, auto selection, paged-KV `gpu+disk`/auto excluding logical KV from
  VRAM, MoE pool+ring reserve/active split, post-load reconciliation and
  `executed` flag, geometry MoE-layout mismatch; expert tier exact slices across
  mmap/cache/disk, prefetch+get drain, pack reuse, stale/foreign/quant/corrupt
  payload rejection (v2 source identity + types + checksum), concurrent
  first-use build/temp cleanup, failed-ahead-record requested-state cleanup,
  header 248-layer cap and crafted-header safety, key bounds.
* Engine tests: `moe_cpu_host_and_disk_expert_tiers_are_bit_exact` (host RAM
  LRU shared across 2 slots, disk pack build/reload, zero-cache streaming,
  3-slot ring, greedy token equality with baseline in all modes, reconciled
  plan), `offload_policy_validation_reports_clear_errors` (dense/MoE conflicts,
  impossible budgets, zero budgets, invalid prefetch, MiMo2-only host flag
  rejected on standard MoE, GPU+disk MoE unsupported reported before
  budget/pack validation without creating a pack, explicit CPU mode override),
  `moe_gpu_modes_defer_pack_build_and_reconcile_plan_with_actual_backend`
  (full-GPU `cpu+gpu`/`gpu+ram` MoE never builds an unused pack; plan reports
  actual full-GPU layers/resolved mode).
* CLI tests: `offload_flags_parse_and_validate` (modes incl. `+`/`-`
  spellings, budgets, `--moe-host-cache-mib` `0`, prefetch slots 2..=4,
  invalid values) and the global help/flag test covers both
  `--host-expert-cache-mib` (MiMo2) and `--moe-host-cache-mib` (standard MoE).
* Serve `/props` test asserts `offload.resolved_mode == "cpu"`, roofline
  numeric fields, and absence of `offload_runtime` when no tier is active.
* Workspace `cargo test --workspace` (merged master c2bff82 + GLM-5 GPU audit): 1078 unit/integration + 2 doctests = **1080 passed**, 0 failed, 2 ignored helpers (engine 689 +1 ignored, CLI 27, formats 101, gguf 101 +1 ignored, tokenizer 16, registry 4, serve 66, io 74 +2 doctests); RTX 4080
  default run zero GPU adapter skips; no-adapter run 1078 unit/integration + 2 doctests = 1080 passed, 0 failed, 2 ignored, **174** `skipping ...` lines (master 162 + 6 GLM-5 GPU kernel unit tests + 4 GPU integration tests + 2 env-gated real GPU tests).
* Dense/paged regression hashes unchanged:
  `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` (dense
  32-token) and `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`
  (dense/paged 16-token).

## 10. Limits and TODOs

* **GPU+disk MoE expert streaming** is planned/rooflined but not wired into
  the GPU MoE engine; `--offload-mode gpu+disk` on MoE returns a clear
  unsupported error. Dense `gpu+disk` executes via the existing paged-KV disk
  tier (KV streaming, not weight streaming).
* **Full-GPU MoE host RAM tier**: `gpu+ram` on MoE uses the always-on CPU
  prefix of a hybrid layer split; the full-GPU MoE cache still reads misses
  from the GGUF mmap rather than the new `ExpertTier`. Reusing `HostCache` /
  `PrefetchRing` inside `GpuMoe`/`moe_cache` is a natural follow-up (the
  primitives are deliberately generic and GPU-independent).
* **Dense explicit pinning**: dense `gpu+ram`/`cpu+disk` rely on the OS page
  cache for the host tier; there is no dense weight-slab RAM cache or
  dense-weight overlapped prefetch ring (the prefetch ring currently stages
  MoE expert records). Prefetching dense CPU layers would require wiring
  `RecordStore`/`HostCache` into `forward.rs` dense matvecs and is deferred.
* **Pack build/validation** is synchronous and writes/reads the full
  routed-expert payload on first use/reuse (identity + payload checksum); lazy
  per-record pack population and pack sharing/incremental updates are not
  implemented. Foreign/stale/corrupted packs are rejected (not auto-rebuilt or
  overwritten); the fixed 4096-byte header supports at most 248 layers and
  slice lengths below 4 GiB. Only standard llama-family tensor naming
  (`blk.N.ffn_{gate,up,down}_exps.weight`) is supported; dedicated
  architectures have their own caches.
* **HostSlabPool** is an experimental fallible aligned-slab primitive
  (`host_cache.rs`); it is unit-tested but not yet wired into the production
  prefetch ring (which manages its own bounded aligned buffer pool).
* **Global host cache across models**: one `ExpertTier`/`HostCache` is created
  per loaded engine and shared across its slots; there is no process-wide cache
  shared across different loaded models.
* **Planner vs exact GPU planner**: pre-load `TierPlan` is an analytic
  geometry/budget plan (10% headroom, 32 MiB scratch reserve, 2-slot minimum
  MoE expert-cache reserve, active-weight roofline); the existing
  `planner.rs`/cache-aware GPU MoE planner remains authoritative for exact GPU
  allocations. After load the plan is reconciled with the actual GPU layer
  count, actual MoE pool/upload-ring bytes and any CPU fallback, and
  `executed = true`; dedicated backends (`qwen4exp`, `mimo2`,
  `minimaxm31_sakura`, `muse-glimmer`, `deepseek_v41`, `glm5-next`) report
  `ModelInfo.offload = None` and expose their layout in the dedicated
  `ModelInfo` summaries instead.
  `ModelInfo.backend` (startup logs, `loki info`,
  `/props`) reports the actual backend label.
* **Prefetch ring** reads fixed-size records in FIFO order with a single
  worker; multi-queue NVMe parallelism beyond `slots` (2-4) overlapped reads
  and concurrent rings are not implemented.
* **`loki info`** prints the CPU-validation plan (the header probe uses a
  1-token CPU engine); use `loki run`/`serve` `/props` for the live plan with
  GPU budgets/modes. Real-checkpoint MoE benchmarks are not run here (only
  synthetic fixtures and dense local models).
