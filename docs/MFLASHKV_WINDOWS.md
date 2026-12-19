# MFlashKV-inspired GPU cache primitives on Windows (pure Rust + WGSL)

Loki is a pure-Rust engine (no C++, CUDA, or FFI). This document describes the GPU-side
cache/concurrency primitives added under `crates/loki-engine` (`gpu_lru.rs`, `page_cache.rs`,
`gpu_headless.rs`, `shaders/lru_access.wgsl`, `shaders/page_transform.wgsl`) that adapt the
GPU-adjacent parts of [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) — its
standalone GPU LRU cache manager (**PureLRU**) and its GPU-visible staging / batched-I/O concepts
— to **wgpu 0.20 + WGSL on Windows**. It records what is implemented, what cannot be reproduced
through wgpu/WDDM, how these primitives integrate with `loki-io` (aligned 4 KiB block I/O built in
a separate worktree), and measured RTX 4080 results.

The work is fully additive: existing `gpu.rs`, `forward.rs`, `generate.rs`, `config.rs`,
`sampler.rs`, `grammar.rs`, `speculative.rs`, `slot_cache.rs`, `planner.rs`, `par.rs`, existing
shaders, and the CLI/server crates are untouched. No new dependencies were added (only the
existing optional `wgpu`, `pollster`, `bytemuck`, `thiserror`).

## 1. MFlashKV pieces vs. Loki equivalents

| MFlashKV (C++/CUDA, Linux) | Loki (pure Rust + wgpu 0.20 + WGSL) | Status |
|---|---|---|
| `PureLRU` standalone GPU LRU cache manager: integer keys and physical slot indices on the GPU, hits keep their slot, misses take the oldest unreferenced slot, recency updated in input order, per-key slots/miss flags/evicted keys | `GpuLru` (`gpu_lru.rs` + `shaders/lru_access.wgsl`): one workgroup, one compute dispatch per batch, single sequential pass over keys in input order, same hit/miss/eviction semantics; results are `{slot, missed, evicted_valid, evicted_key}` | **Implemented** |
| Device-side request count (`d_count`), reusable input/result buffers, replay (CUDA Graph) after updating device inputs | Persistent keys/count/state/results buffers + bind group + pipeline; kernel reads count from a GPU `u32` buffer; `write_keys`/`set_count`/`run_recorded`, `access_submit`/`read_results`, `encode_access`; `keys_buffer()`/`count_buffer()`/`results_buffer()` exposed for on-device producers/consumers | **Implemented, with replay caveat** (see §4) |
| `lru_view()` read-only mapping/recency query without updating recency | `GpuLru::view()` copies occupancy, recency order (`order: slot indices LRU→MRU`) and per-slot keys to a staging buffer; no compute dispatch, no recency change | **Implemented** |
| GPU-visible staging pages / slots, batched async descriptors with per-request status | `StagingRing` (K mapped host-writable staging buffers with per-slot `SubmissionIndex` completion tracking) + `GpuPagePool` (N fixed-size physical page slots in one GPU storage buffer, batch uploads, download) | **Implemented, host-mediated** (staging buffers must be unmapped for submission in wgpu 0.20) |
| Paged consumer kernels reading pages through a page table | `PageTransform` (`shaders/page_transform.wgsl`): synthetic page-table gather + tunable integer-mixing compute over page words | **Implemented as synthetic stand-in** for a paged attention/expert kernel |
| Batched host I/O descriptors + per-request status, overlapped with GPU work | `PageFetcher` trait, `MemoryPageFetcher` (synthetic host work), `PagePipeline::{serial, overlapped, overlapped_prefetch}`; a `loki-io`-backed fetcher plugs in here | **Pipeline implemented; `loki-io` adapter is follow-up work in the `loki-io` worktree** |
| GPU-initiated NVMe queues / doorbells / embedded I/O descriptors consumed by the GPU | — | **Not possible** via wgpu/WDDM (§4) |
| CUDA Graph capture/replay (`cudaGraphLaunch`) | — | **Not available** in wgpu 0.20; see replay approach in §2/§4 |

## 2. GPU LRU directory (`gpu_lru.rs`)

### API

```rust
pub const MAX_LRU_CAPACITY: u32 = 4096;              // 256 threads * 16 register slots/thread
pub struct GpuLru { /* persistent buffers, pipeline, bind group, pending_count */ }

impl GpuLru {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, capacity: u32, max_batch: u32)
        -> Result<Self, GpuLruError>;
    pub fn capacity(&self) -> u32;
    pub fn max_batch(&self) -> u32;
    pub fn pending_count(&self) -> u32;
    pub fn keys_buffer(&self) -> &wgpu::Buffer;      // max_batch u32 words
    pub fn count_buffer(&self) -> &wgpu::Buffer;     // one u32 device-side count
    pub fn results_buffer(&self) -> &wgpu::Buffer;   // max_batch AccessResult records

    pub fn seed(&mut self, queue: &wgpu::Queue, keys_lru_to_mru: &[u32]) -> Result<(), GpuLruError>;
    pub fn write_keys(&mut self, queue: &wgpu::Queue, keys: &[u32]) -> Result<(), GpuLruError>;
    pub fn set_count(&mut self, queue: &wgpu::Queue, count: u32) -> Result<(), GpuLruError>;
    pub fn encode_access(&self, encoder: &mut wgpu::CommandEncoder);
    pub fn record_access(&self, device: &wgpu::Device) -> wgpu::CommandBuffer;
    pub fn run_recorded(&mut self, device: &wgpu::Device, queue: &wgpu::Queue)
        -> Result<AccessResults, GpuLruError>;        // replay current device inputs + read back
    pub fn access(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, keys: &[u32], count: u32)
        -> Result<AccessResults, GpuLruError>;        // write inputs + one submit + read back
    pub fn access_submit(&mut self, device, queue, keys: &[u32], count: u32)
        -> Result<(), GpuLruError>;                   // submit only, no readback
    pub fn read_results(&mut self, device, queue) -> Result<AccessResults, GpuLruError>;
    pub fn view(&mut self, device, queue) -> Result<LruView, GpuLruError>;
}

#[repr(C)] pub struct AccessResult { pub slot: u32, pub missed: u32, pub evicted_valid: u32, pub evicted_key: u32 }
pub struct AccessResults { pub results: Vec<AccessResult> }   // + slots(), missed(), evicted(), iter(), Index
pub struct LruView { pub capacity: u32, pub occupancy: u32, pub order: Vec<u32>, pub slot_keys: Vec<u32> }
```

`CpuLruRef` in the same module is the host reference implementation (O(1) per key: `HashMap<u32,
u32>` plus an intrusive doubly linked recency list over the slot array). It is the
differential-test oracle for the WGSL kernel and the CPU baseline in the benchmark.

### Semantics and invariants

* `capacity` physical slots (`1..=4096`), batches of up to `max_batch` (`>= 1`) keys; keys are
  arbitrary `u32` values.
* **No sentinel key is reserved.** Occupied slots are always exactly `0..occupancy`
  (`occupancy` is stored in its own GPU buffer), so a slot is valid iff `slot < occupancy`. There
  is no per-slot valid array to keep coherent and `u32::MAX` is an ordinary key.
* `order[0..occupancy]` is a permutation of the occupied slots in LRU→MRU order;
  `slot_keys[s]` holds the key in slot `s`.
* **Hit**: result `{slot: existing_slot, missed: 0, evicted_valid: 0, evicted_key: 0}`; the slot
  never moves; recency moves the key to MRU by shifting `order[p+1..occupancy]` left.
* **Miss with a free slot** (`occupancy < capacity`): result `{slot: occupancy, missed: 1,
  evicted_valid: 0, ..}`; the fresh slot becomes MRU and `occupancy` grows by one.
* **Miss on a full pool**: result `{slot: order[0] (LRU), missed: 1, evicted_valid: 1,
  evicted_key: slot_keys[slot]}`, the new key overwrites that slot and becomes MRU
  (`order[0..capacity]` shifts left).
* Recency updates strictly in **input order**, so a batch with more misses than free slots evicts
  the current LRU per miss, including keys loaded earlier in the same batch.
* Keys within one call must be **distinct** (MFlashKV precondition). Duplicate keys in one batch
  are a precondition violation; debug builds check it with `debug_assert!`.
* `count == 0` runs the kernel with a zero loop bound (safe no-op, state unchanged) and returns
  empty results without a readback. `count < keys.len()` processes only the prefix `keys[..count]`.
* `seed(keys_lru_to_mru)` rebuilds the pool with slots `0..len` in LRU→MRU order (duplicates
  rejected with `DuplicateKey`, length `> capacity` rejected), writes identity order/occupancy/
  count with `queue.write_buffer`, and resets `pending_count` to zero.
* `view()` snapshots the directory by copying `occupancy`, `order`, and `slot_keys` to a staging
  buffer and mapping it; it dispatches no compute and never changes recency.

### WGSL algorithm (`shaders/lru_access.wgsl`)

One workgroup of 256 threads, one dispatch, no grid-wide synchronization, and one sequential pass
over the `count` keys (the count is loaded from the device buffer; every thread iterates the same
number of times, so barriers are uniform):

1. Thread 0 resets a workgroup `atomic<u32> sh_hit` to `0xFFFFFFFF`; barrier.
2. **Parallel hit scan:** each thread visits recency positions `p = tid, tid+256, ...` while
   `p < occupancy`, reads `s = order[p]`, and if `slot_keys[s] == key` reduces
   `atomicMin(&sh_hit, p * capacity + s)`. Because keys in the pool are distinct at most one
   thread matches, and the packed value fits in `u32` for `capacity <= 4096`
   (`4095 * 4096 + 4095 < 2^24`). Barrier.
3. Every thread reads the same hit record and derives the identical decision: hit (`lo = p`,
   `hi = occupancy`, `slot = s`), fresh miss (`lo = occupancy`, `hi = occupancy + 1`,
   `slot = occupancy`, `occupancy += 1`), or full-pool eviction (`slot = order[0]`, `lo = 0`,
   `hi = capacity`, record `evicted_key = slot_keys[slot]`).
4. **Parallel shift of the recency window `[lo, hi)`:** phase 1 loads `order[j+1]` for
   `j = lo + tid, lo + tid + 256, ... < hi - 1` into a per-thread `array<u32, 16>` register
   buffer; barrier; phase 2 stores them back to `order[j]`. Loading all values before the barrier
   prevents any thread from reading a partially shifted array. The maximum number of shifted
   entries per thread is `ceil(4096 / 256) - 1 <= 16`, which is why `MAX_LRU_CAPACITY = 4096`.
5. Thread 0 writes `order[hi - 1] = slot`, `slot_keys[slot] = key`, and `results[idx]`; barrier.
6. After the loop, thread 0 persists `occupancy` (unchanged by hits and full-pool misses).

Per-key complexity is O(`ceil(capacity / 256)`) parallel loads for the scan, the shift, and four
workgroup barriers, independent of batch length. The 7 bindings (1 uniform + 6 storage) and
workgroup size 256 fit inside default WebGPU/wgpu limits; the constructor validates the device
limits it needs and returns `GpuLruError::UnsupportedDevice` if they are not met. Buffers are
fixed-size for the lifetime of the `GpuLru`, so the bind group is created once.

### Replay and device-side count

`count_buf[0]` lives in a GPU buffer. `set_count` writes it with `queue.write_buffer` and updates
the host's `pending_count`; `write_keys` writes the key buffer. `run_recorded` submits the cached
pipeline/bind group against those buffers and copies `pending_count` results back. An upstream GPU
kernel can instead write `keys_buffer()`/`count_buffer()` directly (the kernel always reads them
on device), and a downstream GPU kernel can read `results_buffer()` (slots / miss flags / evicted
keys) without a host round trip. `access_submit` + `read_results` is the submit pipeline used by
the benchmark's amortized measurement.

## 3. Page cache: staging ring, page pool, overlapped pipeline (`page_cache.rs`)

```rust
pub struct StagingRing { /* K mapped staging buffers, per-slot state, counters */ }
impl StagingRing {
    pub fn new(device: &wgpu::Device, page_bytes: usize, slots: usize) -> Result<Self, PageCacheError>;
    pub fn slots(&self) -> usize; pub fn page_bytes(&self) -> usize;
    pub fn submissions(&self) -> u64; pub fn stalls(&self) -> u64; pub fn has_in_flight(&self) -> bool;
    pub fn staging_buffer(&self, idx: usize) -> &wgpu::Buffer;
    pub fn acquire(&mut self, device: &wgpu::Device) -> Result<usize, PageCacheError>;
    pub fn write_slot(&mut self, idx: usize, host_src: &[u8]) -> Result<(), PageCacheError>;
    pub fn mark_submitted(&mut self, indices: &[usize], submission: wgpu::SubmissionIndex);
    pub fn wait_all(&mut self, device: &wgpu::Device);
}

pub struct GpuPagePool { /* pages: storage buffer; ring: StagingRing; readback buffer */ }
impl GpuPagePool {
    pub fn new(device, num_slots: u32, page_bytes: usize, staging_slots: usize) -> Result<Self, PageCacheError>;
    pub fn new_default(device, num_slots: u32) -> Result<Self, PageCacheError>; // 4 KiB pages, 4 staging slots
    pub fn pages_buffer(&self) -> &wgpu::Buffer;  // STORAGE | COPY_DST | COPY_SRC
    pub fn upload_page(&mut self, device, queue, slot: u32, host_slice: &[u8]) -> Result<(), PageCacheError>;
    pub fn upload_pages_batch(&mut self, device, queue, uploads: &[(u32, &[u8])]) -> Result<(), PageCacheError>;
    pub fn download_page(&mut self, device, queue, slot: u32) -> Result<Vec<u8>, PageCacheError>;
    pub fn ring(&self) / ring_mut(&mut self); pub fn wait_idle(&mut self, device);
}

pub struct PageTransform { /* pipeline, params, page_table, out, out_staging */ }
impl PageTransform {
    pub fn new(device, pages: &wgpu::Buffer, max_pages: u32, page_bytes: usize) -> Result<Self, PageCacheError>;
    pub fn set_page_table(&self, queue, table: &[u32]) -> Result<(), PageCacheError>;
    pub fn submit_range(&self, device, queue, page_base: u32, num_pages: u32, rounds: u32) -> Result<(), PageCacheError>;
    pub fn read_range(&mut self, device, queue, page_base: u32, num_pages: u32) -> Result<Vec<u32>, PageCacheError>;
    pub fn run(&mut self, device, queue, table: &[u32], rounds: u32) -> Result<Vec<u32>, PageCacheError>;
}

pub trait PageFetcher: Send { fn fetch(&mut self, page_key: u32, dst: &mut [u8]) -> Result<(), String>; }
pub struct MemoryPageFetcher { pub extra_rounds: u32 }

pub struct PipelineConfig { pub page_bytes, pub pool_slots, pub staging_slots, pub max_pages, pub chunk_pages, pub compute_rounds }
pub struct PagePipeline { /* GpuPagePool + PageTransform + chunk/table buffers */ }
impl PagePipeline {
    pub fn new(device, config: PipelineConfig) -> Result<Self, PageCacheError>;
    pub fn serial(&mut self, device, queue, keys: &[u32], fetcher: &mut dyn PageFetcher) -> Result<PipelineOutcome, PageCacheError>;
    pub fn overlapped(&mut self, device, queue, keys: &[u32], fetcher: &mut dyn PageFetcher) -> Result<PipelineOutcome, PageCacheError>;
    pub fn overlapped_prefetch(&mut self, device, queue, keys: &[u32], fetcher: &mut dyn PageFetcher, prefetch_depth: usize) -> Result<PipelineOutcome, PageCacheError>;
}
pub struct PipelineOutcome { pub outputs: Vec<u32>, pub elapsed: Duration, pub ring_waits: u64, pub submissions: u64 }
```

### `StagingRing`: wgpu 0.20 staging lifetime

A staging buffer cannot stay mapped while a command buffer that references it is submitted:
wgpu 0.20 rejects that with `Validation Error: Buffer ... is still mapped` (verified on Vulkan,
where wgpu-core requires `BufferMapState::Idle` for every buffer used by a submission). Each
staging slot therefore has three states:

* `Mapped` — host may write; initial state (created with `MAP_WRITE | COPY_SRC`,
  `mapped_at_creation: true`).
* `Idle` — unmapped and free.
* `InFlight(SubmissionIndex)` — unmapped and read by the tracked copy submission.

`acquire` hands out slots round-robin. A `Mapped` slot is returned immediately. An
`InFlight(sub)` slot has its buffer remapped with `map_async(MapMode::Write)` and the host blocks
until `device.poll(Maintain::WaitForSubmissionIndex(sub))` has completed that copy submission and
fired the mapping callback (`stalls += 1`). An `Idle` slot (e.g. after `wait_all`) is remapped
with `map_async` + `Maintain::Wait` (no tracked submission wait, not counted in `stalls`).
`write_slot` copies the page into the mapped range and calls `unmap()`
so the buffer is `Idle` and legal as a copy source; `mark_submitted` records the returned
`SubmissionIndex` on all staging slots that the copy submission read. `wait_all` polls
`Maintain::Wait` and clears in-flight tracking. Because buffers are unmapped before the GPU reads
them and remapped only after that submission completes, no cross-backend host-coherence assumption
is needed.

### `GpuPagePool`: pages and batch uploads

Physical page slots live in one storage buffer of `num_slots * page_bytes` bytes (`page_bytes` is
a nonzero multiple of 4; default 4096 to match one `loki-io` block; up to 16 MiB). Slots are
addressed by `slot * page_bytes`. `upload_pages_batch` validates every slot and slice length
before touching staging buffers, then processes `uploads` in chunks of the staging ring depth:
each chunk acquires distinct staging slots (waiting per slot only when the ring wraps), copies
the host pages into them, encodes one `copy_buffer_to_buffer` per page into one command encoder,
submits once, and records the submission on those staging slots. `upload_page` is the single-page
case. No host wait occurs unless the staging ring wraps. `download_page` copies a slot into a
reusable `MAP_READ | COPY_DST` buffer, submits, maps it, and waits (`Maintain::Wait`), so it also
observes every earlier upload and compute submission.

### `PageTransform`: synthetic page-table consumer

`shaders/page_transform.wgsl` is dispatched over `num_pages * words_per_page` words with
`@workgroup_size(256)`. For each word it computes `logical = page_base + idx / words_per_page`,
reads `slot = page_table[logical]`, loads `pages[slot * words_per_page + word]`, applies
`rounds` iterations of `v = v * 1664525 + 1013904223; v = rotl(v, 13)` (wrapping `u32`), and
stores to `out[logical * words_per_page + word]`. This exercises page-table indirection and gives
the benchmark a tunable GPU compute cost (`rounds`). It is a stand-in for paged attention / expert
gather kernels, not a real attention implementation. `expected_transform_words` / `mix_word` /
`fill_synthetic_page` in `page_cache.rs` are the CPU references.

### `PagePipeline`: serial vs. overlapped vs. prefetch-overlapped

`PagePipeline` owns a `GpuPagePool` and a `PageTransform` bound to the pool's page buffer.
For a run over `keys`, logical page `i` is uploaded to physical slot `i % pool_slots` and the
page table maps `table[i] = i % pool_slots` (written once per run). `chunk_pages <= pool_slots` is
enforced so pages in one chunk never alias; when `pages > pool_slots`, slots are reused by later
chunks, and because a chunk's compute dispatch is submitted before the next chunk's copies, queue
order makes that compute read the old slot contents before they are overwritten.

* **`serial`** — per chunk: fetch pages on the host, upload, submit compute, copy the chunk's
  outputs back and block (`Maintain::Wait`) before fetching the next chunk. No host work overlaps
  GPU work.
* **`overlapped`** — per chunk: fetch on the host, upload (async copy submissions; the host only
  blocks if the staging ring wraps), submit compute, and immediately start fetching the next
  chunk while the GPU copies/computes the previous one. One readback at the end collects all
  outputs.
* **`overlapped_prefetch`** — the same, but the fetcher runs on a `std::thread::scope` worker
  thread that fills pages in key order and delivers them through a bounded `sync_channel` of
  depth `prefetch_depth`; the calling thread receives pages, stages/copies them, and submits
  compute. On a fetch error the first failing page is returned as `PageCacheError::Fetch`, the
  receiver is dropped so the worker exits, and the worker is joined before returning; the
  pipeline remains reusable.

All three modes produce bit-identical outputs (`PipelineOutcome::outputs`), verified against the
CPU reference in tests and against each other in the benchmark. `PipelineOutcome` also reports
`elapsed`, `ring_waits` and staging `submissions` for the run.

### `PageFetcher` and `loki-io` integration

`PageFetcher` is the seam between host page production and the GPU staging pipeline. In this
branch the only implementation is `MemoryPageFetcher`, which fills pages with a deterministic
LFSR-style mixing pattern (`extra_rounds` extra rounds per word simulate host-side I/O latency).
In the integration build, the `loki-io` worktree's aligned 4 KiB block I/O (two-stage
`IoBatch`/`IoLink` wave submission and completion) provides the disk-backed implementation.

## 4. What is not possible / exact differences from MFlashKV

* **No GPU-initiated NVMe queues or doorbells.** MFlashKV's fastest path lives in kernel/CUDA
  land on Linux: GPU-visible I/O descriptors and queues are consumed by the storage device, and
  the GPU can drive NVMe directly (GPU Direct Storage style). On Windows, wgpu runs in user mode
  over Vulkan/DX12 on top of WDDM; it exposes only command submission to the GPU and buffers.
  There is no API to obtain a raw NVMe submission/completion queue, map device memory or BAR
  doorbells into GPU virtual address space, or let a shader ring a doorbell. wgpu also has no
  peer-memory / external-memory import from a block device. Disk I/O therefore stays
  **host-mediated**: host threads issue overlapped/unbuffered reads through `loki-io` (IOCP /
  `ReadFile` on Windows), place completed 4 KiB blocks in host memory, and upload them to GPU page
  slots with `copy_buffer_to_buffer`.
* **No CUDA Graphs / `cudaGraphLaunch`.** wgpu 0.20's `CommandBuffer` is consumed by
  `Queue::submit` (its internal id/payload are `take()`n), and there is no graph capture API. The
  replay equivalent used here is: keep the pipeline, bind group, and all buffers persistent;
  update inputs with `queue.write_buffer` (or from an upstream kernel); and re-create a tiny
  command encoder containing one dispatch per call. `GpuLru::run_recorded` documents this; the
  per-call submission overhead is visible in the benchmark's round-trip vs. amortized columns.
* **Staging buffers cannot stay persistently mapped while the GPU reads them.** wgpu 0.20
  validates that buffers referenced by a submitted command buffer are unmapped. The ring
  therefore map/unmap/remaps slots as described in §3, and a ring-wrap reuse costs a mapping
  round trip. This limits upload throughput at shallow ring depth (measured below).
* **No device-side I/O scheduling or per-request I/O status on the GPU.** Request status lives in
  the host `loki-io` layer; the GPU only sees copies of completed pages. Overlap comes from the
  async wgpu queue (submissions return before completion), the ring's depth, and host prefetch
  threads.
* **No GPU timestamps in these benchmarks.** wgpu 0.20 requires the `TIMESTAMP_QUERY` feature and
  timestamp writes for device-side timing; the numbers here are wall-clock host timings. The LRU
  benchmark reports both a full round trip (including submit, readback, map and wait) and an
  amortized submit throughput (no per-call readback). Interpret them accordingly: the GPU LRU
  directory is useful when its results are consumed on-device (no readback/sync per call) or when
  many independent directories/consumers run in parallel; as a standalone synchronous service it
  is far slower than an O(1) host LRU (benchmark below).
* **Not an end-to-end paged inference implementation.** This branch adds primitives, a synthetic
  page-table consumer, tests, benchmarks, and this design. Wiring `GpuLru` + `GpuPagePool` into
  the existing attention/KV path or MoE expert loading is follow-up work; existing model
  execution is unchanged.
* **Workgroup-scope synchronization.** The WGSL LRU kernel uses `workgroupBarrier()` to order
  storage-buffer accesses among the threads of its single workgroup (scan results, shift phases,
  writes visible to the next key iteration). This is standard wgpu practice and is exercised by
  the stress tests on the target Vulkan/DX12 drivers; no grid-wide synchronization is used.

## 5. Integration architecture with `loki-io`

```text
 NVMe / disk
     │  host IOCP / overlapped unbuffered reads (aligned 4 KiB)
     ▼
 loki-io (separate worktree)  IoBatch / IoLink  ── two-stage wave I/O of 4 KiB blocks,
     │                                              per-request completion status on the host
     ▼  completed blocks (host memory)
 PageFetcher adapter (DiskPageFetcher: fetch(page_key, dst) -> io wave submit/finish, copy block(s))
     │
     ▼
 StagingRing: acquire mapped slot → write page → unmap → copy_buffer_to_buffer submit
     │
     ▼
 GpuPagePool: physical page slots in a GPU storage buffer (pages_buffer)
     ▲                                   ▲
     │ slot indices                      │ pages[page_table[logical]]
 GpuLru (key u32 → slot u32,             │
   miss flags, evicted keys,      consumer kernels (paged attention / expert gather;
   device-side count)              PageTransform is the synthetic stand-in here)
     │
     └── results_buffer()/page_table updates stay on device when possible
```

Data flow for one decode step or layer (prefetch overlapped with compute):

1. The planner/scheduler determines the keys (KV page ids, expert ids, block ids) needed by the
   next step/batch. Keys are `u32`; one call processes up to `max_batch` distinct keys.
2. `GpuLru` resolves keys to slots on the GPU (`access_submit` or embedded `encode_access` in the
   same command encoder as the consumer). Misses report `slot` + `evicted_key`; hits keep their
   slot so existing consumers never need to be redirected.
3. Host (or a device readback when a miss load is driven from the host) reads the miss list and
   evicted keys via `read_results` / `results_buffer`. Miss keys map logical pages to physical
   slots. Evicted keys tell `loki-io` which cached host/disk entries or in-flight loads can be
   dropped.
4. A `loki-io` `IoBatch`/`IoLink` wave submits aligned 4 KiB reads for the miss keys. The
   `PageFetcher` adapter returns completed pages in key order: its `fetch` queues/submits the
   next block reads and finishes the oldest request (a sliding wave window), copying completed
   blocks into `dst`. `PagePipeline::overlapped_prefetch` (or an equivalent host loop using
   `StagingRing` + `GpuPagePool` + `PageTransform::submit_range`) runs it on a prefetch thread
   while the GPU computes on already-resident pages.
5. Each fetched page is written into a mapped staging slot, unmapped, and copied with
   `copy_buffer_to_buffer` into the physical slot chosen in step 2 (ring depth controls how many
   pages can be in flight before the host blocks on a slot reuse). Page-table entries for the
   consumer are updated (`PageTransform::set_page_table` / a custom consumer's table).
6. Consumer kernels read `pages[page_table[logical]]` from `pages_buffer()` and are submitted
   after the copies that fill those slots. When slots are reused across waves, the consumer for
   the old occupant must be submitted before the new occupant's copies (queue order protects the
   old data; `PagePipeline` enforces the same rule with `chunk_pages <= pool_slots`).

Page granularity: `GpuPagePool`/`PageTransform` accept any `page_bytes` that is a nonzero multiple
of 4; the defaults are 4096 bytes = one `loki-io` block. For multi-block pages (e.g. 64 KiB = 16
blocks) the fetcher concatenates the blocks of the wave into `dst`; alternatively keep 4 KiB pages
and let the consumer gather multiple page-table entries. `page_bytes = 4096` is the recommended
default because it matches the I/O and LRU granularity.

Honest limits of this architecture on Windows:

* Every byte crosses the host-mediated path (disk → host buffer → mapped staging memory → GPU
  copy into page slots). There is no NVMe-to-VRAM DMA bypass; upload bandwidth is bounded by host
  memory, PCIe/host-visible memory writes, and wgpu copy submission overhead.
* The `loki-io` adapter and an integrated paged attention/MoE consumer are not part of this
  branch; measured overlap numbers use a synthetic fetcher and synthetic compute.
* No kernel module, no raw disk access, no WDDM escape hatches.
* Eviction correctness is the caller's responsibility: `GpuLru` reports evicted keys/slots but
  does not cancel or move page data itself.

## 6. Verification

Commands run in the worktree `E:\loki-wt-gpukv` (branch `feat/gpu-page-cache`):

```powershell
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo test --workspace
cargo test -p loki-engine gpu_lru -- --nocapture
cargo test -p loki-engine page_cache -- --nocapture
cargo run --release -p loki-engine --example gpu_lru_bench
cargo run --release -p loki-engine --example page_cache_bench
```

Outcomes on this machine (Windows 11, RTX 4080 via Vulkan, Rust 1.100.1):

* `cargo fmt --all -- --check`: clean.
* `cargo check --workspace --all-targets`: succeeds with zero warnings.
* `cargo test --workspace`: **226 passed, 0 failed** — the 205 baseline tests plus 21 new tests
  (12 in `gpu_lru`: 3 CPU-only + 9 GPU; 9 in `page_cache`: 2 CPU-only + 7 GPU). All 16 GPU tests
  ran on the RTX 4080 (Vulkan) test runs.
* No-GPU skip path verified by running `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test -p
  loki-engine -- gpu_lru page_cache -- --nocapture`: every GPU test printed
  `skipping ... GPU test: no usable wgpu adapter` and the suite still passed 21/21 in 0.78 s.
* GPU LRU differential coverage: handcrafted sequences, capacity 1, empty-pool fill, batches
  larger than capacity (intra-batch evictions), `count == 0`, prefix counts, `u32::MAX`/extreme
  keys, replay and device-written inputs, `view()` read-only behavior, randomized comparisons for
  capacities 1–64, 10,000-key stress runs at capacities 256/512/1024 with mixed batch sizes
  (compared bit-exact against `CpuLruRef` on every call plus periodic `view()` checks), capacity
  4096, and invalid-input rejection.
* Page-cache coverage: staging-ring wrap/`SubmissionIndex` wait path, 256 B/4 KiB/64 KiB
  upload/download round trips, batch uploads larger than ring depth, error paths, `PageTransform`
  vs. CPU reference for several round counts, all three pipeline modes vs. the CPU reference
  across five configs (slot reuse, chunk 1, ring depth 1, 64 KiB pages, empty run), fetch-error
  propagation with worker join and pipeline reuse, and config/page-limit validation.

## 7. Benchmarks (RTX 4080, Vulkan, Windows 11)

**Environment:** Windows 11, AMD Ryzen 9 7950X (16 cores / 32 threads), NVIDIA GeForce RTX 4080
16 GB through wgpu 0.20.1 (wgpu-core/hal 0.21.1) **Vulkan** backend, Rust 1.100.1, release
profile (opt-level 3, thin LTO). Both examples pick the adapter through `gpu_headless::open()`
(Vulkan preferred, discrete GPU). Numbers are host wall-clock (`std::time::Instant`); they were
captured on runs that started with `nvidia-smi` GPU utilization at 0%. `page_cache_bench` first
warms the GPU for ≥300 ms because an idle RTX 4080 boots at ~210 MHz and boosts over the first
100–300 ms (without warm-up the first rows were 2–3× slower). Ad-hoc runs with another GPU job
active on the same machine were also 2–4× slower, so absolute values are sensitive to background
load and run-to-run variance is around ±5–10% for the pipeline rows; the relative conclusions
were stable.

### 7.1 GPU LRU directory (`gpu_lru_bench`)

Workload: each pool is prefilled with all `2 * capacity` keys, then 500/250/120/80/60 timed calls
per batch size (best of 2 repetitions) draw distinct keys from the same `2 * capacity` space, so
the measured hit rate is a steady-state ~41–53%.

* `gpu_rt` — full `GpuLru::access` round trip: write keys + device count, submit one dispatch,
  copy results back to staging, map, wait for the device.
* `gpu_amort` — `access_submit` calls submitted back-to-back (input writes + encoder + submit, no
  per-call readback) followed by one `read_results`, divided by the number of calls.
* `cpu` — `CpuLruRef::access` on the same key batches (HashMap + intrusive recency list, O(1)/key).

| capacity | batch | hit % | gpu_rt µs/call | gpu_rt k keys/s | gpu_amort µs/call | gpu_amort k keys/s | cpu µs/call | cpu k keys/s | rt/cpu |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 52.6% | 74.26 | 13 | 25.85 | 39 | 0.07 | 14514 | 1078× |
| 256 | 8 | 49.0% | 77.09 | 104 | 24.16 | 331 | 0.24 | 32939 | 317× |
| 256 | 32 | 48.4% | 85.67 | 374 | 32.59 | 982 | 0.87 | 36956 | 99× |
| 256 | 64 | 45.3% | 100.41 | 637 | 49.97 | 1281 | 1.50 | 42761 | 67× |
| 256 | 128 | 41.4% | 155.87 | 821 | 84.02 | 1523 | 3.47 | 36908 | 45× |
| 512 | 1 | 50.2% | 73.99 | 14 | 22.98 | 44 | 0.06 | 17590 | 1302× |
| 512 | 8 | 50.4% | 79.85 | 100 | 25.12 | 318 | 0.24 | 33490 | 334× |
| 512 | 32 | 49.3% | 99.41 | 322 | 38.00 | 842 | 0.83 | 38766 | 120× |
| 512 | 64 | 48.4% | 117.42 | 545 | 60.69 | 1054 | 1.49 | 42826 | 79× |
| 512 | 128 | 46.5% | 177.31 | 722 | 91.90 | 1393 | 3.25 | 39328 | 55× |
| 1024 | 1 | 49.6% | 73.92 | 14 | 23.88 | 42 | 0.06 | 16989 | 1256× |
| 1024 | 8 | 50.4% | 76.78 | 104 | 23.27 | 344 | 0.24 | 33188 | 319× |
| 1024 | 32 | 49.1% | 93.34 | 343 | 43.93 | 728 | 0.82 | 38844 | 113× |
| 1024 | 64 | 48.9% | 120.97 | 529 | 71.98 | 889 | 1.45 | 44028 | 83× |
| 1024 | 128 | 48.7% | 189.28 | 676 | 128.32 | 998 | 3.27 | 39119 | 58× |

`view()` round trip (copy occupancy + 1024 slots' order/keys, map, wait): **52.10 µs/call**.

Reading these numbers honestly:

* The synchronous round-trip floor is ~74 µs/call (batches 1–8) and is dominated by submission,
  result copy, staging map and `Maintain::Wait` — not by the kernel. `view()` has the same ~52 µs
  floor for the same reason.
* Even the amortized submit path costs ~23–26 µs/call at small batches: two `queue.write_buffer`
  calls, encoder creation, wgpu validation and submit are all host-side costs paid per call
  because wgpu 0.20 cannot replay a pre-recorded command buffer. Kernel work only becomes visible
  with larger batches: capacity 256/512/1024 at batch 128 costs 84 / 92 / 128 µs per call
  (~0.66 / 0.72 / 1.00 µs per key, 1.0–1.5 M keys/s). The mild capacity scaling (1–4 scan
  iterations per thread for 256–1024 slots) matches the design.
* The host `CpuLruRef` is 45–1300× faster end-to-end (0.06–3.5 µs/call, 34–44 M keys/s) because
  it performs no synchronization. The GPU directory is useful when it runs on-device next to its
  consumers (`results_buffer` / `encode_access` embedded in a larger encoder, no readback) or
  when many independent LRUs/consumers run in parallel — not as a faster synchronous host LRU.
  This is the main lesson from MFlashKV's design as well: PureLRU pays off because it stays on
  the GPU.

### 7.2 Page cache upload and overlap (`page_cache_bench`)

#### Upload-only throughput

Host fill of a mapped staging slot + `unmap()` + `copy_buffer_to_buffer` submit + ring-wrap waits
+ final `wait_all`, 2048 × 4 KiB pages or 128 × 64 KiB pages (8 MiB total), 64 pool slots:

| page bytes | staging slots | batch | pages | time ms | MB/s | pages/s | ring waits |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 4 | 16 | 2048 | 36.32 | 220.3 | 56,395 | 2044 |
| 4096 | 16 | 16 | 2048 | 18.42 | 434.3 | 111,188 | 2032 |
| 4096 | 32 | 16 | 2048 | 10.06 | 795.1 | 203,536 | 2016 |
| 65536 | 4 | 8 | 128 | 2.88 | 2779.6 | 44,474 | 124 |
| 65536 | 16 | 8 | 128 | 1.51 | 5289.6 | 84,634 | 112 |
| 65536 | 32 | 8 | 128 | 1.72 | 4662.5 | 74,601 | 96 |

Synchronous `download_page` (4 KiB, copy + map + wait per call): **46–74 µs/page (53–85 MB/s)**
across runs — each call is a full host round trip and is not batched.

The wgpu 0.20 map/unmap/remap lifecycle makes every ring wrap on a still-in-flight slot cost a
host synchronization round trip (~10–20 µs amortized for 4 KiB pages), so shallow rings limit
4 KiB upload throughput (220 MB/s at depth 4 → 434 MB/s at depth 16 → 795 MB/s at depth 32).
Larger 64 KiB pages amortize the same per-wrap cost over 16× more bytes (2.8–5.3 GB/s). With real
disk I/O (`loki-io`, 4 KiB blocks) the host staging cost is small compared to NVMe latency, and
the ring depth mainly controls how far host reads can run ahead of GPU copies.

#### Serial vs. overlapped vs. prefetch-overlapped pipeline

Default configuration: 256 logical pages, 4096-byte pages, 64 pool slots (slots are reused;
`chunk_pages <= pool_slots`), staging depth 4, `chunk_pages = 8`, `prefetch_depth = 8`,
`compute_rounds = 8192` (GPU mixing rounds per word), `fetch_extra_rounds = 64` (synthetic host
mixing rounds per word, emulating disk fill). 1 MiB of pages; best of 3 repetitions; all modes
produced identical outputs (FNV-1a checksum `0xd4a2987224b89127`).

| mode | time ms | MB/s | pages/s | ring waits | staging submissions | speedup |
|---|---:|---:|---:|---:|---:|---:|
| serial | 22.01 | 45.4 | 11,629 | 128 | 64 | 1.00× |
| overlapped (same thread) | 19.24 | 52.0 | 13,308 | 252 | 64 | 1.14× |
| overlapped + prefetch thread | 15.49 | 64.6 | 16,531 | 252 | 64 | **1.42×** |

Reference measurements for the same run:

* fetch-only host time (no GPU work): **14.54 ms** (68.8 MB/s, 17,610 pages/s);
* `fetch_extra_rounds = 0` (negligible host fetch, so mostly GPU copy + compute + submit):
  serial **7.20 ms**, overlapped **5.77 ms**.

Compute-heavy variant (`PAGE_BENCH_ROUNDS=32768`, fetch rounds 64, 1 MiB of pages; checksum
`0xa3aa127325116be9`): fetch-only 14.49 ms; `fetch_rounds=0` reference serial 10.87 ms /
overlapped 9.14 ms; full pipeline:

| mode | time ms | speedup |
|---|---:|---:|
| serial | 26.34 | 1.00× |
| overlapped (same thread) | 19.21 | 1.37× |
| overlapped + prefetch thread | 15.66 | **1.68×** |

Chunk-size sweep (default configuration, 256 pages, best of 2 reps per mode):

| chunk pages | serial ms | overlapped ms | prefetch ms | overlap speedup | prefetch speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 51.42 | 25.06 | 17.25 | 2.05× | 2.98× |
| 2 | 33.13 | 20.48 | 15.55 | 1.62× | 2.13× |
| 4 | 23.95 | 18.19 | 15.53 | 1.32× | 1.54× |
| 8 | 22.09 | 19.31 | 15.53 | 1.14× | 1.42× |
| 16 | 20.52 | 19.14 | 15.65 | 1.07× | 1.31× |
| 32 | 20.55 | 18.97 | 16.53 | 1.08× | 1.24× |

Interpretation:

* **Host fetch bounds these runs** (fetch-only 14.5 ms vs. GPU-side floor 5.8 ms, or 14.5 ms vs.
  9.1 ms in the compute-heavy variant). `overlapped + prefetch` lands at ~15.5–15.7 ms ≈
  fetch-only time plus the final compute tail and readback, i.e. it hides almost all GPU
  copy/compute/submission work behind the synthetic host fetch: 1.42× (default) and 1.68×
  (compute-heavy) faster than serial. Same-thread `overlapped` still overlaps GPU work with host
  fetches (1.14–1.37×) but the calling thread also spends time writing staging pages, submitting
  and waiting on ring wraps (252 waits vs. 128 for serial, because serial's per-chunk readbacks
  drain the ring between chunks), so it cannot reach the fetch-only floor.
* **Small chunks hurt serial badly** (chunk 1: 51.4 ms, 2.98× speedup for prefetch) because every
  chunk pays a readback/map/wait synchronization; prefetch keeps ~15.5–17.3 ms across chunk sizes.
  With chunk 1 in the compute-heavy variant, prefetch degrades to 41.95 ms because each 1-page
  upload waits on the 4-slot ring wrap (the ring cannot be kept full when each upload batch is a
  single page); at chunk 4–16 it stays at 15.55–15.95 ms. Chunk ≥ 8–16 with staging depth 4 is a
  good operating point; larger chunks give little extra once the host runs ahead.
* **Caveats:** "fetch" and "compute" are synthetic CPU/GPU integer-mixing loops, not real disk I/O
  or attention kernels. These numbers demonstrate the pipeline mechanics and relative overlap on
  this machine; real end-to-end throughput will be bounded by `loki-io` disk latency/bandwidth and
  the real consumer kernel, and by the host-mediated staging path described in §4.

## 8. Files added / touched

| File | Purpose |
|---|---|
| `crates/loki-engine/src/shaders/lru_access.wgsl` | Single-workgroup GPU LRU access kernel |
| `crates/loki-engine/src/gpu_lru.rs` | `GpuLru`, `AccessResult(s)`, `LruView`, `CpuLruRef`, errors, unit/GPU tests |
| `crates/loki-engine/src/shaders/page_transform.wgsl` | Synthetic page-table consumer kernel |
| `crates/loki-engine/src/page_cache.rs` | `StagingRing`, `GpuPagePool`, `PageTransform`, `PageFetcher`, `MemoryPageFetcher`, `PagePipeline`, tests |
| `crates/loki-engine/src/gpu_headless.rs` | Headless wgpu adapter/device helper for tests and examples (skips gracefully when no adapter exists) |
| `crates/loki-engine/examples/gpu_lru_bench.rs` | GPU LRU vs CPU reference benchmark |
| `crates/loki-engine/examples/page_cache_bench.rs` | Upload throughput and serial/overlapped/prefetch pipeline benchmark |
| `crates/loki-engine/src/lib.rs` | Module declarations + re-exports (additive) |
| `crates/loki-engine/Cargo.toml` | `[[example]]` entries with `required-features = ["gpu"]` (no new dependencies) |
| `docs/MFLASHKV_WINDOWS.md`, `README.md` | This document and a feature-summary bullet |
