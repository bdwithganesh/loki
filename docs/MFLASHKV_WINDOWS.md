# MFlashKV-inspired GPU cache primitives on Windows (pure Rust + WGSL)

Loki is a pure-Rust engine (no C++, CUDA, or FFI). This document describes the GPU-side
cache/concurrency primitives under `crates/loki-engine` (`gpu_lru.rs`, `page_cache.rs`,
`gpu_headless.rs`, `shaders/lru_access.wgsl`, `shaders/page_transform.wgsl`) that adapt the
GPU-adjacent parts of [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) — its
standalone GPU LRU cache manager (**PureLRU**) and its GPU-visible staging / batched-I/O concepts
— to **wgpu 0.20 + WGSL on Windows**, together with the real `loki-io` block-file fetchers
(`BlockFileFetcher` and `BlockWaveFetcher` in `page_cache.rs`) that read pages from aligned
containers built by `crates/loki-io` (pure-Rust Windows unbuffered 4 KiB block I/O, see
[`crates/loki-io/README.md`](../crates/loki-io/README.md)). It records what is implemented, what
cannot be reproduced through wgpu/WDDM, how the pieces fit together, and measured RTX 4080
results.

The GPU LRU/page-cache primitives themselves are additive, and the non-paged inference code
path is unchanged. The separate **paged / streamed KV cache** feature (see
[`PAGED_KV.md`](PAGED_KV.md)) now builds on `StagingRing` and `loki-io` containers
(`LOKI_KV_PAGE_IO=auto` default:
4 KiB pages use the single-block `IoLink`/`IoBatch` worker pipeline; 16/64 KiB pages use one
multi-block `OverlappedFile` operation per page - native Windows IOCP with
`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`, synchronous `AlignedFile` fallback elsewhere
or on setup failure; explicit `iolink`/`iocp`/`overlapped`/`sync`/`sync_fallback`; see
[`NATIVE_IO.md`](NATIVE_IO.md)) to provide real page-table
attention/KV-store shaders and a disk KV tier (`kv_page.rs`, `gpu_paged.rs`,
`shaders/*_paged.wgsl`, wired through `gpu.rs`/`generate.rs`/CLI/serve only when
`--kv-page-dir` is set; existing inference files were touched only for that opt-in feature). The
only new engine dependency is the in-workspace, dependency-free `loki-io` crate
(`loki-io = { workspace = true }`); no external dependencies were added.

## 1. MFlashKV pieces vs. Loki equivalents

| MFlashKV (C++/CUDA, Linux) | Loki (pure Rust + wgpu 0.20 + WGSL) | Status |
|---|---|---|
| `PureLRU` standalone GPU LRU cache manager: integer keys and physical slot indices on the GPU, hits keep their slot, misses take the oldest unreferenced slot, recency updated in input order, per-key slots/miss flags/evicted keys | `GpuLru` (`gpu_lru.rs` + `shaders/lru_access.wgsl`): one workgroup, one compute dispatch per batch, single sequential pass over keys in input order, same hit/miss/eviction semantics; results are `{slot, missed, evicted_valid, evicted_key}` | **Implemented** |
| Device-side request count (`d_count`), reusable input/result buffers, replay (CUDA Graph) after updating device inputs | Persistent keys/count/state/results buffers + bind group + pipeline; kernel reads count from a GPU `u32` buffer; `write_keys`/`set_count`/`run_recorded`, `access_submit`/`read_results`, `encode_access`; `keys_buffer()`/`count_buffer()`/`results_buffer()` exposed for on-device producers/consumers | **Implemented, with replay caveat** (see §4) |
| `lru_view()` read-only mapping/recency query without updating recency | `GpuLru::view()` copies occupancy, recency order (`order: slot indices LRU→MRU`) and per-slot keys to a staging buffer; no compute dispatch, no recency change | **Implemented** |
| GPU-visible staging pages / slots, batched async descriptors with per-request status | `StagingRing` (K mapped host-writable staging buffers with per-slot `SubmissionIndex` completion tracking) + `GpuPagePool` (N fixed-size physical page slots in one GPU storage buffer, batch uploads, download) | **Implemented, host-mediated** (staging buffers must be unmapped for submission in wgpu 0.20) |
| Paged consumer kernels reading pages through a page table | `PageTransform` (`shaders/page_transform.wgsl`): synthetic page-table gather + tunable integer-mixing compute over page words; plus real paged inference kernels (`shaders/rope_kv_store*_paged.wgsl`, `attn_fused*_paged.wgsl`, `kv_store_batch*_paged.wgsl`, `attn_batch*_paged.wgsl`) used by `kv_page.rs`/`gpu_paged.rs` for f16/int8 KV | **Implemented** (synthetic benchmark stand-in + real paged KV attention/store) |
| Batched host I/O waves with per-request status, overlapped with GPU work | `loki-io` (`AlignedFile`, `AlignedBuffer`, `IoLink`, `IoBatch`, `submit_batch`/`finish_batch`, per-request `IoStatus`) behind the `PageFetcher` trait: `BlockFileFetcher` (one aligned multi-block `read_at` per page), `BlockWaveFetcher` (windowed `IoLink`/`IoBatch` two-stage single-block waves), `OverlappedPageFetcher` (windowed multi-block IOCP `OverlappedFile` reads, one per page; see [`NATIVE_IO.md`](NATIVE_IO.md)), and `MemoryPageFetcher` (synthetic), feeding `PagePipeline::{serial, overlapped, overlapped_prefetch}`; the paged KV disk container (`KvContainer`) is Auto by page size: `IoLink` single-block pipeline for 4 KiB pages and one multi-block `OverlappedFile` request per page for 16/64 KiB pages (all pages of a batch together; `LOKI_KV_PAGE_IO=auto|iolink|iocp|sync`, `io_engine` in `/props` `kv_paging`) | **Implemented, host-mediated** (sections 3, 5; limits in 4 and 7.5) |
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

Each barrier in the list above pairs `workgroupBarrier()` (execution + workgroup-memory ordering
for the shared atomic hit record) with `storageBarrier()` (visibility of the shared storage-buffer
updates). Per-key complexity is O(`ceil(capacity / 256)`) parallel loads for the scan, the shift,
and four barrier pairs, independent of batch length. The 7 bindings (1 uniform + 6 storage) and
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

pub struct BlockFileFetcher { /* AlignedFile, page_bytes, blocks_per_page, AlignedBuffer */ }
impl BlockFileFetcher {
    pub fn open(path: impl AsRef<Path>, page_bytes: usize) -> Result<Self, BlockFetcherError>;
    pub fn from_file(file: AlignedFile, page_bytes: usize) -> Result<Self, BlockFetcherError>;
    pub fn read_page(&mut self, page_key: u32, dst: &mut [u8]) -> Result<(), String>;  // PageFetcher::fetch
    pub fn page_bytes(&self) -> usize; pub fn blocks_per_page(&self) -> u64; pub fn max_pages(&self) -> u64;
    pub fn file(&self) -> &AlignedFile; pub fn is_unbuffered(&self) -> bool;
}

pub struct BlockWaveFetcher { /* IoLink, IoBatch, planned keys, window cursor, ready pages */ }
impl BlockWaveFetcher {
    pub fn new(file: Arc<AlignedFile>, page_bytes: usize, keys: &[u32], queue_depth: usize, window_pages: usize)
        -> Result<Self, BlockFetcherError>;
    pub fn reset(&mut self);  // rewind for another run over the same planned keys
    pub fn page_bytes(&self) -> usize; pub fn blocks_per_page(&self) -> usize;
    pub fn window_pages(&self) -> usize; pub fn windows_loaded(&self) -> u64; pub fn planned_keys(&self) -> &[u32];
}
pub enum BlockFetcherError { InvalidPageBytes(usize), FileTooSmall { .. }, Open(..), Buffer(..), InvalidWaveConfig(String), Link(..) }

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

### `PageFetcher` implementations: memory, aligned block file, batched waves

`PageFetcher` is the seam between host page production and the GPU staging pipeline.
Implementations in `page_cache.rs`:

* **`MemoryPageFetcher { extra_rounds }`** — synthetic in-memory pages:
  `fill_synthetic_page(key, dst, extra_rounds)` fills words with a deterministic LCG/rotate mix
  (`extra_rounds` extra rounds per word emulate host-side I/O latency in benchmarks).
* **`BlockFileFetcher`** — real disk pages from a `loki-io` `AlignedFile` container. The
  container is a flat array of 4096-byte blocks; `page_bytes` must be a positive multiple of
  `loki_io::BLOCK_SIZE` (4096) and at most `MAX_PAGE_BYTES` (16 MiB), so `K = page_bytes / 4096`
  blocks form one page stored contiguously. Page `key` lives in blocks `key * K .. key * K + K`;
  `max_pages() = block_count / K` (trailing partial-page blocks are ignored). `page_bytes ==
  4096` (the `GpuPagePool` default) is one block per page. `open(path, page_bytes)` opens an
  existing container, `from_file(file, page_bytes)` wraps an already-open `AlignedFile`
  (`create`/`open_or_create`), and `read_page(key, dst)` / `PageFetcher::fetch` issue one
  `BlockBackend::read_at(first_block, &mut aligned)` of `K` blocks into an internal 4096-byte
  aligned `AlignedBuffer` (one unbuffered positional read per page on Windows) and copy the bytes
  into `dst`. The copy is needed because `fetch` fills an ordinary `&mut [u8]` (the pipeline's
  chunk buffer), which is not guaranteed to be 4 KiB-aligned. `fetch` reports descriptive
  `Err(String)` for wrong destination length, out-of-range pages (key >= `max_pages` or blocks
  beyond the container) and `loki-io` read errors. Construction rejects invalid `page_bytes`
  (`InvalidPageBytes`), containers smaller than one page (`FileTooSmall`), and
  `AlignedFile::open` errors (`Open`).
* **`BlockWaveFetcher`** — real disk pages batched through `loki-io`'s two-stage
  `IoLink`/`IoBatch` API. It is constructed with the exact page-key plan a pipeline run will
  request (`new(Arc<AlignedFile>, page_bytes, keys, queue_depth, window_pages)`), validates the
  config (keys in range, `queue_depth >= 1`, `window_pages >= 1`) and creates an `IoLink` over
  the whole container plus an `IoBatch` with `window_pages * K` request slots. `fetch` serves
  pages from the current window in plan order; when the caller reaches a new window it fills the
  batch with one single-block `IoRequest` per 4 KiB block (reusing single-block buffers returned
  by the previous wave), calls `submit_batch(link, batch, Operation::Read)` (launches the first
  wave of `max(queue_depth - 1, 1)` requests on the link's worker pool and returns while they are
  in flight), then `finish_batch` (drains all waves), checks every per-request `IoStatus` is
  `Success` (otherwise returns an error naming the page and status) and assembles the window's
  pages in host memory. `reset()` rewinds the plan for another run. Calling `fetch` out of plan
  order or after the plan is exhausted is an error. On the pipeline's prefetch thread, window
  loads overlap with GPU copies/compute of earlier pages.
* **`OverlappedPageFetcher`** — multi-block Windows IOCP fetcher built on `loki-io`'s
  `OverlappedFile` (added with the native I/O layer, see [`NATIVE_IO.md`](NATIVE_IO.md)).
  Constructed as `new(Arc<OverlappedFile>, page_bytes, keys, window_pages)` or
  `open(path, page_bytes, keys, window_pages)`; validates the same plan/config rules. Each
  window submits **one multi-block overlapped `ReadFile` per page** (`K` blocks at once, not `K`
  single-block requests) in a single `OverlappedFile::submit` call (all window pages in flight on
  the completion port, no worker threads), waits for the batch, checks every per-page
  `IoStatus`, and copies pages from reused 4096-byte-aligned buffers into `dst`. Errors name
  the failing page and remain retryable/`reset()`-able. `BlockFileFetcher`/`BlockWaveFetcher`
  are unchanged.

Tests cover `BlockFileFetcher` for 4 KiB/8 KiB/16 KiB pages (single- and multi-block), reopen via
`open`, out-of-range and wrong-length errors, `BlockWaveFetcher` with scrambled plans, window
boundaries, `queue_depth = 1`, multi-block pages, reset/exhaustion/plan-order errors, config
validation, `OverlappedPageFetcher` for 4/8/16/64 KiB pages (scrambled plans, window boundaries,
reset/exhaustion/plan-order/wrong-length errors, config validation, truncated-container read
error/retry), and real containers feeding `PagePipeline::{serial, overlapped, overlapped_prefetch}`
with bit-exact output comparison against the CPU reference and `MemoryPageFetcher::new(0)`
(GPU pipeline test configs now include 4 KiB, 16 KiB and 64 KiB pages).

## 4. What is not possible / exact differences from MFlashKV

* **No GPU-initiated NVMe queues or doorbells.** MFlashKV's fastest path lives in kernel/CUDA
  land on Linux: GPU-visible I/O descriptors and queues are consumed by the storage device, and
  the GPU can drive NVMe directly (GPU Direct Storage style). On Windows, wgpu runs in user mode
  over Vulkan/DX12 on top of WDDM; it exposes only command submission to the GPU and buffers.
  There is no API to obtain a raw NVMe submission/completion queue, map device memory or BAR
  doorbells into GPU virtual address space, or let a shader ring a doorbell. wgpu also has no
  peer-memory / external-memory import from a block device. Disk I/O therefore stays
  **host-mediated**: host threads (or `IoLink` worker pools) issue unbuffered positional reads
  through `loki-io` (`FILE_FLAG_NO_BUFFERING` + `seek_read` on Windows, synchronous OS calls on
  pooled handles — no IOCP/io_uring yet), place completed 4 KiB blocks in host memory, and
  upload them to GPU page slots with `copy_buffer_to_buffer`.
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
* **No device-side I/O scheduling or per-request I/O status on the GPU.** `IoBatch::results()`
  (`IoStatus` per request) is checked on the host by `BlockWaveFetcher`; the GPU only sees copies
  of completed pages. Overlap comes from the async wgpu queue (submissions return before
  completion), the ring's depth, `IoLink` worker pools, and host prefetch threads.
* **Aligned-buffer copy and wave granularity.** `PageFetcher::fetch` fills an ordinary
  `&mut [u8]`, so both block fetchers read into 4 KiB-aligned `AlignedBuffer`s (required by
  Windows unbuffered I/O) and copy into `dst`; an aligned-destination fetch API could avoid that
  copy. `BlockFileFetcher` issues one synchronous `read_at` per page (no queueing of its own;
  `loki-io`'s own benchmark shows ~69 µs for depth-1 random 4 KiB reads vs. ~4 µs at depth 64), so
  its overlap comes from the pipeline prefetch thread running it concurrently with GPU work and
  from 16 KiB multi-block reads; `BlockWaveFetcher` gets parallel unbuffered reads via the
  `IoLink` worker pool but loads a whole `window_pages` window per `submit_batch`/`finish_batch`
  pair (it blocks until every wave of that window finishes), so lookahead is window-granular.
* **No GPU timestamps in these benchmarks.** wgpu 0.20 requires the `TIMESTAMP_QUERY` feature and
  timestamp writes for device-side timing; the numbers here are wall-clock host timings. The LRU
  benchmark reports both a full round trip (including submit, readback, map and wait) and an
  amortized submit throughput (no per-call readback). Interpret them accordingly: the GPU LRU
  directory is useful when its results are consumed on-device (no readback/sync per call) or when
  many independent directories/consumers run in parallel; as a standalone synchronous service it
  is far slower than an O(1) host LRU (benchmark below).
* **Not an end-to-end paged inference implementation.** The primitives, `loki-io` block-file
  fetchers, tests, benchmarks, and this design are implemented, but the consumer is still the
  synthetic `PageTransform` kernel. Wiring `GpuLru` + `GpuPagePool` into the existing
  attention/KV path or MoE expert loading (a real paged consumer) and choosing eviction/prefetch
  policies per model is follow-up work; existing model execution is unchanged.
* **Workgroup-scope synchronization.** The WGSL LRU kernel's cross-invocation hand-offs
  (scan hit record, shift phases, writes visible to the next key iteration) pair
  `workgroupBarrier()` (execution + workgroup-memory ordering for the shared atomic hit record)
  with `storageBarrier()` (storage-buffer visibility for the shared `order`/`slot_keys`/`results`/
  `occupancy_buf` buffers), matching the md_* kernels. No grid-wide synchronization is used.

## 5. Integration architecture with `loki-io` (implemented)

```text
 NVMe / disk
     │  Windows unbuffered positional reads (FILE_FLAG_NO_BUFFERING, 4 KiB-aligned buffers)
     ▼
 crates/loki-io: AlignedFile / AlignedBuffer / IoLink / IoBatch / submit_batch / finish_batch / IoStatus
                OverlappedFile (Win32 IOCP) / OverlappedLink / OverlappedBatch / OverlappedRequest
     │   ├── BlockFileFetcher: one read_at of the page's K contiguous blocks per fetch (direct)
     │   ├── BlockWaveFetcher: window_pages pages per IoLink two-stage wave (single-block requests)
     │   └── OverlappedPageFetcher: window_pages pages, one multi-block IOCP read per page (no workers)
     ▼  page bytes in dst (host memory)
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
   slots. Evicted keys tell the host which cached entries or in-flight loads can be dropped.
4. The host reads each miss page from the `loki-io` container through a `PageFetcher`:
   * `BlockFileFetcher` issues one `AlignedFile::read_at` of `K` blocks per page into an aligned
     `AlignedBuffer`, then copies into `dst`. Simple and single-threaded: on the tested machine a
     4 KiB unbuffered page costs ~27 µs (~145 MB/s, 37k pages/s); 16 KiB pages cost ~58 µs
     (~271 MB/s).
   * `BlockWaveFetcher` reads `window_pages` pages per window through `IoLink`/`IoBatch`:
     `submit_batch` launches the first wave of `max(queue_depth - 1, 1)` single-block requests on
     the link's worker pool and returns, `finish_batch` drains the waves and fills per-request
     `IoStatus`, and every status is checked before the window's pages are assembled. With
     window 16 and queue depth 32 it amortizes to ~5.7 µs/page for 4 KiB (~687 MB/s, 176k
     pages/s) and ~17 µs/page for 16 KiB (~896 MB/s).
   * `OverlappedPageFetcher` reads `window_pages` pages per window as one **multi-block**
     overlapped `ReadFile` per page through `loki-io`'s IOCP `OverlappedFile` (no worker threads;
     all pages of the window in flight at once) and checks every per-page `IoStatus`. Measured on
     the Gen5 drive (same run): fetch-only 428 MB/s for 4 KiB pages (single-thread syscall-bound,
     slower than the wave fetcher), **1,358 MB/s for 16 KiB pages (2.07x wave)** and
     **3,620 MB/s for 64 KiB pages (5.80x wave)**; in `PagePipeline::overlapped_prefetch` it
     reaches the GPU floor at 16 KiB (13.43 ms vs 15.21 ms wave, 13.84 ms memory floor) and
     64 KiB (10.29 ms vs 11.74 ms wave, 10.10 ms memory floor). Details in
     [`NATIVE_IO.md`](NATIVE_IO.md).
   `PagePipeline::overlapped_prefetch` runs any fetcher on a scoped prefetch thread while the
   GPU copies/computes earlier pages; `PipelineOutcome` reports elapsed time, ring waits and
   submissions, and the benchmark verifies bit-identical outputs against the expected transform.
5. Each fetched page is written into a mapped staging slot, unmapped, and copied with
   `copy_buffer_to_buffer` into the physical slot chosen in step 2 (ring depth controls how many
   pages can be in flight before the host blocks on a slot reuse). Page-table entries for the
   consumer are updated (`PageTransform::set_page_table` / a custom consumer's table).
6. Consumer kernels read `pages[page_table[logical]]` from `pages_buffer()` and are submitted
   after the copies that fill those slots. When slots are reused across waves, the consumer for
   the old occupant must be submitted before the new occupant's copies (queue order protects the
   old data; `PagePipeline` enforces the same rule with `chunk_pages <= pool_slots`).

Page granularity and container layout: `GpuPagePool`/`PageTransform` accept any `page_bytes` that
is a nonzero multiple of 4, while the block fetchers require a positive multiple of 4096 (one
`loki-io` block, up to 16 MiB). In the container, page `key` occupies blocks
`key * K .. key * K + K` with `K = page_bytes / 4096` (contiguous multi-block pages:
`page_bytes = 4096` → 1 block, `16384` → 4 blocks); `max_pages = block_count / K` and trailing
blocks that do not fill a page are ignored. `page_bytes = 4096` is the recommended default
because it matches one `loki-io` request and the LRU granularity; larger pages reduce per-page
metadata/staging overhead and amortize `AlignedFile::read_at` latency (see §7.3); use
`BlockWaveFetcher` for single-block wave comparison/legacy parity (it issues one single-block
`IoRequest` per 4 KiB block regardless of page size) and `OverlappedPageFetcher` for
multi-block IOCP reads (one multi-block overlapped read per page, see [`NATIVE_IO.md`](NATIVE_IO.md)).

Honest limits of this architecture on Windows:

* Every byte crosses the host-mediated path (disk → host aligned buffer → pipeline buffer →
  mapped staging memory → GPU copy into page slots). There is no NVMe-to-VRAM DMA bypass; upload
  bandwidth is bounded by host memory, host-visible memory writes, disk latency/bandwidth and wgpu
  copy submission overhead.
* The `loki-io` fetchers are real and measured (§7.3), but the consumer is still synthetic
  (`PageTransform`), not a paged attention/MoE kernel, and eviction/prefetch policy selection per
  model is not implemented. Real end-to-end throughput will depend on the real consumer kernel
  and disk state.
* All three fetchers copy out of 4 KiB-aligned I/O buffers into the pipeline's unaligned `dst`.
  `BlockFileFetcher` performs one synchronous unbuffered read at a time; `BlockWaveFetcher`
  parallelizes across `IoLink` workers but blocks per window, uses wave barriers and splits
  pages into single-block requests; `OverlappedPageFetcher` uses one multi-block overlapped
  IOCP read per page (no worker threads) and owns the aligned buffers until each window is
  collected (see [`NATIVE_IO.md`](NATIVE_IO.md)). The original `AlignedFile`/`IoLink` engine
  still uses synchronous OS calls on worker threads (no `io_uring`); the overlapped IOCP path
  is the native Windows async engine.
* No kernel module, no raw disk access, no WDDM escape hatches.
* Eviction correctness is the caller's responsibility: `GpuLru` reports evicted keys/slots but
  does not cancel or move page data itself.

## 6. Verification

### Paged KV cache follow-up (branch `feat/paged-kv`)

The real paged inference integration is documented and measured in [`PAGED_KV.md`](PAGED_KV.md).
Summary on the same machine (RTX 4080 via Vulkan, Rust 1.100.1): `cargo fmt --all -- --check`
clean, `cargo check --workspace --all-targets` zero warnings, **343 unit/integration tests + 2
`loki-io` doctests** pass after merging master `60c9646`, the paged-KV audit-hardening fixes, and
the focused follow-up (GGUF 70, CLI 10, tokenizer 7, engine 151, registry 4, server 52, loki-io
49; 345 test cases),
including the 13 audit-fix regression tests, 16 `kv_page` CPU tests (layout/container/manager/
faults, clean-eviction disk_valid/no-I/O, table/partial-upload poisoning, mid-restore failure
invalidation, container create cleanup, required-size/create-failure context, 250-step randomized
parity), 3 `gpu_paged` planning tests (uniform sizes, pool floor/clamp/limits, 1 MiB auxiliary
budget including 16 MiB pages -> 1 staging + 1 readback slot), 9 paged GPU tests (resident
eviction f16/int8, streamed f16/int8, prefill/verify/rewind, snapshot/restore cross-parity,
hybrid suffix parity, 16 MiB page `PagedKv::new`, partial-tail/asymmetric-dim snapshots,
mid-loop restore write-failure runner reset/container check, poison/non-blocking cached stats +
Drop cleanup; all bitwise logits comparisons, skipped cleanly under
`LOKI_GPU_ADAPTER=__no_such_adapter__`), 4 engine paging tests (option validation/rejections
including `--gpu-layers auto`, CPU and zero layers; end-to-end mid-loop restore failure at layer
1), 1 CLI parse test and 1 serve `/props` `kv_paging` presence/absence test. `--gpu-layers auto` is rejected under paging (use `all` or fixed N);
container `.bin` files are preallocated for full logical KV (`logical_pages * page_bytes`) and
need that much free disk space on `--kv-page-dir` (create errors report required bytes/GiB, path
and free-space hint; partial files cleaned). Mid-loop restore failure at layer 1 after layer 0
was written is verified; shared RAII unmap covers all GPU readback helpers. `ensure_layer` uses a free-slot stack, resident-prefix
fast path and reused scratch; dirty write-back sets `disk_valid` while clean evictions preserve
it; readback unmaps via RAII and panics/poisoned mutexes surface `poisoned`/`last_error` in stats;
snapshot/restore lock per layer and `/props` is non-blocking cached stats. Real-model checks
(Qwen2.5-0.5B f16/int8, Qwen3-0.6B f16/int8) covered non-paged regression, resident parity and
overhead (64-token f16 bench: non-paged median 234.8 tok/s, paged 64 KiB 233.9, paged 4 KiB
231.6), 6-slot eviction server with `/props` `kv_paging` counters, prompt-cache repeat/autosave
skip, `/slots` save/restore, prompt-cache-dir restart, and streamed contexts larger than the pool
with token-identical outputs and reported ms/token and disk byte volumes. Honest limits:
page I/O is `LOKI_KV_PAGE_IO=auto` by page size: 4 KiB pages use the single-block
IoLink/IoBatch worker pipeline, and 16/64 KiB pages use one multi-block OverlappedFile request
per page (native Windows IOCP with synchronous fallback; explicit iolink/iocp/overlapped/sync/
sync_fallback; io_engine in /props kv_paging; see section 7.5), but GPU upload/download remains
host-mediated with no GPU-initiated I/O and no background prefetch thread overlapping disk I/O
with compute in this path,
whole-layer page granularity (no tiled sub-layer streaming), no CPU KV paging, MD/continuous
batching disabled while paging is enabled, `--gpu-layers auto` rejected with paging,
forward/prefill/verify still hold the paged lock across one step (snapshot/restore and stats are
finer-grained), and container disk size is full logical KV regardless of GPU pool size.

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

Outcomes on this machine (Windows 11, RTX 4080 via Vulkan, Rust 1.100.1, merged with master
`4a51f03` including `loki-io`, logprobs/logit_bias and slot-cache persistence):

* `cargo fmt --all -- --check`: clean.
* `cargo check --workspace --all-targets`: succeeds with zero warnings.
* `cargo test --workspace`: **308 unit/integration tests passed, 0 failed, plus 2 `loki-io`
  doctests (310 test cases)** on the audit-fix-only tree before merging paged KV (post-merge total
  is 343 + 2 above; GGUF 70, CLI 9, tokenizer 7, engine 118, registry 4, server 51, loki-io 49),
  including the 25 page-cache/LRU tests from this work:
  * 12 in `gpu_lru` (3 CPU-only + 9 GPU),
  * 13 in `page_cache` (5 non-GPU: 2 CPU-only + 3 `loki-io` block-file fetcher tests without wgpu;
    8 GPU: 7 pipeline/transform tests + 1 real-container pipeline test).
  All 17 GPU tests ran on the RTX 4080 (Vulkan) test runs. The same run includes the 6 coordinator
  tests, 10 logprobs/logit_bias tests, and 13 audit-fix regression tests (see `README.md` and
  `docs/PORTING.md`).
* No-GPU skip path verified by running `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test -p
  loki-engine -- gpu_lru page_cache --nocapture`: the 17 GPU tests each printed
  `skipping ... GPU test: no usable wgpu adapter` and the suite still passed 25/25 in 0.91 s (the
  8 non-GPU tests, including the 3 block-file fetcher tests, ran normally). Both benchmark
  examples also print a `no usable wgpu adapter; skipping benchmark` message and exit 0 under
  the same override.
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
* `loki-io` fetcher coverage: `BlockFileFetcher` reads 4 KiB/8 KiB/16 KiB pages from real
  `AlignedFile` containers (created with `loki_io::AlignedFile::create`, written through
  `write_at`, reopened through `BlockFileFetcher::open`), rejects wrong lengths and out-of-range
  keys (`max_pages`, `u32::MAX`) and recovers after errors; `BlockWaveFetcher` reads scrambled
  plans across 4/8/16 KiB pages with window boundaries, `queue_depth = 1` multi-wave windows and
  `reset()`, and rejects out-of-range plans, zero queue depth/window and wrong-order/exhausted
  fetches; `block_file_fetchers_feed_pipeline_and_propagate_errors` runs real containers (4 KiB
  and 16 KiB pages) through `PagePipeline::{serial, overlapped, overlapped_prefetch}` with
  `BlockFileFetcher` and `BlockWaveFetcher`, compares outputs bit-exact with the expected
  synthetic transform and `MemoryPageFetcher::new(0)`, and checks that an out-of-range page key
  surfaces as `PageCacheError::Fetch { page, .. }` with the pipeline reusable afterwards. Temp
  container directories live under the OS temp directory and are removed by an RAII guard.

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
were stable. The §7.2 tables come from one warmed run; a later run of the same binary gave
serial 22.30 ms / overlapped 19.71 ms / prefetch 15.59 ms and upload rows within ~3% of the
listed values. §7.3 reads a real `loki-io` container created in the OS temp directory on the
machine's NVMe with Windows unbuffered I/O.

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
* **Caveats:** in §7.2 "fetch" and "compute" are synthetic CPU/GPU integer-mixing loops, not real
  disk I/O or attention kernels. Those numbers demonstrate the pipeline mechanics and relative
  overlap on this machine; §7.3 replaces the synthetic fetcher with real `loki-io` container reads.

### 7.3 Real `loki-io` block-file fetchers vs. memory fetcher (`page_cache_bench`)

The benchmark's last section creates a fresh `loki-io` `AlignedFile` container in the OS temp
directory (`%TEMP%`, same NVMe), writes 256 pages of deterministic content with unbuffered
writes, flushes it, closes it, and reads it back through the real fetchers while running the same
`PagePipeline` configuration: 256 pages, `compute_rounds = 2048`, 64 pool slots, staging depth 4,
`chunk_pages = 8`, `prefetch_depth = 8`; `BlockWaveFetcher` uses `window_pages = 16` and
`queue_depth = 32` (wave size 31). The key plan is `(i * 17 + 3) % 256`, an in-range scrambled
permutation of all pages. On Windows the container reads are unbuffered
(`FILE_FLAG_NO_BUFFERING`, 4 KiB-aligned internal buffers), so the OS file cache does not hide
disk latency. Rows are best of 2 repetitions after the ≥300 ms GPU warm-up; every row's outputs
are checked bit-exact against the expected transform and the memory fetcher's outputs.

Host-only fetch references (no GPU work; time to fetch all 256 pages into a host buffer):

| page bytes | blocks/page | MemoryPageFetcher(0) | BlockFileFetcher (one `read_at`/page) | BlockWaveFetcher (w=16, d=32) |
|---:|---:|---:|---:|---:|
| 4096 | 1 | 0.03 ms (30.5 GB/s) | 6.88 ms = 145.4 MB/s, 37,216 pages/s (~27 µs/page) | 1.46 ms = 686.9 MB/s, 175,848 pages/s (16 windows) |
| 16384 | 4 | 0.13 ms (30.8 GB/s) | 14.73 ms = 271.5 MB/s, 17,376 pages/s (~58 µs/page) | 4.47 ms = 895.5 MB/s, 57,313 pages/s (16 windows) |

Pipeline results, 4 KiB pages (256 pages = 1.00 MiB; checksum `0x51e7fed5eb23acad`):

| fetcher | mode | time ms | MB/s | pages/s | ring waits | submissions | speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| MemoryPageFetcher(0) | serial | 6.12 | 163.3 | 41,810 | 128 | 64 | 1.00× |
| MemoryPageFetcher(0) | overlapped | 4.39 | 227.7 | 58,292 | 252 | 64 | 1.39× |
| MemoryPageFetcher(0) | overlapped + prefetch | 4.50 | 222.2 | 56,894 | 252 | 64 | 1.36× |
| BlockFileFetcher | serial | 14.58 | 68.6 | 17,555 | 128 | 64 | 1.00× |
| BlockFileFetcher | overlapped | 14.43 | 69.3 | 17,738 | 252 | 64 | 1.01× |
| BlockFileFetcher | overlapped + prefetch | **8.88** | **112.6** | **28,833** | 252 | 64 | **1.64×** |
| BlockWaveFetcher (w=16, d=32) | serial | 7.80 | 128.3 | 32,833 | 128 | 64 | 1.00× |
| BlockWaveFetcher (w=16, d=32) | overlapped | 7.34 | 136.2 | 34,865 | 252 | 64 | 1.06× |
| BlockWaveFetcher (w=16, d=32) | overlapped + prefetch | **5.62** | **178.0** | **45,565** | 252 | 64 | **1.39×** |

Pipeline results, 16 KiB pages (4 blocks/page, 256 pages = 4.00 MiB; checksum
`0x25835d126f0e5965`):

| fetcher | mode | time ms | MB/s | pages/s | ring waits | submissions | speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| MemoryPageFetcher(0) | serial | 13.68 | 292.4 | 18,716 | 128 | 64 | 1.00× |
| MemoryPageFetcher(0) | overlapped | 11.40 | 350.7 | 22,447 | 252 | 64 | 1.20× |
| MemoryPageFetcher(0) | overlapped + prefetch | 11.38 | 351.6 | 22,499 | 252 | 64 | 1.20× |
| BlockFileFetcher | serial | 40.66 | 98.4 | 6,297 | 128 | 64 | 1.00× |
| BlockFileFetcher | overlapped | 34.31 | 116.6 | 7,462 | 252 | 64 | 1.19× |
| BlockFileFetcher | overlapped + prefetch | **19.87** | **201.3** | **12,883** | 252 | 64 | **2.05×** |
| BlockWaveFetcher (w=16, d=32) | serial | 20.65 | 193.7 | 12,396 | 128 | 64 | 1.00× |
| BlockWaveFetcher (w=16, d=32) | overlapped | 15.80 | 253.1 | 16,200 | 252 | 64 | 1.31× |
| BlockWaveFetcher (w=16, d=32) | overlapped + prefetch | **14.18** | **282.1** | **18,055** | 252 | 64 | **1.46×** |

Interpretation:

* **`MemoryPageFetcher(0)` rows are the GPU/transfer floor** for this configuration (cheap host
  fill): 4.4–6.1 ms for 1 MiB of 4 KiB pages, 11.4–13.7 ms for 4 MiB of 16 KiB pages; serial is
  slower than overlapped by the per-chunk readback synchronization cost.
* **`BlockFileFetcher` (direct, one synchronous `read_at` per page)**: single-threaded unbuffered
  reads cost ~27 µs per 4 KiB page (145 MB/s) and ~58 µs per 16 KiB page (271 MB/s). Serial runs
  add the GPU work and readback waits on top of the I/O time (14.58 ms / 40.66 ms). Same-thread
  `overlapped` helps only marginally (1.01× / 1.19×) because the calling thread blocks in
  synchronous unbuffered I/O instead of running ahead. With the scoped prefetch thread the GPU
  work hides behind I/O: 8.88 ms (1.64× over serial, 112.6 MB/s) for 4 KiB pages and 19.87 ms
  (2.05×, 201.3 MB/s) for 16 KiB pages — close to fetch-only time (6.88 / 14.73 ms) plus the final
  GPU tail and readback.
* **`BlockWaveFetcher` (`IoLink` worker pool + `IoBatch` waves, window 16, depth 32)**: batching
  through `loki-io`'s two-stage wave API parallelizes unbuffered reads across the link's worker
  pool (up to 31 single-block requests per wave), cutting fetch-only time to 1.46 ms (687 MB/s,
  175,848 pages/s) for 4 KiB pages and 4.47 ms (896 MB/s) for 16 KiB pages — ~4.7× / ~3.3× faster
  than the direct single-thread fetcher. Through the pipeline with prefetch it reaches 5.62 ms
  (178.0 MB/s, 1.39× over its own serial run) for 4 KiB pages, where I/O is now smaller than the
  GPU staging/compute floor (4.4–4.5 ms), and 14.18 ms (282.1 MB/s, 1.46× over serial) for 16 KiB
  pages versus the 11.4 ms memory-fetcher floor.
* **Takeaways:** the real `loki-io` fetchers plug into the same `PagePipeline` without changes to
  the GPU side; the prefetch thread is what turns real disk reads into overlap (1.6–2.1× over
  serial with the simple direct fetcher, 1.4–1.5× with the already-fast wave fetcher), and
  `loki-io`'s wave pipeline is what makes many small 4 KiB reads fast on Windows. 16 KiB pages
  amortize both the unbuffered read latency and the per-page staging/metadata overhead (≈2× MB/s
  over 4 KiB pages on the GPU side as well).
* **Caveats:** the container is freshly created in `%TEMP%` and flushed before reading, so these
  are warm-NVMe-state numbers without competing I/O; the consumer is still the synthetic
  `PageTransform` (`compute_rounds = 2048`), not a real attention/MoE kernel; run-to-run and
  drive-state variance applies as in §7.2. `BlockFileFetcher` remains the right choice when I/O
  parallelism is provided elsewhere or simplicity matters; `BlockWaveFetcher` needs the key plan
  up front and pays window-granular blocking.

### 7.4 Native I/O follow-up: multi-block IOCP page fetcher (RTX 4080 + Gen5 `C:`)

Added after the original §7.3 run (which is kept above as the historical baseline). The page
benchmark now also runs `OverlappedPageFetcher` (window 16, one multi-block overlapped
`ReadFile` per page through `loki-io`'s `OverlappedFile`, no worker threads) and a 64 KiB page
suite (64 pages × 64 KiB = 4 MiB, same bytes/output work as 16 KiB). Best of 2 reps; outputs
bit-exact; full tables in [`NATIVE_IO.md`](NATIVE_IO.md).

Host-only fetch reference (new run on Gen5 `C:` `%TEMP%`):

| page bytes (container) | BlockFileFetcher | BlockWaveFetcher (w=16,d=32) | OverlappedPageFetcher (w=16) |
|---|---:|---:|---:|
| 4 KiB (256 pages, 1 MiB) | 8.43 ms = 118.6 MB/s | **1.69 ms = 590.7 MB/s** | 2.34 ms = 427.7 MB/s |
| 16 KiB (256 pages, 4 MiB) | 15.83 ms = 252.7 MB/s | 6.11 ms = 655.2 MB/s | **2.95 ms = 1,357.5 MB/s (2.07× wave)** |
| 64 KiB (64 pages, 4 MiB) | 4.79 ms = 834.3 MB/s | 6.41 ms = 624.3 MB/s | **1.11 ms = 3,619.6 MB/s (5.80× wave)** |

Pipeline `overlapped_prefetch` time (ms) for the same run (serial in parentheses for the new
fetcher):

| page bytes | Memory floor | BlockFileFetcher | BlockWaveFetcher | OverlappedPageFetcher |
|---|---:|---:|---:|---:|
| 4 KiB | 7.42 | 12.37 | **7.47** | 9.20 (serial 11.87) |
| 16 KiB | 13.84 | 18.50 | 15.21 | **13.43** (serial 23.68) |
| 64 KiB | 10.10 | 10.87 | 11.74 | 10.29 (serial 13.06) |

Takeaways: one multi-block IOCP read per page is **2.1× / 5.8× faster** than the single-block
wave path in fetch-only 16/64 KiB tests and reaches the GPU pipeline floor at 16 KiB and 64 KiB;
at 4 KiB pages the single-thread IOCP syscall path is slower than the 32-worker wave fetcher,
the same pattern as the 4 KiB IOCP-vs-threads benchmark in [`NATIVE_IO.md`](NATIVE_IO.md).
Before/after caveat: §7.3 used the previous run (same drive/session variance); its 16 KiB wave
fetch-only was 896 MB/s and 4 KiB 687 MB/s — the wave fetcher code is unchanged, so compare rows
within a run (this run's 4 KiB wave prefetch is 7.47 ms vs the historical 5.62 ms).

### 7.5 Paged KV container follow-up: Auto-policy `IoLink` / multi-block IOCP `KvContainer` (RTX 4080 + Gen5 `C:`)

The inference paged-KV disk tier (`crates/loki-engine/src/kv_page.rs`) selects between two
engines via `LOKI_KV_PAGE_IO`:

* `auto` (default): 4 KiB pages (`blocks_per_page == 1`) use the previous single-block
  `IoLink`/`IoBatch` worker pipeline (32-worker `IoLink`, K=1 request/page, preserving 4 KiB
  read/write throughput); 16/64 KiB pages use multi-block `OverlappedFile` (one multi-block
  `K`-block request per logical page; all pages of a chunk - up to `max(1, 512/K)` pages = 512
  blocks = 2 MiB - submitted in one `OverlappedFile::submit` call; native Windows IOCP with
  `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`, synchronous `AlignedFile` fallback elsewhere
  or setup failure; manager `EnsureScratch` exact-page `AlignedBuffer`s moved through the batch
  and restored in place, no bounce copy; missing/wrong-size completions replaced with fresh
  exact-page buffers and reported, scratch repaired/cleared after errors).
* `iolink` forces the old pipeline for any page size (recovery option for write-heavy 16 KiB
  workloads); `iocp`/`overlapped` forces multi-block overlapped; `sync`/`sync_fallback`/
  `sync-fallback`/`fallback` forces synchronous multi-block (`OverlappedEngine::SyncFallback`);
  invalid non-empty values fail container creation with `invalid LOKI_KV_PAGE_IO value '...'`.
  In-memory/fault-injection tests keep the multi-block `BlockBackend::read_at`/`write_at` seam.
* `KvPagingStats.io_engine` (`serde(default)`) reports `"iolink"`, `"iocp"`, or
  `"sync-multiblock"` (`"block"` in tests) via `Engine::kv_paging_stats()` and `/props`
  `kv_paging.io_engine`.

`cargo run --release -p loki-io --example paged_io_bench` (random page order, 128 MiB container on
Gen5 `C:` / 64 MiB on Gen4 `E:`, best of 2 reps; `IoLink4K` old, `Auto` policy, `SyncMultiBlock`,
`OverlappedIOCP`; observed `is_native_iocp=true` on this run, synchronous fallback supported and
not asserted):

| drive | page | op | IoLink4K | Auto(policy) | SyncMultiBlock | OverlappedIOCP |
|---|---:|---|---:|---:|---:|---:|
| Gen5 `C:` 128 MiB | 4 KiB | read | **970.0 MiB/s (248,332/s)** | 957.4 (245,085) | 78.8 (20,172) | 522.9 (133,860) |
| | 4 KiB | write | **1,223.5 (313,216)** | 1,135.6 (290,715) | 192.7 (49,331) | 177.7 (45,483) |
| | 16 KiB | read | 943.4 (60,381) | **2,041.8 (130,678)** | 302.6 (19,368) | 2,031.5 (130,014) |
| | 16 KiB | write | **1,236.1 (79,110)** | 818.8 (52,405) | 750.8 (48,053) | 811.9 (51,961) |
| | 64 KiB | read | 1,049.8 (16,797) | **5,624.4 (89,991)** | 961.2 (15,380) | 5,993.1 (95,889) |
| | 64 KiB | write | 1,355.7 (21,692) | **3,445.7 (55,132)** | 2,618.8 (41,901) | 3,418.4 (54,694) |
| Gen4 `E:` 64 MiB | 4 KiB | read | **823.7 (210,871)** | 796.0 (203,775) | 63.6 (16,293) | 538.9 (137,970) |
| | 4 KiB | write | **1,326.1 (339,489)** | 1,190.5 (304,778) | 197.2 (50,473) | 192.4 (49,266) |
| | 16 KiB | read | 774.0 (49,535) | **1,935.7 (123,882)** | 137.5 (8,801) | 1,877.8 (120,177) |
| | 16 KiB | write | **1,295.4 (82,907)** | 655.6 (41,959) | 665.0 (42,562) | 661.4 (42,331) |
| | 64 KiB | read | 652.8 (10,445) | **2,936.0 (46,975)** | 579.1 (9,265) | 2,959.2 (47,346) |
| | 64 KiB | write | 1,427.0 (22,832) | **3,432.9 (54,927)** | 2,082.9 (33,327) | 3,554.5 (56,872) |

Auto restores the old 32-worker `IoLink` path for 4 KiB pages (full 4 KiB read+write recovery;
the small IoLink4K vs Auto gap is run-to-run noise). 16 KiB Auto uses IOCP: reads win 2.2x/2.5x
but writes regress ~1.5-2.0x (1,236 -> 819 MiB/s Gen5; 1,295 -> 656 MiB/s Gen4) - use
`LOKI_KV_PAGE_IO=iolink` for write-heavy 16 KiB; 64 KiB reads/writes win 2.5-5.4x. Live Qwen2.5-0.5B
f16 RTX 4080 re-verification: byte-identical 32-token output vs master for non-paged, 4 KiB
resident (`--kv-page-kib 4 --kv-pool-mib 1`, Auto->`iolink`) and 64 KiB streamed
(`--kv-pool-mib 1`, Auto->`iocp`), plus `sync_fallback`/`iolink`; 4 KiB streamed (128 tokens,
pool 1) identical to baseline 128-token output; invalid `LOKI_KV_PAGE_IO=bogus` rejected; `/props`
`kv_paging.io_engine` observed `iolink` (4 KiB), `iocp` (64 KiB), `sync-multiblock`
(`sync_fallback`). Prior live measurements remain: streamed 64-token bench median 93.9 -> 119.8
tok/s (10.65 -> 8.35 ms/token); 6-slot eviction server outputs/`kv_paging` counters identical to
baseline; snapshot/auto-persist/restart parity (1,572,864-byte lazy reload, identical text).
Audit tests: **520 passed + 2 `loki-io` doctests (2 ignored helpers)** = 522 test cases (engine
293 incl. 29 `kv_page` tests; GGUF 75; CLI 13; tokenizer 7; registry 4; serve 54; `loki-io` 74);
9 `paged_gpu` tests pass with zero skips on the RTX 4080 (clean skip messages under
`LOKI_GPU_ADAPTER=__no_such_adapter__`).
## 8. Files added / touched

| File | Purpose |
|---|---|
| `crates/loki-engine/src/shaders/lru_access.wgsl` | Single-workgroup GPU LRU access kernel |
| `crates/loki-engine/src/gpu_lru.rs` | `GpuLru`, `AccessResult(s)`, `LruView`, `CpuLruRef`, errors, unit/GPU tests |
| `crates/loki-engine/src/shaders/page_transform.wgsl` | Synthetic page-table consumer kernel |
| `crates/loki-engine/src/page_cache.rs` | `StagingRing`, `GpuPagePool`, `PageTransform`, `PageFetcher`, `MemoryPageFetcher`, `BlockFileFetcher` + `BlockWaveFetcher` + `OverlappedPageFetcher` (`loki-io`-backed; multi-block IOCP page reads), `BlockFetcherError`, `PagePipeline`, tests |
| `crates/loki-engine/src/gpu_headless.rs` | Headless wgpu adapter/device helper for tests and examples (skips gracefully when no adapter exists) |
| `crates/loki-engine/examples/gpu_lru_bench.rs` | GPU LRU vs CPU reference benchmark |
| `crates/loki-engine/examples/page_cache_bench.rs` | Upload throughput, synthetic serial/overlapped/prefetch pipeline, chunk sweep, and real `loki-io` block-file fetcher comparison including `OverlappedPageFetcher` and 64 KiB pages |
| `crates/loki-io/src/overlapped.rs`, `src/overlapped_link.rs`, `tests/overlapped.rs`, `examples/iocp_bench.rs` | Native Windows IOCP engine (`OverlappedFile`/`OverlappedBatch`), `OverlappedLink` wave engine, 11 tests, IOCP-vs-threads benchmark |
| `crates/loki-engine/src/par.rs` | Optional runtime-discovered Windows worker CPU affinity (`LOKI_THREAD_AFFINITY`), tests |
| `docs/NATIVE_IO.md` | Design, Win32 API/ownership invariants, IOCP vs threads and affinity measurements, limitations |
| `crates/loki-engine/src/lib.rs` | Module declarations + re-exports (additive) |
| `Cargo.toml`, `Cargo.lock` | Workspace member `crates/loki-io` (from master) + `loki-io` workspace dependency |
| `crates/loki-engine/Cargo.toml` | `loki-io = { workspace = true }`; `[[example]]` entries with `required-features = ["gpu"]` (no external deps) |
| `crates/loki-io/README.md` | Cross-reference updates: GPU page-cache integration row and limitation text |
| `crates/loki-engine/src/kv_page.rs` | Paged KV geometry, `KvContainer` with Auto-policy engines (`iolink` 4 KiB / multi-block `OverlappedFile` `iocp` or sync fallback, `LOKI_KV_PAGE_IO`, `KvPagingStats.io_engine`, exact-page buffer move/restore, missing-completion replacement) + multi-block `BlockBackend` test seam, host LRU residency manager, stats, CPU tests (29) |
| `crates/loki-engine/src/gpu_paged.rs` | GPU page pool/page table, paged pipeline wrapper, staging/readback transport, parameter structs |
| `crates/loki-engine/src/shaders/*_paged.wgsl` | 8 paged f16/int8 decode + batched KV-store/attention kernels |
| `crates/loki-io/examples/paged_io_bench.rs` | IoLink4K / Auto-policy / sync multi-block / overlapped IOCP container benchmark (4/16/64 KiB pages; prints observed IOCP/fallback state) |
| `docs/PAGED_KV.md` | Paged / streamed KV cache user/design/verification document |
| `docs/MFLASHKV_WINDOWS.md`, `docs/PORTING.md`, `README.md` | This document, paging integration note, verification/test counts, and feature-summary bullet |
