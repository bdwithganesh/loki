# Native Windows I/O and CPU-affinity layer

This document covers Loki's user-mode native Windows performance work:

1. an overlapped / I/O-completion-port (IOCP) asynchronous backend in `loki-io`
   (`OverlappedFile`, `OverlappedBatch`, `OverlappedLink`),
2. multi-block page I/O in the page cache and the paged KV disk tier
   (`OverlappedPageFetcher` and the `KvContainer` built on `OverlappedFile`,
   benchmarked against the existing single-block `IoLink` paths), and
3. optional CPU-affinity pinning for the low-latency worker pool in
   `loki-engine`'s `par.rs`.

## Manager decision: no kernel or GPU drivers

The original request was to "remove all bottlenecks, gain full native raw
hardware speed, you can modify drivers if you want". Loki deliberately does
**not** write, patch or load OS, GPU or NVMe kernel drivers:

* WDDM and NVIDIA's proprietary driver do not expose GPU-initiated NVMe
  doorbells or peer-to-peer disk-to-VRAM transfers to user mode on consumer
  Windows;
* a kernel driver would be unsigned/test-signing-only, could bugcheck the
  machine or corrupt data, and cannot be built or verified in this repository;
* every Loki storage path operates on a container file inside a mounted
  filesystem, which is what a kernel driver would have to bypass to gain much.

Instead this layer uses documented user-mode Win32 APIs to get closer to the
hardware without touching the kernel:

* `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` file handles (unbuffered I/O,
  safe for caching-sensitive benchmarks),
* `CreateIoCompletionPort` + `GetQueuedCompletionStatus` + `CancelIoEx`
  for native asynchronous I/O,
* `ReadFile` / `WriteFile` with explicit 64-bit `OVERLAPPED` offsets,
* one multi-block `ReadFile` per page instead of `K` single-block requests,
* `GetLogicalProcessorInformation` + `SetThreadAffinityMask` for
  topology-discovered worker pinning.

Nothing in this work changes GPU code, KV paging semantics, quantized CPU
kernels, or the existing synchronous `AlignedFile` / `IoLink` API. The paged
KV disk container (`crates/loki-engine/src/kv_page.rs`) additionally uses the
same `OverlappedFile` engine for multi-block page I/O (§4.3, `docs/PAGED_KV.md`).

## 1. IOCP backend in `loki-io`

### Public API

The new module `crates/loki-io/src/overlapped.rs` adds zero-dependency,
minimal `kernel32` FFI (`#[link(name = "kernel32")] extern "system"`) and:

```rust
pub struct OverlappedRequest { pub index: usize, pub first_block: u64, pub buffer: AlignedBuffer }
pub struct OverlappedCompletion { pub index: usize, pub buffer: AlignedBuffer,
                                 pub bytes_transferred: usize, pub status: IoStatus }

pub enum OverlappedEngine { Auto, SyncFallback }

pub struct OverlappedFile { /* path, blocks, IOCP engine or sync fallback */ }
impl OverlappedFile {
    pub fn create(path, blocks) -> Result<Self, AlignedFileError>;
    pub fn open(path) -> Result<Self, AlignedFileError>;
    pub fn open_or_create(path, blocks) -> Result<Self, AlignedFileError>;
    // Explicit engine selection: Auto = IOCP with fallback; SyncFallback = force AlignedFile.
    pub fn create_with_engine(path, blocks, engine: OverlappedEngine) -> Result<Self, AlignedFileError>;
    pub fn open_with_engine(path, engine: OverlappedEngine) -> Result<Self, AlignedFileError>;
    pub fn open_or_create_with_engine(path, blocks, engine: OverlappedEngine) -> Result<Self, AlignedFileError>;
    pub fn block_count(&self) -> u64;  pub fn byte_len(&self) -> u64;
    pub fn path(&self) -> &Path;       pub fn is_unbuffered(&self) -> bool;
    pub fn is_native_iocp(&self) -> bool;
    pub fn submit(&self, op: Operation, requests: Vec<OverlappedRequest>) -> OverlappedBatch;
}

pub struct OverlappedBatch { /* collected completions + pending IOCP state */ }
impl OverlappedBatch {
    pub fn len(&self) -> usize;         pub fn is_empty(&self) -> bool;
    pub fn operation(&self) -> Operation;
    pub fn remaining(&self) -> usize;   pub fn is_complete(&self) -> bool;
    pub fn completions(&self) -> &[OverlappedCompletion];
    pub fn poll(&mut self) -> bool;                  // non-blocking reap
    pub fn wait(&mut self) -> &[OverlappedCompletion]; // block until all done
    pub fn into_completions(self) -> Vec<OverlappedCompletion>;
    pub fn cancel(&mut self) -> &[OverlappedCompletion]; // CancelIoEx + drain
}
```

`OverlappedFile` also implements `BlockBackend` as a synchronous convenience
wrapper (`read_at` moves the buffer through the async engine and back without
copying; `write_at` clones because `submit` takes ownership). `OverlappedBatch`
completions are sorted by caller `index`; `bytes_transferred` is the OS value
and `status` is always `Success` or `IoError` (never `Pending`).

The wave-engine layer `crates/loki-io/src/overlapped_link.rs` adds
`OverlappedLink` plus `submit_overlapped_batch(es)` / `finish_overlapped_batch(es)`
with the **same** `IoBatch`/`IoStatus` semantics as `IoLink` (queue depth,
`wave_slots = max(depth - 1, 1)`, zero-count idle, `count > capacity` rejection,
single-block validation, invalid-request skipping, failure halts later waves of
that link, replay, multi-link calls, host-level `EngineError` validation).
Stage 1 moves the wave's buffers into one overlapped submission and returns;
stage 2 polls all active links, restores buffers/statuses and launches the next
wave. All `OverlappedFile` engines share one process-wide completion port; when
no wave is ready the scheduler blocks on that port (via any pending wave's
`pump_wait`, 1 ms bounded slices) and wakes on the first completion from *any*
link, then re-polls every link, so a slow link's wide wave cannot stall a fast
link's subsequent waves. No worker threads are spawned.

### Win32 API and safety invariants

FFI declarations (all in the private `ffi` module of `overlapped.rs`):
`CreateIoCompletionPort`, `GetQueuedCompletionStatus`, `CancelIoEx`,
`ReadFile`, `WriteFile`, with `OVERLAPPED` a `#[repr(C)]` struct of
`Internal: usize, InternalHigh: usize, Offset: u32, OffsetHigh: u32, hEvent: usize`
(compile-time asserted 32 bytes/align 8 on 64-bit, 20 bytes/align 4 on 32-bit;
`h_event` is always 0 because completions go through the completion port).
`ERROR_IO_PENDING` (997) and `ERROR_HANDLE_EOF` (38) are checked explicitly;
`GetLastError` is read via `std::io::Error::last_os_error()` immediately after a
failed FFI call.

Ownership and lifetime rules:

* **Stable `OVERLAPPED` and buffer memory.** Before submitting an operation,
  `submit` boxes an `OpState { overlapped: Overlapped, buffer: AlignedBuffer,
  index, requested, first_block, op }` (`overlapped` is the first field) and
  stores it in the engine's `Mutex<HashMap<usize, OpEntry>>` keyed by the
  address of `overlapped`, where `OpEntry { batch: Arc<IocpBatchState>, op_id:
  u64, state: Box<OpState> }` records the owning batch identity and a unique
  monotonic operation id outside the kernel-written `OpState`. The buffer is
  *moved* into the box; no safe reference to it exists while I/O is in flight.
  The entry stays in the map until its completion packet is dequeued, so the
  kernel never writes into freed memory. Raw buffer/overlapped pointers are
  only passed to the FFI call after the box is pinned in the map.
* **Address-reuse safety (same-batch and cross-batch).** The owning batch
  tracks pending operations in `unreaped: HashMap<overlapped_address, op_id>`
  (not a bare address set). Completion delivery, immediate-failure cleanup and
  cancellation remove only the exact `(address, op_id)` marker they own.
  Crucially, the marker is removed **under the owning batch's `inner` lock
  before the boxed `OpState` is dropped**: the lock stays held while the box is
  transformed/freed and the completion is pushed, so a concurrent `submit` of
  the same batch (which locks `inner` before inserting a new marker) cannot
  reuse and register the freed address until the old marker is gone. Even if an
  address is reused by another batch, the unique op id makes stale removals
  and stale cancellation candidates no-ops.
* **One completion per queued operation.** `ReadFile`/`WriteFile` either return
  `TRUE` (completed synchronously or queued) or `FALSE` with
  `ERROR_IO_PENDING`; in both cases, because the handle is associated with the
  completion port and `FILE_SKIP_COMPLETION_PORT_ON_SUCCESS` is not set, exactly
  one packet is queued. Any other failure queues no packet; the submitting
  thread removes the entry from the map, then (under the batch lock) removes
  its `(address, op_id)` marker, frees the box and appends an inline `IoError`
  completion. Zero-block buffers
  complete inline (`Success`, 0 bytes) after the range check; out-of-range
  ranges and transfers larger than `u32::MAX` bytes (the `ReadFile`/`WriteFile`
  length field is 32-bit) or a `first_block * 4096` offset overflow complete
  inline with `IoError`. File offsets themselves are full 64-bit
  `OVERLAPPED.Offset`/`OffsetHigh` pairs (unit-tested for offsets above 4 GiB);
  the same request validation is shared by the IOCP engine and the synchronous
  fallback.
* **Routing across concurrent batches and ABA safety.** All `OverlappedFile`
  engines associate their file handle with one process-wide completion port,
  using the engine id as the completion key. A `HashMap<usize, Weak<IocpEngine>>`
  registry resolves the key and is pruned on registration (`retain` of live
  weak refs) and on a lookup that finds a dropped engine (the stale entry is
  removed), so it stays bounded by live engines rather than growing forever.
  Unknown or stale completion keys resolve to `None` and are ignored. The
  op-map entry is removed and routed to its owning batch using the batch `Arc`
  stored in the `OpEntry` (not identity derived from the overlapped pointer).
  Any thread calling `poll`/`pump_wait`/`wait`/`cancel` pumps that port and can
  route completions for any batch/engine. Waiters re-check their own state
  after each packet and use a 1 ms GQCS timeout so a batch whose packets were
  reaped by another thread wakes up promptly. The engine state (`IocpEngine`:
  file handle, dedicated flush handle, op map) is held by `Arc` from both
  `OverlappedFile` and every pending batch, so dropping the file while a batch
  is in flight is safe; the global port handle lives for the process lifetime
  (one kernel handle).
* **Cancellation, Drop and address-reuse (ABA) protection.** `cancel` and
  `Drop` snapshot the batch's `(address, op_id)` unreaped markers, acquire the
  engine op-map lock and call `CancelIoEx(handle, ptr as *mut OVERLAPPED)` only
  when the op-map entry is still present **with the same unique `op_id` and an
  owning batch `Arc` pointer-equal to this batch** (`owned_pending_ptrs`). This
  closes both ABA variants: a stale marker at an address reused by another
  batch, and a stale marker at an address reused by a newer op of the *same*
  batch. The lock is held across the identity check and the `CancelIoEx` calls
  (no references into `OpState` are held while the kernel may write).
  Unit tests cover id-tagged marker removal and batch/op-id ownership filtering,
  a 4-thread mixed wait/cancel/drop stress test verifies wait-only batches never
  receive `ERROR_OPERATION_ABORTED` (995), and a 4-thread concurrent
  submit+poll stress test verifies no completion markers are lost under
  concurrent address reuse. Cancelled operations complete with
  `ERROR_OPERATION_ABORTED` (995, reported as `IoError { os_code: Some(995) }`);
  both already-completed and cancelled ops are drained until `unreaped` is
  empty before buffers/boxes are released, so Drop neither hangs nor frees
  memory the kernel may still touch. Cancel is per batch: dropping one batch
  does not cancel other batches (including other batches on the same
  `OverlappedFile` or address reuse).
* **Polling / partial completions.** `poll()` appends every newly reaped
  completion (including the batch's inline completions, which are moved into
  the handle at `submit`) into `completions()` even when it returns `false`, so
  `completions().len() + remaining() == len()` always holds; `wait`, `poll`
  returning `true` and `cancel` merge partials, sort by caller index and leave
  no duplicates. `remaining()` counts requests whose completion has not yet
  been collected into the handle.
* **EOF / short transfers.** A successful read/write with fewer bytes than
  requested is an error (`ERROR_HANDLE_EOF` 38 for a zero-byte/EOF read;
  descriptive short-read/short-write `IoError` otherwise), matching
  `AlignedFile`'s exact-read/exact-write contract. A GQCS/ReadFile/WriteFile
  failure surfaces its raw OS code in `os_code`. `flush()` calls
  `FlushFileBuffers` (`sync_all`) on a dedicated synchronous handle opened at
  engine construction, so it never reopens the path and continues to work after
  the container is renamed or unlinked (tested).
* **Fallback.** The file is opened via `OpenOptionsExt::custom_flags(FILE_FLAG_NO_BUFFERING |
  FILE_FLAG_OVERLAPPED)`. If completion-port creation/association or the
  dedicated flush handle fails (Windows), or on non-Windows targets,
  `OverlappedFile` falls back to the synchronous `AlignedFile` engine: `submit`
  executes requests inline (using the same shared validation, including the
  >`u32::MAX` transfer-length `IoError` where `usize` can represent it), the
  batch is already complete and `is_native_iocp()` is `false`.
  `OverlappedEngine::SyncFallback` forces this engine explicitly; it is
  **unbuffered only on Windows** (`AlignedFile` uses `FILE_FLAG_NO_BUFFERING`
  there) and buffered positional I/O on other platforms. An injected-factory
  unit test exercises the automatic fallback path. There is no separate error
  path for callers; statuses and buffers are identical.
* **Handle pool scope.** One `OverlappedFile` = one overlapped file handle +
  one dedicated flush handle, all associated with the process-wide completion
  port. There is no internal completion worker thread in this version
  (caller-poll mode, including the multi-link scheduler's shared-port wait);
  see Limitations.

### Verification of the IOCP backend

`crates/loki-io/tests/overlapped.rs` has 16 portable integration tests (branching
on `is_native_iocp()` where native/sync differ) and
`crates/loki-io/src/{overlapped,overlapped_link}.rs` add 9 library unit tests
(3 portable + 6 Windows-only): 74 unit/integration tests + 2 doctests total in
`loki-io` (up from 49 + 2 on the pre-native-io baseline):
* portable unit tests (3): shared `validate_request` (range / zero-block /
  `u32::MAX` transfer-length limit on 64-bit / offset overflow),
  `status_to_backend_result` OS-code mapping, and inline/sorted semantics of
  the forced `OverlappedEngine::SyncFallback` engine;
* Windows-only unit tests (6): 64-bit `OVERLAPPED` offset encoding above
  4 GiB; deterministic reused-address ownership filter plus id-tagged
  `unreaped` marker checks (stale id cannot remove/cancel a newer op at the
  same address); injected completion-port factory failure -> synchronous
  fallback; deterministic partial-poll test (`poll() == false` exposes inline
  completions while delayed kernel completions are pending, via the
  `cfg(test)` completion-delay hook); engine-registry pruning/stale-id lookup
  (create/drop 24 engines -> expired entries pruned on next registration,
  dropped-id lookup returns `None` and removes the entry, unknown keys are
  ignored); slow+fast two-link scheduler progress test (completion-delay hook
  holds slow packets without blocking the shared port; the test blocks on the
  fast engine's progress condvar, asserts the slow link is still pending after
  10 fast completions, then releases held completions early);
* integration tests: `poll()` partial-completion visibility with
  `completions().len() + remaining() == len()` through poll/wait/cancel (native
  path polls until complete and validates any `poll() == false` partial state;
  sync-fallback path asserts everything completed inline in sorted order);
  4-thread mixed wait/poll+cancel/drop stress (wait-only batches never see
  995); 4-thread × 12-round × 255-request concurrent submit+poll stress (no
  lost completions, all data verified); flush after rename and unlink; forced
  `OverlappedEngine::SyncFallback` for batches and `OverlappedLink`;
  `BlockBackend::read_at` EOF error mapping (kind `Io`, raw code 38);

* create/open/open_or_create metadata and validation, multi-block round-trip
  through `BlockBackend`, reopen via `AlignedFile`, sync↔async cross-checks,
  zero-block containers, overflow, misaligned/missing files;
* random multi-block round-trips (1–8 blocks per request) against `AlignedFile`
  in both directions;
* batch sizes 1/2/17/64/128/256, multi-block buffers, `poll`/`wait`/`cancel`
  stability, empty batch, zero-block buffers and sorted caller indices;
* 4-thread stress (6 rounds × 128 blocks × write+read = 1,536 ops per thread,
  6,144 total) with generation-tagged per-block verification and final
  `AlignedFile` check;
* cancellation/drop mid-flight (repeated 256-request batches, explicit cancel
  accepting only `Success` or `os_code == Some(995)`, dropping the file while a
  batch is alive, write batches), without hanging;
* bad ranges, overflow, out-of-range writes leaving buffers unchanged, and a
  container truncated behind the engine's back producing
  `ERROR_HANDLE_EOF` (38) / short-read errors while in-range blocks and the
  engine stay usable;
* `OverlappedLink` wave transitions, replay, busy/mismatch errors, zero/rejected
  counts, invalid requests, `queue_depth = 1`, multi-link calls, failure
  halting a link while another completes, and dropping a link mid-flight.

The existing `AlignedFile` error-87 test (`windows_no_buffering_flag_is_really_enforced_by_the_os`)
still passes unchanged, proving the same `FILE_FLAG_NO_BUFFERING` flag rejects
misaligned buffers/offsets/lengths; the new engine uses that flag on the
overlapped handle and only ever submits 4 KiB-aligned buffers/offsets/lengths.

## 2. Multi-block page I/O in `page_cache.rs`

Before this change the page-cache fetchers were:

* `BlockFileFetcher`: one synchronous multi-block `AlignedFile::read_at` per
  page (already one unbuffered read for `K` blocks, but no I/O concurrency);
* `BlockWaveFetcher`: windowed `IoLink`/`IoBatch` waves that split every page
  into `K` separate single-block 4 KiB requests (`K = 4` for 16 KiB pages,
  `K = 16` for 64 KiB pages), using worker threads and wave barriers.

The new `OverlappedPageFetcher` (re-exported from `loki_engine::page_cache`)
is constructed with the planned page-key sequence and `window_pages`:

```rust
OverlappedPageFetcher::open(path, page_bytes, &keys, window_pages)?
OverlappedPageFetcher::new(Arc<OverlappedFile>, page_bytes, &keys, window_pages)?
```

When the plan reaches a new window it builds one
`OverlappedRequest { index: local, first_block: key * K, buffer }` per page —
**one multi-block overlapped read per page** — submits the whole window in one
`OverlappedFile::submit(Operation::Read, ...)` call (on Windows all page reads
are in flight on the completion port at once, with no worker threads), waits
for all completions, verifies every per-page `IoStatus`, and keeps the aligned
page buffers for `PageFetcher::fetch` to copy into the caller's `dst`.
Buffers are reused across windows; errors name the failing page key, fail the
window, leave `windows_loaded` unchanged and are retryable/resettable.
`BlockFileFetcher` and `BlockWaveFetcher` are unchanged (existing behavior and
tests preserved).

Copy-cost note: `PageFetcher::fetch(&mut self, key, dst: &mut [u8])` fills an
ordinary byte slice (the pipeline chunk buffer) that is not guaranteed to be
4 KiB-aligned, so every disk fetcher copies out of its 4096-byte-aligned
`AlignedBuffer` into `dst`. `OverlappedPageFetcher` performs exactly one such
copy per page (in addition to the GPU upload's host-to-staging copy); no extra
intermediate page `Vec` is created on the fetch path (the benchmark's
`BlockWaveFetcher` reference also gathers single-block buffers once before
copying to `dst`). Avoiding this copy entirely would require the pipeline to
hand aligned buffers to `PageFetcher` and upload directly from them, which is
deferred; the copy is small relative to disk and GPU work at the page sizes
where the fetcher is fastest (see measurements).

Tests: `page_cache::tests::overlapped_page_fetcher_reads_multiblock_pages`
covers 4/8/16/64 KiB pages with scrambled plans, wrong order/length errors,
window boundaries/`windows_loaded`, exhaustion, `reset` replay, config
validation, native-IOCP flag, and a truncated-container read error/retry;
`overlapped_page_fetcher_later_window_failure_after_success` checks that a
first window succeeds, a later window fails after the container is truncated
without changing `windows_loaded`, retries keep failing, and `reset()` reloads
the intact first window; `overlapped_page_fetcher_forced_sync_fallback_mode`
runs the fetcher over `OverlappedEngine::SyncFallback` (`is_native_iocp() ==
false`, all planned pages/windows correct). The GPU pipeline test now also runs
`OverlappedPageFetcher` (prefetch and overlapped modes) for 4/16/64 KiB pages on
the RTX 4080 and checks bit-exact outputs.

## 3. CPU affinity in `par.rs`

`crates/loki-engine/src/par.rs` (the persistent low-latency pool used by
`forward.rs` and `cpu_moe.rs`) now optionally pins worker threads on Windows:

* Topology is discovered at pool initialization with
  `GetLogicalProcessorInformation(RelationProcessorCore, ...)` (minimal
  `kernel32` FFI; the classic API enumerates only the calling thread's
  processor group, up to 64 logical CPUs). Pool initialization first calls
  `GetActiveProcessorGroupCount` and disables affinity **fail-closed** whenever
  there is more than one active processor group (or the count is unavailable),
  so workers are never pinned from a partial single-group view on >64-logical-
  CPU systems. No core numbers are hardcoded.
* Pure assignment logic `assign_worker_cpus(cores, caller_cpu, workers)`:
  1. one logical CPU from each **non-caller physical core** (primary thread
     first),
  2. only if more workers are requested, the SMT siblings of those cores,
  3. the caller's physical core's other logical CPU last; the caller's current
     logical CPU is never assigned.
  On a 16-core/32-thread Ryzen 9 7950X the default 11 workers therefore land on
  11 distinct physical cores spread across both CCDs, leaving the caller's
  core free; `LOKI_THREADS=32` uses all other 31 logical CPUs without
  duplicates.
* Each worker calls `SetThreadAffinityMask(GetCurrentThread(), 1 << cpu)`
  inside its thread; failure or a non-Windows platform is a silent no-op.
  Thread priorities are not changed and the submitting thread is not pinned.
* `LOKI_THREAD_AFFINITY`: `0`/`off`/`false`/`no` disables; `1`/`on`/`true`/
  `yes`/`auto` enables; unset uses `DEFAULT_THREAD_AFFINITY = true` (auto).
  This default was chosen from the measurements below: dense CPU decode
  improved ~6% median and prefill ~5% median, synthetic MoE decode was neutral;
  set `LOKI_THREAD_AFFINITY=0` to opt out.

The unit tests cover env parsing, assignment on synthetic 16×2 topologies
(distinct cores, caller exclusion, SMT overflow, `None` caller, degenerate
topologies) and runtime topology consistency on Windows.

## 4. Measurements

Machine: Windows 11, Ryzen 9 7950X (16C/32T, dual CCD), 32 GiB-class desktop;
Gen5 Kingston FURY Renegade G5 2 TB (`C:`, PCIe 5.0 x4, system volume) and
Gen4 Crucial P3 Plus 1 TB (`E:`). All runs are release builds, single spot
runs unless noted; `C:` shares I/O with Windows, so treat small differences as
noise.

### 4.1 IOCP vs thread pool (`examples/iocp_bench.rs`)

`cargo run --release -p loki-io --example iocp_bench -- --path <container> [--workers N] [--requests N]`
creates a 64 MiB preallocated unbuffered container, prefills it, and drives the
same `IoBatch` waves through `IoLink` (`AlignedFile`, blocking workers) and
`OverlappedLink` (`OverlappedFile`, IOCP caller-poll) at queue depths
1/16/64/128/256. 32,768 requests per row (128 MiB of 4 KiB transfers; 16,384
on the Gen4 run). `cpu` is process CPU time (user+kernel, all threads) from
`GetProcessTimes` during the timed phase; `cpu%` is CPU time / wall time.

Gen5 `C:`, default `IoLink` worker cap 32 (actual workers `min(32, wave_slots)`):

| workload | depth | IoLink ops/s | IoLink CPU% | OverlappedLink ops/s | IOCP CPU% | Speedup vs IoLink |
|---|---:|---:|---:|---:|---:|---:|
| random 4 KiB read | 1 | 19,342 | 32% | 20,346 | 22% | 1.05x |
| | 16 | 146,441 | 419% | 114,855 | 55% | 0.78x |
| | 64 | 322,397 | 661% | 143,378 | 75% | 0.44x |
| | 128 | 392,303 | 449% | 139,574 | 87% | 0.36x |
| | 256 | **424,742** | 972% | 139,026 | 73% | 0.33x |
| sequential 4 KiB read | 1 | 39,974 | 51% | 44,507 | 51% | 1.11x |
| | 16 | 151,320 | 382% | 108,539 | 52% | 0.72x |
| | 64 | 336,779 | 562% | 140,959 | 60% | 0.42x |
| | 128 | 405,720 | 484% | 144,074 | 41% | 0.36x |
| | 256 | **459,628** | 614% | 142,313 | 88% | 0.31x |
| random 4 KiB write | 1 | 44,686 | 81% | 52,231 | 62% | 1.17x |
| | 16 | 209,839 | 650% | 100,760 | 77% | 0.48x |
| | 64 | 408,724 | 994% | 102,345 | 59% | 0.25x |
| | 128 | 501,949 | 1269% | 99,702 | 90% | 0.20x |
| | 256 | **576,721** | 1898% | 97,174 | 60% | 0.17x |
| sequential 4 KiB write | 1 | 45,817 | 76% | 51,593 | 59% | 1.13x |
| | 16 | 230,614 | 726% | 101,306 | 68% | 0.44x |
| | 64 | 415,787 | 1110% | 102,019 | 68% | 0.25x |
| | 128 | 508,513 | 582% | 99,575 | 71% | 0.20x |
| | 256 | **605,464** | 1877% | 97,066 | 65% | 0.16x |

Gen5 `C:` with `--workers 64` (IoLink worker cap 64; IOCP rows do not depend on
worker count):

| workload (depth 256) | IoLink 32w | IoLink 64w | OverlappedLink |
|---|---:|---:|---:|
| random 4 KiB read | 424,742 IOPS / 1,659 MiB/s | **599,423 / 2,342** | 136,844 / 535 MiB/s |
| sequential 4 KiB read | 459,628 / 1,795 | **673,895 / 2,632** | 138,243 / 540 |
| random 4 KiB write | 576,721 / 2,253 | 494,850 / 1,933 | 91,752 / 358 |
| sequential 4 KiB write | 605,464 / 2,365 | 440,528 / 1,721 | 92,015 / 359 (depth-128 row; IOCP flat ~92-97k) |

Gen4 `E:`, 32 workers, 16,384 requests per row (depth 256 rows):

| workload (depth 256) | IoLink 32w | OverlappedLink |
|---|---:|---:|
| random 4 KiB read | **315,122 IOPS / 1,231 MiB/s**, CPU 359 ms | 129,620 / 506 MiB/s, CPU 125 ms |
| sequential 4 KiB read | **212,336 / 829**, CPU 391 ms | 139,325 / 544, CPU 78 ms |
| random 4 KiB write | **664,833 / 2,597**, CPU 484 ms | 105,148 / 411, CPU 94 ms |
| sequential 4 KiB write | **690,324 / 2,697**, CPU 328 ms | 104,140 / 407, CPU 94 ms |

Honest interpretation:

* **4 KiB single-block I/O:** the thread pool wins raw IOPS at depth >= 16 on
  both drives (up to ~6x on writes on Gen5). The caller-poll IOCP engine issues
  every `ReadFile`/drains every `GetQueuedCompletionStatus` on the submitting
  thread, so it is syscall/CPU-bound at ~140k read / ~100k write IOPS (flat
  from depth 16 to 256), while 32-64 blocking workers issue syscalls in
  parallel. At depth 1 IOCP is slightly faster (lower latency: +5% random read,
  +11-17% writes) with modestly lower CPU (at most ~1.5x lower: 359-391 ms
  process CPU per row vs 422-594 ms for the thread pool). The large CPU ratios
  appear at high queue depth, where the thread pool keeps 3-19 cores busy
  (375-1,078 ms process CPU per row, ~15-35 us/op) and single-thread IOCP uses
  ~94-297 ms (~4-7 us/op; up to ~6x lower total process CPU on random writes,
  e.g. 1,078 ms vs 203 ms, and ~4.4x on random reads, 750 ms vs 172 ms); that
  lower per-op/high-QD CPU is the main benefit of the IOCP path alongside the
  multi-block page gains.
* **Practical consequence:** `IoLink` remains the right engine for high-QD
  small-block workloads (it is the existing inference/paged-KV path); the IOCP
  engine is used where it wins: fewer syscalls per byte (multi-block pages) and
  low CPU/thread footprint.

### 4.2 Multi-block page fetchers (`examples/page_cache_bench.rs`)

`cargo run --release -p loki-engine --example page_cache_bench` on the RTX 4080
+ Gen5 `C:` `%TEMP%` container. `compute_rounds = 2048`, 64 pool slots,
staging depth 4, `chunk_pages = 8`, `prefetch_depth = 8`, wave window 16
(`BlockWaveFetcher` depth 32; `OverlappedPageFetcher` window 16 = up to 16
in-flight multi-block page reads). Best of 2 reps per row; outputs verified
bit-exact against the CPU reference.

Host-only fetch reference (no GPU work):

| page bytes (container) | Memory | BlockFileFetcher (sync, 1 page/read) | BlockWaveFetcher (w=16, d=32, single-block waves) | OverlappedPageFetcher (w=16, 1 multi-block IOCP read/page) |
|---|---:|---:|---:|---:|
| 4 KiB (256 pages, 1 MiB) | 0.03 ms | 8.43 ms = 118.6 MB/s, 30,354 pages/s | **1.69 ms = 590.7 MB/s, 151,229 pages/s** | 2.34 ms = 427.7 MB/s, 109,486 pages/s |
| 16 KiB (256 pages, 4 MiB) | 0.14 ms | 15.83 ms = 252.7 MB/s, 16,172 pages/s | 6.11 ms = 655.2 MB/s, 41,931 pages/s | **2.95 ms = 1,357.5 MB/s, 86,877 pages/s** (2.07x wave) |
| 64 KiB (64 pages, 4 MiB) | 0.13 ms | 4.79 ms = 834.3 MB/s, 13,349 pages/s | 6.41 ms = 624.3 MB/s, 9,989 pages/s | **1.11 ms = 3,619.6 MB/s, 57,913 pages/s** (5.80x wave) |

Pipeline results via `PagePipeline` (all outputs match; full tables are printed
by the benchmark):

| page bytes | fetcher | serial ms | overlapped ms | prefetch ms |
|---|---|---:|---:|---:|
| 4 KiB | MemoryPageFetcher(0) | 7.60 | 5.61 | 7.42 |
| | BlockFileFetcher | 17.61 | 15.76 | 12.37 |
| | BlockWaveFetcher (w=16,d=32) | 12.23 | 8.41 | **7.47** |
| | OverlappedPageFetcher (w=16) | 11.87 | 10.79 | 9.20 |
| 16 KiB | MemoryPageFetcher(0) | 17.35 | 14.17 | 13.84 |
| | BlockFileFetcher | 51.60 | 38.96 | 18.50 |
| | BlockWaveFetcher (w=16,d=32) | 27.50 | 19.07 | 15.21 |
| | OverlappedPageFetcher (w=16) | 23.68 | 15.20 | **13.43** |
| 64 KiB | MemoryPageFetcher(0) | 16.43 | 9.81 | 10.10 |
| | BlockFileFetcher | 20.19 | 11.99 | 10.87 |
| | BlockWaveFetcher (w=16,d=32) | 22.88 | 16.91 | 11.74 |
| | OverlappedPageFetcher (w=16) | 13.06 | 9.55 | 10.29 |

Before/after summary: on master `8f69344` the only concurrent fetcher was
`BlockWaveFetcher`, which read every page as `K` single-block 4 KiB requests
(fetch-only 655 MB/s for 16 KiB pages; 624 MB/s for 64 KiB pages in our run;
historical same-drive run 897 MB/s for 16 KiB). With one multi-block IOCP read
per page, fetch-only reaches 1,358 MB/s (16 KiB) and 3,620 MB/s (64 KiB) —
~2x and ~5.8x the single-block wave path in the same run, and 5.4x / 4.3x
`BlockFileFetcher`. In the full pipeline the GPU staging/compute/readback floor
limits the gain at 16 KiB (13.43 ms prefetch vs 15.21 ms wave, near the
13.84 ms memory-fetcher floor) and it is already at the floor at 64 KiB
(10.29 ms vs 10.10 ms memory, 11.74 ms wave; serial 13.06 ms vs 22.88 ms
wave). At 4 KiB pages the single-thread syscall cost of IOCP makes it slower
than the 32-worker wave fetcher (fetch-only 428 vs 591 MB/s), consistent with
the 4 KiB IOCP results above. Run-to-run variance is significant (the
historical 4 KiB wave prefetch row was 5.62 ms vs 7.47 ms in this run with the
same unchanged fetcher code); compare rows within one run.

### 4.3 Paged KV disk container (`crates/loki-io/examples/paged_io_bench.rs`)

`KvContainer` (`crates/loki-engine/src/kv_page.rs`) selects its disk engine per page size and
`LOKI_KV_PAGE_IO`:

* `auto` (default): 4 KiB pages (`blocks_per_page == 1`) keep the previous single-block
  `IoLink`/`IoBatch` worker pipeline (`K = 1` single-block request per page through 32 workers,
  preserving the 4 KiB read/write path); pages of 2+ blocks use multi-block `OverlappedFile`
  (one `K`-block request per page; native Windows IOCP `FILE_FLAG_OVERLAPPED |
  FILE_FLAG_NO_BUFFERING`, synchronous `AlignedFile` fallback elsewhere or setup failure).
* explicit `iolink`, `iocp`/`overlapped`, or `sync`/`sync_fallback`/`sync-fallback`/`fallback`
  (`OverlappedEngine::SyncFallback`); invalid non-empty values fail container creation with a
  clear `invalid LOKI_KV_PAGE_IO value` error. `KvContainer::create_file_with_engine` takes the
  explicit `KvContainerEngine`; in-memory/fault tests use `BlockBackend::read_at`/`write_at`
  (multi-block) through `from_backend`.

The multi-block engine moves exact-page `AlignedBuffer`s from the manager's `EnsureScratch` into
`OverlappedRequest`s, submits all pages of a chunk (`max(1, 512 / K)` pages = 512 blocks = 2 MiB
of in-flight page data) in one `OverlappedFile::submit` call and waits; buffers are restored in
place on success and error (no bounce copy; missing or wrong-size completions are replaced with
fresh exact-page buffers and reported). `KvContainer` also reports the active engine in
`KvPagingStats.io_engine` (`"iolink"`, `"iocp"`, `"sync-multiblock"`; `"block"` test seam) via
`Engine::kv_paging_stats()` and `/props` `kv_paging.io_engine`. `LOKI_KEEP_KV_PAGES=1`, `.meta`
diagnostics, page bytes (multiples of 4096) and the `KvPageIo` host seam are unchanged.

`cargo run --release -p loki-io --example paged_io_bench -- --path <container> [--size-mib N]
[--reps N]` benchmarks random page order over a 128 MiB container on Gen5 `C:` and 64 MiB on
Gen4 `E:` (best of 2 reps; `IoLink4K` = old `K` single-block requests/page through 32-worker
`IoLink`; `Auto(policy)` = K==1 IoLink, K>=2 OverlappedIOCP; `SyncMultiBlock` =
`OverlappedFile` `SyncFallback`; `OverlappedIOCP` = multi-block overlapped submit moving page
buffers). The benchmark prints the observed `is_native_iocp`/fallback state and never hard-asserts
native IOCP (a synchronous fallback is a supported outcome):

| drive | page | op | IoLink4K MiB/s, pages/s | Auto(policy) | SyncMultiBlock | OverlappedIOCP |
|---|---:|---|---:|---:|---:|---:|
| Gen5 `C:` 128 MiB | 4 KiB | read | **970.0, 248,332** | 957.4, 245,085 | 78.8, 20,172 | 522.9, 133,860 |
| | 4 KiB | write | **1,223.5, 313,216** | 1,135.6, 290,715 | 192.7, 49,331 | 177.7, 45,483 |
| | 16 KiB | read | 943.4, 60,381 | **2,041.8, 130,678** | 302.6, 19,368 | 2,031.5, 130,014 |
| | 16 KiB | write | **1,236.1, 79,110** | 818.8, 52,405 | 750.8, 48,053 | 811.9, 51,961 |
| | 64 KiB | read | 1,049.8, 16,797 | **5,624.4, 89,991** | 961.2, 15,380 | 5,993.1, 95,889 |
| | 64 KiB | write | 1,355.7, 21,692 | **3,445.7, 55,132** | 2,618.8, 41,901 | 3,418.4, 54,694 |
| Gen4 `E:` 64 MiB | 4 KiB | read | **823.7, 210,871** | 796.0, 203,775 | 63.6, 16,293 | 538.9, 137,970 |
| | 4 KiB | write | **1,326.1, 339,489** | 1,190.5, 304,778 | 197.2, 50,473 | 192.4, 49,266 |
| | 16 KiB | read | 774.0, 49,535 | **1,935.7, 123,882** | 137.5, 8,801 | 1,877.8, 120,177 |
| | 16 KiB | write | **1,295.4, 82,907** | 655.6, 41,959 | 665.0, 42,562 | 661.4, 42,331 |
| | 64 KiB | read | 652.8, 10,445 | **2,936.0, 46,975** | 579.1, 9,265 | 2,959.2, 47,346 |
| | 64 KiB | write | 1,427.0, 22,832 | **3,432.9, 54,927** | 2,082.9, 33,327 | 3,554.5, 56,872 |

Honest interpretation: Auto restores the previous 32-worker `IoLink` behavior for 4 KiB pages
(the small IoLink4K vs Auto gap is run-to-run noise; Auto delegates to the same pipeline), fixing
the 1.8x read / 5.8x write 4 KiB regression of a multi-block-only default. For 16 KiB pages Auto
uses multi-block IOCP: reads win 2.2x (Gen5) / 2.5x (Gen4), but writes regress ~1.5-2.0x vs the
old worker pool (1,236 -> 819 MiB/s Gen5, 1,295 -> 656 MiB/s Gen4) - `LOKI_KV_PAGE_IO=iolink` is
the explicit recovery option for write-heavy 16 KiB workloads. 64 KiB reads/writes win 5.4x/2.5x
(Gen5) and 4.5x/2.4x (Gen4). `sync` is a portability/forced fallback and only beats the old path
at 64 KiB. Live paged-KV measurements (Qwen2.5-0.5B RTX 4080/Gen5: byte-identical outputs across
baseline/non-paged/resident/streamed/16 KiB/4 KiB/`sync_fallback`/`iolink`; streamed 64-token
bench 93.9 -> 119.8 tok/s median, 10.65 -> 8.35 ms/token; 6-slot eviction server outputs and
`kv_paging` counters identical; snapshot/restart parity; `/props` `io_engine` observed
`iolink`/`iocp`/`sync-multiblock`; invalid `LOKI_KV_PAGE_IO` rejected) are in
[`PAGED_KV.md`](PAGED_KV.md).

### 4.4 CPU affinity (`par.rs`)

Release `loki.exe bench` with `LOKI_THREAD_AFFINITY=0` vs `1`, alternating
pairs on the same machine/process build, default `LOKI_THREADS` (12 total =
caller + 11 workers):

* **Dense `qwen2.5-0.5b-instruct` Q4_K_M CPU** (`--max-tokens 64 --ctx-size 512 --runs 5`,
  default prompt, 3 alternating pairs = 15 runs per mode): decode median
  **84.68 tok/s off vs 89.71 tok/s on** (+5.9%; mean 84.52 vs 89.05; range
  78.39–88.98 vs 85.17–91.22). Pair averages off→on: 86.66→87.62, 82.35→89.81,
  84.54→89.73 (on faster in all 3 pairs).
* **Synthetic `qwen3moe` Q4_K fixture** (`loki-synth-moe-q4k-bench.gguf`,
  147-byte prompt, `--max-tokens 64 --ctx-size 256 --runs 5`, 4 alternating
  pairs = 20 runs per mode): decode median **2329.51 tok/s off vs 2318.73 tok/s
  on** (-0.5% median, means 2330.34 vs 2328.73: neutral/noise); prompt prefill
  median **47.96 ms off vs 45.63 ms on** (-4.9%; on faster in all 4 pairs).

The dense decode gain and prefill reduction are the reason affinity defaults to
auto/on; the synthetic MoE decode result is neutral and shows the pinning is
not harmful there. These are single-machine numbers: pinning is runtime
topology-discovered, fail-closed on multi-processor-group (>64 logical CPU)
systems and on any failure, and falls back to a no-op on non-Windows; use
`LOKI_THREAD_AFFINITY=0` on machines where pinning hurts.

Benchmark note: IOCP/page tables above were measured on the initial native-io
commit; the audit fixes route completions through the process-wide port and a
`Weak` engine registry lookup per completion. A sanity rerun of `iocp_bench`
with 4,096 requests/row on the same Gen5 drive measured QD256 OverlappedLink at
127-128k IOPS (reads) and 95k IOPS (writes), consistent with the tables within
run-to-run noise (a few percent).

## 5. Limitations and deferred work

* **No kernel driver, no GPU NVMe doorbells, no raw physical-drive access.**
  Everything operates on container files in a mounted filesystem.
* **IOCP caller-poll only.** `OverlappedFile` does not own completion worker
  threads; on 4 KiB single-block high-QD workloads it is CPU/syscall-bound
  (~140k/100k IOPS) and slower than the 32-worker `IoLink`. A completion-thread
  pool or parallel submitters could raise small-block IOCP throughput but was
  not needed for the multi-block page win and is left for future work.
* **One overlapped file handle (+ dedicated flush handle) per `OverlappedFile`.**
  All engines share one process-wide completion port (the port handle lives for
  the process lifetime); there is no handle-pool rotation within one engine.
* **CPU affinity is single processor group.** Classic
  `GetLogicalProcessorInformation`/`SetThreadAffinityMask` covers only the
  calling thread's processor group (up to 64 logical CPUs); pool initialization
  checks `GetActiveProcessorGroupCount` and disables affinity fail-closed when
  more than one active group exists (or the count is unknown). Thread priority
  is unchanged.
* **Page fetch copy remains.** `OverlappedPageFetcher` copies each completed
  aligned page buffer into the unaligned `PageFetcher::fetch` destination; an
  aligned-buffer pipeline API would avoid that copy but is not wired into the
  GPU staging ring.
* **Paged KV disk tier: Auto by page size.** `KvContainer` (`kv_page.rs`) uses the
  single-block `IoLink` pipeline for 4 KiB pages (`K == 1`) and multi-block
  `OverlappedFile` for 16/64 KiB pages (one overlapped `K`-block request per page,
  all pages of a batch submitted together, exact-page buffers moved/restored; 2 MiB
  max per batch; `KvPagingStats.io_engine` reports `iolink`/`iocp`/`sync-multiblock`).
  Remaining limits: 16 KiB container writes regress ~1.5-2.0x under caller-poll IOCP vs
  the old worker pool (force `LOKI_KV_PAGE_IO=iolink` to recover); 4 KiB pages stay on
  the old pipeline so the multi-block engine does not apply there; GPU upload/download
  remains host-mediated staging with no background prefetch thread overlapping disk I/O
  with GPU compute in the inference path; `page_cache`'s overlapped prefetch pipeline
  remains separate from inference; `LOKI_KV_PAGE_IO=sync`/`sync_fallback` or
  `OverlappedEngine::SyncFallback` forces the synchronous multi-block fallback.* **Single-run benchmark caveats.** `C:` is the Windows system volume; CPU
  time from `GetProcessTimes` has 15.6 ms tick granularity and occasional
  accounting noise in single runs; GPU benchmarks use the synthetic
  `PageTransform` consumer, not a real attention kernel.
* **Non-Windows** uses the synchronous `AlignedFile` fallback for
  `OverlappedFile`/`OverlappedPageFetcher` and no affinity (API and tests still
  compile and pass; no `io_uring` implementation).

## 6. Files

| File | Purpose |
|---|---|
| `crates/loki-io/src/overlapped.rs` | `OverlappedFile`, `OverlappedBatch`, `OverlappedEngine`, `OverlappedRequest/Completion`, minimal `kernel32` FFI, shared-port IOCP engine, synchronous fallback, unit tests |
| `crates/loki-io/src/overlapped_link.rs` | `OverlappedLink`, `submit/finish_overlapped_batch(es)` with `IoBatch` wave semantics, multi-link scheduler unit test |
| `crates/loki-io/src/lib.rs` | module declarations, re-exports, crate docs |
| `crates/loki-io/tests/overlapped.rs` | 16 IOCP / `OverlappedLink` integration tests |
| `crates/loki-io/examples/iocp_bench.rs` | thread-pool vs IOCP benchmark with process CPU time |
| `crates/loki-engine/src/page_cache.rs` | `OverlappedPageFetcher` (multi-block IOCP page reads), tests, 64 KiB GPU test case |
| `crates/loki-engine/src/kv_page.rs` | `KvContainer` with Auto-policy disk engines (`iolink` 4 KiB / multi-block `OverlappedFile` `iocp` or sync fallback, `LOKI_KV_PAGE_IO`, exact-page buffer move/restore, missing-completion replacement) + multi-block `BlockBackend` test seam; 29 `kv_page` tests |
| `crates/loki-io/examples/paged_io_bench.rs` | IoLink4K / Auto-policy / sync multi-block / overlapped IOCP container benchmark (4/16/64 KiB pages; prints observed IOCP/fallback state) |
| `crates/loki-engine/examples/page_cache_bench.rs` | 64 KiB suite, `OverlappedPageFetcher` reference/pipeline rows |
| `crates/loki-engine/src/par.rs` | runtime topology-discovered worker affinity (`LOKI_THREAD_AFFINITY`), tests |
| `crates/loki-io/README.md`, `README.md`, `docs/MFLASHKV_WINDOWS.md`, `docs/PAGED_KV.md`, `docs/PORTING.md` | documentation and test counts |
| `docs/NATIVE_IO.md` | this document |
