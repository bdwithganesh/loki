# `loki-io` — pure-Rust 4 KiB block I/O engine for Loki

`loki-io` is Loki's storage/I/O engine: aligned 4 KiB block I/O with **Windows
unbuffered positional I/O**, a **native Windows overlapped / IOCP async engine**
(`OverlappedFile`, `OverlappedBatch`, `OverlappedLink`), an **MFlashKV-style
two-stage batched wave pipeline** (`submit_batches` / `finish_batches`),
**per-request statuses**, **reusable batches** and **independent multi-link
scheduling**. It is written in pure Rust with **zero third-party dependencies**
(std only): `unsafe` is limited to the aligned allocator inside `AlignedBuffer`
and its `Send`/`Sync` markers, plus minimal documented `kernel32` FFI for the
overlapped I/O engine.

It is inspired by [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)
(MIT, C++/CUDA/Linux), but adapted to Windows software without C++/CUDA or
third-party crates. See the [mapping table](#mflashkv-mapping) and
[safety scope](#safety-scope-what-this-crate-is-and-is-not) for what carries
over and what deliberately does not, and [`../../docs/NATIVE_IO.md`](../../docs/NATIVE_IO.md)
for the IOCP engine design, Win32 ownership invariants and benchmarks.

## Safety scope: what this crate is and is not

* **It is:** host-issued, 4 KiB-aligned block I/O against a **container file**
  (for example `kvstore.bin` on NTFS/ReFS) or an in-memory backend. Buffers are
  4096-byte aligned [`AlignedBuffer`]s, transfers are whole 4 KiB blocks at
  4 KiB-aligned offsets, links batch requests in queue-depth-bounded waves, and
  every request has an explicit status. On Windows there are two container-file
  engines: synchronous `AlignedFile` (`FILE_FLAG_NO_BUFFERING`, positional
  `seek_read`/`seek_write` on a per-caller handle pool) and asynchronous
  `OverlappedFile` (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, one file
  handle plus a dedicated synchronous flush handle associated with a
  process-wide `CreateIoCompletionPort`, `ReadFile`/`WriteFile` with explicit
  64-bit `OVERLAPPED` offsets, `GetQueuedCompletionStatus`, `CancelIoEx`).
* **It is not:** GPU-initiated NVMe doorbells, a kernel-mode NVMe driver, raw
  physical-drive access (`\\.\PhysicalDriveN`), C++/CUDA, or any third-party
  dependency. A kernel driver and raw-device takeover are out of scope (they
  would bypass the filesystem, need administrator privileges and risk
  corrupting other data). The `BlockBackend` trait leaves room for such a
  backend if one ever exists.
* **GPU staging / LRU:** the GPU-side LRU directory and async staging/page-cache
  primitives live in a separate component that uses `loki-io` as its host-side
  block fetcher. `DeviceIoRequest` / `DeviceIoStatus` / `DeviceIoBatchHeader`
  are POD (`#[repr(C)]`, fixed-size) mirrors for future device-buffer uploads;
  the engine executes on the host (IOCP caller-poll or worker threads).
* **Consequence:** requests are issued by the CPU (native overlapped I/O or
  synchronous positional calls fanned out across threads), not by the GPU. That
  still delivers direct (uncached) aligned I/O, batched wave submission,
  per-request status arrays, replayable batches and multi-link concurrency — the
  practical pure-Rust equivalent of MFlashKV's storage layer.

## Quick start

```rust
use std::sync::Arc;
use loki_io::{
    finish_batch, submit_batch, AlignedBuffer, IoBatch, IoLink, IoStatus, MemoryBlocks, Operation,
};

let backend = Arc::new(MemoryBlocks::new(64));        // 64 zeroed 4 KiB blocks
let mut link = IoLink::new(backend, 0, 16).unwrap();  // first_block 0, depth 16

let mut batch = IoBatch::new(8);
for i in 0..2usize {
    let mut buf = AlignedBuffer::new_blocks(1);
    buf[..4].copy_from_slice(&(100 + i as u32).to_le_bytes());
    batch.set_request(i, i as u64, buf);
}
batch.set_count(2);

submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
assert!(batch.results()[..2].iter().all(IoStatus::is_pending)); // wave 0 in flight
finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
assert!(batch.results()[..2].iter().all(IoStatus::is_success));

// Replay the same batch as a read without reallocating.
for item in batch.items_mut().iter_mut().take(2) {
    item.buffer = AlignedBuffer::new_blocks(1);
}
submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
finish_batch(&mut link, &mut batch, Operation::Read).unwrap();
assert_eq!(&batch.items()[0].buffer[..4], &100u32.to_le_bytes());
```

File-backed with two independent links over disjoint halves of one container:

```rust
use std::sync::Arc;
use loki_io::{finish_batches, submit_batches, AlignedBuffer, AlignedFile, IoBatch, IoLink, Operation};

// 16 384 blocks = 64 MiB, preallocated; FILE_FLAG_NO_BUFFERING on Windows.
let file = Arc::new(AlignedFile::create("target/kvstore.bin", 16_384).unwrap());
let mut links = vec![
    IoLink::new(file.clone(), 0, 64).unwrap(),      // covers blocks 0..16_384 (local 0 = abs 0)
    IoLink::new(file.clone(), 8_192, 64).unwrap(),  // covers 8_192..16_384 (local 0 = abs 8_192)
];
let mut batches: Vec<IoBatch> = (0..2).map(|_| IoBatch::new(256)).collect();
for (l, batch) in batches.iter_mut().enumerate() {
    for (i, item) in batch.items_mut().iter_mut().enumerate() {
        *item = loki_io::IoRequest::new((l * 256 + i) as u64, AlignedBuffer::new_blocks(1));
    }
    batch.set_count(256);
}
submit_batches(&mut links, &mut batches, Operation::Write).unwrap();
// ... independent CPU/GPU work can run here while worker threads perform I/O ...
finish_batches(&mut links, &mut batches, Operation::Write).unwrap();
```

Single-link helpers `submit_batch(link, batch, op)` / `finish_batch(link, batch, op)`
are thin wrappers over `submit_batches(&mut [link], &mut [batch], op)` /
`finish_batches(...)`.

## Native Windows overlapped / IOCP engine

On Windows, `OverlappedFile` opens a container with
`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, associates the file handle
with a process-wide, lazily created `CreateIoCompletionPort` (engine id as
completion key) and wraps `ReadFile` / `WriteFile` (explicit 64-bit `OVERLAPPED`
offsets), `GetQueuedCompletionStatus` and `CancelIoEx` in a small safe API
(minimal `kernel32` FFI in `src/overlapped.rs`; no new dependencies):

```rust
use loki_io::{Operation, OverlappedFile, OverlappedLink, OverlappedRequest};

let file = OverlappedFile::open("kvstore.bin")?;
// Async batch: caller-indexed owned buffers, one or more blocks each.
let mut batch = file.submit(
    Operation::Read,
    vec![OverlappedRequest { index: 0, first_block: 0, buffer: loki_io::AlignedBuffer::new_blocks(4) }],
);
let completions = batch.wait(); // sorted by caller index; status + bytes_transferred + buffer
// Or drop `file` while `batch` is alive: the batch's Arc keeps the file handle,
// flush handle and op map alive (the process-wide completion port lives for the process).

// Wave-engine adapter with IoLink-identical IoBatch/IoStatus semantics (no worker threads):
let mut link = OverlappedLink::new(std::sync::Arc::new(OverlappedFile::open("kvstore.bin")?), 0, 64)?;
// submit_overlapped_batch(&mut link, &mut io_batch, Operation::Read)?;
// finish_overlapped_batch(&mut link, &mut io_batch, Operation::Read)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

* **Batch handle:** `submit` returns immediately after queuing every request
  (valid or inline error: out-of-range, transfer length > `u32::MAX` bytes,
  zero-block no-op; 64-bit file offsets are supported via
  `OVERLAPPED.Offset`/`OffsetHigh`). `poll()` reaps ready completions without
  blocking and exposes even partial completions via `completions()` when it
  returns `false` (`completions().len() + remaining() == len()` always holds);
  `wait()` blocks until all are done, `cancel()` calls `CancelIoEx` only for
  this batch's still-pending ops (verifying op-map ownership by both batch `Arc`
  identity and unique operation id against address-reuse ABA) and waits for
  `ERROR_OPERATION_ABORTED` (995) completions, `into_completions()` consumes the
  handle. `remaining()` / `is_complete()` / `completions()` expose status;
  `Drop` cancels and drains unfinished batches without hanging.
* **Safety invariants:** each in-flight request is a `Box<OpState>` whose
  first field is a `#[repr(C)]` Win32 `OVERLAPPED` layout (compile-time
  asserted 32 B/align 8 on 64-bit, 20 B/align 4 on 32-bit) stored in a map
  keyed by its address as an `OpEntry { batch, op_id, state }` until its GQCS
  completion is dequeued; the owned `AlignedBuffer` moves into the box, so no
  safe reference aliases kernel memory. Each op carries a monotonic `op_id`
  and the owning batch tracks pending ops as `address -> op_id`; a completion,
  immediate failure or cancellation removes only the exact `(address, op_id)`
  marker, and does so under the batch lock **before** freeing the box (so a
  reused heap address cannot collide with a stale removal or cancel a newer
  operation). Every queued op produces exactly one completion packet (`TRUE`
  and `ERROR_IO_PENDING` both queue; other immediate failures are reclaimed
  inline with no packet). All engines share one process-wide completion port;
  completion packets route by engine id (resolved through a weakly held engine
  registry that is pruned on registration/lookup — bounded, no unbounded
  growth) to the owning batch recorded in the map entry. Cancellation holds the
  op-map lock across the ownership check and `CancelIoEx`, so a concurrent
  reaper cannot free a box whose pointer is being cancelled and a reused address
  owned by another batch or newer op is never cancelled. Short reads/writes and
  `ERROR_HANDLE_EOF` (38) become `IoError`s; raw OS codes are preserved in
  `os_code`. `flush()` uses a dedicated synchronous handle opened with the
  engine, so it works after rename/unlink. See `src/overlapped.rs` module docs
  and [`../../docs/NATIVE_IO.md`](../../docs/NATIVE_IO.md) for the full
  argument.
* **Fallback:** non-Windows targets, a Windows completion-port setup/
  association failure or a failure to open the dedicated flush handle, or
  explicit `OverlappedEngine::SyncFallback`, use the synchronous `AlignedFile`
  engine (`submit` completes inline; `is_native_iocp()` reports which engine is
  active). `SyncFallback` is unbuffered on Windows and buffered positional
  elsewhere (`is_unbuffered()` reports which). The same request validation
  (including the `u32::MAX` transfer limit) runs on both paths. The API and
  statuses work on every platform.
* **`OverlappedLink`:** `submit_overlapped_batch(es)` /
  `finish_overlapped_batch(es)` mirror `submit_batches` / `finish_batches`
  semantics (wave size `max(depth - 1, 1)`, `Pending` → `Success`/`IoError`
  or `NotCompleted`, invalid-request skipping, failure halting, replay,
  multi-link calls, atomic `EngineError` validation), but each wave is one
  `OverlappedFile::submit` batch instead of worker jobs.
* **`BlockBackend`:** `OverlappedFile` implements `BlockBackend::read_at`
  (moves the buffer through the async engine without copying) and `write_at`
  (clones because `submit` takes ownership) as a synchronous convenience.
* **Measured** (`examples/iocp_bench.rs`, Gen5 `C:`, 32,768 requests/row,
  release): 4 KiB random/sequential read/write at depths 1/16/64/128/256.
  IOCP wins depth 1 (+5% random read, +11–17% writes) with modestly lower CPU
  (≤~1.5×; 359–391 ms vs 422–594 ms process CPU per row). At high queue depth
  the thread pool keeps 3–19 cores busy while single-thread IOCP uses
  ~4–7 µs/op vs ~15–35 µs/op (up to ~6× lower total process CPU, e.g. 1,078 ms
  vs 203 ms on random writes), but caller-poll IOCP is syscall-bound at ~140k
  read / ~100k write IOPS and does not scale with depth; `IoLink` at 32 workers
  reaches 425k–605k IOPS (599k–674k with 64 workers for reads). For multi-block
  pages the IOCP engine wins by 2.1× (16 KiB) / 5.8× (64 KiB) over single-block
  waves — see [`../../docs/NATIVE_IO.md`](../../docs/NATIVE_IO.md) for all
  tables and the `OverlappedPageFetcher` results.

## MFlashKV mapping

| MFlashKV concept | `loki-io` equivalent | Status / limitation |
|---|---|---|
| 4 KiB NVMe block requests | `BLOCK_SIZE = 4096`, one `IoRequest { block, buffer: AlignedBuffer }` per 4 KiB block | Full. Buffers are 4096-byte aligned and block-multiple length by construction. Backends also accept multi-block buffers for contiguous transfers (`read_at(first, &mut buf)`); the engine always issues one block per request. |
| Per-link queue pairs | `IoLink`: `Arc<dyn BlockBackend>` + `first_block` + `queue_depth` + own worker pool, id, block range and in-flight state; `OverlappedLink`: same fields/wave semantics over `Arc<OverlappedFile>` (no threads) | Adapted: `IoLink` worker threads issue synchronous positional OS calls (Windows `seek_read`/`seek_write`, `FILE_FLAG_NO_BUFFERING`) on per-caller pooled handles; `OverlappedLink` queues each wave as one IOCP overlapped batch (Windows `FILE_FLAG_OVERLAPPED`, depth up to any number of queued requests). Independent links run concurrently and are scheduled independently. |
| Two-stage `submit_batches` / `finish_batches` | `submit_batches(links, batches, op)` / `finish_batches(links, batches, op)` | Full: stage 1 launches each link's first wave (up to `max(depth - 1, 1)` valid requests) and returns immediately with `Pending` statuses; stage 2 waits per wave, records final statuses, and launches remaining waves, interleaving links. |
| Device-side batch `count` | `IoBatch::count` (`set_count(u32)`), independent of `capacity` | Full: `count == 0` leaves the link idle; `count > capacity` rejects the batch without I/O (`results[0..capacity]` = `NotCompleted`). |
| Per-request statuses | `IoBatch::results(): &[IoStatus]` with `Pending`, `Success`, `NotCompleted`, `IoError { os_code, message }` | Full, plus the human-readable OS message. |
| Wave failure semantics | An `IoError` in a wave halts later waves of that link; earlier waves keep results, later waves stay `NotCompleted`; other links continue | Full. Invalid blocks/buffers are skipped individually (never submitted, `NotCompleted`) without halting later waves. |
| Replay without reallocation | Mutate `items_mut()[i].block` / buffers, `set_count(n)`, submit/finish again on the same `IoLink` and `IoBatch` | Full. CUDA-graph replay becomes repeated host-side submit/finish calls; no per-round allocation of batch/status storage. |
| Device-memory request/status arrays | `DeviceIoRequest` (24 B), `DeviceIoStatus` (16 B), `DeviceIoBatchHeader` (16 B), `#[repr(C)]` | POD mirrors ready for future GPU upload; not consumed by the host engine. |
| GPU-initiated NVMe doorbells / kernel module / raw device | — | **Out of scope** (user-mode Win32 APIs only; no kernel driver; container file only). |
| GPU page-cache + paged-KV integration | `loki-engine::page_cache::{BlockFileFetcher, BlockWaveFetcher, OverlappedPageFetcher}` and `loki-engine::kv_page::KvContainer` | Wired: `BlockFileFetcher` reads a page (1..N contiguous blocks) in one `read_at`; `BlockWaveFetcher` batches pages through `IoLink`/`IoBatch` submit/finish waves as single-block requests; `OverlappedPageFetcher` wraps an `OverlappedFile` and submits one multi-block overlapped read per page per window (no worker threads), checking per-page `IoStatus`; all feed `PagePipeline::overlapped_prefetch`. Containers store page `key` in blocks `key*K .. key*K+K` (`K = page_bytes / 4096`). `KvContainer` (paged KV disk tier) selects `LOKI_KV_PAGE_IO=auto` by page size: 4 KiB pages use the single-block `IoLink`/`IoBatch` worker pipeline, 16/64 KiB pages use one `K`-block `OverlappedFile` request per page (all pages of a batch in one `submit`, aligned buffers moved/restored, missing/wrong-size completions replaced; explicit `iolink`/`iocp`/`overlapped`/`sync`/`sync_fallback`; `io_engine` in `/props`); `examples/paged_io_bench.rs` compares `IoLink4K`/`Auto`/sync/overlapped multi-block for 4/16/64 KiB pages (Auto restores 4 KiB read/write; 16 KiB write ~1.5x slower, force `iolink`; 64 KiB reads/writes win). See [`../../docs/MFLASHKV_WINDOWS.md`](../../docs/MFLASHKV_WINDOWS.md), [`../../docs/PAGED_KV.md`](../../docs/PAGED_KV.md) and [`../../docs/NATIVE_IO.md`](../../docs/NATIVE_IO.md) for architecture and RTX 4080/Gen5 numbers. |

## Batch and wave semantics

`IoBatch` has a fixed `capacity`: `capacity` request slots (`IoRequest { block,
buffer }`), `capacity` status slots, an active `count: u32`, and a hidden
in-flight tag. A fresh batch has every slot at block 0 with an
`AlignedBuffer::empty()` buffer and every status `NotCompleted`.

`submit_batches(links: &mut [IoLink], batches: &mut [IoBatch], op)` pairs
`links[i]` with `batches[i]` and validates every pair before mutating anything
(so host-level errors are atomic):

| Batch state at submit | Effect |
|---|---|
| `count == 0` | Link stays idle. No requests, **statuses and buffers untouched**, batch not in flight. |
| `count > capacity` | Batch rejected. No requests. `results[0..capacity]` set to `NotCompleted`; buffers untouched; not in flight. |
| `0 < count <= capacity` | `results[0..capacity]` reset to `NotCompleted`; first wave of up to `wave_slots = max(queue_depth - 1, 1)` valid requests launched on the link's worker pool, their slots marked `Pending`. Returns immediately. |

Within a wave, requests are taken by scanning `items[next..count]` in index
order. A request is **valid** iff its buffer holds exactly one block
(`buffer.blocks() == 1`) and `block < link.block_count()` (where
`block_count() = backend.block_count().saturating_sub(first_block)`). Valid
requests are moved from the batch slot into worker jobs; invalid requests are
skipped, keep `NotCompleted`, keep their buffer, and do not consume a wave slot.
Request block `b` maps to absolute backend block `first_block + b`.

**In-flight ownership:** while a request is in flight its buffer has been moved
out of the batch into the worker job, so `items[i].buffer` is an empty
`AlignedBuffer` (`blocks() == 0`). This is what makes the async two-call API
sound in safe Rust: no `&`/`&mut` reference to a buffer exists while a worker
reads or writes it. `finish_batches` moves each buffer back into its slot. Do
not modify a batch between its `submit` and `finish` calls (doing so is memory
safe but discards whatever you put into an in-flight slot).

`finish_batches(links: &mut [IoLink], batches: &mut [IoBatch], op)` validates
the pairing first, then for every in-flight link repeatedly:

1. waits for completions of the current wave, restores each buffer into its
   slot and writes the final status (`Success` or `IoError { os_code, message }`);
2. if any request of the wave ended in `IoError`, stops this link: later waves
   are never submitted and stay `NotCompleted`;
3. otherwise launches the next wave (`wave_slots` valid requests) and repeats
   until no active request remains. Requests skipped as invalid stay
   `NotCompleted`.

Links in one `finish_batches` call make progress independently: waiting for
one link's wave never prevents another link from launching its next wave, and
all worker pools run concurrently. Idle link/batch pairs (zero count, rejected
count, never submitted, or already finished) are no-ops, so calling `finish`
on idle pairs is always safe.

Host-level misuse returns `EngineError` **before anything is launched or
awaited**, leaving links and batches unmodified:

* `LengthMismatch { links, batches }` — slice lengths differ;
* `LinkBusy { index }` / `BatchBusy { index }` — `submit` while a link/batch is
  still in flight;
* `FlightMismatch { index, reason }` — `finish` with the wrong operation
  (`OperationMismatch`), a batch/link that does not match the submitted flight
  (`WrongBatchOrLink`), or only one side in flight
  (`LinkInFlightBatchIdle` / `BatchInFlightLinkIdle`).

Other details:

* **Write buffers** are returned intact after a successful write (safer than
  "consumes the caller buffer": the buffer is moved out during flight and moved
  back on completion).
* **Read data** is valid only when the status is `Success`; after `IoError`
  buffer contents are unspecified. The buffer is still restored into its slot.
* **Backend panics** inside a worker are caught (`catch_unwind`) and reported as
  `IoError { os_code: None, message: "backend panicked during ...: ..." }`; the
  worker survives. (In builds with `panic = "abort"` the process aborts instead,
  as everywhere else.)
* **Dropping an `IoLink`** shuts down its worker pool: queued jobs are drained,
  in-flight backend calls are allowed to finish (a blocking OS call cannot be
  cancelled), and threads are joined. Dropping a link mid-flight abandons the
  launched wave's buffers and results; the batch keeps its in-flight tag and
  should be dropped. Dropping an idle link is immediate.
* **`queue_depth`**: a link with `queue_depth = d >= 2` allows `d - 1` requests
  in flight per wave (one slot reserved, mirroring MFlashKV's depth−1 usable
  window); `queue_depth = 1` runs one request per wave. Worker threads per link
  are `min(max_workers, wave_slots)` — by default `max_workers = 32`
  (`DEFAULT_MAX_WORKERS`), configurable with `IoLink::with_workers`.

## Alignment and Windows unbuffered I/O

`AlignedBuffer` allocates with `std::alloc::alloc_zeroed` at a 4096-byte
alignment and a length of `blocks * 4096`; all access goes through slices or
safe methods (`Deref`, `AsRef`, `block()`, `fill()`, ...). `AlignedBuffer::empty()`
owns no allocation and still has a non-null, 4096-aligned dangling pointer.
`AlignedBuffer` is `Send + Sync`, `Clone`, `PartialEq`/`Eq` and `Debug`.

On Windows, `AlignedFile` opens its container file with
`OpenOptionsExt::custom_flags(FILE_FLAG_NO_BUFFERING)` (`0x2000_0000`) and uses
`std::os::windows::fs::FileExt::{seek_read, seek_write}`. Unbuffered I/O
requires:

* file offset multiple of the volume sector size → `first_block * 4096`;
* transfer length multiple of the sector size → `blocks() * 4096`;
* buffer address aligned to the sector size → 4096-byte aligned allocation.

4096 is a multiple of both common sector sizes (512e and 4Kn), so every
operation satisfies the requirements on any local NTFS/ReFS volume. The
container is preallocated with `File::set_len(blocks * 4096)` at creation, so
every block is below EOF and no unbuffered write has to extend the file.
(Reading a freshly preallocated, never-written region returns zeros; NTFS
serves those from its valid-data-length zero-fill path without touching the
disk, which is why benchmarks prefill data before timing reads.)

**Per-caller handle pool.** The Windows I/O manager serialises synchronous I/O
that goes through a single synchronous file object, so one shared handle caps a
link at roughly one outstanding request regardless of its queue depth. On
Windows, `AlignedFile` therefore keeps a pool of extra handles opened lazily
with the same flags: each concurrent `read_at`/`write_at` call checks out its
own handle for the duration of the positional call and returns it afterwards
(a single-threaded caller reuses one pooled handle). The original handle stays
open for `flush()` and as a fallback if opening another handle fails. The pool
grows only to the peak number of concurrent calls (e.g. the sum of workers of
links sharing the file) and is released on drop. Without this pool, the
benchmark's random 4 KiB read rate was flat at ~15k IOPS for every depth from 1
to 256; with it, throughput scales with queue depth (see below).

Filesystem caveats: `FILE_FLAG_NO_BUFFERING` is honoured by local NTFS/ReFS
volumes; network filesystems, some virtual/encrypted filter drivers and
compressed/sparse files may ignore or reject unbuffered I/O. Failures surface
as structured errors (`BackendError` / `IoStatus::IoError` with the raw OS code,
usually 87 `ERROR_INVALID_PARAMETER`). `AlignedFile::create`/`open`/`open_or_create`
also validate that the file length is an exact multiple of 4096
(`InvalidSize` / `SizeMismatch`).

Other platforms: on Unix the file is opened normally and accessed with
`FileExt::{read_at, write_at}` (page cache; `O_DIRECT` would require
`libc`/FFI, which this crate avoids). On all other targets a `Mutex<File>` with
seek/read/write is used.

## Backends

`BlockBackend` is a `Send + Sync` trait with `&self` methods:

```rust
pub trait BlockBackend: Send + Sync {
    fn block_count(&self) -> u64;
    fn backend_type(&self) -> BackendType;
    fn read_at(&self, first_block: u64, buf: &mut AlignedBuffer) -> BackendResult;
    fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult;
    // provided defaults:
    fn read_blocks(&self, first_block: u64, bufs: &mut [&mut AlignedBuffer]) -> Vec<BackendResult>;
    fn write_blocks(&self, first_block: u64, bufs: &[&AlignedBuffer]) -> Vec<BackendResult>;
    fn flush(&self) -> BackendResult;
    fn describe(&self) -> String;
}
```

* `read_at` / `write_at` transfer `buf.blocks()` consecutive blocks starting at
  `first_block`; out-of-range ranges must return `BackendError` with
  `BackendErrorKind::OutOfBounds` without touching buffer or store; a zero-block
  buffer is a no-op after the bounds check. `check_block_range` is exported for
  custom backends.
* `read_blocks` / `write_blocks` are consecutive single-block batch helpers
  (overridable for scatter/gather or native batch backends).
* `BackendError { kind, os_code: Option<i32>, message }` preserves raw OS codes
  (`std::io::Error::raw_os_error`) and is converted directly into
  `IoStatus::IoError`.

Shipped backends:

* **`AlignedFile`** — preallocated container file; Windows unbuffered positional
  I/O with per-caller handle pooling; `create`, `open`, `open_or_create`,
  `block_count`, `byte_len`, `path`, `is_unbuffered`, `pooled_handles`.
  Writes bypass the OS cache; `flush()` (`sync_all` on the primary and pooled
  handles) is an explicit durability barrier and is not called automatically by
  `finish_batches`.
* **`MemoryBlocks`** — fixed array of 4 KiB blocks, each guarded by its own
  `RwLock`, for tests, simulated storage and small caches. Concurrent reads and
  disjoint writes proceed in parallel and reads never observe torn blocks.

## Benchmarks

Measured with `examples/bench.rs` on Windows 11, Ryzen 9 7950X, Rust 1.100.1
release build (`opt-level = 3`, thin LTO), container
`E:\loki-wt-io\target\io_bench.bin` on a 1 TB `CT1000P3PSSD8` NVMe SSD (NTFS),
64 MiB file prefilled with real data using unbuffered writes, per config
32 768 requests (128 MiB of 4 KiB transfers; 128 MiB sequential = two passes
over the file). Spot measurements — the drive is DRAM-less QLC, and run-to-run
variance from drive state and background load is normal.

```text
cargo run --release -p loki-io --example bench
```

| workload | backend / config | depth | workers | elapsed ms | ops/s | MiB/s | µs/op |
|---|---|---:|---:|---:|---:|---:|---:|
| unbuffered random 4 KiB read | `AlignedFile` | 1 | 1 | 2265.3 | 14 465 | 56.5 | 69.13 |
| unbuffered random 4 KiB read | `AlignedFile` | 16 | 15 | 292.0 | 112 221 | 438.4 | 8.91 |
| unbuffered random 4 KiB read | `AlignedFile` | 64 | 32 | 134.4 | 243 755 | 952.2 | 4.10 |
| unbuffered random 4 KiB read | `AlignedFile` | 256 | 32 | 100.6 | 325 797 | 1 272.6 | 3.07 |
| unbuffered sequential 4 KiB read (128 MiB) | `AlignedFile` | 1 | 1 | 1748.0 | 18 746 | 73.2 | 53.34 |
| unbuffered sequential 4 KiB read (128 MiB) | `AlignedFile` | 16 | 15 | 409.3 | 80 049 | 312.7 | 12.49 |
| unbuffered sequential 4 KiB read (128 MiB) | `AlignedFile` | 64 | 32 | 196.4 | 166 849 | 651.8 | 5.99 |
| unbuffered sequential 4 KiB read (128 MiB) | `AlignedFile` | 256 | 32 | 158.8 | 206 315 | 805.9 | 4.85 |
| unbuffered random 4 KiB write | `AlignedFile` | 1 | 1 | 822.1 | 39 861 | 155.7 | 25.09 |
| unbuffered random 4 KiB write | `AlignedFile` | 16 | 15 | 152.0 | 215 571 | 842.1 | 4.64 |
| unbuffered random 4 KiB write | `AlignedFile` | 64 | 32 | 72.2 | 453 818 | 1 772.7 | 2.20 |
| unbuffered random 4 KiB write | `AlignedFile` | 256 | 32 | 48.8 | 671 944 | 2 624.8 | 1.49 |
| unbuffered sequential 4 KiB write (128 MiB) | `AlignedFile` | 1 | 1 | 815.9 | 40 163 | 156.9 | 24.90 |
| unbuffered sequential 4 KiB write (128 MiB) | `AlignedFile` | 16 | 15 | 146.3 | 223 947 | 874.8 | 4.47 |
| unbuffered sequential 4 KiB write (128 MiB) | `AlignedFile` | 64 | 32 | 74.2 | 441 846 | 1 726.0 | 2.26 |
| unbuffered sequential 4 KiB write (128 MiB) | `AlignedFile` | 256 | 32 | 52.0 | 630 469 | 2 462.8 | 1.59 |
| buffered random 4 KiB read (OS cache warm) | `std::fs::File`, 1 thread | – | 1 | 117.7 | 278 366 | 1 087.4 | 3.59 |
| buffered sequential 64 KiB read (cache warm) | `std::fs::File`, 1 thread | – | 1 | 31.8 | 64 316 | 4 019.7 | 15.55 |
| buffered random 4 KiB write (cache, no fsync) | `std::fs::File`, 1 thread | – | 1 | 120.7 | 271 580 | 1 060.9 | 3.68 |
| buffered sequential 64 KiB write (cache, no fsync) | `std::fs::File`, 1 thread | – | 1 | 30.9 | 66 221 | 4 138.8 | 15.10 |
| memory random 4 KiB read (pipeline ceiling) | `MemoryBlocks` | 64 | 32 | 21.5 | 1 520 874 | 5 940.9 | 0.66 |
| memory random 4 KiB write (pipeline ceiling) | `MemoryBlocks` | 64 | 32 | 24.0 | 1 366 426 | 5 337.6 | 0.73 |

The same run's 64 MiB prefill (sequential single-thread unbuffered 4 KiB writes)
took 400.0 ms = 160.0 MiB/s, consistent with the depth-1 sequential write row.
With `--workers 64` (separate run) depth 256 reached ~434k random-read IOPS,
~399k sequential-read IOPS and ~803k random-write IOPS (~778k sequential);
`DEFAULT_MAX_WORKERS = 32` is the balanced default.

### Kingston FURY Renegade G5 2 TB follow-up (`C:`, PCIe 5.0 x4)

Same `examples/bench.rs` run on this machine's 2 TB Gen5 drive
(`KINGSTON SFYR2S2T0`, link 5.0 x4) — full tables in
[`docs/STORAGE_KINGSTON_GEN5.md`](../../docs/STORAGE_KINGSTON_GEN5.md):

| workload (64 MiB container, 32 768 reqs) | Gen4 `CT1000P3PSSD8` 32w | Gen5 32w | Gen5 `--workers 64` |
|---|---:|---:|---:|
| unbuffered random 4 KiB read, depth 256 | 341k IOPS / 1 333 MiB/s | **472k / 1 844** | **636k / 2 486** |
| unbuffered sequential 4 KiB read, depth 256 | 210k / 822 | **480k / 1 875** | **650k / 2 540** |
| unbuffered random 4 KiB write, depth 256 | **701k / 2 738** | 611k / 2 385 | 575k / 2 246 |
| unbuffered sequential 4 KiB write, depth 256 | 667k / 2 606 | 599k / 2 341 | 541k / 2 113 |

A separate 1 GiB large-block `AlignedFile` sequential harness (multi-block
`read_at`/`write_at`) measured **7.8 GiB/s read single-thread / 13.7 GiB/s
read with 4 threads** and **8.1–9.6 GiB/s write** on the Gen5 drive (1–4 MiB
blocks) versus 2.8–4.8 GiB/s read / 2.4–3.9 GiB/s write on the Gen4 drive.
Single-run spot measurements; `C:` is the system volume and `E:` is DRAM-less
QLC, so treat small differences and write ordering as noise. The 4 KiB engine
remains synchronous host-worker I/O and only benefits from Gen5 fully with
large multi-block transfers or high queue depth.

How to read these numbers:

* **Unbuffered rows bypass the OS page cache**, so they hit the device on every
  request; the `us/op` column is average wall time per request including wave
  barriers and host submit/finish overhead. Throughput rises with queue depth
  (more worker threads issuing overlapping synchronous calls through the handle
  pool); `depth = 16` uses only 15 workers, `depth = 64/256` use 32 by default.
* **Buffered rows** are the single-threaded cache fast path of a normally
  opened `std::fs::File` (OS page cache warm for reads; writes absorbed by the
  page cache without `fsync`). They are shown for context, not as device
  throughput; the unbuffered engine overtakes cached random 4 KiB reads/writes
  from depth 64 upward while remaining durable-path I/O.
* **`MemoryBlocks` rows** show the engine's own overhead ceiling (~0.7 µs per
  request at depth 64, i.e. ~1.4–1.5 M requests/s), dominated by wave
  synchronization and host bookkeeping rather than I/O.
* Without the per-caller handle pool, a single synchronous handle serialised
  all device I/O: random 4 KiB reads stayed at ~15k IOPS and writes at ~40k
  IOPS for every depth from 1 to 256. That observation drove the handle-pool
  design in `AlignedFile`.

## Tests

```text
cargo test -p loki-io
```

76 tests (9 library unit tests plus 65 integration tests plus 2 doctests):
all 65 integration tests and 3 of the 9 library unit tests are portable; the
other 6 library unit tests (64-bit offset encoding, cancel-ownership/op-id
filter, injected completion-port factory failure, polling partials with the
completion-delay hook, engine-registry pruning and the slow+fast scheduler
progress test) are Windows-only `#[cfg(windows)]` (the overlapped integration
tests branch on `is_native_iocp()` and pass on the synchronous fallback
elsewhere):

* `tests/buffer.rs` (11): alignment/length/zero-init invariants, empty buffer,
  deref/AsRef/block views, clone/eq/debug, fallible overflow handling, 8 MiB
  buffer end-to-end, allocation/drop stress, concurrent allocate/free, `Send + Sync`.
* `tests/memory_backend.rs` (9): zero init, single/multi-block round-trips,
  `read_blocks`/`write_blocks` helpers, out-of-bounds errors leaving buffer and
  store untouched, zero-block no-ops, range-check helper, torn-read stress with
  concurrent writers/readers, trait-object usage across threads.
* `tests/file_backend.rs` (8): create/preallocate/exact size/round-trip,
  multi-block transfers, reopen/persistence, misaligned-size rejection,
  `create`/`open`/`open_or_create` error paths, out-of-bounds errors, OS error
  codes (`ERROR_PATH_NOT_FOUND` = 3), concurrent positional reads/writes with
  owner/generation verification, and a Windows test that directly checks the
  OS rejects misaligned unbuffered buffers/offsets/lengths with
  `ERROR_INVALID_PARAMETER` (87) on the same flag, proving `FILE_FLAG_NO_BUFFERING`
  is really enforced and not silently ignored.
* `tests/engine.rs` (17): write/read round-trips, `first_block` offsets and
  boundary blocks, deterministic `Pending` → final transitions with a gated
  backend (7 concurrent in-flight calls, empty placeholders in batch slots),
  zero-count idle with untouched statuses, `count > capacity` rejection and
  recovery, invalid blocks/buffers skipped without consuming wave slots or
  stopping later waves, wave failure in first/middle/last waves (single and
  middle-wave fault injection preserving earlier waves), multi-link
  independence in one `finish_batches` call, replay of batches and links with
  varying counts/blocks/buffers and pointer-stable item storage, atomic
  host-level validation errors, backend panic → `IoError` with a surviving
  worker pool, drop mid-flight joining gated workers, dropping a batch
  mid-flight orphaning its link, link construction/depth edge cases
  (`queue_depth = 1` serial waves), a 4-thread × 250-round stress test over
  1 024 blocks with generation/owner tags, and an `AlignedFile` integration
  test with 2 links, 3 random write rounds and full read-back.
* `tests/device.rs` (4): POD layout sizes/alignments and conversions for
  requests, statuses and batch headers.
* Library unit tests (9: 3 portable + 6 Windows-only, `src/overlapped.rs` /
  `src/overlapped_link.rs`):
  portable: shared request validation (range, zero-block, `u32::MAX`
  transfer-length limit on 64-bit, `first_block * 4096` overflow),
  `status_to_backend_result` OS-code mapping, and inline/sorted semantics of
  the forced `OverlappedEngine::SyncFallback` engine;
  Windows-only: 64-bit `OVERLAPPED` offset encoding above 4 GiB, deterministic
  reused-address ABA filter + id-tagged `unreaped` bookkeeping checks,
  injected completion-port factory failure falling back to the synchronous
  engine, deterministic partial-poll test (`poll() == false` exposes inline
  completions while delayed kernel completions are pending, using the
  `cfg(test)` completion-delay hook), engine-registry pruning/stale-id lookup
  (create/drop 24 engines, no expired entries remain, dropped id lookup
  returns `None` and removes the entry), and the slow+fast two-link scheduler
  progress test (completion-delay hook holds slow packets without blocking the
  shared port; the test blocks on the fast engine's progress condvar and then
  releases the slow completions early).
* `tests/overlapped.rs` (16): `OverlappedFile` create/open/open_or_create
  metadata and validation (misaligned size, missing file, overflow,
  already-exists, size mismatch), multi-block round-trips through
  `BlockBackend` and cross-checks against `AlignedFile` in both directions,
  random multi-block batches (1–8 blocks/request), batch sizes
  1/2/17/64/128/256 with `poll`/`wait`/`cancel` stability, zero-request and
  zero-block requests, a 4-thread × 1,536-op stress test (6,144 total ops,
  generation-tagged verification), cancel/drop cleanup (repeated 256-request
  batches dropped mid-flight, explicit cancel accepting `Success` or
  `ERROR_OPERATION_ABORTED` 995, dropping the file while a batch is live,
  write batches), out-of-range/overflow errors leaving buffers unchanged,
  truncated-container `ERROR_HANDLE_EOF` (38)/short-read errors with continued
  usability (`BlockBackend::read_at` maps EOF to `BackendErrorKind::Io` with
  raw code 38 and restores the buffer), `OverlappedLink` wave transitions,
  replay, busy/mismatch errors, idle/rejected counts, invalid requests,
  `queue_depth = 1`, multi-link calls, failure halting and drop mid-flight,
  partial-completion `poll()` visibility with
  `completions().len() + remaining() == len()` through poll/wait/cancel
  (branches on `is_native_iocp()`: native runs the poll loop and checks
  partial visibility on every `false`; sync fallback asserts everything
  completed inline in sorted order), a 4-thread mixed wait/poll+cancel/drop
  stress test (wait-only batches never see 995), a 4-thread × 12-round ×
  255-request concurrent submit+poll stress test (all completions/data
  intact), flush after rename/unlink, and forced
  `OverlappedEngine::SyncFallback` for batches and `OverlappedLink`.

`examples/bench.rs` and `examples/iocp_bench.rs` are built by
`cargo check --workspace --all-targets` and run with
`cargo run --release -p loki-io --example bench` /
`cargo run --release -p loki-io --example iocp_bench` (flags `--path`,
`--workers`, `--requests`; compares `IoLink` vs `OverlappedLink` at depths
1/16/64/128/256 with process CPU time).

## Limitations and future work

* **Container files only** — no raw volume/physical-drive backend, no kernel
  driver, no GPU-initiated NVMe doorbells, no `O_DIRECT` on Unix (would need
  `libc`/FFI).
* **Two OS engines, different sweet spots.** `IoLink` uses synchronous OS
  calls on worker threads with per-caller handles (best for high-QD 4 KiB
  IOPS; CPU-heavy, 3–19 cores in the benchmark). `OverlappedFile` /
  `OverlappedLink` use Windows IOCP in caller-poll mode (one submitting thread,
  no completion worker pool; low CPU, depth-1 latency and multi-block page
  bandwidth, but flat at ~140k read / ~100k write 4 KiB IOPS because every
  syscall and completion is handled by one thread). No `io_uring` backend.
* **Wave-synchronous execution** — wave `k + 1` starts after every request of
  wave `k` completes; unlike a continuously pipelined ring there is a barrier
  at each wave boundary. Waves of different links are interleaved.
* **Blocking/bounded Drop** — dropping an `IoLink` waits for in-flight backend
  calls and worker threads; blocking OS calls cannot be cancelled. Dropping an
  `OverlappedBatch` calls `CancelIoEx` for its still-pending requests and
  drains completions (bounded by cancellation completion); dropping an
  `OverlappedFile` with a live batch is safe (the batch's `Arc` keeps the file
  handle, flush handle and op map alive; the shared completion port lives for
  the process lifetime). Dropping a batch or link mid-flight is memory-safe but abandons the
  pairing; always call `finish_*` on the pairs you submitted.
* **Host-mediated GPU integration** - `loki-engine::page_cache` consumes
  containers through `BlockFileFetcher` (one multi-block `read_at` per page),
  `BlockWaveFetcher` (windowed `IoLink`/`IoBatch` single-block reads) and
  `OverlappedPageFetcher` (windowed one multi-block IOCP read per page); all
  copy from the aligned I/O buffer into the pipeline's unaligned destination;
  the GPU still never touches the disk directly. The paged-KV disk tier
  (`KvContainer`, `LOKI_KV_PAGE_IO=auto` default) uses `IoLink` for 4 KiB pages
  and multi-block `OverlappedFile` for 16/64 KiB pages (buffers moved/restored,
  no bounce copy; missing/wrong-size completions replaced; explicit `iolink`,
  `iocp`/`overlapped`, `sync`/`sync_fallback`; 16 KiB writes regress ~1.5-2x on
  caller-poll IOCP so force `iolink` for write-heavy 16 KiB; `io_engine` in
  `/props`). The POD `DeviceIo*` mirrors
  remain for future device-side request/status uploads. See
  [`../../docs/MFLASHKV_WINDOWS.md`](../../docs/MFLASHKV_WINDOWS.md),
  [`../../docs/PAGED_KV.md`](../../docs/PAGED_KV.md) and
  [`../../docs/NATIVE_IO.md`](../../docs/NATIVE_IO.md).
