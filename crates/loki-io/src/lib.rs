//! `loki-io`: a pure-Rust, 4 KiB block I/O engine for Loki.
//!
//! Inspired by [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) (storage
//! batched I/O for accelerator kernels), adapted to **pure Rust with no
//! C++/CUDA/FFI dependencies on Windows**: unbuffered, 4 KiB-aligned
//! positional I/O against a safe container file (or an in-memory backend),
//! per-link worker pools, a two-stage batched wave API with per-request
//! statuses, reusable batches, and multi-link scheduling.
//!
//! # What this crate is (and is not)
//!
//! * **Is:** host-issued aligned block I/O. On Windows every
//!   [`AlignedFile`] is opened with `FILE_FLAG_NO_BUFFERING` and accessed with
//!   positional `seek_read`/`seek_write`; [`OverlappedFile`] is opened with
//!   `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, associated with an I/O
//!   completion port and issues asynchronous `ReadFile`/`WriteFile` calls
//!   (zero extra dependencies; minimal `kernel32` FFI isolated in the
//!   `overlapped` module). Requests carry 4096-byte aligned [`AlignedBuffer`]s;
//!   [`IoLink`] and [`OverlappedLink`] run wave batches up to their queue depth.
//! * **Is not:** GPU-initiated NVMe doorbells, a kernel-mode NVMe driver or
//!   raw physical-drive access. A [`BlockBackend`] operates on a container
//!   file inside a mounted filesystem (or memory). The GPU-side staging/LRU
//!   pipeline is a separate component that can use this crate as its page
//!   fetcher; the [`device`] module provides POD descriptor/status mirrors for
//!   future device-buffer uploads.
//!
//! See `crates/loki-io/README.md` for the MFlashKV mapping table, benchmark
//! numbers and the full list of limitations.
//!
//! # Quick start
//!
//! ```
//! use std::sync::Arc;
//! use loki_io::{
//!     finish_batch, submit_batch, AlignedBuffer, IoBatch, IoLink, IoStatus, MemoryBlocks,
//!     Operation,
//! };
//!
//! // 64 in-memory 4 KiB blocks; one link covering all of them at queue depth 16.
//! let backend = Arc::new(MemoryBlocks::new(64));
//! let mut link = IoLink::new(backend, 0, 16).unwrap();
//!
//! // Stage 1 of a write batch: fill two request slots and set the active count.
//! let mut batch = IoBatch::new(8);
//! for i in 0..2u32 {
//!     let mut buf = AlignedBuffer::new_blocks(1);
//!     buf[..4].copy_from_slice(&(100 + i).to_le_bytes());
//!     batch.set_request(i as usize, i as u64, buf);
//! }
//! batch.set_count(2);
//!
//! submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
//! assert!(batch.results()[..2].iter().all(IoStatus::is_pending)); // first wave in flight
//! finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
//! assert!(batch.results()[..2].iter().all(IoStatus::is_success));
//!
//! // Replay the same batch as a read of the two blocks without reallocating.
//! for i in 0..2 {
//!     batch.items_mut()[i].buffer = AlignedBuffer::new_blocks(1);
//! }
//! submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
//! finish_batch(&mut link, &mut batch, Operation::Read).unwrap();
//! assert_eq!(batch.results()[0], IoStatus::Success);
//! assert_eq!(&batch.items()[0].buffer[..4], &100u32.to_le_bytes());
//! ```
//!
//! # File-backed example
//!
//! ```no_run
//! use std::sync::Arc;
//! use loki_io::{finish_batches, submit_batches, AlignedBuffer, AlignedFile, IoBatch, IoLink, Operation};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Container file of 16 384 blocks = 64 MiB, preallocated, unbuffered on Windows.
//! let file = Arc::new(AlignedFile::create("kvstore.bin", 16_384)?);
//! // Two independent links (think: two NVMe queue pairs) over disjoint halves.
//! let mut links = vec![
//!     IoLink::new(file.clone(), 0, 64)?,
//!     IoLink::new(file.clone(), 8_192, 64)?,
//! ];
//! let mut batches: Vec<IoBatch> = (0..2).map(|_| IoBatch::new(256)).collect();
//! for (l, batch) in batches.iter_mut().enumerate() {
//!     for i in 0..256 {
//!         let buf = AlignedBuffer::new_blocks(1);
//!         batch.set_request(i, (l * 256 + i) as u64, buf);
//!     }
//!     batch.set_count(256);
//! }
//! submit_batches(&mut links, &mut batches, Operation::Write)?;
//! // ... independent CPU/GPU work can run here while workers perform I/O ...
//! finish_batches(&mut links, &mut batches, Operation::Write)?;
//! # Ok(())
//! # }
//! ```
//!
//! # Core concepts
//!
//! | Type | Role |
//! |---|---|
//! | [`BLOCK_SIZE`] | 4096-byte block granularity (an MFlashKV request = one block). |
//! | [`AlignedBuffer`] | Owned, 4096-byte aligned, block-multiple buffer. |
//! | [`BlockBackend`] | Thread-safe random-access backend trait (`&self` methods). |
//! | [`AlignedFile`] | Preallocated container file; Windows `FILE_FLAG_NO_BUFFERING` positional I/O. |
//! | [`OverlappedFile`] | Windows `FILE_FLAG_OVERLAPPED` + IOCP asynchronous file (multi-block owned requests, per-op completions, cancel/drain on drop; synchronous fallback elsewhere). |
//! | [`MemoryBlocks`] | In-memory 4 KiB blocks for tests and small caches. |
//! | [`IoRequest`] / [`IoBatch`] | Reusable request slots (`block` + buffer), active `count`, per-slot [`IoStatus`]. |
//! | [`IoLink`] | One backend handle + `first_block` + queue depth + worker pool = one storage link. |
//! | [`OverlappedLink`] | Same wave semantics as `IoLink`, driven by overlapped IOCP batches instead of worker threads. |
//! | [`submit_batches`] / [`finish_batches`] | Two-stage wave execution over parallel link/batch arrays. |
//! | [`DeviceIoRequest`] / [`DeviceIoStatus`] | POD mirrors for future device-side uploads. |
//!
//! # Execution semantics in one paragraph
//!
//! [`submit_batches`] clears the statuses of each active batch, then launches
//! the first wave of up to `max(queue_depth - 1, 1)` valid requests per link
//! on that link's worker pool (marking them [`IoStatus::Pending`]) and returns
//! immediately. [`finish_batches`] waits for each wave, moves buffers back
//! into their batch slots with `Success`/`IoError` statuses, and launches the
//! next wave for every link until done; a wave containing an `IoError` stops
//! that link (later requests stay `NotCompleted`), while other links continue.
//! Requests with an out-of-range block or a non-single-block buffer are never
//! submitted and stay `NotCompleted`. A zero count leaves the link idle with
//! statuses untouched; `count > capacity` rejects the batch with all statuses
//! `NotCompleted`. Buffers of in-flight requests are moved into the worker
//! jobs, so their batch slots hold an empty [`AlignedBuffer::empty`]
//! placeholder until `finish_batches` restores them — no safe reference to a
//! buffer exists while a worker is reading or writing it.
//!
//! # Alignment contract
//!
//! [`BLOCK_SIZE`] is 4096 bytes, a multiple of both 512-byte and 4096-byte
//! disk sectors. On Windows, unbuffered I/O requires file offsets, transfer
//! lengths and buffer addresses to be sector-aligned; `AlignedBuffer` makes
//! lengths and addresses aligned by construction and [`AlignedFile`] uses
//! only 4096-byte-multiple offsets. On Linux/macOS [`AlignedFile`] falls back
//! to regular positional file I/O (no `O_DIRECT`, since that needs `libc`).

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod backend;
mod batch;
pub mod buffer;
pub mod device;
pub mod file;
pub mod link;
pub mod memory;
pub mod overlapped;
pub mod overlapped_link;
mod pool;
mod status;

/// Size of one block / I/O request in bytes (4 KiB).
///
/// Windows unbuffered I/O requires file offsets, transfer lengths and buffer
/// addresses to be multiples of the volume sector size. 4096 is a multiple of
/// both common sector sizes (512 and 4096 bytes).
pub const BLOCK_SIZE: usize = 4096;

pub use backend::{
    check_block_range, BackendError, BackendErrorKind, BackendResult, BackendType, BlockBackend,
};
pub use buffer::{AlignedBuffer, BufferError, BLOCK_ALIGN};
pub use device::{
    DeviceIoBatchHeader, DeviceIoRequest, DeviceIoStatus, DEVICE_FLAG_WRITE,
    DEVICE_STATUS_IO_ERROR, DEVICE_STATUS_NOT_COMPLETED, DEVICE_STATUS_PENDING,
    DEVICE_STATUS_SUCCESS,
};
pub use file::{AlignedFile, AlignedFileError, FILE_FLAG_NO_BUFFERING};
pub use link::{
    finish_batch, finish_batches, submit_batch, submit_batches, wave_slots_for, EngineError,
    FlightMismatchReason, IoLink, LinkError, DEFAULT_MAX_WORKERS,
};
pub use memory::MemoryBlocks;
pub use overlapped::{
    OverlappedBatch, OverlappedCompletion, OverlappedEngine, OverlappedFile, OverlappedRequest,
    FILE_FLAG_OVERLAPPED,
};
pub use overlapped_link::{
    finish_overlapped_batch, finish_overlapped_batches, submit_overlapped_batch,
    submit_overlapped_batches, OverlappedLink,
};
pub use status::{IoStatus, Operation};

pub use batch::{IoBatch, IoRequest};
