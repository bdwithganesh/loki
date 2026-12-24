//! Native Windows overlapped / I/O-completion-port (IOCP) block I/O.
//!
//! [`OverlappedFile`] opens a preallocated container file with
//! `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, associates the file handle
//! with a process-wide lazily created I/O completion port and issues positional
//! `ReadFile` / `WriteFile` calls with explicit 64-bit `OVERLAPPED` byte
//! offsets. All `OverlappedFile` engines share that one completion port; each
//! file handle is associated with a unique completion key (the engine id) so
//! any waiter can dequeue and route completions for any engine/batch. Unlike
//! [`AlignedFile`](crate::AlignedFile), which uses synchronous `seek_read` /
//! `seek_write` calls on a pool of worker threads and per-caller handles, an
//! `OverlappedFile` can keep hundreds of requests in flight from a single
//! thread: the I/O manager queues one completion packet per request and the
//! submitting thread (or any thread) reaps them with
//! `GetQueuedCompletionStatus`.
//!
//! # Public API
//!
//! * [`OverlappedRequest`] — caller index, absolute first block and an owned,
//!   4096-byte-aligned [`AlignedBuffer`] of one or more blocks.
//! * [`OverlappedFile::submit`] — queues a whole batch of reads or writes and
//!   returns an [`OverlappedBatch`] immediately. All requests are validated
//!   before submission; out-of-range blocks, transfers longer than `u32::MAX`
//!   bytes and immediate OS failures become per-request [`IoStatus::IoError`]
//!   completions instead of failing the whole batch.
//! * [`OverlappedBatch`] — owns the in-flight buffers until `wait`, `poll`,
//!   `cancel` or `Drop` collects every completion. `wait()` blocks until every
//!   request has completed and returns completions sorted by caller index;
//!   `poll()` reaps whatever is ready without blocking and exposes partial
//!   completions even when it returns `false`; `cancel()` calls `CancelIoEx`
//!   only for the still-pending requests of this batch and waits for the
//!   cancellation completions.
//! * [`OverlappedEngine`] selects between `Auto` (native IOCP when available,
//!   otherwise synchronous fallback) and `SyncFallback` (force the synchronous
//!   [`AlignedFile`] engine).
//! * [`BlockBackend`] is implemented as a synchronous convenience wrapper
//!   (useful for single-request reads such as direct page fetches). `flush()`
//!   uses a dedicated synchronous handle opened with the engine, so it keeps
//!   working after the path is renamed or unlinked.
//!
//! # Safety invariants (Windows implementation)
//!
//! * **Stable `OVERLAPPED` + buffer storage.** Every in-flight request is a
//!   `Box<OpState>` whose first field is a `#[repr(C)] OVERLAPPED` layout
//!   matching the Win32 `OVERLAPPED` struct (32 bytes on 64-bit, 20 bytes on
//!   32-bit; checked with compile-time assertions). The box is stored in an
//!   `OpEntry { batch, op_id, state }` inside the engine's
//!   `Mutex<HashMap<usize, OpEntry>>` keyed by the `OVERLAPPED` address from
//!   before the `ReadFile`/`WriteFile` call until its completion packet has
//!   been dequeued with `GetQueuedCompletionStatus`. The kernel therefore
//!   never writes into freed memory and the owned `AlignedBuffer` is never
//!   accessed from safe Rust while I/O is in progress (it is moved into the
//!   box, not borrowed).
//! * **Address-reuse safety.** Each operation is tagged with a monotonic
//!   `op_id`; the owning batch tracks pending operations in
//!   `unreaped: HashMap<overlapped_address, op_id>`. Completion, immediate
//!   failure and cancellation remove only the exact `(address, op_id)` marker
//!   they own, and a marker is removed under the owning batch's lock *before*
//!   the boxed `OpState` is dropped, so a reused heap address can never cause
//!   a stale removal or cancellation to hit a newer operation of the same (or
//!   another) batch.
//! * **Exactly one completion per submitted operation.** The file handle is
//!   associated with the completion port without
//!   `FILE_SKIP_COMPLETION_PORT_ON_SUCCESS`, so both an immediate success
//!   (`ReadFile` returns `TRUE`) and `ERROR_IO_PENDING` (997) queue exactly one
//!   completion packet. A call that fails with any other error queues no
//!   packet; the submitting thread reclaims that box and records the error
//!   inline. A zero-block request completes inline without calling the OS.
//! * **Ownership until reaping.** `OverlappedBatch` holds an `Arc` to the
//!   shared engine state (keeping the file handle, dedicated flush handle and
//!   op map alive; the process-wide completion port itself lives for the
//!   process lifetime) and to its completion bookkeeping. Dropping a batch
//!   cancels only its own still-pending operations, drains every outstanding
//!   completion and only then releases the buffers; it never closes the file
//!   handle or frees a box while the kernel may still reference it.
//! * **Cancellation safety.** `CancelIoEx(handle, overlapped)` is called only
//!   for pointers still present in the engine's op map whose entry has both
//!   the same owning batch `Arc` identity and the same `op_id` as the pending
//!   marker, while holding the map lock, so a concurrent reaper cannot free
//!   the `Box<OpState>` in between and a reused address owned by another batch
//!   (or a newer operation) is never cancelled. Cancelled operations complete
//!   with `ERROR_OPERATION_ABORTED` (995) and are reported as
//!   `IoStatus::IoError { os_code: Some(995), .. }`.
//! * **Error handling.** `GetLastError` is read immediately after a failed
//!   `GetQueuedCompletionStatus` / `ReadFile` / `WriteFile`. Successful reads
//!   or writes that transfer fewer bytes than requested are reported as
//!   `IoError` (`ERROR_HANDLE_EOF` = 38 for a zero-byte / EOF read, a
//!   descriptive short-read / short-write error otherwise) so container
//!   semantics match `AlignedFile`'s exact-read / exact-write contract.
//!
//! # Fallback
//!
//! On non-Windows targets, on Windows if completion-port setup/association or
//! the dedicated flush handle cannot be created, or when constructed with
//! [`OverlappedEngine::SyncFallback`], `OverlappedFile` uses the synchronous
//! [`AlignedFile`] engine: `submit` performs the requests inline and returns a
//! batch whose completions are already available. The API and statuses are
//! identical; only the asynchronous overlap is lost. [`AlignedFile`] is
//! unbuffered on Windows and buffered positional elsewhere ([`OverlappedFile::is_unbuffered`]
//! reports which). [`OverlappedFile::is_native_iocp`] reports which engine is
//! active.
//!
//! # Scope
//!
//! Like `AlignedFile`, this operates on an ordinary container file inside a
//! mounted filesystem. It does not open raw volumes or physical drives and
//! does not use a kernel driver or GPU NVMe doorbells.

#[cfg(windows)]
use std::collections::HashMap;
use std::fmt;
#[cfg(windows)]
use std::fs::{File, OpenOptions};
#[cfg(windows)]
use std::io;
#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;
#[cfg(windows)]
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::Mutex;

use crate::backend::{
    check_block_range, BackendError, BackendErrorKind, BackendResult, BackendType, BlockBackend,
};
use crate::buffer::AlignedBuffer;
#[cfg(windows)]
use crate::file::FILE_FLAG_NO_BUFFERING;
use crate::file::{AlignedFile, AlignedFileError};
use crate::status::{IoStatus, Operation};
use crate::BLOCK_SIZE;

/// Windows `FILE_FLAG_OVERLAPPED` flag (`0x4000_0000`): the file handle is
/// opened for asynchronous I/O with explicit `OVERLAPPED` offsets.
pub const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;

/// Engine selection for the `*_with_engine` [`OverlappedFile`] constructors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlappedEngine {
    /// Use the native Windows IOCP engine when available; on non-Windows
    /// targets, or if IOCP/flush-handle setup fails on Windows, fall back to
    /// the synchronous [`AlignedFile`] engine (unbuffered on Windows, buffered
    /// positional elsewhere).
    Auto,
    /// Force the synchronous [`AlignedFile`] engine without creating a
    /// completion port (useful for tests, debugging and callers that
    /// explicitly do not want asynchronous I/O handles). Unbuffered on
    /// Windows, buffered positional elsewhere.
    SyncFallback,
}

/// One request for [`OverlappedFile::submit`].
///
/// The buffer is moved into the batch and travels back to the caller inside
/// its [`OverlappedCompletion`], so no aliasing reference to it exists while
/// the kernel reads or writes it.
#[derive(Debug)]
pub struct OverlappedRequest {
    /// Caller-supplied index echoed in the completion (for example an
    /// [`IoBatch`](crate::IoBatch) slot). Completions are sorted by this index.
    pub index: usize,
    /// Absolute first block in the container file.
    pub first_block: u64,
    /// Owned, 4096-byte-aligned buffer of one or more blocks.
    pub buffer: AlignedBuffer,
}

/// Completion of one [`OverlappedRequest`].
#[derive(Debug)]
pub struct OverlappedCompletion {
    /// The caller-supplied index of the request.
    pub index: usize,
    /// The request's buffer, carrying read data on [`IoStatus::Success`].
    pub buffer: AlignedBuffer,
    /// Bytes transferred as reported by the OS (0 for inline failures and
    /// zero-block requests).
    pub bytes_transferred: usize,
    /// Final status: [`IoStatus::Success`] or [`IoStatus::IoError`]. Never
    /// `Pending` or `NotCompleted`.
    pub status: IoStatus,
}

/// A container file opened for unbuffered overlapped I/O on Windows.
///
/// See the [module documentation](self) for the API, the ownership/safety
/// invariants and the synchronous fallback used on other platforms or when
/// IOCP setup fails.
pub struct OverlappedFile {
    path: PathBuf,
    blocks: u64,
    #[cfg(windows)]
    engine: WindowsEngine,
    #[cfg(not(windows))]
    file: AlignedFile,
}

#[cfg(windows)]
enum WindowsEngine {
    Iocp(std::sync::Arc<IocpShared>),
    Sync(AlignedFile),
}

impl fmt::Debug for OverlappedFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OverlappedFile")
            .field("path", &self.path)
            .field("blocks", &self.blocks)
            .field("native_iocp", &self.is_native_iocp())
            .field("unbuffered", &self.is_unbuffered())
            .finish()
    }
}

impl OverlappedFile {
    /// Creates a new container file of exactly `blocks` blocks
    /// (`blocks * 4096` bytes), preallocated with `set_len`.
    ///
    /// On Windows the file is opened with `FILE_FLAG_NO_BUFFERING |
    /// FILE_FLAG_OVERLAPPED` and associated with the process-wide completion
    /// port. If completion-port or dedicated flush-handle setup fails (or on
    /// non-Windows targets) the call falls back to a synchronous [`AlignedFile`]
    /// (unbuffered on Windows, buffered positional elsewhere; check
    /// [`is_native_iocp`](Self::is_native_iocp)).
    pub fn create(path: impl AsRef<Path>, blocks: u64) -> Result<Self, AlignedFileError> {
        Self::create_with_engine(path, blocks, OverlappedEngine::Auto)
    }

    /// Like [`create`](Self::create) but with an explicit engine choice.
    ///
    /// [`OverlappedEngine::SyncFallback`] creates the file through
    /// [`AlignedFile::create`] directly; [`OverlappedEngine::Auto`] attempts
    /// the native IOCP engine and falls back on setup failure / non-Windows.
    pub fn create_with_engine(
        path: impl AsRef<Path>,
        blocks: u64,
        engine: OverlappedEngine,
    ) -> Result<Self, AlignedFileError> {
        let path = path.as_ref().to_path_buf();
        #[cfg(windows)]
        {
            Self::create_with_factory(path, blocks, engine, &new_iocp_engine)
        }
        #[cfg(not(windows))]
        {
            let _ = engine;
            let file = AlignedFile::create(&path, blocks)?;
            Ok(Self {
                path,
                blocks: file.block_count(),
                file,
            })
        }
    }

    /// Opens an existing container file and derives its block count from the
    /// file length.
    ///
    /// Fails with [`AlignedFileError::InvalidSize`] if the length is not a
    /// multiple of [`BLOCK_SIZE`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self, AlignedFileError> {
        Self::open_with_engine(path, OverlappedEngine::Auto)
    }

    /// Like [`open`](Self::open) but with an explicit engine choice.
    pub fn open_with_engine(
        path: impl AsRef<Path>,
        engine: OverlappedEngine,
    ) -> Result<Self, AlignedFileError> {
        let path = path.as_ref().to_path_buf();
        #[cfg(windows)]
        {
            Self::open_with_factory(path, engine, &new_iocp_engine)
        }
        #[cfg(not(windows))]
        {
            let _ = engine;
            let file = AlignedFile::open(&path)?;
            Ok(Self {
                path,
                blocks: file.block_count(),
                file,
            })
        }
    }

    /// Opens an existing container file of exactly `blocks` blocks, or creates
    /// and preallocates it if it does not exist. Mismatched sizes produce
    /// [`AlignedFileError::SizeMismatch`].
    pub fn open_or_create(path: impl AsRef<Path>, blocks: u64) -> Result<Self, AlignedFileError> {
        Self::open_or_create_with_engine(path, blocks, OverlappedEngine::Auto)
    }

    /// Like [`open_or_create`](Self::open_or_create) but with an explicit
    /// engine choice.
    pub fn open_or_create_with_engine(
        path: impl AsRef<Path>,
        blocks: u64,
        engine: OverlappedEngine,
    ) -> Result<Self, AlignedFileError> {
        let path = path.as_ref().to_path_buf();
        #[cfg(windows)]
        {
            Self::open_or_create_with_factory(path, blocks, engine, &new_iocp_engine)
        }
        #[cfg(not(windows))]
        {
            let _ = engine;
            let file = AlignedFile::open_or_create(&path, blocks)?;
            Ok(Self {
                path,
                blocks: file.block_count(),
                file,
            })
        }
    }

    /// Number of 4 KiB blocks in the container file.
    pub fn block_count(&self) -> u64 {
        self.blocks
    }

    /// Container length in bytes (`block_count() * 4096`).
    pub fn byte_len(&self) -> u64 {
        self.blocks * BLOCK_SIZE as u64
    }

    /// Path of the container file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `true` when the container is accessed with Windows unbuffered I/O
    /// (always `true` on Windows, `false` elsewhere).
    pub fn is_unbuffered(&self) -> bool {
        cfg!(windows)
    }

    /// `true` when the native Windows overlapped/IOCP engine is active (always
    /// `false` on non-Windows targets and when the synchronous fallback is in
    /// use).
    pub fn is_native_iocp(&self) -> bool {
        #[cfg(windows)]
        {
            matches!(self.engine, WindowsEngine::Iocp(_))
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    /// Submits a batch of overlapped reads or writes and returns immediately.
    ///
    /// Every request is validated and queued in order. Requests whose block
    /// range lies outside the container, whose transfer exceeds the 32-bit
    /// `ReadFile`/`WriteFile` length, or whose OS call fails immediately without
    /// `ERROR_IO_PENDING` are still returned as completions (with
    /// [`IoStatus::IoError`]) rather than failing the batch. Zero-block
    /// buffers are no-ops with `Success` after the range check.
    ///
    /// The returned [`OverlappedBatch`] owns all submitted buffers until the
    /// completions are collected; dropping it cancels and drains any
    /// still-pending requests.
    pub fn submit(&self, op: Operation, requests: Vec<OverlappedRequest>) -> OverlappedBatch {
        #[cfg(windows)]
        match &self.engine {
            WindowsEngine::Iocp(shared) => submit_iocp(shared, op, requests),
            WindowsEngine::Sync(file) => submit_sync(file, op, requests),
        }
        #[cfg(not(windows))]
        {
            submit_sync(&self.file, op, requests)
        }
    }

    /// `cfg(test)` diagnostics: monotonic count of completion packets
    /// delivered by the IOCP engine. Always `0` for the synchronous fallback.
    #[cfg(all(test, windows))]
    pub(crate) fn test_completed_ops(&self) -> u64 {
        match &self.engine {
            WindowsEngine::Iocp(shared) => *lock_unpoisoned(&shared.progress.0),
            WindowsEngine::Sync(_) => 0,
        }
    }

    /// `cfg(test)` synchronization: block on the engine's progress condvar
    /// until at least `target` completions have been delivered or `timeout`
    /// elapses. Returns `true` if the target was reached.
    #[cfg(all(test, windows))]
    pub(crate) fn test_wait_completed_at_least(
        &self,
        target: u64,
        timeout: std::time::Duration,
    ) -> bool {
        match &self.engine {
            WindowsEngine::Iocp(shared) => {
                let deadline = std::time::Instant::now() + timeout;
                let mut completed = lock_unpoisoned(&shared.progress.0);
                while *completed < target {
                    let now = std::time::Instant::now();
                    if now >= deadline {
                        return false;
                    }
                    let (guard, _) = shared
                        .progress
                        .1
                        .wait_timeout(completed, deadline - now)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    completed = guard;
                }
                true
            }
            WindowsEngine::Sync(_) => false,
        }
    }

    /// `cfg(test)` hook: delay delivery of this engine's completion packets
    /// by `delay_ms` milliseconds (simulates a slow link without blocking the
    /// shared completion port). No-op for the synchronous fallback.
    #[cfg(all(test, windows))]
    pub(crate) fn test_set_completion_delay_ms(&self, delay_ms: u64) {
        if let WindowsEngine::Iocp(shared) = &self.engine {
            shared
                .completion_delay_ms
                .store(delay_ms, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// `cfg(test)` hook: release all held-back completions of this engine
    /// immediately (clears the simulated delay so the slow/fast scheduler test
    /// can finish without waiting for the full delay).
    #[cfg(all(test, windows))]
    pub(crate) fn test_flush_deferred_now(&self) {
        if let WindowsEngine::Iocp(shared) = &self.engine {
            shared
                .completion_delay_ms
                .store(0, std::sync::atomic::Ordering::Relaxed);
            let mut deferred = lock_unpoisoned(&shared.deferred);
            let now = std::time::Instant::now();
            for item in deferred.iter_mut() {
                item.ready_at = now;
            }
        }
    }
}

#[cfg(windows)]
type IocpFactory<'a> = &'a dyn Fn(PathBuf, u64, File) -> io::Result<std::sync::Arc<IocpEngine>>;

#[cfg(windows)]
impl OverlappedFile {
    fn create_with_factory(
        path: PathBuf,
        blocks: u64,
        engine: OverlappedEngine,
        factory: IocpFactory<'_>,
    ) -> Result<Self, AlignedFileError> {
        let len = checked_byte_len(blocks)?;
        if engine == OverlappedEngine::SyncFallback {
            let fallback = AlignedFile::create(&path, blocks)?;
            return Ok(Self {
                path,
                blocks: fallback.block_count(),
                engine: WindowsEngine::Sync(fallback),
            });
        }
        let file = open_overlapped(&path, true)?;
        file.set_len(len)?;
        match factory(path.clone(), blocks, file) {
            Ok(shared) => Ok(Self {
                path,
                blocks,
                engine: WindowsEngine::Iocp(shared),
            }),
            Err(_) => {
                // Fallback after the file was created and sized: open it
                // through the synchronous AlignedFile engine (unbuffered on
                // Windows, buffered positional elsewhere).
                let fallback = AlignedFile::open(&path)?;
                Ok(Self {
                    path,
                    blocks: fallback.block_count(),
                    engine: WindowsEngine::Sync(fallback),
                })
            }
        }
    }

    fn open_with_factory(
        path: PathBuf,
        engine: OverlappedEngine,
        factory: IocpFactory<'_>,
    ) -> Result<Self, AlignedFileError> {
        if engine == OverlappedEngine::SyncFallback {
            let fallback = AlignedFile::open(&path)?;
            return Ok(Self {
                path,
                blocks: fallback.block_count(),
                engine: WindowsEngine::Sync(fallback),
            });
        }
        let file = open_overlapped(&path, false)?;
        let len = file.metadata()?.len();
        if len % BLOCK_SIZE as u64 != 0 {
            return Err(AlignedFileError::InvalidSize { len });
        }
        let blocks = len / BLOCK_SIZE as u64;
        match factory(path.clone(), blocks, file) {
            Ok(shared) => Ok(Self {
                path,
                blocks,
                engine: WindowsEngine::Iocp(shared),
            }),
            Err(_) => {
                let fallback = AlignedFile::open(&path)?;
                Ok(Self {
                    path,
                    blocks: fallback.block_count(),
                    engine: WindowsEngine::Sync(fallback),
                })
            }
        }
    }

    fn open_or_create_with_factory(
        path: PathBuf,
        blocks: u64,
        engine: OverlappedEngine,
        factory: IocpFactory<'_>,
    ) -> Result<Self, AlignedFileError> {
        let expected = checked_byte_len(blocks)?;
        if engine == OverlappedEngine::SyncFallback {
            let fallback = AlignedFile::open_or_create(&path, blocks)?;
            return Ok(Self {
                path,
                blocks: fallback.block_count(),
                engine: WindowsEngine::Sync(fallback),
            });
        }
        match open_overlapped(&path, false) {
            Ok(file) => {
                let len = file.metadata()?.len();
                if len != expected {
                    return Err(AlignedFileError::SizeMismatch {
                        expected,
                        actual: len,
                    });
                }
                match factory(path.clone(), blocks, file) {
                    Ok(shared) => Ok(Self {
                        path,
                        blocks,
                        engine: WindowsEngine::Iocp(shared),
                    }),
                    Err(_) => {
                        let fallback = AlignedFile::open(&path)?;
                        Ok(Self {
                            path,
                            blocks: fallback.block_count(),
                            engine: WindowsEngine::Sync(fallback),
                        })
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                let file = open_overlapped(&path, true)?;
                file.set_len(expected)?;
                match factory(path.clone(), blocks, file) {
                    Ok(shared) => Ok(Self {
                        path,
                        blocks,
                        engine: WindowsEngine::Iocp(shared),
                    }),
                    Err(_) => {
                        let fallback = AlignedFile::open(&path)?;
                        Ok(Self {
                            path,
                            blocks: fallback.block_count(),
                            engine: WindowsEngine::Sync(fallback),
                        })
                    }
                }
            }
            Err(err) => Err(err.into()),
        }
    }
}

impl BlockBackend for OverlappedFile {
    fn block_count(&self) -> u64 {
        self.blocks
    }

    fn backend_type(&self) -> BackendType {
        BackendType::AlignedFile
    }

    fn read_at(&self, first_block: u64, buf: &mut AlignedBuffer) -> BackendResult {
        let count = buf.blocks();
        check_block_range(first_block, count, self.blocks)?;
        if count == 0 {
            return Ok(());
        }
        if buf.len() > u32::MAX as usize {
            return Err(BackendError::invalid_argument(format!(
                "overlapped read of {} bytes exceeds the 32-bit transfer limit",
                buf.len()
            )));
        }
        // Move the buffer through the async API and back without copying.
        let owned = std::mem::take(buf);
        let mut completions = self
            .submit(
                Operation::Read,
                vec![OverlappedRequest {
                    index: 0,
                    first_block,
                    buffer: owned,
                }],
            )
            .into_completions();
        let completion = completions.pop().ok_or_else(|| {
            BackendError::invalid_argument("overlapped read produced no completion")
        })?;
        *buf = completion.buffer;
        status_to_backend_result(completion.status)
    }

    fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult {
        let count = buf.blocks();
        check_block_range(first_block, count, self.blocks)?;
        if count == 0 {
            return Ok(());
        }
        if buf.len() > u32::MAX as usize {
            return Err(BackendError::invalid_argument(format!(
                "overlapped write of {} bytes exceeds the 32-bit transfer limit",
                buf.len()
            )));
        }
        // `submit` takes ownership of buffers; this borrowed convenience path
        // clones. Use `submit` directly to avoid the copy.
        let owned = buf.clone();
        let mut completions = self
            .submit(
                Operation::Write,
                vec![OverlappedRequest {
                    index: 0,
                    first_block,
                    buffer: owned,
                }],
            )
            .into_completions();
        let completion = completions.pop().ok_or_else(|| {
            BackendError::invalid_argument("overlapped write produced no completion")
        })?;
        status_to_backend_result(completion.status)
    }

    fn flush(&self) -> BackendResult {
        #[cfg(windows)]
        match &self.engine {
            WindowsEngine::Iocp(shared) => {
                // Flush through the dedicated synchronous handle opened with
                // the engine at construction (never reopens the path, so it
                // keeps working after the file is renamed or unlinked).
                // Unbuffered writes bypass the OS cache, so this is only an
                // explicit durability barrier; call it after pending batches
                // have been waited on.
                shared.flush_file.sync_all().map_err(BackendError::io)
            }
            WindowsEngine::Sync(file) => <AlignedFile as BlockBackend>::flush(file),
        }
        #[cfg(not(windows))]
        {
            <AlignedFile as BlockBackend>::flush(&self.file)
        }
    }

    fn describe(&self) -> String {
        let mode = if self.is_native_iocp() {
            "IOCP overlapped unbuffered (FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING)"
        } else if self.is_unbuffered() {
            "unbuffered synchronous fallback"
        } else {
            "buffered synchronous fallback"
        };
        format!(
            "OverlappedFile({}, {} blocks, {mode})",
            self.path.display(),
            self.blocks
        )
    }
}

#[cfg(windows)]
fn checked_byte_len(blocks: u64) -> Result<u64, AlignedFileError> {
    blocks
        .checked_mul(BLOCK_SIZE as u64)
        .ok_or(AlignedFileError::SizeOverflow { blocks })
}

fn status_to_backend_result(status: IoStatus) -> BackendResult {
    match status {
        IoStatus::Success => Ok(()),
        IoStatus::IoError { os_code, message } => {
            let kind = if os_code == Some(87) {
                BackendErrorKind::InvalidArgument
            } else {
                BackendErrorKind::Io
            };
            Err(BackendError {
                kind,
                os_code,
                message,
            })
        }
        other => Err(BackendError::invalid_argument(format!(
            "overlapped operation ended with non-terminal status {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Batch handle
// ---------------------------------------------------------------------------

/// Handle to a submitted batch of overlapped operations.
///
/// Collects post-completions with [`poll`](Self::poll) or blocks in
/// [`wait`](Self::wait); dropping an unfinished batch cancels its remaining
/// requests with `CancelIoEx`, drains every completion and releases the
/// buffers. See the [module documentation](self) for the safety invariants.
pub struct OverlappedBatch {
    len: usize,
    op: Operation,
    /// Completions collected into this handle (sorted by caller index once
    /// the batch is complete).
    completions: Vec<OverlappedCompletion>,
    #[cfg(windows)]
    pending: Option<PendingIocp>,
}

#[cfg(windows)]
struct PendingIocp {
    shared: std::sync::Arc<IocpShared>,
    state: std::sync::Arc<IocpBatchState>,
}

impl fmt::Debug for OverlappedBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OverlappedBatch")
            .field("len", &self.len)
            .field("operation", &self.op)
            .field("collected", &self.completions.len())
            .field("remaining", &self.remaining())
            .finish()
    }
}

impl OverlappedBatch {
    /// Number of requests submitted in this batch.
    pub fn len(&self) -> usize {
        self.len
    }

    /// `true` if the batch was submitted with zero requests.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Direction of every request in this batch.
    pub fn operation(&self) -> Operation {
        self.op
    }

    /// Number of requests whose completion has not yet been collected into
    /// this handle (`0` after `wait`, `poll` returning `true`, or `cancel`).
    ///
    /// `completions().len() + remaining() == len()` holds after every
    /// `submit`, `poll` (including `poll() == false`), `wait`, `cancel` and
    /// for the synchronous fallback.
    pub fn remaining(&self) -> usize {
        self.len.saturating_sub(self.completions.len())
    }

    /// `true` once every completion has been collected into this handle (via
    /// `wait`, a `poll` that returned `true`, `cancel`, or because the
    /// synchronous fallback already completed the batch).
    pub fn is_complete(&self) -> bool {
        #[cfg(windows)]
        {
            self.pending.is_none()
        }
        #[cfg(not(windows))]
        {
            true
        }
    }

    /// Completions collected so far (all of them once the batch is complete,
    /// sorted by caller index at that point; completion order before then).
    pub fn completions(&self) -> &[OverlappedCompletion] {
        &self.completions
    }

    /// Non-blocking reap: dequeues any completion packets currently available
    /// on the completion port (routing them to their owning batches), appends
    /// every newly collected completion to [`completions`](Self::completions)
    /// (even when returning `false`), and returns `true` if this batch is now
    /// complete.
    ///
    /// After a `false` return, `completions()` exposes all partial completions
    /// collected so far and `completions().len() + remaining() == len()` holds.
    pub fn poll(&mut self) -> bool {
        #[cfg(windows)]
        {
            let Some(pending) = self.pending.take() else {
                return true;
            };
            loop {
                let empty = lock_unpoisoned(&pending.state.inner).unreaped.is_empty();
                if empty {
                    break;
                }
                if !pump_one(0) {
                    break;
                }
            }
            let (mut newly, complete) = {
                let mut inner = lock_unpoisoned(&pending.state.inner);
                let newly = std::mem::take(&mut inner.completions);
                (newly, inner.unreaped.is_empty())
            };
            self.completions.append(&mut newly);
            if complete {
                self.completions.sort_by_key(|c| c.index);
                true
            } else {
                self.pending = Some(pending);
                false
            }
        }
        #[cfg(not(windows))]
        {
            true
        }
    }

    /// Blocks up to `timeout_ms` for one completion packet on the shared
    /// completion port (any packet dequeued is routed to its owning batch),
    /// then drains currently available packets without blocking and harvests
    /// this batch's completions. Returns `true` if this batch is complete.
    ///
    /// Used by the multi-link wave scheduler to make progress on any link
    /// without blocking on one link's whole wave.
    #[cfg(windows)]
    pub(crate) fn pump_wait(&mut self, timeout_ms: u32) -> bool {
        let Some(pending) = self.pending.take() else {
            return true;
        };
        pump_one(timeout_ms);
        loop {
            let empty = lock_unpoisoned(&pending.state.inner).unreaped.is_empty();
            if empty {
                break;
            }
            if !pump_one(0) {
                break;
            }
        }
        let (mut newly, complete) = {
            let mut inner = lock_unpoisoned(&pending.state.inner);
            let newly = std::mem::take(&mut inner.completions);
            (newly, inner.unreaped.is_empty())
        };
        self.completions.append(&mut newly);
        if complete {
            self.completions.sort_by_key(|c| c.index);
            true
        } else {
            self.pending = Some(pending);
            false
        }
    }

    /// Non-Windows/fallback stub: the synchronous engine already completed
    /// every batch inline, so there is never a pending wave to wait on.
    #[cfg(not(windows))]
    pub(crate) fn pump_wait(&mut self, _timeout_ms: u32) -> bool {
        true
    }

    /// Blocks until every request in this batch has completed, collecting all
    /// completions in caller-index order.
    pub fn wait(&mut self) -> &[OverlappedCompletion] {
        #[cfg(windows)]
        if let Some(pending) = self.pending.take() {
            wait_pending(&pending.state);
            let mut inner = lock_unpoisoned(&pending.state.inner);
            let mut newly = std::mem::take(&mut inner.completions);
            drop(inner);
            self.completions.append(&mut newly);
            self.completions.sort_by_key(|c| c.index);
        }
        &self.completions
    }

    /// Waits for all requests and returns the completions, consuming the
    /// batch handle.
    pub fn into_completions(mut self) -> Vec<OverlappedCompletion> {
        self.wait();
        std::mem::take(&mut self.completions)
    }

    /// Requests cancellation of every still-pending request of this batch (and
    /// only this batch), waits for all completions and returns them.
    ///
    /// Requests that had already completed keep their real status; cancelled
    /// requests complete with [`IoStatus::IoError`] and OS code `995`
    /// (`ERROR_OPERATION_ABORTED`).
    pub fn cancel(&mut self) -> &[OverlappedCompletion] {
        #[cfg(windows)]
        if let Some(pending) = self.pending.take() {
            cancel_batch_ops(&pending.shared, &pending.state);
            wait_pending(&pending.state);
            let mut inner = lock_unpoisoned(&pending.state.inner);
            let mut newly = std::mem::take(&mut inner.completions);
            drop(inner);
            self.completions.append(&mut newly);
            self.completions.sort_by_key(|c| c.index);
        }
        &self.completions
    }
}

impl Drop for OverlappedBatch {
    fn drop(&mut self) {
        #[cfg(windows)]
        if let Some(pending) = self.pending.take() {
            // Cancel this batch's remaining operations and drain their
            // completions so no `Box<OpState>` or buffer is freed while the
            // kernel can still touch it.
            cancel_batch_ops(&pending.shared, &pending.state);
            wait_pending(&pending.state);
            let mut inner = lock_unpoisoned(&pending.state.inner);
            inner.completions.clear();
        }
    }
}

// ---------------------------------------------------------------------------
// Synchronous fallback (non-Windows, or Windows without IOCP)
// ---------------------------------------------------------------------------

/// Validates one overlapped request identically for the IOCP engine and the
/// synchronous fallback.
///
/// * `Ok(None)` — zero-block no-op after a valid range check (`Success`, 0
///   bytes).
/// * `Ok(Some(offset))` — a real transfer at byte `offset` (64-bit offset;
///   only the transfer length is limited to `u32::MAX` bytes by
///   `ReadFile`/`WriteFile`).
/// * `Err(status)` — an inline [`IoStatus::IoError`] completion (range
///   outside the container, transfer length above `u32::MAX`, or
///   `first_block * 4096` overflowing `u64`).
fn validate_request(
    first_block: u64,
    count: usize,
    capacity: u64,
    requested: usize,
) -> Result<Option<u64>, IoStatus> {
    if let Err(err) = check_block_range(first_block, count, capacity) {
        return Err(IoStatus::from(err));
    }
    if count == 0 {
        return Ok(None);
    }
    if requested > u32::MAX as usize {
        return Err(IoStatus::IoError {
            os_code: None,
            message: format!(
                "overlapped transfer of {requested} bytes at block {first_block} exceeds the 32-bit ReadFile/WriteFile length limit"
            ),
        });
    }
    let Some(offset) = first_block.checked_mul(BLOCK_SIZE as u64) else {
        return Err(IoStatus::from(BackendError::out_of_bounds(
            first_block,
            count,
            capacity,
        )));
    };
    Ok(Some(offset))
}

fn submit_sync(
    file: &AlignedFile,
    op: Operation,
    requests: Vec<OverlappedRequest>,
) -> OverlappedBatch {
    let len = requests.len();
    let mut completions = Vec::with_capacity(len);
    let capacity = file.block_count();
    for request in requests {
        let OverlappedRequest {
            index,
            first_block,
            mut buffer,
        } = request;
        let (status, bytes_transferred) =
            match validate_request(first_block, buffer.blocks(), capacity, buffer.len()) {
                Ok(None) => (IoStatus::Success, 0),
                Err(status) => (status, 0),
                Ok(Some(_offset)) => {
                    let result = match op {
                        Operation::Read => file.read_at(first_block, &mut buffer),
                        Operation::Write => file.write_at(first_block, &buffer),
                    };
                    match result {
                        Ok(()) => (IoStatus::Success, buffer.len()),
                        Err(err) => (IoStatus::from(err), 0),
                    }
                }
            };
        completions.push(OverlappedCompletion {
            index,
            buffer,
            bytes_transferred,
            status,
        });
    }
    completions.sort_by_key(|c| c.index);
    OverlappedBatch {
        len,
        op,
        completions,
        #[cfg(windows)]
        pending: None,
    }
}

// ---------------------------------------------------------------------------
// Windows IOCP implementation
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod ffi {
    //! Minimal Win32 declarations for the overlapped I/O engine (no external
    //! crates). Layouts and calling convention follow the Windows SDK headers
    //! for `kernel32.dll`.

    use std::ffi::c_void;

    pub type Handle = *mut c_void;
    pub type Bool = i32;
    pub type Dword = u32;
    pub type UlongPtr = usize;

    /// `(HANDLE)-1`, returned by `CreateIoCompletionPort` to create a new port.
    pub const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    /// `ERROR_IO_PENDING`: the overlapped operation was queued successfully.
    pub const ERROR_IO_PENDING: i32 = 997;
    /// `ERROR_HANDLE_EOF`: the read reached the end of the file.
    pub const ERROR_HANDLE_EOF: i32 = 38;

    /// Win32 `OVERLAPPED` (32 bytes on 64-bit, 20 bytes on 32-bit).
    ///
    /// `h_event` is stored as a `usize` (a HANDLE is pointer-sized) so the
    /// struct contains no raw pointers and is `Send`; it is always 0 here
    /// because completions are delivered through the completion port.
    #[repr(C)]
    pub struct Overlapped {
        pub internal: UlongPtr,
        pub internal_high: UlongPtr,
        pub offset: Dword,
        pub offset_high: Dword,
        pub h_event: UlongPtr,
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<Overlapped>() == 32);
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::align_of::<Overlapped>() == 8);
    #[cfg(target_pointer_width = "32")]
    const _: () = assert!(std::mem::size_of::<Overlapped>() == 20);
    #[cfg(target_pointer_width = "32")]
    const _: () = assert!(std::mem::align_of::<Overlapped>() == 4);

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateIoCompletionPort(
            file_handle: Handle,
            existing_completion_port: Handle,
            completion_key: UlongPtr,
            number_of_concurrent_threads: Dword,
        ) -> Handle;

        pub fn GetQueuedCompletionStatus(
            completion_port: Handle,
            lp_number_of_bytes_transferred: *mut Dword,
            lp_completion_key: *mut UlongPtr,
            lp_overlapped: *mut *mut Overlapped,
            dw_milliseconds: Dword,
        ) -> Bool;

        pub fn CancelIoEx(file_handle: Handle, lp_overlapped: *mut Overlapped) -> Bool;

        pub fn ReadFile(
            file_handle: Handle,
            lp_buffer: *mut c_void,
            n_number_of_bytes_to_read: Dword,
            lp_number_of_bytes_read: *mut Dword,
            lp_overlapped: *mut Overlapped,
        ) -> Bool;

        pub fn WriteFile(
            file_handle: Handle,
            lp_buffer: *const c_void,
            n_number_of_bytes_to_write: Dword,
            lp_number_of_bytes_written: *mut Dword,
            lp_overlapped: *mut Overlapped,
        ) -> Bool;
    }
}

/// Polling timeout for `GetQueuedCompletionStatus` while waiting for a batch.
///
/// Completions are routed to their owning batch by whichever thread dequeues
/// them, so a waiter re-checks its own bookkeeping after each packet or short
/// timeout. One millisecond bounds the extra latency when another waiter has
/// already reaped this batch's packets.
#[cfg(windows)]
const PUMP_TIMEOUT_MS: u32 = 1;

#[cfg(windows)]
type IocpShared = IocpEngine;

/// Shared state of one IOCP-backed container file.
///
/// Kept alive by `Arc` from the `OverlappedFile` and from every pending batch
/// (through `PendingIocp`), so the file handle, dedicated flush handle and op
/// map outlive all in-flight operations. The process-wide completion port is
/// owned by a static and lives for the process lifetime.
#[cfg(windows)]
struct IocpEngine {
    /// Unique engine id used as the completion-port key for this file handle.
    id: usize,
    path: PathBuf,
    blocks: u64,
    file: File,
    /// Dedicated synchronous handle used only by `flush` (`FlushFileBuffers`);
    /// opened with the engine so flushing never reopens the path.
    flush_file: File,
    /// In-flight operations keyed by the address of their `OVERLAPPED`. Each
    /// entry records its owning batch `Arc` and unique `op_id` so completion
    /// routing and cancellation can verify identity even if a freed address is
    /// immediately reused for another operation.
    ops: Mutex<HashMap<usize, OpEntry>>,
    /// `cfg(test)` progress counter + condition variable for deterministic
    /// synchronization in tests.
    #[cfg(test)]
    progress: (Mutex<u64>, std::sync::Condvar),
    /// `cfg(test)` simulated completion delay in milliseconds (0 = off).
    #[cfg(test)]
    completion_delay_ms: std::sync::atomic::AtomicU64,
    /// `cfg(test)` packets held back by the simulated completion delay.
    #[cfg(test)]
    deferred: Mutex<std::collections::VecDeque<DeferredCompletion>>,
}

#[cfg(windows)]
impl fmt::Debug for IocpEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IocpEngine")
            .field("id", &self.id)
            .field("path", &self.path)
            .field("blocks", &self.blocks)
            .field("in_flight", &lock_unpoisoned(&self.ops).len())
            .finish()
    }
}

/// Process-wide completion port shared by all `OverlappedFile` engines.
///
/// A single port lets any waiter (including the multi-link wave scheduler)
/// block once and be woken by the first completion from *any* file/link, then
/// route the packet by its completion key (the engine id). The port handle is
/// created lazily once and kept for the process lifetime (one kernel handle;
/// engine registry entries are held weakly and pruned on registration/lookup).
#[cfg(windows)]
fn global_completion_port() -> io::Result<ffi::Handle> {
    static PORT: std::sync::OnceLock<Result<OwnedHandle, i32>> = std::sync::OnceLock::new();
    let slot = PORT.get_or_init(|| {
        // SAFETY: INVALID_HANDLE_VALUE creates a new unassociated completion
        // port; null parameters are the documented inputs for that form.
        let raw = unsafe {
            ffi::CreateIoCompletionPort(ffi::INVALID_HANDLE_VALUE, std::ptr::null_mut(), 0, 0)
        };
        if raw.is_null() {
            Err(io::Error::last_os_error().raw_os_error().unwrap_or(0))
        } else {
            // SAFETY: raw is a valid completion-port handle just returned;
            // wrap it immediately so it is owned by the static.
            Ok(unsafe { OwnedHandle::from_raw_handle(raw as RawHandle) })
        }
    });
    match slot {
        Ok(port) => Ok(port.as_raw_handle() as ffi::Handle),
        Err(code) => Err(io::Error::from_raw_os_error(*code)),
    }
}

/// Registry mapping engine ids (completion keys) to live engines. Only `Weak`
/// references are stored; expired entries are pruned on registration and on a
/// lookup that finds a dropped engine, so the map stays bounded by live (plus
/// not-yet-pruned recently dropped) engines rather than growing forever.
#[cfg(windows)]
fn engine_registry() -> &'static Mutex<HashMap<usize, std::sync::Weak<IocpEngine>>> {
    static ENGINES: std::sync::OnceLock<Mutex<HashMap<usize, std::sync::Weak<IocpEngine>>>> =
        std::sync::OnceLock::new();
    ENGINES.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(windows)]
fn prune_expired_engines(engines: &mut HashMap<usize, std::sync::Weak<IocpEngine>>) {
    engines.retain(|_, weak| weak.strong_count() > 0);
}

#[cfg(windows)]
fn next_engine_id() -> usize {
    static NEXT_ENGINE_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    NEXT_ENGINE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(windows)]
fn register_engine(engine: &std::sync::Arc<IocpEngine>) {
    let mut engines = lock_unpoisoned(engine_registry());
    prune_expired_engines(&mut engines);
    engines.insert(engine.id, std::sync::Arc::downgrade(engine));
}

#[cfg(windows)]
fn lookup_engine(id: usize) -> Option<std::sync::Arc<IocpEngine>> {
    let mut engines = lock_unpoisoned(engine_registry());
    let weak = engines.get(&id)?;
    match weak.upgrade() {
        Some(engine) => Some(engine),
        None => {
            engines.remove(&id);
            None
        }
    }
}

#[cfg(windows)]
struct IocpBatchState {
    inner: Mutex<IocpBatchInner>,
}

#[cfg(windows)]
struct IocpBatchInner {
    /// Pending operations of this batch not yet reaped from the completion
    /// port: `overlapped address -> unique op id`. Tagging each marker with a
    /// unique op id means a stale removal for an old operation can never
    /// delete a newer operation's marker at a reused heap address.
    unreaped: HashMap<usize, u64>,
    /// Completions reaped by any waiter, not yet moved into `OverlappedBatch`.
    completions: Vec<OverlappedCompletion>,
}

/// Monotonic per-operation id used to disambiguate reused heap addresses.
#[cfg(windows)]
fn next_op_id() -> u64 {
    static NEXT_OP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT_OP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Removes the pending marker for `(key, op_id)` only if it still matches;
/// returns `true` when removed. A stale completion carrying an old op id at a
/// reused address leaves the new operation's marker untouched.
#[cfg(windows)]
fn unreaped_remove(inner: &mut IocpBatchInner, key: usize, op_id: u64) -> bool {
    if inner.unreaped.get(&key) == Some(&op_id) {
        inner.unreaped.remove(&key);
        true
    } else {
        false
    }
}

/// Heap-owned state of one in-flight operation. `overlapped` is the first
/// field so its address is the key used by the completion port and by
/// `CancelIoEx`.
#[cfg(windows)]
struct OpState {
    overlapped: ffi::Overlapped,
    buffer: AlignedBuffer,
    index: usize,
    requested: usize,
    first_block: u64,
    op: Operation,
}

/// One entry in the engine's in-flight op map: the owning batch identity, the
/// unique operation id and the boxed operation state. The owner `Arc` and op
/// id are stored outside the kernel-written `OpState` so `cancel_batch_ops`
/// and completion routing can verify identity without creating references into
/// memory the kernel may still write.
#[cfg(windows)]
struct OpEntry {
    batch: std::sync::Arc<IocpBatchState>,
    op_id: u64,
    state: Box<OpState>,
}

#[cfg(windows)]
fn new_batch_state(capacity: usize) -> std::sync::Arc<IocpBatchState> {
    std::sync::Arc::new(IocpBatchState {
        inner: Mutex::new(IocpBatchInner {
            unreaped: HashMap::with_capacity(capacity),
            completions: Vec::with_capacity(capacity),
        }),
    })
}

#[cfg(windows)]
fn overlapped_for_offset(offset: u64) -> ffi::Overlapped {
    ffi::Overlapped {
        internal: 0,
        internal_high: 0,
        offset: offset as u32,
        offset_high: (offset >> 32) as u32,
        h_event: 0,
    }
}

#[cfg(windows)]
fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(windows)]
fn open_overlapped(path: &Path, create_new: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    if create_new {
        options.create_new(true);
    }
    // FILE_FLAG_OVERLAPPED: ReadFile/WriteFile use the OVERLAPPED offset and
    // report completion through the associated completion port.
    options.custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
    options.open(path)
}

#[cfg(windows)]
fn new_iocp_engine(
    path: PathBuf,
    blocks: u64,
    file: File,
) -> io::Result<std::sync::Arc<IocpEngine>> {
    let port = global_completion_port()?;
    // Dedicated synchronous handle for FlushFileBuffers. Opening it now (with
    // the default FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE share
    // mode) means flush() works even after the path is renamed or unlinked.
    let flush_file = OpenOptions::new().write(true).open(&path)?;
    let id = next_engine_id();
    let file_handle = file.as_raw_handle() as ffi::Handle;
    let engine = std::sync::Arc::new(IocpEngine {
        id,
        path,
        blocks,
        file,
        flush_file,
        ops: Mutex::new(HashMap::new()),
        #[cfg(test)]
        progress: (Mutex::new(0), std::sync::Condvar::new()),
        #[cfg(test)]
        completion_delay_ms: std::sync::atomic::AtomicU64::new(0),
        #[cfg(test)]
        deferred: Mutex::new(std::collections::VecDeque::new()),
    });
    // Associate the already-opened overlapped file handle with the shared
    // completion port; completions carry `id` as their completion key so the
    // reaper can route them to this engine. The returned handle is the same
    // port, not a new handle, so it is not wrapped separately.
    // SAFETY: file_handle is valid while `engine` owns the file, and `port` is
    // the live process-wide completion port.
    let associated =
        unsafe { ffi::CreateIoCompletionPort(file_handle, port, id as ffi::UlongPtr, 0) };
    if associated.is_null() {
        return Err(io::Error::last_os_error());
    }
    register_engine(&engine);
    Ok(engine)
}

#[cfg(windows)]
fn push_inline(state: &IocpBatchState, completion: OverlappedCompletion) {
    let mut inner = lock_unpoisoned(&state.inner);
    inner.completions.push(completion);
}

#[cfg(windows)]
fn submit_iocp(
    shared: &std::sync::Arc<IocpEngine>,
    op: Operation,
    requests: Vec<OverlappedRequest>,
) -> OverlappedBatch {
    let len = requests.len();
    if len == 0 {
        return OverlappedBatch {
            len: 0,
            op,
            completions: Vec::new(),
            pending: None,
        };
    }
    let state = new_batch_state(len);
    let handle = shared.file.as_raw_handle() as ffi::Handle;
    for request in requests {
        let OverlappedRequest {
            index,
            first_block,
            mut buffer,
        } = request;
        let count = buffer.blocks();
        let offset = match validate_request(first_block, count, shared.blocks, buffer.len()) {
            Ok(Some(offset)) => offset,
            Ok(None) => {
                push_inline(
                    &state,
                    OverlappedCompletion {
                        index,
                        buffer,
                        bytes_transferred: 0,
                        status: IoStatus::Success,
                    },
                );
                continue;
            }
            Err(status) => {
                push_inline(
                    &state,
                    OverlappedCompletion {
                        index,
                        buffer,
                        bytes_transferred: 0,
                        status,
                    },
                );
                continue;
            }
        };
        let requested = buffer.len();
        // Capture the data pointer before moving the buffer into the map-owned
        // box. The heap allocation of an `AlignedBuffer` never moves, and the
        // box keeps it alive until the completion packet is reaped.
        let data_ptr: *mut std::ffi::c_void = match op {
            Operation::Read => buffer.as_mut_ptr().cast(),
            Operation::Write => buffer.as_ptr() as *mut std::ffi::c_void,
        };
        let op_id = next_op_id();
        let mut boxed = Box::new(OpState {
            overlapped: overlapped_for_offset(offset),
            buffer,
            index,
            requested,
            first_block,
            op,
        });
        // SAFETY: `boxed` is a live Box; `addr_of_mut!` projects to its first
        // (`repr(C)`) field without creating a reference. The Box is stored in
        // `shared.ops` inside an `OpEntry` that also carries the owning batch
        // identity and unique op id, and is not moved out of its heap
        // allocation.
        let ov_ptr: *mut ffi::Overlapped = std::ptr::addr_of_mut!((*boxed).overlapped);
        let key = ov_ptr as usize;
        {
            let mut inner = lock_unpoisoned(&state.inner);
            // Tag the marker with this operation's unique id; if an old marker
            // at the same address were somehow still present, it is replaced
            // with the new id and the stale completion cannot remove it.
            inner.unreaped.insert(key, op_id);
        }
        {
            let mut ops = lock_unpoisoned(&shared.ops);
            let previous = ops.insert(
                key,
                OpEntry {
                    batch: std::sync::Arc::clone(&state),
                    op_id,
                    state: boxed,
                },
            );
            debug_assert!(previous.is_none());
        }
        let mut transferred: ffi::Dword = 0;
        // SAFETY: handle, data_ptr (valid for `requested` bytes until the
        // completion is reaped), ov_ptr (valid Box memory kept in
        // `shared.ops`) and &mut transferred are all valid for the call.
        let ok = unsafe {
            match op {
                Operation::Read => ffi::ReadFile(
                    handle,
                    data_ptr,
                    requested as ffi::Dword,
                    &mut transferred,
                    ov_ptr,
                ),
                Operation::Write => ffi::WriteFile(
                    handle,
                    data_ptr.cast_const(),
                    requested as ffi::Dword,
                    &mut transferred,
                    ov_ptr,
                ),
            }
        };
        if ok != 0 {
            // Completed synchronously (or queued); a completion packet is
            // still queued on the port, so the op stays in `shared.ops`.
            continue;
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(ffi::ERROR_IO_PENDING) {
            continue;
        }
        // Immediate failure: no completion packet will arrive. Reclaim the box
        // and record the failure inline.
        let failed = {
            let mut ops = lock_unpoisoned(&shared.ops);
            ops.remove(&key)
        };
        if let Some(failed) = failed {
            let OpEntry {
                batch,
                op_id,
                state: failed_state,
            } = failed;
            let index = failed_state.index;
            let requested = failed_state.requested;
            let first_block = failed_state.first_block;
            let status = IoStatus::IoError {
                os_code: err.raw_os_error(),
                message: format!(
                    "overlapped {op} of {requested} byte(s) at block {first_block} failed to start: {err}"
                ),
            };
            // Remove the marker and free the box while holding the owning
            // batch's lock. A concurrent submit of the same batch blocks on
            // this lock before inserting a new marker, so a reused address
            // cannot collide with the stale removal; the unique op id checks
            // the marker even if another batch reuses the address.
            let mut inner = lock_unpoisoned(&batch.inner);
            let removed = unreaped_remove(&mut inner, key, op_id);
            debug_assert!(removed);
            let OpState { buffer, .. } = *failed_state;
            inner.completions.push(OverlappedCompletion {
                index,
                buffer,
                bytes_transferred: 0,
                status,
            });
        }
    }
    // Move any inline completions into the batch handle immediately so
    // `completions().len() + remaining() == len()` holds from the start. Take
    // the completions and compute `complete` under one lock so a concurrent
    // waiter cannot route a completion between the two steps.
    let (mut completions, complete) = {
        let mut inner = lock_unpoisoned(&state.inner);
        let completions = std::mem::take(&mut inner.completions);
        (completions, inner.unreaped.is_empty())
    };
    if complete {
        completions.sort_by_key(|c| c.index);
        OverlappedBatch {
            len,
            op,
            completions,
            pending: None,
        }
    } else {
        OverlappedBatch {
            len,
            op,
            completions,
            pending: Some(PendingIocp {
                shared: std::sync::Arc::clone(shared),
                state,
            }),
        }
    }
}

/// Converts one dequeued completion (entry already removed from the engine's
/// op map) into a status and pushes it into its owning batch's completion
/// queue. `error_code` is `None` for a successful completion, or the raw
/// Windows error code from `GetQueuedCompletionStatus`.
#[cfg(windows)]
fn deliver_completion(
    engine: &IocpEngine,
    key: usize,
    entry: OpEntry,
    bytes: ffi::Dword,
    error_code: Option<i32>,
) {
    #[cfg(not(test))]
    let _ = engine;
    // Use the owning batch and unique op id recorded in the map entry (not
    // identity derived from the raw pointer) so completion routing cannot be
    // confused by address reuse.
    let OpEntry {
        batch,
        op_id,
        state: op_state,
    } = entry;
    let index = op_state.index;
    let requested = op_state.requested;
    let first_block = op_state.first_block;
    let op = op_state.op;
    let transferred = bytes as usize;
    let status = match error_code {
        None => {
            if transferred == requested {
                IoStatus::Success
            } else if transferred > requested {
                IoStatus::IoError {
                    os_code: None,
                    message: format!(
                        "OS reported {transferred} byte(s) transferred for a {requested}-byte overlapped {op} at block {first_block}"
                    ),
                }
            } else if op == Operation::Read {
                IoStatus::IoError {
                    os_code: if transferred == 0 {
                        Some(ffi::ERROR_HANDLE_EOF)
                    } else {
                        None
                    },
                    message: format!(
                        "unexpected end of container file: overlapped read of {requested} byte(s) at block {first_block} transferred only {transferred} byte(s)"
                    ),
                }
            } else {
                IoStatus::IoError {
                    os_code: None,
                    message: format!(
                        "short overlapped write at block {first_block}: {transferred} of {requested} byte(s) written"
                    ),
                }
            }
        }
        Some(code) => {
            let err = io::Error::from_raw_os_error(code);
            let message = if code == ffi::ERROR_HANDLE_EOF {
                format!(
                    "unexpected end of container file: overlapped read of {requested} byte(s) at block {first_block} failed: {err}"
                )
            } else {
                format!(
                    "overlapped {op} of {requested} byte(s) at block {first_block} failed: {err}"
                )
            };
            IoStatus::IoError {
                os_code: Some(code),
                message,
            }
        }
    };
    // Lock the owning batch and remove this operation's `(key, op_id)` marker
    // BEFORE dropping the boxed OpState (which frees address `key`). Because
    // the lock is held across marker removal, box deallocation and completion
    // publication, a concurrent submit of the same batch that reuses the freed
    // address cannot insert its new marker until the old one is gone, and the
    // unique op id prevents a stale removal from matching a newer marker.
    let mut inner = lock_unpoisoned(&batch.inner);
    let was_present = unreaped_remove(&mut inner, key, op_id);
    debug_assert!(was_present);
    let OpState { buffer, .. } = *op_state;
    inner.completions.push(OverlappedCompletion {
        index,
        buffer,
        bytes_transferred: transferred,
        status,
    });
    drop(inner);
    #[cfg(test)]
    {
        let mut completed = lock_unpoisoned(&engine.progress.0);
        *completed = completed.wrapping_add(1);
        engine.progress.1.notify_all();
    }
}

/// `cfg(test)` hook that simulates a slow completion engine: a dequeued
/// packet for a delayed engine is held here until `ready_at` instead of being
/// routed immediately, without blocking the shared completion port (so fast
/// engines on other links keep progressing).
#[cfg(all(test, windows))]
struct DeferredCompletion {
    key: usize,
    entry: OpEntry,
    bytes: ffi::Dword,
    error_code: Option<i32>,
    ready_at: std::time::Instant,
}

/// Routes any deferred completion whose release time has passed. Returns
/// `true` if one was delivered.
#[cfg(all(test, windows))]
fn flush_ready_deferred() -> bool {
    let now = std::time::Instant::now();
    let engines: Vec<std::sync::Arc<IocpEngine>> = {
        let registry = lock_unpoisoned(engine_registry());
        registry
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect()
    };
    for engine in engines {
        let item = {
            let mut deferred = lock_unpoisoned(&engine.deferred);
            match deferred.front() {
                Some(front) if front.ready_at <= now => deferred.pop_front(),
                _ => None,
            }
        };
        if let Some(item) = item {
            deliver_completion(&engine, item.key, item.entry, item.bytes, item.error_code);
            return true;
        }
    }
    false
}

/// Dequeues at most one completion packet from the process-wide completion
/// port and routes it to its owning engine/batch (selected by the completion
/// key, the engine id). Returns `true` if a packet was processed, `false` on
/// timeout or a stale / unknown packet.
#[cfg(windows)]
fn pump_one(timeout_ms: u32) -> bool {
    #[cfg(test)]
    if flush_ready_deferred() {
        return true;
    }
    let Ok(port) = global_completion_port() else {
        return false;
    };
    let mut bytes: ffi::Dword = 0;
    let mut completion_key: ffi::UlongPtr = 0;
    let mut overlapped: *mut ffi::Overlapped = std::ptr::null_mut();
    // SAFETY: the port handle is valid for the process lifetime, and all
    // out-pointers are valid stack locations.
    let ok = unsafe {
        ffi::GetQueuedCompletionStatus(
            port,
            &mut bytes,
            &mut completion_key,
            &mut overlapped,
            timeout_ms,
        )
    };
    // Read GetLastError immediately, before any other OS call can overwrite it.
    let error_code = if ok == 0 {
        Some(io::Error::last_os_error().raw_os_error().unwrap_or(0))
    } else {
        None
    };
    if overlapped.is_null() {
        // Timeout or a completion-port level failure: nothing was dequeued.
        return false;
    }
    let Some(engine) = lookup_engine(completion_key) else {
        // The owning engine was already dropped (cannot happen for a live op,
        // because pending batches keep the engine Arc alive).
        return false;
    };
    let key = overlapped as usize;
    let removed = {
        let mut ops = lock_unpoisoned(&engine.ops);
        ops.remove(&key)
    };
    let Some(entry) = removed else {
        // Defensive: stale/duplicate packet without an op-map entry.
        return false;
    };
    #[cfg(test)]
    {
        let delay_ms = engine
            .completion_delay_ms
            .load(std::sync::atomic::Ordering::Relaxed);
        if delay_ms > 0 {
            let mut deferred = lock_unpoisoned(&engine.deferred);
            deferred.push_back(DeferredCompletion {
                key,
                entry,
                bytes,
                error_code,
                ready_at: std::time::Instant::now() + std::time::Duration::from_millis(delay_ms),
            });
            return false;
        }
    }
    deliver_completion(&engine, key, entry, bytes, error_code);
    true
}

/// Blocks until every op of `state` has been reaped from the completion port.
#[cfg(windows)]
fn wait_pending(state: &IocpBatchState) {
    loop {
        let empty = lock_unpoisoned(&state.inner).unreaped.is_empty();
        if empty {
            return;
        }
        pump_one(PUMP_TIMEOUT_MS);
    }
}

/// Filters candidate `(op address, op id)` markers to those whose op-map entry
/// is owned by `state` with the same unique `op_id` (identity check, not just
/// key presence).
///
/// A batch's `unreaped` map can briefly contain a stale marker after another
/// thread dequeued that op's completion (removing the op-map entry) but before
/// it removed the marker from `unreaped`. If the allocator reuses the address
/// for a new op (of the same or another batch), a key-presence check alone
/// would cancel the wrong live I/O. Comparing both the owning `Arc` identity
/// and the operation's unique id rejects such reused addresses.
#[cfg(windows)]
fn owned_pending_ptrs(
    ops: &HashMap<usize, OpEntry>,
    state: &std::sync::Arc<IocpBatchState>,
    pending: &[(usize, u64)],
) -> Vec<usize> {
    let mut owned = Vec::new();
    for &(ptr, op_id) in pending {
        if let Some(entry) = ops.get(&ptr) {
            if entry.op_id == op_id && std::sync::Arc::ptr_eq(&entry.batch, state) {
                owned.push(ptr);
            }
        }
    }
    owned
}

/// Calls `CancelIoEx` for every still-pending op of `state` whose box is still
/// present in the engine's op map *and* owned by this batch with the same
/// operation id.
///
/// The op map lock is held across the ownership check and the `CancelIoEx`
/// calls so a concurrent reaper cannot remove and free a box whose address we
/// pass to the kernel.
#[cfg(windows)]
fn cancel_batch_ops(shared: &IocpEngine, state: &std::sync::Arc<IocpBatchState>) {
    let pending: Vec<(usize, u64)> = {
        let inner = lock_unpoisoned(&state.inner);
        inner
            .unreaped
            .iter()
            .map(|(&ptr, &op_id)| (ptr, op_id))
            .collect()
    };
    if pending.is_empty() {
        return;
    }
    let ops = lock_unpoisoned(&shared.ops);
    let owned = owned_pending_ptrs(&ops, state, &pending);
    let handle = shared.file.as_raw_handle() as ffi::Handle;
    // `ops` stays locked until all CancelIoEx calls finish; references into
    // entries from `owned_pending_ptrs` have been dropped (only usize keys
    // remain), so no `&OpState` exists while the kernel may write to a live op.
    for ptr in owned {
        // SAFETY: the pointer is the address of a live Box<OpState>'s
        // OVERLAPPED field owned by `state`; holding the `ops` lock prevents
        // `pump_one` from removing (and freeing) it during the call. Failure
        // (for example ERROR_NOT_FOUND when the op already completed) is
        // harmless: its completion packet is already queued or will arrive
        // normally.
        let _ = unsafe { ffi::CancelIoEx(handle, ptr as *mut ffi::Overlapped) };
    }
    drop(ops);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_request_enforces_range_length_and_offset_limits() {
        const BLOCK: u64 = BLOCK_SIZE as u64;
        // Valid one-block request.
        assert_eq!(validate_request(0, 1, 16, BLOCK_SIZE), Ok(Some(0)));
        assert_eq!(
            validate_request(15, 1, 16, BLOCK_SIZE),
            Ok(Some(15 * BLOCK))
        );
        // Zero-block no-op inside/at the capacity boundary; out of bounds beyond.
        assert_eq!(validate_request(0, 0, 16, 0), Ok(None));
        assert_eq!(validate_request(16, 0, 16, 0), Ok(None));
        assert!(validate_request(17, 0, 16, 0).is_err());
        // Out-of-range and multi-block crossing the end.
        for (first, count) in [(16, 1), (14, 3), (u64::MAX, 1)] {
            let err = validate_request(first, count, 16, BLOCK_SIZE).unwrap_err();
            assert!(err.is_error());
            assert_eq!(err.os_code(), None);
            assert!(err.message().unwrap().contains("outside"), "{err}");
        }
        // Transfer length limit is u32::MAX bytes (not 4 GiB total offset).
        // On 32-bit targets usize cannot exceed u32::MAX, so the >u32::MAX
        // length case only exists on 64-bit targets.
        assert!(validate_request(0, 1, 16, u32::MAX as usize).is_ok());
        #[cfg(target_pointer_width = "64")]
        {
            let too_long = usize::try_from(u32::MAX as u64 + 1).expect("u32::MAX + 1 fits usize");
            let err = validate_request(3, 1, 16, too_long).unwrap_err();
            match &err {
                IoStatus::IoError { os_code, message } => {
                    assert_eq!(*os_code, None);
                    assert!(
                        message.contains("exceeds the 32-bit ReadFile/WriteFile length limit"),
                        "{message}"
                    );
                    assert!(message.contains("block 3"), "{message}");
                }
                other => panic!("expected inline IoError, got {other}"),
            }
        }
        #[cfg(target_pointer_width = "32")]
        {
            // On 32-bit, validate_request cannot receive a length larger than
            // u32::MAX; the boundary length itself is accepted.
            assert!(validate_request(3, 1, 16, u32::MAX as usize).is_ok());
        }
        // A first_block * 4096 overflow is reported as out of bounds even when
        // the block range itself fits in a (hypothetical) u64::MAX capacity.
        let huge_first = u64::MAX / 2;
        let err = validate_request(huge_first, 1, u64::MAX, BLOCK_SIZE).unwrap_err();
        assert!(err.is_error());
        assert!(err.message().unwrap().contains("outside"), "{err}");
    }

    #[test]
    fn status_to_backend_result_preserves_os_code_and_kind() {
        assert_eq!(status_to_backend_result(IoStatus::Success), Ok(()));
        let err = status_to_backend_result(IoStatus::IoError {
            os_code: Some(38),
            message: "eof".into(),
        })
        .unwrap_err();
        assert_eq!(err.kind, BackendErrorKind::Io);
        assert_eq!(err.os_code, Some(38));
        assert_eq!(err.message, "eof");
        let err = status_to_backend_result(IoStatus::IoError {
            os_code: Some(87),
            message: "bad arg".into(),
        })
        .unwrap_err();
        assert_eq!(err.kind, BackendErrorKind::InvalidArgument);
        assert_eq!(err.os_code, Some(87));
        let err = status_to_backend_result(IoStatus::IoError {
            os_code: None,
            message: "short".into(),
        })
        .unwrap_err();
        assert_eq!(err.kind, BackendErrorKind::Io);
        assert_eq!(err.os_code, None);
        let err = status_to_backend_result(IoStatus::Pending).unwrap_err();
        assert_eq!(err.kind, BackendErrorKind::InvalidArgument);
    }

    #[cfg(windows)]
    #[test]
    fn overlapped_offset_encodes_full_64_bit_offsets() {
        let low = overlapped_for_offset(0x2345_6789);
        assert_eq!((low.offset, low.offset_high), (0x2345_6789, 0));
        // 32-bit truncation would alias this to 0x4000_0000; high bits must be kept.
        let five_gib = 5u64 * 1024 * 1024 * 1024;
        let high = overlapped_for_offset(five_gib);
        assert_eq!((high.offset, high.offset_high), (0x4000_0000, 1));
        let max = overlapped_for_offset(u64::MAX);
        assert_eq!((max.offset, max.offset_high), (u32::MAX, u32::MAX));
        assert_eq!(max.h_event, 0);
    }

    #[cfg(windows)]
    fn fake_entry(batch: &std::sync::Arc<IocpBatchState>, op_id: u64) -> OpEntry {
        OpEntry {
            batch: std::sync::Arc::clone(batch),
            op_id,
            state: Box::new(OpState {
                overlapped: overlapped_for_offset(0),
                buffer: AlignedBuffer::empty(),
                index: 0,
                requested: 0,
                first_block: 0,
                op: Operation::Read,
            }),
        }
    }

    #[cfg(windows)]
    #[test]
    fn cancel_ownership_filter_rejects_reused_op_address() {
        // Simulate the ABA scenario deterministically: batch A's `unreaped`
        // map still holds address 0x1000 / op id 1 (its completion was removed
        // from the map by a reaper that has not yet updated A), while a new op
        // for batch C with op id 10 now lives at 0x1000 in the op map.
        let batch_a = new_batch_state(4);
        let batch_c = new_batch_state(4);
        lock_unpoisoned(&batch_a.inner).unreaped.insert(0x1000, 1);
        lock_unpoisoned(&batch_c.inner).unreaped.insert(0x1000, 10);
        let mut ops: HashMap<usize, OpEntry> = HashMap::new();
        ops.insert(0x1000, fake_entry(&batch_c, 10));
        let pending_a: Vec<(usize, u64)> = lock_unpoisoned(&batch_a.inner)
            .unreaped
            .iter()
            .map(|(&ptr, &op_id)| (ptr, op_id))
            .collect();
        assert!(
            owned_pending_ptrs(&ops, &batch_a, &pending_a).is_empty(),
            "reused address owned by batch C must not be cancelled for batch A"
        );
        let pending_c = vec![(0x1000usize, 10u64)];
        assert_eq!(owned_pending_ptrs(&ops, &batch_c, &pending_c), vec![0x1000]);

        // Once the same address really is batch A's op (matching op id), it is
        // selected; a mixed map returns only entries owned by the queried
        // batch with the matching op id.
        ops.insert(0x2000, fake_entry(&batch_a, 20));
        ops.insert(0x3000, fake_entry(&batch_c, 30));
        let candidates = vec![
            (0x1000usize, 1u64),
            (0x2000, 20),
            (0x3000, 30),
            (0x4000, 40),
        ];
        assert_eq!(
            owned_pending_ptrs(&ops, &batch_a, &candidates),
            vec![0x2000]
        );
        assert_eq!(
            owned_pending_ptrs(&ops, &batch_c, &candidates),
            vec![0x3000]
        );

        // Same-batch, same-address reuse: the new op at 0x2000 has id 21; a
        // stale candidate carrying old id 20 must neither cancel nor remove
        // the new op's marker.
        ops.insert(0x2000, fake_entry(&batch_a, 21));
        assert!(owned_pending_ptrs(&ops, &batch_a, &[(0x2000, 20)]).is_empty());
        assert_eq!(
            owned_pending_ptrs(&ops, &batch_a, &[(0x2000, 21)]),
            vec![0x2000]
        );

        // Id-tagged `unreaped` bookkeeping is collision-safe: a stale removal
        // with an old id cannot delete a new marker at the same address, and a
        // newer insert overwrites a stale marker with its own id.
        let state = new_batch_state(4);
        {
            let mut inner = lock_unpoisoned(&state.inner);
            inner.unreaped.insert(0x5000, 1);
            assert!(!unreaped_remove(&mut inner, 0x5000, 2));
            assert_eq!(inner.unreaped.get(&0x5000), Some(&1));

            inner.unreaped.insert(0x5000, 2);
            assert!(
                !unreaped_remove(&mut inner, 0x5000, 1),
                "stale completion id must not remove the new op marker"
            );
            assert_eq!(inner.unreaped.get(&0x5000), Some(&2));

            assert!(unreaped_remove(&mut inner, 0x5000, 2));
            assert!(!inner.unreaped.contains_key(&0x5000));
            assert!(inner.unreaped.is_empty());
        }
    }

    struct TestPath(PathBuf);

    impl TestPath {
        fn new(tag: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let dir = std::env::temp_dir().join("loki-io-overlapped-unit-tests");
            std::fs::create_dir_all(&dir).expect("create temp dir");
            let unique = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = dir.join(format!("{tag}-{}-{unique}.bin", std::process::id()));
            let _ = std::fs::remove_file(&path);
            Self(path)
        }
    }

    impl Drop for TestPath {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[cfg(windows)]
    #[test]
    fn injected_iocp_setup_failure_falls_back_to_sync_engine() {
        let tmp = TestPath::new("injected-fallback");
        let failing =
            |_path: PathBuf, _blocks: u64, _file: File| -> io::Result<std::sync::Arc<IocpEngine>> {
                Err(io::Error::other("injected IOCP setup failure"))
            };
        // create_with_factory: the file is created and sized through the
        // overlapped handle first, then the failing factory triggers fallback.
        let file =
            OverlappedFile::create_with_factory(tmp.0.clone(), 8, OverlappedEngine::Auto, &failing)
                .expect("create with injected failure should fall back");
        assert!(!file.is_native_iocp());
        assert!(file.is_unbuffered());
        let mut data = AlignedBuffer::new_blocks(1);
        data.fill(0x5A);
        let completions = file
            .submit(
                Operation::Write,
                vec![OverlappedRequest {
                    index: 0,
                    first_block: 3,
                    buffer: data.clone(),
                }],
            )
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
        assert_eq!(completions[0].bytes_transferred, BLOCK_SIZE);
        let completions = file
            .submit(
                Operation::Read,
                vec![OverlappedRequest {
                    index: 0,
                    first_block: 3,
                    buffer: AlignedBuffer::new_blocks(1),
                }],
            )
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
        assert_eq!(completions[0].buffer, data);
        drop(file);

        // open_with_factory falls back on the same injected failure and reads
        // the existing data through the synchronous engine.
        let file =
            OverlappedFile::open_with_factory(tmp.0.clone(), OverlappedEngine::Auto, &failing)
                .expect("open with injected failure should fall back");
        assert!(!file.is_native_iocp());
        let completions = file
            .submit(
                Operation::Read,
                vec![OverlappedRequest {
                    index: 0,
                    first_block: 3,
                    buffer: AlignedBuffer::new_blocks(1),
                }],
            )
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
        assert_eq!(completions[0].buffer, data);
        drop(file);

        // Explicit SyncFallback constructors never call the factory.
        let forced = OverlappedFile::open_with_engine(&tmp.0, OverlappedEngine::SyncFallback)
            .expect("forced sync fallback open");
        assert!(!forced.is_native_iocp());
        let reopened = OverlappedFile::open_or_create_with_factory(
            tmp.0.clone(),
            8,
            OverlappedEngine::Auto,
            &failing,
        )
        .expect("open_or_create with injected failure should fall back");
        assert!(!reopened.is_native_iocp());
        assert_eq!(reopened.block_count(), 8);
    }

    /// Portable unit test for the synchronous fallback engine (also exercises
    /// the forced `SyncFallback` path on Windows): submit completes inline,
    /// completions are sorted, invalid/zero-block requests are reported inline,
    /// and `poll`/`wait`/`cancel` agree.
    #[test]
    fn sync_fallback_completes_inline_with_sorted_statuses() {
        let tmp = TestPath::new("sync-fallback-unit");
        let file = OverlappedFile::create_with_engine(&tmp.0, 8, OverlappedEngine::SyncFallback)
            .expect("create sync fallback");
        assert!(!file.is_native_iocp());
        assert_eq!(file.is_unbuffered(), cfg!(windows));
        let mut batch = file.submit(
            Operation::Read,
            vec![
                OverlappedRequest {
                    index: 2,
                    first_block: 0,
                    buffer: AlignedBuffer::new_blocks(1),
                },
                OverlappedRequest {
                    index: 0,
                    first_block: 9,
                    buffer: AlignedBuffer::new_blocks(1),
                },
                OverlappedRequest {
                    index: 1,
                    first_block: 0,
                    buffer: AlignedBuffer::empty(),
                },
            ],
        );
        assert!(batch.is_complete());
        assert_eq!(batch.remaining(), 0);
        assert_eq!(batch.completions().len() + batch.remaining(), batch.len());
        assert!(batch.poll());
        let completions = batch.completions();
        assert_eq!(completions.len(), 3);
        assert_eq!(
            completions.iter().map(|c| c.index).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        match &completions[0].status {
            IoStatus::IoError {
                os_code: None,
                message,
            } => assert!(message.contains("outside"), "{message}"),
            other => panic!("expected out-of-range IoError, got {other}"),
        }
        assert_eq!(completions[0].buffer.blocks(), 1);
        assert_eq!(completions[1].status, IoStatus::Success);
        assert_eq!(completions[1].bytes_transferred, 0);
        assert_eq!(completions[1].buffer.blocks(), 0);
        assert_eq!(completions[2].status, IoStatus::Success);
        assert_eq!(completions[2].bytes_transferred, BLOCK_SIZE);
        assert!(completions[2].buffer.iter().all(|&b| b == 0));
        // Repeated poll/wait/cancel on the already-complete batch are stable.
        assert!(batch.poll());
        assert_eq!(batch.wait().len(), 3);
        assert_eq!(batch.cancel().len(), 3);
        assert_eq!(batch.remaining(), 0);
    }

    /// Deterministic regression for partial-completion visibility: a batch
    /// with inline completions plus delayed kernel completions returns `false`
    /// from `poll()` while still exposing the inline partials through
    /// `completions()`, maintaining `completions().len() + remaining() == len()`.
    #[cfg(windows)]
    #[test]
    fn poll_false_exposes_partial_inline_and_delayed_completions() {
        let tmp = TestPath::new("partial-unit");
        let file = OverlappedFile::create(&tmp.0, 8).expect("create");
        assert!(file.is_native_iocp());
        file.test_set_completion_delay_ms(40);
        let mut batch = file.submit(
            Operation::Read,
            vec![
                OverlappedRequest {
                    index: 0,
                    first_block: 0,
                    buffer: AlignedBuffer::empty(),
                }, // inline zero-block success
                OverlappedRequest {
                    index: 1,
                    first_block: 9,
                    buffer: AlignedBuffer::new_blocks(1),
                }, // inline out-of-range error
                OverlappedRequest {
                    index: 2,
                    first_block: 0,
                    buffer: AlignedBuffer::new_blocks(1),
                }, // delayed kernel read
                OverlappedRequest {
                    index: 3,
                    first_block: 1,
                    buffer: AlignedBuffer::new_blocks(1),
                }, // delayed kernel read
            ],
        );
        assert_eq!(batch.len(), 4);
        assert!(!batch.is_complete());
        assert_eq!(
            batch.completions().len(),
            2,
            "inline completions must be visible at submit"
        );
        assert_eq!(batch.remaining(), 2);
        assert_eq!(batch.completions().len() + batch.remaining(), 4);
        // Delayed kernel completions cannot be ready yet: poll must return
        // false while still exposing the two inline partial completions.
        assert!(
            !batch.poll(),
            "poll must be false while the two kernel reads are delayed"
        );
        assert_eq!(batch.completions().len(), 2);
        assert_eq!(batch.remaining(), 2);
        assert_eq!(batch.completions().len() + batch.remaining(), 4);
        assert!(!batch.is_complete());
        // Release the delayed completions and wait; all four appear sorted
        // without loss or duplication.
        file.test_flush_deferred_now();
        let _ = batch.wait();
        assert!(batch.is_complete());
        assert_eq!(batch.remaining(), 0);
        let completions = batch.completions();
        assert_eq!(completions.len(), 4);
        assert_eq!(
            completions.iter().map(|c| c.index).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        assert_eq!(completions[0].status, IoStatus::Success);
        assert_eq!(completions[0].bytes_transferred, 0);
        assert!(completions[1].status.is_error());
        for completion in &completions[2..] {
            assert_eq!(completion.status, IoStatus::Success);
            assert_eq!(completion.bytes_transferred, BLOCK_SIZE);
        }
    }

    /// Engine registry entries are held weakly and pruned: creating/dropping
    /// many engines does not grow the registry forever, stale ids look up as
    /// `None` and a lookup of a dropped engine removes its entry.
    #[cfg(windows)]
    #[test]
    fn engine_registry_prunes_expired_entries_and_ignores_stale_ids() {
        fn engine_id(file: &OverlappedFile) -> Option<usize> {
            match &file.engine {
                WindowsEngine::Iocp(shared) => Some(shared.id),
                WindowsEngine::Sync(_) => None,
            }
        }
        let mut old_ids = Vec::new();
        for i in 0..24 {
            let tmp = TestPath::new(&format!("registry-prune-{i}"));
            let file = OverlappedFile::create(&tmp.0, 4).expect("create engine");
            assert!(file.is_native_iocp());
            old_ids.push(engine_id(&file).expect("native engine id"));
            drop(file);
        }
        // Registering a new engine prunes expired weak entries (including all
        // dropped engines above).
        let probe_path = TestPath::new("registry-probe");
        let probe = OverlappedFile::create(&probe_path.0, 4).expect("create probe");
        let probe_id = engine_id(&probe).expect("probe engine id");
        {
            let registry = lock_unpoisoned(engine_registry());
            for id in &old_ids {
                assert!(
                    !registry.contains_key(id),
                    "expired engine {id} was not pruned"
                );
            }
            assert!(registry.contains_key(&probe_id));
        }
        assert!(lookup_engine(probe_id).is_some());
        // Unknown completion keys are ignored.
        assert!(lookup_engine(usize::MAX).is_none());
        assert!(lookup_engine(old_ids[0]).is_none());
        drop(probe);
        // Looking up a dropped engine returns None and removes the stale entry.
        assert!(lookup_engine(probe_id).is_none());
        {
            let registry = lock_unpoisoned(engine_registry());
            assert!(
                !registry.contains_key(&probe_id),
                "stale registry entry was not removed by lookup"
            );
        }
    }
}
