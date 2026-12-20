//! Native Windows overlapped / I/O-completion-port (IOCP) block I/O.
//!
//! [`OverlappedFile`] opens a preallocated container file with
//! `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, associates the file handle
//! with a private I/O completion port and issues positional `ReadFile` /
//! `WriteFile` calls with explicit `OVERLAPPED` byte offsets. Unlike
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
//!   before submission; out-of-range blocks, oversized transfers and immediate
//!   OS failures become per-request [`IoStatus::IoError`] completions instead
//!   of failing the whole batch.
//! * [`OverlappedBatch`] — owns the in-flight buffers until `wait`, `poll`,
//!   `cancel` or `Drop` collects every completion. `wait()` blocks until every
//!   request has completed and returns completions sorted by caller index;
//!   `poll()` reaps whatever is ready without blocking; `cancel()` calls
//!   `CancelIoEx` for the still-pending requests of this batch (and only this
//!   batch) and waits for the cancellation completions.
//! * [`BlockBackend`] is implemented as a synchronous convenience wrapper
//!   (useful for single-request reads such as direct page fetches).
//!
//! # Safety invariants (Windows implementation)
//!
//! * **Stable `OVERLAPPED` + buffer storage.** Every in-flight request is a
//!   `Box<OpState>` whose first field is a `#[repr(C)] OVERLAPPED` layout
//!   matching the Win32 `OVERLAPPED` struct (32 bytes on 64-bit, 20 bytes on
//!   32-bit; checked with compile-time assertions). The box lives in a
//!   `HashMap<usize, Box<OpState>>` inside the shared engine state from before
//!   the `ReadFile`/`WriteFile` call until its completion packet has been
//!   dequeued with `GetQueuedCompletionStatus`. The kernel therefore never
//!   writes into freed memory and the owned `AlignedBuffer` is never accessed
//!   from safe Rust while I/O is in progress (it is moved into the box, not
//!   borrowed).
//! * **Exactly one completion per submitted operation.** The file handle is
//!   associated with the completion port without
//!   `FILE_SKIP_COMPLETION_PORT_ON_SUCCESS`, so both an immediate success
//!   (`ReadFile` returns `TRUE`) and `ERROR_IO_PENDING` (997) queue exactly one
//!   completion packet. A call that fails with any other error queues no
//!   packet; the submitting thread reclaims that box and records the error
//!   inline. A zero-block request completes inline without calling the OS.
//! * **Ownership until reaping.** `OverlappedBatch` holds an `Arc` to the
//!   shared engine state (keeping the file handle and completion port open)
//!   and to its completion bookkeeping. Dropping a batch cancels only its own
//!   still-pending operations, drains every outstanding completion and only
//!   then releases the buffers; it never closes the handle or frees a box
//!   while the kernel may still reference it.
//! * **Cancellation safety.** `CancelIoEx(handle, overlapped)` is called for
//!   pointers that are still present in the engine's op map while holding the
//!   map lock, so a concurrent reaper cannot free the `Box<OpState>` in
//!   between. Cancelled operations complete with `ERROR_OPERATION_ABORTED`
//!   (995) and are reported as `IoStatus::IoError { os_code: Some(995), .. }`.
//! * **Error handling.** `GetLastError` is read immediately after a failed
//!   `GetQueuedCompletionStatus` / `ReadFile` / `WriteFile`. Successful reads
//!   or writes that transfer fewer bytes than requested are reported as
//!   `IoError` (`ERROR_HANDLE_EOF` = 38 for a zero-byte / EOF read, a
//!   descriptive short-read / short-write error otherwise) so container
//!   semantics match `AlignedFile`'s exact-read / exact-write contract.
//!
//! # Fallback
//!
//! On non-Windows targets, or on Windows if creating or associating the
//! completion port fails, `OverlappedFile` falls back to the synchronous
//! [`AlignedFile`] engine: `submit` performs the requests inline and returns a
//! batch whose completions are already available. The API and statuses are
//! identical; only the asynchronous overlap is lost. [`OverlappedFile::is_native_iocp`]
//! reports which engine is active.
//!
//! # Scope
//!
//! Like `AlignedFile`, this operates on an ordinary container file inside a
//! mounted filesystem. It does not open raw volumes or physical drives and
//! does not use a kernel driver or GPU NVMe doorbells.

#[cfg(windows)]
use std::collections::{HashMap, HashSet};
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
use crate::file::{AlignedFile, AlignedFileError, FILE_FLAG_NO_BUFFERING};
use crate::status::{IoStatus, Operation};
use crate::BLOCK_SIZE;

/// Windows `FILE_FLAG_OVERLAPPED` flag (`0x4000_0000`): the file handle is
/// opened for asynchronous I/O with explicit `OVERLAPPED` offsets.
pub const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;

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
    /// FILE_FLAG_OVERLAPPED` and associated with a completion port. If the
    /// completion port cannot be created the call falls back to a synchronous
    /// unbuffered [`AlignedFile`] (check [`is_native_iocp`](Self::is_native_iocp)).
    pub fn create(path: impl AsRef<Path>, blocks: u64) -> Result<Self, AlignedFileError> {
        let path = path.as_ref().to_path_buf();
        let len = checked_byte_len(blocks)?;
        #[cfg(windows)]
        {
            let file = open_overlapped(&path, true)?;
            file.set_len(len)?;
            match new_iocp_engine(path.clone(), blocks, file) {
                Ok(shared) => Ok(Self {
                    path,
                    blocks,
                    engine: WindowsEngine::Iocp(shared),
                }),
                Err(_) => {
                    // Fallback after the file was created and sized: open it
                    // through the synchronous unbuffered engine.
                    let fallback = AlignedFile::open(&path)?;
                    Ok(Self {
                        path,
                        blocks: fallback.block_count(),
                        engine: WindowsEngine::Sync(fallback),
                    })
                }
            }
        }
        #[cfg(not(windows))]
        {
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
        let path = path.as_ref().to_path_buf();
        #[cfg(windows)]
        {
            let file = open_overlapped(&path, false)?;
            let len = file.metadata()?.len();
            if len % BLOCK_SIZE as u64 != 0 {
                return Err(AlignedFileError::InvalidSize { len });
            }
            let blocks = len / BLOCK_SIZE as u64;
            match new_iocp_engine(path.clone(), blocks, file) {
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
        #[cfg(not(windows))]
        {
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
        let path = path.as_ref().to_path_buf();
        let expected = checked_byte_len(blocks)?;
        #[cfg(windows)]
        {
            match open_overlapped(&path, false) {
                Ok(file) => {
                    let len = file.metadata()?.len();
                    if len != expected {
                        return Err(AlignedFileError::SizeMismatch {
                            expected,
                            actual: len,
                        });
                    }
                    match new_iocp_engine(path.clone(), blocks, file) {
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
                    match new_iocp_engine(path.clone(), blocks, file) {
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
        #[cfg(not(windows))]
        {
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
                // Flush through a synchronous handle to the same container.
                // Unbuffered writes bypass the OS cache, so this is only an
                // explicit durability barrier; call it after pending batches
                // have been waited on.
                let file = OpenOptions::new()
                    .write(true)
                    .open(&shared.path)
                    .map_err(BackendError::io)?;
                file.sync_all().map_err(BackendError::io)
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

    /// Number of requests whose completion has not yet been collected from the
    /// kernel / completion port into this handle (`0` after `wait`, `poll`
    /// returning `true`, or `cancel`).
    pub fn remaining(&self) -> usize {
        #[cfg(windows)]
        if let Some(pending) = &self.pending {
            return lock_unpoisoned(&pending.state.inner).unreaped.len();
        }
        0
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
    /// on the completion port (routing them to their owning batches) and
    /// returns `true` if this batch is now complete.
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
                if !pump_one(&pending.shared, 0) {
                    break;
                }
            }
            let mut inner = lock_unpoisoned(&pending.state.inner);
            if !inner.unreaped.is_empty() {
                drop(inner);
                self.pending = Some(pending);
                return false;
            }
            let mut completions = std::mem::take(&mut inner.completions);
            drop(inner);
            completions.sort_by_key(|c| c.index);
            self.completions = completions;
            true
        }
        #[cfg(not(windows))]
        {
            true
        }
    }

    /// Blocks until every request in this batch has completed, collecting all
    /// completions in caller-index order.
    pub fn wait(&mut self) -> &[OverlappedCompletion] {
        #[cfg(windows)]
        if let Some(pending) = self.pending.take() {
            wait_pending(&pending.shared, &pending.state);
            let mut inner = lock_unpoisoned(&pending.state.inner);
            let mut completions = std::mem::take(&mut inner.completions);
            drop(inner);
            completions.sort_by_key(|c| c.index);
            self.completions = completions;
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
            wait_pending(&pending.shared, &pending.state);
            let mut inner = lock_unpoisoned(&pending.state.inner);
            let mut completions = std::mem::take(&mut inner.completions);
            drop(inner);
            completions.sort_by_key(|c| c.index);
            self.completions = completions;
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
            wait_pending(&pending.shared, &pending.state);
            let mut inner = lock_unpoisoned(&pending.state.inner);
            inner.completions.clear();
        }
    }
}

// ---------------------------------------------------------------------------
// Synchronous fallback (non-Windows, or Windows without IOCP)
// ---------------------------------------------------------------------------

fn submit_sync(
    file: &AlignedFile,
    op: Operation,
    requests: Vec<OverlappedRequest>,
) -> OverlappedBatch {
    let len = requests.len();
    let mut completions = Vec::with_capacity(len);
    for request in requests {
        let OverlappedRequest {
            index,
            first_block,
            mut buffer,
        } = request;
        let result = match op {
            Operation::Read => file.read_at(first_block, &mut buffer),
            Operation::Write => file.write_at(first_block, &buffer),
        };
        let (status, bytes_transferred) = match result {
            Ok(()) => (IoStatus::Success, buffer.len()),
            Err(err) => (IoStatus::from(err), 0),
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
/// (through `PendingIocp`), so the file handle and completion port outlive all
/// in-flight operations.
#[cfg(windows)]
struct IocpEngine {
    path: PathBuf,
    blocks: u64,
    file: File,
    port: OwnedHandle,
    /// In-flight operations keyed by the address of their `OVERLAPPED`.
    ops: Mutex<HashMap<usize, Box<OpState>>>,
}

#[cfg(windows)]
impl fmt::Debug for IocpEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IocpEngine")
            .field("path", &self.path)
            .field("blocks", &self.blocks)
            .field("in_flight", &lock_unpoisoned(&self.ops).len())
            .finish()
    }
}

#[cfg(windows)]
struct IocpBatchState {
    inner: Mutex<IocpBatchInner>,
}

#[cfg(windows)]
struct IocpBatchInner {
    /// Addresses of this batch's `OpState.overlapped` boxes not yet reaped
    /// from the completion port.
    unreaped: HashSet<usize>,
    /// Completions reaped by any waiter, not yet moved into `OverlappedBatch`.
    completions: Vec<OverlappedCompletion>,
}

/// Heap-owned state of one in-flight operation. `overlapped` is the first
/// field so its address is the key used by the completion port.
#[cfg(windows)]
struct OpState {
    overlapped: ffi::Overlapped,
    buffer: AlignedBuffer,
    index: usize,
    batch: std::sync::Arc<IocpBatchState>,
    requested: usize,
    first_block: u64,
    op: Operation,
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
    // SAFETY: FFI with valid arguments: INVALID_HANDLE_VALUE creates a new
    // completion port not associated with any file, and null parameters are
    // the documented inputs for that form.
    let raw_port = unsafe {
        ffi::CreateIoCompletionPort(ffi::INVALID_HANDLE_VALUE, std::ptr::null_mut(), 0, 0)
    };
    if raw_port.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: raw_port is a valid, owned completion-port handle just returned
    // by CreateIoCompletionPort; wrap it immediately so every error path closes
    // it exactly once.
    let port = unsafe { OwnedHandle::from_raw_handle(raw_port as RawHandle) };
    // Associate the already-opened overlapped file handle with the port. The
    // returned handle is the same port, not a new handle, so it is not wrapped
    // separately.
    // SAFETY: both handles are valid and owned by this function / `file`.
    let associated = unsafe {
        ffi::CreateIoCompletionPort(
            file.as_raw_handle() as ffi::Handle,
            port.as_raw_handle() as ffi::Handle,
            0,
            0,
        )
    };
    if associated.is_null() {
        return Err(io::Error::last_os_error());
    }
    Ok(std::sync::Arc::new(IocpEngine {
        path,
        blocks,
        file,
        port,
        ops: Mutex::new(HashMap::new()),
    }))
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
    let state = std::sync::Arc::new(IocpBatchState {
        inner: Mutex::new(IocpBatchInner {
            unreaped: HashSet::with_capacity(len),
            completions: Vec::with_capacity(len),
        }),
    });
    let handle = shared.file.as_raw_handle() as ffi::Handle;
    for request in requests {
        let OverlappedRequest {
            index,
            first_block,
            mut buffer,
        } = request;
        let count = buffer.blocks();
        if let Err(err) = check_block_range(first_block, count, shared.blocks) {
            push_inline(
                &state,
                OverlappedCompletion {
                    index,
                    buffer,
                    bytes_transferred: 0,
                    status: IoStatus::from(err),
                },
            );
            continue;
        }
        if count == 0 {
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
        let requested = buffer.len();
        if requested > ffi::Dword::MAX as usize {
            push_inline(
                &state,
                OverlappedCompletion {
                    index,
                    buffer,
                    bytes_transferred: 0,
                    status: IoStatus::IoError {
                        os_code: None,
                        message: format!(
                            "overlapped transfer of {requested} bytes at block {first_block} exceeds the 32-bit ReadFile/WriteFile length limit"
                        ),
                    },
                },
            );
            continue;
        }
        let Some(offset) = first_block.checked_mul(BLOCK_SIZE as u64) else {
            let err = BackendError::out_of_bounds(first_block, count, shared.blocks);
            push_inline(
                &state,
                OverlappedCompletion {
                    index,
                    buffer,
                    bytes_transferred: 0,
                    status: IoStatus::from(err),
                },
            );
            continue;
        };
        // Capture the data pointer before moving the buffer into the map-owned
        // box. The heap allocation of an `AlignedBuffer` never moves, and the
        // box keeps it alive until the completion packet is reaped.
        let data_ptr: *mut std::ffi::c_void = match op {
            Operation::Read => buffer.as_mut_ptr().cast(),
            Operation::Write => buffer.as_ptr() as *mut std::ffi::c_void,
        };
        let mut boxed = Box::new(OpState {
            overlapped: ffi::Overlapped {
                internal: 0,
                internal_high: 0,
                offset: offset as u32,
                offset_high: (offset >> 32) as u32,
                h_event: 0,
            },
            buffer,
            index,
            batch: std::sync::Arc::clone(&state),
            requested,
            first_block,
            op,
        });
        // SAFETY: `boxed` is a live Box; `addr_of_mut!` projects to its first
        // (`repr(C)`) field without creating a reference. The Box is stored in
        // `shared.ops` below and is not moved out of its heap allocation.
        let ov_ptr: *mut ffi::Overlapped = std::ptr::addr_of_mut!((*boxed).overlapped);
        let key = ov_ptr as usize;
        {
            let mut inner = lock_unpoisoned(&state.inner);
            inner.unreaped.insert(key);
        }
        {
            let mut ops = lock_unpoisoned(&shared.ops);
            let previous = ops.insert(key, boxed);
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
            let OpState {
                buffer,
                index,
                requested,
                first_block,
                ..
            } = *failed;
            let completion = OverlappedCompletion {
                index,
                buffer,
                bytes_transferred: 0,
                status: IoStatus::IoError {
                    os_code: err.raw_os_error(),
                    message: format!(
                        "overlapped {op} of {requested} byte(s) at block {first_block} failed to start: {err}"
                    ),
                },
            };
            let mut inner = lock_unpoisoned(&state.inner);
            let removed = inner.unreaped.remove(&key);
            debug_assert!(removed);
            inner.completions.push(completion);
        }
    }
    let complete = lock_unpoisoned(&state.inner).unreaped.is_empty();
    if complete {
        let mut completions = {
            let mut inner = lock_unpoisoned(&state.inner);
            std::mem::take(&mut inner.completions)
        };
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
            completions: Vec::new(),
            pending: Some(PendingIocp {
                shared: std::sync::Arc::clone(shared),
                state,
            }),
        }
    }
}

/// Dequeues at most one completion packet and routes it to its owning batch.
/// Returns `true` if a packet was processed, `false` on timeout or a stale /
/// unknown packet.
#[cfg(windows)]
fn pump_one(shared: &IocpEngine, timeout_ms: u32) -> bool {
    let port = shared.port.as_raw_handle() as ffi::Handle;
    let mut bytes: ffi::Dword = 0;
    let mut completion_key: ffi::UlongPtr = 0;
    let mut overlapped: *mut ffi::Overlapped = std::ptr::null_mut();
    // SAFETY: the port handle is valid while `shared` is alive, and all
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
    let error = if ok == 0 {
        Some(io::Error::last_os_error())
    } else {
        None
    };
    if overlapped.is_null() {
        // Timeout or a completion-port level failure: nothing was dequeued.
        return false;
    }
    let key = overlapped as usize;
    let removed = {
        let mut ops = lock_unpoisoned(&shared.ops);
        ops.remove(&key)
    };
    let Some(op_state) = removed else {
        // Defensive: a packet for an operation we do not own (cannot happen
        // because the port is private to this engine).
        return false;
    };
    let OpState {
        buffer,
        index,
        batch,
        requested,
        first_block,
        op,
        ..
    } = *op_state;
    let transferred = bytes as usize;
    let status = match error {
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
        Some(err) => {
            let code = err.raw_os_error();
            let message = if code == Some(ffi::ERROR_HANDLE_EOF) {
                format!(
                    "unexpected end of container file: overlapped read of {requested} byte(s) at block {first_block} failed: {err}"
                )
            } else {
                format!(
                    "overlapped {op} of {requested} byte(s) at block {first_block} failed: {err}"
                )
            };
            IoStatus::IoError {
                os_code: code,
                message,
            }
        }
    };
    let completion = OverlappedCompletion {
        index,
        buffer,
        bytes_transferred: transferred,
        status,
    };
    let mut inner = lock_unpoisoned(&batch.inner);
    let was_present = inner.unreaped.remove(&key);
    debug_assert!(was_present);
    inner.completions.push(completion);
    true
}

/// Blocks until every op of `state` has been reaped from the completion port.
#[cfg(windows)]
fn wait_pending(shared: &IocpEngine, state: &IocpBatchState) {
    loop {
        let empty = lock_unpoisoned(&state.inner).unreaped.is_empty();
        if empty {
            return;
        }
        pump_one(shared, PUMP_TIMEOUT_MS);
    }
}

/// Calls `CancelIoEx` for every still-pending op of `state` whose box is still
/// present in the engine's op map.
///
/// The op map lock is held across the `CancelIoEx` calls so a concurrent
/// reaper cannot remove and free a box whose address we pass to the kernel.
#[cfg(windows)]
fn cancel_batch_ops(shared: &IocpEngine, state: &IocpBatchState) {
    let ptrs: Vec<usize> = {
        let inner = lock_unpoisoned(&state.inner);
        inner.unreaped.iter().copied().collect()
    };
    if ptrs.is_empty() {
        return;
    }
    let ops = lock_unpoisoned(&shared.ops);
    let handle = shared.file.as_raw_handle() as ffi::Handle;
    for ptr in ptrs {
        if ops.contains_key(&ptr) {
            // SAFETY: the pointer is the address of a live Box<OpState>'s
            // OVERLAPPED field; holding the `ops` lock prevents `pump_one` from
            // removing (and freeing) it during the call. Failure (for example
            // ERROR_NOT_FOUND when the op already completed) is harmless: its
            // completion packet is already queued or will arrive normally.
            let _ = unsafe { ffi::CancelIoEx(handle, ptr as *mut ffi::Overlapped) };
        }
    }
}
