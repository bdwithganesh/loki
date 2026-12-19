//! Block backend trait and structured backend errors.
//!
//! A [`BlockBackend`] is any thread-safe random-access store of fixed-size
//! 4 KiB blocks. The engine ships two implementations:
//!
//! * [`AlignedFile`](crate::AlignedFile): a preallocated container file opened
//!   for Windows unbuffered positional I/O (`FILE_FLAG_NO_BUFFERING`).
//! * [`MemoryBlocks`](crate::MemoryBlocks): an in-memory block store for tests
//!   and fast caches.
//!
//! Custom backends (for example a future raw-NVMe, IOCP or GPU-direct backend)
//! only need to implement [`BlockBackend`].

use std::fmt;

use crate::buffer::AlignedBuffer;

/// Result type used by [`BlockBackend`] methods.
pub type BackendResult = Result<(), BackendError>;

/// Broad category of a [`BackendError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendErrorKind {
    /// The requested block range does not fit in the backend.
    OutOfBounds,
    /// A buffer did not have the length required by the backend operation.
    InvalidLength,
    /// An operating-system I/O call failed.
    Io,
    /// The operation is not supported by this backend.
    Unsupported,
    /// The caller supplied an otherwise invalid argument.
    InvalidArgument,
    /// Any other backend-specific failure.
    Other,
}

impl fmt::Display for BackendErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BackendErrorKind::OutOfBounds => "out of bounds",
            BackendErrorKind::InvalidLength => "invalid length",
            BackendErrorKind::Io => "I/O error",
            BackendErrorKind::Unsupported => "unsupported",
            BackendErrorKind::InvalidArgument => "invalid argument",
            BackendErrorKind::Other => "error",
        })
    }
}

/// Error returned by a [`BlockBackend`] operation.
///
/// This is a plain data type (no boxed trait objects) so it can be cloned into
/// [`IoStatus::IoError`](crate::IoStatus::IoError) cheaply and inspected by
/// callers. When the failure originated from an OS call, [`os_code`] carries
/// the raw OS error code (Windows `GetLastError` value such as `87`
/// `ERROR_INVALID_PARAMETER` or Unix `errno`).
///
/// [`os_code`]: BackendError::os_code
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendError {
    /// Broad category of the failure.
    pub kind: BackendErrorKind,
    /// Raw operating-system error code, when the failure came from the OS.
    pub os_code: Option<i32>,
    /// Human-readable description.
    pub message: String,
}

impl BackendError {
    /// Wraps a [`std::io::Error`], preserving its raw OS error code.
    pub fn io(err: std::io::Error) -> Self {
        BackendError {
            kind: match err.kind() {
                std::io::ErrorKind::InvalidInput => BackendErrorKind::InvalidArgument,
                std::io::ErrorKind::Unsupported => BackendErrorKind::Unsupported,
                _ => BackendErrorKind::Io,
            },
            os_code: err.raw_os_error(),
            message: err.to_string(),
        }
    }

    /// The requested range `[first_block, first_block + blocks)` does not fit
    /// in a backend with `capacity` blocks.
    pub fn out_of_bounds(first_block: u64, blocks: usize, capacity: u64) -> Self {
        let end = first_block.saturating_add(blocks as u64);
        BackendError {
            kind: BackendErrorKind::OutOfBounds,
            os_code: None,
            message: format!(
                "block range [{first_block}, {end}) ({blocks} block(s)) is outside backend capacity of {capacity} block(s)"
            ),
        }
    }

    /// A buffer had `actual` blocks where exactly `expected` blocks were
    /// required.
    pub fn invalid_length(expected: usize, actual: usize) -> Self {
        BackendError {
            kind: BackendErrorKind::InvalidLength,
            os_code: None,
            message: format!(
                "invalid buffer length: expected {expected} block(s) ({} bytes), got {actual} block(s)",
                expected * crate::BLOCK_SIZE
            ),
        }
    }

    /// An otherwise invalid argument was supplied.
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        BackendError {
            kind: BackendErrorKind::InvalidArgument,
            os_code: None,
            message: message.into(),
        }
    }

    /// The requested operation is not supported by the backend.
    pub fn unsupported(message: impl Into<String>) -> Self {
        BackendError {
            kind: BackendErrorKind::Unsupported,
            os_code: None,
            message: message.into(),
        }
    }

    /// Raw OS error code, if any.
    pub fn os_code(&self) -> Option<i32> {
        self.os_code
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BackendError {}

impl From<std::io::Error> for BackendError {
    fn from(err: std::io::Error) -> Self {
        Self::io(err)
    }
}

/// Identifies a backend implementation, for diagnostics and logging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendType {
    /// [`AlignedFile`](crate::AlignedFile): a container file with aligned
    /// positional I/O (unbuffered on Windows).
    AlignedFile,
    /// [`MemoryBlocks`](crate::MemoryBlocks): in-memory 4 KiB blocks.
    MemoryBlocks,
    /// A user-supplied [`BlockBackend`] implementation.
    Other,
}

/// Validates that `[first_block, first_block + blocks)` fits in `capacity`.
///
/// Also used by backend implementations to produce consistent
/// [`BackendError::out_of_bounds`] errors. A zero-length range is valid for
/// any `first_block <= capacity`.
pub fn check_block_range(first_block: u64, blocks: usize, capacity: u64) -> BackendResult {
    let blocks_u64 = u64::try_from(blocks).unwrap_or(u64::MAX);
    match first_block.checked_add(blocks_u64) {
        Some(end) if end <= capacity => Ok(()),
        _ => Err(BackendError::out_of_bounds(first_block, blocks, capacity)),
    }
}

/// Thread-safe, random-access store of fixed-size 4 KiB blocks.
///
/// # Contract
///
/// * A backend has a fixed number of blocks, [`block_count`](BlockBackend::block_count),
///   each [`BLOCK_SIZE`](crate::BLOCK_SIZE) bytes. Block indices are
///   zero-based and absolute within the backend; links add their own
///   `first_block` offset on top.
/// * All methods take `&self` and may be called concurrently from any number
///   of threads. Concurrent operations on disjoint blocks must not corrupt
///   each other; operations on the same block are linearised in some order.
/// * [`read_at`](BlockBackend::read_at) / [`write_at`](BlockBackend::write_at)
///   transfer `buf.blocks()` consecutive blocks starting at `first_block`.
///   The engine itself always issues single-block (`buf.blocks() == 1`)
///   requests, matching one MFlashKV request per 4 KiB block.
/// * Out-of-range ranges must fail with [`BackendErrorKind::OutOfBounds`]
///   without modifying the buffer or the store (use [`check_block_range`]).
/// * A zero-block buffer is a no-op after the range check (the range
///   `[first_block, first_block)` is valid iff `first_block <= block_count`).
/// * Errors must be reported through [`BackendError`]; the engine converts
///   them into [`IoStatus::IoError`](crate::IoStatus::IoError). Panics unwinding
///   out of a backend call are caught by the worker pool and converted into an
///   `IoError` status as well.
pub trait BlockBackend: Send + Sync {
    /// Number of 4 KiB blocks addressable in this backend.
    fn block_count(&self) -> u64;

    /// Backend implementation kind (diagnostics).
    fn backend_type(&self) -> BackendType;

    /// Reads `buf.blocks()` consecutive blocks starting at `first_block` into
    /// `buf`.
    fn read_at(&self, first_block: u64, buf: &mut AlignedBuffer) -> BackendResult;

    /// Writes `buf.blocks()` consecutive blocks starting at `first_block` from
    /// `buf`.
    fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult;

    /// Batch convenience: reads single-block buffers at consecutive blocks
    /// `first_block + i` (`bufs[i]` must hold exactly one block).
    ///
    /// The returned vector has one result per buffer. Backends that can issue
    /// scatter/gather or native batch I/O may override this; the default
    /// implementation calls [`read_at`](BlockBackend::read_at) once per
    /// buffer.
    fn read_blocks(&self, first_block: u64, bufs: &mut [&mut AlignedBuffer]) -> Vec<BackendResult> {
        let total = bufs.len();
        let capacity = self.block_count();
        bufs.iter_mut()
            .enumerate()
            .map(|(i, buf)| {
                if buf.blocks() != 1 {
                    return Err(BackendError::invalid_length(1, buf.blocks()));
                }
                match first_block.checked_add(i as u64) {
                    Some(block) => self.read_at(block, buf),
                    None => Err(BackendError::out_of_bounds(first_block, total, capacity)),
                }
            })
            .collect()
    }

    /// Batch convenience: writes single-block buffers at consecutive blocks
    /// `first_block + i` (`bufs[i]` must hold exactly one block).
    ///
    /// The returned vector has one result per buffer. The default
    /// implementation calls [`write_at`](BlockBackend::write_at) once per
    /// buffer.
    fn write_blocks(&self, first_block: u64, bufs: &[&AlignedBuffer]) -> Vec<BackendResult> {
        let total = bufs.len();
        let capacity = self.block_count();
        bufs.iter()
            .enumerate()
            .map(|(i, buf)| {
                if buf.blocks() != 1 {
                    return Err(BackendError::invalid_length(1, buf.blocks()));
                }
                match first_block.checked_add(i as u64) {
                    Some(block) => self.write_at(block, buf),
                    None => Err(BackendError::out_of_bounds(first_block, total, capacity)),
                }
            })
            .collect()
    }

    /// Flushes any backend-side buffering to stable storage. The default is a
    /// no-op. Unbuffered Windows files already bypass the OS cache, so this is
    /// only needed when explicit durability is required.
    fn flush(&self) -> BackendResult {
        Ok(())
    }

    /// Human-readable one-line description for diagnostics.
    fn describe(&self) -> String {
        format!(
            "{} backend with {} block(s) of {} bytes",
            self.backend_type(),
            self.block_count(),
            crate::BLOCK_SIZE
        )
    }
}

impl fmt::Display for BackendType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BackendType::AlignedFile => "AlignedFile",
            BackendType::MemoryBlocks => "MemoryBlocks",
            BackendType::Other => "Custom",
        })
    }
}
