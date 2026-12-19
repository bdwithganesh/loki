//! Plain-old-data mirrors of requests, statuses and batch headers.
//!
//! These `#[repr(C)]` types are fixed-size, `Copy`-friendly layouts that a
//! future GPU/device staging pipeline (or a device-side log/queue buffer) can
//! upload as raw bytes without depending on Rust's in-memory `Vec`/enum
//! layouts. The host-side engine itself works with [`IoRequest`],
//! [`IoBatch`] and [`IoStatus`]; these mirrors are produced from them with
//! trivial field copies and carry the same status codes as MFlashKV-style
//! device status arrays (without the human-readable message, which stays in
//! the host [`IoStatus`]).
//!
//! Layouts (checked at compile time):
//!
//! | Type | Size | Fields |
//! |---|---|---|
//! | [`DeviceIoRequest`] | 24 bytes | `block: u64`, `addr: u64`, `key: u32`, `flags: u32` |
//! | [`DeviceIoStatus`] | 16 bytes | `code: u32`, `os_code: i32`, `key: u32`, `reserved: u32` |
//! | [`DeviceIoBatchHeader`] | 16 bytes | `count: u32`, `capacity: u32`, `op: u32`, `reserved: u32` |

use crate::batch::{IoBatch, IoRequest};
use crate::status::{IoStatus, Operation};

/// [`DeviceIoStatus::code`] value for an in-flight request.
pub const DEVICE_STATUS_PENDING: u32 = 0;
/// [`DeviceIoStatus::code`] value for a completed request.
pub const DEVICE_STATUS_SUCCESS: u32 = 1;
/// [`DeviceIoStatus::code`] value for a request that was not submitted or not
/// completed because an earlier wave failed.
pub const DEVICE_STATUS_NOT_COMPLETED: u32 = 2;
/// [`DeviceIoStatus::code`] value for a failed request (see `os_code`).
pub const DEVICE_STATUS_IO_ERROR: u32 = 3;

/// [`DeviceIoRequest::flags`] bit marking a write; clear means read.
pub const DEVICE_FLAG_WRITE: u32 = 1 << 0;

/// POD request descriptor, 24 bytes, `#[repr(C)]`.
///
/// `addr` is an opaque address (host buffer pointer, GPU buffer address or
/// offset inside a staging arena) that the consumer of the descriptor
/// interprets; the host engine does not dereference it.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceIoRequest {
    /// Block number (relative to the link's `first_block`).
    pub block: u64,
    /// Opaque buffer address supplied by the caller.
    pub addr: u64,
    /// User-chosen key echoed back in [`DeviceIoStatus::key`].
    pub key: u32,
    /// Operation flags ([`DEVICE_FLAG_WRITE`] for writes, `0` for reads).
    pub flags: u32,
}

impl DeviceIoRequest {
    /// Builds a descriptor for `block`, `addr`, `key` and `operation`.
    pub fn new(block: u64, addr: u64, key: u32, operation: Operation) -> Self {
        Self {
            block,
            addr,
            key,
            flags: match operation {
                Operation::Read => 0,
                Operation::Write => DEVICE_FLAG_WRITE,
            },
        }
    }

    /// Builds a descriptor from a host [`IoRequest`] with an explicit buffer
    /// address and key.
    pub fn from_request(request: &IoRequest, addr: u64, key: u32, operation: Operation) -> Self {
        Self::new(request.block, addr, key, operation)
    }

    /// `true` if [`DEVICE_FLAG_WRITE`] is set.
    pub fn is_write(&self) -> bool {
        self.flags & DEVICE_FLAG_WRITE != 0
    }

    /// Operation encoded in `flags` (any bit other than `DEVICE_FLAG_WRITE`
    /// is ignored).
    pub fn operation(&self) -> Operation {
        if self.is_write() {
            Operation::Write
        } else {
            Operation::Read
        }
    }
}

/// POD per-request status, 16 bytes, `#[repr(C)]`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceIoStatus {
    /// One of the `DEVICE_STATUS_*` codes.
    pub code: u32,
    /// Raw OS error code for [`DEVICE_STATUS_IO_ERROR`], `0` otherwise.
    pub os_code: i32,
    /// Key copied from the corresponding [`DeviceIoRequest::key`].
    pub key: u32,
    /// Padding / future flags, always `0`.
    pub reserved: u32,
}

impl DeviceIoStatus {
    /// Encodes a host [`IoStatus`] together with the request `key`.
    pub fn from_status(status: &IoStatus, key: u32) -> Self {
        let (code, os_code) = match status {
            IoStatus::Pending => (DEVICE_STATUS_PENDING, 0),
            IoStatus::Success => (DEVICE_STATUS_SUCCESS, 0),
            IoStatus::NotCompleted => (DEVICE_STATUS_NOT_COMPLETED, 0),
            IoStatus::IoError { os_code, .. } => (DEVICE_STATUS_IO_ERROR, os_code.unwrap_or(0)),
        };
        Self {
            code,
            os_code,
            key,
            reserved: 0,
        }
    }

    /// Raw OS error code, or `None` if `os_code` is `0` / this is not an
    /// error status.
    pub fn os_code(&self) -> Option<i32> {
        if self.code == DEVICE_STATUS_IO_ERROR && self.os_code != 0 {
            Some(self.os_code)
        } else {
            None
        }
    }
}

/// POD batch header, 16 bytes, `#[repr(C)]`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceIoBatchHeader {
    /// Active request count (`IoBatch::count`).
    pub count: u32,
    /// Batch capacity (`IoBatch::capacity` as `u32`).
    pub capacity: u32,
    /// `0` = read, `1` = write.
    pub op: u32,
    /// Padding / future flags, always `0`.
    pub reserved: u32,
}

impl DeviceIoBatchHeader {
    /// Builds a header from a host batch and operation.
    pub fn from_batch(batch: &IoBatch, operation: Operation) -> Self {
        Self {
            count: batch.count(),
            capacity: batch.capacity().min(u32::MAX as usize) as u32,
            op: u32::from(operation.is_write()),
            reserved: 0,
        }
    }

    /// Operation encoded in `op` (`1` = write, anything else = read).
    pub fn operation(&self) -> Operation {
        if self.op == 1 {
            Operation::Write
        } else {
            Operation::Read
        }
    }
}

const _: () = assert!(std::mem::size_of::<DeviceIoRequest>() == 24);
const _: () = assert!(std::mem::size_of::<DeviceIoStatus>() == 16);
const _: () = assert!(std::mem::size_of::<DeviceIoBatchHeader>() == 16);
