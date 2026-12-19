//! Operation kinds and per-request completion statuses.

use std::fmt;

use crate::backend::BackendError;

/// Direction of a batch of block requests.
///
/// A batch (and a `submit_batches` / `finish_batches` pair) is always
/// homogeneous: every request in it is either a read or a write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operation {
    /// Read each request's block from the backend into its buffer.
    Read,
    /// Write each request's buffer to its block on the backend.
    Write,
}

impl Operation {
    /// Returns `true` for [`Operation::Read`].
    pub fn is_read(self) -> bool {
        matches!(self, Operation::Read)
    }

    /// Returns `true` for [`Operation::Write`].
    pub fn is_write(self) -> bool {
        matches!(self, Operation::Write)
    }
}

impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Operation::Read => "read",
            Operation::Write => "write",
        })
    }
}

/// Per-request completion status inside an [`IoBatch`](crate::IoBatch).
///
/// # State machine
///
/// * A freshly created batch has every slot set to [`IoStatus::NotCompleted`].
/// * During [`submit_batches`](crate::submit_batches), the valid requests of
///   the first wave are marked [`IoStatus::Pending`]. Everything else in the
///   batch range (later waves, invalid requests) is
///   [`IoStatus::NotCompleted`].
/// * A request that was never handed to the backend (invalid block, invalid
///   buffer, rejected batch, or a later wave skipped after an I/O error) keeps
///   [`IoStatus::NotCompleted`].
/// * [`finish_batches`](crate::finish_batches) waits for each wave in turn and
///   overwrites `Pending` entries with their final status:
///   [`IoStatus::Success`] or [`IoStatus::IoError`].
///
/// A batch slot is therefore never observed as `Pending` once
/// `finish_batches` has returned for that batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoStatus {
    /// The request is in flight on a worker thread (first wave after
    /// `submit_batches`, or an intermediate wave inside `finish_batches`).
    Pending,
    /// The request completed successfully. For reads, the item's buffer holds
    /// the block data; for writes, the data was handed to the backend.
    Success,
    /// The request was not submitted to the backend: the batch was rejected
    /// (`count > capacity`), the request itself was invalid (block outside the
    /// link's range or buffer not exactly one 4 KiB block), or it belonged to a
    /// later wave that was skipped because an earlier wave reported
    /// [`IoStatus::IoError`].
    NotCompleted,
    /// The backend failed this request with an OS or backend error. `os_code`
    /// carries the raw OS error code when one is available
    /// (`std::io::Error::raw_os_error`); `message` is a human-readable
    /// description. Buffer contents are unspecified after a failed read or
    /// write.
    IoError {
        /// Raw operating-system error code, if the failure came from the OS.
        os_code: Option<i32>,
        /// Human-readable error description.
        message: String,
    },
}

impl IoStatus {
    /// `true` for [`IoStatus::Pending`].
    pub fn is_pending(&self) -> bool {
        matches!(self, IoStatus::Pending)
    }

    /// `true` for [`IoStatus::Success`].
    pub fn is_success(&self) -> bool {
        matches!(self, IoStatus::Success)
    }

    /// `true` for [`IoStatus::NotCompleted`].
    pub fn is_not_completed(&self) -> bool {
        matches!(self, IoStatus::NotCompleted)
    }

    /// `true` for [`IoStatus::IoError`].
    pub fn is_error(&self) -> bool {
        matches!(self, IoStatus::IoError { .. })
    }

    /// `true` once the request is no longer in flight (`Success`,
    /// `NotCompleted` or `IoError`).
    pub fn is_terminal(&self) -> bool {
        !self.is_pending()
    }

    /// Raw OS error code of an [`IoStatus::IoError`], if any.
    pub fn os_code(&self) -> Option<i32> {
        match self {
            IoStatus::IoError { os_code, .. } => *os_code,
            _ => None,
        }
    }

    /// Error message of an [`IoStatus::IoError`], if this is an error status.
    pub fn message(&self) -> Option<&str> {
        match self {
            IoStatus::IoError { message, .. } => Some(message),
            _ => None,
        }
    }
}

impl From<BackendError> for IoStatus {
    fn from(err: BackendError) -> Self {
        IoStatus::IoError {
            os_code: err.os_code,
            message: err.message,
        }
    }
}

impl fmt::Display for IoStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IoStatus::Pending => f.write_str("pending"),
            IoStatus::Success => f.write_str("success"),
            IoStatus::NotCompleted => f.write_str("not completed"),
            IoStatus::IoError { os_code, message } => match os_code {
                Some(code) => write!(f, "I/O error (os error {code}): {message}"),
                None => write!(f, "I/O error: {message}"),
            },
        }
    }
}
