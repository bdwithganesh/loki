//! File-backed block backend (`AlignedFile`): a preallocated container file
//! with positional, block-aligned I/O.
//!
//! # Windows: unbuffered positional I/O
//!
//! On Windows the container file is opened with
//! [`FILE_FLAG_NO_BUFFERING`] (`0x2000_0000`), which bypasses the system
//! cache. The Windows I/O manager then requires every read/write to satisfy:
//!
//! * the file offset is a multiple of the volume sector size,
//! * the transfer length is a multiple of the volume sector size,
//! * the buffer address is aligned to the volume sector size.
//!
//! [`AlignedFile`] always uses offsets and lengths that are multiples of
//! [`BLOCK_SIZE`] (4096 bytes, a multiple of 512-byte and 4 KiB sectors) and
//! accepts only [`AlignedBuffer`]s, whose data pointer is 4096-byte aligned.
//! The container file is preallocated with `File::set_len` so every block
//! lies below EOF and no unbuffered write ever has to extend the file.
//!
//! Positional I/O uses `std::os::windows::fs::FileExt::{seek_read, seek_write}`
//! (backed by `ReadFile`/`WriteFile` with an explicit `OVERLAPPED` offset on a
//! non-overlapped handle). These calls do not share a file cursor, so many
//! threads can issue concurrent positional reads and writes on the same
//! `AlignedFile` handle — the basis for the engine's per-link queue depth.
//!
//! The Windows I/O manager serialises synchronous I/O that goes through a
//! *single* synchronous file object, so a single shared handle would cap a
//! link at one outstanding request regardless of its queue depth. To avoid
//! that, `AlignedFile` keeps a small pool of extra read+write handles opened
//! lazily with the same flags: every concurrent caller checks out its own
//! handle for the duration of one positional call (a single-threaded caller
//! reuses one pooled handle), giving worker threads genuinely concurrent
//! outstanding I/O. The original handle stays open as a fallback and for
//! flushing.
//!
//! # Safety scope: container file, not a raw disk
//!
//! `AlignedFile` operates on an ordinary file inside a mounted filesystem
//! (e.g. `kvstore.bin` on NTFS/ReFS). It is **not** a raw volume or physical
//! drive (`\\.\PhysicalDriveN` / `\\.\C:`): bypassing the filesystem would
//! require administrator privileges, raw-device access, and risks corrupting
//! other files. A kernel driver or GPU-initiated NVMe doorbells are explicitly
//! out of scope for this pure-Rust, no-FFI crate. The [`BlockBackend`] trait
//! leaves room for such a backend to be added later.
//!
//! Filesystem notes: `FILE_FLAG_NO_BUFFERING` is honoured by local NTFS/ReFS
//! volumes whose logical sector size divides 4096 (all 512e and 4Kn disks).
//! Network filesystems, some virtual/encrypted filesystem filters and
//! compressed/sparse files may ignore or reject unbuffered I/O; in that case
//! opening or the affected read/write fails with a structured OS error
//! (typically `ERROR_INVALID_PARAMETER`, code 87).
//!
//! # Other platforms
//!
//! On Unix the file is opened normally and accessed with
//! `std::os::unix::fs::FileExt::{read_at, write_at}` (page cache; `O_DIRECT`
//! would require `libc`/FFI, which this crate deliberately avoids). On all
//! other platforms a `Mutex<File>` with shared-cursor seek/read/write is used.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

use crate::backend::{check_block_range, BackendError, BackendResult, BackendType, BlockBackend};
use crate::buffer::AlignedBuffer;
use crate::BLOCK_SIZE;

/// Windows `FILE_FLAG_NO_BUFFERING` flag value passed to `CreateFileW` via
/// `std::os::windows::fs::OpenOptionsExt::custom_flags`.
pub const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;

/// Error returned when opening or creating an [`AlignedFile`].
#[derive(Debug)]
pub enum AlignedFileError {
    /// An operating-system call failed (open, metadata, `set_len`, ...).
    Io(io::Error),
    /// `blocks * 4096` overflows `u64`.
    SizeOverflow {
        /// The requested number of blocks.
        blocks: u64,
    },
    /// The existing file's length is not a multiple of [`BLOCK_SIZE`].
    InvalidSize {
        /// Actual file length in bytes.
        len: u64,
    },
    /// [`AlignedFile::open_or_create`] found an existing file of a different
    /// size than requested.
    SizeMismatch {
        /// Expected length in bytes (`blocks * 4096`).
        expected: u64,
        /// Actual length in bytes.
        actual: u64,
    },
}

impl fmt::Display for AlignedFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AlignedFileError::Io(err) => write!(f, "I/O error: {err}"),
            AlignedFileError::SizeOverflow { blocks } => write!(
                f,
                "the size of {blocks} blocks overflows the 64-bit byte offset space"
            ),
            AlignedFileError::InvalidSize { len } => write!(
                f,
                "file length {len} is not a multiple of the block size ({BLOCK_SIZE})"
            ),
            AlignedFileError::SizeMismatch { expected, actual } => write!(
                f,
                "existing container file has length {actual}, expected {expected}"
            ),
        }
    }
}

impl std::error::Error for AlignedFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AlignedFileError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for AlignedFileError {
    fn from(err: io::Error) -> Self {
        AlignedFileError::Io(err)
    }
}

/// A container file storing fixed 4 KiB blocks, opened for unbuffered
/// positional I/O on Windows.
///
/// The file length is always an exact multiple of [`BLOCK_SIZE`] and is
/// preallocated at creation time, so `block_count = file length / 4096`.
/// See the [module documentation](self) for the Windows alignment rules, the
/// per-caller handle pool and the safety scope (container file, not a raw
/// disk).
///
/// All methods take `&self` and are safe to call concurrently from multiple
/// threads. On Windows each concurrent I/O call uses its own pooled handle so
/// requests really overlap at the device.
pub struct AlignedFile {
    path: PathBuf,
    blocks: u64,
    #[cfg(any(windows, unix))]
    file: File,
    #[cfg(not(any(windows, unix)))]
    file: std::sync::Mutex<File>,
    /// Extra handles used by concurrent callers on Windows (see the module
    /// docs: synchronous I/O through one file object is serialised by the I/O
    /// manager). Handles are opened lazily and reused.
    #[cfg(windows)]
    pool: std::sync::Mutex<Vec<File>>,
}

impl AlignedFile {
    fn from_file(path: PathBuf, blocks: u64, file: File) -> Self {
        #[cfg(not(any(windows, unix)))]
        let file = std::sync::Mutex::new(file);
        Self {
            path,
            blocks,
            file,
            #[cfg(windows)]
            pool: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Creates a new container file of exactly `blocks` blocks
    /// (`blocks * 4096` bytes), preallocated with `set_len`.
    ///
    /// Fails with [`AlignedFileError::Io`] (kind `AlreadyExists`) if the path
    /// already exists. The file is created with `FILE_FLAG_NO_BUFFERING` on
    /// Windows.
    pub fn create(path: impl AsRef<Path>, blocks: u64) -> Result<Self, AlignedFileError> {
        let path = path.as_ref().to_path_buf();
        let len = checked_byte_len(blocks)?;
        let file = open_unbuffered(&path, true)?;
        // Preallocate the full size so every block lies below EOF and
        // unbuffered writes never need to extend the file.
        file.set_len(len)?;
        Ok(Self::from_file(path, blocks, file))
    }

    /// Opens an existing container file and derives its block count from the
    /// file length.
    ///
    /// Fails with [`AlignedFileError::InvalidSize`] if the length is not a
    /// multiple of [`BLOCK_SIZE`]. The file is opened read+write.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, AlignedFileError> {
        let path = path.as_ref().to_path_buf();
        let file = open_unbuffered(&path, false)?;
        let len = file.metadata()?.len();
        if len % BLOCK_SIZE as u64 != 0 {
            return Err(AlignedFileError::InvalidSize { len });
        }
        Ok(Self::from_file(path, len / BLOCK_SIZE as u64, file))
    }

    /// Opens an existing container file of exactly `blocks` blocks, or creates
    /// and preallocates it if it does not exist.
    ///
    /// If the file exists with a different length,
    /// [`AlignedFileError::SizeMismatch`] is returned.
    pub fn open_or_create(path: impl AsRef<Path>, blocks: u64) -> Result<Self, AlignedFileError> {
        let path = path.as_ref().to_path_buf();
        let expected = checked_byte_len(blocks)?;
        match open_unbuffered(&path, false) {
            Ok(file) => {
                let len = file.metadata()?.len();
                if len != expected {
                    return Err(AlignedFileError::SizeMismatch {
                        expected,
                        actual: len,
                    });
                }
                Ok(Self::from_file(path, blocks, file))
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                let file = open_unbuffered(&path, true)?;
                file.set_len(expected)?;
                Ok(Self::from_file(path, blocks, file))
            }
            Err(err) => Err(err.into()),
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

    /// `true` when the file is opened with Windows `FILE_FLAG_NO_BUFFERING`
    /// (always `true` on Windows, `false` elsewhere).
    pub fn is_unbuffered(&self) -> bool {
        cfg!(windows)
    }

    /// Number of extra pooled handles currently open (Windows only; `0` on
    /// other platforms and before the first concurrent I/O call).
    pub fn pooled_handles(&self) -> usize {
        #[cfg(windows)]
        {
            self.pool
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len()
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    /// Runs one positional I/O call on a handle dedicated to this caller.
    ///
    /// On Windows, synchronous I/O on one file object is serialised, so each
    /// concurrent caller checks out (or lazily opens) its own handle and
    /// returns it to the pool afterwards. If opening an extra handle fails,
    /// the call falls back to the primary handle.
    #[cfg(windows)]
    fn with_io_handle<T>(&self, op: impl FnOnce(&File) -> io::Result<T>) -> io::Result<T> {
        let pooled = {
            let mut pool = self
                .pool
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            pool.pop()
        };
        match pooled {
            Some(handle) => {
                let result = op(&handle);
                self.release_handle(handle);
                result
            }
            None => match open_unbuffered(&self.path, false) {
                Ok(handle) => {
                    let result = op(&handle);
                    self.release_handle(handle);
                    result
                }
                Err(_) => op(&self.file),
            },
        }
    }

    #[cfg(windows)]
    fn release_handle(&self, handle: File) {
        let mut pool = self
            .pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pool.push(handle);
    }

    #[cfg(any(windows, unix))]
    fn sync_file(&self) -> io::Result<()> {
        self.file.sync_all()?;
        #[cfg(windows)]
        {
            let pool = self
                .pool
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for handle in pool.iter() {
                handle.sync_all()?;
            }
        }
        Ok(())
    }

    #[cfg(not(any(windows, unix)))]
    fn sync_file(&self) -> io::Result<()> {
        let file = self
            .file
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        file.sync_all()
    }
}

impl fmt::Debug for AlignedFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedFile")
            .field("path", &self.path)
            .field("blocks", &self.blocks)
            .field("unbuffered", &self.is_unbuffered())
            .finish()
    }
}

impl BlockBackend for AlignedFile {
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
        let offset = block_offset(first_block, count, self.blocks)?;
        #[cfg(windows)]
        let result = self.with_io_handle(|file| read_exact_at(file, buf.as_mut_slice(), offset));
        #[cfg(not(windows))]
        let result = read_exact_at(&self.file, buf.as_mut_slice(), offset);
        result.map_err(BackendError::io)
    }

    fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult {
        let count = buf.blocks();
        check_block_range(first_block, count, self.blocks)?;
        if count == 0 {
            return Ok(());
        }
        let offset = block_offset(first_block, count, self.blocks)?;
        #[cfg(windows)]
        let result = self.with_io_handle(|file| write_all_at(file, buf.as_slice(), offset));
        #[cfg(not(windows))]
        let result = write_all_at(&self.file, buf.as_slice(), offset);
        result.map_err(BackendError::io)
    }

    fn flush(&self) -> BackendResult {
        self.sync_file().map_err(BackendError::io)
    }

    fn describe(&self) -> String {
        let mode = if self.is_unbuffered() {
            "unbuffered (FILE_FLAG_NO_BUFFERING)"
        } else {
            "buffered positional"
        };
        format!(
            "AlignedFile({}, {} blocks, {mode})",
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

fn block_offset(first_block: u64, count: usize, capacity: u64) -> Result<u64, BackendError> {
    first_block
        .checked_mul(BLOCK_SIZE as u64)
        .ok_or_else(|| BackendError::out_of_bounds(first_block, count, capacity))
}

#[cfg(windows)]
fn open_unbuffered(path: &Path, create_new: bool) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    if create_new {
        options.create_new(true);
    }
    // Deliberately no FILE_FLAG_OVERLAPPED: `seek_read`/`seek_write` issue
    // synchronous ReadFile/WriteFile calls with an explicit OVERLAPPED offset,
    // which is the supported pattern for a non-overlapped handle.
    options.custom_flags(FILE_FLAG_NO_BUFFERING);
    options.open(path)
}

#[cfg(not(windows))]
fn open_unbuffered(path: &Path, create_new: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    if create_new {
        options.create_new(true);
    }
    options.open(path)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "unexpected end of container file reading {} byte(s) at offset {offset}",
                        buf.len()
                    ),
                ));
            }
            Ok(n) if n <= buf.len() => {
                let (_, rest) = buf.split_at_mut(n);
                buf = rest;
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Ok(n) => {
                return Err(io::Error::other(format!(
                    "OS reported {n} bytes read into a {}-byte buffer",
                    buf.len()
                )));
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_write(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    format!(
                        "failed to write {} byte(s) at offset {offset} of container file",
                        buf.len()
                    ),
                ));
            }
            Ok(n) if n <= buf.len() => {
                buf = &buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Ok(n) => {
                return Err(io::Error::other(format!(
                    "OS reported {n} bytes written from a {}-byte buffer",
                    buf.len()
                )));
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "unexpected end of container file reading {} byte(s) at offset {offset}",
                        buf.len()
                    ),
                ));
            }
            Ok(n) if n <= buf.len() => {
                let (_, rest) = buf.split_at_mut(n);
                buf = rest;
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Ok(n) => {
                return Err(io::Error::other(format!(
                    "OS reported {n} bytes read into a {}-byte buffer",
                    buf.len()
                )));
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match file.write_at(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    format!(
                        "failed to write {} byte(s) at offset {offset} of container file",
                        buf.len()
                    ),
                ));
            }
            Ok(n) if n <= buf.len() => {
                buf = &buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Ok(n) => {
                return Err(io::Error::other(format!(
                    "OS reported {n} bytes written from a {}-byte buffer",
                    buf.len()
                )));
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

#[cfg(not(any(windows, unix)))]
fn read_exact_at(file: &std::sync::Mutex<File>, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut guard = file.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.seek(SeekFrom::Start(offset))?;
    guard.read_exact(buf)
}

#[cfg(not(any(windows, unix)))]
fn write_all_at(file: &std::sync::Mutex<File>, buf: &[u8], offset: u64) -> io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut guard = file.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.seek(SeekFrom::Start(offset))?;
    guard.write_all(buf)
}
