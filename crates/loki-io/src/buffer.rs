//! 4 KiB-aligned, block-sized buffers.
//!
//! Windows unbuffered I/O (`FILE_FLAG_NO_BUFFERING`) requires the buffer
//! address, the transfer length **and** the file offset to be multiples of the
//! volume sector size (4096 bytes is a multiple of both 512-byte and 4 KiB
//! sectors). [`AlignedBuffer`] makes the first two properties impossible to
//! violate from safe code: every buffer is allocated with 4096-byte alignment
//! and its length is always a whole number of 4 KiB blocks.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::slice;

use crate::BLOCK_SIZE;

/// Alignment, in bytes, of every [`AlignedBuffer`] allocation.
///
/// Equal to [`BLOCK_SIZE`] (4096), which satisfies the alignment requirement
/// of Windows unbuffered I/O on every common disk (512-byte and 4 KiB logical
/// sectors).
pub const BLOCK_ALIGN: usize = BLOCK_SIZE;

/// Error returned by [`AlignedBuffer::try_new_blocks`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BufferError {
    /// The requested number of blocks does not fit into an allocation
    /// (size overflow or larger than `isize::MAX` bytes).
    TooLarge {
        /// The requested number of blocks.
        blocks: usize,
    },
    /// The allocator returned a null pointer.
    AllocationFailed {
        /// The requested number of blocks.
        blocks: usize,
    },
}

impl fmt::Display for BufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BufferError::TooLarge { blocks } => write!(
                f,
                "cannot allocate {blocks} aligned blocks: size overflows the address space"
            ),
            BufferError::AllocationFailed { blocks } => {
                write!(f, "allocation of {blocks} aligned blocks failed")
            }
        }
    }
}

impl std::error::Error for BufferError {}

/// Computes the allocation layout for `blocks` 4 KiB blocks, or `None` if the
/// size overflows `isize::MAX` (the `GlobalAlloc` contract).
fn layout_for(blocks: usize) -> Option<Layout> {
    let len = blocks.checked_mul(BLOCK_SIZE)?;
    Layout::from_size_align(len, BLOCK_ALIGN).ok()
}

/// A 4096-byte aligned buffer whose length is a multiple of [`BLOCK_SIZE`].
///
/// The buffer owns a unique heap allocation created with
/// `std::alloc::alloc_zeroed`, so:
///
/// * `as_ptr()` (and every slice derived from it) is aligned to 4096 bytes,
/// * `len()` is always `blocks() * 4096`,
/// * all bytes are zero-initialised,
/// * the memory is released exactly once in [`Drop`].
///
/// `AlignedBuffer` is `Send + Sync` because it has exclusive ownership of its
/// allocation (the same reasoning as `Vec<u8>`). Slicing through
/// [`Deref`]/[`AsRef`] ties access to a borrow of the buffer, so it can be
/// moved, borrowed and used from worker threads without data races.
///
/// An *empty* buffer (`0` blocks, [`AlignedBuffer::empty`]) owns no allocation
/// and releases nothing; its pointer is still non-null and 4096-byte aligned.
///
/// The I/O engine uses the empty buffer as the placeholder left in a batch
/// slot while that slot's real buffer is in flight (moved into a worker job
/// and moved back by `finish_batches`).
pub struct AlignedBuffer {
    /// Always non-null and 4096-byte aligned. For `blocks == 0` this is a
    /// dangling aligned pointer and must never be dereferenced or freed.
    ptr: std::ptr::NonNull<u8>,
    blocks: usize,
}

// SAFETY: `AlignedBuffer` uniquely owns its heap allocation (no aliasing
// handle exists), exactly like `Vec<u8>` or `Box<[u8]>`, and all accessors
// require `&self`/`&mut self`. Moving it to another thread or sharing `&`
// references across threads is therefore sound.
unsafe impl Send for AlignedBuffer {}
// SAFETY: see above; `&AlignedBuffer` only exposes immutable slices.
unsafe impl Sync for AlignedBuffer {}

/// Dangling but 4096-byte-aligned non-null pointer used for empty buffers.
const EMPTY_PTR: std::ptr::NonNull<u8> = match std::ptr::NonNull::new(BLOCK_ALIGN as *mut u8) {
    Some(ptr) => ptr,
    None => panic!("BLOCK_ALIGN must be non-zero"),
};

impl AlignedBuffer {
    /// Creates an empty buffer (zero blocks, no allocation).
    pub const fn empty() -> Self {
        Self {
            ptr: EMPTY_PTR,
            blocks: 0,
        }
    }

    /// Allocates a zeroed buffer of `blocks` blocks (`blocks * 4096` bytes)
    /// aligned to [`BLOCK_ALIGN`].
    ///
    /// # Panics
    ///
    /// Panics if the size overflows or the allocation fails. Use
    /// [`AlignedBuffer::try_new_blocks`] to handle those cases.
    pub fn new_blocks(blocks: usize) -> Self {
        match Self::try_new_blocks(blocks) {
            Ok(buf) => buf,
            Err(err) => panic!("AlignedBuffer::new_blocks({blocks}) failed: {err}"),
        }
    }

    /// Fallible version of [`AlignedBuffer::new_blocks`].
    pub fn try_new_blocks(blocks: usize) -> Result<Self, BufferError> {
        if blocks == 0 {
            return Ok(Self::empty());
        }
        let layout = layout_for(blocks).ok_or(BufferError::TooLarge { blocks })?;
        // SAFETY: `layout` has non-zero size and a valid alignment. The
        // allocation is owned solely by the returned `AlignedBuffer`.
        let raw = unsafe { alloc_zeroed(layout) };
        match std::ptr::NonNull::new(raw) {
            Some(ptr) => Ok(Self { ptr, blocks }),
            None => Err(BufferError::AllocationFailed { blocks }),
        }
    }

    /// Number of 4 KiB blocks in this buffer (`len() / 4096`).
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// Length in bytes (always a multiple of [`BLOCK_SIZE`]).
    pub fn len(&self) -> usize {
        self.blocks * BLOCK_SIZE
    }

    /// `true` if the buffer has zero blocks.
    pub fn is_empty(&self) -> bool {
        self.blocks == 0
    }

    /// Pointer to the first byte, always aligned to [`BLOCK_ALIGN`] (4096).
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Mutable pointer to the first byte, always aligned to [`BLOCK_ALIGN`].
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Borrows the whole buffer as a byte slice.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is non-null, aligned and valid for `len()` bytes for
        // the lifetime of `&self`; all bytes are initialised (zeroed at
        // allocation, only mutated through `&mut` accessors). For `blocks ==
        // 0` the length is 0, so no memory is accessed.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len()) }
    }

    /// Mutably borrows the whole buffer as a byte slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as `as_slice`, plus `&mut self` guarantees exclusive access.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len()) }
    }

    /// Borrows block `index` (4096 bytes), or `None` if out of range.
    pub fn block(&self, index: usize) -> Option<&[u8]> {
        if index < self.blocks {
            let start = index * BLOCK_SIZE;
            Some(&self.as_slice()[start..start + BLOCK_SIZE])
        } else {
            None
        }
    }

    /// Mutably borrows block `index` (4096 bytes), or `None` if out of range.
    pub fn block_mut(&mut self, index: usize) -> Option<&mut [u8]> {
        if index < self.blocks {
            let start = index * BLOCK_SIZE;
            Some(&mut self.as_mut_slice()[start..start + BLOCK_SIZE])
        } else {
            None
        }
    }

    /// Fills the whole buffer with `value`.
    pub fn fill(&mut self, value: u8) {
        self.as_mut_slice().fill(value);
    }

    /// Copies `src` into the start of the buffer.
    ///
    /// # Panics
    ///
    /// Panics if `src.len() > self.len()`.
    pub fn copy_from_slice(&mut self, src: &[u8]) {
        self.as_mut_slice()[..src.len()].copy_from_slice(src);
    }
}

impl Default for AlignedBuffer {
    fn default() -> Self {
        Self::empty()
    }
}

impl Clone for AlignedBuffer {
    fn clone(&self) -> Self {
        let mut copy = Self::new_blocks(self.blocks);
        copy.as_mut_slice().copy_from_slice(self.as_slice());
        copy
    }
}

impl PartialEq for AlignedBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for AlignedBuffer {}

impl fmt::Debug for AlignedBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuffer")
            .field("blocks", &self.blocks)
            .field("len", &self.len())
            .field("align", &BLOCK_ALIGN)
            .finish()
    }
}

impl Deref for AlignedBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl DerefMut for AlignedBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for AlignedBuffer {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for AlignedBuffer {
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if self.blocks == 0 {
            return;
        }
        // SAFETY: `self.blocks != 0`, so the buffer was created by
        // `try_new_blocks` with `alloc_zeroed(layout_for(blocks))`. The layout
        // computation is deterministic and `Drop` runs at most once, so this
        // frees the allocation with the exact layout it was created with.
        if let Some(layout) = layout_for(self.blocks) {
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}
