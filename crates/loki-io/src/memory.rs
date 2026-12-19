//! In-memory block backend.

use std::sync::RwLock;

use crate::backend::{check_block_range, BackendResult, BackendType, BlockBackend};
use crate::buffer::AlignedBuffer;
use crate::BLOCK_SIZE;

/// A fixed-size, in-memory array of 4 KiB blocks.
///
/// Each block is an [`AlignedBuffer`] guarded by its own [`RwLock`], so
/// operations on different blocks proceed in parallel and reads of the same
/// block can run concurrently. This backend is intended for unit tests,
/// simulated storage and small fast caches; it performs no OS I/O.
///
/// All blocks start zeroed.
#[derive(Debug)]
pub struct MemoryBlocks {
    blocks: Vec<RwLock<AlignedBuffer>>,
}

impl MemoryBlocks {
    /// Creates `block_count` zeroed 4 KiB blocks.
    ///
    /// # Panics
    ///
    /// Panics if `block_count` does not fit in `usize` or the memory cannot be
    /// allocated.
    pub fn new(block_count: u64) -> Self {
        let count = usize::try_from(block_count).expect("block count exceeds address space");
        let blocks = (0..count)
            .map(|_| RwLock::new(AlignedBuffer::new_blocks(1)))
            .collect();
        Self { blocks }
    }

    /// Number of blocks (same as [`BlockBackend::block_count`]).
    pub fn len(&self) -> u64 {
        self.blocks.len() as u64
    }

    /// Always `false`: a backend with zero blocks is still a valid backend.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

impl BlockBackend for MemoryBlocks {
    fn block_count(&self) -> u64 {
        self.blocks.len() as u64
    }

    fn backend_type(&self) -> BackendType {
        BackendType::MemoryBlocks
    }

    fn read_at(&self, first_block: u64, buf: &mut AlignedBuffer) -> BackendResult {
        let count = buf.blocks();
        check_block_range(first_block, count, self.block_count())?;
        let first = first_block as usize;
        for (i, dst) in buf.as_mut_slice().chunks_exact_mut(BLOCK_SIZE).enumerate() {
            let guard = self.blocks[first + i]
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            dst.copy_from_slice(guard.as_slice());
        }
        Ok(())
    }

    fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult {
        let count = buf.blocks();
        check_block_range(first_block, count, self.block_count())?;
        let first = first_block as usize;
        for (i, src) in buf.as_slice().chunks_exact(BLOCK_SIZE).enumerate() {
            let mut guard = self.blocks[first + i]
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.as_mut_slice().copy_from_slice(src);
        }
        Ok(())
    }
}
