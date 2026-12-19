//! Reusable request batches (the `IoBatch` descriptor array).

use std::sync::atomic::{AtomicU64, Ordering};

use crate::buffer::AlignedBuffer;
use crate::status::{IoStatus, Operation};

static NEXT_BATCH_ID: AtomicU64 = AtomicU64::new(1);

/// One block request: the block number (relative to the link's `first_block`)
/// and the 4 KiB data buffer.
///
/// While the request is in flight the engine moves `buffer` into the worker
/// job, leaving [`AlignedBuffer::empty`] in this slot; when the wave completes
/// the buffer is moved back to the same index. Callers read results from
/// `batch.items()[i].buffer` after `finish_batches` returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoRequest {
    /// Block index relative to the link's `first_block`.
    pub block: u64,
    /// Data buffer. Must hold exactly one block (4096 bytes) to be a valid
    /// request for the engine; items with a different buffer size are left
    /// `NotCompleted` and are not submitted.
    pub buffer: AlignedBuffer,
}

impl IoRequest {
    /// Creates a request for `block` with the given buffer.
    pub fn new(block: u64, buffer: AlignedBuffer) -> Self {
        Self { block, buffer }
    }

    /// Creates a request for `block` with a fresh zeroed single-block buffer.
    pub fn new_zeroed(block: u64) -> Self {
        Self {
            block,
            buffer: AlignedBuffer::new_blocks(1),
        }
    }
}

/// Flight bookkeeping stored on the batch while it is owned by a link.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FlightTag {
    /// `IoLink::id` that holds this batch's in-flight buffers.
    pub(crate) link_id: u64,
    /// Operation of the flight.
    pub(crate) op: Operation,
}

/// A fixed-capacity array of block requests and their per-request statuses,
/// reusable across many `submit_batches` / `finish_batches` rounds.
///
/// # Layout
///
/// * `items` has exactly [`capacity`](IoBatch::capacity) slots, each an
///   [`IoRequest`] (`block: u64` + one 4 KiB [`AlignedBuffer`]). A fresh batch
///   has every slot at block 0 with an empty buffer; fill them with
///   [`items_mut`](IoBatch::items_mut) or [`set_request`](IoBatch::set_request).
/// * `results` has exactly `capacity` entries and mirrors the per-request
///   statuses. It starts as all [`IoStatus::NotCompleted`].
/// * `count` is the number of active slots (`items[0..count]`), analogous to
///   MFlashKV's device-side count. It is independent of the capacity and can
///   be changed between replays without reallocating anything; changing which
///   blocks are accessed is likewise just a mutation of `items[i].block`.
///
/// # Semantics of `count`
///
/// * `count == 0`: the link stays idle; no request is submitted and statuses
///   are left untouched.
/// * `0 < count <= capacity`: `results[0..capacity]` is reset to
///   `NotCompleted`, then requests `0..count` are executed in waves of
///   up to `queue_depth - 1` valid requests. Indices `>= count` stay
///   `NotCompleted`.
/// * `count > capacity`: the whole batch is rejected without submitting any
///   request; every entry in `results[0..capacity]` is set to `NotCompleted`.
///
/// # In-flight state
///
/// Between [`submit_batches`](crate::submit_batches) and
/// [`finish_batches`](crate::finish_batches) the batch is *in flight*: the
/// buffers of the currently executing wave have been moved out of `items`
/// (those slots hold [`AlignedBuffer::empty`]) so no safe reference to them
/// exists while a worker fills or reads them. `finish_batches` moves each
/// buffer back and writes its final status. Do not modify or rely on the
/// contents of in-flight slots between the two calls.
///
/// Dropping a batch or its link while a flight is unfinished is memory-safe
/// but abandons the pairing: the surviving half stays marked in flight (an
/// orphaned batch cannot be submitted again; an orphaned link returns
/// `LinkBusy` on submit and releases its queued buffers when dropped), so drop
/// it as well instead of reusing it.
#[derive(Debug)]
pub struct IoBatch {
    pub(crate) id: u64,
    pub(crate) items: Vec<IoRequest>,
    pub(crate) results: Vec<IoStatus>,
    pub(crate) count: u32,
    pub(crate) flight: Option<FlightTag>,
}

impl IoBatch {
    /// Creates a batch with `capacity` request slots (all empty buffers,
    /// block 0, `count == 0`, all results `NotCompleted`).
    ///
    /// `capacity` bounds the number of requests a single batch can hold and
    /// the length of the results array. Batches can be larger than the link's
    /// queue depth; the engine then processes them in multiple waves.
    pub fn new(capacity: usize) -> Self {
        let items = (0..capacity)
            .map(|_| IoRequest {
                block: 0,
                buffer: AlignedBuffer::empty(),
            })
            .collect();
        let results = vec![IoStatus::NotCompleted; capacity];
        Self {
            id: NEXT_BATCH_ID.fetch_add(1, Ordering::Relaxed),
            items,
            results,
            count: 0,
            flight: None,
        }
    }

    /// Creates a batch from ready-made requests, with `count == len`.
    pub fn from_requests(requests: Vec<IoRequest>) -> Self {
        let len = requests.len();
        let count = len.min(u32::MAX as usize) as u32;
        Self {
            id: NEXT_BATCH_ID.fetch_add(1, Ordering::Relaxed),
            items: requests,
            results: vec![IoStatus::NotCompleted; len],
            count,
            flight: None,
        }
    }

    /// Fixed number of request slots / status entries in this batch.
    pub fn capacity(&self) -> usize {
        self.items.len()
    }

    /// Number of active requests (`items[0..count]`) for the next submit.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Sets the number of active requests.
    ///
    /// Values larger than [`capacity`](IoBatch::capacity) are allowed here and
    /// make the next `submit_batches` reject the batch with `NotCompleted`
    /// statuses and no I/O (matching MFlashKV's "writes results only within
    /// capacity" behaviour).
    pub fn set_count(&mut self, count: u32) {
        self.count = count;
    }

    /// All request slots (length == capacity).
    pub fn items(&self) -> &[IoRequest] {
        &self.items
    }

    /// Mutable access to the request slots (for replay: change blocks,
    /// replace buffers).
    pub fn items_mut(&mut self) -> &mut [IoRequest] {
        &mut self.items
    }

    /// Per-request statuses (length == capacity).
    pub fn results(&self) -> &[IoStatus] {
        &self.results
    }

    /// Status at `index`, or `None` if out of range.
    pub fn status(&self, index: usize) -> Option<&IoStatus> {
        self.results.get(index)
    }

    /// Configures slot `index` with `block` and `buffer`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= capacity`.
    pub fn set_request(&mut self, index: usize, block: u64, buffer: AlignedBuffer) {
        let item = &mut self.items[index];
        item.block = block;
        item.buffer = buffer;
    }

    /// Changes the block number of slot `index` (for replay).
    ///
    /// # Panics
    ///
    /// Panics if `index >= capacity`.
    pub fn set_block(&mut self, index: usize, block: u64) {
        self.items[index].block = block;
    }

    /// `true` while the batch has been submitted and not yet finished.
    pub fn is_in_flight(&self) -> bool {
        self.flight.is_some()
    }
}
