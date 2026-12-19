//! Integration tests for the two-stage batched wave engine (`IoLink`,
//! `IoBatch`, `submit_batches`, `finish_batches`).

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use loki_io::{
    finish_batch, finish_batches, submit_batch, submit_batches, wave_slots_for, AlignedBuffer,
    AlignedFile, BackendError, BackendErrorKind, BackendResult, BackendType, BlockBackend,
    EngineError, FlightMismatchReason, IoBatch, IoLink, IoRequest, IoStatus, LinkError,
    MemoryBlocks, Operation, BLOCK_SIZE,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Tagged 4 KiB pattern: first 8 bytes hold `seed`, the rest is a deterministic
/// xorshift expansion of it. Lets readers verify an untorn, generation-exact
/// block from the bytes alone.
fn fill_pattern(seed: u64, buf: &mut AlignedBuffer) {
    let bytes = buf.as_mut_slice();
    bytes[..8].copy_from_slice(&seed.to_le_bytes());
    let mut state = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0x1234_5678_9ABC_DEF0)
        | 1;
    for chunk in bytes[8..].chunks_exact_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        chunk.copy_from_slice(&state.to_le_bytes());
    }
}

fn block_with(seed: u64) -> AlignedBuffer {
    let mut buf = AlignedBuffer::new_blocks(1);
    fill_pattern(seed, &mut buf);
    buf
}

fn verify_pattern(buf: &AlignedBuffer) -> u64 {
    assert_eq!(buf.blocks(), 1, "expected a single-block buffer");
    let seed = u64::from_le_bytes(buf[..8].try_into().unwrap());
    let mut expected = AlignedBuffer::new_blocks(1);
    fill_pattern(seed, &mut expected);
    assert_eq!(buf, &expected, "torn or corrupted block (seed tag {seed})");
    seed
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0);
        (self.next_u64() >> 32) % n
    }
}

/// Picks `count` distinct values from `0..range` via a partial Fisher-Yates
/// shuffle.
fn distinct_blocks(rng: &mut XorShift64, range: u64, count: usize) -> Vec<u64> {
    assert!(count as u64 <= range);
    let mut pool: Vec<u64> = (0..range).collect();
    for i in 0..count {
        let j = i as u64 + rng.below(range - i as u64);
        pool.swap(i, j as usize);
    }
    pool.truncate(count);
    pool
}

fn is_success_slice(results: &[IoStatus]) -> bool {
    results.iter().all(IoStatus::is_success)
}

// ---------------------------------------------------------------------------
// Test backends
// ---------------------------------------------------------------------------

/// Memory backend that counts backend calls and can peek at raw data.
struct CountingBackend {
    inner: MemoryBlocks,
    reads: AtomicU64,
    writes: AtomicU64,
}

impl CountingBackend {
    fn new(blocks: u64) -> Self {
        Self {
            inner: MemoryBlocks::new(blocks),
            reads: AtomicU64::new(0),
            writes: AtomicU64::new(0),
        }
    }
    fn reads(&self) -> u64 {
        self.reads.load(Ordering::SeqCst)
    }
    fn writes(&self) -> u64 {
        self.writes.load(Ordering::SeqCst)
    }
    fn total(&self) -> u64 {
        self.reads() + self.writes()
    }
    fn peek_seed(&self, block: u64) -> Option<u64> {
        let mut buf = AlignedBuffer::new_blocks(1);
        self.inner.read_at(block, &mut buf).unwrap();
        if buf.iter().all(|&b| b == 0) {
            None
        } else {
            Some(verify_pattern(&buf))
        }
    }
}

impl BlockBackend for CountingBackend {
    fn block_count(&self) -> u64 {
        self.inner.block_count()
    }
    fn backend_type(&self) -> BackendType {
        BackendType::Other
    }
    fn read_at(&self, first_block: u64, buf: &mut AlignedBuffer) -> BackendResult {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.read_at(first_block, buf)
    }
    fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult {
        self.writes.fetch_add(1, Ordering::SeqCst);
        self.inner.write_at(first_block, buf)
    }
    fn describe(&self) -> String {
        "CountingBackend".to_string()
    }
}

/// Memory backend whose requests block inside the backend call until the gate
/// is opened. Used to observe `Pending` states and in-flight buffer moves
/// deterministically, and to hold workers busy during drop/error tests.
struct GateState {
    open: bool,
    arrived: usize,
}

struct GateBackend {
    inner: MemoryBlocks,
    state: Mutex<GateState>,
    cv: Condvar,
    calls: AtomicU64,
}

impl GateBackend {
    fn new(blocks: u64) -> Self {
        Self {
            inner: MemoryBlocks::new(blocks),
            state: Mutex::new(GateState {
                open: false,
                arrived: 0,
            }),
            cv: Condvar::new(),
            calls: AtomicU64::new(0),
        }
    }

    fn open(&self) {
        let mut state = self.state.lock().unwrap();
        state.open = true;
        self.cv.notify_all();
    }

    fn arrived(&self) -> usize {
        self.state.lock().unwrap().arrived
    }

    fn total_calls(&self) -> u64 {
        self.calls.load(Ordering::SeqCst)
    }

    /// Waits (with a hard timeout so bugs fail instead of hanging) until at
    /// least `n` backend calls have entered the gate.
    fn wait_arrived(&self, n: usize) {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut state = self.state.lock().unwrap();
        while state.arrived < n {
            let now = Instant::now();
            assert!(
                now < deadline,
                "timed out waiting for {n} gated calls (arrived: {})",
                state.arrived
            );
            let (guard, _) = self
                .cv
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
        }
    }

    fn enter(&self) {
        let mut state = self.state.lock().unwrap();
        state.arrived += 1;
        self.cv.notify_all();
        while !state.open {
            let (guard, timeout) = self
                .cv
                .wait_timeout(state, Duration::from_secs(20))
                .unwrap_or_else(|e| e.into_inner());
            assert!(!timeout.timed_out(), "gate was not opened within 20 s");
            state = guard;
        }
    }
}

impl BlockBackend for GateBackend {
    fn block_count(&self) -> u64 {
        self.inner.block_count()
    }
    fn backend_type(&self) -> BackendType {
        BackendType::Other
    }
    fn read_at(&self, first_block: u64, buf: &mut AlignedBuffer) -> BackendResult {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.enter();
        self.inner.read_at(first_block, buf)
    }
    fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.enter();
        self.inner.write_at(first_block, buf)
    }
    fn describe(&self) -> String {
        "GateBackend".to_string()
    }
}

/// Memory backend that fails configured absolute blocks with an `IoError`
/// carrying OS code 1117 (`ERROR_IO_DEVICE`).
struct FaultBackend {
    inner: MemoryBlocks,
    fail_blocks: Mutex<HashSet<u64>>,
    calls: AtomicU64,
}

impl FaultBackend {
    fn new(blocks: u64) -> Self {
        Self {
            inner: MemoryBlocks::new(blocks),
            fail_blocks: Mutex::new(HashSet::new()),
            calls: AtomicU64::new(0),
        }
    }
    fn fail_block(&self, abs_block: u64) {
        self.fail_blocks.lock().unwrap().insert(abs_block);
    }
    fn calls(&self) -> u64 {
        self.calls.load(Ordering::SeqCst)
    }
    fn check(&self, abs_block: u64, op: Operation) -> BackendResult {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_blocks.lock().unwrap().contains(&abs_block) {
            Err(BackendError {
                kind: BackendErrorKind::Io,
                os_code: Some(1117),
                message: format!("injected {op} failure at block {abs_block}"),
            })
        } else {
            Ok(())
        }
    }
    fn peek(&self, block: u64, buf: &mut AlignedBuffer) {
        self.inner.read_at(block, buf).unwrap();
    }
    fn peek_seed(&self, block: u64) -> Option<u64> {
        let mut buf = AlignedBuffer::new_blocks(1);
        self.inner.read_at(block, &mut buf).unwrap();
        if buf.iter().all(|&b| b == 0) {
            None
        } else {
            Some(verify_pattern(&buf))
        }
    }
}

impl BlockBackend for FaultBackend {
    fn block_count(&self) -> u64 {
        self.inner.block_count()
    }
    fn backend_type(&self) -> BackendType {
        BackendType::Other
    }
    fn read_at(&self, first_block: u64, buf: &mut AlignedBuffer) -> BackendResult {
        self.check(first_block, Operation::Read)?;
        self.inner.read_at(first_block, buf)
    }
    fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult {
        self.check(first_block, Operation::Write)?;
        self.inner.write_at(first_block, buf)
    }
    fn describe(&self) -> String {
        "FaultBackend".to_string()
    }
}

/// Memory backend that panics inside the backend call for one absolute block.
struct PanicBackend {
    inner: MemoryBlocks,
    panic_block: u64,
}

impl BlockBackend for PanicBackend {
    fn block_count(&self) -> u64 {
        self.inner.block_count()
    }
    fn backend_type(&self) -> BackendType {
        BackendType::Other
    }
    fn read_at(&self, first_block: u64, buf: &mut AlignedBuffer) -> BackendResult {
        if first_block == self.panic_block {
            panic!("simulated backend bug at block {first_block}");
        }
        self.inner.read_at(first_block, buf)
    }
    fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult {
        if first_block == self.panic_block {
            panic!("simulated backend bug at block {first_block}");
        }
        self.inner.write_at(first_block, buf)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn write_then_read_roundtrip_over_memory() {
    let backend = Arc::new(CountingBackend::new(64));
    let mut link = IoLink::new(backend.clone(), 0, 8).unwrap();
    assert_eq!(link.first_block(), 0);
    assert_eq!(link.block_count(), 64);
    assert_eq!(link.queue_depth(), 8);
    assert_eq!(link.wave_slots(), 7);
    assert_eq!(link.worker_count(), 7);
    assert!(!link.is_in_flight());

    let mut rng = XorShift64::new(0x00C0_FFEE);
    let blocks = distinct_blocks(&mut rng, 64, 20);
    let mut batch = IoBatch::new(20);
    let mut seeds = Vec::new();
    for (i, &block) in blocks.iter().enumerate() {
        let seed = 5000 + i as u64;
        batch.set_request(i, block, block_with(seed));
        seeds.push(seed);
    }
    batch.set_count(20);
    assert!(batch.results().iter().all(IoStatus::is_not_completed));

    // ---- Write round ----
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(link.is_in_flight());
    assert!(batch.is_in_flight());
    // First wave = 7 requests is Pending with buffers moved into worker jobs.
    for i in 0..7 {
        assert_eq!(batch.results()[i], IoStatus::Pending, "index {i}");
        assert!(
            batch.items()[i].buffer.is_empty(),
            "in-flight slot {i} must be empty"
        );
    }
    // Later waves are reset to NotCompleted and keep their buffers.
    for i in 7..20 {
        assert_eq!(batch.results()[i], IoStatus::NotCompleted, "index {i}");
        assert_eq!(batch.items()[i].buffer.blocks(), 1);
    }
    // A second submit while in flight is rejected.
    assert_eq!(
        submit_batch(&mut link, &mut batch, Operation::Write),
        Err(EngineError::LinkBusy { index: 0 })
    );

    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(!link.is_in_flight());
    assert!(!batch.is_in_flight());
    assert!(is_success_slice(batch.results()));
    assert_eq!(backend.writes(), 20);
    assert_eq!(backend.reads(), 0);
    // Writes return the caller's buffers intact.
    for (i, &seed) in seeds.iter().enumerate() {
        assert_eq!(verify_pattern(&batch.items()[i].buffer), seed);
    }

    // ---- Read round on the same batch ----
    for i in 0..20 {
        batch.items_mut()[i].buffer = AlignedBuffer::new_blocks(1);
    }
    submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
    for i in 0..7 {
        assert_eq!(batch.results()[i], IoStatus::Pending);
        assert!(batch.items()[i].buffer.is_empty());
    }
    finish_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert!(is_success_slice(batch.results()));
    for i in 0..20 {
        assert_eq!(
            verify_pattern(&batch.items()[i].buffer),
            seeds[i],
            "block {} (index {i})",
            blocks[i]
        );
    }
    assert_eq!(backend.reads(), 20);
    assert_eq!(backend.writes(), 20);
}

#[test]
fn first_block_offset_maps_requests_to_absolute_blocks() {
    let backend = Arc::new(MemoryBlocks::new(32));
    let mut link = IoLink::new(backend.clone(), 16, 4).unwrap(); // wave slots = 3
    assert_eq!(link.first_block(), 16);
    assert_eq!(link.block_count(), 16);
    assert_eq!(link.absolute_block(0), Some(16));
    assert_eq!(link.absolute_block(15), Some(31));
    assert_eq!(link.absolute_block(16), None);
    assert_eq!(link.absolute_block(u64::MAX), None);

    // Request blocks 2, 3, 4 map to absolute 18, 19, 20; block 16 is outside
    // the link range (link covers request blocks 0..16).
    let mut batch = IoBatch::new(4);
    let seeds = [111u64, 222, 333];
    for (i, &seed) in seeds.iter().enumerate() {
        batch.set_request(i, 2 + i as u64, block_with(seed));
    }
    batch.set_request(3, 16, block_with(444));
    batch.set_count(4);
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert_eq!(
        batch.results(),
        &[
            IoStatus::Success,
            IoStatus::Success,
            IoStatus::Success,
            IoStatus::NotCompleted
        ]
    );

    // Data landed at the absolute blocks, not at the link-relative numbers.
    for (i, &seed) in seeds.iter().enumerate() {
        let mut buf = AlignedBuffer::new_blocks(1);
        backend.read_at(18 + i as u64, &mut buf).unwrap();
        assert_eq!(verify_pattern(&buf), seed, "absolute block {}", 18 + i);
    }
    // Blocks at the relative offsets (blocks 2..5) were never written.
    for block in [2u64, 3, 4] {
        let mut buf = AlignedBuffer::new_blocks(1);
        backend.read_at(block, &mut buf).unwrap();
        assert!(
            buf.iter().all(|&b| b == 0),
            "relative block {block} must stay zero"
        );
    }

    // Boundary: request block 15 is the last valid block of the link (abs 31).
    // Invalid requests at 16 and 17 stay NotCompleted.
    let mut tail = IoBatch::from_requests(vec![
        IoRequest::new(15, block_with(999)),
        IoRequest::new(16, AlignedBuffer::new_blocks(1)),
        IoRequest::new(17, AlignedBuffer::new_blocks(1)),
    ]);
    submit_batch(&mut link, &mut tail, Operation::Write).unwrap();
    finish_batch(&mut link, &mut tail, Operation::Write).unwrap();
    assert_eq!(
        tail.results(),
        &[
            IoStatus::Success,
            IoStatus::NotCompleted,
            IoStatus::NotCompleted
        ]
    );
    let mut check = AlignedBuffer::new_blocks(1);
    backend.read_at(31, &mut check).unwrap();
    assert_eq!(verify_pattern(&check), 999);
    // The out-of-range request's buffer is still untouched in its slot.
    assert_eq!(tail.items()[1].buffer.blocks(), 1);
    assert!(tail.items()[1].buffer.iter().all(|&b| b == 0));

    // Read back through the link with fresh buffers (request blocks 2, 3, 4).
    for item in tail.items_mut() {
        item.buffer = AlignedBuffer::new_blocks(1);
    }
    tail.set_count(3);
    tail.set_block(0, 2);
    tail.set_block(1, 3);
    tail.set_block(2, 4);
    submit_batch(&mut link, &mut tail, Operation::Read).unwrap();
    finish_batch(&mut link, &mut tail, Operation::Read).unwrap();
    assert!(is_success_slice(&tail.results()[..3]));
    for (i, &seed) in seeds.iter().enumerate() {
        assert_eq!(
            verify_pattern(&tail.items()[i].buffer),
            seed,
            "read index {i}"
        );
    }

    // A link starting beyond the backend covers zero blocks.
    let mut beyond = IoLink::new(backend.clone(), 100, 4).unwrap();
    assert_eq!(beyond.block_count(), 0);
    assert_eq!(beyond.absolute_block(0), None);
    let mut b = IoBatch::new(2);
    b.set_request(0, 0, AlignedBuffer::new_blocks(1));
    b.set_request(1, 5, AlignedBuffer::new_blocks(1));
    b.set_count(2);
    submit_batch(&mut beyond, &mut b, Operation::Read).unwrap();
    finish_batch(&mut beyond, &mut b, Operation::Read).unwrap();
    assert!(b.results().iter().all(IoStatus::is_not_completed));
}

#[test]
fn pending_status_transitions_with_gated_backend() {
    let backend = Arc::new(GateBackend::new(32));
    let mut link = IoLink::new(backend.clone(), 0, 8).unwrap(); // 7 wave slots, 7 workers
    let mut batch = IoBatch::new(20);
    for i in 0..20 {
        batch.set_request(i, i as u64, block_with(10_000 + i as u64));
    }
    batch.set_count(20);

    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    // All 7 first-wave requests are genuinely in flight concurrently.
    backend.wait_arrived(7);
    assert_eq!(backend.arrived(), 7);
    assert!(link.is_in_flight());
    assert!(batch.is_in_flight());
    for i in 0..7 {
        assert_eq!(batch.results()[i], IoStatus::Pending);
        assert!(batch.items()[i].buffer.is_empty());
    }
    for i in 7..20 {
        assert_eq!(batch.results()[i], IoStatus::NotCompleted);
        assert_eq!(batch.items()[i].buffer.blocks(), 1);
    }
    // First-wave requests are still pending; nothing else reached the backend.
    assert_eq!(backend.arrived(), 7);

    backend.open();
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(is_success_slice(batch.results()));
    assert_eq!(backend.total_calls(), 20);
    assert!(!link.is_in_flight());
    assert!(!batch.is_in_flight());
    for i in 0..20 {
        assert_eq!(batch.items()[i].buffer.blocks(), 1);
        assert_eq!(verify_pattern(&batch.items()[i].buffer), 10_000 + i as u64);
    }
}

#[test]
fn zero_count_leaves_link_idle_and_results_untouched() {
    let backend = Arc::new(CountingBackend::new(16));
    let mut link = IoLink::new(backend.clone(), 0, 4).unwrap();
    let mut batch = IoBatch::new(4);
    for i in 0..4 {
        batch.set_request(i, i as u64, block_with(100 + i as u64));
    }
    batch.set_count(4);
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(is_success_slice(batch.results()));
    assert_eq!(backend.total(), 4);

    let frozen_statuses = batch.results().to_vec();
    let frozen_buffers: Vec<AlignedBuffer> =
        batch.items().iter().map(|r| r.buffer.clone()).collect();

    // count == 0: link stays idle; results and buffers are untouched.
    batch.set_count(0);
    batch.set_block(0, 9);
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(!link.is_in_flight());
    assert!(!batch.is_in_flight());
    assert_eq!(batch.results(), &frozen_statuses[..]);
    for (i, buf) in frozen_buffers.iter().enumerate() {
        assert_eq!(&batch.items()[i].buffer, buf);
    }
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert_eq!(backend.total(), 4, "zero count must not issue backend I/O");
    assert_eq!(batch.results(), &frozen_statuses[..]);

    // A rejected (count > capacity) batch followed by count == 0 also does nothing.
    batch.set_count(5);
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(batch.results().iter().all(IoStatus::is_not_completed));
    batch.set_count(0);
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(batch.results().iter().all(IoStatus::is_not_completed));
    assert_eq!(backend.total(), 4);
}

#[test]
fn count_over_capacity_rejects_batch_without_io() {
    let backend = Arc::new(CountingBackend::new(16));
    let mut link = IoLink::new(backend.clone(), 0, 8).unwrap();
    let mut batch = IoBatch::new(4);
    for i in 0..4 {
        batch.set_request(i, i as u64, block_with(200 + i as u64));
    }
    batch.set_count(4);
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(is_success_slice(batch.results()));
    assert_eq!(backend.total(), 4);

    // count 5 > capacity 4: rejected, every entry within capacity cleared,
    // no I/O, link stays idle, buffers untouched.
    batch.set_count(5);
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(!link.is_in_flight());
    assert!(!batch.is_in_flight());
    assert_eq!(
        batch.results(),
        &[
            IoStatus::NotCompleted,
            IoStatus::NotCompleted,
            IoStatus::NotCompleted,
            IoStatus::NotCompleted
        ]
    );
    assert_eq!(backend.total(), 4);
    for i in 0..4 {
        assert_eq!(verify_pattern(&batch.items()[i].buffer), 200 + i as u64);
    }
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap(); // idle no-op
    assert_eq!(backend.total(), 4);

    // u32::MAX count is also rejected without touching the backend.
    batch.set_count(u32::MAX);
    submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert!(batch.results().iter().all(IoStatus::is_not_completed));
    assert_eq!(backend.total(), 4);

    // Same batch recovers without reallocation: count 2 -> two reads succeed,
    // the remaining slots read NotCompleted.
    for item in batch.items_mut() {
        item.buffer = AlignedBuffer::new_blocks(1);
    }
    batch.set_count(2);
    submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert_eq!(batch.results()[0], IoStatus::Pending);
    assert_eq!(batch.results()[1], IoStatus::Pending);
    assert_eq!(batch.results()[2], IoStatus::NotCompleted);
    finish_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert_eq!(
        batch.results(),
        &[
            IoStatus::Success,
            IoStatus::Success,
            IoStatus::NotCompleted,
            IoStatus::NotCompleted
        ]
    );
    for i in 0..2 {
        assert_eq!(verify_pattern(&batch.items()[i].buffer), 200 + i as u64);
    }
    assert_eq!(backend.reads(), 2);

    // capacity == 0 batch: any positive count is rejected (empty results),
    // count == 0 is idle.
    let mut empty = IoBatch::new(0);
    assert_eq!(empty.capacity(), 0);
    empty.set_count(1);
    submit_batch(&mut link, &mut empty, Operation::Read).unwrap();
    assert!(empty.results().is_empty());
    finish_batch(&mut link, &mut empty, Operation::Read).unwrap();
    empty.set_count(0);
    submit_batch(&mut link, &mut empty, Operation::Read).unwrap();
    finish_batch(&mut link, &mut empty, Operation::Read).unwrap();
    assert_eq!(backend.total(), 6);

    // from_requests sets count == len and pre-allocates one result per request.
    let mut from = IoBatch::from_requests(vec![
        IoRequest::new_zeroed(0),
        IoRequest::new_zeroed(1),
        IoRequest::new_zeroed(2),
    ]);
    assert_eq!(from.capacity(), 3);
    assert_eq!(from.count(), 3);
    assert!(from.results().iter().all(IoStatus::is_not_completed));
    from.set_count(2);
    submit_batch(&mut link, &mut from, Operation::Read).unwrap();
    finish_batch(&mut link, &mut from, Operation::Read).unwrap();
    assert_eq!(
        from.results(),
        &[IoStatus::Success, IoStatus::Success, IoStatus::NotCompleted]
    );
}

#[test]
fn invalid_requests_are_not_completed_and_do_not_consume_wave_slots() {
    let backend = Arc::new(CountingBackend::new(10));
    // Link covers absolute blocks 2..10 (local blocks 0..8); depth 4 -> 3 slots.
    let mut link = IoLink::new(backend.clone(), 2, 4).unwrap();
    assert_eq!(link.block_count(), 8);

    let mut batch = IoBatch::new(8);
    batch.set_request(0, 0, block_with(50)); // valid
    batch.set_request(1, 8, block_with(51)); // block outside link range
    batch.set_request(2, u64::MAX, block_with(52)); // block outside link range
    batch.set_request(3, 1, AlignedBuffer::new_blocks(2)); // wrong buffer size
    batch.set_request(4, 1, block_with(54)); // valid
    batch.set_request(5, 2, block_with(55)); // valid
    batch.set_request(6, 3, block_with(56)); // valid
    batch.set_request(7, 4, block_with(57)); // valid
    batch.set_count(8);

    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    // First wave scans 0..: index 0 valid, 1..=3 invalid (skipped, buffers stay
    // put), 4 and 5 valid -> 3 slots full: wave 0 = {0, 4, 5}.
    assert_eq!(batch.results()[0], IoStatus::Pending);
    assert_eq!(batch.results()[1], IoStatus::NotCompleted);
    assert_eq!(batch.results()[2], IoStatus::NotCompleted);
    assert_eq!(batch.results()[3], IoStatus::NotCompleted);
    assert_eq!(batch.results()[4], IoStatus::Pending);
    assert_eq!(batch.results()[5], IoStatus::Pending);
    assert_eq!(batch.results()[6], IoStatus::NotCompleted);
    assert_eq!(batch.results()[7], IoStatus::NotCompleted);
    assert!(batch.items()[0].buffer.is_empty());
    assert!(batch.items()[4].buffer.is_empty());
    assert!(batch.items()[5].buffer.is_empty());
    assert_eq!(batch.items()[3].buffer.blocks(), 2);
    assert_eq!(verify_pattern(&batch.items()[1].buffer), 51);

    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert_eq!(
        batch.results(),
        &[
            IoStatus::Success,
            IoStatus::NotCompleted,
            IoStatus::NotCompleted,
            IoStatus::NotCompleted,
            IoStatus::Success,
            IoStatus::Success,
            IoStatus::Success,
            IoStatus::Success,
        ]
    );
    // Only the 5 valid requests reached the backend; the invalid ones never did
    // and did not stop later waves (6 and 7 ran in wave 1).
    assert_eq!(backend.total(), 5);
    assert_eq!(backend.writes(), 5);

    // Invalid requests keep their original buffers after finish.
    assert_eq!(verify_pattern(&batch.items()[1].buffer), 51);
    assert_eq!(verify_pattern(&batch.items()[2].buffer), 52);
    assert_eq!(batch.items()[3].buffer.blocks(), 2);
    assert_eq!(batch.items()[3].buffer.len(), 2 * BLOCK_SIZE);
    // Valid requests got their buffers back.
    for (i, seed) in [(0usize, 50u64), (4, 54), (5, 55), (6, 56), (7, 57)] {
        assert_eq!(verify_pattern(&batch.items()[i].buffer), seed);
    }

    // Link-relative writes landed at first_block + block (abs 2 + local).
    let expected_at_abs: [(u64, u64); 5] = [(2, 50), (3, 54), (4, 55), (5, 56), (6, 57)];
    for (abs, seed) in expected_at_abs {
        assert_eq!(backend.peek_seed(abs), Some(seed), "abs block {abs}");
    }
    // Everything else is still zero.
    for abs in [0u64, 1, 7, 8, 9] {
        assert_eq!(
            backend.peek_seed(abs),
            None,
            "abs block {abs} should be zero"
        );
    }
}

#[test]
fn fault_in_wave_reports_ioerror_and_halts_later_waves() {
    // ---- Failure in the middle wave ----
    let backend = Arc::new(FaultBackend::new(64));
    let mut link = IoLink::new(backend.clone(), 0, 5).unwrap(); // wave slots = 4
    let mut batch = IoBatch::new(16);
    for i in 0..16 {
        batch.set_request(i, i as u64, block_with(1000 + i as u64));
    }
    batch.set_count(14);
    backend.fail_block(5); // index 5 -> wave 1 (indices 4..8)

    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    for i in 0..4 {
        assert_eq!(batch.results()[i], IoStatus::Pending);
    }
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(!link.is_in_flight());
    assert!(!batch.is_in_flight());

    // Wave 0 preserved.
    for i in 0..4 {
        assert_eq!(batch.results()[i], IoStatus::Success, "wave 0 index {i}");
    }
    // Failing wave 1: individual statuses around the failure.
    assert_eq!(batch.results()[4], IoStatus::Success);
    match &batch.results()[5] {
        IoStatus::IoError { os_code, message } => {
            assert_eq!(*os_code, Some(1117));
            assert!(
                message.contains("injected write failure at block 5"),
                "message: {message}"
            );
        }
        other => panic!("expected IoError at index 5, got {other:?}"),
    }
    assert_eq!(batch.results()[6], IoStatus::Success);
    assert_eq!(batch.results()[7], IoStatus::Success);
    // Later waves (8..14) and indices >= count are NotCompleted.
    for i in 8..16 {
        assert_eq!(batch.results()[i], IoStatus::NotCompleted, "index {i}");
    }
    // Their buffers were never moved out.
    for i in 8..16 {
        assert_eq!(verify_pattern(&batch.items()[i].buffer), 1000 + i as u64);
    }
    // The failed request's buffer was restored (contents unspecified on error).
    assert_eq!(batch.items()[5].buffer.blocks(), 1);
    // Only two waves reached the backend (8 calls); later waves were skipped.
    assert_eq!(backend.calls(), 8);
    // The failing block was never written.
    let mut probe = AlignedBuffer::new_blocks(1);
    backend.peek(5, &mut probe);
    assert!(probe.iter().all(|&b| b == 0));
    // Blocks written in waves 0 and 1 match their patterns.
    for i in [0usize, 1, 2, 3, 4, 6, 7] {
        backend.peek(i as u64, &mut probe);
        assert_eq!(verify_pattern(&probe), 1000 + i as u64);
    }

    // ---- Failure in the first wave ----
    let backend = Arc::new(FaultBackend::new(64));
    let mut link = IoLink::new(backend.clone(), 0, 5).unwrap();
    let mut batch = IoBatch::new(10);
    for i in 0..10 {
        batch.set_request(i, i as u64, block_with(2000 + i as u64));
    }
    batch.set_count(10);
    backend.fail_block(1);
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert_eq!(batch.results()[0], IoStatus::Success);
    assert!(batch.results()[1].is_error());
    assert_eq!(batch.results()[2], IoStatus::Success);
    assert_eq!(batch.results()[3], IoStatus::Success);
    for i in 4..10 {
        assert_eq!(batch.results()[i], IoStatus::NotCompleted);
        assert_eq!(batch.items()[i].buffer.blocks(), 1);
        assert_eq!(verify_pattern(&batch.items()[i].buffer), 2000 + i as u64);
    }
    assert_eq!(
        backend.calls(),
        4,
        "later waves must be skipped after a first-wave error"
    );

    // ---- Failure in the last (partial) wave ----
    let backend = Arc::new(FaultBackend::new(64));
    let mut link = IoLink::new(backend.clone(), 0, 5).unwrap(); // waves: 4, 4, 2
    let mut batch = IoBatch::new(10);
    for i in 0..10 {
        batch.set_request(i, i as u64, block_with(3000 + i as u64));
    }
    batch.set_count(10);
    backend.fail_block(9); // last index, last wave
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    for i in 0..9 {
        assert_eq!(batch.results()[i], IoStatus::Success, "index {i}");
    }
    assert!(batch.results()[9].is_error());
    assert_eq!(backend.calls(), 10);

    // ---- Read failures map the same way and restore the buffer ----
    let backend = Arc::new(FaultBackend::new(16));
    let mut link = IoLink::new(backend.clone(), 0, 8).unwrap();
    let mut batch = IoBatch::new(4);
    for i in 0..4 {
        batch.set_request(i, i as u64, AlignedBuffer::new_blocks(1));
    }
    batch.set_count(4);
    backend.fail_block(2);
    submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert_eq!(batch.results()[0], IoStatus::Success);
    assert_eq!(batch.results()[1], IoStatus::Success);
    match &batch.results()[2] {
        IoStatus::IoError { os_code, message } => {
            assert_eq!(*os_code, Some(1117));
            assert!(
                message.contains("injected read failure at block 2"),
                "{message}"
            );
        }
        other => panic!("expected IoError, got {other:?}"),
    }
    assert_eq!(batch.results()[3], IoStatus::Success);
    for i in 0..4 {
        assert_eq!(
            batch.items()[i].buffer.blocks(),
            1,
            "buffer restored for index {i}"
        );
    }
    assert_eq!(backend.calls(), 4);
}

#[test]
fn multi_link_independence_in_one_finish_call() {
    let b0 = Arc::new(FaultBackend::new(40)); // fails on block 1 (wave 0) -> halts link 0
    let b1 = Arc::new(CountingBackend::new(40));
    let b2 = Arc::new(CountingBackend::new(40));
    b0.fail_block(1);

    let mut links = vec![
        IoLink::new(b0.clone(), 0, 5).unwrap(),  // wave slots 4
        IoLink::new(b1.clone(), 10, 5).unwrap(), // local block i -> abs 10+i (covers 30 blocks)
        IoLink::new(b2.clone(), 0, 3).unwrap(),  // wave slots 2
    ];
    let mut batches: Vec<IoBatch> = (0..3).map(|_| IoBatch::new(12)).collect();
    for (l, batch) in batches.iter_mut().enumerate() {
        let count = 12usize;
        for i in 0..count {
            let seed = (l as u64 + 1) * 10_000 + i as u64;
            batch.set_request(i, i as u64, block_with(seed));
        }
        batch.set_count(count as u32);
    }

    submit_batches(&mut links, &mut batches, Operation::Write).unwrap();
    for l in 0..3 {
        assert!(links[l].is_in_flight());
        assert!(batches[l].is_in_flight());
        let slots = links[l].wave_slots();
        for i in 0..slots {
            assert_eq!(
                batches[l].results()[i],
                IoStatus::Pending,
                "link {l} index {i}"
            );
        }
        for i in slots..12 {
            assert_eq!(
                batches[l].results()[i],
                IoStatus::NotCompleted,
                "link {l} index {i}"
            );
        }
    }

    finish_batches(&mut links, &mut batches, Operation::Write).unwrap();
    for l in 0..3 {
        assert!(!links[l].is_in_flight());
        assert!(!batches[l].is_in_flight());
    }

    // Link 0: wave 0 has one error, later waves are skipped and stay NotCompleted.
    assert_eq!(batches[0].results()[0], IoStatus::Success);
    assert!(batches[0].results()[1].is_error());
    assert_eq!(batches[0].results()[2], IoStatus::Success);
    assert_eq!(batches[0].results()[3], IoStatus::Success);
    assert!(batches[0].results()[4..]
        .iter()
        .all(IoStatus::is_not_completed));
    assert_eq!(b0.calls(), 4);
    for i in 4..12 {
        assert_eq!(
            verify_pattern(&batches[0].items()[i].buffer),
            10_000 + i as u64
        );
    }

    // Link 1: all 12 requests completed despite link 0 failing.
    assert!(is_success_slice(batches[1].results()));
    assert_eq!(b1.writes(), 12);
    for i in 0..12u64 {
        assert_eq!(
            b1.peek_seed(10 + i),
            Some(20_000 + i),
            "link 1 abs block {}",
            10 + i
        );
    }
    // Link 1 wrote abs 10..22; abs 0..10 and 24.. untouched.
    assert_eq!(b1.peek_seed(9), None);
    assert_eq!(b1.peek_seed(22), None);

    // Link 2: all 12 requests completed in 6 waves of 2.
    assert!(is_success_slice(batches[2].results()));
    assert_eq!(b2.writes(), 12);
    for i in 0..12u64 {
        assert_eq!(b2.peek_seed(i), Some(30_000 + i));
    }

    // All three links remain usable for a replay round (local blocks 2 and 3
    // avoid link 0's still-failing absolute block 1).
    for (l, batch) in batches.iter_mut().enumerate() {
        batch.set_count(2);
        for i in 0..2 {
            batch.set_request(
                i,
                2 + i as u64,
                block_with(40_000 + (l as u64) * 100 + i as u64),
            );
        }
    }
    submit_batches(&mut links, &mut batches, Operation::Write).unwrap();
    finish_batches(&mut links, &mut batches, Operation::Write).unwrap();
    for batch in &batches {
        assert_eq!(batch.results()[0], IoStatus::Success);
        assert_eq!(batch.results()[1], IoStatus::Success);
        assert!(batch.results()[2..].iter().all(IoStatus::is_not_completed));
    }
    assert_eq!(b0.peek_seed(2), Some(40_000));
    assert_eq!(b0.peek_seed(3), Some(40_001));
    assert_eq!(b1.peek_seed(12), Some(40_100));
    assert_eq!(b1.peek_seed(13), Some(40_101));
    assert_eq!(b2.peek_seed(2), Some(40_200));
    assert_eq!(b2.peek_seed(3), Some(40_201));
}

#[test]
fn replay_batch_and_link_without_reallocation() {
    let backend = Arc::new(CountingBackend::new(64));
    let mut link = IoLink::new(backend.clone(), 0, 6).unwrap(); // wave slots 5
    let mut batch = IoBatch::new(12);
    let items_ptr = batch.items().as_ptr();

    // Round 1: write 10 even blocks with seeds 3000..3010; items 10 and 11 are
    // configured too but excluded by count = 10.
    for i in 0..12usize {
        batch.set_request(i, (i * 2) as u64, block_with(3000 + i as u64));
    }
    batch.set_count(10);
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(is_success_slice(&batch.results()[..10]));
    assert_eq!(batch.results()[10], IoStatus::NotCompleted);
    assert_eq!(batch.results()[11], IoStatus::NotCompleted);
    assert_eq!(batch.items().as_ptr(), items_ptr);
    assert_eq!(backend.writes(), 10);

    // Round 2: count shrinks to 6, blocks and buffers are replaced in place.
    // Indices 6..12 held Success before and must be reset to NotCompleted;
    // index 5 belongs to wave 1 (slots 5) and is NotCompleted right after submit.
    for i in 0..6usize {
        batch.set_request(i, (i * 2 + 1) as u64, block_with(4000 + i as u64));
    }
    batch.set_count(6);
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert_eq!(batch.items().as_ptr(), items_ptr);
    for i in 0..5 {
        assert_eq!(batch.results()[i], IoStatus::Pending);
    }
    for i in 5..12 {
        assert_eq!(
            batch.results()[i],
            IoStatus::NotCompleted,
            "index {i} reset on submit"
        );
    }
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(is_success_slice(&batch.results()[..6]));
    assert!(batch.results()[6..].iter().all(IoStatus::is_not_completed));
    assert_eq!(batch.items().as_ptr(), items_ptr);
    assert_eq!(backend.writes(), 16);

    // Round 3: read back all 12 slots mixing round-1 even blocks and round-2
    // odd blocks, with no reallocation of the items vector.
    let mut expected = Vec::new();
    for i in 0..12usize {
        let (block, seed) = if i % 2 == 0 {
            (i as u64, 3000 + (i / 2) as u64)
        } else {
            (i as u64, 4000 + (i / 2) as u64)
        };
        expected.push((block, seed));
        batch.set_request(i, block, AlignedBuffer::new_blocks(1));
    }
    batch.set_count(12);
    submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert_eq!(batch.items().as_ptr(), items_ptr);
    assert!(is_success_slice(batch.results()));
    for (i, &(block, seed)) in expected.iter().enumerate() {
        assert_eq!(
            verify_pattern(&batch.items()[i].buffer),
            seed,
            "slot {i} block {block}"
        );
    }
    assert_eq!(backend.reads(), 12);
    assert_eq!(backend.writes(), 16);

    // Round 4: an idle zero-count pass in between changes nothing.
    batch.set_count(0);
    submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert_eq!(backend.reads(), 12);
    assert!(is_success_slice(batch.results()));

    // Round 5: single-slot read of an odd block after the idle pass.
    batch.set_request(0, 11, AlignedBuffer::new_blocks(1));
    batch.set_count(1);
    submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert_eq!(batch.results()[0], IoStatus::Success);
    assert_eq!(verify_pattern(&batch.items()[0].buffer), 4005);
    assert!(batch.results()[1..].iter().all(IoStatus::is_not_completed));
    assert_eq!(backend.reads(), 13);
    assert_eq!(batch.items().as_ptr(), items_ptr);
}

#[test]
fn host_level_validation_errors_are_atomic() {
    // ---- Phase A: busy link/batch, finish mismatches, idle no-ops ----
    let backend = Arc::new(GateBackend::new(32));
    let mut links = vec![
        IoLink::new(backend.clone(), 0, 8).unwrap(),
        IoLink::new(backend.clone(), 0, 8).unwrap(),
    ];
    let mut batches = vec![IoBatch::new(4), IoBatch::new(4)];
    for (b, batch) in batches.iter_mut().enumerate() {
        for i in 0..4 {
            batch.set_request(i, i as u64, block_with(700 + (b as u64) * 100 + i as u64));
        }
        batch.set_count(4);
    }

    // Length mismatches are rejected before anything else.
    assert_eq!(
        submit_batches(&mut links[..1], &mut batches, Operation::Read),
        Err(EngineError::LengthMismatch {
            links: 1,
            batches: 2
        })
    );
    assert_eq!(
        finish_batches(&mut links, &mut batches[..1], Operation::Read),
        Err(EngineError::LengthMismatch {
            links: 2,
            batches: 1
        })
    );
    assert_eq!(
        EngineError::LengthMismatch {
            links: 1,
            batches: 2
        }
        .to_string(),
        "links/batches length mismatch: 1 link(s) vs 2 batch(es)"
    );
    assert_eq!(backend.total_calls(), 0);

    // Finishing never-submitted idle pairs is a no-op.
    finish_batches(&mut links, &mut batches, Operation::Read).unwrap();
    assert_eq!(backend.total_calls(), 0);

    // Submit link 0 / batch 0 only. Its 4 requests block in the gate.
    submit_batches(&mut links[..1], &mut batches[..1], Operation::Write).unwrap();
    backend.wait_arrived(4);
    assert!(links[0].is_in_flight());
    assert!(batches[0].is_in_flight());

    // Double submit of the same pair, and of the busy link with an idle batch.
    assert_eq!(
        submit_batches(&mut links[..1], &mut batches[..1], Operation::Write),
        Err(EngineError::LinkBusy { index: 0 })
    );
    assert_eq!(
        submit_batches(&mut links[..1], &mut batches[1..2], Operation::Write),
        Err(EngineError::LinkBusy { index: 0 })
    );
    assert!(!batches[1].is_in_flight());
    assert!(batches[1].results().iter().all(IoStatus::is_not_completed));

    // Idle link 1 + in-flight batch 0 -> BatchBusy; link 1 stays idle.
    assert_eq!(
        submit_batches(&mut links[1..2], &mut batches[..1], Operation::Write),
        Err(EngineError::BatchBusy { index: 0 })
    );
    assert!(!links[1].is_in_flight());

    // Finish mismatches: wrong operation, link in flight/batch idle, and
    // batch in flight/link idle. Nothing is modified by the rejected calls.
    assert_eq!(
        finish_batches(&mut links[..1], &mut batches[..1], Operation::Read),
        Err(EngineError::FlightMismatch {
            index: 0,
            reason: FlightMismatchReason::OperationMismatch
        })
    );
    assert_eq!(
        finish_batches(&mut links[..1], &mut batches[1..2], Operation::Write),
        Err(EngineError::FlightMismatch {
            index: 0,
            reason: FlightMismatchReason::LinkInFlightBatchIdle
        })
    );
    assert_eq!(
        finish_batches(&mut links[1..2], &mut batches[..1], Operation::Write),
        Err(EngineError::FlightMismatch {
            index: 0,
            reason: FlightMismatchReason::BatchInFlightLinkIdle
        })
    );
    assert!(links[0].is_in_flight());
    assert!(batches[0].is_in_flight());
    assert_eq!(backend.arrived(), 4);

    // The flight still finishes correctly with the right pairing.
    backend.open();
    finish_batches(&mut links[..1], &mut batches[..1], Operation::Write).unwrap();
    assert!(is_success_slice(batches[0].results()));
    assert!(!links[0].is_in_flight());
    assert_eq!(backend.total_calls(), 4);
    assert_eq!(batches[1].results()[0], IoStatus::NotCompleted);

    // ---- Phase B: atomic multi-pair submit validation and swapped pairings ----
    let gate = Arc::new(GateBackend::new(32));
    let mut links = vec![
        IoLink::new(gate.clone(), 0, 8).unwrap(),
        IoLink::new(gate.clone(), 0, 8).unwrap(),
    ];
    let mut batches = vec![IoBatch::new(4), IoBatch::new(4)];
    for (b, batch) in batches.iter_mut().enumerate() {
        for i in 0..4 {
            batch.set_request(i, i as u64, block_with(900 + (b as u64) * 100 + i as u64));
        }
        batch.set_count(4);
    }

    // Make pair 1 busy with link 1's workers blocked in the gate.
    submit_batch(&mut links[1], &mut batches[1], Operation::Write).unwrap();
    gate.wait_arrived(4);

    // Multi-pair submit: pair 0 (idle link 0 + idle batch 0) is valid, pair 1
    // is busy -> LinkBusy { index: 1 }, and pair 0 must NOT have been launched.
    assert_eq!(
        submit_batches(&mut links, &mut batches, Operation::Write),
        Err(EngineError::LinkBusy { index: 1 })
    );
    assert!(!links[0].is_in_flight());
    assert!(!batches[0].is_in_flight());
    assert!(batches[0].results().iter().all(IoStatus::is_not_completed));
    for i in 0..4 {
        assert_eq!(
            verify_pattern(&batches[0].items()[i].buffer),
            900 + i as u64
        );
    }
    assert_eq!(
        gate.arrived(),
        4,
        "rejected multi-pair submit must not launch pair 0"
    );

    // Submit pair 0 as well; both pairs are now in flight (8 gated calls).
    submit_batch(&mut links[0], &mut batches[0], Operation::Write).unwrap();
    gate.wait_arrived(8);

    // Swapping the links pairs each in-flight batch with the other link.
    links.swap(0, 1);
    assert_eq!(
        finish_batches(&mut links, &mut batches, Operation::Write),
        Err(EngineError::FlightMismatch {
            index: 0,
            reason: FlightMismatchReason::WrongBatchOrLink
        })
    );
    // A length mismatch is still detected first even while flights exist.
    assert_eq!(
        finish_batches(&mut links[..1], &mut batches, Operation::Write),
        Err(EngineError::LengthMismatch {
            links: 1,
            batches: 2
        })
    );
    // Nothing was modified by the rejected finishes.
    assert!(links.iter().all(|l| l.is_in_flight()));
    assert!(batches.iter().all(|b| b.is_in_flight()));

    // Restore the pairing; the flights complete normally once the gate opens.
    links.swap(0, 1);
    gate.open();
    finish_batches(&mut links, &mut batches, Operation::Write).unwrap();
    assert!(is_success_slice(batches[0].results()));
    assert!(is_success_slice(batches[1].results()));
    assert!(!links[0].is_in_flight());
    assert!(!links[1].is_in_flight());
    assert_eq!(gate.total_calls(), 8);

    // Finishing already idle pairs again is a valid no-op.
    finish_batches(&mut links, &mut batches, Operation::Write).unwrap();
    finish_batch(&mut links[0], &mut batches[0], Operation::Read).unwrap();
    assert_eq!(gate.total_calls(), 8);
}

#[test]
fn backend_panic_is_reported_as_io_error_and_pool_survives() {
    let backend = Arc::new(PanicBackend {
        inner: MemoryBlocks::new(16),
        panic_block: 2,
    });
    let mut link = IoLink::new(backend.clone(), 0, 8).unwrap(); // 7 slots, 7 workers
    let mut batch = IoBatch::new(4);
    for i in 0..4 {
        batch.set_request(i, i as u64, AlignedBuffer::new_blocks(1));
    }
    batch.set_count(4);
    submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Read).unwrap();

    assert_eq!(batch.results()[0], IoStatus::Success);
    assert_eq!(batch.results()[1], IoStatus::Success);
    match &batch.results()[2] {
        IoStatus::IoError { os_code, message } => {
            assert_eq!(*os_code, None);
            assert!(message.contains("backend panicked"), "message: {message}");
            assert!(
                message.contains("simulated backend bug at block 2"),
                "message: {message}"
            );
        }
        other => panic!("expected IoError from panic, got {other:?}"),
    }
    assert_eq!(batch.results()[3], IoStatus::Success);
    // The panicked job's buffer was still returned to its slot.
    for i in 0..4 {
        assert_eq!(batch.items()[i].buffer.blocks(), 1);
    }

    // The worker survived the panic: replaying other blocks works.
    for i in 0..4 {
        batch.set_request(i, 4 + i as u64, block_with(6000 + i as u64));
    }
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(is_success_slice(batch.results()));
    for i in 0..4 {
        let mut probe = AlignedBuffer::new_blocks(1);
        backend.inner.read_at(4 + i as u64, &mut probe).unwrap();
        assert_eq!(verify_pattern(&probe), 6000 + i as u64);
    }
}

#[test]
fn drop_mid_flight_joins_workers_and_abandons_buffers() {
    let backend = Arc::new(GateBackend::new(16));
    let mut link = IoLink::new(backend.clone(), 0, 4).unwrap(); // 3 workers
    let mut batch = IoBatch::new(6);
    for i in 0..6 {
        batch.set_request(i, i as u64, AlignedBuffer::new_blocks(1));
    }
    batch.set_count(6);
    submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
    backend.wait_arrived(3);
    assert_eq!(backend.arrived(), 3);
    for i in 0..3 {
        assert!(batch.items()[i].buffer.is_empty());
        assert_eq!(batch.results()[i], IoStatus::Pending);
    }

    // Open the gate from another thread shortly after drop starts; drop must
    // block until the three gated backend calls return and the workers join.
    let opener = {
        let backend = Arc::clone(&backend);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(60));
            backend.open();
        })
    };
    let started = Instant::now();
    drop(link);
    let elapsed = started.elapsed();
    opener.join().unwrap();
    assert!(
        elapsed >= Duration::from_millis(30),
        "drop returned before the in-flight gated calls finished ({elapsed:?})"
    );
    // Workers drained wave 0 only; the three in-flight buffers were abandoned
    // with their completions, later-wave buffers are still in the batch.
    assert_eq!(backend.total_calls(), 3);
    for i in 0..3 {
        assert!(batch.items()[i].buffer.is_empty());
        assert_eq!(batch.results()[i], IoStatus::Pending);
    }
    for i in 3..6 {
        assert_eq!(batch.items()[i].buffer.blocks(), 1);
        assert_eq!(batch.results()[i], IoStatus::NotCompleted);
    }
    // The abandoned batch still reports itself as in flight (its link is gone),
    // so it cannot be submitted elsewhere; dropping it releases everything.
    assert!(batch.is_in_flight());
    drop(batch);

    // Dropping an idle link is immediate and spawns/joins cleanly.
    let idle_backend = Arc::new(CountingBackend::new(4));
    let link = IoLink::new(idle_backend.clone(), 0, 4).unwrap();
    drop(link);
    assert_eq!(idle_backend.total(), 0);
}

#[test]
fn dropping_batch_mid_flight_leaves_link_busy_until_dropped() {
    let backend = Arc::new(GateBackend::new(16));
    let mut link = IoLink::new(backend.clone(), 0, 4).unwrap(); // 3 workers
    let mut batch = IoBatch::new(6);
    for i in 0..6 {
        batch.set_request(i, i as u64, AlignedBuffer::new_blocks(1));
    }
    batch.set_count(6);
    submit_batch(&mut link, &mut batch, Operation::Read).unwrap();
    backend.wait_arrived(3);

    // Dropping the batch orphans the link's flight: its remaining half stays
    // in flight, so the link refuses new submissions until it is dropped.
    drop(batch);
    assert!(link.is_in_flight());
    let mut other = IoBatch::new(2);
    for i in 0..2 {
        other.set_request(i, i as u64, AlignedBuffer::new_blocks(1));
    }
    other.set_count(2);
    assert_eq!(
        submit_batch(&mut link, &mut other, Operation::Read),
        Err(EngineError::LinkBusy { index: 0 })
    );
    assert!(!other.is_in_flight());
    assert!(other.results().iter().all(IoStatus::is_not_completed));

    // Dropping the orphaned link waits for the gated workers and releases
    // their completions (the abandoned buffers) safely.
    let opener = {
        let backend = Arc::clone(&backend);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            backend.open();
        })
    };
    drop(link);
    opener.join().unwrap();
    assert_eq!(backend.total_calls(), 3, "only the first wave was launched");
}

#[test]
fn link_construction_depth_edges_and_single_slot_waves() {
    let backend: Arc<dyn BlockBackend> = Arc::new(MemoryBlocks::new(8));
    assert!(matches!(
        IoLink::new(backend.clone(), 0, 0),
        Err(LinkError::ZeroQueueDepth)
    ));
    assert!(matches!(
        IoLink::with_workers(backend.clone(), 0, 4, 0),
        Err(LinkError::ZeroWorkers)
    ));
    assert!(matches!(
        IoLink::with_workers(backend.clone(), 0, 0, 0),
        Err(LinkError::ZeroQueueDepth)
    ));
    assert!(LinkError::ZeroQueueDepth
        .to_string()
        .contains("queue depth"));
    assert!(LinkError::ZeroWorkers.to_string().contains("worker"));

    assert_eq!(wave_slots_for(0), 1);
    assert_eq!(wave_slots_for(1), 1);
    assert_eq!(wave_slots_for(2), 1);
    assert_eq!(wave_slots_for(3), 2);
    assert_eq!(wave_slots_for(16), 15);
    assert_eq!(wave_slots_for(256), 255);

    let link = IoLink::new(backend.clone(), 0, 1).unwrap();
    assert_eq!(link.queue_depth(), 1);
    assert_eq!(link.wave_slots(), 1);
    assert_eq!(link.worker_count(), 1);
    assert!(link.id() > 0);
    let text = format!("{link:?}");
    assert!(text.contains("IoLink"));
    assert!(text.contains("wave_slots: 1"));
    drop(link);

    let link = IoLink::with_workers(backend.clone(), 0, 256, 32).unwrap();
    assert_eq!(link.wave_slots(), 255);
    assert_eq!(link.worker_count(), 32);
    // 3 Arcs: the local `backend`, the link's `backend` field and the worker
    // pool's copy held by the worker threads.
    assert_eq!(Arc::strong_count(link.backend()), 3);
    drop(link);
    assert_eq!(Arc::strong_count(&backend), 1);

    // Worker count is clamped to the number of wave slots.
    let link = IoLink::with_workers(backend.clone(), 0, 4, 32).unwrap();
    assert_eq!(link.wave_slots(), 3);
    assert_eq!(link.worker_count(), 3);
    drop(link);

    // Link beyond the end of the backend: zero blocks, all requests invalid.
    let mut beyond = IoLink::new(backend.clone(), 100, 4).unwrap();
    assert_eq!(beyond.block_count(), 0);
    let mut batch = IoBatch::new(2);
    batch.set_request(0, 0, block_with(1));
    batch.set_request(1, 1, block_with(2));
    batch.set_count(2);
    submit_batch(&mut beyond, &mut batch, Operation::Read).unwrap();
    finish_batch(&mut beyond, &mut batch, Operation::Read).unwrap();
    assert!(batch.results().iter().all(IoStatus::is_not_completed));

    // queue_depth = 1 runs one request per wave: only item 0 is Pending after
    // submit, and all four complete after finish.
    let counting = Arc::new(CountingBackend::new(8));
    let mut serial = IoLink::new(counting.clone(), 0, 1).unwrap();
    let mut batch = IoBatch::new(4);
    for i in 0..4 {
        batch.set_request(i, i as u64, block_with(300 + i as u64));
    }
    batch.set_count(4);
    submit_batch(&mut serial, &mut batch, Operation::Write).unwrap();
    assert_eq!(batch.results()[0], IoStatus::Pending);
    for i in 1..4 {
        assert_eq!(batch.results()[i], IoStatus::NotCompleted);
    }
    finish_batch(&mut serial, &mut batch, Operation::Write).unwrap();
    assert!(is_success_slice(batch.results()));
    assert_eq!(counting.writes(), 4);
}

#[test]
fn concurrent_links_stress_memory_backend() {
    const THREADS: usize = 4;
    const PARTITION: usize = 256;
    const TOTAL: usize = THREADS * PARTITION;
    const SEED_STRIDE: u64 = 1_000_000_000;
    const OPS_PER_THREAD: usize = 250;

    let backend = Arc::new(MemoryBlocks::new(TOTAL as u64));
    let mut handles = Vec::new();
    for t in 0..THREADS {
        let backend = Arc::clone(&backend);
        handles.push(std::thread::spawn(move || {
            let first = (t * PARTITION) as u64;
            let mut link = IoLink::new(backend.clone(), first, 32).unwrap();
            // The link can address blocks first..TOTAL; this thread only uses
            // its own 256-block partition (first..first + PARTITION).
            assert_eq!(link.block_count(), TOTAL as u64 - first);
            assert_eq!(link.first_block(), first);
            let mut rng = XorShift64::new(0x1234_5678 + t as u64 * 977);

            // Initialise this thread's partition with generation 0 patterns.
            let mut batch = IoBatch::new(64);
            for chunk_start in (0..PARTITION).step_by(64) {
                let n = 64.min(PARTITION - chunk_start);
                for i in 0..n {
                    let local = (chunk_start + i) as u64;
                    let block = first + local;
                    let seed = (t as u64 + 1) * SEED_STRIDE + block; // generation 0
                    batch.set_request(i, local, block_with(seed));
                }
                batch.set_count(n as u32);
                submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
                finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
                assert!(is_success_slice(&batch.results()[..n]), "init thread {t}");
                assert!(batch.results()[n..].iter().all(IoStatus::is_not_completed));
            }

            // Random write/read rounds with varying active counts.
            for op_index in 0..OPS_PER_THREAD {
                let gen = op_index as u64 + 1;
                let n = 1 + rng.below(40) as usize;
                let is_write = rng.next_u64() & 1 == 0;
                for i in 0..n {
                    let local = rng.below(PARTITION as u64);
                    if is_write {
                        let block = first + local;
                        let seed = (t as u64 + 1) * SEED_STRIDE + gen * TOTAL as u64 + block;
                        batch.set_request(i, local, block_with(seed));
                    } else {
                        batch.set_request(i, local, AlignedBuffer::new_blocks(1));
                    }
                }
                batch.set_count(n as u32);
                let op = if is_write {
                    Operation::Write
                } else {
                    Operation::Read
                };
                submit_batch(&mut link, &mut batch, op).unwrap();
                finish_batch(&mut link, &mut batch, op).unwrap();
                assert!(
                    is_success_slice(&batch.results()[..n]),
                    "thread {t} op {op_index}"
                );
                assert!(batch.results()[n..].iter().all(IoStatus::is_not_completed));
                if !is_write {
                    for i in 0..n {
                        let local = batch.items()[i].block;
                        let block = first + local;
                        let seed = verify_pattern(&batch.items()[i].buffer);
                        let owner = seed / SEED_STRIDE - 1;
                        let off = seed % SEED_STRIDE;
                        let seen_global = off % TOTAL as u64;
                        let seen_gen = off / TOTAL as u64;
                        assert_eq!(owner, t as u64, "seed {seed} owned by another thread");
                        assert_eq!(seen_global, block, "seed {seed} from another block");
                        assert!(seen_gen <= gen, "seed {seed} from the future");
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("stress thread panicked");
    }

    // Final verification of all 1024 blocks through the backend trait.
    for block in 0..TOTAL as u64 {
        let mut buf = AlignedBuffer::new_blocks(1);
        backend.read_at(block, &mut buf).unwrap();
        let seed = verify_pattern(&buf);
        let owner = seed / SEED_STRIDE - 1;
        let off = seed % SEED_STRIDE;
        let seen_global = off % TOTAL as u64;
        assert_eq!(
            owner,
            block / PARTITION as u64,
            "block {block} owner mismatch"
        );
        assert_eq!(
            seen_global, block,
            "block {block} content from another block"
        );
    }
}

// ---------------------------------------------------------------------------
// Engine + AlignedFile integration
// ---------------------------------------------------------------------------

static NEXT_TEMP_FILE: AtomicU64 = AtomicU64::new(0);

struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join("loki-io-tests");
        fs::create_dir_all(&dir).unwrap();
        let unique = NEXT_TEMP_FILE.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("{tag}-{}-{unique}.bin", std::process::id()));
        let _ = fs::remove_file(&path);
        Self { path }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[test]
fn aligned_file_engine_random_roundtrip_and_replay() {
    const TOTAL_BLOCKS: u64 = 256;
    const HALF: u64 = 128;
    const WRITE_PER_ROUND: usize = 40;
    const READ_CHUNK: usize = 64;

    let tmp = TempFile::new("engine-file");
    let file = Arc::new(AlignedFile::create(&tmp.path, TOTAL_BLOCKS).unwrap());
    assert_eq!(file.block_count(), TOTAL_BLOCKS);
    assert_eq!(file.byte_len(), TOTAL_BLOCKS * BLOCK_SIZE as u64);

    let mut links = [
        IoLink::new(file.clone(), 0, 16).unwrap(), // wave slots 15
        IoLink::new(file.clone(), HALF, 16).unwrap(), // wave slots 15, covers 128..256
    ];
    let mut batches = [IoBatch::new(READ_CHUNK), IoBatch::new(READ_CHUNK)];
    let mut expected: Vec<Option<u64>> = vec![None; TOTAL_BLOCKS as usize];
    let mut rng = XorShift64::new(0xF11E_1234);

    // Three write rounds over random distinct blocks in each link's half.
    for round in 0..3u64 {
        for (l, link) in links.iter().enumerate() {
            let first = link.first_block();
            let picks = distinct_blocks(&mut rng, HALF, WRITE_PER_ROUND);
            let batch = &mut batches[l];
            for (i, &local) in picks.iter().enumerate() {
                let global = first + local;
                let seed = 100_000 * (round + 1) + global;
                batch.set_request(i, local, block_with(seed));
                expected[global as usize] = Some(seed);
            }
            batch.set_count(WRITE_PER_ROUND as u32);
        }
        submit_batches(&mut links, &mut batches, Operation::Write).unwrap();
        for l in 0..2 {
            for i in 0..links[l].wave_slots() {
                assert_eq!(batches[l].results()[i], IoStatus::Pending);
                assert!(batches[l].items()[i].buffer.is_empty());
            }
        }
        finish_batches(&mut links, &mut batches, Operation::Write).unwrap();
        for (l, batch) in batches.iter().enumerate() {
            assert!(
                is_success_slice(&batch.results()[..WRITE_PER_ROUND]),
                "link {l} round {round}"
            );
            assert!(batch.results()[WRITE_PER_ROUND..]
                .iter()
                .all(IoStatus::is_not_completed));
            for i in 0..WRITE_PER_ROUND {
                assert_eq!(batch.items()[i].buffer.blocks(), 1);
            }
        }
    }

    // Read every block of both halves through the engine and verify against
    // the expected state (written seed or untouched zeros).
    for chunk in 0..(HALF as usize / READ_CHUNK) {
        for (l, _link) in links.iter().enumerate() {
            let batch = &mut batches[l];
            for i in 0..READ_CHUNK {
                let local = (chunk * READ_CHUNK + i) as u64;
                batch.set_request(i, local, AlignedBuffer::new_blocks(1));
            }
            batch.set_count(READ_CHUNK as u32);
        }
        submit_batches(&mut links, &mut batches, Operation::Read).unwrap();
        finish_batches(&mut links, &mut batches, Operation::Read).unwrap();
        for (l, link) in links.iter().enumerate() {
            let first = link.first_block();
            let batch = &batches[l];
            assert!(is_success_slice(batch.results()), "link {l} chunk {chunk}");
            for i in 0..READ_CHUNK {
                let local = (chunk * READ_CHUNK + i) as u64;
                let global = first + local;
                let buf = &batch.items()[i].buffer;
                match expected[global as usize] {
                    Some(seed) => assert_eq!(
                        verify_pattern(buf),
                        seed,
                        "block {global} should hold seed {seed}"
                    ),
                    None => assert!(
                        buf.iter().all(|&b| b == 0),
                        "block {global} should still be zero"
                    ),
                }
            }
        }
    }

    // Cross-check a few blocks directly through the AlignedFile backend.
    for _ in 0..16 {
        let global = rng.below(TOTAL_BLOCKS);
        let mut buf = AlignedBuffer::new_blocks(1);
        file.read_at(global, &mut buf).unwrap();
        match expected[global as usize] {
            Some(seed) => assert_eq!(verify_pattern(&buf), seed),
            None => assert!(buf.iter().all(|&b| b == 0)),
        }
    }

    // Ensure workers are joined and handles released before the temp file is
    // removed by the guard.
    drop(links);
    drop(batches);
    assert_eq!(fs::metadata(&tmp.path).unwrap().len(), TOTAL_BLOCKS * 4096);
}

#[test]
fn rejecting_submission_does_not_touch_the_backend() {
    // Small regression guard for "no I/O on rejected batches": a failing
    // submission must never reach the backend.
    let backend = Arc::new(CountingBackend::new(8));
    let mut link = IoLink::new(backend.clone(), 0, 4).unwrap();
    let mut batch = IoBatch::new(2);
    batch.set_request(0, 0, block_with(1));
    batch.set_request(1, 1, block_with(2));
    batch.set_count(3); // > capacity 2
    submit_batch(&mut link, &mut batch, Operation::Write).unwrap();
    finish_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert_eq!(backend.total(), 0);
    assert_eq!(backend.writes(), 0);
    assert!(batch.results().iter().all(IoStatus::is_not_completed));
}
