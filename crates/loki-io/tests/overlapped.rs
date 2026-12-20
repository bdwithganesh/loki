//! Integration tests for the overlapped / IOCP backend (`OverlappedFile`,
//! `OverlappedBatch`, `OverlappedLink`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use loki_io::{
    finish_overlapped_batch, finish_overlapped_batches, submit_overlapped_batch,
    submit_overlapped_batches, AlignedBuffer, AlignedFile, AlignedFileError, BackendErrorKind,
    BlockBackend, EngineError, FlightMismatchReason, IoBatch, IoStatus, LinkError, Operation,
    OverlappedEngine, OverlappedFile, OverlappedLink, OverlappedRequest, BLOCK_SIZE,
};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

/// Unique temp path removed on drop (also removes the file if a test panics).
struct TempPath {
    path: PathBuf,
}

impl TempPath {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join("loki-io-overlapped-tests");
        fs::create_dir_all(&dir).expect("create temp test dir");
        let unique = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("{tag}-{}-{unique}.bin", std::process::id()));
        let _ = fs::remove_file(&path);
        Self { path }
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn fill_pattern(seed: u64, bytes: &mut [u8]) {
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

fn block_buffer(seed: u64) -> AlignedBuffer {
    let mut buf = AlignedBuffer::new_blocks(1);
    fill_pattern(seed, buf.as_mut_slice());
    buf
}

/// Fill each block of `buf` with a pattern tagged `seed_base + block_index`.
fn fill_blocks(seed_base: u64, buf: &mut AlignedBuffer) {
    for i in 0..buf.blocks() {
        fill_pattern(seed_base + i as u64, buf.block_mut(i).unwrap());
    }
}

fn expected_blocks(seed_base: u64, blocks: usize) -> AlignedBuffer {
    let mut buf = AlignedBuffer::new_blocks(blocks);
    fill_blocks(seed_base, &mut buf);
    buf
}

fn request(index: usize, first_block: u64, buffer: AlignedBuffer) -> OverlappedRequest {
    OverlappedRequest {
        index,
        first_block,
        buffer,
    }
}

// ---------------------------------------------------------------------------
// Construction, metadata, trait-based synchronous convenience
// ---------------------------------------------------------------------------

#[test]
fn create_open_metadata_and_roundtrip() {
    let tmp = TempPath::new("create-open");
    let file = OverlappedFile::create(tmp.path(), 64).unwrap();
    assert_eq!(file.block_count(), 64);
    assert_eq!(file.byte_len(), 64 * BLOCK_SIZE as u64);
    assert_eq!(file.path(), tmp.path());
    assert_eq!(file.is_unbuffered(), cfg!(windows));
    assert_eq!(file.is_native_iocp(), cfg!(windows));
    let desc = file.describe();
    assert!(desc.contains("OverlappedFile"), "{desc}");
    assert!(desc.contains("64 blocks"), "{desc}");
    assert_eq!(fs::metadata(tmp.path()).unwrap().len(), 64 * 4096);
    assert!(!format!("{file:?}").is_empty());

    // Freshly preallocated container reads back as zeros through the async API.
    let batch = file.submit(
        Operation::Read,
        vec![
            request(7, 0, AlignedBuffer::new_blocks(1)),
            request(3, 63, AlignedBuffer::new_blocks(1)),
        ],
    );
    let completions = batch.into_completions();
    assert_eq!(completions.len(), 2);
    // Sorted by caller index.
    assert_eq!(completions[0].index, 3);
    assert_eq!(completions[1].index, 7);
    for completion in &completions {
        assert_eq!(completion.status, IoStatus::Success);
        assert_eq!(completion.bytes_transferred, BLOCK_SIZE);
        assert!(completion.buffer.iter().all(|&b| b == 0));
    }

    // Borrowed BlockBackend convenience API: write_at clones, read_at moves the
    // buffer through the async engine without copying.
    let multi = expected_blocks(9000, 3);
    file.write_at(5, &multi).unwrap();
    let mut got = AlignedBuffer::new_blocks(3);
    got.fill(0xEE);
    file.read_at(5, &mut got).unwrap();
    assert_eq!(got, multi);
    file.flush().unwrap();

    // Async multi-block write is visible through a separate synchronous
    // AlignedFile, and synchronous writes are visible to async reads.
    let mut big = expected_blocks(12_000, 4);
    fill_blocks(12_000, &mut big);
    let batch = file.submit(Operation::Write, vec![request(0, 10, big.clone())]);
    assert_eq!(batch.into_completions()[0].status, IoStatus::Success);
    drop(file);

    let sync = AlignedFile::open(tmp.path()).unwrap();
    let mut via_sync = AlignedBuffer::new_blocks(4);
    sync.read_at(10, &mut via_sync).unwrap();
    assert_eq!(via_sync, big);
    // Overwrite two blocks through the synchronous backend and read them back
    // through a freshly opened OverlappedFile.
    let mut replacement = expected_blocks(55_000, 2);
    fill_blocks(55_000, &mut replacement);
    sync.write_at(12, &replacement).unwrap();
    sync.flush().unwrap();
    drop(sync);

    let file = OverlappedFile::open(tmp.path()).unwrap();
    assert_eq!(file.block_count(), 64);
    assert_eq!(file.is_native_iocp(), cfg!(windows));
    let completions = file
        .submit(
            Operation::Read,
            vec![request(0, 10, AlignedBuffer::new_blocks(4))],
        )
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    assert_eq!(completions[0].bytes_transferred, 4 * BLOCK_SIZE);
    let mut expected = big.clone();
    expected
        .block_mut(2)
        .unwrap()
        .copy_from_slice(replacement.block(0).unwrap());
    expected
        .block_mut(3)
        .unwrap()
        .copy_from_slice(replacement.block(1).unwrap());
    assert_eq!(completions[0].buffer, expected);
    drop(file);

    // open_or_create: existing matching size reopens; missing creates;
    // mismatched size is rejected.
    let reopened = OverlappedFile::open_or_create(tmp.path(), 64).unwrap();
    assert_eq!(reopened.block_count(), 64);
    drop(reopened);
    match OverlappedFile::open_or_create(tmp.path(), 65) {
        Err(AlignedFileError::SizeMismatch { expected, actual }) => {
            assert_eq!(expected, 65 * BLOCK_SIZE as u64);
            assert_eq!(actual, 64 * BLOCK_SIZE as u64);
        }
        other => panic!("expected SizeMismatch, got {other:?}"),
    }
    // create on an existing path fails with AlreadyExists.
    match OverlappedFile::create(tmp.path(), 64) {
        Err(AlignedFileError::Io(err)) => {
            assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists)
        }
        other => panic!("expected AlreadyExists, got {other:?}"),
    }

    let missing = TempPath::new("created-by-open-or-create");
    let created = OverlappedFile::open_or_create(missing.path(), 5).unwrap();
    assert_eq!(created.block_count(), 5);
    assert_eq!(fs::metadata(missing.path()).unwrap().len(), 5 * 4096);
    let mut buf = expected_blocks(777, 1);
    fill_blocks(777, &mut buf);
    let completions = created
        .submit(Operation::Write, vec![request(0, 4, buf.clone())])
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    drop(created);
    let reopened = OverlappedFile::open_or_create(missing.path(), 5).unwrap();
    let completions = reopened
        .submit(
            Operation::Read,
            vec![request(0, 4, AlignedBuffer::new_blocks(1))],
        )
        .into_completions();
    assert_eq!(completions[0].buffer, buf);

    // Zero-block container.
    let zero = TempPath::new("zero");
    let file = OverlappedFile::create(zero.path(), 0).unwrap();
    assert_eq!(file.block_count(), 0);
    assert_eq!(file.byte_len(), 0);
    let completions = file
        .submit(
            Operation::Read,
            vec![request(0, 0, AlignedBuffer::new_blocks(1))],
        )
        .into_completions();
    assert!(completions[0].status.is_error());
    drop(file);
    assert_eq!(OverlappedFile::open(zero.path()).unwrap().block_count(), 0);

    // Overflowing block count is rejected before touching the filesystem.
    let overflow = TempPath::new("overflow");
    match OverlappedFile::create(overflow.path(), u64::MAX) {
        Err(AlignedFileError::SizeOverflow { blocks }) => assert_eq!(blocks, u64::MAX),
        other => panic!("expected SizeOverflow, got {other:?}"),
    }
    assert!(!overflow.path().exists());
}

#[test]
fn open_validation_errors() {
    let dir = std::env::temp_dir().join("loki-io-overlapped-tests");
    fs::create_dir_all(&dir).unwrap();
    let bad = TempPath::new("misaligned");
    fs::write(bad.path(), vec![0u8; 5000]).unwrap();
    match OverlappedFile::open(bad.path()) {
        Err(AlignedFileError::InvalidSize { len }) => assert_eq!(len, 5000),
        other => panic!("expected InvalidSize, got {other:?}"),
    }
    let missing_parent = dir.join(format!(
        "missing-parent-{}-{}",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    match OverlappedFile::open(missing_parent.join("nope.bin")) {
        Err(AlignedFileError::Io(err)) => assert!(err.raw_os_error().is_some()),
        other => panic!("expected Io error, got {other:?}"),
    }
    // Missing file with open() (not open_or_create) is NotFound.
    let absent = TempPath::new("absent");
    match OverlappedFile::open(absent.path()) {
        Err(AlignedFileError::Io(err)) => {
            assert_eq!(err.kind(), std::io::ErrorKind::NotFound)
        }
        other => panic!("expected NotFound, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Random multi-block roundtrips against AlignedFile
// ---------------------------------------------------------------------------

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
        (self.next_u64() >> 32) % n
    }
}

#[test]
fn random_multiblock_roundtrip_matches_aligned_file() {
    const BLOCKS: u64 = 512;
    let tmp = TempPath::new("random-roundtrip");
    let file = Arc::new(OverlappedFile::create(tmp.path(), BLOCKS).unwrap());
    let mut rng = XorShift64::new(0xC0FF_EE00_1234_5678);

    // Phase 1: async multi-block writes over random disjoint chunks covering
    // blocks 0..256, submitted in several overlapping batches.
    let mut regions: Vec<(u64, usize, u64)> = Vec::new(); // (first_block, blocks, seed_base)
    let mut next_block = 0u64;
    let mut seed = 100_000u64;
    while next_block < 256 {
        let max_len = (256 - next_block).min(8) as usize;
        let len = 1 + rng.below(max_len as u64) as usize;
        regions.push((next_block, len, seed));
        next_block += len as u64;
        seed += 1000;
    }
    for chunk in regions.chunks(8) {
        let requests: Vec<OverlappedRequest> = chunk
            .iter()
            .enumerate()
            .map(|(i, &(first, len, seed))| request(i, first, expected_blocks(seed, len)))
            .collect();
        let submitted = chunk.len();
        let completions = file.submit(Operation::Write, requests).into_completions();
        assert_eq!(completions.len(), submitted);
        for (i, completion) in completions.iter().enumerate() {
            assert_eq!(completion.index, i);
            assert_eq!(completion.status, IoStatus::Success);
            let (_, len, _) = chunk[i];
            assert_eq!(completion.bytes_transferred, len * BLOCK_SIZE);
            assert_eq!(completion.buffer.blocks(), len);
        }
    }
    file.flush().unwrap();

    // Verify through AlignedFile::read_at.
    {
        let sync = AlignedFile::open(tmp.path()).unwrap();
        for &(first, len, seed) in &regions {
            let mut got = AlignedBuffer::new_blocks(len);
            sync.read_at(first, &mut got).unwrap();
            assert_eq!(got, expected_blocks(seed, len), "region at block {first}");
        }
    }

    // Phase 2: synchronous AlignedFile writes over blocks 256..512, read back
    // through one large async batch of multi-block reads.
    let mut sync_regions: Vec<(u64, usize, u64)> = Vec::new();
    {
        let sync = AlignedFile::open(tmp.path()).unwrap();
        let mut b = 256u64;
        let mut s = 9_000_000u64;
        while b < BLOCKS {
            let max_len = (BLOCKS - b).min(8) as usize;
            let len = 1 + rng.below(max_len as u64) as usize;
            let buf = expected_blocks(s, len);
            sync.write_at(b, &buf).unwrap();
            sync_regions.push((b, len, s));
            b += len as u64;
            s += 1000;
        }
        sync.flush().unwrap();
    }
    let requests: Vec<OverlappedRequest> = sync_regions
        .iter()
        .enumerate()
        .map(|(i, &(first, len, _))| request(i, first, AlignedBuffer::new_blocks(len)))
        .collect();
    let submitted = sync_regions.len();
    let completions = file.submit(Operation::Read, requests).into_completions();
    assert_eq!(completions.len(), submitted);
    for (i, completion) in completions.iter().enumerate() {
        assert_eq!(completion.index, i);
        assert_eq!(completion.status, IoStatus::Success);
        let (first, len, seed) = sync_regions[i];
        assert_eq!(completion.bytes_transferred, len * BLOCK_SIZE);
        assert_eq!(
            completion.buffer,
            expected_blocks(seed, len),
            "async read at block {first}"
        );
    }
}

// ---------------------------------------------------------------------------
// Batch sizes, queue depth, polling, zero-length requests
// ---------------------------------------------------------------------------

#[test]
fn batch_sizes_depth_poll_and_zero_requests() {
    const BLOCKS: u64 = 2048;
    let tmp = TempPath::new("batch-sizes");
    // Prefill with per-block patterns via multi-block async writes.
    let file = Arc::new(OverlappedFile::create(tmp.path(), BLOCKS).unwrap());
    let mut chunk = 0u64;
    while chunk < BLOCKS {
        let len = (BLOCKS - chunk).min(32) as usize;
        let buf = expected_blocks(chunk, len);
        let completions = file
            .submit(Operation::Write, vec![request(0, chunk, buf)])
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
        chunk += len as u64;
    }
    file.flush().unwrap();

    // Empty batch completes immediately.
    let mut empty = file.submit(Operation::Read, Vec::new());
    assert_eq!(empty.len(), 0);
    assert!(empty.is_empty());
    assert_eq!(empty.operation(), Operation::Read);
    assert!(empty.is_complete());
    assert_eq!(empty.remaining(), 0);
    assert!(empty.wait().is_empty());
    assert!(empty.poll());
    assert!(empty.cancel().is_empty());

    // Various queue depths and multi-block buffers.
    for &(count, blocks_per_req) in &[
        (1usize, 1usize),
        (2, 1),
        (17, 1),
        (64, 1),
        (128, 4),
        (256, 4),
    ] {
        let total_needed = count * blocks_per_req;
        assert!(total_needed as u64 <= BLOCKS);
        let mut rng = XorShift64::new(0x1234_0000 + count as u64);
        let spans: Vec<(u64, usize)> = (0..count)
            .map(|_| {
                let first = rng.below((BLOCKS - blocks_per_req as u64 + 1) as u64);
                (first, blocks_per_req)
            })
            .collect();
        let requests: Vec<OverlappedRequest> = spans
            .iter()
            .enumerate()
            .map(|(i, &(first, len))| request(i, first, AlignedBuffer::new_blocks(len)))
            .collect();
        let mut batch = file.submit(Operation::Read, requests);
        assert_eq!(batch.len(), count);
        assert_eq!(batch.operation(), Operation::Read);
        assert!(!batch.is_empty());
        // Poll until complete (may take one or more rounds).
        let start = Instant::now();
        while !batch.poll() {
            std::thread::yield_now();
        }
        assert!(batch.is_complete());
        assert_eq!(batch.remaining(), 0);
        assert!(start.elapsed().as_secs() < 30, "batch poll took too long");
        let completions = batch.completions();
        assert_eq!(completions.len(), count);
        for (i, completion) in completions.iter().enumerate() {
            assert_eq!(completion.index, i, "completions sorted by caller index");
            assert_eq!(completion.status, IoStatus::Success);
            let (first, len) = spans[i];
            assert_eq!(completion.bytes_transferred, len * BLOCK_SIZE);
            assert_eq!(
                completion.buffer,
                expected_blocks(first, len),
                "count={count} blocks_per_req={blocks_per_req} i={i}"
            );
        }
        // Re-poll/wait/cancel on an already-complete batch are stable.
        assert!(batch.poll());
        assert_eq!(batch.wait().len(), count);
        assert_eq!(batch.cancel().len(), count);
    }

    // Zero-block buffers: no-op success within range, error beyond capacity.
    let completions = file
        .submit(
            Operation::Read,
            vec![
                request(0, 0, AlignedBuffer::empty()),
                request(1, BLOCKS, AlignedBuffer::empty()),
                request(2, BLOCKS + 1, AlignedBuffer::empty()),
            ],
        )
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    assert_eq!(completions[0].bytes_transferred, 0);
    assert_eq!(completions[0].buffer.blocks(), 0);
    assert_eq!(completions[1].status, IoStatus::Success);
    assert_eq!(completions[1].bytes_transferred, 0);
    assert!(completions[2].status.is_error());
    assert_eq!(completions[2].bytes_transferred, 0);
}

// ---------------------------------------------------------------------------
// Multi-threaded stress over one OverlappedFile
// ---------------------------------------------------------------------------

#[test]
fn concurrent_threads_stress_batches() {
    const THREADS: usize = 4;
    const BLOCKS_PER_THREAD: u64 = 128;
    const BLOCKS: u64 = THREADS as u64 * BLOCKS_PER_THREAD;
    const BATCH: usize = 8;
    let tmp = TempPath::new("stress");
    let file = Arc::new(OverlappedFile::create(tmp.path(), BLOCKS).unwrap());

    let mut handles = Vec::new();
    for t in 0..THREADS {
        let file = Arc::clone(&file);
        handles.push(std::thread::spawn(move || {
            let base = t as u64 * BLOCKS_PER_THREAD;
            let mut ops = 0usize;
            // Each round writes all 128 owned blocks in batches of 8 (16
            // requests) and reads them back in batches of 8 (16 more).
            for round in 0..6u64 {
                for chunk in 0..(BLOCKS_PER_THREAD as usize / BATCH) {
                    let first = base + (chunk * BATCH) as u64;
                    let requests: Vec<OverlappedRequest> = (0..BATCH)
                        .map(|i| {
                            let block = first + i as u64;
                            request(i, block, block_buffer(round * 1_000_000 + block + 1))
                        })
                        .collect();
                    let completions = file.submit(Operation::Write, requests).into_completions();
                    for (i, c) in completions.iter().enumerate() {
                        assert_eq!(c.index, i);
                        assert_eq!(c.status, IoStatus::Success);
                        assert_eq!(c.bytes_transferred, BLOCK_SIZE);
                    }
                    ops += BATCH;
                }
                for chunk in 0..(BLOCKS_PER_THREAD as usize / BATCH) {
                    let first = base + (chunk * BATCH) as u64;
                    let requests: Vec<OverlappedRequest> = (0..BATCH)
                        .map(|i| request(i, first + i as u64, AlignedBuffer::new_blocks(1)))
                        .collect();
                    let mut batch = file.submit(Operation::Read, requests);
                    let completions = batch.wait();
                    for (i, c) in completions.iter().enumerate() {
                        assert_eq!(c.index, i);
                        assert_eq!(c.status, IoStatus::Success);
                        assert_eq!(c.bytes_transferred, BLOCK_SIZE);
                        let block = first + i as u64;
                        assert_eq!(
                            c.buffer,
                            block_buffer(round * 1_000_000 + block + 1),
                            "thread {t} block {block} round {round}"
                        );
                    }
                    ops += BATCH;
                }
            }
            assert!(ops >= 1000, "stress thread did {ops} ops");
            ops
        }));
    }
    let mut total_ops = 0;
    for handle in handles {
        total_ops += handle.join().expect("stress thread panicked");
    }
    assert!(total_ops >= 4 * 1000);

    // File is still consistent after all threads finish.
    drop(file);
    let sync = AlignedFile::open(tmp.path()).unwrap();
    for t in 0..THREADS as u64 {
        for i in 0..BLOCKS_PER_THREAD {
            let block = t * BLOCKS_PER_THREAD + i;
            let mut got = AlignedBuffer::new_blocks(1);
            sync.read_at(block, &mut got).unwrap();
            assert_eq!(got, block_buffer(5 * 1_000_000 + block + 1));
        }
    }
}

// ---------------------------------------------------------------------------
// Cancellation and drop cleanup
// ---------------------------------------------------------------------------

#[test]
fn cancel_and_drop_mid_flight_drain_without_hanging() {
    const BLOCKS: u64 = 1024;
    let tmp = TempPath::new("cancel-drop");
    let file = Arc::new(OverlappedFile::create(tmp.path(), BLOCKS).unwrap());
    // Fill with per-block patterns.
    for chunk in 0..BLOCKS / 32 {
        let buf = expected_blocks(chunk * 32, 32);
        let completions = file
            .submit(Operation::Write, vec![request(0, chunk * 32, buf)])
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
    }
    file.flush().unwrap();

    // 1. Dropping a large in-flight batch immediately cancels and drains it.
    for round in 0..4 {
        let requests: Vec<OverlappedRequest> = (0..256usize)
            .map(|i| {
                request(
                    i,
                    ((i as u64) * 4 + round) % (BLOCKS - 4),
                    AlignedBuffer::new_blocks(4),
                )
            })
            .collect();
        let batch = file.submit(Operation::Read, requests);
        drop(batch);
        // The file remains usable after the drop.
        let completions = file
            .submit(
                Operation::Read,
                vec![request(0, round as u64, AlignedBuffer::new_blocks(1))],
            )
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
        assert_eq!(completions[0].buffer, expected_blocks(round as u64, 1));
    }

    // 2. Explicit cancel returns one completion per request; each is either
    //    the real success or ERROR_OPERATION_ABORTED (995).
    let requests: Vec<OverlappedRequest> = (0..256usize)
        .map(|i| {
            request(
                i,
                (i as u64 * 4) % (BLOCKS - 4),
                AlignedBuffer::new_blocks(4),
            )
        })
        .collect();
    let mut batch = file.submit(Operation::Read, requests);
    let completions = batch.cancel();
    assert_eq!(completions.len(), 256);
    let mut cancelled = 0usize;
    for (i, completion) in completions.iter().enumerate() {
        assert_eq!(completion.index, i);
        match &completion.status {
            IoStatus::Success => {
                assert_eq!(completion.bytes_transferred, 4 * BLOCK_SIZE);
                let first = (completion.index as u64 * 4) % (BLOCKS - 4);
                assert_eq!(completion.buffer, expected_blocks(first, 4));
            }
            IoStatus::IoError { os_code, .. } => {
                assert_eq!(
                    *os_code,
                    Some(995),
                    "expected ERROR_OPERATION_ABORTED: {completion:?}"
                );
                cancelled += 1;
            }
            other => panic!("unexpected cancel status {other}"),
        }
    }
    let _ = cancelled; // how many were still pending is timing dependent.
    assert!(batch.is_complete());
    assert_eq!(batch.remaining(), 0);
    assert_eq!(batch.completions().len(), 256);

    // 3. Dropping the OverlappedFile while a batch is in flight keeps the
    //    underlying handle alive through the batch.
    let owned = OverlappedFile::open(tmp.path()).unwrap();
    let requests: Vec<OverlappedRequest> = (0..64usize)
        .map(|i| {
            request(
                i,
                (i as u64 * 8) % (BLOCKS - 4),
                AlignedBuffer::new_blocks(4),
            )
        })
        .collect();
    let mut batch = owned.submit(Operation::Read, requests);
    drop(owned);
    let completions = batch.wait();
    assert_eq!(completions.len(), 64);
    for (i, completion) in completions.iter().enumerate() {
        assert_eq!(completion.status, IoStatus::Success);
        assert_eq!(completion.index, i);
        assert_eq!(
            completion.buffer,
            expected_blocks(completion.index as u64 * 8, 4)
        );
    }
    drop(batch);
    drop(file);

    // 4. Writes can be cancelled/dropped too; the container stays usable.
    let file = OverlappedFile::open(tmp.path()).unwrap();
    let requests: Vec<OverlappedRequest> = (0..128usize)
        .map(|i| {
            request(
                i,
                (i as u64 * 4) % (BLOCKS - 4),
                expected_blocks(500 + i as u64, 4),
            )
        })
        .collect();
    let batch = file.submit(Operation::Write, requests);
    drop(batch);
    let completions = file
        .submit(
            Operation::Write,
            vec![request(0, 0, expected_blocks(42, 1))],
        )
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    let completions = file
        .submit(
            Operation::Read,
            vec![request(0, 0, AlignedBuffer::new_blocks(1))],
        )
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    assert_eq!(completions[0].buffer, expected_blocks(42, 1));
}

// ---------------------------------------------------------------------------
// Error handling: bad ranges, truncation / EOF, inline failures
// ---------------------------------------------------------------------------

#[test]
fn error_cases_bad_range_and_eof() {
    let tmp = TempPath::new("errors");
    let file = OverlappedFile::create(tmp.path(), 16).unwrap();
    for block in 0..16u64 {
        let completions = file
            .submit(
                Operation::Write,
                vec![request(0, block, block_buffer(block + 1))],
            )
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
    }
    file.flush().unwrap();

    // Out-of-range single block, multi-block crossing the end, and u64::MAX.
    let mut untouched = AlignedBuffer::new_blocks(1);
    untouched.fill(0xAB);
    let completions = file
        .submit(
            Operation::Read,
            vec![
                request(0, 16, untouched.clone()),
                request(1, 14, AlignedBuffer::new_blocks(3)),
                request(2, u64::MAX, AlignedBuffer::new_blocks(1)),
                request(3, 15, AlignedBuffer::new_blocks(1)),
            ],
        )
        .into_completions();
    for completion in &completions[..3] {
        match &completion.status {
            IoStatus::IoError { os_code, message } => {
                assert_eq!(*os_code, None, "{message}");
                assert!(message.contains("outside"), "{message}");
                assert_eq!(completion.bytes_transferred, 0);
            }
            other => panic!("expected out-of-bounds IoError, got {other}"),
        }
    }
    assert!(untouched.iter().all(|&b| b == 0xAB));
    assert_eq!(completions[0].buffer, untouched);
    assert_eq!(completions[3].status, IoStatus::Success);
    assert_eq!(completions[3].buffer, block_buffer(16));

    // Out-of-range write leaves the buffer intact and the file unchanged.
    let mut world = expected_blocks(300, 1);
    fill_blocks(300, &mut world);
    let completions = file
        .submit(Operation::Write, vec![request(0, 15, world.clone())])
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    let completions = file
        .submit(Operation::Write, vec![request(0, 16, world.clone())])
        .into_completions();
    assert!(completions[0].status.is_error());
    assert_eq!(completions[0].buffer, world);

    // The BlockBackend convenience path preserves OutOfBounds / no-op rules.
    let mut buf = AlignedBuffer::new_blocks(1);
    let err = file.read_at(16, &mut buf).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);
    let err = file.write_at(16, &world).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);
    let mut empty = AlignedBuffer::empty();
    assert_eq!(file.read_at(16, &mut empty), Ok(()));
    assert_eq!(file.write_at(16, &empty), Ok(()));
    let err = file.read_at(17, &mut empty).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);

    // Truncate the file behind the engine's back so its cached block count is
    // larger than the real file; an overlapped read beyond EOF must complete
    // with an error (ERROR_HANDLE_EOF = 38) instead of hanging or panicking.
    {
        let raw = fs::OpenOptions::new().write(true).open(tmp.path()).unwrap();
        raw.set_len(8 * BLOCK_SIZE as u64).unwrap();
        raw.sync_all().unwrap();
    }
    let completions = file
        .submit(
            Operation::Read,
            vec![
                request(0, 12, AlignedBuffer::new_blocks(1)),
                request(1, 7, AlignedBuffer::new_blocks(1)),
                request(2, 6, AlignedBuffer::new_blocks(4)),
            ],
        )
        .into_completions();
    // Block 12 is past EOF: ERROR_HANDLE_EOF (38) on Windows IOCP (the
    // synchronous fallback reports the same condition as an UnexpectedEof
    // error without a raw OS code); either way zero bytes are reported.
    match &completions[0].status {
        IoStatus::IoError { os_code, message } => {
            #[cfg(windows)]
            assert_eq!(*os_code, Some(38), "expected ERROR_HANDLE_EOF: {message}");
            #[cfg(not(windows))]
            assert!(
                os_code.is_none() || *os_code == Some(38),
                "unexpected EOF os_code: {os_code:?} ({message})"
            );
            assert!(message.contains("end of container file"), "{message}");
            assert_eq!(completions[0].bytes_transferred, 0);
        }
        other => panic!("expected EOF IoError, got {other}"),
    }
    // Block 7 is still below the truncated EOF and reads normally.
    assert_eq!(completions[1].status, IoStatus::Success);
    assert_eq!(completions[1].buffer, block_buffer(8));
    // Blocks 6..10 cross EOF: either ERROR_HANDLE_EOF or a short read, both
    // reported as IoError (never a silent partial success).
    assert!(
        completions[2].status.is_error(),
        "cross-EOF read must fail: {:?}",
        completions[2].status
    );
    assert!(completions[2].bytes_transferred < 4 * BLOCK_SIZE);
    // The engine stays usable for in-range blocks after the error.
    let completions = file
        .submit(
            Operation::Read,
            vec![request(0, 0, AlignedBuffer::new_blocks(1))],
        )
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    assert_eq!(completions[0].buffer, block_buffer(1));

    // BlockBackend::read_at maps an OS-level EOF failure to BackendErrorKind::Io
    // with the raw OS code preserved (38 on Windows IOCP) and restores the
    // caller's buffer.
    let mut eof_buf = AlignedBuffer::new_blocks(1);
    eof_buf.fill(0x77);
    let err = file.read_at(12, &mut eof_buf).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::Io, "{err:?}");
    #[cfg(windows)]
    assert_eq!(err.os_code, Some(38), "{err:?}");
    #[cfg(not(windows))]
    assert!(err.os_code.is_none() || err.os_code == Some(38), "{err:?}");
    assert!(err.message.contains("end of container file"), "{err}");
    assert_eq!(eof_buf.blocks(), 1);
    // A normal BlockBackend read/write still succeeds after that failure.
    let mut write_buf = AlignedBuffer::new_blocks(2);
    write_buf.fill(0x3C);
    file.write_at(0, &write_buf).unwrap();
    let mut read_back = AlignedBuffer::new_blocks(2);
    file.read_at(0, &mut read_back).unwrap();
    assert_eq!(read_back, write_buf);
}

// ---------------------------------------------------------------------------
// OverlappedLink wave semantics
// ---------------------------------------------------------------------------

#[test]
fn overlapped_link_roundtrip_replay_and_wave_transitions() {
    let tmp = TempPath::new("link-roundtrip");
    // Prefill 256 blocks so link range checks and data are meaningful.
    let file = Arc::new(OverlappedFile::create(tmp.path(), 256).unwrap());
    for chunk in 0..8u64 {
        let completions = file
            .submit(
                Operation::Write,
                vec![request(0, chunk * 32, expected_blocks(chunk * 32, 32))],
            )
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
    }

    assert!(matches!(
        OverlappedLink::new(Arc::clone(&file), 0, 0),
        Err(LinkError::ZeroQueueDepth)
    ));
    let mut link = OverlappedLink::new(Arc::clone(&file), 16, 16).unwrap(); // wave_slots = 15
    assert_eq!(link.first_block(), 16);
    assert_eq!(link.block_count(), 240);
    assert_eq!(link.queue_depth(), 16);
    assert_eq!(link.wave_slots(), 15);
    assert_eq!(link.absolute_block(0), Some(16));
    assert_eq!(link.absolute_block(239), Some(255));
    assert_eq!(link.absolute_block(240), None);
    assert!(!link.is_in_flight());
    assert!(!format!("{link:?}").is_empty());

    const COUNT: usize = 40;
    let mut batch = IoBatch::new(COUNT);
    for i in 0..COUNT {
        batch.set_request(i, i as u64, expected_blocks(8000 + i as u64 * 17, 1));
    }
    batch.set_count(COUNT as u32);
    submit_overlapped_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(link.is_in_flight());
    assert!(batch.is_in_flight());
    for i in 0..COUNT {
        if i < 15 {
            assert_eq!(batch.results()[i], IoStatus::Pending, "slot {i}");
            assert!(batch.items()[i].buffer.is_empty(), "in-flight slot {i}");
        } else {
            assert_eq!(batch.results()[i], IoStatus::NotCompleted, "slot {i}");
            assert_eq!(batch.items()[i].buffer.blocks(), 1, "untouched slot {i}");
        }
    }
    // Submitting a busy link or batch is rejected atomically.
    assert_eq!(
        submit_overlapped_batch(&mut link, &mut batch, Operation::Write),
        Err(EngineError::LinkBusy { index: 0 })
    );
    let mut fresh_link = OverlappedLink::new(Arc::clone(&file), 0, 4).unwrap();
    assert_eq!(
        submit_overlapped_batches(
            std::slice::from_mut(&mut fresh_link),
            std::slice::from_mut(&mut batch),
            Operation::Write
        ),
        Err(EngineError::BatchBusy { index: 0 })
    );
    // Wrong operation in finish is rejected without waiting.
    assert_eq!(
        finish_overlapped_batch(&mut link, &mut batch, Operation::Read),
        Err(EngineError::FlightMismatch {
            index: 0,
            reason: FlightMismatchReason::OperationMismatch,
        })
    );
    finish_overlapped_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(!link.is_in_flight());
    assert!(!batch.is_in_flight());
    assert!(batch.results().iter().all(IoStatus::is_success));
    for i in 0..COUNT {
        assert_eq!(
            batch.items()[i].buffer,
            expected_blocks(8000 + i as u64 * 17, 1)
        );
    }

    // Data landed at absolute blocks 16 + i; verify via synchronous AlignedFile.
    {
        let sync = AlignedFile::open(tmp.path()).unwrap();
        for i in 0..COUNT {
            let mut got = AlignedBuffer::new_blocks(1);
            sync.read_at(16 + i as u64, &mut got).unwrap();
            assert_eq!(got, block_buffer(8000 + i as u64 * 17));
        }
    }

    // Replay the same batch as reads into fresh empty buffers, verifying both
    // the link-relative addressing and buffer restoration.
    for item in batch.items_mut().iter_mut().take(COUNT) {
        item.buffer = AlignedBuffer::new_blocks(1);
    }
    batch.set_count(COUNT as u32);
    submit_overlapped_batch(&mut link, &mut batch, Operation::Read).unwrap();
    finish_overlapped_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert!(batch.results().iter().all(IoStatus::is_success));
    for i in 0..COUNT {
        assert_eq!(batch.items()[i].buffer, block_buffer(8000 + i as u64 * 17));
    }

    // Idle / zero count leaves statuses untouched; count > capacity rejects.
    let mut idle = IoBatch::new(4);
    idle.set_request(0, 0, AlignedBuffer::new_blocks(1));
    idle.set_count(0);
    submit_overlapped_batch(&mut link, &mut idle, Operation::Read).unwrap();
    assert!(!link.is_in_flight());
    assert!(!idle.is_in_flight());
    assert!(idle.results().iter().all(IoStatus::is_not_completed));
    finish_overlapped_batch(&mut link, &mut idle, Operation::Read).unwrap();
    idle.set_count(5);
    submit_overlapped_batch(&mut link, &mut idle, Operation::Read).unwrap();
    assert!(idle.results().iter().all(IoStatus::is_not_completed));
    assert!(!link.is_in_flight());
    finish_overlapped_batch(&mut link, &mut idle, Operation::Read).unwrap();
}

#[test]
fn overlapped_link_invalid_requests_and_queue_depth_one() {
    let tmp = TempPath::new("link-invalid");
    let file = Arc::new(OverlappedFile::create(tmp.path(), 32).unwrap());
    for b in 0..32u64 {
        let completions = file
            .submit(Operation::Write, vec![request(0, b, block_buffer(b + 100))])
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
    }
    let mut link = OverlappedLink::new(Arc::clone(&file), 4, 8).unwrap(); // range blocks 4..32 => 28 blocks
    let mut batch = IoBatch::new(8);
    // Slot 0: block out of link range (link.block_count() == 28).
    batch.set_request(0, 28, AlignedBuffer::new_blocks(1));
    // Slot 1: multi-block buffer (invalid for single-block wave engine).
    batch.set_request(1, 0, AlignedBuffer::new_blocks(2));
    // Slot 2: valid.
    batch.set_request(2, 0, AlignedBuffer::new_blocks(1));
    // Slot 3: block boundary valid.
    batch.set_request(3, 27, AlignedBuffer::new_blocks(1));
    // Slot 4..: not active (count = 4).
    batch.set_request(4, 0, AlignedBuffer::new_blocks(1));
    batch.set_count(4);
    submit_overlapped_batch(&mut link, &mut batch, Operation::Read).unwrap();
    finish_overlapped_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert_eq!(batch.results()[0], IoStatus::NotCompleted);
    assert_eq!(batch.results()[1], IoStatus::NotCompleted);
    assert_eq!(batch.results()[2], IoStatus::Success);
    assert_eq!(batch.results()[3], IoStatus::Success);
    assert_eq!(batch.results()[4], IoStatus::NotCompleted);
    assert_eq!(batch.items()[0].buffer.blocks(), 1);
    assert_eq!(batch.items()[1].buffer.blocks(), 2);
    assert_eq!(batch.items()[2].buffer, block_buffer(100 + 4));
    assert_eq!(batch.items()[3].buffer, block_buffer(100 + 31));

    // queue_depth = 1 runs strictly one request per wave.
    let mut serial = OverlappedLink::new(Arc::clone(&file), 0, 1).unwrap();
    assert_eq!(serial.wave_slots(), 1);
    let mut sbatch = IoBatch::new(4);
    for i in 0..4 {
        sbatch.set_request(i, i as u64, AlignedBuffer::new_blocks(1));
    }
    sbatch.set_count(4);
    submit_overlapped_batch(&mut serial, &mut sbatch, Operation::Read).unwrap();
    assert_eq!(sbatch.results()[0], IoStatus::Pending);
    assert_eq!(sbatch.results()[1], IoStatus::NotCompleted);
    finish_overlapped_batch(&mut serial, &mut sbatch, Operation::Read).unwrap();
    assert!(sbatch.results().iter().all(IoStatus::is_success));
    for i in 0..4 {
        assert_eq!(sbatch.items()[i].buffer, block_buffer(100 + i as u64));
    }
}

#[test]
fn overlapped_link_multi_link_and_failure_halting() {
    let tmp = TempPath::new("link-multi-failure");
    let file = Arc::new(OverlappedFile::create(tmp.path(), 160).unwrap());
    for b in 0..160u64 {
        let completions = file
            .submit(Operation::Write, vec![request(0, b, block_buffer(b + 1))])
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
    }
    file.flush().unwrap();

    // Two links over disjoint ranges with different depths; one submit call
    // launches both first waves and one finish call completes both.
    let mut links = vec![
        OverlappedLink::new(Arc::clone(&file), 0, 4).unwrap(), // wave_slots 3
        OverlappedLink::new(Arc::clone(&file), 100, 6).unwrap(), // wave_slots 5
    ];
    let mut batches = vec![IoBatch::new(10), IoBatch::new(12)];
    for i in 0..10 {
        batches[0].set_request(i, (i * 7) as u64 % 100, AlignedBuffer::new_blocks(1));
    }
    batches[0].set_count(10);
    for i in 0..12 {
        batches[1].set_request(i, (i * 5) as u64 % 60, AlignedBuffer::new_blocks(1));
    }
    batches[1].set_count(12);
    submit_overlapped_batches(&mut links, &mut batches, Operation::Read).unwrap();
    assert_eq!(batches[0].results()[0], IoStatus::Pending);
    assert_eq!(batches[1].results()[0], IoStatus::Pending);
    finish_overlapped_batches(&mut links, &mut batches, Operation::Read).unwrap();
    assert!(batches[0].results().iter().all(IoStatus::is_success));
    assert!(batches[1].results().iter().all(IoStatus::is_success));
    for i in 0..10 {
        let block = (i * 7) as u64 % 100;
        assert_eq!(batches[0].items()[i].buffer, block_buffer(block + 1));
    }
    for i in 0..12 {
        let block = 100 + (i * 5) as u64 % 60;
        assert_eq!(batches[1].items()[i].buffer, block_buffer(block + 1));
    }

    // Host-level validation errors are atomic.
    let mut link = OverlappedLink::new(Arc::clone(&file), 0, 4).unwrap();
    let mut batch = IoBatch::new(2);
    assert_eq!(
        submit_overlapped_batches(std::slice::from_mut(&mut link), &mut [], Operation::Read),
        Err(EngineError::LengthMismatch {
            links: 1,
            batches: 0,
        })
    );
    assert!(!link.is_in_flight());
    assert_eq!(
        finish_overlapped_batches(
            std::slice::from_mut(&mut link),
            std::slice::from_mut(&mut batch),
            Operation::Read
        ),
        Ok(())
    );

    // Failure in a middle wave halts later waves on that link while the other
    // link still completes. Truncate the container to 40 blocks: the file's
    // cached block_count stays 160, so reads past block 39 fail with EOF.
    {
        let raw = fs::OpenOptions::new().write(true).open(tmp.path()).unwrap();
        raw.set_len(40 * BLOCK_SIZE as u64).unwrap();
        raw.sync_all().unwrap();
    }
    let mut links = vec![
        OverlappedLink::new(Arc::clone(&file), 0, 4).unwrap(), // 80 blocks, EOF from block 40
        OverlappedLink::new(Arc::clone(&file), 0, 4).unwrap(), // only blocks 0..40: all below EOF
    ];
    let mut batches = vec![IoBatch::new(80), IoBatch::new(40)];
    for i in 0..80 {
        batches[0].set_request(i, i as u64, AlignedBuffer::new_blocks(1));
    }
    batches[0].set_count(80);
    for i in 0..40 {
        batches[1].set_request(i, (i % 40) as u64, AlignedBuffer::new_blocks(1));
    }
    batches[1].set_count(40);
    submit_overlapped_batches(&mut links, &mut batches, Operation::Read).unwrap();
    finish_overlapped_batches(&mut links, &mut batches, Operation::Read).unwrap();
    // Link 0 uses waves of 3: [0..3), [3..6), ..., [39, 40, 41] fails (block
    // 39 succeeds, blocks 40 and 41 hit EOF); later waves stay NotCompleted.
    let mut first_error = None;
    for (i, status) in batches[0].results().iter().enumerate() {
        if status.is_error() {
            first_error = Some(i);
            break;
        }
    }
    let first_error = first_error.expect("expected an EOF error in link 0");
    assert_eq!(first_error, 40, "first error block");
    for i in 0..first_error {
        assert_eq!(
            batches[0].results()[i],
            IoStatus::Success,
            "completed prefix slot {i}"
        );
    }
    // Halt happens after the failing wave; elements beyond it are NotCompleted.
    assert!(batches[0].results().iter().any(|s| s.is_not_completed()));
    assert!(!links[0].is_in_flight());
    assert!(!batches[0].is_in_flight());
    // Link 1 is unaffected.
    assert!(links[1].is_in_flight() == false);
    assert!(batches[1].results().iter().all(IoStatus::is_success));
    for i in 0..40 {
        assert_eq!(
            batches[1].items()[i].buffer,
            block_buffer((i % 40) as u64 + 1)
        );
    }
}

#[test]
fn overlapped_link_drop_mid_flight_does_not_hang() {
    let tmp = TempPath::new("link-drop");
    let file = Arc::new(OverlappedFile::create(tmp.path(), 512).unwrap());
    for b in 0..512u64 {
        let completions = file
            .submit(Operation::Write, vec![request(0, b, block_buffer(b + 1))])
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
    }
    let mut link = OverlappedLink::new(Arc::clone(&file), 0, 128).unwrap();
    let mut batch = IoBatch::new(400);
    for i in 0..400 {
        batch.set_request(i, i as u64, AlignedBuffer::new_blocks(1));
    }
    batch.set_count(400);
    submit_overlapped_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert!(link.is_in_flight());
    let start = Instant::now();
    drop(link); // cancels and drains the in-flight wave
    assert!(
        start.elapsed().as_secs() < 30,
        "dropping an in-flight OverlappedLink took too long"
    );
    assert!(
        batch.is_in_flight(),
        "dropping the link abandons the orphaned batch's flight tag"
    );
    assert_eq!(batch.results()[0], IoStatus::Pending);
    drop(batch);

    // A new link over the same file works normally afterwards.
    let mut link = OverlappedLink::new(Arc::clone(&file), 0, 8).unwrap();
    let mut batch = IoBatch::new(16);
    for i in 0..16 {
        batch.set_request(i, i as u64, AlignedBuffer::new_blocks(1));
    }
    batch.set_count(16);
    submit_overlapped_batch(&mut link, &mut batch, Operation::Read).unwrap();
    finish_overlapped_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert!(batch.results().iter().all(IoStatus::is_success));
    for i in 0..16 {
        assert_eq!(batch.items()[i].buffer, block_buffer(i as u64 + 1));
    }
}

// ---------------------------------------------------------------------------
// Audit-fix regression tests: poll partials, mixed concurrency, flush, fallback
// ---------------------------------------------------------------------------

#[test]
fn poll_false_exposes_partial_completions_and_wait_cancel_stay_consistent() {
    const BLOCKS_PER_REQ: usize = 32;
    const PENDING_REQS: usize = 255;
    // 8160 blocks = 31.9 MiB: 255 IOCP reads cannot all complete during
    // submission, so the native path deterministically observes a partial
    // poll() == false.
    const BLOCKS: u64 = (PENDING_REQS * BLOCKS_PER_REQ) as u64;
    let tmp = TempPath::new("partial-poll");
    let file = Arc::new(OverlappedFile::create(tmp.path(), BLOCKS).unwrap());
    // Prefill per-block patterns in 64-block chunks.
    let mut chunk = 0u64;
    while chunk < BLOCKS {
        let len = (BLOCKS - chunk).min(64) as usize;
        let completions = file
            .submit(
                Operation::Write,
                vec![request(0, chunk, expected_blocks(chunk, len))],
            )
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
        chunk += len as u64;
    }

    // Index 0 is an inline zero-block success; the other 255 requests are
    // multi-block reads that keep the device busy so the first poll is partial.
    let mut requests = Vec::with_capacity(PENDING_REQS + 1);
    requests.push(request(0, 0, AlignedBuffer::new_blocks(0)));
    for i in 0..PENDING_REQS {
        requests.push(request(
            i + 1,
            (i * BLOCKS_PER_REQ) as u64,
            AlignedBuffer::new_blocks(BLOCKS_PER_REQ),
        ));
    }
    let total = requests.len();
    let native = file.is_native_iocp();
    let mut batch = file.submit(Operation::Read, requests);
    // The inline zero-block completion is visible before any poll on both
    // engines. (Other threads sharing the process-wide completion port may
    // already have reaped some kernel completions into this batch too, which
    // is fine: the invariant below still holds and any extra entries are
    // valid.)
    assert_eq!(batch.len(), total);
    assert!(
        batch.completions().iter().any(|c| c.index == 0
            && c.status == IoStatus::Success
            && c.bytes_transferred == 0
            && c.buffer.blocks() == 0),
        "inline completion missing from {:?}",
        batch.completions()
    );
    assert_eq!(batch.completions().len() + batch.remaining(), total);
    assert_eq!(batch.remaining(), total - batch.completions().len());

    if native {
        // Native IOCP path: poll until complete. Whenever poll() returns
        // false, the inline/partial completions collected so far must already
        // be visible and the invariant must hold. (A deterministic required
        // poll()==false partial case is covered by the internal unit test
        // `poll_false_exposes_partial_inline_and_delayed_completions` with
        // the cfg(test) completion-delay hook, since a 32 MiB batch may have
        // all its packets queued before the first poll on a fast device or
        // may be drained by another test thread sharing the global port.)
        let start = Instant::now();
        while !batch.is_complete() {
            let done = batch.poll();
            assert_eq!(
                batch.completions().len() + batch.remaining(),
                total,
                "completions()+remaining() invariant broken (done={done})"
            );
            if done {
                break;
            }
            // Partial visibility on a false poll: at least the inline
            // completion is exposed and pending requests remain.
            assert!(
                !batch.completions().is_empty() && batch.remaining() > 0,
                "partial poll()==false hid completions or remaining count"
            );
            let mut seen = std::collections::HashSet::new();
            for c in batch.completions() {
                assert!(
                    seen.insert(c.index),
                    "duplicate completion index {}",
                    c.index
                );
            }
            assert!(start.elapsed().as_secs() < 30, "poll loop took too long");
            std::thread::yield_now();
        }
    } else {
        // Synchronous fallback (non-Windows or forced SyncFallback): submit
        // performs all I/O inline, so the batch is complete immediately.
        assert!(
            batch.is_complete(),
            "sync fallback must complete the batch inline"
        );
        assert_eq!(batch.remaining(), 0);
        assert_eq!(batch.completions().len(), total);
        assert!(batch.poll());
    }
    assert!(batch.is_complete());
    assert_eq!(batch.remaining(), 0);
    let completions = batch.completions();
    assert_eq!(completions.len(), total);
    for (pos, completion) in completions.iter().enumerate() {
        assert_eq!(completion.index, pos, "final completions sorted by index");
        if pos == 0 {
            assert_eq!(completion.status, IoStatus::Success);
            assert_eq!(completion.bytes_transferred, 0);
            assert_eq!(completion.buffer.blocks(), 0);
        } else {
            assert_eq!(completion.status, IoStatus::Success);
            assert_eq!(completion.bytes_transferred, BLOCKS_PER_REQ * BLOCK_SIZE);
            let first = ((pos - 1) * BLOCKS_PER_REQ) as u64;
            assert_eq!(completion.buffer, expected_blocks(first, BLOCKS_PER_REQ));
        }
    }

    // Partial poll then cancel: the already-collected partial completions and
    // the newly cancelled/wait-drained ones must be merged without loss or
    // duplication, ending sorted by caller index.
    let mut requests = Vec::with_capacity(PENDING_REQS + 1);
    requests.push(request(
        0,
        (BLOCKS + 1) as u64,
        AlignedBuffer::new_blocks(1),
    )); // inline out-of-range
    requests.push(request(1, 0, AlignedBuffer::empty())); // inline zero-block success
    for i in 0..PENDING_REQS - 2 {
        requests.push(request(
            i + 2,
            (i * BLOCKS_PER_REQ) as u64,
            AlignedBuffer::new_blocks(BLOCKS_PER_REQ),
        ));
    }
    let total = requests.len();
    let mut batch = file.submit(Operation::Read, requests);
    let _ = batch.poll();
    assert_eq!(batch.completions().len() + batch.remaining(), total);
    let _ = batch.cancel();
    assert_eq!(batch.remaining(), 0);
    let completions = batch.completions();
    assert_eq!(completions.len(), total);
    for (pos, completion) in completions.iter().enumerate() {
        assert_eq!(completion.index, pos, "merged cancel completions sorted");
        if pos == 0 {
            match &completion.status {
                IoStatus::IoError {
                    os_code: None,
                    message,
                } => {
                    assert!(message.contains("outside"), "{message}")
                }
                other => panic!("expected inline out-of-range error, got {other}"),
            }
        } else if pos == 1 {
            assert_eq!(completion.status, IoStatus::Success);
            assert_eq!(completion.bytes_transferred, 0);
        } else {
            match &completion.status {
                IoStatus::Success => {
                    let first = ((pos - 2) * BLOCKS_PER_REQ) as u64;
                    assert_eq!(completion.buffer, expected_blocks(first, BLOCKS_PER_REQ));
                }
                IoStatus::IoError { os_code, .. } => {
                    assert_eq!(*os_code, Some(995), "cancelled op should report 995")
                }
                other => panic!("unexpected cancel status {other}"),
            }
        }
    }
}

#[test]
fn mixed_concurrent_wait_cancel_drop_batches_never_cross_cancel() {
    use std::sync::Barrier;

    const BLOCKS: u64 = 512;
    const REQS_PER_BATCH: usize = 16;
    const REQ_BLOCKS: usize = 2;
    const ROUNDS: usize = 120;
    let tmp = TempPath::new("mixed-concurrency");
    let file = Arc::new(OverlappedFile::create(tmp.path(), BLOCKS).unwrap());
    for chunk in 0..(BLOCKS / 64) {
        let first = chunk * 64;
        let completions = file
            .submit(
                Operation::Write,
                vec![request(0, first, expected_blocks(first, 64))],
            )
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
    }

    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for thread_id in 0..4u64 {
        let file = Arc::clone(&file);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            // Threads 0 and 1 never cancel: every completion must be Success
            // (an ABA cross-cancel would show up as os_code 995 here).
            // Threads 2 and 3 mix immediate cancel, poll-then-cancel and drop.
            let canceller = thread_id >= 2;
            for round in 0..ROUNDS {
                let mut requests = Vec::with_capacity(REQS_PER_BATCH);
                for i in 0..REQS_PER_BATCH {
                    let first = ((round as u64 * 31 + i as u64 * 7 + thread_id * 13) % (BLOCKS - REQ_BLOCKS as u64 + 1)) as u64;
                    requests.push(request(
                        i,
                        first,
                        AlignedBuffer::new_blocks(REQ_BLOCKS),
                    ));
                }
                let mut batch = file.submit(Operation::Read, requests);
                if !canceller {
                    loop {
                        if batch.poll() {
                            break;
                        }
                        std::thread::yield_now();
                    }
                    let completions = batch.completions();
                    assert_eq!(completions.len(), REQS_PER_BATCH);
                    for (pos, completion) in completions.iter().enumerate() {
                        assert_eq!(completion.index, pos, "wait-only completion order");
                        assert_eq!(
                            completion.status,
                            IoStatus::Success,
                            "wait-only batch got non-success status (cross-cancel ABA?): {completion:?}"
                        );
                        let first = ((round as u64 * 31 + pos as u64 * 7 + thread_id * 13)
                            % (BLOCKS - REQ_BLOCKS as u64 + 1))
                            as u64;
                        assert_eq!(
                            completion.buffer,
                            expected_blocks(first, REQ_BLOCKS),
                            "thread {thread_id} round {round} pos {pos}"
                        );
                    }
                } else {
                    match round % 3 {
                        0 => {
                            let completions = batch.cancel();
                            assert_eq!(completions.len(), REQS_PER_BATCH);
                            for (pos, completion) in completions.iter().enumerate() {
                                assert_eq!(completion.index, pos);
                                match &completion.status {
                                    IoStatus::Success => {
                                        let first = ((round as u64 * 31 + pos as u64 * 7 + thread_id * 13)
                                            % (BLOCKS - REQ_BLOCKS as u64 + 1))
                                            as u64;
                                        assert_eq!(
                                            completion.buffer,
                                            expected_blocks(first, REQ_BLOCKS)
                                        );
                                    }
                                    IoStatus::IoError { os_code: Some(995), .. } => {}
                                    other => panic!("unexpected cancel status {other}"),
                                }
                            }
                        }
                        1 => {
                            let _ = batch.poll();
                            let completions = batch.cancel();
                            assert_eq!(completions.len(), REQS_PER_BATCH);
                            let mut seen = std::collections::HashSet::new();
                            for (pos, completion) in completions.iter().enumerate() {
                                assert_eq!(completion.index, pos);
                                assert!(seen.insert(completion.index));
                                assert!(
                                    completion.status.is_success()
                                        || completion.status.os_code() == Some(995),
                                    "unexpected poll+cancel status {:?}",
                                    completion.status
                                );
                            }
                        }
                        _ => drop(batch),
                    }
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("concurrency thread panicked");
    }

    // File remains healthy after the mixed stress.
    let completions = file
        .submit(
            Operation::Read,
            vec![request(0, 0, AlignedBuffer::new_blocks(2))],
        )
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    assert_eq!(completions[0].buffer, expected_blocks(0, 2));
}

#[test]
fn flush_survives_rename_and_unlink_without_reopening_path() {
    let tmp = TempPath::new("flush-original");
    let moved = TempPath::new("flush-renamed");
    let file = OverlappedFile::create(tmp.path(), 16).unwrap();
    let pattern = expected_blocks(4242, 2);
    let completions = file
        .submit(Operation::Write, vec![request(0, 0, pattern.clone())])
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    // Normal flush before moving the path.
    file.flush().unwrap();

    // Rename the container while the engine (and its dedicated flush handle)
    // stay open; flush must use the already-open handle, not reopen the path.
    fs::rename(tmp.path(), moved.path()).unwrap();
    assert!(!tmp.path().exists());
    file.flush().unwrap();
    {
        let sync = AlignedFile::open(moved.path()).unwrap();
        let mut got = AlignedBuffer::new_blocks(2);
        sync.read_at(0, &mut got).unwrap();
        assert_eq!(got, pattern);
    }
    // Write more through the existing handle after the rename, flush again.
    let more = expected_blocks(7777, 1);
    let completions = file
        .submit(Operation::Write, vec![request(0, 4, more.clone())])
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    file.flush().unwrap();

    // Unlink (Windows delete-sharing) the path; flush and I/O still work via
    // the open handles because nothing reopens the path.
    fs::remove_file(moved.path()).unwrap();
    assert!(!moved.path().exists());
    file.flush().unwrap();
    let completions = file
        .submit(
            Operation::Read,
            vec![request(0, 4, AlignedBuffer::new_blocks(1))],
        )
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    assert_eq!(completions[0].buffer, more);
}

#[test]
fn forced_sync_fallback_engine_supports_io_and_overlapped_link() {
    let tmp = TempPath::new("forced-fallback");
    let file =
        OverlappedFile::create_with_engine(tmp.path(), 64, OverlappedEngine::SyncFallback).unwrap();
    assert!(!file.is_native_iocp());
    assert_eq!(file.is_unbuffered(), cfg!(windows));
    assert_eq!(file.block_count(), 64);

    // Async submit API works inline through the fallback.
    let data = expected_blocks(31_000, 4);
    let completions = file
        .submit(Operation::Write, vec![request(0, 8, data.clone())])
        .into_completions();
    assert_eq!(completions.len(), 1);
    assert_eq!(completions[0].status, IoStatus::Success);
    assert_eq!(completions[0].bytes_transferred, 4 * BLOCK_SIZE);
    let completions = file
        .submit(
            Operation::Read,
            vec![request(0, 8, AlignedBuffer::new_blocks(4))],
        )
        .into_completions();
    assert_eq!(completions[0].status, IoStatus::Success);
    assert_eq!(completions[0].buffer, data);
    file.flush().unwrap();

    // OverlappedLink wave semantics also work over the forced fallback.
    let mut link = OverlappedLink::new(Arc::new(file), 0, 8).unwrap();
    let mut batch = IoBatch::new(16);
    for i in 0..16 {
        batch.set_request(i, i as u64, block_buffer(900 + i as u64));
    }
    batch.set_count(16);
    submit_overlapped_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(batch.results()[..7].iter().all(IoStatus::is_pending));
    finish_overlapped_batch(&mut link, &mut batch, Operation::Write).unwrap();
    assert!(batch.results().iter().all(IoStatus::is_success));
    for item in batch.items_mut().iter_mut().take(16) {
        item.buffer = AlignedBuffer::new_blocks(1);
    }
    batch.set_count(16);
    submit_overlapped_batch(&mut link, &mut batch, Operation::Read).unwrap();
    finish_overlapped_batch(&mut link, &mut batch, Operation::Read).unwrap();
    assert!(batch.results().iter().all(IoStatus::is_success));
    for i in 0..16 {
        assert_eq!(batch.items()[i].buffer, block_buffer(900 + i as u64));
    }

    // open_with_engine / open_or_create_with_engine forcing sync fallback.
    let reopened =
        OverlappedFile::open_with_engine(tmp.path(), OverlappedEngine::SyncFallback).unwrap();
    assert!(!reopened.is_native_iocp());
    assert_eq!(reopened.block_count(), 64);
    let created =
        OverlappedFile::open_or_create_with_engine(tmp.path(), 64, OverlappedEngine::SyncFallback)
            .unwrap();
    assert!(!created.is_native_iocp());
    match OverlappedFile::open_or_create_with_engine(tmp.path(), 65, OverlappedEngine::SyncFallback)
    {
        Err(AlignedFileError::SizeMismatch { expected, actual }) => {
            assert_eq!(expected, 65 * BLOCK_SIZE as u64);
            assert_eq!(actual, 64 * BLOCK_SIZE as u64);
        }
        other => panic!("expected SizeMismatch, got {other:?}"),
    }
}

/// Concurrent multi-request submit + poll across four threads on one file:
/// every thread pumps the process-wide completion port while other threads are
/// still inside `submit_iocp` inserting boxes/markers. With the marker removed
/// under the batch lock before the box is freed and op ids tagging each marker,
/// a reused heap address can never delete another request's pending marker, so
/// no completion is lost and every buffer is intact.
#[test]
fn concurrent_submit_and_poll_never_lose_completions() {
    use std::sync::Barrier;

    const BLOCKS: u64 = 256;
    const REQS: usize = 255;
    const THREADS: usize = 4;
    const ROUNDS: usize = 12;
    let tmp = TempPath::new("submit-poll-stress");
    let file = Arc::new(OverlappedFile::create(tmp.path(), BLOCKS).unwrap());
    for chunk in 0..(BLOCKS / 64) {
        let first = chunk * 64;
        let completions = file
            .submit(
                Operation::Write,
                vec![request(0, first, expected_blocks(first, 64))],
            )
            .into_completions();
        assert_eq!(completions[0].status, IoStatus::Success);
    }

    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::new();
    for t in 0..THREADS {
        let file = Arc::clone(&file);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for round in 0..ROUNDS {
                let mut requests = Vec::with_capacity(REQS);
                for i in 0..REQS {
                    let block = ((i * 7 + round * 13 + t * 31) % BLOCKS as usize) as u64;
                    requests.push(request(i, block, AlignedBuffer::new_blocks(1)));
                }
                let mut batch = file.submit(Operation::Read, requests);
                while !batch.poll() {
                    std::thread::yield_now();
                }
                assert!(batch.is_complete());
                assert_eq!(batch.remaining(), 0);
                let completions = batch.completions();
                assert_eq!(
                    completions.len(),
                    REQS,
                    "thread {t} round {round}: lost completion (completions={} remaining={})",
                    completions.len(),
                    batch.remaining()
                );
                for (pos, completion) in completions.iter().enumerate() {
                    assert_eq!(completion.index, pos);
                    assert_eq!(
                        completion.status,
                        IoStatus::Success,
                        "thread {t} round {round} pos {pos}"
                    );
                    let block = ((pos * 7 + round * 13 + t * 31) % BLOCKS as usize) as u64;
                    assert_eq!(
                        completion.buffer,
                        block_buffer(block),
                        "thread {t} round {round} pos {pos} block {block}"
                    );
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("submit/poll stress thread panicked");
    }
}
