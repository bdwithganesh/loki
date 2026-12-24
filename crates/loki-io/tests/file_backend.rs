//! Tests for the `AlignedFile` container-file backend.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

use loki_io::{
    AlignedBuffer, AlignedFile, AlignedFileError, BackendErrorKind, BackendType, BlockBackend,
    BLOCK_SIZE,
};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

/// Unique temp path removed on drop (also removes the file if a test panics).
struct TempPath {
    path: PathBuf,
}

impl TempPath {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join("loki-io-tests");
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

fn tagged_pattern(seed: u64, buf: &mut AlignedBuffer) {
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

fn verify_tagged(buf: &AlignedBuffer) -> u64 {
    let seed = u64::from_le_bytes(buf[..8].try_into().unwrap());
    let mut expected = AlignedBuffer::new_blocks(1);
    tagged_pattern(seed, &mut expected);
    assert_eq!(
        buf, &expected,
        "torn read: block inconsistent with seed {seed}"
    );
    seed
}

#[test]
fn create_preallocates_exact_size_and_roundtrips() {
    let tmp = TempPath::new("create-roundtrip");
    let file = AlignedFile::create(tmp.path(), 64).unwrap();
    assert_eq!(file.block_count(), 64);
    assert_eq!(file.byte_len(), 64 * BLOCK_SIZE as u64);
    assert_eq!(file.path(), tmp.path());
    assert_eq!(file.is_unbuffered(), cfg!(windows));
    assert_eq!(file.backend_type(), BackendType::AlignedFile);
    let desc = file.describe();
    assert!(desc.contains("AlignedFile"));
    assert!(desc.contains("64 blocks"));
    assert_eq!(fs::metadata(tmp.path()).unwrap().len(), 64 * 4096);

    // Freshly preallocated container reads back as zeros.
    let mut probe = AlignedBuffer::new_blocks(1);
    probe.fill(0xEE);
    file.read_at(0, &mut probe).unwrap();
    assert!(
        probe.iter().all(|&b| b == 0),
        "fresh container should read zeros"
    );
    file.read_at(63, &mut probe).unwrap();
    assert!(probe.iter().all(|&b| b == 0));

    // The first Windows I/O call opens a pooled per-caller handle; the
    // primary handle is only a fallback and is not used on this path.
    #[cfg(windows)]
    assert_eq!(file.pooled_handles(), 1);

    // Single-block writes / reads with patterns at scattered blocks.
    let mut written = Vec::new();
    for block in [0u64, 1, 5, 17, 31, 32, 62, 63] {
        let mut buf = AlignedBuffer::new_blocks(1);
        tagged_pattern(7000 + block, &mut buf);
        file.write_at(block, &buf).unwrap();
        written.push((block, buf));
    }
    for (block, want) in &written {
        let mut got = AlignedBuffer::new_blocks(1);
        got.fill(0x11);
        file.read_at(*block, &mut got).unwrap();
        assert_eq!(&got, want, "block {block}");
        assert_eq!(verify_tagged(&got), 7000 + block);
    }

    // Multi-block convenience write/read (3 consecutive blocks).
    let mut multi = AlignedBuffer::new_blocks(3);
    for i in 0..3 {
        let mut tmp_block = AlignedBuffer::new_blocks(1);
        tagged_pattern(8000 + i as u64, &mut tmp_block);
        multi
            .block_mut(i)
            .unwrap()
            .copy_from_slice(tmp_block.as_slice());
    }
    file.write_at(10, &multi).unwrap();
    let mut multi_back = AlignedBuffer::new_blocks(3);
    file.read_at(10, &mut multi_back).unwrap();
    assert_eq!(multi_back, multi);
    for i in 0..3 {
        let mut one = AlignedBuffer::new_blocks(1);
        file.read_at(10 + i as u64, &mut one).unwrap();
        assert_eq!(verify_tagged(&one), 8000 + i as u64);
    }

    // Untouched neighbours of the multi-block write are still zero.
    for block in [9u64, 13] {
        let mut one = AlignedBuffer::new_blocks(1);
        one.fill(0x55);
        file.read_at(block, &mut one).unwrap();
        assert!(
            one.iter().all(|&b| b == 0),
            "block {block} should still be zero"
        );
    }

    file.flush().unwrap();
}

#[test]
fn open_existing_validates_size_and_preserves_data() {
    let tmp = TempPath::new("open-existing");
    {
        let file = AlignedFile::create(tmp.path(), 16).unwrap();
        let mut buf = AlignedBuffer::new_blocks(1);
        tagged_pattern(1234, &mut buf);
        file.write_at(7, &buf).unwrap();
        file.flush().unwrap();
    }
    {
        let file = AlignedFile::open(tmp.path()).unwrap();
        assert_eq!(file.block_count(), 16);
        assert_eq!(file.byte_len(), 16 * 4096);
        let mut got = AlignedBuffer::new_blocks(1);
        file.read_at(7, &mut got).unwrap();
        assert_eq!(verify_tagged(&got), 1234);
        // Data persists across handles/reopens.
        let mut buf = AlignedBuffer::new_blocks(1);
        tagged_pattern(4321, &mut buf);
        file.write_at(15, &buf).unwrap();
    }
    {
        let file = AlignedFile::open(tmp.path()).unwrap();
        let mut got = AlignedBuffer::new_blocks(1);
        file.read_at(15, &mut got).unwrap();
        assert_eq!(verify_tagged(&got), 4321);
    }
}

#[test]
fn open_rejects_misaligned_file_size() {
    let tmp = TempPath::new("bad-size");
    fs::write(tmp.path(), vec![0xABu8; 1000]).unwrap();
    match AlignedFile::open(tmp.path()) {
        Err(AlignedFileError::InvalidSize { len }) => assert_eq!(len, 1000),
        other => panic!("expected InvalidSize, got {other:?}"),
    }
    let msg = AlignedFile::open(tmp.path()).unwrap_err().to_string();
    assert!(
        msg.contains("1000"),
        "message should mention the length: {msg}"
    );
    assert!(
        msg.contains("4096"),
        "message should mention the block size: {msg}"
    );

    // A 4097-byte file is misaligned too.
    fs::write(tmp.path(), vec![0u8; 4097]).unwrap();
    assert!(matches!(
        AlignedFile::open(tmp.path()),
        Err(AlignedFileError::InvalidSize { len: 4097 })
    ));

    // open_or_create reports a size mismatch for both misaligned and
    // aligned-but-different files.
    fs::write(tmp.path(), vec![0u8; 1000]).unwrap();
    match AlignedFile::open_or_create(tmp.path(), 2) {
        Err(AlignedFileError::SizeMismatch { expected, actual }) => {
            assert_eq!(expected, 2 * 4096);
            assert_eq!(actual, 1000);
        }
        other => panic!("expected SizeMismatch, got {other:?}"),
    }
    fs::write(tmp.path(), vec![0u8; 2 * 4096]).unwrap();
    match AlignedFile::open_or_create(tmp.path(), 3) {
        Err(AlignedFileError::SizeMismatch { expected, actual }) => {
            assert_eq!(expected, 3 * 4096);
            assert_eq!(actual, 2 * 4096);
        }
        other => panic!("expected SizeMismatch, got {other:?}"),
    }
}

#[test]
fn create_open_or_create_edge_cases() {
    let tmp = TempPath::new("edges");

    // open on a missing file: structured IO error.
    match AlignedFile::open(tmp.path()) {
        Err(AlignedFileError::Io(err)) => {
            assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        }
        other => panic!("expected Io(NotFound), got {other:?}"),
    }

    // create fails when the file already exists.
    fs::write(tmp.path(), vec![0u8; 4096]).unwrap();
    match AlignedFile::create(tmp.path(), 1) {
        Err(AlignedFileError::Io(err)) => {
            assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        }
        other => panic!("expected Io(AlreadyExists), got {other:?}"),
    }
    fs::remove_file(tmp.path()).unwrap();

    // open_or_create creates a missing file, preallocated to the exact size.
    {
        let file = AlignedFile::open_or_create(tmp.path(), 5).unwrap();
        assert_eq!(file.block_count(), 5);
        assert_eq!(fs::metadata(tmp.path()).unwrap().len(), 5 * 4096);
        let mut buf = AlignedBuffer::new_blocks(1);
        tagged_pattern(31337, &mut buf);
        file.write_at(4, &buf).unwrap();
    }
    // ... and reopens an existing file of matching size without truncating.
    {
        let file = AlignedFile::open_or_create(tmp.path(), 5).unwrap();
        assert_eq!(file.block_count(), 5);
        let mut got = AlignedBuffer::new_blocks(1);
        file.read_at(4, &mut got).unwrap();
        assert_eq!(verify_tagged(&got), 31337);
    }

    // Zero-block container.
    let zero = TempPath::new("zero");
    let file = AlignedFile::create(zero.path(), 0).unwrap();
    assert_eq!(file.block_count(), 0);
    assert_eq!(file.byte_len(), 0);
    assert_eq!(fs::metadata(zero.path()).unwrap().len(), 0);
    let mut buf = AlignedBuffer::new_blocks(1);
    let err = file.read_at(0, &mut buf).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);
    drop(file);
    let reopened = AlignedFile::open(zero.path()).unwrap();
    assert_eq!(reopened.block_count(), 0);

    // Overflowing block count is rejected before touching the filesystem.
    let overflow = TempPath::new("overflow");
    match AlignedFile::create(overflow.path(), u64::MAX) {
        Err(AlignedFileError::SizeOverflow { blocks }) => assert_eq!(blocks, u64::MAX),
        other => panic!("expected SizeOverflow, got {other:?}"),
    }
    assert!(
        !overflow.path().exists(),
        "no file should be created on overflow"
    );
    assert!(matches!(
        AlignedFile::open_or_create(overflow.path(), u64::MAX / 4096 + 1),
        Err(AlignedFileError::SizeOverflow { .. })
    ));
}

#[test]
fn out_of_bounds_errors_leave_buffer_and_file_untouched() {
    let tmp = TempPath::new("bounds");
    let file = AlignedFile::create(tmp.path(), 4).unwrap();

    let mut probe = AlignedBuffer::new_blocks(1);
    probe.fill(0x42);
    let err = file.read_at(4, &mut probe).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);
    assert_eq!(err.os_code, None);
    assert!(
        probe.iter().all(|&b| b == 0x42),
        "failed read must not touch buffer"
    );

    let mut data = AlignedBuffer::new_blocks(1);
    tagged_pattern(1, &mut data);
    let err = file.write_at(4, &data).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);

    // Multi-block range crossing the end must not write the in-range part.
    let mut three = AlignedBuffer::new_blocks(3);
    for i in 0..3usize {
        let mut one = AlignedBuffer::new_blocks(1);
        tagged_pattern(100 + i as u64, &mut one);
        three.block_mut(i).unwrap().copy_from_slice(one.as_slice());
    }
    let err = file.write_at(2, &three).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);
    let mut check = AlignedBuffer::new_blocks(1);
    check.fill(0x7F);
    file.read_at(2, &mut check).unwrap();
    assert!(
        check.iter().all(|&b| b == 0),
        "rejected write must not modify block 2"
    );
    file.read_at(3, &mut check).unwrap();
    assert!(
        check.iter().all(|&b| b == 0),
        "rejected write must not modify block 3"
    );

    let mut read_three = AlignedBuffer::new_blocks(3);
    let err = file.read_at(2, &mut read_three).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);

    // u64::MAX block index.
    let err = file.write_at(u64::MAX, &data).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);
    let err = file.read_at(u64::MAX, &mut probe).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);

    // Zero-block buffer: no-op within [0, capacity], OutOfBounds beyond.
    let mut empty = AlignedBuffer::empty();
    assert_eq!(file.read_at(0, &mut empty), Ok(()));
    assert_eq!(file.read_at(4, &mut empty), Ok(()));
    assert_eq!(file.write_at(4, &empty), Ok(()));
    assert_eq!(
        file.read_at(5, &mut empty).unwrap_err().kind,
        BackendErrorKind::OutOfBounds
    );
    assert_eq!(fs::metadata(tmp.path()).unwrap().len(), 4 * 4096);
}

#[test]
fn os_errors_are_reported_with_os_code() {
    let base = std::env::temp_dir().join("loki-io-tests");
    fs::create_dir_all(&base).unwrap();
    let missing_parent = base.join(format!(
        "definitely-missing-parent-{}-{}",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let path = missing_parent.join("file.bin");
    match AlignedFile::create(&path, 1) {
        Err(AlignedFileError::Io(err)) => {
            let code = err.raw_os_error();
            assert!(
                code.is_some(),
                "OS errors should carry a raw OS code: {err:?}"
            );
            #[cfg(windows)]
            assert_eq!(
                code,
                Some(3),
                "ERROR_PATH_NOT_FOUND expected for a missing parent: {err:?}"
            );
        }
        other => panic!("expected Io error, got {other:?}"),
    }
}

#[test]
fn concurrent_positional_reads_and_writes() {
    const BLOCKS: u64 = 128;
    const WRITERS: u64 = 8;
    const PER_WRITER: u64 = BLOCKS / WRITERS;

    let tmp = TempPath::new("concurrent");
    let file = Arc::new(AlignedFile::create(tmp.path(), BLOCKS).unwrap());

    // Phase 1: each writer owns a disjoint 16-block region, writes tagged
    // patterns, then re-reads and verifies them.
    let barrier = Arc::new(Barrier::new(WRITERS as usize));
    let mut handles = Vec::new();
    for t in 0..WRITERS {
        let file = Arc::clone(&file);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let first = t * PER_WRITER;
            for round in 0..25u64 {
                for b in 0..PER_WRITER {
                    let block = first + b;
                    let seed = (t + 1) * 1_000_000 + round * 1_000 + block;
                    let mut buf = AlignedBuffer::new_blocks(1);
                    tagged_pattern(seed, &mut buf);
                    file.write_at(block, &buf).unwrap();
                    let mut back = AlignedBuffer::new_blocks(1);
                    file.read_at(block, &mut back).unwrap();
                    assert_eq!(verify_tagged(&back), seed);
                }
            }
            barrier.wait();
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // Phase 2: all regions are complete; readers on all 128 blocks (including
    // blocks owned by other threads) verify the final patterns while writers
    // keep rewriting their own regions concurrently. Every read must be one
    // untorn pattern from the owning writer's seed range. Only Windows promises
    // that for a block that is written at the same time; elsewhere a lock per
    // block stands in for the owner of the file. Seeds are laid out
    // as `(owner + 1) * 1e9 + round * BLOCKS + block`, so the reader can
    // recover the owner, round and block from the tag alone.
    const SEED_STRIDE: u64 = 1_000_000_000;
    // Seed every block with a valid phase-2 pattern (round 1000) before
    // starting readers, so any concurrent read is recognisable even before
    // its owner's first phase-2 write lands.
    for block in 0..BLOCKS {
        let owner = block / PER_WRITER;
        let seed = (owner + 1) * SEED_STRIDE + 1_000 * BLOCKS + block;
        let mut buf = AlignedBuffer::new_blocks(1);
        tagged_pattern(seed, &mut buf);
        file.write_at(block, &buf).unwrap();
    }
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let locks: Arc<Vec<_>> = Arc::new((0..BLOCKS).map(|_| std::sync::RwLock::new(())).collect());
    let mut writers = Vec::new();
    for t in 0..WRITERS {
        let locks = Arc::clone(&locks);
        let file = Arc::clone(&file);
        let done = Arc::clone(&done);
        writers.push(std::thread::spawn(move || {
            let first = t * PER_WRITER;
            let mut round = 1_001u64;
            while !done.load(Ordering::Relaxed) {
                for b in 0..PER_WRITER {
                    let block = first + b;
                    let seed = (t + 1) * SEED_STRIDE + round * BLOCKS + block;
                    let mut buf = AlignedBuffer::new_blocks(1);
                    tagged_pattern(seed, &mut buf);
                    let _alone = (!cfg!(windows)).then(|| locks[block as usize].write().unwrap());
                    file.write_at(block, &buf).unwrap();
                }
                round += 1;
            }
        }));
    }
    let mut readers = Vec::new();
    for r in 0..4u64 {
        let locks = Arc::clone(&locks);
        let file = Arc::clone(&file);
        readers.push(std::thread::spawn(move || {
            let mut checked = 0u64;
            for i in 0..64u64 {
                // Deterministic pseudo-random block order.
                let block = ((r + 1) * 7919 + i * 104_729) % BLOCKS;
                let mut back = AlignedBuffer::new_blocks(1);
                {
                    let _shared = (!cfg!(windows)).then(|| locks[block as usize].read().unwrap());
                    file.read_at(block, &mut back).unwrap();
                }
                let seed = verify_tagged(&back);
                let owner = seed / SEED_STRIDE - 1;
                let inner = seed % SEED_STRIDE;
                let round = inner / BLOCKS;
                let seen_block = inner % BLOCKS;
                assert_eq!(seen_block, block, "seed {seed} belongs to another block");
                assert_eq!(
                    owner,
                    block / PER_WRITER,
                    "seed {seed} belongs to another writer"
                );
                assert!(round >= 1_000, "seed {seed} has unexpected round {round}");
                checked += 1;
            }
            checked
        }));
    }
    let mut total_checked = 0;
    for r in readers {
        total_checked += r.join().unwrap();
    }
    done.store(true, Ordering::Relaxed);
    for w in writers {
        w.join().unwrap();
    }
    assert_eq!(total_checked, 4 * 64);
}

#[cfg(windows)]
#[test]
fn windows_no_buffering_flag_is_really_enforced_by_the_os() {
    use std::io::Read;
    use std::os::windows::fs::{FileExt, OpenOptionsExt};

    let tmp = TempPath::new("no-buffering-check");
    let file = AlignedFile::create(tmp.path(), 4).unwrap();
    assert!(file.is_unbuffered());
    let mut good = AlignedBuffer::new_blocks(1);
    tagged_pattern(5, &mut good);
    file.write_at(0, &good).unwrap();
    let mut back = AlignedBuffer::new_blocks(1);
    file.read_at(0, &mut back).unwrap();
    assert_eq!(back, good);

    // A second handle with the same FILE_FLAG_NO_BUFFERING flag but without
    // 4 KiB-aligned buffers/offsets: the OS must reject these requests with
    // ERROR_INVALID_PARAMETER (87), proving the flag is not silently ignored
    // on this filesystem. (If a filesystem ignored NO_BUFFERING entirely,
    // these calls would succeed and this test would fail.)
    let raw = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(loki_io::FILE_FLAG_NO_BUFFERING)
        .open(tmp.path())
        .unwrap();

    // Misaligned buffer address (aligned Vec shifted by one byte).
    let mut storage = vec![0u8; 2 * BLOCK_SIZE];
    let misaligned = &mut storage[1..1 + BLOCK_SIZE];
    let err = raw
        .seek_read(misaligned, 0)
        .expect_err("OS must reject misaligned unbuffered read buffer");
    assert_eq!(
        err.raw_os_error(),
        Some(87),
        "unexpected error for misaligned buffer: {err:?}"
    );

    // Misaligned file offset (256 bytes: not a multiple of 512 or 4096) with
    // an aligned buffer.
    let mut aligned = AlignedBuffer::new_blocks(1);
    let err = raw
        .seek_read(aligned.as_mut_slice(), 256)
        .expect_err("OS must reject misaligned unbuffered read offset");
    assert_eq!(
        err.raw_os_error(),
        Some(87),
        "unexpected error for misaligned offset: {err:?}"
    );

    // Misaligned length (256 bytes) with aligned buffer and offset.
    let err = raw
        .seek_write(&aligned.as_slice()[..256], 0)
        .expect_err("OS must reject misaligned unbuffered write length");
    assert_eq!(
        err.raw_os_error(),
        Some(87),
        "unexpected error for misaligned length: {err:?}"
    );

    // The same file read through a normally buffered handle works and sees
    // the block written through `AlignedFile`; misaligned buffered reads are
    // fine there, confirming the rejections above came from the flag.
    let mut buffered = fs::File::open(tmp.path()).unwrap();
    let mut full = Vec::new();
    buffered.read_to_end(&mut full).unwrap();
    assert_eq!(full.len(), 4 * BLOCK_SIZE);
    assert_eq!(full[0], tag_byte(&good));
    for (i, &b) in full[..BLOCK_SIZE].iter().enumerate() {
        assert_eq!(b, good[i], "buffered view of block 0 differs at byte {i}");
    }
    let mut byte = [0u8; 1];
    let n = buffered.seek_read(&mut byte, 1).unwrap();
    assert_eq!(n, 1);
    assert_eq!(byte[0], good[1]);
}

#[cfg(windows)]
fn tag_byte(buf: &AlignedBuffer) -> u8 {
    buf[0]
}
