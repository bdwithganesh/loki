//! Tests for the in-memory `MemoryBlocks` backend and `BlockBackend` defaults.

use std::sync::Arc;

use loki_io::{
    check_block_range, AlignedBuffer, BackendError, BackendErrorKind, BackendType, BlockBackend,
    MemoryBlocks, BLOCK_SIZE,
};

fn pattern(seed: u64, buf: &mut AlignedBuffer) {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for chunk in buf.as_mut_slice().chunks_exact_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        chunk.copy_from_slice(&state.to_le_bytes());
    }
}

/// Pattern whose first 8 bytes store the seed, so a whole-block read can be
/// checked for tearing by regenerating the block from the observed tag.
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

/// Verifies that `buf` is an untorn `tagged_pattern` and returns its seed.
fn verify_tagged(buf: &AlignedBuffer) -> u64 {
    let seed = u64::from_le_bytes(buf[..8].try_into().unwrap());
    let mut expected = AlignedBuffer::new_blocks(1);
    tagged_pattern(seed, &mut expected);
    assert_eq!(
        buf, &expected,
        "torn read: block not consistent with seed {seed}"
    );
    seed
}

#[test]
fn metadata_and_zero_initialisation() {
    let mem = MemoryBlocks::new(7);
    assert_eq!(mem.block_count(), 7);
    assert_eq!(mem.len(), 7);
    assert!(!mem.is_empty());
    assert_eq!(mem.backend_type(), BackendType::MemoryBlocks);
    assert!(mem.describe().contains("MemoryBlocks"));
    assert!(mem.describe().contains("7 block"));

    for block in 0..7 {
        let mut buf = AlignedBuffer::new_blocks(1);
        buf.fill(0xFF);
        mem.read_at(block, &mut buf).unwrap();
        assert!(
            buf.iter().all(|&b| b == 0),
            "block {block} should start zeroed"
        );
    }

    let empty = MemoryBlocks::new(0);
    assert_eq!(empty.block_count(), 0);
    assert!(empty.is_empty());
    assert_eq!(empty.flush().unwrap(), ());
}

#[test]
fn single_and_multi_block_roundtrip() {
    let mem = MemoryBlocks::new(8);

    // Single-block writes/reads at every block.
    let mut written = Vec::new();
    for block in 0..8u64 {
        let mut buf = AlignedBuffer::new_blocks(1);
        pattern(block + 1, &mut buf);
        mem.write_at(block, &buf).unwrap();
        written.push(buf);
    }
    for block in 0..8u64 {
        let mut buf = AlignedBuffer::new_blocks(1);
        buf.fill(0xAA);
        mem.read_at(block, &mut buf).unwrap();
        assert_eq!(buf, written[block as usize]);
    }

    // Multi-block write and read (convenience: 1 buffer = N consecutive blocks).
    let mut multi = AlignedBuffer::new_blocks(4);
    pattern(999, &mut multi);
    mem.write_at(2, &multi).unwrap();
    let mut back = AlignedBuffer::new_blocks(4);
    mem.read_at(2, &mut back).unwrap();
    assert_eq!(back, multi);
    for i in 0..4 {
        assert_eq!(
            multi.block(i).unwrap(),
            back.block(i).unwrap(),
            "multi-block slice {i}"
        );
    }
    // Blocks 0, 1, 6, 7 untouched by the multi-block write.
    for block in [0u64, 1, 6, 7] {
        let mut buf = AlignedBuffer::new_blocks(1);
        mem.read_at(block, &mut buf).unwrap();
        assert_eq!(buf, written[block as usize]);
    }
}

#[test]
fn batch_helpers_read_and_write_blocks() {
    let mem = MemoryBlocks::new(16);
    let mut w0 = AlignedBuffer::new_blocks(1);
    let mut w1 = AlignedBuffer::new_blocks(1);
    let mut w2 = AlignedBuffer::new_blocks(1);
    pattern(10, &mut w0);
    pattern(11, &mut w1);
    pattern(12, &mut w2);

    let results = mem.write_blocks(5, &[&w0, &w1, &w2]);
    assert_eq!(results, vec![Ok(()), Ok(()), Ok(())]);

    let mut r0 = AlignedBuffer::new_blocks(1);
    let mut r1 = AlignedBuffer::new_blocks(1);
    let mut r2 = AlignedBuffer::new_blocks(1);
    {
        let mut refs: Vec<&mut AlignedBuffer> = vec![&mut r0, &mut r1, &mut r2];
        let results = mem.read_blocks(5, &mut refs);
        assert_eq!(results, vec![Ok(()), Ok(()), Ok(())]);
    }
    assert_eq!(r0, w0);
    assert_eq!(r1, w1);
    assert_eq!(r2, w2);

    // Default batch helper requires exactly one block per buffer.
    let mut big = AlignedBuffer::new_blocks(2);
    let mut one = AlignedBuffer::new_blocks(1);
    let mut refs: Vec<&mut AlignedBuffer> = vec![&mut one, &mut big];
    let results = mem.read_blocks(0, &mut refs);
    assert_eq!(results[0], Ok(()));
    assert!(matches!(
        results[1],
        Err(BackendError {
            kind: BackendErrorKind::InvalidLength,
            ..
        })
    ));

    // Overflowing first_block in the default helper yields OutOfBounds, not a panic.
    let mut tiny = AlignedBuffer::new_blocks(1);
    let refs: Vec<&AlignedBuffer> = vec![&tiny, &tiny];
    let results = mem.write_blocks(u64::MAX, &refs);
    assert!(results.iter().all(|r| matches!(
        r,
        Err(BackendError {
            kind: BackendErrorKind::OutOfBounds,
            ..
        })
    )));
    let mut refs: Vec<&mut AlignedBuffer> = vec![&mut tiny];
    let results = mem.read_blocks(u64::MAX, &mut refs);
    assert!(matches!(
        results[0],
        Err(BackendError {
            kind: BackendErrorKind::OutOfBounds,
            ..
        })
    ));
}

#[test]
fn out_of_bounds_errors_do_not_modify_store_or_buffer() {
    let mem = MemoryBlocks::new(4);
    let mut seed = AlignedBuffer::new_blocks(1);
    pattern(42, &mut seed);
    mem.write_at(0, &seed).unwrap();

    // Single block beyond capacity.
    let mut probe = AlignedBuffer::new_blocks(1);
    probe.fill(0x77);
    let err = mem.read_at(4, &mut probe).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);
    assert_eq!(err.os_code, None);
    assert!(err.message.contains("outside backend capacity"));
    assert!(
        probe.iter().all(|&b| b == 0x77),
        "failed read must not touch buffer"
    );

    let err = mem.write_at(4, &seed).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);

    // Multi-block range crossing the end.
    let mut multi = AlignedBuffer::new_blocks(3);
    pattern(43, &mut multi);
    let err = mem.write_at(2, &multi).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);
    // The rejected write must not have written the in-range blocks 2 and 3.
    assert_eq!(mem.read_at(2, &mut probe).unwrap(), ());
    assert!(probe.iter().all(|&b| b == 0));

    let mut read_multi = AlignedBuffer::new_blocks(3);
    let err = mem.read_at(2, &mut read_multi).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);

    // u64::MAX block index is out of bounds (and must not overflow).
    let mut one = AlignedBuffer::new_blocks(1);
    assert!(mem.read_at(u64::MAX, &mut one).is_err());
    assert!(mem.write_at(u64::MAX, &one).is_err());
}

#[test]
fn zero_block_transfers_are_noops_with_bounds_check() {
    let mem = MemoryBlocks::new(3);
    let mut empty = AlignedBuffer::empty();
    assert_eq!(mem.read_at(0, &mut empty), Ok(()));
    assert_eq!(mem.read_at(3, &mut empty), Ok(())); // [3, 3) is inside [0, 3]
    assert_eq!(mem.write_at(3, &empty), Ok(()));
    let err = mem.read_at(4, &mut empty).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);
    let err = mem.write_at(u64::MAX, &empty).unwrap_err();
    assert_eq!(err.kind, BackendErrorKind::OutOfBounds);
}

#[test]
fn check_block_range_helper() {
    assert_eq!(check_block_range(0, 0, 0), Ok(()));
    assert_eq!(check_block_range(0, 4, 4), Ok(()));
    assert_eq!(check_block_range(4, 0, 4), Ok(()));
    assert_eq!(
        check_block_range(5, 0, 4).unwrap_err().kind,
        BackendErrorKind::OutOfBounds
    );
    assert_eq!(
        check_block_range(1, 4, 4).unwrap_err().kind,
        BackendErrorKind::OutOfBounds
    );
    assert_eq!(
        check_block_range(u64::MAX, 2, u64::MAX).unwrap_err().kind,
        BackendErrorKind::OutOfBounds
    );
    assert_eq!(check_block_range(u64::MAX, 0, u64::MAX), Ok(()));
}

#[test]
fn concurrent_readers_and_writers_never_observe_torn_blocks() {
    let mem = Arc::new(MemoryBlocks::new(64));
    // Pre-fill blocks with deterministic per-block patterns.
    let initial: Arc<Vec<AlignedBuffer>> = Arc::new(
        (0..64u64)
            .map(|b| {
                let mut buf = AlignedBuffer::new_blocks(1);
                if b < 8 {
                    tagged_pattern((b + 1) * 100_000, &mut buf);
                } else {
                    pattern(1000 + b, &mut buf);
                }
                buf
            })
            .collect(),
    );
    for (b, buf) in initial.iter().enumerate() {
        mem.write_at(b as u64, buf).unwrap();
    }

    let mut handles = Vec::new();
    // 8 writers, each owning one block and repeatedly overwriting it with
    // tagged patterns (seeds = block * 100_000 + iteration, all distinct and
    // non-zero so every intermediate state is recognisable).
    for t in 0..8u64 {
        let mem = Arc::clone(&mem);
        handles.push(std::thread::spawn(move || {
            for iter in 0..400u64 {
                let mut buf = AlignedBuffer::new_blocks(1);
                tagged_pattern((t + 1) * 100_000 + iter, &mut buf);
                mem.write_at(t, &buf).unwrap();
                let mut back = AlignedBuffer::new_blocks(1);
                mem.read_at(t, &mut back).unwrap();
                assert_eq!(verify_tagged(&back), (t + 1) * 100_000 + iter);
            }
        }));
    }
    // 4 readers hammer the written blocks: every read must observe one whole
    // tagged pattern, never a mix of two generations.
    for _ in 0..4 {
        let mem = Arc::clone(&mem);
        handles.push(std::thread::spawn(move || {
            for _ in 0..400 {
                for block in 0..8u64 {
                    let mut back = AlignedBuffer::new_blocks(1);
                    mem.read_at(block, &mut back).unwrap();
                    let seed = verify_tagged(&back);
                    let base = (block + 1) * 100_000;
                    assert!(
                        seed >= base && seed < base + 400,
                        "block {block} observed seed {seed} from another block"
                    );
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    // Blocks 8..64 were never written after initialisation.
    for block in 8..64usize {
        let mut back = AlignedBuffer::new_blocks(1);
        mem.read_at(block as u64, &mut back).unwrap();
        assert_eq!(back, initial[block]);
    }
    // Now write final tagged patterns sequentially and verify read-only
    // access from many threads sees the exact final state.
    for block in 0..8u64 {
        let mut buf = AlignedBuffer::new_blocks(1);
        tagged_pattern(900_000 + block, &mut buf);
        mem.write_at(block, &buf).unwrap();
    }
    let readers: Vec<_> = (0..4)
        .map(|_| {
            let mem = Arc::clone(&mem);
            std::thread::spawn(move || {
                for _ in 0..200 {
                    for block in 0..8u64 {
                        let mut back = AlignedBuffer::new_blocks(1);
                        mem.read_at(block, &mut back).unwrap();
                        assert_eq!(verify_tagged(&back), 900_000 + block);
                    }
                }
            })
        })
        .collect();
    for r in readers {
        r.join().unwrap();
    }
}

#[test]
fn multi_block_transfer_matches_sum_of_block_sizes() {
    let mem = MemoryBlocks::new(6);
    let mut buf = AlignedBuffer::new_blocks(6);
    assert_eq!(buf.len(), 6 * BLOCK_SIZE);
    pattern(7, &mut buf);
    mem.write_at(0, &buf).unwrap();
    for b in 0..6u64 {
        let mut one = AlignedBuffer::new_blocks(1);
        mem.read_at(b, &mut one).unwrap();
        assert_eq!(one.as_slice(), buf.block(b as usize).unwrap());
    }
}

#[test]
fn backend_is_usable_as_trait_object_across_threads() {
    let backend: Arc<dyn BlockBackend> = Arc::new(MemoryBlocks::new(4));
    let mut handles = Vec::new();
    for t in 0..4u64 {
        let backend = Arc::clone(&backend);
        handles.push(std::thread::spawn(move || {
            let mut buf = AlignedBuffer::new_blocks(1);
            pattern(t + 1, &mut buf);
            backend.write_at(t, &buf).unwrap();
            let mut out = AlignedBuffer::new_blocks(1);
            backend.read_at(t, &mut out).unwrap();
            assert_eq!(out, buf);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(backend.block_count(), 4);
}
