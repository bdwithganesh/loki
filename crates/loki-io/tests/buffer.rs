//! Tests for `AlignedBuffer` invariants and allocator behaviour.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use loki_io::{AlignedBuffer, BufferError, BLOCK_ALIGN, BLOCK_SIZE};

const BLOCK_ALIGN_TEST: usize = 4096;

#[test]
fn constants_match_the_4k_contract() {
    assert_eq!(BLOCK_SIZE, 4096);
    assert_eq!(BLOCK_ALIGN, 4096);
    assert_eq!(BLOCK_ALIGN % BLOCK_SIZE, 0);
}

#[test]
fn alignment_length_and_zero_initialisation() {
    for blocks in [0usize, 1, 2, 3, 7, 16, 257, 1024] {
        let buf = AlignedBuffer::new_blocks(blocks);
        assert_eq!(buf.blocks(), blocks);
        assert_eq!(buf.len(), blocks * BLOCK_SIZE);
        assert_eq!(buf.len() % BLOCK_SIZE, 0);
        assert_eq!(
            buf.as_ptr() as usize % BLOCK_ALIGN_TEST,
            0,
            "blocks={blocks}"
        );
        assert_eq!(buf.as_slice().len(), buf.len());
        assert_eq!(buf.as_ptr(), buf.as_slice().as_ptr());
        assert_eq!(buf.is_empty(), blocks == 0);
        assert!(
            buf.iter().all(|&b| b == 0),
            "fresh buffer of {blocks} blocks must be zeroed"
        );
    }
}

#[test]
fn empty_buffer_is_aligned_and_owns_nothing() {
    let mut buf = AlignedBuffer::empty();
    assert_eq!(buf.blocks(), 0);
    assert_eq!(buf.len(), 0);
    assert!(buf.is_empty());
    assert_eq!(buf.as_ptr() as usize % BLOCK_ALIGN_TEST, 0);
    assert!(buf.as_slice().is_empty());
    assert!(buf.as_mut_slice().is_empty());
    assert_eq!(buf.as_ptr(), buf.as_mut_ptr());
    buf.fill(0xAA); // no-op on empty
    assert_eq!(buf, AlignedBuffer::default());
    let cloned = buf.clone();
    assert!(cloned.is_empty());
    assert_eq!(AlignedBuffer::try_new_blocks(0).unwrap(), buf);
    // Dropping empty and zero-sized clones must not free anything.
    for _ in 0..1000 {
        let _ = AlignedBuffer::empty();
    }
}

#[test]
fn deref_asref_and_mutation() {
    let mut buf = AlignedBuffer::new_blocks(2);
    assert_eq!(buf.len(), 2 * BLOCK_SIZE);

    // DerefMut to slice.
    buf[0] = 0x12;
    buf[BLOCK_SIZE - 1] = 0x34;
    buf[BLOCK_SIZE] = 0x56;
    let last = buf.len() - 1;
    buf[last] = 0x78;

    // Deref to slice.
    assert_eq!(buf[0], 0x12);
    assert_eq!(buf[BLOCK_SIZE - 1], 0x34);
    assert_eq!(buf[BLOCK_SIZE], 0x56);
    assert_eq!(buf[last], 0x78);

    // AsRef / AsMut.
    let as_ref: &[u8] = buf.as_ref();
    assert_eq!(as_ref.len(), 2 * BLOCK_SIZE);
    let as_mut: &mut [u8] = buf.as_mut();
    as_mut[1] = 0x99;
    assert_eq!(buf[1], 0x99);

    // fill / copy_from_slice.
    buf.fill(0x5A);
    assert!(buf.iter().all(|&b| b == 0x5A));
    let pattern: Vec<u8> = (0..BLOCK_SIZE).map(|i| (i * 7 % 251) as u8).collect();
    buf.copy_from_slice(&pattern);
    assert_eq!(&buf[..BLOCK_SIZE], &pattern[..]);
    assert!(buf[BLOCK_SIZE..].iter().all(|&b| b == 0x5A));
}

#[test]
fn block_views_and_bounds() {
    let mut buf = AlignedBuffer::new_blocks(3);
    for i in 0..3 {
        assert_eq!(buf.block(i).unwrap().len(), BLOCK_SIZE);
        buf.block_mut(i).unwrap().fill(i as u8 + 1);
    }
    assert!(buf.block(3).is_none());
    assert!(buf.block_mut(3).is_none());
    assert!(buf.block(usize::MAX).is_none());
    for i in 0..3 {
        assert!(buf.block(i).unwrap().iter().all(|&b| b == i as u8 + 1));
    }
    let empty = AlignedBuffer::empty();
    assert!(empty.block(0).is_none());
}

#[test]
fn clone_eq_and_debug() {
    let mut original = AlignedBuffer::new_blocks(2);
    for (i, b) in original.as_mut_slice().iter_mut().enumerate() {
        *b = (i % 253) as u8;
    }
    let mut copy = original.clone();
    assert_eq!(original, copy);
    assert_ne!(original.as_ptr(), copy.as_ptr());
    assert_eq!(copy.as_ptr() as usize % BLOCK_ALIGN_TEST, 0);

    // Mutating the clone must not affect the original.
    let first_original_byte = original[0];
    copy[0] = first_original_byte.wrapping_add(1);
    assert_ne!(original, copy);
    assert_eq!(original[0], first_original_byte);

    let debug = format!("{original:?}");
    assert!(debug.contains("AlignedBuffer"));
    assert!(debug.contains("blocks: 2"));
    assert!(debug.contains("4096"));

    // A 0-block buffer and a 1-block zero buffer are not equal (different len).
    assert_ne!(AlignedBuffer::empty(), AlignedBuffer::new_blocks(1));
}

#[test]
fn fallible_allocation_reports_overflow_and_succeeds_for_valid_sizes() {
    assert!(matches!(
        AlignedBuffer::try_new_blocks(usize::MAX),
        Err(BufferError::TooLarge { blocks: usize::MAX })
    ));
    // Blocks whose byte length overflows usize.
    assert!(matches!(
        AlignedBuffer::try_new_blocks(usize::MAX / BLOCK_SIZE + 1),
        Err(BufferError::TooLarge { .. })
    ));
    let err = BufferError::TooLarge { blocks: 7 };
    assert!(err.to_string().contains('7'));

    let buf = AlignedBuffer::try_new_blocks(4).unwrap();
    assert_eq!(buf.blocks(), 4);
    assert!(buf.iter().all(|&b| b == 0));
    assert_eq!(buf.as_ptr() as usize % BLOCK_ALIGN_TEST, 0);
}

#[test]
fn large_buffer_is_usable_end_to_end() {
    // 8 MiB: 2048 blocks.
    let blocks = 2048usize;
    let mut buf = AlignedBuffer::new_blocks(blocks);
    assert_eq!(buf.len(), 8 * 1024 * 1024);
    assert_eq!(buf.as_ptr() as usize % BLOCK_ALIGN_TEST, 0);
    // Touch first, middle and last bytes of every block.
    for b in 0..blocks {
        let block = buf.block_mut(b).unwrap();
        block[0] = (b & 0xFF) as u8;
        block[BLOCK_SIZE / 2] = ((b >> 8) & 0xFF) as u8;
        block[BLOCK_SIZE - 1] = 0xFF;
    }
    for b in 0..blocks {
        let block = buf.block(b).unwrap();
        assert_eq!(block[0], (b & 0xFF) as u8);
        assert_eq!(block[BLOCK_SIZE / 2], ((b >> 8) & 0xFF) as u8);
        assert_eq!(block[BLOCK_SIZE - 1], 0xFF);
    }
}

#[test]
fn drop_stress_many_allocations_and_moves() {
    // Exercise allocate / write / move / clone / drop in many shapes and sizes.
    let mut checksum = 0u64;
    for round in 0..64usize {
        let blocks = (round * 37) % 129; // 0..=128 blocks per buffer
        let mut buf = AlignedBuffer::new_blocks(blocks);
        assert_eq!(buf.as_ptr() as usize % BLOCK_ALIGN_TEST, 0);
        if blocks > 0 {
            buf.fill(round as u8);
            let touch = (round * 13) % buf.len();
            buf[touch] = 0xEE;
        }
        // Move into a Vec (reallocation of the Vec must not move the heap data).
        let ptr = buf.as_ptr();
        let mut v = vec![buf];
        for _ in 0..3 {
            v.push(AlignedBuffer::new_blocks(round % 5));
        }
        assert_eq!(v[0].as_ptr(), ptr);
        let cloned = v.remove(0);
        assert_eq!(cloned.as_ptr(), ptr);
        checksum = checksum.wrapping_add(cloned.iter().map(|&b| b as u64).sum::<u64>());
        // `cloned` and `v` are dropped here.
    }
    // Deterministic checksum proves the loop actually ran over non-empty data.
    assert_ne!(checksum, 0);
}

#[test]
fn many_threads_allocate_and_free_concurrently() {
    let handles: Vec<_> = (0..8)
        .map(|t| {
            std::thread::spawn(move || {
                for i in 0..200usize {
                    let mut buf = AlignedBuffer::new_blocks((i + t) % 9);
                    assert_eq!(buf.as_ptr() as usize % BLOCK_ALIGN_TEST, 0);
                    if !buf.is_empty() {
                        buf.fill((t * 31 + i) as u8);
                        assert!(buf.iter().all(|&b| b == (t * 31 + i) as u8));
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn send_sync_and_hashable_usage() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AlignedBuffer>();

    let buf = AlignedBuffer::new_blocks(1);
    let mut hasher = DefaultHasher::new();
    buf.as_slice().hash(&mut hasher);
    let _ = hasher.finish();
}
