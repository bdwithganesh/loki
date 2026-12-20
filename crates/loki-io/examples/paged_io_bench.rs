//! Paged-KV container page I/O benchmark: old 4 KiB `IoLink` path vs the new
//! multi-block / overlapped `KvContainer` paths for 4/16/64 KiB pages.
//!
//! Run from the workspace root:
//!
//! ```text
//! cargo run --release -p loki-io --example paged_io_bench
//! cargo run --release -p loki-io --example paged_io_bench -- --path C:\tmp\paged_io.bin --size-mib 128 --reps 2
//! cargo run --release -p loki-io --example paged_io_bench -- --path E:\tmp\paged_io.bin --size-mib 64
//! ```
//!
//! Each page size benchmarks a random-page order over the whole container
//! (`--size-mib`, default 128 MiB) with three engines that mirror
//! `KvContainer`'s read/write implementations:
//!
//! * `IoLink` (old): one single-block `IoBatch` request per 4 KiB block
//!   (`K` requests per page through `IoLink` workers, per-block buffers and
//!   copies) — the pre-native I/O paged-KV container.
//! * `SyncMultiBlock`: one `K`-block `AlignedFile` `read_at`/`write_at` per
//!   page, submitted via `OverlappedFile` with `OverlappedEngine::SyncFallback`
//!   (`LOKI_KV_PAGE_IO=sync` / `sync_fallback`).
//! * `OverlappedIOCP`: one `K`-block overlapped request per page through
//!   `OverlappedFile::submit` (`OverlappedEngine::Auto`: native Windows IOCP
//!   where available, synchronous fallback elsewhere/setup failure), moving
//!   each page buffer through the batch with no copy.
//! * `Auto (policy)`: `KvContainer`'s default selection — `IoLink` for
//!   `K == 1` (4 KiB pages), `OverlappedIOCP` for `K >= 2`. The observed
//!   `is_native_iocp`/fallback state is printed at start and is never a hard
//!   assertion (a synchronous IOCP fallback is supported on every platform).
//!
//! Batch sizing matches `KvContainer`: `(512 blocks / K).max(1)` pages are
//! submitted together, then waited on. Every row is best-of-`--reps` and the
//! timed region includes all per-page buffer/allocation/copy work of that
//! engine (prefill and warmup are excluded). Temporary container files are
//! removed on exit.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use loki_io::{
    finish_batch, submit_batch, AlignedBuffer, AlignedFile, BlockBackend, IoBatch, IoLink,
    IoRequest, Operation, OverlappedEngine, OverlappedFile, OverlappedRequest, BLOCK_SIZE,
};

const CONTAINER_QUEUE_DEPTH: usize = 64;
const CONTAINER_BATCH_BLOCKS: usize = 512;
const PAGE_SIZES: [usize; 3] = [4096, 16384, 65536];
const DEFAULT_SIZE_MIB: usize = 128;
const DEFAULT_REPS: usize = 2;
const PREFILL_CHUNK_BLOCKS: usize = 64;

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

fn fill_pattern(buf: &mut AlignedBuffer, seed: u64) {
    let mut state = seed | 1;
    for chunk in buf.as_mut_slice().chunks_exact_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        chunk.copy_from_slice(&state.to_le_bytes());
    }
}

fn shuffled_pages(pages: usize, seed: u64) -> Vec<u32> {
    let mut sequence: Vec<u32> = (0..pages as u32).collect();
    let mut rng = XorShift64::new(seed);
    for i in (1..pages).rev() {
        let j = rng.below((i + 1) as u64) as usize;
        sequence.swap(i, j);
    }
    sequence
}

// ---------------------------------------------------------------------------
// Old 4 KiB IoLink container path (K single-block requests per page)
// ---------------------------------------------------------------------------

fn legacy_read_pages(link: &mut IoLink, k: usize, pages: &[u32], dst: &mut [AlignedBuffer]) {
    let pages_per_batch = (CONTAINER_BATCH_BLOCKS / k).max(1);
    for (chunk_idx, chunk_pages) in pages.chunks(pages_per_batch).enumerate() {
        let page_offset = chunk_idx * pages_per_batch;
        let mut requests = Vec::with_capacity(chunk_pages.len() * k);
        for &page in chunk_pages {
            for b in 0..k {
                requests.push(IoRequest::new_zeroed(page as u64 * k as u64 + b as u64));
            }
        }
        let count = requests.len();
        let mut batch = IoBatch::from_requests(requests);
        submit_batch(link, &mut batch, Operation::Read).expect("IoLink read submit failed");
        finish_batch(link, &mut batch, Operation::Read).expect("IoLink read finish failed");
        for (i, status) in batch.results().iter().take(count).enumerate() {
            assert!(
                status.is_success(),
                "IoLink read request {i} failed: {status}"
            );
        }
        for (local_pi, dst_buf) in dst[page_offset..page_offset + chunk_pages.len()]
            .iter_mut()
            .enumerate()
        {
            for b in 0..k {
                let src = batch.items()[local_pi * k + b].buffer.as_slice();
                let off = b * BLOCK_SIZE;
                dst_buf.as_mut_slice()[off..off + BLOCK_SIZE].copy_from_slice(src);
            }
        }
    }
}

fn legacy_write_pages(link: &mut IoLink, k: usize, pages: &[u32], src: &[AlignedBuffer]) {
    let pages_per_batch = (CONTAINER_BATCH_BLOCKS / k).max(1);
    for (chunk_idx, chunk_pages) in pages.chunks(pages_per_batch).enumerate() {
        let page_offset = chunk_idx * pages_per_batch;
        let mut requests = Vec::with_capacity(chunk_pages.len() * k);
        for (local_pi, &page) in chunk_pages.iter().enumerate() {
            let page_src = src[page_offset + local_pi].as_slice();
            for b in 0..k {
                let mut block_buf = AlignedBuffer::new_blocks(1);
                let off = b * BLOCK_SIZE;
                block_buf
                    .as_mut_slice()
                    .copy_from_slice(&page_src[off..off + BLOCK_SIZE]);
                requests.push(IoRequest::new(page as u64 * k as u64 + b as u64, block_buf));
            }
        }
        let count = requests.len();
        let mut batch = IoBatch::from_requests(requests);
        submit_batch(link, &mut batch, Operation::Write).expect("IoLink write submit failed");
        finish_batch(link, &mut batch, Operation::Write).expect("IoLink write finish failed");
        for (i, status) in batch.results().iter().take(count).enumerate() {
            assert!(
                status.is_success(),
                "IoLink write request {i} failed: {status}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// New multi-block container paths (one K-block operation per page)
// ---------------------------------------------------------------------------

fn multi_block_read_pages(
    file: &OverlappedFile,
    k: usize,
    pages: &[u32],
    dst: &mut [AlignedBuffer],
) {
    let pages_per_batch = (CONTAINER_BATCH_BLOCKS / k).max(1);
    for (chunk_idx, chunk_pages) in pages.chunks(pages_per_batch).enumerate() {
        let page_offset = chunk_idx * pages_per_batch;
        let dsts = &mut dst[page_offset..page_offset + chunk_pages.len()];
        let mut requests = Vec::with_capacity(chunk_pages.len());
        for (i, (&page, buf)) in chunk_pages.iter().zip(dsts.iter_mut()).enumerate() {
            requests.push(OverlappedRequest {
                index: i,
                first_block: page as u64 * k as u64,
                buffer: std::mem::take(buf),
            });
        }
        let completions = file.submit(Operation::Read, requests).into_completions();
        assert_eq!(completions.len(), chunk_pages.len());
        for completion in completions {
            assert!(
                completion.status.is_success(),
                "multi-block read page index {} failed: {}",
                completion.index,
                completion.status
            );
            dsts[completion.index] = completion.buffer;
        }
    }
}

fn multi_block_write_pages(
    file: &OverlappedFile,
    k: usize,
    pages: &[u32],
    src: &mut [AlignedBuffer],
) {
    let pages_per_batch = (CONTAINER_BATCH_BLOCKS / k).max(1);
    for (chunk_idx, chunk_pages) in pages.chunks(pages_per_batch).enumerate() {
        let page_offset = chunk_idx * pages_per_batch;
        let srcs = &mut src[page_offset..page_offset + chunk_pages.len()];
        let mut requests = Vec::with_capacity(chunk_pages.len());
        for (i, (&page, buf)) in chunk_pages.iter().zip(srcs.iter_mut()).enumerate() {
            requests.push(OverlappedRequest {
                index: i,
                first_block: page as u64 * k as u64,
                buffer: std::mem::take(buf),
            });
        }
        let completions = file.submit(Operation::Write, requests).into_completions();
        assert_eq!(completions.len(), chunk_pages.len());
        for completion in completions {
            assert!(
                completion.status.is_success(),
                "multi-block write page index {} failed: {}",
                completion.index,
                completion.status
            );
            srcs[completion.index] = completion.buffer;
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark driver
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Engine {
    IoLink,
    SyncMultiBlock,
    Overlapped,
    Auto,
}

impl Engine {
    fn label(self) -> &'static str {
        match self {
            Engine::IoLink => "IoLink4K",
            Engine::SyncMultiBlock => "SyncMultiBlock",
            Engine::Overlapped => "OverlappedIOCP",
            Engine::Auto => "Auto(policy)",
        }
    }

    /// `KvContainer` Auto policy: IoLink for 4 KiB pages (`K == 1`),
    /// multi-block overlapped for larger pages.
    fn resolve(self, k: usize) -> Self {
        match self {
            Engine::Auto if k == 1 => Engine::IoLink,
            Engine::Auto => Engine::Overlapped,
            other => other,
        }
    }
}

struct Row {
    page_bytes: usize,
    op: Operation,
    engine: &'static str,
    pages: usize,
    elapsed: Duration,
}

fn print_header() {
    println!(
        "{:>8} {:>5} {:<16} {:>8} {:>10} {:>10} {:>10} {:>9}",
        "page_KiB", "op", "engine", "pages", "elapsed_ms", "MiB/s", "pages/s", "us/page"
    );
    println!("{}", "-".repeat(86));
}

fn print_row(row: &Row) {
    let secs = row.elapsed.as_secs_f64().max(1e-9);
    let bytes = row.pages as f64 * row.page_bytes as f64;
    let mib_s = bytes / (1024.0 * 1024.0) / secs;
    let pages_s = row.pages as f64 / secs;
    let us_per_page = secs * 1e6 / row.pages as f64;
    println!(
        "{:>8} {:>5} {:<16} {:>8} {:>10.2} {:>10.1} {:>10.0} {:>9.2}",
        row.page_bytes / 1024,
        row.op,
        row.engine,
        row.pages,
        secs * 1000.0,
        mib_s,
        pages_s,
        us_per_page
    );
}

fn run_engine_once(
    engine: Engine,
    path: &Path,
    page_bytes: usize,
    op: Operation,
    pages: &[u32],
    buffers: &mut [AlignedBuffer],
) -> Duration {
    let k = page_bytes / BLOCK_SIZE;
    let mode = engine.resolve(k);
    let warm = pages.len().min(64);
    match mode {
        Engine::IoLink => {
            let file = Arc::new(AlignedFile::open(path).expect("open aligned container"));
            let mut link = IoLink::new(file, 0, CONTAINER_QUEUE_DEPTH).expect("IoLink::new");
            match op {
                Operation::Read => {
                    legacy_read_pages(&mut link, k, &pages[..warm], &mut buffers[..warm]);
                    let start = Instant::now();
                    legacy_read_pages(&mut link, k, pages, buffers);
                    let elapsed = start.elapsed();
                    drop(link);
                    elapsed
                }
                Operation::Write => {
                    legacy_write_pages(&mut link, k, &pages[..warm], &buffers[..warm]);
                    let start = Instant::now();
                    legacy_write_pages(&mut link, k, pages, buffers);
                    let elapsed = start.elapsed();
                    drop(link);
                    elapsed
                }
            }
        }
        Engine::SyncMultiBlock | Engine::Overlapped | Engine::Auto => {
            let file = match mode {
                Engine::SyncMultiBlock => {
                    OverlappedFile::open_with_engine(path, OverlappedEngine::SyncFallback)
                        .expect("open sync-fallback container")
                }
                Engine::Overlapped => {
                    OverlappedFile::open(path).expect("open overlapped container")
                }
                Engine::IoLink | Engine::Auto => unreachable!(),
            };
            match op {
                Operation::Read => {
                    multi_block_read_pages(&file, k, &pages[..warm], &mut buffers[..warm]);
                    let start = Instant::now();
                    multi_block_read_pages(&file, k, pages, buffers);
                    start.elapsed()
                }
                Operation::Write => {
                    multi_block_write_pages(&file, k, &pages[..warm], &mut buffers[..warm]);
                    let start = Instant::now();
                    multi_block_write_pages(&file, k, pages, buffers);
                    start.elapsed()
                }
            }
        }
    }
}

fn run_row(
    engine: Engine,
    path: &Path,
    page_bytes: usize,
    op: Operation,
    pages: &[u32],
    buffers: &mut [AlignedBuffer],
    reps: usize,
) -> Row {
    let mut best: Option<Duration> = None;
    for _ in 0..reps {
        let elapsed = run_engine_once(engine, path, page_bytes, op, pages, buffers);
        best = Some(match best {
            Some(prev) => prev.min(elapsed),
            None => elapsed,
        });
    }
    Row {
        page_bytes,
        op,
        engine: engine.label(),
        pages: pages.len(),
        elapsed: best.unwrap_or_default(),
    }
}

struct Cleanup {
    path: PathBuf,
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn main() {
    let mut path: Option<PathBuf> = None;
    let mut size_mib = DEFAULT_SIZE_MIB;
    let mut reps = DEFAULT_REPS;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--path" => {
                let value = args.next().expect("--path requires a file path");
                path = Some(PathBuf::from(value));
            }
            "--size-mib" => {
                let value = args.next().expect("--size-mib requires a number");
                size_mib = value.parse().expect("invalid --size-mib value");
            }
            "--reps" => {
                let value = args.next().expect("--reps requires a number");
                reps = value.parse().expect("invalid --reps value");
            }
            "--help" | "-h" => {
                println!(
                    "usage: paged_io_bench [--path <container file>] [--size-mib <MiB>] [--reps <N>]"
                );
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    let size_mib = size_mib.max(1);
    let reps = reps.max(1);
    let path = path.unwrap_or_else(|| PathBuf::from("target").join("paged_io_bench.bin"));
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).expect("create benchmark directory");
        }
    }
    let display_path = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
    let _ = std::fs::remove_file(&path);
    let _cleanup = Cleanup { path: path.clone() };

    let size_bytes = size_mib * 1024 * 1024;
    let total_blocks = (size_bytes / BLOCK_SIZE) as u64;
    let io = format!(
        "loki-io paged container bench: {size_mib} MiB container, {} blocks of {BLOCK_SIZE} B, best of {reps} rep(s)",
        total_blocks
    );
    println!("{io}");
    println!("container path: {}", display_path.display());

    // Create and prefill the container so reads hit allocated device blocks.
    {
        let file = AlignedFile::create(&path, total_blocks)
            .expect("failed to create unbuffered container file");
        let mut chunk = AlignedBuffer::new_blocks(PREFILL_CHUNK_BLOCKS);
        fill_pattern(&mut chunk, 0x1111_2222_3333_4444);
        let start = Instant::now();
        for first_block in (0..total_blocks).step_by(PREFILL_CHUNK_BLOCKS) {
            let blocks = (total_blocks - first_block).min(PREFILL_CHUNK_BLOCKS as u64) as usize;
            let write_buf = if blocks == PREFILL_CHUNK_BLOCKS {
                chunk.as_slice()
            } else {
                &chunk.as_slice()[..blocks * BLOCK_SIZE]
            };
            if blocks == PREFILL_CHUNK_BLOCKS {
                file.write_at(first_block, &chunk)
                    .expect("prefill container");
            } else {
                let mut tail = AlignedBuffer::new_blocks(blocks);
                tail.as_mut_slice().copy_from_slice(write_buf);
                file.write_at(first_block, &tail).expect("prefill tail");
            }
        }
        file.flush().expect("flush prefilled container");
        println!(
            "prefill: wrote {:.1} MiB in {:.1} ms; {}",
            size_mib as f64,
            start.elapsed().as_secs_f64() * 1000.0,
            file.describe()
        );
    }

    let auto_probe = OverlappedFile::open(&path).expect("open overlapped engine probe");
    println!(
        "engines: {} | {} | {} (observed is_native_iocp={}, supported fallback otherwise)",
        format_args!("IoLink 4 KiB blocks (qd {CONTAINER_QUEUE_DEPTH})"),
        format_args!(
            "OverlappedFile SyncFallback: {}",
            if auto_probe.is_unbuffered() {
                "unbuffered multi-block"
            } else {
                "buffered multi-block"
            }
        ),
        format_args!(
            "OverlappedFile Auto: {}",
            if auto_probe.is_native_iocp() {
                "native Windows IOCP multi-block"
            } else {
                "synchronous multi-block fallback"
            }
        ),
        auto_probe.is_native_iocp()
    );
    println!(
        "Auto policy: 4 KiB pages -> IoLink; 16/64 KiB pages -> OverlappedFile (IOCP or synchronous fallback)"
    );
    drop(auto_probe);
    println!();

    print_header();
    for page_bytes in PAGE_SIZES {
        let k = page_bytes / BLOCK_SIZE;
        let pages = size_bytes / page_bytes;
        let sequence = shuffled_pages(pages, 0xA5A5_0000_0000_0000 ^ page_bytes as u64);
        let mut buffers: Vec<AlignedBuffer> = (0..pages)
            .map(|i| {
                let mut buf = AlignedBuffer::new_blocks(k);
                fill_pattern(&mut buf, 0xB000_0000 + i as u64);
                buf
            })
            .collect();
        for op in [Operation::Read, Operation::Write] {
            for engine in [
                Engine::IoLink,
                Engine::Auto,
                Engine::SyncMultiBlock,
                Engine::Overlapped,
            ] {
                let row = run_row(engine, &path, page_bytes, op, &sequence, &mut buffers, reps);
                print_row(&row);
            }
        }
        println!();
    }
}
