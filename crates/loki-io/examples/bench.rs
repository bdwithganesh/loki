//! Release-mode benchmark for the `loki-io` block engine.
//!
//! Run from the workspace root:
//!
//! ```text
//! cargo run --release -p loki-io --example bench
//! cargo run --release -p loki-io --example bench -- --path E:\tmp\io_bench.bin --workers 16
//! ```
//!
//! It creates a 64 MiB `AlignedFile` container (unbuffered positional I/O on
//! Windows) plus a 64 MiB normally-buffered `std::fs::File` for comparison,
//! runs random 4 KiB and sequential 4 KiB-request workloads at several queue
//! depths, a `MemoryBlocks` pipeline-overhead ceiling, prints a table and
//! deletes the temporary files. Both files live in the same directory (default
//! `target/io_bench.bin`), so point `--path` at a local NVMe volume for
//! meaningful numbers.
//!
//! Notes on interpretation:
//! * Unbuffered reads/writes bypass the OS page cache, so they hit the device
//!   (and its own controller cache) every time. Numbers vary with drive state,
//!   other background I/O and thermal/GC state; run a few times.
//! * The buffered `std::fs::File` rows are single-threaded and measured with a
//!   warm page cache (read rows) or absorbed by the page cache (write rows, no
//!   `fsync`), so they measure the OS cache fast path, not device throughput.
//! * Each engine round-trip is wave-synchronous (`submit_batch` /
//!   `finish_batch`): waves of at most `max(depth - 1, 1)` requests, with
//!   `min(wave_slots, 32)` worker threads by default (override with
//!   `--workers N`). `us/op` is the average wall time per request including
//!   that wave barrier and host overhead.
//! * The container file is prefilled with 64 MiB of real unbuffered writes
//!   before any read is timed, so reads hit the device instead of NTFS's fast
//!   zero-fill path for unwritten regions below the valid-data length.
//! * `ops/s` counts block requests (4 KiB) for engine and random rows; the
//!   buffered sequential rows count 64 KiB chunk operations, so compare those
//!   by `MiB/s`.

use std::fs::{File, OpenOptions};
#[cfg(not(any(windows, unix)))]
use std::io::Read;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use loki_io::{
    finish_batch, submit_batch, wave_slots_for, AlignedBuffer, AlignedFile, BlockBackend, IoBatch,
    IoLink, IoStatus, MemoryBlocks, Operation, BLOCK_SIZE, DEFAULT_MAX_WORKERS,
};

/// Container size: 16 384 blocks = 64 MiB.
const FILE_BLOCKS: usize = 16_384;
/// Random workload size: 32 768 requests = 128 MiB of 4 KiB transfers.
const RANDOM_REQUESTS: usize = 32_768;
/// Sequential workload size: 32 768 requests = 128 MiB (two passes over the file).
const SEQ_REQUESTS: usize = 32_768;
/// Chunk size for the single-threaded buffered-file baseline.
const BUFFERED_CHUNK: usize = 64 * 1024;
/// Warm-up requests (not timed) per engine configuration.
const WARMUP_REQUESTS: usize = 1024;
/// Queue depths benchmarked on the file backend.
const DEPTHS: [usize; 4] = [1, 16, 64, 256];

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

struct Row {
    workload: String,
    config: String,
    depth: String,
    workers: usize,
    ops: u64,
    bytes: u64,
    elapsed: Duration,
}

impl Row {
    fn new(
        workload: impl Into<String>,
        config: impl Into<String>,
        depth: impl Into<String>,
        workers: usize,
        ops: u64,
        bytes: u64,
        elapsed: Duration,
    ) -> Self {
        Self {
            workload: workload.into(),
            config: config.into(),
            depth: depth.into(),
            workers,
            ops,
            bytes,
            elapsed,
        }
    }
}

fn print_header() {
    println!(
        "{:<48} {:<22} {:>5} {:>4} {:>9} {:>10} {:>10} {:>8} {:>8}",
        "workload",
        "backend/config",
        "depth",
        "wrk",
        "ops",
        "elapsed_ms",
        "ops/s",
        "MiB/s",
        "us/op"
    );
    println!("{}", "-".repeat(131));
}

fn print_row(row: &Row) {
    let secs = row.elapsed.as_secs_f64().max(1e-9);
    let ops_s = row.ops as f64 / secs;
    let mib_s = row.bytes as f64 / (1024.0 * 1024.0) / secs;
    let us_per_op = secs * 1e6 / row.ops as f64;
    println!(
        "{:<48} {:<22} {:>5} {:>4} {:>9} {:>10.1} {:>10.0} {:>8.1} {:>8.2}",
        row.workload,
        row.config,
        row.depth,
        row.workers,
        row.ops,
        secs * 1000.0,
        ops_s,
        mib_s,
        us_per_op
    );
}

fn fill_write_buffer(buf: &mut AlignedBuffer, seed: u64) {
    let mut state = seed | 1;
    for chunk in buf.as_mut_slice().chunks_exact_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        chunk.copy_from_slice(&state.to_le_bytes());
    }
}

/// Drives `sequence` through one link + batch in wave-synchronous
/// submit/finish rounds, reusing the same batch and buffers throughout.
fn drive(link: &mut IoLink, batch: &mut IoBatch, op: Operation, sequence: &[u64]) {
    let capacity = batch.capacity();
    let mut done = 0usize;
    while done < sequence.len() {
        let n = (sequence.len() - done).min(capacity);
        for (i, &block) in sequence[done..done + n].iter().enumerate() {
            batch.items_mut()[i].block = block;
        }
        batch.set_count(n as u32);
        submit_batch(link, batch, op).expect("submit_batch failed");
        finish_batch(link, batch, op).expect("finish_batch failed");
        for (i, status) in batch.results()[..n].iter().enumerate() {
            assert_eq!(
                status,
                &IoStatus::Success,
                "request {} (block {}) failed: {status}",
                done + i,
                sequence[done + i]
            );
        }
        done += n;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_engine(
    workload: &str,
    config: &str,
    backend: Arc<dyn BlockBackend>,
    sequence: &[u64],
    op: Operation,
    depth: usize,
    workers_override: Option<usize>,
    warmup: usize,
) -> Row {
    let mut link = match workers_override {
        Some(max_workers) => IoLink::with_workers(backend, 0, depth, max_workers),
        None => IoLink::new(backend, 0, depth),
    }
    .expect("failed to create IoLink");
    let workers = link.worker_count();
    let wave_slots = link.wave_slots();
    debug_assert_eq!(wave_slots, wave_slots_for(depth));

    // One batch capacity = 8 waves; buffers are allocated once and reused.
    let capacity = (wave_slots * 8).clamp(1, sequence.len().max(1));
    let mut batch = IoBatch::new(capacity);
    for i in 0..capacity {
        let mut buf = AlignedBuffer::new_blocks(1);
        if op == Operation::Write {
            fill_write_buffer(&mut buf, 0xB000_0000 + i as u64);
        }
        batch.set_request(i, 0, buf);
    }

    let warmup = warmup.min(sequence.len());
    if warmup > 0 {
        drive(&mut link, &mut batch, op, &sequence[..warmup]);
    }

    let start = Instant::now();
    drive(&mut link, &mut batch, op, sequence);
    let elapsed = start.elapsed();

    Row::new(
        workload,
        config,
        depth.to_string(),
        workers,
        sequence.len() as u64,
        sequence.len() as u64 * BLOCK_SIZE as u64,
        elapsed,
    )
    // `link` and `batch` are dropped here (workers joined).
}

// ---------------------------------------------------------------------------
// Buffered std::fs::File baseline (single-threaded, positional)
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn pread(f: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let n = f.seek_read(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        done += n;
    }
    Ok(())
}

#[cfg(windows)]
fn pwrite(f: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let n = f.seek_write(&buf[done..], offset + done as u64)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        done += n;
    }
    Ok(())
}

#[cfg(unix)]
fn pread(f: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let n = f.read_at(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        done += n;
    }
    Ok(())
}

#[cfg(unix)]
fn pwrite(f: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let n = f.write_at(&buf[done..], offset + done as u64)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        done += n;
    }
    Ok(())
}

#[cfg(not(any(windows, unix)))]
fn pread(f: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut f = f.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

#[cfg(not(any(windows, unix)))]
fn pwrite(f: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut f = f.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(buf)
}

fn buffered_baseline(path: &Path, random_blocks: &[u64]) -> Vec<Row> {
    let total_bytes = FILE_BLOCKS as u64 * BLOCK_SIZE as u64;
    {
        let mut file = File::create(path).expect("create buffered baseline file");
        let chunk = vec![0x5Au8; BUFFERED_CHUNK];
        let mut written = 0u64;
        while written < total_bytes {
            file.write_all(&chunk).expect("write buffered baseline");
            written += chunk.len() as u64;
        }
        file.sync_all().expect("sync buffered baseline");
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("open buffered baseline");

    // Warm the OS page cache with a full sequential pass.
    {
        let mut buf = vec![0u8; BUFFERED_CHUNK];
        let mut offset = 0u64;
        while offset < total_bytes {
            pread(&file, &mut buf, offset).expect("warm buffered baseline");
            offset += BUFFERED_CHUNK as u64;
        }
    }

    let mut rows = Vec::new();
    let config = "std::fs::File (buffered)";

    // Random 4 KiB read, cache warm.
    {
        let mut buf = vec![0u8; BLOCK_SIZE];
        let start = Instant::now();
        for &block in random_blocks {
            pread(&file, &mut buf, block * BLOCK_SIZE as u64).expect("buffered random read");
        }
        let elapsed = start.elapsed();
        rows.push(Row::new(
            "buffered random 4 KiB read (cache warm)",
            config,
            "-",
            1,
            random_blocks.len() as u64,
            random_blocks.len() as u64 * BLOCK_SIZE as u64,
            elapsed,
        ));
    }

    // Sequential 64 KiB chunk read, cache warm (two passes).
    {
        let passes = 2u64;
        let chunks = total_bytes / BUFFERED_CHUNK as u64 * passes;
        let mut buf = vec![0u8; BUFFERED_CHUNK];
        let start = Instant::now();
        for _ in 0..passes {
            let mut offset = 0u64;
            while offset < total_bytes {
                pread(&file, &mut buf, offset).expect("buffered sequential read");
                offset += BUFFERED_CHUNK as u64;
            }
        }
        rows.push(Row::new(
            "buffered sequential 64 KiB read (cache warm)",
            config,
            "-",
            1,
            chunks,
            chunks * BUFFERED_CHUNK as u64,
            start.elapsed(),
        ));
    }

    // Random 4 KiB write, page cache only (no fsync).
    {
        let buf = vec![0xA5u8; BLOCK_SIZE];
        let start = Instant::now();
        for &block in random_blocks {
            pwrite(&file, &buf, block * BLOCK_SIZE as u64).expect("buffered random write");
        }
        let elapsed = start.elapsed();
        rows.push(Row::new(
            "buffered random 4 KiB write (cache, no fsync)",
            config,
            "-",
            1,
            random_blocks.len() as u64,
            random_blocks.len() as u64 * BLOCK_SIZE as u64,
            elapsed,
        ));
    }

    // Sequential 64 KiB chunk write, page cache only (no fsync), two passes.
    {
        let passes = 2u64;
        let chunks = total_bytes / BUFFERED_CHUNK as u64 * passes;
        let buf = vec![0x3Cu8; BUFFERED_CHUNK];
        let start = Instant::now();
        for _ in 0..passes {
            let mut offset = 0u64;
            while offset < total_bytes {
                pwrite(&file, &buf, offset).expect("buffered sequential write");
                offset += BUFFERED_CHUNK as u64;
            }
        }
        rows.push(Row::new(
            "buffered sequential 64 KiB write (cache, no fsync)",
            config,
            "-",
            1,
            chunks,
            chunks * BUFFERED_CHUNK as u64,
            start.elapsed(),
        ));
    }

    rows
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

struct Cleanup {
    paths: Vec<PathBuf>,
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        for path in &self.paths {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn main() {
    let mut path: Option<PathBuf> = None;
    let mut workers_override: Option<usize> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--path" => {
                let value = args.next().expect("--path requires a file path");
                path = Some(PathBuf::from(value));
            }
            "--workers" => {
                let value = args.next().expect("--workers requires a number");
                let parsed: usize = value.parse().expect("invalid --workers value");
                workers_override = Some(parsed);
            }
            "--help" | "-h" => {
                println!("usage: bench [--path <container file>] [--workers <max worker threads>]");
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let path = path.unwrap_or_else(|| PathBuf::from("target").join("io_bench.bin"));
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).expect("create benchmark directory");
        }
    }
    let display_path = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
    let buffered_path = path.with_extension("buffered.bin");
    let _ = std::fs::remove_file(&path);
    let _cleanup = Cleanup {
        paths: vec![path.clone(), buffered_path.clone()],
    };

    println!(
        "loki-io bench: block = {BLOCK_SIZE} B, random requests = {RANDOM_REQUESTS}, sequential requests = {SEQ_REQUESTS} ({:.1} MiB)",
        SEQ_REQUESTS as f64 * BLOCK_SIZE as f64 / (1024.0 * 1024.0)
    );
    println!("container path: {}", display_path.display());
    if let Ok(toolchain) = std::env::var("RUSTUP_TOOLCHAIN") {
        println!("toolchain: {toolchain}");
    }
    println!(
        "worker override: {}",
        match workers_override {
            Some(w) => format!("{w} (clamped to wave slots)"),
            None => format!("none (IoLink::new -> min(wave_slots, {DEFAULT_MAX_WORKERS}))"),
        }
    );
    println!();

    let file = Arc::new(AlignedFile::create(&path, FILE_BLOCKS as u64).expect(
        "failed to create unbuffered container file (NO_BUFFERING may be rejected on this path/FS)",
    ));
    println!(
        "container: {} blocks, {:.1} MiB, {}",
        file.block_count(),
        file.byte_len() as f64 / (1024.0 * 1024.0),
        file.describe()
    );

    let buffer: AlignedBuffer = {
        let mut b = AlignedBuffer::new_blocks(1);
        fill_write_buffer(&mut b, 0x1111_2222_3333_4444);
        b
    };
    let prefill_start = Instant::now();
    for block in 0..FILE_BLOCKS as u64 {
        file.write_at(block, &buffer).expect("prefill container");
    }
    file.flush().expect("flush prefilled container");
    println!(
        "prefill: wrote {:.1} MiB of real data with unbuffered writes in {:.1} ms ({:.1} MiB/s)",
        file.byte_len() as f64 / (1024.0 * 1024.0),
        prefill_start.elapsed().as_secs_f64() * 1000.0,
        (file.byte_len() as f64 / (1024.0 * 1024.0)) / prefill_start.elapsed().as_secs_f64()
    );
    println!();
    let mut rng = XorShift64::new(0x5EED_1234_ABCD_0001);
    let random_blocks: Vec<u64> = (0..RANDOM_REQUESTS)
        .map(|_| rng.below(FILE_BLOCKS as u64))
        .collect();
    let sequential_blocks: Vec<u64> = (0..SEQ_REQUESTS)
        .map(|i| (i % FILE_BLOCKS) as u64)
        .collect();

    let mut rows: Vec<Row> = Vec::new();

    // ---- Unbuffered AlignedFile through the two-stage engine ----
    for depth in DEPTHS {
        rows.push(run_engine(
            "unbuffered random 4 KiB read",
            "AlignedFile",
            file.clone(),
            &random_blocks,
            Operation::Read,
            depth,
            workers_override,
            WARMUP_REQUESTS,
        ));
    }
    for depth in DEPTHS {
        rows.push(run_engine(
            "unbuffered sequential 4 KiB read (128 MiB)",
            "AlignedFile",
            file.clone(),
            &sequential_blocks,
            Operation::Read,
            depth,
            workers_override,
            WARMUP_REQUESTS,
        ));
    }
    for depth in DEPTHS {
        rows.push(run_engine(
            "unbuffered random 4 KiB write",
            "AlignedFile",
            file.clone(),
            &random_blocks,
            Operation::Write,
            depth,
            workers_override,
            WARMUP_REQUESTS,
        ));
    }
    for depth in DEPTHS {
        rows.push(run_engine(
            "unbuffered sequential 4 KiB write (128 MiB)",
            "AlignedFile",
            file.clone(),
            &sequential_blocks,
            Operation::Write,
            depth,
            workers_override,
            WARMUP_REQUESTS,
        ));
    }

    // ---- Buffered std::fs::File single-thread baseline ----
    rows.extend(buffered_baseline(&buffered_path, &random_blocks));

    // ---- MemoryBlocks: engine/pipeline overhead ceiling (no disk I/O) ----
    let memory = Arc::new(MemoryBlocks::new(FILE_BLOCKS as u64));
    rows.push(run_engine(
        "memory random 4 KiB read (pipeline ceiling)",
        "MemoryBlocks",
        memory.clone(),
        &random_blocks,
        Operation::Read,
        64,
        workers_override,
        WARMUP_REQUESTS,
    ));
    rows.push(run_engine(
        "memory random 4 KiB write (pipeline ceiling)",
        "MemoryBlocks",
        memory,
        &random_blocks,
        Operation::Write,
        64,
        workers_override,
        WARMUP_REQUESTS,
    ));

    print_header();
    for row in &rows {
        print_row(row);
    }
    println!();

    // Release the container handle before the cleanup guard removes the file.
    drop(file);
    println!(
        "done; temporary benchmark files removed on exit ({})",
        display_path.display()
    );
}
