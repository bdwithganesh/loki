//! Release-mode benchmark comparing the synchronous worker-pool engine
//! (`AlignedFile` + `IoLink`) with the Windows overlapped/IOCP engine
//! (`OverlappedFile` + `OverlappedLink`) at the same queue depths.
//!
//! Run from the workspace root:
//!
//! ```text
//! cargo run --release -p loki-io --example iocp_bench
//! cargo run --release -p loki-io --example iocp_bench -- --path C:\tmp\iocp.bin --workers 32
//! cargo run --release -p loki-io --example iocp_bench -- --path E:\tmp\iocp.bin --requests 16384
//! ```
//!
//! Both engines drive identical [`IoBatch`] waves (`submit` stage 1 returns
//! while the first wave is in flight; `finish` drains all waves) over the same
//! 64 MiB unbuffered container with 4 KiB random and sequential reads/writes
//! at queue depths 1/16/64/128/256. The `cpu_ms` and `cpu%` columns are the
//! process CPU time (user + kernel, all threads, measured with
//! `GetProcessTimes` on Windows) consumed during the timed phase; `cpu%` is
//! CPU time divided by wall time. Point `--path` at a local NVMe volume (for
//! example a file under `%TEMP%` on `C:` or a scratch directory on `E:`);
//! unbuffered I/O bypasses the OS cache so every request hits the device.
//! Temporary files are removed on exit.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use loki_io::{
    finish_batch, finish_overlapped_batch, submit_batch, submit_overlapped_batch, AlignedBuffer,
    AlignedFile, BlockBackend, IoBatch, IoLink, IoStatus, Operation, OverlappedFile,
    OverlappedLink, BLOCK_SIZE, DEFAULT_MAX_WORKERS,
};

const FILE_BLOCKS: usize = 16_384; // 64 MiB
const DEFAULT_REQUESTS: usize = 32_768; // 128 MiB of 4 KiB transfers
const WARMUP_REQUESTS: usize = 1024;
const DEPTHS: [usize; 5] = [1, 16, 64, 128, 256];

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
    engine: String,
    depth: usize,
    workers: usize,
    ops: u64,
    bytes: u64,
    elapsed: Duration,
    cpu: Option<Duration>,
}

fn print_header() {
    println!(
        "{:<44} {:<20} {:>5} {:>4} {:>9} {:>10} {:>10} {:>8} {:>8} {:>8} {:>7}",
        "workload",
        "engine",
        "depth",
        "wrk",
        "ops",
        "elapsed_ms",
        "ops/s",
        "MiB/s",
        "us/op",
        "cpu_ms",
        "cpu%"
    );
    println!("{}", "-".repeat(143));
}

fn print_row(row: &Row) {
    let secs = row.elapsed.as_secs_f64().max(1e-9);
    let ops_s = row.ops as f64 / secs;
    let mib_s = row.bytes as f64 / (1024.0 * 1024.0) / secs;
    let us_per_op = secs * 1e6 / row.ops as f64;
    let wall_ms = secs * 1000.0;
    let (cpu_ms, cpu_pct) = match row.cpu {
        Some(cpu) => {
            let ms = cpu.as_secs_f64() * 1000.0;
            (
                format!("{ms:8.1}"),
                format!("{:6.0}%", ms / wall_ms * 100.0),
            )
        }
        None => ("       -".to_string(), "      -".to_string()),
    };
    println!(
        "{:<44} {:<20} {:>5} {:>4} {:>9} {:>10.1} {:>10.0} {:>8.1} {:>8.2} {:>8} {:>7}",
        row.workload,
        row.engine,
        row.depth,
        row.workers,
        row.ops,
        wall_ms,
        ops_s,
        mib_s,
        us_per_op,
        cpu_ms,
        cpu_pct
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

// ---------------------------------------------------------------------------
// Process CPU time (Windows: GetProcessTimes; other platforms: unavailable)
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn process_cpu_time() -> Option<Duration> {
    use std::ffi::c_void;

    #[repr(C)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessTimes(
            process: *mut c_void,
            creation_time: *mut FileTime,
            exit_time: *mut FileTime,
            kernel_time: *mut FileTime,
            user_time: *mut FileTime,
        ) -> i32;
    }

    fn ticks(ft: &FileTime) -> u64 {
        (u64::from(ft.high) << 32) | u64::from(ft.low)
    }

    let mut creation = FileTime { low: 0, high: 0 };
    let mut exit = FileTime { low: 0, high: 0 };
    let mut kernel = FileTime { low: 0, high: 0 };
    let mut user = FileTime { low: 0, high: 0 };
    // SAFETY: GetCurrentProcess returns a pseudo-handle; all out-pointers are
    // valid stack FileTime structs. FILETIME counts 100 ns intervals.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut creation,
            &mut exit,
            &mut kernel,
            &mut user,
        )
    };
    if ok == 0 {
        None
    } else {
        let total_100ns = ticks(&kernel).saturating_add(ticks(&user));
        Some(Duration::from_nanos(total_100ns.saturating_mul(100)))
    }
}

#[cfg(not(windows))]
fn process_cpu_time() -> Option<Duration> {
    None
}

// ---------------------------------------------------------------------------
// Wave drivers
// ---------------------------------------------------------------------------

fn drive_threads(link: &mut IoLink, batch: &mut IoBatch, op: Operation, sequence: &[u64]) {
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
                "threads request {} (block {}) failed: {status}",
                done + i,
                sequence[done + i]
            );
        }
        done += n;
    }
}

fn drive_iocp(link: &mut OverlappedLink, batch: &mut IoBatch, op: Operation, sequence: &[u64]) {
    let capacity = batch.capacity();
    let mut done = 0usize;
    while done < sequence.len() {
        let n = (sequence.len() - done).min(capacity);
        for (i, &block) in sequence[done..done + n].iter().enumerate() {
            batch.items_mut()[i].block = block;
        }
        batch.set_count(n as u32);
        submit_overlapped_batch(link, batch, op).expect("submit_overlapped_batch failed");
        finish_overlapped_batch(link, batch, op).expect("finish_overlapped_batch failed");
        for (i, status) in batch.results()[..n].iter().enumerate() {
            assert_eq!(
                status,
                &IoStatus::Success,
                "iocp request {} (block {}) failed: {status}",
                done + i,
                sequence[done + i]
            );
        }
        done += n;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_threads(
    workload: &str,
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
        drive_threads(&mut link, &mut batch, op, &sequence[..warmup]);
    }
    let cpu0 = process_cpu_time();
    let start = Instant::now();
    drive_threads(&mut link, &mut batch, op, sequence);
    let elapsed = start.elapsed();
    let cpu = match (cpu0, process_cpu_time()) {
        (Some(a), Some(b)) => Some(b.saturating_sub(a)),
        _ => None,
    };
    Row {
        workload: workload.to_string(),
        engine: format!("IoLink({workers}w)"),
        depth,
        workers,
        ops: sequence.len() as u64,
        bytes: sequence.len() as u64 * BLOCK_SIZE as u64,
        elapsed,
        cpu,
    }
}

fn run_iocp(
    workload: &str,
    file: Arc<OverlappedFile>,
    sequence: &[u64],
    op: Operation,
    depth: usize,
    warmup: usize,
) -> Row {
    let mut link = OverlappedLink::new(file, 0, depth).expect("failed to create OverlappedLink");
    let wave_slots = link.wave_slots();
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
        drive_iocp(&mut link, &mut batch, op, &sequence[..warmup]);
    }
    let cpu0 = process_cpu_time();
    let start = Instant::now();
    drive_iocp(&mut link, &mut batch, op, sequence);
    let elapsed = start.elapsed();
    let cpu = match (cpu0, process_cpu_time()) {
        (Some(a), Some(b)) => Some(b.saturating_sub(a)),
        _ => None,
    };
    Row {
        workload: workload.to_string(),
        engine: "OverlappedLink".to_string(),
        depth,
        workers: 0,
        ops: sequence.len() as u64,
        bytes: sequence.len() as u64 * BLOCK_SIZE as u64,
        elapsed,
        cpu,
    }
}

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
    let mut requests = DEFAULT_REQUESTS;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--path" => {
                let value = args.next().expect("--path requires a file path");
                path = Some(PathBuf::from(value));
            }
            "--workers" => {
                let value = args.next().expect("--workers requires a number");
                workers_override = Some(value.parse().expect("invalid --workers value"));
            }
            "--requests" => {
                let value = args.next().expect("--requests requires a number");
                requests = value.parse().expect("invalid --requests value");
            }
            "--help" | "-h" => {
                println!(
                    "usage: iocp_bench [--path <container file>] [--workers <IoLink max workers>] [--requests <ops per row>]"
                );
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    let requests = requests.max(1);

    let path = path.unwrap_or_else(|| PathBuf::from("target").join("iocp_bench.bin"));
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).expect("create benchmark directory");
        }
    }
    let display_path = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
    let _ = std::fs::remove_file(&path);
    let _cleanup = Cleanup {
        paths: vec![path.clone()],
    };

    println!(
        "loki-io IOCP vs thread-pool bench: block = {BLOCK_SIZE} B, {} request(s) per row ({:.1} MiB), container {:.1} MiB",
        requests,
        requests as f64 * BLOCK_SIZE as f64 / (1024.0 * 1024.0),
        FILE_BLOCKS as f64 * BLOCK_SIZE as f64 / (1024.0 * 1024.0)
    );
    println!("container path: {}", display_path.display());
    println!(
        "IoLink worker override: {}",
        match workers_override {
            Some(w) => format!("{w} (clamped to wave slots)"),
            None => format!("none (IoLink::new -> min(wave_slots, {DEFAULT_MAX_WORKERS}))"),
        }
    );

    // Create and prefill with multi-block unbuffered writes.
    {
        let file = AlignedFile::create(&path, FILE_BLOCKS as u64).expect(
            "failed to create unbuffered container file (NO_BUFFERING may be rejected on this path/FS)",
        );
        let mut buf = AlignedBuffer::new_blocks(64);
        fill_write_buffer(&mut buf, 0x1111_2222_3333_4444);
        let prefill_start = Instant::now();
        for chunk in (0..FILE_BLOCKS as u64).step_by(64) {
            file.write_at(chunk, &buf).expect("prefill container");
        }
        file.flush().expect("flush prefilled container");
        println!(
            "prefill: wrote {:.1} MiB in {:.1} ms; {}",
            file.byte_len() as f64 / (1024.0 * 1024.0),
            prefill_start.elapsed().as_secs_f64() * 1000.0,
            file.describe()
        );
    }
    let sync_file = Arc::new(AlignedFile::open(&path).expect("reopen sync container"));
    let ov_file = Arc::new(OverlappedFile::open(&path).expect("open overlapped container"));
    println!(
        "engines: IoLink over {} | OverlappedLink over {}",
        sync_file.describe(),
        ov_file.describe()
    );
    assert_eq!(
        ov_file.is_native_iocp(),
        cfg!(windows),
        "expected native IOCP on Windows (or synchronous fallback elsewhere)"
    );
    println!();

    let mut rng = XorShift64::new(0x5EED_1234_ABCD_0001);
    let random_blocks: Vec<u64> = (0..requests)
        .map(|_| rng.below(FILE_BLOCKS as u64))
        .collect();
    let sequential_blocks: Vec<u64> = (0..requests).map(|i| (i % FILE_BLOCKS) as u64).collect();

    let workloads: [(&str, &[u64], Operation); 4] = [
        (
            "unbuffered random 4 KiB read",
            &random_blocks,
            Operation::Read,
        ),
        (
            "unbuffered sequential 4 KiB read",
            &sequential_blocks,
            Operation::Read,
        ),
        (
            "unbuffered random 4 KiB write",
            &random_blocks,
            Operation::Write,
        ),
        (
            "unbuffered sequential 4 KiB write",
            &sequential_blocks,
            Operation::Write,
        ),
    ];

    let mut rows: Vec<Row> = Vec::new();
    for (workload, sequence, op) in workloads {
        for depth in DEPTHS {
            rows.push(run_threads(
                workload,
                sync_file.clone(),
                sequence,
                op,
                depth,
                workers_override,
                WARMUP_REQUESTS,
            ));
        }
        for depth in DEPTHS {
            rows.push(run_iocp(
                workload,
                ov_file.clone(),
                sequence,
                op,
                depth,
                WARMUP_REQUESTS,
            ));
        }
    }

    print_header();
    for row in &rows {
        print_row(row);
    }
    println!();
    if cfg!(windows) {
        println!(
            "notes: cpu_ms/cpu% are process CPU time (user+kernel, all threads) from GetProcessTimes during the timed phase; \
             OverlappedLink spawns no worker threads (wrk=0). C: is the system volume; treat a few percent as noise."
        );
    } else {
        println!("notes: cpu time is only collected on Windows; OverlappedLink uses the synchronous fallback here.");
    }

    drop(sync_file);
    drop(ov_file);
    println!(
        "done; temporary benchmark file removed on exit ({})",
        display_path.display()
    );
}
