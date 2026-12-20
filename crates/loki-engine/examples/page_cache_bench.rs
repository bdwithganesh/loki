//! Benchmarks for the GPU page cache: staging-ring upload throughput and the overlap between
//! host page fetches and GPU page copies/compute.
//!
//! Run with:
//!
//! ```text
//! cargo run --release -p loki-engine --example page_cache_bench
//! ```
//!
//! Optional environment overrides (integers):
//! `PAGE_BENCH_PAGES`, `PAGE_BENCH_PAGE_BYTES`, `PAGE_BENCH_POOL_SLOTS`, `PAGE_BENCH_STAGING`,
//! `PAGE_BENCH_CHUNK`, `PAGE_BENCH_ROUNDS` (compute rounds/word), `PAGE_BENCH_FETCH_ROUNDS`
//! (fetcher extra rounds/word, synthetic host I/O work), `PAGE_BENCH_PREFETCH_DEPTH`,
//! `PAGE_BENCH_DISK_ROUNDS` (compute rounds/word for the `loki-io` block-file section).
//!
//! The first two sections use synthetic CPU/GPU integer-mixing kernels (see `page_cache.rs`) and
//! verify that serial, overlapped, and prefetch-overlapped runs produce bit-identical outputs.
//! The last section wires real `loki-io` containers through `BlockFileFetcher` (direct multi-block
//! `read_at` per page), `BlockWaveFetcher` (`IoLink`/`IoBatch` two-stage single-block waves) and
//! `OverlappedPageFetcher` (one multi-block overlapped IOCP read per page, windowed) for 4 KiB,
//! 16 KiB and 64 KiB pages, and compares them with the memory fetcher through the same prefetch
//! pipeline. `OverlappedPageFetcher` numbers include the aligned-buffer-to-`dst` copy.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use loki_engine::gpu_headless::{self, HeadlessGpu};
use loki_engine::page_cache::{
    expected_transform_words, fill_synthetic_page, BlockFileFetcher, BlockWaveFetcher, GpuPagePool,
    MemoryPageFetcher, OverlappedPageFetcher, PageFetcher, PagePipeline, PipelineConfig,
    PipelineOutcome,
};
use loki_io::{AlignedBuffer, AlignedFile, BlockBackend, OverlappedFile, BLOCK_SIZE};

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<T>().ok())
        .unwrap_or(default)
}

fn fnv1a_words(words: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &word in words {
        for byte in word.to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Serial,
    Overlapped,
    Prefetch,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::Serial => "serial",
            Mode::Overlapped => "overlapped",
            Mode::Prefetch => "overlapped+prefetch",
        }
    }
}

fn run_with_fetcher(
    pipeline: &mut PagePipeline,
    gpu: &HeadlessGpu,
    keys: &[u32],
    fetcher: &mut dyn PageFetcher,
    mode: Mode,
    prefetch_depth: usize,
) -> Result<PipelineOutcome, loki_engine::page_cache::PageCacheError> {
    match mode {
        Mode::Serial => pipeline.serial(&gpu.device, &gpu.queue, keys, fetcher),
        Mode::Overlapped => pipeline.overlapped(&gpu.device, &gpu.queue, keys, fetcher),
        Mode::Prefetch => {
            pipeline.overlapped_prefetch(&gpu.device, &gpu.queue, keys, fetcher, prefetch_depth)
        }
    }
}

fn run_once(
    pipeline: &mut PagePipeline,
    gpu: &HeadlessGpu,
    keys: &[u32],
    mode: Mode,
    fetch_rounds: u32,
    prefetch_depth: usize,
) -> PipelineOutcome {
    let mut fetcher = MemoryPageFetcher::new(fetch_rounds);
    run_with_fetcher(pipeline, gpu, keys, &mut fetcher, mode, prefetch_depth)
        .expect("pipeline run failed")
}

/// Run `run` `reps` times, assert identical outputs, and return the fastest outcome.
fn best_outcome(reps: usize, mut run: impl FnMut() -> PipelineOutcome) -> PipelineOutcome {
    let mut best: Option<PipelineOutcome> = None;
    for _ in 0..reps {
        let outcome = run();
        if let Some(prev) = &best {
            assert_eq!(
                prev.outputs, outcome.outputs,
                "non-deterministic outputs across repetitions"
            );
            if outcome.elapsed < prev.elapsed {
                best = Some(outcome);
            }
        } else {
            best = Some(outcome);
        }
    }
    best.unwrap()
}

/// RAII temporary directory for the benchmark's `loki-io` container file.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "loki_page_cache_bench_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Write `pages` pages of `page_bytes` bytes into a fresh `loki-io` container: page `key` holds
/// `fill_synthetic_page(key, dst, 0)`, the same bytes `MemoryPageFetcher::new(0)` produces, so
/// every fetcher has the same expected transform output.
fn create_bench_container(path: &Path, pages: u32, page_bytes: usize) {
    assert_eq!(page_bytes % BLOCK_SIZE, 0);
    let blocks_per_page = page_bytes / BLOCK_SIZE;
    let file = AlignedFile::create(path, u64::from(pages) * blocks_per_page as u64).unwrap();
    let mut buf = AlignedBuffer::new_blocks(blocks_per_page);
    for key in 0..pages {
        fill_synthetic_page(key, buf.as_mut_slice(), 0);
        file.write_at(u64::from(key) * blocks_per_page as u64, &buf)
            .unwrap();
    }
    file.flush().unwrap();
}

/// Expected transform outputs for `keys` when each page holds `fill_synthetic_page(key, _, 0)`.
fn expected_for_keys(keys: &[u32], page_bytes: usize, compute_rounds: u32) -> Vec<u32> {
    let mut page = vec![0u8; page_bytes];
    let mut out = Vec::with_capacity(keys.len() * page_bytes / 4);
    for &key in keys {
        fill_synthetic_page(key, &mut page, 0);
        out.extend(expected_transform_words(&page, compute_rounds));
    }
    out
}

/// Run `mode` `reps` times on `pipeline`, returning the fastest outcome and checking that every
/// repetition produces identical outputs.
fn best_run(
    pipeline: &mut PagePipeline,
    gpu: &HeadlessGpu,
    keys: &[u32],
    mode: Mode,
    fetch_rounds: u32,
    prefetch_depth: usize,
    reps: usize,
) -> PipelineOutcome {
    let mut best: Option<PipelineOutcome> = None;
    for _ in 0..reps {
        let outcome = run_once(pipeline, gpu, keys, mode, fetch_rounds, prefetch_depth);
        if let Some(prev) = &best {
            assert_eq!(
                prev.outputs, outcome.outputs,
                "non-deterministic outputs for {mode:?}"
            );
            if outcome.elapsed < prev.elapsed {
                best = Some(outcome);
            }
        } else {
            best = Some(outcome);
        }
    }
    best.unwrap()
}

/// Raise the GPU out of its idle power state before timing anything: an idle RTX 4080 starts at
/// ~210 MHz and boosts over the first ~100-300 ms of work, which otherwise skews the first
/// benchmark rows by 2-3x.
fn warm_up_gpu(gpu: &HeadlessGpu) {
    let page_bytes = 4096usize;
    let mut pool = GpuPagePool::new(&gpu.device, 64, page_bytes, 16).unwrap();
    let page = vec![0x5Au8; page_bytes];
    let uploads: Vec<(u32, &[u8])> = (0..16u32).map(|slot| (slot, page.as_slice())).collect();
    let start = Instant::now();
    let mut iter = 0u32;
    while start.elapsed().as_millis() < 300 || iter < 8 {
        pool.upload_pages_batch(&gpu.device, &gpu.queue, &uploads)
            .unwrap();
        pool.wait_idle(&gpu.device);
        let _ = pool
            .download_page(&gpu.device, &gpu.queue, iter % 64)
            .unwrap();
        iter += 1;
        if iter > 100_000 {
            break;
        }
    }
}

fn bench_uploads(gpu: &HeadlessGpu) {
    println!("== Upload-only throughput ==");
    println!(
        "host fill staging (mapped write) + unmap + copy_buffer_to_buffer submit + ring-wrap waits + final wait"
    );
    println!(
        "{:>10} {:>13} {:>5} {:>6} {:>9} {:>10} {:>11} {:>11}",
        "page_bytes", "staging_slots", "batch", "pages", "time_ms", "MB/s", "pages/s", "ring_waits"
    );
    for &(page_bytes, batch, target_pages) in &[(4096usize, 16usize, 2048usize), (65536, 8, 128)] {
        let mut host_pages: Vec<Vec<u8>> = Vec::with_capacity(target_pages);
        for i in 0..target_pages {
            let mut page = vec![0u8; page_bytes];
            fill_synthetic_page(0x1000 + i as u32, &mut page, 0);
            host_pages.push(page);
        }
        for &staging in &[4usize, 16, 32] {
            let slots = 64u32;
            let mut pool = GpuPagePool::new(&gpu.device, slots, page_bytes, staging).unwrap();
            // Warm-up: touch every staging buffer once.
            for i in 0..staging.min(target_pages) {
                pool.upload_page(
                    &gpu.device,
                    &gpu.queue,
                    (i % slots as usize) as u32,
                    &host_pages[i],
                )
                .unwrap();
            }
            pool.wait_idle(&gpu.device);
            let waits0 = pool.ring().stalls();

            let start = Instant::now();
            for chunk in host_pages.chunks(batch) {
                let uploads: Vec<(u32, &[u8])> = chunk
                    .iter()
                    .enumerate()
                    .map(|(j, page)| ((j % slots as usize) as u32, page.as_slice()))
                    .collect();
                pool.upload_pages_batch(&gpu.device, &gpu.queue, &uploads)
                    .unwrap();
            }
            pool.wait_idle(&gpu.device);
            let elapsed = start.elapsed();
            let bytes = (target_pages * page_bytes) as f64;
            let mb_s = bytes / elapsed.as_secs_f64() / (1024.0 * 1024.0);
            let pages_s = target_pages as f64 / elapsed.as_secs_f64();
            println!(
                "{:>10} {:>13} {:>5} {:>6} {:>9.2} {:>10.1} {:>11.0} {:>11}",
                page_bytes,
                staging,
                batch,
                target_pages,
                elapsed.as_secs_f64() * 1e3,
                mb_s,
                pages_s,
                pool.ring().stalls() - waits0
            );
        }
    }

    // Synchronous download latency (slot -> mapped readback, wait).
    let mut pool = GpuPagePool::new_default(&gpu.device, 16).unwrap();
    let page = vec![0xABu8; 4096];
    pool.upload_page(&gpu.device, &gpu.queue, 0, &page).unwrap();
    let _ = pool.download_page(&gpu.device, &gpu.queue, 0).unwrap();
    let iters = 64usize;
    let start = Instant::now();
    for i in 0..iters {
        let got = pool
            .download_page(&gpu.device, &gpu.queue, (i % 16) as u32)
            .unwrap();
        std::hint::black_box(got[0]);
    }
    let elapsed = start.elapsed();
    let submit = pool.ring().submissions();
    println!(
        "download_page (4 KiB, copy + map + wait per call): {:.2} us/page, {:.1} MB/s  [ring submissions so far: {}]\n",
        elapsed.as_secs_f64() * 1e6 / iters as f64,
        4096.0 / (elapsed.as_secs_f64() / iters as f64) / (1024.0 * 1024.0),
        submit
    );
}

/// Real `loki-io` block-file fetchers through the same pipeline, compared with the memory
/// fetcher on identical page contents (page `key` holds `fill_synthetic_page(key, _, 0)`).
fn bench_block_fetchers(
    gpu: &HeadlessGpu,
    pages: usize,
    compute_rounds: u32,
    prefetch_depth: usize,
) {
    let reps = 2usize;
    let wave_window = 16usize;
    let wave_depth = 32usize;
    let dir = TempDir::new("disk");
    for &page_bytes in &[4096usize, 16384, 65536] {
        let blocks_per_page = page_bytes / BLOCK_SIZE;
        // Keep the 64 KiB run at the same total bytes/output work as 16 KiB
        // (64 pages x 64 KiB = 4 MiB instead of 256 pages = 16 MiB) so the CPU
        // expected-output reference and the pipeline stay quick.
        let suite_pages = if page_bytes >= 65536 {
            (pages / 4).max(8)
        } else {
            pages
        };
        let path = dir.path.join(format!("pages_{page_bytes}.bin"));
        create_bench_container(&path, suite_pages as u32, page_bytes);
        // Fixed in-range access order for every fetcher; 17 is coprime with 256 and 64, so the
        // default plan touches every page exactly once in a scrambled order.
        let keys: Vec<u32> = (0..suite_pages as u32)
            .map(|i| i.wrapping_mul(17).wrapping_add(3) % suite_pages as u32)
            .collect();
        let max_pages = (suite_pages as u32)
            .max(8)
            .next_power_of_two()
            .max(suite_pages as u32);
        let cfg = PipelineConfig {
            page_bytes,
            pool_slots: 64,
            staging_slots: 4,
            max_pages,
            chunk_pages: 8,
            compute_rounds,
        };
        let mut pipeline = PagePipeline::new(&gpu.device, cfg).unwrap();
        let expected = expected_for_keys(&keys, page_bytes, compute_rounds);
        let total_bytes = (suite_pages * page_bytes) as f64;
        let mib = total_bytes / (1024.0 * 1024.0);
        let checksum = fnv1a_words(&expected);

        println!("\n== loki-io block-file fetchers vs memory fetcher through the pipeline ==");
        println!(
            "container: {suite_pages} pages x {page_bytes} bytes = {mib:.2} MiB ({blocks_per_page} block(s)/page), \
             compute_rounds={compute_rounds}, prefetch_depth={prefetch_depth}, wave_window={wave_window}, wave_depth={wave_depth}"
        );
        println!(
            "file: {} (unbuffered on Windows: {})",
            path.display(),
            cfg!(windows)
        );

        // Host-only fetch references (no GPU work).
        {
            let mut fetcher = MemoryPageFetcher::new(0);
            let mut buf = vec![0u8; page_bytes];
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                let start = Instant::now();
                for &key in &keys {
                    fetcher.fetch(key, &mut buf).unwrap();
                }
                best = best.min(start.elapsed().as_secs_f64());
            }
            println!(
                "reference: MemoryPageFetcher(0) fetch-only {:.2} ms ({:.1} MB/s, {:.0} pages/s)",
                best * 1e3,
                total_bytes / best / (1024.0 * 1024.0),
                suite_pages as f64 / best
            );
        }
        {
            let mut fetcher = BlockFileFetcher::open(&path, page_bytes).unwrap();
            let mut buf = vec![0u8; page_bytes];
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                let start = Instant::now();
                for &key in &keys {
                    fetcher.fetch(key, &mut buf).unwrap();
                }
                best = best.min(start.elapsed().as_secs_f64());
            }
            println!(
                "reference: BlockFileFetcher fetch-only {:.2} ms ({:.1} MB/s, {:.0} pages/s) [one read_at per page + copy into dst]",
                best * 1e3,
                total_bytes / best / (1024.0 * 1024.0),
                suite_pages as f64 / best
            );
        }
        {
            let arc = Arc::new(AlignedFile::open(&path).unwrap());
            let mut fetcher =
                BlockWaveFetcher::new(Arc::clone(&arc), page_bytes, &keys, wave_depth, wave_window)
                    .unwrap();
            let mut buf = vec![0u8; page_bytes];
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                fetcher.reset();
                let start = Instant::now();
                for &key in &keys {
                    fetcher.fetch(key, &mut buf).unwrap();
                }
                best = best.min(start.elapsed().as_secs_f64());
            }
            println!(
                "reference: BlockWaveFetcher(w={wave_window}, d={wave_depth}) fetch-only {:.2} ms ({:.1} MB/s, {:.0} pages/s) [{} windows]",
                best * 1e3,
                total_bytes / best / (1024.0 * 1024.0),
                suite_pages as f64 / best,
                fetcher.windows_loaded()
            );
        }
        {
            let ov_file = Arc::new(OverlappedFile::open(&path).unwrap());
            let mut fetcher =
                OverlappedPageFetcher::new(Arc::clone(&ov_file), page_bytes, &keys, wave_window)
                    .unwrap();
            let mut buf = vec![0u8; page_bytes];
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                fetcher.reset();
                let start = Instant::now();
                for &key in &keys {
                    fetcher.fetch(key, &mut buf).unwrap();
                }
                best = best.min(start.elapsed().as_secs_f64());
            }
            println!(
                "reference: OverlappedPageFetcher(w={wave_window}) fetch-only {:.2} ms ({:.1} MB/s, {:.0} pages/s) [IOCP={}, one multi-block overlapped read per page + copy into dst, {} windows]",
                best * 1e3,
                total_bytes / best / (1024.0 * 1024.0),
                suite_pages as f64 / best,
                fetcher.is_native_iocp(),
                fetcher.windows_loaded()
            );
        }

        // Run all fetchers through the same pipeline in all three modes.
        let mut rows: Vec<(String, Mode, PipelineOutcome, f64)> = Vec::new();
        {
            let label = "MemoryPageFetcher(0)".to_string();
            let mut fetcher = MemoryPageFetcher::new(0);
            let mut outcomes = Vec::new();
            for mode in [Mode::Serial, Mode::Overlapped, Mode::Prefetch] {
                let outcome = best_outcome(reps, || {
                    run_with_fetcher(
                        &mut pipeline,
                        gpu,
                        &keys,
                        &mut fetcher,
                        mode,
                        prefetch_depth,
                    )
                    .expect("pipeline run failed")
                });
                outcomes.push((mode, outcome));
            }
            let serial = outcomes[0].1.elapsed.as_secs_f64();
            for (mode, outcome) in outcomes {
                rows.push((label.clone(), mode, outcome, serial));
            }
        }
        {
            let label = "BlockFileFetcher".to_string();
            let mut fetcher = BlockFileFetcher::open(&path, page_bytes).unwrap();
            let mut outcomes = Vec::new();
            for mode in [Mode::Serial, Mode::Overlapped, Mode::Prefetch] {
                let outcome = best_outcome(reps, || {
                    run_with_fetcher(
                        &mut pipeline,
                        gpu,
                        &keys,
                        &mut fetcher,
                        mode,
                        prefetch_depth,
                    )
                    .expect("pipeline run failed")
                });
                outcomes.push((mode, outcome));
            }
            let serial = outcomes[0].1.elapsed.as_secs_f64();
            for (mode, outcome) in outcomes {
                rows.push((label.clone(), mode, outcome, serial));
            }
        }
        {
            let label = format!("BlockWaveFetcher(w={wave_window},d={wave_depth})");
            let arc = Arc::new(AlignedFile::open(&path).unwrap());
            let mut fetcher =
                BlockWaveFetcher::new(Arc::clone(&arc), page_bytes, &keys, wave_depth, wave_window)
                    .unwrap();
            let mut outcomes = Vec::new();
            for mode in [Mode::Serial, Mode::Overlapped, Mode::Prefetch] {
                let outcome = best_outcome(reps, || {
                    fetcher.reset();
                    run_with_fetcher(
                        &mut pipeline,
                        gpu,
                        &keys,
                        &mut fetcher,
                        mode,
                        prefetch_depth,
                    )
                    .expect("pipeline run failed")
                });
                outcomes.push((mode, outcome));
            }
            let serial = outcomes[0].1.elapsed.as_secs_f64();
            for (mode, outcome) in outcomes {
                rows.push((label.clone(), mode, outcome, serial));
            }
        }
        {
            let label = format!("OverlappedPageFetcher(w={wave_window})");
            let ov_file = Arc::new(OverlappedFile::open(&path).unwrap());
            let mut fetcher =
                OverlappedPageFetcher::new(Arc::clone(&ov_file), page_bytes, &keys, wave_window)
                    .unwrap();
            let mut outcomes = Vec::new();
            for mode in [Mode::Serial, Mode::Overlapped, Mode::Prefetch] {
                let outcome = best_outcome(reps, || {
                    fetcher.reset();
                    run_with_fetcher(
                        &mut pipeline,
                        gpu,
                        &keys,
                        &mut fetcher,
                        mode,
                        prefetch_depth,
                    )
                    .expect("pipeline run failed")
                });
                outcomes.push((mode, outcome));
            }
            let serial = outcomes[0].1.elapsed.as_secs_f64();
            for (mode, outcome) in outcomes {
                rows.push((label.clone(), mode, outcome, serial));
            }
        }

        println!(
            "\n{:<30} {:>20} {:>9} {:>8} {:>10} {:>10} {:>11} {:>8}  {}",
            "fetcher",
            "mode",
            "time_ms",
            "MB/s",
            "pages/s",
            "ring_waits",
            "submissions",
            "speedup",
            "outputs"
        );
        for (label, mode, outcome, serial_secs) in &rows {
            assert_eq!(
                outcome.outputs,
                expected,
                "{label} {} outputs differ from expected",
                mode.label()
            );
            let secs = outcome.elapsed.as_secs_f64();
            println!(
                "{:<30} {:>20} {:>9.2} {:>8.1} {:>10.0} {:>10} {:>11} {:>7.2}x  ok",
                label,
                mode.label(),
                secs * 1e3,
                total_bytes / secs / (1024.0 * 1024.0),
                suite_pages as f64 / secs,
                outcome.ring_waits,
                outcome.submissions,
                serial_secs / secs
            );
        }
        println!(
            "outputs: {} words, FNV-1a checksum {checksum:#018x}; all fetchers/modes match expected: yes",
            expected.len()
        );
    }
}

fn main() {
    let Some(gpu) = gpu_headless::open() else {
        eprintln!("page_cache_bench: no usable wgpu adapter; skipping benchmark");
        return;
    };
    println!("GPU page cache benchmark on {}\n", gpu.label());
    warm_up_gpu(&gpu);

    bench_uploads(&gpu);

    // Main pipeline configuration (override via PAGE_BENCH_* environment variables).
    let pages: usize = env_or("PAGE_BENCH_PAGES", 256);
    let page_bytes: usize = env_or("PAGE_BENCH_PAGE_BYTES", 4096);
    let pool_slots: u32 = env_or("PAGE_BENCH_POOL_SLOTS", 64);
    let staging_slots: usize = env_or("PAGE_BENCH_STAGING", 4);
    let chunk_pages: u32 = env_or("PAGE_BENCH_CHUNK", 8);
    let compute_rounds: u32 = env_or("PAGE_BENCH_ROUNDS", 8192);
    let fetch_rounds: u32 = env_or("PAGE_BENCH_FETCH_ROUNDS", 64);
    let prefetch_depth: usize = env_or("PAGE_BENCH_PREFETCH_DEPTH", 8);
    let keys: Vec<u32> = (0..pages as u32)
        .map(|i| i.wrapping_mul(17).wrapping_add(3))
        .collect();

    let cfg = PipelineConfig {
        page_bytes,
        pool_slots,
        staging_slots,
        max_pages: (pages as u32).max(chunk_pages).next_power_of_two(),
        chunk_pages,
        compute_rounds,
    };
    println!("== Overlapped fetch -> upload -> compute pipeline ==");
    println!(
        "config: pages={pages}, page_bytes={page_bytes}, pool_slots={pool_slots}, staging_slots={staging_slots}, \
         chunk_pages={chunk_pages}, compute_rounds={compute_rounds}, fetch_extra_rounds={fetch_rounds}, prefetch_depth={prefetch_depth}"
    );

    // Reference: host fetch alone (no GPU work at all).
    {
        let mut fetcher = MemoryPageFetcher::new(fetch_rounds);
        let mut buf = vec![0u8; page_bytes];
        let start = Instant::now();
        for &key in &keys {
            fetcher.fetch(key, &mut buf).unwrap();
        }
        let elapsed = start.elapsed();
        println!(
            "reference: fetch-only host time {:.2} ms ({:.1} MB/s, {:.0} pages/s)",
            elapsed.as_secs_f64() * 1e3,
            (pages * page_bytes) as f64 / elapsed.as_secs_f64() / (1024.0 * 1024.0),
            pages as f64 / elapsed.as_secs_f64()
        );
    }

    let mut pipeline = PagePipeline::new(&gpu.device, cfg).unwrap();
    let reps = 3usize;

    // Reference: cheap fetch (fetch_rounds = 0) shows the GPU-side floor of the same pipeline.
    {
        let mut fast_pipeline = PagePipeline::new(&gpu.device, cfg).unwrap();
        let ov = best_run(
            &mut fast_pipeline,
            &gpu,
            &keys,
            Mode::Overlapped,
            0,
            prefetch_depth,
            reps,
        );
        let ser = best_run(
            &mut fast_pipeline,
            &gpu,
            &keys,
            Mode::Serial,
            0,
            prefetch_depth,
            reps,
        );
        println!(
            "reference: fetch_rounds=0 (negligible host fetch): serial {:.2} ms, overlapped {:.2} ms \
             (GPU copy+compute+submit floor is roughly the overlapped number)",
            ser.elapsed.as_secs_f64() * 1e3,
            ov.elapsed.as_secs_f64() * 1e3
        );
    }

    let serial = best_run(
        &mut pipeline,
        &gpu,
        &keys,
        Mode::Serial,
        fetch_rounds,
        prefetch_depth,
        reps,
    );
    let overlapped = best_run(
        &mut pipeline,
        &gpu,
        &keys,
        Mode::Overlapped,
        fetch_rounds,
        prefetch_depth,
        reps,
    );
    let prefetched = best_run(
        &mut pipeline,
        &gpu,
        &keys,
        Mode::Prefetch,
        fetch_rounds,
        prefetch_depth,
        reps,
    );
    assert_eq!(
        serial.outputs, overlapped.outputs,
        "overlapped outputs differ from serial"
    );
    assert_eq!(
        serial.outputs, prefetched.outputs,
        "prefetch outputs differ from serial"
    );
    let checksum = fnv1a_words(&serial.outputs);

    println!(
        "\n{:>20} {:>10} {:>9} {:>11} {:>10} {:>11} {:>12}",
        "mode", "time_ms", "MB/s", "pages/s", "ring_waits", "submissions", "speedup"
    );
    println!("{}", "-".repeat(92));
    for (mode, outcome) in [
        (Mode::Serial, &serial),
        (Mode::Overlapped, &overlapped),
        (Mode::Prefetch, &prefetched),
    ] {
        let secs = outcome.elapsed.as_secs_f64();
        println!(
            "{:>20} {:>10.2} {:>9.1} {:>11.0} {:>10} {:>11} {:>11.2}x",
            mode.label(),
            secs * 1e3,
            (pages * page_bytes) as f64 / secs / (1024.0 * 1024.0),
            pages as f64 / secs,
            outcome.ring_waits,
            outcome.submissions,
            serial.elapsed.as_secs_f64() / secs
        );
    }
    println!(
        "outputs: {} words, FNV-1a checksum {:#018x}; serial == overlapped == prefetch: yes",
        serial.outputs.len(),
        checksum
    );

    // Chunk-size sweep with the same total pages and per-page work (best of 2 reps per mode).
    println!("\n== Chunk-size sweep (min of 2 reps per mode) ==");
    println!(
        "{:>7} {:>10} {:>10} {:>10} {:>14} {:>14} {:>10}",
        "chunk", "serial_ms", "overlap_ms", "prefetch_ms", "overlap_x", "prefetch_x", "pref_waits"
    );
    for chunk in [1u32, 2, 4, 8, 16, 32] {
        if chunk > pool_slots || chunk as usize > cfg.max_pages as usize {
            continue;
        }
        let sweep_cfg = PipelineConfig {
            chunk_pages: chunk,
            ..cfg
        };
        let mut sweep_pipeline = PagePipeline::new(&gpu.device, sweep_cfg).unwrap();
        let ser = best_run(
            &mut sweep_pipeline,
            &gpu,
            &keys,
            Mode::Serial,
            fetch_rounds,
            prefetch_depth,
            2,
        );
        let ov = best_run(
            &mut sweep_pipeline,
            &gpu,
            &keys,
            Mode::Overlapped,
            fetch_rounds,
            prefetch_depth,
            2,
        );
        let pf = best_run(
            &mut sweep_pipeline,
            &gpu,
            &keys,
            Mode::Prefetch,
            fetch_rounds,
            prefetch_depth,
            2,
        );
        assert_eq!(ser.outputs, pf.outputs);
        let ser_s = ser.elapsed.as_secs_f64();
        println!(
            "{:>7} {:>10.2} {:>10.2} {:>10.2} {:>13.2}x {:>13.2}x {:>10}",
            chunk,
            ser_s * 1e3,
            ov.elapsed.as_secs_f64() * 1e3,
            pf.elapsed.as_secs_f64() * 1e3,
            ser_s / ov.elapsed.as_secs_f64(),
            ser_s / pf.elapsed.as_secs_f64(),
            pf.ring_waits
        );
    }

    println!(
        "\nnotes: serial = fetch -> upload -> compute -> readback-wait per chunk; \
         overlapped = async copy/compute submits with host fetching the next chunk meanwhile and one \
         readback at the end; overlapped+prefetch adds a scoped worker thread fetching up to \
         {prefetch_depth} pages ahead. Fetch/compute costs are synthetic integer-mixing work."
    );

    // Real block-file fetchers backed by loki-io containers.
    let disk_rounds: u32 = env_or("PAGE_BENCH_DISK_ROUNDS", 2048);
    bench_block_fetchers(&gpu, pages, disk_rounds, prefetch_depth);
}
