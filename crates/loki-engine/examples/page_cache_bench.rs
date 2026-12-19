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
//! (fetcher extra rounds/word, synthetic host I/O work), `PAGE_BENCH_PREFETCH_DEPTH`.
//!
//! The "GPU work" and "host fetch" are synthetic CPU/GPU integer-mixing kernels (see
//! `page_cache.rs`); the benchmark verifies that serial, overlapped, and prefetch-overlapped
//! runs produce bit-identical outputs.

use std::time::Instant;

use loki_engine::gpu_headless::{self, HeadlessGpu};
use loki_engine::page_cache::{
    fill_synthetic_page, GpuPagePool, MemoryPageFetcher, PageFetcher, PagePipeline, PipelineConfig,
    PipelineOutcome,
};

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

fn run_once(
    pipeline: &mut PagePipeline,
    gpu: &HeadlessGpu,
    keys: &[u32],
    mode: Mode,
    fetch_rounds: u32,
    prefetch_depth: usize,
) -> PipelineOutcome {
    let mut fetcher = MemoryPageFetcher::new(fetch_rounds);
    match mode {
        Mode::Serial => pipeline.serial(&gpu.device, &gpu.queue, keys, &mut fetcher),
        Mode::Overlapped => pipeline.overlapped(&gpu.device, &gpu.queue, keys, &mut fetcher),
        Mode::Prefetch => pipeline.overlapped_prefetch(
            &gpu.device,
            &gpu.queue,
            keys,
            &mut fetcher,
            prefetch_depth,
        ),
    }
    .expect("pipeline run failed")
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
}
