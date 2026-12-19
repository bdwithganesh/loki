//! Benchmark comparing the WGSL GPU LRU directory against the host CPU reference.
//!
//! Run with:
//!
//! ```text
//! cargo run --release -p loki-engine --example gpu_lru_bench
//! ```
//!
//! Reported numbers (best of two timed repetitions, after prefill + warm-up):
//!
//! * `gpu_rt` — one full `GpuLru::access` round trip: write keys + device count, submit one
//!   compute dispatch, copy results back, map the staging buffer, wait for the device.
//! * `gpu_amort` — `GpuLru::access_submit` calls submitted back-to-back (host input write +
//!   encoder + submit, kernel executes asynchronously in queue order) with a single readback at
//!   the end, divided by the number of calls. This excludes per-call host synchronization and
//!   approximates the on-GPU + submission throughput; the last call's results are the only ones
//!   read back.
//! * `cpu` — `CpuLruRef::access` on the same key batches (HashMap + intrusive recency list,
//!   O(1) per key) as a host baseline.
//!
//! The workload mixes hits and misses by drawing distinct keys from a space of `2 * capacity`
//! keys, so once the pool is full roughly half of the accesses are hits.

use std::collections::HashSet;
use std::time::Instant;

use loki_engine::gpu_headless;
use loki_engine::gpu_lru::{CpuLruRef, GpuLru};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
}

fn make_batches(capacity: u32, batch: usize, count: usize, seed: u64) -> Vec<Vec<u32>> {
    let mut rng = Rng::new(seed);
    let key_space = capacity * 2;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut seen = HashSet::with_capacity(batch * 2);
        let mut keys = Vec::with_capacity(batch);
        while keys.len() < batch {
            let key = rng.below(key_space);
            if seen.insert(key) {
                keys.push(key);
            }
        }
        out.push(keys);
    }
    out
}

fn iterations_for(batch: usize) -> usize {
    match batch {
        1 => 500,
        8 => 250,
        32 => 120,
        64 => 80,
        _ => 60,
    }
}

fn main() {
    let Some(gpu) = gpu_headless::open() else {
        eprintln!("gpu_lru_bench: no usable wgpu adapter; skipping benchmark");
        return;
    };
    let device = &gpu.device;
    let queue = &gpu.queue;
    let limits = device.limits();
    println!("GPU LRU benchmark on {}", gpu.label());
    println!(
        "device limits: storage_buffers/stage={}, invocations/workgroup={}, storage_binding={} MiB",
        limits.max_storage_buffers_per_shader_stage,
        limits.max_compute_invocations_per_workgroup,
        limits.max_storage_buffer_binding_size / (1024 * 1024)
    );
    println!(
        "workload: pools prefilled with all 2*capacity keys, then distinct keys per batch drawn \
         from the same 2*capacity space (steady-state mixed hits/misses); best of 2 repetitions\n"
    );

    let capacities = [256u32, 512, 1024];
    let batches_sizes = [1usize, 8, 32, 64, 128];
    let max_batch = 128u32;
    let warmup = 8usize;

    println!(
        "{:>8} {:>5} {:>6} | {:>10} {:>12} | {:>12} {:>12} | {:>9} {:>11} | {:>9}",
        "capacity",
        "batch",
        "hit%",
        "gpu_rt_us",
        "gpu_rt_k/s",
        "gpu_am_us",
        "gpu_am_k/s",
        "cpu_us",
        "cpu_k/s",
        "rt/cpu"
    );
    println!("{}", "-".repeat(112));

    for capacity in capacities {
        for batch in batches_sizes {
            let iters = iterations_for(batch);
            let total_batches = warmup + iters;
            let batches = make_batches(
                capacity,
                batch,
                total_batches,
                0xBEEF_0000 + capacity as u64 * 131 + batch as u64,
            );
            // Prefill batches: every key in the 2*capacity space once, so all pools start full
            // and the measured hits/misses are steady-state (~50% hits).
            let prefill: Vec<Vec<u32>> = (0..capacity * 2)
                .collect::<Vec<u32>>()
                .chunks(max_batch as usize)
                .map(|chunk| chunk.to_vec())
                .collect();

            // Hit rate over the measured window, computed with the CPU reference.
            let mut probe = CpuLruRef::new(capacity).unwrap();
            for keys in &prefill {
                probe.access(keys);
            }
            let mut hits = 0usize;
            let mut total = 0usize;
            for (i, keys) in batches.iter().enumerate() {
                let res = probe.access(keys);
                if i >= warmup {
                    for r in res.iter() {
                        total += 1;
                        if !r.is_miss() {
                            hits += 1;
                        }
                    }
                }
            }
            let hit_pct = 100.0 * hits as f64 / total.max(1) as f64;

            // (1) GPU full round trip per call.
            let mut lru = GpuLru::new(device, queue, capacity, max_batch).unwrap();
            for keys in prefill.iter().chain(&batches[..warmup]) {
                lru.access(device, queue, keys, keys.len() as u32).unwrap();
            }
            let mut best_rt_us = f64::INFINITY;
            for _rep in 0..2 {
                let start = Instant::now();
                for keys in &batches[warmup..warmup + iters] {
                    lru.access(device, queue, keys, keys.len() as u32).unwrap();
                }
                let us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
                best_rt_us = best_rt_us.min(us);
            }

            // (2) Amortized: back-to-back submits, single readback at the end (min of 2 reps).
            let mut lru_async = GpuLru::new(device, queue, capacity, max_batch).unwrap();
            for keys in prefill.iter().chain(&batches[..warmup]) {
                lru_async
                    .access_submit(device, queue, keys, keys.len() as u32)
                    .unwrap();
            }
            lru_async.read_results(device, queue).unwrap();
            let mut best_amort_us = f64::INFINITY;
            for _rep in 0..2 {
                let start = Instant::now();
                for keys in &batches[warmup..warmup + iters] {
                    lru_async
                        .access_submit(device, queue, keys, keys.len() as u32)
                        .unwrap();
                }
                let res = lru_async.read_results(device, queue).unwrap();
                let us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
                assert_eq!(res.len(), batch);
                best_amort_us = best_amort_us.min(us);
            }
            // Also surface the last full batch result so the submit path is not optimized away.
            let last_keys = batches.last().unwrap();
            let last = lru_async
                .access(device, queue, last_keys, last_keys.len() as u32)
                .unwrap();
            assert_eq!(last.len(), batch);

            // (3) CPU reference on the same batches (best of 2 reps, more calls for resolution).
            let cpu_iters = (iters * 16).max(4000);
            let mut cpu = CpuLruRef::new(capacity).unwrap();
            for keys in prefill.iter().chain(&batches[..warmup]) {
                cpu.access(keys);
            }
            let mut best_cpu_us = f64::INFINITY;
            for _rep in 0..2 {
                let start = Instant::now();
                for i in 0..cpu_iters {
                    let keys = &batches[warmup + (i % iters)];
                    std::hint::black_box(cpu.access(keys));
                }
                let us = start.elapsed().as_secs_f64() * 1e6 / cpu_iters as f64;
                best_cpu_us = best_cpu_us.min(us);
            }

            let rt_keys_s = batch as f64 / (best_rt_us * 1e-6) / 1000.0;
            let am_keys_s = batch as f64 / (best_amort_us * 1e-6) / 1000.0;
            let cpu_keys_s = batch as f64 / (best_cpu_us * 1e-6) / 1000.0;
            println!(
                "{:>8} {:>5} {:>5.1}% | {:>10.2} {:>12.0} | {:>12.2} {:>12.0} | {:>9.2} {:>11.0} | {:>8.1}x",
                capacity,
                batch,
                hit_pct,
                best_rt_us,
                rt_keys_s,
                best_amort_us,
                am_keys_s,
                best_cpu_us,
                cpu_keys_s,
                best_rt_us / best_cpu_us
            );
        }
    }

    // Snapshot / view (lru_view) latency: copies occupancy + order + slot_keys and maps them.
    let capacity = 1024u32;
    let mut lru = GpuLru::new(device, queue, capacity, 64).unwrap();
    let keys: Vec<u32> = (0..64).collect();
    lru.access(device, queue, &keys, 64).unwrap();
    let view_iters = 200usize;
    for _ in 0..10 {
        let v = lru.view(device, queue).unwrap();
        assert_eq!(v.occupancy, 64);
    }
    let start = Instant::now();
    for _ in 0..view_iters {
        let v = lru.view(device, queue).unwrap();
        std::hint::black_box(v.occupancy);
    }
    let view_us = start.elapsed().as_secs_f64() * 1e6 / view_iters as f64;
    println!(
        "\nview() round trip (copy occupancy + {} slots' order/keys, map, wait): {:.2} us/call",
        capacity, view_us
    );
    println!(
        "\nnotes: gpu_rt includes host input writes, submit, kernel, result copy, map + device wait; \
         gpu_amort = submit path without per-call readback (one readback at end); \
         CPU = CpuLruRef::access (O(1)/key host LRU)."
    );
}
