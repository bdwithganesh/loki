//! Low-latency persistent worker pool for fine-grained CPU parallel loops.
//!
//! Rayon's global pool parks idle workers aggressively; for decode-time
//! row-parallel matvecs (hundreds of short fork/join regions per token) the
//! wakeup latency dominates. This pool keeps a small set of workers spinning
//! briefly between jobs and only parks them after an idle timeout, while still
//! falling back to serial execution for tiny loops.

use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;

type ExecFn = unsafe fn(*const (), usize);

#[derive(Clone, Copy)]
struct Job {
    data: *const (),
    exec: ExecFn,
    n: usize,
    chunk: usize,
}

unsafe fn dummy_exec(_data: *const (), _idx: usize) {}

#[repr(align(64))]
struct CacheLine<T>(T);

struct Shared {
    generation: CacheLine<AtomicU64>,
    next: CacheLine<AtomicUsize>,
    active: CacheLine<AtomicUsize>,
    closing: CacheLine<AtomicBool>,
    sleepers: CacheLine<AtomicUsize>,
    job: CacheLine<UnsafeCell<Job>>,
    panic_payload: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: `job` is only written by the single submitter while holding the pool
// submission lock before publishing a new generation, and only read by workers
// after acquiring that generation and before acknowledging completion.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

struct Pool {
    shared: Arc<Shared>,
    threads: Vec<Thread>,
    _handles: Mutex<Vec<JoinHandle<()>>>,
    submit: Mutex<()>,
}

static POOL: OnceLock<Pool> = OnceLock::new();

/// Number of spinning iterations before an idle worker parks (~1 ms).
const SPIN_LIMIT: u32 = 100_000;

fn worker_loop(shared: Arc<Shared>) {
    let mut seen = 0u64;
    let mut idle = 0u32;
    loop {
        let gen = shared.generation.0.load(Ordering::Acquire);
        if gen == seen {
            idle = idle.saturating_add(1);
            if idle < SPIN_LIMIT {
                std::hint::spin_loop();
            } else {
                // Announce intent to park, then re-check with SeqCst against
                // the submitter's SeqCst generation store to avoid lost wakeups.
                shared.sleepers.0.fetch_add(1, Ordering::SeqCst);
                if shared.generation.0.load(Ordering::SeqCst) == seen {
                    thread::park_timeout(Duration::from_millis(5));
                }
                shared.sleepers.0.fetch_sub(1, Ordering::SeqCst);
                idle = 0;
            }
            continue;
        }
        // Announce participation, then re-check the job is still open. Late
        // workers that missed a completed job skip instead of blocking the
        // submitter's completion barrier.
        shared.active.0.fetch_add(1, Ordering::SeqCst);
        let cur_gen = shared.generation.0.load(Ordering::SeqCst);
        let closing = shared.closing.0.load(Ordering::SeqCst);
        if cur_gen != gen || closing {
            shared.active.0.fetch_sub(1, Ordering::SeqCst);
            if cur_gen == gen {
                seen = gen;
            }
            continue;
        }
        seen = gen;
        idle = 0;
        // SAFETY: the submitter does not overwrite the job while `active > 0`;
        // this worker is counted in `active` until after its tasks finish.
        let job = unsafe { *shared.job.0.get() };
        let result = catch_unwind(AssertUnwindSafe(|| run_job(&shared, job)));
        if let Err(payload) = result {
            let mut slot = shared
                .panic_payload
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            }
        }
        shared.active.0.fetch_sub(1, Ordering::Release);
    }
}

fn run_job(shared: &Shared, job: Job) {
    loop {
        let start = shared.next.0.fetch_add(job.chunk, Ordering::Relaxed);
        if start >= job.n {
            break;
        }
        let end = (start + job.chunk).min(job.n);
        for idx in start..end {
            // SAFETY: `exec` trampoline and `data` are provided by
            // `parallel_for`, whose stack frame outlives the job.
            unsafe { (job.exec)(job.data, idx) };
        }
    }
}

unsafe fn trampoline<F: Fn(usize) + Sync>(data: *const (), idx: usize) {
    // SAFETY: `data` points to the caller's `F` for the duration of the job.
    let func = unsafe { &*(data as *const F) };
    func(idx);
}

fn requested_threads() -> usize {
    // Default avoids oversubscribing very wide machines (and background load)
    // while still saturating memory bandwidth/compute for decode. Override with
    // LOKI_THREADS.
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let requested = std::env::var("LOKI_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| avail.min(12));
    requested.clamp(1, avail)
}

fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        let total = requested_threads();
        let shared = Arc::new(Shared {
            generation: CacheLine(AtomicU64::new(0)),
            next: CacheLine(AtomicUsize::new(0)),
            active: CacheLine(AtomicUsize::new(0)),
            closing: CacheLine(AtomicBool::new(true)),
            sleepers: CacheLine(AtomicUsize::new(0)),
            job: CacheLine(UnsafeCell::new(Job {
                data: std::ptr::null(),
                exec: dummy_exec,
                n: 0,
                chunk: 1,
            })),
            panic_payload: Mutex::new(None),
        });
        let mut handles = Vec::with_capacity(total.saturating_sub(1));
        for i in 0..total.saturating_sub(1) {
            let shared = Arc::clone(&shared);
            match thread::Builder::new()
                .name(format!("loki-par-{i}"))
                .spawn(move || worker_loop(shared))
            {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        let threads = handles.iter().map(|h| h.thread().clone()).collect();
        Pool {
            shared,
            threads,
            _handles: Mutex::new(handles),
            submit: Mutex::new(()),
        }
    })
}

/// Run `f(0..n)` in parallel on the persistent pool. The caller participates
/// as one worker; nested/concurrent calls are serialized by a submission lock.
pub(crate) fn parallel_for<F>(n: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if n == 0 {
        return;
    }
    let pool = pool();
    if pool.threads.is_empty() || n == 1 {
        for i in 0..n {
            f(i);
        }
        return;
    }

    let _guard = pool.submit.lock().unwrap_or_else(|e| e.into_inner());
    let shared = &pool.shared;
    let workers = pool.threads.len();
    let total_threads = workers + 1;
    let chunk = (n / (total_threads * 8)).max(1);
    let job = Job {
        data: (&f as *const F).cast::<()>(),
        exec: trampoline::<F>,
        n,
        chunk,
    };

    // Reset per-job state and publish the job with release semantics.
    shared.next.0.store(0, Ordering::Relaxed);
    {
        let mut slot = shared
            .panic_payload
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *slot = None;
    }
    // SAFETY: every worker from the previous job has left the active set
    // before the previous `parallel_for` returned, and the submission lock
    // prevents concurrent publishers.
    unsafe {
        *shared.job.0.get() = job;
    }
    shared.closing.0.store(false, Ordering::SeqCst);
    let next_gen = shared.generation.0.load(Ordering::Relaxed).wrapping_add(1);
    shared.generation.0.store(next_gen, Ordering::SeqCst);
    // Workers actively decoding spin on `generation`; only pay for OS wakeups
    // when at least one worker actually parked.
    if shared.sleepers.0.load(Ordering::SeqCst) > 0 {
        for thread in &pool.threads {
            thread.unpark();
        }
    }

    // The submitting thread also processes tasks.
    let main_result = catch_unwind(AssertUnwindSafe(|| run_job(shared, job)));
    // All chunks have now been claimed (and main's chunks completed). Close
    // the job so late workers skip it, then wait only for workers that
    // actually entered before the close.
    shared.closing.0.store(true, Ordering::SeqCst);
    let mut spins = 0u32;
    while shared.active.0.load(Ordering::Acquire) > 0 {
        spins = spins.wrapping_add(1);
        if spins < 20_000 {
            std::hint::spin_loop();
        } else {
            thread::yield_now();
            spins = 0;
        }
    }
    let worker_panic = {
        let mut slot = shared
            .panic_payload
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        slot.take()
    };
    drop(_guard);

    if let Some(payload) = worker_panic {
        resume_unwind(payload);
    }
    if let Err(payload) = main_result {
        resume_unwind(payload);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn parallel_for_covers_every_index_once() {
        let n = 1000usize;
        let seen = (0..n).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>();
        parallel_for(n, |i| {
            seen[i].fetch_add(1, Ordering::Relaxed);
        });
        for (i, c) in seen.iter().enumerate() {
            assert_eq!(c.load(Ordering::Relaxed), 1, "index {i}");
        }
    }

    #[test]
    fn parallel_for_repeats_jobs_and_handles_serial_small_n() {
        for round in 0..50usize {
            let total = AtomicUsize::new(0);
            parallel_for(64, |i| {
                total.fetch_add(i + round, Ordering::Relaxed);
            });
            let expected: usize = (0..64).map(|i| i + round).sum();
            assert_eq!(total.load(Ordering::Relaxed), expected);
        }
        parallel_for(0, |_| panic!("should not run"));
        parallel_for(1, |i| assert_eq!(i, 0));
    }
}
