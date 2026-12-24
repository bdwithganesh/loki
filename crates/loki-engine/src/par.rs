//! Low-latency persistent worker pool for fine-grained CPU parallel loops.
//!
//! Rayon's global pool parks idle workers aggressively; for decode-time
//! row-parallel matvecs (hundreds of short fork/join regions per token) the
//! wakeup latency dominates. This pool keeps a small set of workers spinning
//! briefly between jobs and only parks them after an idle timeout, while still
//! falling back to serial execution for tiny loops.
//!
//! # Windows CPU affinity (auto by default)
//!
//! On Windows pool workers are pinned to their own logical CPUs by default:
//! workers first get distinct physical cores (one logical CPU per
//! `RelationProcessorCore` group, skipping the core the initializing thread is
//! running on when enough cores are available) and only fall back to SMT
//! siblings when there are more workers than physical cores.
//! `GetLogicalProcessorInformation` discovers the topology at runtime — no
//! core numbering is hardcoded. The affinity mask is set from inside each
//! worker with `SetThreadAffinityMask`; any failure (or any platform other than
//! Windows) is a silent no-op and thread priorities are left untouched. The
//! submitting thread is not pinned.
//!
//! `LOKI_THREAD_AFFINITY` selects the mode: `auto`/`1`/`true`/`on` enable
//! runtime-discovered pinning, `0`/`off`/`false`/`no` disable it; unset uses
//! [`DEFAULT_THREAD_AFFINITY`] (`true`: measured +5.9% median dense
//! Qwen2.5-0.5B CPU decode and -4.9% synthetic-MoE prompt latency on a Ryzen
//! 9 7950X, neutral ~2.3k tok/s synthetic MoE decode; see `docs/NATIVE_IO.md`).
//! Classic `GetLogicalProcessorInformation` enumerates only the calling
//! thread's processor group (up to 64 logical CPUs). Pool initialization
//! therefore queries `GetActiveProcessorGroupCount` and disables affinity
//! (fail-closed no-op) whenever more than one active processor group exists;
//! workers are never pinned using a partial single-group view on systems with
//! more than 64 logical CPUs.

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

/// Default for `LOKI_THREAD_AFFINITY` when the environment variable is unset.
///
/// `true` = auto: pin workers to runtime-discovered physical cores on Windows
/// (no-op on other platforms or if topology discovery fails). Set
/// `LOKI_THREAD_AFFINITY=0` to disable.
const DEFAULT_THREAD_AFFINITY: bool = true;

/// Parses the `LOKI_THREAD_AFFINITY` value (`0`/`off`/`false`/`no` disable,
/// `1`/`on`/`true`/`yes`/`auto` enable; unknown values use the default).
fn affinity_requested(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None => DEFAULT_THREAD_AFFINITY,
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => false,
            "1" | "on" | "true" | "yes" | "auto" => true,
            _ => DEFAULT_THREAD_AFFINITY,
        },
    }
}

/// Whether classic single-group affinity APIs may be used for the active
/// processor group count reported by `GetActiveProcessorGroupCount`.
///
/// Fail-closed: only exactly one active group is supported; zero/unknown
/// counts and multi-group systems (>64 logical CPUs) disable affinity so the
/// single-group topology APIs are never applied to a partial view.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn affinity_allowed_for_group_count(active_groups: Option<u16>) -> bool {
    active_groups == Some(1)
}

/// Assigns logical CPUs to `workers` from physical core groups (`cores[i]`
/// lists the logical CPUs of physical core `i`, primary first).
///
/// Preference order: one logical CPU per non-caller physical core, then the
/// SMT siblings of those cores, then the other logical CPUs of the caller's
/// physical core; the caller's current logical CPU is never assigned. Slots
/// beyond the available logical CPUs stay `None` (no pinning).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn assign_worker_cpus(
    cores: &[Vec<usize>],
    caller_cpu: Option<usize>,
    workers: usize,
) -> Vec<Option<usize>> {
    let mut out = vec![None; workers];
    if cores.is_empty() || workers == 0 {
        return out;
    }
    let caller_core = caller_cpu.and_then(|cpu| cores.iter().position(|core| core.contains(&cpu)));
    let non_caller_cores: Vec<&Vec<usize>> = cores
        .iter()
        .enumerate()
        .filter(|(index, _)| Some(*index) != caller_core)
        .map(|(_, core)| core)
        .collect();
    let mut candidates: Vec<usize> = Vec::new();
    // 1. Primary logical CPU of every non-caller physical core.
    for core in &non_caller_cores {
        if let Some(&cpu) = core.first() {
            if Some(cpu) != caller_cpu {
                candidates.push(cpu);
            }
        }
    }
    // 2. SMT siblings of those cores.
    for core in &non_caller_cores {
        for &cpu in core.iter().skip(1) {
            if Some(cpu) != caller_cpu && !candidates.contains(&cpu) {
                candidates.push(cpu);
            }
        }
    }
    // 3. Other logical CPUs of the caller's physical core (if any).
    if let Some(core) = caller_core.and_then(|index| cores.get(index)) {
        for &cpu in core {
            if Some(cpu) != caller_cpu && !candidates.contains(&cpu) {
                candidates.push(cpu);
            }
        }
    }
    if let Some(cpu) = caller_cpu {
        candidates.retain(|&candidate| candidate != cpu);
    }
    for (slot, cpu) in out.iter_mut().zip(candidates) {
        *slot = Some(cpu);
    }
    out
}

#[cfg(windows)]
mod win_affinity {
    //! Minimal Win32 FFI for optional worker pinning and topology discovery.

    use std::ffi::c_void;
    use std::mem::size_of;

    type Handle = *mut c_void;
    type Bool = i32;
    type Dword = u32;

    const RELATION_PROCESSOR_CORE: Dword = 0;
    const ERROR_INSUFFICIENT_BUFFER: i32 = 122;

    /// Win32 `SYSTEM_LOGICAL_PROCESSOR_INFORMATION` (32 bytes on 64-bit, 24 on
    /// 32-bit). The union is represented as two `u64` words (its largest
    /// member is `ULONGLONG Reserved[2]`); only `ProcessorMask` and
    /// `Relationship` are read.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SystemLogicalProcessorInformation {
        processor_mask: usize,
        relationship: Dword,
        union_reserved: [u64; 2],
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(size_of::<SystemLogicalProcessorInformation>() == 32);
    #[cfg(target_pointer_width = "32")]
    const _: () = assert!(size_of::<SystemLogicalProcessorInformation>() == 24);

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformation(
            buffer: *mut SystemLogicalProcessorInformation,
            return_length: *mut Dword,
        ) -> Bool;
        fn GetCurrentProcessorNumber() -> Dword;
        fn GetActiveProcessorGroupCount() -> u16;
        fn SetThreadAffinityMask(thread: Handle, affinity_mask: usize) -> usize;
        fn GetCurrentThread() -> Handle;
    }

    /// Number of active processor groups (0 if Windows reports none).
    pub(super) fn active_processor_group_count() -> Option<u16> {
        // SAFETY: GetActiveProcessorGroupCount has no preconditions and no
        // out-parameters.
        let count = unsafe { GetActiveProcessorGroupCount() };
        (count > 0).then_some(count)
    }

    /// Discovers the physical core groups of the current processor group.
    ///
    /// Fail-closed: returns `None` when there is more than one active
    /// processor group (>64 logical CPUs), because classic
    /// `GetLogicalProcessorInformation` / `SetThreadAffinityMask` only cover
    /// the calling thread's group. Also returns `None` if Windows refuses the
    /// query or reports no cores.
    pub(super) fn physical_core_groups() -> Option<Vec<Vec<usize>>> {
        if !super::affinity_allowed_for_group_count(active_processor_group_count()) {
            return None;
        }
        let mut length: Dword = 0;
        // SAFETY: null buffer with a valid length pointer is the documented
        // size query; it returns FALSE with ERROR_INSUFFICIENT_BUFFER.
        let first = unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut length) };
        if first != 0 || length == 0 {
            return None;
        }
        if std::io::Error::last_os_error().raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER) {
            return None;
        }
        let entry_size = size_of::<SystemLogicalProcessorInformation>();
        let capacity = (length as usize).div_ceil(entry_size);
        if capacity == 0 || capacity > 4096 {
            return None;
        }
        let initial = SystemLogicalProcessorInformation {
            processor_mask: 0,
            relationship: 0,
            union_reserved: [0; 2],
        };
        let mut buffer = vec![initial; capacity];
        // SAFETY: buffer has room for at least `length` bytes (capacity
        // entries rounded up); Windows writes at most `length` bytes.
        let ok = unsafe { GetLogicalProcessorInformation(buffer.as_mut_ptr(), &mut length) };
        if ok == 0 {
            return None;
        }
        let entries = (length as usize) / entry_size;
        let mut cores: Vec<Vec<usize>> = Vec::new();
        for entry in &buffer[..entries.min(capacity)] {
            if entry.relationship != RELATION_PROCESSOR_CORE || entry.processor_mask == 0 {
                continue;
            }
            let mut cpus = Vec::new();
            for cpu in 0..usize::BITS as usize {
                if entry.processor_mask & (1usize << cpu) != 0 {
                    cpus.push(cpu);
                }
            }
            if !cpus.is_empty() {
                cores.push(cpus);
            }
        }
        if cores.is_empty() {
            return None;
        }
        cores.sort_by_key(|cpus| cpus[0]);
        Some(cores)
    }

    /// Logical CPU the calling thread is currently running on.
    pub(super) fn current_processor_number() -> Option<usize> {
        // SAFETY: GetCurrentProcessorNumber has no preconditions.
        Some(unsafe { GetCurrentProcessorNumber() } as usize)
    }

    /// Pins the calling thread to `cpu`; returns `false` if the mask could not
    /// be set (the thread keeps its previous affinity).
    pub(super) fn pin_current_thread(cpu: usize) -> bool {
        if cpu >= usize::BITS as usize {
            return false;
        }
        let mask = 1usize << cpu;
        // SAFETY: GetCurrentThread returns a valid pseudo-handle for the
        // calling thread and `mask` is non-zero.
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
    }
}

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

/// Default pool size for `logical` processors on `physical` cores: 12 threads
/// saturate most desktop memory systems, and up to 16 still help when each has a
/// core of its own. Wider pools mostly compete with background load.
fn default_threads(logical: usize, physical: Option<usize>) -> usize {
    physical.unwrap_or(0).min(16).max(12).min(logical)
}

/// Physical processor cores, if the platform reports them.
#[cfg(windows)]
fn physical_cores() -> Option<usize> {
    /// `SYSTEM_LOGICAL_PROCESSOR_INFORMATION` with its union as plain words.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct ProcessorInformation {
        mask: usize,
        relationship: u32,
        details: [u64; 2],
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformation(
            buffer: *mut ProcessorInformation,
            bytes: *mut u32,
        ) -> i32;
    }
    let size = std::mem::size_of::<ProcessorInformation>();
    let mut bytes = 0u32;
    // SAFETY: with a length of zero the call only reports the required length.
    unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes) };
    let mut entries = vec![ProcessorInformation::default(); (bytes as usize).div_ceil(size)];
    let mut bytes = u32::try_from(entries.len() * size).ok()?;
    // SAFETY: `bytes` is the length of the buffer, whose entries have the layout
    // of the documented structure and are valid for any bit pattern.
    let ok = unsafe { GetLogicalProcessorInformation(entries.as_mut_ptr(), &mut bytes) };
    let cores = entries
        .iter()
        .take(bytes as usize / size)
        .filter(|entry| entry.relationship == RELATION_PROCESSOR_CORE)
        .count();
    (ok != 0 && cores > 0).then_some(cores)
}

/// Physical processor cores, if the platform reports them.
#[cfg(target_os = "linux")]
fn physical_cores() -> Option<usize> {
    let mut cores = std::collections::HashSet::new();
    for entry in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let siblings = entry.path().join("topology/thread_siblings_list");
        if let Ok(siblings) = std::fs::read_to_string(siblings) {
            cores.insert(siblings);
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(not(any(windows, target_os = "linux")))]
fn physical_cores() -> Option<usize> {
    None
}

/// Pool size: `LOKI_THREADS`, or [`default_threads`].
fn requested_threads() -> usize {
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let requested = std::env::var("LOKI_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| default_threads(avail, physical_cores()));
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
        let worker_count = total.saturating_sub(1);
        #[cfg_attr(not(windows), allow(unused_mut))]
        let mut worker_cpus: Vec<Option<usize>> = Vec::new();
        let affinity_on = affinity_requested(std::env::var("LOKI_THREAD_AFFINITY").ok().as_deref());
        #[cfg(windows)]
        if affinity_on {
            if let Some(cores) = win_affinity::physical_core_groups() {
                let caller_cpu = win_affinity::current_processor_number();
                worker_cpus = assign_worker_cpus(&cores, caller_cpu, worker_count);
            }
        }
        #[cfg(not(windows))]
        let _ = affinity_on;
        let mut handles = Vec::with_capacity(worker_count);
        for i in 0..worker_count {
            let shared = Arc::clone(&shared);
            let pinned_cpu = worker_cpus.get(i).copied().flatten();
            match thread::Builder::new()
                .name(format!("loki-par-{i}"))
                .spawn(move || {
                    #[cfg(windows)]
                    if let Some(cpu) = pinned_cpu {
                        let _ = win_affinity::pin_current_thread(cpu);
                    }
                    #[cfg(not(windows))]
                    let _ = pinned_cpu;
                    worker_loop(shared);
                }) {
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
    let chunk = n / ((pool().threads.len() + 1) * 8);
    parallel_chunks(n, chunk, f);
}

/// [`parallel_for`] in which a worker takes `chunk` indices at a time: few if
/// the calls take long or unequal times.
pub(crate) fn parallel_chunks<F>(n: usize, chunk: usize, f: F)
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
    let job = Job {
        data: (&f as *const F).cast::<()>(),
        exec: trampoline::<F>,
        n,
        chunk: chunk.max(1),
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
    // actually entered before the close. Both sides write one flag and read the
    // other, so all four accesses need the same total order.
    shared.closing.0.store(true, Ordering::SeqCst);
    let mut spins = 0u32;
    while shared.active.0.load(Ordering::SeqCst) > 0 {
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

    #[test]
    fn default_pool_grows_only_with_physical_cores() {
        assert_eq!(default_threads(32, Some(16)), 16);
        assert_eq!(default_threads(128, Some(64)), 16);
        assert_eq!(default_threads(24, Some(12)), 12);
        assert_eq!(default_threads(16, Some(8)), 12);
        assert_eq!(default_threads(4, Some(2)), 4);
        assert_eq!(default_threads(32, None), 12);
        // A restricted process may see fewer processors than the machine has.
        assert_ne!(physical_cores(), Some(0));
    }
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

    #[test]
    fn affinity_env_parsing_handles_all_modes() {
        assert!(!affinity_requested(Some("0")));
        assert!(!affinity_requested(Some("off")));
        assert!(!affinity_requested(Some(" FALSE ")));
        assert!(affinity_requested(Some("1")));
        assert!(affinity_requested(Some("on")));
        assert!(affinity_requested(Some("auto")));
        assert!(affinity_requested(Some("True")));
        assert_eq!(affinity_requested(None), DEFAULT_THREAD_AFFINITY);
        assert_eq!(affinity_requested(Some("garbage")), DEFAULT_THREAD_AFFINITY);
    }

    #[test]
    fn affinity_group_count_is_fail_closed_for_multi_group_systems() {
        assert!(affinity_allowed_for_group_count(Some(1)));
        assert!(!affinity_allowed_for_group_count(Some(2)));
        assert!(!affinity_allowed_for_group_count(Some(4)));
        assert!(!affinity_allowed_for_group_count(Some(16)));
        assert!(!affinity_allowed_for_group_count(Some(0)));
        assert!(!affinity_allowed_for_group_count(None));
    }

    #[test]
    fn affinity_assignment_prefers_distinct_physical_cores() {
        // 16 physical cores x 2 SMT siblings: logical CPUs 0..16 primary,
        // 16..32 siblings (the AMD/Windows layout on a Ryzen 9 7950X, but the
        // algorithm only relies on the core groups reported by Windows).
        let cores: Vec<Vec<usize>> = (0..16).map(|i| vec![i, i + 16]).collect();
        // Caller runs on core 0: workers get one CPU per other physical core,
        // never CPU 0 and never an SMT sibling while distinct cores remain.
        let assigned = assign_worker_cpus(&cores, Some(0), 11);
        assert_eq!(
            assigned,
            (1..=11).map(Some).collect::<Vec<Option<usize>>>(),
            "11 workers should spread over 11 distinct non-caller physical cores"
        );
        // With more workers than non-caller cores, SMT siblings are used only
        // after every other physical core has one CPU; caller's CPU stays free
        // and no logical CPU is assigned twice.
        let assigned = assign_worker_cpus(&cores, Some(0), 20);
        assert_eq!(assigned.len(), 20);
        let cpus: Vec<usize> = assigned.iter().map(|c| c.unwrap()).collect();
        let unique: std::collections::HashSet<usize> = cpus.iter().copied().collect();
        assert_eq!(unique.len(), 20, "every worker gets a distinct logical CPU");
        assert!(!cpus.contains(&0), "caller's current CPU is not assigned");
        assert_eq!(&cpus[..15], &(1..=15).collect::<Vec<_>>()[..]);
        assert_eq!(&cpus[15..], &[17, 18, 19, 20, 21]);
        // Asking for all logical CPUs except the caller's CPU works.
        let all = assign_worker_cpus(&cores, Some(0), 31);
        assert!(all.iter().all(Option::is_some));
        assert!(!all.iter().any(|c| *c == Some(0)));
        // No caller hint: cores are filled in order.
        assert_eq!(
            assign_worker_cpus(&cores, None, 3),
            vec![Some(0), Some(1), Some(2)]
        );
        // Caller on an SMT sibling (CPU 21 = core 5's second thread) excludes
        // its own CPU and prefers other cores before core 5's remaining CPU.
        let assigned = assign_worker_cpus(&cores, Some(21), 31);
        let cpus: Vec<usize> = assigned.iter().map(|c| c.unwrap()).collect();
        assert_eq!(cpus.len(), 31);
        assert!(!cpus.contains(&21));
        assert_eq!(cpus[30], 5, "caller core's other CPU is used last");
        assert!(cpus[..15].iter().all(|&cpu| cpu < 16 && cpu != 5));
        // Degenerate topologies fall back to no pinning for extra workers.
        assert_eq!(assign_worker_cpus(&[], None, 4), vec![None; 4]);
        assert!(assign_worker_cpus(&cores, Some(0), 0).is_empty());
        let flat: Vec<Vec<usize>> = (0..4).map(|i| vec![i]).collect();
        let assigned = assign_worker_cpus(&flat, Some(0), 6);
        assert_eq!(assigned, vec![Some(1), Some(2), Some(3), None, None, None]);
    }

    #[cfg(windows)]
    #[test]
    fn windows_topology_discovery_is_consistent() {
        let groups = win_affinity::active_processor_group_count();
        assert!(
            matches!(groups, Some(n) if n >= 1),
            "GetActiveProcessorGroupCount returned {groups:?}"
        );
        let cores = win_affinity::physical_core_groups();
        if !affinity_allowed_for_group_count(groups) {
            // Fail-closed on multi-group (>64 logical CPU) systems.
            assert!(
                cores.is_none(),
                "affinity must stay disabled when there is more than one active processor group"
            );
            return;
        }
        let cores = cores.expect("single-group Windows machine should report core topology");
        assert!(!cores.is_empty());
        let mut seen = std::collections::HashSet::new();
        for core in &cores {
            assert!(!core.is_empty());
            for &cpu in core {
                assert!(cpu < usize::BITS as usize);
                assert!(seen.insert(cpu), "logical CPU {cpu} appears in two cores");
            }
        }
        // The caller's current logical CPU (when reported) must belong to
        // some discovered core on a single-group machine.
        if let Some(caller) = win_affinity::current_processor_number() {
            if caller < usize::BITS as usize && seen.len() < usize::BITS as usize {
                assert!(
                    seen.contains(&caller),
                    "caller CPU {caller} missing from topology {cores:?}"
                );
                // Runtime topology assignment never pins a worker to the
                // caller's logical CPU and gives each worker a distinct core
                // while distinct cores remain.
                let workers = (cores.len() - 1).min(4);
                let assigned = assign_worker_cpus(&cores, Some(caller), workers);
                let cpus: Vec<usize> = assigned.into_iter().flatten().collect();
                assert_eq!(cpus.len(), workers);
                assert!(!cpus.contains(&caller), "caller CPU was assigned: {cpus:?}");
                let unique: std::collections::HashSet<usize> = cpus.iter().copied().collect();
                assert_eq!(unique.len(), cpus.len(), "duplicate CPU in {cpus:?}");
                if workers <= cores.len() - 1 {
                    // First `workers` assignments are on distinct physical cores
                    // (none share a core with each other or the caller).
                    let mut core_ids = std::collections::HashSet::new();
                    for &cpu in &cpus {
                        let core_id = cores
                            .iter()
                            .position(|core| core.contains(&cpu))
                            .expect("assigned CPU must be in topology");
                        assert!(
                            !cores[core_id].contains(&caller),
                            "worker {cpu} shares the caller's physical core"
                        );
                        assert!(core_ids.insert(core_id), "two workers share core {core_id}");
                    }
                }
            }
        }
    }
}
