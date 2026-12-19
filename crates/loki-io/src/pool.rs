//! Internal worker pool and completion hub used by [`IoLink`](crate::IoLink).
//!
//! Each link owns a small pool of worker threads pulling [`Job`]s from a
//! shared FIFO queue. A job carries **ownership** of the request's
//! [`AlignedBuffer`]; the worker performs the backend call and pushes a
//! [`Completed`] value (carrying the buffer back) into the global [`Hub`],
//! keyed by link id. `finish_batches` drains the hub for its links.
//!
//! Because the buffer is moved from the caller's batch into the job and back,
//! no aliasing `&[u8]`/`&mut [u8]` exists while the worker touches it: the
//! engine needs no unsafe code for concurrency.

use std::any::Any;
use std::collections::VecDeque;
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;

use crate::backend::BlockBackend;
use crate::buffer::AlignedBuffer;
use crate::status::{IoStatus, Operation};

/// Stack size for each worker thread (the workers only run backend calls).
const WORKER_STACK_SIZE: usize = 256 * 1024;

/// A single request handed to a worker. Owns the buffer while in flight.
pub(crate) struct Job {
    /// Index of the request inside its [`IoBatch`](crate::IoBatch).
    pub(crate) index: usize,
    /// Absolute backend block number (already validated and offset).
    pub(crate) abs_block: u64,
    /// Direction of the transfer.
    pub(crate) op: Operation,
    /// The request's buffer (moved out of the batch slot).
    pub(crate) buffer: AlignedBuffer,
}

/// Result of one finished job: the buffer (with data for successful reads)
/// travels back to the caller's batch together with the final status.
pub(crate) struct Completed {
    pub(crate) index: usize,
    pub(crate) buffer: AlignedBuffer,
    pub(crate) status: IoStatus,
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// ---------------------------------------------------------------------------
// Completion hub
// ---------------------------------------------------------------------------

struct HubState {
    /// Indexed by link id. `None` for slots of dropped links (ids are never
    /// reused, so slots are stable for the lifetime of the process).
    queues: Vec<Option<VecDeque<Completed>>>,
}

/// Process-wide completion hub shared by all links.
///
/// A single condition variable guards "some completion is ready for one of
/// these links", which lets `finish_batches` wait on several links at once and
/// interleave their waves, and lets independent threads finish independent
/// links concurrently.
pub(crate) struct Hub {
    state: Mutex<HubState>,
    ready: Condvar,
}

pub(crate) fn hub() -> &'static Hub {
    static HUB: OnceLock<Hub> = OnceLock::new();
    HUB.get_or_init(|| Hub {
        state: Mutex::new(HubState { queues: Vec::new() }),
        ready: Condvar::new(),
    })
}

impl Hub {
    /// Allocates a fresh link id and registers its completion queue.
    pub(crate) fn register_link(&self) -> u64 {
        let mut state = lock_unpoisoned(&self.state);
        let id = state.queues.len() as u64;
        state.queues.push(Some(VecDeque::new()));
        id
    }

    /// Unregisters a link, dropping any completions that were never collected
    /// (only possible when a link is dropped mid-flight).
    pub(crate) fn remove_link(&self, link_id: u64) {
        let dropped = {
            let mut state = lock_unpoisoned(&self.state);
            state
                .queues
                .get_mut(link_id as usize)
                .and_then(Option::take)
        };
        // Drop leftover buffers (if any) outside the hub lock.
        drop(dropped);
    }

    /// Publishes a completion for `link_id` and wakes waiting finishers.
    fn push(&self, link_id: u64, completed: Completed) {
        {
            let mut state = lock_unpoisoned(&self.state);
            let index = link_id as usize;
            if state.queues.len() <= index {
                // Only reachable if a worker outlived its registered slot,
                // which the link lifecycle prevents; keep the queue anyway.
                state.queues.resize_with(index + 1, || None);
            }
            if let Some(Some(queue)) = state.queues.get_mut(index) {
                queue.push_back(completed);
            }
            // If the slot is `None` the link was dropped; `completed` is
            // dropped at the end of this block and its buffer released.
        }
        self.ready.notify_all();
    }

    /// Moves every queued completion for `link_ids` into `out`.
    pub(crate) fn take_ready(&self, link_ids: &[u64], out: &mut Vec<(u64, Completed)>) {
        let mut state = lock_unpoisoned(&self.state);
        for &id in link_ids {
            if let Some(Some(queue)) = state.queues.get_mut(id as usize) {
                while let Some(completed) = queue.pop_front() {
                    out.push((id, completed));
                }
            }
        }
    }

    /// Blocks until at least one of `link_ids` has a queued completion.
    pub(crate) fn wait_ready(&self, link_ids: &[u64]) {
        let mut state = lock_unpoisoned(&self.state);
        loop {
            let any_ready = link_ids.iter().any(|&id| {
                state
                    .queues
                    .get(id as usize)
                    .and_then(Option::as_ref)
                    .is_some_and(|queue| !queue.is_empty())
            });
            if any_ready {
                return;
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

// ---------------------------------------------------------------------------
// Worker pool
// ---------------------------------------------------------------------------

struct PoolShared {
    queue: Mutex<VecDeque<Job>>,
    job_ready: Condvar,
    shutdown: AtomicBool,
    backend: Arc<dyn BlockBackend>,
    link_id: u64,
}

/// Per-link pool of worker threads.
pub(crate) struct WorkerPool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    /// Spawns `workers` threads for `link_id`. On failure, already-spawned
    /// workers are shut down and joined before returning the error.
    pub(crate) fn spawn(
        backend: Arc<dyn BlockBackend>,
        link_id: u64,
        workers: usize,
    ) -> io::Result<Self> {
        debug_assert!(workers >= 1);
        let shared = Arc::new(PoolShared {
            queue: Mutex::new(VecDeque::new()),
            job_ready: Condvar::new(),
            shutdown: AtomicBool::new(false),
            backend,
            link_id,
        });
        let mut handles: Vec<JoinHandle<()>> = Vec::with_capacity(workers);
        for worker_index in 0..workers {
            let worker_shared = Arc::clone(&shared);
            let spawned = std::thread::Builder::new()
                .name(format!("loki-io-{link_id}-w{worker_index}"))
                .stack_size(WORKER_STACK_SIZE)
                .spawn(move || worker_loop(worker_shared));
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    let mut partial = Self { shared, handles };
                    partial.shutdown();
                    return Err(err);
                }
            }
        }
        Ok(Self { shared, handles })
    }

    /// Enqueues jobs and wakes idle workers. The caller must not submit after
    /// `shutdown` has been requested.
    pub(crate) fn submit(&self, jobs: &mut Vec<Job>) {
        if jobs.is_empty() {
            return;
        }
        {
            let mut queue = lock_unpoisoned(&self.shared.queue);
            queue.extend(jobs.drain(..));
        }
        self.shared.job_ready.notify_all();
    }

    /// Signals shutdown and joins every worker. Queued jobs are still drained
    /// (workers check the queue before the shutdown flag), so in-flight
    /// buffers always reach the hub and are released deterministically.
    pub(crate) fn shutdown(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        // Acquire the queue lock so a worker cannot be between its emptiness
        // check and `wait` when we notify.
        {
            let _queue = lock_unpoisoned(&self.shared.queue);
        }
        self.shared.job_ready.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop(shared: Arc<PoolShared>) {
    loop {
        let job = {
            let mut queue = lock_unpoisoned(&shared.queue);
            loop {
                if let Some(job) = queue.pop_front() {
                    break Some(job);
                }
                if shared.shutdown.load(Ordering::SeqCst) {
                    break None;
                }
                queue = shared
                    .job_ready
                    .wait(queue)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        };
        let Some(job) = job else {
            break;
        };
        let completed = execute_job(&*shared.backend, job);
        hub().push(shared.link_id, completed);
    }
}

/// Runs one backend request. Backend panics are caught and reported as an
/// `IoError` status so a faulty backend cannot strand `finish_batches` waiting
/// for a completion that never arrives (in unwind-enabled builds).
fn execute_job(backend: &dyn BlockBackend, job: Job) -> Completed {
    let Job {
        index,
        abs_block,
        op,
        mut buffer,
    } = job;
    let outcome = catch_unwind(AssertUnwindSafe(|| match op {
        Operation::Read => backend.read_at(abs_block, &mut buffer),
        Operation::Write => backend.write_at(abs_block, &buffer),
    }));
    let status = match outcome {
        Ok(Ok(())) => IoStatus::Success,
        Ok(Err(err)) => IoStatus::from(err),
        Err(payload) => IoStatus::IoError {
            os_code: None,
            message: format!(
                "backend panicked during {op}: {}",
                panic_message(payload.as_ref())
            ),
        },
    };
    Completed {
        index,
        buffer,
        status,
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    if let Some(message) = payload.downcast_ref::<&'static str>() {
        message
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.as_str()
    } else {
        "unknown panic payload"
    }
}
