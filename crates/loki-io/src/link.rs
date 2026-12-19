//! Links and the two-stage batched wave engine (`submit_batches` /
//! `finish_batches`).
//!
//! # MFlashKV model, adapted to safe Rust on Windows
//!
//! An [`IoLink`] is the host-side analogue of an MFlashKV storage link: it
//! binds one [`BlockBackend`] handle, a base block offset (`first_block`) and
//! a queue depth, and owns a small pool of worker threads that execute
//! positional block I/O. Each link is independent: its own queue, workers,
//! block range and in-flight state.
//!
//! A batch is an [`IoBatch`]: `capacity` request slots (`block` + 4 KiB
//! buffer), an active `count`, and a `results` array with one [`IoStatus`] per
//! slot. Batches are reused across rounds (replay) without reallocating.
//!
//! ## Two-stage execution
//!
//! * [`submit_batches`] launches each participating link's **first wave** —
//!   up to `wave_slots = max(queue_depth - 1, 1)` valid requests — on its
//!   worker pool, marks those slots [`IoStatus::Pending`], and returns
//!   immediately so the caller can overlap independent work with I/O.
//! * [`finish_batches`] waits for each in-flight wave, records the final
//!   statuses, then launches the next wave for every link that still has
//!   active requests, repeating until every link is done. Waves of different
//!   links progress concurrently inside one `finish_batches` call.
//!
//! ## Wave semantics
//!
//! * One queue slot is reserved (mirroring MFlashKV's depth−1 usable
//!   window): with `queue_depth = d`, a wave contains at most
//!   `max(d - 1, 1)` valid requests. `queue_depth = 1` therefore runs strictly
//!   one request per wave.
//! * Within a link, waves are synchronous: wave `k + 1` is launched only after
//!   every request of wave `k` has completed.
//! * A wave is filled by scanning `items[next..count]` in index order: valid
//!   requests (buffer exactly one 4 KiB block, block inside the link range)
//!   are moved into worker jobs and marked `Pending`; invalid requests are
//!   skipped, left `NotCompleted` with their buffer untouched, and do not
//!   consume a wave slot.
//! * If any request in a wave ends in [`IoStatus::IoError`], the remaining
//!   waves of that link are **not** launched: requests from earlier waves keep
//!   their completed statuses, requests of the failing wave keep their
//!   individual statuses (`Success` or `IoError`), and every request that was
//!   never submitted stays `NotCompleted`. Other links are unaffected.
//! * Invalid requests (`buffer.blocks() != 1`, or `block >= link.block_count()`)
//!   never reach the backend and stay `NotCompleted`; they do not stop later
//!   waves.
//!
//! ## Batch-level rules
//!
//! * `count == 0`: the link stays idle, no I/O is issued and results are left
//!   untouched.
//! * `count > capacity`: the batch is rejected without issuing I/O and every
//!   entry of `results[0..capacity]` is set to `NotCompleted`.
//! * Otherwise `results[0..capacity]` is cleared to `NotCompleted` when the
//!   batch is submitted; slots `>= count` therefore read `NotCompleted`.
//!
//! Host-level misuse (mismatched slice lengths, submitting a busy link or
//! batch, finishing with the wrong operation/batch/link) is reported as an
//! [`EngineError`] before anything is launched or awaited. Finishing an idle
//! link/batch pair is a valid no-op.

use std::fmt;
use std::io;
use std::sync::Arc;

use crate::backend::BlockBackend;
use crate::batch::{FlightTag, IoBatch};
use crate::pool::{hub, Completed, Job, WorkerPool};
use crate::status::{IoStatus, Operation};

/// Default upper bound on worker threads per link.
///
/// The actual worker count is `min(DEFAULT_MAX_WORKERS, wave_slots)` unless
/// [`IoLink::with_workers`] overrides it. Each worker issues one synchronous
/// positional I/O call at a time; with [`AlignedFile`](crate::AlignedFile)'s
/// per-caller handle pool these calls overlap on the device, so the worker
/// count is the link's real outstanding-request limit on Windows.
///
/// 32 was chosen from the release benchmark on a local NVMe drive
/// (`examples/bench.rs`): it is enough to saturate a `queue_depth = 64` link
/// and leaves headroom for `queue_depth = 256`. Very high queue depths can
/// pass `64` to [`IoLink::with_workers`] for additional throughput; the
/// per-call handle pool grows only as far as there are concurrent calls.
pub const DEFAULT_MAX_WORKERS: usize = 32;

/// Number of requests a link can keep in flight in one wave for a given queue
/// depth: `max(queue_depth - 1, 1)`.
pub fn wave_slots_for(queue_depth: usize) -> usize {
    if queue_depth <= 1 {
        1
    } else {
        queue_depth - 1
    }
}

/// Error returned by [`IoLink::new`] / [`IoLink::with_workers`].
#[derive(Debug)]
pub enum LinkError {
    /// `queue_depth` was 0; a link needs a depth of at least 1.
    ZeroQueueDepth,
    /// `max_workers` was 0; a link needs at least one worker thread.
    ZeroWorkers,
    /// The operating system refused to spawn a worker thread.
    SpawnWorkers(io::Error),
}

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LinkError::ZeroQueueDepth => f.write_str("queue depth must be at least 1"),
            LinkError::ZeroWorkers => f.write_str("worker count must be at least 1"),
            LinkError::SpawnWorkers(err) => write!(f, "failed to spawn I/O worker thread: {err}"),
        }
    }
}

impl std::error::Error for LinkError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LinkError::SpawnWorkers(err) => Some(err),
            _ => None,
        }
    }
}

/// Why [`finish_batches`] rejected the link/batch pairing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightMismatchReason {
    /// The batch is in flight with a different [`Operation`] than the one
    /// passed to `finish_batches`.
    OperationMismatch,
    /// The link is in flight with a different batch (or the batch with a
    /// different link) than the one paired at this index.
    WrongBatchOrLink,
    /// The link has in-flight work but the paired batch is idle.
    LinkInFlightBatchIdle,
    /// The batch is in flight but the paired link is idle.
    BatchInFlightLinkIdle,
}

impl fmt::Display for FlightMismatchReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            FlightMismatchReason::OperationMismatch => {
                "operation does not match the in-flight batch"
            }
            FlightMismatchReason::WrongBatchOrLink => {
                "batch is in flight with a different link or batch"
            }
            FlightMismatchReason::LinkInFlightBatchIdle => {
                "link is in flight but the paired batch is idle"
            }
            FlightMismatchReason::BatchInFlightLinkIdle => {
                "batch is in flight but the paired link is idle"
            }
        })
    }
}

/// Host-level error from [`submit_batches`] / [`finish_batches`].
///
/// Per-request I/O failures are never reported here; they appear in the
/// batch's [`IoStatus`] array. `EngineError` is reserved for API misuse, and
/// when it is returned no link or batch in the call has been modified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    /// `links.len() != batches.len()`.
    LengthMismatch {
        /// Number of links passed.
        links: usize,
        /// Number of batches passed.
        batches: usize,
    },
    /// [`submit_batches`] was called while `links[index]` still has an
    /// unfinished flight (call [`finish_batches`] first).
    LinkBusy {
        /// Index of the busy link.
        index: usize,
    },
    /// [`submit_batches`] was called while `batches[index]` is still in flight
    /// on some link.
    BatchBusy {
        /// Index of the busy batch.
        index: usize,
    },
    /// [`finish_batches`] was called with a batch/link/operation that does not
    /// match what was submitted at `index`.
    FlightMismatch {
        /// Index of the mismatching pair.
        index: usize,
        /// What exactly did not match.
        reason: FlightMismatchReason,
    },
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::LengthMismatch { links, batches } => write!(
                f,
                "links/batches length mismatch: {} link(s) vs {} batch(es)",
                links, batches
            ),
            EngineError::LinkBusy { index } => {
                write!(f, "link at index {index} already has an in-flight batch")
            }
            EngineError::BatchBusy { index } => {
                write!(f, "batch at index {index} is already in flight")
            }
            EngineError::FlightMismatch { index, reason } => {
                write!(f, "flight mismatch at index {index}: {reason}")
            }
        }
    }
}

impl std::error::Error for EngineError {}

/// Per-link in-flight bookkeeping, moved out while a wave is being launched.
struct LinkFlight {
    batch_id: u64,
    op: Operation,
    count: usize,
    next_index: usize,
    /// Jobs of the current wave not yet collected from the hub.
    remaining: usize,
    /// Set when any collected completion of the current wave is an `IoError`.
    wave_failed: bool,
}

/// One storage link: a backend handle, a block range, a queue depth and a
/// worker pool, mirroring an MFlashKV link.
///
/// The link covers request blocks `0..block_count()` where
/// `block_count() = backend.block_count() - first_block` (saturating).
/// Request block `b` addresses absolute backend block `first_block + b`.
///
/// See the [module documentation](self) for the complete batch semantics.
pub struct IoLink {
    id: u64,
    backend: Arc<dyn BlockBackend>,
    first_block: u64,
    block_count: u64,
    queue_depth: usize,
    wave_slots: usize,
    worker_count: usize,
    pool: WorkerPool,
    flight: Option<LinkFlight>,
}

impl fmt::Debug for IoLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IoLink")
            .field("id", &self.id)
            .field("backend", &self.backend.describe())
            .field("first_block", &self.first_block)
            .field("block_count", &self.block_count)
            .field("queue_depth", &self.queue_depth)
            .field("wave_slots", &self.wave_slots)
            .field("worker_count", &self.worker_count)
            .field("in_flight", &self.flight.is_some())
            .finish()
    }
}

impl IoLink {
    /// Creates a link over `backend` starting at absolute block
    /// `first_block`, with the given `queue_depth`, using up to
    /// [`DEFAULT_MAX_WORKERS`] worker threads.
    ///
    /// The worker pool is spawned here, so this returns [`LinkError`] if
    /// `queue_depth == 0` or thread creation fails.
    pub fn new(
        backend: Arc<dyn BlockBackend>,
        first_block: u64,
        queue_depth: usize,
    ) -> Result<Self, LinkError> {
        Self::with_workers(backend, first_block, queue_depth, DEFAULT_MAX_WORKERS)
    }

    /// Like [`IoLink::new`] but with an explicit upper bound on worker
    /// threads. The actual count is `max_workers.min(wave_slots)` (at least
    /// 1), because extra threads beyond the wave size could never be busy.
    pub fn with_workers(
        backend: Arc<dyn BlockBackend>,
        first_block: u64,
        queue_depth: usize,
        max_workers: usize,
    ) -> Result<Self, LinkError> {
        if queue_depth == 0 {
            return Err(LinkError::ZeroQueueDepth);
        }
        if max_workers == 0 {
            return Err(LinkError::ZeroWorkers);
        }
        let wave_slots = wave_slots_for(queue_depth);
        let worker_count = max_workers.min(wave_slots);
        let block_count = backend.block_count().saturating_sub(first_block);
        let hub = hub();
        let id = hub.register_link();
        match WorkerPool::spawn(Arc::clone(&backend), id, worker_count) {
            Ok(pool) => Ok(Self {
                id,
                backend,
                first_block,
                block_count,
                queue_depth,
                wave_slots,
                worker_count,
                pool,
                flight: None,
            }),
            Err(err) => {
                hub.remove_link(id);
                Err(LinkError::SpawnWorkers(err))
            }
        }
    }

    /// Unique process-wide id of this link.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The backend this link issues I/O against.
    pub fn backend(&self) -> &Arc<dyn BlockBackend> {
        &self.backend
    }

    /// Absolute backend block corresponding to request block 0.
    pub fn first_block(&self) -> u64 {
        self.first_block
    }

    /// Number of blocks addressable by this link (`0..block_count()`).
    pub fn block_count(&self) -> u64 {
        self.block_count
    }

    /// Configured queue depth (`>= 1`).
    pub fn queue_depth(&self) -> usize {
        self.queue_depth
    }

    /// Maximum requests in flight per wave: `max(queue_depth - 1, 1)`.
    pub fn wave_slots(&self) -> usize {
        self.wave_slots
    }

    /// Number of worker threads serving this link.
    pub fn worker_count(&self) -> usize {
        self.worker_count
    }

    /// `true` between `submit_batches` and `finish_batches` for this link.
    pub fn is_in_flight(&self) -> bool {
        self.flight.is_some()
    }

    /// Translates a link-relative request block into an absolute backend
    /// block, or `None` if it is outside the link's range.
    pub fn absolute_block(&self, block: u64) -> Option<u64> {
        if block < self.block_count {
            Some(self.first_block + block)
        } else {
            None
        }
    }
}

impl Drop for IoLink {
    fn drop(&mut self) {
        // Wait for workers (draining queued jobs so no thread outlives the
        // link), then unregister the completion queue. Dropping a link while
        // a batch is in flight abandons the in-flight buffers: they are freed
        // with the leftover completions and the batch's slots keep their
        // empty placeholders. A blocking OS call cannot be cancelled, so this
        // waits for the wave currently being executed by the workers.
        self.pool.shutdown();
        hub().remove_link(self.id);
    }
}

/// Launches the next wave of `batch` on `link`.
///
/// Scans `items[flight.next_index..flight.count]` in order, moving every
/// valid request's buffer into a worker job (leaving the empty placeholder
/// and marking the slot `Pending`) until `wave_slots` jobs have been created
/// or the active range ends. Invalid requests are skipped and left
/// `NotCompleted` with their buffers untouched. Returns the number of jobs
/// launched and stores it in `flight.remaining`.
fn launch_wave(
    link: &IoLink,
    flight: &mut LinkFlight,
    batch: &mut IoBatch,
    op: Operation,
) -> usize {
    let mut jobs: Vec<Job> = Vec::new();
    while jobs.len() < link.wave_slots && flight.next_index < flight.count {
        let index = flight.next_index;
        flight.next_index += 1;
        let item = &mut batch.items[index];
        if item.buffer.blocks() != 1 {
            // Invalid buffer length: not submitted, stays NotCompleted.
            continue;
        }
        let Some(abs_block) = link.absolute_block(item.block) else {
            // Block outside the link range: not submitted, stays NotCompleted.
            continue;
        };
        // Move ownership of the buffer into the job; the batch slot keeps an
        // empty placeholder until finish_batches restores the buffer.
        let buffer = std::mem::take(&mut item.buffer);
        batch.results[index] = IoStatus::Pending;
        jobs.push(Job {
            index,
            abs_block,
            op,
            buffer,
        });
    }
    let launched = jobs.len();
    if launched > 0 {
        link.pool.submit(&mut jobs);
    }
    flight.remaining = launched;
    launched
}

/// Two-stage batch execution, stage 1: launch the first wave.
///
/// `links[i]` is paired with `batches[i]`. For every pair:
///
/// * `count == 0`: the link stays idle, nothing is submitted, results are
///   untouched.
/// * `count > capacity`: the batch is rejected; no I/O is submitted and
///   `results[0..capacity]` becomes `NotCompleted`.
/// * otherwise: `results[0..capacity]` is reset to `NotCompleted`, the first
///   wave (up to `link.wave_slots()` valid requests from `items[0..count]`)
///   is handed to the link's workers and marked `Pending`. The call returns
///   without waiting for any I/O, so the caller can do independent work before
///   calling [`finish_batches`].
///
/// # Errors
///
/// Returns an [`EngineError`] without modifying any link or batch if the slice
/// lengths differ, or if any link still has an unfinished flight
/// ([`EngineError::LinkBusy`]) or any batch is already in flight
/// ([`EngineError::BatchBusy`]).
///
/// # Paired call
///
/// Every successful non-idle `submit_batches(links, batches, op)` must be
/// followed by `finish_batches(links, batches, op)` with the same slices and
/// operation before reusing the links or batches (or drop the link, which
/// waits for workers).
pub fn submit_batches(
    links: &mut [IoLink],
    batches: &mut [IoBatch],
    operation: Operation,
) -> Result<(), EngineError> {
    if links.len() != batches.len() {
        return Err(EngineError::LengthMismatch {
            links: links.len(),
            batches: batches.len(),
        });
    }
    // Validate all pairs before mutating anything.
    for (index, (link, batch)) in links.iter().zip(batches.iter()).enumerate() {
        if link.flight.is_some() {
            return Err(EngineError::LinkBusy { index });
        }
        if batch.flight.is_some() {
            return Err(EngineError::BatchBusy { index });
        }
    }
    for (link, batch) in links.iter_mut().zip(batches.iter_mut()) {
        if batch.count == 0 {
            // A zero count leaves its link idle; statuses are untouched.
            continue;
        }
        if u64::from(batch.count) > batch.capacity() as u64 {
            // Rejected batch: no requests, results within capacity cleared.
            batch.results.fill(IoStatus::NotCompleted);
            continue;
        }
        // Fresh run: clear every status within capacity to NotCompleted.
        // Valid requests of the first wave become Pending in launch_wave.
        batch.results.fill(IoStatus::NotCompleted);
        // `count <= capacity`, so the u32 count fits in usize.
        let count = batch.count as usize;
        let mut flight = LinkFlight {
            batch_id: batch.id,
            op: operation,
            count,
            next_index: 0,
            remaining: 0,
            wave_failed: false,
        };
        batch.flight = Some(FlightTag {
            link_id: link.id,
            op: operation,
        });
        launch_wave(link, &mut flight, batch, operation);
        link.flight = Some(flight);
    }
    Ok(())
}

/// Single-link convenience wrapper around [`submit_batches`].
pub fn submit_batch(
    link: &mut IoLink,
    batch: &mut IoBatch,
    operation: Operation,
) -> Result<(), EngineError> {
    submit_batches(
        std::slice::from_mut(link),
        std::slice::from_mut(batch),
        operation,
    )
}

/// Two-stage batch execution, stage 2: complete all launched waves.
///
/// Must be paired with a previous [`submit_batches`] using the same
/// `links`/`batches` slices and `operation`. For every link whose batch is in
/// flight:
///
/// 1. wait for all requests of the current wave to complete, move each
///    buffer back into its batch slot and write the final status
///    (`Success` or `IoError`);
/// 2. if any request of that wave failed with `IoError`, stop scheduling this
///    link: remaining requests stay `NotCompleted`;
/// 3. otherwise launch the next wave (up to `wave_slots` valid requests) and
///    repeat until no active request is left.
///
/// Waves of different links are interleaved: a link waiting for I/O never
/// blocks another link from launching its next wave, and workers of all links
/// run concurrently. Idle link/batch pairs (zero count, rejected count,
/// never submitted, or already finished) are a no-op.
///
/// # Errors
///
/// Returns an [`EngineError`] before waiting on anything if the slice lengths
/// differ, or if a pair is inconsistent (batch submitted with another link or
/// operation, link in flight with another batch, or only one side in flight).
/// On error nothing is modified, so the call can be retried with the correct
/// pairing.
pub fn finish_batches(
    links: &mut [IoLink],
    batches: &mut [IoBatch],
    operation: Operation,
) -> Result<(), EngineError> {
    if links.len() != batches.len() {
        return Err(EngineError::LengthMismatch {
            links: links.len(),
            batches: batches.len(),
        });
    }
    // Validate every pairing up front (atomic with respect to host errors).
    for (index, (link, batch)) in links.iter().zip(batches.iter()).enumerate() {
        match (&link.flight, &batch.flight) {
            (None, None) => {}
            (Some(link_flight), Some(batch_flight)) => {
                if link_flight.batch_id != batch.id || batch_flight.link_id != link.id {
                    return Err(EngineError::FlightMismatch {
                        index,
                        reason: FlightMismatchReason::WrongBatchOrLink,
                    });
                }
                if link_flight.op != operation || batch_flight.op != operation {
                    return Err(EngineError::FlightMismatch {
                        index,
                        reason: FlightMismatchReason::OperationMismatch,
                    });
                }
            }
            (Some(_), None) => {
                return Err(EngineError::FlightMismatch {
                    index,
                    reason: FlightMismatchReason::LinkInFlightBatchIdle,
                });
            }
            (None, Some(_)) => {
                return Err(EngineError::FlightMismatch {
                    index,
                    reason: FlightMismatchReason::BatchInFlightLinkIdle,
                });
            }
        }
    }

    let active: Vec<usize> = links
        .iter()
        .enumerate()
        .filter_map(|(index, link)| link.flight.is_some().then_some(index))
        .collect();
    if active.is_empty() {
        return Ok(());
    }
    let active_ids: Vec<u64> = active.iter().map(|&index| links[index].id).collect();
    let hub = hub();
    let mut ready: Vec<(u64, Completed)> = Vec::new();

    loop {
        // Collect every completion that has arrived for our links.
        ready.clear();
        hub.take_ready(&active_ids, &mut ready);
        for (link_id, completed) in ready.drain(..) {
            let link_index = active
                .iter()
                .copied()
                .find(|&index| links[index].id == link_id)
                .expect("completion for a link outside this finish call");
            let link = &mut links[link_index];
            let batch = &mut batches[link_index];
            let flight = link
                .flight
                .as_mut()
                .expect("active link must still have a flight");
            let Completed {
                index,
                buffer,
                status,
            } = completed;
            debug_assert_eq!(flight.op, operation);
            debug_assert!(
                index < flight.count,
                "completion index {index} outside active count {}",
                flight.count
            );
            if status.is_error() {
                flight.wave_failed = true;
            }
            // Restore the buffer (with read data) into its slot and publish
            // the final per-request status.
            debug_assert!(
                batch.items[index].buffer.is_empty(),
                "in-flight batch slot should hold the empty placeholder"
            );
            batch.items[index].buffer = buffer;
            batch.results[index] = status;
            flight.remaining = flight
                .remaining
                .checked_sub(1)
                .expect("more completions than launched jobs");
        }

        // Advance every link whose current wave has fully completed.
        let mut pending_any = false;
        for &index in &active {
            let remaining = match links[index].flight.as_ref() {
                Some(flight) => flight.remaining,
                None => continue, // already finished earlier in this call
            };
            if remaining > 0 {
                pending_any = true;
                continue;
            }
            let mut flight = links[index]
                .flight
                .take()
                .expect("flight presence checked above");
            let batch = &mut batches[index];
            if flight.wave_failed {
                // Halt this link: later waves are never submitted and keep
                // NotCompleted; completed waves and this wave's statuses stay.
                batch.flight = None;
                continue;
            }
            flight.wave_failed = false;
            let launched = launch_wave(&links[index], &mut flight, batch, operation);
            if launched == 0 {
                // No valid requests left: the batch has fully completed.
                debug_assert_eq!(flight.next_index, flight.count);
                batch.flight = None;
            } else {
                pending_any = true;
                links[index].flight = Some(flight);
            }
        }
        if !pending_any {
            break;
        }
        // Sleep until any active link publishes a completion.
        hub.wait_ready(&active_ids);
    }
    Ok(())
}

/// Single-link convenience wrapper around [`finish_batches`].
pub fn finish_batch(
    link: &mut IoLink,
    batch: &mut IoBatch,
    operation: Operation,
) -> Result<(), EngineError> {
    finish_batches(
        std::slice::from_mut(link),
        std::slice::from_mut(batch),
        operation,
    )
}
