//! Two-stage batched wave engine over [`OverlappedFile`] (`OverlappedLink`).
//!
//! [`OverlappedLink`] exposes the same [`IoBatch`] semantics and wave rules as
//! [`IoLink`](crate::IoLink) (queue depth, `wave_slots = max(depth - 1, 1)`,
//! per-slot [`IoStatus`], replay, invalid-request skipping and failure
//! halting), but executes each wave through [`OverlappedFile::submit`] instead
//! of a pool of blocking worker threads:
//!
//! * Stage 1 ([`submit_overlapped_batches`] / [`OverlappedLink::submit_batch`])
//!   moves the valid single-block buffers of the first wave into one
//!   [`OverlappedBatch`] (all requests are queued on the completion port in
//!   one call) and returns immediately without spawning or waking any thread.
//! * Stage 2 ([`finish_overlapped_batches`] / [`OverlappedLink::finish_batch`])
//!   collects wave completions (non-blocking `poll` across all participating
//!   links, blocking `wait` when nothing is ready), restores buffers and
//!   statuses, and launches the next wave until done.
//!
//! Because the wave sizes, validation and error rules are identical to
//! [`IoLink`], a test backend or batch can be driven through either engine.
//! On non-Windows targets (or when IOCP setup falls back) [`OverlappedFile`]
//! executes the submitted wave inline; the wave results are identical, only
//! the overlap is lost.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::batch::{FlightTag, IoBatch};
use crate::link::{wave_slots_for, EngineError, FlightMismatchReason, LinkError};
use crate::overlapped::{OverlappedBatch, OverlappedFile, OverlappedRequest};
use crate::status::{IoStatus, Operation};

/// Per-link in-flight bookkeeping for [`OverlappedLink`].
struct OverlappedFlight {
    batch_id: u64,
    op: Operation,
    count: usize,
    next_index: usize,
    /// Current wave's overlapped batch, if one is in flight.
    wave: Option<OverlappedBatch>,
    /// Number of jobs launched in the current wave.
    remaining: usize,
    /// Set when any collected completion of the current wave is an `IoError`.
    wave_failed: bool,
}

/// One storage link driven by Windows overlapped I/O / IOCP instead of
/// blocking worker threads.
///
/// Covers request blocks `0..block_count()` relative to `first_block`, exactly
/// like [`IoLink`](crate::IoLink). See the [module documentation](self) for
/// the wave semantics and the pairing rules.
pub struct OverlappedLink {
    id: u64,
    file: Arc<OverlappedFile>,
    first_block: u64,
    block_count: u64,
    queue_depth: usize,
    wave_slots: usize,
    flight: Option<OverlappedFlight>,
}

static NEXT_LINK_ID: AtomicU64 = AtomicU64::new(1);

impl fmt::Debug for OverlappedLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OverlappedLink")
            .field("id", &self.id)
            .field("file", &self.file)
            .field("first_block", &self.first_block)
            .field("block_count", &self.block_count)
            .field("queue_depth", &self.queue_depth)
            .field("wave_slots", &self.wave_slots)
            .field("native_iocp", &self.file.is_native_iocp())
            .field("in_flight", &self.flight.is_some())
            .finish()
    }
}

impl OverlappedLink {
    /// Creates a link over `file` starting at absolute block `first_block`
    /// with the given `queue_depth` (`>= 1`).
    ///
    /// No threads are spawned; `Err(LinkError::ZeroQueueDepth)` is returned for
    /// `queue_depth == 0`.
    pub fn new(
        file: Arc<OverlappedFile>,
        first_block: u64,
        queue_depth: usize,
    ) -> Result<Self, LinkError> {
        if queue_depth == 0 {
            return Err(LinkError::ZeroQueueDepth);
        }
        let wave_slots = wave_slots_for(queue_depth);
        let block_count = file.block_count().saturating_sub(first_block);
        // Keep ids disjoint from IoLink hub ids (which are small integers).
        let id = (1u64 << 63) | NEXT_LINK_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            id,
            file,
            first_block,
            block_count,
            queue_depth,
            wave_slots,
            flight: None,
        })
    }

    /// Unique id of this link.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The overlapped container file this link issues I/O against.
    pub fn file(&self) -> &Arc<OverlappedFile> {
        &self.file
    }

    /// Absolute container block corresponding to request block 0.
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

    /// `true` between submit and finish for this link.
    pub fn is_in_flight(&self) -> bool {
        self.flight.is_some()
    }

    /// Translates a link-relative request block into an absolute container
    /// block, or `None` if it is outside the link's range.
    pub fn absolute_block(&self, block: u64) -> Option<u64> {
        if block < self.block_count {
            Some(self.first_block + block)
        } else {
            None
        }
    }

    /// Single-link convenience wrapper around [`submit_overlapped_batches`].
    pub fn submit_batch(
        &mut self,
        batch: &mut IoBatch,
        operation: Operation,
    ) -> Result<(), EngineError> {
        submit_overlapped_batches(
            std::slice::from_mut(self),
            std::slice::from_mut(batch),
            operation,
        )
    }

    /// Single-link convenience wrapper around [`finish_overlapped_batches`].
    pub fn finish_batch(
        &mut self,
        batch: &mut IoBatch,
        operation: Operation,
    ) -> Result<(), EngineError> {
        finish_overlapped_batches(
            std::slice::from_mut(self),
            std::slice::from_mut(batch),
            operation,
        )
    }
}

/// Launches the next wave of `batch` on `link` through one overlapped batch.
fn launch_wave(
    link: &OverlappedLink,
    flight: &mut OverlappedFlight,
    batch: &mut IoBatch,
    op: Operation,
) -> usize {
    let mut requests: Vec<OverlappedRequest> = Vec::new();
    while requests.len() < link.wave_slots && flight.next_index < flight.count {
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
        // Move ownership of the buffer into the overlapped request; the batch
        // slot keeps an empty placeholder until finish restores it.
        let buffer = std::mem::take(&mut item.buffer);
        batch.results[index] = IoStatus::Pending;
        requests.push(OverlappedRequest {
            index,
            first_block: abs_block,
            buffer,
        });
    }
    let launched = requests.len();
    if launched > 0 {
        flight.wave = Some(link.file.submit(op, requests));
    }
    flight.remaining = launched;
    launched
}

/// Two-stage overlapped batch execution, stage 1: launch the first wave.
///
/// Semantics match [`submit_batches`](crate::submit_batches): `links[i]` is
/// paired with `batches[i]`; zero counts leave the pair idle, counts above
/// capacity are rejected with `NotCompleted` statuses, and otherwise the first
/// wave of up to `link.wave_slots()` valid single-block requests is submitted
/// to each link's [`OverlappedFile`] and marked `Pending`. The call returns
/// without waiting for any I/O. Host-level misuse (length mismatch, busy link
/// or batch) returns an [`EngineError`] without modifying anything.
pub fn submit_overlapped_batches(
    links: &mut [OverlappedLink],
    batches: &mut [IoBatch],
    operation: Operation,
) -> Result<(), EngineError> {
    if links.len() != batches.len() {
        return Err(EngineError::LengthMismatch {
            links: links.len(),
            batches: batches.len(),
        });
    }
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
            continue;
        }
        if u64::from(batch.count) > batch.capacity() as u64 {
            batch.results.fill(IoStatus::NotCompleted);
            continue;
        }
        batch.results.fill(IoStatus::NotCompleted);
        let count = batch.count as usize;
        let mut flight = OverlappedFlight {
            batch_id: batch.id,
            op: operation,
            count,
            next_index: 0,
            wave: None,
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

/// Single-link convenience wrapper around [`submit_overlapped_batches`].
pub fn submit_overlapped_batch(
    link: &mut OverlappedLink,
    batch: &mut IoBatch,
    operation: Operation,
) -> Result<(), EngineError> {
    submit_overlapped_batches(
        std::slice::from_mut(link),
        std::slice::from_mut(batch),
        operation,
    )
}

/// Two-stage overlapped batch execution, stage 2: complete all launched waves.
///
/// Semantics match [`finish_batches`](crate::finish_batches): waits for each
/// in-flight wave, restores buffers with `Success`/`IoError` statuses, stops a
/// link whose wave contained an `IoError` (later requests stay `NotCompleted`,
/// other links continue) and launches the next wave otherwise. Waves of
/// different links are polled non-blockingly in one pass; only when no wave
/// has completed does the call block on one of the pending overlapped batches.
///
/// # Errors
///
/// Returns an [`EngineError`] before waiting on anything if the slice lengths
/// differ or a link/batch/operation pairing is inconsistent; on error nothing
/// is modified.
pub fn finish_overlapped_batches(
    links: &mut [OverlappedLink],
    batches: &mut [IoBatch],
    operation: Operation,
) -> Result<(), EngineError> {
    if links.len() != batches.len() {
        return Err(EngineError::LengthMismatch {
            links: links.len(),
            batches: batches.len(),
        });
    }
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
    // Maximum time to block on one link's completion port before re-polling
    // every active link. Keeps a slow link's outstanding wave from stalling
    // faster links' later waves while still sleeping when there is no work.
    const WAVE_WAIT_SLICE_MS: u32 = 1;
    let mut relaunch: Vec<usize> = Vec::with_capacity(active.len());
    let mut wait_cursor = 0usize;
    loop {
        let mut any_completed = false;
        let mut pending_any = false;
        relaunch.clear();

        // Phase 1: reap whatever has completed on every active link.
        for &index in &active {
            let Some(flight) = links[index].flight.as_mut() else {
                continue;
            };
            let done = match flight.wave.as_mut() {
                Some(wave) => wave.poll(),
                None => true,
            };
            if !done {
                pending_any = true;
                continue;
            }
            let batch = &mut batches[index];
            if let Some(wave) = flight.wave.take() {
                let completions = wave.into_completions();
                debug_assert_eq!(flight.op, operation);
                for completed in completions {
                    debug_assert!(
                        completed.index < flight.count,
                        "completion index {} outside active count {}",
                        completed.index,
                        flight.count
                    );
                    if completed.status.is_error() {
                        flight.wave_failed = true;
                    }
                    debug_assert!(
                        batch.items[completed.index].buffer.is_empty(),
                        "in-flight batch slot should hold the empty placeholder"
                    );
                    batch.items[completed.index].buffer = completed.buffer;
                    batch.results[completed.index] = completed.status;
                    flight.remaining = flight
                        .remaining
                        .checked_sub(1)
                        .expect("more completions than launched jobs");
                }
                debug_assert_eq!(flight.remaining, 0);
                any_completed = true;
            }
            if flight.wave_failed {
                // Halt this link: later requests stay NotCompleted.
                links[index].flight = None;
                batches[index].flight = None;
            } else {
                relaunch.push(index);
            }
        }

        // Phase 2: launch the next wave (or retire the batch) for links whose
        // wave has completed cleanly.
        for &index in &relaunch {
            let mut flight = links[index]
                .flight
                .take()
                .expect("relaunch index must have a flight");
            let batch = &mut batches[index];
            flight.wave_failed = false;
            let launched = launch_wave(&links[index], &mut flight, batch, operation);
            if launched == 0 {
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
        if any_completed {
            continue;
        }
        // No wave completed in this pass: all `OverlappedFile` engines share
        // one process-wide completion port, so waiting on any pending wave's
        // batch blocks on that port and wakes as soon as *any* link's
        // completion arrives (the packet is routed to its owning batch by the
        // engine id in the completion key). Then loop to re-poll every link so
        // whichever link made progress launches its next wave immediately
        // without waiting for slower links.
        let link_count = active.len();
        let mut waited = false;
        for step in 0..link_count {
            let slot = (wait_cursor + step) % link_count;
            let index = active[slot];
            if let Some(wave) = links[index]
                .flight
                .as_mut()
                .and_then(|flight| flight.wave.as_mut())
            {
                wave.pump_wait(WAVE_WAIT_SLICE_MS);
                wait_cursor = (slot + 1) % link_count;
                waited = true;
                break;
            }
        }
        if !waited {
            // `pending_any` guarantees a pending wave; defensive break only.
            break;
        }
    }
    Ok(())
}

/// Single-link convenience wrapper around [`finish_overlapped_batches`].
pub fn finish_overlapped_batch(
    link: &mut OverlappedLink,
    batch: &mut IoBatch,
    operation: Operation,
) -> Result<(), EngineError> {
    finish_overlapped_batches(
        std::slice::from_mut(link),
        std::slice::from_mut(batch),
        operation,
    )
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::buffer::AlignedBuffer;
    use crate::overlapped::{OverlappedFile, OverlappedRequest};
    use crate::status::IoStatus;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    struct TempPath(PathBuf);

    impl TempPath {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join("loki-io-overlapped-link-tests");
            std::fs::create_dir_all(&dir).expect("create temp dir");
            let unique = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("{tag}-{}-{unique}.bin", std::process::id()));
            let _ = std::fs::remove_file(&path);
            Self(path)
        }
    }

    impl Drop for TempPath {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Writes real (non-zero) data with unbuffered multi-block writes so
    /// subsequent reads do not take NTFS's zero-fill fast path for unwritten
    /// regions.
    fn write_pattern(file: &OverlappedFile, blocks: u64) {
        const CHUNK_BLOCKS: usize = 64;
        let mut pattern = AlignedBuffer::new_blocks(CHUNK_BLOCKS);
        pattern.fill(0x5A);
        let mut requests = Vec::new();
        let mut first = 0u64;
        let mut index = 0usize;
        while first < blocks {
            let len = (blocks - first).min(CHUNK_BLOCKS as u64) as usize;
            let buffer = if len == CHUNK_BLOCKS {
                pattern.clone()
            } else {
                let mut tail = AlignedBuffer::new_blocks(len);
                tail.fill(0x5A);
                tail
            };
            requests.push(OverlappedRequest {
                index,
                first_block: first,
                buffer,
            });
            first += len as u64;
            index += 1;
        }
        let completions = file.submit(Operation::Write, requests).into_completions();
        assert!(completions.iter().all(|c| c.status == IoStatus::Success));
    }

    /// Regression test for the multi-link scheduler: while a slow link's wave
    /// is still pending, a fast link on another file must keep completing and
    /// relaunching its short waves. The slow engine's completion delivery is
    /// artificially delayed (via a `cfg(test)` hook that holds its packets
    /// without blocking the shared completion port), and the test synchronizes
    /// on the fast engine's progress condvar rather than busy-yielding: once
    /// the fast link has delivered 10 completions, the slow link must still be
    /// pending; the test then releases the held completions so finish returns
    /// without waiting out the delay. The old scheduler blocked on the first
    /// pending link's whole wave, letting the fast link complete only its
    /// first wave in that window; the shared-port scheduler keeps relaunching
    /// it.
    #[test]
    fn finish_progresses_fast_link_while_slow_wave_pending() {
        const SLOW_REQS: usize = 255; // one full wave at queue_depth 256
        const SLOW_BLOCKS: u64 = 512;
        const FAST_REQS: usize = 30;
        const SLOW_DELAY_MS: u64 = 500;

        let slow_path = TempPath::new("slow");
        let fast_path = TempPath::new("fast");
        let slow_file = Arc::new(OverlappedFile::create(&slow_path.0, SLOW_BLOCKS).unwrap());
        let fast_file = Arc::new(OverlappedFile::create(&fast_path.0, 64).unwrap());
        assert!(slow_file.is_native_iocp());
        assert!(fast_file.is_native_iocp());
        write_pattern(&slow_file, SLOW_BLOCKS);
        write_pattern(&fast_file, 64);
        let slow_prefill_completed = slow_file.test_completed_ops();
        let slow_total_completed = slow_prefill_completed + SLOW_REQS as u64;
        let fast_prefill_completed = fast_file.test_completed_ops();
        // Hold slow-engine completion packets (no effect on fast) until the
        // test explicitly releases them.
        slow_file.test_set_completion_delay_ms(SLOW_DELAY_MS);

        let mut links = vec![
            OverlappedLink::new(Arc::clone(&slow_file), 0, 256).unwrap(),
            OverlappedLink::new(Arc::clone(&fast_file), 0, 2).unwrap(),
        ];
        assert_eq!(links[0].wave_slots(), 255);
        assert_eq!(links[1].wave_slots(), 1);

        let mut batches = vec![IoBatch::new(SLOW_REQS), IoBatch::new(FAST_REQS)];
        for i in 0..SLOW_REQS {
            batches[0].set_request(
                i,
                (i as u64 * 37) % SLOW_BLOCKS,
                AlignedBuffer::new_blocks(1),
            );
        }
        batches[0].set_count(SLOW_REQS as u32);
        for i in 0..FAST_REQS {
            batches[1].set_request(i, (i % 64) as u64, AlignedBuffer::new_blocks(1));
        }
        batches[1].set_count(FAST_REQS as u32);

        submit_overlapped_batches(&mut links, &mut batches, Operation::Read).unwrap();
        assert_eq!(batches[0].results()[0], IoStatus::Pending);
        assert_eq!(batches[1].results()[0], IoStatus::Pending);

        let fast_obs = Arc::clone(&fast_file);
        let slow_obs = Arc::clone(&slow_file);
        let (finish_result, batches, max_fast_while_slow) = std::thread::scope(|scope| {
            let handle = scope.spawn(move || {
                let result = finish_overlapped_batches(&mut links, &mut batches, Operation::Read);
                (result, batches)
            });
            // Block on the fast engine's progress condvar (no busy polling)
            // until it has delivered 10 fast completions while the slow link
            // is held back by the simulated delay.
            let fast_target = fast_prefill_completed + 10;
            let reached = fast_obs
                .test_wait_completed_at_least(fast_target, std::time::Duration::from_secs(5));
            let fast_done_while_slow = fast_obs
                .test_completed_ops()
                .saturating_sub(fast_prefill_completed);
            let slow_still_pending = slow_obs.test_completed_ops() < slow_total_completed;
            // Release the held slow completions so finish can drain promptly.
            slow_obs.test_flush_deferred_now();
            let (result, batches) = handle.join().expect("finish thread panicked");
            assert!(
                reached,
                "fast link did not reach {fast_target} completions within 5 s (got {}); \
                 slow pending={slow_still_pending}",
                fast_obs.test_completed_ops()
            );
            assert!(
                slow_still_pending,
                "slow link completed its whole batch before the fast link delivered 10 completions"
            );
            (result, batches, fast_done_while_slow)
        });
        finish_result.unwrap();
        assert!(
            batches[0].results().iter().all(IoStatus::is_success),
            "slow link batch failed: {:?}",
            batches[0]
                .results()
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.is_success())
                .take(5)
                .collect::<Vec<_>>()
        );
        assert!(
            batches[1].results().iter().all(IoStatus::is_success),
            "fast link batch failed: {:?}",
            batches[1]
                .results()
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.is_success())
                .take(5)
                .collect::<Vec<_>>()
        );
        assert_eq!(slow_obs.test_completed_ops(), slow_total_completed);
        assert_eq!(
            fast_obs.test_completed_ops(),
            fast_prefill_completed + FAST_REQS as u64
        );
        assert!(
            max_fast_while_slow >= 10,
            "fast link completed only {max_fast_while_slow} op(s) while the slow link was still pending; \
             expected the fast link to keep launching waves (old scheduler stalled it on the slow wave)"
        );

        drop(batches);
        drop(slow_file);
        drop(fast_file);
    }
}
