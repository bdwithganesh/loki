//! Block-aligned fixed-record disk store with a bounded, worker-driven
//! prefetch ring built on `loki-io`'s overlapped engine.
//!
//! [`RecordStore`] treats a block-aligned file as a sequence of fixed-size
//! records (`record_bytes` must be a positive multiple of 4096, the block size
//! of [`loki_io::OverlappedFile`]). A file may carry `first_record_block`
//! header blocks before the records; headers are read through the same
//! overlapped engine via [`RecordStore::read_blocks`].
//!
//! [`PrefetchRing`] owns a bounded pool of `slots` aligned staging buffers
//! (`2..=4` recommended: double/triple buffering) and one background worker
//! thread:
//!
//! * [`PrefetchRing::prefetch`] queues record indices (cheap, no I/O on the
//!   caller thread);
//! * the worker batches as many queued records as free staging buffers allow
//!   into one overlapped [`OverlappedFile::submit`] batch (native Windows IOCP,
//!   or the synchronous fallback on other targets), polls it cooperatively so
//!   cancellation/shutdown is prompt, and moves completed buffers into a ready
//!   map keyed by record index;
//! * [`PrefetchRing::take`] blocks until the requested record is ready and
//!   returns a [`PrefetchedRecord`] (record index + owned aligned buffer); its
//!   `Drop` returns the buffer to the ring's free pool, so total live staging
//!   memory never exceeds `slots * record_bytes`;
//! * [`PrefetchRing::cancel`] / dropping the ring stop the worker, cancel any
//!   in-flight overlapped batch, wake waiters with a cancellation error and
//!   join the thread.
//!
//! Byte contents are exact copies of the file records, so callers that copy
//! out of a [`PrefetchedRecord`] are cache/streaming-invariant.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use loki_io::{
    AlignedBuffer, AlignedFileError, IoStatus, Operation, OverlappedEngine, OverlappedFile,
    OverlappedRequest,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const STREAM_BLOCK_SIZE: usize = 4096;
pub const MIN_PREFETCH_SLOTS: usize = 2;
pub const MAX_PREFETCH_SLOTS: usize = 4;
/// Worker poll interval while waiting for an in-flight overlapped batch.
const POLL_INTERVAL: Duration = Duration::from_micros(250);

#[derive(Debug, Error)]
pub enum DiskStreamError {
    #[error("disk stream I/O error: {0}")]
    Io(#[from] AlignedFileError),
    #[error("disk stream record size {0} must be a positive multiple of {STREAM_BLOCK_SIZE}")]
    InvalidRecordSize(usize),
    #[error("disk stream file '{path}' has {blocks} blocks; {record_blocks}-block records after {header_blocks} header block(s) do not divide evenly")]
    InvalidLayout {
        path: String,
        blocks: u64,
        header_blocks: u64,
        record_blocks: u64,
    },
    #[error("disk stream record index {index} out of range (record count {records})")]
    OutOfRange { index: u64, records: u64 },
    #[error("disk stream staging allocation failed ({bytes} bytes for {slots} slots)")]
    AllocationFailed { bytes: usize, slots: usize },
    #[error("disk stream prefetch slots must be in {MIN_PREFETCH_SLOTS}..={MAX_PREFETCH_SLOTS} (got {0})")]
    InvalidSlots(usize),
    #[error("disk stream read of record {index} failed: {message}")]
    ReadFailed { index: u64, message: String },
    #[error("disk stream prefetch was canceled")]
    Canceled,
    #[error("disk stream prefetch worker stopped unexpectedly")]
    WorkerStopped,
}

/// Read open: path + record layout.
#[derive(Debug, Clone)]
pub struct RecordStoreInfo {
    pub path: PathBuf,
    pub total_blocks: u64,
    pub header_blocks: u64,
    pub record_blocks: u64,
    pub record_bytes: u64,
    pub records: u64,
    pub native_iocp: bool,
    pub unbuffered: bool,
}

/// Fixed-record view over a block-aligned file.
pub struct RecordStore {
    file: Arc<OverlappedFile>,
    path: PathBuf,
    total_blocks: u64,
    header_blocks: u64,
    record_blocks: u64,
    record_bytes: usize,
    records: u64,
}

impl std::fmt::Debug for RecordStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let info = self.info();
        f.debug_struct("RecordStore")
            .field("path", &info.path)
            .field("records", &info.records)
            .field("record_bytes", &info.record_bytes)
            .field("native_iocp", &info.native_iocp)
            .finish()
    }
}

impl RecordStore {
    pub fn open(
        path: impl AsRef<Path>,
        header_blocks: u64,
        record_bytes: usize,
    ) -> Result<Self, DiskStreamError> {
        Self::open_with_engine(path, header_blocks, record_bytes, OverlappedEngine::Auto)
    }

    pub fn open_with_engine(
        path: impl AsRef<Path>,
        header_blocks: u64,
        record_bytes: usize,
        engine: OverlappedEngine,
    ) -> Result<Self, DiskStreamError> {
        let file = OverlappedFile::open_with_engine(path.as_ref(), engine)?;
        Self::from_file(Arc::new(file), header_blocks, record_bytes)
    }

    pub fn from_file(
        file: Arc<OverlappedFile>,
        header_blocks: u64,
        record_bytes: usize,
    ) -> Result<Self, DiskStreamError> {
        if record_bytes == 0 || record_bytes % STREAM_BLOCK_SIZE != 0 {
            return Err(DiskStreamError::InvalidRecordSize(record_bytes));
        }
        let path = file.path().to_path_buf();
        let total_blocks = file.block_count();
        let record_blocks = (record_bytes / STREAM_BLOCK_SIZE) as u64;
        if header_blocks > total_blocks || (total_blocks - header_blocks) % record_blocks != 0 {
            return Err(DiskStreamError::InvalidLayout {
                path: path.display().to_string(),
                blocks: total_blocks,
                header_blocks,
                record_blocks,
            });
        }
        let records = (total_blocks - header_blocks) / record_blocks;
        Ok(Self {
            file,
            path,
            total_blocks,
            header_blocks,
            record_blocks,
            record_bytes,
            records,
        })
    }

    pub fn info(&self) -> RecordStoreInfo {
        RecordStoreInfo {
            path: self.path.clone(),
            total_blocks: self.total_blocks,
            header_blocks: self.header_blocks,
            record_blocks: self.record_blocks,
            record_bytes: self.record_bytes as u64,
            records: self.records,
            native_iocp: self.file.is_native_iocp(),
            unbuffered: self.file.is_unbuffered(),
        }
    }

    pub fn record_bytes(&self) -> usize {
        self.record_bytes
    }

    pub fn record_blocks(&self) -> u64 {
        self.record_blocks
    }

    pub fn record_count(&self) -> u64 {
        self.records
    }

    pub fn file(&self) -> &Arc<OverlappedFile> {
        &self.file
    }

    fn record_first_block(&self, index: u64) -> Result<u64, DiskStreamError> {
        if index >= self.records {
            return Err(DiskStreamError::OutOfRange {
                index,
                records: self.records,
            });
        }
        Ok(self.header_blocks + index * self.record_blocks)
    }

    /// Read `header_blocks` header blocks (0 returns an empty buffer).
    pub fn read_blocks(
        &self,
        first_block: u64,
        blocks: u64,
    ) -> Result<AlignedBuffer, DiskStreamError> {
        if blocks == 0 {
            return AlignedBuffer::try_new_blocks(0)
                .map_err(|_| DiskStreamError::AllocationFailed { bytes: 0, slots: 0 });
        }
        if first_block.saturating_add(blocks) > self.total_blocks {
            return Err(DiskStreamError::OutOfRange {
                index: first_block,
                records: self.total_blocks,
            });
        }
        let buffer = AlignedBuffer::try_new_blocks(blocks as usize).map_err(|_| {
            DiskStreamError::AllocationFailed {
                bytes: blocks.saturating_mul(STREAM_BLOCK_SIZE as u64) as usize,
                slots: 1,
            }
        })?;
        let mut batch = self.file.submit(
            Operation::Read,
            vec![OverlappedRequest {
                index: 0,
                first_block,
                buffer,
            }],
        );
        batch.wait();
        let mut completions = batch.into_completions();
        let completion = completions
            .pop()
            .ok_or_else(|| DiskStreamError::ReadFailed {
                index: first_block,
                message: "overlapped read returned no completion".to_string(),
            })?;
        let expected = blocks * STREAM_BLOCK_SIZE as u64;
        if !matches!(&completion.status, IoStatus::Success)
            || completion.bytes_transferred as u64 != expected
        {
            return Err(DiskStreamError::ReadFailed {
                index: first_block,
                message: format!(
                    "status {:?}, {} of {} bytes",
                    completion.status, completion.bytes_transferred, expected
                ),
            });
        }
        Ok(completion.buffer)
    }

    /// Blocking single-record read through the overlapped engine.
    pub fn read_record(&self, index: u64) -> Result<AlignedBuffer, DiskStreamError> {
        let first_block = self.record_first_block(index)?;
        let buffer = AlignedBuffer::try_new_blocks(self.record_blocks as usize).map_err(|_| {
            DiskStreamError::AllocationFailed {
                bytes: self.record_bytes,
                slots: 1,
            }
        })?;
        let mut batch = self.file.submit(
            Operation::Read,
            vec![OverlappedRequest {
                index: 0,
                first_block,
                buffer,
            }],
        );
        batch.wait();
        let mut completions = batch.into_completions();
        let completion = completions
            .pop()
            .ok_or_else(|| DiskStreamError::ReadFailed {
                index,
                message: "overlapped read returned no completion".to_string(),
            })?;
        if !matches!(&completion.status, IoStatus::Success)
            || completion.bytes_transferred != self.record_bytes
        {
            return Err(DiskStreamError::ReadFailed {
                index,
                message: format!(
                    "status {:?}, {} of {} bytes",
                    completion.status, completion.bytes_transferred, self.record_bytes
                ),
            });
        }
        Ok(completion.buffer)
    }
}

/// Create a padded, block-aligned record file for tests/benchmarks.
///
/// Writes `header_blocks` zeroed header blocks followed by each record padded
/// with zeros to `record_bytes`; returns the resulting layout.
pub fn write_record_file(
    path: impl AsRef<Path>,
    record_bytes: usize,
    header_blocks: u64,
    records: &[&[u8]],
) -> Result<RecordStoreInfo, DiskStreamError> {
    use std::io::Write;
    if record_bytes == 0 || record_bytes % STREAM_BLOCK_SIZE != 0 {
        return Err(DiskStreamError::InvalidRecordSize(record_bytes));
    }
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| DiskStreamError::ReadFailed {
            index: 0,
            message: format!("create directory '{}': {e}", parent.display()),
        })?;
    }
    let file = std::fs::File::create(path).map_err(|e| DiskStreamError::ReadFailed {
        index: 0,
        message: format!("create '{}': {e}", path.display()),
    })?;
    let mut w = std::io::BufWriter::new(file);
    let zero = vec![0u8; STREAM_BLOCK_SIZE];
    for _ in 0..header_blocks {
        w.write_all(&zero)
            .map_err(|e| DiskStreamError::ReadFailed {
                index: 0,
                message: format!("write header: {e}"),
            })?;
    }
    for (i, rec) in records.iter().enumerate() {
        if rec.len() > record_bytes {
            return Err(DiskStreamError::ReadFailed {
                index: i as u64,
                message: format!(
                    "record {i} is {} bytes, exceeding record_bytes {record_bytes}",
                    rec.len()
                ),
            });
        }
        w.write_all(rec).map_err(|e| DiskStreamError::ReadFailed {
            index: i as u64,
            message: format!("write record {i}: {e}"),
        })?;
        let pad = record_bytes - rec.len();
        if pad > 0 {
            let pad_buf = vec![0u8; pad];
            w.write_all(&pad_buf)
                .map_err(|e| DiskStreamError::ReadFailed {
                    index: i as u64,
                    message: format!("write record {i} pad: {e}"),
                })?;
        }
    }
    w.flush().map_err(|e| DiskStreamError::ReadFailed {
        index: 0,
        message: format!("flush record file: {e}"),
    })?;
    let store = RecordStore::open(path, header_blocks, record_bytes)?;
    Ok(store.info())
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchStats {
    pub slots: u64,
    pub record_bytes: u64,
    /// Upper bound on live staging bytes (`slots * record_bytes`).
    pub staging_bound_bytes: u64,
    pub requested: u64,
    pub completed: u64,
    pub failed: u64,
    pub bytes_read: u64,
    pub batches: u64,
    pub canceled: bool,
    pub native_iocp: bool,
}

impl PrefetchStats {
    pub fn max_batch_parallelism(&self) -> u64 {
        self.slots
    }
}

enum ReadyEntry {
    Record { index: u64, buffer: AlignedBuffer },
    Error { index: u64, message: String },
}

struct RingState {
    store: Arc<RecordStore>,
    queue: VecDeque<u64>,
    /// Completed records/errors in request (FIFO) order. Keeping completion
    /// order identical to request order means a consumer that takes records in
    /// request order never deadlocks on the bounded staging pool, regardless
    /// of its own compute order.
    ready: VecDeque<ReadyEntry>,
    free: Vec<AlignedBuffer>,
    shutdown: bool,
    canceled: bool,
    worker_done: bool,
    stats: PrefetchStats,
}

struct RingShared {
    state: Mutex<RingState>,
    cv: Condvar,
}

impl RingShared {
    fn lock(&self) -> std::sync::MutexGuard<'_, RingState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// Owned record buffer returned by [`PrefetchRing::take`]; dropping it returns
/// the aligned staging buffer to the ring.
pub struct PrefetchedRecord {
    index: u64,
    buffer: Option<AlignedBuffer>,
    shared: Arc<RingShared>,
}

impl PrefetchedRecord {
    pub fn index(&self) -> u64 {
        self.index
    }

    pub fn bytes(&self) -> &[u8] {
        self.buffer.as_ref().map(|b| b.as_slice()).unwrap_or(&[])
    }

    pub fn as_slice(&self) -> &[u8] {
        self.bytes()
    }
}

impl std::fmt::Debug for PrefetchedRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefetchedRecord")
            .field("index", &self.index)
            .field("bytes", &self.bytes().len())
            .finish()
    }
}

impl Drop for PrefetchedRecord {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let mut st = self.shared.lock();
            st.free.push(buffer);
            self.shared.cv.notify_all();
        }
    }
}

/// Bounded worker-driven overlapped prefetch ring for a [`RecordStore`].
pub struct PrefetchRing {
    shared: Arc<RingShared>,
    slots: usize,
    record_bytes: usize,
    canceled_flag: Arc<AtomicBool>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for PrefetchRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefetchRing")
            .field("slots", &self.slots)
            .field("record_bytes", &self.record_bytes)
            .finish()
    }
}

impl PrefetchRing {
    /// Create a ring with `slots` staging buffers (2..=4). All buffers are
    /// allocated up front with fallible aligned allocation.
    pub fn new(store: Arc<RecordStore>, slots: usize) -> Result<Self, DiskStreamError> {
        if !(MIN_PREFETCH_SLOTS..=MAX_PREFETCH_SLOTS).contains(&slots) {
            return Err(DiskStreamError::InvalidSlots(slots));
        }
        let record_bytes = store.record_bytes();
        let record_blocks = store.record_blocks() as usize;
        let mut free = Vec::with_capacity(slots);
        for _ in 0..slots {
            let buffer = AlignedBuffer::try_new_blocks(record_blocks).map_err(|_| {
                DiskStreamError::AllocationFailed {
                    bytes: record_bytes.saturating_mul(slots),
                    slots,
                }
            })?;
            free.push(buffer);
        }
        let info = store.info();
        let stats = PrefetchStats {
            slots: slots as u64,
            record_bytes: record_bytes as u64,
            staging_bound_bytes: (slots * record_bytes) as u64,
            native_iocp: info.native_iocp,
            ..PrefetchStats::default()
        };
        let shared = Arc::new(RingShared {
            state: Mutex::new(RingState {
                store: Arc::clone(&store),
                queue: VecDeque::new(),
                ready: VecDeque::new(),
                free,
                shutdown: false,
                canceled: false,
                worker_done: false,
                stats,
            }),
            cv: Condvar::new(),
        });
        let canceled_flag = Arc::new(AtomicBool::new(false));
        let worker_shared = Arc::clone(&shared);
        let worker_cancel = Arc::clone(&canceled_flag);
        let handle = std::thread::Builder::new()
            .name("loki-disk-prefetch".to_string())
            .spawn(move || worker_loop(worker_shared, worker_cancel))
            .map_err(|e| DiskStreamError::ReadFailed {
                index: 0,
                message: format!("failed to spawn prefetch worker: {e}"),
            })?;
        Ok(Self {
            shared,
            slots,
            record_bytes,
            canceled_flag,
            handle: Mutex::new(Some(handle)),
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn record_bytes(&self) -> usize {
        self.record_bytes
    }

    /// Upper bound on live staging bytes for this ring.
    pub fn staging_bound_bytes(&self) -> u64 {
        (self.slots * self.record_bytes) as u64
    }

    /// Queue record indices for background reads. Indices are validated
    /// against the store before being queued.
    pub fn prefetch(&self, indices: &[u64]) -> Result<(), DiskStreamError> {
        let store = {
            let st = self.shared.lock();
            Arc::clone(&st.store)
        };
        for &index in indices {
            if index >= store.record_count() {
                return Err(DiskStreamError::OutOfRange {
                    index,
                    records: store.record_count(),
                });
            }
        }
        if indices.is_empty() {
            return Ok(());
        }
        let mut st = self.shared.lock();
        if st.canceled {
            return Err(DiskStreamError::Canceled);
        }
        if st.worker_done {
            return Err(DiskStreamError::WorkerStopped);
        }
        for &index in indices {
            st.queue.push_back(index);
            st.stats.requested += 1;
        }
        drop(st);
        self.shared.cv.notify_all();
        Ok(())
    }

    /// Wait for the next queued record in request (FIFO) order and return its
    /// buffer. Callers that prefetched a sequence can take records in that
    /// order (or stash earlier records they do not need yet) without risking
    /// deadlock on the bounded staging pool.
    pub fn next_record(&self) -> Result<PrefetchedRecord, DiskStreamError> {
        let mut st = self.shared.lock();
        loop {
            if st.canceled || self.canceled_flag.load(Ordering::Acquire) {
                return Err(DiskStreamError::Canceled);
            }
            if let Some(entry) = st.ready.pop_front() {
                match entry {
                    ReadyEntry::Record { index, buffer } => {
                        return Ok(PrefetchedRecord {
                            index,
                            buffer: Some(buffer),
                            shared: Arc::clone(&self.shared),
                        });
                    }
                    ReadyEntry::Error { index, message } => {
                        return Err(DiskStreamError::ReadFailed { index, message });
                    }
                }
            }
            if st.worker_done {
                return Err(DiskStreamError::WorkerStopped);
            }
            st = self.shared.cv.wait(st).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Request cancellation: the worker cancels/drains any in-flight batch and
    /// exits; waiters wake with [`DiskStreamError::Canceled`].
    pub fn cancel(&self) {
        self.canceled_flag.store(true, Ordering::Release);
        {
            let mut st = self.shared.lock();
            st.canceled = true;
            st.queue.clear();
            self.shared.cv.notify_all();
        }
        let handle = self.handle.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
        let mut st = self.shared.lock();
        st.stats.canceled = true;
        st.stats.slots = self.slots as u64;
        st.stats.record_bytes = self.record_bytes as u64;
        st.stats.staging_bound_bytes = self.staging_bound_bytes();
        self.shared.cv.notify_all();
    }

    /// True once the worker thread has terminated (after cancel/drop or error).
    pub fn is_worker_finished(&self) -> bool {
        self.shared.lock().worker_done
    }

    pub fn stats(&self) -> PrefetchStats {
        let st = self.shared.lock();
        let mut stats = st.stats;
        stats.slots = self.slots as u64;
        stats.record_bytes = self.record_bytes as u64;
        stats.staging_bound_bytes = self.staging_bound_bytes();
        stats.native_iocp = st.store.info().native_iocp;
        stats.canceled |= st.canceled;
        stats
    }
}

impl Drop for PrefetchRing {
    fn drop(&mut self) {
        self.canceled_flag.store(true, Ordering::Release);
        {
            let mut st = self.shared.lock();
            st.shutdown = true;
            st.queue.clear();
            self.shared.cv.notify_all();
        }
        let handle = self.handle.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: Arc<RingShared>, canceled_flag: Arc<AtomicBool>) {
    loop {
        // Gather a batch of queued indices with free staging buffers.
        let mut job: Vec<(u64, Option<AlignedBuffer>)> = Vec::new();
        {
            let mut st = shared.lock();
            loop {
                if st.canceled || canceled_flag.load(Ordering::Acquire) {
                    st.canceled = true;
                    st.queue.clear();
                    st.worker_done = true;
                    shared.cv.notify_all();
                    return;
                }
                if st.shutdown {
                    st.queue.clear();
                    st.worker_done = true;
                    shared.cv.notify_all();
                    return;
                }
                if !st.queue.is_empty() && !st.free.is_empty() {
                    let n = st.queue.len().min(st.free.len());
                    for _ in 0..n {
                        let index = st.queue.pop_front().expect("non-empty");
                        let buffer = st.free.pop().expect("non-empty");
                        job.push((index, Some(buffer)));
                    }
                    break;
                }
                st = shared.cv.wait(st).unwrap_or_else(|p| p.into_inner());
            }
        }
        let store = {
            let st = shared.lock();
            Arc::clone(&st.store)
        };
        let record_blocks = store.record_blocks();
        let header_blocks = store.info().header_blocks;
        let record_bytes = store.record_bytes();
        let requests: Vec<OverlappedRequest> = job
            .iter_mut()
            .enumerate()
            .map(|(pos, (index, buffer))| OverlappedRequest {
                index: pos,
                first_block: header_blocks + *index * record_blocks,
                buffer: buffer.take().expect("job buffer present"),
            })
            .collect();
        let mut batch = store.file().submit(Operation::Read, requests);
        loop {
            if batch.poll() {
                break;
            }
            let stop = canceled_flag.load(Ordering::Acquire) || shared.lock().shutdown;
            if stop {
                batch.cancel();
                break;
            }
            std::thread::sleep(POLL_INTERVAL);
        }
        let completions = batch.into_completions();
        let was_canceled = canceled_flag.load(Ordering::Acquire) || shared.lock().canceled;
        let mut st = shared.lock();
        st.stats.batches += 1;
        let mut by_pos: Vec<Option<loki_io::OverlappedCompletion>> =
            (0..job.len()).map(|_| None).collect();
        for completion in completions {
            let pos = completion.index;
            if pos < by_pos.len() {
                by_pos[pos] = Some(completion);
            }
        }
        let job_indices: Vec<u64> = job.iter().map(|(idx, _)| *idx).collect();
        drop(job);
        for (pos, index) in job_indices.into_iter().enumerate() {
            let Some(completion) = by_pos[pos].take() else {
                st.stats.failed += 1;
                st.ready.push_back(ReadyEntry::Error {
                    index,
                    message: "overlapped read returned no completion".to_string(),
                });
                continue;
            };
            let ok = matches!(&completion.status, IoStatus::Success)
                && completion.bytes_transferred == record_bytes;
            if ok {
                st.stats.completed += 1;
                st.stats.bytes_read += record_bytes as u64;
                st.ready.push_back(ReadyEntry::Record {
                    index,
                    buffer: completion.buffer,
                });
            } else {
                st.stats.failed += 1;
                let message = if was_canceled {
                    "prefetch canceled".to_string()
                } else {
                    format!(
                        "status {:?}, {} of {} bytes",
                        completion.status, completion.bytes_transferred, record_bytes
                    )
                };
                st.ready.push_back(ReadyEntry::Error { index, message });
                st.free.push(completion.buffer);
            }
        }
        shared.cv.notify_all();
        if was_canceled {
            st.queue.clear();
            st.worker_done = true;
            shared.cv.notify_all();
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_path(tag: &str, ext: &str) -> PathBuf {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "loki-disk-stream-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(format!("records.{ext}"))
    }

    fn pattern_record(index: usize, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((index * 31 + i * 17 + 3) % 251) as u8)
            .collect()
    }

    #[test]
    fn record_store_reads_blocking_and_rejects_bad_layouts() {
        let path = temp_path("blocking", "bin");
        let records: Vec<Vec<u8>> = (0..5).map(|i| pattern_record(i, 5000)).collect();
        let refs: Vec<&[u8]> = records.iter().map(|r| r.as_slice()).collect();
        let info = write_record_file(&path, 8192, 1, &refs).unwrap();
        assert_eq!(info.records, 5);
        assert_eq!(info.record_bytes, 8192);
        assert_eq!(info.total_blocks, 1 + 5 * 2);
        let store = RecordStore::open(&path, 1, 8192).unwrap();
        assert_eq!(store.record_count(), 5);
        let raw = store.read_record(3).unwrap();
        assert_eq!(&raw.as_slice()[..records[3].len()], records[3].as_slice());
        assert!(raw.as_slice()[records[3].len()..].iter().all(|&b| b == 0));
        let header = store.read_blocks(0, 1).unwrap();
        assert_eq!(header.len(), 4096);
        assert!(header.as_slice().iter().all(|&b| b == 0));
        assert!(matches!(
            store.read_record(5),
            Err(DiskStreamError::OutOfRange { index: 5, .. })
        ));
        assert!(matches!(
            RecordStore::open(&path, 0, 8192),
            Err(DiskStreamError::InvalidLayout { .. })
        ));
        assert!(matches!(
            RecordStore::open(&path, 0, 1000),
            Err(DiskStreamError::InvalidRecordSize(1000))
        ));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn prefetch_ring_delivers_exact_records_out_of_order_for_slots_2_3_4() {
        let path = temp_path("ring", "bin");
        let records: Vec<Vec<u8>> = (0..12).map(|i| pattern_record(i, 10_000)).collect();
        let refs: Vec<&[u8]> = records.iter().map(|r| r.as_slice()).collect();
        let record_bytes = 16 * 1024;
        write_record_file(&path, record_bytes, 2, &refs).unwrap();
        let store = Arc::new(RecordStore::open(&path, 2, record_bytes).unwrap());
        for slots in [2usize, 3, 4] {
            let ring = PrefetchRing::new(Arc::clone(&store), slots).unwrap();
            assert_eq!(ring.slots(), slots);
            assert_eq!(ring.staging_bound_bytes(), (slots * record_bytes) as u64);
            let order = [11u64, 0, 7, 3, 9, 1, 1, 5, 2, 8, 4, 6, 10];
            ring.prefetch(&order).unwrap();
            // Records are delivered in request order; each staged buffer is
            // recycled as soon as its PrefetchedRecord is dropped.
            for &idx in &order {
                let rec = ring.next_record().unwrap();
                assert_eq!(rec.index(), idx);
                let src = &records[idx as usize];
                assert_eq!(&rec.bytes()[..src.len()], src.as_slice());
                assert!(rec.bytes()[src.len()..].iter().all(|&b| b == 0));
            }
            let stats = ring.stats();
            assert_eq!(stats.requested, order.len() as u64);
            assert_eq!(stats.completed, order.len() as u64);
            assert_eq!(stats.failed, 0);
            assert_eq!(stats.bytes_read, order.len() as u64 * record_bytes as u64);
            assert!(stats.batches >= 1);
            assert!(stats.batches <= order.len() as u64);
            assert!(stats.staging_bound_bytes <= (4 * record_bytes) as u64);
            assert!(!stats.canceled);
            drop(ring);
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn prefetch_ring_rejects_out_of_range_and_bad_slot_counts() {
        let path = temp_path("range", "bin");
        let records: Vec<Vec<u8>> = (0..3).map(|i| pattern_record(i, 4096)).collect();
        let refs: Vec<&[u8]> = records.iter().map(|r| r.as_slice()).collect();
        write_record_file(&path, 4096, 0, &refs).unwrap();
        let store = Arc::new(RecordStore::open(&path, 0, 4096).unwrap());
        assert!(matches!(
            PrefetchRing::new(Arc::clone(&store), 1),
            Err(DiskStreamError::InvalidSlots(1))
        ));
        assert!(matches!(
            PrefetchRing::new(Arc::clone(&store), 5),
            Err(DiskStreamError::InvalidSlots(5))
        ));
        let ring = PrefetchRing::new(store, 2).unwrap();
        assert!(matches!(
            ring.prefetch(&[0, 3]),
            Err(DiskStreamError::OutOfRange {
                index: 3,
                records: 3
            })
        ));
        // The invalid batch queued nothing.
        assert_eq!(ring.stats().requested, 0);
        ring.prefetch(&[2]).unwrap();
        let rec = ring.next_record().unwrap();
        assert_eq!(rec.index(), 2);
        assert_eq!(&rec.bytes()[..records[2].len()], records[2].as_slice());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn cancel_wakes_pending_take_and_stops_worker() {
        let path = temp_path("cancel", "bin");
        let records: Vec<Vec<u8>> = (0..4).map(|i| pattern_record(i, 4096)).collect();
        let refs: Vec<&[u8]> = records.iter().map(|r| r.as_slice()).collect();
        write_record_file(&path, 4096, 0, &refs).unwrap();
        let store = Arc::new(RecordStore::open(&path, 0, 4096).unwrap());
        let ring = Arc::new(PrefetchRing::new(store, 2).unwrap());
        // Do not prefetch anything: next_record blocks until cancellation.
        let waiter = {
            let ring = Arc::clone(&ring);
            std::thread::spawn(move || ring.next_record())
        };
        std::thread::sleep(Duration::from_millis(20));
        ring.cancel();
        let res = waiter.join().unwrap();
        assert!(matches!(res, Err(DiskStreamError::Canceled)));
        assert!(ring.is_worker_finished());
        let stats = ring.stats();
        assert!(stats.canceled);
        assert!(matches!(
            ring.prefetch(&[0]),
            Err(DiskStreamError::Canceled)
        ));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn dropping_ring_stops_worker_and_returns_buffers() {
        let path = temp_path("drop", "bin");
        let records: Vec<Vec<u8>> = (0..6).map(|i| pattern_record(i, 4096)).collect();
        let refs: Vec<&[u8]> = records.iter().map(|r| r.as_slice()).collect();
        write_record_file(&path, 4096, 0, &refs).unwrap();
        let store = Arc::new(RecordStore::open(&path, 0, 4096).unwrap());
        for _ in 0..20 {
            let ring = PrefetchRing::new(Arc::clone(&store), 2).unwrap();
            ring.prefetch(&[0, 1, 2, 3, 4, 5]).unwrap();
            let a = ring.next_record().unwrap();
            let b = ring.next_record().unwrap();
            assert_eq!(a.index(), 0);
            assert_eq!(b.index(), 1);
            assert_eq!(a.bytes().len(), 4096);
            assert_eq!(b.bytes().len(), 4096);
            // Drop ring while a/b buffers are still checked out (they hold Arc to shared).
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}
