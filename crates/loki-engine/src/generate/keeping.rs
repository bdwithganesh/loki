//! Which conversations are in the slots, and which are kept outside of them.

use super::*;
use crate::kept::{Disk, Kept};

/// Most memory for parked conversations unless the user gives another size.
const MOST_PARKED_BYTES: u64 = 16 << 30;

/// A conversation that nobody has gone on with for so long is copied out of its slot.
const IDLE: Duration = Duration::from_secs(2);

/// Tokens fewer than these are not worth a look at how long they would take to read.
const FEWEST_GAINED: usize = 16;

/// So long the end of the program may wait for the disk.
const LAST_WRITES: Duration = Duration::from_secs(4);

/// Keep the conversation of a slot, which is going to have another one or to be idle.
pub(super) fn keep_conversation(
    kept: &Kept,
    runner: &mut RunnerBackend,
    tokens: &[u32],
) -> Result<(), EngineError> {
    if tokens.len() < FEWEST_TOKENS || runner.position() != tokens.len() {
        return Ok(());
    }
    let done = runner.keeps(|slot| {
        let ends = slot.ends();
        kept.keep(slot, tokens, &ends, false)
    });
    done.unwrap_or(Ok(()))
}

/// Bring what is kept of a prompt into the slot it got, and keep the conversation that has
/// to leave. Returns where the prompt parts from the others, which more may do.
pub(super) fn change_conversation(slot: &mut SlotGuard<'_>, prompt: &[u32]) -> Option<usize> {
    let inner = slot.inner;
    let kept = &inner.parking.kept;
    // The last token is always read, for what it says about the next one.
    let prompt = &prompt[..prompt.len() - 1];
    let current = !slot.cached.is_empty() && slot.runner_ref().position() == slot.cached.len();
    let known = if current {
        common_prefix_len(&slot.cached, prompt)
    } else {
        0
    };
    let reach = |slot: &mut dyn Keeps| (slot.reach(known), slot.has_state());
    let (reached, state) = slot.runner_mut().keeps(reach)?;
    let mut reached = if current { reached } else { 0 };
    let place = kept.find(prompt);
    let parts_at = place.alike.max(known);
    // A regenerated answer is not missed.
    if current && slot.cached.len() - known >= FEWEST_TOKENS {
        let tokens = std::mem::take(&mut slot.cached);
        // Without a copy its tokens are read again some time.
        let _ = keep_conversation(kept, slot.runner_mut(), &tokens);
        slot.cached = tokens;
    }
    let gain = place.tokens.saturating_sub(reached);
    if gain >= FEWEST_GAINED && kept.seconds(&place, known) < inner.parking.reading_seconds(gain) {
        let parts = kept.take(&place, known).unwrap_or_default();
        let room = parts.iter().map(|part| part.from + part.tokens).max();
        if room.is_some_and(|room| slot.make_room(room).is_ok()) {
            let bring = |slot: &mut dyn Keeps| kept.bring(slot, prompt, &place, &parts, known);
            if let Some(Ok(())) = slot.runner_mut().keeps(bring) {
                slot.cached = prompt[..place.tokens].to_vec();
                reached = place.tokens;
            } else {
                slot.runner_mut().reset();
                slot.cached.clear();
                reached = 0;
            }
        }
    }
    Some(parts_at).filter(|&at| state && at >= reached + FEWEST_TOKENS)
}

/// The conversations that are kept outside of the slots: in at most a quarter of the memory
/// that is free, and on the disk if there is a folder for them.
pub(super) fn open_kept(
    options: &EngineOptions,
    runner: &mut RunnerBackend,
    fingerprint: u64,
    memory: &HostMemory,
) -> (Kept, Option<String>) {
    let shape = runner.keeps(|slot| (slot.has_state(), slot.layout()));
    let (Some((state, layout)), true) = (shape, options.prompt_cache) else {
        return (Kept::new(0, false, None), None);
    };
    let bytes = match options.parking_mib {
        Some(mib) => mib.saturating_mul(1 << 20),
        None => (memory.available_bytes().unwrap_or(0) / 4).min(MOST_PARKED_BYTES),
    };
    let bytes = usize::try_from(bytes).unwrap_or(usize::MAX);
    let mut warning = None;
    let disk = options.disk_cache.as_ref().filter(|disk| {
        // What comes from the disk goes through the memory.
        bytes > 0 && disk.mib > 0
    });
    let disk = disk.and_then(|disk| {
        let name = slot_cache::fnv1a_update(fingerprint, layout.as_bytes());
        let limit = disk.mib.saturating_mul(1 << 20);
        let opened = Disk::open(&disk.folder, &format!("{name:016x}"), limit);
        opened.unwrap_or_else(|error| {
            let folder = disk.folder.display();
            warning = Some(format!(
                "conversations are not kept on the disk: {folder}: {error}"
            ));
            None
        })
    });
    (Kept::new(bytes, state, disk), warning)
}

/// Copies the conversations of idle slots, and writes to the disk what is new.
pub(super) struct Keeper {
    work: Arc<Work>,
    thread: Option<std::thread::JoinHandle<()>>,
}

struct Work {
    slots: Vec<Arc<Mutex<RunnerBackend>>>,
    pool: Arc<Mutex<SlotPool>>,
    pool_cv: Arc<Condvar>,
    parking: Arc<Parking>,
    warnings: Arc<Mutex<Vec<String>>>,
    /// What is read faster is not written.
    worth: Duration,
    /// Held by the one that writes.
    writing: Mutex<()>,
    stop: Mutex<Option<Instant>>,
    stopped: Condvar,
}

impl Keeper {
    /// None if there is no disk to write to.
    pub(super) fn start(
        slots: &[Arc<Mutex<RunnerBackend>>],
        pool: &Arc<Mutex<SlotPool>>,
        pool_cv: &Arc<Condvar>,
        parking: &Arc<Parking>,
        warnings: &Arc<Mutex<Vec<String>>>,
        worth: Duration,
    ) -> Option<Self> {
        if !parking.kept.has_disk() {
            return None;
        }
        let work = Arc::new(Work {
            slots: slots.to_vec(),
            pool: Arc::clone(pool),
            pool_cv: Arc::clone(pool_cv),
            parking: Arc::clone(parking),
            warnings: Arc::clone(warnings),
            worth,
            writing: Mutex::new(()),
            stop: Mutex::new(None),
            stopped: Condvar::new(),
        });
        let run = Arc::clone(&work);
        let thread = std::thread::Builder::new().name("loki-keeper".into());
        let thread = thread.spawn(move || run.run());
        Some(Self {
            work,
            thread: Some(thread.ok()?),
        })
    }
}

impl Keeper {
    /// Do now what else would be done a little later.
    pub(super) fn keep_now(&self) {
        while self.work.copy_one(true) {}
        // Its thread tells about errors.
        let _ = self.work.write();
    }
}

impl Drop for Keeper {
    fn drop(&mut self) {
        *self.work.stop() = Some(Instant::now());
        self.work.stopped.notify_all();
        if let Some(thread) = self.thread.take() {
            // If it failed, the conversations have to be read again.
            let _ = thread.join();
        }
    }
}

impl Work {
    fn stop(&self) -> MutexGuard<'_, Option<Instant>> {
        self.stop.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn pool(&self) -> MutexGuard<'_, SlotPool> {
        self.pool.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn run(&self) {
        loop {
            let stop = {
                let wait = self
                    .stopped
                    .wait_timeout_while(self.stop(), IDLE / 4, |stop| stop.is_none());
                wait.unwrap_or_else(|e| e.into_inner()).0.is_some()
            };
            while self.copy_one(stop) {}
            if let Err(error) = self.write() {
                let warning =
                    format!("conversations are not written to the disk any more: {error}");
                warn_sink(&self.warnings, warning);
                return;
            }
            if stop {
                return;
            }
        }
    }

    fn write(&self) -> Result<(), String> {
        let _one = self.writing.lock().unwrap_or_else(|e| e.into_inner());
        let least = self.parking.tokens_read_in(self.worth.as_secs_f64());
        let in_time = || self.stop().is_none_or(|stop| stop.elapsed() < LAST_WRITES);
        self.parking.kept.write(least, in_time)
    }

    /// Copy the conversation of a slot that is idle for a while, or of any if `all`.
    fn copy_one(&self, all: bool) -> bool {
        let (slot, tokens) = {
            let mut pool = self.pool();
            let due = |since: Instant| all || since.elapsed() >= IDLE;
            let due = |&slot: &usize| pool.unkept[slot].is_some_and(due);
            let Some(at) = pool.free.iter().position(due) else {
                return false;
            };
            let index = pool.free.remove(at);
            pool.busy[index] = true;
            pool.unkept[index] = None;
            pool.copying = Some(index);
            let slot = Copying {
                work: self,
                index,
                at,
            };
            (slot, pool.cache_tokens[index].clone())
        };
        let runner = self.slots[slot.index].lock();
        let mut runner = runner.unwrap_or_else(|e| e.into_inner());
        // Without a copy its tokens are read again some time.
        let _ = keep_conversation(&self.parking.kept, &mut runner, &tokens);
        true
    }
}

/// A slot whose conversation is being copied, until this is dropped.
struct Copying<'a> {
    work: &'a Work,
    index: usize,
    /// Its place among the free ones, which are in the order of their use.
    at: usize,
}

impl Drop for Copying<'_> {
    fn drop(&mut self) {
        let mut pool = self.work.pool();
        pool.copying = None;
        pool.busy[self.index] = false;
        let at = self.at.min(pool.free.len());
        pool.free.insert(at, self.index);
        drop(pool);
        self.work.pool_cv.notify_all();
    }
}
