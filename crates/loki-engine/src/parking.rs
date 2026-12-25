//! Conversations that had to leave their slot, and prompts that several agents share. Many
//! agents can take turns on few slots this way: bringing a conversation back is a copy,
//! reading its tokens again would take many times as long.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::kept::Kept;

/// A beginning that is so much longer than what is there is worth waiting for.
const WORTH_WAITING: usize = 256;

pub(crate) struct Parking {
    pub(crate) kept: Kept,
    /// Tokens per second of long prompts, the bits of an `f64`. 0 is unknown.
    speed: AtomicU64,
    /// Prompts that are being read.
    reading: Mutex<Vec<Prompt>>,
    read: Condvar,
}

struct Prompt {
    id: u64,
    tokens: Vec<u32>,
    /// So many of its first tokens are also the beginning of prompts that wait.
    wanted: usize,
}

/// A prompt that is being read, until this is dropped.
pub(crate) struct Reading<'a> {
    parking: &'a Parking,
    id: u64,
}

impl Reading<'_> {
    /// The first tokens that others wait for, if any do.
    pub(crate) fn wanted(&self) -> Option<usize> {
        let reading = self.parking.reading();
        let prompt = reading.iter().find(|prompt| prompt.id == self.id)?;
        Some(prompt.wanted).filter(|&wanted| wanted > 0)
    }
}

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        self.parking.reading().retain(|prompt| prompt.id != self.id);
        self.parking.read.notify_all();
    }
}

/// What is kept outside of the slots, see [`crate::Engine::parked`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct ParkedStats {
    pub conversations: usize,
    pub bytes: usize,
    pub limit_bytes: usize,
    pub disk_bytes: usize,
    /// 0 if nothing goes to the disk.
    pub disk_limit_bytes: usize,
    /// Times that a conversation came back into a slot.
    pub returned: u64,
}

impl Parking {
    pub(crate) fn new(kept: Kept) -> Self {
        Self {
            kept,
            speed: AtomicU64::new(0),
            reading: Mutex::default(),
            read: Condvar::new(),
        }
    }

    fn reading(&self) -> MutexGuard<'_, Vec<Prompt>> {
        self.reading.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Say that `prompt` is going to be read, of which `have` tokens are there already.
    /// Agents mostly begin with the same instructions: while another one reads them, this
    /// waits, as the copy takes a fraction of the time. Who reads never waits.
    pub(crate) fn read(
        &self,
        prompt: &[u32],
        have: usize,
        cancelled: impl Fn() -> bool,
    ) -> Reading<'_> {
        let mut reading = self.reading();
        while !cancelled() {
            let least = have.max(self.kept.find(prompt).tokens) + WORTH_WAITING;
            let shared = |other: &Prompt| crate::generate::common_prefix_len(&other.tokens, prompt);
            let other = reading.iter_mut().map(|other| (shared(other), other));
            let Some((shared, other)) = other.max_by_key(|(shared, _)| *shared) else {
                break;
            };
            if shared < least {
                break;
            }
            other.wanted = other.wanted.max(shared);
            let wait = self.read.wait_timeout(reading, Duration::from_millis(50));
            reading = wait.unwrap_or_else(PoisonError::into_inner).0;
        }
        let id = reading.iter().map(|prompt| prompt.id + 1).max();
        let id = id.unwrap_or_default();
        reading.push(Prompt {
            id,
            tokens: prompt.to_vec(),
            wanted: 0,
        });
        Reading { parking: self, id }
    }

    pub(crate) fn speed(&self) -> Option<f64> {
        let speed = f64::from_bits(self.speed.load(Ordering::Relaxed));
        Some(speed).filter(|speed| *speed > 0.0)
    }

    /// Seconds that the model takes to read `tokens`, as far as is known.
    pub(crate) fn reading_seconds(&self, tokens: usize) -> f64 {
        self.speed()
            .map_or(f64::INFINITY, |speed| tokens as f64 / speed)
    }

    /// Tokens that the model reads in `seconds`; none if that is unknown.
    pub(crate) fn tokens_read_in(&self, seconds: f64) -> usize {
        self.speed().map_or(0, |speed| (speed * seconds) as usize)
    }

    /// `tokens` were read in `ms`.
    pub(crate) fn note_reading(&self, tokens: usize, ms: f64) {
        if tokens >= 256 && ms > 0.0 {
            let now = tokens as f64 * 1000.0 / ms;
            let speed = self.speed().map_or(now, |before| before * 0.7 + now * 0.3);
            self.speed.store(speed.to_bits(), Ordering::Relaxed);
        }
    }

    pub(crate) fn stats(&self) -> ParkedStats {
        let sizes = self.kept.sizes();
        ParkedStats {
            conversations: sizes.conversations,
            bytes: sizes.memory,
            limit_bytes: sizes.memory_limit,
            disk_bytes: sizes.disk,
            disk_limit_bytes: sizes.disk_limit,
            returned: sizes.returned,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parking() -> Parking {
        Parking::new(Kept::new(1 << 20, false, None))
    }

    /// Keep `tokens` with a byte for each.
    fn put(parking: &Parking, tokens: &[u32]) {
        let mut adding = parking.kept.add(tokens);
        while adding.missing(tokens.len()) {
            assert!(adding.block(vec![1; crate::kept::BLOCK]));
        }
        adding.end(tokens.len(), vec![1; tokens.len() - adding.have()], true);
    }

    #[test]
    fn the_beginning_of_many_prompts_is_read_once() {
        let parking = parking();
        let prompt = |own: u32| [(0..600).collect(), vec![own; 40]].concat();
        let first = parking.read(&prompt(1000), 0, || false);
        assert_eq!(first.wanted(), None);
        // Something else does not wait.
        drop(parking.read(&[7; 900], 0, || false));
        // Nor does who has most of it already.
        drop(parking.read(&prompt(1001), 500, || false));
        // Nor does who is stopped.
        drop(parking.read(&prompt(1002), 0, || true));
        let done = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for own in 1003..1008 {
                let (parking, done) = (&parking, &done);
                scope.spawn(move || {
                    let prompt = prompt(own);
                    let reading = parking.read(&prompt, 0, || false);
                    assert_eq!(parking.kept.find(&prompt).tokens, 600);
                    assert_eq!(reading.wanted(), None);
                    done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                });
            }
            while first.wanted().is_none() {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(done.load(std::sync::atomic::Ordering::SeqCst), 0);
            assert_eq!(first.wanted(), Some(600));
            put(&parking, &(0..600).collect::<Vec<_>>());
            drop(first);
        });
        assert_eq!(done.load(std::sync::atomic::Ordering::SeqCst), 5);
    }

    #[test]
    fn a_reader_that_fails_does_not_stop_the_others() {
        let parking = parking();
        let prompt: Vec<u32> = (0..600).collect();
        let first = parking.read(&prompt, 0, || false);
        std::thread::scope(|scope| {
            let next = scope.spawn(|| parking.read(&prompt, 0, || false).wanted());
            while first.wanted().is_none() {
                std::thread::yield_now();
            }
            drop(first);
            assert_eq!(next.join().unwrap(), None);
        });
        assert!(parking.reading().is_empty());
    }
}
