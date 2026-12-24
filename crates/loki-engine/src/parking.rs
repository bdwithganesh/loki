//! Conversations that had to leave their slot, kept in the main memory. Many agents can
//! take turns on few slots this way: bringing a conversation back is a copy, reading its
//! tokens again would take many times as long.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// Conversations with fewer tokens are read again just as fast.
pub(crate) const FEWEST_TOKENS: usize = 128;

/// A beginning that is so much longer than what is there is worth waiting for.
const WORTH_WAITING: usize = 256;

struct Parked {
    tokens: Vec<u32>,
    /// The beginning of several prompts. It stays when one of them has used it.
    shared: bool,
    /// The cache of a slot as [`crate::slot_cache`] writes it to files.
    cache: Arc<Vec<u8>>,
}

/// Longest unused first.
#[derive(Default)]
struct Rows {
    parked: VecDeque<Parked>,
    bytes: usize,
    /// Conversations that came back.
    returned: u64,
}

pub(crate) struct Parking {
    /// Bytes that all conversations together may take. 0 parks nothing.
    limit: usize,
    rows: Mutex<Rows>,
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

/// What is parked, see [`crate::Engine::parked`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct ParkedStats {
    pub conversations: usize,
    pub bytes: usize,
    pub limit_bytes: usize,
    /// Times that a conversation came back into a slot.
    pub returned: u64,
}

impl Parking {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            limit,
            rows: Mutex::default(),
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
            let least = have.max(self.most_shared(prompt)) + WORTH_WAITING;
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

    /// Tokens at the beginning of `prompt` that some parked conversation has as well.
    fn most_shared(&self, prompt: &[u32]) -> usize {
        let rows = self.rows();
        let shared = |old: &Parked| crate::generate::common_prefix_len(&old.tokens, prompt);
        rows.parked.iter().map(shared).max().unwrap_or(0)
    }

    fn rows(&self) -> MutexGuard<'_, Rows> {
        self.rows.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether a conversation of that size may be parked.
    pub(crate) fn takes(&self, tokens: usize, bytes: usize) -> bool {
        tokens >= FEWEST_TOKENS && bytes > 0 && bytes <= self.limit
    }

    /// Keep a conversation. Older ones make room for it.
    pub(crate) fn put(&self, tokens: Vec<u32>, cache: Vec<u8>) {
        self.keep(tokens, cache, false);
    }

    /// Keep the beginning of several prompts.
    pub(crate) fn share(&self, tokens: Vec<u32>, cache: Vec<u8>) {
        self.keep(tokens, cache, true);
    }

    fn keep(&self, tokens: Vec<u32>, cache: Vec<u8>, shared: bool) {
        if !self.takes(tokens.len(), cache.len()) {
            return;
        }
        let mut rows = self.rows();
        // It goes on from what is there, or says nothing new.
        if rows
            .parked
            .iter()
            .any(|old| old.tokens.starts_with(&tokens))
        {
            return;
        }
        rows.parked
            .retain(|old| old.shared || !tokens.starts_with(&old.tokens));
        rows.bytes = rows.parked.iter().map(|old| old.cache.len()).sum();
        while rows.bytes + cache.len() > self.limit {
            let Some(oldest) = rows.parked.pop_front() else {
                break;
            };
            rows.bytes -= oldest.cache.len();
        }
        rows.bytes += cache.len();
        rows.parked.push_back(Parked {
            tokens,
            shared,
            cache: Arc::new(cache),
        });
    }

    /// The conversation that shares the most tokens with the prompt, if they are more than
    /// `least`. It stays parked when the prompt goes another way than it.
    pub(crate) fn find(&self, prompt: &[u32], least: usize) -> Option<(Vec<u32>, Arc<Vec<u8>>)> {
        let mut rows = self.rows();
        let shared = |old: &Parked| crate::generate::common_prefix_len(&old.tokens, prompt);
        let best = rows.parked.iter().map(shared).enumerate();
        // Of equal ones the shortest, there is less to copy.
        let (at, best) = best.max_by_key(|&(at, shared)| {
            (shared, std::cmp::Reverse(rows.parked[at].tokens.len()))
        })?;
        if best <= least {
            return None;
        }
        let found = rows.parked.remove(at)?;
        let result = (found.tokens.clone(), Arc::clone(&found.cache));
        rows.returned += 1;
        if found.shared || best < found.tokens.len() {
            rows.parked.push_back(found);
        } else {
            rows.bytes -= found.cache.len();
        }
        Some(result)
    }

    pub(crate) fn clear(&self) {
        let mut rows = self.rows();
        rows.parked.clear();
        rows.bytes = 0;
    }

    pub(crate) fn stats(&self) -> ParkedStats {
        let rows = self.rows();
        ParkedStats {
            conversations: rows.parked.len(),
            bytes: rows.bytes,
            limit_bytes: self.limit,
            returned: rows.returned,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_unused_conversations_make_room() {
        let parking = Parking::new(1000);
        let talk = |start: u32| (start..start + 200).collect::<Vec<u32>>();
        parking.put(talk(0), vec![1; 400]);
        parking.put(talk(1000), vec![2; 400]);
        // A prompt that goes on takes its conversation out, another one only copies it.
        let mut prompt = talk(0);
        prompt.truncate(150);
        prompt.push(7);
        let (tokens, cache) = parking.find(&prompt, 100).unwrap();
        assert_eq!((tokens, cache[0]), (talk(0), 1));
        assert_eq!(parking.stats().conversations, 2);
        assert!(parking.find(&prompt, 150).is_none());
        // The second one is the oldest now.
        parking.put(talk(2000), vec![3; 400]);
        assert!(parking.find(&talk(1000), 0).is_none());
        let mut longer = talk(2000);
        longer.push(1);
        assert!(parking.find(&longer, 0).is_some());
        assert_eq!(parking.stats().conversations, 1);
        assert_eq!(parking.stats().bytes, 400);
    }

    #[test]
    fn a_longer_conversation_replaces_its_beginning() {
        let parking = Parking::new(1000);
        let long: Vec<u32> = (0..300).collect();
        parking.put(long[..200].to_vec(), vec![1; 200]);
        parking.put(long.clone(), vec![2; 300]);
        parking.put(long[..250].to_vec(), vec![3; 250]);
        assert_eq!(parking.stats().bytes, 300);
        parking.put(vec![5; 20], vec![4; 20]);
        parking.put((500..900).collect(), vec![5; 1001]);
        assert_eq!(parking.stats().conversations, 1);
    }

    #[test]
    fn the_beginning_of_many_prompts_is_read_once() {
        let parking = Parking::new(1 << 20);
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
                    let (tokens, _) = parking.find(&prompt, 128).unwrap();
                    assert_eq!(tokens.len(), 600);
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
            parking.share((0..600).collect(), vec![1; 100]);
            drop(first);
        });
        assert_eq!(done.load(std::sync::atomic::Ordering::SeqCst), 5);
        // It is still there, also after a conversation that goes on from it was parked.
        parking.put(prompt(1003), vec![2; 100]);
        parking.find(&prompt(1003), 128).unwrap();
        assert_eq!(parking.stats().conversations, 1);
    }

    #[test]
    fn a_reader_that_fails_does_not_stop_the_others() {
        let parking = Parking::new(1 << 20);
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
