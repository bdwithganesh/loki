//! Conversations that had to leave their slot, kept in the main memory. Many agents can
//! take turns on few slots this way: bringing a conversation back is a copy, reading its
//! tokens again would take many times as long.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Conversations with fewer tokens are read again just as fast.
pub(crate) const FEWEST_TOKENS: usize = 128;

struct Parked {
    tokens: Vec<u32>,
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
        }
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
        rows.parked.retain(|old| !tokens.starts_with(&old.tokens));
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
        if best < found.tokens.len() {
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
}
