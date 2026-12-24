//! Ending work: of a whole request, or of one reply in it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

/// Ends all replies of a request. A single one can end without the others, as helpers work
/// at the same time.
#[derive(Debug, Clone, Default)]
pub struct Stop(Arc<Inner>);

#[derive(Debug, Default)]
struct Inner {
    stopped: AtomicBool,
    replies: Mutex<Vec<Weak<AtomicBool>>>,
}

impl Stop {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stop(&self) {
        self.0.stopped.store(true, Ordering::Relaxed);
        let mut replies = self
            .0
            .replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for reply in replies.drain(..).filter_map(|reply| reply.upgrade()) {
            reply.store(true, Ordering::Relaxed);
        }
    }

    pub fn stopped(&self) -> bool {
        self.0.stopped.load(Ordering::Relaxed)
    }

    /// Work can go on after it.
    pub fn reset(&self) {
        self.0.stopped.store(false, Ordering::Relaxed);
    }

    /// A flag for one reply, which is set with this one.
    pub(super) fn reply(&self) -> Arc<AtomicBool> {
        let mut replies = self
            .0
            .replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        replies.retain(|reply| reply.strong_count() > 0);
        let reply = Arc::new(AtomicBool::new(self.stopped()));
        replies.push(Arc::downgrade(&reply));
        reply
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_ends_alone_or_with_the_request() {
        let stop = Stop::new();
        let (one, other) = (stop.reply(), stop.reply());
        one.store(true, Ordering::Relaxed);
        assert!(!stop.stopped() && !other.load(Ordering::Relaxed));
        stop.stop();
        assert!(other.load(Ordering::Relaxed) && stop.reply().load(Ordering::Relaxed));
        stop.reset();
        assert!(!stop.reply().load(Ordering::Relaxed));
    }
}
