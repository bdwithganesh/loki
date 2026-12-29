//! Work that several threads do together.
//!
//! The GPU needs about as long for the next token of one sequence as for those of four, if
//! they are in one pass. So each thread hands over what it needs, and one of them does it
//! for all.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// How long the last ones may take to come back after their work was done. A sampler is
/// faster; who takes longer has something else to do.
const PATIENCE: Duration = Duration::from_millis(4);
const NAP: Duration = Duration::from_micros(100);

struct Waiting<J> {
    ticket: u64,
    who: u64,
    job: J,
}

struct State<J, D> {
    next: u64,
    waiting: Vec<Waiting<J>>,
    /// Nothing for jobs that got lost in a panic.
    done: Vec<(u64, Option<D>)>,
    /// One of the threads is at work, or gathers jobs.
    busy: bool,
    /// Whose jobs were done last, and when.
    last: Vec<u64>,
    ended: Instant,
}

/// Where threads meet whose jobs `J` have the results `D`.
pub(crate) struct Meeting<J, D> {
    state: Mutex<State<J, D>>,
    changed: Condvar,
    /// Most jobs that were done together.
    #[cfg(test)]
    pub(crate) most: std::sync::atomic::AtomicUsize,
}

impl<J, D> Default for Meeting<J, D> {
    fn default() -> Self {
        let state = State {
            next: 0,
            waiting: Vec::new(),
            done: Vec::new(),
            busy: false,
            last: Vec::new(),
            ended: Instant::now(),
        };
        Self {
            state: Mutex::new(state),
            changed: Condvar::new(),
            #[cfg(test)]
            most: Default::default(),
        }
    }
}

/// Hands out the results, also if there are none because of a panic.
struct Turn<'a, J, D> {
    meeting: &'a Meeting<J, D>,
    jobs: Vec<(u64, u64)>,
    results: Vec<D>,
}

impl<J, D> Drop for Turn<'_, J, D> {
    fn drop(&mut self) {
        let mut state = self.meeting.lock();
        let mut results = std::mem::take(&mut self.results).into_iter();
        for &(ticket, _) in &self.jobs {
            state.done.push((ticket, results.next()));
        }
        if !self.jobs.is_empty() {
            state.last = self.jobs.iter().map(|&(_, who)| who).collect();
        }
        state.ended = Instant::now();
        state.busy = false;
        drop(state);
        self.meeting.changed.notify_all();
    }
}

impl<J, D> Meeting<J, D> {
    fn lock(&self) -> MutexGuard<'_, State<J, D>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Get `job` of thread or sequence `who` done, by this thread or by another one.
    ///
    /// `choose` says which of the waiting jobs, the oldest first, are done together, at
    /// least one, and how. `run` does them and returns their results in the same order. The
    /// result is missing if that panicked in another thread.
    pub(crate) fn join<P>(
        &self,
        who: u64,
        job: J,
        choose: impl Fn(&[&J]) -> Vec<(usize, P)>,
        run: impl Fn(Vec<(J, P)>) -> Vec<D>,
    ) -> Option<D> {
        let mut state = self.lock();
        let ticket = state.next;
        state.next += 1;
        state.waiting.push(Waiting { ticket, who, job });
        loop {
            if let Some(at) = state.done.iter().position(|(done, _)| *done == ticket) {
                return state.done.swap_remove(at).1;
            }
            if state.busy {
                let wait = self.changed.wait(state);
                state = wait.unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            state.busy = true;
            let mut turn = Turn {
                meeting: self,
                jobs: Vec::new(),
                results: Vec::new(),
            };
            let until = state.ended + PATIENCE;
            let missing = |state: &State<J, D>| {
                let here = |who| state.waiting.iter().any(|waiting| waiting.who == who);
                !state.last.iter().all(|&who| here(who))
            };
            while missing(&state) && Instant::now() < until {
                drop(state);
                // Waiting for a signal could take longer than that on Windows.
                std::thread::sleep(NAP);
                state = self.lock();
            }
            let all: Vec<&J> = state.waiting.iter().map(|waiting| &waiting.job).collect();
            let mut chosen = choose(&all);
            chosen.sort_unstable_by_key(|&(at, _)| at);
            let mut jobs = Vec::new();
            for (at, how) in chosen.into_iter().rev() {
                let waiting = state.waiting.remove(at);
                turn.jobs.push((waiting.ticket, waiting.who));
                jobs.push((waiting.job, how));
            }
            drop(state);
            #[cfg(test)]
            self.most
                .fetch_max(jobs.len(), std::sync::atomic::Ordering::Relaxed);
            turn.jobs.reverse();
            jobs.reverse();
            turn.results = run(jobs);
            drop(turn);
            state = self.lock();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn first(jobs: usize) -> Vec<(usize, ())> {
        (0..jobs).map(|at| (at, ())).collect()
    }

    fn all(jobs: &[&usize]) -> Vec<(usize, ())> {
        first(jobs.len())
    }

    fn same(jobs: Vec<(usize, ())>) -> Vec<usize> {
        jobs.into_iter().map(|(job, ())| job).collect()
    }

    #[test]
    fn everyone_gets_the_own_result() {
        let meeting = Meeting::default();
        let (turns, jobs) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for who in 0..6 {
                let (meeting, turns, jobs) = (&meeting, &turns, &jobs);
                scope.spawn(move || {
                    for round in 0..200 {
                        let job = who * 1000 + round;
                        // Three at a time, the oldest first.
                        let choose = |all: &[&usize]| first(all.len().min(3));
                        let done = meeting.join(who as u64, job, choose, |work| {
                            assert!((1..=3).contains(&work.len()));
                            turns.fetch_add(1, Ordering::Relaxed);
                            jobs.fetch_add(work.len(), Ordering::Relaxed);
                            work.iter().map(|(job, ())| job * 2).collect()
                        });
                        assert_eq!(done, Some(job * 2));
                    }
                });
            }
        });
        let (turns, jobs) = (turns.into_inner(), jobs.into_inner());
        assert_eq!(jobs, 1200);
        assert!(turns < 1200, "nothing was done together");
    }

    /// Those that were together once stay together while their own work is short.
    #[test]
    fn a_turn_waits_for_the_last_ones() {
        let meeting = Meeting::default();
        let together = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for who in 0..4u64 {
                let (meeting, together) = (&meeting, &together);
                scope.spawn(move || {
                    for _ in 0..50 {
                        meeting.join(who, 0, all, |work| {
                            std::thread::sleep(Duration::from_millis(2));
                            if work.len() == 4 {
                                together.fetch_add(1, Ordering::Relaxed);
                            }
                            same(work)
                        });
                        std::thread::sleep(Duration::from_micros(300 * who));
                    }
                });
            }
        });
        let together = together.into_inner();
        assert!(together >= 35, "{together} of 50 turns were for all");
    }

    #[test]
    fn a_panic_does_not_block_the_others() {
        let meeting: Meeting<usize, usize> = Meeting::default();
        std::thread::scope(|scope| {
            let failed = scope.spawn(|| meeting.join(0, 1, all, |_| panic!("on purpose")));
            assert!(failed.join().is_err());
            assert_eq!(meeting.join(1, 2, all, same), Some(2));
        });
    }
}
