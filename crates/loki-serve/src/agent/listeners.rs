//! Many agents, one connection: a browser opens only six to a server. A page listens once
//! and starts as many runs as it likes; every event says to which it belongs.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde_json::Value;
use tokio::sync::mpsc::{channel, Receiver, Sender};

use super::Stop;
use crate::common::new_id;

/// Events that wait for a slow reader before the runs wait as well.
const WAITING: usize = 1024;

#[derive(Default)]
pub struct Listeners(Mutex<HashMap<String, Listener>>);

struct Listener {
    /// None for runs whose request gets the events itself.
    events: Option<Sender<Value>>,
    runs: HashMap<String, Stop>,
}

impl Listeners {
    fn all(&self) -> MutexGuard<'_, HashMap<String, Listener>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A new listener, with a name that nobody can guess.
    pub fn open(&self) -> (String, Receiver<Value>) {
        let (events, received) = channel(WAITING);
        let id = new_id("listener-");
        let listener = Listener {
            events: Some(events),
            runs: HashMap::new(),
        };
        self.all().insert(id.clone(), listener);
        (id, received)
    }

    /// Nobody listens any more: end the runs.
    pub fn close(&self, id: &str) {
        let closed = self.all().remove(id);
        for stop in closed.iter().flat_map(|closed| closed.runs.values()) {
            stop.stop();
        }
    }

    pub fn sender(&self, id: &str) -> Result<Sender<Value>, &'static str> {
        let events = self
            .all()
            .get(id)
            .and_then(|listener| listener.events.clone());
        events.ok_or("There is no such listener.")
    }

    /// Note a run of a listener, and get the way for its events.
    pub fn start(&self, id: &str, run: &str, stop: &Stop) -> Result<Sender<Value>, &'static str> {
        let mut all = self.all();
        let listener = all.get_mut(id).ok_or("There is no such listener.")?;
        if listener.runs.contains_key(run) {
            return Err("A run of this name is going on.");
        }
        listener.runs.insert(run.to_owned(), stop.clone());
        listener.events.clone().ok_or("There is no such listener.")
    }

    /// Note a run whose events go to its own request.
    pub fn start_alone(&self, stop: &Stop) -> String {
        let id = new_id("alone-");
        let runs = HashMap::from([(String::new(), stop.clone())]);
        self.all()
            .insert(id.clone(), Listener { events: None, runs });
        id
    }

    pub fn end(&self, id: &str, run: &str) {
        let mut all = self.all();
        if let Some(listener) = all.get_mut(id) {
            listener.runs.remove(run);
            if listener.events.is_none() {
                all.remove(id);
            }
        }
    }

    pub fn stop(&self, id: &str, run: &str) -> bool {
        let all = self.all();
        let stop = all.get(id).and_then(|listener| listener.runs.get(run));
        stop.map(Stop::stop).is_some()
    }

    /// End every run, for example to load another model.
    pub fn stop_all(&self) {
        for stop in self
            .all()
            .values()
            .flat_map(|listener| listener.runs.values())
        {
            stop.stop();
        }
    }

    /// Runs that go on.
    pub fn runs(&self) -> usize {
        self.all()
            .values()
            .map(|listener| listener.runs.len())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_end_with_their_listener() {
        let listeners = Listeners::default();
        let (id, _received) = listeners.open();
        let (one, two, alone) = (Stop::new(), Stop::new(), Stop::new());
        assert!(listeners.start(&id, "a", &one).is_ok());
        assert!(listeners.start(&id, "a", &two).is_err());
        assert!(listeners.start(&id, "b", &two).is_ok());
        assert!(listeners.start("unknown", "c", &two).is_err());
        let single = listeners.start_alone(&alone);
        assert_eq!(listeners.runs(), 3);
        assert!(listeners.stop(&id, "a") && one.stopped() && !two.stopped());
        listeners.end(&id, "a");
        assert!(!listeners.stop(&id, "a"));
        listeners.close(&id);
        assert!(two.stopped() && !alone.stopped());
        listeners.end(&single, "");
        assert_eq!(listeners.runs(), 0);
    }
}
