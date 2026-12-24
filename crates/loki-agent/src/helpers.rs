//! Large work in parts: helpers solve them at the same time, each in a conversation of its
//! own and with the same tools.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::time::Duration;

use serde_json::{json, Value};

use crate::model::{Call, Model, ModelError};
use crate::run::{Decision, Event, Finished, Options, User};
use crate::tools::{shorten, Outcome, Toolbox};

/// Helpers that one call can ask for.
pub const MOST_HELPERS: usize = 32;

/// What a helper does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Doing {
    /// It has begun, or answers.
    Working,
    /// It uses this tool.
    Tool(String),
    Done,
    Failed,
}

/// News of helper `at` of a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct News {
    pub at: usize,
    pub task: String,
    pub doing: Doing,
}

struct Helper<'a> {
    at: usize,
    task: &'a str,
    news: Sender<News>,
    stopped: &'a AtomicBool,
}

impl Helper<'_> {
    fn tell(&self, doing: Doing) {
        let _ = self.news.send(News {
            at: self.at,
            task: self.task.to_owned(),
            doing,
        });
    }
}

impl User for Helper<'_> {
    fn on(&mut self, event: Event) {
        match event {
            Event::Call(call) => self.tell(Doing::Tool(call.name.clone())),
            Event::Result(..) => self.tell(Doing::Working),
            _ => {}
        }
    }

    /// Nobody can ask the user in the name of a helper.
    fn permit(&mut self, _: &Call) -> Decision {
        Decision::No
    }

    fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }
}

/// The tasks of a call, also when the model has written them as one text.
fn tasks_of(call: &Call) -> Vec<String> {
    let tasks: Vec<String> = match &call.arguments["tasks"] {
        Value::Array(tasks) => tasks
            .iter()
            .map(|task| match task {
                Value::String(text) => text.clone(),
                other => {
                    let named = ["task", "prompt", "description"];
                    let text = named.iter().find_map(|name| other[*name].as_str());
                    text.map_or_else(|| other.to_string(), str::to_owned)
                }
            })
            .collect(),
        Value::String(text) => text.lines().map(str::to_owned).collect(),
        _ => Vec::new(),
    };
    let tasks = tasks.iter().map(|task| task.trim().to_owned());
    tasks.filter(|task| !task.is_empty()).collect()
}

/// Let one helper work on each task of `call`. Their answers have about `most` characters.
pub(crate) fn run(
    model: &dyn Model,
    tools: &Toolbox,
    options: &Options,
    call: &Call,
    most: usize,
    user: &mut dyn User,
) -> Outcome {
    let tasks = tasks_of(call);
    if tasks.len() < 2 {
        return Outcome::bad("Give at least two tasks. Do a single one yourself.");
    }
    if tasks.len() > MOST_HELPERS {
        return Outcome::bad(format!("Give at most {MOST_HELPERS} tasks at once."));
    }
    let tools = Toolbox {
        helpers: false,
        is_first: false,
        // These need the program of the user, which waits for this call.
        page: false,
        only: None,
        ..tools.clone()
    };
    let stopped = AtomicBool::new(false);
    let (news, heard) = channel();
    let mut results: Vec<Result<Finished, ModelError>> = Vec::new();
    std::thread::scope(|scope| {
        let work = |(at, task): (usize, &String)| {
            let (news, tools, stopped) = (news.clone(), &tools, &stopped);
            let task = task.clone();
            scope.spawn(move || {
                let mut helper = Helper {
                    at,
                    task: &task,
                    news,
                    stopped,
                };
                helper.tell(Doing::Working);
                let mut messages = vec![json!({"role": "user", "content": task})];
                let done = crate::run(model, tools, &mut messages, options, &mut helper);
                helper.tell(if done.is_ok() {
                    Doing::Done
                } else {
                    Doing::Failed
                });
                done
            })
        };
        let threads: Vec<_> = tasks.iter().enumerate().map(work).collect();
        drop(news);
        loop {
            use std::sync::mpsc::RecvTimeoutError::{Disconnected, Timeout};
            match heard.recv_timeout(Duration::from_millis(100)) {
                Ok(news) => user.on(Event::Helper(call, &news)),
                Err(Timeout) => {}
                Err(Disconnected) => break,
            }
            if user.stopped() {
                stopped.store(true, Ordering::Relaxed);
            }
        }
        let failed = |_| Err(ModelError::Other("the helper failed".to_owned()));
        results.extend(
            threads
                .into_iter()
                .map(|thread| thread.join().unwrap_or_else(failed)),
        );
    });
    let share = (most / tasks.len()).max(400);
    let mut lines = Vec::new();
    for (at, (task, result)) in tasks.iter().zip(&results).enumerate() {
        lines.push(format!("## {}. {}", at + 1, shorten(task, 200)));
        lines.push(match result {
            Ok(finished) => shorten(&finished.text, share),
            Err(error) => format!("Failed: {error}"),
        });
        for doubt in result.iter().flat_map(|finished| &finished.doubts) {
            lines.push(format!("Not confirmed: {doubt}"));
        }
    }
    Outcome {
        ok: results.iter().any(Result::is_ok),
        ..Outcome::good(lines.join("\n"))
    }
}

/// Is a request about several things that can be done at the same time?
pub(crate) fn may_help(request: &Value, text: &str) -> bool {
    let files = request["files"].as_array().map_or(0, Vec::len);
    let lower = format!(" {} ", text.to_lowercase());
    let words = [
        " each ",
        " every ",
        " all ",
        " several ",
        " in parallel",
        "at the same time",
        " agents",
        " helpers",
        " compare ",
        " for the following",
        " jede",
        " alle ",
        " har ek ",
        " sabhi ",
        " sab ",
        " प्रत्येक",
        " हर ",
        " सभी ",
    ];
    let items = text.lines().filter(|line| {
        let line = line.trim_start();
        let number = line.trim_start_matches(|c: char| c.is_ascii_digit());
        line.starts_with(['-', '*', '•'])
            || (number.len() < line.len() && number.starts_with(['.', ')']))
    });
    files >= 3 || items.count() >= 3 || words.iter().any(|word| lower.contains(word))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Ask, Piece, Reply};
    use crate::tools::code::Sandbox;
    use std::sync::Barrier;

    /// Answers only when as many ask as there are helpers.
    struct Together(Barrier);

    impl Model for Together {
        fn ask(&self, ask: &Ask, _: &mut dyn FnMut(Piece)) -> Result<Reply, ModelError> {
            self.0.wait();
            let task = ask.messages.last().unwrap()["content"].as_str().unwrap();
            Ok(Reply {
                text: format!("done with {task}"),
                ..Reply::default()
            })
        }

        fn context(&self) -> usize {
            8000
        }
    }

    #[derive(Default)]
    struct Listener(Vec<News>);

    impl User for Listener {
        fn on(&mut self, event: Event) {
            if let Event::Helper(_, news) = event {
                self.0.push(news.clone());
            }
        }

        fn permit(&mut self, _: &Call) -> Decision {
            Decision::Later
        }
    }

    #[test]
    fn twenty_helpers_work_at_the_same_time() {
        let tasks: Vec<String> = (1..=20).map(|n| format!("part {n}")).collect();
        let call = Call {
            id: "call_1".to_owned(),
            name: "delegate".to_owned(),
            arguments: json!({"tasks": tasks}),
        };
        let mut listener = Listener::default();
        let outcome = run(
            &Together(Barrier::new(20)),
            &Toolbox::new(Sandbox::Here),
            &Options::default(),
            &call,
            20_000,
            &mut listener,
        );
        assert!(outcome.ok);
        for n in 1..=20 {
            let part = format!("## {n}. part {n}\ndone with part {n}");
            assert!(outcome.text.contains(&part), "{}", outcome.text);
        }
        let done = listener.0.iter().filter(|news| news.doing == Doing::Done);
        assert_eq!(done.count(), 20);
        let single = Call {
            arguments: json!({"tasks": ["all of it"]}),
            ..call
        };
        let model = Together(Barrier::new(1));
        let tools = Toolbox::new(Sandbox::Here);
        assert!(
            !run(
                &model,
                &tools,
                &Options::default(),
                &single,
                100,
                &mut listener
            )
            .ok
        );
    }

    #[test]
    fn helpers_are_offered_for_work_with_parts() {
        let none = json!({});
        assert!(may_help(
            &none,
            "Compare the climate of Oslo, Rome and Cairo"
        ));
        assert!(may_help(&none, "Translate:\n1. house\n2. tree\n3. river"));
        assert!(may_help(
            &json!({"files": ["a", "b", "c"]}),
            "What is in them?"
        ));
        assert!(!may_help(&none, "What is the capital of Peru?"));
        assert!(!may_help(&none, "In 2024. it rained\nmuch"));
    }
}
