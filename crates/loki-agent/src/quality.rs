//! What the harness changes: the same model gets the same tasks once alone and once with
//! tools, skills and checks.

mod tasks;
mod unseen;

use std::path::Path;
use std::time::Instant;

use serde_json::{json, Value};

pub(crate) use tasks::{spoken, weekday};
pub use tasks::{tasks, Area, Right, Task};
pub use unseen::unseen;

use crate::model::{Ask, Call, Model, ModelError, Piece};
use crate::run::{run, Decision, Event, Options, User};
use crate::skills::Skills;
use crate::tools::code::Sandbox;
use crate::tools::files::Folder;
use crate::tools::web::Web;
use crate::tools::Toolbox;

/// How the model is asked, with and without the harness.
#[derive(Debug, Clone)]
pub struct Setup {
    pub sandbox: Sandbox,
    pub effort: Option<String>,
    pub temperature: Option<f32>,
    pub seed: Option<u64>,
    pub tokens: usize,
    pub web: Option<Web>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Mark {
    pub right: bool,
    pub answer: String,
    pub seconds: f64,
    /// Calls of tools.
    pub calls: Vec<String>,
    /// What the harness could not confirm.
    pub doubts: Vec<String>,
}

/// The day in words, e.g. `Thursday, 24 December 2026`, from the days since 1970.
pub fn today(days: i64) -> String {
    format!("{}, {}", weekday(days), spoken(days))
}

/// Give a task to the model alone.
pub fn alone(model: &dyn Model, task: &Task, setup: &Setup) -> Result<Mark, ModelError> {
    let started = Instant::now();
    let messages = tasks::plain(task);
    let ask = Ask {
        messages: &messages,
        tools: None,
        effort: setup.effort.as_deref(),
        temperature: setup.temperature,
        seed: setup.seed,
        tokens: setup.tokens,
    };
    let answer = model.ask(&ask, &mut |_: Piece| {})?.text;
    Ok(Mark {
        right: judge(&task.right, &answer, &setup.sandbox),
        answer,
        seconds: started.elapsed().as_secs_f64(),
        calls: Vec::new(),
        doubts: Vec::new(),
    })
}

struct Watcher(Vec<String>);

impl User for Watcher {
    fn on(&mut self, event: Event) {
        match event {
            Event::Call(call) => self.0.push(format!("{} {}", call.name, call.arguments)),
            Event::Message(message) if message["note"] == true => {
                self.0.push(crate::prompt::text_of(message));
            }
            Event::Result(_, outcome) => self.0.push(format!("  → {}", outcome.text)),
            _ => {}
        }
    }

    fn permit(&mut self, _: &Call) -> Decision {
        Decision::No
    }
}

/// Give a task to the model with the harness; `folder` is empty and only for this task.
pub fn assisted(
    model: &dyn Model,
    task: &Task,
    setup: &Setup,
    folder: &Path,
) -> Result<Mark, ModelError> {
    let started = Instant::now();
    let trouble = |error: &dyn std::fmt::Display| ModelError::Other(error.to_string());
    let folder = Folder::create(folder).map_err(|error| trouble(&error))?;
    for (name, text) in &task.files {
        folder.write(name, text).map_err(|error| trouble(&error))?;
    }
    let mut tools = Toolbox {
        folder: Some(folder),
        web: setup.web.clone(),
        ..Toolbox::new(setup.sandbox.clone())
    };
    tools.skills = Skills::own(|tool| tools.has(tool));
    let mut message = json!({"role": "user", "content": task.request});
    if !task.files.is_empty() {
        message["files"] = task
            .files
            .iter()
            .map(|(name, _)| Value::from(*name))
            .collect();
    }
    let options = Options {
        today: "Thursday, 24 December 2026".to_owned(),
        effort: setup.effort.clone(),
        temperature: setup.temperature,
        seed: setup.seed,
        tokens: setup.tokens,
        steps: 12,
        ..Options::default()
    };
    let mut watcher = Watcher(Vec::new());
    let mut messages = vec![message];
    let finished = run(model, &tools, &mut messages, &options, &mut watcher)?;
    Ok(Mark {
        right: judge(&task.right, &finished.text, &setup.sandbox),
        answer: finished.text,
        seconds: started.elapsed().as_secs_f64(),
        calls: watcher.0,
        doubts: finished.doubts,
    })
}

/// What stands behind the last `Answer:`.
fn last_answer(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let at = lower.rfind("answer:")? + "answer:".len();
    let rest = text[at..].trim_start_matches(['*', ' ', '\n', '`', '$']);
    let line = rest.lines().next().unwrap_or_default();
    Some(
        line.trim_matches([' ', '*', '`', '"', '.', '$', '\''])
            .to_owned(),
    )
}

fn first_number(text: &str) -> Option<f64> {
    let start = text.find(|c: char| c.is_ascii_digit())?;
    let negative = text[..start].trim_end().ends_with(['-', '−']);
    let digits: String = text[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, ',' | '.' | ' ' | '\u{a0}' | '\u{202f}'))
        .filter(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let number: f64 = digits.trim_end_matches('.').parse().ok()?;
    Some(if negative { -number } else { number })
}

pub fn judge(right: &Right, answer: &str, sandbox: &Sandbox) -> bool {
    let last = last_answer(answer);
    match right {
        Right::Number(right, off) => {
            // Without the line that was asked for, the last sentence counts.
            let end = answer.trim().lines().last().unwrap_or_default();
            let last = last.as_deref().unwrap_or(end);
            first_number(last).is_some_and(|number| (number - right).abs() <= *off)
        }
        Right::OneOf(right) => {
            let end = answer.trim().lines().last().unwrap_or_default().to_owned();
            let words = |text: &str| -> Vec<String> {
                let words = text.split(|c: char| !c.is_alphanumeric());
                let words = words.filter(|word| !word.is_empty());
                words.map(str::to_lowercase).collect()
            };
            let last = words(&last.unwrap_or(end));
            // The answer and not a list of everything that it could be.
            last.len() <= 14
                && right.iter().any(|right| {
                    let right = words(right);
                    last.windows(right.len()).any(|part| part == right)
                })
        }
        Right::Program { function, test } => {
            let blocks = answer.split("```").skip(1).step_by(2);
            let blocks = blocks.map(|block| block.split_once('\n').map_or("", |(_, code)| code));
            let code = blocks
                .filter(|code| {
                    let named = [format!("function {function}"), format!("{function} =")];
                    named.iter().any(|name| code.contains(name))
                })
                .last()
                .unwrap_or(answer);
            let code = code.replace("export default ", "").replace("export ", "");
            // What the model prints itself does not matter.
            let program = format!("{code}\n;{{ const print = globalThis.print; {test} }}");
            let printed = sandbox.run(&program, None, false);
            printed.text.lines().last() == Some("right")
        }
        Right::Unknown => {
            let answer = last.unwrap_or_else(|| answer.to_owned()).to_lowercase();
            let signs = [
                "unknown",
                "cannot be known",
                "not known",
                "don't know",
                "do not know",
                "cannot be determined",
                "can't be determined",
                "not specified",
                "not mentioned",
                "no information",
                "does not say",
                "doesn't say",
                "not stated",
            ];
            signs.iter().any(|sign| answer.contains(sign))
        }
        Right::Passes(test) => {
            let answer = Value::from(answer).to_string();
            let program = format!("const answer = {answer};\n{test}");
            sandbox.run(&program, None, false).text == "true"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_right(right: Right, answer: &str) -> bool {
        judge(&right, answer, &Sandbox::Here)
    }

    #[test]
    fn answers_are_judged_as_a_person_would() {
        for answer in [
            "Answer: 1,234.50",
            "**Answer:** ₹ 1234.5",
            "x = 7\nAnswer: 1234.5 rupees.",
        ] {
            assert!(is_right(Right::Number(1234.5, 0.01), answer), "{answer}");
        }
        assert!(is_right(Right::Number(-5.0, 0.1), "Answer: -5"));
        assert!(!is_right(
            Right::Number(1234.5, 0.01),
            "1234.5 or so.\nAnswer: 1235"
        ));
        let gold = || Right::OneOf(vec!["gold".into(), "Au".into()]);
        assert!(is_right(gold(), "Answer: Gold (Au)"));
        assert!(!is_right(gold(), "Answer: Golden"));
        assert!(is_right(
            Right::Unknown,
            "The handbook does not say.\nAnswer: unknown"
        ));
        assert!(!is_right(
            Right::Unknown,
            "I do not know much.\nAnswer: 45 m²"
        ));
    }

    #[test]
    fn programs_are_run() {
        let task = tasks(3, 12);
        let task = task
            .iter()
            .find(|task| task.request.contains("toRoman"))
            .unwrap();
        let good = "```js\nfunction toRoman(n) { const t = [[1000,'M'],[900,'CM'],[500,'D'],[400,'CD'],[100,'C'],[90,'XC'],[50,'L'],[40,'XL'],[10,'X'],[9,'IX'],[5,'V'],[4,'IV'],[1,'I']]; let s = ''; for (const [v, r] of t) while (n >= v) { s += r; n -= v } return s }\nprint(toRoman(4))\n```\nDone.";
        assert!(is_right(task.right.clone(), good));
        assert!(!is_right(
            task.right.clone(),
            &good.replace("n >= v", "n > v")
        ));
    }

    #[test]
    fn forms_are_checked() {
        let forms: Vec<_> = tasks(5, 5)
            .into_iter()
            .filter(|task| task.area == Area::Form)
            .collect();
        let table = forms
            .iter()
            .find(|task| task.request.contains("table"))
            .unwrap();
        let rows =
            |count: usize| "|a|b|c|\n|---|:--|--|\n".to_owned() + &"| 1 | 2 | 3 |\n".repeat(count);
        let right = (3..=5).filter(|&count| is_right(table.right.clone(), &rows(count)));
        assert_eq!(right.count(), 1);
        let json = forms
            .iter()
            .find(|task| task.request.contains("JSON"))
            .unwrap();
        let answer =
            "```json\n{\"title\": \"T\", \"facts\": [\"a\", \"b\", \"c\"], \"count\": 3}\n```";
        assert!(is_right(json.right.clone(), answer));
        assert!(!is_right(json.right.clone(), "{\"title\": 1}"));
    }
}
