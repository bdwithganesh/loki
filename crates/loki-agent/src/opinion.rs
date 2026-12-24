//! Second opinions: a question with one right result is solved again in another way, without
//! the first answer in sight. Mistakes of a model rarely come out the same twice, so results
//! that agree are worth more, and results that differ are worth a look.

use serde_json::{json, Value};

use crate::check::numbers;
use crate::model::{Call, Model, ModelError};
use crate::prompt::append;
use crate::run::{run, Decision, Event, Options, User};
use crate::tools::Toolbox;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Opinion {
    /// Another way gave the same.
    Same,
    /// Two other ways gave this instead.
    Other(String),
    /// Every way gave something else.
    Open(Vec<String>),
    /// No other way led to a result.
    None,
}

/// Lets nobody see the work, but ends when the user stops it.
struct Silent<'a>(&'a mut dyn User);

impl User for Silent<'_> {
    fn on(&mut self, _: Event) {}

    fn permit(&mut self, _: &Call) -> Decision {
        Decision::No
    }

    fn stopped(&self) -> bool {
        self.0.stopped()
    }
}

const IN_WORDS: &str =
    "\n\n[Think step by step in a few short sentences: what is given, who or what \
    each number counts, and what follows. If something that is needed is not given, the result is \
    unknown. End with a line \"Answer: \" and the result only.]";
const WITH_PROGRAM: &str = "\n\n[Solve this with run_code. First say in two sentences how the \
    result follows from what is given, then write the program and compare what it prints with the \
    question. If something that is needed is not given, the result is unknown. End with a line \
    \"Answer: \" and the result only.]";

/// Solve the last request of `messages` again and compare with `answer`. `messages` end with
/// that request and what was found in its files.
pub(crate) fn ask(
    model: &dyn Model,
    tools: &Toolbox,
    messages: &[Value],
    answer: &str,
    options: &Options,
    user: &mut dyn User,
) -> Result<Opinion, ModelError> {
    let files = messages.iter().any(|message| message["files"].is_array());
    let mut results: Vec<String> = Vec::new();
    for way in 0..2 {
        let in_words = way == 0 && !files;
        let mut messages = messages.to_vec();
        let request = messages
            .iter_mut()
            .rfind(|message| message["role"] == "user" && message.get("note").is_none());
        let Some(request) = request else {
            return Ok(Opinion::None);
        };
        append(
            &mut request["content"],
            if in_words { IN_WORDS } else { WITH_PROGRAM },
        );
        let options = Options {
            temperature: Some(options.temperature.unwrap_or(0.6)),
            seed: Some(options.seed.unwrap_or(7).wrapping_add(101 + way)),
            tokens: options.tokens.min(4000),
            steps: 4,
            pick_skill: false,
            check: false,
            opinions: false,
            plain: in_words,
            ..options.clone()
        };
        let finished = run(
            model,
            tools,
            &mut messages,
            &options,
            &mut Silent(&mut *user),
        );
        let text = match finished {
            Ok(finished) => finished.text,
            Err(ModelError::Stopped) => return Err(ModelError::Stopped),
            Err(_) => continue,
        };
        let Some(result) = result(&text) else {
            continue;
        };
        if agrees(answer, &result) {
            return Ok(Opinion::Same);
        }
        if results.iter().any(|known| same(known, &result)) {
            return Ok(Opinion::Other(result));
        }
        results.push(result);
    }
    Ok(match results.len() {
        0 => Opinion::None,
        _ => Opinion::Open(results),
    })
}

/// What stands behind the last `Answer:`.
pub(crate) fn result(text: &str) -> Option<String> {
    let at = text.to_ascii_lowercase().rfind("answer:")? + "answer:".len();
    let rest = text[at..].trim_start_matches(['*', ' ', '\n', '`', '$']);
    let line = rest.lines().next().unwrap_or_default();
    let line = line.trim_matches([' ', '*', '`', '"', '.', '$', '\'']);
    (!line.is_empty() && line.len() <= 160).then(|| line.to_owned())
}

/// The number that a short result consists of, whatever its unit.
fn number(result: &str) -> Option<(String, f64)> {
    let mut all = numbers(result);
    (all.len() == 1).then(|| all.remove(0))
}

/// Equal as far as the one with fewer decimals says.
fn close(a: &(String, f64), b: &(String, f64)) -> bool {
    let decimals = |written: &str| {
        let decimals = written.rsplit_once('.').map_or(0, |(_, after)| after.len());
        decimals.min(9) as i32
    };
    let step = 10f64.powi(-decimals(&a.0).min(decimals(&b.0)));
    let whole = decimals(&a.0) == 0 && decimals(&b.0) == 0;
    (a.1 - b.1).abs() <= if whole { 1e-9 } else { step * 0.51 }
}

fn words(text: &str) -> String {
    let words = text.split(|c: char| !c.is_alphanumeric());
    let words = words.filter(|word| !word.is_empty());
    format!(
        " {} ",
        words.map(str::to_lowercase).collect::<Vec<_>>().join(" ")
    )
}

fn same(a: &str, b: &str) -> bool {
    match (number(a), number(b)) {
        (Some(a), Some(b)) => close(&a, &b),
        _ => words(a) == words(b) || words(a).replace(' ', "") == words(b).replace(' ', ""),
    }
}

/// Does the answer, which may be a longer text, give this result?
pub(crate) fn agrees(answer: &str, expected: &str) -> bool {
    let said = result(answer);
    let said = said.as_deref().unwrap_or(answer);
    match number(expected) {
        Some(expected) => numbers(said).iter().any(|number| close(number, &expected)),
        None if same(said, expected) => true,
        None => words(said).contains(&words(expected)) || words(expected).contains(&words(said)),
    }
}

/// Does the answer give what a program printed, at least its last line?
pub(crate) fn shows(answer: &str, printed: &str) -> bool {
    let last = printed.trim().lines().next_back().unwrap_or_default();
    let last = last.rsplit_once(": ").map_or(last, |(_, value)| value);
    !last.is_empty() && agrees(answer, last)
}

/// The note for a model whose answer two other ways do not confirm.
pub(crate) fn note(result: &str) -> Value {
    let text = format!(
        "[This has been solved carefully in two other ways, and both gave: {result}. Write the \
         whole answer with this result and in the form that was asked for, with a short reason \
         if there is room for one. Do not mention this note.]"
    );
    json!({"role": "user", "content": text, "note": true, "settled": true})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_are_compared_by_value() {
        assert_eq!(result("x\n**Answer:** 4.41 %\n").as_deref(), Some("4.41 %"));
        assert!(agrees("The probability is about 4.41 %.", "4.4117"));
        assert!(agrees("So 5 children.\nAnswer: 5", "5 children"));
        assert!(!agrees("With 5 of them there are 6.\nAnswer: 6", "5"));
        assert!(agrees("That was a Friday.", "Friday"));
        assert!(!agrees("That was a Friday.", "Monday"));
        assert!(agrees("Answer: t o r c", "torc"));
        assert!(same("1,250.5", "1250.50 euros") && !same("1250", "1251"));
    }
}
