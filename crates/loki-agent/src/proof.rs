//! Proofreading. What a program has computed is mostly right, and the table in an answer too.
//! But the sentences around it say "the only one" or "in October" where the table shows
//! something else. A large model finds these mistakes when it is asked for nothing else.

use serde_json::{json, Value};

use crate::check::numbers;
use crate::model::{Ask, Model, ModelError};
use crate::prompt::text_of;
use crate::run::Options;

/// Tokens that this takes about, and at most.
const USUAL: f64 = 500.0;
const MOST: usize = 2000;
/// Nobody wants to wait longer for it, in milliseconds.
const PATIENCE: f64 = 20_000.0;
/// Mistakes that one correction can deal with.
const MISTAKES: usize = 5;
const LONGEST: usize = 8000;
/// Letters of what was computed, about 1000 tokens.
const EVIDENCE: usize = 3000;

fn is_row(line: &str) -> bool {
    let line = line.trim();
    line.starts_with('|') && line.ends_with('|') && line.len() > 4
}

/// Does the answer have a table with numbers, and sentences that may be about it?
pub(crate) fn is_worth(answer: &str, milliseconds_a_token: f64) -> bool {
    if answer.len() > LONGEST || milliseconds_a_token * USUAL > PATIENCE {
        return false;
    }
    let (rows, words): (Vec<&str>, Vec<&str>) = answer.lines().partition(|line| is_row(line));
    let numbers = |row: &&&str| numbers(row).len() >= 2;
    rows.iter().filter(numbers).count() >= 2
        && words.iter().map(|line| line.len()).sum::<usize>() > 80
}

/// What programs have printed in this turn, the end of it if it is long.
fn computed(turn: &[Value]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut room = EVIDENCE;
    for message in turn.iter().rev() {
        let printed = message["role"] == "tool" && message["name"] == "run_code";
        if !printed || message["failed"] == true {
            continue;
        }
        let text = text_of(message);
        let from = text.char_indices().rev().take(room).last();
        let part = &text[from.map_or(0, |(at, _)| at)..];
        room -= part.chars().count();
        parts.push(part.trim().to_owned());
        if room == 0 {
            break;
        }
    }
    parts.reverse();
    parts.join("\n\n")
}

/// The sentences of `answer` that the numbers of `turn` contradict, and why.
pub(crate) fn read(
    model: &dyn Model,
    turn: &[Value],
    answer: &str,
    options: &Options,
) -> Result<Vec<String>, ModelError> {
    let computed = computed(turn);
    let request = format!(
        "Proofread this answer. What was computed for it and the numbers in its table are right, \
         and so are sums and counts. The sentences around the table may be wrong.\n\n\
         <computed>\n{computed}\n</computed>\n\n<answer>\n{answer}\n</answer>\n\nGo through \
         the sentences outside of the table that compare: who is larger in which month, words \
         like only, all, every, first, most, fewest, overtook, grew, fell, and differences that \
         are named. Leave out those that only repeat a number, like \"with only 12 sold\". Take a \
         sentence together with its exception, like \"every one but rye\". Reply with nothing but \
         a table that has a row for each:\n\n\
         | Words of the sentence | Numbers above that decide it | Verdict |\n|---|---|---|\n\
         | \"the only one that grew\" | rye 4 to 5, bun 6 to 9 | wrong: rye grew as well |\n\
         | \"more than in May\" | June 7, May 3 | fits |\n\
         | \"the cheapest\" | no other price is above | wrong: not computed |\n\n\
         Loose words like about, almost, flat or real fit."
    );
    let messages = [json!({"role": "user", "content": request})];
    let ask = Ask {
        messages: &messages,
        tools: None,
        // Thinking takes twice as long and finds the same.
        effort: Some("none"),
        temperature: Some(0.0),
        seed: options.seed,
        tokens: MOST.min(options.tokens),
    };
    match model.ask(&ask, &mut |_| ()) {
        Ok(reply) if !reply.cut => Ok(mistakes(&reply.text)),
        Err(ModelError::Stopped) => Err(ModelError::Stopped),
        // The answer is not worse without this.
        Ok(_) | Err(_) => Ok(Vec::new()),
    }
}

fn mistakes(table: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for line in table.lines().filter(|line| is_row(line)) {
        let cells: Vec<&str> = line.trim().trim_matches('|').split('|').collect();
        let [words, .., verdict] = cells[..] else {
            continue;
        };
        let verdict = verdict.trim_matches([' ', '*']);
        let is_wrong = verdict
            .get(..5)
            .is_some_and(|start| start.eq_ignore_ascii_case("wrong"));
        if is_wrong {
            let why = verdict[5..].trim_matches([' ', '*', ':']);
            found.push(format!("{}: {why}", words.trim()));
        }
    }
    found.dedup();
    found.truncate(MISTAKES);
    found
}

pub(crate) fn note(mistakes: &[String]) -> String {
    format!(
        "[Automatic check of your answer. These words do not seem to fit the numbers:\n- {}\n\
         Look at the numbers again. Then write the whole answer once more with what is wrong put \
         right or left out and everything else as it was, without mentioning this check.]",
        mistakes.join("\n- ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_tables_with_sentences_are_proofread() {
        let table =
            "| Item | Sep | Oct |\n|---|---:|---:|\n| Bread | 10.50 | 12 |\n| Cake | 9 | 8 |\n";
        let words = "Bread grew most. It is the only one that sold more in October than in September, and it overtook cake.";
        assert!(is_worth(&format!("{table}\n{words}"), 6.0));
        assert!(!is_worth(&format!("{table}\n{words}"), 60.0), "too slow");
        assert!(!is_worth(table, 6.0) && !is_worth(words, 6.0));
        let names = "| Name | Kind |\n|---|---|\n| a | b |\n| c | d |\n";
        assert!(!is_worth(&format!("{names}\n{words}"), 6.0));
    }

    #[test]
    fn mistakes_are_the_rows_that_say_wrong() {
        let table = "| Words | Numbers | Verdict |\n|---|---|---|\n\
                     | \"the only one\" | rye 4 to 5 | wrong: rye grew as well |\n\
                     | \"more than in May\" | 7, 3 | fits |\n\
                     | \"in October\" | 4 | 5 | **Wrong**: in November |";
        let found = mistakes(table);
        assert_eq!(
            found,
            [
                "\"the only one\": rye grew as well",
                "\"in October\": in November"
            ]
        );
        assert!(mistakes("Nothing is wrong.").is_empty());
        assert!(note(&found).contains("- \"in October\": in November\n"));
    }

    #[test]
    fn what_programs_have_printed_is_the_evidence() {
        let result =
            |name: &str, text: &str| json!({"role": "tool", "name": name, "content": text});
        let mut failed = result("run_code", "no");
        failed["failed"] = true.into();
        let turn = [
            result("run_code", "one"),
            result("read_file", "a file"),
            failed,
            result("run_code", "two\n"),
        ];
        assert_eq!(computed(&turn), "one\n\ntwo");
        let long = "ä".repeat(EVIDENCE);
        let turn = [result("run_code", "one"), result("run_code", &long)];
        assert_eq!(computed(&turn), long);
    }
}
