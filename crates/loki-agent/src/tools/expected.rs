//! Programs of models say in comments what a line should print:
//! `print(add(2, 3)); // 5`. This compares it with what the line did print. Models tend to
//! overlook that their own test has failed.

/// A line that prints, and the value that its comment names.
fn expectation(line: &str) -> Option<(&str, String)> {
    let at = comment(line)?;
    let (code, said) = (line[..at].trim(), line[at + 2..].trim());
    let mut said = said;
    let words = [
        "expected output",
        "expected",
        "output",
        "outputs",
        "prints",
        "print",
        "should be",
        "should print",
        "should return",
        "returns",
        "result",
        "->",
        "=>",
        "→",
        "=",
        ":",
        "is",
    ];
    // "Expected output: 5" and the like.
    while let Some(rest) = words.iter().find_map(|word| {
        let start = said.get(..word.len())?;
        start
            .eq_ignore_ascii_case(word)
            .then(|| said[word.len()..].trim_start())
    }) {
        said = rest;
    }
    let first = said.chars().next()?;
    let value = match first {
        '"' | '\'' | '`' => {
            let end = said[1..].find(first)?;
            said[1..=end].to_owned()
        }
        '[' | '{' => {
            let mut depth = 0;
            let end = said.char_indices().find(|(_, c)| {
                depth += match c {
                    '[' | '{' => 1,
                    ']' | '}' => -1,
                    _ => 0,
                };
                depth == 0
            })?;
            said[..=end.0].to_owned()
        }
        _ => {
            let word = said.split([' ', ',', ';', '(']).next().unwrap_or_default();
            let word = word.trim_end_matches('.');
            let named = ["true", "false", "null", "undefined", "NaN", "Infinity"].contains(&word);
            (named || word.parse::<f64>().is_ok()).then(|| word.to_owned())?
        }
    };
    Some((code, value))
}

/// Where `//` begins a comment and is not inside a text.
fn comment(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut quote = None;
    let mut at = 0;
    while at < bytes.len() {
        match (quote, bytes[at]) {
            (Some(_), b'\\') => at += 1,
            (Some(open), byte) if byte == open => quote = None,
            (None, byte @ (b'"' | b'\'' | b'`')) => quote = Some(byte),
            (None, b'/') if bytes.get(at + 1) == Some(&b'/') => return Some(at),
            _ => {}
        }
        at += 1;
    }
    None
}

fn prints(line: &str) -> bool {
    line.starts_with("print(") || line.starts_with("console.log(")
}

/// Tests of a program whose output differs from their comment.
pub fn failed(code: &str, printed: &str) -> Vec<String> {
    let statements: Vec<&str> = code
        .lines()
        .filter(|line| prints(line.trim_start()))
        .collect();
    // Only where every line that prints is a single one outside of functions and loops,
    // lines of the program and of the output belong together.
    let simple = |line: &&str| {
        let end = comment(line).unwrap_or(line.len());
        prints(line) && line[..end].trim_end().trim_end_matches(';').ends_with(')')
    };
    let output: Vec<&str> = printed
        .strip_suffix('\n')
        .unwrap_or(printed)
        .split('\n')
        .collect();
    let all = code.matches("print(").count() + code.matches("console.log(").count();
    if output.len() != statements.len() || all != output.len() || !statements.iter().all(simple) {
        return Vec::new();
    }
    let plain = |text: &str| text.replace(['"', '\'', '`', ' '], "");
    let mut failed = Vec::new();
    for (statement, output) in statements.into_iter().zip(output) {
        let Some((code, expected)) = expectation(statement) else {
            continue;
        };
        let same = match (output.trim().parse::<f64>(), expected.parse::<f64>()) {
            (Ok(output), Ok(expected)) => (output - expected).abs() <= expected.abs() * 1e-9,
            // Several values in one line, of which the comment may name the last.
            _ => plain(output) == plain(&expected) || plain(output).ends_with(&plain(&expected)),
        };
        let same = same && (expected.is_empty() == output.trim().is_empty());
        if !same {
            let output = if output.is_empty() {
                "an empty line"
            } else {
                output
            };
            failed.push(format!(
                "{} gives {}, but its comment says {}",
                code.trim_end_matches(';'),
                super::shorten(output, 120),
                if expected.is_empty() {
                    "an empty text"
                } else {
                    &expected
                }
            ));
        }
    }
    failed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_tests_are_found() {
        let code = "function f(a) {\n  return a; // 7\n}\nprint(f('0')); // Expected: '1'\n\
                    console.log(f(2)); // 2\nprint(f(\"//\")); // => \"//\"\nprint(f([1, 2])); // [1,2] merged\n\
                    print(f(3)); // the third";
        assert_eq!(
            failed(code, "0\n2\n//\n[1,2]\n3\n"),
            ["print(f('0')) gives 0, but its comment says 1"]
        );
        assert_eq!(
            failed("print(f('')); // Expected: '0'", "\n"),
            ["print(f('')) gives an empty line, but its comment says 0"]
        );
        assert!(failed("print(a + ' = ' + b); // 5", "2 + 3 = 5\n").is_empty());
        // Lines cannot be told apart.
        assert!(failed("for (const a of b)\n  print(a); // 1", "2\n3\n").is_empty());
        assert!(failed("print(f(1)); // 2", "a\nb\n").is_empty());
    }
}
