//! Calls that a model wrote nearly right: JSON with small mistakes, and calls inside of
//! ordinary text.

use serde_json::{Map, Number, Value};

/// JSON as models write it: also with single quotes, line breaks inside of texts, commas
/// too many, `True` and `None` of Python, names without quotes, or without its end.
pub fn lenient(text: &str) -> Option<Value> {
    let text = text.trim();
    let strict = serde_json::from_str(text).ok();
    let value = strict.or_else(|| {
        let mut reader = Reader {
            rest: text,
            depth: 0,
        };
        reader.value()
    })?;
    matches!(value, Value::Object(_) | Value::Array(_)).then_some(value)
}

struct Reader<'a> {
    rest: &'a str,
    depth: usize,
}

impl Reader<'_> {
    fn space(&mut self) {
        self.rest = self.rest.trim_start();
    }

    fn take(&mut self, wanted: char) -> bool {
        self.space();
        let rest = self.rest.strip_prefix(wanted);
        self.rest = rest.unwrap_or(self.rest);
        rest.is_some()
    }

    fn value(&mut self) -> Option<Value> {
        self.space();
        self.depth += 1;
        if self.depth > 64 {
            return None;
        }
        let value = match self.rest.chars().next()? {
            '{' => {
                self.take('{');
                let mut map = Map::new();
                loop {
                    while self.take(',') {}
                    if self.take('}') || self.rest.is_empty() {
                        break;
                    }
                    let name = match self.rest.chars().next()? {
                        '"' | '\'' => self.text()?,
                        _ => self.word(),
                    };
                    if name.is_empty() || !self.take(':') {
                        // The text ended inside of a name.
                        if self.rest.is_empty() {
                            break;
                        }
                        return None;
                    }
                    self.space();
                    if self.rest.is_empty() {
                        break;
                    }
                    let value = self.value()?;
                    map.insert(name, value);
                }
                Value::Object(map)
            }
            '[' => {
                self.take('[');
                let mut values = Vec::new();
                loop {
                    while self.take(',') {}
                    if self.take(']') || self.rest.is_empty() {
                        break;
                    }
                    values.push(self.value()?);
                }
                Value::Array(values)
            }
            '"' | '\'' => Value::String(self.text()?),
            _ => match self.word().as_str() {
                "true" | "True" => Value::Bool(true),
                "false" | "False" => Value::Bool(false),
                "null" | "None" | "undefined" => Value::Null,
                word => match (word.parse::<i64>(), word.parse::<f64>()) {
                    (Ok(whole), _) => whole.into(),
                    (_, Ok(number)) => Value::Number(Number::from_f64(number)?),
                    _ => return None,
                },
            },
        };
        self.depth -= 1;
        Some(value)
    }

    fn word(&mut self) -> String {
        self.space();
        let ends = |c: char| c.is_whitespace() || matches!(c, ',' | ':' | '}' | ']' | '{' | '[');
        let end = self.rest.find(ends).unwrap_or(self.rest.len());
        let (word, rest) = self.rest.split_at(end);
        self.rest = rest;
        word.to_owned()
    }

    fn text(&mut self) -> Option<String> {
        let quote = self.rest.chars().next()?;
        let mut text = String::new();
        let mut characters = self.rest[1..].char_indices();
        while let Some((at, c)) = characters.next() {
            match c {
                '\\' => match characters.next().map(|(_, c)| c) {
                    Some('n') => text.push('\n'),
                    Some('t') => text.push('\t'),
                    Some('r') => text.push('\r'),
                    Some('b') => text.push('\u{8}'),
                    Some('f') => text.push('\u{c}'),
                    Some('u') => {
                        let mut unit = || {
                            let digits: String =
                                characters.by_ref().take(4).map(|(_, c)| c).collect();
                            u16::from_str_radix(&digits, 16).ok()
                        };
                        let mut units = vec![unit()?];
                        if (0xd800..0xdc00).contains(&units[0]) {
                            characters.nth(1);
                            let digits: String =
                                characters.by_ref().take(4).map(|(_, c)| c).collect();
                            units.extend(u16::from_str_radix(&digits, 16).ok());
                        }
                        text.push_str(&String::from_utf16_lossy(&units));
                    }
                    Some(other @ ('"' | '\'' | '\\' | '/' | '`' | '\n')) => text.push(other),
                    // Not an escape of JSON, e.g. in a regular expression.
                    Some(other) => text.extend(['\\', other]),
                    None => {}
                },
                c if c == quote => {
                    // A quote inside of the text that was not escaped is followed by more
                    // text, the one at the end by what may follow a value.
                    let after = self.rest[1 + at + 1..].trim_start();
                    if after.is_empty() || after.starts_with([',', '}', ']', ':']) {
                        self.rest = &self.rest[1 + at + 1..];
                        return Some(text);
                    }
                    text.push(c);
                }
                c => text.push(c),
            }
        }
        self.rest = "";
        Some(text)
    }
}

/// A call as its name and arguments.
type Named = (String, Value);

fn named(value: &Value) -> Option<Named> {
    let inner = if value["function"].is_object() {
        &value["function"]
    } else {
        value
    };
    let name = ["name", "tool", "tool_name", "function"]
        .iter()
        .find_map(|field| inner[*field].as_str())?;
    let arguments = ["arguments", "parameters", "args", "input"]
        .iter()
        .find_map(|field| inner.get(*field))?;
    let arguments = match arguments {
        Value::String(text) => lenient(text).unwrap_or_else(|| arguments.clone()),
        other => other.clone(),
    };
    Some((name.to_owned(), arguments))
}

/// The calls in a reply, and the reply without them. A call is JSON between `<tool_call>`
/// tags or JSON that is all of the text; `known` tells the names of tools.
pub fn calls_in(text: &str, known: impl Fn(&str) -> bool) -> (String, Vec<Named>) {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let mut calls = Vec::new();
    if text.contains(OPEN) {
        let mut left = String::new();
        let mut rest = text;
        while let Some((before, after)) = rest.split_once(OPEN) {
            left.push_str(before);
            let (inside, after) = after.split_once(CLOSE).unwrap_or((after, ""));
            match lenient(without_fence(inside)) {
                Some(Value::Array(values)) => calls.extend(values.iter().filter_map(named)),
                Some(value) => calls.extend(named(&value)),
                None => {}
            }
            rest = after;
        }
        left.push_str(rest);
        return (left.trim().to_owned(), calls);
    }
    let start = text.find("```json").or_else(|| text.find("```\n{"));
    let whole = match start {
        Some(start) => (&text[..start], without_fence(&text[start..])),
        None => ("", text.trim()),
    };
    if whole.1.starts_with(['{', '[']) {
        let found = match serde_json::from_str(whole.1.trim()) {
            Ok(Value::Array(values)) => values.iter().map(named).collect(),
            Ok(value) => named(&value).map(|call| vec![call]),
            Err(_) => None,
        };
        let found = found.filter(|found| !found.is_empty() && found.iter().all(|(n, _)| known(n)));
        if let Some(found) = found {
            return (whole.0.trim().to_owned(), found);
        }
    }
    (text.to_owned(), calls)
}

fn without_fence(text: &str) -> &str {
    let text = text.trim();
    let Some(rest) = text.strip_prefix("```") else {
        return text;
    };
    let body = rest.split_once('\n').map_or("", |(_, body)| body);
    body.split("\n```").next().unwrap_or(body).trim()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_with_mistakes_is_read() {
        for (text, value) in [
            ("{\"code\": \"a\nb\"}", json!({"code": "a\nb"})),
            ("{'a': True, 'b': None,}", json!({"a": true, "b": null})),
            ("{path: \"x\", \"n\": 3", json!({"path": "x", "n": 3})),
            (
                r#"{"code": "print("hi")"}"#,
                json!({"code": "print(\"hi\")"}),
            ),
            (
                r#"{"re": "\d+\s", "u": "é\ud83d\ude00"}"#,
                json!({"re": "\\d+\\s", "u": "é😀"}),
            ),
            ("[1, 2.5, \"x\", ]", json!([1, 2.5, "x"])),
            (
                r#"{"content": "cut off he"#,
                json!({"content": "cut off he"}),
            ),
        ] {
            assert_eq!(lenient(text), Some(value), "{text}");
        }
        for text in ["", "hello", "{{{{", "{a b}", "5", "{\"a\": é}"] {
            assert_eq!(lenient(text), None, "{text}");
        }
    }

    #[test]
    fn calls_are_found_in_text() {
        let known = |name: &str| name == "run_code";
        let call = |code: &str| ("run_code".to_owned(), json!({"code": code}));
        let text = "Let me see.\n<tool_call>\n{\"name\": \"run_code\", \"arguments\": {\"code\": \"1\"}}\n</tool_call><tool_call>{\"name\": \"run_code\", \"arguments\": \"{\\\"code\\\": \\\"2\\\"}\"}";
        let found = calls_in(text, known);
        assert_eq!(
            found,
            ("Let me see.".to_owned(), vec![call("1"), call("2")])
        );
        let fenced =
            "Now:\n```json\n{\"name\": \"run_code\", \"parameters\": {\"code\": \"3\"}}\n```";
        assert_eq!(
            calls_in(fenced, known),
            ("Now:".to_owned(), vec![call("3")])
        );
        // An answer that happens to be JSON is an answer.
        let answer = r#"{"name": "Ann", "arguments": 3}"#;
        assert_eq!(calls_in(answer, known), (answer.to_owned(), vec![]));
        assert_eq!(calls_in("plain {text}", known).1, vec![]);
    }
}
