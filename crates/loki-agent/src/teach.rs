//! Tools for models that were never trained to use any: the system message explains them,
//! and calls and results are ordinary text.

use serde_json::{json, Value};

use crate::model::{Ask, Call, Model, ModelError, Piece, Reply};
use crate::prompt::{append, text_of};
use crate::repair;

const OPEN: &str = "<tool_call>";

pub(crate) struct Taught<'a>(pub(crate) &'a dyn Model);

impl Model for Taught<'_> {
    fn ask(&self, ask: &Ask, on: &mut dyn FnMut(Piece)) -> Result<Reply, ModelError> {
        let names: Vec<&str> = ask
            .tools
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|tool| tool["function"]["name"].as_str())
            .collect();
        let messages = translate(ask.messages, ask.tools);
        let ask = Ask {
            messages: &messages,
            tools: None,
            ..*ask
        };
        let mut shown = Shown::default();
        let mut reply = self.0.ask(&ask, &mut |piece| match piece {
            Piece::Text(text) => shown.add(text, on),
            thought => on(thought),
        })?;
        // The model goes on with a result of its own making if nothing stops it.
        let end = reply.text.find("<tool_result>").unwrap_or(reply.text.len());
        let (text, calls) = repair::calls_in(&reply.text[..end], |name| names.contains(&name));
        shown.end(&text, on);
        reply.text = text;
        let number = ask.messages.len();
        let calls = calls.into_iter().enumerate();
        reply.calls = calls
            .map(|(at, (name, arguments))| Call {
                id: format!("call_{number}_{at}"),
                name,
                arguments,
            })
            .collect();
        Ok(reply)
    }

    fn context(&self) -> usize {
        self.0.context()
    }

    fn pace(&self) -> Option<f64> {
        self.0.pace()
    }

    fn count(&self, ask: &Ask) -> Option<usize> {
        let messages = translate(ask.messages, ask.tools);
        self.0.count(&Ask {
            messages: &messages,
            tools: None,
            ..*ask
        })
    }

    fn is_small(&self) -> bool {
        self.0.is_small()
    }

    fn is_large(&self) -> bool {
        self.0.is_large()
    }
}

/// Text that is shown while it is being written, up to the first call.
#[derive(Default)]
struct Shown {
    waiting: String,
    call: bool,
    any: bool,
}

impl Shown {
    fn add(&mut self, text: &str, on: &mut dyn FnMut(Piece)) {
        if self.call {
            return;
        }
        self.waiting.push_str(text);
        let end = match self.waiting.find(OPEN) {
            Some(at) => {
                self.call = true;
                at
            }
            // The end may be the beginning of a tag.
            None => {
                let begins = |&at: &usize| OPEN.starts_with(&self.waiting[at..]);
                let mut places = self.waiting.char_indices().map(|(at, _)| at);
                places.find(begins).unwrap_or(self.waiting.len())
            }
        };
        if end > 0 {
            self.any = true;
            on(Piece::Text(&self.waiting[..end]));
        }
        self.waiting.drain(..end);
    }

    fn end(&mut self, text: &str, on: &mut dyn FnMut(Piece)) {
        if !self.call && !self.waiting.is_empty() && (self.any || !text.is_empty()) {
            on(Piece::Text(&self.waiting));
        }
    }
}

fn translate(messages: &[Value], tools: Option<&Value>) -> Vec<Value> {
    let mut translated: Vec<Value> = Vec::new();
    for message in messages {
        let text = text_of(message);
        match message["role"].as_str() {
            Some("assistant") => {
                let mut said = text;
                for call in message["tool_calls"].as_array().into_iter().flatten() {
                    let function = &call["function"];
                    let arguments = function["arguments"].as_str().unwrap_or("{}");
                    let name = &function["name"];
                    let call = format!("{{\"name\": {name}, \"arguments\": {arguments}}}");
                    said.push_str(&format!("\n{OPEN}\n{call}\n</tool_call>"));
                }
                translated.push(json!({"role": "assistant", "content": said.trim_start()}));
            }
            Some("tool") => {
                let result = format!("<tool_result>\n{text}\n</tool_result>");
                // Several results are one message, since roles have to take turns.
                match translated.last_mut() {
                    Some(last) if last["result"] == true => {
                        append(&mut last["content"], &format!("\n{result}"));
                    }
                    _ => {
                        translated.push(json!({"role": "user", "content": result, "result": true}))
                    }
                }
            }
            Some("user") if translated.last().is_some_and(|last| last["result"] == true) => {
                // A note or a picture after a result.
                let last = translated.last_mut().expect("checked");
                let content = &message["content"];
                match content {
                    Value::Array(parts) => {
                        let before = json!({"type": "text", "text": last["content"]});
                        let mut all = vec![before];
                        all.extend(parts.iter().cloned());
                        last["content"] = all.into();
                    }
                    _ => append(&mut last["content"], &format!("\n\n{text}")),
                }
            }
            _ => translated.push(message.clone()),
        }
    }
    if let (Some(tools), Some(first)) = (tools, translated.first_mut()) {
        if first["role"] == "system" {
            append(&mut first["content"], &lesson(tools));
        }
    }
    translated
}

fn lesson(tools: &Value) -> String {
    let mut text = "\nTools\n\nTo use a tool, write this and then stop:\n<tool_call>\n{\"name\": \
                    \"run_code\", \"arguments\": {\"code\": \"print(12 * 12)\"}}\n</tool_call>\n\
                    The result comes back between <tool_result> tags. Never write a result \
                    yourself. These are the tools:\n"
        .to_owned();
    for tool in tools.as_array().into_iter().flatten() {
        let function = &tool["function"];
        let needed = function["parameters"]["required"].as_array();
        let parameters = function["parameters"]["properties"].as_object();
        let parameters = parameters.into_iter().flatten().map(|(name, about)| {
            let kind = about["type"].as_str().unwrap_or("string");
            let needed = needed.is_some_and(|needed| needed.iter().any(|other| other == name));
            let mark = if needed { "" } else { ", optional" };
            let about = about["description"].as_str().unwrap_or_default();
            format!("{name} ({kind}{mark}: {about})")
        });
        text.push_str(&format!(
            "- {}: {} Arguments: {}\n",
            function["name"].as_str().unwrap_or_default(),
            function["description"].as_str().unwrap_or_default(),
            parameters.collect::<Vec<_>>().join("; ")
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct Says(&'static str, Mutex<Vec<Value>>);

    impl Model for Says {
        fn ask(&self, ask: &Ask, on: &mut dyn FnMut(Piece)) -> Result<Reply, ModelError> {
            assert!(ask.tools.is_none());
            *self.1.lock().unwrap() = ask.messages.to_vec();
            for part in self.0.as_bytes().chunks(3) {
                on(Piece::Text(std::str::from_utf8(part).unwrap()));
            }
            Ok(Reply {
                text: self.0.to_owned(),
                ..Reply::default()
            })
        }

        fn context(&self) -> usize {
            4096
        }

        fn knows_tools(&self) -> bool {
            false
        }
    }

    #[test]
    fn calls_and_results_travel_as_text() {
        let model = Says(
            "I count < 3.\n<tool_call>{\"name\": \"run_code\", \"arguments\": {\"code\": \"1\"}}</tool_call><tool_result>9",
            Mutex::default(),
        );
        let call =
            json!({"id": "a", "function": {"name": "run_code", "arguments": "{\"code\":\"2\"}"}});
        let messages = [
            json!({"role": "system", "content": "Be good."}),
            json!({"role": "user", "content": "Count"}),
            json!({"role": "assistant", "content": "", "tool_calls": [call.clone(), call]}),
            json!({"role": "tool", "content": "2"}),
            json!({"role": "tool", "content": "3"}),
            json!({"role": "user", "content": "[Go on]", "note": true}),
        ];
        let tools = crate::Toolbox::new(crate::Sandbox::Here).json();
        let ask = Ask {
            messages: &messages,
            tools: Some(&tools),
            effort: None,
            temperature: None,
            seed: None,
            tokens: 100,
        };
        let mut shown = String::new();
        let reply = Taught(&model).ask(&ask, &mut |piece| {
            if let Piece::Text(text) = piece {
                shown.push_str(text);
            }
        });
        let reply = reply.unwrap();
        assert_eq!(shown, "I count < 3.\n");
        assert_eq!(reply.text, "I count < 3.");
        assert_eq!(reply.calls.len(), 1);
        assert_eq!(reply.calls[0].arguments, json!({"code": "1"}));
        let sent = model.1.lock().unwrap();
        let roles: Vec<_> = sent.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "user"]);
        assert!(sent[0]["content"]
            .as_str()
            .unwrap()
            .contains("- run_code: Run JavaScript"));
        let last = sent[3]["content"].as_str().unwrap();
        assert!(
            last.starts_with("<tool_result>\n2") && last.ends_with("[Go on]"),
            "{last}"
        );
    }
}
