//! The engine as the model of an agent.

use std::sync::atomic::{AtomicBool, Ordering};

use loki_agent::{Ask, Call, Model, ModelError, Piece, Reply};
use loki_engine::{Engine, EngineError, FinishReason, GenerateRequest, StreamEvent};
use serde_json::{json, Value};

use super::Stop;

use crate::common::{classify_engine_error, render_chat_compat_for_generation};
use crate::openai::{
    build_chat_messages_with_images, build_chat_options, chat_sampling_params,
    ChatCompletionRequest,
};
use crate::output::is_muse_architecture;
use crate::state::AppState;
use crate::tools::{StreamAction, ToolSchemas, ToolStreamParser};

/// Parameters below which a model gets only the tools for the request.
const SMALL: u64 = 3_000_000_000;
/// Tokens of an answer for which there has to be room.
const ANSWER: usize = 1024;

/// How the next word is chosen, besides the temperature. What is not set has the value of
/// the server.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Deserialize)]
pub struct Sampling {
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub min_p: Option<f32>,
}

pub struct EngineModel {
    engine: Engine,
    stop: Stop,
    sampling: Sampling,
    /// The server whose slots and counters are used.
    server: Option<(AppState, tokio::runtime::Handle, String)>,
    knows_tools: bool,
}

impl EngineModel {
    /// Replies end with `stop`.
    pub fn new(engine: Engine, stop: Stop) -> Self {
        let knows_tools = knows_tools(&engine);
        Self {
            engine,
            stop,
            sampling: Sampling::default(),
            server: None,
            knows_tools,
        }
    }

    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }

    /// Take part in the queue of a server, as the request `id`. The model may then only be
    /// asked from threads that may wait.
    pub(crate) fn within(mut self, state: AppState, id: String) -> Self {
        self.server = Some((state, tokio::runtime::Handle::current(), id));
        self
    }

    fn generate(
        &self,
        request: &GenerateRequest,
        images: &[Vec<u8>],
        read: usize,
        stop: &AtomicBool,
        on: &mut dyn FnMut(StreamEvent),
    ) -> Result<loki_engine::GenerationOutput, ModelError> {
        let permit = match &self.server {
            Some((state, runtime, id)) => {
                let permit = runtime.block_on(state.acquire_slot_permit());
                let permit = permit.map_err(|_| {
                    ModelError::Other("too many requests are waiting for the model".to_owned())
                })?;
                runtime.block_on(state.begin_request(id, read));
                Some(permit)
            }
            None => None,
        };
        let result = crate::stream::catch_generation_panic(|| {
            if images.is_empty() {
                self.engine.generate(request, Some(stop), on)
            } else {
                self.engine
                    .generate_with_images(request, images, Some(stop), on)
            }
        });
        if let Some((state, ..)) = &self.server {
            state.finish_request(&result.as_ref().map(Clone::clone).map_err(|e| e.to_string()));
            state.note_engine_outcome(match &result {
                Ok(_) => true,
                Err(error) => !classify_engine_error(error).0.is_server_error(),
            });
        }
        drop(permit);
        result.map_err(problem)
    }
}

fn problem(error: EngineError) -> ModelError {
    match error {
        EngineError::ContextLengthExceeded { .. } => ModelError::TooLong,
        other => ModelError::Other(classify_engine_error(&other).2),
    }
}

/// Does the template of the model show tools, calls and results?
fn knows_tools(engine: &Engine) -> bool {
    let request = json!({
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "first_probe", "arguments": "{\"value\": \"given_probe\"}"},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "name": "first_probe", "content": "result_probe"},
        ],
        "tools": [{"type": "function", "function": {
            "name": "first_probe",
            "description": "described_probe",
            "parameters": {"type": "object", "properties": {"value": {"type": "string"}}},
        }}],
    });
    let prompt = serde_json::from_value(request).ok().and_then(|request| {
        let (messages, _) = build_chat_messages_with_images(&request).ok()?;
        let options = build_chat_options(&request);
        render_chat_compat_for_generation(engine, &messages, &options).ok()
    });
    let shown = ["described_probe", "given_probe", "result_probe"];
    prompt.is_some_and(|prompt| shown.iter().all(|text| prompt.prompt.contains(text)))
}

/// Move the system message into the first request, for templates that have no place for it.
fn without_system(messages: &[Value]) -> Option<Vec<Value>> {
    let (first, rest) = messages.split_first()?;
    let system = first["content"]
        .as_str()
        .filter(|_| first["role"] == "system")?;
    let mut messages = rest.to_vec();
    let content = &mut messages.first_mut()?["content"];
    match content {
        Value::String(text) => text.insert_str(0, &format!("{system}\n\n")),
        Value::Array(parts) => parts.insert(0, json!({"type": "text", "text": system})),
        _ => return None,
    }
    Some(messages)
}

/// Notices a model that repeats itself without end: many lines after each other that differ
/// only in their numbers and names, or one that comes back again and again.
#[derive(Default)]
struct Runaway {
    line: String,
    /// How much of the line has been looked at.
    looked: usize,
    shape: String,
    alike: usize,
    /// Lines after each other that print or check something in the same way.
    checks: usize,
    start: String,
    /// Lines after each other that repeat the one before and add something to it.
    grown: usize,
    last: String,
    seen: std::collections::HashMap<String, usize>,
    found: bool,
}

impl Runaway {
    /// Lines of the same shape. Tables and lists of data are long as well, but not
    /// longer than this in one reply.
    const ALIKE: usize = 80;
    /// Checks of a program: models invent more and more of them.
    const CHECKS: usize = 24;
    const GROWN: usize = 10;
    /// Times that the same line of some length may occur.
    const SAME: usize = 12;

    /// Add text; is it time to stop?
    fn add(&mut self, text: &str) -> bool {
        // Calls contain their line breaks as two characters.
        for part in text.split_inclusive(['\n', 'n']) {
            self.line.push_str(part);
            if self.line.ends_with('\n') || self.line.ends_with("\\n") {
                self.end_line();
            } else if self.line.len() > 1200 + self.looked && !self.found {
                self.found = repeats(&self.line);
                self.looked += 400;
            }
        }
        self.found
    }

    fn end_line(&mut self) {
        let line = std::mem::take(&mut self.line);
        self.looked = 0;
        let line = line.trim_end_matches("\\n").trim();
        if line.len() < 8 {
            return;
        }
        let mut shape = String::new();
        for c in line.chars() {
            let kind = match c {
                c if c.is_alphanumeric() => 'a',
                c if c.is_whitespace() => ' ',
                c => c,
            };
            if !shape.ends_with(kind) {
                shape.push(kind);
            }
        }
        let plain = line.trim_start_matches(['/', ' ']);
        let start = plain.chars().take(20);
        let start: String = start
            .map(|c| if c.is_numeric() { '0' } else { c })
            .collect();
        let start = start.replace("00", "0");
        let start: String = start.chars().take(14).collect();
        let check = ["console.log(", "print(", "assert", "console.assert("];
        let check = check.iter().any(|begin| plain.starts_with(begin));
        self.checks = if check && start == self.start {
            self.checks + 1
        } else {
            0
        };
        self.start = start;
        self.alike = if shape == self.shape {
            self.alike + 1
        } else {
            0
        };
        self.shape = shape;
        let same = self.seen.entry(line.to_owned()).or_default();
        *same += 1;
        let common = line
            .bytes()
            .zip(self.last.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        let grows = line.len() > self.last.len() && common * 10 >= self.last.len() * 8;
        self.grown = if grows && !self.last.is_empty() {
            self.grown + 1
        } else {
            0
        };
        self.last = line.to_owned();
        self.found |= self.grown >= Self::GROWN
            || self.alike >= Self::ALIKE
            || self.checks >= Self::CHECKS
            || (line.len() >= 24 && *same >= Self::SAME);
    }
}

/// The end of a long line is the same few words over and over.
fn repeats(line: &str) -> bool {
    let bytes = line.as_bytes();
    let end = &bytes[bytes.len() - 1200..];
    (1..=200).any(|step| end[step..] == end[..end.len() - step])
}

impl Model for EngineModel {
    fn ask(&self, ask: &Ask, on: &mut dyn FnMut(Piece)) -> Result<Reply, ModelError> {
        let other = |text: String| ModelError::Other(text);
        let request = |messages: &[Value]| -> Result<ChatCompletionRequest, ModelError> {
            let request = json!({
                "messages": messages,
                "tools": ask.tools,
                "reasoning_effort": ask.effort,
                "temperature": ask.temperature,
                "seed": ask.seed,
                "top_p": self.sampling.top_p,
                "top_k": self.sampling.top_k,
                "min_p": self.sampling.min_p,
            });
            serde_json::from_value(request).map_err(|error| other(error.to_string()))
        };
        let mut chat = request(ask.messages)?;
        let (messages, images) = build_chat_messages_with_images(&chat).map_err(other)?;
        if !images.is_empty() && !self.engine.has_vision() {
            return Err(other("This model cannot see pictures.".to_owned()));
        }
        let options = build_chat_options(&chat);
        let rendered = render_chat_compat_for_generation(&self.engine, &messages, &options);
        let rendered = match (rendered, without_system(ask.messages)) {
            (Err(EngineError::Template(_)), Some(merged)) => {
                chat = request(&merged)?;
                let (messages, _) = build_chat_messages_with_images(&chat).map_err(other)?;
                render_chat_compat_for_generation(&self.engine, &messages, &options)
            }
            (rendered, _) => rendered,
        };
        let rendered = rendered.map_err(problem)?;
        let ids = self.engine.tokenizer().encode_raw(&rendered.prompt);
        let read = ids.len();
        let room = self.context().saturating_sub(read);
        if room < ANSWER.min(self.context() / 4) {
            return Err(ModelError::TooLong);
        }
        chat.max_tokens = Some(ask.tokens.min(room) as i64);
        let (params, _) = chat_sampling_params(&chat).map_err(problem)?;

        let architecture = self.engine.info().architecture.clone();
        let muse = is_muse_architecture(Some(&architecture));
        let schemas = ask.tools.and_then(Value::as_array);
        let schemas = schemas.map(|tools| ToolSchemas::new(Some(tools)));
        let mut parser = (schemas.is_some() || muse).then(|| {
            ToolStreamParser::new_with_tool_parsing(Some(&architecture), "call_", schemas)
        });
        let generate = GenerateRequest {
            prompt: rendered.prompt,
            prompt_tokens: images.is_empty().then_some(ids),
            params,
            parse_reasoning: !muse,
            starts_in_reasoning: rendered.starts_in_reasoning && !muse,
            json_constraint: None,
            logit_bias: Vec::new(),
            logprobs: None,
        };

        let mut reply = Reply::default();
        let mut add = |text: &str, thought: bool| {
            if text.is_empty() {
                return;
            }
            if thought {
                reply.thoughts.push_str(text);
                on(Piece::Thought(text));
            } else {
                reply.text.push_str(text);
                on(Piece::Text(text));
            }
        };
        let mut runaway = Runaway::default();
        let stop = self.stop.reply();
        let output = self.generate(&generate, &images, read, &stop, &mut |event| {
            let StreamEvent::Delta { text, reasoning } = event else {
                return;
            };
            if runaway.add(&text) {
                stop.store(true, Ordering::Relaxed);
            }
            match parser.as_mut().filter(|_| !reasoning) {
                Some(parser) => {
                    for action in parser.feed(&text) {
                        match action {
                            StreamAction::Text(text) => add(&text, false),
                            StreamAction::Reasoning(text) => add(&text, true),
                        }
                    }
                }
                None => add(&text, reasoning),
            }
        })?;
        let mut calls = Vec::new();
        if let Some(parser) = parser {
            let end = parser.finish();
            add(&end.reasoning, true);
            add(&end.text, false);
            calls = end.calls;
        }
        if output.finish_reason == FinishReason::Cancelled && !runaway.found {
            return Err(ModelError::Stopped);
        }
        reply.calls = calls
            .into_iter()
            .map(|call| Call {
                id: crate::common::new_id("call_"),
                name: call.name,
                arguments: call.input,
            })
            .collect();
        reply.endless = runaway.found;
        reply.cut = runaway.found || output.finish_reason == FinishReason::Length;
        reply.read = output.stats.prompt_tokens;
        reply.written = output.stats.completion_tokens;
        reply.milliseconds = output.stats.decode_ms;
        Ok(reply)
    }

    fn context(&self) -> usize {
        self.engine.info().context_capacity
    }

    fn knows_tools(&self) -> bool {
        self.knows_tools
    }

    fn is_small(&self) -> bool {
        self.engine.info().n_params < SMALL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endless_replies_are_noticed() {
        let feed = |text: &str| {
            let mut runaway = Runaway::default();
            text.as_bytes()
                .chunks(5)
                .any(|part| runaway.add(std::str::from_utf8(part).unwrap()))
        };
        let tests: String = (0..300)
            .map(|n| format!("console.log(toRoman({n})); // X{n}\\n"))
            .collect();
        assert!(feed(&tests));
        assert!(feed(&"I have to think about this again.\n".repeat(20)));
        assert!(feed(&"and so on ".repeat(1000)));
        let table: String = (0..60).map(|n| format!("| {n} | name | 5 |\n")).collect();
        assert!(!feed(&table));
        let prose: String = (0..400)
            .map(|n| format!("Sentence {n} is {}.\n", "word ".repeat(n % 7 + 1)))
            .collect();
        assert!(!feed(&prose));
        let grows = |n: usize| format!("  [{}],\\n", "[1, 5], ".repeat(n));
        assert!(feed(&(1..15).map(grows).collect::<String>()));
    }
}
