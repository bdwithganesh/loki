//! Chat templates (minijinja) and reasoning/`<think>` stream parsing.

use std::time::{SystemTime, UNIX_EPOCH};

use loki_tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};

use crate::EngineError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            name: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    /// Overrides the template embedded in the model.
    pub template: Option<String>,
    /// OpenAI-style tool definitions exposed to the template as `tools`.
    pub tools: Option<serde_json::Value>,
    /// Extra top-level template variables (e.g. `chat_template_kwargs`).
    pub extra: Option<serde_json::Map<String, serde_json::Value>>,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            template: None,
            tools: None,
            extra: None,
        }
    }
}

/// ChatML fallback used when a checkpoint carries no chat template.
pub fn chatml_fallback(messages: &[ChatMessage], add_generation_prompt: bool) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

fn utc_now_parts() -> (i64, i64, i64, i64, i64, i64) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d, rem / 3600, (rem / 60) % 60, rem % 60)
}

fn strftime_now(fmt: &str) -> String {
    let (y, m, d, hh, mm, ss) = utc_now_parts();
    fmt.replace("%Y", &format!("{y:04}"))
        .replace("%m", &format!("{m:02}"))
        .replace("%d", &format!("{d:02}"))
        .replace("%H", &format!("{hh:02}"))
        .replace("%M", &format!("{mm:02}"))
        .replace("%S", &format!("{ss:02}"))
}

/// Render chat messages with the model's Jinja template (or a ChatML fallback).
pub fn render_chat_template(
    template: Option<&str>,
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    opts: &ChatOptions,
) -> Result<String, EngineError> {
    let template = opts.template.as_deref().or(template);
    let Some(template) = template else {
        return Ok(chatml_fallback(messages, opts.add_generation_prompt));
    };

    let mut env = minijinja::Environment::new();
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_function("strftime_now", |fmt: String| -> String {
        strftime_now(&fmt)
    });

    let msgs = serde_json::to_value(messages)
        .map_err(|e| EngineError::Template(format!("failed to serialize messages: {e}")))?;
    let bos_token = tokenizer
        .bos_token_id()
        .and_then(|id| tokenizer.token(id))
        .unwrap_or("")
        .to_string();
    let eos_token = tokenizer
        .eos_token_id()
        .and_then(|id| tokenizer.token(id))
        .unwrap_or("")
        .to_string();
    let mut ctx = serde_json::Map::new();
    ctx.insert("messages".into(), msgs);
    ctx.insert(
        "add_generation_prompt".into(),
        serde_json::Value::Bool(opts.add_generation_prompt),
    );
    ctx.insert("bos_token".into(), serde_json::Value::String(bos_token));
    ctx.insert("eos_token".into(), serde_json::Value::String(eos_token));
    if let Some(thinking) = opts.enable_thinking {
        ctx.insert("enable_thinking".into(), serde_json::Value::Bool(thinking));
    }
    if let Some(tools) = &opts.tools {
        ctx.insert("tools".into(), tools.clone());
    }
    if let Some(extra) = &opts.extra {
        for (k, v) in extra {
            if matches!(
                k.as_str(),
                "messages" | "add_generation_prompt" | "enable_thinking" | "tools"
            ) {
                continue;
            }
            ctx.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    let ctx_value = serde_json::Value::Object(ctx);
    env.render_str(template, minijinja::value::Serde(&ctx_value))
        .map_err(|e| EngineError::Template(e.to_string()))
}

/// Which channel a piece of generated text belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkChannel {
    Reasoning,
    Content,
}

/// Incremental parser that separates `<think>...</think>` reasoning from content.
///
/// Recognises both `<think>` and the `thinking`-style marker (tag followed by
/// newline) used by Qwen3 templates.
pub struct ThinkParser {
    enabled: bool,
    in_think: bool,
    buf: String,
}

impl ThinkParser {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            in_think: false,
            buf: String::new(),
        }
    }

    pub fn in_reasoning(&self) -> bool {
        self.in_think
    }

    fn emit(&self, out: &mut Vec<(ThinkChannel, String)>, text: String) {
        if text.is_empty() {
            return;
        }
        let channel = if self.in_think {
            ThinkChannel::Reasoning
        } else {
            ThinkChannel::Content
        };
        out.push((channel, text));
    }

    pub fn feed(&mut self, delta: &str) -> Vec<(ThinkChannel, String)> {
        let mut out = Vec::new();
        if !self.enabled {
            if !delta.is_empty() {
                out.push((ThinkChannel::Content, delta.to_string()));
            }
            return out;
        }
        if delta.is_empty() {
            return out;
        }
        self.buf.push_str(delta);

        loop {
            let tag = if self.in_think { "</think" } else { "<think" };
            let Some(idx) = self.buf.find(tag) else {
                let hold = longest_prefix_suffix_len(&self.buf, tag);
                let end = self.buf.len() - hold;
                if end > 0 {
                    let text: String = self.buf[..end].to_string();
                    self.emit(&mut out, text);
                    self.buf.drain(..end);
                }
                break;
            };
            if idx > 0 {
                let text: String = self.buf[..idx].to_string();
                self.emit(&mut out, text);
                self.buf.drain(..idx);
            }
            // `buf` now starts with the tag; inspect the follower byte.
            let after = tag.len();
            match self.buf.as_bytes().get(after).copied() {
                None => break, // wait for one more byte to decide
                Some(b) if b == b'>' || b == b'\n' || b == b'\r' || b == b' ' || b == b'\t' => {
                    let mut consume = after;
                    if self.buf.as_bytes().get(consume) == Some(&b'>') {
                        consume += 1;
                    }
                    if self.buf.as_bytes().get(consume) == Some(&b'\n') {
                        consume += 1;
                    }
                    self.buf.drain(..consume);
                    self.in_think = !self.in_think;
                }
                Some(_) => {
                    // Not actually a tag (e.g. "<thinking"); emit literally.
                    let text: String = self.buf[..after].to_string();
                    self.emit(&mut out, text);
                    self.buf.drain(..after);
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<(ThinkChannel, String)> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let text = std::mem::take(&mut self.buf);
            self.emit(&mut out, text);
        }
        out
    }
}

fn longest_prefix_suffix_len(text: &str, tag: &str) -> usize {
    let max = (tag.len() - 1).min(text.len());
    for len in (1..=max).rev() {
        if !text.is_char_boundary(text.len() - len) {
            continue;
        }
        if tag.starts_with(&text[text.len() - len..]) {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn think_parser_splits_tags_across_deltas() {
        let mut p = ThinkParser::new(true);
        let mut all: Vec<(ThinkChannel, String)> = Vec::new();
        for chunk in [
            "Hello ",
            "<thi",
            "nk>\nLet me ",
            "think</th",
            "ink>\nWorld",
            "!",
        ] {
            all.extend(p.feed(chunk));
        }
        all.extend(p.finish());
        let mut reasoning = String::new();
        let mut content = String::new();
        for (ch, text) in all {
            match ch {
                ThinkChannel::Reasoning => reasoning.push_str(&text),
                ThinkChannel::Content => content.push_str(&text),
            }
        }
        assert_eq!(reasoning, "Let me think");
        assert_eq!(content, "Hello World!");
    }

    #[test]
    fn think_parser_handles_qwen_newline_marker() {
        let mut p = ThinkParser::new(true);
        let mut all = p.feed("thinking\n\n</think\n\nAnswer");
        all.extend(p.finish());
        let mut reasoning = String::new();
        let mut content = String::new();
        for (ch, text) in all {
            match ch {
                ThinkChannel::Reasoning => reasoning.push_str(&text),
                ThinkChannel::Content => content.push_str(&text),
            }
        }
        assert!(reasoning.is_empty());
        assert!(content.contains("Answer"));
    }

    #[test]
    fn chatml_fallback_renders_messages() {
        let msgs = vec![ChatMessage::new("user", "hi")];
        let s = chatml_fallback(&msgs, true);
        assert_eq!(s, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }
}
