//! Hugging Face tokenizer files -> GGUF `tokenizer.ggml.*` metadata.
//!
//! Supported inputs (in preference order):
//! 1. `tokenizer.json` with a byte-level BPE model (`model.type == "BPE"`),
//! 2. `tokenizer.model` SentencePiece BPE (`TrainerSpec.model_type == BPE`),
//! with special tokens / chat template from `tokenizer_config.json`,
//! `added_tokens.json`, `generation_config.json` and `chat_template.jinja`.
//!
//! Unigram / WordPiece / WordLevel tokenizers, unknown pre-tokenizer regexes,
//! and non-isolated splits are rejected with explicit errors rather than
//! guessed.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};

use loki_gguf::Value;
use serde_json::Value as Json;

use super::config::HfConfig;
use crate::error::{io_at, FormatError};

pub const MAX_VOCAB: usize = 2_000_000;
/// Maximum accepted `tokenizer.json` size (64 MiB).
pub const MAX_TOKENIZER_JSON_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum accepted SentencePiece `tokenizer.model` size (256 MiB).
pub const MAX_TOKENIZER_MODEL_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum accepted tokenizer sidecar JSON (`tokenizer_config.json`,
/// `added_tokens.json`, `generation_config.json`) size (16 MiB).
pub const MAX_TOKENIZER_AUX_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum accepted BPE merge rules in `tokenizer.json`.
pub const MAX_MERGES: usize = 1_000_000;

pub const TOKEN_TYPE_NORMAL: u8 = 1;
pub const TOKEN_TYPE_UNKNOWN: u8 = 2;
pub const TOKEN_TYPE_CONTROL: u8 = 3;
pub const TOKEN_TYPE_USER_DEFINED: u8 = 4;
pub const TOKEN_TYPE_UNUSED: u8 = 5;
pub const TOKEN_TYPE_BYTE: u8 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SynthTokenizerKind {
    Gpt2Bpe,
    SentencePiece,
}

impl SynthTokenizerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SynthTokenizerKind::Gpt2Bpe => "gpt2",
            SynthTokenizerKind::SentencePiece => "llama",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SynthTokenizer {
    pub metadata: BTreeMap<String, Value>,
    pub kind: SynthTokenizerKind,
    pub pre_type: Option<String>,
    pub vocab_size: usize,
    pub warnings: Vec<String>,
}

/// Special-token id hints supplied by the model config (mirrors the fields of
/// `HfConfig` used by tokenizer synthesis).
#[derive(Debug, Clone, Default)]
pub struct TokenizerIds {
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
}

/// Raw tokenizer resource files, either read from a Hugging Face directory or
/// extracted from a legacy v3 container. Missing optional fields behave like
/// absent files.
#[derive(Debug, Clone, Copy, Default)]
pub struct TokenizerResources<'a> {
    pub tokenizer_json: Option<&'a [u8]>,
    pub tokenizer_model: Option<&'a [u8]>,
    pub tokenizer_config: Option<&'a [u8]>,
    pub added_tokens: Option<&'a [u8]>,
    pub generation_config: Option<&'a [u8]>,
    pub chat_template_jinja: Option<&'a [u8]>,
    /// Accept `model.ignore_merges = true` in `tokenizer.json`. Legacy v3
    /// containers embed a compatibility export of the GGUF tokenizer that
    /// carries `ignore_merges = true` next to the complete merge list; the
    /// embedded merges are used as usual. Hugging Face checkpoints keep
    /// rejecting that flag because it changes BPE semantics there.
    pub allow_ignore_merges: bool,
}

impl SynthTokenizer {
    /// Pad tokenizer metadata from its current vocabulary size up to
    /// `target_vocab` with UNUSED (type 5) `[PAD{id}]` tokens (and zero
    /// SentencePiece scores when present). Hugging Face checkpoints such as
    /// Qwen2.5 have embedding rows beyond the tokenizer vocabulary; keeping
    /// the tokenizer arrays dense and aligned with the embedding table avoids
    /// a vocabulary-size mismatch at engine load while UNUSED tokens are never
    /// produced by encoding.
    pub fn pad_vocab(&mut self, target_vocab: usize) -> Result<usize, FormatError> {
        if target_vocab < self.vocab_size {
            return Err(FormatError::Limits {
                what: "tokenizer vocabulary padding target".into(),
                limit: target_vocab as u64,
            });
        }
        if target_vocab > MAX_VOCAB {
            return Err(FormatError::Limits {
                what: "padded tokenizer vocabulary size".into(),
                limit: MAX_VOCAB as u64,
            });
        }
        let added = target_vocab - self.vocab_size;
        if added == 0 {
            return Ok(0);
        }
        let current = self.vocab_size;
        match self.metadata.get_mut("tokenizer.ggml.tokens") {
            Some(Value::Array { values, .. }) => {
                if values.len() != current {
                    return Err(FormatError::CorruptTensor {
                        name: "tokenizer.ggml.tokens".into(),
                        detail: format!(
                            "token array has {} entries, expected {current}",
                            values.len()
                        ),
                    });
                }
                values.reserve(added);
                for id in current..target_vocab {
                    values.push(Value::String(format!("[PAD{id}]")));
                }
            }
            _ => {
                return Err(FormatError::CorruptTensor {
                    name: "tokenizer.ggml.tokens".into(),
                    detail: "missing or malformed token array".into(),
                })
            }
        }
        match self.metadata.get_mut("tokenizer.ggml.token_type") {
            Some(Value::Array { values, .. }) => {
                if values.len() != current {
                    return Err(FormatError::CorruptTensor {
                        name: "tokenizer.ggml.token_type".into(),
                        detail: format!(
                            "token type array has {} entries, expected {current}",
                            values.len()
                        ),
                    });
                }
                values.reserve(added);
                for _ in current..target_vocab {
                    values.push(Value::I32(TOKEN_TYPE_UNUSED as i32));
                }
            }
            _ => {
                return Err(FormatError::CorruptTensor {
                    name: "tokenizer.ggml.token_type".into(),
                    detail: "missing or malformed token type array".into(),
                })
            }
        }
        if let Some(Value::Array { values, .. }) = self.metadata.get_mut("tokenizer.ggml.scores") {
            if values.len() != current {
                return Err(FormatError::CorruptTensor {
                    name: "tokenizer.ggml.scores".into(),
                    detail: format!(
                        "score array has {} entries, expected {current}",
                        values.len()
                    ),
                });
            }
            values.reserve(added);
            for _ in current..target_vocab {
                values.push(Value::F32(0.0));
            }
        }
        self.vocab_size = target_vocab;
        Ok(added)
    }
}

fn tok_err(path: &Path, detail: impl Into<String>) -> FormatError {
    FormatError::InvalidTokenizer {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

fn unsupported(detail: impl Into<String>, hint: impl Into<String>) -> FormatError {
    FormatError::UnsupportedFormat {
        detail: detail.into(),
        hint: Some(hint.into()),
    }
}

/// Read a file with a hard size cap checked both before and after reading so
/// a growing file cannot cause an unbounded allocation.
fn read_file_capped(path: &Path, limit: u64) -> Result<Vec<u8>, FormatError> {
    let file = std::fs::File::open(path).map_err(|e| io_at(path, e))?;
    let meta_len = file.metadata().map_err(|e| io_at(path, e))?.len();
    if meta_len > limit {
        return Err(FormatError::Limits {
            what: format!("size of {}", path.display()),
            limit,
        });
    }
    let mut bytes = Vec::with_capacity(meta_len as usize);
    let mut limited = file.take(limit.saturating_add(1));
    limited
        .read_to_end(&mut bytes)
        .map_err(|e| io_at(path, e))?;
    if bytes.len() as u64 > limit {
        return Err(FormatError::Limits {
            what: format!("size of {}", path.display()),
            limit,
        });
    }
    Ok(bytes)
}

fn str_array(values: Vec<String>) -> Value {
    Value::Array {
        ty: 8,
        values: values.into_iter().map(Value::String).collect(),
    }
}

fn f32_array(values: &[f32]) -> Value {
    Value::Array {
        ty: 6,
        values: values.iter().map(|&v| Value::F32(v)).collect(),
    }
}

fn i32_array(values: &[u8]) -> Value {
    Value::Array {
        ty: 5,
        values: values.iter().map(|&v| Value::I32(v as i32)).collect(),
    }
}

struct FinalVocab {
    tokens: Vec<String>,
    token_types: Vec<u8>,
    by_token: HashMap<String, u32>,
}

struct VocabBuilder {
    path: PathBuf,
    entries: HashMap<u32, (String, u8)>,
    by_token: HashMap<String, u32>,
}

impl VocabBuilder {
    fn new(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
            entries: HashMap::new(),
            by_token: HashMap::new(),
        }
    }

    fn insert(&mut self, id: u32, token: &str, ty: u8) -> Result<(), FormatError> {
        if (id as usize) >= MAX_VOCAB {
            return Err(FormatError::Limits {
                what: format!("tokenizer vocabulary size in {}", self.path.display()),
                limit: MAX_VOCAB as u64,
            });
        }
        if let Some((existing, existing_ty)) = self.entries.get_mut(&id) {
            if existing != token {
                return Err(tok_err(
                    &self.path,
                    format!("token id {id} collision: existing {existing:?} vs new {token:?}"),
                ));
            }
            if *existing_ty == TOKEN_TYPE_NORMAL && ty != TOKEN_TYPE_NORMAL {
                *existing_ty = ty;
            } else if ty == TOKEN_TYPE_CONTROL {
                *existing_ty = TOKEN_TYPE_CONTROL;
            }
            return Ok(());
        }
        if let Some(&existing_id) = self.by_token.get(token) {
            if existing_id != id {
                return Err(tok_err(
                    &self.path,
                    format!("token {token:?} maps to both id {existing_id} and id {id}"),
                ));
            }
        }
        self.by_token.insert(token.to_string(), id);
        self.entries.insert(id, (token.to_string(), ty));
        Ok(())
    }

    /// Insert an added token: `special` tokens get CONTROL (3), other added
    /// tokens get USER_DEFINED (4).
    fn insert_added(&mut self, id: u32, token: &str, special: bool) -> Result<(), FormatError> {
        if let Some(&existing_id) = self.by_token.get(token) {
            if existing_id != id {
                return Err(tok_err(
                    &self.path,
                    format!(
                        "added token {token:?} at id {id} conflicts with existing id {existing_id}"
                    ),
                ));
            }
        }
        let ty = if special {
            TOKEN_TYPE_CONTROL
        } else {
            TOKEN_TYPE_USER_DEFINED
        };
        self.insert(id, token, ty)
    }

    fn finalize(self) -> Result<FinalVocab, FormatError> {
        if self.entries.is_empty() {
            return Err(tok_err(&self.path, "tokenizer vocabulary is empty"));
        }
        let max_id = *self.entries.keys().max().expect("non-empty");
        let len = max_id as usize + 1;
        if len > MAX_VOCAB {
            return Err(FormatError::Limits {
                what: format!("tokenizer vocabulary size in {}", self.path.display()),
                limit: MAX_VOCAB as u64,
            });
        }
        if let Some(missing) = (0..=max_id).find(|id| !self.entries.contains_key(id)) {
            return Err(tok_err(
                &self.path,
                format!(
                    "tokenizer vocabulary has a gap: id {missing} is missing (max id {max_id})"
                ),
            ));
        }
        let mut tokens = vec![String::new(); len];
        let mut token_types = vec![TOKEN_TYPE_NORMAL; len];
        for (id, (tok, ty)) in self.entries {
            tokens[id as usize] = tok;
            token_types[id as usize] = ty;
        }
        Ok(FinalVocab {
            tokens,
            token_types,
            by_token: self.by_token,
        })
    }
}

// ---------------------------------------------------------------------------
// tokenizer.json (byte-level BPE)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct PreScan {
    split_regex: Option<String>,
    byte_level: bool,
}

fn scan_pre_tokenizer(v: &Json, scan: &mut PreScan) -> Result<(), FormatError> {
    match v {
        Json::Object(o) => {
            let ty = o.get("type").and_then(|x| x.as_str()).unwrap_or("");
            match ty {
                "Sequence" => {
                    let Some(Json::Array(items)) = o.get("pretokenizers") else {
                        return Err(unsupported(
                            "pre_tokenizer Sequence is missing its pretokenizers array",
                            "unsupported tokenizer.json pre_tokenizer",
                        ));
                    };
                    for item in items {
                        scan_pre_tokenizer(item, scan)?;
                    }
                }
                "Split" => {
                    if let Some(behavior) = o.get("behavior").and_then(|x| x.as_str()) {
                        // Hugging Face tokenizers serializes the enum as
                        // "Isolated"; older exports use lowercase "isolated".
                        if !behavior.eq_ignore_ascii_case("isolated") {
                            return Err(unsupported(
                                format!(
                                    "pre_tokenizer Split behavior '{behavior}' is not supported"
                                ),
                                "only isolated regex splits are implemented",
                            ));
                        }
                    }
                    if o.get("invert").and_then(|x| x.as_bool()) == Some(true) {
                        return Err(unsupported(
                            "pre_tokenizer Split with invert=true is not supported",
                            "only isolated non-inverted regex splits are implemented",
                        ));
                    }
                    let Some(pattern) = o.get("pattern").and_then(|p| p.as_object()) else {
                        return Err(unsupported(
                            "pre_tokenizer Split has no pattern object",
                            "unsupported tokenizer.json pre_tokenizer",
                        ));
                    };
                    if let Some(re) = pattern.get("Regex").and_then(|r| r.as_str()) {
                        if let Some(prev) = &scan.split_regex {
                            if prev != re {
                                return Err(unsupported(
                                    "pre_tokenizer contains multiple different Split regexes",
                                    "only one regex split class is supported",
                                ));
                            }
                        } else {
                            scan.split_regex = Some(re.to_string());
                        }
                    } else {
                        return Err(unsupported(
                            "pre_tokenizer Split pattern is not a Regex",
                            "only regex-based splits are supported",
                        ));
                    }
                }
                "ByteLevel" => {
                    scan.byte_level = true;
                }
                "Regex" => {
                    let re = o
                        .get("pattern")
                        .and_then(|p| p.as_object())
                        .and_then(|p| p.get("Regex"))
                        .and_then(|r| r.as_str());
                    let Some(re) = re else {
                        return Err(unsupported(
                            "pre_tokenizer Regex has no Regex pattern",
                            "unsupported tokenizer.json pre_tokenizer",
                        ));
                    };
                    if let Some(prev) = &scan.split_regex {
                        if prev != re {
                            return Err(unsupported(
                                "pre_tokenizer contains multiple different regexes",
                                "only one regex split class is supported",
                            ));
                        }
                    } else {
                        scan.split_regex = Some(re.to_string());
                    }
                }
                "" => {
                    return Err(unsupported(
                        "pre_tokenizer component is missing its type",
                        "unsupported tokenizer.json pre_tokenizer",
                    ))
                }
                other => {
                    return Err(unsupported(
                        format!("pre_tokenizer type '{other}' is not supported"),
                        "only ByteLevel and regex Split pre-tokenizers are implemented",
                    ))
                }
            }
            Ok(())
        }
        _ => Err(unsupported(
            "pre_tokenizer must be an object",
            "unsupported tokenizer.json pre_tokenizer",
        )),
    }
}

/// Byte-level `ByteLevel(use_regex=false)` trailing step of the DeepSeek
/// pre-tokenizer, with the three isolated regex splits in order.
fn deepseek_v41_pre_tokenizer(pre: &Json) -> bool {
    const DIGITS: &str = r"\p{N}{1,3}";
    // `[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+` after JSON unescaping.
    const CJK: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
    // The tokenizer.json pattern embeds literal CR/LF characters inside its
    // character classes (JSON `\r\n` escapes), so build the allowlist string
    // with the same literal bytes.
    const MAIN: &str = concat!(
        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^"##,
        "\r\n",
        r##"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+["##,
        "\r\n",
        r##"]*|\s*["##,
        "\r\n",
        r##"]+|\s+(?!\S)|\s+"##,
    );
    let Some(obj) = pre.as_object() else {
        return false;
    };
    if obj.get("type").and_then(|v| v.as_str()) != Some("Sequence") {
        return false;
    }
    let Some(items) = obj.get("pretokenizers").and_then(|v| v.as_array()) else {
        return false;
    };
    if items.len() != 4 {
        return false;
    }
    for (i, want) in [DIGITS, CJK, MAIN].into_iter().enumerate() {
        let Some(split) = items[i].as_object() else {
            return false;
        };
        if split.get("type").and_then(|v| v.as_str()) != Some("Split") {
            return false;
        }
        let behavior_ok = split
            .get("behavior")
            .and_then(|v| v.as_str())
            .is_some_and(|b| b.eq_ignore_ascii_case("isolated"));
        if !behavior_ok {
            return false;
        }
        if split.get("invert").and_then(|v| v.as_bool()) == Some(true) {
            return false;
        }
        let regex = split
            .get("pattern")
            .and_then(|v| v.as_object())
            .and_then(|p| p.get("Regex"))
            .and_then(|v| v.as_str());
        if regex != Some(want) {
            return false;
        }
    }
    let Some(byte_level) = items[3].as_object() else {
        return false;
    };
    byte_level.get("type").and_then(|v| v.as_str()) == Some("ByteLevel")
        && byte_level.get("use_regex").and_then(|v| v.as_bool()) == Some(false)
}

fn has_bare_number_class(pattern: &str) -> bool {
    let needle = "\\p{N}";
    let mut from = 0usize;
    while let Some(pos) = pattern[from..].find(needle) {
        let abs = from + pos;
        let after = abs + needle.len();
        let rest = &pattern[after..];
        match rest.chars().next() {
            Some('|') => return true,
            Some(']') | Some('-') | Some('{') | Some('*') | Some('?') => {}
            Some('+') => {
                // `\p{N}++|` (possessive variant) matches the same single-digit
                // structural class; plain `\p{N}+` is a GPT-2-style number run.
                let after_plus = rest[1..].trim_start_matches('+');
                if after_plus.starts_with('|') {
                    return true;
                }
            }
            _ => {}
        }
        from = after;
    }
    false
}

/// Classify a pre-tokenizer regex into one of the engine's allowlisted
/// classes, or `None` if it is not recognized.
fn classify_regex(pattern: &str) -> Option<&'static str> {
    let p = pattern.trim();
    if p.contains("\\p{M}") && p.contains("\\p{N}") && !p.contains("\\p{Lu}") {
        return Some("qwen4");
    }
    // GPT-4o / Llama-4 o200k pattern: case-aware word runs over \p{Lu}/\p{Ll}
    // with 1-3 digit groups and combining marks. Check before llama-bpe/qwen4
    // because it shares their digit/combining-mark subsets.
    if p.contains("\\p{Lu}") && p.contains("\\p{N}{1,3}") && p.contains("\\p{M}") {
        return Some("llama4");
    }
    if p.contains("\\p{N}{1,3}") {
        return Some("llama-bpe");
    }
    // Classic GPT-2 pattern: case-sensitive contractions, ` ?\p{L}+`, ` ?\p{N}+`.
    if p.contains("'s|'t|'re|'ve|'m|'ll|'d")
        && !p.contains("(?i:")
        && p.contains("\\p{L}+")
        && p.contains("\\p{N}+")
    {
        return Some("gpt2");
    }
    if p.contains("\\p{L}") && has_bare_number_class(p) {
        return Some("qwen2");
    }
    None
}

fn classify_pre_tokenizer(root: &Json) -> Result<String, FormatError> {
    let pre = root.get("pre_tokenizer");
    let Some(pre) = pre else {
        return Err(unsupported(
            "tokenizer.json has no pre_tokenizer; cannot classify pre-tokenization",
            "add a GPT-2/Qwen/Llama-style BPE pre_tokenizer",
        ));
    };
    if pre.is_null() {
        return Err(unsupported(
            "tokenizer.json has a null pre_tokenizer; cannot classify pre-tokenization",
            "add a GPT-2/Qwen/Llama-style BPE pre_tokenizer",
        ));
    }
    if deepseek_v41_pre_tokenizer(pre) {
        return Ok("deepseek-v41".to_string());
    }
    let mut scan = PreScan::default();
    scan_pre_tokenizer(pre, &mut scan)?;
    if let Some(re) = &scan.split_regex {
        if let Some(pre_type) = classify_regex(re) {
            return Ok(pre_type.to_string());
        }
        return Err(unsupported(
            format!("unrecognized pre-tokenizer regex: {re}"),
            "supported classes: GPT-2, Qwen2 single-digit, Qwen4 letter+mark, llama-bpe {1,3} digits",
        ));
    }
    if scan.byte_level {
        return Ok("gpt2".to_string());
    }
    Err(unsupported(
        "pre_tokenizer has neither a regex Split nor ByteLevel",
        "only regex Split and ByteLevel pre-tokenizers are implemented",
    ))
}

struct ParsedBpe {
    builder: VocabBuilder,
    merges: Vec<String>,
    pre_type: String,
    unk_token: Option<String>,
}

fn check_embedded_len(path: &Path, len: usize, limit: u64) -> Result<(), FormatError> {
    if len as u64 > limit {
        return Err(FormatError::Limits {
            what: format!("size of {}", path.display()),
            limit,
        });
    }
    Ok(())
}

fn parse_tokenizer_json(
    path: &Path,
    bytes: &[u8],
    allow_ignore_merges: bool,
) -> Result<ParsedBpe, FormatError> {
    check_embedded_len(path, bytes.len(), MAX_TOKENIZER_JSON_BYTES)?;
    let root: Json =
        serde_json::from_slice(bytes).map_err(|e| tok_err(path, format!("malformed JSON: {e}")))?;
    let Some(root_obj) = root.as_object() else {
        return Err(tok_err(path, "top-level JSON value must be an object"));
    };
    let Some(model) = root_obj.get("model").and_then(|v| v.as_object()) else {
        return Err(tok_err(path, "missing 'model' object"));
    };
    let model_type = model
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| tok_err(path, "model.type is missing or not a string"))?;
    if model_type != "BPE" {
        return Err(unsupported(
            format!(
                "tokenizer.json model type '{model_type}' is not supported (only BPE is implemented)"
            ),
            "Unigram/WordPiece/WordLevel tokenizers are not supported; provide a BPE tokenizer.json or SentencePiece BPE tokenizer.model",
        ));
    }
    if let Some(dropout) = model.get("dropout") {
        if let Some(obj) = dropout.as_object() {
            if obj.get("p").and_then(|p| p.as_f64()).unwrap_or(0.0) > 0.0 {
                return Err(unsupported(
                    "tokenizer dropout is not supported",
                    "use a deterministic BPE tokenizer without dropout",
                ));
            }
        } else if !dropout.is_null() {
            return Err(tok_err(path, "model.dropout must be an object or null"));
        }
    }
    if model.get("byte_fallback").and_then(|v| v.as_bool()) == Some(true) {
        return Err(unsupported(
            "tokenizer byte_fallback=true is not supported for tokenizer.json BPE models",
            "byte coverage must be provided by the vocabulary itself",
        ));
    }
    if model.get("fuse_unk").and_then(|v| v.as_bool()) == Some(true) {
        return Err(unsupported(
            "tokenizer fuse_unk=true is not supported",
            "use a standard BPE tokenizer without fused unknown tokens",
        ));
    }
    if model.get("ignore_merges").and_then(|v| v.as_bool()) == Some(true) && !allow_ignore_merges {
        return Err(unsupported(
            "tokenizer ignore_merges=true is not supported",
            "use a standard BPE tokenizer",
        ));
    }
    for key in ["continuing_subword_prefix", "end_of_word_suffix"] {
        if let Some(v) = model.get(key) {
            if !v.is_null() && v.as_str() != Some("") {
                return Err(unsupported(
                    format!("model.{key} is non-empty and not supported"),
                    "only plain byte-level BPE tokenizers are supported",
                ));
            }
        }
    }
    let unk_token = match model.get("unk_token") {
        None | Some(Json::Null) => None,
        Some(Json::String(s)) => Some(s.clone()),
        Some(_) => return Err(tok_err(path, "model.unk_token must be a string or null")),
    };

    let Some(vocab) = model.get("vocab").and_then(|v| v.as_object()) else {
        return Err(tok_err(path, "model.vocab is missing or not an object"));
    };
    if vocab.is_empty() {
        return Err(tok_err(path, "model.vocab is empty"));
    }
    if vocab.len() > MAX_VOCAB {
        return Err(FormatError::Limits {
            what: format!("tokenizer vocabulary in {}", path.display()),
            limit: MAX_VOCAB as u64,
        });
    }
    let mut builder = VocabBuilder::new(path);
    for (token, id_val) in vocab {
        let id = id_val
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                tok_err(
                    path,
                    format!("vocab entry {token:?} has a non-integer or out-of-range id"),
                )
            })?;
        builder.insert(id, token, TOKEN_TYPE_NORMAL)?;
    }

    // `json!`-style preserve_order is enabled workspace-wide, but the order of
    // added_tokens is explicit anyway.
    if let Some(added) = root_obj.get("added_tokens") {
        if let Some(items) = added.as_array() {
            if items.len() > MAX_VOCAB {
                return Err(FormatError::Limits {
                    what: format!("added_tokens count in {}", path.display()),
                    limit: MAX_VOCAB as u64,
                });
            }
            for (i, item) in items.iter().enumerate() {
                let obj = item
                    .as_object()
                    .ok_or_else(|| tok_err(path, format!("added_tokens[{i}] must be an object")))?;
                let id = obj
                    .get("id")
                    .and_then(|v| v.as_u64())
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| {
                        tok_err(
                            path,
                            format!("added_tokens[{i}].id must be a 32-bit integer"),
                        )
                    })?;
                let content = obj.get("content").and_then(|v| v.as_str()).ok_or_else(|| {
                    tok_err(path, format!("added_tokens[{i}].content must be a string"))
                })?;
                let special = obj
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                builder.insert_added(id, content, special)?;
            }
        } else if !added.is_null() {
            return Err(tok_err(path, "added_tokens must be an array"));
        }
    }

    let mut merges = Vec::new();
    if let Some(m) = model.get("merges") {
        match m {
            Json::Null => {}
            Json::Array(items) => {
                if items.len() > MAX_MERGES {
                    return Err(FormatError::Limits {
                        what: format!("merges count in {}", path.display()),
                        limit: MAX_MERGES as u64,
                    });
                }
                for (i, item) in items.iter().enumerate() {
                    let (a, b) = match item {
                        Json::String(s) => {
                            let (a, b) = s.split_once(' ').ok_or_else(|| {
                                tok_err(
                                    path,
                                    format!("merges[{i}] {s:?} is not a 'left right' pair"),
                                )
                            })?;
                            (a.to_string(), b.to_string())
                        }
                        Json::Array(pair) if pair.len() == 2 => {
                            let a = pair[0].as_str().ok_or_else(|| {
                                tok_err(path, format!("merges[{i}][0] must be a string"))
                            })?;
                            let b = pair[1].as_str().ok_or_else(|| {
                                tok_err(path, format!("merges[{i}][1] must be a string"))
                            })?;
                            (a.to_string(), b.to_string())
                        }
                        _ => {
                            return Err(tok_err(
                                path,
                                format!("merges[{i}] must be a string or a 2-string array"),
                            ))
                        }
                    };
                    if a.is_empty() || b.is_empty() {
                        return Err(tok_err(
                            path,
                            format!("merges[{i}] has an empty token part"),
                        ));
                    }
                    if a.contains(' ') || b.contains(' ') {
                        return Err(tok_err(
                            path,
                            format!(
                                "merges[{i}] token contains a space and cannot be encoded in GGUF"
                            ),
                        ));
                    }
                    if !builder.by_token.contains_key(&a) {
                        return Err(tok_err(
                            path,
                            format!("merges[{i}] references unknown token {a:?}"),
                        ));
                    }
                    if !builder.by_token.contains_key(&b) {
                        return Err(tok_err(
                            path,
                            format!("merges[{i}] references unknown token {b:?}"),
                        ));
                    }
                    merges.push(format!("{a} {b}"));
                }
            }
            _ => return Err(tok_err(path, "model.merges must be an array")),
        }
    }

    let pre_type = classify_pre_tokenizer(&root)?;
    Ok(ParsedBpe {
        builder,
        merges,
        pre_type,
        unk_token,
    })
}

// ---------------------------------------------------------------------------
// tokenizer.model (SentencePiece protobuf)
// ---------------------------------------------------------------------------

struct ProtoReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn read_varint(&mut self) -> Result<u64, String> {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            if self.pos >= self.data.len() {
                return Err("truncated varint".into());
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if shift == 63 && b > 1 {
                return Err("varint overflow".into());
            }
            result |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err("varint too long".into());
            }
        }
    }

    fn read_tag(&mut self) -> Result<(u64, u32), String> {
        let tag = self.read_varint()?;
        let field = tag >> 3;
        let wire = (tag & 7) as u32;
        if field == 0 {
            return Err("invalid protobuf field number 0".into());
        }
        if !matches!(wire, 0 | 1 | 2 | 5) {
            return Err(format!("unsupported protobuf wire type {wire}"));
        }
        Ok((field, wire))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "length overflow".to_string())?;
        if end > self.data.len() {
            return Err("truncated message".into());
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_fixed32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_len(&mut self) -> Result<&'a [u8], String> {
        let len = self.read_varint()?;
        let len = usize::try_from(len).map_err(|_| "length overflow".to_string())?;
        self.take(len)
    }

    fn skip(&mut self, wire: u32) -> Result<(), String> {
        match wire {
            0 => {
                self.read_varint()?;
            }
            1 => {
                self.take(8)?;
            }
            2 => {
                self.read_len()?;
            }
            5 => {
                self.take(4)?;
            }
            other => return Err(format!("unsupported protobuf wire type {other}")),
        }
        Ok(())
    }
}

struct SpmPiece {
    piece: String,
    score: f32,
    sp_type: u32,
}

fn parse_spm_piece(msg: &[u8]) -> Result<SpmPiece, String> {
    let mut r = ProtoReader::new(msg);
    let mut piece: Option<String> = None;
    let mut score = 0.0f32;
    let mut sp_type = 1u32;
    while !r.is_empty() {
        let (field, wire) = r.read_tag()?;
        match (field, wire) {
            (1, 2) => {
                let b = r.read_len()?;
                let s =
                    std::str::from_utf8(b).map_err(|_| "piece is not valid UTF-8".to_string())?;
                piece = Some(s.to_string());
            }
            (2, 5) => {
                score = f32::from_bits(r.read_fixed32()?);
            }
            (3, 0) => {
                let v = r.read_varint()?;
                sp_type = u32::try_from(v).map_err(|_| "piece type out of range".to_string())?;
            }
            _ => r.skip(wire)?,
        }
    }
    let piece =
        piece.ok_or_else(|| "SentencePiece entry is missing its piece string".to_string())?;
    if !score.is_finite() {
        return Err("SentencePiece score is not finite".into());
    }
    if !(1..=6).contains(&sp_type) {
        return Err(format!("invalid SentencePiece type {sp_type}"));
    }
    Ok(SpmPiece {
        piece,
        score,
        sp_type,
    })
}

fn parse_spm_trainer_spec(msg: &[u8]) -> Result<Option<u32>, String> {
    let mut r = ProtoReader::new(msg);
    let mut model_type = None;
    while !r.is_empty() {
        let (field, wire) = r.read_tag()?;
        match (field, wire) {
            (3, 0) => {
                let v = r.read_varint()?;
                model_type =
                    Some(u32::try_from(v).map_err(|_| "model_type out of range".to_string())?);
            }
            _ => r.skip(wire)?,
        }
    }
    Ok(model_type)
}

struct SpmNormalizer {
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

fn parse_spm_normalizer_spec(msg: &[u8]) -> Result<SpmNormalizer, String> {
    let mut r = ProtoReader::new(msg);
    let mut out = SpmNormalizer {
        add_dummy_prefix: true,
        remove_extra_whitespaces: true,
        escape_whitespaces: true,
    };
    while !r.is_empty() {
        let (field, wire) = r.read_tag()?;
        match (field, wire) {
            (3, 0) => out.add_dummy_prefix = r.read_varint()? != 0,
            (4, 0) => out.remove_extra_whitespaces = r.read_varint()? != 0,
            (5, 0) => out.escape_whitespaces = r.read_varint()? != 0,
            _ => r.skip(wire)?,
        }
    }
    Ok(out)
}

struct ParsedSpm {
    builder: VocabBuilder,
    scores: Vec<f32>,
    add_space_prefix: bool,
}

fn parse_sentencepiece_model(path: &Path, bytes: &[u8]) -> Result<ParsedSpm, FormatError> {
    check_embedded_len(path, bytes.len(), MAX_TOKENIZER_MODEL_BYTES)?;
    let mut r = ProtoReader::new(bytes);
    let mut pieces: Vec<SpmPiece> = Vec::new();
    let mut model_type: Option<u32> = None;
    let mut normalizer: Option<SpmNormalizer> = None;
    while !r.is_empty() {
        let (field, wire) = r
            .read_tag()
            .map_err(|e| tok_err(path, format!("malformed protobuf: {e}")))?;
        match (field, wire) {
            (1, 2) => {
                let msg = r
                    .read_len()
                    .map_err(|e| tok_err(path, format!("malformed piece: {e}")))?;
                let piece = parse_spm_piece(msg)
                    .map_err(|e| tok_err(path, format!("malformed piece: {e}")))?;
                if pieces.len() >= MAX_VOCAB {
                    return Err(FormatError::Limits {
                        what: format!("SentencePiece vocabulary in {}", path.display()),
                        limit: MAX_VOCAB as u64,
                    });
                }
                pieces.push(piece);
            }
            (2, 2) => {
                let msg = r
                    .read_len()
                    .map_err(|e| tok_err(path, format!("malformed trainer_spec: {e}")))?;
                if let Some(mt) = parse_spm_trainer_spec(msg)
                    .map_err(|e| tok_err(path, format!("malformed trainer_spec: {e}")))?
                {
                    model_type = Some(mt);
                }
            }
            (3, 2) => {
                let msg = r
                    .read_len()
                    .map_err(|e| tok_err(path, format!("malformed normalizer_spec: {e}")))?;
                normalizer = Some(
                    parse_spm_normalizer_spec(msg)
                        .map_err(|e| tok_err(path, format!("malformed normalizer_spec: {e}")))?,
                );
            }
            _ => r
                .skip(wire)
                .map_err(|e| tok_err(path, format!("malformed protobuf: {e}")))?,
        }
    }
    let model_type = model_type.unwrap_or(1);
    if model_type != 2 {
        let name = match model_type {
            1 => "UNIGRAM",
            2 => "BPE",
            3 => "WORD",
            4 => "CHAR",
            _ => "UNKNOWN",
        };
        return Err(unsupported(
            format!(
                "tokenizer.model trainer model_type is {name} (only SentencePiece BPE is supported)"
            ),
            "Unigram/Word/Char SentencePiece tokenizers are not supported; provide a BPE tokenizer.model",
        ));
    }
    if pieces.is_empty() {
        return Err(tok_err(path, "tokenizer.model contains no pieces"));
    }
    let mut builder = VocabBuilder::new(path);
    let mut scores = Vec::with_capacity(pieces.len());
    for (i, p) in pieces.into_iter().enumerate() {
        let gguf_ty = match p.sp_type {
            1 => TOKEN_TYPE_NORMAL,
            2 => TOKEN_TYPE_UNKNOWN,
            3 => TOKEN_TYPE_CONTROL,
            4 => TOKEN_TYPE_USER_DEFINED,
            5 => TOKEN_TYPE_BYTE,
            6 => TOKEN_TYPE_UNUSED,
            other => return Err(tok_err(path, format!("invalid SentencePiece type {other}"))),
        };
        builder.insert(i as u32, &p.piece, gguf_ty)?;
        scores.push(p.score);
    }
    let norm = normalizer.unwrap_or(SpmNormalizer {
        add_dummy_prefix: true,
        remove_extra_whitespaces: true,
        escape_whitespaces: true,
    });
    if !norm.remove_extra_whitespaces || !norm.escape_whitespaces {
        return Err(unsupported(
            "tokenizer.model normalizer disables whitespace normalization or escaping",
            "only standard SentencePiece normalization (add_dummy_prefix, escaped spaces) is supported",
        ));
    }
    Ok(ParsedSpm {
        builder,
        scores,
        add_space_prefix: norm.add_dummy_prefix,
    })
}

// ---------------------------------------------------------------------------
// tokenizer_config.json / added_tokens.json / generation_config.json
// ---------------------------------------------------------------------------

#[derive(Default)]
struct TokenizerConfig {
    bos: Vec<String>,
    eos: Vec<String>,
    pad: Vec<String>,
    unk: Vec<String>,
    add_bos: Option<bool>,
    add_eos: Option<bool>,
    chat_template: Option<String>,
    added_tokens: Vec<(u32, String, bool)>,
}

fn parse_special_field(root: &Json, key: &str, path: &Path) -> Result<Vec<String>, FormatError> {
    fn push(v: &Json, key: &str, path: &Path, out: &mut Vec<String>) -> Result<(), FormatError> {
        match v {
            Json::Null => Ok(()),
            Json::String(s) => {
                out.push(s.clone());
                Ok(())
            }
            Json::Object(o) => {
                let content = o.get("content").and_then(|c| c.as_str()).ok_or_else(|| {
                    tok_err(
                        path,
                        format!("'{key}' object is missing the string field 'content'"),
                    )
                })?;
                out.push(content.to_string());
                Ok(())
            }
            Json::Array(items) => {
                for item in items {
                    push(item, key, path, out)?;
                }
                Ok(())
            }
            _ => Err(tok_err(
                path,
                format!("'{key}' must be a token string, object with content, or array of those"),
            )),
        }
    }
    let mut out = Vec::new();
    if let Some(v) = root.get(key) {
        push(v, key, path, &mut out)?;
    }
    Ok(out)
}

fn parse_chat_template_field(v: &Json) -> Option<String> {
    match v {
        Json::String(s) => Some(s.clone()),
        Json::Array(items) => {
            let mut first = None;
            for item in items {
                match item {
                    Json::String(s) => {
                        if first.is_none() {
                            first = Some(s.clone());
                        }
                    }
                    Json::Object(o) => {
                        let Some(template) = o.get("template").and_then(|t| t.as_str()) else {
                            continue;
                        };
                        if o.get("name").and_then(|n| n.as_str()) == Some("default") {
                            return Some(template.to_string());
                        }
                        if first.is_none() {
                            first = Some(template.to_string());
                        }
                    }
                    _ => {}
                }
            }
            first
        }
        Json::Object(o) => o
            .get("template")
            .and_then(|t| t.as_str())
            .map(str::to_string),
        _ => None,
    }
}

fn parse_tokenizer_config(path: &Path, bytes: &[u8]) -> Result<TokenizerConfig, FormatError> {
    check_embedded_len(path, bytes.len(), MAX_TOKENIZER_AUX_BYTES)?;
    let root: Json =
        serde_json::from_slice(bytes).map_err(|e| tok_err(path, format!("malformed JSON: {e}")))?;
    let Some(obj) = root.as_object() else {
        return Err(tok_err(&path, "top-level JSON value must be an object"));
    };
    let mut out = TokenizerConfig {
        bos: parse_special_field(&root, "bos_token", &path)?,
        eos: parse_special_field(&root, "eos_token", &path)?,
        pad: parse_special_field(&root, "pad_token", &path)?,
        unk: parse_special_field(&root, "unk_token", &path)?,
        add_bos: None,
        add_eos: None,
        chat_template: obj.get("chat_template").and_then(parse_chat_template_field),
        added_tokens: Vec::new(),
    };
    for (key, slot) in [
        ("add_bos_token", &mut out.add_bos),
        ("add_eos_token", &mut out.add_eos),
    ] {
        match obj.get(key) {
            None | Some(Json::Null) => {}
            Some(Json::Bool(b)) => *slot = Some(*b),
            Some(_) => return Err(tok_err(&path, format!("'{key}' must be a boolean"))),
        }
    }
    match obj.get("added_tokens_decoder") {
        None | Some(Json::Null) => {}
        Some(Json::Object(map)) => {
            if map.len() > MAX_VOCAB {
                return Err(FormatError::Limits {
                    what: format!("added_tokens_decoder count in {}", path.display()),
                    limit: MAX_VOCAB as u64,
                });
            }
            for (key, value) in map {
                let id: u32 = key.parse().map_err(|_| {
                    tok_err(
                        &path,
                        format!("added_tokens_decoder key {key:?} is not a token id"),
                    )
                })?;
                let entry = value.as_object().ok_or_else(|| {
                    tok_err(
                        &path,
                        format!("added_tokens_decoder[{key}] must be an object"),
                    )
                })?;
                let content = entry
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        tok_err(
                            &path,
                            format!("added_tokens_decoder[{key}].content must be a string"),
                        )
                    })?;
                let special = entry
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                out.added_tokens.push((id, content.to_string(), special));
            }
        }
        Some(_) => return Err(tok_err(&path, "added_tokens_decoder must be an object")),
    }
    Ok(out)
}

fn apply_added_tokens_json(
    path: &Path,
    bytes: Option<&[u8]>,
    builder: &mut VocabBuilder,
) -> Result<(), FormatError> {
    let Some(bytes) = bytes else {
        return Ok(());
    };
    check_embedded_len(path, bytes.len(), MAX_TOKENIZER_AUX_BYTES)?;
    let root: Json =
        serde_json::from_slice(bytes).map_err(|e| tok_err(path, format!("malformed JSON: {e}")))?;
    let Some(obj) = root.as_object() else {
        return Err(tok_err(&path, "top-level JSON value must be an object"));
    };
    if obj.len() > MAX_VOCAB {
        return Err(FormatError::Limits {
            what: format!("added_tokens count in {}", path.display()),
            limit: MAX_VOCAB as u64,
        });
    }
    for (token, id_val) in obj {
        let id = id_val
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                tok_err(
                    &path,
                    format!("added token {token:?} has a non-integer or out-of-range id"),
                )
            })?;
        builder.insert_added(id, token, false)?;
    }
    Ok(())
}

fn parse_generation_config_eos(bytes: &[u8]) -> Option<Vec<u32>> {
    let value: Json = serde_json::from_slice(bytes).ok()?;
    match value.get("eos_token_id")? {
        Json::Number(n) => n
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .map(|id| vec![id]),
        Json::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(item.as_u64().and_then(|x| u32::try_from(x).ok())?);
            }
            Some(out)
        }
        _ => None,
    }
}

fn validate_id(id: u32, vocab_len: usize, what: &str, warnings: &mut Vec<String>) -> Option<u32> {
    if (id as usize) < vocab_len {
        Some(id)
    } else {
        warnings.push(format!(
            "{what} token id {id} is outside the {vocab_len}-token vocabulary; ignored"
        ));
        None
    }
}

// ---------------------------------------------------------------------------
// Synthesis
// ---------------------------------------------------------------------------

fn optional_file(dir: &Path, name: &str, limit: u64) -> Result<Option<Vec<u8>>, FormatError> {
    let path = dir.join(name);
    if !path.is_file() {
        return Ok(None);
    }
    read_file_capped(&path, limit).map(Some)
}

/// Build GGUF tokenizer metadata from the tokenizer files in `dir`.
pub fn synthesize_tokenizer(dir: &Path, cfg: &HfConfig) -> Result<SynthTokenizer, FormatError> {
    let ids = TokenizerIds {
        bos_token_id: cfg.bos_token_id,
        eos_token_ids: cfg.eos_token_ids.clone(),
        pad_token_id: cfg.pad_token_id,
    };
    let tokenizer_json = optional_file(dir, "tokenizer.json", MAX_TOKENIZER_JSON_BYTES)?;
    let tokenizer_model = optional_file(dir, "tokenizer.model", MAX_TOKENIZER_MODEL_BYTES)?;
    let tokenizer_config = optional_file(dir, "tokenizer_config.json", MAX_TOKENIZER_AUX_BYTES)?;
    let added_tokens = optional_file(dir, "added_tokens.json", MAX_TOKENIZER_AUX_BYTES)?;
    // generation_config.json is optional (only contributes extra EOS ids); an
    // oversized file is ignored with a warning instead of failing the load.
    let mut extra_warnings: Vec<String> = Vec::new();
    let generation_config = match optional_file(
        dir,
        "generation_config.json",
        MAX_TOKENIZER_AUX_BYTES,
    ) {
        Ok(bytes) => bytes,
        Err(FormatError::Limits { .. }) => {
            extra_warnings.push(format!(
                    "ignoring generation_config.json: size exceeds the {MAX_TOKENIZER_AUX_BYTES}-byte limit"
                ));
            None
        }
        Err(e) => return Err(e),
    };
    let mut jinja_text: Option<String> = None;
    let mut jinja_error: Option<String> = None;
    let jinja = dir.join("chat_template.jinja");
    if jinja.is_file() {
        match std::fs::read_to_string(&jinja) {
            Ok(s) if !s.is_empty() => jinja_text = Some(s),
            Ok(_) => {}
            Err(e) => {
                jinja_error = Some(format!(
                    "failed to read chat template {}: {e}",
                    jinja.display()
                ))
            }
        }
    }
    let resources = TokenizerResources {
        tokenizer_json: tokenizer_json.as_deref(),
        tokenizer_model: tokenizer_model.as_deref(),
        tokenizer_config: tokenizer_config.as_deref(),
        added_tokens: added_tokens.as_deref(),
        generation_config: generation_config.as_deref(),
        chat_template_jinja: jinja_text.as_deref().map(str::as_bytes),
        allow_ignore_merges: false,
    };
    let mut synth = synthesize_tokenizer_from_resources(dir, &resources, &ids)?;
    if !extra_warnings.is_empty() {
        let mut all = extra_warnings;
        all.append(&mut synth.warnings);
        synth.warnings = all;
    }
    if let Some(message) = jinja_error {
        if !synth.metadata.contains_key("tokenizer.chat_template") {
            synth.warnings.push(message);
        }
    }
    Ok(synth)
}

/// Build GGUF tokenizer metadata from in-memory tokenizer resources.
///
/// `label` is used only for diagnostics and error paths. `resources` carries
/// the raw bytes of `tokenizer.json` or `tokenizer.model` plus optional
/// auxiliary files; missing optional resources are treated like absent files.
pub fn synthesize_tokenizer_from_resources(
    label: &Path,
    resources: &TokenizerResources<'_>,
    ids: &TokenizerIds,
) -> Result<SynthTokenizer, FormatError> {
    let has_json = resources.tokenizer_json.is_some();
    let has_model = resources.tokenizer_model.is_some();
    if !has_json && !has_model {
        return Err(FormatError::MissingTokenizer {
            dir: label.to_path_buf(),
        });
    }
    let config_path = label.join("tokenizer_config.json");
    let mut tc = match resources.tokenizer_config {
        Some(bytes) => parse_tokenizer_config(&config_path, bytes)?,
        None => TokenizerConfig::default(),
    };
    let mut warnings = Vec::new();

    enum Parsed {
        Bpe(ParsedBpe),
        Spm(ParsedSpm),
    }
    let parsed = if let Some(bytes) = resources.tokenizer_json {
        Parsed::Bpe(parse_tokenizer_json(
            &label.join("tokenizer.json"),
            bytes,
            resources.allow_ignore_merges,
        )?)
    } else {
        let bytes = resources.tokenizer_model.unwrap_or(&[]);
        Parsed::Spm(parse_sentencepiece_model(
            &label.join("tokenizer.model"),
            bytes,
        )?)
    };

    let (mut builder, kind, merges, scores, pre_type, add_space_prefix, unk_token_from_file) =
        match parsed {
            Parsed::Bpe(bpe) => (
                bpe.builder,
                SynthTokenizerKind::Gpt2Bpe,
                Some(bpe.merges),
                None,
                Some(bpe.pre_type),
                false,
                bpe.unk_token,
            ),
            Parsed::Spm(spm) => (
                spm.builder,
                SynthTokenizerKind::SentencePiece,
                None,
                Some(spm.scores),
                None,
                spm.add_space_prefix,
                None,
            ),
        };

    // Extra added tokens from tokenizer_config.json and added_tokens.json.
    for (id, content, special) in tc.added_tokens.drain(..) {
        builder.insert_added(id, &content, special)?;
    }
    apply_added_tokens_json(
        &label.join("added_tokens.json"),
        resources.added_tokens,
        &mut builder,
    )?;

    let final_vocab = builder.finalize()?;
    let vocab_len = final_vocab.tokens.len();
    // Muse-Glimmer's turn-end token is stored as `tokenizer.ggml.eot_token_id`
    // when the HF tokenizer carries `<|eot|>` (the engine falls back to the
    // canonical default when absent).
    let eot_token_id = final_vocab.by_token.get("<|eot|>").copied();

    let resolve_tokens = |names: &[String], field: &str, warnings: &mut Vec<String>| -> Vec<u32> {
        let mut ids = Vec::new();
        for name in names {
            match final_vocab.by_token.get(name) {
                Some(&id) => {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
                None => warnings.push(format!(
                    "tokenizer_config.json {field} token {name:?} is not in the vocabulary"
                )),
            }
        }
        ids
    };

    // BOS: tokenizer_config token string, else config.json bos_token_id.
    let mut bos_id = resolve_tokens(&tc.bos, "bos_token", &mut warnings)
        .first()
        .copied();
    if bos_id.is_none() {
        if let Some(id) = ids.bos_token_id {
            bos_id = validate_id(id, vocab_len, "bos", &mut warnings);
        }
    }

    // EOS: union (deduplicated, deterministic order) of tokenizer_config.json
    // eos_token strings, config.json eos_token_id (int or list) and
    // generation_config.json eos_token_id (int or list). Qwen2.5 checkpoints
    // commonly name one token in tokenizer_config while listing extra stop ids
    // in config.json / generation_config.json.
    let mut eos_ids = resolve_tokens(&tc.eos, "eos_token", &mut warnings);
    for &id in &ids.eos_token_ids {
        if let Some(v) = validate_id(id, vocab_len, "eos", &mut warnings) {
            if !eos_ids.contains(&v) {
                eos_ids.push(v);
            }
        }
    }
    if let Some(bytes) = resources.generation_config {
        if (bytes.len() as u64) > MAX_TOKENIZER_AUX_BYTES {
            warnings.push(format!(
                "ignoring generation_config.json: size exceeds the {MAX_TOKENIZER_AUX_BYTES}-byte limit"
            ));
        } else if let Some(gen_ids) = parse_generation_config_eos(bytes) {
            for id in gen_ids {
                if let Some(v) = validate_id(id, vocab_len, "eos", &mut warnings) {
                    if !eos_ids.contains(&v) {
                        eos_ids.push(v);
                    }
                }
            }
        }
    }

    // PAD.
    let mut pad_id = resolve_tokens(&tc.pad, "pad_token", &mut warnings)
        .first()
        .copied();
    if pad_id.is_none() {
        if let Some(id) = ids.pad_token_id {
            pad_id = validate_id(id, vocab_len, "pad", &mut warnings);
        }
    }

    // UNK: tokenizer_config unk_token, else tokenizer.json model.unk_token,
    // else the first UNKNOWN-typed token (SentencePiece `<unk>`).
    let mut unk_id = resolve_tokens(&tc.unk, "unk_token", &mut warnings)
        .first()
        .copied();
    if unk_id.is_none() {
        if let Some(tok) = &unk_token_from_file {
            unk_id = final_vocab.by_token.get(tok).copied();
        }
    }
    if unk_id.is_none() {
        unk_id = final_vocab
            .token_types
            .iter()
            .position(|&t| t == TOKEN_TYPE_UNKNOWN)
            .map(|i| i as u32);
    }

    let add_bos = tc
        .add_bos
        .unwrap_or(kind == SynthTokenizerKind::SentencePiece);
    let add_eos = tc.add_eos.unwrap_or(false);

    // Chat template: tokenizer_config.json chat_template, else chat_template.jinja.
    let mut chat_template = tc.chat_template;
    if chat_template.is_none() {
        if let Some(bytes) = resources.chat_template_jinja {
            match std::str::from_utf8(bytes) {
                Ok(s) if !s.is_empty() => chat_template = Some(s.to_string()),
                Ok(_) => {}
                Err(e) => warnings.push(format!(
                    "failed to read chat template {}: {e}",
                    label.join("chat_template.jinja").display()
                )),
            }
        }
    }

    let mut token_types = final_vocab.token_types;
    if let Some(id) = unk_id {
        let slot = &mut token_types[id as usize];
        if *slot == TOKEN_TYPE_NORMAL {
            *slot = TOKEN_TYPE_UNKNOWN;
        }
    }

    let mut metadata = BTreeMap::new();
    metadata.insert(
        "tokenizer.ggml.model".to_string(),
        Value::String(kind.as_str().to_string()),
    );
    if let Some(pre) = &pre_type {
        metadata.insert("tokenizer.ggml.pre".to_string(), Value::String(pre.clone()));
    }
    metadata.insert(
        "tokenizer.ggml.tokens".to_string(),
        str_array(final_vocab.tokens),
    );
    metadata.insert(
        "tokenizer.ggml.token_type".to_string(),
        i32_array(&token_types),
    );
    if let Some(merges) = merges {
        metadata.insert("tokenizer.ggml.merges".to_string(), str_array(merges));
    }
    if let Some(scores) = scores {
        metadata.insert("tokenizer.ggml.scores".to_string(), f32_array(&scores));
    }
    if let Some(bos) = bos_id {
        metadata.insert("tokenizer.ggml.bos_token_id".to_string(), Value::U32(bos));
    }
    if eos_ids.len() == 1 {
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_string(),
            Value::U32(eos_ids[0]),
        );
    } else if eos_ids.len() > 1 {
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_string(),
            Value::Array {
                ty: 4,
                values: eos_ids.iter().map(|&id| Value::U32(id)).collect(),
            },
        );
    }
    if let Some(unk) = unk_id {
        metadata.insert(
            "tokenizer.ggml.unknown_token_id".to_string(),
            Value::U32(unk),
        );
    }
    if let Some(pad) = pad_id {
        metadata.insert(
            "tokenizer.ggml.padding_token_id".to_string(),
            Value::U32(pad),
        );
    }
    if let Some(eot) = eot_token_id {
        metadata.insert("tokenizer.ggml.eot_token_id".to_string(), Value::U32(eot));
    }
    metadata.insert(
        "tokenizer.ggml.add_bos_token".to_string(),
        Value::Bool(add_bos),
    );
    metadata.insert(
        "tokenizer.ggml.add_eos_token".to_string(),
        Value::Bool(add_eos),
    );
    metadata.insert(
        "tokenizer.ggml.add_space_prefix".to_string(),
        Value::Bool(add_space_prefix),
    );
    if let Some(template) = chat_template {
        if !template.is_empty() {
            metadata.insert(
                "tokenizer.chat_template".to_string(),
                Value::String(template),
            );
        }
    }

    Ok(SynthTokenizer {
        metadata,
        kind,
        pre_type,
        vocab_size: vocab_len,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ds_pre(
        digits: &str,
        cjk: &str,
        main: &str,
        byte_level: serde_json::Value,
    ) -> serde_json::Value {
        json!({
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": digits}, "behavior": "Isolated", "invert": false},
                {"type": "Split", "pattern": {"Regex": cjk}, "behavior": "Isolated", "invert": false},
                {"type": "Split", "pattern": {"Regex": main}, "behavior": "Isolated", "invert": false},
                byte_level
            ]
        })
    }

    const DS_DIGITS: &str = r"\p{N}{1,3}";
    const DS_CJK: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
    const DS_MAIN: &str = concat!(
        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^"##,
        "\r\n",
        r##"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+["##,
        "\r\n",
        r##"]*|\s*["##,
        "\r\n",
        r##"]+|\s+(?!\S)|\s+"##,
    );

    #[test]
    fn deepseek_v41_pre_tokenizer_allowlist_accepts_exact_sequence_only() {
        let ok_byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false});
        let root =
            json!({"pre_tokenizer": ds_pre(DS_DIGITS, DS_CJK, DS_MAIN, ok_byte_level.clone())});
        assert_eq!(classify_pre_tokenizer(&root).unwrap(), "deepseek-v41");

        // Reject any deviation: wrong regex, wrong order, wrong behavior,
        // invert=true, ByteLevel with regex, extra/missing step.
        let reject = |pre: serde_json::Value| {
            let root = json!({"pre_tokenizer": pre});
            assert!(classify_pre_tokenizer(&root).is_err(), "{root}");
        };
        reject(ds_pre(
            r"\p{N}{1,4}",
            DS_CJK,
            DS_MAIN,
            ok_byte_level.clone(),
        ));
        reject(ds_pre(
            DS_DIGITS,
            "[一-龥]+",
            DS_MAIN,
            ok_byte_level.clone(),
        ));
        reject(ds_pre(DS_CJK, DS_DIGITS, DS_MAIN, ok_byte_level.clone()));
        let mut main_alt = ok_byte_level.clone();
        main_alt["use_regex"] = json!(true);
        reject(ds_pre(DS_DIGITS, DS_CJK, DS_MAIN, main_alt));
        let mut pre = ds_pre(DS_DIGITS, DS_CJK, DS_MAIN, ok_byte_level.clone());
        pre["pretokenizers"][0]["start"] = json!("Isolated");
        pre["pretokenizers"][0]["behavior"] = json!("Removed");
        reject(pre.clone());
        let mut pre = ds_pre(DS_DIGITS, DS_CJK, DS_MAIN, ok_byte_level.clone());
        pre["pretokenizers"][1]["invert"] = json!(true);
        reject(pre);
        let mut pre = ds_pre(DS_DIGITS, DS_CJK, DS_MAIN, ok_byte_level.clone());
        pre["pretokenizers"].as_array_mut().unwrap().pop();
        reject(pre);
        // The classic single-regex and plain ByteLevel paths are unchanged.
        let qwen2 = json!({"pre_tokenizer": {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated"}});
        assert_eq!(classify_pre_tokenizer(&qwen2).unwrap(), "qwen2");
        let gpt2 = json!({"pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false}});
        assert_eq!(classify_pre_tokenizer(&gpt2).unwrap(), "gpt2");
    }
}
