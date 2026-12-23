//! GGUF tokenizer implementation: GPT-2 style byte-level BPE and SentencePiece
//! (llama) BPE, including incremental streaming decode.

use std::collections::HashMap;

use fancy_regex::Regex;
use loki_gguf::{GgufFile, Value};
use thiserror::Error;
use unicode_normalization::UnicodeNormalization;

pub const TOKEN_TYPE_NORMAL: u8 = 1;
pub const TOKEN_TYPE_UNKNOWN: u8 = 2;
pub const TOKEN_TYPE_CONTROL: u8 = 3;
pub const TOKEN_TYPE_USER_DEFINED: u8 = 4;
pub const TOKEN_TYPE_UNUSED: u8 = 5;
pub const TOKEN_TYPE_BYTE: u8 = 6;

const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const LLAMA3_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN4_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// GPT-4o / Llama 4 (o200k) pre-tokenizer: case-aware word runs, 1-3 digit
/// groups, punctuation runs keeping `/` and newlines, and whitespace.
const LLAMA4_PATTERN: &str = r"(?:[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// DeepSeek-V4.1 pre-tokenization: three isolated regex splits applied in
/// sequence (digits, CJK, general word/punctuation) followed by byte-level BPE.
pub const DEEPSEEK_V41_DIGITS_PATTERN: &str = r"\p{N}{1,3}";
pub const DEEPSEEK_V41_CJK_PATTERN: &str =
    r"[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
pub const DEEPSEEK_V41_MAIN_PATTERN: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;

/// GLM-4 / GLM-5.3-Flash pre-tokenizer: letters (without combining marks),
/// digits grouped up to three per token, the usual contractions and
/// punctuation/whitespace runs (identical in structure to the llama-3 regex).
const GLM4_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const MINIMAX_M2_PATTERN_1: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const MINIMAX_M2_PATTERN_2: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] loki_gguf::GgufError),
    #[error("GGUF file has no tokenizer.ggml.tokens metadata")]
    MissingTokens,
    #[error("tokenizer.ggml.tokens is not a string array")]
    BadTokens,
    #[error("tokenizer.ggml.scores has {0} entries but the vocabulary has {1}")]
    BadScores(usize, usize),
    #[error("tokenizer.ggml.token_type has {0} entries but the vocabulary has {1}")]
    BadTokenTypes(usize, usize),
    #[error("unsupported tokenizer model '{0}' (supported: gpt2, llama)")]
    UnsupportedModel(String),
    #[error("invalid pre-tokenizer regex: {0}")]
    BadRegex(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// GPT-2 style byte-level BPE (`tokenizer.ggml.model = "gpt2"`).
    Bpe,
    /// SentencePiece BPE (`tokenizer.ggml.model = "llama"`).
    SentencePiece,
}

#[derive(Debug, Clone)]
pub struct SpecialToken {
    pub text: String,
    pub id: u32,
    pub token_type: u8,
}

/// GPT-2's reversible byte-to-unicode mapping.
pub fn gpt2_byte_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0u32..256 {
        let c = b as u8;
        let printable =
            (33..=126).contains(&c) || (161..=172).contains(&c) || (174..=255).contains(&c);
        if printable {
            table[b as usize] = char::from_u32(b).unwrap();
        } else {
            table[b as usize] = char::from_u32(next).unwrap();
            next += 1;
        }
    }
    table
}

fn parse_byte_token(token: &str) -> Option<u8> {
    let bytes = token.as_bytes();
    if bytes.len() == 6 && &bytes[..3] == b"<0x" && bytes[5] == b'>' {
        let hex = std::str::from_utf8(&bytes[3..5]).ok()?;
        u8::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

/// Tokenizer loaded from GGUF vocabulary metadata.
pub struct Tokenizer {
    kind: ModelKind,
    tokens: Vec<String>,
    token_types: Vec<u8>,
    scores: Vec<f32>,
    token_to_id: HashMap<String, u32>,
    /// Normal-token lookup used for BPE merging (excludes control/special tokens).
    merge_ids: HashMap<String, u32>,
    byte_token_ids: [Option<u32>; 256],
    merge_ranks: HashMap<String, HashMap<String, u32>>,
    specials: Vec<SpecialToken>,
    /// First bytes of all special tokens; other positions need no comparison.
    special_first_bytes: [bool; 256],
    /// Sequential pre-tokenizer split stages (empty for non-BPE tokenizers).
    pretok: Vec<Regex>,
    /// Apply NFC normalization to unmatched segments before pre-tokenizing.
    nfc: bool,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    bos_id: Option<u32>,
    eos_ids: Vec<u32>,
    unk_id: Option<u32>,
    pad_id: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    add_space_prefix: bool,
    pre_type: String,
    /// Flattened per-token decoded byte pieces for `first_non_special = false`.
    piece_data: Vec<u8>,
    piece_offsets: Vec<u32>,
    /// Variant for the first non-special token when SentencePiece strips a
    /// leading `▁` (only stored when it can differ from `piece_*`).
    first_piece_data: Option<Vec<u8>>,
    first_piece_offsets: Option<Vec<u32>>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("kind", &self.kind)
            .field("vocab_size", &self.tokens.len())
            .field("pre_type", &self.pre_type)
            .field("bos_id", &self.bos_id)
            .field("eos_ids", &self.eos_ids)
            .finish()
    }
}

fn read_id_list(value: Option<&Value>) -> Vec<u32> {
    match value {
        Some(Value::Array { values, .. }) => values
            .iter()
            .filter_map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()))
            .collect(),
        Some(v) => v
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .into_iter()
            .collect(),
        None => Vec::new(),
    }
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, TokenizerError> {
        let tokens_val = gguf
            .get("tokenizer.ggml.tokens")
            .ok_or(TokenizerError::MissingTokens)?;
        let tokens: Vec<String> = tokens_val
            .as_array()
            .ok_or(TokenizerError::BadTokens)?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(|s| s.to_string())
                    .ok_or(TokenizerError::BadTokens)
            })
            .collect::<Result<_, _>>()?;
        let vocab_size = tokens.len();

        let model = gguf
            .get_str("tokenizer.ggml.model")
            .unwrap_or("gpt2")
            .to_ascii_lowercase();
        let kind = match model.as_str() {
            "gpt2" => ModelKind::Bpe,
            "llama" => ModelKind::SentencePiece,
            other => return Err(TokenizerError::UnsupportedModel(other.to_string())),
        };

        let scores: Vec<f32> = match gguf
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_f32_array())
        {
            Some(s) => {
                if s.len() != vocab_size {
                    return Err(TokenizerError::BadScores(s.len(), vocab_size));
                }
                s
            }
            None => vec![0.0; vocab_size],
        };

        let mut token_types: Vec<u8> = match gguf
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_array())
        {
            Some(t) => {
                if t.len() != vocab_size {
                    return Err(TokenizerError::BadTokenTypes(t.len(), vocab_size));
                }
                t.iter().map(|v| (*v).clamp(0, 255) as u8).collect()
            }
            None => vec![TOKEN_TYPE_NORMAL; vocab_size],
        };

        let bos_id = read_id_list(gguf.get("tokenizer.ggml.bos_token_id"))
            .first()
            .copied();
        let eos_ids = read_id_list(gguf.get("tokenizer.ggml.eos_token_id"));
        let unk_id = read_id_list(gguf.get("tokenizer.ggml.unknown_token_id"))
            .first()
            .copied();
        let pad_id = read_id_list(gguf.get("tokenizer.ggml.padding_token_id"))
            .first()
            .copied();

        // Some GGUFs omit token_type for well-known special tokens but still reference
        // them as BOS/EOS. Mark those as control tokens.
        if let Some(b) = bos_id {
            if let Some(t) = token_types.get_mut(b as usize) {
                if *t == TOKEN_TYPE_NORMAL {
                    *t = TOKEN_TYPE_CONTROL;
                }
            }
        }
        for &e in &eos_ids {
            if let Some(t) = token_types.get_mut(e as usize) {
                if *t == TOKEN_TYPE_NORMAL {
                    *t = TOKEN_TYPE_CONTROL;
                }
            }
        }
        if let Some(u) = unk_id {
            if let Some(t) = token_types.get_mut(u as usize) {
                if *t == TOKEN_TYPE_NORMAL {
                    *t = TOKEN_TYPE_UNKNOWN;
                }
            }
        }

        let mut token_to_id = HashMap::with_capacity(vocab_size);
        let mut merge_ids = HashMap::with_capacity(vocab_size);
        let mut specials = Vec::new();
        let mut byte_token_ids = [None; 256];
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as u32;
            token_to_id.entry(tok.clone()).or_insert(id);
            let ty = token_types[i];
            if ty == TOKEN_TYPE_NORMAL {
                merge_ids.entry(tok.clone()).or_insert(id);
            }
            if matches!(
                ty,
                TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED | TOKEN_TYPE_UNKNOWN
            ) && !tok.is_empty()
            {
                specials.push(SpecialToken {
                    text: tok.clone(),
                    id,
                    token_type: ty,
                });
            }
            if matches!(ty, TOKEN_TYPE_BYTE | TOKEN_TYPE_NORMAL | TOKEN_TYPE_UNUSED)
                && kind == ModelKind::SentencePiece
            {
                if let Some(b) = parse_byte_token(tok) {
                    byte_token_ids[b as usize].get_or_insert(id);
                }
            }
        }
        // Also recognise byte tokens without token_type metadata.
        if kind == ModelKind::SentencePiece {
            for (i, tok) in tokens.iter().enumerate() {
                if let Some(b) = parse_byte_token(tok) {
                    byte_token_ids[b as usize].get_or_insert(i as u32);
                }
            }
        }
        // Longest match first for greedy special token scanning.
        specials.sort_by(|a, b| b.text.len().cmp(&a.text.len()).then(a.id.cmp(&b.id)));
        let mut special_first_bytes = [false; 256];
        for special in &specials {
            special_first_bytes[usize::from(special.text.as_bytes()[0])] = true;
        }

        let mut merge_ranks: HashMap<String, HashMap<String, u32>> = HashMap::new();
        if let Some(merges_val) = gguf.get("tokenizer.ggml.merges") {
            if let Some(merges) = merges_val.as_string_array() {
                for (rank, m) in merges.iter().enumerate() {
                    if let Some((a, b)) = m.split_once(' ') {
                        merge_ranks
                            .entry(a.to_string())
                            .or_default()
                            .entry(b.to_string())
                            .or_insert(rank as u32);
                    }
                }
            }
        }

        let pre_type = gguf
            .get_str("tokenizer.ggml.pre")
            .unwrap_or("default")
            .to_string();
        let mut pretok = Vec::new();
        if kind == ModelKind::Bpe {
            let patterns: &[&str] = match pre_type.as_str() {
                "minimax-m2" => &[MINIMAX_M2_PATTERN_1, MINIMAX_M2_PATTERN_2],
                "llama4" | "gpt-4o" | "kanana2" | "talkie" => &[LLAMA4_PATTERN],
                "deepseek-v41" => &[
                    DEEPSEEK_V41_DIGITS_PATTERN,
                    DEEPSEEK_V41_CJK_PATTERN,
                    DEEPSEEK_V41_MAIN_PATTERN,
                ],
                p if p.contains("llama") => &[LLAMA3_PATTERN],
                p if p.contains("glm4") => &[GLM4_PATTERN],
                p if p.contains("qwen4") => &[QWEN4_PATTERN],
                p if p.contains("qwen") => &[QWEN2_PATTERN],
                _ => &[GPT2_PATTERN],
            };
            for pattern in patterns {
                pretok.push(
                    Regex::new(pattern).map_err(|e| TokenizerError::BadRegex(e.to_string()))?,
                );
            }
        }
        let nfc = gguf
            .get_bool("tokenizer.ggml.normalizer.nfc")
            .unwrap_or(false);

        let byte_encoder = gpt2_byte_to_unicode();
        let mut byte_decoder = HashMap::with_capacity(256);
        for (b, c) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(*c, b as u8);
        }

        // MiniMax files do not say that a text starts with BOS. The chat template
        // writes it, and without it the model does not continue a text sensibly.
        let add_bos = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(pre_type == "minimax-m2");
        let add_eos = gguf
            .get_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or(false);
        let add_space_prefix = gguf
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(kind == ModelKind::SentencePiece);

        let mut tokenizer = Self {
            kind,
            tokens,
            token_types,
            scores,
            token_to_id,
            merge_ids,
            byte_token_ids,
            merge_ranks,
            specials,
            special_first_bytes,
            pretok,
            nfc,
            byte_encoder,
            byte_decoder,
            bos_id,
            eos_ids,
            unk_id,
            pad_id,
            add_bos,
            add_eos,
            add_space_prefix,
            pre_type,
            piece_data: Vec::new(),
            piece_offsets: Vec::new(),
            first_piece_data: None,
            first_piece_offsets: None,
        };
        tokenizer.build_piece_cache();
        Ok(tokenizer)
    }

    fn build_piece_cache(&mut self) {
        fn build(tok: &Tokenizer, first: bool) -> (Vec<u8>, Vec<u32>) {
            let vocab = tok.tokens.len();
            let mut data = Vec::new();
            let mut offsets = Vec::with_capacity(vocab + 1);
            offsets.push(0u32);
            for id in 0..vocab as u32 {
                let piece = if tok.is_special(id) {
                    tok.tokens[id as usize].as_bytes().to_vec()
                } else {
                    tok.token_piece_bytes(id, first)
                };
                data.extend_from_slice(&piece);
                assert!(
                    data.len() <= u32::MAX as usize,
                    "tokenizer vocabulary piece bytes exceed 4 GiB"
                );
                offsets.push(data.len() as u32);
            }
            (data, offsets)
        }

        let (data, offsets) = build(self, false);
        self.piece_data = data;
        self.piece_offsets = offsets;
        if self.kind == ModelKind::SentencePiece && self.add_space_prefix {
            let (data, offsets) = build(self, true);
            self.first_piece_data = Some(data);
            self.first_piece_offsets = Some(offsets);
        }
    }

    /// Raw decoded bytes for token `id` as emitted into generation output.
    ///
    /// `first_non_special` mirrors the initial state of [`StreamDecoder`]:
    /// SentencePiece strips one leading `▁` on the first non-special token.
    /// Out-of-range ids return an empty slice. Special tokens return their
    /// literal vocabulary text (callers can check [`Tokenizer::is_special`]).
    pub fn token_bytes(&self, id: u32, first_non_special: bool) -> &[u8] {
        let idx = id as usize;
        let (data, offsets) = if first_non_special {
            match (&self.first_piece_data, &self.first_piece_offsets) {
                (Some(data), Some(offsets)) => (data.as_slice(), offsets.as_slice()),
                _ => (self.piece_data.as_slice(), self.piece_offsets.as_slice()),
            }
        } else {
            (self.piece_data.as_slice(), self.piece_offsets.as_slice())
        };
        if idx + 1 >= offsets.len() {
            return &[];
        }
        let start = offsets[idx] as usize;
        let end = offsets[idx + 1] as usize;
        &data[start..end]
    }

    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn pre_type(&self) -> &str {
        &self.pre_type
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_id
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    /// Register an additional end-of-sequence token id (ignored when it is out
    /// of range or already present).
    pub fn add_eos_token_id(&mut self, id: u32) {
        if (id as usize) < self.tokens.len() && !self.eos_ids.contains(&id) {
            self.eos_ids.push(id);
        }
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_ids.first().copied()
    }

    pub fn unk_token_id(&self) -> Option<u32> {
        self.unk_id
    }

    pub fn pad_token_id(&self) -> Option<u32> {
        self.pad_id
    }

    pub fn add_bos(&self) -> bool {
        self.add_bos
    }

    pub fn add_eos(&self) -> bool {
        self.add_eos
    }

    pub fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub fn token_type(&self, id: u32) -> Option<u8> {
        self.token_types.get(id as usize).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        matches!(
            self.token_type(id),
            Some(TOKEN_TYPE_CONTROL | TOKEN_TYPE_UNKNOWN | TOKEN_TYPE_USER_DEFINED)
        )
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.token_type(id) == Some(TOKEN_TYPE_CONTROL)
    }

    pub fn special_tokens(&self) -> &[SpecialToken] {
        &self.specials
    }

    /// Check that two tokenizers share the exact same token-id mapping, so
    /// token ids produced by one model can be fed to the other (speculative
    /// draft models). Returns `None` when compatible, or a description of the
    /// first mismatch found (model kind, pre-tokenizer, vocabulary size, token
    /// string, token type or special-token table).
    pub fn vocab_mismatch(&self, other: &Tokenizer) -> Option<String> {
        if self.kind != other.kind {
            return Some(format!(
                "tokenizer model differs ({:?} vs {:?})",
                self.kind, other.kind
            ));
        }
        if self.pre_type != other.pre_type {
            return Some(format!(
                "pre-tokenizer differs ({:?} vs {:?})",
                self.pre_type, other.pre_type
            ));
        }
        if self.tokens.len() != other.tokens.len() {
            return Some(format!(
                "vocabulary size differs ({} vs {})",
                self.tokens.len(),
                other.tokens.len()
            ));
        }
        for (id, (a, b)) in self.tokens.iter().zip(other.tokens.iter()).enumerate() {
            if a != b {
                return Some(format!("token {id} differs ({a:?} vs {b:?})"));
            }
        }
        for (id, (a, b)) in self
            .token_types
            .iter()
            .zip(other.token_types.iter())
            .enumerate()
        {
            if a != b {
                return Some(format!(
                    "token {id} ({:?}) type differs ({a} vs {b})",
                    self.tokens[id]
                ));
            }
        }
        if self.specials.len() != other.specials.len() {
            return Some(format!(
                "special token count differs ({} vs {})",
                self.specials.len(),
                other.specials.len()
            ));
        }
        for (a, b) in self.specials.iter().zip(other.specials.iter()) {
            if a.text != b.text || a.id != b.id || a.token_type != b.token_type {
                return Some(format!(
                    "special token differs ({:?} id {} type {} vs {:?} id {} type {})",
                    a.text, a.id, a.token_type, b.text, b.id, b.token_type
                ));
            }
        }
        None
    }

    pub fn special_token_id(&self, text: &str) -> Option<u32> {
        self.specials.iter().find(|s| s.text == text).map(|s| s.id)
    }

    /// Encode text, recognising special tokens that appear literally in it.
    /// BOS/EOS are not added automatically.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_inner(text, true, false, false)
    }

    /// Encode text without recognising special tokens in it.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        self.encode_inner(text, false, false, false)
    }

    /// Encode with full control over special-token parsing and BOS/EOS insertion.
    pub fn encode_with_flags(
        &self,
        text: &str,
        parse_special: bool,
        add_bos: bool,
        add_eos: bool,
    ) -> Vec<u32> {
        self.encode_inner(text, parse_special, add_bos, add_eos)
    }

    /// Encode a raw text prompt the way llama.cpp does: honour the vocabulary's
    /// `add_bos_token` / `add_eos_token` settings and parse special tokens.
    pub fn encode_raw(&self, text: &str) -> Vec<u32> {
        self.encode_inner(text, true, self.add_bos, self.add_eos)
    }

    fn encode_inner(
        &self,
        text: &str,
        parse_special: bool,
        add_bos: bool,
        add_eos: bool,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            // Some chat templates (Muse-Glimmer's included) render the BOS
            // literal themselves; do not prepend a second copy when the text
            // already starts with the BOS token recognized as a special token.
            let already_has_bos = parse_special
                && self.bos_id.is_some_and(|bos| {
                    // Only recognize the literal when that id is actually a
                    // special token in this checkpoint; an odd token-type table
                    // that marks BOS as normal must not suppress BOS insertion.
                    self.specials.iter().any(|special| special.id == bos)
                        && self.tokens.get(bos as usize).is_some_and(|bos_text| {
                            !bos_text.is_empty() && text.starts_with(bos_text.as_str())
                        })
                });
            if let Some(b) = self.bos_id {
                if !already_has_bos {
                    out.push(b);
                }
            }
        }
        if text.is_empty() {
            if add_eos {
                if let Some(e) = self.eos_token_id() {
                    out.push(e);
                }
            }
            return out;
        }
        if parse_special && !self.specials.is_empty() {
            let bytes = text.as_bytes();
            let mut seg_start = 0usize;
            let mut pos = 0usize;
            while pos < bytes.len() {
                if self.special_first_bytes[usize::from(bytes[pos])] {
                    if let Some(sp) = self.specials.iter().find(|sp| {
                        let sb = sp.text.as_bytes();
                        pos + sb.len() <= bytes.len() && &bytes[pos..pos + sb.len()] == sb
                    }) {
                        if seg_start < pos {
                            self.encode_segment(&text[seg_start..pos], &mut out);
                        }
                        out.push(sp.id);
                        pos += sp.text.len();
                        seg_start = pos;
                        continue;
                    }
                }
                pos += 1;
            }
            if seg_start < bytes.len() {
                self.encode_segment(&text[seg_start..], &mut out);
            }
        } else {
            self.encode_segment(text, &mut out);
        }
        if add_eos {
            if let Some(e) = self.eos_token_id() {
                out.push(e);
            }
        }
        out
    }

    fn encode_segment(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match self.kind {
            ModelKind::Bpe => {
                let normalized;
                let text = if self.nfc {
                    normalized = text.nfc().collect::<String>();
                    normalized.as_str()
                } else {
                    text
                };
                if text.is_empty() {
                    return;
                }
                if self.pretok.is_empty() {
                    self.bpe_piece(text, out);
                    return;
                }
                let mut pieces: Vec<&str> = self.regex_split(&self.pretok[0], text);
                for re in &self.pretok[1..] {
                    let mut next: Vec<&str> = Vec::with_capacity(pieces.len());
                    for piece in pieces {
                        next.extend(self.regex_split(re, piece));
                    }
                    pieces = next;
                }
                for piece in pieces {
                    self.bpe_piece(piece, out);
                }
            }
            ModelKind::SentencePiece => self.spm_segment(text, out),
        }
    }

    /// Split `text` into matched pieces and unmatched gaps, preserving order.
    fn regex_split<'a>(&self, re: &Regex, text: &'a str) -> Vec<&'a str> {
        let mut pieces = Vec::new();
        let mut last = 0usize;
        for m in re.find_iter(text) {
            let Ok(m) = m else { break };
            if m.start() > last {
                pieces.push(&text[last..m.start()]);
            }
            if m.end() > m.start() {
                pieces.push(&text[m.start()..m.end()]);
            }
            last = m.end();
        }
        if last < text.len() {
            pieces.push(&text[last..]);
        }
        pieces
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let mut syms: Vec<String> = piece
            .bytes()
            .map(|b| self.byte_encoder[b as usize].to_string())
            .collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&syms[i])
                    .and_then(|right| right.get(syms[i + 1].as_str()))
                {
                    if best.is_none_or(|(br, _)| rank < br) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, idx)) = best else { break };
            let a = syms[idx].clone();
            let b = syms[idx + 1].clone();
            let mut merged = Vec::with_capacity(syms.len());
            let mut i = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                    merged.push(format!("{a}{b}"));
                    i += 2;
                } else {
                    merged.push(syms[i].clone());
                    i += 1;
                }
            }
            syms = merged;
        }
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            } else if let Some(u) = self.unk_id {
                out.push(u);
            }
        }
    }

    fn spm_segment(&self, text: &str, out: &mut Vec<u32>) {
        // Normalise spaces to ▁ and add SentencePiece's dummy prefix.
        let mut syms: Vec<String> = Vec::with_capacity(text.len() + 1);
        if self.add_space_prefix {
            syms.push("\u{2581}".to_string());
        }
        for ch in text.chars() {
            if ch == ' ' {
                syms.push("\u{2581}".to_string());
            } else {
                syms.push(ch.to_string());
            }
        }
        // Greedy score-ordered BPE merges over the whole segment.
        loop {
            let mut best: Option<(f32, usize, usize)> = None; // (score, idx, vocab_id)
            for i in 0..syms.len().saturating_sub(1) {
                let mut joined = String::with_capacity(syms[i].len() + syms[i + 1].len());
                joined.push_str(&syms[i]);
                joined.push_str(&syms[i + 1]);
                if let Some(&id) = self.merge_ids.get(&joined) {
                    let score = self.scores[id as usize];
                    if best.is_none_or(|(bs, _, _)| score > bs) {
                        best = Some((score, i, id as usize));
                    }
                }
            }
            let Some((_, idx, _)) = best else { break };
            // Merge every non-overlapping occurrence of the winning pair.
            let mut joined = String::with_capacity(syms[idx].len() + syms[idx + 1].len());
            joined.push_str(&syms[idx]);
            joined.push_str(&syms[idx + 1]);
            let mut merged = Vec::with_capacity(syms.len());
            let mut i = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == syms[idx] && syms[i + 1] == syms[idx + 1] {
                    // Only merge if this pair is also in the vocabulary with the same score
                    // (it always is: joined string == same concatenation).
                    merged.push(joined.clone());
                    i += 2;
                } else {
                    merged.push(syms[i].clone());
                    i += 1;
                }
            }
            syms = merged;
        }
        for s in syms {
            if let Some(&id) = self.merge_ids.get(&s) {
                out.push(id);
                continue;
            }
            // Byte fallback for symbols missing from the vocabulary.
            let mut emitted = true;
            for b in s.bytes() {
                if let Some(id) = self.byte_token_ids[b as usize] {
                    out.push(id);
                } else {
                    emitted = false;
                    break;
                }
            }
            if !emitted {
                if let Some(u) = self.unk_id {
                    out.push(u);
                }
            }
        }
    }

    fn token_piece_bytes(&self, id: u32, first_non_special: bool) -> Vec<u8> {
        let Some(tok) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        match self.kind {
            ModelKind::Bpe => {
                let mut out = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = self.byte_decoder.get(&ch) {
                        out.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                out
            }
            ModelKind::SentencePiece => {
                if let Some(b) = parse_byte_token(tok) {
                    return vec![b];
                }
                let mut out = Vec::with_capacity(tok.len());
                let mut strip_leading = first_non_special && self.add_space_prefix;
                for ch in tok.chars() {
                    if ch == '\u{2581}' {
                        if strip_leading {
                            strip_leading = false;
                            continue;
                        }
                        out.push(b' ');
                    } else {
                        strip_leading = false;
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                out
            }
        }
    }

    /// Decode token IDs to bytes exactly as the model's tokenizer defines them.
    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let mut first = true;
        for &id in ids {
            if self.is_special(id) {
                if skip_special {
                    continue;
                }
                if let Some(t) = self.tokens.get(id as usize) {
                    out.extend_from_slice(t.as_bytes());
                }
                continue;
            }
            out.extend_from_slice(&self.token_piece_bytes(id, first));
            first = false;
        }
        out
    }

    /// Decode token IDs to a UTF-8 string (invalid sequences replaced).
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_special)).into_owned()
    }

    /// Create a stateful incremental decoder for streaming output.
    pub fn stream_decoder(&self) -> StreamDecoder<'_> {
        StreamDecoder {
            tok: self,
            first: true,
            pending: Vec::new(),
        }
    }
}

/// Incremental detokenizer that handles multi-byte UTF-8 split across tokens.
pub struct StreamDecoder<'a> {
    tok: &'a Tokenizer,
    first: bool,
    pending: Vec<u8>,
}

impl<'a> StreamDecoder<'a> {
    /// Feed one token, returning newly completed text (may be empty).
    ///
    /// Special tokens are emitted as their literal vocabulary text: control
    /// markers such as `...` are needed by the engine's reasoning parser,
    /// while stop tokens (EOS/`<|im_end|>`) are intercepted before decoding.
    pub fn push(&mut self, id: u32) -> String {
        if self.tok.is_special(id) {
            let text = self.tok.token(id).unwrap_or("").to_string();
            if text.is_empty() {
                return String::new();
            }
            let mut out = self.flush_pending();
            out.push_str(&text);
            return out;
        }
        let bytes = self.tok.token_piece_bytes(id, self.first);
        self.first = false;
        self.pending.extend_from_slice(&bytes);
        self.drain_valid()
    }

    fn flush_pending(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }

    /// Flush any remaining bytes (lossy) at the end of generation.
    pub fn finish(&mut self) -> String {
        self.flush_pending()
    }

    fn drain_valid(&mut self) -> String {
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                    self.pending.drain(..valid);
                    out
                } else if e.error_len().is_some() {
                    // Truly invalid byte: emit replacement and drop one invalid sequence.
                    let bad = e.error_len().unwrap();
                    let out = String::from_utf8_lossy(&self.pending[..bad]).into_owned();
                    self.pending.drain(..bad);
                    out
                } else {
                    // Incomplete trailing sequence: wait for more bytes.
                    String::new()
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use loki_gguf::{GgufBuilder, Value};

    fn str_array(items: &[&str]) -> Value {
        Value::Array {
            ty: 8,
            values: items.iter().map(|s| Value::String(s.to_string())).collect(),
        }
    }

    /// Build a tiny GPT-2 style byte-level BPE tokenizer covering all 256 bytes.
    fn tiny_bpe() -> Tokenizer {
        let table = gpt2_byte_to_unicode();
        let mut tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
        let mut scores = vec![0.0f32; tokens.len()];
        let mut types = vec![TOKEN_TYPE_NORMAL as i32; tokens.len()];
        let tok_id =
            |tokens: &Vec<String>, s: &str| tokens.iter().position(|t| t == s).unwrap() as i32;

        // merges: h+e -> he, l+l -> ll, he+ll -> hell, hell+o -> hello
        let h = table[b'h' as usize].to_string();
        let e = table[b'e' as usize].to_string();
        let l = table[b'l' as usize].to_string();
        let o = table[b'o' as usize].to_string();
        let merges = vec![
            format!("{h} {e}"),
            format!("{l} {l}"),
            format!("{h}{e} {l}{l}"),
            format!("{h}{e}{l}{l} {o}"),
        ];
        for m in &merges {
            let joined: String = m.split(' ').collect();
            tokens.push(joined);
            scores.push(-(tokens.len() as f32));
            types.push(TOKEN_TYPE_NORMAL as i32);
        }
        let hello_id = tok_id(&tokens, &format!("{h}{e}{l}{l}{o}"));
        // special token
        tokens.push("<|im_end|>".to_string());
        scores.push(0.0);
        types.push(TOKEN_TYPE_CONTROL as i32);
        let im_end = (tokens.len() - 1) as i32;
        let _ = hello_id;

        let mut b = GgufBuilder::new();
        b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
        b.add_metadata("tokenizer.ggml.pre", Value::String("qwen2".into()));
        b.add_metadata(
            "tokenizer.ggml.tokens",
            str_array(&tokens.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
        );
        b.add_metadata(
            "tokenizer.ggml.scores",
            Value::Array {
                ty: 6,
                values: scores.into_iter().map(Value::F32).collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            Value::Array {
                ty: 5,
                values: types.into_iter().map(Value::I32).collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.merges",
            str_array(&merges.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
        );
        b.add_metadata("tokenizer.ggml.bos_token_id", Value::U32(0));
        b.add_metadata("tokenizer.ggml.eos_token_id", Value::U32(im_end as u32));
        let bytes = b.build().unwrap();
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        Tokenizer::from_gguf(&gguf).unwrap()
    }

    #[test]
    fn bpe_encode_decode_roundtrip() {
        let tok = tiny_bpe();
        let ids = tok.encode("hello");
        // "hello" should merge into a single token.
        assert_eq!(ids.len(), 1);
        assert_eq!(tok.token(ids[0]), Some("hello"));
        assert_eq!(tok.decode(&ids, true), "hello");

        // Mixed text with characters that don't merge.
        let text = "hello wörld!";
        let ids = tok.encode(text);
        assert_eq!(tok.decode(&ids, true), text);
        assert!(!ids.is_empty());
    }

    fn tiny_minimax_bpe(nfc: bool) -> Tokenizer {
        let table = gpt2_byte_to_unicode();
        let mut tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
        let mut types = vec![TOKEN_TYPE_NORMAL as i32; tokens.len()];
        let merges = Vec::<String>::new();
        // Byte-level specials used by the MiniMax template.
        for special in ["]<]minimax[>[", "<mm:think>", "</mm:think>", "]~b]", "[e~["] {
            tokens.push(special.to_string());
            types.push(TOKEN_TYPE_CONTROL as i32);
        }
        let mut b = GgufBuilder::new();
        b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
        b.add_metadata("tokenizer.ggml.pre", Value::String("minimax-m2".into()));
        b.add_metadata(
            "tokenizer.ggml.tokens",
            str_array(&tokens.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            Value::Array {
                ty: 5,
                values: types.into_iter().map(Value::I32).collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.merges",
            str_array(&merges.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
        );
        b.add_metadata("tokenizer.ggml.normalizer.nfc", Value::Bool(nfc));
        b.add_metadata("tokenizer.ggml.bos_token_id", Value::U32(0));
        b.add_metadata(
            "tokenizer.ggml.eos_token_id",
            Value::U32((tokens.len() - 1) as u32),
        );
        let bytes = b.build().unwrap();
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        Tokenizer::from_gguf(&gguf).unwrap()
    }

    #[test]
    fn minimax_m2_pre_nfc_and_specials() {
        let tok = tiny_minimax_bpe(true);
        assert_eq!(tok.pre_type(), "minimax-m2");
        // NFC folds "e" + combining acute into the precomposed "é" (2 UTF-8
        // bytes instead of 3), so both spellings encode identically.
        let composed = tok.encode("caf\u{00e9}");
        let decomposed = tok.encode("cafe\u{0301}");
        assert_eq!(composed, decomposed);
        assert_eq!(tok.decode(&composed, true), "caf\u{00e9}");
        // Without NFC the combining mark stays a separate byte sequence.
        let plain = tiny_minimax_bpe(false);
        assert_ne!(plain.encode("caf\u{00e9}"), plain.encode("cafe\u{0301}"));
        // Specials are matched literally before pre-tokenization, including
        // the namespace token and the MiniMax think markers.
        let ids = tok.encode("]~b]user\n]<]minimax[>[<tool_call><mm:think>hi</mm:think>[e~[");
        let ns = tok.special_token_id("]<]minimax[>[").unwrap();
        let think = tok.special_token_id("<mm:think>").unwrap();
        let think_end = tok.special_token_id("</mm:think>").unwrap();
        let bos = tok.special_token_id("]~b]").unwrap();
        let eos = tok.special_token_id("[e~[").unwrap();
        assert_eq!(ids[0], bos);
        assert!(ids.contains(&ns));
        assert!(ids.contains(&think));
        assert!(ids.contains(&think_end));
        assert_eq!(*ids.last().unwrap(), eos);
        assert_eq!(
            tok.decode(&[think, think_end], false),
            "<mm:think></mm:think>"
        );
        // Raw prompts start with BOS although the metadata does not mention it.
        assert_eq!(tok.encode_raw("a")[0], tok.bos_token_id().unwrap());
        assert_eq!(tok.encode_raw("a")[1..], tok.encode("a"));
    }

    #[test]
    fn bpe_special_tokens() {
        let tok = tiny_bpe();
        let ids = tok.encode("hello<|im_end|>hello");
        assert_eq!(ids.len(), 3);
        assert_eq!(ids[1], tok.special_token_id("<|im_end|>").unwrap());
        assert_eq!(tok.decode(&ids, true), "hellohello");
        assert_eq!(tok.decode(&ids, false), "hello<|im_end|>hello");
        // encode_ordinary must not treat it as a special token
        let ord = tok.encode_ordinary("<|im_end|>");
        assert!(!ord.contains(&ids[1]));
    }

    #[test]
    fn qwen4_pre_tokenizer_groups_combining_marks() {
        // Two merges chain the ASCII letter onto the two UTF-8 bytes of a
        // combining acute accent. Only the qwen4 pre-tokenizer keeps the mark
        // in the same pre-token as the letter, so only there the chain applies.
        let table = gpt2_byte_to_unicode();
        let cc = table[0xCC].to_string();
        let c81 = table[0x81].to_string();
        let sym_a = table[b'a' as usize].to_string();
        let joined1 = format!("{sym_a}{cc}");
        let joined2 = format!("{joined1}{c81}");
        let merges = [format!("{sym_a} {cc}"), format!("{joined1} {c81}")];
        let build = |pre: &str| -> Tokenizer {
            let mut tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
            let mut types = vec![TOKEN_TYPE_NORMAL as i32; tokens.len()];
            tokens.push(joined1.clone());
            types.push(TOKEN_TYPE_NORMAL as i32);
            tokens.push(joined2.clone());
            types.push(TOKEN_TYPE_NORMAL as i32);
            let mut b = GgufBuilder::new();
            b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
            b.add_metadata("tokenizer.ggml.pre", Value::String(pre.into()));
            b.add_metadata(
                "tokenizer.ggml.tokens",
                str_array(&tokens.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
            );
            b.add_metadata(
                "tokenizer.ggml.token_type",
                Value::Array {
                    ty: 5,
                    values: types.into_iter().map(Value::I32).collect(),
                },
            );
            b.add_metadata(
                "tokenizer.ggml.merges",
                str_array(&merges.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
            );
            let bytes = b.build().unwrap();
            let gguf = GgufFile::from_bytes(bytes).unwrap();
            Tokenizer::from_gguf(&gguf).unwrap()
        };
        let text = format!("{sym_a}\u{301}");
        let qwen4 = build("qwen4");
        let ids = qwen4.encode(&text);
        assert_eq!(ids.len(), 1);
        assert_eq!(qwen4.token(ids[0]), Some(joined2.as_str()));
        assert_eq!(qwen4.decode(&ids, true), text);
        let qwen2 = build("qwen2");
        assert_eq!(qwen2.encode(&text).len(), 3);
    }

    #[test]
    fn glm4_pre_tokenizer_digit_groups_combining_marks_and_specials() {
        // Digit grouping: merges chain a whole three-digit pre-token (`123`)
        // and leave the trailing digit separate, unlike the single-digit
        // qwen2/qwen4 pre-tokenizer.
        let table = gpt2_byte_to_unicode();
        let d1 = table[b'1' as usize].to_string();
        let d2 = table[b'2' as usize].to_string();
        let d3 = table[b'3' as usize].to_string();
        let d4 = table[b'4' as usize].to_string();
        let cc = table[0xCC].to_string();
        let c81 = table[0x81].to_string();
        let sym_a = table[b'a' as usize].to_string();
        let joined12 = format!("{d1}{d2}");
        let joined123 = format!("{joined12}{d3}");
        let joined_a_cc = format!("{sym_a}{cc}");
        let joined_a_cc_c81 = format!("{joined_a_cc}{c81}");
        let merges = [
            format!("{d1} {d2}"),
            format!("{joined12} {d3}"),
            format!("{sym_a} {cc}"),
            format!("{joined_a_cc} {c81}"),
        ];
        let build = |pre: &str| -> Tokenizer {
            let mut tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
            let mut types = vec![TOKEN_TYPE_NORMAL as i32; tokens.len()];
            for extra in [&joined12, &joined123, &joined_a_cc, &joined_a_cc_c81] {
                tokens.push(extra.clone());
                types.push(TOKEN_TYPE_NORMAL as i32);
            }
            for special in ["[gMASK]", "<sop>", "<think"] {
                tokens.push(special.to_string());
                types.push(TOKEN_TYPE_CONTROL as i32);
            }
            let mut b = GgufBuilder::new();
            b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
            b.add_metadata("tokenizer.ggml.pre", Value::String(pre.into()));
            b.add_metadata(
                "tokenizer.ggml.tokens",
                str_array(&tokens.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
            );
            b.add_metadata(
                "tokenizer.ggml.token_type",
                Value::Array {
                    ty: 5,
                    values: types.into_iter().map(Value::I32).collect(),
                },
            );
            b.add_metadata(
                "tokenizer.ggml.merges",
                str_array(&merges.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
            );
            let bytes = b.build().unwrap();
            let gguf = GgufFile::from_bytes(bytes).unwrap();
            Tokenizer::from_gguf(&gguf).unwrap()
        };
        let glm4 = build("glm4");
        assert_eq!(glm4.pre_type(), "glm4");
        let id_123 = tokens_id(&glm4, &joined123);
        let id_4 = tokens_id(&glm4, &d4);
        assert_eq!(glm4.encode_ordinary("1234"), vec![id_123, id_4]);
        // Combining marks are not joined to letters by the glm4 pattern.
        let text = format!("{sym_a}\u{301}");
        assert_eq!(glm4.encode_ordinary(&text).len(), 3);
        // The qwen4 pattern instead keeps the combining mark on the letter.
        let qwen4 = build("qwen4");
        assert_eq!(qwen4.encode_ordinary(&text).len(), 1);
        // Special/template tokens are atomic and map to their control ids.
        let ids = glm4.encode("[gMASK]<sop><think");
        assert!(ids.len() >= 3);
        assert_eq!(ids[0], tokens_id(&glm4, "[gMASK]"));
        assert_eq!(ids[1], tokens_id(&glm4, "<sop>"));
        // `<think` is recognized atomically wherever it starts a match.
        let think_continue = glm4.encode("[gMASK]<think");
        assert_eq!(glm4.token(think_continue[0]), Some("[gMASK]"));
        assert_eq!(glm4.token(think_continue[1]), Some("<think"));
        // The tokenizer's special-token table includes those tokens sorted by
        // descending text length so prefix-overlapping tags stay atomic.
        let specials: Vec<&str> = glm4
            .special_tokens()
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(specials.len(), 3);
        assert_eq!(specials[0], "[gMASK]");
        let ids = glm4.encode("[gMASK]<sop>");
        assert_eq!(ids.len(), 2);
        assert_eq!(glm4.token(ids[0]), Some("[gMASK]"));
        assert_eq!(glm4.token(ids[1]), Some("<sop>"));
    }

    fn tokens_id(tok: &Tokenizer, text: &str) -> u32 {
        tok.token_to_id(text)
            .unwrap_or_else(|| panic!("missing token {text:?}"))
    }

    #[test]
    fn add_eos_token_id_is_deduplicated_and_range_checked() {
        let mut tok = tiny_bpe();
        let before = tok.eos_token_ids().to_vec();
        let new_id = tok.vocab_size() as u32 - 2;
        tok.add_eos_token_id(new_id);
        assert_eq!(tok.eos_token_ids(), &[before[0], new_id][..]);
        tok.add_eos_token_id(new_id);
        assert_eq!(tok.eos_token_ids().len(), before.len() + 1);
        tok.add_eos_token_id(u32::MAX);
        assert_eq!(tok.eos_token_ids().len(), before.len() + 1);
    }

    #[test]
    fn streaming_decoder_handles_split_utf8() {
        let tok = tiny_bpe();
        // "é" is 0xC3 0xA9: two separate byte tokens with no merge between them.
        let ids = tok.encode_ordinary("é");
        assert_eq!(ids.len(), 2);
        let mut sd = tok.stream_decoder();
        let first = sd.push(ids[0]);
        assert_eq!(first, "");
        let second = sd.push(ids[1]);
        assert_eq!(second, "é");
        assert_eq!(sd.finish(), "");
    }

    #[test]
    fn streaming_decoder_emits_special_token_text() {
        let tok = tiny_bpe();
        let id = tok.special_token_id("<|im_end|>").unwrap();
        let mut sd = tok.stream_decoder();
        assert_eq!(sd.push(id), "<|im_end|>");
        // A pending split code point is flushed before the special token text.
        let ids = tok.encode_ordinary("é");
        let mut sd = tok.stream_decoder();
        assert_eq!(sd.push(ids[0]), "");
        assert_eq!(sd.push(id), "\u{fffd}<|im_end|>");
        assert_eq!(sd.finish(), "");
    }

    fn tiny_spm() -> Tokenizer {
        // SentencePiece-style vocab: chars, ▁ prefixes, merges by score.
        let tokens = vec![
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}",
            "H",
            "e",
            "l",
            "o",
            "\u{2581}H",
            "\u{2581}He",
            "\u{2581}Hel",
            "\u{2581}Hell",
            "\u{2581}Hello",
            "\u{2581}w",
            "\u{2581}wo",
            "\u{2581}wor",
            "\u{2581}worl",
            "\u{2581}world",
            "<0x21>",
            "r",
            "d",
            "w",
        ];
        let scores: Vec<f32> = match tokens.len() {
            0 => vec![],
            n => (0..n).map(|i| -(i as f32) * 0.1 - 1.0).collect(),
        };
        let mut types = vec![TOKEN_TYPE_NORMAL as i32; tokens.len()];
        types[0] = TOKEN_TYPE_UNKNOWN as i32;
        types[1] = TOKEN_TYPE_CONTROL as i32;
        types[2] = TOKEN_TYPE_CONTROL as i32;
        types[18] = TOKEN_TYPE_BYTE as i32;
        let mut b = GgufBuilder::new();
        b.add_metadata("tokenizer.ggml.model", Value::String("llama".into()));
        b.add_metadata("tokenizer.ggml.tokens", str_array(&tokens));
        b.add_metadata(
            "tokenizer.ggml.scores",
            Value::Array {
                ty: 6,
                values: scores.into_iter().map(Value::F32).collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            Value::Array {
                ty: 5,
                values: types.into_iter().map(Value::I32).collect(),
            },
        );
        b.add_metadata("tokenizer.ggml.bos_token_id", Value::U32(1));
        b.add_metadata("tokenizer.ggml.eos_token_id", Value::U32(2));
        b.add_metadata("tokenizer.ggml.unknown_token_id", Value::U32(0));
        b.add_metadata("tokenizer.ggml.add_bos_token", Value::Bool(true));
        let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
        Tokenizer::from_gguf(&gguf).unwrap()
    }

    #[test]
    fn spm_merges_and_decodes() {
        let tok = tiny_spm();
        // "▁Hello" merges into a single token (score -1.2 beats intermediate merges).
        let ids = tok.encode("Hello");
        assert_eq!(ids, vec![12]);
        assert_eq!(tok.decode(&ids, true), "Hello");
        // Two words: "▁Hello" + "▁world"
        let ids = tok.encode("Hello world");
        assert_eq!(ids, vec![12, 17]);
        assert_eq!(tok.decode(&ids, true), "Hello world");
        // Byte fallback: '!' has no normal token, only <0x21>.
        let ids = tok.encode("Hello!");
        assert!(ids.contains(&18));
        assert_eq!(tok.decode(&ids, true), "Hello!");
        // Raw encoding adds BOS per metadata flags.
        let raw = tok.encode_raw("Hello");
        assert_eq!(raw, vec![1, 12]);
    }

    #[test]
    fn token_bytes_cache_matches_decode() {
        let tok = tiny_bpe();
        let text = "hello w\u{f6}rld! \u{e9}";
        let ids = tok.encode_ordinary(text);
        let mut bytes = Vec::new();
        for &id in &ids {
            bytes.extend_from_slice(tok.token_bytes(id, false));
        }
        assert_eq!(bytes, tok.decode_bytes(&ids, true));
        assert_eq!(String::from_utf8(bytes).unwrap(), text);
        assert_eq!(tok.token_bytes(99999, false), b"");

        let special = tok.special_token_id("<|im_end|>").unwrap();
        assert_eq!(tok.token_bytes(special, false), b"<|im_end|>");
        // The two-byte UTF-8 sequence for "é" can be emitted as two byte tokens;
        // each token's cached raw bytes are the individual byte.
        let table = gpt2_byte_to_unicode();
        let c3 = tok.token_to_id(&table[0xC3].to_string()).unwrap();
        let a9 = tok.token_to_id(&table[0xA9].to_string()).unwrap();
        assert_eq!(tok.token_bytes(c3, false), &[0xC3]);
        assert_eq!(tok.token_bytes(a9, false), &[0xA9]);
    }

    /// Hugging Face `Split(Isolated)` semantics: every regex match and every
    /// non-empty gap between matches becomes its own piece.
    fn deepseek_split_pieces(pattern: &Regex, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut last = 0usize;
        for m in pattern.find_iter(text) {
            let Ok(m) = m else { break };
            if m.start() > last {
                out.push(text[last..m.start()].to_string());
            }
            if m.end() > m.start() {
                out.push(m.as_str().to_string());
            }
            last = m.end();
        }
        if last < text.len() {
            out.push(text[last..].to_string());
        }
        out
    }

    #[test]
    fn deepseek_v41_three_regex_split_sequence() {
        let digits = Regex::new(DEEPSEEK_V41_DIGITS_PATTERN).unwrap();
        let cjk = Regex::new(DEEPSEEK_V41_CJK_PATTERN).unwrap();
        let main = Regex::new(DEEPSEEK_V41_MAIN_PATTERN).unwrap();
        let text = "Hello, world! 12345 中文";
        let first = deepseek_split_pieces(&digits, text);
        // Digits are isolated in runs of at most three.
        assert_eq!(first, vec!["Hello, world! ", "123", "45", " 中文"]);
        let mut second = Vec::new();
        for piece in &first {
            second.extend(deepseek_split_pieces(&cjk, piece));
        }
        assert!(second.contains(&"中文".to_string()));
        assert!(second.contains(&" ".to_string()));
        let mut third = Vec::new();
        for piece in &second {
            third.extend(deepseek_split_pieces(&main, piece));
        }
        assert_eq!(
            third,
            vec!["Hello", ",", " world", "!", " ", "123", "45", " ", "中文"]
        );

        // CJK runs are kept together; digits inside CJK text split off.
        let cjk_pieces = deepseek_split_pieces(&cjk, "ab中文日本cd");
        assert_eq!(cjk_pieces, vec!["ab", "中文日本", "cd"]);

        // The general class handles whitespace runs and punctuation runs.
        let main_pieces = deepseek_split_pieces(&main, "  hello\n\nworld!!  ");
        assert_eq!(
            main_pieces,
            vec![" ", " hello", "\n\n", "world", "!!", "  "]
        );
        // Every original byte appears in the pieces in order.
        for (pattern, source) in [
            (&digits, text),
            (&cjk, "ab中文日本cd 123"),
            (&main, "  hello\n\nworld!!  "),
        ] {
            let pieces = deepseek_split_pieces(pattern, source);
            assert_eq!(pieces.concat(), source);
        }
    }

    #[test]
    fn deepseek_v41_pre_type_roundtrips_and_parses_added_tokens() {
        // Build a byte-complete tokenizer whose pre_type selects the DeepSeek
        // sequence, plus one USER_DEFINED added token.
        let table = gpt2_byte_to_unicode();
        let mut tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
        let mut types = vec![TOKEN_TYPE_NORMAL as i32; tokens.len()];
        // The tool-call marker does not start with ASCII punctuation.
        for added in ["<｜User｜>", "｜DSML｜"] {
            tokens.push(added.to_string());
            types.push(TOKEN_TYPE_USER_DEFINED as i32);
        }
        let mut b = GgufBuilder::new();
        b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
        b.add_metadata("tokenizer.ggml.pre", Value::String("deepseek-v41".into()));
        b.add_metadata(
            "tokenizer.ggml.tokens",
            str_array(&tokens.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            Value::Array {
                ty: 5,
                values: types.into_iter().map(Value::I32).collect(),
            },
        );
        b.add_metadata("tokenizer.ggml.merges", str_array(&[]));
        let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        assert_eq!(tok.pre_type(), "deepseek-v41");
        assert_eq!(tok.encode("12345 中文"), tok.encode_ordinary("12345 中文"));
        let ids = tok.encode("ab<｜User｜>cd");
        assert_eq!(ids.len(), 5);
        assert_eq!(ids[2], 256);
        let decoded = tok.decode(&ids, true);
        assert_eq!(decoded, "abcd");
        assert_eq!(tok.decode(&ids, false), "ab<｜User｜>cd");
        let marker = tok.encode("<｜DSML｜ calls>");
        assert_eq!(marker[1], 257);
        assert_eq!(marker.len(), 9);
        for text in ["Hello, world! 12345 中文", "  hello\n\nworld!!  ", "é 12"] {
            let ids = tok.encode_ordinary(text);
            assert_eq!(tok.decode(&ids, true), text);
        }
    }

    #[test]
    fn token_bytes_first_flag_matches_stream_decoder() {
        let tok = tiny_spm();
        let id = tok.token_to_id("\u{2581}H").unwrap();
        assert_eq!(tok.token_bytes(id, true), b"H");
        assert_eq!(tok.token_bytes(id, false), b" H");
        let mut decoder = tok.stream_decoder();
        assert_eq!(decoder.push(id), "H");
        // On a subsequent non-special token the leading ▁ becomes a space.
        let tok_sub = tok.token_to_id("\u{2581}H").unwrap();
        assert_eq!(tok.token_bytes(tok_sub, false), b" H");
    }
}
