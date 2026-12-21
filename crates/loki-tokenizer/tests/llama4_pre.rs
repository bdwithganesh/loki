//! Golden tests for the `llama4` (GPT-4o / o200k) pre-tokenizer and BOS dedup.
//!
//! The tiny vocabulary and expected ids were generated offline with Python
//! `tokenizers` using the same regex and byte-level BPE; the fixture is
//! committed (small JSON) so the test needs no Python runtime.

use loki_gguf::{GgufBuilder, GgufFile, Value};
use loki_tokenizer::Tokenizer;

const FIXTURE: &str = include_str!("fixtures/llama4_tiny.json");

fn string_array(items: &[String]) -> Value {
    Value::Array {
        ty: 8,
        values: items.iter().map(|s| Value::String(s.clone())).collect(),
    }
}

fn tokenizer_with_pre(fixture: &serde_json::Value, pre: &str) -> Tokenizer {
    let tokens: Vec<String> = fixture["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let token_types: Vec<i32> = fixture["token_types"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let merges: Vec<String> = fixture["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let mut b = GgufBuilder::new();
    b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
    b.add_metadata("tokenizer.ggml.pre", Value::String(pre.into()));
    b.add_metadata("tokenizer.ggml.tokens", string_array(&tokens));
    b.add_metadata(
        "tokenizer.ggml.token_type",
        Value::Array {
            ty: 5,
            values: token_types.into_iter().map(Value::I32).collect(),
        },
    );
    b.add_metadata("tokenizer.ggml.merges", string_array(&merges));
    let id = |key: &str| fixture[key].as_u64().unwrap() as u32;
    b.add_metadata("tokenizer.ggml.bos_token_id", Value::U32(id("bos_id")));
    b.add_metadata("tokenizer.ggml.eos_token_id", Value::U32(id("eos_id")));
    b.add_metadata("tokenizer.ggml.padding_token_id", Value::U32(id("pad_id")));
    b.add_metadata("tokenizer.ggml.add_bos_token", Value::Bool(true));
    let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
    Tokenizer::from_gguf(&gguf).unwrap()
}

#[test]
fn llama4_pretokenizer_goldens_match_python_tokenizers() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    let tok = tokenizer_with_pre(&fixture, "llama4");
    assert_eq!(tok.pre_type(), "llama4");
    assert_eq!(tok.kind(), loki_tokenizer::ModelKind::Bpe);
    assert_eq!(
        tok.vocab_size(),
        fixture["tokens"].as_array().unwrap().len()
    );
    for key in [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|eom|>",
        "<|eot|>",
        "<|start|>",
        "<|message|>",
    ] {
        let expected = fixture["special_ids"][key].as_u64().unwrap() as u32;
        assert_eq!(tok.special_token_id(key), Some(expected), "{key}");
    }

    let cases = fixture["goldens"].as_array().unwrap();
    assert!(cases.len() >= 10);
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let expected: Vec<u32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ids = tok.encode(text);
        assert_eq!(ids, expected, "encode mismatch for {text:?}");
        let decoded = tok.decode(&ids, false);
        assert_eq!(
            decoded,
            case["decoded"].as_str().unwrap(),
            "decode mismatch for {text:?}"
        );
    }

    // The pre-tokenizer aliases route to the same llama4 regex.
    for pre in ["gpt-4o", "kanana2", "talkie"] {
        let alias = tokenizer_with_pre(&fixture, pre);
        for case in cases {
            let text = case["text"].as_str().unwrap();
            let expected: Vec<u32> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(alias.encode(text), expected, "alias {pre} on {text:?}");
        }
    }

    // llama3 is still routed to the llama3 regex: it must differ from llama4 on
    // at least one golden with case transitions / non-ASCII letters.
    let llama3 = tokenizer_with_pre(&fixture, "llama3");
    assert!(
        cases.iter().any(|case| {
            let text = case["text"].as_str().unwrap();
            let expected: Vec<u32> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            llama3.encode(text) != expected
        }),
        "llama3 and llama4 patterns unexpectedly produced identical ids for every golden"
    );
}

#[test]
fn bos_is_not_duplicated_when_text_starts_with_bos_token() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    let tok = tokenizer_with_pre(&fixture, "llama4");
    let bos = fixture["bos_id"].as_u64().unwrap() as u32;
    let hello: Vec<u32> = tok.encode("Hello world!");
    assert!(!hello.is_empty());

    // Raw encoding without a leading special BOS adds exactly one BOS.
    let mut expected = vec![bos];
    expected.extend_from_slice(&hello);
    assert_eq!(tok.encode_raw("Hello world!"), expected);

    // Raw encoding of text already starting with the BOS literal keeps one BOS.
    let with_bos = format!("<|begin_of_text|>Hello world!");
    assert_eq!(tok.encode_raw(&with_bos), expected);

    // Regular encode never adds BOS automatically.
    assert_eq!(tok.encode(&with_bos), expected);

    // add_bos=false paths are unchanged.
    assert_eq!(
        tok.encode_with_flags(&with_bos, true, false, false),
        expected
    );
    // Ordinary encoding treats the literal as text (not as the BOS special).
    let ordinary = tok.encode_ordinary("<|begin_of_text|>");
    assert!(!ordinary.contains(&bos));
    assert!(!ordinary.is_empty());
}

#[test]
fn bos_dedup_requires_bos_id_to_be_a_special_token() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    let tokens: Vec<String> = fixture["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let bos = fixture["bos_id"].as_u64().unwrap() as u32;
    let merges: Vec<String> = fixture["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let mut token_types: Vec<i32> = fixture["token_types"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    // Odd checkpoint: BOS id exists in the vocabulary but is marked as a byte
    // token (not control/user-defined/unknown), so it is not in `specials`.
    token_types[bos as usize] = loki_tokenizer::TOKEN_TYPE_BYTE as i32;
    let mut b = GgufBuilder::new();
    b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
    b.add_metadata("tokenizer.ggml.pre", Value::String("llama4".into()));
    b.add_metadata("tokenizer.ggml.tokens", string_array(&tokens));
    b.add_metadata(
        "tokenizer.ggml.token_type",
        Value::Array {
            ty: 5,
            values: token_types.into_iter().map(Value::I32).collect(),
        },
    );
    b.add_metadata("tokenizer.ggml.merges", string_array(&merges));
    b.add_metadata("tokenizer.ggml.bos_token_id", Value::U32(bos));
    b.add_metadata(
        "tokenizer.ggml.eos_token_id",
        Value::U32(fixture["eos_id"].as_u64().unwrap() as u32),
    );
    b.add_metadata(
        "tokenizer.ggml.padding_token_id",
        Value::U32(fixture["pad_id"].as_u64().unwrap() as u32),
    );
    b.add_metadata("tokenizer.ggml.add_bos_token", Value::Bool(true));
    let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();

    let text = "<|begin_of_text|>Hello world!";
    let body = tok.encode_with_flags(text, true, false, false);
    let mut expected = vec![bos];
    expected.extend_from_slice(&body);
    let raw = tok.encode_raw(text);
    assert_eq!(raw[0], bos, "automatic BOS must still be prepended");
    assert_eq!(raw, expected);
}
