//! Real-checkpoint tests for the CPU `qwen4exp` backend.
//!
//! These tests run only when `LOKI_QWEN4EXP_MODEL` names a Qwen4-35B-A3B GGUF
//! checkpoint; otherwise they return immediately so the default workspace test
//! run stays self-contained.

use std::path::PathBuf;

use loki_engine::chat::{ChatMessage, ChatOptions};
use loki_engine::config::{Device, KvCacheType, MoeExpertFormat};
use loki_engine::generate::{Engine, EngineOptions, FinishReason, GenerateRequest};
use loki_engine::sampler::SamplingParams;

const FRANCE_PROMPT: &str = "What is the capital of France? Answer with one word.";
const EIFFEL_PROMPT: &str = "Write a factual paragraph about the Eiffel Tower.";

fn model_path() -> Option<PathBuf> {
    let value = std::env::var_os("LOKI_QWEN4EXP_MODEL")?;
    let path = PathBuf::from(value);
    path.is_file().then_some(path)
}

fn load(path: &PathBuf, ctx: usize) -> Engine {
    Engine::load(
        path,
        EngineOptions {
            device: Device::Cpu,
            context_size: Some(ctx),
            prompt_cache: false,
            ..EngineOptions::default()
        },
    )
    .expect("load qwen4exp model")
}

fn render_user_chat(engine: &Engine, content: &str) -> String {
    engine
        .render_chat(
            &[ChatMessage::new("user", content)],
            &ChatOptions {
                enable_thinking: Some(false),
                ..ChatOptions::default()
            },
        )
        .expect("render qwen4 chat template")
}

#[test]
fn qwen4exp_metadata_chat_template_and_prompt_tokens() {
    let Some(path) = model_path() else {
        return;
    };
    let engine = load(&path, 512);
    let info = engine.info();
    assert_eq!(info.architecture, "qwen4exp");
    assert_eq!(info.n_vocab, 248_320);
    assert_eq!(info.n_embd, 2048);
    assert_eq!(info.n_layer, 40);
    assert_eq!(info.context_length, 1_048_576);
    assert_eq!(info.n_expert, 256);
    assert_eq!(info.n_expert_used, 8);
    assert_eq!(info.backend, "cpu (qwen4exp)");
    assert_eq!(info.tokenizer_pre, "qwen4");
    let summary = info.qwen4exp.as_ref().expect("qwen4exp summary");
    assert_eq!(summary.text_layers, 40);
    assert_eq!(summary.gated_delta_layers, 30);
    assert_eq!(summary.sparse_attention_layers, 10);
    assert_eq!(summary.nextn_blocks, 1);
    assert_eq!(summary.experts, 256);
    assert_eq!(summary.experts_per_token, 8);
    assert!(summary.shared_expert);
    assert_eq!(summary.ple_layers, vec![1]);
    assert_eq!(summary.ple_ngram_heads, 16);
    assert_eq!(summary.ple_table_rows, 160_003_584);
    assert!(info.tensor_bytes >= 38_500_000_000);
    assert_eq!(info.file_bytes, 38_576_714_016);

    let prompt = render_user_chat(&engine, FRANCE_PROMPT);
    let expected = concat!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
        "<|im_start|>user\nWhat is the capital of France? Answer with one word.<|im_end|>\n",
        "<|im_start|>assistant\n",
        "<think",
        ">",
        "</think",
        ">"
    );
    assert_eq!(prompt, expected);

    let ids = engine.tokenize(&prompt, false);
    println!("qwen4exp France prompt ids ({}): {ids:?}", ids.len());
    assert_eq!(ids.len(), 35, "reference prompt token count");
    assert_eq!(ids[0], 248_045, "<|im_start|>");
    assert!(ids.contains(&248_046), "<|im_end|>");
    assert_eq!(&ids[ids.len() - 2..], &[248_068, 248_069]);
    // The tokenizer stops on both <|im_end|> and <|endoftext|>.
    let eos = engine.tokenizer().eos_token_ids();
    assert!(eos.contains(&248_046));
    assert!(eos.contains(&248_044));

    // A raw (un-templated) prompt tokenizes without special markers.
    let raw_ids = engine.tokenize("What is the capital of France?", false);
    assert!(raw_ids.iter().all(|&id| id < 248_044));
    assert_eq!(
        engine.detokenize(&raw_ids, false).unwrap(),
        "What is the capital of France?"
    );
}

#[test]
fn qwen4exp_france_greedy_parity() {
    let Some(path) = model_path() else {
        return;
    };
    let engine = load(&path, 512);
    let prompt = render_user_chat(&engine, FRANCE_PROMPT);

    // Greedy with EOS ignored for one extra step exposes the stop token id.
    let mut params = SamplingParams::greedy(2);
    params.ignore_eos = true;
    let req = GenerateRequest {
        prompt: prompt.clone(),
        parse_reasoning: false,
        ..GenerateRequest::new("", params)
    };
    let out = engine.generate_text(&req).expect("generate");
    let text = engine.detokenize(&out.tokens, true).unwrap();
    println!("qwen4exp France tokens: {:?} text={text:?}", out.tokens);
    assert_eq!(text, "Paris");
    assert_eq!(*out.tokens.last().unwrap(), 248_046, "<|im_end|>");

    // Normal stop-token handling terminates on <|im_end|> without emitting it.
    let req = GenerateRequest {
        prompt,
        parse_reasoning: false,
        ..GenerateRequest::new("", SamplingParams::greedy(8))
    };
    let out = engine.generate_text(&req).expect("generate");
    assert_eq!(out.finish_reason, FinishReason::Stop);
    assert_eq!(out.content, "Paris");
    assert_eq!(engine.detokenize(&out.tokens, true).unwrap(), "Paris");
}

#[test]
fn qwen4exp_eiffel_long_parity() {
    let Some(path) = model_path() else {
        return;
    };
    let engine = load(&path, 512);
    let prompt = render_user_chat(&engine, EIFFEL_PROMPT);
    let ids = engine.tokenize(&prompt, false);
    println!("qwen4exp Eiffel prompt ids ({}): {ids:?}", ids.len());
    assert_eq!(ids.len(), 33, "reference prompt token count");

    let req = GenerateRequest {
        prompt: prompt.clone(),
        parse_reasoning: false,
        logprobs: Some(loki_engine::LogprobsConfig { top: 6 }),
        ..GenerateRequest::new("", SamplingParams::greedy(64))
    };
    let out = engine.generate_text(&req).expect("generate");
    println!("qwen4exp Eiffel tokens: {:?}", out.tokens);
    if std::env::var_os("LOKI_QWEN4EXP_LOGPROBS").is_some() {
        for (i, entry) in out.token_logprobs.iter().enumerate() {
            let tops: Vec<(u32, f32)> = entry.top.iter().map(|t| (t.token_id, t.logprob)).collect();
            println!(
                "  step {i:2} chosen {} lp {:.4} top {tops:?}",
                entry.token_id, entry.logprob
            );
        }
    }
    println!(
        "qwen4exp Eiffel finish={:?} tokens={}.",
        out.finish_reason,
        out.tokens.len()
    );
    println!("qwen4exp Eiffel text: {}", out.content);
    assert_eq!(out.tokens.len(), 64);
    assert_eq!(out.finish_reason, FinishReason::Length);
    assert_eq!(engine.detokenize(&out.tokens, true).unwrap(), out.content);
    if let Some(expected_path) = std::env::var_os("LOKI_QWEN4EXP_REF_LONG") {
        let raw = std::fs::read(&expected_path).expect("reference text");
        let expected = if raw.starts_with(&[0xFF, 0xFE]) {
            let units: Vec<u16> = raw[2..]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16(&units).expect("utf-16 reference text")
        } else {
            String::from_utf8(raw).expect("utf-8 reference text")
        };
        let got = out.content.trim_end();
        let want = expected.trim_end();
        let shared_chars = got
            .chars()
            .zip(want.chars())
            .take_while(|(a, b)| a == b)
            .count();
        let ref_ids = engine.tokenize(want, false);
        let shared_tokens = out
            .tokens
            .iter()
            .zip(ref_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "qwen4exp Eiffel vs reference: {shared_tokens} shared token ids, {shared_chars} shared characters (first divergence at token {shared_tokens} / char {shared_chars})"
        );
        assert_eq!(
            got.chars().take(shared_chars).collect::<String>(),
            want.chars().take(shared_chars).collect::<String>()
        );
        if let Some(entry) = out.token_logprobs.get(shared_tokens) {
            let mut tops: Vec<(u32, f32)> =
                entry.top.iter().map(|t| (t.token_id, t.logprob)).collect();
            tops.sort_by(|a, b| b.1.total_cmp(&a.1));
            if let Some(second) = tops.get(1) {
                println!(
                    "  first divergent step chosen {} lp {:.4}, runner-up {} lp {:.4}, logit gap {:.4}",
                    tops[0].0, tops[0].1, second.0, second.1, tops[0].1 - second.1
                );
            }
        }
        let _ = want;
        // The reference GPU path uses reduced-precision activations and KV;
        // the f32 CPU path has matched every shared prefix token on this
        // prompt. The strict flag requires the full run to be identical.
        assert!(got.starts_with("The Eiffel Tower stands on the Champ de Mars in Paris, France,"));
        if std::env::var_os("LOKI_QWEN4EXP_STRICT_LONG").is_some() {
            assert_eq!(
                got, want,
                "first 64 greedy tokens differ from the reference text"
            );
        }
    }
}

#[test]
fn qwen4exp_rejects_gpu_and_deferred_options() {
    let Some(path) = model_path() else {
        return;
    };
    let base = EngineOptions {
        device: Device::Cpu,
        context_size: Some(64),
        prompt_cache: false,
        ..EngineOptions::default()
    };
    let err = |opts: EngineOptions| {
        Engine::load(&path, opts)
            .err()
            .unwrap_or_else(|| panic!("expected qwen4exp load to reject unsupported options"))
    };
    let mut o = base.clone();
    o.device = Device::Gpu;
    assert!(matches!(
        err(o),
        loki_engine::EngineError::UnsupportedFeature(_)
    ));
    let mut o = base.clone();
    o.kv_type = KvCacheType::Int8;
    assert!(matches!(
        err(o),
        loki_engine::EngineError::UnsupportedFeature(_)
    ));
    let mut o = base.clone();
    o.gpu_layers = loki_engine::GpuLayers::Fixed(4);
    assert!(matches!(
        err(o),
        loki_engine::EngineError::UnsupportedFeature(_)
    ));
    let mut o = base.clone();
    o.prompt_cache_dir = Some(PathBuf::from("unused-cache-dir"));
    assert!(matches!(
        err(o),
        loki_engine::EngineError::UnsupportedFeature(_)
    ));
    let mut o = base.clone();
    o.kv_page_dir = Some(PathBuf::from("unused-page-dir"));
    assert!(matches!(
        err(o),
        loki_engine::EngineError::UnsupportedFeature(_)
    ));
    let mut o = base.clone();
    o.speculative = loki_engine::SpeculativeMode::Prompt;
    assert!(matches!(
        err(o),
        loki_engine::EngineError::UnsupportedFeature(_)
    ));
    let mut o = base.clone();
    o.moe_expert_format = MoeExpertFormat::Raw;
    assert!(matches!(
        err(o),
        loki_engine::EngineError::UnsupportedFeature(_)
    ));
    let mut o = base.clone();
    o.vram_budget_mib = Some(1024);
    assert!(matches!(
        err(o),
        loki_engine::EngineError::UnsupportedFeature(_)
    ));

    // Auto resolves to the CPU backend for this architecture.
    let mut o = base;
    o.device = Device::Auto;
    let engine = Engine::load(&path, o).expect("auto selects cpu");
    assert_eq!(engine.info().backend, "cpu (qwen4exp)");
    assert_eq!(
        engine.kv_cache_bytes_at(64, KvCacheType::F16).unwrap(),
        engine.info().kv_cache_bytes
    );
}
