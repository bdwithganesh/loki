//! Small synthetic/repeat-heavy speculative-decoding benchmark.
//!
//! Usage:
//!   cargo run --release -p loki-engine --example spec_adapter_bench -- [cycle|model.gguf] [draft_max] [max_tokens] [runs]
//!
//! With no model argument the committed `minimaxm3_tiny.gguf` fixture is used
//! with a repeated in-vocabulary prompt. `cycle` builds a temporary synthetic
//! dense model whose greedy output is a repeat-heavy 5-token cycle (100%
//! prompt-lookup acceptance) to exercise batched row-reuse verification. The
//! benchmark reports median decode times for `--speculative off` and
//! `--speculative prompt` plus acceptance statistics. It is intentionally small
//! (tens of MiB, no multi-GiB allocations) and never asserts a speed threshold.

use std::path::{Path, PathBuf};
use std::time::Instant;

use loki_engine::config::{Device, GpuLayers};
use loki_engine::generate::{Engine, EngineOptions, GenerateRequest};
use loki_engine::sampler::SamplingParams;
use loki_engine::SpeculativeMode;
use loki_gguf::{GgmlType, GgufBuilder, Value};

/// Build a deterministic dense `llama` GGUF whose greedy next-token mapping is
/// the 5-token cycle 1 -> 2 -> 3 -> 4 -> 5 -> 1 (all transformer matrices are
/// zero, embeddings/output rows encode the cycle). This gives a repeat-heavy
/// synthetic prompt with 100% prompt-lookup acceptance while keeping the dense
/// weights large enough (tens of MiB) to show row-reuse batching.
fn write_cycle_model(path: &Path) -> Result<(), String> {
    const N_VOCAB: usize = 16;
    const HIDDEN: usize = 512;
    const N_HEAD: usize = 4;
    const KEY_LEN: usize = HIDDEN / N_HEAD;
    const N_LAYER: usize = 4;
    const FF: usize = 1536;
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("llama".into()));
    b.add_metadata("general.name", Value::String("synthetic-cycle".into()));
    b.add_metadata("llama.embedding_length", Value::U32(HIDDEN as u32));
    b.add_metadata("llama.block_count", Value::U32(N_LAYER as u32));
    b.add_metadata("llama.attention.head_count", Value::U32(N_HEAD as u32));
    b.add_metadata("llama.attention.head_count_kv", Value::U32(N_HEAD as u32));
    b.add_metadata("llama.attention.key_length", Value::U32(KEY_LEN as u32));
    b.add_metadata("llama.attention.value_length", Value::U32(KEY_LEN as u32));
    b.add_metadata("llama.feed_forward_length", Value::U32(FF as u32));
    b.add_metadata("llama.context_length", Value::U32(256));
    b.add_metadata("llama.rope.dimension_count", Value::U32(KEY_LEN as u32));
    b.add_metadata("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5));
    let tokens: Vec<Value> = (0..N_VOCAB)
        .map(|i| Value::String(format!("t{i}")))
        .collect();
    b.add_metadata("tokenizer.ggml.model", Value::String("llama".into()));
    b.add_metadata(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: tokens,
        },
    );
    b.add_metadata("tokenizer.ggml.add_space_prefix", Value::Bool(false));
    b.add_metadata(
        "tokenizer.ggml.scores",
        Value::Array {
            ty: 6,
            values: (0..N_VOCAB).map(|_| Value::F32(0.0)).collect(),
        },
    );
    b.add_metadata(
        "tokenizer.ggml.token_type",
        Value::Array {
            ty: 5,
            values: (0..N_VOCAB).map(|_| Value::I32(1)).collect(),
        },
    );
    let add =
        |b: &mut GgufBuilder, name: &str, dims: &[u64], values: Vec<f32>| -> Result<(), String> {
            b.add_f32_tensor(name, dims, GgmlType::F32, &values)
                .map(|_| ())
                .map_err(|e| format!("tensor {name}: {e}"))
        };
    let mut emb = vec![0.0f32; HIDDEN * N_VOCAB];
    let mut out = vec![0.0f32; HIDDEN * N_VOCAB];
    for t in 1..=5usize {
        let col = t - 1;
        emb[t * HIDDEN + col] = 10.0;
        let next = if t == 5 { 1 } else { t + 1 };
        out[next * HIDDEN + col] = 1.0;
    }
    add(
        &mut b,
        "token_embd.weight",
        &[HIDDEN as u64, N_VOCAB as u64],
        emb,
    )?;
    add(
        &mut b,
        "output.weight",
        &[HIDDEN as u64, N_VOCAB as u64],
        out,
    )?;
    add(
        &mut b,
        "output_norm.weight",
        &[HIDDEN as u64],
        vec![1.0; HIDDEN],
    )?;
    for layer in 0..N_LAYER {
        let p = format!("blk.{layer}.");
        add(
            &mut b,
            &format!("{p}attn_norm.weight"),
            &[HIDDEN as u64],
            vec![1.0; HIDDEN],
        )?;
        add(
            &mut b,
            &format!("{p}ffn_norm.weight"),
            &[HIDDEN as u64],
            vec![1.0; HIDDEN],
        )?;
        add(
            &mut b,
            &format!("{p}attn_q.weight"),
            &[HIDDEN as u64, HIDDEN as u64],
            vec![0.0; HIDDEN * HIDDEN],
        )?;
        add(
            &mut b,
            &format!("{p}attn_k.weight"),
            &[HIDDEN as u64, (N_HEAD * KEY_LEN) as u64],
            vec![0.0; HIDDEN * N_HEAD * KEY_LEN],
        )?;
        add(
            &mut b,
            &format!("{p}attn_v.weight"),
            &[HIDDEN as u64, (N_HEAD * KEY_LEN) as u64],
            vec![0.0; HIDDEN * N_HEAD * KEY_LEN],
        )?;
        add(
            &mut b,
            &format!("{p}attn_output.weight"),
            &[HIDDEN as u64, HIDDEN as u64],
            vec![0.0; HIDDEN * HIDDEN],
        )?;
        add(
            &mut b,
            &format!("{p}ffn_gate.weight"),
            &[HIDDEN as u64, FF as u64],
            vec![0.0; HIDDEN * FF],
        )?;
        add(
            &mut b,
            &format!("{p}ffn_up.weight"),
            &[HIDDEN as u64, FF as u64],
            vec![0.0; HIDDEN * FF],
        )?;
        add(
            &mut b,
            &format!("{p}ffn_down.weight"),
            &[FF as u64, HIDDEN as u64],
            vec![0.0; FF * HIDDEN],
        )?;
    }
    let bytes = b.build().map_err(|e| format!("build cycle model: {e}"))?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
    }
    std::fs::write(path, bytes).map_err(|e| format!("write cycle model: {e}"))
}

fn load(model: &PathBuf, speculative: SpeculativeMode, draft_max: usize) -> Engine {
    Engine::load(
        model,
        EngineOptions {
            context_size: Some(256),
            device: Device::Cpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_layers: GpuLayers::Fixed(0),
            speculative,
            draft_max,
            ..EngineOptions::default()
        },
    )
    .expect("load model")
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

fn main() {
    let mut args = std::env::args().skip(1);
    let model_arg = args.next();
    let mut cleanup: Option<PathBuf> = None;
    let model = match model_arg.as_deref() {
        Some("cycle") => {
            let path = std::env::temp_dir()
                .join(format!("loki-synthetic-cycle-{}.gguf", std::process::id()));
            write_cycle_model(&path).expect("write synthetic cycle model");
            cleanup = Some(path.clone());
            path
        }
        Some(other) => PathBuf::from(other),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("minimaxm3_tiny.gguf"),
    };
    let draft_max = args
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4);
    let max_tokens = args
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(64);
    let runs = args
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(5);

    // Repeated in-vocabulary pattern (tiny fixture has 32 tokens, synthetic
    // cycle model has the 1..5 cycle).
    let prompt: Vec<u32> = (0..24).map(|i| (i % 5 + 1) as u32).collect();
    let mut params = SamplingParams::greedy(max_tokens);
    params.ignore_eos = true;
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt_tokens: Some(prompt),
        ..GenerateRequest::new("", params)
    };

    let plain = load(&model, SpeculativeMode::Off, draft_max);
    let spec = load(&model, SpeculativeMode::Prompt, draft_max);

    // Warm up both engines.
    let baseline = plain.generate_text(&req).expect("baseline generate");
    let proposed = spec.generate_text(&req).expect("spec generate");
    assert_eq!(
        proposed.tokens, baseline.tokens,
        "speculative output must match baseline exactly"
    );

    let mut plain_ms = Vec::with_capacity(runs);
    let mut spec_ms = Vec::with_capacity(runs);
    let mut rounds = 0usize;
    let mut offered = 0usize;
    let mut accepted = 0usize;
    for _ in 0..runs {
        let started = Instant::now();
        let out = plain.generate_text(&req).expect("baseline generate");
        plain_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(out.tokens, baseline.tokens);

        let started = Instant::now();
        let out = spec.generate_text(&req).expect("spec generate");
        spec_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(out.tokens, baseline.tokens);
        rounds += out.stats.speculative_rounds;
        offered += out.stats.draft_tokens_offered;
        accepted += out.stats.draft_tokens_accepted;
    }
    let plain_med = median(&mut plain_ms);
    let spec_med = median(&mut spec_ms);
    let speedup = plain_med / spec_med.max(1e-9);
    println!(
        "model={} tokens={} runs={runs} prompt_tokens=24",
        model.display(),
        baseline.tokens.len()
    );
    println!(
        "baseline median {:.3} ms ({:.1} tok/s), speculative median {:.3} ms ({:.1} tok/s), speedup {:.3}x",
        plain_med,
        max_tokens as f64 / (plain_med / 1000.0),
        spec_med,
        max_tokens as f64 / (spec_med / 1000.0),
        speedup
    );
    println!(
        "rounds={rounds} offered={offered} accepted={accepted} accept_rate={:.3}",
        if offered > 0 {
            accepted as f64 / offered as f64
        } else {
            0.0
        }
    );
    if let Some(path) = cleanup {
        let _ = std::fs::remove_file(path);
    }
}
