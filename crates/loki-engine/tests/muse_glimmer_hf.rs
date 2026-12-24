//! End-to-end Muse-Glimmer HF direct load and converted-GGUF parity.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use loki_engine::config::{
    Device, GpuLayers, GpuWeightFormat, KvCacheType, MoeExpertFormat, MoeFastPath,
};
use loki_engine::generate::{Engine, EngineOptions, GenerateRequest, LogprobsConfig};
use loki_engine::sampler::SamplingParams;
use loki_engine::speculative::SpeculativeMode;
use loki_engine::{EngineError, OffloadMode};
use loki_formats::{convert_to_gguf, ConvertOptions, ConvertQuant};
use serde_json::{json, Value};

const E: usize = 32;
const VOCAB: usize = 259;
const LAYERS: usize = 2;
const FF: usize = 48;
const HEADS: usize = 4;
const HEADS_KV: usize = 2;
const HEAD_DIM: usize = 8;
const WINDOW: usize = 4;
const EOS: u32 = 256;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "loki-engine-muse-hf-{}-{}-{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn seeded(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i * 2654435761usize + seed * 40503 + 17) % 1009) as f32 / 1009.0;
            (x - 0.5) * 0.16
        })
        .collect()
}

fn write_safetensors(path: &Path, tensors: &[(String, Vec<u64>, Vec<f32>)]) {
    let mut data = Vec::new();
    let mut header = serde_json::Map::new();
    for (name, shape, values) in tensors {
        let begin = data.len() as u64;
        for v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len() as u64;
        header.insert(
            name.clone(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [begin, end]}),
        );
    }
    let header = serde_json::to_string(&Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    fs::write(path, out).unwrap();
}

fn llama4_pre_tokenizer() -> Value {
    json!({
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {
                    "Regex": r"(?:[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                },
                "behavior": "isolated",
                "invert": false
            },
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]
    })
}

fn write_muse_dir(tag: &str) -> PathBuf {
    let dir = temp_dir(tag);
    let cfg = json!({
        "model_type": "muse_glimmer_text",
        "architectures": ["MuseGlimmerTextModel"],
        "_name_or_path": "tiny-muse-hf",
        "vocab_size": VOCAB,
        "hidden_size": E,
        "intermediate_size": FF,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS_KV,
        "head_dim": HEAD_DIM,
        "hidden_activation": "silu",
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "final_logit_softcapping": 20.0,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "attention_bias": false,
        "sliding_window": WINDOW,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
        "layer_rope_theta": [500000.0, 0],
        "tie_word_embeddings": false,
        "bos_token_id": null,
        "eos_token_id": EOS,
        "pad_token_id": null,
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let bytes = loki_tokenizer::gpt2_byte_to_unicode();
    let mut vocab = serde_json::Map::new();
    for (i, c) in bytes.iter().enumerate() {
        vocab.insert(c.to_string(), json!(i));
    }
    let mut added = Vec::new();
    for (offset, content) in ["</s>", "<|eot|>", "<|begin_of_text|>"].iter().enumerate() {
        let id = 256 + offset;
        vocab.insert(content.to_string(), json!(id));
        added.push(json!({
            "id": id, "content": content, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": true
        }));
    }
    let tok = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": llama4_pre_tokenizer(),
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": Value::Object(vocab), "merges": []
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tok).unwrap(),
    )
    .unwrap();
    let tok_cfg = json!({
        "eos_token": "</s>",
        "bos_token": null,
        "pad_token": null,
        "unk_token": null,
        "add_bos_token": false,
        "add_eos_token": false,
        "chat_template": "{% for m in messages %}<|begin_of_text|>{{ m['role'] }}: {{ m['content'] }}<|eot|>{% endfor %}{% if add_generation_prompt %}<|begin_of_text|>assistant: {% endif %}"
    });
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&tok_cfg).unwrap(),
    )
    .unwrap();

    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = HEADS_KV * HEAD_DIM;
    let mut seed = 1usize;
    let mut vals = |n: usize| {
        let v = seeded(n, seed);
        seed += 1;
        v
    };
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut add = |name: String, shape: &[u64], values: Vec<f32>| {
        tensors.push((name, shape.to_vec(), values));
    };
    add(
        "model.embed_tokens.weight".into(),
        &[VOCAB as u64, E as u64],
        vals(E * VOCAB),
    );
    add(
        "model.norm.weight".into(),
        &[E as u64],
        vals(E).into_iter().map(|v| 1.0 + v).collect(),
    );
    add(
        "lm_head.weight".into(),
        &[VOCAB as u64, E as u64],
        vals(E * VOCAB),
    );
    for l in 0..LAYERS {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        for norm in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ] {
            add(p(norm), &[E as u64], vals(E));
        }
        add(
            p("self_attn.q_proj.weight"),
            &[q_dim as u64, E as u64],
            vals(q_dim * E),
        );
        add(
            p("self_attn.k_proj.weight"),
            &[kv_dim as u64, E as u64],
            vals(kv_dim * E),
        );
        add(
            p("self_attn.v_proj.weight"),
            &[kv_dim as u64, E as u64],
            vals(kv_dim * E),
        );
        add(
            p("self_attn.o_proj.weight"),
            &[E as u64, q_dim as u64],
            vals(E * q_dim),
        );
        add(
            p("self_attn.gate_proj.weight"),
            &[q_dim as u64, E as u64],
            vals(q_dim * E),
        );
        add(
            p("mlp.gate_proj.weight"),
            &[FF as u64, E as u64],
            vals(FF * E),
        );
        add(
            p("mlp.up_proj.weight"),
            &[FF as u64, E as u64],
            vals(FF * E),
        );
        add(
            p("mlp.down_proj.weight"),
            &[E as u64, FF as u64],
            vals(E * FF),
        );
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
    dir
}

fn options() -> EngineOptions {
    EngineOptions {
        context_size: Some(64),
        device: Device::Cpu,
        max_slots: 1,
        prompt_cache: false,
        gpu_weights: GpuWeightFormat::F16,
        gpu_layers: GpuLayers::Fixed(0),
        kv_type: KvCacheType::F16,
        speculative: SpeculativeMode::Off,
        moe_expert_format: MoeExpertFormat::Auto,
        moe_fast_path: MoeFastPath::Auto,
        offload_mode: OffloadMode::Auto,
        ..Default::default()
    }
}

fn greedy_request(tokens: Vec<u32>) -> GenerateRequest {
    GenerateRequest {
        beginnings: Vec::new(),
        prompt: String::new(),
        prompt_tokens: Some(tokens),
        params: SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            ignore_eos: true,
            ..SamplingParams::default()
        },
        parse_reasoning: false,
        starts_in_reasoning: false,
        json_constraint: None,
        logit_bias: Vec::new(),
        logprobs: Some(LogprobsConfig { top: 4 }),
    }
}

#[test]
fn muse_hf_direct_load_matches_converted_gguf_and_quantized_gguf_loads() {
    let dir = write_muse_dir("parity");
    let hf = Engine::load(&dir, options()).expect("load muse HF dir directly");
    let info = hf.info();
    assert_eq!(info.architecture, "muse-glimmer");
    assert_eq!(info.format, "hf-dir");
    assert_eq!(info.backend, "cpu (muse-glimmer)");
    let summary = info.muse_glimmer.as_ref().expect("muse summary");
    assert_eq!(summary.layers, LAYERS);
    assert_eq!(summary.sliding_layers, 1);
    assert_eq!(summary.full_attention_layers, 1);
    assert_eq!(summary.kv_heads, HEADS_KV);

    // Converted copy GGUF (streaming row interleave / +1 norms) must load and
    // produce bit-identical greedy logits and tokens.
    let out = dir.join("converted.gguf");
    let report = convert_to_gguf(
        &dir,
        &out,
        &ConvertOptions {
            quant: ConvertQuant::Copy,
            force: false,
            max_materialize_bytes: 1 << 30,
        },
    )
    .expect("convert muse HF dir");
    assert_eq!(report.tensor_count, 3 + 14 * LAYERS);
    let converted = Engine::load(&out, options()).expect("load converted muse GGUF");
    let cinfo = converted.info();
    assert_eq!(cinfo.architecture, "muse-glimmer");
    assert_eq!(cinfo.backend, "cpu (muse-glimmer)");
    assert_eq!(cinfo.n_vocab, VOCAB);
    assert_eq!(cinfo.n_layer, LAYERS);

    let req = greedy_request(vec![65, 66, 67, 68]);
    let a = hf.generate(&req, None, |_| {}).unwrap();
    let b = converted.generate(&req, None, |_| {}).unwrap();
    assert_eq!(a.tokens, b.tokens, "greedy token ids");
    assert_eq!(a.token_logprobs.len(), b.token_logprobs.len());
    for (i, (x, y)) in a.token_logprobs.iter().zip(&b.token_logprobs).enumerate() {
        assert_eq!(x.token_id, y.token_id, "chosen token at {i}");
        assert_eq!(
            x.logprob.to_bits(),
            y.logprob.to_bits(),
            "chosen logprob at {i}"
        );
        for (tx, ty) in x.top.iter().zip(&y.top) {
            assert_eq!(tx.token_id, ty.token_id, "top id at {i}");
            assert_eq!(
                tx.logprob.to_bits(),
                ty.logprob.to_bits(),
                "top logprob at {i}"
            );
        }
    }

    // Quantized conversion keeps the F32-required norms F32 and still loads.
    let q8 = dir.join("q8.gguf");
    let qrep = convert_to_gguf(
        &dir,
        &q8,
        &ConvertOptions {
            quant: ConvertQuant::parse("q8_0").unwrap(),
            force: false,
            max_materialize_bytes: 1 << 30,
        },
    )
    .expect("convert muse q8_0");
    assert!(
        qrep.fallback
            .iter()
            .any(|f| f.name == "blk.0.attn_norm.weight" && f.actual == "f32"),
        "{:?}",
        qrep.fallback
    );
    let qeng = Engine::load(&q8, options()).expect("load quantized muse GGUF");
    assert_eq!(qeng.info().backend, "cpu (muse-glimmer)");
    let qout = qeng.generate(&req, None, |_| {}).unwrap();
    assert_eq!(qout.tokens.len(), a.tokens.len());

    // Materialization budget is enforced for direct loading of row-interleaved
    // Q/K projections and cast/synthesized norms.
    let opts = loki_formats::OpenOptions {
        max_materialize_bytes: 16,
    };
    let err = loki_formats::open_model_with(&dir, &opts).unwrap_err();
    assert!(
        matches!(
            err,
            loki_formats::FormatError::MaterializationRequired { .. }
        ),
        "{err:?}"
    );
    let mut tight = options();
    tight.max_materialize_bytes = Some(16);
    let err = match Engine::load(&dir, tight) {
        Ok(_) => panic!("tight materialization budget must reject direct load"),
        Err(e) => e,
    };
    assert!(
        matches!(
            err,
            EngineError::Format(loki_formats::FormatError::MaterializationRequired { .. })
        ),
        "{err:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}
