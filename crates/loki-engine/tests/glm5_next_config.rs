//! Metadata and tensor-inventory validation tests for the `glm5-next`
//! configuration (`Glm5NextConfig::from_gguf` / `validate_tensors`).

use std::collections::BTreeMap;

use loki_engine::glm5_next::config::{
    Glm5NextConfig, IndexerConfig, KdaConfig, MixerKind, MlaConfig, MoeConfig, ARCH, BLOCK_COUNT,
    DEFAULT_CLAMP, EXPERT_COUNT, HIDDEN_SIZE, TEXT_LAYERS, VOCAB_SIZE,
};
use loki_engine::EngineError;
use loki_gguf::{GgmlType, GgufBuilder, GgufFile, Value};

const TINY_ORACLE: &str = include_str!("fixtures/glm5_next/tiny_oracle.json");

fn f32_array(values: &[f32]) -> Value {
    Value::Array {
        ty: 6,
        values: values.iter().map(|v| Value::F32(*v)).collect(),
    }
}

fn u32_array(values: &[u32]) -> Value {
    Value::Array {
        ty: 4,
        values: values.iter().map(|v| Value::U32(*v)).collect(),
    }
}

fn base_meta() -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    let mut add = |k: &str, v: Value| {
        m.insert(k.to_string(), v);
    };
    add("general.architecture", Value::String(ARCH.into()));
    add("general.type", Value::String("model".into()));
    add("general.name", Value::String("GLM 5.3 Flash".into()));
    add("general.file_type", Value::U32(12));
    add("general.quantization_version", Value::U32(2));

    add("glm5-next.block_count", Value::U32(46));
    add("glm5-next.context_length", Value::U32(1_048_576));
    add("glm5-next.embedding_length", Value::U32(4096));
    add("glm5-next.feed_forward_length", Value::U32(12_288));
    add("glm5-next.attention.head_count", Value::U32(64));
    add(
        "glm5-next.attention.layer_norm_rms_epsilon",
        Value::F32(1e-5),
    );
    add("glm5-next.expert_count", Value::U32(288));
    add("glm5-next.expert_used_count", Value::U32(8));
    add("glm5-next.expert_group_count", Value::U32(1));
    add("glm5-next.expert_group_used_count", Value::U32(1));
    add("glm5-next.expert_gating_func", Value::U32(2));
    add("glm5-next.vocab_size", Value::U32(VOCAB_SIZE as u32));
    let kv: Vec<u32> = (0..46)
        .map(|i| u32::from(i == 45 || (i < 45 && i % 4 == 3)))
        .collect();
    add("glm5-next.attention.head_count_kv", u32_array(&kv));
    add("glm5-next.attention.q_lora_rank", Value::U32(1536));
    add("glm5-next.attention.kv_lora_rank", Value::U32(512));
    add("glm5-next.rope.dimension_count", Value::U32(0));
    add("glm5-next.attention.key_length", Value::U32(512));
    add("glm5-next.attention.value_length", Value::U32(512));
    add("glm5-next.attention.key_length_mla", Value::U32(256));
    add("glm5-next.attention.value_length_mla", Value::U32(256));
    add("glm5-next.attention.layer_norm_epsilon", Value::F32(1e-6));
    add("glm5-next.ssm.conv_kernel", Value::U32(4));
    add("glm5-next.kda.head_dim", Value::U32(128));
    add("glm5-next.kda.gate_lower_bound", Value::F32(-5.0));
    add("glm5-next.attention.indexer.head_count", Value::U32(32));
    add("glm5-next.attention.indexer.key_length", Value::U32(128));
    add("glm5-next.attention.indexer.top_k", Value::U32(2048));
    add("glm5-next.attention.indexer.kpool", Value::U32(4));
    add(
        "glm5-next.attention.indexer.index_share_mtp",
        Value::Bool(true),
    );
    add("glm5-next.hyper_connection.count", Value::U32(4));
    add(
        "glm5-next.hyper_connection.sinkhorn_iterations",
        Value::U32(20),
    );
    add("glm5-next.hyper_connection.epsilon", Value::F32(1e-6));
    add("glm5-next.expert_feed_forward_length", Value::U32(2048));
    add(
        "glm5-next.expert_shared_feed_forward_length",
        Value::U32(2048),
    );
    add("glm5-next.expert_shared_count", Value::U32(1));
    add("glm5-next.leading_dense_block_count", Value::U32(3));
    add("glm5-next.expert_weights_scale", Value::F32(2.5));
    add("glm5-next.expert_weights_norm", Value::Bool(true));
    add(
        "glm5-next.swiglu_clamp_exp",
        f32_array(&[DEFAULT_CLAMP; 46]),
    );
    add(
        "glm5-next.swiglu_clamp_shexp",
        f32_array(&[DEFAULT_CLAMP; 46]),
    );
    add("glm5-next.nextn_predict_layers", Value::U32(1));

    add("tokenizer.ggml.model", Value::String("gpt2".into()));
    add("tokenizer.ggml.pre", Value::String("glm4".into()));
    add("tokenizer.ggml.eos_token_id", Value::U32(154_820));
    add("tokenizer.ggml.padding_token_id", Value::U32(154_820));
    add("tokenizer.ggml.bos_token_id", Value::U32(154_822));
    add("tokenizer.ggml.eot_token_id", Value::U32(154_827));
    add("tokenizer.ggml.unknown_token_id", Value::U32(154_820));
    add("tokenizer.ggml.eom_token_id", Value::U32(154_829));
    let mut tokens = vec![Value::String("tok".into()); VOCAB_SIZE];
    let mut set = |id: usize, text: &str| {
        tokens[id] = Value::String(text.to_string());
    };
    set(154_820, "\x3c|endoftext|\x3e");
    set(154_822, "[gMASK]");
    set(154_826, concat!("\x3c", "|system|", "\x3e"));
    set(154_827, concat!("\x3c", "|user|", "\x3e"));
    set(154_828, concat!("\x3c", "|assistant|", "\x3e"));
    set(154_829, concat!("\x3c", "|observation|", "\x3e"));
    set(154_841, concat!("\x3c", "think", "\x3e"));
    set(154_842, concat!("\x3c/think", "\x3e"));
    add(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: tokens,
        },
    );
    add(
        "tokenizer.ggml.token_type",
        Value::Array {
            ty: 5,
            values: vec![Value::I32(1); VOCAB_SIZE],
        },
    );
    add(
        "tokenizer.ggml.merges",
        Value::Array {
            ty: 8,
            values: vec![Value::String("a b".into())],
        },
    );
    add(
        "tokenizer.chat_template",
        Value::String("[gMASK]<sop> template".into()),
    );
    m
}

fn meta_gguf(meta: &BTreeMap<String, Value>) -> GgufFile {
    let mut b = GgufBuilder::new();
    for (k, v) in meta {
        b.add_metadata(k.clone(), v.clone());
    }
    GgufFile::from_bytes(b.build().unwrap()).unwrap()
}

#[test]
fn glm5_config_accepts_real_metadata_and_summarizes() {
    let meta = base_meta();
    let cfg = Glm5NextConfig::from_gguf(&meta_gguf(&meta)).unwrap();
    assert_eq!(cfg.name, "GLM 5.3 Flash");
    assert_eq!(cfg.block_count, BLOCK_COUNT);
    assert_eq!(cfg.text_layers, TEXT_LAYERS);
    assert_eq!(cfg.nextn_layers, 1);
    assert_eq!(cfg.mtp_layer, Some(45));
    assert_eq!(cfg.n_embd, HIDDEN_SIZE);
    assert_eq!(cfg.n_vocab, VOCAB_SIZE);
    assert_eq!(cfg.context_length, 1_048_576);
    assert_eq!(cfg.dense_layers, 3);
    assert_eq!(cfg.dense_ff, 12_288);
    assert_eq!(cfg.kda_layers(), 34);
    assert_eq!(cfg.mla_layers(), 11);
    assert_eq!(cfg.moe_layers(), 42);
    assert_eq!(cfg.kda.heads, 64);
    assert_eq!(cfg.kda.head_dim, 128);
    assert_eq!(cfg.kda.qkv_dim, 8192);
    assert_eq!(cfg.kda.conv_kernel, 4);
    assert_eq!(cfg.mla.heads, 64);
    assert_eq!(cfg.mla.q_lora, 1536);
    assert_eq!(cfg.mla.kv_lora, 512);
    assert_eq!(cfg.mla.qk_head_dim(), 256);
    assert_eq!(cfg.indexer.heads, 32);
    assert_eq!(cfg.indexer.dim, 128);
    assert_eq!(cfg.indexer.top_k, 2048);
    assert_eq!(cfg.indexer.kpool, 4);
    assert_eq!(cfg.indexer_group_budget(), 512);
    assert!(cfg.indexer.always_select_tail);
    assert!(cfg.indexer.share_mtp);
    assert_eq!(cfg.moe.experts, EXPERT_COUNT);
    assert_eq!(cfg.moe.used, 8);
    assert_eq!(cfg.moe.ff, 2048);
    assert_eq!(cfg.moe.shared_ff, 2048);
    assert_eq!(cfg.moe.scale, 2.5);
    assert_eq!(cfg.clamp_exp.len(), 46);
    assert_eq!(cfg.eos_token_id, 154_820);
    assert_eq!(cfg.eot_token_id, 154_827);
    assert_eq!(cfg.eom_token_id, 154_829);
    assert_eq!(cfg.file_type, Some(12));
    cfg.validate_layout().unwrap();
    // 3 global + 3 dense KDA (26 each) + 31 KDA MoE (31 each) + 11 MLA MoE (31 each) + MTP block (29).
    assert_eq!(cfg.expected_tensor_count(), 1412);
    assert_eq!(1412, 3 + 3 * 26 + 31 * 31 + 11 * 31 + 29);

    let summary = cfg.summary();
    assert_eq!(summary.hidden_size, 4096);
    assert_eq!(summary.vocab_size, 154_880);
    assert_eq!(summary.text_layers, 45);
    assert_eq!(summary.kda_layers, 34);
    assert_eq!(summary.mla_layers, 11);
    assert_eq!(summary.dense_layers, 3);
    assert_eq!(summary.moe_layers, 42);
    assert_eq!(summary.nextn_blocks, 1);
    assert_eq!(summary.experts, 288);
    assert_eq!(summary.experts_per_token, 8);
    assert!(summary.shared_expert);
    assert_eq!(summary.kda_heads, 64);
    assert_eq!(summary.kda_head_dim, 128);
    assert_eq!(summary.mla_heads, 64);
    assert_eq!(summary.mla_q_lora, 1536);
    assert_eq!(summary.mla_kv_lora, 512);
    assert_eq!(summary.mla_head_dim, 256);
    assert_eq!(summary.indexer_heads, 32);
    assert_eq!(summary.indexer_top_k, 2048);
    assert_eq!(summary.indexer_kpool, 4);
    assert_eq!(summary.hyper_connection_streams, 4);
    assert_eq!(summary.context_length, 1_048_576);
    let json = serde_json::to_value(&summary).unwrap();
    assert_eq!(json["kda_layers"], 34);
    assert_eq!(json["mla_layers"], 11);
    assert_eq!(json["nextn_blocks"], 1);

    let mc = cfg.to_model_config();
    assert_eq!(mc.arch, "glm5-next");
    assert_eq!(mc.n_layer, 45);
    assert_eq!(mc.n_ff, 12_288);
    assert_eq!(mc.n_head, 64);
    assert_eq!(mc.n_head_kv, 64);
    assert_eq!(mc.key_len, 256);
    assert_eq!(mc.value_len, 256);
    assert_eq!(mc.n_expert, 288);
    assert_eq!(mc.n_expert_used, 8);
    assert_eq!(mc.n_ff_expert, 2048);
    assert_eq!(mc.rope_dim, 0);
    assert_eq!(mc.rms_eps, 1e-5);
    assert_eq!(mc.context_length, 1_048_576);
    assert!(mc.is_moe());
}

#[test]
fn glm5_config_accepts_text_only_45_block_conversion() {
    // A text-only conversion omits the 29-tensor NextN/MTP block (block 45):
    // block_count/nextn_predict_layers become 45/0 and the per-block tables
    // have 45 entries. The same 45 text layers run unchanged.
    let mut meta = base_meta();
    meta.insert("glm5-next.block_count".into(), Value::U32(45));
    meta.insert("glm5-next.nextn_predict_layers".into(), Value::U32(0));
    let kv: Vec<u32> = (0..45).map(|i| u32::from(i % 4 == 3)).collect();
    meta.insert("glm5-next.attention.head_count_kv".into(), u32_array(&kv));
    meta.insert(
        "glm5-next.swiglu_clamp_exp".into(),
        f32_array(&[DEFAULT_CLAMP; 45]),
    );
    meta.insert(
        "glm5-next.swiglu_clamp_shexp".into(),
        f32_array(&[DEFAULT_CLAMP; 45]),
    );
    let cfg = Glm5NextConfig::from_gguf(&meta_gguf(&meta)).unwrap();
    assert_eq!(cfg.block_count, 45);
    assert_eq!(cfg.text_layers, 45);
    assert_eq!(cfg.nextn_layers, 0);
    assert_eq!(cfg.mtp_layer, None);
    assert_eq!(cfg.layer_types.len(), 45);
    assert_eq!(cfg.clamp_exp.len(), 45);
    assert_eq!(cfg.clamp_shexp.len(), 45);
    cfg.validate_layout().unwrap();
    assert_eq!(cfg.expected_tensor_count(), 1412 - 29);
    let summary = cfg.summary();
    assert_eq!(summary.nextn_blocks, 0);
    assert_eq!(summary.text_layers, 45);
    assert_eq!(summary.kda_layers, 34);
    assert_eq!(summary.mla_layers, 11);

    // The two NextN keys stay mutually consistent with block_count and the
    // per-block tables: one changed without the others is rejected.
    let mut bad = meta.clone();
    bad.insert("glm5-next.nextn_predict_layers".into(), Value::U32(1));
    assert!(matches!(
        Glm5NextConfig::from_gguf(&meta_gguf(&bad)),
        Err(EngineError::UnsupportedFeature(_))
    ));
    let mut bad = meta.clone();
    bad.insert("glm5-next.nextn_predict_layers".into(), Value::U32(2));
    assert!(matches!(
        Glm5NextConfig::from_gguf(&meta_gguf(&bad)),
        Err(EngineError::UnsupportedFeature(_))
    ));
    let mut bad = meta.clone();
    bad.insert(
        "glm5-next.attention.head_count_kv".into(),
        u32_array(&vec![0u32; 46]),
    );
    assert!(matches!(
        Glm5NextConfig::from_gguf(&meta_gguf(&bad)),
        Err(EngineError::UnsupportedFeature(_))
    ));
    let mut bad = meta.clone();
    bad.insert(
        "glm5-next.swiglu_clamp_exp".into(),
        f32_array(&[DEFAULT_CLAMP; 46]),
    );
    assert!(matches!(
        Glm5NextConfig::from_gguf(&meta_gguf(&bad)),
        Err(EngineError::UnsupportedFeature(_))
    ));
    let mut bad = base_meta();
    bad.insert("glm5-next.block_count".into(), Value::U32(45));
    assert!(matches!(
        Glm5NextConfig::from_gguf(&meta_gguf(&bad)),
        Err(EngineError::UnsupportedFeature(_))
    ));
}

#[test]
fn glm5_config_rejects_missing_unknown_and_mutated_metadata() {
    let base = base_meta();
    let check_err = |meta: &BTreeMap<String, Value>, what: &str| -> EngineError {
        match Glm5NextConfig::from_gguf(&meta_gguf(meta)) {
            Ok(_) => panic!("{what}: expected rejection"),
            Err(e) => e,
        }
    };

    // Missing required keys.
    for key in [
        "glm5-next.block_count",
        "glm5-next.attention.head_count_kv",
        "glm5-next.swiglu_clamp_shexp",
        "glm5-next.attention.indexer.index_share_mtp",
        "tokenizer.ggml.eom_token_id",
        "tokenizer.chat_template",
    ] {
        let mut m = base.clone();
        m.remove(key);
        match check_err(&m, key) {
            EngineError::MissingMetadata(k) => assert_eq!(k, key),
            other => panic!("{key}: expected MissingMetadata, got {other}"),
        }
    }

    // Unknown architecture key.
    let mut m = base.clone();
    m.insert("glm5-next.extra_knob".into(), Value::U32(1));
    match check_err(&m, "unknown key") {
        EngineError::UnsupportedFeature(msg) => {
            assert!(msg.contains("unknown metadata key"), "{msg}")
        }
        other => panic!("unknown key: {other}"),
    }

    // Scalar/array mutations that must be rejected cleanly.
    let mut m = base.clone();
    m.insert(
        "general.architecture".into(),
        Value::String("qwen4exp".into()),
    );
    assert!(matches!(
        check_err(&m, "arch"),
        EngineError::UnsupportedFeature(_)
    ));

    let mut m = base.clone();
    m.insert("general.type".into(), Value::String("adapter".into()));
    assert!(matches!(
        check_err(&m, "general.type"),
        EngineError::InvalidMetadata { .. }
    ));

    let mut m = base.clone();
    m.insert("general.quantization_version".into(), Value::U32(3));
    assert!(matches!(
        check_err(&m, "quant version"),
        EngineError::UnsupportedFeature(_)
    ));

    let bad_scalars: &[(&str, Value)] = &[
        ("glm5-next.block_count", Value::U32(45)),
        ("glm5-next.nextn_predict_layers", Value::U32(0)),
        ("glm5-next.embedding_length", Value::U32(2048)),
        ("glm5-next.vocab_size", Value::U32(154_879)),
        ("glm5-next.context_length", Value::U32(8192)),
        ("glm5-next.feed_forward_length", Value::U32(8192)),
        ("glm5-next.leading_dense_block_count", Value::U32(2)),
        ("glm5-next.attention.head_count", Value::U32(32)),
        ("glm5-next.attention.q_lora_rank", Value::U32(1024)),
        ("glm5-next.attention.kv_lora_rank", Value::U32(256)),
        ("glm5-next.attention.key_length", Value::U32(256)),
        ("glm5-next.attention.value_length", Value::U32(256)),
        ("glm5-next.attention.key_length_mla", Value::U32(128)),
        ("glm5-next.attention.value_length_mla", Value::U32(128)),
        ("glm5-next.rope.dimension_count", Value::U32(64)),
        (
            "glm5-next.attention.layer_norm_rms_epsilon",
            Value::F32(1e-6),
        ),
        ("glm5-next.attention.layer_norm_epsilon", Value::F32(1e-5)),
        ("glm5-next.ssm.conv_kernel", Value::U32(3)),
        ("glm5-next.kda.head_dim", Value::U32(64)),
        ("glm5-next.kda.gate_lower_bound", Value::F32(5.0)),
        ("glm5-next.attention.indexer.head_count", Value::U32(16)),
        ("glm5-next.attention.indexer.key_length", Value::U32(64)),
        ("glm5-next.attention.indexer.top_k", Value::U32(1024)),
        ("glm5-next.attention.indexer.kpool", Value::U32(3)),
        ("glm5-next.hyper_connection.count", Value::U32(2)),
        (
            "glm5-next.hyper_connection.sinkhorn_iterations",
            Value::U32(10),
        ),
        ("glm5-next.hyper_connection.epsilon", Value::F32(1e-5)),
        ("glm5-next.expert_count", Value::U32(64)),
        ("glm5-next.expert_used_count", Value::U32(4)),
        ("glm5-next.expert_group_count", Value::U32(2)),
        ("glm5-next.expert_group_used_count", Value::U32(2)),
        ("glm5-next.expert_gating_func", Value::U32(1)),
        ("glm5-next.expert_feed_forward_length", Value::U32(1024)),
        (
            "glm5-next.expert_shared_feed_forward_length",
            Value::U32(1024),
        ),
        ("glm5-next.expert_shared_count", Value::U32(2)),
        ("glm5-next.expert_weights_scale", Value::F32(1.5)),
        ("glm5-next.expert_weights_norm", Value::Bool(false)),
        ("glm5-next.swiglu_clamp_exp", f32_array(&[10.0; 45])),
        ("glm5-next.swiglu_clamp_shexp", f32_array(&[0.0; 46])),
        ("glm5-next.swiglu_clamp_exp", f32_array(&[-1.0; 46])),
        (
            "glm5-next.attention.indexer.index_share_mtp",
            Value::String("1".into()),
        ),
        ("tokenizer.ggml.model", Value::String("llama".into())),
        ("tokenizer.ggml.pre", Value::String("qwen4".into())),
        ("tokenizer.ggml.eos_token_id", Value::U32(154_821)),
        ("tokenizer.ggml.padding_token_id", Value::U32(0)),
        ("tokenizer.ggml.bos_token_id", Value::U32(1)),
        ("tokenizer.ggml.eot_token_id", Value::U32(1)),
        ("tokenizer.ggml.eom_token_id", Value::U32(1)),
        ("tokenizer.ggml.unknown_token_id", Value::U32(1)),
        ("tokenizer.ggml.add_bos_token", Value::Bool(true)),
        ("tokenizer.ggml.add_eos_token", Value::Bool(true)),
        ("tokenizer.ggml.clean_spaces", Value::Bool(true)),
        ("tokenizer.chat_template", Value::String(String::new())),
    ];
    for (key, value) in bad_scalars {
        let mut m = base.clone();
        m.insert((*key).to_string(), value.clone());
        let _ = check_err(&m, key);
    }

    // Layer schedule: a 0 in an MLA slot or a 1 in a KDA slot must fail.
    let mut m = base.clone();
    let mut kv: Vec<Value> = (0..46)
        .map(|i| Value::U32(u32::from(i == 45 || (i < 45 && i % 4 == 3))))
        .collect();
    kv[3] = Value::U32(0);
    m.insert(
        "glm5-next.attention.head_count_kv".into(),
        Value::Array { ty: 4, values: kv },
    );
    match check_err(&m, "kv schedule") {
        EngineError::UnsupportedFeature(msg) => {
            assert!(msg.contains("layer mixer schedule"), "{msg}")
        }
        other => panic!("kv schedule: {other}"),
    }
    let mut m = base.clone();
    m.insert(
        "glm5-next.attention.head_count_kv".into(),
        u32_array(&vec![0u32; 45]),
    );
    assert!(matches!(
        check_err(&m, "kv len"),
        EngineError::UnsupportedFeature(_)
    ));
    let mut m = base.clone();
    let mut kv = vec![0u32; 46];
    kv[45] = 0;
    m.insert("glm5-next.attention.head_count_kv".into(), u32_array(&kv));
    assert!(matches!(
        check_err(&m, "mtp kv"),
        EngineError::UnsupportedFeature(_)
    ));

    // Tokenizer arrays.
    let mut m = base.clone();
    m.insert(
        "tokenizer.ggml.tokens".into(),
        Value::Array {
            ty: 8,
            values: vec![Value::String("x".into()); 100],
        },
    );
    assert!(matches!(
        check_err(&m, "tokens len"),
        EngineError::UnsupportedFeature(_)
    ));

    let mut m = base.clone();
    let mut tokens = vec![Value::String("tok".into()); VOCAB_SIZE];
    tokens[154_841] = Value::String("thinking".into());
    m.insert(
        "tokenizer.ggml.tokens".into(),
        Value::Array {
            ty: 8,
            values: tokens,
        },
    );
    match check_err(&m, "special token text") {
        EngineError::InvalidMetadata { key, .. } => assert_eq!(key, "tokenizer.ggml.tokens"),
        other => panic!("special token text: {other}"),
    }

    let mut m = base.clone();
    let mut types = vec![Value::I32(1); VOCAB_SIZE];
    types[154_841] = Value::I32(4);
    m.insert(
        "tokenizer.ggml.token_type".into(),
        Value::Array {
            ty: 5,
            values: types,
        },
    );
    assert!(Glm5NextConfig::from_gguf(&meta_gguf(&m)).is_ok());

    let mut m = base.clone();
    m.insert(
        "tokenizer.ggml.merges".into(),
        Value::Array {
            ty: 8,
            values: Vec::new(),
        },
    );
    assert!(matches!(
        check_err(&m, "empty merges"),
        EngineError::InvalidMetadata { .. }
    ));
}

// ---------------------------------------------------------------------------
// Tensor inventory validation on the tiny oracle fixture
// ---------------------------------------------------------------------------

struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
}

fn splitmix(x: u64) -> u64 {
    let mut x = x;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn tiny_values(n: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = splitmix(
                seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(i as u64),
            );
            let u = ((h >> 40) as f64) / 16_777_216.0;
            ((u * 2.0 - 1.0) * scale as f64 + bias as f64) as f32
        })
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn oracle_specs(oracle: &serde_json::Value) -> Vec<TensorSpec> {
    oracle["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            let dims: Vec<u64> = t["dims"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap())
                .collect();
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let values = tiny_values(
                n,
                t["seed"].as_u64().unwrap(),
                t["scale"].as_f64().unwrap() as f32,
                t["bias"].as_f64().unwrap() as f32,
            );
            TensorSpec {
                name: t["name"].as_str().unwrap().to_string(),
                dims,
                ty: GgmlType::F32,
                data: f32_bytes(&values),
            }
        })
        .collect()
}

fn build_specs(specs: &[TensorSpec]) -> GgufFile {
    let mut b = GgufBuilder::new();
    for s in specs {
        b.add_tensor(s.name.clone(), &s.dims, s.ty, s.data.clone());
    }
    GgufFile::from_bytes(b.build().unwrap()).unwrap()
}

fn tiny_config(oracle: &serde_json::Value) -> Glm5NextConfig {
    let c = &oracle["config"];
    Glm5NextConfig {
        name: "tiny-glm5-next".into(),
        n_vocab: c["n_vocab"].as_u64().unwrap() as usize,
        n_embd: c["n_embd"].as_u64().unwrap() as usize,
        block_count: c["block_count"].as_u64().unwrap() as usize,
        text_layers: c["text_layers"].as_u64().unwrap() as usize,
        nextn_layers: c["nextn_layers"].as_u64().unwrap() as usize,
        context_length: c["context_length"].as_u64().unwrap() as usize,
        rms_eps: c["rms_eps"].as_f64().unwrap() as f32,
        layer_norm_eps: c["layer_norm_eps"].as_f64().unwrap() as f32,
        hc_eps: c["hc_eps"].as_f64().unwrap() as f32,
        hc_iters: c["hc_iters"].as_u64().unwrap() as usize,
        gate_lower_bound: c["gate_lower_bound"].as_f64().unwrap() as f32,
        layer_types: vec![
            MixerKind::Kda,
            MixerKind::Kda,
            MixerKind::Kda,
            MixerKind::Mla,
        ],
        mtp_layer: None,
        dense_layers: c["dense_layers"].as_u64().unwrap() as usize,
        dense_ff: c["dense_ff"].as_u64().unwrap() as usize,
        kda: KdaConfig {
            heads: c["kda"]["heads"].as_u64().unwrap() as usize,
            head_dim: c["kda"]["head_dim"].as_u64().unwrap() as usize,
            conv_kernel: c["kda"]["conv_kernel"].as_u64().unwrap() as usize,
            qkv_dim: c["kda"]["qkv_dim"].as_u64().unwrap() as usize,
        },
        mla: MlaConfig {
            heads: c["mla"]["heads"].as_u64().unwrap() as usize,
            q_lora: c["mla"]["q_lora"].as_u64().unwrap() as usize,
            kv_lora: c["mla"]["kv_lora"].as_u64().unwrap() as usize,
            nope_dim: c["mla"]["nope_dim"].as_u64().unwrap() as usize,
            v_head_dim: c["mla"]["v_head_dim"].as_u64().unwrap() as usize,
        },
        indexer: IndexerConfig {
            heads: c["indexer"]["heads"].as_u64().unwrap() as usize,
            dim: c["indexer"]["dim"].as_u64().unwrap() as usize,
            top_k: c["indexer"]["top_k"].as_u64().unwrap() as usize,
            kpool: c["indexer"]["kpool"].as_u64().unwrap() as usize,
            always_select_tail: true,
            share_mtp: false,
        },
        moe: MoeConfig {
            experts: c["moe"]["experts"].as_u64().unwrap() as usize,
            used: c["moe"]["used"].as_u64().unwrap() as usize,
            ff: c["moe"]["ff"].as_u64().unwrap() as usize,
            shared_ff: c["moe"]["shared_ff"].as_u64().unwrap() as usize,
            shared_count: c["moe"]["shared_count"].as_u64().unwrap() as usize,
            group_count: c["moe"]["group_count"].as_u64().unwrap() as usize,
            group_used: c["moe"]["group_used"].as_u64().unwrap() as usize,
            gating_func: c["moe"]["gating_func"].as_u64().unwrap() as usize,
            scale: c["moe"]["scale"].as_f64().unwrap() as f32,
            weights_norm: c["moe"]["weights_norm"].as_bool().unwrap(),
        },
        clamp_exp: c["clamp_exp"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect(),
        clamp_shexp: c["clamp_shexp"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect(),
        eos_token_id: 31,
        eot_token_id: 30,
        eom_token_id: 29,
        bos_token_id: 0,
        pad_token_id: 31,
        unk_token_id: 31,
        file_type: None,
    }
}

fn spec_index(specs: &[TensorSpec], name: &str) -> usize {
    specs
        .iter()
        .position(|s| s.name == name)
        .unwrap_or_else(|| panic!("missing spec {name}"))
}

#[test]
fn glm5_tensor_validation_accepts_tiny_inventory() {
    let oracle: serde_json::Value = serde_json::from_str(TINY_ORACLE).unwrap();
    let cfg = tiny_config(&oracle);
    let specs = oracle_specs(&oracle);
    assert_eq!(specs.len(), 117);
    assert_eq!(cfg.expected_tensor_count(), 117);
    let gguf = build_specs(&specs);
    cfg.validate_tensors(&gguf).unwrap();

    // Supported quantized/F16 matrices are accepted by the Matrix rule as long
    // as the quantization block divides the contiguous column dimension.
    let mut quantized = oracle_specs(&oracle);
    let idx = spec_index(&quantized, "blk.0.attn_q.weight");
    quantized[idx].ty = GgmlType::F16;
    quantized[idx].data = vec![0u8; 2 * 16 * 8];
    let gguf = build_specs(&quantized);
    cfg.validate_tensors(&gguf).unwrap();
}

#[test]
fn glm5_tensor_validation_rejects_bad_inventory() {
    let oracle: serde_json::Value = serde_json::from_str(TINY_ORACLE).unwrap();
    let cfg = tiny_config(&oracle);

    // Missing tensor.
    let mut specs = oracle_specs(&oracle);
    specs.retain(|s| s.name != "blk.0.ssm_a");
    match cfg.validate_tensors(&build_specs(&specs)) {
        Err(EngineError::MissingTensor(name)) => assert_eq!(name, "blk.0.ssm_a"),
        other => panic!("missing tensor: {other:?}"),
    }

    // Unexpected extra tensor.
    let mut specs = oracle_specs(&oracle);
    specs.push(TensorSpec {
        name: "blk.0.extra.weight".into(),
        dims: vec![1],
        ty: GgmlType::F32,
        data: vec![0; 4],
    });
    match cfg.validate_tensors(&build_specs(&specs)) {
        Err(EngineError::UnsupportedFeature(msg)) => {
            assert!(
                msg.contains("unexpected tensor 'blk.0.extra.weight'"),
                "{msg}"
            )
        }
        other => panic!("extra tensor: {other:?}"),
    }

    // Wrong shape (also with matching byte length).
    let mut specs = oracle_specs(&oracle);
    let idx = spec_index(&specs, "blk.0.ssm_a");
    specs[idx].dims = vec![3];
    specs[idx].data = vec![0; 12];
    match cfg.validate_tensors(&build_specs(&specs)) {
        Err(EngineError::TensorShape {
            name,
            actual,
            expected,
        }) => {
            assert_eq!(name, "blk.0.ssm_a");
            assert_eq!(actual, "3");
            assert_eq!(expected, "2");
        }
        other => panic!("wrong shape: {other:?}"),
    }

    // F32-only tensor stored as F16.
    let mut specs = oracle_specs(&oracle);
    let idx = spec_index(&specs, "blk.0.ssm_norm.weight");
    specs[idx].ty = GgmlType::F16;
    specs[idx].data = vec![0; 2 * 4];
    match cfg.validate_tensors(&build_specs(&specs)) {
        Err(EngineError::UnsupportedTensorType { name, ty }) => {
            assert_eq!(name, "blk.0.ssm_norm.weight");
            assert!(ty.contains("F32-only"), "{ty}");
        }
        other => panic!("F32 rule: {other:?}"),
    }

    // Convolution taps are also F32-only.
    let mut specs = oracle_specs(&oracle);
    let idx = spec_index(&specs, "blk.1.ssm_conv1d_k.weight");
    specs[idx].ty = GgmlType::F16;
    specs[idx].data = vec![0; 2 * 4 * 8];
    assert!(matches!(
        cfg.validate_tensors(&build_specs(&specs)),
        Err(EngineError::UnsupportedTensorType { .. })
    ));

    // Router is F32-only.
    let mut specs = oracle_specs(&oracle);
    let idx = spec_index(&specs, "blk.2.ffn_gate_inp.weight");
    specs[idx].ty = GgmlType::F16;
    specs[idx].data = vec![0; 2 * 16 * 4];
    assert!(matches!(
        cfg.validate_tensors(&build_specs(&specs)),
        Err(EngineError::UnsupportedTensorType { .. })
    ));

    // Matrix type whose block size does not divide the column dimension.
    let mut specs = oracle_specs(&oracle);
    let idx = spec_index(&specs, "blk.0.attn_q.weight");
    let blocks = (16 * 8) / 32;
    specs[idx].ty = GgmlType::Q8_0;
    specs[idx].data = vec![0; blocks * 34];
    match cfg.validate_tensors(&build_specs(&specs)) {
        Err(EngineError::UnsupportedTensorType { name, .. }) => {
            assert_eq!(name, "blk.0.attn_q.weight")
        }
        other => panic!("block divisibility: {other:?}"),
    }

    // Expert gate and up storage types must match.
    let mut specs = oracle_specs(&oracle);
    let idx = spec_index(&specs, "blk.2.ffn_up_exps.weight");
    specs[idx].ty = GgmlType::F16;
    specs[idx].data = vec![0; 2 * 16 * 4 * 4];
    match cfg.validate_tensors(&build_specs(&specs)) {
        Err(EngineError::UnsupportedFeature(msg)) => {
            assert!(msg.contains("expert gate type"), "{msg}");
            assert!(msg.contains("differs from up type"), "{msg}");
        }
        other => panic!("gate/up type mismatch: {other:?}"),
    }

    // Down-projection experts may use a different type from gate/up.
    let mut specs = oracle_specs(&oracle);
    let idx = spec_index(&specs, "blk.2.ffn_gate_exps.weight");
    specs[idx].ty = GgmlType::F16;
    specs[idx].data = vec![0; 2 * 16 * 4 * 4];
    let idx = spec_index(&specs, "blk.2.ffn_up_exps.weight");
    specs[idx].ty = GgmlType::F16;
    specs[idx].data = vec![0; 2 * 16 * 4 * 4];
    cfg.validate_tensors(&build_specs(&specs)).unwrap();
}

#[test]
fn glm5_layout_validation_rejects_inconsistent_direct_configs() {
    let oracle: serde_json::Value = serde_json::from_str(TINY_ORACLE).unwrap();
    let cfg = tiny_config(&oracle);
    cfg.validate_layout().unwrap();

    let mut bad = cfg.clone();
    bad.layer_types.pop();
    assert!(matches!(
        bad.validate_layout(),
        Err(EngineError::UnsupportedFeature(_))
    ));

    let mut bad = cfg.clone();
    bad.mtp_layer = Some(4);
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.nextn_layers = 1;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.kda.qkv_dim = 7;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.kda.conv_kernel = 3;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.gate_lower_bound = 0.5;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.indexer.kpool = 0;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.indexer.top_k = 5;
    bad.indexer.kpool = 2;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.moe.used = bad.moe.experts + 1;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.moe.group_count = 2;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.moe.weights_norm = false;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.clamp_exp[0] = 0.0;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.clamp_shexp.push(10.0);
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.hc_eps = 0.0;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.mla.heads = 0;
    assert!(bad.validate_layout().is_err());

    let mut bad = cfg.clone();
    bad.indexer.top_k = 0;
    assert!(bad.validate_layout().is_err());
}
