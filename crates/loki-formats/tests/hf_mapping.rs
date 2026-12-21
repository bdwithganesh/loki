//! HF config/tokenizer/tensor synthesis tests.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use common::*;
use loki_formats::hf::config::{load_config, HfRopeScaling};
use loki_formats::{inspect, open_model, open_model_with, FormatError, ModelFormat, OpenOptions};
use loki_gguf::{GgmlType, GgufFile, Value};
use loki_tokenizer::Tokenizer;
use serde_json::{json, Value as Json};

fn write_config(dir: &Path, cfg: &Json) {
    write_file(
        dir,
        "config.json",
        serde_json::to_string_pretty(cfg).unwrap().as_bytes(),
    );
}

// ---------------------------------------------------------------------------
// Config mapping
// ---------------------------------------------------------------------------

#[test]
fn config_mapping_for_all_supported_architectures() {
    let cases = [
        ("llama", "LlamaForCausalLM", "llama"),
        ("mistral", "MistralForCausalLM", "mistral"),
        ("qwen2", "Qwen2ForCausalLM", "qwen2"),
        ("qwen3", "Qwen3ForCausalLM", "qwen3"),
        ("qwen3_moe", "Qwen3MoeForCausalLM", "qwen3moe"),
        ("mixtral", "MixtralForCausalLM", "mixtral"),
    ];
    for (model_type, class, arch) in cases {
        let dir = temp_dir(&format!("cfg-{arch}"));
        let mut cfg = tiny_config(model_type, class);
        if arch == "qwen3moe" {
            cfg["num_experts"] = json!(4);
            cfg["num_experts_per_tok"] = json!(2);
            cfg["moe_intermediate_size"] = json!(8);
            cfg["norm_topk_prob"] = json!(true);
        }
        if arch == "mixtral" {
            cfg["num_local_experts"] = json!(4);
            cfg["num_experts_per_tok"] = json!(2);
            cfg["intermediate_size"] = json!(8);
        }
        write_file(
            &dir,
            "config.json",
            serde_json::to_string(&cfg).unwrap().as_bytes(),
        );
        let parsed = load_config(&dir).unwrap();
        assert_eq!(parsed.arch, arch);
        assert_eq!(parsed.model_type, model_type);
        assert_eq!(parsed.name, "tiny-test");
        assert_eq!(parsed.n_embd, 16);
        assert_eq!(parsed.n_layer, 2);
        assert_eq!(parsed.n_head, 2);
        assert_eq!(parsed.n_head_kv, 1);
        assert_eq!(parsed.key_len, 8);
        assert_eq!(parsed.value_len, 8);
        assert_eq!(parsed.vocab_size, 259);
        assert_eq!(parsed.context_length, 64);
        assert_eq!(parsed.rope_dim, 8);
        assert_eq!(parsed.rope_scaling, HfRopeScaling::None);
        let md = &parsed.metadata;
        let get_u = |suffix: &str| md.get(&format!("{arch}.{suffix}")).and_then(|v| v.as_u64());
        assert_eq!(get_u("block_count"), Some(2));
        assert_eq!(get_u("embedding_length"), Some(16));
        assert_eq!(get_u("attention.head_count"), Some(2));
        assert_eq!(get_u("attention.head_count_kv"), Some(1));
        assert_eq!(get_u("attention.key_length"), Some(8));
        assert_eq!(get_u("attention.value_length"), Some(8));
        assert_eq!(get_u("context_length"), Some(64));
        assert_eq!(get_u("rope.dimension_count"), Some(8));
        assert_eq!(
            md.get("general.source_format").and_then(|v| v.as_str()),
            Some("safetensors")
        );
        assert_eq!(
            md.get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
                .and_then(|v| v.as_f32()),
            Some(1e-5)
        );
        assert_eq!(
            md.get(&format!("{arch}.rope.freq_base"))
                .and_then(|v| v.as_f32()),
            Some(10000.0)
        );
        if arch == "qwen3moe" || arch == "mixtral" {
            assert_eq!(get_u("expert_count"), Some(4));
            assert_eq!(get_u("expert_used_count"), Some(2));
            assert_eq!(get_u("expert_feed_forward_length"), Some(8));
            assert_eq!(get_u("feed_forward_length"), Some(8));
        } else {
            assert_eq!(get_u("feed_forward_length"), Some(32));
            assert!(get_u("expert_count").is_none());
        }
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn config_rejections_are_clear_and_specific() {
    let parse_mut = |tag: &str,
                     mutate: &dyn Fn(&mut Json)|
     -> Result<loki_formats::hf::config::HfConfig, FormatError> {
        let dir = temp_dir(tag);
        let mut cfg = tiny_config("llama", "LlamaForCausalLM");
        mutate(&mut cfg);
        write_file(
            &dir,
            "config.json",
            serde_json::to_string(&cfg).unwrap().as_bytes(),
        );
        let r = load_config(&dir);
        let _ = fs::remove_dir_all(&dir);
        r
    };

    // Unsupported architectures + specific hints.
    let dir = temp_dir("cfg-unsupported");
    let mut cfg = tiny_config("deepseek_v3", "DeepseekV3ForCausalLM");
    cfg["model_type"] = json!("deepseek_v3");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&cfg).unwrap().as_bytes(),
    );
    match load_config(&dir).unwrap_err() {
        FormatError::UnsupportedArchitecture { model_type, hint } => {
            assert_eq!(model_type, "deepseek_v3");
            assert!(hint.contains("inspect-only"), "{hint}");
        }
        other => panic!("unexpected {other:?}"),
    }
    let _ = fs::remove_dir_all(&dir);

    let err = parse_mut("cfg-dspark", &|c| {
        c["model_type"] = json!("minimax_m3_vl");
        c["architectures"] = json!(["DSparkMiniMaxDraftModel"]);
    })
    .unwrap_err();
    match err {
        FormatError::UnsupportedArchitecture { hint, .. } => {
            assert!(hint.to_lowercase().contains("dspark"), "{hint}")
        }
        other => panic!("unexpected {other:?}"),
    }

    let err = parse_mut("cfg-qwen4", &|c| {
        c["model_type"] = json!("qwen4_exp_text");
        c["architectures"] = json!(["Qwen4ExpForCausalLM"]);
    })
    .unwrap_err();
    match err {
        FormatError::UnsupportedArchitecture { hint, .. } => {
            assert!(hint.contains("Qwen4"), "{hint}")
        }
        other => panic!("unexpected {other:?}"),
    }

    // Conflicting model_type vs architectures.
    let err = parse_mut("cfg-conflict", &|c| {
        c["architectures"] = json!(["Qwen2ForCausalLM"]);
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::InvalidConfig { .. }), "{err:?}");
    assert!(err.to_string().contains("conflicts"), "{err}");

    // Missing required numeric field.
    let err = parse_mut("cfg-missing", &|c| {
        c.as_object_mut().unwrap().remove("hidden_size");
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::InvalidConfig { .. }));
    assert!(err.to_string().contains("hidden_size"), "{err}");

    // Sliding window / use_sliding_window.
    let err = parse_mut("cfg-swa", &|c| {
        c["sliding_window"] = json!(4096);
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::UnsupportedFormat { .. }));
    assert!(err.to_string().contains("sliding_window"), "{err}");
    let err = parse_mut("cfg-swa-flag", &|c| {
        c["use_sliding_window"] = json!(true);
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::UnsupportedFormat { .. }));
    // Explicit nulls are accepted.
    assert!(parse_mut("cfg-swa-null", &|c| {
        c["sliding_window"] = Json::Null;
        c["use_sliding_window"] = json!(false);
    })
    .is_ok());
    // Qwen2.5-style inert window (explicitly disabled) is accepted.
    let qwen25 = parse_mut("cfg-swa-inert", &|c| {
        c["sliding_window"] = json!(32768);
        c["use_sliding_window"] = json!(false);
        c["max_window_layers"] = json!(21);
    })
    .unwrap();
    assert_eq!(qwen25.arch, "llama");

    // Unsupported RoPE scaling types.
    for rope_type in ["llama3", "dynamic", "longrope", "su", "mrope"] {
        let err = parse_mut("cfg-rope-bad", &|c| {
            c["rope_scaling"] = json!({"rope_type": rope_type, "factor": 2.0});
        })
        .unwrap_err();
        assert!(
            matches!(err, FormatError::UnsupportedFormat { .. }),
            "{rope_type}: {err:?}"
        );
        assert!(err.to_string().contains(rope_type), "{err}");
    }
    // YaRN: HF default attention_factor = 1 + 0.1*ln(factor). mscale /
    // mscale_all_dim ratio applies only when attention_factor is absent and
    // both are truthy. truncate=false is rejected (engine always truncates).
    let yarn_default = parse_mut("cfg-yarn-default", &|c| {
        c["rope_scaling"] =
            json!({"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768});
    })
    .unwrap();
    let expected_default = 1.0f64 + 0.1 * 4.0f64.ln();
    match yarn_default.rope_scaling {
        HfRopeScaling::Yarn {
            attn_factor: Some(a),
            ..
        } => {
            assert!(
                (a as f64 - expected_default).abs() < 1e-6,
                "{a} vs {expected_default}"
            );
        }
        other => panic!("expected yarn scaling, got {other:?}"),
    }
    let md_default = &yarn_default.metadata;
    let af = md_default
        .get("llama.rope.scaling.attn_factor")
        .and_then(|v| v.as_f32())
        .unwrap();
    assert!(
        (af as f64 - expected_default).abs() < 1e-5,
        "{af} vs {expected_default}"
    );
    assert_eq!(
        md_default
            .get("llama.rope.scaling.yarn_log_multiplier")
            .and_then(|v| v.as_f32()),
        Some(1.0)
    );

    let yarn_ratio = parse_mut("cfg-yarn-mscale", &|c| {
        c["rope_scaling"] =
            json!({"rope_type": "yarn", "factor": 4.0, "mscale": 2.0, "mscale_all_dim": 1.0});
    })
    .unwrap();
    let expected_ratio = (1.0f64 + 0.1 * 2.0 * 4.0f64.ln()) / (1.0 + 0.1 * 4.0f64.ln());
    match yarn_ratio.rope_scaling {
        HfRopeScaling::Yarn {
            attn_factor: Some(a),
            log_multiplier,
            ..
        } => {
            assert!(
                (a as f64 - expected_ratio).abs() < 1e-6,
                "{a} vs {expected_ratio}"
            );
            assert_eq!(log_multiplier, 2.0);
        }
        other => panic!("expected yarn scaling, got {other:?}"),
    }
    // mscale_all_dim alone (mscale absent/falsy) falls back to the default.
    let yarn_only_all = parse_mut("cfg-yarn-all-dim", &|c| {
        c["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0, "mscale_all_dim": 1.0});
    })
    .unwrap();
    match yarn_only_all.rope_scaling {
        HfRopeScaling::Yarn {
            attn_factor: Some(a),
            ..
        } => {
            assert!(
                (a as f64 - expected_default).abs() < 1e-6,
                "{a} vs {expected_default}"
            );
        }
        other => panic!("expected yarn scaling, got {other:?}"),
    }
    let err = parse_mut("cfg-yarn-truncate", &|c| {
        c["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0, "truncate": false});
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedFormat { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("truncate"), "{err}");

    // Supported rope scaling mappings.
    let linear = parse_mut("cfg-linear", &|c| {
        c["rope_scaling"] = json!({"rope_type": "linear", "factor": 2.0});
    })
    .unwrap();
    assert_eq!(linear.rope_scaling, HfRopeScaling::Linear { factor: 2.0 });
    assert_eq!(
        linear
            .metadata
            .get("llama.rope.scaling.type")
            .and_then(|v| v.as_str()),
        Some("linear")
    );
    assert_eq!(
        linear
            .metadata
            .get("llama.rope.scaling.factor")
            .and_then(|v| v.as_f32()),
        Some(2.0)
    );
    let yarn = parse_mut("cfg-yarn", &|c| {
        c["rope_scaling"] = json!({
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 64,
            "beta_slow": 2,
            "attention_factor": 1.5,
            "mscale": 0.75
        });
    })
    .unwrap();
    assert_eq!(
        yarn.rope_scaling,
        HfRopeScaling::Yarn {
            factor: 4.0,
            original_context_length: 4096,
            beta_fast: 64.0,
            beta_slow: 2.0,
            log_multiplier: 0.75,
            attn_factor: Some(1.5),
        }
    );
    let md = &yarn.metadata;
    assert_eq!(
        md.get("llama.rope.scaling.original_context_length")
            .and_then(|v| v.as_u64()),
        Some(4096)
    );
    assert_eq!(
        md.get("llama.rope.scaling.yarn_beta_fast")
            .and_then(|v| v.as_f32()),
        Some(64.0)
    );
    assert_eq!(
        md.get("llama.rope.scaling.yarn_beta_slow")
            .and_then(|v| v.as_f32()),
        Some(2.0)
    );
    assert_eq!(
        md.get("llama.rope.scaling.attn_factor")
            .and_then(|v| v.as_f32()),
        Some(1.5)
    );
    assert_eq!(
        md.get("llama.rope.scaling.yarn_log_multiplier")
            .and_then(|v| v.as_f32()),
        Some(0.75)
    );

    // Partial rotary factor.
    let partial = parse_mut("cfg-partial", &|c| {
        c["partial_rotary_factor"] = json!(0.5);
    })
    .unwrap();
    assert_eq!(partial.rope_dim, 4);
    assert_eq!(
        partial
            .metadata
            .get("llama.rope.dimension_count")
            .and_then(|v| v.as_u64()),
        Some(4)
    );
    let err = parse_mut("cfg-partial-bad", &|c| {
        c["partial_rotary_factor"] = json!(0.3);
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::UnsupportedFormat { .. }));

    // hidden_act / mlp_bias.
    let err = parse_mut("cfg-act", &|c| {
        c["hidden_act"] = json!("gelu");
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::UnsupportedFormat { .. }));
    let err = parse_mut("cfg-mlpbias", &|c| {
        c["mlp_bias"] = json!(true);
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::UnsupportedFormat { .. }));

    // Qwen3MoE shared experts / sparse step / dense expert declarations.
    let err = parse_mut("cfg-shared", &|c| {
        c["model_type"] = json!("qwen3_moe");
        c["architectures"] = json!(["Qwen3MoeForCausalLM"]);
        c["num_experts"] = json!(4);
        c["num_experts_per_tok"] = json!(2);
        c["moe_intermediate_size"] = json!(8);
        c["norm_topk_prob"] = json!(true);
        c["shared_expert_intermediate_size"] = json!(16);
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::UnsupportedFormat { .. }));
    assert!(err.to_string().contains("shared"), "{err}");

    let err = parse_mut("cfg-sparse-step", &|c| {
        c["model_type"] = json!("qwen3_moe");
        c["architectures"] = json!(["Qwen3MoeForCausalLM"]);
        c["num_experts"] = json!(4);
        c["num_experts_per_tok"] = json!(2);
        c["moe_intermediate_size"] = json!(8);
        c["norm_topk_prob"] = json!(true);
        c["decoder_sparse_step"] = json!(2);
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::UnsupportedFormat { .. }));

    let err = parse_mut("cfg-dense-experts", &|c| {
        c["num_experts"] = json!(4);
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::UnsupportedFormat { .. }));

    let err = parse_mut("cfg-topk", &|c| {
        c["model_type"] = json!("mixtral");
        c["architectures"] = json!(["MixtralForCausalLM"]);
        c["num_local_experts"] = json!(4);
        c["num_experts_per_tok"] = json!(5);
        c["intermediate_size"] = json!(8);
    })
    .unwrap_err();
    assert!(matches!(err, FormatError::InvalidConfig { .. }));
    assert!(err.to_string().contains("num_experts_per_tok"), "{err}");

    // Qwen3MoE requires norm_topk_prob=true because the engine always
    // renormalizes selected top-k expert weights.
    let qwen3moe_base = |c: &mut Json| {
        c["model_type"] = json!("qwen3_moe");
        c["architectures"] = json!(["Qwen3MoeForCausalLM"]);
        c["num_experts"] = json!(4);
        c["num_experts_per_tok"] = json!(2);
        c["moe_intermediate_size"] = json!(8);
    };
    let err = parse_mut("cfg-normtopk-missing", &|c| qwen3moe_base(c)).unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedFormat { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("norm_topk_prob"), "{err}");
    let err = parse_mut("cfg-normtopk-false", &|c| {
        qwen3moe_base(c);
        c["norm_topk_prob"] = json!(false);
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedFormat { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("norm_topk_prob"), "{err}");
    let ok = parse_mut("cfg-normtopk-true", &|c| {
        qwen3moe_base(c);
        c["norm_topk_prob"] = json!(true);
    })
    .unwrap();
    assert_eq!(ok.arch, "qwen3moe");
    assert_eq!(ok.n_expert, 4);
    // Mixtral routing is unaffected and does not require norm_topk_prob.
    let mixtral = parse_mut("cfg-mixtral-no-normtopk", &|c| {
        c["model_type"] = json!("mixtral");
        c["architectures"] = json!(["MixtralForCausalLM"]);
        c["num_local_experts"] = json!(4);
        c["num_experts_per_tok"] = json!(2);
        c["intermediate_size"] = json!(8);
    })
    .unwrap();
    assert_eq!(mixtral.arch, "mixtral");

    // Optional logit scale/softcap + config token IDs parse.
    let with_scale = parse_mut("cfg-scale", &|c| {
        c["logit_scale"] = json!(0.5);
        c["final_logit_softcapping"] = json!(30.0);
        c["eos_token_id"] = json!([257, 258]);
        c["bos_token_id"] = json!(255);
        c["pad_token_id"] = json!(254);
    })
    .unwrap();
    assert_eq!(with_scale.logit_scale, Some(0.5));
    assert_eq!(with_scale.final_logit_softcapping, Some(30.0));
    assert_eq!(with_scale.eos_token_ids, vec![257, 258]);
    assert_eq!(with_scale.bos_token_id, Some(255));
    assert_eq!(with_scale.pad_token_id, Some(254));
    assert_eq!(
        with_scale
            .metadata
            .get("llama.logit_scale")
            .and_then(|v| v.as_f32()),
        Some(0.5)
    );
    assert_eq!(
        with_scale
            .metadata
            .get("llama.final_logit_softcapping")
            .and_then(|v| v.as_f32()),
        Some(30.0)
    );

    // Missing config.json.
    let dir = temp_dir("cfg-none");
    assert!(matches!(
        load_config(&dir).unwrap_err(),
        FormatError::MissingConfig { .. }
    ));
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Tensor mapping
// ---------------------------------------------------------------------------

#[test]
fn dense_hf_maps_zero_copy_to_virtual_gguf() {
    let dir = write_tiny_dense_hf_dir("dense-qwen2", "F32");
    // Analyze first to assert every dense tensor is zero-copy.
    let model = loki_formats::SafeTensorsModel::open(&dir).unwrap();
    let analysis = loki_formats::synthesize::analyze_hf(&model).unwrap();
    assert_eq!(analysis.materialized_bytes, 0);
    assert!(analysis.plan.tensors.iter().all(|t| !t.data.is_copy()));
    assert!(!analysis.plan.tied_output);
    let names: std::collections::BTreeSet<&str> = analysis
        .plan
        .tensors
        .iter()
        .map(|t| t.name.as_str())
        .collect();
    for expected in [
        "token_embd.weight",
        "output_norm.weight",
        "output.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.attn_q.bias",
        "blk.0.attn_k.bias",
        "blk.0.attn_v.bias",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.1.ffn_down.weight",
    ] {
        assert!(names.contains(expected), "missing {expected} in {names:?}");
    }
    drop(model);

    let opened = open_model(&dir).unwrap();
    assert_eq!(opened.format, ModelFormat::SafeTensors);
    assert!(opened.is_dir);
    assert_eq!(opened.format_label(), "hf-dir");
    assert_eq!(opened.materialized_bytes, 0);
    assert!(opened.gguf.is_virtual());
    let g = &opened.gguf;
    assert_eq!(g.architecture(), Some("qwen2"));
    assert_eq!(g.get_str("general.name"), Some("tiny-test"));
    assert_eq!(g.get_str("general.source_format"), Some("safetensors"));
    assert_eq!(g.get_str("tokenizer.ggml.model"), Some("gpt2"));
    assert_eq!(g.get_str("tokenizer.ggml.pre"), Some("gpt2"));
    assert_eq!(g.tensor("token_embd.weight").unwrap().dims, vec![16, 259]);
    assert_eq!(g.tensor("output.weight").unwrap().dims, vec![16, 259]);
    assert_eq!(g.tensor("blk.0.attn_q.weight").unwrap().dims, vec![16, 16]);
    assert_eq!(g.tensor("blk.0.attn_k.weight").unwrap().dims, vec![16, 8]);
    assert_eq!(g.tensor("blk.0.attn_v.weight").unwrap().dims, vec![16, 8]);
    assert_eq!(
        g.tensor("blk.0.attn_output.weight").unwrap().dims,
        vec![16, 16]
    );
    assert_eq!(g.tensor("blk.0.attn_q.bias").unwrap().dims, vec![16]);
    assert_eq!(
        g.tensor("blk.0.ffn_gate.weight").unwrap().dims,
        vec![16, 32]
    );
    assert_eq!(
        g.tensor("blk.0.ffn_down.weight").unwrap().dims,
        vec![32, 16]
    );
    assert_eq!(g.tensor("blk.0.attn_q.weight").unwrap().ty, GgmlType::F32);
    // GGUF dims [in, out] but bytes identical to HF [out, in] row-major.
    let q_bytes = g.tensor_bytes("blk.0.attn_q.weight").unwrap();
    assert_eq!(q_bytes.len(), 16 * 16 * 4);
    // Tokenizer metadata produces equivalent tokenizer to the tokenizer.json source.
    let tok = Tokenizer::from_gguf(g).unwrap();
    assert_eq!(tok.vocab_size(), 259);
    assert_eq!(tok.eos_token_id(), Some(256));
    assert_eq!(tok.bos_token_id(), None);
    let ids = tok.encode("hi");
    assert_eq!(ids.len(), 2);
    // Chat template round-trips.
    assert!(g
        .get_str("tokenizer.chat_template")
        .unwrap()
        .contains("<|im_start|>"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn prefix_schemes_and_ignored_rotary_tensors() {
    let base_cfg = {
        let mut c = tiny_config("llama", "LlamaForCausalLM");
        c["tie_word_embeddings"] = json!(false);
        c
    };
    // Reuse the dense fixture's tensor payloads but rename for each scheme.
    let src_dir = write_tiny_dense_hf_dir("scheme-src", "F32");
    let f = loki_formats::SafeTensorsFile::open(&src_dir.join("model.safetensors")).unwrap();
    let base_tensors: Vec<StTensor> = f
        .tensors()
        .iter()
        .map(|t| {
            StTensor::new(
                t.name.clone(),
                t.dtype.name(),
                &t.shape,
                f.bytes_of(t).unwrap().to_vec(),
            )
        })
        .collect();
    let _ = fs::remove_dir_all(&src_dir);

    for (tag, rename) in [
        (
            "scheme-model",
            Box::new(|n: &str| n.to_string()) as Box<dyn Fn(&str) -> String>,
        ),
        (
            "scheme-bare",
            Box::new(|n: &str| n.strip_prefix("model.").unwrap_or(n).to_string()),
        ),
        (
            "scheme-wrapper",
            Box::new(|n: &str| {
                if n == "lm_head.weight" {
                    "language_model.lm_head.weight".to_string()
                } else {
                    format!("language_model.{n}")
                }
            }),
        ),
    ] {
        let dir = temp_dir(tag);
        write_file(
            &dir,
            "config.json",
            serde_json::to_string(&base_cfg).unwrap().as_bytes(),
        );
        let (tok, _) = tiny_tokenizer_json();
        write_file(&dir, "tokenizer.json", &tok);
        let mut tensors: Vec<StTensor> = base_tensors
            .iter()
            .map(|t| StTensor::new(rename(&t.name), &t.dtype, &t.shape, t.data.clone()))
            .collect();
        // Rotary caches are ignored under any scheme.
        tensors.push(StTensor::new(
            rename("model.layers.0.self_attn.rotary_emb.inv_freq"),
            "F32",
            &[4],
            vec![0u8; 16],
        ));
        write_safetensors(&dir.join("model.safetensors"), &tensors);
        let opened = open_model(&dir).unwrap_or_else(|e| panic!("{tag}: {e}"));
        assert_eq!(opened.materialized_bytes, 0, "{tag}");
        assert_eq!(
            opened.gguf.tensor("token_embd.weight").unwrap().dims,
            vec![16, 259]
        );
        assert_eq!(
            opened.gguf.tensor("blk.1.ffn_gate.weight").unwrap().dims,
            vec![16, 32]
        );
        assert!(opened.gguf.tensor("rotary_emb.inv_freq").is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    // Mixed prefix schemes are rejected.
    let dir = temp_dir("scheme-mixed");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&base_cfg).unwrap().as_bytes(),
    );
    let (tok, _) = tiny_tokenizer_json();
    write_file(&dir, "tokenizer.json", &tok);
    let mut mixed = base_tensors.clone();
    mixed[0].name = "embed_tokens.weight".to_string(); // bare, while others are model.-prefixed
    write_safetensors(&dir.join("model.safetensors"), &mixed);
    let err = open_model(&dir).unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedLayout { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("mixed prefix"), "{err}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dense_mapping_errors_tie_prequant_unknown_and_shapes() {
    let make =
        |tag: &str, mutate: &dyn Fn(&mut Vec<StTensor>, &mut Json)| -> (std::path::PathBuf, Json) {
            let dir = write_tiny_dense_hf_dir(tag, "F32");
            let mut cfg: Json =
                serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
            // Load existing tensors and transform.
            let f = loki_formats::SafeTensorsFile::open(&dir.join("model.safetensors")).unwrap();
            let mut tensors: Vec<StTensor> = f
                .tensors()
                .iter()
                .map(|t| {
                    StTensor::new(
                        t.name.clone(),
                        t.dtype.name(),
                        &t.shape,
                        f.bytes_of(t).unwrap().to_vec(),
                    )
                })
                .collect();
            drop(f);
            mutate(&mut tensors, &mut cfg);
            write_file(
                &dir,
                "config.json",
                serde_json::to_string(&cfg).unwrap().as_bytes(),
            );
            write_safetensors(&dir.join("model.safetensors"), &tensors);
            (dir, cfg)
        };

    // Unknown tensor name.
    let (dir, _) = make("dense-unknown", &|t, _| {
        t.push(StTensor::new(
            "model.layers.0.extra.weight",
            "F32",
            &[1],
            vec![0u8; 4],
        ));
    });
    let err = open_model(&dir).unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedLayout { .. }),
        "{err:?}"
    );
    assert!(
        err.to_string().contains("model.layers.0.extra.weight"),
        "{err}"
    );
    let _ = fs::remove_dir_all(&dir);

    // Shared expert / router bias / sink give feature-specific errors.
    for (tag, name) in [
        (
            "dense-shared",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
        ),
        ("dense-gatebias", "model.layers.0.mlp.gate.bias"),
        ("dense-sinks", "model.layers.0.self_attn.sinks"),
    ] {
        let (dir, _) = make(tag, &|t, _| {
            t.push(StTensor::new(name, "F32", &[16], vec![0u8; 64]));
        });
        let err = open_model(&dir).unwrap_err();
        assert!(
            matches!(err, FormatError::UnsupportedFormat { .. }),
            "{tag}: {err:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    // Missing required tensor.
    let (dir, _) = make("dense-missing", &|t, _| {
        t.retain(|x| x.name != "model.layers.1.mlp.down_proj.weight");
    });
    let err = open_model(&dir).unwrap_err();
    assert!(
        matches!(err, FormatError::MissingTensor(ref n) if n == "blk.1.ffn_down.weight"),
        "{err:?}"
    );
    let _ = fs::remove_dir_all(&dir);

    // Wrong shape.
    let (dir, _) = make("dense-shape", &|t, _| {
        for x in t.iter_mut() {
            if x.name == "model.layers.0.self_attn.q_proj.weight" {
                x.shape = vec![8, 16];
                x.data.truncate(8 * 16 * 4);
            }
        }
    });
    let err = open_model(&dir).unwrap_err();
    assert!(matches!(err, FormatError::CorruptTensor { .. }), "{err:?}");
    assert!(err.to_string().contains("shape"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Unsupported dtype on a mapped tensor.
    let (dir, _) = make("dense-u8", &|t, _| {
        for x in t.iter_mut() {
            if x.name == "model.layers.0.input_layernorm.weight" {
                x.dtype = "U8".into();
                x.data = vec![1u8; 16];
            }
        }
    });
    let err = open_model(&dir).unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedDType { .. }),
        "{err:?}"
    );
    let _ = fs::remove_dir_all(&dir);

    // tie_word_embeddings=true ignores lm_head (with shape check) and
    // ties the output head with a warning.
    let (dir, _) = make("dense-tied", &|_, cfg| {
        cfg["tie_word_embeddings"] = json!(true);
    });
    let opened = open_model(&dir).unwrap();
    assert!(opened.gguf.tensor("output.weight").is_none());
    assert!(
        opened
            .warnings
            .iter()
            .any(|w| w.contains("tie_word_embeddings")),
        "{:?}",
        opened.warnings
    );
    assert!(
        opened.warnings.iter().any(|w| w.contains("lm_head.weight")),
        "{:?}",
        opened.warnings
    );
    let _ = fs::remove_dir_all(&dir);

    let (dir, _) = make("dense-tied-badshape", &|t, cfg| {
        cfg["tie_word_embeddings"] = json!(true);
        for x in t.iter_mut() {
            if x.name == "lm_head.weight" {
                x.shape = vec![16, 259]; // transposed/incorrect
            }
        }
    });
    let err = open_model(&dir).unwrap_err();
    assert!(matches!(err, FormatError::CorruptTensor { .. }), "{err:?}");
    let _ = fs::remove_dir_all(&dir);

    // Missing lm_head with tie_word_embeddings=false warns and ties output.
    let (dir, _) = make("dense-nohead", &|t, _| {
        t.retain(|x| x.name != "lm_head.weight");
    });
    let opened = open_model(&dir).unwrap();
    assert!(opened.gguf.tensor("output.weight").is_none());
    assert!(
        opened.warnings.iter().any(|w| w.contains("lm_head.weight")),
        "{:?}",
        opened.warnings
    );
    let _ = fs::remove_dir_all(&dir);

    // Pre-quantized suffix rejects even when the tensor is unknown otherwise.
    let (dir, _) = make("dense-scales", &|t, _| {
        t.push(StTensor::new(
            "model.layers.0.mlp.down_proj.weight_scale",
            "F32",
            &[1],
            vec![0u8; 4],
        ));
    });
    let err = open_model(&dir).unwrap_err();
    assert!(matches!(err, FormatError::PreQuantized { .. }), "{err:?}");
    let _ = fs::remove_dir_all(&dir);

    // Sharded + HF directory path works (2 shards with an index).
    let dir = write_tiny_dense_hf_dir("dense-sharded", "F32");
    let f = loki_formats::SafeTensorsFile::open(&dir.join("model.safetensors")).unwrap();
    let all: Vec<StTensor> = f
        .tensors()
        .iter()
        .map(|t| {
            StTensor::new(
                t.name.clone(),
                t.dtype.name(),
                &t.shape,
                f.bytes_of(t).unwrap().to_vec(),
            )
        })
        .collect();
    let total_bytes: u64 = all.iter().map(|t| t.data.len() as u64).sum();
    drop(f);
    fs::remove_file(dir.join("model.safetensors")).unwrap();
    let mid = all.len() / 2;
    let shard1 = "model-00001-of-00002.safetensors";
    let shard2 = "model-00002-of-00002.safetensors";
    write_safetensors(&dir.join(shard1), &all[..mid]);
    write_safetensors(&dir.join(shard2), &all[mid..]);
    let mut weight_map = serde_json::Map::new();
    for t in &all[..mid] {
        weight_map.insert(t.name.clone(), json!(shard1));
    }
    for t in &all[mid..] {
        weight_map.insert(t.name.clone(), json!(shard2));
    }
    let index = json!({"metadata": {"total_size": total_bytes}, "weight_map": weight_map});
    write_file(
        &dir,
        "model.safetensors.index.json",
        serde_json::to_string(&index).unwrap().as_bytes(),
    );
    let opened = open_model(&dir).unwrap();
    assert_eq!(opened.materialized_bytes, 0);
    assert_eq!(
        opened.gguf.tensor("token_embd.weight").unwrap().dims,
        vec![16, 259]
    );
    assert_eq!(
        opened.gguf.tensor("blk.1.ffn_down.weight").unwrap().dims,
        vec![32, 16]
    );
    let report = inspect(&dir).unwrap();
    assert_eq!(report.format, "hf-dir");
    assert_eq!(report.container, "safetensors-sharded");
    assert_eq!(report.shards.len(), 2);
    assert!(report.loadable);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn moe_interleaved_materializes_and_stacked_or_fused_variants() {
    // Interleaved per-expert tensors force copies and honor the budget.
    let (dir, needed) = write_tiny_qwen3moe_interleaved("moe-interleaved");
    let model = loki_formats::SafeTensorsModel::open(&dir).unwrap();
    let analysis = loki_formats::synthesize::analyze_hf(&model).unwrap();
    assert_eq!(analysis.materialized_bytes, needed);
    let gate = analysis
        .plan
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
        .unwrap();
    assert_eq!(gate.dims, vec![16, 8, 4]);
    assert!(gate.data.is_copy());
    assert_eq!(gate.byte_len, 4 * 8 * 16 * 4);
    assert!(matches!(gate.ty, GgmlType::F32));
    // Budget 0 rejected with MaterializationRequired carrying needed/budget.
    let err = open_model_with(
        &dir,
        &OpenOptions {
            max_materialize_bytes: 0,
        },
    )
    .unwrap_err();
    match err {
        FormatError::MaterializationRequired { needed: n, budget } => {
            assert_eq!(n, needed);
            assert_eq!(budget, 0);
        }
        other => panic!("expected MaterializationRequired, got {other:?}"),
    }
    assert!(err.to_string().contains("--max-materialize-mib"), "{err}");
    assert!(
        err.to_string().contains("loki convert") && err.to_string().contains("-o model.gguf"),
        "{err}"
    );
    // Sufficient budget succeeds and copies expert data in expert order.
    let opened = open_model_with(
        &dir,
        &OpenOptions {
            max_materialize_bytes: needed,
        },
    )
    .unwrap();
    assert_eq!(opened.materialized_bytes, needed);
    let g = &opened.gguf;
    assert_eq!(g.architecture(), Some("qwen3moe"));
    let gate_bytes = g.tensor_bytes("blk.0.ffn_gate_exps.weight").unwrap();
    assert_eq!(gate_bytes.len() as u64, needed / 6);
    assert_eq!(
        g.tensor("blk.0.ffn_gate_inp.weight").unwrap().dims,
        vec![16, 4]
    );
    assert_eq!(g.tensor("blk.0.attn_q_norm.weight").unwrap().dims, vec![8]);
    // Verify stacked bytes equal per-expert source tensors concatenated in expert order.
    let model = loki_formats::SafeTensorsModel::open(&dir).unwrap();
    let mut expected = Vec::new();
    for e in 0..4 {
        let (shard, info) = model
            .tensor(&format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"))
            .unwrap();
        expected.extend_from_slice(model.bytes_of(shard, info).unwrap());
    }
    assert_eq!(gate_bytes, &expected[..]);
    let _ = fs::remove_dir_all(&dir);

    // Adjacent per-expert tensors coalesce into a single zero-copy range.
    let dir = temp_dir("moe-adjacent");
    let mut cfg = tiny_config("qwen3_moe", "Qwen3MoeForCausalLM");
    cfg["num_experts"] = json!(4);
    cfg["num_experts_per_tok"] = json!(2);
    cfg["moe_intermediate_size"] = json!(8);
    cfg["norm_topk_prob"] = json!(true);
    cfg["eos_token_id"] = json!(256);
    write_config(&dir, &cfg);
    let (tok, _) = tiny_tokenizer_json();
    write_file(&dir, "tokenizer.json", &tok);
    let e = 16usize;
    let vocab = 259usize;
    let q_dim = 16usize;
    let kv_dim = 8usize;
    let ff = 8usize;
    let ne = 4usize;
    let mut tensors = Vec::new();
    let mut seed = 1usize;
    let mut vals = |n: usize| -> Vec<f32> {
        let out: Vec<f32> = (0..n)
            .map(|i| (((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0) * 0.01)
            .collect();
        seed += 1;
        out
    };
    let add = |tensors: &mut Vec<StTensor>, name: String, shape: &[u64], values: Vec<f32>| {
        tensors.push(StTensor::f32(name, shape, &values));
    };
    add(
        &mut tensors,
        "model.embed_tokens.weight".into(),
        &[vocab as u64, e as u64],
        vals(e * vocab),
    );
    add(
        &mut tensors,
        "model.norm.weight".into(),
        &[e as u64],
        vec![1.0; e],
    );
    add(
        &mut tensors,
        "lm_head.weight".into(),
        &[vocab as u64, e as u64],
        vals(e * vocab),
    );
    for l in 0..2 {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        add(
            &mut tensors,
            p("input_layernorm.weight"),
            &[e as u64],
            vec![1.0; e],
        );
        add(
            &mut tensors,
            p("post_attention_layernorm.weight"),
            &[e as u64],
            vec![1.0; e],
        );
        add(
            &mut tensors,
            p("self_attn.q_proj.weight"),
            &[q_dim as u64, e as u64],
            vals(q_dim * e),
        );
        add(
            &mut tensors,
            p("self_attn.k_proj.weight"),
            &[kv_dim as u64, e as u64],
            vals(kv_dim * e),
        );
        add(
            &mut tensors,
            p("self_attn.v_proj.weight"),
            &[kv_dim as u64, e as u64],
            vals(kv_dim * e),
        );
        add(
            &mut tensors,
            p("self_attn.o_proj.weight"),
            &[e as u64, q_dim as u64],
            vals(e * q_dim),
        );
        add(
            &mut tensors,
            p("mlp.gate.weight"),
            &[ne as u64, e as u64],
            vals(ne * e),
        );
        // Group all experts of each projection contiguously.
        for proj in ["gate_proj", "up_proj"] {
            for expert in 0..ne {
                add(
                    &mut tensors,
                    p(&format!("mlp.experts.{expert}.{proj}.weight")),
                    &[ff as u64, e as u64],
                    vals(ff * e),
                );
            }
        }
        // down_proj shape [H, ff]; group contiguously too.
        for expert in 0..ne {
            add(
                &mut tensors,
                p(&format!("mlp.experts.{expert}.down_proj.weight")),
                &[e as u64, ff as u64],
                vals(e * ff),
            );
        }
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
    let model = loki_formats::SafeTensorsModel::open(&dir).unwrap();
    let analysis = loki_formats::synthesize::analyze_hf(&model).unwrap();
    assert_eq!(
        analysis.materialized_bytes, 0,
        "adjacent experts should coalesce"
    );
    let gate = analysis
        .plan
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
        .unwrap();
    assert!(!gate.data.is_copy());
    assert_eq!(gate.dims, vec![16, 8, 4]);
    let opened = open_model_with(
        &dir,
        &OpenOptions {
            max_materialize_bytes: 0,
        },
    )
    .unwrap();
    assert_eq!(opened.materialized_bytes, 0);
    assert!(opened.gguf.tensor("blk.0.ffn_down_exps.weight").is_some());
    let _ = fs::remove_dir_all(&dir);

    // Stacked 3D expert tensors are zero-copy; fused gate_up_proj materializes.
    // Layouts: 0 = stacked 3-D; 1 = fused `gate_up_proj.weight` + per-expert
    // down `.weight`; 2 = raw fused `gate_up_proj` + stacked raw `down_proj`
    // (Transformers v5 / VeOmni-style parameter names without `.weight`).
    for (tag, layout) in [
        ("moe-stacked3d", 0u8),
        ("moe-fused-gateup", 1),
        ("moe-fused-gateup-raw", 2),
    ] {
        let fused = layout != 0;
        let dir = temp_dir(tag);
        let mut cfg = tiny_config("qwen3_moe", "Qwen3MoeForCausalLM");
        cfg["num_experts"] = json!(4);
        cfg["num_experts_per_tok"] = json!(2);
        cfg["moe_intermediate_size"] = json!(8);
        cfg["norm_topk_prob"] = json!(true);
        cfg["eos_token_id"] = json!(256);
        write_config(&dir, &cfg);
        let (tok, _) = tiny_tokenizer_json();
        write_file(&dir, "tokenizer.json", &tok);
        let e = 16usize;
        let vocab = 259usize;
        let q_dim = 16usize;
        let kv_dim = 8usize;
        let ff = 8usize;
        let ne = 4usize;
        let mut tensors = Vec::new();
        let mut seed = 1usize;
        let mut vals = |n: usize| -> Vec<f32> {
            let out: Vec<f32> = (0..n)
                .map(|i| (((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0) * 0.01)
                .collect();
            seed += 1;
            out
        };
        let add = |tensors: &mut Vec<StTensor>, name: String, shape: &[u64], values: Vec<f32>| {
            tensors.push(StTensor::f32(name, shape, &values));
        };
        add(
            &mut tensors,
            "model.embed_tokens.weight".into(),
            &[vocab as u64, e as u64],
            vals(e * vocab),
        );
        add(
            &mut tensors,
            "model.norm.weight".into(),
            &[e as u64],
            vec![1.0; e],
        );
        add(
            &mut tensors,
            "lm_head.weight".into(),
            &[vocab as u64, e as u64],
            vals(e * vocab),
        );
        for l in 0..2 {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            add(
                &mut tensors,
                p("input_layernorm.weight"),
                &[e as u64],
                vec![1.0; e],
            );
            add(
                &mut tensors,
                p("post_attention_layernorm.weight"),
                &[e as u64],
                vec![1.0; e],
            );
            add(
                &mut tensors,
                p("self_attn.q_proj.weight"),
                &[q_dim as u64, e as u64],
                vals(q_dim * e),
            );
            add(
                &mut tensors,
                p("self_attn.k_proj.weight"),
                &[kv_dim as u64, e as u64],
                vals(kv_dim * e),
            );
            add(
                &mut tensors,
                p("self_attn.v_proj.weight"),
                &[kv_dim as u64, e as u64],
                vals(kv_dim * e),
            );
            add(
                &mut tensors,
                p("self_attn.o_proj.weight"),
                &[e as u64, q_dim as u64],
                vals(e * q_dim),
            );
            add(
                &mut tensors,
                p("mlp.gate.weight"),
                &[ne as u64, e as u64],
                vals(ne * e),
            );
            if fused {
                // [E, 2*ff, H] gate rows then up rows per expert.
                let gu_key = if layout == 1 {
                    "mlp.experts.gate_up_proj.weight"
                } else {
                    "mlp.experts.gate_up_proj"
                };
                add(
                    &mut tensors,
                    p(gu_key),
                    &[ne as u64, 2 * ff as u64, e as u64],
                    vals(ne * 2 * ff * e),
                );
                if layout == 2 {
                    // Raw stacked down parameter without `.weight`.
                    add(
                        &mut tensors,
                        p("mlp.experts.down_proj"),
                        &[ne as u64, e as u64, ff as u64],
                        vals(ne * e * ff),
                    );
                } else {
                    for expert in 0..ne {
                        add(
                            &mut tensors,
                            p(&format!("mlp.experts.{expert}.down_proj.weight")),
                            &[e as u64, ff as u64],
                            vals(e * ff),
                        );
                    }
                }
            } else {
                add(
                    &mut tensors,
                    p("mlp.experts.gate_proj.weight"),
                    &[ne as u64, ff as u64, e as u64],
                    vals(ne * ff * e),
                );
                add(
                    &mut tensors,
                    p("mlp.experts.up_proj.weight"),
                    &[ne as u64, ff as u64, e as u64],
                    vals(ne * ff * e),
                );
                add(
                    &mut tensors,
                    p("mlp.experts.down_proj.weight"),
                    &[ne as u64, e as u64, ff as u64],
                    vals(ne * e * ff),
                );
            }
        }
        write_safetensors(&dir.join("model.safetensors"), &tensors);
        let model = loki_formats::SafeTensorsModel::open(&dir).unwrap();
        let analysis = loki_formats::synthesize::analyze_hf(&model).unwrap();
        if fused {
            // Two layers x (gate + up) x E x ff x H x 4 bytes.
            let expected = 2u64 * 2 * ne as u64 * ff as u64 * e as u64 * 4;
            assert_eq!(analysis.materialized_bytes, expected, "{tag}");
            assert!(analysis
                .plan
                .tensors
                .iter()
                .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
                .unwrap()
                .data
                .is_copy());
            assert!(
                analysis
                    .plan
                    .tensors
                    .iter()
                    .find(|t| t.name == "blk.0.ffn_down_exps.weight")
                    .unwrap()
                    .data
                    .is_copy()
                    == false
            );
        } else {
            assert_eq!(analysis.materialized_bytes, 0, "{tag}");
            let gate = analysis
                .plan
                .tensors
                .iter()
                .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
                .unwrap();
            assert_eq!(gate.dims, vec![16, 8, 4]);
            assert!(!gate.data.is_copy());
            let down = analysis
                .plan
                .tensors
                .iter()
                .find(|t| t.name == "blk.0.ffn_down_exps.weight")
                .unwrap();
            assert_eq!(down.dims, vec![8, 16, 4]);
            assert!(!down.data.is_copy());
        }
        let opened = open_model(&dir).unwrap();
        let g = &opened.gguf;
        assert_eq!(
            g.tensor("blk.0.ffn_gate_exps.weight").unwrap().dims,
            vec![16, 8, 4]
        );
        assert_eq!(
            g.tensor("blk.0.ffn_up_exps.weight").unwrap().dims,
            vec![16, 8, 4]
        );
        assert_eq!(
            g.tensor("blk.0.ffn_down_exps.weight").unwrap().dims,
            vec![8, 16, 4]
        );
        if fused {
            // Check the gate/up split: first half of each expert's fused block is gate.
            let gate_bytes = g.tensor_bytes("blk.0.ffn_gate_exps.weight").unwrap();
            let up_bytes = g.tensor_bytes("blk.0.ffn_up_exps.weight").unwrap();
            let gu_key = if layout == 1 {
                "mlp.experts.gate_up_proj.weight"
            } else {
                "mlp.experts.gate_up_proj"
            };
            let fused_src = &model.tensor(&format!("model.layers.0.{gu_key}")).unwrap();
            let src_bytes = model.bytes_of(fused_src.0, fused_src.1).unwrap();
            let half_expert = ff * e * 4;
            let full_expert = 2 * half_expert;
            for expert in 0..ne {
                let base = expert * full_expert;
                assert_eq!(
                    &gate_bytes[expert * half_expert..(expert + 1) * half_expert],
                    &src_bytes[base..base + half_expert]
                );
                assert_eq!(
                    &up_bytes[expert * half_expert..(expert + 1) * half_expert],
                    &src_bytes[base + half_expert..base + full_expert]
                );
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    // Fused raw names reject ambiguous duplicates (`down_proj` and `.weight`,
    // or `gate_up_proj` and `.weight`).
    for (tag, extra_name, extra_shape, extra_len) in [
        (
            "moe-fused-dup-down",
            "mlp.experts.down_proj.weight",
            vec![4u64, 16, 8],
            4 * 16 * 8,
        ),
        (
            "moe-fused-dup-gateup",
            "mlp.experts.gate_up_proj.weight",
            vec![4u64, 16, 16],
            4 * 16 * 16,
        ),
    ] {
        let dir = temp_dir(tag);
        let mut cfg = tiny_config("qwen3_moe", "Qwen3MoeForCausalLM");
        cfg["num_experts"] = json!(4);
        cfg["num_experts_per_tok"] = json!(2);
        cfg["moe_intermediate_size"] = json!(8);
        cfg["norm_topk_prob"] = json!(true);
        cfg["eos_token_id"] = json!(256);
        write_config(&dir, &cfg);
        let (tok, _) = tiny_tokenizer_json();
        write_file(&dir, "tokenizer.json", &tok);
        let e = 16usize;
        let vocab = 259usize;
        let q_dim = 16usize;
        let kv_dim = 8usize;
        let ff = 8usize;
        let ne = 4usize;
        let mut tensors = Vec::new();
        let mut seed = 1usize;
        let mut vals = |n: usize| -> Vec<f32> {
            let out: Vec<f32> = (0..n)
                .map(|i| (((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0) * 0.01)
                .collect();
            seed += 1;
            out
        };
        let add = |tensors: &mut Vec<StTensor>, name: String, shape: &[u64], values: Vec<f32>| {
            tensors.push(StTensor::f32(name, shape, &values));
        };
        add(
            &mut tensors,
            "model.embed_tokens.weight".into(),
            &[vocab as u64, e as u64],
            vals(e * vocab),
        );
        add(
            &mut tensors,
            "model.norm.weight".into(),
            &[e as u64],
            vec![1.0; e],
        );
        add(
            &mut tensors,
            "lm_head.weight".into(),
            &[vocab as u64, e as u64],
            vals(e * vocab),
        );
        for l in 0..2 {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            add(
                &mut tensors,
                p("input_layernorm.weight"),
                &[e as u64],
                vec![1.0; e],
            );
            add(
                &mut tensors,
                p("post_attention_layernorm.weight"),
                &[e as u64],
                vec![1.0; e],
            );
            add(
                &mut tensors,
                p("self_attn.q_proj.weight"),
                &[q_dim as u64, e as u64],
                vals(q_dim * e),
            );
            add(
                &mut tensors,
                p("self_attn.k_proj.weight"),
                &[kv_dim as u64, e as u64],
                vals(kv_dim * e),
            );
            add(
                &mut tensors,
                p("self_attn.v_proj.weight"),
                &[kv_dim as u64, e as u64],
                vals(kv_dim * e),
            );
            add(
                &mut tensors,
                p("self_attn.o_proj.weight"),
                &[e as u64, q_dim as u64],
                vals(e * q_dim),
            );
            add(
                &mut tensors,
                p("mlp.gate.weight"),
                &[ne as u64, e as u64],
                vals(ne * e),
            );
            if l == 0 {
                // First (raw) fused pair.
                add(
                    &mut tensors,
                    p("mlp.experts.gate_up_proj"),
                    &[ne as u64, 2 * ff as u64, e as u64],
                    vals(ne * 2 * ff * e),
                );
                add(
                    &mut tensors,
                    p("mlp.experts.down_proj"),
                    &[ne as u64, e as u64, ff as u64],
                    vals(ne * e * ff),
                );
            }
            // Ambiguous duplicate name on the same layer as the raw fused pair.
            add(&mut tensors, p(extra_name), &extra_shape, vals(extra_len));
        }
        write_safetensors(&dir.join("model.safetensors"), &tensors);
        let err = open_model(&dir).unwrap_err();
        assert!(
            matches!(err, FormatError::UnsupportedLayout { .. }),
            "{tag}: {err:?}"
        );
        assert!(err.to_string().contains("both"), "{tag}: {err}");
        let _ = fs::remove_dir_all(&dir);
    }

    // Mixtral: w1=gate, w3=up, w2=down.
    let dir = temp_dir("moe-mixtral");
    let mut cfg = tiny_config("mixtral", "MixtralForCausalLM");
    cfg["num_local_experts"] = json!(4);
    cfg["num_experts_per_tok"] = json!(2);
    cfg["intermediate_size"] = json!(8);
    cfg["eos_token_id"] = json!(256);
    write_config(&dir, &cfg);
    let (tok, _) = tiny_tokenizer_json();
    write_file(&dir, "tokenizer.json", &tok);
    let e = 16usize;
    let vocab = 259usize;
    let q_dim = 16usize;
    let kv_dim = 8usize;
    let ff = 8usize;
    let ne = 4usize;
    let mut tensors = Vec::new();
    let mut seed = 1usize;
    let mut vals = |n: usize| -> Vec<f32> {
        let out: Vec<f32> = (0..n)
            .map(|i| (((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0) * 0.01)
            .collect();
        seed += 1;
        out
    };
    let add = |tensors: &mut Vec<StTensor>, name: String, shape: &[u64], values: Vec<f32>| {
        tensors.push(StTensor::f32(name, shape, &values));
    };
    add(
        &mut tensors,
        "model.embed_tokens.weight".into(),
        &[vocab as u64, e as u64],
        vals(e * vocab),
    );
    add(
        &mut tensors,
        "model.norm.weight".into(),
        &[e as u64],
        vec![1.0; e],
    );
    add(
        &mut tensors,
        "lm_head.weight".into(),
        &[vocab as u64, e as u64],
        vals(e * vocab),
    );
    for l in 0..2 {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        add(
            &mut tensors,
            p("input_layernorm.weight"),
            &[e as u64],
            vec![1.0; e],
        );
        add(
            &mut tensors,
            p("post_attention_layernorm.weight"),
            &[e as u64],
            vec![1.0; e],
        );
        add(
            &mut tensors,
            p("self_attn.q_proj.weight"),
            &[q_dim as u64, e as u64],
            vals(q_dim * e),
        );
        add(
            &mut tensors,
            p("self_attn.k_proj.weight"),
            &[kv_dim as u64, e as u64],
            vals(kv_dim * e),
        );
        add(
            &mut tensors,
            p("self_attn.v_proj.weight"),
            &[kv_dim as u64, e as u64],
            vals(kv_dim * e),
        );
        add(
            &mut tensors,
            p("self_attn.o_proj.weight"),
            &[e as u64, q_dim as u64],
            vals(e * q_dim),
        );
        add(
            &mut tensors,
            p("block_sparse_moe.gate.weight"),
            &[ne as u64, e as u64],
            vals(ne * e),
        );
        for proj in ["w1", "w3"] {
            for expert in 0..ne {
                add(
                    &mut tensors,
                    p(&format!("block_sparse_moe.experts.{expert}.{proj}.weight")),
                    &[ff as u64, e as u64],
                    vals(ff * e),
                );
            }
        }
        for expert in 0..ne {
            add(
                &mut tensors,
                p(&format!("block_sparse_moe.experts.{expert}.w2.weight")),
                &[e as u64, ff as u64],
                vals(e * ff),
            );
        }
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
    let opened = open_model_with(
        &dir,
        &OpenOptions {
            max_materialize_bytes: 0,
        },
    )
    .unwrap();
    assert_eq!(opened.materialized_bytes, 0);
    let g = &opened.gguf;
    assert_eq!(
        g.tensor("blk.0.ffn_gate_inp.weight").unwrap().dims,
        vec![16, 4]
    );
    assert_eq!(
        g.tensor("blk.0.ffn_gate_exps.weight").unwrap().dims,
        vec![16, 8, 4]
    );
    assert_eq!(
        g.tensor("blk.0.ffn_up_exps.weight").unwrap().dims,
        vec![16, 8, 4]
    );
    assert_eq!(
        g.tensor("blk.0.ffn_down_exps.weight").unwrap().dims,
        vec![8, 16, 4]
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Tokenizer synthesis
// ---------------------------------------------------------------------------

fn tokenizer_from_metadata(mut md: BTreeMap<String, Value>) -> Tokenizer {
    md.insert("general.architecture".into(), Value::String("llama".into()));
    let gguf = GgufFile::from_virtual(Vec::new(), md, Vec::new()).unwrap();
    Tokenizer::from_gguf(&gguf).unwrap()
}

fn write_tokenizer_dir(tok_json: &[u8], tok_cfg: &Json) -> std::path::PathBuf {
    let dir = temp_dir("tok");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("qwen2", "Qwen2ForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(&dir, "tokenizer.json", tok_json);
    write_file(
        &dir,
        "tokenizer_config.json",
        serde_json::to_string(tok_cfg).unwrap().as_bytes(),
    );
    dir
}

#[test]
fn tokenizer_json_bpe_merges_specials_and_chat_template() {
    // Base byte vocabulary + merge ("a","b") -> "ab" (id 256) + specials.
    let (tok_json, added) = tiny_bpe_tokenizer_json(
        &[("a", "b")],
        &[
            ("<|im_start|>", true),
            ("<|im_end|>", true),
            ("</s>", true),
            ("<pad>", false),
        ],
        byte_level_pre_tokenizer(),
    );
    assert_eq!(added, vec![257, 258, 259, 260]);
    let tok_cfg = json!({
        "bos_token": "<|im_start|>",
        "eos_token": {"content": "</s>"},
        "pad_token": "<pad>",
        "unk_token": null,
        "add_bos_token": true,
        "add_eos_token": false,
        "chat_template": "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}",
        "added_tokens_decoder": {
            "260": {"content": "<pad>", "special": false}
        }
    });
    let dir = write_tokenizer_dir(&tok_json, &tok_cfg);
    let cfg = load_config(&dir).unwrap();
    let synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
    assert_eq!(synth.kind.as_str(), "gpt2");
    assert_eq!(synth.pre_type.as_deref(), Some("gpt2"));
    assert_eq!(synth.vocab_size, 261);
    let md = synth.metadata.clone();
    assert_eq!(
        md.get("tokenizer.ggml.model").and_then(|v| v.as_str()),
        Some("gpt2")
    );
    assert_eq!(
        md.get("tokenizer.ggml.pre").and_then(|v| v.as_str()),
        Some("gpt2")
    );
    assert_eq!(
        md.get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64()),
        Some(257)
    );
    // write_tokenizer_dir's config.json sets eos_token_id=257; the tokenizer
    // EOS token (</s>=259) and config EOS id are unioned in deterministic order.
    let eos: Vec<u32> = md
        .get("tokenizer.ggml.eos_token_id")
        .unwrap()
        .as_array()
        .expect("multi-eos array")
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(eos, vec![259, 257]);
    assert_eq!(
        md.get("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u64()),
        Some(260)
    );
    assert!(md.get("tokenizer.ggml.unknown_token_id").is_none());
    assert_eq!(
        md.get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        md.get("tokenizer.ggml.add_eos_token")
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        md.get("tokenizer.ggml.add_space_prefix")
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        md.get("tokenizer.ggml.merges")
            .and_then(|v| v.as_string_array())
            .unwrap(),
        vec!["a b"]
    );
    assert!(md.get("tokenizer.ggml.scores").is_none());
    let chat = md
        .get("tokenizer.chat_template")
        .and_then(|v| v.as_str())
        .unwrap();
    assert!(chat.contains("{{ m['content'] }}"));

    let tok = tokenizer_from_metadata(md);
    assert_eq!(tok.kind(), loki_tokenizer::ModelKind::Bpe);
    assert_eq!(tok.pre_type(), "gpt2");
    assert_eq!(tok.vocab_size(), 261);
    // "ab" merges into token 256.
    assert_eq!(tok.encode_ordinary("ab"), vec![256]);
    // "cab" -> byte 'c' (99) then merged "ab" (256).
    assert_eq!(tok.encode_ordinary("cab"), vec![99, 256]);
    // Special tokens are parsed by encode_raw; non-special added token "<pad>" is
    // USER_DEFINED (4) and treated as special too.
    let with_special = tok.encode("<|im_start|>ab<|im_end|>");
    assert_eq!(with_special, vec![257, 256, 258]);
    assert_eq!(tok.token_type(257), Some(3));
    assert_eq!(tok.token_type(260), Some(4));
    // add_bos via encode_with_flags.
    assert_eq!(
        tok.encode_with_flags("a", false, true, false),
        vec![257, 97]
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tokenizer_pre_classification_and_rejections() {
    for (pre, expected) in [
        (byte_level_pre_tokenizer(), "gpt2"),
        (classic_gpt2_pre_tokenizer(), "gpt2"),
        (qwen2_pre_tokenizer(), "qwen2"),
        (llama3_pre_tokenizer(), "llama-bpe"),
        (qwen4_pre_tokenizer(), "qwen4"),
    ] {
        let (tok_json, _) = tiny_bpe_tokenizer_json(&[], &[], pre);
        let dir = write_tokenizer_dir(&tok_json, &json!({}));
        let cfg = load_config(&dir).unwrap();
        let synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
        assert_eq!(synth.pre_type.as_deref(), Some(expected));
        assert_eq!(
            synth
                .metadata
                .get("tokenizer.ggml.pre")
                .and_then(|v| v.as_str()),
            Some(expected)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    // Unknown regex is rejected rather than guessed.
    let (tok_json, _) = tiny_bpe_tokenizer_json(
        &[],
        &[],
        json!({
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": r"[A-Z]+|\d+"}, "behavior": "isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]
        }),
    );
    let dir = write_tokenizer_dir(&tok_json, &json!({}));
    let cfg = load_config(&dir).unwrap();
    let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedFormat { .. }),
        "{err:?}"
    );
    assert!(
        err.to_string().contains("unrecognized pre-tokenizer regex"),
        "{err}"
    );
    let _ = fs::remove_dir_all(&dir);

    // Unsupported pre-tokenizer component types / Split behaviors.
    for (tag, pre) in [
        ("meta", json!({"type": "Metaspace"})),
        (
            "split-removed",
            json!({"type": "Split", "pattern": {"Regex": r"\p{L}+"}, "behavior": "removed", "invert": false}),
        ),
        (
            "split-invert",
            json!({"type": "Split", "pattern": {"Regex": r"\p{L}+"}, "behavior": "isolated", "invert": true}),
        ),
        (
            "literal-split",
            json!({"type": "Split", "pattern": {"String": " "}, "behavior": "isolated", "invert": false}),
        ),
        ("none", Json::Null),
    ] {
        let (tok_json, _) = tiny_bpe_tokenizer_json(&[], &[], pre);
        let dir = write_tokenizer_dir(&tok_json, &json!({}));
        let cfg = load_config(&dir).unwrap();
        let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
        assert!(
            matches!(err, FormatError::UnsupportedFormat { .. }),
            "{tag}: {err:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    // Non-BPE model types are rejected clearly.
    for model_type in ["Unigram", "WordPiece", "WordLevel"] {
        let dir = temp_dir("tok-model-type");
        write_file(
            &dir,
            "config.json",
            serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
                .unwrap()
                .as_bytes(),
        );
        let doc = json!({
            "pre_tokenizer": {"type": "ByteLevel", "use_regex": true},
            "model": {"type": model_type, "vocab": {"a": 0}, "merges": []}
        });
        write_file(
            &dir,
            "tokenizer.json",
            serde_json::to_string(&doc).unwrap().as_bytes(),
        );
        let cfg = load_config(&dir).unwrap();
        let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
        assert!(
            matches!(err, FormatError::UnsupportedFormat { .. }),
            "{model_type}: {err:?}"
        );
        assert!(err.to_string().contains(model_type), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn tokenizer_gaps_collisions_and_added_tokens_sources() {
    // Vocabulary gap (missing id 1) -> clear error naming the gap.
    let dir = temp_dir("tok-gap");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    let doc = json!({
        "pre_tokenizer": {"type": "ByteLevel", "use_regex": true},
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 2}, "merges": []}
    });
    write_file(
        &dir,
        "tokenizer.json",
        serde_json::to_string(&doc).unwrap().as_bytes(),
    );
    let cfg = load_config(&dir).unwrap();
    let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
    assert!(
        matches!(err, FormatError::InvalidTokenizer { .. }),
        "{err:?}"
    );
    assert!(
        err.to_string().contains("gap") && err.to_string().contains('1'),
        "{err}"
    );
    let _ = fs::remove_dir_all(&dir);

    // Token id collision with different text.
    let doc = json!({
        "pre_tokenizer": {"type": "ByteLevel", "use_regex": true},
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 0}, "merges": []}
    });
    let dir = temp_dir("tok-collision");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(
        &dir,
        "tokenizer.json",
        serde_json::to_string(&doc).unwrap().as_bytes(),
    );
    let cfg = load_config(&dir).unwrap();
    let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
    assert!(
        matches!(err, FormatError::InvalidTokenizer { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("collision"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Same text at two ids is also a collision.
    let doc = json!({
        "pre_tokenizer": {"type": "ByteLevel", "use_regex": true},
        "model": {"type": "BPE", "vocab": {"a": 0, "a ": 1}, "merges": []}
    });
    let dir = temp_dir("tok-dup-text");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(
        &dir,
        "tokenizer.json",
        serde_json::to_string(&doc).unwrap().as_bytes(),
    );
    let cfg = load_config(&dir).unwrap();
    // Different strings -> no collision, but "a " contains a space; merges empty so fine.
    assert!(loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).is_ok());
    let _ = fs::remove_dir_all(&dir);

    // Merge referencing unknown token.
    let doc = json!({
        "pre_tokenizer": {"type": "ByteLevel", "use_regex": true},
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": ["a c"]}
    });
    let dir = temp_dir("tok-bad-merge");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(
        &dir,
        "tokenizer.json",
        serde_json::to_string(&doc).unwrap().as_bytes(),
    );
    let cfg = load_config(&dir).unwrap();
    let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
    assert!(
        matches!(err, FormatError::InvalidTokenizer { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("unknown token"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // tokenizer_config added_tokens_decoder and added_tokens.json can fill gaps
    // and extend the vocabulary; generation_config provides an eos fallback.
    let dir = temp_dir("tok-added");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    let doc = json!({
        "pre_tokenizer": {"type": "ByteLevel", "use_regex": true},
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}
    });
    write_file(
        &dir,
        "tokenizer.json",
        serde_json::to_string(&doc).unwrap().as_bytes(),
    );
    write_file(
        &dir,
        "tokenizer_config.json",
        br#"{"added_tokens_decoder":{"2":{"content":"<|special|>","special":true}},"bos_token":"a","pad_token":"b"}"#,
    );
    write_file(&dir, "added_tokens.json", br#"{"<|extra|>":3}"#);
    write_file(&dir, "generation_config.json", br#"{"eos_token_id": 2}"#);
    let cfg = load_config(&dir).unwrap();
    let synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
    assert_eq!(synth.vocab_size, 4);
    assert_eq!(synth.metadata.get("tokenizer.ggml.unknown_token_id"), None);
    assert_eq!(
        synth
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64()),
        Some(0)
    );
    assert_eq!(
        synth
            .metadata
            .get("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u64()),
        Some(1)
    );
    assert_eq!(
        synth
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64()),
        Some(2)
    );
    let toks = synth
        .metadata
        .get("tokenizer.ggml.tokens")
        .unwrap()
        .as_string_array()
        .unwrap();
    assert_eq!(toks, vec!["a", "b", "<|special|>", "<|extra|>"]);
    let types = synth
        .metadata
        .get("tokenizer.ggml.token_type")
        .unwrap()
        .as_i32_array()
        .unwrap();
    assert_eq!(types, vec![1, 1, 3, 4]);
    let tok = tokenizer_from_metadata(synth.metadata);
    assert_eq!(tok.encode("a<|special|>b<|extra|>"), vec![0, 2, 1, 3]);
    let _ = fs::remove_dir_all(&dir);

    // Missing tokenizer files.
    let dir = temp_dir("tok-missing");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(
        &dir,
        "tokenizer_config.json",
        br#"{"bos_token":"<s>","eos_token":"</s>"}"#,
    );
    let cfg = load_config(&dir).unwrap();
    let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
    assert!(
        matches!(err, FormatError::MissingTokenizer { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("tokenizer.json"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Chat template sources: array with "default", else first, else chat_template.jinja.
    let (tok_json, _) = tiny_bpe_tokenizer_json(&[], &[], byte_level_pre_tokenizer());
    let dir = write_tokenizer_dir(
        &tok_json,
        &json!({
            "chat_template": [
                {"name": "other", "template": "OTHER"},
                {"name": "default", "template": "DEFAULT {{ messages }}"}
            ]
        }),
    );
    let cfg = load_config(&dir).unwrap();
    let synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
    assert_eq!(
        synth
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str()),
        Some("DEFAULT {{ messages }}")
    );
    let _ = fs::remove_dir_all(&dir);
    let dir = write_tokenizer_dir(
        &tok_json,
        &json!({
            "chat_template": [{"name": "a", "template": "A"}, {"name": "b", "template": "B"}]
        }),
    );
    let cfg = load_config(&dir).unwrap();
    let synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
    assert_eq!(
        synth
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str()),
        Some("A")
    );
    let _ = fs::remove_dir_all(&dir);
    let dir = write_tokenizer_dir(&tok_json, &json!({}));
    write_file(
        &dir,
        "chat_template.jinja",
        b"{% for m in messages %}{{ m.content }}{% endfor %}",
    );
    let cfg = load_config(&dir).unwrap();
    let synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
    assert_eq!(
        synth
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str()),
        Some("{% for m in messages %}{{ m.content }}{% endfor %}")
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sentencepiece_tokenizer_model_bpe_and_rejections() {
    // BPE SentencePiece pieces: ▁ + h/e/l/o merges into ▁hello; byte fallback for z.
    let pieces = [
        ("<unk>", 0.0, 2u32),
        ("<s>", 0.0, 3),
        ("</s>", 0.0, 3),
        ("\u{2581}", 0.0, 1),
        ("\u{2581}h", 1.0, 1),
        ("\u{2581}he", 2.0, 1),
        ("\u{2581}hel", 3.0, 1),
        ("\u{2581}hell", 4.0, 1),
        ("\u{2581}hello", 5.0, 1),
        ("<0x7a>", 0.0, 5),
        ("<unused>", 0.0, 6),
    ];
    let model = build_tokenizer_model(&pieces, 2, true);
    let dir = temp_dir("tok-spm");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(&dir, "tokenizer.model", &model);
    write_file(
        &dir,
        "tokenizer_config.json",
        br#"{"bos_token":"<s>","eos_token":"</s>","unk_token":"<unk>"}"#,
    );
    let cfg = load_config(&dir).unwrap();
    let synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
    assert_eq!(synth.kind.as_str(), "llama");
    assert_eq!(synth.pre_type, None);
    let md = synth.metadata.clone();
    assert_eq!(
        md.get("tokenizer.ggml.model").and_then(|v| v.as_str()),
        Some("llama")
    );
    assert!(md.get("tokenizer.ggml.pre").is_none());
    assert_eq!(
        md.get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64()),
        Some(1)
    );
    assert_eq!(
        md.get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64()),
        Some(2)
    );
    assert_eq!(
        md.get("tokenizer.ggml.unknown_token_id")
            .and_then(|v| v.as_u64()),
        Some(0)
    );
    assert_eq!(
        md.get("tokenizer.ggml.add_space_prefix")
            .and_then(|v| v.as_bool()),
        Some(true)
    );
    // SentencePiece defaults add_bos=true and add_eos=false.
    assert_eq!(
        md.get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        md.get("tokenizer.ggml.add_eos_token")
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    let scores = md
        .get("tokenizer.ggml.scores")
        .unwrap()
        .as_f32_array()
        .unwrap();
    assert_eq!(scores.len(), pieces.len());
    assert_eq!(scores[8], 5.0);
    let types = md
        .get("tokenizer.ggml.token_type")
        .unwrap()
        .as_i32_array()
        .unwrap();
    // UNKNOWN(2), CONTROL(3), NORMAL(1), BYTE -> GGUF 6, UNUSED -> GGUF 5.
    assert_eq!(types, vec![2, 3, 3, 1, 1, 1, 1, 1, 1, 6, 5]);
    let tok = tokenizer_from_metadata(md);
    assert_eq!(tok.kind(), loki_tokenizer::ModelKind::SentencePiece);
    assert_eq!(tok.encode_ordinary("hello"), vec![8]);
    // 'z' falls back to the byte token <0x7a>, preceded by the ▁ piece.
    assert_eq!(tok.encode_ordinary("z"), vec![3, 9]);
    // Missing char with no byte token emits unk.
    assert_eq!(tok.encode_ordinary("q"), vec![3, 0]);
    // Decoding ▁hello as first piece strips the leading space marker.
    assert_eq!(tok.decode(&[8], false), "hello");
    let _ = fs::remove_dir_all(&dir);

    // add_dummy_prefix=false maps to add_space_prefix=false; add_bos false from config.
    let model = build_tokenizer_model(&[("\u{2581}", 0.0, 1), ("a", 0.0, 1)], 2, false);
    let dir = temp_dir("tok-spm-noprefix");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(&dir, "tokenizer.model", &model);
    write_file(
        &dir,
        "tokenizer_config.json",
        br#"{"add_bos_token":false,"add_eos_token":true}"#,
    );
    let cfg = load_config(&dir).unwrap();
    let synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
    assert_eq!(
        synth
            .metadata
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        synth
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        synth
            .metadata
            .get("tokenizer.ggml.add_eos_token")
            .and_then(|v| v.as_bool()),
        Some(true)
    );
    let _ = fs::remove_dir_all(&dir);

    // Unigram model type rejected.
    let model = build_tokenizer_model(&[("\u{2581}", 0.0, 1), ("a", 0.0, 1)], 1, true);
    let dir = temp_dir("tok-spm-unigram");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(&dir, "tokenizer.model", &model);
    let cfg = load_config(&dir).unwrap();
    let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedFormat { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("UNIGRAM"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Truncated protobuf rejected.
    let mut truncated = build_tokenizer_model(&[("a", 0.0, 1)], 2, true);
    truncated.truncate(truncated.len() - 3);
    let dir = temp_dir("tok-spm-trunc");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(&dir, "tokenizer.model", &truncated);
    let cfg = load_config(&dir).unwrap();
    let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
    assert!(
        matches!(err, FormatError::InvalidTokenizer { .. }),
        "{err:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Inspect / open_model integration
// ---------------------------------------------------------------------------

#[test]
fn inspect_and_open_model_on_hf_dir_without_loading_weights() {
    let dir = write_tiny_dense_hf_dir("inspect-dense", "BF16");
    let report = inspect(&dir).unwrap();
    assert_eq!(report.format, "hf-dir");
    assert_eq!(report.container, "safetensors");
    assert_eq!(report.architecture.as_deref(), Some("qwen2"));
    assert_eq!(report.name.as_deref(), Some("tiny-test"));
    assert_eq!(report.tensor_count, 27);
    assert_eq!(report.dtypes.get("BF16"), Some(&27));
    assert!(report.total_tensor_bytes > 0);
    assert!(report.total_params > 0);
    assert_eq!(report.shards.len(), 1);
    assert_eq!(report.shards[0].file, "model.safetensors");
    assert!(report.resources.iter().any(|r| r == "config.json"));
    assert!(report.resources.iter().any(|r| r == "tokenizer.json"));
    assert!(report.loadable);
    assert!(report.hint.is_none(), "{:?}", report.hint);
    let json = serde_json::to_string(&report).unwrap();
    assert!(json.contains("\"format\":\"hf-dir\""));
    assert!(json.contains("\"loadable\":true"));
    let alias: loki_formats::ModelSummary = loki_formats::inspect_model(&dir).unwrap();
    assert_eq!(alias.tensor_count, report.tensor_count);

    // Opening without enough budget fails cleanly even though this is zero-copy.
    let opened = open_model_with(
        &dir,
        &OpenOptions {
            max_materialize_bytes: 0,
        },
    )
    .unwrap();
    assert_eq!(opened.materialized_bytes, 0);
    assert_eq!(opened.gguf.tensors().len(), 27);
    assert_eq!(opened.format_label(), "hf-dir");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn failure_modes_for_open_model_and_inspect() {
    // Missing config.json next to a standalone SafeTensors file.
    let dir = temp_dir("open-no-config");
    write_safetensors(
        &dir.join("model.safetensors"),
        &[StTensor::new(
            "model.embed_tokens.weight",
            "F32",
            &[2, 2],
            vec![0u8; 16],
        )],
    );
    let err = open_model(&dir.join("model.safetensors")).unwrap_err();
    assert!(matches!(err, FormatError::MissingConfig { .. }), "{err:?}");
    // Inspect still reports the header summary with loadable=false.
    let report = inspect(&dir.join("model.safetensors")).unwrap();
    assert_eq!(report.format, "safetensors");
    assert_eq!(report.tensor_count, 1);
    assert!(!report.loadable);
    assert!(report.hint.is_some());
    let _ = fs::remove_dir_all(&dir);

    // Vocab size mismatch between config and tokenizer.
    let dir = write_tiny_dense_hf_dir("open-vocab-mismatch", "F32");
    let mut cfg: Json =
        serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
    cfg["vocab_size"] = json!(258);
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&cfg).unwrap().as_bytes(),
    );
    let err = open_model(&dir).unwrap_err();
    assert!(matches!(err, FormatError::InvalidConfig { .. }), "{err:?}");
    assert!(err.to_string().contains("vocab_size"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Malformed config JSON.
    let dir = write_tiny_dense_hf_dir("open-bad-config", "F32");
    write_file(&dir, "config.json", b"{not json");
    assert!(matches!(
        open_model(&dir).unwrap_err(),
        FormatError::InvalidConfig { .. }
    ));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn padded_vocab_is_synthesized_with_unused_pad_entries() {
    // Qwen2.5-style fixture: config vocab_size (262) is larger than the
    // tokenizer vocabulary (259).
    let dir = write_tiny_dense_hf_dir("padded-vocab", "F32");
    let mut cfg: Json =
        serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
    cfg["vocab_size"] = json!(262);
    write_file(
        &dir,
        "config.json",
        serde_json::to_string_pretty(&cfg).unwrap().as_bytes(),
    );
    let st_path = dir.join("model.safetensors");
    let f = loki_formats::SafeTensorsFile::open(&st_path).unwrap();
    let mut tensors: Vec<StTensor> = f
        .tensors()
        .iter()
        .map(|t| {
            StTensor::new(
                t.name.clone(),
                t.dtype.name(),
                &t.shape,
                f.bytes_of(t).unwrap().to_vec(),
            )
        })
        .collect();
    drop(f);
    for t in &mut tensors {
        if t.name == "model.embed_tokens.weight" || t.name == "lm_head.weight" {
            t.shape = vec![262, 16];
            t.data.extend_from_slice(&vec![0x11u8; 3 * 16 * 4]);
        }
    }
    write_safetensors(&st_path, &tensors);

    let opened = open_model(&dir).unwrap();
    let g = &opened.gguf;
    assert_eq!(g.tensor("token_embd.weight").unwrap().dims, vec![16, 262]);
    assert_eq!(g.tensor("output.weight").unwrap().dims, vec![16, 262]);
    let tokens = g
        .get("tokenizer.ggml.tokens")
        .unwrap()
        .as_string_array()
        .unwrap();
    assert_eq!(tokens.len(), 262);
    assert_eq!(tokens[259..], ["[PAD259]", "[PAD260]", "[PAD261]"]);
    let types = g
        .get("tokenizer.ggml.token_type")
        .unwrap()
        .as_i32_array()
        .unwrap();
    assert_eq!(types.len(), 262);
    assert_eq!(types[256..259], [3, 3, 3]);
    assert_eq!(types[259..], [5, 5, 5]);
    assert!(
        opened
            .warnings
            .iter()
            .any(|w| w.contains("padded") && w.contains("[PAD")),
        "{:?}",
        opened.warnings
    );

    let tok = Tokenizer::from_gguf(g).unwrap();
    assert_eq!(tok.vocab_size(), 262);
    for id in [259u32, 260, 261] {
        assert_eq!(tok.token_type(id), Some(5));
        assert!(!tok.is_special(id));
        let expected = format!("[PAD{id}]");
        assert_eq!(tok.token(id), Some(expected.as_str()));
    }
    // Encoding never emits padded UNUSED ids.
    let ids = tok.encode("hello world\n<|im_start|>test<|im_end|>");
    assert!(!ids.is_empty());
    assert!(ids.iter().all(|&id| (id as usize) < 259), "{ids:?}");

    // inspect reports the padded model as loadable with a warning.
    let report = inspect(&dir).unwrap();
    assert!(report.loadable);
    assert_eq!(report.tensor_count, 27);
    assert!(
        report.warnings.iter().any(|w| w.contains("padded")),
        "{:?}",
        report.warnings
    );
    let _ = fs::remove_dir_all(&dir);

    // Tokenizer larger than config vocab_size is still a clear error.
    let dir = write_tiny_dense_hf_dir("tokenizer-too-big", "F32");
    let mut cfg: Json =
        serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
    cfg["vocab_size"] = json!(258);
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&cfg).unwrap().as_bytes(),
    );
    let err = open_model(&dir).unwrap_err();
    assert!(matches!(err, FormatError::InvalidConfig { .. }), "{err:?}");
    assert!(
        err.to_string().contains("exceeds config vocab_size"),
        "{err}"
    );
    let _ = fs::remove_dir_all(&dir);

    // SentencePiece scores are padded with zeros as well.
    let pieces = [("\u{2581}", 0.0f32, 1u32), ("a", 0.5, 1)];
    let model = build_tokenizer_model(&pieces, 2, true);
    let dir = temp_dir("tok-spm-pad");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(&dir, "tokenizer.model", &model);
    let cfg = load_config(&dir).unwrap();
    let mut synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
    assert_eq!(synth.pad_vocab(4).unwrap(), 2);
    assert_eq!(synth.vocab_size, 4);
    let scores = synth
        .metadata
        .get("tokenizer.ggml.scores")
        .unwrap()
        .as_f32_array()
        .unwrap();
    assert_eq!(scores, vec![0.0, 0.5, 0.0, 0.0]);
    let tokens = synth
        .metadata
        .get("tokenizer.ggml.tokens")
        .unwrap()
        .as_string_array()
        .unwrap();
    assert_eq!(tokens, vec!["\u{2581}", "a", "[PAD2]", "[PAD3]"]);
    assert_eq!(
        synth
            .metadata
            .get("tokenizer.ggml.token_type")
            .unwrap()
            .as_i32_array()
            .unwrap(),
        vec![1, 1, 5, 5]
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multi_eos_ids_are_unioned_from_all_sources() {
    // Qwen2.5-style: tokenizer_config names one EOS token, config.json lists
    // stop ids and generation_config.json lists more; all are kept in order.
    let (tok_json, added) = tiny_bpe_tokenizer_json(
        &[],
        &[
            ("</s>", true),
            ("<|im_end|>", true),
            ("<|endoftext|>", true),
        ],
        byte_level_pre_tokenizer(),
    );
    assert_eq!(added, vec![256, 257, 258]);
    let dir = temp_dir("tok-eos-union");
    let mut cfg_json = tiny_config("qwen2", "Qwen2ForCausalLM");
    cfg_json["eos_token_id"] = json!([257, 258]);
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&cfg_json).unwrap().as_bytes(),
    );
    write_file(&dir, "tokenizer.json", &tok_json);
    write_file(&dir, "tokenizer_config.json", br#"{"eos_token":"</s>"}"#);
    write_file(
        &dir,
        "generation_config.json",
        br#"{"eos_token_id": [256, 257]}"#,
    );
    let cfg = load_config(&dir).unwrap();
    let synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
    let eos = synth
        .metadata
        .get("tokenizer.ggml.eos_token_id")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect::<Vec<_>>();
    assert_eq!(eos, vec![256, 257, 258]);
    let tok = tokenizer_from_metadata(synth.metadata);
    assert_eq!(tok.eos_token_ids(), &[256, 257, 258]);
    assert_eq!(tok.eos_token_id(), Some(256));
    for id in [256u32, 257, 258] {
        assert_eq!(tok.token_type(id), Some(3));
    }
    // Single EOS stays a scalar metadata value.
    let dir2 = temp_dir("tok-eos-single");
    let mut cfg2 = tiny_config("qwen2", "Qwen2ForCausalLM");
    cfg2["eos_token_id"] = json!(256);
    write_file(
        &dir2,
        "config.json",
        serde_json::to_string(&cfg2).unwrap().as_bytes(),
    );
    write_file(&dir2, "tokenizer.json", &tok_json);
    write_file(&dir2, "tokenizer_config.json", br#"{"eos_token":"</s>"}"#);
    let cfg2 = load_config(&dir2).unwrap();
    let synth2 = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir2, &cfg2).unwrap();
    assert_eq!(
        synth2
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64()),
        Some(256)
    );
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&dir2);
}

#[test]
fn tokenizer_json_size_and_merge_count_caps() {
    // Oversized tokenizer.json is rejected from its file size before reading.
    let dir = temp_dir("tok-json-too-big");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    let path = dir.join("tokenizer.json");
    let f = fs::File::create(&path).unwrap();
    f.set_len(loki_formats::hf::tokenizer::MAX_TOKENIZER_JSON_BYTES + 1)
        .unwrap();
    drop(f);
    let cfg = load_config(&dir).unwrap();
    let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
    assert!(matches!(err, FormatError::Limits { .. }), "{err:?}");
    assert!(err.to_string().contains("tokenizer.json"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Oversized auxiliary JSON (tokenizer_config.json) is capped too.
    let dir = temp_dir("tok-cfg-too-big");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    let (tok_json, _) = tiny_bpe_tokenizer_json(&[], &[], byte_level_pre_tokenizer());
    write_file(&dir, "tokenizer.json", &tok_json);
    let path = dir.join("tokenizer_config.json");
    let f = fs::File::create(&path).unwrap();
    f.set_len(loki_formats::hf::tokenizer::MAX_TOKENIZER_AUX_BYTES + 1)
        .unwrap();
    drop(f);
    let cfg = load_config(&dir).unwrap();
    let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
    assert!(matches!(err, FormatError::Limits { .. }), "{err:?}");
    assert!(err.to_string().contains("tokenizer_config.json"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Merge count over the cap is rejected before per-merge validation.
    let merge_count = loki_formats::hf::tokenizer::MAX_MERGES + 1;
    let mut doc = String::from(
        r#"{"pre_tokenizer":{"type":"ByteLevel","use_regex":true},"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":["#,
    );
    doc.push_str(&vec!["\"a b\""; merge_count].join(","));
    doc.push_str("]}}");
    let dir = temp_dir("tok-too-many-merges");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    write_file(&dir, "tokenizer.json", doc.as_bytes());
    let cfg = load_config(&dir).unwrap();
    let err = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap_err();
    assert!(matches!(err, FormatError::Limits { .. }), "{err:?}");
    assert!(err.to_string().contains("merges"), "{err}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn oversized_optional_generation_config_warns_and_is_ignored() {
    use loki_formats::hf::tokenizer::{
        synthesize_tokenizer_from_resources, TokenizerIds, TokenizerResources,
        MAX_TOKENIZER_AUX_BYTES,
    };

    // HF directory path: an oversized optional generation_config.json is
    // ignored with a warning instead of failing the load.
    let dir = temp_dir("tok-gencfg-too-big");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    let (tok_json, _) = tiny_tokenizer_json();
    write_file(&dir, "tokenizer.json", &tok_json);
    let path = dir.join("generation_config.json");
    let f = fs::File::create(&path).unwrap();
    f.set_len(MAX_TOKENIZER_AUX_BYTES + 1).unwrap();
    drop(f);
    let cfg = load_config(&dir).unwrap();
    let synth = loki_formats::hf::tokenizer::synthesize_tokenizer(&dir, &cfg).unwrap();
    assert!(
        synth
            .warnings
            .iter()
            .any(|w| w.contains("ignoring generation_config.json") && w.contains("size exceeds")),
        "{:?}",
        synth.warnings
    );

    // Shared in-memory resource path: an oversized generation_config slice is
    // ignored with the same warning (never silently skipped or hard-failed).
    let ids = TokenizerIds {
        bos_token_id: None,
        eos_token_ids: vec![257],
        pad_token_id: None,
    };
    let big = vec![b' '; (MAX_TOKENIZER_AUX_BYTES + 1) as usize];
    let resources = TokenizerResources {
        tokenizer_json: Some(&tok_json),
        tokenizer_model: None,
        tokenizer_config: None,
        added_tokens: None,
        generation_config: Some(&big),
        chat_template_jinja: None,
        allow_ignore_merges: false,
    };
    let synth = synthesize_tokenizer_from_resources(&dir, &resources, &ids).unwrap();
    assert!(
        synth
            .warnings
            .iter()
            .any(|w| w == "ignoring generation_config.json: size exceeds the 16777216-byte limit"),
        "{:?}",
        synth.warnings
    );
    let _ = fs::remove_dir_all(&dir);
}
