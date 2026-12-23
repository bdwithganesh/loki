//! Muse-Glimmer Hugging Face synthesis, conversion and rejection tests.

mod common;

use std::collections::BTreeMap;
use std::fs;

use common::*;
use loki_formats::{
    convert_to_gguf, inspect, open_model, ConvertOptions, ConvertQuant, FormatError, ModelFormat,
};
use loki_gguf::{GgmlType, GgufFile, Value};

fn expected_tensor_names() -> Vec<String> {
    let mut names = vec![
        "token_embd.weight".to_string(),
        "output_norm.weight".to_string(),
        "output.weight".to_string(),
    ];
    for l in 0..MUSE_LAYERS {
        for suffix in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_gate.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "post_attention_norm.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
            "post_ffw_norm.weight",
        ] {
            names.push(format!("blk.{l}.{suffix}"));
        }
    }
    names
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn source_map(tensors: &[StTensor]) -> BTreeMap<String, &StTensor> {
    tensors.iter().map(|t| (t.name.clone(), t)).collect()
}

#[test]
fn muse_hf_f32_inspect_virtual_convert_and_semantics() {
    let (dir, src_tensors) = write_tiny_muse_glimmer_hf_dir("muse-f32", "F32", false);
    let src = source_map(&src_tensors);

    // Inspect is header/config only and reports the canonical architecture.
    let report = inspect(&dir).expect("inspect muse HF dir");
    assert_eq!(report.format, "hf-dir");
    assert_eq!(report.architecture.as_deref(), Some("muse-glimmer"));
    assert_eq!(report.tensor_count, 3 + 12 * MUSE_LAYERS);
    assert!(report.loadable, "hint: {:?}", report.hint);
    assert!(report.hint.is_none());

    let opened = open_model(&dir).expect("open muse HF dir");
    assert_eq!(opened.format, ModelFormat::SafeTensors);
    assert_eq!(opened.format_label(), "hf-dir");
    let g = &opened.gguf;
    assert!(g.is_virtual());
    assert_eq!(g.architecture(), Some("muse-glimmer"));
    let md = g.metadata();
    let get_str = |k: &str| md.get(k).and_then(|v| v.as_str());
    let get_u64 = |k: &str| md.get(k).and_then(|v| v.as_u64());
    let get_f32 = |k: &str| md.get(k).and_then(|v| v.as_f32());
    assert_eq!(get_str("general.type"), Some("model"));
    assert_eq!(get_str("general.name"), Some("tiny-muse-glimmer"));
    assert_eq!(get_str("general.source_format"), Some("safetensors"));
    assert_eq!(
        get_u64("muse-glimmer.block_count"),
        Some(MUSE_LAYERS as u64)
    );
    assert_eq!(get_u64("muse-glimmer.context_length"), Some(64));
    assert_eq!(
        get_u64("muse-glimmer.embedding_length"),
        Some(MUSE_E as u64)
    );
    assert_eq!(
        get_u64("muse-glimmer.feed_forward_length"),
        Some(MUSE_FF as u64)
    );
    assert_eq!(
        get_u64("muse-glimmer.attention.head_count"),
        Some(MUSE_HEADS as u64)
    );
    assert_eq!(
        get_u64("muse-glimmer.attention.head_count_kv"),
        Some(MUSE_HEADS_KV as u64)
    );
    assert_eq!(
        get_u64("muse-glimmer.attention.key_length"),
        Some(MUSE_HEAD_DIM as u64)
    );
    assert_eq!(
        get_u64("muse-glimmer.attention.value_length"),
        Some(MUSE_HEAD_DIM as u64)
    );
    assert_eq!(
        get_u64("muse-glimmer.attention.sliding_window"),
        Some(MUSE_SLIDING_WINDOW as u64)
    );
    assert!(
        (get_f32("muse-glimmer.attention.layer_norm_rms_epsilon").unwrap() - 1e-5).abs() < 1e-9
    );
    assert!((get_f32("muse-glimmer.rope.freq_base").unwrap() - 500_000.0).abs() < 1.0);
    assert!((get_f32("muse-glimmer.final_logit_softcapping").unwrap() - 20.0).abs() < 1e-6);
    assert!(
        (get_f32("muse-glimmer.logit_scale").unwrap() - 0.196_116_135_138_184_04f32).abs() < 1e-7
    );
    match md.get("muse-glimmer.attention.sliding_window_pattern") {
        Some(Value::Array { values, .. }) => {
            let bits: Vec<bool> = values.iter().map(|v| v.as_bool().expect("bool")).collect();
            assert_eq!(bits, vec![true, false]);
        }
        other => panic!("missing sliding pattern: {other:?}"),
    }
    assert_eq!(get_str("tokenizer.ggml.model"), Some("gpt2"));
    assert_eq!(get_str("tokenizer.ggml.pre"), Some("llama4"));
    assert_eq!(
        get_u64("tokenizer.ggml.eot_token_id"),
        Some(MUSE_EOT as u64)
    );
    assert_eq!(
        get_u64("tokenizer.ggml.eos_token_id"),
        Some(MUSE_EOS as u64)
    );
    assert!(get_str("tokenizer.chat_template").is_some());
    assert_eq!(
        md.get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len()),
        Some(MUSE_VOCAB)
    );

    // Exact expected tensor names/dims/types.
    let mut actual_names: Vec<String> = g.tensor_names().map(str::to_string).collect();
    actual_names.sort();
    let mut expected_names = expected_tensor_names();
    expected_names.sort();
    assert_eq!(actual_names, expected_names);
    let e = MUSE_E as u64;
    let qd = (MUSE_HEADS * MUSE_HEAD_DIM) as u64;
    let kvd = (MUSE_HEADS_KV * MUSE_HEAD_DIM) as u64;
    let hd = MUSE_HEAD_DIM as u64;
    let ff = MUSE_FF as u64;
    let vocab = MUSE_VOCAB as u64;
    let dims_of = |name: &str| g.tensor(name).map(|t| t.dims.clone());
    assert_eq!(dims_of("token_embd.weight"), Some(vec![e, vocab]));
    assert_eq!(dims_of("output.weight"), Some(vec![e, vocab]));
    assert_eq!(dims_of("output_norm.weight"), Some(vec![e]));
    for l in 0..MUSE_LAYERS {
        let p = |s: &str| format!("blk.{l}.{s}");
        assert_eq!(dims_of(&p("attn_norm.weight")), Some(vec![e]));
        assert_eq!(dims_of(&p("attn_q.weight")), Some(vec![e, qd]));
        assert_eq!(dims_of(&p("attn_k.weight")), Some(vec![e, kvd]));
        assert_eq!(dims_of(&p("attn_v.weight")), Some(vec![e, kvd]));
        assert_eq!(dims_of(&p("attn_output.weight")), Some(vec![qd, e]));
        assert_eq!(dims_of(&p("attn_gate.weight")), Some(vec![e, qd]));
        assert_eq!(dims_of(&p("attn_q_norm.weight")), Some(vec![hd]));
        assert_eq!(dims_of(&p("attn_k_norm.weight")), Some(vec![hd]));
        assert_eq!(dims_of(&p("post_attention_norm.weight")), Some(vec![e]));
        assert_eq!(dims_of(&p("ffn_norm.weight")), Some(vec![e]));
        assert_eq!(dims_of(&p("ffn_gate.weight")), Some(vec![e, ff]));
        assert_eq!(dims_of(&p("ffn_up.weight")), Some(vec![e, ff]));
        assert_eq!(dims_of(&p("ffn_down.weight")), Some(vec![ff, e]));
        assert_eq!(dims_of(&p("post_ffw_norm.weight")), Some(vec![e]));
        for norm in [
            "attn_norm.weight",
            "post_attention_norm.weight",
            "ffn_norm.weight",
            "post_ffw_norm.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
        ] {
            assert_eq!(g.tensor(&p(norm)).unwrap().ty, GgmlType::F32, "{norm}");
        }
    }
    assert_eq!(g.tensor("output_norm.weight").unwrap().ty, GgmlType::F32);

    // Semantics: centered norms get +1, final norm is unchanged, Q/K norms
    // are synthesized as 3.87 / 1.0, and Q/K projection rows are interleaved.
    let src_norm = &src["model.norm.weight"].data;
    assert_eq!(
        g.tensor_bytes("output_norm.weight").unwrap(),
        src_norm.as_slice()
    );
    for (hf, gguf) in [
        ("input_layernorm.weight", "attn_norm.weight"),
        (
            "post_attention_layernorm.weight",
            "post_attention_norm.weight",
        ),
        ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
        ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
    ] {
        let s = f32_values(&src[&format!("model.layers.0.{hf}")].data);
        let got = g.tensor_f32(&format!("blk.0.{gguf}")).unwrap();
        assert_eq!(got.len(), s.len());
        for (i, (a, b)) in got.iter().zip(s.iter()).enumerate() {
            assert!(
                (*a - (*b + 1.0)).abs() < 1e-6,
                "{gguf}[{i}]: {a} vs {}",
                b + 1.0
            );
        }
    }
    let qn = g.tensor_f32("blk.0.attn_q_norm.weight").unwrap();
    assert_eq!(qn.len(), MUSE_HEAD_DIM);
    assert!(qn.iter().all(|&v| (v - MUSE_QK_SCALE).abs() < 1e-6));
    let kn = g.tensor_f32("blk.0.attn_k_norm.weight").unwrap();
    assert_eq!(kn.len(), MUSE_HEAD_DIM);
    assert!(kn.iter().all(|&v| v == 1.0));

    for (hf, gguf, heads) in [
        ("self_attn.q_proj.weight", "attn_q.weight", MUSE_HEADS),
        ("self_attn.k_proj.weight", "attn_k.weight", MUSE_HEADS_KV),
    ] {
        let raw = &src[&format!("model.layers.0.{hf}")].data;
        let rows = heads * MUSE_HEAD_DIM;
        let row_floats = MUSE_E;
        let src_rows: Vec<&[u8]> = (0..rows)
            .map(|r| &raw[r * row_floats * 4..(r + 1) * row_floats * 4])
            .collect();
        let out = g.tensor_bytes(&format!("blk.0.{gguf}")).unwrap();
        assert_eq!(out.len(), raw.len());
        let half = MUSE_HEAD_DIM / 2;
        for head in 0..heads {
            for i in 0..half {
                let lo_out = (head * MUSE_HEAD_DIM + 2 * i) * row_floats * 4;
                let hi_out = (head * MUSE_HEAD_DIM + 2 * i + 1) * row_floats * 4;
                let lo_src = (head * MUSE_HEAD_DIM + i) * row_floats * 4;
                let hi_src = (head * MUSE_HEAD_DIM + half + i) * row_floats * 4;
                assert_eq!(
                    &out[lo_out..lo_out + row_floats * 4],
                    src_rows[head * MUSE_HEAD_DIM + i]
                );
                assert_eq!(
                    &out[hi_out..hi_out + row_floats * 4],
                    src_rows[head * MUSE_HEAD_DIM + half + i]
                );
                assert_eq!(
                    &raw[lo_src..lo_src + row_floats * 4],
                    src_rows[head * MUSE_HEAD_DIM + i]
                );
                assert_eq!(
                    &raw[hi_src..hi_src + row_floats * 4],
                    src_rows[head * MUSE_HEAD_DIM + half + i]
                );
            }
        }
    }
    // Unchanged projections keep their raw row-major bytes.
    for (hf, gguf) in [
        ("self_attn.v_proj.weight", Some("attn_v.weight")),
        ("self_attn.o_proj.weight", Some("attn_output.weight")),
        ("self_attn.gate_proj.weight", Some("attn_gate.weight")),
        ("mlp.gate_proj.weight", Some("ffn_gate.weight")),
        ("mlp.up_proj.weight", Some("ffn_up.weight")),
        ("mlp.down_proj.weight", Some("ffn_down.weight")),
        ("embed_tokens.weight", Some("token_embd.weight")),
    ] {
        let gguf = gguf.unwrap();
        let src_name = if hf == "embed_tokens.weight" {
            "model.embed_tokens.weight".to_string()
        } else {
            format!("model.layers.0.{hf}")
        };
        let gguf_name = if hf == "embed_tokens.weight" {
            gguf.to_string()
        } else {
            format!("blk.0.{gguf}")
        };
        assert_eq!(
            g.tensor_bytes(&gguf_name).unwrap(),
            src[&src_name].data.as_slice(),
            "{gguf_name}"
        );
    }

    // Streaming convert (copy) must match the virtual bytes wholesale.
    let out_path = dir.join("converted.gguf");
    let report = convert_to_gguf(
        &dir,
        &out_path,
        &ConvertOptions {
            quant: ConvertQuant::Copy,
            force: false,
            max_materialize_bytes: loki_formats::DEFAULT_MAX_MATERIALIZE_BYTES,
        },
    )
    .expect("convert muse");
    assert_eq!(report.input_format, ModelFormat::SafeTensors);
    assert_eq!(report.tensor_count, 3 + 14 * MUSE_LAYERS);
    assert_eq!(
        report.converted_tensors, 16,
        "4 centered norms + 2 row-permuted projections per layer, plus Q/K norms"
    );
    assert_eq!(report.fallback.len(), 0);
    let native = GgufFile::open(&out_path).expect("open converted GGUF");
    assert!(!native.is_virtual());
    assert_eq!(native.architecture(), Some("muse-glimmer"));
    for t in g.tensors() {
        let n = native.tensor(&t.name).expect("converted tensor present");
        assert_eq!(n.dims, t.dims, "{} dims", t.name);
        assert_eq!(n.ty, t.ty, "{} type", t.name);
        assert_eq!(
            native.tensor_bytes(&t.name).unwrap(),
            g.tensor_bytes(&t.name).unwrap(),
            "{} bytes",
            t.name
        );
    }
    let converted_report = inspect(&out_path).expect("inspect converted GGUF");
    assert_eq!(
        converted_report.architecture.as_deref(),
        Some("muse-glimmer")
    );
    assert!(converted_report.loadable, "{:?}", converted_report.hint);
    assert_eq!(converted_report.tensor_count, 3 + 14 * MUSE_LAYERS);

    // Quantized conversion also streams row-interleaved + synthesized tensors.
    let q_path = dir.join("converted-q8.gguf");
    let q_report = convert_to_gguf(
        &dir,
        &q_path,
        &ConvertOptions {
            quant: ConvertQuant::parse("q8_0").unwrap(),
            force: false,
            max_materialize_bytes: loki_formats::DEFAULT_MAX_MATERIALIZE_BYTES,
        },
    )
    .expect("convert muse q8_0");
    assert_eq!(q_report.tensor_count, 3 + 14 * MUSE_LAYERS);
    let qgg = GgufFile::open(&q_path).expect("open q8 GGUF");
    assert_eq!(qgg.architecture(), Some("muse-glimmer"));
    assert_eq!(
        qgg.tensor_bytes("blk.0.attn_norm.weight").unwrap().len(),
        MUSE_E * 4
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn muse_hf_bf16_f16_roundtrip_and_row_interleave() {
    for dtype in ["BF16", "F16"] {
        let (dir, _) = write_tiny_muse_glimmer_hf_dir(&format!("muse-{dtype}"), dtype, false);
        let opened = open_model(&dir).unwrap_or_else(|e| panic!("{dtype}: {e}"));
        let g = &opened.gguf;
        assert_eq!(g.architecture(), Some("muse-glimmer"));
        assert_eq!(g.tensors().len(), 3 + 14 * MUSE_LAYERS);
        assert!(g
            .tensors()
            .iter()
            .any(|t| t.name == "blk.0.attn_norm.weight" && t.ty == GgmlType::F32));
        assert_eq!(
            g.tensor("blk.0.attn_norm.weight").unwrap().dims,
            vec![MUSE_E as u64]
        );
        assert_eq!(
            g.tensor("blk.0.attn_q_norm.weight").unwrap().ty,
            GgmlType::F32
        );
        let out_path = dir.join("converted.gguf");
        let report = convert_to_gguf(
            &dir,
            &out_path,
            &ConvertOptions {
                quant: ConvertQuant::Copy,
                force: false,
                max_materialize_bytes: loki_formats::DEFAULT_MAX_MATERIALIZE_BYTES,
            },
        )
        .unwrap_or_else(|e| panic!("{dtype}: {e}"));
        assert_eq!(report.tensor_count, 3 + 14 * MUSE_LAYERS);
        let native = GgufFile::open(&out_path).unwrap();
        for t in g.tensors() {
            assert_eq!(
                native.tensor_bytes(&t.name).unwrap(),
                g.tensor_bytes(&t.name).unwrap(),
                "{dtype} {}",
                t.name
            );
        }
        // The converted file is loadable through inspect and through the
        // engine's strict muse-glimmer metadata/tensor validation contract
        // (validated by the engine test).
        let rep = inspect(&out_path).unwrap();
        assert!(rep.loadable, "{dtype}: {:?}", rep.hint);
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn muse_hf_multimodal_wrapper_ignores_vision_tensors() {
    let (dir, _) = write_tiny_muse_glimmer_hf_dir("muse-wrapper", "F32", true);
    let opened = open_model(&dir).expect("open multimodal wrapper");
    assert_eq!(opened.gguf.architecture(), Some("muse-glimmer"));
    assert_eq!(opened.gguf.tensors().len(), 3 + 14 * MUSE_LAYERS);
    assert_eq!(
        opened.gguf.metadata()["general.name"],
        Value::String("tiny-muse-glimmer".into())
    );
    assert!(
        opened
            .warnings
            .iter()
            .any(|w| w.contains("ignored 3 Muse-Glimmer vision")),
        "{:?}",
        opened.warnings
    );
    assert!(opened
        .gguf
        .tensor("model.vision_tower.layers.0.attn.q_proj.weight")
        .is_none());
    let out_path = dir.join("out.gguf");
    let report = convert_to_gguf(
        &dir,
        &out_path,
        &ConvertOptions {
            quant: ConvertQuant::Copy,
            force: false,
            max_materialize_bytes: loki_formats::DEFAULT_MAX_MATERIALIZE_BYTES,
        },
    )
    .unwrap();
    assert_eq!(report.tensor_count, 3 + 14 * MUSE_LAYERS);
    assert!(report.warnings.iter().any(|w| w.contains("vision")));
    let _ = fs::remove_dir_all(&dir);
}

fn rewrite_safetensors(
    dir: &std::path::Path,
    tensors: &[StTensor],
    mutate: impl Fn(&mut Vec<StTensor>),
) {
    let mut tensors: Vec<StTensor> = tensors.to_vec();
    mutate(&mut tensors);
    write_safetensors(&dir.join("model.safetensors"), &tensors);
}

fn edit_config(dir: &std::path::Path, mutate: impl Fn(&mut serde_json::Value)) {
    let path = dir.join("config.json");
    let mut cfg: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    mutate(&mut cfg);
    fs::write(&path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
}

#[test]
fn muse_hf_rejects_bad_configs_tokenizer_and_tensors_clearly() {
    // Wrong tokenizer pre-tokenizer (GPT-2 instead of llama4).
    let (dir, _) = write_tiny_muse_glimmer_hf_dir("muse-bad-tok", "F32", false);
    let (tok, _) = tiny_bpe_tokenizer_json(
        &[],
        &[
            ("</s>", true),
            ("<|eot|>", true),
            ("<|begin_of_text|>", true),
        ],
        byte_level_pre_tokenizer(),
    );
    write_file(&dir, "tokenizer.json", &tok);
    let err = open_model(&dir).unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedFormat { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("llama4"), "{err}");
    let rep = inspect(&dir).unwrap();
    assert_eq!(rep.architecture.as_deref(), Some("muse-glimmer"));
    assert!(!rep.loadable);
    assert!(rep.hint.unwrap_or_default().contains("llama4"));
    let _ = fs::remove_dir_all(&dir);

    // Tokenizer sentencepiece model instead of tokenizer.json BPE.
    let (dir, _) = write_tiny_muse_glimmer_hf_dir("muse-spm", "F32", false);
    fs::remove_file(dir.join("tokenizer.json")).unwrap();
    write_file(
        &dir,
        "tokenizer.model",
        &build_tokenizer_model(&[("a", -1.0, 1)], 2, true),
    );
    let err = open_model(&dir).unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedFormat { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("GPT-2 byte-level BPE"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Config field rejections.
    let cases: Vec<(&str, Box<dyn Fn(&mut serde_json::Value)>, &str)> = vec![
        (
            "tie",
            Box::new(|c| c["tie_word_embeddings"] = serde_json::json!(true)),
            "tie_word_embeddings",
        ),
        (
            "softcap",
            Box::new(|c| c["final_logit_softcapping"] = serde_json::json!(0.0)),
            "final_logit_softcapping",
        ),
        (
            "mult",
            Box::new(|c| c["output_multiplier"] = serde_json::json!(-1.0)),
            "output_multiplier",
        ),
        (
            "qk",
            Box::new(|c| c["qk_scale_factor"] = serde_json::json!(0.0)),
            "qk_scale_factor",
        ),
        (
            "posteps",
            Box::new(|c| c["post_norm_eps"] = serde_json::json!(1e-7)),
            "post_norm_eps",
        ),
        (
            "act",
            Box::new(|c| c["hidden_activation"] = serde_json::json!("gelu")),
            "hidden_activation",
        ),
        (
            "bias",
            Box::new(|c| c["attention_bias"] = serde_json::json!(true)),
            "attention_bias",
        ),
        (
            "rope",
            Box::new(|c| {
                c["rope_parameters"] = serde_json::json!({"rope_type": "yarn", "factor": 4.0})
            }),
            "rope_type",
        ),
        (
            "schedule",
            Box::new(|c| {
                c["layer_types"] = serde_json::json!(["sliding_attention", "cross_attention"]);
            }),
            "layer_types",
        ),
        (
            "theta",
            Box::new(|c| c["layer_rope_theta"] = serde_json::json!([500000.0, 500000.0])),
            "layer_rope_theta",
        ),
        (
            "quant",
            Box::new(|c| c["quantization_config"] = serde_json::json!({"quant_method": "gptq"})),
            "quantization_config",
        ),
        (
            "vision",
            Box::new(|c| {
                c["model_type"] = serde_json::json!("muse_glimmer_vision");
                c["architectures"] = serde_json::json!(["MuseGlimmerVisionModel"]);
            }),
            "unsupported model architecture",
        ),
    ];
    for (tag, mutate, needle) in cases {
        let (dir, _) = write_tiny_muse_glimmer_hf_dir(&format!("muse-cfg-{tag}"), "F32", false);
        edit_config(&dir, |c| mutate(c));
        let err = open_model(&dir).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(needle), "{tag}: {msg}");
        let _ = fs::remove_dir_all(&dir);
    }

    // Wrapper missing text_config.
    let (dir, _) = write_tiny_muse_glimmer_hf_dir("muse-wrapper-bad", "F32", true);
    edit_config(&dir, |c| {
        c.as_object_mut().unwrap().remove("text_config");
    });
    let err = open_model(&dir).unwrap_err();
    assert!(matches!(err, FormatError::InvalidConfig { .. }), "{err:?}");
    assert!(err.to_string().contains("text_config"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Tensor rejections.
    let (dir, tensors) = write_tiny_muse_glimmer_hf_dir("muse-missing-head", "F32", false);
    rewrite_safetensors(&dir, &tensors, |t| {
        t.retain(|x| x.name != "lm_head.weight");
    });
    let err = open_model(&dir).unwrap_err();
    assert!(
        matches!(err, FormatError::MissingTensor(ref n) if n == "output.weight"),
        "{err:?}"
    );
    let _ = fs::remove_dir_all(&dir);

    let (dir, tensors) = write_tiny_muse_glimmer_hf_dir("muse-bad-shape", "F32", false);
    rewrite_safetensors(&dir, &tensors, |t| {
        let x = t
            .iter_mut()
            .find(|x| x.name == "model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        x.shape = vec![MUSE_HEADS as u64 * MUSE_HEAD_DIM as u64 + 1, MUSE_E as u64];
    });
    let err = open_model(&dir).unwrap_err();
    assert!(matches!(err, FormatError::CorruptTensor { .. }), "{err:?}");
    let _ = fs::remove_dir_all(&dir);

    let (dir, tensors) = write_tiny_muse_glimmer_hf_dir("muse-extra-bias", "F32", false);
    rewrite_safetensors(&dir, &tensors, |t| {
        t.push(StTensor::f32(
            "model.layers.0.self_attn.q_proj.bias",
            &[MUSE_HEADS as u64 * MUSE_HEAD_DIM as u64],
            &[0.0; 32],
        ));
    });
    let err = open_model(&dir).unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedLayout { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("q_proj.bias"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    let (dir, tensors) = write_tiny_muse_glimmer_hf_dir("muse-prequant", "F32", false);
    rewrite_safetensors(&dir, &tensors, |t| {
        t.push(StTensor::new(
            "model.layers.0.self_attn.q_proj.qweight",
            "I32",
            &[32, 8],
            vec![0u8; 32 * 8 * 4],
        ));
    });
    let err = open_model(&dir).unwrap_err();
    assert!(matches!(err, FormatError::PreQuantized { .. }), "{err:?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn muse_hf_single_file_and_pytorch_bin_convert() {
    let (dir, tensors) = write_tiny_muse_glimmer_hf_dir("muse-single", "BF16", false);
    let single = dir.join("model.safetensors");
    let rep = inspect(&single).expect("inspect single safetensors file");
    assert_eq!(rep.format, "safetensors");
    assert_eq!(rep.architecture.as_deref(), Some("muse-glimmer"));
    assert!(rep.loadable, "{:?}", rep.hint);
    let opened = open_model(&single).expect("open single safetensors file");
    assert_eq!(opened.format, ModelFormat::SafeTensors);
    assert_eq!(opened.gguf.tensors().len(), 3 + 14 * MUSE_LAYERS);
    let single_out = dir.join("single.gguf");
    let report = convert_to_gguf(
        &single,
        &single_out,
        &ConvertOptions {
            quant: ConvertQuant::Copy,
            force: false,
            max_materialize_bytes: loki_formats::DEFAULT_MAX_MATERIALIZE_BYTES,
        },
    )
    .expect("convert single safetensors");
    assert_eq!(report.tensor_count, 3 + 14 * MUSE_LAYERS);
    let gg_single = GgufFile::open(&single_out).unwrap();

    // PyTorch .bin HF directory (deflated storage exercises container budget /
    // materialization, while the synthesis plan stays identical).
    let torch_dir = temp_dir("muse-torch");
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::copy(dir.join(name), torch_dir.join(name)).unwrap();
    }
    write_torch_bin(&torch_dir.join("pytorch_model.bin"), &tensors, true);
    let trep = inspect(&torch_dir).expect("inspect torch muse dir");
    assert_eq!(trep.format, "hf-dir");
    assert_eq!(trep.container, "torch_bin");
    assert_eq!(trep.architecture.as_deref(), Some("muse-glimmer"));
    assert!(trep.loadable, "{:?}", trep.hint);
    let topen = open_model(&torch_dir).expect("open torch muse dir");
    assert_eq!(topen.format, ModelFormat::TorchBin);
    assert!(topen.materialized_bytes > 0);
    let torch_out = torch_dir.join("torch.gguf");
    let tr = convert_to_gguf(
        &torch_dir,
        &torch_out,
        &ConvertOptions {
            quant: ConvertQuant::Copy,
            force: false,
            max_materialize_bytes: loki_formats::DEFAULT_MAX_MATERIALIZE_BYTES,
        },
    )
    .expect("convert torch muse dir");
    assert_eq!(tr.input_format, ModelFormat::TorchBin);
    assert_eq!(tr.tensor_count, 3 + 14 * MUSE_LAYERS);
    let gg_torch = GgufFile::open(&torch_out).unwrap();
    for t in gg_single.tensors() {
        assert_eq!(
            gg_torch.tensor_bytes(&t.name).unwrap(),
            gg_single.tensor_bytes(&t.name).unwrap(),
            "{}",
            t.name
        );
    }
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&torch_dir);
}

#[test]
fn dedicated_hf_configs_are_recognized_by_inspect_but_not_loadable() {
    let cases = [
        ("mimo_v2_flash", "MiMoV2FlashForCausalLM", "mimo2", "MiMo"),
        ("glm5_next", "Glm5NextForCausalLM", "glm5-next", "GLM-5"),
        (
            "minimax_m3_vl",
            "MiniMaxM3VLForConditionalGeneration",
            "minimaxm31_sakura",
            "MiniMax",
        ),
    ];
    for (model_type, class, arch, needle) in cases {
        let dir = temp_dir(&format!("dedicated-{arch}"));
        let cfg = tiny_config(model_type, class);
        write_file(
            &dir,
            "config.json",
            serde_json::to_string(&cfg).unwrap().as_bytes(),
        );
        let (tok, _) = tiny_tokenizer_json();
        write_file(&dir, "tokenizer.json", &tok);
        write_safetensors(
            &dir.join("model.safetensors"),
            &[StTensor::f32("weight", &[4], &[0.0; 4])],
        );
        let rep = inspect(&dir).expect("inspect recognized dedicated config");
        assert_eq!(rep.architecture.as_deref(), Some(arch), "{model_type}");
        assert!(!rep.loadable, "{model_type}");
        let hint = rep.hint.unwrap_or_default();
        assert!(hint.contains(needle), "{model_type}: {hint}");
        let err = open_model(&dir).unwrap_err();
        assert!(
            matches!(err, FormatError::UnsupportedArchitecture { .. }),
            "{model_type}: {err:?}"
        );
        assert!(err.to_string().contains(needle), "{model_type}: {err}");
        let _ = fs::remove_dir_all(&dir);
    }
}
