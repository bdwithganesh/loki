//! `loki convert` streaming GGUF conversion tests.

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::*;
use loki_formats::{
    convert_to_gguf, inspect, open_model, ConvertOptions, ConvertQuant, FormatError, ModelFormat,
};
use loki_gguf::{GgmlType, GgufFile};

fn seeded(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i * 2654435761usize + seed * 40503 + 17) % 1009) as f32 / 1009.0;
            (x - 0.5) * 0.16
        })
        .collect()
}

/// Build a tiny dense qwen2 HF directory (SafeTensors weights) with the
/// requested geometry; returns the directory and its logical tensors.
fn make_hf_dir(
    tag: &str,
    e: usize,
    n_layer: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    ff: usize,
    vocab: usize,
) -> (PathBuf, Vec<StTensor>) {
    let dir = temp_dir(tag);
    let cfg = serde_json::json!({
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "_name_or_path": "tiny-convert",
        "hidden_size": e,
        "intermediate_size": ff,
        "num_hidden_layers": n_layer,
        "num_attention_heads": n_head,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "bos_token_id": null,
        "eos_token_id": 256,
        "pad_token_id": null,
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();
    let (tok, _) = tiny_tokenizer_json();
    fs::write(dir.join("tokenizer.json"), tok).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        br#"{"eos_token":"</s>","bos_token":null,"pad_token":null,"unk_token":null,"add_bos_token":false,"add_eos_token":false}"#,
    )
    .unwrap();

    let q_dim = n_head * head_dim;
    let kv_dim = n_kv * head_dim;
    let mut tensors: Vec<StTensor> = Vec::new();
    let mut seed = 1usize;
    let mut vals = |n: usize| -> Vec<f32> {
        let v = seeded(n, seed);
        seed += 1;
        v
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
        vals(e).into_iter().map(|v| 1.0 + v).collect(),
    );
    add(
        &mut tensors,
        "lm_head.weight".into(),
        &[vocab as u64, e as u64],
        vals(e * vocab),
    );
    for l in 0..n_layer {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        add(
            &mut tensors,
            p("input_layernorm.weight"),
            &[e as u64],
            vals(e).into_iter().map(|v| 1.0 + v).collect(),
        );
        add(
            &mut tensors,
            p("post_attention_layernorm.weight"),
            &[e as u64],
            vals(e).into_iter().map(|v| 1.0 + v).collect(),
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
            p("self_attn.q_proj.bias"),
            &[q_dim as u64],
            vals(q_dim),
        );
        add(
            &mut tensors,
            p("self_attn.k_proj.bias"),
            &[kv_dim as u64],
            vals(kv_dim),
        );
        add(
            &mut tensors,
            p("self_attn.v_proj.bias"),
            &[kv_dim as u64],
            vals(kv_dim),
        );
        add(
            &mut tensors,
            p("mlp.gate_proj.weight"),
            &[ff as u64, e as u64],
            vals(ff * e),
        );
        add(
            &mut tensors,
            p("mlp.up_proj.weight"),
            &[ff as u64, e as u64],
            vals(ff * e),
        );
        add(
            &mut tensors,
            p("mlp.down_proj.weight"),
            &[e as u64, ff as u64],
            vals(e * ff),
        );
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
    (dir, tensors)
}

fn opts(quant: ConvertQuant, force: bool) -> ConvertOptions {
    ConvertOptions {
        quant,
        force,
        max_materialize_bytes: loki_formats::DEFAULT_MAX_MATERIALIZE_BYTES,
    }
}

fn convert_ok(
    input: &Path,
    output: &Path,
    quant: &str,
    force: bool,
) -> loki_formats::ConvertReport {
    let q = ConvertQuant::parse(quant).unwrap();
    convert_to_gguf(input, output, &opts(q, force))
        .unwrap_or_else(|e| panic!("convert {quant} failed: {e}"))
}

#[test]
fn convert_copy_preserves_metadata_tensors_and_bytes() {
    let (dir, tensors) = make_hf_dir("convert-copy", 32, 1, 2, 1, 16, 64, 259);
    assert_eq!(tensors.len(), 15);
    let root = temp_dir("convert-copy-out");
    let out = root.join("model.gguf");
    let report = convert_ok(&dir, &out, "copy", false);
    assert_eq!(report.input_format, ModelFormat::SafeTensors);
    assert_eq!(report.quant, "copy");
    assert_eq!(report.tensor_count, 15);
    assert_eq!(report.copied_tensors, 15);
    assert_eq!(report.converted_tensors, 0);
    assert!(report.fallback.is_empty());
    assert!(!root.join("model.gguf.partial").exists());
    assert_eq!(report.output_bytes, fs::metadata(&out).unwrap().len());
    assert_eq!(
        report.source_bytes,
        fs::metadata(dir.join("model.safetensors")).unwrap().len()
    );
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);

    let src = open_model(&dir).unwrap();
    let written = GgufFile::open(&out).unwrap();
    assert_eq!(written.architecture(), Some("qwen2"));
    assert_eq!(
        written.get_str("general.source_format"),
        Some("safetensors")
    );
    assert_eq!(
        written.metadata().len(),
        src.gguf.metadata().len(),
        "metadata key count"
    );
    for (k, v) in src.gguf.metadata() {
        assert_eq!(written.get(k), Some(v), "metadata key {k}");
    }
    assert_eq!(written.tensors().len(), src.gguf.tensors().len());
    let mut tensor_bytes = 0u64;
    for (a, b) in src.gguf.tensors().iter().zip(written.tensors().iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.dims, b.dims);
        assert_eq!(a.ty, b.ty);
        assert_eq!(a.numel, b.numel);
        assert_eq!(a.byte_len, b.byte_len);
        assert_eq!(
            src.gguf.tensor_bytes_of(a).unwrap(),
            written.tensor_bytes_of(b).unwrap()
        );
        tensor_bytes += b.byte_len;
    }
    assert_eq!(report.tensor_bytes, tensor_bytes);
    assert_eq!(written.version(), 3);

    // Overwrite is refused without --force and leaves the file unchanged.
    let before = fs::read(&out).unwrap();
    match convert_to_gguf(&dir, &out, &opts(ConvertQuant::Copy, false)).unwrap_err() {
        FormatError::OutputExists { path } => assert_eq!(path, out),
        other => panic!("expected OutputExists, got {other:?}"),
    }
    assert_eq!(fs::read(&out).unwrap(), before);
    // With force the file is replaced atomically.
    let report2 = convert_ok(&dir, &out, "copy", true);
    assert_eq!(report2.tensor_count, 15);
    assert_eq!(fs::read(&out).unwrap(), before);
    assert!(!root.join("model.gguf.partial").exists());

    // Converting from the same path onto itself is rejected even with force.
    let same = root.join("same.gguf");
    let _ = convert_to_gguf(&dir, &same, &opts(ConvertQuant::Copy, false)).unwrap();
    match convert_to_gguf(&same, &same, &opts(ConvertQuant::Copy, true)).unwrap_err() {
        FormatError::UnsupportedFormat { detail, .. } => {
            assert!(detail.contains("same path"), "{detail}")
        }
        other => panic!("expected UnsupportedFormat, got {other:?}"),
    }
    assert!(GgufFile::open(&same).is_ok());
    // A GGUF input is rejected with a pointer to `loki quantize`.
    match convert_to_gguf(
        &same,
        &root.join("other.gguf"),
        &opts(ConvertQuant::Copy, false),
    )
    .unwrap_err()
    {
        FormatError::UnsupportedFormat { detail, hint } => {
            assert!(detail.contains("already a GGUF"), "{detail}");
            assert!(hint.unwrap().contains("loki quantize"));
        }
        other => panic!("expected UnsupportedFormat, got {other:?}"),
    }

    // Conversion from a PyTorch .bin directory (same logical tensors) keeps
    // bytes identical and tags general.source_format = torch_bin.
    let torch_dir = temp_dir("convert-copy-torch");
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::copy(dir.join(f), torch_dir.join(f)).unwrap();
    }
    write_torch_bin(&torch_dir.join("pytorch_model.bin"), &tensors, false);
    let out_torch = root.join("torch.gguf");
    let report_t = convert_ok(&torch_dir, &out_torch, "copy", false);
    assert_eq!(report_t.input_format, ModelFormat::TorchBin);
    let written_t = GgufFile::open(&out_torch).unwrap();
    assert_eq!(
        written_t.get_str("general.source_format"),
        Some("torch_bin")
    );
    for (a, b) in written.tensors().iter().zip(written_t.tensors().iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.dims, b.dims);
        assert_eq!(a.ty, b.ty);
        assert_eq!(
            written.tensor_bytes_of(a).unwrap(),
            written_t.tensor_bytes_of(b).unwrap()
        );
    }

    // Unsupported inputs.
    let ninfer = write_file(&root, "x.ninfer", b"NINFER\0\x03xx");
    assert!(matches!(
        convert_to_gguf(
            &ninfer,
            &root.join("n.gguf"),
            &opts(ConvertQuant::Copy, false)
        )
        .unwrap_err(),
        FormatError::UnsupportedFormat { .. }
    ));
    let onnx = write_file(&root, "x.onnx", b"\x08\x07");
    assert!(matches!(
        convert_to_gguf(
            &onnx,
            &root.join("o.gguf"),
            &opts(ConvertQuant::Copy, false)
        )
        .unwrap_err(),
        FormatError::Container { .. }
    ));
    let unknown = write_file(&root, "x.dat", b"garbage");
    assert!(matches!(
        convert_to_gguf(
            &unknown,
            &root.join("u.gguf"),
            &opts(ConvertQuant::Copy, false)
        )
        .unwrap_err(),
        FormatError::UnsupportedFormat { .. }
    ));

    // Quant spec parser.
    assert_eq!(ConvertQuant::parse("copy").unwrap(), ConvertQuant::Copy);
    assert_eq!(ConvertQuant::parse(" COPY ").unwrap(), ConvertQuant::Copy);
    assert!(matches!(
        ConvertQuant::parse("Q8-0").unwrap(),
        ConvertQuant::Target(loki_gguf::QuantTarget::Single(GgmlType::Q8_0))
    ));
    assert!(matches!(
        ConvertQuant::parse("q4_k_m").unwrap(),
        ConvertQuant::Target(loki_gguf::QuantTarget::Recipe(_))
    ));
    for (spec, needle) in [
        ("bogus", "unknown conversion target"),
        ("q4_0_4_4", "legacy"),
    ] {
        let err = ConvertQuant::parse(spec).unwrap_err();
        assert!(err.to_string().contains(needle), "{spec}: {err}");
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn convert_casts_q8_0_and_recipe_roundtrip() {
    let (dir, tensors) = make_hf_dir("convert-quant", 32, 1, 2, 1, 16, 64, 259);
    let root = temp_dir("convert-quant-out");
    let src = open_model(&dir).unwrap();

    // q8_0: every row-aligned tensor is quantized; 1-D 16-element biases fall
    // back to F32 and are reported.
    let q8 = root.join("model-q8_0.gguf");
    let rep = convert_ok(&dir, &q8, "q8_0", false);
    assert_eq!(rep.quant, "q8_0");
    assert_eq!(rep.converted_tensors, 13);
    assert_eq!(rep.copied_tensors, 2);
    assert_eq!(rep.fallback.len(), 2, "{:?}", rep.fallback);
    let fallback_names: Vec<&str> = rep.fallback.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(
        fallback_names,
        vec!["blk.0.attn_k.bias", "blk.0.attn_v.bias"]
    );
    for f in &rep.fallback {
        assert_eq!(f.requested, "q8_0");
        assert_eq!(f.actual, "f32");
        assert!(f.reason.contains("16"), "{}", f.reason);
    }
    let g8 = GgufFile::open(&q8).unwrap();
    for (src_t, out_t) in src.gguf.tensors().iter().zip(g8.tensors().iter()) {
        assert_eq!(src_t.name, out_t.name);
        assert_eq!(src_t.dims, out_t.dims);
        if out_t.name.ends_with("attn_k.bias") || out_t.name.ends_with("attn_v.bias") {
            assert_eq!(out_t.ty, GgmlType::F32);
            assert_eq!(
                src.gguf.tensor_bytes_of(src_t).unwrap(),
                g8.tensor_bytes_of(out_t).unwrap()
            );
        } else {
            assert_eq!(out_t.ty, GgmlType::Q8_0, "{}", out_t.name);
        }
        let a = src.gguf.tensor_f32(&src_t.name).unwrap();
        let b = g8.tensor_f32(&out_t.name).unwrap();
        let diff = max_abs_diff(&a, &b);
        assert!(diff < 0.01, "{} q8_0 diff {diff}", out_t.name);
    }

    // Deflate PyTorch .bin source produces byte-identical q8_0 output.
    let torch_dir = temp_dir("convert-quant-torch");
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::copy(dir.join(f), torch_dir.join(f)).unwrap();
    }
    write_torch_bin(&torch_dir.join("pytorch_model.bin"), &tensors, true);
    let q8_torch = root.join("model-q8_0-torch.gguf");
    let rep_t = convert_ok(&torch_dir, &q8_torch, "q8_0", false);
    assert_eq!(rep_t.input_format, ModelFormat::TorchBin);
    assert_eq!(rep_t.fallback.len(), 2);
    let g8t = GgufFile::open(&q8_torch).unwrap();
    for (a, b) in g8.tensors().iter().zip(g8t.tensors().iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.ty, b.ty);
        assert_eq!(
            g8.tensor_bytes_of(a).unwrap(),
            g8t.tensor_bytes_of(b).unwrap()
        );
    }

    // f16 and bf16 casts apply to every tensor (block size 1).
    for (quant, ty, tol) in [
        ("f16", GgmlType::F16, 0.002f32),
        ("bf16", GgmlType::BF16, 0.01f32),
    ] {
        let out = root.join(format!("model-{quant}.gguf"));
        let rep = convert_ok(&dir, &out, quant, false);
        assert_eq!(rep.converted_tensors, 15, "{quant}");
        assert_eq!(rep.copied_tensors, 0, "{quant}");
        assert!(rep.fallback.is_empty(), "{quant}");
        let g = GgufFile::open(&out).unwrap();
        for (src_t, out_t) in src.gguf.tensors().iter().zip(g.tensors().iter()) {
            assert_eq!(out_t.ty, ty, "{quant} {}", out_t.name);
            let a = src.gguf.tensor_f32(&src_t.name).unwrap();
            let b = g.tensor_f32(&out_t.name).unwrap();
            let diff = max_abs_diff(&a, &b);
            assert!(diff <= tol, "{quant} {} diff {diff}", out_t.name);
        }
    }

    // f32 cast from a BF16 checkpoint: every tensor is re-encoded as F32 and
    // dequantizes to the same values as the BF16 source.
    let bf16_dir = temp_dir("convert-bf16-src");
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::copy(dir.join(f), bf16_dir.join(f)).unwrap();
    }
    let bf16_tensors: Vec<StTensor> = tensors
        .iter()
        .map(|t| {
            let vals: Vec<f32> = t
                .data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            StTensor::bf16(t.name.clone(), &t.shape, &vals)
        })
        .collect();
    write_safetensors(&bf16_dir.join("model.safetensors"), &bf16_tensors);
    let bf16_src = open_model(&bf16_dir).unwrap();
    let f32_out = root.join("model-f32.gguf");
    let rep = convert_ok(&bf16_dir, &f32_out, "f32", false);
    assert_eq!(rep.converted_tensors, 15);
    assert!(rep.fallback.is_empty());
    let gf32 = GgufFile::open(&f32_out).unwrap();
    for (src_t, out_t) in bf16_src.gguf.tensors().iter().zip(gf32.tensors().iter()) {
        assert_eq!(out_t.ty, GgmlType::F32);
        let a = bf16_src.gguf.tensor_f32(&src_t.name).unwrap();
        let b = gf32.tensor_f32(&out_t.name).unwrap();
        assert_eq!(a, b, "{}", out_t.name);
    }

    // Mixed K-quant recipe on a 256-wide model: token_embd/output.weight and
    // second-half attn_v/ffn_down are promoted to Q6_K, other tensors Q4_K.
    let (big_dir, _) = make_hf_dir("convert-recipe", 256, 1, 4, 2, 64, 256, 259);
    let big_src = open_model(&big_dir).unwrap();
    let recipe_out = root.join("model-q4_k_m.gguf");
    let rep = convert_ok(&big_dir, &recipe_out, "q4_k_m", false);
    assert_eq!(rep.quant, "q4_k_m");
    // The 128-element k/v biases cannot fill a 256-element Q4_K row -> F32.
    assert_eq!(rep.fallback.len(), 2, "{:?}", rep.fallback);
    let fb_names: Vec<&str> = rep.fallback.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(fb_names, vec!["blk.0.attn_k.bias", "blk.0.attn_v.bias"]);
    assert_eq!(rep.copied_tensors, 2);
    assert_eq!(rep.converted_tensors, 13);
    let gr = GgufFile::open(&recipe_out).unwrap();
    for (src_t, out_t) in big_src.gguf.tensors().iter().zip(gr.tensors().iter()) {
        if out_t.name.ends_with("attn_k.bias") || out_t.name.ends_with("attn_v.bias") {
            assert_eq!(out_t.ty, GgmlType::F32, "{}", out_t.name);
            assert_eq!(
                big_src.gguf.tensor_bytes_of(src_t).unwrap(),
                gr.tensor_bytes_of(out_t).unwrap()
            );
            continue;
        }
        let expected = if matches!(
            out_t.name.as_str(),
            "token_embd.weight" | "output.weight" | "blk.0.attn_v.weight" | "blk.0.ffn_down.weight"
        ) {
            GgmlType::Q6_K
        } else {
            GgmlType::Q4_K
        };
        assert_eq!(out_t.ty, expected, "{}", out_t.name);
        let a = big_src.gguf.tensor_f32(&src_t.name).unwrap();
        let b = gr.tensor_f32(&out_t.name).unwrap();
        let diff = max_abs_diff(&a, &b);
        // 4/6-bit lossy K-quant: values are small (~0.08); allow loose error.
        assert!(diff < 0.06, "{} recipe diff {diff}", out_t.name);
    }

    // The converted file is inspectable and loadable through the format layer.
    let report = inspect(&recipe_out).unwrap();
    assert_eq!(report.format, "gguf");
    assert!(report.loadable);
    assert_eq!(report.architecture.as_deref(), Some("qwen2"));
}

fn partial_files(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd {
            let e = e.unwrap();
            let name = e.file_name().to_string_lossy().to_string();
            if name.ends_with(".partial") {
                out.push(name);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn convert_respects_materialize_budget_for_deflated_torch() {
    let (dir, tensors) = make_hf_dir("convert-budget", 32, 1, 2, 1, 16, 64, 259);
    let total_storage: u64 = tensors.iter().map(|t| t.data.len() as u64).sum();
    let torch_dir = temp_dir("convert-budget-torch");
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::copy(dir.join(f), torch_dir.join(f)).unwrap();
    }
    write_torch_bin(&torch_dir.join("pytorch_model.bin"), &tensors, true);
    let root = temp_dir("convert-budget-out");
    let out = root.join("model.gguf");

    // Budget 0 rejects before decompressing any storage and creates no output
    // or temporary file.
    let err = convert_to_gguf(
        &torch_dir,
        &out,
        &ConvertOptions {
            quant: ConvertQuant::Copy,
            force: false,
            max_materialize_bytes: 0,
        },
    )
    .unwrap_err();
    match err {
        FormatError::MaterializationRequired { needed, budget } => {
            assert!(needed > 0);
            assert_eq!(budget, 0);
        }
        other => panic!("expected MaterializationRequired, got {other:?}"),
    }
    assert!(!out.exists());
    assert!(
        partial_files(&root).is_empty(),
        "{:?}",
        partial_files(&root)
    );

    // total-1 is rejected at the cumulative total; exact budget succeeds.
    let err = convert_to_gguf(
        &torch_dir,
        &out,
        &ConvertOptions {
            quant: ConvertQuant::Copy,
            force: false,
            max_materialize_bytes: total_storage - 1,
        },
    )
    .unwrap_err();
    match err {
        FormatError::MaterializationRequired { needed, budget } => {
            assert_eq!(needed, total_storage);
            assert_eq!(budget, total_storage - 1);
        }
        other => panic!("expected MaterializationRequired, got {other:?}"),
    }
    assert!(!out.exists());

    let report = convert_to_gguf(
        &torch_dir,
        &out,
        &ConvertOptions {
            quant: ConvertQuant::Copy,
            force: false,
            max_materialize_bytes: total_storage,
        },
    )
    .unwrap();
    assert_eq!(report.materialized_bytes, total_storage);
    assert_eq!(
        report
            .warnings
            .iter()
            .filter(|w| w.contains("materialized") && w.contains("deflated"))
            .count(),
        1,
        "{:?}",
        report.warnings
    );
    assert!(
        partial_files(&root).is_empty(),
        "{:?}",
        partial_files(&root)
    );
    let written = GgufFile::open(&out).unwrap();
    let src = open_model(&dir).unwrap();
    for (a, b) in src.gguf.tensors().iter().zip(written.tensors().iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(
            src.gguf.tensor_bytes_of(a).unwrap(),
            written.tensor_bytes_of(b).unwrap()
        );
    }
}

#[test]
fn convert_atomic_failure_preserves_existing_output_and_cleans_temp() {
    let (dir, _) = make_hf_dir("convert-atomic", 32, 1, 2, 1, 16, 64, 259);
    let root = temp_dir("convert-atomic-out");
    let out = root.join("model.gguf");
    fs::write(&out, b"OLD-OUTPUT").unwrap();

    // Failure with --force (unsupported input) leaves the old target intact
    // and creates no temporary files.
    let bad = write_file(&root, "bad.dat", b"garbage");
    let err = convert_to_gguf(
        &bad,
        &out,
        &ConvertOptions {
            quant: ConvertQuant::Copy,
            force: true,
            max_materialize_bytes: loki_formats::DEFAULT_MAX_MATERIALIZE_BYTES,
        },
    )
    .unwrap_err();
    assert!(
        matches!(err, FormatError::UnsupportedFormat { .. }),
        "{err:?}"
    );
    assert_eq!(fs::read(&out).unwrap(), b"OLD-OUTPUT");
    assert!(
        partial_files(&root).is_empty(),
        "{:?}",
        partial_files(&root)
    );

    // Successful --force atomically replaces the old content with no temp left.
    let report = convert_ok(&dir, &out, "copy", true);
    assert_eq!(report.tensor_count, 15);
    assert_eq!(&fs::read(&out).unwrap()[..4], b"GGUF");
    assert!(
        partial_files(&root).is_empty(),
        "{:?}",
        partial_files(&root)
    );
    assert!(GgufFile::open(&out).is_ok());
}
