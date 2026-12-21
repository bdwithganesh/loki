//! Format detection, `inspect`, planned-format rejection and `architecture_of`.

mod common;

use std::fs;

use common::*;
use loki_formats::{architecture_of, detect_format, inspect, open_model, FormatError, ModelFormat};
use loki_gguf::{GgmlType, GgufBuilder, Value};

fn tiny_gguf(path: &std::path::Path, arch: &str, with_tokenizer: bool) {
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String(arch.into()));
    b.add_metadata("general.name", Value::String("gguf-test".into()));
    if arch != "unknownarch" {
        b.add_metadata(format!("{arch}.block_count"), Value::U32(1));
    }
    if with_tokenizer {
        b.add_metadata(
            "tokenizer.ggml.tokens",
            Value::Array {
                ty: 8,
                values: vec![Value::String("a".into()), Value::String("b".into())],
            },
        );
    }
    // 2x3 F32 tensor [in=2, out=3].
    let bytes: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
    b.add_tensor("token_embd.weight", &[2, 3], GgmlType::F32, bytes);
    fs::write(path, b.build().unwrap()).unwrap();
}

#[test]
fn detect_format_covers_files_dirs_and_magic() {
    let dir = temp_dir("detect");

    // GGUF by extension and by magic (extension-less file).
    let gguf = dir.join("model.gguf");
    tiny_gguf(&gguf, "llama", true);
    let d = detect_format(&gguf).unwrap();
    assert_eq!(d.format, ModelFormat::Gguf);
    assert!(!d.is_dir);
    assert_eq!(d.entry, gguf);
    let gguf_magic = dir.join("gguf-magic.bin");
    fs::copy(&gguf, &gguf_magic).unwrap();
    assert_eq!(
        detect_format(&gguf_magic).unwrap().format,
        ModelFormat::Gguf
    );

    // SafeTensors by extension and by header sniffing.
    let st = dir.join("w.safetensors");
    write_safetensors(&st, &[StTensor::new("a", "F32", &[1], vec![0u8; 4])]);
    assert_eq!(detect_format(&st).unwrap().format, ModelFormat::SafeTensors);
    let st_sniff = dir.join("weights.bin-renamed");
    fs::copy(&st, &st_sniff).unwrap();
    assert_eq!(
        detect_format(&st_sniff).unwrap().format,
        ModelFormat::SafeTensors
    );

    // HF directory with index, model.safetensors, or one arbitrary shard.
    let hf = dir.join("hf");
    fs::create_dir_all(&hf).unwrap();
    write_file(&hf, "config.json", b"{}");
    write_safetensors(
        &hf.join("model.safetensors"),
        &[StTensor::new("a", "F32", &[1], vec![0u8; 4])],
    );
    let d = detect_format(&hf).unwrap();
    assert_eq!(d.format, ModelFormat::SafeTensors);
    assert!(d.is_dir);
    assert_eq!(d.entry, hf);

    let hf_one = dir.join("hf-one");
    fs::create_dir_all(&hf_one).unwrap();
    write_file(&hf_one, "config.json", b"{}");
    write_safetensors(
        &hf_one.join("weights.safetensors"),
        &[StTensor::new("a", "F32", &[1], vec![0u8; 4])],
    );
    assert_eq!(
        detect_format(&hf_one).unwrap().format,
        ModelFormat::SafeTensors
    );

    let hf_multi = dir.join("hf-multi");
    fs::create_dir_all(&hf_multi).unwrap();
    write_safetensors(
        &hf_multi.join("a.safetensors"),
        &[StTensor::new("a", "F32", &[1], vec![0u8; 4])],
    );
    write_safetensors(
        &hf_multi.join("b.safetensors"),
        &[StTensor::new("b", "F32", &[1], vec![0u8; 4])],
    );
    assert!(matches!(
        detect_format(&hf_multi).unwrap_err(),
        FormatError::UnsupportedFormat { .. }
    ));

    // Directory with config only, and empty directory without config.
    let cfg_only = dir.join("cfg-only");
    fs::create_dir_all(&cfg_only).unwrap();
    write_file(&cfg_only, "config.json", b"{}");
    assert!(matches!(
        detect_format(&cfg_only).unwrap_err(),
        FormatError::UnsupportedFormat { .. }
    ));
    let empty = dir.join("empty");
    fs::create_dir_all(&empty).unwrap();
    assert!(matches!(
        detect_format(&empty).unwrap_err(),
        FormatError::MissingConfig { .. }
    ));

    // Planned formats are detected (not loadable yet).
    let zip = dir.join("pytorch_model.bin");
    fs::write(&zip, b"PK\x03\x04rest").unwrap();
    let d = detect_format(&zip).unwrap();
    assert_eq!(d.format, ModelFormat::TorchBin);
    assert!(
        d.notes.iter().any(|n| n.contains("planned")),
        "{:?}",
        d.notes
    );
    let zip_magic = dir.join("archive.dat");
    fs::write(&zip_magic, b"PK\x03\x04rest").unwrap();
    assert_eq!(
        detect_format(&zip_magic).unwrap().format,
        ModelFormat::TorchBin
    );
    let bin_dir = dir.join("bin-dir");
    fs::create_dir_all(&bin_dir).unwrap();
    write_file(&bin_dir, "config.json", b"{}");
    write_file(&bin_dir, "pytorch_model.bin", b"PK\x03\x04data");
    assert_eq!(
        detect_format(&bin_dir).unwrap().format,
        ModelFormat::TorchBin
    );

    let ninfer = dir.join("model.ninfer");
    fs::write(&ninfer, b"NINFER\0\x03more").unwrap();
    assert_eq!(
        detect_format(&ninfer).unwrap().format,
        ModelFormat::LegacyV3
    );
    let ninfer_sniff = dir.join("legacy.dat");
    fs::write(&ninfer_sniff, b"NINFER\0\x03more").unwrap();
    assert_eq!(
        detect_format(&ninfer_sniff).unwrap().format,
        ModelFormat::LegacyV3
    );

    let ggml = dir.join("old.bin");
    fs::write(&ggml, b"ggjt\x03\x00\x00\x00").unwrap();
    assert_eq!(
        detect_format(&ggml).unwrap().format,
        ModelFormat::GgmlLegacy
    );

    let onnx = dir.join("model.onnx");
    fs::write(&onnx, b"\x08\x07\x12\x00").unwrap();
    assert_eq!(detect_format(&onnx).unwrap().format, ModelFormat::Onnx);

    let unknown = dir.join("random.dat");
    fs::write(&unknown, b"hello world").unwrap();
    assert_eq!(
        detect_format(&unknown).unwrap().format,
        ModelFormat::Unknown
    );
    assert!(matches!(
        detect_format(&dir.join("missing")).unwrap_err(),
        FormatError::Io(_)
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn planned_formats_open_and_inspect_are_rejected_clearly() {
    let dir = temp_dir("planned");
    let cases: [(&str, &[u8], ModelFormat); 5] = [
        ("m.bin", b"PK\x03\x04xx", ModelFormat::TorchBin),
        ("m.ninfer", b"NINFER\0\x03xx", ModelFormat::LegacyV3),
        ("m.ggml", b"ggml\x01\x00\x00\x00", ModelFormat::GgmlLegacy),
        ("m.onnx", b"\x08\x07", ModelFormat::Onnx),
        ("m.unknown", b"garbage", ModelFormat::Unknown),
    ];
    for (name, bytes, expected) in cases {
        let path = write_file(&dir, name, bytes);
        assert_eq!(detect_format(&path).unwrap().format, expected);
        match open_model(&path).unwrap_err() {
            FormatError::UnsupportedFormat { detail, hint } => {
                assert!(
                    detail.contains("planned") || detail.contains("unrecognized"),
                    "{name}: {detail}"
                );
                assert!(hint.is_some(), "{name}");
            }
            other => panic!("{name}: expected UnsupportedFormat, got {other:?}"),
        }
        match inspect(&path).unwrap_err() {
            FormatError::UnsupportedFormat { .. } => {}
            other => panic!("{name}: expected UnsupportedFormat from inspect, got {other:?}"),
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn inspect_gguf_reports_fields_and_loadability() {
    let dir = temp_dir("inspect-gguf");
    let good = dir.join("good.gguf");
    tiny_gguf(&good, "llama", true);
    let report = inspect(&good).unwrap();
    assert_eq!(report.format, "gguf");
    assert_eq!(report.container, "gguf");
    assert_eq!(report.architecture.as_deref(), Some("llama"));
    assert_eq!(report.name.as_deref(), Some("gguf-test"));
    assert_eq!(report.tensor_count, 1);
    assert_eq!(report.total_params, 6);
    assert_eq!(report.total_tensor_bytes, 24);
    assert_eq!(report.dtypes.get("f32"), Some(&1));
    assert_eq!(report.shards.len(), 1);
    assert_eq!(report.shards[0].file, "good.gguf");
    assert_eq!(report.shards[0].tensor_bytes, 24);
    assert!(report.loadable, "{:?}", report.hint);
    assert!(report.hint.is_none());
    // JSON round-trip.
    let text = serde_json::to_string(&report).unwrap();
    let back: loki_formats::ModelReport = serde_json::from_str(&text).unwrap();
    assert_eq!(back.architecture.as_deref(), Some("llama"));
    assert_eq!(back.tensor_count, 1);

    // Unsupported architecture is valid GGUF but not loadable.
    let bad_arch = dir.join("badarch.gguf");
    tiny_gguf(&bad_arch, "unknownarch", true);
    let report = inspect(&bad_arch).unwrap();
    assert!(!report.loadable);
    assert!(report.hint.as_deref().unwrap().contains("unknownarch"));
    assert_eq!(report.architecture.as_deref(), Some("unknownarch"));

    // Missing embedded tokenizer is flagged as not loadable.
    let no_tok = dir.join("notok.gguf");
    tiny_gguf(&no_tok, "llama", false);
    let report = inspect(&no_tok).unwrap();
    assert!(!report.loadable);
    assert!(report.hint.is_some());
    assert!(
        report.warnings.iter().any(|w| w.contains("tokenizer")),
        "{:?}",
        report.warnings
    );

    // Synthesized marker from general.source_format surfaces as a warning.
    let synth = dir.join("synth.gguf");
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("llama".into()));
    b.add_metadata("general.source_format", Value::String("safetensors".into()));
    b.add_metadata(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: vec![Value::String("a".into())],
        },
    );
    b.add_tensor("t", &[1], GgmlType::F32, vec![0u8; 4]);
    fs::write(&synth, b.build().unwrap()).unwrap();
    let report = inspect(&synth).unwrap();
    assert!(report.loadable);
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("synthetic") || w.contains("source_format")),
        "{:?}",
        report.warnings
    );

    // Malformed GGUF surfaces the native GGUF error variant.
    let corrupt = dir.join("corrupt.gguf");
    write_file(&dir, "corrupt.gguf", b"XXXX0000000000000000000000");
    let err = inspect(&corrupt).unwrap_err();
    assert!(matches!(err, FormatError::Gguf(_)), "{err:?}");

    // Standalone corrupt SafeTensors surfaces InvalidHeader.
    let bad_st = write_file(&dir, "bad.safetensors", b"bad");
    let err = inspect(&bad_st).unwrap_err();
    assert!(matches!(err, FormatError::InvalidHeader { .. }), "{err:?}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn architecture_of_reads_headers_only() {
    let dir = temp_dir("arch-of");
    // GGUF.
    let gguf = dir.join("model.gguf");
    tiny_gguf(&gguf, "qwen4exp", false);
    assert_eq!(architecture_of(&gguf).as_deref(), Some("qwen4exp"));
    let gguf2 = dir.join("llama.gguf");
    tiny_gguf(&gguf2, "llama", true);
    assert_eq!(architecture_of(&gguf2).as_deref(), Some("llama"));
    // GGUF magic without extension.
    let magic = dir.join("magic-model");
    fs::copy(&gguf2, &magic).unwrap();
    assert_eq!(architecture_of(&magic).as_deref(), Some("llama"));

    // HF directory configs: supported, qwen4exp guard hint, unsupported.
    for (tag, cfg, expected) in [
        ("qwen2", serde_json::to_vec(&tiny_config("qwen2", "Qwen2ForCausalLM")).unwrap(), Some("qwen2")),
        (
            "qwen4",
            serde_json::to_vec(&serde_json::json!({"model_type": "qwen4_exp_text", "architectures": ["Qwen4ExpForCausalLM"]})).unwrap(),
            Some("qwen4exp"),
        ),
        (
            "other",
            serde_json::to_vec(&serde_json::json!({"model_type": "mistral3", "architectures": ["Mistral3ForCausalLM"]})).unwrap(),
            None,
        ),
    ] {
        let d = dir.join(tag);
        fs::create_dir_all(&d).unwrap();
        write_file(&d, "config.json", &cfg);
        assert_eq!(architecture_of(&d).as_deref(), expected, "{tag}");
    }

    // Standalone SafeTensors with a sibling config.
    let st_dir = dir.join("st");
    fs::create_dir_all(&st_dir).unwrap();
    write_file(
        &st_dir,
        "config.json",
        &serde_json::to_vec(&tiny_config("llama", "LlamaForCausalLM")).unwrap(),
    );
    let st = st_dir.join("model.safetensors");
    write_safetensors(&st, &[StTensor::new("a", "F32", &[1], vec![0u8; 4])]);
    assert_eq!(architecture_of(&st).as_deref(), Some("llama"));

    // Missing/invalid files and malformed configs return None.
    assert!(architecture_of(&dir.join("nope.gguf")).is_none());
    let bad_cfg = dir.join("badcfg");
    fs::create_dir_all(&bad_cfg).unwrap();
    write_file(&bad_cfg, "config.json", b"{not json");
    assert!(architecture_of(&bad_cfg).is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn missing_explicit_gguf_keeps_gguf_io_error() {
    let dir = temp_dir("open-missing-gguf");
    let missing = dir.join("missing.gguf");
    match open_model(&missing).unwrap_err() {
        FormatError::Gguf(loki_gguf::GgufError::Io(_)) => {}
        other => panic!("expected Gguf(Io) for missing .gguf, got {other:?}"),
    }
    match inspect(&missing).unwrap_err() {
        FormatError::Gguf(loki_gguf::GgufError::Io(_)) => {}
        other => panic!("expected Gguf(Io) from inspect(missing .gguf), got {other:?}"),
    }
    // Non-GGUF missing paths still use the format-layer I/O error.
    match open_model(&dir.join("missing.safetensors")).unwrap_err() {
        FormatError::Io(_) => {}
        other => panic!("expected FormatError::Io, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn materialization_hints_point_to_planned_convert() {
    let msg = FormatError::MaterializationRequired {
        needed: 4096,
        budget: 1024,
    }
    .to_string();
    assert!(msg.contains("--max-materialize-mib"), "{msg}");
    assert!(
        msg.contains("planned") && msg.contains("not yet available"),
        "{msg}"
    );
    assert!(!msg.contains("run `loki convert"), "{msg}");
}
