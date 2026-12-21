//! Format detection, `inspect`, inspect-only rejection and `architecture_of`.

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

    // PyTorch zip checkpoints are detected by extension and by PK magic.
    let zip = dir.join("pytorch_model.bin");
    fs::write(&zip, b"PK\x03\x04rest").unwrap();
    let d = detect_format(&zip).unwrap();
    assert_eq!(d.format, ModelFormat::TorchBin);
    assert!(
        d.notes.iter().any(|n| n.contains("PyTorch zip archive")),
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
    let ggjt_rev = dir.join("old-rev.bin");
    fs::write(&ggjt_rev, b"tjgg\x03\x00\x00\x00").unwrap();
    assert_eq!(
        detect_format(&ggjt_rev).unwrap().format,
        ModelFormat::GgmlLegacy
    );
    let ggml_old = dir.join("old-ggml.bin");
    fs::write(&ggml_old, b"lmgg\x03\x00\x00\x00").unwrap();
    assert_eq!(
        detect_format(&ggml_old).unwrap().format,
        ModelFormat::GgmlLegacy
    );
    let onnx = dir.join("model.onnx");
    fs::write(&onnx, b"\x08\x07\x12\x00").unwrap();
    assert_eq!(detect_format(&onnx).unwrap().format, ModelFormat::Onnx);

    let h5 = dir.join("weights.h5");
    fs::write(&h5, b"\x89HDF\r\n\x1a\nrest").unwrap();
    assert_eq!(detect_format(&h5).unwrap().format, ModelFormat::Unknown);
    let tflite = dir.join("m.tflite");
    fs::write(&tflite, b"\x00\x00\x00\x00TFL3rest").unwrap();
    assert_eq!(detect_format(&tflite).unwrap().format, ModelFormat::Unknown);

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
fn unsupported_and_planned_formats_are_rejected_clearly() {
    let dir = temp_dir("planned");
    // Legacy v3 containers are parsed; a truncated header is a container error.
    let ninfer = write_file(&dir, "m.ninfer", b"NINFER\0\x03xx");
    assert_eq!(
        detect_format(&ninfer).unwrap().format,
        ModelFormat::LegacyV3
    );
    match open_model(&ninfer).unwrap_err() {
        FormatError::Container { detail } => {
            assert!(detail.contains("shorter than"), "{detail}");
        }
        other => panic!("expected Container, got {other:?}"),
    }
    assert!(matches!(
        inspect(&ninfer).unwrap_err(),
        FormatError::Container { .. }
    ));

    // Unknown garbage stays an unrecognized format.
    let unknown = write_file(&dir, "m.unknown", b"garbage");
    assert_eq!(
        detect_format(&unknown).unwrap().format,
        ModelFormat::Unknown
    );
    match open_model(&unknown).unwrap_err() {
        FormatError::UnsupportedFormat { detail, hint } => {
            assert!(detail.contains("recognized"), "{detail}");
            assert!(hint.is_some());
        }
        other => panic!("expected UnsupportedFormat, got {other:?}"),
    }
    assert!(matches!(
        inspect(&unknown).unwrap_err(),
        FormatError::UnsupportedFormat { .. }
    ));

    // Corrupt zip/pickle, legacy GGML and ONNX now surface parse errors.
    let bad_zip = write_file(&dir, "m.bin", b"PK\x03\x04xx");
    assert_eq!(
        detect_format(&bad_zip).unwrap().format,
        ModelFormat::TorchBin
    );
    assert!(matches!(
        open_model(&bad_zip).unwrap_err(),
        FormatError::Zip { .. }
    ));
    assert!(matches!(
        inspect(&bad_zip).unwrap_err(),
        FormatError::Zip { .. }
    ));
    let bad_ggml = write_file(&dir, "m.ggml", b"ggml\x01\x00\x00\x00");
    assert_eq!(
        detect_format(&bad_ggml).unwrap().format,
        ModelFormat::GgmlLegacy
    );
    assert!(matches!(
        open_model(&bad_ggml).unwrap_err(),
        FormatError::Container { .. }
    ));
    let bad_onnx = write_file(&dir, "m.onnx", b"\x08\x07");
    assert_eq!(detect_format(&bad_onnx).unwrap().format, ModelFormat::Onnx);
    assert!(matches!(
        open_model(&bad_onnx).unwrap_err(),
        FormatError::Container { .. }
    ));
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
fn muse_glimmer_gguf_reports_loadable() {
    let dir = temp_dir("inspect-muse-glimmer");
    let path = dir.join("muse-glimmer.gguf");
    tiny_gguf(&path, "muse-glimmer", true);
    let report = inspect(&path).unwrap();
    assert_eq!(report.format, "gguf");
    assert_eq!(report.architecture.as_deref(), Some("muse-glimmer"));
    assert!(report.loadable, "hint: {:?}", report.hint);
    assert!(report.hint.is_none());
    assert_eq!(report.tensor_count, 1);
    assert_eq!(architecture_of(&path).as_deref(), Some("muse-glimmer"));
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
fn materialization_hints_point_to_convert() {
    let msg = FormatError::MaterializationRequired {
        needed: 4096,
        budget: 1024,
    }
    .to_string();
    assert!(msg.contains("--max-materialize-mib"), "{msg}");
    assert!(msg.contains("loki convert <src> -o model.gguf"), "{msg}");
    assert!(!msg.contains("not yet available"), "{msg}");
}

// ---------------------------------------------------------------------------
// Legacy GGML and ONNX inspect-only tests
// ---------------------------------------------------------------------------

use loki_formats::ggml_legacy::GgmlHeader;
use loki_formats::onnx::OnnxSummary;

struct LegacyTensorSpec {
    name: &'static str,
    dims: &'static [u32],
    dtype: u32,
    data: &'static [u8],
}

static LEGACY_F32_512: [u8; 512] = [0u8; 512];
static LEGACY_F16_128: [u8; 128] = [0u8; 128];
static LEGACY_Q4_36: [u8; 36] = [0u8; 36];

fn legacy_tensors() -> Vec<LegacyTensorSpec> {
    vec![
        LegacyTensorSpec {
            name: "tok_embeddings.weight",
            dims: &[8, 16],
            dtype: 0,
            data: &LEGACY_F32_512,
        },
        LegacyTensorSpec {
            name: "layers.0.feed_forward.w1.weight",
            dims: &[8, 16],
            dtype: 0,
            data: &LEGACY_F32_512,
        },
        LegacyTensorSpec {
            name: "layers.0.attention.wq.weight",
            dims: &[8, 8],
            dtype: 1,
            data: &LEGACY_F16_128,
        },
        LegacyTensorSpec {
            name: "layers.0.attention.wv.weight",
            dims: &[32, 2],
            dtype: 2,
            data: &LEGACY_Q4_36,
        },
    ]
}

fn build_legacy_ggml(
    magic: &[u8; 4],
    version: Option<u32>,
    ftype: u32,
    with_scores: bool,
    pad: bool,
    tensors: &[LegacyTensorSpec],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(magic);
    if let Some(v) = version {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for x in [3u32, 8, 4, 2, 1, 4, ftype] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for tok in [&b"<unk>"[..], &b"<s>"[..], &b"</s>"[..]] {
        out.extend_from_slice(&(tok.len() as u32).to_le_bytes());
        out.extend_from_slice(tok);
        if with_scores {
            out.extend_from_slice(&0.5f32.to_le_bytes());
        }
    }
    for t in tensors {
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        out.extend_from_slice(&(t.name.len() as u32).to_le_bytes());
        out.extend_from_slice(&t.dtype.to_le_bytes());
        for d in t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(t.name.as_bytes());
        if pad {
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        out.extend_from_slice(t.data);
    }
    out
}

#[test]
fn legacy_ggml_inspect_and_rejections() {
    let dir = temp_dir("ggml-legacy");
    let tensors = legacy_tensors();
    let ggjt = build_legacy_ggml(b"tjgg", Some(3), 2, true, true, &tensors);
    let path = write_file(&dir, "model.ggjt.bin", &ggjt);
    let header = GgmlHeader::parse(&path).unwrap();
    assert_eq!(header.format_label(), "ggjt v3");
    assert_eq!(header.n_vocab, 3);
    assert_eq!(header.n_embd, 8);
    assert_eq!(header.n_layer, 1);
    assert_eq!(header.n_ff, 16);
    assert_eq!(header.ftype_name, "mostly_q4_0");
    assert!(header.vocab_has_scores);
    assert_eq!(header.tensors.len(), 4);
    assert_eq!(header.tensors[0].name, "tok_embeddings.weight");
    assert_eq!(header.tensors[0].dims, vec![8, 16]);
    assert_eq!(header.tensors[0].ty, GgmlType::F32);
    assert_eq!(header.tensors[0].numel, 128);
    assert_eq!(header.tensors[0].byte_len, 512);
    assert_eq!(header.tensors[3].ty, GgmlType::Q4_0);
    assert_eq!(header.tensors[3].byte_len, 36);

    let report = inspect(&path).unwrap();
    assert_eq!(report.format, "ggml_legacy");
    assert_eq!(report.container, "ggjt-v3");
    assert_eq!(report.architecture.as_deref(), Some("llama"));
    assert_eq!(report.tensor_count, 4);
    assert_eq!(report.total_params, 384);
    assert_eq!(report.total_tensor_bytes, 1188);
    assert_eq!(report.dtypes.get("f32"), Some(&2));
    assert_eq!(report.dtypes.get("f16"), Some(&1));
    assert_eq!(report.dtypes.get("q4_0"), Some(&1));
    assert!(!report.loadable);
    assert!(report
        .hint
        .as_deref()
        .unwrap()
        .contains("legacy pre-GGUF checkpoint"));
    assert!(report.hint.as_deref().unwrap().contains("convert to GGUF"));
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("n_vocab=3") && w.contains("n_ff=16")),
        "{:?}",
        report.warnings
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("ftype=2 (mostly_q4_0)")),
        "{:?}",
        report.warnings
    );
    assert!(
        report.warnings.iter().any(|w| w.contains("with scores")),
        "{:?}",
        report.warnings
    );
    assert_eq!(report.shards.len(), 1);
    assert_eq!(report.shards[0].bytes, ggjt.len() as u64);
    let json = serde_json::to_string(&report).unwrap();
    let back: loki_formats::ModelReport = serde_json::from_str(&json).unwrap();
    assert_eq!(back.tensor_count, 4);
    match open_model(&path).unwrap_err() {
        FormatError::NotLoadable { format, hint, .. } => {
            assert_eq!(format, "ggml_legacy");
            assert!(hint.unwrap().contains("original toolchain"));
        }
        other => panic!("expected NotLoadable, got {other:?}"),
    }

    // Original ggml magic has no version field and no vocab scores / padding.
    let old = build_legacy_ggml(b"lmgg", None, 1, false, false, &tensors);
    let old_path = write_file(&dir, "old.ggml", &old);
    let h = GgmlHeader::parse(&old_path).unwrap();
    assert_eq!(h.format_label(), "ggml v1");
    assert!(!h.vocab_has_scores);
    assert_eq!(h.n_ff, 16);
    let rep = inspect(&old_path).unwrap();
    assert_eq!(rep.container, "ggml-v1");
    assert!(
        rep.warnings.iter().any(|w| w.contains("without scores")),
        "{:?}",
        rep.warnings
    );

    // ggmf v1 (scores, no padding) and ggla v1 (scores + padding), plus the
    // human-readable magic spelling.
    for (magic, version, scores, pad, label) in [
        (&b"fmgg"[..], 1u32, true, false, "ggmf v1"),
        (&b"aglg"[..], 1u32, true, true, "ggla v1"),
        (&b"ggjt"[..], 3u32, true, true, "ggjt v3"),
    ] {
        let bytes = build_legacy_ggml(
            magic.try_into().unwrap(),
            Some(version),
            0,
            scores,
            pad,
            &tensors,
        );
        let p = write_file(&dir, &format!("m-{label}.bin"), &bytes);
        assert_eq!(
            inspect(&p).unwrap().container,
            label.replace(' ', "-"),
            "{label}"
        );
        assert_eq!(detect_format(&p).unwrap().format, ModelFormat::GgmlLegacy);
    }

    // Rejections.
    let err = inspect(&write_file(&dir, "trunc-header.ggml", &ggjt[..20])).unwrap_err();
    assert!(matches!(err, FormatError::Container { .. }), "{err:?}");
    let bad_ver = build_legacy_ggml(b"tjgg", Some(4), 0, true, true, &tensors);
    let err = inspect(&write_file(&dir, "bad-ver.ggml", &bad_ver)).unwrap_err();
    assert!(
        err.to_string().contains("unsupported ggjt version 4"),
        "{err}"
    );
    let bad_ftype = build_legacy_ggml(b"tjgg", Some(3), 99, true, true, &tensors);
    let err = inspect(&write_file(&dir, "bad-ftype.ggml", &bad_ftype)).unwrap_err();
    assert!(
        err.to_string().contains("unsupported legacy GGML ftype 99"),
        "{err}"
    );
    let err = inspect(&write_file(&dir, "bad-magic.ggml", b"XXXX00000000")).unwrap_err();
    assert!(err.to_string().contains("unrecognized magic"), "{err}");
    // Truncated tensor payload.
    let err = inspect(&write_file(
        &dir,
        "trunc-data.ggml",
        &ggjt[..ggjt.len() - 10],
    ))
    .unwrap_err();
    assert!(err.to_string().contains("payload needs"), "{err}");
    // Clone with zero dimension / bugus dtype / absurd n_vocab.
    let mut zero_tensors = legacy_tensors();
    zero_tensors[0].dims = &[0, 16];
    zero_tensors[0].data = &[];
    let err = inspect(&write_file(
        &dir,
        "zero-dim.ggml",
        &build_legacy_ggml(b"tjgg", Some(3), 0, true, true, &zero_tensors),
    ))
    .unwrap_err();
    assert!(err.to_string().contains("zero dimension"), "{err}");
    let mut bad_dtype = legacy_tensors();
    bad_dtype[0].dtype = 999;
    bad_dtype[0].data = &[];
    let err = inspect(&write_file(
        &dir,
        "bad-dtype.ggml",
        &build_legacy_ggml(b"tjgg", Some(3), 0, true, true, &bad_dtype),
    ))
    .unwrap_err();
    assert!(
        err.to_string().contains("unknown GGML type id 999"),
        "{err}"
    );
    let mut huge_vocab = ggjt.clone();
    // magic(4) + version(4) -> n_vocab at offset 8
    huge_vocab[8..12].copy_from_slice(&3_000_000u32.to_le_bytes());
    let err = inspect(&write_file(&dir, "huge-vocab.ggml", &huge_vocab)).unwrap_err();
    assert!(err.to_string().contains("invalid n_vocab"), "{err}");
    // n_dims = 5
    let five_dims = build_legacy_ggml(
        b"tjgg",
        Some(3),
        0,
        true,
        true,
        &[LegacyTensorSpec {
            name: "x",
            dims: &[1, 1, 1, 1, 1],
            dtype: 0,
            data: &[0u8; 4],
        }],
    );
    let err = inspect(&write_file(&dir, "five-dims.ggml", &five_dims)).unwrap_err();
    assert!(
        err.to_string().contains("invalid dimension count 5"),
        "{err}"
    );
    // Invalid UTF-8 tensor name.
    let name_off = {
        // magic(4) + version(4) + hparams(28) + vocab(3 entries: 36) +
        // tensor header(12) + one dim(4) => first byte of the tensor name.
        8 + 28 + 36 + 12 + 4
    };
    let mut bad_utf8 = build_legacy_ggml(
        b"tjgg",
        Some(3),
        0,
        true,
        true,
        &[LegacyTensorSpec {
            name: "x",
            dims: &[1],
            dtype: 0,
            data: &[0u8; 4],
        }],
    );
    assert_eq!(&bad_utf8[name_off..name_off + 1], b"x");
    bad_utf8[name_off] = 0xff;
    let err = inspect(&write_file(&dir, "bad-utf8-name.ggml", &bad_utf8)).unwrap_err();
    assert!(err.to_string().contains("not valid UTF-8"), "{err}");
}

// --- minimal protobuf encoding for ONNX fixtures ---

fn onnx_varint(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
    out
}

fn onnx_varint_field(field: u64, v: u64) -> Vec<u8> {
    let mut out = onnx_varint((field << 3) | 0);
    out.extend_from_slice(&onnx_varint(v));
    out
}

fn onnx_len_field(field: u64, data: &[u8]) -> Vec<u8> {
    let mut out = onnx_varint((field << 3) | 2);
    out.extend_from_slice(&onnx_varint(data.len() as u64));
    out.extend_from_slice(data);
    out
}

fn onnx_tensor(
    name: &str,
    dtype: Option<u64>,
    dims: &[u64],
    packed_dims: bool,
    raw_len: usize,
) -> Vec<u8> {
    let mut t = Vec::new();
    if packed_dims {
        let mut packed = Vec::new();
        for &d in dims {
            packed.extend_from_slice(&onnx_varint(d));
        }
        t.extend_from_slice(&onnx_len_field(1, &packed));
    } else {
        for &d in dims {
            t.extend_from_slice(&onnx_varint_field(1, d));
        }
    }
    if let Some(dt) = dtype {
        t.extend_from_slice(&onnx_varint_field(2, dt));
    }
    t.extend_from_slice(&onnx_len_field(8, name.as_bytes()));
    if raw_len > 0 {
        t.extend_from_slice(&onnx_len_field(9, &vec![0u8; raw_len]));
    }
    t
}

/// `dims`: `(label, numeric_value_or_symbol)`.
fn onnx_value_info(name: &str, elem_type: u64, dims: &[(&str, Option<i64>)]) -> Vec<u8> {
    let mut shape = Vec::new();
    for (label, value) in dims {
        let mut dim = Vec::new();
        match value {
            Some(v) => dim.extend_from_slice(&onnx_varint_field(1, *v as u64)),
            None => dim.extend_from_slice(&onnx_len_field(2, label.as_bytes())),
        }
        shape.extend_from_slice(&onnx_len_field(1, &dim));
    }
    let mut tensor_type = onnx_varint_field(1, elem_type);
    tensor_type.extend_from_slice(&onnx_len_field(2, &shape));
    let type_proto = onnx_len_field(1, &tensor_type);
    let mut vi = onnx_len_field(1, name.as_bytes());
    vi.extend_from_slice(&onnx_len_field(2, &type_proto));
    vi
}

fn build_onnx_model() -> Vec<u8> {
    let mut graph = Vec::new();
    // Two nodes (NodeProto bytes are counted, not interpreted).
    graph.extend_from_slice(&onnx_len_field(1, &onnx_len_field(3, b"Add")));
    graph.extend_from_slice(&onnx_len_field(1, &onnx_len_field(3, b"MatMul")));
    graph.extend_from_slice(&onnx_len_field(2, b"tiny_graph"));
    graph.extend_from_slice(&onnx_len_field(
        5,
        &onnx_tensor("W", Some(1), &[4, 8], true, 128),
    ));
    graph.extend_from_slice(&onnx_len_field(
        5,
        &onnx_tensor("bias", Some(10), &[8], false, 0),
    ));
    graph.extend_from_slice(&onnx_len_field(
        5,
        &onnx_tensor("ids", Some(7), &[4], false, 0),
    ));
    graph.extend_from_slice(&onnx_len_field(
        11,
        &onnx_value_info("input_ids", 7, &[("batch", None), ("4", Some(4))]),
    ));
    graph.extend_from_slice(&onnx_len_field(
        12,
        &onnx_value_info("logits", 1, &[("batch", None), ("16", Some(16))]),
    ));
    let mut opset = onnx_varint_field(2, 17);
    opset.extend_from_slice(&onnx_len_field(1, b""));
    let mut model = Vec::new();
    model.extend_from_slice(&onnx_varint_field(1, 8));
    model.extend_from_slice(&onnx_len_field(2, b"loki-test"));
    model.extend_from_slice(&onnx_len_field(3, b"1.0"));
    model.extend_from_slice(&onnx_len_field(7, &graph));
    model.extend_from_slice(&onnx_len_field(8, &opset));
    model
}

#[test]
fn onnx_inspect_and_rejections() {
    let dir = temp_dir("onnx");
    let bytes = build_onnx_model();
    let path = write_file(&dir, "model.onnx", &bytes);
    assert_eq!(detect_format(&path).unwrap().format, ModelFormat::Onnx);
    let summary = OnnxSummary::parse(&path).unwrap();
    assert_eq!(summary.ir_version, Some(8));
    assert_eq!(summary.producer_name.as_deref(), Some("loki-test"));
    assert_eq!(summary.producer_version.as_deref(), Some("1.0"));
    assert_eq!(summary.opsets, vec![(String::new(), 17)]);
    assert_eq!(summary.graph_name.as_deref(), Some("tiny_graph"));
    assert_eq!(summary.node_count, 2);
    assert_eq!(summary.inputs.len(), 1);
    assert_eq!(summary.inputs[0].describe(), "input_ids: INT64[batch, 4]");
    assert_eq!(summary.outputs.len(), 1);
    assert_eq!(summary.outputs[0].describe(), "logits: FLOAT[batch, 16]");
    assert_eq!(summary.initializers.len(), 3);
    assert_eq!(summary.initializers[0].name, "W");
    assert_eq!(summary.initializers[0].dims, vec![4, 8]);
    assert_eq!(summary.initializers[0].byte_len, 128);
    assert!(summary.initializers[0].has_raw_data);

    let report = inspect(&path).unwrap();
    assert_eq!(report.format, "onnx");
    assert_eq!(report.container, "onnx");
    assert_eq!(report.architecture, None);
    assert_eq!(report.name.as_deref(), Some("tiny_graph"));
    assert_eq!(report.tensor_count, 3);
    assert_eq!(report.total_params, 44);
    assert_eq!(report.total_tensor_bytes, 176);
    assert_eq!(report.dtypes.get("FLOAT"), Some(&1));
    assert_eq!(report.dtypes.get("FLOAT16"), Some(&1));
    assert_eq!(report.dtypes.get("INT64"), Some(&1));
    assert!(!report.loadable);
    assert!(report.hint.as_deref().unwrap().contains("inspect-only"));
    assert!(
        report.warnings.iter().any(|w| w.contains("ir_version: 8")),
        "{:?}",
        report.warnings
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("producer: loki-test 1.0")),
        "{:?}",
        report.warnings
    );
    assert!(
        report.warnings.iter().any(|w| w.contains("ai.onnx v17")),
        "{:?}",
        report.warnings
    );
    assert!(
        report.warnings.iter().any(|w| w.contains("graph nodes: 2")),
        "{:?}",
        report.warnings
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("inputs (1): input_ids: INT64[batch, 4]")),
        "{:?}",
        report.warnings
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("outputs (1): logits: FLOAT[batch, 16]")),
        "{:?}",
        report.warnings
    );
    assert_eq!(report.shards[0].bytes, bytes.len() as u64);
    assert_eq!(report.shards[0].tensor_bytes, 176);
    assert_eq!(report.shards[0].file, "model.onnx");
    match open_model(&path).unwrap_err() {
        FormatError::NotLoadable { format, .. } => assert_eq!(format, "onnx"),
        other => panic!("expected NotLoadable, got {other:?}"),
    }

    // Malformed inputs.
    let cases: Vec<(&str, Vec<u8>, &str)> = vec![
        ("empty.onnx", Vec::new(), "empty"),
        ("trunc-varint.onnx", vec![0x08, 0x80], "truncated varint"),
        ("group.onnx", vec![0x0b], "group"),
        ("no-graph.onnx", vec![0x08, 0x07], "no graph"),
        (
            "trunc-len.onnx",
            vec![0x12, 0x10, b'a'],
            "truncated length-delimited",
        ),
        (
            "bad-utf8.onnx",
            {
                let mut m = onnx_len_field(2, b"\xff\xfe");
                m.extend_from_slice(&onnx_len_field(7, &[]));
                m
            },
            "UTF-8",
        ),
        (
            "bad-tensor.onnx",
            {
                let mut g = onnx_len_field(5, &onnx_varint_field(1, 2));
                g.extend_from_slice(&onnx_len_field(8, b"x"));
                let mut m = onnx_len_field(7, &g);
                m.truncate(m.len());
                m
            },
            "data_type",
        ),
        (
            "neg-dim.onnx",
            {
                let mut packed = Vec::new();
                packed.extend_from_slice(&onnx_varint(u64::MAX));
                let mut t = onnx_len_field(1, &packed);
                t.extend_from_slice(&onnx_varint_field(2, 1));
                let g = onnx_len_field(5, &t);
                onnx_len_field(7, &g)
            },
            "out of range",
        ),
        (
            "rank65.onnx",
            {
                let mut packed = Vec::new();
                for _ in 0..65 {
                    packed.extend_from_slice(&onnx_varint(1));
                }
                let mut t = onnx_len_field(1, &packed);
                t.extend_from_slice(&onnx_varint_field(2, 1));
                let g = onnx_len_field(5, &t);
                onnx_len_field(7, &g)
            },
            "rank exceeds",
        ),
    ];
    for (name, data, needle) in cases {
        let p = write_file(&dir, name, &data);
        let err = inspect(&p).unwrap_err();
        assert!(
            matches!(err, FormatError::Container { .. }),
            "{name}: {err:?}"
        );
        assert!(
            err.to_string()
                .to_lowercase()
                .contains(&needle.to_lowercase()),
            "{name}: {err}"
        );
    }
}

#[test]
fn unknown_nonloadable_containers_report_metadata() {
    let dir = temp_dir("nonloadable");
    let cases: [(&str, &[u8], &str); 4] = [
        ("m.tflite", b"\x00\x00\x00\x00TFL3rest", "tflite"),
        ("m.pb", b"arbitrary protobuf", "tensorflow-pb"),
        ("m.h5", b"\x89HDF\r\n\x1a\nrest", "hdf5"),
        ("m.npz", b"PK\x03\x04not-a-model", "numpy-npz"),
    ];
    for (name, bytes, kind) in cases {
        let p = write_file(&dir, name, bytes);
        assert_eq!(
            detect_format(&p).unwrap().format,
            ModelFormat::Unknown,
            "{name}"
        );
        let rep = inspect(&p).unwrap();
        assert_eq!(rep.format, kind, "{name}");
        assert!(!rep.loadable);
        assert_eq!(rep.tensor_count, 0);
        assert_eq!(rep.shards[0].bytes, bytes.len() as u64);
        assert!(
            rep.hint.as_deref().unwrap().contains("non-loadable"),
            "{name}"
        );
        assert!(matches!(
            open_model(&p).unwrap_err(),
            FormatError::UnsupportedFormat { .. }
        ));
    }
}

#[test]
fn onnx_repeated_field_caps_and_unknown_initializer_sizes() {
    // Flood opset_import with cap+1 empty entries (tiny payload, must reject
    // before unbounded allocation).
    let mut opset_flood = Vec::new();
    let empty_opset = onnx_len_field(8, &[]);
    for _ in 0..=loki_formats::onnx::MAX_OPSETS {
        opset_flood.extend_from_slice(&empty_opset);
    }
    opset_flood.extend_from_slice(&onnx_len_field(7, &[]));
    let err = loki_formats::onnx::OnnxSummary::parse_bytes(&opset_flood).unwrap_err();
    assert!(
        err.to_string()
            .contains("opset_import count exceeds limit 1024"),
        "{err}"
    );

    // Flood graph inputs and outputs with cap+1 empty ValueInfos each.
    let cap = loki_formats::onnx::MAX_IO;
    let mut graph_flood = Vec::new();
    let empty_input = onnx_len_field(11, &[]);
    for _ in 0..=cap {
        graph_flood.extend_from_slice(&empty_input);
    }
    let model_inputs = onnx_len_field(7, &graph_flood);
    let err = loki_formats::onnx::OnnxSummary::parse_bytes(&model_inputs).unwrap_err();
    assert!(
        err.to_string().contains("graph input count exceeds limit"),
        "{err}"
    );
    let mut graph_out = Vec::new();
    let empty_output = onnx_len_field(12, &[]);
    for _ in 0..=cap {
        graph_out.extend_from_slice(&empty_output);
    }
    let model_outputs = onnx_len_field(7, &graph_out);
    let err = loki_formats::onnx::OnnxSummary::parse_bytes(&model_outputs).unwrap_err();
    assert!(
        err.to_string().contains("graph output count exceeds limit"),
        "{err}"
    );

    // Unknown-size initializers: STRING with string_data, INT4/UINT4 sub-byte
    // types, and external-data FLOAT must not contribute fabricated bytes.
    let mut t_string = Vec::new();
    t_string.extend_from_slice(&onnx_len_field(1, &onnx_varint(2)));
    t_string.extend_from_slice(&onnx_varint_field(2, 8)); // STRING
    t_string.extend_from_slice(&onnx_len_field(6, b"ab")); // string_data
    t_string.extend_from_slice(&onnx_len_field(8, b"s"));
    let mut t_int4 = Vec::new();
    t_int4.extend_from_slice(&onnx_len_field(1, &onnx_varint(8)));
    t_int4.extend_from_slice(&onnx_varint_field(2, 22)); // INT4
    t_int4.extend_from_slice(&onnx_len_field(8, b"i4"));
    let mut t_uint4 = Vec::new();
    t_uint4.extend_from_slice(&onnx_len_field(1, &onnx_varint(8)));
    t_uint4.extend_from_slice(&onnx_varint_field(2, 21)); // UINT4
    t_uint4.extend_from_slice(&onnx_len_field(8, b"u4"));
    let mut t_ext = Vec::new();
    t_ext.extend_from_slice(&onnx_len_field(1, &onnx_varint(2)));
    t_ext.extend_from_slice(&onnx_varint_field(2, 1)); // FLOAT
    t_ext.extend_from_slice(&onnx_len_field(8, b"ext"));
    t_ext.extend_from_slice(&onnx_len_field(13, b"location\x00weights.bin"));
    let t_known = onnx_tensor("w", Some(1), &[2], true, 8);

    let mut graph = onnx_len_field(2, b"types_graph");
    for t in [&t_string, &t_int4, &t_uint4, &t_ext, &t_known] {
        graph.extend_from_slice(&onnx_len_field(5, t));
    }
    let model_bytes = onnx_len_field(7, &graph);

    let summary = loki_formats::onnx::OnnxSummary::parse_bytes(&model_bytes).unwrap();
    let by_name = |name: &str| {
        summary
            .initializers
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing initializer {name}"))
    };
    for name in ["s", "i4", "u4", "ext"] {
        let t = by_name(name);
        assert!(t.unknown_size, "{name} must have unknown size");
        assert_eq!(t.byte_len, 0, "{name} must not fabricate byte_len");
    }
    let w = by_name("w");
    assert!(!w.unknown_size);
    assert_eq!(w.byte_len, 8);

    let dir = temp_dir("onnx-types");
    let p = write_file(&dir, "types.onnx", &model_bytes);
    let report = inspect(&p).unwrap();
    assert_eq!(report.format, "onnx");
    assert_eq!(report.tensor_count, 5);
    assert_eq!(report.total_params, 2 + 8 + 8 + 2 + 2);
    // Only the known FLOAT [2] initializer contributes bytes (2 * 4 = 8).
    assert_eq!(report.total_tensor_bytes, 8);
    assert_eq!(report.dtypes.get("STRING"), Some(&1));
    assert_eq!(report.dtypes.get("INT4"), Some(&1));
    assert_eq!(report.dtypes.get("UINT4"), Some(&1));
    assert_eq!(report.dtypes.get("FLOAT"), Some(&2));
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("4 initializer(s) have variable-width")
                && w.contains("excluded from total_tensor_bytes")),
        "{:?}",
        report.warnings
    );
    assert_eq!(report.shards[0].tensor_bytes, 8);
}
