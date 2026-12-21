#![recursion_limit = "512"]
//! Legacy v3 container (`.ninfer`) reader, validation, inspect and mapping
//! classification tests.
//!
//! Synthetic containers are tiny and self-contained. Real-artifact inspect
//! tests are env-only: they run only when the corresponding environment
//! variable (`LOKI_QWEN4EXP_NINFER`, `LOKI_LEGACY_V3_TEXT`,
//! `LOKI_LEGACY_V3_ENGRAM`) points to a file and print a skip line otherwise.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use loki_formats::error::FormatError;
use loki_formats::legacy_v3::{LegacyV3File, Object, MAX_COMPONENTS, MAX_PARTS_PER_BINDING};
use loki_formats::{
    architecture_of, convert_to_gguf, detect_format, inspect, open_model, open_model_with,
    open_model_with_engram, ConvertOptions, ModelFormat, OpenOptions,
};
use serde_json::{json, Value};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "loki-legacy-v3-{}-{}-{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

/// Build a legacy v3 container: 32-byte header, raw JSON metadata, zero
/// padding to the 4 KiB payload alignment, and the payload bytes.
fn build_container_bytes(json: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"NINFER\0\x03");
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    // Digest is recorded, never verified.
    for i in 0..16u8 {
        out.push(0xA0 + i);
    }
    out.extend_from_slice(json);
    while out.len() % 4096 != 0 {
        out.push(0);
    }
    out.extend_from_slice(payload);
    out
}

fn build_container(meta: &Value, payload: &[u8]) -> Vec<u8> {
    let json = serde_json::to_vec(meta).unwrap();
    build_container_bytes(&json, payload)
}

fn resource_obj(id: &str, offset: u64, bytes: u64) -> Value {
    json!({"id": id, "kind": "resource", "encoding": "raw_bytes_v1", "offset": offset, "bytes": bytes})
}

fn tensor_obj(
    id: &str,
    shape: &[u64],
    format: &str,
    layout: &str,
    offset: u64,
    bytes: u64,
) -> Value {
    json!({
        "id": id, "kind": "tensor", "shape": shape, "format": format,
        "layout": layout, "offset": offset, "bytes": bytes
    })
}

fn meta_doc(components: Value, objects: Vec<Value>, bindings: Value, payload_bytes: u64) -> Value {
    json!({
        "components": components,
        "objects": objects,
        "bindings": bindings,
        "uses": [],
        "metadata": {"name": "tiny-legacy"},
        "provenance": {"converter": "test"},
        "files": [{"path": null, "payload_bytes": payload_bytes}]
    })
}

/// A tiny valid container with a resource, fp32/bf16/q8_0 tensors, a whole
/// object binding, a single element-range part and a contiguous two-part
/// binding.
fn tiny_valid() -> (Value, Vec<u8>) {
    // Payload layout (relative to payload start):
    //   0..4    resource bytes
    //   4..8    fp32 [4]   (16 bytes? no: keep aligned offsets explicit below)
    let tokenizer = b"tokj";
    let f32_vals: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bf16_vals: Vec<u8> = [0x3F80u16, 0x4000, 0x4040, 0x4080]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    // Q8_0 [4 rows, 32 cols] = 4 * 34 bytes.
    let mut q8 = Vec::new();
    for row in 0..4u8 {
        let mut block = [0u8; 34];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // scale 1.0 (f16)
        for (i, q) in block[2..34].iter_mut().enumerate() {
            *q = row.wrapping_mul(16).wrapping_add(i as u8);
        }
        q8.extend_from_slice(&block);
    }
    let mut payload = Vec::new();
    let off_res = 0u64;
    payload.extend_from_slice(tokenizer);
    let off_f32 = 4u64; // 4..152? fp32 is 16 bytes -> 4..20
    payload.extend_from_slice(&f32_vals);
    let off_bf16 = payload.len() as u64;
    payload.extend_from_slice(&bf16_vals);
    let off_q8 = payload.len() as u64;
    payload.extend_from_slice(&q8);
    assert_eq!((off_f32, off_bf16, off_q8), (4, 20, 28));
    assert_eq!(payload.len() as u64, 28 + 136);

    let components = json!({
        "text": {
            "config": {"architectures": ["TinyTestForCausalLM"], "model_type": "tiny_test"},
            "resources": {"tokenizer.json": "resource/text/tokenizer.json"}
        }
    });
    let objects = vec![
        resource_obj("resource/text/tokenizer.json", off_res, 4),
        tensor_obj("weight/f32", &[4], "fp32", "contiguous_le_v1", off_f32, 16),
        tensor_obj(
            "weight/bf16",
            &[2, 2],
            "bf16",
            "contiguous_le_v1",
            off_bf16,
            8,
        ),
        tensor_obj(
            "weight/q8",
            &[4, 32],
            "gguf_q8_0",
            "gguf_blocks_v1",
            off_q8,
            136,
        ),
    ];
    let bindings = json!({
        "test/f32": {"object": "weight/f32"},
        "test/bf16": {"object": "weight/bf16"},
        "test/q8_full": {"object": "weight/q8"},
        "test/q8_row1": {"parts": [{"object": "weight/q8", "range": [32, 64]}]},
        "test/q8_rows": {"parts": [
            {"object": "weight/q8", "range": [0, 32]},
            {"object": "weight/q8", "range": [32, 64]}
        ]},
        "test/ignored_extra_field": {"object": "weight/f32", "note": "ignored"}
    });
    let meta = meta_doc(components, objects, bindings, payload.len() as u64);
    (meta, payload)
}

#[test]
fn valid_container_parses_objects_bindings_parts_and_resources() {
    let dir = temp_dir("valid");
    let (meta, payload) = tiny_valid();
    let bytes = build_container(&meta, &payload);
    let path = write_file(&dir, "tiny.ninfer", &bytes);
    assert_eq!(detect_format(&path).unwrap().format, ModelFormat::LegacyV3);

    let file = LegacyV3File::open(&path).unwrap();
    assert_eq!(file.file_len(), bytes.len() as u64);
    assert_eq!(file.payload_start() % 4096, 0);
    assert_eq!(file.payload_start(), 4096);
    assert_eq!(file.payload_len(), payload.len() as u64);
    assert_eq!(file.json_len(), meta.to_string().len() as u64);
    assert_eq!(file.digest_hex().len(), 32);
    assert!(file.self_contained_issue().is_none());
    assert_eq!(file.tensor_count(), 3);
    assert_eq!(file.resource_count(), 1);
    assert_eq!(file.bindings().len(), 6);
    assert_eq!(file.bindings_with_parts(), 2);
    assert_eq!(file.name(), Some("tiny-legacy"));

    // Component config and resources.
    let text = file.component("text").unwrap();
    assert_eq!(text.architecture.as_deref(), Some("TinyTestForCausalLM"));
    assert_eq!(text.model_type.as_deref(), Some("tiny_test"));
    let res = file
        .component_resource("text", "tokenizer.json")
        .expect("tokenizer resource");
    assert_eq!(file.read_resource(&res.id, 16).unwrap(), b"tokj".to_vec());

    // Whole-object binding.
    let s = file.resolve_binding("test/f32").unwrap();
    assert!(s.full_object);
    assert_eq!(s.shape, vec![4]);
    assert_eq!(s.byte_len, 16);
    assert_eq!(s.ty, loki_gguf::GgmlType::F32);
    let obj = file.object("weight/f32").unwrap();
    let Object::Tensor(t) = obj else {
        panic!("expected tensor");
    };
    assert_eq!(t.numel, 4);
    let raw = file.read_object_bytes(obj, 16).unwrap();
    assert_eq!(raw, payload[4..20].to_vec());
    assert!(matches!(
        file.read_object_bytes(obj, 8).unwrap_err(),
        FormatError::Limits { .. }
    ));

    // Element-range part: [32, 64) elements of [4, 32] = row 1 (34 bytes).
    let s = file.resolve_binding("test/q8_row1").unwrap();
    assert!(!s.full_object);
    assert_eq!(s.shape, vec![1, 32]);
    assert_eq!(s.elem_start, 32);
    assert_eq!(s.elem_count, 32);
    assert_eq!(s.byte_len, 34);
    let q8_obj = file.object("weight/q8").unwrap();
    let expected_abs = q8_obj.abs_offset() + 34;
    assert_eq!(s.abs_offset, expected_abs);

    // Two contiguous parts concatenate to rows 0..2.
    let s = file.resolve_binding("test/q8_rows").unwrap();
    assert_eq!(s.shape, vec![2, 32]);
    assert_eq!(s.byte_len, 68);
    assert_eq!(s.abs_offset, q8_obj.abs_offset());

    // Resource object is listed by referenced_resources.
    assert_eq!(
        file.referenced_resources(),
        vec!["resource/text/tokenizer.json"]
    );
    // Unknown non-text architecture is classified, not loaded.
    assert!(matches!(
        open_model(&path).unwrap_err(),
        FormatError::UnsupportedArchitecture { .. }
    ));
    let report = inspect(&path).unwrap();
    assert_eq!(report.format, "legacy_v3");
    assert_eq!(report.tensor_count, 3);
    assert_eq!(report.total_params, 4 + 4 + 128);
    assert_eq!(report.total_tensor_bytes, 16 + 8 + 136);
    assert_eq!(report.shards.len(), 1);
    assert_eq!(report.resources, vec!["resource/text/tokenizer.json"]);
    assert!(!report.loadable);
    assert!(report.hint.as_deref().unwrap().contains("inspect-only"));
    assert!(report
        .warnings
        .iter()
        .any(|w| w.contains("TinyTestForCausalLM")));
    let json = serde_json::to_string(&report).unwrap();
    let back: loki_formats::ModelReport = serde_json::from_str(&json).unwrap();
    assert_eq!(back.tensor_count, 3);
    assert_eq!(back.format, "legacy_v3");
    // architecture_of only recognizes qwen4exp.
    assert_eq!(architecture_of(&path), None);

    let _ = fs::remove_dir_all(&dir);
}

fn expect_container(bytes: &[u8], needle: &str) {
    let dir = temp_dir("corrupt");
    let path = write_file(&dir, "bad.ninfer", bytes);
    match LegacyV3File::open(&path).unwrap_err() {
        FormatError::Container { detail } => {
            assert!(
                detail.contains(needle),
                "detail {detail:?} missing {needle:?}"
            );
        }
        other => panic!("expected Container containing {needle:?}, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn header_magic_length_alignment_and_json_errors_are_rejected() {
    // Truncated header.
    expect_container(b"NINFER\0\x03", "shorter than the 32-byte header");
    // Bad magic / version.
    let mut bytes = vec![0u8; 64];
    bytes[..8].copy_from_slice(b"NINFER\0\x02");
    expect_container(&bytes, "bad magic");

    let (meta, payload) = tiny_valid();
    let good = build_container(&meta, &payload);
    // JSON length too small.
    let mut tiny_json = good.clone();
    tiny_json[8..16].copy_from_slice(&1u64.to_le_bytes());
    expect_container(&tiny_json, "too small");
    // JSON length above the 64 MiB cap.
    let mut huge_json = good.clone();
    huge_json[8..16].copy_from_slice(&((64u64 << 20) + 1).to_le_bytes());
    let dir = temp_dir("hugejson");
    let path = write_file(&dir, "huge.ninfer", &huge_json);
    match LegacyV3File::open(&path).unwrap_err() {
        FormatError::Limits { what, limit } => {
            assert!(what.contains("metadata JSON length"), "{what}");
            assert_eq!(limit, 64 << 20);
        }
        other => panic!("expected Limits, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&dir);
    // JSON length past end of file.
    let mut long_json = good.clone();
    long_json[8..16].copy_from_slice(&(good.len() as u64).to_le_bytes());
    expect_container(&long_json, "past the");

    // JSON bytes that are not valid UTF-8.
    let mut raw = Vec::new();
    raw.extend_from_slice(b"NINFER\0\x03");
    let bad = [0xFFu8, 0xFE, 0xFD, 0xFC];
    raw.extend_from_slice(&(bad.len() as u64).to_le_bytes());
    raw.extend_from_slice(&[0u8; 16]);
    raw.extend_from_slice(&bad);
    raw.resize(4096, 0);
    expect_container(&raw, "invalid legacy v3 metadata JSON");

    // Valid JSON of the wrong shape.
    let mut raw = Vec::new();
    raw.extend_from_slice(b"NINFER\0\x03");
    let json = b"[1,2,3]";
    raw.extend_from_slice(&(json.len() as u64).to_le_bytes());
    raw.extend_from_slice(&[0u8; 16]);
    raw.extend_from_slice(json);
    raw.resize(4096, 0);
    expect_container(&raw, "invalid legacy v3 metadata JSON");

    // Payload must exist after the 4 KiB alignment padding.
    let mut unpadded = Vec::new();
    unpadded.extend_from_slice(b"NINFER\0\x03");
    let json = serde_json::to_vec(&json!({
        "components": {}, "objects": [], "bindings": {},
        "files": [{"path": null, "payload_bytes": 0}]
    }))
    .unwrap();
    unpadded.extend_from_slice(&(json.len() as u64).to_le_bytes());
    unpadded.extend_from_slice(&[0u8; 16]);
    unpadded.extend_from_slice(&json);
    // No padding: 32 + json.len() is not 4096-aligned, so alignment exceeds EOF.
    assert!((32 + json.len()) % 4096 != 0);
    expect_container(&unpadded, "aligned payload start");

    // A container with zero-length payload and no objects is valid.
    let mut empty = unpadded;
    empty.resize(4096, 0);
    let dir = temp_dir("empty");
    let p = write_file(&dir, "empty.ninfer", &empty);
    let file = LegacyV3File::open(&p).unwrap();
    assert_eq!(file.payload_len(), 0);
    assert!(file.objects().is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn object_bounds_shapes_formats_and_overlaps_are_validated() {
    let dir = temp_dir("objects");
    let payload = vec![0u8; 512];
    let run = |meta: &Value| -> FormatError {
        let bytes = build_container(meta, &payload);
        let p = write_file(&dir, "t.ninfer", &bytes);
        LegacyV3File::open(&p).unwrap_err()
    };

    // Format byte size mismatch (fp32 [4] needs 16 bytes).
    let meta = meta_doc(
        json!({}),
        vec![tensor_obj("w", &[4], "fp32", "contiguous_le_v1", 0, 12)],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::CorruptTensor { .. }));

    // Wrong layout for a block type.
    let meta = meta_doc(
        json!({}),
        vec![tensor_obj(
            "w",
            &[4, 32],
            "gguf_q8_0",
            "contiguous_le_v1",
            0,
            136,
        )],
        json!({}),
        payload.len() as u64,
    );
    match run(&meta) {
        FormatError::UnsupportedLayout { detail } => {
            assert!(detail.contains("gguf_blocks_v1"), "{detail}")
        }
        other => panic!("expected UnsupportedLayout, got {other:?}"),
    }

    // Wrong layout for an element type.
    let meta = meta_doc(
        json!({}),
        vec![tensor_obj("w", &[4], "fp32", "gguf_blocks_v1", 0, 16)],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::UnsupportedLayout { .. }));

    // Unknown format.
    let meta = meta_doc(
        json!({}),
        vec![tensor_obj("w", &[4], "fp8_e4m3", "contiguous_le_v1", 0, 4)],
        json!({}),
        payload.len() as u64,
    );
    match run(&meta) {
        FormatError::UnsupportedLayout { detail } => {
            assert!(detail.contains("fp8_e4m3"), "{detail}")
        }
        other => panic!("expected UnsupportedLayout, got {other:?}"),
    }

    // Non-multiple inner dimension for a block type.
    let meta = meta_doc(
        json!({}),
        vec![tensor_obj(
            "w",
            &[2, 30],
            "gguf_q8_0",
            "gguf_blocks_v1",
            0,
            68,
        )],
        json!({}),
        payload.len() as u64,
    );
    match run(&meta) {
        FormatError::CorruptTensor { detail, .. } => {
            assert!(detail.contains("not a multiple"), "{detail}")
        }
        other => panic!("expected CorruptTensor, got {other:?}"),
    }

    // Zero dimension and too many dimensions.
    let meta = meta_doc(
        json!({}),
        vec![tensor_obj("w", &[0], "fp32", "contiguous_le_v1", 0, 0)],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::CorruptTensor { .. }));
    let meta = meta_doc(
        json!({}),
        vec![tensor_obj(
            "w",
            &[1, 1, 1, 1, 1],
            "fp32",
            "contiguous_le_v1",
            0,
            4,
        )],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::CorruptTensor { .. }));

    // Past payload end.
    let meta = meta_doc(
        json!({}),
        vec![tensor_obj("w", &[4], "fp32", "contiguous_le_v1", 500, 16)],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::CorruptTensor { .. }));

    // Offset + bytes overflow.
    let meta = meta_doc(
        json!({}),
        vec![tensor_obj(
            "w",
            &[4],
            "fp32",
            "contiguous_le_v1",
            u64::MAX - 8,
            16,
        )],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::Container { .. }));

    // Overlapping objects (resource and tensor).
    let meta = meta_doc(
        json!({}),
        vec![
            tensor_obj("a", &[4], "fp32", "contiguous_le_v1", 0, 16),
            resource_obj("r", 8, 16),
        ],
        json!({}),
        payload.len() as u64,
    );
    match run(&meta) {
        FormatError::Container { detail } => assert!(detail.contains("overlap"), "{detail}"),
        other => panic!("expected Container overlap, got {other:?}"),
    }

    // Duplicate object ids.
    let meta = meta_doc(
        json!({}),
        vec![
            tensor_obj("a", &[4], "fp32", "contiguous_le_v1", 0, 16),
            tensor_obj("a", &[4], "fp32", "contiguous_le_v1", 16, 16),
        ],
        json!({}),
        payload.len() as u64,
    );
    match run(&meta) {
        FormatError::Container { detail } => assert!(detail.contains("duplicate"), "{detail}"),
        other => panic!("expected Container duplicate, got {other:?}"),
    }

    // Unknown kind, missing fields, wrong encoding.
    let meta = meta_doc(
        json!({}),
        vec![json!({"id": "x", "kind": "blob", "offset": 0, "bytes": 4})],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::UnsupportedLayout { .. }));
    let meta = meta_doc(
        json!({}),
        vec![json!({"id": "x", "kind": "tensor", "offset": 0, "bytes": 4})],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::CorruptTensor { .. }));
    let meta = meta_doc(
        json!({}),
        vec![json!({"id": "r", "kind": "resource", "encoding": "zip_v1", "offset": 0, "bytes": 4})],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::UnsupportedLayout { .. }));

    // Zero-byte objects are rejected.
    let meta = meta_doc(
        json!({}),
        vec![resource_obj("r", 0, 0)],
        json!({}),
        payload.len() as u64,
    );
    match run(&meta) {
        FormatError::CorruptTensor { detail, .. } => {
            assert!(detail.contains("zero bytes"), "{detail}")
        }
        other => panic!("expected CorruptTensor, got {other:?}"),
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binding_references_ranges_and_contiguity_are_validated() {
    let dir = temp_dir("bindings");
    let payload = vec![0u8; 512];
    let base_objects = || {
        vec![
            tensor_obj("q8", &[4, 32], "gguf_q8_0", "gguf_blocks_v1", 0, 136),
            tensor_obj("q8b", &[4, 32], "gguf_q8_0", "gguf_blocks_v1", 136, 136),
            resource_obj("res", 272, 8),
        ]
    };
    let run = |bindings: Value, objects: Vec<Value>| -> FormatError {
        let meta = meta_doc(json!({}), objects, bindings, payload.len() as u64);
        let bytes = build_container(&meta, &payload);
        let p = write_file(&dir, "t.ninfer", &bytes);
        LegacyV3File::open(&p).unwrap_err()
    };

    // Missing object.
    let e = run(json!({"p": {"object": "nope"}}), base_objects());
    assert!(matches!(e, FormatError::Container { .. }));
    // Resource referenced by a binding.
    let e = run(json!({"p": {"object": "res"}}), base_objects());
    assert!(matches!(e, FormatError::UnsupportedLayout { .. }));
    // Both/neither object and parts.
    let e = run(
        json!({"p": {"object": "q8", "parts": [{"object": "q8", "range": [0, 32]}]}}),
        base_objects(),
    );
    assert!(matches!(e, FormatError::Container { .. }));
    let e = run(json!({"p": {}}), base_objects());
    assert!(matches!(e, FormatError::Container { .. }));
    // Empty parts list.
    let e = run(json!({"p": {"parts": []}}), base_objects());
    assert!(matches!(e, FormatError::UnsupportedLayout { .. }));
    // Part referencing a missing object / non-tensor.
    let e = run(
        json!({"p": {"parts": [{"object": "nope", "range": [0, 32]}]}}),
        base_objects(),
    );
    assert!(matches!(e, FormatError::Container { .. }));
    let e = run(
        json!({"p": {"parts": [{"object": "res", "range": [0, 32]}]}}),
        base_objects(),
    );
    assert!(matches!(e, FormatError::UnsupportedLayout { .. }));
    // Reversed / empty range.
    let e = run(
        json!({"p": {"parts": [{"object": "q8", "range": [64, 32]}]}}),
        base_objects(),
    );
    assert!(matches!(e, FormatError::CorruptTensor { .. }));
    let e = run(
        json!({"p": {"parts": [{"object": "q8", "range": [32, 32]}]}}),
        base_objects(),
    );
    assert!(matches!(e, FormatError::CorruptTensor { .. }));
    // Past the object's element count.
    let e = run(
        json!({"p": {"parts": [{"object": "q8", "range": [0, 160]}]}}),
        base_objects(),
    );
    assert!(matches!(e, FormatError::CorruptTensor { .. }));
    // Misaligned block range (start not a multiple of 32).
    let e = run(
        json!({"p": {"parts": [{"object": "q8", "range": [1, 33]}]}}),
        base_objects(),
    );
    assert!(matches!(e, FormatError::CorruptTensor { .. }));
    // Length not a multiple of the block size.
    let e = run(
        json!({"p": {"parts": [{"object": "q8", "range": [0, 30]}]}}),
        base_objects(),
    );
    assert!(matches!(e, FormatError::CorruptTensor { .. }));
    // Non-contiguous parts (gap).
    let e = run(
        json!({"p": {"parts": [
            {"object": "q8", "range": [0, 32]},
            {"object": "q8", "range": [64, 96]}
        ]}}),
        base_objects(),
    );
    assert!(matches!(e, FormatError::UnsupportedLayout { .. }));
    // Parts spanning two objects.
    let e = run(
        json!({"p": {"parts": [
            {"object": "q8", "range": [0, 32]},
            {"object": "q8b", "range": [0, 32]}
        ]}}),
        base_objects(),
    );
    assert!(matches!(e, FormatError::UnsupportedLayout { .. }));
    // Missing range array.
    let e = run(json!({"p": {"parts": [{"object": "q8"}]}}), base_objects());
    assert!(matches!(e, FormatError::Container { .. }));
    // Contiguous parts on a single object are accepted and concatenated.
    let meta = meta_doc(
        json!({}),
        base_objects(),
        json!({"p": {"parts": [
            {"object": "q8", "range": [0, 32]},
            {"object": "q8", "range": [32, 64]},
            {"object": "q8", "range": [64, 96]}
        ]}}),
        payload.len() as u64,
    );
    let bytes = build_container(&meta, &payload);
    let p = write_file(&dir, "ok.ninfer", &bytes);
    let file = LegacyV3File::open(&p).unwrap();
    let s = file.resolve_binding("p").unwrap();
    assert_eq!(s.shape, vec![3, 32]);
    assert_eq!(s.byte_len, 102);
    assert_eq!(s.elem_start, 0);
    assert_eq!(s.elem_count, 96);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn component_resources_and_self_contained_files_are_validated() {
    let dir = temp_dir("components");
    let payload = vec![0u8; 64];
    let run = |meta: &Value| -> FormatError {
        let bytes = build_container(meta, &payload);
        let p = write_file(&dir, "t.ninfer", &bytes);
        LegacyV3File::open(&p).unwrap_err()
    };
    // Component resource referencing a missing object.
    let meta = meta_doc(
        json!({"text": {"config": {}, "resources": {"tok": "resource/missing"}}}),
        vec![],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::Container { .. }));
    // Component resource referencing a tensor object.
    let meta = meta_doc(
        json!({"text": {"config": {}, "resources": {"tok": "w"}}}),
        vec![tensor_obj("w", &[4], "fp32", "contiguous_le_v1", 0, 16)],
        json!({}),
        payload.len() as u64,
    );
    assert!(matches!(run(&meta), FormatError::Container { .. }));

    // Declared payload size mismatch is a layout issue (inspect still reports).
    let mut meta = meta_doc(json!({}), vec![], json!({}), payload.len() as u64);
    meta["files"][0]["payload_bytes"] = json!(payload.len() as u64 + 1);
    let bytes = build_container(&meta, &payload);
    let p = write_file(&dir, "mismatch.ninfer", &bytes);
    let file = LegacyV3File::open(&p).unwrap();
    let issue = file.self_contained_issue().expect("payload mismatch");
    assert!(issue.contains("declared payload size"), "{issue}");
    assert!(matches!(
        file.require_self_contained().unwrap_err(),
        FormatError::UnsupportedLayout { .. }
    ));
    let report = inspect(&p).unwrap();
    assert!(!report.loadable);
    assert!(report
        .warnings
        .iter()
        .any(|w| w.contains("declared payload")));

    // External container files are reported by inspect but rejected for load.
    let mut meta = meta_doc(json!({}), vec![], json!({}), payload.len() as u64);
    meta["files"] = json!([{"path": "shard-00002.ninfer", "payload_bytes": payload.len() as u64}]);
    let bytes = build_container(&meta, &payload);
    let p = write_file(&dir, "external.ninfer", &bytes);
    let report = inspect(&p).unwrap();
    assert!(!report.loadable);
    assert!(report
        .warnings
        .iter()
        .any(|w| w.contains("external container files")));
    // Multi-file containers are rejected as well.
    let mut meta = meta_doc(json!({}), vec![], json!({}), payload.len() as u64);
    meta["files"] = json!([
        {"path": null, "payload_bytes": payload.len() as u64},
        {"path": null, "payload_bytes": 0}
    ]);
    let bytes = build_container(&meta, &payload);
    let p = write_file(&dir, "multi.ninfer", &bytes);
    let file = LegacyV3File::open(&p).unwrap();
    assert!(file
        .require_self_contained()
        .unwrap_err()
        .to_string()
        .contains("multi-file"));
    let _ = fs::remove_dir_all(&dir);
}

/// Minimal Qwen4 text config with the implemented geometry, used for mapping
/// error-path tests that stop before tokenizer/tensor mapping.
fn qwen4_text_config(hidden: u64) -> Value {
    json!({
        "architectures": ["Qwen4ExpForCausalLM"],
        "model_type": "qwen4_exp_text",
        "hidden_size": hidden,
        "vocab_size": 248320,
        "num_hidden_layers": 40,
        "max_position_embeddings": 1048576,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "ple_embed_dim": 2048,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 10000000,
        "make_ngram_vocab_size_divisible_by": 512,
        "ple_conv_kernel_size": 4,
        "tie_word_embeddings": false,
        "gdn_gate_silu": false,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 248044,
        "ngram_seed": 1234,
        "layer_types": (0..40).map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" }).collect::<Vec<_>>(),
        "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
        "ple_layers": [1]
    })
}

#[test]
fn unsupported_and_component_only_containers_are_inspect_only() {
    let dir = temp_dir("classify");
    let payload = vec![0u8; 32];

    // Unsupported text architecture.
    let meta = meta_doc(
        json!({"text": {"config": {"architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3"},
                        "resources": {"tokenizer.json": "resource/text/tokenizer.json"}}}),
        vec![resource_obj("resource/text/tokenizer.json", 0, 16)],
        json!({}),
        payload.len() as u64,
    );
    let bytes = build_container(&meta, &payload);
    let p = write_file(&dir, "other.ninfer", &bytes);
    match open_model(&p).unwrap_err() {
        FormatError::UnsupportedArchitecture { model_type, hint } => {
            assert_eq!(model_type, "deepseek_v3");
            assert!(hint.contains("inspect"), "{hint}");
            assert!(hint.contains("architecture adapter pending"), "{hint}");
        }
        other => panic!("expected UnsupportedArchitecture, got {other:?}"),
    }
    assert!(matches!(
        convert_to_gguf(&p, &dir.join("out.gguf"), &ConvertOptions::default()).unwrap_err(),
        FormatError::UnsupportedArchitecture { .. }
    ));
    let report = inspect(&p).unwrap();
    assert_eq!(report.format, "legacy_v3");
    assert_eq!(report.architecture.as_deref(), Some("deepseek_v3"));
    assert!(!report.loadable);
    assert!(report.hint.as_deref().unwrap().contains("inspect-only"));
    assert_eq!(report.resources, vec!["resource/text/tokenizer.json"]);

    // Component-only Engram table container.
    let meta = meta_doc(
        json!({"engram": {
            "config": {"architectures": ["SomeEngramTable"], "model_type": "some_engram"},
            "resources": {"hot_profile": "resource/engram/hot_profile"}
        }}),
        vec![resource_obj("resource/engram/hot_profile", 0, 16)],
        json!({}),
        payload.len() as u64,
    );
    let bytes = build_container(&meta, &payload);
    let p = write_file(&dir, "engram.ninfer", &bytes);
    match open_model(&p).unwrap_err() {
        FormatError::NotLoadable {
            format,
            reason,
            hint,
        } => {
            assert_eq!(format, "legacy_v3");
            assert!(reason.contains("no text model component"), "{reason}");
            assert!(hint.unwrap().contains("inspect"));
        }
        other => panic!("expected NotLoadable, got {other:?}"),
    }
    let report = inspect(&p).unwrap();
    assert_eq!(report.architecture.as_deref(), Some("SomeEngramTable"));
    assert!(!report.loadable);
    assert!(report.hint.as_deref().unwrap().contains("component-only"));
    assert_eq!(report.resources, vec!["resource/engram/hot_profile"]);

    // Qwen4 architecture with a different hidden size fails geometry checks.
    let meta = meta_doc(
        json!({"text": {"config": qwen4_text_config(1024), "resources": {}}}),
        vec![],
        json!({}),
        payload.len() as u64,
    );
    let bytes = build_container(&meta, &payload);
    let p = write_file(&dir, "geom.ninfer", &bytes);
    match open_model(&p).unwrap_err() {
        FormatError::UnsupportedFormat { detail, .. } => {
            assert!(detail.contains("hidden_size"), "{detail}");
            assert!(
                detail.contains("unsupported legacy v3 qwen4 geometry"),
                "{detail}"
            );
        }
        other => panic!("expected UnsupportedFormat, got {other:?}"),
    }
    let report = inspect(&p).unwrap();
    assert_eq!(report.architecture.as_deref(), Some("qwen4exp"));
    assert!(!report.loadable);
    assert!(report
        .warnings
        .iter()
        .any(|w| w.contains("hidden_size") || w.contains("not loadable")));

    // Valid geometry configs but external container files: inspect reports it,
    // loading rejects it.
    let mut meta = meta_doc(
        json!({
            "text": {"config": qwen4_text_config(2048), "resources": {}},
            "ngram": {"config": {
                "architectures": ["Qwen4ExpNgramTable"], "model_type": "qwen4_exp_ngram",
                "vocab_size": 248320, "eos_token_id": 248044, "ngram_size": 3, "heads_per_ngram": 8,
                "row_width": 128, "rows": 160003584,
                "multipliers": [23703573157769u64, 20109073645365u64, 8052911324071u64],
                "head_vocab": [10000019u64,10000079,10000103,10000121,10000139,10000141,10000169,10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339],
                "head_offset": [0u64,10000019,20000098,30000201,40000322,50000461,60000602,70000771,80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747],
                "format": "gguf_q8_0"
            }},
            "mtp": {"config": {"architectures": ["Qwen4ExpMTP"], "rope_theta": 1e7, "num_experts": 256}}
        }),
        vec![],
        json!({}),
        payload.len() as u64,
    );
    meta["files"] = json!([{"path": "other.ninfer", "payload_bytes": payload.len() as u64}]);
    let bytes = build_container(&meta, &payload);
    let p = write_file(&dir, "external_q4.ninfer", &bytes);
    match open_model(&p).unwrap_err() {
        FormatError::UnsupportedLayout { detail } => {
            assert!(detail.contains("external container files"), "{detail}");
        }
        other => panic!("expected UnsupportedLayout, got {other:?}"),
    }
    let report = inspect(&p).unwrap();
    assert!(!report.loadable);
    assert!(report
        .warnings
        .iter()
        .any(|w| w.contains("external container files")));
    assert!(report.hint.as_deref().unwrap().contains("files"));

    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Real-artifact inspect tests (skipped with a message when absent)
// ---------------------------------------------------------------------------

fn env_path(env_key: &str, test: &str) -> Option<PathBuf> {
    let Some(value) = std::env::var_os(env_key) else {
        eprintln!("skipping {test}: {env_key} is not set");
        return None;
    };
    let path = PathBuf::from(value);
    if path.is_file() {
        Some(path)
    } else {
        eprintln!("skipping {test}: {env_key} is not a file");
        None
    }
}

fn qwen4_path(test: &str) -> Option<PathBuf> {
    env_path("LOKI_QWEN4EXP_NINFER", test)
}

#[test]
fn real_qwen4_legacy_v3_inspect_and_plan() {
    let Some(path) = qwen4_path("real_qwen4_legacy_v3_inspect_and_plan") else {
        return;
    };
    let started = std::time::Instant::now();
    let report = inspect(&path).unwrap();
    let elapsed = started.elapsed();
    eprintln!("inspect {} took {:?}", path.display(), elapsed);
    assert_eq!(report.format, "legacy_v3");
    assert_eq!(report.architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(report.tensor_count, 1185);
    assert_eq!(report.resources.len(), 6);
    assert!(
        report.loadable,
        "hint: {:?} warnings: {:?}",
        report.hint, report.warnings
    );
    assert!(report.hint.is_none());
    assert_eq!(report.shards.len(), 1);
    assert_eq!(report.shards[0].bytes, 47_398_967_040);
    assert!(
        report.warnings.iter().any(|w| w.contains(
            "qwen4exp adapter: consumed 32491 container bindings (443 vision/proposal bindings ignored) -> 912 GGUF tensors"
        )),
        "{:?}",
        report.warnings
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("digest ") && w.contains("(recorded, not verified)")),
        "{:?}",
        report.warnings
    );
    let report_text = report
        .warnings
        .iter()
        .find(|w| w.contains("qwen4exp adapter:"))
        .expect("adapter warning");
    assert!(report_text.contains("14611213824 bytes"), "{report_text}");
    assert!(
        report_text.contains("443 vision/proposal bindings ignored"),
        "{report_text}"
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("ignored 441 bindings")),
        "{:?}",
        report.warnings
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("ignored 2 proposal-head")),
        "{:?}",
        report.warnings
    );
    // Dtype census of the container.
    assert_eq!(report.dtypes.get("q8_0"), Some(&464));
    assert_eq!(report.dtypes.get("bf16"), Some(&579));
    assert_eq!(report.dtypes.get("f32"), Some(&60));
    assert_eq!(report.dtypes.get("q5_K"), Some(&40));
    assert_eq!(report.dtypes.get("q4_K"), Some(&30));
    assert_eq!(report.dtypes.get("q6_K"), Some(&10));
    assert_eq!(report.dtypes.get("i32"), Some(&2));

    // Header-only checks: architecture_of and the mapped plan.
    assert_eq!(architecture_of(&path).as_deref(), Some("qwen4exp"));
    let file = LegacyV3File::open(&path).unwrap();
    assert_eq!(file.objects().len(), 1191);
    assert_eq!(file.bindings().len(), 32934);
    assert_eq!(file.bindings_with_parts(), 32062);
    assert_eq!(file.uses_count(), 32402);
    assert!(file.self_contained_issue().is_none());
    let (metadata, plan) = loki_formats::legacy_v3_map::build_qwen4_plan(&file).unwrap();
    assert_eq!(plan.tensors.len(), 912);
    assert_eq!(plan.materialize_bytes, 14_611_213_824);
    assert_eq!(
        metadata
            .get("general.architecture")
            .and_then(|v| v.as_str()),
        Some("qwen4exp")
    );
    assert_eq!(
        metadata
            .get("general.source_format")
            .and_then(|v| v.as_str()),
        Some("legacy_v3")
    );
    // Qwen4exp uses the scalar EOS 248046 from tokenizer_config.json; the
    // container's generation_config.json (eos list [248046, 248044]) is
    // intentionally ignored by the legacy adapter.
    assert_eq!(
        metadata.get("tokenizer.ggml.eos_token_id"),
        Some(&loki_gguf::Value::U32(248046)),
        "legacy Qwen4 tokenizer EOS must be the scalar 248046"
    );
    // Lowering the direct-load budget below the plan's materialized bytes
    // fails with MaterializationRequired before any allocation.
    match open_model_with(
        &path,
        &OpenOptions {
            max_materialize_bytes: 1 << 20,
        },
    )
    .unwrap_err()
    {
        FormatError::MaterializationRequired { needed, budget } => {
            assert_eq!(needed, 14_611_213_824);
            assert_eq!(budget, 1 << 20);
        }
        other => panic!("expected MaterializationRequired, got {other:?}"),
    }
    let table = plan
        .tensors
        .iter()
        .find(|t| t.name == "per_layer_token_embd.weight")
        .unwrap();
    assert_eq!(table.ty, loki_gguf::GgmlType::Q8_0);
    assert_eq!(table.dims, vec![128, 160_003_584]);
    assert!(!table.data.is_copy(), "PLE table must stay zero-copy");
    let down = plan
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ffn_down_exps.weight")
        .unwrap();
    assert!(!down.data.is_copy(), "routed down experts stay zero-copy");
    let gate = plan
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
        .unwrap();
    assert!(gate.data.is_copy());
    let eh = plan
        .tensors
        .iter()
        .find(|t| t.name == "blk.40.nextn.eh_proj.weight")
        .unwrap();
    assert_eq!(eh.dims, vec![4096, 2048]);
    assert_eq!(eh.ty, loki_gguf::GgmlType::Q8_0);
    assert_eq!(eh.data.ranges().len(), 4096);
}

#[test]
fn real_unsupported_legacy_v3_containers_are_inspect_only_and_fast() {
    let Some(text_path) = env_path(
        "LOKI_LEGACY_V3_TEXT",
        "real_unsupported_legacy_v3_containers_are_inspect_only_and_fast",
    ) else {
        return;
    };
    let started = std::time::Instant::now();
    let report = inspect(&text_path).unwrap();
    let elapsed = started.elapsed();
    eprintln!("inspect {} took {:?}", text_path.display(), elapsed);
    // Header-only: the file is ~148 GB, inspect must stay well below a second
    // on an unloaded machine (allow generous headroom for loaded CI disks and
    // debug builds).
    let limit_secs = if cfg!(debug_assertions) { 20 } else { 5 };
    assert!(elapsed.as_secs() < limit_secs, "inspect took {elapsed:?}");
    assert_eq!(report.format, "legacy_v3");
    assert_eq!(report.architecture.as_deref(), Some("deepseek_v41"));
    assert_eq!(report.tensor_count, 1218);
    assert_eq!(report.resources.len(), 6);
    assert!(report
        .warnings
        .iter()
        .any(|w| w.contains("deepseek_v41 adapter: consumed 1037 container bindings")));
    assert!(report
        .warnings
        .iter()
        .any(|w| w.contains("engram component")));
    assert!(report
        .warnings
        .iter()
        .any(|w| w.contains("digest ") && w.contains("(recorded, not verified)")));
    assert!(report
        .warnings
        .iter()
        .any(|w| w.contains("1218 tensors + 6 resources")));
    assert_eq!(report.dtypes.get("iq1_m"), Some(&44));
    assert_eq!(report.dtypes.get("iq2_xxs"), Some(&25));
    assert_eq!(report.dtypes.get("mxfp4"), Some(&6));
    assert_eq!(
        architecture_of(&text_path),
        Some("deepseek_v41".to_string())
    );

    let Some(engram_path) = env_path(
        "LOKI_LEGACY_V3_ENGRAM",
        "real_unsupported_legacy_v3_containers_are_inspect_only_and_fast",
    ) else {
        return;
    };
    // When both real containers sit in the same directory (or an explicit
    // companion is given), the deterministic config-matched companion is used
    // and the text container is loadable.
    let companion_prefix = "companion component-only container found nearby:";
    let same_dir = text_path.parent() == engram_path.parent();
    if same_dir {
        let engram_name = engram_path
            .file_name()
            .expect("engram path has a file name")
            .to_string_lossy();
        assert!(
            report
                .warnings
                .iter()
                .any(|w| { w.contains(companion_prefix) && w.contains(engram_name.as_ref()) }),
            "{:?}",
            report.warnings
        );
        assert!(report.loadable, "hint: {:?}", report.hint);
    }
    let opts = OpenOptions::default();
    match open_model_with_engram(&text_path, &opts, Some(&engram_path)) {
        Ok(opened) => {
            assert_eq!(opened.gguf.tensor_names().count(), 1039);
            assert_eq!(opened.materialized_bytes, 0);
            assert_eq!(opened.gguf.architecture(), Some("deepseek_v41"));
        }
        Err(FormatError::NotLoadable { .. }) => {
            // Only possible when the supplied companion does not match the
            // text container's declaration.
            assert!(!same_dir);
        }
        Err(other) => panic!("unexpected open error: {other:?}"),
    }
    let started = std::time::Instant::now();
    let report = inspect(&engram_path).unwrap();
    eprintln!(
        "inspect {} took {:?}",
        engram_path.display(),
        started.elapsed()
    );
    assert_eq!(report.format, "legacy_v3");
    assert_eq!(
        report.architecture.as_deref(),
        Some("DeepseekV41EngramTable")
    );
    assert_eq!(report.tensor_count, 1);
    assert_eq!(report.total_params, 196_613_849_600);
    assert_eq!(report.total_tensor_bytes, 110_595_290_400);
    assert_eq!(report.dtypes.get("iq4_nl"), Some(&1));
    assert_eq!(report.resources, vec!["resource/engram/hot_profile"]);
    assert!(!report.loadable);
    assert!(report.hint.as_deref().unwrap().contains("component-only"));
    match open_model(&engram_path).unwrap_err() {
        FormatError::NotLoadable { format, reason, .. } => {
            assert_eq!(format, "legacy_v3");
            assert!(reason.contains("no text model component"), "{reason}");
        }
        other => panic!("expected NotLoadable, got {other:?}"),
    }
}

#[test]
fn qwen4_classification_requires_both_architecture_and_model_type() {
    let dir = temp_dir("classify-predicate");
    let payload = vec![0u8; 32];

    let mut missing_arch = qwen4_text_config(2048);
    missing_arch
        .as_object_mut()
        .unwrap()
        .remove("architectures");
    let mut wrong_model_type = qwen4_text_config(2048);
    wrong_model_type["model_type"] = json!("something_else");
    let mut missing_model_type = qwen4_text_config(2048);
    missing_model_type
        .as_object_mut()
        .unwrap()
        .remove("model_type");

    let cases = [
        (missing_arch, "qwen4_exp_text"),
        (wrong_model_type, "something_else"),
        (missing_model_type, "Qwen4ExpForCausalLM"),
    ];
    for (i, (cfg, expected_label)) in cases.into_iter().enumerate() {
        let meta = meta_doc(
            json!({"text": {"config": cfg, "resources": {}}}),
            vec![],
            json!({}),
            payload.len() as u64,
        );
        let p = write_file(
            &dir,
            &format!("pred-{i}.ninfer"),
            &build_container(&meta, &payload),
        );
        let report = inspect(&p).unwrap();
        assert_eq!(
            report.architecture.as_deref(),
            Some(expected_label),
            "case {i}"
        );
        assert!(!report.loadable, "case {i}");
        assert!(
            report.hint.as_deref().unwrap().contains("inspect-only"),
            "case {i}: {:?}",
            report.hint
        );
        assert_eq!(architecture_of(&p), None, "case {i}");
        match open_model(&p).unwrap_err() {
            FormatError::UnsupportedArchitecture { model_type, hint } => {
                assert_eq!(model_type, expected_label, "case {i}");
                assert!(hint.contains("inspect"), "case {i}: {hint}");
            }
            other => panic!("case {i}: expected UnsupportedArchitecture, got {other:?}"),
        }
        assert!(matches!(
            convert_to_gguf(
                &p,
                &dir.join(format!("pred-{i}.gguf")),
                &ConvertOptions::default()
            )
            .unwrap_err(),
            FormatError::UnsupportedArchitecture { .. }
        ));
    }
    let _ = fs::remove_dir_all(&dir);
}

fn engram_config(layers: [u64; 2], layer_rows: [u64; 2], rows: u64) -> Value {
    json!({
        "architectures": ["DeepseekV41EngramTable"],
        "model_type": "deepseek_v41_engram",
        "layers": layers,
        "layer_rows": layer_rows,
        "rows": rows,
        "row_width": 256,
        "format": "gguf_iq4_nl"
    })
}

fn component_only_engram_bytes(layers: [u64; 2], layer_rows: [u64; 2], rows: u64) -> Vec<u8> {
    // Table bytes for 333 rows x 256 IQ4_NL values (144 bytes/row); other row
    // counts are only used for config-mismatch candidates.
    let table_bytes = rows * 144;
    let payload = vec![0u8; table_bytes as usize];
    let meta = meta_doc(
        json!({"engram": {
            "config": engram_config(layers, layer_rows, rows),
            "resources": {}
        }}),
        vec![json!({
            "id": "weight/000000",
            "shape": [rows, 256],
            "format": "gguf_iq4_nl",
            "layout": "gguf_blocks_v1",
            "offset": 0,
            "bytes": table_bytes,
            "kind": "tensor"
        })],
        json!({"engram/table": {"object": "weight/000000"}}),
        payload.len() as u64,
    );
    build_container(&meta, &payload)
}

fn main_engram_bytes(include_engram_config: bool) -> Vec<u8> {
    let payload = vec![0u8; 16];
    let engram = if include_engram_config {
        json!({
            "config": engram_config([1, 14], [111, 222], 333),
            "resources": {}
        })
    } else {
        json!({"resources": {}})
    };
    let meta = meta_doc(
        json!({
            "text": {
                "config": {
                    "architectures": ["DeepseekV41ForCausalLM"],
                    "model_type": "deepseek_v41",
                    "engram_layer_ids": [1, 14],
                    "engram_num_embeddings": [111, 222]
                },
                "resources": {}
            },
            "engram": engram
        }),
        vec![],
        json!({}),
        payload.len() as u64,
    );
    build_container(&meta, &payload)
}

#[test]
fn sibling_engram_detection_is_deterministic_and_config_matched() {
    let dir = temp_dir("engram-sibling");
    let main_bytes = main_engram_bytes(true);
    let main_path = write_file(&dir, "Model-Main.ninfer", &main_bytes);
    // Matching engram config, but neither an "engram" name nor the main
    // "Model-" prefix: must be prefiltered out before any header parse.
    write_file(
        &dir,
        "AAA-Zzz.ninfer",
        &component_only_engram_bytes([1, 14], [111, 222], 333),
    );
    // Right name shape, wrong rows config.
    write_file(
        &dir,
        "A-Engram-wrong.ninfer",
        &component_only_engram_bytes([1, 14], [111, 222], 999),
    );
    // Right name, invalid container bytes.
    write_file(&dir, "Bad-Engram.ninfer", b"not a legacy v3 container");
    // Two valid matching candidates: ambiguity must be reported, never
    // silently resolved by file-name order.
    write_file(
        &dir,
        "Model-Engram-A.ninfer",
        &component_only_engram_bytes([1, 14], [111, 222], 333),
    );
    write_file(
        &dir,
        "Model-Engram-B.ninfer",
        &component_only_engram_bytes([1, 14], [111, 222], 333),
    );

    for _ in 0..3 {
        let report = inspect(&main_path).unwrap();
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("ambiguous Engram companion")
                    && w.contains("Model-Engram-A.ninfer")
                    && w.contains("Model-Engram-B.ninfer")),
            "{:?}",
            report.warnings
        );
        assert!(
            report
                .warnings
                .iter()
                .all(|w| !w.contains("companion component-only container found nearby")),
            "{:?}",
            report.warnings
        );
    }

    // Without any config-matching sibling, only the external-table note is
    // emitted (no arbitrary sibling is accepted).
    let dir2 = temp_dir("engram-none");
    let main2 = write_file(&dir2, "Model-Main.ninfer", &main_bytes);
    write_file(
        &dir2,
        "AAA-Zzz.ninfer",
        &component_only_engram_bytes([1, 14], [111, 222], 333),
    );
    write_file(
        &dir2,
        "A-Engram-wrong.ninfer",
        &component_only_engram_bytes([1, 14], [111, 222], 999),
    );
    write_file(&dir2, "Bad-Engram.ninfer", b"not a legacy v3 container");
    let report = inspect(&main2).unwrap();
    assert!(
        report.warnings.iter().any(|w| w.contains(
            "engram component declares an external table (stored in a separate component-only container)"
        )),
        "{:?}",
        report.warnings
    );
    assert!(
        !report
            .warnings
            .iter()
            .any(|w| w.contains("companion component-only container found nearby")),
        "{:?}",
        report.warnings
    );

    // When the main engram component has no config, the text component's
    // engram_layer_ids / engram_num_embeddings still drive the config match.
    let dir3 = temp_dir("engram-text-config");
    let main3 = write_file(&dir3, "Model-Main.ninfer", &main_engram_bytes(false));
    write_file(
        &dir3,
        "Model-Engram-C.ninfer",
        &component_only_engram_bytes([1, 14], [111, 222], 333),
    );
    let report = inspect(&main3).unwrap();
    assert!(
        report.warnings.iter().any(|w| w
            .contains("companion component-only container found nearby: Model-Engram-C.ninfer")),
        "{:?}",
        report.warnings
    );

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&dir2);
    let _ = fs::remove_dir_all(&dir3);
}

#[test]
fn limits_and_duplicate_json_keys_are_handled() {
    let dir = temp_dir("limits");
    let payload = vec![0u8; 16];

    // 64 components is feasible; 65 exceeds MAX_COMPONENTS.
    let comps_ok: serde_json::Map<String, Value> = (0..MAX_COMPONENTS)
        .map(|i| (format!("c{i}"), json!({})))
        .collect();
    let meta = meta_doc(
        Value::Object(comps_ok),
        vec![],
        json!({}),
        payload.len() as u64,
    );
    let p = write_file(
        &dir,
        "components-ok.ninfer",
        &build_container(&meta, &payload),
    );
    let file = LegacyV3File::open(&p).unwrap();
    assert_eq!(file.components().len(), MAX_COMPONENTS);

    let comps_bad: serde_json::Map<String, Value> = (0..=MAX_COMPONENTS)
        .map(|i| (format!("c{i}"), json!({})))
        .collect();
    let meta = meta_doc(
        Value::Object(comps_bad),
        vec![],
        json!({}),
        payload.len() as u64,
    );
    let p = write_file(
        &dir,
        "components-bad.ninfer",
        &build_container(&meta, &payload),
    );
    match LegacyV3File::open(&p).unwrap_err() {
        FormatError::Limits { what, limit } => {
            assert!(what.contains("component count"), "{what}");
            assert_eq!(limit, MAX_COMPONENTS as u64);
        }
        other => panic!("expected Limits, got {other:?}"),
    }

    // 4096 contiguous parts is feasible; 4097 exceeds MAX_PARTS_PER_BINDING.
    let q8_row = 32usize;
    let rows = MAX_PARTS_PER_BINDING;
    let numel = (rows * q8_row) as u64;
    let tensor_bytes = numel / 32 * 34;
    let big_payload = vec![0u8; tensor_bytes as usize];
    let objects = vec![tensor_obj(
        "w",
        &[rows as u64, 32],
        "gguf_q8_0",
        "gguf_blocks_v1",
        0,
        tensor_bytes,
    )];
    let parts_ok: Vec<Value> = (0..rows)
        .map(|i| {
            json!({
                "object": "w",
                "range": [(i * q8_row) as u64, ((i + 1) * q8_row) as u64]
            })
        })
        .collect();
    let meta = meta_doc(
        json!({}),
        objects.clone(),
        json!({"p": {"parts": parts_ok}}),
        big_payload.len() as u64,
    );
    let p = write_file(
        &dir,
        "parts-ok.ninfer",
        &build_container(&meta, &big_payload),
    );
    let file = LegacyV3File::open(&p).unwrap();
    assert_eq!(file.bindings_with_parts(), 1);
    let resolved = file.resolve_binding("p").unwrap();
    assert_eq!(resolved.shape, vec![rows as u64, 32]);
    assert_eq!(resolved.byte_len, tensor_bytes);
    assert_eq!(resolved.elem_count, numel);

    let parts_bad: Vec<Value> = (0..=MAX_PARTS_PER_BINDING)
        .map(|_| json!({"object": "w", "range": [0, 32]}))
        .collect();
    let meta = meta_doc(
        json!({}),
        objects,
        json!({"p": {"parts": parts_bad}}),
        big_payload.len() as u64,
    );
    let p = write_file(
        &dir,
        "parts-bad.ninfer",
        &build_container(&meta, &big_payload),
    );
    match LegacyV3File::open(&p).unwrap_err() {
        FormatError::Limits { what, limit } => {
            assert!(what.contains("parts in binding 'p'"), "{what}");
            assert_eq!(limit, MAX_PARTS_PER_BINDING as u64);
        }
        other => panic!("expected Limits, got {other:?}"),
    }

    // Large accepted object/binding counts (well above the small fixtures,
    // below the 1M-object / 5M-binding limits enforced before validation).
    let big_count_objects = 1000usize;
    let big_count_bindings = 10_000usize;
    let big_count_payload = vec![0u8; 16 + big_count_objects];
    let mut big_count_objs = Vec::with_capacity(big_count_objects + 1);
    big_count_objs.push(tensor_obj("w", &[4], "fp32", "contiguous_le_v1", 0, 16));
    for i in 0..big_count_objects {
        big_count_objs.push(resource_obj(&format!("r{i}"), 16 + i as u64, 1));
    }
    let big_bindings: serde_json::Map<String, Value> = (0..big_count_bindings)
        .map(|i| (format!("b{i:05}"), json!({"object": "w"})))
        .collect();
    let meta = meta_doc(
        json!({}),
        big_count_objs,
        Value::Object(big_bindings),
        big_count_payload.len() as u64,
    );
    let p = write_file(
        &dir,
        "big-counts.ninfer",
        &build_container(&meta, &big_count_payload),
    );
    let file = LegacyV3File::open(&p).unwrap();
    assert_eq!(file.objects().len(), big_count_objects + 1);
    assert_eq!(file.bindings().len(), big_count_bindings);
    assert_eq!(file.tensor_count(), 1);
    assert_eq!(file.resource_count(), big_count_objects);

    // Duplicate JSON object keys follow serde_json's last-wins semantics: the
    // second "p" binding overrides the first.
    let dup_payload = vec![0u8; 32];
    let json = r#"{
        "components": {},
        "objects": [
            {"id":"a","kind":"tensor","shape":[4],"format":"fp32","layout":"contiguous_le_v1","offset":0,"bytes":16},
            {"id":"b","kind":"tensor","shape":[4],"format":"fp32","layout":"contiguous_le_v1","offset":16,"bytes":16}
        ],
        "bindings": {"p": {"object": "a"}, "p": {"object": "b"}},
        "uses": [],
        "metadata": {"name": "dup"},
        "files": [{"path": null, "payload_bytes": 32}]
    }"#;
    let p = write_file(
        &dir,
        "dup.ninfer",
        &build_container_bytes(json.as_bytes(), &dup_payload),
    );
    let file = LegacyV3File::open(&p).unwrap();
    let b = file.binding("p").unwrap();
    assert_eq!(b.object, file.object_index("b").unwrap());
    assert_ne!(b.object, file.object_index("a").unwrap());
    assert_eq!(
        file.resolve_binding("p").unwrap().abs_offset,
        file.payload_start() + 16
    );

    let _ = fs::remove_dir_all(&dir);
}
