//! SafeTensors reader / shard index / real-artifact inspection tests.

mod common;

use std::fs;
use std::path::PathBuf;

use common::*;
use loki_formats::safetensors::{
    ggml_type_for, is_prequantized_tensor_name, SafeDType, SafeTensorsFile, SafeTensorsModel,
    MAX_HEADER_BYTES,
};
use loki_formats::{inspect, open_model, FormatError, ModelFormat};
use loki_gguf::GgmlType;
use serde_json::{json, Map, Value};

fn open_err(bytes: &[u8], tag: &str) -> FormatError {
    let dir = temp_dir(tag);
    let p = write_file(&dir, "bad.safetensors", bytes);
    let err = match SafeTensorsFile::open(&p) {
        Ok(_) => panic!("expected error for {tag}"),
        Err(e) => e,
    };
    let _ = fs::remove_dir_all(&dir);
    err
}

#[test]
fn parses_single_file_dtypes_shapes_and_metadata() {
    let dir = temp_dir("st-basic");
    let w_data: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let tensors = vec![
        StTensor::new("w", "F32", &[2, 3], w_data.clone()),
        StTensor::new("b", "F16", &[1], vec![0x00, 0x3c]),
        StTensor::new("h", "BF16", &[2, 2], vec![1u8; 8]),
        StTensor::new("scalar", "F64", &[], 2.5f64.to_le_bytes().to_vec()),
        StTensor::new("i8", "I8", &[3], vec![0xff, 0x00, 0x7f]),
        StTensor::new("i16", "I16", &[2], vec![1u8; 4]),
        StTensor::new("i32", "I32", &[1], vec![2u8; 4]),
        StTensor::new("i64", "I64", &[1], vec![3u8; 8]),
    ];
    let bytes =
        build_safetensors_with_metadata(&tensors, Some(&[("format", "pt"), ("author", "test")]));
    let path = write_file(&dir, "model.safetensors", &bytes);
    let f = SafeTensorsFile::open(&path).unwrap();
    assert_eq!(f.tensors().len(), 8);
    assert_eq!(f.file_len(), bytes.len() as u64);
    assert_eq!(
        f.data_len(),
        w_data.len() as u64 + 2 + 8 + 8 + 3 + 4 + 4 + 8
    );
    assert_eq!(
        f.data_start(),
        8 + u64::from_le_bytes(bytes[0..8].try_into().unwrap())
    );
    let md = f.metadata().unwrap();
    assert_eq!(md.get("format").map(String::as_str), Some("pt"));
    assert_eq!(md.get("author").map(String::as_str), Some("test"));

    let w = f.tensor("w").unwrap();
    assert_eq!(w.dtype, SafeDType::F32);
    assert_eq!(w.shape, vec![2, 3]);
    assert_eq!(w.reversed_dims(), vec![3, 2]);
    assert_eq!(w.numel, 6);
    assert_eq!(w.byte_len, 24);
    assert_eq!(w.ggml_ty, Some(GgmlType::F32));
    assert_eq!(f.bytes_of(w).unwrap(), &w_data[..]);
    // Scalar has empty shape, one element; adapters decide the GGUF rank.
    let scalar = f.tensor("scalar").unwrap();
    assert_eq!(scalar.shape, Vec::<u64>::new());
    assert_eq!(scalar.numel, 1);
    assert_eq!(scalar.byte_len, 8);
    assert_eq!(scalar.ggml_ty, Some(GgmlType::F64));
    // Dtype mapping for integer types.
    for (name, ty) in [
        ("i8", GgmlType::I8),
        ("i16", GgmlType::I16),
        ("i32", GgmlType::I32),
        ("i64", GgmlType::I64),
        ("b", GgmlType::F16),
        ("h", GgmlType::BF16),
    ] {
        assert_eq!(f.tensor(name).unwrap().ggml_ty, Some(ty), "{name}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn accepts_unsorted_header_entries_when_data_tiles() {
    let dir = temp_dir("st-unsorted");
    let mut header = Map::new();
    // "a" is stored second in the data section, "b" first.
    header.insert(
        "a".to_string(),
        json!({"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}),
    );
    header.insert(
        "b".to_string(),
        json!({"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}),
    );
    let mut data = Vec::new();
    data.extend_from_slice(&1.0f32.to_le_bytes());
    data.extend_from_slice(&2.0f32.to_le_bytes());
    let bytes = wrap_header(&Value::Object(header), &data);
    let path = write_file(&dir, "model.safetensors", &bytes);
    let f = SafeTensorsFile::open(&path).unwrap();
    assert_eq!(f.tensors().len(), 2);
    assert_eq!(
        f.bytes_of(f.tensor("a").unwrap()).unwrap(),
        &2.0f32.to_le_bytes()
    );
    assert_eq!(
        f.bytes_of(f.tensor("b").unwrap()).unwrap(),
        &1.0f32.to_le_bytes()
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_corrupt_headers_and_layouts() {
    // Empty / too short / header length bounds.
    assert!(matches!(
        open_err(b"", "empty"),
        FormatError::InvalidHeader { .. }
    ));
    assert!(matches!(
        open_err(b"\x02\x00\x00\x00\x00\x00\x00\x00{", "short"),
        FormatError::InvalidHeader { .. }
    ));
    let mut zero_len = 0u64.to_le_bytes().to_vec();
    zero_len.extend_from_slice(b"{}");
    assert!(matches!(
        open_err(&zero_len, "hlen0"),
        FormatError::InvalidHeader { .. }
    ));
    let mut one_len = 1u64.to_le_bytes().to_vec();
    one_len.extend_from_slice(b"{x");
    assert!(matches!(
        open_err(&one_len, "hlen1"),
        FormatError::InvalidHeader { .. }
    ));
    // Declared header length exceeds file size.
    let mut huge = 1000u64.to_le_bytes().to_vec();
    huge.extend_from_slice(b"{}");
    let err = open_err(&huge, "hlen-oob");
    assert!(matches!(err, FormatError::InvalidHeader { .. }));
    assert!(err.to_string().contains("exceeds file size"), "{err}");
    // Header length beyond the 100 MiB cap.
    let mut over = (MAX_HEADER_BYTES + 1).to_le_bytes().to_vec();
    over.extend_from_slice(b"{}");
    assert!(matches!(
        open_err(&over, "hlen-limit"),
        FormatError::Limits { .. }
    ));
    // Malformed JSON / non-object / duplicate tensor name.
    let mut bad_json = 4u64.to_le_bytes().to_vec();
    bad_json.extend_from_slice(b"{bad");
    assert!(matches!(
        open_err(&bad_json, "badjson"),
        FormatError::InvalidHeader { .. }
    ));
    let arr = wrap_header(&json!([1, 2, 3]), &[]);
    assert!(matches!(
        open_err(&arr, "array"),
        FormatError::InvalidHeader { .. }
    ));
    let dup_header = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut dup = (dup_header.len() as u64).to_le_bytes().to_vec();
    dup.extend_from_slice(dup_header);
    dup.extend_from_slice(&[0u8; 4]);
    let err = open_err(&dup, "dup");
    assert!(matches!(err, FormatError::InvalidHeader { .. }));
    assert!(err.to_string().contains("duplicate"), "{err}");
    // Duplicate __metadata__.
    let dup_md = br#"{"__metadata__":{"a":"1"},"__metadata__":{"b":"2"}}"#;
    let mut dmd = (dup_md.len() as u64).to_le_bytes().to_vec();
    dmd.extend_from_slice(dup_md);
    assert!(matches!(
        open_err(&dmd, "dupmd"),
        FormatError::InvalidHeader { .. }
    ));
    // Non-string metadata value.
    let bad_md = wrap_header(&json!({"__metadata__": {"format": 1}}), &[]);
    assert!(matches!(
        open_err(&bad_md, "badmd"),
        FormatError::InvalidHeader { .. }
    ));
    // Unknown dtype.
    let unknown_dtype = wrap_header(
        &json!({"a": {"dtype": "F7", "shape": [1], "data_offsets": [0, 4]}}),
        &[0u8; 4],
    );
    let err = open_err(&unknown_dtype, "dtype");
    assert!(matches!(err, FormatError::InvalidHeader { .. }));
    assert!(err.to_string().contains("F7"), "{err}");
    // Extra tensor field is rejected by the strict raw schema.
    let extra_field = wrap_header(
        &json!({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4], "extra": 1}}),
        &[0u8; 4],
    );
    assert!(matches!(
        open_err(&extra_field, "extra-field"),
        FormatError::InvalidHeader { .. }
    ));
    // Rank > 8 and zero-sized dimension.
    let rank9 = wrap_header(
        &json!({"a": {"dtype": "F32", "shape": [1,1,1,1,1,1,1,1,1], "data_offsets": [0, 4]}}),
        &[0u8; 4],
    );
    assert!(matches!(
        open_err(&rank9, "rank9"),
        FormatError::Limits { .. }
    ));
    let zero_dim = wrap_header(
        &json!({"a": {"dtype": "F32", "shape": [0, 4], "data_offsets": [0, 0]}}),
        &[],
    );
    assert!(matches!(
        open_err(&zero_dim, "zero-dim"),
        FormatError::CorruptTensor { .. }
    ));
    // Shape element-count / byte-size overflow.
    let numel_overflow = wrap_header(
        &json!({"a": {"dtype": "F32", "shape": [4294967296u64, 4294967296u64], "data_offsets": [0, 4]}}),
        &[0u8; 4],
    );
    assert!(matches!(
        open_err(&numel_overflow, "numel-overflow"),
        FormatError::CorruptTensor { .. }
    ));
    let bytes_overflow = wrap_header(
        &json!({"a": {"dtype": "F64", "shape": [2305843009213693952u64], "data_offsets": [0, 8]}}),
        &[0u8; 8],
    );
    assert!(matches!(
        open_err(&bytes_overflow, "bytes-overflow"),
        FormatError::CorruptTensor { .. }
    ));
    // Offsets: wrong arity, begin > end, end > data_len, size mismatch.
    for (tag, header, data) in [
        (
            "offsets-arity",
            json!({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}),
            vec![0u8; 4],
        ),
        (
            "offsets-order",
            json!({"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 0]}}),
            vec![0u8; 4],
        ),
        (
            "offsets-oob",
            json!({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}),
            vec![0u8; 3],
        ),
    ] {
        let bytes = wrap_header(&header, &data);
        assert!(
            matches!(open_err(&bytes, tag), FormatError::InvalidHeader { .. }),
            "{tag}"
        );
    }
    let mismatch = wrap_header(
        &json!({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}),
        &[0u8; 4],
    );
    let err = open_err(&mismatch, "size-mismatch");
    assert!(matches!(err, FormatError::CorruptTensor { .. }));
    assert!(err.to_string().contains("needs 8 bytes"), "{err}");
    // Tiling: overlap, gap before first, gap between, trailing bytes.
    let overlap = wrap_header(
        &json!({
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
        }),
        &[0u8; 12],
    );
    assert!(matches!(
        open_err(&overlap, "overlap"),
        FormatError::InvalidHeader { .. }
    ));
    let gap_before = wrap_header(
        &json!({"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}),
        &[0u8; 8],
    );
    let err = open_err(&gap_before, "gap-before");
    assert!(matches!(err, FormatError::InvalidHeader { .. }));
    assert!(err.to_string().contains("gap before first"), "{err}");
    let gap_between = wrap_header(
        &json!({
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
        }),
        &[0u8; 12],
    );
    let err = open_err(&gap_between, "gap-between");
    assert!(matches!(err, FormatError::InvalidHeader { .. }));
    assert!(err.to_string().contains("gap of 4 bytes"), "{err}");
    let trailing = wrap_header(
        &json!({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}),
        &[0u8; 8],
    );
    let err = open_err(&trailing, "trailing");
    assert!(matches!(err, FormatError::InvalidHeader { .. }));
    assert!(err.to_string().contains("trailing"), "{err}");
    let empty_with_data = wrap_header(&json!({}), &[0u8; 4]);
    assert!(matches!(
        open_err(&empty_with_data, "empty-data"),
        FormatError::InvalidHeader { .. }
    ));
    // 64-bit offsets are parsed and bounds-checked without 32-bit truncation.
    let big_offsets = wrap_header(
        &json!({"a": {"dtype": "F32", "shape": [1], "data_offsets": [4294967296u64, 4294967300u64]}}),
        &[0u8; 4],
    );
    assert!(matches!(
        open_err(&big_offsets, "big-offsets"),
        FormatError::InvalidHeader { .. }
    ));
    // Empty header with empty data section is valid.
    let empty = wrap_header(&json!({}), &[]);
    let dir = temp_dir("st-empty");
    let p = write_file(&dir, "empty.safetensors", &empty);
    let f = SafeTensorsFile::open(&p).unwrap();
    assert_eq!(f.tensors().len(), 0);
    assert_eq!(f.data_len(), 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dtype_mapping_and_prequantized_names() {
    for (name, ty) in [
        ("F64", GgmlType::F64),
        ("F32", GgmlType::F32),
        ("F16", GgmlType::F16),
        ("BF16", GgmlType::BF16),
        ("I64", GgmlType::I64),
        ("I32", GgmlType::I32),
        ("I16", GgmlType::I16),
        ("I8", GgmlType::I8),
    ] {
        let dt = SafeDType::parse(name).unwrap();
        assert_eq!(dt.to_ggml(), Some(ty), "{name}");
        assert_eq!(ggml_type_for(dt, "t").unwrap(), ty);
    }
    for name in [
        "BOOL", "U8", "U16", "U32", "U64", "F8_E4M3", "F8_E5M2", "C64",
    ] {
        let dt = SafeDType::parse(name).unwrap();
        assert_eq!(dt.to_ggml(), None, "{name}");
        let err = ggml_type_for(dt, "layer.weight").unwrap_err();
        match err {
            FormatError::UnsupportedDType { tensor, dtype } => {
                assert_eq!(tensor, "layer.weight");
                assert_eq!(dtype, name);
            }
            other => panic!("expected UnsupportedDType for {name}, got {other:?}"),
        }
    }
    assert!(SafeDType::parse("F7").is_none());
    assert!(SafeDType::parse("f32").is_none());

    for name in [
        "model.layers.0.self_attn.q_proj.qweight",
        "model.layers.0.self_attn.q_proj.qzeros",
        "model.layers.0.self_attn.q_proj.scales",
        "model.layers.0.self_attn.q_proj.g_idx",
        "model.layers.0.self_attn.q_proj.weight_scale",
        "model.layers.0.self_attn.q_proj.weight_scale_inv",
        "model.layers.0.self_attn.q_proj.input_scale",
        "model.layers.0.self_attn.q_proj.absmax",
        "model.layers.0.mlp.down_proj.weight.quant_map",
    ] {
        assert!(is_prequantized_tensor_name(name), "{name}");
    }
    for name in [
        "model.layers.0.self_attn.q_proj.weight",
        "model.embed_tokens.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "lm_head.weight",
    ] {
        assert!(!is_prequantized_tensor_name(name), "{name}");
    }
}

#[test]
fn indexed_shards_open_and_cross_validate() {
    let dir = temp_dir("st-index");
    let s1 = "model-00001-of-00002.safetensors";
    let s2 = "model-00002-of-00002.safetensors";
    write_safetensors(
        &dir.join(s1),
        &[
            StTensor::new("a", "F32", &[2], vec![1u8; 8]),
            StTensor::new("b", "F32", &[2], vec![2u8; 8]),
        ],
    );
    write_safetensors(
        &dir.join(s2),
        &[StTensor::new("c", "F16", &[2], vec![3u8; 4])],
    );
    let index = json!({
        "metadata": {"total_size": 20},
        "weight_map": {"a": s1, "b": s1, "c": s2}
    });
    write_file(
        &dir,
        "model.safetensors.index.json",
        serde_json::to_string(&index).unwrap().as_bytes(),
    );

    let model = SafeTensorsModel::open(&dir).unwrap();
    assert_eq!(model.shards().len(), 2);
    assert_eq!(model.tensor_count(), 3);
    assert_eq!(model.total_tensor_bytes(), 20);
    assert_eq!(
        model.total_file_bytes(),
        model.shards().iter().map(|s| s.file_len()).sum::<u64>()
    );
    assert!(model.index_path().is_some());
    assert!(!model.is_single_file());
    let (shard, info) = model.tensor("c").unwrap();
    assert_eq!(shard, 1);
    assert_eq!(info.dtype, SafeDType::F16);
    assert_eq!(model.bytes_of(shard, info).unwrap(), &[3u8; 4]);
    let (shard_a, info_a) = model.tensor("a").unwrap();
    assert_eq!(shard_a, 0);
    assert_eq!(model.bytes_of(shard_a, info_a).unwrap(), &[1u8; 8]);

    // Opening the first shard directly sees only that shard's tensors.
    let single = SafeTensorsModel::open(&dir.join(s1)).unwrap();
    assert_eq!(single.shards().len(), 1);
    assert_eq!(single.tensor_count(), 2);
    assert!(single.is_single_file());
    assert!(single.tensor("c").is_none());
    assert!(single.index_path().is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn directory_discovery_without_index() {
    // model.safetensors preferred.
    let dir = temp_dir("st-dir-model");
    write_safetensors(
        &dir.join("model.safetensors"),
        &[StTensor::new("a", "F32", &[1], vec![0u8; 4])],
    );
    write_safetensors(
        &dir.join("other.safetensors"),
        &[StTensor::new("b", "F32", &[1], vec![0u8; 4])],
    );
    let m = SafeTensorsModel::open(&dir).unwrap();
    assert_eq!(m.shards().len(), 1);
    assert_eq!(
        m.shards()[0].path().file_name().unwrap(),
        "model.safetensors"
    );
    assert_eq!(m.tensor_count(), 1);
    let _ = fs::remove_dir_all(&dir);

    // Exactly one arbitrary *.safetensors file.
    let dir = temp_dir("st-dir-one");
    write_safetensors(
        &dir.join("weights.safetensors"),
        &[StTensor::new("x", "F32", &[1], vec![0u8; 4])],
    );
    let m = SafeTensorsModel::open(&dir).unwrap();
    assert_eq!(m.tensor_count(), 1);
    let _ = fs::remove_dir_all(&dir);

    // Multiple files without an index -> error listing candidates.
    let dir = temp_dir("st-dir-multi");
    write_safetensors(
        &dir.join("a.safetensors"),
        &[StTensor::new("a", "F32", &[1], vec![0u8; 4])],
    );
    write_safetensors(
        &dir.join("b.safetensors"),
        &[StTensor::new("b", "F32", &[1], vec![0u8; 4])],
    );
    let err = SafeTensorsModel::open(&dir).unwrap_err();
    assert!(matches!(err, FormatError::InvalidIndex { .. }));
    let msg = err.to_string();
    assert!(
        msg.contains("a.safetensors") && msg.contains("b.safetensors"),
        "{msg}"
    );
    let _ = fs::remove_dir_all(&dir);

    // No weights at all -> UnsupportedFormat.
    let dir = temp_dir("st-dir-none");
    write_file(&dir, "config.json", b"{}");
    let err = SafeTensorsModel::open(&dir).unwrap_err();
    assert!(matches!(err, FormatError::UnsupportedFormat { .. }));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn index_errors_missing_shard_traversal_total_size_extra_missing() {
    let make_index = |dir: &std::path::Path, index: Value| {
        write_file(
            dir,
            "model.safetensors.index.json",
            serde_json::to_string(&index).unwrap().as_bytes(),
        );
    };
    let write_shard = |dir: &std::path::Path, name: &str, tensors: &[StTensor]| {
        write_safetensors(&dir.join(name), tensors);
    };

    // Missing shard file.
    let dir = temp_dir("st-index-missing-shard");
    make_index(&dir, json!({"weight_map": {"a": "missing.safetensors"}}));
    let err = SafeTensorsModel::open(&dir).unwrap_err();
    assert!(matches!(err, FormatError::Shard { .. }), "{err:?}");
    assert!(err.to_string().contains("failed to open shard"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Traversal and absolute shard names.
    for (tag, bad) in [
        ("st-index-traversal", "../outside.safetensors"),
        ("st-index-absolute", "C:\\outside.safetensors"),
        ("st-index-slash", "sub/../../outside.safetensors"),
    ] {
        let dir = temp_dir(tag);
        make_index(&dir, json!({"weight_map": {"a": bad}}));
        let err = SafeTensorsModel::open(&dir).unwrap_err();
        assert!(matches!(err, FormatError::Shard { .. }), "{tag}: {err:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    // total_size mismatch.
    let dir = temp_dir("st-index-total");
    write_shard(
        &dir,
        "s.safetensors",
        &[StTensor::new("a", "F32", &[1], vec![0u8; 4])],
    );
    make_index(
        &dir,
        json!({"metadata": {"total_size": 8}, "weight_map": {"a": "s.safetensors"}}),
    );
    let err = SafeTensorsModel::open(&dir).unwrap_err();
    assert!(matches!(err, FormatError::InvalidIndex { .. }), "{err:?}");
    assert!(err.to_string().contains("total_size"), "{err}");
    // 64-bit total_size comparison does not overflow.
    make_index(
        &dir,
        json!({"metadata": {"total_size": 5000000000u64}, "weight_map": {"a": "s.safetensors"}}),
    );
    let err = SafeTensorsModel::open(&dir).unwrap_err();
    assert!(matches!(err, FormatError::InvalidIndex { .. }));
    let _ = fs::remove_dir_all(&dir);

    // Extra tensor in shard not listed in index.
    let dir = temp_dir("st-index-extra");
    write_shard(
        &dir,
        "s.safetensors",
        &[
            StTensor::new("a", "F32", &[1], vec![0u8; 4]),
            StTensor::new("extra", "F32", &[1], vec![0u8; 4]),
        ],
    );
    make_index(&dir, json!({"weight_map": {"a": "s.safetensors"}}));
    let err = SafeTensorsModel::open(&dir).unwrap_err();
    assert!(matches!(err, FormatError::Shard { .. }), "{err:?}");
    assert!(err.to_string().contains("not listed in the index"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // Tensor listed in index but missing from shard.
    let dir = temp_dir("st-index-needed");
    write_shard(
        &dir,
        "s.safetensors",
        &[StTensor::new("a", "F32", &[1], vec![0u8; 4])],
    );
    make_index(
        &dir,
        json!({"weight_map": {"a": "s.safetensors", "b": "s.safetensors"}}),
    );
    let err = SafeTensorsModel::open(&dir).unwrap_err();
    assert!(matches!(err, FormatError::Shard { .. }), "{err:?}");
    assert!(
        err.to_string().contains("missing from the shard header"),
        "{err}"
    );
    let _ = fs::remove_dir_all(&dir);

    // Malformed index JSON / empty weight_map / invalid shard inner header.
    let dir = temp_dir("st-index-badjson");
    write_file(&dir, "model.safetensors.index.json", b"{not json");
    assert!(matches!(
        SafeTensorsModel::open(&dir).unwrap_err(),
        FormatError::InvalidIndex { .. }
    ));
    write_file(&dir, "model.safetensors.index.json", b"{\"weight_map\":{}}");
    assert!(matches!(
        SafeTensorsModel::open(&dir).unwrap_err(),
        FormatError::InvalidIndex { .. }
    ));
    write_file(&dir, "bad.safetensors", b"garbage");
    write_file(
        &dir,
        "model.safetensors.index.json",
        b"{\"weight_map\":{\"a\":\"bad.safetensors\"}}",
    );
    let err = SafeTensorsModel::open(&dir).unwrap_err();
    assert!(matches!(err, FormatError::InvalidHeader { .. }), "{err:?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn prequantized_and_unsupported_dtype_checkpoints_reject_loading() {
    // GPTQ-style names trigger PreQuantized before dtype mapping.
    let dir = temp_dir("st-gptq");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("qwen2", "Qwen2ForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    let (tok, _) = tiny_tokenizer_json();
    write_file(&dir, "tokenizer.json", &tok);
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            StTensor::new(
                "model.embed_tokens.weight",
                "F16",
                &[259, 16],
                vec![0u8; 259 * 16 * 2],
            ),
            StTensor::new(
                "model.layers.0.self_attn.q_proj.qweight",
                "I32",
                &[1],
                vec![0u8; 4],
            ),
        ],
    );
    let err = open_model(&dir).unwrap_err();
    assert!(matches!(err, FormatError::PreQuantized { .. }), "{err:?}");
    assert!(err.to_string().contains("qweight"), "{err}");
    let _ = fs::remove_dir_all(&dir);

    // F8_E4M3 tensor reaches dtype rejection (config + tokenizer are valid).
    let dir = temp_dir("st-fp8");
    write_file(
        &dir,
        "config.json",
        serde_json::to_string(&tiny_config("llama", "LlamaForCausalLM"))
            .unwrap()
            .as_bytes(),
    );
    let (tok, _) = tiny_tokenizer_json();
    write_file(&dir, "tokenizer.json", &tok);
    write_safetensors(
        &dir.join("model.safetensors"),
        &[StTensor::new(
            "model.embed_tokens.weight",
            "F8_E4M3",
            &[259, 16],
            vec![0u8; 259 * 16],
        )],
    );
    let err = open_model(&dir).unwrap_err();
    match err {
        FormatError::UnsupportedDType { tensor, dtype } => {
            assert_eq!(tensor, "model.embed_tokens.weight");
            assert_eq!(dtype, "F8_E4M3");
        }
        other => panic!("expected UnsupportedDType, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&dir);
}

fn real_dspark_path() -> Option<PathBuf> {
    let path = std::env::var_os("LOKI_SAFETENSORS_REAL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                r"C:\models\minimax-m3.1-flash-uncensored-Q3_K_M\dspark\model-dspark-00001.safetensors",
            )
        });
    if path.is_file() {
        Some(path)
    } else {
        eprintln!(
            "skipping real dspark SafeTensors test: {} is not present",
            path.display()
        );
        None
    }
}

#[test]
fn real_dspark_inspect_cleanly_rejects_load() {
    let Some(path) = real_dspark_path() else {
        return;
    };
    // Reader accepts all 97 tensors (including F8_E4M3/U8) and validates tiling.
    let file = SafeTensorsFile::open(&path).unwrap();
    assert_eq!(file.tensors().len(), 97);
    assert_eq!(file.data_len(), 2_301_852_674);
    assert_eq!(
        file.metadata()
            .and_then(|m| m.get("format"))
            .map(String::as_str),
        Some("pt")
    );
    assert_eq!(file.file_len(), 2_301_867_426);
    let mut dtype_counts = std::collections::BTreeMap::new();
    for t in file.tensors() {
        *dtype_counts.entry(t.dtype.name()).or_insert(0) += 1;
    }
    assert_eq!(dtype_counts.get("BF16"), Some(&27));
    assert_eq!(dtype_counts.get("F8_E4M3"), Some(&35));
    assert_eq!(dtype_counts.get("U8"), Some(&35));

    // Standalone file inspection never loads the 2.3 GB payload.
    let report = inspect(&path).unwrap();
    assert_eq!(report.format, "safetensors");
    assert_eq!(report.container, "safetensors");
    assert_eq!(report.tensor_count, 97);
    assert_eq!(report.total_tensor_bytes, 2_301_852_674);
    assert_eq!(report.dtypes.get("BF16"), Some(&27));
    assert_eq!(report.dtypes.get("F8_E4M3"), Some(&35));
    assert_eq!(report.dtypes.get("U8"), Some(&35));
    assert!(!report.loadable);
    let hint = report.hint.clone().unwrap_or_default();
    assert!(hint.to_lowercase().contains("dspark"), "{hint}");
    assert_eq!(report.shards.len(), 1);
    assert_eq!(report.shards[0].file, "model-dspark-00001.safetensors");
    assert_eq!(report.shards[0].bytes, 2_301_867_426);
    assert!(report.resources.iter().any(|r| r == "config.json"));
    // Report is JSON-serializable and round-trips.
    let json = serde_json::to_string(&report).unwrap();
    let back: loki_formats::ModelReport = serde_json::from_str(&json).unwrap();
    assert_eq!(back.tensor_count, 97);
    assert!(!back.loadable);

    // Directory inspection (index + shard) agrees on counts.
    let dir = path.parent().unwrap();
    let dir_report = inspect(dir).unwrap();
    assert_eq!(dir_report.format, "hf-dir");
    assert_eq!(dir_report.container, "safetensors-sharded");
    assert_eq!(dir_report.tensor_count, 97);
    assert_eq!(dir_report.total_tensor_bytes, 2_301_852_674);
    assert!(!dir_report.loadable);

    // Direct loading rejects the draft component with a clear architecture error
    // (before any tensor materialization/dtype rejection).
    let err = open_model(&path).unwrap_err();
    match err {
        FormatError::UnsupportedArchitecture { hint, .. } => {
            assert!(hint.to_lowercase().contains("dspark"), "{hint}")
        }
        other => panic!("expected UnsupportedArchitecture for dspark, got {other:?}"),
    }
    // Detection classifies both the file and the directory.
    let det = loki_formats::detect_format(&path).unwrap();
    assert_eq!(det.format, ModelFormat::SafeTensors);
    assert!(!det.is_dir);
    let det_dir = loki_formats::detect_format(dir).unwrap();
    assert_eq!(det_dir.format, ModelFormat::SafeTensors);
    assert!(det_dir.is_dir);
}
