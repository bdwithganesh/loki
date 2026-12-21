//! PyTorch `.bin` (ZIP + restricted pickle) reader tests.

mod common;

use std::fs;
use std::path::Path;

use common::*;
use loki_formats::safetensors::SafeDType;
use loki_formats::torch_bin::TorchBinModel;
use loki_formats::{
    detect_format, inspect, open_model, open_model_with, FormatError, ModelFormat, OpenOptions,
};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
        .collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
        .collect()
}

fn base_archive(prefix: &str) -> Vec<u8> {
    TorchArchiveSpec::new(prefix)
        .storage("0", "FloatStorage", f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
        .tensor(TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2]))
        .build()
}

fn write_archive(dir: &Path, name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn hf_dir_stored_and_deflate_match_safetensors() {
    for (dtype, deflate) in [("F32", false), ("BF16", true)] {
        let st_dir = write_tiny_dense_hf_dir(&format!("torch-st-{dtype}"), dtype);
        let th_dir = write_tiny_dense_hf_torch_dir(&format!("torch-th-{dtype}"), dtype, deflate);
        let st_open = open_model(&st_dir).unwrap();
        let th_open = open_model(&th_dir).unwrap();
        assert_eq!(th_open.format, ModelFormat::TorchBin);
        assert_eq!(th_open.format_label(), "hf-dir");
        assert!(!st_open.gguf.is_virtual() || st_open.gguf.is_virtual());
        assert_eq!(
            th_open.gguf.get_str("general.source_format"),
            Some("torch_bin")
        );
        assert_eq!(
            st_open.gguf.get_str("general.source_format"),
            Some("safetensors")
        );
        assert_eq!(th_open.materialized_bytes, 0);
        assert_eq!(st_open.gguf.tensors().len(), th_open.gguf.tensors().len());
        assert_eq!(st_open.gguf.tensors().len(), 27);
        for (a, b) in st_open
            .gguf
            .tensors()
            .iter()
            .zip(th_open.gguf.tensors().iter())
        {
            assert_eq!(a.name, b.name);
            assert_eq!(a.dims, b.dims);
            assert_eq!(a.ty, b.ty);
            assert_eq!(
                st_open.gguf.tensor_bytes_of(a).unwrap(),
                th_open.gguf.tensor_bytes_of(b).unwrap(),
                "tensor {} differs",
                a.name
            );
        }
        assert_eq!(
            th_open.source_bytes,
            fs::metadata(th_dir.join("pytorch_model.bin"))
                .unwrap()
                .len()
        );
        let st_report = inspect(&st_dir).unwrap();
        let th_report = inspect(&th_dir).unwrap();
        assert_eq!(th_report.format, "hf-dir");
        assert_eq!(th_report.container, "torch_bin");
        assert_eq!(st_report.architecture, th_report.architecture);
        assert_eq!(th_report.name.as_deref(), Some("tiny-test"));
        assert_eq!(th_report.tensor_count, 27);
        assert_eq!(th_report.total_params, st_report.total_params);
        assert_eq!(th_report.total_tensor_bytes, st_report.total_tensor_bytes);
        assert_eq!(th_report.dtypes.get(dtype), Some(&27));
        assert!(th_report.loadable, "{:?}", th_report.hint);
        assert_eq!(th_report.shards.len(), 1);
        assert_eq!(th_report.shards[0].file, "pytorch_model.bin");
        assert_eq!(th_report.shards[0].tensors, 27);
        assert!(th_report.shards[0].bytes > 0);
        assert!(th_report.resources.iter().any(|r| r == "config.json"));
        assert!(th_report.resources.iter().any(|r| r == "tokenizer.json"));

        // Standalone `.bin` file with sibling config/tokenizer.
        let single_dir = temp_dir(&format!("torch-single-{dtype}"));
        for entry in fs::read_dir(&th_dir).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name();
            if name == "pytorch_model.bin" {
                fs::copy(entry.path(), single_dir.join("weights.bin")).unwrap();
            } else {
                fs::copy(entry.path(), single_dir.join(name)).unwrap();
            }
        }
        let single = single_dir.join("weights.bin");
        let det = detect_format(&single).unwrap();
        assert_eq!(det.format, ModelFormat::TorchBin);
        assert!(!det.is_dir);
        let rep = inspect(&single).unwrap();
        assert_eq!(rep.format, "torch_bin");
        assert_eq!(rep.container, "torch_bin");
        assert!(rep.loadable);
        assert_eq!(rep.shards[0].file, "weights.bin");
        let opened = open_model(&single).unwrap();
        assert_eq!(opened.format, ModelFormat::TorchBin);
        assert_eq!(opened.format_label(), "torch_bin");
        for (a, b) in st_open
            .gguf
            .tensors()
            .iter()
            .zip(opened.gguf.tensors().iter())
        {
            assert_eq!(a.name, b.name);
            assert_eq!(
                st_open.gguf.tensor_bytes_of(a).unwrap(),
                opened.gguf.tensor_bytes_of(b).unwrap()
            );
        }
    }
}

#[test]
fn handcrafted_layouts_tied_slices_gathers_parameters_and_zip64() {
    let store0: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let bytes0 = f32_bytes(&store0);
    let bytes1 = f16_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let bytes2 = bf16_bytes(&[0.5, -1.5, 2.0, 3.0, 4.5, -6.0]);
    let bytes3 = vec![1u8, 0, 1];

    for (tag, deflate, zip64, metadata_state) in [
        ("stored", false, false, false),
        ("deflate", true, false, false),
        ("zip64", false, true, false),
        ("metadata", false, false, true),
    ] {
        let dir = temp_dir(&format!("torch-layout-{tag}"));
        let mut spec = TorchArchiveSpec::new("archive");
        spec.deflate = deflate;
        spec.zip64 = zip64;
        spec.metadata_state = metadata_state;
        spec.storages = vec![
            ("0".into(), "FloatStorage".into(), bytes0.clone()),
            ("1".into(), "HalfStorage".into(), bytes1.clone()),
            ("2".into(), "BFloat16Storage".into(), bytes2.clone()),
            ("3".into(), "BoolStorage".into(), bytes3.clone()),
        ];
        spec.tensors = vec![
            TorchTensorSpec::new("a", "0", "FloatStorage", &[3, 4]),
            TorchTensorSpec::new("slice", "0", "FloatStorage", &[2, 4]).offset(4),
            TorchTensorSpec::new("tied", "0", "FloatStorage", &[3, 4]),
            TorchTensorSpec::new("transposed", "0", "FloatStorage", &[4, 3]).stride(&[1, 4]),
            TorchTensorSpec::new("col", "0", "FloatStorage", &[3])
                .stride(&[4])
                .offset(1),
            TorchTensorSpec::new("size1", "0", "FloatStorage", &[1, 4]).stride(&[99, 1]),
            TorchTensorSpec::new("half", "1", "HalfStorage", &[2, 3]),
            TorchTensorSpec::new("bf16", "2", "BFloat16Storage", &[2, 3]),
            TorchTensorSpec::new("scalar", "0", "FloatStorage", &[]).offset(5),
            TorchTensorSpec::new("boolv3", "3", "BoolStorage", &[3])
                .kind(TorchTensorKind::TensorV3)
                .v3_dtype("bool"),
            TorchTensorSpec::new("param", "0", "FloatStorage", &[2, 2])
                .kind(TorchTensorKind::Parameter),
            TorchTensorSpec::new("paramstate", "1", "HalfStorage", &[2, 3])
                .kind(TorchTensorKind::ParameterWithState),
        ];
        let path = write_archive(&dir, "weights.bin", &spec.build());
        let model = TorchBinModel::open(&path).unwrap_or_else(|e| panic!("{tag}: {e}"));
        assert_eq!(model.tensor_count(), 12, "{tag}");
        // transposed (48 bytes) + col (12 bytes) are gathered.
        assert_eq!(model.materialized_bytes(), 60, "{tag}");
        assert_eq!(model.warnings(), &[] as &[String], "{tag}");

        let get = |name: &str| -> &[u8] {
            let (_, _) = model
                .tensor(name)
                .unwrap_or_else(|| panic!("{tag}: {name}"));
            model.bytes_of(name).unwrap()
        };
        assert_eq!(get("a"), &bytes0[0..48]);
        assert_eq!(get("slice"), &bytes0[16..48]);
        assert_eq!(get("tied"), get("a"));
        let expected_transposed =
            f32_bytes(&[0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]);
        assert_eq!(get("transposed"), expected_transposed.as_slice());
        let expected_col = f32_bytes(&[1.0, 5.0, 9.0]);
        assert_eq!(get("col"), expected_col.as_slice());
        assert_eq!(get("size1"), &bytes0[0..16]);
        assert_eq!(get("half"), bytes1.as_slice());
        assert_eq!(get("bf16"), bytes2.as_slice());
        assert_eq!(get("scalar"), &bytes0[20..24]);
        assert_eq!(get("boolv3"), bytes3.as_slice());
        assert_eq!(get("param"), &bytes0[0..16]);
        assert_eq!(get("paramstate"), bytes1.as_slice());

        let (_, a_info) = model.tensor("a").unwrap();
        assert_eq!(a_info.dtype, SafeDType::F32);
        assert_eq!(a_info.shape, vec![3, 4]);
        assert_eq!(a_info.numel, 12);
        assert_eq!(a_info.byte_len, 48);
        let (_, half_info) = model.tensor("half").unwrap();
        assert_eq!(half_info.dtype, SafeDType::F16);
        let (_, bf_info) = model.tensor("bf16").unwrap();
        assert_eq!(bf_info.dtype, SafeDType::BF16);
        let (_, bool_info) = model.tensor("boolv3").unwrap();
        assert_eq!(bool_info.dtype, SafeDType::Bool);
        assert!(bool_info.ggml_ty.is_none());
        let (_, scalar_info) = model.tensor("scalar").unwrap();
        assert!(scalar_info.shape.is_empty());
        assert_eq!(scalar_info.numel, 1);
        // Report is standalone torch_bin without a sibling config: dtypes are
        // still reported and loadable is false (missing config.json).
        let report = inspect(&path).unwrap();
        assert_eq!(report.format, "torch_bin");
        assert_eq!(report.tensor_count, 12);
        assert_eq!(report.dtypes.get("F32"), Some(&8));
        assert_eq!(report.dtypes.get("F16"), Some(&2));
        assert_eq!(report.dtypes.get("BF16"), Some(&1));
        assert_eq!(report.dtypes.get("BOOL"), Some(&1));
        assert!(!report.loadable);
    }
}

#[test]
fn sharded_index_directory_matches_single_file_and_validates() {
    let st_dir = write_tiny_dense_hf_dir("torch-shard-ref", "F32");
    let st_open = open_model(&st_dir).unwrap();
    let tensors = parse_safetensors_fixture(&fs::read(st_dir.join("model.safetensors")).unwrap());
    assert_eq!(tensors.len(), 27);
    let total: u64 = tensors.iter().map(|t| t.data.len() as u64).sum();

    let dir = temp_dir("torch-sharded");
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::copy(st_dir.join(f), dir.join(f)).unwrap();
    }
    let shard_names = [
        "pytorch_model-00001-of-00002.bin",
        "pytorch_model-00002-of-00002.bin",
    ];
    let split = 14;
    write_torch_bin(&dir.join(shard_names[0]), &tensors[..split], false);
    write_torch_bin(&dir.join(shard_names[1]), &tensors[split..], true);
    let mut weight_map = serde_json::Map::new();
    for t in &tensors[..split] {
        weight_map.insert(t.name.clone(), serde_json::json!(shard_names[0]));
    }
    for t in &tensors[split..] {
        weight_map.insert(t.name.clone(), serde_json::json!(shard_names[1]));
    }
    let index = serde_json::json!({
        "metadata": {"total_size": total},
        "weight_map": weight_map,
    });
    fs::write(
        dir.join("pytorch_model.bin.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();
    assert_eq!(detect_format(&dir).unwrap().format, ModelFormat::TorchBin);
    let opened = open_model(&dir).unwrap();
    assert_eq!(opened.format, ModelFormat::TorchBin);
    assert_eq!(opened.format_label(), "hf-dir");
    assert_eq!(
        opened.source_bytes,
        fs::metadata(dir.join(shard_names[0])).unwrap().len()
            + fs::metadata(dir.join(shard_names[1])).unwrap().len()
    );
    for (a, b) in st_open
        .gguf
        .tensors()
        .iter()
        .zip(opened.gguf.tensors().iter())
    {
        assert_eq!(a.name, b.name);
        assert_eq!(
            st_open.gguf.tensor_bytes_of(a).unwrap(),
            opened.gguf.tensor_bytes_of(b).unwrap()
        );
    }
    let report = inspect(&dir).unwrap();
    assert_eq!(report.format, "hf-dir");
    assert_eq!(report.container, "torch_bin-sharded");
    assert_eq!(report.shards.len(), 2);
    assert_eq!(report.shards[0].file, shard_names[0]);
    assert_eq!(report.shards[1].file, shard_names[1]);
    assert_eq!(report.tensor_count, 27);
    assert!(report.loadable);

    // Missing shard file.
    let missing = temp_dir("torch-missing-shard");
    for f in fs::read_dir(&dir).unwrap() {
        let f = f.unwrap();
        if f.file_name() != shard_names[1] {
            fs::copy(f.path(), missing.join(f.file_name())).unwrap();
        }
    }
    match open_model(&missing).unwrap_err() {
        FormatError::Shard { detail, .. } => {
            assert!(detail.contains("failed to open shard"), "{detail}")
        }
        other => panic!("expected Shard, got {other:?}"),
    }

    // Total size mismatch.
    let bad_total = temp_dir("torch-bad-total");
    for f in fs::read_dir(&dir).unwrap() {
        let f = f.unwrap();
        fs::copy(f.path(), bad_total.join(f.file_name())).unwrap();
    }
    let mut bad_index = index.clone();
    bad_index["metadata"]["total_size"] = serde_json::json!(total + 1);
    fs::write(
        bad_total.join("pytorch_model.bin.index.json"),
        serde_json::to_vec(&bad_index).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        open_model(&bad_total).unwrap_err(),
        FormatError::InvalidIndex { .. }
    ));

    // Path traversal in a shard name.
    let trav = temp_dir("torch-traversal");
    for f in fs::read_dir(&dir).unwrap() {
        let f = f.unwrap();
        fs::copy(f.path(), trav.join(f.file_name())).unwrap();
    }
    let mut trav_index = index.clone();
    trav_index["weight_map"][&tensors[0].name] = serde_json::json!("../escape.bin");
    fs::write(
        trav.join("pytorch_model.bin.index.json"),
        serde_json::to_vec(&trav_index).unwrap(),
    )
    .unwrap();
    match open_model(&trav).unwrap_err() {
        FormatError::Shard { detail, .. } => assert!(detail.contains("forbidden"), "{detail}"),
        other => panic!("expected Shard traversal, got {other:?}"),
    }

    // Index lists a tensor missing from its shard.
    let missing_tensor = temp_dir("torch-shard-missing-tensor");
    for f in fs::read_dir(&dir).unwrap() {
        let f = f.unwrap();
        if f.file_name() != shard_names[0] {
            fs::copy(f.path(), missing_tensor.join(f.file_name())).unwrap();
        }
    }
    write_torch_bin(
        &missing_tensor.join(shard_names[0]),
        &tensors[1..split],
        false,
    );
    match open_model(&missing_tensor).unwrap_err() {
        FormatError::Shard { detail, .. } => assert!(detail.contains("missing"), "{detail}"),
        other => panic!("expected Shard missing, got {other:?}"),
    }

    // Shard contains a tensor not listed in the index.
    let extra_tensor = temp_dir("torch-shard-extra-tensor");
    for f in fs::read_dir(&dir).unwrap() {
        let f = f.unwrap();
        fs::copy(f.path(), extra_tensor.join(f.file_name())).unwrap();
    }
    let mut extra_tensors = tensors[..split].to_vec();
    extra_tensors.push(StTensor::new(
        "model.unexpected.weight",
        "F32",
        &[2],
        f32_bytes(&[1.0, 2.0]),
    ));
    write_torch_bin(&extra_tensor.join(shard_names[0]), &extra_tensors, false);
    match open_model(&extra_tensor).unwrap_err() {
        FormatError::Shard { detail, .. } => assert!(detail.contains("not listed"), "{detail}"),
        other => panic!("expected Shard extra, got {other:?}"),
    }

    // HF directory prefers SafeTensors when both are present.
    let both = temp_dir("torch-both");
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::copy(st_dir.join(f), both.join(f)).unwrap();
    }
    fs::copy(
        st_dir.join("model.safetensors"),
        both.join("model.safetensors"),
    )
    .unwrap();
    write_torch_bin(&both.join("pytorch_model.bin"), &tensors, false);
    assert_eq!(inspect(&both).unwrap().container, "safetensors");
    fs::remove_file(both.join("model.safetensors")).unwrap();
    assert_eq!(inspect(&both).unwrap().container, "torch_bin");
}

#[test]
fn corrupt_zip_and_container_rejections() {
    let dir = temp_dir("torch-corrupt");
    let base = base_archive("archive");
    let open_err = |name: &str, bytes: &[u8]| -> FormatError {
        let p = write_archive(&dir, name, bytes);
        TorchBinModel::open(&p).expect_err(name)
    };

    // Bad CRC32 on data.pkl.
    let pkl = torch_pickle_bytes(
        &[TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2])],
        &[("0".to_string(), 4)],
        false,
    );
    let bytes0 = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let bad_crc = build_zip(&[
        ZipSpec::raw(
            "archive/data.pkl",
            0,
            pkl.clone(),
            pkl.len() as u64,
            0xDEAD_BEEF,
        ),
        ZipSpec::stored("archive/version", b"3\n"),
        ZipSpec::stored("archive/byteorder", b"little"),
        ZipSpec::stored("archive/data/0", &bytes0),
    ]);
    let err = open_err("bad-crc.bin", &bad_crc);
    assert!(matches!(err, FormatError::Zip { .. }), "{err:?}");
    assert!(err.to_string().contains("CRC32"), "{err}");

    // Truncations.
    let err = open_err("trunc1.bin", &base[..base.len() / 2]);
    assert!(matches!(err, FormatError::Zip { .. }), "{err:?}");
    assert!(
        err.to_string().contains("end-of-central-directory"),
        "{err}"
    );
    let err = open_err("trunc2.bin", &base[..base.len() - 4]);
    assert!(matches!(err, FormatError::Zip { .. }), "{err:?}");
    let err = open_err("empty.bin", b"");
    assert!(matches!(err, FormatError::Zip { .. }), "{err:?}");

    // Zip bomb: per-entry declared ratio guard.
    let (_, comp_payload) = {
        let deflated = ZipSpec::deflated("x", &vec![0u8; 16]);
        ((), deflated.payload)
    };
    let bomb_ratio = build_zip(&[
        ZipSpec::stored("archive/data.pkl", &pkl),
        ZipSpec::stored("archive/version", b"3\n"),
        ZipSpec::raw(
            "archive/data/0",
            8,
            comp_payload,
            10_000_000,
            crc32(&vec![0u8; 16]),
        ),
    ]);
    let err = open_err("bomb-ratio.bin", &bomb_ratio);
    assert!(matches!(err, FormatError::Limits { .. }), "{err:?}");
    assert!(err.to_string().contains("ratio"), "{err}");

    // Zip bomb: declared size larger than the actual deflate output.
    let deflated = ZipSpec::deflated("x", &vec![0u8; 16]);
    let bomb_size = build_zip(&[
        ZipSpec::stored("archive/data.pkl", &pkl),
        ZipSpec::stored("archive/version", b"3\n"),
        ZipSpec::raw(
            "archive/data/0",
            8,
            deflated.payload,
            20,
            crc32(&vec![0u8; 16]),
        ),
    ]);
    let err = open_err("bomb-size.bin", &bomb_size);
    assert!(matches!(err, FormatError::Zip { .. }), "{err:?}");
    assert!(err.to_string().contains("decompressed size"), "{err}");

    // Path traversal / absolute / backslash member names.
    for bad_name in ["archive/../evil", "/absolute", "archive\\evil"] {
        let zip = build_zip(&[
            ZipSpec::stored(bad_name, b"x"),
            ZipSpec::stored("archive/data.pkl", &pkl),
            ZipSpec::stored("archive/version", b"3\n"),
        ]);
        let err = open_err(&format!("name-{}.bin", bad_name.len()), &zip);
        assert!(
            matches!(err, FormatError::Zip { .. }),
            "{bad_name}: {err:?}"
        );
    }

    // Encrypted flag.
    let enc = build_zip(&[
        ZipSpec::stored("archive/data.pkl", &pkl).with_flags(1),
        ZipSpec::stored("archive/version", b"3\n"),
    ]);
    let err = open_err("encrypted.bin", &enc);
    assert!(err.to_string().contains("encrypted"), "{err}");

    // Unsupported compression method.
    let method = build_zip(&[
        ZipSpec::stored("archive/data.pkl", &pkl),
        ZipSpec::raw("archive/version", 12, vec![1, 2], 2, crc32(&[1, 2])),
    ]);
    let err = open_err("method.bin", &method);
    assert!(err.to_string().contains("compression method 12"), "{err}");

    // Duplicate member names.
    let dup = build_zip(&[
        ZipSpec::stored("archive/data.pkl", &pkl),
        ZipSpec::stored("archive/version", b"3\n"),
        ZipSpec::stored("archive/version", b"3\n"),
    ]);
    let err = open_err("dup-member.bin", &dup);
    assert!(err.to_string().contains("duplicate member"), "{err}");

    // Local header name mismatch.
    let mismatch = build_zip(&[
        ZipSpec::stored("archive/data.pkl", &pkl).with_local_name("archive/other.pkl"),
        ZipSpec::stored("archive/version", b"3\n"),
    ]);
    let err = open_err("local-name.bin", &mismatch);
    assert!(err.to_string().contains("local header name"), "{err}");

    // Scripted code/ member.
    let mut scripted = TorchArchiveSpec::new("archive");
    scripted.storages = vec![("0".into(), "FloatStorage".into(), bytes0.clone())];
    scripted.tensors = vec![TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2])];
    scripted.extra_members = vec![("code/main.py".into(), b"print(1)".to_vec())];
    let err = open_err("scripted.bin", &scripted.build());
    assert!(
        matches!(err, FormatError::UnsupportedFormat { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("scripted/traced"), "{err}");

    // Missing version / unsupported version.
    let mut no_version = TorchArchiveSpec::new("archive");
    no_version.storages = vec![("0".into(), "FloatStorage".into(), bytes0.clone())];
    no_version.tensors = vec![TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2])];
    no_version.include_version = false;
    let err = open_err("no-version.bin", &no_version.build());
    assert!(err.to_string().contains("version"), "{err}");
    assert!(err.to_string().contains("torch>=1.6"), "{err}");

    let mut bad_version = TorchArchiveSpec::new("archive");
    bad_version.storages = vec![("0".into(), "FloatStorage".into(), bytes0.clone())];
    bad_version.tensors = vec![TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2])];
    bad_version.version_text = "9\n".into();
    let err = open_err("bad-version.bin", &bad_version.build());
    assert!(
        err.to_string()
            .contains("unsupported PyTorch zip serialization version 9"),
        "{err}"
    );

    // Big-endian archive.
    let mut big = TorchArchiveSpec::new("archive");
    big.storages = vec![("0".into(), "FloatStorage".into(), bytes0.clone())];
    big.tensors = vec![TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2])];
    big.byteorder = Some("big".into());
    let err = open_err("big.bin", &big.build());
    assert!(
        matches!(err, FormatError::UnsupportedFormat { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("big-endian"), "{err}");

    // Legacy non-zip torch pickle.
    let legacy = write_archive(&dir, "legacy.bin", b"\x80\x02}q\x00.");
    let det = detect_format(&legacy).unwrap();
    assert_eq!(det.format, ModelFormat::TorchBin);
    assert!(
        det.notes.iter().any(|n| n.contains("non-zip")),
        "{:?}",
        det.notes
    );
    let err = TorchBinModel::open(&legacy).unwrap_err();
    assert!(matches!(err, FormatError::Zip { .. }), "{err:?}");
    assert!(err.to_string().contains("not a ZIP archive"), "{err}");
    assert!(err.to_string().contains("torch>=1.6"), "{err}");
}

fn archive_with_pickle(dir: &Path, name: &str, pkl: Vec<u8>) -> std::path::PathBuf {
    let mut spec = TorchArchiveSpec::new("archive");
    spec.storages = vec![(
        "0".into(),
        "FloatStorage".into(),
        f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
    )];
    spec.tensors = vec![TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2])];
    spec.pickle = Some(pkl);
    write_archive(dir, name, &spec.build())
}

fn unicode(out: &mut Vec<u8>, s: &str) {
    out.push(b'X');
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn global(out: &mut Vec<u8>, module: &str, name: &str) {
    out.push(b'c');
    out.extend_from_slice(module.as_bytes());
    out.push(b'\n');
    out.extend_from_slice(name.as_bytes());
    out.push(b'\n');
}

#[test]
fn pickle_security_and_state_dict_rejections() {
    let dir = temp_dir("torch-pickle");
    let open_err = |name: &str, pkl: Vec<u8>| -> FormatError {
        let p = archive_with_pickle(&dir, name, pkl);
        TorchBinModel::open(&p).expect_err(name)
    };
    let global_pickle = |module: &str, name: &str| -> Vec<u8> {
        let mut pkl = vec![0x80, 0x02, b'}'];
        unicode(&mut pkl, "x");
        global(&mut pkl, module, name);
        pkl.push(b's');
        pkl.push(b'.');
        pkl
    };

    // Disallowed globals (code execution / quantized tensors / unknown storage).
    for (module, name, needle) in [
        ("os", "system", "os.system"),
        ("builtins", "eval", "builtins.eval"),
        ("torch._utils", "_rebuild_qtensor", "_rebuild_qtensor"),
        ("torch", "UntypedStorage", "UntypedStorage"),
        ("subprocess", "Popen", "subprocess.Popen"),
    ] {
        let err = open_err(&format!("global-{name}.bin"), global_pickle(module, name));
        assert!(
            matches!(err, FormatError::Pickle { .. }),
            "{module}.{name}: {err:?}"
        );
        assert!(err.to_string().contains(needle), "{module}.{name}: {err}");
    }

    // REDUCE on a non-callable (no global): "a" + EMPTY_TUPLE + REDUCE + STOP.
    let mut pkl = vec![0x80, 0x02];
    unicode(&mut pkl, "a");
    pkl.extend_from_slice(b")R.");
    let err = open_err("reduce-non-global.bin", pkl);
    assert!(matches!(err, FormatError::Pickle { .. }), "{err:?}");
    assert!(
        err.to_string().contains("not an allowlisted global"),
        "{err}"
    );

    // _codecs.encode with a disallowed encoding.
    pkl = vec![0x80, 0x02, b'}'];
    unicode(&mut pkl, "x");
    global(&mut pkl, "_codecs", "encode");
    pkl.push(b'(');
    unicode(&mut pkl, "abc");
    unicode(&mut pkl, "utf-8");
    pkl.extend_from_slice(b"tR");
    pkl.extend_from_slice(b"s.");
    let err = open_err("codecs-utf8.bin", pkl);
    assert!(err.to_string().contains("latin1"), "{err}");

    // Stack overflow (more than 1024 values).
    let mut stack = vec![0x80, 0x02];
    stack.extend(std::iter::repeat(b'N').take(1100));
    stack.push(b'.');
    let err = open_err("stack.bin", stack);
    assert!(err.to_string().contains("stack exceeds"), "{err}");

    // Deep nesting (more than 64 levels via TUPLE1).
    let mut deep = vec![0x80, 0x02, b'K', 0];
    for _ in 0..70 {
        deep.push(0x85);
    }
    deep.push(b'.');
    let err = open_err("deep.bin", deep);
    assert!(err.to_string().contains("nesting depth"), "{err}");

    // Top-level object that is not a mapping.
    let err = open_err("toplevel.bin", vec![0x80, 0x02, b'N', b'.']);
    assert!(
        err.to_string().contains("expected a state dict mapping"),
        "{err}"
    );

    // Duplicate state-dict keys.
    let mut dup = vec![0x80, 0x02, b'}', b'('];
    unicode(&mut dup, "a");
    dup.push(b'N');
    unicode(&mut dup, "a");
    dup.push(b'N');
    dup.extend_from_slice(b"u.");
    let err = open_err("dup-key.bin", dup);
    assert!(err.to_string().contains("duplicate mapping key"), "{err}");

    // Non-tensor extras are ignored with a warning.
    let mut extra = vec![0x80, 0x02, b'}'];
    unicode(&mut extra, "note");
    unicode(&mut extra, "hello");
    extra.extend_from_slice(b"s.");
    let p = archive_with_pickle(&dir, "extra.bin", extra);
    let model = TorchBinModel::open(&p).unwrap();
    assert_eq!(model.tensor_count(), 0);
    assert_eq!(model.warnings().len(), 1);
    assert!(
        model.warnings()[0].contains("note"),
        "{:?}",
        model.warnings()
    );

    // Text PERSID in a tensor rebuild is not a storage reference.
    let mut persid = vec![0x80, 0x02, b'}'];
    unicode(&mut persid, "a");
    global(&mut persid, "torch._utils", "_rebuild_tensor_v2");
    persid.push(b'(');
    persid.extend_from_slice(b"Pfoo\n");
    for _ in 0..5 {
        persid.push(b'N');
    }
    persid.extend_from_slice(b"tR.");
    let err = open_err("persid.bin", persid);
    assert!(matches!(err, FormatError::Pickle { .. }), "{err:?}");

    // Zero-size shape.
    let mut zero = TorchArchiveSpec::new("archive");
    zero.storages = vec![("0".into(), "FloatStorage".into(), f32_bytes(&[1.0]))];
    zero.tensors = vec![TorchTensorSpec::new("a", "0", "FloatStorage", &[0, 2])];
    let p = write_archive(&dir, "zero-shape.bin", &zero.build());
    let err = TorchBinModel::open(&p).unwrap_err();
    assert!(err.to_string().contains("zero-sized"), "{err}");

    // Negative stride.
    let mut neg = TorchArchiveSpec::new("archive");
    neg.storages = vec![(
        "0".into(),
        "FloatStorage".into(),
        f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
    )];
    neg.tensors = vec![TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2]).stride(&[-1, 2])];
    let p = write_archive(&dir, "neg-stride.bin", &neg.build());
    let err = TorchBinModel::open(&p).unwrap_err();
    assert!(err.to_string().contains("negative tensor stride"), "{err}");

    // Stride rank mismatch.
    let mut rank = TorchArchiveSpec::new("archive");
    rank.storages = vec![(
        "0".into(),
        "FloatStorage".into(),
        f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
    )];
    rank.tensors = vec![TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2]).stride(&[1])];
    let p = write_archive(&dir, "stride-rank.bin", &rank.build());
    let err = TorchBinModel::open(&p).unwrap_err();
    assert!(err.to_string().contains("stride rank"), "{err}");

    // Rank > 8.
    let mut high = TorchArchiveSpec::new("archive");
    high.storages = vec![("0".into(), "FloatStorage".into(), f32_bytes(&[1.0]))];
    high.tensors = vec![TorchTensorSpec::new(
        "a",
        "0",
        "FloatStorage",
        &[1, 1, 1, 1, 1, 1, 1, 1, 1],
    )];
    let p = write_archive(&dir, "rank9.bin", &high.build());
    let err = TorchBinModel::open(&p).unwrap_err();
    assert!(err.to_string().contains("rank 9"), "{err}");

    // Storage offset outside storage.
    let mut oob = TorchArchiveSpec::new("archive");
    oob.storages = vec![(
        "0".into(),
        "FloatStorage".into(),
        f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
    )];
    oob.tensors = vec![TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2]).offset(2)];
    let p = write_archive(&dir, "offset-oob.bin", &oob.build());
    let err = TorchBinModel::open(&p).unwrap_err();
    assert!(err.to_string().contains("storage"), "{err}");

    // Missing storage member.
    let mut missing = TorchArchiveSpec::new("archive");
    missing.storages = vec![(
        "0".into(),
        "FloatStorage".into(),
        f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
    )];
    missing.tensors = vec![TorchTensorSpec::new("a", "7", "FloatStorage", &[2, 2])];
    let p = write_archive(&dir, "missing-storage.bin", &missing.build());
    let err = TorchBinModel::open(&p).unwrap_err();
    assert!(
        err.to_string().contains("missing from the archive"),
        "{err}"
    );

    // Storage size mismatch: declared persistent-id numel is larger than member.
    let tensor_spec = TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2]);
    let wrong_numels = vec![("0".to_string(), 8u64)];
    let size_pkl = torch_pickle_bytes(&[tensor_spec], &wrong_numels, false);
    let mut size_spec = TorchArchiveSpec::new("archive");
    size_spec.storages = vec![(
        "0".into(),
        "FloatStorage".into(),
        f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
    )];
    size_spec.tensors = vec![TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2])];
    size_spec.pickle = Some(size_pkl);
    let p = write_archive(&dir, "storage-size.bin", &size_spec.build());
    let err = TorchBinModel::open(&p).unwrap_err();
    assert!(err.to_string().contains("needs 32 bytes"), "{err}");

    // Inconsistent storage type for a shared key.
    let mut inconsistent = TorchArchiveSpec::new("archive");
    inconsistent.storages = vec![(
        "0".into(),
        "FloatStorage".into(),
        f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
    )];
    inconsistent.tensors = vec![
        TorchTensorSpec::new("a", "0", "FloatStorage", &[2, 2]),
        TorchTensorSpec::new("b", "0", "HalfStorage", &[2, 2]),
    ];
    let p = write_archive(&dir, "inconsistent.bin", &inconsistent.build());
    let err = TorchBinModel::open(&p).unwrap_err();
    assert!(err.to_string().contains("inconsistent"), "{err}");

    // Invalid storage key characters.
    let mut bad_key = TorchArchiveSpec::new("archive");
    bad_key.storages = vec![(
        "0".into(),
        "FloatStorage".into(),
        f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
    )];
    bad_key.tensors = vec![TorchTensorSpec::new("a", "../0", "FloatStorage", &[2, 2])];
    let p = write_archive(&dir, "bad-key.bin", &bad_key.build());
    let err = TorchBinModel::open(&p).unwrap_err();
    assert!(
        err.to_string().contains("invalid persistent storage key"),
        "{err}"
    );
}

#[test]
fn hf_dir_torch_rejections_unsupported_dtype_prequant_and_gather_budget() {
    let base_dir = write_tiny_dense_hf_dir("torch-hf-reject-ref", "F32");
    let base_tensors =
        parse_safetensors_fixture(&fs::read(base_dir.join("model.safetensors")).unwrap());

    let make_dir = |tag: &str, tensors: &[StTensor], deflate: bool| -> std::path::PathBuf {
        let dir = temp_dir(tag);
        for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
            fs::copy(base_dir.join(f), dir.join(f)).unwrap();
        }
        write_torch_bin(&dir.join("pytorch_model.bin"), tensors, deflate);
        dir
    };

    // U8 (ByteStorage) tensor: inspect reports it, open_model rejects clearly.
    let mut u8_tensors = base_tensors.clone();
    for t in &mut u8_tensors {
        if t.name == "model.norm.weight" {
            t.dtype = "U8".into();
            t.data = vec![1u8; 16];
        }
    }
    let u8_dir = make_dir("torch-hf-u8", &u8_tensors, false);
    let rep = inspect(&u8_dir).unwrap();
    assert!(!rep.loadable);
    assert_eq!(rep.dtypes.get("U8"), Some(&1));
    assert_eq!(rep.dtypes.get("F32"), Some(&26));
    assert!(
        rep.hint.as_deref().unwrap_or("").contains("U8"),
        "{:?}",
        rep.hint
    );
    match open_model(&u8_dir).unwrap_err() {
        FormatError::UnsupportedDType { tensor, dtype } => {
            assert_eq!(tensor, "model.norm.weight");
            assert_eq!(dtype, "U8");
        }
        other => panic!("expected UnsupportedDType, got {other:?}"),
    }

    // Armor a tensor with a pre-quantized suffix.
    let mut pq_tensors = base_tensors.clone();
    for t in &mut pq_tensors {
        if t.name == "model.norm.weight" {
            t.name = "model.norm.qweight".into();
        }
    }
    let pq_dir = make_dir("torch-hf-pq", &pq_tensors, false);
    match open_model(&pq_dir).unwrap_err() {
        FormatError::PreQuantized { reason } => assert!(reason.contains("qweight"), "{reason}"),
        other => panic!("expected PreQuantized, got {other:?}"),
    }
    let rep = inspect(&pq_dir).unwrap();
    assert!(!rep.loadable);
    assert!(
        rep.hint.as_deref().unwrap_or("").contains("pre-quantized")
            || rep.hint.as_deref().unwrap_or("").contains("GPTQ"),
        "{:?}",
        rep.hint
    );

    // Non-contiguous view of a required tensor (stored transposed, stride [1, V])
    // materializes and counts against the direct-load budget.
    let vocab = 259usize;
    let e = 16usize;
    let embed = base_tensors
        .iter()
        .find(|t| t.name == "model.embed_tokens.weight")
        .unwrap()
        .clone();
    assert_eq!(embed.shape, vec![vocab as u64, e as u64]);
    let orig: Vec<f32> = embed
        .data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // Build transposed storage: storage[c*V + r] = orig[r*E + c].
    let mut transposed = vec![0f32; vocab * e];
    for r in 0..vocab {
        for c in 0..e {
            transposed[c * vocab + r] = orig[r * e + c];
        }
    }
    let mut gather_spec = TorchArchiveSpec::new("pytorch_model");
    let mut tensor_specs = Vec::new();
    for (i, t) in base_tensors.iter().enumerate() {
        let key = i.to_string();
        let class = storage_class_for_dtype(&t.dtype);
        if t.name == "model.embed_tokens.weight" {
            gather_spec
                .storages
                .push((key.clone(), class.to_string(), f32_bytes(&transposed)));
            tensor_specs.push(
                TorchTensorSpec::new(t.name.clone(), &key, class, &t.shape)
                    .stride(&[1, vocab as i64]),
            );
        } else {
            gather_spec
                .storages
                .push((key.clone(), class.to_string(), t.data.clone()));
            tensor_specs.push(TorchTensorSpec::new(t.name.clone(), &key, class, &t.shape));
        }
    }
    gather_spec.tensors = tensor_specs;
    let gather_dir = temp_dir("torch-hf-gather");
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::copy(base_dir.join(f), gather_dir.join(f)).unwrap();
    }
    fs::write(gather_dir.join("pytorch_model.bin"), gather_spec.build()).unwrap();
    let needed = (vocab * e * 4) as u64;
    let err = open_model_with(
        &gather_dir,
        &OpenOptions {
            max_materialize_bytes: needed - 1,
        },
    )
    .unwrap_err();
    match err {
        FormatError::MaterializationRequired { needed: n, budget } => {
            assert_eq!(n, needed);
            assert_eq!(budget, needed - 1);
        }
        other => panic!("expected MaterializationRequired, got {other:?}"),
    }
    let opened = open_model_with(
        &gather_dir,
        &OpenOptions {
            max_materialize_bytes: needed,
        },
    )
    .unwrap();
    assert_eq!(opened.materialized_bytes, needed);
    let ref_open = open_model(&base_dir).unwrap();
    let a = ref_open.gguf.tensor_bytes("token_embd.weight").unwrap();
    let b = opened.gguf.tensor_bytes("token_embd.weight").unwrap();
    assert_eq!(a, b);
    let rep = inspect(&gather_dir).unwrap();
    assert!(rep.loadable);
    assert!(
        rep.warnings.iter().any(|w| w.contains("materialized")),
        "{:?}",
        rep.warnings
    );
}
