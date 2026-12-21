//! Split (multi-shard) GGUF discovery, inspect, open and conversion tests,
//! plus env-gated real-model inspect checks (GLM-5.3-Flash / MiniMax-M3.1).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use loki_formats::{
    architecture_of, convert_to_gguf, detect_format, inspect, open_model, ConvertOptions,
    ConvertQuant, FormatError, ModelFormat,
};
use loki_gguf::quant_convert::encode_f32;
use loki_gguf::{f32_to_f16, GgmlType, GgufBuilder, GgufError, GgufFile, SplitShardName, Value};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "loki-formats-split-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct TensorDef {
    name: &'static str,
    dims: Vec<u64>,
    ty: GgmlType,
    bytes: Vec<u8>,
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn tensor_defs() -> Vec<TensorDef> {
    let a: Vec<f32> = (0..4).map(|i| i as f32 * 0.5).collect();
    let m: Vec<f32> = (0..6).map(|i| i as f32 - 2.0).collect();
    let h: Vec<f32> = vec![0.5, -1.0, 2.0, 3.0];
    let q_src: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.125).collect();
    let q4_src: Vec<f32> = (0..64).map(|i| ((i as f32) - 20.0) * 0.25).collect();
    let h_bytes: Vec<u8> = h
        .iter()
        .flat_map(|v| f32_to_f16(*v).to_le_bytes())
        .collect();
    vec![
        TensorDef {
            name: "a",
            dims: vec![4],
            ty: GgmlType::F32,
            bytes: f32_bytes(&a),
        },
        TensorDef {
            name: "m",
            dims: vec![3, 2],
            ty: GgmlType::F32,
            bytes: f32_bytes(&m),
        },
        TensorDef {
            name: "h",
            dims: vec![2, 2],
            ty: GgmlType::F16,
            bytes: h_bytes,
        },
        TensorDef {
            name: "q",
            dims: vec![32, 2],
            ty: GgmlType::Q8_0,
            bytes: encode_f32(&q_src, GgmlType::Q8_0).unwrap(),
        },
        TensorDef {
            name: "q4",
            dims: vec![32, 2],
            ty: GgmlType::Q4_0,
            bytes: encode_f32(&q4_src, GgmlType::Q4_0).unwrap(),
        },
    ]
}

fn global_metadata(arch: &str, with_tokenizer: bool) -> Vec<(String, Value)> {
    let mut md = vec![
        (
            "general.architecture".to_string(),
            Value::String(arch.into()),
        ),
        (
            "general.name".to_string(),
            Value::String("split-format-test".into()),
        ),
        (format!("{arch}.block_count"), Value::U32(1)),
        (format!("{arch}.embedding_length"), Value::U32(4)),
    ];
    if with_tokenizer {
        md.push((
            "tokenizer.ggml.model".to_string(),
            Value::String("gpt2".into()),
        ));
        md.push((
            "tokenizer.ggml.tokens".to_string(),
            Value::Array {
                ty: 8,
                values: vec![Value::String("a".into()), Value::String("b".into())],
            },
        ));
    }
    md
}

fn shard_path(dir: &Path, prefix: &str, index: u32, total: u32) -> PathBuf {
    dir.join(SplitShardName::file_name_for(prefix, index, total))
}

/// Build a 3-shard fixture (shard 0: metadata + `a`,`m`; shard 1: `h`,`q`;
/// shard 2: `q4`) and a single-file equivalent in `dir`.
fn build_fixture(
    dir: &Path,
    prefix: &str,
    arch: &str,
    with_tokenizer: bool,
) -> (Vec<PathBuf>, PathBuf) {
    let defs = tensor_defs();
    let total = 3u32;
    let assignment: [&[usize]; 3] = [&[0, 1], &[2, 3], &[4]];
    let paths: Vec<PathBuf> = (0..total)
        .map(|i| shard_path(dir, prefix, i, total))
        .collect();
    for (i, path) in paths.iter().enumerate() {
        let mut b = GgufBuilder::new();
        if i == 0 {
            for (k, v) in global_metadata(arch, with_tokenizer) {
                b.add_metadata(k, v);
            }
        } else {
            b.add_metadata(
                "general.abliterated_by".to_string(),
                Value::String("shard-only".into()),
            );
        }
        b.add_metadata("split.no".to_string(), Value::U32(i as u32));
        b.add_metadata("split.count".to_string(), Value::U32(total));
        b.add_metadata(
            "split.tensors.count".to_string(),
            Value::U64(defs.len() as u64),
        );
        for &t_idx in assignment[i] {
            let t = &defs[t_idx];
            b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        }
        fs::write(path, b.build().unwrap()).unwrap();
    }
    let mut single = GgufBuilder::new();
    for (k, v) in global_metadata(arch, with_tokenizer) {
        single.add_metadata(k, v);
    }
    for t in &defs {
        single.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
    }
    let single_path = dir.join("single.gguf");
    fs::write(&single_path, single.build().unwrap()).unwrap();
    (paths, single_path)
}

#[test]
fn split_gguf_detection_inspect_and_open() {
    let dir = TempDir::new("inspect");
    let prefix = "llama-split";
    let (paths, single_path) = build_fixture(dir.path(), prefix, "llama", true);
    let single = GgufFile::open(&single_path).unwrap();
    let single_inspect = inspect(&single_path).unwrap();
    // A 1-of-1 single-file name beside the split set is ignored by directory
    // discovery and opens directly as an ordinary contiguous GGUF.
    let solo_name = "solo-00001-of-00001.gguf";
    fs::copy(&single_path, dir.path().join(solo_name)).unwrap();
    let solo = inspect(&dir.path().join(solo_name)).unwrap();
    assert_eq!(solo.container, "gguf");
    assert_eq!(solo.shards.len(), 1);
    assert_eq!(solo.tensor_count, 5);

    // Detection from any shard and from the directory (which also contains
    // single.gguf and a 1-of-1 companion, neither of which must confuse the
    // split set).
    for (path, is_dir) in [
        (&paths[0], false),
        (&paths[1], false),
        (&paths[2], false),
        (&dir.path().to_path_buf(), true),
    ] {
        let d = detect_format(path).unwrap();
        assert_eq!(d.format, ModelFormat::Gguf, "{}", path.display());
        assert_eq!(d.is_dir, is_dir, "{}", path.display());
    }
    let d = detect_format(&paths[0]).unwrap();
    assert_eq!(d.entry, paths[0]);
    let d = detect_format(dir.path()).unwrap();
    assert_eq!(d.entry, dir.path());
    assert!(
        d.notes.iter().any(|n| n.contains("split GGUF shards")),
        "{:?}",
        d.notes
    );

    // inspect from every shard and from the directory reports merged totals,
    // shard list and loadability.
    for path in [&paths[0], &paths[1], &paths[2], &dir.path().to_path_buf()] {
        let report = inspect(path).unwrap();
        assert_eq!(report.format, "gguf");
        assert_eq!(report.container, "gguf-sharded");
        assert_eq!(report.architecture.as_deref(), Some("llama"));
        assert_eq!(report.name.as_deref(), Some("split-format-test"));
        assert_eq!(report.tensor_count, 5);
        assert_eq!(report.total_params, single_inspect.total_params);
        assert_eq!(report.total_tensor_bytes, single_inspect.total_tensor_bytes);
        assert_eq!(report.total_tensor_bytes, 4 * 4 + 6 * 4 + 8 + 68 + 36);
        assert_eq!(report.dtypes, single_inspect.dtypes);
        assert_eq!(report.dtypes.get("f32"), Some(&2));
        assert_eq!(report.dtypes.get("f16"), Some(&1));
        assert_eq!(report.dtypes.get("q8_0"), Some(&1));
        assert_eq!(report.dtypes.get("q4_0"), Some(&1));
        assert!(report.loadable, "{:?}", report.hint);
        assert!(report.hint.is_none());
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert_eq!(report.shards.len(), 3);
        let expected_tensors = [2usize, 2, 1];
        for (i, shard) in report.shards.iter().enumerate() {
            assert_eq!(
                shard.file,
                shard_path(dir.path(), prefix, i as u32, 3)
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
            );
            assert_eq!(shard.bytes, fs::metadata(&paths[i]).unwrap().len());
            assert_eq!(shard.tensors, expected_tensors[i]);
        }
        assert_eq!(
            report.shards.iter().map(|s| s.tensors).sum::<usize>(),
            report.tensor_count
        );
        assert_eq!(
            report.shards.iter().map(|s| s.tensor_bytes).sum::<u64>(),
            report.total_tensor_bytes
        );
        let json = serde_json::to_string(&report).unwrap();
        let back: loki_formats::ModelReport = serde_json::from_str(&json).unwrap();
        assert_eq!(back.container, "gguf-sharded");
        assert_eq!(back.shards.len(), 3);
    }

    // open_model works from any shard or the directory and exposes the same
    // merged tensors as the single-file equivalent.
    for path in [&paths[0], &paths[2], &dir.path().to_path_buf()] {
        let opened = open_model(path).unwrap();
        assert_eq!(opened.format, ModelFormat::Gguf);
        assert_eq!(opened.format_label(), "gguf");
        assert!(!opened.is_dir);
        assert_eq!(opened.materialized_bytes, 0);
        assert!(opened.gguf.is_sharded());
        assert_eq!(opened.gguf.shards().len(), 3);
        assert_eq!(opened.source_bytes, opened.gguf.file_len());
        assert_eq!(
            opened.source_bytes,
            paths
                .iter()
                .map(|p| fs::metadata(p).unwrap().len())
                .sum::<u64>()
        );
        assert_eq!(
            opened.gguf.tensor_names().collect::<Vec<_>>(),
            single.tensor_names().collect::<Vec<_>>()
        );
        for name in single.tensor_names() {
            assert_eq!(
                opened.gguf.tensor_bytes(name).unwrap(),
                single.tensor_bytes(name).unwrap(),
                "{name}"
            );
            assert_eq!(
                opened.gguf.tensor_f32(name).unwrap(),
                single.tensor_f32(name).unwrap(),
                "{name}"
            );
        }
        assert!(opened.gguf.get("general.abliterated_by").is_none());
        assert_eq!(opened.gguf.get_u64("split.tensors.count"), Some(5));
    }

    // architecture_of works for shard paths and split directories.
    assert_eq!(architecture_of(&paths[0]).as_deref(), Some("llama"));
    assert_eq!(architecture_of(&paths[2]).as_deref(), Some("llama"));
    assert_eq!(architecture_of(dir.path()).as_deref(), Some("llama"));
    assert_eq!(architecture_of(&single_path).as_deref(), Some("llama"));
}

#[test]
fn split_gguf_unsupported_arch_reports_hint() {
    let dir = TempDir::new("arch");
    // Synthetic architecture id with no engine adapter (MiniMax becomes
    // loadable in its own branch, so it is not a stable unsupported probe).
    let (paths, _) = build_fixture(
        dir.path(),
        "unsupported-like",
        "unsupported-test-arch",
        true,
    );
    let report = inspect(&paths[0]).unwrap();
    assert_eq!(
        report.architecture.as_deref(),
        Some("unsupported-test-arch")
    );
    assert_eq!(report.tensor_count, 5);
    assert_eq!(report.container, "gguf-sharded");
    assert_eq!(report.shards.len(), 3);
    assert!(!report.loadable);
    let hint = report.hint.as_deref().unwrap();
    assert!(hint.contains("unsupported-test-arch"), "{hint}");
    assert!(hint.contains("not supported"), "{hint}");
    // Opening is header/tensor-metadata-only; no adapter is required to inspect.
    let opened = open_model(&paths[1]).unwrap();
    assert_eq!(opened.gguf.architecture(), Some("unsupported-test-arch"));
    assert_eq!(opened.gguf.tensors().len(), 5);

    // `glm5-next` now has an engine adapter and inspects as loadable without a
    // hint; the synthetic fixture carries tokenizer metadata and supported types.
    let dir = TempDir::new("arch-glm");
    let (paths, _) = build_fixture(dir.path(), "glm-like", "glm5-next", true);
    let report = inspect(&paths[0]).unwrap();
    assert_eq!(report.architecture.as_deref(), Some("glm5-next"));
    assert_eq!(report.tensor_count, 5);
    assert_eq!(report.container, "gguf-sharded");
    assert!(report.loadable, "hint: {:?}", report.hint);
    assert!(report.hint.is_none(), "{:?}", report.hint);

    // `minimaxm31_sakura` also has a CPU adapter and inspects as loadable for
    // synthetic split fixtures carrying tokenizer metadata and supported types.
    let dir = TempDir::new("arch-minimax");
    let (paths, _) = build_fixture(dir.path(), "minimax-like", "minimaxm31_sakura", true);
    let report = inspect(&paths[0]).unwrap();
    assert_eq!(report.architecture.as_deref(), Some("minimaxm31_sakura"));
    assert_eq!(report.tensor_count, 5);
    assert_eq!(report.container, "gguf-sharded");
    assert!(report.loadable, "hint: {:?}", report.hint);
    assert!(report.hint.is_none(), "{:?}", report.hint);
}

#[test]
fn split_gguf_missing_shard_errors() {
    let dir = TempDir::new("missing");
    let prefix = "missing-split";
    let (paths, single_path) = build_fixture(dir.path(), prefix, "llama", true);
    let missing_name = SplitShardName::file_name_for(prefix, 1, 3);
    fs::remove_file(&paths[1]).unwrap();

    // Detection still recognizes the split set; inspect/open/convert fail with
    // a clear missing-shard error naming the absent file.
    assert_eq!(detect_format(dir.path()).unwrap().format, ModelFormat::Gguf);
    for path in [&paths[0], &paths[2], &dir.path().to_path_buf()] {
        let err = inspect(path).unwrap_err();
        match &err {
            FormatError::Gguf(GgufError::SplitMissingShard { count, missing, .. }) => {
                assert_eq!(*count, 3);
                assert!(missing.contains(&missing_name), "{missing}");
            }
            other => panic!("expected SplitMissingShard, got {other:?}"),
        }
        assert!(err.to_string().contains(&missing_name), "{err}");
        match open_model(path).unwrap_err() {
            FormatError::Gguf(GgufError::SplitMissingShard { .. }) => {}
            other => panic!("expected SplitMissingShard from open_model, got {other:?}"),
        }
        match architecture_of(path) {
            None => {}
            other => panic!("expected no architecture for incomplete split set, got {other:?}"),
        }
    }
    let out = dir.path().join("merged.gguf");
    let err = convert_to_gguf(&paths[0], &out, &ConvertOptions::default()).unwrap_err();
    assert!(matches!(
        err,
        FormatError::Gguf(GgufError::SplitMissingShard { .. })
    ));
    assert!(!out.exists());

    // The single-file fixture in the same directory still works unchanged.
    assert_eq!(
        detect_format(&single_path).unwrap().format,
        ModelFormat::Gguf
    );
    assert_eq!(inspect(&single_path).unwrap().container, "gguf");
    assert_eq!(inspect(&single_path).unwrap().shards.len(), 1);
}

#[test]
fn split_gguf_convert_copy_and_quant() {
    let dir = TempDir::new("convert");
    let prefix = "convert-split";
    let (paths, single_path) = build_fixture(dir.path(), prefix, "llama", true);
    let single = GgufFile::open(&single_path).unwrap();
    let shard_total: u64 = paths.iter().map(|p| fs::metadata(p).unwrap().len()).sum();

    let copy_opts = ConvertOptions {
        quant: ConvertQuant::Copy,
        force: false,
        max_materialize_bytes: loki_formats::DEFAULT_MAX_MATERIALIZE_BYTES,
    };
    let out_part = dir.path().join("merged-from-part.gguf");
    let report = convert_to_gguf(&paths[1], &out_part, &copy_opts).unwrap();
    assert_eq!(report.input_format, ModelFormat::Gguf);
    assert_eq!(report.tensor_count, 5);
    assert_eq!(report.copied_tensors, 5);
    assert_eq!(report.converted_tensors, 0);
    assert!(report.fallback.is_empty());
    assert_eq!(report.source_bytes, shard_total);
    assert_eq!(report.output_bytes, fs::metadata(&out_part).unwrap().len());
    assert_eq!(
        report.tensor_bytes,
        single.tensors().iter().map(|t| t.byte_len).sum::<u64>()
    );
    let merged = GgufFile::open(&out_part).unwrap();
    assert!(!merged.is_sharded());
    assert!(merged.shards().is_empty());
    assert_eq!(merged.metadata(), single.metadata());
    assert!(merged.get("split.no").is_none());
    assert!(merged.get("split.count").is_none());
    assert!(merged.get("split.tensors.count").is_none());
    assert_eq!(
        merged.tensor_names().collect::<Vec<_>>(),
        single.tensor_names().collect::<Vec<_>>()
    );
    for (a, b) in single.tensors().iter().zip(merged.tensors()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.dims, b.dims);
        assert_eq!(a.ty, b.ty);
        assert_eq!(
            single.tensor_bytes_of(a).unwrap(),
            merged.tensor_bytes_of(b).unwrap(),
            "{}",
            a.name
        );
    }

    // Converting from the directory produces byte-identical output.
    let out_dir = dir.path().join("merged-from-dir.gguf");
    let report_dir = convert_to_gguf(dir.path(), &out_dir, &copy_opts).unwrap();
    assert_eq!(report_dir.tensor_count, 5);
    assert_eq!(fs::read(&out_part).unwrap(), fs::read(&out_dir).unwrap());

    // Single-file GGUF inputs keep their existing "already a GGUF" rejection.
    let single_err =
        convert_to_gguf(&single_path, &dir.path().join("rejected.gguf"), &copy_opts).unwrap_err();
    match single_err {
        FormatError::UnsupportedFormat { detail, hint } => {
            assert!(detail.contains("already a GGUF"), "{detail}");
            assert!(hint.unwrap().contains("loki quantize"));
        }
        other => panic!("expected UnsupportedFormat, got {other:?}"),
    }

    // Quantizing during conversion: q4_0 aligned rows convert to q8_0, q8_0
    // aligned rows are byte-copied, and unaligned f32/f16 rows fall back to f32.
    let q8_spec = ConvertQuant::parse("q8_0").unwrap();
    let q8_opts = ConvertOptions {
        quant: q8_spec,
        force: true,
        max_materialize_bytes: loki_formats::DEFAULT_MAX_MATERIALIZE_BYTES,
    };
    let out_q8 = dir.path().join("merged-q8_0.gguf");
    let q8_report = convert_to_gguf(&paths[2], &out_q8, &q8_opts).unwrap();
    assert_eq!(q8_report.tensor_count, 5);
    assert_eq!(q8_report.converted_tensors, 2); // q4_0 -> q8_0 and h f16 -> f32
    assert_eq!(q8_report.copied_tensors, 3);
    let fallback_names: Vec<&str> = q8_report.fallback.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(fallback_names, vec!["a", "m", "h"]);
    let q8 = GgufFile::open(&out_q8).unwrap();
    assert_eq!(q8.tensor("a").unwrap().ty, GgmlType::F32);
    assert_eq!(q8.tensor("m").unwrap().ty, GgmlType::F32);
    assert_eq!(q8.tensor("h").unwrap().ty, GgmlType::F32);
    assert_eq!(q8.tensor("q").unwrap().ty, GgmlType::Q8_0);
    assert_eq!(q8.tensor("q4").unwrap().ty, GgmlType::Q8_0);
    assert_eq!(
        q8.tensor_bytes("q").unwrap(),
        merged.tensor_bytes("q").unwrap()
    );
    assert_eq!(q8.tensor("q4").unwrap().byte_len, 68);
    let original_q4 = merged.tensor_f32("q4").unwrap();
    let converted_q4 = q8.tensor_f32("q4").unwrap();
    assert_eq!(original_q4.len(), converted_q4.len());
    let max_err = original_q4
        .iter()
        .zip(&converted_q4)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 0.1, "q4_0 -> q8_0 dequantization error {max_err}");
}

fn env_path(keys: &[&str]) -> Option<PathBuf> {
    for key in keys {
        if let Ok(value) = std::env::var(key) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

/// Real GLM-5.3-Flash split GGUF inspect check, gated by
/// `LOKI_GLM_SPLIT_PART1` (or `LOKI_GLM_SPLIT_DIR`). Header-only: no weight load.
#[test]
fn real_glm_split_inspect_env_gated() {
    let Some(path) = env_path(&["LOKI_GLM_SPLIT_PART1", "LOKI_GLM_SPLIT_DIR"]) else {
        return;
    };
    let report = inspect(&path).unwrap_or_else(|e| panic!("inspect {}: {e}", path.display()));
    assert_eq!(report.format, "gguf");
    assert_eq!(report.container, "gguf-sharded");
    assert_eq!(report.architecture.as_deref(), Some("glm5-next"));
    assert_eq!(report.tensor_count, 1412, "GLM split tensor count");
    assert_eq!(report.shards.iter().map(|s| s.tensors).sum::<usize>(), 1412);
    assert_eq!(report.shards.len(), 4, "GLM split shard count");
    assert_eq!(report.shards[0].tensors, 0, "part 1 is header-only");
    assert_eq!(
        report.dtypes.values().sum::<usize>(),
        1412,
        "dtype histogram total"
    );
    assert!(report.total_tensor_bytes > 140_000_000_000);
    assert!(report.loadable, "glm5-next is a supported CPU architecture");
    assert!(report.hint.is_none(), "{:?}", report.hint);
    assert_eq!(report.total_tensor_bytes, 147_526_401_400);
    assert_eq!(
        report.shards.iter().map(|s| s.tensors).collect::<Vec<_>>(),
        vec![0, 496, 469, 447]
    );
    let dir = if path.is_dir() {
        path.clone()
    } else {
        path.parent().unwrap().to_path_buf()
    };
    for shard in &report.shards {
        let disk = fs::metadata(dir.join(&shard.file))
            .unwrap_or_else(|e| panic!("stat {}: {e}", shard.file))
            .len();
        assert_eq!(shard.bytes, disk, "{}", shard.file);
    }
    // Opening from any other shard yields the same merged report.
    if !path.is_dir() {
        let part1_name = path.file_name().unwrap().to_str().unwrap().to_string();
        if part1_name.contains("-00001-of-00004") {
            let part2 = dir.join(part1_name.replace("-00001-of-00004", "-00002-of-00004"));
            if part2.is_file() {
                let r2 = inspect(&part2).unwrap();
                assert_eq!(r2.tensor_count, 1412);
                assert_eq!(r2.architecture.as_deref(), Some("glm5-next"));
                assert_eq!(r2.shards.len(), 4);
                assert_eq!(r2.total_tensor_bytes, report.total_tensor_bytes);
                assert_eq!(r2.dtypes, report.dtypes);
            }
        }
    }
    // The shard directory itself opens to the same report.
    let dir_report = inspect(&dir).unwrap();
    assert_eq!(dir_report.tensor_count, 1412);
    assert_eq!(dir_report.shards.len(), 4);
    assert_eq!(dir_report.total_tensor_bytes, report.total_tensor_bytes);
}

/// Real MiniMax-M3.1-Flash split GGUF check, gated by
/// `LOKI_MINIMAX_SPLIT_DIR` or `LOKI_MINIMAX_SPLIT_PART1`. The shard prefix
/// and total are derived from the directory's split file names (no checkpoint
/// filename is hardcoded), so any quant/prefix directory works. While part 1
/// is still downloading (`.incomplete` in `.cache`), inspecting the directory
/// or any present part must fail with a clear missing-shard error naming part
/// 1 instead of silently using the incomplete cache file. Once part 1 is
/// complete the same check expects a full inspect across all shards.
#[test]
fn real_minimax_split_inspect_env_gated() {
    let Some(path) = env_path(&["LOKI_MINIMAX_SPLIT_DIR", "LOKI_MINIMAX_SPLIT_PART1"]) else {
        return;
    };
    let dir = if path.is_dir() {
        path.clone()
    } else {
        path.parent().unwrap().to_path_buf()
    };
    check_split_inspect_states(&dir);
}

/// Inspect a split shard directory (and every present shard file) derived
/// solely from its file names: complete sets must merge all shards; sets
/// missing part 1 must fail with `SplitMissingShard` naming the derived part 1
/// file (and never pick up `.incomplete` cache files).
fn check_split_inspect_states(dir: &Path) {
    // Collect the multi-shard set(s) using the same filename convention.
    let mut sets: std::collections::BTreeMap<(String, u32), Vec<(u32, String, PathBuf)>> =
        std::collections::BTreeMap::new();
    let entries = fs::read_dir(&dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.unwrap();
        let file_path = entry.path();
        if !file_path.is_file() {
            continue;
        }
        let Some(name) = file_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_string)
        else {
            continue;
        };
        let Some(parsed) = loki_gguf::parse_split_file_name(&name) else {
            continue;
        };
        if parsed.total <= 1 {
            continue;
        }
        sets.entry((parsed.prefix.to_lowercase(), parsed.total))
            .or_default()
            .push((parsed.index, name, file_path));
    }
    assert_eq!(
        sets.len(),
        1,
        "expected one split shard set in {}",
        dir.display()
    );
    let ((_, total), mut shards) = sets.into_iter().next().unwrap();
    shards.sort_by_key(|(idx, _, _)| *idx);
    let prefix = loki_gguf::parse_split_file_name(&shards[0].1)
        .unwrap()
        .prefix;
    let part1_name = loki_gguf::SplitShardName::file_name_for(&prefix, 0, total);
    let part1 = shards
        .iter()
        .find(|(idx, _, _)| *idx == 0)
        .map(|(_, _, p)| p.clone())
        .unwrap_or_else(|| dir.join(&part1_name));
    let part1_complete = part1.is_file();
    let targets: Vec<PathBuf> = std::iter::once(dir.to_path_buf())
        .chain(shards.iter().map(|(_, _, p)| p.clone()))
        .collect();
    if part1_complete {
        for target in &targets {
            let report =
                inspect(target).unwrap_or_else(|e| panic!("inspect {}: {e}", target.display()));
            assert_eq!(report.container, "gguf-sharded");
            assert_eq!(report.shards.len(), total as usize);
            assert_eq!(report.shards.len(), shards.len());
            assert!(report.tensor_count > 0);
            assert_eq!(
                report.shards.iter().map(|s| s.tensors).sum::<usize>(),
                report.tensor_count
            );
        }
    } else {
        for target in &targets {
            let err = inspect(target).unwrap_err();
            match &err {
                FormatError::Gguf(GgufError::SplitMissingShard { count, missing, .. }) => {
                    assert_eq!(*count, total);
                    assert!(missing.contains(&part1_name), "{missing}");
                }
                other => panic!(
                    "expected SplitMissingShard for {}, got {other:?}",
                    target.display()
                ),
            }
            let msg = err.to_string();
            assert!(msg.contains(&part1_name), "{msg}");
            assert!(!msg.contains(".incomplete"), "{msg}");
        }
    }
}

/// Exercise the derivations used by the env-gated real test in both states
/// (complete set and part 1 missing) with an arbitrary prefix/total, so the
/// missing-part branch stays covered even after a checkpoint finishes
/// downloading.
#[test]
fn split_inspect_state_checker_handles_complete_and_missing_part1() {
    let dir = TempDir::new("checker-complete");
    let prefix = "Other-Quant-Q4_K_M";
    let (paths, _) = build_fixture(dir.path(), prefix, "llama", true);
    check_split_inspect_states(dir.path());

    // Same derived prefix/total with part 1 absent and only parts 2..N present.
    let missing_dir = TempDir::new("checker-missing-part1");
    for path in &paths[1..] {
        fs::copy(path, missing_dir.path().join(path.file_name().unwrap())).unwrap();
    }
    check_split_inspect_states(missing_dir.path());
}
