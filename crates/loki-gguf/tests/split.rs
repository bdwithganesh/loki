//! Multi-shard (split) GGUF opening, validation and accessor parity.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use loki_gguf::quant_convert::encode_f32;
use loki_gguf::{f32_to_f16, GgmlType, GgufBuilder, GgufError, GgufFile, SplitShardName, Value};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "loki-gguf-split-{}-{}-{}",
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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| f32_to_f16(*v).to_le_bytes())
        .collect()
}

struct TensorDef {
    name: &'static str,
    dims: Vec<u64>,
    ty: GgmlType,
    bytes: Vec<u8>,
}

fn tensor_defs() -> Vec<TensorDef> {
    let a: Vec<f32> = (0..4).map(|i| i as f32 * 0.5).collect();
    let m: Vec<f32> = (0..6).map(|i| i as f32 - 2.0).collect();
    let h: Vec<f32> = vec![0.5, -1.0, 2.0, 3.0];
    let q_src: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.125).collect();
    let q4_src: Vec<f32> = (0..64).map(|i| ((i as f32) - 20.0) * 0.25).collect();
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
            bytes: f16_bytes(&h),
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

fn global_metadata() -> Vec<(String, Value)> {
    vec![
        (
            "general.architecture".to_string(),
            Value::String("llama".into()),
        ),
        (
            "general.name".to_string(),
            Value::String("split-test".into()),
        ),
        ("llama.block_count".to_string(), Value::U32(1)),
        ("llama.embedding_length".to_string(), Value::U32(4)),
    ]
}

fn split_meta(no: u64, count: u64, tensors_count: Option<u64>) -> Vec<(String, Value)> {
    let mut out = vec![
        ("split.no".to_string(), Value::U32(no as u32)),
        ("split.count".to_string(), Value::U32(count as u32)),
    ];
    if let Some(tc) = tensors_count {
        out.push(("split.tensors.count".to_string(), Value::U64(tc)));
    }
    out
}

fn shard_path(dir: &Path, prefix: &str, index: u32, total: u32) -> PathBuf {
    dir.join(SplitShardName::file_name_for(prefix, index, total))
}

/// Build a standard 3-shard fixture: shard 0 holds `a` and `m` plus global
/// metadata, shard 1 holds `h` and `q`, shard 2 holds `q4`.
fn build_split_fixture(dir: &Path, prefix: &str) -> (Vec<PathBuf>, PathBuf) {
    let defs = tensor_defs();
    let total = 3u32;
    let paths: Vec<PathBuf> = (0..total)
        .map(|i| shard_path(dir, prefix, i, total))
        .collect();
    let assignment: [&[usize]; 3] = [&[0, 1], &[2, 3], &[4]];
    for (i, path) in paths.iter().enumerate() {
        let mut b = GgufBuilder::new();
        if i == 0 {
            for (k, v) in global_metadata() {
                b.add_metadata(k, v);
            }
        } else {
            // Shard-specific keys outside shard 0 must not leak into the
            // merged global metadata.
            b.add_metadata(
                "general.abliterated_by".to_string(),
                Value::String("shard-only".into()),
            );
        }
        for (k, v) in split_meta(i as u64, total as u64, Some(defs.len() as u64)) {
            b.add_metadata(k, v);
        }
        for &t_idx in assignment[i] {
            let t = &defs[t_idx];
            b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        }
        fs::write(path, b.build().unwrap()).unwrap();
    }
    // Single-file equivalent (same metadata without split.* and all tensors).
    let mut single = GgufBuilder::new();
    for (k, v) in global_metadata() {
        single.add_metadata(k, v);
    }
    for t in &defs {
        single.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
    }
    let single_path = dir.join("single.gguf");
    fs::write(&single_path, single.build().unwrap()).unwrap();
    (paths, single_path)
}

fn assert_tensor_parity(
    split: &GgufFile,
    single: &GgufFile,
    shard_reads: &[Vec<u8>],
    shard_ids: &[usize],
) {
    assert_eq!(
        split.tensor_names().collect::<Vec<_>>(),
        single.tensor_names().collect::<Vec<_>>()
    );
    for (i, name) in split.tensor_names().enumerate() {
        let s = split.tensor(name).unwrap();
        let c = single.tensor(name).unwrap();
        assert_eq!(s.dims, c.dims, "{name}");
        assert_eq!(s.ty, c.ty, "{name}");
        assert_eq!(s.numel, c.numel, "{name}");
        assert_eq!(s.byte_len, c.byte_len, "{name}");
        assert_eq!(s.rows(), c.rows(), "{name}");
        assert_eq!(s.cols(), c.cols(), "{name}");
        let sb = split.tensor_bytes(name).unwrap();
        let cb = single.tensor_bytes(name).unwrap();
        assert_eq!(sb, cb, "{name}");
        assert_eq!(split.tensor_bytes_of(s).unwrap(), cb, "{name}");
        assert_eq!(
            split.tensor_f32(name).unwrap(),
            single.tensor_f32(name).unwrap()
        );
        if s.dims.len() >= 2 {
            for row in 0..s.rows() as usize {
                assert_eq!(
                    split.tensor_row_f32(name, row).unwrap(),
                    single.tensor_row_f32(name, row).unwrap(),
                    "{name} row {row}"
                );
            }
            let (si, sbytes, srows, scols) = split.matrix(name).unwrap();
            let (ci, cbytes, crows, ccols) = single.matrix(name).unwrap();
            assert_eq!(
                (si.dims.clone(), srows, scols),
                (ci.dims.clone(), crows, ccols)
            );
            assert_eq!(sbytes, cbytes, "{name}");
        } else {
            assert!(matches!(split.matrix(name), Err(GgufError::NotMatrix(_))));
        }
        // The backing range points into the expected shard file at the exact
        // tensor bytes, confirming per-shard offset semantics.
        let (shard, offset, len) = split.tensor_backing_range(name).unwrap();
        assert_eq!(shard, shard_ids[i], "{name}");
        assert_eq!(len, sb.len() as u64, "{name}");
        let file_bytes = &shard_reads[shard];
        assert_eq!(
            &file_bytes[offset as usize..(offset + len) as usize],
            sb,
            "{name}"
        );
    }
}

fn expected_shard_ids() -> Vec<usize> {
    vec![0, 0, 1, 1, 2]
}

#[test]
fn split_open_from_any_part_or_directory_matches_single_file() {
    let dir = TempDir::new("parity");
    let prefix = "tiny-model";
    let (paths, single_path) = build_split_fixture(dir.path(), prefix);
    let single = GgufFile::open(&single_path).unwrap();
    assert!(!single.is_sharded());
    assert!(single.shards().is_empty());
    assert_eq!(single.file_len(), fs::metadata(&single_path).unwrap().len());

    let shard_reads: Vec<Vec<u8>> = paths.iter().map(|p| fs::read(p).unwrap()).collect();
    let shard_sizes: Vec<u64> = shard_reads.iter().map(|b| b.len() as u64).collect();
    let total_bytes: u64 = shard_sizes.iter().sum();
    let probe = GgufFile::open(&paths[0]).unwrap();
    let shard0_data_offset = probe.shards()[0].data_offset;

    let mut opens: Vec<(GgufFile, String)> = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        opens.push((GgufFile::open(path).unwrap(), format!("part{i}")));
    }
    opens.push((GgufFile::open(dir.path()).unwrap(), "dir".to_string()));

    for (gguf, label) in &opens {
        assert!(gguf.is_sharded(), "{label}");
        assert!(!gguf.is_virtual(), "{label}");
        assert_eq!(gguf.shards().len(), 3, "{label}");
        assert_eq!(gguf.file_len(), total_bytes, "{label}");
        assert_eq!(gguf.version(), single.version(), "{label}");
        assert_eq!(gguf.alignment(), single.alignment(), "{label}");
        assert_eq!(gguf.data_offset(), shard0_data_offset, "{label}");
        assert_eq!(gguf.architecture(), Some("llama"), "{label}");
        assert_eq!(gguf.arch_u32("block_count"), Some(1), "{label}");
        assert_eq!(gguf.get_u32("split.count"), Some(3), "{label}");
        assert_eq!(gguf.get_u32("split.no"), Some(0), "{label}");
        assert_eq!(gguf.get_u64("split.tensors.count"), Some(5), "{label}");
        // Shard-specific keys from later shards do not pollute global metadata.
        assert!(gguf.get("general.abliterated_by").is_none(), "{label}");
        // Every non-split metadata entry matches the single-file fixture.
        for (k, v) in single.metadata() {
            assert_eq!(gguf.get(k), Some(v), "{label} metadata {k}");
        }
        for (i, shard) in gguf.shards().iter().enumerate() {
            assert_eq!(shard.split_no, i as u32, "{label}");
            assert_eq!(shard.path, paths[i], "{label}");
            assert_eq!(shard.file_len, shard_sizes[i], "{label}");
            assert_eq!(shard.tensor_count, [2, 2, 1][i], "{label}");
            let expected_bytes: u64 = gguf
                .tensors()
                .iter()
                .zip(expected_shard_ids())
                .filter(|(_, s)| *s == i)
                .map(|(t, _)| t.byte_len)
                .sum();
            assert_eq!(shard.tensor_bytes, expected_bytes, "{label}");
        }
        assert_eq!(gguf.tensors().len(), 5, "{label}");
        assert_tensor_parity(gguf, &single, &shard_reads, &expected_shard_ids());
        assert!(matches!(
            gguf.tensor_bytes("missing"),
            Err(GgufError::TensorNotFound(_))
        ));
    }
}

#[test]
fn header_only_shard0_matches_glm_layout() {
    let dir = TempDir::new("header-only");
    let prefix = "header-only";
    let defs = tensor_defs();
    let total = 3u32;
    let assignment: [&[usize]; 3] = [&[], &[0, 1, 2], &[3, 4]];
    for i in 0..total as usize {
        let mut b = GgufBuilder::new();
        if i == 0 {
            for (k, v) in global_metadata() {
                b.add_metadata(k, v);
            }
        }
        for (k, v) in split_meta(i as u64, total as u64, Some(defs.len() as u64)) {
            b.add_metadata(k, v);
        }
        for &t_idx in assignment[i] {
            let t = &defs[t_idx];
            b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        }
        fs::write(
            shard_path(dir.path(), prefix, i as u32, total),
            b.build().unwrap(),
        )
        .unwrap();
    }
    let mut single = GgufBuilder::new();
    for (k, v) in global_metadata() {
        single.add_metadata(k, v);
    }
    for t in &defs {
        single.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
    }
    let single = GgufFile::from_bytes(single.build().unwrap()).unwrap();

    for path in [
        shard_path(dir.path(), prefix, 0, total),
        shard_path(dir.path(), prefix, 1, total),
        dir.path().to_path_buf(),
    ] {
        let gguf = GgufFile::open(&path).unwrap();
        assert!(gguf.is_sharded());
        assert_eq!(gguf.shards().len(), 3);
        assert_eq!(gguf.shards()[0].tensor_count, 0);
        assert_eq!(gguf.shards()[0].tensor_bytes, 0);
        assert_eq!(gguf.shards()[1].tensor_count, 3);
        assert_eq!(gguf.shards()[2].tensor_count, 2);
        assert_eq!(gguf.tensors().len(), 5);
        let shard_reads: Vec<Vec<u8>> = (0..total)
            .map(|i| fs::read(shard_path(dir.path(), prefix, i, total)).unwrap())
            .collect();
        let shard_ids = [1, 1, 1, 2, 2];
        assert_tensor_parity(&gguf, &single, &shard_reads, &shard_ids);
    }
}

#[test]
fn missing_shard_errors_name_the_missing_file() {
    let dir = TempDir::new("missing");
    let prefix = "tiny-model";
    let (paths, _) = build_split_fixture(dir.path(), prefix);
    // Remove shard 1 (00002-of-00003); opening from shard 0, shard 2 or the
    // directory must fail clearly naming the missing shard.
    fs::remove_file(&paths[1]).unwrap();
    let missing_name = SplitShardName::file_name_for(prefix, 1, 3);
    for open_path in [&paths[0], &paths[2], dir.path()] {
        let err = GgufFile::open(open_path).unwrap_err();
        match &err {
            GgufError::SplitMissingShard { count, missing, .. } => {
                assert_eq!(*count, 3);
                assert!(missing.contains(&missing_name), "{missing}");
                assert!(missing.contains("shard 2/3"), "{missing}");
            }
            other => panic!("expected SplitMissingShard, got {other:?}"),
        }
        let msg = err.to_string();
        assert!(msg.contains(&missing_name), "{msg}");
        assert!(msg.contains("missing shard"), "{msg}");
    }
    // Remove every non-zero shard and open from part 0: all missing shards are
    // named.
    fs::remove_file(&paths[2]).unwrap();
    let err = GgufFile::open(&paths[0]).unwrap_err();
    match &err {
        GgufError::SplitMissingShard { missing, .. } => {
            assert!(missing.contains(&SplitShardName::file_name_for(prefix, 1, 3)));
            assert!(missing.contains(&SplitShardName::file_name_for(prefix, 2, 3)));
        }
        other => panic!("expected SplitMissingShard, got {other:?}"),
    }
    // A completely empty directory has no split shards.
    let empty = TempDir::new("empty");
    assert!(matches!(
        GgufFile::open(empty.path()),
        Err(GgufError::SplitDiscovery { .. })
    ));
}

#[test]
fn corrupt_split_metadata_is_rejected() {
    // Duplicate tensor name across shards.
    {
        let dir = TempDir::new("dup");
        let (paths, _) = build_split_fixture(dir.path(), "dup");
        let base_defs = tensor_defs();
        let t = &base_defs[0];
        let mut b = GgufBuilder::new();
        for (k, v) in split_meta(1, 3, Some(5)) {
            b.add_metadata(k, v);
        }
        b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        fs::write(&paths[1], b.build().unwrap()).unwrap();
        let err = GgufFile::open(&paths[0]).unwrap_err();
        match &err {
            GgufError::SplitMetadata(detail) => {
                assert!(detail.contains("duplicate tensor 'a'"), "{detail}");
            }
            other => panic!("expected SplitMetadata, got {other:?}"),
        }
    }
    // split.count mismatch on a later shard.
    {
        let dir = TempDir::new("count-mismatch");
        let (paths, _) = build_split_fixture(dir.path(), "count");
        let mut b = GgufBuilder::new();
        for (k, v) in split_meta(1, 4, Some(5)) {
            b.add_metadata(k, v);
        }
        let defs = tensor_defs();
        for t in &defs[2..4] {
            b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        }
        fs::write(&paths[1], b.build().unwrap()).unwrap();
        let err = GgufFile::open(&paths[0]).unwrap_err();
        match &err {
            GgufError::SplitMetadata(detail) => {
                assert!(detail.contains("declares split.count=4"), "{detail}");
            }
            other => panic!("expected SplitMetadata, got {other:?}"),
        }
    }
    // split.no mismatch on a later shard.
    {
        let dir = TempDir::new("no-mismatch");
        let (paths, _) = build_split_fixture(dir.path(), "no");
        let mut b = GgufBuilder::new();
        for (k, v) in split_meta(2, 3, Some(5)) {
            b.add_metadata(k, v);
        }
        let defs = tensor_defs();
        for t in &defs[2..4] {
            b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        }
        fs::write(&paths[1], b.build().unwrap()).unwrap();
        let err = GgufFile::open(&paths[0]).unwrap_err();
        match &err {
            GgufError::SplitMetadata(detail) => {
                assert!(detail.contains("has split.no=2"), "{detail}");
            }
            other => panic!("expected SplitMetadata, got {other:?}"),
        }
        // Opening the mislabeled shard directly is also rejected by filename
        // vs metadata validation.
        let err = GgufFile::open(&paths[1]).unwrap_err();
        match &err {
            GgufError::SplitMetadata(detail) => {
                assert!(detail.contains("split.no=2"), "{detail}");
            }
            other => panic!("expected SplitMetadata, got {other:?}"),
        }
    }
    // split.tensors.count mismatch with the actual total.
    {
        let dir = TempDir::new("tensor-count");
        let (paths, _) = build_split_fixture(dir.path(), "tc");
        let defs = tensor_defs();
        let assignment: [&[usize]; 3] = [&[0, 1], &[2, 3], &[4]];
        for (i, path) in paths.iter().enumerate() {
            let mut b = GgufBuilder::new();
            if i == 0 {
                for (k, v) in global_metadata() {
                    b.add_metadata(k, v);
                }
            }
            for (k, v) in split_meta(i as u64, 3, Some(99)) {
                b.add_metadata(k, v);
            }
            for &t_idx in assignment[i] {
                let t = &defs[t_idx];
                b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
            }
            fs::write(path, b.build().unwrap()).unwrap();
        }
        let err = GgufFile::open(&paths[0]).unwrap_err();
        match &err {
            GgufError::SplitTensorCount { expected, actual } => {
                assert_eq!((*expected, *actual), (99, 5));
            }
            other => panic!("expected SplitTensorCount, got {other:?}"),
        }
        assert!(err.to_string().contains("split.tensors.count=99"));
    }
    // Inconsistent split.tensors.count between shards.
    {
        let dir = TempDir::new("tensor-count-inconsistent");
        let (paths, _) = build_split_fixture(dir.path(), "tci");
        let defs = tensor_defs();
        let mut b = GgufBuilder::new();
        for (k, v) in split_meta(1, 3, Some(6)) {
            b.add_metadata(k, v);
        }
        for t in &defs[2..4] {
            b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        }
        fs::write(&paths[1], b.build().unwrap()).unwrap();
        let err = GgufFile::open(&paths[0]).unwrap_err();
        match &err {
            GgufError::SplitMetadata(detail) => {
                assert!(
                    detail.contains("inconsistent split.tensors.count"),
                    "{detail}"
                );
            }
            other => panic!("expected SplitMetadata, got {other:?}"),
        }
    }
    // Missing split.count on a shard whose filename declares 3 shards.
    {
        let dir = TempDir::new("missing-count");
        let (paths, _) = build_split_fixture(dir.path(), "mc");
        let mut b = GgufBuilder::new();
        for (k, v) in global_metadata() {
            b.add_metadata(k, v);
        }
        let defs = tensor_defs();
        for t in &defs[..2] {
            b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        }
        fs::write(&paths[0], b.build().unwrap()).unwrap();
        let err = GgufFile::open(&paths[0]).unwrap_err();
        match &err {
            GgufError::SplitMetadata(detail) => {
                assert!(
                    detail.contains("split.count metadata is missing"),
                    "{detail}"
                );
            }
            other => panic!("expected SplitMetadata, got {other:?}"),
        }
    }
    // Filename declares 3 shards but split.count=2.
    {
        let dir = TempDir::new("filename-count");
        let (paths, _) = build_split_fixture(dir.path(), "fc");
        let mut b = GgufBuilder::new();
        for (k, v) in global_metadata() {
            b.add_metadata(k, v);
        }
        for (k, v) in split_meta(0, 2, Some(5)) {
            b.add_metadata(k, v);
        }
        let defs = tensor_defs();
        for t in &defs[..2] {
            b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        }
        fs::write(&paths[0], b.build().unwrap()).unwrap();
        let err = GgufFile::open(&paths[0]).unwrap_err();
        match &err {
            GgufError::SplitMetadata(detail) => {
                assert!(detail.contains("declares 3 shards"), "{detail}");
                assert!(detail.contains("split.count=2"), "{detail}");
            }
            other => panic!("expected SplitMetadata, got {other:?}"),
        }
    }
    // split.count=0 and out-of-range split.no.
    {
        let dir = TempDir::new("bad-count");
        let path = dir.path().join("bad.gguf");
        let mut b = GgufBuilder::new();
        for (k, v) in global_metadata() {
            b.add_metadata(k, v);
        }
        for (k, v) in split_meta(0, 0, None) {
            b.add_metadata(k, v);
        }
        fs::write(&path, b.build().unwrap()).unwrap();
        assert!(matches!(
            GgufFile::open(&path),
            Err(GgufError::SplitMetadata(_))
        ));
        let path = dir.path().join("bad-no.gguf");
        let mut b = GgufBuilder::new();
        for (k, v) in global_metadata() {
            b.add_metadata(k, v);
        }
        for (k, v) in split_meta(2, 2, None) {
            b.add_metadata(k, v);
        }
        fs::write(&path, b.build().unwrap()).unwrap();
        assert!(matches!(
            GgufFile::open(&path),
            Err(GgufError::SplitMetadata(_))
        ));
        let path = dir.path().join("no-without-count.gguf");
        let mut b = GgufBuilder::new();
        for (k, v) in global_metadata() {
            b.add_metadata(k, v);
        }
        b.add_metadata("split.no".to_string(), Value::U32(1));
        fs::write(&path, b.build().unwrap()).unwrap();
        assert!(matches!(
            GgufFile::open(&path),
            Err(GgufError::SplitMetadata(_))
        ));
    }
    // Non-standard shard filename with split metadata cannot discover siblings.
    {
        let dir = TempDir::new("nonstandard");
        let (paths, _) = build_split_fixture(dir.path(), "ns");
        let renamed = dir.path().join("part-one.gguf");
        fs::rename(&paths[0], &renamed).unwrap();
        let err = GgufFile::open(&renamed).unwrap_err();
        match &err {
            GgufError::SplitDiscovery { detail, .. } => {
                assert!(detail.contains("naming convention"), "{detail}");
            }
            other => panic!("expected SplitDiscovery, got {other:?}"),
        }
    }
}

#[test]
fn truncated_and_extra_shards_are_rejected() {
    // Truncated tensor shard: data section cut short.
    {
        let dir = TempDir::new("truncated");
        let (paths, _) = build_split_fixture(dir.path(), "trunc");
        let original = fs::read(&paths[1]).unwrap();
        fs::write(&paths[1], &original[..original.len() - 10]).unwrap();
        let err = GgufFile::open(&paths[0]).unwrap_err();
        match &err {
            GgufError::SplitShard { path, .. } => {
                assert_eq!(path, &paths[1]);
                assert_eq!(
                    path.file_name().unwrap().to_str().unwrap(),
                    "trunc-00002-of-00003.gguf"
                );
            }
            other => panic!("expected SplitShard, got {other:?}"),
        }
        let msg = err.to_string();
        assert!(msg.contains("trunc-00002-of-00003.gguf"), "{msg}");
        assert!(msg.contains("tensor data"), "{msg}");
    }
    // Empty shard file.
    {
        let dir = TempDir::new("empty-shard");
        let (paths, _) = build_split_fixture(dir.path(), "es");
        fs::write(&paths[2], b"").unwrap();
        let err = GgufFile::open(&paths[0]).unwrap_err();
        match &err {
            GgufError::SplitShard { path, detail } => {
                assert_eq!(path, &paths[2]);
                assert!(detail.contains("empty"), "{detail}");
            }
            other => panic!("expected SplitShard, got {other:?}"),
        }
    }
    // Extra shard file beyond split.count in the same directory.
    {
        let dir = TempDir::new("extra");
        let (paths, _) = build_split_fixture(dir.path(), "extra");
        let extra = dir.path().join("extra-00004-of-00003.gguf");
        fs::copy(&paths[2], &extra).unwrap();
        for open_path in [&paths[0], dir.path()] {
            let err = GgufFile::open(open_path).unwrap_err();
            match &err {
                GgufError::SplitDiscovery { detail, .. } => {
                    assert!(detail.contains("extra split shard"), "{detail}");
                    assert!(detail.contains("00004-of-00003.gguf"), "{detail}");
                }
                other => panic!("expected SplitDiscovery, got {other:?}"),
            }
        }
        fs::remove_file(&extra).unwrap();
        // Conflicting shard set with the same prefix and a different total.
        let conflict = dir.path().join("extra-00001-of-00004.gguf");
        fs::copy(&paths[0], &conflict).unwrap();
        let err = GgufFile::open(&paths[0]).unwrap_err();
        match &err {
            GgufError::SplitDiscovery { detail, .. } => {
                assert!(detail.contains("conflicting split shard set"), "{detail}");
            }
            other => panic!("expected SplitDiscovery, got {other:?}"),
        }
        fs::remove_file(&conflict).unwrap();
        // Two complete split sets in one directory are ambiguous.
        let (other_paths, _) = build_split_fixture(dir.path(), "other");
        let err = GgufFile::open(dir.path()).unwrap_err();
        match &err {
            GgufError::SplitDiscovery { detail, .. } => {
                assert!(
                    detail.contains("multiple split GGUF shard sets"),
                    "{detail}"
                );
            }
            other => panic!("expected SplitDiscovery, got {other:?}"),
        }
        // Opening a specific shard still resolves its own prefix.
        assert!(GgufFile::open(&paths[0]).is_ok());
        assert!(GgufFile::open(&other_paths[0]).is_ok());
    }
}

#[test]
fn split_tensors_count_is_optional_when_absent_everywhere() {
    let dir = TempDir::new("no-tc");
    let prefix = "no-tc";
    let defs = tensor_defs();
    let total = 2u32;
    let assignment: [&[usize]; 2] = [&[0, 1, 2], &[3, 4]];
    for i in 0..total as usize {
        let mut b = GgufBuilder::new();
        if i == 0 {
            for (k, v) in global_metadata() {
                b.add_metadata(k, v);
            }
        }
        for (k, v) in split_meta(i as u64, total as u64, None) {
            b.add_metadata(k, v);
        }
        for &t_idx in assignment[i] {
            let t = &defs[t_idx];
            b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        }
        fs::write(
            shard_path(dir.path(), prefix, i as u32, total),
            b.build().unwrap(),
        )
        .unwrap();
    }
    let gguf = GgufFile::open(shard_path(dir.path(), prefix, 1, total)).unwrap();
    assert!(gguf.is_sharded());
    assert_eq!(gguf.shards().len(), 2);
    assert_eq!(gguf.tensors().len(), 5);
    assert!(gguf.get("split.tensors.count").is_none());
    assert_eq!(
        gguf.tensor_f32("m").unwrap(),
        vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    );
}

#[test]
fn split_gguf_can_be_requantized_into_single_file() {
    let dir = TempDir::new("quantize");
    let (paths, single_path) = build_split_fixture(dir.path(), "qsplit");
    let out = dir.path().join("requant.gguf");
    let report = loki_gguf::quantize_gguf(
        &paths[1],
        &out,
        &loki_gguf::QuantizeOptions::new(GgmlType::F32),
    )
    .unwrap();
    let shard_total: u64 = paths.iter().map(|p| fs::metadata(p).unwrap().len()).sum();
    assert_eq!(report.source_file_bytes, shard_total);
    let requant = GgufFile::open(&out).unwrap();
    assert!(!requant.is_sharded());
    assert!(requant.get("split.no").is_none());
    assert!(requant.get("split.count").is_none());
    assert!(requant.get("split.tensors.count").is_none());
    assert_eq!(requant.architecture(), Some("llama"));
    assert_eq!(requant.tensors().len(), 5);
    let single = GgufFile::open(&single_path).unwrap();
    for name in ["a", "m", "h", "q", "q4"] {
        assert_eq!(
            requant.tensor_f32(name).unwrap().len(),
            single.tensor_f32(name).unwrap().len(),
            "{name}"
        );
    }
}

static CWD_LOCK: Mutex<()> = Mutex::new(());

struct CwdGuard(PathBuf);

impl Drop for CwdGuard {
    fn drop(&mut self) {
        let _ = std::env::set_current_dir(&self.0);
    }
}

#[test]
fn bare_relative_shard_filename_opens_from_inside_directory() {
    let dir = TempDir::new("bare-relative");
    let prefix = "bare-model";
    let (paths, _) = build_split_fixture(dir.path(), prefix);
    let _lock = CWD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let original = std::env::current_dir().unwrap();
    let _cwd = CwdGuard(original);
    std::env::set_current_dir(dir.path()).unwrap();

    let part1 = SplitShardName::file_name_for(prefix, 0, 3);
    let part2 = SplitShardName::file_name_for(prefix, 1, 3);
    let part3 = SplitShardName::file_name_for(prefix, 2, 3);
    let single = GgufFile::open("single.gguf").unwrap();
    for name in [part1.as_str(), part2.as_str(), part3.as_str()] {
        let gguf = GgufFile::open(name).unwrap_or_else(|e| panic!("open({name}): {e}"));
        assert!(gguf.is_sharded(), "{name}");
        assert_eq!(gguf.shards().len(), 3, "{name}");
        assert_eq!(gguf.tensors().len(), 5, "{name}");
        let file_names: Vec<&str> = gguf
            .shards()
            .iter()
            .map(|s| s.path.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(
            file_names,
            vec![part1.as_str(), part2.as_str(), part3.as_str()]
        );
        assert_eq!(
            gguf.tensor_f32("m").unwrap(),
            single.tensor_f32("m").unwrap(),
            "{name}"
        );
        assert_eq!(
            gguf.tensor_bytes("q").unwrap(),
            single.tensor_bytes("q").unwrap(),
            "{name}"
        );
    }

    // Directory open with a bare relative directory name also works, and a
    // bare relative path reports bare missing shard names.
    let dir_gguf = GgufFile::open(".").unwrap();
    assert!(dir_gguf.is_sharded());
    assert_eq!(dir_gguf.shards().len(), 3);
    assert_eq!(fs::remove_file(&paths[1]).is_ok(), true);
    let err = GgufFile::open(&part1).unwrap_err();
    match &err {
        GgufError::SplitMissingShard { missing, .. } => {
            assert!(missing.contains(&part2), "{missing}");
            assert!(missing.contains("shard 2/3"), "{missing}");
            assert!(
                !missing.contains(&dir.path().display().to_string()),
                "{missing}"
            );
        }
        other => panic!("expected SplitMissingShard, got {other:?}"),
    }
}

#[test]
fn directory_discovery_ignores_single_file_companions_and_flags_split_companions() {
    let dir = TempDir::new("one-of-one");
    let prefix = "main-model";
    let (paths, single_path) = build_split_fixture(dir.path(), prefix);
    let companion = dir.path().join("solo-00001-of-00001.gguf");
    fs::copy(&single_path, &companion).unwrap();

    // A 1-of-1 companion is an ordinary single-file GGUF, not a shard set.
    let gguf = GgufFile::open(dir.path()).unwrap();
    assert!(gguf.is_sharded());
    assert_eq!(gguf.shards().len(), 3);
    assert_eq!(gguf.shards()[0].path, paths[0]);
    assert_eq!(gguf.tensors().len(), 5);
    let solo = GgufFile::open(&companion).unwrap();
    assert!(!solo.is_sharded());
    assert!(solo.shards().is_empty());
    assert_eq!(solo.tensors().len(), 5);
    let sets = loki_gguf::split_shard_sets_in_dir(dir.path()).unwrap();
    assert_eq!(sets.len(), 1);
    assert_eq!((sets[0].total, sets[0].present), (3, 3));
    assert_eq!(
        loki_gguf::discover_split_shards_in_dir(dir.path())
            .unwrap()
            .unwrap(),
        paths
    );

    // A directory with only a 1-of-1 name has no split shard set.
    let solo_dir = TempDir::new("solo-only");
    fs::copy(
        &single_path,
        solo_dir.path().join("solo-00001-of-00001.gguf"),
    )
    .unwrap();
    assert!(loki_gguf::discover_split_shards_in_dir(solo_dir.path())
        .unwrap()
        .is_none());
    assert!(matches!(
        GgufFile::open(solo_dir.path()),
        Err(GgufError::SplitDiscovery { .. })
    ));
    // Opening that single file directly still takes the contiguous path.
    let solo = GgufFile::open(solo_dir.path().join("solo-00001-of-00001.gguf")).unwrap();
    assert!(!solo.is_sharded());

    // A split-named companion (e.g. a sharded mmproj) is a second shard set:
    // directory open is ambiguous, while opening a shard of the main set works.
    let mm1 = dir.path().join("mmproj-f16-00001-of-00002.gguf");
    let mm2 = dir.path().join("mmproj-f16-00002-of-00002.gguf");
    fs::write(&mm1, b"companion").unwrap();
    fs::write(&mm2, b"companion").unwrap();
    let err = GgufFile::open(dir.path()).unwrap_err();
    match &err {
        GgufError::SplitDiscovery { detail, .. } => {
            assert!(
                detail.contains("multiple split GGUF shard sets"),
                "{detail}"
            );
            assert!(detail.contains("mmproj-f16"), "{detail}");
        }
        other => panic!("expected SplitDiscovery, got {other:?}"),
    }
    assert_eq!(GgufFile::open(&paths[0]).unwrap().shards().len(), 3);
    fs::remove_file(&mm1).unwrap();
    fs::remove_file(&mm2).unwrap();
    assert!(GgufFile::open(dir.path()).is_ok());
}

#[test]
fn case_variant_prefixes_form_one_shard_set() {
    let dir = TempDir::new("case-prefix");
    let defs = tensor_defs();
    let total = 2u32;
    let names = [
        "Model-Q4-00001-of-00002.gguf",
        "MODEL-Q4-00002-of-00002.gguf",
    ];
    for (i, name) in names.iter().enumerate() {
        let mut b = GgufBuilder::new();
        if i == 0 {
            for (k, v) in global_metadata() {
                b.add_metadata(k, v);
            }
        }
        for (k, v) in split_meta(i as u64, total as u64, Some(defs.len() as u64)) {
            b.add_metadata(k, v);
        }
        let targets: &[usize] = if i == 0 { &[0, 1, 2] } else { &[3, 4] };
        for &t_idx in targets {
            let t = &defs[t_idx];
            b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
        }
        fs::write(dir.path().join(name), b.build().unwrap()).unwrap();
    }
    let gguf = GgufFile::open(dir.path()).unwrap_or_else(|e| panic!("dir open: {e}"));
    assert!(gguf.is_sharded());
    assert_eq!(gguf.shards().len(), 2);
    assert_eq!(gguf.tensors().len(), 5);
    assert_eq!(
        gguf.shards().iter().map(|s| s.split_no).collect::<Vec<_>>(),
        vec![0, 1]
    );
    for name in names {
        let gguf =
            GgufFile::open(dir.path().join(name)).unwrap_or_else(|e| panic!("open {name}: {e}"));
        assert!(gguf.is_sharded(), "{name}");
        assert_eq!(gguf.shards().len(), 2, "{name}");
        assert_eq!(gguf.tensors().len(), 5, "{name}");
        assert_eq!(
            gguf.tensor_f32("m").unwrap(),
            vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
            "{name}"
        );
    }
}

#[test]
fn single_file_behavior_is_unchanged() {
    let dir = TempDir::new("single");
    let (_, single_path) = build_split_fixture(dir.path(), "x");
    let gguf = GgufFile::open(&single_path).unwrap();
    assert!(!gguf.is_sharded());
    assert!(!gguf.is_virtual());
    assert!(gguf.shards().is_empty());
    assert_eq!(gguf.file_len(), fs::metadata(&single_path).unwrap().len());
    assert_eq!(gguf.tensors().len(), 5);

    // split.count=1 is treated as an ordinary contiguous file.
    let one = dir.path().join("one.gguf");
    let mut b = GgufBuilder::new();
    for (k, v) in global_metadata() {
        b.add_metadata(k, v);
    }
    for (k, v) in split_meta(0, 1, Some(1)) {
        b.add_metadata(k, v);
    }
    let single_defs = tensor_defs();
    let t = &single_defs[0];
    b.add_tensor(t.name, &t.dims, t.ty, t.bytes.clone());
    fs::write(&one, b.build().unwrap()).unwrap();
    let gguf = GgufFile::open(&one).unwrap();
    assert!(!gguf.is_sharded());
    assert!(gguf.shards().is_empty());
    assert_eq!(gguf.file_len(), fs::metadata(&one).unwrap().len());
    assert_eq!(gguf.tensor_bytes("a").unwrap(), t.bytes.as_slice());

    // A single file named like a 1-of-1 split is still contiguous.
    let one_named = dir.path().join("named-00001-of-00001.gguf");
    fs::copy(&one, &one_named).unwrap();
    let gguf = GgufFile::open(&one_named).unwrap();
    assert!(!gguf.is_sharded());

    // Missing single file and empty file keep their existing errors.
    assert!(matches!(
        GgufFile::open(dir.path().join("missing.gguf")),
        Err(GgufError::Io(_))
    ));
    let empty = dir.path().join("empty.gguf");
    fs::write(&empty, b"").unwrap();
    assert!(matches!(
        GgufFile::open(&empty),
        Err(GgufError::UnexpectedEof("header"))
    ));
}

/// Whether some process still maps `path`: Windows refuses to shorten such a
/// file. Only a byte appended first is cut off, so the contents stay intact.
#[cfg(windows)]
fn is_file_mapped(path: &Path) -> bool {
    let len = fs::metadata(path).unwrap().len();
    let file = fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_len(len + 1).unwrap();
    file.set_len(len).is_err()
}

/// `detached` must agree with `original` on everything but the bytes of the
/// tensors that `keep` drops.
fn assert_detached(original: &GgufFile, detached: &GgufFile, keep: impl Fn(&str) -> bool) {
    assert_eq!(detached.metadata(), original.metadata());
    assert_eq!(detached.tensors().len(), original.tensors().len());
    for info in original.tensors() {
        let name = info.name.as_str();
        let range = original.tensor_backing_range(name);
        assert!(range.is_some(), "{name}");
        assert_eq!(detached.tensor_backing_range(name), range, "{name}");
        let file = range.unwrap().0;
        assert_eq!(detached.backing_path(file), original.backing_path(file));
        if keep(name) {
            assert_eq!(
                detached.tensor_bytes(name).unwrap(),
                original.tensor_bytes(name).unwrap(),
                "{name}"
            );
        } else {
            assert!(
                matches!(detached.tensor_bytes(name), Err(GgufError::TensorReleased(n)) if n == name),
                "{name}"
            );
        }
    }
}

#[test]
fn detached_single_file_keeps_copies_and_releases_the_mapping() {
    let dir = TempDir::new("detach-single");
    let (_, single) = build_split_fixture(dir.path(), "model");
    let original = GgufFile::open(&single).unwrap();
    let keep = |name: &str| name == "m" || name == "q";
    let detached = original.detached(|t| keep(&t.name)).unwrap();
    assert_detached(&original, &detached, keep);
    // The located range still addresses the tensor in the file.
    let (_, offset, len) = detached.tensor_backing_range("q4").unwrap();
    let file = fs::read(&single).unwrap();
    assert_eq!(
        &file[offset as usize..(offset + len) as usize],
        original.tensor_bytes("q4").unwrap()
    );
    #[cfg(windows)]
    {
        assert!(is_file_mapped(&single));
        drop(original);
        assert!(!is_file_mapped(&single));
    }
    assert_eq!(detached.tensor_bytes("m").unwrap().len(), 24);
}

#[test]
fn detached_shards_stay_mapped_unless_a_tensor_was_released() {
    let dir = TempDir::new("detach-shards");
    let (paths, _) = build_split_fixture(dir.path(), "model");
    let original = GgufFile::open(&paths[0]).unwrap();
    // `h` and `q` share the second shard; the other shards are kept whole.
    let keep = |name: &str| name != "q";
    let detached = original.detached(|t| keep(&t.name)).unwrap();
    assert_detached(&original, &detached, keep);
    // Detaching again only releases more.
    let none = detached.detached(|_| false).unwrap();
    assert_detached(&original, &none, |_| false);
    #[cfg(windows)]
    {
        drop(original);
        assert!(is_file_mapped(&paths[0]));
        assert!(!is_file_mapped(&paths[1]));
        assert!(is_file_mapped(&paths[2]));
        drop(detached);
        assert!(paths.iter().all(|path| !is_file_mapped(path)));
    }
}

#[test]
fn detached_shares_buffers_that_are_not_files() {
    let dir = TempDir::new("detach-owned");
    let (_, single) = build_split_fixture(dir.path(), "model");
    let original = GgufFile::from_bytes(fs::read(&single).unwrap()).unwrap();
    // Nothing can be read back from an owned buffer, so nothing is released.
    let detached = original.detached(|_| false).unwrap();
    assert_detached(&original, &detached, |_| true);
}
