//! Vision tower tests: synthetic MiniMax-M3 tower parity against the
//! Hugging Face transformers reference golden, preprocessing invariants,
//! validation negatives, and an env-gated real-`mmproj` projection parity test.
//!
//! Real-model test environment variables:
//!   LOKI_VISION_MMPROJ       path to a MiniMax-M3 `mmproj` GGUF
//!   LOKI_VISION_PARITY_JSON  reference JSON produced by
//!                            `scripts/vision_parity.py real --mmproj ... --out ...`
//!   LOKI_VISION_IMAGE        image file encoded by the tower
//!   LOKI_IMAGE_MAX_PIXELS    pixel limit of that image (default: by projector)
//!   LOKI_VISION_EMBEDDINGS   raw reference rows of that image: tokens and width
//!                            as `i32`, then `f32` values (little endian)

use std::path::{Path, PathBuf};
use std::sync::Arc;

use loki_engine::muse_glimmer::{MuseGlimmerConfig, MuseGlimmerRunner};
use loki_engine::vision::{VisionTower, IMAGE_PLACEHOLDER, MINIMAX_IMAGE_TOKEN};
use loki_formats::vision::{preprocess_image, RgbImage};
use loki_formats::{MmprojConfig, VisionError, VisionProjector};
use loki_gguf::{GgmlType, GgufBuilder, GgufFile, Value};
use serde_json::Value as JsonValue;

fn data_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join(name)
}

struct TinyCfg {
    hidden: usize,
    inter: usize,
    layers: usize,
    heads: usize,
    image_size: usize,
    patch: usize,
    merge: usize,
    text_hidden: usize,
    proj_hidden: usize,
    eps: f32,
    theta: f32,
}

const TINY: TinyCfg = TinyCfg {
    hidden: 24,
    inter: 32,
    layers: 2,
    heads: 2,
    image_size: 16,
    patch: 4,
    merge: 2,
    text_hidden: 12,
    proj_hidden: 10,
    eps: 1e-5,
    theta: 10_000.0,
};

fn fnv1a(name: &str) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for b in name.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(16_777_619);
    }
    h
}

fn gen_values(name: &str, dims: &[usize]) -> Vec<f32> {
    let total: usize = dims.iter().product();
    let cols: usize = dims[..dims.len() - 1].iter().product();
    let is_matrix = (dims.len() == 2 && name.ends_with(".weight"))
        || (dims.len() == 4 && name.starts_with("v.patch_embd.weight"));
    let is_norm = dims.len() == 1 && name.ends_with(".weight");
    let mut state = fnv1a(name);
    let mut out = Vec::with_capacity(total);
    let scale = if is_matrix {
        0.5 / (cols as f64).sqrt()
    } else {
        0.0
    };
    for _ in 0..total {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let raw = state as f64 / 2_147_483_648.0 - 1.0;
        let v = if is_norm {
            1.0 + 0.1 * raw
        } else if is_matrix {
            scale * raw
        } else {
            0.05 * raw
        };
        out.push(v as f32);
    }
    out
}

fn gen_pixels(name: &str, count: usize) -> Vec<f32> {
    let mut state = fnv1a(name);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push((state as f64 / 2_147_483_648.0 - 1.0) as f32);
    }
    out
}

fn minimax_layout(cfg: &TinyCfg) -> Vec<(String, Vec<usize>)> {
    let h = cfg.hidden;
    let inner = cfg.inter;
    let ps = cfg.patch;
    let proj = cfg.proj_hidden;
    let text = cfg.text_hidden;
    let merged = text * cfg.merge * cfg.merge;
    let mut out = vec![
        ("v.patch_embd.weight".into(), vec![ps, ps, 3, h]),
        ("v.patch_embd.weight.1".into(), vec![ps, ps, 3, h]),
        ("v.pre_ln.weight".into(), vec![h]),
        ("v.pre_ln.bias".into(), vec![h]),
    ];
    for layer in 0..cfg.layers {
        let b = format!("v.blk.{layer}.");
        for (name, dims) in [
            ("ln1.weight", vec![h]),
            ("ln1.bias", vec![h]),
            ("ln2.weight", vec![h]),
            ("ln2.bias", vec![h]),
            ("attn_q.weight", vec![h, h]),
            ("attn_q.bias", vec![h]),
            ("attn_k.weight", vec![h, h]),
            ("attn_k.bias", vec![h]),
            ("attn_v.weight", vec![h, h]),
            ("attn_v.bias", vec![h]),
            ("attn_out.weight", vec![h, h]),
            ("attn_out.bias", vec![h]),
            ("ffn_up.weight", vec![h, inner]),
            ("ffn_up.bias", vec![inner]),
            ("ffn_down.weight", vec![inner, h]),
            ("ffn_down.bias", vec![h]),
        ] {
            out.push((format!("{b}{name}"), dims));
        }
    }
    out.extend([
        ("mm.1.weight".into(), vec![h, proj]),
        ("mm.1.bias".into(), vec![proj]),
        ("mm.2.weight".into(), vec![proj, text]),
        ("mm.2.bias".into(), vec![text]),
        ("mm.merger.fc1.weight".into(), vec![merged, proj]),
        ("mm.merger.fc1.bias".into(), vec![proj]),
        ("mm.merger.fc2.weight".into(), vec![proj, text]),
        ("mm.merger.fc2.bias".into(), vec![text]),
    ]);
    out
}

fn tiny_mmproj_bytes(cfg: &TinyCfg, ty: GgmlType, omit: Option<&str>) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("clip".into()));
    b.add_metadata("general.type", Value::String("mmproj".into()));
    b.add_metadata("general.name", Value::String("tiny-minimax-vision".into()));
    b.add_metadata("clip.has_vision_encoder", Value::Bool(true));
    b.add_metadata("clip.projector_type", Value::String("minimax_m3".into()));
    b.add_metadata("clip.vision.image_size", Value::U64(cfg.image_size as u64));
    b.add_metadata("clip.vision.patch_size", Value::U64(cfg.patch as u64));
    b.add_metadata(
        "clip.vision.embedding_length",
        Value::U64(cfg.hidden as u64),
    );
    b.add_metadata(
        "clip.vision.feed_forward_length",
        Value::U64(cfg.inter as u64),
    );
    b.add_metadata("clip.vision.block_count", Value::U64(cfg.layers as u64));
    b.add_metadata(
        "clip.vision.attention.head_count",
        Value::U64(cfg.heads as u64),
    );
    b.add_metadata(
        "clip.vision.projection_dim",
        Value::U64(cfg.text_hidden as u64),
    );
    b.add_metadata(
        "clip.vision.spatial_merge_size",
        Value::U64(cfg.merge as u64),
    );
    b.add_metadata(
        "clip.vision.attention.layer_norm_epsilon",
        Value::F32(cfg.eps),
    );
    b.add_metadata("clip.vision.rope.freq_base", Value::F32(cfg.theta));
    b.add_metadata("clip.vision.image_min_pixels", Value::U64(64));
    b.add_metadata("clip.vision.image_max_pixels", Value::U64(200_704));
    for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
        b.add_metadata(
            key,
            Value::Array {
                ty: 6,
                values: vec![Value::F32(0.5); 3],
            },
        );
    }
    for (name, dims) in minimax_layout(cfg) {
        if omit == Some(name.as_str()) {
            continue;
        }
        let mut vals = gen_values(&name, &dims);
        if name.contains("attn_q.") || name.contains("attn_k.") {
            vals = rotary_rows_by_axis(&vals, cfg);
        }
        let dims_u64: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        b.add_f32_tensor(name, &dims_u64, ty, &vals).unwrap();
    }
    b.build().unwrap()
}

/// Reorder the rows of a query or key projection as MiniMax `mmproj` files have
/// them: from time, row, column for the first and then again for the second half
/// of the rotated pairs to both halves of one axis after the other.
fn rotary_rows_by_axis(values: &[f32], cfg: &TinyCfg) -> Vec<f32> {
    let cols = values.len() / cfg.hidden;
    let head_dim = cfg.hidden / cfg.heads;
    let freqs = head_dim / 3 / 2;
    let mut out = values.to_vec();
    for head in 0..cfg.heads {
        for axis in 0..3 {
            for half in 0..2 {
                for i in 0..freqs {
                    let from = head * head_dim + half * 3 * freqs + axis * freqs + i;
                    let to = head * head_dim + axis * 2 * freqs + half * freqs + i;
                    out[to * cols..(to + 1) * cols]
                        .copy_from_slice(&values[from * cols..(from + 1) * cols]);
                }
            }
        }
    }
    out
}

fn build_tiny_mmproj(cfg: &TinyCfg, ty: GgmlType, omit: Option<&str>) -> GgufFile {
    GgufFile::from_bytes(tiny_mmproj_bytes(cfg, ty, omit)).unwrap()
}

fn load_golden() -> JsonValue {
    let text = std::fs::read_to_string(data_path("vision_tiny_minimax_golden.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn json_f32_array(v: &JsonValue) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

#[test]
fn tiny_tower_matches_transformers_reference_projection() {
    let golden = load_golden();
    let grid = golden["grid"].as_array().unwrap();
    let grid = (
        grid[0].as_u64().unwrap() as usize,
        grid[1].as_u64().unwrap() as usize,
        grid[2].as_u64().unwrap() as usize,
    );
    let pixels = json_f32_array(&golden["pixels"]);
    let expected = json_f32_array(&golden["projected"]);
    assert_eq!(pixels, gen_pixels("input.pixels", pixels.len()));

    let gguf = build_tiny_mmproj(&TINY, GgmlType::F32, None);
    let (cfg, layout) = MmprojConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.projector_type, VisionProjector::MinimaxM3);
    assert_eq!(layout.text_hidden_size, TINY.text_hidden);
    assert_eq!(layout.projector_hidden_size, TINY.proj_hidden);
    let tower = VisionTower::from_parts(gguf, cfg, layout).unwrap();
    let rows = golden["rows"].as_u64().unwrap() as usize;
    assert_eq!(rows, grid.1 * grid.2 / (TINY.merge * TINY.merge));
    let max_ref = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
    let compare = |place: &str| {
        let actual = tower.encode_pixels(&pixels, grid).unwrap();
        let max_diff = largest_difference(&actual, &expected);
        assert!(
            max_diff <= 1e-4 * max_ref.max(1.0),
            "tiny tower, {place}: max diff {max_diff} (ref max {max_ref})"
        );
    };
    compare("processor");
    #[cfg(feature = "gpu")]
    if use_gpu(&tower) {
        compare("GPU");
        assert!(tower.is_on_gpu());
    }
}

fn largest_difference(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let off = |(a, e): (&f32, &f32)| {
        assert!(a.is_finite(), "not a number: {a}");
        (a - e).abs()
    };
    actual.iter().zip(expected).map(off).fold(0f32, f32::max)
}

/// A tiny `mmproj`, the same as in `scripts/vision_reference.py`.
fn tiny_reference_mmproj(projector: &str) -> GgufFile {
    GgufFile::from_bytes(tiny_reference_mmproj_bytes(projector, 12)).unwrap()
}

/// The same for a text model with embeddings of `text` values.
fn tiny_reference_mmproj_bytes(projector: &str, text: usize) -> Vec<u8> {
    let (hidden, inner, patch, proj, table) = (16, 24, 4, 10, 5);
    let (glm, mimo) = (projector == "glm5v", projector == "mimovl");
    let muse = projector == "muse-glimmer";
    let deepseek = projector == "deepseek_v41";
    let layers = [2, 3, 5][usize::from(mimo) + 2 * usize::from(muse)];
    let mut tensors: Vec<(String, Vec<usize>)> = Vec::new();
    let mut add = |name: String, dims: &[usize]| tensors.push((name, dims.to_vec()));
    add("v.patch_embd.weight".into(), &[patch, patch, 3, hidden]);
    if !deepseek {
        add("v.patch_embd.weight.1".into(), &[patch, patch, 3, hidden]);
    }
    if !mimo && !muse {
        add("v.patch_embd.bias".into(), &[hidden]);
    }
    let mut norms = vec!["v.post_ln".to_string()];
    let mut linears = Vec::new();
    for layer in 0..layers {
        let name = |part: &str| format!("v.blk.{layer}.{part}");
        norms.extend([name("ln1"), name("ln2")]);
        // MiMo has 4 heads of queries and 2 of keys and values, of 8 values.
        let queries = if mimo { 32 } else { hidden };
        if muse {
            for part in ["attn_q", "attn_k", "attn_v"] {
                linears.push((name(part), hidden, hidden));
            }
        } else {
            linears.push((name("attn_qkv"), hidden, if mimo { 64 } else { 3 * hidden }));
        }
        linears.push((name("attn_out"), queries, hidden));
        if deepseek {
            add(name("ffn_gate.weight"), &[hidden, inner]);
            add(name("ffn_up.weight"), &[hidden, inner]);
            add(name("ffn_down.weight"), &[inner, hidden]);
            continue;
        }
        linears.push((name("ffn_up"), hidden, inner));
        linears.push((name("ffn_down"), inner, hidden));
        if glm || mimo {
            linears.push((name("ffn_gate"), hidden, inner));
        }
        if glm {
            add(name("attn_q_norm.weight"), &[hidden / 2]);
            add(name("attn_k_norm.weight"), &[hidden / 2]);
        }
        if mimo && layer > 0 {
            add(name("attn_sinks"), &[4]);
        }
    }
    if glm {
        add("mm.patch_merger.weight".into(), &[2, 2, hidden, text]);
        add("mm.patch_merger.bias".into(), &[text]);
        add("mm.post_norm.weight".into(), &[text]);
        add("mm.post_norm.bias".into(), &[text]);
        add("mm.model.fc.weight".into(), &[text, text]);
        add("mm.up.weight".into(), &[text, proj]);
        add("mm.gate.weight".into(), &[text, proj]);
        add("mm.down.weight".into(), &[proj, text]);
    } else if mimo {
        add("mm.0.weight".into(), &[4 * hidden, proj]);
        add("mm.2.weight".into(), &[proj, text]);
        // The audio tower of the same file is not used.
        add("a.blk.0.ln1.weight".into(), &[hidden]);
    } else if muse {
        norms.push("v.pre_ln".into());
        add("v.position_embd.weight".into(), &[hidden, 3 * 3]);
        add("mm.0.weight".into(), &[4 * hidden, proj]);
        add("mm.1.weight".into(), &[proj, proj]);
        add("mm.2.weight".into(), &[proj, text]);
    } else if deepseek {
        linears.push(("mm.0".into(), 9 * hidden, proj));
        linears.push(("mm.2".into(), proj, text));
        for name in ["mm.image_start", "mm.image_newline", "mm.image_end"] {
            add(name.into(), &[text]);
        }
        add("mm.router_bias".into(), &[6, 4]);
    } else {
        add("v.position_embd.weight".into(), &[hidden, table * table]);
        linears.push(("mm.0".into(), 4 * hidden, proj));
        linears.push(("mm.2".into(), proj, text));
    }
    for norm in norms {
        add(format!("{norm}.weight"), &[hidden]);
        if !glm && !mimo && !deepseek {
            add(format!("{norm}.bias"), &[hidden]);
        }
    }
    for (name, cols, rows) in linears {
        add(format!("{name}.weight"), &[cols, rows]);
        add(format!("{name}.bias"), &[rows]);
    }

    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("clip".into()));
    b.add_metadata("general.type", Value::String("mmproj".into()));
    let key = if mimo || muse {
        "clip.vision.projector_type"
    } else {
        "clip.projector_type"
    };
    b.add_metadata(key, Value::String(projector.into()));
    for (key, value) in [
        ("image_size", table * patch),
        ("patch_size", patch),
        ("embedding_length", hidden),
        ("feed_forward_length", inner),
        ("block_count", layers),
        ("attention.head_count", if mimo { 4 } else { 2 }),
        ("projection_dim", text),
        ("spatial_merge_size", if deepseek { 3 } else { 2 }),
        ("temporal_patch_size", if deepseek { 1 } else { 2 }),
    ] {
        b.add_metadata(&format!("clip.vision.{key}"), Value::U64(value as u64));
    }
    b.add_metadata("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-5));
    if glm {
        b.add_metadata("clip.vision.swiglu_clamp", Value::F32(0.25));
    }
    if mimo {
        b.add_metadata("clip.has_audio_encoder", Value::Bool(true));
        b.add_metadata("clip.vision.attention.head_count_kv", Value::U64(2));
        b.add_metadata("clip.vision.window_size", Value::U64(5));
        let modes = [-1, 0, 1].map(Value::I32).to_vec();
        b.add_metadata(
            "clip.vision.wa_pattern_mode",
            Value::Array {
                ty: 5,
                values: modes,
            },
        );
    }
    for (name, dims) in tensors {
        let values = gen_values(&name, &dims);
        let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        b.add_f32_tensor(name, &dims, GgmlType::F32, &values)
            .unwrap();
    }
    b.build().unwrap()
}

#[test]
fn tiny_towers_match_the_float64_reference() {
    let text = std::fs::read_to_string(data_path("vision_tiny_reference.json")).unwrap();
    let golden: JsonValue = serde_json::from_str(&text).unwrap();
    let pixels = gen_pixels("pixels", 4 * 6 * 3 * 2 * 4 * 4);
    for projector in [
        "qwen3vl_merger",
        "glm5v",
        "mimovl",
        "muse-glimmer",
        "deepseek_v41",
    ] {
        let gguf = tiny_reference_mmproj(projector);
        let (cfg, layout) = MmprojConfig::from_gguf(&gguf).unwrap();
        let tower = VisionTower::from_parts(gguf, cfg, layout).unwrap();
        // DeepSeek takes grids that its 3x3 squares do not fill.
        let (pixels, grid) = match projector {
            "deepseek_v41" => (&pixels[..4 * 5 * 3 * 4 * 4], (1, 4, 5)),
            _ => (&pixels[..], (1, 4, 6)),
        };
        #[cfg(feature = "gpu")]
        let patches = grid.1 * grid.2;
        assert_eq!(tower.router_bias().is_empty(), projector != "deepseek_v41");
        let expected = json_f32_array(&golden[projector]);
        let largest = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
        let compare = |place: &str| {
            let rows = tower.encode_pixels(pixels, grid).unwrap();
            assert_eq!(rows.len(), expected.len());
            for (i, (got, want)) in rows.iter().zip(&expected).enumerate() {
                let off = (got - want).abs();
                assert!(
                    off <= 2e-5 * largest,
                    "{projector} {place} {i}: {got} {want}"
                );
            }
        };
        compare("processor");
        #[cfg(feature = "gpu")]
        {
            // More patches than the kernels take at a time.
            let grid = match projector {
                "deepseek_v41" => (1, 19, 25),
                _ => (1, 20, 26),
            };
            let large = gen_pixels("large", grid.1 * grid.2 * pixels.len() / patches);
            let expected = tower.encode_pixels(&large, grid).unwrap();
            if use_gpu(&tower) {
                compare("GPU");
                let rows = tower.encode_pixels(&large, grid).unwrap();
                assert!(tower.is_on_gpu(), "{projector}");
                let largest = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
                let off = largest_difference(&rows, &expected) / largest;
                assert!(off <= 5e-5, "{projector}: {off}");
            }
        }
    }
}

#[test]
fn damaged_towers_are_errors() {
    let pixels = gen_pixels("pixels", 4 * 6 * 3 * 2 * 4 * 4);
    let projectors = ["qwen3vl_merger", "glm5v", "mimovl", "muse-glimmer"];
    for (seed, projector) in projectors.into_iter().enumerate() {
        let file = tiny_reference_mmproj(projector);
        let see = |bytes| {
            let gguf = GgufFile::from_bytes(bytes).map_err(|e| e.to_string())?;
            let (cfg, layout) = MmprojConfig::from_gguf(&gguf).map_err(|e| e.to_string())?;
            let tower = VisionTower::from_parts(gguf, cfg, layout).map_err(|e| e.to_string())?;
            tower
                .encode_pixels(&pixels, (1, 4, 6))
                .map_err(|e| e.to_string())
        };
        let works = loki_engine::damage::endure(&file, seed as u64, 400, see);
        println!("{projector}: {works} of 400 still see");
    }
}

/// `LOKI_VISION_MMPROJ`, with `LOKI_VISION_GRID` patches (default: 48x64).
#[cfg(feature = "gpu")]
#[test]
fn a_real_tower_computes_the_same_on_the_gpu() {
    let Ok(mmproj) = std::env::var("LOKI_VISION_MMPROJ") else {
        eprintln!("skipping a_real_tower_computes_the_same_on_the_gpu: LOKI_VISION_MMPROJ unset");
        return;
    };
    let grid = std::env::var("LOKI_VISION_GRID").unwrap_or("48x64".into());
    let (rows, cols) = grid.split_once('x').unwrap();
    let grid: (usize, usize, usize) = (1, rows.parse().unwrap(), cols.parse().unwrap());
    let tower = VisionTower::open(Path::new(&mmproj)).unwrap();
    // Smooth like a photo, with a few edges.
    let size = tower.config().patch_dim().unwrap();
    let pixels: Vec<f32> = (0..grid.1 * grid.2 * size)
        .map(|i| ((i / size) as f32 * 0.37).sin() + if i % size < size / 3 { 0.4 } else { -0.2 })
        .collect();
    let time = |what: &str| {
        let started = std::time::Instant::now();
        let rows = tower.encode_pixels(&pixels, grid).unwrap();
        println!("{what}: {:.3} s", started.elapsed().as_secs_f32());
        rows
    };
    time("processor, first");
    let expected = time("processor");
    if !use_gpu(&tower) {
        return;
    }
    time("GPU, first");
    let actual = time("GPU");
    time("GPU, again");
    assert!(tower.is_on_gpu());
    let width = tower.layout().text_hidden_size;
    let (worst, mean) = cosines(&actual, &expected, width);
    println!("cosine: worst {worst:.7}, mean {mean:.7}");
    assert!(worst > 0.999, "{worst}");
}

/// The worst and the mean cosine between the rows of two matrices.
fn cosines(a: &[f32], b: &[f32], width: usize) -> (f32, f32) {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    let cosines: Vec<f32> = a
        .chunks_exact(width)
        .zip(b.chunks_exact(width))
        .map(|(a, b)| dot(a, b) / (dot(a, a) * dot(b, b)).sqrt())
        .collect();
    let mean = cosines.iter().sum::<f32>() / cosines.len() as f32;
    (cosines.iter().copied().fold(1.0, f32::min), mean)
}

/// Let the blocks compute on the GPU, if there is one.
#[cfg(feature = "gpu")]
fn use_gpu(tower: &VisionTower) -> bool {
    if loki_engine::gpu_headless::open().is_none() {
        eprintln!("without a GPU adapter, only the processor is tested");
        return false;
    }
    tower.use_gpu();
    true
}

#[test]
fn tiny_tower_f16_weights_stay_close() {
    let golden = load_golden();
    let grid = golden["grid"].as_array().unwrap();
    let grid = (
        grid[0].as_u64().unwrap() as usize,
        grid[1].as_u64().unwrap() as usize,
        grid[2].as_u64().unwrap() as usize,
    );
    let pixels = json_f32_array(&golden["pixels"]);
    let expected = json_f32_array(&golden["projected"]);
    let gguf = build_tiny_mmproj(&TINY, GgmlType::F16, None);
    let (cfg, layout) = MmprojConfig::from_gguf(&gguf).unwrap();
    let tower = VisionTower::from_parts(gguf, cfg, layout).unwrap();
    let compare = |place: &str| {
        let actual = tower.encode_pixels(&pixels, grid).unwrap();
        let max_diff = largest_difference(&actual, &expected);
        assert!(
            max_diff < 5e-3,
            "f16 tiny tower, {place}: max diff {max_diff}"
        );
    };
    compare("processor");
    #[cfg(feature = "gpu")]
    if use_gpu(&tower) {
        compare("GPU");
        assert!(tower.is_on_gpu());
    }
}

#[test]
fn mmproj_validation_rejects_unsupported_and_malformed() {
    // Unsupported projector family.
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("clip".into()));
    b.add_metadata("general.type", Value::String("mmproj".into()));
    b.add_metadata("clip.projector_type", Value::String("other_tower".into()));
    b.add_metadata("clip.vision.image_size", Value::U64(768));
    b.add_metadata("clip.vision.patch_size", Value::U64(16));
    b.add_metadata("clip.vision.embedding_length", Value::U64(1152));
    b.add_metadata("clip.vision.feed_forward_length", Value::U64(4304));
    b.add_metadata("clip.vision.block_count", Value::U64(27));
    b.add_metadata("clip.vision.attention.head_count", Value::U64(16));
    b.add_metadata("clip.vision.projection_dim", Value::U64(2048));
    b.add_metadata("clip.vision.spatial_merge_size", Value::U64(2));
    let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
    let cfg = MmprojConfig::parse_metadata(&gguf).unwrap();
    let err = cfg.validate_tensors(&gguf).unwrap_err();
    assert!(matches!(err, VisionError::UnsupportedProjector(_)), "{err}");

    // Missing tensor.
    let gguf = build_tiny_mmproj(&TINY, GgmlType::F32, Some("mm.merger.fc2.bias"));
    let err = MmprojConfig::from_gguf(&gguf).unwrap_err();
    assert!(
        matches!(&err, VisionError::MissingTensor(n) if n == "mm.merger.fc2.bias"),
        "{err}"
    );

    // Shape mismatch.
    let mut b = GgufBuilder::new();
    for key in ["general.architecture", "general.type"] {
        let v = if key == "general.architecture" {
            "clip"
        } else {
            "mmproj"
        };
        b.add_metadata(key, Value::String(v.into()));
    }
    for (name, dims) in minimax_layout(&TINY) {
        let mut dims = dims.clone();
        if name == "mm.2.bias" {
            dims[0] += 1;
        }
        let vals = gen_values(&name, &dims);
        let dims_u64: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        b.add_f32_tensor(name, &dims_u64, GgmlType::F32, &vals)
            .unwrap();
    }
    for (key, val) in [
        ("clip.projector_type", Value::String("minimax_m3".into())),
        ("clip.vision.image_size", Value::U64(TINY.image_size as u64)),
        ("clip.vision.patch_size", Value::U64(TINY.patch as u64)),
        (
            "clip.vision.embedding_length",
            Value::U64(TINY.hidden as u64),
        ),
        (
            "clip.vision.feed_forward_length",
            Value::U64(TINY.inter as u64),
        ),
        ("clip.vision.block_count", Value::U64(TINY.layers as u64)),
        (
            "clip.vision.attention.head_count",
            Value::U64(TINY.heads as u64),
        ),
        (
            "clip.vision.projection_dim",
            Value::U64(TINY.text_hidden as u64),
        ),
        (
            "clip.vision.spatial_merge_size",
            Value::U64(TINY.merge as u64),
        ),
    ] {
        b.add_metadata(key, val);
    }
    let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
    let cfg = MmprojConfig::parse_metadata(&gguf).unwrap();
    let err = cfg.validate_tensors(&gguf).unwrap_err();
    assert!(matches!(err, VisionError::TensorShape { .. }), "{err}");

    // Unsupported tensor type (I8 bias is rejected; only F32/F16/BF16 biases).
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("clip".into()));
    b.add_metadata("general.type", Value::String("mmproj".into()));
    b.add_metadata("clip.projector_type", Value::String("minimax_m3".into()));
    b.add_metadata("clip.vision.image_size", Value::U64(TINY.image_size as u64));
    b.add_metadata("clip.vision.patch_size", Value::U64(TINY.patch as u64));
    b.add_metadata(
        "clip.vision.embedding_length",
        Value::U64(TINY.hidden as u64),
    );
    b.add_metadata(
        "clip.vision.feed_forward_length",
        Value::U64(TINY.inter as u64),
    );
    b.add_metadata("clip.vision.block_count", Value::U64(TINY.layers as u64));
    b.add_metadata(
        "clip.vision.attention.head_count",
        Value::U64(TINY.heads as u64),
    );
    b.add_metadata(
        "clip.vision.projection_dim",
        Value::U64(TINY.text_hidden as u64),
    );
    b.add_metadata(
        "clip.vision.spatial_merge_size",
        Value::U64(TINY.merge as u64),
    );
    for (name, dims) in minimax_layout(&TINY) {
        let dims_u64: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        if name == "mm.2.bias" {
            b.add_tensor(name, &dims_u64, GgmlType::I8, vec![0u8; dims[0]]);
        } else {
            let vals = gen_values(&name, &dims);
            b.add_f32_tensor(name, &dims_u64, GgmlType::F32, &vals)
                .unwrap();
        }
    }
    let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
    let cfg = MmprojConfig::parse_metadata(&gguf).unwrap();
    let err = cfg.validate_tensors(&gguf).unwrap_err();
    assert!(
        matches!(err, VisionError::UnsupportedTensorType { .. }),
        "{err}"
    );
}

#[test]
fn preprocessing_handles_synthetic_image_within_caps() {
    let gguf = build_tiny_mmproj(&TINY, GgmlType::F32, None);
    let (cfg, _) = MmprojConfig::from_gguf(&gguf).unwrap();
    // 8x8 RGB image at patch 4 / merge 2 is already factor-aligned and within
    // min/max pixels after smart resize (min 3136 pixels would upscale!) -
    // use an image large enough to stay within the pixel window.
    let side = 56usize;
    let mut data = vec![0u8; side * side * 3];
    for y in 0..side {
        for x in 0..side {
            let i = (y * side + x) * 3;
            data[i] = (x * 4) as u8;
            data[i + 1] = (y * 4) as u8;
            data[i + 2] = 200;
        }
    }
    let img = RgbImage {
        width: side,
        height: side,
        data,
    };
    let prepared = preprocess_image(&img, &cfg).unwrap();
    assert_eq!(prepared.grid_thw, (1, 14, 14));
    assert_eq!(prepared.merged_tokens, 49);
    // 196 patches * 3 * 2 * 4 * 4 features.
    assert_eq!(prepared.pixels.len(), 196 * 96);
    assert!(prepared.pixels.iter().all(|v| v.is_finite()));
    // Placeholder helper contract.
    assert_eq!(IMAGE_PLACEHOLDER.chars().count(), 1);
    assert!(MINIMAX_IMAGE_TOKEN.ends_with("[>["));
}

#[test]
fn real_mmproj_tower_matches_reference_env_gated() {
    let Ok(mmproj) = std::env::var("LOKI_VISION_MMPROJ") else {
        eprintln!("skipping real vision mmproj parity: LOKI_VISION_MMPROJ not set");
        return;
    };
    let ref_path = std::env::var("LOKI_VISION_PARITY_JSON")
        .expect("set LOKI_VISION_PARITY_JSON to the reference JSON from scripts/vision_parity.py");
    let tower = VisionTower::open(Path::new(&mmproj)).expect("open real mmproj");
    let golden: JsonValue =
        serde_json::from_str(&std::fs::read_to_string(&ref_path).expect("read reference")).unwrap();
    let grid = golden["grid"].as_array().unwrap();
    let grid = (
        grid[0].as_u64().unwrap() as usize,
        grid[1].as_u64().unwrap() as usize,
        grid[2].as_u64().unwrap() as usize,
    );
    let pixels = json_f32_array(&golden["pixels"]);
    let expected = json_f32_array(&golden["projected"]);
    let actual = tower.encode_pixels(&pixels, grid).unwrap();
    assert_eq!(actual.len(), expected.len());
    let max_abs = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut max_diff = 0f32;
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut ne = 0f64;
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert!(a.is_finite(), "non-finite real tower output");
        max_diff = max_diff.max((a - e).abs());
        dot += *a as f64 * *e as f64;
        na += *a as f64 * *a as f64;
        ne += *e as f64 * *e as f64;
    }
    let cosine = dot / (na.sqrt() * ne.sqrt()).max(1e-12);
    eprintln!(
        "real mmproj parity: rows={} text_hidden={} max_diff={max_diff:.3e} max_ref={max_abs:.3e} cosine={cosine:.6}",
        actual.len() / tower.layout().text_hidden_size,
        tower.layout().text_hidden_size
    );
    assert!(
        max_diff <= 2e-3 * max_abs.max(1.0),
        "real mmproj max diff {max_diff} exceeds 2e-3 * {max_abs}"
    );
    assert!(cosine > 0.999);
}

/// The whole path from an image file to text-width rows, for any projector.
#[test]
fn real_image_embeddings_match_reference_env_gated() {
    let var = |name: &str| std::env::var(name).ok();
    let (Some(mmproj), Some(image), Some(reference)) = (
        var("LOKI_VISION_MMPROJ"),
        var("LOKI_VISION_IMAGE"),
        var("LOKI_VISION_EMBEDDINGS"),
    ) else {
        eprintln!("skipping real image parity: LOKI_VISION_{{MMPROJ,IMAGE,EMBEDDINGS}} unset");
        return;
    };
    let tower = VisionTower::open(Path::new(&mmproj)).unwrap();
    let image = loki_formats::decode_image(&std::fs::read(image).unwrap()).unwrap();
    let mut config = tower.config().clone();
    if let Some(pixels) = var("LOKI_IMAGE_MAX_PIXELS") {
        config.pixel_limit = pixels.parse().unwrap();
    }
    let prepared = preprocess_image(&image, &config).unwrap();
    let started = std::time::Instant::now();
    let rows = tower.encode(&prepared).unwrap();
    let seconds = started.elapsed().as_secs_f32();

    let bytes = std::fs::read(reference).unwrap();
    let int = |at: usize| i32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let (tokens, width) = (int(0), int(4));
    let expected: Vec<f32> = bytes[8..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(
        (prepared.merged_tokens, tokens * width),
        (tokens, rows.len())
    );
    let (worst, mean) = cosines(&rows, &expected, width);
    println!("{tokens} tokens in {seconds:.2} s: cosine mean {mean:.6}, worst {worst:.6}");
    assert!(mean > 0.99 && worst > 0.95, "mean {mean}, worst {worst}");
}

/// 8 x 8 red pixels.
const RED_PNG: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 8, 0, 0, 0, 8, 8, 2, 0,
    0, 0, 75, 109, 41, 220, 0, 0, 0, 17, 73, 68, 65, 84, 120, 218, 99, 56, 33, 167, 129, 21, 49,
    12, 45, 9, 0, 136, 78, 67, 129, 185, 39, 131, 170, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96,
    130,
];

const TINY_PNG: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 8, 0, 0, 0, 8, 8, 2, 0,
    0, 0, 75, 109, 41, 220, 0, 0, 0, 108, 73, 68, 65, 84, 120, 218, 13, 201, 65, 1, 0, 48, 8, 3,
    49, 148, 160, 164, 74, 170, 132, 231, 169, 64, 9, 74, 170, 104, 203, 55, 85, 69, 23, 42, 92,
    76, 177, 197, 21, 41, 170, 154, 110, 212, 184, 153, 102, 155, 107, 210, 63, 68, 11, 9, 139, 17,
    43, 78, 68, 63, 76, 27, 25, 155, 49, 107, 206, 196, 63, 134, 30, 52, 120, 152, 97, 135, 27, 50,
    63, 150, 94, 180, 120, 153, 101, 151, 91, 178, 63, 142, 62, 116, 248, 152, 99, 143, 59, 114,
    63, 66, 7, 5, 135, 9, 27, 46, 36, 60, 176, 44, 84, 129, 249, 166, 11, 121, 0, 0, 0, 0, 73, 69,
    78, 68, 174, 66, 96, 130,
];

fn temp_path(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "loki-vision-{tag}-{}-{nanos}.bin",
        std::process::id()
    ))
}

/// The token of an image in [`tiny_text_fixture_with_vision_tokens`]; those of its start and
/// end follow.
const IMAGE_ID: usize = 61;
const IMAGE_TOKENS: [&str; 3] = ["<|patch|>", "<|image_start|>", "<|image_end|>"];
/// Values of an embedding of that model.
const TEXT_HIDDEN: usize = 32;

fn tiny_text_fixture_with_vision_tokens() -> Vec<u8> {
    let bytes = loki_engine::fixtures::muse_glimmer_tiny_gguf_bytes();
    let gguf = GgufFile::from_bytes(bytes).unwrap();
    let mut b = GgufBuilder::new();
    for (k, v) in gguf.metadata() {
        match k.as_str() {
            "tokenizer.ggml.tokens" => {
                let mut tokens: Vec<String> = v
                    .as_string_array()
                    .unwrap()
                    .into_iter()
                    .map(str::to_string)
                    .collect();
                for (i, tok) in IMAGE_TOKENS.iter().enumerate() {
                    tokens[IMAGE_ID + i] = (*tok).to_string();
                }
                b.add_metadata(
                    k.clone(),
                    Value::Array {
                        ty: 8,
                        values: tokens.into_iter().map(Value::String).collect(),
                    },
                );
            }
            "tokenizer.ggml.token_type" => {
                let mut types = v.as_i32_array().unwrap();
                types[IMAGE_ID..][..3].fill(3);
                let values = types.into_iter().map(Value::I32).collect();
                b.add_metadata(k.clone(), Value::Array { ty: 5, values });
            }
            _ => {
                b.add_metadata(k.clone(), v.clone());
            }
        }
    }
    for info in gguf.tensors() {
        let data = gguf.tensor_bytes(&info.name).unwrap().to_vec();
        b.add_tensor(info.name.clone(), &info.dims, info.ty, data);
    }
    b.build().unwrap()
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best as u32
}

#[test]
fn tiny_vision_text_end_to_end_chat_matches_manual_injection() {
    let text_bytes = tiny_text_fixture_with_vision_tokens();
    let text_path = temp_path("text.gguf");
    std::fs::write(&text_path, &text_bytes).unwrap();
    let mmproj_path = temp_path("mmproj.gguf");
    std::fs::write(
        &mmproj_path,
        tiny_reference_mmproj_bytes("muse-glimmer", TEXT_HIDDEN),
    )
    .unwrap();

    let engine = loki_engine::Engine::load(
        &text_path,
        loki_engine::EngineOptions {
            device: loki_engine::Device::Cpu,
            context_size: Some(128),
            prompt_cache: true,
            mmproj: Some(mmproj_path.clone()),
            ..Default::default()
        },
    )
    .expect("load tiny vision text engine");
    assert!(engine.has_vision());
    let summary = engine.vision_summary().expect("vision summary");
    assert_eq!(summary.projector_type, "muse-glimmer");
    assert_eq!(summary.text_hidden_size, TEXT_HIDDEN);
    let info = engine.info();
    assert_eq!(
        info.vision.as_ref().map(|v| v.projector_type.as_str()),
        Some("muse-glimmer")
    );
    let info_json = serde_json::to_value(info).unwrap();
    assert_eq!(info_json["vision"]["projector_type"], "muse-glimmer");

    // Chat template with an image placeholder in the user content.
    let messages = vec![loki_engine::ChatMessage::new(
        "user",
        format!("{IMAGE_PLACEHOLDER}hello"),
    )];
    let rendered = engine
        .render_chat_for_generation(&messages, &loki_engine::ChatOptions::default())
        .unwrap();
    assert_eq!(
        loki_engine::VisionRuntime::placeholder_count(&rendered.prompt),
        1
    );
    let mut params = loki_engine::SamplingParams::greedy(2);
    params.ignore_eos = true;
    let req = loki_engine::GenerateRequest {
        beginnings: Vec::new(),
        prompt: rendered.prompt.clone(),
        prompt_tokens: None,
        params: params.clone(),
        parse_reasoning: false,
        starts_in_reasoning: false,
        json_constraint: None,
        logit_bias: Vec::new(),
        logprobs: None,
    };
    let out = engine
        .generate_text_with_images(&req, &[TINY_PNG.to_vec()])
        .expect("generate with image");
    assert_eq!(out.tokens.len(), 2);

    // Manual reference: expand the placeholder, run the tower and inject the
    // row at the image-token position through the runner API.
    let [image, start, end] = IMAGE_TOKENS;
    let image = format!("{start}{image}{end}");
    let expanded = rendered.prompt.replace(IMAGE_PLACEHOLDER, &image);
    let ids = engine.tokenizer().encode_raw(&expanded);
    let is_image = |&id: &u32| id as usize == IMAGE_ID;
    let images = ids.iter().filter(|id| is_image(id)).count();
    assert_eq!(images, 1, "expected one image token in prompt: {ids:?}");
    let img_pos = ids.iter().position(|id| is_image(id)).unwrap();
    assert_eq!(ids[img_pos - 1] as usize, IMAGE_ID + 1);
    assert_eq!(ids[img_pos + 1] as usize, IMAGE_ID + 2);

    let tower = VisionTower::open(&mmproj_path).unwrap();
    let img = loki_formats::decode_image(TINY_PNG).unwrap();
    assert_eq!((img.width, img.height), (8, 8));
    let prepared = loki_formats::preprocess_image(&img, tower.config()).unwrap();
    assert_eq!(prepared.grid_thw, (1, 2, 2));
    assert_eq!(prepared.merged_tokens, 1);
    let emb = tower.encode(&prepared).unwrap();
    assert_eq!(emb.len(), TEXT_HIDDEN);

    let text_gguf = Arc::new(GgufFile::open(&text_path).unwrap());
    let cfg = MuseGlimmerConfig::from_gguf(&text_gguf).unwrap();
    let mut runner = MuseGlimmerRunner::new(text_gguf, cfg, 128).unwrap();
    let logits = runner
        .prefill_with_images(&ids, 0, true, &[(img_pos, &emb)])
        .unwrap()
        .unwrap();
    let first = argmax(&logits);
    assert_eq!(out.tokens[0], first);
    let logits2 = runner.forward_token(first, ids.len()).unwrap().to_vec();
    let second = argmax(&logits2);
    assert_eq!(out.tokens[1], second);

    // The same image is not read again, another one is, although its tokens are the same.
    let again = engine
        .generate_text_with_images(&req, &[TINY_PNG.to_vec()])
        .unwrap();
    assert_eq!(again.tokens, out.tokens);
    assert_eq!(again.stats.cached_prompt_tokens, ids.len() - 1);
    let other = engine
        .generate_text_with_images(&req, &[RED_PNG.to_vec()])
        .unwrap();
    assert!(other.stats.cached_prompt_tokens <= img_pos);
    // Nor does a text with the token of an image go on from one.
    let mut text_req =
        loki_engine::GenerateRequest::new("", loki_engine::SamplingParams::greedy(1));
    text_req.prompt_tokens = Some(ids.clone());
    let text_out = engine.generate_text(&text_req).unwrap();
    assert_eq!(text_out.tokens.len(), 1);
    assert!(text_out.stats.cached_prompt_tokens <= img_pos);

    let _ = std::fs::remove_file(&text_path);
    let _ = std::fs::remove_file(&mmproj_path);
}

#[test]
fn vision_errors_are_clear() {
    // Text-only engine rejects images with a projector hint.
    let text_bytes = tiny_text_fixture_with_vision_tokens();
    let text_path = temp_path("text-no-vision.gguf");
    std::fs::write(&text_path, &text_bytes).unwrap();
    let engine = loki_engine::Engine::load(
        &text_path,
        loki_engine::EngineOptions {
            device: loki_engine::Device::Cpu,
            context_size: Some(64),
            prompt_cache: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!engine.has_vision());
    let req = loki_engine::GenerateRequest::new(
        format!("{IMAGE_PLACEHOLDER}hi"),
        loki_engine::SamplingParams::greedy(1),
    );
    let err = engine
        .generate_text_with_images(&req, &[TINY_PNG.to_vec()])
        .unwrap_err();
    assert!(err.to_string().contains("--mmproj"), "{err}");

    // Loaded vision engine rejects missing/mismatched placeholders.
    let mmproj_path = temp_path("mmproj-err.gguf");
    std::fs::write(
        &mmproj_path,
        tiny_reference_mmproj_bytes("muse-glimmer", TEXT_HIDDEN),
    )
    .unwrap();
    let engine = loki_engine::Engine::load(
        &text_path,
        loki_engine::EngineOptions {
            device: loki_engine::Device::Cpu,
            context_size: Some(64),
            prompt_cache: false,
            mmproj: Some(mmproj_path.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let req =
        loki_engine::GenerateRequest::new("no marker here", loki_engine::SamplingParams::greedy(1));
    let err = engine
        .generate_text_with_images(&req, &[TINY_PNG.to_vec()])
        .unwrap_err();
    assert!(err.to_string().contains("placeholder"), "{err}");
    // Malformed image bytes fail cleanly.
    let req = loki_engine::GenerateRequest::new(
        format!("{IMAGE_PLACEHOLDER}hi"),
        loki_engine::SamplingParams::greedy(1),
    );
    let err = engine
        .generate_text_with_images(&req, &[b"not-an-image".to_vec()])
        .unwrap_err();
    assert!(
        err.to_string().contains("image") || err.to_string().contains("vision"),
        "{err}"
    );

    // A projector for another text model is rejected at load.
    let bad_mmproj = temp_path("mmproj-badwidth.gguf");
    std::fs::write(&bad_mmproj, tiny_reference_mmproj_bytes("muse-glimmer", 12)).unwrap();
    let err = loki_engine::Engine::load(
        &text_path,
        loki_engine::EngineOptions {
            device: loki_engine::Device::Cpu,
            context_size: Some(64),
            prompt_cache: false,
            mmproj: Some(bad_mmproj.clone()),
            ..Default::default()
        },
    )
    .err()
    .expect("width mismatch must be rejected");
    assert!(
        err.to_string()
            .contains("does not match text model hidden size"),
        "{err}"
    );

    let _ = std::fs::remove_file(&text_path);
    let _ = std::fs::remove_file(&mmproj_path);
    let _ = std::fs::remove_file(&bad_mmproj);
}

#[test]
fn inspect_reports_mmproj_vision_summary() {
    let path = temp_path("inspect-mmproj.gguf");
    std::fs::write(&path, tiny_mmproj_bytes(&TINY, GgmlType::F32, None)).unwrap();
    let report = loki_formats::inspect(&path).expect("inspect tiny mmproj");
    assert_eq!(report.architecture.as_deref(), Some("clip"));
    assert!(!report.loadable);
    let vision = report.vision.expect("vision summary");
    assert_eq!(vision.projector_type, "minimax_m3");
    assert!(vision.supported);
    assert_eq!(vision.hidden_size, TINY.hidden);
    assert_eq!(vision.num_hidden_layers, TINY.layers);
    assert_eq!(vision.text_hidden_size, TINY.text_hidden);
    assert!(report.hint.unwrap_or_default().contains("--mmproj"));
    assert!(report.warnings.iter().any(|w| w.contains("mmproj")));
    let _ = std::fs::remove_file(&path);
}
