//! Legacy v3 container -> virtual `deepseek_v41` GGUF synthesis.
//!
//! Only the canonical DeepSeek-V4.1-Flash layout (`DeepseekV41ForCausalLM`
//! text component + optional `DeepseekV41DSpark` drafter + external
//! `DeepseekV41EngramTable` companion) is mapped. Every tensor is a zero-copy
//! range over the main container mmap or the companion Engram container mmap;
//! no bytes are materialized. The vision component is ignored with a warning.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use loki_gguf::{tensor_byte_len, Backing, GgmlType, GgufFile, Value};
use serde_json::Value as Json;

use crate::engram_companion::{main_engram_expectation, EngramCompanionInfo};
use crate::error::FormatError;
use crate::hf::tensors::{ByteRange, PlannedData, PlannedTensor, TensorPlan};
use crate::hf::tokenizer::{
    synthesize_tokenizer_from_resources, SynthTokenizer, TokenizerIds, TokenizerResources,
    MAX_TOKENIZER_AUX_BYTES, MAX_TOKENIZER_JSON_BYTES,
};
use crate::legacy_v3::{LegacyV3File, Object, ResolvedBinding, TensorObject};
use crate::{OpenOptions, OpenedModel};

pub const ARCH: &str = "deepseek_v41";
pub const BLOCK_COUNT: usize = 40;
pub const DSPARK_LAYERS: usize = 3;
pub const TEXT_BINDINGS: usize = 962;
pub const DSPARK_BINDINGS: usize = 75;
pub const VISION_BINDINGS_TOTAL: usize = 299;
pub const TABLE_ROWS: u64 = 768_022_850;

// Geometry constants (canonical DeepSeek-V4.1-Flash-1214).
pub const HIDDEN: usize = 5120;
pub const VOCAB: usize = 129_280;
pub const CONTEXT_LENGTH: usize = 1_048_576;
pub const HEAD_COUNT: usize = 64;
pub const HEAD_COUNT_KV: usize = 1;
pub const HEAD_DIM: usize = 512;
pub const ROPE_DIM: usize = 64;
pub const Q_LORA_RANK: usize = 1280;
pub const O_LORA_RANK: usize = 1024;
pub const O_GROUPS: usize = 8;
pub const SLIDING_WINDOW: usize = 128;
pub const MOE_INTER: usize = 2304;
pub const EXPERT_COUNT: usize = 384;
pub const EXPERT_USED: usize = 6;
pub const INDEX_HEADS: usize = 32;
pub const INDEX_HEAD_DIM: usize = 128;
pub const INDEX_TOPK: usize = 512;
pub const CANDIDATE_TOPK_BLOCKS: usize = 2048;
pub const CANDIDATE_BLOCK_SIZE: usize = 8;
pub const CANDIDATE_SOURCE_LAYER: usize = 20;
pub const HC_MULT: usize = 4;
pub const HC_ITERS: usize = 20;
pub const ENGRAM_LAYERS: [usize; 2] = [1, 14];
pub const ENGRAM_NUM_EMBEDDINGS: [u64; 2] = [384_006_168, 384_016_682];
pub const ENGRAM_MAX_NGRAM: usize = 4;
pub const ENGRAM_HEADS: usize = 8;
pub const ENGRAM_HEAD_DIM: usize = 256;
pub const ENGRAM_PAD_ID: u64 = 2;
pub const ENGRAM_COMPRESSED_VOCAB: u64 = 99_092;
pub const ENGRAM_ROW_WIDTH: usize = 256;
pub const KV_SOURCE_LAYERS: [usize; 4] = [2, 8, 14, 20];
pub const INDEX_SOURCE_LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
pub const COMPRESS_RATIOS: [u32; BLOCK_COUNT] = [
    0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
];
pub const EOS_TOKEN: u32 = 1;
pub const BOS_TOKEN: u32 = 0;
pub const PAD_TOKEN: u32 = 2;
pub const IMAGE_TOKEN: u32 = 129_264;
pub const DSPARK_BLOCK_SIZE: usize = 5;
pub const DSPARK_MARKOV_RANK: usize = 256;
pub const DSPARK_EXPERTS: usize = 128;
pub const DSPARK_EXPERTS_USED: usize = 3;
pub const DSPARK_NOISE_TOKEN: u32 = 128_799;
pub const DSPARK_TARGET_LAYERS: [usize; 3] = [37, 38, 39];

fn layout(detail: impl Into<String>) -> FormatError {
    FormatError::UnsupportedLayout {
        detail: detail.into(),
    }
}

fn geometry_error(field: &str, detail: impl Into<String>) -> FormatError {
    FormatError::UnsupportedFormat {
        detail: format!(
            "unsupported legacy v3 deepseek_v41 geometry '{field}': {}",
            detail.into()
        ),
        hint: Some(
            "only the canonical DeepSeek-V4.1-Flash-1214 container layout can be loaded directly; `loki inspect` summarizes other containers"
                .into(),
        ),
    }
}

fn corrupt(name: &str, detail: impl Into<String>) -> FormatError {
    FormatError::CorruptTensor {
        name: name.to_string(),
        detail: detail.into(),
    }
}

fn product(dims: &[u64], what: &str) -> Result<u64, FormatError> {
    let mut n = 1u64;
    for &d in dims {
        if d == 0 {
            return Err(layout(format!("{what} has a zero dimension in {dims:?}")));
        }
        n = n
            .checked_mul(d)
            .ok_or_else(|| layout(format!("{what} element count overflows u64")))?;
    }
    Ok(n)
}

// ---------------------------------------------------------------------------
// JSON config helpers
// ---------------------------------------------------------------------------

fn cfg_field<'a>(cfg: &'a Json, key: &str) -> Result<&'a Json, FormatError> {
    cfg.get(key)
        .ok_or_else(|| geometry_error(key, "missing field"))
}

fn cfg_u64(cfg: &Json, key: &str, expected: u64) -> Result<(), FormatError> {
    let value = cfg_field(cfg, key)?;
    let got = value.as_u64().ok_or_else(|| {
        geometry_error(key, format!("expected an unsigned integer, found {value}"))
    })?;
    if got != expected {
        return Err(geometry_error(
            key,
            format!("value {got} does not match the supported geometry value {expected}"),
        ));
    }
    Ok(())
}

fn cfg_u64_exact(cfg: &Json, key: &str) -> Result<u64, FormatError> {
    cfg_field(cfg, key)?
        .as_u64()
        .ok_or_else(|| geometry_error(key, "expected an unsigned integer"))
}

fn cfg_f64_near(cfg: &Json, key: &str, expected: f64, tolerance: f64) -> Result<f64, FormatError> {
    let value = cfg_field(cfg, key)?;
    let got = value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| geometry_error(key, format!("expected a finite number, found {value}")))?;
    if (got - expected).abs() > tolerance {
        return Err(geometry_error(
            key,
            format!("value {got} does not match the supported geometry value {expected}"),
        ));
    }
    Ok(got)
}

fn cfg_bool(cfg: &Json, key: &str, expected: bool) -> Result<(), FormatError> {
    let value = cfg_field(cfg, key)?;
    let got = value
        .as_bool()
        .ok_or_else(|| geometry_error(key, format!("expected a boolean, found {value}")))?;
    if got != expected {
        return Err(geometry_error(
            key,
            format!("value {got} does not match the supported geometry value {expected}"),
        ));
    }
    Ok(())
}

fn cfg_u64_array(cfg: &Json, key: &str) -> Result<Vec<u64>, FormatError> {
    let value = cfg_field(cfg, key)?;
    let items = value
        .as_array()
        .ok_or_else(|| geometry_error(key, format!("expected an array, found {value}")))?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(item.as_u64().ok_or_else(|| {
            geometry_error(key, format!("expected unsigned integers, found {item}"))
        })?);
    }
    Ok(out)
}

fn cfg_nested_u64(cfg: &Json, key: &str, rows: usize) -> Result<Vec<Vec<u64>>, FormatError> {
    let value = cfg_field(cfg, key)?;
    let outer = value
        .as_array()
        .ok_or_else(|| geometry_error(key, format!("expected an array, found {value}")))?;
    if outer.len() != rows {
        return Err(geometry_error(
            key,
            format!("expected {rows} rows, found {}", outer.len()),
        ));
    }
    let mut out = Vec::with_capacity(rows);
    for (i, row) in outer.iter().enumerate() {
        let items = row.as_array().ok_or_else(|| {
            geometry_error(
                &format!("{key}[{i}]"),
                format!("expected an array, found {row}"),
            )
        })?;
        let mut vals = Vec::with_capacity(items.len());
        for item in items {
            vals.push(item.as_u64().ok_or_else(|| {
                geometry_error(key, format!("expected unsigned integers, found {item}"))
            })?);
        }
        out.push(vals);
    }
    Ok(out)
}

fn expect_array_eq<T: PartialEq + std::fmt::Debug>(
    field: &str,
    got: &[T],
    expected: &[T],
) -> Result<(), FormatError> {
    if got != expected {
        return Err(geometry_error(
            field,
            format!("value {got:?} does not match the supported geometry value {expected:?}"),
        ));
    }
    Ok(())
}

fn first_architecture(cfg: &Json, key: &str) -> Result<String, FormatError> {
    let value = cfg_field(cfg, key)?;
    let arr = value
        .as_array()
        .ok_or_else(|| geometry_error(key, "expected an array"))?;
    match arr.first().and_then(|v| v.as_str()) {
        Some(s) if !s.is_empty() => Ok(s.to_string()),
        _ => Err(geometry_error(
            key,
            "expected a non-empty architectures array",
        )),
    }
}

// ---------------------------------------------------------------------------
// Geometry validation
// ---------------------------------------------------------------------------

/// Canonical DeepSeek-V4.1-Flash text/drafter geometry validated from the
/// container configs.
#[derive(Debug, Clone)]
pub struct DeepSeekV41Geometry {
    pub name: String,
    pub rms_eps: f32,
    pub hc_eps: f32,
    pub swiglu_limit: f32,
    pub routed_scale: f32,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub rope_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub orig_max_pos: u64,
    pub compress_ratios: Vec<u32>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub candidate_source_layer: usize,
    pub engram_layers: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    /// Flattened layer-major `multipliers[layers][max_ngram]`.
    pub engram_multipliers: Vec<u64>,
    /// Flattened layer-major `primes[layer][ngram_size-1][head]`.
    pub engram_primes: Vec<u64>,
    /// Flattened layer-major bucket offsets.
    pub engram_offsets: Vec<u64>,
    pub table_rows: u64,
    pub table_sha256: Option<String>,
    pub dspark_present: bool,
    pub dspark_block_size: usize,
    pub dspark_markov_rank: usize,
    pub dspark_experts: usize,
    pub dspark_experts_used: usize,
    pub dspark_noise_token: u32,
    pub dspark_target_layers: Vec<usize>,
}

impl DeepSeekV41Geometry {
    pub fn text_binding_count() -> usize {
        TEXT_BINDINGS
    }
}

fn validate_engram_block(cfg: &Json, geom: &mut DeepSeekV41Geometry) -> Result<(), FormatError> {
    let engram = cfg_field(cfg, "engram")?;
    if !engram.is_object() {
        return Err(geometry_error("engram", "expected a JSON object"));
    }
    let multipliers = cfg_nested_u64(engram, "multipliers", geom.engram_layers.len())?;
    let primes = cfg_nested_u64(engram, "primes", geom.engram_layers.len())?;
    let offsets = cfg_nested_u64(engram, "offsets", geom.engram_layers.len())?;
    let pad_id = cfg_u64_exact(engram, "pad_id")?;
    if pad_id != ENGRAM_PAD_ID {
        return Err(geometry_error(
            "engram.pad_id",
            format!("value {pad_id} does not match the supported value {ENGRAM_PAD_ID}"),
        ));
    }
    let hash_cols = (ENGRAM_MAX_NGRAM - 1) * ENGRAM_HEADS;
    let max_multiplier = (i64::MAX as u64) / ENGRAM_COMPRESSED_VOCAB;
    let mut flat_mult = Vec::with_capacity(geom.engram_layers.len() * ENGRAM_MAX_NGRAM);
    let mut flat_primes = Vec::with_capacity(geom.engram_layers.len() * hash_cols);
    let mut flat_offsets = Vec::with_capacity(geom.engram_layers.len() * hash_cols);
    for (li, &layer) in geom.engram_layers.iter().enumerate() {
        let m = &multipliers[li];
        if m.len() != ENGRAM_MAX_NGRAM {
            return Err(geometry_error(
                &format!("engram.multipliers[{li}]"),
                format!("expected {ENGRAM_MAX_NGRAM} multipliers, found {}", m.len()),
            ));
        }
        for (i, &v) in m.iter().enumerate() {
            if v == 0 || v > max_multiplier {
                return Err(geometry_error(
                    &format!("engram.multipliers[{li}][{i}]"),
                    format!("value {v} must be in 1..={max_multiplier}"),
                ));
            }
        }
        flat_mult.extend_from_slice(m);
        let p = &primes[li];
        let o = &offsets[li];
        if p.len() != hash_cols {
            return Err(geometry_error(
                &format!("engram.primes[{li}]"),
                format!("expected {hash_cols} primes, found {}", p.len()),
            ));
        }
        if o.len() != hash_cols {
            return Err(geometry_error(
                &format!("engram.offsets[{li}]"),
                format!("expected {hash_cols} offsets, found {}", o.len()),
            ));
        }
        let mut sum_primes = 0u64;
        for (ci, (&prime, &offset)) in p.iter().zip(o.iter()).enumerate() {
            if prime == 0 {
                return Err(geometry_error(
                    &format!("engram.primes[{li}][{ci}]"),
                    "prime must be positive",
                ));
            }
            let expected_offset = sum_primes;
            if offset != expected_offset {
                return Err(geometry_error(
                    &format!("engram.offsets[{li}][{ci}]"),
                    format!(
                        "offset {offset} does not equal the cumulative prime sum {expected_offset}"
                    ),
                ));
            }
            let end = offset.checked_add(prime).ok_or_else(|| {
                geometry_error(
                    &format!("engram.offsets[{li}][{ci}]"),
                    "range overflows u64",
                )
            })?;
            let num_embeddings = geom.engram_num_embeddings[li];
            if end > num_embeddings {
                return Err(geometry_error(
                    &format!("engram.offsets[{li}][{ci}]"),
                    format!(
                        "bucket range {offset}..{end} exceeds layer {layer}'s {num_embeddings} rows"
                    ),
                ));
            }
            sum_primes = end;
        }
        if sum_primes != geom.engram_num_embeddings[li] {
            return Err(geometry_error(
                &format!("engram.primes[{li}]"),
                format!(
                    "primes sum to {sum_primes}, but engram_num_embeddings[{li}] is {}",
                    geom.engram_num_embeddings[li]
                ),
            ));
        }
        flat_primes.extend_from_slice(p);
        flat_offsets.extend_from_slice(o);
    }
    geom.engram_multipliers = flat_mult;
    geom.engram_primes = flat_primes;
    geom.engram_offsets = flat_offsets;
    Ok(())
}

/// Validate the DeepSeek-V4.1 text, main Engram declaration and DSpark
/// component configs against the single implemented geometry.
pub fn validate_deepseek_v41_geometry(
    file: &LegacyV3File,
) -> Result<DeepSeekV41Geometry, FormatError> {
    let text = file
        .component("text")
        .ok_or_else(|| geometry_error("components.text", "missing text component"))?;
    let cfg = text
        .config
        .as_ref()
        .ok_or_else(|| geometry_error("text.config", "missing text config"))?;
    if !cfg.is_object() {
        return Err(geometry_error("text.config", "config is not a JSON object"));
    }
    let arch = first_architecture(cfg, "architectures")?;
    if arch != "DeepseekV41ForCausalLM" {
        return Err(geometry_error(
            "text.architectures",
            format!("architecture '{arch}' is not DeepseekV41ForCausalLM"),
        ));
    }
    let model_type = cfg_field(cfg, "model_type")?
        .as_str()
        .ok_or_else(|| geometry_error("text.model_type", "expected a string"))?;
    if model_type != "deepseek_v41" {
        return Err(geometry_error(
            "text.model_type",
            format!("model_type '{model_type}' is not deepseek_v41"),
        ));
    }
    let name = file.name().unwrap_or("DeepSeek-V4.1-Flash").to_string();

    // Dimensions.
    cfg_u64(cfg, "hidden_size", HIDDEN as u64)?;
    cfg_u64(cfg, "vocab_size", VOCAB as u64)?;
    cfg_u64(cfg, "num_hidden_layers", BLOCK_COUNT as u64)?;
    cfg_u64(cfg, "max_position_embeddings", CONTEXT_LENGTH as u64)?;
    cfg_u64(cfg, "num_attention_heads", HEAD_COUNT as u64)?;
    cfg_u64(cfg, "head_dim", HEAD_DIM as u64)?;
    cfg_u64(cfg, "qk_rope_head_dim", ROPE_DIM as u64)?;
    cfg_u64(cfg, "q_lora_rank", Q_LORA_RANK as u64)?;
    cfg_u64(cfg, "o_lora_rank", O_LORA_RANK as u64)?;
    cfg_u64(cfg, "o_groups", O_GROUPS as u64)?;
    cfg_u64(cfg, "sliding_window", SLIDING_WINDOW as u64)?;
    cfg_u64(cfg, "moe_intermediate_size", MOE_INTER as u64)?;
    cfg_u64(cfg, "n_routed_experts", EXPERT_COUNT as u64)?;
    cfg_u64(cfg, "num_experts_per_tok", EXPERT_USED as u64)?;
    cfg_u64(cfg, "index_n_heads", INDEX_HEADS as u64)?;
    cfg_u64(cfg, "index_head_dim", INDEX_HEAD_DIM as u64)?;
    cfg_u64(cfg, "index_topk", INDEX_TOPK as u64)?;
    cfg_u64(cfg, "candidate_topk_blocks", CANDIDATE_TOPK_BLOCKS as u64)?;
    cfg_u64(cfg, "candidate_block_size", CANDIDATE_BLOCK_SIZE as u64)?;
    cfg_u64(cfg, "hc_mult", HC_MULT as u64)?;
    cfg_u64(cfg, "hc_sinkhorn_iters", HC_ITERS as u64)?;
    cfg_u64(cfg, "engram_max_ngram_size", ENGRAM_MAX_NGRAM as u64)?;
    cfg_u64(cfg, "engram_n_heads", ENGRAM_HEADS as u64)?;
    cfg_u64(cfg, "engram_head_dim", ENGRAM_HEAD_DIM as u64)?;
    cfg_u64(cfg, "engram_pad_token_id", ENGRAM_PAD_ID)?;
    cfg_u64(cfg, "engram_compressed_vocab_size", ENGRAM_COMPRESSED_VOCAB)?;
    cfg_u64(
        cfg,
        "candidate_source_layer_id",
        CANDIDATE_SOURCE_LAYER as u64,
    )?;
    cfg_u64(cfg, "bos_token_id", BOS_TOKEN as u64)?;
    cfg_u64(cfg, "eos_token_id", EOS_TOKEN as u64)?;
    cfg_u64(cfg, "pad_token_id", PAD_TOKEN as u64)?;
    cfg_bool(cfg, "tie_word_embeddings", false)?;

    let rms_eps = cfg_f64_near(cfg, "rms_norm_eps", 1.0e-20, 1.0e-24)? as f32;
    let hc_eps = cfg_f64_near(cfg, "hc_eps", 1.0e-6, 1.0e-12)? as f32;
    let swiglu_limit = cfg_f64_near(cfg, "swiglu_limit", 10.0, 1.0e-6)? as f32;
    let routed_scale = cfg_f64_near(cfg, "routed_scaling_factor", 1.5, 1.0e-6)? as f32;
    let rope_theta = cfg_f64_near(cfg, "rope_theta", 10000.0, 1.0e-3)? as f32;
    let compress_rope_theta = cfg_f64_near(cfg, "compress_rope_theta", 160000.0, 1.0e-3)? as f32;

    // RoPE scaling block.
    let scaling = cfg_field(cfg, "rope_scaling")?;
    if !scaling.is_object() {
        return Err(geometry_error("rope_scaling", "expected a JSON object"));
    }
    let rope_factor = cfg_f64_near(scaling, "factor", 16.0, 1.0e-6)? as f32;
    let beta_fast = cfg_f64_near(scaling, "beta_fast", 32.0, 1.0e-6)? as f32;
    let beta_slow = cfg_f64_near(scaling, "beta_slow", 1.0, 1.0e-6)? as f32;
    let orig_max_pos = cfg_u64_exact(scaling, "original_max_position_embeddings")?;
    if orig_max_pos != 65536 {
        return Err(geometry_error(
            "rope_scaling.original_max_position_embeddings",
            format!("value {orig_max_pos} does not match the supported value 65536"),
        ));
    }

    // Schedules.
    let ratios = cfg_u64_array(cfg, "compress_ratios")?;
    let expected_ratios: Vec<u64> = COMPRESS_RATIOS.iter().map(|&v| v as u64).collect();
    expect_array_eq("compress_ratios", &ratios, &expected_ratios)?;
    let kv_sources = cfg_u64_array(cfg, "kv_source_layer_ids")?;
    let expected_kv: Vec<u64> = KV_SOURCE_LAYERS.iter().map(|&v| v as u64).collect();
    expect_array_eq("kv_source_layer_ids", &kv_sources, &expected_kv)?;
    let index_sources = cfg_u64_array(cfg, "index_source_layer_ids")?;
    let expected_idx: Vec<u64> = INDEX_SOURCE_LAYERS.iter().map(|&v| v as u64).collect();
    expect_array_eq("index_source_layer_ids", &index_sources, &expected_idx)?;
    let engram_layers = cfg_u64_array(cfg, "engram_layer_ids")?;
    let expected_engram: Vec<u64> = ENGRAM_LAYERS.iter().map(|&v| v as u64).collect();
    expect_array_eq("engram_layer_ids", &engram_layers, &expected_engram)?;
    let engram_num = cfg_u64_array(cfg, "engram_num_embeddings")?;
    expect_array_eq("engram_num_embeddings", &engram_num, &ENGRAM_NUM_EMBEDDINGS)?;

    let mut geom = DeepSeekV41Geometry {
        name,
        rms_eps,
        hc_eps,
        swiglu_limit,
        routed_scale,
        rope_theta,
        compress_rope_theta,
        rope_factor,
        beta_fast,
        beta_slow,
        orig_max_pos,
        compress_ratios: COMPRESS_RATIOS.to_vec(),
        kv_source_layers: KV_SOURCE_LAYERS.to_vec(),
        index_source_layers: INDEX_SOURCE_LAYERS.to_vec(),
        candidate_source_layer: CANDIDATE_SOURCE_LAYER,
        engram_layers: ENGRAM_LAYERS.to_vec(),
        engram_num_embeddings: ENGRAM_NUM_EMBEDDINGS.to_vec(),
        engram_multipliers: Vec::new(),
        engram_primes: Vec::new(),
        engram_offsets: Vec::new(),
        table_rows: TABLE_ROWS,
        table_sha256: None,
        dspark_present: false,
        dspark_block_size: DSPARK_BLOCK_SIZE,
        dspark_markov_rank: DSPARK_MARKOV_RANK,
        dspark_experts: DSPARK_EXPERTS,
        dspark_experts_used: DSPARK_EXPERTS_USED,
        dspark_noise_token: DSPARK_NOISE_TOKEN,
        dspark_target_layers: DSPARK_TARGET_LAYERS.to_vec(),
    };
    validate_engram_block(cfg, &mut geom)?;

    // Main container's `engram` component (declaration of the external table).
    if let Some(engram_comp) = file.component("engram") {
        let ecfg = engram_comp.config.as_ref().ok_or_else(|| {
            geometry_error("components.engram", "missing engram component config")
        })?;
        if let Some(layers) = ecfg.get("layers") {
            let got = layers
                .as_array()
                .and_then(|a| a.iter().map(|v| v.as_u64()).collect::<Option<Vec<_>>>())
                .ok_or_else(|| geometry_error("engram.layers", "expected unsigned integers"))?;
            expect_array_eq("engram.layers", &got, &expected_engram)?;
        }
        if let Some(rows) = ecfg.get("layer_rows") {
            let got = rows
                .as_array()
                .and_then(|a| a.iter().map(|v| v.as_u64()).collect::<Option<Vec<_>>>())
                .ok_or_else(|| geometry_error("engram.layer_rows", "expected unsigned integers"))?;
            expect_array_eq("engram.layer_rows", &got, &ENGRAM_NUM_EMBEDDINGS)?;
        }
        if let Some(rows) = ecfg.get("rows") {
            let got = rows
                .as_u64()
                .ok_or_else(|| geometry_error("engram.rows", "expected an unsigned integer"))?;
            if got != TABLE_ROWS {
                return Err(geometry_error(
                    "engram.rows",
                    format!("value {got} does not match the supported value {TABLE_ROWS}"),
                ));
            }
        }
        if let Some(width) = ecfg.get("row_width") {
            let got = width.as_u64().ok_or_else(|| {
                geometry_error("engram.row_width", "expected an unsigned integer")
            })?;
            if got != ENGRAM_ROW_WIDTH as u64 {
                return Err(geometry_error(
                    "engram.row_width",
                    format!("value {got} does not match the supported value {ENGRAM_ROW_WIDTH}"),
                ));
            }
        }
        if let Some(format) = ecfg.get("format").and_then(|v| v.as_str()) {
            if format != "gguf_iq4_nl" {
                return Err(geometry_error(
                    "engram.format",
                    format!("format '{format}' is not gguf_iq4_nl"),
                ));
            }
        }
        if let Some(arch) = ecfg
            .get("architectures")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
        {
            if arch != "DeepseekV41EngramTable" {
                return Err(geometry_error(
                    "engram.architectures",
                    format!("architecture '{arch}' is not DeepseekV41EngramTable"),
                ));
            }
        }
        geom.table_sha256 = ecfg
            .get("table_sha256")
            .and_then(|v| v.as_str())
            .map(str::to_string);
    }

    // DSpark component (mapped but inert in this build).
    if let Some(dspark) = file.component("dspark") {
        let dcfg = dspark
            .config
            .as_ref()
            .ok_or_else(|| geometry_error("components.dspark", "missing dspark config"))?;
        let darch = first_architecture(dcfg, "architectures")?;
        if darch != "DeepseekV41DSpark" {
            return Err(geometry_error(
                "dspark.architectures",
                format!("architecture '{darch}' is not DeepseekV41DSpark"),
            ));
        }
        let dmt = dcfg
            .get("model_type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| geometry_error("dspark.model_type", "missing field"))?;
        if dmt != "deepseek_v41_dspark" {
            return Err(geometry_error(
                "dspark.model_type",
                format!("model_type '{dmt}' is not deepseek_v41_dspark"),
            ));
        }
        cfg_u64(dcfg, "num_hidden_layers", DSPARK_LAYERS as u64)?;
        cfg_u64(dcfg, "block_size", DSPARK_BLOCK_SIZE as u64)?;
        cfg_u64(dcfg, "markov_rank", DSPARK_MARKOV_RANK as u64)?;
        cfg_u64(dcfg, "n_routed_experts", DSPARK_EXPERTS as u64)?;
        cfg_u64(dcfg, "num_experts_per_tok", DSPARK_EXPERTS_USED as u64)?;
        cfg_u64(dcfg, "noise_token_id", DSPARK_NOISE_TOKEN as u64)?;
        let targets = cfg_u64_array(dcfg, "target_layer_ids")?;
        let expected_targets: Vec<u64> = DSPARK_TARGET_LAYERS.iter().map(|&v| v as u64).collect();
        expect_array_eq("dspark.target_layer_ids", &targets, &expected_targets)?;
        geom.dspark_present = true;
    }
    Ok(geom)
}

// ---------------------------------------------------------------------------
// Tokenizer synthesis from embedded resources
// ---------------------------------------------------------------------------

fn resource_object_id(file: &LegacyV3File, component: &str, alias: &str) -> Option<String> {
    let comp = file.component(component)?;
    if let Some(id) = comp.resources.get(alias) {
        if let Some(Object::Resource(_)) = file.object(id) {
            return Some(id.clone());
        }
    }
    let prefix = format!("resource/{component}/");
    let suffix = format!("/{alias}");
    file.objects().iter().find_map(|o| match o {
        Object::Resource(r) if r.id.starts_with(&prefix) && r.id.ends_with(&suffix) => {
            Some(r.id.clone())
        }
        _ => None,
    })
}

fn read_component_resource(
    file: &LegacyV3File,
    component: &str,
    alias: &str,
    max_bytes: u64,
) -> Result<Option<Vec<u8>>, FormatError> {
    let Some(id) = resource_object_id(file, component, alias) else {
        return Ok(None);
    };
    file.read_resource(&id, max_bytes).map(Some)
}

fn tok_invalid(file: &LegacyV3File, detail: impl Into<String>) -> FormatError {
    FormatError::InvalidTokenizer {
        path: file.path().to_path_buf(),
        detail: detail.into(),
    }
}

fn token_at<'a>(tok: &'a SynthTokenizer, id: usize) -> Option<&'a str> {
    tok.metadata
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(id))
        .and_then(|v| v.as_str())
}

/// Synthesize GGUF tokenizer metadata from the text component's embedded
/// tokenizer resources and validate the DeepSeek-V4.1 tokenizer contract.
pub fn synthesize_deepseek_v41_tokenizer(
    file: &LegacyV3File,
) -> Result<(SynthTokenizer, Vec<String>), FormatError> {
    if file.component("text").is_none() {
        return Err(layout(
            "container has no text component for tokenizer resources",
        ));
    }
    let tokenizer_json =
        read_component_resource(file, "text", "tokenizer.json", MAX_TOKENIZER_JSON_BYTES)?;
    let tokenizer_config = read_component_resource(
        file,
        "text",
        "tokenizer_config.json",
        MAX_TOKENIZER_AUX_BYTES,
    )?;
    let chat_template =
        read_component_resource(file, "text", "chat_template.jinja", MAX_TOKENIZER_AUX_BYTES)?;
    if tokenizer_json.is_none() {
        return Err(FormatError::NotLoadable {
            format: "legacy_v3".into(),
            reason: "text component has no embedded tokenizer.json resource".into(),
            hint: Some(
                "the deepseek_v41 adapter reads the tokenizer from the container's embedded resources"
                    .into(),
            ),
        });
    }
    if tokenizer_config.is_none() {
        return Err(tok_invalid(
            file,
            "text component has no embedded tokenizer_config.json resource",
        ));
    }
    let resources = TokenizerResources {
        tokenizer_json: tokenizer_json.as_deref(),
        tokenizer_model: None,
        tokenizer_config: tokenizer_config.as_deref(),
        added_tokens: None,
        // generation_config.json only repeats eos 1; explicit ids below win.
        generation_config: None,
        chat_template_jinja: chat_template.as_deref(),
        allow_ignore_merges: true,
    };
    let ids = TokenizerIds {
        bos_token_id: Some(BOS_TOKEN),
        eos_token_ids: vec![EOS_TOKEN],
        pad_token_id: Some(PAD_TOKEN),
    };
    let mut tok = synthesize_tokenizer_from_resources(file.path(), &resources, &ids)?;
    let warnings = std::mem::take(&mut tok.warnings);
    tok.metadata.insert(
        "tokenizer.ggml.clean_spaces".to_string(),
        Value::Bool(false),
    );
    // tokenizer_config.json names EOS as pad_token; the model's explicit pad id
    // is 2 (<｜▁pad▁｜>).
    tok.metadata.insert(
        "tokenizer.ggml.padding_token_id".to_string(),
        Value::U32(PAD_TOKEN),
    );
    tok.metadata.insert(
        "tokenizer.ggml.bos_token_id".to_string(),
        Value::U32(BOS_TOKEN),
    );
    tok.metadata.insert(
        "tokenizer.ggml.eos_token_id".to_string(),
        Value::U32(EOS_TOKEN),
    );
    if tok.pre_type.as_deref() != Some("deepseek-v41") {
        return Err(tok_invalid(
            file,
            format!(
                "tokenizer pre-tokenizer is {:?}; deepseek_v41 requires \"deepseek-v41\"",
                tok.pre_type
            ),
        ));
    }
    if tok.vocab_size != VOCAB {
        return Err(tok_invalid(
            file,
            format!(
                "tokenizer vocabulary size {} does not match model vocab_size {VOCAB}",
                tok.vocab_size
            ),
        ));
    }
    let expect_u32 = |key: &str, expected: u32| -> Result<(), FormatError> {
        match tok.metadata.get(key) {
            Some(Value::U32(v)) if *v == expected => Ok(()),
            other => Err(tok_invalid(
                file,
                format!("expected {key} = {expected}, found {other:?}"),
            )),
        }
    };
    expect_u32("tokenizer.ggml.bos_token_id", BOS_TOKEN)?;
    expect_u32("tokenizer.ggml.eos_token_id", EOS_TOKEN)?;
    expect_u32("tokenizer.ggml.padding_token_id", PAD_TOKEN)?;
    for key in [
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
    ] {
        match tok.metadata.get(key) {
            Some(Value::Bool(false)) => {}
            other => {
                return Err(tok_invalid(
                    file,
                    format!("expected {key} = false, found {other:?}"),
                ))
            }
        }
    }
    match tok.metadata.get("tokenizer.ggml.model") {
        Some(Value::String(s)) if s == "gpt2" => {}
        other => {
            return Err(tok_invalid(
                file,
                format!("expected tokenizer.ggml.model = \"gpt2\", found {other:?}"),
            ))
        }
    }
    match tok.metadata.get("tokenizer.ggml.pre") {
        Some(Value::String(s)) if s == "deepseek-v41" => {}
        other => {
            return Err(tok_invalid(
                file,
                format!("expected tokenizer.ggml.pre = \"deepseek-v41\", found {other:?}"),
            ))
        }
    }
    let array_len = |key: &str| -> usize {
        tok.metadata
            .get(key)
            .and_then(|v| v.as_array())
            .map(<[Value]>::len)
            .unwrap_or(0)
    };
    let tokens_len = array_len("tokenizer.ggml.tokens");
    let types_len = array_len("tokenizer.ggml.token_type");
    let merges_len = array_len("tokenizer.ggml.merges");
    if tokens_len != VOCAB || types_len != VOCAB {
        return Err(tok_invalid(
            file,
            format!(
                "tokenizer has {tokens_len} tokens and {types_len} token types; expected {VOCAB}"
            ),
        ));
    }
    if merges_len != 127_741 {
        return Err(tok_invalid(
            file,
            format!("tokenizer has {merges_len} merges; expected 127741"),
        ));
    }
    if token_at(&tok, BOS_TOKEN as usize) != Some("<｜begin▁of▁sentence｜>")
        || token_at(&tok, EOS_TOKEN as usize) != Some("<｜end▁of▁sentence｜>")
        || token_at(&tok, PAD_TOKEN as usize) != Some("<｜▁pad▁｜>")
    {
        return Err(tok_invalid(
            file,
            format!(
                "special token ids 0..2 do not match the expected DeepSeek-V4.1 vocabulary: got {:?} {:?} {:?}",
                token_at(&tok, 0),
                token_at(&tok, 1),
                token_at(&tok, 2)
            ),
        ));
    }
    if token_at(&tok, 128_799) != Some("<｜System｜>")
        || token_at(&tok, 128_803) != Some("<｜User｜>")
        || token_at(&tok, 128_804) != Some("<｜Assistant｜>")
        || token_at(&tok, 128_821) != Some("<think>")
        || token_at(&tok, 128_822) != Some("</think>")
        || token_at(&tok, IMAGE_TOKEN as usize) != Some("<｜deepseek_image｜>")
    {
        return Err(tok_invalid(
            file,
            "added token ids 128799..129264 do not match the expected DeepSeek-V4.1 vocabulary",
        ));
    }
    // Added-token token types: special=true -> CONTROL, special=false ->
    // USER_DEFINED (e.g. <｜System｜>, <｜User｜>, <think>, DSML marker).
    let types = tok
        .metadata
        .get("tokenizer.ggml.token_type")
        .and_then(|v| v.as_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let type_of = |id: usize| -> Option<i64> {
        match types.get(id) {
            Some(Value::I32(v)) => Some(*v as i64),
            _ => None,
        }
    };
    if type_of(0) != Some(3)
        || type_of(1) != Some(3)
        || type_of(2) != Some(3)
        || type_of(128_000) != Some(3)
        || type_of(128_799) != Some(4)
        || type_of(128_803) != Some(4)
        || type_of(128_804) != Some(4)
        || type_of(128_817) != Some(4)
        || type_of(128_821) != Some(4)
        || type_of(128_822) != Some(4)
        || type_of(IMAGE_TOKEN as usize) != Some(4)
    {
        return Err(tok_invalid(
            file,
            "added token types do not match the expected CONTROL/USER_DEFINED split",
        ));
    }
    match tok.metadata.get("tokenizer.chat_template") {
        Some(Value::String(s)) if !s.is_empty() => {}
        _ => {
            return Err(tok_invalid(
                file,
                "text component has no embedded chat template (chat_template.jinja or tokenizer_config.json chat_template)",
            ))
        }
    }
    Ok((tok, warnings))
}

/// Validate the embedded `engram_token_map` resource: 129,280 little-endian
/// u32 compressed-token ids, each below the compressed vocabulary size.
/// Returns the resource object's absolute file offset and byte length.
pub fn validate_engram_token_map(
    file: &LegacyV3File,
    geom: &DeepSeekV41Geometry,
) -> Result<(u64, u64), FormatError> {
    let Some(id) = resource_object_id(file, "text", "engram_token_map") else {
        return Err(layout(
            "text component has no embedded 'engram_token_map' resource",
        ));
    };
    let Some(Object::Resource(obj)) = file.object(&id) else {
        return Err(layout(format!(
            "engram_token_map resource '{id}' is not a resource object"
        )));
    };
    let expected_bytes = (VOCAB * 4) as u64;
    if obj.bytes != expected_bytes {
        return Err(corrupt(
            &obj.id,
            format!(
                "engram_token_map has {} bytes, expected {expected_bytes} ({VOCAB} u32 values)",
                obj.bytes
            ),
        ));
    }
    let raw = file.read_resource(&id, expected_bytes)?;
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        let v = u32::from_le_bytes(chunk.try_into().expect("4 bytes"));
        if u64::from(v) >= ENGRAM_COMPRESSED_VOCAB {
            return Err(corrupt(
                &obj.id,
                format!(
                    "engram_token_map[{i}] = {v} is outside the compressed vocabulary 0..{ENGRAM_COMPRESSED_VOCAB}"
                ),
            ));
        }
    }
    let _ = geom;
    Ok((obj.abs_offset, obj.bytes))
}

// ---------------------------------------------------------------------------
// Metadata synthesis
// ---------------------------------------------------------------------------

fn u32_array(values: &[u32]) -> Value {
    Value::Array {
        ty: 4,
        values: values.iter().map(|&v| Value::U32(v)).collect(),
    }
}

fn i32_array_from_u32(values: &[u32]) -> Value {
    Value::Array {
        ty: 5,
        values: values.iter().map(|&v| Value::I32(v as i32)).collect(),
    }
}

fn u64_array(values: &[u64]) -> Value {
    Value::Array {
        ty: 10,
        values: values.iter().map(|&v| Value::U64(v)).collect(),
    }
}

fn f32_array(values: &[f32]) -> Value {
    Value::Array {
        ty: 6,
        values: values.iter().map(|&v| Value::F32(v)).collect(),
    }
}

/// Build the complete GGUF metadata map expected by `DeepSeekV41Config`.
pub fn deepseek_v41_metadata(
    geom: &DeepSeekV41Geometry,
    tok: &SynthTokenizer,
    table_attached: bool,
    hot_profile: bool,
) -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    let p = |s: &str| format!("deepseek_v41.{s}");
    m.insert("general.architecture".into(), Value::String(ARCH.into()));
    m.insert("general.type".into(), Value::String("model".into()));
    m.insert("general.name".into(), Value::String(geom.name.clone()));
    m.insert(
        "general.source_format".into(),
        Value::String("legacy_v3".into()),
    );
    m.insert(p("block_count"), Value::U32(BLOCK_COUNT as u32));
    m.insert(p("context_length"), Value::U32(CONTEXT_LENGTH as u32));
    m.insert(p("embedding_length"), Value::U32(HIDDEN as u32));
    m.insert(p("vocab_size"), Value::U32(VOCAB as u32));
    m.insert(p("attention.head_count"), Value::U32(HEAD_COUNT as u32));
    m.insert(
        p("attention.head_count_kv"),
        Value::U32(HEAD_COUNT_KV as u32),
    );
    m.insert(p("attention.key_length"), Value::U32(HEAD_DIM as u32));
    m.insert(p("attention.value_length"), Value::U32(HEAD_DIM as u32));
    m.insert(p("rope.dimension_count"), Value::U32(ROPE_DIM as u32));
    m.insert(p("rope.freq_base"), Value::F32(geom.rope_theta));
    m.insert(p("rope.scaling.type"), Value::String("yarn".to_string()));
    m.insert(p("rope.scaling.factor"), Value::F32(geom.rope_factor));
    m.insert(
        p("rope.scaling.original_context_length"),
        Value::U32(geom.orig_max_pos as u32),
    );
    m.insert(p("rope.scaling.yarn_beta_fast"), Value::F32(geom.beta_fast));
    m.insert(p("rope.scaling.yarn_beta_slow"), Value::F32(geom.beta_slow));
    m.insert(
        p("attention.compress_rope_freq_base"),
        Value::F32(geom.compress_rope_theta),
    );
    m.insert(
        p("attention.layer_norm_rms_epsilon"),
        Value::F32(geom.rms_eps),
    );
    m.insert(
        p("attention.sliding_window"),
        Value::U32(SLIDING_WINDOW as u32),
    );
    m.insert(
        p("attention.compress_ratios"),
        i32_array_from_u32(&geom.compress_ratios),
    );
    m.insert(
        p("kv_source_layer_ids"),
        u32_array(
            &geom
                .kv_source_layers
                .iter()
                .map(|&v| v as u32)
                .collect::<Vec<_>>(),
        ),
    );
    m.insert(
        p("index_source_layer_ids"),
        u32_array(
            &geom
                .index_source_layers
                .iter()
                .map(|&v| v as u32)
                .collect::<Vec<_>>(),
        ),
    );
    m.insert(
        p("attention.indexer.head_count"),
        Value::U32(INDEX_HEADS as u32),
    );
    m.insert(
        p("attention.indexer.key_length"),
        Value::U32(INDEX_HEAD_DIM as u32),
    );
    m.insert(p("attention.indexer.top_k"), Value::U32(INDEX_TOPK as u32));
    m.insert(
        p("attention.candidate_block_size"),
        Value::U32(CANDIDATE_BLOCK_SIZE as u32),
    );
    m.insert(
        p("attention.candidate_topk_blocks"),
        Value::U32(CANDIDATE_TOPK_BLOCKS as u32),
    );
    m.insert(
        p("attention.candidate_source_layer_id"),
        Value::U32(geom.candidate_source_layer as u32),
    );
    m.insert(p("attention.q_lora_rank"), Value::U32(Q_LORA_RANK as u32));
    m.insert(
        p("attention.output_group_count"),
        Value::U32(O_GROUPS as u32),
    );
    m.insert(
        p("attention.output_lora_rank"),
        Value::U32(O_LORA_RANK as u32),
    );
    m.insert(p("expert_count"), Value::U32(EXPERT_COUNT as u32));
    m.insert(p("expert_used_count"), Value::U32(EXPERT_USED as u32));
    m.insert(
        p("expert_feed_forward_length"),
        Value::U32(MOE_INTER as u32),
    );
    m.insert(p("expert_shared_count"), Value::U32(1));
    // 4 = sqrt-softplus scoring.
    m.insert(p("expert_gating_func"), Value::U32(4));
    m.insert(p("expert_weights_norm"), Value::Bool(true));
    m.insert(p("expert_weights_scale"), Value::F32(geom.routed_scale));
    m.insert(
        p("swiglu_clamp_exp"),
        f32_array(&[geom.swiglu_limit; BLOCK_COUNT]),
    );
    m.insert(
        p("swiglu_clamp_shexp"),
        f32_array(&[geom.swiglu_limit; BLOCK_COUNT]),
    );
    m.insert(p("hyper_connection.count"), Value::U32(HC_MULT as u32));
    m.insert(
        p("hyper_connection.sinkhorn_iterations"),
        Value::U32(HC_ITERS as u32),
    );
    m.insert(p("hyper_connection.epsilon"), Value::F32(geom.hc_eps));
    m.insert(
        p("engram_layer_ids"),
        u32_array(
            &geom
                .engram_layers
                .iter()
                .map(|&v| v as u32)
                .collect::<Vec<_>>(),
        ),
    );
    m.insert(
        p("engram_num_embeddings"),
        u64_array(&geom.engram_num_embeddings),
    );
    m.insert(
        p("engram_max_ngram_size"),
        Value::U32(ENGRAM_MAX_NGRAM as u32),
    );
    m.insert(p("engram_n_heads"), Value::U32(ENGRAM_HEADS as u32));
    m.insert(p("engram_head_dim"), Value::U32(ENGRAM_HEAD_DIM as u32));
    m.insert(p("engram_pad_token_id"), Value::U32(ENGRAM_PAD_ID as u32));
    m.insert(
        p("engram_compressed_vocab_size"),
        Value::U32(ENGRAM_COMPRESSED_VOCAB as u32),
    );
    m.insert(p("engram.multipliers"), u64_array(&geom.engram_multipliers));
    m.insert(p("engram.primes"), u64_array(&geom.engram_primes));
    m.insert(p("engram.offsets"), u64_array(&geom.engram_offsets));
    m.insert(p("engram.table_rows"), Value::U64(geom.table_rows));
    m.insert(p("engram.hot_profile"), Value::Bool(hot_profile));

    if geom.dspark_present {
        m.insert(p("dspark.present"), Value::Bool(true));
        m.insert(p("dspark.block_count"), Value::U32(DSPARK_LAYERS as u32));
        m.insert(
            p("dspark.block_size"),
            Value::U32(geom.dspark_block_size as u32),
        );
        m.insert(
            p("dspark.markov_rank"),
            Value::U32(geom.dspark_markov_rank as u32),
        );
        m.insert(
            p("dspark.expert_count"),
            Value::U32(geom.dspark_experts as u32),
        );
        m.insert(
            p("dspark.expert_used_count"),
            Value::U32(geom.dspark_experts_used as u32),
        );
        m.insert(
            p("dspark.noise_token_id"),
            Value::U32(geom.dspark_noise_token),
        );
        m.insert(
            p("dspark.target_layer_ids"),
            u32_array(
                &geom
                    .dspark_target_layers
                    .iter()
                    .map(|&v| v as u32)
                    .collect::<Vec<_>>(),
            ),
        );
    }
    m.insert(p("table_attached"), Value::Bool(table_attached));
    for (k, v) in &tok.metadata {
        m.insert(k.clone(), v.clone());
    }
    m
}

// ---------------------------------------------------------------------------
// Expected tensor inventory (mirrors DeepSeekV41Config::validate_tensors)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum TypeRule {
    Exact(GgmlType),
    OneOf(&'static [GgmlType]),
}

const ROUTED_EXPERT_TYPES: &[GgmlType] = &[GgmlType::IQ1_M, GgmlType::IQ2_XXS, GgmlType::IQ2_XS];

fn output_b_type(layer: usize) -> GgmlType {
    if layer < 32 {
        GgmlType::Q8_0
    } else {
        GgmlType::Q5_K
    }
}

fn shared_down_type(layer: usize) -> GgmlType {
    if layer < 10 {
        GgmlType::Q5_K
    } else {
        GgmlType::Q8_0
    }
}

fn expected_text_tensors(out: &mut BTreeMap<String, (Vec<u64>, TypeRule)>) {
    let hidden = HIDDEN as u64;
    let vocab = VOCAB as u64;
    let f32t = TypeRule::Exact(GgmlType::F32);
    let mut add = |name: String, dims: Vec<u64>, rule: TypeRule| {
        out.insert(name, (dims, rule));
    };
    add(
        "token_embd.weight".into(),
        vec![hidden, vocab],
        TypeRule::Exact(GgmlType::Q5_K),
    );
    add(
        "output.weight".into(),
        vec![hidden, vocab],
        TypeRule::Exact(GgmlType::Q5_K),
    );
    add("output_norm.weight".into(), vec![hidden], f32t);
    for layer in 0..BLOCK_COUNT {
        let p = |s: &str| format!("blk.{layer}.{s}");
        add(p("attn_norm.weight"), vec![hidden], f32t);
        add(p("ffn_norm.weight"), vec![hidden], f32t);
        add(
            p("hc_attn_fn.weight"),
            vec![
                (HC_MULT * HIDDEN) as u64,
                (2 + HC_MULT) as u64 * HC_MULT as u64,
            ],
            f32t,
        );
        add(p("hc_attn_base.weight"), vec![24], f32t);
        add(p("hc_attn_scale.weight"), vec![3], f32t);
        add(
            p("hc_ffn_fn.weight"),
            vec![(HC_MULT * HIDDEN) as u64, 24],
            f32t,
        );
        add(p("hc_ffn_base.weight"), vec![24], f32t);
        add(p("hc_ffn_scale.weight"), vec![3], f32t);
        add(
            p("attn_q_a.weight"),
            vec![hidden, Q_LORA_RANK as u64],
            TypeRule::Exact(GgmlType::Q8_0),
        );
        add(
            p("attn_kv.weight"),
            vec![hidden, HEAD_DIM as u64],
            TypeRule::Exact(GgmlType::Q8_0),
        );
        add(p("attn_q_a_norm.weight"), vec![Q_LORA_RANK as u64], f32t);
        add(p("attn_kv_a_norm.weight"), vec![HEAD_DIM as u64], f32t);
        add(
            p("attn_q_b.weight"),
            vec![Q_LORA_RANK as u64, (HEAD_COUNT * HEAD_DIM) as u64],
            TypeRule::Exact(GgmlType::Q5_K),
        );
        add(
            p("attn_output_a.weight"),
            vec![
                (HEAD_COUNT * HEAD_DIM / O_GROUPS) as u64,
                (O_GROUPS * O_LORA_RANK) as u64,
            ],
            TypeRule::Exact(GgmlType::Q5_K),
        );
        add(
            p("attn_output_b.weight"),
            vec![(O_GROUPS * O_LORA_RANK) as u64, hidden],
            TypeRule::Exact(output_b_type(layer)),
        );
        add(p("attn_sinks.weight"), vec![HEAD_COUNT as u64], f32t);
        add(
            p("ffn_gate_inp.weight"),
            vec![hidden, EXPERT_COUNT as u64],
            f32t,
        );
        add(p("exp_probs_b.bias"), vec![EXPERT_COUNT as u64], f32t);
        add(
            p("ffn_gate_up_exps.weight"),
            vec![hidden, (2 * MOE_INTER) as u64, EXPERT_COUNT as u64],
            TypeRule::OneOf(ROUTED_EXPERT_TYPES),
        );
        add(
            p("ffn_down_exps.weight"),
            vec![MOE_INTER as u64, hidden, EXPERT_COUNT as u64],
            TypeRule::OneOf(ROUTED_EXPERT_TYPES),
        );
        add(
            p("ffn_gate_shexp.weight"),
            vec![hidden, MOE_INTER as u64],
            TypeRule::Exact(GgmlType::Q5_K),
        );
        add(
            p("ffn_up_shexp.weight"),
            vec![hidden, MOE_INTER as u64],
            TypeRule::Exact(GgmlType::Q5_K),
        );
        add(
            p("ffn_down_shexp.weight"),
            vec![MOE_INTER as u64, hidden],
            TypeRule::Exact(shared_down_type(layer)),
        );
        if KV_SOURCE_LAYERS.contains(&layer) {
            add(
                p("attn_compressor_kv.weight"),
                vec![hidden, HEAD_DIM as u64],
                f32t,
            );
            add(
                p("attn_compressor_norm.weight"),
                vec![HEAD_DIM as u64],
                f32t,
            );
            if COMPRESS_RATIOS[layer] > 1 {
                add(
                    p("attn_compressor_gate.weight"),
                    vec![hidden, HEAD_DIM as u64],
                    f32t,
                );
            }
        }
        if INDEX_SOURCE_LAYERS.contains(&layer) {
            add(
                p("indexer.attn_q_b.weight"),
                vec![Q_LORA_RANK as u64, (INDEX_HEADS * INDEX_HEAD_DIM) as u64],
                f32t,
            );
            add(
                p("indexer.proj.weight"),
                vec![hidden, INDEX_HEADS as u64],
                f32t,
            );
            if KV_SOURCE_LAYERS.contains(&layer) {
                add(
                    p("indexer.attn_k.weight"),
                    vec![HEAD_DIM as u64, INDEX_HEAD_DIM as u64],
                    f32t,
                );
                add(
                    p("indexer.k_norm.weight"),
                    vec![INDEX_HEAD_DIM as u64],
                    f32t,
                );
            }
        }
        if ENGRAM_LAYERS.contains(&layer) {
            add(
                p("engram_kv.weight"),
                vec![
                    ((ENGRAM_MAX_NGRAM - 1) * ENGRAM_HEADS * ENGRAM_HEAD_DIM) as u64,
                    ((HC_MULT + 1) * HIDDEN) as u64,
                ],
                TypeRule::Exact(GgmlType::Q5_K),
            );
            add(p("engram_gate.weight"), vec![hidden, HC_MULT as u64], f32t);
        }
    }
}

fn expected_dspark_tensors(out: &mut BTreeMap<String, (Vec<u64>, TypeRule)>) {
    let hidden = HIDDEN as u64;
    let vocab = VOCAB as u64;
    let f32t = TypeRule::Exact(GgmlType::F32);
    let q8 = TypeRule::Exact(GgmlType::Q8_0);
    let mxfp4 = TypeRule::Exact(GgmlType::MXFP4);
    let mut add = |name: String, dims: Vec<u64>, rule: TypeRule| {
        out.insert(name, (dims, rule));
    };
    add(
        "dspark.fc.weight".into(),
        vec![(DSPARK_LAYERS * HIDDEN) as u64, hidden],
        q8,
    );
    add("dspark.tap_norm.weight".into(), vec![hidden], f32t);
    add("dspark.final_norm.weight".into(), vec![hidden], f32t);
    add(
        "dspark.confidence.weight".into(),
        vec![(hidden + DSPARK_MARKOV_RANK as u64)],
        f32t,
    );
    add(
        "dspark.markov_embed.weight".into(),
        vec![DSPARK_MARKOV_RANK as u64, vocab],
        TypeRule::Exact(GgmlType::BF16),
    );
    add(
        "dspark.markov_head.weight".into(),
        vec![DSPARK_MARKOV_RANK as u64, vocab],
        TypeRule::Exact(GgmlType::BF16),
    );
    for b in 0..DSPARK_LAYERS {
        let p = |s: &str| format!("dspark.blk.{b}.{s}");
        add(p("attn_norm.weight"), vec![hidden], f32t);
        add(p("ffn_norm.weight"), vec![hidden], f32t);
        add(
            p("hc_attn_fn.weight"),
            vec![(HC_MULT * HIDDEN) as u64, 24],
            f32t,
        );
        add(p("hc_attn_base.weight"), vec![24], f32t);
        add(p("hc_attn_scale.weight"), vec![3], f32t);
        add(
            p("hc_ffn_fn.weight"),
            vec![(HC_MULT * HIDDEN) as u64, 24],
            f32t,
        );
        add(p("hc_ffn_base.weight"), vec![24], f32t);
        add(p("hc_ffn_scale.weight"), vec![3], f32t);
        add(p("attn_q_a.weight"), vec![hidden, Q_LORA_RANK as u64], q8);
        add(p("attn_kv.weight"), vec![hidden, HEAD_DIM as u64], q8);
        add(p("attn_q_a_norm.weight"), vec![Q_LORA_RANK as u64], f32t);
        add(p("attn_kv_a_norm.weight"), vec![HEAD_DIM as u64], f32t);
        add(
            p("attn_q_b.weight"),
            vec![Q_LORA_RANK as u64, (HEAD_COUNT * HEAD_DIM) as u64],
            q8,
        );
        add(
            p("attn_output_a.weight"),
            vec![
                (HEAD_COUNT * HEAD_DIM / O_GROUPS) as u64,
                (O_GROUPS * O_LORA_RANK) as u64,
            ],
            q8,
        );
        add(
            p("attn_output_b.weight"),
            vec![(O_GROUPS * O_LORA_RANK) as u64, hidden],
            q8,
        );
        add(p("attn_sinks.weight"), vec![HEAD_COUNT as u64], f32t);
        add(
            p("ffn_gate_inp.weight"),
            vec![hidden, DSPARK_EXPERTS as u64],
            f32t,
        );
        add(p("exp_probs_b.bias"), vec![DSPARK_EXPERTS as u64], f32t);
        add(
            p("ffn_gate_up_exps.weight"),
            vec![hidden, (2 * MOE_INTER) as u64, DSPARK_EXPERTS as u64],
            mxfp4,
        );
        add(
            p("ffn_down_exps.weight"),
            vec![MOE_INTER as u64, hidden, DSPARK_EXPERTS as u64],
            mxfp4,
        );
        add(
            p("ffn_gate_shexp.weight"),
            vec![hidden, MOE_INTER as u64],
            q8,
        );
        add(p("ffn_up_shexp.weight"), vec![hidden, MOE_INTER as u64], q8);
        add(
            p("ffn_down_shexp.weight"),
            vec![MOE_INTER as u64, hidden],
            q8,
        );
    }
}

fn expected_deepseek_tensors(
    table_attached: bool,
    dspark_present: bool,
) -> BTreeMap<String, (Vec<u64>, TypeRule)> {
    let mut out = BTreeMap::new();
    expected_text_tensors(&mut out);
    let f32t = TypeRule::Exact(GgmlType::F32);
    out.insert(
        "engram_token_map".to_string(),
        (vec![VOCAB as u64], TypeRule::Exact(GgmlType::I32)),
    );
    if table_attached {
        out.insert(
            "engram_table.weight".to_string(),
            (
                vec![ENGRAM_HEAD_DIM as u64, TABLE_ROWS],
                TypeRule::Exact(GgmlType::IQ4_NL),
            ),
        );
    }
    if dspark_present {
        expected_dspark_tensors(&mut out);
    }
    let _ = f32t;
    out
}

/// Validate a mapped DeepSeek-V4.1 plan against the canonical inventory.
pub fn validate_plan(
    plan: &[PlannedTensor],
    table_attached: bool,
    dspark_present: bool,
) -> Result<(), FormatError> {
    let expected = expected_deepseek_tensors(table_attached, dspark_present);
    let expected_count = TEXT_BINDINGS
        + 1
        + usize::from(table_attached)
        + if dspark_present { DSPARK_BINDINGS } else { 0 };
    if expected.len() != expected_count {
        debug_assert_eq!(expected.len(), expected_count);
    }
    if plan.len() != expected.len() {
        return Err(layout(format!(
            "legacy v3 DeepSeek adapter produced {} tensors; expected {} for the deepseek_v41 layout",
            plan.len(),
            expected.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for t in plan {
        let Some((dims, rule)) = expected.get(&t.name) else {
            return Err(layout(format!(
                "legacy v3 DeepSeek adapter produced unexpected tensor '{}'",
                t.name
            )));
        };
        if t.dims != *dims {
            return Err(layout(format!(
                "legacy v3 DeepSeek adapter produced tensor '{}' with shape {:?}, expected {dims:?}",
                t.name, t.dims
            )));
        }
        let ok = match rule {
            TypeRule::Exact(ty) => t.ty == *ty,
            TypeRule::OneOf(tys) => tys.contains(&t.ty),
        };
        if !ok {
            return Err(layout(format!(
                "legacy v3 DeepSeek adapter produced tensor '{}' with type {}, which deepseek_v41 does not accept",
                t.name,
                t.ty.name()
            )));
        }
        if !t.ty.is_supported() {
            return Err(layout(format!(
                "tensor '{}' uses unsupported type {}",
                t.name,
                t.ty.name()
            )));
        }
        if t.source_ty != t.ty || t.data.is_copy() {
            return Err(layout(format!(
                "tensor '{}' must be a zero-copy range over the container backings",
                t.name
            )));
        }
        let byte_len = tensor_byte_len(t.ty, t.numel)
            .map_err(|e| corrupt(&t.name, format!("invalid mapped byte size: {e}")))?;
        if byte_len != t.byte_len {
            return Err(corrupt(
                &t.name,
                format!(
                    "mapped byte length {} does not match {byte_len}",
                    t.byte_len
                ),
            ));
        }
        if !seen.insert(t.name.as_str()) {
            return Err(layout(format!(
                "legacy v3 DeepSeek adapter produced duplicate tensor '{}'",
                t.name
            )));
        }
    }
    if seen.len() != expected.len() {
        let missing: Vec<&String> = expected
            .keys()
            .filter(|name| !seen.contains(name.as_str()))
            .collect();
        let listed: Vec<&str> = missing.iter().take(5).map(|s| s.as_str()).collect();
        return Err(layout(format!(
            "legacy v3 DeepSeek adapter is missing {} expected tensor(s): {}",
            missing.len(),
            listed.join(", ")
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Binding -> GGUF plan mapping
// ---------------------------------------------------------------------------

struct Mapper<'a> {
    file: &'a LegacyV3File,
    geom: &'a DeepSeekV41Geometry,
    table: Option<&'a EngramCompanionInfo>,
    token_map_range: (u64, u64),
    tensors: Vec<PlannedTensor>,
    names: BTreeSet<String>,
    used: BTreeSet<String>,
    warnings: Vec<String>,
}

fn check_shape(s: &ResolvedBinding, expected: &[u64], what: &str) -> Result<(), FormatError> {
    if s.shape.as_slice() != expected {
        return Err(layout(format!(
            "binding '{what}' has shape {:?}, expected {expected:?}",
            s.shape
        )));
    }
    Ok(())
}

fn check_vector(s: &ResolvedBinding, len: u64, what: &str) -> Result<(), FormatError> {
    let ok = s.shape.as_slice() == [len] || s.shape.as_slice() == [1, len];
    if !ok {
        return Err(layout(format!(
            "binding '{what}' has shape {:?}, expected a {len}-element vector",
            s.shape
        )));
    }
    Ok(())
}

fn check_ty(s: &ResolvedBinding, ty: GgmlType, what: &str) -> Result<(), FormatError> {
    if s.ty != ty {
        return Err(layout(format!(
            "binding '{what}' stores {}, expected {}",
            s.ty.name(),
            ty.name()
        )));
    }
    Ok(())
}

fn check_full(s: &ResolvedBinding, what: &str) -> Result<(), FormatError> {
    if !s.full_object {
        return Err(layout(format!(
            "binding '{what}' must reference a whole object"
        )));
    }
    Ok(())
}

/// Verify that `s` covers the expected slice `[elem_start, elem_start + elem_count)`
/// of a tensor object with the expected full-object shape and type.
fn check_slice(
    s: &ResolvedBinding,
    obj: &TensorObject,
    ty: GgmlType,
    obj_shape: &[u64],
    shape: &[u64],
    elem_start: u64,
    what: &str,
) -> Result<(), FormatError> {
    check_ty(s, ty, what)?;
    if obj.ty != ty || obj.shape.as_slice() != obj_shape {
        return Err(layout(format!(
            "binding '{what}' source object '{}' is {} x {:?}, expected {} x {obj_shape:?}",
            obj.id,
            obj.ty.name(),
            obj.shape,
            ty.name()
        )));
    }
    check_shape(s, shape, what)?;
    let elem_count = product(shape, what)?;
    if s.elem_start != elem_start || s.elem_count != elem_count {
        return Err(layout(format!(
            "binding '{what}' covers elements {}..{}, expected {elem_start}..{}",
            s.elem_start,
            s.elem_start + s.elem_count,
            elem_start + elem_count
        )));
    }
    Ok(())
}

impl<'a> Mapper<'a> {
    fn new(
        file: &'a LegacyV3File,
        geom: &'a DeepSeekV41Geometry,
        table: Option<&'a EngramCompanionInfo>,
        token_map_range: (u64, u64),
    ) -> Self {
        Self {
            file,
            geom,
            table,
            token_map_range,
            tensors: Vec::with_capacity(1039),
            names: BTreeSet::new(),
            used: BTreeSet::new(),
            warnings: Vec::new(),
        }
    }

    fn slice(&mut self, name: &str) -> Result<ResolvedBinding, FormatError> {
        let Some(binding) = self.file.binding(name) else {
            return Err(layout(format!(
                "legacy v3 container is missing required binding '{name}'"
            )));
        };
        self.used.insert(name.to_string());
        self.file.resolve(binding)
    }

    fn object_tensor(&self, s: &ResolvedBinding) -> &'a TensorObject {
        match &self.file.objects()[s.object_index] {
            Object::Tensor(t) => t,
            Object::Resource(_) => unreachable!("validated bindings reference tensor objects"),
        }
    }

    fn add_range(
        &mut self,
        name: &str,
        src: &str,
        s: &ResolvedBinding,
        source_ty: GgmlType,
        ty: GgmlType,
        dims: &[u64],
    ) -> Result<(), FormatError> {
        if source_ty != ty {
            return Err(layout(format!(
                "deepseek_v41 mapping is zero-copy; '{src}' cannot cast {source_ty} -> {ty} for '{name}'"
            )));
        }
        if !self.names.insert(name.to_string()) {
            return Err(layout(format!(
                "multiple legacy v3 bindings map to GGUF tensor '{name}' (latest: {src})"
            )));
        }
        let numel = product(dims, name)?;
        let byte_len = tensor_byte_len(ty, numel).map_err(|e| {
            layout(format!(
                "mapped tensor '{name}' shape {dims:?} is invalid for {}: {e}",
                ty.name()
            ))
        })?;
        if s.byte_len != byte_len {
            return Err(layout(format!(
                "binding '{src}' has {} bytes, expected {byte_len} for mapped tensor '{name}' {:?}",
                s.byte_len, dims
            )));
        }
        self.tensors.push(PlannedTensor {
            name: name.to_string(),
            dims: dims.to_vec(),
            ty,
            source_ty: ty,
            numel,
            byte_len,
            data: PlannedData::Range(ByteRange {
                shard: 0,
                offset: s.abs_offset,
                len: s.byte_len,
            }),
            source: src.to_string(),
        });
        Ok(())
    }

    fn add_virtual(
        &mut self,
        name: &str,
        dims: &[u64],
        ty: GgmlType,
        shard: usize,
        offset: u64,
        len: u64,
        source: &str,
    ) -> Result<(), FormatError> {
        if !self.names.insert(name.to_string()) {
            return Err(layout(format!(
                "multiple virtual tensors map to GGUF tensor '{name}'"
            )));
        }
        let numel = product(dims, name)?;
        let byte_len = tensor_byte_len(ty, numel).map_err(|e| {
            layout(format!(
                "mapped tensor '{name}' shape {dims:?} is invalid for {}: {e}",
                ty.name()
            ))
        })?;
        if len != byte_len {
            return Err(corrupt(
                name,
                format!("virtual range is {len} bytes, expected {byte_len}"),
            ));
        }
        self.tensors.push(PlannedTensor {
            name: name.to_string(),
            dims: dims.to_vec(),
            ty,
            source_ty: ty,
            numel,
            byte_len,
            data: PlannedData::Range(ByteRange { shard, offset, len }),
            source: source.to_string(),
        });
        Ok(())
    }

    fn whole_f32(
        &mut self,
        src: &str,
        shape: &[u64],
        dims: &[u64],
        out_name: &str,
    ) -> Result<(), FormatError> {
        let s = self.slice(src)?;
        check_shape(&s, shape, src)?;
        check_full(&s, src)?;
        check_ty(&s, GgmlType::F32, src)?;
        self.add_range(out_name, src, &s, GgmlType::F32, GgmlType::F32, dims)
    }

    /// Whole vector binding (shape `[n]` or `[1, n]`) -> F32 GGUF vector.
    fn vector_f32(
        &mut self,
        src: &str,
        len: u64,
        dims: &[u64],
        out_name: &str,
    ) -> Result<(), FormatError> {
        let s = self.slice(src)?;
        check_vector(&s, len, src)?;
        check_full(&s, src)?;
        check_ty(&s, GgmlType::F32, src)?;
        self.add_range(out_name, src, &s, GgmlType::F32, GgmlType::F32, dims)
    }

    fn whole_tensor(
        &mut self,
        src: &str,
        shape: &[u64],
        ty: GgmlType,
        dims: &[u64],
        out_name: &str,
    ) -> Result<(), FormatError> {
        let s = self.slice(src)?;
        check_shape(&s, shape, src)?;
        check_full(&s, src)?;
        check_ty(&s, ty, src)?;
        self.add_range(out_name, src, &s, ty, ty, dims)
    }

    fn whole_one_of(
        &mut self,
        src: &str,
        shape: &[u64],
        allowed: &[GgmlType],
        dims: &[u64],
        out_name: &str,
    ) -> Result<(), FormatError> {
        let s = self.slice(src)?;
        check_shape(&s, shape, src)?;
        check_full(&s, src)?;
        if !allowed.contains(&s.ty) {
            return Err(layout(format!(
                "binding '{src}' stores {}, expected one of {:?}",
                s.ty.name(),
                allowed.iter().map(|t| t.name()).collect::<Vec<_>>()
            )));
        }
        let ty = s.ty;
        self.add_range(out_name, src, &s, ty, ty, dims)
    }

    #[allow(clippy::too_many_arguments)]
    fn slice_tensor(
        &mut self,
        src: &str,
        ty: GgmlType,
        obj_shape: &[u64],
        slice_shape: &[u64],
        elem_start: u64,
        dims: &[u64],
        out_name: &str,
    ) -> Result<(), FormatError> {
        let s = self.slice(src)?;
        if s.full_object {
            return Err(layout(format!(
                "binding '{src}' must be a row slice of its fused object, not the whole object"
            )));
        }
        let obj = self.object_tensor(&s);
        check_slice(&s, obj, ty, obj_shape, slice_shape, elem_start, src)?;
        self.add_range(out_name, src, &s, ty, ty, dims)
    }

    fn map_globals(&mut self) -> Result<(), FormatError> {
        let hidden = HIDDEN as u64;
        let vocab = VOCAB as u64;
        self.whole_tensor(
            "text/token_embedding",
            &[vocab, hidden],
            GgmlType::Q5_K,
            &[hidden, vocab],
            "token_embd.weight",
        )?;
        self.whole_tensor(
            "text/output_head",
            &[vocab, hidden],
            GgmlType::Q5_K,
            &[hidden, vocab],
            "output.weight",
        )?;
        self.vector_f32("text/final_norm", hidden, &[hidden], "output_norm.weight")?;
        // Virtual Engram token map over the main container's resource bytes.
        let (tok_off, tok_len) = self.token_map_range;
        self.add_virtual(
            "engram_token_map",
            &[vocab],
            GgmlType::I32,
            0,
            tok_off,
            tok_len,
            "text:engram_token_map",
        )?;
        if let Some(table) = self.table {
            self.add_virtual(
                "engram_table.weight",
                &[ENGRAM_HEAD_DIM as u64, table.rows],
                GgmlType::IQ4_NL,
                1,
                table.table_abs_offset,
                table.table_bytes,
                "engram:engram/table",
            )?;
        }
        Ok(())
    }

    fn map_hc(
        &mut self,
        prefix: &str,
        out: &dyn Fn(&str) -> String,
        tag: &str,
        out_tag: &str,
    ) -> Result<(), FormatError> {
        let width = (HC_MULT * HIDDEN) as u64;
        let mixes = ((2 + HC_MULT) * HC_MULT) as u64;
        let fn_name = format!("{prefix}/{tag}/fn");
        let s = self.slice(&fn_name)?;
        check_shape(&s, &[mixes, width], &fn_name)?;
        check_full(&s, &fn_name)?;
        check_ty(&s, GgmlType::F32, &fn_name)?;
        self.add_range(
            &out(&format!("{out_tag}_fn.weight")),
            &fn_name,
            &s,
            GgmlType::F32,
            GgmlType::F32,
            &[width, mixes],
        )?;
        let base_name = format!("{prefix}/{tag}/base");
        let s = self.slice(&base_name)?;
        check_vector(&s, mixes, &base_name)?;
        check_full(&s, &base_name)?;
        check_ty(&s, GgmlType::F32, &base_name)?;
        self.add_range(
            &out(&format!("{out_tag}_base.weight")),
            &base_name,
            &s,
            GgmlType::F32,
            GgmlType::F32,
            &[mixes],
        )?;
        let scale_name = format!("{prefix}/{tag}/scale");
        let s = self.slice(&scale_name)?;
        check_vector(&s, 3, &scale_name)?;
        check_full(&s, &scale_name)?;
        check_ty(&s, GgmlType::F32, &scale_name)?;
        self.add_range(
            &out(&format!("{out_tag}_scale.weight")),
            &scale_name,
            &s,
            GgmlType::F32,
            GgmlType::F32,
            &[3],
        )?;
        Ok(())
    }

    fn map_layer(
        &mut self,
        layer: usize,
        prefix: &str,
        out_prefix: &str,
    ) -> Result<(), FormatError> {
        let out = |suffix: &str| format!("{out_prefix}.{suffix}");
        let hidden = HIDDEN as u64;
        let q_rows = (HEAD_COUNT * HEAD_DIM) as u64;
        let o_lora = O_LORA_RANK as u64;
        let o_groups = O_GROUPS as u64;
        let o_head_in = (HEAD_COUNT * HEAD_DIM / O_GROUPS) as u64;

        // Norms.
        let s = self.slice(&format!("{prefix}/attention_norm"))?;
        check_shape(&s, &[hidden], &format!("{prefix}/attention_norm"))?;
        check_full(&s, &format!("{prefix}/attention_norm"))?;
        check_ty(&s, GgmlType::F32, &format!("{prefix}/attention_norm"))?;
        self.add_range(
            &out("attn_norm.weight"),
            &format!("{prefix}/attention_norm"),
            &s,
            GgmlType::F32,
            GgmlType::F32,
            &[hidden],
        )?;
        let s = self.slice(&format!("{prefix}/ffn_norm"))?;
        check_shape(&s, &[hidden], &format!("{prefix}/ffn_norm"))?;
        check_full(&s, &format!("{prefix}/ffn_norm"))?;
        check_ty(&s, GgmlType::F32, &format!("{prefix}/ffn_norm"))?;
        self.add_range(
            &out("ffn_norm.weight"),
            &format!("{prefix}/ffn_norm"),
            &s,
            GgmlType::F32,
            GgmlType::F32,
            &[hidden],
        )?;

        // Hyper-connections.
        self.map_hc(prefix, &out, "hc_attention", "hc_attn")?;
        self.map_hc(prefix, &out, "hc_ffn", "hc_ffn")?;

        // Attention.
        let qa = format!("{prefix}/attention/query_a");
        let s = self.slice(&qa)?;
        if s.full_object {
            return Err(layout(format!(
                "binding '{qa}' must be the query_a row slice"
            )));
        }
        let obj_shape = [1792u64, hidden];
        check_slice(
            &s,
            self.object_tensor(&s),
            GgmlType::Q8_0,
            &obj_shape,
            &[Q_LORA_RANK as u64, hidden],
            0,
            &qa,
        )?;
        self.add_range(
            &out("attn_q_a.weight"),
            &qa,
            &s,
            GgmlType::Q8_0,
            GgmlType::Q8_0,
            &[hidden, Q_LORA_RANK as u64],
        )?;

        let kv = format!("{prefix}/attention/kv");
        let s = self.slice(&kv)?;
        if s.full_object {
            return Err(layout(format!("binding '{kv}' must be the kv row slice")));
        }
        check_slice(
            &s,
            self.object_tensor(&s),
            GgmlType::Q8_0,
            &obj_shape,
            &[HEAD_DIM as u64, hidden],
            (Q_LORA_RANK * HIDDEN) as u64,
            &kv,
        )?;
        self.add_range(
            &out("attn_kv.weight"),
            &kv,
            &s,
            GgmlType::Q8_0,
            GgmlType::Q8_0,
            &[hidden, HEAD_DIM as u64],
        )?;

        self.vector_f32(
            &format!("{prefix}/attention/query_a_norm"),
            Q_LORA_RANK as u64,
            &[Q_LORA_RANK as u64],
            &out("attn_q_a_norm.weight"),
        )?;
        self.vector_f32(
            &format!("{prefix}/attention/kv_norm"),
            HEAD_DIM as u64,
            &[HEAD_DIM as u64],
            &out("attn_kv_a_norm.weight"),
        )?;
        self.whole_tensor(
            &format!("{prefix}/attention/query_b"),
            &[q_rows, Q_LORA_RANK as u64],
            GgmlType::Q5_K,
            &[Q_LORA_RANK as u64, q_rows],
            &out("attn_q_b.weight"),
        )?;
        self.whole_tensor(
            &format!("{prefix}/attention/output_a"),
            &[o_groups * o_lora, o_head_in],
            GgmlType::Q5_K,
            &[o_head_in, o_groups * o_lora],
            &out("attn_output_a.weight"),
        )?;
        self.whole_tensor(
            &format!("{prefix}/attention/output_b"),
            &[hidden, o_groups * o_lora],
            output_b_type(layer),
            &[o_groups * o_lora, hidden],
            &out("attn_output_b.weight"),
        )?;
        self.vector_f32(
            &format!("{prefix}/attention/sinks"),
            HEAD_COUNT as u64,
            &[HEAD_COUNT as u64],
            &out("attn_sinks.weight"),
        )?;

        // Compressor and indexer (backbone layers only; DSpark layers have none).
        if self.is_backbone(layer) {
            if KV_SOURCE_LAYERS.contains(&layer) {
                self.whole_f32(
                    &format!("{prefix}/attention/compressor/kv"),
                    &[HEAD_DIM as u64, hidden],
                    &[hidden, HEAD_DIM as u64],
                    &out("attn_compressor_kv.weight"),
                )?;
                self.vector_f32(
                    &format!("{prefix}/attention/compressor/norm"),
                    HEAD_DIM as u64,
                    &[HEAD_DIM as u64],
                    &out("attn_compressor_norm.weight"),
                )?;
                if COMPRESS_RATIOS[layer] > 1 {
                    self.whole_f32(
                        &format!("{prefix}/attention/compressor/gate"),
                        &[HEAD_DIM as u64, hidden],
                        &[hidden, HEAD_DIM as u64],
                        &out("attn_compressor_gate.weight"),
                    )?;
                }
            }
            if INDEX_SOURCE_LAYERS.contains(&layer) {
                self.whole_f32(
                    &format!("{prefix}/attention/indexer/query"),
                    &[(INDEX_HEADS * INDEX_HEAD_DIM) as u64, Q_LORA_RANK as u64],
                    &[Q_LORA_RANK as u64, (INDEX_HEADS * INDEX_HEAD_DIM) as u64],
                    &out("indexer.attn_q_b.weight"),
                )?;
                self.whole_f32(
                    &format!("{prefix}/attention/indexer/weights"),
                    &[INDEX_HEADS as u64, hidden],
                    &[hidden, INDEX_HEADS as u64],
                    &out("indexer.proj.weight"),
                )?;
                if KV_SOURCE_LAYERS.contains(&layer) {
                    self.whole_f32(
                        &format!("{prefix}/attention/indexer/key"),
                        &[INDEX_HEAD_DIM as u64, HEAD_DIM as u64],
                        &[HEAD_DIM as u64, INDEX_HEAD_DIM as u64],
                        &out("indexer.attn_k.weight"),
                    )?;
                    self.vector_f32(
                        &format!("{prefix}/attention/indexer/key_norm"),
                        INDEX_HEAD_DIM as u64,
                        &[INDEX_HEAD_DIM as u64],
                        &out("indexer.k_norm.weight"),
                    )?;
                }
            }
            if ENGRAM_LAYERS.contains(&layer) {
                self.whole_tensor(
                    &format!("{prefix}/engram/projection"),
                    &[
                        ((HC_MULT + 1) * HIDDEN) as u64,
                        ((ENGRAM_MAX_NGRAM - 1) * ENGRAM_HEADS * ENGRAM_HEAD_DIM) as u64,
                    ],
                    GgmlType::Q5_K,
                    &[
                        ((ENGRAM_MAX_NGRAM - 1) * ENGRAM_HEADS * ENGRAM_HEAD_DIM) as u64,
                        ((HC_MULT + 1) * HIDDEN) as u64,
                    ],
                    &out("engram_kv.weight"),
                )?;
                self.whole_f32(
                    &format!("{prefix}/engram/gate"),
                    &[HC_MULT as u64, hidden],
                    &[hidden, HC_MULT as u64],
                    &out("engram_gate.weight"),
                )?;
            }
        }

        // MoE.
        let is_dspark = !self.is_backbone(layer);
        if is_dspark {
            // DSpark stages use the same call with a per-stage output prefix;
            // the layer index is the stage id 0..3.
            return self.map_moe(layer, prefix, out_prefix, true, true);
        }
        self.map_moe(layer, prefix, out_prefix, false, false)
    }

    fn is_backbone(&self, layer: usize) -> bool {
        layer < BLOCK_COUNT
    }

    fn map_moe(
        &mut self,
        layer: usize,
        prefix: &str,
        out_prefix: &str,
        dspark: bool,
        _backbone: bool,
    ) -> Result<(), FormatError> {
        let out = |suffix: &str| format!("{out_prefix}.{suffix}");
        let hidden = HIDDEN as u64;
        let inter = MOE_INTER as u64;
        let experts = if dspark {
            DSPARK_EXPERTS as u64
        } else {
            EXPERT_COUNT as u64
        };
        // Router.
        let s = self.slice(&format!("{prefix}/moe/router"))?;
        check_shape(&s, &[experts, hidden], &format!("{prefix}/moe/router"))?;
        check_full(&s, &format!("{prefix}/moe/router"))?;
        check_ty(&s, GgmlType::F32, &format!("{prefix}/moe/router"))?;
        self.add_range(
            &out("ffn_gate_inp.weight"),
            &format!("{prefix}/moe/router"),
            &s,
            GgmlType::F32,
            GgmlType::F32,
            &[hidden, experts],
        )?;
        let s = self.slice(&format!("{prefix}/moe/router_bias"))?;
        check_vector(&s, experts, &format!("{prefix}/moe/router_bias"))?;
        check_full(&s, &format!("{prefix}/moe/router_bias"))?;
        check_ty(&s, GgmlType::F32, &format!("{prefix}/moe/router_bias"))?;
        self.add_range(
            &out("exp_probs_b.bias"),
            &format!("{prefix}/moe/router_bias"),
            &s,
            GgmlType::F32,
            GgmlType::F32,
            &[experts],
        )?;

        let (gate_up_shape, gu_allowed, gate_up_dims): (Vec<u64>, &[GgmlType], Vec<u64>) = if dspark
        {
            (
                vec![(2 * MOE_INTER * DSPARK_EXPERTS) as u64, hidden],
                &[GgmlType::MXFP4],
                vec![hidden, (2 * MOE_INTER) as u64, DSPARK_EXPERTS as u64],
            )
        } else {
            (
                vec![(2 * MOE_INTER * EXPERT_COUNT) as u64, hidden],
                ROUTED_EXPERT_TYPES,
                vec![hidden, (2 * MOE_INTER) as u64, EXPERT_COUNT as u64],
            )
        };
        self.whole_one_of(
            &format!("{prefix}/moe/gate_up"),
            &gate_up_shape,
            gu_allowed,
            &gate_up_dims,
            &out("ffn_gate_up_exps.weight"),
        )?;
        let (down_shape, down_allowed, down_dims): (Vec<u64>, &[GgmlType], Vec<u64>) = if dspark {
            (
                vec![(HIDDEN * DSPARK_EXPERTS) as u64, inter],
                &[GgmlType::MXFP4],
                vec![inter, hidden, DSPARK_EXPERTS as u64],
            )
        } else {
            (
                vec![(HIDDEN * EXPERT_COUNT) as u64, inter],
                ROUTED_EXPERT_TYPES,
                vec![inter, hidden, EXPERT_COUNT as u64],
            )
        };
        self.whole_one_of(
            &format!("{prefix}/moe/down"),
            &down_shape,
            down_allowed,
            &down_dims,
            &out("ffn_down_exps.weight"),
        )?;

        let (fused_shape, fused_ty) = if dspark {
            ([2 * MOE_INTER as u64, hidden], GgmlType::Q8_0)
        } else {
            ([2 * MOE_INTER as u64, hidden], GgmlType::Q5_K)
        };
        self.slice_tensor(
            &format!("{prefix}/moe/shared_gate"),
            fused_ty,
            &fused_shape,
            &[inter, hidden],
            0,
            &[hidden, inter],
            &out("ffn_gate_shexp.weight"),
        )?;
        self.slice_tensor(
            &format!("{prefix}/moe/shared_up"),
            fused_ty,
            &fused_shape,
            &[inter, hidden],
            inter * hidden,
            &[hidden, inter],
            &out("ffn_up_shexp.weight"),
        )?;
        let shared_down_ty = if dspark {
            GgmlType::Q8_0
        } else {
            shared_down_type(layer)
        };
        self.whole_tensor(
            &format!("{prefix}/moe/shared_down"),
            &[hidden, inter],
            shared_down_ty,
            &[inter, hidden],
            &out("ffn_down_shexp.weight"),
        )?;
        Ok(())
    }

    fn map_dspark(&mut self) -> Result<(), FormatError> {
        let hidden = HIDDEN as u64;
        let vocab = VOCAB as u64;
        self.whole_tensor(
            "dspark/fc",
            &[hidden, (DSPARK_LAYERS * HIDDEN) as u64],
            GgmlType::Q8_0,
            &[(DSPARK_LAYERS * HIDDEN) as u64, hidden],
            "dspark.fc.weight",
        )?;
        self.vector_f32(
            "dspark/tap_norm",
            hidden,
            &[hidden],
            "dspark.tap_norm.weight",
        )?;
        self.vector_f32(
            "dspark/final_norm",
            hidden,
            &[hidden],
            "dspark.final_norm.weight",
        )?;
        self.vector_f32(
            "dspark/confidence",
            (HIDDEN + DSPARK_MARKOV_RANK) as u64,
            &[(HIDDEN + DSPARK_MARKOV_RANK) as u64],
            "dspark.confidence.weight",
        )?;
        self.whole_tensor(
            "dspark/markov_embed",
            &[vocab, DSPARK_MARKOV_RANK as u64],
            GgmlType::BF16,
            &[DSPARK_MARKOV_RANK as u64, vocab],
            "dspark.markov_embed.weight",
        )?;
        self.whole_tensor(
            "dspark/markov_head",
            &[vocab, DSPARK_MARKOV_RANK as u64],
            GgmlType::BF16,
            &[DSPARK_MARKOV_RANK as u64, vocab],
            "dspark.markov_head.weight",
        )?;
        for b in 0..DSPARK_LAYERS {
            let prefix = format!("dspark/layers/{b}");
            let out = format!("dspark.blk.{b}");
            self.map_dspark_block(&prefix, &out)?;
        }
        Ok(())
    }

    fn map_dspark_block(&mut self, prefix: &str, out_prefix: &str) -> Result<(), FormatError> {
        let out = |suffix: &str| format!("{out_prefix}.{suffix}");
        let hidden = HIDDEN as u64;
        let q_rows = (HEAD_COUNT * HEAD_DIM) as u64;
        let o_lora = O_LORA_RANK as u64;
        let o_groups = O_GROUPS as u64;
        let o_head_in = (HEAD_COUNT * HEAD_DIM / O_GROUPS) as u64;
        for (src, target) in [
            ("attention_norm", "attn_norm.weight"),
            ("ffn_norm", "ffn_norm.weight"),
        ] {
            let name = format!("{prefix}/{src}");
            let s = self.slice(&name)?;
            check_shape(&s, &[hidden], &name)?;
            check_full(&s, &name)?;
            check_ty(&s, GgmlType::F32, &name)?;
            self.add_range(
                &out(target),
                &name,
                &s,
                GgmlType::F32,
                GgmlType::F32,
                &[hidden],
            )?;
        }
        // HC blocks (hc_attention -> hc_attn, hc_ffn).
        for (tag, out_tag) in [("hc_attention", "hc_attn"), ("hc_ffn", "hc_ffn")] {
            let mixes = 24u64;
            let width = (HC_MULT * HIDDEN) as u64;
            let fn_name = format!("{prefix}/{tag}/fn");
            let s = self.slice(&fn_name)?;
            check_shape(&s, &[mixes, width], &fn_name)?;
            check_full(&s, &fn_name)?;
            check_ty(&s, GgmlType::F32, &fn_name)?;
            self.add_range(
                &out(&format!("{out_tag}_fn.weight")),
                &fn_name,
                &s,
                GgmlType::F32,
                GgmlType::F32,
                &[width, mixes],
            )?;
            let base_name = format!("{prefix}/{tag}/base");
            let s = self.slice(&base_name)?;
            check_vector(&s, mixes, &base_name)?;
            check_full(&s, &base_name)?;
            check_ty(&s, GgmlType::F32, &base_name)?;
            self.add_range(
                &out(&format!("{out_tag}_base.weight")),
                &base_name,
                &s,
                GgmlType::F32,
                GgmlType::F32,
                &[mixes],
            )?;
            let scale_name = format!("{prefix}/{tag}/scale");
            let s = self.slice(&scale_name)?;
            check_vector(&s, 3, &scale_name)?;
            check_full(&s, &scale_name)?;
            check_ty(&s, GgmlType::F32, &scale_name)?;
            self.add_range(
                &out(&format!("{out_tag}_scale.weight")),
                &scale_name,
                &s,
                GgmlType::F32,
                GgmlType::F32,
                &[3],
            )?;
        }
        // Attention projections.
        let qa = format!("{prefix}/attention/query_a");
        let s = self.slice(&qa)?;
        if s.full_object {
            return Err(layout(format!(
                "binding '{qa}' must be the query_a row slice"
            )));
        }
        let obj_shape = [1792u64, hidden];
        check_slice(
            &s,
            self.object_tensor(&s),
            GgmlType::Q8_0,
            &obj_shape,
            &[Q_LORA_RANK as u64, hidden],
            0,
            &qa,
        )?;
        self.add_range(
            &out("attn_q_a.weight"),
            &qa,
            &s,
            GgmlType::Q8_0,
            GgmlType::Q8_0,
            &[hidden, Q_LORA_RANK as u64],
        )?;
        let kv = format!("{prefix}/attention/kv");
        let s = self.slice(&kv)?;
        if s.full_object {
            return Err(layout(format!("binding '{kv}' must be the kv row slice")));
        }
        check_slice(
            &s,
            self.object_tensor(&s),
            GgmlType::Q8_0,
            &obj_shape,
            &[HEAD_DIM as u64, hidden],
            (Q_LORA_RANK * HIDDEN) as u64,
            &kv,
        )?;
        self.add_range(
            &out("attn_kv.weight"),
            &kv,
            &s,
            GgmlType::Q8_0,
            GgmlType::Q8_0,
            &[hidden, HEAD_DIM as u64],
        )?;
        self.vector_f32(
            &format!("{prefix}/attention/query_a_norm"),
            Q_LORA_RANK as u64,
            &[Q_LORA_RANK as u64],
            &out("attn_q_a_norm.weight"),
        )?;
        self.vector_f32(
            &format!("{prefix}/attention/kv_norm"),
            HEAD_DIM as u64,
            &[HEAD_DIM as u64],
            &out("attn_kv_a_norm.weight"),
        )?;
        self.whole_tensor(
            &format!("{prefix}/attention/query_b"),
            &[q_rows, Q_LORA_RANK as u64],
            GgmlType::Q8_0,
            &[Q_LORA_RANK as u64, q_rows],
            &out("attn_q_b.weight"),
        )?;
        self.whole_tensor(
            &format!("{prefix}/attention/output_a"),
            &[o_groups * o_lora, o_head_in],
            GgmlType::Q8_0,
            &[o_head_in, o_groups * o_lora],
            &out("attn_output_a.weight"),
        )?;
        self.whole_tensor(
            &format!("{prefix}/attention/output_b"),
            &[hidden, o_groups * o_lora],
            GgmlType::Q8_0,
            &[o_groups * o_lora, hidden],
            &out("attn_output_b.weight"),
        )?;
        self.vector_f32(
            &format!("{prefix}/attention/sinks"),
            HEAD_COUNT as u64,
            &[HEAD_COUNT as u64],
            &out("attn_sinks.weight"),
        )?;
        // MoE (128 MXFP4 experts top-3, Q8_0 shared expert). The stage index is
        // irrelevant for DSpark types, so pass stage 0.
        self.map_moe(0, prefix, out_prefix, true, false)
    }

    fn map_all(mut self) -> Result<Self, FormatError> {
        self.map_globals()?;
        for layer in 0..BLOCK_COUNT {
            self.map_layer(
                layer,
                &format!("text/layers/{layer}"),
                &format!("blk.{layer}"),
            )
            .map_err(|e| match e {
                FormatError::UnsupportedLayout { detail } => {
                    layout(format!("while mapping text layer {layer}: {detail}"))
                }
                other => other,
            })?;
        }
        if self.geom.dspark_present {
            self.map_dspark()?;
        }

        let mut vision_bindings = 0usize;
        let mut unmapped: Vec<&str> = Vec::new();
        for name in self.file.bindings().keys() {
            if self.used.contains(name) {
                continue;
            }
            if name.starts_with("vision/") {
                vision_bindings += 1;
            } else {
                unmapped.push(name.as_str());
            }
        }
        if !unmapped.is_empty() {
            let shown: Vec<&str> = unmapped.iter().take(5).copied().collect();
            return Err(layout(format!(
                "legacy v3 container has {} unmapped binding(s) for the DeepSeek-V4.1 layout: {}{}",
                unmapped.len(),
                shown.join(", "),
                if unmapped.len() > shown.len() {
                    ", ..."
                } else {
                    ""
                }
            )));
        }
        if self.used.len()
            != TEXT_BINDINGS
                + if self.geom.dspark_present {
                    DSPARK_BINDINGS
                } else {
                    0
                }
        {
            return Err(layout(format!(
                "legacy v3 container mapped {} bindings; expected {} for the DeepSeek-V4.1 layout",
                self.used.len(),
                TEXT_BINDINGS
                    + if self.geom.dspark_present {
                        DSPARK_BINDINGS
                    } else {
                        0
                    }
            )));
        }
        if vision_bindings > 0 {
            self.warnings.push(format!(
                "{vision_bindings} bindings of the vision component are not part of the text model; image input reads them separately"
            ));
        }
        Ok(self)
    }
}

// ---------------------------------------------------------------------------
// Analysis / loading
// ---------------------------------------------------------------------------

/// Plan and metadata synthesized from a DeepSeek-V4.1 legacy v3 container
/// without materializing tensor data.
pub struct DeepSeekV41Analysis {
    pub metadata: BTreeMap<String, Value>,
    pub plan: TensorPlan,
    pub source_bytes: u64,
    pub bindings_consumed: usize,
    pub vision_bindings: usize,
    pub dspark_tensors: usize,
    pub table_attached: bool,
    pub hot_profile: bool,
}

fn build_plan_inner(
    file: &LegacyV3File,
    table: Option<&EngramCompanionInfo>,
    require_table: bool,
) -> Result<DeepSeekV41Analysis, FormatError> {
    file.require_self_contained()?;
    let geom = validate_deepseek_v41_geometry(file)?;
    let (tok, mut tok_warnings) = synthesize_deepseek_v41_tokenizer(file)?;
    let tok_map_range = validate_engram_token_map(file, &geom)?;
    if table.is_none() && require_table {
        let expected = main_engram_expectation(file);
        return Err(FormatError::NotLoadable {
            format: "legacy_v3".into(),
            reason: "the text container declares an external Engram table but no companion Engram container was found"
                .into(),
            hint: Some(format!(
                "place the matching DeepSeek-V4.1 Engram table container next to {} (rows {}), pass --engram-table <path>, set LOKI_DEEPSEEK_V41_ENGRAM, or use --no-engram / LOKI_NO_ENGRAM=1 for degraded zero-contribution runs",
                file.path().display(),
                expected.rows.unwrap_or(geom.table_rows)
            )),
        });
    }
    if let Some(info) = table {
        if info.rows != geom.table_rows {
            return Err(layout(format!(
                "Engram companion table has {} rows, expected {}",
                info.rows, geom.table_rows
            )));
        }
    }
    let mapper = Mapper::new(file, &geom, table, tok_map_range).map_all()?;
    let table_attached = table.is_some();
    validate_plan(&mapper.tensors, table_attached, geom.dspark_present)?;
    let hot_profile = table.and_then(|t| t.hot_profile.as_ref()).is_some();
    let metadata = deepseek_v41_metadata(&geom, &tok, table_attached, hot_profile);
    let mut warnings = Vec::new();
    warnings.append(&mut tok_warnings);
    warnings.extend(mapper.warnings.iter().cloned());
    if let Some(info) = table {
        if let Some(hp) = &info.hot_profile {
            warnings.push(format!(
                "engram table attached: {} rows x {} ({} bytes, {}); hot_profile {} rows ({} corpus tokens)",
                info.rows,
                info.row_width,
                info.table_bytes,
                info.table_format,
                hp.count,
                hp.corpus_tokens
            ));
        } else {
            warnings.push(format!(
                "engram table attached: {} rows x {} ({} bytes, {}) without a hot_profile resource",
                info.rows, info.row_width, info.table_bytes, info.table_format
            ));
        }
    } else if !require_table {
        warnings.push(
            "no Engram companion table attached: running in degraded mode with zero Engram contributions"
                .to_string(),
        );
    }
    if geom.dspark_present {
        warnings.push(
            "dspark: 75 DSpark drafter tensors are mapped and validated but not executed (speculative decoding deferred)"
                .to_string(),
        );
    }
    let dspark_tensors = if geom.dspark_present {
        DSPARK_BINDINGS
    } else {
        0
    };
    let plan = TensorPlan {
        tensors: mapper.tensors,
        materialize_bytes: 0,
        warnings,
        tied_output: false,
        preserve_f32_norms: false,
    };
    Ok(DeepSeekV41Analysis {
        metadata,
        plan,
        source_bytes: file.file_len(),
        bindings_consumed: mapper.used.len(),
        vision_bindings: mapper
            .file
            .bindings()
            .keys()
            .filter(|k| k.starts_with("vision/"))
            .count(),
        dspark_tensors,
        table_attached,
        hot_profile,
    })
}

/// Build the full plan for a DeepSeek-V4.1 text container with an optional
/// Engram companion. When `require_table` is false the run is degraded (no
/// `engram_table.weight` tensor).
pub fn build_deepseek_v41_plan(
    file: &LegacyV3File,
    table: Option<&EngramCompanionInfo>,
    require_table: bool,
) -> Result<DeepSeekV41Analysis, FormatError> {
    build_plan_inner(file, table, require_table)
}

/// Open a DeepSeek-V4.1 legacy v3 container as a read-only virtual GGUF view
/// backed by the main container mmap (and the companion Engram mmap when a
/// table is attached).
pub fn open_deepseek_v41(
    path: &Path,
    opts: &OpenOptions,
    table: Option<&EngramCompanionInfo>,
    require_table: bool,
) -> Result<OpenedModel, FormatError> {
    let file = LegacyV3File::open(path)?;
    let analysis = build_deepseek_v41_plan(&file, table, require_table)?;
    let needed = analysis.plan.materialize_bytes;
    if needed != 0 {
        return Err(layout(format!(
            "deepseek_v41 synthesis must be zero-copy, planned {needed} materialized bytes"
        )));
    }
    if needed > opts.max_materialize_bytes {
        return Err(FormatError::MaterializationRequired {
            needed,
            budget: opts.max_materialize_bytes,
        });
    }
    let mut backings = vec![Backing::open(path)?];
    if let Some(info) = table {
        backings.push(Backing::open(&info.path)?);
    }
    let mut materialized_bytes = 0u64;
    let specs =
        crate::synthesize::materialize_tensors(&analysis.plan, &backings, &mut materialized_bytes)?;
    if materialized_bytes != 0 {
        return Err(layout(format!(
            "deepseek_v41 synthesis materialized {materialized_bytes} bytes (expected 0)"
        )));
    }
    let gguf = GgufFile::from_virtual(backings, analysis.metadata, specs)?;
    let source_bytes = file
        .file_len()
        .checked_add(
            table
                .map(|t| std::fs::metadata(&t.path).map(|m| m.len()).unwrap_or(0))
                .unwrap_or(0),
        )
        .ok_or_else(|| layout("source byte count overflows u64"))?;
    Ok(OpenedModel {
        gguf,
        format: crate::ModelFormat::LegacyV3,
        is_dir: false,
        source_bytes,
        materialized_bytes,
        warnings: analysis.plan.warnings,
        engram_companion: table.cloned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_inventory_sizes_match_the_blueprints() {
        let text = expected_deepseek_tensors(true, true);
        assert_eq!(text.len(), 1039);
        let without_table = expected_deepseek_tensors(false, false);
        assert_eq!(without_table.len(), 963);
        let with_dspark = expected_deepseek_tensors(false, true);
        assert_eq!(with_dspark.len(), 963 + 75);
        assert_eq!(text["token_embd.weight"].0, vec![5120, 129280]);
        assert_eq!(text["output_norm.weight"].0, vec![5120]);
        assert_eq!(text["blk.0.hc_attn_fn.weight"].0, vec![20480, 24]);
        assert_eq!(text["blk.0.attn_q_a.weight"].0, vec![5120, 1280]);
        assert_eq!(text["blk.0.attn_kv.weight"].0, vec![5120, 512]);
        assert_eq!(text["blk.0.attn_q_b.weight"].0, vec![1280, 32768]);
        assert_eq!(text["blk.0.attn_output_a.weight"].0, vec![4096, 8192]);
        assert_eq!(text["blk.0.attn_output_b.weight"].0, vec![8192, 5120]);
        assert!(matches!(
            text["blk.0.attn_output_b.weight"].1,
            TypeRule::Exact(GgmlType::Q8_0)
        ));
        assert!(matches!(
            text["blk.39.attn_output_b.weight"].1,
            TypeRule::Exact(GgmlType::Q5_K)
        ));
        assert!(matches!(
            text["blk.9.ffn_down_shexp.weight"].1,
            TypeRule::Exact(GgmlType::Q5_K)
        ));
        assert!(matches!(
            text["blk.10.ffn_down_shexp.weight"].1,
            TypeRule::Exact(GgmlType::Q8_0)
        ));
        assert_eq!(
            text["blk.0.ffn_gate_up_exps.weight"].0,
            vec![5120, 4608, 384]
        );
        assert_eq!(text["blk.0.ffn_down_exps.weight"].0, vec![2304, 5120, 384]);
        assert!(text.contains_key("blk.2.attn_compressor_gate.weight"));
        assert!(!text.contains_key("blk.20.attn_compressor_gate.weight"));
        assert!(text.contains_key("blk.20.indexer.attn_k.weight"));
        assert!(!text.contains_key("blk.24.indexer.attn_k.weight"));
        assert!(text.contains_key("blk.24.indexer.attn_q_b.weight"));
        assert!(text.contains_key("blk.1.engram_kv.weight"));
        assert!(text.contains_key("blk.14.engram_gate.weight"));
        assert_eq!(text["engram_table.weight"].0, vec![256, 768022850]);
        assert!(matches!(
            text["engram_table.weight"].1,
            TypeRule::Exact(GgmlType::IQ4_NL)
        ));
        assert_eq!(text["engram_token_map"].0, vec![129280]);
        assert_eq!(
            text["dspark.blk.0.ffn_gate_up_exps.weight"].0,
            vec![5120, 4608, 128]
        );
        assert_eq!(
            text["dspark.blk.2.ffn_down_exps.weight"].0,
            vec![2304, 5120, 128]
        );
        assert_eq!(text["dspark.markov_embed.weight"].0, vec![256, 129280]);
        let mut per_layer_counts = BTreeMap::new();
        for name in text.keys() {
            if let Some(rest) = name.strip_prefix("blk.") {
                let layer: usize = rest.split('.').next().unwrap().parse().unwrap();
                *per_layer_counts.entry(layer).or_insert(0usize) += 1;
            }
        }
        for layer in 0..BLOCK_COUNT {
            let base = 23usize;
            let extra = if KV_SOURCE_LAYERS.contains(&layer) {
                2 + usize::from(COMPRESS_RATIOS[layer] > 1)
            } else {
                0
            } + if INDEX_SOURCE_LAYERS.contains(&layer) {
                2 + if KV_SOURCE_LAYERS.contains(&layer) {
                    2
                } else {
                    0
                }
            } else {
                0
            } + if ENGRAM_LAYERS.contains(&layer) { 2 } else { 0 };
            assert_eq!(
                per_layer_counts[&layer],
                base + extra,
                "layer {layer} tensor count"
            );
        }
    }
}
