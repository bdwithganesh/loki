//! Legacy v3 container -> virtual `qwen4exp` GGUF synthesis.
//!
//! Only the canonical Qwen4-35B-A3B container layout (`Qwen4ExpForCausalLM`
//! text component + n-gram table + MTP block) is mapped. Containers for other
//! architectures (or component-only containers such as external Engram tables)
//! are classified for `loki inspect` and rejected for loading with a clear
//! error.
//!
//! The legacy container stores several tensors in a runtime-specific layout
//! that differs from the canonical GGUF layout consumed by the `qwen4exp`
//! engine:
//!
//! * HC / attention / indexer / PLE gain vectors store `w` in BF16 while GGUF
//!   stores `1 + w` in F32; GDN `ssm_norm` is a plain BF16 -> F32 cast.
//! * GDN `a_log` stores raw log-values with interleaved head halves; GGUF
//!   stores `-exp(x)` with the halves de-interleaved. `dt_bias` is stored with
//!   the same interleave and is de-interleaved without a numeric change.
//! * GDN value heads (`v`, `z`, `a`/`b` projections) and QSA query/gate heads
//!   are stored in a tiled/interleaved head order; the adapter reorders rows
//!   or 128/256-row blocks into the canonical GGUF order.
//! * The GDN depthwise convolution is stored tap-major `[4, 8192]` with the
//!   packed value-channel order; GGUF stores it channel-major with the
//!   canonical channel order.
//! * MoE routed experts are packed expert-major (`gate | up` adjacent per
//!   expert) and MTP `eh_proj` is split into `fc_embedding` / `fc_hidden`.
//! * The PLE n-gram table is stored as Q8_0 (GGUF files may use Q5_0 or Q8_0).
//!
//! Zero-copy ranges are kept for all tensors whose bytes already match the
//! canonical layout (including the 21.76 GiB PLE table and the routed `down`
//! experts). Packed/reordered tensors are synthesized from byte ranges that
//! are concatenated in GGUF order; numeric transforms (BF16 -> F32 casts with
//! `+1`, `-exp` and the convolution reorder) use [`F32Op`] element operations
//! shared with streaming conversion.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use loki_gguf::{tensor_byte_len, Backing, GgmlType, GgufFile, Value};
use serde_json::Value as Json;

use crate::error::FormatError;
use crate::hf::tensors::{ByteRange, F32Op, F32OpPlan, PlannedData, PlannedTensor, TensorPlan};
use crate::hf::tokenizer::{
    synthesize_tokenizer_from_resources, SynthTokenizer, TokenizerIds, TokenizerResources,
    MAX_TOKENIZER_AUX_BYTES, MAX_TOKENIZER_JSON_BYTES,
};
use crate::legacy_v3::{LegacyV3File, Object, ResolvedBinding, TensorObject};
use crate::{OpenOptions, OpenedModel};

pub const ARCH: &str = "qwen4exp";
pub const BLOCK_COUNT: usize = 41;

const TEXT_LAYERS: usize = 40;
const NEXTN_LAYER: usize = 40;
const PLE_LAYER: usize = 1;
const HIDDEN: usize = 2048;
const VOCAB: usize = 248_320;
const CONTEXT_LENGTH: usize = 1_048_576;
const HEAD_COUNT: usize = 16;
const HEAD_COUNT_KV: usize = 2;
const HEAD_DIM: usize = 256;
const ROPE_DIM: usize = 64;
const ROPE_SECTIONS: [u64; 4] = [11, 11, 10, 0];
const EXPERT_COUNT: usize = 256;
const EXPERT_USED: usize = 8;
const EXPERT_FF: usize = 512;
const SHARED_FF: usize = 512;
const HIDDEN_PER_LAYER_INPUT: usize = 128;
const QSA_INTERVAL: usize = 4;
const GDN_KEY_HEADS: usize = 16;
const GDN_VALUE_HEADS: usize = 32;
const GDN_HEAD_DIM: usize = 128;
const GDN_CONV_KERNEL: usize = 4;
const HC_STREAMS: usize = 4;
const HC_LOWRANK: usize = 256;
const INDEXER_HEADS: usize = 4;
const INDEXER_HEAD_DIM: usize = 128;
const INDEXER_TOP_K: usize = 2048;
const INDEXER_COMPRESS_RATIO: usize = 4;
const PLE_NGRAM_SIZE: usize = 3;
const PLE_HEADS_PER_NGRAM: usize = 8;
const PLE_CONV_KERNEL: usize = 4;
const PLE_EOS_TOKEN: u32 = 248_044;
const PLE_IMAGE_TOKEN: u32 = 248_056;
const EOS_TOKEN: u32 = 248_046;
const ENDOFTEXT_TOKEN: u32 = 248_044;
const PLE_TABLE_ROWS: u64 = 160_003_584;
const PLE_TABLE_ROW_WIDTH: u64 = 128;
const PLE_MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
const PLE_HEAD_VOCAB: [u64; 16] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
    10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
];
const PLE_HEAD_OFFSET: [u64; 16] = [
    0,
    10_000_019,
    20_000_098,
    30_000_201,
    40_000_322,
    50_000_461,
    60_000_602,
    70_000_771,
    80_000_960,
    90_001_183,
    100_001_412,
    110_001_659,
    120_001_912,
    130_002_173,
    140_002_444,
    150_002_747,
];
const PLE_NGRAM_SEED: u64 = 1234;
const PLE_VOCAB_BASE: u64 = 10_000_000;
const PLE_TABLE_DIVISOR: u64 = 512;
const CONV_CHANNELS: usize = 8192;

fn layout(detail: impl Into<String>) -> FormatError {
    FormatError::UnsupportedLayout {
        detail: detail.into(),
    }
}

fn geometry_error(field: &str, detail: impl Into<String>) -> FormatError {
    FormatError::UnsupportedFormat {
        detail: format!(
            "unsupported legacy v3 qwen4 geometry '{field}': {}",
            detail.into()
        ),
        hint: Some(
            "only the canonical Qwen4-35B-A3B container layout can be loaded directly; `loki inspect` summarizes other containers"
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
// Header permutations (verified against canonical converted containers)
// ---------------------------------------------------------------------------

/// Maps a GGUF `attn_q` 256-row block index (0..32, head-major: 16 query
/// heads then 16 gate heads) to its legacy container block index. The legacy
/// container stores even heads first, then odd heads.
pub fn attn_q_container_block(gguf_block: usize) -> usize {
    (gguf_block % 2) * 16 + gguf_block / 2
}

/// Maps a GGUF `attn_qkv_gate` 128-row block index (0..96: 16 query heads,
/// 16 key heads, 32 value heads, 32 z heads) to its legacy container block.
/// Query/key blocks are unchanged; value/z heads are stored interleaved as
/// two 16-head halves (`h0, h16, h1, h17, ...`).
pub fn qkv_gate_container_block(gguf_block: usize) -> usize {
    if gguf_block < 32 {
        return gguf_block;
    }
    let section = (gguf_block - 32) / 32;
    let head = (gguf_block - 32) % 32;
    let legacy_head = 2 * (head % 16) + head / 16;
    32 + section * 32 + legacy_head
}

/// Maps a GGUF `ssm_beta_alpha` row (0..64: `[beta 0..31 | alpha 0..31]`) to
/// its legacy container row. The container interleaves 16-row halves inside
/// each 32-row projection and stores the alpha projection first.
pub fn beta_alpha_container_row(gguf_row: usize) -> usize {
    if gguf_row < 16 {
        32 + 2 * gguf_row
    } else if gguf_row < 32 {
        32 + 2 * (gguf_row - 16) + 1
    } else if gguf_row < 48 {
        2 * (gguf_row - 32)
    } else {
        2 * (gguf_row - 48) + 1
    }
}

/// Legacy container row order of the 64-row packed beta/alpha object mapped
/// to each canonical GGUF row.
pub fn beta_alpha_container_row_to_gguf(container_row: usize) -> usize {
    let group = container_row / 32;
    let h = container_row % 32;
    (1 - group) * 32 + (h % 2) * 16 + h / 2
}

/// Index order used to de-interleave a 32-element legacy vector stored as
/// interleaved 16-element halves into canonical GGUF order.
pub fn deinterleave_halves_order() -> [usize; 32] {
    let mut order = [0usize; 32];
    for i in 0..16 {
        order[i] = 2 * i;
        order[16 + i] = 2 * i + 1;
    }
    order
}

// ---------------------------------------------------------------------------
// Architecture classification
// ---------------------------------------------------------------------------

/// How a legacy v3 container can be handled by this build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LegacyArchitecture {
    /// Canonical Qwen4-35B-A3B layout; loadable through the `qwen4exp` adapter.
    Qwen4exp,
    /// Canonical DeepSeek-V4.1-Flash text container; loadable through the
    /// `deepseek_v41` adapter with its Engram companion table.
    DeepseekV41,
    /// Component-only DeepSeek-V4.1 Engram table companion container.
    DeepseekV41Engram,
    /// Text component with an architecture that has no adapter yet.
    UnsupportedText { model_type: String },
    /// No text component (auxiliary component tables only).
    NoTextComponent { components: Vec<String> },
}

/// Canonical Qwen4 text architecture marker: both config fields must agree.
fn is_qwen4_text(arch: Option<&str>, model_type: Option<&str>) -> bool {
    arch == Some("Qwen4ExpForCausalLM") && model_type == Some("qwen4_exp_text")
}

/// Canonical DeepSeek-V4.1 text architecture marker: both config fields agree.
fn is_deepseek_v41_text(arch: Option<&str>, model_type: Option<&str>) -> bool {
    arch == Some("DeepseekV41ForCausalLM") && model_type == Some("deepseek_v41")
}

/// Classify a parsed container from its component configs only.
pub fn classify(file: &LegacyV3File) -> LegacyArchitecture {
    let Some(text) = file.component("text") else {
        if let Some(engram) = file.component("engram") {
            if engram.architecture.as_deref() == Some("DeepseekV41EngramTable")
                && engram.model_type.as_deref() == Some("deepseek_v41_engram")
            {
                return LegacyArchitecture::DeepseekV41Engram;
            }
        }
        let components: Vec<String> = file.components().keys().cloned().collect();
        return LegacyArchitecture::NoTextComponent { components };
    };
    let arch = text.architecture.as_deref();
    let model_type = text.model_type.as_deref();
    if is_qwen4_text(arch, model_type) {
        return LegacyArchitecture::Qwen4exp;
    }
    if is_deepseek_v41_text(arch, model_type) {
        return LegacyArchitecture::DeepseekV41;
    }
    let label = model_type
        .filter(|s| !s.is_empty())
        .or(arch.filter(|s| !s.is_empty()))
        .unwrap_or("unknown");
    LegacyArchitecture::UnsupportedText {
        model_type: label.to_string(),
    }
}

/// Architecture label reported by `loki inspect`.
pub fn architecture_label(file: &LegacyV3File) -> Option<String> {
    match classify(file) {
        LegacyArchitecture::Qwen4exp => Some(ARCH.to_string()),
        LegacyArchitecture::DeepseekV41 => Some(crate::legacy_v3_deepseek::ARCH.to_string()),
        // Preserve the component architecture label for component-only tables.
        LegacyArchitecture::DeepseekV41Engram => Some("DeepseekV41EngramTable".to_string()),
        LegacyArchitecture::UnsupportedText { model_type } => Some(model_type),
        LegacyArchitecture::NoTextComponent { .. } => {
            // Auxiliary component table (e.g. an external Engram table).
            let mut names: Vec<&str> = file.components().keys().map(String::as_str).collect();
            names.sort_unstable();
            for name in names {
                let comp = &file.components()[name];
                if let Some(arch) = &comp.architecture {
                    return Some(arch.clone());
                }
                if let Some(mt) = &comp.model_type {
                    return Some(mt.clone());
                }
            }
            None
        }
    }
}

// ---------------------------------------------------------------------------
// JSON config helpers
// ---------------------------------------------------------------------------

fn cfg_u64(cfg: &Json, key: &str, expected: u64) -> Result<(), FormatError> {
    let value = cfg
        .get(key)
        .ok_or_else(|| geometry_error(key, "missing field"))?;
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

fn cfg_f64_near(cfg: &Json, key: &str, expected: f64, tolerance: f64) -> Result<f64, FormatError> {
    let value = cfg
        .get(key)
        .ok_or_else(|| geometry_error(key, "missing field"))?;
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
    let value = cfg
        .get(key)
        .ok_or_else(|| geometry_error(key, "missing field"))?;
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

fn cfg_str_array<'a>(cfg: &'a Json, key: &str) -> Result<Vec<&'a str>, FormatError> {
    let value = cfg
        .get(key)
        .ok_or_else(|| geometry_error(key, "missing field"))?;
    let items = value
        .as_array()
        .ok_or_else(|| geometry_error(key, format!("expected an array, found {value}")))?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(
            item.as_str()
                .ok_or_else(|| geometry_error(key, format!("expected strings, found {item}")))?,
        );
    }
    Ok(out)
}

fn cfg_u64_array(cfg: &Json, key: &str) -> Result<Vec<u64>, FormatError> {
    let value = cfg
        .get(key)
        .ok_or_else(|| geometry_error(key, "missing field"))?;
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
    let arr = cfg_str_array(cfg, key)?;
    match arr.first() {
        Some(s) if !s.is_empty() => Ok((*s).to_string()),
        _ => Err(geometry_error(
            key,
            "expected a non-empty architectures array",
        )),
    }
}

// ---------------------------------------------------------------------------
// Qwen4 geometry validation
// ---------------------------------------------------------------------------

pub struct Qwen4Geometry {
    pub name: String,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub recurrent_layers: Vec<bool>,
    pub compress_ratios: Vec<u32>,
    pub multipliers: [u64; 3],
    pub head_vocab: [u64; 16],
    pub head_offset: [u64; 16],
    pub table_rows: u64,
    pub table_ty: GgmlType,
}

fn validate_ngram_config(file: &LegacyV3File, geom: &mut Qwen4Geometry) -> Result<(), FormatError> {
    let ngram = file
        .component("ngram")
        .ok_or_else(|| geometry_error("components.ngram", "missing ngram component"))?;
    let cfg = ngram
        .config
        .as_ref()
        .ok_or_else(|| geometry_error("ngram.config", "missing ngram config"))?;
    let arch = first_architecture(cfg, "architectures")?;
    if arch != "Qwen4ExpNgramTable" {
        return Err(geometry_error(
            "ngram.architectures",
            format!("architecture '{arch}' is not Qwen4ExpNgramTable"),
        ));
    }
    let model_type = cfg
        .get("model_type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| geometry_error("ngram.model_type", "missing field"))?;
    if model_type != "qwen4_exp_ngram" {
        return Err(geometry_error(
            "ngram.model_type",
            format!("model_type '{model_type}' is not qwen4_exp_ngram"),
        ));
    }
    cfg_u64(cfg, "vocab_size", VOCAB as u64)?;
    cfg_u64(cfg, "eos_token_id", PLE_EOS_TOKEN as u64)?;
    cfg_u64(cfg, "ngram_size", PLE_NGRAM_SIZE as u64)?;
    cfg_u64(cfg, "heads_per_ngram", PLE_HEADS_PER_NGRAM as u64)?;
    cfg_u64(cfg, "row_width", PLE_TABLE_ROW_WIDTH)?;
    cfg_u64(cfg, "rows", PLE_TABLE_ROWS)?;
    let multipliers = cfg_u64_array(cfg, "multipliers")?;
    if multipliers.len() != PLE_MULTIPLIERS.len() {
        return Err(geometry_error(
            "ngram.multipliers",
            format!(
                "expected {} multipliers, found {}",
                PLE_MULTIPLIERS.len(),
                multipliers.len()
            ),
        ));
    }
    for (i, (got, exp)) in multipliers.iter().zip(PLE_MULTIPLIERS.iter()).enumerate() {
        if got != exp {
            return Err(geometry_error(
                &format!("ngram.multipliers[{i}]"),
                format!("value {got} does not match the supported geometry value {exp}"),
            ));
        }
    }
    let head_vocab = cfg_u64_array(cfg, "head_vocab")?;
    expect_array_eq("ngram.head_vocab", &head_vocab, &PLE_HEAD_VOCAB)?;
    let head_offset = cfg_u64_array(cfg, "head_offset")?;
    expect_array_eq("ngram.head_offset", &head_offset, &PLE_HEAD_OFFSET)?;
    let format = cfg
        .get("format")
        .and_then(|v| v.as_str())
        .ok_or_else(|| geometry_error("ngram.format", "missing field"))?;
    let table_ty = match format {
        "gguf_q8_0" => GgmlType::Q8_0,
        "gguf_q5_0" => GgmlType::Q5_0,
        other => {
            return Err(geometry_error(
                "ngram.format",
                format!("table format '{other}' is not gguf_q8_0 or gguf_q5_0"),
            ))
        }
    };
    geom.multipliers = PLE_MULTIPLIERS;
    geom.head_vocab = PLE_HEAD_VOCAB;
    geom.head_offset = PLE_HEAD_OFFSET;
    geom.table_rows = PLE_TABLE_ROWS;
    geom.table_ty = table_ty;
    Ok(())
}

fn validate_mtp_config(file: &LegacyV3File) -> Result<(), FormatError> {
    let mtp = file
        .component("mtp")
        .ok_or_else(|| geometry_error("components.mtp", "missing mtp component"))?;
    let cfg = mtp
        .config
        .as_ref()
        .ok_or_else(|| geometry_error("mtp.config", "missing mtp config"))?;
    let arch = first_architecture(cfg, "architectures")?;
    if arch != "Qwen4ExpMTP" {
        return Err(geometry_error(
            "mtp.architectures",
            format!("architecture '{arch}' is not Qwen4ExpMTP"),
        ));
    }
    cfg_f64_near(cfg, "rope_theta", 1.0e7, 1.0)?;
    cfg_u64(cfg, "num_experts", EXPERT_COUNT as u64)?;
    Ok(())
}

/// Validate the Qwen4 text, n-gram and MTP component configs against the
/// single implemented geometry.
pub fn validate_qwen4_geometry(file: &LegacyV3File) -> Result<Qwen4Geometry, FormatError> {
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
    let model_type = cfg
        .get("model_type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| geometry_error("text.model_type", "missing field"))?;
    if !is_qwen4_text(Some(&arch), Some(model_type)) {
        if arch != "Qwen4ExpForCausalLM" {
            return Err(geometry_error(
                "text.architectures",
                format!("architecture '{arch}' is not Qwen4ExpForCausalLM"),
            ));
        }
        return Err(geometry_error(
            "text.model_type",
            format!("model_type '{model_type}' is not qwen4_exp_text"),
        ));
    }

    // Core dimensions.
    cfg_u64(cfg, "hidden_size", HIDDEN as u64)?;
    cfg_u64(cfg, "vocab_size", VOCAB as u64)?;
    cfg_u64(cfg, "num_hidden_layers", TEXT_LAYERS as u64)?;
    cfg_u64(cfg, "max_position_embeddings", CONTEXT_LENGTH as u64)?;
    cfg_u64(cfg, "num_attention_heads", HEAD_COUNT as u64)?;
    cfg_u64(cfg, "num_key_value_heads", HEAD_COUNT_KV as u64)?;
    cfg_u64(cfg, "head_dim", HEAD_DIM as u64)?;
    // GDN.
    cfg_u64(cfg, "linear_num_key_heads", GDN_KEY_HEADS as u64)?;
    cfg_u64(cfg, "linear_key_head_dim", GDN_HEAD_DIM as u64)?;
    cfg_u64(cfg, "linear_num_value_heads", GDN_VALUE_HEADS as u64)?;
    cfg_u64(cfg, "linear_value_head_dim", GDN_HEAD_DIM as u64)?;
    cfg_u64(cfg, "linear_conv_kernel_dim", GDN_CONV_KERNEL as u64)?;
    // Hyper-connections.
    cfg_u64(cfg, "hc_count", HC_STREAMS as u64)?;
    cfg_u64(cfg, "hc_lowrank", HC_LOWRANK as u64)?;
    // Indexer.
    cfg_u64(cfg, "indexer_n_heads", INDEXER_HEADS as u64)?;
    cfg_u64(cfg, "indexer_head_dim", INDEXER_HEAD_DIM as u64)?;
    cfg_u64(cfg, "indexer_compress_ratio", INDEXER_COMPRESS_RATIO as u64)?;
    cfg_u64(cfg, "indexer_budget", INDEXER_TOP_K as u64)?;
    // MoE.
    cfg_u64(cfg, "num_experts", EXPERT_COUNT as u64)?;
    cfg_u64(cfg, "num_experts_per_tok", EXPERT_USED as u64)?;
    cfg_u64(cfg, "moe_intermediate_size", EXPERT_FF as u64)?;
    cfg_u64(cfg, "shared_expert_intermediate_size", SHARED_FF as u64)?;
    // PLE.
    cfg_u64(cfg, "ple_embed_dim", HIDDEN as u64)?;
    cfg_u64(cfg, "ngram_size", PLE_NGRAM_SIZE as u64)?;
    cfg_u64(cfg, "heads_per_ngram", PLE_HEADS_PER_NGRAM as u64)?;
    cfg_u64(cfg, "ngram_vocab_size_base", PLE_VOCAB_BASE)?;
    cfg_u64(cfg, "make_ngram_vocab_size_divisible_by", PLE_TABLE_DIVISOR)?;
    cfg_u64(cfg, "ple_conv_kernel_size", PLE_CONV_KERNEL as u64)?;
    cfg_u64(cfg, "eos_token_id", PLE_EOS_TOKEN as u64)?;
    cfg_u64(cfg, "ngram_seed", PLE_NGRAM_SEED)?;
    cfg_bool(cfg, "tie_word_embeddings", false)?;
    cfg_bool(cfg, "gdn_gate_silu", false)?;
    let rms_eps = cfg_f64_near(cfg, "rms_norm_eps", 1.0e-6, 1.0e-9)? as f32;

    // RoPE parameters.
    let rope = cfg
        .get("rope_parameters")
        .ok_or_else(|| geometry_error("text.rope_parameters", "missing field"))?;
    let rope_theta = cfg_f64_near(rope, "rope_theta", 1.0e7, 1.0)? as f32;
    cfg_f64_near(rope, "partial_rotary_factor", 0.25, 1.0e-9)?;
    let mrope = cfg_u64_array(rope, "mrope_section")?;
    expect_array_eq(
        "text.rope_parameters.mrope_section",
        &mrope,
        &ROPE_SECTIONS[..3],
    )?;

    // Layer schedule.
    let layer_types = cfg_str_array(cfg, "layer_types")?;
    if layer_types.len() != TEXT_LAYERS {
        return Err(geometry_error(
            "text.layer_types",
            format!(
                "expected {TEXT_LAYERS} entries, found {}",
                layer_types.len()
            ),
        ));
    }
    let mut recurrent_layers = Vec::with_capacity(BLOCK_COUNT);
    let mut compress_ratios = Vec::with_capacity(BLOCK_COUNT);
    for (i, kind) in layer_types.iter().enumerate() {
        let expected_full = i % QSA_INTERVAL == QSA_INTERVAL - 1;
        match *kind {
            "linear_attention" if !expected_full => {
                recurrent_layers.push(true);
                compress_ratios.push(0);
            }
            "full_attention" if expected_full => {
                recurrent_layers.push(false);
                compress_ratios.push(INDEXER_COMPRESS_RATIO as u32);
            }
            other => {
                return Err(geometry_error(
                    &format!("text.layer_types[{i}]"),
                    format!(
                        "layer type '{other}' does not match the implemented schedule (full attention at layers 3, 7, ..., 39)"
                    ),
                ))
            }
        }
    }
    // Block 40 (nextn/MTP) runs sparse attention with the indexer.
    recurrent_layers.push(false);
    compress_ratios.push(INDEXER_COMPRESS_RATIO as u32);
    let ple_layers = cfg_u64_array(cfg, "ple_layers")?;
    expect_array_eq("text.ple_layers", &ple_layers, &[PLE_LAYER as u64])?;

    let mut geom = Qwen4Geometry {
        name: file.name().unwrap_or(ARCH).to_string(),
        rms_eps,
        rope_theta,
        recurrent_layers,
        compress_ratios,
        multipliers: PLE_MULTIPLIERS,
        head_vocab: PLE_HEAD_VOCAB,
        head_offset: PLE_HEAD_OFFSET,
        table_rows: PLE_TABLE_ROWS,
        table_ty: GgmlType::Q8_0,
    };
    validate_ngram_config(file, &mut geom)?;
    validate_mtp_config(file)?;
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
/// tokenizer resources and validate the Qwen4 tokenizer contract.
pub fn synthesize_qwen4_tokenizer(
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
                "the Qwen4 adapter reads the tokenizer from the container's embedded resources"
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
        // Intentionally ignore the embedded generation_config.json: this
        // export lists eos_token_id as [248046, 248044], while qwen4exp's
        // tokenizer contract is the scalar EOS 248046 supplied by
        // tokenizer_config.json. Merging the generation_config list would make
        // tokenizer.ggml.eos_token_id an array (plus an extra stop id).
        generation_config: None,
        chat_template_jinja: chat_template.as_deref(),
        allow_ignore_merges: true,
    };
    let ids = TokenizerIds {
        bos_token_id: Some(ENDOFTEXT_TOKEN),
        eos_token_ids: vec![EOS_TOKEN],
        pad_token_id: Some(ENDOFTEXT_TOKEN),
    };
    let mut tok = synthesize_tokenizer_from_resources(file.path(), &resources, &ids)?;
    let mut warnings = std::mem::take(&mut tok.warnings);
    if tok.vocab_size > VOCAB {
        return Err(tok_invalid(
            file,
            format!(
                "tokenizer vocabulary size {} exceeds model vocab_size {VOCAB}",
                tok.vocab_size
            ),
        ));
    }
    if tok.vocab_size < VOCAB {
        let real_vocab = tok.vocab_size;
        let padded = tok.pad_vocab(VOCAB)?;
        warnings.push(format!(
            "tokenizer vocabulary ({real_vocab} tokens) padded with {padded} UNUSED entries to match vocab_size {VOCAB}"
        ));
    }
    tok.metadata.insert(
        "tokenizer.ggml.clean_spaces".to_string(),
        Value::Bool(false),
    );

    if tok.pre_type.as_deref() != Some("qwen4") {
        return Err(tok_invalid(
            file,
            format!(
                "tokenizer pre-tokenizer is {:?}; qwen4exp requires \"qwen4\"",
                tok.pre_type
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
    expect_u32("tokenizer.ggml.eos_token_id", EOS_TOKEN)?;
    expect_u32("tokenizer.ggml.padding_token_id", ENDOFTEXT_TOKEN)?;
    expect_u32("tokenizer.ggml.bos_token_id", ENDOFTEXT_TOKEN)?;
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
    let tokens_len = tok
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.as_array())
        .map(<[Value]>::len)
        .unwrap_or(0);
    let types_len = tok
        .metadata
        .get("tokenizer.ggml.token_type")
        .and_then(|v| v.as_array())
        .map(<[Value]>::len)
        .unwrap_or(0);
    let merges_len = tok
        .metadata
        .get("tokenizer.ggml.merges")
        .and_then(|v| v.as_array())
        .map(<[Value]>::len)
        .unwrap_or(0);
    if tokens_len != VOCAB || types_len != VOCAB {
        return Err(tok_invalid(
            file,
            format!(
                "tokenizer has {tokens_len} tokens and {types_len} token types; expected {VOCAB}"
            ),
        ));
    }
    if merges_len != 247_587 {
        return Err(tok_invalid(
            file,
            format!("tokenizer has {merges_len} merges; expected 247587"),
        ));
    }
    if token_at(&tok, ENDOFTEXT_TOKEN as usize) != Some("<|endoftext|>")
        || token_at(&tok, 248_045) != Some("<|im_start|>")
        || token_at(&tok, EOS_TOKEN as usize) != Some("<|im_end|>")
    {
        return Err(tok_invalid(
            file,
            "control token ids 248044..248046 do not match the expected vocabulary",
        ));
    }
    if token_at(&tok, PLE_IMAGE_TOKEN as usize) != Some("<|image_pad|>") {
        return Err(tok_invalid(
            file,
            format!(
                "token id {PLE_IMAGE_TOKEN} is not the expected <|image_pad|> PLE marker token"
            ),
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

fn bool_array(values: &[bool]) -> Value {
    Value::Array {
        ty: 7,
        values: values.iter().map(|&v| Value::Bool(v)).collect(),
    }
}

fn u64_array(values: &[u64]) -> Value {
    Value::Array {
        ty: 10,
        values: values.iter().map(|&v| Value::U64(v)).collect(),
    }
}

/// Build the complete GGUF metadata map expected by `Qwen4ExpConfig::from_gguf`.
pub fn qwen4_metadata(geom: &Qwen4Geometry, tok: &SynthTokenizer) -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert("general.architecture".into(), Value::String(ARCH.into()));
    m.insert("general.type".into(), Value::String("model".into()));
    m.insert("general.name".into(), Value::String(geom.name.clone()));
    m.insert(
        "general.source_format".into(),
        Value::String("legacy_v3".into()),
    );
    m.insert(
        "qwen4exp.block_count".into(),
        Value::U32(BLOCK_COUNT as u32),
    );
    m.insert(
        "qwen4exp.context_length".into(),
        Value::U32(CONTEXT_LENGTH as u32),
    );
    m.insert(
        "qwen4exp.embedding_length".into(),
        Value::U32(HIDDEN as u32),
    );
    m.insert(
        "qwen4exp.attention.head_count".into(),
        Value::U32(HEAD_COUNT as u32),
    );
    m.insert(
        "qwen4exp.attention.head_count_kv".into(),
        Value::U32(HEAD_COUNT_KV as u32),
    );
    m.insert(
        "qwen4exp.attention.key_length".into(),
        Value::U32(HEAD_DIM as u32),
    );
    m.insert(
        "qwen4exp.attention.value_length".into(),
        Value::U32(HEAD_DIM as u32),
    );
    m.insert(
        "qwen4exp.attention.layer_norm_rms_epsilon".into(),
        Value::F32(geom.rms_eps),
    );
    m.insert(
        "qwen4exp.rope.dimension_sections".into(),
        u32_array(&[
            ROPE_SECTIONS[0] as u32,
            ROPE_SECTIONS[1] as u32,
            ROPE_SECTIONS[2] as u32,
            ROPE_SECTIONS[3] as u32,
        ]),
    );
    m.insert(
        "qwen4exp.rope.freq_base".into(),
        Value::F32(geom.rope_theta),
    );
    m.insert(
        "qwen4exp.rope.dimension_count".into(),
        Value::U32(ROPE_DIM as u32),
    );
    m.insert(
        "qwen4exp.expert_count".into(),
        Value::U32(EXPERT_COUNT as u32),
    );
    m.insert(
        "qwen4exp.expert_used_count".into(),
        Value::U32(EXPERT_USED as u32),
    );
    m.insert(
        "qwen4exp.expert_feed_forward_length".into(),
        Value::U32(EXPERT_FF as u32),
    );
    m.insert(
        "qwen4exp.expert_shared_feed_forward_length".into(),
        Value::U32(SHARED_FF as u32),
    );
    m.insert("qwen4exp.nextn_predict_layers".into(), Value::U32(1));
    m.insert(
        "qwen4exp.ssm.conv_kernel".into(),
        Value::U32(GDN_CONV_KERNEL as u32),
    );
    m.insert(
        "qwen4exp.ssm.state_size".into(),
        Value::U32(GDN_HEAD_DIM as u32),
    );
    m.insert(
        "qwen4exp.ssm.group_count".into(),
        Value::U32(GDN_KEY_HEADS as u32),
    );
    m.insert(
        "qwen4exp.ssm.time_step_rank".into(),
        Value::U32(GDN_VALUE_HEADS as u32),
    );
    m.insert(
        "qwen4exp.ssm.inner_size".into(),
        Value::U32((GDN_VALUE_HEADS * GDN_HEAD_DIM) as u32),
    );
    m.insert(
        "qwen4exp.attention.recurrent_layers".into(),
        bool_array(&geom.recurrent_layers),
    );
    m.insert(
        "qwen4exp.full_attention_interval".into(),
        Value::U32(QSA_INTERVAL as u32),
    );
    m.insert(
        "qwen4exp.hyper_connection.count".into(),
        Value::U32(HC_STREAMS as u32),
    );
    m.insert(
        "qwen4exp.hyper_connection.low_rank".into(),
        Value::U32(HC_LOWRANK as u32),
    );
    m.insert(
        "qwen4exp.attention.indexer.head_count".into(),
        Value::U32(INDEXER_HEADS as u32),
    );
    m.insert(
        "qwen4exp.attention.indexer.key_length".into(),
        Value::U32(INDEXER_HEAD_DIM as u32),
    );
    m.insert(
        "qwen4exp.attention.indexer.top_k".into(),
        Value::U32(INDEXER_TOP_K as u32),
    );
    m.insert(
        "qwen4exp.attention.compress_ratios".into(),
        i32_array_from_u32(&geom.compress_ratios),
    );
    m.insert("qwen4exp.ple.layers".into(), u32_array(&[PLE_LAYER as u32]));
    m.insert(
        "qwen4exp.ple.ngram_size".into(),
        Value::U32(PLE_NGRAM_SIZE as u32),
    );
    m.insert(
        "qwen4exp.ple.heads_per_ngram".into(),
        Value::U32(PLE_HEADS_PER_NGRAM as u32),
    );
    m.insert(
        "qwen4exp.ple.conv_kernel".into(),
        Value::U32(PLE_CONV_KERNEL as u32),
    );
    m.insert(
        "qwen4exp.ple.eos_token_id".into(),
        Value::U32(PLE_EOS_TOKEN),
    );
    m.insert(
        "qwen4exp.ple.image_token_id".into(),
        Value::U32(PLE_IMAGE_TOKEN),
    );
    m.insert(
        "qwen4exp.embedding_length_per_layer_input".into(),
        Value::U32(HIDDEN_PER_LAYER_INPUT as u32),
    );
    m.insert(
        "qwen4exp.ple.layer_multipliers".into(),
        u64_array(&geom.multipliers),
    );
    m.insert(
        "qwen4exp.ple.head_offsets".into(),
        u64_array(&geom.head_offset),
    );
    m.insert(
        "qwen4exp.ple.head_vocab_sizes".into(),
        u64_array(&geom.head_vocab),
    );
    for (k, v) in &tok.metadata {
        m.insert(k.clone(), v.clone());
    }
    // `qwen4exp` debug self-check of the schema constant discipline.
    debug_assert_eq!(
        geom.recurrent_layers.len(),
        BLOCK_COUNT,
        "recurrent layer schedule must cover all blocks"
    );
    m
}

// ---------------------------------------------------------------------------
// Expected tensor inventory (mirrors Qwen4ExpConfig::validate_tensors)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum TypeRule {
    Exact(GgmlType),
    OneOf(&'static [GgmlType]),
}

fn is_qsa_layer(layer: usize) -> bool {
    layer == NEXTN_LAYER || (layer < TEXT_LAYERS && layer % QSA_INTERVAL == QSA_INTERVAL - 1)
}

fn expected_tensors() -> BTreeMap<String, (Vec<u64>, TypeRule)> {
    const KQUANTS: &[GgmlType] = &[GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K];
    let mut out = BTreeMap::new();
    let hidden = HIDDEN as u64;
    let vocab = VOCAB as u64;
    let width = (HC_STREAMS * HIDDEN) as u64;
    let lowrank = HC_LOWRANK as u64;
    let streams = HC_STREAMS as u64;
    let q_rows = (HEAD_COUNT * HEAD_DIM) as u64;
    let kv_rows = (HEAD_COUNT_KV * HEAD_DIM) as u64;
    let vdim = (GDN_VALUE_HEADS * GDN_HEAD_DIM) as u64;
    let conv_channels = (2 * GDN_KEY_HEADS * GDN_HEAD_DIM + GDN_VALUE_HEADS * GDN_HEAD_DIM) as u64;
    let ff = EXPERT_FF as u64;
    let ff_shared = SHARED_FF as u64;
    let experts = EXPERT_COUNT as u64;
    let q8 = TypeRule::Exact(GgmlType::Q8_0);
    let f32t = TypeRule::Exact(GgmlType::F32);
    let bf16 = TypeRule::Exact(GgmlType::BF16);
    let mut add = |name: String, dims: Vec<u64>, rule: TypeRule| {
        out.insert(name, (dims, rule));
    };
    add("token_embd.weight".into(), vec![hidden, vocab], q8);
    add("output.weight".into(), vec![hidden, vocab], q8);
    add("output_hc_norm.weight".into(), vec![width], f32t);
    add("output_hc_down.weight".into(), vec![width, lowrank], q8);
    add("output_hc_up.weight".into(), vec![lowrank, width], q8);
    add(
        "per_layer_token_embd.weight".into(),
        vec![HIDDEN_PER_LAYER_INPUT as u64, PLE_TABLE_ROWS],
        TypeRule::OneOf(&[GgmlType::Q5_0, GgmlType::Q8_0]),
    );
    for layer in 0..BLOCK_COUNT {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let is_qsa = is_qsa_layer(layer);
        add(p("hc_attn_norm.weight"), vec![width], f32t);
        add(
            p("hc_attn_down_inject.weight"),
            vec![width, lowrank + streams],
            q8,
        );
        add(p("hc_attn_up.weight"), vec![lowrank, width], q8);
        add(p("hc_ffn_norm.weight"), vec![width], f32t);
        add(
            p("hc_ffn_down_inject.weight"),
            vec![width, lowrank + streams],
            q8,
        );
        add(p("hc_ffn_up.weight"), vec![lowrank, width], q8);
        add(p("ffn_gate_inp.weight"), vec![hidden, experts], f32t);
        add(p("ffn_gate_inp_shexp.weight"), vec![hidden], f32t);
        add(p("ffn_gate_shexp.weight"), vec![hidden, ff_shared], q8);
        add(p("ffn_up_shexp.weight"), vec![hidden, ff_shared], q8);
        add(p("ffn_down_shexp.weight"), vec![ff_shared, hidden], q8);
        let (gate_rule, down_rule) = if layer == NEXTN_LAYER {
            (q8, q8)
        } else {
            (TypeRule::OneOf(KQUANTS), TypeRule::OneOf(KQUANTS))
        };
        add(
            p("ffn_gate_exps.weight"),
            vec![hidden, ff, experts],
            gate_rule,
        );
        add(
            p("ffn_up_exps.weight"),
            vec![hidden, ff, experts],
            gate_rule,
        );
        add(
            p("ffn_down_exps.weight"),
            vec![ff, hidden, experts],
            down_rule,
        );
        if is_qsa {
            add(p("attn_q.weight"), vec![hidden, 2 * q_rows], q8);
            add(p("attn_k.weight"), vec![hidden, kv_rows], q8);
            add(p("attn_v.weight"), vec![hidden, kv_rows], q8);
            add(p("attn_output.weight"), vec![q_rows, hidden], q8);
            add(p("attn_q_norm.weight"), vec![HEAD_DIM as u64], f32t);
            add(p("attn_k_norm.weight"), vec![HEAD_DIM as u64], f32t);
            add(
                p("indexer.q_proj.weight"),
                vec![hidden, (INDEXER_HEADS * INDEXER_HEAD_DIM) as u64],
                bf16,
            );
            add(
                p("indexer.k_proj.weight"),
                vec![hidden, INDEXER_HEAD_DIM as u64],
                bf16,
            );
            add(
                p("indexer.q_norm.weight"),
                vec![INDEXER_HEAD_DIM as u64],
                f32t,
            );
            add(
                p("indexer.k_norm.weight"),
                vec![INDEXER_HEAD_DIM as u64],
                f32t,
            );
        } else {
            add(
                p("attn_qkv_gate.weight"),
                vec![hidden, conv_channels + vdim],
                q8,
            );
            add(
                p("ssm_beta_alpha.weight"),
                vec![hidden, 2 * GDN_VALUE_HEADS as u64],
                q8,
            );
            add(p("ssm_a"), vec![GDN_VALUE_HEADS as u64], f32t);
            add(p("ssm_dt.bias"), vec![GDN_VALUE_HEADS as u64], f32t);
            add(
                p("ssm_conv1d.weight"),
                vec![GDN_CONV_KERNEL as u64, conv_channels],
                f32t,
            );
            add(p("ssm_norm.weight"), vec![GDN_HEAD_DIM as u64], f32t);
            add(p("ssm_out.weight"), vec![vdim, hidden], q8);
        }
        if layer == PLE_LAYER {
            add(p("ple_key.weight"), vec![hidden, width], q8);
            add(p("ple_value.weight"), vec![hidden, hidden], q8);
            add(p("ple_norm_key.weight"), vec![width], f32t);
            add(p("ple_norm_query.weight"), vec![width], f32t);
            add(p("ple_norm_conv.weight"), vec![width], f32t);
            add(
                p("ple_conv1d.weight"),
                vec![PLE_CONV_KERNEL as u64, width],
                bf16,
            );
        }
        if layer == NEXTN_LAYER {
            add(p("nextn.eh_proj.weight"), vec![2 * hidden, hidden], q8);
            add(p("nextn.enorm.weight"), vec![hidden], f32t);
            add(p("nextn.hnorm.weight"), vec![width], f32t);
            add(p("nextn.hc_head_norm.weight"), vec![width], f32t);
            add(p("nextn.hc_head_down.weight"), vec![width, lowrank], q8);
            add(p("nextn.hc_head_up.weight"), vec![lowrank, width], q8);
        }
    }
    out
}

/// Validate a mapped plan against the canonical `qwen4exp` tensor inventory.
pub fn validate_plan(plan: &[PlannedTensor]) -> Result<(), FormatError> {
    let expected = expected_tensors();
    if plan.len() != expected.len() || expected.len() != 912 {
        return Err(layout(format!(
            "legacy v3 adapter produced {} tensors; expected 912 for the qwen4exp layout",
            plan.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for t in plan {
        let Some((dims, rule)) = expected.get(&t.name) else {
            return Err(layout(format!(
                "legacy v3 adapter produced unexpected tensor '{}'",
                t.name
            )));
        };
        if t.dims != *dims {
            return Err(layout(format!(
                "legacy v3 adapter produced tensor '{}' with shape {:?}, expected {dims:?}",
                t.name, t.dims
            )));
        }
        let ok = match rule {
            TypeRule::Exact(ty) => t.ty == *ty,
            TypeRule::OneOf(tys) => tys.contains(&t.ty),
        };
        if !ok {
            return Err(layout(format!(
                "legacy v3 adapter produced tensor '{}' with type {}, which qwen4exp does not accept",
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
                "legacy v3 adapter produced duplicate tensor '{}'",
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
            "legacy v3 adapter is missing {} expected tensor(s): {}",
            missing.len(),
            listed.join(", ")
        )));
    }
    let types: HashMap<&str, GgmlType> = plan.iter().map(|t| (t.name.as_str(), t.ty)).collect();
    for layer in 0..BLOCK_COUNT {
        let gate = format!("blk.{layer}.ffn_gate_exps.weight");
        let up = format!("blk.{layer}.ffn_up_exps.weight");
        let down = format!("blk.{layer}.ffn_down_exps.weight");
        let gate_ty = types[gate.as_str()];
        let up_ty = types[up.as_str()];
        let down_ty = types[down.as_str()];
        if gate_ty != up_ty {
            return Err(layout(format!(
                "{gate}: expert gate type {} differs from up type {}",
                gate_ty.name(),
                up_ty.name()
            )));
        }
        let allowed: &[GgmlType] = if layer == NEXTN_LAYER {
            &[GgmlType::Q8_0]
        } else {
            &[GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K]
        };
        if !allowed.contains(&gate_ty) || !allowed.contains(&down_ty) {
            return Err(layout(format!(
                "blk.{layer}: routed expert types ({} / {}) are not accepted for this block",
                gate_ty.name(),
                down_ty.name()
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Binding -> GGUF plan mapping
// ---------------------------------------------------------------------------

struct Mapper<'a> {
    file: &'a LegacyV3File,
    geom: &'a Qwen4Geometry,
    tensors: Vec<PlannedTensor>,
    names: BTreeSet<String>,
    used: BTreeSet<String>,
    materialize_bytes: u64,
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

/// Verify that `s` is exactly the slice `[elem_start, elem_start + elem_count)`
/// of its tensor object.
fn check_slice(
    s: &ResolvedBinding,
    ty: GgmlType,
    shape: &[u64],
    elem_start: u64,
    what: &str,
) -> Result<(), FormatError> {
    check_ty(s, ty, what)?;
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
    fn new(file: &'a LegacyV3File, geom: &'a Qwen4Geometry) -> Self {
        Self {
            file,
            geom,
            tensors: Vec::with_capacity(912),
            names: BTreeSet::new(),
            used: BTreeSet::new(),
            materialize_bytes: 0,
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

    fn obj_range(obj: &TensorObject, rel_byte: u64, len: u64) -> ByteRange {
        ByteRange {
            shard: 0,
            offset: obj.abs_offset + rel_byte,
            len,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_tensor(
        &mut self,
        name: &str,
        dims: &[u64],
        ty: GgmlType,
        source_ty: GgmlType,
        data: PlannedData,
        source: &str,
    ) -> Result<(), FormatError> {
        if !self.names.insert(name.to_string()) {
            return Err(layout(format!(
                "multiple legacy v3 bindings map to GGUF tensor '{name}' (latest: {source})"
            )));
        }
        let numel = product(dims, name)?;
        let byte_len = tensor_byte_len(ty, numel).map_err(|e| {
            layout(format!(
                "mapped tensor '{name}' shape {dims:?} is invalid for {}: {e}",
                ty.name()
            ))
        })?;
        let src_bytes = data
            .ranges()
            .iter()
            .try_fold(0u64, |acc, r| acc.checked_add(r.len))
            .ok_or_else(|| layout(format!("source byte count for '{name}' overflows u64")))?;
        match &data {
            PlannedData::F32Op(op) => {
                if ty != GgmlType::F32 {
                    return Err(layout(format!(
                        "element transform for '{name}' must produce F32, not {}",
                        ty.name()
                    )));
                }
                if op.range.len != src_bytes {
                    return Err(layout(format!(
                        "element transform for '{name}' has inconsistent source ranges"
                    )));
                }
                if op.op == F32Op::F32NegExpDeinterleave && numel != 32 {
                    return Err(layout(format!(
                        "a_log transform requires 32 elements, tensor '{name}' has {numel}"
                    )));
                }
                if op.op == F32Op::GdnConv1d && numel != (GDN_CONV_KERNEL * CONV_CHANNELS) as u64 {
                    return Err(layout(format!(
                        "GDN convolution transform requires {} elements, tensor '{name}' has {numel}",
                        GDN_CONV_KERNEL * CONV_CHANNELS
                    )));
                }
            }
            _ => {
                if source_ty == ty {
                    if src_bytes != byte_len {
                        return Err(layout(format!(
                            "mapped tensor '{name}' source ranges total {src_bytes} bytes, expected {byte_len}"
                        )));
                    }
                } else {
                    let expected_src = tensor_byte_len(source_ty, numel).map_err(|e| {
                        layout(format!(
                            "mapped tensor '{name}' source type {} is invalid for {dims:?}: {e}",
                            source_ty.name()
                        ))
                    })?;
                    if src_bytes != expected_src {
                        return Err(layout(format!(
                            "mapped tensor '{name}' source ranges total {src_bytes} bytes, expected {expected_src} for {} -> {}",
                            source_ty.name(),
                            ty.name()
                        )));
                    }
                    if ty != GgmlType::F32 {
                        return Err(layout(format!(
                            "unsupported cast {} -> {} for mapped tensor '{name}'",
                            source_ty.name(),
                            ty.name()
                        )));
                    }
                }
            }
        }
        let materialized = data.is_copy() || source_ty != ty;
        if materialized {
            self.materialize_bytes = self
                .materialize_bytes
                .checked_add(byte_len)
                .ok_or_else(|| layout("materialized byte count overflows u64"))?;
        }
        self.tensors.push(PlannedTensor {
            name: name.to_string(),
            dims: dims.to_vec(),
            ty,
            source_ty,
            numel,
            byte_len,
            data,
            source: source.to_string(),
        });
        Ok(())
    }

    fn add_range(
        &mut self,
        name: &str,
        src: &str,
        s: &ResolvedBinding,
        ty: GgmlType,
        dims: &[u64],
        source: &str,
    ) -> Result<(), FormatError> {
        check_ty(s, ty, src)?;
        let data = PlannedData::Range(ByteRange {
            shard: 0,
            offset: s.abs_offset,
            len: s.byte_len,
        });
        self.add_tensor(name, dims, ty, ty, data, source)
    }

    fn add_copy(
        &mut self,
        name: &str,
        ty: GgmlType,
        dims: &[u64],
        ranges: Vec<ByteRange>,
        source: &str,
    ) -> Result<(), FormatError> {
        self.add_tensor(name, dims, ty, ty, PlannedData::Copy(ranges), source)
    }

    fn add_cast_f32(
        &mut self,
        name: &str,
        src: &str,
        s: &ResolvedBinding,
        dims: &[u64],
        source: &str,
    ) -> Result<(), FormatError> {
        if s.ty == GgmlType::F32 || s.ty.block_size() != 1 {
            return Err(layout(format!(
                "binding '{src}' stores {} and cannot be cast to F32 for '{name}'",
                s.ty.name()
            )));
        }
        let data = PlannedData::Range(ByteRange {
            shard: 0,
            offset: s.abs_offset,
            len: s.byte_len,
        });
        self.add_tensor(name, dims, GgmlType::F32, s.ty, data, source)
    }

    fn add_f32op(
        &mut self,
        name: &str,
        src: &str,
        s: &ResolvedBinding,
        dims: &[u64],
        op: F32Op,
        source: &str,
    ) -> Result<(), FormatError> {
        let expected_src = match op {
            F32Op::Bf16AddOne | F32Op::Bf16ToF32 | F32Op::GdnConv1d => GgmlType::BF16,
            F32Op::F16AddOne | F32Op::F16ToF32 => GgmlType::F16,
            F32Op::F32AddOne | F32Op::F32NegExpDeinterleave => GgmlType::F32,
        };
        check_ty(s, expected_src, src)?;
        let numel = product(dims, name)?;
        let expected_src_bytes = tensor_byte_len(expected_src, numel).map_err(|e| {
            layout(format!(
                "tensor '{name}' dimensions {dims:?} are invalid for {}: {e}",
                expected_src.name()
            ))
        })?;
        if s.byte_len != expected_src_bytes {
            return Err(layout(format!(
                "binding '{src}' has {} bytes, expected {expected_src_bytes} for '{name}'",
                s.byte_len
            )));
        }
        let data = PlannedData::F32Op(F32OpPlan {
            op,
            range: ByteRange {
                shard: 0,
                offset: s.abs_offset,
                len: s.byte_len,
            },
        });
        self.add_tensor(name, dims, GgmlType::F32, expected_src, data, source)
    }

    // ---- global tensors ----

    fn map_globals(&mut self) -> Result<(), FormatError> {
        let v = VOCAB as u64;
        let h = HIDDEN as u64;
        let s = self.slice("text/token_embedding")?;
        check_shape(&s, &[v, h], "text/token_embedding")?;
        check_full(&s, "text/token_embedding")?;
        check_ty(&s, GgmlType::Q8_0, "text/token_embedding")?;
        self.add_range(
            "token_embd.weight",
            "text/token_embedding",
            &s,
            GgmlType::Q8_0,
            &[h, v],
            "text/token_embedding",
        )?;

        let s = self.slice("text/output_head")?;
        check_shape(&s, &[v, h], "text/output_head")?;
        check_full(&s, "text/output_head")?;
        check_ty(&s, GgmlType::Q8_0, "text/output_head")?;
        self.add_range(
            "output.weight",
            "text/output_head",
            &s,
            GgmlType::Q8_0,
            &[h, v],
            "text/output_head",
        )?;

        let width = (HC_STREAMS * HIDDEN) as u64;
        let lowrank = HC_LOWRANK as u64;
        let s = self.slice("text/final_mixer/norm")?;
        check_shape(&s, &[width], "text/final_mixer/norm")?;
        self.add_f32op(
            "output_hc_norm.weight",
            "text/final_mixer/norm",
            &s,
            &[width],
            F32Op::Bf16AddOne,
            "text/final_mixer/norm (+1)",
        )?;
        let s = self.slice("text/final_mixer/down")?;
        check_shape(&s, &[lowrank, width], "text/final_mixer/down")?;
        check_full(&s, "text/final_mixer/down")?;
        check_ty(&s, GgmlType::Q8_0, "text/final_mixer/down")?;
        self.add_range(
            "output_hc_down.weight",
            "text/final_mixer/down",
            &s,
            GgmlType::Q8_0,
            &[width, lowrank],
            "text/final_mixer/down",
        )?;
        let s = self.slice("text/final_mixer/up")?;
        check_shape(&s, &[width, lowrank], "text/final_mixer/up")?;
        check_full(&s, "text/final_mixer/up")?;
        check_ty(&s, GgmlType::Q8_0, "text/final_mixer/up")?;
        self.add_range(
            "output_hc_up.weight",
            "text/final_mixer/up",
            &s,
            GgmlType::Q8_0,
            &[lowrank, width],
            "text/final_mixer/up",
        )?;

        // PLE n-gram table (Q8_0 in the container; zero-copy).
        let s = self.slice("ngram/table")?;
        check_full(&s, "ngram/table")?;
        check_shape(&s, &[PLE_TABLE_ROWS, PLE_TABLE_ROW_WIDTH], "ngram/table")?;
        check_ty(&s, self.geom.table_ty, "ngram/table")?;
        self.add_range(
            "per_layer_token_embd.weight",
            "ngram/table",
            &s,
            self.geom.table_ty,
            &[PLE_TABLE_ROW_WIDTH, PLE_TABLE_ROWS],
            "ngram/table",
        )?;
        Ok(())
    }

    fn map_mtp_globals(&mut self) -> Result<(), FormatError> {
        let width = (HC_STREAMS * HIDDEN) as u64;
        let lowrank = HC_LOWRANK as u64;
        let hidden = HIDDEN as u64;

        let s = self.slice("mtp/embedding_norm")?;
        check_shape(&s, &[hidden], "mtp/embedding_norm")?;
        check_full(&s, "mtp/embedding_norm")?;
        self.add_f32op(
            "blk.40.nextn.enorm.weight",
            "mtp/embedding_norm",
            &s,
            &[hidden],
            F32Op::Bf16AddOne,
            "mtp/embedding_norm (+1)",
        )?;
        let s = self.slice("mtp/hidden_norm")?;
        check_shape(&s, &[width], "mtp/hidden_norm")?;
        check_full(&s, "mtp/hidden_norm")?;
        self.add_f32op(
            "blk.40.nextn.hnorm.weight",
            "mtp/hidden_norm",
            &s,
            &[width],
            F32Op::Bf16AddOne,
            "mtp/hidden_norm (+1)",
        )?;
        let s = self.slice("mtp/final_mixer/norm")?;
        check_shape(&s, &[width], "mtp/final_mixer/norm")?;
        check_full(&s, "mtp/final_mixer/norm")?;
        self.add_f32op(
            "blk.40.nextn.hc_head_norm.weight",
            "mtp/final_mixer/norm",
            &s,
            &[width],
            F32Op::Bf16AddOne,
            "mtp/final_mixer/norm (+1)",
        )?;
        let s = self.slice("mtp/final_mixer/down")?;
        check_shape(&s, &[lowrank, width], "mtp/final_mixer/down")?;
        check_full(&s, "mtp/final_mixer/down")?;
        check_ty(&s, GgmlType::Q8_0, "mtp/final_mixer/down")?;
        self.add_range(
            "blk.40.nextn.hc_head_down.weight",
            "mtp/final_mixer/down",
            &s,
            GgmlType::Q8_0,
            &[width, lowrank],
            "mtp/final_mixer/down",
        )?;
        let s = self.slice("mtp/final_mixer/up")?;
        check_shape(&s, &[width, lowrank], "mtp/final_mixer/up")?;
        check_full(&s, "mtp/final_mixer/up")?;
        check_ty(&s, GgmlType::Q8_0, "mtp/final_mixer/up")?;
        self.add_range(
            "blk.40.nextn.hc_head_up.weight",
            "mtp/final_mixer/up",
            &s,
            GgmlType::Q8_0,
            &[lowrank, width],
            "mtp/final_mixer/up",
        )?;

        // eh_proj = row interleave of fc_embedding and fc_hidden rows.
        let emb = self.slice("mtp/fc_embedding")?;
        let hid = self.slice("mtp/fc_hidden")?;
        for (s, what) in [(&emb, "mtp/fc_embedding"), (&hid, "mtp/fc_hidden")] {
            check_shape(s, &[hidden, hidden], what)?;
            check_full(s, what)?;
            check_ty(s, GgmlType::Q8_0, what)?;
        }
        let row_bytes = tensor_byte_len(GgmlType::Q8_0, hidden)
            .map_err(|e| layout(format!("invalid eh_proj row size: {e}")))?;
        let mut ranges = Vec::with_capacity(2 * HIDDEN);
        for r in 0..hidden {
            ranges.push(ByteRange {
                shard: 0,
                offset: emb.abs_offset + r * row_bytes,
                len: row_bytes,
            });
            ranges.push(ByteRange {
                shard: 0,
                offset: hid.abs_offset + r * row_bytes,
                len: row_bytes,
            });
        }
        self.add_copy(
            "blk.40.nextn.eh_proj.weight",
            GgmlType::Q8_0,
            &[2 * hidden, hidden],
            ranges,
            "mtp/fc_embedding + mtp/fc_hidden (row interleave)",
        )
    }

    // ---- per-layer tensors ----

    fn map_hc(
        &mut self,
        layer: usize,
        prefix: &str,
        kind: &str,
        norm_out: &str,
        down_inject_out: &str,
        up_out: &str,
    ) -> Result<(), FormatError> {
        let width = (HC_STREAMS * HIDDEN) as u64;
        let lowrank = HC_LOWRANK as u64;
        let streams = HC_STREAMS as u64;
        let bnorm = format!("{prefix}/{kind}/norm");
        let s = self.slice(&bnorm)?;
        check_shape(&s, &[width], &bnorm)?;
        check_full(&s, &bnorm)?;
        self.add_f32op(
            norm_out,
            &bnorm,
            &s,
            &[width],
            F32Op::Bf16AddOne,
            &format!("{bnorm} (+1)"),
        )?;

        let bdown = format!("{prefix}/{kind}/down");
        let binject = format!("{prefix}/{kind}/inject");
        let down = self.slice(&bdown)?;
        check_shape(&down, &[lowrank, width], &bdown)?;
        check_full(&down, &bdown)?;
        check_ty(&down, GgmlType::Q8_0, &bdown)?;
        let inject = self.slice(&binject)?;
        check_shape(&inject, &[streams, width], &binject)?;
        check_full(&inject, &binject)?;
        check_ty(&inject, GgmlType::Q8_0, &binject)?;
        self.add_copy(
            down_inject_out,
            GgmlType::Q8_0,
            &[width, lowrank + streams],
            vec![
                ByteRange {
                    shard: 0,
                    offset: down.abs_offset,
                    len: down.byte_len,
                },
                ByteRange {
                    shard: 0,
                    offset: inject.abs_offset,
                    len: inject.byte_len,
                },
            ],
            &format!("{bdown} + {binject}"),
        )?;

        let bup = format!("{prefix}/{kind}/up");
        let s = self.slice(&bup)?;
        check_shape(&s, &[width, lowrank], &bup)?;
        check_full(&s, &bup)?;
        check_ty(&s, GgmlType::Q8_0, &bup)?;
        self.add_range(up_out, &bup, &s, GgmlType::Q8_0, &[lowrank, width], &bup)?;
        let _ = layer;
        Ok(())
    }

    fn map_moe_shared(
        &mut self,
        prefix: &str,
        out: &dyn Fn(&str) -> String,
    ) -> Result<(), FormatError> {
        let hidden = HIDDEN as u64;
        let ff = SHARED_FF as u64;
        let b = |suffix: &str| format!("{prefix}/{suffix}");
        let brouter = b("moe/router");
        let router = self.slice(&brouter)?;
        check_shape(&router, &[EXPERT_COUNT as u64, hidden], &brouter)?;
        check_ty(&router, GgmlType::BF16, &brouter)?;
        self.add_cast_f32(
            &out("ffn_gate_inp.weight"),
            &brouter,
            &router,
            &[hidden, EXPERT_COUNT as u64],
            &brouter,
        )?;
        let bscore = b("moe/shared_score");
        let score = self.slice(&bscore)?;
        check_vector(&score, hidden, &bscore)?;
        check_ty(&score, GgmlType::BF16, &bscore)?;
        self.add_cast_f32(
            &out("ffn_gate_inp_shexp.weight"),
            &bscore,
            &score,
            &[hidden],
            &bscore,
        )?;

        let bg = b("moe/shared/gate");
        let gate = self.slice(&bg)?;
        check_shape(&gate, &[ff, hidden], &bg)?;
        check_ty(&gate, GgmlType::Q8_0, &bg)?;
        self.add_range(
            &out("ffn_gate_shexp.weight"),
            &bg,
            &gate,
            GgmlType::Q8_0,
            &[hidden, ff],
            &bg,
        )?;
        let bu = b("moe/shared/up");
        let up = self.slice(&bu)?;
        check_shape(&up, &[ff, hidden], &bu)?;
        check_ty(&up, GgmlType::Q8_0, &bu)?;
        self.add_range(
            &out("ffn_up_shexp.weight"),
            &bu,
            &up,
            GgmlType::Q8_0,
            &[hidden, ff],
            &bu,
        )?;
        let bd = b("moe/shared/down");
        let down = self.slice(&bd)?;
        check_shape(&down, &[hidden, ff], &bd)?;
        check_full(&down, &bd)?;
        check_ty(&down, GgmlType::Q8_0, &bd)?;
        self.add_range(
            &out("ffn_down_shexp.weight"),
            &bd,
            &down,
            GgmlType::Q8_0,
            &[ff, hidden],
            &bd,
        )?;
        Ok(())
    }

    fn map_experts(
        &mut self,
        layer: usize,
        prefix: &str,
        out: &dyn Fn(&str) -> String,
    ) -> Result<(), FormatError> {
        let hidden = HIDDEN as u64;
        let ff = EXPERT_FF as u64;
        let experts = EXPERT_COUNT as u64;
        let e = experts;

        let down_chunk_elems = (HIDDEN * EXPERT_FF) as u64;
        let down_total_elems = e * down_chunk_elems;
        let gu_chunk_elems = (EXPERT_FF * HIDDEN) as u64;
        let gu_total_elems = e * 2 * gu_chunk_elems;

        let mut down_obj_idx: Option<usize> = None;
        let mut down_ty: Option<GgmlType> = None;
        let mut gu_obj_idx: Option<usize> = None;
        let mut gu_ty: Option<GgmlType> = None;

        for expert in 0..EXPERT_COUNT {
            let dn = format!("{prefix}/moe/experts/{expert}/down");
            let ds = self.slice(&dn)?;
            check_shape(&ds, &[HIDDEN as u64, EXPERT_FF as u64], &dn)?;
            let expected_start = expert as u64 * down_chunk_elems;
            if ds.elem_start != expected_start || ds.elem_count != down_chunk_elems {
                return Err(layout(format!(
                    "binding '{dn}' covers elements {}..{}, expected {expected_start}..{} (expert-major order)",
                    ds.elem_start,
                    ds.elem_start + ds.elem_count,
                    expected_start + down_chunk_elems
                )));
            }
            match down_obj_idx {
                None => {
                    down_obj_idx = Some(ds.object_index);
                    down_ty = Some(ds.ty);
                }
                Some(idx) if idx == ds.object_index => {
                    if down_ty != Some(ds.ty) {
                        return Err(layout(format!(
                            "binding '{dn}' uses {} while earlier down experts use {}",
                            ds.ty.name(),
                            down_ty.unwrap().name()
                        )));
                    }
                }
                Some(_) => {
                    return Err(layout(format!(
                        "binding '{dn}' references a different object than earlier down experts; only one packed down-expert object is supported"
                    )));
                }
            }
            let down_obj = self.object_tensor(&ds);
            if down_obj.numel != down_total_elems {
                return Err(layout(format!(
                    "packed down-expert object '{}' has {} elements, expected {down_total_elems}",
                    down_obj.id, down_obj.numel
                )));
            }

            for (proj, slot) in [("gate", 0u64), ("up", 1u64)] {
                let bn = format!("{prefix}/moe/experts/{expert}/{proj}");
                let gs = self.slice(&bn)?;
                check_shape(&gs, &[EXPERT_FF as u64, HIDDEN as u64], &bn)?;
                let expected_start = (expert as u64 * 2 + slot) * gu_chunk_elems;
                if gs.elem_start != expected_start || gs.elem_count != gu_chunk_elems {
                    return Err(layout(format!(
                        "binding '{bn}' covers elements {}..{}, expected {expected_start}..{} (expert-major gate|up packing)",
                        gs.elem_start,
                        gs.elem_start + gs.elem_count,
                        expected_start + gu_chunk_elems
                    )));
                }
                match gu_obj_idx {
                    None => {
                        gu_obj_idx = Some(gs.object_index);
                        gu_ty = Some(gs.ty);
                    }
                    Some(idx) if idx == gs.object_index => {
                        if gu_ty != Some(gs.ty) {
                            return Err(layout(format!(
                                "binding '{bn}' uses {} while earlier packed gate/up bindings use {}",
                                gs.ty.name(),
                                gu_ty.unwrap().name()
                            )));
                        }
                    }
                    Some(_) => {
                        return Err(layout(format!(
                            "binding '{bn}' references a different object than earlier gate/up experts; only one packed gate/up object is supported"
                        )));
                    }
                }
                let gu_obj = self.object_tensor(&gs);
                if gu_obj.numel != gu_total_elems {
                    return Err(layout(format!(
                        "packed gate/up-expert object '{}' has {} elements, expected {gu_total_elems}",
                        gu_obj.id, gu_obj.numel
                    )));
                }
            }
        }

        let down_obj = {
            let idx = down_obj_idx.ok_or_else(|| layout("no down-expert bindings mapped"))?;
            match &self.file.objects()[idx] {
                Object::Tensor(t) => t,
                Object::Resource(_) => unreachable!(),
            }
        };
        let down_ty = down_ty.expect("down experts mapped");
        let down_full = ResolvedBinding {
            object_index: down_obj_idx.expect("checked above"),
            ty: down_ty,
            abs_offset: down_obj.abs_offset,
            byte_len: down_obj.bytes,
            shape: down_obj.shape.clone(),
            elem_start: 0,
            elem_count: down_obj.numel,
            full_object: true,
        };
        self.add_range(
            &out("ffn_down_exps.weight"),
            "packed down experts",
            &down_full,
            down_ty,
            &[ff, hidden, experts],
            &format!("{prefix}/moe/experts/*/down (full object)"),
        )?;

        let gu_obj = {
            let idx = gu_obj_idx.ok_or_else(|| layout("no gate/up-expert bindings mapped"))?;
            match &self.file.objects()[idx] {
                Object::Tensor(t) => t,
                Object::Resource(_) => unreachable!(),
            }
        };
        let gu_ty = gu_ty.expect("gate/up experts mapped");
        let row_bytes = tensor_byte_len(gu_ty, hidden)
            .map_err(|e| layout(format!("invalid expert row size for {}: {e}", gu_ty.name())))?;
        let chunk_bytes = ff * row_bytes;
        let mut gate_ranges = Vec::with_capacity(EXPERT_COUNT);
        let mut up_ranges = Vec::with_capacity(EXPERT_COUNT);
        for expert in 0..e {
            gate_ranges.push(Self::obj_range(
                gu_obj,
                (2 * expert) * chunk_bytes,
                chunk_bytes,
            ));
            up_ranges.push(Self::obj_range(
                gu_obj,
                (2 * expert + 1) * chunk_bytes,
                chunk_bytes,
            ));
        }
        let _ = layer;
        self.add_copy(
            &out("ffn_gate_exps.weight"),
            gu_ty,
            &[hidden, ff, experts],
            gate_ranges,
            &format!("{prefix}/moe/experts/*/gate (gate|up de-interleave)"),
        )?;
        self.add_copy(
            &out("ffn_up_exps.weight"),
            gu_ty,
            &[hidden, ff, experts],
            up_ranges,
            &format!("{prefix}/moe/experts/*/up (gate|up de-interleave)"),
        )?;
        Ok(())
    }

    fn map_qsa(
        &mut self,
        layer: usize,
        prefix: &str,
        out: &dyn Fn(&str) -> String,
    ) -> Result<(), FormatError> {
        let hidden = HIDDEN as u64;
        let q_rows = (HEAD_COUNT * HEAD_DIM) as u64;
        let kv_rows = (HEAD_COUNT_KV * HEAD_DIM) as u64;
        let b = |suffix: &str| format!("{prefix}/{suffix}");

        // Packed attention query+gate object: [8192, 2048] Q8_0.
        let bq = b("attention/query");
        let bg = b("attention/gate");
        let q = self.slice(&bq)?;
        let g = self.slice(&bg)?;
        check_slice(&q, GgmlType::Q8_0, &[q_rows, hidden], 0, &bq)?;
        check_slice(&g, GgmlType::Q8_0, &[q_rows, hidden], q_rows * hidden, &bg)?;
        if q.object_index != g.object_index {
            return Err(layout(format!(
                "bindings '{bq}' and '{bg}' must belong to the same packed object"
            )));
        }
        let obj = self.object_tensor(&q);
        if obj.shape != [2 * q_rows, hidden] || obj.numel != 2 * q_rows * hidden {
            return Err(layout(format!(
                "packed attention query/gate object '{}' has shape {:?}, expected [{}, {}]",
                obj.id,
                obj.shape,
                2 * q_rows,
                hidden
            )));
        }
        let row_bytes = tensor_byte_len(GgmlType::Q8_0, hidden)
            .map_err(|e| layout(format!("invalid attention row size: {e}")))?;
        let block_rows = HEAD_DIM as u64; // 256-row head blocks
        let block_bytes = block_rows * row_bytes;
        let total_blocks = (2 * q_rows / block_rows) as usize; // 32
        let mut ranges = Vec::with_capacity(total_blocks);
        for gguf_block in 0..total_blocks {
            let cb = attn_q_container_block(gguf_block) as u64;
            ranges.push(Self::obj_range(obj, cb * block_bytes, block_bytes));
        }
        self.add_copy(
            &out("attn_q.weight"),
            GgmlType::Q8_0,
            &[hidden, 2 * q_rows],
            ranges,
            "attention/query + attention/gate (head de-interleave)",
        )?;

        // Packed key/value object: [1024, 2048] Q8_0, no permutation.
        let bk = b("attention/key");
        let bv = b("attention/value");
        let k = self.slice(&bk)?;
        let v = self.slice(&bv)?;
        check_slice(&k, GgmlType::Q8_0, &[kv_rows, hidden], 0, &bk)?;
        check_slice(
            &v,
            GgmlType::Q8_0,
            &[kv_rows, hidden],
            kv_rows * hidden,
            &bv,
        )?;
        self.add_range(
            &out("attn_k.weight"),
            &bk,
            &k,
            GgmlType::Q8_0,
            &[hidden, kv_rows],
            &bk,
        )?;
        self.add_range(
            &out("attn_v.weight"),
            &bv,
            &v,
            GgmlType::Q8_0,
            &[hidden, kv_rows],
            &bv,
        )?;

        let bo = b("attention/output");
        let o = self.slice(&bo)?;
        check_shape(&o, &[hidden, q_rows], &bo)?;
        check_full(&o, &bo)?;
        check_ty(&o, GgmlType::Q8_0, &bo)?;
        self.add_range(
            &out("attn_output.weight"),
            &bo,
            &o,
            GgmlType::Q8_0,
            &[q_rows, hidden],
            &bo,
        )?;

        for (suffix, gguf_suffix, len) in [
            (
                "attention/query_norm",
                "attn_q_norm.weight",
                HEAD_DIM as u64,
            ),
            ("attention/key_norm", "attn_k_norm.weight", HEAD_DIM as u64),
        ] {
            let name = b(suffix);
            let s = self.slice(&name)?;
            check_shape(&s, &[len], &name)?;
            check_full(&s, &name)?;
            self.add_f32op(
                &out(gguf_suffix),
                &name,
                &s,
                &[len],
                F32Op::Bf16AddOne,
                &format!("{name} (+1)"),
            )?;
        }

        // Packed indexer query/key object: [640, 2048] BF16.
        let biq = b("indexer/query");
        let bik = b("indexer/key");
        let iq = self.slice(&biq)?;
        let ik = self.slice(&bik)?;
        let idx_q_rows = (INDEXER_HEADS * INDEXER_HEAD_DIM) as u64;
        let idx_k_rows = INDEXER_HEAD_DIM as u64;
        check_slice(&iq, GgmlType::BF16, &[idx_q_rows, hidden], 0, &biq)?;
        check_slice(
            &ik,
            GgmlType::BF16,
            &[idx_k_rows, hidden],
            idx_q_rows * hidden,
            &bik,
        )?;
        self.add_range(
            &out("indexer.q_proj.weight"),
            &biq,
            &iq,
            GgmlType::BF16,
            &[hidden, idx_q_rows],
            &biq,
        )?;
        self.add_range(
            &out("indexer.k_proj.weight"),
            &bik,
            &ik,
            GgmlType::BF16,
            &[hidden, idx_k_rows],
            &bik,
        )?;
        for (suffix, gguf_suffix) in [
            ("indexer/query_norm", "indexer.q_norm.weight"),
            ("indexer/key_norm", "indexer.k_norm.weight"),
        ] {
            let name = b(suffix);
            let s = self.slice(&name)?;
            check_shape(&s, &[INDEXER_HEAD_DIM as u64], &name)?;
            check_full(&s, &name)?;
            self.add_f32op(
                &out(gguf_suffix),
                &name,
                &s,
                &[INDEXER_HEAD_DIM as u64],
                F32Op::Bf16AddOne,
                &format!("{name} (+1)"),
            )?;
        }
        let _ = layer;
        Ok(())
    }

    fn map_gdn(&mut self, prefix: &str, out: &dyn Fn(&str) -> String) -> Result<(), FormatError> {
        let hidden = HIDDEN as u64;
        let q_rows = (GDN_KEY_HEADS * GDN_HEAD_DIM) as u64; // 2048
        let v_rows = (GDN_VALUE_HEADS * GDN_HEAD_DIM) as u64; // 4096
        let vdim = v_rows;
        let total_rows = 2 * q_rows + 2 * v_rows; // 12288
        let b = |suffix: &str| format!("{prefix}/{suffix}");

        // Packed [q|k|v|z] object: [12288, 2048] Q8_0.
        let bq = b("gdn/query");
        let bk = b("gdn/key");
        let bv = b("gdn/value");
        let bz = b("gdn/z");
        let q = self.slice(&bq)?;
        let k = self.slice(&bk)?;
        let v = self.slice(&bv)?;
        let z = self.slice(&bz)?;
        check_slice(&q, GgmlType::Q8_0, &[q_rows, hidden], 0, &bq)?;
        check_slice(&k, GgmlType::Q8_0, &[q_rows, hidden], q_rows * hidden, &bk)?;
        check_slice(
            &v,
            GgmlType::Q8_0,
            &[v_rows, hidden],
            2 * q_rows * hidden,
            &bv,
        )?;
        check_slice(
            &z,
            GgmlType::Q8_0,
            &[v_rows, hidden],
            (2 * q_rows + v_rows) * hidden,
            &bz,
        )?;
        for (s, name) in [(&k, &bk), (&v, &bv), (&z, &bz)] {
            if s.object_index != q.object_index {
                return Err(layout(format!(
                    "bindings '{bq}' and '{name}' must belong to the same packed object"
                )));
            }
        }
        let obj = self.object_tensor(&q);
        if obj.shape != [total_rows, hidden] || obj.numel != total_rows * hidden {
            return Err(layout(format!(
                "packed GDN qkv_gate object '{}' has shape {:?}, expected [{total_rows}, {hidden}]",
                obj.id, obj.shape
            )));
        }
        let row_bytes = tensor_byte_len(GgmlType::Q8_0, hidden)
            .map_err(|e| layout(format!("invalid GDN qkv row size: {e}")))?;
        let block_rows = GDN_HEAD_DIM as u64; // 128-row channel blocks
        let block_bytes = block_rows * row_bytes;
        let total_blocks = (total_rows / block_rows) as usize; // 96
        let mut ranges = Vec::with_capacity(total_blocks);
        for gguf_block in 0..total_blocks {
            let cb = qkv_gate_container_block(gguf_block) as u64;
            ranges.push(Self::obj_range(obj, cb * block_bytes, block_bytes));
        }
        self.add_copy(
            &out("attn_qkv_gate.weight"),
            GgmlType::Q8_0,
            &[hidden, total_rows],
            ranges,
            "gdn/query + key + value + z (value/z head de-interleave)",
        )?;

        // a_log -> ssm_a (-exp after de-interleaving head halves).
        let bal = b("gdn/a_log");
        let s = self.slice(&bal)?;
        check_shape(&s, &[GDN_VALUE_HEADS as u64], &bal)?;
        check_full(&s, &bal)?;
        self.add_f32op(
            &out("ssm_a"),
            &bal,
            &s,
            &[GDN_VALUE_HEADS as u64],
            F32Op::F32NegExpDeinterleave,
            &format!("{bal} (de-interleave, -exp)"),
        )?;

        // dt_bias: de-interleave the two 16-element head halves.
        let bdt = b("gdn/dt_bias");
        let s = self.slice(&bdt)?;
        check_shape(&s, &[GDN_VALUE_HEADS as u64], &bdt)?;
        check_full(&s, &bdt)?;
        check_ty(&s, GgmlType::F32, &bdt)?;
        let order = deinterleave_halves_order();
        let ranges: Vec<ByteRange> = order
            .iter()
            .map(|&i| ByteRange {
                shard: 0,
                offset: s.abs_offset + i as u64 * 4,
                len: 4,
            })
            .collect();
        self.add_copy(
            &out("ssm_dt.bias"),
            GgmlType::F32,
            &[GDN_VALUE_HEADS as u64],
            ranges,
            &format!("{bdt} (de-interleave)"),
        )?;

        // Packed [a_projection | b_projection] object: [64, 2048] Q8_0.
        let ba = b("gdn/a_projection");
        let bb = b("gdn/b_projection");
        let a = self.slice(&ba)?;
        let bp = self.slice(&bb)?;
        let half_rows = GDN_VALUE_HEADS as u64; // 32 rows
        check_slice(&a, GgmlType::Q8_0, &[half_rows, hidden], 0, &ba)?;
        check_slice(
            &bp,
            GgmlType::Q8_0,
            &[half_rows, hidden],
            half_rows * hidden,
            &bb,
        )?;
        if a.object_index != bp.object_index {
            return Err(layout(format!(
                "bindings '{ba}' and '{bb}' must belong to the same packed object"
            )));
        }
        let obj = self.object_tensor(&a);
        if obj.shape != [2 * half_rows, hidden] || obj.numel != 2 * half_rows * hidden {
            return Err(layout(format!(
                "packed beta/alpha object '{}' has shape {:?}, expected [{}, {}]",
                obj.id,
                obj.shape,
                2 * half_rows,
                hidden
            )));
        }
        let row_bytes = tensor_byte_len(GgmlType::Q8_0, hidden)
            .map_err(|e| layout(format!("invalid beta/alpha row size: {e}")))?;
        let ranges: Vec<ByteRange> = (0..(2 * half_rows) as usize)
            .map(|gguf_row| {
                let cr = beta_alpha_container_row(gguf_row) as u64;
                Self::obj_range(obj, cr * row_bytes, row_bytes)
            })
            .collect();
        self.add_copy(
            &out("ssm_beta_alpha.weight"),
            GgmlType::Q8_0,
            &[hidden, 2 * half_rows],
            ranges,
            "gdn/a_projection + b_projection (row de-interleave)",
        )?;

        // GDN depthwise convolution: BF16 [4, 8192] tap-major with legacy
        // value-channel order -> canonical F32 [4, 8192].
        let bconv = b("gdn/convolution");
        let s = self.slice(&bconv)?;
        check_shape(&s, &[GDN_CONV_KERNEL as u64, CONV_CHANNELS as u64], &bconv)?;
        check_full(&s, &bconv)?;
        self.add_f32op(
            &out("ssm_conv1d.weight"),
            &bconv,
            &s,
            &[GDN_CONV_KERNEL as u64, CONV_CHANNELS as u64],
            F32Op::GdnConv1d,
            &format!("{bconv} (channel reorder + cast)"),
        )?;

        // ssm_norm is a plain BF16 -> F32 cast (no +1 offset).
        let bnorm = b("gdn/norm");
        let s = self.slice(&bnorm)?;
        check_shape(&s, &[GDN_HEAD_DIM as u64], &bnorm)?;
        check_full(&s, &bnorm)?;
        check_ty(&s, GgmlType::BF16, &bnorm)?;
        self.add_cast_f32(
            &out("ssm_norm.weight"),
            &bnorm,
            &s,
            &[GDN_HEAD_DIM as u64],
            &bnorm,
        )?;

        let bo = b("gdn/output");
        let s = self.slice(&bo)?;
        check_shape(&s, &[hidden, vdim], &bo)?;
        check_full(&s, &bo)?;
        check_ty(&s, GgmlType::Q8_0, &bo)?;
        self.add_range(
            &out("ssm_out.weight"),
            &bo,
            &s,
            GgmlType::Q8_0,
            &[vdim, hidden],
            &bo,
        )?;
        Ok(())
    }

    fn map_ple(&mut self, prefix: &str, out: &dyn Fn(&str) -> String) -> Result<(), FormatError> {
        let hidden = HIDDEN as u64;
        let width = (HC_STREAMS * HIDDEN) as u64;
        let key_rows = width; // 8192
        let value_rows = hidden; // 2048
        let b = |suffix: &str| format!("{prefix}/{suffix}");

        let bkey = b("ple/key");
        let bval = b("ple/value");
        let key = self.slice(&bkey)?;
        let val = self.slice(&bval)?;
        check_slice(&key, GgmlType::Q8_0, &[key_rows, hidden], 0, &bkey)?;
        check_slice(
            &val,
            GgmlType::Q8_0,
            &[value_rows, hidden],
            key_rows * hidden,
            &bval,
        )?;
        if key.object_index != val.object_index {
            return Err(layout(format!(
                "bindings '{bkey}' and '{bval}' must belong to the same packed object"
            )));
        }
        let obj = self.object_tensor(&key);
        if obj.shape != [key_rows + value_rows, hidden]
            || obj.numel != (key_rows + value_rows) * hidden
        {
            return Err(layout(format!(
                "packed PLE key/value object '{}' has shape {:?}, expected [{}, {}]",
                obj.id,
                obj.shape,
                key_rows + value_rows,
                hidden
            )));
        }
        self.add_range(
            &out("ple_key.weight"),
            &bkey,
            &key,
            GgmlType::Q8_0,
            &[hidden, key_rows],
            &bkey,
        )?;
        self.add_range(
            &out("ple_value.weight"),
            &bval,
            &val,
            GgmlType::Q8_0,
            &[hidden, value_rows],
            &bval,
        )?;

        for (suffix, gguf_suffix) in [
            ("ple/norm_key", "ple_norm_key.weight"),
            ("ple/norm_query", "ple_norm_query.weight"),
            ("ple/norm_conv", "ple_norm_conv.weight"),
        ] {
            let name = b(suffix);
            let s = self.slice(&name)?;
            check_shape(&s, &[width], &name)?;
            check_full(&s, &name)?;
            self.add_f32op(
                &out(gguf_suffix),
                &name,
                &s,
                &[width],
                F32Op::Bf16AddOne,
                &format!("{name} (+1)"),
            )?;
        }

        let bconv = b("ple/convolution");
        let s = self.slice(&bconv)?;
        check_shape(&s, &[width, PLE_CONV_KERNEL as u64], &bconv)?;
        check_full(&s, &bconv)?;
        check_ty(&s, GgmlType::BF16, &bconv)?;
        self.add_range(
            &out("ple_conv1d.weight"),
            &bconv,
            &s,
            GgmlType::BF16,
            &[PLE_CONV_KERNEL as u64, width],
            &bconv,
        )?;
        Ok(())
    }

    fn map_layer(&mut self, layer: usize, prefix: &str) -> Result<(), FormatError> {
        let out = |suffix: &str| format!("blk.{layer}.{suffix}");
        let qsa = is_qsa_layer(layer);
        self.map_hc(
            layer,
            prefix,
            "attn_hc",
            &out("hc_attn_norm.weight"),
            &out("hc_attn_down_inject.weight"),
            &out("hc_attn_up.weight"),
        )?;
        self.map_hc(
            layer,
            prefix,
            "mlp_hc",
            &out("hc_ffn_norm.weight"),
            &out("hc_ffn_down_inject.weight"),
            &out("hc_ffn_up.weight"),
        )?;
        self.map_moe_shared(prefix, &out)?;
        self.map_experts(layer, prefix, &out)?;
        if qsa {
            self.map_qsa(layer, prefix, &out)?;
        } else {
            self.map_gdn(prefix, &out)?;
            if layer == PLE_LAYER {
                self.map_ple(prefix, &out)?;
            }
        }
        Ok(())
    }

    fn map_all(mut self) -> Result<Self, FormatError> {
        self.map_globals()?;
        self.map_mtp_globals()?;
        for layer in 0..TEXT_LAYERS {
            let prefix = format!("text/layers/{layer}");
            self.map_layer(layer, &prefix)?;
        }
        self.map_layer(NEXTN_LAYER, "mtp/layer")?;

        // Every binding that was not consumed must be either an ignored
        // vision/proposal binding (reported) or a layout mismatch (rejected).
        let mut vision_bindings = 0usize;
        let mut proposal_bindings = 0usize;
        let mut unmapped: Vec<&str> = Vec::new();
        for name in self.file.bindings().keys() {
            if self.used.contains(name) {
                continue;
            }
            if name.starts_with("vision/") {
                vision_bindings += 1;
            } else if name.starts_with("proposal/") {
                proposal_bindings += 1;
            } else {
                unmapped.push(name.as_str());
            }
        }
        if !unmapped.is_empty() {
            let shown: Vec<&str> = unmapped.iter().take(5).copied().collect();
            return Err(layout(format!(
                "legacy v3 container has {} unmapped binding(s) for the Qwen4 layout: {}{}",
                unmapped.len(),
                shown.join(", "),
                if unmapped.len() > shown.len() {
                    ", ..."
                } else {
                    ""
                }
            )));
        }
        if vision_bindings > 0 {
            self.warnings.push(format!(
                "ignored {vision_bindings} bindings from the vision component (vision tower weights are not loaded)"
            ));
        }
        if proposal_bindings > 0 {
            self.warnings.push(format!(
                "ignored {proposal_bindings} proposal-head bindings (not part of the text model)"
            ));
        }
        Ok(self)
    }
}

// ---------------------------------------------------------------------------
// Analysis / loading
// ---------------------------------------------------------------------------

/// Plan and metadata synthesized from a Qwen4 legacy v3 container without
/// materializing tensor data.
pub struct LegacyV3Analysis {
    pub metadata: BTreeMap<String, Value>,
    pub plan: TensorPlan,
    pub source_bytes: u64,
}

/// Build the complete plan (metadata + 912 tensor descriptors) for a parsed
/// Qwen4 legacy v3 container.
pub fn build_qwen4_plan(
    file: &LegacyV3File,
) -> Result<(BTreeMap<String, Value>, TensorPlan), FormatError> {
    file.require_self_contained()?;
    let geom = validate_qwen4_geometry(file)?;
    let (tok, mut tok_warnings) = synthesize_qwen4_tokenizer(file)?;
    let mapper = Mapper::new(file, &geom).map_all()?;
    validate_plan(&mapper.tensors)?;
    let metadata = qwen4_metadata(&geom, &tok);
    let mut warnings = Vec::new();
    warnings.append(&mut tok_warnings);
    warnings.extend(mapper.warnings.iter().cloned());
    let plan = TensorPlan {
        tensors: mapper.tensors,
        materialize_bytes: mapper.materialize_bytes,
        warnings,
        tied_output: false,
        preserve_f32_norms: false,
    };
    Ok((metadata, plan))
}

/// Analyze a legacy v3 container for direct loading or conversion.
pub fn analyze_legacy_v3(path: &Path) -> Result<LegacyV3Analysis, FormatError> {
    let file = LegacyV3File::open(path)?;
    match classify(&file) {
        LegacyArchitecture::Qwen4exp => {}
        LegacyArchitecture::DeepseekV41 => {
            return Err(FormatError::UnsupportedArchitecture {
                model_type: crate::legacy_v3_deepseek::ARCH.to_string(),
                hint: "DeepSeek-V4.1 legacy v3 containers are loaded directly through the deepseek_v41 CPU adapter (with the Engram companion table); legacy v3 -> GGUF conversion is deferred for this two-container model"
                    .into(),
            });
        }
        LegacyArchitecture::UnsupportedText { model_type } => {
            return Err(FormatError::UnsupportedArchitecture {
                model_type,
                hint: format!(
                    "loki inspect {} shows components/resources; this legacy v3 architecture is inspect-only (architecture adapter pending). Direct loading currently supports Qwen4-35B-A3B and DeepSeek-V4.1-Flash legacy v3 containers",
                    path.display()
                ),
            });
        }
        LegacyArchitecture::NoTextComponent { components } => {
            return Err(FormatError::NotLoadable {
                format: "legacy_v3".to_string(),
                reason: format!(
                    "container has no text model component (components: {})",
                    components.join(", ")
                ),
                hint: Some(
                    "this container holds auxiliary component tables only; `loki inspect` reports its components and resources"
                        .into(),
                ),
            });
        }
        LegacyArchitecture::DeepseekV41Engram => {
            return Err(FormatError::NotLoadable {
                format: "legacy_v3".to_string(),
                reason: "container has no text model component (components: engram)".to_string(),
                hint: Some(
                    "this is a DeepSeek-V4.1 Engram table companion container; load the text container and pass this file via --engram-table or place it next to the text container"
                        .into(),
                ),
            });
        }
    }
    let (metadata, plan) = build_qwen4_plan(&file)?;
    Ok(LegacyV3Analysis {
        metadata,
        plan,
        source_bytes: file.file_len(),
    })
}

/// Open a Qwen4 legacy v3 container as a read-only virtual GGUF view.
pub fn open_legacy_v3(path: &Path, opts: &OpenOptions) -> Result<OpenedModel, FormatError> {
    let analysis = analyze_legacy_v3(path)?;
    let needed = analysis.plan.materialize_bytes;
    if needed > opts.max_materialize_bytes {
        return Err(FormatError::MaterializationRequired {
            needed,
            budget: opts.max_materialize_bytes,
        });
    }
    let backings = vec![Backing::open(path)?];
    let mut materialized_bytes = 0u64;
    let specs =
        crate::synthesize::materialize_tensors(&analysis.plan, &backings, &mut materialized_bytes)?;
    let gguf = GgufFile::from_virtual(backings, analysis.metadata, specs)?;
    Ok(OpenedModel {
        gguf,
        format: crate::ModelFormat::LegacyV3,
        is_dir: false,
        source_bytes: analysis.source_bytes,
        materialized_bytes,
        warnings: analysis.plan.warnings,
        engram_companion: None,
    })
}

/// Open a legacy v3 container, attaching an explicit or auto-discovered
/// Engram companion table for DeepSeek-V4.1 text containers.
///
/// `require_engram == false` performs a degraded DeepSeek-V4.1 load: companion
/// resolution is skipped entirely (no sibling discovery, header open, mmap or
/// 345 MB hot-profile scan, and any explicit `engram` path is ignored) so the
/// runner contributes zeros at Engram layers. Qwen4 containers ignore `engram`.
pub fn open_legacy_v3_with_engram(
    path: &Path,
    opts: &OpenOptions,
    engram: Option<&Path>,
    require_engram: bool,
) -> Result<OpenedModel, FormatError> {
    // Fast path: non-text / unsupported containers keep their existing errors.
    let file = LegacyV3File::open(path)?;
    match classify(&file) {
        LegacyArchitecture::Qwen4exp => {
            if let Some(table) = engram {
                return Err(layout(format!(
                    "--engram-table {} was given, but {} is a Qwen4 container (Engram tables apply only to DeepSeek-V4.1 containers)",
                    table.display(),
                    path.display()
                )));
            }
            open_legacy_v3(path, opts)
        }
        LegacyArchitecture::DeepseekV41 => {
            let table = if require_engram {
                let dir = path.parent().unwrap_or_else(|| Path::new("."));
                crate::engram_companion::find_companion_engram(dir, path, &file, engram)?
            } else {
                // --no-engram / degraded mode: skip companion resolution
                // entirely (no open, mmap or hot-profile validation).
                None
            };
            crate::legacy_v3_deepseek::open_deepseek_v41(path, opts, table.as_ref(), require_engram)
        }
        other => match analyze_legacy_v3(path) {
            Err(error) => Err(error),
            Ok(_) => Err(layout(format!(
                "legacy v3 container has unsupported classification {other:?}"
            ))),
        },
    }
}

/// Format a materialized byte count as GiB for warnings/diagnostics.
pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_inventory_has_912_tensors() {
        let expected = expected_tensors();
        assert_eq!(expected.len(), 912);
        assert_eq!(expected["token_embd.weight"].0, vec![2048, 248_320]);
        assert_eq!(
            expected["per_layer_token_embd.weight"].0,
            vec![128, 160_003_584]
        );
        assert_eq!(expected["blk.40.nextn.eh_proj.weight"].0, vec![4096, 2048]);
        assert_eq!(expected["blk.0.attn_qkv_gate.weight"].0, vec![2048, 12288]);
        assert_eq!(
            expected["blk.0.ffn_gate_exps.weight"].0,
            vec![2048, 512, 256]
        );
        assert_eq!(expected["blk.7.attn_q.weight"].0, vec![2048, 8192]);
        assert_eq!(
            expected["blk.40.ffn_down_exps.weight"].0,
            vec![512, 2048, 256]
        );
        assert_eq!(expected["blk.1.ple_key.weight"].0, vec![2048, 8192]);
        assert_eq!(expected["blk.1.ple_conv1d.weight"].0, vec![4, 8192]);
        assert_eq!(expected["blk.0.ssm_conv1d.weight"].0, vec![4, 8192]);
        let mut expected_hc = 0;
        let mut expected_qsa = 0;
        for name in expected.keys() {
            if name.starts_with("blk.") && name.contains(".hc_attn_norm.") {
                expected_hc += 1;
            }
            if name.starts_with("blk.") && name.contains(".indexer.q_proj.") {
                expected_qsa += 1;
            }
        }
        assert_eq!(expected_hc, 41);
        assert_eq!(expected_qsa, 11);
    }

    #[test]
    fn head_permutations_are_bijections_with_known_vectors() {
        let mut seen = [false; 32];
        for gb in 0..32 {
            let cb = attn_q_container_block(gb);
            assert!(cb < 32 && !seen[cb], "attn_q block {gb} -> {cb}");
            seen[cb] = true;
        }
        // Verified against a canonical converted container.
        assert_eq!(
            (0..8).map(attn_q_container_block).collect::<Vec<_>>(),
            vec![0, 16, 1, 17, 2, 18, 3, 19]
        );
        assert_eq!(attn_q_container_block(16), 8);
        assert_eq!(attn_q_container_block(17), 24);
        assert_eq!(attn_q_container_block(31), 31);

        let mut seen = [false; 96];
        for gb in 0..96 {
            let cb = qkv_gate_container_block(gb);
            assert!(cb < 96 && !seen[cb], "qkv block {gb} -> {cb}");
            seen[cb] = true;
        }
        // Query/key heads are identity; value/z halves are interleaved.
        for gb in 0..32 {
            assert_eq!(qkv_gate_container_block(gb), gb);
        }
        assert_eq!(qkv_gate_container_block(32), 32);
        assert_eq!(qkv_gate_container_block(33), 34);
        assert_eq!(qkv_gate_container_block(48), 33);
        assert_eq!(qkv_gate_container_block(64), 64);
        assert_eq!(qkv_gate_container_block(95), 95);

        let mut seen = [false; 64];
        for gr in 0..64 {
            let cr = beta_alpha_container_row(gr);
            assert!(cr < 64 && !seen[cr], "beta/alpha row {gr} -> {cr}");
            seen[cr] = true;
            assert_eq!(beta_alpha_container_row_to_gguf(cr), gr);
        }
        assert_eq!(
            (0..8).map(beta_alpha_container_row).collect::<Vec<_>>(),
            vec![32, 34, 36, 38, 40, 42, 44, 46]
        );
        assert_eq!(beta_alpha_container_row(16), 33);
        assert_eq!(beta_alpha_container_row(32), 0);
        assert_eq!(beta_alpha_container_row(48), 1);

        let order = deinterleave_halves_order();
        assert_eq!(&order[..4], &[0, 2, 4, 6]);
        assert_eq!(&order[16..20], &[1, 3, 5, 7]);
    }

    #[test]
    fn gdn_channel_map_is_a_permutation() {
        let mut seen = vec![false; 8192];
        for ch in 0..8192 {
            let mapped = crate::hf::tensors::map_gdn_qkv_channel(ch);
            assert!(mapped < 8192 && !seen[mapped], "channel {ch} -> {mapped}");
            seen[mapped] = true;
        }
        assert_eq!(crate::hf::tensors::map_gdn_qkv_channel(0), 0);
        assert_eq!(crate::hf::tensors::map_gdn_qkv_channel(4095), 4095);
        // Container v head 0 (first 128-channel block) stays first; container
        // block 1 is v head 16.
        assert_eq!(crate::hf::tensors::map_gdn_qkv_channel(4096), 4096);
        assert_eq!(
            crate::hf::tensors::map_gdn_qkv_channel(4096 + 128),
            4096 + 16 * 128
        );
        assert_eq!(
            crate::hf::tensors::map_gdn_qkv_channel(4096 + 256),
            4096 + 128
        );
    }

    #[test]
    fn f32_ops_match_expected_element_values() {
        // BF16 1.0 = 0x3F80 -> F32 1.0 + 1.0 = 2.0; BF16 -0.5 = 0xBF00 -> 0.5.
        let mut input = Vec::new();
        for bits in [0x3F80u16, 0xBF00u16, 0x0000u16, 0x3F00u16] {
            input.extend_from_slice(&bits.to_le_bytes());
        }
        let out = F32Op::Bf16AddOne.eval(&input).unwrap();
        assert_eq!(out, vec![2.0f32, 0.5, 1.0, 1.5]);
        assert!(F32Op::Bf16AddOne.eval(&[0u8; 3]).is_err());

        // -exp de-interleave with a real container value.
        let mut raw = Vec::new();
        for i in 0..32 {
            let v = if i % 2 == 0 {
                (i as f32) * 0.125
            } else {
                -0.5 + (i as f32) * 0.0625
            };
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let out = F32Op::F32NegExpDeinterleave.eval(&raw).unwrap();
        assert_eq!(out.len(), 32);
        for i in 0..16 {
            let even = (2 * i) as f32 * 0.125;
            assert_eq!(out[i], -even.exp());
            let odd = -0.5 + (2 * i + 1) as f32 * 0.0625;
            assert_eq!(out[16 + i], -odd.exp());
        }
        assert!(F32Op::F32NegExpDeinterleave.eval(&[0u8; 4]).is_err());
        // Known 1-ULP-sensitive value from the canonical container.
        let mut raw = vec![0u8; 128];
        raw[0..4].copy_from_slice(&3.1875f32.to_le_bytes());
        let out = F32Op::F32NegExpDeinterleave.eval(&raw).unwrap();
        assert!((out[0] - (-24.227781_f32)).abs() <= 4.0 * f32::EPSILON * 24.23);
    }

    #[test]
    fn gdn_conv_op_reorders_taps_and_channels() {
        let mut raw = Vec::with_capacity(4 * 8192 * 2);
        // Encode value = tap * 10000 + channel in BF16 for small enough values
        // that BF16 is exact where needed: use tap * 4096 + channel / 128 as
        // small integers exactly representable in BF16 (<= 16384 steps of 64).
        for tap in 0..4u32 {
            for ch in 0..8192u32 {
                let v = (tap * 8192 + ch) as f32;
                // store exact BF16 by using values representable in BF16:
                // tap * 8192 + (ch & !0x7F) + (ch & 0x7F) may not be exact;
                // compare against the same conversion instead.
                let bits = (v.to_bits() >> 16) as u16;
                raw.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let out = F32Op::GdnConv1d.eval(&raw).unwrap();
        assert_eq!(out.len(), 4 * 8192);
        let bf = |i: usize| {
            let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
            f32::from_bits((bits as u32) << 16)
        };
        for tap in 0..4usize {
            for ch in [
                0usize,
                1,
                2047,
                2048,
                4095,
                4096,
                4224,
                4096 + 128 * 17,
                8191,
            ] {
                let ch_out = crate::hf::tensors::map_gdn_qkv_channel(ch);
                assert_eq!(out[ch_out * 4 + tap], bf(tap * 8192 + ch));
            }
        }
        assert!(F32Op::GdnConv1d.eval(&[0u8; 8]).is_err());
    }
}
