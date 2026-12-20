//! Test-only synthetic GGUF builders for tiny dense/MoE fixtures.
#![allow(dead_code)]
//!
//! These fixtures are synthetic (deterministic seeded weights, tiny widths) and
//! exist purely to exercise the engine/GPU code paths on machines without real
//! MoE checkpoints. They are not samples from any real model.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use loki_gguf::builder::GgufBuilder;
use loki_gguf::{f32_to_f16, GgmlType, GgufFile, Value};

use crate::config::ModelConfig;

static FIXTURE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Specification for a tiny synthetic MoE GGUF model.
#[derive(Clone, Debug)]
pub(crate) struct TinyMoeSpec {
    pub arch: &'static str,
    pub n_layer: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_embd: usize,
    pub n_ff_expert: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_len: usize,
    pub value_len: usize,
    pub rope_dim: usize,
    pub n_vocab: usize,
    pub context_length: usize,
    /// GGML storage type of the synthetic matrices (F32, Q8_0, Q4_K, ...).
    pub source_ty: GgmlType,
    /// Optional per-tensor raw expert overrides (default `source_ty`), used to
    /// build mixed-quant fixtures such as gate/up Q4_K + down Q6_K.
    pub expert_gate_ty: Option<GgmlType>,
    pub expert_up_ty: Option<GgmlType>,
    pub expert_down_ty: Option<GgmlType>,
    /// Optional per-layer expert type overrides `(layer, gate, up, down)`;
    /// later entries for the same layer win. Used to test mixed types across
    /// layers (must be uniform for raw storage).
    pub layer_expert_types: Vec<(usize, GgmlType, GgmlType, GgmlType)>,
    /// Patch encoded Q6_K expert blocks so sub-block scales include negative
    /// i8 values (`>= 128` raw bytes), exercising sign extension in raw kernels.
    pub raw_q6k_negative_scales: bool,
    /// Replace encoded expert tensor data with handcrafted raw GGML blocks
    /// (zero d blocks, negative Q6_K scales, high qh bits, etc.) independent of
    /// the in-repo encoders.
    pub handcrafted_raw_blocks: bool,
    pub qk_norm: bool,
    /// Adds an `ffn_gate_shexp.weight` tensor (expected to be rejected).
    pub shared_expert: bool,
    /// Builds a SentencePiece byte-token vocabulary (`<0x00>`.. plus a final
    /// `▁` space token) so text prompts encode one token per ASCII byte for
    /// synthetic benchmark fixtures. Requires `2 <= n_vocab <= 256`.
    pub byte_vocab: bool,
    /// Omits `output.weight` so the output head reuses `token_embd.weight`.
    pub tied_output: bool,
    /// Optional `{arch}.logit_scale` metadata.
    pub logit_scale: Option<f32>,
    /// Optional `{arch}.final_logit_softcapping` metadata.
    pub final_logit_softcap: Option<f32>,
    /// Scale applied to seeded expert weights (`seeded_values(..., 0.10 *
    /// expert_value_scale)`). `Q2_K`/`Q3_K`/`IQ4_XS` and batch-2
    /// `Q8_K`/`Q2_0`/`Q1_0` fixtures (and mixed pairs containing them) use a
    /// reduced scale (0.5) so CPU/GPU accumulation-order differences stay well
    /// inside the fixed solo-parity bounds; all other fixtures use 1.0.
    pub expert_value_scale: f32,
    pub seed: u64,
}

impl TinyMoeSpec {
    /// Standard tiny fixture: 2 layers, 8 experts, top-2, e=64, ffe=128,
    /// 2 heads x 32-dim, vocab 64, context 64.
    pub(crate) fn small(arch: &'static str, source_ty: GgmlType) -> Self {
        Self {
            arch,
            n_layer: 2,
            n_expert: 8,
            n_expert_used: 2,
            n_embd: 64,
            n_ff_expert: 128,
            n_head: 2,
            n_head_kv: 2,
            key_len: 32,
            value_len: 32,
            rope_dim: 32,
            n_vocab: 64,
            context_length: 64,
            source_ty,
            expert_gate_ty: None,
            expert_up_ty: None,
            expert_down_ty: None,
            layer_expert_types: Vec::new(),
            raw_q6k_negative_scales: false,
            handcrafted_raw_blocks: false,
            qk_norm: arch == "qwen3moe",
            shared_expert: false,
            byte_vocab: false,
            tied_output: false,
            logit_scale: None,
            final_logit_softcap: None,
            expert_value_scale: 1.0,
            seed: 0x5EED_1234,
        }
    }

    /// Override gate/up/down expert tensor types independently.
    pub(crate) fn with_expert_types(
        mut self,
        gate: GgmlType,
        up: GgmlType,
        down: GgmlType,
    ) -> Self {
        self.expert_gate_ty = Some(gate);
        self.expert_up_ty = Some(up);
        self.expert_down_ty = Some(down);
        self
    }

    /// Override expert tensor types for one layer only.
    pub(crate) fn with_layer_expert_types(
        mut self,
        layer: usize,
        gate: GgmlType,
        up: GgmlType,
        down: GgmlType,
    ) -> Self {
        self.layer_expert_types.push((layer, gate, up, down));
        self
    }

    /// Patch Q6_K expert blocks to include negative i8 sub-block scales.
    pub(crate) fn with_q6k_negative_scales(mut self) -> Self {
        self.raw_q6k_negative_scales = true;
        self
    }

    /// Use handcrafted raw GGML blocks (independent of the in-repo encoders).
    pub(crate) fn with_handcrafted_raw_blocks(mut self) -> Self {
        self.handcrafted_raw_blocks = true;
        self
    }

    /// Graph dimensions used by the packing unit tests.
    pub(crate) fn small_for_graph(
        source_ty: GgmlType,
        n_embd: usize,
        n_ff_expert: usize,
        n_expert: usize,
    ) -> Self {
        let mut s = Self::small("qwen3moe", source_ty);
        s.n_embd = n_embd;
        s.n_ff_expert = n_ff_expert;
        s.n_expert = n_expert;
        s.n_expert_used = 2.min(n_expert);
        s.n_head = 1;
        s.n_head_kv = 1;
        s.key_len = n_embd;
        s.value_len = n_embd;
        s.rope_dim = (n_embd / 2).min(64).max(2);
        if s.rope_dim % 2 != 0 {
            s.rope_dim -= 1;
        }
        s.qk_norm = false;
        s
    }

    /// Tiny raw-quant MoE fixture: expert tensors use the requested GGML types
    /// while all other tensors stay F32 (so dense attention/router paths are
    /// independent of the raw expert kernels). Types with any block size > 32
    /// (64/128/256-value blocks: Q2_0, Q1_0, Q8_K, IQ3, the K-quants and batch-3
    /// TQ1_0/TQ2_0/NVFP4/PTQ1_0) use the `e=256, ffe=256, n_expert=4` q4k geometry;
    /// 32-value blocks use the standard `e=64, ffe=128, n_expert=8` small geometry.
    pub(crate) fn raw_moe(
        arch: &'static str,
        gate_ty: GgmlType,
        up_ty: GgmlType,
        down_ty: GgmlType,
    ) -> Self {
        // 32-value-block types fit the standard e=64/ffe=128 small geometry
        // (2 gate blocks, 4 down blocks); 64/128/256-value blocks all divide
        // e=ffe=256 (1 Q8_K/IQ3 block, 2 Q1_0 blocks, 4 Q2_0 blocks per row).
        let needs_k =
            gate_ty.block_size() > 32 || up_ty.block_size() > 32 || down_ty.block_size() > 32;
        let (e, ffe) = if needs_k { (256, 256) } else { (64, 128) };
        Self::raw_moe_with_dims(arch, gate_ty, up_ty, down_ty, e, ffe)
    }

    /// Raw-quant MoE fixture with explicit `n_embd`/`n_ff_expert` dimensions
    /// (multi-block K-quant rows or padded 32-value-block rows).
    pub(crate) fn raw_moe_with_dims(
        arch: &'static str,
        gate_ty: GgmlType,
        up_ty: GgmlType,
        down_ty: GgmlType,
        n_embd: usize,
        n_ff_expert: usize,
    ) -> Self {
        let needs_k =
            gate_ty.block_size() > 32 || up_ty.block_size() > 32 || down_ty.block_size() > 32;
        let mut s = if needs_k {
            Self::q4k(arch)
        } else {
            Self::small(arch, GgmlType::F32)
        };
        s.source_ty = GgmlType::F32;
        let key_len = if needs_k { 64 } else { 32 };
        assert!(
            n_embd % key_len == 0,
            "raw fixture n_embd {n_embd} must be divisible by key_len {key_len}"
        );
        s.n_embd = n_embd;
        s.n_ff_expert = n_ff_expert;
        s.n_head = n_embd / key_len;
        s.n_head_kv = s.n_head;
        s.expert_gate_ty = Some(gate_ty);
        s.expert_up_ty = Some(up_ty);
        s.expert_down_ty = Some(down_ty);
        // Condition fixtures whose f32 accumulation-order differences sit
        // closest to the fixed solo-parity bounds: Q2_K/Q3_K/IQ4_XS, the
        // batch-2 Q8_K/Q2_0/Q1_0 fixtures and all batch-3 ternary/FP4 fixtures
        // (TQ1_0/TQ2_0/NVFP4/PTQ1_0, mixed pairs containing any of them too)
        // seed expert weights at scale 0.5.
        if [gate_ty, up_ty, down_ty].iter().any(|t| {
            matches!(
                t,
                GgmlType::Q2_K
                    | GgmlType::Q3_K
                    | GgmlType::IQ4_XS
                    | GgmlType::Q8_K
                    | GgmlType::Q2_0
                    | GgmlType::Q1_0
                    | GgmlType::TQ1_0
                    | GgmlType::TQ2_0
                    | GgmlType::NVFP4
                    | GgmlType::PTQ1_0
            )
        }) {
            s.expert_value_scale = 0.5;
        }
        s
    }

    /// Q4_K-compatible fixture: block size 256 requires matrix widths divisible
    /// by 256, so use e = ffe = 256 with 4 experts and 2 layers.
    pub(crate) fn q4k(arch: &'static str) -> Self {
        let mut s = Self::small(arch, GgmlType::Q4_K);
        s.n_embd = 256;
        s.n_ff_expert = 256;
        s.n_expert = 4;
        s.n_expert_used = 2;
        s.n_head = 4;
        s.n_head_kv = 4;
        s.key_len = 64;
        s.value_len = 64;
        s.rope_dim = 32;
        s
    }
}

/// Deterministic well-conditioned pseudo-random f32 sequence in `[-scale, scale]`.
fn seeded_values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        // xorshift64*
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = ((v >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn norm_ones(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

fn str_array(values: Vec<String>) -> Value {
    Value::Array {
        ty: 8,
        values: values.into_iter().map(Value::String).collect(),
    }
}

/// Handcrafted raw GGML block for kernel-vs-`quant.rs` tests, independent of
/// the in-repo quantizer: includes blocks with zero `d`, negative Q6_K scales,
/// high `qh` bits, and extreme signed values/nibbles. Every 4th block
/// (`idx % 4 == 3`) has `d = 0` (all-zero dequantized values). Batch-2 blocks
/// additionally use negative f16/f32 `d` when `idx % 8 == 4`, explicitly index
/// the last IQ3 grid entries (`IQ3XXS_GRID[255]` when `idx % 8 == 0`;
/// `IQ3S_GRID[511]` when `idx % 8 == 0` and `IQ3S_GRID[256]` when
/// `idx % 8 == 1`), and cover all-zero/all-0xFF patterns. Block scales are
/// deliberately small (e.g. Q6_K `d = 5e-5` with i8 sub-block scales spanning
/// `-128..127`) so extreme scale/quant patterns stay bounded while still
/// exercising sign extension and worst-case magnitudes. Callers vary
/// `block_idx` per layer/expert/tensor so edge patterns do not repeat in
/// lockstep.
fn handcrafted_raw_block(ty: GgmlType, block_idx: usize) -> Result<Vec<u8>, String> {
    let zero_d = block_idx % 4 == 3;
    let neg_d = block_idx % 8 == 4;
    let mut blk = vec![0u8; ty.type_size()];
    let put_f16 = |blk: &mut [u8], off: usize, v: f32| {
        blk[off..off + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
    };
    match ty {
        GgmlType::Q4_K => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.0002 });
            put_f16(&mut blk, 2, if zero_d { 0.0 } else { 0.00008 });
            let scales = [
                0x12u8, 0x23, 0x34, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x0F, 0xF0, 0x55,
            ];
            blk[4..16].copy_from_slice(&scales);
            for (i, b) in blk[16..144].iter_mut().enumerate() {
                *b = ((i * 37 + block_idx * 53 + 11) & 0xff) as u8;
            }
        }
        GgmlType::Q5_K => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.00015 });
            put_f16(&mut blk, 2, if zero_d { 0.0 } else { 0.00005 });
            let scales = [
                0x21u8, 0x43, 0x65, 0x07, 0x89, 0xAB, 0xCD, 0xEF, 0x19, 0x2A, 0x3B, 0x4C,
            ];
            blk[4..16].copy_from_slice(&scales);
            let qh = [
                0xFFu8, 0xAA, 0x55, 0xF0, 0x0F, 0x81, 0x7E, 0xDB, 0x24, 0xC3, 0x5A, 0xA5, 0x99,
                0x66, 0x3C, 0xC3,
            ];
            for (i, b) in blk[16..48].iter_mut().enumerate() {
                *b = qh[(i + block_idx) % qh.len()];
            }
            for (i, b) in blk[48..176].iter_mut().enumerate() {
                *b = ((i * 29 + block_idx * 71 + 7) & 0xff) as u8;
            }
        }
        GgmlType::Q6_K => {
            for (i, b) in blk[0..128].iter_mut().enumerate() {
                *b = ((i * 29 + block_idx * 13 + 5) & 0xff) as u8;
            }
            let qh = [
                0xFFu8, 0xAA, 0x55, 0x00, 0xE4, 0x1B, 0x39, 0x93, 0x6C, 0xC3, 0x5A, 0xA5, 0x0F,
                0xF0, 0x81, 0x7E,
            ];
            for (i, b) in blk[128..192].iter_mut().enumerate() {
                *b = qh[(i + block_idx) % qh.len()];
            }
            // Mix negative i8 scales (0x80..0xFF) and positive scales.
            let sc = [
                0xFFu8, 0xFE, 0x80, 0x81, 0xC0, 0xBF, 0x9A, 0xE5, 0xFF, 0x80, 0x01, 0x7F, 0xFE,
                0x82, 0xCC, 0xF0,
            ];
            blk[192..208].copy_from_slice(&sc);
            put_f16(&mut blk, 208, if zero_d { 0.0 } else { 0.00005 });
        }
        GgmlType::Q8_0 => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.0005 });
            let qs: [i8; 8] = [-128, -127, -64, -1, 0, 1, 63, 127];
            for (i, l) in blk[2..34].iter_mut().enumerate() {
                *l = qs[(i + block_idx) % qs.len()] as u8;
            }
        }
        GgmlType::Q4_0 => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.0025 });
            let qs = [
                0x00u8, 0xFF, 0x88, 0x77, 0x0F, 0xF0, 0x5A, 0xA5, 0x3C, 0xC3, 0x11, 0xEE, 0x99,
                0x66, 0x24, 0xDB,
            ];
            for (i, b) in blk[2..18].iter_mut().enumerate() {
                *b = qs[(i + block_idx) % qs.len()];
            }
        }
        GgmlType::Q5_0 => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.0005 });
            let qh: u32 = if block_idx % 2 == 0 {
                0xAAAA_5555
            } else {
                0x1234_FEDC
            };
            blk[2..6].copy_from_slice(&qh.to_le_bytes());
            let qs = [
                0xFFu8, 0x00, 0xAA, 0x55, 0x0F, 0xF0, 0x81, 0x7E, 0x12, 0x34, 0x56, 0x78, 0x9A,
                0xBC, 0xDE, 0xF0,
            ];
            for (i, b) in blk[6..22].iter_mut().enumerate() {
                *b = qs[(i + block_idx) % qs.len()];
            }
        }
        GgmlType::Q2_K => {
            put_f16(&mut blk, 80, if zero_d { 0.0 } else { 0.0012 });
            put_f16(&mut blk, 82, if zero_d { 0.0 } else { 0.0004 });
            let scales = [
                0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x0F, 0x1F, 0x2F, 0x8D, 0xE7,
                0x4B, 0x95, 0x3C,
            ];
            blk[0..16].copy_from_slice(&scales);
            for (i, b) in blk[16..80].iter_mut().enumerate() {
                *b = ((i * 73 + block_idx * 41 + 19) & 0xff) as u8;
            }
        }
        GgmlType::Q3_K => {
            put_f16(&mut blk, 108, if zero_d { 0.0 } else { 0.00008 });
            for (i, b) in blk[0..32].iter_mut().enumerate() {
                *b = ((i * 53 + block_idx * 29 + 7) & 0xff) as u8;
            }
            for (i, b) in blk[32..96].iter_mut().enumerate() {
                *b = ((i * 37 + block_idx * 61 + 11) & 0xff) as u8;
            }
            let raw = [
                0xFFu8, 0x0F, 0x33, 0xCC, 0xAA, 0x55, 0x81, 0x7E, 0x12, 0xE4, 0x9C, 0x3B,
            ];
            for (i, b) in blk[96..108].iter_mut().enumerate() {
                *b = raw[(i + block_idx) % raw.len()];
            }
        }
        GgmlType::MXFP4 => {
            // Cover every E8M0 edge byte (0, 1, 2, 127, 128, 254, 255) plus
            // all-zero and all-0xFF nibble patterns. Scales 254/255 are paired
            // with zero nibbles: a nonzero FP4 value times 2^126/2^127 would
            // overflow f32 downstream, while zero still exercises the exact
            // scale decode. Other cases use bounded patterns.
            const EDGE_SCALES: [u8; 7] = [0, 1, 2, 127, 128, 254, 255];
            let qs = [
                0x10u8, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xA9, 0xBA, 0xCB, 0xDC,
                0xED, 0xFE, 0x0F,
            ];
            let sel = block_idx % 9;
            if sel < 7 {
                blk[0] = EDGE_SCALES[sel];
                match sel {
                    // scale 0 / 1: tiny subnormal scales with patterned nibbles
                    0 | 1 => {
                        for (i, b) in blk[1..17].iter_mut().enumerate() {
                            *b = qs[(i + block_idx) % qs.len()];
                        }
                    }
                    // scale 2: all-0xFF nibbles
                    2 => blk[1..17].fill(0xFF),
                    // scale 127: pattern nibbles
                    3 => {
                        for (i, b) in blk[1..17].iter_mut().enumerate() {
                            *b = qs[(i + block_idx) % qs.len()];
                        }
                    }
                    // scale 128 (=1.0): all-0xFF nibbles
                    4 => blk[1..17].fill(0xFF),
                    // scale 254 / 255: all-zero nibbles (zero output, finite)
                    _ => blk[1..17].fill(0x00),
                }
            } else if sel == 7 {
                // ordinary scale + all-zero nibbles
                blk[0] = 0x7F;
                blk[1..17].fill(0x00);
            } else {
                // ordinary scale + pattern nibbles
                blk[0] = 0x74u8 + (block_idx % 3) as u8;
                for (i, b) in blk[1..17].iter_mut().enumerate() {
                    *b = qs[(i + block_idx) % qs.len()];
                }
            }
        }
        GgmlType::IQ2_XXS => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.00035 });
            for (i, b) in blk[2..66].iter_mut().enumerate() {
                *b = ((i * 89 + block_idx * 47 + 13) & 0xff) as u8;
            }
            // 8 sub-blocks x (u32 a0, u32 a1); a1's high nibble is the 4-bit
            // scale code. Force codes spanning 0..15 including 0 and 15.
            const CODES: [u8; 8] = [0, 1, 7, 15, 14, 8, 2, 13];
            for (ib, &code) in CODES.iter().enumerate() {
                let hi = 2 + ib * 8 + 7;
                blk[hi] = (blk[hi] & 0x0f) | (code << 4);
            }
        }
        GgmlType::IQ2_XS => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.0003 });
            for (i, b) in blk[2..66].iter_mut().enumerate() {
                *b = ((i * 97 + block_idx * 43 + 23) & 0xff) as u8;
            }
            // Scale nibbles explicitly include 0 and 15 (extreme nibbles).
            let sc = [0x0Fu8, 0xF0, 0x1E, 0xE1, 0x7A, 0xA7, 0x80, 0x08];
            blk[66..74].copy_from_slice(&sc);
        }
        GgmlType::IQ2_S => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.0003 });
            for (i, b) in blk[2..66].iter_mut().enumerate() {
                *b = ((i * 101 + block_idx * 39 + 29) & 0xff) as u8;
            }
            for (i, b) in blk[66..74].iter_mut().enumerate() {
                *b = ((i * 59 + block_idx * 17 + 0x5A) & 0xff) as u8;
            }
            // Scale nibbles explicitly include 0 and 15 (extreme nibbles).
            let sc = [0x0Fu8, 0xF0, 0x1E, 0xE1, 0x7A, 0xA7, 0x80, 0x08];
            blk[74..82].copy_from_slice(&sc);
        }
        GgmlType::IQ4_XS => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.00002 });
            let sh: u16 = 0xB4E3u16 ^ (block_idx as u16).wrapping_mul(0x1357);
            blk[2..4].copy_from_slice(&sh.to_le_bytes());
            let sl = [0x12u8, 0xF3, 0xA5, 0x6C];
            blk[4..8].copy_from_slice(&sl);
            for (i, b) in blk[8..136].iter_mut().enumerate() {
                *b = ((i * 67 + block_idx * 31 + 13) & 0xff) as u8;
            }
        }
        GgmlType::IQ1_S => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.0009 });
            for (i, b) in blk[2..34].iter_mut().enumerate() {
                *b = ((i * 71 + block_idx * 37 + 17) & 0xff) as u8;
            }
            for (i, b) in blk[34..50].iter_mut().enumerate() {
                *b = ((i * 41 + block_idx * 53 + 0x3C) & 0xff) as u8;
            }
        }
        GgmlType::IQ1_M => {
            let d_bits = f32_to_f16(if zero_d { 0.0 } else { 0.0011 });
            let low = [0x0A5Du16, 0x03C9, 0x07B2, 0x0E14];
            for k in 0..4usize {
                let sc = (((d_bits >> (4 * k)) & 0x000f) << 12) | low[k];
                blk[48 + 2 * k..50 + 2 * k].copy_from_slice(&sc.to_le_bytes());
            }
            for (i, b) in blk[0..32].iter_mut().enumerate() {
                *b = ((i * 83 + block_idx * 29 + 7) & 0xff) as u8;
            }
            for (i, b) in blk[32..48].iter_mut().enumerate() {
                *b = ((i * 47 + block_idx * 61 + 0x5E) & 0xff) as u8;
            }
        }
        GgmlType::Q4_1 => {
            put_f16(
                &mut blk,
                0,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.0015
                } else {
                    0.0015
                },
            );
            put_f16(&mut blk, 2, if zero_d { 0.0 } else { 0.0004 });
            let qs = [
                0x00u8, 0xFF, 0x88, 0x77, 0x0F, 0xF0, 0x5A, 0xA5, 0x3C, 0xC3, 0x11, 0xEE, 0x99,
                0x66, 0x24, 0xDB,
            ];
            for (i, b) in blk[4..20].iter_mut().enumerate() {
                *b = qs[(i + block_idx) % qs.len()];
            }
        }
        GgmlType::Q5_1 => {
            put_f16(
                &mut blk,
                0,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.0006
                } else {
                    0.0006
                },
            );
            put_f16(&mut blk, 2, if zero_d { 0.0 } else { 0.0002 });
            let qh: u32 = if block_idx % 2 == 0 {
                0xAAAA_5555
            } else {
                0x1234_FEDC
            };
            blk[4..8].copy_from_slice(&qh.to_le_bytes());
            let qs = [
                0xFFu8, 0x00, 0xAA, 0x55, 0x0F, 0xF0, 0x81, 0x7E, 0x12, 0x34, 0x56, 0x78, 0x9A,
                0xBC, 0xDE, 0xF0,
            ];
            for (i, b) in blk[8..24].iter_mut().enumerate() {
                *b = qs[(i + block_idx) % qs.len()];
            }
        }
        GgmlType::Q8_1 => {
            put_f16(
                &mut blk,
                0,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.0005
                } else {
                    0.0005
                },
            );
            // The block's `s` field (f16 at 2..4) is not used by dequantization;
            // use a non-zero value to prove kernels ignore it.
            put_f16(&mut blk, 2, if zero_d { 0.0 } else { 0.125 });
            let qs: [i8; 8] = [-128, -127, -64, -1, 0, 1, 63, 127];
            for (i, l) in blk[4..36].iter_mut().enumerate() {
                *l = qs[(i + block_idx) % qs.len()] as u8;
            }
        }
        GgmlType::Q8_K => {
            // Small scale keeps edge-block row magnitudes comparable to the
            // other handcrafted types (max |w| ~0.019 at qs = -128) so CPU/GPU
            // accumulation-order diffs stay well below the edge-block bound.
            let d: f32 = if zero_d {
                0.0
            } else if neg_d {
                -0.00015
            } else {
                0.00015
            };
            blk[0..4].copy_from_slice(&d.to_le_bytes());
            let qs: [i8; 10] = [-128, -127, -64, -2, -1, 0, 1, 2, 63, 127];
            for (i, l) in blk[4..260].iter_mut().enumerate() {
                *l = qs[(i + block_idx) % qs.len()] as u8;
            }
            // bsums (16 i16 at 260..292) are unused by dequantization; fill
            // with extreme patterns to prove kernels never read them.
            let bs: [i16; 4] = [-32768, -1, 0, 32767];
            for i in 0..16usize {
                let v = bs[(i + block_idx) % bs.len()];
                blk[260 + 2 * i..262 + 2 * i].copy_from_slice(&v.to_le_bytes());
            }
        }
        GgmlType::Q2_0 => {
            put_f16(
                &mut blk,
                0,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.004
                } else {
                    0.004
                },
            );
            let qs = [
                0x00u8, 0xFF, 0xE4, 0x1B, 0xAA, 0x55, 0x4E, 0xB1, 0x39, 0xC6, 0x93, 0x6C, 0xF0,
                0x0F, 0x78, 0x87,
            ];
            // Mix in a block-group term so rows do not repeat with a short
            // period (a period-2 Q2_0 row pattern made Q1_0 down rows
            // orthogonal to the activation and zeroed the down output).
            let tweak = (((block_idx / 8) * 73 + 17) & 0xff) as u8;
            for (i, b) in blk[2..18].iter_mut().enumerate() {
                *b = qs[(i + block_idx) % qs.len()] ^ tweak;
            }
        }
        GgmlType::Q1_0 => {
            put_f16(
                &mut blk,
                0,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.004
                } else {
                    0.004
                },
            );
            let qs = [
                0x00u8, 0xFF, 0xAA, 0x55, 0x0F, 0xF0, 0x81, 0x7E, 0x12, 0x34, 0x56, 0x78, 0x9A,
                0xBC, 0xDE, 0xF0,
            ];
            // Same de-periodizing block-group tweak as Q2_0 (keeps decoded
            // values at +/-d while making adjacent rows distinct).
            let tweak = (((block_idx / 4) * 53 + 29) & 0xff) as u8;
            for (i, b) in blk[2..18].iter_mut().enumerate() {
                *b = qs[(i + block_idx) % qs.len()] ^ tweak;
            }
        }
        GgmlType::IQ4_NL => {
            put_f16(
                &mut blk,
                0,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.00008
                } else {
                    0.00008
                },
            );
            let qs = [
                0x00u8, 0xFF, 0x88, 0x77, 0x0F, 0xF0, 0x5A, 0xA5, 0x3C, 0xC3, 0x11, 0xEE, 0x99,
                0x66, 0x24, 0xDB,
            ];
            for (i, b) in blk[2..18].iter_mut().enumerate() {
                *b = qs[(i + block_idx) % qs.len()];
            }
        }
        GgmlType::IQ3_XXS => {
            put_f16(
                &mut blk,
                0,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.00004
                } else {
                    0.00004
                },
            );
            // qs[0..64) grid indices (two per 8-value group) at blk[2..66).
            for (i, b) in blk[2..66].iter_mut().enumerate() {
                *b = ((i * 89 + block_idx * 47 + 13) & 0xff) as u8;
            }
            // Deterministic end-of-table probe: index 255 (table word 7967).
            if block_idx % 8 == 0 {
                blk[2..66].fill(0xFF);
            }
            // qs[64..96) scales_and_signs: eight u32 aux words at blk[66..98).
            for (i, b) in blk[66..98].iter_mut().enumerate() {
                *b = ((i * 53 + block_idx * 29 + 0x5A) & 0xff) as u8;
            }
            // Force 4-bit scale codes spanning 0..15 (high nibble of aux's
            // most-significant byte = blk[66 + 4*ib + 3]).
            const CODES: [u8; 8] = [0, 1, 7, 15, 14, 8, 2, 13];
            for (ib, &code) in CODES.iter().enumerate() {
                let hi = 66 + ib * 4 + 3;
                blk[hi] = (blk[hi] & 0x0f) | (code << 4);
            }
        }
        GgmlType::IQ3_S => {
            put_f16(
                &mut blk,
                0,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.00003
                } else {
                    0.00003
                },
            );
            for (i, b) in blk[2..66].iter_mut().enumerate() {
                *b = ((i * 97 + block_idx * 43 + 23) & 0xff) as u8;
            }
            for (i, b) in blk[66..74].iter_mut().enumerate() {
                *b = ((i * 59 + block_idx * 17 + 0x3C) & 0xff) as u8;
            }
            // Deterministic end-of-table probes: qs=0xFF/qh=0xFF selects
            // index 511 (table word 8479), qs=0/qh=0xFF selects index 256.
            if block_idx % 8 == 0 {
                blk[2..66].fill(0xFF);
                blk[66..74].fill(0xFF);
            } else if block_idx % 8 == 1 {
                blk[2..66].fill(0x00);
                blk[66..74].fill(0xFF);
            }
            for (i, b) in blk[74..106].iter_mut().enumerate() {
                *b = ((i * 71 + block_idx * 37 + 0x81) & 0xff) as u8;
            }
            // Scale nibbles explicitly include 0 and 15.
            let sc = [0x0Fu8, 0xF0, 0x1E, 0xE1];
            blk[106..110].copy_from_slice(&sc);
        }
        GgmlType::TQ1_0 => {
            put_f16(
                &mut blk,
                52,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.001
                } else {
                    0.001
                },
            );
            let sel = block_idx % 9;
            if sel == 0 {
                // All 0xFF bytes: +1 trit at every pow3 position.
                blk[0..52].fill(0xFF);
            } else if sel == 1 {
                // All 0x00 bytes: -1 trit at every pow3 position.
                blk[0..52].fill(0x00);
            } else if sel == 2 {
                // All 0x80 bytes: q = 128 * odd mod 256 = 128 -> xi = 1 -> 0.
                blk[0..52].fill(0x80);
            } else {
                for (i, b) in blk[0..48].iter_mut().enumerate() {
                    *b = ((i * 37 + block_idx * 53 + 11) & 0xff) as u8;
                }
                for (i, b) in blk[48..52].iter_mut().enumerate() {
                    *b = ((i * 29 + block_idx * 61 + 0x5A) & 0xff) as u8;
                }
            }
        }
        GgmlType::TQ2_0 => {
            put_f16(
                &mut blk,
                64,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.002
                } else {
                    0.002
                },
            );
            let sel = block_idx % 9;
            if sel == 0 {
                blk[0..64].fill(0xFF); // all codes 3 -> +2d
            } else if sel == 1 {
                blk[0..64].fill(0x00); // all codes 0 -> -d
            } else if sel == 2 {
                blk[0..64].fill(0xAA); // all codes 2 -> +d
            } else if sel == 3 && !neg_d {
                blk[0..64].fill(0x55); // all codes 1 -> 0
            } else {
                for (i, b) in blk[0..64].iter_mut().enumerate() {
                    *b = ((i * 97 + block_idx * 43 + 23) & 0xff) as u8;
                }
            }
        }
        GgmlType::NVFP4 => {
            // Four UE4M3 sub-block scale bytes at 0..4, 32 nibble bytes at
            // 4..36. Covers edge scales 0x00 (zero), 0x01/0x07 (subnormal),
            // 0x38/0x40 (ordinary), 0x7F (NaN-code -> 0), 0x80/0x81 (bit 7
            // masked; 0x80 -> 0, 0x81 -> 2^-10 subnormal), and 0xFF (extreme
            // 240, paired with zero nibbles). The 0x38 phase has a sparse
            // 0x11 nibble byte per sub-block (nonzero 0.5 outputs); the mixed
            // [0x80, 0x81, 0x7F, 0xFF] phase has a sparse 0x11 byte in the
            // 0x81 sub-block (nonzero 2^-10 outputs) and zero/pattern nibbles
            // elsewhere so every handcrafted block stays finite and bounded.
            let qs = [
                0x10u8, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xA9, 0xBA, 0xCB, 0xDC,
                0xED, 0xFE, 0x0F,
            ];
            let sel = block_idx % 10;
            if zero_d {
                blk[0..4].fill(0x00);
                blk[4..36].fill(0x00);
            } else {
                match sel {
                    0 => {
                        // Zero scale + pattern nibbles -> all zero.
                        blk[0..4].fill(0x00);
                        for (i, b) in blk[4..36].iter_mut().enumerate() {
                            *b = qs[(i + block_idx) % qs.len()];
                        }
                    }
                    1 => {
                        // Tiny subnormal 0x01 + pattern nibbles (|w| <= 0.0117).
                        blk[0..4].fill(0x01);
                        for (i, b) in blk[4..36].iter_mut().enumerate() {
                            *b = qs[(i + block_idx) % qs.len()];
                        }
                    }
                    2 => {
                        // Max subnormal 0x07, nibble magnitudes limited to
                        // codes 0..3 (|w| <= 3 * 7 * 2^-10 ~0.0205).
                        blk[0..4].fill(0x07);
                        for (i, b) in blk[4..36].iter_mut().enumerate() {
                            *b = qs[(i + block_idx) % qs.len()] & 0x33;
                        }
                    }
                    3 => {
                        // Ordinary 0x38 (0.5) with one sparse 0x11 byte per
                        // sub-block, rest zero: nonzero 0.5 outputs (codes 1).
                        blk[0..4].fill(0x38);
                        blk[4..36].fill(0x00);
                        for s in 0..4usize {
                            blk[4 + s * 8] = 0x11;
                        }
                    }
                    4 => {
                        // Ordinary 0x40 (1.0) + zero nibbles (zero outputs).
                        blk[0..4].fill(0x40);
                        blk[4..36].fill(0x00);
                    }
                    5 => {
                        // Mixed edge scales: [0x80, 0x81, 0x7F, 0xFF]. Only the
                        // 0x81 sub-block has a sparse 0x11 byte (2^-10 outputs);
                        // 0x80/0x7F decode to zero scale and 0xFF has zero nibbles.
                        blk[0..4].copy_from_slice(&[0x80, 0x81, 0x7F, 0xFF]);
                        blk[4..36].fill(0x00);
                        for i in 0..8usize {
                            blk[4 + i] = qs[(i + block_idx) % qs.len()];
                            blk[4 + 16 + i] = qs[(i + block_idx) % qs.len()];
                        }
                        blk[4 + 8] = 0x11;
                    }
                    6 => {
                        // 0x7F NaN-code scale + pattern nibbles -> zero.
                        blk[0..4].fill(0x7F);
                        for (i, b) in blk[4..36].iter_mut().enumerate() {
                            *b = qs[(i + block_idx) % qs.len()];
                        }
                    }
                    7 => {
                        // Extreme 0xFF scale (240) + zero nibbles -> zero.
                        blk[0..4].fill(0xFF);
                        blk[4..36].fill(0x00);
                    }
                    8 => {
                        blk[0..4].fill(0x01);
                        blk[4..36].fill(0x00);
                    }
                    _ => {
                        // Tiny subnormal 0x01 + all-0xFF nibbles: every value
                        // is -12 * 2^-10 = -0.01171875 (bounded, finite).
                        blk[0..4].fill(0x01);
                        blk[4..36].fill(0xFF);
                    }
                }
            }
        }
        GgmlType::PTQ1_0 => {
            put_f16(
                &mut blk,
                26,
                if zero_d {
                    0.0
                } else if neg_d {
                    -0.0015
                } else {
                    0.0015
                },
            );
            let sel = block_idx % 9;
            if sel == 0 {
                blk[0..26].fill(0xFF);
            } else if sel == 1 {
                blk[0..26].fill(0x00);
            } else if sel == 2 {
                blk[0..26].fill(0x80);
            } else {
                for (i, b) in blk[0..24].iter_mut().enumerate() {
                    *b = ((i * 89 + block_idx * 47 + 13) & 0xff) as u8;
                }
                for (i, b) in blk[24..26].iter_mut().enumerate() {
                    *b = ((i * 59 + block_idx * 17 + 0x3C) & 0xff) as u8;
                }
            }
        }
        other => {
            return Err(format!(
                "handcrafted raw blocks unsupported for GGML type {other:?}"
            ));
        }
    }
    Ok(blk)
}

fn handcrafted_raw_tensor(
    ty: GgmlType,
    numel: usize,
    block_offset: usize,
) -> Result<Vec<u8>, String> {
    let bs = ty.block_size();
    if numel % bs != 0 {
        return Err(format!(
            "handcrafted raw tensor numel {numel} is not a multiple of {ty:?} block size {bs}"
        ));
    }
    let blocks = numel / bs;
    let mut out = Vec::with_capacity(blocks * ty.type_size());
    for b in 0..blocks {
        out.extend_from_slice(&handcrafted_raw_block(ty, block_offset.wrapping_add(b))?);
    }
    Ok(out)
}

/// Fast deterministic valid-block fixture encoder for the grid-search IQ types
/// (the production encoder is intentionally exhaustive and far too slow for
/// multi-million-value synthetic fixtures in debug builds). Uses the supplied
/// values only to seed a per-block hash; every emitted grid index, sign-table
/// index, E8M0/scale nibble and f16 scale is valid GGML, with bounded
/// magnitudes. CPU/GPU parity tests dequantize the same blocks.
fn fast_iq_fixture_encode(values: &[f32], ty: GgmlType) -> Result<Vec<u8>, String> {
    let bs = ty.block_size();
    let ts = ty.type_size();
    if bs != 256 || values.len() % bs != 0 {
        return Err(format!(
            "fast IQ fixture encoder expects 256-value blocks, got {ty:?} len {}",
            values.len()
        ));
    }
    let blocks = values.len() / bs;
    let mut out = Vec::with_capacity(blocks * ts);
    let mut base_hash = 0xcbf2_9ce4_8422_2325u64;
    for &v in values.iter().take(256) {
        base_hash ^= v.to_bits() as u64;
        base_hash = base_hash.wrapping_mul(0x1000_0000_01b3);
    }
    let mix = |h: &mut u64| -> u64 {
        *h ^= *h >> 12;
        *h ^= *h << 25;
        *h ^= *h >> 27;
        h.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    for b in 0..blocks {
        let mut block_hash =
            0x9e37_79b9_7f4a_7c15u64 ^ (b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        for &v in &values[b * bs..(b + 1) * bs] {
            block_hash ^= v.to_bits() as u64;
            block_hash = block_hash.wrapping_mul(0x1000_0000_01b3);
        }
        block_hash ^= base_hash.rotate_left((b as u32) & 31);
        let mut st = block_hash | 1;
        let mut blk = vec![0u8; ts];
        // IQ2 scale nibbles cycle through 0, 1, 7, 8, 14 and 15 so every
        // block exercises zero and extreme 4-bit scales.
        const IQ2_SCALES: [u8; 6] = [0, 1, 7, 8, 14, 15];
        match ty {
            GgmlType::IQ2_XXS => {
                let d = 0.00015 + ((mix(&mut st) & 7) as f32) * 0.00005;
                blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                for ib in 0..8usize {
                    let lo = mix(&mut st) as u32;
                    let hi = mix(&mut st) as u32;
                    let a0 = lo;
                    let code = u32::from(IQ2_SCALES[ib % IQ2_SCALES.len()]);
                    let a1 = (hi & 0x0fff_ffff) | (code << 28);
                    let off = 2 + ib * 8;
                    blk[off..off + 4].copy_from_slice(&a0.to_le_bytes());
                    blk[off + 4..off + 8].copy_from_slice(&a1.to_le_bytes());
                }
            }
            GgmlType::IQ2_XS => {
                let d = 0.00012 + ((mix(&mut st) & 7) as f32) * 0.00004;
                blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                for q in &mut blk[2..66] {
                    *q = (mix(&mut st) >> 24) as u8;
                }
                for (ib, sc) in blk[66..74].iter_mut().enumerate() {
                    let lo = IQ2_SCALES[ib % IQ2_SCALES.len()];
                    let hi = IQ2_SCALES[(ib + 3) % IQ2_SCALES.len()];
                    *sc = lo | (hi << 4);
                }
            }
            GgmlType::IQ2_S => {
                let d = 0.00010 + ((mix(&mut st) & 7) as f32) * 0.000035;
                blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                for q in &mut blk[2..66] {
                    *q = (mix(&mut st) >> 24) as u8;
                }
                for qh in &mut blk[66..74] {
                    *qh = (mix(&mut st) >> 24) as u8;
                }
                for (ib, sc) in blk[74..82].iter_mut().enumerate() {
                    let lo = IQ2_SCALES[ib % IQ2_SCALES.len()];
                    let hi = IQ2_SCALES[(ib + 3) % IQ2_SCALES.len()];
                    *sc = lo | (hi << 4);
                }
            }
            GgmlType::IQ1_S => {
                let d = 0.0008 + ((mix(&mut st) & 7) as f32) * 0.00025;
                blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                for q in &mut blk[2..34] {
                    *q = (mix(&mut st) >> 24) as u8;
                }
                for qh in &mut blk[34..50] {
                    *qh = (mix(&mut st) >> 24) as u8;
                }
            }
            GgmlType::IQ1_M => {
                let d = 0.0008 + ((mix(&mut st) & 7) as f32) * 0.00025;
                let bits = f32_to_f16(d);
                for k in 0..4usize {
                    let low = (mix(&mut st) & 0x0fff) as u16;
                    let sc = (((bits >> (4 * k)) & 0x000f) << 12) | low;
                    blk[48 + 2 * k..50 + 2 * k].copy_from_slice(&sc.to_le_bytes());
                }
                for q in &mut blk[0..32] {
                    *q = (mix(&mut st) >> 24) as u8;
                }
                for qh in &mut blk[32..48] {
                    *qh = (mix(&mut st) >> 24) as u8;
                }
            }
            GgmlType::IQ3_XXS => {
                // Bounded scale so worst-case 62-byte IQ3XXS grid values stay
                // well below the seeded weight magnitudes.
                let d = 0.00002 + ((mix(&mut st) & 7) as f32) * 0.000006;
                blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                for q in &mut blk[2..66] {
                    *q = (mix(&mut st) >> 24) as u8;
                }
                for (ib, code) in blk[66..98].chunks_exact_mut(4).enumerate() {
                    let w = ((mix(&mut st) as u32) & 0x0fff_ffff)
                        | (u32::from(IQ2_SCALES[ib % IQ2_SCALES.len()]) << 28);
                    for (b, &v) in w.to_le_bytes().iter().enumerate() {
                        code[b] = v;
                    }
                }
            }
            GgmlType::IQ3_S => {
                let d = 0.00001 + ((mix(&mut st) & 7) as f32) * 0.000004;
                blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                for q in &mut blk[2..66] {
                    *q = (mix(&mut st) >> 24) as u8;
                }
                for qh in &mut blk[66..74] {
                    *qh = (mix(&mut st) >> 24) as u8;
                }
                for sg in &mut blk[74..106] {
                    *sg = (mix(&mut st) >> 24) as u8;
                }
                for (i, sc) in blk[106..110].iter_mut().enumerate() {
                    let lo = IQ2_SCALES[i % IQ2_SCALES.len()];
                    let hi = IQ2_SCALES[(i + 3) % IQ2_SCALES.len()];
                    *sc = lo | (hi << 4);
                }
            }
            other => return Err(format!("fast IQ fixture encoder unsupported for {other:?}")),
        }
        out.extend_from_slice(&blk);
    }
    Ok(out)
}

fn build_tiny_moe_gguf(spec: &TinyMoeSpec) -> Result<Vec<u8>, String> {
    let e = spec.n_embd;
    let ffe = spec.n_ff_expert;
    let ne = spec.n_expert;
    let arch = spec.arch;
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String(arch.to_string()));
    b.add_metadata(
        "general.name",
        Value::String(format!("tiny-moe-{}", spec.seed)),
    );
    b.add_metadata(format!("{arch}.embedding_length"), Value::U32(e as u32));
    b.add_metadata(
        format!("{arch}.block_count"),
        Value::U32(spec.n_layer as u32),
    );
    b.add_metadata(
        format!("{arch}.attention.head_count"),
        Value::U32(spec.n_head as u32),
    );
    b.add_metadata(
        format!("{arch}.attention.head_count_kv"),
        Value::U32(spec.n_head_kv as u32),
    );
    b.add_metadata(
        format!("{arch}.attention.key_length"),
        Value::U32(spec.key_len as u32),
    );
    b.add_metadata(
        format!("{arch}.attention.value_length"),
        Value::U32(spec.value_len as u32),
    );
    b.add_metadata(
        format!("{arch}.feed_forward_length"),
        Value::U32(ffe as u32),
    );
    b.add_metadata(
        format!("{arch}.context_length"),
        Value::U32(spec.context_length as u32),
    );
    b.add_metadata(
        format!("{arch}.rope.dimension_count"),
        Value::U32(spec.rope_dim as u32),
    );
    b.add_metadata(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(1e-5),
    );
    b.add_metadata(format!("{arch}.expert_count"), Value::U32(ne as u32));
    b.add_metadata(
        format!("{arch}.expert_used_count"),
        Value::U32(spec.n_expert_used as u32),
    );
    b.add_metadata(
        format!("{arch}.expert_feed_forward_length"),
        Value::U32(ffe as u32),
    );
    if let Some(scale) = spec.logit_scale {
        b.add_metadata(format!("{arch}.logit_scale"), Value::F32(scale));
    }
    if let Some(cap) = spec.final_logit_softcap {
        b.add_metadata(format!("{arch}.final_logit_softcapping"), Value::F32(cap));
    }
    // Minimal tokenizer metadata so Engine::load can build a tokenizer.
    if spec.byte_vocab {
        assert!(
            (2..=256).contains(&spec.n_vocab),
            "byte_vocab requires 2 <= n_vocab <= 256 (got {})",
            spec.n_vocab
        );
        b.add_metadata("tokenizer.ggml.model", Value::String("llama".to_string()));
        // Reserve the highest id for the SentencePiece space marker `▁` so
        // every printable ASCII byte (including spaces) maps to one token.
        let n_bytes = spec.n_vocab - 1;
        let mut tokens: Vec<String> = (0..n_bytes).map(|i| format!("<0x{i:02x}>")).collect();
        tokens.push("\u{2581}".to_string());
        let mut token_types = vec![Value::I32(6); spec.n_vocab];
        token_types[n_bytes] = Value::I32(1);
        b.add_metadata("tokenizer.ggml.tokens", str_array(tokens));
        b.add_metadata("tokenizer.ggml.add_space_prefix", Value::Bool(false));
        b.add_metadata(
            "tokenizer.ggml.scores",
            Value::Array {
                ty: 6,
                values: (0..spec.n_vocab).map(|_| Value::F32(0.0)).collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            Value::Array {
                ty: 5,
                values: token_types,
            },
        );
    } else {
        b.add_metadata(
            "tokenizer.ggml.tokens",
            str_array((0..spec.n_vocab).map(|i| format!("t{i}")).collect()),
        );
        b.add_metadata(
            "tokenizer.ggml.scores",
            Value::Array {
                ty: 6,
                values: (0..spec.n_vocab).map(|_| Value::F32(0.0)).collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            Value::Array {
                ty: 5,
                values: (0..spec.n_vocab).map(|_| Value::I32(1)).collect(),
            },
        );
    }

    let add_typed_tensor = |b: &mut GgufBuilder,
                            name: &str,
                            dims: &[u64],
                            values: &[f32],
                            ty: GgmlType|
     -> Result<(), String> {
        b.add_f32_tensor(name, dims, ty, values)
            .map(|_| ())
            .map_err(|e| format!("tensor '{name}': {e}"))
    };
    let add_f32_tensor =
        |b: &mut GgufBuilder, name: &str, dims: &[u64], values: &[f32]| -> Result<(), String> {
            add_typed_tensor(b, name, dims, values, spec.source_ty)
        };
    let add_expert_tensor = |b: &mut GgufBuilder,
                             name: &str,
                             dims: &[u64],
                             values: &[f32],
                             ty: GgmlType,
                             layer: usize,
                             kind: usize|
     -> Result<(), String> {
        let data = if spec.handcrafted_raw_blocks {
            if values.len() % ne != 0 {
                return Err(format!(
                    "tensor '{name}': expert element count {} not divisible by n_expert {ne}",
                    values.len()
                ));
            }
            let per_expert = values.len() / ne;
            let mut data = Vec::new();
            for expert in 0..ne {
                // Seed each (layer, expert, tensor) with its own block offset
                // so zero-d/negative-scale/qh patterns vary per expert and
                // tensor instead of repeating in lockstep.
                let block_offset = ((layer * 3 + 1) * 37 + expert * 53 + kind * 71) % 256;
                let part = handcrafted_raw_tensor(ty, per_expert, block_offset)
                    .map_err(|e| format!("tensor '{name}' expert {expert}: {e}"))?;
                data.extend_from_slice(&part);
            }
            data
        } else {
            let mut data = if matches!(
                ty,
                GgmlType::IQ2_XXS
                    | GgmlType::IQ2_XS
                    | GgmlType::IQ2_S
                    | GgmlType::IQ1_S
                    | GgmlType::IQ1_M
                    | GgmlType::IQ3_XXS
                    | GgmlType::IQ3_S
            ) {
                fast_iq_fixture_encode(values, ty).map_err(|e| format!("tensor '{name}': {e}"))?
            } else {
                loki_gguf::quant_convert::encode_f32(values, ty)
                    .map_err(|e| format!("tensor '{name}': {e}"))?
            };
            if ty == GgmlType::Q6_K && spec.raw_q6k_negative_scales {
                let neg = [0xFFu8, 0xFE, 0x80, 0x81, 0xC0, 0xBF, 0xFF, 0xFD];
                for (bi, blk) in data.chunks_exact_mut(210).enumerate() {
                    for i in 0..16 {
                        blk[192 + i] = neg[(i + bi) % neg.len()];
                    }
                }
            }
            data
        };
        b.add_tensor(name, dims, ty, data);
        Ok(())
    };
    let add_vec_tensor = |b: &mut GgufBuilder, name: &str, values: &[f32]| -> Result<(), String> {
        b.add_f32_tensor(name, &[values.len() as u64], GgmlType::F32, values)
            .map(|_| ())
            .map_err(|e| format!("tensor '{name}': {e}"))
    };

    let base_seed = spec.seed;
    let scale = 0.08f32;
    add_f32_tensor(
        &mut b,
        "token_embd.weight",
        &[e as u64, spec.n_vocab as u64],
        &seeded_values(e * spec.n_vocab, base_seed ^ 0x11, 0.15),
    )?;
    add_vec_tensor(&mut b, "output_norm.weight", &norm_ones(e))?;
    if !spec.tied_output {
        add_f32_tensor(
            &mut b,
            "output.weight",
            &[e as u64, spec.n_vocab as u64],
            &seeded_values(e * spec.n_vocab, base_seed ^ 0x22, 0.12),
        )?;
    }

    let q_dim = spec.n_head * spec.key_len;
    let kv_dim = spec.n_head_kv * spec.key_len;
    let v_dim = spec.n_head_kv * spec.value_len;
    let o_dim = spec.n_head * spec.value_len;
    for l in 0..spec.n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        let lseed = base_seed ^ ((l as u64 + 1).wrapping_mul(0xA5A5_5A5A_1234_5678));
        add_vec_tensor(&mut b, &p("attn_norm.weight"), &norm_ones(e))?;
        add_vec_tensor(&mut b, &p("ffn_norm.weight"), &norm_ones(e))?;
        add_f32_tensor(
            &mut b,
            &p("attn_q.weight"),
            &[e as u64, q_dim as u64],
            &seeded_values(e * q_dim, lseed ^ 0x31, scale),
        )?;
        add_f32_tensor(
            &mut b,
            &p("attn_k.weight"),
            &[e as u64, kv_dim as u64],
            &seeded_values(e * kv_dim, lseed ^ 0x32, scale),
        )?;
        add_f32_tensor(
            &mut b,
            &p("attn_v.weight"),
            &[e as u64, v_dim as u64],
            &seeded_values(e * v_dim, lseed ^ 0x33, scale),
        )?;
        add_f32_tensor(
            &mut b,
            &p("attn_output.weight"),
            &[o_dim as u64, e as u64],
            &seeded_values(o_dim * e, lseed ^ 0x34, scale),
        )?;
        if spec.qk_norm {
            let qn: Vec<f32> = seeded_values(spec.key_len, lseed ^ 0x35, 0.05)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let kn: Vec<f32> = seeded_values(spec.key_len, lseed ^ 0x36, 0.05)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            add_vec_tensor(&mut b, &p("attn_q_norm.weight"), &qn)?;
            add_vec_tensor(&mut b, &p("attn_k_norm.weight"), &kn)?;
        }
        // Router: wider scale so tokens choose distinct experts.
        add_f32_tensor(
            &mut b,
            &p("ffn_gate_inp.weight"),
            &[e as u64, ne as u64],
            &seeded_values(e * ne, lseed ^ 0x40, 0.25),
        )?;
        let exps = e * ffe * ne;
        let (default_gate_ty, default_up_ty, default_down_ty) = (
            spec.expert_gate_ty.unwrap_or(spec.source_ty),
            spec.expert_up_ty.unwrap_or(spec.source_ty),
            spec.expert_down_ty.unwrap_or(spec.source_ty),
        );
        let (expert_gate_ty, expert_up_ty, expert_down_ty) = spec
            .layer_expert_types
            .iter()
            .rev()
            .find(|(layer, _, _, _)| *layer == l)
            .map(|&(_, g, u, d)| (g, u, d))
            .unwrap_or((default_gate_ty, default_up_ty, default_down_ty));
        add_expert_tensor(
            &mut b,
            &p("ffn_gate_exps.weight"),
            &[e as u64, ffe as u64, ne as u64],
            &seeded_values(exps, lseed ^ 0x51, 0.10 * spec.expert_value_scale),
            expert_gate_ty,
            l,
            0,
        )?;
        add_expert_tensor(
            &mut b,
            &p("ffn_up_exps.weight"),
            &[e as u64, ffe as u64, ne as u64],
            &seeded_values(exps, lseed ^ 0x52, 0.10 * spec.expert_value_scale),
            expert_up_ty,
            l,
            1,
        )?;
        add_expert_tensor(
            &mut b,
            &p("ffn_down_exps.weight"),
            &[ffe as u64, e as u64, ne as u64],
            &seeded_values(exps, lseed ^ 0x53, 0.10 * spec.expert_value_scale),
            expert_down_ty,
            l,
            2,
        )?;
        if spec.shared_expert {
            add_f32_tensor(
                &mut b,
                &p("ffn_gate_shexp.weight"),
                &[e as u64, ffe as u64],
                &vec![0.0f32; e * ffe],
            )?;
        }
    }
    b.build().map_err(|e| e.to_string())
}

/// Build (in memory) a synthetic tiny MoE GGUF and parse its config.
pub(crate) fn write_tiny_moe_model_in_memory(
    tag: &str,
    spec: &TinyMoeSpec,
) -> (GgufFile, ModelConfig) {
    let bytes = build_tiny_moe_gguf(spec)
        .unwrap_or_else(|e| panic!("failed to build tiny MoE fixture '{tag}': {e}"));
    let gguf = GgufFile::from_bytes(bytes)
        .unwrap_or_else(|e| panic!("failed to parse tiny MoE fixture '{tag}': {e}"));
    let cfg = ModelConfig::from_gguf(&gguf)
        .unwrap_or_else(|e| panic!("failed to read tiny MoE config '{tag}': {e}"));
    (gguf, cfg)
}

/// Write a synthetic tiny MoE GGUF to an explicit path (benchmark fixtures).
pub(crate) fn write_tiny_moe_model_to(path: &std::path::Path, spec: &TinyMoeSpec) {
    let bytes = build_tiny_moe_gguf(spec).unwrap_or_else(|e| {
        panic!(
            "failed to build tiny MoE fixture at {}: {e}",
            path.display()
        )
    });
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, bytes).unwrap();
}

/// Write a synthetic tiny MoE GGUF to a fresh temp directory.
/// Returns `(gguf_path, parsed_gguf, config)`.
pub(crate) fn write_tiny_moe_model(
    tag: &str,
    spec: &TinyMoeSpec,
) -> (PathBuf, GgufFile, ModelConfig) {
    let n = FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("loki-moe-{}-{}-{}", std::process::id(), tag, n));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny-moe.gguf");
    let bytes = build_tiny_moe_gguf(spec)
        .unwrap_or_else(|e| panic!("failed to build tiny MoE fixture '{tag}': {e}"));
    std::fs::write(&path, bytes).unwrap();
    let gguf = GgufFile::open(&path)
        .unwrap_or_else(|e| panic!("failed to open tiny MoE fixture '{tag}': {e}"));
    let cfg = ModelConfig::from_gguf(&gguf)
        .unwrap_or_else(|e| panic!("failed to read tiny MoE config '{tag}': {e}"));
    (path, gguf, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use loki_gguf::quant::dequantize_block;

    const NEW_LOWBIT_TYPES: [GgmlType; 9] = [
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::MXFP4,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
    ];

    const BATCH2_TYPES: [GgmlType; 9] = [
        GgmlType::Q4_1,
        GgmlType::Q5_1,
        GgmlType::Q8_1,
        GgmlType::Q8_K,
        GgmlType::Q2_0,
        GgmlType::Q1_0,
        GgmlType::IQ4_NL,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
    ];

    const BATCH3_TYPES: [GgmlType; 4] = [
        GgmlType::TQ1_0,
        GgmlType::TQ2_0,
        GgmlType::NVFP4,
        GgmlType::PTQ1_0,
    ];

    fn put_f16(blk: &mut [u8], off: usize, v: f32) {
        blk[off..off + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
    }

    fn trit_ref(byte: u8, pow3: u8) -> f32 {
        let q = byte.wrapping_mul(pow3) as u16;
        (((q * 3) >> 8) as i32 - 1) as f32
    }

    fn e4m3_ref(x: u8) -> f32 {
        if x == 0 || x == 0x7F {
            return 0.0;
        }
        let exp = ((x >> 3) & 0xF) as i32;
        let man = (x & 7) as f32;
        let raw = if exp == 0 {
            man * 2.0f32.powi(-9)
        } else {
            (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
        };
        raw * 0.5
    }

    const KVALUES_FP4_REF: [f32; 16] = [
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
    ];

    #[test]
    fn handcrafted_batch3_blocks_dequantize_finite_and_sizes() {
        assert_eq!(BATCH3_TYPES.len(), 4);
        for ty in BATCH3_TYPES {
            let mut saw_zero = false;
            let mut saw_nonzero = false;
            let mut saw_negative_scale = false;
            for idx in 0..18usize {
                let blk = handcrafted_raw_block(ty, idx)
                    .unwrap_or_else(|e| panic!("{ty:?} block {idx}: {e}"));
                assert_eq!(blk.len(), ty.type_size(), "{ty:?} block {idx} size");
                let out = dequant_block(ty, &blk);
                assert!(
                    out.iter().all(|v| v.is_finite()),
                    "{ty:?} block {idx} produced non-finite values: {:?}",
                    out.iter()
                        .filter(|v| !v.is_finite())
                        .take(4)
                        .collect::<Vec<_>>()
                );
                if out.iter().all(|&v| v == 0.0) {
                    saw_zero = true;
                }
                if out.iter().any(|&v| v != 0.0) {
                    saw_nonzero = true;
                }
                match ty {
                    GgmlType::TQ1_0 | GgmlType::TQ2_0 | GgmlType::PTQ1_0 => {
                        let sign_byte = match ty {
                            GgmlType::TQ1_0 => 53,
                            GgmlType::TQ2_0 => 65,
                            _ => 27,
                        };
                        let is_neg = blk[sign_byte] & 0x80 != 0;
                        assert_eq!(is_neg, idx % 8 == 4, "{ty:?} block {idx} negative scale");
                        if is_neg {
                            saw_negative_scale = true;
                            assert!(
                                out.iter().any(|&v| v != 0.0),
                                "{ty:?} block {idx} negative-scale block decoded to all zeros"
                            );
                        }
                    }
                    GgmlType::NVFP4 => {
                        // No signed scale; zero outputs come from scale byte
                        // 0x00/0x7F or all-zero nibbles.
                    }
                    _ => unreachable!(),
                }
            }
            assert!(saw_zero, "{ty:?}: no all-zero block in handcrafted set");
            assert!(saw_nonzero, "{ty:?}: no nonzero block in handcrafted set");
            if ty != GgmlType::NVFP4 {
                assert!(
                    saw_negative_scale,
                    "{ty:?}: no negative-d block in handcrafted set"
                );
            }
        }

        // Ternary handcrafted blocks cover all-zero, all-ones and 0x80
        // (zero-trit) byte patterns; TQ2_0 also covers 0xAA/0x55 planes.
        let blocks = |ty: GgmlType, range: std::ops::Range<usize>| -> Vec<Vec<u8>> {
            range
                .map(|i| handcrafted_raw_block(ty, i).unwrap())
                .collect()
        };
        for ty in [GgmlType::TQ1_0, GgmlType::PTQ1_0] {
            let n = if ty == GgmlType::TQ1_0 { 52 } else { 26 };
            let bl = blocks(ty, 0..4);
            for pat in [0x00u8, 0xFF, 0x80] {
                assert!(
                    bl.iter().any(|b| b[..n].iter().all(|&x| x == pat)),
                    "{ty:?}: missing 0x{pat:02X} pattern"
                );
            }
        }
        let tq2 = blocks(GgmlType::TQ2_0, 0..5);
        for pat in [0x00u8, 0xFF, 0xAA, 0x55] {
            assert!(
                tq2.iter().any(|b| b[..64].iter().all(|&x| x == pat)),
                "TQ2_0: missing 0x{pat:02X} pattern"
            );
        }

        // NVFP4 handcrafted set covers the E4M3 edge scale bytes, all-zero /
        // all-0xFF nibble patterns, and nonzero sparse edge phases (0x38
        // sparse 0x11; mixed [0x80, 0x81, 0x7F, 0xFF] with a sparse 0x11 in
        // the 0x81 sub-block).
        let nv = blocks(GgmlType::NVFP4, 0..18);
        let mut scales = Vec::new();
        let mut saw_zero_nibbles = false;
        let mut saw_ff_nibbles = false;
        let mut saw_sparse_038 = false;
        let mut saw_mixed_edge = false;
        for blk in &nv {
            for &sc in &blk[0..4] {
                scales.push(sc);
            }
            if blk[4..36].iter().all(|&b| b == 0x00) {
                saw_zero_nibbles = true;
            }
            if blk[4..36].iter().all(|&b| b == 0xFF) {
                saw_ff_nibbles = true;
            }
            if blk[0..4].iter().all(|&b| b == 0x38)
                && blk[4..36].iter().filter(|&&b| b == 0x11).count() == 4
            {
                let out = dequant_block(GgmlType::NVFP4, blk);
                assert_eq!(
                    out.iter().filter(|&&v| v != 0.0).count(),
                    8,
                    "NVFP4 0x38 sparse edge nonzeros"
                );
                for s in 0..4usize {
                    assert_eq!(out[s * 16], 0.5, "NVFP4 0x38 sparse low s={s}");
                    assert_eq!(out[s * 16 + 8], 0.5, "NVFP4 0x38 sparse high s={s}");
                }
                assert!(out.iter().all(|&v| v == 0.5 || v == 0.0));
                saw_sparse_038 = true;
            }
            if blk[0..4] == [0x80, 0x81, 0x7F, 0xFF] {
                let out = dequant_block(GgmlType::NVFP4, blk);
                assert_eq!(
                    out.iter().filter(|&&v| v != 0.0).count(),
                    2,
                    "NVFP4 mixed edge nonzeros"
                );
                for (i, &v) in out.iter().enumerate() {
                    let want = if i == 16 || i == 24 {
                        1.0 / 1024.0
                    } else {
                        0.0
                    };
                    assert_eq!(v, want, "NVFP4 mixed edge value {i}");
                }
                saw_mixed_edge = true;
            }
        }
        for v in [0u8, 1, 7, 0x38, 0x40, 0x7F, 0x80, 0x81, 0xFF] {
            assert!(scales.contains(&v), "NVFP4 edge scale 0x{v:02X} missing");
        }
        assert!(saw_zero_nibbles, "NVFP4: no all-zero nibble pattern");
        assert!(saw_ff_nibbles, "NVFP4: no all-0xFF nibble pattern");
        assert!(saw_sparse_038, "NVFP4: no 0x38 sparse nonzero edge phase");
        assert!(
            saw_mixed_edge,
            "NVFP4: no mixed 0x80/0x81/0x7F/0xFF edge phase"
        );
    }

    #[test]
    fn handcrafted_batch3_edge_blocks_exact_values() {
        const POW3: [u8; 5] = [1, 3, 9, 27, 81];

        // TQ1_0: base-3 trit byte 0x00 -> -d, 0x80 -> 0, 0xFF -> +d at every
        // pow3 position; negative d; zero d.
        let mut blk = vec![0u8; 54];
        put_f16(&mut blk, 52, 2.0);
        blk[0..52].fill(0xFF);
        let out = dequant_block(GgmlType::TQ1_0, &blk);
        assert!(out.iter().all(|&v| v == 2.0), "{out:?}");
        blk[0..52].fill(0x00);
        let out = dequant_block(GgmlType::TQ1_0, &blk);
        assert!(out.iter().all(|&v| v == -2.0), "{out:?}");
        blk[0..52].fill(0x80);
        let out = dequant_block(GgmlType::TQ1_0, &blk);
        assert!(out.iter().all(|&v| v == 0.0), "{out:?}");
        put_f16(&mut blk, 52, -2.0);
        blk[0..52].fill(0xFF);
        let out = dequant_block(GgmlType::TQ1_0, &blk);
        assert!(out.iter().all(|&v| v == -2.0), "{out:?}");
        // Layout-ordering check with nontrivial bytes at every stage:
        // qs[0..32] x5 pow3 (160), qs[32..48] x5 (80), qh[0..4] x4 (16).
        put_f16(&mut blk, 52, 2.0);
        for i in 0..48 {
            blk[i] = ((i * 37 + 11) & 0xff) as u8;
        }
        for i in 0..4 {
            blk[48 + i] = ((i * 61 + 0x5A) & 0xff) as u8;
        }
        let out = dequant_block(GgmlType::TQ1_0, &blk);
        let mut want = Vec::new();
        for &p in &POW3 {
            for m in 0..32 {
                want.push(trit_ref(blk[m], p) * 2.0);
            }
        }
        for &p in &POW3 {
            for m in 0..16 {
                want.push(trit_ref(blk[32 + m], p) * 2.0);
            }
        }
        for &p in &POW3[..4] {
            for h in 0..4 {
                want.push(trit_ref(blk[48 + h], p) * 2.0);
            }
        }
        assert_eq!(want.len(), 256);
        assert_eq!(out, want, "TQ1_0 layout order");
        put_f16(&mut blk, 52, 0.0);
        let out = dequant_block(GgmlType::TQ1_0, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // Independent base-3 packing identity (Low-3): pack q with the
        // documented encoder formula (not trit_value's multiply-shift trick)
        // and verify quant::dequantize_block extracts trit = digit - 1 at
        // every pow3 position for all q in 0..=242 and the q4*3 tail range.
        let pack_ref = |q: u16| -> u8 { ((u32::from(q) * 256 + 242) / 243) as u8 };
        let mut blk = vec![0u8; 54];
        put_f16(&mut blk, 52, 1.0);
        for q in 0..=242u16 {
            blk[0] = pack_ref(q);
            blk[48..52].fill(0);
            let out = dequant_block(GgmlType::TQ1_0, &blk);
            for k in 0..5usize {
                let digit = (q / 3u16.pow((4 - k) as u32)) % 3;
                let want = digit as f32 - 1.0;
                assert_eq!(out[k * 32], want, "TQ1_0 pack identity q={q} k={k}");
            }
        }
        for q4 in 0..=80u16 {
            blk[0] = 0;
            blk[48] = pack_ref(q4 * 3);
            let out = dequant_block(GgmlType::TQ1_0, &blk);
            for k in 0..4usize {
                let digit = (q4 / 3u16.pow((3 - k) as u32)) % 3;
                let want = digit as f32 - 1.0;
                assert_eq!(
                    out[240 + k * 4],
                    want,
                    "TQ1_0 tail pack identity q4={q4} k={k}"
                );
            }
        }
        // Hard-coded independent trit anchors (byte, pow3, expected; d=1).
        for (byte, pow3, want) in [
            (0x00u8, 1u8, -1.0f32),
            (0x01, 81, -1.0),
            (0x02, 81, 0.0),
            (0x40, 3, 1.0),
            (0x80, 27, 0.0),
            (0xAA, 9, 1.0),
            (0xFF, 81, 1.0),
        ] {
            let k = POW3.iter().position(|&p| p == pow3).unwrap();
            blk.fill(0);
            blk[0] = byte;
            put_f16(&mut blk, 52, 1.0);
            let out = dequant_block(GgmlType::TQ1_0, &blk);
            assert_eq!(
                out[k * 32],
                want,
                "trit anchor byte=0x{byte:02X} pow3={pow3}"
            );
        }

        // TQ2_0: 0x00 -> -d, 0x55 -> 0, 0xAA -> +d, 0xFF -> +2d; 0xE4 packs
        // codes [0,1,2,3] across shifts 0,2,4,6; negative d; zero d.
        let mut blk = vec![0u8; 66];
        put_f16(&mut blk, 64, 2.0);
        for (pat, want) in [(0x00u8, -2.0f32), (0x55, 0.0), (0xAA, 2.0), (0xFF, 4.0)] {
            blk[0..64].fill(pat);
            let out = dequant_block(GgmlType::TQ2_0, &blk);
            assert!(out.iter().all(|&v| v == want), "TQ2_0 0x{pat:02X}");
        }
        blk[0..64].fill(0xE4);
        let out = dequant_block(GgmlType::TQ2_0, &blk);
        for j in 0..256usize {
            // chunk = j/128, l = (j%128)/32, byte m = j%32 -> same 0xE4.
            let l = (j % 128) / 32;
            let code = (0xE4u32 >> (2 * l)) & 3;
            let want = (code as i32 - 1) as f32 * 2.0;
            assert_eq!(out[j], want, "TQ2_0 value {j}");
        }
        // Distinct bytes per plane/byte position check layout ordering.
        for i in 0..64 {
            blk[i] = ((i * 43 + 17) & 0xff) as u8;
        }
        let out = dequant_block(GgmlType::TQ2_0, &blk);
        let mut y = 0usize;
        for chunk in 0..2usize {
            for l in 0..4usize {
                for m in 0..32usize {
                    let q = (blk[chunk * 32 + m] >> (2 * l)) & 3;
                    assert_eq!(out[y], (q as f32 - 1.0) * 2.0, "TQ2_0 y={y}");
                    y += 1;
                }
            }
        }
        assert_eq!(y, 256);
        put_f16(&mut blk, 64, -2.0);
        blk[0..64].fill(0xFF);
        let out = dequant_block(GgmlType::TQ2_0, &blk);
        assert!(out.iter().all(|&v| v == -4.0), "{out:?}");
        put_f16(&mut blk, 64, 0.0);
        let out = dequant_block(GgmlType::TQ2_0, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // NVFP4: all 16 E2M1 codes exact (scale 0x40 = 1.0); nibble ordering
        // low -> values j, high -> values j+8; per-sub-block scale bytes.
        let mut blk = vec![0u8; 36];
        blk[0..4].fill(0x40);
        for code in 0..16u8 {
            blk[4..36].fill(code | (code << 4));
            let out = dequant_block(GgmlType::NVFP4, &blk);
            assert_eq!(blk.len(), 36);
            let want = KVALUES_FP4_REF[code as usize];
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(v, want, "NVFP4 code {code} value {i}");
            }
        }
        // Distinct per-sub-block scales [1.0, 0.5, 0.75, 0.25] and distinct
        // low/high nibble codes per 8-byte group.
        blk[0] = 0x40; // 1.0
        blk[1] = 0x38; // 0.5
        blk[2] = 0x3C; // 0.75
        blk[3] = 0x30; // 0.25
        let d = [1.0f32, 0.5, 0.75, 0.25];
        for s in 0..4usize {
            for j in 0..8usize {
                // low code 2 -> 2.0, high code 13 -> -6.0.
                blk[4 + s * 8 + j] = 2 | (13 << 4);
            }
        }
        let out = dequant_block(GgmlType::NVFP4, &blk);
        for s in 0..4usize {
            for j in 0..8usize {
                assert_eq!(out[s * 16 + j], 2.0 * d[s], "NVFP4 low s={s} j={j}");
                assert_eq!(out[s * 16 + j + 8], -6.0 * d[s], "NVFP4 high s={s} j={j}");
            }
        }
        // E4M3 hard-coded independent anchor table (scale byte -> value):
        // 0x00/0x7F/0x80 -> 0; subnormals 0x01 = 2^-10, 0x07 = 7*2^-10,
        // 0x81 = 2^-10 (bit 7 masked); normals 0x08 = 2^-7, 0x38 = 0.5,
        // 0x40 = 1.0, 0x78 = 128, 0x7E = 224; 0xFF -> 240 (max finite code
        // with bit 7 masked into exp=15/man=7). Nibble code 1 -> 1.0.
        for (x, want) in [
            (0x00u8, 0.0f32),
            (0x01, 1.0 / 1024.0),
            (0x07, 7.0 / 1024.0),
            (0x08, 1.0 / 128.0),
            (0x38, 0.5),
            (0x40, 1.0),
            (0x78, 128.0),
            (0x7E, 224.0),
            (0x7F, 0.0),
            (0x80, 0.0),
            (0x81, 1.0 / 1024.0),
            (0xFF, 240.0),
        ] {
            assert_eq!(e4m3_ref(x), want, "e4m3_ref anchor 0x{x:02X}");
            blk[0..4].fill(x);
            blk[4..36].fill(0x11);
            let out = dequant_block(GgmlType::NVFP4, &blk);
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(v, want, "NVFP4 scale 0x{x:02X} value {i}");
            }
        }
        // Sparse nonzero NVFP4 edge phase: 0x38 (0.5) with one 0x11 nibble
        // byte per sub-block (rest zero) -> exactly 2 values of 0.5 per
        // sub-block at j=0 (low) and j=8 (high).
        blk[0..4].fill(0x38);
        blk[4..36].fill(0x00);
        for s in 0..4usize {
            blk[4 + s * 8] = 0x11;
        }
        let out = dequant_block(GgmlType::NVFP4, &blk);
        for s in 0..4usize {
            for t in 0..16usize {
                let want = if t == 0 || t == 8 { 0.5 } else { 0.0 };
                assert_eq!(out[s * 16 + t], want, "NVFP4 sparse 0x38 s={s} t={t}");
            }
        }
        // Mixed edge phase [0x80, 0x81, 0x7F, 0xFF]: only the 0x81 sub-block
        // has a sparse 0x11 byte (2^-10 at j=0 and j=8); 0x80/0x7F decode to
        // zero scale and the 0xFF sub-block has zero nibbles.
        blk[0..4].copy_from_slice(&[0x80, 0x81, 0x7F, 0xFF]);
        blk[4..36].fill(0x00);
        blk[4 + 8] = 0x11;
        let out = dequant_block(GgmlType::NVFP4, &blk);
        for (i, &v) in out.iter().enumerate() {
            let want = if i == 16 || i == 24 {
                1.0 / 1024.0
            } else {
                0.0
            };
            assert_eq!(v, want, "NVFP4 mixed edge value {i}");
        }
        // Extreme scale 0xFF with max magnitude code 7 -> 2880 (finite).
        blk[0..4].fill(0xFF);
        blk[4..36].fill(0x77);
        let out = dequant_block(GgmlType::NVFP4, &blk);
        assert!(out.iter().all(|&v| v == 2880.0));
        // 0x7F (NaN code) with nonzero nibbles decodes to zero.
        blk[0..4].fill(0x7F);
        blk[4..36].fill(0xFF);
        let out = dequant_block(GgmlType::NVFP4, &blk);
        assert!(out.iter().all(|&v| v == 0.0));
        blk[0..4].fill(0x00);
        let out = dequant_block(GgmlType::NVFP4, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // PTQ1_0: qs[0..16] x5 pow3 (80), qs[16..24] x5 (40), qh[0..2] x4 (8).
        let mut blk = vec![0u8; 28];
        put_f16(&mut blk, 26, 2.0);
        blk[0..26].fill(0xFF);
        let out = dequant_block(GgmlType::PTQ1_0, &blk);
        assert!(out.iter().all(|&v| v == 2.0), "{out:?}");
        blk[0..26].fill(0x00);
        let out = dequant_block(GgmlType::PTQ1_0, &blk);
        assert!(out.iter().all(|&v| v == -2.0), "{out:?}");
        blk[0..26].fill(0x80);
        let out = dequant_block(GgmlType::PTQ1_0, &blk);
        assert!(out.iter().all(|&v| v == 0.0), "{out:?}");
        // Stage boundary pattern: qs[0..16]=+d, qs[16..24]=-d, qh=+d.
        blk[0..16].fill(0xFF);
        blk[16..24].fill(0x00);
        blk[24..26].fill(0xFF);
        let out = dequant_block(GgmlType::PTQ1_0, &blk);
        assert!(out[..80].iter().all(|&v| v == 2.0), "{:?}", &out[..80]);
        assert!(out[80..120].iter().all(|&v| v == -2.0));
        assert!(out[120..128].iter().all(|&v| v == 2.0));
        // Full layout ordering with nontrivial qs/qh bytes.
        for i in 0..24 {
            blk[i] = ((i * 53 + 7) & 0xff) as u8;
        }
        blk[24] = 0x3C;
        blk[25] = 0xC3;
        let out = dequant_block(GgmlType::PTQ1_0, &blk);
        let mut want = Vec::new();
        for &p in &POW3 {
            for m in 0..16 {
                want.push(trit_ref(blk[m], p) * 2.0);
            }
        }
        for &p in &POW3 {
            for m in 0..8 {
                want.push(trit_ref(blk[16 + m], p) * 2.0);
            }
        }
        for &p in &POW3[..4] {
            for h in 0..2 {
                want.push(trit_ref(blk[24 + h], p) * 2.0);
            }
        }
        assert_eq!(want.len(), 128);
        assert_eq!(out, want, "PTQ1_0 layout order");
        put_f16(&mut blk, 26, -2.0);
        blk[0..26].fill(0xFF);
        let out = dequant_block(GgmlType::PTQ1_0, &blk);
        assert!(out.iter().all(|&v| v == -2.0));
        put_f16(&mut blk, 26, 0.0);
        let out = dequant_block(GgmlType::PTQ1_0, &blk);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn handcrafted_batch2_blocks_dequantize_finite_and_sizes() {
        // Handcrafted blocks for all nine batch-2 types decode through
        // quant::dequantize_block to finite values, include all-zero blocks
        // (every 4th block has d = 0) and nonzero blocks, and have exact
        // block bytes.
        assert_eq!(BATCH2_TYPES.len(), 9);
        for ty in BATCH2_TYPES {
            let mut saw_zero = false;
            let mut saw_nonzero = false;
            let mut saw_negative_scale = false;
            for idx in 0..18usize {
                let blk = handcrafted_raw_block(ty, idx)
                    .unwrap_or_else(|e| panic!("{ty:?} block {idx}: {e}"));
                assert_eq!(blk.len(), ty.type_size(), "{ty:?} block {idx} size");
                let out = dequant_block(ty, &blk);
                assert!(
                    out.iter().all(|v| v.is_finite()),
                    "{ty:?} block {idx} produced non-finite values: {:?}",
                    out.iter()
                        .filter(|v| !v.is_finite())
                        .take(4)
                        .collect::<Vec<_>>()
                );
                // Exact negative-d blocks are `idx % 8 == 4`; their f16 d
                // (byte 1) or f32 d (byte 3) has the sign bit set and they
                // decode to nonzero finite values.
                let scale_sign_byte = if ty == GgmlType::Q8_K { blk[3] } else { blk[1] };
                let is_neg = scale_sign_byte & 0x80 != 0;
                assert_eq!(is_neg, idx % 8 == 4, "{ty:?} block {idx} negative scale");
                if is_neg {
                    saw_negative_scale = true;
                    assert!(
                        out.iter().any(|&v| v != 0.0),
                        "{ty:?} block {idx} negative-scale block decoded to all zeros"
                    );
                }
                if out.iter().all(|&v| v == 0.0) {
                    saw_zero = true;
                }
                if out.iter().any(|&v| v != 0.0) {
                    saw_nonzero = true;
                }
            }
            assert!(saw_zero, "{ty:?}: no all-zero block in handcrafted set");
            assert!(saw_nonzero, "{ty:?}: no nonzero block in handcrafted set");
            assert!(
                saw_negative_scale,
                "{ty:?}: no negative-d block in handcrafted set"
            );
        }
    }

    #[test]
    fn handcrafted_batch2_edge_blocks_exact_values() {
        use loki_gguf::quant_tables::{IQ3S_GRID, IQ3XXS_GRID};
        const IQ4NL: [f32; 16] = [
            -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
            69.0, 89.0, 113.0,
        ];

        // Q4_1: d=0.5, m=0.25. All-zero nibbles -> m; all-0xF -> 15d+m;
        // d=0 with m=0.5 -> m; zero scale with zero m -> zero.
        let mut blk = vec![0u8; 20];
        put_f16(&mut blk, 0, 0.5);
        put_f16(&mut blk, 2, 0.25);
        blk[4..20].fill(0xFF);
        let out = dequant_block(GgmlType::Q4_1, &blk);
        assert!(out.iter().all(|&v| v == 7.75), "{out:?}");
        blk[4..20].fill(0x00);
        let out = dequant_block(GgmlType::Q4_1, &blk);
        assert!(out.iter().all(|&v| v == 0.25));
        put_f16(&mut blk, 0, 0.0);
        put_f16(&mut blk, 2, 0.5);
        let out = dequant_block(GgmlType::Q4_1, &blk);
        assert!(out.iter().all(|&v| v == 0.5));
        put_f16(&mut blk, 2, 0.0);
        let out = dequant_block(GgmlType::Q4_1, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // Q5_1: d=0.5, m=0.25; qh=0x0000FFFF gives q=31 for values 0..15 and
        // q=15 for values 16..31 when qs=0xFF; qh=0xFF.. + qs=0xFF -> q=31.
        let mut blk = vec![0u8; 24];
        put_f16(&mut blk, 0, 0.5);
        put_f16(&mut blk, 2, 0.25);
        blk[4..8].copy_from_slice(&0x0000_FFFFu32.to_le_bytes());
        blk[8..24].fill(0xFF);
        let out = dequant_block(GgmlType::Q5_1, &blk);
        for (j, &v) in out.iter().enumerate() {
            let want = if j < 16 {
                31.0 * 0.5 + 0.25
            } else {
                15.0 * 0.5 + 0.25
            };
            assert_eq!(v, want, "Q5_1 value {j}");
        }
        blk[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let out = dequant_block(GgmlType::Q5_1, &blk);
        assert!(out.iter().all(|&v| v == 15.75));
        blk[4..8].fill(0);
        blk[8..24].fill(0);
        let out = dequant_block(GgmlType::Q5_1, &blk);
        assert!(out.iter().all(|&v| v == 0.25));

        // Q8_1: `s` is ignored; d=0.5, qs = -128 / 127 / 0 pattern.
        let mut blk = vec![0u8; 36];
        put_f16(&mut blk, 0, 0.5);
        put_f16(&mut blk, 2, 1000.0);
        blk[4] = (-128i8) as u8;
        blk[5] = 127;
        let out = dequant_block(GgmlType::Q8_1, &blk);
        assert_eq!(out[0], -64.0);
        assert_eq!(out[1], 63.5);
        assert!(out[2..].iter().all(|&v| v == 0.0));
        blk[4..36].fill(0xFF);
        let out = dequant_block(GgmlType::Q8_1, &blk);
        assert!(out.iter().all(|&v| v == -0.5));
        put_f16(&mut blk, 0, 0.0);
        let out = dequant_block(GgmlType::Q8_1, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // Q8_K: d f32, 256 i8 qs, extreme bsums ignored.
        let mut blk = vec![0u8; 292];
        blk[0..4].copy_from_slice(&0.25f32.to_le_bytes());
        for j in 0..256usize {
            blk[4 + j] = ((j as i32 % 256) - 128) as i8 as u8;
        }
        for i in 0..16usize {
            let b: i16 = if i % 2 == 0 { i16::MIN } else { i16::MAX };
            blk[260 + 2 * i..262 + 2 * i].copy_from_slice(&b.to_le_bytes());
        }
        let out = dequant_block(GgmlType::Q8_K, &blk);
        for j in 0..256usize {
            let q = ((j as i32 % 256) - 128) as f32;
            assert_eq!(out[j], q * 0.25, "Q8_K value {j}");
        }
        blk[0..4].fill(0);
        let out = dequant_block(GgmlType::Q8_K, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // Q2_0: d=2.0; byte 0xE4 packs codes 0,1,2,3 -> values -2,0,2,4.
        let mut blk = vec![0u8; 18];
        put_f16(&mut blk, 0, 2.0);
        blk[2..18].fill(0xE4);
        let out = dequant_block(GgmlType::Q2_0, &blk);
        for j in 0..64usize {
            assert_eq!(out[j], [-2.0, 0.0, 2.0, 4.0][j % 4], "Q2_0 value {j}");
        }
        blk[2..18].fill(0x00);
        let out = dequant_block(GgmlType::Q2_0, &blk);
        assert!(out.iter().all(|&v| v == -2.0));
        blk[2..18].fill(0xFF);
        let out = dequant_block(GgmlType::Q2_0, &blk);
        assert!(out.iter().all(|&v| v == 4.0));
        put_f16(&mut blk, 0, 0.0);
        let out = dequant_block(GgmlType::Q2_0, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // Q1_0: d=2.0; 0x00 -> -d, 0xFF -> +d, 0xAA -> alternating -d,+d.
        let mut blk = vec![0u8; 18];
        put_f16(&mut blk, 0, 2.0);
        blk[2..18].fill(0x00);
        let out = dequant_block(GgmlType::Q1_0, &blk);
        assert!(out.iter().all(|&v| v == -2.0));
        blk[2..18].fill(0xFF);
        let out = dequant_block(GgmlType::Q1_0, &blk);
        assert!(out.iter().all(|&v| v == 2.0));
        blk[2..18].fill(0xAA);
        let out = dequant_block(GgmlType::Q1_0, &blk);
        for (j, &v) in out.iter().enumerate() {
            assert_eq!(v, if j % 2 == 0 { -2.0 } else { 2.0 }, "Q1_0 value {j}");
        }
        put_f16(&mut blk, 0, 0.0);
        let out = dequant_block(GgmlType::Q1_0, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // IQ4_NL: d=1.0, low nibble j, high nibble 15-j -> exact table values.
        let mut blk = vec![0u8; 18];
        put_f16(&mut blk, 0, 1.0);
        for j in 0..16usize {
            blk[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let out = dequant_block(GgmlType::IQ4_NL, &blk);
        for j in 0..16usize {
            assert_eq!(out[j], IQ4NL[j], "IQ4_NL low {j}");
            assert_eq!(out[j + 16], IQ4NL[15 - j], "IQ4_NL high {j}");
        }
        blk[2..18].fill(0x00);
        let out = dequant_block(GgmlType::IQ4_NL, &blk);
        assert!(out.iter().all(|&v| v == -127.0));
        blk[2..18].fill(0xFF);
        let out = dequant_block(GgmlType::IQ4_NL, &blk);
        assert!(out.iter().all(|&v| v == 113.0));
        put_f16(&mut blk, 0, 0.0);
        let out = dequant_block(GgmlType::IQ4_NL, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // IQ3_XXS: d=1.0, qs=0 -> grid[0]=0x04040404 (bytes 4), aux=0 ->
        // db = 0.25, signs[0]=0 -> +1 -> all outputs 1.0. aux=0xF0000000 ->
        // scale code 15 -> db = 7.75 -> all outputs 31.0 (sign index 0).
        let mut blk = vec![0u8; 98];
        put_f16(&mut blk, 0, 1.0);
        let out = dequant_block(GgmlType::IQ3_XXS, &blk);
        assert_eq!(IQ3XXS_GRID[0], 0x0404_0404);
        assert!(out.iter().all(|&v| v == 1.0));
        for ib in 0..8usize {
            let off = 66 + 4 * ib;
            blk[off..off + 4].copy_from_slice(&0xF000_0000u32.to_le_bytes());
        }
        let out = dequant_block(GgmlType::IQ3_XXS, &blk);
        assert!(out.iter().all(|&v| v == 31.0));
        // aux=1 (sign table index 1 = 0x81 for l=0) flips values 0 and 7 of
        // each 32-value sub-block; scale stays 0 -> db = 0.25.
        for ib in 0..8usize {
            let off = 66 + 4 * ib;
            blk[off..off + 4].copy_from_slice(&1u32.to_le_bytes());
        }
        let out = dequant_block(GgmlType::IQ3_XXS, &blk);
        for base in 0..256usize {
            // aux = 1 selects sign index 1 (0x81) for l = 0 only; l = 1..3
            // select sign index 0 (all positive).
            let flip = base % 32 < 8 && (base % 8 == 0 || base % 8 == 7);
            let want = if flip { -1.0 } else { 1.0 };
            assert_eq!(out[base], want, "IQ3_XXS base {base}");
        }
        // grid[1] = 0x04040414 -> byte 0 is 20, others 4, with db=0.25.
        blk[2] = 1;
        blk[3] = 1;
        let out = dequant_block(GgmlType::IQ3_XXS, &blk);
        assert_eq!(IQ3XXS_GRID[1], 0x0404_0414);
        assert_eq!(out[0], -5.0); // grid1 byte 0 (20) * db 0.25 * sign bit 0 (-1)
        assert_eq!(out[4], 5.0); // grid2 byte 0 (20) * db 0.25 * sign bit 4 (+1)
        assert_eq!(out[1], 1.0); // grid1 byte 1 (4) * db 0.25
        assert_eq!(out[8], 1.0); // l = 1: grid[0], signs index 0 (all positive)
        put_f16(&mut blk, 0, 0.0);
        let out = dequant_block(GgmlType::IQ3_XXS, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // IQ3_S: d=1.0, qs/qh/signs/scales=0 -> grid[0]=0x01010101 -> all
        // outputs 1.0. scales=0xFF -> sc=15 -> db=31; signs=0xFF -> -31.
        let mut blk = vec![0u8; 110];
        put_f16(&mut blk, 0, 1.0);
        let out = dequant_block(GgmlType::IQ3_S, &blk);
        assert_eq!(IQ3S_GRID[0], 0x0101_0101);
        assert!(out.iter().all(|&v| v == 1.0));
        blk[106..110].fill(0xFF);
        let out = dequant_block(GgmlType::IQ3_S, &blk);
        assert!(out.iter().all(|&v| v == 31.0));
        blk[74..106].fill(0xFF);
        let out = dequant_block(GgmlType::IQ3_S, &blk);
        assert!(out.iter().all(|&v| v == -31.0));
        // Nibble split: scales[0]=0x0F -> g=0 sc=15 (db=31), g=1 sc=0.
        blk[74..106].fill(0);
        blk[106..110].fill(0);
        blk[106] = 0x0F;
        let out = dequant_block(GgmlType::IQ3_S, &blk);
        assert_eq!(out[0], 31.0);
        assert_eq!(out[32], 1.0);
        // qh bit 0 selects IQ3_S_GRID[256] for the first 4 values of group 0.
        blk[66] = 0x01;
        let out = dequant_block(GgmlType::IQ3_S, &blk);
        let g256 = (IQ3S_GRID[256] & 0xff) as f32;
        assert_eq!(out[0], 31.0 * g256);
        assert_eq!(out[1], 31.0 * (((IQ3S_GRID[256] >> 8) & 0xff) as f32));
        assert_eq!(out[4], 31.0); // idx2 still 0 -> grid[0] byte 0 = 1, db=31
        put_f16(&mut blk, 0, 0.0);
        let out = dequant_block(GgmlType::IQ3_S, &blk);
        assert!(out.iter().all(|&v| v == 0.0));

        // Negative f16/f32 d blocks decode with the sign applied to d/m
        // exactly as quant.rs.
        let mut blk = vec![0u8; 20];
        put_f16(&mut blk, 0, -0.5);
        put_f16(&mut blk, 2, 0.25);
        blk[4..20].fill(0xFF);
        let out = dequant_block(GgmlType::Q4_1, &blk);
        assert!(out.iter().all(|&v| v == -7.25), "{out:?}");
        let mut blk = vec![0u8; 24];
        put_f16(&mut blk, 0, -0.5);
        put_f16(&mut blk, 2, 0.25);
        blk[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        blk[8..24].fill(0xFF);
        let out = dequant_block(GgmlType::Q5_1, &blk);
        assert!(out.iter().all(|&v| v == -15.25));
        let mut blk = vec![0u8; 36];
        put_f16(&mut blk, 0, -0.5);
        put_f16(&mut blk, 2, 1000.0);
        blk[4..36].fill(0x01);
        let out = dequant_block(GgmlType::Q8_1, &blk);
        assert!(out.iter().all(|&v| v == -0.5));
        let mut blk = vec![0u8; 292];
        blk[0..4].copy_from_slice(&(-0.25f32).to_le_bytes());
        blk[4..260].fill(0x01);
        let out = dequant_block(GgmlType::Q8_K, &blk);
        assert!(out.iter().all(|&v| v == -0.25));
        let mut blk = vec![0u8; 18];
        put_f16(&mut blk, 0, -2.0);
        blk[2..18].fill(0xE4);
        let out = dequant_block(GgmlType::Q2_0, &blk);
        for j in 0..64usize {
            assert_eq!(out[j], [2.0, 0.0, -2.0, -4.0][j % 4], "Q2_0 neg value {j}");
        }
        let mut blk = vec![0u8; 18];
        put_f16(&mut blk, 0, -2.0);
        blk[2..18].fill(0xFF);
        let out = dequant_block(GgmlType::Q1_0, &blk);
        assert!(out.iter().all(|&v| v == -2.0));
        blk[2..18].fill(0x00);
        let out = dequant_block(GgmlType::Q1_0, &blk);
        assert!(out.iter().all(|&v| v == 2.0));
        let mut blk = vec![0u8; 18];
        put_f16(&mut blk, 0, -1.0);
        for j in 0..16usize {
            blk[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let out = dequant_block(GgmlType::IQ4_NL, &blk);
        for j in 0..16usize {
            assert_eq!(out[j], -IQ4NL[j], "IQ4_NL neg low {j}");
            assert_eq!(out[j + 16], -IQ4NL[15 - j], "IQ4_NL neg high {j}");
        }
        let mut blk = vec![0u8; 98];
        put_f16(&mut blk, 0, -1.0);
        let out = dequant_block(GgmlType::IQ3_XXS, &blk);
        assert!(out.iter().all(|&v| v == -1.0));
        let mut blk = vec![0u8; 110];
        put_f16(&mut blk, 0, -1.0);
        blk[106..110].fill(0xFF);
        let out = dequant_block(GgmlType::IQ3_S, &blk);
        assert!(out.iter().all(|&v| v == -31.0));

        // Deterministic IQ3 end-of-table probes from handcrafted_raw_block:
        // IQ3_XXS index 255 (table word 7967) and IQ3_S indices 511 (word
        // 8479) and 256.
        let blk = handcrafted_raw_block(GgmlType::IQ3_XXS, 0).unwrap();
        assert!(blk[2..66].iter().all(|&b| b == 0xFF));
        let out = dequant_block(GgmlType::IQ3_XXS, &blk);
        let aux = u32::from_le_bytes(blk[66..70].try_into().unwrap());
        let d = loki_gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        let signs = loki_gguf::quant_tables::KSIGNS_IQ2XS[(aux & 127) as usize];
        let sgn = if signs & 1 != 0 { -1.0 } else { 1.0 };
        assert_eq!(
            out[0],
            db * ((IQ3XXS_GRID[255] & 0xff) as f32) * sgn,
            "IQ3_XXS last grid entry"
        );
        let blk = handcrafted_raw_block(GgmlType::IQ3_S, 0).unwrap();
        assert!(blk[2..66].iter().all(|&b| b == 0xFF));
        assert!(blk[66..74].iter().all(|&b| b == 0xFF));
        let out = dequant_block(GgmlType::IQ3_S, &blk);
        let sgn = if blk[74] & 1 != 0 { -1.0 } else { 1.0 };
        let d = loki_gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let db = d * 31.0;
        assert_eq!(
            out[0],
            db * ((IQ3S_GRID[511] & 0xff) as f32) * sgn,
            "IQ3_S last grid entry"
        );
        let blk = handcrafted_raw_block(GgmlType::IQ3_S, 1).unwrap();
        assert!(blk[2..66].iter().all(|&b| b == 0x00));
        assert!(blk[66..74].iter().all(|&b| b == 0xFF));
        let out = dequant_block(GgmlType::IQ3_S, &blk);
        let sgn = if blk[74] & 1 != 0 { -1.0 } else { 1.0 };
        let d = loki_gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let db = d * 31.0;
        assert_eq!(
            out[0],
            db * ((IQ3S_GRID[256] & 0xff) as f32) * sgn,
            "IQ3_S index 256"
        );
    }

    fn dequant_block(ty: GgmlType, blk: &[u8]) -> Vec<f32> {
        let mut out = vec![f32::NAN; ty.block_size()];
        dequantize_block(ty, blk, &mut out).unwrap_or_else(|e| panic!("{ty:?}: {e}"));
        out
    }

    fn e8m0_scale(v: u8) -> f32 {
        let bits = if v < 2 {
            0x0020_0000u32 << v
        } else {
            ((v - 1) as u32) << 23
        };
        f32::from_bits(bits)
    }

    #[test]
    fn handcrafted_new_lowbit_blocks_dequantize_finite() {
        // CPU-only (no adapter): generated handcrafted blocks for all nine
        // low-bit types must decode through quant::dequantize_block, be
        // finite (including zero-d blocks), and include both zero and nonzero
        // outputs over the block index space.
        for ty in NEW_LOWBIT_TYPES {
            let mut saw_zero = false;
            let mut saw_nonzero = false;
            for idx in 0..18usize {
                let blk = handcrafted_raw_block(ty, idx)
                    .unwrap_or_else(|e| panic!("{ty:?} block {idx}: {e}"));
                assert_eq!(blk.len(), ty.type_size(), "{ty:?} block {idx} size");
                let out = dequant_block(ty, &blk);
                assert!(
                    out.iter().all(|v| v.is_finite()),
                    "{ty:?} block {idx} produced non-finite values: {:?}",
                    out.iter()
                        .filter(|v| !v.is_finite())
                        .take(4)
                        .collect::<Vec<_>>()
                );
                if out.iter().all(|&v| v == 0.0) {
                    saw_zero = true;
                }
                if out.iter().any(|&v| v != 0.0) {
                    saw_nonzero = true;
                }
            }
            assert!(saw_zero, "{ty:?}: no all-zero block in handcrafted set");
            assert!(saw_nonzero, "{ty:?}: no nonzero block in handcrafted set");
        }
    }

    #[test]
    fn handcrafted_mxfp4_covers_e8m0_edges_and_nibble_patterns() {
        // E8M0 edge bytes decode exactly (including 254/255 with value 1.0).
        for v in [0u8, 1, 2, 127, 128, 254, 255] {
            let mut blk = [0u8; 17];
            blk[0] = v;
            // Both nibbles = 1 -> KVALUES_FP4[1] == 1.0.
            blk[1..17].fill(0x11);
            let out = dequant_block(GgmlType::MXFP4, &blk);
            let want = e8m0_scale(v);
            assert!(want.is_finite(), "E8M0 {v} decode should be finite");
            for (i, &got) in out.iter().enumerate() {
                assert_eq!(got, want, "E8M0 {v} value {i}");
            }
        }
        // 255 with value 2 overflows f32 (scale 2^127 * 2), matching quant.rs.
        let mut blk = [0u8; 17];
        blk[0] = 255;
        blk[1..17].fill(0x22);
        let out = dequant_block(GgmlType::MXFP4, &blk);
        assert!(
            out.iter().all(|v| *v == f32::INFINITY),
            "255*2 should overflow"
        );

        // Handcrafted MXFP4 blocks cover all E8M0 edge bytes, all-zero and
        // all-0xFF nibble patterns; every generated block stays finite.
        let mut scales = Vec::new();
        let mut saw_zero_nibbles = false;
        let mut saw_ff_nibbles = false;
        for idx in 0..9usize {
            let blk = handcrafted_raw_block(GgmlType::MXFP4, idx).unwrap();
            assert_eq!(blk.len(), 17);
            scales.push(blk[0]);
            if blk[1..17].iter().all(|&b| b == 0x00) {
                saw_zero_nibbles = true;
            }
            if blk[1..17].iter().all(|&b| b == 0xFF) {
                saw_ff_nibbles = true;
            }
            let out = dequant_block(GgmlType::MXFP4, &blk);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "handcrafted MXFP4 block {idx} (scale {}) non-finite",
                blk[0]
            );
            // All-zero nibbles always dequantize to zero for any finite scale.
            if blk[1..17].iter().all(|&b| b == 0x00) {
                assert!(out.iter().all(|&v| v == 0.0), "block {idx}");
            }
        }
        for v in [0u8, 1, 2, 127, 128, 254, 255] {
            assert!(scales.contains(&v), "E8M0 byte {v} missing: {scales:?}");
        }
        assert!(saw_zero_nibbles, "no all-zero nibble pattern in MXFP4 set");
        assert!(saw_ff_nibbles, "no all-0xFF nibble pattern in MXFP4 set");
    }

    #[test]
    fn handcrafted_iq2_scale_nibbles_include_zero_and_extremes() {
        // IQ2_XXS scale codes live in the high nibble of each sub-block a1.
        let mut xxs_codes = Vec::new();
        for idx in 0..4usize {
            let blk = handcrafted_raw_block(GgmlType::IQ2_XXS, idx).unwrap();
            for ib in 0..8usize {
                xxs_codes.push(blk[2 + ib * 8 + 7] >> 4);
            }
            let out = dequant_block(GgmlType::IQ2_XXS, &blk);
            assert!(out.iter().all(|v| v.is_finite()));
        }
        // IQ2_XS/IQ2_S scale bytes hold two nibbles each.
        let mut xs_nibbles = Vec::new();
        let mut s_nibbles = Vec::new();
        for idx in 0..4usize {
            let blkx = handcrafted_raw_block(GgmlType::IQ2_XS, idx).unwrap();
            let blks = handcrafted_raw_block(GgmlType::IQ2_S, idx).unwrap();
            for &b in &blkx[66..74] {
                xs_nibbles.push(b & 0x0f);
                xs_nibbles.push(b >> 4);
            }
            for &b in &blks[74..82] {
                s_nibbles.push(b & 0x0f);
                s_nibbles.push(b >> 4);
            }
            assert!(dequant_block(GgmlType::IQ2_XS, &blkx)
                .iter()
                .all(|v| v.is_finite()));
            assert!(dequant_block(GgmlType::IQ2_S, &blks)
                .iter()
                .all(|v| v.is_finite()));
        }
        for (name, nibbles) in [
            ("IQ2_XXS", xxs_codes),
            ("IQ2_XS", xs_nibbles),
            ("IQ2_S", s_nibbles),
        ] {
            assert!(nibbles.contains(&0), "{name}: scale nibble 0 missing");
            assert!(nibbles.contains(&15), "{name}: scale nibble 15 missing");
            assert!(
                nibbles.iter().any(|&n| n >= 14) && nibbles.iter().any(|&n| n <= 1),
                "{name}: extreme scale nibbles missing: {nibbles:?}"
            );
        }
    }

    #[test]
    fn fast_iq_fixture_encoder_exercises_zero_and_extreme_scales() {
        let values = seeded_values(512, 0xABCD_EF01, 0.1);
        for ty in [
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
        ] {
            let data = fast_iq_fixture_encode(&values, ty).unwrap();
            assert_eq!(data.len(), 2 * ty.type_size());
            let mut nibbles = Vec::new();
            let mut max_abs = 0f32;
            for (bi, blk) in data.chunks_exact(ty.type_size()).enumerate() {
                let mut out = vec![f32::NAN; ty.block_size()];
                dequantize_block(ty, blk, &mut out).unwrap();
                assert!(out.iter().all(|v| v.is_finite()), "{ty:?} block {bi}");
                max_abs = out.iter().fold(max_abs, |m, v| m.max(v.abs()));
                match ty {
                    GgmlType::IQ2_XXS => {
                        for ib in 0..8usize {
                            nibbles.push(blk[2 + ib * 8 + 7] >> 4);
                        }
                    }
                    GgmlType::IQ2_XS => {
                        for &b in &blk[66..74] {
                            nibbles.push(b & 0x0f);
                            nibbles.push(b >> 4);
                        }
                    }
                    GgmlType::IQ2_S => {
                        for &b in &blk[74..82] {
                            nibbles.push(b & 0x0f);
                            nibbles.push(b >> 4);
                        }
                    }
                    GgmlType::IQ3_XXS => {
                        for ib in 0..8usize {
                            nibbles.push(blk[66 + ib * 4 + 3] >> 4);
                        }
                    }
                    GgmlType::IQ3_S => {
                        for &b in &blk[106..110] {
                            nibbles.push(b & 0x0f);
                            nibbles.push(b >> 4);
                        }
                    }
                    _ => {}
                }
            }
            if matches!(
                ty,
                GgmlType::IQ2_XXS
                    | GgmlType::IQ2_XS
                    | GgmlType::IQ2_S
                    | GgmlType::IQ3_XXS
                    | GgmlType::IQ3_S
            ) {
                assert!(nibbles.contains(&0), "{ty:?}: scale nibble 0 missing");
                assert!(nibbles.contains(&15), "{ty:?}: scale nibble 15 missing");
            }
            // Fast IQ3 fixture blocks stay bounded (grid values up to 62 for
            // IQ3_XXS / 15 for IQ3_S) so parity tests are well conditioned.
            if matches!(ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S) {
                assert!(max_abs > 0.0, "{ty:?}: all-zero fixture");
                assert!(max_abs <= 0.04, "{ty:?}: fixture magnitude {max_abs}");
            }
        }
    }
}
