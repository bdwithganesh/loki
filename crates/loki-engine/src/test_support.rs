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
    /// independent of the raw expert kernels). K-quant 256-value blocks use
    /// the `e=256, ffe=256, n_expert=4` geometry; 32-value blocks use the
    /// standard `e=64, ffe=128, n_expert=8` small geometry.
    pub(crate) fn raw_moe(
        arch: &'static str,
        gate_ty: GgmlType,
        up_ty: GgmlType,
        down_ty: GgmlType,
    ) -> Self {
        let needs_k =
            gate_ty.block_size() == 256 || up_ty.block_size() == 256 || down_ty.block_size() == 256;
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
            gate_ty.block_size() == 256 || up_ty.block_size() == 256 || down_ty.block_size() == 256;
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
/// (`idx % 4 == 3`) has `d = 0` (all-zero dequantized values). Block scales
/// are deliberately small (e.g. Q6_K `d = 5e-5` with i8 sub-block scales
/// spanning `-128..127`) so extreme scale/quant patterns stay bounded while
/// still exercising sign extension and worst-case magnitudes. Callers vary
/// `block_idx` per layer/expert/tensor so edge patterns do not repeat in
/// lockstep.
fn handcrafted_raw_block(ty: GgmlType, block_idx: usize) -> Result<Vec<u8>, String> {
    let zero_d = block_idx % 4 == 3;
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
            if zero_d {
                blk.fill(0);
            } else {
                blk[0] = 0x74u8 + (block_idx % 3) as u8;
                let qs = [
                    0x10u8, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xA9, 0xBA, 0xCB, 0xDC,
                    0xED, 0xFE, 0x0F,
                ];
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
        }
        GgmlType::IQ2_XS => {
            put_f16(&mut blk, 0, if zero_d { 0.0 } else { 0.0003 });
            for (i, b) in blk[2..66].iter_mut().enumerate() {
                *b = ((i * 97 + block_idx * 43 + 23) & 0xff) as u8;
            }
            let sc = [0xF1u8, 0x7E, 0xA5, 0x3C, 0x9F, 0x42, 0xD8, 0x6B];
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
            let sc = [0x71u8, 0x9E, 0x3D, 0xF2, 0x84, 0x5A, 0xC6, 0x2B];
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

/// Fast deterministic valid-block fixture encoder for the grid-search IQ2
/// types (the production encoder is intentionally exhaustive and far too slow
/// for multi-million-value synthetic fixtures in debug builds). Uses the
/// supplied values only to seed a per-block hash; every emitted grid index,
/// sign-table index, E8M0/scale nibble and f16 scale is valid GGML, with
/// bounded magnitudes. CPU/GPU parity tests dequantize the same blocks.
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
        match ty {
            GgmlType::IQ2_XXS => {
                let d = 0.00015 + ((mix(&mut st) & 7) as f32) * 0.00005;
                blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                for ib in 0..8usize {
                    let lo = mix(&mut st) as u32;
                    let hi = mix(&mut st) as u32;
                    let a0 = lo;
                    let code = 1 + ((hi >> 28) & 7);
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
                for sc in &mut blk[66..74] {
                    let r = (mix(&mut st) >> 16) as u8;
                    let lo = 1 + (r & 7);
                    let hi = 1 + ((r >> 3) & 7);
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
                for sc in &mut blk[74..82] {
                    let r = (mix(&mut st) >> 16) as u8;
                    let lo = 1 + (r & 7);
                    let hi = 1 + ((r >> 3) & 7);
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
            &seeded_values(exps, lseed ^ 0x51, 0.10),
            expert_gate_ty,
            l,
            0,
        )?;
        add_expert_tensor(
            &mut b,
            &p("ffn_up_exps.weight"),
            &[e as u64, ffe as u64, ne as u64],
            &seeded_values(exps, lseed ^ 0x52, 0.10),
            expert_up_ty,
            l,
            1,
        )?;
        add_expert_tensor(
            &mut b,
            &p("ffn_down_exps.weight"),
            &[ffe as u64, e as u64, ne as u64],
            &seeded_values(exps, lseed ^ 0x53, 0.10),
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
