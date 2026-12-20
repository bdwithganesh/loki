//! Synthetic MoE benchmark fixtures (Phase 2B).
//!
//! Builds tiny/medium/optional-large `qwen3moe` GGUFs with byte-tokenized ASCII
//! vocabularies, dense F16 attention/router matrices, and mixed raw experts
//! (Q4_K gate/up + Q6_K down). These fixtures are deterministic and exist only
//! for synthetic throughput/correctness measurements; they are not samples
//! from real MoE checkpoints.
//!
//! Available in unit tests (`cfg(test)`) and with the `fixtures` feature (used
//! by `examples/moe_cache_bench.rs`).

use std::path::Path;

use loki_gguf::builder::GgufBuilder;
use loki_gguf::{GgmlType, Value};

fn str_array(values: Vec<String>) -> Value {
    Value::Array {
        ty: 8,
        values: values.into_iter().map(Value::String).collect(),
    }
}

/// Deterministic well-conditioned pseudo-random f32 sequence in `[-scale, scale]`.
fn seeded_values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = ((v >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

/// Specification for a synthetic MoE GGUF benchmark fixture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticMoeSpec {
    pub name: String,
    pub arch: String,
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
    /// Raw gate/up expert GGML type (block-aligned with `n_embd`).
    pub gate_ty: GgmlType,
    /// Raw up expert GGML type (same type as gate for raw storage).
    pub up_ty: GgmlType,
    /// Raw down expert GGML type (block-aligned with `n_ff_expert`).
    pub down_ty: GgmlType,
    /// Dense attention/router/embedding GGML type (F16 in all presets).
    pub dense_ty: GgmlType,
    pub seed: u64,
}

impl SyntheticMoeSpec {
    /// `tiny`: 4 layers x 16 experts top-2, e=256/ffe=512, raw ~255 KB/slot,
    /// 64 keys (~15.6 MiB expert pool), fully resident eligible.
    pub fn tiny() -> Self {
        Self {
            name: "tiny".to_string(),
            arch: "qwen3moe".to_string(),
            n_layer: 4,
            n_expert: 16,
            n_expert_used: 2,
            n_embd: 256,
            n_ff_expert: 512,
            n_head: 4,
            n_head_kv: 4,
            key_len: 64,
            value_len: 64,
            rope_dim: 32,
            n_vocab: 256,
            context_length: 512,
            gate_ty: GgmlType::Q4_K,
            up_ty: GgmlType::Q4_K,
            down_ty: GgmlType::Q6_K,
            dense_ty: GgmlType::F16,
            seed: 0x5EED_2B01_0000_0001,
        }
    }

    /// `mid`: 8 layers x 32 experts top-4, e=1024/ffe=512, raw ~1.02 MB/slot,
    /// 256 keys (~249 MiB expert pool), partial-cache 50%/25% eligible.
    pub fn mid() -> Self {
        Self {
            name: "mid".to_string(),
            arch: "qwen3moe".to_string(),
            n_layer: 8,
            n_expert: 32,
            n_expert_used: 4,
            n_embd: 1024,
            n_ff_expert: 512,
            n_head: 16,
            n_head_kv: 8,
            key_len: 64,
            value_len: 64,
            rope_dim: 64,
            n_vocab: 256,
            context_length: 1024,
            gate_ty: GgmlType::Q4_K,
            up_ty: GgmlType::Q4_K,
            down_ty: GgmlType::Q6_K,
            dense_ty: GgmlType::F16,
            seed: 0x5EED_2B01_0000_0002,
        }
    }

    /// `large` (optional, ~1 GiB): 16 layers x 64 experts top-8,
    /// e=1024/ffe=512, 1024 keys.
    pub fn large() -> Self {
        Self {
            name: "large".to_string(),
            arch: "qwen3moe".to_string(),
            n_layer: 16,
            n_expert: 64,
            n_expert_used: 8,
            n_embd: 1024,
            n_ff_expert: 512,
            n_head: 16,
            n_head_kv: 8,
            key_len: 64,
            value_len: 64,
            rope_dim: 64,
            n_vocab: 256,
            context_length: 1024,
            gate_ty: GgmlType::Q4_K,
            up_ty: GgmlType::Q4_K,
            down_ty: GgmlType::Q6_K,
            dense_ty: GgmlType::F16,
            seed: 0x5EED_2B01_0000_0003,
        }
    }

    /// Look up a named preset (`tiny`, `mid`, `large`).
    pub fn from_preset(name: &str) -> Result<Self, String> {
        match name {
            "tiny" => Ok(Self::tiny()),
            "mid" => Ok(Self::mid()),
            "large" => Ok(Self::large()),
            other => Err(format!(
                "unknown synthetic MoE preset '{other}' (expected tiny, mid, large)"
            )),
        }
    }

    /// Expert key-space size (`n_layer * n_expert`).
    pub fn keys(&self) -> usize {
        self.n_layer.saturating_mul(self.n_expert)
    }

    /// Validate raw/dense block alignment and model geometry.
    pub fn validate(&self) -> Result<(), String> {
        if self.n_layer == 0 || self.n_expert == 0 || self.n_expert_used == 0 {
            return Err("synthetic MoE requires positive layer/expert/top-k counts".into());
        }
        if self.n_expert_used > self.n_expert {
            return Err(format!(
                "n_expert_used {} exceeds n_expert {}",
                self.n_expert_used, self.n_expert
            ));
        }
        if self.gate_ty != self.up_ty {
            return Err(format!(
                "raw MoE fixture requires gate/up same type, got {:?}/{:?}",
                self.gate_ty, self.up_ty
            ));
        }
        for (what, ty, width) in [
            ("n_embd (gate/up)", self.gate_ty, self.n_embd),
            ("n_embd (up)", self.up_ty, self.n_embd),
            ("n_ff_expert (down)", self.down_ty, self.n_ff_expert),
            ("n_embd (dense)", self.dense_ty, self.n_embd),
            ("n_ff_expert (dense)", self.dense_ty, self.n_ff_expert),
        ] {
            let bs = ty.block_size();
            if width == 0 || width % bs != 0 {
                return Err(format!(
                    "synthetic MoE {what} width {width} is not divisible by {ty:?} block size {bs}"
                ));
            }
        }
        if self.n_head == 0
            || self.n_head_kv == 0
            || self.key_len == 0
            || self.value_len == 0
            || self.n_head % self.n_head_kv != 0
        {
            return Err("invalid synthetic MoE attention head geometry".into());
        }
        if self.n_head * self.key_len != self.n_embd {
            return Err(format!(
                "n_head {} * key_len {} != n_embd {}",
                self.n_head, self.key_len, self.n_embd
            ));
        }
        if self.rope_dim == 0 || self.rope_dim % 2 != 0 || self.rope_dim > self.key_len {
            return Err(format!(
                "invalid rope_dim {} for key_len {}",
                self.rope_dim, self.key_len
            ));
        }
        if !(2..=256).contains(&self.n_vocab) {
            return Err(format!(
                "byte-vocab synthetic MoE requires 2 <= n_vocab <= 256, got {}",
                self.n_vocab
            ));
        }
        Ok(())
    }

    /// Raw expert slot size in bytes (gate+up Q4_K-style raw rows with word
    /// padding, down rows per `down_ty`).
    pub fn raw_slot_bytes(&self) -> Result<u64, String> {
        self.validate()?;
        let row_words = |width: usize, ty: GgmlType| -> u64 {
            let bytes = (width / ty.block_size()) as u64 * ty.type_size() as u64;
            bytes.div_ceil(4)
        };
        let gate_row_words = row_words(self.n_embd, self.gate_ty);
        let up_row_words = row_words(self.n_embd, self.up_ty);
        let down_row_words = row_words(self.n_ff_expert, self.down_ty);
        let gate_words = self.n_ff_expert as u64 * gate_row_words;
        let up_words = self.n_ff_expert as u64 * up_row_words;
        let down_words = self.n_embd as u64 * down_row_words;
        Ok((gate_words + up_words + down_words) * 4)
    }

    /// Total raw expert-pool bytes for a fully resident cache.
    pub fn raw_pool_bytes(&self) -> Result<u64, String> {
        Ok(self.raw_slot_bytes()? * self.keys() as u64)
    }

    /// Stable fingerprint of every field that affects fixture bytes/layout
    /// (schema version, geometry, quant/dense types, head layout, seed).
    fn spec_fingerprint(&self) -> u64 {
        let desc = format!(
            "v{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{:?}|{:?}|{:?}|{:?}|{}",
            SYNTHETIC_MOE_FIXTURE_VERSION,
            self.arch,
            self.name,
            self.n_layer,
            self.n_expert,
            self.n_expert_used,
            self.n_embd,
            self.n_ff_expert,
            self.n_head,
            self.n_head_kv,
            self.key_len,
            self.value_len,
            self.rope_dim,
            self.n_vocab,
            self.context_length,
            self.gate_ty,
            self.up_ty,
            self.down_ty,
            self.dense_ty,
            self.seed
        );
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in desc.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Deterministic cache filename for this preset/spec, including a schema
    /// version and fingerprint of all geometry/quant/dense/head fields so a
    /// stale cached fixture can never be silently reused for a changed spec.
    pub fn fixture_filename(&self) -> String {
        format!(
            "synth-moe-v{}-{}-{}L-{}E-{}-{}-{:016x}.gguf",
            SYNTHETIC_MOE_FIXTURE_VERSION,
            self.name,
            self.n_layer,
            self.n_expert,
            self.n_embd,
            self.n_ff_expert,
            self.spec_fingerprint()
        )
    }
}

/// Fixture schema/quantization version folded into cache filenames.
const SYNTHETIC_MOE_FIXTURE_VERSION: u32 = 2;

fn encode_tensor(
    b: &mut GgufBuilder,
    name: &str,
    dims: &[u64],
    ty: GgmlType,
    values: &[f32],
) -> Result<(), String> {
    let data = loki_gguf::quant_convert::encode_f32(values, ty)
        .map_err(|e| format!("synthetic MoE tensor '{name}': {e}"))?;
    b.add_tensor(name, dims, ty, data);
    Ok(())
}

/// Write a synthetic MoE fixture GGUF to `path` (atomically via a temp file).
///
/// Expert tensors are generated and quantized one expert at a time so the
/// builder never holds an f32 copy of an entire expert tensor; deterministic
/// seeds depend on the spec seed, layer, expert and gate/up/down kind.
pub fn write_synthetic_moe(path: &Path, spec: &SyntheticMoeSpec) -> Result<(), String> {
    spec.validate()?;
    let e = spec.n_embd;
    let ffe = spec.n_ff_expert;
    let ne = spec.n_expert;
    let arch = spec.arch.as_str();
    if arch != "qwen3moe" {
        return Err(format!(
            "synthetic MoE fixture currently supports arch qwen3moe, got '{arch}'"
        ));
    }
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String(arch.to_string()));
    b.add_metadata(
        "general.name",
        Value::String(format!("synthetic-moe-{}", spec.name)),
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

    // Byte-tokenized SentencePiece vocabulary: every printable ASCII byte
    // (including space) maps to one token; highest id is the space marker.
    let n_bytes = spec.n_vocab - 1;
    b.add_metadata("tokenizer.ggml.model", Value::String("llama".to_string()));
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

    let base_seed = spec.seed;
    let dense_ty = spec.dense_ty;
    let add_dense =
        |b: &mut GgufBuilder, name: &str, dims: &[u64], values: Vec<f32>| -> Result<(), String> {
            encode_tensor(b, name, dims, dense_ty, &values)
        };
    let add_vec = |b: &mut GgufBuilder, name: &str, values: &[f32]| -> Result<(), String> {
        b.add_f32_tensor(name, &[values.len() as u64], GgmlType::F32, values)
            .map(|_| ())
            .map_err(|e| format!("synthetic MoE tensor '{name}': {e}"))
    };
    let add_expert = |b: &mut GgufBuilder,
                      name: &str,
                      dims: &[u64],
                      ty: GgmlType,
                      per_expert: usize,
                      tensor_kind: u64|
     -> Result<(), String> {
        let mut data = Vec::new();
        for expert in 0..ne {
            let seed = base_seed
                ^ ((expert as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ (tensor_kind.wrapping_mul(0xD1B5_4A32_D192_ED03));
            let values = seeded_values(per_expert, seed, 0.10);
            let encoded = loki_gguf::quant_convert::encode_f32(&values, ty)
                .map_err(|e| format!("synthetic MoE tensor '{name}' expert {expert}: {e}"))?;
            data.extend_from_slice(&encoded);
        }
        b.add_tensor(name, dims, ty, data);
        Ok(())
    };

    add_dense(
        &mut b,
        "token_embd.weight",
        &[e as u64, spec.n_vocab as u64],
        seeded_values(e * spec.n_vocab, base_seed ^ 0x11, 0.15),
    )?;
    add_vec(&mut b, "output_norm.weight", &vec![1.0f32; e])?;
    add_dense(
        &mut b,
        "output.weight",
        &[e as u64, spec.n_vocab as u64],
        seeded_values(e * spec.n_vocab, base_seed ^ 0x22, 0.12),
    )?;

    let q_dim = spec.n_head * spec.key_len;
    let kv_dim = spec.n_head_kv * spec.key_len;
    let v_dim = spec.n_head_kv * spec.value_len;
    let o_dim = spec.n_head * spec.value_len;
    let exps = e * ffe;
    for l in 0..spec.n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        let lseed = base_seed ^ ((l as u64 + 1).wrapping_mul(0xA5A5_5A5A_1234_5678));
        add_vec(&mut b, &p("attn_norm.weight"), &vec![1.0f32; e])?;
        add_vec(&mut b, &p("ffn_norm.weight"), &vec![1.0f32; e])?;
        add_dense(
            &mut b,
            &p("attn_q.weight"),
            &[e as u64, q_dim as u64],
            seeded_values(e * q_dim, lseed ^ 0x31, 0.08),
        )?;
        add_dense(
            &mut b,
            &p("attn_k.weight"),
            &[e as u64, kv_dim as u64],
            seeded_values(e * kv_dim, lseed ^ 0x32, 0.08),
        )?;
        add_dense(
            &mut b,
            &p("attn_v.weight"),
            &[e as u64, v_dim as u64],
            seeded_values(e * v_dim, lseed ^ 0x33, 0.08),
        )?;
        add_dense(
            &mut b,
            &p("attn_output.weight"),
            &[o_dim as u64, e as u64],
            seeded_values(o_dim * e, lseed ^ 0x34, 0.08),
        )?;
        let qn: Vec<f32> = seeded_values(spec.key_len, lseed ^ 0x35, 0.05)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let kn: Vec<f32> = seeded_values(spec.key_len, lseed ^ 0x36, 0.05)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        add_vec(&mut b, &p("attn_q_norm.weight"), &qn)?;
        add_vec(&mut b, &p("attn_k_norm.weight"), &kn)?;
        add_dense(
            &mut b,
            &p("ffn_gate_inp.weight"),
            &[e as u64, ne as u64],
            seeded_values(e * ne, lseed ^ 0x40, 0.25),
        )?;
        add_expert(
            &mut b,
            &p("ffn_gate_exps.weight"),
            &[e as u64, ffe as u64, ne as u64],
            spec.gate_ty,
            exps,
            lseed ^ 0x51,
        )?;
        add_expert(
            &mut b,
            &p("ffn_up_exps.weight"),
            &[e as u64, ffe as u64, ne as u64],
            spec.up_ty,
            exps,
            lseed ^ 0x52,
        )?;
        add_expert(
            &mut b,
            &p("ffn_down_exps.weight"),
            &[ffe as u64, e as u64, ne as u64],
            spec.down_ty,
            exps,
            lseed ^ 0x53,
        )?;
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create fixture dir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    b.write(&tmp)
        .map_err(|e| format!("write synthetic MoE fixture {}: {e}", tmp.display()))?;
    if path.exists() {
        std::fs::remove_file(path)
            .map_err(|e| format!("replace synthetic MoE fixture {}: {e}", path.display()))?;
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        format!(
            "rename synthetic MoE fixture {} -> {}: {e}",
            tmp.display(),
            path.display()
        )
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use crate::moe_cache::{ExpertSlotLayout, ExpertStorageMode, RawExpertKind, RawQuantType};
    use loki_gguf::GgufFile;
    use loki_tokenizer::Tokenizer;

    #[test]
    fn synthetic_moe_presets_sizes_and_alignment() {
        for (spec, slot, keys, pool_mib) in [
            (SyntheticMoeSpec::tiny(), 254_976u64, 64usize, 15.6f64),
            (SyntheticMoeSpec::mid(), 1_019_904, 256, 249.0),
            (SyntheticMoeSpec::large(), 1_019_904, 1024, 996.0),
        ] {
            spec.validate().unwrap();
            assert_eq!(spec.raw_slot_bytes().unwrap(), slot, "{}", spec.name);
            assert_eq!(spec.keys(), keys, "{}", spec.name);
            let pool = spec.raw_pool_bytes().unwrap();
            assert_eq!(pool, slot * keys as u64);
            let mib = pool as f64 / (1024.0 * 1024.0);
            assert!(
                (mib - pool_mib).abs() < 0.2,
                "{}: pool {mib} MiB != expected ~{pool_mib}",
                spec.name
            );
            assert_eq!(spec.n_embd % 256, 0);
            assert_eq!(spec.n_ff_expert % 256, 0);
            assert_eq!(SyntheticMoeSpec::from_preset(&spec.name).unwrap(), spec);
        }
        assert!(SyntheticMoeSpec::from_preset("bogus").is_err());
        // Fixture cache filenames include a spec fingerprint: changing any
        // quant/dense/head/geometry field invalidates the cached filename.
        let base = SyntheticMoeSpec::tiny();
        let base_name = base.fixture_filename();
        assert!(
            base_name.starts_with("synth-moe-v2-tiny-4L-16E-256-512-"),
            "{base_name}"
        );
        let mut changed = base.clone();
        changed.down_ty = GgmlType::Q4_K;
        assert_ne!(base.fixture_filename(), changed.fixture_filename());
        let mut changed_dense = base.clone();
        changed_dense.dense_ty = GgmlType::F32;
        assert_ne!(base.fixture_filename(), changed_dense.fixture_filename());
        let mut changed_head = base.clone();
        changed_head.n_head = 8;
        changed_head.n_head_kv = 8;
        assert_ne!(base.fixture_filename(), changed_head.fixture_filename());
    }

    #[test]
    fn synthetic_moe_writes_loadable_qwen3moe_byte_fixture() {
        let spec = SyntheticMoeSpec {
            name: "smoke".to_string(),
            arch: "qwen3moe".to_string(),
            n_layer: 1,
            n_expert: 2,
            n_expert_used: 1,
            n_embd: 256,
            n_ff_expert: 256,
            n_head: 4,
            n_head_kv: 4,
            key_len: 64,
            value_len: 64,
            rope_dim: 32,
            n_vocab: 256,
            context_length: 64,
            gate_ty: GgmlType::Q4_K,
            up_ty: GgmlType::Q4_K,
            down_ty: GgmlType::Q6_K,
            dense_ty: GgmlType::F16,
            seed: 0x5EED_0001,
        };
        spec.validate().unwrap();
        let dir = std::env::temp_dir().join(format!(
            "loki-synth-moe-smoke-{}-{}",
            std::process::id(),
            spec.seed
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join(spec.fixture_filename());
        write_synthetic_moe(&path, &spec).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let cfg = ModelConfig::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.arch, "qwen3moe");
        assert_eq!(cfg.n_layer, spec.n_layer);
        assert_eq!(cfg.n_expert, spec.n_expert);
        assert_eq!(cfg.n_expert_used, spec.n_expert_used);
        assert_eq!(cfg.n_embd, spec.n_embd);
        assert_eq!(cfg.n_ff_expert, spec.n_ff_expert);
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        assert_eq!(tokenizer.vocab_size(), spec.n_vocab);
        let ids = tokenizer.encode_with_flags("Hello MoE!", true, false, false);
        assert_eq!(ids.len(), "Hello MoE!".len(), "byte tokenizer must be 1:1");
        let kind = RawExpertKind {
            gate_ty: RawQuantType::Q4_K,
            down_ty: RawQuantType::Q6_K,
        };
        let layout = ExpertSlotLayout::from_storage(&cfg, ExpertStorageMode::Raw(kind)).unwrap();
        assert_eq!(layout.slot_bytes, 2 * 256 * 36 * 4 + 256 * 53 * 4);
        assert_eq!(layout.slot_bytes, 128_000);
        let file_len = std::fs::metadata(&path).unwrap().len();
        assert!(file_len > layout.slot_bytes * spec.keys() as u64);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
