//! End-to-end parity between native GGUF fixtures and equivalent Hugging Face
//! SafeTensors directories synthesized through `loki-formats`.
//!
//! Every fixture is generated from one logical weight list and encoded both as
//! a GGUF (using loki-gguf's builder) and as a SafeTensors HF directory. The
//! engine loads each source through `Engine::load` and greedy generation,
//! chosen-token log probabilities, chat rendering, tokenization and model info
//! must match bit-for-bit.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use loki_engine::chat::{ChatMessage, ChatOptions};
use loki_engine::config::{
    Device, GpuLayers, GpuWeightFormat, KvCacheType, MoeExpertFormat, MoeFastPath,
};
use loki_engine::generate::{Engine, EngineOptions, GenerateRequest, LogprobsConfig};
use loki_engine::sampler::SamplingParams;
use loki_engine::speculative::SpeculativeMode;
use loki_engine::{EngineError, DEFAULT_DRAFT_MAX};
use loki_formats::{open_model, FormatError};
use loki_gguf::{GgmlType, GgufBuilder, GgufFile, Value};
use serde_json::{json, Value as Json};

const E: usize = 16;
const N_LAYER: usize = 2;
const N_HEAD: usize = 2;
const N_HEAD_KV: usize = 1;
const HEAD_DIM: usize = 8;
const FF: usize = 16;
const FFE: usize = 8;
const N_EXPERT: usize = 4;
const TOP_K: usize = 2;
const VOCAB: usize = 259; // 256 GPT-2 byte tokens + 3 specials
const EOS_ID: u32 = 256;
const BOS_SPECIAL_ID: u32 = 257;
const ASSISTANT_SPECIAL_ID: u32 = 258;
const CHAT_TEMPLATE: &str = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "loki-engine-formats-{}-{}-{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dtype {
    F32,
    Bf16,
}

impl Dtype {
    fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "F32",
            Dtype::Bf16 => "BF16",
        }
    }

    fn ggml(self) -> GgmlType {
        match self {
            Dtype::F32 => GgmlType::F32,
            Dtype::Bf16 => GgmlType::BF16,
        }
    }

    fn encode(self, vals: &[f32]) -> Vec<u8> {
        match self {
            Dtype::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Dtype::Bf16 => vals
                .iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
                .collect(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MoeKind {
    Qwen3Moe,
    Mixtral,
}

struct Fixture {
    arch: &'static str,
    model_type: &'static str,
    class: &'static str,
    pre: &'static str,
    pre_json: Json,
    dtype: Dtype,
    qkv_bias: bool,
    qk_norm: bool,
    moe: Option<MoeKind>,
    tie: bool,
}

fn qwen2_pre() -> Json {
    json!({
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {
                    "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                },
                "behavior": "isolated",
                "invert": false
            },
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]
    })
}

fn llama3_pre() -> Json {
    json!({
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {
                    "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                },
                "behavior": "isolated",
                "invert": false
            },
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]
    })
}

fn seeded(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i * 2654435761usize + seed * 40503 + 17) % 1009) as f32 / 1009.0;
            (x - 0.5) * 0.16
        })
        .collect()
}

fn norm_vals(n: usize, seed: usize) -> Vec<f32> {
    seeded(n, seed).into_iter().map(|v| 1.0 + v).collect()
}

fn gpt2_tokens() -> Vec<String> {
    let table = loki_tokenizer::gpt2_byte_to_unicode();
    table.iter().map(|c| c.to_string()).collect()
}

fn token_tables() -> (Vec<String>, Vec<u8>) {
    let mut tokens = gpt2_tokens();
    tokens.push("</s>".to_string());
    tokens.push("<|im_start|>".to_string());
    tokens.push("<|im_end|>".to_string());
    assert_eq!(tokens.len(), VOCAB);
    let mut types = vec![1u8; VOCAB];
    for t in &mut types[256..] {
        *t = 3;
    }
    (tokens, types)
}

#[derive(Clone)]
struct HfTensor {
    name: String,
    shape: Vec<u64>,
    data: Vec<u8>,
}

struct GgufTensor {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
}

struct PairBuilder {
    dtype: Dtype,
    hf: Vec<HfTensor>,
    gguf: Vec<GgufTensor>,
    seed: usize,
}

impl PairBuilder {
    fn new(dtype: Dtype) -> Self {
        Self {
            dtype,
            hf: Vec::new(),
            gguf: Vec::new(),
            seed: 1,
        }
    }

    fn next_seed(&mut self) -> usize {
        self.seed += 1;
        self.seed
    }

    fn matrix(&mut self, hf_name: &str, gguf_name: &str, hf_shape: [u64; 2], values: &[f32]) {
        assert_eq!(values.len() as u64, hf_shape[0] * hf_shape[1], "{hf_name}");
        let data = self.dtype.encode(values);
        self.hf.push(HfTensor {
            name: hf_name.to_string(),
            shape: hf_shape.to_vec(),
            data: data.clone(),
        });
        self.gguf.push(GgufTensor {
            name: gguf_name.to_string(),
            dims: vec![hf_shape[1], hf_shape[0]],
            ty: self.dtype.ggml(),
            data,
        });
    }

    fn vector(&mut self, hf_name: &str, gguf_name: &str, values: &[f32]) {
        let data = self.dtype.encode(values);
        self.hf.push(HfTensor {
            name: hf_name.to_string(),
            shape: vec![values.len() as u64],
            data: data.clone(),
        });
        self.gguf.push(GgufTensor {
            name: gguf_name.to_string(),
            dims: vec![values.len() as u64],
            ty: self.dtype.ggml(),
            data,
        });
    }

    /// Add `N_EXPERT` per-expert HF tensors laid out contiguously and the one
    /// stacked GGUF tensor `[in, out, E]` (or `[in, out]` per expert).
    fn experts(
        &mut self,
        hf_prefix: &str,
        proj: &str,
        gguf_name: &str,
        hf_shape: [u64; 2],
        gguf_dims: [u64; 3],
        per_expert_vals: Vec<Vec<f32>>,
    ) {
        assert_eq!(per_expert_vals.len(), N_EXPERT);
        let mut stacked = Vec::new();
        for (e, vals) in per_expert_vals.into_iter().enumerate() {
            assert_eq!(vals.len() as u64, hf_shape[0] * hf_shape[1]);
            let data = self.dtype.encode(&vals);
            self.hf.push(HfTensor {
                name: format!("{hf_prefix}.{e}.{proj}.weight"),
                shape: hf_shape.to_vec(),
                data: data.clone(),
            });
            stacked.extend_from_slice(&data);
        }
        self.gguf.push(GgufTensor {
            name: gguf_name.to_string(),
            dims: gguf_dims.to_vec(),
            ty: self.dtype.ggml(),
            data: stacked,
        });
    }
}

fn build_models(f: &Fixture, tag: &str) -> (PathBuf, PathBuf, Vec<HfTensor>) {
    let root = temp_dir(tag);
    let gguf_path = root.join("model.gguf");
    let hf_dir = root.join("hf");
    fs::create_dir_all(&hf_dir).unwrap();

    let mut pb = PairBuilder::new(f.dtype);
    // Embeddings and output head.
    let s = pb.next_seed();
    pb.matrix(
        "model.embed_tokens.weight",
        "token_embd.weight",
        [VOCAB as u64, E as u64],
        &seeded(E * VOCAB, s),
    );
    let s = pb.next_seed();
    pb.vector("model.norm.weight", "output_norm.weight", &norm_vals(E, s));
    if !f.tie {
        let s = pb.next_seed();
        pb.matrix(
            "lm_head.weight",
            "output.weight",
            [VOCAB as u64, E as u64],
            &seeded(E * VOCAB, s),
        );
    }

    let qd = (N_HEAD * HEAD_DIM) as u64;
    let kvd = (N_HEAD_KV * HEAD_DIM) as u64;
    let e64 = E as u64;
    for l in 0..N_LAYER {
        let hf = |s: &str| format!("model.layers.{l}.{s}");
        let gg = |s: &str| format!("blk.{l}.{s}");
        let s = pb.next_seed();
        pb.vector(
            &hf("input_layernorm.weight"),
            &gg("attn_norm.weight"),
            &norm_vals(E, s),
        );
        let s = pb.next_seed();
        pb.vector(
            &hf("post_attention_layernorm.weight"),
            &gg("ffn_norm.weight"),
            &norm_vals(E, s),
        );
        let s = pb.next_seed();
        pb.matrix(
            &hf("self_attn.q_proj.weight"),
            &gg("attn_q.weight"),
            [qd, e64],
            &seeded(qd as usize * E, s),
        );
        let s = pb.next_seed();
        pb.matrix(
            &hf("self_attn.k_proj.weight"),
            &gg("attn_k.weight"),
            [kvd, e64],
            &seeded(kvd as usize * E, s),
        );
        let s = pb.next_seed();
        pb.matrix(
            &hf("self_attn.v_proj.weight"),
            &gg("attn_v.weight"),
            [kvd, e64],
            &seeded(kvd as usize * E, s),
        );
        let s = pb.next_seed();
        pb.matrix(
            &hf("self_attn.o_proj.weight"),
            &gg("attn_output.weight"),
            [e64, qd],
            &seeded(E * qd as usize, s),
        );
        if f.qkv_bias {
            let s = pb.next_seed();
            pb.vector(
                &hf("self_attn.q_proj.bias"),
                &gg("attn_q.bias"),
                &seeded(qd as usize, s),
            );
            let s = pb.next_seed();
            pb.vector(
                &hf("self_attn.k_proj.bias"),
                &gg("attn_k.bias"),
                &seeded(kvd as usize, s),
            );
            let s = pb.next_seed();
            pb.vector(
                &hf("self_attn.v_proj.bias"),
                &gg("attn_v.bias"),
                &seeded(kvd as usize, s),
            );
        }
        if f.qk_norm {
            let s = pb.next_seed();
            pb.vector(
                &hf("self_attn.q_norm.weight"),
                &gg("attn_q_norm.weight"),
                &norm_vals(HEAD_DIM, s),
            );
            let s = pb.next_seed();
            pb.vector(
                &hf("self_attn.k_norm.weight"),
                &gg("attn_k_norm.weight"),
                &norm_vals(HEAD_DIM, s),
            );
        }
        match f.moe {
            None => {
                let s = pb.next_seed();
                pb.matrix(
                    &hf("mlp.gate_proj.weight"),
                    &gg("ffn_gate.weight"),
                    [FF as u64, e64],
                    &seeded(FF * E, s),
                );
                let s = pb.next_seed();
                pb.matrix(
                    &hf("mlp.up_proj.weight"),
                    &gg("ffn_up.weight"),
                    [FF as u64, e64],
                    &seeded(FF * E, s),
                );
                let s = pb.next_seed();
                pb.matrix(
                    &hf("mlp.down_proj.weight"),
                    &gg("ffn_down.weight"),
                    [e64, FF as u64],
                    &seeded(E * FF, s),
                );
            }
            Some(MoeKind::Qwen3Moe) => {
                let s = pb.next_seed();
                pb.matrix(
                    &hf("mlp.gate.weight"),
                    &gg("ffn_gate_inp.weight"),
                    [N_EXPERT as u64, e64],
                    &seeded(N_EXPERT * E, s),
                );
                let hf_prefix = hf("mlp.experts");
                let expert_vals = |pb: &mut PairBuilder, n: usize| -> Vec<Vec<f32>> {
                    (0..N_EXPERT)
                        .map(|_| {
                            let s = pb.next_seed();
                            seeded(n, s)
                        })
                        .collect()
                };
                let gate = expert_vals(&mut pb, FFE * E);
                pb.experts(
                    &hf_prefix,
                    "gate_proj",
                    &gg("ffn_gate_exps.weight"),
                    [FFE as u64, e64],
                    [e64, FFE as u64, N_EXPERT as u64],
                    gate,
                );
                let up = expert_vals(&mut pb, FFE * E);
                pb.experts(
                    &hf_prefix,
                    "up_proj",
                    &gg("ffn_up_exps.weight"),
                    [FFE as u64, e64],
                    [e64, FFE as u64, N_EXPERT as u64],
                    up,
                );
                let down = expert_vals(&mut pb, E * FFE);
                pb.experts(
                    &hf_prefix,
                    "down_proj",
                    &gg("ffn_down_exps.weight"),
                    [e64, FFE as u64],
                    [FFE as u64, e64, N_EXPERT as u64],
                    down,
                );
            }
            Some(MoeKind::Mixtral) => {
                let s = pb.next_seed();
                pb.matrix(
                    &hf("block_sparse_moe.gate.weight"),
                    &gg("ffn_gate_inp.weight"),
                    [N_EXPERT as u64, e64],
                    &seeded(N_EXPERT * E, s),
                );
                let hf_prefix = hf("block_sparse_moe.experts");
                let expert_vals = |pb: &mut PairBuilder, n: usize| -> Vec<Vec<f32>> {
                    (0..N_EXPERT)
                        .map(|_| {
                            let s = pb.next_seed();
                            seeded(n, s)
                        })
                        .collect()
                };
                let w1 = expert_vals(&mut pb, FFE * E);
                pb.experts(
                    &hf_prefix,
                    "w1",
                    &gg("ffn_gate_exps.weight"),
                    [FFE as u64, e64],
                    [e64, FFE as u64, N_EXPERT as u64],
                    w1,
                );
                let w3 = expert_vals(&mut pb, FFE * E);
                pb.experts(
                    &hf_prefix,
                    "w3",
                    &gg("ffn_up_exps.weight"),
                    [FFE as u64, e64],
                    [e64, FFE as u64, N_EXPERT as u64],
                    w3,
                );
                let w2 = expert_vals(&mut pb, E * FFE);
                pb.experts(
                    &hf_prefix,
                    "w2",
                    &gg("ffn_down_exps.weight"),
                    [e64, FFE as u64],
                    [FFE as u64, e64, N_EXPERT as u64],
                    w2,
                );
            }
        }
    }

    // --- GGUF fixture ---
    let (tokens, token_types) = token_tables();
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String(f.arch.into()));
    b.add_metadata("general.name", Value::String("tiny-parity".into()));
    b.add_metadata(format!("{}.embedding_length", f.arch), Value::U32(E as u32));
    b.add_metadata(
        format!("{}.block_count", f.arch),
        Value::U32(N_LAYER as u32),
    );
    b.add_metadata(
        format!("{}.feed_forward_length", f.arch),
        Value::U32(if f.moe.is_some() {
            FFE as u32
        } else {
            FF as u32
        }),
    );
    b.add_metadata(
        format!("{}.attention.head_count", f.arch),
        Value::U32(N_HEAD as u32),
    );
    b.add_metadata(
        format!("{}.attention.head_count_kv", f.arch),
        Value::U32(N_HEAD_KV as u32),
    );
    b.add_metadata(
        format!("{}.attention.key_length", f.arch),
        Value::U32(HEAD_DIM as u32),
    );
    b.add_metadata(
        format!("{}.attention.value_length", f.arch),
        Value::U32(HEAD_DIM as u32),
    );
    b.add_metadata(
        format!("{}.attention.layer_norm_rms_epsilon", f.arch),
        Value::F32(1e-5),
    );
    b.add_metadata(format!("{}.context_length", f.arch), Value::U32(64));
    b.add_metadata(format!("{}.rope.freq_base", f.arch), Value::F32(10000.0));
    b.add_metadata(
        format!("{}.rope.dimension_count", f.arch),
        Value::U32(HEAD_DIM as u32),
    );
    if f.moe.is_some() {
        b.add_metadata(
            format!("{}.expert_count", f.arch),
            Value::U32(N_EXPERT as u32),
        );
        b.add_metadata(
            format!("{}.expert_used_count", f.arch),
            Value::U32(TOP_K as u32),
        );
        b.add_metadata(
            format!("{}.expert_feed_forward_length", f.arch),
            Value::U32(FFE as u32),
        );
    }
    b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
    b.add_metadata("tokenizer.ggml.pre", Value::String(f.pre.into()));
    b.add_metadata(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: tokens.into_iter().map(Value::String).collect(),
        },
    );
    b.add_metadata(
        "tokenizer.ggml.token_type",
        Value::Array {
            ty: 5,
            values: token_types
                .into_iter()
                .map(|t| Value::I32(t as i32))
                .collect(),
        },
    );
    b.add_metadata(
        "tokenizer.ggml.merges",
        Value::Array {
            ty: 8,
            values: Vec::new(),
        },
    );
    b.add_metadata("tokenizer.ggml.eos_token_id", Value::U32(EOS_ID));
    b.add_metadata("tokenizer.ggml.add_bos_token", Value::Bool(false));
    b.add_metadata("tokenizer.ggml.add_eos_token", Value::Bool(false));
    b.add_metadata("tokenizer.ggml.add_space_prefix", Value::Bool(false));
    b.add_metadata(
        "tokenizer.chat_template",
        Value::String(CHAT_TEMPLATE.into()),
    );
    // GGUF files of the Llama family order the Q/K rows (and biases) of a head
    // in adjacent rotation pairs, the checkpoint in split halves.
    if matches!(f.arch, "llama" | "mistral" | "mixtral") {
        for t in &mut pb.gguf {
            if t.name.contains("attn_q.") || t.name.contains("attn_k.") {
                let rows = *t.dims.last().unwrap() as usize;
                let row = t.data.len() / rows;
                let source = t.data.clone();
                for (r, dst) in t.data.chunks_exact_mut(row).enumerate() {
                    let (head, i) = (r / HEAD_DIM, r % HEAD_DIM);
                    let from = head * HEAD_DIM + i / 2 + (i % 2) * HEAD_DIM / 2;
                    dst.copy_from_slice(&source[from * row..(from + 1) * row]);
                }
            }
        }
    }
    for t in &pb.gguf {
        b.add_tensor(&t.name, &t.dims, t.ty, t.data.clone());
    }
    fs::write(&gguf_path, b.build().unwrap()).unwrap();

    // --- HF directory fixture ---
    let mut cfg = json!({
        "model_type": f.model_type,
        "architectures": [f.class],
        "_name_or_path": "tiny-parity",
        "hidden_size": E,
        "num_hidden_layers": N_LAYER,
        "num_attention_heads": N_HEAD,
        "num_key_value_heads": N_HEAD_KV,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": f.tie,
        "bos_token_id": null,
        "eos_token_id": EOS_ID,
        "pad_token_id": null,
    });
    match f.moe {
        None => cfg["intermediate_size"] = json!(FF),
        Some(MoeKind::Qwen3Moe) => {
            cfg["intermediate_size"] = json!(FF);
            cfg["moe_intermediate_size"] = json!(FFE);
            cfg["num_experts"] = json!(N_EXPERT);
            cfg["num_experts_per_tok"] = json!(TOP_K);
            cfg["norm_topk_prob"] = json!(true);
        }
        Some(MoeKind::Mixtral) => {
            cfg["intermediate_size"] = json!(FFE);
            cfg["num_local_experts"] = json!(N_EXPERT);
            cfg["num_experts_per_tok"] = json!(TOP_K);
        }
    }
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    // tokenizer.json
    let mut vocab = serde_json::Map::new();
    for (i, tok) in gpt2_tokens().iter().enumerate() {
        vocab.insert(tok.clone(), json!(i));
    }
    for (id, tok) in [
        (EOS_ID, "</s>"),
        (BOS_SPECIAL_ID, "<|im_start|>"),
        (ASSISTANT_SPECIAL_ID, "<|im_end|>"),
    ] {
        vocab.insert(tok.to_string(), json!(id));
    }
    let added: Vec<Json> = [
        (EOS_ID, "</s>"),
        (BOS_SPECIAL_ID, "<|im_start|>"),
        (ASSISTANT_SPECIAL_ID, "<|im_end|>"),
    ]
    .iter()
    .map(|(id, content)| {
        json!({
            "id": id,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true,
        })
    })
    .collect();
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": f.pre_json,
        "post_processor": null,
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": Json::Object(vocab),
            "merges": [],
        }
    });
    fs::write(
        hf_dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();
    let tok_cfg = json!({
        "bos_token": null,
        "eos_token": "</s>",
        "pad_token": null,
        "unk_token": null,
        "add_bos_token": false,
        "add_eos_token": false,
        "chat_template": CHAT_TEMPLATE,
    });
    fs::write(
        hf_dir.join("tokenizer_config.json"),
        serde_json::to_vec(&tok_cfg).unwrap(),
    )
    .unwrap();
    write_safetensors_file(&hf_dir.join("model.safetensors"), &pb.hf, f.dtype);

    (gguf_path, hf_dir, pb.hf)
}

fn write_safetensors_file(path: &Path, tensors: &[HfTensor], dtype: Dtype) {
    let mut data = Vec::new();
    let mut header = serde_json::Map::new();
    for t in tensors {
        let begin = data.len() as u64;
        data.extend_from_slice(&t.data);
        let end = data.len() as u64;
        header.insert(
            t.name.clone(),
            json!({"dtype": dtype.name(), "shape": t.shape, "data_offsets": [begin, end]}),
        );
    }
    let json = serde_json::to_string(&Json::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + json.len() + data.len());
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(&data);
    fs::write(path, out).unwrap();
}

fn engine_options(max_materialize_bytes: Option<u64>) -> EngineOptions {
    EngineOptions {
        context_size: Some(64),
        device: Device::Cpu,
        max_slots: 1,
        prompt_cache: false,
        gpu_weights: GpuWeightFormat::F16,
        gpu_layers: GpuLayers::Fixed(0),
        kv_type: KvCacheType::F16,
        vram_budget_mib: None,
        speculative: SpeculativeMode::Off,
        draft_model: None,
        mmproj: None,
        image_max_pixels: None,
        draft_max: DEFAULT_DRAFT_MAX,
        prompt_cache_dir: None,
        parking_mib: None,
        disk_cache: None,
        kv_page_dir: None,
        kv_pool_mib: None,
        kv_page_kib: None,
        moe_expert_cache_mib: None,
        host_expert_cache_mib: None,
        mimo2_prefill_chunk: None,
        moe_expert_format: MoeExpertFormat::Auto,
        moe_fast_path: MoeFastPath::Off,
        max_materialize_bytes,
        offload_mode: loki_engine::OffloadMode::Auto,
        ram_budget_mib: None,
        moe_host_cache_mib: None,
        moe_expert_dir: None,
        prefetch_slots: 0,
        low_memory: false,
    }
}

fn assert_info_parity(gg: &Engine, hf: &Engine, f: &Fixture) {
    let a = gg.info();
    let b = hf.info();
    assert_eq!(a.format, "gguf");
    assert_eq!(b.format, "hf-dir");
    assert_eq!(a.architecture, f.arch);
    assert_eq!(b.architecture, f.arch);
    assert_eq!(a.name, "tiny-parity");
    assert_eq!(b.name, "tiny-parity");
    assert_eq!(a.n_params, b.n_params);
    assert_eq!(a.n_vocab, VOCAB);
    assert_eq!(b.n_vocab, VOCAB);
    assert_eq!(a.n_embd, b.n_embd);
    assert_eq!(a.n_layer, b.n_layer);
    assert_eq!(a.n_head, b.n_head);
    assert_eq!(a.n_head_kv, b.n_head_kv);
    assert_eq!(a.key_length, b.key_length);
    assert_eq!(a.value_length, b.value_length);
    assert_eq!(a.n_ff, b.n_ff);
    assert_eq!(a.n_expert, b.n_expert);
    assert_eq!(a.n_expert_used, b.n_expert_used);
    assert_eq!(a.is_moe, b.is_moe);
    assert_eq!(a.context_length, b.context_length);
    assert_eq!(a.context_capacity, b.context_capacity);
    assert_eq!(a.rope_freq_base.to_bits(), b.rope_freq_base.to_bits());
    assert_eq!(a.rope_dim, b.rope_dim);
    assert_eq!(a.rope_scaling, b.rope_scaling);
    assert_eq!(a.rms_eps.to_bits(), b.rms_eps.to_bits());
    assert_eq!(a.file_type, b.file_type);
    assert_eq!(a.quantization, b.quantization);
    assert_eq!(a.tensor_bytes, b.tensor_bytes);
    assert_eq!(a.kv_cache_bytes, b.kv_cache_bytes);
    assert_eq!(a.tokenizer_kind, "gpt2");
    assert_eq!(b.tokenizer_kind, "gpt2");
    assert_eq!(a.tokenizer_pre, f.pre);
    assert_eq!(b.tokenizer_pre, f.pre);
    assert!(a.chat_template);
    assert!(b.chat_template);
    assert_eq!(a.backend, b.backend);
    assert_eq!(a.backend, "cpu");
    assert_eq!(a.max_slots, b.max_slots);
    assert_eq!(a.kv_type, b.kv_type);
    assert_eq!(a.speculative, b.speculative);
    assert_eq!(a.draft_model, b.draft_model);
    assert_eq!(a.draft_max, b.draft_max);
    assert!(a.qwen4exp.is_none() && b.qwen4exp.is_none());
    assert!(a.warnings.is_empty(), "{:?}", a.warnings);
    if f.tie {
        assert!(
            b.warnings.iter().any(|w| w.contains("tie_word_embeddings")),
            "{:?}",
            b.warnings
        );
        assert!(
            b.warnings.iter().any(|w| w.contains("lm_head.weight")),
            "{:?}",
            b.warnings
        );
    } else {
        assert!(b.warnings.is_empty(), "{:?}", b.warnings);
    }
}

fn chat_request(prompt: String, ids: Vec<u32>) -> GenerateRequest {
    GenerateRequest {
        beginnings: Vec::new(),
        prompt,
        prompt_tokens: Some(ids),
        params: SamplingParams {
            max_tokens: 6,
            temperature: 0.0,
            ignore_eos: true,
            ..SamplingParams::default()
        },
        parse_reasoning: false,
        starts_in_reasoning: false,
        json_constraint: None,
        logit_bias: Vec::new(),
        logprobs: Some(LogprobsConfig { top: 2 }),
    }
}

fn assert_generation_parity(gg: &Engine, hf: &Engine) {
    let messages = [ChatMessage::new("user", "hello world")];
    let opts = ChatOptions {
        add_generation_prompt: true,
        ..ChatOptions::default()
    };
    let rendered_gg = gg.render_chat(&messages, &opts).unwrap();
    let rendered_hf = hf.render_chat(&messages, &opts).unwrap();
    assert_eq!(rendered_gg, rendered_hf);
    assert!(rendered_gg.contains("<|im_start|>user\nhello world<|im_end|>"));
    assert!(rendered_gg.ends_with("<|im_start|>assistant\n"));

    let ids_gg = gg.tokenizer().encode_raw(&rendered_gg);
    let ids_hf = hf.tokenizer().encode_raw(&rendered_hf);
    assert_eq!(ids_gg, ids_hf);
    assert!(ids_gg.len() > 8);
    // Raw text tokenization also matches.
    assert_eq!(
        gg.tokenizer().encode_ordinary("The quick brown fox 123!"),
        hf.tokenizer().encode_ordinary("The quick brown fox 123!")
    );

    let out_gg = gg
        .generate(
            &chat_request(rendered_gg.clone(), ids_gg.clone()),
            None,
            |_| {},
        )
        .unwrap();
    let out_hf = hf
        .generate(&chat_request(rendered_hf, ids_hf), None, |_| {})
        .unwrap();
    assert_eq!(out_gg.tokens.len(), 6);
    assert_eq!(out_gg.tokens, out_hf.tokens, "greedy token ids must match");
    assert_eq!(out_gg.content, out_hf.content, "decoded content must match");
    assert_eq!(out_gg.finish_reason.as_str(), out_hf.finish_reason.as_str());
    assert_eq!(
        out_gg.stats.completion_tokens,
        out_hf.stats.completion_tokens
    );
    assert_eq!(out_gg.stats.prompt_tokens, out_hf.stats.prompt_tokens);
    assert_eq!(
        out_gg.token_logprobs.len(),
        out_hf.token_logprobs.len(),
        "logprob entry count"
    );
    assert_eq!(out_gg.token_logprobs.len(), 6);
    for (i, (a, b)) in out_gg
        .token_logprobs
        .iter()
        .zip(&out_hf.token_logprobs)
        .enumerate()
    {
        assert_eq!(a.token_id, b.token_id, "logprob token {i}");
        assert_eq!(
            a.logprob.to_bits(),
            b.logprob.to_bits(),
            "chosen logprob bits at token {i}: {} vs {}",
            a.logprob,
            b.logprob
        );
        assert_eq!(a.top.len(), b.top.len(), "top list len at token {i}");
        for (ta, tb) in a.top.iter().zip(&b.top) {
            assert_eq!(ta.token_id, tb.token_id, "top token id at {i}");
            assert_eq!(
                ta.logprob.to_bits(),
                tb.logprob.to_bits(),
                "top logprob bits at {i}"
            );
        }
    }
}

fn run_parity(f: &Fixture, tag: &str) -> (Engine, Engine, PathBuf, PathBuf, Vec<HfTensor>) {
    let (gguf_path, hf_dir, hf_tensors) = build_models(f, tag);
    let gg = Engine::load(&gguf_path, engine_options(None)).unwrap();
    let hf = Engine::load(&hf_dir, engine_options(None)).unwrap();
    assert_info_parity(&gg, &hf, f);
    assert_generation_parity(&gg, &hf);
    (gg, hf, gguf_path, hf_dir, hf_tensors)
}

fn cleanup(gguf_path: &Path, hf_dir: &Path) {
    if let Some(root) = gguf_path.parent() {
        let _ = fs::remove_dir_all(root);
    }
    let _ = hf_dir;
}

#[test]
fn parity_qwen2_f32_with_biases() {
    let f = Fixture {
        arch: "qwen2",
        model_type: "qwen2",
        class: "Qwen2ForCausalLM",
        pre: "qwen2",
        pre_json: qwen2_pre(),
        dtype: Dtype::F32,
        qkv_bias: true,
        qk_norm: false,
        moe: None,
        tie: false,
    };
    let (_gg, _hf, gguf_path, hf_dir, _) = run_parity(&f, "qwen2-f32");
    cleanup(&gguf_path, &hf_dir);
}

#[test]
fn mimo2_only_host_cache_and_prefill_chunk_options_are_rejected_for_other_architectures() {
    let f = Fixture {
        arch: "qwen2",
        model_type: "qwen2",
        class: "Qwen2ForCausalLM",
        pre: "qwen2",
        pre_json: qwen2_pre(),
        dtype: Dtype::F32,
        qkv_bias: true,
        qk_norm: false,
        moe: None,
        tie: false,
    };
    let (gguf_path, hf_dir, _) = build_models(&f, "mimo2-options-other-arch");
    for (label, mutate) in [
        (
            "host cache",
            (|o: &mut EngineOptions| o.host_expert_cache_mib = Some(1)) as fn(&mut EngineOptions),
        ),
        ("prefill chunk", |o: &mut EngineOptions| {
            o.mimo2_prefill_chunk = Some(8)
        }),
    ] {
        let mut options = engine_options(None);
        mutate(&mut options);
        match Engine::load(&gguf_path, options) {
            Err(EngineError::UnsupportedFeature(msg)) => {
                assert!(msg.contains("mimo2"), "{label}: {msg}");
                assert!(msg.contains("--host-expert-cache-mib"), "{label}: {msg}");
            }
            Err(other) => panic!("{label}: expected UnsupportedFeature, got {other:?}"),
            Ok(_) => panic!("{label}: option must be rejected for non-mimo2 architectures"),
        }
    }
    cleanup(&gguf_path, &hf_dir);
}

#[test]
fn parity_llama_f32_custom_pre() {
    let f = Fixture {
        arch: "llama",
        model_type: "llama",
        class: "LlamaForCausalLM",
        pre: "llama-bpe",
        pre_json: llama3_pre(),
        dtype: Dtype::F32,
        qkv_bias: true,
        qk_norm: false,
        moe: None,
        tie: false,
    };
    let (_gg, hf, gguf_path, hf_dir, _) = run_parity(&f, "llama-f32");

    // `loki convert` writes the row order that every GGUF reader expects.
    let converted = hf_dir.with_file_name("converted.gguf");
    let options = loki_formats::ConvertOptions::default();
    loki_formats::convert_to_gguf(&hf_dir, &converted, &options).unwrap();
    let written = GgufFile::open(&converted).unwrap();
    let expected = GgufFile::open(&gguf_path).unwrap();
    for name in [
        "attn_q.weight",
        "attn_k.weight",
        "attn_q.bias",
        "attn_k.bias",
    ] {
        let name = format!("blk.1.{name}");
        assert_eq!(
            written.tensor_f32(&name).unwrap(),
            expected.tensor_f32(&name).unwrap(),
            "{name}"
        );
    }
    assert_generation_parity(
        &Engine::load(&converted, engine_options(None)).unwrap(),
        &hf,
    );
    cleanup(&gguf_path, &hf_dir);
}

/// The rotation itself, against a model whose rows were reordered by hand: the
/// parity tests above would also pass if every path used the same wrong pairs.
#[test]
fn llama_family_gguf_rotates_adjacent_pairs() {
    let f = Fixture {
        arch: "llama",
        model_type: "llama",
        class: "LlamaForCausalLM",
        pre: "llama-bpe",
        pre_json: llama3_pre(),
        dtype: Dtype::F32,
        qkv_bias: false,
        qk_norm: false,
        moe: None,
        tie: false,
    };
    let (gguf_path, hf_dir, _) = build_models(&f, "llama-pairs");
    let as_qwen = hf_dir.with_file_name("as-qwen.gguf");
    // Qwen2 rotates split halves, so the checkpoint order is right for it.
    let source = open_model(&hf_dir).unwrap().gguf;
    let mut b = GgufBuilder::new();
    for (key, value) in source.metadata() {
        if key.ends_with("source_rotary_split_half") {
            continue;
        }
        let value = match key.as_str() {
            "general.architecture" => Value::String("qwen2".into()),
            _ => value.clone(),
        };
        b.add_metadata(key.replacen("llama.", "qwen2.", 1), value);
    }
    for t in source.tensors() {
        let bytes = source.tensor_bytes(&t.name).unwrap().to_vec();
        b.add_tensor(t.name.clone(), &t.dims, t.ty, bytes);
    }
    fs::write(&as_qwen, b.build().unwrap()).unwrap();
    let llama = Engine::load(&gguf_path, engine_options(None)).unwrap();
    let qwen = Engine::load(&as_qwen, engine_options(None)).unwrap();
    assert_generation_parity(&llama, &qwen);
    cleanup(&gguf_path, &hf_dir);
}

#[test]
fn parity_mistral_f32() {
    let f = Fixture {
        arch: "mistral",
        model_type: "mistral",
        class: "MistralForCausalLM",
        pre: "qwen2",
        pre_json: qwen2_pre(),
        dtype: Dtype::F32,
        qkv_bias: false,
        qk_norm: false,
        moe: None,
        tie: false,
    };
    let (_gg, _hf, gguf_path, hf_dir, _) = run_parity(&f, "mistral-f32");
    cleanup(&gguf_path, &hf_dir);
}

#[test]
fn parity_qwen3_bf16_with_qk_norm() {
    let f = Fixture {
        arch: "qwen3",
        model_type: "qwen3",
        class: "Qwen3ForCausalLM",
        pre: "qwen2",
        pre_json: qwen2_pre(),
        dtype: Dtype::Bf16,
        qkv_bias: false,
        qk_norm: true,
        moe: None,
        tie: false,
    };
    let (_gg, _hf, gguf_path, hf_dir, _) = run_parity(&f, "qwen3-bf16");
    cleanup(&gguf_path, &hf_dir);
}

#[test]
fn parity_tied_output_without_lm_head() {
    let f = Fixture {
        arch: "llama",
        model_type: "llama",
        class: "LlamaForCausalLM",
        pre: "llama-bpe",
        pre_json: llama3_pre(),
        dtype: Dtype::F32,
        qkv_bias: false,
        qk_norm: false,
        moe: None,
        tie: true,
    };
    let (_gg, _hf, gguf_path, hf_dir, _) = run_parity(&f, "llama-tied");
    cleanup(&gguf_path, &hf_dir);
}

#[test]
fn parity_qwen3moe_f32_and_budget_materialization() {
    let f = Fixture {
        arch: "qwen3moe",
        model_type: "qwen3_moe",
        class: "Qwen3MoeForCausalLM",
        pre: "qwen2",
        pre_json: qwen2_pre(),
        dtype: Dtype::F32,
        qkv_bias: false,
        qk_norm: true,
        moe: Some(MoeKind::Qwen3Moe),
        tie: false,
    };
    let (gg, hf, gguf_path, hf_dir, hf_tensors) = run_parity(&f, "qwen3moe-f32");

    // Grouped/adjacent expert tensors are zero-copy: budget 0 still loads.
    let zero_budget = Engine::load(&hf_dir, engine_options(Some(0))).unwrap();
    assert_eq!(zero_budget.info().format, "hf-dir");
    assert_eq!(zero_budget.info().n_expert, N_EXPERT);

    // Reordering the same tensors per expert makes expert ranges non-adjacent,
    // so synthesis must materialize them; budget 0 is rejected and a sufficient
    // budget yields the same generation as GGUF.
    let mut interleaved = hf_tensors.clone();
    interleaved.sort_by(|a, b| a.name.cmp(&b.name));
    // Drop mmaps held by `hf` before overwriting on Windows.
    drop(zero_budget);
    drop(hf);
    write_safetensors_file(&hf_dir.join("model.safetensors"), &interleaved, f.dtype);
    let err = match Engine::load(&hf_dir, engine_options(Some(0))) {
        Err(e) => e,
        Ok(_) => panic!("zero-budget interleaved MoE unexpectedly loaded"),
    };
    match err {
        EngineError::Format(FormatError::MaterializationRequired { needed, budget }) => {
            assert!(needed > 0);
            assert_eq!(budget, 0);
        }
        other => panic!("expected MaterializationRequired, got {other}"),
    }
    let hf_interleaved = Engine::load(&hf_dir, engine_options(None)).unwrap();
    assert_eq!(hf_interleaved.info().format, "hf-dir");
    assert_generation_parity(&gg, &hf_interleaved);
    drop(hf_interleaved);
    drop(gg);
    cleanup(&gguf_path, &hf_dir);
}

#[test]
fn parity_mixtral_bf16() {
    let f = Fixture {
        arch: "mixtral",
        model_type: "mixtral",
        class: "MixtralForCausalLM",
        pre: "qwen2",
        pre_json: qwen2_pre(),
        dtype: Dtype::Bf16,
        qkv_bias: false,
        qk_norm: false,
        moe: Some(MoeKind::Mixtral),
        tie: false,
    };
    let (_gg, _hf, gguf_path, hf_dir, _) = run_parity(&f, "mixtral-bf16");
    cleanup(&gguf_path, &hf_dir);
}

#[test]
fn sharded_safetensors_directory_matches_single_file_and_gguf() {
    let f = Fixture {
        arch: "qwen2",
        model_type: "qwen2",
        class: "Qwen2ForCausalLM",
        pre: "qwen2",
        pre_json: qwen2_pre(),
        dtype: Dtype::F32,
        qkv_bias: true,
        qk_norm: false,
        moe: None,
        tie: false,
    };
    let (gg, _hf, gguf_path, hf_dir, hf_tensors) = run_parity(&f, "qwen2-sharded");
    // Split the tensors into two shards with an index.json.
    fs::remove_file(hf_dir.join("model.safetensors")).unwrap();
    let mid = hf_tensors.len() / 2;
    let shard1 = "model-00001-of-00002.safetensors";
    let shard2 = "model-00002-of-00002.safetensors";
    write_safetensors_file(&hf_dir.join(shard1), &hf_tensors[..mid], f.dtype);
    write_safetensors_file(&hf_dir.join(shard2), &hf_tensors[mid..], f.dtype);
    let total: u64 = hf_tensors.iter().map(|t| t.data.len() as u64).sum();
    let mut weight_map = serde_json::Map::new();
    for t in &hf_tensors[..mid] {
        weight_map.insert(t.name.clone(), json!(shard1));
    }
    for t in &hf_tensors[mid..] {
        weight_map.insert(t.name.clone(), json!(shard2));
    }
    let index = json!({"metadata": {"total_size": total}, "weight_map": weight_map});
    fs::write(
        hf_dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();
    let hf_sharded = Engine::load(&hf_dir, engine_options(None)).unwrap();
    assert_eq!(hf_sharded.info().format, "hf-dir");
    assert_eq!(hf_sharded.info().tensor_bytes, gg.info().tensor_bytes);
    assert_generation_parity(&gg, &hf_sharded);
    drop(hf_sharded);
    drop(gg);
    cleanup(&gguf_path, &hf_dir);
}

#[test]
fn engine_load_preserves_gguf_errors_and_surfaces_format_errors() {
    let root = temp_dir("errors");
    // Malformed `.gguf` keeps the existing EngineError::Gguf variant.
    let bad_gguf = root.join("bad.gguf");
    let mut bogus = b"XXXX".to_vec();
    bogus.extend_from_slice(&[0u8; 20]);
    fs::write(&bad_gguf, bogus).unwrap();
    match Engine::load(&bad_gguf, engine_options(None)) {
        Err(EngineError::Gguf(loki_gguf::GgufError::InvalidMagic(_))) => {}
        Err(other) => panic!("expected EngineError::Gguf(InvalidMagic), got {other:?}"),
        Ok(_) => panic!("malformed GGUF unexpectedly loaded"),
    }

    // Missing `.gguf` keeps EngineError::Gguf(Io), not Format(Io).
    let missing_gguf = root.join("missing.gguf");
    match Engine::load(&missing_gguf, engine_options(None)) {
        Err(EngineError::Gguf(loki_gguf::GgufError::Io(_))) => {}
        Err(other) => panic!("expected EngineError::Gguf(Io), got {other:?}"),
        Ok(_) => panic!("missing GGUF unexpectedly loaded"),
    }
    // Non-GGUF missing paths surface the format-layer I/O error.
    match Engine::load(&root.join("missing.safetensors"), engine_options(None)) {
        Err(EngineError::Format(FormatError::Io(_))) => {}
        Err(other) => panic!("expected EngineError::Format(Io), got {other:?}"),
        Ok(_) => panic!("missing SafeTensors unexpectedly loaded"),
    }

    // Truncated `.gguf` keeps EngineError::Gguf(UnexpectedEof).
    let f = Fixture {
        arch: "llama",
        model_type: "llama",
        class: "LlamaForCausalLM",
        pre: "llama-bpe",
        pre_json: llama3_pre(),
        dtype: Dtype::F32,
        qkv_bias: false,
        qk_norm: false,
        moe: None,
        tie: false,
    };
    let (gguf_path, hf_dir, _) = build_models(&f, "errors-fixtures");
    let bytes = fs::read(&gguf_path).unwrap();
    fs::write(&gguf_path, &bytes[..bytes.len() - 8]).unwrap();
    match Engine::load(&gguf_path, engine_options(None)) {
        Err(EngineError::Gguf(loki_gguf::GgufError::UnexpectedEof(_))) => {}
        Err(other) => panic!("expected EngineError::Gguf(UnexpectedEof), got {other:?}"),
        Ok(_) => panic!("truncated GGUF unexpectedly loaded"),
    }
    drop(bytes);

    // Unsupported HF architecture is surfaced as EngineError::Format.
    let cfg_path = hf_dir.join("config.json");
    let mut cfg: Json = serde_json::from_slice(&fs::read(&cfg_path).unwrap()).unwrap();
    cfg["model_type"] = json!("qwen4_exp_text");
    cfg["architectures"] = json!(["Qwen4ExpForCausalLM"]);
    fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    match Engine::load(&hf_dir, engine_options(None)) {
        Err(EngineError::Format(FormatError::UnsupportedArchitecture { hint, .. })) => {
            assert!(hint.contains("Qwen4"), "{hint}");
        }
        Err(other) => {
            panic!("expected EngineError::Format(UnsupportedArchitecture), got {other:?}")
        }
        Ok(_) => panic!("unsupported architecture unexpectedly loaded"),
    }

    // Unknown format file is reported clearly and not treated as GGUF.
    let unknown = root.join("weights.dat");
    fs::write(&unknown, b"not a model format at all").unwrap();
    match Engine::load(&unknown, engine_options(None)) {
        Err(EngineError::Format(FormatError::UnsupportedFormat { .. })) => {}
        Err(other) => panic!("expected EngineError::Format(UnsupportedFormat), got {other:?}"),
        Ok(_) => panic!("unknown-format file unexpectedly loaded"),
    }

    let _ = fs::remove_dir_all(&root);
}

fn hf_tensor_f32(name: &str, shape: &[u64], vals: &[f32]) -> HfTensor {
    assert_eq!(
        vals.len() as u64,
        shape.iter().product::<u64>(),
        "shape mismatch for {name}"
    );
    HfTensor {
        name: name.to_string(),
        shape: shape.to_vec(),
        data: Dtype::F32.encode(vals),
    }
}

/// Minimal controlled Qwen2 HF directory whose output head only scores
/// `eos_target` (logit ~40 vs 0 for every other row). The tokenizer has 259
/// real tokens, while config/embeddings have 261 rows (2 padded UNUSED rows),
/// and EOS ids come from tokenizer_config (256), config (258) and
/// generation_config (257).
fn write_controlled_qwen2_dir(root: &Path, name: &str, eos_target: u32) -> PathBuf {
    const E: usize = 16;
    const V: usize = 261;
    let dir = root.join(name);
    fs::create_dir_all(&dir).unwrap();
    let cfg = json!({
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "_name_or_path": "controlled",
        "hidden_size": E,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "vocab_size": V,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "bos_token_id": null,
        "eos_token_id": 258,
        "pad_token_id": null,
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();
    let mut vocab = serde_json::Map::new();
    for (i, tok) in gpt2_tokens().iter().enumerate() {
        vocab.insert(tok.clone(), json!(i));
    }
    for (id, tok) in [(256u32, "</s>"), (257, "<|im_start|>"), (258, "<|im_end|>")] {
        vocab.insert(tok.to_string(), json!(id));
    }
    let added: Vec<Json> = [(256u32, "</s>"), (257, "<|im_start|>"), (258, "<|im_end|>")]
        .iter()
        .map(|(id, content)| json!({"id": id, "content": content, "special": true}))
        .collect();
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": Json::Object(vocab),
            "merges": [],
        },
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();
    let tok_cfg = json!({
        "bos_token": null,
        "eos_token": "</s>",
        "pad_token": null,
        "unk_token": null,
        "add_bos_token": false,
        "add_eos_token": false,
        "chat_template": CHAT_TEMPLATE,
    });
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&tok_cfg).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("generation_config.json"),
        br#"{"eos_token_id": [257]}"#,
    )
    .unwrap();

    let mut embed = vec![0.0f32; V * E];
    for row in embed.chunks_exact_mut(E) {
        row[0] = 1.0;
    }
    let mut lm = vec![0.0f32; V * E];
    lm[eos_target as usize * E] = 10.0;
    let zeros = |n: usize| vec![0.0f32; n];
    let ones = vec![1.0f32; E];
    let tensors = vec![
        hf_tensor_f32("model.embed_tokens.weight", &[V as u64, E as u64], &embed),
        hf_tensor_f32("model.norm.weight", &[E as u64], &ones),
        hf_tensor_f32("lm_head.weight", &[V as u64, E as u64], &lm),
        hf_tensor_f32("model.layers.0.input_layernorm.weight", &[E as u64], &ones),
        hf_tensor_f32(
            "model.layers.0.post_attention_layernorm.weight",
            &[E as u64],
            &ones,
        ),
        hf_tensor_f32(
            "model.layers.0.self_attn.q_proj.weight",
            &[16, 16],
            &zeros(16 * 16),
        ),
        hf_tensor_f32(
            "model.layers.0.self_attn.k_proj.weight",
            &[8, 16],
            &zeros(8 * 16),
        ),
        hf_tensor_f32(
            "model.layers.0.self_attn.v_proj.weight",
            &[8, 16],
            &zeros(8 * 16),
        ),
        hf_tensor_f32(
            "model.layers.0.self_attn.o_proj.weight",
            &[16, 16],
            &zeros(16 * 16),
        ),
        hf_tensor_f32(
            "model.layers.0.mlp.gate_proj.weight",
            &[16, 16],
            &zeros(16 * 16),
        ),
        hf_tensor_f32(
            "model.layers.0.mlp.up_proj.weight",
            &[16, 16],
            &zeros(16 * 16),
        ),
        hf_tensor_f32(
            "model.layers.0.mlp.down_proj.weight",
            &[16, 16],
            &zeros(16 * 16),
        ),
    ];
    write_safetensors_file(&dir.join("model.safetensors"), &tensors, Dtype::F32);
    dir
}

#[test]
fn controlled_padded_vocab_stops_on_all_eos_sources() {
    let root = temp_dir("padded-eos");
    // Union order: tokenizer_config (</s>=256), config.json (258),
    // generation_config.json (257).
    let expected_order = vec![256u32, 258, 257];
    for (tag, eos_target) in [("eos-tc", 256u32), ("eos-config", 258), ("eos-gen", 257)] {
        let dir = write_controlled_qwen2_dir(&root, tag, eos_target);
        let engine = Engine::load(&dir, engine_options(None)).unwrap();
        let info = engine.info();
        assert_eq!(info.format, "hf-dir");
        assert_eq!(info.n_vocab, 261);
        assert!(
            info.warnings
                .iter()
                .any(|w| w.contains("padded") && w.contains("[PAD")),
            "{:?}",
            info.warnings
        );
        assert_eq!(engine.tokenizer().vocab_size(), 261);
        assert_eq!(engine.tokenizer().eos_token_ids(), &expected_order[..]);
        for id in [259u32, 260] {
            assert_eq!(engine.tokenizer().token_type(id), Some(5));
            let expected = format!("[PAD{id}]");
            assert_eq!(engine.tokenizer().token(id), Some(expected.as_str()));
            assert!(!engine.tokenizer().is_special(id));
        }
        let prompt = "hello".to_string();
        let ids = engine.tokenizer().encode_raw(&prompt);
        assert!(!ids.is_empty());
        assert!(ids.iter().all(|&id| id < 259), "{ids:?}");
        let req = GenerateRequest {
            beginnings: Vec::new(),
            prompt,
            prompt_tokens: Some(ids),
            params: SamplingParams {
                max_tokens: 4,
                temperature: 0.0,
                ignore_eos: false,
                ..SamplingParams::default()
            },
            parse_reasoning: false,
            starts_in_reasoning: false,
            json_constraint: None,
            logit_bias: Vec::new(),
            logprobs: None,
        };
        let out = engine.generate(&req, None, |_| {}).unwrap();
        assert!(
            out.tokens.is_empty(),
            "{tag}: expected first-token EOS {eos_target}, got tokens {:?}",
            out.tokens
        );
        assert_eq!(out.finish_reason.as_str(), "stop", "{tag}");
        assert_eq!(out.content, "", "{tag}");
    }
    let _ = fs::remove_dir_all(&root);
}

fn simple_request(engine: &Engine) -> GenerateRequest {
    let prompt = "hello world".to_string();
    let ids = engine.tokenizer().encode_raw(&prompt);
    GenerateRequest {
        beginnings: Vec::new(),
        prompt,
        prompt_tokens: Some(ids),
        params: SamplingParams {
            max_tokens: 5,
            temperature: 0.0,
            ignore_eos: true,
            ..SamplingParams::default()
        },
        parse_reasoning: false,
        starts_in_reasoning: false,
        json_constraint: None,
        logit_bias: Vec::new(),
        logprobs: None,
    }
}

#[test]
fn renamed_hf_directory_keeps_slot_cache_identity() {
    let f = Fixture {
        arch: "qwen2",
        model_type: "qwen2",
        class: "Qwen2ForCausalLM",
        pre: "qwen2",
        pre_json: qwen2_pre(),
        dtype: Dtype::F32,
        qkv_bias: true,
        qk_norm: false,
        moe: None,
        tie: false,
    };
    let (_gg, hf_dir, _tensors) = build_models(&f, "rename-fp");
    let root = hf_dir.parent().unwrap().to_path_buf();
    // Remove _name_or_path so the display name falls back to the dir basename.
    let cfg_path = hf_dir.join("config.json");
    let mut cfg: Json = serde_json::from_slice(&fs::read(&cfg_path).unwrap()).unwrap();
    cfg.as_object_mut().unwrap().remove("_name_or_path");
    fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let cache_dir = root.join("cache");
    let mut opts = engine_options(None);
    opts.prompt_cache = true;
    opts.prompt_cache_dir = Some(cache_dir.clone());

    let engine1 = Engine::load(&hf_dir, opts.clone()).unwrap();
    let old_name = hf_dir.file_name().unwrap().to_str().unwrap().to_string();
    assert_eq!(engine1.info().name, old_name);
    let out1 = engine1
        .generate(&simple_request(&engine1), None, |_| {})
        .unwrap();
    engine1.flush_persistence().unwrap();
    assert!(
        engine1.persistence_warnings().is_empty(),
        "{:?}",
        engine1.persistence_warnings()
    );
    drop(engine1);

    let list_snapshots = || -> Vec<String> {
        let mut v: Vec<String> = fs::read_dir(&cache_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.ends_with(".lokikv"))
            .collect();
        v.sort();
        v
    };
    let before = list_snapshots();
    assert_eq!(before.len(), 1, "{before:?}");

    let renamed = root.join("renamed-hf-directory");
    fs::rename(&hf_dir, &renamed).unwrap();
    let engine2 = Engine::load(&renamed, opts).unwrap();
    assert_eq!(engine2.info().name, "renamed-hf-directory");
    assert_ne!(engine2.info().name, old_name);
    let out2 = engine2
        .generate(&simple_request(&engine2), None, |_| {})
        .unwrap();
    engine2.flush_persistence().unwrap();
    assert!(
        engine2.persistence_warnings().is_empty(),
        "{:?}",
        engine2.persistence_warnings()
    );
    let after = list_snapshots();
    assert_eq!(
        after, before,
        "renaming the HF directory must keep the same fingerprint/snapshot file"
    );
    assert_eq!(out2.tokens, out1.tokens);
    assert!(
        out2.stats.cached_prompt_tokens > 0,
        "restored snapshot should supply cached prompt tokens: {:?}",
        out2.stats
    );
    drop(engine2);
    let _ = fs::remove_dir_all(&root);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_virtual_gguf_matches_gguf_for_dense_hf_dir() {
    if loki_engine::gpu_headless::open().is_none() {
        eprintln!(
            "skipping gpu_virtual_gguf_matches_gguf_for_dense_hf_dir: no usable wgpu adapter"
        );
        return;
    }
    for (arch, class) in [("qwen2", "Qwen2ForCausalLM"), ("llama", "LlamaForCausalLM")] {
        gpu_virtual_gguf_matches_gguf(arch, class);
    }
}

#[cfg(feature = "gpu")]
fn gpu_virtual_gguf_matches_gguf(arch: &'static str, class: &'static str) {
    let f = Fixture {
        arch,
        model_type: arch,
        class,
        pre: "qwen2",
        pre_json: qwen2_pre(),
        dtype: Dtype::F32,
        qkv_bias: true,
        qk_norm: false,
        moe: None,
        tie: false,
    };
    let (gguf_path, hf_dir, _tensors) = build_models(&f, "gpu-virtual");
    let mut opts = engine_options(None);
    opts.device = Device::Gpu;
    opts.gpu_layers = GpuLayers::All;
    opts.gpu_weights = GpuWeightFormat::F16;
    let gg = Engine::load(&gguf_path, opts.clone()).unwrap();
    let hf = Engine::load(&hf_dir, opts).unwrap();
    assert_eq!(hf.info().format, "hf-dir");
    assert_eq!(gg.info().backend, hf.info().backend);
    assert!(
        hf.info().backend.starts_with("gpu:"),
        "expected GPU backend, got {}",
        hf.info().backend
    );
    let messages = [ChatMessage::new("user", "hello world")];
    let chat_opts = ChatOptions {
        add_generation_prompt: true,
        ..ChatOptions::default()
    };
    let rendered = gg.render_chat(&messages, &chat_opts).unwrap();
    assert_eq!(rendered, hf.render_chat(&messages, &chat_opts).unwrap());
    let ids = gg.tokenizer().encode_raw(&rendered);
    let out_gg = gg
        .generate(&chat_request(rendered.clone(), ids.clone()), None, |_| {})
        .unwrap();
    let out_hf = hf
        .generate(&chat_request(rendered, ids), None, |_| {})
        .unwrap();
    assert_eq!(out_gg.tokens, out_hf.tokens);
    assert_eq!(out_gg.content, out_hf.content);
    assert_eq!(out_gg.token_logprobs.len(), out_hf.token_logprobs.len());
    for (a, b) in out_gg.token_logprobs.iter().zip(&out_hf.token_logprobs) {
        assert_eq!(a.token_id, b.token_id);
        assert_eq!(a.logprob.to_bits(), b.logprob.to_bits());
        assert_eq!(a.top.len(), b.top.len());
        for (ta, tb) in a.top.iter().zip(&b.top) {
            assert_eq!(ta.token_id, tb.token_id);
            assert_eq!(ta.logprob.to_bits(), tb.logprob.to_bits());
        }
    }
    drop(gg);
    drop(hf);
    cleanup(&gguf_path, &hf_dir);
}

// ---------------------------------------------------------------------------
// PyTorch .bin (torch.save zip + pickle) HF directory parity
// ---------------------------------------------------------------------------

fn torch_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn torch_zip_stored(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in entries {
        let off = out.len() as u32;
        let crc = torch_crc32(data);
        let n = data.len() as u32;
        out.extend_from_slice(&0x04034b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
        central.extend_from_slice(&0x02014b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&[0u8; 4]);
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&n.to_le_bytes());
        central.extend_from_slice(&n.to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&[0u8; 12]);
        central.extend_from_slice(&off.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let cd_off = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x06054b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn torch_pickle_u(out: &mut Vec<u8>, s: &str) {
    out.push(b'X');
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn torch_pickle_i(out: &mut Vec<u8>, v: i64) {
    if (0..=255).contains(&v) {
        out.push(b'K');
        out.push(v as u8);
    } else if (0..=65535).contains(&v) {
        out.push(b'M');
        out.extend_from_slice(&(v as u16).to_le_bytes());
    } else {
        out.push(b'J');
        out.extend_from_slice(&(v as i32).to_le_bytes());
    }
}

fn torch_pickle_tuple(out: &mut Vec<u8>, vals: &[i64]) {
    if vals.is_empty() {
        out.push(b')');
    } else {
        out.push(b'(');
        for &v in vals {
            torch_pickle_i(out, v);
        }
        out.push(b't');
    }
}

/// Write an HF directory's logical tensors as a PyTorch zip checkpoint
/// (`pytorch_model.bin`, protocol-2 pickle, contiguous per-tensor storages),
/// copying config/tokenizer sidecars from `hf_dir`.
fn write_torch_dir(hf_dir: &Path, tensors: &[HfTensor], dtype: Dtype, tag: &str) -> PathBuf {
    let dir = hf_dir.parent().unwrap().join(tag);
    fs::create_dir_all(&dir).unwrap();
    for entry in fs::read_dir(hf_dir).unwrap() {
        let entry = entry.unwrap();
        if entry.file_name() == "model.safetensors" {
            continue;
        }
        fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
    }
    let class = match dtype {
        Dtype::F32 => "FloatStorage",
        Dtype::Bf16 => "BFloat16Storage",
    };
    let elem = match dtype {
        Dtype::F32 => 4,
        Dtype::Bf16 => 2,
    };
    let mut pkl = vec![0x80, 0x02];
    pkl.extend_from_slice(b"ccollections\nOrderedDict\nq\x00)Rq\x01(");
    let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
    for (i, t) in tensors.iter().enumerate() {
        torch_pickle_u(&mut pkl, &t.name);
        pkl.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        torch_pickle_u(&mut pkl, "storage");
        pkl.extend_from_slice(b"ctorch\n");
        pkl.extend_from_slice(class.as_bytes());
        pkl.push(b'\n');
        torch_pickle_u(&mut pkl, &i.to_string());
        torch_pickle_u(&mut pkl, "cpu");
        torch_pickle_i(&mut pkl, (t.data.len() / elem) as i64);
        pkl.extend_from_slice(b"tQ");
        torch_pickle_i(&mut pkl, 0);
        let shape: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
        torch_pickle_tuple(&mut pkl, &shape);
        let mut stride = vec![1i64; shape.len()];
        let mut acc = 1i64;
        for d in (0..shape.len()).rev() {
            stride[d] = acc;
            acc *= shape[d];
        }
        torch_pickle_tuple(&mut pkl, &stride);
        pkl.extend_from_slice(b"\x89ccollections\nOrderedDict\n)R");
        pkl.extend_from_slice(b"tR");
        entries.push((format!("pytorch_model/data/{i}"), t.data.clone()));
    }
    pkl.extend_from_slice(b"u.");
    let mut all = vec![
        ("pytorch_model/data.pkl".to_string(), pkl),
        ("pytorch_model/version".to_string(), b"3\n".to_vec()),
        ("pytorch_model/byteorder".to_string(), b"little".to_vec()),
    ];
    all.extend(entries);
    fs::write(dir.join("pytorch_model.bin"), torch_zip_stored(&all)).unwrap();
    dir
}

#[test]
fn torch_bin_hf_dir_parity_dense() {
    let cases: [(&str, &str, &str, &str, Dtype, bool, bool); 2] = [
        (
            "qwen2",
            "qwen2",
            "Qwen2ForCausalLM",
            "qwen2",
            Dtype::F32,
            true,
            false,
        ),
        (
            "qwen3",
            "qwen3",
            "Qwen3ForCausalLM",
            "qwen2",
            Dtype::Bf16,
            false,
            true,
        ),
    ];
    for (arch, model_type, class, pre, dtype, qkv_bias, qk_norm) in cases {
        let f = Fixture {
            arch,
            model_type,
            class,
            pre,
            pre_json: qwen2_pre(),
            dtype,
            qkv_bias,
            qk_norm,
            moe: None,
            tie: false,
        };
        let tag = format!("torch-bin-{arch}");
        let (gguf_path, hf_dir, hf_tensors) = build_models(&f, &tag);
        let torch_dir = write_torch_dir(&hf_dir, &hf_tensors, dtype, "torch");
        let gg = Engine::load(&gguf_path, engine_options(None)).unwrap();
        let torch = Engine::load(&torch_dir, engine_options(None)).unwrap();
        assert_eq!(torch.info().format, "hf-dir");
        assert_eq!(torch.info().architecture, f.arch);
        assert_info_parity(&gg, &torch, &f);
        assert_generation_parity(&gg, &torch);
        let report = loki_formats::inspect(&torch_dir).unwrap();
        assert_eq!(report.format, "hf-dir");
        assert_eq!(report.container, "torch_bin");
        assert_eq!(report.tensor_count, hf_tensors.len());
        assert_eq!(report.architecture.as_deref(), Some(f.arch));
        assert!(report.loadable, "{:?}", report.hint);
        assert_eq!(report.dtypes.len(), 1);
        assert_eq!(report.dtypes.get(dtype.name()), Some(&hf_tensors.len()));
        drop(torch);
        drop(gg);
        cleanup(&gguf_path, &hf_dir);
    }
}

#[test]
fn torch_bin_moe_materialization_and_parity() {
    let f = Fixture {
        arch: "qwen3moe",
        model_type: "qwen3_moe",
        class: "Qwen3MoeForCausalLM",
        pre: "qwen2",
        pre_json: qwen2_pre(),
        dtype: Dtype::F32,
        qkv_bias: false,
        qk_norm: true,
        moe: Some(MoeKind::Qwen3Moe),
        tie: false,
    };
    let (gguf_path, hf_dir, hf_tensors) = build_models(&f, "torch-bin-qwen3moe");
    // Interleave per-expert tensors by sorting names so expert ranges are not
    // adjacent and synthesis must materialize them.
    let mut interleaved = hf_tensors.clone();
    interleaved.sort_by(|a, b| a.name.cmp(&b.name));
    let torch_dir = write_torch_dir(&hf_dir, &interleaved, f.dtype, "torch-moe");
    let err = match loki_formats::open_model_with(
        &torch_dir,
        &loki_formats::OpenOptions {
            max_materialize_bytes: 0,
        },
    ) {
        Err(e) => e,
        Ok(_) => panic!("zero-budget interleaved torch-bin MoE unexpectedly loaded"),
    };
    match err {
        FormatError::MaterializationRequired { needed, budget } => {
            assert!(needed > 0);
            assert_eq!(budget, 0);
        }
        other => panic!("expected MaterializationRequired, got {other:?}"),
    }
    let opened = loki_formats::open_model(&torch_dir).unwrap();
    assert!(opened.materialized_bytes > 0);
    assert_eq!(opened.format, loki_formats::ModelFormat::TorchBin);
    drop(opened);

    let gg = Engine::load(&gguf_path, engine_options(None)).unwrap();
    let torch = Engine::load(&torch_dir, engine_options(None)).unwrap();
    assert_eq!(torch.info().format, "hf-dir");
    assert_info_parity(&gg, &torch, &f);
    assert_generation_parity(&gg, &torch);
    let report = loki_formats::inspect(&torch_dir).unwrap();
    assert_eq!(report.container, "torch_bin");
    assert!(report.loadable);
    drop(torch);
    drop(gg);
    cleanup(&gguf_path, &hf_dir);
}

fn write_split_gguf(single: &Path, out_dir: &Path, prefix: &str, count: usize) -> Vec<PathBuf> {
    fs::create_dir_all(out_dir).unwrap();
    let g = loki_gguf::GgufFile::open(single).unwrap();
    assert!(!g.is_sharded());
    let metadata: Vec<(String, Value)> = g
        .metadata()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let tensors = g.tensors().to_vec();
    let total = tensors.len();
    let base = total / count;
    let rem = total % count;
    let mut idx = 0usize;
    let mut paths = Vec::with_capacity(count);
    for i in 0..count {
        let n = base + usize::from(i < rem);
        let mut b = GgufBuilder::new();
        if i == 0 {
            for (k, v) in &metadata {
                b.add_metadata(k.clone(), v.clone());
            }
        } else {
            b.add_metadata(
                "general.abliterated_by".to_string(),
                Value::String("shard-only".into()),
            );
        }
        b.add_metadata("split.no", Value::U32(i as u32));
        b.add_metadata("split.count", Value::U32(count as u32));
        b.add_metadata("split.tensors.count", Value::U64(total as u64));
        for t in &tensors[idx..idx + n] {
            b.add_tensor(
                t.name.clone(),
                &t.dims,
                t.ty,
                g.tensor_bytes_of(t).unwrap().to_vec(),
            );
        }
        idx += n;
        let path = out_dir.join(format!("{prefix}-{:05}-of-{:05}.gguf", i + 1, count));
        fs::write(&path, b.build().unwrap()).unwrap();
        paths.push(path);
    }
    paths
}

#[test]
fn split_gguf_shards_and_directory_load_match_single_gguf() {
    let f = Fixture {
        arch: "llama",
        model_type: "llama",
        class: "LlamaForCausalLM",
        pre: "llama-bpe",
        pre_json: llama3_pre(),
        dtype: Dtype::F32,
        qkv_bias: false,
        qk_norm: false,
        moe: None,
        tie: false,
    };
    let (gguf_path, hf_dir, _) = build_models(&f, "split-llama");
    let split_dir = gguf_path.parent().unwrap().join("split");
    let paths = write_split_gguf(&gguf_path, &split_dir, "tiny-parity", 3);
    let single = Engine::load(&gguf_path, engine_options(None)).unwrap();
    let split_part1 = Engine::load(&paths[0], engine_options(None)).unwrap();
    let split_part2 = Engine::load(&paths[1], engine_options(None)).unwrap();
    let split_last = Engine::load(&paths[2], engine_options(None)).unwrap();
    let split_dir_engine = Engine::load(&split_dir, engine_options(None)).unwrap();
    let single_v = serde_json::to_value(single.info()).unwrap();
    let expected_file_bytes: u64 = paths.iter().map(|p| fs::metadata(p).unwrap().len()).sum();
    let mut single_cmp = single_v.clone();
    {
        let obj = single_cmp.as_object_mut().unwrap();
        obj.remove("path");
        obj.remove("file_bytes");
        if let Some(memory) = obj.get_mut("memory").and_then(|v| v.as_object_mut()) {
            memory.remove("disk_bytes");
            memory.remove("available_ram_bytes");
        }
    }
    for (label, eng) in [
        ("part1", &split_part1),
        ("part2", &split_part2),
        ("part3", &split_last),
        ("dir", &split_dir_engine),
    ] {
        let info = eng.info();
        assert_eq!(info.format, "gguf", "{label}");
        assert_eq!(info.file_bytes, expected_file_bytes, "{label}");
        let mut v = serde_json::to_value(info).unwrap();
        {
            let obj = v.as_object_mut().unwrap();
            obj.remove("path");
            obj.remove("file_bytes");
            if let Some(memory) = obj.get_mut("memory").and_then(|v| v.as_object_mut()) {
                memory.remove("disk_bytes");
                memory.remove("available_ram_bytes");
            }
        }
        assert_eq!(v, single_cmp, "{label}: ModelInfo fields");
        assert_generation_parity(eng, &single);
    }

    // Missing shard: shard path and directory both surface the split error
    // through EngineError::Gguf.
    fs::remove_file(&paths[1]).unwrap();
    for (label, target) in [("part1", &paths[0]), ("dir", &split_dir)] {
        match Engine::load(target, engine_options(None)) {
            Err(EngineError::Gguf(loki_gguf::GgufError::SplitMissingShard {
                count,
                missing,
                ..
            })) => {
                assert_eq!(count, 3, "{label}");
                assert!(
                    missing.contains("tiny-parity-00002-of-00003.gguf"),
                    "{missing}"
                );
            }
            Err(other) => panic!("{label}: expected SplitMissingShard, got {other:?}"),
            Ok(_) => panic!("{label}: incomplete split GGUF unexpectedly loaded"),
        }
    }
    let _ = fs::remove_dir_all(gguf_path.parent().unwrap());
    let _ = fs::remove_dir_all(&hf_dir);
}
