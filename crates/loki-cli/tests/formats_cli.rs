//! CLI integration tests for multi-format loading (`inspect`, `run`, `info`,
//! `tokenize` on Hugging Face SafeTensors directories) and GGUF parity.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use loki::gguf::{GgmlType, GgufBuilder, Value};
use serde_json::{json, Value as Json};

const E: usize = 16;
const N_LAYER: usize = 2;
const N_HEAD: usize = 2;
const N_HEAD_KV: usize = 1;
const HEAD_DIM: usize = 8;
const FF: usize = 32;
const VOCAB: usize = 259;
const EOS_ID: u32 = 256;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "loki-cli-formats-{}-{}-{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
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
    let table = loki::tokenizer::gpt2_byte_to_unicode();
    table.iter().map(|c| c.to_string()).collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn build_fixture(tag: &str) -> (PathBuf, PathBuf) {
    let root = temp_dir(tag);
    let hf_dir = root.join("hf");
    fs::create_dir_all(&hf_dir).unwrap();
    let gguf_path = root.join("model.gguf");

    let mut seed = 1usize;
    let mut vectors: Vec<(String, String, Vec<f32>)> = Vec::new();
    let mut matrices: Vec<(String, String, [u64; 2], Vec<f32>)> = Vec::new();
    matrices.push((
        "model.embed_tokens.weight".into(),
        "token_embd.weight".into(),
        [VOCAB as u64, E as u64],
        seeded(E * VOCAB, seed),
    ));
    seed += 1;
    vectors.push((
        "model.norm.weight".into(),
        "output_norm.weight".into(),
        norm_vals(E, seed),
    ));
    seed += 1;
    matrices.push((
        "lm_head.weight".into(),
        "output.weight".into(),
        [VOCAB as u64, E as u64],
        seeded(E * VOCAB, seed),
    ));
    seed += 1;
    let q_dim = (N_HEAD * HEAD_DIM) as u64;
    let kv_dim = (N_HEAD_KV * HEAD_DIM) as u64;
    let e64 = E as u64;
    for l in 0..N_LAYER {
        let hf = |s: &str| format!("model.layers.{l}.{s}");
        let gg = |s: &str| format!("blk.{l}.{s}");
        vectors.push((
            hf("input_layernorm.weight"),
            gg("attn_norm.weight"),
            norm_vals(E, seed),
        ));
        seed += 1;
        vectors.push((
            hf("post_attention_layernorm.weight"),
            gg("ffn_norm.weight"),
            norm_vals(E, seed),
        ));
        seed += 1;
        matrices.push((
            hf("self_attn.q_proj.weight"),
            gg("attn_q.weight"),
            [q_dim, e64],
            seeded(q_dim as usize * E, seed),
        ));
        seed += 1;
        matrices.push((
            hf("self_attn.k_proj.weight"),
            gg("attn_k.weight"),
            [kv_dim, e64],
            seeded(kv_dim as usize * E, seed),
        ));
        seed += 1;
        matrices.push((
            hf("self_attn.v_proj.weight"),
            gg("attn_v.weight"),
            [kv_dim, e64],
            seeded(kv_dim as usize * E, seed),
        ));
        seed += 1;
        matrices.push((
            hf("self_attn.o_proj.weight"),
            gg("attn_output.weight"),
            [e64, q_dim],
            seeded(E * q_dim as usize, seed),
        ));
        seed += 1;
        vectors.push((
            hf("self_attn.q_proj.bias"),
            gg("attn_q.bias"),
            seeded(q_dim as usize, seed),
        ));
        seed += 1;
        vectors.push((
            hf("self_attn.k_proj.bias"),
            gg("attn_k.bias"),
            seeded(kv_dim as usize, seed),
        ));
        seed += 1;
        vectors.push((
            hf("self_attn.v_proj.bias"),
            gg("attn_v.bias"),
            seeded(kv_dim as usize, seed),
        ));
        seed += 1;
        matrices.push((
            hf("mlp.gate_proj.weight"),
            gg("ffn_gate.weight"),
            [FF as u64, e64],
            seeded(FF * E, seed),
        ));
        seed += 1;
        matrices.push((
            hf("mlp.up_proj.weight"),
            gg("ffn_up.weight"),
            [FF as u64, e64],
            seeded(FF * E, seed),
        ));
        seed += 1;
        matrices.push((
            hf("mlp.down_proj.weight"),
            gg("ffn_down.weight"),
            [e64, FF as u64],
            seeded(E * FF, seed),
        ));
        seed += 1;
    }
    // --- GGUF ---
    let mut tokens = gpt2_tokens();
    tokens.push("</s>".into());
    tokens.push("<|im_start|>".into());
    tokens.push("<|im_end|>".into());
    let mut token_types = vec![Value::I32(1); VOCAB];
    for t in &mut token_types[256..] {
        *t = Value::I32(3);
    }
    let template = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("qwen2".into()));
    b.add_metadata("general.name", Value::String("tiny-cli".into()));
    b.add_metadata("qwen2.embedding_length", Value::U32(E as u32));
    b.add_metadata("qwen2.block_count", Value::U32(N_LAYER as u32));
    b.add_metadata("qwen2.feed_forward_length", Value::U32(FF as u32));
    b.add_metadata("qwen2.attention.head_count", Value::U32(N_HEAD as u32));
    b.add_metadata(
        "qwen2.attention.head_count_kv",
        Value::U32(N_HEAD_KV as u32),
    );
    b.add_metadata("qwen2.attention.key_length", Value::U32(HEAD_DIM as u32));
    b.add_metadata("qwen2.attention.value_length", Value::U32(HEAD_DIM as u32));
    b.add_metadata("qwen2.attention.layer_norm_rms_epsilon", Value::F32(1e-5));
    b.add_metadata("qwen2.context_length", Value::U32(64));
    b.add_metadata("qwen2.rope.freq_base", Value::F32(10000.0));
    b.add_metadata("qwen2.rope.dimension_count", Value::U32(HEAD_DIM as u32));
    b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
    b.add_metadata("tokenizer.ggml.pre", Value::String("qwen2".into()));
    b.add_metadata(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: tokens.iter().cloned().map(Value::String).collect(),
        },
    );
    b.add_metadata(
        "tokenizer.ggml.token_type",
        Value::Array {
            ty: 5,
            values: token_types,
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
    b.add_metadata("tokenizer.chat_template", Value::String(template.into()));
    for (hf_name, gguf_name, shape, vals) in &matrices {
        let _ = hf_name;
        b.add_tensor(
            gguf_name,
            &[shape[1], shape[0]],
            GgmlType::F32,
            f32_bytes(vals),
        );
    }
    for (hf_name, gguf_name, vals) in &vectors {
        let _ = hf_name;
        b.add_tensor(
            gguf_name,
            &[vals.len() as u64],
            GgmlType::F32,
            f32_bytes(vals),
        );
    }
    fs::write(&gguf_path, b.build().unwrap()).unwrap();

    // --- HF directory ---
    let cfg = json!({
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "_name_or_path": "tiny-cli",
        "hidden_size": E,
        "intermediate_size": FF,
        "num_hidden_layers": N_LAYER,
        "num_attention_heads": N_HEAD,
        "num_key_value_heads": N_HEAD_KV,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "bos_token_id": null,
        "eos_token_id": EOS_ID,
        "pad_token_id": null,
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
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
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"}, "behavior": "isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]
        },
        "post_processor": null,
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": Json::Object(vocab), "merges": []},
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
        "chat_template": template,
    });
    fs::write(
        hf_dir.join("tokenizer_config.json"),
        serde_json::to_vec(&tok_cfg).unwrap(),
    )
    .unwrap();

    // SafeTensors file: tensors in header order with matching data offsets.
    let mut data = Vec::new();
    let mut header = serde_json::Map::new();
    for (hf_name, _, shape, vals) in &matrices {
        let bytes = f32_bytes(vals);
        let begin = data.len() as u64;
        data.extend_from_slice(&bytes);
        let end = data.len() as u64;
        header.insert(
            hf_name.clone(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [begin, end]}),
        );
    }
    for (hf_name, _, vals) in &vectors {
        let bytes = f32_bytes(vals);
        let begin = data.len() as u64;
        data.extend_from_slice(&bytes);
        let end = data.len() as u64;
        header.insert(
            hf_name.clone(),
            json!({"dtype": "F32", "shape": [vals.len() as u64], "data_offsets": [begin, end]}),
        );
    }
    let json_header = serde_json::to_string(&Json::Object(header)).unwrap();
    let mut st = Vec::new();
    st.extend_from_slice(&(json_header.len() as u64).to_le_bytes());
    st.extend_from_slice(json_header.as_bytes());
    st.extend_from_slice(&data);
    fs::write(hf_dir.join("model.safetensors"), st).unwrap();

    (gguf_path, hf_dir)
}

fn loki_bin() -> &'static str {
    env!("CARGO_BIN_EXE_loki")
}

fn run(args: &[&str]) -> std::process::Output {
    let out = Command::new(loki_bin()).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "loki {:?} failed: status {:?}\nstdout:\n{}\nstderr:\n{}",
        args,
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn assert_inspect(hf_dir: &Path) {
    let out = run(&["inspect", hf_dir.to_str().unwrap(), "--json"]);
    let v: Json = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["format"], "hf-dir");
    assert_eq!(v["container"], "safetensors");
    assert_eq!(v["architecture"], "qwen2");
    assert_eq!(v["name"], "tiny-cli");
    assert_eq!(v["tensor_count"], 27);
    assert_eq!(v["dtypes"]["F32"], 27);
    assert_eq!(v["loadable"], true);
    assert_eq!(v["shards"][0]["file"], "model.safetensors");
    assert!(v["resources"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r == "config.json"));
    assert!(v["resources"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r == "tokenizer.json"));

    let human = run(&["inspect", hf_dir.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("Format: hf-dir"), "{text}");
    assert!(text.contains("Architecture: qwen2"), "{text}");
    assert!(text.contains("Tensors: 27"), "{text}");
    assert!(text.contains("Loadable: yes"), "{text}");
}

#[test]
fn cli_inspect_run_info_tokenize_hf_dir_and_gguf_parity() {
    let (gguf_path, hf_dir) = build_fixture("e2e");
    assert_inspect(&hf_dir);

    // Inspect GGUF too.
    let gg_out = run(&["inspect", gguf_path.to_str().unwrap(), "--json"]);
    let gg_v: Json = serde_json::from_slice(&gg_out.stdout).unwrap();
    assert_eq!(gg_v["format"], "gguf");
    assert_eq!(gg_v["architecture"], "qwen2");
    assert_eq!(gg_v["tensor_count"], 27);
    assert_eq!(gg_v["loadable"], true);

    // `loki info` accepts the HF directory and reports format + warnings.
    let info = run(&[
        "--device",
        "cpu",
        "--gpu-layers",
        "0",
        "info",
        hf_dir.to_str().unwrap(),
    ]);
    let info_v: Json = serde_json::from_slice(&info.stdout).unwrap();
    assert_eq!(info_v["format"], "hf-dir");
    assert_eq!(info_v["architecture"], "qwen2");
    assert_eq!(info_v["warnings"], json!([]));
    let info_gg = run(&[
        "--device",
        "cpu",
        "--gpu-layers",
        "0",
        "info",
        gguf_path.to_str().unwrap(),
    ]);
    let info_gg_v: Json = serde_json::from_slice(&info_gg.stdout).unwrap();
    assert_eq!(info_gg_v["format"], "gguf");
    assert_eq!(info_gg_v["warnings"], json!([]));

    // `loki tokenize` on the HF directory.
    let tok = run(&["tokenize", hf_dir.to_str().unwrap(), "hello", "--json"]);
    let tok_v: Json = serde_json::from_slice(&tok.stdout).unwrap();
    let ids: Vec<u32> = tok_v["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(ids, vec![104, 101, 108, 108, 111]);
    let tok_gg = run(&["tokenize", gguf_path.to_str().unwrap(), "hello", "--json"]);
    assert_eq!(tok.stdout, tok_gg.stdout);

    // `loki run` produces identical stdout on HF dir and GGUF.
    let run_args = |model: &str| {
        vec![
            "--device".to_string(),
            "cpu".to_string(),
            "--gpu-layers".to_string(),
            "0".to_string(),
            "run".to_string(),
            model.to_string(),
            "--prompt".to_string(),
            "hello".to_string(),
            "--max-tokens".to_string(),
            "4".to_string(),
            "--greedy".to_string(),
        ]
    };
    let hf_args = run_args(hf_dir.to_str().unwrap());
    let hf_args_ref: Vec<&str> = hf_args.iter().map(String::as_str).collect();
    let run_hf = run(&hf_args_ref);
    let gg_args = run_args(gguf_path.to_str().unwrap());
    let gg_args_ref: Vec<&str> = gg_args.iter().map(String::as_str).collect();
    let run_gg = run(&gg_args_ref);
    assert_eq!(run_hf.stdout, run_gg.stdout);
    let stderr_hf = String::from_utf8_lossy(&run_hf.stderr);
    assert!(stderr_hf.contains("Loading"), "{stderr_hf}");

    // `loki run` works with a relative directory argument via `--models-dir`.
    let root = hf_dir.parent().unwrap();
    let out_rel = Command::new(loki_bin())
        .current_dir(root)
        .args([
            "--device",
            "cpu",
            "--gpu-layers",
            "0",
            "inspect",
            "hf",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out_rel.status.success(), "{:?}", out_rel);
    let rel_v: Json = serde_json::from_slice(&out_rel.stdout).unwrap();
    assert_eq!(rel_v["format"], "hf-dir");

    // Missing model path fails cleanly.
    let bad = Command::new(loki_bin())
        .args(["inspect", "definitely-not-a-model-path"])
        .output()
        .unwrap();
    assert!(!bad.status.success());

    let _ = fs::remove_dir_all(hf_dir.parent().unwrap());
}

#[test]
fn cli_max_materialize_flag_is_accepted_for_dense_zero_copy() {
    let (gguf_path, hf_dir) = build_fixture("budget");
    let out = run(&[
        "--max-materialize-mib",
        "0",
        "--device",
        "cpu",
        "--gpu-layers",
        "0",
        "info",
        hf_dir.to_str().unwrap(),
    ]);
    let v: Json = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["format"], "hf-dir");
    // Bad numeric values are rejected by clap.
    let bad = Command::new(loki_bin())
        .args([
            "--max-materialize-mib",
            "abc",
            "inspect",
            gguf_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let _ = fs::remove_dir_all(hf_dir.parent().unwrap());
}

fn take_seeded(seed: &mut usize, n: usize) -> Vec<f32> {
    let v = seeded(n, *seed);
    *seed += 1;
    v
}

fn write_moe_tokenizer_files(hf_dir: &Path) {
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
    });
    fs::write(
        hf_dir.join("tokenizer_config.json"),
        serde_json::to_vec(&tok_cfg).unwrap(),
    )
    .unwrap();
}

/// Interleaved per-expert Qwen3MoE HF directory whose expert ranges are not
/// adjacent, forcing materialization of > 1 MiB (and <= 2 MiB).
fn build_moe_materialize_fixture(tag: &str) -> (PathBuf, PathBuf, u64) {
    let root = temp_dir(tag);
    let hf_dir = root.join("hf-moe");
    fs::create_dir_all(&hf_dir).unwrap();
    const E: usize = 128;
    const L: usize = 3;
    const NH: usize = 4;
    const NKV: usize = 1;
    const HD: usize = 32;
    const FFE: usize = 64;
    const NE: usize = 4;
    const V: usize = 259;
    let cfg = json!({
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "_name_or_path": "tiny-cli-moe",
        "hidden_size": E,
        "intermediate_size": E,
        "moe_intermediate_size": FFE,
        "num_hidden_layers": L,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "vocab_size": V,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "bos_token_id": null,
        "eos_token_id": 256,
        "pad_token_id": null,
        "num_experts": NE,
        "num_experts_per_tok": 2,
        "norm_topk_prob": true,
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();
    write_moe_tokenizer_files(&hf_dir);

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut seed = 1usize;
    tensors.push((
        "model.embed_tokens.weight".into(),
        vec![V as u64, E as u64],
        take_seeded(&mut seed, E * V),
    ));
    tensors.push((
        "model.norm.weight".into(),
        vec![E as u64],
        norm_vals(E, seed),
    ));
    seed += 1;
    tensors.push((
        "lm_head.weight".into(),
        vec![V as u64, E as u64],
        take_seeded(&mut seed, E * V),
    ));
    let q_dim = NH * HD;
    let kv_dim = NKV * HD;
    for l in 0..L {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        tensors.push((
            p("input_layernorm.weight"),
            vec![E as u64],
            norm_vals(E, seed),
        ));
        seed += 1;
        tensors.push((
            p("post_attention_layernorm.weight"),
            vec![E as u64],
            norm_vals(E, seed),
        ));
        seed += 1;
        tensors.push((
            p("self_attn.q_proj.weight"),
            vec![q_dim as u64, E as u64],
            take_seeded(&mut seed, q_dim * E),
        ));
        tensors.push((
            p("self_attn.k_proj.weight"),
            vec![kv_dim as u64, E as u64],
            take_seeded(&mut seed, kv_dim * E),
        ));
        tensors.push((
            p("self_attn.v_proj.weight"),
            vec![kv_dim as u64, E as u64],
            take_seeded(&mut seed, kv_dim * E),
        ));
        tensors.push((
            p("self_attn.o_proj.weight"),
            vec![E as u64, q_dim as u64],
            take_seeded(&mut seed, E * q_dim),
        ));
        tensors.push((
            p("mlp.gate.weight"),
            vec![NE as u64, E as u64],
            take_seeded(&mut seed, NE * E),
        ));
        // Interleave gate/up/down per expert so expert ranges are not adjacent.
        for e in 0..NE {
            let ep = |s: &str| format!("model.layers.{l}.mlp.experts.{e}.{s}");
            tensors.push((
                ep("gate_proj.weight"),
                vec![FFE as u64, E as u64],
                take_seeded(&mut seed, FFE * E),
            ));
            tensors.push((
                ep("up_proj.weight"),
                vec![FFE as u64, E as u64],
                take_seeded(&mut seed, FFE * E),
            ));
            tensors.push((
                ep("down_proj.weight"),
                vec![E as u64, FFE as u64],
                take_seeded(&mut seed, E * FFE),
            ));
        }
    }
    let mut data = Vec::new();
    let mut header = serde_json::Map::new();
    for (name, shape, vals) in &tensors {
        let bytes = f32_bytes(vals);
        let begin = data.len() as u64;
        data.extend_from_slice(&bytes);
        let end = data.len() as u64;
        header.insert(
            name.clone(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [begin, end]}),
        );
    }
    let json_header = serde_json::to_string(&Json::Object(header)).unwrap();
    let mut st = Vec::new();
    st.extend_from_slice(&(json_header.len() as u64).to_le_bytes());
    st.extend_from_slice(json_header.as_bytes());
    st.extend_from_slice(&data);
    fs::write(hf_dir.join("model.safetensors"), st).unwrap();
    let needed = (L * 3 * NE * FFE * E * 4) as u64;
    (root, hf_dir, needed)
}

#[test]
fn cli_materialization_budget_enforced_for_interleaved_moe() {
    let (root, hf_dir, needed) = build_moe_materialize_fixture("moe-budget");
    assert!(
        needed > 1024 * 1024 && needed <= 2 * 1024 * 1024,
        "needed={needed}"
    );
    let model = hf_dir.to_str().unwrap();

    // A 1 MiB budget is smaller than the required materialization.
    let over = Command::new(loki_bin())
        .args([
            "--max-materialize-mib",
            "1",
            "--device",
            "cpu",
            "--gpu-layers",
            "0",
            "info",
            model,
        ])
        .output()
        .unwrap();
    assert!(!over.status.success(), "1 MiB budget unexpectedly accepted");
    let err = String::from_utf8_lossy(&over.stderr);
    assert!(
        err.contains("materialization of") && err.contains("--max-materialize-mib"),
        "{err}"
    );
    assert!(err.contains("loki convert <src> -o model.gguf"), "{err}");

    // `run` enforces the same budget and emits no generation output.
    let over_run = Command::new(loki_bin())
        .args([
            "--max-materialize-mib",
            "1",
            "--device",
            "cpu",
            "--gpu-layers",
            "0",
            "run",
            model,
            "--prompt",
            "hello",
            "--max-tokens",
            "2",
            "--greedy",
        ])
        .output()
        .unwrap();
    assert!(!over_run.status.success());
    assert!(
        over_run.stdout.is_empty(),
        "rejected run must not emit output: {}",
        String::from_utf8_lossy(&over_run.stdout)
    );

    // 2 MiB covers the ~1.125 MiB materialization: info and run succeed.
    let ok = run(&[
        "--max-materialize-mib",
        "2",
        "--device",
        "cpu",
        "--gpu-layers",
        "0",
        "info",
        model,
    ]);
    let v: Json = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(v["format"], "hf-dir");
    assert_eq!(v["architecture"], "qwen3moe");
    assert_eq!(v["n_expert"], 4);
    let run_ok = run(&[
        "--max-materialize-mib",
        "2",
        "--device",
        "cpu",
        "--gpu-layers",
        "0",
        "run",
        model,
        "--prompt",
        "hello",
        "--max-tokens",
        "2",
        "--greedy",
    ]);
    assert!(run_ok.status.success());

    // 0 MiB rejects any materialization.
    let zero = Command::new(loki_bin())
        .args([
            "--max-materialize-mib",
            "0",
            "--device",
            "cpu",
            "--gpu-layers",
            "0",
            "info",
            model,
        ])
        .output()
        .unwrap();
    assert!(!zero.status.success());

    // Overflowing MiB values are rejected by the parser, never wrapped.
    for huge in [
        "18446744073709551615",
        "18014398509481984",
        "17592186044416",
    ] {
        let out = Command::new(loki_bin())
            .args(["--max-materialize-mib", huge, "inspect", model])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{huge} unexpectedly accepted");
        let msg = String::from_utf8_lossy(&out.stderr);
        assert!(msg.contains("too large"), "{huge}: {msg}");
    }

    let _ = fs::remove_dir_all(&root);
}

// ---------------------------------------------------------------------------
// PyTorch .bin, convert and inspect-only CLI tests
// ---------------------------------------------------------------------------

fn crc32_simple(bytes: &[u8]) -> u32 {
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

/// One raw-deflate final stored block (BTYPE=00); used to build tiny deflated
/// ZIP fixtures without a compression dependency in the CLI test crate.
fn deflate_stored_block(data: &[u8]) -> Vec<u8> {
    assert!(data.len() <= u16::MAX as usize);
    let mut out = Vec::with_capacity(data.len() + 5);
    out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    let len = data.len() as u16;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&(!len).to_le_bytes());
    out.extend_from_slice(data);
    out
}

/// Minimal ZIP writer for CLI fixtures (stored, or raw-deflate stored blocks).
fn zip_entries(entries: &[(String, Vec<u8>)], deflate: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in entries {
        let off = out.len() as u32;
        let crc = crc32_simple(data);
        let n = data.len() as u32;
        let (method, payload): (u16, Vec<u8>) = if deflate {
            (8, deflate_stored_block(data))
        } else {
            (0, data.clone())
        };
        let comp = payload.len() as u32;
        out.extend_from_slice(&0x04034b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&comp.to_le_bytes());
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&payload);

        central.extend_from_slice(&0x02014b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&method.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&comp.to_le_bytes());
        central.extend_from_slice(&n.to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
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

fn pickle_unicode(out: &mut Vec<u8>, s: &str) {
    out.push(b'X');
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn pickle_int(out: &mut Vec<u8>, v: i64) {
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

fn pickle_tuple(out: &mut Vec<u8>, vals: &[i64]) {
    if vals.is_empty() {
        out.push(b')');
    } else {
        out.push(b'(');
        for &v in vals {
            pickle_int(out, v);
        }
        out.push(b't');
    }
}

/// Re-encode the fixture's `model.safetensors` tensors as a PyTorch zip
/// checkpoint in `out_path` (F32 -> FloatStorage, protocol-2 pickle).
fn write_torch_bin_from_fixture(dir: &Path, out_path: &Path) {
    write_torch_bin_from_fixture_ex(dir, out_path, false);
}

fn write_torch_bin_from_fixture_ex(dir: &Path, out_path: &Path, deflate: bool) {
    let st = fs::read(dir.join("model.safetensors")).unwrap();
    let hlen = u64::from_le_bytes(st[..8].try_into().unwrap()) as usize;
    let header: Json = serde_json::from_slice(&st[8..8 + hlen]).unwrap();
    let data = &st[8 + hlen..];
    let mut tensors: Vec<(String, Vec<i64>, Vec<u8>)> = Vec::new();
    for (name, v) in header.as_object().unwrap() {
        if name == "__metadata__" {
            continue;
        }
        assert_eq!(v["dtype"], "F32");
        let shape: Vec<i64> = v["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_i64().unwrap())
            .collect();
        let begin = v["data_offsets"][0].as_u64().unwrap() as usize;
        let end = v["data_offsets"][1].as_u64().unwrap() as usize;
        tensors.push((name.clone(), shape, data[begin..end].to_vec()));
    }
    let mut pkl = vec![0x80, 0x02];
    pkl.extend_from_slice(b"ccollections\nOrderedDict\nq\x00)Rq\x01(");
    let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
    for (i, (name, shape, bytes)) in tensors.iter().enumerate() {
        pickle_unicode(&mut pkl, name);
        pkl.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        pickle_unicode(&mut pkl, "storage");
        pkl.extend_from_slice(b"ctorch\nFloatStorage\n");
        pickle_unicode(&mut pkl, &i.to_string());
        pickle_unicode(&mut pkl, "cpu");
        pickle_int(&mut pkl, (bytes.len() / 4) as i64);
        pkl.extend_from_slice(b"tQ");
        pickle_int(&mut pkl, 0);
        pickle_tuple(&mut pkl, shape);
        let mut stride = vec![1i64; shape.len()];
        let mut acc = 1i64;
        for d in (0..shape.len()).rev() {
            stride[d] = acc;
            acc *= shape[d];
        }
        pickle_tuple(&mut pkl, &stride);
        pkl.extend_from_slice(b"\x89ccollections\nOrderedDict\n)R");
        pkl.extend_from_slice(b"tR");
        entries.push((format!("archive/data/{i}"), bytes.clone()));
    }
    pkl.extend_from_slice(b"u.");
    // Build entries with data.pkl first, then version/byteorder/data.
    let mut all = vec![
        ("archive/data.pkl".to_string(), pkl),
        ("archive/version".to_string(), b"3\n".to_vec()),
        ("archive/byteorder".to_string(), b"little".to_vec()),
    ];
    all.extend(entries);
    fs::write(out_path, zip_entries(&all, deflate)).unwrap();
}

#[test]
fn cli_torch_bin_inspect_info_and_run_parity() {
    let (gguf_path, hf_dir) = build_fixture("torch-cli");
    let root = hf_dir.parent().unwrap();
    let torch_dir = root.join("torch-dir");
    fs::create_dir_all(&torch_dir).unwrap();
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::copy(hf_dir.join(f), torch_dir.join(f)).unwrap();
    }
    write_torch_bin_from_fixture(&hf_dir, &torch_dir.join("pytorch_model.bin"));

    // inspect: HF dir with PyTorch zip weights.
    let out = run(&["inspect", torch_dir.to_str().unwrap(), "--json"]);
    let v: Json = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["format"], "hf-dir");
    assert_eq!(v["container"], "torch_bin");
    assert_eq!(v["architecture"], "qwen2");
    assert_eq!(v["tensor_count"], 27);
    assert_eq!(v["dtypes"]["F32"], 27);
    assert_eq!(v["loadable"], true);
    assert_eq!(v["shards"][0]["file"], "pytorch_model.bin");
    let human = run(&["inspect", torch_dir.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("Format: hf-dir (torch_bin)"), "{text}");
    assert!(text.contains("Tensors: 27"), "{text}");
    assert!(text.contains("Loadable: yes"), "{text}");

    // info reports format + source warnings (none) and source_format tag.
    let info = run(&[
        "--device",
        "cpu",
        "--gpu-layers",
        "0",
        "info",
        torch_dir.to_str().unwrap(),
    ]);
    let info_v: Json = serde_json::from_slice(&info.stdout).unwrap();
    assert_eq!(info_v["format"], "hf-dir");
    assert_eq!(info_v["architecture"], "qwen2");
    assert_eq!(info_v["warnings"], json!([]));

    // run parity against the equivalent GGUF.
    let run_args = |model: &str| {
        vec![
            "--device".to_string(),
            "cpu".to_string(),
            "--gpu-layers".to_string(),
            "0".to_string(),
            "run".to_string(),
            model.to_string(),
            "--prompt".to_string(),
            "hello".to_string(),
            "--max-tokens".to_string(),
            "4".to_string(),
            "--greedy".to_string(),
        ]
    };
    let t_args = run_args(torch_dir.to_str().unwrap());
    let t_ref: Vec<&str> = t_args.iter().map(String::as_str).collect();
    let run_torch = run(&t_ref);
    let g_args = run_args(gguf_path.to_str().unwrap());
    let g_ref: Vec<&str> = g_args.iter().map(String::as_str).collect();
    let run_gg = run(&g_ref);
    assert_eq!(run_torch.stdout, run_gg.stdout);
    assert!(!run_torch.stdout.is_empty());
    let _ = fs::remove_dir_all(root);
}

#[test]
fn cli_convert_hf_dir_to_gguf_and_run_parity() {
    let (gguf_path, hf_dir) = build_fixture("convert-cli");
    let root = hf_dir.parent().unwrap();
    let model = hf_dir.to_str().unwrap();
    let out = root.join("converted.gguf");
    let out_str = out.to_str().unwrap();

    let conv = run(&["convert", model, "-o", out_str]);
    let err = String::from_utf8_lossy(&conv.stderr);
    assert!(err.contains("Converting"), "{err}");
    assert!(err.contains("tensor 27/27"), "{err}");
    assert!(err.contains("Done in"), "{err}");
    assert!(err.contains("Wrote"), "{err}");
    assert!(
        err.contains("27 tensors (27 copied, 0 converted, 0 fallback"),
        "{err}"
    );
    let preflight_line = err
        .lines()
        .find(|l| l.contains("convert: preflight:"))
        .expect("preflight line");
    let after = preflight_line
        .split("estimated output ")
        .nth(1)
        .expect("estimated output in preflight");
    let estimated: u64 = after
        .split(' ')
        .next()
        .unwrap()
        .parse()
        .expect("numeric estimated bytes");
    assert_eq!(
        estimated,
        fs::metadata(&out).unwrap().len(),
        "preflight estimate must equal the written GGUF size: {preflight_line}"
    );
    assert!(err.find("convert: preflight:").unwrap() < err.find("tensor 1/").unwrap());
    assert!(out.is_file());
    let leftover_partials = |root: &Path| -> Vec<String> {
        let mut v: Vec<String> = fs::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .filter(|n| n.ends_with(".partial"))
            .collect();
        v.sort();
        v
    };
    assert!(
        leftover_partials(root).is_empty(),
        "{:?}",
        leftover_partials(root)
    );

    let rep = run(&["inspect", out_str, "--json"]);
    let rv: Json = serde_json::from_slice(&rep.stdout).unwrap();
    assert_eq!(rv["format"], "gguf");
    assert_eq!(rv["container"], "gguf");
    assert_eq!(rv["architecture"], "qwen2");
    assert_eq!(rv["tensor_count"], 27);
    assert_eq!(rv["loadable"], true);

    // Converted copy GGUF produces byte-identical greedy output to the source.
    let run_args = |model: &str| {
        vec![
            "--device".to_string(),
            "cpu".to_string(),
            "--gpu-layers".to_string(),
            "0".to_string(),
            "run".to_string(),
            model.to_string(),
            "--prompt".to_string(),
            "hello".to_string(),
            "--max-tokens".to_string(),
            "4".to_string(),
            "--greedy".to_string(),
        ]
    };
    let c_args = run_args(out_str);
    let c_ref: Vec<&str> = c_args.iter().map(String::as_str).collect();
    let run_c = run(&c_ref);
    let g_args = run_args(gguf_path.to_str().unwrap());
    let g_ref: Vec<&str> = g_args.iter().map(String::as_str).collect();
    let run_g = run(&g_ref);
    assert_eq!(run_c.stdout, run_g.stdout);
    assert!(!run_c.stdout.is_empty());

    // Overwrite refused without --force; accepted with --force.
    let before = fs::read(&out).unwrap();
    let again = Command::new(loki_bin())
        .args(["convert", model, "-o", out_str])
        .output()
        .unwrap();
    assert!(!again.status.success());
    let msg = String::from_utf8_lossy(&again.stderr);
    assert!(
        msg.contains("already exists") && msg.contains("--force"),
        "{msg}"
    );
    assert_eq!(fs::read(&out).unwrap(), before);

    let forced = run(&["convert", model, "-o", out_str, "--force", "--quant", "f16"]);
    let ferr = String::from_utf8_lossy(&forced.stderr);
    assert!(ferr.contains("quant: f16"), "{ferr}");
    assert!(
        ferr.contains("15 converted") || ferr.contains("27 converted"),
        "{ferr}"
    );
    assert!(ferr.contains("Wrote"), "{ferr}");
    let rep = run(&["inspect", out_str, "--json"]);
    let rv: Json = serde_json::from_slice(&rep.stdout).unwrap();
    assert_eq!(rv["dtypes"]["f16"], 27, "{rv}");
    assert_eq!(rv["loadable"], true);
    let run_f16 = run(&c_ref);
    assert!(!run_f16.stdout.is_empty());

    // q8_0 with row-size fallbacks (tiny fixture rows are 16/32 elements).
    let out_q8 = root.join("converted-q8_0.gguf");
    let conv_q8 = run(&[
        "convert",
        model,
        "-o",
        out_q8.to_str().unwrap(),
        "--quant",
        "q8_0",
    ]);
    let qerr = String::from_utf8_lossy(&conv_q8.stderr);
    assert!(
        qerr.contains("fallback: blk.0.attn_k.bias requested q8_0 -> f32"),
        "{qerr}"
    );
    assert!(qerr.contains("Done in"), "{qerr}");
    let rep = run(&["inspect", out_q8.to_str().unwrap(), "--json"]);
    let rv: Json = serde_json::from_slice(&rep.stdout).unwrap();
    assert_eq!(rv["loadable"], true);
    assert!(rv["dtypes"]["q8_0"].as_u64().unwrap() > 0, "{rv}");
    assert!(rv["dtypes"]["f32"].as_u64().unwrap() > 0, "{rv}");

    // GGUF input, invalid quant, invalid --to and missing output dir errors.
    let bad_gguf = Command::new(loki_bin())
        .args([
            "convert",
            gguf_path.to_str().unwrap(),
            "-o",
            root.join("x.gguf").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_gguf.status.success());
    let msg = String::from_utf8_lossy(&bad_gguf.stderr);
    assert!(
        msg.contains("already a GGUF") && msg.contains("loki quantize"),
        "{msg}"
    );
    let bad_quant = Command::new(loki_bin())
        .args([
            "convert",
            model,
            "-o",
            root.join("x.gguf").to_str().unwrap(),
            "--quant",
            "bogus",
        ])
        .output()
        .unwrap();
    assert!(!bad_quant.status.success());
    assert!(String::from_utf8_lossy(&bad_quant.stderr).contains("unknown conversion target"));
    let bad_to = Command::new(loki_bin())
        .args([
            "convert",
            model,
            "-o",
            root.join("x.gguf").to_str().unwrap(),
            "--to",
            "safetensors",
        ])
        .output()
        .unwrap();
    assert!(!bad_to.status.success());
    assert!(String::from_utf8_lossy(&bad_to.stderr).contains("only 'gguf'"));
    let bad_dir = Command::new(loki_bin())
        .args([
            "convert",
            model,
            "-o",
            root.join("no-such-dir").join("x.gguf").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_dir.status.success());
    assert!(!root.join("x.gguf").exists());

    // Concurrent-safe unique temp files: successful conversions leave no
    // *.partial files behind (previous crash leftovers with old fixed names
    // are not touched, and no pre-delete of an existing target happens on
    // failure).
    let _ = run(&["convert", model, "-o", out_str, "--force"]);
    assert!(
        leftover_partials(root).is_empty(),
        "{:?}",
        leftover_partials(root)
    );

    let _ = fs::remove_dir_all(root);
}

#[test]
fn cli_convert_respects_materialize_budget_for_deflated_torch() {
    let (_gguf_path, hf_dir) = build_fixture("convert-cli-budget");
    let root = hf_dir.parent().unwrap();
    let torch_dir = root.join("torch-deflate");
    fs::create_dir_all(&torch_dir).unwrap();
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        fs::copy(hf_dir.join(f), torch_dir.join(f)).unwrap();
    }
    write_torch_bin_from_fixture_ex(&hf_dir, &torch_dir.join("pytorch_model.bin"), true);
    let torch = torch_dir.to_str().unwrap();
    let out = root.join("deflated.gguf");
    let out_s = out.to_str().unwrap();

    // Metadata-only inspect works on the deflated archive without payloads.
    let ins = run(&["inspect", torch, "--json"]);
    let v: Json = serde_json::from_slice(&ins.stdout).unwrap();
    assert_eq!(v["container"], "torch_bin");
    assert_eq!(v["tensor_count"], 27);
    assert_eq!(v["loadable"], true);

    // Budget 0 rejects before decompression and writes no output/temp file.
    let fail = Command::new(loki_bin())
        .args(["--max-materialize-mib", "0", "convert", torch, "-o", out_s])
        .output()
        .unwrap();
    assert!(!fail.status.success());
    let msg = String::from_utf8_lossy(&fail.stderr);
    assert!(
        msg.contains("materialization of") && msg.contains("--max-materialize-mib"),
        "{msg}"
    );
    assert!(!out.exists());
    assert!(!root.join("deflated.gguf.0.0.0.partial").exists());

    // 1 MiB budget covers the tiny fixture: conversion succeeds and removes
    // its unique temporary file.
    let ok = run(&["--max-materialize-mib", "1", "convert", torch, "-o", out_s]);
    let err = String::from_utf8_lossy(&ok.stderr);
    assert!(err.contains("Done in") && err.contains("Wrote"), "{err}");
    assert!(out.is_file());
    let v: Json = serde_json::from_slice(&run(&["inspect", out_s, "--json"]).stdout).unwrap();
    assert_eq!(v["loadable"], true);
    assert_eq!(v["tensor_count"], 27);

    // Force + budget 0 on an existing target fails and preserves the old file
    // (no pre-delete on failure).
    let before = fs::read(&out).unwrap();
    let fail2 = Command::new(loki_bin())
        .args([
            "--max-materialize-mib",
            "0",
            "convert",
            torch,
            "-o",
            out_s,
            "--force",
        ])
        .output()
        .unwrap();
    assert!(!fail2.status.success());
    assert_eq!(fs::read(&out).unwrap(), before);

    let _ = fs::remove_dir_all(root);
}

#[test]
fn cli_inspect_legacy_ggml_and_onnx_inspect_only() {
    let root = temp_dir("inspect-only");

    // Minimal valid legacy ggjt v3 header: 1 tensor, 1 vocab entry.
    let mut ggml = Vec::new();
    ggml.extend_from_slice(b"tjgg");
    ggml.extend_from_slice(&3u32.to_le_bytes());
    for x in [1u32, 8, 4, 2, 1, 4, 1] {
        ggml.extend_from_slice(&x.to_le_bytes()); // n_vocab..ftype (mostly_f16)
    }
    ggml.extend_from_slice(&2u32.to_le_bytes());
    ggml.extend_from_slice(b"hi");
    ggml.extend_from_slice(&0.0f32.to_le_bytes());
    ggml.extend_from_slice(&2u32.to_le_bytes()); // n_dims
    ggml.extend_from_slice(&5u32.to_le_bytes()); // name_len
    ggml.extend_from_slice(&0u32.to_le_bytes()); // F32
    ggml.extend_from_slice(&2u32.to_le_bytes());
    ggml.extend_from_slice(&2u32.to_le_bytes());
    ggml.extend_from_slice(b"layer");
    while ggml.len() % 32 != 0 {
        ggml.push(0);
    }
    ggml.extend_from_slice(&[0u8; 16]);
    let ggml_path = root.join("old.ggml");
    fs::write(&ggml_path, ggml).unwrap();
    let out = run(&["inspect", ggml_path.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Format: ggml_legacy (ggjt-v3)"), "{text}");
    assert!(text.contains("Architecture: llama"), "{text}");
    assert!(text.contains("Tensors: 1 (4 params, 16 bytes)"), "{text}");
    assert!(text.contains("Loadable: no"), "{text}");
    assert!(text.contains("convert to GGUF"), "{text}");
    let json_out = run(&["inspect", ggml_path.to_str().unwrap(), "--json"]);
    let v: Json = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["format"], "ggml_legacy");
    assert_eq!(v["loadable"], false);
    assert_eq!(v["dtypes"]["f32"], 1);
    let failed_run = Command::new(loki_bin())
        .args([
            "--device",
            "cpu",
            "--gpu-layers",
            "0",
            "info",
            ggml_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!failed_run.status.success());
    assert!(String::from_utf8_lossy(&failed_run.stderr).contains("legacy pre-GGUF"));

    // Minimal ONNX ModelProto: ir_version 8, graph with name + one input.
    fn vi(field: u64, v: u64) -> Vec<u8> {
        let mut out = vec![((field << 3) | 0) as u8];
        let mut v = v;
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
        out
    }
    fn lf(field: u64, data: &[u8]) -> Vec<u8> {
        let mut out = vec![((field << 3) | 2) as u8];
        let mut v = data.len() as u64;
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
        out.extend_from_slice(data);
        out
    }
    let mut vi_msg = lf(1, b"input_ids");
    vi_msg.extend_from_slice(&lf(2, &lf(1, &vi(1, 7))));
    let mut graph = lf(2, b"cli_graph");
    graph.extend_from_slice(&lf(11, &vi_msg));
    let mut onnx = vi(1, 8);
    onnx.extend_from_slice(&lf(2, b"cli-producer"));
    onnx.extend_from_slice(&lf(7, &graph));
    let onnx_path = root.join("model.onnx");
    fs::write(&onnx_path, onnx).unwrap();
    let out = run(&["inspect", onnx_path.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Format: onnx"), "{text}");
    assert!(text.contains("Name: cli_graph"), "{text}");
    assert!(text.contains("Loadable: no"), "{text}");
    assert!(text.contains("inspect-only"), "{text}");
    let json_out = run(&["inspect", onnx_path.to_str().unwrap(), "--json"]);
    let v: Json = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["format"], "onnx");
    assert_eq!(v["container"], "onnx");
    assert_eq!(v["loadable"], false);
    assert_eq!(
        v["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w == "ir_version: 8"),
        true
    );

    // Unknown non-loadable container reports metadata and loadable=false.
    let tfl = root.join("m.tflite");
    fs::write(&tfl, b"\x00\x00\x00\x00TFL3rest").unwrap();
    let out = run(&["inspect", tfl.to_str().unwrap(), "--json"]);
    let v: Json = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["format"], "tflite");
    assert_eq!(v["loadable"], false);

    let _ = fs::remove_dir_all(root);
}

#[test]
fn legacy_v3_ninfer_inspect_info_and_convert_cli() {
    let root = temp_dir("legacy-v3");
    let payload = vec![0u8; 32];
    let meta = json!({
        "components": {
            "text": {
                "config": {"architectures": ["SomeOtherForCausalLM"], "model_type": "some_other_arch"},
                "resources": {"tokenizer.json": "resource/text/tokenizer.json"}
            }
        },
        "objects": [
            {"id": "resource/text/tokenizer.json", "kind": "resource", "encoding": "raw_bytes_v1", "offset": 0, "bytes": 16},
            {"id": "weight/000000", "kind": "tensor", "shape": [4], "format": "fp32", "layout": "contiguous_le_v1", "offset": 16, "bytes": 16}
        ],
        "bindings": {"text/test": {"object": "weight/000000"}},
        "uses": [],
        "metadata": {"name": "cli-legacy"},
        "files": [{"path": null, "payload_bytes": payload.len() as u64}]
    });
    let json = serde_json::to_vec(&meta).unwrap();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"NINFER\0\x03");
    bytes.extend_from_slice(&(json.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&[0x5A; 16]);
    bytes.extend_from_slice(&json);
    while bytes.len() % 4096 != 0 {
        bytes.push(0);
    }
    bytes.extend_from_slice(&payload);
    let path = root.join("other.ninfer");
    fs::write(&path, &bytes).unwrap();

    // JSON inspect: legacy v3 fields, components/resources, inspect-only hint.
    let out = run(&["inspect", path.to_str().unwrap(), "--json"]);
    let v: Json = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["format"], "legacy_v3");
    assert_eq!(v["container"], "legacy_v3");
    assert_eq!(v["architecture"], "some_other_arch");
    assert_eq!(v["name"], "cli-legacy");
    assert_eq!(v["tensor_count"], 1);
    assert_eq!(v["total_params"], 4);
    assert_eq!(v["total_tensor_bytes"], 16);
    assert_eq!(v["loadable"], false);
    assert!(v["hint"].as_str().unwrap().contains("inspect-only"));
    assert_eq!(v["resources"][0], "resource/text/tokenizer.json");
    assert!(v["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap().contains("components:")));
    assert!(v["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap().contains("1 tensors + 1 resources")));

    // Human inspect output.
    let human = run(&["inspect", path.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("Format: legacy_v3"), "{text}");
    assert!(text.contains("Architecture: some_other_arch"), "{text}");
    assert!(text.contains("Loadable: no"), "{text}");

    // Unsupported legacy v3 architectures fail loading/conversion clearly.
    let info = Command::new(loki_bin())
        .args(["info", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!info.status.success());
    let err = String::from_utf8_lossy(&info.stderr);
    assert!(
        err.contains("some_other_arch") && err.contains("inspect-only"),
        "{err}"
    );
    let out_gguf = root.join("out.gguf");
    let conv = Command::new(loki_bin())
        .args([
            "convert",
            path.to_str().unwrap(),
            "-o",
            out_gguf.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!conv.status.success());
    let err = String::from_utf8_lossy(&conv.stderr);
    assert!(
        err.contains("some_other_arch") && err.contains("inspect-only"),
        "{err}"
    );
    assert!(!out_gguf.exists());
    let _ = fs::remove_dir_all(root);
}

fn write_split_gguf(single: &Path, out_dir: &Path, prefix: &str, count: usize) -> Vec<PathBuf> {
    fs::create_dir_all(out_dir).unwrap();
    let g = loki::gguf::GgufFile::open(single).unwrap();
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
fn cli_split_gguf_inspect_run_info_tokenize_and_convert() {
    let (gguf_path, _hf_dir) = build_fixture("split-cli");
    let root = gguf_path.parent().unwrap().to_path_buf();
    let split_dir = root.join("split");
    let paths = write_split_gguf(&gguf_path, &split_dir, "tiny-cli", 3);
    let shard_bytes_sum: u64 = paths.iter().map(|p| fs::metadata(p).unwrap().len()).sum();

    let single_out = run(&["inspect", gguf_path.to_str().unwrap(), "--json"]);
    let single_v: Json = serde_json::from_slice(&single_out.stdout).unwrap();
    assert_eq!(single_v["container"], "gguf");
    assert_eq!(single_v["shards"].as_array().unwrap().len(), 1);

    for target in [
        paths[0].as_path(),
        paths[1].as_path(),
        paths[2].as_path(),
        split_dir.as_path(),
    ] {
        let out = run(&["inspect", target.to_str().unwrap(), "--json"]);
        let v: Json = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["format"], "gguf", "{}", target.display());
        assert_eq!(v["container"], "gguf-sharded", "{}", target.display());
        assert_eq!(v["architecture"], "qwen2");
        assert_eq!(v["name"], "tiny-cli");
        assert_eq!(v["tensor_count"], 27);
        assert_eq!(v["total_tensor_bytes"], single_v["total_tensor_bytes"]);
        assert_eq!(v["total_params"], single_v["total_params"]);
        assert_eq!(v["dtypes"], single_v["dtypes"]);
        assert_eq!(v["loadable"], true);
        assert!(v["hint"].is_null());
        let shards = v["shards"].as_array().unwrap();
        assert_eq!(shards.len(), 3);
        assert_eq!(
            shards
                .iter()
                .map(|s| s["bytes"].as_u64().unwrap())
                .sum::<u64>(),
            shard_bytes_sum
        );
        assert_eq!(
            shards
                .iter()
                .map(|s| s["tensors"].as_u64().unwrap())
                .sum::<u64>(),
            27
        );
        assert_eq!(
            shards[0]["file"].as_str().unwrap(),
            "tiny-cli-00001-of-00003.gguf"
        );
        assert_eq!(
            shards[1]["file"].as_str().unwrap(),
            "tiny-cli-00002-of-00003.gguf"
        );
        assert_eq!(
            shards[2]["file"].as_str().unwrap(),
            "tiny-cli-00003-of-00003.gguf"
        );
        for (i, shard) in shards.iter().enumerate() {
            assert_eq!(
                shard["bytes"].as_u64().unwrap(),
                fs::metadata(&paths[i]).unwrap().len()
            );
        }
    }

    // Human-readable inspect shows the shard list and sharded container.
    let human = run(&["inspect", paths[1].to_str().unwrap()]);
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("Format: gguf (gguf-sharded)"), "{text}");
    assert!(text.contains("Tensors: 27"), "{text}");
    assert!(
        text.contains("Shards: tiny-cli-00001-of-00003.gguf"),
        "{text}"
    );
    assert!(text.contains("tiny-cli-00003-of-00003.gguf"), "{text}");
    assert!(text.contains("Loadable: yes"), "{text}");

    // `loki info` loads the split model from a shard or the directory.
    for target in [paths[0].as_path(), split_dir.as_path()] {
        let out = run(&[
            "--device",
            "cpu",
            "--gpu-layers",
            "0",
            "info",
            target.to_str().unwrap(),
        ]);
        let v: Json = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["format"], "gguf");
        assert_eq!(v["architecture"], "qwen2");
        assert_eq!(v["file_bytes"], shard_bytes_sum);
    }

    // Tokenization parity.
    let single_tok = run(&["tokenize", gguf_path.to_str().unwrap(), "hello", "--json"]);
    let split_tok = run(&["tokenize", paths[2].to_str().unwrap(), "hello", "--json"]);
    assert_eq!(single_tok.stdout, split_tok.stdout);

    // Generation parity across single GGUF, a split shard and the shard dir.
    let run_args = |model: &str| {
        vec![
            "--device".to_string(),
            "cpu".to_string(),
            "--gpu-layers".to_string(),
            "0".to_string(),
            "run".to_string(),
            model.to_string(),
            "--prompt".to_string(),
            "hello".to_string(),
            "--max-tokens".to_string(),
            "4".to_string(),
            "--greedy".to_string(),
        ]
    };
    let call_run = |model: &Path| {
        let args = run_args(model.to_str().unwrap());
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        run(&refs)
    };
    let single_run = call_run(&gguf_path);
    let single_text = String::from_utf8_lossy(&single_run.stdout).to_string();
    for target in [&paths[0], &paths[2], &split_dir] {
        let out = call_run(target);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            single_text,
            "{}",
            target.display()
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("Loading"), "{stderr}");
    }

    // `loki convert` merges a split shard set (from directory or any part)
    // into a single canonical GGUF with identical tensors and behavior.
    let merged = root.join("merged.gguf");
    let conv = run(&[
        "convert",
        split_dir.to_str().unwrap(),
        "-o",
        merged.to_str().unwrap(),
    ]);
    let conv_err = String::from_utf8_lossy(&conv.stderr);
    assert!(conv_err.contains("Done in"), "{conv_err}");
    let merged_inspect = run(&["inspect", merged.to_str().unwrap(), "--json"]);
    let mv: Json = serde_json::from_slice(&merged_inspect.stdout).unwrap();
    assert_eq!(mv["format"], "gguf");
    assert_eq!(mv["container"], "gguf");
    assert_eq!(mv["architecture"], "qwen2");
    assert_eq!(mv["tensor_count"], 27);
    assert_eq!(mv["total_tensor_bytes"], single_v["total_tensor_bytes"]);
    assert_eq!(mv["dtypes"], single_v["dtypes"]);
    assert_eq!(mv["loadable"], true);
    assert_eq!(mv["shards"].as_array().unwrap().len(), 1);
    let merged_run = call_run(&merged);
    assert_eq!(
        String::from_utf8_lossy(&merged_run.stdout),
        single_text,
        "converted split GGUF must generate identically"
    );

    // Convert from a mid-chain shard path with a quantization target.
    let merged_q = root.join("merged-q8.gguf");
    let conv_q = run(&[
        "convert",
        paths[2].to_str().unwrap(),
        "-o",
        merged_q.to_str().unwrap(),
        "--quant",
        "q8_0",
    ]);
    assert!(String::from_utf8_lossy(&conv_q.stderr).contains("Done in"));
    let qv: Json =
        serde_json::from_slice(&run(&["inspect", merged_q.to_str().unwrap(), "--json"]).stdout)
            .unwrap();
    assert_eq!(qv["container"], "gguf");
    assert_eq!(qv["tensor_count"], 27);
    assert_eq!(qv["loadable"], true);

    // Bare relative shard filenames from inside the shard directory (cwd):
    // inspect, info, run and convert must all resolve siblings correctly.
    let bare1 = paths[0].file_name().unwrap().to_str().unwrap().to_string();
    let bare2 = paths[1].file_name().unwrap().to_str().unwrap().to_string();
    let bare3 = paths[2].file_name().unwrap().to_str().unwrap().to_string();
    let run_in_split_dir = |args: &[&str]| {
        Command::new(loki_bin())
            .current_dir(&split_dir)
            .args(args)
            .output()
            .unwrap()
    };
    let out = run_in_split_dir(&["inspect", &bare1, "--json"]);
    assert!(
        out.status.success(),
        "bare inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bv: Json = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(bv["format"], "gguf");
    assert_eq!(bv["container"], "gguf-sharded");
    assert_eq!(bv["architecture"], "qwen2");
    assert_eq!(bv["tensor_count"], 27);
    assert_eq!(bv["total_tensor_bytes"], single_v["total_tensor_bytes"]);
    assert_eq!(bv["shards"].as_array().unwrap().len(), 3);
    let out = run_in_split_dir(&["--device", "cpu", "--gpu-layers", "0", "info", &bare2]);
    assert!(
        out.status.success(),
        "bare info failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let biv: Json = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(biv["format"], "gguf");
    assert_eq!(biv["file_bytes"], shard_bytes_sum);
    let out = run_in_split_dir(&[
        "--device",
        "cpu",
        "--gpu-layers",
        "0",
        "run",
        &bare2,
        "--prompt",
        "hello",
        "--max-tokens",
        "4",
        "--greedy",
    ]);
    assert!(
        out.status.success(),
        "bare run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), single_text);
    let out = run_in_split_dir(&["convert", &bare3, "-o", "bare-merged.gguf"]);
    assert!(
        out.status.success(),
        "bare convert failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("Done in"));
    let bare_merged = split_dir.join("bare-merged.gguf");
    assert!(bare_merged.is_file());
    let bmv: Json =
        serde_json::from_slice(&run(&["inspect", bare_merged.to_str().unwrap(), "--json"]).stdout)
            .unwrap();
    assert_eq!(bmv["container"], "gguf");
    assert_eq!(bmv["tensor_count"], 27);
    fs::remove_file(&bare_merged).unwrap();

    // Missing shard: CLI inspect/run/convert report the missing shard name.
    fs::remove_file(&paths[1]).unwrap();
    for args in [
        vec!["inspect", split_dir.to_str().unwrap()],
        vec!["inspect", paths[0].to_str().unwrap()],
        vec![
            "convert",
            split_dir.to_str().unwrap(),
            "-o",
            root.join("never.gguf").to_str().unwrap(),
        ],
    ] {
        let out = Command::new(loki_bin()).args(&args).output().unwrap();
        assert!(!out.status.success(), "{args:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("missing shard"), "{args:?}: {err}");
        assert!(
            err.contains("tiny-cli-00002-of-00003.gguf"),
            "{args:?}: {err}"
        );
    }
    assert!(!root.join("never.gguf").exists());

    let _ = fs::remove_dir_all(&root);
}
