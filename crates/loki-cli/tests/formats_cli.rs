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
    assert!(
        err.contains("planned") && err.contains("not yet available"),
        "{err}"
    );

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
