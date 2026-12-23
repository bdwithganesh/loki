//! Env-gated real-checkpoint tests for GLM-5.3-Flash (`glm5-next`).
//!
//! Set `LOKI_GLM5_MODEL` to any shard (for example the metadata shard
//! `...-00001-of-00004.gguf`) or to the split model directory. Heavy forward
//! smoke generation additionally requires `LOKI_GLM5_RUN_SMOKE=1`.

use std::path::PathBuf;

use loki_engine::chat::{render_chat_template, ChatMessage, ChatOptions};
use loki_engine::config::{
    Device, GpuLayers, GpuWeightFormat, KvCacheType, MoeExpertFormat, MoeFastPath,
};
use loki_engine::generate::{Engine, EngineOptions, GenerateRequest};
use loki_engine::glm5_next::config::Glm5NextConfig;
use loki_engine::glm5_next::Glm5NextRunner;
use loki_engine::sampler::SamplingParams;
use loki_engine::speculative::SpeculativeMode;
use loki_engine::{EngineError, LogprobsConfig};
use loki_gguf::GgufFile;

fn model_path(test: &str) -> Option<PathBuf> {
    let value = std::env::var_os("LOKI_GLM5_MODEL")?;
    let path = PathBuf::from(value);
    if path.is_file() || path.is_dir() {
        Some(path)
    } else {
        eprintln!("skipping {test}: LOKI_GLM5_MODEL is not a file or directory");
        None
    }
}

fn skip_without_model(test: &str) -> Option<PathBuf> {
    match model_path(test) {
        Some(path) => Some(path),
        None => {
            if std::env::var_os("LOKI_GLM5_MODEL").is_none() {
                eprintln!("skipping {test}: LOKI_GLM5_MODEL is not set");
            }
            None
        }
    }
}

const GLM5_TEMPLATE: &str = include_str!("fixtures/glm5_next_chat_template.jinja");
const CHAT_GOLDENS: &str = include_str!("fixtures/glm5_next/chat_goldens.json");

/// Normalize the embedded `.jinja` fixture to LF defensively even if a
/// Windows checkout materializes CRLF (`.gitattributes` pins `eol=lf`).
fn lf_glm5_template() -> String {
    GLM5_TEMPLATE.replace("\r\n", "\n")
}

const R1_PROMPT_IDS: &[u32] = &[
    154_822, 154_824, 154_826, 25_062, 287, 29_905, 371, 25, 7487, 154_827, 13_041, 11, 220, 17,
    10, 17, 30, 154_828, 154_841,
];

fn r1_prompt() -> String {
    format!(
        "[gMASK]\x3csop\x3e\x3c|system|\x3eReasoning Effort: Max\x3c|user|\x3eHi, 2+2?\x3c|assistant|\x3e{}",
        concat!("\x3c", "think", "\x3e")
    )
}

#[test]
fn glm5_real_inspect_reports_split_inventory() {
    let Some(path) = skip_without_model("glm5_real_inspect_reports_split_inventory") else {
        return;
    };
    let mut targets = vec![path.clone()];
    if let Some(parent) = path.parent() {
        targets.push(parent.to_path_buf());
    }
    for target in targets {
        let report = loki_formats::inspect(&target).unwrap();
        assert_eq!(report.format, "gguf", "{}", target.display());
        assert_eq!(report.container, "gguf-sharded", "{}", target.display());
        assert_eq!(report.architecture.as_deref(), Some("glm5-next"));
        assert_eq!(report.name.as_deref(), Some("GLM 5.3 Flash"));
        assert_eq!(report.tensor_count, 1412);
        assert_eq!(report.total_tensor_bytes, 147_526_401_400);
        assert!(report.loadable, "{}", target.display());
        assert!(report.hint.is_none(), "{:?}", report.hint);
        assert_eq!(report.shards.len(), 4, "{}", target.display());
        let shard_tensors: Vec<usize> = report.shards.iter().map(|s| s.tensors).collect();
        assert_eq!(shard_tensors, vec![0, 496, 469, 447]);
        let shard_bytes: Vec<u64> = report.shards.iter().map(|s| s.bytes).collect();
        assert_eq!(
            shard_bytes,
            vec![9_430_112, 49_609_243_680, 49_623_486_144, 48_293_762_624]
        );
        assert_eq!(shard_bytes.iter().sum::<u64>(), 147_535_922_560);
        assert_eq!(
            report.dtypes.get("f32").copied(),
            Some(638),
            "dtype histogram {:?}",
            report.dtypes
        );
        assert_eq!(report.dtypes.get("q8_0").copied(), Some(644));
        assert_eq!(report.dtypes.get("iq3_xxs").copied(), Some(82));
        assert_eq!(report.dtypes.get("iq4_xs").copied(), Some(41));
        assert_eq!(report.dtypes.get("q3_K").copied(), Some(2));
        assert_eq!(report.dtypes.get("q4_K").copied(), Some(1));
        assert_eq!(report.dtypes.get("q6_K").copied(), Some(4));
        assert_eq!(report.dtypes.len(), 7);
    }
}

#[test]
fn glm5_real_config_and_tensor_inventory_validate() {
    let Some(path) = skip_without_model("glm5_real_config_and_tensor_inventory_validate") else {
        return;
    };
    let gguf = GgufFile::open(&path).unwrap();
    assert!(gguf.is_sharded());
    assert_eq!(gguf.shards().len(), 4);
    assert_eq!(gguf.tensors().len(), 1412);
    let cfg = Glm5NextConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.block_count, 46);
    assert_eq!(cfg.text_layers, 45);
    assert_eq!(cfg.nextn_layers, 1);
    assert_eq!(cfg.mtp_layer, Some(45));
    assert_eq!(cfg.kda_layers(), 34);
    assert_eq!(cfg.mla_layers(), 11);
    assert_eq!(cfg.dense_layers, 3);
    assert_eq!(cfg.moe_layers(), 42);
    assert_eq!(cfg.expected_tensor_count(), 1412);
    assert_eq!(cfg.indexer_group_budget(), 512);
    assert!(cfg.indexer.share_mtp);
    assert!((cfg.gate_lower_bound - (-5.0)).abs() < 1e-6);
    assert_eq!(cfg.clamp_exp.len(), 46);
    cfg.validate_layout().unwrap();
    cfg.validate_tensors(&gguf).unwrap();

    // Block 45 (MTP) is validated but has 29 tensors (no mHC block tensors).
    let mtp: Vec<_> = gguf
        .tensors()
        .iter()
        .filter(|t| t.name.starts_with("blk.45."))
        .collect();
    assert_eq!(mtp.len(), 29);
    assert!(!mtp.iter().any(|t| t.name.contains(".hc_")));
    assert!(gguf.tensor("blk.45.nextn.eh_proj.weight").is_some());
    assert!(gguf.tensor("blk.45.nextn.enorm.weight").is_some());
    assert!(gguf.tensor("blk.45.nextn.hnorm.weight").is_some());
    assert!(gguf
        .tensor("blk.45.nextn.shared_head_norm.weight")
        .is_some());
    let block_counts: Vec<usize> = (0..=45)
        .map(|l| {
            let prefix = format!("blk.{l}.");
            gguf.tensors()
                .iter()
                .filter(|t| t.name.starts_with(&prefix))
                .count()
        })
        .collect();
    assert_eq!(block_counts[0], 26);
    assert_eq!(block_counts[1], 26);
    assert_eq!(block_counts[2], 26);
    assert_eq!(block_counts[3], 31);
    assert_eq!(block_counts[4], 31);
    assert_eq!(block_counts[43], 31);
    assert_eq!(block_counts[44], 31);
    assert_eq!(block_counts[45], 29);
    assert_eq!(gguf.tensors().len() - block_counts.iter().sum::<usize>(), 3);

    // Spot-check storage types and MTP dims.
    let ty = |name: &str| gguf.tensor(name).unwrap().ty;
    assert_eq!(ty("token_embd.weight").name(), "q8_0");
    assert_eq!(ty("output.weight").name(), "q6_K");
    assert_eq!(ty("blk.0.ssm_a").name(), "f32");
    assert_eq!(ty("blk.0.ssm_conv1d_q.weight").name(), "f32");
    assert_eq!(ty("blk.4.ffn_gate_inp.weight").name(), "f32");
    assert_eq!(ty("blk.3.ffn_gate_exps.weight").name(), "iq3_xxs");
    assert_eq!(ty("blk.3.ffn_up_exps.weight").name(), "iq3_xxs");
    assert_eq!(ty("blk.3.ffn_down_exps.weight").name(), "iq4_xs");
    assert_eq!(ty("blk.4.ffn_down_exps.weight").name(), "iq4_xs");
    assert_eq!(ty("blk.11.ffn_down_exps.weight").name(), "q6_K");
    assert_eq!(ty("blk.3.attn_k_b.weight").name(), "q8_0");
    assert_eq!(
        gguf.tensor("blk.3.attn_k_b.weight").unwrap().dims,
        vec![256, 512, 64]
    );
    assert_eq!(
        gguf.tensor("blk.3.attn_v_b.weight").unwrap().dims,
        vec![512, 256, 64]
    );
    assert_eq!(
        gguf.tensor("blk.45.nextn.eh_proj.weight").unwrap().dims,
        vec![8192, 4096]
    );

    // A runner can be constructed directly for a small capacity.
    let runner = Glm5NextRunner::new(std::sync::Arc::new(gguf), cfg.clone(), 32).unwrap();
    assert_eq!(runner.capacity(), 32);
    assert_eq!(runner.kv_type_label(), "f32");
    assert_eq!(runner.kv_type(), KvCacheType::F32);
    assert_eq!(runner.kv_bytes(), runner.state_bytes_at(32));
    assert_eq!(
        runner.state_bytes_at(8192),
        cfg.validate_layout().map(|_| 348_762_112).unwrap()
    );
}

#[test]
fn glm5_real_tokenizer_chat_goldens_and_engine_load() {
    let Some(path) = skip_without_model("glm5_real_tokenizer_chat_goldens_and_engine_load") else {
        return;
    };
    let gguf = GgufFile::open(&path).unwrap();
    let cfg = Glm5NextConfig::from_gguf(&gguf).unwrap();
    let template = gguf.get_str("tokenizer.chat_template").unwrap();
    let fixture_template = lf_glm5_template();
    assert_eq!(template, fixture_template);
    assert_eq!(template.len(), 10_648);
    assert!(!fixture_template.contains('\r'));

    let mut tok = loki_tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(tok.pre_type(), "glm4");
    assert_eq!(tok.vocab_size(), 154_880);
    assert_eq!(tok.kind(), loki_tokenizer::ModelKind::Bpe);
    assert_eq!(tok.bos_token_id(), Some(154_822));
    assert_eq!(tok.eos_token_ids(), &[154_820]);
    tok.add_eos_token_id(cfg.eot_token_id);
    tok.add_eos_token_id(cfg.eom_token_id);
    assert_eq!(tok.eos_token_ids(), &[154_820, 154_827, 154_829]);
    assert!(!tok.add_bos());
    assert!(!tok.add_eos());
    assert_eq!(tok.token(154_841), Some(concat!("\x3c", "think", "\x3e")));
    assert_eq!(tok.token(154_842), Some(concat!("\x3c/think", "\x3e")));
    assert_eq!(
        tok.token_to_id(concat!("\x3c", "|assistant|", "\x3e")),
        Some(154_828)
    );

    // Reference prompt ids from the GLM-4 pre-tokenizer + GPT-2 BPE oracle.
    let prompt = r1_prompt();
    assert_eq!(tok.encode(&prompt), R1_PROMPT_IDS);
    assert_eq!(tok.encode_raw(&prompt), R1_PROMPT_IDS);
    assert_eq!(tok.decode(R1_PROMPT_IDS, false), prompt);
    let text = "What's up? café 世界 1234567890";
    let ids = tok.encode(text);
    assert_eq!(
        ids,
        vec![3838, 594, 705, 30, 51609, 111085, 220, 108714, 100461, 21, 100928, 24, 15]
    );
    assert_eq!(tok.decode(&ids, false), text);
    assert_eq!(tok.encode("Hello world"), vec![9703, 1879]);
    assert_eq!(tok.encode("1234"), vec![108714, 19]);
    assert_eq!(
        tok.encode(concat!("\x3c|system|\x3e", "Hi", "\x3c|user|\x3e")),
        vec![154_826, 13041, 154_827]
    );

    // Chat template: all golden cases from the shared fixture render with the
    // real tokenizer, and R1 tokenizes to the reference ids.
    let goldens: serde_json::Value = serde_json::from_str(CHAT_GOLDENS).unwrap();
    for case in goldens["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let messages: Vec<ChatMessage> = serde_json::from_value(case["messages"].clone()).unwrap();
        let opts = ChatOptions {
            add_generation_prompt: case["add_generation_prompt"].as_bool().unwrap(),
            enable_thinking: None,
            template: None,
            tools: case.get("tools").cloned().filter(|v| !v.is_null()),
            extra: case.get("extra").and_then(|v| v.as_object()).cloned(),
        };
        let rendered = render_chat_template(Some(template), &tok, &messages, &opts).unwrap();
        assert_eq!(rendered, case["expected"].as_str().unwrap(), "case {name}");
    }
    let r1 = render_chat_template(
        Some(template),
        &tok,
        &[ChatMessage::new("user", "Hi, 2+2?")],
        &ChatOptions::default(),
    )
    .unwrap();
    assert_eq!(r1, prompt);
    assert_eq!(tok.encode_raw(&r1), R1_PROMPT_IDS);

    // Engine::load validates config/tensors, registers stop tokens and reports
    // the CPU backend and architecture summary.
    let engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            prompt_cache: false,
            ..EngineOptions::default()
        },
    )
    .expect("load real glm5-next model");
    let info = engine.info();
    assert_eq!(info.architecture, "glm5-next");
    assert_eq!(info.name, "GLM 5.3 Flash");
    assert_eq!(info.n_layer, 45);
    assert_eq!(info.n_embd, 4096);
    assert_eq!(info.n_vocab, 154_880);
    assert_eq!(info.n_head, 64);
    assert_eq!(info.n_head_kv, 64);
    assert_eq!(info.key_length, 256);
    assert_eq!(info.value_length, 256);
    assert_eq!(info.n_ff, 12_288);
    assert_eq!(info.n_expert, 288);
    assert_eq!(info.n_expert_used, 8);
    assert!(info.is_moe);
    assert_eq!(info.context_length, 1_048_576);
    assert_eq!(info.context_capacity, 32);
    assert_eq!(info.kv_type, "f32");
    assert_eq!(info.backend, "cpu (glm5-next)");
    assert_eq!(info.tokenizer_kind, "gpt2");
    assert_eq!(info.tokenizer_pre, "glm4");
    assert!(info.chat_template);
    assert_eq!(info.format, "gguf");
    assert!(info.speculative == "off");
    assert_eq!(info.qwen4exp, None);
    let summary = info.glm5_next.as_ref().unwrap();
    assert_eq!(summary, &cfg.summary());
    assert_eq!(summary.text_layers, 45);
    assert_eq!(summary.kda_layers, 34);
    assert_eq!(summary.mla_layers, 11);
    assert_eq!(summary.nextn_blocks, 1);
    // 32-slot state estimate: KDA recurrent + latent/indexer state.
    assert_eq!(info.kv_cache_bytes, 153_444_352);
    assert_eq!(
        engine.kv_cache_bytes_at(32, KvCacheType::F16),
        Some(153_444_352)
    );
    assert_eq!(
        engine.kv_cache_bytes_at(8192, KvCacheType::F16),
        Some(348_762_112)
    );
    assert!(info
        .warnings
        .iter()
        .any(|w| w.contains("MTP/NextN block") && w.contains("skips them")));
    assert_eq!(
        engine.tokenizer().eos_token_ids(),
        &[154_820, 154_827, 154_829]
    );
    assert_eq!(engine.tokenizer().pre_type(), "glm4");
    assert_eq!(engine.tokenizer().kind(), loki_tokenizer::ModelKind::Bpe);
}

#[test]
fn glm5_real_engine_rejects_deferred_options() {
    let Some(path) = skip_without_model("glm5_real_engine_rejects_deferred_options") else {
        return;
    };
    let cases: Vec<(&str, EngineOptions)> = vec![
        (
            "hybrid layers",
            EngineOptions {
                device: Device::Cpu,
                gpu_layers: GpuLayers::Fixed(4),
                ..EngineOptions::default()
            },
        ),
        (
            "auto layers",
            EngineOptions {
                device: Device::Cpu,
                gpu_layers: GpuLayers::Auto,
                ..EngineOptions::default()
            },
        ),
        (
            "speculative",
            EngineOptions {
                device: Device::Cpu,
                speculative: SpeculativeMode::Prompt,
                ..EngineOptions::default()
            },
        ),
        (
            "draft model",
            EngineOptions {
                device: Device::Cpu,
                draft_model: Some(path.clone()),
                ..EngineOptions::default()
            },
        ),
        (
            "prompt cache dir",
            EngineOptions {
                device: Device::Cpu,
                prompt_cache_dir: Some(std::env::temp_dir()),
                ..EngineOptions::default()
            },
        ),
        (
            "paged kv",
            EngineOptions {
                device: Device::Cpu,
                kv_page_dir: Some(std::env::temp_dir()),
                ..EngineOptions::default()
            },
        ),
        (
            "int8 kv",
            EngineOptions {
                device: Device::Cpu,
                kv_type: KvCacheType::Int8,
                ..EngineOptions::default()
            },
        ),
        (
            "moe cache",
            EngineOptions {
                device: Device::Cpu,
                moe_expert_cache_mib: Some(1024),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                ..EngineOptions::default()
            },
        ),
        (
            "moe format",
            EngineOptions {
                device: Device::Cpu,
                moe_expert_format: MoeExpertFormat::Raw,
                ..EngineOptions::default()
            },
        ),
        (
            "moe fast path",
            EngineOptions {
                device: Device::Cpu,
                moe_fast_path: MoeFastPath::Off,
                ..EngineOptions::default()
            },
        ),
        (
            "vram budget",
            EngineOptions {
                device: Device::Cpu,
                vram_budget_mib: Some(8192),
                ..EngineOptions::default()
            },
        ),
        (
            "gpu weights",
            EngineOptions {
                device: Device::Cpu,
                gpu_weights: GpuWeightFormat::F32,
                ..EngineOptions::default()
            },
        ),
    ];
    for (label, opts) in cases {
        match Engine::load(&path, opts) {
            Err(EngineError::UnsupportedFeature(msg)) => {
                assert!(msg.starts_with("glm5-next: "), "{label}: {msg}");
            }
            Err(other) => panic!("{label}: expected UnsupportedFeature, got {other}"),
            Ok(_) => panic!("{label}: expected rejection"),
        }
    }
    // Fixed(0) and the default implicit settings are accepted.
    let engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(16),
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            prompt_cache: false,
            ..EngineOptions::default()
        },
    )
    .expect("Fixed(0) must be accepted");
    assert_eq!(engine.info().backend, "cpu (glm5-next)");
    assert!(
        engine.info().offload.is_none(),
        "dedicated glm5-next CPU backend must not publish a generic advisory offload plan"
    );
    let engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(16),
            prompt_cache: false,
            ..EngineOptions::default()
        },
    )
    .expect("Device::Auto + default GpuLayers::All dispatch to the GPU backend (or CPU fallback)");
    let backend = &engine.info().backend;
    let gpu_available = {
        #[cfg(feature = "gpu")]
        {
            loki_engine::glm5_next::gpu::gpu_available()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    };
    if gpu_available {
        assert!(
            backend.starts_with("gpu (glm5-next") || backend.starts_with("hybrid (glm5-next"),
            "expected a glm5-next GPU/hybrid backend label, got {backend}"
        );
        let gpu = engine
            .info()
            .glm5_next
            .as_ref()
            .unwrap()
            .gpu
            .as_ref()
            .unwrap();
        assert_eq!(gpu.gpu_layers, 45);
        assert_eq!(gpu.cpu_layers, 0);
        assert_eq!(gpu.backend, "gpu");
        assert!(
            engine.info().offload.is_none(),
            "dedicated GLM GPU backend must not publish a generic advisory offload plan"
        );
        assert_eq!(gpu.configured_capacity, 16);
        assert_eq!(engine.info().kv_type, "f32");
        assert_eq!(
            engine.kv_cache_bytes_at(16, KvCacheType::F16),
            Some(engine.info().kv_cache_bytes)
        );
    } else {
        assert!(
            backend.starts_with("cpu (glm5-next"),
            "expected CPU fallback label, got {backend}"
        );
        assert!(engine.info().glm5_next.as_ref().unwrap().gpu.is_none());
    }
}

#[test]
fn glm5_real_short_cpu_generation_smoke() {
    let Some(path) = skip_without_model("glm5_real_short_cpu_generation_smoke") else {
        return;
    };
    if std::env::var("LOKI_GLM5_RUN_SMOKE").as_deref() != Ok("1") {
        eprintln!(
            "skipping glm5_real_short_cpu_generation_smoke: set LOKI_GLM5_RUN_SMOKE=1 to run the real CPU forward smoke"
        );
        return;
    }
    let engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            prompt_cache: true,
            ..EngineOptions::default()
        },
    )
    .unwrap();
    // Raw "Hi" is one token (13041). Without the model's `[gMASK]<sop>` chat
    // prefix the model's overwhelming top prediction is the missing start
    // marker `[gMASK]` (154822, logprob ~ -0.000108, p ~ 0.99989) rather than
    // a continuation; this is real checkpoint behavior, and the proper chat
    // template prompt uses the assistant/think-open tokens and generates "The user".
    let mut req = GenerateRequest::new("Hi", SamplingParams::greedy(1));
    req.parse_reasoning = false;
    req.logprobs = Some(LogprobsConfig { top: 3 });
    let output = engine.generate_text(&req).expect("real CPU forward smoke");
    assert_eq!(output.stats.prompt_tokens, 1);
    assert_eq!(output.stats.completion_tokens, 1);
    assert_eq!(
        output.stats.finish_reason,
        loki_engine::FinishReason::Length
    );
    assert_eq!(output.tokens, vec![154_822], "verified greedy token id");
    assert_eq!(output.content, "[gMASK]");
    assert_eq!(output.token_logprobs.len(), 1);
    let entry = &output.token_logprobs[0];
    assert_eq!(entry.token_id, 154_822);
    let top_ids: Vec<u32> = entry.top.iter().map(|t| t.token_id).collect();
    assert_eq!(
        top_ids,
        vec![154_822, 315, 304],
        "verified top-3 ranking for raw Hi"
    );
    assert!(
        entry.top[0].logprob > -0.01 && entry.top[0].logprob <= 0.0,
        "expected near-certain [gMASK] probability, got {}",
        entry.top[0].logprob
    );
    // Slot snapshots are rejected cleanly for the f32 glm5-next cache (no
    // partial snapshot file is left behind).
    let snap_path = std::env::temp_dir().join(format!(
        "loki_glm5_snapshot_reject_{}.bin",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&snap_path);
    match engine.save_slot_to(0, &snap_path) {
        Err(EngineError::UnsupportedFeature(msg)) => {
            assert!(msg.contains("glm5-next slot snapshots"), "{msg}");
        }
        other => panic!("expected unsupported glm5-next slot snapshot, got {other:?}"),
    }
    assert!(
        !snap_path.exists(),
        "rejected snapshot must not write a file"
    );
    eprintln!(
        "glm5-next real smoke: prompt {} tok in {:.1} ms, tokens {:?}, content {:?}, top3 {:?} logprob {:.6}",
        output.stats.prompt_tokens,
        output.stats.prompt_ms,
        output.tokens,
        output.content,
        top_ids,
        entry.logprob
    );
}

#[cfg(feature = "gpu")]
#[test]
fn glm5_real_gpu_greedy_parity_and_speed() {
    let Some(path) = skip_without_model("glm5_real_gpu_greedy_parity_and_speed") else {
        return;
    };
    if !loki_engine::glm5_next::gpu::gpu_available() {
        eprintln!("skipping glm5_real_gpu_greedy_parity_and_speed: no non-CPU GPU adapter");
        return;
    }
    // Tokenizer/chat/inspect checks (GPU test re-verifies the diagnostic
    // prompt tokenization used for the greedy runs below).
    let gguf = GgufFile::open(&path).unwrap();
    let template = gguf.get_str("tokenizer.chat_template").unwrap();
    assert_eq!(template, lf_glm5_template());
    let tok = loki_tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(tok.encode_raw(&r1_prompt()), R1_PROMPT_IDS);
    let report = loki_formats::inspect(&path).unwrap();
    assert_eq!(report.architecture.as_deref(), Some("glm5-next"));
    assert!(report.loadable);
    drop(gguf);

    let load_started = std::time::Instant::now();
    let engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(64),
            device: Device::Gpu,
            gpu_layers: GpuLayers::All,
            prompt_cache: false,
            host_expert_cache_mib: Some(2048),
            ..EngineOptions::default()
        },
    )
    .expect("load real glm5-next GPU engine");
    let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;
    let info = engine.info();
    assert_eq!(info.architecture, "glm5-next");
    assert!(
        info.backend.starts_with("gpu (glm5-next") || info.backend.starts_with("hybrid (glm5-next"),
        "expected GPU/hybrid backend label, got {}",
        info.backend
    );
    let layout = info
        .glm5_next
        .as_ref()
        .and_then(|s| s.gpu.as_ref())
        .expect("ModelInfo.glm5_next.gpu layout");
    assert_eq!(layout.gpu_layers, 45);
    assert_eq!(layout.cpu_layers, 0);
    assert_eq!(layout.backend, "gpu");
    assert_eq!(layout.slots, 1);
    assert!(layout.dense_vram_bytes > 8_000_000_000);
    assert_eq!(info.kv_type, "f32");
    assert_eq!(
        engine.kv_cache_bytes_at(64, KvCacheType::F16),
        Some(info.kv_cache_bytes)
    );
    assert_eq!(
        layout.state_vram_bytes_per_slot as usize,
        info.kv_cache_bytes
    );
    assert_eq!(layout.configured_capacity, 64);
    eprintln!(
        "glm5-next real GPU load {:.1} ms: backend={} dense={:.2} GiB cache={} slots/{:.2} GiB host_cache={} slots/{:.2} GiB",
        load_ms,
        info.backend,
        layout.dense_vram_bytes as f64 / 1_073_741_824.0,
        layout.expert_cache_slots,
        layout.expert_cache_bytes as f64 / 1_073_741_824.0,
        layout.host_expert_cache_slots,
        layout.host_expert_cache_bytes as f64 / 1_073_741_824.0,
    );

    // Raw "Hi" prompt diagnostic (the model's genuine behavior on a prompt
    // without the [gMASK]<sop> chat prefix is to predict [gMASK]).
    let mut req = GenerateRequest::new("Hi", SamplingParams::greedy(1));
    req.parse_reasoning = false;
    req.logprobs = Some(LogprobsConfig { top: 3 });
    let started = std::time::Instant::now();
    let raw = engine.generate_text(&req).expect("GPU raw Hi greedy");
    let raw_wall = started.elapsed();
    assert_eq!(raw.stats.prompt_tokens, 1);
    assert_eq!(raw.tokens, vec![154_822], "GPU greedy raw Hi token");
    assert_eq!(raw.content, "[gMASK]");
    let entry = &raw.token_logprobs[0];
    assert_eq!(entry.token_id, 154_822);
    let top_ids: Vec<u32> = entry.top.iter().map(|t| t.token_id).collect();
    assert_eq!(top_ids, vec![154_822, 315, 304], "GPU raw Hi top-3");
    assert!(
        entry.top[0].logprob > -0.01 && entry.top[0].logprob <= 0.0,
        "GPU raw Hi top-1 logprob {}",
        entry.top[0].logprob
    );
    eprintln!(
        "glm5-next real GPU raw Hi: prompt_ms={:.1} wall_ms={:.1} token={} top3={:?} logprob={:.6}",
        raw.stats.prompt_ms,
        raw_wall.as_secs_f64() * 1000.0,
        raw.tokens[0],
        top_ids,
        entry.top[0].logprob
    );

    // R1 chat prompt greedy 4-token diagnostic (first-token logprob should be
    // dominated by "The", prefix "The user is asking").
    let r1_prompt = r1_prompt();
    let run_r1 = |engine: &Engine| -> (Vec<u32>, f64, f64, f64, u64, u64) {
        let mut params = SamplingParams::greedy(4);
        params.ignore_eos = true;
        let req = GenerateRequest {
            prompt: r1_prompt.clone(),
            prompt_tokens: Some(R1_PROMPT_IDS.to_vec()),
            parse_reasoning: false,
            ..GenerateRequest::new("", params)
        };
        let out = engine.generate_text(&req).expect("GPU R1 greedy decode");
        (
            out.tokens.clone(),
            out.stats.prompt_ms,
            out.stats.decode_ms,
            out.stats.tokens_per_second,
            out.stats.prompt_tokens as u64,
            out.stats.completion_tokens as u64,
        )
    };
    let (cold_tokens, cold_prompt_ms, cold_decode_ms, cold_tps, p_tok, c_tok) = run_r1(&engine);
    assert_eq!(
        cold_tokens,
        vec![785, 1196, 374, 10156],
        "GPU R1 greedy prefix"
    );
    let (warm_tokens, warm_prompt_ms, warm_decode_ms, warm_tps, _, _) = run_r1(&engine);
    assert_eq!(warm_tokens, cold_tokens);
    eprintln!(
        "glm5-next real GPU R1 prompt ({} tok): cold prompt_ms={:.1} decode_ms={:.1} ({} tok, {:.3} tok/s); warm prompt_ms={:.1} decode_ms={:.1} ({:.3} tok/s); host_cache_stats={:?}",
        p_tok,
        cold_prompt_ms,
        cold_decode_ms,
        c_tok,
        cold_tps,
        warm_prompt_ms,
        warm_decode_ms,
        warm_tps,
        engine.info().glm5_next.as_ref().and_then(|s| s.gpu.as_ref()).map(|l| (l.expert_cache_slots, l.host_expert_cache_slots)),
    );
    drop(engine);

    // CPU parity for the raw one-token diagnostic (CPU path unchanged); the
    // R1 CPU comparison is optional via LOKI_GLM5_GPU_CPU_CHAT=1 because the
    // CPU prefill of 19 tokens takes tens of seconds.
    let cpu_engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(64),
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            prompt_cache: false,
            ..EngineOptions::default()
        },
    )
    .expect("load real glm5-next CPU engine");
    let mut cpu_req = GenerateRequest::new("Hi", SamplingParams::greedy(1));
    cpu_req.parse_reasoning = false;
    cpu_req.logprobs = Some(LogprobsConfig { top: 3 });
    let cpu_raw = cpu_engine
        .generate_text(&cpu_req)
        .expect("CPU raw Hi greedy");
    assert_eq!(cpu_raw.tokens, raw.tokens, "GPU vs CPU raw Hi token");
    let cpu_top: Vec<u32> = cpu_raw.token_logprobs[0]
        .top
        .iter()
        .map(|t| t.token_id)
        .collect();
    assert_eq!(cpu_top, top_ids, "GPU vs CPU raw Hi top-3");
    let cpu_lp = cpu_raw.token_logprobs[0].top[0].logprob;
    assert!(
        (cpu_lp - entry.top[0].logprob).abs() < 1e-2,
        "GPU vs CPU raw Hi logprob difference: GPU {} CPU {cpu_lp}",
        entry.top[0].logprob
    );
    eprintln!(
        "glm5-next real CPU raw Hi parity: prompt_ms={:.1} token={} top3={:?} logprob={:.6}",
        cpu_raw.stats.prompt_ms, cpu_raw.tokens[0], cpu_top, cpu_lp
    );
    if std::env::var("LOKI_GLM5_GPU_CPU_CHAT").as_deref() == Ok("1") {
        let mut params = SamplingParams::greedy(4);
        params.ignore_eos = true;
        let req = GenerateRequest {
            prompt: r1_prompt,
            prompt_tokens: Some(R1_PROMPT_IDS.to_vec()),
            parse_reasoning: false,
            ..GenerateRequest::new("", params)
        };
        let out = cpu_engine
            .generate_text(&req)
            .expect("CPU R1 greedy decode");
        assert_eq!(out.tokens, cold_tokens, "GPU vs CPU R1 greedy prefix");
        eprintln!(
            "glm5-next real CPU R1 parity: tokens={:?} prompt_ms={:.1} decode_ms={:.1} ({:.3} tok/s)",
            out.tokens, out.stats.prompt_ms, out.stats.decode_ms, out.stats.tokens_per_second
        );
    }
}
