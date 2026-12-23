//! Compatibility-matrix unit/integration checks that do not require fixtures:
//! format/architecture inspection, malformed header rejection, per-architecture
//! option validation and clean engine errors for fixed-geometry adapters.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use loki_engine::{
    validate_deepseek_v41_options, validate_glm5_next_options, validate_mimo2_options,
    validate_minimaxm3_options, validate_muse_options, validate_qwen4exp_options, Device, Engine,
    EngineError, EngineOptions, GpuLayers, GpuWeightFormat, KvCacheType, MoeExpertFormat,
    MoeFastPath, SpeculativeMode,
};
use loki_formats::{inspect, FormatError};
use loki_gguf::{GgufBuilder, Value};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "loki-engine-compat-{}-{}-{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn tiny_gguf_bytes(arch: &str, with_tokenizer: bool) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String(arch.into()));
    b.add_metadata("general.name", Value::String(format!("tiny-{arch}")));
    if with_tokenizer {
        let tokens: Vec<Value> = ["a", "b", "</s>"]
            .iter()
            .map(|s| Value::String((*s).into()))
            .collect();
        b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
        b.add_metadata("tokenizer.ggml.pre", Value::String("qwen2".into()));
        b.add_metadata(
            "tokenizer.ggml.tokens",
            Value::Array {
                ty: 8,
                values: tokens,
            },
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            Value::Array {
                ty: 5,
                values: vec![Value::I32(1), Value::I32(1), Value::I32(3)],
            },
        );
        b.add_metadata(
            "tokenizer.ggml.merges",
            Value::Array {
                ty: 8,
                values: Vec::new(),
            },
        );
        b.add_metadata("tokenizer.ggml.eos_token_id", Value::U32(2));
        b.add_metadata(
            "tokenizer.chat_template",
            Value::String("{{ messages }}".into()),
        );
    }
    b.add_tensor(
        "token_embd.weight",
        &[2, 2],
        loki_gguf::GgmlType::F32,
        vec![0u8; 16],
    );
    b.build().expect("build tiny test fixture")
}

#[test]
fn inspect_reports_every_supported_architecture_loadable() {
    let dir = temp_dir("inspect-archs");
    let archs = [
        "llama",
        "mistral",
        "qwen2",
        "qwen3",
        "qwen3moe",
        "mixtral",
        "qwen4exp",
        "mimo2",
        "minimaxm31_sakura",
        "glm5-next",
        "deepseek_v41",
        "muse-glimmer",
    ];
    for arch in archs {
        let path = dir.join(format!("{arch}.gguf"));
        fs::write(&path, tiny_gguf_bytes(arch, true)).unwrap();
        let report = inspect(&path).unwrap_or_else(|e| panic!("{arch}: inspect failed: {e}"));
        assert_eq!(report.format, "gguf", "{arch}");
        assert_eq!(report.architecture.as_deref(), Some(arch), "{arch}");
        assert!(
            report.loadable,
            "{arch}: hint {:?} warnings {:?}",
            report.hint, report.warnings
        );
        assert!(report.hint.is_none(), "{arch}: {:?}", report.hint);
        assert_eq!(
            loki_formats::architecture_of(&path).as_deref(),
            Some(arch),
            "{arch}"
        );
    }

    // Unsupported arch reports loadable=false with a hint naming all adapters.
    let unknown = dir.join("unknown.gguf");
    fs::write(&unknown, tiny_gguf_bytes("gemma3_test", true)).unwrap();
    let report = inspect(&unknown).unwrap();
    assert!(!report.loadable);
    let hint = report.hint.as_deref().unwrap();
    assert!(hint.contains("gemma3_test"), "{hint}");
    for arch in archs {
        assert!(hint.contains(arch), "inspect hint missing {arch}: {hint}");
    }

    // Missing tokenizer metadata is flagged as not loadable.
    let no_tok = dir.join("no-tok.gguf");
    fs::write(&no_tok, tiny_gguf_bytes("llama", false)).unwrap();
    let report = inspect(&no_tok).unwrap();
    assert!(report.architecture.as_deref() == Some("llama"));
    assert!(!report.loadable);
    assert!(
        report.warnings.iter().any(|w| w.contains("tokens")),
        "{:?}",
        report.warnings
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn malformed_and_truncated_headers_fail_cleanly_across_formats() {
    let dir = temp_dir("malformed");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty.gguf", Vec::new()),
        ("short-magic.gguf", b"GGU".to_vec()),
        ("header-only.gguf", b"GGUF\x03\x00\x00\x00".to_vec()),
        (
            "v3-header.gguf",
            b"GGUF\x03\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00".to_vec(),
        ),
        ("bad-st-empty.safetensors", Vec::new()),
        ("bad-st-len.safetensors", vec![0xff; 8]),
        ("bad-st-json.safetensors", {
            let mut v = 4u64.to_le_bytes().to_vec();
            v.extend_from_slice(b"{bad");
            v
        }),
        ("bad-zip.bin", b"PK\x03\x04".to_vec()),
        ("truncated.ninfer", b"NINFER\0\x03".to_vec()),
        ("header.ninfer", {
            let mut v = b"NINFER\0\x03".to_vec();
            v.extend_from_slice(&8u64.to_le_bytes());
            v.extend_from_slice(&[0u8; 16]);
            v
        }),
        ("bad.ggml", b"ggjt\x03\x00".to_vec()),
        ("bad.onnx", b"\x08\x07\x12".to_vec()),
    ];
    for (name, bytes) in cases {
        let path = dir.join(name);
        fs::write(&path, &bytes).unwrap();
        let ok = std::panic::catch_unwind(|| {
            let result = inspect(&path);
            match result {
                Ok(report) => {
                    // Header-only valid-but-incomplete files may inspect with
                    // loadable=false; they must never be silently loadable.
                    assert!(!report.loadable, "{name}: unexpectedly loadable");
                }
                Err(err) => {
                    assert!(
                        matches!(
                            err,
                            FormatError::Gguf(_)
                                | FormatError::Container { .. }
                                | FormatError::InvalidHeader { .. }
                                | FormatError::InvalidConfig { .. }
                                | FormatError::Zip { .. }
                                | FormatError::Pickle { .. }
                                | FormatError::UnsupportedFormat { .. }
                                | FormatError::Shard { .. }
                        ),
                        "{name}: unexpected error variant {err:?}"
                    );
                }
            }
        });
        assert!(ok.is_ok(), "{name}: inspect panicked");
    }

    // Missing path is a clean I/O error.
    let missing = dir.join("missing.gguf");
    assert!(matches!(
        inspect(&missing),
        Err(FormatError::Gguf(_) | FormatError::Io(_))
    ));
    assert!(loki_formats::architecture_of(&missing).is_none());

    let _ = fs::remove_dir_all(&dir);
}

fn base_cpu() -> EngineOptions {
    EngineOptions {
        context_size: Some(16),
        device: Device::Cpu,
        max_slots: 1,
        prompt_cache: false,
        gpu_layers: GpuLayers::Fixed(0),
        ..EngineOptions::default()
    }
}

#[test]
fn dedicated_option_validators_accept_defaults_and_reject_deferred_features() {
    type Validator = fn(&EngineOptions) -> Result<(), EngineError>;
    let archs: [(&str, Validator); 6] = [
        ("qwen4exp", validate_qwen4exp_options),
        ("mimo2", validate_mimo2_options),
        ("glm5-next", validate_glm5_next_options),
        ("deepseek_v41", validate_deepseek_v41_options),
        ("muse-glimmer", validate_muse_options),
        ("minimaxm31_sakura", validate_minimaxm3_options),
    ];
    for (arch, validate) in archs {
        // Default CPU options are valid for every dedicated backend.
        let base = base_cpu();
        validate(&base).unwrap_or_else(|e| panic!("{arch}: CPU defaults rejected: {e}"));

        // Deferred features are rejected with the architecture's own prefix.
        let reject = |mutate: &dyn Fn(&mut EngineOptions), needle: &str| {
            let mut o = base.clone();
            mutate(&mut o);
            match validate(&o) {
                Err(EngineError::UnsupportedFeature(msg)) => {
                    assert!(msg.starts_with(&format!("{arch}: ")), "{arch}: {msg}");
                    assert!(
                        msg.contains(needle),
                        "{arch}: {msg} does not mention {needle:?}"
                    );
                }
                other => panic!("{arch}: expected UnsupportedFeature({needle}), got {other:?}"),
            }
        };
        reject(&|o| o.speculative = SpeculativeMode::Mtp, "own draft block");
        reject(
            &|o| o.prompt_cache_dir = Some(PathBuf::from("cache")),
            "persistent prompt-cache",
        );
        reject(
            &|o| o.kv_page_dir = Some(PathBuf::from("pages")),
            "paged KV cache",
        );
        reject(&|o| o.kv_pool_mib = Some(16), "paged KV cache");
        reject(&|o| o.kv_page_kib = Some(16), "paged KV cache");
        reject(&|o| o.kv_type = KvCacheType::Int8, "KV");

        // Int8 KV is rejected explicitly, not silently downgraded.
        let mut o = base.clone();
        o.kv_type = KvCacheType::Int8;
        let msg = validate(&o).unwrap_err().to_string();
        assert!(msg.contains("int8"), "{arch}: {msg}");
    }

    // MiniMax keeps all dense weights on the GPU or none of them: a layer
    // split and the automatic planner are rejected.
    let mut o = base_cpu();
    o.device = Device::Gpu;
    assert!(validate_minimaxm3_options(&o)
        .unwrap_err()
        .to_string()
        .contains("minimaxm31_sakura: --device gpu conflicts with --gpu-layers 0"));
    for layers in [GpuLayers::Fixed(1), GpuLayers::Auto] {
        let mut o = base_cpu();
        o.gpu_layers = layers;
        assert!(validate_minimaxm3_options(&o).is_err(), "{layers:?}");
    }
    for device in [Device::Auto, Device::Gpu] {
        let mut o = base_cpu();
        o.device = device;
        o.gpu_layers = GpuLayers::All;
        assert!(validate_minimaxm3_options(&o).is_ok(), "{device:?}");
    }

    // CPU paths of GPU-capable dedicated adapters reject GPU-only budgets and
    // cache flags explicitly.
    for (arch, validate) in [
        ("qwen4exp", validate_qwen4exp_options as Validator),
        ("mimo2", validate_mimo2_options),
        ("glm5-next", validate_glm5_next_options),
        ("deepseek_v41", validate_deepseek_v41_options),
        ("muse-glimmer", validate_muse_options),
    ] {
        let mut o = base_cpu();
        o.vram_budget_mib = Some(1024);
        assert!(
            validate(&o).is_err(),
            "{arch}: CPU path must reject --vram-budget-mib"
        );
        let mut o = base_cpu();
        o.moe_expert_cache_mib = Some(64);
        let err = validate(&o).unwrap_err().to_string();
        assert!(err.contains(&format!("{arch}: ")), "{arch}: {err}");
        let mut o = base_cpu();
        o.gpu_weights = GpuWeightFormat::F32;
        assert!(
            validate(&o).is_err(),
            "{arch}: CPU path must reject non-default --gpu-weights"
        );
    }

    // GPU/hybrid option acceptance policies.
    // qwen4exp: hybrid accepts budget/cache; packed format/fast-path reject.
    let mut o = base_cpu();
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::All;
    o.vram_budget_mib = Some(4096);
    o.moe_expert_cache_mib = Some(1024);
    assert!(validate_qwen4exp_options(&o).is_ok());
    let mut o2 = o.clone();
    o2.moe_expert_format = MoeExpertFormat::Raw;
    assert!(validate_qwen4exp_options(&o2).is_err());
    let mut o2 = o.clone();
    o2.moe_expert_cache_mib = Some(0);
    assert!(validate_qwen4exp_options(&o2).is_err());
    let mut o2 = o.clone();
    o2.vram_budget_mib = Some(0);
    assert!(validate_qwen4exp_options(&o2).is_err());

    // mimo2: hybrid accepts all GPU options; packed formats/out-of-range chunks reject.
    let mut o = base_cpu();
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::All;
    o.vram_budget_mib = Some(4096);
    o.moe_expert_cache_mib = Some(1024);
    o.host_expert_cache_mib = Some(2048);
    o.mimo2_prefill_chunk = Some(8);
    o.moe_expert_format = MoeExpertFormat::Raw;
    o.moe_fast_path = MoeFastPath::Off;
    assert!(validate_mimo2_options(&o).is_ok());
    for mutate in [
        (|o: &mut EngineOptions| o.moe_expert_format = MoeExpertFormat::F16)
            as fn(&mut EngineOptions),
        |o| o.mimo2_prefill_chunk = Some(0),
        |o| o.mimo2_prefill_chunk = Some(loki_engine::mimo2::MAX_MIMO2_PREFILL_CHUNK + 1),
        |o| o.gpu_layers = GpuLayers::Fixed(49),
    ] {
        let mut o2 = o.clone();
        mutate(&mut o2);
        assert!(validate_mimo2_options(&o2).is_err());
    }

    // glm5-next: accepts host cache via either flag when equal; rejects mismatch.
    let mut o = base_cpu();
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::All;
    o.vram_budget_mib = Some(4096);
    o.moe_expert_cache_mib = Some(1024);
    o.host_expert_cache_mib = Some(2048);
    o.moe_host_cache_mib = Some(2048);
    o.moe_expert_format = MoeExpertFormat::Raw;
    o.moe_fast_path = MoeFastPath::Off;
    assert!(validate_glm5_next_options(&o).is_ok());
    let mut o2 = o.clone();
    o2.moe_host_cache_mib = Some(1024);
    assert!(validate_glm5_next_options(&o2).is_err());
    let mut o2 = o.clone();
    o2.mimo2_prefill_chunk = Some(8);
    assert!(validate_glm5_next_options(&o2).is_err());
    let mut o2 = o.clone();
    o2.moe_expert_format = MoeExpertFormat::Q8_0;
    assert!(validate_glm5_next_options(&o2).is_err());

    // deepseek_v41: hybrid accepts host cache and raw container experts.
    let mut o = base_cpu();
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::All;
    o.vram_budget_mib = Some(4096);
    o.host_expert_cache_mib = Some(2048);
    o.moe_expert_format = MoeExpertFormat::Raw;
    assert!(validate_deepseek_v41_options(&o).is_ok());
    for mutate in [
        (|o: &mut EngineOptions| o.moe_expert_cache_mib = Some(64)) as fn(&mut EngineOptions),
        |o| o.moe_fast_path = MoeFastPath::Off,
        |o| o.moe_expert_format = MoeExpertFormat::F16,
        |o| o.gpu_layers = GpuLayers::Fixed(4),
        |o| o.gpu_weights = GpuWeightFormat::F32,
        |o| o.vram_budget_mib = Some(0),
    ] {
        let mut o2 = o.clone();
        mutate(&mut o2);
        assert!(validate_deepseek_v41_options(&o2).is_err());
    }
}

#[test]
fn fixed_geometry_headers_fail_with_clear_metadata_errors_and_clean_deferred_errors() {
    let dir = temp_dir("fixed");
    for arch in ["qwen4exp", "mimo2", "glm5-next"] {
        let path = dir.join(format!("{arch}.gguf"));
        fs::write(&path, tiny_gguf_bytes(arch, true)).unwrap();
        let options = base_cpu();

        // Deferred speculative option is rejected before metadata parsing.
        let mut bad = options.clone();
        bad.speculative = SpeculativeMode::Mtp;
        match Engine::load(&path, bad) {
            Err(EngineError::UnsupportedFeature(msg)) => {
                assert!(msg.starts_with(&format!("{arch}: ")), "{arch}: {msg}");
                assert!(msg.contains("own draft block"), "{arch}: {msg}");
            }
            Err(other) => panic!("{arch}: expected UnsupportedFeature, got {other:?}"),
            Ok(_) => panic!("{arch}: deferred option unexpectedly loaded"),
        }

        // Valid options reach architecture metadata validation and fail with a
        // clean metadata error (never a panic/OOM).
        match Engine::load(&path, options) {
            Err(EngineError::MissingMetadata(_) | EngineError::InvalidMetadata { .. }) => {}
            Err(other) => panic!("{arch}: expected metadata error, got {other:?}"),
            Ok(_) => panic!("{arch}: header-only fixture unexpectedly loaded"),
        }
    }

    // Unknown architecture errors list every supported adapter.
    let unknown = dir.join("unknown.gguf");
    fs::write(&unknown, tiny_gguf_bytes("not_a_real_arch", true)).unwrap();
    match Engine::load(&unknown, base_cpu()) {
        Err(EngineError::UnsupportedArchitecture(arch)) => {
            assert_eq!(arch, "not_a_real_arch");
        }
        Err(other) => panic!("expected UnsupportedArchitecture, got {other:?}"),
        Ok(_) => panic!("unsupported architecture unexpectedly loaded"),
    }
    let msg = EngineError::UnsupportedArchitecture("x".into()).to_string();
    for arch in [
        "llama",
        "mistral",
        "qwen2",
        "qwen3",
        "qwen3moe",
        "mixtral",
        "qwen4exp",
        "mimo2",
        "minimaxm31_sakura",
        "glm5-next",
        "deepseek_v41",
        "muse-glimmer",
    ] {
        assert!(
            msg.contains(arch),
            "UnsupportedArchitecture message missing {arch}: {msg}"
        );
    }

    // Global dedicated-only options reject on standard/dense models.
    let dense = dir.join("llama.gguf");
    fs::write(&dense, tiny_gguf_bytes("llama", true)).unwrap();
    let mut o = base_cpu();
    o.mimo2_prefill_chunk = Some(8);
    match Engine::load(&dense, o) {
        Err(EngineError::UnsupportedFeature(msg)) => {
            assert!(
                msg.contains("mimo2") && msg.contains("host-expert-cache"),
                "{msg}"
            );
        }
        Err(other) => panic!("expected dedicated-option rejection, got {other:?}"),
        Ok(_) => panic!("dedicated-only option unexpectedly loaded on dense model"),
    }

    let _ = fs::remove_dir_all(&dir);
}
