//! Cross-architecture compatibility matrix for the `loki` CLI.
//!
//! Every supported architecture is exercised with tiny synthetic fixtures
//! (`loki_engine::fixtures`, tiny committed MiniMax-M3 fixture, header-only
//! fixed-geometry fixtures) for `inspect`, `info`, `tokenize`, chat/`run`,
//! `bench`, deferred-option rejection and `convert` applicability. No real
//! checkpoints or network access are required; fixtures are a few hundred KiB
//! at most.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use loki::engine::fixtures::{
    self, ALL_ARCHITECTURES, ENGINE_TINY_ARCHITECTURES, FIXED_GEOMETRY_ARCHITECTURES,
};
use loki::gguf::{GgufBuilder, Value};
use serde_json::Value as Json;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "loki-compat-cli-{}-{}-{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn loki_bin() -> &'static str {
    env!("CARGO_BIN_EXE_loki")
}

fn run(args: &[&str]) -> Output {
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

fn run_fail(args: &[&str]) -> String {
    let out = Command::new(loki_bin()).args(args).output().unwrap();
    assert!(
        !out.status.success(),
        "loki {:?} unexpectedly succeeded\nstdout:\n{}\nstderr:\n{}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        !stderr.contains("panicked at"),
        "loki {:?} panicked instead of returning a clean error:\n{stderr}",
        args
    );
    stderr
}

fn json_out(out: &[u8]) -> Json {
    serde_json::from_slice(out).expect("valid JSON output")
}

fn write_bytes(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

fn common_args(arch: &str) -> Vec<String> {
    let mut args = vec![
        "--device".to_string(),
        "cpu".to_string(),
        "--gpu-layers".to_string(),
        "0".to_string(),
    ];
    if arch == "deepseek_v41" {
        // Tiny DeepSeek fixture has no companion table; degraded mode skips
        // companion resolution explicitly.
        args.push("--no-engram".to_string());
    }
    args
}

fn chat_messages_json() -> &'static str {
    r#"[{"role":"user","content":"Hello"}]"#
}

#[test]
fn inspect_all_supported_architectures_reports_consistent_metadata() {
    let dir = temp_dir("inspect-all");
    for arch in ALL_ARCHITECTURES {
        let bytes = fixtures::header_only_gguf_bytes(arch);
        let path = write_bytes(&dir, &format!("tiny-{arch}.gguf"), &bytes);
        let model = path.to_str().unwrap();

        let out = run(&["inspect", model, "--json"]);
        let v = json_out(&out.stdout);
        assert_eq!(v["format"], "gguf", "{arch}");
        assert_eq!(v["container"], "gguf", "{arch}");
        assert_eq!(v["architecture"], *arch, "{arch}");
        assert_eq!(v["loadable"], true, "{arch}: {v}");
        assert!(v["hint"].is_null(), "{arch}: {v}");
        assert_eq!(v["tensor_count"], 1, "{arch}");
        assert_eq!(v["dtypes"]["f32"], 1, "{arch}");

        let human = run(&["inspect", model]);
        let text = String::from_utf8_lossy(&human.stdout);
        assert!(text.contains("Format: gguf"), "{arch}: {text}");
        assert!(
            text.contains(&format!("Architecture: {arch}")),
            "{arch}: {text}"
        );
        assert!(text.contains("Loadable: yes"), "{arch}: {text}");
    }

    // Committed tiny MiniMax fixture stays loadable and reports its known
    // architecture through the same inspect path.
    let minimax = dir.join("minimax.gguf");
    fs::write(&minimax, fixtures::minimaxm3_tiny_gguf_bytes()).unwrap();
    let v = json_out(&run(&["inspect", minimax.to_str().unwrap(), "--json"]).stdout);
    assert_eq!(v["architecture"], "minimaxm31_sakura");
    assert_eq!(v["loadable"], true);
    assert_eq!(v["tensor_count"], 38);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn inspect_and_info_reject_malformed_or_unsupported_inputs_cleanly() {
    let dir = temp_dir("inspect-negative");

    // Unknown architecture is a valid GGUF but reports loadable=false + hint.
    let unknown_path = write_bytes(
        &dir,
        "unknown-arch.gguf",
        &fixtures::header_only_gguf_bytes("unsupported_test_arch"),
    );
    let v = json_out(&run(&["inspect", unknown_path.to_str().unwrap(), "--json"]).stdout);
    assert_eq!(v["architecture"], "unsupported_test_arch");
    assert_eq!(v["loadable"], false);
    let hint = v["hint"].as_str().expect("unsupported arch hint");
    assert!(hint.contains("unsupported_test_arch"), "{hint}");
    // The hint advertises every supported adapter.
    for arch in [
        "llama",
        "qwen4exp",
        "minimaxm31_sakura",
        "deepseek_v41",
        "muse-glimmer",
    ] {
        assert!(hint.contains(arch), "hint missing {arch}: {hint}");
    }

    // Malformed/truncated headers from multiple containers return clean errors.
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty.gguf", Vec::new()),
        ("truncated.gguf", b"GGUF\x03\x00\x00\x00\x10".to_vec()),
        ("st.gguf", b"GGUF\x03\x00\x00\x00".to_vec()),
        (
            "bad.safetensors",
            [u64::MAX.to_le_bytes().as_slice(), b"{}"].concat(),
        ),
        ("truncated.ninfer", b"NINFER\0\x03\x01".to_vec()),
        ("bad.ggml", b"ggjt\x03\x00".to_vec()),
        ("bad.onnx", b"\x08\x07\x12".to_vec()),
    ];
    for (name, bytes) in cases {
        let path = write_bytes(&dir, name, &bytes);
        let stderr = run_fail(&["inspect", path.to_str().unwrap(), "--json"]);
        assert!(
            stderr.contains("error")
                || stderr.contains("invalid")
                || stderr.contains("unexpected")
                || stderr.contains("limit exceeded"),
            "{name}: {stderr}"
        );
        // `loki info` on the same malformed input also returns a clean error.
        let _ = run_fail(&["--device", "cpu", "info", path.to_str().unwrap()]);
    }

    // Missing path errors mention the path and stay non-panicking.
    let missing = dir.join("does-not-exist.gguf");
    let stderr = run_fail(&["inspect", missing.to_str().unwrap()]);
    assert!(stderr.contains("does-not-exist.gguf"), "{stderr}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn engine_tiny_models_run_full_cli_matrix() {
    let dir = temp_dir("engine-matrix");
    for arch in ENGINE_TINY_ARCHITECTURES {
        let bytes = fixtures::engine_tiny_gguf_bytes(arch)
            .unwrap_or_else(|| panic!("missing engine tiny fixture for {arch}"));
        let path = write_bytes(&dir, &format!("tiny-{arch}.gguf"), &bytes);
        let model = path.to_str().unwrap();

        // --- info ---
        let mut args = common_args(arch);
        args.extend(["info".into(), model.into()]);
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let info = json_out(&run(&arg_refs).stdout);
        assert_eq!(info["architecture"], *arch, "{arch}");
        assert_eq!(info["format"], "gguf", "{arch}");
        assert_eq!(info["path"], model, "{arch}");
        assert_eq!(info["max_slots"], 1, "{arch}");
        assert_eq!(info["speculative"], "off", "{arch}");
        assert!(info["warnings"].is_array(), "{arch}");
        let backend = info["backend"].as_str().unwrap();
        assert!(backend.starts_with("cpu"), "{arch}: backend {backend}");
        assert_eq!(
            info["context_capacity"],
            info["context_length"].as_u64().unwrap().min(8192),
            "{arch}"
        );
        match *arch {
            "minimaxm31_sakura" => {
                assert_eq!(info["kv_type"], "f16", "{arch}");
                assert!(info["minimaxm3"].is_object(), "{arch}");
                assert!(info.get("offload").is_none(), "{arch}: {info}");
            }
            "muse-glimmer" => {
                assert_eq!(info["kv_type"], "f32", "{arch}");
                assert!(info["muse_glimmer"].is_object(), "{arch}");
                assert!(info.get("offload").is_none(), "{arch}: {info}");
            }
            "deepseek_v41" => {
                assert_eq!(info["kv_type"], "f32", "{arch}");
                assert!(info["deepseek_v41"].is_object(), "{arch}");
                assert!(info.get("offload").is_none(), "{arch}: {info}");
                let warnings = info["warnings"].as_array().unwrap();
                assert!(
                    warnings
                        .iter()
                        .any(|w| w.as_str().unwrap_or("").contains("Engram")),
                    "{arch}: warnings {warnings:?}"
                );
            }
            _ => {
                assert_eq!(info["kv_type"], "f16", "{arch}");
                assert!(info["offload"].is_object(), "{arch}: {info}");
            }
        }

        // --- tokenize ---
        let mut args = common_args(arch);
        args.extend([
            "tokenize".into(),
            model.into(),
            "Hello".into(),
            "--json".into(),
        ]);
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let tok_out = run(&arg_refs);
        let tok = json_out(&tok_out.stdout);
        let tokens = tok["tokens"].as_array().expect("tokens array");
        assert!(!tokens.is_empty(), "{arch}: tokenize returned no tokens");
        assert!(tokens.iter().all(|v| v.is_u64()), "{arch}: {tokens:?}");

        // --- chat rendering + run (--messages goes through the template) ---
        let mut args = common_args(arch);
        args.extend([
            "run".into(),
            model.into(),
            "--messages".into(),
            chat_messages_json().into(),
            "--max-tokens".into(),
            "2".into(),
            "--temperature".into(),
            "0".into(),
        ]);
        if *arch == "minimaxm31_sakura" {
            // The embedded MiniMax chat template renders a long prompt.
            args.extend(["--ctx-size".into(), "4096".into()]);
        }
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = run(&arg_refs);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("prompt "),
            "{arch}: run stats missing: {stderr}"
        );

        // --- bench (JSON) ---
        let mut args = common_args(arch);
        args.extend([
            "bench".into(),
            model.into(),
            "--max-tokens".into(),
            "1".into(),
            "--runs".into(),
            "1".into(),
            "--json".into(),
        ]);
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let bench = run(&arg_refs);
        let bench_v = json_out(&bench.stdout);
        assert_eq!(bench_v["architecture"], *arch, "{arch}");
        assert_eq!(bench_v["runs"].as_array().unwrap().len(), 1, "{arch}");
        assert_eq!(
            bench_v["runs"][0]["prompt_tokens"].as_u64().unwrap() > 0,
            true
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fixed_geometry_architectures_report_clear_errors_and_reject_deferred_options() {
    let dir = temp_dir("fixed-arch");
    for arch in FIXED_GEOMETRY_ARCHITECTURES {
        let bytes = fixtures::header_only_gguf_bytes(arch);
        let path = write_bytes(&dir, &format!("tiny-{arch}.gguf"), &bytes);
        let model = path.to_str().unwrap();

        // Header-only fixture lacks the real geometry metadata: `info`/`run`
        // fail with a clear metadata error (never a panic/OOM).
        let stderr = run_fail(&["--device", "cpu", "info", model]);
        assert!(
            stderr.contains("metadata") || stderr.contains("missing"),
            "{arch}: {stderr}"
        );

        // Deferred backend options are rejected by the architecture validator
        // before metadata parsing, with the architecture's own error prefix.
        let stderr = run_fail(&["--kv-type", "int8", "info", model]);
        assert!(stderr.contains(arch), "{arch}: {stderr}");
        assert!(
            stderr.contains("KV cache") || stderr.contains("int8"),
            "{arch}: {stderr}"
        );
        let stderr = run_fail(&[
            "--speculative",
            "prompt",
            "run",
            model,
            "--prompt",
            "Hi",
            "--max-tokens",
            "1",
        ]);
        assert!(stderr.contains(arch), "{arch}: {stderr}");
        assert!(stderr.contains("speculative decoding"), "{arch}: {stderr}");

        // `convert` on an already-GGUF single-file input is rejected cleanly.
        let out_path = dir.join(format!("{arch}-out.gguf"));
        let stderr = run_fail(&["convert", model, "-o", out_path.to_str().unwrap()]);
        assert!(!stderr.is_empty(), "{arch}: convert stderr empty");
        assert!(!out_path.exists(), "{arch}: convert must not write output");
    }

    // Unsupported output container is rejected with an explicit message.
    let dense = write_bytes(
        &dir,
        "dense.gguf",
        &fixtures::dense_tiny_gguf_bytes("llama").unwrap(),
    );
    let stderr = run_fail(&[
        "convert",
        dense.to_str().unwrap(),
        "-o",
        dir.join("out.safetensors").to_str().unwrap(),
        "--to",
        "safetensors",
    ]);
    assert!(stderr.contains("only 'gguf'"), "{stderr}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cpu_only_guard_and_info_validation_are_consistent() {
    let dir = temp_dir("cpu-only");
    let minimax = write_bytes(&dir, "minimax.gguf", &fixtures::minimaxm3_tiny_gguf_bytes());
    let model = minimax.to_str().unwrap();

    // Explicit GPU layer requests on the CPU-only architecture are rejected at
    // the CLI boundary with the architecture name.
    for layers in ["1", "4", "auto", "all"] {
        let stderr = run_fail(&["--gpu-layers", layers, "info", model]);
        assert!(stderr.contains("minimaxm31_sakura"), "{layers}: {stderr}");
        assert!(stderr.contains("CPU backend only"), "{layers}: {stderr}");
    }
    // Omitted layers and explicit 0 succeed.
    let v = json_out(&run(&["--device", "cpu", "info", model]).stdout);
    assert_eq!(v["architecture"], "minimaxm31_sakura");
    assert_eq!(v["kv_type"], "f16");
    let v = json_out(&run(&["--device", "cpu", "--gpu-layers", "0", "info", model]).stdout);
    assert_eq!(v["backend"], "cpu (minimaxm3)");

    // `loki info` validates on CPU: a GPU device/budget/format request does not
    // break metadata reporting, and unsupported GPU-cache flags are cleared.
    let v = json_out(
        &run(&[
            "--device",
            "gpu",
            "--gpu-weights",
            "q8_0",
            "--vram-budget-mib",
            "4096",
            "--moe-expert-cache-mib",
            "1024",
            "info",
            model,
        ])
        .stdout,
    );
    assert_eq!(v["architecture"], "minimaxm31_sakura");
    assert_eq!(v["backend"], "cpu (minimaxm3)");
    assert_eq!(v["kv_type"], "f16");

    // Execution paths still reject `--device gpu` cleanly with the full
    // architecture name, and int8 KV is rejected for minimax.
    let stderr = run_fail(&[
        "--device",
        "gpu",
        "run",
        model,
        "--prompt",
        "Hi",
        "--max-tokens",
        "1",
    ]);
    assert!(
        stderr.contains("minimaxm31_sakura: GPU execution is not implemented"),
        "{stderr}"
    );
    let stderr = run_fail(&["--kv-type", "int8", "info", model]);
    assert!(
        stderr.contains("minimaxm31_sakura")
            && stderr.contains("int8 KV option is not implemented"),
        "{stderr}"
    );

    // GPU-capable dedicated architectures accept explicit `--gpu-layers`
    // through the CLI guard (validated by the engine, not misclassified as
    // CPU-only).
    let muse = write_bytes(&dir, "muse.gguf", &fixtures::muse_glimmer_tiny_gguf_bytes());
    let v = json_out(
        &run(&[
            "--device",
            "cpu",
            "--gpu-layers",
            "1",
            "info",
            muse.to_str().unwrap(),
        ])
        .stdout,
    );
    assert_eq!(v["architecture"], "muse-glimmer");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn convert_and_materialization_flags_stay_clean_for_tiny_inputs() {
    // Default `--max-materialize-mib` accepts tiny FFI; an explicit bad value
    // is rejected by clap before model I/O.
    let dir = temp_dir("convert-flags");
    let dense = write_bytes(
        &dir,
        "dense.gguf",
        &fixtures::dense_tiny_gguf_bytes("mistral").unwrap(),
    );
    let out = Command::new(loki_bin())
        .args([
            "--max-materialize-mib",
            "not-a-number",
            "inspect",
            dense.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());

    // `loki convert` on a single GGUF reports the clear already-GGUF error.
    let stderr = run_fail(&[
        "convert",
        dense.to_str().unwrap(),
        "-o",
        dir.join("merged.gguf").to_str().unwrap(),
    ]);
    assert!(
        stderr.contains("already") || stderr.contains("split") || stderr.contains("GGUF"),
        "{stderr}"
    );

    // Synthetic inspect of a truncated split shard directory stays clean.
    let split = dir.join("split");
    fs::create_dir_all(&split).unwrap();
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("llama".into()));
    b.add_metadata("split.no", Value::U16(0));
    b.add_metadata("split.count", Value::U16(2));
    b.add_metadata("split.tensors.count", Value::U32(1));
    let part0 = split.join("m-00001-of-00002.gguf");
    b.write(&part0).unwrap();
    let stderr = run_fail(&["inspect", split.to_str().unwrap(), "--json"]);
    assert!(
        stderr.contains("missing") || stderr.contains("shard"),
        "{stderr}"
    );

    // Keep the conversion surface honest: inspect on a single GGUF is fine.
    let v = json_out(&run(&["inspect", dense.to_str().unwrap(), "--json"]).stdout);
    assert_eq!(v["architecture"], "mistral");
    let _ = fs::remove_dir_all(&dir);
}
