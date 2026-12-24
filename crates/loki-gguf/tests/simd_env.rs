//! Process-isolated tests for `LOKI_SIMD` environment override and per-type
//! auto fallback. Unit tests never mutate process-global environment variables;
//! this integration test spawns fresh child invocations of itself so each
//! process resolves the backend once with a clean environment.

use std::collections::HashMap;
use std::process::Command;

use loki_gguf::quant::{dot_row, simd_backend, simd_backend_for, GgmlType, SimdBackend};

const PROBE_ENV: &str = "LOKI_SIMD_TEST_PROBE";

const PROBE_TYPES: &[GgmlType] = &[
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::Q8_1,
    GgmlType::Q2_K,
    GgmlType::Q3_K,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::Q8_K,
    GgmlType::IQ4_NL,
    GgmlType::IQ4_XS,
    GgmlType::MXFP4,
    GgmlType::NVFP4,
    GgmlType::Q1_0,
    GgmlType::Q2_0,
    GgmlType::TQ2_0,
    GgmlType::TQ1_0,
    GgmlType::PTQ1_0,
    GgmlType::IQ2_XXS,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ3_S,
    GgmlType::IQ1_S,
    GgmlType::IQ1_M,
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::I8,
    GgmlType::I16,
    GgmlType::I32,
];

fn probe_main() {
    let mut fields = Vec::new();
    fields.push(format!("backend={:?}", simd_backend()));
    for &ty in PROBE_TYPES {
        fields.push(format!("{:?}={:?}", ty, simd_backend_for(ty)));
    }
    fields.push(format!("I64={:?}", simd_backend_for(GgmlType::I64)));
    fields.push(format!("F64={:?}", simd_backend_for(GgmlType::F64)));
    let values = vec![0.25f32; 32];
    let row = loki_gguf::quant_convert::encode_f32(&values, GgmlType::Q4_0).unwrap();
    let dot = dot_row(GgmlType::Q4_0, &row, &values).unwrap();
    fields.push(format!("dot_finite={}", dot.is_finite()));
    println!("PROBE|{}", fields.join("|"));
}

fn run_probe(simd: Option<&str>) -> HashMap<String, String> {
    let exe = std::env::current_exe().expect("current test executable");
    let mut cmd = Command::new(exe);
    cmd.arg("--exact")
        .arg("simd_env_probe")
        .arg("--nocapture")
        .env(PROBE_ENV, "1");
    match simd {
        Some(value) => {
            cmd.env("LOKI_SIMD", value);
        }
        None => {
            cmd.env_remove("LOKI_SIMD");
        }
    }
    let out = cmd.output().expect("spawn probe process");
    assert!(
        out.status.success(),
        "probe {:?} failed: {}\n{}",
        simd,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .find(|line| line.starts_with("PROBE|"))
        .unwrap_or_else(|| {
            panic!(
                "no PROBE output for {:?}: {}\n{}",
                simd,
                stdout,
                String::from_utf8_lossy(&out.stderr)
            )
        });
    line.trim_start_matches("PROBE|")
        .split('|')
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

#[cfg(target_arch = "x86_64")]
fn cpu_caps() -> (bool, bool, bool) {
    let avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    let f16c = std::arch::is_x86_feature_detected!("f16c");
    let avx512 = avx2
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl");
    (avx2, avx512, f16c)
}

#[cfg(not(target_arch = "x86_64"))]
fn cpu_caps() -> (bool, bool, bool) {
    (false, false, false)
}

#[cfg(not(target_arch = "x86_64"))]
fn auto_avx512_uses_avx2(_ty: GgmlType, _f16c: bool) -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
fn auto_avx512_uses_avx2(ty: GgmlType, f16c: bool) -> bool {
    match ty {
        GgmlType::NVFP4 | GgmlType::BF16 | GgmlType::I16 | GgmlType::I32 => true,
        GgmlType::F16 => f16c,
        GgmlType::IQ3_XXS => !std::arch::is_x86_feature_detected!("avx512vbmi"),
        _ => false,
    }
}

#[test]
fn simd_env_probe() {
    if std::env::var_os(PROBE_ENV).is_some() {
        probe_main();
        return;
    }
    if cfg!(target_arch = "aarch64") {
        // NEON is always there; formats without a kernel for it use plain loops.
        for (simd, backend) in [
            (None, "Neon"),
            (Some("not-a-backend"), "Neon"),
            (Some("scalar"), "Scalar"),
        ] {
            let fields = run_probe(simd);
            for (key, value) in [("backend", backend), ("Q4_K", backend), ("I32", "Scalar")] {
                assert_eq!(fields[key], value, "LOKI_SIMD={simd:?} {key}");
            }
            assert_eq!(fields["dot_finite"], "true");
        }
        return;
    }
    let (avx2, avx512, f16c) = cpu_caps();
    let auto_backend = if avx512 {
        "Avx512"
    } else if avx2 {
        "Avx2"
    } else {
        "Scalar"
    };
    let auto_expected = |ty: GgmlType| -> SimdBackend {
        if !avx2 && !avx512 {
            return SimdBackend::Scalar;
        }
        if avx512 {
            if avx2 && auto_avx512_uses_avx2(ty, f16c) {
                SimdBackend::Avx2
            } else {
                SimdBackend::Avx512
            }
        } else if ty == GgmlType::F16 && !f16c {
            SimdBackend::Scalar
        } else {
            SimdBackend::Avx2
        }
    };
    let forced_avx512_expected = |ty: GgmlType| -> SimdBackend {
        if avx512 {
            SimdBackend::Avx512
        } else {
            auto_expected(ty)
        }
    };
    let avx2_expected = |ty: GgmlType| -> SimdBackend {
        if avx2 && !(ty == GgmlType::F16 && !f16c) {
            SimdBackend::Avx2
        } else {
            SimdBackend::Scalar
        }
    };

    for simd in [
        None,
        Some("not-a-backend"),
        Some("avx512"),
        Some("avx2"),
        Some("scalar"),
    ] {
        let fields = run_probe(simd);
        let expected_backend = match simd {
            None | Some("not-a-backend") => auto_backend,
            Some("avx512") => {
                if avx512 {
                    "Avx512"
                } else {
                    auto_backend
                }
            }
            Some("avx2") => {
                if avx2 {
                    "Avx2"
                } else {
                    "Scalar"
                }
            }
            Some("scalar") => "Scalar",
            _ => unreachable!(),
        };
        assert_eq!(
            fields.get("backend").map(String::as_str),
            Some(expected_backend),
            "LOKI_SIMD={simd:?}: {fields:?}"
        );
        for &ty in PROBE_TYPES {
            let expected = match simd {
                None | Some("not-a-backend") => auto_expected(ty),
                Some("avx512") => forced_avx512_expected(ty),
                Some("avx2") => avx2_expected(ty),
                Some("scalar") => SimdBackend::Scalar,
                _ => unreachable!(),
            };
            let key = format!("{ty:?}");
            let expected = format!("{expected:?}");
            assert_eq!(
                fields.get(&key),
                Some(&expected),
                "LOKI_SIMD={simd:?} type {ty:?}: fields={fields:?}"
            );
        }
        for fallback in [GgmlType::I64, GgmlType::F64] {
            assert_eq!(
                fields.get(&format!("{fallback:?}")).map(String::as_str),
                Some("Scalar"),
                "LOKI_SIMD={simd:?} fallback type {fallback:?}"
            );
        }
        assert_eq!(
            fields.get("dot_finite").map(String::as_str),
            Some("true"),
            "LOKI_SIMD={simd:?} dot_row output"
        );
        // Explicitly verify the auto vs forced distinction when AVX-512 exists.
        if avx512 && matches!(simd, None | Some("avx512")) {
            let nv = fields.get("NVFP4").map(String::as_str);
            let q4k = fields.get("Q4_K").map(String::as_str);
            let f16 = fields.get("F16").map(String::as_str);
            if simd.is_none() {
                assert_eq!(nv, Some("Avx2"));
                assert_eq!(q4k, Some("Avx512"));
                if f16c {
                    assert_eq!(f16, Some("Avx2"));
                }
            } else {
                assert_eq!(nv, Some("Avx512"));
                assert_eq!(q4k, Some("Avx512"));
                assert_eq!(f16, Some("Avx512"));
            }
        }
    }
}
