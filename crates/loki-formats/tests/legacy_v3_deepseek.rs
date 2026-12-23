//! DeepSeek-V4.1 legacy v3 adapter tests.
//!
//! Synthetic-header tests cover classification, geometry rejection and the
//! tokenizer pre-tokenizer allowlist. Real-artifact tests are env-gated by
//! `LOKI_DEEPSEEK_V41_MODEL` (and `LOKI_DEEPSEEK_V41_ENGRAM`) and never
//! hardcode local paths.

#![recursion_limit = "512"]

use std::fs;
use std::path::PathBuf;

use loki_formats::engram_companion::{
    engram_config_matches, find_companion_engram, validate_engram_at, EngramExpectation,
    HOT_PROFILE_HEADER_BYTES, HOT_PROFILE_MAGIC,
};
use loki_formats::legacy_v3::LegacyV3File;
use loki_formats::legacy_v3_deepseek::{
    validate_deepseek_v41_geometry, BOS_TOKEN, ENGRAM_NUM_EMBEDDINGS, EOS_TOKEN, PAD_TOKEN,
    TABLE_ROWS,
};
use loki_formats::legacy_v3_map::{classify, LegacyArchitecture};
use loki_formats::{
    inspect, open_model_with_engram, open_model_with_engram_opt, ConvertOptions, FormatError,
    MmprojConfig, OpenOptions, VisionProjector,
};
use loki_gguf::GgmlType;
use loki_tokenizer::Tokenizer;
use serde_json::{json, Value};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "loki-ds41-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn build_container_bytes(json: &[u8], payload: &[u8]) -> Vec<u8> {
    let payload_start = (32 + json.len() + 4095) & !4095;
    let mut bytes = Vec::with_capacity(payload_start + payload.len());
    bytes.extend_from_slice(b"NINFER\0\x03");
    bytes.extend_from_slice(&(json.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&[0u8; 16]);
    bytes.extend_from_slice(json);
    bytes.resize(payload_start, 0);
    bytes.extend_from_slice(payload);
    bytes
}

fn text_config(geom: &Value) -> Value {
    let multipliers = geom["multipliers"].clone();
    let primes = geom["primes"].clone();
    let offsets = geom["offsets"].clone();
    json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "hidden_size": 5120,
        "vocab_size": 129280,
        "num_hidden_layers": 40,
        "max_position_embeddings": 1048576,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "sliding_window": 128,
        "moe_intermediate_size": 2304,
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "candidate_topk_blocks": 2048,
        "candidate_block_size": 8,
        "candidate_source_layer_id": 20,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "engram_max_ngram_size": 4,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": 99092,
        "compress_ratios": [0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "engram_layer_ids": [1, 14],
        "engram_num_embeddings": [384006168u64, 384016682u64],
        "rms_norm_eps": 1e-20,
        "hc_eps": 1e-6,
        "swiglu_limit": 10.0,
        "routed_scaling_factor": 1.5,
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "rope_scaling": {
            "factor": 16.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 65536
        },
        "tie_word_embeddings": false,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "engram": {
            "multipliers": multipliers,
            "primes": primes,
            "offsets": offsets,
            "pad_id": 2
        }
    })
}

fn canonical_engram() -> Value {
    json!({
        "multipliers": [
            [76632096046245u64, 4839876093313u64, 35959672319349u64, 73987337458391u64],
            [67716810739261u64, 51510806800915u64, 30921347202721u64, 82619226485591u64]
        ],
        "primes": [
            [16000057u64,16000079,16000081,16000097,16000121,16000129,16000133,16000183,16000189,16000207,16000211,16000253,16000277,16000289,16000307,16000321,16000339,16000381,16000393,16000399,16000403,16000409,16000447,16000463],
            [16000477u64,16000487,16000499,16000507,16000511,16000573,16000609,16000627,16000667,16000669,16000693,16000697,16000711,16000729,16000759,16000769,16000781,16000799,16000813,16000819,16000841,16000877,16000879,16000889]
        ],
        "offsets": [
            [0u64,16000057,32000136,48000217,64000314,80000435,96000564,112000697,128000880,144001069,160001276,176001487,192001740,208002017,224002306,240002613,256002934,272003273,288003654,304004047,320004446,336004849,352005258,368005705],
            [0u64,16000477,32000964,48001463,64001970,80002481,96003054,112003663,128004290,144004957,160005626,176006319,192007016,208007727,224008456,240009215,256009984,272010765,288011564,304012377,320013196,336014037,352014914,368015793]
        ]
    })
}

fn component_only_engram_bytes(rows: u64) -> Vec<u8> {
    let payload = vec![0u8; 16];
    let meta = json!({
        "components": {
            "engram": {
                "config": {
                    "architectures": ["DeepseekV41EngramTable"],
                    "model_type": "deepseek_v41_engram",
                    "layers": [1, 14],
                    "layer_rows": [ENGRAM_NUM_EMBEDDINGS[0], ENGRAM_NUM_EMBEDDINGS[1]],
                    "rows": rows,
                    "row_width": 256,
                    "format": "gguf_iq4_nl"
                },
                "resources": {}
            }
        },
        "objects": [],
        "bindings": {},
        "files": [{"path": null, "payload_bytes": payload.len()}]
    });
    build_container_bytes(meta.to_string().as_bytes(), &payload)
}

#[test]
fn deepseek_v41_geometry_accepts_canonical_and_rejects_mutations() {
    let dir = temp_dir("geom");
    let geom = canonical_engram();
    // Text config + engram component + payload.
    let payload = vec![0u8; 16];
    let make = |cfg: Value, geom: &Value| -> Vec<u8> {
        let meta = json!({
            "components": {
                "text": {"config": cfg, "resources": {}},
                "engram": {
                    "config": {
                        "architectures": ["DeepseekV41EngramTable"],
                        "model_type": "deepseek_v41_engram",
                        "layers": [1, 14],
                        "layer_rows": [ENGRAM_NUM_EMBEDDINGS[0], ENGRAM_NUM_EMBEDDINGS[1]],
                        "rows": 768022850u64,
                        "row_width": 256,
                        "format": "gguf_iq4_nl",
                        "table_sha256": "7deeffdb8df6c375fcffa8d0a43799063461dacc26b58b76fcdb2343c267407e"
                    },
                    "resources": {}
                }
            },
            "objects": [], "bindings": {},
            "files": [{"path": null, "payload_bytes": payload.len()}]
        });
        let _ = geom;
        build_container_bytes(meta.to_string().as_bytes(), &payload)
    };
    let canonical = text_config(&geom);
    let bytes = make(canonical.clone(), &geom);
    let path = dir.join("canonical.ninfer");
    fs::write(&path, &bytes).unwrap();
    let file = LegacyV3File::open(&path).unwrap();
    assert_eq!(classify(&file), LegacyArchitecture::DeepseekV41);
    let g = validate_deepseek_v41_geometry(&file).unwrap();
    assert_eq!(g.engram_primes.len(), 48);
    assert_eq!(g.engram_offsets.len(), 48);
    assert_eq!(g.engram_multipliers.len(), 8);
    assert_eq!(g.table_rows, TABLE_ROWS);
    assert!(!g.dspark_present);

    let reject = |name: &str, mutate: &dyn Fn(&mut Value)| {
        let mut cfg = canonical.clone();
        mutate(&mut cfg);
        let p = dir.join(format!("{name}.ninfer"));
        fs::write(&p, make(cfg, &geom)).unwrap();
        let f = LegacyV3File::open(&p).unwrap();
        assert!(
            validate_deepseek_v41_geometry(&f).is_err(),
            "{name} should be rejected"
        );
        // Loading cannot proceed either; inspect reports not loadable.
        let report = inspect(&p).unwrap();
        assert_eq!(report.architecture.as_deref(), Some("deepseek_v41"));
        assert!(!report.loadable);
    };
    reject("hidden", &|c| c["hidden_size"] = json!(4096));
    reject("layers", &|c| c["num_hidden_layers"] = json!(41));
    reject("heads", &|c| c["num_attention_heads"] = json!(32));
    reject("ratio", &|c| c["compress_ratios"][5] = json!(1));
    reject("kv-src", &|c| c["kv_source_layer_ids"] = json!([2, 8, 14]));
    reject("idx-src", &|c| {
        c["index_source_layer_ids"] = json!([2, 8, 14, 20])
    });
    reject("rope", &|c| c["rope_theta"] = json!(500000.0));
    reject("rope-scale", &|c| c["rope_scaling"]["factor"] = json!(8.0));
    reject("tie", &|c| c["tie_word_embeddings"] = json!(true));
    reject("engram-layers", &|c| c["engram_layer_ids"] = json!([1, 13]));
    reject("engram-num", &|c| {
        c["engram_num_embeddings"] = json!([1, 2])
    });
    reject("pad", &|c| c["engram"]["pad_id"] = json!(3));
    reject("prime-zero", &|c| c["engram"]["primes"][0][0] = json!(0));
    reject("offset", &|c| c["engram"]["offsets"][0][3] = json!(1));
    reject("mult-big", &|c| {
        c["engram"]["multipliers"][0][0] = json!(9_000_000_000_000_000_000u64)
    });
    reject("mult-zero", &|c| {
        c["engram"]["multipliers"][1][2] = json!(0)
    });
    let mut missing = canonical.clone();
    missing.as_object_mut().unwrap().remove("hc_sinkhorn_iters");
    let p = dir.join("missing.ninfer");
    fs::write(&p, make(missing, &geom)).unwrap();
    let f = LegacyV3File::open(&p).unwrap();
    assert!(validate_deepseek_v41_geometry(&f).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_classification_requires_both_fields_and_recognizes_engram_container() {
    let dir = temp_dir("classify");
    let payload = vec![0u8; 16];
    let make = |cfg: Value| -> Vec<u8> {
        let meta = json!({
            "components": {"text": {"config": cfg, "resources": {}}},
            "objects": [], "bindings": {},
            "files": [{"path": null, "payload_bytes": payload.len()}]
        });
        build_container_bytes(meta.to_string().as_bytes(), &payload)
    };
    let mut cfg = json!({
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41"
    });
    let p = dir.join("ok.ninfer");
    fs::write(&p, make(cfg.clone())).unwrap();
    assert_eq!(
        classify(&LegacyV3File::open(&p).unwrap()),
        LegacyArchitecture::DeepseekV41
    );
    let mut wrong = cfg.clone();
    wrong["model_type"] = json!("deepseek_v3");
    let p = dir.join("wrong.ninfer");
    fs::write(&p, make(wrong)).unwrap();
    assert!(matches!(
        classify(&LegacyV3File::open(&p).unwrap()),
        LegacyArchitecture::UnsupportedText { .. }
    ));
    cfg["architectures"] = json!(["DeepseekV3ForCausalLM"]);
    let p = dir.join("wrong-arch.ninfer");
    fs::write(&p, make(cfg)).unwrap();
    assert!(matches!(
        classify(&LegacyV3File::open(&p).unwrap()),
        LegacyArchitecture::UnsupportedText { .. }
    ));

    let p = dir.join("engram.ninfer");
    fs::write(&p, component_only_engram_bytes(TABLE_ROWS)).unwrap();
    let file = LegacyV3File::open(&p).unwrap();
    assert_eq!(classify(&file), LegacyArchitecture::DeepseekV41Engram);
    let report = inspect(&p).unwrap();
    assert_eq!(
        report.architecture.as_deref(),
        Some("DeepseekV41EngramTable")
    );
    assert!(!report.loadable);
    assert!(report.hint.unwrap().contains("component-only"));
    let _ = fs::remove_dir_all(&dir);
}

const TEST_ENGRAM_SHA: &str = "7deeffdb8df6c375fcffa8d0a43799063461dacc26b58b76fcdb2343c267407e";
const HEADER_PAYLOAD_BYTES: u64 = 16;

fn iq4_row_bytes(width: u64) -> u64 {
    width / 32 * 18
}

#[derive(Clone)]
struct CompanionSpec {
    rows: u64,
    layers: Vec<u64>,
    layer_rows: Vec<u64>,
    cfg_format: String,
    cfg_row_width: u64,
    cfg_sha: Option<String>,
    tensor_format: String,
    tensor_shape: Option<Vec<u64>>,
    tensor_bytes: Option<u64>,
    hot: Option<Vec<u8>>,
    include_table_binding: bool,
}

impl CompanionSpec {
    fn valid(rows: u64, layer_rows: &[u64], sha: Option<&str>) -> Self {
        Self {
            rows,
            layers: vec![1, 14],
            layer_rows: layer_rows.to_vec(),
            cfg_format: "gguf_iq4_nl".into(),
            cfg_row_width: 256,
            cfg_sha: sha.map(str::to_string),
            tensor_format: "gguf_iq4_nl".into(),
            tensor_shape: None,
            tensor_bytes: None,
            hot: None,
            include_table_binding: true,
        }
    }

    fn build(&self) -> Vec<u8> {
        let shape = self
            .tensor_shape
            .clone()
            .unwrap_or_else(|| vec![self.rows, 256]);
        let row_bytes = iq4_row_bytes(*shape.last().unwrap_or(&256));
        let default_bytes = shape[0] * row_bytes;
        let tensor_bytes = self.tensor_bytes.unwrap_or(default_bytes);
        let mut payload = vec![0u8; tensor_bytes as usize];
        let mut objects = vec![json!({
            "id": "tensor/engram.table",
            "kind": "tensor",
            "shape": shape,
            "format": self.tensor_format,
            "layout": "gguf_blocks_v1",
            "offset": 0,
            "bytes": tensor_bytes,
        })];
        let mut resources = serde_json::Map::new();
        if let Some(hot) = &self.hot {
            let offset = payload.len() as u64;
            payload.extend_from_slice(hot);
            objects.push(json!({
                "id": "resource/engram/hot_profile",
                "kind": "resource",
                "encoding": "raw_bytes_v1",
                "offset": offset,
                "bytes": hot.len() as u64,
            }));
            resources.insert(
                "hot_profile".to_string(),
                json!("resource/engram/hot_profile"),
            );
        }
        let mut cfg = json!({
            "architectures": ["DeepseekV41EngramTable"],
            "model_type": "deepseek_v41_engram",
            "layers": self.layers,
            "layer_rows": self.layer_rows,
            "rows": self.rows,
            "row_width": self.cfg_row_width,
            "format": self.cfg_format,
        });
        if let Some(sha) = &self.cfg_sha {
            cfg["table_sha256"] = json!(sha);
        }
        let bindings = if self.include_table_binding {
            json!({"engram/table": {"object": "tensor/engram.table"}})
        } else {
            json!({})
        };
        let meta = json!({
            "components": {
                "engram": {
                    "config": cfg,
                    "resources": resources,
                }
            },
            "objects": objects,
            "bindings": bindings,
            "files": [{"path": null, "payload_bytes": payload.len()}]
        });
        build_container_bytes(meta.to_string().as_bytes(), &payload)
    }
}

fn small_expectation(rows: u64, layer_rows: &[u64], sha: Option<&str>) -> EngramExpectation {
    EngramExpectation {
        layers: Some(vec![1, 14]),
        layer_rows: Some(layer_rows.to_vec()),
        rows: Some(rows),
        row_width: Some(256),
        format: Some("gguf_iq4_nl".into()),
        table_sha256: sha.map(str::to_string),
    }
}

fn hot_profile_bytes(magic: &[u8; 8], table_rows: u64, header_count: u64, ids: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(40 + ids.len() * 4);
    out.extend_from_slice(magic);
    out.extend_from_slice(&table_rows.to_le_bytes());
    out.extend_from_slice(&7u64.to_le_bytes());
    out.extend_from_slice(&100u64.to_le_bytes());
    out.extend_from_slice(&header_count.to_le_bytes());
    for &id in ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

fn write_valid_companion(dir: &std::path::Path, name: &str, spec: &CompanionSpec) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, spec.build()).unwrap();
    path
}

fn main_header_with_expectation(
    dir: &std::path::Path,
    name: &str,
    rows: u64,
    layer_rows: &[u64],
    sha: &str,
) -> PathBuf {
    let payload = vec![0u8; HEADER_PAYLOAD_BYTES as usize];
    let meta = json!({
        "components": {
            "text": {
                "config": {
                    "architectures": ["DeepseekV41ForCausalLM"],
                    "model_type": "deepseek_v41",
                    "engram_layer_ids": [1, 14],
                    "engram_num_embeddings": layer_rows,
                },
                "resources": {}
            },
            "engram": {
                "config": {
                    "architectures": ["DeepseekV41EngramTable"],
                    "model_type": "deepseek_v41_engram",
                    "layers": [1, 14],
                    "layer_rows": layer_rows,
                    "rows": rows,
                    "row_width": 256,
                    "format": "gguf_iq4_nl",
                    "table_sha256": sha,
                },
                "resources": {}
            }
        },
        "objects": [],
        "bindings": {},
        "files": [{"path": null, "payload_bytes": payload.len()}]
    });
    let path = dir.join(name);
    fs::write(
        &path,
        build_container_bytes(meta.to_string().as_bytes(), &payload),
    )
    .unwrap();
    path
}

#[test]
fn deepseek_v41_engram_hot_profile_rejects_malformed_headers_and_ids() {
    let dir = temp_dir("hot-profile");
    let expected = small_expectation(2, &[1, 1], None);
    let make = |name: &str, hot: Vec<u8>| -> PathBuf {
        let mut spec = CompanionSpec::valid(2, &[1, 1], None);
        spec.hot = Some(hot);
        write_valid_companion(&dir, name, &spec)
    };

    // Valid profile: count 2, ids [1, 0], all in range.
    let valid = make(
        "valid.ninfer",
        hot_profile_bytes(HOT_PROFILE_MAGIC, 2, 2, &[1, 0]),
    );
    let info = validate_engram_at(&valid, &expected).unwrap();
    let hp = info.hot_profile.expect("valid hot profile");
    assert_eq!(hp.table_rows, 2);
    assert_eq!(hp.count, 2);
    assert_eq!(hp.corpus_tokens, 100);
    assert_eq!(hp.bytes, HOT_PROFILE_HEADER_BYTES + 2 * 4);
    assert_eq!(info.table_bytes, 2 * 144);
    assert_eq!(info.table_abs_offset % 4096, 0);

    // Bad magic.
    let bad_magic = make(
        "bad-magic.ninfer",
        hot_profile_bytes(b"NFNGHOT0", 2, 1, &[0]),
    );
    let err = validate_engram_at(&bad_magic, &expected)
        .unwrap_err()
        .to_string();
    assert!(err.contains("magic") && err.contains("NFNGHOT1"), "{err}");

    // Truncated hot-profile resource (shorter than the 40-byte header).
    let truncated = make("truncated.ninfer", vec![0xAB; 20]);
    let err = validate_engram_at(&truncated, &expected)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("shorter than") && err.contains("header"),
        "{err}"
    );

    // Header count says 2 ids, but the resource only carries 1 id (bytes mismatch).
    let count_mismatch = make(
        "count-mismatch.ninfer",
        hot_profile_bytes(HOT_PROFILE_MAGIC, 2, 2, &[0]),
    );
    let err = validate_engram_at(&count_mismatch, &expected)
        .unwrap_err()
        .to_string();
    assert!(err.contains("requires") && err.contains("bytes"), "{err}");

    // Row id equal to table rows is out of range.
    let oob = make(
        "oob-id.ninfer",
        hot_profile_bytes(HOT_PROFILE_MAGIC, 2, 1, &[2]),
    );
    let err = validate_engram_at(&oob, &expected).unwrap_err().to_string();
    assert!(err.contains("outside") && err.contains("row id"), "{err}");

    // Header table_rows must match the table object row count.
    let wrong_rows = make(
        "wrong-table-rows.ninfer",
        hot_profile_bytes(HOT_PROFILE_MAGIC, 3, 1, &[0]),
    );
    let err = validate_engram_at(&wrong_rows, &expected)
        .unwrap_err()
        .to_string();
    assert!(err.contains("table_rows") && err.contains("rows"), "{err}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_engram_companion_rejects_field_shape_and_byte_mismatches() {
    let dir = temp_dir("mismatch");
    let expected = small_expectation(2, &[1, 1], Some(TEST_ENGRAM_SHA));

    // Matching digest (case-insensitive) succeeds.
    let ok = CompanionSpec::valid(2, &[1, 1], Some(&TEST_ENGRAM_SHA.to_uppercase()));
    let ok_path = write_valid_companion(&dir, "ok.ninfer", &ok);
    assert!(validate_engram_at(&ok_path, &expected).is_ok());

    // Rows mismatch vs expectation.
    let rows = CompanionSpec::valid(2, &[1, 1], Some(TEST_ENGRAM_SHA));
    let rows_path = write_valid_companion(&dir, "rows.ninfer", &rows);
    let wrong_rows = small_expectation(3, &[1, 1], Some(TEST_ENGRAM_SHA));
    let err = validate_engram_at(&rows_path, &wrong_rows)
        .unwrap_err()
        .to_string();
    assert!(err.contains("rows 2") || err.contains("rows"), "{err}");

    // Format mismatch between config and expectation.
    let mut format = CompanionSpec::valid(2, &[1, 1], Some(TEST_ENGRAM_SHA));
    format.cfg_format = "gguf_q8_0".into();
    let format_path = write_valid_companion(&dir, "format.ninfer", &format);
    let err = validate_engram_at(&format_path, &expected)
        .unwrap_err()
        .to_string();
    assert!(err.contains("format") && err.contains("gguf_q8_0"), "{err}");

    // Shape mismatch: config row_width says 256 but the table object is [2, 128].
    let mut shape = CompanionSpec::valid(2, &[1, 1], Some(TEST_ENGRAM_SHA));
    shape.tensor_shape = Some(vec![2, 128]);
    let shape_path = write_valid_companion(&dir, "shape.ninfer", &shape);
    let err = validate_engram_at(&shape_path, &expected)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("shape") || err.contains("byte length"),
        "{err}"
    );

    // Byte-length mismatch: object claims one byte short of its shape needs.
    let mut bytes = CompanionSpec::valid(2, &[1, 1], Some(TEST_ENGRAM_SHA));
    bytes.tensor_bytes = Some(2 * 144 - 1);
    let bytes_path = write_valid_companion(&dir, "bytes.ninfer", &bytes);
    let err = validate_engram_at(&bytes_path, &expected)
        .unwrap_err()
        .to_string();
    assert!(err.contains("byte") || err.contains("288"), "{err}");

    // Missing engram/table binding.
    let mut no_binding = CompanionSpec::valid(2, &[1, 1], Some(TEST_ENGRAM_SHA));
    no_binding.include_table_binding = false;
    let no_binding_path = write_valid_companion(&dir, "no-binding.ninfer", &no_binding);
    let err = validate_engram_at(&no_binding_path, &expected)
        .unwrap_err()
        .to_string();
    assert!(err.contains("engram/table"), "{err}");

    // Digest policy: main declares table_sha256, companion must declare the same.
    let missing_sha = CompanionSpec::valid(2, &[1, 1], None);
    let missing_path = write_valid_companion(&dir, "missing-sha.ninfer", &missing_sha);
    let missing_file = LegacyV3File::open(&missing_path).unwrap();
    assert!(!engram_config_matches(&missing_file, &expected));
    let err = validate_engram_at(&missing_path, &expected)
        .unwrap_err()
        .to_string();
    assert!(err.contains("missing table_sha256"), "{err}");

    let mut wrong_sha = CompanionSpec::valid(2, &[1, 1], Some("deadbeef"));
    wrong_sha.cfg_sha = Some("deadbeef".into());
    let wrong_path = write_valid_companion(&dir, "wrong-sha.ninfer", &wrong_sha);
    let wrong_file = LegacyV3File::open(&wrong_path).unwrap();
    assert!(!engram_config_matches(&wrong_file, &expected));
    let err = validate_engram_at(&wrong_path, &expected)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("table_sha256") && err.contains("does not match"),
        "{err}"
    );

    // A companion that declines to require a digest still validates when the
    // main expectation does not declare one.
    let no_sha_expectation = small_expectation(2, &[1, 1], None);
    assert!(validate_engram_at(&missing_path, &no_sha_expectation).is_ok());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_engram_companion_sibling_discovery_rejects_ambiguity() {
    let dir = temp_dir("ambiguous");
    let main = main_header_with_expectation(&dir, "Main-Model.ninfer", 2, &[1, 1], TEST_ENGRAM_SHA);
    let file = LegacyV3File::open(&main).unwrap();
    let spec = CompanionSpec::valid(2, &[1, 1], Some(TEST_ENGRAM_SHA));

    // No companion yet.
    assert!(find_companion_engram(&dir, &main, &file, None)
        .unwrap()
        .is_none());

    // One valid sibling is selected deterministically.
    let a = write_valid_companion(&dir, "engram-a.ninfer", &spec);
    let found = find_companion_engram(&dir, &main, &file, None)
        .unwrap()
        .unwrap();
    assert_eq!(found.path, a);

    // A malformed/mismatching sibling is skipped, not treated as ambiguous.
    let mut bad = spec.clone();
    bad.cfg_sha = None;
    write_valid_companion(&dir, "engram-bad.ninfer", &bad);
    let found = find_companion_engram(&dir, &main, &file, None)
        .unwrap()
        .unwrap();
    assert_eq!(found.path, a);

    // A second fully valid sibling is ambiguous; explicit selection still works.
    let b = write_valid_companion(&dir, "engram-b.ninfer", &spec);
    let err = find_companion_engram(&dir, &main, &file, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("ambiguous"), "{err}");
    assert!(
        err.contains("engram-a.ninfer") && err.contains("engram-b.ninfer"),
        "{err}"
    );
    let explicit = find_companion_engram(&dir, &main, &file, Some(&b))
        .unwrap()
        .unwrap();
    assert_eq!(explicit.path, b);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_engram_explicit_table_rejected_for_gguf_and_qwen4() {
    let dir = temp_dir("explicit-other");
    let dummy_table = dir.join("engram.ninfer");
    fs::write(&dummy_table, b"not opened").unwrap();
    let opts = OpenOptions::default();

    // GGUF: explicit --engram-table is rejected before opening the GGUF.
    let gguf = dir.join("tiny.gguf");
    fs::write(&gguf, b"not opened").unwrap();
    let err = open_model_with_engram_opt(&gguf, &opts, Some(&dummy_table), true)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("--engram-table") && err.contains("GGUF"),
        "{err}"
    );

    // Qwen4 legacy v3: explicit --engram-table is rejected with a Qwen4 hint.
    let payload = vec![0u8; HEADER_PAYLOAD_BYTES as usize];
    let meta = json!({
        "components": {"text": {
            "config": {
                "architectures": ["Qwen4ExpForCausalLM"],
                "model_type": "qwen4_exp_text"
            },
            "resources": {}
        }},
        "objects": [],
        "bindings": {},
        "files": [{"path": null, "payload_bytes": payload.len()}]
    });
    let qwen = dir.join("qwen4.ninfer");
    fs::write(
        &qwen,
        build_container_bytes(meta.to_string().as_bytes(), &payload),
    )
    .unwrap();
    let err = open_model_with_engram_opt(&qwen, &opts, Some(&dummy_table), true)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("--engram-table") && err.contains("Qwen4"),
        "{err}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_engram_companion_inspect_validates_table_and_shape() {
    let dir = temp_dir("inspect-engram");
    let mut valid = CompanionSpec::valid(2, &[1, 1], Some(TEST_ENGRAM_SHA));
    valid.hot = Some(hot_profile_bytes(HOT_PROFILE_MAGIC, 2, 1, &[1]));
    let path = write_valid_companion(&dir, "engram.ninfer", &valid);
    let report = inspect(&path).unwrap();
    assert_eq!(
        report.architecture.as_deref(),
        Some("DeepseekV41EngramTable")
    );
    assert!(
        !report.loadable,
        "standalone companion must stay inspect-only"
    );
    assert!(
        report.warnings.iter().any(|w| {
            w.contains("engram companion container validated") && w.contains("2 rows x 256")
        }),
        "{:?}",
        report.warnings
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|w| { w.contains("engram table validated") && w.contains("288 bytes") }),
        "{:?}",
        report.warnings
    );
    assert!(report.hint.unwrap().contains("component-only"));

    // Shape corruption is reported by inspect (no longer a dead branch) and
    // keeps loadable: false inspect-only semantics.
    let mut bad = CompanionSpec::valid(2, &[1, 1], Some(TEST_ENGRAM_SHA));
    bad.tensor_shape = Some(vec![2, 128]);
    let bad_path = write_valid_companion(&dir, "engram-bad.ninfer", &bad);
    let report = inspect(&bad_path).unwrap();
    assert_eq!(
        report.architecture.as_deref(),
        Some("DeepseekV41EngramTable")
    );
    assert!(!report.loadable);
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("engram companion validation failed") && w.contains("shape")),
        "{:?}",
        report.warnings
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_degraded_open_skips_companion_resolution_entirely() {
    let dir = temp_dir("degraded-skip");
    let main = main_header_with_expectation(&dir, "Main-Model.ninfer", 2, &[1, 1], TEST_ENGRAM_SHA);
    let spec = CompanionSpec::valid(2, &[1, 1], Some(TEST_ENGRAM_SHA));
    // Two valid siblings would be an ambiguity error if discovery ran.
    let _a = write_valid_companion(&dir, "engram-a.ninfer", &spec);
    let _b = write_valid_companion(&dir, "engram-b.ninfer", &spec);
    let opts = OpenOptions::default();
    // require_engram=false skips discovery and explicit-table validation; this
    // minimal main then fails later in geometry validation, not on companions.
    let err = open_model_with_engram_opt(&main, &opts, None, false)
        .unwrap_err()
        .to_string();
    assert!(!err.contains("ambiguous"), "{err}");
    assert!(!err.to_lowercase().contains("companion"), "{err}");
    // Explicit path is ignored in degraded mode (even a nonexistent one).
    let missing = dir.join("does-not-exist.ninfer");
    let err = open_model_with_engram_opt(&main, &opts, Some(&missing), false)
        .unwrap_err()
        .to_string();
    assert!(!err.contains("does-not-exist"), "{err}");
    assert!(!err.to_lowercase().contains("companion"), "{err}");
    // With require_engram=true the same directory reports the ambiguity.
    let err = open_model_with_engram_opt(&main, &opts, None, true)
        .unwrap_err()
        .to_string();
    assert!(err.contains("ambiguous"), "{err}");
    let _ = fs::remove_dir_all(&dir);
}

/// A container with a tiny vision tower: every value of the text model is
/// missing, which the projector does not need.
fn write_vision_container(dir: &std::path::Path, name: &str, edit: impl Fn(&mut Value)) -> PathBuf {
    let (hidden, inner, patch, text, layers) = (16, 24, 4, 12, 2);
    let mut shapes: Vec<(String, Vec<usize>)> = vec![
        ("patch_embedding".into(), vec![hidden, 3 * patch * patch]),
        ("patch_bias".into(), vec![hidden]),
        ("final_norm".into(), vec![hidden]),
        ("aligner/up".into(), vec![text, 9 * hidden]),
        ("aligner/up_bias".into(), vec![text]),
        ("aligner/out".into(), vec![text, text]),
        ("aligner/out_bias".into(), vec![text]),
        ("image_start".into(), vec![text]),
        ("image_end".into(), vec![text]),
        ("image_newline".into(), vec![text]),
        ("image_router_bias".into(), vec![4, 6]),
    ];
    for layer in 0..layers {
        for (part, shape) in [
            ("attention_norm", vec![hidden]),
            ("attention/qkv", vec![3 * hidden, hidden]),
            ("attention/qkv_bias", vec![3 * hidden]),
            ("attention/output", vec![hidden, hidden]),
            ("attention/output_bias", vec![hidden]),
            ("mlp_norm", vec![hidden]),
            ("mlp/gate", vec![inner, hidden]),
            ("mlp/up", vec![inner, hidden]),
            ("mlp/down", vec![hidden, inner]),
        ] {
            shapes.push((format!("layers/{layer}/{part}"), shape));
        }
    }
    let mut payload: Vec<u8> = Vec::new();
    let mut objects = Vec::new();
    let mut bindings = serde_json::Map::new();
    for (i, (part, shape)) in shapes.iter().enumerate() {
        // Every tensor holds its own number.
        payload.resize(payload.len().next_multiple_of(64), 0);
        let offset = payload.len();
        for _ in 0..shape.iter().product::<usize>() {
            payload.extend_from_slice(&(i as f32).to_le_bytes());
        }
        objects.push(json!({
            "id": format!("tensor/{part}"),
            "kind": "tensor",
            "shape": shape,
            "format": "fp32",
            "layout": "contiguous_le_v1",
            "offset": offset,
            "bytes": payload.len() - offset,
        }));
        bindings.insert(
            format!("vision/{part}"),
            json!({ "object": format!("tensor/{part}") }),
        );
    }
    let mut meta = json!({
        "components": {"vision": {"config": {
            "architectures": ["DeepseekV41VisionModel"],
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": layers,
            "hidden_size": hidden,
            "num_attention_heads": 2,
            "intermediate_size": inner,
            "patch_size": patch,
            "downsample_ratio": 3,
            "max_image_tokens": 64,
            "min_pixels": 144,
            "rope_theta": 10000.0,
            "max_wh_ratio": null,
            "image_token_id": 7,
            "projection_dim": text,
            "rms_norm_eps": 1e-6,
        }, "resources": {}}},
        "objects": objects,
        "bindings": bindings,
        "files": [{"path": null, "payload_bytes": payload.len()}]
    });
    edit(&mut meta);
    let path = dir.join(name);
    fs::write(
        &path,
        build_container_bytes(meta.to_string().as_bytes(), &payload),
    )
    .unwrap();
    path
}

#[test]
fn deepseek_v41_vision_component_opens_as_a_projector() {
    let dir = temp_dir("vision");
    let path = write_vision_container(&dir, "tower.ninfer", |_| {});
    let (gguf, cfg, layout) = MmprojConfig::open(&path).unwrap();
    assert_eq!(cfg.projector_type, VisionProjector::DeepSeekV41);
    assert_eq!((cfg.patch_size, cfg.spatial_merge_size), (4, 3));
    assert_eq!(cfg.temporal_patch_size, 1);
    assert_eq!(cfg.image_min_pixels, 144);
    assert_eq!(cfg.image_max_pixels, 64 * 12 * 12);
    assert_eq!(cfg.layer_norm_eps, 1e-6);
    assert_eq!((layout.text_hidden_size, layout.tensor_count), (12, 29));
    // Names point at the bytes of the right bindings.
    let kernel = gguf.tensor("v.patch_embd.weight").unwrap();
    assert_eq!(kernel.dims, vec![4, 4, 3, 16]);
    for (name, value) in [
        ("v.patch_embd.weight", 0.0),
        ("mm.2.weight", 5.0),
        ("mm.image_newline", 9.0),
        ("mm.router_bias", 10.0),
        ("v.blk.0.ffn_gate.weight", 17.0),
        ("v.blk.0.ffn_up.weight", 18.0),
        ("v.blk.1.ffn_down.weight", 28.0),
    ] {
        let values = gguf.tensor_f32(name).unwrap();
        assert!(values.iter().all(|&v| v == value), "{name}: {}", values[0]);
    }

    type Edit = fn(&mut Value);
    let broken: [(&str, Edit, &str); 4] = [
        (
            "shape",
            |m| m["components"]["vision"]["config"]["intermediate_size"] = json!(23),
            "ffn_gate",
        ),
        (
            "key",
            |m| m["components"]["vision"]["config"]["patch_size"] = json!("4"),
            "patch_size",
        ),
        (
            "count",
            |m| {
                m["bindings"]
                    .as_object_mut()
                    .unwrap()
                    .remove("vision/image_end");
            },
            "28 tensors instead of 29",
        ),
        (
            "other",
            |m| m["components"]["vision"]["config"]["model_type"] = json!("other"),
            "no DeepSeek-V4.1 vision tower",
        ),
    ];
    for (name, edit, message) in broken {
        let path = write_vision_container(&dir, name, edit);
        let err = MmprojConfig::open(&path).unwrap_err().to_string();
        assert!(err.contains(message), "{name}: {err}");
    }
    let _ = fs::remove_dir_all(&dir);
}

fn env_path(key: &str, test: &str) -> Option<PathBuf> {
    match std::env::var_os(key) {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            eprintln!("skipping {test}: {key} is not set");
            None
        }
    }
}

const FRANCE_PROMPT_IDS: &[u32] = &[3085, 344, 270, 6102, 294, 8760, 33];
const FRANCE_THINKING_PROMPT_IDS: &[u32] = &[
    0, 128799, 77666, 288, 9504, 482, 28, 223, 2402, 343, 16801, 223, 19, 15, 1457, 14, 270, 4077,
    270, 1990, 14, 270, 850, 15146, 270, 22805, 868, 128803, 3085, 344, 270, 6102, 294, 8760, 33,
    128804, 128821,
];
const FRANCE_CHAT_PROMPT_IDS: &[u32] = &[
    0, 128803, 3085, 344, 270, 6102, 294, 8760, 33, 128804, 128822,
];

#[test]
fn real_deepseek_v41_inspect_open_and_tokenizer_goldens() {
    let Some(main_path) = env_path(
        "LOKI_DEEPSEEK_V41_MODEL",
        "real_deepseek_v41_inspect_open_and_tokenizer_goldens",
    ) else {
        return;
    };
    let engram_path = env_path(
        "LOKI_DEEPSEEK_V41_ENGRAM",
        "real_deepseek_v41_inspect_open_and_tokenizer_goldens",
    );
    let started = std::time::Instant::now();
    let report = inspect(&main_path).unwrap();
    let elapsed = started.elapsed();
    eprintln!("inspect {} took {:?}", main_path.display(), elapsed);
    // Header-only in release; debug builds also re-synthesize the tokenizer
    // metadata (6.4 MB tokenizer.json) and validate the hot profile.
    let limit_secs = if cfg!(debug_assertions) { 20 } else { 5 };
    assert!(elapsed.as_secs() < limit_secs, "inspect took {elapsed:?}");
    assert_eq!(report.format, "legacy_v3");
    assert_eq!(report.architecture.as_deref(), Some("deepseek_v41"));
    assert_eq!(report.tensor_count, 1218);
    assert_eq!(report.resources.len(), 6);
    assert!(
        report.warnings.iter().any(|w| w.contains("deepseek_v41 adapter: consumed 1037 container bindings (299 vision bindings apart) -> 1039 GGUF tensors; direct loading materializes 0 bytes")),
        "{:?}",
        report.warnings
    );
    if let Some(engram) = &engram_path {
        assert!(report.loadable, "hint: {:?}", report.hint);
        let eng_name = engram.file_name().unwrap().to_string_lossy().into_owned();
        assert!(
            report.warnings.iter().any(|w| w
                .contains("companion component-only container found nearby:")
                && w.contains(&eng_name)),
            "{:?}",
            report.warnings
        );
        let eng_report = inspect(engram).unwrap();
        eprintln!(
            "inspect {} warnings: {:?}",
            engram.display(),
            eng_report.warnings
        );
        assert_eq!(eng_report.tensor_count, 1);
        assert_eq!(eng_report.resources, vec!["resource/engram/hot_profile"]);
        assert_eq!(
            eng_report.architecture.as_deref(),
            Some("DeepseekV41EngramTable")
        );
    }

    let opts = OpenOptions::default();
    let opened = if let Some(engram) = &engram_path {
        open_model_with_engram(&main_path, &opts, Some(engram)).unwrap()
    } else {
        match open_model_with_engram(&main_path, &opts, None) {
            Ok(o) => o,
            Err(FormatError::NotLoadable { hint, .. }) => {
                eprintln!("no companion found; hint: {hint:?}");
                return;
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    };
    assert_eq!(opened.format_label(), "legacy_v3");
    assert_eq!(opened.materialized_bytes, 0);
    assert!(opened.engram_companion.is_some());
    assert_eq!(opened.gguf.architecture(), Some("deepseek_v41"));
    assert_eq!(opened.gguf.tensor_names().count(), 1039);
    let names: Vec<&str> = opened.gguf.tensor_names().collect();
    for key in [
        "token_embd.weight",
        "output.weight",
        "output_norm.weight",
        "blk.0.hc_attn_fn.weight",
        "blk.0.attn_q_a.weight",
        "blk.0.attn_kv.weight",
        "blk.2.attn_compressor_gate.weight",
        "blk.20.attn_compressor_kv.weight",
        "blk.20.indexer.attn_k.weight",
        "blk.24.indexer.attn_q_b.weight",
        "blk.32.attn_output_b.weight",
        "blk.39.attn_output_b.weight",
        "blk.1.engram_kv.weight",
        "blk.14.engram_gate.weight",
        "engram_table.weight",
        "engram_token_map",
        "dspark.fc.weight",
        "dspark.blk.2.ffn_down_exps.weight",
        "dspark.markov_head.weight",
    ] {
        assert!(names.contains(&key), "missing tensor {key}");
    }
    // Spot-check dims and types.
    let t = opened.gguf.tensor("token_embd.weight").unwrap();
    assert_eq!(t.dims, vec![5120, 129280]);
    assert_eq!(t.ty, GgmlType::Q5_K);
    let t = opened.gguf.tensor("blk.0.attn_q_a.weight").unwrap();
    assert_eq!(t.dims, vec![5120, 1280]);
    assert_eq!(t.ty, GgmlType::Q8_0);
    let t = opened.gguf.tensor("blk.0.attn_kv.weight").unwrap();
    assert_eq!(t.dims, vec![5120, 512]);
    let t = opened.gguf.tensor("blk.0.attn_q_b.weight").unwrap();
    assert_eq!(t.dims, vec![1280, 32768]);
    assert_eq!(t.ty, GgmlType::Q5_K);
    let t = opened.gguf.tensor("blk.0.attn_output_b.weight").unwrap();
    assert_eq!(t.dims, vec![8192, 5120]);
    assert_eq!(t.ty, GgmlType::Q8_0);
    let t = opened.gguf.tensor("blk.32.attn_output_b.weight").unwrap();
    assert_eq!(t.ty, GgmlType::Q5_K);
    let t = opened.gguf.tensor("blk.0.ffn_gate_up_exps.weight").unwrap();
    assert_eq!(t.dims, vec![5120, 4608, 384]);
    assert_eq!(t.ty, GgmlType::IQ1_M);
    let t = opened.gguf.tensor("blk.0.ffn_down_exps.weight").unwrap();
    assert_eq!(t.dims, vec![2304, 5120, 384]);
    let t = opened.gguf.tensor("blk.0.exp_probs_b.bias").unwrap();
    assert_eq!(t.dims, vec![384]);
    let t = opened.gguf.tensor("engram_table.weight").unwrap();
    assert_eq!(t.dims, vec![256, 768022850]);
    assert_eq!(t.ty, GgmlType::IQ4_NL);
    assert_eq!(t.byte_len, 110_595_290_400);
    let t = opened.gguf.tensor("engram_token_map").unwrap();
    assert_eq!(t.dims, vec![129280]);
    assert_eq!(t.ty, GgmlType::I32);
    let t = opened.gguf.tensor("dspark.fc.weight").unwrap();
    assert_eq!(t.dims, vec![15360, 5120]);
    assert_eq!(t.ty, GgmlType::Q8_0);
    let t = opened
        .gguf
        .tensor("dspark.blk.1.ffn_gate_up_exps.weight")
        .unwrap();
    assert_eq!(t.dims, vec![5120, 4608, 128]);
    assert_eq!(t.ty, GgmlType::MXFP4);
    let t = opened.gguf.tensor("dspark.markov_embed.weight").unwrap();
    assert_eq!(t.dims, vec![256, 129280]);
    assert_eq!(t.ty, GgmlType::BF16);

    // Metadata whitelist spot checks.
    assert_eq!(
        opened.gguf.get_str("deepseek_v41.rope.scaling.type"),
        Some("yarn")
    );
    assert_eq!(
        opened.gguf.get_str("tokenizer.ggml.pre"),
        Some("deepseek-v41")
    );
    assert_eq!(
        opened.gguf.get_bool("deepseek_v41.engram.hot_profile"),
        Some(true)
    );
    assert_eq!(
        opened.gguf.get_bool("deepseek_v41.table_attached"),
        Some(true)
    );
    let ratios = opened
        .gguf
        .get("deepseek_v41.attention.compress_ratios")
        .unwrap()
        .as_i32_array()
        .unwrap();
    assert_eq!(ratios.len(), 40);
    assert_eq!(&ratios[..4], &[0, 0, 2, 2]);
    assert_eq!(ratios[39], 1);

    // Zero-copy byte equality against the container's resolved binding offsets.
    let legacy = LegacyV3File::open(&main_path).unwrap();
    let check = |tensor: &str, binding: &str| {
        let b = legacy.binding(binding).unwrap();
        let r = legacy.resolve(b).unwrap();
        let mut f = std::fs::File::open(&main_path).unwrap();
        use std::io::{Read, Seek, SeekFrom};
        f.seek(SeekFrom::Start(r.abs_offset)).unwrap();
        let mut sample = vec![0u8; 256];
        f.read_exact(&mut sample).unwrap();
        let got = opened.gguf.tensor_bytes(tensor).unwrap();
        assert_eq!(
            &got[..256],
            &sample[..],
            "byte mismatch for {tensor} vs {binding}"
        );
    };
    check("token_embd.weight", "text/token_embedding");
    check("blk.0.attn_q_a.weight", "text/layers/0/attention/query_a");
    check("blk.0.attn_kv.weight", "text/layers/0/attention/kv");
    check(
        "blk.2.attn_compressor_gate.weight",
        "text/layers/2/attention/compressor/gate",
    );
    check(
        "blk.32.attn_output_b.weight",
        "text/layers/32/attention/output_b",
    );
    check(
        "blk.0.ffn_gate_shexp.weight",
        "text/layers/0/moe/shared_gate",
    );
    check("blk.0.ffn_up_shexp.weight", "text/layers/0/moe/shared_up");
    check(
        "dspark.blk.1.attn_output_a.weight",
        "dspark/layers/1/attention/output_a",
    );
    if let Some(engram) = &engram_path {
        let legacy_e = LegacyV3File::open(engram).unwrap();
        let b = legacy_e.binding("engram/table").unwrap();
        let r = legacy_e.resolve(b).unwrap();
        let mut f = std::fs::File::open(engram).unwrap();
        use std::io::{Read, Seek, SeekFrom};
        f.seek(SeekFrom::Start(r.abs_offset)).unwrap();
        let mut sample = vec![0u8; 288];
        f.read_exact(&mut sample).unwrap();
        let got = opened.gguf.tensor_bytes("engram_table.weight").unwrap();
        assert_eq!(&got[..288], &sample[..]);
    }
    let map = opened.gguf.tensor_bytes("engram_token_map").unwrap();
    let first = i32::from_le_bytes(map[0..4].try_into().unwrap()) as u32;
    assert!(first < 99092);

    // Tokenizer goldens from the official encoding.py / HF reference.
    let tok = Tokenizer::from_gguf(&opened.gguf).unwrap();
    assert_eq!(tok.pre_type(), "deepseek-v41");
    assert_eq!(tok.vocab_size(), 129280);
    assert_eq!(tok.bos_token_id(), Some(BOS_TOKEN));
    assert_eq!(tok.eos_token_id(), Some(EOS_TOKEN));
    assert_eq!(tok.pad_token_id(), Some(PAD_TOKEN));
    assert_eq!(tok.token(0), Some("<｜begin▁of▁sentence｜>"));
    assert_eq!(tok.token(1), Some("<｜end▁of▁sentence｜>"));
    assert_eq!(tok.token(2), Some("<｜▁pad▁｜>"));
    assert_eq!(
        tok.encode_ordinary("What is the capital of France?"),
        FRANCE_PROMPT_IDS
    );
    assert_eq!(
        tok.encode_ordinary("Hello, world! 12345 中文"),
        vec![19923, 14, 2058, 3, 223, 6895, 1883, 223, 21134]
    );
    let thinking_prompt = "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>What is the capital of France?<｜Assistant｜><think>";
    assert_eq!(tok.encode(thinking_prompt), FRANCE_THINKING_PROMPT_IDS);
    let chat_prompt =
        "<｜begin▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜></think>";
    assert_eq!(tok.encode(chat_prompt), FRANCE_CHAT_PROMPT_IDS);
    assert_eq!(
        tok.decode(FRANCE_PROMPT_IDS, true),
        "What is the capital of France?"
    );
    assert_eq!(tok.special_token_id("<｜User｜>"), Some(128803));
    assert_eq!(tok.special_token_id("<｜Assistant｜>"), Some(128804));
    assert_eq!(tok.special_token_id("<think>"), Some(128821));

    // Companion discovery without an explicit path (when the files share a dir).
    if let Some(engram) = &engram_path {
        if engram.parent() == main_path.parent() {
            let file = LegacyV3File::open(&main_path).unwrap();
            let found = find_companion_engram(main_path.parent().unwrap(), &main_path, &file, None)
                .unwrap()
                .expect("sibling companion must be discovered");
            assert_eq!(found.rows, TABLE_ROWS);
            assert_eq!(found.row_width, 256);
            assert!(found.hot_profile.is_some());
            let hp = found.hot_profile.as_ref().unwrap();
            assert_eq!(hp.table_rows, TABLE_ROWS);
            assert!(hp.count > 0);
            assert_eq!(hp.bytes, HOT_PROFILE_HEADER_BYTES + hp.count * 4);
            // Seed a small hot-row prefix and validate its ids are in range.
            let prefix =
                loki_formats::engram_companion::read_hot_profile_prefix(&found.path, hp, 64)
                    .unwrap();
            assert_eq!(prefix.len(), 64);
            assert!(prefix.iter().all(|&id| u64::from(id) < TABLE_ROWS));
        }
    }

    // Degraded open (no table required) skips companion resolution entirely:
    // no companion is attached, and even a nonexistent explicit table path is
    // ignored rather than opened/validated.
    let opened_degraded =
        open_model_with_engram_opt(&main_path, &opts, engram_path.as_deref(), false).unwrap();
    assert_eq!(opened_degraded.materialized_bytes, 0);
    assert!(opened_degraded.engram_companion.is_none());
    assert!(opened_degraded
        .warnings
        .iter()
        .any(|w| w.contains("degraded mode")));
    let missing = main_path
        .parent()
        .unwrap()
        .join("loki-missing-engram-companion.ninfer");
    let opened_skip = open_model_with_engram_opt(&main_path, &opts, Some(&missing), false).unwrap();
    assert!(opened_skip.engram_companion.is_none());

    // Convert rejects DeepSeek legacy v3 with a clear two-container hint.
    let out = std::env::temp_dir().join(format!("loki-ds41-convert-{}.gguf", std::process::id()));
    match loki_formats::convert_to_gguf(&main_path, &out, &ConvertOptions::default()).unwrap_err() {
        FormatError::UnsupportedFormat { detail, hint } => {
            assert!(detail.contains("two containers"), "{detail}");
            assert!(detail.contains("streaming writer"), "{detail}");
            assert!(detail.contains("241 GiB"), "{detail}");
            let hint = hint.unwrap_or_default();
            assert!(hint.contains("directly"), "hint: {hint}");
            assert!(hint.contains("--engram-table"), "hint: {hint}");
            assert!(hint.contains("deferred"), "hint: {hint}");
        }
        other => panic!("expected UnsupportedFormat, got {other:?}"),
    }
}

// The golden prompt ids above come from the official reference tokenizer
// (`encoding.py` + HF tokenizers); the constants are referenced here so unused
// warnings stay quiet when the real-artifact test is skipped.
#[allow(dead_code)]
fn _golden_markers() -> (
    &'static [u8],
    &'static [u32],
    &'static [u32],
    &'static [u32],
) {
    (
        HOT_PROFILE_MAGIC,
        FRANCE_PROMPT_IDS,
        FRANCE_THINKING_PROMPT_IDS,
        FRANCE_CHAT_PROMPT_IDS,
    )
}
