# Model formats

Loki natively loads **GGUF** files and, since the multi-format Phase A work, can
load dense and MoE Hugging Face **SafeTensors** checkpoints directly through a
read-only **virtual GGUF view**. The engine, tokenizer, GPU/MoE execution paths,
paged KV cache, autosave/persistence and slot-cache fingerprints all keep
consuming `loki_gguf::GgufFile`; only the storage backing and tensor mapping are
synthesized by the `loki-formats` crate.

## Supported-format matrix

| Format | Detection | `loki inspect` | Direct load (`run`/`chat`/`bench`/`serve`/`info`/`tokenize`) | Notes |
|---|---|---|---|---|
| **GGUF** (v1–v3) | Yes (`.gguf`, `GGUF` magic) | Yes | **Yes** — unchanged native mmap parser | Existing GGUF parsing/validation/error behavior is byte-identical |
| **SafeTensors** single file | Yes (`.safetensors`, header sniff) | Yes | **Yes** for `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral` | Zero-copy mmap-backed virtual GGUF view; `config.json` and tokenizer files are read from the same directory |
| **SafeTensors** sharded / Hugging Face directory | Yes (`model.safetensors.index.json`, `model.safetensors`, or a single `*.safetensors`) | Yes | **Yes** (same architectures) | Index is cross-validated against every shard's header and tiling |
| **PyTorch `.bin`** (zip archive, single/sharded/HF dir) | Detected only | Planned | **Planned** (not yet in this build) | Direct loading returns a clear "planned for a future release" error |
| **Legacy-v3 container** | Detected only | Planned | **Planned** (not yet in this build) | Inspect/load support lands in a later phase |
| **Old GGML checkpoints** | Detected only | Planned (inspect-only) | No (inspect-only planned) | `ggml`/`ggjt`/`ggmf`/`ggla` magic |
| **ONNX** | Detected only | Planned (inspect-only) | No | `.onnx` |
| Other files (`.tflite`, `.pb`, HDF5, Paddle, …) | Not recognized | Error | No | Reported as unknown/unsupported |

> **Not yet implemented in this commit:** PyTorch `.bin` reading, legacy-v3
> container inspection/loading, `loki convert`, old-GGML/ONNX inspection. The
> `ModelFormat` enum, detection code and crate layout reserve those slots so
> later phases can plug in without changing the engine.

## CLI overview

```powershell
# Inspect any supported model without loading weights
loki inspect path\to\model.gguf
loki inspect path\to\hf-model-dir --json
loki inspect path\to\model-dspark-00001.safetensors --json

# Run / chat / bench / serve / info / tokenize accept a file OR a model directory
loki run path\to\hf-model-dir --prompt "The capital of France is" --max-tokens 32 --temperature 0
loki info path\to\hf-model-dir --device cpu
loki tokenize path\to\hf-model-dir "Hello world" --json
loki serve path\to\hf-model-dir --port 8080 --ctx-size 2048

# Materialization budget for gathers (MiB; default 16384 = 16 GiB)
loki --max-materialize-mib 4096 run path\to\hf-moe-dir --prompt "Hello"
# or LOKI_MAX_MATERIALIZE_MIB=4096
```

`loki inspect` reads only headers/config/tokenizer metadata; it never loads
tensor payloads. `loki info` loads through the engine on CPU to validate the
model and print `ModelInfo`, which now includes:

- `format`: `"gguf"`, `"safetensors"` (single file), or `"hf-dir"` (directory)
- `warnings`: non-fatal synthesis notes (for example, a tied output head reusing
  `token_embd.weight`)

The server `/props` endpoint echoes `format` and `warnings` in addition to the
existing backend/KV/MoE fields.

## Direct loading design

```
path → detect_format
  ├─ GGUF → GgufFile::open (existing code path, errors unchanged)
  └─ SafeTensors / HF dir → SafeTensorsModel → hf::{config,tensors,tokenizer}
        → virtual plan → GgufFile::from_virtual (zero-copy ranges + owned copies)
        → Engine::load (tokenizer/config/validate_model/backends unchanged)
```

- **Zero-copy first.** Hugging Face Linear weights are `[out, in]` row-major;
  GGML dims `[ne0, ne1]` describe the same bytes as `[in, out]` (dims reversed).
  Embeddings `[vocab, hidden]` map to `[hidden, vocab]`, and 1-D norms/biases are
  unchanged. Dense checkpoints therefore become a read-only virtual `GgufFile`
  whose tensors are `(buffer, offset, len)` slices of the mmap'd SafeTensors
  shards; no weight copies and no casts occur.
- **Materialization only for true gathers.** MoE expert stacking copies only
  when per-expert ranges are not adjacent in the same shard; if all experts of
  a projection are contiguous in expert order they coalesce into one zero-copy
  range. Fused `gate_up_proj` tensors are split into gate/up tensors (a copy).
  Stacked 3-D expert tensors (`[E, out, in]`) already match the GGUF layout and
  stay zero-copy.
- **Hard budget.** Planned copies are summed before copying. If
  `materialized_bytes > max_materialize_bytes` the load fails with
  `MaterializationRequired { needed, budget }` and a hint to raise
  `--max-materialize-mib` (the planned `loki convert` command is not yet available). The default
  budget is 16 GiB. The CLI parses the MiB value once with checked overflow arithmetic, so huge
  values are rejected instead of wrapping.
  **Real-checkpoint note:** per-expert-interleaved Qwen3-MoE and Mixtral checkpoints store
  `experts.{e}.{proj}` tensors interleaved per expert (not grouped by projection), so expert
  ranges are not adjacent and do not coalesce zero-copy; their gate/up/down stacks are
  materialized within the budget. Large BF16 MoE checkpoints can therefore exceed the default
  16 GiB and be rejected with `MaterializationRequired` (raise `--max-materialize-mib` or use the
  planned conversion path once available).
- **Virtual view invariants.** `GgufFile::is_virtual() == true`, `version() == 3`,
  `alignment() == 1`, `data_offset() == 0`, `file_len()` is the sum of backing
  buffer bytes, and `TensorInfo.offset` is the segment index. All accessors
  (`tensor_bytes`, `tensor_f32`, `tensor_row_f32`, `matrix`, metadata getters)
  behave exactly as on a contiguous GGUF.
- **Fingerprints.** `Engine::load` uses the opened `source_bytes` (for GGUF this
  equals the file length) for slot-cache fingerprints; synthesized metadata
  includes `general.source_format = "safetensors"` to keep fingerprints stable.
  For virtual GGUF views the fingerprint excludes the display name (`general.name`
  metadata and the config name), so renaming a self-contained Hugging Face
  directory — whose fallback display name is the directory basename — does not
  change snapshot identity while `ModelInfo.name` still shows the directory
  name. Contiguous GGUF fingerprints are unchanged (they still include the name).
  `/props` and `ModelInfo` report the source format.

## Hugging Face configuration mapping

`config.json` is mapped to synthetic GGUF metadata matching the keys read by
`ModelConfig::from_gguf`:

| HF `model_type` / `architectures[0]` | Loki architecture | Notes |
|---|---|---|
| `llama` / `LlamaForCausalLM` | `llama` | Dense SwiGLU MLP |
| `mistral` / `MistralForCausalLM` | `mistral` | Dense SwiGLU MLP |
| `qwen2` / `Qwen2ForCausalLM` | `qwen2` | Attention biases supported |
| `qwen3` / `Qwen3ForCausalLM` | `qwen3` | Q/K RMSNorm (`q_norm`/`k_norm`) supported |
| `qwen3_moe` / `Qwen3MoeForCausalLM` | `qwen3moe` | Top-k experts, Q/K RMSNorm |
| `mixtral` / `MixtralForCausalLM` | `mixtral` | Top-k experts (`w1`/`w2`/`w3`) |

Mapped fields: `hidden_size` → `embedding_length`, `num_hidden_layers` →
`block_count`, `intermediate_size` / `moe_intermediate_size` →
`feed_forward_length` and `expert_feed_forward_length`,
`num_attention_heads` → `attention.head_count`, `num_key_value_heads` →
`attention.head_count_kv` (default = heads), `head_dim` →
`attention.key_length`/`value_length` (default = `hidden_size / heads`),
`rms_norm_eps` → `attention.layer_norm_rms_epsilon` (default `1e-5`),
`max_position_embeddings` → `context_length`, `rope_theta` → `rope.freq_base`
(default `10000.0`), `partial_rotary_factor` → `rope.dimension_count`,
`num_local_experts`/`num_experts` → `expert_count`, `num_experts_per_tok` →
`expert_used_count`, `logit_scale`, `final_logit_softcapping`,
`tie_word_embeddings`, `bos_token_id`/`eos_token_id`/`pad_token_id`
(fallbacks for tokenizer special ids), `_name_or_path` → `general.name`
(default: directory name), `general.source_format = "safetensors"`.

`rope_scaling`:

- absent / `null` / `rope_type: "default"` → no scaling metadata;
- `linear` → `rope.scaling.type = "linear"` + `rope.scaling.factor`;
- `yarn` → `rope.scaling.type = "yarn"`, `factor`,
  `original_context_length` (from `original_max_position_embeddings` or
  `max_position_embeddings`), `yarn_beta_fast`/`yarn_beta_slow`
  (`beta_fast`/`beta_slow`, defaults 32/1), and `yarn_log_multiplier` (`mscale`,
  default 1.0). The emitted `attn_factor` follows Hugging Face
  `_compute_yarn_parameters`: an explicit `attention_factor` wins; otherwise if
  both `mscale` and `mscale_all_dim` are present and non-zero the factor is
  `get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)` where
  `get_mscale(s, m) = 1 + 0.1*m*ln(s)` (1.0 for `s <= 1`); otherwise the paper
  default `get_mscale(factor, 1) = 1 + 0.1*ln(factor)` is emitted (factor 4 →
  1.138629...). `truncate: true` (default) is supported; `truncate: false` is
  rejected because the engine always truncates the correction range;
  `mscale`/`mscale_all_dim` must be finite and non-negative;
- `llama3`, `dynamic`, `longrope`, `mrope`, `su` and unknown types are rejected
  with clear errors.

Explicit rejections (never silently ignored): `use_sliding_window: true`, or a
non-null `sliding_window` without `use_sliding_window: false` (Qwen2.5-style
configs that carry a numeric window but explicitly disable it with
`use_sliding_window: false` are accepted, since the window is inert);
`hidden_act` other than `silu`; `mlp_bias: true`;
`shared_expert_intermediate_size > 0`; `decoder_sparse_step != 1`;
non-empty `mlp_only_layers`; `rope_scaling.truncate: false`; Qwen3MoE without
`norm_topk_prob: true` (the engine always renormalizes selected top-k expert
weights, so missing or false `norm_topk_prob` is rejected); experts declared
for a dense architecture; and
unknown/unsupported `model_type`/`architectures` (including DSpark draft
components and Qwen4 Hugging Face checkpoints, each with a specific hint).
Mixtral routing is unaffected (`norm_topk_prob` is not required there).
`tie_word_embeddings: true` ignores a duplicate `lm_head.weight` (shape-checked)
with a warning; a missing `lm_head.weight` ties the output head to the token
embedding with a warning.

## Tensor name mapping

Accepted prefix schemes (all non-ignored tensors must share one scheme):
`model.`-prefixed towers (`model.layers...`, plus `lm_head.weight`), bare tower
names, and wrapped towers under `language_model.` or `model.language_model.`
(e.g. `language_model.model.layers...` + `language_model.lm_head.weight`).
`*.rotary_emb.inv_freq`, `*.rotary_emb.cos_cached` and
`*.rotary_emb.sin_cached` tensors are ignored. Unknown non-ignorable tensors,
shared-expert tensors, router biases and attention sinks are rejected naming the
tensor.

| HF tensor (after prefix strip) | GGUF tensor | GGUF dims from HF shape |
|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | `[V,H]` → `[H,V]` |
| `lm_head.weight` | `output.weight` | `[V,H]` → `[H,V]` |
| `model.norm.weight` | `output_norm.weight` | `[H]` |
| `model.layers.l.input_layernorm.weight` | `blk.l.attn_norm.weight` | `[H]` |
| `model.layers.l.post_attention_layernorm.weight` | `blk.l.ffn_norm.weight` | `[H]` |
| `self_attn.{q,k,v,o}_proj.weight` | `blk.l.attn_{q,k,v,output}.weight` | reversed |
| `self_attn.{q,k,v,o}_proj.bias` | `blk.l.attn_{q,k,v,output}.bias` | 1-D |
| `self_attn.q_norm.weight`, `k_norm.weight` | `blk.l.attn_q_norm.weight`, `attn_k_norm.weight` | `[head_dim]` |
| `mlp.{gate,up,down}_proj.weight` | `blk.l.ffn_{gate,up,down}.weight` | reversed |
| Qwen3MoE `mlp.gate.weight` | `blk.l.ffn_gate_inp.weight` | `[E,H]` → `[H,E]` |
| Qwen3MoE `mlp.experts.e.{gate,up,down}_proj.weight` | stacked `blk.l.ffn_{gate,up,down}_exps.weight` | `[H,ff,E]`, `[H,ff,E]`, `[ff,H,E]` |
| Qwen3MoE stacked 3-D `mlp.experts.{gate,up,down}_proj.weight` | same stacked names (zero-copy) | `[E,ff,H]` → `[H,ff,E]`; `[E,H,ff]` → `[ff,H,E]` |
| Qwen3MoE fused `mlp.experts.gate_up_proj(.weight)` (`[E,2*ff,H]`) + stacked `mlp.experts.down_proj(.weight)` (`[E,H,ff]`) or per-expert `mlp.experts.{e}.down_proj.weight` | gate/up split into `ffn_gate_exps`/`ffn_up_exps`; down stacked | `[H,ff,E]`, `[ff,H,E]` |

Fused Qwen3MoE checkpoints may name the stacked expert parameters with or without
a `.weight` suffix (Transformers v5 / raw-parameter style: `mlp.experts.gate_up_proj` and
`mlp.experts.down_proj`). Both forms are accepted; providing both `down_proj` and
`down_proj.weight` (or both `gate_up_proj` and `gate_up_proj.weight`) is rejected as ambiguous.
| Mixtral `block_sparse_moe.gate.weight` | `blk.l.ffn_gate_inp.weight` | `[E,H]` → `[H,E]` |
| Mixtral `block_sparse_moe.experts.e.{w1,w3,w2}.weight` | `ffn_{gate,up,down}_exps.weight` (w1=gate, w3=up, w2=down) | `[H,ff,E]`, `[H,ff,E]`, `[ff,H,E]` |

Every mapped tensor is shape-checked against the config-derived geometry
(embedding `[vocab_size, hidden]`, attention projection rows/columns, expert
`[ff_e, H]`/`[H, ff_e]`, 1-D lengths). Mixed dtypes across experts, missing
required tensors, duplicate mappings and layer indices out of range are rejected.

### Dtypes

SafeTensors dtypes map 1:1 to GGML element types:
`F64→F64`, `F32→F32`, `F16→F16`, `BF16→BF16`, `I64→I64`, `I32→I32`, `I16→I16`,
`I8→I8`. `U8`, `U16`, `U32`, `U64`, `BOOL`, `F8_E4M3`, `F8_E5M2` and `C64` are
rejected with `UnsupportedDType` naming the tensor. Tensor names indicating
GPTQ/AWQ/bitsandbytes/FP8 pre-quantization (`.qweight`, `.qzeros`, `.scales`,
`.g_idx`, `.weight_packed`, `.input_scale`, `.absmax`, `.quant_map`,
`weight_scale`, `weight_scale_inv`) are rejected first with `PreQuantized`.
Dense checkpoints may mix dtypes across tensors (e.g. BF16 weights with F32
norms), matching GGUF conventions.

## SafeTensors validation

- Header: 8-byte little-endian length, `2 <= n <= 100 MiB`, `8+n <= file_len`,
  strict JSON object, `__metadata__` string map, per-tensor `dtype`/`shape`/
  `data_offsets` only, duplicate tensor names rejected.
- Shapes: rank ≤ 8, no zero-sized dimensions, checked element-count and byte-size
  arithmetic over `u64`; supported dtype size must multiply out exactly.
- Offsets: 64-bit `[begin, end]`, `begin <= end <= data_len`, span equals
  `numel * dtype_size`; tensors sorted by `begin` must tile the whole data
  section with no overlap, gap or trailing bytes.
- Shards: `model.safetensors.index.json` must have a non-empty `weight_map`;
  shard names must be relative with no `..`/absolute/root components and must
  resolve inside the model directory; every shard is opened once, must contain
  exactly the tensors mapped to it (missing/extra reported as `Shard`), and
  `metadata.total_size` must equal the sum of shard tensor bytes.
- File discovery: `model.safetensors.index.json` → `model.safetensors` → the only
  `*.safetensors` file; multiple files without an index are rejected listing the
  candidates. Standalone `.safetensors` files read `config.json` and tokenizer
  files from their parent directory.

## Tokenizer and chat template

Tokenizers are synthesized into `tokenizer.ggml.*` metadata and consumed by the
existing `loki-tokenizer`:

- **Padded vocabularies.** Hugging Face checkpoints may have more embedding/output rows
  (`config.vocab_size`) than tokenizer vocabulary entries (e.g. Qwen2.5 sets `vocab_size`
  larger than the tokenizer's 151,665 entries). Synthesis pads `tokenizer.ggml.tokens` with
  `[PAD{id}]` entries and `tokenizer.ggml.token_type` with UNUSED (5) up to `vocab_size`
  (SentencePiece scores are padded with `0.0`), so engine validation succeeds while UNUSED
  tokens are excluded from merges/specials and encoding. A tokenizer larger than
  `config.vocab_size` is still rejected with a clear error.
- **Multiple EOS ids.** EOS ids are the deduplicated union, in deterministic order, of
  tokenizer_config token strings, `config.json` `eos_token_id` (int or list), and
  `generation_config.json` `eos_token_id` (int or list); all ids are stored in
  `tokenizer.ggml.eos_token_id` (scalar for one, array for several) and all stop greedy
  generation.
- **Input limits.** `tokenizer.json` is capped at 64 MiB, SentencePiece `tokenizer.model` at
  256 MiB, and sidecar JSON (`tokenizer_config.json`, `added_tokens.json`,
  `generation_config.json`) at 16 MiB; token id/vocabulary and added-token counts are bounded
  by 2,000,000 and merge rules by 1,000,000, with `Limits` errors before large allocations.

1. `tokenizer.json` (byte-level BPE, `model.type == "BPE"`) — dense id space
   required (no gaps, collisions rejected), merges as `"a b"` or `[a, b]`,
   `added_tokens` with `CONTROL` (special) or `USER_DEFINED` (non-special)
   types. The pre-tokenizer regex is classified against an explicit allowlist:
   `\p{M}` → `qwen4`, `\p{N}{1,3}` → `llama-bpe`, single `\p{N}` → `qwen2`,
   classic GPT-2 pattern or ByteLevel-only → `gpt2`; possessive `++` variants
   match the same classes. Unknown regexes, non-isolated/inverted splits,
   literal splits, non-BPE model types (`Unigram`/`WordPiece`/`WordLevel`) and
   unsupported pre-tokenizer components are rejected instead of guessed.
2. `tokenizer.model` (SentencePiece protobuf) — hand-written bounded protobuf
   reader; requires BPE trainer model type (`UNIGRAM`/`WORD`/`CHAR` rejected),
   validates piece types, finite scores, normalizer flags and UTF-8; maps
   SentencePiece types to GGUF types (`NORMAL=1`, `UNKNOWN=2`, `CONTROL=3`,
   `USER_DEFINED=4`, `BYTE→6`, `UNUSED→5`) and emits scores.
3. If neither file exists, loading fails with `MissingTokenizer` naming both
   expected files.

`tokenizer_config.json` supplies `bos_token`/`eos_token`/`pad_token`/`unk_token`
(string, `{content}`, or array), `add_bos_token`/`add_eos_token` (SentencePiece
defaults `add_bos=true`), `added_tokens_decoder` and `chat_template`
(string, `{name, template}` list preferring `default`, else the first).
`added_tokens.json` extends the vocabulary; `generation_config.json`
`eos_token_id` contributes to the EOS union as described above;
`chat_template.jinja` is a template fallback.
`bos_token_id`/`pad_token_id` from `config.json` are fallbacks when
`tokenizer_config.json` does not resolve a token string. Out-of-range ids are
warned about and ignored.

## Inspection (`loki inspect`)

`loki inspect <path> [--json]` prints a `ModelReport` (alias `ModelSummary`):
`format`, `container`, `path`, `architecture`, `name`, `tensor_count`,
`total_params`, `total_tensor_bytes`, `dtypes` histogram, `shards` (`file`,
`bytes`, `tensor_bytes`, `tensors`), `resources` (sidecar files present),
`loadable`, `hint`, and `warnings`. Detection, inspection and
`architecture_of()` (used by the CLI guard for explicit GPU-layer flags on
`qwen4exp`) are header-only.

Example: inspecting the 2.3 GB DSpark component shard in a model's `dspark/`
directory reports 97 tensors (27 BF16, 35 F8_E4M3, 35 U8), 2,301,852,674 tensor
bytes and `loadable: false` with the hint that this is a DSpark draft/auxiliary
component rather than a causal language model. Direct loading rejects it with
`UnsupportedArchitecture` before touching tensor payloads (and F8/U8 dtypes
would also be rejected if the architecture checked out).

## Limits and caveats

- Materializing non-adjacent MoE experts or fused `gate_up_proj` tensors can
  exceed RAM for large BF16 MoE checkpoints; the budget error points at raising
  `--max-materialize-mib` and notes that the planned `loki convert` command is
  not yet available (the streaming GGUF writer is already in
  `loki-gguf::GgufStreamBuilder`). Per-expert-interleaved Qwen3-MoE/Mixtral
  checkpoints do not coalesce zero-copy.
- Mmap-backed files assume no concurrent external truncation (same caveat as
  GGUF).
- `serde_json` silently overwrites duplicate JSON object keys in
  `model.safetensors.index.json` and `config.json`; SafeTensors headers
  themselves are parsed with a duplicate-detecting visitor.
- Inspect-only/planned formats (PyTorch `.bin`, legacy-v3 container, old GGML,
  ONNX) are detected and rejected with explicit "planned" errors in this build.
- Vision towers/mmproj, shared-expert MoE, sliding-window attention, non-SiLU
  activations, and pre-quantized GPTQ/AWQ/FP8/bitsandbytes checkpoints are not
  supported.

## Planned phases (not in this commit)

- **PyTorch `.bin`**: safe zip + pickle reader (stored zero-copy, deflate via
  pure-Rust `flate2`, strict pickle allowlist, sharded indexes).
- **Legacy-v3 container**: header/objects/bindings/resources reader and the
  canonical `qwen4exp` tensor mapping.
- **`loki convert`**: streaming GGUF writer with copy/f16/bf16/f32/quant targets
  built on `GgufStreamBuilder`; old-GGML and ONNX inspect-only readers.

## Testing

- `crates/loki-gguf`: virtual backing tests (zero-copy slices, owned payloads,
  multi-buffer ranges, quantized rows/matrix, validation errors, contiguous-path
  equivalence) and `GgufStreamBuilder` round-trips.
- `crates/loki-formats/tests/{safetensors,hf_mapping,inspect}.rs`: SafeTensors
  parser/corruptions/index/shard rules, real DSpark header test (path/env
  gated), config mapping and rejections (incl. YaRN default/mscale factors,
  `truncate:false`, `qwen3moe` `norm_topk_prob`), tensor mapping/coalescing/fused
  split (`.weight` and raw no-suffix names), budget enforcement, padded-vocab
  and multi-EOS tokenizer synthesis, tokenizer.json/merge caps, GPT-2/Qwen/
  SentencePiece tokenizer synthesis and chat templates, format
  detection/inspection and GGUF I/O error preservation.
- `crates/loki-engine/tests/formats.rs`: synthetic GGUF vs equivalent
  SafeTensors/HF-dir parity across `llama`, `mistral`, `qwen2`, `qwen3`
  (BF16 + QK-norm), `qwen3moe` (F32 + interleaved budget test), `mixtral`
  (BF16), tied output, and sharded SafeTensors — greedy tokens, decoded content
  and chosen/top log-probabilities are bit-exact; controlled padded-vocab /
  multi-EOS stop test, renamed-directory slot-cache identity test, and an
  adapter-gated GPU virtual-GGUF parity test (skip line when no adapter).
- `crates/loki-cli/tests/formats_cli.rs`: `loki inspect` (JSON/human),
  `loki info`, `loki tokenize`, `loki run` on an HF directory with stdout parity
  against the equivalent GGUF, and `--max-materialize-mib` (zero-copy dense
  model, plus an interleaved Qwen3-MoE fixture proving the MiB budget is applied
  once, rejects under-budget loads, and rejects overflowing values).
