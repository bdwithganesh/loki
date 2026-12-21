# Model formats

Loki natively loads **GGUF** files and, through the `loki-formats` crate, loads dense and MoE
Hugging Face **SafeTensors** and **PyTorch `.bin`** checkpoints directly through a read-only
**virtual GGUF view**. The engine, tokenizer, GPU/MoE execution paths, paged KV cache,
autosave/persistence and slot-cache fingerprints all keep consuming `loki_gguf::GgufFile`; only
the storage backing and tensor mapping are synthesized by `loki-formats`. **`loki convert`** writes
a canonical GGUF from SafeTensors or PyTorch `.bin` inputs with streaming, bounded-memory output,
and **`loki inspect`** also reports legacy pre-GGUF GGML and ONNX files (inspect-only).

## Supported-format matrix

| Format | Detection | `loki inspect` | Direct load (`run`/`chat`/`bench`/`serve`/`info`/`tokenize`) | `loki convert` | Notes |
|---|---|---|---|---|---|
| **GGUF** (v1–v3) | Yes (`.gguf`, `GGUF` magic) | Yes | **Yes** — unchanged native mmap parser | No (already GGUF; use `loki quantize`) | Existing GGUF parsing/validation/error behavior is byte-identical |
| **SafeTensors** single file | Yes (`.safetensors`, header sniff) | Yes | **Yes** for `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral` | **Yes** (`copy`, casts, quant types/recipes) | Zero-copy mmap-backed virtual GGUF view; `config.json` and tokenizer files are read from the same directory |
| **SafeTensors** sharded / Hugging Face directory | Yes (`model.safetensors.index.json`, `model.safetensors`, or a single `*.safetensors`) | Yes | **Yes** (same architectures) | **Yes** | Index is cross-validated against every shard's header and tiling |
| **PyTorch `.bin`** (zip archive: single, sharded, or HF directory) | Yes (`PK\x03\x04` + `data.pkl`; `pytorch_model.bin.index.json`, `pytorch_model.bin`, single `*.bin`/`*.pt`/`*.pth`) | Yes | **Yes** (same architectures; HF dirs prefer SafeTensors when both exist) | **Yes** | Hand-written ZIP + ZIP64 reader and restricted pickle VM; stored members zero-copy, deflate via pure-Rust `flate2` |
| **Legacy-v3 container** (`.ninfer`) | Detected only | Planned (next phase) | **Planned** (not yet in this build) | Planned | Magic/extension detection is reserved in this build |
| **Old GGML checkpoints** (`ggml`, `ggmf`, `ggjt`, `ggla` magics, either byte order) | Yes | **Yes** (inspect-only) | No | No | Bounded header/hparams/vocab/tensor-directory summary; hint to convert with its original toolchain |
| **ONNX** (`.onnx`) | Yes | **Yes** (inspect-only) | No | No | Minimal bounded protobuf wire reader: graph, opsets, inputs/outputs, initializer dtypes/shapes |
| Other files (`.tflite`, `.pb`, `.h5`/`.hdf5`, `.npz`, `.msgpack`, Paddle) | Extension / HDF5/TFLite magic | Yes — kind + file size only, `loadable: false` | No | No | Clear unknown/not-loadable report |

> **Not yet implemented in this commit:** legacy-v3 container inspection/loading (including its
> canonical `qwen4exp` mapping) is the next phase. Legacy non-zip PyTorch checkpoints (torch<1.6
> pickle), big-endian `.bin` archives, encrypted zips, TorchScript (`code/`) archives, GPTQ/AWQ/
> bitsandbytes/FP8 and quantized (`_rebuild_qtensor`) tensors are rejected with explicit errors.

## CLI overview

```powershell
# Inspect any supported model without loading weights
loki inspect path\to\model.gguf
loki inspect path\to\hf-model-dir --json
loki inspect path\to\pytorch_model.bin --json
loki inspect path\to\old.ggml
loki inspect path\to\model.onnx --json
loki inspect path\to\model-dspark-00001.safetensors --json

# Run / chat / bench / serve / info / tokenize accept a file OR a model directory
# (GGUF, SafeTensors, PyTorch .bin/HF dir; GGUF native path unchanged)
loki run path\to\hf-model-dir --prompt "The capital of France is" --max-tokens 32 --temperature 0
loki run path\to\torch-bin-dir --prompt "The capital of France is" --max-tokens 32 --temperature 0
loki info path\to\hf-model-dir --device cpu
loki tokenize path\to\hf-model-dir "Hello world" --json
loki serve path\to\hf-model-dir --port 8080 --ctx-size 2048

# Convert a SafeTensors / PyTorch .bin checkpoint (file or HF dir) to a single GGUF
loki convert path\to\hf-model-dir -o model.gguf                 # byte-identical copy (default)
loki convert path\to\pytorch_model.bin -o model-f16.gguf --quant f16
loki convert path\to\hf-model-dir -o model-q8_0.gguf --quant q8_0
loki convert path\to\hf-model-dir -o model-q4km.gguf --quant q4_k_m --force

# Materialization budget for PyTorch deflated storage / gathers and planned
# MoE gathers (MiB; default 16384 = 16 GiB; applies to direct loading and convert)
loki --max-materialize-mib 4096 run path\to\hf-moe-dir --prompt "Hello"
# or LOKI_MAX_MATERIALIZE_MIB=4096
```

`loki inspect` reads only container headers, JSON/pickle metadata and tokenizer metadata; it
never decompresses or gathers storage payloads. For PyTorch `.bin` inputs it uses a metadata-only
view (ZIP headers + the `data.pkl` pickle only): deflated storage and non-contiguous views are
reported as required materialization with warnings instead of being loaded, and declared tensor
metadata is summarized even if a storage payload is corrupt (actual loading validates payload
CRC32/size/decompression on use). ONNX inspection skips initializer payloads and old-GGML
inspection skips tensor data. `loki info` loads through the engine on CPU to validate the model
and print `ModelInfo`, which includes:

- `format`: `"gguf"`, `"safetensors"` / `"torch_bin"` (single file), or `"hf-dir"` (directory)
- `warnings`: non-fatal synthesis notes (tied output head reusing `token_embd.weight`, gathered
  non-contiguous PyTorch views with their materialized byte count, padded tokenizer vocabulary, ...)

The server `/props` endpoint echoes `format` and `warnings` in addition to the existing
backend/KV/MoE fields. `loki convert` accepts `--quant copy` (default), any supported single GGML
type (`f32`, `f16`, `bf16`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `q4_0`, `q5_0`, `iq4_xs`, ...), or a
mixed recipe (`q4_k_m`, `q4_k_s`, `q5_k_m`, `q5_k_s`, `q3_k_m`, `q3_k_s`); `--to gguf` is the only
output container; `--force` replaces an existing output only after the temporary output is
complete; `-o/--output` is required.

## Direct loading design

```
path → detect_format
  ├─ GGUF → GgufFile::open (existing code path, errors unchanged)
  ├─ SafeTensors / HF dir → SafeTensorsModel ─┐
  ├─ PyTorch .bin / HF dir → TorchBinModel ───┴→ HfWeights → hf::{config,tensors,tokenizer}
  │     → virtual plan → GgufFile::from_virtual (zero-copy ranges + owned copies)
  │     → Engine::load (tokenizer/config/validate_model/backends unchanged)
  ├─ old GGML / ONNX → header-only summary (inspect-only; open_model → NotLoadable)
  ├─ legacy v3 → detected; support planned for the next phase
  └─ unknown → clear unsupported error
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
- **Hard budget.** Planned copies plus container materialization are accounted before copying.
  PyTorch deflated storage decompression and non-contiguous tensor gathers are charged against the
  remaining budget **before each allocation** across all shards (cumulative decompressed + gathered
  bytes); exceeding the budget fails immediately with
  `MaterializationRequired { needed, budget }` and allocates no partial extras. After the container
  opens, planned HF gathers are summed and checked against the same budget (the hint points to
  raising `--max-materialize-mib` or running `loki convert <src> -o model.gguf`). The default
  budget is 16 GiB. The CLI parses the MiB value once with checked overflow arithmetic, so huge
  values are rejected instead of wrapping. `loki convert` applies the same budget (default 16 GiB,
  or the global `--max-materialize-mib` value) to PyTorch deflated storage / non-contiguous gathers;
  its planned tensor copies/casts/quantization are streamed into the GGUF writer without
  materializing whole tensors, so large MoE checkpoints convert in bounded memory once the gather
  budget is satisfied.
  **Real-checkpoint note:** per-expert-interleaved Qwen3-MoE and Mixtral checkpoints store
  `experts.{e}.{proj}` tensors interleaved per expert (not grouped by projection), so expert
  ranges are not adjacent and do not coalesce zero-copy; their gate/up/down stacks are
  materialized within the budget. Large BF16 MoE checkpoints can therefore exceed the default
  16 GiB and be rejected with `MaterializationRequired` (raise `--max-materialize-mib` or use
  `loki convert` with an adequate budget).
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

## PyTorch `.bin` reader

PyTorch zip checkpoints (`torch.save(state_dict, "pytorch_model.bin")`, torch >= 1.6 zip
serialization) are read with a hand-written ZIP reader and a restricted pickle VM. The reader is
shared with the Hugging Face synthesis path: `TorchBinModel` implements the same `HfWeights`
interface as `SafeTensorsModel`, so config/tokenizer mapping, tensor-name mapping, virtual GGUF
views, materialization accounting and `loki convert` are identical. Hugging Face directories
prefer `model.safetensors(.index.json)` when present; otherwise `pytorch_model.bin.index.json` →
`pytorch_model.bin` → the only `*.bin`/`*.pt`/`*.pth` file are used. Standalone `.bin`/`.pt`/
`.pth` files read `config.json` and tokenizer files from their parent directory.

### ZIP container (`torch_zip.rs`)

- End-of-central-directory scan over the last 65,557 bytes; ZIP64 locator, ZIP64 EOCD and
  central-directory 0x0001 extra fields when sentinel values are present.
- Members: UTF-8 names only (reject NUL, backslash, absolute paths, drive prefixes, `.`/`..`/empty
  components, duplicate names), no `..`/absolute paths; method 0 (stored, zero-copy mmap slice) or
  8 (raw deflate via `flate2::read::DeflateDecoder`); encrypted members (flag bits 0/6/13 or method
  99), unsupported methods, multi-disk archives and local/central name or method mismatches are
  rejected.
- `byteorder`: missing or `"little"` accepted, `"big"` rejected with a specific error; the
  `<prefix>version` member is required (1–3) and `code/` members (TorchScript) are rejected.
- Limits: ≤ 100,000 members, total uncompressed bytes ≤ `min(128 GiB, 4 * file_len + 1 GiB)`,
  per-entry ratio guard `uncompressed ≤ 1000 * compressed + 1 MiB`, and decompression is
  streamed with a declared-size bound. Opening validates ZIP structure/headers (EOCD, ZIP64,
  central + local headers, member names, bounds) without reading payloads. Member payload CRC32
  and declared size are verified lazily when the member is actually used: `data.pkl`/`version`/
  `byteorder` on read (capped at 256 MiB / 4 KiB), referenced stored storage members once before
  exposing zero-copy slices, and deflated storage members during their single streamed
  decompression (CRC32 + exact declared size). `loki inspect` uses the metadata-only path and does
  not read or decompress storage payloads at all. Unreferenced members are not decoded.
- Legacy non-zip PyTorch files (torch < 1.6 pickle format) are rejected with a message to re-save
  with torch >= 1.6 zip serialization.

### Restricted pickle VM (`pickle.rs`)

Protocols 0–5 opcodes used by state dicts are implemented (`PROTO`/`FRAME`/`STOP`/`MARK`/`POP*`/
`DUP`/`NONE`/`BOOL`/`INT*`/`LONG*`/`FLOAT*`/`STRING*`/`BINBYTES*`/`UNICODE*`/`BYTEARRAY8`/
`EMPTY_*`/`*TUPLE`/`LIST`/`APPEND(S)`/`DICT`/`SETITEM(S)`/`FROZENSET`/`ADDITEMS`/`GLOBAL`/
`STACK_GLOBAL`/`REDUCE`/`BUILD`/`NEWOBJ`/`NEWOBJ_EX`/`OBJ`/`INST`/`PERSID`/`BINPERSID`/`MEMOIZE`/
`PUT`/`BINPUT`/`LONG_BINPUT`/`GET`/`BINGET`/`LONG_BINGET`). No Python is executed: globals are
resolved against a strict allowlist and everything else fails with
`FormatError::Pickle { offset, detail }` naming the disallowed global:

- `collections.OrderedDict`, `torch.Size`;
- `torch._utils._rebuild_tensor_v2`, `torch._utils._rebuild_tensor_v3`,
  `torch._utils._rebuild_parameter`, `torch._utils._rebuild_parameter_with_state`;
- `_codecs.encode` with `latin1` encoding only;
- torch storage classes: `torch.{Float,Half,BFloat16,Double,Long,Int,Short,Char,Byte,Bool}Storage`;
- torch dtype markers `torch.{float32,float16,bfloat16,float64,int64,int32,int16,int8,uint8,bool}`
  (accepted only in `_rebuild_tensor_v3` where they must match the storage element size).

`_rebuild_qtensor`, arbitrary REDUCE/BUILD/NEWOBJ/OBJ/INST targets, EXT opcodes, out-of-band
buffers and unknown storage classes (e.g. `torch.UntypedStorage`) are rejected. Values live in an
arena and the stack/memo hold small ids, so `DUP`, memo puts/gets and shared references are O(1)
with no deep cloning; container mutations update the shared node in place (matching Python alias
semantics) and hash/equality/extraction use visited + depth guards so shared or cyclic containers
are handled safely without recursive drops. `BINPERSID` accepts only
`('storage', storage_type, key, 'cpu', numel)`; non-CPU locations, text `PERSID` values used as
storage, missing storage members, mismatched storage element counts, inconsistent storage type
re-use and invalid keys (path separators/`..`) fail with clear errors. `BUILD` is accepted only
for the state dict's `_metadata` attribute (ignored). Non-tensor top-level entries are ignored
with a warning (included exactly once in reports/errors); non-string keys, duplicate keys and
non-mapping top-level objects are rejected.

Resource limits: 50M opcodes, stack 1024, memo 2M entries, strings/bytes 64 MiB each, 512 MiB
cumulative string/bytes allocation, 8M arena values, 10M container items, structural nesting
depth 64, maximum tensor rank 8. Structural depth is tracked per container:
creating/wrapping a container computes `1 + max(child depth)`, while mutation opcodes
(`SETITEM(S)`, `APPEND(S)`, `ADDITEMS`) and `BUILD` preserve the container's existing depth
(`max(existing, new_child + 1)`), so flat state dicts serialized in many `SETITEMS` batches or
repeated `APPEND` calls are accepted; genuinely nested structures beyond 64 levels are rejected.

### Tensor reconstruction (`torch_bin.rs`)

Storage dtypes map to the same logical dtype set as SafeTensors: `FloatStorage→F32`,
`HalfStorage→F16`, `BFloat16Storage→BF16`, `DoubleStorage→F64`, `LongStorage→I64`,
`IntStorage→I32`, `ShortStorage→I16`, `CharStorage→I8`, `ByteStorage→U8`, `BoolStorage→BOOL`
(only F64/F32/F16/BF16/I64/I32/I16/I8 map to GGML; `U8`/`BOOL` are reported by `inspect` and
rejected for loading with `UnsupportedDType`). Pre-quantized tensor suffixes (`.qweight`, `scales`,
...) are rejected with `PreQuantized` by the shared HF tensor planner.

- Contiguity follows PyTorch's rule (`stride[i] == prod(size[i+1..])` for every `size[i] > 1`;
  size-1 dimensions may carry any stride; scalar `shape=[]` is a single element). Contiguous views
  become zero-copy ranges `[storage_offset*elem, +numel*elem)`; tied weights sharing a storage
  range alias the same zero-copy bytes without duplication.
- Negative strides, negative offsets, zero-sized dimensions, out-of-storage ranges, size/stride
  rank mismatches, missing storage members and storage-size mismatches are rejected. Non-contiguous
  views (transposes, column slices, ...) are gathered into an owned buffer (row-major output order)
  up to **256 MiB** per tensor. Decompressed deflated storage and gathered bytes are charged
  cumulatively against `--max-materialize-mib` **before** each decompression/gather allocation and
  reported in warnings; over-budget archives fail immediately with `MaterializationRequired` (no
  partial extras). The metadata-only view (`open_metadata`, used by `loki inspect`) computes the
  same required bytes and synthetic buffer ids without decompressing or gathering payloads and adds
  `metadata-only inspection: ... require decompression/gathering to load` warnings; if the
  required bytes exceed the default 16 GiB budget `inspect` reports `loadable: false` with the
  raise-budget/convert hint. Larger single gathers fail with `UnsupportedLayout`.
- Sharded `pytorch_model.bin.index.json` uses the same validation as SafeTensors (`weight_map`,
  relative shard names confined to the model directory, exact per-shard tensor sets, optional
  `metadata.total_size` cross-checked against the sum of tensor bytes). Shards are opened once and
  merged in index order. `module.` prefixes from `DataParallel` state dicts are stripped before the
  shared HF prefix-scheme mapping.
- `general.source_format` is set to `"torch_bin"` (vs `"safetensors"`) to keep slot-cache
  fingerprints distinct.

## Conversion (`loki convert`)

`convert_to_gguf(input, output, opts)` (CLI `loki convert <src> -o out.gguf [--quant Q] [--to gguf]
[--force]`) supports SafeTensors and PyTorch `.bin` files and Hugging Face directories:

- The synthesis plan is identical to direct loading. Planned tensor copies/casts/quantization are
  streamed into `GgufStreamBuilder` (no whole-tensor materialization), while container
  materialization (PyTorch deflated storage decompression + non-contiguous gathers) is charged
  against `ConvertOptions.max_materialize_bytes` (CLI: global `--max-materialize-mib`, default
  16 GiB) before each allocation; over-budget inputs fail with `MaterializationRequired` and no
  output/temp file. Metadata (config + tokenizer), tensor names, dims, order and payloads are
  copied.
- `--quant copy` (default) preserves each synthesized tensor's type and bytes exactly (for gathered
  or split tensors the bytes are streamed from the source ranges in GGUF order).
- `--quant f32|f16|bf16|f64|i8|...` casts every tensor per row via `dequantize_row` →
  `encode_f32`. `--quant q8_0|q4_0|q4_1|q5_0|q5_1|q8_1|q2_k|q3_k|q4_k|q5_k|q6_k|q8_k|iq...|mxfp4|
  nvfp4|tq...|q1_0|q2_0|ptq1_0` and mixed recipes (`q4_k_m`, `q4_k_s`, `q5_k_m`, `q5_k_s`,
  `q3_k_m`, `q3_k_s`) re-encode every tensor whose contiguous row length (`dims[0]`) is divisible
  by the target block size; other tensors fall back to F32 and are listed in
  `ConvertReport.fallback[]` and printed by the CLI (`requested → f32` with the row length reason).
- Bounded row conversion: a converted row must fit `MAX_CONVERT_ROW_BYTES` (8 MiB) for its source
  bytes, target bytes and f32 scratch row; larger rows are rejected before any output/temp file
  is created with an error naming the tensor and row byte counts (hint: use `--quant copy`, which
  streams arbitrary sizes unchanged). Batches are sized by `min(8 MiB / source_row,
  8 MiB / target_row)` (at least one row), so both the source batch and encoded output batch stay
  ≤ 8 MiB; rayon workers allocate one f32 scratch row (≤ 8 MiB) each. Copy targets stream ranges in
  8 MiB chunks.
- Output is written to a unique temporary file in the destination directory,
  `<output>.<pid>.<nanos>.<seq>.partial` (created with `create_new`, so concurrent conversions
  never share a temp path), flushed, `sync_all`'d, and committed atomically. With `--force` the
  commit is an atomic rename/replace (`MoveFileExW(REPLACE_EXISTING)` on Windows, `rename(2)` on
  Unix); the previous output is never deleted first, so a failed commit leaves it untouched. An
  existing output is refused with `FormatError::OutputExists` unless `--force` is passed; without
  `--force` the commit uses an atomic no-replace hard link plus unlink of the temp name, so a
  target created concurrently after the pre-check is never overwritten (a filesystem without hard
  links returns a clear error instead of falling back to an overwriting rename). A failure removes
  the unique temp file via a drop guard. Converting a file onto itself (even with `--force`) and
  converting GGUF inputs (use `loki quantize`) are rejected. Progress (`tensor i/N`, types, bytes,
  cumulative GiB) goes to stderr.
- `ConvertReport` records input format, quant label, tensor count, copied/converted counts,
  fallback records, source/output/tensor bytes, materialized bytes (decompressed + gathered) and
  warnings (container/pickle warnings appear exactly once). The converted file opens through the
  native `GgufFile::open` path.

## Inspect-only formats

### Legacy GGML (`ggml_legacy.rs`)

Recognizes legacy pre-GGUF checkpoints with magics `ggml`, `ggmf`, `ggjt` and `ggla` (both the
historically written little-endian byte order `lmgg`/`fmgg`/`tjgg`/`aglg` and the human-readable
spelling; `.ggml` extension alone is also detected). The parser is bounded and read-only:

- magic/version (`lmgg` v1 has no version field; `ggml`/`ggmf` v1; `ggjt`/`ggla` v1–v3);
- 7 × `u32` hyperparameters `n_vocab`, `n_embd`, `n_mult`, `n_head`, `n_layer`, `n_rot`, `ftype`
  (validated ranges and known ftype ids 0–18), with `n_ff` derived from
  `layers.0.feed_forward.w1.weight` when present;
- vocabulary entries (`len` + bytes, plus `f32` scores for non-`ggml` formats; limits on count and
  token length);
- tensor directory until EOF: `n_dims` (1–4), `name_len` (≤4096), GGML type id, dims (positive,
  checked product ≤ 2^40), UTF-8 name, 32-byte absolute alignment padding for GGJT/GGLA, and
  bounds-checked payload length (`tensor_byte_len`). Duplicate names, unknown type ids, truncated
  headers/data and absurd sizes are rejected with `FormatError::Container`.

`loki inspect` reports format `ggml_legacy`, container `<format>-v<version>`, architecture `llama`,
tensor/param/byte totals, dtype histogram, file size, `loadable: false` and a hint to convert to
GGUF with the original toolchain, plus hparams/vocab/ftype warnings. `open_model` parses the header
and returns `NotLoadable`.

### ONNX (`onnx.rs`)

Minimal bounded protobuf wire reader (~400 LOC, no protobuf dependency) over an mmap:

- `ModelProto`: `ir_version` (1), `producer_name`/`producer_version` (2/3), `domain` (4),
  `model_version` (5), `graph` (7), `opset_import` (8: domain + version); missing graph rejected.
- `GraphProto`: node count (field 1 counted only), graph name (2), initializers (5), inputs (11),
  outputs (12), sparse-initializer count (15); unknown fields skipped by wire type.
- `TensorProto`: dims (field 1, unpacked or packed varints), `data_type` (2), `name` (8), presence
  of `raw_data` (9), `external_data` (13) / `data_location` (14); payload bytes are never copied.
  Rank ≤ 64, dims 0..=2^40, checked numel/byte size, dtype name table (FLOAT/UINT8/INT8/UINT16/
  INT16/INT32/INT64/STRING/BOOL/FLOAT16/DOUBLE/UINT32/UINT64/COMPLEX64/COMPLEX128/BFLOAT16/FP8/
  UINT4/INT4/FLOAT4E2M1/...). `byte_len` is computed only for fixed-width local dtypes; `STRING`
  (variable-width), sub-byte (`INT4`/`UINT4`/`INT2`/`UINT2`/`FLOAT4E2M1`) and external-data
  initializers are flagged `unknown_size`, contribute **0** to `total_tensor_bytes` (never a
  fabricated size), and `loki inspect` adds a warning with their count.
- `ValueInfoProto`/`TypeProto`/`TensorShapeProto`: name, element type, dims as numeric values,
  symbolic names or `?`.

Only wire types 0/1/2/5 are accepted (groups rejected), varints are capped at 10 bytes, strings at
1 MiB, initializers at 1M, nodes at 10M, `opset_import` entries at 1024, graph inputs and outputs
at 65,536 each, sparse initializers at 1M, and nesting at depth 16. `loki inspect` reports format
`onnx`, container `onnx`, graph name, initializer count/params/bytes/dtype histogram,
`loadable: false`, inspect-only hint, and warnings summarizing IR version, producer, opsets, graph
nodes, inputs/outputs with dtypes and dims (and unknown-size initializer count when present).
`open_model` returns `NotLoadable`.

### Other non-loadable containers

`.tflite`, `.pb`, `.h5`/`.hdf5`, `.npz`, `.msgpack` and Paddle extensions (and HDF5/TFLite magic
bytes) are detected as unknown/non-loadable; `loki inspect` returns a `ModelReport` with the kind,
file size, `tensor_count: 0`, `loadable: false` and a hint. `open_model` returns
`UnsupportedFormat`.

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

- **GGUF**: format/container `"gguf"`, shards = the file.
- **SafeTensors / PyTorch `.bin` / HF directories**: format `"hf-dir"` for directories or
  `"safetensors"`/`"torch_bin"` for single files; container `"safetensors"`
  (`"safetensors-sharded"`), `"torch_bin"` (`"torch_bin-sharded"`). Tensor counts/dtypes come from
  the container headers (including U8/BOOL/F8 for auxiliary components); `loadable` reflects full
  HF synthesis validation (config, tokenizer, tensor mapping, dtype, pre-quantization, materialize
  budget). PyTorch inspection is metadata-only: ZIP headers + `data.pkl`, no storage decompression
  or gathers; required decompression/gather bytes are reported through metadata-only warnings, and
  if they plus planned gathers exceed the default 16 GiB budget the report is `loadable: false`
  with the raise-budget/convert hint. Container warnings are included exactly once. `resources`
  lists present sidecar files.
- **Legacy GGML**: format `"ggml_legacy"`, container `ggml-v1`/`ggmf-v1`/`ggjt-v3`/`ggla-v1`, etc.
- **ONNX**: format/container `"onnx"` with graph/opset/IO/initializer summary in `warnings`.
- **Other non-loadable containers**: kind name (`tflite`, `tensorflow-pb`, `hdf5`, `numpy-npz`, ...)
  with file size only.

Example: inspecting the 2.3 GB DSpark component shard in a model's `dspark/`
directory reports 97 tensors (27 BF16, 35 F8_E4M3, 35 U8), 2,301,852,674 tensor
bytes and `loadable: false` with the hint that this is a DSpark draft/auxiliary
component rather than a causal language model. Direct loading rejects it with
`UnsupportedArchitecture` before touching tensor payloads (and F8/U8 dtypes
would also be rejected if the architecture checked out).

## Limits and caveats

- Materializing non-adjacent MoE experts, fused `gate_up_proj` tensors, non-contiguous PyTorch
  views or deflated PyTorch storage can exceed RAM for large checkpoints; the budget error points
  at raising `--max-materialize-mib` or running `loki convert <src> -o model.gguf` (which applies
  the same materialization budget to container decode/gathers and streams planned tensors).
  Per-expert-interleaved Qwen3-MoE/Mixtral checkpoints do not coalesce zero-copy.
- PyTorch `.bin`: stored members stay mmap-backed; referenced stored payloads are CRC32-checked
  once before zero-copy use. Deflated members are decompressed once into owned buffers (CRC32 +
  declared-size validated during decompression; bounded by the archive total-uncompressed and
  per-entry ratio limits) and, like gathered non-contiguous views (≤ 256 MiB per tensor), are
  charged cumulatively against `--max-materialize-mib` **before** allocation in both direct loading
  and `loki convert`. Over-budget archives fail immediately without partial extras. `loki inspect`
  is metadata-only and never decompresses/gathers storage payloads (so a syntactically valid
  archive with a corrupt storage payload still inspects by metadata; loading reports the payload
  error). Tied weights alias the same storage with no extra copy. Negative strides, rank > 8,
  zero-sized dimensions, quantized tensors and unrecognized storage/dtype classes are rejected.
  `data.pkl` is capped at 256 MiB; `version`/`byteorder` at 4 KiB.
- Mmap-backed files assume no concurrent external truncation (same caveat as
  GGUF).
- `serde_json` silently overwrites duplicate JSON object keys in
  `model.safetensors.index.json`, `pytorch_model.bin.index.json` and `config.json`; SafeTensors
  headers are parsed with a duplicate-detecting visitor, and pickle dicts reject duplicate keys.
- Pickle security/resource limits are arena-based (no deep-clone amplification): 50M opcodes,
  stack 1024, memo 2M, per-value strings/bytes 64 MiB, cumulative string/bytes allocation 512 MiB,
  8M arena values, 10M container items, structural depth 64. Legacy GGML and ONNX are inspect-only:
  their tensors are never loaded or converted by this build.
  Legacy-v3 containers are detected only; their reader/loader is the next phase.
- Vision towers/mmproj, shared-expert MoE, sliding-window attention, non-SiLU
  activations, and pre-quantized GPTQ/AWQ/FP8/bitsandbytes checkpoints are not
  supported. Legacy non-zip PyTorch checkpoints (torch<1.6), big-endian `.bin` archives,
  encrypted zips and TorchScript archives are rejected.

## Dependencies and licenses

- `flate2 = { version = "1.1", default-features = false, features = ["rust_backend"] }` (new in
  Phase B; pure-Rust raw deflate and CRC32): MIT OR Apache-2.0. Transitive additions in
  `Cargo.lock`: `miniz_oxide` (MIT OR Zlib OR Apache-2.0; with `adler2` 0BSD/MIT/Apache-2.0 and
  `simd-adler32` MIT), `crc32fast` (MIT OR Apache-2.0). All are below the workspace MSRV 1.89
  (verified with the installed rustc 1.100.1 toolchain; no 1.89 toolchain is installed on this
  machine).
- `rayon` (MIT OR Apache-2.0) was already a workspace dependency and is now also used by
  `loki-formats`/`loki convert` for parallel row-batch encoding.
- ZIP header parsing, the pickle VM, legacy GGML and ONNX protobuf readers are implemented in
  `loki-formats` with no extra third-party crates.

## Planned phases (not in this commit)

- **Legacy-v3 container** (`.ninfer`): header/objects/bindings/resources reader and the canonical
  `qwen4exp` tensor mapping (Phase C).

## Testing

- `crates/loki-gguf`: virtual backing tests (zero-copy slices, owned payloads,
  multi-buffer ranges, quantized rows/matrix, validation errors, contiguous-path
  equivalence) and `GgufStreamBuilder` round-trips.
- `crates/loki-formats/tests/{safetensors,hf_mapping,inspect,torch_bin,convert}.rs` plus crate
  unit tests: SafeTensors parser/corruptions/index/shard rules; PyTorch handcrafted ZIP+pickle
  fixtures (stored/deflate/ZIP64, f32/f16/bf16/bool, tied/sliced/strided/parameter/v3 layouts,
  sharded index, HF dir, gather/deflate budget ordering) and corrupt/security rejections (CRC,
  truncation, zip bomb ratio/size, path traversal, encrypted, unsupported method, duplicate
  members, scripted `code/`, legacy non-zip, big-endian, disallowed globals, `_rebuild_qtensor`,
  stack/nesting/opcode/allocation limits, duplicate keys, bad strides/ranks/storage, U8 inspect +
  `UnsupportedDType`, pre-quantized suffix, inconsistent storage); budget tests cover deflated
  storage budget 0 rejected before decompression (corrupt payload untouched), 64 strided views
  sharing a 1 MiB storage rejected at the third view under a 2 MiB budget, metadata-only inspect of
  valid and payload-corrupt deflated archives, and warning-once checks for non-tensor entries;
  pickle unit tests cover a flat OrderedDict with 70 `SETITEMS` batches (6,600 keys) and 70
  repeated `APPEND`s accepted while 70-level nesting is rejected, 1 MiB string + 20k DUP/memo
  loops without clone amplification, shared-container alias mutation and safe self-cycle handling;
  `loki convert` copy byte-equality with virtual metadata/tensors, PyTorch deflate source, f16/
  bf16/f32 casts, q8_0 with fallback reporting, `q4_k_m` recipe types and tolerances, materialize
  budget enforcement (deflated and strided sources, no output/temp on failure), atomic install
  unit tests (no-force preserves a concurrently created target, force replaces, unique partial
  names, guard cleanup), oversized-row limit tests, overwrite/force/same-path/GGUF-input/error
  cleanup; legacy GGML handcrafted headers (all magics, vocab scores/padding, bad
  versions/ftypes/dims/payloads) and ONNX protobuf fixtures (model/graph/inputs/outputs/
  initializers, malformed inputs, repeated-field cap floods, STRING/INT4/UINT4/external
  unknown-size byte accounting); real DSpark header test (path/env gated); config mapping and
  rejections (incl. YaRN default/mscale factors, `truncate:false`, `qwen3moe` `norm_topk_prob`),
  tensor mapping/coalescing/fused split, budget enforcement, padded-vocab and multi-EOS tokenizer
  synthesis, tokenizer.json/merge caps, GPT-2/Qwen/SentencePiece tokenizer synthesis and chat
  templates, format detection/inspection and GGUF I/O error preservation.
- `crates/loki-engine/tests/formats.rs`: synthetic GGUF vs equivalent SafeTensors/HF-dir parity
  across `llama`, `mistral`, `qwen2`, `qwen3` (BF16 + QK-norm), `qwen3moe` (F32 + interleaved
  budget test), `mixtral` (BF16), tied output, and sharded SafeTensors — greedy tokens, decoded
  content and chosen/top log-probabilities are bit-exact; plus PyTorch `.bin` HF-dir parity for
  `qwen2` (F32 biases) and `qwen3` (BF16 QK-norm) and interleaved `qwen3moe` (materialization
  budget + parity); controlled padded-vocab / multi-EOS stop test, renamed-directory slot-cache
  identity test, and an adapter-gated GPU virtual-GGUF parity test (skip line when no adapter).
- `crates/loki-cli/tests/formats_cli.rs`: `loki inspect` (JSON/human, GGUF/SafeTensors/PyTorch
  `.bin`/HF dirs/legacy GGML/ONNX/TFLite metadata), `loki info`, `loki tokenize`, `loki run` on
  SafeTensors and PyTorch `.bin` directories with stdout parity against the equivalent GGUF,
  `loki convert` copy/f16/q8_0 with progress/fallback logs, converted-GGUF run parity, overwrite
  refusal/`--force`, no leftover `*.partial` temp files, invalid quant/`--to`/GGUF-input errors,
  `--max-materialize-mib` budget enforcement for deflated PyTorch convert (budget 0 rejected with
  no output; sufficient budget converts; failed `--force` preserves the existing target), and
  `--max-materialize-mib` (zero-copy dense model plus an interleaved Qwen3-MoE fixture proving the
  MiB budget is applied once, rejects under-budget loads, and rejects overflowing values).
