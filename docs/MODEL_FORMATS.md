# Model formats

Loki natively loads **GGUF** files and, through the `loki-formats` crate, loads dense and MoE
Hugging Face **SafeTensors** and **PyTorch `.bin`** checkpoints directly through a read-only
**virtual GGUF view**. **Split GGUF shard sets** (`<prefix>-NNNNN-of-MMMMM.gguf` with
`split.no`/`split.count`/`split.tensors.count`) are opened zero-copy from any shard or from the
shard directory, validated across shards and merged behind the same `GgufFile` API.
**Legacy-v3 containers** (`.ninfer`) are also detected, inspected, and
loaded directly for the canonical Qwen4-35B-A3B (`qwen4exp`) and DeepSeek-V4.1-Flash-1214
(`deepseek_v41`, main container + Engram table companion) layouts; other legacy-v3
architectures are inspect-only. The engine, tokenizer, GPU/MoE execution paths, paged KV cache,
autosave/persistence and slot-cache fingerprints all keep consuming `loki_gguf::GgufFile`; only
the storage backing and tensor mapping are synthesized by `loki-formats`. **`loki convert`** writes
a canonical GGUF from SafeTensors, PyTorch `.bin`, split GGUF shard sets or canonical Qwen4
`.ninfer` inputs with streaming, bounded-memory output, and **`loki inspect`** also reports legacy
pre-GGUF GGML and ONNX files (inspect-only).

## Supported-format matrix

| Format | Detection | `loki inspect` | Direct load (`run`/`chat`/`bench`/`serve`/`info`/`tokenize`) | `loki convert` | Notes |
|---|---|---|---|---|---|
| **GGUF** (v1–v3, single file) | Yes (`.gguf`, `GGUF` magic) | Yes | **Yes** — unchanged native mmap parser | No (already GGUF; use `loki quantize`) | Existing GGUF parsing/validation/error behavior is byte-identical |
| **Split GGUF** (`<prefix>-NNNNN-of-MMMMM.gguf`, `split.count > 1`) | Yes ? any shard path or a directory containing the shard set | Yes ? merged tensor/dtype/byte totals, shard list, architecture hint (unsupported architectures report `loadable: false` with a hint) | **Yes** for architectures with engine adapters (`llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral`, `qwen4exp`, `mimo2`, `glm5-next`, `minimaxm31_sakura`, `muse-glimmer`); unsupported architectures inspect with a clear hint | **Yes** ? merges the shard set into one canonical GGUF (`copy` byte-identical tensors, casts/quant supported) | Zero-copy mmap per shard; global metadata from shard 0; validated `split.no`/`split.count`/`split.tensors.count`, unique tensor names, per-shard data bounds; missing/extra/truncated shard errors name the file; `*.incomplete` and non-matching companions ignored |
| **SafeTensors** single file | Yes (`.safetensors`, header sniff) | Yes | **Yes** for `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral`, `muse-glimmer`; other dedicated adapters (`mimo2`, `glm5-next`, `minimaxm31_sakura`, `qwen4exp` HF configs) inspect/identify but are rejected with an adapter-specific hint | **Yes** for the same directly loadable architectures (`copy`, casts, quant types/recipes) | Zero-copy mmap-backed virtual GGUF view; `config.json` and tokenizer files are read from the same directory |
| **SafeTensors** sharded / Hugging Face directory | Yes (`model.safetensors.index.json`, `model.safetensors`, or a single `*.safetensors`) | Yes | **Yes** (same architectures) | **Yes** (same architectures) | Index is cross-validated against every shard's header and tiling; Muse-Glimmer text-only and multimodal wrappers are mapped (vision tower tensors skipped with a warning) |
| **PyTorch `.bin`** (zip archive: single, sharded, or HF directory) | Yes (`PK\x03\x04` + `data.pkl`; `pytorch_model.bin.index.json`, `pytorch_model.bin`, single `*.bin`/`*.pt`/`*.pth`) | Yes | **Yes** (same architectures; HF dirs prefer SafeTensors when both exist) | **Yes** | Hand-written ZIP + ZIP64 reader and restricted pickle VM; stored members zero-copy, deflate via pure-Rust `flate2` |
| **Legacy-v3 container** (`.ninfer`, magic `NINFER\0\x03`) | Yes (magic or `.ninfer` extension) | **Yes** - components, objects, bindings, resources, adapter plan/materialization estimate | **Yes** for canonical Qwen4-35B-A3B (`qwen4exp`, materialized transforms) and DeepSeek-V4.1-Flash main + Engram companion containers (`deepseek_v41`, zero-copy over two mmaps); other architectures are inspect-only with a clear hint | **Yes** for canonical Qwen4 (`copy`, casts, quant types/recipes); DeepSeek-V4.1 is rejected with a two-container hint (direct load only) | Header-only reader (JSON metadata capped at 64 MiB); embedded tokenizer/chat template resources; zero-copy for ~30 GiB of Qwen4 weights, ~13.61 GiB materialized for packed/reordered/cast tensors; DeepSeek-V4.1 maps 1039 tensors with 0 bytes materialized |
| **Old GGML checkpoints** (`ggml`, `ggmf`, `ggjt`, `ggla` magics, either byte order) | Yes | **Yes** (inspect-only) | No | No | Bounded header/hparams/vocab/tensor-directory summary; hint to convert with its original toolchain |
| **ONNX** (`.onnx`) | Yes | **Yes** (inspect-only) | No | No | Minimal bounded protobuf wire reader: graph, opsets, inputs/outputs, initializer dtypes/shapes |
| Other files (`.tflite`, `.pb`, `.h5`/`.hdf5`, `.npz`, `.msgpack`, Paddle) | Extension / HDF5/TFLite magic | Yes — kind + file size only, `loadable: false` | No | No | Clear unknown/not-loadable report |

> **Not loadable in this build:** legacy-v3 containers for architectures other than Qwen4-35B-A3B
> (inspect-only; architecture adapter pending), split GGUF checkpoints whose `general.architecture`
> has no engine adapter yet (unsupported split shards inspect cleanly with `loadable: false`
> and a hint; `glm5-next` (CPU + wgpu hybrid GPU) and MiniMax-M3.1-Flash split shards load on
> their backends) and
> component-only tables. Legacy non-zip PyTorch
> checkpoints (torch<1.6 pickle), big-endian `.bin` archives, encrypted zips, TorchScript (`code/`)
> archives, GPTQ/AWQ/bitsandbytes/FP8 and quantized (`_rebuild_qtensor`) tensors are rejected with
> explicit errors. GGUF `muse-glimmer` checkpoints load through the dedicated CPU + wgpu
> GPU/hybrid backend (`docs/MUSE_GLIMMER_CPU.md`, `docs/MUSE_GLIMMER_GPU.md`); Hugging Face
> SafeTensors/PyTorch checkpoints for `muse_glimmer_text` / `muse_glimmer` are synthesized into the
> canonical `muse-glimmer` virtual GGUF view (Q/K row-interleave, centered-norm `+1`, synthesized
> Q/K norm vectors) and convert with `loki convert`. Dedicated HF configs for `mimo_v2_flash`,
> `glm5_next`, `minimax_m3_vl` and `qwen4_exp_text` are recognized by `loki inspect`
> (`loadable: false` with an adapter-specific hint) but their tensor synthesis is not enabled.
> Vision `mmproj` sidecars for the MiniMax-M3 tower load via `--mmproj`/`LOKI_MMPROJ` (see
> [docs/VISION.md](VISION.md)); other vision towers are inspect-only and DFlash2 draft GGUFs are
> not loaded. Muse-Glimmer vision-tower tensors in a
> multimodal HF directory are skipped with a warning (text model only).

**GGUF direct-load architectures:** `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`,
`mixtral`, `qwen4exp` (CPU and wgpu hybrid GPU backend with GPU routing/indexer selection and batched prompt prefill), `mimo2` (hybrid sliding-window/full-attention MoE, CPU +
GPU/hybrid backend, GGUF-only), `glm5-next` (GLM-5.3-Flash, CPU + wgpu hybrid GPU backend,
split GGUF shard sets),
`minimaxm31_sakura` (MiniMax-M3.1-Flash, CPU backend, split GGUF shard sets),
`deepseek_v41` (DeepSeek-V4.1-Flash CPU and wgpu hybrid GPU backends; the real model is loaded from legacy v3
`.ninfer` main + Engram companion containers, GGUF metadata/tensor validation follows the same
strict inventory) and `muse-glimmer` (Muse-Glimmer 1.5 30B dense text, CPU + wgpu GPU/hybrid
prefix backend; GGUF plus Hugging Face SafeTensors/PyTorch text or multimodal-wrapper
checkpoints with streaming conversion; see `docs/MUSE_GLIMMER_GPU.md`).
`loki inspect` marks a GGUF file loadable when its architecture is in this
list, all tensor storage types are supported, and `tokenizer.ggml.tokens` is present.
Dedicated HF synthesis support matrix: `muse-glimmer` is directly loadable (SafeTensors/PyTorch
single, sharded and HF directory), convertible and inspectable; `mimo2`, `glm5-next`,
`minimaxm31_sakura` and `qwen4exp` HF configs are recognized and reported by `loki inspect`
with `loadable: false` and explicit hints (GGUF / legacy v3 paths remain the supported
direct/convert routes for those adapters).

## CLI overview

```powershell
# Inspect any supported model without loading weights
loki inspect path\to\model.gguf
loki inspect path\to\split-model-00001-of-00004.gguf --json   # split GGUF: any shard or the shard dir
loki inspect path\to\split-model-dir --json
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

# Inspect / run / convert legacy v3 containers (.ninfer)
loki inspect path\to\model.ninfer --json
loki info path\to\qwen4.ninfer --device cpu
loki run path\to\qwen4.ninfer --prompt "The capital of France is" --max-tokens 32 --temperature 0
loki convert path\to\qwen4.ninfer -o qwen4.gguf --quant copy

# Merge a split GGUF shard set (any shard path or the shard directory)
loki convert path\to\split-model-dir -o merged.gguf
loki convert path\to\split-model-00002-of-00004.gguf -o merged.gguf --quant q8_0

# Materialization budget for PyTorch deflated storage / gathers, HF MoE gathers
# and legacy v3 packed/reordered/cast tensors (MiB; RAM-aware default
# min(16 GiB, 25% physical RAM), ~3072 on a 12 GiB machine, max 16384;
# applies to direct loading; `loki convert` streams planned row transforms)
loki --max-materialize-mib 4096 run path\to\qwen4.ninfer --prompt "Hello"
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

- `format`: `"gguf"`, `"safetensors"` / `"torch_bin"` (single file), `"hf-dir"` (directory) or
  `"legacy_v3"` (`.ninfer` container)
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
  ├─ GGUF (single file) → GgufFile::open (existing contiguous path, errors unchanged)
  ├─ split GGUF (any shard path or shard dir) → GgufFile::open
  │     └─ discover/validate shards → FileStorage::Sharded (one mmap per shard, zero-copy)
  │           → same merged GgufFile accessors → Engine::load (unchanged)
  ├─ SafeTensors / HF dir → SafeTensorsModel ─┐
  ├─ PyTorch .bin / HF dir → TorchBinModel ───┴→ HfWeights → hf::{config,tensors,tokenizer}
  │     → virtual plan → GgufFile::from_virtual (zero-copy ranges + owned copies)
  │     → Engine::load (tokenizer/config/validate_model/backends unchanged)
  ├─ old GGML / ONNX → header-only summary (inspect-only; open_model → NotLoadable)
  ├─ legacy v3 (.ninfer) → LegacyV3File (header-only) → classify architecture
  │     ├─ Qwen4-35B-A3B → embedded tokenizer synthesis + legacy_v3_map plan
  │     │     → virtual plan → GgufFile::from_virtual → Engine::load (unchanged)
  │     └─ other architectures / component-only tables → inspect-only (clear error)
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
  budget is the RAM-aware default `min(16 GiB, 25% of physical RAM)` (512 MiB floor). The CLI
  parses the MiB value once with checked overflow arithmetic, so huge
  values are rejected instead of wrapping. `loki convert` applies the same budget (RAM-aware
  default, or the global `--max-materialize-mib` value) to PyTorch deflated storage / non-contiguous gathers;
  its planned tensor copies/casts/quantization are streamed into the GGUF writer without
  materializing whole tensors, so large MoE checkpoints convert in bounded memory once the gather
  budget is satisfied.
  **Real-checkpoint note:** per-expert-interleaved Qwen3-MoE and Mixtral checkpoints store
  `experts.{e}.{proj}` tensors interleaved per expert (not grouped by projection), so expert
  ranges are not adjacent and do not coalesce zero-copy; their gate/up/down stacks are
  materialized within the budget. Large BF16 MoE checkpoints can therefore exceed the RAM-aware
  default and be rejected with `MaterializationRequired` (raise `--max-materialize-mib` or use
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

## Split GGUF shard sets

Split GGUF files use the standard `<prefix>-NNNNN-of-MMMMM.gguf` naming (5-digit 1-based
shard number and total shard count) and carry `split.no` (0-based shard index), `split.count` and
`split.tensors.count` metadata.

- **Discovery (`loki-gguf/src/split.rs`, `GgufFile::open`).** A single-file GGUF takes the
  unchanged contiguous path (byte-identical parsing, validation, errors and fingerprints). When
  `split.count > 1` is present, opening any standard-named shard — including a bare relative file
  name from inside the shard directory — resolves its siblings by replacing the
  `-NNNNN-of-MMMMM.gguf` suffix, sorted by shard index (actual scanned sibling names are used, so
  case-variant prefixes on case-insensitive filesystems still resolve); a directory argument scans
  top-level files for the multi-shard set and picks the `split.no == 0` shard. Prefixes are grouped
  case-insensitively; two files mapping to the same `(prefix, total, shard index)` are rejected as
  duplicate split shards. Non-matching companions (for example a single-file `mmproj-*.gguf`),
  download cache subdirectories, `*.incomplete` files and `*-00001-of-00001.gguf` single-file names
  (which open directly as ordinary contiguous GGUFs) are ignored. A split-named companion set (for
  example `mmproj-*-00001-of-00002.gguf` + `-00002-of-00002.gguf`) is a second shard set: directory
  open fails as ambiguous (`SplitDiscovery`, multiple sets) while opening a shard of either set
  directly still works. Shards whose filename does not follow the convention cannot resolve
  siblings and fail with `SplitDiscovery`. Public helpers: `parse_split_file_name`,
  `is_split_file_name`, `discover_split_shards_in_dir`, `split_shard_sets_in_dir`,
  `dir_has_split_shards`, `split_shard_path`, `SplitShardName`, `SplitShardSetInfo`.
- **Validation.** Every expected shard `0..split.count-1` must exist exactly once; each shard's
  filename index, `split.no` and `split.count` must agree; `split.tensors.count` must be consistent
  across shards (optional when absent everywhere) and equal the merged tensor total; tensor names
  must be unique across (and within) shards; per-shard tensor offsets are bounds-checked against
  that shard's own data section by the normal GGUF parser; all shards must share the GGUF version.
  Missing shards report `SplitMissingShard` naming every absent file (`-NNNNN-of-MMMMM.gguf`,
  shard k/N and `split.no`); extra/conflicting shard sets report `SplitDiscovery`; empty,
  truncated or malformed shards report `SplitShard` with the shard path; invalid metadata reports
  `SplitMetadata`; tensor-count mismatch reports `SplitTensorCount`.
- **Storage and semantics.** `GgufFile` gains `FileStorage::Sharded { shards, tensor_shards }`:
  one read-only mmap per shard plus a per-tensor shard index. `TensorInfo.offset` stays relative
  to the tensor's owning shard's data section. Global metadata comes from shard 0 (general,
  architecture, tokenizer, split keys); shard-specific keys in later shards (for example
  `general.abliterated_by`) are ignored. `version()`, `alignment()`, and `data_offset()` report
  shard 0; `file_len()` is the sum of all shard file lengths. `GgufFile::is_sharded()` is true,
  `shards()` returns `GgufShardInfo { path, file_len, data_offset, tensor_count, tensor_bytes,
  split_no }` per shard, and `tensor_backing_range(name)` maps a tensor to
  `(shard_index, absolute_offset, byte_len)`. Every existing accessor (`tensors`,
  `tensor_names`, `tensor_bytes`, `tensor_bytes_of`, `tensor_f32`, `tensor_row_f32`, `matrix`,
  metadata getters) works unchanged on the merged view, so `Engine::load`, tokenizer, GPU/MoE,
  paged KV and slot caches need no split-specific code.
- **Inspect.** `loki inspect` (shard path or shard directory) opens all shards header-only and
  reports merged `tensor_count`/`total_params`/`total_tensor_bytes`/`dtypes`, `container:
  "gguf-sharded"`, and one `shards[]` entry per shard with file name, byte size, tensor count and
  tensor bytes. Architecture loadability is unchanged: unsupported architectures (for example a
  split set for an architecture without an adapter) report `loadable: false` with a hint, while
  still listing every tensor; `glm5-next` and `minimaxm31_sakura` have engine adapters and report
  `loadable: true` with no hint.
- **Real split checkpoints verified header-only.** GLM-5.3-Flash UD-Q3_K_XL has 4 shards:
  part 1 is a 9,430,112-byte header-only shard (0 tensors) with all global metadata, and parts
  2–4 hold 496 + 469 + 447 = 1,412 tensors (147,526,401,400 tensor bytes; 320.76B params;
  dtypes f32: 638, iq3_xxs: 82, iq4_xs: 41, q3_K: 2, q4_K: 1, q6_K: 4, q8_0: 644). Opening part 1,
  part 2, or the directory reports the same 1,412 tensors, `glm5-next`, 4 shards and
  `loadable: true`; the CPU and wgpu hybrid GPU text backends (`docs/GLM5_NEXT_CPU.md`,
  `docs/GLM5_GPU.md`) load the split set directly
  through `GgufFile` (shard 0 metadata, shard-local tensor byte-range validation). MiniMax-M3.1-Flash
  Q3_K_M has 5 shards; while part 1 was still downloading, inspecting the directory or any
  present part (2–5) failed with `SplitMissingShard` naming
  `Sakura-MiniMax-M3.1-Flash-Q3_K_M-00001-of-00005.gguf` (the `.incomplete` cache file is never
  auto-picked); once part 1 completed, the same inspect (directory, part 1 or part 2) reports 5
  shards, 1,188 tensors, 203,529,761,280 tensor bytes, 426.19B params, architecture
  `minimaxm31_sakura`, container `gguf-sharded` and `loadable: true` (ignoring the single-file
  companion `mmproj-f16.gguf` and `.cache/` download directory; a split-named projection
  companion would be treated as a second shard set). MiniMax-M3.1-Flash loads on the CPU
  `cpu (minimaxm3)` backend; GLM-5.3-Flash loads on `cpu (glm5-next)` or the wgpu
  `gpu`/`hybrid (glm5-next ...)` backends (see [docs/GLM5_NEXT_CPU.md](GLM5_NEXT_CPU.md),
  [docs/GLM5_GPU.md](GLM5_GPU.md) and [docs/MINIMAX_M3_CPU.md](MINIMAX_M3_CPU.md)).
  Other split families without adapters keep the inspect-only hint.
- **Fingerprints.** For split GGUF, `Engine::load` uses the summed shard bytes as `file_bytes`,
  shard 0's merged metadata and the per-shard tensor layout (names, dims, types, offsets, sizes).
  Paths are never hashed, so opening a different shard of the same model or renaming the shard
  directory/prefix yields the same slot-cache fingerprint; changing the shard layout, tensor
  metadata or total bytes changes it.
- **Conversion.** `loki convert` accepts any split shard path or the shard directory and streams
  every tensor's zero-copy range from its owning shard into `GgufStreamBuilder`, writing one
  canonical GGUF with `split.*` metadata removed, shard 0's other metadata preserved and tensor
  order/types/bytes preserved for `--quant copy` (casts/quantization follow the same row rules as
  other inputs). `loki quantize` on a split input also opens the full sharded view and writes a
  single GGUF without `split.*` keys. Single-file GGUF inputs to `loki convert` keep their existing
  "already a GGUF" rejection.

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
| `muse_glimmer_text` / `MuseGlimmerTextModel` (or multimodal wrapper `muse_glimmer` / `MuseGlimmerForConditionalGeneration` with nested `text_config`) | `muse-glimmer` | Dense SwiGLU text model; centered norms, attention output gate, sliding/NoPE schedule, synthesized Q/K norm vectors, logit multiplier/softcap |

`muse-glimmer` config fields: `hidden_size`, `num_hidden_layers`, `num_attention_heads`,
`num_key_value_heads`, `head_dim`, `intermediate_size`, `vocab_size`,
`max_position_embeddings`, `rms_norm_eps`, `post_norm_eps` (must be `1e-8`),
`hidden_activation`/`hidden_act` (must be `silu`), `attention_bias: false`,
`sliding_window`, `layer_types` (or the default full-attention every 4th layer counted from
the end; the canonical 52-layer `[sliding, sliding, sliding, full] * 13` schedule is enforced),
`rope_parameters` (`rope_type: default`, `rope_theta`) or top-level `rope_theta`,
optional `layer_rope_theta` (`0` on full/NoPE layers, the global theta on sliding layers),
`qk_scale_factor` (default `3.87`), `output_multiplier` -> `muse-glimmer.logit_scale`
(default `0.19611613513818404`), `final_logit_softcapping` -> `muse-glimmer.final_logit_softcapping`
(default `20.0`), `tie_word_embeddings: false` (an untied `lm_head.weight` is required), and
token ids. Metadata emits `general.type=model`, the 14 required `muse-glimmer.*` keys and
`tokenizer.ggml.pre=llama4`; the tokenizer must be the GPT-2 byte-level BPE / llama4 (GPT-4o
o200k) pre-tokenizer (SentencePiece `tokenizer.model` is rejected for Muse-Glimmer) with
`<|eot|>` emitted as `tokenizer.ggml.eot_token_id` when present. Vision tensors in a
multimodal wrapper (`model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`)
are skipped with a warning. `quantization_config` in `config.json` is rejected as
`PreQuantized`; non-default RoPE scaling, `tie_word_embeddings: true`, biases, unknown tensors
and mismatched shapes are rejected.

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
| Muse-Glimmer `embed_tokens.weight` / `lm_head.weight` | `token_embd.weight` / `output.weight` | `[V,H]` -> `[H,V]` |
| Muse-Glimmer `norm.weight` | `output_norm.weight` | `[H]`, cast to F32 if BF16/F16 |
| Muse-Glimmer `layers.l.input_layernorm.weight`, `post_attention_layernorm.weight`, `pre_feedforward_layernorm.weight`, `post_feedforward_layernorm.weight` | `blk.l.attn_norm.weight`, `post_attention_norm.weight`, `ffn_norm.weight`, `post_ffw_norm.weight` | `[H]` F32, centered weight `+1` (BF16/F16/F32 source) |
| Muse-Glimmer `self_attn.{q,k}_proj.weight` | `blk.l.attn_{q,k}.weight` | `[H,q_dim]` / `[H,kv_dim]`; rows reordered from split-half `rotate_half` to interleaved GGML-NORM pairs per head |
| Muse-Glimmer `self_attn.{v,o,gate}_proj.weight`, `mlp.{gate,up,down}_proj.weight` | `blk.l.attn_{v,output,gate}.weight`, `ffn_{gate,up,down}.weight` | reversed dims, raw bytes unchanged |
| Muse-Glimmer synthesized Q/K norm gains | `blk.l.attn_q_norm.weight` (all `qk_scale_factor`), `attn_k_norm.weight` (all `1.0`) | `[head_dim]` F32 constants |

The Muse-Glimmer mapping enforces exactly `3 + 14 * layers` tensors with the same names,
shapes, and F32 norm rules as the GGUF loader (`MuseGlimmerConfig::validate_tensors`). Direct
loading materializes the Q/K row-interleaved matrices and F32 norm transforms (about 3.0 GiB
for a BF16 52-layer 30B checkpoint; bounded by `--max-materialize-mib` / the RAM-aware default),
while `loki convert` streams every row reorder/norm transform with bounded row batches and no
whole-model materialization. Quant conversion (`loki convert --quant ...`) keeps all `*_norm.weight`
tensors F32 (reported as fallbacks) because the Muse-Glimmer loader requires F32 norms.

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
  required bytes exceed the RAM-aware default budget `inspect` reports `loadable: false` with the
  raise-budget/convert hint. Larger single gathers fail with `UnsupportedLayout`.
- Sharded `pytorch_model.bin.index.json` uses the same validation as SafeTensors (`weight_map`,
  relative shard names confined to the model directory, exact per-shard tensor sets, optional
  `metadata.total_size` cross-checked against the sum of tensor bytes). Shards are opened once and
  merged in index order. `module.` prefixes from `DataParallel` state dicts are stripped before the
  shared HF prefix-scheme mapping.
- `general.source_format` is set to `"torch_bin"` (vs `"safetensors"`) to keep slot-cache
  fingerprints distinct.

## Legacy v3 container (`.ninfer`)

The reader (`legacy_v3.rs`) is header-only and bounded; direct loading adds a read-only mmap of
the payload. Nothing is decompressed and no weight bytes are read during `loki inspect`.

### Container layout and validation

- Header (32 bytes): magic `NINFER\0\x03` (8 bytes), little-endian `u64` JSON metadata length,
  16-byte digest (recorded as hex; not verified). JSON metadata starts at offset 32;
  `payload_start = align_up(32 + json_len, 4096)`; `payload_len = file_len - payload_start`.
  `json_len` must be `2..=64 MiB`; the JSON is parsed with `serde_json` (UTF-8 enforced, bounded
  depth) into typed structs that ignore unknown fields.
- `components`: map name → `{config, resources: {alias: resource_object_id}}` (plus ignored
  fields such as `target`/`proposal`). The first `architectures[0]` and `model_type` are read for
  classification and geometry checks. Every referenced resource must be a `resource` object.
- `objects`: unique ids; `kind` is `tensor` or `resource`.
  - `resource`: `encoding == "raw_bytes_v1"`, `offset + bytes <= payload_len` (resources and
    tensors share the payload).
  - `tensor`: `shape` (1–4 positive dims), `offset`, `bytes`, `format`, `layout`. Formats
    `gguf_q4_0`/`gguf_q4_1`/`gguf_q5_0`/`gguf_q5_1`/`gguf_q8_0`/`gguf_q8_1`/`gguf_q2_k`/
    `gguf_q3_k`/`gguf_q4_k`/`gguf_q5_k`/`gguf_q6_k`/`gguf_q8_k`/`gguf_iq1_s`/`gguf_iq1_m`/
    `gguf_iq2_xxs`/`gguf_iq2_xs`/`gguf_iq2_s`/`gguf_iq3_xxs`/`gguf_iq3_s`/`gguf_iq4_nl`/
    `gguf_iq4_xs`/`gguf_mxfp4`/`gguf_nvfp4`/`gguf_tq1_0`/`gguf_tq2_0`/`gguf_q1_0`/`gguf_q2_0`/
    `gguf_ptq1_0` map to the corresponding `loki-gguf` block type and require layout
    `gguf_blocks_v1`; `fp32`/`fp16`/`bf16`/`int8`/`int16`/`int32`/`int64`/`fp64` map to element
    types and require layout `contiguous_le_v1`. The innermost shape dimension must be a multiple
    of the block size; `bytes` must equal `tensor_byte_len(ty, numel)`. Object ranges are sorted
    and must not overlap (alignment gaps such as 4 KiB/128-byte padding are allowed).
  - Limits: 1,000,000 objects, 5,000,000 bindings, 4,096 parts per binding, 64 components, 64 MiB
    JSON; all offset/length/alignment arithmetic is checked over `u64`.
- `bindings`: parameter name → `{object}` (whole object) or `{parts: [{object, range:
  [start_elem, end_elem]}]}`. **Ranges are flat element indices in the object's logical
  row-major `[out, in]` tensor, not byte ranges.** Each part must satisfy `0 <= start < end <=
  numel`, `start % block_size == 0` and `(end - start) % block_size == 0`; multi-part bindings
  are accepted only when all parts reference the same object and are consecutive/contiguous
  (concatenated as one slice), otherwise rejected as `UnsupportedLayout`. Derived part shape is
  `[count / last_dim, last_dim]` when the object has rank ≥ 2 and the count divides evenly, else
  `[count]`.
- `files`: exactly one entry `{path: null, payload_bytes}` with `payload_bytes == payload_len`
  for direct loading and conversion (multi-file or non-null `path` → `UnsupportedLayout
  ("external container files")`; `loki inspect` still reports the container and flags it).
- `uses` is counted; `provenance` is retained but unused; unknown fields are ignored.

### Architecture classification and direct loading

Classification examines the `text` component's config: a container is classified as `qwen4exp` only
when **both** `config.architectures[0] == "Qwen4ExpForCausalLM"` **and**
`config.model_type == "qwen4_exp_text"`. Containers missing either field or carrying any other
value are classified as an unsupported text architecture (`architecture` = the non-empty
`model_type`, else `architectures[0]`).

| Container | `loki inspect` | Direct load / `loki convert` |
|---|---|---|
| `text` with `architectures[0] = Qwen4ExpForCausalLM` **and** `model_type = qwen4_exp_text` (+ `ngram`, `mtp` components) | `architecture: "qwen4exp"`, `loadable` from the adapter plan/budget | **Yes** — mapped to the canonical `qwen4exp` virtual GGUF view |
| `text` with `architectures[0] = DeepseekV41ForCausalLM` **and** `model_type = deepseek_v41` (+ `engram`, optional `dspark`/`vision`) | `architecture: "deepseek_v41"`, `loadable: true` when the Engram companion is found/valid, adapter counts/requirements in warnings | **Yes** - 1039-tensor zero-copy virtual GGUF over main + companion mmaps (`--engram-table` / sibling auto-discovery; `--no-engram` allows degraded load) |
| Component-only DeepSeek-V4.1 Engram companion (`DeepseekV41EngramTable` / `deepseek_v41_engram`) | `architecture: "DeepseekV41EngramTable"`, `loadable: false`, validated table/hot-profile notes | `NotLoadable` (load the text container; companion is attached automatically or via `--engram-table`) |
| `text` with another architecture or missing/mismatched Qwen4/DeepSeek markers | `loadable: false`, inspect-only hint, all components/resources listed | `UnsupportedArchitecture` with an inspect-only hint (architecture adapter pending) |
| No `text` component (other component-only table containers) | `loadable: false`, component-only hint | `NotLoadable` (no text model component) |

External Engram tables are separate legacy v3 containers: the main container's `engram` component
declares no inline table, and `loki inspect` looks for sibling matches among `.ninfer` files whose
name contains `engram` (case-insensitive) or shares the main container's leading `<prefix>-` name
prefix. Every component-only `engram` container whose `layers`, `layer_rows` and `rows` match the
main `engram` component config (or, when absent there, the text config's `engram_layer_ids` and
`engram_num_embeddings`), whose `table_sha256` equals the main-declared digest when the main
declares one (missing or mismatched digests are rejected), and whose `engram/table` binding,
shape/type/bytes and `NFNGHOT1` hot-profile header/ids validate is collected. Exactly one valid
match is attached; more than one is an ambiguous-companion error naming all candidates (pass
`--engram-table` to choose explicitly). `validate_engram_container` enforces the same
rows/format/shape/bytes/digest/hot-profile rules for explicit paths and for `inspect` of a
standalone companion. `architecture_of()` recognizes `qwen4exp` and `deepseek_v41` main
containers (used by the CLI GPU-layer guard); other legacy v3 files return `None` (the DeepSeek
companion is reported as `deepseek_v41_engram`).

### Qwen4-35B-A3B (`qwen4exp`) mapping

Preconditions (errors name the offending config field as `UnsupportedFormat: unsupported legacy v3
qwen4 geometry '<field>'`): text config with `architectures[0] = Qwen4ExpForCausalLM` **and**
`model_type = qwen4_exp_text`, hidden 2048, vocab 248320, 40 layers, context 1048576, 16 heads / 2
kv / head_dim 256, partial RoPE 64 dims
with M-RoPE sections `[11,11,10]`, GDN 16 key / 32 value heads × 128, conv kernel 4, 256 experts
top-8, FF 512, shared FF 512, HC 4 streams / lowrank 256, indexer 4×128 top-2048 / ratio 4,
schedule `linear_attention` except every 4th layer (`full_attention`), PLE layer `[1]`, n-gram
3/8, seed 1234, base 10,000,000, divisor 512, `rms_norm_eps` 1e-6, `tie_word_embeddings=false`,
`gdn_gate_silu=false`; `ngram` config `Qwen4ExpNgramTable` with 16 prime head vocabs, rows
160,003,584, row width 128 and table format `gguf_q8_0` (or `gguf_q5_0`); `mtp` config
`Qwen4ExpMTP` with 256 experts and theta 1e7. The `vision` component is ignored (its bindings are
counted in a warning). Any binding outside the rule table (other than ignored `vision/*` and
`proposal/*` bindings) fails the load with `UnsupportedLayout` listing up to five names; variants
can never load silently with a partial rule match. Missing bindings are named, and the produced
plan is self-checked against the 912-tensor `qwen4exp` inventory (names, dims, types, expert type
grouping).

Synthesized metadata: `general.architecture=qwen4exp`, `general.type=model`, `general.name` from
the container `metadata.name`, `general.source_format=legacy_v3`, the 39 required `qwen4exp.*`
keys from the component configs (block_count 41, context_length, embedding_length, head counts
and key/value lengths, RMS epsilon, rope freq/dim/sections, expert counts/lengths, nextn 1, SSM
geometry, 41-entry recurrent schedule, interval 4, HC count/low_rank, indexer geometry,
compress ratios, PLE layers/ngram size/heads/conv kernel/eos 248044/image 248056/embedding width
128/multipliers/head offsets/head vocab sizes) and the tokenizer keys below.

Tokenizer synthesis reads `text` resources (`tokenizer.json`, `tokenizer_config.json`,
`chat_template.jinja`; aliases or `resource/text/<name>` object ids): the embedded compatibility
export carries `model.ignore_merges=true` and `Split` behavior `"Isolated"`, both accepted for
legacy resources (Hugging Face directories keep rejecting `ignore_merges=true`; `Isolated` is the
standard enum spelling everywhere). The base 248,044-token BPE vocabulary plus 33 added tokens
(248,077) is padded to 248,320 with 243 `UNUSED` entries, matching the GGUF tokenizer;
`tokenizer.ggml.model=gpt2`, `pre=qwen4`, `eos_token_id=248046`, `bos/padding=248044`,
`add_bos/add_eos=false`, `clean_spaces=false`, merged qwen4 tokenizer, and `tokenizer.chat_template`
from `chat_template.jinja`. Prompt rendering and token ids are identical to the canonical GGUF. The
embedded `generation_config.json` is intentionally ignored by the legacy adapter: the container's
export lists `eos_token_id: [248046, 248044]`, whereas the `qwen4exp` tokenizer contract requires
the scalar EOS `248046` supplied by `tokenizer_config.json` (merging the list would emit an EOS
array and an extra stop id).

Tensor mapping (`P = text/layers/L` or `mtp/layer` for block 40; `blk = blk.L`):

| Container binding | GGUF tensor (dims) | Mode |
|---|---|---|
| `text/token_embedding`, `text/output_head` | `token_embd.weight`, `output.weight` `[2048, 248320]` Q8_0 | zero-copy |
| `text/final_mixer/{down,up}` | `output_hc_{down,up}.weight` `[8192,256]` / `[256,8192]` Q8_0 | zero-copy |
| `text/final_mixer/norm` | `output_hc_norm.weight` `[8192]` F32 | BF16 → F32 with **+1.0** |
| `ngram/table` `[rows,128]` Q8_0 | `per_layer_token_embd.weight` `[128,160003584]` Q8_0 | zero-copy; the engine now accepts Q5_0 or Q8_0 tables |
| `{P}/attn_hc/norm`, `mlp_hc/norm` | `{blk}.hc_{attn,ffn}_norm.weight` `[8192]` F32 | BF16 → F32 **+1.0** |
| `{P}/{attn_hc,mlp_hc}/{down,inject}` | `{blk}.hc_{attn,ffn}_down_inject.weight` `[8192,260]` Q8_0 | concat `down` (256 rows) ++ `inject` (4 rows) |
| `{P}/{attn_hc,mlp_hc}/up` | `{blk}.hc_{attn,ffn}_up.weight` `[256,8192]` Q8_0 | zero-copy |
| `{P}/moe/router` | `{blk}.ffn_gate_inp.weight` `[2048,256]` F32 | BF16 row slice → F32 cast |
| `{P}/moe/shared_score` | `{blk}.ffn_gate_inp_shexp.weight` `[2048]` F32 | BF16 row slice → F32 cast |
| `{P}/moe/shared/{gate,up}` | `{blk}.ffn_{gate,up}_shexp.weight` `[2048,512]` Q8_0 | zero-copy row slices of one packed object |
| `{P}/moe/shared/down` | `{blk}.ffn_down_shexp.weight` `[512,2048]` Q8_0 | zero-copy |
| `{P}/moe/experts/E/down` | `{blk}.ffn_down_exps.weight` `[512,2048,256]` K-quant (block 40: Q8_0) | zero-copy whole object (expert-major parts tile it) |
| `{P}/moe/experts/E/{gate,up}` | `{blk}.ffn_{gate,up}_exps.weight` `[2048,512,256]` (same type, K-quant; block 40 Q8_0) | de-interleave 256 expert chunks of 512 rows from the packed gate\|up object (one byte copy) |
| `{P}/gdn/{query,key,value,z}` | `{blk}.attn_qkv_gate.weight` `[2048,12288]` Q8_0 | packed `[q\|k\|v\|z]`; query/key zero-copy order, value/z 128-row head blocks de-interleaved (16-head halves: legacy order `h0,h16,h1,h17,...`) |
| `{P}/gdn/a_log` `[32]` F32 | `{blk}.ssm_a` `[32]` F32 | de-interleave even/odd halves then `-exp(x)` in F32 |
| `{P}/gdn/dt_bias` `[32]` F32 | `{blk}.ssm_dt.bias` `[32]` F32 | de-interleave even/odd halves |
| `{P}/gdn/{a_projection,b_projection}` | `{blk}.ssm_beta_alpha.weight` `[2048,64]` Q8_0 | 64-row permutation: container `[alpha interleaved 16-row halves \| beta interleaved]` → GGUF `[beta 0..31 \| alpha 0..31]` |
| `{P}/gdn/convolution` `[4,8192]` BF16 | `{blk}.ssm_conv1d.weight` `[4,8192]` F32 | BF16 → F32 + tap-major→channel-major transpose + GDN value-channel order |
| `{P}/gdn/norm` `[128]` BF16 | `{blk}.ssm_norm.weight` `[128]` F32 | plain BF16 → F32 cast |
| `{P}/gdn/output` | `{blk}.ssm_out.weight` `[4096,2048]` Q8_0 | zero-copy |
| `{P}/attention/{query,gate}` | `{blk}.attn_q.weight` `[2048,8192]` Q8_0 | 32 head blocks of 256 rows: legacy stores even heads then odd heads; GGUF stores heads in natural order |
| `{P}/attention/{key,value}` | `{blk}.attn_{k,v}.weight` `[2048,512]` Q8_0 | zero-copy row slices of one packed object |
| `{P}/attention/output` | `{blk}.attn_output.weight` `[4096,2048]` Q8_0 | zero-copy |
| `{P}/attention/{query,key}_norm` | `{blk}.attn_{q,k}_norm.weight` `[256]` F32 | BF16 → F32 **+1.0** |
| `{P}/indexer/{query,key}` | `{blk}.indexer.{q,k}_proj.weight` `[2048,512]` / `[2048,128]` BF16 | zero-copy row slices of one packed object |
| `{P}/indexer/{query,key}_norm` | `{blk}.indexer.{q,k}_norm.weight` `[128]` F32 | BF16 → F32 **+1.0** |
| `text/layers/1/ple/{key,value}` | `blk.1.ple_{key,value}.weight` `[2048,8192]` / `[2048,2048]` Q8_0 | zero-copy row slices of one packed object |
| `text/layers/1/ple/norm_{key,query,conv}` | `blk.1.ple_norm_*.weight` `[8192]` F32 | BF16 → F32 **+1.0** |
| `text/layers/1/ple/convolution` `[8192,4]` BF16 | `blk.1.ple_conv1d.weight` `[4,8192]` BF16 | zero-copy (identical bytes) |
| `mtp/{embedding_norm,hidden_norm}` | `blk.40.nextn.{enorm,hnorm}.weight` `[2048]` / `[8192]` F32 | BF16 → F32 **+1.0** |
| `mtp/final_mixer/norm` | `blk.40.nextn.hc_head_norm.weight` `[8192]` F32 | BF16 → F32 **+1.0** |
| `mtp/final_mixer/{down,up}` | `blk.40.nextn.hc_head_{down,up}.weight` `[8192,256]` / `[256,8192]` Q8_0 | zero-copy |
| `mtp/fc_embedding` + `mtp/fc_hidden` `[2048,2048]` Q8_0 | `blk.40.nextn.eh_proj.weight` `[4096,2048]` Q8_0 | row interleave: GGUF row `r` = embedding row `r` ++ hidden row `r` (two 2176-byte Q8_0 rows) |

Numeric-transform tensors are small and use three element operations (`F32Op`): BF16→F32 with
`+1.0` (all HC/attention/indexer/PLE gain vectors and the MTP norms), 32-value F32 `-exp` after
de-interleaving (`a_log`), and the GDN convolution reorder. Everything else is either zero-copy
or byte-range concatenation (de-interleave/concat/interleave rows or blocks).

**Cost on the real Qwen4-35B-A3B container** (47,398,967,040 bytes; 1191 objects = 1185 tensors +
6 resources; 32,934 bindings = 32,491 consumed + 443 ignored vision/proposal bindings, with
many-to-one expert bindings): 912 GGUF tensors, **14,611,213,824 bytes (13.61 GiB) materialized**
(12.41 GiB gate/up de-interleave, 0.74 GiB GDN `attn_qkv_gate` head reorder, 0.18 GiB
`attn_q` head reorder, 0.17 GiB HC `down+inject` concats, MTP `eh_proj` interleave and casts),
while the PLE table (21.76 GiB Q8_0), routed `down` experts (7.47 GiB), embeddings/head and the
remaining tensors stay zero-copy mmap slices. The RAM-aware default `--max-materialize-mib`
budget (`min(16 GiB, 25% physical RAM)`) must cover it (on a 12 GiB machine use an explicit
higher budget or `loki convert`); lowering the budget below 13.61 GiB fails with
`MaterializationRequired` (hint: raise
the budget or run `loki convert <src> -o model.gguf`). With the container's Q8_0 PLE table the
greedy France answer is `Paris` + stop 248046; PLE row values differ from Q5_0 GGUF files by
quantization noise only.

Conversion (`loki convert qwen4.ninfer -o out.gguf [--quant ...]`) uses the same plan without
materializing whole tensors: `copy` streams raw ranges/concatenations in 8 MiB chunks, casts and
`F32Op` tensors are evaluated per tensor and written or row-encoded to the requested quantization
target; the largest `F32Op` is the BF16 `[4,8192]` GDN convolution (64 KiB input + 128 KiB F32
values + 128 KiB output bytes ≈ 0.4 MiB transient). The Q8_0 PLE table stays Q8_0 with `--quant
copy`, is re-encoded with an explicit compatible target such as `--quant q5_0`, and under
incompatible targets (e.g. `--quant q4_k_m`, block size 256 vs its 128-element rows) keeps its
block-aligned Q8_0 source type rather than being inflated to F32; the report lists that fallback
with actual `q8_0` and reason `kept source quantization q8_0`. On the real container `--quant
q4_k_m` reports a preflight/written size of 42,230,493,952 bytes with 144 fallbacks (1 kept source
quantization = the Q8_0 PLE table, 143 small-row F32 casts) and the PLE tensor remains Q8_0.
`ConvertReport.input_format` is `legacy_v3`.

## Muse-Glimmer (`muse-glimmer`) GGUF checkpoints

Muse-Glimmer 1.5 30B GGUF files (`general.architecture = muse-glimmer`) bypass the generic
`ModelConfig` path and load through `loki_engine::muse_glimmer` (`docs/MUSE_GLIMMER_CPU.md`,
`docs/MUSE_GLIMMER_GPU.md`). The CPU runner is unchanged; the wgpu client optionally runs a
GPU prefix (raw IQ4_XS/Q5_K/Q6_K/F32 GEMV kernels, f32 GPU KV tables/rings, attention, norms,
RoPE/gate/SwiGLU, planner with per-buffer matrix/head limits, bounded 256 MiB upload staging,
error-scoped shared/per-slot/forward GPU work, and hybrid CPU tail) with `--device gpu|auto` and
`--gpu-layers N|auto|all`, `--vram-budget-mib`. `ModelInfo.offload` stays `None` for Muse
(`muse_glimmer.gpu` carries the layout); `--gpu-layers all`/omitted/`auto` all use the planner
and `--device cpu --gpu-layers all` remains a valid CPU no-op.
`loki-formats` includes `muse-glimmer` in the GGUF supported-architecture list, so `loki inspect`
reports the architecture, 731-tensor/quantization histogram and `loadable: true`.
`MuseGlimmerConfig::from_gguf` + `validate_tensors` strictly require the 14 architecture keys
(block count, context/embedding/FFN lengths, head count/kv, key/value lengths, RMS epsilon,
sliding window + boolean pattern, RoPE theta, logit scale and final softcap), tokenizer metadata
(`model = gpt2`, `pre = llama4`, token array length matching `token_embd.weight`), the exact
`3 + 14 * layer` tensor names/shapes and F32 norms with supported matrix types, plus checked
full-file byte ranges; unknown `muse-glimmer.*` keys are rejected while `general.*` auxiliary,
`atomic.*` ablation and `quantize.*` importance metadata are ignored because edits are already
baked into the stored weights. Hugging Face SafeTensors/PyTorch input for Muse-Glimmer
(`model_type = muse_glimmer_text`, or a multimodal `muse_glimmer` wrapper with `text_config`)
is synthesized into the canonical `muse-glimmer` virtual GGUF view: the mapper inverts the
stored conventions (per-head Q/K projection rows are reordered from split-half `rotate_half`
to interleaved GGML-NORM pairs, centered layer norms gain `+1` as F32, Q/K norm gains are
synthesized as constant F32 `3.87` / `1.0` vectors, and final `output_norm.weight` is cast to
F32 without shifting). Vision tower/adapter/projection tensors in multimodal directories are
skipped with a warning. `loki convert` streams the row permutations and norm transforms with
bounded row batches; `--quant` recipes keep every `*_norm.weight` tensor F32 (reported as
fallbacks) so the converted GGUF stays loadable by `MuseGlimmerConfig::validate_tensors`.
HF tokenizers must classify as `tokenizer.ggml.pre = llama4` (GPT-2 byte-level BPE over the
GPT-4o/o200k pre-tokenizer); `<|eot|>` is emitted as `tokenizer.ggml.eot_token_id` when present.
The `tokenizer.ggml.pre = llama4` byte-level BPE pre-tokenizer (GPT-4o/o200k regex,
aliases `gpt-4o`/`kanana2`/`talkie`) is implemented in `loki-tokenizer` and the native chat
renderer lives in `loki-engine/src/chat.rs`. The complete IQ4_XS file (15,218,454,464 bytes)
inspects in 1.37 s as 731 tensors (`f32` 313, `iq4_xs` 365, `q5_K` 52, `q6_K` 1, loadable),
loads with `kv_type = "f32"` and 386,793,472 KV bytes at 8,192 context, tokenizes the rendered
823-char France chat prompt to the expected 166 ids, and passes greedy sanity (raw CLI prompt
returns `Paris`); real-model CPU timing and test details are in `docs/MUSE_GLIMMER_CPU.md`
and the RTX 4080 GPU/hybrid coverage/measurements are in `docs/MUSE_GLIMMER_GPU.md`.

### DeepSeek-V4.1-Flash-1214 (`deepseek_v41`) mapping

Preconditions: text config `architectures[0] = DeepseekV41ForCausalLM` and
`model_type = deepseek_v41` with the canonical geometry and schedules (40 layers, hidden 5120,
vocab 129280, 64 heads x 512, q/o LoRA 1280/1024 with 8 groups, window 128, ratios
`[0,0,2x18,1x20]`, KV sources `[2,8,14,20]`, index sources `[2,8,14,20,24,28,32,36]`,
candidate source 20 / 2048 blocks of 8, indexer 32x128 top-512, 384 experts top-6 + 1 shared,
mHC 4 streams / 20 iterations, Engram layers `[1,14]` with validated multipliers/primes/offsets
that sum to 384,006,168 + 384,016,682 rows, RoPE theta 10000 / compressed 160000 with YaRN 16x
orig 65536 beta 32/1, rms eps 1e-20, hc eps 1e-6, swiglu clamp 10, routed scale 1.5, untied
head). Optional `dspark` component (`DeepseekV41DSpark`: 3 stages, block 5, markov 256, 128
experts top-3, noise 128799, target layers 37/38/39) adds 75 `dspark.*` tensors mapped and
validated but inert; `vision/*` bindings (299 in the real container) are ignored with a warning.

The mapper consumes 962 text bindings + 75 DSpark bindings and adds two virtual tensors
(`engram_token_map` I32 `[129280]` over the embedded resource bytes, `engram_table.weight` IQ4_NL
`[256, 768022850]` over the companion container mmap) = **1039 tensors, 0 bytes materialized**.
Fused `attention/{query_a,kv}` and `moe/{shared_gate,shared_up}` objects are split into zero-copy
row-slice ranges; `output_b` uses Q8_0 for layers 0..31 and Q5_K for 32..39, `shared_down` uses
Q5_K for layers 0..9 and Q8_0 for 10..39; routed experts are whole-object IQ1_M/IQ2_XXS/IQ2_XS
ranges. Synthesized metadata uses `general.architecture=deepseek_v41`,
`general.source_format=legacy_v3`, validated `deepseek_v41.*` keys (unknown namespaced keys
rejected), and the embedded tokenizer contract (`tokenizer.ggml.pre=deepseek-v41`, 129,280
tokens, 127,741 merges, BOS 0 / EOS 1 / PAD 2, chat template). `source_bytes = main + engram`.

An explicit `--engram-table` path is validated strictly (including the digest policy); otherwise
sibling discovery collects all valid matches and rejects ambiguity. The validated companion is
resolved once while opening the main container and carried in `OpenedModel.engram_companion`.
Without a companion the main container is still inspectable (`loadable: false` with a companion
hint); a degraded direct load is possible through `Engine::load_with_engram` with `no_engram`
(`--no-engram`), which skips companion discovery and validation entirely (even an explicit table
path is ignored). `loki convert` rejects these containers with a clear two-container hint.
Feasibility review: a canonical GGUF conversion would have to merge the ~138 GiB main+DSpark
container and ~103 GiB Engram companion (~241 GiB total) through a streaming writer for the
packed expert/Engram layouts and emit a single file larger than typical free disk/RAM budgets;
the current adapter is a read-only zero-copy virtual view over two mmaps, so conversion stays
deferred and the rejection explains both the two-container layout and the direct-load flags
(`--engram-table` / sibling auto-discovery / `--no-engram`).
Engine/CLI usage, forward math, state, streaming memory and measured CPU performance are
documented in [`DEEPSEEK_V41_CPU.md`](DEEPSEEK_V41_CPU.md); the explicit wgpu hybrid GPU
backend (full GPU text forward, host Engram gather, host router/indexer selection readbacks,
host expert staging, measured cold/warm speed and limits) is documented in
[`DEEPSEEK_V41_GPU.md`](DEEPSEEK_V41_GPU.md).

## Conversion (`loki convert`)

`convert_to_gguf(input, output, opts)` (CLI `loki convert <src> -o out.gguf [--quant Q] [--to gguf]
[--force]`) supports SafeTensors and PyTorch `.bin` files, Hugging Face directories, split GGUF
shard sets (any shard path or the shard directory, merged into one canonical single-file GGUF) and
canonical Qwen4 legacy v3 (`.ninfer`) containers:

- The synthesis plan is identical to direct loading. Planned tensor copies/casts/quantization are
  streamed into `GgufStreamBuilder` (no whole-tensor materialization), while container
  materialization (PyTorch deflated storage decompression + non-contiguous gathers) is charged
  against `ConvertOptions.max_materialize_bytes` (CLI: global `--max-materialize-mib`,
  RAM-aware default `min(16 GiB, 25% physical RAM)`) before each allocation; over-budget inputs fail with `MaterializationRequired` and no
  output/temp file. Metadata (config + tokenizer), tensor names, dims, order and payloads are
  copied. For legacy v3 inputs, legacy transforms (row/block reorders, casts, `+1`, `-exp`,
  convolution reorder, gate/up de-interleave) are streamed or computed per small tensor without
  materializing the 12+ GiB of gathered weights.
- `--quant copy` (default) preserves each synthesized tensor's type and bytes exactly (for gathered
  or split tensors the bytes are streamed from the source ranges in GGUF order).
- `--quant f32|f16|bf16|f64|i8|...` casts every tensor per row via `dequantize_row` →
  `encode_f32`. `--quant q8_0|q4_0|q4_1|q5_0|q5_1|q8_1|q2_k|q3_k|q4_k|q5_k|q6_k|q8_k|iq...|mxfp4|
  nvfp4|tq...|q1_0|q2_0|ptq1_0` and mixed recipes (`q4_k_m`, `q4_k_s`, `q5_k_m`, `q5_k_s`,
  `q3_k_m`, `q3_k_s`) re-encode every tensor whose contiguous row length (`dims[0]`) is divisible
  by the target block size. **Recipe caveat:** for block-incompatible rows whose synthesized tensor
  is already quantized and block-aligned in its own source type, the source quantization is kept
  instead of inflating it to F32 (e.g. the Qwen4 Q8_0 PLE table `[128, 160003584]` stays Q8_0
  under `--quant q4_k_m`, and is streamed as a raw copy); only unquantized block-incompatible
  sources fall back to F32 (e.g. small BF16/F16/F32 norm or bias rows). Both cases are listed in
  `ConvertReport.fallback[]` (with `requested`, `actual` = source type or `f32`, and a reason:
  `…; kept source quantization <type>` for preserved sources, or the plain row-length reason for
  F32) and printed by the CLI (`preflight fallback:` and `fallback:` lines, `requested → actual`).
- Preflight before writing: after planning output types but **before** creating the output/temp
  file, `convert_prepared` prints a `convert: preflight:` line with tensor/copied/converted counts,
  the estimated GGUF output size in bytes/GiB (mirroring `GgufStreamBuilder`'s 24-byte header,
  metadata/tensor-header encoding and data alignment), header/metadata vs tensor bytes, source
  size/format, and per-fallback lines plus kept-source vs F32 fallback counts. A debug build
  asserts the estimate equals the written file size.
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
  converting single-file GGUF inputs (use `loki quantize`) are rejected; split GGUF shard sets are
  accepted and merged into a single GGUF (see "Split GGUF shard sets" above). Progress (`tensor i/N`, types, bytes,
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

### Legacy v3 containers for other architectures

`loki inspect` parses any legacy v3 container (same header/JSON/object/binding validation as above)
and reports components (with each component's `architectures[0]`/`model_type`), tensor/resource
counts, binding counts (with element-part count), `uses` count, metadata JSON size, payload start
and digest, payload `files` status, dtype histogram, params/bytes, referenced resource object ids
and warnings. For a directly supported text architecture (`qwen4exp`, `deepseek_v41`, or the CPU MiniMax path
when present in the legacy container) the report includes adapter counts/requirements; unsupported
text architectures and containers missing/mismatching their architecture markers report
`loadable: false` with an inspect-only hint; `open_model` returns `UnsupportedArchitecture`. A container without a `text` component (component-only tables
such as an external Engram table) reports `loadable: false` with a component-only hint and
`open_model` returns `NotLoadable`. A main container whose `engram` component declares an external
table reports the validated sibling component-only Engram container (or a validation/ambiguity
warning) using the same name prefilter, config matching and digest policy as direct loading.
Inspect on a standalone companion validates its table binding/shape/type/bytes and `NFNGHOT1`
profile directly (reporting `engram table validated`) while staying `loadable: false`
inspect-only. Real DeepSeek V4.1 containers report 1,218 tensors / 6 resources (main, 148.1 GB,
companion note naming the Engram table container in the same directory) and 1 tensor / 1 resource
(`resource/engram/hot_profile`, 110.9 GB); companion inspect now scans the 86.4M-row hot profile
(~0.15 s warm) rather than being header-only.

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
  generation. `generation_config.json` is optional: if it is oversized, both the Hugging Face
  directory path and the shared in-memory resource path ignore it with the warning `ignoring
  generation_config.json: size exceeds the 16777216-byte limit` instead of failing the load.
- **Input limits.** `tokenizer.json` is capped at 64 MiB, SentencePiece `tokenizer.model` at
  256 MiB, and sidecar JSON (`tokenizer_config.json`, `added_tokens.json`,
  `generation_config.json`) at 16 MiB (oversized optional `generation_config.json` warns and is
  ignored as above; oversized required tokenizer files fail with `Limits`); token id/vocabulary
  and added-token counts are bounded by 2,000,000 and merge rules by 1,000,000, with `Limits`
  errors before large allocations.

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
`eos_token_id` contributes to the EOS union as described above (an oversized file is ignored with
a warning); `chat_template.jinja` is a template fallback.
`bos_token_id`/`pad_token_id` from `config.json` are fallbacks when
`tokenizer_config.json` does not resolve a token string. Out-of-range ids are
warned about and ignored. Legacy v3 Qwen4 containers pass the same embedded files
(`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`) directly from container
resources instead of a directory; their compatibility `tokenizer.json` uses `Split` behavior
`"Isolated"` (standard enum spelling, also accepted for directories) and
`model.ignore_merges=true` (accepted only for legacy resources; the complete embedded merge list
is used as usual). The embedded `generation_config.json` is intentionally not passed to
synthesis: its `eos_token_id` list `[248046, 248044]` is superseded by the scalar EOS `248046`
from `tokenizer_config.json` required by the `qwen4exp` contract (asserted by the env-gated real
container test).

## Inspection (`loki inspect`)

`loki inspect <path> [--json]` prints a `ModelReport` (alias `ModelSummary`):
`format`, `container`, `path`, `architecture`, `name`, `tensor_count`,
`total_params`, `total_tensor_bytes`, `dtypes` histogram, `shards` (`file`,
`bytes`, `tensor_bytes`, `tensors`), `resources` (sidecar files present),
`loadable`, `hint`, and `warnings`. Detection, inspection and
`architecture_of()` (used by the CLI guard for explicit GPU-layer flags on
`qwen4exp`, `mimo2` and `muse-glimmer`) are header-only.

- **GGUF**: format `"gguf"`, container `"gguf"` with a single shard entry for a single file, or
  container `"gguf-sharded"` with one shard entry per file for a split GGUF shard set (totals are
  merged across all shards; `loadable`/`hint` follow the architecture and tokenizer checks).
- **SafeTensors / PyTorch `.bin` / HF directories**: format `"hf-dir"` for directories or
  `"safetensors"`/`"torch_bin"` for single files; container `"safetensors"`
  (`"safetensors-sharded"`), `"torch_bin"` (`"torch_bin-sharded"`). Tensor counts/dtypes come from
  the container headers (including U8/BOOL/F8 for auxiliary components); `loadable` reflects full
  HF synthesis validation (config, tokenizer, tensor mapping, dtype, pre-quantization, materialize
  budget). PyTorch inspection is metadata-only: ZIP headers + `data.pkl`, no storage decompression
  or gathers; required decompression/gather bytes are reported through metadata-only warnings, and
  if they plus planned gathers exceed the RAM-aware default budget the report is `loadable: false`
  with the raise-budget/convert hint. Container warnings are included exactly once. `resources`
  lists present sidecar files.
- **Legacy v3 (`.ninfer`)**: format/container `"legacy_v3"`; architecture `"qwen4exp"` only when
  both text markers match (`architectures[0] == Qwen4ExpForCausalLM` and
  `model_type == qwen4_exp_text`), otherwise the text `model_type` (or the auxiliary component's
  architecture class for component-only containers). `tensor_count`/`total_params`/
  `total_tensor_bytes`/`dtypes` count the container's tensor objects (resources excluded);
  `resources` lists referenced resource object ids; `shards` has one entry for the container
  file. For Qwen4 the full adapter plan is validated without materializing weights: the report
  is loadable when the plan succeeds and `materialize_bytes` fits the RAM-aware default budget
  (the adapter warning reports the **consumed** container binding count, the **ignored**
  vision/proposal binding count, the output GGUF tensor count (e.g. `consumed 32491 container
  bindings (443 vision/proposal bindings ignored) -> 912 GGUF tensors`) and exact materialization
  bytes; over budget yields the raise-budget/convert hint). `warnings` also summarize components,
  object/binding counts, header/JSON/payload alignment, digest hex labeled `(recorded, not
  verified)`, `files` status, ignored vision/proposal bindings, tokenizer padding, and the
  deterministic name/config-matched sibling Engram container note.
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

### `mimo2` GGUF backend

`mimo2` (hybrid sliding-window/full-attention MoE) is supported natively from GGUF only; there is
no Hugging Face SafeTensors/PyTorch `.bin` synthesis or `loki convert` mapping for this
architecture yet (`loki convert` keeps rejecting GGUF inputs with its "already a GGUF file" hint).
The loader validates 32 required metadata keys (22 `mimo2.*` keys, 8 tokenizer keys +
`general.architecture`/`general.type`; optional `general.name`/`file_type`/
`quantization_version` and optional `add_bos_token`/`add_eos_token` default false) covering 51
blocks = 48 text layers + 3 validated, non-executed NextN/MTP blocks; 9 full-attention blocks
with 4 KV heads and 39 main sliding-window blocks with 8 KV heads + sinks; hidden 4096, vocab
152,576, 64 query heads, 192/128 QK/V head dims, partial RoPE on 64 dims, theta 1e7/1e4, sliding
window 128, value scale 0.707, 256 experts top-8 with sigmoid gating + selection bias, expert
width 2,048, dense FF 16,384, gating func 2. The GGUF header is authoritative where older
published configs diverge (RMS epsilon 1e-6 vs 1e-5; full RoPE theta 1e7 vs 5e6). Tokenizer
metadata (GPT-2 BPE, `qwen2` pre-tokenizer, 152,576 tokens, 151,387 merges, eos 151,645, pad
151,643, add_bos/eos false, special token strings, non-empty chat template) and the derived
508-tensor inventory with checked byte ranges are validated; unknown `mimo2.*` keys (the reference
header carries exactly the 22 keys, no vision keys) are rejected and `caliper.*`/sampling/split
metadata is ignored. `GgufFile::open_header_only` plus `Mimo2Config::validate_tensor_directory`
allow the env-gated header-only real test to verify the 22 keys/values, the 508-tensor directory
(dtype histogram Q8_0 119 / F32 248 / Q3_K 94 / Q4_K 45 / Q5_K 2), tokenizer/chat goldens and
option rejection against the final file or a header-complete `.incomplete` download. Verified on
the completed 151,608,437,152-byte checkpoint: header metadata/inventory/tokenizer goldens pass,
`Engine::load` validates full payload ranges, `loki inspect` reports `loadable: true` (508
tensors), `loki info --device cpu` reports `cpu (mimo2)` / `kv_type: f32`, and greedy France
returns `Paris` on both the unchanged CPU runner and the 48-layer GPU/hybrid backend. Matrix
tensors accept any supported block-aligned storage type (reference file: Q8_0
embeddings/head/attention/dense, Q3_K gate/up experts, Q4_K/Q5_K down experts, F32
norms/sinks/router). Fused `attn_qkv` rows are contiguous `[Q | K | V]`.
Both runners report `kv_type = "f32"` (`Mimo2Runner::kv_type()` returns the internal
`KvCacheType::F32` variant, not accepted by `--kv-type`; dense/GPU paths reject it) with 9 full
caches + 39 fixed 129-row sliding rings per slot and add `ModelInfo.mimo2` summary fields; GPU
and prefix-hybrid runs also populate `ModelInfo.mimo2_gpu` (including host expert cache
capacity/bytes and effective prefetch chunk size) and report `gpu (mimo2, ...)` /
`hybrid (mimo2, ...)` backend labels. CPU execution (`--device cpu` or `--gpu-layers 0`) rejects
GPU/hybrid layers, VRAM/expert-cache options, paged KV, prompt-cache/snapshots, int8 KV and
non-default GPU weight formats; CPU speculative decoding (prompt-lookup / draft GGUF) is
supported while GPU/hybrid falls back cleanly to standard decode. The GPU/hybrid backend
(`--device gpu|auto`, `--gpu-layers all|auto|N|0`, `--vram-budget-mib`,
`--moe-expert-cache-mib`, `--host-expert-cache-mib`, `--mimo2-prefill-chunk`, `--moe-expert-format auto|raw`,
`--moe-fast-path auto|off`) uploads
raw Q8_0/F32 non-expert weights to VRAM, keeps the f32 KV on the GPU per slot, runs dense/QKV/
attention/RoPE/dense-FFN and routed raw Q3_K/Q4_K/Q5_K expert kernels in WGSL, batches prompt
prefill in chunks (specific WGSL dense/attention/router/batch-combine kernels; raw expert
kernels over contiguous 16-slot active waves; GPU top-k router selection; SWA chunk temp KV rows
committed to rings after attention), streams experts from an explicit host-RAM LRU cache (default
min(32 GiB, physical RAM / 8), fallible heap, threaded read-ahead) with parallel mmap staging
fallback through a sharded VRAM LRU cache; only the `mimo2` backend accepts the host-cache and
`--mimo2-prefill-chunk` options (other architectures reject them explicitly). CPU speculative
decoding (prompt-lookup / draft GGUF) is supported with per-token rewind replay included in the
cost gate; GPU/hybrid falls back cleanly to standard decode. NextN/MTP execution,
paged KV, snapshots, int8 KV, packed expert formats and vision/audio
remain deferred and rejected. See `docs/MIMO2_CPU.md`, `docs/MIMO2_GPU.md` and
`docs/SPECULATION.md`. The embedded chat
template is rendered with minijinja using a Python-compatible `tojson`
filter registered for all templates (defaults follow Python `json.dumps` `ensure_ascii=true`
for non-MiniMax templates; MiniMax-M3 templates default bare `tojson` to `ensure_ascii=false`
with explicit kwargs winning for both,
literal `<>&'`, no HTML escaping, Python separators; insertion order, literal UTF-8 for
`ensure_ascii=false`; `indent` accepts none/bools-as-int/widths). Details, golden fixtures and
deferred work are in `docs/MIMO2_CPU.md` and `docs/MIMO2_GPU.md`.

## Limits and caveats

- Materializing non-adjacent MoE experts, fused `gate_up_proj` tensors, non-contiguous PyTorch
  views or deflated PyTorch storage can exceed RAM for large checkpoints; the budget error points
  at raising `--max-materialize-mib` or running `loki convert <src> -o model.gguf` (which applies
  the same materialization budget to container decode/gathers and streams planned tensors).
  The default direct-load budget is RAM-aware: `min(16 GiB, 25% of physical RAM)` with a 512 MiB
  floor (about 3 GiB on a 12 GiB workstation, preventing the old fixed 16 GiB default from
  OOMing a 12 GiB machine); explicit `--max-materialize-mib` overrides it. `loki inspect` uses
  the same RAM-aware default when deciding `loadable`. Muse-Glimmer HF direct loading charges
  its Q/K row-interleave materialization (~3.0 GiB for a BF16 52-layer checkpoint) against this
  budget, while `loki convert` streams it without charging row/transform memory.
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
  their tensors are never loaded or converted by this build. Legacy v3 containers are parsed
  header-only (JSON metadata ≤64 MiB, ≤1M objects, ≤5M bindings, ≤4096 parts per binding, shape
  rank 1–4); only `text` components for the canonical Qwen4-35B-A3B layout load or convert, and
  only self-contained single-payload containers (`files` with one inline entry) are loadable.
  Direct loading a real Qwen4 `.ninfer` materializes 14,611,213,824 bytes (13.61 GiB), so the
  RAM-aware default (about 3 GiB on 12 GiB RAM) rejects it unless `--max-materialize-mib` is
  raised explicitly; `loki convert` streams the same transforms without materializing whole
  tensors and is the 12 GiB-safe path. Other legacy v3 architectures remain inspect-only until an architecture adapter is
  added.
- Vision towers in Hugging Face synthesis, shared-expert MoE, sliding-window attention, non-SiLU
  activations, and pre-quantized GPTQ/AWQ/FP8/bitsandbytes checkpoints are not
  supported by the generic Hugging Face synthesis path (dedicated GGUF architectures such as
  `qwen4exp` and `mimo2` have their own validated loaders; `muse-glimmer` HF text checkpoints
  have a dedicated synthesis path with `llama4` tokenizer handling and vision tensors skipped;
  `mimo2` remains GGUF-only, and `glm5-next`/`minimaxm31_sakura`/`qwen4exp` HF configs are
  inspect-only with clear hints; `clip` `mmproj` GGUFs are parsed/validated and the `minimax_m3`
  tower executes via `--mmproj`). Legacy non-zip PyTorch checkpoints (torch<1.6), big-endian `.bin` archives,
  encrypted zips and TorchScript archives are rejected.

## Dependencies and licenses

- `flate2 = { version = "1.1", default-features = false, features = ["rust_backend"] }` (new in
  Phase B; pure-Rust raw deflate and CRC32): MIT OR Apache-2.0. Transitive additions in
  `Cargo.lock`: `miniz_oxide` (MIT OR Zlib OR Apache-2.0; with `adler2` 0BSD/MIT/Apache-2.0 and
  `simd-adler32` MIT), `crc32fast` (MIT OR Apache-2.0). All are below the workspace MSRV 1.89
  (verified with the installed rustc 1.100.1 toolchain; no 1.89 toolchain is installed on this
  machine).
- `zune-jpeg = { version = "0.5", default-features = false, features = ["std"] }` (new for
  multimodal image input; pure-Rust JPEG decoder): MIT OR Apache-2.0 OR Zlib, with transitive
  `zune-core` (MIT OR Apache-2.0 OR Zlib). `loki-formats::vision` owns a pure-Rust PNG decoder
  (via the existing `flate2` zlib backend) and data-URL base64 decoding; no image-processing
  crate or Python/Pillow dependency is added. All additions stay below the workspace MSRV 1.89.
- `rayon` (MIT OR Apache-2.0) was already a workspace dependency and is now also used by
  `loki-formats`/`loki convert` for parallel row-batch encoding.
- ZIP header parsing, the pickle VM, legacy GGML and ONNX protobuf readers are implemented in
  `loki-formats` with no extra third-party crates.

## Remaining work (not in this commit)

- Legacy v3 architecture adapters beyond Qwen4-35B-A3B and the DeepSeek-V4.1-Flash main +
  Engram companion pair are inspect-only; vision towers and MTP/DSpark execution remain out of
  scope. Hugging Face SafeTensors/PyTorch conversion is implemented for `muse-glimmer` (text
  model); HF tensor synthesis for the other dedicated adapters (`mimo2` fused QKV/stacked expert
  3-D tensors over the fixed 51-block geometry, `glm5-next` split MoE/KDA/MLA/mHC, `minimaxm31_sakura`
  MSA/indexer/MoE, and `qwen4exp` PLE/hyper-connections/GDN/QSA) remains deferred: their HF
  configs are recognized by `loki inspect` with `loadable: false` and an adapter-specific hint,
  while their GGUF and legacy v3 container paths stay supported. DeepSeek-V4.1 `.ninfer` -> GGUF
  conversion is also deferred after feasibility review: the ~241 GiB two-container (main+DSpark
  plus Engram companion) model would need a new streaming writer that combines both containers'
  packed expert/Engram layouts into one canonical GGUF; the current mapper is a read-only
  zero-copy virtual view over two mmaps and already validates all 1039 tensors. `loki convert`
  rejects it with a two-container hint pointing at direct loading. Engine
  architecture adapters for remaining split/inspect-only GGUFs (other families) are still
  pending: their shard sets open and inspect (merged tensors/bytes/shards, `loadable: false`
  hint) and can be merged with `loki convert`, but cannot run until adapters exist.
  GLM-5.3-Flash and MiniMax-M3.1-Flash split shards are implemented on the
  `glm5-next` (CPU + wgpu hybrid GPU) / `minimaxm3` backends (see
  [docs/GLM5_NEXT_CPU.md](GLM5_NEXT_CPU.md), [docs/GLM5_GPU.md](GLM5_GPU.md) and
  [docs/MINIMAX_M3_CPU.md](MINIMAX_M3_CPU.md)); MiniMax vision `mmproj` (`minimax_m3`
  projector) is supported for image input on the CPU via `--mmproj`/`--image` and
  OpenAI/Anthropic image content ([docs/VISION.md](VISION.md)); Qwen4/GLM/Muse vision towers
  and video remain deferred/inspect-only. Legacy non-zip PyTorch checkpoints, big-endian archives, encrypted zips,
  TorchScript
  archives, GPTQ/AWQ/FP8/bitsandbytes checkpoints and HF MoE checkpoints whose gathers exceed the
  materialization budget are rejected with explicit hints (use `loki convert`).

## Testing

- `crates/loki-gguf`: virtual backing tests (zero-copy slices, owned payloads,
  multi-buffer ranges, quantized rows/matrix, validation errors, contiguous-path
  equivalence) and `GgufStreamBuilder` round-trips. Split GGUF tests (`tests/split.rs` +
  `split.rs` unit tests): 3-shard and header-only-shard-0 fixtures with f32/f16/Q8_0/Q4_0
  tensors, open from every shard and the directory matching single-file bytes/rows/f32/matrix,
  per-shard shard info and backing ranges, missing shard (all names listed), duplicate tensor,
  split.count/split.no/split.tensors.count mismatches, optional tensors count, truncated/empty
  shard, extra/conflicting shard sets, non-standard names, split.count=1 and single-file
  behavior unchanged, and split→single `quantize_gguf` stripping `split.*`. Also covers bare relative shard names opened from inside the shard directory, 1-of-1 single-file companions being ignored, split-named companion sets flagged as ambiguous, case-variant shard prefixes grouping into one set, and duplicate normalized `(prefix,total,index)` rejection.
- `crates/loki-formats/tests/split_gguf.rs`: split detection from parts/dir, inspect merged
  totals/dtypes/shards/loadable/hint (supported `glm5-next` and unsupported architectures),
  `open_model`/`architecture_of` parity, missing-shard errors, `convert_to_gguf` copy parity from
  part and directory (metadata without `split.*`, byte-identical output) plus `--quant q8_0`
  fallback/convert rules, single-GGUF rejection unchanged, and env-gated real-model inspect tests
  (`LOKI_GLM_SPLIT_PART1`/`LOKI_GLM_SPLIT_DIR`: 1,412 tensors, `glm5-next`, 4 shards,
  `loadable: true`; `LOKI_MINIMAX_SPLIT_DIR`/`LOKI_MINIMAX_SPLIT_PART1`: prefix/total derived
  from directory names, full shard-set inspect when complete, otherwise `SplitMissingShard`
  naming the derived part 1 without touching `.incomplete`; a synthetic complete/missing-part-1
  checker test covers both branches with a custom prefix).
- `crates/loki-formats/tests/muse_glimmer_hf.rs` (6 tests): tiny SafeTensors/PyTorch Muse-Glimmer
  text and multimodal-wrapper fixtures verify `loki inspect` (architecture/count/loadable),
  virtual GGUF metadata (general.type, all 14 `muse-glimmer.*` keys, sliding pattern, tokenizer
  `gpt2`/`llama4`/`eot`/template), exact 31-tensor inventory for 2 layers, semantical `+1`
  centered norms, synthesized 3.87/1.0 Q/K norms, per-head split-half -> interleaved Q/K row
  reorder, F32/BF16/F16 round-trips, single-file and deflated PyTorch `.bin` dirs, vision-tensor
  skipping, streaming copy and q8_0 conversion (F32 norms preserved as fallbacks), and explicit
  rejection of GPT-2/SentencePiece tokenizers, config mutations (tie, softcap, multiplier,
  qk scale, post-norm eps, activation, bias, RoPE scaling, layer types, layer theta,
  `quantization_config`, wrapper missing `text_config`, vision-only model), missing/shaped/
  extra/prequantized tensors, plus HF `inspect` recognition (`loadable: false` + hints) for
  `mimo2` (`mimo_v2_flash`), `glm5-next`, and `minimaxm31_sakura` configs.
- `crates/loki-engine/tests/muse_glimmer_hf.rs`: Engine::load of the tiny Muse-Glimmer HF dir
  directly, streaming `loki convert` copy GGUF load/info/greedy+logprob bit parity with the
  virtual load, q8_0 converted GGUF load (F32 norms kept), and MaterializationRequired budget
  enforcement (tight open budget and tight engine budget).
- `crates/loki-formats/tests/{safetensors,hf_mapping,inspect,torch_bin,convert}.rs` plus crate
  unit tests: (including a `muse-glimmer` GGUF inspect/loadable check) SafeTensors parser/corruptions/index/shard rules; PyTorch handcrafted ZIP+pickle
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
- `crates/loki-formats/tests/legacy_v3.rs` plus unit tests in `legacy_v3.rs` / `legacy_v3_map.rs`
  / `hf/tensors.rs`: synthetic legacy v3 container builder (header/JSON/4 KiB alignment, resource
  + fp32/bf16/q8_0 tensors, whole-object, single element-range part and contiguous multi-part
  bindings), header/corruption rejections (bad magic, truncated header, JSON length minimum /
  64 MiB cap / past EOF, non-UTF-8/malformed/wrong-shape JSON, missing alignment padding, zero or
  oversized shapes, layout/format mismatches, block misalignment, byte-size mismatch, zero-byte
  objects, overlaps, past-payload ranges, offset overflow, duplicate ids, unknown kinds/encodings,
  missing/dangling/non-tensor binding targets, empty/reversed/out-of-range/misaligned ranges,
  non-contiguous and multi-object parts, missing component resources, external/multi-file
  payloads), classification (unsupported text architecture → `UnsupportedArchitecture`,
  component-only table → `NotLoadable`, Qwen4 geometry mismatch, missing/mismatched Qwen4
  architecture/model_type predicate cases, external files), limits and JSON semantics
  (64/65 components, 4096/4097 contiguous parts, large accepted object/binding counts, duplicate
  binding key last-wins), deterministic sibling Engram detection (name prefilter, config match,
  ambiguity error for multiple valid matches, digest presence/equality, malformed `NFNGHOT1`
  negatives, text-config fallback, no-match note), env-only real-artifact inspect tests
  (Qwen4: 1,185 tensors, 1,191 objects, 32,934 bindings, 6 resources, 912 mapped GGUF tensors,
  consumed 32,491 / ignored 443 vision+proposal bindings, 14,611,213,824 materialized bytes,
  zero-copy PLE table and routed down experts, scalar EOS 248046, `MaterializationRequired` under
  a lowered budget, loadable; DeepSeek V4.1 main + Engram open/inspect, companion inspect
  validates table/hot profile and reports `engram table validated`) and permutation/transform unit tests (`attn_q`,
  `attn_qkv_gate` and `beta_alpha` row bijections, GDN channel map, `F32Op` evaluators, 912-tensor
  inventory), plus unit tests for the K-quant fallback (Q8_0 row 128 kept as Q8_0 under `q4_k_m`
  with accurate fallback entry and output parity; BF16 row 16 still falls back to F32) and exact
  preflight size estimation, and oversized optional `generation_config.json` warning/ignore in
  both HF-directory and in-memory resource tokenizer paths.
- `crates/loki-engine/tests/formats.rs`: synthetic GGUF vs equivalent SafeTensors/HF-dir parity
  across `llama`, `mistral`, `qwen2`, `qwen3` (BF16 + QK-norm), `qwen3moe` (F32 + interleaved
  budget test), `mixtral` (BF16), tied output, and sharded SafeTensors — greedy tokens, decoded
  content and chosen/top log-probabilities are bit-exact; plus PyTorch `.bin` HF-dir parity for
  `qwen2` (F32 biases) and `qwen3` (BF16 QK-norm) and interleaved `qwen3moe` (materialization
  budget + parity); controlled padded-vocab / multi-EOS stop test, renamed-directory slot-cache
  identity test, split GGUF shard/directory `Engine::load` parity (ModelInfo fields, greedy
  tokens/logprobs bits, missing-shard `EngineError::Gguf(SplitMissingShard)`), and an
  adapter-gated GPU virtual-GGUF parity test (skip line when no adapter). Slot-cache unit tests
  cover split-GGUF fingerprint stability across opening different shards and renaming the shard
  directory/prefix, plus sensitivity to total bytes, config and shard layout.
  `tests/qwen4exp.rs` additionally covers the Q8_0 PLE table rule and row decode (`config.rs`,
  `ngram.rs` unit tests), synthetic GPU parity for the fused/batched kernels (including 8-token
  batched prefill + sparse fallback bit-exact parity and GPU routing/indexer selection), and an
  env-gated (`LOKI_QWEN4EXP_NINFER`) real canonical Qwen4 legacy v3 container load:
  `ModelInfo.format == "legacy_v3"`, embedded tokenizer/chat template goldens, greedy France
  `Paris` + stop 248046 and the Eiffel prefix (compared with the Q5_0 GGUF run).
  `tests/glm5_next.rs`, `tests/glm5_next_ops.rs`, `tests/glm5_next_config.rs` and the env-gated
  `tests/glm5_next_real.rs` cover the `glm5-next` backend: tiny reference-model logits/greedy
  parity (including a 2-shard split copy), quantized 6-layer/4-MoE-layer GPU/hybrid parity
  (all seven storage types incl. Q6_K/Q8_0/F32 routed experts, VRAM cache eviction, host-RAM
  hits, concurrent wrapped-arena slots, error-scope rollback/retry, hybrid CPU-tail partial
  state allocation, prefetch-off, rewind, hybrid prefill), budget/capacity/error-rollback/
  planner structural-error tests, GPU option validation and auto-fallback tests, kernel units,
  operator goldens
  (mHC/KDA/MLA absorption/indexer/MoE/clamp), metadata and 1,412-tensor inventory validation
  (real-shaped metadata), 15 Python-Jinja chat-template goldens, `ThinkParser` initial
  reasoning, state size formulas, real split-checkpoint inspect (`LOKI_GLM5_MODEL`), real
  tokenizer ids and template goldens, deferred-option rejection, independent real-weight parity
  pinned in `tests/fixtures/glm5_next/real_weight_parity.json` (`glm5_real_weight_parity` unit
  test), the strengthened gated real forward smoke (`LOKI_GLM5_RUN_SMOKE=1`, asserts verified
  greedy token ids/top-k; raw `Hi` yields `[gMASK]` while chat prompts generate
  `The user is asking`) and the env-gated real GPU parity/speed test (GPU vs CPU raw `Hi`
  token/top-3/logprob and R1 chat prefix, layout assertions).
  `tests/minimaxm3.rs` and 19 MiniMax unit tests cover the `minimaxm31_sakura` CPU backend
  (split GGUF 1,188-tensor validation, MSA sparse indexed attention, MoE/expert cache, tokenizer
  NFC/pre-tokenizer, MiniMax chat/thinking/XML tool-call handling, env-gated real checkpoint
  inspect/short run); details in [docs/MINIMAX_M3_CPU.md](MINIMAX_M3_CPU.md).
- `crates/loki-cli/tests/formats_cli.rs`: `loki inspect` (JSON/human, GGUF/SafeTensors/PyTorch
  `.bin`/HF dirs/legacy GGML/ONNX/TFLite metadata), `loki info`, `loki tokenize`, `loki run` on
  SafeTensors and PyTorch `.bin` directories with stdout parity against the equivalent GGUF,
  `loki convert` copy/f16/q8_0 with progress/fallback logs, converted-GGUF run parity, overwrite
  refusal/`--force`, no leftover `*.partial` temp files, invalid quant/`--to`/GGUF-input errors,
  `--max-materialize-mib` budget enforcement for deflated PyTorch convert (budget 0 rejected with
  no output; sufficient budget converts; failed `--force` preserves the existing target), and
  `--max-materialize-mib` (zero-copy dense model plus an interleaved Qwen3-MoE fixture proving the
  MiB budget is applied once, rejects under-budget loads, and rejects overflowing values). Split
  GGUF CLI test: `inspect` JSON/human from parts and directory (container `gguf-sharded`, 3
  shards, merged counts/bytes/dtypes), `info`, `tokenize`, `run` stdout parity against the
  single-file GGUF, `convert` from directory and from a mid-chain shard (copy and `--quant q8_0`)
  with run parity, and missing-shard errors naming the absent file for inspect/convert.

## Row order of Q/K projections

GGUF files of `llama`, `mistral`, `mixtral` and `muse-glimmer` store the rows of `attn_q` and
`attn_k` so that adjacent values form a rotation pair; the Hugging Face checkpoints of the same
models pair value `i` with value `i + head_dim / 2`. Loki reads both:

- A GGUF file is taken in its canonical order.
- A directly loaded checkpoint stays zero-copy; the virtual GGUF view carries
  `<arch>.source_rotary_split_half = true` and the engine accounts for it.
- `loki convert` writes the canonical order and does not write that key.

GGUF files of `llama`, `mistral` and `mixtral` models that were written by `loki convert` before
this rule have the checkpoint order without the key. They have to be converted again.
