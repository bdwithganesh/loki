# Feature & implementation status

> This log was written before December 2026, when Loki was divided into two programs. What it says about
> GLM-5.3-Flash, MiMo-V2.6-Flash, MiniMax-M3.1-Flash and DeepSeek-V4.1-Flash now belongs to
> [loki-big-moe](https://github.com/bdwithganesh/loki-big-moe), and the pages about these models that it names are there.

Loki is an original **pure-Rust** LLM inference engine and serving stack: native **GGUF loading**,
CPU inference (runtime-dispatched SIMD), GPU inference via wgpu/WGSL, MoE support, paged KV, and a
compatible HTTP serving surface. This document records what is implemented and what remains
unsupported so the project can be judged honestly.

## Summary

| Area | Status |
|---|---|
| Native file format | Loki reads **GGUF v1–v3** natively with mmap (unchanged code path), loads Hugging Face **SafeTensors** and **PyTorch `.bin`** checkpoints (single files, indexed shards or directories) directly for `llama`/`mistral`/`qwen2`/`qwen3`/`qwen3moe`/`mixtral` via a read-only virtual GGUF view (`loki-formats`), loads canonical Qwen4-35B-A3B **legacy v3 containers** (`.ninfer`) directly into `qwen4exp`, and converts them to canonical GGUF with streaming `loki convert`. Native GGUF also loads `qwen4exp` (CPU and wgpu hybrid GPU backends), `glm5-next` (CPU and wgpu hybrid GPU/prefix-hybrid backends) and `minimaxm31_sakura`
architectures directly plus `mimo2` on CPU or GPU/hybrid (strict metadata/tensor validation;
`mimo2` is GGUF-only). Dense weights and zero-copy legacy tensors are mmap slices; MoE expert stacking / fused `gate_up_proj` splits / non-contiguous PyTorch views / legacy v3 packed, reordered and cast tensors materialize within `--max-materialize-mib` (RAM-aware default min(16 GiB, RAM/4), 1 GiB low-memory; `loki convert` applies the same budget to deflated storage/non-contiguous gathers while streaming planned tensors and legacy transforms). `loki inspect` reports GGUF, SafeTensors, PyTorch `.bin`, legacy v3 `.ninfer` (all architectures; unsupported ones inspect-only) and HF directories, plus inspect-only legacy GGML (`ggml`/`ggmf`/`ggjt`/`ggla`) and ONNX summaries and file-size-only metadata for `.tflite`/`.pb`/HDF5/`.npz`/`.msgpack`. Split GGUF shard sets (`<prefix>-NNNNN-of-MMMMM.gguf`) open zero-copy from any shard or shard directory, inspect merged totals + shard list and merge into one canonical GGUF with `loki convert`; GLM-5.3-Flash split shards run on the `glm5-next` CPU and wgpu hybrid GPU backends and MiniMax-M3.1-Flash split shards load through `minimaxm31_sakura` - see `docs/MODEL_FORMATS.md`. |
| Execution device | Upstream: custom CUDA/C++ engine with sm75–sm120a kernels and multi-GPU. Loki: **CPU** (Rayon + runtime-dispatched AVX-512/AVX2+FMA kernels with scalar fallback) and a **pure-Rust GPU backend via wgpu/WGSL** (Vulkan/DX12/Metal) for dense `llama`/`mistral`/`qwen2`/`qwen3` models and MoE `qwen3moe`/`mixtral` (Phase 1 + Phase 2A raw GGML experts) via host-orchestrated routing + a sharded GPU expert cache (`--moe-expert-cache-mib`, `--moe-expert-format`). Device selection: `--device auto|cpu|gpu` / `LOKI_DEVICE` / `LOKI_GPU_ADAPTER`, and `loki devices` lists adapters. MoE + paged KV (`--kv-page-dir`) is rejected in Phase 1; shared experts and real target MoE architectures remain unsupported. |
| Multi-tier offload (GPU/CPU/RAM/disk) | **Partially ported.** CPU mode uses mmap so weights are demand-paged between disk and RAM and shared across CPU slots; GPU mode shares one f16/f32/Q8_0 weight copy per process across slots with per-slot packed f16 or int8 KV; `--gpu-layers N` keeps the last N layers + output head on the GPU and runs the first layers on the CPU via a hybrid runner (separate CPU/GPU KV in lockstep, same KV format); `--gpu-layers auto` + `--vram-budget-mib N` plans the most GPU layers fitting an explicit VRAM budget (default 12288 MiB, 10% headroom; wgpu has no VRAM query) and can choose full GPU, hybrid, or CPU; `--device auto` falls back to CPU when GPU init fails. **GPU MoE expert cache (Phase 1 + Phase 2A raw experts):** `qwen3moe`/`mixtral` GPU execution with host routing, an LRU `ExpertCache` in a sharded GPU pool, per-wave pinning, and misses packed from the GGUF mmap into `f16`/`f32`/`q8_0` slots (`--moe-expert-cache-mib` / `LOKI_MOE_EXPERT_CACHE_MIB`; `/props` `moe_cache`); bit-exact cache invariance, chunked prefill/verify, hybrid suffix, multi-slot (MD disabled), snapshots/prompt cache; Phase 2A adds raw GGML expert slots (`--moe-expert-format auto|raw|f16|f32|q8_0`; 28 raw types: Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0, low-bit Q2_K/Q3_K/MXFP4/IQ2_XXS/IQ2_XS/IQ2_S/IQ4_XS/IQ1_S/IQ1_M, batch-2 Q4_1/Q5_1/Q8_1/Q8_K/Q2_0/Q1_0/IQ4_NL/IQ3_XXS/IQ3_S, batch-3 TQ1_0/TQ2_0/NVFP4/PTQ1_0, gate/up same type + any supported down type, e.g. Q4_K_M or Q8_K/IQ4_NL) copied verbatim from the mmap with `moe_raw_*` WGSL host and device-routed kernels and raw-sized planner slots/stats; unsupported/mixed layouts fall back to packed, explicit raw errors, and raw kernels for remaining GGML types (legacy repacked layout variants + non-quant float/int) remain deferred (`docs/MOE_GPU.md`); **Unified full-stack offload (implemented for standard llama-family models):** `offload.rs` planner/policy/roofline (`--offload-mode auto|cpu|gpu|gpu+ram|cpu+gpu|gpu+disk|cpu+disk`, `ModelInfo.offload`, `/props.offload`), generic fallible byte-budgeted `HostCache`/`HostSlabPool` (`host_cache.rs`), block-aligned `RecordStore` + bounded 2–4-slot overlapped `PrefetchRing` (`disk_stream.rs`), and shared `ExpertTier` (`expert_tier.rs`) streaming exact raw routed-expert slices from the host RAM LRU (`--ram-budget-mib`/`--moe-host-cache-mib`) or an on-disk `loki-experts.lokipack` in `--moe-expert-dir` (first-use build, layout validation, prefetch overlap, cancellation, bit-exact single-token decode + grouped batch prefill/verify and hybrid CPU prefixes). Dense `gpu+disk` uses the existing paged-KV disk tier; GPU+disk MoE expert streaming and dense explicit host pinning remain deferred (`docs/LOW_MEMORY.md` (12 GB baseline: RAM-aware host cache/materialization/Engram defaults, `--low-memory`/`LOKI_LOW_MEMORY`, `ModelInfo.memory` plan, safe state guard, fallible allocations, per-model tables); `docs/OFFLOADING.md`); **Phase 2B-2 + 2C-1:** a layer-aligned complete cache runs device-routed fast path (single submit per token/chunk), and when the complete pool does not fit or cannot be layer-aligned, `--moe-fast-path auto` pins a deterministic prefix of GPU layers as eagerly preloaded static blocks (device-routed with no host sync/cache lock) while remaining layers stay host-routed; `/props.moe_perf` reports startup `preload_ns`/`preload_slots`/`preload_bytes` (2C-1; partial caches too small for one whole layer + one dynamic slot or `off` stay legacy; remaining GGML types are only legacy repacked layout variants and non-quant float/int; 2C-2 Scope A legacy host-routed multi-row batch kernels implemented (per-pair bit-exact on the tested RTX 4080 Vulkan adapter, `batch_*` counters; `docs/MOE_PHASE2C_DESIGN.md` §12); 2C-2b fast-path grouping, 2C-3 MoE MD batching and trace-driven hot-set/LFU remain deferred; `docs/MOE_PHASE2C_DESIGN.md`). **Paged KV disk tier (partially ported):** `--kv-page-dir`/`--kv-pool-mib`/`--kv-page-kib` (`LOKI_KV_PAGE_DIR`/`LOKI_KV_POOL_MIB`/`LOKI_KV_PAGE_KIB`) back GPU KV (f16/int8, full-GPU and hybrid GPU suffix) with a bounded GPU page pool, logical page table, host-authoritative LRU eviction/dirty write-back and a `loki-io` disk container; resident mode submits once per step when active layer-pages fit the pool, streamed per-layer mode otherwise; bit-exact greedy outputs, batched prefill/verify, snapshots and prompt-cache persistence are preserved; CPU KV paging is not implemented, `--device auto` does not fall back to CPU when paging is requested, MD/continuous batching is disabled in paged mode, and MoE + paging is rejected in Phase 1. **Not ported:** direct GGML-block GPU storage for dense weights (re-encoded at load time; MoE experts support raw GGML blocks), raw kernels for other GGML types, GPU+disk MoE expert streaming (the new host RAM/disk tier covers standard CPU/hybrid MoE), dense explicit host-RAM weight pinning. |
Inference engine | Working dense + top-k MoE transformer forward pass, f16 (default) or symmetric per-head int8 KV cache (`--kv-type int8`), GQA, RoPE (none/linear/yarn), RMSNorm, SwiGLU, QK-norm, q/k/v/o biases, tied embeddings. |
| Speculative decoding | **Partially ported (Loki-specific).** Greedy-only (`temperature <= 0` or `top_k == 1`) speculation with exact-equivalence verification: (1) model-agnostic **prompt-lookup n-gram** drafter (last 2–4 accepted tokens, most recent earlier match, up to K following tokens, K default 6 / `--draft-max 1..8`); (2) optional **draft GGUF model** on a single CPU runner with its own KV cache and prompt-prefix reuse, strict tokenizer-vocabulary equality check (size, model kind, pre-tokenizer, per-id token string/type, special tokens), draft KV kept in sync with accepted/corrected tokens. Verification is one batched target pass returning logits for every candidate row: CPU (`Runner::verify_batch` with batched output norm/head and AVX2 dequant wideners in the row-reuse path), full GPU (batch kernels + batched vocabulary-head matvec into a batch logits region + one staging readback; f16/f32/q8_0), hybrid (batched CPU prefix + token-by-token GPU suffix). Cost-based adaptive gating (measured round time vs accepted × single-forward time; cooldown 48→96→128 non-speculative tokens, disabled after 4 consecutive unproductive rounds; spike tolerance for ≥75% acceptance). Non-greedy requests use the original decode loop byte-identically. Stats/metrics counters (`speculative_rounds`, `draft_tokens_offered`, `draft_tokens_accepted`). **Not ported:** MTP/NextN/DSpark/DFlash2 block execution (validated tensors stay inert; roadmap in `docs/SPECULATION.md`), tree/Medusa/EAGLE verification, GPU-resident draft models, draft-model batching, non-greedy speculation. Dedicated adapter CPU runners (`qwen4exp`, `mimo2`, `muse-glimmer`, `deepseek_v41`, `glm5-next`, `minimaxm31_sakura`) implement exact `verify_batch` and support prompt-lookup/draft modes (dedicated GPU/hybrid runners accept the options and fall back cleanly to standard decode); `minimaxm31_sakura` uses one batched all-row verification forward with O(1) state rewind; rewind time is included in the cost gate. Default is `off` (opt-in via `--speculative auto|prompt|draft`). Automatically disabled for JSON-constrained requests (`response_format`), which run the masked non-speculative loop with zero speculative rounds. |
| Sampling | temperature, top-k, top-p, min-p, repetition/frequency/presence penalties, seeds, stop strings/token ids, `ignore_eos`. |
| Tokenizer | GPT-2 byte-level BPE and SentencePiece (`llama`), streaming UTF-8 decode. |
| Chat templates | minijinja rendering with `raise_exception` and `strftime_now`; ChatML fallback; `enable_thinking` and tool definitions passed to templates. |
| HTTP server | OpenAI Chat/Completions, Anthropic Messages/Count Tokens, llama.cpp completion/tokenizer/props/slots/metrics, SSE, API key, readiness 503, request IDs. |
| CLI | `run`, `serve`, `download`, `models`, `devices`, `info`, `inspect`, `tokenize`, `chat`, `bench`, `quantize`, `convert`. Model arguments accept GGUF files, SafeTensors files, PyTorch `.bin` files, canonical Qwen4 legacy v3 `.ninfer` containers or Hugging Face model directories (plus catalog ids/names for GGUF catalog entries). `inspect` also covers inspect-only legacy v3 architectures, legacy GGML and ONNX; `convert` streams SafeTensors/PyTorch `.bin`/HF directories and canonical Qwen4 `.ninfer` containers to GGUF (`copy` or casts/quant types/recipes). |
| Catalog/downloads | Curated small GGUF catalog + resumable Hugging Face downloader (rustls + ring). |

The test suite (`cargo test --workspace`) covers GGUF parsing/bounds, quant kernels, tokenizer
round-trips, chat/thinking/stop parsing, sampling, the downloader, and multi-format
detection/SafeTensors/PyTorch `.bin`/HF synthesis, streaming conversion, and legacy GGML/ONNX
inspection. Real-model checks are described in [Verification](#verification).

## Multi-format loading (Phase A: M0 + M1 + M2)

Implemented on top of the unchanged GGUF path:

- **M0 — virtual GGUF backing (`loki-gguf`).** `GgufFile` storage is either the existing
  contiguous file (`Backing::open`/`from_vec`) or a virtual view of caller-owned backing buffers
  with per-tensor `(buffer, offset, len)` segments (`GgufFile::from_virtual`,
  `VirtualTensorSpec`, `VirtualTensorData::{Range, Owned}`, `is_virtual()`). All existing
  accessors (`tensor_bytes`, `tensor_f32`, `tensor_row_f32`, `matrix`, metadata getters) work
  unchanged; virtual views report `version() == 3`, `alignment() == 1`, `data_offset() == 0` and
  `file_len()` equal to the backing bytes. New errors: `DuplicateTensor`,
  `VirtualSizeMismatch`, `BackingRange` and `MissingArchitecture` (small addition; missing
  `general.architecture` is rejected up front). `GgufStreamBuilder` (`loki-gguf/src/stream.rs`)
  streams GGUF v3 headers/tensors with deterministic alignment padding for `loki convert`.
  GGUF `open`/parse validation, duplicate-name tolerance and error variants are byte-identical.
- **M1 — `loki-formats` crate + SafeTensors + `loki inspect`.** `detect_format` recognizes
  GGUF, SafeTensors files/directories, and all other detected formats (PyTorch `.bin`/zip,
  legacy-v3 container magic, old GGML, ONNX, unknown). The SafeTensors reader validates header bounds
  (≤ 100 MiB), strict JSON (duplicate tensor names detected), 64-bit offsets, shape/dtype byte
  math, exact data-section tiling (no gaps/overlaps/trailing bytes), dtype table, and indexes
  (`model.safetensors.index.json`: relative shard paths confined to the model directory, each
  shard opened once and containing exactly its mapped tensors, `metadata.total_size` checked).
  `inspect`/`inspect_model` returns a JSON-serializable `ModelReport` (format, container,
  architecture, name, tensor/param counts, dtype histogram, shards, resources, loadable, hint,
  warnings) without loading weights. `loki inspect <path> [--json]` is wired in the CLI.
  Reader-level dtypes include U8/F8_E4M3/F8_E5M2/BOOL so auxiliary components inspect cleanly;
  GGUF mapping accepts F64/F32/F16/BF16/I64/I32/I16/I8 and rejects the rest (`UnsupportedDType`),
  and GPTQ/AWQ/bitsandbytes/FP8-style tensor suffixes reject as `PreQuantized`.
- **M2 — Hugging Face synthesis + direct load.** `hf/config.rs` maps `config.json` for
  `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral` to the exact GGUF metadata keys
  read by `ModelConfig::from_gguf`, maps `rope_scaling` `linear`/`yarn`, and rejects unsupported
  features with specific errors (sliding window, other RoPE scaling types, `mscale_all_dim`,
  non-SiLU activations, MLP bias, shared experts, non-uniform MoE step/`mlp_only_layers`,
  mismatched `model_type`/`architectures`, DSpark/Qwen4 Hugging Face components).
A non-null `sliding_window` is treated as inert when `use_sliding_window: false` is explicitly set
(Qwen2.5-style configs); active sliding-window configs are rejected.
  `hf/tensors.rs` maps HF names/dims to GGUF tensors (prefix variants `model.`/bare/wrapped
  `language_model.`, attention biases/norms, dense MLP, Qwen3MoE per-expert + stacked 3-D +
  fused `gate_up_proj` split, Mixtral `w1`/`w3`/`w2`), verifies every shape against config
  geometry, coalesces adjacent expert ranges zero-copy, and enforces the materialization budget
  (`MaterializationRequired { needed, budget }`, `--max-materialize-mib` /
  `LOKI_MAX_MATERIALIZE_MIB`, RAM-aware default min(16 GiB, RAM/4), 1 GiB low-memory cap; explicit 16384 MiB allowed). `hf/tokenizer.rs` synthesizes
  `tokenizer.ggml.*` from `tokenizer.json` byte-level BPE (allowlisted pre-tokenizer regex
  classification: `gpt2`, `qwen2`, `llama-bpe`, `qwen4`; dense id validation; merges;
  added tokens; chat template) or from SentencePiece `tokenizer.model` BPE (hand-written bounded
  protobuf reader), rejecting Unigram/WordPiece/WordLevel/unknown regex/pre-tokenizer forms;
  special ids/chat template come from `tokenizer_config.json`, `added_tokens.json`,
  `generation_config.json` and `chat_template.jinja`.
  `Engine::load` now opens models through `loki_formats::open_model_with` while mapping
  `FormatError::Gguf` back to `EngineError::Gguf` (existing GGUF error tests unchanged), uses the
  same `GgufFile` downstream (CPU/GPU/MoE/qwen4exp/tokenizer/chat/slot-cache), and `ModelInfo`
  gains `format` (`"gguf"`, `"safetensors"`, `"hf-dir"`) and `warnings`. `DraftModel::load` uses
  the same opener for draft GGUF/SafeTensors paths. `loki-serve` `/props` exposes `format` and
  `warnings`; `ServerConfig` gains `max_materialize_bytes`.
- **Deviations/additions to the blueprint:** added error variants `MissingArchitecture` (GGUF
  virtual validation), `InvalidConfig`/`InvalidTokenizer`/`MissingTokenizer`/`MissingTensor`
  (clear config/tokenizer diagnostics); `GgufStreamBuilder` is included in M0 as the blueprint
  lists; SafeTensors reader accepts unsupported-for-load dtypes for inspection and rejects them
  at mapping; `GgufFile::from_virtual` requires non-empty `general.architecture`.
- **Audit hardening (independent review of the Phase A commit):**
  - H1: CLI `--max-materialize-mib` is converted MiB→bytes exactly once by the checked parser
    (the runtime no longer multiplies again); overflow values are rejected instead of wrapping.
    `loki-cli` tests use an interleaved Qwen3-MoE fixture requiring ~1.125 MiB of expert
    stacking: `--max-materialize-mib 1` fails with `MaterializationRequired` (no output on
    `run`), `2` succeeds, `0` fails, and huge MiB values are rejected by the parser.
  - H2: Hugging Face vocabulary padding — when `tokenizer.vocab_size < config.vocab_size`
    (Qwen2.5-style), tokenizer synthesis pads `tokenizer.ggml.tokens` with `[PAD{id}]` and
    `tokenizer.ggml.token_type` with UNUSED (5) (SentencePiece `scores` with `0.0`) up to
    `vocab_size`, with a warning; a tokenizer larger than config still errors. Tests cover
    padded dense fixtures (load/inspect/encode, UNUSED ids never encoded) and SentencePiece
    score padding.
  - H3: fused Qwen3MoE `gate_up_proj` accepts raw `mlp.experts.down_proj` (no `.weight` suffix)
    as well as `down_proj.weight`, and rejects both being present (likewise duplicate
    `gate_up_proj`/`gate_up_proj.weight`).
  - M1: YaRN synthesis follows HF `_compute_yarn_parameters`: explicit `attention_factor` wins;
    when absent and both `mscale`/`mscale_all_dim` are truthy the factor is
    `get_mscale(factor,mscale)/get_mscale(factor,mscale_all_dim)`; otherwise the paper default
    `1 + 0.1*ln(factor)` (factor 4 → 1.138629...) is emitted as `rope.scaling.attn_factor`.
    `rope_scaling.truncate=false` is rejected (engine always truncates the correction range).
  - M2: Qwen3MoE requires `norm_topk_prob: true` (missing/false rejected) because the engine
    always renormalizes selected top-k expert weights; Mixtral is unaffected.
  - M3: EOS ids are the deduplicated union of tokenizer_config EOS tokens, `config.json`
    `eos_token_id` (int/list) and `generation_config.json` `eos_token_id` (int/list), emitted as
    a scalar or array in `tokenizer.ggml.eos_token_id`; engine generation already stops on all
    tokenizer EOS ids. Tests stop on each of the three sources.
  - L1: `GgufStreamBuilder` becomes permanently failed/poisoned after any error (validation,
    partial header write, chunk iterator error, size mismatch, failed `finish`); retries and
    `finish` return errors and emit no extra bytes.
  - L2: `tokenizer.json` capped at 64 MiB, `tokenizer.model` at 256 MiB, sidecar JSON at 16 MiB
    (checked before and during bounded reads), merges capped at 1,000,000, and token/vocabulary/
    added-token counts bounded; oversized fixtures reject with `Limits`.
  - L3: materialization/inspection hints refer to raising `--max-materialize-mib` and the
    planned (not yet available) `loki convert` command rather than suggesting it can be run.
  - L4: explicit `.gguf` paths bypass format detection in `open_model_with`/`inspect` so missing,
    unreadable and malformed GGUF files keep their existing `GgufError` variants (missing
    `.gguf` → `EngineError::Gguf(Io)`); non-GGUF missing paths still report format-layer I/O.
  - L5: virtual GGUF fingerprints exclude `cfg.name` and the `general.name` metadata entry, so
    renaming a self-contained Hugging Face directory keeps the same fingerprint and slot-cache
    snapshot identity (display name still follows the directory basename); contiguous GGUF
    fingerprints are unchanged. Unit test covers virtual vs contiguous; an engine integration
    test renames an HF directory with autosave enabled and restores prompt cache tokens from the
    same snapshot file.
  - Docs: `README.md`/`docs/MODEL_FORMATS.md` state explicitly that real per-expert-interleaved
    Qwen3-MoE/Mixtral checkpoints do not coalesce zero-copy and materialize expert stacks within
    the budget (the RAM-aware default may reject large ones until conversion is available). An
    adapter-gated small dense virtual-GGUF GPU parity test was added (skips cleanly when no
    adapter is present).
- **Current verification:** `cargo test --workspace` = **686 passed, 0 failed, 2 ignored**
  (684 unit/integration + 2 `loki-io` doctests; 2 ignored helpers; RTX 4080 adapter present with
  zero skip lines); with `LOKI_GPU_ADAPTER=__no_such_adapter__` the same 686 pass and GPU tests
  skip cleanly. Test counts: `loki-gguf` 85 lib passed + 1 ignored microbenchmark (+1 stream
  poison test; +10 over the pre-formats baseline), `loki-formats` 30 (15 `hf_mapping`, 6
  `inspect`, 9 `safetensors`), `loki-engine` lib 390 passed + 1 ignored (+1 fingerprint unit
  test), `loki-engine/tests/formats.rs` 12 (incl. padded-vocab/multi-EOS, renamed-directory
  cache identity, adapter-gated GPU virtual parity), `loki-cli/tests/formats_cli.rs` 3 (incl.
  interleaved MoE materialization budget), existing crates unchanged. Deferred to later phases:
  PyTorch `.bin` (M3), legacy-v3 container + `qwen4exp` mapping (M4), `loki convert` + old
  GGML/ONNX inspect (M5).


## Multi-format loading (Phase B: M3 + M5)

Implemented on top of Phase A (Phase C — legacy-v3 container + canonical Qwen4 mapping — is next):

- **M3 — PyTorch `.bin` (`torch_zip.rs`, `pickle.rs`, `torch_bin.rs`).** Hand-written ZIP/ZIP64
  reader (EOCD scan, ZIP64 locator/EOCD/extra, strict central+local header validation, UTF-8 names
  with traversal/duplicate rejection, stored zero-copy mmap slices, raw deflate via
  `flate2::read::DeflateDecoder`, lazy payload CRC32 + declared-size checks on use, encryption/
  multi-disk/unsupported method rejection, ≤100k members, total uncompressed ≤ `min(128 GiB,
  4*file_len + 1 GiB)`, per-entry ratio guard `1000*compressed + 1 MiB`). ZIP structure/headers
  are validated on open (metadata-only inspect never reads storage payloads); referenced stored
  members are CRC32-checked once before zero-copy use and deflated members are CRC32/size-checked
  during their single streamed decompression. Prefix `<name>/` is discovered from
  `*/data.pkl`; `version` (1–3) is required, `byteorder` missing/little accepted and big-endian
  rejected, `code/` (TorchScript) members rejected, legacy non-zip files get a re-save message.
  The restricted pickle VM implements protocol 0–5 state-dict opcodes with an allowlist
  (`collections.OrderedDict`, `torch.Size`, `torch._utils._rebuild_tensor_v2/_v3`,
  `_rebuild_parameter`, `_rebuild_parameter_with_state`, `_codecs.encode` latin1 only,
  `torch.{Float,Half,BFloat16,Double,Long,Int,Short,Char,Byte,Bool}Storage`, torch dtype markers),
  rejecting arbitrary REDUCE/BUILD/NEWOBJ/OBJ/INST/EXT targets, `_rebuild_qtensor`, unknown globals
  and out-of-band buffers. Values live in an arena with stack/memo holding ids, so DUP/memo
  operations are O(1) with no deep-clone amplification; container mutations update the shared node
  in place (Python alias semantics) and hash/equality/extraction use visited/depth guards so shared
  or cyclic containers are safe; container structural depth is preserved across mutation/BUILD
  opcodes. Limits: 50M ops, stack 1024, memo 2M, strings/bytes 64 MiB each, cumulative string/bytes
  allocation 512 MiB, 8M arena values, 10M container items, structural depth 64, rank 8. Tensors
  map storage classes to F32/F16/BF16/F64/I64/I32/I16/I8/U8/BOOL;
  contiguous views become zero-copy ranges (tied storages alias), size-1 strides are allowed,
  scalar shapes are single elements, and non-contiguous views are gathered row-major into owned
  buffers capped at 256 MiB per tensor. Deflated storage decompression and gathers are charged
  cumulatively against the remaining `max_materialize_bytes` budget BEFORE each allocation across
  all shards (shared `MaterializeBudget` in `TorchBinModel::open_with_budget`), returning
  `MaterializationRequired` immediately with no partial extras. A metadata-only open
  (`open_metadata`, used by `inspect`) computes descriptors, synthetic buffer ids and required
  bytes without reading/decompressing storage payloads or gathering, adding metadata-only
  warnings; `inspect` reports `loadable:false` when required bytes exceed the RAM-aware default budget.
  Zero-sized shapes, negative strides/offsets, rank mismatches, out-of-storage ranges, missing or
  inconsistently referenced storage members and storage-size mismatches are rejected. Sharded
  `pytorch_model.bin.index.json` mirrors the SafeTensors index validation; HF directories prefer
  SafeTensors when both exist; standalone `.bin`/`.pt`/`.pth` read sibling config/tokenizer files.
  `TorchBinModel` implements the shared `HfWeights` trait (`weights.rs`), so HF config/tensor/
  tokenizer synthesis, `general.source_format = "torch_bin"`, virtual GGUF views, engine loading
  and conversion are shared with SafeTensors unchanged. `module.` DataParallel prefixes are
  stripped before HF name mapping.
- **M5 — `loki convert` (`convert.rs` + CLI `convert`).** Converts SafeTensors/PyTorch `.bin`
  files or HF directories using the same synthesis plan into a GGUF v3 written through
  `GgufStreamBuilder`. Planned tensor copies/casts/quants are streamed (no whole-tensor
  materialization); container materialization (PyTorch deflated storage + gathers) applies
  `ConvertOptions.max_materialize_bytes` (CLI global `--max-materialize-mib`, RAM-aware default min(16 GiB, RAM/4))
  before each allocation. `copy` preserves metadata/tensor order/dims/types and bytes exactly
  (gathered/split tensors stream source ranges); cast/quant targets dequantize and re-encode rows
  in parallel rayon batches sized so source and target batches are each ≤8 MiB (f32 scratch row
  ≤8 MiB per worker) using `dequantize_row` + `quant_convert::encode_f32`, supporting single live
  GGML types and recipes (`q4_k_m`, ...). Rows whose source/target/f32 scratch exceed 8 MiB are
  rejected before output creation with a clear error naming the tensor and byte counts; tensors
  whose `dims[0]` is not divisible by the target block size keep their block-aligned source
  quantization when the synthesized tensor is already quantized (e.g. the Q8_0 PLE table under
  `--quant q4_k_m`), and only unquantized sources fall back to F32; both cases are reported in
  `ConvertReport.fallback[]` (`requested`/`actual`/`reason`) and CLI logs, and a preflight line
  with the estimated output size and fallback estimates is printed before the output/temp file is
  created. Output is written to a unique sibling temp file
  `<output>.<pid>.<nanos>.<seq>.partial` (`create_new`), synced, and committed atomically:
  `--force` uses atomic rename/replace (`MoveFileExW(REPLACE_EXISTING)` / `rename(2)`) and never
  deletes the old target first; without `--force` an atomic no-replace hard link + unlink is used
  (concurrently created targets are preserved with `OutputExists`; filesystems without hard links
  return a clear error, no overwriting fallback). A guard removes the temp file on failure;
  same-path conversion and GGUF inputs are rejected. Unknown/unsupported `--quant` specs, `--to`
  other than `gguf`, ONNX/legacy-GGML inputs (`NotLoadable`) and unsupported legacy-v3
  architectures (`UnsupportedArchitecture`/`NotLoadable`; canonical Qwen4 `.ninfer` containers
  convert through the Phase C plan) fail clearly.
- **M5 — old GGML and ONNX inspect-only (`ggml_legacy.rs`, `onnx.rs`).** Legacy GGML parser for
  `ggml`/`ggmf`/`ggjt`/`ggla` (both historical little-endian byte order `lmgg`/`fmgg`/`tjgg`/`aglg`
  and the human-readable spelling; `.ggml` extension) reads version, 7×u32 hparams, ftype name,
  vocabulary (with/without scores), tensor directory with 32-byte alignment for GGJT/GGLA and
  bounded dims/products/payloads, and reports `ggml_legacy` summary + dtype histogram +
  `loadable: false` hint; `open_model` returns `NotLoadable`. ONNX reader is a bounded protobuf
  wire parser (ModelProto ir_version/producer/domain/opset/graph; GraphProto name/node count/
  initializers/inputs/outputs; TensorProto dims/data_type/name/raw_data/external-data presence;
  ValueInfoProto/TypeProto/TensorShapeProto dims) with wire-type, varint, length, count, rank and
  depth limits, including explicit caps for repeated fields (`opset_import` ≤1024, inputs/outputs
  ≤65,536 each, sparse initializers ≤1M). `STRING`, sub-byte (`INT4`/`UINT4`/`INT2`/`UINT2`/
  `FLOAT4E2M1`) and external-data initializers are flagged unknown-size (byte_len 0, excluded from
  total_tensor_bytes, warning count); fixed-width local dtypes use exact sizes. `open_model`
  returns `NotLoadable`. `.tflite`/`.pb`/HDF5/`.npz`/`.msgpack`/Paddle report kind + file size +
  `loadable: false`.
- **Deviations/additions to the blueprint:** `docs/MODEL_FORMATS.md` (Phase A's document) is kept
  instead of adding a second `docs/FORMATS.md`; format label for single PyTorch files is
  `"torch_bin"` (matching `ModelFormat::as_str`, blueprint `ModelInfo.format`) with containers
  `"torch_bin"`/`"torch_bin-sharded"`; non-contiguous PyTorch views and deflated storage are both
  materialized at open time and counted/budgeted through `extra_materialized_bytes` (instead of
  plan-time gather ranges); actual historical GGML files use reversed magic bytes, so both
  orientations are accepted; `ConvertQuant` accepts any live GGML single type or recipe (matching
  `loki quantize`), not only the five example names; `--to gguf` is accepted (default) and other
  values rejected; the progress line reports tensor i/N, types, bytes and GiB; `FormatError` adds
  `Zip`, `Pickle`, `Container` and `OutputExists`; `MaterializationRequired` hints now point to the
  real `loki convert <src> -o model.gguf` command; `ConvertOptions` gains
  `max_materialize_bytes`.
- **Audit hardening (independent review of `3f9d94a`):**
  - H1: budget is threaded into `TorchBinModel::open_with_budget` (and `convert` via
    `ConvertOptions.max_materialize_bytes` / global `--max-materialize-mib`), charged before each
    deflated-storage decompression and non-contiguous gather across shards, returning
    `MaterializationRequired` with no partial extras. `loki inspect` uses a metadata-only PyTorch
    view that never reads/decompresses/gathers storage payloads (ZIP payload validation moved from
    open to lazy per-referenced-member verification: stored CRC32 before zero-copy use, deflated
    CRC32/size during single decompression, data.pkl/version/byteorder on read with 256 MiB / 4 KiB
    caps). Tests cover budget 0 before decompression of a corrupt deflate payload, 64 strided views
    over a shared 1 MiB storage rejected at view 3 with a 2 MiB budget (metadata reports 64 MiB),
    metadata-only inspect of valid/corrupt deflated HF dirs, and convert budget for deflated and
    strided inputs.
  - H2: pickle VM rewritten to an arena of `Node`s with stack/memo holding `ValId`s: DUP/memo are
    O(1) with no deep clones; mutations update shared nodes in place (alias semantics); hash/equality/
    extraction use visited + depth guards (safe with cyclic containers; arena drops non-recursively);
    cumulative string/bytes allocation cap (512 MiB) and arena value cap (8M) added. Tests cover a
    1 MiB string + 20k DUP/BINPUT/POP + BINGET/POP loops, shared-list alias mutation, and a
    self-referential cycle.
  - M1: per-container structural depth is preserved on mutation (`max(existing, new_child+1)`) and
    BUILD; only new/wrapped containers increment depth. Test covers a flat OrderedDict with 70
    `SETITEMS` batches (6,600 keys) and 70 repeated `APPEND`s accepted while a 70-level TUPLE1 chain
    is rejected.
  - M2: convert writes a unique sibling temp (`<output>.<pid>.<nanos>.<seq>.partial`, `create_new`),
    commits `--force` with atomic rename/replace and without `--force` with atomic no-replace
    hard link + unlink (clear error if hard links unsupported); no pre-delete of the old output.
    Unit tests cover force replace, no-force preserving a concurrently created target
    (`OutputExists`), no-force free-name install, unique temp names, guard cleanup, and an
    integration test covers force failure preserving the existing output with no leftover temp.
  - M3: ONNX repeated-field caps (`opset_import` 1024, inputs/outputs 65,536 each, sparse
    initializers 1M); flood tests at cap+1 reject quickly. L1: `STRING`, sub-byte and external-data
    initializers report unknown size (byte_len 0, excluded from totals, warning count) with tests.
  - L2: cast/quant rows must fit source/target/f32-scratch ≤8 MiB (clear error before output
    creation; `copy` unaffected); batches sized by min(source,target) so both ≤8 MiB. Unit tests
    cover boundary and oversized source/target/scratch rows. L3: container warnings are included
    exactly once in load/inspect/convert reports; tests cover non-tensor pickle entries.
- **Verification (Phase B, final audit-fixed tree):** `cargo fmt --all -- --check` clean;
  `cargo check --workspace --all-targets` and `cargo check -p loki-engine --features fixtures
  --all-targets` zero warnings; `cargo test --workspace` = **723 passed, 0 failed, 2 ignored**
  (721 unit/integration + 2 `loki-io` doctests; RTX 4080 present with zero skip lines):
  `loki-formats` 61 (13 lib unit tests, 4 `convert`, 15 `hf_mapping`, 10 `inspect`, 9
  `safetensors`, 10 `torch_bin`), `loki-cli` 21 (14 lib + 7 `formats_cli`), `loki-engine` 410
  passed + 1 ignored (390 lib + 14 `formats` + 6 `qwen4exp`), `loki-gguf` 86 passed + 1 ignored
  (85 lib + 1 `simd_env`), `loki-tokenizer` 9, `loki-registry` 4, `loki-serve` 56, `loki-io` 74 +
  2 doctests; `LOKI_GPU_ADAPTER=__no_such_adapter__` run keeps the same passes with 100 skip
  lines; real DSpark SafeTensors inspect still reports 97 tensors/2,301,852,674 tensor
  bytes/`loadable:false`; release `loki-cli` and `loki-engine --features fixtures --examples`
  builds succeed; dense/paged RTX 4080 regression matches the baseline SHA-256 `0668393e...` and
  paged 16-token smoke is byte-identical to dense. Real PyTorch 2.13 `torch.save` `.bin` archives
  with transposed/sliced/tied views, `_metadata` BUILD state and `nn.Parameter` rebuilds were also
  validated manually from `%TEMP%` fixtures, including real-torch HF-dir metadata-only inspect and
  convert/run parity (synthetic committed tests use handcrafted ZIP/pickle builders only; no model
  weights committed).
- **Phase C (implemented below):** legacy-v3 `.ninfer` container reader/inspection/loading and
  canonical `qwen4exp` mapping (+ PLE Q8_0 acceptance).


## Multi-format loading (Phase C: M4 legacy v3 container + Qwen4exp mapping)

Implemented on top of Phases A + B:

- **Legacy v3 reader (`legacy_v3.rs`).** Header-only bounded parser: 32-byte header
  (`NINFER\0\x03`, `u64` JSON length, 16-byte digest recorded unverified), JSON metadata
  `2..=64 MiB` at offset 32 (serde_json last-wins on duplicate keys), payload aligned up to 4096 bytes. Typed serde structs ignore
  unknown fields; limits 1M objects, 5M bindings, 4096 parts per binding, 64 components,
  shape rank 1–4. Objects: `resource` (`raw_bytes_v1`) and `tensor` (`format` mapped over the
  full GGML block type table + `fp32/fp16/bf16/int8/int16/int32/int64/fp64`; layout must be
  `gguf_blocks_v1` for block types and `contiguous_le_v1` for element types; inner dim multiple
  of block size; `bytes == tensor_byte_len`; checked `offset + bytes <= payload_len`; sorted
  ranges must not overlap). Bindings are `{object}` or `{parts: [{object, range:
  [start_elem, end_elem]}]}` with ranges in **elements** of the logical row-major tensor
  (block-aligned, bounds-checked); multi-part bindings are accepted only when consecutive in
  one object (concatenated as one slice). `files` must be exactly one inline payload whose
  `payload_bytes` matches the file (external/multi-file → `UnsupportedLayout`; inspect still
  reports). Component resources must reference resource objects. `resolve()` returns a checked
  `Result` with a contiguous file slice plus derived torch-order shape (`[count / last_dim,
  last_dim]` or `[count]`), using checked offset/length arithmetic.
- **Classification (`legacy_v3_map.rs`).** From the `text` component config only, using one shared
  predicate (`architectures[0] == "Qwen4ExpForCausalLM"` **and**
  `model_type == "qwen4_exp_text"`): matching containers → `qwen4exp`; missing/mismatched markers
  or any other text architecture → `UnsupportedArchitecture` on load/convert with an inspect-only
  hint; no text component (component-only Engram/DSpark/vision tables) → `NotLoadable`. `inspect`
  reports all containers (components with architecture classes, tensor/resource counts,
  binding/part counts, `uses` count, metadata JSON length, payload start/digest with the
  `(recorded, not verified)` caveat, `files` status, dtype histogram, referenced resource object
  ids), computes the Qwen4 adapter plan without materializing weights (loadable when the plan
  validates and its materialized bytes fit the RAM-aware default budget; adapter warning reports
  consumed container bindings, ignored vision/proposal bindings, output GGUF tensor count and
  materialization), and reports a validated sibling component-only Engram container (or a
validation/ambiguity warning): candidates are prefiltered to names containing `engram`
(case-insensitive) or sharing the main `<prefix>-` name prefix, matched on
`layers`/`layer_rows`/`rows` (or text `engram_layer_ids`/`engram_num_embeddings`) and, when the
main declares one, the same `table_sha256`; all valid matches are collected and more than one is
an ambiguity error. `architecture_of()` returns `qwen4exp` for matching Qwen4 markers and
`deepseek_v41` for DeepSeek-V4.1 main containers.

- **Tokenizer from container resources.** `hf/tokenizer.rs` was split into a directory wrapper
  and `synthesize_tokenizer_from_resources(label, resources, ids)` over raw bytes. The Qwen4
  adapter reads `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` from the
  text component resources (aliases or `resource/text/<name>` ids), accepts the compatibility
  export's `model.ignore_merges=true` (legacy resources only) and standard `"Isolated"` split
  behavior (case-insensitive), pads the 248,077-token vocabulary to 248,320 with 243 `UNUSED`
  entries, inserts `tokenizer.ggml.clean_spaces=false`, and validates the exact Qwen4 tokenizer
  contract (gpt2/qwen4, 248,320 tokens/token types, 247,587 merges, eos 248046, bos/pad 248044,
  add_bos/add_eos false, `<|endoftext|>`/`<|im_start|>`/`<|im_end|>`/`<|image_pad|>` ids,
  non-empty chat template). The embedded `generation_config.json` is intentionally ignored
  (`eos_token_id` `[248046, 248044]` would make EOS an array; the scalar 248046 from
  `tokenizer_config.json` is the contract). For optional Hugging Face directory
  `generation_config.json`, an oversized file is ignored with a warning in both the directory
  wrapper and shared resource path (never hard-failing or silently skipping).
- **Qwen4 geometry and metadata.** `validate_qwen4_geometry` checks every text/ngram/mtp config
  field against the single implemented geometry (hidden 2048, vocab 248320, 40 layers, context
  1048576, 16/2 heads × 256, partial RoPE 64 dims + M-RoPE sections `[11,11,10]`, GDN 16×128 /
  32×128 / conv 4, HC 4/256, indexer 4×128 / ratio 4 / budget 2048, 256 experts top-8, FF 512,
  shared 512, PLE layer `[1]`, ngram 3/8, seed 1234, base 10,000,000, divisor 512, exact
  layer-type schedule, ngram rows 160,003,584 × 128 with exact multipliers/primes/offsets and
  `gguf_q8_0`/`gguf_q5_0`, MTP 256 experts/theta 1e7); mismatches fail with
  `UnsupportedFormat("unsupported legacy v3 qwen4 geometry '<field>'…")`. The 39 `qwen4exp.*`
  keys + `general.*` + tokenizer keys are synthesized directly (no `general.file_type`/
  quantization/imatrix keys are fabricated).
- **Tensor mapping + real-layout corrections.** The real container stores several tensors in a
  runtime layout that differs from the canonical GGUF checkpoint (the blueprint's
  conversion-metadata reading of a direct 1:1 import/cast was incomplete; every transform below
  was verified byte-for-byte against the canonical reference GGUF across all 41 blocks with an
  offline prototype before implementation, and the converted output was compared again after
  implementation — 909 of 911 byte-compared tensors are byte-identical, the PLE table is Q8_0
  vs Q5_0, and 2 of 30 `ssm_a` tensors differ by one f32 ULP in one element each due to
  reference `expf` rounding at `exp(3.1875)`):
  - HC/attention/indexer/PLE gain vectors are BF16 `w` in the container but `1 + w` in F32 in
    GGUF (all `*_hc/norm`, `output_hc_norm`, `attn_{q,k}_norm`, `indexer.{q,k}_norm`,
    `ple_norm_{key,query,conv}`, `nextn.{enorm,hnorm,hc_head_norm}`); `gdn/norm` is a plain
    BF16→F32 cast.
  - `gdn/a_log` holds raw log values with interleaved 16-element head halves; GGUF `ssm_a` is
    `-exp(x)` after de-interleaving. `gdn/dt_bias` uses the same interleave and is de-interleaved
    byte-wise. `gdn/{a,b}_projection` rows are reordered (16-row halves interleaved, alpha
    projection first in the container vs `[beta | alpha]` in GGUF).
  - GDN packed `qkv_gate`: query/key blocks keep order; the 32 value and 32 z heads (128-row
    blocks) are stored interleaved as two 16-head halves (`h0,h16,h1,h17,…`) and are
    de-interleaved into canonical order. QSA `attn_q`: the 16 query and 16 gate heads (256-row
    blocks) are stored even-heads-first then odd-heads; canonical order is restored.
  - GDN `convolution` is BF16 `[4, 8192]` tap-major with the packed value-channel order; GGUF
    `ssm_conv1d` is F32 in channel-major linear order (`channel * 4 + tap`) with value channels
    mapped to canonical head order.
  - MoE experts: `down` parts tile one `[524288, 512]` object zero-copy (`[512,2048,256]`);
    packed `gate|up` objects (`[262144,2048]`) are de-interleaved into two `[2048,512,256]`
    tensors by copying 256 chunks of 512 rows. Router/shared-score BF16 row slices are cast to
    F32; shared-expert gate/up are zero-copy row slices of one object.
  - HC `down` (256 rows) and `inject` (4 rows) are concatenated into `[8192,260]` Q8_0.
    `nextn.eh_proj` (`[4096,2048]` Q8_0) is built by row-interleaving 2176-byte rows of
    `mtp/fc_embedding` and `mtp/fc_hidden`.
  - `ngram/table` (`[160003584,128]` Q8_0) maps zero-copy to `per_layer_token_embd.weight`
    `[128,160003584]`; the engine's PLE type rule now accepts `Q5_0 | Q8_0` and `ngram.rs`
    decodes rows via `dequantize_row` (unit test proves exact row decode for 128-wide Q8_0 rows,
    136 B/row). `ple/convolution` (`[8192,4]` BF16) is byte-identical zero-copy.
  - 912-tensor self-check mirrors `Qwen4ExpConfig::expected_tensors` (names, dims, types, expert
    grouping, 30 GDN + 10 QSA + block 40, PLE tables) inside the adapter; unknown bindings (other
    than ignored `vision/*` and `proposal/*`) fail with `UnsupportedLayout` listing up to five
    names, missing bindings are named, and the engine re-validates on load.
  - Materialization: 14,611,213,824 bytes (**13.61 GiB**) for the real container (12.41 GiB
    gate/up de-interleave, 0.74 GiB `attn_qkv_gate`, 0.18 GiB `attn_q`, 0.17 GiB HC concats,
    `eh_proj`, casts and transforms); PLE table (21.76 GiB) and routed `down` experts (7.47 GiB)
    stay zero-copy. Budget default RAM-aware min(16 GiB, RAM/4); over-budget → `MaterializationRequired`.
- **Plan/data-model generalization.** `hf/tensors.rs`: `PlannedTensor.source_ty` (canonical `ty`
  vs raw source type, equal for HF plans), `PlannedData::F32Op(F32OpPlan)` with
  `F32Op::{Bf16AddOne, F32NegExpDeinterleave, GdnConv1d}` and `map_gdn_qkv_channel`;
  `synthesize.rs::materialize_tensors` shared by HF and legacy views handles ranges, copies,
  source-type casts and `F32Op` evaluation. `loki convert` streams the same plan: raw copy
  ranges/concatenations unchanged, cast/quant rows via the existing bounded batch path using
  `src_ty`/`src_byte_len` (source bytes from the plan ranges, fixing casts), and `F32Op`
  tensors per-tensor written as F32 or row-encoded to the target type (largest `F32Op` is the
  BF16 `[4,8192]` GDN convolution: 64 KiB input + 128 KiB F32 values + 128 KiB output bytes
  ≈ 0.4 MiB transient). `plan_output_tensors` keeps a block-incompatible row's source
  quantization when the synthesized tensor is already quantized and block-aligned in its source
  type (e.g. Q8_0 PLE table `[128,160003584]` under `--quant q4_k_m`, reported as `q4_K -> q8_0`
  with reason `…; kept source quantization q8_0`), keeping the F32 fallback only for unquantized
  sources; `estimate_gguf_size` mirrors the stream builder header/alignment and `convert_prepared`
  prints `convert: preflight:` size + per-fallback estimates before creating the output/temp file
  (debug builds assert the estimate equals the written file size).
- **Wiring.** `lib.rs` adds `legacy_v3`/`legacy_v3_map`, routes `open_model_with` LegacyV3 to
  `open_legacy_v3`, and makes `architecture_of` parse legacy v3 headers for `qwen4exp`.
  `inspect.rs` adds `inspect_legacy_v3`; `convert.rs` generalizes input preparation
  (`PreparedConversion` + `convert_prepared`); `detect.rs` notes updated (no directory wrapper
  for `.ninfer`; files are detected by magic or `.ninfer` extension). CLI help mentions
  `.ninfer`. No other engine code changed beyond the PLE type rule and docs/tests.
- **Deviations from the blueprint:** (1) the real container layout required the numeric/ordinal
  transforms above instead of plain slices/casts (blueprint estimate 12.7 GiB; actual 13.61 GiB
  with the reorders); (2) `FormatError` reuses `UnsupportedFormat`/`UnsupportedLayout`/
  `CorruptTensor`/`Container`/`Limits` rather than adding `UnsupportedFeature`; (3) tokenizer
  synthesis gained an in-memory resource API plus legacy-only `ignore_merges` acceptance and
  case-insensitive `"Isolated"`; (4) `inspect` companion Engram detection is a deterministic
  sorted name-prefilter + config-matched sibling note (no `--engram` flag); (5) `blk.4/8.ssm_a` differ by one ULP in one element from the
  reference GGUF (reference `expf` rounding) — all other 909 compared tensors, including the
  Q5_0/Q8_0 PLE difference, are byte-identical; (6) no `.ninfer` directory auto-detection.
- **Independent audit fixes (H1, M1, L1–L7):** H1 real-artifact tests in
  `tests/legacy_v3.rs` are env-only (`LOKI_QWEN4EXP_NINFER`, `LOKI_LEGACY_V3_TEXT`,
  `LOKI_LEGACY_V3_ENGRAM`) and skip with `<ENV> is not set`; no hardcoded paths or banned
  project-name references remain anywhere in the repository. M1: `loki convert` keeps the block-aligned source
  quantization for block-incompatible already-quantized rows (e.g. Q8_0 PLE `[128,160003584]`
  under `--quant q4_k_m` → `q4_K -> q8_0`, reason `...; kept source quantization q8_0`), falling
  back to F32 only for unquantized sources; `plan_output_tensors`/`estimate_gguf_size` compute
  the exact output size and `convert_prepared` prints `convert: preflight:` size and per-fallback
  estimates before creating the output/temp file (debug builds assert estimate == written size;
  CLI test checks it too). L1: shared `is_qwen4_text(architectures[0]=="Qwen4ExpForCausalLM" &&
  model_type=="qwen4_exp_text")` predicate used by `classify` and `validate_qwen4_geometry`;
  inspect labels and load errors agree for missing/mismatched markers. L2: inspect digest
  warning ends `(recorded, not verified)`. L3: oversized optional `generation_config.json` is
  ignored with one warning in both the HF-directory wrapper and shared in-memory tokenizer path
  (legacy Qwen4 intentionally passes `generation_config: None`; scalar EOS 248046 asserted on
  the real container). L4: checked arithmetic in `legacy_v3.rs::resolve` (returns `Result`;
  checked sub/mul/add), `synthesize.rs::tensor_numel` (checked product) and `Copy` range sum
  (`try_fold checked_add`). L5: `find_companion_engram` visits sorted `.ninfer` candidates
  prefiltered by `engram`-in-name or the main `<prefix>-` and matches
  `layers`/`layer_rows`/`rows` plus text-config fallback; later DeepSeek-V4.1 audit fixes changed
  selection to collect all valid matches (ambiguity error) and require matching `table_sha256`
  when declared (see the DeepSeek-V4.1 section). L6: inspect adapter warning
  reports consumed bindings, ignored vision/proposal bindings and output GGUF tensors separately
  (`consumed 32491 container bindings (443 vision/proposal bindings ignored) -> 912 GGUF
  tensors`). L7: docs updated (`REFERENCE.md` known limitation, `MODEL_FORMATS.md` F32Op size
  ≈0.4 MiB, "and" classification wording, inspect/digest/preflight/K-quant caveats, README
  convert wording); optional tests added for Qwen4 predicate, sibling Engram matching, limits
  (64/65 components, 4096/4097 parts, 1,000 objects + 10,000 bindings accepted), duplicate JSON
  key last-wins, `MaterializationRequired` with a lowered budget, and oversized
  `generation_config.json`.
- **Verification (Phase C, final tree):** `cargo fmt --all -- --check` clean; `cargo check
  --workspace --all-targets` and `cargo check -p loki-engine --features fixtures --all-targets`
  zero warnings; `cargo test --workspace` = **748 passed, 0 failed, 2 ignored** (746
  unit/integration + 2 `loki-io` doctests; RTX 4080 present with zero skip lines): `loki-formats`
  82 (22 lib unit tests incl. legacy-v3 convert streaming/F32 ops, K-quant source-preserving
  fallback + exact preflight, 4 `convert`, 16 `hf_mapping` incl. oversized optional
  generation_config warning, 10 `inspect`, 11 `legacy_v3` incl. predicate, sibling Engram,
  limits/duplicate-key and env-only real tests, 9 `safetensors`, 10 `torch_bin`), `loki-cli` 22
  (14 lib + 8 `formats_cli` incl. legacy-v3 inspect/info/convert CLI and preflight estimate ==
  output size), `loki-engine` 413 passed + 1 ignored (392 lib incl. PLE Q8_0 accept + Q8_0 row
  decode, 14 `formats`, 7 `qwen4exp` incl. env-gated `.ninfer` test), `loki-gguf` 86 passed + 1
  ignored, `loki-tokenizer` 9, `loki-registry` 4, `loki-serve` 56, `loki-io` 74 + 2 doctests;
  `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` keeps the same
  748 passes with **103** skip lines (95 GPU + 1 page-cache GPU + 4 `LOKI_QWEN4EXP_MODEL` + 2
  env-only legacy `LOKI_QWEN4EXP_NINFER` checks + 1 `LOKI_LEGACY_V3_TEXT`). Real artifacts:
  release `loki inspect` on the 47.4 GB Qwen4 container 1.77 s (`loadable: true`, 1,185 tensors,
  6 resources, 912 mapped GGUF tensors, `consumed 32491 container bindings (443 vision/proposal
  bindings ignored) -> 912 GGUF tensors`, 14,611,213,824 materialized bytes, digest `(recorded,
  not verified)`), DeepSeek V4.1 text container 74 ms (1,218 tensors, 6 resources, `loadable:
  false`, inspect-only hint, companion note naming `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-
  ninfer-v3.ninfer`) and Engram container 81 ms (1 tensor, 1 resource, `loadable: false`); a
  an alternate Qwen4 variant with 208 experts and an `iq4_nl` table is rejected by geometry
  checks (`loadable: false`, naming `num_experts`). Release `LOKI_QWEN4EXP_NINFER` test: load
  6.2 s warm (18.0 s after heavy disk I/O), greedy France `Paris` + stop 248046, 64-token Eiffel
  stream identical to the Q5_0 GGUF checkpoint (including first divergent token 5995). Real
  `loki convert` of the Qwen4 container on the final binary: `--quant copy` 52.2 s, 912 tensors
  (607 copied / 305 converted / 0 fallback), preflight estimate 46,256,885,824 bytes equal to
  the written GGUF, which loads and reproduces greedy France `Paris` + stop 248046; `--quant
  q4_k_m` 53–57 s, 912 tensors (91 copied / 821 converted / 144 fallback = 1 kept source
  quantization + 143 small-row F32), preflight estimate 42,230,493,952 bytes equal to the
  written GGUF, and a header scan confirms `per_layer_token_embd.weight` is still Q8_0 with dims
  `[128,160003584]` (type histogram: 143 F32 small tensors, 1 Q8_0 PLE table, 760 Q4_K, 8 Q6_K —
  no 76 GiB F32 inflation). Converted copy GGUF vs reference GGUF: 912/912 names+dims, one
  expected type difference (PLE Q8_0 vs Q5_0),
  909/911 byte-compared tensors identical (total 22.80 GiB compared), 2 one-ULP `ssm_a` elements
  (`blk.4` index 6, `blk.8` index 12; reference `expf` rounding at `exp(3.1875)`); metadata common
  keys 54/54 with only `general.source_format` and `tokenizer.ggml.add_space_prefix` added and
  optional quantizer/license/sampling keys omitted. Dense/paged RTX 4080 regression: 32-token
  dense stdout SHA-256 `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`
  (296 bytes) unchanged; paged 16-token smoke (`--kv-page-dir ... --kv-pool-mib 16`)
  byte-identical to dense (`6545d742...`). Release `loki-cli` and `loki-engine --features
  fixtures --examples` builds succeed.


## Split GGUF support (multi-shard)

Implemented on top of the unchanged single-file contiguous GGUF path:

- **Discovery (`loki-gguf/src/split.rs`).** Standard split naming
  `<prefix>-NNNNN-of-MMMMM.gguf` (5-digit 1-based shard number and total) with `split.no`,
  `split.count` and `split.tensors.count` metadata. `GgufFile::open` on any standard-named shard —
  including a bare relative file name from inside the shard directory — locates siblings using
  the scanned actual file names (preserving the opened path verbatim for its own shard); a
  directory argument scans top-level files for the multi-shard set and picks `split.no == 0`.
  Prefixes are grouped case-insensitively (so case-variant prefixes on NTFS form one set) and
  duplicate `(prefix, total, index)` entries are rejected as `SplitDiscovery`. Non-matching
  companions (e.g. a single-file `mmproj-*.gguf`), cache subdirectories, `*.incomplete` files and
  `*-00001-of-00001.gguf` single-file names open directly as ordinary contiguous GGUFs are
  ignored; a split-named companion set is a second shard set and makes directory open ambiguous
  (`SplitDiscovery`), while opening a shard directly still works. Non-standard shard filenames
  fail with `SplitDiscovery` explaining the expected convention. Helpers: `parse_split_file_name`,
  `is_split_file_name`, `discover_split_shards_in_dir`, `split_shard_sets_in_dir`,
  `dir_has_split_shards`, `split_shard_path`, `SplitShardName`, `SplitShardSetInfo` (reused by
  `loki-formats` detection so grouping/notes follow the same rules).
- **Validation.** All `split.no` values `0..split.count-1` must be present exactly once and agree
  with filename index and `split.count`; `split.tensors.count` must be consistent across shards
  (optional when absent everywhere) and equal the merged tensor count; tensor names must be
  unique across/within shards; per-shard tensor offsets are bounds-checked by the existing parser
  against each shard's own data section; all shards must share the GGUF version. Errors:
  `SplitMissingShard` (lists every absent file, shard k/N and `split.no`), `SplitDiscovery`
  (extra/conflicting shard sets, ambiguous directory, non-standard name), `SplitShard` (empty,
  truncated or malformed shard, naming the path), `SplitMetadata` (missing/out-of-range/inconsistent
  split metadata, duplicate tensor names) and `SplitTensorCount` (declared vs actual total).
- **Zero-copy sharded storage.** `FileStorage::Sharded { shards: Vec<ShardBacking>,
  tensor_shards: Vec<u32> }` keeps one read-only mmap per shard; `TensorInfo.offset` stays relative
  to its owning shard's data section (the parser's bounds check is per shard). Global metadata
  comes from shard 0 (general/architecture/tokenizer/split keys); keys present only in later
  shards (e.g. `general.abliterated_by`) are ignored. `version()`/`alignment()`/`data_offset()`
  report shard 0, `file_len()` is the sum of shard file lengths, `is_sharded()` is true, `shards()`
  returns `GgufShardInfo { path, file_len, data_offset, tensor_count, tensor_bytes, split_no }`,
  and `tensor_backing_range(name)` returns `(shard, absolute_offset, len)`. All accessors
  (`tensor_bytes`, `tensor_bytes_of`, `tensor_f32`, `tensor_row_f32`, `matrix`, metadata getters)
  work unchanged; the single-file contiguous path, its errors and fingerprints are untouched.
- **Inspect / load / convert.** `loki inspect` reports `container: "gguf-sharded"`, merged
  tensor/param/byte totals and dtype histogram, one `shards[]` entry per shard, plus the normal
  architecture loadability/hint (`glm5-next` is `loadable: true` with no hint; unsupported
  architectures report `loadable: false`; MiniMax part 1 missing reports `SplitMissingShard`).
  `Engine::load`/`open_model_with`/CLI `resolve_model`
  accept a shard path or shard directory and load any supported architecture through the merged
  view. `loki convert` streams each tensor's shard range into `GgufStreamBuilder`, removes
  `split.*` metadata and writes one canonical GGUF (`copy` preserves tensor order/types/bytes;
  casts/quantization use the same row rules); single-file GGUF inputs keep their "already a GGUF"
  rejection. `loki quantize` on a split input also writes a single GGUF with `split.*` stripped.
- **Fingerprints.** Slot-cache fingerprint inputs are shard 0 metadata, merged tensor layout and
  summed shard bytes — never paths — so opening a different shard or renaming the shard
  directory/prefix keeps snapshot identity; different layout/bytes change it (unit tested).
- **Real checkpoints (header-only inspect).** GLM-5.3-Flash UD-Q3_K_XL (4 shards; part 1
  9,430,112 bytes header-only with 0 tensors; parts 2-4 keep 496/469/447 = 1,412 tensors,
  147,526,401,400 tensor bytes, 320.76B params, `glm5-next`, `loadable: true`, no hint; loads
  and runs on the `glm5-next` CPU and wgpu hybrid GPU backends, [`GLM5_NEXT_CPU.md`](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/GLM5_NEXT_CPU.md) /
  [`GLM5_GPU.md`](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/GLM5_GPU.md)) and
  MiniMax-M3.1-Flash Q3_K_M (5 shards; while part 1 was downloading, directory/parts 2-5 errored
  with `SplitMissingShard` naming `Sakura-MiniMax-M3.1-Flash-Q3_K_M-00001-of-00005.gguf` and the
  `.incomplete` cache file was ignored; after part 1 completed the same inspect reports 5 shards,
  1,188 tensors, 203,529,761,280 tensor bytes, 426.19B params, `minimaxm31_sakura`,
  `loadable: true`, ignoring the single-file `mmproj-f16.gguf` companion and `.cache/`
  subdirectory; a split-named projection companion would be a second shard set). MiniMax now
  has a CPU text backend (`minimaxm3`) and GLM-5.3-Flash has the `glm5-next` CPU and wgpu
  hybrid GPU backends;
  other split families remain pending an adapter.

- **Tests.** `loki-gguf` unit (3 `split` tests incl. case-insensitive grouping, 1-of-1 exclusion and duplicate-normalized-index rejection) + `tests/split.rs` (11 tests: 3-shard and header-only-shard-0
  fixtures with f32/f16/Q8_0/Q4_0 tensors; open from every shard and directory matching
  single-file bytes/rows/f32/matrix; shard info/backing ranges; missing/duplicate/count/no/
  tensors-count/truncated/empty/extra/conflicting/non-standard errors; optional tensors count;
  split.count=1 and single-file unchanged; split→single `quantize_gguf`); `loki-formats`
  `tests/split_gguf.rs` (7 tests: detection/inspect/open/architecture_of parity incl. 1-of-1
  companion ignored, supported `glm5-next` loadable + unsupported synthetic-architecture hint,
  missing-shard errors, convert copy + q8_0 parity/fallback, single-GGUF
  rejection unchanged, env-gated real GLM/MiniMax inspect); `loki-engine` split load parity +
  slot-cache fingerprint stability; `loki-cli` split inspect/info/tokenize/run/convert parity,
  missing-shard errors, and bare relative shard filenames via child-process `current_dir`. Added
  audit coverage: serialized-cwd bare filename open, 1-of-1 companion exclusion and split-named
  companion ambiguity, case-variant prefix grouping (dir + shard open), duplicate normalized-index
  rejection, and a synthetic complete/missing-part-1 checker for the env-gated MiniMax logic.

## Architecture support

Implemented (`loki-engine/src/config.rs`):

- `llama`
- `mistral`
- `qwen2`
- `qwen3` (per-head QK RMSNorm, explicit `attention.key_length`/`value_length`)
- `qwen3moe` (top-k routed experts)
- `mixtral` (top-k routed experts)
- `qwen4exp` (Qwen4-35B-A3B; CPU backend plus wgpu hybrid GPU backend: 30 gated-delta-rule + 10 indexed
  sparse-attention layers, 4-stream hyper-connections, 16-head n-gram PLE table,
  256-expert top-8 + shared MoE, required geometry/schedule/tokenizer metadata, full 912-tensor
  inventory and byte-range validation, `qwen4` pre-tokenizer and native chat renderer; see
  [docs/QWEN4EXP_CPU.md](QWEN4EXP_CPU.md) and [docs/QWEN4EXP_GPU.md](QWEN4EXP_GPU.md)).
  GPU/hybrid execution covers dense/batched prefill and rank-batched routed experts with a VRAM
  expert cache, GPU routing/indexer selection and compact index readback; CPU speculative
  decoding (prompt-lookup / draft GGUF) is supported and the GPU hybrid runner falls back to
  standard decode; MTP block-40 drafting/execution, partial
  GPU layers, paged KV, snapshots, int8 KV and vision are deferred and rejected cleanly at load.
- `muse-glimmer` (Muse-Glimmer 1.5 30B dense text; CPU + wgpu GPU/hybrid prefix backend: strict 14-key geometry +
  tokenizer metadata and 731-tensor validation, 39 sliding-window RoPE layers + 13 full NoPE
  layers, GQA 32/2 × 128, gate, centered norms, SwiGLU, untied head with multiplier + softcap,
  `llama4` pre-tokenizer with BOS dedup, native Muse chat renderer with reasoning strengths,
  no-thinking mode, tools/ATEM markup, `response_format`, and `loki serve`
  ATEM output parsing (reasoning/content recipients, end-turn, ATEM tool
  calls); see
  [docs/MUSE_GLIMMER_CPU.md](MUSE_GLIMMER_CPU.md) and
  [docs/MUSE_GLIMMER_GPU.md](MUSE_GLIMMER_GPU.md)). GPU/hybrid now runs a raw
  F32/IQ4_XS/Q5_K/Q6_K GEMV, f32 KV ring/table, attention, norm/RoPE/gate/SwiGLU,
  full-GPU head/softcap and layer-prefix hybrid CPU tail with an automatic
  VRAM planner (default 14,336 MiB; real IQ4_XS artifact 50/52 GPU layers on
  16 GB RTX 4080); batched prompt prefill, vision (`mmproj`), DFlash2
  drafting/speculation, paged KV, snapshots/persistent caches, int8/F16 KV and
  raw CLI/engine ATEM output parsing are deferred; serve parses ATEM output.
- `minimaxm31_sakura` (MiniMax-M3.1-Flash; CPU backend only, split GGUF shard sets supported:
  60 layers of MSA sparse indexed attention with per-layer 4-head indexer, 3 dense SwiGLU-OAI
  layers, 57 layers of 128-expert top-4 sigmoid-routed MoE + shared expert, f16 K/V + f32
  indexer state 153,600 B/token, shared raw expert tier (default: available RAM minus a reserve, 1 GiB low-memory), two-stage
  `minimax-m2` pre-tokenizer with NFC, MiniMax chat template compatibility, `<mm:think>` parser
  and XML tool-call parsing; optional `minimaxm3` summary in `ModelInfo`/`/props`). CPU
  speculative decoding (prompt-lookup / draft GGUF) is supported with batched all-row
  verification and O(1) state rewind. DSpark drafting, vision `mmproj`, GPU/hybrid, paged KV,
  snapshots, int8 KV and contexts >32768 tokens per slot are deferred and rejected cleanly; see
  [docs/MINIMAX_M3_CPU.md](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/MINIMAX_M3_CPU.md).
- `mimo2` (hybrid sliding-window/full-attention MoE; CPU + GPU/hybrid backend, GGUF-only:
  48 text layers + 3 validated NextN blocks, 9 full-attention + 39 main sliding-window layers,
  4/8 KV heads, 192/128 QK/V head dims, partial RoPE 64 dims with theta 1e7/1e4, attention
  sinks, fused `attn_qkv`, value scale 0.707, dense block 0 + 47 MoE blocks with 256 experts
  top-8 sigmoid+bias, required 22-key `mimo2.*` geometry + tokenizer metadata, 508-tensor
  inventory and byte-range validation, `qwen2` pre-tokenizer and minijinja chat with
  Python-compatible `tojson`; see [docs/MIMO2_CPU.md](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/MIMO2_CPU.md) and
  [docs/MIMO2_GPU.md](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/MIMO2_GPU.md)). The GPU/hybrid backend runs non-expert Q8_0/F32 weights,
  f32 KV, attention/RoPE/dense FFN/head in WGSL and routed raw Q3_K/Q4_K/Q5_K experts via a
  sharded VRAM LRU cache + parallel host mmap staging, with optional prefix-hybrid CPU tail.
  CPU speculative decoding (prompt-lookup / draft GGUF) is supported while GPU/hybrid falls back
  to standard decode. NextN/MTP execution, paged KV, snapshots, int8 KV, packed expert formats,
  vision/audio and Hugging Face/SafeTensors conversion are deferred and rejected cleanly at load.

- `glm5-next` (GLM-5.3-Flash; CPU + wgpu hybrid GPU/prefix-hybrid backends: split GGUF shards, 34 KDA linear-attention
  layers + 11 NoPE MLA/DSA indexer layers, 4-stream mHC with 20-iteration Sinkhorn mixing,
  dense leading MLP + 288-expert top-8 sigmoid MoE with one shared expert and clamped SwiGLU,
  required 41-key geometry + 12-key tokenizer metadata, full 1,412-tensor inventory (1,383 for
  text-only 45-block conversions with `nextn_predict_layers = 0`) and split-aware byte-range
  validation, `glm4` pre-tokenizer and native chat renderer; see
  [docs/GLM5_NEXT_CPU.md](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/GLM5_NEXT_CPU.md); GPU/hybrid backend details are in
  [docs/GLM5_GPU.md](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/GLM5_GPU.md)). The MTP block 45 is validated but skipped; CPU speculative
  decoding (prompt-lookup / draft GGUF) is supported while GPU/hybrid falls back to standard
  decode. MTP block-45 execution/drafting, paged KV, snapshots, int8 KV, packed GPU weight
  formats and vision are deferred and rejected cleanly at load.

Rejected at load time with `UnsupportedArchitecture` or `UnsupportedFeature`:

- Gemma / Gemma 2 / Gemma 4, DeepSeek (V2/V3), Mistral 3/5, Flint, Inkling 2, Qwen3.5 and
  other families in upstream's documentation, and Qwen4/MiMo/GLM/MiniMax/DeepSeek-V4.1/Muse
  geometries outside the validated `qwen4exp` / `mimo2` / `glm5-next` / `minimaxm31_sakura` /
  `deepseek_v41` / `muse-glimmer` layouts. (Split GGUF checkpoints for these
  architectures still open/inspect/convert; only execution needs an adapter.)
- Fused QKV projections (`attn_qkv.weight`).
- Shared-expert tensors (`ffn_*_shexp.weight`).
- Per-layer varying `attention.head_count_kv` (only uniform GQA is accepted).
- RoPE scaling types other than `none`, `linear`, `yarn`.
- Non-SwiGLU feed-forward variants and non-RMSNorm normalization.

GGUF quantization types supported for matrix/vector tensors (`loki-gguf/src/quant.rs`): every live
GGML type — `F32`, `F16`, `BF16`, `I8`, `I16`, `I32`, `I64`, `F64`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
`Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`,
`IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`,
`Q1_0`, `Q2_0`, `PTQ1_0` (id 143). Lookup tables for the IQ/TQ/FP4 grids live in
`loki-gguf/src/quant_tables.rs` (generated from ggml-common.h); dequantizers were written against
`ggml-quants.c`/`ggml-impl.h`; `quant_convert.rs::encode_f32` also encodes every live type into
structurally valid blocks (simple affine min/max + grid-search encoders for fixtures/tooling, not
llama.cpp's imatrix-quality quantizers). The only rejected GGML ids are the legacy repacked layouts
removed from current ggml/GGUF (`Q4_0_4_4`/`4_8`/`8_8`, `IQ4_NL_4_4`/`4_8`/`8_8`), which are
neither decodable nor encodable. `loki quantize <model> --to <type|recipe> [--fallback TYPE]
[--output PATH] [--force]` (`loki-gguf/src/quantize.rs::quantize_gguf`) rewrites a GGUF into one
live target type or a mixed Loki heuristic recipe (`q4_k_m`, `q4_k_s`, `q5_k_m`, `q5_k_s`, `q3_k_m`,
`q3_k_s`; `_s` uses the base K-quant everywhere, `_m` promotes `output.weight`, `token_embd.weight`,
and second-half `blk.<l>.attn_v.weight`/`ffn_down.weight` layers to Q6_K for Q4_K/Q5_K recipes or
Q4_K for Q3_K). It preserves all metadata, copies 1-D and already-target tensors unchanged, uses a
serial fast path with one reused row buffer for small tensors and row-parallelizes larger tensors
with Rayon, refuses input==output and existing output without `--force`, and streams the output
GGUF v3. A 2-D+ matrix whose row length or element count is not divisible by the selected block size
is encoded with a compatible distinct live `--fallback` type (`Fallback` status/report count), kept
unchanged and listed as incompatible, or rejected in strict library mode (`keep_incompatible(false)`,
including when the fallback is also incompatible); fallback never applies to 1-D or already-target
tensors. Caveats: recipes are Loki heuristics, not byte-exact llama.cpp recipes and have no imatrix
calibration; source `general.file_type`/`general.quantization_version` metadata is left unchanged;
peak RAM ≈ output tensor bytes (encoded tensors are held in memory until streamed; tensors whose
source rows are misaligned to the source block size fall back to whole-tensor f32 dequantize +
encode, a temporary ~4 bytes/value spike for that tensor); IQ/ternary encoders are brute-force and
slow on large models.

## Feature parity table

### Inference & formats

| Upstream feature | Loki status |
|---|---|
| Other runtime artifact formats (v3/v4) and conversion tools | **Partially ported (Phases A + B + C).** GGUF v1–v3 is the native format. Hugging Face SafeTensors and PyTorch `.bin` single/sharded/HF directories load directly via virtual GGUF views (`loki-formats`) for `llama`/`mistral`/`qwen2`/`qwen3`/`qwen3moe`/`mixtral`; canonical Qwen4-35B-A3B legacy v3 `.ninfer` containers load directly into `qwen4exp` (header-only reader, embedded tokenizer, 912-tensor mapping with 13.61 GiB materialized inside the default budget); `loki inspect` covers GGUF, SafeTensors, PyTorch `.bin`, all legacy v3 containers (other architectures inspect-only), legacy GGML and ONNX; `loki convert` streams SafeTensors/PyTorch `.bin`/HF directories and canonical Qwen4 `.ninfer` containers to GGUF (`copy` or casts/quant types/recipes with F32 fallback). Other legacy v3 architectures (e.g. DeepSeek V4.1, component-only Engram tables) remain inspect-only (`docs/MODEL_FORMATS.md`). |
| GGUF loading | Partially matches llama.cpp's GGUF reader: v1–v3 metadata, aligned tensor data, mmap. |
| CUDA kernels, tensor cores, CUDA graphs, multi-GPU, NVLink | **Not ported.** CPU forward pass plus portable wgpu/WGSL compute kernels for dense architectures only (fused gate+up+SwiGLU, fused attention scores+softmax+V, fused residual+RMSNorm, packed f16/f32/Q8_0 GPU weights, packed f16 or int8 KV, 32-token batched GPU prompt prefill with 8-token weight-reuse tiles on the full-GPU path, 32-token batched CPU prefill with row-reuse matmuls / AVX2+FMA f32 dots, and fused decode kernels for QKV projection, RoPE+KV store and Q/K RMSNorm: 8 decode passes per layer (9 for Qwen3), 27–30% fewer dispatches per token). No CUDA-specific or GSQ-RCO kernels, no Qwen4/DeepSeek-V4.1 executors. |
| CPU SIMD/threading | Runtime-dispatched AVX-512/AVX2+FMA dot kernels (x86_64; AVX-512 requires `avx512f`/`avx512bw`/`avx512dq`/`avx512vl` + AVX2/FMA, `LOKI_SIMD=avx512|avx2|scalar` override; auto AVX-512 routes `NVFP4`/`F16`/`BF16`/`I16`/`I32` (and `IQ3_XXS` without VBMI) to AVX2 while forced `avx512` uses 512-bit for all 34) for all block-quantized types (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`Q8_1`/`Q8_K`, `Q2_K`–`Q6_K`, `IQ1_S`/`IQ1_M`, `IQ2_XXS`/`IQ2_XS`/`IQ2_S`, `IQ3_XXS`/`IQ3_S`, `IQ4_NL`/`IQ4_XS`, `MXFP4`/`NVFP4`, `Q1_0`/`Q2_0`, `TQ1_0`/`TQ2_0`, `PTQ1_0`) plus element-wise `F32`/`F16` (native `vcvtph2ps` on AVX-512, F16C-gated on AVX2)/`BF16`/`I8`/`I16`/`I32` (34 SIMD types total); only `I64`/`F64` remain scalar. Kernels use **4 independent accumulators** (broken FMA chains; Q5_0/Q5_1 high-bit expansion via a 256-entry mask LUT; nibble codebooks via `vpshufb` LUTs; IQ grids via table lookup + sign LUT; ternary trits via packed arithmetic); AVX-512 kernels mirror those algorithms with 512-bit vectors (16 f32 lanes, four independent accumulators, mask-driven Q5 high bits, 128-bit `pshufb` codebooks, paired-grid IQ widening into 16 lanes, two vectors per 32-value block) for all 34 SIMD types, plus bit-exact AVX-512 dequantize-row wideners for Q4_0/Q5_0/Q8_0/Q4_K/Q6_K (`docs/CPU_AVX512.md`); portable scalar/autovectorized fallback on non-x86_64 or CPUs without AVX2+FMA. Decode matvecs are row-parallel above 128 KiB on a custom low-latency persistent worker pool (`engine/src/par.rs`; caller + workers, one thread per physical core between 12 and 16, `LOKI_THREADS` override, brief spin then 5 ms timed park); Q/K/V and dense gate/up projections run in one parallel region (`matvec_many`). Attention gathers each KV head's prefix once per layer-step via F16C f16→f32 (scalar fallback) and reuses it across the GQA query-head group; int8 KV gathers/dequantizes `i8 * scale` into the same f32 buffers per KV head and shares them across the GQA group; dot/softmax loops remain scalar. Batched prefill (32-token chunks, dense models) dequantizes each weight row once into a reusable f32 buffer and dots it against all chunk tokens via a runtime AVX-512 or AVX2+FMA f32 kernel (8-way unrolled scalar fallback; F32 dot near parity on Zen 4, batched-prefill gain measured from AVX-512 dequant wideners at 1.49-2.31x), with Rayon across rows when `rows*row_bytes ≥ 4 MiB` or `rows*batch*cols*4 ≥ 32 MiB`; batches `< 8` on types reported by `quant::dot_simd_supported` (all fused-kernel types; `F16` only when F16C is available) use the per-token fused SIMD kernels instead. Hybrid `--gpu-layers N` uses this for its CPU prefix. **CPU MoE (bit-exact oracle/fallback, `docs/MOE_CPU.md`):** `prefill_batch`, `verify_batch` and `forward_prefix_hidden_batch` batch MoE chunks too with exact per-row batched projections (`dot_row` per token, bit-identical to single-token decode), shared `moe::plan_layer_routes`, grouped experts computed once per chunk in two fused low-latency-pool phases (gate+up+SiLU for every `(pair, ffe row)`, then down for every `(pair, n_embd row)`) with disjoint writes and ranked top-k combine order preserved; single-token MoE decode fuses gate+up+SiLU across all ranked experts and down across all pairs in two pool phases with reusable per-pair scratch (serial below the 192 KiB fused-phase threshold). All CPU MoE logits/hidden states/KV snapshots are bit-exact vs the historical per-token sequence across F32/Q8_0/Q4_K sources, `qwen3moe`/`mixtral`, f16/int8 KV, chunks/tails, speculative verify, prompt cache and snapshots. Synthetic Q4_K MoE fixture baseline vs new: 3.65x faster prefill (147 tok) and 2.69x faster decode (64 tok), synthetic only. Measured ~4.0–4.8× faster decode (CPU and hybrid) with identical greedy outputs on original Q4_K_M models, plus 4.1–7.7× faster CPU decode on converted quant types (see Verification). Speculative verification opts into row reuse (`prefer_reuse`) even for small batches on dense models, running on the low-latency decode pool with a per-thread dequantized row buffer, AVX-512/AVX2 dequant wideners for Q4_0/Q5_0/Q8_0/Q4_K/Q6_K (bit-identical to the scalar dequantizers; other types fall back to scalar) and batched output norm/head; MoE verification uses the exact batched path; both use the active KV type (f16 or int8) through the same `store_kv`/`attention` helpers as batched prefill. |
| KV cache quantization (`int8`, etc.) | **Partially ported (f16 + int8).** `--kv-type f16` (default; unchanged outputs) or `--kv-type int8` (`LOKI_KV_TYPE`): symmetric signed 8-bit K/V with `scale = max_abs/127`, `q = round(x/scale).clamp(-127,127)` and one f32 scale per (layer, position, kv_head) for K and V. CPU layout is `[layer][pos][kv_head][head_dim]` i8 + f32 scales (decode, batched prefill, hybrid prefix); GPU packs 4×i8 per u32 word (1 byte/value) plus `[layer][kv_head][pos]` f32 absmax scales with dedicated `kv_store*_i8.wgsl` / `attn_*_i8.wgsl` decode and batch-prefill kernels. int8 uses ~53% of f16 KV bytes on the test models; hybrid CPU prefix and GPU suffix share the format. GPU int8 requires `key_length`/`value_length` divisible by 4 (f16 requires even dims); otherwise loading errors and suggests f16/CPU. CPU int8 has no packing restriction. **Not ported:** fp8/fp4, KIVI/outlier-channel or residual-window quantization, per-layer mixed KV formats. |
| Prefix/context cache, slot save/restore persistence, host cache, disk tier | **Partially ported.** Each sequence slot keeps a KV prefix cache across requests and reuses the longest matching token prefix (reported in usage/metrics/`slots`), and `/v1/cache/clear` clears it. Disk-persistent slot caches (`--prompt-cache-dir DIR` / `LOKI_PROMPT_CACHE_DIR`): each completed generation hands the slot's token prefix + KV rows to an engine-owned background `loki-autosave` worker (started at `Engine::load` when `prompt_cache_dir` is set and `prompt_cache` is enabled), which atomically writes `<DIR>/<model-fingerprint>-slot-<id>.lokikv` without doing readback/checksum/fsync/rename on the request thread; files are eventually consistent (`Engine::flush_persistence()` waits for the queue to drain and returns `Err` if the worker died; engine drop drains pending jobs, joins the worker, records a warning on join error and synchronously flushes still-reserved snapshots), identical-token completions are skipped via `persisted_tokens`, and a draining slot remains busy/out of the free list until its snapshot finishes (at most one queued job per slot, queue bounded by slot count, single worker; all pool-condvar notifications use `notify_all` so mixed acquire/reserve/flush/clear waiters cannot miss released slots). Auto-persist files are loaded best-effort at startup (missing ignored; corrupt/mismatched files logged and skipped without failing startup). `erase_slot_cache` cancels a queued autosave or waits for an in-flight one, resets the slot and removes its auto-persist file (manual snapshots under `--slot-save-path` are untouched by clear); `save_slot_to` waits for a queued/in-flight autosave to finish (preserving completed-request persistence) and captures the latest completed state. `restore_slot_from` validates the snapshot against engine layout before reserving the slot or touching pending autosaves, so validation errors leave the slot and queued autosave intact; a successful restore supersedes a queued autosave (waits for an in-flight one), removes the slot's stale auto-persist file so a restart cannot resurrect pre-restore cache, and marks on-disk state known-empty/unknown (next completion writes fresh); a non-invalidating backend restore failure leaves slot state unchanged and requeues a canceled queued autosave only if no clear claimed a new epoch in the meantime; invalidating failures clear the slot cached tokens/persisted tracking. `clear_prompt_cache` sets a clearing epoch and increments a monotonic `clear_epoch` under the pool mutex (completions during clearing skip old-epoch enqueue and persisted tracking), cancels queued jobs, waits until queue and active job are empty and any request-thread synchronous fallback write has finished, removes files, wipes cache tokens (including caches written by requests admitted during clearing), and ends the epoch atomically with the final wipe under the same pool lock (panic-safe guard still resets on unwind; concurrent direct clear callers serialize on the epoch); serve `/v1/cache/clear` serializes with request admission (409 `cache_busy` while active) and runs clear on `spawn_blocking`. Worker write failures/caught panics (including a panic while holding the slot runner lock, whose poisoned mutex is recovered) are recorded in `persistence_warnings()`, leave persisted tracking unknown for retry on the next completion, and release the slot without failing the completed request; an exit guard atomically recovers reserved slots, marks the worker exited (recording the warning under the pool mutex), and `notify_all`s parked waiters even while the thread unwinds; liveness checks `JoinHandle::is_finished() || worker_exited` under the pool mutex, dead-worker recovery releases reserved slots even when free slots exist, completion falls back to synchronous persistence if the worker is unavailable (clear waits for such in-flight synchronous writes), shutdown-recovery writes are per-slot `catch_unwind`-guarded, and spawn failure falls back to synchronous saves with a warning. Measured live serve on RTX 4080 + Gen5 `C:` (Qwen2.5-0.5B f16, 440-token prompt, 8 completion tokens, 5,494,604-byte/447-token snapshots, 15 changed requests x 3 alternating trials, 6 slots, `/slots` idle wait between requests; multi-slot/idle-slot scope): changed-cache request latency median 73.05 ms sync baseline (`757bee3`) vs 65.38 ms async (−7.67 ms / −10.5%; trial medians 73.44/73.81/71.16 vs 68.39/64.66/64.83; background worker completion lag median 10.9–19.2 ms), identical repeats 47.8–49.3 ms baseline / 52.1–60.0 ms async with auto files unchanged, live restart restored the cached slot (`cached_tokens: 439`, identical output), `erase` removed its auto file and cleared the slot, `/v1/cache/clear` left zero auto files and zero cached tokens, and restart after clear restored zero cached tokens. Single-slot (`--max-concurrency 1`) back-to-back changed requests are essentially unchanged (baseline median 70.19 ms/request, total wall 1044–1130 ms for 15 requests; async median 68.60 ms/request, total wall 1033–1077 ms, worker tail lag 10.8–23.7 ms) because the next request waits on the draining slot; an isolated single-slot changed request on an idle slot still returns before its snapshot (async median 62.47 ms vs baseline 70.50 ms). Manual slot save/restore/erase: `--slot-save-path DIR` / `LOKI_SLOT_SAVE_PATH` + `POST /slots/{id}?action=save|restore|erase` with optional JSON `filename` or query parameter (default `slot-<id>.lokikv`, sanitized to one relative `[A-Za-z0-9._-]` name). Snapshot format `LOKI-KV1` v1: 80-byte little-endian header (magic/version, backend kind CPU/GPU/hybrid, KV type f16/int8, FNV-1a model+layout fingerprint, `n_layer`/`cpu_layers`, capacity, tokens, attention/embedding dims, payload length, FNV-1a checksum over header+payload), token-id table and canonical per-layer KV rows for `0..tokens` (f16 `[K rows][V rows]` little-endian; int8 `[K rows][V rows][K scales][V scales]` with scales head-major `[kv_head][pos]` stored verbatim in the source backend's semantics: CPU `max_abs/127` dequantization scale vs GPU `max_abs`). Works on CPU, full GPU and hybrid (CPU prefix layers then GPU suffix layers; GPU readback/upload uses `COPY_SRC`/`COPY_DST` staging). Restores require the same model fingerprint, KV type, backend kind and CPU/GPU layer split, and validate dimensions, token ids, payload size and checksum before reserving the slot or mutating it (validation errors leave the slot and pending autosave untouched; a successful restore removes the stale auto-persist file; a failure after backend restore begins, e.g. a paged container write failure, invalidates the slot, resets runner position and clears cached tokens/persisted tracking so the next request full-prefills; CPU↔GPU/hybrid conversion and different hybrid layer counts are rejected (`400 invalid_snapshot`). Slot operations require an idle slot (a request-owned slot returns `409 slot_busy`; a draining autosave slot is not immediately `409`: save waits for its pending autosave, restore/erase supersede/cancel-or-wait, but a woken waiter can still return `409 slot_busy` if another request claims the slot first), save requires non-empty cache (`404` unknown slot, `409 slot_cache_empty`, `400` invalid filename/snapshot/action or no save path, `404` missing snapshot). The GPU KV cache can additionally use a paged/streamed disk tier (`--kv-page-dir` + optional `--kv-pool-mib`/`--kv-page-kib`): GPU KV pages live in a bounded page pool addressed through a page table with host-authoritative LRU eviction/write-back and a `loki-io` container selected by `LOKI_KV_PAGE_IO=auto` (4 KiB pages: single-block `IoLink` pipeline; 16/64 KiB pages: multi-block `OverlappedFile`, native Windows IOCP with synchronous fallback; explicit `iolink`/`iocp`/`sync`/`sync_fallback`; `io_engine` in `/props`); resident mode submits once per step when active pages fit, streamed mode submits per layer when they do not; works with f16/int8, full-GPU and hybrid GPU suffix, speculative verification, batched prefill and slot/prompt-cache snapshots (restored pages are written to fresh disk pages and loaded lazily; snapshot/restore lock the paged state per layer); GPU-only (`--device cpu`/`--gpu-layers 0` error, `--device auto` does not fall back to CPU) and MD/batching is disabled while paging is active. Logical (non-paged) KV buffer limits (32-bit words / 64 GiB / `max_buffer_size`) are skipped in paged mode (pool/table/aux buffers are validated instead; staging/readback derive from a 1 MiB per-class budget capped at 16 slots, so 16 MiB pages use 1+1 = 32 MiB overhead). Clean evictions preserve `disk_valid` and never-written re-allocations skip disk I/O (fresh pool slots are not zeroed; read positions are written by the KV store first; only completed dirty write-backs set `disk_valid`). `ensure_layer` uses a free-slot stack, resident-prefix fast path and reused scratch; mutex poison/panic unwinds surface `poisoned`/`last_error` in `/props` and block further paged operations; `/props` returns cached non-blocking stats. Container files are process-local residency scratch preallocated for full logical KV (`logical_pages * page_bytes`, independent of `--kv-pool-mib`, so `--kv-page-dir` needs that much free disk space; paging bounds GPU residency only; create failures report required bytes/GiB + path + free-space hint and remove partial `.bin`/`.meta` files), removed on create failure/drop unless `LOKI_KEEP_KV_PAGES=1` (`.meta` is diagnostic only). `--gpu-layers auto` with paging is rejected with a clear error (the planner sizes logical full-capacity KV); use `--gpu-layers all` + `--kv-pool-mib` or a fixed `--gpu-layers N` for hybrid suffix paging. Still **not ported:** cross-slot prefix sharing/deduplication, host-memory KV images, a cross-restart shared disk KV container with eviction/compaction/compression/resumable partial loads (prompt-cache persistence remains per-slot snapshot files), CPU KV paging, per-layer mixed KV formats. |
| Speculative decoding (`mtp`, `dflash`, `dflash2`, `dspine`, draft tokens, lm-head draft) | **Partially ported, Loki-specific.** Greedy speculative decoding via prompt-lookup n-gram drafting or an optional draft GGUF model, verified with exact greedy equivalence across standard CPU/GPU/hybrid and dedicated adapter CPU runners (`qwen4exp`, `mimo2`, `muse-glimmer`, `deepseek_v41`, `glm5-next`, `minimaxm31_sakura`; adapter GPU/hybrid runners fall back to standard decode), adaptive cost-based gating and stats/metrics counters. `--speculative off|auto|prompt|draft` (default `off`), `--draft-model <path|id>`, `--draft-max N`; strict draft-tokenizer compatibility check; single CPU draft KV slot. **Not ported:** upstream's `mtp`/`dflash`/`dflash2`/`dspine`/lm-head-draft mechanisms (validated NextN/MTP/DSpark tensors stay inert; roadmap in `docs/SPECULATION.md`), tree/Medusa/EAGLE drafts, GPU draft models, speculative decoding for non-greedy sampling. |
| LoRA adapters, control vectors, prompt grafts | **Not ported.** |
| Model suspend/resume (`--model-suspend`) | **Not ported.** `/v1/models/{id}/residency` reports `resident`, `suspend_supported: false`. |
| Continuous batching / parallel slots / admission queue | **Partially ported (full-GPU batched decode).** Up to `--max-concurrency` (chosen from the free memory by default) independent sequence slots with per-slot prompt caches; requests waiting when all slots are busy block in a slot queue. Full-GPU slots with `>1` slot place KV in a shared pool and coalesce decode steps of 2–8 active slots through a coordinator into one multi-row forward (single compute pass, shared weight reads, metadata-driven multi-row RoPE+KV/attention/QK-norm and fused multi-row QKV + 256-thread gate+up+SwiGLU matching solo accumulation order; greedy outputs byte-identical to unbatched). CPU/hybrid slots, single-slot runs and oversized KV pools keep the unbatched per-slot path. **Not ported:** batched CPU/hybrid decode, cross-slot prefill/verify coalescing, shared-prefix KV deduplication (paged KV pools are available via `--kv-page-dir` but the coordinator/MD is disabled while paging is enabled, so slots run solo paged steps), admission/overload responses, queue timeouts. |
| Structured output (JSON schema, grammars, guided decoding, banned scripts/words) | **Partially ported (token-masked JSON object/JSON Schema subset).** `loki-engine/src/grammar.rs` exports `JsonConstraint`, `JsonState`, and `JsonTokenMasker`; the engine masks logits before every sample (greedy and sampled) using cached raw per-token byte pieces from the tokenizer (`Tokenizer::token_bytes`, matching streaming decode including SentencePiece's first-token `▁` strip) and per-grammar-state allowed-token bitsets (cache capped at 2048 entries, cleared when full). Supported schema subset: `type` (`object`/`array`/`string`/`integer`/`number`/`boolean`/`null` or a union array of these), `properties`, `required`, `additionalProperties` (boolean, default true), `items` (single schema), primitive-only `enum`/`const`; ignored annotations `title`, `description`, `$schema`, `default`, `examples`. Rejected with clear errors listing supported keywords: all other keywords (`$ref`, `$defs`, `pattern`, `format`, `anyOf`/`oneOf`/`allOf`, numeric/length/item bounds, etc.), non-primitive `enum`/`const`, non-object schemas/types, conflicting `required`/`additionalProperties:false`, >64 properties or required keys per object, nesting >32, and empty `enum`/`type` arrays. Declared property keys match their canonical JSON-encoded bytes; duplicate declared properties are pruned; commas are rejected when no further key can be emitted; extra keys (when `additionalProperties` allows) must be plain UTF-8 JSON strings without backslash escapes; `enum`/`const` use compact canonical JSON. EOS/stop tokens are masked while incomplete (allowed only at completion); standalone structural-whitespace tokens are masked to prevent indentation loops; reasoning parsing is disabled; completion stops immediately with `finish_reason: "stop"` (`length` only when the token budget truncates). JSON-object mode accepts one top-level object; schema mode accepts one top-level value matching the schema; both allow optional surrounding/embedded JSON whitespace during validation (`accepts_bytes`) and reject trailing non-whitespace. OpenAI `/v1/chat/completions` accepts `response_format` `text` (default), `json_object`, and `json_schema` (standard `json_schema.schema` wrapper with optional `name`/`strict`/`description`, or a direct schema object when `schema` is absent); streaming and non-stream both pass the compiled constraint to the engine. Constrained requests are rejected with `400 invalid_request_error` when combined with `tools`, non-empty `stop`, or `max_tokens: 0` (and the engine rejects non-empty stop strings). **Not ported:** general grammars/regex, banned scripts/words, constrained `/v1/completions`/Anthropic/llama.cpp endpoints, and schema keywords outside the subset above. Speculative decoding is disabled for constrained requests: they always take the masked non-speculative decode loop (byte-identical to `--speculative off`, zero speculative rounds), while unconstrained requests on the same server keep speculating. |
| `logit_bias`, logprobs / prompt logprobs | **Partially ported (generated-token logprobs + `logit_bias` on OpenAI chat/completions).** Engine `GenerateRequest` carries `logit_bias: Vec<(u32,f32)>` (finite, `[-100,100]`, ids `< n_vocab`, validated at generation start with `InvalidToken`/`InvalidSampling`) and `logprobs: Option<LogprobsConfig { top }>`; bias is added to raw logits before JSON grammar masking (mask-after-bias; a positive bias cannot resurrect a masked token) and before repetition/frequency/presence penalties. `sampler::prepare_logits` / `sample_from_prepared_logits` factor the sampling pipeline; when logprobs are requested each generated non-stop token records `TokenLogprobEntry { token_id, bytes, logprob, top: Vec<TokenLogprobTop { token_id, bytes, logprob }> }` in `GenerationOutput.token_logprobs` (`#[serde(default, skip_serializing_if = "Vec::is_empty")]`) and emits `StreamEvent::TokenLogprob(entry)` per token for streaming. Definition: log-softmax over the full vocabulary of the effective logits after logit bias, grammar mask, and repetition/frequency/presence penalties, before temperature/top-k/top-p/min-p truncation; single-pass logsumexp + top-N with chosen token guaranteed when `top > 0` (replaces the lowest-ranked entry if needed), sorted descending with ascending token-id tie-breaks; masked `-inf` entries contribute zero mass. Speculative decoding is disabled when `logit_bias` is non-empty or logprobs are requested (`speculative_rounds: 0`), keeping greedy verification untouched otherwise. Serve: `/v1/chat/completions` validates `logprobs: bool` + `top_logprobs: 0..=20` (requires `logprobs: true`; otherwise `400 invalid_request_error`), returns `choices[0].logprobs = {"content":[{"token","logprob","bytes","top_logprobs":[{"token","logprob","bytes"}]}]}` when requested and `null` otherwise; streaming attaches entries to content/reasoning chunks or emits a dedicated logprobs-only chunk for swallowed text (tool markup) while text deltas stay identical to logprobs-off. `/v1/completions` accepts legacy `logprobs: 0..=20` (`0` = chosen only, `N` = top N) and returns `choices[0].logprobs = {"tokens","token_logprobs","top_logprobs":[token→logprob maps],"text_offset"}` (null when omitted; byte offsets into choice text including echoed prompt when `echo:true`); streaming chunks carry the same shape per delta. Both endpoints accept `logit_bias` (JSON object `{"<token id>": number}` with finite values in `[-100,100]`; empty object/null allowed; malformed keys/values, out-of-range ids, or ids `>= n_vocab` return `400 invalid_request_error`). **Not ported:** prompt/input-token logprobs, logprobs on Anthropic `/v1/messages` or llama.cpp `/completion` (llama.cpp still rejects non-zero `logit_bias` and has no `n_probs`), `top_logprobs > 20`, logprobs/speculation for accepted draft rows, byte-exact `token` strings for split multi-byte UTF-8 pieces (`token` is lossy UTF-8 decode of the exact `bytes` array), and per-token legacy `top_logprobs` maps with more than the chosen token + requested top entries. |
| Vision / video / audio / media URLs / embeddings | **Partially ported (image input for MiniMax-M3).** A `clip` `mmproj` sidecar with `clip.projector_type = minimax_m3` loads via `--mmproj PATH`/`LOKI_MMPROJ` for `minimaxm31_sakura`; the CPU vision tower (patch embed, LayerNorm blocks, 3-axis partial axial RoPE, exact GELU, projector + 2×2 merge) injects projected rows at image-token positions during prefill. Images come from `--image PATH` (CLI), OpenAI `image_url`/`input_image`/`image`, or Anthropic `image` blocks (base64/url `data:image/png|jpeg` or local file path; strict 32 MiB file / 16 MP source / 200,704-pixel resized / 4,096-patch / 8-image / 64 MiB request caps; HTTP(S) remote fetches rejected). `loki inspect` parses/validates `mmproj` GGUFs and reports a `vision` summary; `ModelInfo.vision`, `/props.vision` and `modalities.vision` report the loaded tower. Video/audio and other projector families (`qwen3vl_merger`, `glm5v`, Muse/other) remain deferred/inspect-only with clear rejection; `/v1/messages/count_tokens` with images is deferred. See [docs/VISION.md](VISION.md). |
| Reranking (`/v1/rerank`, `/rerank`) | **Not ported.** |
| Typed decisions / System One (`/v1/systemone`, `/v1/decisions`) | **Not ported.** |
| Responses API (`/v1/responses*`) | **Not ported.** |
| `/v1/answer_now` | **Not ported.** |
| Multi-model router (`/models` load/unload/sse) | **Not ported.** One model per server process. |
| WebUI serving and `/cors-proxy` | **Not ported.** |
| Prompt cache keys, shared prefix batching, stable prefill | **Not ported.** |

### Sampling & generation

| Upstream feature | Loki status |
|---|---|
| temperature, top_k, top_p, min_p | Implemented (top_k clamped to 64 where OpenAI-compatible; 0 disables in engine). |
| presence/frequency/repetition penalties | Implemented. |
| deterministic seeds | Implemented (SplitMix64). Negative/omitted request seed draws a fresh random seed reported in stats. |
| stop strings and stop token ids | Implemented, including partial-prefix withholding while streaming. |
| `ignore_eos` | Implemented on OpenAI Chat/Completions and llama.cpp `/completion`. |
| Thinking/reasoning stream split (`...`, newline markers) | Implemented (`ThinkParser`). |
| `thinking_budget` early-close guidance, reasoning-loop guard, `post_thinking` sampling, `preserve_thinking` behavior | **Not ported.** Some fields are accepted/passed as template hints only. |
| mirostat, typical_p, tfs_z, dynatemp, xtc, DRY, dynamic temperature, `top_n_sigma` | **Not ported.** |
| `n > 1`, `best_of` | Rejected with `400`; one completion per request. |
| Assistant prefill (Chat Completions trailing assistant, Anthropic prefill) | Anthropic final text-only assistant message is treated as prefill; Chat Completions prefill is not special-cased. |
| Tool-call parsing (Qwen `<tool_call>` markup, malformed recovery, code-fence handling, streaming tool deltas) | **Partially ported.** `crates/loki-serve/src/tools.rs` parses `<tool_call>` blocks containing one or more `{"name","arguments"}` JSON objects (compact/pretty JSON, nested braces, escaped quotes, multiple blocks; malformed blocks stay literal text) into OpenAI `message.tool_calls` + `finish_reason:"tool_calls"` (stream `delta.tool_calls`) and Anthropic `tool_use` blocks with `input` objects + `stop_reason:"tool_use"` (stream `content_block_start`/`input_json_delta`/`content_block_stop`). Enabled only when `tools` are present and `tool_choice != "none"`. Streaming emits text live but holds tool blocks and emits arguments in one delta at finish; streamed remaining text matches non-stream whitespace (interior whitespace around stripped blocks preserved, outer whitespace trimmed when calls are found, malformed blocks literal). Close-tag scanning is string/escape aware and incremental/linear. **Not ported:** bare JSON without tags, Llama-3 `python_tag`/Mistral `[TOOL_CALLS]` formats, code-fence-wrapped JSON, per-token argument delta streaming. |
| Grammar/tool-constraint enforcement on `tool_choice` | **Not ported.** `tool_choice: "none"` disables tool-call parsing; otherwise `tool_choice` is passed to the template as a hint but does not constrain generation. JSON `response_format` constraints are implemented separately in the engine/serve (and constrained requests reject `tools`). |

### Tokenizer & chat templates

| Upstream feature | Loki status |
|---|---|
| GGUF tokenizer metadata (`tokenizer.ggml.*`) | Implemented for `gpt2` (BPE) and `llama` (SentencePiece). |
| GPT-2 byte-level BPE with merges | Implemented. |
| Pre-tokenizer patterns | Embedded regexes chosen by `tokenizer.ggml.pre`: GPT-2, Llama-3, Qwen2/Qwen3. Other custom pre-tokenizers fall back to GPT-2 pattern. |
| SentencePiece (UGM) tokenization | Implemented for llama-style SPM (merge/score ranking, byte-fallback tokens, added-space prefix). |
| Streaming decode with split UTF-8 | Implemented. |
| Jinja chat templates | Implemented via minijinja (`raise_exception`, `strftime_now`; `tojson` via a custom Python-`json.dumps`-compatible filter registered for all templates: `ensure_ascii`, `indent` with Python bool-as-int semantics, `separators`, `sort_keys`, insertion-order keys via minijinja `preserve_order`, literal `<>&'` with no HTML escaping; no-argument defaults are `ensure_ascii=true` and Python separators for non-MiniMax templates, while MiniMax-M3 templates use the reference bare default `ensure_ascii=false` (explicit kwargs win for both), pinned by regression tests — the shared kwargs filter is required because the embedded `mimo2`/MiniMax templates call `tojson(ensure_ascii=False)`, which minijinja's builtin rejects; see `docs/MIMO2_CPU.md` and `docs/MINIMAX_M3_CPU.md`). The serve layer retries failed renders when the error is a missing `.strip()`/`.lstrip()`/`.rstrip()` method by rewriting supported calls (no argument or one literal `'\n'`, `"\n"`, `' '`, or `" "` argument) outside string literals and `{# ... #}` comments to `trim` (`trim` is stronger than Python's exact strip, and both ends for `lstrip`/`rstrip`; needed for Qwen3 tool-history templates). Other argument/method forms and unsupported Jinja/Python methods still fail with a `Template` error. |
| ChatML fallback when no template | Implemented. |
| Tool templates (`tools`, `tool_choice` variables) | `tools` is passed to the template; `tool_choice` is not interpreted by the engine (serve disables call parsing for `"none"`). Generated `<tool_call>` markup is parsed by the serve layer into OpenAI/Anthropic tool-call structures. |

### Server endpoints

Implemented (see `loki-serve/src/lib.rs` for routing):

- `GET /health`, `GET /props`, `GET /metrics`, `GET /slots`, `GET /stats`, `GET /v1/load`
- `POST /slots/{id}?action=save|restore|erase` (manual slot KV snapshot save/restore/erase under
  `--slot-save-path`; optional `{"filename": "name.lokikv"}` JSON body or `filename` query parameter,
  default `slot-<id>.lokikv`; sanitized single relative filename; `200` JSON with slot/tokens/bytes,
  `400` invalid filename/snapshot/action or missing save path, `404` unknown slot/missing file,
  `409 slot_busy` for a request-owned slot or `409 slot_cache_empty` (a draining autosave slot is
  not immediately 409: save waits for its pending autosave, restore/erase supersede/cancel-or-wait,
  but a woken waiter can still return `409 slot_busy` if another request claims the slot first);
  see README/PORTING cache rows for snapshot format and compatibility)
- `POST /v1/cache/clear` (serialized with request admission, runs on `spawn_blocking`, enters a clearing epoch, cancels queued / waits for in-flight background autosaves, then removes auto-persist files when `--prompt-cache-dir` is configured)
- `GET /v1/models`, `GET /v1/models/{id}`, `GET /v1/models/{id}/residency`
- `POST /v1/chat/completions` (JSON + SSE; `stream_options.include_usage`; reasoning_content; `logprobs`/`top_logprobs`, `logit_bias`, `response_format` `text`/`json_object`/`json_schema` subset)
- `POST /v1/completions` (JSON + SSE; `echo`; stop; legacy `logprobs`, `logit_bias`; `stream_options.include_usage`)
- `POST /completion`, `POST /completions` (llama.cpp shape; string/token/mixed prompt; JSON + SSE)
- `POST /v1/messages` (Anthropic JSON + SSE with thinking/text blocks; stop sequences)
- `POST /v1/messages/count_tokens`
- `POST /tokenize`, `POST /detokenize` (`with_pieces`, `parse_special`, `add_special`)
- `POST /apply-template`
- Doubled `/v1/v1/...` aliases for `/v1/chat/completions`, `/v1/completions`, `/v1/models`,
  `/v1/models/{id}`, `/v1/load`, `/v1/cache/clear`, `/v1/messages`, `/v1/messages/count_tokens`,
  and `/v1/apply-template`.

Middleware behavior:

- Readiness gate before model load: every request gets `503` with `Retry-After: 2`; OpenAI-shape
  `{"error":{"type":"service_unavailable","code":"model_loading",...}}` or Anthropic error envelope
  on paths containing `/v1/messages`. After a load failure the code is `model_load_failed` and the
  server process exits with an error.
- Optional API key via `--api-key`; accepts `Authorization: Bearer <key>` or `x-api-key: <key>`;
  `/health` stays unauthenticated; `OPTIONS` returns `204`.
- `x-request-id` on all responses; `request-id` additionally on Anthropic paths and errors.

Not implemented server features:

- `/v1/responses*`, `/v1/rerank`, `/rerank`, `/v1/systemone`, `/v1/decisions`, `/v1/answer_now`.
- Router `/models` lifecycle and `/models/sse`.
- Anthropic SSE `ping` events (Loki emits standard SSE keep-alive comments every 5 seconds).
- Usage-chunk shape options, `response_fields`, `return_progress`.
- CORS headers (no browser WebUI); `OPTIONS` only returns `204`.
- Request queueing/overload `429/529` (single serialized lane; requests wait on the mutex).

### CLI & tooling

Implemented: `loki run`, `loki serve`, `loki download`, `loki models`, `loki devices`,
`loki info`, `loki tokenize`, `loki chat`, `loki bench` (raw prompt or `--messages`/`--system`
chat mode, `--json`), `loki inspect` and `loki convert` (both accept split GGUF shard paths and
shard directories; convert merges them into one GGUF), `loki quantize <model> --to <type|recipe>
[--fallback <type>] [--output PATH] [--force]` (also accepts split GGUF inputs, writing a single
GGUF); global `--device auto|cpu|gpu`, `--gpu-weights auto|f16|f32|q8_0`, `--gpu-layers N|auto`,
`--kv-type f16|int8`, `--vram-budget-mib MIB`, `--speculative off|auto|prompt|draft`,
`--draft-model <path|id>`, `--draft-max N` (plus `LOKI_DEVICE`, `LOKI_GPU_ADAPTER`, `LOKI_GPU_WEIGHTS`,
`LOKI_GPU_LAYERS`, `LOKI_KV_TYPE`, `LOKI_VRAM_BUDGET_MIB`, `LOKI_SPECULATIVE`, `LOKI_DRAFT_MODEL`,
`LOKI_DRAFT_MAX`). Global paged-KV flags `--kv-page-dir DIR` (`LOKI_KV_PAGE_DIR`), `--kv-pool-mib MIB` (`LOKI_KV_POOL_MIB`, >0) and `--kv-page-kib KIB` (`LOKI_KV_PAGE_KIB`, default 64, 4..=16384) work for `run`/`chat`/`bench`/`serve` (before or after the subcommand); CPU/`--gpu-layers 0` paging errors and `--device auto` never falls back to CPU when paging is requested. `loki serve` also accepts `--prompt-cache-dir DIR` (`LOKI_PROMPT_CACHE_DIR`) for
automatic per-slot prompt KV persistence across restarts and `--slot-save-path DIR`
(`LOKI_SLOT_SAVE_PATH`) for manual `/slots/{id}` save/restore snapshots; both are serve-only flags
and the startup log prints configured directories. The pure-Rust planner in `loki-engine/src/planner.rs` estimates GPU weights per
format (aligned buffers), aux vectors, per-slot KV for the GPU layers, decode/batch scratch and 10%
headroom; labels report the chosen layer count and breakdown. The estimate does not include the
shared multi-row activation arena/logits staging scratch allocated when full-GPU multi-slot batched
decode is active. `--gpu-layers auto` with `Device::Gpu`
and 0 fitting layers errors; `Device::Auto` falls back to CPU with a planner label. Speculative flags
are resolved only for `run`/`serve`/`chat`/`bench` (`--draft-model` accepts a path, catalog id, or file
name in `--models-dir`; the default `--speculative off` leaves decoding unchanged).

Other CLI/options not provided: launch files, `--spec`, `--kv-dtype`
(Loki has `--kv-type f16|int8` instead), `--vision`,
`--reasoning-loop`, `--thinking-budget`, `--structured-output` (Loki exposes JSON-object/JSON-schema
constraints only via OpenAI `/v1/chat/completions` `response_format`), `--disk-kv-path` (Loki's GPU KV paging flags are `--kv-page-dir`/`--kv-pool-mib`/`--kv-page-kib`, not an expert/CPU disk-KV path),
`--host-cache-mib`, `--devices`, `--tensor-split`, `--flash-attn`, `--memory-plan`, `--metrics`
toggles (Loki's GPU flags are `--device`, `--gpu-weights auto|f16|f32|q8_0`, `--gpu-layers N|auto`,
`--kv-type f16|int8`, `--vram-budget-mib MIB`), WebUI flags,
config file loading, and external model conversion/imatrix tooling (Loki has `loki quantize` with
single-target types and heuristic mixed recipes/fallback).

## Qwen4exp (`qwen4exp`) CPU backend

- **Implemented:** `Qwen4ExpConfig::from_gguf` + `validate_tensors` (required
  geometry/schedule/tokenizer metadata with optional auxiliary/split keys ignored and unknown
  `qwen4exp.*` keys rejected, derived n-gram hash constants, exact 912-tensor names/shapes/types
  with checked full-file byte-range validation and 30/10/1 layer schedule),
  a CPU runner with 4-stream hyper-connections, gated-delta-rule layers (convolution, gating,
  delta recurrence, gated RMSNorm), indexed sparse attention (partial RoPE, per-head norms,
  compression-block pooling, top-512 block selection, f32 KV cache), 16-head n-gram PLE lookup
  and injection, 256-expert top-8 + shared MoE, and the output head. `loki info` reports a
  `qwen4exp` summary, `file_bytes` and the actual `f32` KV type (serve `/props` follows);
  `loki run`/`serve` use the normal engine paths with the `qwen4` pre-tokenizer and native chat
  rendering (thinking off/on, roles, reasoning, tools, and template-compatible JSON spacing,
  key order and UTF-8 literals).
- **Measured parity:** France prompt (`--no-thinking`) generates `Paris` and stops on token
  248,046, matching the reference `Paris<|im_end|>` output; the rendered prompt tokenizes to the
  reference count of 35 tokens. The Eiffel 64-token greedy run matches the reference for the
  first 15 tokens and then diverges at a near-tie (chosen token log-probability -0.9156 vs
  runner-up -1.0273, 0.1117 nats); the reduced-precision reference itself changes token choice
  under its int8-KV/fp16-GDN variants, and the CPU f32 path's first divergent token matches the
  int8-KV reference's choice for 22 initial tokens. No bit-exact full-64-token claim is made.
- **Measured CPU throughput:** ~0.3 s load, ~7 tok/s warm prefill and ~8.8–9.4 tok/s warm
  decode on the development machine (single slot, sequential prefill, f32 state); cold OS file
  cache runs are ~0.5–1 tok/s. Details in [docs/QWEN4EXP_CPU.md](QWEN4EXP_CPU.md).
- **Deferred / rejected:** GPU/hybrid execution and WGSL kernels (including explicit
  `--gpu-layers all|auto|N>0` on CLI/serve commands while the implicit CLI/EngineOptions default
  stays inert), MTP/nextn drafting/execution, paged KV, slot snapshots/persistent
  prompt caches, int8 KV, vision; CPU speculative decoding (prompt-lookup / draft GGUF) is
  supported while GPU/hybrid falls back to standard decode. The nextn block 40 tensors are validated but not executed.

## Muse-Glimmer (`muse-glimmer`) CPU + GPU/hybrid backend

- **Implemented:** `MuseGlimmerConfig::from_gguf` + `validate_tensors` (14 required
  `muse-glimmer.*` keys plus `general.architecture`/`general.type` and tokenizer keys, unknown
  `muse-glimmer.*` rejected, `general.*`/`atomic.*`/`quantize.*` ignored, exact
  `3 + 14 * layer` tensor inventory for 52 layers = 731 tensors with F32 norms and supported
  quantized matrix types, full checked byte ranges) and a f32 CPU runner (weightless embedding
  RMSNorm; per-layer centered pre-attention norm, Q/K/V projections, per-head 3.87/1.0 QK norm,
  interleaved RoPE on sliding layers, full-attention NoPE layers, GQA f32 softmax attention over
  sliding window 2,048 or full context, sigmoid gate before output projection, post-attention
  norm eps 1e-8, SwiGLU MLP, post-FFN norm eps 1e-8, untied head with logit multiplier
  0.1961161345243454 and `20*tanh` softcap). `loki info` reports a `muse_glimmer` geometry
  summary and actual `f32` KV type; backend label is `cpu (muse-glimmer)` on the unchanged CPU
  path and `gpu (muse-glimmer, ...)`/`hybrid (muse-glimmer, ...)` on the wgpu path.
- **State:** one `SlotState` per slot with f32 KV (`[layer][pos][kv_head*head_dim]`), sliding
  rings of `min(capacity, 2048+64)` rows and full tables of `capacity` rows; ~369 MiB at 8,192
  context, ~3.41 GiB at 131,072, ~26.2 GiB at 1,048,576. Rewind keeps full rows and accepts only
  sliding rewinds whose needed window is still retained, measured from a high-water mark that
  never regresses on rewind (chained/partial rewinds cannot read stale ring rows); refused far
  rewinds reset the runner and `Engine::generate` falls back to a full prefill (`reused = 0`).
  Snapshots/persistence are unsupported and rejected clearly.
- **Tokenizer/chat:** `llama4` (GPT-4o/o200k) pre-tokenizer routing with `gpt-4o`/`kanana2`/
  `talkie` aliases, BOS-literal dedup in `encode_raw`, EOS 200001 + EOT 200008 stop ids (EOM
  200007 not stopping), native `render_muse_glimmer_template` reproducing the embedded 290-line
  template byte-for-byte for template-valid inputs (system rewrite, effort mapping 8/32/256/512;
  Loki extensions for `minimal`/`max` aliases and no-thinking strength 8 with closed empty
  `to=self` message are applied before rendering because the template rejects or does not define
  them; JSON-string tool-call arguments are normalized to mappings, non-array namespace `tools`
  and invalid/non-object argument strings raise template errors; user timestamp strings,
  assistant reasoning/content/recipients/end_turn, ATEM tool calls, tool results by id/name,
  tool/namespace definitions with deferral modes, empty schemas, `response_format` JSON schema,
  escaping; non-string datetime timestamps are not representable and absent names render empty).
- **Measured on the complete IQ4_XS artifact (15,218,454,464 bytes):** `loki
  inspect --json` 1.37 s, 731 tensors / IQ4_XS 365 + Q5_K 52 + Q6_K 1 + F32 313,
  loadable; `loki info` 1.66 s (runner load 0.38–0.53 s in release tests),
  `kv_cache_bytes` 386,793,472 (f32, default 8,192 context); 823-char France chat
  prompt renders and tokenizes to 166 ids matching the offline reference
  tokenizer; greedy 8 tokens (512 context) `[328, 19669, 200023, 2991, 1657, 328,
  3168, 38]` = `" to=selfWe need to answer:"` (specials skipped; reasoning turn
  start; raw engine/CLI path), 63.94 s first run (166-token prefill + 7
  decode forwards), 2.89 s cached rerun, 3.167 tok/s decode stat, deterministic
  across reruns, 4-token prefill vs token-by-token bitwise identical; raw CLI
  `loki run --prompt "What is the capital of France? ..."` (15-token prefill,
  8-token budget) 5.89 s prefill / 1.85 s decode (3.78 tok/s), finishes on stop
  and outputs `Paris` after the raw ATEM prefix. No independent full-model logit
  oracle was available locally; synthetic HF oracle parity, tokenizer and chat
  goldens are exact. Details in [docs/MUSE_GLIMMER_CPU.md](MUSE_GLIMMER_CPU.md).
- **GPU/hybrid (implemented):** `crates/loki-engine/src/muse_glimmer/gpu.rs` +
  `crates/loki-engine/src/shaders/muse_{gemv,embed,rmsnorm,qk_norm,rope,kv_store,attn,elem}.wgsl`
  implement dense GEMVs over raw F32/IQ4_XS/Q5_K/Q6_K weights (Q/K/V and gate/up fused when
  storage types match), embedding/norms/per-head QK norm, interleaved RoPE on sliding layers
  only, f32 full/sliding-ring GQA attention, gate/SwiGLU/residual epilogues and full-GPU final
  norm + untied head + scale/softcap. A prefix-hybrid runner (`--gpu-layers N` = GPU layers
  `0..N` + CPU tail with its own tail-layer KV) and an automatic planner (`--gpu-layers
  all|auto`, default 14,336 MiB budget, 10% headroom, weights + aux + KV × slots + scratch;
  `--vram-budget-mib`, validated per-buffer matrix/fused/head limit and card-mismatch OOM errors
  with auto-plan reduced-prefix retry; bounded 256 MiB upload flushes; error scopes around
  shared/per-slot/forward GPU work; `ModelInfo.offload = None`) place the largest fitting GPU
  prefix; CPU fallback for `--device auto` happens only when no adapter is available.
  `ModelInfo.muse_glimmer.gpu` and `/props` report backend `gpu`/`hybrid`, layer split, slots,
  KV/scratch/aux, budget and op lists; `kv_cache_bytes_at` is the exact GPU+CPU per-slot KB
  formula. Synthetic F32/quantized parity tests assert `< 1e-4` (measured ~5.9e-7 F32 /
  ~2.2e-6 quantized; odd-row + multi-block embed/head fixtures); real IQ4_XS RTX 4080 release runs (single
  runs) measured 50/52 GPU layers default (~12.65 GiB weights), decode ~11.8-12.3 tok/s cold /
  ~7.8-12.7 tok/s warm cached rerun, chat prompt 16.2-17.6 tok/s with exact CPU/GPU greedy tokens; see
  [docs/MUSE_GLIMMER_GPU.md](MUSE_GLIMMER_GPU.md).
- **Deferred / rejected:** batched prompt prefill/GEMM, vision `mmproj`, DFlash2
  drafting/speculation, paged KV, snapshots/persistent prompt caches, int8/F16 KV, speculative
  verification, HF SafeTensors/PyTorch mapping/conversion for `muse_glimmer`, and raw
  CLI/engine ATEM output parsing (serve-side ATEM output parsing is implemented). Details and
  verification in
  [docs/MUSE_GLIMMER_CPU.md](MUSE_GLIMMER_CPU.md) and
  [docs/MUSE_GLIMMER_GPU.md](MUSE_GLIMMER_GPU.md).

## Mimo2 (`mimo2`) CPU + GPU/hybrid backend

- **GPU/hybrid (implemented):** `crates/loki-engine/src/mimo2/gpu.rs` +
  `crates/loki-engine/src/shaders/mimo2_*.wgsl` implement the full 48-layer GPU forward
  (embeddings, raw Q8_0/F32 GEMV, RMSNorm, partial RoPE, V scaling, GPU f32 KV caches/rings,
  full/SWA GQA attention with sinks, dense SwiGLU FFN, router matvec + GPU top-8 selection
  `mimo2_route.wgsl`, raw Q3_K gate/up + Q4_K/Q5_K down expert kernels over an active wave
  buffer, output head), a prefix-hybrid mode (`--gpu-layers N` = first N GPU layers + CPU tail),
  fused RoPE+KV store (`mimo2_rope_kv.wgsl`), and batched chunked prompt prefill (default
  16-token chunks, `Mimo2GpuOptions::prefill_chunk` 1..=32; batched GEMV/attention/SwiGLU/
  embedding/combine kernels, causal masks, SWA chunk-temp K/V committed to rings after
  attention, grouped raw-expert token waves over union-of-experts active buffer; sequential
  fallback for F32-expert fixtures, chunk 1, or tight budget/binding limits). Non-expert
  weights are uploaded to VRAM (~6.5 GB reference); routed experts use a sharded VRAM LRU cache
  (roughly 379 slots / ~4690 MiB by default at ctx 128 within a 12288 MiB budget with 10%
  headroom after the doubled 16-slot active wave and batch scratch reservation; previously 388
  slots / 4801 MiB), an explicit host-RAM packed-expert LRU cache (`--host-expert-cache-mib`,
  default min(32 GiB, physical RAM / 8), fallible heap slots, background read-ahead worker) with parallel host mmap
  staging fallback; `ModelInfo.mimo2_gpu` reports layout, host cache and effective
  `prefill_chunk`. Options: `--device gpu|auto`, `--gpu-layers all|auto|N|0`,
  `--vram-budget-mib`, `--moe-expert-cache-mib`, `--host-expert-cache-mib`,
  `--mimo2-prefill-chunk N`, `--moe-expert-format auto|raw`, `--moe-fast-path auto|off`
  (other architectures reject the two mimo2-only options); packed formats, int8 KV,
  MTP/NextN execution, paged KV, snapshots/vision remain rejected; CPU speculative decoding
  (prompt-lookup / draft GGUF) is supported and GPU/hybrid falls back to standard decode. Parity: synthetic GPU vs CPU
  2.68e-7 (tiny F32) / 4.47e-8 (quantized) max abs logits with bit-identical repeats; batched
  prefill vs sequential GPU 1.49e-8 (CPU 2.98e-8; hybrid batch 0.0; F32-dense batch 7.45e-9)
  across 24-token multi-chunk ring-wrap/rewind tests; GPU route selection ties/bias parity and
  host cache bit-exact hit/LRU/prefetch tests; real single-token GPU vs CPU cosine
  0.9999999995 (max diff 7.95e-4); greedy France returned `Paris` on full GPU, auto layers and
  hybrid 47. Previous-pass RTX 4080 measurements on the 151.6 GB file (not re-run in pass 2
  because the checkpoint was externally removed): load 3.3-9.5 s, 21-token prompt prefill
  15.5-19.8 s warm / 33-44 s first-touch, decode CLI ~1.0 tok/s (`--ignore-eos --max-tokens 5`)
  and 0.55-0.95 s/token in warm loops vs the recorded CPU 136.9 s cold prefill / ~0.2 tok/s.
  Pass-2 synthetic 32-token microbench: release test binary sequential 14.45 ms (2,215 tok/s)
  vs batched-16 1.95 ms (16,430 tok/s) = 7.42x (debug test binary 7.6-8.1x; max logit diff
  1.49e-8). Full coverage, option validation, limits and
  measurement labels: [docs/MIMO2_GPU.md](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/MIMO2_GPU.md).
- **Pass-2 verification (merged master `e09a119`, branch `feat/mimo2-gpu-perf`):** `cargo fmt
  --all -- --check` clean; `cargo check --workspace --all-targets` and `cargo check -p
  loki-engine --features fixtures --all-targets` zero warnings; `cargo check -p loki-engine
  --no-default-features --all-targets` zero warnings; `cargo test --workspace` = **990
  unit/integration + 2 doctests = 992 passed, 0 failed, 2 ignored helpers** (RTX 4080 zero GPU
  skips); no-adapter run passes the same 992 with 139 skip lines; release `loki-cli` +
  `loki-engine --features fixtures --examples` builds succeed; dense/paged RTX regression
  hashes unchanged (`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` /
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`).
- **Implemented (CPU):** `Mimo2Config::from_gguf` + `validate_tensors` (32 required keys: 22 `mimo2.*`
  architecture keys, 8 tokenizer keys, `general.architecture`/`general.type`; optional
  `general.name`/`file_type`/`quantization_version` and optional
  `tokenizer.ggml.add_bos_token`/`add_eos_token` defaulting to false; `caliper.*`/sampling/split
  keys ignored; unknown `mimo2.*` keys rejected; GGUF-authoritative epsilon 1e-6 and full RoPE
  theta 1e7 documented against older published 1e-5/5e6 config defaults; exact 51-block schedule
  9 full-attention {0,5,11,17,23,29,35,41,47} + 42 sliding blocks including NextN 48..50, KV
  heads 4/8, dense blocks {0,48,49,50}, MoE 1..47; derived 508-tensor inventory with
  `validate_tensor_directory` for header-only checks and checked full-file byte ranges in
  `validate_tensors`, gate/up expert shared type per block and supported block-aligned matrix
  types), a CPU runner with RMSNorm, fused QKV projection (`[Q|K|V]` contiguous rows), partial
  64-dim split-half RoPE (theta 1e7/1e4), value scale 0.707 applied to V before caching, GQA
  attention with raw attention sinks on sliding layers, f32 full KV caches + fixed 129-row
  sliding rings (`swa_prev = 128` previous tokens + query), dense SwiGLU block 0 and
  sigmoid+bias top-8 MoE with unbiased normalized weights and ascending expert accumulation,
  final norm + untied output head. NextN blocks are validated and their norm vectors loaded but
  never executed (`ModelInfo.warnings` notes this; no NextN state is allocated). `loki info`
  reports `ModelInfo.mimo2`, `file_bytes` and the actual `f32` KV type (serve `/props` follows),
  backend label `cpu (mimo2)`; `loki inspect` marks `mimo2` loadable; `Mimo2Runner::kv_type()`
  returns the truthful internal `KvCacheType::F32` variant (not accepted by `--kv-type`;
  dense/GPU paths reject it) and `Mimo2Runner::new` validates hand-built configs (positive
  dimensions, KV heads dividing query heads, even rotary span <= head dim, matching ring span,
  expert counts, finite eps/value scale). Hot-loop tensor names are precomputed and scratch
  buffers/attention score buffers reused across layers/tokens.
- **Chat/tokenizer:** existing `qwen2` pre-tokenizer + GPT-2 BPE; the embedded template renders
  via minijinja with a custom Python-compatible `tojson` filter registered globally for all
  templates (`ensure_ascii`, `indent` with Python bool-as-int semantics and none/undefined
  compact, `separators`, `sort_keys`; insertion-order keys via minijinja `preserve_order`;
  literal UTF-8 and no HTML escaping for `ensure_ascii=false`; lowercase `\uXXXX`/surrogates for
  true; no-argument defaults `ensure_ascii=false` and Python separators; explicit kwargs win; pinned
  by regression tests).
  Golden renders and exact token ids match: France 19, France thinking-off 21, tools 92,
  assistant history 36. `ThinkParser` handles the `<think></think>` template forms.
- **Parity evidence:** committed tiny fp32 reference golden (2 layers full dense + sliding MoE
  with sinks and non-zero router bias, 8 tokens crossing the 5-row ring) matches all positions at
  max abs logit error 2.38e-7 with matching argmax; batch prefill equals token-by-token forward
  bit-for-bit; quantized synthetic geometry exercises Q8_0/Q3_K/Q4_K/Q5_K paths against a
  dequantized F32 twin (max abs logit diff 0, identical argmax) and an independent test-local f64
  expert-slicing reference (hidden 512 / expert width 256; all four experts perturbed in both
  layers and re-matched). `GgufFile::open_header_only` + `Mimo2Config::validate_tensor_directory`
  power an env-gated header-only real test (`LOKI_MIMO2_MODEL` may point at the final file or a
  header-complete `.incomplete` download) asserting the raw 22-key metadata values, 508-tensor
  directory (Q8_0 119 / F32 248 / Q3_K 94 / Q4_K 45 / Q5_K 2), real tokenizer/chat goldens and
  option rejection; complete-file tests additionally require the exact 151,608,437,152-byte file
  (Engine load, summary, 8-token greedy France run asserting the answer contains `Paris` with
  first-token top-k logged). No real-checkpoint throughput is claimed. Details in
  [docs/MIMO2_CPU.md](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/MIMO2_CPU.md).
- **Deferred / rejected:** GPU/hybrid execution and WGSL kernels (including explicit
  `--gpu-layers all|auto|N>0` on CLI/serve commands), NextN/MTP execution, paged KV, slot
  snapshots/persistent prompt caches, int8 KV, MoE expert
  cache/format/fast-path options, VRAM budget, non-default GPU weight formats, vision/audio input
  and Hugging Face/SafeTensors conversion (`loki convert` keeps rejecting GGUF inputs). CPU
  speculative decoding (prompt-lookup / draft GGUF) is supported.

## GLM5-next (`glm5-next`) CPU + wgpu hybrid GPU backends

- **Implemented:** `Glm5NextConfig::from_gguf` + `validate_tensors` (41 required
  `glm5-next.*` geometry keys, 12 tokenizer keys, optional general/quantizer keys validated when
  present, unknown `glm5-next.*` keys rejected; `block_count = 45 + nextn_predict_layers` accepts
  the reference 46-block layout with block 45 or a text-only 45-block conversion with
  `nextn_predict_layers = 0` and 45-entry KV/clamp tables, exact 1,412-tensor inventory or 1,383
  without block 45 with split-aware byte-range validation), split GGUF loading through the shared
  `GgufFile` view, a CPU runner with 4-stream mHC hyper-connections (unweighted input RMSNorm,
  24-value projection, 20-pass Sinkhorn, collapse/combine), KDA layers (causal depthwise conv
  kernel 4 over `q|k|v`, L2 norm + query scale, bounded forget gate, delta-rule state, gated
  RMSNorm + output gate), NoPE MLA layers with absorbed attention, the DSA indexer (LayerNorm
  keys, 4-token learned key pooling, top-512 groups, always-selected unfinished tail, dense
  through 2,048 tokens), dense clamped SwiGLU layers 0-2, 288-expert top-8 sigmoid MoE + one
  shared expert for layers 3-44, and the output head. The optional NextN/MTP block 45 (29 tensors)
  is validated but not executed and reported in `ModelInfo.warnings`. `loki info` reports the
  `glm5_next` summary, backend `cpu (glm5-next)` and actual `f32` KV type
  (`Glm5NextRunner::kv_type()` returns `KvCacheType::F32`), plus `file_bytes`; `loki inspect`
  reports the real split checkpoint as loadable; `glm4` pre-tokenizer, native chat rendering
  (reasoning effort, `clear_thinking`, tools, tool-call history reordering; Jinja-rendered-string
  tool-call id comparisons and template-like errors for truthy non-object `function`/missing
  names), thinking-aware streaming parser (starts inside the open reasoning block for chat
  generation prompts) and stop ids 154,820/154,827/154,829 are wired into engine/CLI/serve.
- **Parity and verification:** operator goldens generated from reference PyTorch formulas for
  every kernel (mHC, KDA, indexer, MoE routing/clamp, MLA absorption vs explicit float64
  expansion), and a 4-layer tiny end-to-end fixture (KDA dense + KDA MoE + MLA/indexer MoE, 10
  tokens exercising dense/sparse/tail selection) whose per-position logits and 4 greedy steps
  match the reference model within 1e-4, including a 2-shard split GGUF copy. **Independent
  real-weight parity** (env-gated `glm5_real_weight_parity` + pinned
  `tests/fixtures/glm5_next/real_weight_parity.json`) loads real UD-Q3_K_XL dequantized shard
  weights and compares against PyTorch/transformers 5.27.1 reference math: layer-0 mHC attention
  and layer-3 FFN projection/base/scale (max abs 8.94e-8 / 3.58e-7), KDA layer 0 four-token
  conv/decay/delta/gated-norm outputs (max abs 6.52e-9), MLA layer 3 q/kv LoRA norms and
  `attn_k_b`/`attn_v_b` transpose/absorption outputs (max abs 1.88e-6), sparse indexer on real
  layer-3 weights with `top_k = 8` over 12 tokens (12/12 attended-position sets match; position
  11 selects `[0..7]` and drops the third group), MoE layer 3 real router logits/top-8 weights
  plus the 8 selected real experts and shared expert (router max abs 1.61e-6; MoE output 2.57e-7),
  dense layer-0 clamped MLP (8.35e-7), final RMSNorm (4.77e-7) and full 154,880-vocab output head
  (logit max abs 8.58e-6, rel L2 5.3e-7, top-20 token ids identical). All layout assumptions
  (conv tap order, `ssm_a` sign, k/v projection transposes, expert-major rows, mHC split) were
  confirmed; no runner layout fix was needed. Real-checkpoint structural tests (`LOKI_GLM5_MODEL`)
  validate the 137.4 GiB split set (1,412 tensors, exact dtype histogram, config/tensor
  validation, real tokenizer ids, 15 chat goldens, engine load, deferred-option rejection) and
  the strengthened raw forward smoke (`LOKI_GLM5_RUN_SMOKE=1`) asserts verified greedy token ids
  and top-k logits instead of non-empty output.
- **`[gMASK]` diagnosis:** raw prompt `"Hi"` tokenizes to one token `[13041]` without the
  model's chat start markers and the model's top-1 prediction is `[gMASK]` (154,822, logprob
  -0.000108, p=0.999892) over `" of"` (315, -15.709) and `" in"` (304, -15.978). This is genuine
  behavior for a prompt missing the `[gMASK]<sop>` start prefix (the model predicts the missing
  start marker), not a layout/norm/tokenizer bug. Prefixing `[gMASK]` gives top-1 `","` (11,
  -2.117); the proper R1 chat-template prompt (19 token ids ending `[154828,154841]`) gives
  greedy tokens `[785,1196,374,10156]` = `"The user is asking"` for the first four tokens
  (first-token logprob -0.0535, alternatives `</think>` at -3.054 and `"This"` at -6.177); the
  24-token France chat prompt (`"What is the capital of France? Answer in one word."`) gives the
  same four-token prefix `[785,1196,374,10156]` = `"The user is asking"` (first-token logprob
  -0.0159), i.e. the model enters its reasoning block and the run was truncated at four tokens
  (thinking mode default), not a completed answer. Raw CLI/API prompts should include the
  model's start markers or use chat mode (`--messages`/`--system`); the env-gated smoke pins raw
  `"Hi"` tokens `[154822]`/`[gMASK]` and top-3 `[154822,315,304]`.
- **Measured single-run CPU timings:** release load 0.26-0.28 s; one-token raw prompt forward
  ~6.3-7.3 s warm (23.8 s in one cold diagnostic run); 17-token chat prefill 53.4 s (~3.1 s/token
  average) and a following warm-cache forward ~0.7-1.4 s; 19-token R1 chat prefill 81.9 s in one
  cold diagnostic and 36.3 s in a warm repeat (France 24-token prompt 18.4 s warm), with 4
  generated tokens each; release raw `"Hi"` one-token run 7.29 s prompt forward + 1.38 s decode
  overhead in the shorter chat run. These are single runs on the development machine, not
  steady-state benchmarks; full tables/evidence are in [docs/GLM5_NEXT_CPU.md](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/GLM5_NEXT_CPU.md).
- **wgpu GPU/prefix-hybrid backend (`feat/glm-gpu`):** `crates/loki-engine/src/glm5_next/gpu.rs`
  with self-contained shaders `glm5_gemv.wgsl` (raw `F32`/`Q8_0`/`Q3_K`/`Q4_K`/`Q6_K`/`IQ3_XXS`/
  `IQ4_XS` GEMV, per-head MLA/head projections, rank-batched expert gate+up fused clamped SwiGLU
  and down) and `glm5_ops.wgsl` (embedding, norms, mHC 20-pass Sinkhorn, KDA conv/gate/delta/
  gated-norm, indexer compressor/scores/radix top-k + attended positions, absorbed MLA
  attention, router selection, clamped SwiGLU, MoE combine); universal 32-word dynamic-offset
  uniform arena + 8 storage bindings. Dense weights/aux tables, all compute and exact
  `SlotState::layer_byte_size` per-slot state live in VRAM; routed experts stream from host
  mmap/host-RAM LRU into a rank-8 staging/active buffer with a bounded sharded VRAM expert LRU
  and threaded host prefetch (`--vram-budget-mib`, `--moe-expert-cache-mib`,
  `--host-expert-cache-mib`/`--moe-host-cache-mib`, `--moe-expert-format auto|raw`,
  `--moe-fast-path auto|off`); GPU routing with top-8 index readback per MoE layer;
  `--gpu-layers all|auto|N|0` (first N layers GPU + unchanged CPU tail via
  `Glm5NextCpuTailRunner` allocating only tail-layer state), `ModelInfo.glm5_next.gpu`,
  `ModelInfo.gpu_layers` reporting the real prefix, `gpu`/`hybrid (glm5-next ...)` labels,
  `kv_cache_bytes_at`/state accounting, serve `/props` `glm5_next` (incl. nested `gpu`),
  `ModelInfo.offload = None` (dedicated backend policy), `--device auto` adapter fallback
  (explicit GPU-only flags rejected on CPU fallback). Exact-size per-submit uniform-arena
  allocation under a serialized device lock (no 512 KiB per-batch over-reservation, drains only
  on wrap); RAII validation/OOM error scopes wrap forward/reset/readback/init and roll back to
  position 0 on error. Tests: synthetic tiny F32 GPU/hybrid parity 0.000000, quantized 6-layer
  / 4-MoE-layer raw-block fixture covering all seven types incl. Q6_K/Q8_0/F32 routed experts
  (GPU vs CPU max abs 5.6e-5, hybrid 5.6e-5; VRAM eviction, host-cache hits, two slots sharing
  one context, concurrent wrapped-arena slots, error-scope rollback/retry, CPU tail partial state
  allocation, prefetch-off, rewind, hybrid prefill, exact state sum), budget/capacity/error-
  rollback/planner structural-error tests, non-env GPU option validation + auto-fallback tests,
  serve `/props` synthetic test, six GPU kernel unit tests (Sinkhorn, KDA delta/decay, MLA
  dense/sparse, indexer ties/tails, MoE route ties/bias/extremes, clamped SwiGLU expert
  gate/up), and env-gated real-checkpoint GPU-vs-CPU parity (`LOKI_GLM5_MODEL`; separate hybrid
  binary):
  raw `Hi` token `[154822]`/top-3 `[154822,315,304]`/logprob -0.000108 identical to CPU; R1
  19-token prompt greedy prefix `[785,1196,374,10156]`; hybrid 40-GPU/5-CPU-layer raw `Hi`
  matches the same token/top-3/logprob and exact GPU+CPU state sum. Measured RTX 4080 16 GB
  Vulkan release (ctx 64, 2 GiB host cache, one slot): load 9.7-15.8 s; dense 8.82 GiB + aux
  15.4 MiB + 195 VRAM expert slots/2.87 GiB (135 host slots/1.99 GiB) at the default 12 GiB
  VRAM budget; raw `Hi` 4.5-7.8 s; R1 19-token prompt cold 41-78 s / warm 23-43 s prefill and
  0.74-0.96 tok/s warm decode (0.57-0.65 cold). Arena exact-size/scope fixes did not reach the
  3-10 tok/s target: still bandwidth/expert-streaming-bound at the tested 2 GiB host cache and
  not faster than the CPU page-cache path; no full-GPU-resident claim. Details in
  [docs/GLM5_GPU.md](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/GLM5_GPU.md).
- **Deferred / rejected:** MTP/NextN block 45 execution/drafting, paged KV,
  slot snapshots/persistent prompt caches, int8 KV, packed GPU weight/expert formats, GPU+disk
  expert packs and multimodal inputs; CPU speculative decoding (prompt-lookup / draft GGUF) is
  supported and GPU/hybrid falls back to standard decode; on the CPU path (`--device cpu`/`--gpu-layers 0`) explicit
  GPU layers, `--gpu-layers auto`, GPU budget/cache/format/host-cache options are also rejected
  with `glm5-next:` `UnsupportedFeature` errors. Tool-call arguments accept JSON-object strings
  and missing/null as a documented permissive extension (the template errors); JSON exponent
  formatting can differ from Python (`1e-7` vs `1e-07`).

## Verification

This section records the full verification history.

- Multimodal vision (`feat/vision-multimodal`, base `e4030b1`): added `loki-formats::vision` (`clip`/`mmproj` metadata parsing + strict tensor inventory/type/shape/byte-range validation, unknown `clip.vision.*` rejection, pure-Rust 8-bit PNG decoder + `zune-jpeg` JPEG decode with 32 MiB/16 MP caps, data-URL base64, MiniMax `smart_resize`/bicubic/`1/255` normalize/patchify tests) and `loki-engine::vision` (CPU MiniMax-M3 tower: Conv3d temporal-slice patch embed, pre-LN, 3-axis partial axial RoPE, LayerNorm blocks, streaming O(n)-scratch attention, exact GELU, projector + 2x2 merge; mmap-backed weights consumed via shared quantized dot kernels with no weight materialization; bounds: 4096 patches / 64 MiB activation buffer / 4096 tensors / 8 GiB mmproj). Added `VisionRuntime`, `ModelInfo.vision`, `Engine::generate_with_images`/`generate_text_with_images`, `MinimaxM3Runner::prefill_batch_with_embeddings` embedding-row overrides at image-token positions, uncacheable image-conditioned slots, `EngineOptions.mmproj`, CLI `--mmproj`/`LOKI_MMPROJ` + repeatable `--image` with `U+FFFC` placeholders, `loki inspect` `clip` mmproj `vision` summary/hint, `loki-serve::multimodal` OpenAI `image_url`/`input_image`/`image` + Anthropic base64/url image blocks (data URL or local PNG/JPEG only, remote HTTP(S) rejected, 8-image/64 MiB request cap) wired into `/v1/chat/completions` and `/v1/messages`, `/props` `vision` + `modalities.vision`, and `ModelInfo` summary. Unsupported projector families (`qwen3vl_merger`, `glm5v`, others) and video are inspect-only/deferred with clear errors; coverage/limits in `docs/VISION.md`. Verification: `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets`, `-p loki-engine --features fixtures --all-targets` and `-p loki-engine --no-default-features --all-targets` zero warnings; `cargo test --workspace --offline -- --test-threads=2` **1098 passed, 0 failed, 2 ignored** (1096 unit/integration + 2 `loki-io` doctests; RTX 4080 zero adapter skips; engine lib 552 + 1 ignored, engine integration 145 incl. 8 `vision`, formats 106 [lib 29 incl. 5 vision, convert 4, hf 16, inspect 11, legacy_v3 11, legacy_v3_deepseek 9, safetensors 9, split 7, torch_bin 10], serve 71 [+5 multimodal], CLI 27, gguf 101 + 1 ignored, tokenizer 16, registry 4, io 74 + 2 doctests); `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace --offline -- --test-threads=2 --nocapture` same 1098 pass with **175 skip lines** (baseline 174 + 1 env-gated real-vision skip); release vision test with `LOKI_VISION_MMPROJ` + `LOKI_VISION_PARITY_JSON` (`scripts/vision_parity.py real --grid 1 2 2`) 8/8 passed: real 32-layer `mmproj` projection max abs diff `2.106e-3` against max ref `2.902e2` (relative ~7.3e-6), cosine `1.000000`; synthetic tiny tower F32 golden within 1e-4, F16 within 5e-3, tiny chat-template + `U+FFFC` + PNG end-to-end tokens equal manual runner embedding injection; preprocessing smart_resize/patchify/normalization tests, validation negatives (unsupported projector, missing tensor, shape mismatch, unsupported bias type), oversize/remote/invalid image parsing tests; release `loki-cli` and `loki-engine --features fixtures --examples` builds succeed; dense/paged regression hashes unchanged (`0668393e...` 32-token dense, `6545d742...` 16-token paged == dense); hygiene: no hardcoded local paths in new code/tests (env vars only), README forbidden names 0, MIT/`.gitattributes` intact. One transient pre-existing Windows `slot_cache` concurrent-replace "Access is denied" flake appeared in an intermediate no-adapter run and passed on rerun (module untouched). Remaining: Qwen4/GLM/Muse vision towers, video, vision tower GPU execution, `/v1/messages/count_tokens` with images and llama-compatible completion endpoint images.

- GLM-5.3-Flash wgpu GPU/hybrid backend (`feat/glm-gpu` + audit fixes on merged master `c2bff82`):
  `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets`,
  `cargo check -p loki-engine --features fixtures --all-targets` and
  `cargo check -p loki-engine --no-default-features --all-targets` zero warnings; `cargo test
  --workspace` = **1080 passed, 0 failed, 2 ignored** (1078 unit/integration + 2 `loki-io`
  doctests; RTX 4080 zero adapter skips; engine lib 552 passed + 1 ignored, engine 689 +1
  ignored: 16 deepseek_v41, 16 formats, 12 glm5_next, 6 config, 9 ops, 6 real, 1 real_hybrid,
  27 mimo2, 10 minimaxm3, 21 muse_glimmer, 13 qwen4exp; formats 101, CLI 27, gguf 101 + 1
  ignored, tokenizer 16, registry 4, serve 66, io 74 + 2 doctests);
  `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` passes the same
  1080 with **174 skip lines** (master 162 + 6 GLM-5 GPU kernel unit tests + 4 GPU integration
  tests + 2 env-gated real GPU tests); release `loki-cli` and `loki-engine --features fixtures
  --examples` builds succeed; dense/paged RTX 4080 regression hashes unchanged
  (`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` dense 32-token 296 bytes;
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8` dense/paged 16-token 158
  bytes). Audit fixes: exact-size per-submit uniform-arena allocation under a device-op lock
  with wrap-only drains (no lifetime race / per-batch over-reservation), RAII validation/OOM
  error scopes around init/forward/reset/readback with runner rollback, real-test capacity bug
  fixed, serve `/props` `glm5_next` (+ synthetic test), `ModelInfo.offload = None` policy,
  hybrid CPU-tail state allocated only for `N..45`, planner structural errors preserved, GPU
  option validation + expert-type matrix tests. Env-gated release real tests (`LOKI_GLM5_MODEL`,
  `LOKI_GLM5_RUN_SMOKE=1`, `LOKI_GLM5_GPU_CPU_CHAT=1`): 6 `glm5_next_real` passed (raw `Hi`
  `[154822]`/top-3 `[154822,315,304]`/logprob -0.000108; CPU R1 tokens match
  `[785,1196,374,10156]`; CPU same-session raw Hi 2.23 s / R1 prefill 15.0 s + 1.91 s decode)
  and `glm5_next_real_hybrid` passed (40 GPU + 5 CPU layers load 4.3 s, raw `Hi` 3.73 s,
  snapshot rejection).
  Final full-GPU run: load 15.8 s, raw `Hi` 4.51 s, R1 cold prefill 38.7 s / 4-token decode
  0.771 tok/s, warm prefill 21.2 s / 1.181 tok/s — slower than CPU page-cache path; 3-10 tok/s
  target not reached (expert-streaming/PCIe-bound at 2 GiB host cache); timings and contention
  caveat in `docs/GLM5_GPU.md`. Hygiene: banned project-name matches 0 repo-wide, no hardcoded
  local paths in new code/tests/docs (checkpoint passed only via `LOKI_GLM5_MODEL`).
- Dense GPU small-model speed (`feat/dense-gpu-speed`, merged master `0497988`): single-pass
  decode encoding + next-token command-buffer prefetch in `gpu.rs` (`GpuRunner::encode_decode_cb`,
  `prefetch_cmd`, `write_state` before submit) and warp-per-row 8-rows-per-workgroup decode kernels
  for f16/f32/Q8_0 `matvec`, `qkv_fused`, `gate_up_silu` (one warp per row, 32-lane partials,
  5 shared-memory reduction steps) with `matvec_grid` applied to every decode `Matvec`/`Qkv`/
  `GateUp` step (including vocabulary head, paged/hybrid shared-builder steps and GPU-MoE
  dense/router steps); shader binding/param layouts, per-element arithmetic, embeddings,
  attention, RoPE, RMSNorm, int8 KV, multi-slot `md_*` shaders, batched prefill/verify and MoE
  expert kernels unchanged. Single-pass + prefetch encoding is solo dense decode only; paged KV,
  hybrid, `md_*` and MoE keep per-step/multi-pass encoding, but paged/hybrid/MoE dense/router
  steps use the new 32-lane shaders/grid (only `md_*` and batched prefill/verify retain the old
  256-lane reduction order; future bit-exact comparisons need reduction-order caveats). Perf (RTX 4080
  Vulkan release, shared machine, ctx 512, greedy, 64 tokens, `f16` weights, warm medians over
  two alternating trials × 3 runs after 1 discarded warm-up run per invocation; baseline master
  `e09a119` release binary): SmolLM2-135M **216.2→691.5 tok/s** (3.20×, range 642.9–800.5),
  Qwen2.5-0.5B **188.6→385.5 tok/s** (2.04×, 345.7–404.0), Qwen3-0.6B **145.9→325.1 tok/s**
  (2.23×, 308.1–341.6); separate warm runs reached ~850 / ~450 / ~345 tok/s; merged-tree
  recheck (release, 5 runs, first discarded) medians 845.0 / 449.6 / 369.5 tok/s (ranges
  834.2–857.2 / 420.1–451.9 / 360.4–370.1; first-run shared-GPU outliers 803.8 / 212.0 / 257.1);
  128-token medians
  662.3 / 420.4 / 341.6 tok/s; `q8_0` 64-token medians 714.9 / 477.7 / 436.8 tok/s; 43-token
  prompt prefill warm ~1,020 / ~1,050 / ~810 tok/s (batch prefill path untouched; 5-token
  prompts fixed-overhead dominated ~10–18 ms); CPU path unchanged (shared-desktop run: SmolLM
  ~94–105, Qwen2.5 ~40–45, Qwen3 ~35–39 tok/s). Correctness: dense 32-token stdout SHA-256
  `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` (296 bytes) and
  dense/paged 16-token stdout SHA-256
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8` (158 bytes, byte-identical)
  unchanged; 32-token greedy stdout byte-identical to pre-change master `e09a119` on all three
  models for f16 and q8_0 weights; merged master `0497988` (MiMo2 pass 2 + Qwen4 pass 2).
  Audit fixes folded in: scope docs corrected (single-pass encoding/prefetch is solo dense
  decode only; paged/hybrid/MoE keep per-step encoding, but shared-builder dense/router steps use
  the new 32-lane shaders/grid; only `md_*` and batched prefill/verify keep 256-lane reduction);
  `dispatch_step`/`encode_step` share `resolve_step_pipeline` (paged-KV pipeline selection no
  longer ignored); `encode_decode_cb` documents reliance on wgpu-core per-dispatch tracker
  barriers; prefetch lifecycle documented and `need_logits=false` keeps a pending prefetch;
  `new_test_shared` parameterized over weight format and new
  `dense_gpu_weight_formats_and_row_tails_match_reference` covers F16/F32/Q8_0 with n_vocab=67
  (and n_ff=130 for F16/F32; Q8_0 requires inner widths divisible by 32 so n_ff=128), asserting
  dense-vs-paged bit-exact parity, finite logits within F32/F16/Q8_0 tolerances of a CPU f32
  `Runner` reference, and partial-workgroup row tails; `matvec_grid_maps_every_row_once` asserts
  the exact grid; benchmark script honors prefill run/warmup params, emits per-row prefill
  prompt/token fields, and parses the trailing JSON object. Verification: `cargo fmt --all --
  --check` clean; `cargo check --workspace --all-targets` and `--features fixtures` zero
  warnings; `cargo test --workspace` = **1041 passed, 0 failed, 2 ignored** (1039 unit/integration
  + 2 `loki-io` doctests; RTX 4080 zero GPU skips; `loki-engine` 652 passed + 1 ignored,
  `loki-engine` lib 534 passed + 1 ignored; formats 101, cli 27, gguf 101 + 1 ignored, tokenizer
  16, registry 4, serve 64, io 74 + 2 doctests; per-crate counts in `docs/REFERENCE.md`
  Testing); `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` passes
  the same 1041 with **144 skip lines** (master 143 + new deferred-pack/deferred-GPU-plan test); release `loki-cli`
  and `loki-engine --features fixtures --examples` builds succeed; README/REFERENCE counts and
  `docs/DENSE_GPU_SPEED.md` (methodology, roofline speed target matrix, limits) added;
  behavior-preserving benchmark reproduction script `scripts/bench_dense_gpu.ps1` added;
  dense/paged regression hashes and 28 raw types/2C/autosave/paged KV/multi-format/split facts
  preserved; repo-wide banned-name grep 0 and README/new files free of forbidden names;
  `.gitattributes` unchanged. Limits documented in `docs/DENSE_GPU_SPEED.md`: <=~2B dense
  VRAM-resident can reach 300+ tok/s; dense 7–14B is bandwidth-limited below 300; dense 30–70B
  and >70B are physically impossible at 300 tok/s on the RTX 4080, and 150–200 tok/s for >70B
  is only an aspirational tiny-active MoE case.
- Merge master `bafca31` (DeepSeek-V4.1-Flash `deepseek_v41` on top of `e1903d7`, 922 master tests)
  into `feat/muse-glimmer-cpu` (Muse-Glimmer): conflict resolutions keep both backends and all
  earlier GLM/MiniMax/MiMo2/Muse/DeepSeek features: `generate.rs` 7-tuple `Engine::load` summaries
  `(config, qwen4exp, muse_glimmer, minimaxm3, mimo2, glm5_next, deepseek_summary)` with the
  `Engine::load_with_engram`/`DeepSeekLoadExtras`/`DeepSeekRuntime` paths, all
  `RunnerBackend::{Glm5Next,MuseGlimmer,DeepSeekV41}` arms, `load_backends` Muse branch, f32 KV
  for `qwen4exp`/`muse-glimmer`/`mimo2`/`glm5-next`/`deepseek_v41` and f16 for `minimaxm3`,
  `TokenSink` options and prompt-cache rewind fallback; `chat.rs` keeps Muse dispatch after
  Qwen4/before GLM/MiniMax/generic Jinja, the GLM/Muse native renderers, `RenderedChat`/
  `render_chat_for_generation`, generic `python_method_callback` and arch-aware `tojson`; CLI
  guard includes `qwen4exp|mimo2|minimaxm31_sakura|glm5-next|muse-glimmer|deepseek_v41`; inspect
  allowlist unions `deepseek_v41` + `muse-glimmer`; tokenizer keeps `deepseek-v41` three-stage,
  `llama4` and `glm4` patterns; serve keeps DeepSeek `ServerConfig.deepseek` forwarding plus Muse
  `response_format`/ChatMessage fields; split/legacy-v3/inspect tests and docs union
  split+MiMo2+MiniMax+GLM+DeepSeek+Muse facts. Verification on the merged tree: `cargo fmt --all
  -- --check` clean; `cargo check --workspace --all-targets` and `cargo check -p loki-engine
  --features fixtures --all-targets` zero warnings; `cargo test --workspace` (with
  `LOKI_MUSE_GLIMMER_MODEL` set) = **953 passed, 0 failed, 2 ignored** (951 unit/integration + 2
  `loki-io` doctests; RTX 4080 zero GPU skips); breakdown: `loki-formats` 101, `loki-cli` 25 (16
  lib + 9 `formats_cli`), `loki-engine` 566 passed + 1 ignored (467 lib + 1 ignored helper, 14
  `deepseek_v41`, 15 `formats`, 6 `glm5_next`, 6 `glm5_next_config`, 9 `glm5_next_ops`, 5
  `glm5_next_real`, 15 `mimo2`, 10 `minimaxm3`, 12 `muse_glimmer`, 7 `qwen4exp`), `loki-gguf` 101
  passed + 1 ignored helper (89 lib + 1 `simd_env` + 11 `split`), `loki-tokenizer` 16 (13 lib + 3
  `llama4_pre`), `loki-registry` 4, `loki-serve` 64, `loki-io` 74 + 2 doctests;
  `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` (env unset) passes
  the same 953 tests with **118 skip lines** (96 GPU + 22 env-gated: 6 GLM, 4 MiMo2, 5 Qwen4, 2
  Muse, 2 DeepSeek, 2 legacy-v3, 1 MiniMax-M3); release `loki-cli` + `loki-engine --features
  fixtures --examples` builds succeed; real IQ4_XS release tests with `LOKI_MUSE_GLIMMER_MODEL` +
  `LOKI_MUSE_GLIMMER_CHAT_GREEDY=1` pass 12/12; dense/paged RTX 4080 hashes unchanged
  (`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` /
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`); repo-wide banned-name grep
  0 and README forbidden names 0.
- Merge master `e1903d7` (GLM-5.3-Flash `glm5-next`, MiniMax-M3.1, MiMo2, split GGUF and `.jinja`
  LF enforcement) into `feat/muse-glimmer-cpu` (Muse-Glimmer): conflict resolutions keep the Muse
  backend/audit fixes alongside GLM/MiniMax/MiMo2: `generate.rs` 6-tuple `Engine::load` summaries
  `(config, qwen4exp, muse_glimmer, minimaxm3, mimo2, glm5_next)`, `RunnerBackend::Glm5Next`/
  `MuseGlimmer` arms, load branches for all CPU backends, f32 KV for
  `qwen4exp`/`muse-glimmer`/`mimo2`/`glm5-next` and f16 for `minimaxm3`, `TokenSink::new(...,
  starts_in_reasoning, minimax, ...)`, prompt-cache rewind fallback; `chat.rs` Muse dispatch after
  Qwen4/before GLM/MiniMax/generic Jinja, GLM native renderer, all goldens; CLI CPU-only guard
  includes `qwen4exp|mimo2|minimaxm31_sakura|glm5-next|muse-glimmer`; inspect allowlist unions
  `glm5-next` + `muse-glimmer`; tokenizer keeps `llama4` + `glm4` patterns; split/inspect tests and
  docs union split+MiMo2+MiniMax+GLM+Muse facts. Verification on the merged tree: `cargo fmt --all
  -- --check` clean; `cargo check --workspace --all-targets` and `cargo check -p loki-engine
  --features fixtures --all-targets` zero warnings; `cargo test --workspace` (with
  `LOKI_MUSE_GLIMMER_MODEL` set) = **908 passed, 0 failed, 2 ignored** (906 unit/integration + 2
  `loki-io` doctests; RTX 4080 zero GPU skips); breakdown: `loki-formats` 90, `loki-cli` 23 (14 lib
  + 9 `formats_cli`), `loki-engine` 536 passed + 1 ignored (451 lib + 1 ignored helper, 15
  `formats`, 6 `glm5_next`, 6 `glm5_next_config`, 9 `glm5_next_ops`, 5 `glm5_next_real`, 15
  `mimo2`, 10 `minimaxm3`, 12 `muse_glimmer`, 7 `qwen4exp`), `loki-gguf` 101 passed + 1 ignored
  helper (89 lib + 1 `simd_env` + 11 `split`), `loki-tokenizer` 14 (11 lib + 3 `llama4_pre`),
  `loki-registry` 4, `loki-serve` 64, `loki-io` 74 + 2 doctests;
  `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` (env unset) passes
  the same 908 tests with **116 skip lines** (96 GPU + 20 env-gated: 6 GLM, 4 MiMo2, 5 Qwen4, 2
  Muse, 2 legacy-v3, 1 MiniMax-M3); release `loki-cli` + `loki-engine --features fixtures
  --examples` builds succeed; real IQ4_XS release tests with `LOKI_MUSE_GLIMMER_MODEL` +
  `LOKI_MUSE_GLIMMER_CHAT_GREEDY=1` pass 12/12; dense/paged RTX 4080 hashes unchanged
  (`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` /
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`); repo-wide banned-name grep is 0 and README
  forbidden names are 0.
- Merged GLM-5.3-Flash (`glm5-next`) branch with master `41d779b` (MiniMax-M3.1-Flash
  `minimaxm31_sakura` + `.jinja` CRLF fixture LF enforcement): conflict resolutions keep all GLM
  audit fixes alongside MiniMax/MiMo2/split support: `chat.rs` keeps master's arch-aware shared
  `template_tojson`/`minimax_tojson`/string-method callback + MiniMax tool normalization and GLM
  native renderer + `ThinkParser::new_in_reasoning` + Jinja-rendered-string tool-call ids/errors;
  `generate.rs` unions `RunnerBackend::{MinimaxM3,Mimo2,Glm5Next}`, 5-tuple `Engine::load`
  summaries `(qwen4exp, minimaxm3, mimo2, glm5_next)`, backend/load branches (`GLM5_NEXT_ARCH` +
  `MINIMAXM3_ARCH`), `ModelInfo` fields and F16/F32 KV conditions, and `TokenSink::new(...,
  starts_in_reasoning, minimax, ...)`; CLI guard `cpu_only_arch_name` covers `qwen4exp`, `mimo2`,
  `minimaxm31_sakura`, `glm5-next`; inspect allowlist unions `qwen4exp`, `mimo2`,
  `minimaxm31_sakura`, `glm5-next`; tokenizer keeps two-stage `minimax-m2` + NFC and adds
  `glm4`; split tests assert both `glm5-next` and `minimaxm31_sakura` loadable plus synthetic
  `unsupported-test-arch` hint. CRLF portability: `.gitattributes` adds `*.jinja text eol=lf`
  and GLM tests/golden generator normalize `\r\n`?`\n` (simulated CRLF GLM template working
  copy passed 6/6 `tests/glm5_next.rs` and the real tokenizer/template test). Verification:
  `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets` and `cargo check -p
  loki-engine --features fixtures --all-targets` zero warnings; `cargo test --workspace` = **877
  passed, 0 failed, 2 ignored** (875 unit/integration + 2 `loki-io` doctests; RTX 4080 zero
  skips); breakdown: `loki-formats` 89, `loki-cli` 23 (14 lib + 9 `formats_cli`), `loki-engine`
  511 passed + 1 ignored (438 lib + 1 ignored helper, 15 `formats`, 15 `mimo2`, 10 `minimaxm3`,
  7 `qwen4exp`, 6 `glm5_next`, 6 `glm5_next_config`, 9 `glm5_next_ops`, 5 `glm5_next_real`),
  `loki-gguf` 101 passed + 1 ignored helper (89 lib + 1 `simd_env` + 11 `split`),
  `loki-tokenizer` 11, `loki-registry` 4, `loki-serve` 62, `loki-io` 74 + 2 doctests;
  `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` passes the same
  877 with **114 skip lines** (108 master baseline + 6 GLM env-gated). Env-gated real GLM tests
  pass on the merged tree; release builds and dense/paged RTX 4080 hashes are unchanged
  (`0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` /
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8`); docs union preserves
  split/MiMo2/MiniMax/GLM facts and counts; repo-wide banned-name grep 0 and README forbidden
  names 0.
- GLM-5.3-Flash (`glm5-next`) CPU backend + audit fixes (`feat/glm5-cpu`, merged master
  `edb89d6` at merge commit `e4fbf04`): `cargo fmt --all -- --check` clean; `cargo check
  --workspace --all-targets` and `cargo check -p loki-engine --features fixtures --all-targets`
  zero warnings; release `loki-cli` and `loki-engine --features fixtures --examples` builds
  succeed. `cargo test --workspace` = **838 passed, 0 failed, 2 ignored** (836 unit/integration +
  2 `loki-io` doctests; RTX 4080 zero skips); breakdown: `loki-formats` 89 (22 lib + 4 `convert` +
  16 `hf_mapping` + 10 `inspect` + 11 `legacy_v3` + 9 `safetensors` + 7 `split_gguf` + 10
  `torch_bin`), `loki-cli` 24 (15 lib + 9 `formats_cli`), `loki-engine` 478 passed + 1 ignored
  (415 lib passed + 1 ignored helper, 15 `formats`, 15 `mimo2`, 7 `qwen4exp`, 6 `glm5_next`, 6
  `glm5_next_config`, 9 `glm5_next_ops`, 5 `glm5_next_real`), `loki-gguf` 101 passed + 1 ignored
  helper (89 lib + 1 `simd_env` + 11 `split`), `loki-tokenizer` 10, `loki-registry` 4,
  `loki-serve` 56, `loki-io` 74 + 2 doctests. `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test
  --workspace -- --nocapture` passes the same 838 with **113 skip lines** (107 baseline GPU/env
  + 6 new env-gated GLM skips: 5 `glm5_next_real` + 1 `glm5_real_weight_parity`). Env-gated real
  tests on the 137.4 GiB UD-Q3_K_XL split checkpoint (`LOKI_GLM5_MODEL` = part 1, `LOKI_GLM5_RUN_SMOKE=1`,
  `LOKI_GLM_SPLIT_PART1`): `glm5_next_real` 5 passed (incl. strengthened smoke), `glm5_real_weight_parity`
  lib test passed, `real_glm_split_inspect_env_gated` passed. Release `loki inspect --json`:
  4 shards `[0,496,469,447]`, 1,412 tensors, 147,526,401,400 tensor bytes, 320,759,404,382 params,
  dtypes f32 638 / q8_0 644 / iq3_xxs 82 / iq4_xs 41 / q6_k 4 / q3_k 2 / q4_k 1, `glm5-next`,
  `loadable: true`, no hint; `loki info --device cpu`: backend `cpu (glm5-next)`, `kv_type: f32`,
  `kv_cache_bytes: 348,762,112` at default 8,192 capacity, `file_bytes: 147,535,922,560`, MTP
  warning. **H2 real-weight parity:** pinned `real_weight_parity.json` (756 KB) against independent
  PyTorch/transformers 5.27.1 math on real dequantized weights: mHC layer-0/3 split max abs
  `8.94e-8`/`3.58e-7`; KDA layer-0 conv/decay/delta/gated-norm `6.52e-9`; MLA layer-3 LoRA
  norms/`attn_k_b`/`attn_v_b` transpose/absorption `1.88e-6`; sparse indexer with real layer-3
  weights and reduced 2-group budget 12/12 attended sets match (pos 11 selects `[0..7]`, drops
  the third group; output `5.07e-7`); MoE layer-3 real router `1.61e-6`, top-8 expert ids/weights
  identical (<= `5.96e-8`), 8 selected expert rows + shared output `2.57e-7`; dense layer-0
  `8.35e-7`; final norm `4.77e-7`; full 154,880-vocab head logits `8.58e-6` (rel L2 `5.29e-7`),
  top-20 token ids identical. All layout unknowns (conv concat/tap order, `ssm_a` sign, k/v
  transposes, expert-major rows, mHC split) confirmed; no layout fix required. `[gMASK]`
  diagnosis: raw `Hi` (token 13041, no `[gMASK]<sop>`) top-1 is `[gMASK]` 154822 (logprob
  -0.000108, p 0.999892), top3 `[154822,315,304]`; prefixing `[gMASK]` gives top-1 `","`; proper
  R1 chat prompt (19 ids ending `[154828,154841]`) and 24-token France chat prompt both generate
  four-token greedy prefix `[785,1196,374,10156]` = `"The user is asking"` (first-token logprobs
  -0.0535 / -0.0159, truncated at 4 tokens in reasoning; not a completed answer). Strengthened
  smoke asserts `[154822]`, `"[gMASK]"`, top3 and logprob, and slot-snapshot save rejects with
  `UnsupportedFeature` leaving no file. Audit fixes: **H1** GLM global `tojson` override removed
  (uses master Python-compatible `template_tojson`; `Cargo.toml` union `json,builtins,serde,loop_controls,preserve_order`);
  **M1** `clear_thinking` no-user uses `is_none_or` + golden r15 (15 chat goldens); **M2**
  unsupported split fixture uses synthetic `unsupported-test-arch`, `glm5-next` inspect
  `loadable: true`; **M3** merge unions (tokenizer patterns incl. `glm4`, CLI guard
  `qwen4exp|mimo2|glm5-next`, inspect allowlist, generate `TokenSink` `starts_in_reasoning`,
  summaries, backends, docs); **M4** `Glm5NextRunner::kv_type() -> KvCacheType::F32` (snapshot
  test above); **L1** numeric/string tool-call id comparison via rendered strings, template-like
  errors for truthy non-object `function`/missing/non-string `name`, tests, permissive
  JSON-string/missing arguments documented plus serde_json exponent-format note; **L2**
  `from_gguf` accepts text-only `block_count = 45` / `nextn_predict_layers = 0` (1,383 expected
  tensors; test); **L3** indexer path factored into `mla_q_resid`/`mla_indexer_attended` for
  shared real-weight probes (optional hot-path tensor-name/scratch hoists not pursued); **L4**
  `loop_controls` wording corrected in `GLM5_NEXT_CPU.md`. Dense/paged RTX 4080 regression
  unchanged: 32-token dense SHA-256 `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30`
  (296 bytes), 16-token dense and paged (`--kv-page-dir ... --kv-pool-mib 16`) SHA-256
  `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8` (158 bytes, byte-identical).
  Hygiene: repo-wide banned project-name/competitor grep 0 matches, README forbidden names 0,
  README/REFERENCE local links valid, no new hardcoded local paths in code/tests (real tests use
  env-supplied paths). Full details/evidence in `docs/GLM5_NEXT_CPU.md`.
- MiniMax-M3.1-Flash CPU backend (`feat/minimax-m3-cpu`, base master `8bc3713`, merged master
  `edb89d6` in merge `c4752cf`): new
  `loki-engine/src/minimaxm3/{config,ops,state,cache,runner}.rs` (strict 25-key `minimax-m3.*` +
  1188-tensor validation, MSA sparse indexed attention with per-layer 4-head indexer, top-16 blocks
  total including 1 forced local block, SwiGLU-OAI
  dense/shared experts, sigmoid top-4 routed MoE with selection bias/normalization/scale 2.0,
  f16 K/V + f32 indexer state 153,600 B/token, 32K context / 64 GiB state caps, shared raw-expert
  LRU cache with `ExpertCacheStats` and bit-exact invariance, fallible `try_reserve_exact`
  expert-slice allocation returning `EngineError::Inference`, 256 GiB cache-budget cap,
  `mat_view_from_bytes`),
  `RunnerBackend::MinimaxM3` / `cpu (minimaxm3)` Engine integration (`ModelInfo.minimaxm3`,
  `/props`, f16 KV accounting, deferred-option rejections, slot-snapshot/speculative
  unsupported; `RunnerBackend`/`ModelInfo`/`generate.rs` unions cover `qwen4exp`, `mimo2` and
  `minimaxm31_sakura`), CLI CPU-only guard and expert-cache help, `loki-formats` inspect
  architecture allowlist (`GGUF_SUPPORTED_ARCHS` unions all three), `loki-tokenizer` two-stage
  `minimax-m2` pre-tokenizer + NFC (`unicode-normalization`), MiniMax chat-template compatibility
  (minijinja `preserve_order`, arch-aware shared Python-`json.dumps` `tojson` filter: MiniMax bare
  `| tojson` defaults to literal UTF-8 `ensure_ascii=false` while MiMo2/other templates keep
  Python's `ensure_ascii=true`, explicit kwargs win for both and the template text is untouched,
  Python string/map methods, tool-call argument normalization) with byte-exact Python/Jinja2
  golden renders, `ThinkParser` `<mm:think>` handling with stray-closing dropping gated to
  MiniMax only (non-MiniMax stray `</think>`/`</mm:think>` emitted literally), and serve MiniMax
  XML tool-call parsing (streaming + non-streaming chunk-boundary namespace-token parity,
  64-level XML nesting cap with literal passthrough, architecture dispatch). Metadata-derived
  arithmetic (`q_dim`, `kv_dim`, `indexer_q_dim`, shared FF, expected tensor dims/count) is
  checked and reports metadata errors on overflow. Verification: `cargo fmt --all -- --check`
  clean; `cargo check --workspace --all-targets` and
  `cargo check -p loki-engine --features fixtures --all-targets` zero warnings;
  `cargo test --workspace` = **848 passed, 0 failed, 2 ignored** (846 unit/integration + 2
  `loki-io` doctests; RTX 4080 zero skip lines; `loki-engine` 483 passed + 1 ignored [436 lib incl.
  19 `minimaxm3` unit tests, 15 formats, 15 mimo2, 10 minimaxm3, 7 qwen4exp], `loki-formats` 89,
  `loki-gguf` 101 + 1 ignored [89 lib + 1 `simd_env` + 11 split], `loki-cli` 23, `loki-serve` 62,
  `loki-tokenizer` 10, `loki-registry` 4, `loki-io` 74 + 2 doctests);
  `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` passes the same 848
  tests with **108** skip lines. Tiny fixture (PyTorch `MiniMaxM3VLForCausalLM` reference,
  deterministic committed generator `tests/fixtures/gen_minimaxm3_tiny.py` regenerates the GGUF and
  logits JSON byte-identically) max abs logit diff 7.019e-4 across all 12 positions (f16 K/V state;
  blueprint F16-KV tolerance 5e-3), 70-token multi-chunk (32+32+6) and 35+35 split prefill
  bit-exact vs sequential, rewind/reset deterministic, cross-chunk prefill failure after a
  successful first chunk rolls back to the pre-call position and retry logits are bit-identical,
  negative tiny GGUF tensor tests (missing/extra/shape/type), F32-vs-quantized synthetic K-quant
  fixture (Q3_K/Q4_K/Q5_K/Q6_K) max abs diff 2.6379e-2 on reference max 10.0240, expert cache
  bit-exact (F32 and quantized). Tokenizer 14 golden samples match an independent Python oracle;
  MiniMax chat/template 4 golden renders match Python/Jinja2 byte-for-byte; XML parser/streaming
  tests at chunk sizes 1..1024 plus namespace-token chunk boundaries and 10,000-deep nesting
  rejection. Env-gated real test with `LOKI_MINIMAX_M3_MODEL` (directory or part 1) and
  `LOKI_MINIMAX_M3_RUN=1`: **10/10 passed** — inspect reports 5 shards, 1188 tensors,
  `gguf-sharded`, `loadable: true`, F32 595/Q3_K 355/Q4_K 232/Q5_K 5/Q6_K 1, payload
  203,529,761,280 B; config summary `kv_state_bytes_per_token=153600`, 8192 capacity =
  1,258,291,200 B; real tokenizer/chat goldens pass; short CPU run generated and asserted the
  3-token greedy prefix `[258, 92517, 300]` (`" a ___ of"`, 142.85 s debug). Release CLI real
  artifacts: `loki inspect` (part 1/dir) and `loki info` (backend `cpu (minimaxm3)`, kv_type
  `f16`, state 1,258,291,200 B at ctx 8192, `minimaxm3` summary), `loki tokenize "Hello, world!"`
  -> `19739 44 2035 33`; `loki run` greedy (`--moe-expert-cache-mib 0`) `The capital of France
  is` first 3 tokens ` a ___ of` identical to the pinned patched reference runtime built outside
  the repo (`-ngl 0 -fa on --temp 0`; 60.1 s cold-ish / 13.7 s warm for 5 prompt + 3 gen tokens),
  while `1, 2, 3, 4, 5,` matches tokenization + first token only and diverges at a near-tie
  (documented in `docs/MINIMAX_M3_CPU.md`); DSpark safetensors inspect not-loadable with hints;
  `clip` `mmproj` GGUFs now parse/validate and report a `vision` summary in `loki inspect`
  (MiniMax `minimax_m3` tower execution implemented separately in [docs/VISION.md](VISION.md)). Release `loki-cli` and `loki-engine --features fixtures --examples`
  builds succeed; dense/paged RTX 4080 regression tests (recorded baseline hashes) pass
  unchanged. Docs: new `docs/MINIMAX_M3_CPU.md`;
  README/MODEL_FORMATS/REFERENCE/PORTING/ROADMAP_MODELS updated; README forbidden names 0;
  MIT unchanged; real tests use only `LOKI_MINIMAX_M3_MODEL` / `LOKI_MINIMAX_M3_RUN` (no
  hardcoded local paths). Deviation notes: tiny golden tolerance is f16-KV 1e-3 (measured
  7.019e-4) instead of the 2e-4 f32-fixture target; minijinja `preserve_order` enabled plus an
  arch-aware reference-compatible `tojson` override; per-slot context capped at 32,768 in addition
  to 64 GiB; greedy real-checkpoint parity is pinned on the 3-token prompt and carries the
  Q3_K_M requantization / near-tie caveat.
- Qwen4exp GPU/hybrid performance + audit pass 2 (`feat/qwen4-gpu-perf`, based on `e09a119`, merged latest master `dbf72bf` with MiMo2 perf/audit): GPU-side `moe_route_select` (softmax/top-k/renormalize in shared memory, total-order keys + lower-index ties, `-inf` init, non-finite flag rejected by host, compact `top_k+1` u32 readback), GPU-side `indexer_select_attended` (radix-select top budget blocks + ascending attended positions; no score readback; dense attention uses direct positions), fused kernels (`hc_up_mix_q8_0/f32` up+sigmoid+mix with 8-lane per-stream 4/2/1 segmented reduction — equivalent up to f32 order, identical on real lowrank=256/8-block and tiny fixtures, not guaranteed bit-identical for arbitrary widths; row-split epilogue `gemv_epi`/`gemm`; `hc_write_norm`; `moe_combine_hc_norm`), and 8-token batched prompt prefill layer-major with `gemm_q8_0`/`gemm_f32` (per-token reduction order matches GEMV; tests assert exact equality for batched vs sequential on synthetic fixtures) plus batched hyper-connection/GDN/QSA-norm/attention/route/shared-expert/combine kernels, per-token stateful loops inside GDN conv/delta kernels, and batched routed-expert ranks staged into `batch_active_expert_bytes` (`PREFILL_CHUNK_TOKENS=8`; dense indexer budget only, sparse positions fall back sequentially); PLE host row/embedding buffers reused; CPU runner and `qwen4exp` CPU parity untouched. Audit fixes: shared expert-cache mutex now held through encoding **and** `queue.submit` in both decode and batched paths (multi-slot copy/eviction ordering), host slices prevalidated before acquire, cache residency metadata invalidated on staging/submit failure, `Batch::submit` error path clears pending records/uniform/base, stale labels/comments/docs updated, dead `warp_reduce_bcast` removed. Verification: `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets`, `-p loki-engine --features fixtures --all-targets` and `-p loki-engine --no-default-features --all-targets` zero warnings; `cargo test --workspace` **995 passed, 0 failed, 2 ignored** (993 unit/integration + 2 `loki-io` doctests; RTX 4080 zero adapter skips; merged breakdown: `loki-engine` 607 passed + 1 ignored [489 lib + 118 integration incl. 13 `qwen4exp`], `loki-formats` 101, `loki-cli` 26, `loki-gguf` 101 + 1 ignored, `loki-tokenizer` 16, `loki-registry` 4, `loki-serve` 64, `loki-io` 74 + 2 doctests; new/extended tests cover m=8 dense chunk, multi-chunk `start_pos>0`, sparse fallback, route ties/zeros/extreme/non-finite, indexer ties/tails/bounds, readback/staging rollback, batch-error clearing and concurrent two-slot cache/eviction exact equality); `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` same 995 pass with **142** skip lines (+3 new GPU test skips); real checkpoint `LOKI_QWEN4EXP_MODEL` release smoke France `Paris`, Eiffel 16/16 GPU-vs-CPU identical; same-session before/after release timings: warm France prefill 597-600 ms vs 874-890 ms baseline (~32% faster, ~58 tok/s), France warm decode 26.6-27.0 ms / 37.1-37.6 tok/s vs 28.5-30.0 ms / 33.3-35.1 (~7-9% faster), Eiffel prefill 1,346-1,442 ms vs 1,743-1,777 (~22% faster), Eiffel decode 776.6 ms uncontended vs 765.8-784.5 baseline with one contended 1,119.9 ms run (overlapping/unchanged, miss/upload-bound), Eiffel total wall 2.12-2.56 s vs 2.51-2.56 s (overlapping, no claim), cold France prefill ~3.15 s vs ~3.50 s (~10% faster); GPU load 3.0-4.4 s; dense/paged Qwen2.5 regression hashes re-verified unchanged (`0668393e...` 32-token dense, `6545d742...` 16-token paged == dense). Docs updated in `docs/QWEN4EXP_GPU.md`, README, REFERENCE, MODEL_FORMATS, PORTING; no hardcoded local paths in new code/docs; CPU runner unchanged; deferred MTP/partial layers/paged KV/snapshots/int8/vision remain rejected. Details/remaining bottlenecks in `docs/QWEN4EXP_GPU.md`.
- Split GGUF support (`feat/split-gguf`, audit-fixed `a2a8c94` + follow-up): `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets` and `cargo check -p loki-engine --features fixtures --all-targets` zero warnings; `cargo test --workspace` = **772 passed, 0 failed, 2 ignored** (770 unit/integration + 2 `loki-io` doctests; RTX 4080 present with zero skip lines; env-gated real GLM/MiniMax tests ran with `LOKI_GLM_SPLIT_PART1`/`LOKI_MINIMAX_SPLIT_DIR`): `loki-gguf` 100 passed + 1 ignored (88 lib incl. 3 `split` unit tests, 1 `simd_env`, **11 `split`**), `loki-formats` 89 (22 lib, 4 `convert`, 16 `hf_mapping`, 10 `inspect`, 11 `legacy_v3`, 9 `safetensors`, **7 `split_gguf`**, 10 `torch_bin`), `loki-engine` 415 passed + 1 ignored (393 lib incl. split fingerprint test, 15 `formats` incl. split load parity, 7 `qwen4exp`), `loki-cli` 23 (14 lib + 9 `formats_cli` incl. split CLI test), `loki-tokenizer` 9, `loki-registry` 4, `loki-serve` 56, `loki-io` 74 + 2 doctests. `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` passes the same 772 tests with **103** skip lines (unchanged). Real artifacts (release `loki-cli` inspect, header-only): GLM-5.3-Flash part 1 / shard directory 0.13–0.15 s warm (1.28 s first cold), 1,412 tensors, 147,526,401,400 tensor bytes, 320.76B params, 4 shards (part 1 header-only 0 tensors, 9,430,112 bytes), `glm5-next`, `loadable: false` (historical: inspect-only before the GLM backend; now loadable via the CPU backend), `container: gguf-sharded`; MiniMax-M3.1-Flash shard directory 5 shards, 1,188 tensors, 203,529,761,280 tensor bytes, 426.19B params, `minimaxm31_sakura`, `loadable: false`, ignoring `mmproj-f16.gguf`/`.cache` (missing-part 1 path returns `SplitMissingShard` naming `...-00001-of-00005.gguf`, verified before the download completed and in env-gated tests when part 1 is absent). Dense/paged RTX 4080 regression unchanged: 32-token dense stdout SHA-256 `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` (296 bytes), 16-token dense and paged (`--kv-page-dir ... --kv-pool-mib 16`) stdout SHA-256 `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8` (158 bytes, byte-identical). Release `loki-cli` and `loki-engine --features fixtures --examples` builds succeed. Audit follow-up fixed: H1 bare relative shard filenames from inside the shard directory (empty parent prefix + opened path reused verbatim, `open_split_paths` preopened match preserved; serialized cwd tests in `loki-gguf` and CLI child-process `current_dir` inspect/info/run/convert tests); L1 directory discovery ignores `*-00001-of-00001.gguf` single-file names and documents/tests split-named companion sets as an ambiguous second set; L2 case-insensitive prefix grouping with duplicate normalized `(prefix,total,index)` rejection and tests for case-variant prefixes; L3 env-gated MiniMax test derives prefix/total via `parse_split_file_name` and a synthetic complete/missing-part-1 checker covers both states with a custom prefix; L4 removed dead `groups`/`expected_dir` code, shared `split_shard_sets_in_dir` between `loki-gguf` and `loki-formats` detection, and corrected docs wording about hardcoded paths. Hygiene: banned project-name/path references 0 repo-wide, README forbidden names 0, MIT unchanged, README/REFERENCE local links valid. New real-model tests use only env-supplied paths (`LOKI_GLM_SPLIT_PART1`/`LOKI_GLM_SPLIT_DIR`, `LOKI_MINIMAX_SPLIT_PART1`/`LOKI_MINIMAX_SPLIT_DIR`) and add no hardcoded local machine paths to new code/tests (pre-existing docs retain historical local paths). Details in `docs/MODEL_FORMATS.md`.
- `mimo2` GPU/hybrid audit fixes (merged master `0d16a9f`): **H1** added `Mimo2GpuRunner::kv_bytes_at`/`Mimo2HybridRunner::kv_bytes_at` (`gpu_kv_bytes_at`+`cpu_kv_bytes_at`) and `Engine::kv_cache_bytes_at` arms for `Mimo2Gpu`/`Mimo2Hybrid`; reconciled sliding-ring allocation to `min(capacity, swa_span)` rows on both CPU (`SlotState::new_for_capacity`) and GPU so CPU/GPU/hybrid accounting and actual allocations agree (reference ctx64 27.19 MiB, ctx128 54.38 MiB, ctx8192 409.1 MiB); **H2** pass `slots` through `Mimo2GpuShared::new` and the Auto planner, budget `kv_bytes_gpu * slots`, add `Mimo2GpuSummary.slots`/`kv_bytes_gpu_total` (per-slot `kv_bytes_gpu`/`kv_bytes_cpu`), multi-slot budget/planner tests; **M3** planner now takes slots, KV storage-binding limit (`crate::gpu::adapter_storage_limit`), exact per-layer aux count (restored router bias in aux + `aux_float_count` check), and explicit `--moe-expert-cache-mib` bytes; `--device auto` falls back to CPU only when adapter probing fails and returns clear errors for option/budget/init failures; **M4** added eviction (3-slot/3-shard), streaming (`moe-expert-cache-mib=0`), serial-vs-parallel staging bitwise, and hybrid real smoke (`--gpu-layers 47`) tests; **M5** shared `validate_runner_config` called by GPU/hybrid constructors with negative tests; **L7** cfg-gated GPU tests and fixed no-default-features compilation/zero warnings (`lib.rs` cfg_attr dead_code allow + master GPU-only test cfg gates); **L8** two-phase expert cache (read-only lookup, host staging, then touch/commit) with induced staging-failure/retry test; **L9** hybrid resets both tiers on CPU-tail error, `forward_hidden` rejects full runners; **L10** reject `--gpu-layers > 48`/out-of-range runner layers, route dense uploads/storage through checked allocator (`check_storage_size` pure test). Verification after audit: `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets`, `-p loki-engine --features fixtures --examples`, and `-p loki-engine --no-default-features --all-targets` zero warnings; `cargo test --workspace` **965 passed, 0 failed, 2 ignored** (963 unit/integration + 2 doctests; `loki-engine` lib 473 passed + 1 ignored, `tests/mimo2.rs` 21 passed, cli 16+9, serve 64, etc.; RTX 4080 zero adapter skips); `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` same 965 pass with 126 skip lines (5 no-adapter messages; CPU fallback only on adapter unavailability); release `loki-cli` and `loki-engine --features fixtures --examples` builds succeed; dense/paged hashes unchanged (values above); the local real MiMo artifact was externally removed, so env-gated real GPU/hybrid smoke skipped (prior measured RTX numbers retained in `docs/MIMO2_GPU.md`, hybrid smoke added to `mimo2_real_gpu_greedy_reports_speed`). Docs updated for multi-slot/KV formula/planner/options/tests. Details in `docs/MIMO2_GPU.md`.
- `mimo2` GPU/hybrid backend (`feat/mimo2-gpu`, based on master `e1903d7`): full 48-layer wgpu/WGSL forward (embeddings, raw Q8_0/F32 GEMV, RMSNorm, partial RoPE, value scale, GPU f32 KV caches + 129-row sliding rings, full/SWA GQA attention with sinks, dense SwiGLU FFN, router matvec, raw Q3_K/Q4_K/Q5_K expert `gate_up_dev`/`down_dev` kernels over an active wave buffer, weighted combine, output norm + untied Q8_0 head) + prefix-hybrid `--gpu-layers N` (first N GPU layers + CPU tail) + `--gpu-layers auto` planner; `--device auto` falls back to unchanged CPU runner, `--device gpu` requires GPU; `ModelInfo.mimo2_gpu` structured summary and `gpu (mimo2, ...)`/`hybrid (mimo2, ...)` backend labels; options `--vram-budget-mib` (10% headroom), `--moe-expert-cache-mib` (sharded VRAM LRU cache; 388 slots / 4801 MiB in 3 shards at ctx 128 default 12288 MiB; `0` streaming), `--moe-expert-format auto|raw` (packed formats rejected), `--moe-fast-path auto|off` (parallel vs serial host mmap staging); CPU path option rejections preserved; CLI guard now only rejects `qwen4exp`/`minimaxm31_sakura`/`glm5-next`; deferred features (NextN/MTP execution, speculative, paged KV, snapshots, int8 KV, packed expert formats, vision/audio, HF conversion) remain rejected. Correctness: tiny fp32 GPU parity max abs 2.68e-7 + bit-deterministic prefill/reset/replay + hybrid 1.19e-7; quantized synthetic GPU vs CPU 4.47e-8 + hybrid splits 1.5e-8/3.0e-8; real checkpoint single-token GPU-vs-CPU max diff 7.95e-4 / cosine 0.9999999995 / identical top-5; greedy France returns `Paris` on full GPU, auto and hybrid 47. Measured RTX 4080 (151,608,437,152-byte file): load 3.3-9.5 s; 21-token prefill 15.5-19.8 s warm (1.1-1.4 tok/s) vs 33-44 s first-touch, compare CPU 136.9 s cold (~0.15 tok/s); decode `--ignore-eos --max-tokens 5` 5.02 s for 5 tokens (CLI 1.00 tok/s) and warm loop 0.55-0.95 s/token (1.1-1.8 tok/s), compare CPU ~0.2 tok/s. Verification: `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets` and `-p loki-engine --features fixtures --examples` zero warnings; `cargo test --workspace` **880 passed, 0 failed, 2 ignored** (878 unit/integration + 2 doctests; RTX 4080 zero adapter skips; added 3 integration tests: tiny GPU, quantized GPU, env-gated real GPU); `LOKI_GPU_ADAPTER=__no_such_adapter__` same 880 pass with 118 skip lines (CPU fallback for Auto verified); dense 32-token GPU SHA-256 `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` (296 bytes) and paged 16-token smoke SHA-256 `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8` (158 bytes) re-measured unchanged with final release `loki.exe`; release `loki-cli` and `loki-engine --features fixtures --examples` builds succeed; 28 raw types/Phase 2C/autosave/multi-format/split-GGUF facts preserved; new docs `docs/MIMO2_GPU.md` with CPU/hybrid coverage, tiering, limits and open TODOs (no explicit host RAM LRU heap/IOCP async read-ahead, router readback per MoE layer, sequential per-token prefill, single-buffer 2 GiB KV cap, NextN deferred). Details in `docs/MIMO2_GPU.md` / `docs/MIMO2_CPU.md`.
- `mimo2` CPU backend (`feat/mimo2-cpu`, merged master `8bc3713` split GGUF support, audit fixes M1-M4/L5-L9): `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets` and `--features loki-engine/fixtures` zero warnings; `cargo test --workspace` = **808 passed, 0 failed, 2 ignored** (806 unit/integration + 2 `loki-io` doctests; RTX 4080 zero GPU skips; env-gated complete-file `mimo2` tests ran against the completed model). Breakdown: `loki-engine` 450 passed + 1 ignored (413 lib + 15 `formats` + 15 `mimo2` + 7 `qwen4exp`), `loki-formats` 89 (22 lib, 4 `convert`, 16 `hf_mapping`, 10 `inspect`, 11 `legacy_v3`, 9 `safetensors`, 7 `split_gguf`, 10 `torch_bin`), `loki-gguf` 101 passed + 1 ignored (89 lib incl. header-only open test, 1 `simd_env`, 11 `split`), `loki-cli` 23 (14 lib + 9 `formats_cli`), `loki-io` 74 + 2 doctests, `loki-serve` 56, `loki-tokenizer` 9, `loki-registry` 4. `LOKI_GPU_ADAPTER=__no_such_adapter__`: same 808 pass with **107 skip lines** (103 baseline + 4 env-gated `mimo2` skips). New mimo2 tests (30 original + 6 audit-fix): 16 `mimo2` lib units (metadata accept/reject, schedule/tokenizer/inventory/range checks, ops RMSNorm/RoPE/sink softmax/SWA boundary/attention/MoE routing, ring state/byte formula), 15 `mimo2` integration tests (tiny fp32 golden 2.38e-7 + ring wrap + value scale/rewind/errors; NextN validated and ignored; quantized Q8_0/Q3_K/Q4_K/Q5_K vs dequantized F32 twin max abs logit diff **0** with identical argmax; independent f64 expert-slicing reference for a hidden-512/width-256 MoE fixture compared against Q3_K gate/up + Q4_K/Q5_K down and all-four-expert perturbations; `Mimo2Runner::new` invalid-config rejections; `validate_tensors` rejection matrix; chat/tokenizer goldens France 19/no-think 21/tools 92/history 36 with sparse fixture; content-part media; `loki inspect` loadable; truncated early error; synthetic `Engine::load` deferred-option ordering; 4 env-gated real tests), 2 `chat` Python-`tojson` tests (L6 none/bool-as-int/positional indent + M3 global no-arg Python defaults on a non-mimo template), 1 `loki-gguf` `open_header_only` test, and the CLI guard test extended to `mimo2` (1 `generate` deferred-options unit assertion extended to cover F32 KV). Audit fixes: **M1** `GgufFile::open_header_only` + `validate_tensor_directory` power a real header-only test (runs on final or header-complete `.incomplete`; verified on a 149,610,352,396-byte partial header during download and on the complete 151,608,437,152-byte file): raw general + 22 `mimo2.*` values, 51-entry schedule/KV arrays, 508-tensor directory (Q8_0 119/F32 248/Q3_K 94/Q4_K 45/Q5_K 2), real tokenizer/chat-template goldens, option rejection + `Device::Auto` acceptance; complete-file greedy France (8 max, thinking off, top-k logprobs) yields tokens `[59604]`, text `"Paris"`, finish `Stop`, first-token logprob -0.000557 with runner-up 334 at -8.39 (debug build, 280.9 s cold I/O). **M2** F32 twin + independent dequantized f64 reference across all experts/layers. **M3** global `tojson` override documented in `chat.rs` + docs and pinned by no-argument non-mimo template test. **M4** real-header raw values asserted incl. GGUF eps 1e-6 vs older published 1e-5 and theta 1e7 vs 5e6; `add_bos_token`/`add_eos_token` optional default false (`true`/non-bool rejected); unknown `mimo2.*` (incl. `mimo2.vision.*`) kept strictly rejected with docs noting the real header has exactly 22 keys. **L5** `Mimo2Runner::new` validates zero/non-dividing KV heads, even rotary span <= head_dim, ring span, expert counts, finite eps/value scale (tests). **L6** `tojson` indent `none`/`true`->1/`false`->0/positional and `separators=None` match Python. **L7** added internal `KvCacheType::F32` (not accepted by `--kv-type`; dense/GPU paths reject it); `Mimo2Runner::kv_type()` truthfully returns F32; snapshot byte tag 2. **L8** precomputed per-layer tensor names, reusable scratch buffers, range-based attention positions and reusable score buffer (bit-exact parity tests unchanged). **L9** stale `tojson via minijinja json` row updated; byte/count text synced. Real release CLI evidence on the complete 151,608,437,152-byte file: `loki inspect --json` 1.37 s (`architecture: mimo2`, 508 tensors, 151,602,456,064 tensor bytes, 309,766,601,088 params, `loadable: true`); `loki info --device cpu` 0.38 s (`backend: cpu (mimo2)`, `kv_type: f32`, `kv_cache_bytes: 429,004,800`, `rms_eps: 0.000001`, `rope_freq_base: 1e7`, NextN warning, full `mimo2` summary); `loki tokenize "Paris"` -> `[59604]`; release `loki run --device cpu --ctx-size 128 --messages ... --no-thinking --greedy --max-tokens 1 --raw` stdout `Paris` (21-token chat prompt prefill 136.9 s cold disk, 0.2 tok/s, decode stat 3.9 ms; single-token cold-checkpoint sanity only, no steady-state throughput claim). Dense/paged RTX 4080 regression unchanged: dense 32-token SHA-256 `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` (296 bytes), paged 16-token smoke SHA-256 `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8` (158 bytes, byte-identical to dense 16-token). Release `loki-cli` and `loki-engine --features fixtures --examples` builds succeed. Hygiene: banned project-name/competitor grep 0 matches; README architecture id `mimo2` only (no full model brand/competitor names); existing 28 raw types/Phase 2C/autosave/qwen4exp/multi-format/split-GGUF facts intact. `loki convert` keeps rejecting GGUF inputs as already-GGUF; HF conversion for `mimo2` deferred. Details in `docs/MIMO2_CPU.md`.
- Multi-format Phase C (`feat/formats-c`, M4 legacy v3 container reader/inspect + Qwen4 `qwen4exp` mapping/direct load/convert + PLE Q8_0 rule, plus independent-audit fixes H1/M1/L1-L7): `cargo test --workspace` = **748 passed, 0 failed, 2 ignored** (746 unit/integration + 2 `loki-io` doctests; RTX 4080 zero skips; `LOKI_GPU_ADAPTER=__no_such_adapter__` run same passes with 103 skip lines). Tests: `loki-formats` 82 (22 lib: legacy v3 format table/alignment, 912-tensor inventory, head/row/channel permutation bijections, three `F32Op` evaluators, synthetic legacy plan convert streaming incl. `--quant f16`, K-quant source-preserving fallback + exact preflight estimation; 4 `convert`, 16 `hf_mapping` incl. oversized optional generation_config warning, 10 `inspect`, **11 `legacy_v3`** [synthetic container builder + resource/fp32/bf16/q8_0 objects + whole/part/contiguous multi-part bindings; corruption matrix for magic/header/JSON/cap/UTF-8/alignment/shapes/formats/layouts/overlap/overflow/bindings/contiguity/resources/files; classification + Qwen4 predicate/geometry-label tests; limits (64/65 components, 4096/4097 parts, large accepted object/binding counts) and duplicate JSON key last-wins; deterministic name/config-matched sibling Engram fixture; env-only real Qwen4 + DeepSeek V4.1 main + Engram inspect tests with lowered-budget `MaterializationRequired` and scalar EOS 248046], 9 `safetensors`, 10 `torch_bin`), `loki-cli` 22 (+1 `formats_cli`: legacy v3 `inspect --json`/human, `info` and `convert` inspect-only rejections, preflight estimate equals output size), `loki-engine` 413 passed + 1 ignored (+2 lib: PLE `Q5_0|Q8_0` rule and exact Q8_0 row decode; +1 env-gated `qwen4exp` `.ninfer` load/generation test), `loki-gguf` 86 + 1 ignored, `loki-tokenizer` 9, `loki-registry` 4, `loki-serve` 56, `loki-io` 74 + 2 doctests. Real artifacts (release): Qwen4 `.ninfer` inspect 1.77 s (`consumed 32491 container bindings (443 vision/proposal bindings ignored) -> 912 GGUF tensors`, digest `(recorded, not verified)`) / DeepSeek text 74 ms (deterministic companion note naming the Engram container) / Engram 81 ms; Qwen4 `.ninfer` load release test 18.0 s heavy-I/O (6.2 s warm) with 13.61 GiB materialized, greedy France `Paris` + stop 248046 and identical 64-token Eiffel stream vs the Q5_0 GGUF; `loki convert --quant copy` 52.2 s -> 46,256,885,824-byte GGUF (preflight estimate equal) that loads and returns `Paris`; `--quant q4_k_m` 53–57 s -> 42,230,493,952-byte GGUF (preflight estimate equal, 1 kept-source Q8_0 PLE + 143 small-row F32 fallbacks, header scan confirms PLE Q8_0); copy converted vs reference GGUF 912/912 names+dims, 1 expected type diff (PLE Q8_0/Q5_0), 909/911 compared tensors byte-identical, 2 one-ULP `ssm_a` elements; dense/paged RTX 4080 regression hashes unchanged (`0668393e...` dense 32-token, `6545d742...` paged == dense 16-token); release `loki-cli` + `loki-engine --features fixtures --examples` builds succeed. Audit fixes verified: env-only real tests (zero banned project-name/path references repo-wide), K-quant fallback preserves Q8_0 PLE with preflight estimate matching output bytes, shared Qwen4 predicate, digest caveat, oversized optional generation_config warning in both tokenizer paths, checked arithmetic, deterministic config-matched sibling Engram detection, separated consumed/ignored/tensor counts, and stale-doc sweep. Details in `docs/MODEL_FORMATS.md` and `docs/PORTING.md`.
- Multi-format Phase B (`feat/formats-b`, M3 PyTorch `.bin` + M5 `loki convert`/legacy GGML/ONNX inspect, plus independent-audit fixes H1/H2/M1-M3/L1-L3): `cargo test --workspace` = **723 passed, 0 failed, 2 ignored** (721 unit/integration + 2 `loki-io` doctests; RTX 4080 zero skips; no-adapter run same passes with 100 skip lines). Tests: `loki-formats` 61 total (13 lib unit tests covering pickle/ZIP/arena/depth/convert atomic install/row limits, 4 `convert`, 15 `hf_mapping`, 10 `inspect` incl. ONNX caps/unknown sizes, 9 `safetensors`, 10 `torch_bin` incl. budget-before-decompress, 64 strided views budget, metadata-only inspect of valid/corrupt deflated dirs, warning-once), `loki-engine/tests/formats.rs` 14 (+2 PyTorch `.bin` HF-dir parity tests: dense F32/BF16 and interleaved `qwen3moe` materialization), `loki-cli/tests/formats_cli.rs` 7 (+1 deflated-torch convert budget test; +3 earlier: PyTorch `.bin` inspect/info/run parity, `convert` copy/f16/q8_0 logs + parity + overwrite/atomic failures, legacy GGML/ONNX inspect-only). `LOKI_GPU_ADAPTER=__no_such_adapter__` skip lines unchanged at 100. Real DSpark SafeTensors inspect unchanged; release dense/paged RTX 4080 regression unchanged (`0668393e...`). Details in `docs/MODEL_FORMATS.md`.

- Native Windows I/O + audit-fix follow-up (`feat/native-io`, merged master `e2231ba`/`29c7444`, see [`NATIVE_IO.md`](NATIVE_IO.md)): user-mode Win32 IOCP backend (`OverlappedFile`/`OverlappedEngine`/`OverlappedLink`, process-wide completion port, per-batch cancel ownership/ABA guard, shared-port multi-link scheduler, dedicated flush handle, partial-poll visibility), multi-block `OverlappedPageFetcher` (4/8/16/64 KiB), and runtime topology-discovered `par.rs` worker affinity (`LOKI_THREAD_AFFINITY`, default auto/on, fail-closed on multi-group >64-CPU systems; dense CPU decode +5.9% median, synthetic MoE decode neutral). No kernel/GPU driver, raw disk access, or GPU NVMe doorbells were added. Details/measurements in [`NATIVE_IO.md`](NATIVE_IO.md).
- Paged KV container engine audit follow-up (`feat/paged-native-io`, see [`PAGED_KV.md`](PAGED_KV.md) and [`NATIVE_IO.md`](NATIVE_IO.md)): `KvContainer` selects its disk engine via `LOKI_KV_PAGE_IO=auto` (default: 4 KiB pages use the retained single-block `IoLink`/`IoBatch` worker pipeline, restoring 4 KiB read/write throughput; 16/64 KiB pages use one multi-block `OverlappedFile` request per page with all pages of a chunk submitted together, up to 512 blocks = 2 MiB, native Windows IOCP with synchronous fallback) or explicit `iolink`/`iocp`/`overlapped`/`sync`/`sync_fallback` (invalid values fail container creation). Missing/wrong-size overlapped completions are replaced with fresh exact-page buffers and reported; `ensure_host_buffers` repairs mis-sized scratch and the manager clears scratch read/write buffers after container errors. `KvPagingStats.io_engine` (`serde(default)`) exposes `iolink`/`iocp`/`sync-multiblock` (`block` test seam) in `/props`. Bench (`examples/paged_io_bench.rs`, `Auto(policy)` row): Gen5 `C:` Auto 4 KiB read/write 957/1,136 MiB/s (IoLink restored vs 523/178 multi-block-only), 16 KiB read 943 -> 2,042 MiB/s (2.2x) but write regresses 1,236 -> 819 MiB/s (1.5x; force `iolink`), 64 KiB read 1,050 -> 5,624 MiB/s (5.4x), write 1,356 -> 3,446 MiB/s (2.5x); Gen4 `E:` 64 KiB read 653 -> 2,936 MiB/s (4.5x), write 1,427 -> 3,433 MiB/s (2.4x). Live Qwen2.5-0.5B RTX 4080 parity re-verified: 32-token output identical to baseline for 4 KiB resident/64 KiB streamed/`sync_fallback`/`iolink`, 4 KiB streamed (128 tokens) identical to baseline 128-token output, invalid env rejected, `/props io_engine` observed `iolink`/`iocp`/`sync-multiblock`; prior streamed 64-token bench 93.9 -> 119.8 tok/s and 6-slot/snapshot parity remain unchanged (64 KiB path unchanged). Adds 5 audit `kv_page` tests (29 total): 36/68 KiB non-divisor-K all-engine round-trips, `io_engine` stats/serde/Auto reporting, missing/wrong-size completion replacement, scratch repair, two-dirty-victim partial write-back failure/retry; env parsing covers aliases/invalid/Auto.
- `cargo test --workspace`: 592 unit/integration tests pass (GGUF 75 passed + 1 ignored AVX-512/AVX2 microbenchmark, CLI 13, tokenizer 7, engine 363 passed + 1 ignored manual synthetic MoE bench-fixture writer, registry 4, server 56, loki-io 74 [9 library unit tests: 3 portable + 6 Windows-only; 65 integration: 11 buffer, 9 memory, 8 file, 4 device, 17 engine, 16 overlapped/IOCP]) plus 2 loki-io doctests (594 passing test cases, 2 ignored helpers; no-adapter 95 skip lines; Phase 2C-2 Scope A adds 7 engine tests: 3 CPU + 4 GPU), also verified with `LOKI_SIMD=avx2` and `LOKI_SIMD=scalar`; includes 34 background-autosave engine tests (12 initial: scheduling/worker-offload and `flush_persistence` wait; bounded multi-slot queue; manual save waiting for an in-flight job and capturing latest state; restore/erase pending coordination without stale overwrite; clear cancel/wait/removal; write-failure warning + next-completion retry; worker panic release + poisoned pool recovery; engine-drop flush + restart; 3-slot concurrent flush + restart output parity; snapshot content parity across speculative/logprobs/stop paths; zero-token cancel removal; flush no-op without `prompt_cache_dir`; 12 audit-round tests: mixed-waiter `notify_all` wakeup; successful restore superseding queued autosave and removing stale auto file; successful-restore restart non-resurrection; validation-failed restore preserving pending autosave; clearing-epoch concurrent admitted request leaving no auto files; concurrent flush callers; dead-worker recovery with free slots; `flush_persistence` error on worker death; shutdown join-Err warning + synchronous pending flush; spawn-failure synchronous fallback; snapshot-write panic runner-poison recovery; worker runner-lock independence for other-slot decode (renamed; not actual snapshot-readback overlap); manual-save-preserves-queued-autosave is an extended initial test; plus 10 follow-up regressions: worker-death exit guard waking parked flush/save waiters; worker-death exit guard waking parked acquire and recovering multiple reserved slots; clear with dead-worker active job; clear waiting for synchronous fallback and preventing auto-file resurrection; panic-safe clearing-epoch reset; concurrent direct clear serialization; save wake-race `SlotBusy`; non-invalidating restore failure requeuing a canceled autosave; clearing epoch ending atomically with the final wipe (post-wipe completion enqueues/persists in the new epoch); non-invalidating restore failure after a concurrent clear not requeueing the canceled old-epoch autosave) and 2 serve tests for `/v1/cache/clear` admission serialization/409/spawn_blocking and concurrent `begin_request` non-serialization, plus updated autosave skip/reconcile/restart tests calling `flush_persistence()`, and the AVX-512 backend tests (auto-vs-forced per-type fallback, subprocess `LOKI_SIMD` env integration test, all 34 dot kernels AVX2/AVX-512 vs scalar on encoded/edge/zero-scale rows, masked element-wise tails, F16/BF16 special values, 5 bit-exact dequantize-row kernels, active-backend dequant, AVX-512 f32 row dot/selectors, ignored `bench_dot_backends`) and 12 runnable new CPU MoE tests (merged from `feat/cpu-moe` `b8ab804` at `9bc5e3f`: grouped batch prefill/verify/hybrid-prefix + fused decode bit-exact vs per-token reference, independent full-forward oracle, 88 fixture combos, Engine greedy/cache/snapshot/speculative parity; 1 ignored bench-fixture writer) and 126 new MoE tests (Phase 1 + Phase 2A raw experts + Phase 2B-1 + Phase 2B-2 + low-bit raw + batch-2 raw + batch-3 raw + batch-3 follow-up + review CPU-only tests: 7 `moe` routing, 23 `moe_cache` layout/planning/LRU/pack/raw-copy/resolve/malformed-metadata/up-only-K-dims/ring-plan tests incl. 2 Phase 2B-2 layer-aligned complete-cache plan/dedicated-slot tests (concrete fallback mapping-difference assertions), 10 planner/cache-aware/raw-format/zero-layer/ring-budget/default-slot-boundary tests (Phase 2B-2 updates the scratch lower-bound test for the 4-section route buffer and `(1+5*n_layer)*4096` fast-params upper bound), 54 `gpu_moe`/gpu/audit tests incl. 45 GPU tests through batch-3 follow-up for packed+raw cache invariance, batch/verify, forced wave/shard, hybrid, snapshots, poison/copy-failure, Q6_K negative-scale/handcrafted edge blocks, multi-slot raw concurrency, plus 6 CPU helper tests and 13 Phase 2B-2 fast-path tests [12 GPU: route kernel vs host semantics, route boundaries/max-geometry/stress (512x64, cap guard, n=1, 24 stress iterations), solo fast vs legacy + exact counters, all 9 original storage families x f16/int8 KV (now 58 storage cases incl. 28 raw types + 4 batch-3 multi-block solo fixtures + 10 odd-block fixtures) with exact per-chunk prefill/per-token counters, multi-block raw mixed with exact chunk counters, chunked prefill + verify rows with exact per-prefix/per-verify counter deltas, hybrid suffix + concurrent two-slot runners, fast-vs-fast bit-exact across 1/2 shard layouts, poison fail-stop at entry, ineligible partial cache (P=0) stays legacy, ready gate/legacy->fast transition/rewind, full-GPU forward_from_hidden fast+poison; + 1 CPU `moe_fast_dims_ok` predicate boundary test]; 1 config `MoeFastPath` lowercase serde/parse test; 10 engine MoE tests incl. Auto raw vs explicit packed formats and raw rejection plus 1 Phase 2B-2 GPU fast-path Auto vs Off/default-planner/counters test; 3 CLI parse tests (incl. help text assertions and Phase 2B-2 `--moe-fast-path`); 2 serve `/props` tests incl. raw-engine JSON stats and ring/perf fields plus `moe_fast_path` echo; plus 18 Phase 2B-1 tests: the 9 GPU upload-ring tests inside the 31 RTX tests [lifecycle, multi-miss parity, mixed ring/fallback waves, error-path poisoning incl. mid-wave cleanup and post-copy in-flight count, error-after-wave `ffn_submits`, panic mutex recovery/unmap, concurrent runners, packed parity, atomic disable-override path, profile off/on], 2 planner fixed-plan/default-slot boundary tests, and 7 additional tests [2 `moe_perf` counters/serde/profile-env, 2 `synth_moe` v2-fingerprint/smoke/sizes, 3 `moe_upload` depth/env/validate-args/stall-threshold pure tests]), including 18 Phase 2B-2 tests as listed above (2 `moe_cache`, 13 `tests_fast` [12 GPU + 1 CPU predicate], 1 config serde, 1 extended engine integration [Auto prompt-cache/snapshot/speculative], 1 CLI; route weights vs host measured 2.98e-8 edge / 5.96e-8 boundaries+stress, fast-vs-legacy worst 4.334e-4 across all 41 storage cases x f16/int8 KV, solo test bound 2e-2 with measured ~3.6e-7, batch/verify/hybrid/multiblock raw bound 1e-4, all-families sweep bound 2e-3, fast-vs-fast bit-exact across shard layouts, partial-cache Auto stays legacy with fast counters 0, full-GPU from_hidden fast+poison, all 45 GPU `gpu_moe` tests at that point skip cleanly under `LOKI_GPU_ADAPTER=__no_such_adapter__` (82 skip lines at batch-2/batch-3, 83 with the batch-3 follow-up full-scale test; 91 after Phase 2C-1's 8 new GPU tests); Phase 2C-1 adds 16 tests (8 CPU `moe_cache` partial-plan/property/complete-unaligned/edge/pinned-cache/preload/slot-not-key/wave-cap/serde tests, 7 RTX `tests_pinned` solo/chunked-verify/hybrid-multishard/poison-snapshot-multislot/slot-not-key/preload-failure/midcall-failure tests, 1 GPU engine partial-pinned prompt-cache/snapshot/preload-stats test) plus planner/serve assertions inside existing tests; low-bit + batch-2 + batch-3 raw add 1 GPU hybrid/snapshot/poison test + 6 low-bit CPU-only tests and 2 batch-2 CPU-only tests + 2 batch-3 handcrafted tests + 1 batch-3 shader wiring/constant test + 1 batch-3 follow-up full-scale (expert_value_scale=1.0) RTX solo parity test (IQ table layout/WGSL constants incl. IQ3, exhaustive RawQuantType::ALL/name/mapping over 28 variants, Auto/Raw resolution all 28 types + error text, handcrafted quant.rs dequant edges/finiteness, E8M0/nibble edge patterns, IQ fixture zero/extreme scale nibbles incl. IQ3, batch-2/batch-3 handcrafted finite/exact-value blocks incl. negative f16/f32 d, IQ3 end-of-table probes, odd-block Q2_0/Q1_0 rows, TQ1_0/TQ2_0/PTQ1_0 trit/pow3 and NVFP4 E4M3/E2M1 exact edges, nonzero sparse 0x38 and mixed [0x80,0x81,0x7F,0xFF] NVFP4 edge phases, independent E4M3 anchors and base-3 packing identity, low-risk WGSL NVFP4 var<private> KVALUES_FP4 LUT + TQ1_0/PTQ1_0 tail pow3 precompute/select re-verified bit-exact), RAW_CASES 7->52 and fast sweep 58 storage cases with measured CPU parity new types (low-bit + batch-2 + batch-3, conditioned fixtures at scale 0.5) prefill 0.0012-0.0040 / decode 0.0016-0.0054, full-scale (scale 1.0, fixed tokens) solo prefill 0.00343-0.00389 / decode max 0.00494-0.00570 argmax 7/7, handcrafted decode max 0.0066 (NVFP4 edge re-run 0.00292; all 52 pass), unchanged bounds), including 13 audit-fix regression tests (grammar oversized property/required names + enum/const literal limits + incremental key-trie terminal masks; serve 100 KB property-name schema rejection, Unicode-scalar `text_offset` non-stream/streaming incl. split UTF-8, canonical/no-leading-zero `logit_bias` keys; engine duplicate `logit_bias` rejection, panic-safe `SlotOpGuard` release, autosave skip-unchanged/reconcile/dirty tracking, `payload_bytes` = token table + KV rows, unrolled FNV-1a parity, streamed snapshot parts vs. `encode_snapshot` + atomic overwrite, concurrent snapshot writers/readers integrity, md uniform-alignment fallback, `PageTransform` dispatch-group limit, prefetch-scope consumer-panic deadlock regression), 20 paged-KV tests (11 `kv_page` CPU layout/container/manager/fault tests, 1 `gpu_paged` parameter-size test, 9 paged GPU bit-exact parity/audit tests on the RTX 4080 that skip cleanly under `LOKI_GPU_ADAPTER=__no_such_adapter__`, 3 engine paging tests, 1 CLI paging flag test, 1 serve `/props` `kv_paging` test), 13 paged-KV audit-hardening tests (clean-eviction `disk_valid`/no-I/O, table and partial-upload poisoning, mid-restore write-failure invalidation, container create cleanup, 250-step randomized reference parity, pool/aux planning, 16 MiB page budget, partial-tail/asymmetric-dim snapshots, restore-failure runner reset, poison/non-blocking cached stats and `/props` presence), 6 coordinator tests for multi-slot batched decode and 10 logprobs/logit_bias tests: 3 sampler tests (log-softmax/top-N values, masked `-inf`, tie ordering, chosen-token inclusion and top=0; logit-bias + penalty effective logprobs and validation; bias addition/errors), 2 engine tests (bias-before-JSON-mask ordering; end-to-end logprobs capture, `TokenLogprob` stream events, serde defaults/legacy omission, and engine bias validation), and 5 serve tests (logit_bias parsing/validation, chat/completions non-stream response shapes, chat/completions streaming chunk pairing and dedicated flush chunks, and helper coverage). The same run includes 25 GPU page-cache/LRU tests in `loki-engine` (12 `gpu_lru` tests: single-workgroup WGSL LRU vs. the O(1) `CpuLruRef` oracle on handcrafted cases, randomized capacities 1-64, 10k-key stress runs at capacities 256/512/1024, capacity 4096, `u32::MAX` keys, zero/prefix counts, replay/device-written inputs, `view()` read-only checks, invalid-input rejection, and 3 CPU-only reference tests; 13 `page_cache` tests: staging-ring wrap/`SubmissionIndex` waits, page-pool upload/download over 256 B/4 KiB/64 KiB pages, batch uploads beyond ring depth, `PageTransform` vs. CPU reference, serial/overlapped/prefetch pipelines across five configs, fetch-error propagation/recovery, config validation, and 4 `loki-io` block-file fetcher tests covering direct `BlockFileFetcher` reads for 4/8/16 KiB pages, `BlockWaveFetcher` `IoLink`/`IoBatch` windows, config/plan errors, and real containers feeding the GPU pipeline with out-of-range error propagation; the 17 GPU tests skip cleanly when no adapter exists). The prior 205 tests include 10 disk-persistent prompt cache + manual slot snapshot tests: 5 `slot_cache` tests (payload-size formula vs `kv_cache_bytes`, snapshot header encode/decode + bad payload length rejection, bad magic/version/tokens/dimensions/truncated-header rejection, atomic file roundtrip + checksum/trailing/truncated/corrupted-header errors + missing-file distinction, deterministic model fingerprint sensitive to file size/config/metadata), 1 forward KV-cache f16+int8 canonical snapshot round-trip test (exact bytes and scale bits, head-major scale transpose, partial-layer caches, wrong-length/out-of-range rejection, larger-capacity target), 2 engine integration tests using a synthetic tiny llama GGUF (save/restore/erase, empty-slot/out-of-range/busy refusals, corrupt/missing/tampered snapshot rejection without touching slot state, auto-persist load/restart/clear/corrupt-file warnings, int8 auto-persist restart, output equality on reused prefixes), and 2 serve filename-sanitizer tests (safe names, traversal/separators/control/reserved Windows device names/length). These are on top of the prior 195 tests, including 11 new tests for constrained JSON generation: 9 engine grammar
tests (object-mode/schema subset, union types, numbers/integers, enum/const, escapes/UTF-8 split
  across token boundaries, unsupported-schema errors, duplicate/comma pruning, structural-whitespace
  masking, synthetic-vocabulary token masks and greedy generation, whitespace-padded validation)
  and 2 tokenizer tests for the cached raw token-byte pieces (BPE/SPM parity with `decode_bytes`
  and the SentencePiece first-token space-prefix behavior), plus 2 engine GPU tests from the
  preceding commit. Speculative-decoding tests cover prompt-lookup suffix search (longest/most-recent
  match, shorter-ngram fallback, no match, tail never matched against itself, K cap), greedy
  verification with synthetic logits rows (all accepted + bonus, mismatch at first/middle position,
  penalty counts applied only for accepted tokens, bad shapes, original counts untouched),
  measured-cost profitability and the adaptive gate (cooldown doubling, probe, disable-for-request,
  productive-round reset, timing-spike tolerance, immediate backoff on weak rounds), greedy
  `greedy_token` equivalence with `sample_token`, AVX-512/AVX2 dequant bit-parity with scalar
  `dequantize_row` for Q4_0/Q5_0/Q8_0/Q4_K/Q6_K, CLI speculative flag parsing/validation, and server
  speculative counter accumulation. Six additional engine tests cover the multi-slot decode
  coordinator (solo fast path, batching and convergence from an in-flight solo peer, late arrival,
  panic/error recovery, >8-slot capping). The suite also includes 16 new tests for KV cache type/GPU-dim
  parsing, int8 quantize/dequantize bounds, zero/non-finite scale safety, CPU int8 attention parity
  vs f16, int8 KV byte accounting, GPU-layer planner synthetic budgets/boundaries/format and
  KV-type effects, Q8_0 GPU weight byte estimates, and CLI
  `--kv-type`/`--gpu-layers auto`/`--vram-budget-mib` parsing, plus 6 new tests for recipe
  policy/layer selection, fallback precedence/validation and CLI recipe/fallback parsing. Tests
  include AVX-512/AVX2-vs-scalar equivalence for all 34 SIMD dot kernels (28 block-quantized types on encoded random
  values, zero-scale/edge blocks) and 6 element-wise types (including tail lengths and empty rows),
  plus the batch f32 AVX2/AVX-512 kernels and selector, auto-vs-forced per-type fallback, subprocess `LOKI_SIMD` env test, F16/BF16 special values, masked element-wise tails, active-backend dequant, batched matmul vs per-token parity across quant types/batch sizes
  (including the parallel+transpose path), hand-derived
  dequantizer tests for all newly added quant types (Q8_1, Q8_K, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S,
  TQ1_0, TQ2_0, PTQ1_0, MXFP4, NVFP4, Q1_0, Q2_0) plus table sanity and `dot_row` parity checks,
  round-trip encode→dequantize tests with relative-RMSE tolerances for every supported type, exact
  packing tests for K-quants / ternary / FP4 / IQ blocks and even-parity sign masks, Q5_K/Q6_K
  regression tests, malformed-GGUF checked-size overflow rejection, builder alignment
  metadata/`with_alignment` validation, GGUF re-quantizer tests (metadata/tensor preservation,
  overwrite and same-path protection, row-parallel order, small/large serial-parallel parity, recipe
  more-bits layer selection, fallback precedence/compatibility/validation, strict incompatibility,
  streaming writer parity), CLI quantize type/recipe/fallback parsing, tokenizer round-trips
  (including streaming special-token preservation), chat/thinking/stop parsing, resumable local
  downloads, server message/block conversion, sampling validation, readiness/auth middleware,
  prompt-cache/prefill helpers, device parsing, and tool-call parser tests (streaming/non-stream
  whitespace parity across chunkings, pathological markup, template strip compatibility).
- **Background prompt-cache autosave (branch `feat/async-autosave`, on master `757bee3`; audit follow-up):** prompt-cache snapshot readback/FNV/fsync/rename moved off the request hot path onto an engine-owned `loki-autosave` worker thread (started at `Engine::load` when `prompt_cache_dir` is set **and** `prompt_cache` is enabled). `SlotGuard::drop` updates `cache_tokens`, marks the slot `draining` (still `busy`, removed from `free`), enqueues at most one job per slot (queue bounded by slot count; no coalescing needed because a draining slot is never reacquired) and returns before `Done`; the worker locks the reserved slot's runner without the pool mutex, streams the snapshot/removal to its auto file, drops the runner, then updates `persisted_tokens` and frees the slot. Identical-token completions skip enqueueing; zero-token completions with a stale auto file enqueue a removal job; snapshot byte/token payloads are unchanged (LOKI-KV1). All pool-condvar waits/notifications use `notify_all` so mixed acquire/reserve/flush/clear waiters cannot miss a released slot (audit High 1). `Engine::flush_persistence()` waits for queued/in-flight jobs (`Ok` even on recorded write failures; `Err` when the worker died, after recovering reserved slots); `Engine::drop` sets shutdown, drains queued jobs, joins the worker, records a warning on join error and synchronously flushes any still-reserved snapshots during shutdown recovery. `save_slot_to` waits for a queued/in-flight autosave to finish (never cancels it) and captures the latest completed state; `restore_slot_from` validates the snapshot against engine layout before reserving the slot, so validation errors preserve pending autosaves; a validated restore supersedes a queued autosave (waits for an in-flight one), removes the stale auto-persist file and marks persisted state known-empty/unknown, a non-invalidating backend restore failure leaves state unchanged and requeues the canceled autosave only if no clear claimed a new epoch since reservation, and invalidating failures clear the slot and tracking; `erase_slot_cache` supersedes (cancels queued, waits in-flight) and removes its auto file. Because the worker releases a freed draining slot to the shared free list and wakes all waiters, a woken save/restore can still return `slot_busy` if another request claims the slot first. `clear_prompt_cache` sets a `clearing` epoch and increments `clear_epoch` under the pool mutex so completions during clear never enqueue old-epoch jobs, cancels queued jobs, waits until `jobs.is_empty() && active_job.is_none() && sync_persist_inflight == 0`, removes files, applies persisted tracking, wipes any cache tokens written by requests admitted during clearing, then clears the flag atomically with that final wipe under the same pool lock (`ClearingGuard::disarm_locked`; Drop still resets on unwind); concurrent direct clear callers serialize on the epoch, and synchronous fallback writes recheck `clearing` after writing so a late write cannot resurrect an auto file; serve `/v1/cache/clear` serializes against request admission via an async admission mutex (409 `cache_busy` while active) and runs the blocking clear on `spawn_blocking` (audit Medium 3, Low 5). Worker write errors and caught panics (including a snapshot panic while holding the runner lock, whose poisoned mutex is recovered) record `persistence_warnings()`, set `persisted_tokens` to `None` so the next completion retries, keep the worker alive, and always release the slot; all pool/warning locks recover poisoning. Worker liveness is sampled under the pool mutex as `JoinHandle::is_finished() || worker_exited`: an outer exit guard on the worker thread recovers reserved slots, sets `worker_exited` (recording the warning under the pool mutex) and `notify_all`s parked flush/save/acquire/clear waiters even while the thread unwinds; dead-worker recovery runs in `acquire_slot` even when free slots exist, in manual reserve/clear/flush, and in `SlotGuard::drop`, which falls back to synchronous persistence if the worker is unavailable (clear waits for such writes); spawn failure falls back to synchronous saves with a warning (audit Medium 4); `PersistenceWorker::drop` shutdown-recovery writes are per-slot `catch_unwind`-guarded. No GPU/disk I/O or fsync runs while holding the pool mutex; nested lock order is runner -> pool (or pool alone), and worker finalization locks only pool after dropping the runner. Live release `loki serve` audit re-run (RTX 4080 Vulkan + Gen5 `C:`, Qwen2.5-0.5B f16 KV, ctx 1024, `--prompt-cache-dir`, 440-token prompt + 8 `ignore_eos` completion tokens, changed suffix each request, 15 requests x 3 alternating trials): **6 slots waiting for `/slots` idle between requests** — sync baseline `757bee3` changed-cache latency median 73.05 ms (mean 73.98, range 68.64–92.85, trial medians 73.44/73.81/71.16) vs async median 65.38 ms (mean 67.06, range 61.98–85.39, trial medians 68.39/64.66/64.83), i.e. **-7.67 ms median (-10.5%)**; snapshots 5,494,604 bytes / 447 tokens; worker completion lag median 10.9–19.2 ms per trial (max 28.2–34.8 ms) vs 0.56–0.62 ms poll overhead; identical repeats 47.8–49.3 ms baseline / 52.1–60.0 ms async with auto-file SHA-256/mtime/size unchanged; restart restored cached slot (`cached_tokens: 439`, identical output), erase removed its auto file and cleared the slot, clear left zero auto files/cached tokens, post-clear restart restored zero cached tokens, no warnings. (The initial commit benchmark measured 82.90 vs 68.90 ms = -14.0 ms / -16.9% with 25 requests/trial; report both given shared-machine variance.) **Single-slot (`--max-concurrency 1`) back-to-back changed requests** are effectively unchanged: baseline median 70.19 ms/request (total wall 1129.7/1076.4/1044.3 ms for 15 requests) vs async median 68.60 ms/request (total wall 1076.9/1046.8/1032.6 ms; worker tail lag 23.7/22.8/10.8 ms) because request `i+1` waits on the draining slot; isolated single-slot changed requests on an idle slot still return before the snapshot (async median 62.47 ms vs baseline 70.50 ms, then 10.8–23.7 ms tail snapshot). Limitations: one worker serializes snapshot throughput (bursts of changed requests queue behind it while slots drain; queue bounded by slots), draining slots show `busy`/`is_processing=true`, single-slot sequential throughput does not improve, and engine shutdown joins the worker after draining (no forced timeout if a backend snapshot blocks). Tests: 34 engine background-autosave tests (12 initial + 12 audit-round tests [notify_all mixed waiters, restore supersede/stale removal, restart non-resurrection, validation-failed restore preservation, clearing-epoch race, concurrent flush callers, dead-worker recovery with free slots, flush error on worker death, shutdown join-Err sync recovery, spawn-failure fallback, snapshot-panic runner-poison recovery, worker runner-lock independence (not actual snapshot-readback overlap); manual-save preservation is an extended initial test] + 10 follow-up regressions [worker-death exit guard waking parked flush/save waiters, worker-death acquire wakeup + multiple reserved-slot recovery, clear with dead-worker active job, clear waiting for synchronous fallback, panic-safe clearing epoch, concurrent direct clears, save wake-race slot_busy, non-invalidating restore-failure autosave requeue, atomic clearing-epoch end with final wipe, concurrent-clear restore failure not requeueing stale autosave]) + 2 serve tests (clear admission/409/spawn_blocking and concurrent begin_request non-serialization); latches use test-only pool waiter counters instead of recv timeouts. Paged-KV snapshots use the same worker/draining/flush semantics (existing paged restore-failure test passes).
- **`loki quantize` verified on real models:** converting `smollm2-135m-instruct` Q4_K_M → Q8_0 took
  0.52 s (100.57 → 138.10 MiB; 196 tensors re-encoded, 76 copied unchanged [15 already Q8_0 + 61
  non-matrix], 0 kept incompatible; 272 tensors total) and greedy output matched the original model
  (` Paris.\n\nThe capital of France.\n\n\nThe capital of France`). Converting
  `qwen2.5-0.5b-instruct` → Q4_K took 0.60 s (468.64 → 455.78 MiB): 12 matrices re-encoded, 133
  copied unchanged, 146 kept incompatible because row length 896 is not divisible by 256 (including
  `token_embd.weight`, `output.weight`, q/k/v/o and gate/up; FFN-down rows of 4864 were converted);
  the mixed-type output loaded and produced coherent greedy text. CLI failure cases verified:
  existing output without `--force`, unknown target (lists valid types), input==output with
  `--force` (file unchanged), and `--force` overwrite with hyphen/case alias (`--to Q8-0`). A
  malformed 96-byte GGUF declaring tensor dims `[2^61, 2]` as F32 (overflowing the byte-size
  calculation) is rejected with exit code 1 and `quantization error: byte size overflow for F32
  with 4611686018427387904 values`, leaving no output file (previously `capacity overflow` panic).
  Mixed recipe + fallback smoke on `qwen2.5-0.5b-instruct` (release):
  `quantize ... --to q4_k_m --fallback q5_0` took 0.63 s and produced 468.64 → 419.46 MiB with
  16 tensors re-encoded to Q4_K/Q6_K (8 already target), 146 fallback Q5_0, 129 copied unchanged
  (121 F32 norms), 0 kept incompatible. Tensor types were 12×Q4_K (`blk.0..11.ffn_down.weight`),
  12×Q6_K (`blk.12..23.ffn_down.weight`), 146×Q5_0 (row-896 attention/gate/up including
  `output.weight`/`token_embd.weight`) and 121×F32; CPU greedy 16 tokens produced
  ` Paris. It is the largest city in the world. It is also the capital`. Without `--fallback`:
  16 quantized, 129 copied, 146 kept incompatible (row length 896 not divisible by 256), file size
  unchanged at 468.64 MiB, and the output loaded and produced ` Paris. It is the largest city in
  Europe and the second largest in the world`.
- **GPU backend verified on NVIDIA GeForce RTX 4080 (Vulkan, release build):** (see also the INT8
  KV, auto-planner and GPU decode-fusion verification below) after kernel fusion and packed GPU
  weights — SmolLM2-135M ~160–175 tok/s decode (f16, median 169.1); Qwen2.5-0.5B ~176–190 f16
  (median 180.6), ~180–193 q8_0 (186.2), ~128–135 f32 (129.0); Qwen3-0.6B ~126–136 f16 (127.7)
  (64-token greedy bench, ctx 512, spot/variable runs).
  Greedy 16-token raw outputs on all three models were byte-identical between CPU, full GPU
  (`--gpu-weights f16` and `f32`) and hybrid backends. The full OpenAI/Anthropic/llama.cpp server
  test suite passed with `--device gpu` and with 6 slots. GPU load times were 0.8–1.7 s; weights are
  dequantized once on the GPU to f16 (default, ~2 bytes/parameter) or f32 and shared across slots;
  per-slot GPU KV is packed f16 (2 bytes/value) or int8 with `--kv-type int8`.
- **Partial GPU offload verified (`--gpu-layers`):** `--gpu-layers 8` (f32 and f16 weights) on
  smollm2-135m, qwen2.5-0.5b and qwen3-0.6b produced greedy output identical to CPU and full GPU;
  `--gpu-layers 0` ran CPU, `--gpu-layers 99` ran full GPU; `--device auto --gpu-layers 8` selected
  the hybrid backend. A 6-slot hybrid server (`qwen2.5-0.5b`, `--gpu-layers 8 --gpu-weights f32`)
  reported the hybrid backend in `/props`, answered two completions with HTTP 200 (`" Paris. It is"`),
  and the second call reported `cached_tokens: 4`. Measured qwen2.5-0.5b decode after the CPU/hybrid
  decode optimization: CPU ~46–56 tok/s, hybrid 8 layers ~78–87 tok/s (f16; q8_0 ~76–83), full GPU
  f32 ~128–135 tok/s (median 129.0), f16 ~176–190 tok/s (median 180.6; see the GPU decode-fusion
  bullet below for paired measurements).
- **GPU decode dispatch fusion verified (`a805ea7`, RTX 4080, Vulkan, release):** decode fuses Q+K+V
  projections (`qkv_fused{_f16,_q8}.wgsl`), RoPE + KV store (`rope_kv_store{_i8}.wgsl`, both packed
  f16 and INT8 KV) and Qwen3 Q/K RMSNorm (`qk_norm.wgsl`) into one dispatch each. Per-layer decode
  passes 11 → 8 (13 → 9 Qwen3); dispatches/token: Qwen2.5 267→195 (−27.0%), Qwen3 367→255 (−30.5%),
  SmolLM2 333→243 (−27.0%), hybrid `--gpu-layers 8` 90→66 (−26.7%). Paired 64-token decode medians
  (baseline `c8ca8ed` → fused): Qwen2.5 f16 143.1→180.6 tok/s (1.26×), f32 112.0→129.0 (1.15×),
  q8_0 146.0→186.2 (1.28×); SmolLM2 f16 136.5→169.1 (1.24×); Qwen3 f16 91.0→127.7 (1.40×); hybrid
  8 f16 73.5→72.9 (flat; CPU prefix dominates). Greedy outputs stayed identical to baseline across
  all 3 models × f16/f32/q8_0, hybrid 8 f16/q8_0, INT8 KV Qwen2.5+Qwen3, auto-planned hybrid and
  the 169-token batched prefill prompt. Two engine tests added (row-grid coverage to the 65535
  boundary, fused host/WGSL uniform layout sizes); old unfused `rope.wgsl`/`kv_store*.wgsl` decode
  shaders remain in the shader directory unused.
- **Continuous multi-slot batched GPU decode verified (`feat/continuous-batch`, RTX 4080 Vulkan,
  release):** full-GPU slots share a KV pool and activation arena; the coordinator batches 2–8 active
  decode rows into one multi-row step (single compute pass, ~195 dispatches for Qwen2.5, fused
  multi-row QKV + 256-thread gate+up+SwiGLU matching solo accumulation/reduction order; metadata-driven
  RoPE+KV, f16/int8 attention and QK-norm shaders; int8 KV required matching the solo 256-thread
  reduction order to stay bit-exact). Solo 64-token ctx-512 f16 bench stayed within noise (baseline
  median 234.4 vs new 231.8 tok/s over 3 runs × 2; q8_0 +0.3%, int8 KV +0.3%, f32 −0.7%); short and
  157-token prompt outputs identical, prefill ~flat (~350 tok/s steady). 6-slot server, six prompts ×
  64 tokens, 7 rounds, aggregate baseline → new: n=2 258.2 → 386.8 tok/s, n=4 259.4 → 637.7, n=6
  291.4 → 915.9 (3.14×; per-request median latency 1296 → 415 ms), shared-prompt n=6 292.1 → 929.7
  (3.18×, cached 4 tokens per slot). All greedy responses (text, finish, usage) byte-identical to
  baseline across every round; int8 KV, q8_0, f32, Qwen3-0.6B, SmolLM2-135M, `--speculative prompt`
  (and int8+spec, identical to `--speculative off`), auto-planned hybrid (unbatched, identical),
  mixed lengths/stop strings, streaming, cancel, rapid sequential requests, seeded sampling and
  constrained JSON under speculation all matched baseline. Caveats: CPU/hybrid/single-slot/oversized
  pools are unbatched; at most 8 rows per batch; prefill/verify are not coalesced across slots; the
  planner estimate omits the shared activation arena/logits staging scratch; prompt caches remain
  per-slot.
- **Post-merge (`4a51f03`) integration verified (RTX 4080 Vulkan, release, Qwen2.5-0.5B):** slot
  snapshots/restore on the 6-slot shared GPU KV pool: `--prompt-cache-dir` with f16 and int8 saved 6
  slot files, restored all 6 slots on restart (`/slots` cached > 0), and repeating 6 concurrent
  prompts gave identical outputs with per-slot `cached_tokens` > 0 (single prompt cached 0 → 4,
  ` Paris. It is`). Manual `POST /slots/{id}?action=save|restore|erase` (f16 and int8) saved an idle
  slot while another decoded (200), rejected save/restore of the busy slot (409), erased to
  `cached_tokens` 0 and restored the cached prefix and identical output. Concurrent logprobs
  (`--speculative prompt`, 6 chat × `logprobs:true, top_logprobs:2`, 3 completions × `logprobs:2`,
  max_tokens 16) matched master baseline content, tokens, bytes, offsets and all logprob/top values
  with max absolute difference 0.0; mixed concurrent `logit_bias` requests matched baseline (bias
  -100 on ` Paris` flipped Paris→Lyon). Post-merge 5-round 6-agent f16 bench: n=6 294.8 → 927.4 tok/s
  (3.15×), n=4 2.25×, n=2 1.46×, shared n=6 292.0 → 947.2 (3.24×), outputs byte-identical; int8 2.14×
  identical; `--speculative prompt` identical to baseline off (1.95× wall); constrained JSON
  valid/identical; solo short prompt and auto-planned hybrid identical.
- **Packed Q8_0 GPU weights verified (`--gpu-weights q8_0`, RTX 4080, Vulkan, release):** weights are
  re-encoded at load time into per-row Q8_0 blocks (32 int8 quants + f32 scale = 9 bits/value,
  ~1.78x smaller than f16, ~3.56x smaller than f32) with dedicated WGSL matvec/gate+up+SwiGLU/embed
  kernels. Greedy 16-token raw completion matched CPU/f16 exactly on Qwen2.5-0.5B and
  SmolLM2-135M (SmolLM2 also at 48 tokens), including Qwen2.5-0.5B `--gpu-layers 8/16` hybrid and
  `--device auto`. Qwen3-0.6B matched for 12 tokens then picked `country` vs `Republic` in a near-tie
  phrase (other prompts matched exactly), consistent with 8-bit quantization noise. Steady-state
  64-token decode (ctx 512, 4 runs): Qwen2.5-0.5B f16 ~147–153 tok/s, q8_0 ~156–159 tok/s, f32
  ~114–125 tok/s; SmolLM2-135M f16 ~140–148 tok/s, q8_0 ~142–148 tok/s, f32 ~135–138 tok/s. Upload
  quantization is now parallelized across rows with Rayon: Qwen2.5-0.5B q8_0 load dropped from
  ~8.8 s (serial) to ~3.1 s, comparable to ~3.4 s for f16 upload. A 6-slot Q8_0 server
  (`qwen2.5-0.5b`, ctx 512) reported 6 slots in `/props`, answered both completions with HTTP 200,
  and reported `cached_tokens: 4` on the repeat call.
- **Batched GPU prompt prefill verified (full-GPU path, RTX 4080, Vulkan, release):** full-GPU
  prefill processes up to 32 tokens per chunk with 8-token weight-reuse tiles in batched matvec,
  gate+up+SwiGLU, embedding, RMSNorm, RoPE and KV kernels; attention runs per token and only the
  last prompt token runs the vocabulary head. Short-prompt (16-token) and 221-token greedy outputs
  matched the previous token-by-token GPU binary exactly for f16, f32 and q8_0 across all three
  models; Qwen2.5-0.5B's 221-token output also matched CPU (` Which of the following is true about
  Paris`) and hybrid `--gpu-layers 8` (f16/f32/q8_0) still matched. Qwen2.5-0.5B 221-token prefill
  (3 runs, ctx 1024): f16 ~256–267 tok/s (~828–861 ms) → ~429–612 tok/s (~361–516 ms, ~2.2x);
  q8_0 ~241–256 tok/s (~864–916 ms) → ~483–701 tok/s (~315–458 ms, ~2.4x); f32 197 → 551 tok/s
  (~2.8x, single runs). Single-run long-prompt prefill: SmolLM2-135M f16 871→225 ms, q8_0 871→459 ms;
  Qwen3-0.6B f16 1353→359 ms, q8_0 1115→401 ms. A 6-slot q8_0 server with the 221-token prompt
  reported `cached_tokens: 0` then `220` (prompt-1) on repeated non-stream requests with HTTP 200,
  streamed SSE with HTTP 200, and showed cached prefixes in `/slots`; a 118-token prompt reusing 110
  tokens also returned HTTP 200. Hybrid batches its CPU prefix only (GPU suffix token-by-token).
- **Batched CPU + hybrid prefill verified (release, Ryzen 9 7950X / RTX 4080, long prompt 156–164
  tokens, ctx 1024, max-tokens 8, temp 0):** dense CPU prefill output stayed identical to the
  previous token-by-token binary on all three models: SmolLM2-135M 33.1–34.3 → 75.6–77.5 tok/s
  (~2.2–2.3×), Qwen2.5-0.5B 12.1–12.2 → 54.1–53.1 tok/s (~4.4×), Qwen3-0.6B 10.9–10.8 → 32.4–29.5
  tok/s (~2.8×). Short-prompt CPU outputs identical and speed matched baseline (batches < 8 use
  per-token SIMD kernels on fused types). Hybrid `--gpu-layers 8` Qwen2.5-0.5B long prompt: f16
  16.3–17.0 → 64.0–66.9 tok/s (~4×), q8_0 17.1 → 69.1 tok/s (~4× single run), outputs identical and
  decode works. A 2-slot CPU server repeating a 5-token completion gave HTTP 200 twice with
  `cached_tokens` 0 → 4. Dense `BatchScratch` adds a few MB per dense slot; MoE chunks now use the
  same batched pipeline with exact grouped-token experts (see `docs/MOE_CPU.md`).
- **INT8 KV cache verified (`--kv-type int8`, release, RTX 4080 / Ryzen 9 7950X):** KV bytes per
  8192-token slot dropped from 96.00 → 51.00 MiB (Qwen2.5-0.5B), 180.00 → 95.62 MiB
  (SmolLM2-135M), 896.00 → 462.00 MiB (Qwen3-0.6B) — 53.1% of f16 including per-head scales.
  Short prompt (`The capital of France is`, 16 greedy tokens): Qwen2.5-0.5B f16 CPU = GPU
  ` Paris. It is the largest city in Europe and the second largest in the world`; int8 CPU = GPU
  ` Paris. It is the largest city in the world. It is also the capital`. SmolLM2-135M was identical
  across CPU/GPU × f16/int8. Qwen3-0.6B f16 CPU = GPU (`... Republic of France.`); int8 CPU and
  int8 GPU drifted at near-ties (`... which other country? A` vs `... the country of the same`),
  coherent, no NaN/garbage (CPU/GPU quantization rounding differs slightly: half-away-from-zero +
  `1/(amax/127)` vs WGSL round-to-even + `127/amax`). Long prompt (180 tokens, 24 greedy tokens,
  `What river runs through Paris?`): Qwen2.5-0.5B f16 output identical across CPU, full GPU and
  hybrid 8/16; int8 output (`The river that runs through Paris is the Seine. The Seine is a major
  river in France that flows through the`) identical across CPU, full GPU and hybrid 8/16.
  SmolLM2-135M CPU int8 / GPU f16 / GPU int8 matched; Qwen3-0.6B f16 CPU = GPU, int8 variants
  differed only in near-tie phrasing/distractors. GPU int8 shaders are also exercised by the
  full-GPU batched prefill path (180-token prefill > 32-token chunk). Speed: Qwen2.5-0.5B GPU
  steady-state decode (`bench --max-tokens 64 --ctx-size 512 --runs 3`) f16 ~140.6–146.7 tok/s vs
  int8 ~131.9–138.0 tok/s; 180-token GPU prefill 722 vs 514 tok/s; int8's win is memory, not speed.
  A 6-slot int8 server (`qwen2.5-0.5b --device gpu --gpu-layers auto --vram-budget-mib 14000
  --kv-type int8 --ctx-size 1024 --max-concurrency 6`) reported `total_slots: 6`, `kv_type:"int8"`,
  `gpu(auto): 24 GPU layers ... kv 38.2 MiB int8 ...`, and returned the CLI int8 completion with
  `cached_tokens` 0 → 4. Hybrid CPU prefix + GPU suffix int8 matched CPU/full-GPU int8 exactly.
- **Auto GPU-layer planner verified (`--gpu-layers auto`, `--vram-budget-mib`, release, RTX 4080):**
  Qwen2.5-0.5B f16 1 slot default ctx: 14000 MiB → full GPU 24/24 (1431.7 MiB est.); 900 MiB →
  `hybrid(auto): 17 GPU layers (last) + 7 CPU layers` (894.3 MiB; next layer 930.0); 700 MiB → 11
  GPU layers (680.2 MiB); 400 MiB → 3 GPU layers (394.8 MiB); all greedy outputs identical to the
  CPU/full-GPU reference. 250 MiB with `--device gpu` errors (0 layers fit; 1 would need 323.4
  MiB); 100 MiB with `--device auto` falls back to CPU with an explanatory label. With int8 KV the
  same 900/700 MiB budgets choose 18/12 GPU layers (892.9/691.1 MiB) vs 17/11 for f16 and all match
  full-GPU int8 output. `--gpu-weights q8_0 --gpu-layers auto --vram-budget-mib 800` chose 23 GPU
  layers (668.7 MiB; full needs 853.3) and matched full-GPU q8_0 output. 6-slot Qwen3-0.6B at ctx
  16384 with a 12000 MiB budget: f16 chose hybrid 25/28 layers + 3 CPU (KV 9600 MiB f16, est.
  11726.3 MiB) and answered a completion; int8 chose full 28/28 GPU layers (KV 5544 MiB int8, est.
  7381.5 MiB) and ran. `LOKI_KV_TYPE=int8 LOKI_GPU_LAYERS=auto LOKI_VRAM_BUDGET_MIB=900` gave the
  same 18-layer plan; `--vram-budget-mib 0` is rejected by the CLI parser.
- **CPU + hybrid decode optimization verified (paired runs, release, 64 decode tokens, ctx 512,
  temp 0):** baseline `81190dc` vs optimized binary — CPU decode: SmolLM2-135M 31.3–32.6 →
  127.6–136.6 tok/s (~4.1×); Qwen2.5-0.5B 11.9–12.0 → 46.2–56.0 tok/s (~4.3×); Qwen3-0.6B
  11.7–11.4 → 44.9–46.7 tok/s (~4.0×). Hybrid Qwen2.5-0.5B `--gpu-layers 8`: f16 17.6–18.1 →
  84.1–86.6 tok/s (~4.8×); q8_0 17.4–18.3 → 77.8–80.1 tok/s (~4.4×). Short 16-token greedy outputs
  identical to baseline on all three models and all backends; long 168-token CPU prompt output
  identical (` The quick brown fox jumps over the lazy`), prompt tok/s 48.7–50.9 → 68.2–76.0.
  Full-GPU f16 decode unchanged within run-to-run noise. 2-slot CPU server repeat returned HTTP 200
  twice with `cached_tokens` 0 → 4. Also fixed GPU error paths to roll back the GPU position if
  `read_logits` fails and to rewind both CPU and GPU positions on hybrid errors. Units/threading
  details are in the CPU SIMD/threading row above; attention f32 KV gather buffers cost
  ~`capacity * (key_len + value_len) * 4` bytes per active scratch.
- **Quantized AVX2/FMA dot kernels verified (release, CPU decode 64 tokens, ctx 512, temp 0, median
  of 3 paired runs):** models were created with `loki quantize <model> --to <type> --output <tmp>
  --force` and benchmarked against the pre-change release binary (scalar fallback for these types):

  | Model → target | Baseline tok/s | AVX2/FMA tok/s | Speedup |
  |---|---:|---:|---:|
  | Qwen3-0.6B → Q5_K | 9.51 | 38.66 | 4.07× |
  | Qwen3-0.6B → Q3_K | 7.36 | 44.49 | 6.04× |
  | Qwen3-0.6B → Q2_K | 7.87 | 42.61 | 5.41× |
  | Qwen3-0.6B → IQ4_XS | 8.14 | 52.58 | 6.46× |
  | Qwen2.5-0.5B → Q4_1 | 13.19 | 54.04 | 4.10× |
  | Qwen2.5-0.5B → Q5_1 | 9.54 | 47.37 | 4.97× |
  | Qwen2.5-0.5B → IQ4_NL | 10.20 | 59.03 | 5.79× |
  | Qwen2.5-0.5B → MXFP4 | 10.26 | 78.73 | 7.67× |
  | Qwen2.5-0.5B → NVFP4 | 11.09 | 61.13 | 5.51× |

  Greedy 16-token raw outputs (`The capital of France is`) were byte-identical between baseline and
  new kernels for all nine converted formats; Qwen3 Q2_K's degraded 2-bit text was identical on
  both. `engine/src/forward.rs::dot_row_uses_simd` now delegates to
  `loki_gguf::quant::dot_simd_supported`, synchronizing the batch `< 8` per-token fallback with
  `try_dot` (`F16` requires F16C under AVX2; AVX-512 F16 uses `vcvtph2ps`; non-x86_64/no SIMD
  returns false; current AVX-512 numbers are in `docs/CPU_AVX512.md`).

- **Speculative decoding verified on the merged tree (release, RTX 4080 Vulkan + Ryzen 9 7950X):**
  greedy outputs of `--speculative off` vs `prompt`/`auto` are identical on all three models for
  the 16-token `The capital of France is` prompt on CPU, GPU f16 and GPU q8_0, and for a 64-token
  repeat prompt (raw and chat) on all three backends; `max_tokens` 1–7, stop strings cutting inside
  verified batches, immediate EOS, greedy penalties and non-greedy `temperature 0.8 --seed 42`
  (byte-identical, speculation disabled) all match `off`. INT8 KV (`--kv-type int8`): the GPU short
  prompt matches the int8 baseline (` Paris. It is the largest city in the world. It is also the
  capital`); a 64-token repeat chat is identical between `off` and `prompt` on full GPU int8
  (184.5 → 342.0 tok/s, 9 rounds, 53/53 drafts), CPU int8 (74.7 → 105.8 tok/s) and hybrid
  `--gpu-layers 8` int8 (103.1 → 107.6 tok/s, 2 rounds, 12/12 before the cost gate backed off).
  Hybrid f16 (116.2 → 111.2 tok/s, 2 rounds, 12/12) and `--gpu-layers auto --vram-budget-mib 900
  --ctx-size 1024` (label `hybrid(auto): 19 GPU layers (last) + 5 CPU layers`; f16 and int8) are
  output-identical; with the faster CPU prefix the token-by-token GPU suffix in hybrid verification
  is no longer clearly profitable, so the gate backs off after two rounds. Draft-model self-check
  (`--speculative draft --draft-model smollm2-135m-instruct`, 100% acceptance, 2 rounds 12/12;
  slower: CPU short 243.7 → 152.5 tok/s, GPU short 274.7 → 172.1 tok/s) is identical on CPU and
  GPU; strict compatibility still rejects Qwen2.5-0.5B + Qwen3-0.6B (token 151665 `[PAD151665]` vs
  `<tool_response>`) and SmolLM2 + Qwen (vocab size). On the repeat-heavy chat request
  (Qwen2.5-0.5B, 64 tokens, K=6, medians) `prompt` raised decode from 224.1 → 423.2 tok/s on GPU
  f16 (1.89×), 79.4 → 107.7 tok/s on CPU f16 (1.36×) and 239.9 → 421.9 tok/s on GPU q8_0 (1.76×),
  with 9 rounds and 53/53 drafts accepted (5.89 per round); K=8 reached 2.19× / 1.51× / 1.85×. On
  the generic 64-token prompt `The city of Paris is known for`, `prompt` was −4.0% (Qwen2.5 GPU
  f16) / −6.2% (Qwen2.5 CPU) from one unproductive 6-draft probe before the gate backed off, so
  speculation stays opt-in (default `off`). Server smoke (`qwen2.5-0.5b`, GPU, `--speculative
  prompt --port 18101 --max-concurrency 2`): `/props` exposed speculative mode/draft_max and
  `kv_type`; repeated `/v1/chat/completions` returned identical text with `cached_tokens: 79` on the
  second call; `/stats`, `/metrics` (`loki:speculative_rounds_total`,
  `loki:draft_tokens_offered_total`, `loki:draft_tokens_accepted_total`) and `/v1/load` counters
  accumulated (5 rounds, 30/30 drafts on the last generation). CPU row-reuse verification runs on
  the low-latency decode pool with a thread-local dequant row and uses the active KV type (f16 or
  int8); GPU `verify_tokens` selects the f16 or int8 batch KV/attention shaders and KV layout.
  Grammar + speculation (post-JSON-constraint merge): on CPU, Qwen2.5-0.5B, a `json_schema` request
  (`city`/`population_millions`/`capital`) against `--speculative prompt` returned HTTP 200
  `finish_reason: "stop"` with schema-valid, repeatable content identical to a `--speculative off`
  server; `/stats` reported `speculative_rounds: 0` and `/v1/load` speculative counters stayed 0,
  while plain chat on the same server speculated (5 rounds, 30/30 drafts) and matched `off`; a
  streaming `json_object` request produced valid JSON and unsupported schema keywords returned
  `400`. GPU f16 short prompt stayed identical and a 3-run repeat chat gave off 221.3 → `prompt`
  405.0 tok/s (1.83×, 9 rounds, 53/53 drafts); GPU int8 repeat chat off 185.3 → prompt 308.0 tok/s
  (identical output) and auto-planned hybrid `--gpu-layers auto --vram-budget-mib 900` matched
  `off` with the `hybrid(auto): 19 GPU layers (last) + 5 CPU layers` label.
- CPU/GPU quantization note: `e8m0_half` returns `2^(e-128)` (so `e=127 → 0.5`, `e=128 → 1.0`),
  matching ggml's `ggml_e8m0_to_fp32_half`; NVFP4 scales use `ggml_ue4m3_to_fp32` (×0.5).
- **Tool-call parsing verified (Qwen3-0.6B, GPU, release, 2 slots, ctx 1024):** OpenAI
  `/v1/chat/completions` with a `get_weather` tool returned HTTP 200 `finish_reason:"tool_calls"`,
  `content:null`, and `tool_calls:[{"id":"call_...","type":"function","function":{"name":
  "get_weather","arguments":"{\"city\":\"Paris\"}"}}]` (`completion_tokens:19`); streaming returned
  role chunk → `delta.tool_calls` chunk → finish_reason `tool_calls` → usage chunk with
  `cached_tokens:163` → `[DONE]`, with no `<tool_call>` markup leaked. Anthropic `/v1/messages`
  returned a `tool_use` block (`input:{"city":"Paris"}`, `stop_reason:"tool_use"`), and streaming
  produced `message_start` → `content_block_start(tool_use)` → `input_json_delta` →
  `content_block_stop` → `message_delta(stop_reason:"tool_use")` → `message_stop`. Two-turn
  histories (assistant tool call + tool result) returned HTTP 200 final answers on both APIs; plain
  no-tool chat and `/v1/completions` were unchanged. Serve tests: 41 pass (27 new
  parser/API/SSE/template tests plus a speculative counter test). A serve-side template fallback rewrites supported
  `.strip`/`.lstrip`/`.rstrip` calls (no argument or one literal `'\n'`, `"\n"`, `' '`, or `" "`
  argument, outside strings/comments) to `trim` when minijinja reports the missing method (needed
  for Qwen3 tool-history templates; `trim` is stronger than Python's exact strip).
- **Constrained JSON output (`response_format`) verified (CPU, release, Qwen2.5-0.5B-Instruct,
  ctx 1024, `temperature: 0`):** OpenAI `/v1/chat/completions` with
  `response_format: {"type":"json_object"}` and `"List three colors as JSON."` returned HTTP 200,
  `finish_reason: "stop"`, and a parseable object
  `{"colors":[{"name":"Red","hex":"#FF0000"},{"name":"Blue","hex":"#0000FF"},
  {"name":"Green","hex":"#00FF00"}]}`; streaming `json_object` concatenated to a valid object and
  ended with `finish_reason: "stop"` and `[DONE]`. A `json_schema` request for required
  `city:string`, `population_millions:number`, `capital:boolean` with
  `additionalProperties:false` returned `finish_reason: "stop"` and
  `{"capital": true, "population_millions": -1, "city": "Paris"}` (schema-valid; values depend on
  the model); the same schema with `stream:true` + `include_usage` produced 28 SSE events whose
  concatenated deltas parsed to the same valid object, a final `finish_reason: "stop"`, usage chunk
  (`completion_tokens: 24`, `prompt_tokens: 40`), and `[DONE]`. An `enum`/`const`/`items` schema
  (`answer` in `yes`/`no`, `confidence` const `1`, `tags` string array) returned
  `{"answer": "yes", "confidence": 1, "tags": ["capital", "France"]}`. Unsupported keyword
  `pattern` returned `400 invalid_request_error` with
  `invalid response_format json_schema: unsupported JSON schema keyword 'pattern' (supported:
  type, properties, required, additionalProperties, items, enum, const; ignored annotations:
  title, description, $schema, default, examples)`; `tools`+`response_format`, non-empty
  `stop`+`response_format`, and `max_tokens: 0`+`response_format` each returned `400` with specific
  messages. `{"type":"text"}` and plain requests without `response_format` returned normal text.
  On Qwen3-0.6B (CPU), the same schema with `enable_thinking` omitted/`true`/`false` all returned
  valid JSON with `finish_reason: "stop"` (the structural-whitespace mask prevents indentation
  stalls); a `get_weather` tool request still parsed into `finish_reason: "tool_calls"` with
  `tool_calls[0] = {"id":"call_...","type":"function","function":{"name":"get_weather",
  "arguments":"{\"city\":\"Paris\"}"}}` while reasoning stayed in `reasoning_content`.
- **OpenAI logprobs + `logit_bias` verified (CPU, release, Qwen2.5-0.5B-Instruct, ctx 1024,
  `temperature: 0`, `enable_thinking: false`):** Chat `/v1/chat/completions` with
  `logprobs: true, top_logprobs: 3, max_tokens: 8` returned HTTP 200, `finish_reason: "stop"`,
  content `'The capital of France is Paris.'`, and 7 `choices[0].logprobs.content` entries matching
  `completion_tokens: 7`; entry 0 was `The` (`bytes:[84,104,101]`, `logprob:-0.2176`) with top 3
  `The -0.2176`, `Paris -1.9228`, `the -5.0660` (descending, chosen included, bytes concatenation
  equal to content), and a deterministic repeat produced identical content + logprobs. Streaming
  SSE with `include_usage` returned the same content with 7 logprob entries attached to content
  chunks, `finish_reason: "stop"`, usage chunk (`completion_tokens: 7`), and `[DONE]`;
  `top_logprobs: 0` returned chosen-only entries with empty top lists; `logprobs: false` returned
  `null`. Invalid `top_logprobs` (`21`, `-1`, or supplied without `logprobs: true`) returned `400
  invalid_request_error`. `/v1/completions` with `logprobs: 3` and prompt `"The capital of France
  is"` returned `text: " Paris. It is the largest city in"`, tokens `[" Paris", ".", " It", " is",
  " the", " largest", " city", " in"]`, `token_logprobs` starting
  `[-0.8372, -0.6115, -1.5361, ...]`, top maps containing chosen tokens with matching logprobs,
  and `text_offset: [0, 6, 7, 10, 13, 17, 25, 30]`; streaming produced the same text, tokens,
  offsets, and logprobs plus usage chunk and `[DONE]`. `logprobs: 21`/`-1` returned `400`;
  omitted logprobs preserved `"logprobs": null`; `echo: true` offsets started after the prompt
  (`"Hi"` -> `[2, 4, 5]`). `logit_bias`: chat baseline `'The capital of France is Paris'` changed
  to content starting with `" Berlin"` and first entry `" Berlin"` logprob `0.0` (top alt
  `The -84.35`) when token `19846` (`" Berlin"`) was boosted by `+100`; legacy completions with
  baseline first token `" Paris"` (id `12095`) changed to first token `" ______"` and text
  `' ______. A. London B'` when `12095` was biased `-100`. Boundary biases `-100`/`0`/`{}`/`null`
  were accepted; malformed keys (`x`, `-1`, `1.5`), non-number values (`"x"`), values `101`/`-101`,
  token id `999999` (vocab 151936), and non-object biases each returned `400 invalid_request_error`
  with specific messages; greedy requests with `frequency_penalty: 0.5`,
  `presence_penalty: 0.3`, and bias `+25` were deterministic with matching logprobs. Grammar +
  logprobs: `json_object` with `logprobs: true, top_logprobs: 2` returned `finish_reason: "stop"`,
  content `{\n "color1": "red",\n "color2": "blue"\n}`, 16 entries matching
  `completion_tokens: 16`; a constrained `capital: boolean` schema with `+100` bias on token
  `14990` (`"hello"`, globally disallowed by the schema) still produced
  `{\n"capital": true\n}` with `finish_reason: "stop"`, 7 entries, and no `hello` token.
  Regressions: plain chat with logprobs omitted vs `logprobs: false` had identical non-stream
  content and identical stream chunk sequences with all `"logprobs": null`; prompt-cache reuse
  went `cached_tokens: 24 -> 40` with `/slots` HTTP 200; Qwen3-0.6B `get_weather` tool requests
  with and without `logprobs: true, top_logprobs: 2` returned `finish_reason: "tool_calls"` with
  `arguments: "{\"city\":\"Paris\"}"` and 19 logprob entries matching
  `completion_tokens: 19`; a `--speculative prompt` server produced
  `speculative_rounds: 1`, `draft_tokens_offered: 6`, `draft_tokens_accepted: 6` and identical
  stream/non-stream text for plain greedy completions, while logprobs/logit_bias requests reported
  `speculative_rounds: 0` and preserved their outputs/logprob shapes.
- **Prompt cache & 6-agent concurrency verified (Qwen2.5-0.5B, GPU, 6 slots, ctx 1024):** repeated
  completion reused 4 cached prompt tokens; multi-turn chat reused 40; Anthropic reported
  `cache_read_input_tokens: 35`; `/v1/cache/clear` cleared slot caches; six concurrent agents all
  succeeded (round 2 reused 186 cached prompt tokens, ~110 completion tok/s on a tiny workload).
  CPU 6-slot concurrency and prefix reuse also verified; Qwen3-0.6B ran with 6 slots at 8192 context.
- **Disk-persistent prompt cache + slot save/restore API verified (Qwen2.5-0.5B, release, ctx 512,
  temperature 0):** CPU auto-persist (`--prompt-cache-dir`) wrote
  `<fingerprint>-slot-0.lokikv` (98,416 bytes for 8 cached tokens) after a completion whose
  `cached_tokens` went 0 → 4; restarting restored `/slots` `n_prompt_tokens_cache: 8` and the first
  request after restart reported `cached_tokens: 4` with identical ` Paris. It is` output. Repeated
  chat reused 33 tokens after restart; a 4×paragraph prompt reused 55. Corrupting the auto file and
  restarting still started the server, logged the truncation warning, reported zero cached tokens,
  and requested from scratch. `/v1/cache/clear` returned 200, cleared `/slots`, deleted the auto
  file, and a further restart reported `cached_tokens: 0`. GPU f16 and GPU `--kv-type int8` auto
  snapshots (98,416 and 52,336 bytes) restored with `cached_tokens: 4` and identical output after
  restart; hybrid `--gpu-layers 8` saved a 147,584-byte combined CPU-prefix + GPU-suffix snapshot
  and restored `cached_tokens: 4` (slots cached 12) with identical output. Manual API on CPU and GPU
  f16: 16-token prompt (` Paris. It is the largest city in Europe and the second largest in the
  world`, 20 cached tokens, 245,920-byte snapshot) save → 200 + file; erase → slots 0, recompute
  `cached_tokens: 0` with identical output; restore → 200 `tokens: 20`, next request
  `cached_tokens: 4` with identical output; JSON-body, query and default `slot-0.lokikv` filename
  forms worked. Invalid filenames (`../x`, `sub/x`, `..`, `a\\b`, `.hidden`, empty) → 400
  `invalid_filename`; invalid JSON → 400; corrupt/truncated file → 400 `invalid_snapshot` leaving
  the slot intact; missing file → 404; slot 99 → 404 for all actions; unknown/missing action → 400;
  busy slot during an in-flight request → 409 `slot_busy`; save/restore without `--slot-save-path`
  → 400 `slot_save_not_configured` with `slot save path not configured (--slot-save-path)`.
  Regression: 6-slot server (`--max-concurrency 6`) reported `total_slots: 6` in `/props` and six
  `/slots` entries, repeated completion gave `cached_tokens` 0 → 4, and `/v1/cache/clear` returned
  200 and reset the cache. Backend conversion is intentionally rejected: snapshots record CPU, GPU
  or hybrid backend kind, CPU/GPU layer split, KV type and int8 scale semantics, and restores
  require a matching layout.
- **Paged/streamed GPU KV cache verified (Qwen2.5-0.5B f16/int8, Qwen3-0.6B f16/int8, RTX 4080
  Vulkan, release, against master `5f6ae77`; full tables in `docs/PAGED_KV.md`):** non-paged
  f16/int8 outputs and bench throughput unchanged within noise (f16 64-token bench baseline
  110.0/171.5/183.3 tok/s vs new non-paged 109.0/173.9/179.7 vs resident paged 107.8/167.1/179.1);
  resident paging (`--kv-pool-mib 16`, clamped to 96 pages) matched baseline byte-for-byte for raw
  and chat f16/int8; `--speculative prompt` matched `off` and baseline; resident stats: 24 loaded
  pages, 1512 hits, 0 disk bytes, 0 streamed submits over 64 tokens. Six-slot eviction server
  (`--max-concurrency 6 --ctx-size 1024 --kv-pool-mib 8`): six concurrent distinct prompts
  byte-identical to baseline; `/props` `kv_paging` showed 3472 evictions, 3456 writebacks, 3600
  loads, 226,492,416 read and written bytes; prompt-cache repeat returned `tokens_cached: 4`;
  `/slots` save/erase/restore (28 tokens, 344,256-byte snapshot) and restart with
  `--prompt-cache-dir` (restored 28 cached tokens, lazy 24-page reload, identical output) worked.
  Streamed runs (64 tokens, identical output): Qwen2.5 f16 pool 1 MiB 19.24 vs 8.64 ms/token
  (94.5/95.0 MiB read/written, 1536 layer submits); Qwen2.5 int8 page target 128 KiB -> 68 KiB
  pages, 15-page pool 18.79 vs 10.85 ms/token (100.4/101.0 MiB); Qwen3 f16 pool 4 MiB 21.61 vs
  8.76 ms/token (224.6/65.7 MiB, 1008 streamed layer submits); Qwen2.5 `--kv-page-kib 8` page
  boundaries and hybrid `--gpu-layers 8` resident/streamed/spec matched baseline; Qwen3 int8
  64 KiB page target requires `--kv-pool-mib 2` (32 pages/layer vs 28 pages in 1 MiB) and then
  matched baseline. Audit-hardening follow-up verified: logical KV buffer limits skipped in paged
  mode (pool/table/aux validated instead; staging/readback derive from a 1 MiB per-class budget:
  16 MiB pages use 1+1 = 32 MiB overhead), clean evictions preserve `disk_valid` and never-written
  re-allocations do no disk I/O, `ensure_layer` uses an O(1) free-slot stack + resident-prefix fast
  path + reused scratch, mid-restore write failures reset runner pos and clear engine cache tokens
  (next request full-prefills identically; autosave reconciled), mutex poison/panic unwinds surface
  `poisoned`/`last_error` and block further paged ops, readback uses an RAII unmap guard,
  snapshot/restore release the paged lock per layer and `/props` returns cached non-blocking stats
  (avg 4.0 ms / max 19.2 ms during a 96-token streamed request), container create cleans partial
  data/meta files, and `.meta` is documented as diagnostic. 64-token f16 bench medians: non-paged
  234.8 tok/s, paged 64 KiB 233.9, paged 4 KiB page target 231.6. Focused follow-up: `--gpu-layers
  auto` + paging rejected at validation (fixed-N hybrid still supported), container preallocation
  size/error context and create cleanup verified/tested, mid-loop restore failure at layer 1
  verified at GPU and engine levels (layer-0 container bytes written, slot invalidated, pos/cache
  reset, retry works), shared RAII readback unmap covers all GPU readback helpers. Limits: no CPU
  KV paging, no MD/continuous batching while paging is enabled, no `--gpu-layers auto` with
  paging, whole-layer (not tiled) streaming with host-mediated synchronous page I/O;
  forward/prefill/verify hold the paged lock across one step; container disk usage equals full
  logical KV; very small pages (4 KiB) still pay per-active-page host LRU touches per layer/step
  (ctx 512 bench showed no regression); process-local container files removed on failure/drop,
  stats on `/props` only.
- **MoE GPU execution + host-authoritative expert cache + raw GGML experts (Phase 1 + Phase 2A, synthetic fixtures; full details in
  `docs/MOE_GPU.md`):** `qwen3moe` and `mixtral` run on the GPU via GPU router matvec → host
  readback → shared `moe::route_logits`/`plan_layer_routes` → sharded GPU expert pool with
  host-authoritative LRU `ExpertCache` and per-wave pinning → `moe_gate_up_*`/`moe_down_*`/
  `moe_combine` WGSL kernels. Misses pack expert rows from the retained GGUF mmap into `f16`/`f32`/
  `q8_0` slots using the same row packing as dense uploads (`pack_q8_0_row` shared). Cache invariance
  is bit-exact (`f32::to_bits`) for full vs 1-slot/topk/half/all-but-one caches across both archs,
  f16/int8 KV, GPU formats f16/f32/q8_0 and Q4_K/Q8_0 sources; chunked batch prefill (40 tokens >
  32 chunk size), verify rows 1..=8, hybrid suffix (1 of 2, 2 of 3), forced multi-wave caps,
  forced multi-shard pools (`[2,2,1]` exact distribution), Q4_K+int8 KV snapshot, and multi-slot
  engines with prompt-cache/snapshot restore pass on RTX 4080 (and GPU tests skip cleanly with
  messages under `LOKI_GPU_ADAPTER=__no_such_adapter__`). CPU↔GPU greedy tokens match on
  conditioned fixtures (measured max logit diff ~8.9e-4 f16 / ~4.2e-7 f32; NOT claimed bit-exact);
  full-slot pack parity is tested for every F32/Q8_0/Q4_K source × F32/F16/Q8_0 format (including
  Q8_0→F32), and GPU Q4_K/Q8_0-source parity is calibrated against the CPU quantization error
  (Q4_K prefill/decode <= `ref.max(0.02)*2+0.02` / `ref.max(0.02)*4+0.05`; Q8_0 <=
  `min(ref.max(0.02)*3+0.02, 0.1)` with greedy-token equality).
  **Phase 2A raw GGML expert storage:** `--moe-expert-format auto|raw|f16|f32|q8_0` (env
  `LOKI_MOE_EXPERT_FORMAT`, `EngineOptions`/`ServerConfig.moe_expert_format`) defaults to `auto`:
  raw when every layer has supported, block-aligned expert tensors (gate/up same type, down any
  supported type, e.g. Q4_K_M gate/up Q4_K + down Q6_K), else packed `--gpu-weights`; `raw` errors
  clearly on unsupported/misaligned/per-layer-mixed types and explicit `f16`/`f32`/`q8_0` force
  packed storage. Supported raw types (28): Q4_K, Q5_K, Q6_K (256-value blocks, 144/176/210 B),
  Q8_0, Q4_0, Q5_0 (32-value blocks, 34/18/22 B), low-bit Q2_K/Q3_K/IQ2_XXS/IQ2_XS/IQ2_S/
  IQ4_XS/IQ1_S/IQ1_M (256-value blocks, 84/110/66/74/82/136/50/56 B), MXFP4 (32-value, 17 B),
  and batch-2 Q4_1/Q5_1/Q8_1/IQ4_NL (32-value, 20/24/36/18 B), Q8_K (256-value, 292 B), Q2_0
  (64-value, 18 B), Q1_0 (128-value, 18 B), IQ3_XXS (256-value, 98 B), IQ3_S (256-value, 110 B), and batch-3 TQ1_0 (256-value, 54 B), TQ2_0
  (256-value, 66 B), NVFP4 (64-value, 36 B), PTQ1_0 (128-value, 28 B). Raw slots store gate/up/down rows verbatim from
  the GGUF mmap with 4-byte row-end padding only (no host dequant/repack; contiguous matrix fast
  path; copy-on-miss with the same poison/upload accounting), and twenty-eight `moe_raw_*.wgsl` modules
  decode/dot in f32 (256-thread tree reduction, `gate_up`/`down` entry points for host routing,
  `gate_up_dev`/`down_dev` for the Phase 2B-2 device-routed fast path, 64-byte `MoeRawParams`/
  `MoeDevParams`); IQ2/IQ1/IQ3 grid/sign tables are sourced once from `loki-gguf::quant_tables` into a
  per-`GpuMoe` read-only storage buffer at binding 6 (8,480 u32 words = 33,920 B; unchanged by
  batch-3, which needs no table entries; `moe.bgl` has 6
  storage bindings, `GpuMoe::new` requires `max_storage_buffers_per_shader_stage >= 6`; planner
  `aux_bytes` includes `MOE_RAW_TABLES_BYTES` once per shared MoE context, and the planner
  lower-bound test checks that it does not scale with runner slots).
  Planner `_with_format` variants resolve the format and size caches with raw slot
  bytes; `GpuPlan.moe_storage`, labels/breakdown, and `MoeCacheStats` (`storage`, `expert_format`,
  `gate_type`, `down_type`, `slot_bytes`; `/props`, serde-defaulted) report it; 0-GPU-layer Auto
  plans carry/print no raw storage; `ExpertSlotLayout.storage` is the single source of truth (no
  duplicate `GpuShared`/`MoeCachePlan` field). Raw tests on RTX 4080 cover all 28 types + mixed
  pairs (Q4_K/Q6_K, Q2_K/Q6_K, Q8_0/MXFP4, IQ2_XXS/IQ2_XS, Q4_K/IQ4_XS, IQ2_XXS/IQ2_S, IQ1_S/IQ1_M,
  Q4_1/Q5_1, Q8_K/IQ4_NL, Q2_0/Q1_0, IQ3_XXS/IQ3_S, TQ1_0/PTQ1_0, NVFP4/TQ2_0, PTQ1_0/NVFP4,
  plus batch-3 odd-block fixtures)
  with multi-block K rows (e=512/ffe=768 for 256-value blocks; MXFP4 at e=96/96) and padded 32-block
  rows: bit-exact cache invariance (full vs 1-slot/top-k), chunked batch prefill/verify rows
  with f16/int8 KV, CPU verify-row + mixed chunked-batch parity, forced multi-wave & `[2,2,1]`
  multi-shard, raw+int8 KV snapshots, raw hybrid suffix (prefill 0.00527/decode max 0.01380),
  poison + raw copy-failure-after-acquire poisoning (hit-only waves leave the copy hook armed),
  Q6_K negative scales + handcrafted edge blocks vs `quant.rs` (per layer/expert/tensor block
  phase, reduced extreme scales; measured prefill 0.000882-0.003664, decode max
  0.000849-0.006555, bounds 8e-3/1.5e-2; argmax 7/7, floor >=6/7), finite-checking `max_abs_diff`
  + logit finiteness assertions on all compared raw/packed parity rows, multi-slot interleaved
  decode/sibling poison, tightened CPU parity (prefill <=1e-2, decode <=1.5e-2; near-tie argmax
  mismatch only when both CPU/GPU top-2 margins <= min(5e-3, 2*measured diff); greedy floor >=5/6;
  measured K diffs 0.0058-0.0066 prefill / 0.0094-0.0101 decode, 32-block <=0.0023; batch-2
  conditioned fixtures prefill 0.0012-0.0031 / decode 0.0020-0.0045; batch-3 conditioned fixtures
  prefill 0.0014-0.0040 / decode 0.0016-0.0054),
  `TinyMoeSpec::raw_moe` K dims include `up_ty` (up-only K regression), raw meta errors -> clear
  `EngineError::Inference`, and engine Auto raw vs explicit packed labels/stats plus serve
  `/props` raw stats. Slot savings:
  mixed Q4_K/Q6_K at e=512/ffe=768 is 765952 B vs 2359296 B f16 (3.08x smaller; saves 1593344 B =
  67.5% per expert miss; planner e=256 fixture 128000 vs 393216 B = 3.07x, saves 265216 B = 67.4%);
  Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0 fixtures are 3.56x/2.91x/2.44x/1.85x/3.43x/2.82x smaller than f16
  slots; batch-2 at e=512/ffe=768: Q4_1 3.20x, Q5_1 2.67x, Q8_1 1.78x, Q8_K 1.75x, Q2_0 7.11x,
  Q1_0 14.22x, IQ4_NL 3.56x, IQ3_XXS 5.21x, IQ3_S 4.65x (32-block batch-2 at e=96/ffe=96: Q4_1
  3.20x, Q5_1 2.67x, Q8_1 1.78x, IQ4_NL 3.43x, mixed Q4_1/Q5_1 3.00x); batch-3 at
  e=512/ffe=768: TQ1_0 9.44x, TQ2_0 7.73x, NVFP4 3.56x, PTQ1_0 9.14x (mixed 9.37x/4.33x/6.00x,
  odd-block 3.56x-9.37x). Deferred raw types: only the legacy repacked SIMD-layout variants
  (Q4_0_4_4/Q4_0_4_8/Q4_0_8_8, IQ4_NL_4_4/IQ4_NL_4_8/IQ4_NL_8_8) and non-quant float/int types
  fall back to packed in auto and error in explicit raw.
  **Phase 2B-1 (including audit follow-ups):**
  `src/moe_perf.rs` adds lock-free `MoePerfStats` event counters (router syncs, FFN submits counted
  once per `run_moe_ffn` after the wave loop, compute wave submits, copy-only `upload_submits`,
  upload-ring misses/fallbacks, `upload_ring_inflight_reuses`, thresholded `upload_ring_stalls`
  >= 50 us, `upload_ring_stall_ns`, fast-path fields `fast_layers`/`fast_calls`/`fast_submits`,
  and Phase 2C-1 eager-preload fields `preload_ns`/`preload_slots`/`preload_bytes` always on) plus `LOKI_MOE_PROFILE`-gated
  host-stage nanosecond timers exposed via `Engine::moe_perf_stats()` and `/props.moe_perf` (GPU
  MoE engines only; swap profile off/on and ring-disable override paths tested without env
  mutation, with pure `LOKI_MOE_UPLOAD_RING` parser tests). The
  expert-cache reserve is pool-only; every plan records a separately budgeted mapped upload ring
  (`min(pool_slots, 8)` slots = `R * slot_bytes`) included in `--vram-budget-mib` feasibility,
  `GpuPlan`/`MoeAutoPlan`/breakdown/startup label fields; runtime `MoeCacheStats`
  (`upload_ring_slots/bytes`) reports the actually allocated ring (0 when disabled/alloc failed),
  with explicit-reserve pool slots capped by key space and pure fixed-plan boundary tests. `src/synth_moe.rs`
  + `examples/moe_cache_bench.rs` (`fixtures` feature) generate/reuse deterministic synthetic
  `qwen3moe` GGUFs (tiny 4x16 top-2 e256/ffe512 ~255 KB/slot 64 keys ~15.6 MiB; mid 8x32 top-4
  e1024/ffe512 ~1.02 MB/slot 256 keys ~249 MiB; optional large 16x64 top-8 1024 keys, with a RAM
  warning; v2 fingerprinted cache filenames `synth-moe-v2-...-<fnv64>.gguf`) with dense F16
  attention/router, byte vocab, and mixed Q4_K/Q6_K experts encoded per expert. All six original raw
  WGSL shaders (now twenty-eight with the low-bit, batch-2 and batch-3 types) were rewritten to 8 rows x 32 lanes x 8
  values/workgroup with shared 8-row tree reduction
  and `row_grid(rows.div_ceil(8))` dispatch (packed kernels untouched); CPU<->GPU parity was
  re-measured and stayed within existing bounds (solo K prefill 0.005778-0.006595 / decode max
  0.009362-0.010081; 32-block <=0.002216; handcrafted 0.000882-0.002981 / decode max
  0.001211-0.005175; hybrid 0.005275/0.013807), cache invariance bit-exact. `src/moe_upload.rs`
  adds the persistent mapped upload ring (default min(cache slots,8), states Mapped/Idle/
  InFlight(copy SubmissionIndex), pure validation, wrap waits via `Maintain::wait_for` skipping
  empty queues, unmapping abort/recovery, copy stops into a dedicated copy-only submission queued
  before the wave's compute encoder; fallback `pack_scratch`+`queue.write_buffer` when disabled or
  wave > ring slots; post-acquire errors/panics poison fail-stop and clean ring slots, mutex
  poison recovery marks poisoned + unmaps mapped slots). Synthetic RTX 4080 A/B (S0 historical old
  kernels+fallback -> S1 historical new kernels+fallback -> S2' current fixed ring;
  `LOKI_MOE_PROFILE=1`; one warmup; medians): mid raw 64-token prefill 32.50 -> 25.68 -> 24.21
  ms (1.27x S1 vs S0); partial-cache decode mid 50% 3.656 -> 3.479 -> 2.866 ms/tok and 25% 4.515
  -> 4.762 -> 3.669 ms/tok (S2' 18.7%/22.0% faster than same-binary fallback 3.525/4.701;
  upload host stage 11.18 -> 7.56 and 19.59 -> 10.45 ms/run, ring misses+fallbacks == misses,
  copy-only tracking yields 0 thresholded stalls at partial cache despite 177/317 inflight
  reuses). Small-cache mid (1/2/3 pool slots, ring depth 1/2/3): ring 5.609/4.931/4.878 vs
  fallback 5.162/5.190/5.140 ms/tok, with 16/188/166 real stalls (13.2-18.0 ms `wait_for` per
  run); tiny 4-slot ring within noise. Fully resident decode within ±5% noise / small gains (mid
  raw 2.176 -> 2.095 -> 2.025 ms/tok) because router readback sync + dense attention dominate;
  multi-slot mid aggregate e2e 341 -> 388 -> 377 tok/s at slot 1 and 465 -> 522 -> 522 at slot 4,
  with pure-decode rate `completion/sum(slot decode_ms)` reported separately (471 tok/s at
  slot 1, 167 at slot 4). No real MoE models/benchmarks; Phase 2B-2 device-side routing/fast path
  was subsequently implemented (and Phase 2C-1 layer-pinned partial fast path; see above and
  `docs/MOE_PHASE2C_DESIGN.md`).
  Wave cap is bounded by `max_uniform_buffer_binding_size` and `param_stride`, pool slot count and
  a 64-group dispatch cap (all GPU runners reject `min_uniform_buffer_offset_alignment > 4096` in
  `GpuShared::new`); shard sizes are exact
  (`shard_slots`, `total_bytes <= budget`); cache budget < 1 slot, unsupported f16/q8_0 expert
  widths, shared-expert tensors, and MoE + `--kv-page-dir` (message suggests omitting
  `--kv-page-dir`, never CPU layers) return explicit errors. `--moe-expert-cache-mib` /
  `LOKI_MOE_EXPERT_CACHE_MIB` (0 disables GPU MoE: Auto→CPU, explicit GPU errors): MoE `auto`
  planning is cache-aware (`plan_moe_gpu_layers`); `--vram-budget-mib` bounds dense weights/KV/
  scratch + headroom + expert cache, explicit cache is validated for auto and fixed plans, budget
  0/overflow is rejected up front (including CPU/`--gpu-layers 0`/disabled-cache early returns),
  fixed-plan budget errors propagate under `--device auto`, planner pair scratch uses `topk.max(1)`
  matching runtime, and poisoned caches fail-stop at entry to solo/batch paths before KV mutation;
  `/props` exposes `moe_cache` stats (including poisoned when set) only for GPU MoE engines.
  Test-only note: engine unit tests share one wgpu device under `cfg(test)` to avoid a Windows/
  Vulkan per-process device-creation limit (~72 devices); production still creates one fresh
  device per engine (serialized by `GPU_DEVICE_INIT_LOCK`), covered by serve tests plus a fresh
  device create/copy-submit/poll/readback/release smoke test. Phase 2C-1 is implemented (layer-pinned
  partial fast path, including complete keyspaces that fail layer alignment and eager-preload
  observability; see `docs/MOE_PHASE2C_DESIGN.md`); Phase 2C-2 Scope A legacy host-routed multi-row
  batch kernels are implemented (`ROW_TILE = 4`, packed + all 28 raw `gate_up_rows`/`down_rows`,
  per-pair bit-exact on the tested RTX 4080 Vulkan adapter; rows-on/rows-off tests are the
  per-platform oracle and other WGSL backends/drivers may differ by a few ULP; additive `batch_*`
  counters in `/props.moe_perf`; see `docs/MOE_PHASE2C_DESIGN.md` §12); remaining deferred: raw kernels for remaining GGML types
  (only legacy repacked SIMD-layout variants Q4_0_4_4/Q4_0_4_8/Q4_0_8_8, IQ4_NL_4_4/IQ4_NL_4_8/
  IQ4_NL_8_8 and non-quant float/int; 28 raw types are implemented), 2C-2b fast-path grouping,
  2C-3 MoE MD/coordinator batching, LFU/prefetch/prediction, disk expert tier, real-arch adapters
  (shared experts, sigmoid/group routing, MLA, dense lead layers, per-layer expert widths). Honest expectation: Phase 1 host routing adds per-layer readback sync
+ pack/upload cost on misses; large 35B-A3B-class targets are not downloaded and have not been
  benchmarked — synthetic fixture tests only.
- **CPU MoE grouped batch + fused decode (bit-exact oracle/fallback; full details in
  `docs/MOE_CPU.md`):** `prefill_batch`, `verify_batch` and `forward_prefix_hidden_batch` batch
  MoE chunks through the shared attention/KV pipeline with exact per-row batched projections,
  shared `plan_layer_routes`, grouped experts (gate+up+SiLU then down in two fused low-latency-pool
  phases with disjoint writes), and ranked top-k combine accumulation; single-token decode fuses
  gate+up+SiLU and down across all routed pairs with reusable scratch. Parity is bit-exact
  (`f32::to_bits`) vs the historical per-token sequence across `qwen3moe`/`mixtral`, F32/Q8_0/Q4_K
  sources, f16/int8 KV, prompts spanning chunks/tails, speculative verify rows, prefix caches,
  prompt cache and snapshots; engine-level CPU MoE greedy/prompt-cache/snapshot/speculative tests
  pass. Synthetic timing (Q4_K `qwen3moe` fixture 4L/8E top-2, 256/768, 11.1 MB, 147-token prompt,
  64 decode tokens, 5 runs, baseline master `40ccd0c` binary, default 12 total pool threads):
  prefill 165.304 → 45.339 ms (3.65x), decode 74.393 → 27.657 ms (2.69x), 16 greedy tokens
  identical; dense CPU/GPU unchanged within noise. Synthetic only (no real MoE checkpoint on disk); real-model gains expected smaller on
  decode because large real matvecs were already parallel. Deferred: exact multi-token quant
  kernels/row-reuse for MoE prefill, AVX2-fused gate+up, real MoE arch adapters, real-model
  benchmarks.
- If a model uses an unsupported architecture/feature/quant type, loading fails with a specific
  error naming the missing tensor or architecture rather than producing garbage output.
- `cargo check --workspace` is warning-free.
- Real-model smoke tests:
  - **SmolLM2-135M-Instruct Q4_K_M** (`llama`, tied output, Q5_0/Q6_K/Q8_0/Q4_K): raw completion
    `The capital of France is` → ` Paris. ...`; ~38 tok/s decode, ~49 tok/s for a 40-token prefill on
    Ryzen 9 7950X (release build, Windows 11). Its chat responses were weak/repetitive, which is a
    limitation of the tiny instruct model (raw completions are coherent); documented in README.
  - **Qwen2.5-0.5B-Instruct Q4_K_M** (`qwen2`, Q/K/V biases, untied output): raw and chat prompt
    answer `The capital of France is Paris.` (~15 tok/s decode/prefill). Verified all HTTP endpoints
    including streaming OpenAI Chat, Anthropic Messages (block lifecycle), llama.cpp `/completion`,
    tokenizer round-trips, auth, metrics, slots/load/stats, and error shapes.
  - **Qwen3-0.6B Q4_K_M** (unsloth, `qwen3`, QK-norm, explicit key/value length 128): raw
    completion `The capital of France is` → ` Paris. ...`; chat with thinking disabled answers
    `The capital of France is **Paris**.`; thinking mode emits `...` reasoning separately
    (CLI stderr, OpenAI `reasoning_content`, Anthropic `thinking` content block) followed by the
    answer content; ~12–15 tok/s decode.
- The Q6_K dequantizer originally cast signed `i8` scales as `u8`, which made SmolLM2 (and any model
  with Q6_K `ffn_down` weights) incoherent; fixed and covered by `q6_k_negative_scales_are_signed`.
- The Q5_K dequantizer sliced its 32-byte `qh` high-bit mask per 64-value pair (out of bounds for
  sub-blocks ≥ 2); fixed to read `qh[l] & (1 << j)` for all eight sub-blocks like ggml, covered by
  `q5_k_high_bits_use_all_groups` and the Q5_K encoder round-trip tests. Previously Q5_K inference
  would panic; no earlier test model used Q5_K.
- The initial streaming decoder silently dropped all special tokens, including Qwen3's ``
  and ``, so the reasoning parser never saw them. The decoder now emits special-token text and the
  engine strips the markers; covered by `streaming_decoder_emits_special_token_text` and verified
  with Qwen3 thinking output.
- If a model uses an unsupported architecture/feature/quant type, loading fails with a specific
  error naming the missing tensor or architecture rather than producing garbage output.

## DeepSeek-V4.1-Flash-1214 (`deepseek_v41`)

- **Formats (`loki-formats`):** `legacy_v3_deepseek.rs` validates the canonical text/dspark/Engram
  geometry (dimensions, compression/index/candidate schedules, Engram primes/offsets/multipliers
  sum/bounds, RoPE/YaRN, tokenizer contract) and maps 1037 consumed bindings to 1039 virtual GGUF
  tensors over two mmaps (main + Engram companion) with 0 bytes materialized; fused
  `query_a`/`kv` and `shared_gate`/`shared_up` objects become zero-copy row slices and 299 vision
  bindings are ignored with a warning. `engram_companion.rs` owns sibling discovery and strict
  companion validation (component/config, `engram/table` shape/type/bytes, `NFNGHOT1` header +
  parallel range check of all row ids): all valid matching siblings are collected and more than
  one is an ambiguity error naming candidates; when the main declares `table_sha256` the companion
  must declare the same digest (missing/mismatched rejected). `OpenedModel.engram_companion`
  carries the validated info from open to engine so the 345 MB hot-profile scan runs once;
  `require_engram=false` (`--no-engram`) skips companion resolution/validation entirely (including
  an explicit path). `hf/tokenizer.rs` recognizes the exact DeepSeek three-regex Split sequence +
  `ByteLevel(use_regex=false)` and synthesizes `pre="deepseek-v41"`. `inspect` reports adapter
  summary/requirements and companion status, and validates standalone companion tables/hot
  profiles while keeping `loadable: false`; `loki convert` rejects DeepSeek legacy v3 with a
  two-container hint; `architecture_of` returns `deepseek_v41`.
- **Tokenizer (`loki-tokenizer`):** after merging master's shared multi-regex tokenizer,
  `"deepseek-v41"` maps to the three patterns (digits, CJK, general word/punctuation) in the
  sequential `Vec<Regex>` `regex_split` table; matches and gaps are kept as pieces and each next
  stage runs on every piece before byte-level BPE. Single-regex architecture patterns and the
  MiniMax-M2 two-stage + NFC path are unchanged; no dedicated pre-tokenizer enum remains.
- **Engine (`deepseek_v41` module):** config + exact inventory validation (empty
  `engram_layer_ids` still rejects `engram_max_ngram_size=0`; `engram_hash_cols()` returns 0 with
  no layers), scalar ops (FP8/FP4 quant-dequant with E4M3/E2M1 RNE tables and IEEE bit scale
  rounding, YaRN/plain RoPE, Sinkhorn mHC, deterministic MoE/indexer/candidate selection with
  lowest-index ties, Engram hash with `rem_euclid` and signed-sqrt gate), packed raw-row Engram hot
  cache seeded from `hot_profile` with exact fallible budget reservation, capacity clamped to table
  rows/`u32::MAX`, and FIFO slot reuse, f32 latent slot state (window rings, compressed KV caches,
  index-key caches, compressor partial groups, Engram history, scratch; no persistent `pre_mix`:
  every token starts layer 0 from identity `[1,0,...]`), and a token-sequential chunked runner
  over direct mmap expert/dense access. `KvCacheType::F32` is reported internally (label `f32
  (latent)`; default `--kv-type f16` accepted, int8 rejected). `Engine::load_with_engram` +
  `DeepSeekLoadExtras` keep `EngineOptions` unchanged; deferred options are rejected; `ModelInfo`
  adds a `deepseek_v41` summary; CLI adds the Engram/expert/prefill flags with ambient Engram env
  applied only to DeepSeek-V4.1 main containers (ignored for other architectures; explicit
  `--engram-table` still rejected by the loader for non-DeepSeek); serve forwards them through
  `ServerConfig.deepseek`. Chat uses the generic minijinja path with a generic unknown-method
  callback for mapping `.items()`/Python string methods (no textual template rewrite;
  `tojson` shared Python semantics from master) and
  `ThinkParser::with_options`/`with_initial_reasoning`: `Engine::render_chat_for_generation`
  returns `RenderedChat { prompt, starts_in_reasoning }`, propagated into
  `GenerateRequest.starts_in_reasoning` only by chat callers, so raw prompts ending `<think>` stay
  on the content channel.
- **Verification:** synthetic unit/integration coverage includes the layer-0 identity-pre-mix
  trace test on every token position (including >=2, rewind, reset), raw-prompt `<think>` gating,
  literal-`.items()` callback rendering, empty-Engram-layer validation, cache budget/eviction and
  oversubscription, chunked-prefill bit equality, rewind/reset, degraded mode, state sizing and
  option rejection; `loki-formats` adds malformed `NFNGHOT1`, companion field/shape/bytes/digest
  mismatches, ambiguous siblings, explicit non-DeepSeek table rejection, degraded skip, and
  standalone companion inspect validation tests. Env-gated real tests cover inspect/open/zero-copy
  byte equality/digest policy/tokenizer/chat goldens/engine load (with `render_chat_for_generation`
  flags and a degraded no-engram load ignoring a nonexistent explicit path); release real smoke:
  `inspect` ~0.39 s warm (engram ~0.15 s with table/hot-profile validation), `info` ~0.55 s warm,
  `tokenize` exact France ids (~0.54 s), `run` (`The capital of France is` -> ` Paris. The
  capital`, greedy 4 tokens, post-fix warm 15.4 s prefill / 6.4 s decode with demand paging,
  Engram hot cache disabled), chat no-thinking -> `Paris.` stop and thinking -> reasoning-channel
  `"The user asks"` prefix; env-gated release tests with `LOKI_DEEPSEEK_V41_RUN_REAL=1` pin
  `[11111, 16]` -> `" Paris."` (5-token prompt ~5.8-6.2 s, 2-token decode ~0.84-0.97 s; near-tie
  caveat documented in the test).
- **GPU (`deepseek_v41/gpu.rs` + `shaders/deepseek_v41.wgsl`):** explicit wgpu hybrid runner
  (`--device gpu|auto`, `--gpu-layers all|auto`; CPU runner unchanged for `--device cpu`/
  `--gpu-layers 0`). Uploads all dense `f32`/`Q8_0`/`Q5_K` weights once (6.16 GiB), runs dense
  GEMVs, mHC Sinkhorn mixes, RMSNorm, plain/YaRN RoPE, FP8/FP4 quant-dequant, compressors,
  indexer scoring, sparse attention with sinks, raw `IQ1_M`/`IQ2_XXS`/`IQ2_XS` (clamped SwiGLU)
  and F32 routed experts, shared expert, Engram projection/gate and the output head in WGSL;
  router softmax/top-k and indexer candidate/top-k selection stay on the host from compact
  readbacks; the Engram companion table is gathered on the host and routed experts are staged
  per layer from the host mmap/RAM LRU cache (RAM-aware default min(57,344 MiB, physical
  RAM/8), 1 GiB fallback/low-memory cap, explicit opt-in override; positioned container reads on
  misses) into a per-runner VRAM active buffer. `ModelInfo.deepseek_v41_gpu` reports the layout
  and `kv_cache_bytes_at` returns the exact GPU per-slot state formula recomputed for the queried
  capacity. Synthetic tests cover primitive kernel parity (plus indexer 2D grid and direct
  Q8_0/Q5_K GEMV), tiny F32 and block-aligned quantized fixtures (measured <=6.1e-5, test bound
  <1e-4; tiny <1e-6; host-cache invariance, rollback/multi-slot, arena wrap, budget preflight,
  runner allocation scopes, RAM-aware default) and synthetic Engine layout/generate; the real
  env-gated test verifies pinned `[11111, 16]` -> `" Paris."` and 4-token
  `[11111, 16, 455, 6102]` -> `" Paris. The capital"` and measures release load 4.2-7.6 s,
  warm host-cache 2.66-3.72 tok/s prefill / 3.49-4.77 tok/s reported decode (~0.28-0.38 s per
  decode forward) vs cold 0.48-0.80 / 1.68-1.75 tok/s reported (~0.76-0.80 s per forward) and
  CPU ~0.63 tok/s decode. Remaining
  limits: no VRAM expert LRU/prefetch overlap, no batched prefill, ~49 syncs/~2000 dispatches
  per token, scalar GGML decode loops (below the 5-11 tok/s target); DSpark/vision/speculative/
  paged/snapshots/int8/partial layer offload remain deferred; explicit offload flags rejected
  and `ModelInfo.offload` is `None` for this dedicated backend (layout in
  `deepseek_v41_gpu`/summary). Details in
  [DEEPSEEK_V41_GPU.md](https://github.com/bdwithganesh/loki-big-moe/blob/master/docs/DEEPSEEK_V41_GPU.md).

- Muse-Glimmer GPU/hybrid (`feat/muse-gpu`, merged master `55d6a77`): added `muse_glimmer/gpu.rs` + `shaders/muse_{gemv,embed,rmsnorm,qk_norm,rope,kv_store,attn,elem}.wgsl` and a layer-prefix hybrid runner (GPU layers + unchanged CPU tail with tail-only KV via `SlotState::new_range`/`forward_from_hidden`) for dense 30B IQ4_XS/Q5_K/Q6_K/F32. GPU kernels cover raw F32/IQ4_XS/Q5_K/Q6_K dense GEMV (8 rows/workgroup, 32-lane warp/row, IQ4NL shared table, fused Q/K/V and gate/up when compatible), embedding lookup, centered/weightless RMSNorm, per-head QK norm, sliding-only interleaved RoPE, f32 full/sliding-ring GQA attention, sigmoid gate, SwiGLU, post-norm residuals, and full-GPU final norm + untied head + logit scale/softcap. Automatic VRAM planner (default 14,336 MiB for Muse-Glimmer, 10% headroom, padded weights + aux + KV × slots + per-slot scratch/arena, per-layer KV plus matrix/head buffer-limit checks, bounded 256 MiB upload staging flushes, error scopes around shared/per-slot/forward GPU work, clean card-mismatch budget/OOM errors with Device::Auto automatic-plan reduced-prefix retry, `ModelInfo.offload = None`), `--device gpu|auto|cpu`, `--gpu-layers N|auto|all|0`, `--vram-budget-mib`; CPU fallback for auto only on adapter unavailability; hybrid rewinds check both tiers and fall back to full prefill on ring refusal; multi-slot-safe per-slot KV/scratch/uniform arena/bind groups; `RunnerBackend::{MuseGlimmerGpu,MuseGlimmerHybrid}` labels `gpu`/`hybrid (muse-glimmer, ...)`, `ModelInfo.muse_glimmer.gpu` layout, serve `/props` `muse_glimmer` (including `gpu`), exact `kv_cache_bytes_at` per-slot GPU+CPU formula, CLI guard removed `muse-glimmer` (kept minimax/glm/deepseek), `loki info`/`tokenize` CPU validation-probe behavior documented. Deferred rejections unchanged (int8 KV, paged KV, snapshots, spec/DFlash2, persistent cache, vision, MoE flags, non-default GPU weights); batched prompt prefill/GEMM deferred (sequential token prefill documented). Tests: new F32/quantized synthetic parity (`< 1e-4` asserted; max abs ~5.9e-7 F32, ~2.2e-6 quantized, ~7.2e-7 mixed non-fused layer, all four storage types, plus odd-row vocab-65/FFN-49 F32 and hidden-512 multi-block odd-row embed/head fixtures), planner matrix/head buffer-limit fallback test, `GpuLayers::All` 3 MiB -> 1-layer hybrid alias test, RAII error-scope and card-mismatch OOM/retry unit tests, hybrid splits/KV-ring wrap/rewind/prompt-cache fallback, budget/layer/type negatives, multi-slot concurrent Engine test, serve `/props` test, env-gated real GPU/CPU greedy + speed test (`LOKI_MUSE_GLIMMER_MODEL`, optional `LOKI_MUSE_GLIMMER_CHAT_GREEDY=1`; latest release run 21/21 `muse_glimmer` tests). Verification: `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets`, `-p loki-engine --features fixtures --all-targets`, `-p loki-engine --no-default-features --all-targets` zero warnings; `cargo test --workspace` **1051 unit/integration + 2 doctests = 1053 passed, 0 failed, 2 ignored** (RTX 4080 zero GPU adapter skips; `loki-engine` 663 passed + 1 ignored incl. 21 `muse_glimmer`, `loki-serve` 65); `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture` same 1053 pass with **154 skip lines** (150 after merging master + 4 new GPU/skip lines); release builds `loki-cli` + `loki-engine --features fixtures --examples`; dense/paged regression hashes unchanged (`0668393e...` 296-byte dense 32-token, `6545d742...` 158-byte paged/dense 16-token). Real IQ4_XS artifact (15,218,454,464 B, ctx 512, release single runs, shared machine): default 14,336 MiB selects 50/52 GPU layers (12.65 GiB weights, 50 MiB KV/slot) load 8.8-18.1 s (latest 12.85 s); raw France greedy first run prompt 1.14-3.78 s (2.7-13.1 tok/s) / decode 0.568-0.595 s (11.8-12.3 tok/s), warm cached rerun decode 7.8-12.7 tok/s (latest 550.5 ms = 12.72 tok/s); 166-token chat prompt 9.44-10.22 s (16.2-17.6 tok/s) / decode 12.8-14.7 tok/s; CPU baseline 1.5-3.7 tok/s in same runs (latest 2.85); `--vram-budget-mib 12288` selects 42/52 layers and ran ~8.3-9.4 tok/s decode; raw France and chat golden tokens exact on both paths (`Paris`, stop EOT). Docs new `docs/MUSE_GLIMMER_GPU.md`; updates to `docs/MUSE_GLIMMER_CPU.md`, README, REFERENCE, MODEL_FORMATS, PORTING, ROADMAP_MODELS, fixtures README; neutral naming, no hardcoded local paths, README forbidden names 0. Remaining limits: batched prefill/GEMM, raw GEMV bandwidth utilization (~15-25% measured), full GPU on 16 GB not fit (weights+head+KV ~>14.5 GiB planned), 2-layer CPU tail, deferred features listed above.

- Dedicated-adapter speculative decoding (`feat/spec-adapter`, based on master `e4030b1`): shared lossless greedy speculative decode loop extended to the six dedicated CPU adapters (`qwen4exp`, `mimo2`, `muse-glimmer`, `deepseek_v41`, `glm5-next`, `minimaxm31_sakura`) while keeping standard dense/MoE verification unchanged. `Engine::load` option validation and all adapter validators now accept `--speculative auto|prompt|draft` + `--draft-model` + `--draft-max` (negative combinations still fail with `InvalidSpeculative`; tokenizer-incompatible draft GGUFs still fail with `DraftModel`). Each CPU adapter implements validated `verify_batch` (sequential row copies for `qwen4exp`/`mimo2`/`muse-glimmer`/`deepseek_v41`/`glm5-next`; one true batched forward with batched all-row output norm/head for `minimaxm3`, plus O(1) state truncate rewind). Dedicated GPU/hybrid runners accept the options and fall back cleanly to standard greedy decode (`supports_verify` gate; `speculative_rounds: 0`), so no request fails; no extra VRAM/KV/state allocations were added. The adaptive cost gate now includes full propose+verify+rewind time and the decode loop verifies the post-rewind runner position; disabled for constrained/logprobs/logit_bias/non-greedy requests and exact greedy parity (tokens/content/finish/stream/cache) is covered by new engine/serve/runner tests. **MTP/NextN/DSpark/DFlash2 block execution is not implemented and not faked**: validated tensors stay inert with no new state, and `docs/SPECULATION.md` records coverage, limits, 12 GB notes and the explicit implementation roadmap (MiMo2 NextN blocks 48-50, Qwen4 MTP block 40, GLM block 45, DSpark, DFlash2). Verification: `cargo fmt --all -- --check` clean; `cargo check --workspace --all-targets`, `-p loki-engine --features fixtures --all-targets` and `-p loki-engine --no-default-features --all-targets` zero warnings; `cargo test --workspace -- --test-threads=2` **1091 passed, 0 failed, 2 ignored** (1089 unit/integration + 2 `loki-io` doctests; RTX 4080 zero adapter skips; breakdown: `loki-engine` 699 passed + 1 ignored [554 lib + 145 integration: 17 `deepseek_v41`, 16 `formats`, 13 `glm5_next`, 6 `glm5_next_config`, 9 `glm5_next_ops`, 6 `glm5_next_real`, 1 `glm5_next_real_hybrid`, 28 `mimo2`, 12 `minimaxm3`, 23 `muse_glimmer`, 14 `qwen4exp`], `loki-formats` 101, `loki-cli` 27, `loki-gguf` 101 + 1 ignored, `loki-tokenizer` 16, `loki-registry` 4, `loki-serve` 67, `loki-io` 74 + 2 doctests); `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture --test-threads=2` same **1091 passed, 0 failed, 2 ignored** with clean GPU-skip behavior. Release `cargo build --release -p loki-cli` and `cargo build --release -p loki-engine --features fixtures --examples` succeed. Measured synthetic benchmark (`cargo run --release -p loki-engine --example spec_adapter_bench`): synthetic dense 4-layer/512-hidden 5-token cycle model (~48 MiB F32, 100% acceptance, 64 greedy tokens, median of 7) **1.225x** at `draft_max=4` (102.674 ms -> 83.838 ms; 81 rounds, 318/318 drafts) and **1.397x** at `draft_max=8` (110.981 ms -> 79.437 ms; 77 rounds, 371/371 drafts); committed `minimaxm3_tiny.gguf` repeat prompt fixture **0.913x** with 0/40 accepted (honest negative: cache-resident tiny weights, unproductive gate disable). Dense/paged GPU regression paths untouched (no dense GPU model artifact in this worktree to re-measure; recorded SHA-256 hashes `0668393eb128cd8c33105d258ba8b60097a4aaeb238cdcd904ec939ecf459c30` / `6545d742cf22510b7f176cc045175df25cdbaf4b67e0d4d6fe15d7b2c62da5d8` expected unchanged). Hygiene: `docs/SPECULATION.md` + adapter docs updated; README/REFERENCE/PORTING/MODEL_FORMATS counts synced; `.gitattributes` LF pins intact; no forbidden names/local paths in new files; no push/master merge.

## Notes on upstream compatibility

- Upstream uses CUDA-specific numerics (fp16/bf16/int8 attention, custom quantization) and a
  different KV layout. Loki computes attention in f32 with an f16 KV cache and scalar CPU kernels, so
  token-for-token equality with upstream is not expected; greedy outputs should be coherent and
  close for standard F16/Q4_K_M GGUFs.
- Upstream's OpenAI/Anthropic compatibility layer is much broader (tools, media, structured output,
  prompt caching). Loki implements the text-only subset described above plus token-masked JSON
  object / JSON-Schema-subset `response_format` constraints on OpenAI chat and generated-token
  logprobs + `logit_bias` on OpenAI chat/completions (see Feature parity), and returns explicit
  errors for unsupported request features rather than silently ignoring them where practical.
- `loki-registry` relies on crates.io `reqwest` + `rustls` (ring provider). On Windows, HTTPS works
  after `rustls::crypto::ring::default_provider()` is installed once (done automatically by
  `loki_registry::install_crypto_provider`).

- Low-memory 12 GB baseline (`feat/low-memory-12gb`): unified `loki_formats::memory` (re-exported as `loki_engine::memory`) queries physical/available RAM once and computes RAM-aware defaults for host expert/Engram caches, conversion materialization, default VRAM budgets and safe multi-slot host-state guards; `--low-memory`/`LOKI_LOW_MEMORY`/`EngineOptions.low_memory`/`ServerConfig.low_memory` select the low-memory profile (automatically active on <= 12 GiB RAM); `ModelInfo.memory` and serve `/props.memory` report the plan; standard KV/scratch, MiMo2 rings, Muse-Glimmer KV and GPU expert staging use fallible allocations; MiniMax 32K state is RAM-guarded; see `docs/LOW_MEMORY.md`. Verification: fmt clean; checks all-targets + fixtures + no-default zero warnings; `cargo test --workspace -- --test-threads=2` = **1086 unit/integration + 2 doctests = 1088 passed, 0 failed, 2 ignored**; no-adapter run same 1088 pass and **174 skip lines**; release builds; dense 32-token `0668393e...` and dense/paged 16-token `6545d742...` hashes unchanged.
