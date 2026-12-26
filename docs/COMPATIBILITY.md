# Engine Compatibility Matrix

This guide is the single compatibility registry for every architecture, backend, format, CLI
command and HTTP endpoint in Loki. It mirrors the code-level validators (`loki inspect`,
`validate_*_options`, `ModelInfo`, `/props`, `/v1/models`) and the compatibility gate tests.

## Model × Backend × Format

| Architecture ID | CPU | wgpu GPU / hybrid | Direct-load formats | `ModelInfo.kv_type` | `ModelInfo.offload` | MTP / NextN | Vision | `loki convert` |
|---|---|---|---|---|---|---|---|---|
| `llama`, `mistral`, `qwen2`, `qwen3` | Yes (dense transformer, AVX-512/AVX2/scalar) | Yes: full GPU + `--gpu-layers N\|auto` hybrid | GGUF single/split; SafeTensors (single/sharded/HF dir); PyTorch `.bin` (single/sharded/HF dir) | `f16` (default) or `int8` | `Some` unified offload plan (`cpu`/`gpu`/hybrid/tier plan) | No | No | Yes: SafeTensors, PyTorch `.bin`, HF dir, split GGUF merge (`--to gguf`, optional `--quant`) |
| `qwen3moe`, `mixtral` | Yes (batched MoE + shared raw expert cache) | Yes: full GPU/hybrid, raw or packed MoE experts, VRAM expert LRU | GGUF single/split; SafeTensors (single/sharded/HF dir); PyTorch `.bin` (single/sharded/HF dir) | `f16` or `int8` | `Some` unified offload plan | No | No | Yes: same as dense (MoE gather materialization budget applies) |
| `qwen4exp` | Yes (40 text layers, PLE n-gram table, f32 state) | Yes: wgpu hybrid (`gpu (... hybrid)`) with dense VRAM weights + VRAM expert LRU; partial `--gpu-layers N` deferred | GGUF single/split; canonical Qwen4-35B-A3B legacy v3 `.ninfer` | `f32` (CPU); `f16` (default) or `int8` (GPU) | `None` (dedicated layout in `ModelInfo.qwen4exp`; GPU layout in `qwen4exp.gpu`) | GPU: built-in draft block (MTP); CPU: skipped with warning | Yes, with `--mmproj` | Yes for canonical Qwen4 `.ninfer` (transforms streamed to GGUF); no GGUF→GGUF conversion |
| `muse-glimmer` | Yes (dense 52-layer text, bounded sliding rings) | Yes: wgpu GPU/hybrid prefix planner (GPU prefix + CPU tail) | GGUF single/split | `f32` (CPU); `f16` (default) or `int8` (GPU; hybrid CPU tail f32) | `None` (`ModelInfo.muse_glimmer.gpu` holds layout) | No | Yes, with `--mmproj` | No (no HF synthesis; GGUF-only) |

### Format notes

- **GGUF** is the native mmap path for every architecture. Split shard sets
  (`<prefix>-NNNNN-of-MMMMM.gguf`) are opened from any shard or the shard directory and merged
  behind one `GgufFile` view; `loki inspect` reports merged totals + shard list.
- **SafeTensors / PyTorch `.bin` / Hugging Face directories** synthesize a read-only virtual
  GGUF view directly for `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral`. Legacy v3
  `.ninfer` containers load directly only for the canonical `qwen4exp` layout; others inspect with `loadable: false` and an inspect-only hint.
- **Legacy GGML and ONNX** are detect/inspect-only (`loadable: false`); no execution or conversion.
- **`loki inspect` loadability** for GGUF is true when the architecture is in the table above,
  every tensor storage type is supported, and `tokenizer.ggml.tokens` is present. `qwen4exp`
  additionally validates its real checkpoint geometry on load; header-only fixtures are
  inspect-only until geometry matches.
- **GLM-5.3-Flash, MiMo-V2.6-Flash, MiniMax-M3.1-Flash and DeepSeek-V4.1-Flash** run with
  [loki-big-moe](https://github.com/bdwithganesh/loki-big-moe). `loki inspect` recognizes their
  files and names that program, and so does the error when one is loaded.

## CLI and HTTP Command Matrix

| Architecture | `inspect [--json]` | `info` (CPU validation) | `tokenize` | `run` (`--messages` / `--prompt`) | `bench` | `serve` (`/health`, `/props`, `/v1/models`, `/apply-template`, chat/completions) | `convert` / `quantize` |
|---|---|---|---|---|---|---|---|
| `llama`, `mistral`, `qwen2`, `qwen3` | Yes | Yes (reports the default context and its KV bytes) | Yes | Yes (CPU + GPU/hybrid when available) | Yes (CPU/GPU, JSON) | Yes | `convert` yes; `quantize` yes |
| `qwen3moe`, `mixtral` | Yes | Yes | Yes | Yes | Yes | Yes | `convert` yes; `quantize` yes |
| `qwen4exp` | Yes | Yes (CPU validation; GPU-only flags ignored by `info`) | Yes | Yes (CPU/hybrid; partial layer offload rejected) | Yes | Yes (summaries attached under `qwen4exp` / `qwen4exp.gpu`) | `.ninfer` convert; `quantize` on GGUF |
| `muse-glimmer` | Yes | Yes | Yes | Yes (CPU/hybrid; dense only) | Yes | Yes (`muse_glimmer` + `muse_glimmer.gpu`) | No convert; `quantize` on GGUF |

### Consistency guarantees

- `loki info` and `loki tokenize` load on the CPU validation runtime: GPU-only budgets/caches/
  formats are cleared so metadata validation works on CPU-only machines, while options
  unsupported by the CPU validation path (such as `--kv-type int8` for `qwen4exp`) are still
  rejected.
- `/props` and `/v1/models` both report `format`, `backend`, `kv_type`, `architecture`/
  `architecture_name`, and `warnings`. `/props` additionally attaches all present architecture
  summaries (`qwen4exp`, `muse_glimmer`) and the optional standard `offload` plan.
- Dedicated architectures never publish a generic advisory `offload` plan: `ModelInfo.offload`
  and `/props.offload` stay absent/`None`; their layout is reported in the architecture-specific
  summary. Standard dense/MoE architectures expose the unified `offload` plan.
- `kv_type` is reported as `f32` on the `qwen4exp` and `muse-glimmer` CPU runners, `f16`
  (default) or `int8` on their GPU runners, `"f16 on the GPU, f32 on the CPU"` /
  `"int8 on the GPU, f32 on the CPU"` for hybrid `muse-glimmer` runs, and as the selected
  `f16`/`int8` format for standard dense/MoE models.
- Warnings surface deferred/validated components, such as the draft block of `qwen4exp` on the CPU.

## Deferred / Unsupported Options Reference

`Yes` = accepted on that path, `CPU` = accepted only on the CPU path, `GPU` = accepted only on
GPU/hybrid path, `Reject` = explicit `UnsupportedFeature`/validation error.

| Architecture | `--speculative` / `--draft-model` | `--prompt-cache-dir` | `--kv-page-dir` (+pool/kib) | `--kv-type int8` | `--gpu-weights` non-default | `--moe-expert-format` packed | `--moe-fast-path` | `--offload-mode` / RAM/disk tier flags | `--moe-expert-cache-mib` | `--moe-host-cache-mib` | `--vram-budget-mib` | `--gpu-layers` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `llama`/`mistral`/`qwen2`/`qwen3` | Yes | Yes | Yes (GPU) | Yes | Yes | n/a | n/a | Yes | Yes (MoE only for cache flags) | Yes | Yes | All/auto/N |
| `qwen3moe`/`mixtral` | Yes | Yes | GPU only (rejected for MoE Phase 1) | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | All/auto/N |
| `qwen4exp` | CPU: prompt lookup and draft GGUF; GPU: prompt lookup and the built-in draft block | Reject | Reject | GPU | Reject | Reject | Reject | Reject | GPU path only (`>0`, max 131072 MiB) | Reject | GPU path only | All/Auto/0 or N >= 40 (partial rejected) |
| `muse-glimmer` | CPU: prompt lookup and draft GGUF; GPU: a DFlash-2 draft model, if the whole model is on the GPU | Reject | Reject | GPU | Reject | Reject | Reject | Reject | Reject | Reject | GPU path only | GPU path only (all/auto/N) |

Additional rules enforced by the engine:

- On `--device auto` CPU fallback, explicit GPU-only budgets/caches/formats are rejected rather
  than silently ignored for `qwen4exp` and `muse-glimmer`.
- Snapshot save/restore is implemented for the standard CPU/GPU/hybrid backends; dedicated
  `qwen4exp` and `muse-glimmer` return explicit `UnsupportedFeature` snapshot errors.

## Verification Gate

The compatibility gate is covered by lightweight, memory-safe tests:

- `crates/loki-engine/tests/compat_matrix.rs`: all-architecture `inspect`/`architecture_of`,
  malformed/truncated header negative cases across GGUF/SafeTensors/PyTorch/legacy v3/GGML/ONNX,
  `validate_*_options` accept/reject matrices for every dedicated backend, and clear metadata /
  unsupported-architecture errors on header-only fixtures.
- `crates/loki-cli/tests/compat_matrix.rs`: all-architecture `inspect`, negative inputs,
  `info`/`tokenize`/chat `run`/`bench` for tiny engine fixtures (`llama`, `mistral`, `qwen2`,
  `qwen3`, `qwen3moe`, `mixtral`, `muse-glimmer`), fixed-geometry clear-error/deferred-option checks
  (`qwen4exp`) and `convert` boundary errors.
- `crates/loki-serve/tests/compat_matrix.rs`: `/health`, `/props`, `/v1/models`,
  `/apply-template` and `/v1/chat/completions` across every engine-loadable tiny architecture,
  including dedicated summary attachment, absent `offload` on dedicated backends, `kv_type`
  consistency and API-key auth.
- Existing model-specific suites cover synthetic runner/parity tests, env-gated real-checkpoint
  tests (`LOKI_*_MODEL`), split/HF/legacy-v3 conversion tests and real-weight parity probes.

The fixtures are tiny (`loki_engine::fixtures`, `fixtures` feature) and generated at test time; no
real model downloads or heavy runs are required.
