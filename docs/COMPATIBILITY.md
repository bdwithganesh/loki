# Engine Compatibility Matrix

This guide is the single compatibility registry for every architecture, backend, format, CLI
command and HTTP endpoint in Loki. It mirrors the code-level validators (`loki inspect`,
`validate_*_options`, `ModelInfo`, `/props`, `/v1/models`) and the compatibility gate tests.

## Model × Backend × Format

| Architecture ID | CPU | wgpu GPU / hybrid | Direct-load formats | `ModelInfo.kv_type` | `ModelInfo.offload` | MTP / NextN | Vision | `loki convert` |
|---|---|---|---|---|---|---|---|---|
| `llama`, `mistral`, `qwen2`, `qwen3` | Yes (dense transformer, AVX-512/AVX2/scalar) | Yes: full GPU + `--gpu-layers N\|auto` hybrid | GGUF single/split; SafeTensors (single/sharded/HF dir); PyTorch `.bin` (single/sharded/HF dir) | `f16` (default) or `int8` | `Some` unified offload plan (`cpu`/`gpu`/hybrid/tier plan) | No | No | Yes: SafeTensors, PyTorch `.bin`, HF dir, split GGUF merge (`--to gguf`, optional `--quant`) |
| `qwen3moe`, `mixtral` | Yes (batched MoE + shared raw expert cache) | Yes: full GPU/hybrid, raw or packed MoE experts, VRAM expert LRU | GGUF single/split; SafeTensors (single/sharded/HF dir); PyTorch `.bin` (single/sharded/HF dir) | `f16` or `int8` | `Some` unified offload plan | No | No | Yes: same as dense (MoE gather materialization budget applies) |
| `qwen4exp` | Yes (40 text layers, PLE n-gram table, f32 state) | Yes: wgpu hybrid (`gpu (... hybrid)`) with dense VRAM weights + VRAM expert LRU; partial `--gpu-layers N` deferred | GGUF single/split; canonical Qwen4-35B-A3B legacy v3 `.ninfer` | `f32` | `None` (dedicated layout in `ModelInfo.qwen4exp`; GPU layout in `qwen4exp.gpu`) | Validated NextN block(s) skipped with warning; execution deferred | Yes, with `--mmproj` | Yes for canonical Qwen4 `.ninfer` (transforms streamed to GGUF); no GGUF→GGUF conversion |
| `mimo2` | Yes (48 text layers + 3 validated NextN blocks; f32 KV state) | Yes: wgpu GPU/hybrid (`gpu (mimo2 ...)` / `hybrid (mimo2 ...)`) with batched prefill and host-RAM expert cache | GGUF (header/meta/tensor validation strict) | `f32` | `None` (`ModelInfo.mimo2` + `mimo2_gpu`) | 3 NextN/MTP blocks validated but not executed; warning emitted | Yes, with `--mmproj` | No (GGUF-only backend) |
| `muse-glimmer` | Yes (dense 52-layer text, bounded sliding rings) | Yes: wgpu GPU/hybrid prefix planner (GPU prefix + CPU tail) | GGUF single/split | `f32` | `None` (`ModelInfo.muse_glimmer.gpu` holds layout) | No | Yes, with `--mmproj` | No (no HF synthesis; GGUF-only) |
| `deepseek_v41` | Yes (CPU text path, 2-container `.ninfer` or validated GGUF inventory) | Yes: wgpu hybrid (`gpu (deepseek_v41 hybrid ...)`) with dense VRAM + host-RAM expert tier | Legacy v3 `.ninfer` main + Engram table companion (sibling discovery or `--engram-table`); GGUF with strict inventory | `f32` (label `f32 (latent)`) | `None` (`ModelInfo.deepseek_v41` + `deepseek_v41_gpu`) | DSpark drafting & MTP deferred | Yes, from the container itself | No (two-container `.ninfer` is direct-load only; `loki convert` rejected with hint) |
| `glm5-next` | Yes (45 text layers: 34 KDA + 11 MLA/DSA indexer) | Yes: wgpu GPU/hybrid sparse-prefix (`gpu (glm5-next ...)` / `hybrid (...)`), VRAM + host-RAM expert caches | Split GGUF (or single-file GGUF) | `f32` (latent/recurrent state) | `None` (`ModelInfo.glm5_next.gpu` holds layout) | MTP/NextN block 45 validated and skipped with warning; execution deferred | Yes, with `--mmproj` | No (GGUF input only) |
| `minimaxm31_sakura` | Yes (60-layer MSA/MoE, f16 K/V + f32 indexer state) | Yes: wgpu hybrid with all dense weights in VRAM and routed experts shared between a VRAM cache and the CPU; `--gpu-layers N` deferred | Split/single GGUF | `f16` | `None` (`ModelInfo.minimaxm3` summary) | DSpark drafting deferred | Yes, with `--mmproj` | No (GGUF input only) |

### Format notes

- **GGUF** is the native mmap path for every architecture. Split shard sets
  (`<prefix>-NNNNN-of-MMMMM.gguf`) are opened from any shard or the shard directory and merged
  behind one `GgufFile` view; `loki inspect` reports merged totals + shard list.
- **SafeTensors / PyTorch `.bin` / Hugging Face directories** synthesize a read-only virtual
  GGUF view directly for `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`, `mixtral`. Legacy v3
  `.ninfer` containers load directly only for canonical `qwen4exp` and `deepseek_v41` layouts;
  other legacy v3 architectures inspect with `loadable: false` and an inspect-only hint.
- **Legacy GGML and ONNX** are detect/inspect-only (`loadable: false`); no execution or conversion.
- **`loki inspect` loadability** for GGUF is true when the architecture is in the 12-adapter list,
  every tensor storage type is supported, and `tokenizer.ggml.tokens` is present. Fixed-geometry
  adapters (`qwen4exp`, `mimo2`, `glm5-next`) additionally validate their real checkpoint geometry
  on load; header-only fixtures are inspect-only until geometry matches.

## CLI and HTTP Command Matrix

| Architecture | `inspect [--json]` | `info` (CPU validation) | `tokenize` | `run` (`--messages` / `--prompt`) | `bench` | `serve` (`/health`, `/props`, `/v1/models`, `/apply-template`, chat/completions) | `convert` / `quantize` |
|---|---|---|---|---|---|---|---|
| `llama`, `mistral`, `qwen2`, `qwen3` | Yes | Yes (reports default `min(ctx, 8192)` capacity + KV bytes) | Yes | Yes (CPU + GPU/hybrid when available) | Yes (CPU/GPU, JSON) | Yes | `convert` yes; `quantize` yes |
| `qwen3moe`, `mixtral` | Yes | Yes | Yes | Yes | Yes | Yes | `convert` yes; `quantize` yes |
| `qwen4exp` | Yes | Yes (CPU validation; GPU-only flags ignored by `info`) | Yes | Yes (CPU/hybrid; partial layer offload rejected) | Yes | Yes (summaries attached under `qwen4exp` / `qwen4exp.gpu`) | `.ninfer` convert; `quantize` on GGUF |
| `mimo2` | Yes | Yes (CPU validation) | Yes | Yes (CPU/GPU/hybrid; `mimo2_prefill_chunk` only on GPU) | Yes | Yes (`mimo2` + `mimo2_gpu`) | No convert; `quantize` on GGUF |
| `muse-glimmer` | Yes | Yes | Yes | Yes (CPU/hybrid; dense only) | Yes | Yes (`muse_glimmer` + `muse_glimmer.gpu`) | No convert; `quantize` on GGUF |
| `deepseek_v41` | Yes | Yes | Yes | Yes with `--no-engram` degraded or resolved Engram companion | Yes | Yes (`deepseek_v41` + `deepseek_v41_gpu`); `/props` warnings surface Engram state | No convert; `quantize` on GGUF |
| `glm5-next` | Yes | Yes | Yes | Yes (split/single GGUF; CPU/GPU/hybrid) | Yes | Yes (`glm5_next` + `glm5_next.gpu`) | No convert; `quantize` on GGUF |
| `minimaxm31_sakura` | Yes | Yes (CPU validation; GPU flags cleared for `info`/`tokenize`) | Yes | Yes (CPU/hybrid; partial layer offload rejected) | Yes | Yes (`minimaxm3` summary) | No convert; `quantize` on GGUF |

### Consistency guarantees

- `loki info` and `loki tokenize` load on the CPU validation runtime: GPU-only budgets/caches/
  formats are cleared so metadata validation works on CPU-only machines, while unsupported
  options such as `--kv-type int8` are still rejected.
- `/props` and `/v1/models` both report `format`, `backend`, `kv_type`, `architecture`/
  `architecture_name`, and `warnings`. `/props` additionally attaches all present architecture
  summaries (`qwen4exp`, `mimo2`/`mimo2_gpu`, `minimaxm3`, `muse_glimmer`, `glm5_next`,
  `deepseek_v41`/`deepseek_v41_gpu`) and the optional standard `offload` plan.
- Dedicated architectures never publish a generic advisory `offload` plan: `ModelInfo.offload`
  and `/props.offload` stay absent/`None`; their layout is reported in the architecture-specific
  summary. Standard dense/MoE architectures expose the unified `offload` plan.
- `kv_type` is reported as `f32` for `qwen4exp`, `mimo2`, `muse-glimmer`, `glm5-next` and
  `deepseek_v41` (f32 latent/recurrent state), `f16` for `minimaxm31_sakura`, and the selected
  `f16`/`int8` format for standard dense/MoE models.
- Warnings surface deferred/validated components: NextN blocks for `mimo2` and `qwen4exp`,
  MTP/NextN block 45 for `glm5-next`, and Engram degraded/disabled state for `deepseek_v41`.

## Deferred / Unsupported Options Reference

`Yes` = accepted on that path, `CPU` = accepted only on the CPU path, `GPU` = accepted only on
GPU/hybrid path, `Reject` = explicit `UnsupportedFeature`/validation error.

| Architecture | `--speculative` / `--draft-model` | `--prompt-cache-dir` | `--kv-page-dir` (+pool/kib) | `--kv-type int8` | `--gpu-weights` non-default | `--moe-expert-format` packed | `--moe-fast-path` | `--offload-mode` / RAM/disk tier flags | `--moe-expert-cache-mib` | `--host-expert-cache-mib` / `--moe-host-cache-mib` | `--mimo2-prefill-chunk` | `--vram-budget-mib` | `--gpu-layers` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `llama`/`mistral`/`qwen2`/`qwen3` | Yes | Yes | Yes (GPU) | Yes | Yes | n/a | n/a | Yes | Yes (MoE only for cache flags) | `--moe-host-cache-mib` yes | Reject | Yes | All/auto/N |
| `qwen3moe`/`mixtral` | Yes | Yes | GPU only (rejected for MoE Phase 1) | Yes | Yes | Yes | Yes | Yes | Yes | `--moe-host-cache-mib` yes | Reject | Yes | All/auto/N |
| `qwen4exp` | CPU: prompt lookup and draft GGUF; GPU: prompt lookup and the built-in draft block | Reject | Reject | Reject | Reject | Reject | Reject | Reject | GPU path only (`>0`, max 131072 MiB) | Reject | Reject | GPU path only | All/Auto/0 or N >= 40 (partial rejected) |
| `mimo2` | CPU path; no effect on the GPU path (warning) | Reject | Reject | Reject | Reject | GPU: `auto`/`raw` only | GPU: `auto`/`off` | Reject | GPU path only | GPU: `--host-expert-cache-mib` only | GPU: 1..=32 | GPU path only | All/auto/N/0 |
| `muse-glimmer` | CPU path; no effect on the GPU path (warning) | Reject | Reject | Reject | Reject | Reject | Reject | Reject | Reject | Reject | Reject | GPU path only | GPU path only (all/auto/N) |
| `deepseek_v41` | CPU path; no effect on the GPU path (warning) | Reject | Reject | Reject | Reject | GPU: `auto`/`raw` only | Reject (`off`) | Reject | Reject | GPU: `--host-expert-cache-mib` (max 1048576 MiB); `--expert-cache-mib` override | Reject | GPU path only | All/Auto/0 or N >= 40 (partial rejected) |
| `glm5-next` | CPU path; no effect on the GPU path (warning) | Reject | Reject | Reject | Reject | GPU: `auto`/`raw` only | GPU: `auto`/`off` | Reject | GPU path only (max 131072 MiB) | GPU: either flag, must agree if both set | Reject | GPU path only | GPU prefix 1..=45, all/auto/0 (0 CPU) |
| `minimaxm31_sakura` | CPU path; no effect on the GPU path (warning) | Reject | Reject | Reject | Reject | Reject | Reject | Reject | Host-RAM expert budget (max 262144 MiB) | Reject | Reject | Reject | All or 0 (partial and auto rejected) |

Additional rules enforced by the engine:

- `minimaxm31_sakura` keeps all dense weights on the GPU or, with `--gpu-layers 0`, none of them:
  partial layer counts, `auto` and `--device gpu --gpu-layers 0` are rejected by the engine.
- On `--device auto` CPU fallback, explicit GPU-only budgets/caches/formats are rejected rather
  than silently ignored for `qwen4exp`, `mimo2`, `muse-glimmer`, `glm5-next` and `deepseek_v41`.
- `--host-expert-cache-mib` is accepted only by `mimo2`, `deepseek_v41` and `glm5-next`;
  `--mimo2-prefill-chunk` only by `mimo2`; all other architectures reject them before loading.
- Snapshot save/restore is implemented for the standard CPU/GPU/hybrid backends; dedicated
  `qwen4exp`, `mimo2`, `muse-glimmer`, `deepseek_v41`, `glm5-next` and `minimaxm31_sakura`
  return explicit `UnsupportedFeature` snapshot errors.

## Verification Gate

The compatibility gate is covered by lightweight, memory-safe tests:

- `crates/loki-engine/tests/compat_matrix.rs`: all-architecture `inspect`/`architecture_of`,
  malformed/truncated header negative cases across GGUF/SafeTensors/PyTorch/legacy v3/GGML/ONNX,
  `validate_*_options` accept/reject matrices for every dedicated backend, and clear metadata /
  unsupported-architecture errors on header-only fixtures.
- `crates/loki-cli/tests/compat_matrix.rs`: all-architecture `inspect`, negative inputs,
  `info`/`tokenize`/chat `run`/`bench` for tiny engine fixtures (`llama`, `mistral`, `qwen2`,
  `qwen3`, `qwen3moe`, `mixtral`, `minimaxm31_sakura`, `muse-glimmer`, `deepseek_v41`),
  fixed-geometry clear-error/deferred-option checks (`qwen4exp`, `mimo2`, `glm5-next`),
  MiniMax layer-split rejection and `convert` boundary errors.
- `crates/loki-serve/tests/compat_matrix.rs`: `/health`, `/props`, `/v1/models`,
  `/apply-template` and `/v1/chat/completions` across every engine-loadable tiny architecture,
  including dedicated summary attachment, absent `offload` on dedicated backends, `kv_type`
  consistency and API-key auth.
- Existing model-specific suites cover synthetic runner/parity tests, env-gated real-checkpoint
  tests (`LOKI_*_MODEL`), split/HF/legacy-v3 conversion tests and real-weight parity probes.

The fixtures are tiny (`loki_engine::fixtures`, `fixtures` feature) and generated at test time
except the committed MiniMax-M3 tiny reference fixture; no real model downloads or heavy runs
are required.
