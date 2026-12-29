# Muse-Glimmer 1.5 30B (`muse-glimmer`) wgpu GPU / hybrid backend

Status: **GPU/hybrid execution implemented** in
`crates/loki-engine/src/muse_glimmer/gpu.rs` with WGSL kernels in
`crates/loki-engine/src/shaders/muse_{gemv,embed,rmsnorm,qk_norm,rope,kv_store,attn,elem}.wgsl`.
The runner executes the dense text decoder on the wgpu/WGSL backend and keeps
the unchanged CPU kernels (`crates/loki-engine/src/muse_glimmer/runner.rs`) for
the CPU path and for the CPU tail of hybrid runs. This is an honest
**prefix-hybrid** design, not a full-GPU claim on 16 GB cards: the real IQ4_XS
checkpoint carries about **15.2 GB** of weights per token (embedding ~0.68 GiB,
untied Q6_K head ~1.03 GiB, 52 decoder layers ~12.5 GiB) plus KV/scratch, so a
16 GB RTX 4080 holds all 52 layers and the head once the embedding stays on the CPU
(13.49 GiB at context 1024). When the budget is smaller, a prefix of the layers runs
on the GPU and the CPU runner executes the tail plus final norm/head. The pure CPU path is
bit-identical to the previous release.

## Guessing ahead with a draft model

Every token needs nearly all weights, 14.5 GB in IQ4_XS, so the card cannot write more than about 49
tokens per second one by one. A DFlash-2 model guesses a block of tokens in one pass over its few layers, and the
large model checks the whole block in one pass, for little more than the price of one token. It reads
the hidden states of the large one, uses its output matrix, and never changes an answer: guesses that
differ from what the large model would have chosen are thrown away, for sampled requests as well.

Loki takes a DFlash-2 GGUF that lies beside the model file, or the one named with `--draft-model`.
`--speculative off` goes without it. Tested with `DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf`
(0.9 GB) from [ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM](https://huggingface.co/ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM).

Tokens per second on an RTX 4080 16 GB, for 300 tokens over the server, one request at a time, with a
file in IQ3_XXS (12.6 GB, 30 December 2026):

| | Code | Story | Explanation | Mathematics | JSON | Hindi | Rewriting | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| With the draft model | 151 | 61 | 83 | 158 | 184 | 71 | 207 | 131 |
| The same without matrix units | 82 | 47 | 57 | 91 | 98 | 52 | 98 | 75 |
| Without the draft model | 38 | 40 | 40 | 40 | 39 | 39 | 40 | 39 |

Version 0.1.0 reached 65 on average with a file in IQ4_XS (15.2 GB). It could not put this one on the
GPU.

- It needs the whole large model on the GPU. If layers run on the processor, Loki says so and
  goes on without guesses.
- How many tokens it guesses follows from how likely they are to be right and from what a pass costs.
- If answers are chosen at random, the guesses are chosen with the same random numbers. That does not
  change the probabilities, and the two models agree more often.
- Without a draft model, text that repeats an earlier passage is copied ahead and checked in the same
  way.

The code is in `gpu_draft.rs` and `lookahead.rs`.

## Several conversations in one pass

A pass over 16 tokens takes 28 ms and one over a single token 26, so conversations at the same time
share their passes, up to eight of them. Each one hands over its tokens, and one thread runs a pass for
all; the draft model does the same with its guesses. What a conversation gets does not depend on the
others: with `temperature` 0 four agents give the same answers together as alone.

Tokens per second on the RTX 4080, 600 tokens each, for tasks about programs and one calculation. With
`temperature` 0.7 it is the range of four runs:

| Agents | Effort `xhigh`, `temperature` 0.7 | Effort `xhigh`, `temperature` 0 |
|---:|---:|---:|
| 1 | 121–124 | 101 |
| 4, together | 288–318 | 290 |
| 4, each | 72–93 | 73–94 |

- `loki serve` takes six conversations on 16 GB with this file; others wait. Eight that were started
  at the same time, with the effort `low`, wrote 358 tokens per second together.
- Prompts are read one after the other, 256 tokens in a pass. A later one goes first if it is much
  shorter, such as the result of a tool in a conversation that is already known. Beside answers that are
  being written the parts are 128 long, so those go on, at about 15 tokens per second each.
- Four agents that came at the same time with prompts of 1,900 to 2,500 tokens got their first token after
  4, 7, 10 and 14 seconds. Their second turn began within a second, also while other prompts were read.
  With 6,000 to 7,400 tokens it was 9, 19, 30 and 42 seconds, and up to 2.3 for the second turn.
- Clients that leave in the middle do not disturb the others. In a run of 150 seconds 567 left, and the
  131 answers written next to them were those that the model gives alone.
- With less video memory, the last layers are computed on the processor, which is much slower. Four short
  answers at a time took turns at 24 tokens per second together with a budget of 10,000 MiB, at 8 with
  6,000 and at 4 with 3,000, instead of 286 with the whole model on the GPU. The answers were the same.

The code is in `muse_glimmer/gpu/rounds.rs` and `meeting.rs`.

## Matrix units

Newer GPUs have units that multiply small matrices. Loki uses them through the Vulkan extension
[`VK_KHR_cooperative_matrix`](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html)
if the driver offers them for half floats, and if they fit all matrices of the model. The shading language
of WebGPU does not have them, so these kernels are written in GLSL and lie in `shaders/cores` as SPIR-V.
They read the weights as they are in the file.

They have been tested on an NVIDIA RTX 4080 only. `LOKI_GPU_CORES=0` goes without them. The inputs are
rounded to half floats, so the logits differ a little from those of the other kernels.

## Coverage (what runs where)

| Stage | GPU | CPU | Notes |
|---|---|---|---|
| Token embedding lookup + weightless RMSNorm | - | Yes | One row per token is dequantized and normalized on the CPU and uploaded, which saves ~0.7 GiB of VRAM |
| Centered pre-attention / post-attention / FFN / post-FFN RMSNorm | Yes | Tail | Stored `1+w` gains uploaded as f32 aux; eps 1e-5 / post eps 1e-8 |
| Q/K/V projections | Yes | Tail | Raw dense GEMV (`muse_gemv.wgsl`), or products on matrix units (`shaders/cores`); Q/K/V are fused into one buffer/dispatch when they share storage type/stride, otherwise three dispatches |
| Per-head QK RMSNorm (3.87 / 1.0 gains) | Yes | Tail | `muse_qk_norm.wgsl`, one workgroup per head |
| Interleaved RoPE (sliding layers) / NoPE (full layers) | Yes | Tail | `muse_rope.wgsl` only for sliding layers; full NoPE layers skip it |
| KV store (f16 full tables + bounded sliding rings; optional packed int8) | Yes | Tail | `muse_kv_store.wgsl`: `main` stores half-float rows; `--kv-type int8` selects `main_i8`, packing signed bytes with K/V absmax scales per (position, kv head). One KV buffer per GPU layer per slot; row slot is table index or ring `pos % ring_len` |
| GQA attention (full causal / sliding window, no sinks) | Yes | Tail | `muse_attn.wgsl` (`main` f16, `main_i8` int8) for single tokens; `attention.wgsl` / `attention_i8.wgsl` for prompt passes (`attend`, `share`/`merge`, `part`/`join`); 256-lane workgroup per query head, f32 softmax/accumulation, score scratch in activation arena |
| Sigmoid attention gate | Yes | Tail | `muse_elem.wgsl` mode 0 (`attn_out *= sigmoid(gate)`) |
| Attention output projection | Yes | Tail | Dense GEMV |
| Post-attention norm (eps 1e-8) + residual | Yes | Tail | RMSNorm + `muse_elem.wgsl` residual add |
| FFN norm + gate/up + SwiGLU + down + post-FFN norm + residual | Yes | Tail | Gate/up fused when storage types match; `muse_elem.wgsl` mode 1 SwiGLU; otherwise separate dispatches |
| Final RMSNorm + untied output head + logit multiplier/tanh softcap | Yes (full GPU) | Yes (hybrid) | Full GPU: `muse_rmsnorm` + raw Q6_K/F32 head GEMV + `muse_elem` mode 3 (`cap * tanh(logit*scale/cap)`). Hybrid: CPU tail runs final norm/head/softcap unchanged |
| Hybrid hidden-state handoff | readback | - | After GPU layer `split-1`, the residual stream (`hidden` f32, 6,656 values for the real model) is copied to a mapped readback buffer and passed to `MuseGlimmerRunner::forward_from_hidden` |
| Hybrid CPU tail layers `split..n_layer` | - | Yes | Existing CPU kernels (`matvec_view`, centered norms, RoPE, attention, SwiGLU, final norm/head); `MuseGlimmerRunner::new_range` owns only tail-layer KV (`SlotState::new_range`) |
| Sampling, tokenizer, chat rendering, stop ids | - | Yes | Unchanged CPU paths; logits read back once per final token |
| Batched prompt prefill / token GEMM | Yes | Yes | Up to 256 tokens per pass; a prefix on the GPU hands the hidden states of all of them to the processor, which takes up to 128 together |

There is no silent CPU fallback for a "GPU" op. `ModelInfo.muse_glimmer.gpu`
reports the layout, backend (`"gpu"` or `"hybrid"`), layer split, KV/scratch
accounting, and the explicit GPU/CPU operation lists.

## GPU/hybrid memory layout and planner

The planner (`muse_glimmer/gpu.rs::estimate_fixed_bytes` / `plan_layers`)
accounts for:

- **GPU-resident weights**: `token_embd.weight` + layers `0..gpu_layers` (each
  layer's 8 matrices stored in their raw GGUF blocks, with Q/K/V and
  gate/up concatenated into single buffers when types/row strides match). The
  untied `output.weight` head (and `output_norm`) is uploaded only when all
  `n_layer` layers run on the GPU (full-GPU mode); a hybrid run keeps the head
  on the CPU.
- **Aux f32 table**: per-GPU-layer norms (`attn_norm`, `attn_q_norm`,
  `attn_k_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`) plus RoPE
  inverse frequencies (and `output_norm` in full-GPU mode).
- **Per-slot KV (`kv_bytes_gpu`)**: exact `K+V` bytes for GPU layers, where
  `rows` is `min(capacity, 2048 + 64)` for sliding layers and `capacity` for
  full layers. `--kv-type f16` (default): `rows * kv_dim * 4` (K and V half
  floats). `--kv-type int8`: `rows * (kv_dim * 2 + 8 * n_head_kv)` (K and V packed
  signed bytes plus `n_head_kv` f32 K and V absmax scales per position; on the
  30B geometry a row is 528 bytes instead of 1,024). **Multiplied by
  `max_slots`** in the VRAM plan. The planner (`plan_layers_with_kv_type`) and
  `estimate_fixed_bytes` take the cache type into account. Every slot owns its
  own per-layer KV buffers (multi-slot engine slots share the weights/device only).
- **Per-slot scratch**: activation/score arena (including a `n_head *
  score_stride` attention score region and the `n_vocab` logits region in
  full-GPU mode), the uniform parameter arena (reserved at 2 MiB; actual
  allocation is `uniform_slots * aligned_stride` where
  `uniform_slots = 16 + 28 * gpu_layers`), and readback buffers (logits for
  full GPU, hidden state for hybrid).
- **10% headroom** (`VRAM_HEADROOM_PERCENT`): the budget is multiplied by
  `100 / 110` before fitting weights/KV/scratch. The default Muse-Glimmer
  budget is **15,360 MiB** (`DEFAULT_MUSE_VRAM_BUDGET_MIB`, sized for a 16 GB
  card). On the real IQ4_XS artifact at 16 GB RTX 4080 and context 1024 this selects
  **52/52 layers** and the head. Before the embedding moved to the CPU, a 14,336 MiB
  budget selected 50/52 and `--vram-budget-mib 12288` 42/52 layers (~10.73 GiB
  weights, 42 MiB KV/slot), which left the tail layers plus final norm/head to the CPU.

The planner also checks every uploaded storage buffer against the adapter's
`min(max_buffer_size, max_storage_buffer_binding_size)` limit:
each layer's matrices (including fused Q/K/V and gate/up buffers), per-layer
KV, and `output.weight` only for the full-GPU candidate. A head or matrix
buffer that does not fit falls through to a shorter hybrid prefix instead of
failing after selection.

`--vram-budget-mib` validates positive/non-overflowing values, rejects a
budget that cannot fit even one GPU layer with a breakdown naming weights, aux,
KV and scratch (and suggests lowering `--ctx-size`, `--max-slots`,
`--gpu-layers`, or raising the budget / using `--device cpu`), and checks every
storage buffer (matrix, KV layer, activation, aux, arena) against
`max_buffer_size` / `max_storage_buffer_binding_size` before allocation.

The 15,360 MiB default assumes a 16 GB card. On `--device auto` with no
explicit `--vram-budget-mib`, if an automatic plan (`all`/`auto`) hits a wgpu
out-of-memory error during shared allocation, the loader drops the failed
context and retries with a halved GPU prefix until it fits. An OOM that still
remains (or one with an explicit layer count/budget) returns a clean
card-mismatch `EngineError` stating that the default budget assumes a 16 GB
card and that raising `--vram-budget-mib` cannot fix an allocation failure.

All shared allocations, per-slot runner allocations/bind groups, and every
forward encode + uniform `write_buffer` + `queue.submit` run inside wgpu
validation/out-of-memory error scopes (RAII `DeviceErrorScopes`); VRAM
exhaustion or validation failures surface as clean `EngineError`s naming the
phase/layer/context, never an uncaptured-error panic.

## Options and validation

`Engine::load` / `loki run` / `loki serve`:

- `--device cpu`, or `--gpu-layers 0`: unchanged CPU runner, backend label
  `cpu (muse-glimmer)`; output bytes/CPU behavior are unchanged. On this
  CPU-only path `--gpu-layers fixed N>0`, `--gpu-layers auto` and
  `--vram-budget-mib` are rejected; `--gpu-layers all` is the default-compatible
  no-op and stays accepted (so `--device cpu --gpu-layers all` runs CPU).
- `--device auto` (CLI default): selects the wgpu runner when an adapter is
  available. CPU fallback happens **only** when adapter probing/creation is
  unavailable (no matching adapter, `LOKI_GPU_ADAPTER` excludes all adapters,
  or the `gpu` feature is not compiled in), with label
  `cpu (muse-glimmer; auto: no GPU adapter available)` (or
  `...auto: GPU unavailable: <error>`). Budget, layer-count, OOM and feature
  errors are returned as errors rather than silently running CPU (except the
  no-explicit-budget automatic-plan OOM prefix retry described above).
- `--device gpu`: requires the wgpu runner and reports initialization errors.
- `--gpu-layers all` (the omitted CLI/`EngineOptions` default) and
  `--gpu-layers auto`: for muse-glimmer both are the same automatic planner,
  executed the largest GPU prefix `1..=n_layer` that fits the VRAM budget and
  per-buffer storage limits; if all layers fit, this is **full GPU**
  (`gpu (muse-glimmer, ...)`), otherwise **hybrid**
  (`hybrid (muse-glimmer, ...)`). The CLI help states this explicitly; use an
  explicit `--gpu-layers N` to force a specific prefix/full GPU. A 0-layer plan
  is an error suggesting `--device cpu`/`--gpu-layers 0`/a larger budget.
- `--gpu-layers N` (`1..=n_layer`): explicit **prefix hybrid** — GPU runs
  layers `0..N-1`, CPU tail runs `N..n_layer` plus final norm/head. `N =
  n_layer` is full GPU; `N > n_layer` (or `0`, handled as CPU) is rejected
  with a clear error. Labels are `gpu (muse-glimmer, <adapter>, 52/52 layers,
  kv f16|int8, embedding + weights ... GiB in VRAM, KV ... MiB/slot, vram budget ...
  MiB)` or the same with `hybrid` and `N/52 layers`.
- `--vram-budget-mib B`: total VRAM budget in MiB (default 15,360 for
  Muse-Glimmer; positive integer).
- `--gpu-weights` must remain the default (`auto`); `f32`/`q8_0`
  are rejected because the runner executes the stored blocks directly: F32 and the quantized
  GGML types that the engine for standard models reads, also mixed in one file. Matrices using
  other types (e.g. F16) are
  rejected with a clear `UnsupportedFeature`.
- `--kv-type f16|int8`: GPU layers use f16 half-float rows by default; `int8` packs
  K and V as signed bytes with K/V absmax scales per (position, kv head), and the
  prompt/decode store and attention kernels plus the planner are format-aware.
  `ModelInfo.kv_type` reports `f16`/`int8` on a full-GPU runner and
  `"f16 on the GPU, f32 on the CPU"` / `"int8 on the GPU, f32 on the CPU"` on a
  hybrid runner (the CPU tail keeps f32 KV). The pure CPU path and `--device auto`
  CPU fallback reject `--kv-type int8` because the CPU runner keeps an f32 cache.
- Still rejected on both CPU and GPU paths: paged KV
  (`--kv-page-dir*`), persistent prompt caches (`--prompt-cache-dir`),
  MoE expert-cache/format/
  fast-path flags, slot snapshots (`POST /slots/{id}?action=save|restore`),
  and non-GGUF HF mapping. Guessing ahead is described [below](#guessing-ahead-with-a-draft-model).
- `loki info` / `loki tokenize` keep their CPU validation-probe behavior
  (clear GPU-only flags, do not upload weights) and therefore report
  `backend = "cpu (muse-glimmer)"` with no `muse_glimmer.gpu` layout; `loki
  run`/`serve` and `Engine::load` report the actual GPU/hybrid label and
  layout. `loki inspect` is unchanged/header-only.
- `ModelInfo.muse_glimmer` carries the geometry summary plus an optional `gpu`
  object (`MuseGlimmerGpuSummary`: `backend`, `adapter`, `api`, `gpu_layers`,
  `cpu_layers`, `slots`, `dense_weight_bytes`, per-slot `kv_bytes_gpu`,
  `kv_bytes_gpu_total` (GPU KV × slots), `kv_bytes_cpu`,
  `kv_bytes_total_per_slot`, `scratch_vram_bytes_per_slot`, `aux_bytes`,
  `configured_capacity`, `vram_budget_mib`, `embedding_on_gpu`,
  `output_head_on_gpu`, `gpu_ops`, `cpu_ops`). `ModelInfo.offload` stays
  `None` for muse-glimmer (the dedicated planner/summary is the single source
  of truth; no generic advisory TierPlan is synthesized) and
  `RunnerBackend::gpu_layers` reports the actual GPU prefix. Serve `/props`
  includes the `muse_glimmer` summary (including `gpu` layout when active);
  `kv_type` is `f16`/`int8` for full GPU, `"f16 on the GPU, f32 on the CPU"` /
  `"int8 on the GPU, f32 on the CPU"` for hybrid, and `f32` on CPU.
  `Engine::kv_cache_bytes_at(capacity, _)` returns the exact
  per-slot KV bytes (GPU prefix KV + CPU tail KV for hybrid, matching the CPU
  formula and allocations; GPU total scales with `slots` in the planner and
  `kv_bytes_gpu_total`).

## Execution design and concurrency

- **Shared resources**: one `MuseGlimmerGpuShared` per loaded model owns the
  wgpu device/queue, compiled pipelines, bind-group layout, GPU weights, aux
  table and dimensions; engine slots share it and own only their per-slot KV
  buffers, activation arena, uniform arena, readback buffer and bind groups.
  Each slot's runner mutex is held for the whole forward/submit/readback. The
  buffers for passes over several tokens are shared: one thread at a time runs a
  pass, for all slots that wait (see [above](#several-conversations-in-one-pass)).
  Bind groups are dropped with their slot runner so private buffers are released.
- **Bounded weight upload**: `queue.write_buffer` staging in wgpu 0.20 is held
  until the next `queue.submit`; the loader flushes an empty
  `queue.submit(None)` every 256 MiB and at build end/error-drop, and writes
  fused matrices tensor-by-tensor into their row ranges. Transient staging is
  therefore bounded to ~256 MiB + one tensor rather than the full ~12.65-15.2
  GiB model.
- **Dispatch encoding**: one compute pass per token (for the GPU-owned layers)
  with all dispatches encoded into a single command encoder and one
  `queue.submit`. Per-dispatch parameters are packed into a dynamic-offset
  uniform arena (`min_uniform_buffer_offset_alignment` bound validated ≤1024
  bytes; 128-byte binding size; one `write_buffer` per token). Invalid
  positions/tokens/overflow are rejected before mutating state; an error during
  a hybrid step resets both tiers so positions cannot skew.
- **Numerics**: f32 activations/residual/softmax/attention accumulation; KV rows are
  half floats by default or packed signed bytes with per-head absmax scales under
  `--kv-type int8` (the CPU tail of a hybrid keeps f32 KV).
  GGML block decoding mirrors `quant.rs` (IQ4_XS/Q5_K/Q6_K/F32). Raw GEMV
  kernels process 8 rows per workgroup (one 32-lane warp per row, 8 values per
  lane per 256-value block), decode IQ4_XS with a workgroup shared lookup table
  for the 16 `iq4nl` values, and fuse Q/K/V and gate/up buffers when storage
  types match. Parallel reduction/summation order differs from CPU; synthetic
  parity tests assert `< 1e-4` max absolute logit difference (measured
  ~5.9e-7 F32, ~2.2e-6 quantized cycling fixture, ~7.2e-7 mixed-type,
  ~1.7e-7 F32 odd-row, ~0.9-1.0e-6 multi-block quantized odd-row; greedy
  tokens identical).
- **Rewind/reset**: GPU metadata tracks `pos` and a high-water mark that never
  regresses on rewind; sliding ring retention refusal matches the CPU rule and
  leaves position unchanged. Hybrid rewind checks both GPU prefix and CPU tail
  before mutating either; `RunnerBackend::rewind` resets on refusal and
  `Engine::generate` falls back to a full prefill from position 0 (`reused =
  0`) when the bounded rings cannot retain the cached prefix. Prompt-cache,
  reset and multi-slot rewind behavior is covered by synthetic GPU tests.

## Tests (synthetic fixtures, RTX 4080 verified)

All synthetic GPU tests skip cleanly with an explicit `skipping ...` line when
no adapter is present (never failing):

- `gpu_f32_tiny_parity_engine_multislot_and_options`: F32 tiny model GPU full
  vs CPU parity (max diff ~5.9e-7, asserted `< 1e-4`; identical argmax/greedy),
  deterministic `prefill_batch`/reset, hybrid splits 1..7 matching CPU
  (`< 1e-4`) with exact GPU+CPU KV formula, Engine hybrid/full/auto/CPU
  integration and `ModelInfo.muse_glimmer` layout assertions (`offload =
  None`), two concurrent slots sharing one GPU context, and budget/layer-count
  negative validation.
- `gpu_f32_tiny_ring_wrap_rewind_full_and_hybrid`: 80-token sliding-ring wrap,
  refused far rewind boundaries, retained rewind bit-exact replay for both
  full GPU and hybrid split, plus Engine prompt-cache far-rewind full-prefill
  fallback vs a fresh engine.
- `gpu_quantized_synthetic_parity_all_kernels`: synthetic quantized model
  using IQ4_XS/Q5_K/Q6_K/F32 matrices across layers (fused and mixed non-fused
  QKV/gate-up paths), GPU-vs-CPU parity (max diff ~2.2e-6, asserted `< 1e-4`),
  determinism and hybrid splits; embedding/head kernel type matrix over all
  four storage types (F32/IQ4_XS/Q5_K/Q6_K) with ~3.6e-7-9.5e-7 logit diff.
- `gpu_f32_odd_rows_and_ffn_tail_parity` and
  `gpu_quantized_multiblock_odd_rows_embed_head_parity`: vocab 65 odd rows and
  FFN 49 odd rows on F32, and hidden 512 multi-block quantized embeddings
  (IQ4_XS/Q5_K/Q6_K) + Q6_K two-block/65-row head; full GPU and hybrid vs CPU
  parity asserted `< 1e-4` (measured ~1.7e-7 F32, ~0.9-1.0e-6 quantized).
- `gpu_planner_matrix_and_head_buffer_limits`: pure planner test (no adapter
  needed) on a 2048-vocab fixture with an artificial 400 KB buffer limit:
  the ~430 KB `output.weight` head fails the 4/4 candidate and the planner
  returns 3/4; a 100 KB limit returns 0; a 150 KB limit on the 64-vocab fixture
  stops the prefix at layer 0 because layer 1's fused Q5_K gate/up (~180 KB)
  exceeds the limit.
- `gpu_synthetic_all_alias_plans_hybrid_and_offload_none`: `--gpu-layers all`
  (`GpuLayers::All`) with a 3 MiB budget on the tiny quantized model plans a
  1/4-layer hybrid and reports `ModelInfo.offload = None`.
- `gpu_synthetic_int8_kv_parity_ring_prompt_resize_and_hybrid`: quantized fixture
  compares f16 and int8 runners over 140 sequential tokens (sliding-ring wrap and
  split-attention decode past 64 positions), prompt batches of 8 (share/merge) and
  140 tokens (attend), sliding-layer checkpoint restore/replay, context growth
  80→160, and an int8 GPU prefix with f32 CPU tail; quantized logit error stays
  within a bounded fraction of the logit scale, decode/prefill logits are finite,
  and state/KV byte formulas are exact.
- `gpu_synthetic_int8_kv_engine_and_planner`: planner accepts int8 and never plans
  fewer layers than f16; full-GPU Engine load reports `kv_type = "int8"` with the
  smaller exact `kv_cache_bytes`; hybrid reports `"int8 on the GPU, f32 on the CPU"`
  with exact GPU int8 + CPU f32 accounting; CPU/fallback int8 loads are rejected.
- `gpu_synthetic_budget_layer_and_type_validation`: zero/too-small budgets,
  layer/split bounds, and rejection of unsupported F16 GPU matrices (clean
  `UnsupportedFeature`).
- Library unit tests `muse_glimmer::gpu::tests::{
  error_scopes_capture_validation_errors_and_clean_ops,
  oom_message_is_card_mismatch_and_retry_halves_prefix }`: the error-scope
  helper captures an invalid copy submission cleanly, and the OOM message /
  retry schedule (`50→25→12→6→3→1`) enforce the card-mismatch contract.
- `props_reports_muse_glimmer_summary_and_gpu_layout` (`loki-serve`): `/props`
  exposes the `muse_glimmer` geometry summary on CPU and the `gpu` layout
  (`hybrid`, layer split, slots, `kv_type = f32`) on the GPU path.
- `real_muse_glimmer_gpu_int8_greedy` (env-gated by `LOKI_MUSE_GLIMMER_MODEL`):
  loads the real artifact with `--kv-type int8` on the GPU, checks the backend/label
  contains `kv int8`, the int8 attention op and exact `kv_bytes_gpu_total = kv_bytes_gpu × slots`,
  then generates the 15-token France prompt greedily and asserts decoded `Paris` with
  EOT stop. On the IQ4_XS artifact at ctx 512 this selected 52/52 GPU layers, int8
  KV 13.4 MiB/slot (vs 26.0 MiB f16), prompt 598 ms (25.1 tok/s), decode 227 ms
  (30.8 tok/s), tokens `[200007, 200022, 140680, 328, 76976, 200023, 65811]`.
- `real_muse_glimmer_gpu_greedy_and_speed` (env-gated by
  `LOKI_MUSE_GLIMMER_MODEL` only; no workstation path is committed; optional
  chat golden via `LOKI_MUSE_GLIMMER_CHAT_GREEDY=1`): compares the real CPU
  baseline and GPU/hybrid raw France greedy tokens, asserts the recorded
  sequence `[200007, 200022, 140680, 328, 76976, 200023, 65811]` (`" Paris"`,
  stop at EOT), warm/cached rerun determinism, decoded text contains `Paris`,
  exact ctx-512 KV accounting, and optionally the 166-token chat golden
  `[328, 19669, 200023, 2991, 1657, 328, 3168, 38]` (finish Length). The
  `muse_glimmer` integration test file now runs 21 tests (17 original + 4 new
  synthetic tests above).

## Measured performance (RTX 4080 16 GB, Vulkan, Windows 11, release)

The current numbers are in the tables above. **On 2026-12-23: 34.8 tok/s decode** (134 tokens, default settings, 52/52
layers on the GPU), against 13.3 tok/s for commit `e4030b1` on the same prompt. The
bandwidth bound is about 49 tok/s; see [`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md).
The rest of this section records older versions with a CPU tail, and what was thought possible then.

Machine/run note: single-session release test runs on the shared workstation
with variable background load; numbers are **single runs**, not controlled
medians, and prompt/decode vary with contention. CPU baseline runs ranged
~1.5-3.7 tok/s decode across the runs below. File: the complete IQ4_XS
artifact (15,218,454,464 bytes), context 512, greedy, one slot.

| Run (single-run labels) | CPU baseline | GPU/hybrid | Output |
|---|---|---|---|
| Default budget 14,336 MiB: **50/52 GPU layers** (12.65 GiB weights, 50.0 MiB KV/slot, ~0.54 MiB scratch/slot); load | load ~0.4-0.6 s (CPU runner; latest 0.38 s) | load **8.8-18.1 s** (latest 12.85 s; upload + pipeline compile, varies with shared-machine load) | exact raw France tokens |
| Raw France 15-token prompt + 8 greedy, first run (**cold** after load, shared GPU) | prompt 6.4-10.0 s (latest 6.65 s = 2.3 tok/s) / decode 2.3-4.7 s (1.5-3.0 tok/s decode in those runs; latest 2.46 s = 2.85 tok/s) | prompt **1.14-3.78 s** (**2.7-13.1 tok/s**), decode **0.568-0.595 s** (**11.8-12.3 tok/s**) | `Paris`, stop |
| Same request **warm** cached rerun | — | total 0.63-1.01 s (prompt 0.081-0.109 s; decode 0.550-0.901 s = **7.8-12.7 tok/s**; one contended 7.8 run) | identical tokens |
| 166-token chat prompt + 8 greedy (optional chat golden) | earlier recorded CPU: 63.94 s first run / 2.89 s cached (3.17 tok/s decode stat) | prompt **9.44-10.22 s** (**16.2-17.6 tok/s**), decode **0.546-0.625 s** (**12.8-14.7 tok/s**) | chat golden tokens, Length |
| `--vram-budget-mib 12288`: **42/52 GPU layers** (10.73 GiB weights, 42 MiB KV/slot) | prompt 5.49-9.97 s, decode 3.0-3.7 tok/s | load 6.0-8.8 s; raw France first run decode **8.3-9.2 tok/s** (prompt 1.4-4.8 s warm-ish/3.6 s cold), chat prompt ~6-10 tok/s (contended runs), decode **9.1-9.4 tok/s** | same exact tokens |

Latest single-run after the audit fixes (release `muse_glimmer` test binary on
the same shared machine, env `LOKI_MUSE_GLIMMER_CHAT_GREEDY=1`, 21/21 tests):
CPU load 0.38 s, raw France prompt 6.65 s (2.3 tok/s) / decode 2.46 s (2.85
tok/s); GPU/hybrid load **12.85 s** (50/52 layers), raw France first cold run
total 1.74 s (prompt 1.14 s = 13.1 tok/s, decode 0.595 s = **11.77 tok/s**),
warm cached rerun 631 ms (prompt 80.7 ms, decode 550.5 ms = **12.72 tok/s**),
166-token chat prompt 10.22 s (16.2 tok/s) / decode 625 ms (**12.79 tok/s**),
with identical CPU/GPU greedy tokens.

Honest reading / roofline:

- The dense 30B checkpoint streams ~15.2 GB of weights/token on CPU. All-RAM
  CPU decode is memory-bandwidth/AVX-512 bound at roughly **3-4 tok/s**
  (the recorded CPU range is ~1.5-3.8 tok/s under shared load).
- A 16 GB RTX 4080 cannot hold all weights + KV + scratch: the full 52-layer
  GPU footprint is ~14.2 GiB of weights (14,496 MiB before KV/scratch, ~14,557
  MiB planned) plus the untied Q6_K head, which exceeds the conservative VRAM
  budget after headroom and leaves no room on a 16 GB card used for display;
  hybrid prefix + RAM/CPU tail is the correct placement. The 14,336 MiB default
  budget fits 50/52 layers (~12.65 GiB weights, ~13 GiB total VRAM including
  KV/scratch), leaving 2 layers + final norm/head on the CPU.
- Theoretical GPU bandwidth floor for 12.65 GiB at ~716 GB/s is ~18 ms/token
  (~55 tok/s), but current measured decode is ~70-80 ms/token on the GPU prefix
  plus the CPU tail and ~1,000 small GEMV dispatches/token; the remaining gap
  is raw block-decoding cost/occupancy, dispatch overhead, and the two CPU-tail
  layers. **300+ tok/s is not physically plausible for this dense 30B model**
  on a 16 GB card (or on this class of bandwidth); realistic target:
  all-RAM ~3-4 tok/s, 12 GiB-budget hybrid ~8-10 tok/s, 14 GiB-budget hybrid
  ~12-17 tok/s in these single runs, full GPU on ≥24 GB cards expected
  modestly higher but unmeasured here.
- When these runs were made, prompts were read token by token (now up to 256 tokens
  together, see [`PERFORMANCE.md`](PERFORMANCE.md) for current numbers): 166-token chat
  prompt ran 9.44-10.22 s (16.2-17.6 tok/s) vs CPU 63.94 s first run, with high variance
  (one contended chat prompt run took 26.8 s). Decode tokens match CPU exactly
  on the real checkpoint (recorded raw France and chat golden).

## Remaining limits / TODOs

- **Smaller budgets**: every layer that does not fit runs on the CPU and costs far more
  than on the GPU; a smaller `--ctx-size` frees KV memory for layers.
- **Deferred features unchanged**: paged KV, slot snapshots/persistent prompt caches,
  HF SafeTensors/PyTorch mapping and raw CLI/engine ATEM output
  parsing (serve-side ATEM output parsing is implemented) remain
  deferred/rejected. The CPU runner and the CPU tail of a hybrid keep f32 KV and
  reject `--kv-type int8`. `loki info`/`tokenize` use the CPU validation probe
  and do not report the GPU layout; use `run`/`serve`/`Engine::load`.
