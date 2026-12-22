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
16 GB RTX 4080 fits a large prefix of the layers and executes the remaining
tail (plus final norm/head) with the CPU runner. The pure CPU path is
bit-identical to the previous release.

## Coverage (what runs where)

| Stage | GPU | CPU | Notes |
|---|---|---|---|
| Token embedding lookup | Yes | - | F32 / IQ4_XS / Q5_K / Q6_K kernels (`muse_embed.wgsl`) |
| Weightless embedding RMSNorm | Yes | - | `muse_rmsnorm.wgsl`, no gain |
| Centered pre-attention / post-attention / FFN / post-FFN RMSNorm | Yes | Tail | Stored `1+w` gains uploaded as f32 aux; eps 1e-5 / post eps 1e-8 |
| Q/K/V projections | Yes | Tail | Raw IQ4_XS/Q5_K/Q6_K/F32 dense GEMV (`muse_gemv.wgsl`); Q/K/V are fused into one buffer/dispatch when they share storage type/stride, otherwise three dispatches |
| Per-head QK RMSNorm (3.87 / 1.0 gains) | Yes | Tail | `muse_qk_norm.wgsl`, one workgroup per head |
| Interleaved RoPE (sliding layers) / NoPE (full layers) | Yes | Tail | `muse_rope.wgsl` only for sliding layers; full NoPE layers skip it |
| KV store (f32 full tables + bounded sliding rings) | Yes | Tail | `muse_kv_store.wgsl`; one f32 KV buffer per GPU layer per slot; row slot is table index or ring `pos % ring_len` |
| GQA attention (full causal / sliding window, no sinks) | Yes | Tail | `muse_attn.wgsl`, 256-lane workgroup per query head, f32 softmax/accumulation, score scratch in activation arena |
| Sigmoid attention gate | Yes | Tail | `muse_elem.wgsl` mode 0 (`attn_out *= sigmoid(gate)`) |
| Attention output projection | Yes | Tail | Dense GEMV |
| Post-attention norm (eps 1e-8) + residual | Yes | Tail | RMSNorm + `muse_elem.wgsl` residual add |
| FFN norm + gate/up + SwiGLU + down + post-FFN norm + residual | Yes | Tail | Gate/up fused when storage types match; `muse_elem.wgsl` mode 1 SwiGLU; otherwise separate dispatches |
| Final RMSNorm + untied output head + logit multiplier/tanh softcap | Yes (full GPU) | Yes (hybrid) | Full GPU: `muse_rmsnorm` + raw Q6_K/F32 head GEMV + `muse_elem` mode 3 (`cap * tanh(logit*scale/cap)`). Hybrid: CPU tail runs final norm/head/softcap unchanged |
| Hybrid hidden-state handoff | readback | - | After GPU layer `split-1`, the residual stream (`hidden` f32, 6,656 values for the real model) is copied to a mapped readback buffer and passed to `MuseGlimmerRunner::forward_from_hidden` |
| Hybrid CPU tail layers `split..n_layer` | - | Yes | Existing CPU kernels (`matvec_view`, centered norms, RoPE, attention, SwiGLU, final norm/head); `MuseGlimmerRunner::new_range` owns only tail-layer KV (`SlotState::new_range`) |
| Sampling, tokenizer, chat rendering, stop ids | - | Yes | Unchanged CPU paths; logits read back once per final token |
| Batched prompt prefill / token GEMM | - | - | **Not implemented**: prompt prefill loops token-by-token over the same GPU/hybrid forward path (sequential); documented as a remaining limit |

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
- **Per-slot KV (`kv_bytes_gpu`)**: exact f32 `K+V` bytes for GPU layers:
  sliding layers `min(capacity, 2048 + 64) * kv_dim * 2 * 4`, full layers
  `capacity * kv_dim * 2 * 4`; **multiplied by `max_slots`** in the VRAM plan.
  Every slot owns its own per-layer KV buffers (multi-slot engine slots share
  the weights/device only).
- **Per-slot scratch**: activation/score arena (including a `n_head *
  score_stride` attention score region and the `n_vocab` logits region in
  full-GPU mode), the uniform parameter arena (reserved at 2 MiB; actual
  allocation is `uniform_slots * aligned_stride` where
  `uniform_slots = 16 + 28 * gpu_layers`), and readback buffers (logits for
  full GPU, hidden state for hybrid).
- **10% headroom** (`VRAM_HEADROOM_PERCENT`): the budget is multiplied by
  `100 / 110` before fitting weights/KV/scratch. The default Muse-Glimmer
  budget is **14,336 MiB** (`DEFAULT_MUSE_VRAM_BUDGET_MIB`, sized for a 16 GB
  card; other GPU backends keep their 12,288 MiB default). On the real IQ4_XS
  artifact at 16 GB RTX 4080, 512 context, one slot this selects **50/52 GPU
  layers** (~12.65 GiB weights, 50 MiB KV/slot, ~0.5 MiB scratch/slot); a
  `--vram-budget-mib 12288` run selects **42/52** (~10.73 GiB weights, 42 MiB
  KV/slot). Both leave the remaining tail layers plus final norm/head to the
  CPU.

`--vram-budget-mib` validates positive/non-overflowing values, rejects a
budget that cannot fit even one GPU layer with a breakdown naming weights, aux,
KV and scratch (and suggests lowering `--ctx-size`, `--max-slots`,
`--gpu-layers`, or raising the budget / using `--device cpu`), and checks every
storage buffer (matrix, KV layer, activation, aux, arena) against
`max_buffer_size` / `max_storage_buffer_binding_size` before allocation.
Allocations run inside wgpu validation/out-of-memory error scopes; VRAM
exhaustion surfaces as a clean `EngineError` naming the layer/context/budget,
never an uncaptured-error panic.

## Options and validation

`Engine::load` / `loki run` / `loki serve`:

- `--device cpu`, or `--gpu-layers 0`: unchanged CPU runner, backend label
  `cpu (muse-glimmer)`; output bytes/CPU behavior are unchanged. GPU-only
  flags (explicit GPU layers, auto planning, `--vram-budget-mib`) are rejected
  on this CPU-only path.
- `--device auto` (CLI default): selects the wgpu runner when an adapter is
  available. CPU fallback happens **only** when adapter probing/creation is
  unavailable (no matching adapter, `LOKI_GPU_ADAPTER` excludes all adapters,
  or the `gpu` feature is not compiled in), with label
  `cpu (muse-glimmer; auto: no GPU adapter available)` (or
  `...auto: GPU unavailable: <error>`). Budget, layer-count, OOM and feature
  errors are returned as errors rather than silently running CPU.
- `--device gpu`: requires the wgpu runner and reports initialization errors.
- `--gpu-layers all` (default) and `--gpu-layers auto`: run the automatic
  planner and execute the largest GPU prefix `1..=n_layer` that fits the VRAM
  budget and per-layer KV buffer limit; if all layers fit, this is **full GPU**
  (`gpu (muse-glimmer, ...)`), otherwise **hybrid**
  (`hybrid (muse-glimmer, ...)`). A 0-layer plan is an error suggesting
  `--device cpu`/`--gpu-layers 0`/a larger budget.
- `--gpu-layers N` (`1..=n_layer`): explicit **prefix hybrid** — GPU runs
  layers `0..N-1`, CPU tail runs `N..n_layer` plus final norm/head. `N =
  n_layer` is full GPU; `N > n_layer` (or `0`, handled as CPU) is rejected
  with a clear error. Labels are `gpu (muse-glimmer, <adapter>, 52/52 layers,
  kv f32, embedding + weights ... GiB in VRAM, KV ... MiB/slot, vram budget ...
  MiB)` or the same with `hybrid` and `N/52 layers`.
- `--vram-budget-mib B`: total VRAM budget in MiB (default 14,336 for
  Muse-Glimmer; positive integer).
- `--gpu-weights` must remain the default (`f16` raw-GGUF marker); `f32`/`q8_0`
  are rejected because the runner executes stored F32/IQ4_XS/Q5_K/Q6_K blocks
  directly. Matrices using other GGML types (e.g. Q8_0 on a synthetic file) are
  rejected with a clear `UnsupportedFeature`.
- Still rejected on both CPU and GPU paths: `--kv-type int8` (the runner keeps
  an f32 KV cache and reports `kv_type = "f32"`), paged KV
  (`--kv-page-dir*`), persistent prompt caches (`--prompt-cache-dir`),
  speculative decoding / draft models / DFlash2, MoE expert-cache/format/
  fast-path flags, slot snapshots (`POST /slots/{id}?action=save|restore`),
  vision `mmproj` extraction, and non-GGUF HF mapping. `loki-cli` removed
  `muse-glimmer` from the explicit `--gpu-layers` CPU-only guard; the guard
  still rejects `minimaxm31_sakura`, `glm5-next` and `deepseek_v41`.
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
  `output_head_on_gpu`, `gpu_ops`, `cpu_ops`). Serve `/props` includes the
  `muse_glimmer` summary (including `gpu` layout when active);
  `kv_type = "f32"`. `Engine::kv_cache_bytes_at(capacity, _)` returns the exact
  per-slot KV bytes (GPU prefix KV + CPU tail KV for hybrid, matching the CPU
  formula and allocations; GPU total scales with `slots` in the planner and
  `kv_bytes_gpu_total`).

## Execution design and concurrency

- **Shared resources**: one `MuseGlimmerGpuShared` per loaded model owns the
  wgpu device/queue, compiled pipelines, bind-group layout, GPU weights, aux
  table and dimensions; engine slots share it and own only their per-slot KV
  buffers, activation arena, uniform arena, readback buffer and bind groups.
  Each slot's runner mutex is held for the whole forward/submit/readback; the
  uniform arena and KV/scratch buffers are per-slot, so concurrent slots do not
  share mutable GPU state. Bind groups are dropped with their slot runner so
  private buffers are released.
- **Dispatch encoding**: one compute pass per token (for the GPU-owned layers)
  with all dispatches encoded into a single command encoder and one
  `queue.submit`. Per-dispatch parameters are packed into a dynamic-offset
  uniform arena (`min_uniform_buffer_offset_alignment` bound validated ≤1024
  bytes; 128-byte binding size; one `write_buffer` per token). Invalid
  positions/tokens/overflow are rejected before mutating state; an error during
  a hybrid step resets both tiers so positions cannot skew.
- **Numerics**: f32 activations/residual/KV/softmax/attention accumulation;
  GGML block decoding mirrors `quant.rs` (IQ4_XS/Q5_K/Q6_K/F32). Raw GEMV
  kernels process 8 rows per workgroup (one 32-lane warp per row, 8 values per
  lane per 256-value block), decode IQ4_XS with a workgroup shared lookup table
  for the 16 `iq4nl` values, and fuse Q/K/V and gate/up buffers when storage
  types match. Parallel reduction/summation order differs from CPU; synthetic
  parity measures ≤ ~2e-6 max absolute logit difference on quantized fixtures
  and ~6e-7 on F32 fixtures (greedy tokens identical).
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
  vs CPU parity (max diff ~6e-7; identical argmax/greedy), deterministic
  `prefill_batch`/reset, hybrid splits 1..7 matching CPU with exact GPU+CPU KV
  formula, Engine hybrid/full/auto/CPU integration and `ModelInfo.muse_glimmer`
  layout assertions, two concurrent slots sharing one GPU context, and
  budget/layer-count negative validation.
- `gpu_f32_tiny_ring_wrap_rewind_full_and_hybrid`: 80-token sliding-ring wrap,
  refused far rewind boundaries, retained rewind bit-exact replay for both
  full GPU and hybrid split, plus Engine prompt-cache far-rewind full-prefill
  fallback vs a fresh engine.
- `gpu_quantized_synthetic_parity_all_kernels`: synthetic quantized model
  using IQ4_XS/Q5_K/Q6_K/F32 matrices across layers (fused and mixed non-fused
  QKV/gate-up paths), GPU-vs-CPU parity (max diff ~2e-6), determinism and
  hybrid splits; embedding/head kernel type matrix over all four storage types
  (F32/IQ4_XS/Q5_K/Q6_K) with ≤~1e-6 logit diff.
- `gpu_synthetic_budget_layer_and_type_validation`: zero/too-small budgets,
  layer/split bounds, and rejection of unsupported Q8_0 GPU matrices (clean
  `UnsupportedFeature`).
- `props_reports_muse_glimmer_summary_and_gpu_layout` (`loki-serve`): `/props`
  exposes the `muse_glimmer` geometry summary on CPU and the `gpu` layout
  (`hybrid`, layer split, slots, `kv_type = f32`) on the GPU path.
- `real_muse_glimmer_gpu_greedy_and_speed` (env-gated by
  `LOKI_MUSE_GLIMMER_MODEL` only; no workstation path is committed; optional
  chat golden via `LOKI_MUSE_GLIMMER_CHAT_GREEDY=1`): compares the real CPU
  baseline and GPU/hybrid raw France greedy tokens, asserts the recorded
  sequence `[200007, 200022, 140680, 328, 76976, 200023, 65811]` (`" Paris"`,
  stop at EOT), warm/cached rerun determinism, decoded text contains `Paris`,
  exact ctx-512 KV accounting, and optionally the 166-token chat golden
  `[328, 19669, 200023, 2991, 1657, 328, 3168, 38]` (finish Length).

## Measured performance (RTX 4080 16 GB, Vulkan, Windows 11, release)

Machine/run note: single-session release test runs on the shared workstation
with variable background load; numbers are **single runs**, not controlled
medians, and prompt/decode vary with contention. CPU baseline runs ranged
~1.5-3.7 tok/s decode across the runs below. File: the complete IQ4_XS
artifact (15,218,454,464 bytes), context 512, greedy, one slot.

| Run (single-run labels) | CPU baseline | GPU/hybrid | Output |
|---|---|---|---|
| Default budget 14,336 MiB: **50/52 GPU layers** (12.65 GiB weights, 50.0 MiB KV/slot, ~0.54 MiB scratch/slot); load | load ~0.4-0.6 s (CPU runner) | load **8.8-18.1 s** (upload + pipeline compile; varies with shared-machine load) | exact raw France tokens |
| Raw France 15-token prompt + 8 greedy, first run (**cold** after load, shared GPU) | prompt 6.4-10.0 s / decode 2.3-4.7 s (1.5-3.0 tok/s decode in those runs) | prompt **2.91-3.78 s** (**4.0-5.1 tok/s**), decode **0.568-0.593 s** (**11.8-12.3 tok/s**) | `Paris`, stop |
| Same request **warm** cached rerun | — | total 0.66-1.01 s (prompt 0.083-0.109 s; decode 0.575-0.901 s = **7.8-12.2 tok/s**; one contended 7.8 run) | identical tokens |
| 166-token chat prompt + 8 greedy (optional chat golden) | earlier recorded CPU: 63.94 s first run / 2.89 s cached (3.17 tok/s decode stat) | prompt **9.44-9.85 s** (**16.9-17.6 tok/s**), decode **0.546-0.575 s** (**13.9-14.7 tok/s**) | chat golden tokens, Length |
| `--vram-budget-mib 12288`: **42/52 GPU layers** (10.73 GiB weights, 42 MiB KV/slot) | prompt 5.49-9.97 s, decode 3.0-3.7 tok/s | load 6.0-8.8 s; raw France first run decode **8.3-9.2 tok/s** (prompt 1.4-4.8 s warm-ish/3.6 s cold), chat prompt ~6-10 tok/s (contended runs), decode **9.1-9.4 tok/s** | same exact tokens |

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
- Prompt prefill is sequential per token (no batched GEMM yet): 166-token chat
  prompt ran 9.85 s (16.9 tok/s) vs CPU 63.94 s first run, with high variance
  (one contended chat prompt run took 26.8 s). Decode tokens match CPU exactly
  on the real checkpoint (recorded raw France and chat golden).

## Remaining limits / TODOs

- **Batched prefill / token GEMM** is not implemented for Muse-Glimmer; prompt
  processing uses the per-token GEMV path. Adding a batched token-tile
  GEMV/GEMM plus chunked causal/sliding-ring attention is the main prompt-speed
  follow-up.
- **Raw GEMV efficiency**: IQ4_XS/Q5_K/Q6_K block decoding is scalar per
  lane with a shared IQ4NL table; repacking weights to GPU-friendly layouts or
  wider vectorized unpacking and reducing dispatch count (more fusion) could
  close part of the bandwidth gap.
- **Full-GPU path on 16 GB**: code supports all layers + head on GPU, but the
  real 52-layer checkpoint exceeds 16 GB VRAM once KV/scratch/head are included;
  use `--vram-budget-mib`/smaller context or a larger card. Full-GPU output
  head/softcap is tested synthetically; real full-GPU was not fit/measured on
  this 16 GB card.
- **Hybrid CPU tail** costs ~10-15% of total time per layer at 50/52 split;
  raising `--vram-budget-mib` fits more GPU layers (use cautiously with display
  memory) and lowering `--ctx-size` reduces KV.
- **Deferred features unchanged**: vision `mmproj`, DFlash2 drafting,
  speculative verification, paged KV, slot snapshots/persistent prompt caches,
  int8/F16 KV, native ATEM output parsing and HF SafeTensors/PyTorch mapping
  remain deferred/rejected. `loki info`/`tokenize` use the CPU validation probe
  and do not report the GPU layout; use `run`/`serve`/`Engine::load`.
