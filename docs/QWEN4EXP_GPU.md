# Qwen4-35B-A3B (`qwen4exp`) wgpu hybrid GPU backend

Status: **hybrid GPU execution implemented** in `crates/loki-engine/src/qwen4exp/gpu.rs`
with WGSL kernels in `crates/loki-engine/src/shaders/qwen4_gemv.wgsl` and
`qwen4_ops.wgsl`. This is an explicit **hybrid** runner, not a full-GPU claim:
the dominant dense projections, attention / gated-delta-rule recurrence,
hyper-connections, PLE projections and routed-expert GEMVs run on the GPU, while
the 14.08 GB PLE n-gram table stays in host RAM/mmap and is gathered by the CPU
and a small amount of host-orchestrated control remains on the CPU. The existing
CPU runner (`--device cpu`, `crates/loki-engine/src/qwen4exp/runner.rs`) is
unchanged and stays bit-identical to the previous release
([`QWEN4EXP_CPU.md`](QWEN4EXP_CPU.md)).

## Coverage (what runs where)

| Stage | GPU | CPU | Notes |
|---|---|---|---|
| Token embedding row + 4-stream expansion | Yes | - | `embed_row_q8_0` / `embed_row_f32` write all four streams in one dispatch; `token_embd` stays in VRAM |
| Hyper-connection read | Yes | - | grouped RMSNorm, low-rank down GEMV with fused SiLU/scale epilogue, up GEMV with fused sigmoid epilogue, stream mix, 4-row inject GEMV |
| Hyper-connection write | Yes | - | `hc_write` with inline `2*sigmoid(raw/streams)` injection weights |
| GDN layer | Yes | - | concatenated `qkv|beta_alpha` Q8_0/f32 GEMV, depthwise causal conv + SiLU, combined q/k L2 norm+scale, gated delta-rule recurrence with inline gates, gated output norm + tiled reorder, `ssm_out` GEMV |
| QSA sparse attention layer | Yes | - | concatenated `q|k|v` and `indexer q|k` GEMVs, q/k RMSNorm + partial RoPE + sigmoid gate, indexer q norm/RoPE, indexer block pooling (mean + norm + RoPE at block start), indexer block scoring, f32-KV attention with gate, output GEMV |
| Indexer top-k block selection / attended positions | - | Yes | 10 small score readbacks (only when complete blocks exceed the 2048-token indexer budget); dense path over all positions up to the budget needs no score readback |
| Hyper-connection FFN read | Yes | - | same fused kernels as the attention read |
| MoE router logits + softmax/top-k | logits | selection | router GEMV on GPU; 256 f32 logits read back per layer; CPU applies the existing `moe_route` (softmax, top-8, renormalize) |
| Shared expert | Yes | - | concatenated gate+up GEMV with fused `SiLU(gate)*up`, down GEMV, score dot GEMV, combine |
| Routed experts (top-8, 256/layer) | Yes | - | raw Q4_K / Q5_K / Q6_K / Q8_0 (or F32 in synthetic fixtures) rank-batched `gate_up` + `down` GEMV dispatches over the active-expert buffer, weighted combine with the shared expert |
| Expert cache lookup / upload | - | Yes | LRU slot choice and host-slice extraction from the mmap; misses copy host slices into the active buffer and mirror GPU-side into the cache slot; hits are GPU copies from the cache slot into the active buffer |
| PLE n-gram hashing + table gather | - | Yes | `row_ids` + `lookup_rows` over the 14.08 GB Q5_0/Q8_0 table in host RAM/mmap; 8 KiB embedding uploaded to GPU |
| PLE projections/gate/conv/injection | Yes | - | concatenated key+value GEMV, stream gate (signed-sqrt + sigmoid), gated RMSNorm, dilated convolution with 9-step history + SiLU, stack injection |
| Sampler / final logits | - | Yes | output head GEMV on GPU; `n_vocab` logits copied back once per decode token (skipped for non-final prefill tokens) |

There is no silent fallback of a "GPU" op to the CPU: the table above is the full
split, and `ModelInfo.qwen4exp.gpu` reports the layout and both operation lists.

## GPU/hybrid memory layout

Reported by `loki info` / `ModelInfo.qwen4exp.gpu` (`Qwen4ExpGpuLayout` in
`qwen4exp/config.rs`) and summarized in the backend label
`gpu (qwen4exp hybrid: <adapter> <api>; dense X GiB + expert cache N slots/Y GiB
in VRAM, PLE table/routing on CPU)`:

| Tier | Contents | Measured on the reference checkpoint |
|---|---|---|
| VRAM - dense | token_embd (Q8_0), output head (Q8_0), hyper-connection down/up/inject, GDN qkv/beta/out, QSA q/k/v/out + indexer q/k (BF16 converted to F32), PLE key/value, shared expert, router weights, concatenated projections | **2.89 GiB** (`dense_vram_bytes = 3,105,206,784`) |
| VRAM - routed expert cache | LRU slots holding complete gate+up+down expert slices per layer (largest layer slot 2,301,952 B); chunks are 256 MiB targets with an exact-size final chunk, so allocation is always exactly `slots * slot_bytes` (no whole-chunk over-allocation) | default **8.00 GiB exact** (`8,588,582,912` B), **3,731 slots**; configurable with `--moe-expert-cache-mib` / `--vram-budget-mib`, validated against the 12,288 MiB default budget and adapter buffer limits |
| VRAM - active experts | per-slot-tile staging buffer for the current layer's top-8 (single buffer so rank-batched kernels read one binding) | 18.4 MB (`top_k * slot_bytes`) |
| VRAM - per-slot state | f32 GDN conv+delta state (2.09 MiB/layer x 30), f32 sparse KV cache + pooled indexer rows + tails, PLE conv history | 83.73 MiB at capacity 512 (63.09 MiB fixed + ~20.63 MiB sparse KV/indexer), same accounting as CPU (`state_bytes`) and reported as `state_vram_bytes_per_slot` |
| VRAM - scratch/uniform/readback | activation+logits arena, per-runner readbacks (router/scores/logits), 32 MiB dynamic-uniform arena, bind-group cache | activation/logits arena reported as `scratch_vram_bytes_per_slot`; per-runner bind groups are purged when a runner is dropped |
| Host RAM / mmap | routed expert weights (all 256 experts x 40 layers) | **19.08 GiB** checkpoint bytes, streamed on cache misses |
| Host RAM / mmap | PLE n-gram table | **14.08 GB** (Q5_0 in this GGUF; Q8_0 from legacy v3 containers) |
| Host | router/indexer control, cache LRU, sampling, logits readback | negligible |

The routed-expert working set per token is the top-8 of 256 experts over 40
layers: roughly 320 expert slices (~600 MB) per token. With the default cache
(36% of all 10,240 experts) randomly distributed routing hits about a third of
them; misses are limited by host-to-VRAM transfer and dominate the difference
between the warm-cache and cold/miss rows below. Large `--moe-expert-cache-mib`
values (up to 131,072 MiB accepted by validation, bounded by the budget and
adapter buffer limits) raise the hit rate; the reported slot count and byte
total are exact (`slots * expert_slot_bytes`).

**Budget accounting and failure behavior.** `--vram-budget-mib` bounds the
whole GPU footprint: dense weights + aux/perm tables + 32 MiB uniform arena +
`slots x (state_bytes(capacity) + scratch/logits arena + active expert buffer +
readback buffers)` + exact expert-cache bytes. With no `--vram-budget-mib`, the
same accounting uses a default **12,288 MiB** budget (`DEFAULT_QWEN4_VRAM_BUDGET_MIB`);
the default 8,192 MiB expert-cache cap fits that budget on the reference model
(8,190.7 MiB exact cache). If a configuration does not fit, loading fails with
a clear `UnsupportedFeature` error naming every component before allocating
buffers. Buffer/storage-binding limits (`max_buffer_size`,
`max_storage_buffer_binding_size`) and u32 word-offset ranges are validated for
dense tensors, expert slots/chunks, scratch, KV/indexer, GDN and PLE state;
allocations run inside wgpu validation + out-of-memory error scopes, so VRAM
exhaustion on a smaller card or an oversized cache surfaces as a clean
`EngineError` (suggesting lower `--moe-expert-cache-mib`/`--vram-budget-mib` or
`--device cpu`), never a wgpu uncaptured-error panic. Minimum VRAM for the
default cache is roughly 11.5 GiB on the reference checkpoint; smaller cards
should pass a smaller budget/cache. Context capacity is also validated: at
`--ctx-size 131072` the two f32 KV buffers alone are ~2.7 GB each (over the
2 GiB storage-binding limit measured on this adapter), so that request is
rejected early with a clear error; use a capacity whose per-buffer KV/indexer
state fits the adapter limits (the default min(context, 8192) fits easily).
`Qwen4ExpGpuLayout` reports `configured_capacity`, `state_vram_bytes_per_slot`,
`scratch_vram_bytes_per_slot` and `active_expert_bytes`.

## Options and validation

`Engine::load` / `loki run` / `loki serve`:

- `--device cpu`: unchanged CPU runner (`backend = "cpu (qwen4exp)"`, byte-identical
  outputs to the previous release).
- `--device gpu`: requires the wgpu hybrid runner; errors clearly when the `gpu`
  feature is absent or no adapter matches `LOKI_GPU_ADAPTER`.
- `--device auto` (CLI default): selects the wgpu hybrid runner when an adapter is
  available and falls back to the CPU runner otherwise (label
  `cpu (qwen4exp; auto: GPU unavailable: ...)`).
- `--gpu-layers all` (default) and `--gpu-layers auto`: execute the full 40-layer
  text stack on the wgpu hybrid runner. `--gpu-layers 0`: CPU runner.
  `--gpu-layers N` with `N >= n_layer` (for example 40 or more) is treated as all
  layers; `1 <= N < n_layer` is **rejected** with an explicit message because
  partial per-layer CPU/GPU offload is not implemented for this architecture.
- `--moe-expert-cache-mib M`: VRAM routed-expert cache budget (`M > 0`; `0` is
  rejected for the GPU runner because routed experts are executed on the GPU;
  maximum 131,072 MiB). Default 8,192 MiB. The number of slots is
  `cache_bytes / max_layer_expert_slot_bytes`, the allocation is exact
  `slots * slot_bytes` (last chunk sized to the remaining slots), and there
  must be at least `top_k` (8) slots.
- `--vram-budget-mib B`: total VRAM budget for dense weights, aux/arena,
  per-slot state + scratch/logits + active-expert + readback buffers, and the
  expert cache (default 12,288 MiB when omitted). The loader fails fast when
  the budget is smaller than the fixed/per-slot footprint plus the minimum
  8-slot cache, or when an explicit `--moe-expert-cache-mib` exceeds the
  leftover VRAM.
- Dense and routed-expert tensors must have 4-byte word-aligned row strides
  (Q8_0/F32/Q4_K/Q5_K/Q6_K layouts are validated explicitly; e.g. Q8_0 cols=96
  or Q6_K cols=256 are rejected instead of silently truncating row strides).
- `loki info` / `loki tokenize` do their header/weight validation on the CPU
  runner and clear GPU-only budget/cache/format flags first (so
  `loki --vram-budget-mib N info model` works), and their `ModelInfo` reports
  the CPU validation path (`qwen4exp.gpu` absent). The wgpu hybrid layout is
  reported by `loki run`/`serve` (`/props`) through `ModelInfo.qwen4exp.gpu`.
- Still rejected on both paths: `--kv-type int8` (the runner uses an f32 KV cache
  and reports `kv_type = "f32"`), paged KV (`--kv-page-dir*`), persistent prompt
  cache (`--prompt-cache-dir`), speculative decoding / draft models / MTP
  drafting, `--moe-expert-format` / `--moe-fast-path` flags, non-default
  `--gpu-weights` (raw Q8_0/Q4_K/Q5_K/Q6_K/F32 weights are executed directly),
  snapshots. Nextn block 40 is still validated and skipped; vision is deferred.
- `loki-cli` no longer lists `qwen4exp` in the CPU-only explicit `--gpu-layers`
  guard; after merging the `mimo2` GPU work the guard rejects only
  `minimaxm31_sakura`, `glm5-next`, `muse-glimmer` and `deepseek_v41`, and accepts
  explicit `--gpu-layers` for both `qwen4exp` and `mimo2`.

## Execution design

- **Shared resources**: one `Qwen4ExpGpuShared` per loaded model holds the device,
  pipelines, dense weight buffers, 1-D aux tables (norms, decode taps, biases,
  RoPE frequencies), permutation table, uniform arena, bind-group cache and the
  routed-expert cache; all slots share it and keep only their own scratch, state
  and active-expert buffers.
- **Low-overhead dispatch**: all kernels share one bind-group layout (uniform at
  binding 0 with a dynamic offset, eight storage buffers). Per-dispatch uniform
  parameters are packed into 256-byte stride slots inside a per-batch 64 KiB
  region of a 32 MiB uniform arena and uploaded with one `write_buffer` per
  batch; bind groups are cached by runner id + eight storage-buffer identities
  (per-runner buffer addresses are stable after construction). A batch encodes
  all its dispatches into one compute pass. Buffers that exceed the batch
  dispatch budget return an `EngineError` from `submit` instead of panicking;
  the uniform cursor mutex is never held across `device.poll`. The bind-group
  cache purges all entries for a runner in its `Drop`, so dropped slots release
  their private VRAM even while other slots share the model. Generic `gemv_*`
  kernels cover only Q8_0/F32 dense weights; K-quant decoders exist only in the
  rank-batched routed/shared expert kernels (no dead K-quant GEMV pipelines).
- **Weight concatenation**: related projections with identical input width and
  storage type are concatenated at load into one GPU buffer so one GEMV dispatch
  produces contiguous outputs: `attn_qkv_gate | ssm_beta_alpha` (GDN),
  `attn_q | attn_k | attn_v` and `indexer.q_proj | indexer.k_proj` (QSA),
  `ffn_gate_shexp | ffn_up_shexp`, and `ple_key | ple_value`. BF16 dense tensors
  (indexer projections) are converted to f32 on upload.
- **Fused kernels**: GEMV epilogues apply `silu(x*factor)` (HC down) and `sigmoid`
  (HC up); the GDN recurrence computes its decay/beta gates inline from the
  `beta_alpha` rows instead of a separate gates pass; the combined q/k L2 norm
  handles both head groups in one dispatch; expert `gate_up` kernels fuse
  `SiLU(gate)*up` and batch all top-k ranks with `grid.y = rank`; a single
  `experts_down` dispatch writes per-rank down outputs and one `moe_combine`
  kernel adds the weighted routed sum to the gated shared-expert output.
- **Expert cache**: per-expert key `(layer, expert)`; slot stride is the largest
  layer's gate+up+down bytes; slots are packed into 256 MiB storage buffers; LRU
  by monotonic stamp. Hits copy the slot into the active buffer on the GPU; misses
  write the mmap slice into the active buffer (host-to-VRAM) and mirror it into
  the cache slot with a GPU copy. The active buffer is bound as a single weight
  buffer for the rank-batched expert kernels.
- **Numerics**: f32 activations and f32 accumulation on the GPU; Q8_0/K-quant
  weights are decoded inline with the same GGML block layouts as the CPU kernels
  (`moe_raw_*.wgsl` / `quant.rs`). Parallel reduction order differs from CPU
  float summation, so synthetic parity tests use tolerances (first-token max abs
  logit diff ~4e-8 on the tiny fixture); greedy real-checkpoint runs matched CPU
  token-for-token on France and the 16-token Eiffel prompt (including the
  near-tie token 16 " designed"). GPU runs are bit-deterministic across fresh
  runners.
- **Rewind/reset/error rollback**: mirrors the CPU runner semantics (reset
  zeroes GDN state, indexer tails and PLE conv history on the GPU; rewind
  replays the retained token prefix on the GPU; invalid positions error; replay
  failures leave the runner reset). If any error occurs after `forward_inner`
  has started mutating GPU state (for example a readback failure or a missing
  expert slice), `forward_token`/`prefill_batch` reset the slot so a retry
  starts from position 0 instead of double-applying recurrence/convolution.

## Tests

- `qwen4exp_synthetic_gpu_runner_matches_cpu`: builds the tiny synthetic
  all-F32 two-layer GGUF (one GDN + one QSA/PLE layer), compares first-token and
  6-step greedy logits/argmax against the CPU runner, checks determinism,
  reset/prefill/rewind parity, capacity overflow and expert-cache budget errors.
- `qwen4exp_synthetic_quantized_gpu_parity_and_cache_eviction`: builds a
  block-aligned synthetic checkpoint with **Q8_0 dense weights**, **BF16**
  indexer/PLE-conv tensors, a **Q5_0** PLE table, and routed experts exercising
  **Q4_K/Q6_K** (layer 0) and **Q5_K/Q8_0** (layer 1), with a 2 MiB expert cache
  (6 slots < 8 keys). Asserts CPU-vs-GPU logits parity across 8 varied tokens
  (max abs diff ~0 in debug), hits+misses accounting, uploads (miss path),
  evictions/reloads (unit-tested LRU), exact cache allocation, and that dropping
  the runner purges its cached bind groups.
- `qwen4exp_synthetic_gpu_budget_capacity_and_bounds`: rejects budgets below
  fixed+arena+state+scratch, explicit caches over the leftover VRAM, and
  capacities over adapter buffer limits; verifies a tight valid budget reports
  exact cache bytes/slots and the new per-slot layout fields.
- `qwen4exp_synthetic_gpu_runner_error_rolls_back_slot`: injects a readback
  failure mid-forward and verifies the slot resets to position 0 and retrying
  reproduces the first token exactly.
- Unit tests in `qwen4exp/gpu.rs`: exact last-chunk sizing (3731 slots ->
  last chunk 19 slots; exact bytes), unaligned expert row rejection (Q8_0
  cols=96, Q6_K cols=256, Q4_K cols=64), capacity/limit validation, and
  deterministic LRU eviction/reload with hit/miss stats.
- `qwen4exp_rejects_gpu_and_deferred_options` (env-gated real checkpoint): CPU
  deferred rejections, `Device::Auto` resolving to GPU hybrid with layout/backend
  assertions when an adapter exists (CPU fallback label otherwise), reported
  `kv_type = "f32"` and `kv_cache_bytes_at == info.kv_cache_bytes`, explicit GPU
  partial-offload / zero-budget / over-max rejections, and `--device gpu
  --gpu-layers 0` selecting the CPU runner.
- `qwen4exp_gpu_real_smoke_and_speed` (`LOKI_QWEN4EXP_MODEL` + adapter): loads
  with `--device gpu`, reports the layout, runs greedy France cold then warm and
  Eiffel 16 tokens, asserts `Paris` / the 15-token Eiffel prefix and prints
  measured prefill/decode timings for GPU vs CPU (see below).

`loki-engine` still compiles with the default features; the GPU module is gated
behind `#[cfg(feature = "gpu")]`.

## Measured performance

Machine: Windows 11, Ryzen 9 7950X, 96 GiB DDR5, **NVIDIA GeForce RTX 4080
16 GB (Vulkan)**, release build (`cargo test --release -p loki-engine --test
qwen4exp qwen4exp_gpu_real_smoke_and_speed`), one slot, context capacity 512,
greedy, `prompt_cache` disabled. Checkpoint:
`Qwen4-35B-A3B-v2-AD-Q4_K_M.gguf` (38.58 GB, 40 text layers, 256 experts top-8,
PLE Q5_0 table). GPU load + VRAM upload: **3.0–4.7 s** (dense 2.89 GiB +
8.00 GiB cache / 3731 slots). Single warm-OS-cache runs with no other GPU job
running; two isolated clean runs are summarized (a second process sharing the
RTX 4080 intermittently on this workstation produced much slower, noisy numbers,
so these are one-to-two-run observations, not a controlled multi-run benchmark).

| Workload | GPU hybrid | CPU | GPU/CPU |
|---|---|---|---|
| France prompt (35 tok) cold expert cache: prefill | 3,724–4,321 ms (8.1–9.4 tok/s) | ~4.6 s (7.7 tok/s, CPU doc) | ~1.1x |
| France prompt warm (same prompt re-prefill): prefill | 874–1,083 ms (32–40 tok/s) | ~4.6 s | ~4.4x |
| France decode token (warm cache) | 29–41 ms (**24–36 tok/s**) | ~106 ms (9.4 tok/s) | ~2.6–3.4x |
| Eiffel prompt (33 tok) prefill (warm prefix from France run) | 1,710–2,259 ms (14.6–19.3 tok/s) | 2,780–3,883 ms (8.5–11.9 tok/s) | 1.6–1.7x |
| Eiffel 15-token decode | 778–916 ms (**16.4–20.6 tok/s**, stats 17.5–20.6) | 1,601–1,913 ms (7.8–9.4 tok/s, stats 10.0–10.4) | 2.0x |
| Eiffel total (16 tokens + prompt) | 2.49–3.18 s wall | 4.38–5.80 s wall | 1.7–1.8x |

Outputs: France greedy `[57590]` -> `"Paris"` with stop on 248,046; Eiffel 16
tokens identical GPU vs CPU: `[760, 242476, 300, 21262, 12965, 383, 279, 53723,
401, 20403, 303, 11751, 11, 9338, 11, 5995]` -> `"The Eiffel Tower stands on the
Champ de Mars in Paris, France, designed"`. Real CLI smoke
(`loki run --device gpu --no-thinking --greedy --max-tokens 8 --raw`, 44-token
chat prompt) loaded in 4.5 s and printed `Paris` with finish `stop`; the cold
prompt time includes reading/uploading expert slices from the checkpoint and is
much slower than the warm cache rows.

Honest reading of these numbers: on cache-hit tokens the workload is now
GPU-compute/dispatch bound (~23–27 ms/token on the 40-layer stack, of which
~6–8 ms is host encode/submit and ~16 ms is GPU work including 41 router
readbacks); cold-cache or miss-heavy rows add host-to-VRAM expert transfer and
are limited by PCIe/upload throughput. Warm France decode reached **24–36
tok/s** and the 15-token Eiffel decode averaged **~16–21 tok/s**, versus
~8–10 tok/s CPU. That is a real ~2–3x speedup and a large step toward the
40–100 tok/s full-stack roofline, but the full target is **not yet reached**;
the remaining gap and concrete next steps are listed below. Reported figures
are a small number of single-run measurements; expect variation with GPU clocks
and with other processes sharing the GPU (a sibling test process using the same
RTX 4080 reduced observed Eiffel GPU decode to ~6.4 tok/s in one contended run).

## Remaining TODOs / limits

- **Host readbacks per layer**: the router top-k logits are read back every
  layer (41 readbacks/token) and indexer block scores on long contexts, which
  costs ~16 ms/token in GPU drain + sync. Moving top-k routing to a GPU kernel
  and removing per-layer readback (for example a GPU-side indirect expert
  schedule or a two-phase GPU schedule) is the largest remaining win.
- **Kernel fusion / dispatch count**: the hit-token path still issues ~1,000
  compute dispatches/token. Further fusion (single hyper-connection read/write
  kernels, fused attention norm+RoPE+store, batched shared+routed expert
  scheduling) and a faster Q8_0/K-quant GEMV layout (vectorized/repacked weight
  blocks instead of per-byte extraction) would reduce both host encode (~6 ms)
  and GPU time (~16 ms).
- **Small precision drift**: the WGSL `softplus` uses a Taylor series for
  `u = exp(x) < 1e-3` and `log(1+u)` otherwise (WGSL has no `log1p`), matching
  CPU `exp(x).ln_1p()` closely but not bit-for-bit; remaining unused legacy op
  kernels were removed from the WGSL/pipeline tables.
- **Expert upload path**: misses use `queue.write_buffer` per slice; using the
  existing mapped upload ring (`moe_upload.rs`) or larger staging chunks could
  raise PCIe throughput, and a larger default cache or frequency-aware (LFU)
  replacement could raise the hit rate (currently capacity/total with LRU on
  near-uniform routing). Larger cache budgets require more VRAM; the default
  8.00 GiB leaves headroom on 16 GB cards.
- **Batched prefill**: prompt tokens are processed sequentially (same as the CPU
  runner); batched prefill is not implemented, so prompt time is `n_tokens`
  decode-like steps (minus the skipped output head for non-final tokens).
- **Partial layer offload**: `--gpu-layers N` with `1 <= N < 40` is rejected;
  only full-stack hybrid or CPU is supported.
- **Deferred features unchanged**: MTP/nextn block 40 execution/drafting,
  speculative decoding, paged KV, slot snapshots/persistent prompt caches, int8
  KV, vision, and MTP-generated drafts are not implemented for this
  architecture.
