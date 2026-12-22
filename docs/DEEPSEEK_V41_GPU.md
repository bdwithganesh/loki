# DeepSeek-V4.1-Flash (`deepseek_v41`) wgpu/hybrid GPU backend

Status: **GPU/hybrid forward implemented** in `crates/loki-engine/src/deepseek_v41/gpu.rs`
with WGSL kernels in `crates/loki-engine/src/shaders/deepseek_v41.wgsl` and the existing
raw GGML expert kernels (`moe_raw_iq1_m.wgsl`, `moe_raw_iq2_xxs.wgsl`,
`moe_raw_iq2_xs.wgsl`, extended with the optional per-layer SwiGLU clamp). The full
40-layer text stack executes as WGSL compute kernels on a wgpu device (Vulkan on
Windows): dense raw-quant/F32 GEMVs, mHC mixing/Sinkhorn/post, RMSNorm, plain and
YaRN RoPE, FP8/FP4 quant-dequant emulation, compressors, indexer scoring, sparse
attention with sinks, routed and shared MoE, Engram projection/gate and the output
head. The existing CPU runner (`--device cpu`, `--gpu-layers 0`,
`crates/loki-engine/src/deepseek_v41/runner.rs`) is unchanged and remains
bit-compatible with the previous release ([`DEEPSEEK_V41_CPU.md`](DEEPSEEK_V41_CPU.md)).

This is an explicit **hybrid** runner, not a full-GPU claim: routed expert weights
stay in the host mmap / host-RAM LRU cache and are staged per layer into a VRAM
active buffer, the Engram table is gathered on the host from the companion mmap +
hot-row cache, router top-k selection and indexer candidate/top-k selection run on
the host from compact GPU readbacks, and the token embedding row is dequantized on
the CPU (one 5120-value row per token).

## Coverage (what runs where)

The table is also reported verbatim in `ModelInfo.deepseek_v41_gpu.gpu_ops` /
`cpu_ops`; there is no silent fallback of a "GPU" op to the CPU.

| Stage | GPU | CPU | Notes |
|---|---|---|---|
| Token embedding | - | Yes | One Q5_K row dequantized from the main mmap (5120 values/token), uploaded once and expanded into the four streams by `embed_expand`. |
| Dense raw/F32 GEMVs | Yes | - | `gemv_f32`, `gemv_q8_0`, `gemv_q5k` over the dense weights uploaded once at load (`f32`, `Q8_0`, `Q5_K`; grouped output LoRA uses row offsets). Covers mHC `hc_*_fn`, q/kv LoRA (`q_a`, `kv`, `q_b`), output grouped LoRA (`output_a`/`output_b`), compressors, indexer query/key/projection, router logits, shared expert, Engram projection and output head. |
| mHC block | Yes | - | `hc_mixes` (RMS scale, pre/post/comb, row softmax + eps, 20 Sinkhorn row/column iterations, eps 1e-6), fused `hc_pre_norm`, `hc_post`. |
| RMSNorm / RoPE / quant-dequant | Yes | - | `rms_norm`, adjacent-pair `rope` (plain base-10000 table on window-only layers, base-160000 YaRN blend table on compressed layers; per-layer `inv_freq` in the aux buffer), exact `qd_fp8_32` E4M3, `qd_fp4_32_e8m0` E2M1 and `qd_fp4_16_e4m3` emulation matching `ops.rs`. |
| Compressed KV cache | Yes | - | Compressor matvecs; ratio-2 per-token partial kv/score state in VRAM; `compressor_pool_norm` softmax pooling + RMSNorm; latent RoPE + FP4(16,E4M3) append into the source layer's VRAM cache. |
| Indexer | Yes (scoring) | selection | Query RoPE + FP4(32,E8M0), projection weights scaling, per-position scores (`indexer_scores`: 32 heads x 128 dims, relu dot x weight) in VRAM; index-key owner builds RMSNorm + RoPE + FP4(32,E8M0) keys in VRAM. Candidate-block mask and top-k 512 selection run on the CPU from a compact `n_idx` f32 score readback (one per index-source layer), then the row-ref list is uploaded. Candidate mask state is kept across tokens exactly like the CPU runner. |
| Sparse attention | Yes | - | `sparse_attn` (one workgroup per head): gather window-ring rows + selected compressed rows, dot/sqrt(512), in-kernel softmax with the per-head sink logit (zero value) included in the denominator, weighted value accumulation, all-zero output for empty/non-finite/sink-dominated cases. Up to 1024 row refs and head_dim <= 1024. |
| Attention epilogue / output | Yes | - | Inverse RoPE, grouped FP8(32) quant-dequant, grouped `output_a` GEMVs, `output_b` GEMV, `hc_post`, FFN `hc_mixes`/`hc_pre_norm`. |
| MoE router logits | Yes | selection | Router f32 GEMV in VRAM; only the `n_expert` (384) logits are read back (one compact readback per layer). `sqrt(softplus)` transform, top-6 selection by `score + bias` with lowest-index ties and unbiased renormalized x1.5 weights are computed on the CPU with the exact `ops.rs` helpers. |
| Routed experts | Yes | staging | Raw `IQ1_M` / `IQ2_XXS` / `IQ2_XS` WGSL `gate_up_dev` + `down_dev` kernels (and F32 kernels for synthetic fixtures) with the per-layer SwiGLU clamps (`up in [-10,10]`, `gate <= 10`, `silu(gate)*up`) and GPU weighted combine (`combine_moe`). Weights live in the host mmap / host-RAM LRU cache; per layer the 6 selected experts are packed into padded slots and uploaded to a per-runner VRAM active buffer (host cache hits are uploaded directly from the cache slot; misses use positioned file reads into the staging slots, with row re-padding only for unaligned IQ2 down rows). |
| Shared expert | Yes | - | Q5_K/Q8_0 gate/up GEMVs, SiLU-clamp-mul, down GEMV. |
| Engram | Yes (projection/gate) | hash + table gather | 24 hash row ids per layer (1 and 14) are computed on the CPU with `ops::engram_hash_rows` (signed i64 XOR, `rem_euclid` floor-mod, compressed token history on CPU), the host `EngramTable` gathers/dequantizes the 24 IQ4_NL rows from the companion mmap or its hot-row raw cache, and the GPU runs the Q5_K `engram_kv` projection + `engram_gate` (stream RMS scaling, signed-sqrt sigmoid gate, value injection). |
| Output head | Yes | - | `hc_pre_norm` with the final FFN pre-mix + `output_norm`, then the Q5_K `output.weight` GEMV; `n_vocab` logits are copied back once per token that needs logits (non-final prefill tokens skip the head, as on CPU). |
| Sampler / tokenizer / chat | - | Yes | Unchanged. |

## Memory tiering

The layout is computed from the checkpoint at load and reported in
`ModelInfo.deepseek_v41_gpu` (`DeepSeekV41GpuSummary`) and the backend label.

| Tier | Contents | Reference checkpoint |
|---|---|---|
| VRAM - dense | All dense 2D weights needed by the text path (`f32` norms/mHC/router/compressor/indexer vectors and matrices, raw `Q8_0`/`Q5_K` projections, shared expert, Engram projection, output head); `token_embd.weight` is read on the host per token instead of being uploaded | **6.16 GiB** (exact byte count reported; 6.8 GB on disk including token embeddings) |
| VRAM - uniform arena | 32 MiB dynamic uniform arena (256-byte slots, 256 dispatches per submit budget) | 32 MiB |
| VRAM - per-slot state | f32 window rings (`40 x 128 x 512`), compressed KV caches (capacity/ratio+1 rows), index-key caches, compressor partial groups; ids + expert intermediate + readback buffers | exact formula in `state_bytes_at(capacity)`; reported as `state_vram_bytes_per_slot`, scales with capacity |
| VRAM - scratch | Reusable activation scratch arena (stack, xin, q/kv/attention/output, MoE/shared/Engram scratch, logits) | reported as `scratch_vram_bytes_per_slot` |
| VRAM - active expert slots | `top_k` (6) complete packed expert slots (`gate_up` + `down`) for the current layer, slot size 10,240,000 bytes (exact uniform max across layers) | 61,440,000 bytes (**~58.6 MiB**); reported as `active_expert_bytes` |
| Host RAM / mmap | Routed expert weights (all 384 experts x 40 layers); explicit host-RAM LRU heap cache of packed expert slots with a unified RAM-aware automatic default: **min(57,344 MiB, physical RAM / 8)**, capped at **1 GiB** in the low-memory profile / on <= 12 GiB systems, never below one packed slot, conservative **1 GiB** fallback when physical RAM cannot be queried (on the 96 GiB reference workstation this resolves to **12,288 MiB / ~1,200 slots**); `0` disables the heap tier and uses mmap demand paging | 141 GiB container expert bytes; explicit override configurable `0..=1,048,576` MiB (opt-in above the safe RAM fraction) |
| Host RAM / mmap | Engram table companion (110.6 GB mmap; IQ4_NL rows) | 110.6 GB; hot-row raw cache RAM-aware default min(2048 MiB, RAM/16) = 256 MiB low-memory / 2048 MiB on 96 GiB (`--engram-cache-mib`, eager seeding capped at 131,072 rows as on CPU) |

- **VRAM budget (preflight before allocation):** `--vram-budget-mib` (default
  **12,288 MiB**) must cover all dense weights + aux table + raw expert lookup
  tables + dummy buffer + 32 MiB uniform arena + `slots x (state + scratch + ids +
  expert intermediate + readback + active experts)`. Every size is computed from
  GGUF metadata and `DeepSeekV41GpuConfig` before the adapter/device is requested
  or any GPU buffer is allocated; an undersized budget fails immediately with a
  clear `UnsupportedFeature` error naming every component. Buffer sizes are
  checked against the adapter's `max_buffer_size` /
  `max_storage_buffer_binding_size` before allocation. Both shared-model
  allocation/upload and per-runner allocation are wrapped in an RAII wgpu
  Validation + OutOfMemory error-scope guard, so errors (including early `?`
  returns) are reported as `EngineError`s and never leak scopes or panic on the
  shared test device. The leftover `vram_headroom_bytes` is reported in the
  summary; a VRAM-resident expert LRU is not implemented in this pass (see limits).
- **Read-only shared model:** one `DeepSeekV41GpuShared` per engine holds the
  device/queue, pipelines, uniform arena, dense weights, aux table, raw-expert
  lookup tables and the shared host cache; every engine slot owns its own
  scratch/state/ids/active-expert/readback buffers and bind groups. Bind groups are
  cached per runner id and purged when the runner is dropped. Uniform-arena
  reservation tracks outstanding (submitted or unsubmitted) batch regions; the
  cursor only wraps after all outstanding reservations have been released and a
  device wait has completed, so a stalled host lookup cannot have its reserve
  overwritten by another slot. The host cache mutex is
  held while copying a hit into the GPU staging path so residency metadata is
  serialized across slots; read/write staging is independent per slot.
- **Multi-slot:** `Engine::kv_cache_bytes_at(capacity, _)` returns the exact
  per-slot state bytes `state_bytes_at(capacity)`, recomputing both `StateLayout`
  and `ScratchLayout` for the queried capacity (the capacity-dependent
  `idx_scores` scratch is not reused from the configured capacity), and
  `ModelInfo.kv_cache_bytes` matches it; `layout.slots` reports the engine slot
  count (the summary is per-model; multiply state/scratch bytes by `slots` for the
  total state VRAM).

## Options and validation

- `--device cpu` (or `--device gpu/auto --gpu-layers 0`): unchanged CPU runner
  (`backend = "cpu (deepseek_v41)"`).
- `--device gpu`: requires the wgpu GPU backend and an adapter matching
  `LOKI_GPU_ADAPTER`; initialization/no-adapter errors are explicit.
- `--device auto` (CLI default): selects the wgpu hybrid runner when an adapter is
  available and falls back to the CPU runner with label
  `cpu (deepseek_v41; auto: GPU unavailable)` when no adapter is available.
  Before falling back, the CPU-cloned options (`Device::Cpu`, `Fixed(0)`) are
  validated through the same DeepSeek option validator, so explicit GPU-only flags
  such as `--host-expert-cache-mib`, `--moe-expert-format raw` or
  `--vram-budget-mib` are rejected instead of silently ignored. Budget/format/
  validation errors are returned as errors (no silent CPU fallback). Adapter
  availability uses the same PRIMARY backend enumeration/filter as device creation.
- `--gpu-layers all` (default), `auto`, `0`, or a value `>= 40` select the full
  40-layer GPU hybrid path (or CPU for `0`). Explicit partial offload
  `1..39` is rejected with an explicit message (no CPU layer tail is implemented
  for this architecture). The CLI no longer blocks explicit `--gpu-layers` for
  `deepseek_v41`. Explicit fullstack offload flags (`--offload-mode`,
  `--ram-budget-mib`, `--moe-host-cache-mib`, `--moe-expert-dir`,
  `--prefetch-slots`) are rejected on this dedicated backend, and
  `ModelInfo.offload` stays `None` (the layout source is
  `deepseek_v41_gpu`/the DeepSeek summary, matching the Muse-Glimmer policy)
  so no generic advisory plan misstates the dedicated raw-weight layout.
- `--host-expert-cache-mib M` (shared with MiMo2 GPU; `LOKI_HOST_EXPERT_CACHE_MIB`)
  or `--expert-cache-mib M` (`LOKI_EXPERT_CACHE_MIB`) override the host-RAM expert
  LRU budget. When both are present, `--host-expert-cache-mib` takes precedence;
  on the CPU path `--expert-cache-mib` is still the recorded-only budget
  (RAM-aware default `min(57,344 MiB, RAM/8)`). On the GPU path, omitting both
  uses the unified RAM-aware default `min(57,344 MiB, physical RAM / 8)` (at
  least one packed slot; 1 GiB low-memory cap / 1 GiB fallback when RAM is
  unknown); `0` disables the host heap cache and reads expert slices
  directly from the container on demand. Explicit positive values up to
  1,048,576 MiB are accepted as an opt-in override of the safe fraction and must
  fit at least one packed expert slot. The shared flag is accepted only for MiMo2
  and DeepSeek-V4.1 GPU (per-architecture validation rejects it on CPU or other
  architectures); `--moe-host-cache-mib` remains the separate CPU/standard-MoE
  expert-tier flag.
- `--vram-budget-mib B` (positive; default 12,288 MiB; preflight-checked from
  metadata before device creation, then per-allocation errors are caught by
  wgpu error scopes).
- `--engram-table`, `--no-engram`, `--engram-cache-mib`, `--prefill-chunk`,
  `--expert-io-threads` keep their CPU-path meanings; GPU `prefill_batch` processes
  tokens sequentially in `prefill_chunk`-sized chunks, so chunk sizes are
  bit-identical (no batched GEMM prefill yet). `--expert-io-threads` is recorded
  only.
- Rejected on both paths with `deepseek_v41:` errors: speculative decoding/DSpark
  drafting, persistent prompt caches (`--prompt-cache-dir`), paged KV
  (`--kv-page-dir`/`--kv-pool-mib`/`--kv-page-kib`), non-f16 KV requests (`--kv-type
  int8`; the runner always uses/reports its internal f32 latent cache), and on the
  GPU path `--moe-expert-cache-mib`, `--moe-fast-path off`, packed
  `--moe-expert-format` values (`auto`/`raw` accepted) and non-default
  `--gpu-weights` (container weights are executed directly). `--mimo2-prefill-chunk`
  remains mimo2-only.
- `loki info` / `loki tokenize` keep the CPU header/weight validation probe (so
  `ModelInfo`/JSON there reports the CPU validation path and no
  `deepseek_v41_gpu`); `loki run`/`chat`/`bench`/`serve` report the actual loaded
  GPU/hybrid backend label and `deepseek_v41_gpu` summary (also exposed by
  `/props`). `ModelInfo.kv_type = "f32"`; `summary.expert_execution` begins with
  `wgpu hybrid:` on the GPU path and stays `"mmap demand paging (expert cache
  deferred in v1)"` on the CPU path.

## Execution design

- **Dispatch batching:** all standard kernels share one bind-group layout (dynamic
  uniform at binding 0 + eight storage buffers: weights, scratch, slot state,
  aux table, ids/refs, expert pool, expert intermediate, dummy) and one uniform
  arena. A per-layer `Batch` accumulates uniforms and dispatches into one compute
  pass, with post-copies to the readback buffer encoded after the pass. Raw expert
  kernels use their own fixed bind-group layout and raw GGUF slot layout.
- **Per-layer schedule (one token):** the batch for layer `L` starts with the
  previous layer's expert block (shared expert GEMVs, routed expert kernels,
  combine, FFN `hc_post`), then runs the current layer's attention block
  (Engram injection when applicable, mHC mixes/pre-norm, q/kv projections, window
  KV ring update, compressor/indexer), sparse attention, output projections and
  FFN mixes/norm/router GEMV, ending with the router logit readback. Index-source
  layers split the batch after the indexer score kernel to read the compact score
  vector and compute candidate/top-k/refs on the host. At index time `n_idx` is
  derived deterministically from the position and owner ratio, exactly matching
  the CPU runner; at the candidate source layer the mask is refreshed and later
  index layers mask scores with it exactly as on CPU.
- **State semantics:** all state counts (window ring slots, compressed group
  indices, index-key rows, candidate mask, top-k list, Engram history) mirror the
  CPU state machine on the host; caches are fixed-capacity VRAM buffers addressed
  by the same deterministic row indices. `reset` clears CPU-visible state/counters
  (stale rows are never read); `rewind(pos)` resets and replays the retained token
  prefix through the same forward; a readback/forward error rolls the slot back
  to position 0 so a retry starts clean. Each token starts from the identity mHC
  pre-mix at layer 0.
- **Numerics:** f32 activations/accumulation on the GPU; Q5_K/Q8_0/F32 dense
  decoding and raw IQ expert decoding mirror the GGML block layouts and the CPU
  reference (with the clamped SwiGLU fused into the raw/F32 `gate_up` kernel).
  DeepSeek config validation requires all `swiglu_clamp_exp`/`swiglu_clamp_shexp`
  entries to be finite and strictly positive, so the legacy raw kernels' zero
  "clamp disabled" sentinel is never reached on DeepSeek and CPU/F32-GPU/raw-GPU
  paths agree. FP8/FP4 quant-dequant and mHC Sinkhorn use the same RNE/E4M3/E2M1
  tables and iteration order as `ops.rs`. Parallel GPU reduction order differs from
  the CPU scalar loops, so parity tests assert tightened bounds: measured synthetic
  logit differences are <= 6.1e-5 on the quantized fixture (test bound `< 1e-4`)
  and <= ~1e-7 on the tiny F32 fixture (test bound `< 1e-6`), with argmax identical
  across all tested positions including the real checkpoint; direct Q8_0 and Q5_K
  GEMV parity is also asserted against `matvec_view`.
- **Host cache / container reads:** the host heap cache stores complete packed
  expert slots (the exact VRAM slot byte layout, 4-byte-padded rows for raw
  quant). Hits stream directly from the cache slot into `wgpu::Queue::write_buffer`
  (no intermediate staging copy). Misses are filled in parallel with positioned
  `seek_read`/`read_at` from the main container when the virtual GGUF exposes a
  file-backed backing-0 tensor range (the real two-container path), falling back
  to parallel mmap packing for synthetic/in-memory fixtures; unaligned IQ2 down
  rows are row-repacked. Slot allocation writes the complete payload into spare
  capacity and only then publishes the vector length (no uninitialized-byte
  `set_len`; shared by MiMo2/DeepSeek). The host cache is a pure performance tier:
  tests assert cache-enabled and cache-disabled runs produce bit-identical logits.
- **Indexer dispatch grid:** `indexer_scores` uses a 2D workgroup grid
  (`row = (wg.x + wg.y * 65535) * 8 + warp`), so positions beyond the 65,535
  x-workgroup limit (tested at 524,289 positions / `(65535, 2)` dispatch) never
  trigger wgpu validation errors.
- **No silent fallbacks:** every stage is either implemented in the kernel list
  above or listed in `cpu_ops`; unsupported geometry (e.g. `head_dim > 1024`,
  `window + index_topk > 1024`, `hc > 4`, `index_heads > 32`, `expert_used > 16`,
  quantized tensor widths not word/block aligned, `engram_max_ngram > 4`) is
  rejected at load with a clear message rather than guessed.

## Measured performance

Machine: Windows 11, Ryzen 9 7950X, 96 GiB DDR5, NVIDIA GeForce RTX 4080 16 GB
(Vulkan), release build, one slot, context capacity 64, `--engram-cache-mib 0`
(hot-row seeding disabled), greedy decoding, `prompt_cache` disabled. Checkpoint:
the real two-container DeepSeek-V4.1-Flash-1214 pair (main 148.10 GB + Engram
companion 110.94 GB, 137.93 GiB + 103.32 GiB), passed via
`LOKI_DEEPSEEK_V41_MODEL` / `LOKI_DEEPSEEK_V41_ENGRAM` (never hardcoded).

Outputs (real model, GPU vs CPU): greedy `The capital of France is` produces
tokens `[11111, 16]` -> `" Paris."` on both the CPU runner and the wgpu hybrid
runner (`[11111, 16, 455, 6102]` -> `" Paris. The capital"` for a 4-token run,
now pinned exactly by the env-gated GPU/CPU tests), matching the pinned CPU
golden in `docs/DEEPSEEK_V41_CPU.md`. Load + upload + shader compilation:
**~4.2-7.6 s** across runs (latest merged-release run 7.62 s; dense 6.16 GiB
upload plus pipeline creation, shared-workstation variance).

Measurements from the env-gated release engine test (`real_deepseek_v41_gpu_greedy_and_speed`,
latest merged-release single run, 4 completion tokens = 5 prompt forwards + 3
decode forwards; timing labelled by cache state; `GenerationStats` reports
completion_tokens / decode_ms, which includes the first token sampled from
prefill logits, so per-forward decode time is `decode_ms / 3`; default RAM-aware
host cache resolved to 4,904 slots / 47,890 MiB on the 96 GiB host):

| Workload | Measured wall | Reported stats | Per-forward |
|---|---|---|---|
| Cold host-heap cache, first generation in a fresh process (OS page cache warm from previous runs; 240 expert misses per token) | load 7.62 s; prompt 6.24 s; decode 2.28 s | prompt 5 tok 0.80 tok/s; decode 1.75 tok/s (4 completion tok / 2.28 s) | prefill ~1.25 s/tok; decode ~0.76 s/forward |
| Warm host-heap cache, same prompt repeated in the same process (routed expert slots resident in the ~47.9 GiB host LRU) | prompt 1.88 s; decode 1.14 s | prompt 5 tok 2.66 tok/s; decode 3.49 tok/s | prefill ~0.38 s/tok; decode ~0.38 s/forward |
| CPU runner (existing baseline, same machine/checkpoint, unchanged) | — | prefill ~0.3 tok/s; decode **~0.63 tok/s** (documented in `DEEPSEEK_V41_CPU.md`) | ~1.6 s/forward |

Earlier runs on the same machine measured load 4.2-7.5 s, cold prompt 9.16-10.41 s /
decode 2.38-2.41 s, warm prompt 1.35-1.88 s / decode 0.84-1.14 s, so run-to-run
variance on this shared workstation (GPU clocks and background load) is
substantial; use the labelled same-session ranges. The unchanged CPU runner
baseline remains prefill ~0.3 tok/s / decode ~0.63 tok/s (~1.6 s/forward),
documented in `DEEPSEEK_V41_CPU.md` and re-verified in release
(`LOKI_DEEPSEEK_V41_RUN_REAL=1`: tokens `[11111, 16]`, `" Paris."`).

Earlier release CLI smoke (`loki run --device gpu --engram-cache-mib 0 --greedy
--max-tokens 2`, fresh process) printed `" Paris."` with load ~4.4-6.5 s, prompt
5 tokens ~6.9-10.1 s, decode 2 tokens ~0.53-1.12 s (1.8-3.8 tok/s reported; a
2-token decode window is timing-noisy) — overlapping
the cold row above; run-to-run variance on this shared workstation (GPU clocks and
background load) is substantial, so use the labelled same-session ranges. The
unchanged CPU path was also re-checked with the release CLI (`--device cpu`, same
prompt): backend `cpu (deepseek_v41)` printed `" Paris."` as before.

**Honest reading / roofline:** this is a real, correct speedup over the CPU runner
(~5.5-7.6x reported warm decode throughput, ~4.2-5.7x per-forward warm vs CPU
~0.63 tok/s) but it does **not** reach the 5-11 tok/s reference-class target yet.
The measured cost breakdown (release, warm and cold) is:

1. **Host-to-VRAM expert transfer:** each token stages 6 experts x 40 layers x
   10.24 MB slot size = **2.46 GB/token** through `wgpu::Queue::write_buffer`;
   measured ~95-120 ms/token (~20-25 GB/s, near PCIe 4.0 x16 effective bandwidth).
2. **GPU execution:** ~140-160 ms/token of WGSL compute for dense GEMVs, raw
   expert kernels, attention/indexer and ~49 queue submits/readbacks per token.
   The scalar per-block GGML decode loops (Q5_K/Q8_0 dense, IQ1_M/IQ2_XXS/IQ2_XS
   experts) and small per-layer kernels leave GPU ALU/bandwidth utilization well
   below peak; optimizing them (vectorized loads, wider workgroups, kernel fusion,
   fewer syncs) is the main remaining GPU-headroom item.
3. **Host staging / cache:** with a warm host heap the per-layer hits add the
   direct cache->write_buffer copy (included in the transfer above) and misses add
   positioned reads from the container (NVMe/OS page cache, ~4-6 GB/s) plus host
   slot allocation/copy; first-touch page faults make the first tokens in a fresh
   process much slower than steady state. Cold runs are disk/page-cache dominated.
4. **Not yet overlapping:** expert staging is serialized with GPU execution (the
   router for layer L is only known after layer L attention; no background
   prefetch/pinned-memory overlap), there is no batched prefill and no GPU-resident
   expert LRU to skip uploads for repeated experts. With a 12,288 MiB budget the
   reported `vram_headroom_bytes` after dense weights/arena/state/scratch is unused
   in this pass.

## Tests

- Unit tests in `deepseek_v41/gpu.rs` (skip cleanly with `skipping ...: no GPU
  adapter` when no adapter matches):
  - `gpu_primitive_kernels_match_cpu`: F32 GEMV vs `matvec_view`, RMSNorm, RoPE,
    FP8 quant-dequant and mHC Sinkhorn mixes vs `ops.rs` (all <= ~1e-7), plus a
    standalone `indexer_scores` dispatch at 524,289 positions using the 2D grid
    `(65535, 2)` verifying boundary rows.
  - `gpu_tiny_fixture_matches_cpu_runner`: full 4-layer tiny F32 runner parity with
    Engram and degraded no-Engram modes (measured max logit diff <= ~1e-7, test
    bound `< 1e-6`, identical argmax over prompt + decode), deterministic reset,
    rewind replay, chunked prefill bit-identity, and `state_bytes_at(16)` recomputes
    capacity-specific scratch (differs from configured capacity 32).
  - `gpu_quantized_fixture_matches_cpu_and_host_cache_is_invariant`: block-aligned
    quantized fixture (`Q5_K`/`Q8_0` dense, `IQ1_M`/`IQ2_XXS`/`IQ2_XS` routed
    experts, F32 vectors, Engram) parity vs CPU (measured max diff ~6.1e-5, test
    bound `< 1e-4`, argmax identical), direct Q8_0 and Q5_K GEMV parity vs
    `matvec_view`, cache-enabled vs cache-disabled bit-identical logits, host
    cache hit/miss counters, rewind replay.
  - `gpu_runner_rollback_and_multislot_safety`: injected runner allocation failure
    returns a clean `EngineError` with balanced device error scopes and the next
    runner succeeds; injected readback failure resets the slot to position 0 and a
    retry matches CPU; two concurrent slots sharing weights/Engram table/cache
    reproduce isolated CPU outputs.
  - `gpu_uniform_arena_wrap_waits_for_unsubmitted_reservations`: fills the arena
    while one batch region is held unsubmitted and proves a concurrent reservation
    blocks until the final reservation is released, then wraps to base 0.
  - `gpu_budget_and_geometry_validation_rejects_cleanly`: tiny VRAM budget with
    error naming dense/aux/raw-tables/dummy/uniform/slot components, exact
    `vram_fixed_bytes` boundary (`fixed-1` rejected, ceiling MiB accepted),
    oversized capacity, oversized host cache, explicit below-one-slot host cache
    and zero capacity errors; `host_cache_default_is_bounded_by_physical_ram`
    covers the RAM-aware default/cap/fallback/one-slot floor.
  - `adapter_name_matches_filter` / `deepseek_auto_cpu_fallback_validates_gpu_only_options`
    cover the shared PRIMARY adapter filter and rejection of GPU-only flags on an
    Auto→CPU fallback; config tests reject zero/negative/non-finite SwiGLU clamps
    on both exp/shexp arrays.
- `loki-engine` integration (`tests/deepseek_v41.rs`):
  - synthetic GPU engine load/generate/layout test using the quantized fixture
    (backend label, `ModelInfo.deepseek_v41_gpu`, `kv_cache_bytes_at` equality,
    `kv_type = "f32"`, `info.offload` is `None` (layout in `deepseek_v41_gpu`), CPU-vs-GPU generated
    token equality, partial/CPU-host-cache/VRAM-budget rejections), clean
    `skipping ...: no GPU adapter` without an adapter;
  - real env-gated test `real_deepseek_v41_gpu_greedy_and_speed` (requires
    `LOKI_DEEPSEEK_V41_MODEL` + `LOKI_DEEPSEEK_V41_ENGRAM`, skips cleanly with a
    skip line when unset or without an adapter): checks the real backend/layout,
    exact greedy tokens `[11111, 16, 455, 6102]` and content `" Paris. The capital"`,
    load time, cold/warm host-cache timings and identical cold/warm tokens; the
    real CPU test also pins exact `[11111, 16]` / `" Paris."` with
    `LOKI_DEEPSEEK_V41_RUN_REAL=1`.
  - existing option-rejection tests extended for GPU-path acceptance and
    deferred/unsupported option rejections; existing CPU golden/quantized/
    tokenizer/chat tests are unchanged.

- **Workspace verification (this branch, merged master `1e211d6`):** `cargo test --workspace` = **1064 passed, 0 failed, 2 ignored** (1062 unit/integration + 2 doctests, RTX 4080 default); with `LOKI_GPU_ADAPTER=__no_such_adapter__` and `-- --nocapture` = same 1064 pass and **162** skip lines (DeepSeek GPU tests add 8 skip lines to master's 154). `cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, `cargo check -p loki-engine --features fixtures --all-targets` and `cargo check -p loki-engine --no-default-features --all-targets` are clean, and release `loki-cli` plus `loki-engine --features fixtures --examples` build. The real env-gated GPU test passed in release with exact tokens `[11111, 16, 455, 6102]` (`" Paris. The capital"`), the real CPU test passed with `[11111, 16]` / `" Paris."`, and the release CLI GPU and CPU smokes both printed `" Paris."`; dense 32-token `0668393e…` and dense/paged 16-token `6545d742…` hashes are unchanged.

## Remaining limits / TODOs

- **No GPU-resident expert cache / prefetch overlap:** the VRAM headroom is
  reported but unused; adding a VRAM slot LRU (copy-on-hit from cache slot to the
  active buffer, skipping host staging/upload for hits) and a background
  previous-route prefetcher into the host cache are the next performance wins.
- **Host staging cost:** first-touch host-cache slot allocation and the
  `write_buffer` copy are serialized with GPU work; pinned/asynchronous upload
  paths (mapped staging rings, overlapped positioned reads) are not implemented.
- **GPU compute efficiency:** scalar GGML block decode loops and ~2000 dispatches
  / ~49 syncs per token dominate GPU wait (~145 ms); vectorized/repacked dense and
  raw expert kernels and kernel fusion remain open.
- **Batched prompt prefill:** prefill is token-sequential (chunked only for
  bookkeeping; chunk sizes are bit-identical). Deduplicated expert grouping and
  batched dense GEMMs are not implemented.
- **Host-side selection:** router top-k and indexer candidate/top-k selection are
  on the CPU from compact readbacks; moving them into WGSL would remove 8 score
  readbacks per token (router readbacks are still needed to drive expert staging
  unless a GPU-resident pool/indirect gather is added).
- **Partial layer offload:** `--gpu-layers 1..39` is rejected; only full 40-layer
  hybrid or CPU is supported.
- **Deferred features unchanged:** DSpark drafting / speculative decoding, vision,
  paged KV, slot snapshots/persistent prompt caches, int8 KV and next-token
  batching are not implemented and remain explicit rejections. `loki convert` for
  legacy v3 DeepSeek containers remains deferred.
- **Geometry limits:** GPU path supports `f32`/`Q8_0`/`Q5_K` dense tensors and
  `F32`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS` routed experts with 4-byte-word-aligned rows,
  `head_dim` and `index_head_dim` multiples of 32 <= 1024, `index_heads <= 32`,
  `window + index_topk <= 1024`, `hc <= 4`, `expert_used <= 16`,
  `engram_max_ngram <= 4`; other types/geometries are rejected clearly.
- **Parity scope:** synthetic fixtures and the short real greedy prompt are
  verified; a full oracle perplexity/NLL sweep against the reference was not run.
  Near-tie divergence between f32 CPU/GPU accumulation order and reference
  bf16/fp8/fp4 arithmetic is expected and documented.
