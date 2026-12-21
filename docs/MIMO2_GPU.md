# MiMo-V2.6-Flash (`mimo2`) GPU / hybrid backend

Status: **full GPU forward and prefix-hybrid execution implemented** in
`crates/loki-engine/src/mimo2/gpu.rs` with WGSL kernels in
`crates/loki-engine/src/shaders/mimo2_*.wgsl`. The existing CPU runner
(`--device cpu` / `--gpu-layers 0`) is unchanged. NextN/MTP execution,
speculative decoding, paged KV, slot snapshots, selectable int8 KV and
vision/audio input remain deferred and are rejected explicitly.

## Coverage

| Stage | Implementation | Location |
|---|---|---|
| Token embedding | GPU (raw GGUF Q8_0 blocks or F32) | `mimo2_embed_q8.wgsl`, `mimo2_embed_f32.wgsl` |
| Pre-attention RMSNorm | GPU f32 | existing `rmsnorm.wgsl` |
| Fused `attn_qkv` projection | GPU (raw Q8_0 or F32 GEMV) | `mimo2_gemv_q8.wgsl`, `mimo2_gemv_f32.wgsl` |
| Partial RoPE (first 64 dims, per-layer theta) + V `value_scale` | GPU | `mimo2_rope_kv.wgsl` |
| KV cache store | GPU-resident f32: full caches `[pos][kv][192]` / `[pos][kv][128]`; SWA 129-row rings | `mimo2_rope_kv.wgsl` |
| GQA attention (full causal + sliding window 129 + raw `attn_sinks` logits dropped from probabilities) | GPU | `mimo2_attn.wgsl` |
| `attn_output` projection + residual | GPU GEMV with residual add | `mimo2_gemv_*.wgsl` |
| Dense SwiGLU FFN (block 0; any non-MoE text block) | GPU gate/up GEMV + SiLU-mul + down GEMV with residual | existing `silu_mul.wgsl` + GEMV |
| MoE router matrix (`ffn_gate_inp.weight`) | GPU f32 GEMV | `mimo2_gemv_f32.wgsl` |
| Router selection (sigmoid + bias, top-8, tie-break, unbiased normalization) | CPU from a 256-logit GPU readback per MoE layer (deterministic, bit-identical to the CPU router) | host `ops::moe_route` |
| Routed raw experts: Q3_K gate/up + Q4_K/Q5_K down (Q3_K down also supported) | GPU via the existing raw expert WGSL `gate_up_dev`/`down_dev` kernels over a contiguous active-expert wave buffer; SiLU-mul fused in gate/up; weighted combine + residual in `mimo2_expert_combine.wgsl` | `moe_raw_q3k.wgsl`, `moe_raw_q4k.wgsl`, `moe_raw_q5k.wgsl`, `mimo2_expert_combine.wgsl` |
| F32 expert tensors (synthetic/tiny fixtures only) | Resident GPU f32 expert GEMV path | `mimo2_gemv_f32.wgsl`, `mimo2_scale_add.wgsl` |
| Final RMSNorm + untied output head | GPU (raw Q8_0 or F32 GEMV); logits read back to CPU for sampling | `mimo2_gemv_*.wgsl` |
| NextN/MTP blocks 48..50 | validated and loaded, not executed (deferred) | CPU parser |

All RNG/sampling, tokenizer, chat-template and token accounting stay on the
CPU. Router logits are read back once per MoE layer (47 readbacks per token);
the selection and normalization themselves run on the CPU using the exact same
`moe_route` function as the CPU backend, so ties and normalization match
bit-for-bit.

## Memory tiering

Reference checkpoint: 151,608,437,152 bytes (508 tensors; Q8_0 119 / F32 248 /
Q3_K 94 / Q4_K 45 / Q5_K 2) on an RTX 4080 16 GB + 96 GB RAM.

- **VRAM (dense):** non-expert matrices are uploaded once at load in raw GGUF
  storage (Q8_0 raw blocks for embeddings/head/attention/dense FFN, F32 for
  norms/sinks/router, F32 or Q8_0 for synthetic fixtures). For the reference
  checkpoint the executed non-expert weights are about **6.50 GB** (attention
  + block-0 dense FFN + routers + embeddings + untied head; NextN glue is not
  uploaded).
- **VRAM (KV):** f32 KV aligned to the CPU layout: 9 full-attention layers
  (`capacity` rows, 4 KV heads x `(192 + 128)` f32) and 39 sliding-window
  rings (129 rows, 8 KV heads x `(192 + 128)` f32) = **54.76 MiB at ctx 128**
  and **409.0 MiB at ctx 8192** per slot. The whole GPU KV lives in one
  storage buffer; it must fit the device storage-binding limit (2 GiB on the
  tested Vulkan adapter, roughly 46k context tokens for the full layers) or
  load returns a clear error suggesting `--ctx-size`.
- **VRAM (experts, LRU):** a bounded LRU cache of uniform expert slots
  (`2 x Q3_K gate/up + max down` packed rows, **12,976,128 B/slot** for the
  reference model). It is sharded into <=2 GiB buffers to respect the storage
  binding limit. By default the cache fills the remaining VRAM budget after
  dense weights, KV, scratch, active wave and 10% headroom; `--vram-budget-mib`
  changes the budget and `--moe-expert-cache-mib` sets/limits the cache
  explicitly (`0` disables the VRAM cache and streams every expert). On the
  reference checkpoint at ctx 128 with the default 12288 MiB budget the planner
  allocates **388 slots / 4801 MiB in 3 shards**; one token touches 47 x 8 =
  376 expert slots, so this cache holds about one full token's working set.
- **Active wave:** the 8 routed experts of the current layer are copied into a
  contiguous buffer (`8 x 12,976,128 B = 103,809,024 B`) so the batched raw
  WGSL kernels address all 8 pairs in one dispatch. Cache hits are copied
  VRAM-to-VRAM; misses are materialized on the host and uploaded once, then
  copied into the cache shard if a slot was assigned.
- **Host RAM / OS page cache:** expert tensors remain mmap-backed; misses are
  materialized from the mmap into a reusable host staging slab. With
  `--moe-fast-path auto` (default) the 8 expert copies fan out on rayon so
  page-fault/NVMe latency overlaps across the layer's experts; `--moe-fast-path
  off` performs the same copies serially. The host tier is the OS page cache /
  mmap — there is no separate heap-allocated host LRU pool, and no async IOCP
  read-ahead thread beyond the parallel staging copies.
- **Scope:** per token the fixed GPU-resident weights cost no disk reads; only
  expert misses touch host memory/storage (at most 8 x ~12.4 MiB per MoE
  layer; ~4.5 GB/token if every access misses).

## Options and engine integration

- `--device auto` (default): tries the GPU/hybrid backend, falls back to the
  unchanged CPU backend when no adapter/initialization is available.
  `--device gpu` requires the GPU backend and reports initialization errors.
  `--device cpu` (or `--gpu-layers 0`) uses the original CPU runner with
  unchanged options and output.
- `--gpu-layers all`: all 48 text layers plus output norm/head on the GPU.
- `--gpu-layers N` (`1..47`): **hybrid prefix** — GPU executes text layers
  `0..N-1` and returns the 4096-value residual stream; the CPU runner executes
  layers `N..47` plus output norm/head with the exact CPU kernels. GPU and CPU
  each own KV for the layers they execute and advance in lockstep (`reset`,
  `rewind`, `prefill_batch` replay work). `--gpu-layers 0` is the CPU-only
  path.
- `--gpu-layers auto`: picks the largest GPU prefix whose dense weights (plus
  embedding, KV, scratch and active wave) fit `--vram-budget-mib` (default
  12288 MiB) with 10% headroom; on the reference checkpoint at ctx <= 8192 it
  selects all 48 layers. A 0-layer plan falls back to CPU for `--device auto`
  and errors clearly for `--device gpu`.
- `--vram-budget-mib N`: budget for GPU weights/KV/scratch/cache (validated
  positive; 10% headroom reserved). Fixed GPU allocations plus the expert cache
  must fit; errors name the weights/KV/scratch/cache breakdown.
- `--moe-expert-cache-mib N`: VRAM expert LRU budget in MiB (`0` = streaming
  without a VRAM cache; omitted = auto-fill leftover; a positive value smaller
  than one slot or exceeding `--vram-budget-mib` errors). Maximum accepted
  value matches the 256 GiB option bound.
- `--moe-expert-format auto|raw`: raw GGUF expert storage is used. Forced
  `f16`/`f32`/`q8_0` packed expert formats are rejected for `mimo2`.
- `--moe-fast-path auto|off`: `auto` = parallel host staging (prefetch on);
  `off` = serial staging (prefetch off). Both produce identical tokens.
- `--gpu-weights` must stay at the default (`f16` is the raw-GGUF-storage
  marker); `f32`/`q8_0` are rejected. `--kv-type int8`/`f32` are rejected
  (the backend reports `kv_type = "f32"`). Speculative/MTP drafting,
  `--prompt-cache-dir` snapshots, paged KV flags (`--kv-page-dir`,
  `--kv-pool-mib`, `--kv-page-kib`) and vision/audio remain rejected with
  `mimo2:` `UnsupportedFeature` errors on both CPU and GPU paths.
- `ModelInfo.backend` reports `gpu (mimo2, <adapter>, 48/48 layers, kv f32,
  experts raw Q3_K gate/up + Q4_K/Q5_K down, expert cache 388 slots / 4801 MiB
  (3 shards), vram budget 12288 MiB, prefetch on)` or `hybrid (mimo2, ...,
  N GPU layers (first) + M CPU layers, ...)`; the CPU backend keeps
  `cpu (mimo2)`. `ModelInfo.mimo2_gpu` carries the structured layout summary
  (`backend`, `adapter`, `gpu_layers`, `cpu_layers`, `kv_bytes_gpu`,
  `kv_bytes_cpu`, `dense_weight_bytes`, `expert_format`, cache slots/bytes/
  shards, `vram_budget_mib`, `prefetch`); `ModelInfo.mimo2` and
  `kv_type = "f32"` are unchanged, and `kv_cache_bytes` counts GPU KV plus any
  CPU-tail KV (matches `kv_cache_bytes_at` for the reported f32 type).
  NextN warning text now says "text-only runner". `loki-info` keeps its
  existing CPU-probe behavior; `run`/`chat`/`bench`/`serve` report the actual
  loaded GPU/hybrid backend.
- The CLI `--gpu-layers` guard still rejects explicit GPU layers for
  `qwen4exp`, `minimaxm31_sakura` and `glm5-next`; `mimo2` is no longer
  rejected. `loki inspect` is unchanged.

## Correctness and parity

- **Tiny fp32 golden fixture** (2 layers: full+dense, sliding+MoE with F32
  experts, hidden 16, ring window 5): GPU sequential logits match the committed
  CPU golden within **2.68e-7** max abs (argmax identical at all 8 positions),
  `prefill_batch` equals sequential forward bit-for-bit, reset/replay is
  deterministic, and hybrid split=1 matches within **1.19e-7**.
- **Quantized synthetic fixture** (3 layers, hidden 256: full dense + 2 sliding
  MoE with Q8_0 dense, Q3_K gate/up, Q4_K/Q5_K down, F32 norms/sinks/router):
  GPU vs CPU max abs logit difference **4.47e-8** across 7 positions (argmax
  identical), repeated GPU runs bit-identical, hybrid splits 1 and 2 match
  within **1.5e-8 / 3.0e-8**.
- **Real checkpoint single-token forward parity** (token 59604 at ctx 32, full
  48-layer GPU vs CPU runner): max abs logit difference **7.95e-4**, cosine
  similarity **0.9999999995**, identical top-5 tokens
  (logit magnitudes ~13).
- **Real checkpoint greedy France chat** (`france_nothink`, 21-token prompt,
  `--no-thinking --greedy`): both full GPU (`--device gpu`, `--gpu-layers
  auto`, all 48 layers) and hybrid `--gpu-layers 47` (47 GPU + 1 CPU tail)
  return `Paris`.

## Measured performance (RTX 4080 16 GB, Vulkan, Ryzen 9 7950X, 96 GB RAM)

Reference file: 151,608,437,152 bytes. Numbers are single-slot, ctx 128,
default GPU full config (48 layers, 388-slot/4801 MiB expert cache, prefetch
on) unless noted. No OS page-cache flush was performed between runs; "warm"
means repeated runs after prior reads, "first-touch" means the run immediately
following a fresh process/build when more expert pages were cold. These are
honest run labels, not controlled cold-cache benchmarks.

| Measurement | CPU (existing recorded single run) | GPU/hybrid measured |
|---|---|---|
| Load | `info` 0.38 s (no tensor payload upload) | 3.3-9.5 s (validates 508 tensors + uploads ~6.5 GB dense weights + compiles WGSL) |
| 21-token chat prompt prefill | **136.9 s cold disk** (~0.15 tok/s) | full GPU: **15.5-19.8 s warm** (1.1-1.4 tok/s), **33-44 s first-touch** (0.6-0.8 tok/s); hybrid 47: 15.4 s warm prefill; auto: 15.5 s |
| Decode throughput | **~0.2 tok/s** (single cold sanity run) | CLI `--ignore-eos --max-tokens 5`: prompt 16.78 s (1.25 tok/s), decode 5 tokens 5.02 s (CLI reports **1.00 tok/s**; 4 post-prefill forwards ≈ 1.25 s/step); 30-token ignore-eos decode earlier: 64.0 s for 30 tokens (~0.47 tok/s reported, 2.1 s/token cold-ish); warm repeated GPU runner loop after expert pages are cached: **0.55-0.95 s/token** (~1.1-1.8 tok/s) |
| Relative | baseline | ~**7-9x faster prompt prefill** (warm) and ~**3-5x faster decode** than the recorded CPU run; large run-to-run variance is expert NVMe/OS-cache miss dominated |

Notes on variance: the expert working set per token is 376 slots and the
default 388-slot cache holds roughly one token's set; when the cache is
slightly smaller than the working set LRU thrashing sends the hit rate to ~0
(e.g. 371/330/82 slots), while 387-389 slots gives ~33-50% hits on repeated
prompt tokens. Raising `--vram-budget-mib` (for example to 14336 on a 16 GB
card with nothing else running) enlarges the cache proportionally, at the cost
of less driver/headroom. First-token/prefill cost when every routed expert is
cold is bounded by NVMe reads of up to ~4.5 GB/token (parallel 8-expert host
staging).

## Limits and deferred work

- **Not yet GPU-resident / deferred:** NextN/MTP blocks 48-50 are validated
  but not executed; speculative decoding/MTP verify, paged KV, slot snapshots/
  prompt-cache persistence, int8/f16 KV selection (the GPU runner keeps the
  f32 KV semantics), packed GPU weight/expert formats, vision/audio input and
  Hugging Face/SafeTensors conversion remain rejected/deferred.
- **Router sync:** router logits are read back to the CPU once per MoE layer
  (47 readbacks + a blocking readback sync per token), so GPU and host stay
  synchronized at layer granularity; router matvec itself is on the GPU.
- **Prefill is sequential per token** (no cross-token batching, no grouped
  expert reuse across prompt tokens), matching the CPU v1 schedule; full
  attention is O(context) per token and the f32 full KV grows linearly with
  capacity. Both are the main scaling limits.
- **KV buffer limit:** one GPU KV buffer must fit the device storage binding
  (2 GiB on the tested adapter); very large `--ctx-size` values fail with a
  clear error rather than paging (paged KV is deferred).
- **Host tier:** OS page cache + parallel mmap staging only; no explicit host
  RAM LRU heap and no asynchronous IOCP read-ahead queue for future layers.
  Prefetch is within the current layer's 8 routed experts (router output is
  needed before the next layer's experts are known).
- **Hybrid direction:** `--gpu-layers N` puts the **first** N layers on the
  GPU (opposite of the dense last-N suffix convention); the CPU tail keeps its
  own full state allocation while reporting only its used layers in
  `kv_bytes_cpu`/`kv_cache_bytes`.
- **Model info command:** `loki info` still loads with the CPU probe path to
  validate weights without uploading them; use `run`/`serve` or
  `Engine::load(Device::Gpu)` to see the GPU/hybrid backend label and
  `mimo2_gpu` summary.

## Tests and verification

Added/updated in this branch:

- `tests/mimo2.rs`: `mimo2_tiny_golden_gpu_parity_determinism_and_hybrid`,
  `mimo2_quantized_synthetic_gpu_parity_and_hybrid`,
  `mimo2_real_gpu_greedy_reports_speed` (env-gated by `LOKI_MIMO2_MODEL`; runs
  the 21-token France prompt with `max_tokens=4, ignore_eos`, asserts `Paris`
  and prints prompt/decode stats; skips cleanly when no GPU adapter is
  available). Option/guard helpers were updated for GPU/hybrid acceptance and
  continued deferred-feature rejection.
- `generate.rs` unit test `validate_mimo2_options_accepts_gpu_hybrid_and_rejects_deferred_features`;
  `loki-cli` guard test now rejects only `qwen4exp`/`minimaxm31_sakura`/
  `glm5-next` and accepts explicit `--gpu-layers` for `mimo2`.
- Existing CPU golden/quantized/chat parity tests are unchanged and still pass
  bit-for-bit; dense/paged GPU regression hashes remain unchanged.

No-adapter skip: with `LOKI_GPU_ADAPTER=__no_such_adapter__` the GPU tests
print skip lines and the suite still passes (CPU fallback for `--device auto`).
