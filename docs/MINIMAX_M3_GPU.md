# MiniMax-M3.1-Flash (`minimaxm31_sakura`) GPU / hybrid backend

Loki's wgpu/WGSL backend for **MiniMax-M3.1-Flash** GGUF checkpoints
(`general.architecture = "minimaxm31_sakura"`), including split GGUF shard sets.
The CPU backend and its validation, tokenizer/template/tool-call integration,
and test fixtures are documented in [MINIMAX_M3_CPU.md](MINIMAX_M3_CPU.md).
`--device cpu` (or `--gpu-layers 0`) keeps the existing CPU path unchanged and
bit-compatible.

## Usage

```powershell
$part1 = "<model-dir>\Sakura-MiniMax-M3.1-Flash-Q3_K_M-00001-of-00005.gguf"
# Full GPU (all 60 layers) / hybrid prefix (e.g. 59 GPU + 1 CPU tail layer)
.\target\release\loki.exe run $part1 --device gpu --ctx-size 64 --max-tokens 3 --temperature 0 --raw --prompt "The capital of France is"
.\target\release\loki.exe run $part1 --device gpu --gpu-layers 59 --ctx-size 64 --max-tokens 1 --temperature 0 --raw --prompt "..."
.\target\release\loki.exe run $part1 --device gpu --gpu-layers auto --vram-budget-mib 12288 --prompt "..."
# Typical tuning knobs for the 16 GB RTX 4080 class host
.\target\release\loki.exe run $part1 --device gpu --vram-budget-mib 15000 --moe-host-cache-mib 32768 --prompt "..."
```

- `--device gpu` requires a suitable adapter (or `LOKI_GPU_ADAPTER`); it never
  silently falls back. `--device auto` uses the GPU when the `gpu` feature is
  compiled in and an adapter initializes, otherwise the CPU backend.
- `--gpu-layers all` (default for GPU) executes all 60 layers on the GPU.
  `--gpu-layers auto` picks the largest GPU prefix fitting the VRAM budget.
  `--gpu-layers N` with `1..=59` runs layers `0..N` on the GPU and the
  remaining layers plus output norm/head in the CPU tail (`MinimaxM3TailRunner`).
  `--gpu-layers 0` selects the CPU path.
- `--vram-budget-mib` defaults to **12288 MiB** (10% headroom applied by the
  planner). `--moe-expert-cache-mib` on GPU is the VRAM routed-expert LRU
  budget (default fills the remaining budget after dense/KV/scratch/active
  allocations; `0` streams experts through one active buffer with no VRAM cache).
- `--moe-host-cache-mib` on GPU is the host-RAM routed-expert LRU budget. The
  default is `min(32 GiB, physical RAM / 3)` (fallback 8 GiB when RAM cannot be
  queried; on the 96 GiB test host this resolves to ~31.2 GiB); `0` disables the
  host heap tier and reads expert slices from the mmap on demand. Maximum
  accepted value is 1 TiB. On the CPU path `--moe-host-cache-mib` is accepted
  as an alias for the shared raw-expert cache (`--moe-expert-cache-mib`,
  default 32 GiB).
- `--moe-fast-path auto|off` selects parallel (`auto`, default) or serial host
  expert staging: GGUF slice reads/packing for the top-k experts and the copy
  into the mapped staging buffer run in parallel only under `auto`. `off`
  serializes them; outputs are identical.
- `--host-expert-cache-mib` remains MiMo2-specific and is rejected for MiniMax.
- `ModelInfo` reports `kv_type = "f16+f32"` (f16 K/V + f32 indexer keys) on both
  CPU and GPU paths; `kv_cache_bytes` is `153600 * capacity` and
  `kv_cache_bytes_at(ctx, F16)` is exact for full GPU and hybrid (GPU layers +
  CPU tail state). `ModelInfo.minimaxm3.gpu` exposes the GPU summary; serve
  `/props`, `loki info`, `run`, `chat`, `bench`, `serve` and `tokenize` work
  through the standard paths. `offload_geom`/advisory `offload` plans are
  reconciled with the actual GPU prefix/residency (with a note that MiniMax
  hybrid runs a GPU *prefix* and CPU tail).

## Placement and memory model

- **Dense weights** (embedding, attention q/k/v/output, indexer q/k, router,
  norm/output head, dense MLP 0-2, shared experts, plus expert tensors are
  *not* bulk-uploaded) are uploaded raw (quantized or F32, no re-quantization)
  into per-layer VRAM buffers and executed directly by WGSL kernels.
- **Routed experts** (layers 3-59, 128 experts, top-4) live in the GGUF mmap
  and are staged on demand into a per-slot active buffer and VRAM cache:
  - **VRAM LRU cache** (`ExpertCache`): sharded buffers (target 256 MiB per
    shard), LRU replacement, `138` slots / `3.45 GiB` in 14 shards at the
    default 12288 MiB budget on the real model (`~233` slots at
    `--vram-budget-mib 15000`), hit copies are VRAM-to-VRAM.
  - **Host RAM LRU cache** (`HostCache` with a small bounded evicted-buffer
    recycle pool): packed slot layout
    `gate | pad | up | pad | down` (`26,836,992` bytes per expert). Supports
    parallel misses and reuses evicted buffers to avoid repeated large
    page-faulting allocations.
  - **Persistent mapped staging buffer** per runner (`MAP_WRITE | COPY_SRC`,
    `topk * slot_bytes`): uploads are single GPU copies in the same command
    order as the expert kernels, only for ranks that miss the VRAM cache.
    `--moe-host-cache-mib 0` falls back to reading the sharded mmap.
- **KV/indexer state** for each GPU layer is per runner slot: f16 K/V with
  `128`-token indexer blocks scored by a 4-head indexer and top-16 block
  selection (including the forced local block) followed by sparse GQA
  attention over 64 Q heads / 4 KV heads. The CPU tail owns equivalent state
  for its suffix layers only.
- **Hybrid prefix**: when `gpu_layers < n_layer`, the GPU runs layers `0..N`,
  the residual hidden vector is read back once, and `MinimaxM3TailRunner`
  executes the remaining layers plus output norm/untied head on the CPU.

## Kernel coverage

All forward work for the GPU prefix is on the GPU through a single WGSL module
(`crates/loki-engine/src/shaders/minimax3_gpu.wgsl`); the CPU only orchestrates
router top-k readback and expert staging.

| Stage | WGSL entry / mechanism |
|---|---|
| Token embedding | `embed_q3k/q4k/q5k/q6k/f32` (raw GGUF types) |
| RMSNorm (hidden and per-head Q/K/indexer norms) | `rmsnorm_rows` |
| Dense / shared / output-head GEMM | `gemv_q3k/q4k/q5k/q6k/f32` over raw quantized or F32 weights |
| Partial NeoX RoPE (Q, K, indexer Q/K) | `rope_f32` with auxiliary `inv_freq` |
| KV store / indexer key store | `kv_store_f16` (f16 saturated), `copy_words` |
| MSA indexer scoring / top-k selection | `indexer_scores`, `indexer_select` (ties by block id, forced local block) |
| Sparse GQA attention | `msa_attention_scores` + `msa_attention_values` (two dispatches; normalized scores cross the pass boundary) |
| Router logits + sigmoid top-k, bias only for selection, unbiased normalized weights × scale, sum clamp | `moe_route` (single lane), host reads back only top-k ids/weights |
| Routed expert gate/up + SwiGLU-OAI | `experts_gate_up_{q3k,q4k,q5k,q6k,f32}` (rank-batched over active slots) |
| Routed expert down + weighted combine + shared expert + residual | `experts_down_*`, `combine_moe` |
| Dense/shared SwiGLU-OAI, residual adds, output norm/head | `swiglu_oai`, `add_inplace`, `rmsnorm_rows`, `gemv_*` |

Supported tensor types are the raw GGUF types in the checkpoint: F32, Q3_K,
Q4_K, Q5_K, Q6_K. Other GGML types are rejected with a clear error. The
model's layer 0-2 dense `ffn_down` uses Q5_K; layer 2 `attn_v` uses Q4_K;
experts use Q3_K gate/up and Q4_K down; the untied output head is Q6_K.

## Correctness

- **Synthetic fixtures** (no RTX skips on a GPU host; clean skip messages with
  no adapter): tiny F32 fixture GPU vs CPU max abs logit diff `6.99e-4` and
  hybrid `7.63e-6`; quantized Q3_K/Q4_K/Q5_K/Q6_K synthetic fixture GPU vs CPU
  `3.82e-6` (hybrid `1.91e-6`). Tests cover hybrid prefix, rewind/reset/ring
  reuse, VRAM/host cache tiering bit-exactness with forced evictions, error
  rollback and prefill retry, budget/planner/shard edge cases, and kernel unit
  tests against the CPU reference implementations.
- **Real checkpoint** (`Sakura-MiniMax-M3.1-Flash-Q3_K_M-00001..00005`,
  203.5 GB): full GPU greedy prompt `The capital of France is` returns the
  expected tokens `[258, 92517, 300]` (`" a ___ of"`), matching the CPU path
  and the pinned reference prefix. One-token CPU parity `[258]` and hybrid
  59 GPU + 1 CPU token `[258]` are covered by the env-gated release test
  (`LOKI_MINIMAX_M3_MODEL=<dir or part1> LOKI_MINIMAX_M3_RUN=1`). Q3_K_M is a
  lossy requantization of the official checkpoint; no quality claim beyond
  parity is made.

## Measured performance (RTX 4080 16 GB, Ryzen 9 7950X, 96 GiB DDR5, Windows 11)

Release build, single slot, `--ctx-size 64`, greedy temperature 0, default
12288 MiB VRAM budget, default host cache (~31.2 GiB = 1247 packed slots).
Numbers are wall-clock observations on a shared desktop; expect run-to-run
and OS page-cache variance.

| Measurement | Wall time | Notes |
|---|---:|---|
| Model load (full GPU, dense weights + VRAM cache) | 8.2–9.2 s | raw dense upload ~7.2 GiB |
| Cold run, prompt 5 + 3 generated tokens | 15.3–17.0 s (~1.9–2.1 s/forward) | first use of the host cache; output `" a ___ of"` |
| Warm repeat run (same engine, host cache populated) | 4.60–4.63 s for 8 forwards (**~0.58 s/token, ~1.7 tok/s**) | 5 prompt + 3 decode; same tokens |
| Warm per-token microbench (7 forwards after cache warm) | 0.59–0.64 s/token (~1.6–1.7 tok/s) | staging memcpy ~0.28 s + GPU upload/compute ~0.24 s + output head ~0.08 s |
| CPU 1-token run in the same session (5 prompt + 1 gen) | 6.46–6.58 s (~1.1 s/forward) | CPU reference; compare documented warm CPU decode ~1.23 tok/s and cold ~7 s/token |
| Hybrid 59 GPU + 1 CPU, fresh process (5 prompt + 1 gen) | 12.96 s | output `[258]` |
| Higher VRAM budget `--vram-budget-mib 15000` | warm 7-token pass 4.19 s (0.60 s/forward); cold pass 14.9 s | ~233 VRAM slots, some VRAM-cache hits during decode |

**Roofline / limits:** one decode token reads ~13.32 GB of active weights on
CPU; on the GPU dense weights (7.2 GiB) are VRAM-resident while routed experts
are ~6.12 GB/token (57 layers × 4 experts × 26.84 MB) and do not fit in 16 GB
VRAM or 96 GiB RAM alongside the full 203.5 GB checkpoint. With ~1247 host-cache
slots (~16% of the 7680 experts), a cold pass streams misses from NVMe/OS page
cache; a repeated prompt hits the host cache but still copies ~6.1 GB per token
host→staging (~25 GB/s effective copy) and staging→VRAM (~25 GB/s effective
DMA, about 0.25 s). The per-layer router → expert staging dependency prevents
overlapping host staging of layer `L+1` with GPU work of layer `L`; prefill is
token-sequential (`prefill_chunk = 1`). On cold misses host staging is long
enough that the GPU can drop to low WDDM clock states between bursts, lowering
effective upload/compute throughput; warm cache-populated runs keep the GPU
busy. The host cache is intentionally separate from the OS page cache; VRAM
budget must leave 10% headroom and room for the desktop driver.

## Deferred / not implemented

DSpark drafting/speculative verification, the vision `mmproj` projector, paged
KV, int8 KV, slot snapshot save/restore, persistent prompt-cache snapshots,
batched multi-token prefill on the GPU, GPU-async host prefetch across layers,
and packed expert formats (other than raw GGUF) are rejected with clear errors.
Context is capped at 32768 tokens per slot for MiniMax (state byte guard).

## Validation commands

```powershell
cargo test -p loki-engine --lib minimaxm3
cargo test -p loki-engine --test minimaxm3
LOKI_MINIMAX_M3_MODEL="<dir or part1>" LOKI_MINIMAX_M3_RUN=1 cargo test --release -p loki-engine --test minimaxm3
cargo test --workspace
LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace
```

The env-gated real test skips cleanly when the variables are unset and uses
no hardcoded local paths. Workspace verification on this branch: `cargo fmt --all
-- --check` clean; `cargo check --workspace --all-targets`, `cargo check
-p loki-engine --features fixtures --all-targets` and `cargo check -p
loki-engine --no-default-features --all-targets` zero warnings; `cargo test
--workspace` = **1057 passed, 0 failed, 2 ignored** (1055 unit/integration + 2
`loki-io` doctests; RTX 4080 zero GPU adapter skips); no-adapter run with
`LOKI_GPU_ADAPTER=__no_such_adapter__` passes the same 1057 tests with
154 clean skip lines.
