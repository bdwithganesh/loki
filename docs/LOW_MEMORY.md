# Low-memory operation (12 GB RAM baseline)

Loki targets consumer hardware, including a **12 GB RAM** machine that is also
running a desktop/browser. Anonymous host allocations (KV/recurrent slot state,
expert caches, Engram hot-row caches, conversion/materialization buffers) are
therefore **RAM-aware by default** and never eagerly allocate multi-GiB buffers
without a budget/fallible-allocation guard.

## Memory profile selection

- **Automatic low-memory profile**: physical RAM `<= 12 GiB` (`LOW_MEMORY_RAM_THRESHOLD_BYTES`)
  selects the low-memory profile automatically.
- **Explicit flag**: `--low-memory` (global CLI flag, env `LOKI_LOW_MEMORY=1/true/yes/on`,
  `EngineOptions.low_memory`, propagated by `loki serve` via `ServerConfig.low_memory`
  and listed in `/props` under `memory`).
- Unknown/zero RAM never auto-enables the profile; every formula falls back to a
  conservative fixed value instead of disclaiming safety.
- Explicit `--*-mib` overrides remain allowed. Overrides above half of physical RAM
  (or above the low-memory default cap while low-memory is active) record a clear
  load warning; impossible allocations still return actionable `EngineError`s.

`ModelInfo.memory` (and serve `/props` `memory`) reports the effective plan:
`total_ram_bytes`, `available_ram_bytes`, `low_memory`, `slots`,
`state_bytes_per_slot` (split into `host_state_bytes_per_slot` and
`vram_state_bytes_per_slot`), `host_state_bytes`, `vram_state_bytes`, `host_cache_bytes`,
`materialize_budget_bytes`, `estimated_host_ram_bytes`, `vram_budget_bytes`,
`estimated_vram_bytes` and `disk_bytes`.

## Default budget formulas and values

All formulas live in `loki_formats::memory` (re-exported as
`loki_engine::memory`), queried once per process (`HostMemory::cached()`), and are
pure functions of an injectable `HostMemory` for tests.

| Budget | Formula (normal) | Low-memory profile / <= 12 GiB | 12 GB value | 96 GB value | Unknown RAM |
|---|---|---|---|---|---|
| Host-RAM routed-expert tiers (`mimo2`, `glm5-next`, `deepseek_v41`, `minimaxm31_sakura`) | available RAM minus one sixth of the installed RAM (at least 8 GiB); allocated as experts are loaded | `min(1 GiB, RAM / 8)` | **1024 MiB** | about 70 GiB when idle | 8192 MiB (512 MiB low-memory) |
| DeepSeek-V4.1 Engram hot-row cache | `min(2048 MiB, RAM / 16)` | capped at 256 MiB (`RAM / 32`) | **256 MiB** | **2048 MiB** | 512 MiB (256 MiB low-memory) |
| Load/convert materialization (`--max-materialize-mib`, SafeTensors/PyTorch gathers/deflated storage) | `min(16 GiB, RAM / 4)` | `min(1 GiB, RAM / 8)` | **1024 MiB** | **16,384 MiB** | 1 GiB (512 MiB low-memory) |
| Default VRAM budget (`--vram-budget-mib` omitted) | what is free for the process, less a reserve: on a 16 GB card 12,288 MiB, `deepseek_v41` 14,336 MiB, `qwen4exp` and `muse-glimmer` 15,280 MiB; less on smaller or busier cards | capped at 8 GiB | **8192 MiB** | 12,288 – 15,280 MiB | the values for 16 GB |
| Safe anonymous host-state guard (KV/recurrent state per slot × slots) | `min(total/3, 3/4 available)` | `min(total/4, 3/4 available)` | **3 GiB** | 32 GiB | no guard (try-reserve errors still apply) |
| DeepSeek prefill chunk | 512 tokens | 128 tokens | **128** | 512 | 512 |
| MiMo2 batched prefill chunk | 64 tokens | 4 tokens | **4** | 64 | 64 |

Notes:

- **12 GB budget examples**: SmolLM2-135M Q4_K_M (~101 MiB file), Qwen2.5-0.5B
  Q4_K_M (~469 MiB) and Qwen3-0.6B Q4_K_M (~378 MiB) load and run comfortably
  on CPU or GPU inside 12 GB; weights stay mmap-backed (file-backed pages are
  reclaimable and not counted as anonymous host state). At ctx 8192 one slot's
  f16 KV is about 96 / 180 / 896 MiB respectively (int8 roughly half: 51 / 96 /
  462 MiB). Use `--kv-type int8`, a smaller `--ctx-size`, or fewer
  `--max-concurrency` slots if multiple slots do not fit the safe host-state
  guard.
- **State caps**: MiniMax-M3 keeps the hard 64 GiB per-slot/32768-token caps but
  also applies the RAM-aware guard. Real geometry is 153,600 bytes/token:
  ctx 8192 ≈ 1.2 GiB, ctx 16K ≈ 2.35 GiB, ctx 32K ≈ 4.69 GiB per slot, so 32K
  is rejected on a 12 GB machine (3 GiB low-memory safe budget) with an
  actionable error before allocating; 8K/16K fit. Muse-Glimmer's f32 KV is
  ~386.8 MB at ctx 512 on the 30B artifact (~6 GiB at 8192), so 12 GB systems
  should use small contexts or GPU hybrid (`--device gpu`).
- **Engram cache** is eagerly `try_reserve_exact`-allocated at load; the
  RAM-aware default keeps it at <= 256 MiB on 12 GB (previously 2 GiB).
- **Expert caches** allocate slots lazily with `try_reserve_exact` /
  `HostSlotCache`; allocation failure disables further inserts or surfaces a
  clean error instead of aborting. Pack builds (`--moe-expert-dir`) and expert
  tiers are constructed only when a CPU/hybrid prefix runner is actually built.
- **Conversion/materialization**: `loki convert` and direct HF loading use the
  same RAM-aware default; `--max-materialize-mib 16384` still works as an
  explicit opt-in for large non-contiguous checkpoints when RAM allows.
  Zero-copy checkpoints (GGUF, SafeTensors contiguous tensors, legacy v3
  zero-copy views) ignore the budget.
- **Multi-slot serve**: `--max-concurrency` multiplies per-slot state; the
  preflight guard checks `state_bytes_per_slot × slots` before constructing
  runners and reports a clear error naming `--max-concurrency` / `--ctx-size`.
- **Fallible allocations**: standard KV cache/scratch, MiMo2 sliding rings and
  Muse-Glimmer KV tables use `try_reserve_exact`; MiniMax/MiMo2/DeepSeek/GLM
  state paths report clean errors instead of aborting on OOM. Mmap weights and
  page cache remain kernel-managed and reclaimable.

## Per-model/backend/quant/mode minimums

Approximate minimums; state values are per slot at `--ctx-size 8192` unless
noted. `--low-memory` is recommended (and automatic at <= 12 GiB).

| Model / quant | Backend / mode | Disk | Host RAM (weights mapping not counted) | VRAM (default budget/plan) | Notes |
|---|---|---|---|---|---|
| SmolLM2-135M Q4_K_M | CPU | ~0.10 GiB | ~0.10 GiB RSS + 180 MiB f16 / 96 MiB int8 KV | 0 | Fits any 8/12 GB system; smoke-test model |
| SmolLM2-135M Q4_K_M | GPU f16 | ~0.10 GiB | ~0.10 GiB + KV | ~0.3 GiB (12 GiB / 8 GiB low-memory budget) | Full GPU fit |
| Qwen2.5-0.5B Q4_K_M | CPU | ~0.46 GiB | ~0.46 GiB + 96 MiB f16 / 51 MiB int8 KV | 0 | Fits any 8/12 GB system |
| Qwen2.5-0.5B Q4_K_M | GPU f16 | ~0.46 GiB | ~0.46 GiB + KV | ~1.2 GiB | Full GPU fit |
| Qwen3-0.6B Q4_K_M | CPU | ~0.38 GiB | ~0.38 GiB + 896 MiB f16 / 462 MiB int8 KV | 0 | Use int8 KV or lower ctx on 8 GB with multiple slots |
| Qwen3-0.6B Q4_K_M | GPU f16 | ~0.38 GiB | ~0.38 GiB + KV | ~1.2 GiB | Full GPU fit |
| Llama-3.2-1B Q4_K_M | CPU/GPU | ~0.75 GiB | ~0.75 GiB + KV | full GPU ~1.5–2 GiB | Fits 12 GB (low-memory caps default budgets) |
| Muse-Glimmer 1.5 30B IQ4_XS | CPU | 15.22 GB | ~1-4 GiB anonymous + f32 KV (386.8 MB at ctx 512; ~6 GiB at 8192) | 0 | Small ctx only on 12 GB; CPU is slow |
| Muse-Glimmer 1.5 30B IQ4_XS | GPU hybrid | 15.22 GB | ~1 GiB + CPU-tail KV | ~12.6 GiB weights at 50/52 layers; 8 GiB budget selects a smaller prefix | 16 GB VRAM recommended; 8 GiB budget fits ~20 layers |
| Qwen4-35B-A3B Q4_K_M / IQ4 | CPU | ~32.9 GB | ~0.5–1 GiB + gated-delta state | 0 | CPU slow; mmap streaming |
| Qwen4-35B-A3B Q4_K_M / IQ4 | GPU hybrid | ~32.9 GB | ~0.5 GiB | 6 GiB dense + expert cache fit in 12 GiB default (8 GiB low-memory) | Routed experts stream via mmap; PLE table zero-copy mmap |
| GLM-5.3-Flash Q4/quant | CPU | ~147 GB | ~0.35 GiB state at 8K + mmap streaming | 0 | Host expert cache 1 GiB low-memory / up to about 70 GiB on 96 GB |
| GLM-5.3-Flash Q4/quant | GPU hybrid | ~147 GB | ~0.35 GiB host cache/state + mmap | dense ~8.82 GiB + aux + 12 GiB default budget; low-memory 8 GiB | Routed experts stream from host LRU/mmap |
| DeepSeek-V4.1-Flash (text) | CPU | 138 GiB + 103 GiB Engram | ~61.3 MiB state at 8K + 256 MiB Engram cache low-memory | 0 | mmap demand paging; `--no-engram` for smallest footprint |
| DeepSeek-V4.1-Flash (text) | GPU hybrid | 138 GiB + 103 GiB Engram | ~61.3 MiB state + 1 GiB expert LRU + 256 MiB Engram low-memory | 6.16 GiB dense + aux/arena within 12 GiB default (8 GiB low-memory) | Engram table gathered from companion mmap |
| MiMo-V2.6-Flash | CPU | ~151.6 GB | KV 27 MiB at ctx 64 / 409 MiB at 8192 (f32) | 0 | mmap streaming |
| MiMo-V2.6-Flash | GPU hybrid | ~151.6 GB | 1 GiB host cache low-memory (up to about 70 GiB on 96 GB) + CPU-tail KV | dense inside 12 GiB default; 8 GiB low-memory; prefill chunk 4 | Routed experts stream into VRAM LRU |
| MiniMax-M3.1-Flash | CPU | ~203.5 GB | state 1.26 GB at 8192 / 4.69 GB at 32K per slot; cache 1 GiB default low-memory (up to about 70 GiB on 96 GB) | 0 | 32K rejected on 12 GB by RAM-aware state guard |

## Examples

```powershell
# 12 GB laptop, CPU small model, low-memory profile explicit
loki --low-memory run smollm2-135m-instruct --prompt "Hi" --max-tokens 32
loki --low-memory run qwen3-0.6b --device cpu --kv-type int8 --ctx-size 4096

# GPU hybrid with conservative defaults (8 GiB VRAM cap, 1 GiB host cache)
loki --low-memory serve glm5-next --port 8080 --max-concurrency 1

# Explicitly raise an expert cache after checking free RAM (warning logged)
loki run deepseek_v41 --device gpu --host-expert-cache-mib 6144

# Conversion/materialization on 12 GB (defaults to 1 GiB; explicit override allowed)
loki convert hf-model -o model.gguf --quant q4_k_m
loki --max-materialize-mib 4096 convert big-gather-model -o model.gguf

# See the computed memory plan in model info / server props
loki info qwen2.5-0.5b-instruct | Select-String -Pattern '"memory"|low_memory|materialize'
curl http://127.0.0.1:8080/props | jq .memory
```

## Remaining limits

- Weights are mmap-backed; total virtual/RSS includes whichever quantized
  pages the OS retains in the reclaimable page cache. Anonymous budgets above
  cover KV/state/caches/scratch only.
- GPU VRAM is budgeted from the per-backend defaults (no wgpu physical-VRAM
  query); `--low-memory` caps the default at 8 GiB, and explicit
  `--vram-budget-mib` should be set for other cards.
- Conversion still needs chunk scratch and output disk space proportional to
  the output model; `--max-materialize-mib` bounds only gathered/materialized
  tensors, not streamed tensor chunks.
- Real-model 12 GB smoke runs are not part of the default automated test suite
  (fixtures use tiny synthetic tensors); budget math and small-model bounds are
  unit/integration tested without multi-GiB allocations.
