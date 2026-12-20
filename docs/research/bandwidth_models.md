# Bandwidth & Feasibility Models (supporting file for `docs/RESEARCH_TRILLION_SCALE.md`)

All numbers below were generated with the calculator below on 2026-12-20 for branch `research/trillion`
(base `f714a73`). Units: GB = 10^9 bytes, GB/s = 10^9 bytes/s, B = 10^9 parameters. The calculator is
reproducible: paste it into any Python 3 and run.

## 1. Hardware inputs and how they were obtained

| Resource | Value used | Evidence |
|---|---:|---|
| RTX 4080 VRAM peak | 716.8 GB/s | GDDR6X 256-bit @ 22.4 Gbps [L67] |
| RTX 4080 VRAM effective | **600 GB/s** (conservative case 400 GB/s) | ~84% of peak for coalesced reads; not benchmarked locally |
| RTX 4080 shader ALU peak | 48.74 TFLOPS FP32 (48.74 FP16 vector; 1:1 on Ada) | [L67] |
| RTX 4080 tensor peak | 194.9 TFLOPS FP16 (FP16 acc), 97.5 TFLOPS FP16→FP32, 389.9 TOPS INT8 | [L67]; **not reachable from Loki's wgpu 0.20 WGSL** [L70–L71] |
| L2 cache | 64 MB | [L67] (prompt said 48 MB — 64 MB is correct for AD103) |
| Host RAM | 96 GiB (2×48 GiB DDR5-6000), measured on this machine | Win32_PhysicalMemory: 2× 51,539,607,552 B @ 6000 MT/s |
| Host RAM effective (optimized kernels) | **55 GB/s** | local 512 MiB memmove copy 56.9 GB/s R+W; 7950X DDR5-6000 max ~68.8 GB/s [L68]; theoretical 96 GB/s |
| Host RAM effective (Loki today) | **20 GB/s** (10–25 GB/s) | implied by `docs/PORTING.md` CPU decode: Qwen3-0.6B Q2_K 42.6 tok/s (~10 GB/s), MXFP4 78.7 tok/s (~25 GB/s) [L72] |
| PCIe 4.0 x16 | 31.5 GB/s theory; **22 GB/s** practical; **4.5 GB/s** Loki mapped ring today | [L67]; `docs/MFLASHKV_WINDOWS.md`: 64 KiB pages 2.8–5.3 GB/s single-thread |
| NVMe (CT1000P3PSSD8 1 TB Gen4) | rated 5.0 GB/s seq read; **1.25 GB/s** 4 KiB random QD256; 4.5 GB/s best-case sequential | `crates/loki-io/README.md`: random 4 KiB read 1,272.6 MiB/s @ QD256, 952.2 @ QD64, 438.4 @ QD16, 56.5 @ QD1; buffered 64 KiB read ~4.0 GB/s [L69] |
| NVMe (Kingston FURY Renegade G5 2 TB, `C:`, PCIe 5.0 x4) — follow-up | **2.49 GiB/s** 4 KiB random read QD256 (64 workers); **2.54 GiB/s** sequential 4 KiB read; **~7.8 GiB/s** 1 MiB read single-thread, **13.7 GiB/s** with 4 threads | `docs/STORAGE_KINGSTON_GEN5.md` (same-session `loki-io` bench + 1 GiB `AlignedFile` harness; single spot runs on system volume) |
| Target | **150 tok/s** → 6.667 ms/token; 1 ms non-weight overhead assumed → **5.667 ms** streaming budget | — |
| Current Loki host-routed MoE overhead | 5–10 ms/token (48-layer model) | `docs/MOE_GPU.md` [L72] |

Fixed overheads not modeled per-layer: kernel launch/sync, attention, RMSNorm, router, sampling, KV store. The
1 ms assumption is generous for a 40–90 layer model in wgpu 0.20; current host-routed MoE is 5–10 ms (already > 6.67 ms).

## 2. Core formulas

**Active weight bytes per token (batch 1, no reuse):**
`B_act = A · b_eff / 8` GB, where `A` = active params (B), `b_eff` = average bits/param of the active weights
(include block/scale overhead and higher-bit non-expert tensors).

**Per-token latency with tier fractions** `h` (VRAM), `c` (host RAM), `d` (NVMe), `h+c+d = 1`:

- CPU-offload mode (RAM experts computed in place on CPU): `t = B_act·(h/BW_vram + c/BW_ram + d/BW_nvme) + t_ovh`
- PCIe-fetch mode (RAM experts copied to GPU): `t = B_act·(h/BW_vram + c/BW_pcie + d/BW_nvme) + t_ovh`

**150 tok/s byte budgets** (5.667 ms streaming): VRAM 600 GB/s → **3.40 GB/token**; RAM 55 GB/s → **0.312 GB/token**;
PCIe 22 GB/s → **0.125 GB/token**; NVMe 1.25 GB/s → **0.0071 GB/token**; NVMe sequential 4.5 GB/s → 0.0255 GB/token.

**NVMe miss tolerance** (fraction `d` of active bytes that may come from NVMe at 150 tok/s):
`d_max = BW_nvme · 0.005667 / B_act` → at B_act = 0.4 GB/token: **1.8%** (random 4 KiB) or 6.4% (sequential ideal);
at 2 GB/token: **0.35%**; at 9.5 GB/token: **0.07%**. NVMe is a cold-start/prefill tier, not a steady-state decode tier.

**Gen5 follow-up (Kingston SFYR2S2T0, `docs/STORAGE_KINGSTON_GEN5.md`):** 4 KiB random read ~2.49 GiB/s
(= 2.67 GB/s) raises the 150 tok/s budget to **~15 MB/token** and miss tolerance to 3.8% at 0.4 GB/token,
**0.75%** at 2 GB/token, **0.16%** at 9.5 GB/token; 1 MiB × 4-thread sequential read 13.7 GiB/s would allow
~83 MB/token in an idealized stream (still ≪ the GBs/token of a 300 GB+ model's active weights). The tables
and calculator above keep the conservative Gen4 constants; Gen5 changes NVMe tiering attractiveness, not the
top-line verdicts.

**Hit-rate solver:** required VRAM traffic share `h` for CPU-offload mode:
`h = (target_time/B_act − 1/BW_ram) / (1/BW_vram − 1/BW_ram)` if `B_act/BW_vram ≤ target_time < B_act/BW_ram`.

**MoE batching / multi-token verification unique-expert factor** (uniform top-k of E experts, K tokens in a round):
`u(K) = (E/k)·(1 − (1 − k/E)^K) / K`. Unique routed-expert bytes grow as `K·u(K)`, not linearly.
Round bytes `B_round = B_ne + B_ex·u(K)·K` where `B_ne = (1−f_ex)·B_act`, `B_ex = f_ex·B_act` (f_ex = routed-expert
share of active bytes). Expected accepted tokens for per-position acceptance p: `T_acc = (1 − p^K)/(1 − p)`.
Throughput = `T_acc / t_round`; bytes per accepted token = `B_round / T_acc`.

**KV traffic term** (adds to bytes/token every step, grows with context L):
`B_kv(L) = L · kv_bytes_per_token` (dense/MLA full attention), reduced to `≈ top-k_selected · entry_bytes` for
DSA/CSA/MSA sparse attention and constant for linear-attention layers (KDA/GDN).

**Compute check:** decode FLOPs/token ≈ `2·A` (+ attention); at 150 tok/s required throughput = `0.3·A(B)` TFLOPS:
A=2B → 0.6 TFLOPS; A=8B → 2.4 TFLOPS; A=32B → 9.6 TFLOPS; A=104B → 31.2 TFLOPS. RTX 4080 f32 shader peak is
48.7 TFLOPS; a realistic WGSL matvec/GEMV at batch 1 achieves ~10–25% of peak (5–12 TFLOPS) and is memory-bound
(arithmetic intensity ≤ 8–16 FLOPs/byte for 1–2 bit weights). CPU AVX2 f32 peak on 7950X ≈ 2.3–2.8 TFLOPS.
Single-stream decode at ≤13B active is memory-bound on both CPU and GPU; compute becomes binding for large-K
verification (K× unique experts) or large batch if kernels are not tiled.

## 3. Max active parameters (B) for 150 tok/s, single stream, R=1, 1 ms overhead

RAM experts computed on CPU (BW_ram 55 GB/s, BW_vram 600 GB/s):

| VRAM traffic hit h | Q4_K_M 4.5b | MXFP4 4.25b | Q2_K 2.625b | IQ2_XXS 2.06b | IQ1_M 1.75b | IQ1_S 1.56b | Q1_0 1.125b |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | 6.04 | 6.40 | 10.36 | 13.19 | 15.54 | 17.41 | 24.18 |
| 95% | 4.04 | 4.28 | 6.93 | 8.82 | 10.39 | 11.64 | 16.17 |
| 90% | 3.04 | 3.21 | 5.20 | 6.62 | 7.81 | 8.74 | 12.14 |
| 80% | 2.03 | 2.15 | 3.48 | 4.42 | 5.21 | 5.84 | 8.11 |
| 70% | 1.52 | 1.61 | 2.61 | 3.32 | 3.91 | 4.38 | 6.09 |
| 50% | 1.02 | 1.07 | 1.74 | 2.21 | 2.61 | 2.92 | 4.06 |
| 30% | 0.76 | 0.81 | 1.31 | 1.66 | 1.96 | 2.19 | 3.05 |
| 0% | 0.55 | 0.59 | 0.95 | 1.21 | 1.42 | 1.60 | 2.22 |

RAM experts fetched to GPU over PCIe (BW_pcie 22 GB/s):

| VRAM traffic hit h | Q4_K_M 4.5b | MXFP4 4.25b | Q2_K 2.625b | IQ2_XXS 2.06b | IQ1_M 1.75b | IQ1_S 1.56b | Q1_0 1.125b |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | 6.04 | 6.40 | 10.36 | 13.19 | 15.54 | 17.41 | 24.18 |
| 95% | 2.61 | 2.77 | 4.48 | 5.70 | 6.72 | 7.52 | 10.45 |
| 90% | 1.67 | 1.76 | 2.86 | 3.64 | 4.28 | 4.80 | 6.67 |
| 80% | 0.97 | 1.02 | 1.66 | 2.11 | 2.49 | 2.78 | 3.87 |
| 70% | 0.68 | 0.72 | 1.17 | 1.48 | 1.75 | 1.96 | 2.72 |
| 50% | 0.43 | 0.45 | 0.73 | 0.93 | 1.10 | 1.23 | 1.71 |
| 0% | 0.22 | 0.23 | 0.38 | 0.48 | 0.57 | 0.64 | 0.89 |

**Reading.** Hitting 150 tok/s needs either a tiny active set (≤~1.2B at 2-bit if streamed from RAM) or very high
VRAM traffic share (≥90% at 2-bit, i.e. active ≤~6.6–8.7B). CPU-side execution of RAM-resident experts is ~2.5× more
efficient than copying them over PCIe first. Q4-class weights require active ≤6B even at 100% VRAM residency.

## 4. Worked model/config table

Computed with the calculator (1 ms overhead; VRAM 600 GB/s; RAM 55 GB/s; PCIe 22 GB/s; "5% VRAM" = 16 GB cache on a
~200–600 GB model; "Loki today" = 20 GB/s all-RAM). `b/param` for GGUF entries is the file-average bits/parameter
(from published file sizes), which correctly includes higher-bit non-expert tensors.

| Model / config | Total B | Active B | Avg b/param | Weight GB | Active GB/tok | VRAM-only ceiling tok/s | All RAM 55 GB/s | 5% VRAM + 95% RAM-CPU | 5% VRAM + 95% PCIe | Loki today (20 GB/s) | FLOPs @150 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense 1T F16 | 1000 | 1000 | 16.0 | 2000 | 2000 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 300 TFLOPS |
| Dense 1T 4-bit | 1000 | 1000 | 4.5 | 562.5 | 562.5 | 1.1 | 0.1 | 0.1 | 0.0 | 0.0 | 300 TFLOPS |
| Dense 1T 1-bit | 1000 | 1000 | 1.125 | 140.6 | 140.6 | 4.2 | 0.4 | 0.4 | 0.2 | 0.1 | 300 TFLOPS |
| **Hypothetical 1T-A0.5B, 1.58b** | 1000 | 0.5 | 1.58 | 197.5 | 0.10 | 860 | 358 | 368 | 190 | 168 | 0.15 |
| **Hypothetical 1T-A2B, 1.56b (IQ1_S)** | 1000 | 2.0 | 1.5625 | 195.3 | 0.39 | 606 | 123 | 128 | 56 | 49 | 0.60 |
| **Hypothetical 1T-A2B, 2.06b (IQ2_XXS)** | 1000 | 2.0 | 2.0625 | 257.8 | 0.52 | 538 | 96 | 100 | 43 | 37 | 0.60 |
| **Hypothetical 1T-A8B, 2.06b** | 1000 | 8.0 | 2.0625 | 257.8 | 2.06 | 225 | 26 | 27 | 11 | 10 | 2.40 |
| **Hypothetical 1T-A8B, 4.5b** | 1000 | 8.0 | 4.5 | 562.5 | 4.50 | 118 | 12 | 13 | 5 | 4 | 2.40 |
| Hypothetical 1T-A16B, 2.06b | 1000 | 16.0 | 2.0625 | 257.8 | 4.12 | 127 | 13 | 14 | 6 | 5 | 4.80 |
| Kimi K2/K2.5 1.04T-A32.6B, UD-IQ1_M (2.34 b/p) | 1040 | 32.6 | 2.34 | 304.2 | 9.54 | **59** | 5.7 | 6.0 | 2.4 | 2.1 | 9.78 |
| Kimi K2/K2.5 1.04T-A32.6B, UD-Q2_K_XL (2.95 b/p) | 1040 | 32.6 | 2.95 | 383.5 | 12.02 | **48** | 4.6 | 4.8 | 1.9 | 1.7 | 9.78 |
| Kimi K2/K2.5 1.04T-A32.6B, Q4_K_M (4.78 b/p) | 1040 | 32.6 | 4.78 | 621.4 | 19.48 | **30** | 2.8 | 2.9 | 1.2 | 1.0 | 9.78 |
| Kimi K3 2.78T-A104B, MXFP4/MXFP8 (≈4.5b) | 2780 | 104 | 4.5 | 1564 | 58.5 | 10 | 0.9 | 1.0 | 0.4 | 0.3 | 31.2 |
| DeepSeek-V3/R1/V3.2 671B-A37B, UD-IQ1_M (1.88 b/p) | 671 | 37 | 1.88 | 157.7 | 8.70 | **65** | 6.3 | 6.6 | 2.7 | 2.3 | 11.1 |
| DeepSeek-V3/R1 671B-A37B, UD-Q2_K_XL (2.53 b/p) | 671 | 37 | 2.53 | 212.2 | 11.70 | 49 | 4.7 | 4.9 | 2.0 | 1.7 | 11.1 |
| DeepSeek-V4-Flash 284B-A13B (≈2.5b) | 284 | 13 | 2.5 | 88.8 | 4.06 | 129 | 13.4 | 14.0 | 5.7 | 4.9 | 3.90 |
| DeepSeek-V4-Pro 1.6T-A49B (≈4.8b) | 1600 | 49 | 4.8 | 960 | 29.4 | 20 | 1.9 | 2.0 | 0.8 | 0.7 | 14.7 |
| DeepSeek-V4.1-Flash 552B-A16B decode (≈4.6b) | 552 | 16 | 4.6 | 317 | 9.20 | 61 | 5.9 | 6.2 | 2.5 | 2.2 | 4.80 |
| GLM-5.3-Flash 320B-A18B FP8 (8b) | 320 | 18 | 8.0 | 320 | 18.0 | 32 | 3.0 | 3.2 | 1.3 | 1.1 | 5.40 |
| GLM-5.3-Flash 320B-A18B Q4_K_M (4.5b est.) | 320 | 18 | 4.5 | 180 | 10.1 | 56 | 5.4 | 5.7 | 2.3 | 2.0 | 5.40 |
| MiMo-V2.6-Flash 309B-A15B MXFP4+dense (4.6b) | 309 | 15 | 4.6 | 178 | 8.62 | 65 | 6.3 | 6.6 | 2.7 | 2.3 | 4.50 |
| MiniMax-M3.1-Flash 428B-A23B NVFP4/MXFP8 (4.8b) | 428 | 23 | 4.8 | 257 | 13.8 | 42 | 4.0 | 4.2 | 1.7 | 1.4 | 6.90 |
| Ling-1T 1T-A51B (≈2.5b est.) | 1000 | 51 | 2.5 | 312 | 15.9 | 36 | 3.4 | 3.6 | 1.4 | 1.3 | 15.3 |
| Qwen3-235B-A22B Q4_K_M (4.87 b/p) | 235 | 22 | 4.87 | 143 | 13.4 | 43 | 4.1 | 4.3 | 1.7 | 1.5 | 6.60 |
| gpt-oss-120b 117B-A5.1B MXFP4 (4.46 b/p) | 117 | 5.1 | 4.46 | 65.2 | 2.84 | **174** | 19.0 | 19.9 | 8.1 | 7.0 | 1.53 |
| Qwen3-30B-A3B 30.5B-A3.3B Q4_K_M (4.87 b/p) | 30.5 | 3.3 | 4.87 | 18.6 | 2.01 | 230 | 26.6 | 27.9 | 11.4 | 9.9 | 0.99 |
| **Qwen4-35B-A3B ~35B-A3.3B Q4_K_M (4.7b)** | 35 | 3.3 | 4.7 | 20.6 | 1.94 | **236** | 27.6 | 28.9 | 11.8 | 10.2 | 0.99 |
| Qwen4-35B-A3B ~35B-A3.3B Q2_K (3.4b avg) | 35 | 3.3 | 3.4 | 14.9 | 1.40 | 300 | 37.7 | 39.5 | 16.2 | 14.1 | 0.99 |

Notes. (a) "VRAM-only ceiling" assumes the *entire active set per token* is resident in 16 GB VRAM — physically impossible
for models whose active set exceeds ~14 GB or whose total weights don't fit; it is an upper bound. (b) For Qwen4-35B-A3B the
20.5B PLE n-gram table (IQ4_NL, ~11.5 GB) is lookup-only and contributes negligible bytes/token (a few rows), so it is excluded
from active bytes; it still consumes RAM/VRAM if cached. (c) Real GGUF bpw numbers for Qwen4 Q4_K_M/Q2_K are file averages;
active bytes assume the active slice matches the file-average mix, which overstates expert bits slightly and understates dense
bits — acceptable at 2-digit precision. (d) For Kimi K2 IQ1_M/Q2_K_XL/Q4_K_M the file sizes (304.8/383.6/621.3 GB) are
**[S]** secondary (vramglass), while MXFP4/NVFP4 numbers are derived from format definitions + published checkpoints.
(e) Published reality checks: Kimi K2 Thinking UD-Q3_K_XL on i9-13900KS + 128 GB DDR5-4800 + RTX 4090 → 0.42 tok/s [L40];
KTransformers Kimi K2 Q4_K_M on ~600 GB server DRAM + AMX Xeon → ~10–14 tok/s [L41]; gpt-oss-120b MXFP4 on a similar
desktop → 25.5 tok/s [L40] (model predicts ~20–25 tok/s with ~20–25% VRAM hit).

## 5. Required VRAM traffic-hit rate h for 150 tok/s (CPU-offload 55 GB/s; 1 ms overhead)

| Config | Active GB/token | VRAM-only ceiling tok/s | h needed, CPU-offload | h needed, PCIe-fetch 22 GB/s |
|---|---:|---:|---:|---:|
| 1T-A0.5B 1.58b | 0.10 | 860 | 0% (RAM alone) | 0% |
| 1T-A2B 1.5625b | 0.39 | 606 | **22.3%** | 70.7% |
| 1T-A2B 2.0625b | 0.52 | 538 | **43.5%** | 78.7% |
| 1T-A8B 2.0625b | 2.06 | 225 | **93.5%** | 97.5% |
| 1T-A8B 4.5b | 4.50 | 118 | impossible even at 100% VRAM | impossible |
| Kimi K2 IQ1_M 2.34b (32.6B act) | 9.54 | 59 | impossible even at 100% VRAM | impossible |
| Kimi K2 Q4_K_M 4.78b | 19.48 | 30 | impossible | impossible |
| DeepSeek-V3 IQ1_M (37B act) | 8.70 | 65 | impossible | impossible |
| DeepSeek-V4.1-Flash (16B act, 4.6b) | 9.20 | 61 | impossible | impossible |
| Qwen4-35B-A3B (3.3B act, 4.7b) | 1.94 | 236 | **92.4%** (R=1) | 97.1% |
| gpt-oss-120b (5.1B act, 4.46b) | 2.84 | 174 | 98.0% | 99.3% |
| Qwen3-30B-A3B (3.3B act, 4.87b) | 2.01 | 230 | 93.0% | 97.4% |

The "impossible" rows mean the active bytes per token exceed 3.4 GB, so even an infinitely fast cache hierarchy with
all active weights in VRAM cannot reach 150 tok/s (before overhead). Only sub-13B-active 2-bit models can, and at
4.5 bits only sub-6B-active models.

## 6. Multi-token verification / speculation with MoE

Unique-expert factor `u(K)` (uniform routing):

| K | E=384, k=8 | E=256, k=8 | E=128, k=4 |
|---:|---:|---:|---:|
| 1 | 1.000 | 1.000 | 1.000 |
| 2 | 0.990 | 0.984 | 0.984 |
| 4 | 0.969 | 0.953 | 0.953 |
| 8 | 0.930 | 0.895 | 0.895 |
| 16 | 0.858 | 0.795 | 0.795 |
| 32 | 0.735 | 0.637 | 0.637 |
| 64 | 0.556 | 0.430 | 0.430 |

Round analysis for a Kimi-K2-like mix (E=384, k=8, f_ex=0.65, 8B active, 2.34 b/p, K=8, RAM 55 GB/s, h=0):
baseline R=1 = 15.9 tok/s.

| acceptance p | E[accepted tokens] | bytes / accepted token (vs R=1) | tok/s | speedup |
|---:|---:|---:|---:|---:|
| 1.00 | 8.00 | 0.648× | 35.9 | 1.56× |
| 0.95 | 6.73 | 0.770× | 30.2 | 1.32× |
| 0.90 | 5.70 | 0.911× | 25.6 | 1.11× |
| 0.85 | 4.85 | 1.069× | 21.8 | 0.95× |
| 0.80 | 4.16 | 1.246× | 18.7 | 0.81× |

For a Qwen4-35B-A3B-like mix (E=256, k=8, f_ex=0.30 — attention/GDN/head/shared are 70% of active bytes, so K tokens
reuse most of the read), K=4, h=0.4: R=1 baseline 42.7 tok/s; p=1.0 → 92.2 tok/s (2.16×); p=0.9 → 79.2 (1.86×);
p=0.8 → 68.0 (1.59×); p=0.7 → 58.4 (1.37×).

**Conclusion.** Multi-token verification is not a generic "R× bandwidth multiplier" for MoE. It multiplies only the
non-expert bytes and the *shared* routed-expert bytes; unique expert bytes scale as K·u(K). For routed-expert-dominated
trillion MoE (f_ex ≈ 0.65–0.9), break-even requires per-position acceptance ≳ 87–93% (higher for uniform routing and
larger E); it pays reliably only with high-acceptance drafts (MTP/DFlash/DSpark on repetitive/structured output),
cache-resident hot experts, or cost-aware draft selection that picks co-activated experts [L55–L58]. For models where
non-expert active bytes dominate (Qwen4-A3B class, f_ex ≈ 0.30), gains are 1.4–2.2× at realistic acceptance.

## 7. KV-cache traffic term (why attention architecture matters for 150 tok/s)

KV bytes read per token ≈ `L · kv_bytes_per_token` for full attention; sparse/linear attention changes the constant.

| Model (attention) | KV bytes/token BF16 | Read at 8K ctx | at 32K ctx | at 128K ctx | Time at 32K @600 GB/s |
|---|---:|---:|---:|---:|---:|
| Kimi K2/K2.5 MLA (61 layers, latent 512+64) | 70.3 KB (68.6 KiB) | 0.58 GB | 2.30 GB | 9.21 GB | **3.84 ms** |
| DeepSeek-V3/V3.2 MLA (61 layers) | 70.3 KB (68.6 KiB) | 0.58 GB | 2.30 GB | 9.21 GB | 3.84 ms |
| Qwen4-35B-A3B (10 full-attn layers, 2 KV heads × 256) | 20 KiB + ~60 MiB state | 0.17 GB | 0.67 GB | 2.68 GB | 1.12 ms |
| MiMo-V2.6-Flash (9 global + 39 SWA-128) | ~22.5 KiB (global) | 0.19 GB | 0.76 GB | 3.02 GB | 1.26 ms |
| Kimi K3 (24 Gated MLA + 69 KDA) | ~27 KiB + states | 0.23 GB | 0.91 GB | 3.62 GB | 1.51 ms |
| DeepSeek-V4.1-Flash (CSA2 + FP4 KV, 890 B/token global) | 890 B | 0.007 GB | 0.029 GB | 0.117 GB | 0.05 ms |

(Read = context length × KV bytes/token, decimal GB. Per-model KV constants for Qwen4, MiMo, Kimi K3 are derived from
published layer/head shapes [L66] — secondary arithmetic — and count only the growing attention cache, not fixed
linear-attention state, which is read every token: Qwen4's ~60 MiB of GDN state alone costs ~0.1 ms at 600 GB/s.)

At 150 tok/s the total VRAM budget is 3.4 GB/token; a 32K-context Kimi-K2/K2.5 MLA cache in BF16 alone would consume
2.30 GB/token (**68% of budget**) before reading a single weight, and 128K context would exceed the budget entirely
(9.2 GB/token → ≤65 tok/s from KV reads alone even with weights free). FP8 KV halves it; compressed/sparse attention
(CSA2: 890 B/token, 79× smaller than K2 MLA) removes the problem. Long-context 150 tok/s requires quantized +
sparse/linear attention, not just small weights.

## 8. Concurrency/batching note

With B concurrent sequences, unique routed-expert bytes per round scale by `B·u(B)` (e.g. E=384,k=8: 4.5% saving at
B=8, 17% at B=32, 44% at B=64) unless hot-expert cache hits concentrate traffic. Aggregate throughput improves mostly
because non-expert weights (attention/router/shared/head) are shared across rows and GPU utilization rises, not because
trillion-scale expert bytes amortize much. **150 tok/s aggregate across 8–32 users is a different (easier) target than
150 tok/s single-stream latency**; batched latency per user is aggregate/B. For 1T-A32B models even aggregate 150 tok/s
is out of reach on this rig (~17% dedupe at B=32 still needs >1 TB/s of DRAM-class bandwidth).

## 9. Calculator source (copy into `trillion_calc.py` and run)

```python
#!/usr/bin/env python3
"""Trillion-scale feasibility calculator (matches tables above)."""
from math import log

BW_VRAM = 600.0; BW_RAM = 55.0; BW_RAM_LOKI = 20.0; BW_PCIE = 22.0; BW_PCIE_LOKI = 4.5
BW_NVME = 1.25; BW_NVME_SEQ = 4.5; TARGET_TPS = 150.0; T_OK_MS = 1000.0 / TARGET_TPS; OVERHEAD_MS = 1.0

def t_ms_total(b_act_gb, h=0.0, mode="cpu", bw_v=BW_VRAM, bw_ram=BW_RAM, bw_pcie=BW_PCIE, overhead=OVERHEAD_MS):
    rem = 1.0 - h
    if mode == "cpu":
        sec = h * b_act_gb / bw_v + rem * b_act_gb / bw_ram
    elif mode == "pcie":
        sec = h * b_act_gb / bw_v + rem * b_act_gb / bw_pcie
    return sec * 1000.0 + overhead

def tps(b_act_gb, h=0.0, mode="cpu", **kw):
    return 1000.0 / t_ms_total(b_act_gb, h, mode, **kw)

def max_active_for_target(bpw, h=0.0, mode="cpu", overhead=OVERHEAD_MS):
    """Max active params (B) hitting 150 tok/s."""
    budget_s = (T_OK_MS - overhead) / 1000.0
    sec_per_gb = h / BW_VRAM + (1 - h) / (BW_RAM if mode == "cpu" else BW_PCIE)
    return (budget_s / sec_per_gb) / (bpw / 8.0)

def u_unique(K, E, k):
    """Unique routed-expert params for K tokens / (K * per-token routed params), uniform top-k of E."""
    return (E / k) * (1.0 - (1.0 - k / E) ** K) / K

def round_analysis(A_b, bpw, E, k, f_ex, K, p, h=0.0, mode="cpu"):
    """Speculative verification round of K positions, per-position acceptance p."""
    b_tok = A_b * bpw / 8.0
    b_round = b_tok * (1 - f_ex) + b_tok * f_ex * u_unique(K, E, k) * K
    t_acc = (1 - p ** K) / (1 - p) if p < 1 else K
    sec = h * b_round / BW_VRAM + (1 - h) * b_round / (BW_RAM if mode == "cpu" else BW_PCIE)
    t_round_ms = sec * 1000.0 + 2 * OVERHEAD_MS
    return dict(u=u_unique(K, E, k), b_round=b_round, t_acc=t_acc, tps=t_acc * 1000.0 / t_round_ms,
                bytes_per_token=b_round / t_acc)

def required_h(b_act_gb, mode="cpu", overhead=OVERHEAD_MS):
    """VRAM traffic share h needed for 150 tok/s; None if impossible."""
    budget_s = (T_OK_MS - overhead) / 1000.0
    if b_act_gb / BW_VRAM > budget_s:
        return None
    bw_x = BW_RAM if mode == "cpu" else BW_PCIE
    if b_act_gb / bw_x <= budget_s:
        return 0.0
    return (budget_s / b_act_gb - 1.0 / bw_x) / (1.0 / BW_VRAM - 1.0 / bw_x)

if __name__ == "__main__":
    for b in (4.5, 4.25, 2.625, 2.0625, 1.75, 1.5625, 1.125):
        print(b, "A_max by h:",
              {f"{int(h*100)}%": round(max_active_for_target(b, h, "cpu"), 2) for h in (1, .9, .7, .5, 0)})
    kimi = 32.6 * 2.34 / 8.0
    print("Kimi K2 IQ1_M active GB/token:", round(kimi, 2), "VRAM ceiling tok/s:", round(tps(kimi, 1.0)),
          "h needed:", required_h(kimi))
    for p in (1.0, 0.95, 0.9, 0.85, 0.8):
        r = round_analysis(8.0, 2.34, 384, 8, 0.65, 8, p)
        print("K=8 p=", p, round(r["t_acc"], 2), round(r["bytes_per_token"], 2), round(r["tps"], 1))
```
