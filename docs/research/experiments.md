# Experimental Roadmap & Ladder for Loki (supporting file for `docs/RESEARCH_TRILLION_SCALE.md`)

Branch `research/trillion` (base `f714a73`, 2026-12-20). No engine code is changed by this branch; every
experiment below is a proposal with explicit metrics, acceptance criteria, dependencies, and honest labels.
Where an experiment depends on Phase 2B-1, note that on master `f714a73` the 2B-1 artifacts (`src/synth_moe.rs`,
`src/moe_perf.rs`, `src/moe_upload.rs`, `examples/moe_cache_bench.rs`, faster raw kernels) do **not** exist yet;
they live on `feat/moe-2b1` (`711ca58` + work-in-progress in `E:\loki-wt-moe-2b`). Step 0 is to merge/land 2B-1
or cherry-pick its bench + instrumentation; do not edit `E:\loki-wt-moe-2b`.

All local numbers referenced here are from `docs/` on master: Phase 1/2A host-routed MoE sync ≈ 5–10 ms/token for
48 layers; dense Qwen2.5-0.5B GPU f16 ≈ 232–240 tok/s; 6-slot dense batching ≈ 916–947 tok/s aggregate; prompt-lookup
speculation 224→423 tok/s on repetitive chat (K=8: 2.19×); CPU quant decode Qwen3-0.6B Q2_K 42.6 / IQ4_XS 52.6 /
Qwen2.5-0.5B MXFP4 78.7 tok/s; `loki-io` 4 KiB random QD256 1272.6 MiB/s; page-cache mapped upload 64 KiB 2.8–5.3 GB/s;
CPU MoE synthetic tiny fixture 2314 tok/s decode (not representative).

---

## 0. Guiding hypotheses (falsifiable)

- **H1 (overhead):** For models whose active bytes fit in VRAM, current Loki is sync/dispatch-bound, not
  bandwidth-bound. Removing per-layer host readback (device-side routing + single-submit fast path) raises synthetic
  fully-resident MoE throughput by ≥3× and brings per-token overhead from 5–10 ms to ≤1 ms.
- **H2 (effective bandwidth):** Loki's CPU quant kernels realize only ~10–25 GB/s of effective host-RAM bandwidth
  (vs 55–69 GB/s achievable), and its MoE raw GPU kernels are unbenchmarked correctness-first f32 loops (dense f16
  GPU reaches ~235 GB/s effective, ~33% of VRAM peak); optimized raw kernels + tiling can reach ≥60% of the
  hardware ceiling on synthetic fixtures (≥360 GB/s VRAM, ≥35–45 GB/s DDR5).
- **H3 (tier choice):** For expert weights in host RAM, executing them in place on the CPU (no PCIe copy) is
  2–3× faster than uploading them to the GPU over host-mediated PCIe. Hybrid split (GPU dense/attention/hot
  experts + CPU cold experts) is the right architecture for 300B+ models on this rig.
- **H4 (locality):** Traffic-weighted expert hit rate into a 12–16 GB VRAM hot set for real 300B–1T MoE models
  is high enough on chat/agent traces (≥50–80%) that a pinned hot set + LFU/LRU hybrid materially reduces bytes/token,
  and is measurable (not assumed).
- **H5 (speculation):** Multi-token verification using a model's built-in MTP/DFlash/DSpark drafter or a small draft
  yields ≥1.5× tokens/s on 35B-A3B-class models at ≥70% acceptance, but <1.2× on routed-expert-dominated
  1T-A32B+ models unless acceptance ≳90% or active experts co-activate; unique-expert growth `u(K)` is measurable.
- **H6 (150 tok/s reach):** 150 tok/s single-stream is achievable first on synthetic small-active fixtures
  (≤3.4 GB active/token 2-bit weights, fully resident), then on Qwen4-35B-A3B class with hybrid + MTP, and is
  **not** achievable for any public 1T-total model in 2026 on this rig (best possible ~5–10 tok/s).

---

## 1. Experiment ladder

### Step 0 (weeks 0–1): prerequisites and fact-finding
- Land/merge 2B-1 (bench + perf counters + faster raw kernels + upload ring) from `feat/moe-2b1` after its audit fixes.
- When downloads appear, inspect each target file without loading into RAM-heavy engines: format (GGUF vs safetensors vs
  custom runtime artifact), GGUF metadata, tensor types histogram, expert layout, shared experts, router type (softmax/sigmoid/
  grouped), attention (MLA/GQA/DSA/CSA/KDA/GDN), MTP/draft heads, vision towers, tokenizer, tied embeddings.
- Record a **Target dossier** table: total/active params, per-token active bytes at the file's quant, total file size,
  bytes/token with 4/8-bit dense, KV bytes/token, whether file fits in 96 GiB host RAM (likely only Qwen4-35B-A3B does at
  33 GB Q4_K_M; MiMo-V2.6-Flash ≈161 GB, MiniMax-M3.1-Flash ≈252 GB, GLM-5.3-Flash FP8 ≈320 GB, DeepSeek-V4.1-Flash ≳300 GB
  do not).
- **Acceptance:** dossier complete for every downloaded model; no format/arch support claimed before it loads and
  produces verified greedy output.

### E1 (weeks 1–3): Baseline effective-bandwidth and stage-split on synthetic MoE (depends: Step 0)
- Use `moe_cache_bench` presets `tiny`/`mid`/(new) `trillion_tiny_active` on synthetic fixtures, plus existing synthetic
  MoE fixtures. Add a fixture generator mode **without changing bit-exact tests**: `SyntheticMoeSpec` already supports mixed
  expert types; extend presets only in the bench tool (feature `fixtures`).
- New preset **`wide_sparse_tiny`**: 32 layers, 256 experts, top-2 (active expert fraction 2/256 = 0.78%), hidden 512,
  expert width 128, mixed raw Q4_K/Q6_K and Q2_K/Q3_K (once E3 lands); keyspace 8192, slot ≈ tens of KiB so the entire
  keyspace fits a synthetic 2–8 GB VRAM cache; vary `--cache-frac` 100/50/25/10/5%; decode 64 tokens, S=1 and S=6.
- **Metrics:** ms/token split into host_router_sync / host_plan / pack-copy / upload-submit / ffn-submit / GPU wait;
  cache hits/misses/evictions; `uploaded_bytes/token`; effective GB/s = active bytes/token ÷ (ms/token − sync); tokens/s.
- **Acceptance:** stage split reproducible within ±20% across 3 runs; measured effective VRAM GB/s reported for raw
  kernels at 100% cache hit (expect far below 600 GB/s before 2B-2); baseline table committed to `docs/research/` or
  `docs/MOE_GPU.md` as synthetic-labeled.

### E2 (weeks 3–8): Device-side routing + fully-resident fast path (2B-2) and 150 tok/s synthetic proof
- Implement the 2B-2 blueprint: layer-aligned complete cache, `moe_route.wgsl`, `moe_*_dev` kernels, single encoder per
  token/day with `--moe-fast-path auto`.
- Then build the **"trillion envelope" synthetic benchmark** (bench only): a small-parameter synthetic MoE whose
  *active bytes/token* can be dialed to 0.1 / 0.5 / 1.0 / 2.0 / 3.4 / 4.5 GB by scaling expert count/layers/width, with
  raw low-bit experts resident in a large synthetic pool. Measure tok/s vs active bytes/token on the RTX 4080.
- **Metrics:** ms/token, sync count (target ≤1 submit + 1 logits readback), effective GB/s, tokens/s at each active-byte point.
- **Acceptance (M0):** ≥150 tok/s single-stream on a fully-resident synthetic fixture with active bytes ≤3.4 GB/token
  and ≥60% of 600 GB/s effective streaming; overhead ≤1 ms/token; bit-exact cache invariance and legacy tests unchanged.

### E3 (weeks 4–10): Ultra-low-bit raw WGSL expert types (GPU) + CPU kernel parity
- Add raw GGML expert slots + decode kernels for the highest-value types: **Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S,
  IQ1_M, TQ1_0/TQ2_0 (ternary), Q1_0/Q2_0/PTQ1_0, MXFP4, NVFP4** (CPU already supports all 34 types; GPU raw currently
  Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0 only). Reuse the 8-rows×32-lanes×8-values mapping from 2B-1; keep parity tests and
  calibrated bounds per type; document bits/value and row alignment (IQ/TQ block sizes differ).
- **Metrics:** CPU↔GPU max diff per type (existing bound style: prefill ≤1e-2, decode ≤1.5e-2, greedy floor ≥5/6 with
  near-tie rule); effective GB/s per type at synthetic resident decode; instructions/weight estimate vs f16.
- **Acceptance (M0.5):** at least Q2_K + IQ2_XXS + MXFP4 raw kernels pass parity and reach ≥45% of 600 GB/s in the synthetic
  resident bench at batch 1; cache-invariance bit-exact across 1-slot/top-k caches.

### E4 (weeks 6–14): Hybrid CPU+GPU expert execution for 35B-A3B-class (in-place CPU experts, no PCIe copies)
- Architecture: GPU holds attention/router/shared/dense + hot routed experts; cold routed experts remain in host RAM
  (mmap) and are computed in place by CPU kernels; only hidden activations cross PCIe (KiB-scale, not MiB-scale).
- CPU work: AVX2 fused gate+up expert decode already exists; add AVX-512/VNNI paths (7950X Zen 4 supports AVX-512
  including VNNI/BF16; current Loki CPU SIMD is AVX2+FMA only), multi-token quant row-reuse for verify (currently exact
  per-row re-reads for MoE), and a real-arch path for Qwen4-35B-A3B (GDN + QSA + shared expert + gated residual + PLE).
- **Metrics:** tok/s single-stream and 4-slot; CPU effective GB/s (target 35–45 GB/s on 7950X); GPU effective GB/s;
  PCIe bytes/token (target ≤ a few MiB, i.e., zero expert weight copies); greedy parity vs CPU oracle.
- **Acceptance (M1):** Qwen4-35B-A3B Q4_K_M (32.9 GB + 1.09 GB MTP, fits in 96 GiB RAM): ≥60 tok/s single-stream without
  speculation; ≥100 tok/s with MTP; no regression vs CPU oracle; honest synthetic/real labels. (Bandwidth model: h≈0.4 →
  42.7 tok/s R=1, ×1.86 with MTP p=0.9 → ~79 tok/s; h≈0.6–0.75 or Q2_K pushes 110–190 tok/s; treat 60/100 as floor targets.)

### E5 (weeks 8–16): Expert traces and hot-set policy (LRU vs LFU vs pinned vs layer-pinned)
- Instrument per-(layer, expert) activation counts and VRAM-cache hit/miss traces on real target models (Qwen4-35B-A3B
  first; 300B+ models when accessible) across chat, coding, and long-document prompts, at several cache capacities
  (2/4/8/12 GB). Compare LRU, LFU, static hot pinning (profile top experts per layer), hybrid (pinned layers + LRU), and
  the 2C layer-pinned partial fast path.
- **Metrics:** traffic-weighted hit rate h (fraction of active expert bytes served from VRAM), per-layer hit curves, hot-set
  overlap across prompts, tok/s.
- **Acceptance (M1.5):** ≥10 percentage-point traffic-hit gain over LRU at 12 GB on at least one real workload; measured h
  fed into the calculator; trace-derived recommendation documented. If h < 40% on real traces, record that H4 is false for
  that model/workload.

### E6 (weeks 10–18): Multi-token verification with weight reuse (MTP/DFlash/DSpark, cost-aware drafts)
- Implement built-in MTP/DFlash/DSpark-style draft heads as a drafter interface (models ship them: Qwen4 MTP layer;
  GLM-5.3-Flash MTP; MiMo-V2.6 MTP + 5-layer DFlash; MiniMax-M3.1-Flash DSpark; DeepSeek-V4.1-Flash DSpark), plus existing
  prompt-lookup and draft-GGUF modes.
- Kernel work: multi-pair dev/batch kernels that decode each unique expert's weights once and apply them to all K rows routed
  to it (dedupe experts within the verification round); cost-aware draft selection (prefer drafts reusing currently active /
  resident experts, EcoSpec-style).
- **Metrics:** acceptance per position p, unique-expert growth u(K) vs uniform-routing prediction, bytes per accepted token
  (normalized), tok/s speedup over R=1, greedy equivalence.
- **Acceptance:** ≥1.5× tok/s on Qwen4-35B-A3B class at p ≥ 0.7; measured break-even acceptance on a 300B–1T-class model;
  document whether draft heads are quality-lossless for greedy verification (they are exact for greedy if verified against
  the target's logits).

### E7 (weeks 12–20): NVMe expert tier — cold-start, prefill, long-tail only
- Use `loki-io` + existing `page_cache` overlapped pipeline to back cold experts and prefill; prefetch only on high-confidence
  prediction (SpecPrefetch-style) and never in the steady-state decode hot path unless hit rate is very high.
- **Metrics:** NVMe bytes/token share d in steady state (must be <1% for 150 tok/s at 2-bit small-active; <0.35% at 2 GB/tok),
  prefill tok/s, cold first-token latency, stalls.
- **Acceptance:** zero steady-state regression when resident; measurable benefit for cold models (e.g., 300B+ MXFP4 with
  160–250 GB files that exceed 96 GiB RAM); documented as a cold-start/prefill tier, not a 150 tok/s decode mechanism.

### E8 (weeks 14–24): Real-arch adapters and real-model benchmark matrix
- Priority order by feasibility: **(1) Qwen4-35B-A3B** (fits RAM at Q4_K_M/Q2_K; 3B active; GGUF exists; hybrid attention
  + PLE + MTP + shared expert + gated residual + vision tower optional); **(2) MiMo-V2.6-Flash** (309B/15B, MXFP4 experts
  natively — raw MXFP4 kernel needed; hybrid SWA/global; no shared experts; MTP/DFlash); **(3) GLM-5.3-Flash** (320B/18B,
  KDA linear attention + DSA, 288 experts); **(4) MiniMax-M3.1-Flash** (428B/23B, MSA sparse attention, NVFP4/MXFP8 native
  — needs NVFP4 format without GGUF, likely a conversion step); **(5) DeepSeek-V4.1-Flash** (inspect actual download first;
  custom runtime-artifact format is not supported by Loki/GGUF tooling — supporting it is a project of its own).
- **Metrics per model:** backend label, tok/s decode (1 and 4 slots), prefill tok/s, active bytes/token, traffic-weighted
  hit h, cache misses/token, sync ms/token, quality spot checks (greedy parity vs reference engine where possible).
- **Acceptance:** for each model that loads: reproducible benchmark table in docs with honest labels; predictions vs
  measurements compared against this report's calculator (update the model with measured h/BW).

---

## 2. Milestones and timeline

| Milestone | When | Definition of done | Honest expectation |
|---|---|---|---|
| **M0** | Month 2–3 | Synthetic fully-resident small-active MoE ≥150 tok/s single-stream at ≤3.4 GB active/token; overhead ≤1 ms; 2B-2 landed | Proves the *hardware envelope*, not that any real model sits in it |
| **M0.5** | Month 3 | Q2_K/IQ2_XXS/MXFP4 raw WGSL kernels pass parity + ≥45% VRAM BW | Unlocks 2–4.25 bpw experts on GPU |
| **M1** | Month 4 | Qwen4-35B-A3B ≥60 tok/s (no spec) / ≥100 tok/s (MTP) on this rig, greedy-correct | First real "usable speed" 35B-A3B-class result |
| **M1.5** | Month 4–5 | Trace-backed hot-set policy ≥+10pp hit rate; measured h replaces assumptions | Decides whether 150 tok/s on 35B-A3B is realistic |
| **M2** | Month 5–6 | 150 tok/s on Qwen4-35B-A3B-class (or Q2_K variant) via hybrid + hot set + MTP; and first real benchmark of a 300B+ model | 150 tok/s may require Q2_K/2-bit experts or high h; if h<40% on real traces, M2 slips / is falsified |
| **M3** | Month 6+ | 1T-total public model (Kimi K2.5 IQ1_M / DeepSeek-V3 IQ1_M / V4.1-Flash) at 5–10 tok/s | 150 tok/s **not** reachable for public 1T-A32B+ models; report ceiling honestly |

Stretch / model-side research (beyond pure engine work; needs training or model releases):
- Evaluate any 2027 ultra-sparse public checkpoints (≤8B active at ≥500B total) or lookup-memory-heavy models
  (Engram/PLE-like tables) as they appear; track the monthly minimum-active-share frontier.
- Prototype a "1T-envelope" study using existing small models distilled to ternary/2-bit (BitNet Distill-style) to test
  quality at ≤2B active + 1.58-bit; quantify the quality cost before recommending it.
- Revisit wgpu experimental cooperative-matrix (tensor cores) only for prefill/verification throughput (f16/i8 tiles);
  batch-1 decode is memory-bound, so expected gain on the 150 tok/s decode target is small.

---

## 3. Instrumentation / data to commit per experiment

- A small JSON/CSV result file per run under `docs/research/data/` (if the team wants raw numbers committed) with:
  hardware label, git commit, fixture/model hash, quant mix, cache MiB, slots/active bytes, ms/token split, hits/misses,
  uploaded bytes, effective GB/s, tok/s, acceptance stats.
- Every table in docs must be labeled **[measured: real model]**, **[measured: synthetic]**, **[model: calculator]**,
  or **[published: citation]**; never mix synthetic numbers into real-model claims.

## 4. Risks specific to the experiments

- **2B-1/2B-2 merge conflicts:** `E:\loki-wt-moe-2b` has uncommitted work; land it via its owner first.
- **Model files not yet present / formats unknown:** DeepSeek download may be a custom runtime artifact (ROADMAP_MODELS
  note); MiMo/MiniMax/GLM native checkpoints are MXFP4/NVFP4/FP8 safetensors, not GGUF, so a converter or native loader
  (with weight-only decode kernels) is needed; DeepSeek-V4.1-Flash at MXFP4/MXFP8 is ~500 GB (317 GB backbone + ~196 GB
  Engram). Qwen4-35B-A3B is the only target with ready GGUF files.
- **RAM capacity:** 96 GiB total means OS + engine + KV leave ~80–85 GiB for weights; 161–320 GB checkpoints cannot be
  RAM-resident → NVMe streaming at 1.25 GB/s dominates unless the working set is re-quantized to ≤2-bit (~80–130 GB still
  slightly over). Plan for 300B+ models as hybrid with NVMe cold tier, not RAM-resident.
- **Quality honesty:** 1.58–2.06 bpw PTQ of dense/attention layers degrades quality; keep dense/attention/shared at ≥4–8
  bits, quantize only routed experts aggressively (Unsloth/routed-expert pattern), validate with perplexity/KLD or task
  spot checks before quoting speed.
- **Do not chase NVMe decoder bandwidth:** the math shows <0.1–1.8% miss tolerance; prefetch/prediction that occasionally
  misses over NVMe can make throughput worse than no prefetch.
- **Speculation can lose:** on routed-expert-dominated MoE with p<0.85, multi-token verification costs more bytes/accepted
  token than plain decode; gate adaptively (Loki's existing cost-based gate pattern) and measure u(K).
