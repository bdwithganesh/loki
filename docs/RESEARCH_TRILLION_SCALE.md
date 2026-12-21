# Trillion-Parameter-Class Models at 150+ tok/s on Consumer Hardware: Feasibility, State of the Art, and a Loki Research Roadmap

Status: research report, branch `research/trillion` (base master `f714a73`), **2026-12-20**. Scope: pure analysis and
planning — no engine code, tests, or build files changed on this branch. Supporting files:
[`docs/research/bandwidth_models.md`](research/bandwidth_models.md) (calculator + full tables),
[`docs/research/literature.md`](research/literature.md) (annotated sources, cited as `[L#]`),
[`docs/research/experiments.md`](research/experiments.md) (experiment ladder, metrics, acceptance criteria).

Labels used throughout: **[M]** = measured locally on this machine (docs or quick run), **[C]** = calculator/model
output using stated assumptions, **[P]** = published/primary source, **[S]** = secondary source, **[?]** = unknown
pending inspection of actual model files.

**Target machine (verified locally):** AMD Ryzen 9 7950X (16C/32T Zen 4, AVX2+FMA + AVX-512), **96 GiB DDR5-6000
(2×48 GiB)**, NVIDIA RTX 4080 16 GB GDDR6X (716.8 GB/s peak, 64 MB L2, 48.74 TFLOPS FP32 shader, 194.9 TFLOPS FP16
tensor / 97.5 FP16→FP32 — inaccessible from Loki's wgpu 0.20/WGSL), CT1000P3PSSD8 1 TB Gen4 NVMe (`E:`)
plus **Kingston FURY Renegade G5 2 TB** (`KINGSTON SFYR2S2T0`, `C:`, PCIe 5.0 x4; follow-up measurements in
`docs/STORAGE_KINGSTON_GEN5.md`), Windows 11. The bandwidth tables below use the conservative Gen4 values
(1.25 GB/s 4 KiB random) — see §2.5 and §4 for the ~2.5 GiB/s 4 KiB random and ~13.7 GiB/s large-block read
update; the qualitative verdicts do not change.
Loki: pure Rust + wgpu 0.20/WGSL (all f32 math), CPU AVX2 quant kernels for all 34 GGML types, MoE GPU Phase 1/2A/2B
(raw expert cache with 28 raw GGML expert types including nine low-bit, nine batch-2 and four batch-3 TQ1_0/TQ2_0/NVFP4/PTQ1_0 types, LRU cache, device-routed resident fast path), CPU MoE grouped prefill/fused decode, paged KV.

---

## 1. Executive verdict (honest, quantified)

**Short answer.** For a **dense** trillion-parameter model, 150 tok/s on this machine is physically impossible
(~10⁴× short on bandwidth, ~6× short on compute even at 1 bit). For **very sparse MoE**, 150 tok/s single-stream is
possible only inside a narrow envelope: **active weights per token ≤ ~3.4 GB if streamed from VRAM (at 600 GB/s
effective) or ≤ ~0.31 GB if streamed from host RAM (at 55 GB/s), with ≥90–98% traffic-weighted VRAM/RAM hit rate,
zero steady-state NVMe misses, ≤1 ms/token non-weight overhead, and no routed-expert-dominated speculation below
~90% acceptance.** That envelope corresponds to **≤6B active at 4.5 bits (VRAM-only) or ≤~2B active at 1.56–2.06 bits
(RAM-heavy) for a hypothetical 1T-total model with ≥90% hot-set hit, or ≤~0.5–2B active with low VRAM hit.**

**As of 2026-12-20, no public trillion-total open-weight model sits in that envelope.** Public ≥1T models activate
32.6–104B params per token (Kimi K2/K2.5/K2.6 1.04T/32.6B; Ling/Ring-1T 1T/50–51B; GLM-5.3 744B/40B; MiMo-V2.6-Pro
1.02T/42B; DeepSeek-V4-Pro 1.6T/49B; LongCat-2.5 1.6T/48B; MiniMax M4 2.74T/66B; Kimi K3 2.78T/104B). Even if such a
model were **100% resident in VRAM**, its bandwidth ceiling is only **10–65 tok/s**, and the **lowest-active 1T
class (Kimi K2.5, 32.6B active) tops out at ~59 tok/s at UD-IQ1_M (2.34 b/param)** [C]. On the actual 16 GB VRAM +
96 GiB RAM + NVMe machine, the achievable single-stream ceiling is **~2–8 tok/s for RAM-resident 2-bit 1T models**;
because even UD-IQ1_M Kimi K2 is 304.8 GB and DeepSeek-V3 UD-IQ1_S is 131 GB — **larger than 96 GiB RAM + 16 GB
VRAM** — real runs are NVMe-streaming-bound at roughly **0.2–1.5 tok/s** (matches published practitioner results:
Kimi K2 Thinking UD-Q3_K_XL = 0.42 tok/s on i9-13900KS + 128 GB DDR5-4800 + RTX 4090 [S; L40]). Current public
1T-class models **cannot** reach 150 tok/s on this hardware; the gap is ~15–750× depending on quantization.

**What *can* reach 150 tok/s here:**

| Regime | Feasibility at 150 tok/s single-stream | Why |
|---|---|---|
| Dense 1T (any bits) | **Impossible** | 140 GB/token at 1 bit (18–75 TB/s needed at 150 tok/s; 300 TFLOPS); machine has 0.6–0.07 TB/s and 0.05 PFLOPS shader |
| Hypothetical 1T-total, 0.5B active, 1.58-bit | **Yes** (358 tok/s all-RAM; 168 tok/s at Loki's current 20 GB/s) | 0.10 GB/token; fits RAM bandwidth; FLOPs 0.15 TFLOPS |
| Hypothetical 1T, 2B active, 1.56–2.06 bit | **Yes with ≥22–44% VRAM traffic hit** (CPU-offload 55 GB/s); 0.39–0.52 GB/token | All-RAM alone gives 96–123 tok/s; 5% hit gives 100–128 tok/s |
| Hypothetical 1T, 8B active, 2.06 bit | Only with **≥93.5% VRAM traffic hit** (93.5% at 600 GB/s; 126 GB cache needed) | 2.06 GB/token; all-RAM 26 tok/s; 5% hit 27 tok/s |
| Hypothetical 1T, 8B active, 4.5 bit | **No** even at 100% VRAM (118 tok/s ceiling) | 4.5 GB/token > 3.4 GB budget |
| Public 1T-A32B–A50B (Kimi K2, DS-V3.2, Ling-1T, DS-V4-Pro) | **No** — ceiling 20–65 tok/s at 100% VRAM, ~2–7 tok/s RAM-resident, ~0.3–1.5 tok/s NVMe-streaming | Active bytes 8.7–29.4 GB/token |
| Public 300B–1.02T mid-active (DS-V4.1-Flash 16B, MiMo-V2.6-Flash 15B, GLM-5.3-Flash 18B, MiniMax-M3.1-Flash 23B, MiMo-V2.6-Pro 42B) | **No** for 150 tok/s (VRAM-only ceiling 24–65 tok/s at 4.5–8 bits; files 161–320 GB exceed 96 GiB RAM → NVMe-bound) | 8.6–24 GB/token active |
| **35B-A3B class (Qwen4-35B-A3B, Qwen3-30B-A3B), Q4_K_M–Q2_K** | **Realistic, with engineering**: R=1 ~42–60 tok/s at 40–60% hit; ~72–94 tok/s at 70–80% hit + 55 GB/s CPU path; **110–190 tok/s with MTP/speculation (1.6–2.2×)** | 1.4–1.94 GB/token; fits RAM (33 GB); hot set + MTP is the intended path |
| 117B-A5.1B (gpt-oss-120b MXFP4) | **No** at 150 (2.84 GB/token → 174 tok/s only at 100% VRAM; 16 GB VRAM holds ~24% → ~25 tok/s) | Matches practitioner 25.5 tok/s [S; L40] |
| Fully VRAM-resident small MoE (gpt-oss-20b 21B-A3.6B MXFP4, 12.8 GiB) | **Yes** (~174–300 tok/s ceiling; practitioners see ~223 tok/s [S]) | 2.0 GB/token, all in 16 GB VRAM |

**For the user's actual target list:** only **Qwen4-35B-A3B** (GGUF Q4_K_M 32.9 GB + 1.09 GB MTP; Q2_K 27.9 GB) fits
comfortably in 96 GiB RAM and can plausibly be driven toward 100–150+ tok/s on this rig with hybrid CPU+GPU experts,
hot-set pinning, and its built-in MTP head. **MiMo-V2.6-Flash** (~161 GB MXFP4), **MiniMax-M3.1-Flash** (~252 GB
NVFP4/MXFP8), **GLM-5.3-Flash** (FP8 ~320 GB) and **DeepSeek-V4.1-Flash** (552B backbone + 196B Engram; MXFP4/MXFP8 checkpoint
≈ 320 GB + ~196 GB Engram ≈ 500 GB class) exceed
host RAM at native precision; they are NVMe-streaming/hot-cache-bound (roughly 0.5–10 tok/s depending on re-quantization
and locality) unless re-quantized to ≤2-bit experts (~80–180 GB, still tight) or the working set hits cache extremely
often. **DeepSeek** download must be inspected first (ROADMAP notes a possible custom runtime artifact
format — Loki only reads GGUF v1–3, and PORTING.md lists DeepSeek architectures as rejected at present).

**The "150 tok/s at trillion scale" statement, precisely:** it is feasible only for a model whose **active weight
bytes per token are ≤~3.4 GB (VRAM-resident hot set) or ≤~0.31 GB (RAM-executed)**, i.e. **≤~2B active at 1.56–2 bit
or ≤~6–13B active at 2 bit with ≥90% traffic hit**, with **almost all total parameters living in cold routed experts or
lookup memories (Engram/PLE/n-gram tables) never touched per token**, near-peak DDR5/VRAM utilization, single-submit
device-side routing, sparse/quantized attention for long context, and *no* routed-expert speculation below ~90%
acceptance. Current public 1T-A32B+ models miss the byte budget by **3–9× even before cache misses**; their ceiling on
this rig is **~59–65 tok/s (hypothetical, all-VRAM, IQ1-class 2-bit)** and **~2–8 tok/s (RAM-resident) / 0.3–1.5 tok/s
(NVMe-bound as shipped)**.

---

## 2. Literature and state of the art (2025–2026)

Full annotated list with URLs/arXiv IDs: [`docs/research/literature.md`](research/literature.md). Summary of what is
established vs speculative:

### 2.1 Architecture: sparsity is rising, but active params are not falling below ~15–32B at 1T
- Sparse MoE with fine-grained experts + shared expert + MLA (DeepSeek-V3 671B/37B, DeepSeek-V3.2 DSA) → ultra-sparse
  1T class (Kimi K2/K2.5: 1.04T/32.6B, 384 routed top-8 + 1 shared, 61 layers, MLA; Ling-1T/Ring-1T 1T/50–51B;
  LongCat-2.5 1.6T/48B with 768 routed top-12 + 128 identity experts; DeepSeek-V4-Pro 1.6T/49B with CSA/HCA attention,
  mHC, 384 top-6 + 1 shared) [L2–L9, L15, L18].
- 2026 adds **latent MoE, hybrid linear/sparse attention, and conditional lookup memory**: Kimi K3 2.78T/104B
  (69 KDA + 24 gated MLA, 896 top-16 + 2 shared, Stable LatentMoE, MXFP4/MXFP8 QAT) [L9]; DeepSeek-V4.1-Flash
  552B backbone + **196B Engram hash-table memory**, Causal Encoder–Decoder (8B active prefill / 16B decode), CSA2 +
  FP4 KV → **890 B/token** global KV, MXFP4 experts/MXFP8 rest [L6]; Qwen4-35B-A3B 35B/3B active + **20.5B n-gram PLE
  table** + 2B MTP, 30 Gated DeltaNet + 10 Qwen Sparse Attention layers [L11]; GLM-5.3-Flash 320B/18B (34 KDA + 11 DSA
  layers, 288 top-8 + shared) [L12]; MiMo-V2.6-Flash 309B/15B / Pro 1.02T/42B (hybrid SWA-128 + global, MXFP4 QAT,
  MTP/DFlash) [L13]; MiniMax-M3.1-Flash 428B/23B (MSA sparse attention, NVFP4 experts + MXFP8 dense QAT, DSpark)
  [L14].
- **Trend:** active share is falling (2.4–5.6% among 2026 open models), and an increasing share of "total parameters" is
  **lookup memory** (Engram 196B, PLE 20.5B, LongCat n-gram ~135B) whose per-token bandwidth is tiny. But the dense
  compute core at 1T scale is still ≥32B active in every public model; **no public ≥1T model activates ≤8B** [L1–L20].
- **Implication for Loki:** real-arch adapters (shared experts, sigmoid/grouped routing, MLA/DSA/CSA, GDN/KDA linear
  attention, mHC/gated residuals, PLE/Engram lookups, MTP draft heads, per-layer widths) are a prerequisite for *any*
  real target, more urgent than further micro-optimizing qwen3moe/mixtral semantics.

### 2.2 Ultra-low-bit quantization: 4-bit QAT is now native; 1.5–2-bit works for huge MoE with a cliff
- **Native 4-bit QAT is mainstream:** MXFP4 (E2M1, block 32, E8M0; 4.25 b/elem) in gpt-oss, DeepSeek-V4.1-Flash, MiMo-V2.6,
  Kimi K3; NVFP4 (block 16, E4M3 scale; 4.5 b/elem) in MiniMax-M3.1-Flash; NVFP4 pretraining matches FP8 at 12B/10T
  tokens, with lower error than MXFP4 [L32–L34]. Post-training MXFP4/NVFP4 needs rotation + error-correcting PTQ
  (MR-GPTQ, Midmax 2026) [L34].
- **1.5–2-bit PTQ** (IQ1_S 1.5625, IQ1_M 1.75, IQ2_XXS 2.0625, IQ2_XS 2.3125, Q2_K 2.625, ternary TQ/Q1/Q2 types) is
  usable on 600B–2.8T MoE with importance matrices and selective higher-bit layers: DeepSeek-R1 UD-IQ1_S 131 GB /
  IQ1_M 158 GB / IQ2_XXS 183 GB / Q2_K_XL 212 GB [L29]; Kimi-K3 experts-only IQ1_S 553 GiB (KLD 0.565) vs IQ1_XXXS
  434 GiB (KLD 1.11, "start of a cliff") [L30]. Small dense models collapse at 1.5–2 bpw (llama.cpp perplexity table:
  PPL 58 at IQ1_S vs 9.75 at Q2_K) [L28]. Unsloth Dynamic 3.0 (Nov 2026) confirms model-specific mixed-bit allocation
  is now the norm [L31].
- **QAT at 1.58-bit** is proven only to 2.4B (BitNet b1.58 2B4T: 0.4 GB non-embedding, 29 ms/token on i7 8 threads;
  independent RAPL: 50.7 vs 41.5 tok/s vs Qwen2.5-1.5B Q8_0, 1.96 vs 2.47 J/token) [L22–L23]; ternary models exist
  up to 27B/235B community QAT (Bonsai, CAT-Q) and BITCOS shows 1.49–1.83 bpw layouts exploiting zero density [L25].
  **No trillion-scale native 1.58-bit model exists**; 4-bit QAT is the frontier.
- **Vector/codebook PTQ** (AQLM, QuIP#, QTIP) gives the best 2-bit quality but decode needs lookup tables/trellis steps
  that are hostile to plain WGSL/f32 SIMD [L35–L36]; GGML IQ types are the practical middle ground (LUT + sign masks,
  already decoded by Loki CPU; not yet by GPU raw kernels).

### 2.3 Consumer-hardware systems: what the field actually achieves
- **llama.cpp / ik_llama.cpp:** hybrid CPU expert offload with mmap; ik_llama.cpp adds IQK AVX-512 repacking, trellis/
  ternary quants, MoE expert cache, MTP/DFlash. Measured extremes: Kimi K2 1T-A32B UD-Q3_K_XL on 128 GB DDR5-4800 +
  RTX 4090 → **0.42 tok/s**; DeepSeek V3.1 671B → 0.34 tok/s; gpt-oss-120b → 25.5 tok/s [S; L40]. ik_llama.cpp on
  Ryzen 7950X beats mainline on quant prefill and gives 1.1–2.1× tg on 2 threads [L38]. llama.cpp issue #19480 documents
  an 80B-A3B MoE running 3–4× below its bandwidth expectation → **engine efficiency is still a large lever** [L40].
- **KTransformers (SOSP'25):** AMX/AVX-512 CPU expert kernels + async scheduling + expert deferral; DeepSeek-V3/R1
  Q4_K_M on 14 GB VRAM + 382 GB DRAM: prefill 54–286 tok/s, **decode 8.73–13.69 tok/s**; Kimi-K2 Q4_K_M ~10–14 TPS with
  ~600 GB DRAM; DeepSeek-V4-Flash MXFP4 hybrid 20+ tok/s on a single RTX 5090 + server CPU [L41]. Note the server:
  huge RAM (600–2100 GB) and 8-channel/AMX Xeon — this is what a 671B–1T model needs to reach 10–40 tok/s today.
- **Expert caching/prefetch systems** (MoE-Infinity, Pre-gated MoE, fMoE, Diff-MoE, HOBBIT, Mixtral-Offloading, 2026
  trace/LFU/SpecPrefetch papers) show 2–17× over naive offload via request-level locality, LFU, and next-layer
  prediction; realistic hit rates depend on cache-to-model ratio [L44–L51].
- **Classic hierarchy systems** (FlexGen, ZeRO-Inference, Petals, AirLLM) reach throughput-oriented 1 tok/s-class
  numbers for 175B dense models with huge effective batches (FlexGen: OPT-175B 1.12 tok/s on one 16 GB T4 at batch 144);
  this is batch throughput, not single-stream latency [L52].
- **PowerInfer / PowerInfer-2:** activation-sparsity neuron offload; 13–29 tok/s on RTX 4090 for ReLU models (OPT-175B,
  Falcon-40B), 47B on a smartphone at 11.68 tok/s; sparsity collapses with batch (75% neurons active at batch 32) and is
  weaker for SwiGLU (40–53%) [L42–L43]. MoE already provides structured sparsity; activation sparsity is not a major
  lever for SwiGLU MoE models.
- **Speculative decoding for MoE (2025–2026):** SpecMoE (self-assisted, 4 draft experts, γ=10, up to 4.30× on offloaded
  MoE), SP-MoE (SD-aware prefetch/pipelining), Cascade (utility-driven gating), EcoSpec (cost-aware draft trees favoring
  active-expert reuse, 1.62×), and the Oct 2026 study of 10 sparse MoE models (30B–1T) showing verification cost is
  governed by activated-expert bytes and temporal overlap across draft tokens [L53–L58]. EAGLE-3/Medusa/lookahead are
  proven 2–6× multipliers for *dense* models [L59]; early-exit/layer-skip self-speculation gives 1.2–2.2× with extra
  training/calibration [L60]; activation sparsity (TEAL/SVDP) gives up to 1.5–1.8× with sparse kernels [L61];
  diffusion LLMs (LLaDA2.0, Mercury) parallelize tokens per forward but need diffusion-trained checkpoints [L62].

### 2.4 KV cache & attention compression
- MLA cuts KV to a latent per token per layer (Kimi K2/K2.5 ≈ 70.3 KB = 68.6 KiB/token BF16; DeepSeek-V3 same); DSA adds a
  lightning indexer + top-k selection (k=2048) [L1–L4]; CSA2 + FP4 KV in DeepSeek-V4.1-Flash reaches **890 B/token**
  (79× smaller than Kimi K2's MLA); Qwen4-35B-A3B keeps KV only on 10 of 40 layers (~20 KiB/token) plus fixed
  linear-attention state; Kimi K3 has 24 MLA + 69 KDA layers (~27 KiB/token) [L6, L9, L11, L66].
- KV **quantization**: KIVI (2-bit asymmetric), PolarQuant, TurboQuant (3.5 bits/channel near-neutral, 2.5 marginal)
  [L63–L64]. Loki's GPU path supports f16/int8 KV and no MLA/DSA/CSA/GDN/KDA; the CPU
  `qwen4exp` backend now implements the Qwen4-35B-A3B gated-delta-rule and indexed
  sparse-attention layers with an f32 CPU KV cache (see [QWEN4EXP_CPU.md](QWEN4EXP_CPU.md)),
  but GPU GDN/DSA kernels and long-context paging remain deferred — this is both a capacity and
  bandwidth problem at 32K+ context (see §4.4).

### 2.5 Hardware / platform limits (what is blocked vs solvable)
- **Blocked by hardware/platform:** RTX 4080 VRAM bandwidth 716.8 GB/s and 16 GB capacity; dual-channel DDR5-6000
  ceiling 96 GB/s theoretical (56.9 GB/s measured memmove R+W locally; 7950X ~49.5–68.8 GB/s published);
  PCIe 4.0 x16 31.5 GB/s theory (22 GB/s practical, 4.5 GB/s in Loki's current single-thread mapped ring);
  NVMe 4 KiB random 1.25 GB/s measured on the Gen4 drive (`loki-io`), 5 GB/s rated sequential; follow-up on this
  machine's Kingston FURY Renegade G5 2 TB (PCIe 5.0 x4, `docs/STORAGE_KINGSTON_GEN5.md`) measured 2.49 GiB/s 4 KiB
  random read (64 workers, depth 256) and 13.7 GiB/s large-block sequential read (1 MiB x 4 threads); **no tensor
  cores in wgpu 0.20/WGSL**
  (wgpu 0.20 has `SUBGROUP` behind a feature; `SHADER_F16`/WGSL `f16` and `dot4U8Packed` exist in wgpu/WGSL but are
  unused by Loki; `EXPERIMENTAL_COOPERATIVE_MATRIX` for tensor cores is a newer experimental wgpu feature, f16/i8 tiles
  only, not on wgpu 0.20, and decode batch-1 is memory-bound anyway) [L67–L71].
- **Solvable in engineering:** effective bandwidth utilization (Loki GPU dense ~235 tok/s on Qwen2.5-0.5B f16 ≈
  235 GB/s effective, ~33% of VRAM peak — decent for wgpu f32 GEMV, still ~2× below streaming peak once dispatch,
  attention and norm overheads are counted; CPU quant kernels ~10–25 GB/s vs 55–69 GB/s achievable); the 5–10 ms/token
  host-routed MoE sync floor (already larger than the 6.67 ms/token budget); remaining GPU expert types
  (only legacy repacked layout variants Q4_0_4_4/4_8/8_8, IQ4_NL_4_4/4_8/8_8 and non-quant float/int;
  28 raw GGML types are implemented incl. nine low-bit + nine batch-2 + four batch-3
  TQ1_0/TQ2_0/NVFP4/PTQ1_0); hybrid CPU
  expert execution; MTP/DSpark verification; real-arch adapters; KV sparsity/quantization.

---

## 3. Loki-specific mapping and levers

**Where Loki stands today (from docs, [M]):** dense GPU path works (Qwen2.5-0.5B f16 ≈ 232–240 tok/s ≈ 235 GB/s
effective, 6-slot batching 916–947 tok/s aggregate, prompt-lookup speculation 1.8–2.2× on repetitive chat; MoE raw GPU
kernels are unbenchmarked and described as correctness-first f32 loops); CPU quant kernels are
correctness-first AVX2+FMA (all 34 GGML types) at ~10-25 GB/s effective; GPU MoE Phase 1/2A/2B has 28 raw GGML
expert types (Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0, low-bit Q2_K/Q3_K/MXFP4/IQ2_XXS/IQ2_XS/IQ2_S/IQ4_XS/IQ1_S/IQ1_M,
batch-2 Q4_1/Q5_1/Q8_1/Q8_K/Q2_0/Q1_0/IQ4_NL/IQ3_XXS/IQ3_S, and batch-3 TQ1_0/TQ2_0/NVFP4/PTQ1_0),
LRU cache, host-routed per-layer execution with a Phase 2B-2 device-routed resident fast path and a Phase 2C-1
layer-pinned partial prefix fast path (eagerly preloaded static layer blocks + legacy suffix; no MD batching for MoE),
no hybrid CPU expert execution, no MTP/DFlash/DSpark, no real-arch adapters, no MoE KV paging. Phase 2B-1
(perf counters, synthetic bench, faster raw kernels, upload ring), Phase 2B-2, and Phase 2C-1 are implemented
(see `docs/MOE_PHASE2C_DESIGN.md`); batch-3 WGSL carries only low-risk tail/LUT simplifications
(NVFP4 `var<private>` 16-entry `KVALUES_FP4` LUT, TQ1_0/PTQ1_0 tail pow3 hoist/constant `select`)
re-verified bit-exact via solo/handcrafted/fast sweep, and a full-scale (`expert_value_scale = 1.0`)
fixed-token solo parity check measures prefill 0.00343-0.00389 / decode max 0.00494-0.00570 with
argmax 7/7 (RTX 4080, synthetic), while batch-3 kernel throughput remains unmeasured
(correctness-first, no perf claim); remaining formats (legacy repacked layout variants
Q4_0_4_4/4_8/8_8, IQ4_NL_4_4/4_8/8_8 and non-quant float/int; batch-3 TQ1_0/TQ2_0/NVFP4/PTQ1_0 are
implemented). Phase 2C-2 Scope A legacy host-routed multi-row batch kernels (`ROW_TILE = 4`,
packed + all 28 raw `gate_up_rows`/`down_rows`, per-pair bit-exact on the tested RTX 4080 Vulkan
adapter; rows-on/rows-off tests are the per-platform oracle and other WGSL backends/drivers may
differ by a few ULP, additive `batch_*` counters;
`docs/MOE_PHASE2C_DESIGN.md` §12) are implemented; remaining 2C items (2C-2b fast-path grouping,
2C-3 MoE MD batching, trace-driven LFU/hot-set policy, disk tier) remain deferred
(`docs/MOE_GPU.md`).

| Technique | Loki component / change | Dependency / effort | Effect toward 150 tok/s | Verdict |
|---|---|---|---|---|
| **Device-side routing + single-submit resident fast path (2B-2)** | `moe_route.wgsl`, `moe_*_dev` kernels, layer-aligned cache, one encoder/token | 2B-1 landed; large but designed | Removes 5–10 ms/token sync floor; prerequisite for any 150 tok/s MoE | **Do first (highest ROI)** |
| **Raw low-bit GPU expert kernels** (Q2_K/Q3_K/MXFP4, IQ2_XXS/XS/S, IQ4_XS, IQ1_S/M, IQ4_NL, IQ3_XXS/IQ3_S, Q4_1/Q5_1/Q8_1/Q8_K, Q2_0/Q1_0, TQ1_0/TQ2_0, NVFP4, PTQ1_0 implemented; only legacy repacked layout variants + non-quant remaining) | `moe_cache.rs` raw slot layouts + `moe_raw_*.wgsl` + planner/slot math + parity tests | CPU dequant/LUTs already exist; medium-high (each format has block quirks) | Halves/quarters active bytes/token vs Q4_K: 4.5 -> 2.06 bits is 2.18x; enables Qwen4 Q2_K, MiMo/DS MXFP4, Kimi IQ2 | **Top 3 (28 raw types implemented incl. nine low-bit + nine batch-2 + four batch-3)** |
| **Hybrid CPU+GPU expert execution without PCIe copies** | GPU: attention/router/shared/hot experts; CPU: cold experts computed in place from mmap/RAM; only activations cross PCIe | Needs CPU kernel speedups + real-arch adapter + scheduler; high effort | RAM 55 GB/s is 2.5× better than PCIe 22 GB/s and current ring 4.5 GB/s; essential for 300B+ models | **Top 3** |
| **CPU kernels: AVX-512/VNNI, fused gate+up, multi-token row reuse** | Refactor `quant.rs`/`cpu_moe.rs`: per-expert grouped decode, exact-order multi-token verify reuse, 7950X AVX-512 paths | Medium; must preserve bit-exact oracle rules | Raises effective CPU BW from ~10–25 to ≥35–45 GB/s; unlocks 42–90 tok/s on 35B-A3B R=1 | **Top 3** |
| **Fast-path unique-expert dedupe / multi-pair grouping (2C-2b) + MTP/DFlash/DSpark** | Verify pass groups pairs by expert, decodes each unique expert once for all K rows; drafter adapters for model-provided MTP/DFlash/DSpark heads; cost-aware draft selection | Needs 2B-2 dev kernels + real-arch MTP ports; medium-high | 1.5–2.2× on Qwen4/A3B class (f_ex≈0.30) at p=0.7–0.9; only ≥1.1–1.3× on 1T-A32B unless p≥0.9 or coactivation | **Top 5** |
| **Layer-pinned partial fast path (2C-1)** | Deterministic GPU-layer prefix pinned in static blocks + eager preload + mixed solo/batch dispatch; remaining layers legacy over `D` dynamic slots | Implemented (branch `feat/moe-2c-pinned`, `docs/MOE_PHASE2C_DESIGN.md`; audit follow-up includes complete-unaligned keyspaces and `preload_*` stats in `moe_perf`) | Partial (and complete-unaligned) caches run pinned prefix device-routed from token 0; synthetic mid 50% prefill 30.70 vs 39.02 ms, decode wall 83.88 vs 85.05 ms (pure decode 303 vs 325 tok/s; remaining-legacy dynamic-slot tradeoff); multishard vs single-shard bit-exact; no real-model claim | **Done (2C-1)** |
| **Host-routed multi-row batch kernels (2C-2 Scope A)** | `ROW_TILE = 4` `gate_up_rows`/`down_rows` for packed + all 28 raw expert shaders; dispatch on legacy batch groups with `pair_len > 1`, original pair-indexed outputs; `batch_*` counters | Implemented (branch `feat/moe-2c2-rows`, `docs/MOE_PHASE2C_DESIGN.md` §12) | Synthetic legacy-batch weight passes reduced ~2.9-3.0x (mid 2.94-2.96x, tiny 2.87-2.91x); per-pair bit-exact on tested RTX 4080 Vulkan adapter (rows tests are the per-platform oracle; other backends/drivers may differ by a few ULP); synthetic end-to-end wall within ±3-8% noise (host router sync/upload dominated); complete-cache Auto fast batch reports `batch_* = 0`; no real-model claim | **Done (2C-2 Scope A)** |
| **Hot-set pinning + LFU/LRU (2C remaining)** | Cache policy in `moe_cache.rs`, trace counters | Needs real traces; medium | +10–30 pp traffic-weighted hit → largest sensitivity in the model (see h table) | **Top 5 (2C-1 deterministic prefix done; trace-driven LFU/hot-set policy still deferred)** |
| **MoE MD / multi-slot batching** | Shared arena + coordinator + batched expert waves (2C) | Medium-high; throughput only | 1.1–1.5× aggregate (dedupe u(B) 5–17% for B=8–32) but latency/user worsens; good for aggregate throughput, not single-stream 150 | Later |
| **KV compression & sparse attention** | int8 already; add FP8/FP4 or PolarQuant-style KV; arch-specific MLA/DSA/CSA/MSA/GDN/KDA kernels | Real-arch dependent; high | At 32K, Kimi-K2 MLA BF16 KV costs 2.30 GB/token (68% of 150-tok/s budget); FP4/sparse cuts 2–79× | Required for long-ctx 150 tok/s |
| **NVMe expert tier / prefetch (`loki-io` + page cache)** | Cold-expert backing store, prefill/long-tail loading, overlapped prefetch | Medium; infra exists | Cold start + 300B+ models only; steady-state miss budget is <0.1–1.8% → not a decode booster | Low priority for 150 tok/s |
| **wgpu cooperative-matrix tensor cores / f16** | New wgpu version + experimental feature; f16 accum kernels | High risk; API experimental; f16/i8 tiles only | Helps prefill/large-batch verification; batch-1 decode is memory-bound | Watch, don't block |
| **Model-side levers** (native QAT ternary/2-bit, ultra-sparse ≤8B active at 1T, lookup-memory capacity) | Outside engine; requires training/quantization work or future released models | Research/high | The only route to a *real* 1T model at 150 tok/s on this rig | Track + evaluate when available |

**Top 5 recommended research directions (ordered):**
1. **2B-1/2B-2** (device-side routing + resident fast path) are implemented; prove **150 tok/s on a synthetic
   fully-resident small-active fixture at <=3.4 GB active bytes/token** (M0). Nothing else matters until the sync floor is gone.
2. **Low-bit raw expert formats on GPU**: Q2_K, Q3_K, IQ2_XXS/XS/S, IQ1_S/M, IQ4_XS, MXFP4, IQ4_NL, IQ3_XXS/S,
   Q4_1/Q5_1/Q8_1/Q8_K, Q2_0/Q1_0, TQ1_0/TQ2_0, PTQ1_0 and NVFP4 are implemented with CPU-parity test
   discipline; remaining formats are legacy repacked layout variants and non-quant types.
3. **Hybrid CPU+GPU expert execution** (no expert-weight PCIe copies) with AVX-512/VNNI CPU kernels and Qwen4-35B-A3B
   as the first real target; target ≥60 tok/s R=1 and ≥100 tok/s with MTP.
4. **Real traces → hot-set policy** (LFU/pinning; 2C-1 deterministic layer-pinned prefix implemented, trace-driven selection still open); measure traffic-weighted hit rate h at 8–12 GB
   cache on Qwen4 and on a 300B+ model; feed h back into the calculator. This decides whether 150 tok/s on 35B-A3B is real.
5. **Built-in MTP/DFlash/DSpark draft integration + fast-path unique-expert multi-pair grouping (2C-2b) + cost-aware draft selection**;
   measure u(K) and break-even acceptance rather than assuming an R× multiplier.

Prerequisites running in parallel: **real-arch adapters** for Qwen4 (`qwen4_moe`: GDN, QSA/indexer, shared expert, gated
residual, PLE lookup, MTP), MiMo (`mimo_v2`: hybrid SWA/global, no shared expert, MXFP4, MTP/DFlash), GLM (`glm5_next`:
KDA, DSA sparse MLA, mHC, MTP), MiniMax (`minimax_m3`: MSA sparse attention, NVFP4/MXFP8, DSpark), and DeepSeek
V4.1-Flash (CSA2/SWA, mHC, Engram hash lookup, DSpark) — exact shapes to be read from the real files/configs first.

---

## 4. Feasibility math and break-even calculator

Reproducible calculator + full tables: [`docs/research/bandwidth_models.md`](research/bandwidth_models.md). Core formulas:

- Active bytes/token: `B_act = A · b_eff / 8` GB (A in B params; b_eff includes block/scale and higher-bit dense layers).
- Time/token: `t = B_act·(h/BW_vram + c/BW_ram + d/BW_nvme) + t_ovh` (CPU-offload mode; replace `BW_ram` with `BW_pcie`
  if RAM experts are copied to GPU first). Target 6.667 ms; 1 ms non-weight overhead assumed → 5.667 ms streaming.
- **Byte budgets at 150 tok/s:** VRAM 600 GB/s → **3.40 GB/token**; RAM 55 GB/s → **0.312 GB/token**; PCIe 22 GB/s →
  0.125 GB/token; NVMe 1.25 GB/s (4 KiB random) → **7.1 MB/token**; NVMe 4.5 GB/s best-case sequential → 26 MB/token
  (Gen5 follow-up: 4 KiB random 2.49 GiB/s → ~15 MB/token; large-block sequential 13.7 GiB/s → ~83 MB/token).
  **NVMe steady-state miss tolerance:** 1.8% of active bytes at 0.4 GB/token, **0.35%** at 2 GB/token, **0.07%** at
  9.5 GB/token → NVMe cannot serve decode misses at 150 tok/s (even Gen5 15 MB/token is only ~0.16% at 9.5 GB/token).
- **Compute check:** 150 tok/s needs `0.3·A(B)` TFLOPS: 0.6 TFLOPS at 2B active, 2.4 at 8B, 9.6 at 32B, 31.2 at 104B.
  RTX 4080 shader peak 48.7 TFLOPS (realistic WGSL matvec ~10–25% = 5–12 TFLOPS), CPU AVX2 ~2.3–2.8 TFLOPS peak.
  Batch-1 decode at ≤13B active is memory-bound, not ALU-bound; large-K verification and large batch become compute-bound.
- **MoE unique-expert growth:** `u(K) = (E/k)(1−(1−k/E)^K)/K`. For E=384,k=8: K=4 → 0.969, K=8 → 0.930, K=16 → 0.858,
  K=32 → 0.735. Verification bytes/round `B_round = B_ne + B_ex·u(K)·K` with `f_ex` = routed-expert share of active bytes.

### 4.1 Max active params (B) for 150 tok/s (single stream, R=1, 1 ms overhead) [C]

| VRAM traffic hit h | Q4_K_M 4.5b | MXFP4 4.25b | Q2_K 2.625b | IQ2_XXS 2.06b | IQ1_M 1.75b | IQ1_S 1.56b | Q1_0 1.125b |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% (RAM experts on CPU 55 GB/s) | 6.04 | 6.40 | 10.36 | 13.19 | 15.54 | 17.41 | 24.18 |
| 95% | 4.04 | 4.28 | 6.93 | 8.82 | 10.39 | 11.64 | 16.17 |
| 90% | 3.04 | 3.21 | 5.20 | 6.62 | 7.81 | 8.74 | 12.14 |
| 80% | 2.03 | 2.15 | 3.48 | 4.42 | 5.21 | 5.84 | 8.11 |
| 70% | 1.52 | 1.61 | 2.61 | 3.32 | 3.91 | 4.38 | 6.09 |
| 50% | 1.02 | 1.07 | 1.74 | 2.21 | 2.61 | 2.92 | 4.06 |
| 0% (all RAM) | 0.55 | 0.59 | 0.95 | 1.21 | 1.42 | 1.60 | 2.22 |

If RAM experts are instead fetched to the GPU over PCIe (22 GB/s), the 90% row drops to 1.67 / 1.76 / 2.86 / 3.64 /
4.28 / 4.80 / 6.67 B — **CPU in-place execution is ~2.5× more efficient than PCIe fetch for misses**.

### 4.2 Worked configurations (selected; full table in `bandwidth_models.md` §4) [C]

| Config | Active bytes/token | VRAM-only ceiling | All RAM 55 GB/s | 5% VRAM + 95% RAM-CPU | Loki today 20 GB/s | h needed for 150 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Hypothetical 1T-A0.5B, 1.58b | 0.10 GB | 860 tok/s | 358 | 368 | 168 | 0% |
| Hypothetical 1T-A2B, 1.5625b | 0.39 GB | 606 | 123 | 128 | 49 | **22.3%** |
| Hypothetical 1T-A2B, 2.0625b | 0.52 GB | 538 | 96 | 100 | 37 | **43.5%** |
| Hypothetical 1T-A8B, 2.0625b | 2.06 GB | 225 | 26.0 | 27.2 | 9.6 | **93.5%** |
| Hypothetical 1T-A8B, 4.5b | 4.50 GB | 118 | 12.1 | 12.6 | 4.4 | impossible (VRAM ceiling <150) |
| Kimi K2/K2.5 1.04T-A32.6B, UD-IQ1_M (2.34 b/p, 304.8 GB) | 9.54 GB | **59** | 5.7 | 6.0 | 2.1 | impossible |
| Kimi K2/K2.5, UD-Q2_K_XL (2.95 b/p, 383.6 GB) | 12.0 GB | 48 | 4.6 | 4.8 | 1.7 | impossible |
| Kimi K2/K2.5, Q4_K_M (4.78 b/p, 621.3 GB) | 19.5 GB | 30 | 2.8 | 2.9 | 1.0 | impossible |
| DeepSeek-V3/R1/V3.2 671B-A37B, UD-IQ1_M (1.88 b/p, 157.7 GB) | 8.70 GB | **65** | 6.3 | 6.6 | 2.3 | impossible |
| DeepSeek-V4.1-Flash 552B-A16B decode (~4.6b) | 9.20 GB | 61 | 5.9 | 6.2 | 2.2 | impossible |
| DeepSeek-V4-Pro 1.6T-A49B (~4.8b) | 29.4 GB | 20 | 1.9 | 2.0 | 0.7 | impossible |
| Kimi K3 2.78T-A104B (MXFP4/MXFP8 ≈4.5b) | 58.5 GB | 10 | 0.9 | 1.0 | 0.3 | impossible |
| MiMo-V2.6-Flash 309B-A15B (~4.6b) | 8.62 GB | 65 | 6.3 | 6.6 | 2.3 | impossible |
| GLM-5.3-Flash 320B-A18B, FP8 (8b) | 18.0 GB | 32 | 3.0 | 3.2 | 1.1 | impossible |
| MiniMax-M3.1-Flash 428B-A23B (~4.8b) | 13.8 GB | 42 | 4.0 | 4.2 | 1.4 | impossible |
| gpt-oss-120b 117B-A5.1B MXFP4 (4.46 b/p) | 2.84 GB | 174 | 19.0 | 19.9 | 7.0 | 98.0% |
| Qwen3-30B-A3B 30.5B-A3.3B Q4_K_M (4.87 b/p) | 2.01 GB | 230 | 26.6 | 27.9 | 9.9 | 93.0% (R=1) |
| **Qwen4-35B-A3B ~35B-A3.3B Q4_K_M (core 4.7b; file 32.9 GB + 1.09 GB MTP, PLE excluded from active bytes)** | 1.94 GB | **236** | 27.6 | 28.9 | 10.2 | 92.4% (R=1) |
| Qwen4-35B-A3B Q2_K (core 3.4b avg; file 27.9 GB) | 1.40 GB | 300 | 37.7 | 39.5 | 14.1 | 85.6% (R=1) |

**Capacity matters as much as bandwidth:** this machine has 96 GiB RAM + 16 GB VRAM (~112 GB total, realistically
~95–100 GB for weights). Files larger than that stream from NVMe at ~1.25 GB/s, so a 300 GB checkpoint that is 35%
cacheable runs at `0.35·B/55 + 0.65·B/1.25`: e.g. Kimi K2 IQ1_M (9.54 GB/token) → ~0.15–0.2 tok/s if 112/305 is
cache-resident; even DeepSeek-V3 UD-IQ1_S (131 GB, 8.7 GB/token) is ~24% NVMe-miss → ~0.5–0.6 tok/s. The published
0.42 tok/s Kimi K2 Thinking on 128 GB RAM + RTX 4090 and 1.4–1.8 tok/s for R1 Q2_K on a 128 GB machine agree with this
order of magnitude [S; L40]. **On this rig, no public ≥671B model's 1.5–2-bit GGUF fits entirely in RAM+VRAM**
(DeepSeek-R1 IQ1_S 131 GB is the closest; 96 GiB RAM + 16 GB VRAM = 112 GB).

### 4.3 Multi-token verification / "R tokens per weight read" [C]

- **Dense:** bytes/token = `B_act/R` — linear; this is why EAGLE-3/Medusa/lookahead/speculation give 2–6× on dense models [L59].
- **MoE:** unique experts grow as `K·u(K)`, so the multiplier is not R. For a Kimi-like mix (E=384, k=8, routed experts
  f_ex=0.65 of active bytes, 8B active, 2.34 b/p, K=8): p=1.0 → 1.56× (0.648× bytes/token); p=0.95 → 1.32×; **p=0.90 →
  1.11×; p=0.85 → 0.95× (slower); p=0.80 → 0.81× (20% slower)**. For 1T-A32B (f_ex≈0.65–0.7, E=384–896) break-even is
  even higher (~90–93% per-position acceptance under uniform routing).
- **Loki Qwen4-35B-A3B CPU baseline (measured):** the CPU-only `qwen4exp` backend (f32 state,
  sequential prefill, no GPU/hybrid/MTP) measures **~7 tok/s warm prefill and ~8.8–9.4 tok/s warm
  decode** on the development machine after the OS file cache holds the active weights (cold
  first-touch ~0.5–1 tok/s), at ~3 GB/token of active weight traffic; the projection above
  (42–60 tok/s at R=1) assumes GPU/hybrid expert residency and multi-row reuse that are still
  deferred. See [QWEN4EXP_CPU.md](QWEN4EXP_CPU.md).
- For Qwen4-35B-A3B (f_ex≈0.30 because GDN/attention/head/shared dominate active bytes, K=4, h=0.4): p=1.0 → 2.16×;
  p=0.9 → **1.86×**; p=0.8 → 1.59×; p=0.7 → 1.37×. **This class is where model-provided MTP (Qwen4, GLM, MiMo, DeepSeek
  DSpark, MiniMax DSpark) is the most valuable.**
- Speculation only pays reliably when (a) acceptance is high (structured/repetitive/agentic output), (b) draft tokens
  reuse active experts (EcoSpec-style cost-aware drafts; router coactivation), or (c) experts are cache-resident [L53–L58].
  With real traces of h=0.7–0.8 on Qwen4 + MTP K=4 p=0.9: R=1 72–94 tok/s → **134–175 tok/s** [C].

### 4.4 KV-cache traffic (the other per-token term)

KV bytes read per token ≈ `L · kv_bytes_per_token` for full attention. At 32K context: Kimi K2/K2.5 MLA BF16
**70.3 KB/token (68.6 KiB; 61 layers × 576 × 2 B) → 2.30 GB/token → 3.84 ms at 600 GB/s = 58% of the 6.67 ms budget
before any weights**; 128K → 9.2 GB/token → KV alone caps at ~65 tok/s even with free weights. FP8 halves it;
Qwen4-35B-A3B (10 full-attn layers, 20 KiB/token) → 0.67 GB at 32K; MiMo-V2.6-Flash (9 global layers, 22.5 KiB/token) →
0.76 GB; Kimi K3 (27 KiB/token) → 0.91 GB; DeepSeek-V4.1-Flash (CSA2 + FP4 KV, **890 B/token**) → 0.03 GB at 32K
[L6, L66]. **Long-context 150 tok/s requires sparse/linear attention plus quantized KV, not only small weights.**

---

## 5. Prioritized research roadmap and experiment ladder (next 3–6+ months)

Detailed experiment specs, metrics, acceptance criteria, and risks: [`docs/research/experiments.md`](research/experiments.md).

| Exp | Weeks | What | Acceptance (definition of done) |
|---|---|---|---|
| **0** | 0-1 | Land 2B-1/2B-2 (implemented); inspect any downloaded model files; write target dossier (format, quant histogram, active bytes/token, file size vs 96 GiB) | Dossier complete; no support claims before load+greedy parity |
| **E1** | 1–3 | Synthetic baseline via `moe_cache_bench` + new `wide_sparse_tiny` fixture (32 layers, 256 experts top-2, Q4_K/Q6_K, cache fractions 100/50/25/10/5%); stage-split timing | Stage split ±20% reproducible; effective GB/s at 100% hit reported |
| **E2** | 3–8 | 2B-2 device-side routing + resident fast path; synthetic "trillion envelope" bench dialing active bytes 0.1–4.5 GB/token | **M0: ≥150 tok/s at ≤3.4 GB/token fully resident, ≥60% of 600 GB/s, ≤1 ms overhead**; bit-exact invariance holds |
| **E3** | 4-10 | Remaining raw low-bit WGSL experts: no standard quantized GGML type left (28 raw types implemented incl. TQ1_0/TQ2_0/NVFP4/PTQ1_0; only legacy repacked layout variants + non-quant deferred) | Parity bounds per type; >=45% of 600 GB/s resident synthetic decode; cache invariance bit-exact |
| **E4** | 6–14 | Hybrid CPU+GPU experts for Qwen4-35B-A3B (in-place CPU experts, AVX-512/VNNI + multi-token row reuse) + `qwen4_moe` adapter | **M1: ≥60 tok/s single-stream Q4_K_M without speculation; ≥100 tok/s with MTP**; greedy parity; zero expert PCIe copies |
| **E5** | 8–16 | Real expert traces; LRU vs LFU vs pinned vs layer-pinned at 2–12 GB cache; measure traffic-weighted h | **M1.5: ≥+10 pp hit over LRU on real chat/code workload; measured h replaces assumptions** (or record H4 false) |
| **E6** | 10-18 | MTP/DFlash/DSpark drafter ports; fast-path unique-expert multi-pair grouping (2C-2b); cost-aware draft selection; measure u(K), p | ≥1.5× on Qwen4 class at p≥0.7; documented break-even acceptance for 300B+; greedy-exact verification |
| **E7** | 12–20 | NVMe cold-expert tier + prefill/long-tail prefetch (never steady-state unless hit is very high) | No steady-state regression when resident; helps 300B+ cold loads; steady-state NVMe share <1% |
| **E8** | 14–24 | Real-model matrix: Qwen4-35B-A3B → MiMo-V2.6-Flash (MXFP4 raw) → GLM-5.3-Flash → MiniMax-M3.1-Flash → DeepSeek-V4.1-Flash (inspect custom format first) | Reproducible benchmark tables (synthetic vs real labeled); calculator updated with measured h/BW |

**Milestones:** **M0** synthetic 150 tok/s envelope (month 2-3) -> **M0.5** low-bit raw kernels (28 raw types implemented) -> **M1** Qwen4-A3B
60/100 tok/s (month 4) → **M1.5** trace-backed hot-set (month 4–5) → **M2** Qwen4-A3B 150 tok/s via hybrid + h≈0.7–0.8 +
MTP, or Q2_K variant; first 300B+ real numbers (month 5–6) → **M3** 1T public model at 5–10 tok/s if a ≤2.3-bit ≤100 GB
artifact can be produced (month 6+; otherwise report NVMe-bound 0.3–1.5 tok/s honestly). **Stretch/model-side:** evaluate
future ultra-sparse (≤8B active at ≥500B total) or lookup-memory-heavy checkpoints; test small-model ternary/2-bit
distillation quality; watch wgpu cooperative-matrix for prefill only.

**What shifts the envelope (honest list):** lowering active params at 1T total from 32B → ≤2–8B; native or PTQ 1.56–2.06-bit
experts with dense at ≥4–8 bits; traffic-weighted hot-set hit rate ≥50–90% on real workloads; built-in MTP with ≥80–90%
acceptance (or f_ex-dominated models like Qwen4); lookup-memory capacity (Engram/PLE/n-gram) so most params are never
streamed; sparse + quantized KV; and eliminating Loki's sync/uploads overhead. **Things that do not shift it:** faster NVMe
(the budget is <1% misses at 1.25 GB/s), larger batches (u(B) only 5–17% dedupe at B=8–32 for 1T MoE), a better PCIe ring
(CPU in-place is 2.5× better anyway), more aggressive GPU kernel micro-optimization on a 5–10 ms sync-bound path, or
prefetch/prediction that occasionally misses to NVMe.

---

## 6. Risks, ethics/honesty, open questions, and what to tell the user

**Clear statement to the user.** *"150 tok/s at trillion scale is feasible on this machine only if all of the following
hold: (1) the model activates ≤~2B params/token at 1.56–2.06 bits if streamed from RAM, or ≤~6–13B at 2 bits with ≥90%
traffic-weighted VRAM hit; (2) almost all of the 'trillion' parameters are cold routed experts or lookup memories never
touched per token; (3) steady-state NVMe misses are <0.1–1% of bytes/token; (4) per-token non-weight overhead is ≤1 ms;
(5) long context uses sparse/linear attention with quantized KV; and (6) no routed-expert-dominated speculation below
~90% acceptance. For current public 1T-class models on this hardware (RTX 4080 16 GB + 96 GiB DDR5-6000 + 1 TB NVMe),
150 tok/s is not achievable: even with 100% VRAM residency their bandwidth ceiling is ~59–65 tok/s at 2-bit (Kimi
K2.5/Kimi-class, DeepSeek-V3-class) and ~20–30 tok/s at 4.5–4.8 bits; on the real machine they are RAM-resident at
~2–8 tok/s best case and NVMe-streaming-bound at ~0.3–1.5 tok/s because their smallest 1.5–2-bit files (131–305 GB)
exceed the ~112 GB combined RAM+VRAM. What is achievable now is (a) synthetic proof of the 150 tok/s envelope on a
fully-resident small-active MoE, (b) Qwen4-35B-A3B class at ~60–100 tok/s without/with MTP, and (c) 100–190 tok/s on that
class with hot-set pinning + Q2_K/low-bit experts + MTP if real trace hit rates reach ≥70–80%."*

**Hardware limits vs solvable engineering.**
- Hardware: VRAM capacity/bandwidth (16 GB, 716.8 GB/s), dual-channel DDR5 (~50–69 GB/s measured), PCIe 4.0 x16 host-
  mediated (~22 GB/s practical), NVMe 4 KiB random (~1.25 GB/s measured), no tensor cores via wgpu 0.20 WGSL, 96 GiB RAM,
  no NVMe/GPU P2P on Windows/wgpu. No engineering trick makes 8.7–29 GB/token stream at 150 tok/s.
- Solvable: Loki's 5–10 ms/token host-routed sync floor, dense weight throughput ~235 GB/s effective (~33% of peak,
  ~2× headroom once dispatch/norm/attention overheads are counted), 10–25 GB/s effective
  CPU quant kernels (vs 55-69 GB/s possible), single-thread upload ring, remaining GPU expert formats
  (only legacy repacked layout variants + non-quant types; 28 raw GGML types are implemented), hybrid CPU expert path, missing MTP/draft
  heads, missing fast-path unique-expert dedupe / multi-pair grouping (2C-2b), missing real-arch
  adapters, missing KV sparsity/quantization, missing hot-set traces/policies.

**Unknowns pending actual model files [ ? ]:**
- **DeepSeek:** which variant is downloaded (V3.2/V4-Flash/V4.1-Flash?), and in what format — GGUF, safetensors, or a
  custom runtime artifact format mentioned in `docs/ROADMAP_MODELS.md`; Loki currently rejects DeepSeek architectures and
  cannot read legacy runtime artifacts. If it is V4.1-Flash: 552B + 196B Engram, 8B/16B active, CSA2 + FP4 KV, mHC, DSpark — a large
  adapter + probable format conversion project; disk footprint likely ~500 GB (317 GB backbone + ~196 GB Engram) →
  NVMe-bound on this rig.
- **MiMo-V2.6-Flash:** 309B/15B, MXFP4 experts (no GGUF yet; 161 GB main checkpoint) — needs an MXFP4 raw/decode path
  (Loki CPU already decodes MXFP4 blocks; GPU raw MXFP4 kernel proposed) and an adapter (hybrid SWA/global attention,
  no shared expert, sigmoid router, MTP + DFlash drafter).
- **MiniMax-M3.1-Flash:** 428B/23B, NVFP4 experts + MXFP8 dense (252 GB), MSA sparse attention, DSpark — needs NVFP4/MXFP8
  handling and conversion to GGUF or a native safetensors loader.
- **GLM-5.3-Flash:** 320B/18B, 34 KDA + 11 DSA sparse MLA, 288 top-8 + shared, FP8 (320 GB) — needs KDA/DSA kernels and
  FP8 handling.
- **Qwen4-35B-A3B:** GGUF exists (Q4_K_M 32.9 GB, Q2_K 27.9 GB); needs adapter (`qwen4_moe`): Gated DeltaNet, Qwen Sparse
  Attention + indexer, shared expert, 4-stream gated residual, PLE n-gram lookup, MTP, optional vision tower. **This is
  the recommended first real target.**
- File quant types, shared-expert widths, per-layer expert widths, routing details (sigmoid/group/noaux bias/scaling),
  tokenizer/vocab, tied embeddings, and whether MTP draft heads are separately loadable must be read from actual files.

**Risks and honesty:**
- **Quality:** 1.56–2.06 bpw post-training quantization of dense/attention layers degrades quality; a "150 tok/s" number
  obtained by quantizing attention to 2-bit would be misleading. Keep dense/attention/shared at ≥4–8 bits and quantize
  routed experts aggressively; report KLD/perplexity or task checks.
- **Speculation:** it can make MoE slower (p<0.85 on routed-expert-dominated models); gate adaptively and measure u(K).
- **Synthetic vs real:** the 150 tok/s synthetic milestone (M0) proves only the hardware envelope, not model quality or
  real-model speed; all docs must label synthetic vs real and model vs measured.
- **No fabricated numbers:** every external claim above is in `literature.md` with a URL/arXiv ID; numbers tagged [S]
  (practitioner reports, model-size aggregators) are not independently verified; [C] numbers are model outputs that should
  be replaced by measurements as E1–E8 run.

---

## 7. Citations

Full annotated bibliography with links: [`docs/research/literature.md`](research/literature.md). Primary sources most
load-bearing for the verdict:

- **Hardware/platform:** TechPowerUp RTX 4080 and Ryzen 9 7950X pages; NVIDIA RTX 4080 product page; PC Watch 9950X/7950X
  memory bandwidth; rigaya 7950X memory measurements; Crucial P3 Plus (CT1000P3PSSD8) product page; local `loki-io`
  README; wgpu v0.20.0 release notes, wgpu `Features` docs and CHANGELOG, WGSL spec, wgpu cooperative-matrix docs.
- **Models:** DeepSeek-V2 arXiv:2405.04434; DeepSeek-V3 arXiv:2412.19437; DeepSeek-V3.2 arXiv:2512.02556; DeepSeek-V4
  arXiv:2606.19348; DeepSeek-V4.1-Flash arXiv:2609.19969; Kimi K2 arXiv:2507.20534; Kimi K2.5 HF card + arXiv:2602.02276;
  Kimi K3 arXiv:2607.24653; Qwen3 arXiv:2505.09388; Qwen4-35B-A3B HF card/blog/config + ggml-org GGUF card; GLM-5.3-Flash
  blog/docs; MiMo-V2.6 arXiv:2610.11959 + Google Cloud card; MiniMax-M3.1-Flash docs/HF card; Ling 2.0 arXiv:2510.22115;
  Ring-1T arXiv:2510.18855; gpt-oss-120b HF card/model card; Meta Llama 4 blog; LongCat-2.5 HF card/Meituan blog.
- **Quantization:** BitNet b1.58 arXiv:2402.17764; BitNet b1.58 2B4T arXiv:2504.12285; ParetoQ (NeurIPS 2025); BITCOS
  arXiv:2609.16338; llama.cpp Tensor-Encoding-Schemes wiki + perplexity README; Unsloth Dynamic 1.58-bit blog and
  Dynamic 3.0 docs; OCP MX spec; NVFP4 arXiv:2509.25149; MXFP4 PTQ arXiv:2509.23202 and arXiv:2611.32873; AQLM
  arXiv:2401.06118; QuIP# arXiv:2402.04396; QTIP arXiv:2406.11235.
- **Systems/speculation/KV:** KTransformers SOSP'25 (DOI 10.1145/3731569.3764843); ik_llama.cpp repo/discussion;
  PowerInfer arXiv:2312.12456; PowerInfer-2 arXiv:2406.06282; MoE-Infinity arXiv:2401.14361; Pre-gated MoE arXiv:2308.12066;
  fMoE arXiv:2502.05370; Diff-MoE (DOI 10.1145/3712285.3759903); Mixtral-Offloading arXiv:2312.17238; in-depth caching
  arXiv:2511.05814; SpecPrefetch arXiv:2607.24787; FlexGen arXiv:2303.06865; DeepSpeed-Inference arXiv:2207.00032; Petals
  arXiv:2209.01188; SpecMoE arXiv:2604.10152; SP-MoE arXiv:2510.10302; EcoSpec arXiv:2607.12696; Cascade arXiv:2506.20675;
  arXiv:2610.38981; arXiv:2609.22471; Medusa arXiv:2401.10774; EAGLE arXiv:2401.15077; EAGLE-2 arXiv:2406.16858; EAGLE-3
  arXiv:2503.01840; Lookahead arXiv:2402.02057; LayerSkip arXiv:2404.16710; TEAL arXiv:2408.14690; SVDP arXiv:2603.14110;
  LLaDA2.0 arXiv:2512.15745; Mercury arXiv:2506.17298; KIVI arXiv:2402.02750; PolarQuant arXiv:2502.02617; TurboQuant
  arXiv:2504.19874.
- **Local Loki docs:** `docs/MOE_GPU.md`, `docs/MOE_PHASE2B_DESIGN.md`, `docs/MOE_CPU.md`, `docs/PORTING.md`,
  `docs/PAGED_KV.md`, `docs/MFLASHKV_WINDOWS.md`, `docs/ROADMAP_MODELS.md`, `crates/loki-io/README.md`.
