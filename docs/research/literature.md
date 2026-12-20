# Literature & State-of-the-Art Survey (supporting file for `docs/RESEARCH_TRILLION_SCALE.md`)

Compiled 2026-12-20 for branch `research/trillion` (base `f714a73`). Every entry below was checked against a
primary source (paper/arXiv, model card/repo, official spec, vendor page) unless explicitly marked
**[secondary]** or **[unverified]**. Claims in the main report cite these keys as `[L#]`.

Evidence tags: **[P]** peer-reviewed/published venue · **[A]** arXiv/preprint/tech report ·
**[M]** model card / official repo / spec / vendor documentation · **[S]** secondary reporting or practitioner
benchmark (use with care; not independently reproduced).

---

## A. Model architectures, active ratios, and 2025–2026 trillion-class landscape

| Key | Source | Why it matters here |
|---|---|---|
| L1 | **[A]** DeepSeek-V2, arXiv:2405.04434 (https://arxiv.org/abs/2405.04434) | Introduces MLA (low-rank KV joint compression) + DeepSeekMoE; reports 93.3% KV-cache reduction and 236B total / 21B active. |
| L2 | **[A]** DeepSeek-V3 Technical Report, arXiv:2412.19437 (https://arxiv.org/abs/2412.19437) | 671B total / 37B active; 61 layers, hidden 7168; 1 shared + 256 routed experts, 8 active, expert width 2048; MLA (kv_lora 512 + RoPE 64); MTP depth 1; FP8 training; 14.8T tokens. |
| L3 | **[A]** DeepSeek-R1, arXiv:2501.12948 | Reasoning model on the same 671B/37B backbone. |
| L4 | **[A]** DeepSeek-V3.2, arXiv:2512.02556; DeepSeek-V3.2-Exp paper/model card (https://github.com/deepseek-ai/DeepSeek-V3.2-Exp) | Same 671B/37B; adds DeepSeek Sparse Attention (lightning indexer + top-k token selection, k=2048; FP8 indexer), $O(Lk)$ core attention. |
| L5 | **[A]** DeepSeek-V4, arXiv:2606.19348 (preview tech report, Apr 2026) | V4-Pro 1.6T/49B (61 layers, 384 routed top-6 + 1 shared, expert width 3072) and V4-Flash 284B/13B (43 layers, 256 routed top-6 + 1 shared, width 2048); hybrid CSA (m=4, top-k 512/1024) + HCA (m'=128); mHC 4 streams; Muon. |
| L6 | **[A]** DeepSeek-V4.1-Flash, arXiv:2609.19969 (https://arxiv.org/html/2609.19969) | 552B backbone + 196B Engram hash-table memory; 40 layers Causal Encoder–Decoder (20+20); 384 routed top-6 + 1 shared; 8B active prefill / 16B decode; CSA2 cross-layer KV reuse + FP4 KV cache → 890 bytes/token global KV; MXFP4 experts, MXFP8 rest; DSpark draft head. |
| L7 | **[A]** Kimi K2, arXiv:2507.20534 (v2 Feb 2026) | 1.04T total / 32.6B active; 61 layers (1 dense), hidden 7168, expert width 2048, 384 routed top-8 + 1 shared, MLA; sparsity-48 scaling law (iso-loss FLOPs −1.69×/−1.39×/−1.15× vs sparsity 8/16/32); 15.5T tokens. |
| L8 | **[M]** Kimi K2.5 model card (https://huggingface.co/moonshotai/Kimi-K2.5) and arXiv:2602.02276; K2.6/K2.7-Code referenced on the same Hub org | K2.5: 1T/32B, 61 layers, 384 experts top-8 + 1 shared, MLA, 256K ctx, 400M MoonViT; 4-bit experts in the release (BF16 rest) per **[S]** architecture counts (https://llmanatomy.com/model/kimi-k2.5/). |
| L9 | **[A]** Kimi K3, arXiv:2607.24653 (tech report PDF at https://github.com/MoonshotAI/Kimi-K3) | 2.78T total / 104.2B active; 93 layers (69 KDA + 24 Gated MLA); 896 routed top-16 + 2 shared; Stable LatentMoE (latent width 3584, expert width 3072); AttnRes; MXFP4 weights / MXFP8 activations QAT; 1M ctx. |
| L10 | **[A]** Qwen3 Technical Report, arXiv:2505.09388 | Qwen3-235B-A22B (94 layers, 128 experts top-8, no shared expert) and Qwen3-30B-A3B (48 layers, 128 top-8); GQA, QK-Norm. |
| L11 | **[M]** Qwen4-35B-A3B model card (https://huggingface.co/Qwen/Qwen4-35B-A3B), config.json, HF blog (https://huggingface.co/blog/qwen4), ggml-org GGUF card (https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), SGLang cookbook | ~35B text backbone, ~3B active (~3.3–3.8B counted), + ~20.5B per-layer n-gram embedding (PLE, 10M bigram/trigram entries at layer 2) + ~2B MTP; 56.8B stored; 40 layers = 30 Gated DeltaNet + 10 Qwen Sparse Attention (3:1), 256 routed top-8 + 1 shared, expert width 512, hidden 2048; 1M ctx; BF16 106 GiB / FP8 56 GiB / NVFP4 44 GiB; GGUFs: Q2_K 27.9 GB, Q4_K_M 32.9 GB (+1.09 GB MTP Q4_0), PLE at IQ4_NL. |
| L12 | **[M]** GLM-5.3-Flash blog (https://z.ai/blog/glm-5.3-flash), docs (https://docs.z.ai/guides/vlm/glm-5.3-flash), vLLM recipe; **[S]** layer-by-layer counts (gangliao.ai/books/glm-5-3/flash, flozi.net) | 320B total / 18B active (~17.4B text-stack active counted); 45 layers (+1 MTP) = 34 KDA linear attention + 11 DSA sparse MLA; 288 routed top-8 + 1 shared, expert width 2048, hidden 4096; 3 dense lead layers; FP8 checkpoint (+BF16); 1M ctx. GLM-5.3 itself: 744B/40B. |
| L13 | **[A]** MiMo-V2.6 tech report, arXiv:2610.11959; **[M]** Google Cloud model card (https://console.cloud.google.com/agent-platform/publishers/xiaomimimo/model-garden/mimo-v2.6) | MiMo-V2.6-Flash 309B/15B (48 layers: 39 SWA-128 + 9 global; hidden 4096; 256 routed top-8, no shared; 1 dense layer; MTP + 5-layer DFlash drafter; MXFP4 QAT in mid-training/RL; 1M ctx). MiMo-V2.6-Pro 1.02T/42B (70 layers, 384 top-8, hidden 6144). Flash MXFP4 checkpoint ≈161 GB, Pro ≈527 GB **[S]** (kgptalkie.com teardown). |
| L14 | **[M]** MiniMax-M3.1-Flash docs (https://platform.minimax.io/docs/guides/local-deploy-m3-1-flash), HF model card, vLLM/SGLang recipes; **[S]** laozhang.ai size analysis | ~428B total / ~23B active; 60 layers (3 dense + 57 MoE); 128 routed top-4 + 1 shared, shared/routed width 3072, hidden 6144; MiniMax Sparse Attention (MSA) in all layers; NVFP4 experts + MXFP8 dense (QAT); BF16/FP8 head/embeddings; bundled DSpark draft; repo ≈252.4 GB. |
| L15 | **[M]** Ling-1T (https://huggingface.co/inclusionAI/Ling-1T) and Ring-1T (https://huggingface.co/inclusionAI/Ring-1T); **[A]** Ling 2.0 arXiv:2510.22115, Ring-1T arXiv:2510.18855 | 1T total / 50–51B active; 80 layers, hidden 8192; 256 routed top-8 + 1 shared; 4 dense layers; GQA; MTP; FP8 training; 128K ctx. |
| L16 | **[M]** gpt-oss-120b / gpt-oss-20b HF cards (https://huggingface.co/openai/gpt-oss-120b) and OpenAI model card PDF (https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf) | 120b: 117B total / 5.1B active, 36 layers, 128 experts top-4, native MXFP4 experts (4.25 bpw), 60.8 GiB checkpoint; 20b: 21B/3.6B, 12.8 GiB. |
| L17 | **[M]** Meta AI blog "The Llama 4 herd" (https://ai.meta.com/blog/llama-4-multimodal-intelligence/, Apr 5 2025) | Scout 109B/17B (16 experts), Maverick 400B/17B (128 experts), Behemoth ~2T total / 288B active / 16 experts — still training at announcement. **[S]** as of Dec 2026 Behemoth weights were never released (siliconpost.tech, ai-tldr.dev). |
| L18 | **[M]** LongCat-2.5 HF card (https://huggingface.co/meituan-longcat/LongCat-2.5) + Meituan tech blog (https://tech.meituan.com/2026/11/02/Meituan-LongCat-2.5.html) | 1.6T total / ~48B active; 38 layers × 2 (76 MLA + LSA), hidden 8192; 768 routed top-12 + 128 identity zero-experts; 3 MTP; n-gram tables (~135B); W4A4 INT4 checkpoint 1.34 TB / BF16 3.56 TB; MSA/LSA index reuse. |
| L19 | **[S]** Model-size tables: vramglass.com/model/kimi/k2 (Kimi K2 GGUF sizes), Sebastian Raschka architecture gallery (active-parameter ratio, Dec 2026); deepinfra blog; gradually.ai LLM statistics 2026 | Used only for: Kimi K2 file sizes (UD-IQ1_M 304.8 GB, UD-Q2_K_XL 383.6 GB, UD-Q3_K_XL 452.4 GB, Q4_K_M 621.3 GB), and the broader Dec 2026 trillion-class set (Mistral Large 4 ~1T/49–52B; Qwen3.8-2.4T-A95B; MiniMax M4 2.74T-A66B; Amazon Ergo 1.1T/55B; Inkling 2 Small 594B/17B; Muse Spark Open 816B/42B; DeepSeek-V4-Pro 1.6T/49B; Kimi K3 2.8T/104B). Treat exact figures as secondary. |
| L20 | **[S]** KGP Talkie "MiMo V2.6 Pro and Flash teardown" (kgptalkie.com), OrcaRouter MiMo-V2.6-Flash post; RMBench / Artificial Analysis model pages | File sizes (MiMo-V2.6-Flash ~161 GB MXFP4; Pro ~527 GB), serving throughput reference points. Secondary. |

**Key structural facts extracted from the primary sources:** the lowest active share among *open ≥300B* models is
DeepSeek-V4.1-Flash (16B decode / 8B prefill of 552B + 196B lookup memory = 2.1–2.9%) and Inkling 2 Small (17B/594B
≈ 2.9% **[S]**); among *≥1T* open models it is Kimi K2/K2.5/K2.6 (32.6B/1.04T = 3.1%), GLM-5.3-Flash is 5.6% at
320B, MiMo-V2.6-Pro is 4.1% at 1.02T, DeepSeek-V4-Pro is 3.1%, Kimi K3 is 3.7%, LongCat-2.5 is 3.0%. **No public
trillion-total model as of 2026-12-20 activates fewer than ~32B parameters per token.** Very large parameter
counts increasingly come from sparse-lookup memories (DeepSeek-V4.1-Flash Engram 196B; Qwen4 PLE 20.5B; LongCat-2.5
n-gram tables), not from per-token routed experts.

---

## B. Ultra-low-bit quantization (PTQ, QAT, formats, codebooks)

| Key | Source | Notes |
|---|---|---|
| L21 | **[A]** BitNet b1.58 ("The Era of 1-bit LLMs"), arXiv:2402.17764; BitNet, arXiv:2310.11453 | Ternary weights {-1,0,1}; matches FP16 at same size/tokens (authors). |
| L22 | **[A]** BitNet b1.58 2B4T Technical Report, arXiv:2504.12285 | 2.4B params trained on 4T tokens, W1.58A8; 0.4 GB non-embedding memory; CPU decode 29 ms/token on i7-13800H 8 threads; open weights + bitnet.cpp. |
| L23 | **[A]** bitnet.cpp CPU kernels, arXiv:2410.16144 and arXiv:2502.11880; **[S]** independent RAPL measurement (zenn.dev/keison8864, Jun 2026) | Official claims up to 6.17× x86 speedup (microsoft/BitNet README); third-party i7-14700KF 8 threads: 50.7 tok/s vs Qwen2.5-1.5B Q8_0 41.5 tok/s, 1.96 vs 2.47 J/token — bandwidth-driven, not 6× in that setup. |
| L24 | **[P]** ParetoQ, NeurIPS 2025 (https://papers.nips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf) | Unified 1/1.58/2/3/4-bit comparison; ternary & 2-bit beat binary and are competitive with 4-bit at small sizes. |
| L25 | **[A]** "Breaking the 1.58-bit Barrier for Ternary LLMs" (BITCOS), arXiv:2609.16338 | Measures 29 ternary LLMs; zero density up to 51.5%; bitmap+sign layout 2−z bits/weight; effective 1.49–1.83 bpw incl. scale for BitNet/Bonsai/CAT-Q/ParetoQ/TriLM. |
| L26 | **[A]** BitNet Distillation (BitDistill), arXiv:2510.13998 | Distilling FP LLMs to 1.58-bit; notes naive QAT degrades as size grows; reports ~2.65× CPU inference speedup on downstream tasks. |
| L27 | **[M]** llama.cpp tensor encoding wiki (https://github.com/ggml-org/llama.cpp/wiki/Tensor-Encoding-Schemes) and PRs #4773, #4856, #5453, #6302 | GGML bpw: Q2_K 2.625, Q3_K 3.4375, IQ2_XXS 2.0625, IQ2_XS 2.3125, IQ2_S 2.5625, IQ3_XXS 3.0625, IQ4_XS 4.25, IQ1_S 1.5625, IQ1_M 1.75, TQ1_0 ~1.69? (ternary trellis), Q4_K 4.5, Q6_K 6.5625, Q8_0 8.5. IQ types need an importance matrix (imatrix) for quality. |
| L28 | **[M]** llama.cpp perplexity README (https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) | Small-model quality cliff in the README's perplexity table: iq1_S PPL 58.1 (WT 1m) vs q2_K 9.75 vs iq2_XS 10.76 vs iq2_XXS 14.09 (model not named in the snippet; treat as small dense model). 1.5–2 bpw PTQ is only usable on large/MoE models with imatrix + selective higher-bit layers. |
| L29 | **[M]** Unsloth "Run DeepSeek-R1 Dynamic 1.58-bit" (https://unsloth.ai/blog/deepseekr1-dynamic) | 671B R1 dynamic GGUFs: UD-IQ1_S 131 GB ("Fair"), UD-IQ1_M 158 GB ("Good"), UD-IQ2_XXS 183 GB, UD-Q2_K_XL 212 GB; ~88% of weights are MoE. |
| L30 | **[S]** Unsloth fork PR #61 "IQ1_XS/XXS/XXXS" (2026-08-03) | Kimi-K3 2.78T experts-only quants: IQ1_S 553.2 GiB (KLD 0.565, top-p 78.9), IQ1_XS 513.6 GiB (KLD 0.690), IQ1_XXS 474.0 GiB (KLD 0.876), IQ1_XXXS 434.3 GiB (KLD 1.110, PPL 4.49 vs 2.58). Explicit "cliff" warning below 1.56 bpw. |
| L31 | **[M]** Unsloth Dynamic 3.0 GGUFs docs (https://unsloth.ai/docs/basics/dynamic-3.0-ggufs) | Vendor claims 10–15% accuracy gains at equal size for Qwen3.8-27B, DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next (Nov 2026); model-specific mixed bit allocation is now standard practice. |
| L32 | **[M]** OCP Microscaling Formats (MX) v1.0 spec (https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/); **[A]** Microscaling Data Formats, arXiv:2310.10537 | MXFP4 = E2M1 elements, block 32, E8M0 scale → 4.25 bits/element. MXFP8 = block-32 FP8 (E4M3/E5M2), E8M0. |
| L33 | **[A]** NVFP4 pretraining, arXiv:2509.25149; **[M]** NVIDIA NVFP4 blog (https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference) | NVFP4 = E2M1 elements, block 16, E4M3 scale + FP32 tensor scale = 4.5 bits/element; 12B model trained on 10T tokens; relative error ~1.5% (NVFP4) vs ~2.5% (MXFP4) in that study. |
| L34 | **[A]** Bridging the Gap … Microscaling FP4, arXiv:2509.23202 (MR-GPTQ); **[A]** "MXFP4 for LLM Inference: Complementary PTQ Techniques", arXiv:2611.32873 (Nov 2026) | FT/PTQ for MXFP4 benefits from rotation (Hadamard) + error-correcting PTQ; NVFP4 4.5 bpw vs MXFP4 4.25 bpw; Midmax calibration-free scale selection for MXFP4 power-of-two scales. |
| L35 | **[A]** AQLM, arXiv:2401.06118; QuIP#, arXiv:2402.04396; QTIP, arXiv:2406.11235 | 2-bit vector/codebook PTQ: AQLM additive 8-D codebooks (expensive decode), QuIP# E8 lattice codebook (~1 KiB, fast), QTIP trellis codes (best quality, lookup cost), 2-bit Llama-2-70B class results. Decode requires table lookups that map poorly to plain WGSL/f32 ALUs. |
| L36 | **[A]** VPTQ, EMNLP 2024 (https://aclanthology.org/2024.emnlp-main.467.pdf) | Notes QuIP#-style incoherence transforms add inference compute; vector quantization quality vs throughput trade-off. |

---

## C. Systems: offloading, expert caching/prefetch, speculative decoding for MoE

| Key | Source | Notes |
|---|---|---|
| L37 | **[M]** llama.cpp (https://github.com/ggml-org/llama.cpp) | mmap disk offload, `-ot` tensor overrides to keep expert tensors on CPU, `--n-cpu-moe`, MoE-aware quant handling; upstream Vulkan/CPU backends. |
| L38 | **[M]** ik_llama.cpp fork (https://github.com/ikawrakow/ik_llama.cpp), Discussion #164 (https://github.com/ikawrakow/ik_llama.cpp/discussions/164) | AVX-512 IQK repacking, trellis/ternary types, MoE dynamic expert cache (`--moe-cache-mib`), MTP/DFlash/self-speculation, fused MoE; Discussion #164: on Ryzen 7950X ik_llama.cpp slowest quant prefill beats llama.cpp fastest; tg gains 1.1–2.1× at 2 threads, e.g. Q2_K 11.33→17.10 tok/s. |
| L39 | **[M]** Hugging Face blog "Performant local MoE CPU inference with GPU acceleration in llama.cpp" (Jan 30 2026, https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide) | Practical flagship-MoE offload guide (flags, expert placement, A3B on consumer GPUs). |
| L40 | **[S]** Practitioner benchmarks: Reddit r/LocalLLaMA (Nov 2025) Kimi K2 Thinking 1T-A32B UD-Q3_K_XL on i9-13900KS + 128 GB DDR5-4800 + RTX 4090 → **0.42 tok/s**; DeepSeek V3.1 671B UD-Q4_K_XL → 0.34 tok/s; gpt-oss-120b MXFP4 → 25.5 tok/s; Qwen3-30B-A3B Q4 → ~200 tok/s (with 128 GB RAM, suspiciously high — likely partially GPU/other config; do not rely on it). ik_llama.cpp + MTP report: Qwen3.6-35B-A3B IQ4_XS on RTX 4070 Super 12 GB + Ryzen 7 9700X + 48 GB DDR5-6000 → **110 tok/s** decode. Jim Liddle ik_llama.cpp vs llama.cpp on Ryzen AI 9 HX 370: Qwen3.5-35B-A3B Q5_K_S CPU-only 13.06 → 22.74 tok/s (+74%). llama.cpp issue #19480: Qwen3-Coder-Next 80B-A3B Q4_K_M 7.74 tok/s vs 20–30+ tok/s expected from bandwidth math (≈3–4× engine gap). |
| L41 | **[P]** KTransformers, SOSP 2025, DOI 10.1145/3731569.3764843; **[M]** GitHub kvcache-ai/ktransformers | AMX/AVX-512 expert kernels + CUDA-graph async scheduling + expert deferral; 4.62–19.74× prefill and 1.25–4.09× decode speedups vs existing systems (paper). DeepSeek-V3/R1 Q4_K_M on 14 GB VRAM + 382 GB DRAM: prefill 54–286 tok/s, decode 8.73–13.69 tok/s (single→dual socket Xeon); llama.cpp 4.51 tok/s on 2×32 cores. Kimi-K2 Q4_K_M: ~10 TPS single-socket / ~14 TPS dual-socket with ~600 GB DRAM. DeepSeek-V4-Flash MXFP4 hybrid tutorial: 20+ tok/s on a single RTX 5090 + server CPU; v0.6.2 validated on 8× RTX 5090. |
| L42 | **[P]** PowerInfer, SOSP 2024 / arXiv:2312.12456 | Hot/cold neuron split (GPU vs CPU), activation sparsity (ReLU-family 90–98%; SwiGLU 40–53%); 13.20 tok/s avg, peak 29.08 tok/s on RTX 4090 incl. OPT-175B; up to 11.69× vs llama.cpp. |
| L43 | **[A]** PowerInfer-2, arXiv:2406.06282 | Smartphone LLM serving; neuron clusters; 47B model at 11.68 tok/s on a smartphone; sparsity collapses with batch (batch 32 → ~75% neurons active). |
| L44 | **[P/A]** MoE-Infinity, arXiv:2401.14361 (ICML'24 / v3) | Request-level expert activation matrix (EAM), trace-based prefetch + cache; 3.1–16.7× per-token latency improvement over vLLM/Ollama/DeepSpeed/BrainStorm on personal machines. |
| L45 | **[A]** Pre-gated MoE, arXiv:2308.12066 (ISCA'24) | Pre-gating next block's experts from current hidden state; overlaps migration; expert caching policies (LIFO/LFU/LRU) evaluated. |
| L46 | **[A]** fMoE, arXiv:2502.05370 (EuroSys'25) | Fine-grained per-layer expert prefetch; hit-rate gains +14%/+37%/+68% over Mixtral-Offloading / ProMoE / MoE-Infinity. |
| L47 | **[P]** Diff-MoE, SC'25, DOI 10.1145/3712285.3759903 | Priority-driven differential expert caching + lightweight next-layer predictor; 2.74× vs DeepSpeed, 2.22× vs Pre-gated MoE, 1.55× vs MoE-Infinity throughput. |
| L48 | **[A]** HOBBIT, arXiv:2411.01433 | Mixed-precision expert offloading (replace cache-miss experts with low-precision copies); token-level loading, layer-level prefetch, sequence-level caching. |
| L49 | **[A]** Fast Inference of MoE with Offloading (Mixtral-Offloading), arXiv:2312.17238 | LRU expert cache + speculative expert loading (60–80% recall from hidden-state gating) + mixed 2–4-bit quantization; Mixtral-8x7B on RTX 3060 12 GB / T4 at ~2.1–2.3 tok/s. |
| L50 | **[A]** In-depth Analysis on Caching and Prefetching in MoE Offloading, arXiv:2511.05814 | Traces; LFU significantly better than LRU; speculative expert prefetch potential. |
| L51 | **[A]** SpecPrefetch, arXiv:2607.24787 | Lightweight layer-specific adapters predicting next-layer expert priorities for async prefetch, native router preserved. |
| L52 | **[A]** FlexGen, arXiv:2303.06865 (ICML'23); **[A]** DeepSpeed-Inference / ZeRO-Inference, arXiv:2207.00032; **[A]** Petals, arXiv:2209.01188; **[M]** AirLLM (https://github.com/lyogavin/airllm) | The classic GPU+CPU+NVMe hierarchy: FlexGen OPT-175B 1.12 tok/s on one 16 GB T4 at effective batch 144 (throughput-oriented, latency-insensitive); ZeRO-Inference offloads weights to CPU/NVMe; Petals is collaborative multi-party inference (~1 step/s on BLOOM-176B); AirLLM uses layer-wise mmap streaming for single-GPU big-model inference. All illustrate that single-stream 150 tok/s is a different regime from throughput batching. |
| L53 | **[P]** SpecMoE, DAC 2026, arXiv:2604.10152 | Self-assisted speculative decoding for offloaded MoE: use 4 draft experts per MoE block as a draft model, γ=10, greedy verification; up to 4.30× throughput and lower memory/interconnect bandwidth. |
| L54 | **[A]** SP-MoE, arXiv:2510.10302 (Nov 2025) | SD-aware expert prefetching + cutoff-layer policy + pipelined runtime for MoE offload. |
| L55 | **[A]** EcoSpec, arXiv:2607.12696 (Jul 2026) | Cost-aware draft-tree selection using predicted marginal expert activation cost; up to 1.62× speedup on DeepSeek-V3.1 671B, Qwen3-235B-A22B, GPT-OSS-120B. |
| L56 | **[A]** Cascade, arXiv:2506.20675 (Jun 2025) | Utility-driven speculation for MoE serving: speculation utility = token gains / verification cost; periodic test/set phases. |
| L57 | **[A]** "Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models", arXiv:2610.38981 (Oct 2026) | 10 sparse MoE models 30B–1T; fine-grained models show higher speedup at low batch; verification cost governed by activated-expert bytes and temporal overlap across draft tokens. |
| L58 | **[A]** "Efficient MoE with Speculative Decoding via Expert Coactivation", arXiv:2609.22471 (Sep 2026) | Router design affects how many unique experts a speculative verification batch touches (expert coactivation), hence transfer cost. |
| L59 | **[A]** Original speculative decoding: Leviathan et al., arXiv:2211.17192; Chen et al., arXiv:2302.01318. Medusa, arXiv:2401.10774. EAGLE, arXiv:2401.15077; EAGLE-2, arXiv:2406.16858; EAGLE-3, arXiv:2503.01840. Lookahead, arXiv:2402.02057. | Dense-model speculative decoding: weights are read once for a verified block; EAGLE-3 reports 4.4–6.5× speedups on dense 8B/13B. Prompt-lookup (PLD, Saxena 2023) is the n-gram baseline. |
| L60 | **[A/P]** LayerSkip, arXiv:2404.16710 (ACL'24); CALM, arXiv:2310.01840 (NeurIPS'23); SWIFT, arXiv:2410.06916; CLaSp, ACL 2025 (https://aclanthology.org/2025.acl-long.1525.pdf) | Early-exit / layer-skip self-speculative decoding: 1.2–2.2× speedups, no extra weights, but trained or calibrated per model. |
| L61 | **[P/A]** Deja Vu, ICML 2023 (https://proceedings.mlr.press/v202/liu23am.html); TEAL, arXiv:2408.14690; ShadowLLM, EMNLP 2024; SVDP, arXiv:2603.14110 | Contextual/activation sparsity: 40–50% model-wide training-free sparsity (TEAL, up to 1.8× at 50%), up to 1.8× decode with 90%-sparse FFNs (SVDP, Mar 2026, CUDA/CANN kernels). Not free: sparse-gather kernels needed; MoE already provides structured sparsity. |
| L62 | **[A/P]** Diffusion/parallel-decoding LMs: LLaDA, arXiv:2502.09992; Mercury, arXiv:2506.17298; LLaDA2.0, arXiv:2512.15745; Fast-dLLM v2, ICLR 2026; HERALD, arXiv:2606.21633; survey arXiv:2508.08712 | Multi-token-per-forward generation via masked diffusion / block diffusion. LLaDA2.0-flash is a 100B MoE dLLM; LLaDA2.0-flash-CAP reaches 535 TPS (SGLang, TP8 H20) vs AR baselines 237–258 TPS **(vendor benchmark, different serving setup)**. Requires diffusion-trained/QAT checkpoints — not a drop-in for AR MoE checkpoints. |

---

## D. KV cache & attention compression

| Key | Source | Notes |
|---|---|---|
| L63 | **[P/A]** KIVI, arXiv:2402.02750 (ICML'24) | Tuning-free 2-bit KV: per-channel K, per-token V; 2.6× peak memory reduction, 2.35–3.47× throughput. |
| L64 | **[A/P]** PolarQuant, arXiv:2502.02617 (AISTATS 2026); TurboQuant, arXiv:2504.19874 (ICLR 2026); Google Research blog (Mar 24 2026) | Polar rotation + quantized radius/angle; TurboQuant reaches near-neutral quality at 3.5 bits/channel (2.5 marginal); QJL residual for unbiased inner products. |
| L65 | **[A]** DeepSeek-V4.1-Flash, arXiv:2609.19969 | FP4 main KV (E2M1 + one E4M3 scale per 16 channels) + CSA2 cross-layer sharing → 890 bytes/token global KV (1/4 of V4-Flash), SWA bounded replay for local window. |
| L66 | **[M/S]** Per-model KV calculators: LLM Anatomy (https://llmanatomy.com/model/kimi-k2.5/), Raschka gallery, dev.to Qwen4 KV analysis | Kimi K2/K2.5 MLA ≈ 70.3 KB (68.6 KiB)/token (BF16; 61 layers × 576 × 2 B); Qwen4-35B-A3B ≈ 20 KiB/token (only 10 full-attention layers keep KV) + ~60 MiB fixed linear-attention state; MiMo-V2.6-Flash ≈ 22.5 KiB/token BF16 (9 global layers); Kimi K3 ≈ 27 KiB/token (24 MLA layers + KDA state). Secondary arithmetic consistent with published layer shapes. |

---

## E. Hardware & platform facts

| Key | Source | Notes |
|---|---|---|
| L67 | **[M]** TechPowerUp RTX 4080 specs (https://www.techpowerup.com/gpu-specs/geforce-rtx-4080.c3888); NVIDIA RTX 4080 page (https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4080-family/) | AD103, 9728 shaders, 304 tensor cores, 76 SMs; 16 GB GDDR6X, 256-bit, 716.8 GB/s; L2 **64 MB** (note: the prompt's 48 MB is low); FP32/FP16 shader 48.74 TFLOPS; tensor FP16 194.9 TFLOPS (FP16 acc) / 97.47 (FP32 acc); INT8 389.9 TOPS; FP8 389.9 TFLOPS; PCIe 4.0 x16. |
| L68 | **[M]** TechPowerUp Ryzen 9 7950X (https://www.techpowerup.com/cpu-specs/ryzen-9-7950x.c2846); **[S]** rigaya blog memory measurements (https://rigaya34589.blog.fc2.com/blog-entry-1565.html); PC Watch 9950X/7950X review (https://pc.watch.impress.co.jp/docs/column/hothot/1615930.html); Chips and Cheese Zen 4 (https://chipsandcheese.com/p/amds-zen-4-part-3-system-level-stuff-and-igpu) | 16C/32T Zen 4, 64 MB L3; official DDR5-5200 dual-channel → 83.2 GB/s; DDR5-6000 → 96 GB/s theoretical; measured 7950X read ~49.5 GB/s at DDR5-5200 (AIDA64, PC Watch) and up to ~68.8 GB/s at DDR5-6000 (rigaya; single-thread ~48 GB/s); DDR5-6000 sweet spot. **Local quick measurement (this machine, 2×48 GiB DDR5-6000): 512 MiB Buffer.BlockCopy/memmove = 56.9 GB/s combined R+W.** |
| L69 | **[M]** Crucial P3 Plus 1 TB (CT1000P3PSSD8) product page (https://www.crucial.com/ssd/p3-plus/CT1000P3PSSD8); local `crates/loki-io/README.md` measurements | Rated 5,000/4,200 MB/s sequential. Measured on this machine (unbuffered, `loki-io`): random 4 KiB read QD1 56.5 MiB/s, QD16 438.4, QD64 952.2, QD256 1,272.6 MiB/s (325,797 IOPS, 3.07 µs/req); sequential 4 KiB QD256 805.9 MiB/s; buffered 64 KiB read ~4.0 GB/s. |
| L70 | **[M]** wgpu 0.20.0 release notes (https://github.com/gfx-rs/wgpu/releases/tag/v0.20.0); wgpu Features docs (https://wgpu.rs/doc/wgpu/struct.Features.html); wgpu CHANGELOG (https://github.com/gfx-rs/wgpu/blob/trunk/CHANGELOG.md); WGSL spec (https://www.w3.org/TR/WGSL) | wgpu 0.20 added native-only `SUBGROUP` ops (behind `Features::SUBGROUP`); `SHADER_F16`/`enable f16` available in wgpu (Vulkan/DX12/Metal); WGSL `packed_4x8_integer_dot_product` (`dot4U8Packed`/`dot4I8Packed`) exists as a WGSL extension; `EXPERIMENTAL_COOPERATIVE_MATRIX` (tensor cores via `VK_KHR_cooperative_matrix`, f16/i8 tiles) is a newer, experimental wgpu feature **not** present/used in wgpu 0.20 and not enabled by Loki. No WGSL path to FP4/INT4 tensor cores. |
| L71 | **[M]** Vulkan cooperative matrix docs (https://docs.vulkan.org/tutorial/latest/Advanced_Vulkan_Compute/09_Specialized_Math/02_cooperative_matrices.html); wgpu cooperative matrix docs (https://wgpu.rs/doc/wgpu/documentation/extensions/cooperative_matrices/index.html) | Subgroup-scope MMA; f16, and in some configurations i8; NVIDIA Ada consumer tensor-core rates for FP16 (FP32 acc) ≈ 97.5 TFLOPS dense. Current WGSL cooperative-matrix is experimental with breaking-change risk. |
| L72 | **[M]** Local Loki docs: `docs/MOE_GPU.md`, `docs/MOE_PHASE2B_DESIGN.md`, `docs/MOE_CPU.md`, `docs/PORTING.md`, `docs/PAGED_KV.md`, `docs/MFLASHKV_WINDOWS.md`, `crates/loki-io/README.md` | Local measured baselines and limits (quoted with exact numbers in the main report §3/§4). |

---

## F. What is proven vs speculative (summary)

**Proven (published + reproduced locally or in multiple independent systems):**
- MLA/DSA/CSA/HCA/GDN/KDA/MSA-style attention reduces KV bytes/token by ~4–100× at long context (L1, L4–L6, L9, L11–L14).
- MoE offloading with expert caching/prefetch works and gives 2–17× speedups over naive on-demand offload, but tops out at
  ~2–5 tok/s when the active set must stream from consumer DRAM (L40, L44–L49, L52); server DRAM + AMX reaches ~10–40 tok/s (L41).
- Extreme PTQ at 1.5–2.1 bpw is workable for huge MoE models with imatrix/dynamic recipes, with a known quality cliff near
  1.56 bpw (L27–L31); native low-bit QAT (MXFP4/NVFP4) matches FP8-class quality for 4-bit experts by 2026 (L6, L9, L13, L14, L33–L34).
- Speculative decoding for dense models is a proven 2–6× multiplier when acceptance is high (L59); for sparse MoE it is
  conditional on unique-expert growth and expert coactivation (L53–L58).
- Local: Loki's pure-wgpu dense path reaches Qwen2.5-0.5B f16 ≈ 232–240 tok/s, i.e. ~235 GB/s effective (~33% of the 716.8 GB/s peak, leaving ~2× headroom once dispatch/norm/attention overheads are counted); 6-slot batching triples aggregate throughput, prompt-lookup speculation gives 1.8–2.2× on repetitive chat; CPU quant decode implies ~10–25 GB/s effective (L72). MoE Phase 1/2A raw GPU kernels are unbenchmarked and described in docs as correctness-first f32 loops with a 5–10 ms/token host-routing sync floor.

**Promising but unproven / speculative for this rig:**
- A 1T-total model with ≤2B active at 1.56–2.06 bpw hitting 150 tok/s on this machine (no such public model exists; depends on
  ≥50–90% traffic-weighted hot-expert hit rate into 16 GB VRAM or extremely low active bytes).
- Native 1.58-bit/2-bit QAT at 1T scale (only ≤2.4B BitNet and small ternary models exist; PTQ cliff at 1.56 bpw on large models).
- Lookup-memory-heavy models (Engram/PLE/n-gram tables) as the dominant parameter store at 1T scale (only 20–200B lookup tables exist today).
- Wgpu cooperative-matrix tensor cores for decode (experimental; decode batch-1 is memory-bound anyway; helps prefill/verification).
- Diffusion-LLM parallel decoding as a drop-in (needs diffusion/QAT-trained checkpoints, L62).
- Hot-expert hit rates of 80–95% on 1T MoE chat workloads with a 16 GB cache (needs real traces; MoE-Infinity/fMoE report
  strong request-level locality but at much larger cache-to-model ratios).
