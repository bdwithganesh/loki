# Performance

What Loki reaches on the development machine, how it is measured, and what made it faster.

Machine: Ryzen 9 7950X (16 cores, AVX-512), 96 GB DDR5-6000, RTX 4080 16 GB (717 GB/s) on
PCIe 4.0 x16, Gen5 NVMe, Windows 11, Vulkan, driver 621.47. Measured on 2026-12-24, Muse-Glimmer on
2026-12-30 with a file in IQ3_XXS (12.6 GB).

Two measurements are quoted here. `loki bench` continues one English story, which is hard to guess.
The rates on the server are means over seven kinds of text of 300 tokens each:

| Tokens per second on the server | Code | Story | Explanation | Mathematics | JSON | Hindi | Rewriting | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 184 | 148 | 184 | 189 | 193 | 185 | 175 | 180 |
| Muse-Glimmer, with its draft model | 151 | 61 | 83 | 158 | 184 | 71 | 207 | 131 |

Without the draft model Muse-Glimmer reaches 39 on average, and with it but without the matrix units
of the GPU 75.

Several agents share the passes of Muse-Glimmer. Four that think with the effort `xhigh` wrote 288
to 318 tokens per second together in four runs (`temperature` 0.7), and one alone 121 to 124. See
[`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md).

## Measure it yourself

```sh
loki bench MODEL --prompt-tokens 1500 --max-tokens 200 --runs 7
```

It reads 1500 tokens of English text, writes 200 and prints the median. Nothing is cached between
runs. The first run after an update of the GPU driver or of Loki is slower, because the driver
compiles the shaders. On the RTX 4080 one more run is slower, about seven seconds after the start:
everything stops once for up to two seconds and is 3 to 4 % faster afterwards. The driver probably
replaces its shaders by better ones then. Seven runs keep both out of the median.

With `--device cpu` the command leaves the GPU alone, and `--vram-budget-mib N` shows what a smaller
card would have to hold.

## Results

Default settings, one request, median of seven runs, of four for Qwen4.

| Model | Prompt tokens/s | Answer tokens/s |
|---|---:|---:|
| SmolLM2-135M Q4_K_M | 26,069 | 782 |
| Qwen2.5-0.5B Q4_K_M | 14,634 | 622 |
| Qwen3-0.6B Q4_K_M | 12,268 | 534 |
| Qwen3-8B Q4_K_M | 1,157 | 104 |
| Muse-Glimmer 1.5 30B, with its draft model | 917 | 67 |
| Qwen4-35B-A3B Q4_K_M | 1,157 | 162 |

Without the graphics card (`--device cpu`):

| Model | Prompt tokens/s | Answer tokens/s |
|---|---:|---:|
| SmolLM2-135M Q4_K_M | 3,564 | 238 |
| Qwen2.5-0.5B Q4_K_M | 1,699 | 125 |
| Qwen3-0.6B Q4_K_M | 1,207 | 80 |
| Qwen3-8B Q4_K_M | 118 | 12.7 |

Qwen3-8B with less video memory. The limit is artificial: a real small card also computes more
slowly than an RTX 4080.

| `--vram-budget-mib` | Layers on the GPU | Prompt tokens/s | Answer tokens/s |
|---:|---|---:|---:|
| 7300 | all | 1,113 | 104 |
| 6500 | 35 of 36 | 970 | 60 |
| 5500 | 31 of 36 | 528 | 41 |
| 4000 | 22 of 36 | 264 | 23 |

Muse-Glimmer 1.5 30B in the same way, in version 0.1.0 with a file in IQ4_XS (15.2 GB):

| `--vram-budget-mib` | Layers on the GPU | Prompt tokens/s | Answer tokens/s |
|---|---:|---:|---:|
| default, without a draft model | all 52 | 281 | 33.7 |
| 12000 | 46 | 175 | 14.9 |
| 8000 | 30 | 75 | 6.9 |
| 5000 | 19 | 53 | 4.2 |
| processor only | 0 | 34 | 4.2 |

The GPU inside the 7950X (two compute units) generates 12.5 tokens/s with Qwen3-0.6B and the
sixteen cores 88. Without a graphics card, `--device auto` measures both and takes the faster one.

Expect differences of 10 % between runs on a desktop that is in use.

## What a chat feels like

A conversation keeps what it has read. Time to the first token of the second message, after a
first one of a few hundred tokens (two runs for the new version):

| Model | Before | Now |
|---|---:|---:|
| Qwen4-35B-A3B | 25.9 s | 0.14–0.21 s |
| Muse-Glimmer 1.5 30B | 22.8 s | 0.8 s |

## What changed in version 0.1.0

"Before" is commit `59de61a` of 2026-12-23, "now" is version 0.1.0.

| Reading a prompt | Before | Now |
|---|---:|---:|
| Qwen3-0.6B, GPU | 458–554 | 12,268 |
| Qwen3-0.6B, processor | 22 | 1,207 |
| Qwen3-8B, processor | 14 | 118 |
| Qwen3-8B, 4000 MiB of video memory | 17 | 264 |
| Muse-Glimmer 1.5 30B | 29 | 331 |
| Muse-Glimmer 1.5 30B, 8000 MiB of video memory | 7.5 | 75 |
| Muse-Glimmer 1.5 30B, processor | 4.2 | 34 |

| Generating after a long conversation | Before | Now |
|---|---:|---:|
| Qwen3-0.6B, about 1200 tokens in the cache | 58 | 524 |
| Qwen2.5-0.5B, about 1200 tokens | 81 | 589 |
| Qwen3-8B, about 1200 tokens | 17.5 | 105 |

| Processor with four ARM cores (Neoverse N2, a GitHub runner) | Before the ARM kernels | Now |
|---|---:|---:|
| SmolLM2-135M, reading a prompt | 480 | 593 |
| SmolLM2-135M, generating | 40 | 60 |
| Qwen3-0.6B, reading a prompt | 60 | 130 |
| Qwen3-0.6B, generating | 13.4 | 18.2 |

Where it came from:

1. **Whole matrices instead of one vector after the other.** A prompt goes through the layers in
   chunks. A shader decodes a block of quantized weights once and multiplies it with the vectors
   of many tokens; the kernels are in `shaders/gemm.wgsl` and `cpu_products.rs`.
2. **Weights stay quantized on the GPU.** They used to be expanded to 16 bits, which made a 4-bit
   model four times as large and an 8B model too large for 16 GB. Now the shaders read the blocks
   of the file, 16 bytes at a time.
3. **Attention reads the cache in order, in parallel.** The time for a token grew quickly with the
   length of the conversation. The work of a query is now split over the positions and joined.
4. **Experts of a chunk are divided between GPU and processor** by measured speed, and the copies
   for the next layer run while this one computes (`qwen4exp/gpu/many.rs`).
5. **At most four command buffers wait on the GPU.** Windows counts all queued work against its
   limit of two seconds. Long prompts of large models used to lose the device.
6. **No link-time optimization.** With thin LTO, generation on the processor was 2.5 to 3 times
   slower (45 instead of 130 tokens/s in one test).

## Bounds

Generating is bound by the video memory that the weights of one token are read from. Drafts get around
this: several tokens share one reading. Small models are bound by the number of steps for one token,
of which the GPU waits for each. [`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md) has the numbers.

Ideas that could still help, none of them built yet:

- the matrix units of the GPU for the other models, as Muse-Glimmer uses them
- integer dot products, which WebGPU's shader language does not offer yet
- the GPU reading the next part of a prompt while the processor works on the last one, when a
  dense model is divided between them
- one shared prefix for several conversations
- products of bytes for `Q8_0` and the other formats with small blocks on ARM, and the matrix
  instructions of newer ARM processors

## Older recorded runs

Measured on the development machine (Windows 11, Ryzen 9 7950X, 96 GiB DDR5, RTX 4080 16 GB
Vulkan, Kingston Gen5 NVMe). Shared desktop; decode throughput varies with clocks, prompt,
context, and host load. Full tables and methodology are in this folder.

| Workload | Result | Notes |
|---|---:|---|
| Current single-stream decode, default settings (2026-12-23) | SmolLM2 **661** · Qwen3-0.6B **330** · Qwen2.5-0.5B **364–411** · Qwen4-35B-A3B **159–226** (next-token prediction; 128–136 without) · Muse-Glimmer 30B **34.8** tok/s | before/after comparison, method and bandwidth bounds in [`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md); the model rows below are older recorded runs |
| SmolLM2-135M Q4_K_M, GPU `f16`, 64-token decode | **~690–850 tok/s** | paired median 692 (was ~216); `q8_0` ~715; details in [`DENSE_GPU_SPEED.md`](DENSE_GPU_SPEED.md) |
| Qwen2.5-0.5B Q4_K_M, GPU `f16`, 64-token decode | **~385–450 tok/s** | paired median 385.5 (was ~189); `q8_0` ~478–514; 128-token ~420; details in [`DENSE_GPU_SPEED.md`](DENSE_GPU_SPEED.md) |
| Qwen3-0.6B Q4_K_M, GPU `f16`, 64-token decode | **~325–352 tok/s** | paired median 325 (was ~146); `q8_0` ~437; 128-token ~342; details in [`DENSE_GPU_SPEED.md`](DENSE_GPU_SPEED.md) |
| 6 concurrent requests, Qwen2.5 GPU `f16` | **~880–930 tok/s aggregate** (~3.15× single-stream baseline) | recorded before dense-solo speedups; continuous multi-slot batching (`md_*` path unchanged); responses identical to baseline |
| Speculative decoding, repeat-heavy greedy prompt | **~405–423 tok/s** (1.83–1.89×; K=8 **~490**) | recorded before dense-solo speedups; `--speculative prompt|auto|draft`, default off |
| Qwen2.5-0.5B CPU decode | **~87 → 107 tok/s** (AVX-512 auto vs baseline) | AVX2 fallback ~86 tok/s; bit-identical greedy outputs |
| CPU MoE (synthetic Q4_K fixture) | **3.65× prefill / 2.69× decode** vs per-token baseline | bit-exact; synthetic fixture |
| GPU MoE fast path (synthetic complete cache) | **1559 tok/s** (tiny, 1.34×) · **686 tok/s** (mid, 1.46×) | prefill 1.58×, multi-slot 1.69–1.75×; device-routed single-submit; synthetic |
| GPU MoE pinned partial fast path (synthetic mid, 50% cache) | prefill **30.70 vs 39.02 ms** · decode wall **83.88 vs 85.05 ms** | Auto vs Off, identical tokens; pure decode 303 vs 325 tok/s (remaining-legacy tradeoff); synthetic |
| Paged KV streamed mode (Qwen2.5 GPU, 64 tok) | **10.65 → 8.35 ms/token** (+27.5%) | Gen5 multi-block container (Auto: 64 KiB pages → `OverlappedFile`) |
| Paged KV 4 KiB pages (Auto → `IoLink`) | **957 / 1,136 MiB/s** container read/write | restores single-block pipeline (vs 523 / 178 MiB/s multi-block-only) |
| Gen5 NVMe (64 KiB paged I/O) | **up to 5.9×** over the 4 KiB wave baseline | 1 MiB × 4-thread sequential read **13.7 GiB/s** |
| Qwen4-35B-A3B (`qwen4exp`) CPU, 40 layers, 64-token greedy | **~8.8 tok/s decode · ~7.0 tok/s prefill** (warm OS cache; cold first touch ~1 tok/s) | single slot, f32 state, sequential prefill; MTP deferred; details in [`QWEN4EXP_CPU.md`](QWEN4EXP_CPU.md) |
| Qwen4-35B-A3B (`qwen4exp`) **wgpu hybrid GPU** (RTX 4080 16 GB, 40 layers), single-session before/after | France warm cache: prefill **~58 tok/s** (597-600 ms, ~32% faster than baseline 874-890 ms), decode **~37 tok/s** (26.6-27.0 ms vs 28.5-30.0 ms baseline); Eiffel 16-token decode **~20.6 tok/s** uncontended (one contended 14.3 tok/s; overlapping/unchanged, miss/upload-bound); France cold cache prefill ~11 tok/s (~10% faster) | dense 2.89 GiB + 8.00 GiB exact expert cache (3731 slots) + 147 MB batched-prefill expert buffer in VRAM, 19.08 GiB routed experts host mmap, 14.08 GB PLE table host RAM; GPU routing/indexer selection with compact index readback; output tokens identical to CPU (16/16); GPU only, no full-GPU claim; run range and shared-GPU caveat in [`QWEN4EXP_GPU.md`](QWEN4EXP_GPU.md) |
| Muse-Glimmer 1.5 30B (`muse-glimmer`) CPU, ctx 512, release | **Chat 166-token prompt + 8 greedy: 63.94 s first run, 2.89 s cached rerun (3.17 tok/s decode stat) · Raw 15-token prompt: 5.89 s prefill / 1.85 s decode (3.78 tok/s), output `Paris`** | single slot, f32 KV, sequential prefill; raw CLI output (serve parses ATEM); synthetic HF oracle parity ≤1.8e-6; see [`MUSE_GLIMMER_CPU.md`](MUSE_GLIMMER_CPU.md) |
| Muse-Glimmer 1.5 30B (`muse-glimmer`) **wgpu hybrid GPU**, RTX 4080 16 GB, ctx 512, release (single runs, shared machine) | Default 14,336 MiB: **50/52 GPU layers** (12.65 GiB weights, 50 MiB KV/slot), load 8.8-18.1 s (latest 12.85 s); raw France first run prompt **1.14-3.78 s (2.7-13.1 tok/s)** / decode **0.568-0.595 s (11.8-12.3 tok/s)**, warm cached decode 7.8-12.7 tok/s; 166-token chat prompt **9.44-10.22 s (16.2-17.6 tok/s)** / decode 12.8-14.7 tok/s; `--vram-budget-mib 12288`: **42/52 layers**, ~8.3-9.4 tok/s decode | identical greedy tokens to CPU (`Paris`, chat golden); 2-layer CPU tail + final norm/head; sequential prefill (no batched GEMM); CPU baseline 1.5-3.7 tok/s in same runs; full coverage, roofline and single-run caveats in [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md) |

Synthetic fixtures are labeled as such: no real MoE checkpoints were on disk when those numbers
were recorded. See [`MOE_GPU.md`](MOE_GPU.md), [`MOE_CPU.md`](MOE_CPU.md),
[`CPU_AVX512.md`](CPU_AVX512.md), [`DENSE_GPU_SPEED.md`](DENSE_GPU_SPEED.md),
[`PAGED_KV.md`](PAGED_KV.md), and [`PORTING.md`](PORTING.md) for every recorded
run and the small-model dense GPU speed roofline/target matrix.
