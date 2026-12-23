# Decode performance of the local models

What limits single-stream decode for every checkpoint on the development machine,
what the engine does about it, and what was measured. The model documents describe
each backend in full; where an older table there disagrees with this page, this
page is the newer one.

Machine: Windows 11, Ryzen 9 7950X (16 cores, AVX-512), 96 GB DDR5-6000, RTX 4080
16 GB (716.8 GB/s, Vulkan), PCIe 4.0 x16, Gen5 NVMe.

## Measured results

Release builds of commit `e4030b1` ("before") and of this branch ("after"), run one
after the other on 2026-12-23: default settings, one request, greedy, `--ctx-size
1024`, decode rate as printed by `loki run`. Each range covers all runs of that row.
The desktop was in use, so treat differences below about 10 % as noise.

| Model | Tokens | Before (tok/s) | After (tok/s) |
|---|---:|---:|---:|
| SmolLM2-135M Q4_K_M | 400 | 635–649 | 661 |
| Qwen2.5-0.5B Q4_K_M | 400 | 364–394 | 364–411 |
| Qwen3-0.6B Q4_K_M | 400 | 303–318 | 330–331 |
| Qwen4-35B-A3B Q4_K_M | 200 | 13.1–27.8 | 113–116; now 159–226, see below |
| Muse-Glimmer 1.5 30B | 134 | 13.3 | 34.8 |
| GLM-5.3-Flash Q3_K_XL | 24 | 0.81 | 4.5–8.3 |
| DeepSeek-V4.1-Flash-1214 | 24 | 2.2 | 7.5–9.1 |
| MiMo-V2.6-Flash Q3_K_M | 24 | 0.73 | 7.2–7.3 |
| MiniMax-M3.1-Flash Q3_K_M | 24 | 1.1 | 5.2–5.4 (`--device cpu`: 3.6) |

"Before" is a single run for the four large MoE models. Their first tokens after
loading are the slowest because the RAM tier is still filling; 60-token runs gave
8.3–9.2 (GLM), 8.4–10.0 (DeepSeek), 8.1–8.7 (MiMo) and 4.8–5.8 (MiniMax).

### Qwen4-35B-A3B with next-token prediction

The model's own draft block is used by default since the table above was made
(`--speculative off` turns it off). All runs: RTX 4080, one request, no desktop on
that GPU.

| Requests | Greedy | `temperature` 0.7, `top_p` 0.95, `top_k` 40 (default) | Greedy, `--speculative off` |
|---|---:|---:|---:|
| `loki run`, 4 prompts (explanation, Python, JSON, history), up to 400 tokens, a new process each | 182–226; four runs averaged 195, 202, 205 and 205 | 171–204; two runs averaged 182 and 184 | 131–136 |
| 8 chat prompts in one process, 256 tokens each | 159–199, mean 187–188 | | 128 |
| 4 prompts that edit or repeat a given text, 256 tokens each | 193–240, mean 222 | | |

- The rate depends on the text: about four of five guesses are right in prose, more in
  code, and unusual text also misses the expert cache more often.
- About five seconds after the first pass the driver spends two to four seconds
  replacing pipelines and the same work takes up to twice as long. In a process that
  has been running for a while, the 8 prompts average 190–198 tok/s.
- Output is identical with and without guesses: greedy, sampled, with penalties, logit
  bias, log probabilities and JSON constraints.

### Sampling

Choosing a token with `temperature` > 0 used to cost 1.9 ms for Qwen4's 248,320 logits
(5.8 ms without `top_k`), because every logit went through a scalar `exp` and all
candidates were ranked. It now costs 0.23 ms and chooses the same tokens. Greedy
requests do not change; default requests to the small models gained most (engine
benchmark, 200 tokens, two prompts, same text before and after):

| Model | Before (tok/s) | After (tok/s) |
|---|---:|---:|
| SmolLM2-135M Q4_K_M | 635–655 | 773–814 |
| Qwen2.5-0.5B Q4_K_M | 288–291 | 415–427 |
| Qwen3-0.6B Q4_K_M | 250–255 | 343–351 |

## Why only the small models reach 300 tok/s

A token needs every active weight once, so memory bandwidth divided by the active
bytes bounds plain (non-speculative) decode, whatever the kernels do.

| Model | Active bytes per token | Bound on this machine |
|---|---|---|
| SmolLM2 / Qwen2.5 / Qwen3 | 0.07 / 0.39 / 0.26 GB, all in VRAM | above 1,800 tok/s |
| Qwen4-35B-A3B | 3.2 GB, all in VRAM if every expert hits | ~225 tok/s |
| Muse-Glimmer 30B | 14.5 GB in VRAM | ~49 tok/s |
| MiMo-V2.6-Flash | ~5.4 GB in VRAM + ~4.7 GB routed experts | ~10 tok/s |
| GLM-5.3-Flash | ~8.2 GB in VRAM + ~3.7 GB routed experts | ~12 tok/s |
| DeepSeek-V4.1-Flash | ~6.6 GB in VRAM + ~2.3 GB routed experts | ~19 tok/s |
| MiniMax-M3.1-Flash | ~7.2 GB in VRAM + 6.1 GB routed experts | ~8 tok/s |

The bounds assume 716.8 GB/s for VRAM and, for routed experts, the ~52 GB/s that the
expert kernels reach from RAM. Experts that happen to be in VRAM raise a bound a
little; experts that must come from the drive lower it a lot. The last four
checkpoints are 147–204 GB, so their routed experts fit neither into 16 GB of VRAM
nor completely into 96 GB of RAM. 300 tok/s would need roughly 15 to 40 times this
machine's memory bandwidth, and so would 200 tok/s 10 to 25 times. Even if every routed
expert were in VRAM, the weights of one token would limit them to about 80 (GLM), 100
(MiniMax), 110 (DeepSeek) and 120 tok/s (MiMo).

Speculative decoding gets around the bound for Qwen4 because two tokens in one pass share
all weights except the routed experts. For the four models above, the routed experts are
the slow part and every guess brings its own, so the estimated ceilings with perfect
kernels only rise to about 10–25 tok/s.

## What the engine does

### Routed experts are evaluated next to their RAM tier

`crates/loki-engine/src/host_experts.rs` is used by GLM, MiMo, DeepSeek and MiniMax.
It keeps routed experts in RAM in the checkpoint's row layout and evaluates them
there with the AVX-512/AVX2 row kernels. Copying the same bytes over PCIe first costs
more than computing them. Experts that are requested most often are also kept in VRAM
and evaluated there (GLM, MiMo, DeepSeek).

- **Budget:** `--host-expert-cache-mib` (MiniMax: `--moe-expert-cache-mib`). The
  default is the RAM that is available at load time minus a reserve of one sixth of
  the installed RAM (at least 8 GiB), about 70 GiB on the idle 96 GB machine. Memory
  is allocated as experts are loaded.
- **Loading:** missing experts are read with parallel unbuffered reads, and resident
  experts are evaluated while the others load. Eviction removes the experts with the
  lowest decayed use count.
- **`--host-expert-cache-mib 0`** turns the tier off and streams every expert to the
  GPU as before. It is much slower.

### Checkpoint mappings are released after loading

On Windows, unbuffered reads of a file are serialised while any memory mapping of
that file exists: 11–13 GB/s dropped to 4.5–5.9 GB/s here. A buffered handle that was
opened while the file was mapped keeps the reads slow even after the mapping is gone.
`GgufFile::detached` therefore copies the few tensors that are still needed from
memory and drops the mappings of the files that hold routed experts, and backends
with a RAM tier open no buffered handle on those files.

### The GPU stays awake between bursts

Models that alternate between GPU and CPU work leave the GPU idle for about a
millisecond per layer, and the driver answers by lowering its clocks (500–800 MHz was
observed). `gpu_awake.rs` fills those gaps with very short dispatches during a
forward pass. This costs roughly 40 W while tokens are generated;
`LOKI_GPU_AWAKE=0` disables it.

### Block decoders that read whole words

`shaders/quant_segments.wgsl`, `quant_gemv4.wgsl`, `glm5_quant.wgsl`,
`qwen4_quant.wgsl` and `muse_gemv.wgsl` unpack GGUF blocks as vectors instead of one
value at a time. This is where most of the Muse and Qwen4 gains come from. Muse also
fits completely into VRAM now: 52 of 52 layers and the head, 13.49 GiB, default
budget 15,360 MiB. Only the embedding row is read by the CPU.

### Qwen4 lets the GPU manage its expert cache

If the adapter can bind host-visible memory and all routed experts fit into RAM, they
are copied there once. Compute shaders then look up the routes, fetch missing experts
over PCIe and choose the victims, so a token needs one submission instead of one
round trip per layer. Otherwise the CPU-managed path is used. The cache starts full,
with the experts whose router rows are longest, and the other experts of a layer
compute while a missing one is copied.

### Qwen4 guesses the next token

`lookahead.rs` sits between the sampler and the runner. The draft block of the model
guesses the token after next, and the next pass forwards both. If the sampler then
chooses the guessed token, its logits are already there; otherwise the pass counts for
one token as usual. A pass with two tokens takes about 1.2 times as long as one with a
single token and yields 1.8 tokens on average. When the text repeats an earlier
passage, further tokens are copied from there (up to `--draft-max`).

What keeps the second token cheap: both tokens share each read of the dense weights;
the output head first computes all logits from the upper four bits of its weights and
then only those rows exactly that can still win (the choice stays exact); guesses use
the estimates alone and the four most likely experts of the draft block.

### MiniMax runs its dense weights on the GPU

With `--device auto` or `gpu`, projections, norms, routers, shared experts and the
output head (6.70 GiB) run on the GPU. Block selection, attention, the K/V cache and
the routed experts stay on the CPU. `--device auto` falls back to the CPU backend when
the weights do not fit; `--device gpu` reports an error instead.

### CPU pool

The decode pool uses one thread per physical core, with at least 12 (or all logical
CPUs if there are fewer) and at most 16 threads. `LOKI_THREADS` overrides it. On the
7950X that is 16 threads, 8–13 % faster than 12 for the small models on the CPU.

## Reproducibility

- Small models: greedy text is identical before and after on GPU and CPU.
- Qwen4 (200 tokens), GLM and MiMo (24 tokens) produced the same text as before.
- **Rounding depends on where an expert runs.** CPU and GPU sum in a different order,
  and residency decides who evaluates an expert, so two runs of GLM, MiMo or DeepSeek
  can differ in the last bits. `--host-expert-cache-mib 0` streaming is bit-exact from
  run to run. On the CPU backend MiniMax does not depend on residency at all.
- **Those last bits can change the text.** DeepSeek amplifies a relative change of
  1e-6 to logit differences above 1; its text left the "before" text after 98
  characters. MiniMax does the same when two experts score almost equally: for one
  untemplated prompt, a gap of 2.4e-4 between the fourth and fifth expert in layer 24
  flips between CPU and GPU, and the texts separate at the first token. With the
  expert choice replayed from the CPU run, all logits agree within 0.035. Changing
  only the summation order of the norms on the CPU gives the same spread (0.036) and
  also flips routes, so this is a property of the checkpoint, not a GPU defect. As a
  chat request (`--system`, 204 prompt tokens) MiniMax gave the same 48 tokens on
  both backends.

## Not done

- **Speculative decoding for GLM, MiMo, DeepSeek and MiniMax.** See the ceilings above.
- **More than one guess from Qwen4's draft block.** Measured at 0–1 %: a third token adds
  about 1.6 ms and its own expert misses, and is right too rarely.
- **Reading an expert once for two tokens that both want it.** Measured as no gain; the
  L2 cache of the GPU already merges these reads.
- **Predicting routes one layer ahead for GLM, MiMo and DeepSeek.** Waiting for loads
  costs only 5–15 ms per token once the tier is warm. MiniMax does prefetch.
- **Routed MiniMax experts in VRAM.** Estimated at about 10 %.
