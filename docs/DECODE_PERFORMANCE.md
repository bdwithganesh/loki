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

These are records of that day. What the current version reaches is in [`PERFORMANCE.md`](PERFORMANCE.md).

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

The bounds assume 716.8 GB/s for VRAM. Models of 150 GB and more are read from main memory, which is
ten times as slow; they have a program of their own, [loki-big-moe](https://github.com/bdwithganesh/loki-big-moe).

Speculative decoding gets around the bound. Qwen4 reads two tokens in one pass, which share all
weights except the routed experts. Muse-Glimmer has no experts, so a pass over a whole block of
guesses costs little more than one over a single token: 26 ms for one, 28 ms for 16 and 41 ms for 32,
with a file of 12.6 GB and the matrix units of the GPU. The block may hold the guesses of several
conversations, which is why four agents get about 300 tokens per second together. A single story, which is
hard to guess, stays at about 60.

## What the engine does

### Checkpoint mappings are released after loading

On Windows, unbuffered reads of a file are serialised while any memory mapping of
that file exists: 11–13 GB/s dropped to 4.5–5.9 GB/s here. A buffered handle that was
opened while the file was mapped keeps the reads slow even after the mapping is gone.
`GgufFile::detached` therefore copies the few tensors that are still needed from
memory and drops the mappings of the files that hold routed experts, and no
buffered handle on those files stays open.

### Block decoders that read whole words

`shaders/quant_segments.wgsl`, `qwen4_quant.wgsl` and `muse_gemv.wgsl` unpack GGUF blocks as vectors instead of one
value at a time. This is where most of the Muse and Qwen4 gains come from. Muse also
fits completely into VRAM now: 52 of 52 layers and the head, 13.49 GiB. Only the embedding row is read by the CPU.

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

### CPU pool

The decode pool uses one thread per physical core, with at least 12 (or all logical
CPUs if there are fewer) and at most 16 threads. `LOKI_THREADS` overrides it. On the
7950X that is 16 threads, 8–13 % faster than 12 for the small models on the CPU.

## Reproducibility

- Small models: greedy text is identical before and after on GPU and CPU.
- Qwen4 (200 tokens) produced the same text as before.
- Passes of different length add the same numbers in a different order, so a prompt that is read in
  other portions can differ in the last bits. That can change a word when two are almost equally
  likely.

## Not done

- **More than one guess from Qwen4's draft block.** Measured at 0–1 %: a third token adds
  about 1.6 ms and its own expert misses, and is right too rarely.
- **Reading an expert once for two tokens that both want it.** Measured as no gain; the
  L2 cache of the GPU already merges these reads.
