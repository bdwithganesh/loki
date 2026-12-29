# Limits

What Loki does not do, and what each engine refuses. An option that an engine cannot honor is an
error with a clear message. The full table of options for each architecture is in
[`COMPATIBILITY.md`](COMPATIBILITY.md).

## Platforms

Loki is developed on Windows 11 with an NVIDIA card (Vulkan).

| Platform | What has been checked |
|---|---|
| Windows x64, NVIDIA, Vulkan | everything, with real models of every family |
| Windows x64, Direct3D 12 | Llama and Qwen3 with real models. Qwen4 and Muse-Glimmer, which have an engine of their own (below), need Vulkan or Metal, because the Direct3D shader compiler rejects some of their kernels |
| AMD integrated GPU, Vulkan | the kernels and three small models |
| macOS on Apple silicon, Metal | the test suite, GPU tests included, last on 24 December 2026; since then the compiler's type check. The GPU of the test computer was a virtual and very slow one: speed on a real Mac is unknown. No large models |
| Linux x64 and ARM64 | the test suite without a GPU, last on 24 December 2026; since then the compiler's type check, on x64. No GPU, no large models |

There are kernels for AVX-512, AVX2 and ARM (NEON, faster with the dot products that most
processors since 2018 have). Others use plain Rust code, which is correct and slower.
There are no ARM kernels yet for formats with grids (IQ1 to IQ3) in models whose width is not a
multiple of 256.

## Speed

- Memory bandwidth divided by the weights that one token needs is the upper bound of generation.
  [`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md) does the arithmetic for every model.
- Loki uses one GPU. Several cards are not combined.
- One request with a model that does not fit onto the GPU uses the whole computer. Further
  requests take turns with it.
- The matrix units of the GPU (`VK_KHR_cooperative_matrix`) are used by Muse-Glimmer only, and have been
  tested on an NVIDIA RTX 4080 only. Other GPUs, and `LOKI_GPU_CORES=0`, take the usual kernels.
- When Muse-Glimmer is divided, GPU and processor take turns, also while they read a prompt.
  With all of it on the GPU (15 GB of video memory) it is several times as fast.

## Models with an engine of their own

Qwen4 and Muse-Glimmer. For them, these are not supported: `--kv-page-dir`,
`--prompt-cache-dir`, saved slots, other values of `--gpu-weights`, and `--offload-mode`.
Their CPU runners keep an f32 KV cache and reject `--kv-type int8`; both accept it on the
GPU runner (for an explicit Muse-Glimmer hybrid prefix, the GPU layers are int8 and the CPU
tail stays f32).

On the GPU, up to eight conversations with Muse-Glimmer share each pass. Qwen4 answers one after the
other.

| Model | Notes |
|---|---|
| Qwen4-35B-A3B | next-token prediction and repetition of the prompt speed up the GPU engine. `--gpu-layers` takes all layers or none; `--kv-type int8` halves the sparse KV cache on the GPU |
| Muse-Glimmer 1.5 30B | on the GPU, matrices in F32 and in the quantized types that standard models may have there, also mixed; other types run on the processor. `--kv-type int8` shrinks each GPU KV row from 1,024 to 528 bytes (K/V plus scales). A DFlash-2 draft model needs the whole model on the GPU |

A draft model in GGUF of the same kind works for them on the processor only.

GLM-5.3-Flash, MiMo-V2.6-Flash, MiniMax-M3.1-Flash and DeepSeek-V4.1-Flash are too large for the
way this program works. They have their own:
[loki-big-moe](https://github.com/bdwithganesh/loki-big-moe).

## Llama, Mistral, Qwen2, Qwen3, Mixtral, Qwen3-MoE

- Their cache has a fixed size: as many positions as fit into spare memory, at least 8192 if the
  model was trained for that.
- Several requests share one pass of the GPU if the whole model and all caches are on it. Models
  with experts run one request after the other.
- The fast path for experts on the GPU needs room for at least one complete layer of them.

## Files

- Legacy GGML files and ONNX can be inspected and not loaded.
- PyTorch files must be plain ZIP checkpoints. Pre-quantized, scripted and encrypted ones are
  rejected. Loki reads their pickle data with a small interpreter of its own that cannot run code.
- `loki convert` writes GGUF. Models with an engine of their own cannot be converted, `.ninfer`
  containers of Qwen4 and Muse-Glimmer folders from Hugging Face excepted.

## Input and output

- Images are PNG or JPEG. The part of a model that looks at images runs on the GPU if there
  is room for it, else on the processor.
- No audio, no video, no embeddings endpoint, one answer per request (`n` = 1).
- JSON schemas: types, properties, required, enum, arrays and nesting. `$ref` and up to 64
  properties per object are the limits; unsupported keywords are an error.

## Agents, memory and projects

- The checks compare an answer with what was read and computed. What a model knows by heart, and
  whether it understood what it read, they cannot tell.
- Definitions are found in more than twenty programming languages by the shape of their lines, not by a
  compiler. Unusual ways to write one, and names made by macros, are missed.
- Notes and changes are remembered per folder on this computer. They are not shared between
  computers.
- The cache needs the same model file, the same settings and the same beginning of the text. A tool
  that puts the time or a random number near the beginning gets little from it.
- Agents answer in batches with Llama, Mistral, Qwen2, Qwen3 and Muse-Glimmer if the whole model is on
  the GPU. Models with experts work for several agents in turn.

## Same input, same output?

With `temperature` 0 the small models give the same text on every run. For models whose experts
are divided between GPU and processor, who computes an expert depends on the time it takes, and the
two round differently in the last bits. That can change a word when two are almost equally likely.
