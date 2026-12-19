# Planned Model Targets (remember for later)

User note (recorded): the following models are being downloaded in the background or already
downloaded; the goal is to **highly optimize them on the Loki stack** (pure-Rust CPU + wgpu GPU,
MoE hybrid GPU/expert cache tiering, paged KV disk tier, quantized ggml formats) once the files
are available. This file is a reminder/roadmap note — no work started until the actual model
files/format/architectures are inspected.

## Target list

| Model | Status | Notes |
|---|---|---|
| **DeepSeek** (already downloaded) | inspect when ready | Earlier known blocker: DeepSeek-V4.1 / `.ninfer` custom format needs inspection; do not claim support until metadata/format confirmed. |
| **MiMo-V2.6-Flash** | downloading | Inspect arch, quant types, MoE layout, tokenizer, context length. |
| **MiniMax-M3.1-Flash** | downloading | Inspect arch, quant types, tokenizer, context length. |
| **GLM-5.3-Flash** | downloading | Inspect arch, quant types, MoE layout, tokenizer, context length. |
| **Qwen4-35B-A3B** | target | MoE (35B total / A3B active likely); optimize with GPU MoE + expert cache tiering + paged KV. |

## First steps when files arrive
1. Locate files (e.g. `E:\loki\models` currently has only Qwen2.5-0.5B, Qwen3-0.6B, SmolLM2-135M;
   downloads may land in `%USERPROFILE%\Downloads`, HF cache, or another drive).
2. Inspect actual format: GGUF vs safetensors vs custom (`.ninfer`, etc.); read GGUF metadata
   (architecture, layers, experts, head dims, quant types, tokenizer, context).
3. Map gaps against Loki's supported archs (`llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`,
   `mixtral`) and quant types; plan new arch/quant/loader work only for actual observed formats.
4. Optimization priorities: MoE hybrid GPU + expert cache tiering (host RAM + `loki-io` disk
   tier), paged KV cache, quant kernels (AVX2 + WGSL), continuous batching, speculative decode,
   low-bit MoE/attention kernels where applicable, runtime planning for 16 GB VRAM.
5. Verify honestly with real greedy parity + benchmark numbers; never claim support before
   loading and running the actual files.
