# Changelog

## 0.1.0

The first release.

### Models

- Llama, Mistral, Qwen2, Qwen2.5, Qwen3, Mixtral and Qwen3-MoE from GGUF, SafeTensors and PyTorch.
- Qwen4-35B-A3B, Muse-Glimmer 1.5 30B, GLM-5.3-Flash, MiMo-V2.6-Flash, MiniMax-M3.1-Flash and
  DeepSeek-V4.1-Flash, all of them with image input.

### Use

- `loki serve` with a chat page, the OpenAI and Anthropic interfaces, streaming, tools and JSON
  schemas. The number of conversations at the same time follows from the free memory.
- `loki run MODEL "question"`, `loki chat`, `loki doctor` and `loki bench`.
- Models are downloaded by the name of their repository: `owner/name:Q4_K_M`.
- The six large models start with their full context, up to 1,048,576 tokens, and their cache
  grows with the conversation.

### Speed

- Prompts are read 9 to 55 times as fast as before the release, depending on the model, and long
  conversations no longer slow small models down much. The measurements are in
  [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).
- Weights stay quantized on the GPU, so a model needs about as much video memory as its file.
- A GPU inside the processor is only used if it is faster than the cores.
- The processor has kernels for AVX-512, AVX2 and 64-bit ARM.

### Fixed before the release

These bugs were in earlier versions of the `master` branch:

- the output head of Qwen4 was wrong on the GPU
- long prompts of large models could make Windows reset the GPU
- budgets for video memory ignored how much the driver really grants
- work that kept a GPU busy for more than five seconds gave wrong results without an error
