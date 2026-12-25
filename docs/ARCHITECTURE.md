# Architecture

```mermaid
flowchart LR
    U["CLI / HTTP clients"] --> CLI["loki CLI"]
    CLI --> S["loki-serve · OpenAI · Anthropic · local endpoints"]
    S --> A["loki-agent · tools · skills · checks · project knowledge · memory"]
    A --> S
    S --> E["loki-engine · slots · batching · KV · sampler · grammar · speculative"]
    F["loki-formats · GGUF / SafeTensors / PyTorch / legacy v3"] --> E
    E --> C["CPU kernels · AVX-512 / AVX2 / NEON / scalar"]
    E --> G["GPU kernels · wgpu + WGSL"]
    E --> M["MoE runtime · raw expert kernels · expert caches"]
    E --> T["Tiering · offload planner · host RAM LRU · NVMe prefetch ring"]
    E --> K["KV cache · f16/int8 · paged disk tier"]
    E --> P["kept conversations · blocks of 512 tokens · RAM and disk"]
    K --> IO["loki-io · 4 KiB aligned · IOCP overlapped · wave batches"]
    M --> IO
    T --> IO
    T --> R[("Host RAM")]
    IO --> D[("Gen5 NVMe / model containers")]
```

| Crate | Role |
|---|---|
| `loki-gguf` | GGUF parser/builder, split GGUF multi-shard discovery/mmap backing, virtual GGUF backing, streaming writer, 34 GGML quantization encode/decode/dot kernels (AVX-512, AVX2, NEON, scalar) |
| `loki-formats` | format detection/inspection, split GGUF inspect/merge, SafeTensors + PyTorch `.bin` readers (single/sharded/HF dir; ZIP/ZIP64 + restricted pickle + pure-Rust `flate2`), legacy v3 `.ninfer` reader + Qwen4/DeepSeek-V4.1 virtual GGUF mapping + Engram companion, HF config/tensor/tokenizer → virtual GGUF synthesis, streaming `loki convert`, legacy GGML/ONNX inspect |
| `loki-tokenizer` | BPE (`gpt2`) and SentencePiece (`llama`) tokenizers, `qwen2`/`qwen4`/`llama4`/`glm4` pre-tokenizers, two-stage `minimax-m2` + NFC, DeepSeek-V4.1 three-stage split, streaming decoder |
| `loki-engine` | model config/validation, CPU/GPU forward pass, dedicated architecture adapters, unified tiered offload (`offload`, `host_cache`, `dense_tier`, `ram_budget`, `disk_stream`, `expert_tier`), MoE runtime, KV cache, paged KV, sampler, grammar, speculative decoding |
| `loki-io` | 4 KiB block I/O engine: aligned buffers, unbuffered files, wave batching, Windows IOCP/overlapped backend |
| `loki-registry` | model catalog + resumable Hugging Face downloader |
| `loki-agent` | the steps of an agent, its tools and the JavaScript sandbox, skills, checks of answers, summaries of long conversations, the index and the memory of a project, the MCP server; it knows a model only through a trait |
| `loki-serve` | HTTP server, SSE streaming, OpenAI/Anthropic/local API handlers, slot API, the chat page |
| `loki-cli` | the `loki` binary, and `loki launch` for coding tools |
| `loki` | facade crate re-exporting the workspace |
