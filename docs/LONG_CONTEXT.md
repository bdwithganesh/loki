# Long contexts

LOKI does not cut a model down to a short context by default. MiMo-V2.6, GLM-5.x,
DeepSeek-V4.1, MiniMax-M3.1, Qwen4 and Muse-Glimmer start with the context they were
trained for, up to 1,048,576 tokens. A short chat pays nothing for that: memory for
8192 positions (Qwen4: 16,384) is reserved when the model loads, and the cache grows
when a conversation gets longer. After it, the memory is given back.

## How the cache grows

1. A conversation that outgrows its cache gets one of twice the size. What is in the
   cache is copied; nothing is computed again.
2. As long as there is video memory left, the larger cache goes there. After that it
   goes into main memory that the GPU can reach, which is slower but does not fail.
3. LOKI leaves an eighth of the main memory, 4 GiB at most, to other programs. A
   conversation that needs more ends with a clear error, and the server keeps running.

Llama, Mistral, Qwen2, Qwen3 and other standard models have a cache of a fixed size.
They get as many positions of their trained context as fit into spare memory without
moving weights off the GPU, and at least 8192.

## What a million tokens needs

The cache for all 1,048,576 tokens on the GPU, for one conversation, computed from the
shape of each model:

| Model | Memory for 1M tokens |
|---|---|
| DeepSeek-V4.1-Flash | about 7 GB |
| GLM-5.x-Next | about 12 GB |
| Muse-Glimmer 1.5 30B | about 14 GB |
| Qwen4 35B-A3B | about 24 GB |
| MiMo-V2.6-Flash | about 24 GB |
| MiniMax-M3.1-Flash | about 150 GB |

Two limits are worth knowing before you paste a whole library into a chat:

- **MiniMax cannot reach 1M tokens on a desktop.** Its cache is that large. The limit
  is then your memory, not the setting.
- **Reading takes time.** At 150 tokens per second a prompt of 100,000 tokens takes
  about 11 minutes and one of a million about 2 hours. The next message in the same
  chat is fast, because only the new part is read.

## Does a model still find things?

One sentence with a number, hidden after a third of a long list of similar records, and the
question for this number at the end. Measured on a Ryzen 9 7950X with an RTX 4080 16 GB:

| Model | Tokens in the prompt | Reading | Found |
|---|---|---|---|
| Qwen4-35B-A3B Q4_K_M | 128,372 | 242 tokens/s | yes |
| Muse-Glimmer 1.5 30B | 28,470 | 255 tokens/s | yes |
| MiMo-V2.6-Flash Q3_K_M | 11,136 | 146 tokens/s | yes |
| DeepSeek-V4.1-Flash | 9,836 | 181 tokens/s | yes |
| MiniMax-M3.1-Flash Q3_K_M | 8,624 | 183 tokens/s | yes |
| GLM-5.3-Flash Q3_K_XL | 7,292 | 165 tokens/s | yes |

Longer prompts than these have not been tried with these models.

## Settings

| Setting | Effect |
|---|---|
| `--ctx-size N` | Longest context. Up to 65,536 tokens are reserved when the model loads; larger values are a limit, and the memory is taken when needed. |
| `LOKI_RESERVED_CONTEXT=N` | Positions to reserve at the start for models whose cache grows. Useful if you know that every chat will be long. |
| `--max-concurrency N` | Conversations at the same time. Each has a cache of its own. Without it, `loki serve` takes as many as leave the whole model on the GPU, up to 6, and 2 for models with experts. |

`loki info MODEL` prints the default context (`context_capacity`), the part reserved
from the start (`context_reserved`) and its size in bytes for the CPU backend. The GPU
stores the caches of most models as half floats, in half the space.
