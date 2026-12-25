<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/loki-banner-dark.svg">
  <img src="assets/loki-banner-light.svg" alt="LOKI" width="860">
</picture>

**Run large language models on the computer you have.**

One program, written in Rust. No Python, no CUDA toolkit, no cloud.

[![CI](https://img.shields.io/github/actions/workflow/status/bdwithganesh/loki/ci.yml?branch=master&style=flat-square&label=tests)](https://github.com/bdwithganesh/loki/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/bdwithganesh/loki?style=flat-square&label=download)](https://github.com/bdwithganesh/loki/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square)](LICENSE)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange?style=flat-square)](Cargo.toml)

[Start](#start) · [Agents](#agents-that-check-their-work) · [Coding tools](#coding-tools-with-a-local-model) · [Speed](#speed) · [Your hardware](#what-runs-on-your-hardware) · [Models](#models) · [API](#use-it-from-your-programs) · [Limits](#limits) · [Docs](#documentation)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/chat-dark.png">
  <img src="assets/chat-light.png" alt="The chat page of Loki: Qwen4-35B-A3B has added up a table of 468 sales by item and month, says what grew most, and shows the bar chart that it drew beside the chat" width="860">
</picture>

</div>

Loki loads GGUF, SafeTensors and PyTorch models and answers through a chat page in your
browser, the command line, or an API that OpenAI and Anthropic clients understand. It uses
the graphics card, the processor, main memory and the SSD together, so a 35B model answers
at 157 tokens/s on a 16 GB card, and models of 150 to 200 GB still run on a desktop.

Around the model there is what makes a small one useful: tools to calculate, read and make
things, checks against made-up answers, a memory across chats and projects, and a cache on the
disk, so that nothing long is read twice.

## Start

Download the [latest release](https://github.com/bdwithganesh/loki/releases/latest) and
unpack it. Loki is one program, there is nothing to install:

| System | File |
|---|---|
| Windows 10 and 11 | `loki-windows-x64.zip` |
| Linux on Intel and AMD | `loki-linux-x64.tar.gz`, or the `.deb` for Debian and Ubuntu |
| Linux on ARM | `loki-linux-arm64.tar.gz`, or the `.deb` |
| Mac with Apple silicon | `loki-macos-arm64.tar.gz` |
| Mac with Intel | `loki-macos-x64.tar.gz` |

The files are not signed yet, so Windows and macOS ask before they start Loki the first
time. With Rust 1.89 or newer you can also build it yourself:

```sh
cargo install --locked --git https://github.com/bdwithganesh/loki loki-cli
```

Then start a chat. The first command downloads the model and opens the chat page:

```sh
loki serve Qwen/Qwen3-8B-GGUF:Q4_K_M --open
```

More commands that are worth knowing:

```sh
loki doctor                                      # what your computer has, and which models fit
loki run qwen3-0.6b "Why is the sky blue?"       # one answer in the terminal
loki run model.gguf "What is this?" --mmproj vision.gguf --image photo.png
loki bench model.gguf --prompt-tokens 1500       # measure your own speed
loki agent model.gguf "Why does the test fail?" --folder .    # with tools, in the terminal
loki project search "where is the queue limited"              # knows your code, without a model
```

A model is a file, a folder, a Hugging Face repository like `owner/name:Q4_K_M`, or a name
from `loki models`. Loki chooses the device, the memory split and the context by itself.

## Agents that check their work

The chat page and `loki agent` give every model tools, instructions for the kind of work, and
checks. Numbers are computed by a program instead of guessed. Files, links, quotations and code
in an answer are compared with what was really read, and what has no support is named.

`loki quality MODEL` measures what that changes: the same tasks, with the model alone and with
the agent, and a program that knows the right answers.

| Model, without thinking | Tasks | Alone | With the agent |
|---|---|---:|---:|
| Qwen3-0.6B Q4_K_M | 50, of kinds known while building it | 26 % | 58 % |
| Qwen3-8B Q4_K_M | 40, of kinds known while building it | 68 % | 95 % |
| Qwen3-8B Q4_K_M | 40, of other kinds | 62 % | 85 % |

The last line is the honest one for new work. The checks find many mistakes, not all: what a
model knows by heart can still be wrong.

Twenty agents and more can work at the same time (`--slots 20`): an 8B model then writes 437
tokens/s for all of them together. In a folder that you name, agents read, change and run things,
and ask you before every change. [`docs/AGENT.md`](docs/AGENT.md) describes all of it.

## Coding tools with a local model

`loki launch` followed by the name of your coding tool starts it with a model on this computer.
Address, context and project tools are set for this one start, and its own settings stay as they
are. Twelve of the common ones were tested with real tasks;
[`docs/CODING_TOOLS.md`](docs/CODING_TOOLS.md) lists them.

- **What was read stays read.** The first request of such a tool has 9,000 to 15,000 tokens. The
  largest one took 56.9 s, and 1.6 s when it came again after a restart of Loki.
- **The project is known.** A map of files and definitions, a search, and a memory of what was
  asked, changed and decided, whichever tool did it. A tree with 8.9 million lines is mapped in
  about a second once it was seen.
- **Names are checked.** `loki project check` finds files, functions and line numbers in an answer
  that do not exist.

## Speed

Measured with `loki bench --prompt-tokens 1500 --max-tokens 200` (median of several runs) and
default settings on a Ryzen 9 7950X, 96 GB DDR5-6000 and an RTX 4080 16 GB, Windows 11,
Vulkan. *Prompt* is how fast Loki reads, *answer* how fast it writes, for one request.

| Model | Size | Uses | Prompt tokens/s | Answer tokens/s |
|---|---:|---|---:|---:|
| SmolLM2-135M Q4_K_M | 0.1 GB | GPU | 26,100 | 782 |
| Qwen2.5-0.5B Q4_K_M | 0.5 GB | GPU | 14,600 | 622 |
| Qwen3-0.6B Q4_K_M | 0.4 GB | GPU | 12,300 | 534 |
| Qwen3-8B Q4_K_M | 5 GB | GPU | 1,157 | 104 |
| Muse-Glimmer 1.5 30B | 15 GB | GPU | 281 | 33.7 |
| Qwen4-35B-A3B Q4_K_M | 39 GB | GPU + RAM | 336 | 157 |
| MiMo-V2.6-Flash Q3_K_M | 152 GB | GPU + RAM + SSD | 177 | 10.1 |
| GLM-5.3-Flash Q3_K_XL | 148 GB | GPU + RAM + SSD | 170 | 9.2 |
| DeepSeek-V4.1-Flash | 148 GB | GPU + RAM + SSD | 99 | 9.0 |
| MiniMax-M3.1-Flash Q3_K_M | 204 GB | GPU + RAM + SSD | 155 | 4.8 |

The same computer without its graphics card (`--device cpu`):

| Model | Prompt tokens/s | Answer tokens/s |
|---|---:|---:|
| SmolLM2-135M Q4_K_M | 3,560 | 238 |
| Qwen2.5-0.5B Q4_K_M | 1,700 | 125 |
| Qwen3-0.6B Q4_K_M | 1,210 | 80 |
| Qwen3-8B Q4_K_M | 118 | 13 |

A chat keeps what it has read, so the next message starts within a fraction of a second on
the smaller models and after 3 to 6 seconds on the largest. How these numbers come about
and what bounds them is in [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

## What runs on your hardware

| You have | What to expect |
|---|---|
| No graphics card | Everything runs on the processor, with kernels for AVX-512, AVX2 and ARM, and plain Rust for the rest. An 8B model needs about 6 GB of free memory. The largest models run too, but slowly. |
| A graphics unit inside the processor | Loki measures it against the cores once and takes whichever is faster. |
| A card with 4 to 6 GB | An 8B model is divided between card and processor: 23 tokens/s with 4 GB of video memory and 41 with 5.5 GB, measured with that limit on the RTX 4080. |
| A card with 8 to 12 GB | 8B models run completely on the card, with room for a long context. |
| A card with 16 GB | 30B dense models, and 35B mixture-of-experts models with their experts in main memory. |
| The same with 64 GB or more RAM and a fast SSD | Mixture-of-experts models larger than all of your memory. |

Loki talks to the card through Vulkan or Metal, whoever made it; standard models also run on
Direct3D 12. Without a suitable card it uses the processor. `loki doctor` tells you which of
your models fit where.

Loki is developed on Windows 11 with an NVIDIA card. The test suite also runs on Linux
(x64 and ARM64, on the processor) and on macOS (Apple silicon, on its GPU) for every change.
Reports from [other hardware](https://github.com/bdwithganesh/loki/issues/new/choose) are very
welcome.

## Models

| Family | Models | Images |
|---|---|:---:|
| Llama, Mistral, Qwen2, Qwen2.5, Qwen3 | every size | |
| Mixtral, Qwen3-MoE | every size | |
| Qwen4 | Qwen4-35B-A3B, with next-token prediction | yes |
| Muse-Glimmer | 1.5 30B | yes |
| GLM | GLM-5.3-Flash | yes |
| MiMo | MiMo-V2.6-Flash | yes |
| MiniMax | MiniMax-M3.1-Flash | yes |
| DeepSeek | DeepSeek-V4.1-Flash-1214 | yes |

34 quantization types of GGUF work on the processor, and Loki converts between them
(`loki quantize`, `loki convert`). `loki inspect FILE` tells you whether a model is supported
before you load it. The exact matrix is in [`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md).

## Use it from your programs

`loki serve MODEL` listens on `http://127.0.0.1:8080`. Point any OpenAI client at it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
answer = client.chat.completions.create(
    model=client.models.list().data[0].id,
    messages=[{"role": "user", "content": "Explain KV caching in one sentence."}],
)
print(answer.choices[0].message.content)
```

| Endpoint | For |
|---|---|
| `POST /v1/chat/completions`, `/v1/completions` | OpenAI clients: streaming, tools, images, JSON schemas, log probabilities |
| `POST /v1/responses` | newer OpenAI clients: streaming, tools, images |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic clients: streaming, tools, images, thinking |
| `POST /v1beta/models/{model}:generateContent` and `:streamGenerateContent` | Gemini clients: streaming, tools, images, thinking |
| `POST /v1/agent` | the agent with its tools, memory and checks, as events |
| `GET /health`, `/metrics`, `/v1/load` | monitoring |

The server only listens on your own computer. To share it, choose an address and a key:
`loki serve MODEL --host 0.0.0.0 --api-key SECRET`. All options and endpoints are in
[`docs/REFERENCE.md`](docs/REFERENCE.md).

## What Loki takes care of

- **Long contexts by default.** The six large models start with everything they were trained
  for, up to 1,048,576 tokens. The cache grows with the conversation, so a short chat does
  not pay for it. See [`docs/LONG_CONTEXT.md`](docs/LONG_CONTEXT.md).
- **Several people at once.** Small models answer several requests in one batch, large ones
  take turns, and further requests wait in line. When a client disconnects, its request stops.
- **Memory that is really free.** Loki asks the driver how much video memory it may use and
  leaves main memory to your other programs. A conversation that does not fit ends with a
  clear error, and the server keeps running.
- **Weights stay as they are.** The GPU reads the quantized weights of the file directly, so
  a model needs about as much video memory as its file is large.
- **Next-token prediction and speculation.** Qwen4 drafts tokens with its own prediction
  block. Other models can use a draft model or the text of the prompt. The answers are the
  same with and without it.
- **Nothing long is read twice.** What the model has read is kept in memory and on the disk. The
  next chat that begins alike goes on from there, also after a restart, with the same answers.
- **Structured output.** JSON schemas are enforced while the model writes, not checked
  afterwards.

## Limits

- The largest models are bound by how fast main memory and the SSD deliver weights. No
  software makes a 150 GB model answer at 200 tokens/s on a desktop;
  [`docs/DECODE_PERFORMANCE.md`](docs/DECODE_PERFORMANCE.md) does the arithmetic.
- Large models have been tested on an NVIDIA card only. Other GPUs run the test suite or small
  models so far; [`docs/LIMITS.md`](docs/LIMITS.md) lists what was checked where.
- Loki uses one GPU. Several cards in one computer are not combined.
- Llama, Mistral, Qwen2 and Qwen3 have a cache of a fixed size. It is as long as fits into
  spare memory and at least 8192 tokens, if the model was trained for that.
- No audio. Of a video the chat page gives single pictures to a model that can see.
- Loki is younger than 1.0. Options may still change; the [changelog](CHANGELOG.md) lists what did.


## Documentation

| | |
|---|---|
| [Agents](docs/AGENT.md) | tools, skills, checks, memory, many at once, and how much they help |
| [Coding tools](docs/CODING_TOOLS.md) | starting them with a local model, project knowledge, the cache |
| [Reference](docs/REFERENCE.md) | every command, option and endpoint |
| [Performance](docs/PERFORMANCE.md) | measurements, method, bounds, what made Loki faster |
| [Long contexts](docs/LONG_CONTEXT.md) | how the cache grows, memory for a million tokens |
| [Image input](docs/VISION.md) | models, image sizes, accuracy |
| [Little memory](docs/LOW_MEMORY.md) | settings for computers with 8 to 16 GB |
| [Offloading](docs/OFFLOADING.md) | dividing a model between GPU, processor, RAM and SSD |
| [File formats](docs/MODEL_FORMATS.md) | GGUF, SafeTensors, PyTorch, conversion |
| [Limits](docs/LIMITS.md) | what is not supported, platform by platform and model by model |
| [Architecture](docs/ARCHITECTURE.md) | how the code is organized |
| [Engine notes](docs/ENGINE_NOTES.md) | the details of every part |

Each of the large models has a page of its own for the CPU and the GPU in [`docs/`](docs/).

## Take part

Bug reports, measurements from your hardware and pull requests are welcome;
[CONTRIBUTING.md](CONTRIBUTING.md) shows how to build and test. Please report security
problems as described in [SECURITY.md](SECURITY.md).

Loki is free software under the [MIT license](LICENSE).
