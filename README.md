<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/loki-banner-dark.svg">
  <img src="assets/loki-banner-light.svg" alt="LOKI" width="720">
</picture>

### Large language models on the computer you have

A 35B model writes 157 tokens per second with one 16 GB graphics card.<br>
Models of 150 to 200 GB run on a desktop. No Python, no CUDA toolkit, no cloud: one program in Rust.

[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square)](LICENSE)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-B4532A?style=flat-square)](Cargo.toml)
![Windows, Linux, macOS](https://img.shields.io/badge/runs%20on-Windows%20%7C%20Linux%20%7C%20macOS-57606a?style=flat-square)
![Vulkan, Metal, Direct3D 12, CPU](https://img.shields.io/badge/uses-Vulkan%20%7C%20Metal%20%7C%20Direct3D%2012%20%7C%20CPU-57606a?style=flat-square)

[Start](#start-in-two-commands) · [What it does](#what-you-can-do-with-it) · [Coding tools](#your-coding-tool-with-a-local-model) · [Speed](#speed) · [Your hardware](#what-runs-on-your-hardware) · [Models](#models) · [API](#use-it-from-your-programs) · [Questions](#questions) · [Docs](#documentation)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo-dark.gif">
  <img src="assets/demo-light.gif" alt="A table of 468 sales is added to a chat. The model computes what each item brought in per month, says what grew most, and draws a bar chart beside the chat." width="860">
</picture>

<sub>Recorded with Qwen4-35B-A3B on one 16 GB graphics card and played three times as fast. At the end you see how long it really took.</sub>

</div>

## Why Loki

- **Big models on normal computers.** Graphics card, processor, main memory and SSD work on the same
  answer, so a model may be larger than your card, and even larger than your memory.
- **Answers that were checked.** Numbers are computed by a program instead of guessed. Files, links,
  quotations and code are compared with what was really read, and what has no support is named.
- **Nothing long is read twice.** The first request of a coding tool took 56.9 s to read. After a restart
  of Loki the same one took 1.6 s.
- **It fits what you already use.** A chat page, a terminal, the interfaces of OpenAI, Anthropic and
  Gemini, and twelve coding tools that were tested with real tasks.
- **It stays at home.** Models, chats and files are on your computer. Loki goes online to download a
  model that you name, and to search the web if you switch that on. Nothing else.

## Start in two commands

You need [Rust](https://rustup.rs) 1.89 or newer. Building takes a few minutes, once:

```sh
cargo install --locked --git https://github.com/bdwithganesh/loki loki-cli
loki serve Qwen/Qwen3-8B-GGUF:Q4_K_M --open
```

The second command downloads the model (5 GB) and opens the chat page. Loki chooses the device, the
memory split and the context by itself. Programs that are ready to run will come with the first
release.

**Which model to begin with?** `loki doctor` looks at your computer and tells which models fit. As a
rule of thumb:

| Your computer | Begin with | Size |
|---|---|---:|
| Any, to try it out | `qwen3-0.6b` | 0.4 GB |
| 8 GB of memory, or a card with 4 GB and more | `Qwen/Qwen3-8B-GGUF:Q4_K_M` | 5 GB |
| A card with 16 GB and 64 GB of memory | a GGUF of Qwen4-35B-A3B in Q4_K_M | 39 GB |
| The same with a fast SSD, and patience | one of the [150 to 200 GB models](#models) | 148 GB and more |

A model is a file, a folder, a Hugging Face repository like `owner/name:Q4_K_M`, or a name from
`loki models`.

<details>
<summary><b>More commands that are worth knowing</b></summary>

```sh
loki run qwen3-0.6b "Why is the sky blue?"       # one answer in the terminal
loki run model.gguf "What is this?" --mmproj vision.gguf --image photo.png
loki agent model.gguf "Why does the test fail?" --folder .    # with tools, in the terminal
loki project search "where is the queue limited"              # knows your code, without a model
loki bench model.gguf --prompt-tokens 1500       # measure your own speed
loki quality model.gguf                          # measure what the agent changes for a model
```

</details>

## What you can do with it

<table>
<tr>
<td width="50%" valign="top">

**Show it a picture**

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/photo-dark.png"><img src="assets/photo-light.png" alt="A photo of a receipt in the chat. The model has read four lines, computed each of them and the total, and says that all are right."></picture>

It reads the receipt and computes every line instead of trusting it. This took 5 seconds.

</td>
<td width="50%" valign="top">

**Let it build something**

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/page-dark.png"><img src="assets/page-light.png" alt="A tip calculator beside the chat, with fields for the bill, the tip and the number of people."></picture>

It writes the page, clicks and types in it to see whether it works, and then shows it to you. This took 61 seconds.

</td>
</tr>
<tr>
<td valign="top">

**Give it a table or a long document**

Sums, dates and counts are computed over every row. Long files are searched for the passages that matter, and the answer says where they are.

</td>
<td valign="top">

**Send twenty agents at once**

Every line of a list becomes an agent of its own. On a 16 GB card an 8B model wrote 437 tokens per second for twenty of them together, and 107 for one alone.

</td>
</tr>
</table>

The chat page and `loki agent` give every model tools, instructions for the kind of work, and
checks, also models that were never trained to use tools. In a folder that you name, agents read,
change and run things, and ask you before every change. They remember what you tell them about
yourself, and you can see and delete all of it.

### Does that make a model better?

`loki quality MODEL` measures it: the same tasks, with the model alone and with the agent, and a
program that knows the right answers.

| Model, without thinking | Tasks | Alone | With the agent |
|---|---|---:|---:|
| Qwen3-0.6B Q4_K_M | 50, of kinds known while building it | 26 % | **58 %** |
| Qwen3-8B Q4_K_M | 40, of kinds known while building it | 68 % | **95 %** |
| Qwen3-8B Q4_K_M | 40, of other kinds | 62 % | **85 %** |

The last line is the honest one for new work. The checks find many mistakes, not all: what a model
knows by heart can still be wrong. [`docs/AGENT.md`](docs/AGENT.md) describes tools, skills and checks.

## Your coding tool with a local model

```sh
loki launch -m Qwen/Qwen3-8B-GGUF:Q4_K_M YOUR-TOOL
```

This starts your coding tool with a model on this computer. Address, context and project tools are
set for this one start, and its own settings stay as they are. Twelve of the common ones were
tested; [`docs/CODING_TOOLS.md`](docs/CODING_TOOLS.md) lists them.

- **The project is known.** A map of files and definitions, a search, and a memory of what was asked,
  changed and decided, whichever tool did it. A tree with 8.9 million lines is mapped in about a
  second once it was seen.
- **Names are checked.** `loki project check` finds files, functions and line numbers in an answer
  that do not exist.
- **Any other program** can ask the same through `loki mcp`, a server for the Model Context Protocol.

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img src="assets/speed-light.svg" alt="Answer speed in tokens per second: Qwen4-35B-A3B 157, Qwen3-8B 104, Muse-Glimmer 1.5 30B 33.7, MiMo-V2.6-Flash 10.1, GLM-5.3-Flash 9.2, DeepSeek-V4.1-Flash 9.0, MiniMax-M3.1-Flash 4.8" width="860">
</picture>

Measured with `loki bench --prompt-tokens 1500 --max-tokens 200` (median of several runs) and default
settings on a Ryzen 9 7950X, 96 GB DDR5-6000 and an RTX 4080 16 GB, Windows 11, Vulkan. A chat keeps
what it has read, so the next message starts within a fraction of a second on the smaller models and
after 3 to 6 seconds on the largest.

<details>
<summary><b>All numbers, also for reading the prompt</b></summary>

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

</details>

<details>
<summary><b>The same computer without its graphics card</b></summary>

| Model | Prompt tokens/s | Answer tokens/s |
|---|---:|---:|
| SmolLM2-135M Q4_K_M | 3,560 | 238 |
| Qwen2.5-0.5B Q4_K_M | 1,700 | 125 |
| Qwen3-0.6B Q4_K_M | 1,210 | 80 |
| Qwen3-8B Q4_K_M | 118 | 13 |

</details>

How these numbers come about and what bounds them is in [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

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
Direct3D 12. It is developed on Windows 11 with an NVIDIA card. The test suite has also passed on
Linux (x64 and ARM64, on the processor) and on macOS (Apple silicon, on its GPU). Reports from
[other hardware](https://github.com/bdwithganesh/loki/issues/new/choose) are very welcome.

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

34 quantization types of GGUF work on the processor, SafeTensors and PyTorch files load as well, and
Loki converts between them (`loki quantize`, `loki convert`). `loki inspect FILE` tells you whether a
model is supported before you load it. The exact matrix is in
[`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md).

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

## How it works

```mermaid
flowchart LR
    page["Chat page"] --> server
    terminal["Terminal"] --> server
    tools["Coding tools"] --> server
    programs["Your programs"] --> server
    subgraph Loki
        server["Server"] --> agent["Agent<br>tools, skills, checks"]
        agent --> engine["Engine"]
        server --> engine
        engine <--> cache["Cache<br>what was read before"]
    end
    engine --> gpu["Graphics card"]
    engine --> cpu["Processor"]
    engine --> ram["Memory"]
    engine --> ssd["SSD"]
```

- **Weights stay as they are.** The GPU reads the quantized weights of the file directly, so a model
  needs about as much video memory as its file is large. What does not fit is divided: the parts that
  every token needs on the card, experts in memory and on the SSD.
- **Long contexts by default.** The six large models start with everything they were trained for, up
  to 1,048,576 tokens. The cache grows with the conversation, so a short chat does not pay for it. See
  [`docs/LONG_CONTEXT.md`](docs/LONG_CONTEXT.md).
- **Several people at once.** Small models answer several requests in one batch, large ones take
  turns, and further requests wait in line.
- **Memory that is really free.** Loki asks the driver how much video memory it may use. A
  conversation that does not fit ends with a clear error, and the server keeps running.
- **Next-token prediction and speculation.** Qwen4 drafts tokens with its own prediction block. Other
  models can use a draft model or the text of the prompt. The answers are the same with and without.
- **Structured output.** JSON schemas are enforced while the model writes, not checked afterwards.

## Limits

- The largest models are bound by how fast main memory and the SSD deliver weights. No software makes
  a 150 GB model answer at 200 tokens per second on a desktop;
  [`docs/DECODE_PERFORMANCE.md`](docs/DECODE_PERFORMANCE.md) does the arithmetic.
- Large models have been tested on an NVIDIA card only. Other GPUs run the test suite or small models
  so far; [`docs/LIMITS.md`](docs/LIMITS.md) lists what was checked where.
- Loki uses one GPU. Several cards in one computer are not combined.
- Llama, Mistral, Qwen2 and Qwen3 have a cache of a fixed size. It is as long as fits into spare memory
  and at least 8192 tokens, if the model was trained for that.
- No audio. Of a video the chat page gives single pictures to a model that can see.

## Questions

<details>
<summary><b>Does anything leave my computer?</b></summary>

Not by itself. Loki connects to Hugging Face when you name a model that has to be downloaded. Agents
search and read the web only if you switch that on, and addresses inside your own network are refused.
A coding tool that you start with `loki launch` may have connections of its own.
</details>

<details>
<summary><b>My graphics card is small. Is it of any use?</b></summary>

Yes. Loki puts as many layers on the card as fit and computes the rest on the processor. An 8B model
reached 23 tokens per second with 4 GB of video memory and 41 with 5.5 GB, measured with that limit on
an RTX 4080. [`docs/LOW_MEMORY.md`](docs/LOW_MEMORY.md) has settings for computers with little memory.
</details>

<details>
<summary><b>Can several agents work at the same time?</b></summary>

Yes. With `--slots 20` an 8B model on a 16 GB card wrote 437 tokens per second for twenty agents
together, and 107 for one alone. Large models take turns.
</details>

<details>
<summary><b>Where are my chats, and what does Loki keep on the disk?</b></summary>

Chats are stored in your browser. The files of chats, notes and what a model has read are in the folder
`Loki` in the data folder of your system. What was read takes at most a tenth of the free space, and
never more than 32 GiB; `--disk-cache-mib 0` turns that off.
</details>

<details>
<summary><b>May I use it at work?</b></summary>

Loki has the [MIT license](LICENSE), so yes. The models have licenses of their own.
</details>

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

Each of the large models has a page of its own for the CPU and the GPU in [`docs/`](docs/). The
[changelog](CHANGELOG.md) lists what is new. Loki is younger than 1.0, so options may still change.

## Take part

Bug reports, measurements from your hardware and pull requests are welcome;
[CONTRIBUTING.md](CONTRIBUTING.md) shows how to build and test. Please report security problems as
described in [SECURITY.md](SECURITY.md). If Loki is useful to you, a star helps others to find it.
