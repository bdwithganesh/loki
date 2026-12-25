# Changelog

## 0.2.0, not released yet

### Two programs

- Loki now concentrates on models under 100B. GLM-5.3-Flash, MiMo-V2.6-Flash, MiniMax-M3.1-Flash and
  DeepSeek-V4.1-Flash have moved to [loki-big-moe](https://github.com/bdwithganesh/loki-big-moe), with their
  options `--host-expert-cache-mib`, `--mimo2-prefill-chunk`, `--expert-cache-mib`, `--expert-io-threads`,
  `--prefill-chunk`, `--engram`, `--no-engram` and `--engram-cache-mib`. `loki inspect` still knows their
  files and says where they run, and so does the error when one is loaded.

### Agents and the chat page

- A new chat page with agents that use tools: calculate, read and search files, make pages, pictures and
  videos, and look things up on the web. Twenty and more can work at the same time. The model and how
  it is loaded can be changed there.
- The page is simple at first sight: a box to write in, with files, web, skills, the model and its thinking
  in two menus. The steps of an answer fold into one line, files that were made are cards, and another
  answer stays beside the first one. Code is coloured and formulas are drawn. Chats can be renamed, kept
  at the top, saved as Markdown and found by what was said in them.
- Answers are compared with what was read and computed, and what has no support is named. Large models
  proofread the sentences around their tables. Twelve
  skills hold instructions for kinds of work, and you can write your own.
- Lengths, letters and tables that were asked for are counted. An answer that is nearly right is
  changed instead of written anew, and tables of placeholders and made-up pictures are sent back.
- Models use the pages they write: a test clicks and types in the running page and gets what it shows.
- A chat in the background that needs your permission says so in the list of chats and in a note.
- `loki agent` does the same in the terminal, `POST /v1/agent` for programs, and `loki quality` measures
  how much it helps a model.
- A memory across chats, and summaries for conversations that get too long. See
  [`docs/AGENT.md`](docs/AGENT.md).

### Coding tools

- `loki launch claude`, `codex`, `gemini`, `opencode`, `qwen`, `copilot`, `crush`, `cline`, `kilo`, `pi`,
  `goose`, `aider` and others start with the model of this computer.
- `loki project` and `loki mcp` know a project of any size: a map, a search, a memory of what was
  changed and why, and a check for files and functions that do not exist. See
  [`docs/CODING_TOOLS.md`](docs/CODING_TOOLS.md).
- The OpenAI Responses interface and that of Gemini.

### Speed

- What was read once is kept in memory and on the disk, and is not read again after a restart or in
  another conversation that begins alike. A long conversation that is changed further up goes on from
  the last place before the change.
- Conversations with images are kept as well. Before, every request with an image in it read the whole
  conversation again.
- The GPU also encodes images, 4 to 13 times as fast as the processor. With Qwen4-35B, the answer to
  a new picture of 1280×720 begins after 3.5 s instead of 8.3 s.
- The page lets the server read the instructions of the agent when it is opened. With Qwen4-35B the
  first step of a first chat took 5.9 s instead of 13.1 s.
- Twenty conversations with an 8B model get 437 tokens per second together, instead of 107 for one.
- Qwen4-35B reads prompts 3.4 times as fast: 1,157 instead of 336 tokens per second for 1,500 tokens,
  and a text of 103,694 tokens in 90 s. A new picture of 1280×720 is answered after about 2 s.
- `loki serve MODEL` finds the file for images beside the model by itself, as the page already did, and
  `loki run` does so when there is an image. Before, a model that can see told you that it cannot.
  `--mmproj none` leaves the file out.
- Muse-Glimmer guesses ahead with a DFlash-2 draft model that lies beside it: 65 instead of 37 tokens
  per second on average over seven kinds of text, 38 for a story and 85 for JSON. Answers stay the same.
- Kernels that read prompts share more of what they unpack. Muse-Glimmer reads 331 instead of 281
  tokens per second.

### Corrected

- The agent asked for a program where only a form was wanted, such as a list in alphabetical order,
  and spoiled right answers that way.
- A model that writes Python where JavaScript runs is told so for loops as well. Checking a photo of a
  receipt took four tries and 13 s, and now two and 5 s.
- For the question what each item of a table brought in, the agent proposed a program that added up the
  prices instead of the sales. The question of the recording in the README now takes about 30 s
  instead of 42 to 75.
- Numbers like 5 136 are no longer divided between two lines on the page.
- Qwen4-35B on the GPU could end an answer with the error "batch dispatch budget exceeded", mostly
  after an earlier answer had been cut off.
- An answer ended after 512 tokens if the client named no limit. Now it may have 32,768.
- Errors while an answer is streamed are written into the log of the server.
- Qwen4-35B planned all video memory for itself and ended above the budget, because the driver takes
  up to 650 MiB more while it works. Windows then moved parts of the model to main memory.
- If the GPU refused memory to one conversation while another one was getting some, the other one
  could be told of the error, and the first went on without its memory.
- Pages that have a function or constant named like one of the preview, such as `wait`, did not run
  in it.
- Drawings that are wider than the panel beside the chat were cut off, and numbers in tables could
  break in the middle.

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

- Prompts are read 8 to 55 times as fast as before the release, depending on the model, and long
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
