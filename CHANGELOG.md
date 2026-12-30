# Changelog

## 0.1.1

Muse-Glimmer 1.5 30B writes about twice as fast on the NVIDIA card it was measured on, and there are
native installers.

### Muse-Glimmer 1.5 30B

- Several conversations share one pass of the GPU, and one pass of the draft model. On an RTX 4080 four
  agents that think with the effort `xhigh` write about 300 tokens per second together, and one alone 120.
  They took turns before.
- The matrix units of the GPU (`VK_KHR_cooperative_matrix`) do the products of the model and of its draft
  model where the Vulkan driver offers them. Tested on an NVIDIA card only. `LOKI_GPU_CORES=0` goes
  without them.
- The GPU makes a short list of the likely tokens, so that the processor does not go through all
  202,048 of them for every token.
- More types of matrices on the GPU, also mixed in one file.
- Prompts are read in parts beside the answers that are being written, one after the other, much shorter
  ones first. A context that grows stays in the video memory while there is room.

### All models

- Tokens are chosen at random in another way, with the same probabilities. A draft model that uses the
  same random numbers is right more often. **The same `seed` gives another text than in 0.1.0.**
- `--kv-type int8` for the caches of Qwen4 and Muse-Glimmer on the GPU.
- A file that claims more blocks than it has tensors is an error instead of a very large allocation.
- Native installers beside the archives: MSI and a setup program for Windows, deb, rpm and AppImage for
  Linux, pkg and dmg for macOS. They are not signed, so Windows and macOS warn when one is opened.
- Files of models that are damaged were tried in about 40,000 variants. Each was an error or an
  answer, none stopped the program.

## 0.1.0

The first release.

### Models and scope

- Llama, Mistral, Qwen2, Qwen2.5, Qwen3, Mixtral and Qwen3-MoE from GGUF, SafeTensors and PyTorch.
- Qwen4-35B-A3B and Muse-Glimmer 1.5 30B, both with image input.
- Loki concentrates on models under 100B. GLM-5.3-Flash, MiMo-V2.6-Flash, MiniMax-M3.1-Flash and
  DeepSeek-V4.1-Flash live in the sister repository
  [loki-big-moe](https://github.com/bdwithganesh/loki-big-moe). `loki inspect` still recognizes their
  files and points to `loki-big-moe`, as does the error when one is loaded.
- Qwen4 and Muse-Glimmer start with their full trained context, up to 1,048,576 tokens, and their
  cache grows with the conversation.

### Agents and the chat page

- `loki serve` with a chat page, the OpenAI (`/v1/chat/completions`, `/v1/completions`,
  `/v1/responses`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) and Gemini interfaces,
  streaming, tools, images and JSON schemas. The number of concurrent conversations follows from the
  free memory.
- Agents that use tools: calculate, read and search files, make pages, pictures and videos, and look
  things up on the web. Twenty and more can work at the same time. The model and how it is loaded can
  be changed on the page.
- A clean chat layout: a box to write in, with files, web, skills, the model and its thinking in two
  menus. The steps of an answer fold into one line, files that were made appear as cards, and other
  answers stay beside the first one. Code is coloured and formulas are drawn. Chats can be renamed,
  kept at the top, saved as Markdown and found by what was said in them.
- Answers are compared with what was read and computed, and unsupported claims are named. Large
  models proofread the sentences around their tables. Twelve skills hold instructions for kinds of
  work, and you can write your own.
- Lengths, letters and tables that were asked for are counted. An answer that is nearly right is
  changed instead of written anew, and placeholder tables or made-up pictures are sent back.
- Models test the pages they write in a sandboxed browser preview that clicks, types and inspects the
  result.
- A chat in the background that needs your permission says so in the list of chats and in a note.
- `loki run MODEL "question"`, `loki chat`, `loki agent`, `POST /v1/agent`, `loki doctor`,
  `loki bench` and `loki quality`.
- Models are downloaded by repository name: `owner/name:Q4_K_M`.
- Memory across chats, and summaries for conversations that get too long. See
  [`docs/AGENT.md`](docs/AGENT.md).

### Coding tools

- `loki launch claude`, `codex`, `gemini`, `opencode`, `qwen`, `copilot`, `crush`, `cline`, `kilo`, `pi`,
  `goose`, `aider` and others start with the model of this computer.
- `loki project` and `loki mcp` know a project of any size: a map, a search, a memory of what was
  changed and why, and a check for files and functions that do not exist. See
  [`docs/CODING_TOOLS.md`](docs/CODING_TOOLS.md).

### Speed

- Weights stay quantized on the GPU, so a model needs about as much video memory as its file.
- A GPU inside the processor is only used if it is faster than the cores.
- The processor has kernels for AVX-512, AVX2 and 64-bit ARM.
- Prompts are read 8 to 55 times as fast as before the release, depending on the model, and long
  conversations no longer slow small models down much. See [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).
- Qwen4-35B reads prompts 3.4 times as fast: 1,157 instead of 336 tokens per second for 1,500 tokens,
  and a text of 103,694 tokens in 90 s. A new picture of 1280×720 is answered after about 2 s.
- Muse-Glimmer guesses ahead with a DFlash-2 draft model that lies beside it: 65 instead of 37 tokens
  per second on average over seven kinds of text, 38 for a story and 85 for JSON. Answers stay the same.
- Kernels that read prompts share more of what they unpack. Muse-Glimmer reads 331 instead of 281
  tokens per second.
- What was read once is kept in memory and on disk, and is not read again after a restart or in
  another conversation that begins alike. Conversations with images are cached as well.
- The GPU also encodes images, 4 to 13 times as fast as the processor.
- `loki serve MODEL` finds the `mmproj` file beside the model automatically, and `loki run` does so
  when `--image` is given. `--mmproj none` leaves the file out.
- The page lets the server read the instructions of the agent when it is opened (Qwen4-35B first step:
  5.9 s instead of 13.1 s).
- Twenty conversations with an 8B model get 437 tokens per second together, instead of 107 for one.

### Fixed before the release

- The output head of Qwen4 was wrong on the GPU.
- Long prompts of large models could make Windows reset the GPU, and video memory budgets ignored how
  much the driver really grants (including up to ~500–650 MiB taken by driver kernel recompilation).
- Work that kept a GPU busy for more than five seconds gave wrong results without an error.
- Qwen4-35B on the GPU could end an answer with "batch dispatch budget exceeded", mostly after an
  earlier answer had been cut off.
- If the GPU refused memory to one conversation while another was allocating, the other could receive
  the error while the first proceeded without memory.
- An answer ended after 512 tokens if the client named no limit (now up to 32,768), and errors while
  streaming are logged on the server.
- The agent asked for a program where only a form was wanted, Python loops were not flagged in the JS
  sandbox, and table revenue hints summed unit prices instead of count × price.
- Pages defining names matching preview helpers (such as `wait`) failed in preview; wide drawings were
  cut off; and numbers like `5 136` could split across lines in tables.
