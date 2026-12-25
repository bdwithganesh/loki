# Coding tools, project memory and the cache

Programs that work on code read a lot before they do anything: their own instructions, the files
of the project, and all of that again in the next session. On a local model this reading takes
most of the time. Loki keeps what was read, knows the project without reading it, and remembers
what was changed and why. All of it works without the chat page.

## Start a coding tool with a local model

```sh
loki launch -m Qwen/Qwen3-8B-GGUF:Q4_K_M claude
loki launch codex exec "fix the failing test"
loki launch opencode
```

`loki launch` uses the server on port 8080, or starts one that ends with the program. Address, key,
model and context are passed for this one start; the settings files of the program stay as they
are. `--print` shows what would be set, and without a program you get the settings for others.

| Program | State |
|---|---|
| Claude Code 2.1 (`claude`), Codex 0.177 (`codex`), OpenCode 2.5 (`opencode`) | tested with real tasks: found and fixed a bug, wrote a function with tests |
| Gemini CLI 0.74 (`gemini`), Qwen Code 0.31 (`qwen`), Copilot CLI 1.0 (`copilot`), Crush 1.2 (`crush`), Cline 3.0 (`cline`), Kilo Code 7.11 (`kilo`), Goose 1.64 (`goose`), Pi 0.73 (`pi`) | tested with a question about a project and with a function and its test |
| Aider 0.86 (`aider`) | tested with the function and its test: right in 2 of 3 runs. In one it added a file to the chat instead of making the change |
| OpenHands (`openhands`) | set up as its documentation says, not tested |
| any other | gets `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` and the like |

The tested ones also learn how long the context is and get the project tools below. Pi has
no such tools; it is told how to use `loki project` in its shell. Aider has a map of its own. Where your own settings could get in
the way, it is like this:

- Gemini CLI has a settings folder of its own, `gemini` in the data folder of Loki. With yours it could
  send the project to the account of Google that you have chosen there. Its web search is off,
  because servers of Google do it.
- Copilot runs in its offline mode, so nothing goes to GitHub.
- Crush reads your `crushrc` and the settings of the project, but not your global `crush.json`.
- Cline keeps its own list of MCP servers if you have one. Add the project tools to it with
  `cline mcp install loki -- loki mcp`.

These programs need a context of 32,768 tokens or more, and a model that is good with tools. With
a small one they start, but do not get far.

## What Loki knows about a project

The first look at a project reads every file once and keeps a map: files, functions, types, and
which of them the others use most. Rust, Python, JavaScript, TypeScript, Go, C, C++, Java, C#, Kotlin,
Swift, PHP, Ruby, Lua, shell scripts, SQL and others are understood. After that only changed files are read. For a tree with 24,909
files and 8.9 million lines the map takes 0.5 to 1.1 s and finding a definition 0.7 s; for this
repository both take 0.1 to 0.3 s.

Started with `loki launch`, a coding tool gets this over the Model Context Protocol. For programs
that you start yourself, add the command `loki mcp` to their list of MCP servers.

| Tool | Gives |
|---|---|
| `project_overview` | the map, how the project is built, notes, and what was changed last |
| `find_definition` | where a name is defined, its text and the lines that use it |
| `search_project` | the functions that fit a question best, or every line that fits a pattern such as `fn \w+_slot\(`, and how many there are |
| `project_memory` | notes, requests and changes of earlier sessions, whichever program made them |
| `remember` | keeps a decision, a command that works, a trap |
| `check_names` | what an answer names that does not exist: files, functions, line numbers |

The same in the terminal, without any model:

```sh
loki project map
loki project find Engine::load
loki project search "where is the queue limited"
loki project memory
loki project remember "The tests need the folder testdata"
loki project check < answer.md      # ends with an error if something in it does not exist
loki project forget                 # lists all entries; --all forgets everything
```

Changes are noticed by comparing files, not by trusting a program to report them. So a session in
one tool knows what another one, or you in an editor, changed since.

`check_names` compares names, not meaning. An answer can name only things that exist and still be
wrong about what they do.

## The agent of Loki

`loki agent MODEL "question"` and the chat page with `--workspace DIR` use the same knowledge, and do
more by themselves: a question begins with a search, a function that the answer is about has to be
read first, and names that do not exist send the model back to look.

Asked where something is done in this repository, with the name of the right function as the test:

| Model, without thinking | Questions | Before | Now |
|---|---|---:|---:|
| Qwen3-8B Q4_K_M | 14 used while building this | 3 | 12 |
| Qwen3-8B Q4_K_M | 14 written afterwards | 6 | 8 |
| Qwen4-35B-A3B Q4_K_M | the same 14 written afterwards | | 13 |

The questions written afterwards are the honest measure: the search was improved while looking at
the others. In these runs the 8B took about 7 s for a question, the 35B 54 s.

## What was read is not read again

Loki keeps the state of the model for text that it has read, in blocks of 512 tokens, in the main
memory and on the disk. A new conversation that begins like an earlier one goes on from there, also
after a restart, and also in another project if only the end differs.

| First request of | Tokens | Read anew | From the disk, after a restart |
|---|---:|---:|---:|
| OpenCode | 14,990 | 56.9 s | 1.6 s |

Measured with Qwen4-35B on an RTX 4080 with 16 GB. In another project the first request of Codex
(8,762 tokens) took 1.7 s instead of 29.1 s, and that of Claude Code (13,464 tokens) 13.8 s instead
of 46.4 s, because it puts the folder of the project near the beginning.

When something changes further up in a long conversation, because you edit a message or the program
shortens its history, most models cannot go back to any place they like. So Loki keeps a place to
return to about every 8,192 tokens. A text of 32,439 tokens was read in 132 s; changed at 90 % of its
length it took 35 s, at 60 % 70 s, and at 30 % 102 s.

Images are part of this. Their tokens all look the same to the model's vocabulary, so Loki names
them after what the model sees in the image: the same image is not read again, and another one in its
place is not mistaken for it. A chat in which Qwen4 drew a chart, looked at it and answered had
12,414 tokens at its end. It read 11,831, where it had read 49,094 for a chat of about 10,000 before.

The answers are the same with and without the cache. For Qwen3, Qwen4 and Muse this was compared
token by token, for Qwen4, Muse and MiMo with images as well. Models that work partly on the
processor, like MiMo, give slightly different numbers from run to run, with the cache or without.

- `--disk-cache-mib N` sets the size on the disk, 0 switches it off. The state of 16,500 tokens of
  Qwen4 takes about 640 MB.
- `--parking-mib N` does the same for the main memory.
- *Settings, Server, Clear* on the page and `POST /v1/cache/clear` delete all of it.

## Where it is kept, and who can read it

Everything stays on this computer, in the data folder of Loki: `projects` holds the maps and memories,
`notes` the notes for all chats, `cache` what was read. None of it is encrypted. The cache is made
from your conversations, and whoever can read the folder could get text back from it. For
confidential work start with `--disk-cache-mib 0`, and use *Settings, Memory* or `loki project forget
--all` to delete what is remembered.
