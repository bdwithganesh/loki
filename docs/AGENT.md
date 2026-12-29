# Agents, tools and skills

A model alone answers from memory. The agent of Loki gives it tools, instructions for the
kind of work, and checks, and lets it work in steps until the task is done. The chat page uses
it for every message, `loki agent` brings it to the terminal, and `POST /v1/agent` to your
programs. It works with every model that Loki runs, also with those that were never trained to
use tools.

## What it does

| Part | What happens |
|---|---|
| Calculate | Sums, dates, counts and tables are computed by a JavaScript program in a sandbox of its own process, without network and without access to the computer. |
| Read | Long files are searched for the passages that matter, or for a pattern, which gives every line that fits and their number. Of a table the model first sees the columns and their ranges. |
| Look up | Web search (Wikipedia, or your own SearXNG or Brave Search) and reading pages. Off until you switch it on. Addresses inside your own network are refused. |
| Make | Files, web pages that your browser tests and shows, pictures and short videos. |
| Work in a folder | With `loki serve --workspace DIR` or `loki agent --folder DIR` it reads, changes and runs things there. Every change and every command waits for your yes. |
| Know the project | A map of all files and definitions, a search, and what was asked, changed and noted before. See [`CODING_TOOLS.md`](CODING_TOOLS.md). |
| Remember | What you tell about yourself and your wishes is noted and given to later chats. *Settings, Memory* shows all of it, and there you can add and delete notes. |
| Go on for long | Before a conversation fills the context, its older part is replaced by a summary for the model: facts taken from the messages themselves, and the model's own notes as far as they pass the checks. You still see everything. |
| Share work | A model can give parts of a large task to helpers that work at the same time. |

Pictures and videos are drawn by programs that the model writes. There is no image model
inside, so this is good for diagrams, posters and simple scenes, and does not give photographs.

Twelve skills hold instructions for kinds of work: coding, web pages, web apps, data analysis,
documents, letters, writing, research, mathematics, reading images, editing photos and video.
The fitting one is chosen by what you ask for, or by you. A skill is a folder with a
`SKILL.md`; put your own into `skills` of the data folder, or write them in the settings.

## The chat page

`loki serve MODEL --open` shows it. Nothing on it comes from the internet.

- **+** beside the box adds pictures and files, lets the model search the web, and chooses a skill.
  Files can also be dropped on the page or pasted.
- **The name of the model** in the box opens the list of your models and how much the model thinks.
- **What the model does** is shown while it works and folds into one line afterwards. The files it made
  are cards below the answer; pages and pictures open beside the chat, as they look or as code.
- **Below an answer** you copy it, ask for another one, or go on from there in a new chat. Other answers,
  and those to a changed last message, stay beside it: `‹ 1/2 ›`.
- **The name of a chat** opens what can be done with it: rename, keep at the top, save as Markdown, delete.
- `Ctrl K` finds chats, also by what was said in them, as well as settings and commands. *Settings,
  Shortcuts* lists all keys.

Code is coloured, tables line up their numbers, and formulas written in TeX are drawn.

## Checks against made-up answers

After an answer Loki compares it with what the conversation supports, and lists what it cannot
confirm:

- links and files that were never seen
- quotations that are not in what was read
- numbers that come from neither the question nor a file, a page or a program
- code with syntax errors, or examples that do not give what the text says
- tests that are said to have passed and never ran
- in a project: files, functions and line numbers that do not exist, and names in the wrong file

Web pages are used before they are done: the model writes a test that clicks and types in the real
page, and gets what the page shows then, its script errors and layout problems, and a picture if it
sees images. If it leaves this out for a page with buttons or fields, it is asked for it once.

An answer about a project for which nothing was looked up is sent back, and so is one about functions
whose text was not read.

Questions with one right result are solved a second time in another way. If both agree, the
answer says so. If they do not, a third way decides: when two agree against the first answer, it is
written again with their result.

Models with 20 billion parameters or more also proofread answers with tables. The numbers there are
mostly right, as a program has computed them, but the sentences around them say "the only one that
grew" or "in October" where the table shows something else. The model gets the answer and what was
computed, goes through every comparison, and writes the answer again if one does not fit. With
Qwen4-35B this found 24 of 25 such mistakes, and questioned 5 of 25 answers that had none. It takes
10 to 20 s, and is left out if the model writes less than 25 tokens per second. Qwen3-8B questioned
two of three right answers, so smaller models are not asked.

This finds many mistakes, not all of them. **Names, dates and facts that the model knows by
heart cannot be checked this way.** The page marks answers for which nothing was looked up or
computed. Let the model search the web when facts matter.

## How much it helps

`loki quality MODEL` gives the same model the same tasks twice, alone and with the agent. The
tasks are made anew from a seed, and a program knows the right answers. Without thinking:

| Model | Tasks | Alone | With the agent | Time per task |
|---|---|---:|---:|---|
| Qwen3-0.6B Q4_K_M | 50, kinds known while building | 26 % | 58 % | 0.5 to 0.7 s |
| Qwen3-8B Q4_K_M | 40, kinds known while building | 68 % | 95 % | 3.7 to 8.1 s |
| Qwen3-8B Q4_K_M | 40, other kinds | 62 % | 85 % | 2.8 to 8.3 s |

Small changes in the instructions move these numbers: earlier versions of the agent gave 88 to 95 %
in the second line and 78 to 82 % in the third.

The last line is the honest one. The agent was improved while looking at the kinds of the
first two, and for some frequent questions Loki prepares the program itself. The other kinds
were written afterwards (`--unseen`), and nobody has looked at them to improve the agent. Their
result has been used once: 20 tasks that ask for a form, such as a list or a sentence of a certain
kind, went from 75 % alone to 50 % with the agent, which asked for a program where there was nothing
to compute. That was corrected with other examples, and the same 20 tasks now reach 85 %. Of the 40
tasks in the table the model solved two alone that it got wrong with the agent.

These are tasks with a right answer: calculating, counting, dates, tables, code. How good a text
or a design is cannot be measured this way, and a larger model remains the best way to more
knowledge.

## Many agents at once

On the page, *Agents* turns every line of a list into an agent of its own. Standard models on a
GPU (Llama, Mistral, Qwen2 and Qwen3 without experts) share every step, so twenty agents
together get several times the speed of one. Muse-Glimmer shares its steps between up to eight.
Models with experts answer in turn.

```sh
loki serve Qwen/Qwen3-8B-GGUF:Q4_K_M --slots 20 --open
```

The same is under *Settings, Model, Made for: 20 agents at once*. The memory for the
conversations is divided among the slots so that the model stays on the GPU; 20 slots leave each
agent 3,072 tokens with this model on a 16 GB card. With fewer slots than agents the others take
turns, and conversations that have to leave their slot wait in the main memory instead of being
read again. Agents that begin with the same instructions read them once.

## In the terminal

```sh
loki agent MODEL "Find out why the test fails and fix it" --folder .
```

## From your programs

`POST /v1/agent` takes the messages of a conversation and answers with server-sent events. The
events and options are in [`REFERENCE.md`](REFERENCE.md).
