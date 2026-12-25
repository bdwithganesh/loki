"use strict";

/* Turns of a chat: the question, what the model did, and the answer. */

/* ---------- What the model did for an answer ---------- */

const quoted = (text) => `“${String(text ?? "").replace(/\s+/g, " ").slice(0, 80)}”`;
const siteOf = (address) => {
  try {
    return new URL(address).hostname.replace(/^www\./, "");
  } catch {
    return String(address);
  }
};

/** A call in words: while it runs, and afterwards. */
const DEEDS = {
  run_code: () => ["Calculating", "Calculated"],
  list_files: () => ["Looking at the files", "Looked at the files"],
  read_file: ({ path }) => [`Reading ${path}`, `Read ${path}`],
  search_files: ({ query }) => [`Searching the files for ${quoted(query)}`, `Searched the files for ${quoted(query)}`],
  find_code: ({ name }) => [`Looking up ${name}`, `Looked up ${name}`],
  remember: ({ text }) => [`Noting ${quoted(text)}`, `Noted ${quoted(text)}`],
  write_file: ({ path }) => [`Writing ${path}`, `Wrote ${path}`],
  edit_file: ({ path }) => [`Changing ${path}`, `Changed ${path}`],
  run_command: ({ command }) => [`Running ${quoted(command)}`, `Ran ${quoted(command)}`],
  web_search: ({ query }) => [`Searching the web for ${quoted(query)}`, `Searched the web for ${quoted(query)}`],
  read_page: ({ url }) => [`Reading ${siteOf(url)}`, `Read ${siteOf(url)}`],
  show_page: ({ path }) => [`Testing ${path}`, `Tested ${path}`],
  make_image: ({ path }) => [`Drawing ${path}`, `Drew ${path}`],
  use_skill: ({ name }) => [`Reading the skill ${name}`, `Read the skill ${name}`],
  delegate: ({ tasks }) => {
    const count = Array.isArray(tasks) ? `${tasks.length} helpers` : "helpers";
    return [`Giving the work to ${count}`, `Gave the work to ${count}`];
  },
};
const deedOf = (name, given) => (DEEDS[name] ?? (() => [name, name]))(given ?? {});

function argumentsOf(call) {
  try {
    return JSON.parse(call.function.arguments) ?? {};
  } catch {
    return {};
  }
}

/** Why the model had to answer again, by the beginning of the message that told it so. */
const REASONS = [
  ["[Do not do this in your head", "Answered from memory, and was told to calculate"],
  ["[You said what you will do", "Announced the work, and was told to do it"],
  ["[This has been solved carefully", "Got another result in two other ways, and took it"],
  ["[You have not looked at", "Was told to look at the page after the change"],
  ["[You have looked up nothing", "Answered without looking, and was told to look it up"],
  ["[Your answer is about functions", "Was told to read the code that it names"],
];

const textOf = (message) => typeof message.content === "string"
  ? message.content
  : (message.content ?? []).filter((part) => part.type === "text").map((part) => part.text).join("\n");

/** Split the messages of a turn into steps and the answer. */
function readTurn(turn, helpers) {
  const steps = [];
  const made = new Set();
  const sources = new Set();
  let answer = "";
  if (turn.memory) steps.push({ label: "Read its notes from earlier chats", text: turn.memory });
  if (turn.project) steps.push({ label: "Read what it knows of the project", text: turn.project });
  // A summary takes the place of older messages for the model only: here they all stay.
  turn.messages.forEach((message, i) => {
    if (message.covers !== undefined) {
      steps.push({ label: "The chat got too long to read it all, so it went on with a summary", text: textOf(message) });
      return;
    }
    if (message.role !== "assistant") return;
    const next = turn.messages.slice(i + 1).find((other) => other.covers === undefined);
    if (message.reasoning_content) {
      const time = message.thought_ms ? ` for ${seconds(message.thought_ms)}` : "";
      steps.push({ label: `Thought${time}`, text: message.reasoning_content, thought: message.thought_ms ?? 0 });
    }
    const calls = message.tool_calls ?? [];
    if (!calls.length) {
      if (!next) answer = message.content;
      else {
        const told = textOf(next);
        const [, reason] = REASONS.find(([start]) => told.startsWith(start)) ?? [];
        steps.push({
          label: reason ?? "Wrote a draft, and corrected it after a check",
          markdown: message.content,
          text: told.replace(/^\[|\]$/g, ""),
        });
      }
      return;
    }
    if (message.content) steps.push({ say: message.content });
    for (const call of calls) {
      const given = argumentsOf(call);
      const result = turn.messages.find((other) => other.tool_call_id === call.id);
      let [doing, did] = deedOf(call.function.name, given);
      // The harness itself has looked at the files before the model began.
      if (call.id.startsWith("look_") && /\bread\(/.test(given.code)) [doing, did] = DEEDS.list_files();
      const failed = result?.failed === true;
      steps.push({
        label: result ? (failed ? `${did}: this failed` : did) : doing,
        code: given.code ?? given.command ?? given.content ?? given.new,
        text: result ? textOf(result) : "",
        running: !result && !turn.done,
        failed,
        helpers: result ? null : helpers?.get(call.id)?.filter(Boolean),
      });
      if (!result || failed) continue;
      if (["write_file", "edit_file", "make_image"].includes(call.function.name)) made.add(result.saved ?? given.path);
      if (call.function.name === "read_page") sources.add(given.url);
    }
  });
  return { steps, answer, made: [...made], sources: [...sources] };
}

/** All steps in one line: how long it thought, and the first things it did. */
function inShort(steps) {
  const thoughts = steps.filter((step) => step.thought !== undefined);
  const time = thoughts.reduce((sum, step) => sum + step.thought, 0);
  const deeds = [...new Set(steps.filter((step) => step.thought === undefined && step.label && !step.failed).map((step) => step.label))];
  const small = (text) => (/^[A-Z][a-z]/.test(text) ? text[0].toLowerCase() + text.slice(1) : text);
  const parts = [thoughts.length ? `Thought${time ? ` for ${seconds(time)}` : ""}` : "", ...deeds.slice(0, 2)].filter(Boolean);
  if (deeds.length > 2) parts.push(`${deeds.length - 2} more`);
  if (!parts.length) return "What it did";
  const line = parts.map((part, i) => (i ? small(part) : part));
  return line.length < 2 ? line[0] : `${line.slice(0, -1).join(", ")} and ${line.at(-1)}`;
}

/** One line for a step; it opens to show the program and its result. */
function stepNode(step) {
  if (step.say) return el("li", { className: "say" }, el("p", { dir: "auto" }, step.say));
  const label = step.running ? `${step.label}…` : step.label;
  const className = step.failed ? "failed" : step.running ? "running" : "";
  if (step.helpers?.length) {
    return el("li", { className }, el("p", {}, label), el("ul", { className: "helpers" }, ...step.helpers.map((helper) =>
      el("li", {}, ring({ working: "working", done: "news", failed: "failed" }[helper.state]),
        el("span", { className: "task", title: helper.task }, helper.task),
        el("span", { className: "quiet" }, helper.tool ? deedOf(helper.tool, {})[0].replace(/ (undefined|“”)/, "") : "")))));
  }
  if (!step.code && !step.text && !step.markdown) return el("li", { className }, el("p", {}, label));
  const inside = [];
  if (step.markdown) {
    const draft = el("div", { className: "answer" });
    showMarkdown(draft, step.markdown);
    inside.push(draft);
  }
  if (step.code) inside.push(el("pre", { tabIndex: 0 }, el("code", {}, step.code)));
  if (step.text) inside.push(el("div", { className: "text", dir: "auto" }, step.text.length > 20000 ? `${step.text.slice(0, 20000)}…` : step.text));
  const node = el("details", { open: step.open === true }, el("summary", {}, label), ...inside);
  return el("li", { className }, node);
}

/** Refresh the list of steps, but keep the lines that did not change, as they may be open. */
function showSteps(list, steps) {
  const marks = steps.map((step) => JSON.stringify([step.label ?? step.say, step.running, step.text?.length, step.code?.length, step.helpers?.map((helper) => helper.state + helper.tool)]));
  const known = list.marks ?? [];
  let same = 0;
  while (same < known.length && known[same] === marks[same]) same++;
  // Text of a running thought grows in place.
  const grows = same === known.length - 1 && same === steps.length - 1 && steps[same].open && list.lastChild?.querySelector(".text");
  if (grows) {
    grows.textContent = steps[same].text;
  } else {
    while (list.childNodes.length > same) list.lastChild.remove();
    list.append(...steps.slice(same).map(stepNode));
  }
  list.marks = marks;
}

/* ---------- Turns ---------- */

function showTurns(toEnd) {
  const fresh = !current.turns.length;
  $("welcome").hidden = $("starters").hidden = !fresh;
  $("caution").hidden = fresh;
  $("talk").classList.toggle("fresh", fresh);
  $("turns").replaceChildren(...current.turns.map((_, i) => turnNode(current, i)));
  if (toEnd) follow(true);
}

/** The node for a question with its answer. It follows the work on it. */
function turnNode(chat, index) {
  const turn = chat.turns[index];
  const { text, images = [], files = [] } = turn.question;
  const long = text.length > 280;
  const asked = el("div", { className: "asked" });
  if (images.length || files.length) {
    const shown = files.filter((file) => !images.some((image) => image.file === file));
    asked.append(el("div", { className: "given" },
      ...images.map(({ url }, n) => el("img", { src: url, alt: `Image ${n + 1} of the message` })),
      ...shown.map((file) => fileCard(chat, file))));
  }
  if (text) asked.append(el(long ? "div" : "h2", { className: long ? "question long" : "question", dir: "auto", tabIndex: long ? 0 : -1 }, text));
  asked.append(el("div", { className: "tools" },
    text ? copyIcon(() => text, "Copy the message") : null,
    iconButton("edit", "Change the message", () => startEdit(chat, index))));
  const node = el("article", { className: "turn" }, asked);
  const steps = el("ol", { className: "steps" });
  const folded = el("details", { className: "work", open: true }, el("summary"), steps);
  const answer = el("div", { className: "answer" });
  const made = el("div", { className: "made" });
  const doubts = el("div", { className: "doubts", hidden: true });
  const checked = el("p", { className: "checked", hidden: true }, "Solved again in another way, with the same result.");
  const asking = el("div", { className: "permission", hidden: true });
  const problem = el("p", { className: "problem", hidden: true });
  problem.setAttribute("role", "alert");
  const under = el("div", { className: "under" });
  node.append(folded, answer, checked, made, doubts, asking, problem, under);

  let finished = false;
  const refresh = () => {
    const live = jobs.get(chat)?.turn === turn ? jobs.get(chat) : null;
    const view = readTurn(turn, live?.helpers);
    if (live && !live.begun) view.steps.push({ label: "Waits until another agent is done", running: true });
    if (live?.thought) view.steps.push({ label: "Thinking", text: live.thought, running: true, open: true });
    if (live?.checking) view.steps.push({ label: "Solving it again in another way", running: true });
    if (live?.begun && !view.steps.length && !live.text) view.steps.push({ label: "Reading", running: true });
    showSteps(steps, view.steps);
    folded.hidden = !view.steps.length;
    folded.classList.toggle("ended", turn.done);
    node.classList.toggle("live", Boolean(live));
    if (turn.done && !finished) {
      finished = true;
      folded.open = value("openSteps");
      folded.firstChild.textContent = inShort(view.steps);
    }
    // A call that a small model writes as text is no part of the answer.
    const typed = live?.text && !/^\s*(<tool_call|\{\s*"name")/.test(live.text) ? live.text : "";
    showMarkdown(answer, typed || view.answer);
    if (turn.done) showMade(chat, made, view);
    checked.hidden = turn.confirmed !== true;
    doubts.hidden = !turn.doubts?.length;
    if (!doubts.hidden && !doubts.childElementCount) {
      doubts.append(el("h3", {}, "Not confirmed"), el("ul", {}, ...turn.doubts.map((doubt) => el("li", { dir: "auto" }, doubt))));
    }
    showAsking(asking, live?.asking);
    problem.hidden = !turn.problem;
    problem.textContent = turn.problem ?? "";
    showUnder(under, chat, index, view.answer);
  };
  refresh();
  watch(turn, node, refresh);
  return node;
}

const KINDS = [
  [isPicture, "picture", "Picture"], [isVideo, "film", "Video"], [(path) => ending(path) === "svg", "picture", "Drawing"], [isPage, "page", "Page"],
  [(path) => ["csv", "tsv", "xlsx", "xls"].includes(ending(path)), "file", "Table"], [(path) => ["md", "txt", "docx", "pdf"].includes(ending(path)), "file", "Text"],
];

/** A file as a card that opens it. */
function fileCard(chat, path) {
  const [, drawing, kind] = KINDS.find(([is]) => is(path)) ?? [null, "file", FAMILY_OF[ending(path)] ? "Code" : "File"];
  const open = button("", () => openDesk(chat, path), "card");
  open.append(icon(drawing), el("span", { className: "task", title: path }, path.split("/").pop()), el("span", { className: "quiet" }, kind));
  return open;
}

/** Files that the model made, and pages it has read. */
function showMade(chat, place, { made, sources }) {
  const key = JSON.stringify([made, sources]);
  if (place.key === key) return;
  place.key = key;
  const seen = made.filter((path) => isPicture(path) || isVideo(path));
  place.replaceChildren(
    ...seen.map((path) => el("figure", {}, showSource(isVideo(path) ? el("video", { controls: true, loop: true }) : el("img", { alt: path }), chat, path))),
    made.length ? el("div", { className: "files" }, ...made.map((path) => fileCard(chat, path))) : "",
    sources.length ? el("p", { className: "quiet" }, "Pages read: ",
      ...sources.flatMap((url, i) => [i ? ", " : "", link(url, siteOf(url), url)])) : "");
}

/** What an edit takes away and adds, with one line around it that stays. */
function changedLines(before, after) {
  const most = Math.min(before.length, after.length);
  let first = 0;
  while (first < most && before[first] === after[first]) first += 1;
  let last = 0;
  while (last < most - first && before.at(-1 - last) === after.at(-1 - last)) last += 1;
  const stays = (lines) => lines.map((line) => `  ${line}`);
  return [
    ...stays(before.slice(Math.max(0, first - 1), first)),
    ...before.slice(first, before.length - last).map((line) => `- ${line}`),
    ...after.slice(first, after.length - last).map((line) => `+ ${line}`),
    ...stays(before.slice(before.length - last).slice(0, 1)),
  ];
}

/** Ask the user before a command or a change of their files. */
function showAsking(place, asking) {
  place.hidden = !asking;
  if (!asking || place.call === asking.call.id) return;
  place.call = asking.call.id;
  const { name, arguments: given } = asking.call;
  const command = name === "run_command";
  const content = command ? given.command : name === "edit_file"
    ? changedLines(String(given.old).split("\n"), String(given.new).split("\n")).join("\n")
    : given.content;
  place.replaceChildren(
    el("p", {}, command ? "The model wants to run this command:" : `The model wants to ${name === "edit_file" ? "change" : "write"} ${given.path}:`),
    el("pre", { tabIndex: 0 }, el("code", {}, content ?? "")),
    el("div", {},
      button("Allow", () => asking.answer("yes"), "main"),
      button(command ? "Allow all commands in this chat" : "Allow all changes in this chat", () => asking.answer("always")),
      button("Do not allow", () => asking.answer("no"))));
}

/** The model had nothing but the words of the user, and did not check anything either. */
const isFromMemory = ({ question, messages, confirmed }) =>
  !confirmed && !question.files?.length && !question.images?.length && !messages.some((message) => message.role === "tool");

/** What was measured, and what can be done with the answer. */
function showUnder(place, chat, index, answer) {
  const turn = chat.turns[index];
  if (!turn.done) {
    place.replaceChildren();
    return;
  }
  const facts = [];
  if (value("facts")) {
    if (turn.speed) facts.push(["Speed", `${turn.speed < 20 ? turn.speed.toFixed(1) : Math.round(turn.speed)} tokens/s`]);
    if (turn.took) facts.push(["Time", seconds(turn.took), turn.tokens ? `${turn.tokens.toLocaleString()} tokens were written.` : ""]);
    if (answer.length > 160 && isFromMemory(turn)) {
      facts.push(["Source", "from memory", "Nothing was looked up or computed for this answer. Check what matters to you, or let the model search the web."]);
    }
    if (turn.skill) facts.push(["Skill", titleOf(turn.skill), "The skill that the model has used."]);
  }
  if (turn.stopped) facts.push(["End", turn.stopped]);
  const last = index + 1 === chat.turns.length;
  const { before = [], after = [] } = turn;
  const all = before.length + after.length + 1;
  const pager = last && all > 1 && !jobs.has(chat) ? el("div", { className: "pager" },
    iconButton("left", "The answer before", () => showVersion(chat, -1)),
    el("span", {}, `${before.length + 1}/${all}`),
    iconButton("right", "The next answer", () => showVersion(chat, 1))) : null;
  if (pager) {
    pager.firstChild.disabled = !before.length;
    pager.lastChild.disabled = !after.length;
  }
  // What has no answer says why without being asked.
  place.classList.toggle("last", last || !answer);
  place.replaceChildren(...[
    pager,
    answer ? copyIcon(() => answer, "Copy the answer") : null,
    last ? iconButton("again", "Answer again", () => ask(chat, index)) : null,
    chat.turns.length > 1 || !last ? iconButton("branch", "Go on from here in a new chat", () => branch(chat, index)) : null,
    facts.length ? el("dl", {}, ...facts.flatMap(([name, text, more]) => [el("dt", {}, name), el("dd", { title: more ?? "" }, text)])) : null,
  ].filter(Boolean));
}

/** Go to another answer to the last question. The others stay beside it. */
function showVersion(chat, step) {
  const { before = [], after = [], ...own } = chat.turns.at(-1);
  const to = step < 0 ? before.at(-1) : after[0];
  if (!to || jobs.has(chat)) return;
  chat.turns[chat.turns.length - 1] = step < 0
    ? { ...to, before: before.slice(0, -1), after: [own, ...after] }
    : { ...to, before: [...before, own], after: after.slice(1) };
  saveChat(chat);
  if (isOpen(chat)) showTurns();
  if (!$("board").hidden) showBoard();
  document.querySelector(`.turn:last-child .pager button:${step < 0 ? "first" : "last"}-child`)?.focus();
}
