"use strict";

/* Many agents at once: every line of a list becomes a chat with an agent of its own. The
   board shows what each of them is doing. */

/** The ring that tells how work stands. It is the O of the wordmark. */
const RINGS = {
  waiting: "Waits for its turn", working: "At work", asking: "Needs your permission",
  news: "Done", failed: "Failed", idle: "", done: "Done",
};
function ring(state) {
  const space = "http://www.w3.org/2000/svg";
  const node = document.createElementNS(space, "svg");
  node.setAttribute("viewBox", "0 0 20 20");
  node.setAttribute("class", `ring ${state}`);
  node.setAttribute("role", "img");
  node.setAttribute("aria-label", RINGS[state] ?? "");
  for (const name of ["back", "arc"]) {
    const circle = document.createElementNS(space, "circle");
    for (const [key, given] of Object.entries({ class: name, cx: 10, cy: 10, r: 6.5, pathLength: 100 })) circle.setAttribute(key, given);
    node.append(circle);
  }
  return node;
}

const board = { group: null, open: new Set() };

/** The groups of agents with their chats, newest first. */
function groups() {
  const all = new Map();
  for (const chat of chats) {
    if (!chat.group) continue;
    if (!all.has(chat.group.id)) all.set(chat.group.id, { ...chat.group, chats: [] });
    all.get(chat.group.id).chats.push(chat);
  }
  for (const group of all.values()) group.chats.sort((a, b) => a.group.at - b.group.at);
  return [...all.values()];
}

function openBoard(id = null) {
  closeDesk();
  board.group = id;
  board.open.clear();
  $("board").hidden = false;
  $("talk").hidden = true;
  showTitle();
  showFill();
  closeRail();
  showBoard();
  showChats();
  if (!id) $("tasks").focus();
}

/** The lines of the form, each put into the instructions for all. */
function tasksOfForm() {
  const all = $("each").value.trim();
  const lines = $("tasks").value.split("\n").map((line) => line.replace(/^\s*(?:[-*•]|\d+[.)])\s+/, "").trim()).filter(Boolean);
  return lines.map((line) => ({ line, text: !all ? line : all.includes("{}") ? all.replaceAll("{}", line) : `${all}\n\n${line}` }));
}

function fitForm() {
  const count = tasksOfForm().length;
  $("start-agents").disabled = !count || !server.ready;
  $("start-agents").textContent = count < 2 ? "Start the agent" : `Start ${count} agents`;
}

function startAgents() {
  const tasks = tasksOfForm();
  if (!tasks.length) return;
  const all = $("each").value.replaceAll("{}", "…");
  const group = { id: newChat().id, name: titleFrom(all, 60) || titleFrom(tasks.map(({ line }) => line).join(", "), 60) };
  const skill = $("board-skill").value;
  const made = tasks.map(({ line, text }, at) => {
    const question = { text, images: [], files: [], web: value("web") };
    if (skill) question.skill = skill;
    return { ...newChat(), title: titleFrom(line), group: { ...group, at }, turns: [{ question, messages: [], done: false }] };
  });
  chats = [...made, ...chats];
  $("tasks").value = $("each").value = "";
  fitForm();
  for (const chat of made) {
    saveChat(chat);
    ask(chat, 0);
  }
  openBoard(group.id);
}

const answerIn = (chat) => {
  const turn = chat.turns.at(-1);
  return turn ? readTurn(turn).answer ?? "" : "";
};
/** The last line says the result, in most answers. */
const lastLine = (text) => text.replace(/[*_`#>|]/g, "").trim().split("\n").filter(Boolean).at(-1) ?? "";

function showBoard() {
  const group = groups().find((each) => each.id === board.group);
  $("new-agents").hidden = Boolean(group);
  $("group").hidden = !group;
  $("board-title").textContent = group ? group.name : "Agents";
  fitForm();
  if (!group) return;
  $("agents").replaceChildren(...group.chats.map((chat) => {
    const name = button("", () => {
      if (!board.open.delete(chat)) board.open.add(chat);
      showAgent(row, chat);
    }, "head");
    name.append(ring("idle"), el("span", { className: "task", dir: "auto" }, chat.title), el("span", { className: "doing", dir: "auto" }), el("span", { className: "time" }));
    const row = el("li", {}, name);
    row.chat = chat;
    return row;
  }));
  refreshBoard();
  for (const row of $("agents").children) showAgent(row, row.chat);
}

/** The whole work of an agent below its line. */
function showAgent(row, chat) {
  const open = board.open.has(chat);
  row.firstChild.setAttribute("aria-expanded", String(open));
  row.classList.toggle("open", open);
  row.querySelector(".inside")?.remove();
  if (!open) return;
  if (chat.news) {
    chat.news = false;
    saveChat(chat);
    showChats();
  }
  row.append(el("div", { className: "inside" }, turnNode(chat, chat.turns.length - 1),
    button("Open as a chat", () => openChat(chat), "plain")));
}

function refreshBoard() {
  if (board.group === null) return;
  const members = groups().find((each) => each.id === board.group)?.chats ?? [];
  let [ended, failed, written, first, last] = [0, 0, 0, Infinity, 0];
  for (const row of $("agents").children) {
    const { chat } = row;
    const turn = chat.turns.at(-1);
    const job = jobs.get(chat);
    const state = job ? stateOf(chat) : turn.problem ? "failed" : turn.stopped ? "idle" : "done";
    const [mark, , doing, time] = row.firstChild.children;
    if (row.state !== state) {
      row.state = state;
      mark.replaceWith(ring(state));
      row.classList.toggle("asks", state === "asking");
    }
    const words = job ? `${doingOf(chat)}…` : turn.problem ?? turn.stopped ?? lastLine(answerIn(chat));
    if (doing.textContent !== words) doing.textContent = words;
    const took = job ? (job.begun ? performance.now() - job.begun : 0) : turn.took;
    time.textContent = took ? seconds(took) : "";
    if (!job) ended++;
    if (turn.problem) failed++;
    written += turn.tokens ?? 0;
    if (turn.startedAt) first = Math.min(first, turn.startedAt);
    last = Math.max(last, job ? Date.now() : turn.endedAt ?? 0);
  }
  const all = members.length;
  const done = ended === all;
  const speed = last > first ? written / ((last - first) / 1000) : 0;
  $("progress").style.setProperty("--done", `${(100 * ended) / Math.max(1, all)}%`);
  $("progress-text").textContent = [
    done ? `All ${all} are done` : `${ended} of ${all} are done`,
    failed ? `${failed} failed` : "",
    speed >= 1 ? `${Math.round(speed).toLocaleString()} tokens/s together` : "",
    done && last > first ? `in ${seconds(last - first)}` : "",
  ].filter(Boolean).join(", ");
  $("stop-agents").hidden = done;
  $("combine").hidden = !done || all < 2;
  $("again-agents").hidden = !done || !members.some((chat) => chat.turns.at(-1).problem || chat.turns.at(-1).stopped);
}

/** A new chat that gets all results. */
function combine() {
  const group = groups().find((each) => each.id === board.group);
  if (!group) return;
  // About three letters are a token; half of the memory stays free for the work.
  const room = Math.max(400, Math.floor((server.capacity * 3 * 0.5) / group.chats.length));
  const results = group.chats.map((chat, i) => {
    const answer = answerIn(chat);
    const cut = answer.length > room ? `${answer.slice(0, room)}\n[cut off here]` : answer || "[no result]";
    return `## Agent ${i + 1}: ${chat.turns.at(-1).question.text}\n\n${cut}`;
  });
  openChat(null);
  $("prompt").value = `Combine the results of “${group.name}” into one answer. Say where they contradict each other.`;
  composer.note = { label: `Results of ${group.chats.length} agents`, text: `[Results of ${group.chats.length} agents]\n\n${results.join("\n\n")}` };
  showAttached();
  fitPrompt();
}

$("tasks").addEventListener("input", fitForm);
$("start-agents").addEventListener("click", startAgents);
$("tasks").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) startAgents();
});
$("stop-agents").addEventListener("click", () => {
  for (const row of $("agents").children) stop(row.chat);
});
$("again-agents").addEventListener("click", () => {
  for (const { chat } of [...$("agents").children]) {
    const turn = chat.turns.at(-1);
    if (turn.problem || turn.stopped) ask(chat, chat.turns.length - 1);
  }
  showBoard();
});
$("combine").addEventListener("click", combine);
$("more-agents").addEventListener("click", () => openBoard());
setInterval(() => {
  if (!$("board").hidden && jobs.size) refreshBoard();
}, 1000);
