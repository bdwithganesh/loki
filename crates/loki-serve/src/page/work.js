"use strict";

/* Work that goes on. Every chat can have an answer in the making, whether it is on the
   screen or not, and the events of all come over one connection: a browser opens only a
   few to the same server. */

/* ---------- Server ---------- */

const server = {
  ready: false, vision: false, capacity: 0, files: false, workspace: null, skills: [], tools: [], name: "",
};

function request(path, options = {}) {
  const headers = { ...options.headers };
  if (settings.key) headers.Authorization = `Bearer ${settings.key}`;
  return fetch(path, { ...options, headers });
}

const send = (method, path, body) => request(path, {
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

async function errorText(response) {
  try {
    const body = await response.json();
    return body.error?.message ?? `The server answered with status ${response.status}.`;
  } catch {
    return `The server answered with status ${response.status}.`;
  }
}

/** The answer of the server, or its error as one. */
async function answerOf(response) {
  if (response.status === 401) openSettings("server");
  if (!response.ok) throw new Error(await errorText(response));
  return response.json();
}

/** Yield the JSON objects of an event stream. */
async function* events(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value: part, done } = await reader.read();
    if (done) return;
    const lines = (rest + part).split("\n");
    rest = lines.pop();
    for (const line of lines) if (line.startsWith("data:")) yield JSON.parse(line.slice(5));
  }
}

/* ---------- The connection for all events ---------- */

const hub = { listener: "", opening: null, runs: new Map() };

const lost = () => new Error("The connection to the server was lost.");

function openHub() {
  if (hub.listener) return hub.listener;
  hub.opening ??= (async () => {
    const response = await request("v1/agent/events", { cache: "no-store" });
    if (!response.ok) await answerOf(response);
    const feed = events(response.body);
    hub.listener = (await feed.next()).value.listener;
    followHub(feed);
    return hub.listener;
  })().finally(() => (hub.opening = null));
  return hub.opening;
}

async function followHub(feed) {
  try {
    for await (const event of feed) hub.runs.get(event.run)?.take(event);
  } catch {
    /* Every run learns of it below. */
  }
  hub.listener = "";
  const cut = [...hub.runs.values()];
  hub.runs.clear();
  for (const run of cut) run.fail(lost());
}

let runNumber = 0;

/** One run on the server. `take` gets its events; answers with the last one. */
async function runAgent(job, body, take) {
  const run = String(++runNumber);
  for (let again = false; ; again = true) {
    const listener = await openHub();
    let post;
    const end = new Promise((done, failed) => {
      hub.runs.set(run, {
        take: (event) => (["done", "ask", "error", "stopped"].includes(event.type) ? done(event) : take(event)),
        fail: failed,
      });
    });
    end.catch(() => {});
    try {
      if (job.stopped) return { type: "stopped" };
      job.run = run;
      post = await send("POST", "v1/agent", { ...body, listener, run });
      if (post.status !== 202) {
        const known = await post.json().catch(() => null);
        // The server was started again, and does not know this page yet.
        if (known?.error?.code === "invalid_listener" && !again) {
          hub.listener = "";
          continue;
        }
        if (post.status === 401) openSettings("server");
        throw new Error(known?.error?.message ?? `The server answered with status ${post.status}.`);
      }
      if (job.stopped) stopRun(job);
      return await end;
    } finally {
      job.run = "";
      hub.runs.delete(run);
    }
  }
}

function stopRun(job) {
  if (job.run) send("POST", "v1/agent/stop", { listener: hub.listener, run: job.run }).catch(() => {});
}

/* ---------- Jobs: the answers in the making ---------- */

/** By chat: its turn, the text so far and what it waits for. */
const jobs = new Map();
const queue = [];

const busy = () => [...jobs.values()].filter((job) => job.begun).length;

function letIn() {
  while (queue.length && busy() < value("parallel")) {
    const next = queue.shift();
    next.job.begun = performance.now();
    next.go();
  }
}

/** Wait until there is room for one more agent. */
const turnOf = (job) => new Promise((go) => {
  queue.push({ job, go });
  letIn();
});

function stop(chat) {
  const job = jobs.get(chat);
  if (!job || job.stopped) return;
  job.stopped = true;
  const waiting = queue.findIndex((next) => next.job === job);
  if (waiting >= 0) queue.splice(waiting, 1)[0].go();
  stopRun(job);
  job.asking?.answer("no");
}

/** What a chat is doing, for its ring: idle, waiting, working, asking, news or failed. */
function stateOf(chat) {
  const job = jobs.get(chat);
  if (job) return job.asking ? "asking" : job.begun ? "working" : "waiting";
  if (chat.turns.at(-1)?.problem) return "failed";
  return chat.news ? "news" : "idle";
}

function questionMessage(turn) {
  const { text, images = [], files = [], note } = turn.question;
  const words = [text, note].filter(Boolean).join("\n\n");
  const message = { role: "user", content: words };
  if (images.length && server.vision) {
    message.content = [...images.map(({ url }) => ({ type: "image_url", image_url: { url } })), { type: "text", text: words }];
  }
  if (files.length) message.files = files;
  const skill = turn.question.skill || turn.skill;
  if (skill && skill !== "none") message.skill = skill;
  // As it was when the chat began, so that the model does not have to read everything again.
  for (const known of ["project", "memory", "today"]) if (turn[known]) message[known] = turn[known];
  return message;
}

function conversation(chat, upTo) {
  const system = value("system").trim();
  const messages = system ? [{ role: "system", content: system }] : [];
  for (const turn of chat.turns.slice(0, upTo + 1)) messages.push(questionMessage(turn), ...turn.messages);
  return messages;
}

/** Get an answer to the question at `index`; what came after it is replaced. */
async function ask(chat, index) {
  if (jobs.has(chat)) return;
  // Another answer to the last question does not take the place of the first one.
  const { before = [], after = [], ...old } = chat.turns[index];
  const others = index === chat.turns.length - 1 && old.messages.length ? [...before, old, ...after] : before;
  const turn = { question: old.question, messages: [], done: false, ...(others.length ? { before: others } : {}) };
  chat.turns.splice(index, Infinity, turn);
  chat.news = false;
  const job = { chat, turn, thought: "", text: "", asking: null, helpers: new Map(), begun: 0, stopped: false, run: "" };
  jobs.set(chat, job);
  noteWork(chat);
  if (isOpen(chat)) showTurns(true);
  await turnOf(job);
  turn.startedAt = Date.now();
  try {
    if (!job.stopped) await work(job, index);
  } catch (error) {
    if (!job.stopped) turn.problem = error instanceof TypeError ? lost().message : error.message;
  }
  if (job.stopped) turn.stopped = job.begun ? "stopped by you" : "stopped before it began";
  // What was written until then stays.
  if (job.text.trim() && turn.messages.at(-1)?.content !== job.text) {
    turn.messages.push({ role: "assistant", content: job.text });
  }
  turn.took = job.begun ? performance.now() - job.begun : 0;
  turn.endedAt = Date.now();
  turn.done = true;
  jobs.delete(chat);
  letIn();
  if (!isOpen(chat) || document.hidden) {
    chat.news = !turn.stopped;
    if (!turn.stopped) tellOf(chat, turn);
  }
  saveChat(chat);
  redraw(turn);
  noteWork(chat);
  if (isOpen(chat)) showTitle();
}

/** Let the server work, and do what it hands back, until there is an answer. */
async function work(job, index) {
  const { chat, turn } = job;
  const decided = { approved: [], denied: [] };
  while (!job.stopped) {
    const end = await runAgent(job, bodyFor(chat, turn, index, decided), (event) => takeEvent(job, event));
    if (end.type === "done") {
      turn.doubts = end.doubts;
      turn.confirmed = end.confirmed;
      job.text = "";
      return;
    }
    if (end.type === "stopped") {
      if (!job.stopped) throw new Error("The server has ended this answer, as another model was chosen.");
      return;
    }
    if (end.type !== "ask") throw new Error(end.message ?? "The server has ended the answer.");
    if (end.why === "client") {
      const messages = await runHere(chat, end.call);
      if (job.stopped) return;
      turn.messages.push(...messages);
    } else {
      const answer = await new Promise((done) => {
        job.asking = { call: end.call, answer: done };
        redraw(turn);
        noteWork(chat);
        if (document.hidden || !isOpen(chat)) tell(chat, "Needs your permission", chat.title);
      });
      job.asking = null;
      noteWork(chat);
      if (job.stopped) return;
      if (answer === "always") chat[end.call.name === "run_command" ? "trustCommands" : "trustChanges"] = true;
      (answer === "no" ? decided.denied : decided.approved).push(end.call.id);
    }
    redraw(turn);
  }
}

function bodyFor(chat, turn, index, decided) {
  const without = [
    ...Object.entries(TOOLS).flatMap(([key, names]) => (value(key) ? [] : names)),
    ...(settings.skillsOff ?? []),
  ];
  const body = {
    messages: conversation(chat, index),
    web: turn.question.web ?? value("web"),
    page: true,
    skills: turn.question.skill !== "none",
    plain: value("plain"),
    check: value("check"),
    opinions: value("check") && value("opinions"),
    memory: value("memory"),
    helpers: value("helpers"),
    without,
    trust_changes: chat.trustChanges === true || value("trustChanges"),
    trust_commands: chat.trustCommands === true || value("trustCommands"),
    today: new Date().toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long", year: "numeric" }),
    ...decided,
  };
  if (server.files) body.chat = chat.id;
  const names = {
    effort: "reasoning_effort", temperature: "temperature", topP: "top_p", topK: "top_k", minP: "min_p",
    maxTokens: "max_tokens", seed: "seed", steps: "steps",
  };
  for (const [key, name] of Object.entries(names)) if (settings[key] !== undefined && settings[key] !== "") body[name] = settings[key];
  return body;
}

let readBefore = "";

/** Let the server read what a new chat begins with, once for each choice of tools. */
function readAhead() {
  if (!server.ready || jobs.size) return;
  const chat = newChat();
  const body = { ...bodyFor(chat, { question: {} }, -1, {}), ahead: true };
  const what = JSON.stringify({ ...body, chat: "", today: "", model: server.name });
  if (what === readBefore) return;
  readBefore = what;
  const again = () => (readBefore = "");
  // It has other things to do: perhaps before the next chat.
  send("POST", "v1/agent", body).then((response) => response.status === 202 || again(), again);
}

function takeEvent(job, event) {
  const { chat, turn } = job;
  switch (event.type) {
    case "thought":
      job.since ||= performance.now();
      job.thought += event.text;
      job.checking = false;
      break;
    case "text":
      job.text += event.text;
      job.checking = false;
      break;
    case "message": {
      const { message } = event;
      if (message.reasoning_content && job.since) message.thought_ms = performance.now() - job.since;
      turn.messages.push(message);
      Object.assign(job, { thought: "", text: "", since: 0, calling: null });
      saveChat(chat);
      break;
    }
    case "skill":
      turn.skill = event.name;
      break;
    case "project":
    case "memory":
    case "today":
      turn[event.type] = event.text;
      break;
    case "call":
      job.calling = event.call;
      break;
    case "checking":
      job.checking = true;
      break;
    case "helper": {
      const helpers = job.helpers.get(event.id) ?? [];
      helpers[event.at] = event;
      job.helpers.set(event.id, helpers);
      break;
    }
    case "usage":
      turn.tokens = (turn.tokens ?? 0) + event.completion_tokens;
      turn.busy = (turn.busy ?? 0) + event.milliseconds;
      if (turn.busy > 0) turn.speed = (1000 * turn.tokens) / turn.busy;
      chat.used = event.prompt_tokens + event.completion_tokens;
      if (isOpen(chat)) showFill();
      break;
  }
  redraw(turn);
}

/* ---------- What is on the screen follows the work ---------- */

/** Functions that refresh the nodes of a turn. */
const views = new WeakMap();
const dirty = new Set();
let frame = 0;

function watch(turn, node, refresh) {
  if (!views.has(turn)) views.set(turn, new Set());
  views.get(turn).add({ node, refresh });
}

function redraw(turn) {
  dirty.add(turn);
  frame ||= requestAnimationFrame(() => {
    frame = 0;
    const turns = [...dirty];
    dirty.clear();
    for (const each of turns) {
      const shown = views.get(each);
      for (const view of shown ?? []) {
        if (view.node.isConnected) view.refresh();
        else shown.delete(view);
      }
    }
    if (current && turns.includes(current.turns.at(-1))) follow();
    if (!$("board").hidden) refreshBoard();
  });
}

/** A chat has begun, ended or waits: its ring, the title and the button for sending. */
function noteWork(chat) {
  showChats();
  if (isOpen(chat)) showSend();
  const news = chats.filter((each) => each.news || stateOf(each) === "asking").length;
  document.title = `${news ? `(${news}) ` : ""}${server.name ? `${server.name} on Loki` : "Loki"}`;
  if (!$("board").hidden) refreshBoard();
}

function tellOf(chat, turn) {
  if (chat.group && chats.some((each) => each.group?.id === chat.group.id && jobs.has(each))) return;
  if (chat.group) tell(chat, `The agents of “${chat.group.name}” are done`, "", false);
  else tell(chat, turn.problem ? "An answer has failed" : "An answer is ready", chat.title);
}

/** Say something about a chat that the user does not see now. */
function tell(chat, title, body, here = true) {
  if (value("notify") && window.Notification?.permission === "granted" && document.hidden) {
    const notice = new Notification(title, { body, tag: chat.id });
    notice.onclick = () => {
      focus();
      openChat(chat);
    };
  } else if (!document.hidden && here) {
    offerNote(`${title}: ${body}`, "Open", () => openChat(chat));
  }
}

function seconds(ms) {
  if (ms < 9950) return `${(ms / 1000).toFixed(1)} s`;
  const whole = Math.round(ms / 1000);
  if (whole < 60) return `${whole} s`;
  const rest = whole % 60;
  return whole < 600 && rest ? `${Math.floor(whole / 60)} min ${rest} s` : `${Math.round(whole / 60)} min`;
}

/** What an agent is doing now, in a few words. */
function doingOf(chat) {
  const job = jobs.get(chat);
  if (!job) return "";
  if (job.asking) return "Needs your permission";
  if (!job.begun) return "Waits for its turn";
  if (job.text) return "Writing the answer";
  const helpers = [...job.helpers.values()].at(-1)?.filter(Boolean) ?? [];
  const at = helpers.filter((helper) => helper.state === "working").length;
  if (at) return `${at} helpers at work`;
  if (job.checking) return "Solving it again in another way";
  if (job.calling) return deedOf(job.calling.name, job.calling.arguments)[0];
  return job.thought ? "Thinking" : "Reading the question";
}
