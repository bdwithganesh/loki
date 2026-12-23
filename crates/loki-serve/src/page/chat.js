"use strict";

const $ = (id) => document.getElementById(id);
const LONGEST_IMAGE_SIDE = 2048;
const MAX_IMAGES = 8;

/** Build an element: el("p", {className: "quiet"}, "text", childNode). */
function el(tag, props, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

function button(label, onclick, className = "") {
  return el("button", { type: "button", className, onclick }, label);
}

/* ---------- What this browser remembers ---------- */

function load(name, fallback) {
  try {
    return JSON.parse(localStorage.getItem(name)) ?? fallback;
  } catch {
    return fallback;
  }
}

const settings = load("loki.settings", {});
let chats = load("loki.chats", []);
let current = null;

/** Images stay in memory: a few photos would fill the browser's storage. */
function saveChats() {
  chats = chats.filter((chat) => chat.messages.length || chat === current);
  const kept = chats.filter((chat) => chat.messages.length);
  const slim = (key, value) => (key === "images" ? undefined : value);
  for (let count = kept.length; count >= 0; count = Math.floor(count / 2)) {
    try {
      localStorage.setItem("loki.chats", JSON.stringify(kept.slice(0, count), slim));
      return;
    } catch {
      if (count === 0) return;
    }
  }
}

function saveSettings() {
  try {
    localStorage.setItem("loki.settings", JSON.stringify(settings));
  } catch {
    /* Private windows may refuse storage; the settings still apply. */
  }
}

/* ---------- Markdown, built as nodes: text from the model never becomes HTML ---------- */

const FENCE = /^(\s*)(`{3,}|~{3,})\s*([^\s`]*)/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(\s+|$)/;
const HEADING = /^#{1,6}\s+/;
const RULE = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/;
const DIVIDER = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

const isTableStart = (lines, i) =>
  lines[i].includes("|") && i + 1 < lines.length && lines[i + 1].includes("-") && DIVIDER.test(lines[i + 1]);

/** Cut text into blocks. Only the last one can still change while text arrives. */
function splitBlocks(text) {
  const lines = text.split("\n");
  const blocks = [];
  let i = 0;
  const take = (end) => {
    blocks.push(lines.slice(i, end).join("\n"));
    i = end;
  };
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }
    let end = i + 1;
    const fence = line.match(FENCE);
    if (fence) {
      const close = new RegExp(`^\\s*${fence[2][0]}{${fence[2].length},}\\s*$`);
      while (end < lines.length && !close.test(lines[end])) end++;
      take(Math.min(end + 1, lines.length));
    } else if (HEADING.test(line) || RULE.test(line)) {
      take(end);
    } else if (/^\s*>/.test(line)) {
      while (end < lines.length && lines[end].trim()) end++;
      take(end);
    } else if (ITEM.test(line)) {
      const ordered = /\d/.test(line.match(ITEM)[2]);
      while (end < lines.length) {
        const item = lines[end].match(ITEM);
        const more = item && /\d/.test(item[2]) === ordered;
        const afterGap = !lines[end - 1].trim();
        if (!lines[end].trim() || /^\s{2,}/.test(lines[end]) || more || (!afterGap && !item && !HEADING.test(lines[end]))) end++;
        else break;
      }
      while (!lines[end - 1].trim()) end--;
      take(end);
    } else if (isTableStart(lines, i)) {
      while (end < lines.length && lines[end].trim()) end++;
      take(end);
    } else {
      while (
        end < lines.length && lines[end].trim() && !FENCE.test(lines[end]) && !HEADING.test(lines[end]) &&
        !/^\s*>/.test(lines[end]) && !ITEM.test(lines[end]) && !RULE.test(lines[end]) && !isTableStart(lines, end)
      ) end++;
      take(end);
    }
  }
  return blocks;
}

function renderBlock(source) {
  const lines = source.split("\n");
  const fence = lines[0].match(FENCE);
  if (fence) return codeBlock(lines, fence);
  if (HEADING.test(lines[0])) {
    const level = Math.min(lines[0].match(/^#+/)[0].length + 1, 4);
    return el(`h${level}`, {}, ...inline(lines[0].replace(HEADING, "").replace(/\s+#+\s*$/, "")));
  }
  if (RULE.test(lines[0])) return el("hr");
  if (/^\s*>/.test(lines[0])) {
    const inner = lines.map((line) => line.replace(/^\s*>\s?/, "")).join("\n");
    return el("blockquote", {}, ...splitBlocks(inner).map(renderBlock));
  }
  if (ITEM.test(lines[0])) return list(lines);
  if (isTableStart(lines, 0)) return table(lines);
  return el("p", { dir: "auto" }, ...inline(source));
}

function codeBlock(lines, fence) {
  const closed = lines.length > 1 && /^\s*(`{3,}|~{3,})\s*$/.test(lines[lines.length - 1]);
  const indent = new RegExp(`^\\s{0,${fence[1].length}}`);
  const code = lines.slice(1, closed ? -1 : undefined).map((line) => line.replace(indent, "")).join("\n");
  return el("div", { className: "block" },
    el("div", {}, el("span", {}, fence[3] || "Text"), copyButton(() => code)),
    el("pre", { tabIndex: 0 }, el("code", {}, code)));
}

function list(lines) {
  const first = lines[0].match(ITEM);
  const node = el(/\d/.test(first[2]) ? "ol" : "ul");
  if (node.tagName === "OL") node.start = parseInt(first[2], 10);
  let item = null;
  const items = [];
  for (const line of lines) {
    const mark = line.match(ITEM);
    if (mark && (item === null || mark[1].length < item.offset)) {
      item = { offset: mark[1].length + mark[2].length + 1, lines: [line.slice(mark[0].length)] };
      items.push(item);
    } else {
      item.lines.push(line.replace(new RegExp(`^\\s{0,${item.offset}}`), ""));
    }
  }
  for (const { lines: body } of items) {
    node.append(el("li", { dir: "auto" }, ...splitBlocks(body.join("\n")).map(renderBlock)));
  }
  return node;
}

function table(lines) {
  const cells = (line) =>
    line.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((cell) => cell.trim().replaceAll("\\|", "|"));
  const row = (tag, line) => el("tr", {}, ...cells(line).map((cell) => el(tag, { dir: "auto" }, ...inline(cell))));
  return el("div", { className: "table" },
    el("table", {},
      el("thead", {}, row("th", lines[0])),
      el("tbody", {}, ...lines.slice(2).map((line) => row("td", line)))));
}

const INLINE = new RegExp([
  /\\([\\`*_{}[\]()#+\-.!|~>])/, // 1 escaped character
  /(`+)([^]*?[^`])\2(?!`)/, // 2, 3 code
  /\*\*(?=\S)([^]*?\S)\*\*/, // 4 bold
  /(?<![\w])__(?=\S)([^]*?\S)__(?![\w])/, // 5 bold
  /(?<![\w*])\*(?=[^\s*])([^*]*?[^\s*])\*(?![\w*])/, // 6 italic
  /(?<![\w])_(?=[^\s_])([^_]*?[^\s_])_(?![\w])/, // 7 italic
  /~~(?=\S)([^]*?\S)~~/, // 8 struck out
  /!?\[([^\]]*)\]\(\s*<?((?:[^\s()<>]|\([^\s()]*\))+)>?(?:\s+"[^"]*")?\s*\)/, // 9, 10 link or image
  /(https?:\/\/[^\s<>"'`)\]]*[^\s<>"'`)\].,;:!?])/, // 11 bare address
].map((part) => part.source).join("|"), "g");

function inline(text) {
  const out = [];
  let last = 0;
  for (const match of text.matchAll(INLINE)) {
    out.push(...plain(text.slice(last, match.index)));
    last = match.index + match[0].length;
    const [whole, escaped, , code, bold, bold2, italic, italic2, struck, label, target, address] = match;
    if (escaped !== undefined) out.push(escaped);
    else if (code !== undefined) out.push(el("code", {}, code.replace(/^ (.*) $/, "$1")));
    else if (bold ?? bold2) out.push(el("strong", {}, ...inline(bold ?? bold2)));
    else if (italic ?? italic2) out.push(el("em", {}, ...inline(italic ?? italic2)));
    else if (struck !== undefined) out.push(el("s", {}, ...inline(struck)));
    else out.push(link(address ?? target, address ?? (label || target), whole));
  }
  out.push(...plain(text.slice(last)));
  return out;
}

/** Text in which two spaces or a backslash before a line end break the line. */
function plain(text) {
  return text.split(/(?: {2,}|\\)\n/).flatMap((part, i) => (i ? [el("br"), part] : [part]));
}

/** Only web and mail addresses become links; an image is never fetched, only linked. */
function link(target, label, whole) {
  if (!/^(https?:|mailto:)/i.test(target)) return whole;
  return el("a", { href: target, target: "_blank", rel: "noopener noreferrer" }, label);
}

/** Show `text` in `node`, reusing the blocks that are already there. */
function showMarkdown(node, text) {
  const blocks = splitBlocks(text);
  const shown = node.blocks ?? [];
  let same = 0;
  while (same < shown.length && same < blocks.length && shown[same] === blocks[same]) same++;
  while (node.childNodes.length > same) node.lastChild.remove();
  node.append(...blocks.slice(same).map(renderBlock));
  node.blocks = blocks;
}

/* ---------- Server ---------- */

const server = { ready: false, vision: false, capacity: 0 };

function request(path, options = {}) {
  const headers = { ...options.headers };
  if (settings.key) headers.Authorization = `Bearer ${settings.key}`;
  return fetch(path, { ...options, headers });
}

async function errorText(response) {
  try {
    const body = await response.json();
    return body.error?.message ?? `The server answered with status ${response.status}.`;
  } catch {
    return `The server answered with status ${response.status}.`;
  }
}

function setState(text, loading) {
  if ($("state").textContent !== text) $("state").textContent = text;
  document.body.classList.toggle("loading", loading);
}

/** Follow the server until the model can answer, and notice when it goes away. */
async function watchServer() {
  let wait = 5000;
  try {
    const response = await fetch("health", { cache: "no-store" });
    const body = await response.json();
    if (response.ok) {
      if (!server.ready) await meetModel();
    } else {
      server.ready = false;
      const failed = body.error?.code !== "model_loading";
      setState(failed ? body.error?.message ?? `The server has a problem: ${body.reason}` : "Loading the model…", !failed);
      wait = 1000;
    }
  } catch {
    server.ready = false;
    setState("The server is not running. Start it with loki serve.", false);
    wait = 2000;
  }
  showSend();
  setTimeout(watchServer, wait);
}

async function meetModel() {
  const response = await request("props");
  if (response.status === 401) {
    setState("This server needs its API key.", false);
    if (!$("settings").open) openSettings(true);
    return;
  }
  if (!response.ok) {
    setState(await errorText(response), false);
    return;
  }
  const props = await response.json();
  server.ready = true;
  server.vision = props.modalities?.vision === true;
  server.capacity = props.context_capacity ?? 0;
  const name = props.model_alias || "The model";
  document.title = `${name} on Loki`;
  $("model").textContent = name;
  setState(`${name} is ready`, false);
  const facts = [`It remembers ${server.capacity.toLocaleString()} tokens of a chat`];
  if (server.vision) facts.push("understands images");
  $("facts").textContent = `${facts.join(" and ")}.`;
  $("endpoint").textContent = new URL("v1", location.href).href;
  $("connect").hidden = false;
  $("attach").hidden = !server.vision;
  showFill();
}

/* ---------- Chats ---------- */

function showChats() {
  $("chats").replaceChildren(...chats.filter((chat) => chat.messages.length).map((chat) => {
    const open = button(chat.title, () => openChat(chat), "open");
    if (chat === current) open.setAttribute("aria-current", "true");
    const remove = button("Delete", () => removeChat(chat), "remove");
    remove.setAttribute("aria-label", `Delete ${chat.title}`);
    return el("li", { className: chat === current ? "current" : "" }, open, remove);
  }));
}

function openChat(chat) {
  stop();
  current = chat ?? { title: "", messages: [], used: 0 };
  cancelEdit();
  document.body.classList.remove("rail-open");
  $("open-rail").setAttribute("aria-expanded", "false");
  showChats();
  showTurns();
  showFill();
  $("scroll").scrollTop = $("scroll").scrollHeight;
  $("prompt").focus();
}

function removeChat(chat) {
  const place = chats.indexOf(chat);
  const wasOpen = chat === current;
  chats.splice(place, 1);
  if (wasOpen) openChat(null);
  showChats();
  saveChats();
  offerUndo("Chat deleted.", () => {
    chats.splice(place, 0, chat);
    if (wasOpen) openChat(chat);
    showChats();
    saveChats();
  });
}

let toastTimer = 0;
function offerUndo(text, undo) {
  const toast = $("toast");
  toast.firstElementChild.textContent = text;
  toast.lastElementChild.onclick = () => {
    toast.hidden = true;
    undo();
  };
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toast.hidden = true), 7000);
}

/** The O of the wordmark: the part of the model's context this chat takes up. */
function showFill() {
  const used = current?.used ?? 0;
  const share = server.capacity ? Math.min(100, (100 * used) / server.capacity) : 0;
  document.documentElement.style.setProperty("--used", share.toFixed(2));
  $("fill").textContent = used && server.capacity
    ? `${used.toLocaleString()} of ${server.capacity.toLocaleString()} tokens used`
    : "";
}

/* ---------- Turns ---------- */

function showTurns() {
  $("welcome").hidden = current.messages.length > 0;
  $("turns").replaceChildren();
  current.messages.forEach((message, i) => {
    if (message.role === "user") $("turns").append(turn(i).node);
  });
}

/** The node for the question at `index` with its answer, and a way to refresh the answer. */
function turn(index) {
  const question = current.messages[index];
  const long = question.content.length > 280;
  const node = el("article", { className: "turn" },
    el(long ? "div" : "h2", { className: long ? "question long" : "question", dir: "auto" }, question.content));
  if (question.images?.length) {
    node.append(el("div", { className: "images" },
      ...question.images.map((src, n) => el("img", { src, alt: `Image ${n + 1} of the message` }))));
  } else if (question.imageCount) {
    node.append(el("p", { className: "quiet" }, "The images of this message were not kept."));
  }
  const thoughts = el("div", { dir: "auto" });
  const summary = el("summary", {}, "Thinking…");
  const thinking = el("details", { className: "thinking", hidden: true, open: true }, summary, thoughts);
  const answer = el("div", { className: "answer" });
  const problem = el("p", { className: "problem", hidden: true });
  problem.setAttribute("role", "alert");
  const side = el("div", { className: "side" });
  node.append(thinking, answer, problem, side);

  let folded = false;
  const refresh = () => {
    const reply = current.messages[index + 1];
    if (!reply) return;
    if (reply.reasoning) {
      thinking.hidden = false;
      if (thoughts.textContent.length !== reply.reasoning.length) thoughts.textContent = reply.reasoning;
      if (!folded && (reply.content || reply.done)) {
        folded = true;
        thinking.open = false;
        summary.textContent = reply.thoughtFor ? `Thought for ${seconds(reply.thoughtFor)}` : "Thoughts";
      }
    }
    showMarkdown(answer, reply.content);
    problem.hidden = !reply.problem;
    problem.textContent = reply.problem ?? "";
    showSide(side, index, reply);
  };
  refresh();
  return { node, refresh };
}

const seconds = (ms) => (ms < 9950 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms / 1000)} s`);

function showSide(side, index, reply) {
  const facts = el("dl");
  const fact = (name, value, className = "") =>
    facts.append(el("dt", { hidden: true }, name), el("dd", { className }, value));
  if (reply.speed) fact("Speed", `${reply.speed < 20 ? reply.speed.toFixed(1) : Math.round(reply.speed)} tokens/s`, "speed");
  if (reply.tokens) fact("Length", `${reply.tokens.toLocaleString()} tokens`);
  if (reply.firstAfter) fact("Wait", `started after ${seconds(reply.firstAfter)}`);
  if (reply.stopped) fact("End", reply.stopped);
  if (!reply.done) {
    side.replaceChildren(facts);
    return;
  }
  const last = index + 2 >= current.messages.length;
  side.replaceChildren(facts, ...[
    reply.content ? copyButton(() => reply.content, "Copy answer") : null,
    last ? button("Try again", () => ask(index)) : null,
    button("Edit message", () => startEdit(index)),
  ].filter(Boolean));
}

function copyButton(text, label = "Copy") {
  const node = button(label, async () => {
    const copied = await copy(text());
    node.textContent = copied ? "Copied" : "Copying failed";
    setTimeout(() => (node.textContent = label), 1500);
  });
  return node;
}

/** Pages on plain http from another computer have no clipboard API. */
async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = el("textarea", { value: text });
    document.body.append(area);
    area.select();
    const copied = document.execCommand("copy");
    area.remove();
    return copied;
  }
}

/* ---------- Asking ---------- */

let running = null;

function stop() {
  running?.abort();
}

function conversation(upTo) {
  const messages = settings.system?.trim() ? [{ role: "system", content: settings.system.trim() }] : [];
  for (const message of current.messages.slice(0, upTo + 1)) {
    if (message.role === "assistant") {
      messages.push({ role: "assistant", content: message.content });
    } else if (message.images?.length) {
      const images = message.images.map((url) => ({ type: "image_url", image_url: { url } }));
      messages.push({ role: "user", content: [...images, { type: "text", text: message.content }] });
    } else {
      messages.push({ role: "user", content: message.content });
    }
  }
  return messages;
}

/** Yield the JSON objects of an event stream. */
async function* events(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) {
      const data = line.startsWith("data:") ? line.slice(5).trim() : "";
      if (data === "[DONE]") return;
      if (data) yield JSON.parse(data);
    }
  }
}

/** Get an answer to the question at `index`; what came after it is replaced. */
async function ask(index) {
  if (running || !server.ready) return;
  const chat = current;
  const reply = { role: "assistant", content: "", reasoning: "", done: false };
  chat.messages.splice(index + 1, Infinity, reply);
  const control = (running = new AbortController());
  showSend();
  showTurns();
  const shown = turn(index);
  $("turns").lastElementChild.replaceWith(shown.node);
  const follow = follower();
  follow(true);

  const body = { messages: conversation(index), stream: true, stream_options: { include_usage: true } };
  if (settings.effort) body.reasoning_effort = settings.effort;
  if (Number.isFinite(settings.temperature)) body.temperature = settings.temperature;
  body.max_tokens = settings.maxTokens || 4096;

  const began = performance.now();
  let first = 0;
  let pieces = 0;
  let frame = 0;
  const draw = () => {
    frame = 0;
    if (chat !== current) return;
    shown.refresh();
    follow();
  };
  try {
    const response = await request("v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: control.signal,
    });
    if (response.status === 401) openSettings(true);
    if (!response.ok) throw new Error(await errorText(response));
    for await (const event of events(response.body)) {
      if (event.error) throw new Error(event.error.message);
      const choice = event.choices?.[0];
      const { content, reasoning_content: thought } = choice?.delta ?? {};
      if (content || thought) {
        const now = performance.now();
        if (!first) {
          first = now;
          reply.firstAfter = first - began;
        }
        pieces++;
        if (thought) reply.reasoning += thought;
        if (content) {
          if (!reply.content && reply.reasoning) reply.thoughtFor = now - first;
          reply.content += content;
        }
        if (now - first > 500) reply.speed = (1000 * pieces) / (now - first);
      }
      if (choice?.finish_reason === "length") reply.stopped = "stopped at the length limit";
      if (event.usage) {
        const { prompt_tokens: read, completion_tokens: written } = event.usage;
        reply.tokens = written;
        const took = performance.now() - first;
        if (first && written > 1 && took > 0) reply.speed = (1000 * (written - 1)) / took;
        chat.used = read + written;
      }
      frame ||= requestAnimationFrame(draw);
    }
  } catch (error) {
    if (control.signal.aborted) reply.stopped = "stopped by you";
    else reply.problem = error instanceof TypeError ? "The connection to the server was lost." : error.message;
  }
  cancelAnimationFrame(frame);
  reply.done = true;
  running = null;
  if (chats.includes(chat)) saveChats();
  if (chat === current) {
    draw();
    showFill();
  }
  showSend();
}

/** Keep the end in view unless the reader has scrolled away from it. */
function follower() {
  const box = $("scroll");
  let last = 0;
  let on = true;
  return (force) => {
    if (box.scrollTop < last - 4) on = false;
    if (box.scrollHeight - box.scrollTop - box.clientHeight < 40) on = true;
    if (on || force) box.scrollTop = box.scrollHeight;
    last = box.scrollTop;
  };
}

/* ---------- Composer ---------- */

let attached = [];
let editing = null;

function showSend() {
  const send = $("send");
  send.textContent = running ? "Stop" : "Send";
  send.disabled = !running && (!server.ready || !($("prompt").value.trim() || attached.length));
}

function fitPrompt() {
  const prompt = $("prompt");
  prompt.style.height = "auto";
  prompt.style.height = `${prompt.scrollHeight}px`;
  showSend();
}

function showAttached() {
  $("attached").replaceChildren(...attached.map((src, i) => el("li", {},
    el("img", { src, alt: `Image ${i + 1}` }),
    button("Remove", () => {
      attached.splice(i, 1);
      showAttached();
    }))));
  showSend();
}

/** Any image the browser can read becomes a JPEG or PNG of a sensible size. */
async function readImage(file) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, LONGEST_IMAGE_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = el("canvas", {
    width: Math.max(1, Math.round(bitmap.width * scale)),
    height: Math.max(1, Math.round(bitmap.height * scale)),
  });
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return file.type === "image/jpeg" ? canvas.toDataURL("image/jpeg", 0.92) : canvas.toDataURL("image/png");
}

async function attach(files) {
  if (!server.vision) return;
  for (const file of files) {
    if (!file.type.startsWith("image/") || attached.length >= MAX_IMAGES) continue;
    try {
      attached.push(await readImage(file));
    } catch {
      offerNote(`${file.name} is not an image this browser can read.`);
    }
  }
  showAttached();
}

function offerNote(text) {
  offerUndo(text, () => {});
  $("toast").lastElementChild.hidden = true;
  setTimeout(() => ($("toast").lastElementChild.hidden = false), 7000);
}

function startEdit(index) {
  if (running) return;
  editing = index;
  const message = current.messages[index];
  $("prompt").value = message.content;
  attached = [...(message.images ?? [])];
  $("editing").hidden = false;
  showAttached();
  fitPrompt();
  $("prompt").focus();
}

function cancelEdit() {
  if (editing !== null) {
    $("prompt").value = "";
    attached = [];
  }
  editing = null;
  $("editing").hidden = true;
  showAttached();
  fitPrompt();
}

function send() {
  if (running) {
    stop();
    return;
  }
  const content = $("prompt").value.trim();
  if (!server.ready || !(content || attached.length)) return;
  const message = { role: "user", content };
  if (attached.length) Object.assign(message, { images: attached, imageCount: attached.length });
  if (editing !== null) current.messages.splice(editing);
  if (!current.messages.length) current.title = content.replace(/\s+/g, " ").slice(0, 80) || "Image";
  current.messages.push(message);
  chats = [current, ...chats.filter((chat) => chat !== current)];
  editing = null;
  attached = [];
  $("prompt").value = "";
  $("editing").hidden = true;
  showAttached();
  fitPrompt();
  showChats();
  saveChats();
  ask(current.messages.length - 1);
}

/* ---------- Settings ---------- */

function applyTheme() {
  const dark = settings.theme ? settings.theme === "dark" : !matchMedia("(prefers-color-scheme: light)").matches;
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}

function openSettings(keyNeeded = false) {
  $("set-system").value = settings.system ?? "";
  $("set-effort").value = settings.effort ?? "";
  $("set-temperature").value = settings.temperature ?? "";
  $("set-max").value = settings.maxTokens ?? "";
  $("set-theme").value = settings.theme ?? "";
  $("set-key").value = settings.key ?? "";
  $("key-needed").hidden = !keyNeeded;
  if (!$("settings").open) $("settings").showModal();
  if (keyNeeded) $("set-key").focus();
}

function readSettings() {
  const number = (id) => {
    const value = $(id).valueAsNumber;
    return Number.isFinite(value) && $(id).checkValidity() ? value : undefined;
  };
  settings.system = $("set-system").value;
  settings.effort = $("set-effort").value;
  settings.temperature = number("set-temperature");
  settings.maxTokens = number("set-max");
  settings.theme = $("set-theme").value;
  settings.key = $("set-key").value.trim();
  saveSettings();
  applyTheme();
}

/* ---------- Start ---------- */

$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  send();
});
$("prompt").addEventListener("input", fitPrompt);
$("prompt").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!running) send();
  }
});
$("prompt").addEventListener("paste", (event) => {
  if (event.clipboardData.files.length) attach(event.clipboardData.files);
});
$("attach").addEventListener("click", () => $("files").click());
$("files").addEventListener("change", async () => {
  await attach($("files").files);
  $("files").value = "";
});
addEventListener("dragover", (event) => {
  event.preventDefault();
  $("composer").classList.toggle("drop", server.vision);
});
addEventListener("dragleave", () => $("composer").classList.remove("drop"));
addEventListener("drop", (event) => {
  event.preventDefault();
  $("composer").classList.remove("drop");
  attach(event.dataTransfer.files);
});
addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || $("settings").open) return;
  if (document.body.classList.contains("rail-open")) $("open-rail").click();
  else if (running) stop();
  else if (editing !== null) cancelEdit();
});
$("cancel-edit").addEventListener("click", cancelEdit);
$("new-chat").addEventListener("click", () => openChat(null));
$("open-rail").addEventListener("click", () => {
  const open = document.body.classList.toggle("rail-open");
  $("open-rail").setAttribute("aria-expanded", String(open));
});
document.querySelector("main").addEventListener("click", (event) => {
  if (event.target.id !== "open-rail" && document.body.classList.contains("rail-open")) $("open-rail").click();
});
$("open-settings").addEventListener("click", () => openSettings());
$("settings").addEventListener("close", readSettings);
$("copy-endpoint").replaceWith(copyButton(() => $("endpoint").textContent));
matchMedia("(prefers-color-scheme: light)").addEventListener("change", applyTheme);

applyTheme();
openChat(null);
watchServer();
