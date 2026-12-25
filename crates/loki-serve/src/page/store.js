"use strict";

/* What this browser remembers: settings and chats. */

const ACCENTS = { copper: "Copper", steel: "Steel", moss: "Moss", amber: "Amber", rose: "Rose" };

/** Tools that can be switched off, by what they are for. */
const TOOLS = {
  "tool.code": ["run_code"],
  "tool.read": ["list_files", "read_file", "search_files"],
  "tool.write": ["write_file", "edit_file"],
  "tool.command": ["run_command"],
  "tool.page": ["show_page"],
  "tool.image": ["make_image"],
};

const on = (section, key, label, help, more) => ({ section, key, label, help, kind: "switch", standard: true, ...more });
const off = (section, key, label, help, more) => ({ section, key, label, help, kind: "switch", standard: false, ...more });

/** Every setting of the page. The settings, their search and the commands are made from it. */
const OPTIONS = [
  { section: "answers", key: "system", label: "Instructions for the model", kind: "long", standard: "",
    help: "Go with every message.", hint: "For example: answer briefly and in Hindi." },
  { section: "answers", key: "effort", label: "Thinking", kind: "choice", standard: "",
    help: "More thinking takes longer and helps with hard questions.",
    values: { "": "As the model likes", none: "Off", low: "Low", medium: "Medium", high: "High" } },
  { section: "answers", key: "temperature", label: "Temperature", kind: "range", least: 0, most: 2, step: 0.05,
    help: "Low values give the likeliest words, high ones more variety." },
  { section: "answers", key: "topP", label: "Top P", kind: "range", least: 0.05, most: 1, step: 0.05,
    help: "Choose among the likeliest words that together have this probability." },
  { section: "answers", key: "topK", label: "Top K", kind: "number", least: 0, most: 64, hint: "40",
    help: "Choose among this many of the likeliest words." },
  { section: "answers", key: "minP", label: "Min P", kind: "range", least: 0, most: 0.5, step: 0.01,
    help: "Leave out words that are less likely than this part of the likeliest." },
  { section: "answers", key: "maxTokens", label: "Longest answer, in tokens", kind: "number", least: 1, most: 1048576,
    hint: "As needed", help: "The answer is cut off there." },
  { section: "answers", key: "seed", label: "Seed", kind: "number", least: 0, most: 2147483647, hint: "Random",
    help: "With the same number the same question gets the same answer." },

  off("tools", "plain", "Let the model answer alone", "Without tools, skills and checks. Good for comparing."),
  off("tools", "web", "Search the web", "The model may search and read web pages."),
  on("tools", "tool.code", "Calculate with programs", "Sums, dates and tables are computed, not guessed. The programs have no access to your computer."),
  on("tools", "tool.read", "Read files", "Files that you add to a chat, or those of the workspace."),
  on("tools", "tool.write", "Write and change files", ""),
  on("tools", "tool.page", "Show and test pages", "The model sees errors and faults in the layout of its own pages."),
  on("tools", "tool.image", "Draw pictures and videos", "With programs that draw, not with an image model."),
  on("tools", "tool.command", "Run commands", "Only in a workspace, after you agree."),
  off("tools", "trustChanges", "Change files without asking", "In a workspace, for every chat."),
  off("tools", "trustCommands", "Run commands without asking", "In a workspace, for every chat. The model can then do whatever you can do on this computer."),
  { section: "tools", key: "steps", label: "Most steps for one answer", kind: "number", least: 1, most: 200, hint: "30",
    help: "After these uses of tools the model has to answer." },

  on("checks", "check", "Check every answer", "Links, files, quotes and computed numbers must come from your message, a file, a page or a program, and code must run. What does not is marked as not confirmed. Names and dates that the model knows by heart cannot be checked this way."),
  on("checks", "opinions", "Solve questions with one right result again", "In other ways, to compare the results. Takes a little longer."),

  on("memory", "memory", "Remember across chats", "Notes go with every new chat that they may matter for. In a workspace also a map of its files, what was asked and what was changed."),

  on("agents", "helpers", "Let an agent call helpers", "For large work a model can give parts of it to helpers, who work at the same time."),
  { section: "agents", key: "parallel", label: "Agents at the same time", kind: "number", least: 1, most: 100, standard: 32,
    help: "More wait for their turn. How many the model answers at the same moment is set under Model." },
  off("agents", "notify", "Tell me when work in the background is done", "With a notification of your system.", { needs: askForNotices }),

  { section: "look", key: "theme", label: "Theme", kind: "choice", standard: "",
    values: { "": "Same as the system", dark: "Dark", light: "Light" } },
  { section: "look", key: "accent", label: "Color", kind: "choice", standard: "copper", values: ACCENTS },
  { section: "look", key: "size", label: "Size of the text", kind: "range", least: 80, most: 140, step: 5, standard: 100, unit: " %" },
  { section: "look", key: "wide", label: "Width of the answers", kind: "choice", standard: "46",
    values: { 38: "Narrow", 46: "Normal", 56: "Wide", 200: "All there is" } },
  off("look", "openSteps", "Keep the steps open", "Show everything the model did, also after the answer."),
  on("look", "facts", "Show speed and time", "Next to every answer."),
  on("look", "enterSends", "Enter sends the message", "Otherwise Ctrl and Enter send it, and Enter begins a new line."),
  off("look", "calm", "Fewer movements", ""),
];

const optionOf = Object.fromEntries(OPTIONS.map((option) => [option.key, option]));

function load(name, fallback) {
  try {
    return JSON.parse(localStorage.getItem(name)) ?? fallback;
  } catch {
    return fallback;
  }
}

let settings = load("loki.settings", {});

/** The value of a setting: what was chosen, or the standard. */
const value = (key) => settings[key] ?? optionOf[key]?.standard;
const isChanged = (key) => settings[key] !== undefined && settings[key] !== optionOf[key]?.standard;

function saveSettings() {
  try {
    localStorage.setItem("loki.settings", JSON.stringify(settings));
  } catch {
    /* Private windows may refuse storage; the settings still apply. */
  }
}

/** Change a setting; without a value it is the standard again. */
function choose(key, chosen) {
  if (chosen === undefined || chosen === "" || chosen === optionOf[key]?.standard) delete settings[key];
  else settings[key] = chosen;
  saveSettings();
  applySettings();
}

function askForNotices() {
  if (window.Notification?.permission === "default") Notification.requestPermission();
}

/* ---------- Chats ---------- */

let chats = [];
let current = null;

/** Chats live in the database of the browser: they hold pictures. */
const store = {
  base: null,
  open() {
    return new Promise((done) => {
      const opening = indexedDB.open("loki", 1);
      opening.onupgradeneeded = () => opening.result.createObjectStore("chats", { keyPath: "id" });
      opening.onsuccess = () => done((this.base = opening.result));
      opening.onerror = opening.onblocked = () => done(null);
    });
  },
  run(mode, act) {
    if (!this.base) return Promise.resolve(null);
    return new Promise((done) => {
      const action = act(this.base.transaction("chats", mode).objectStore("chats"));
      action.onsuccess = () => done(action.result);
      action.onerror = () => done(null);
    });
  },
  all() { return this.run("readonly", (chats) => chats.getAll()); },
  put(chat) { return this.run("readwrite", (chats) => chats.put(chat)); },
  remove(chat) { return this.run("readwrite", (chats) => chats.delete(chat.id)); },
};

function saveChat(chat) {
  if (!chats.includes(chat)) return;
  chat.changed = Date.now();
  store.put(chat).catch(() => {});
}

/** Chats that an older page has kept: questions and answers in one list. */
function oldChats() {
  return load("loki.chats", []).map((old, i) => {
    const chat = { ...newChat(), title: old.title, used: old.used ?? 0, changed: Date.now() - i };
    for (const message of old.messages ?? []) {
      if (message.role === "user") {
        chat.turns.push({ question: { text: message.content, images: [], files: [] }, messages: [], done: true });
      } else if (chat.turns.length) {
        const reply = { role: "assistant", content: message.content };
        if (message.reasoning) reply.reasoning_content = message.reasoning;
        chat.turns.at(-1).messages.push(reply);
      }
    }
    return chat;
  });
}

async function loadChats() {
  await store.open();
  const kept = (await store.all()) ?? [];
  if (localStorage.getItem("loki.chats")) {
    const moved = oldChats();
    kept.push(...moved);
    if (store.base) {
      await Promise.all(moved.map((chat) => store.put(chat)));
      localStorage.removeItem("loki.chats");
    }
  }
  for (const chat of kept) {
    for (const turn of chat.turns) {
      if (!turn.done) Object.assign(turn, { done: true, stopped: "ended when the page was closed" });
    }
  }
  chats = [...chats, ...kept.sort((a, b) => b.changed - a.changed)];
  showChats();
}

function newChat() {
  const bytes = crypto.getRandomValues(new Uint8Array(12));
  const id = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return { id, title: "", turns: [], used: 0 };
}

/** The text in one line of at most `most` letters, cut between words. */
function titleFrom(text, most = 80) {
  const line = text.replace(/\s+/g, " ").trim();
  if (line.length <= most) return line;
  const cut = line.slice(0, most).replace(/\s+\S*$/, "");
  return `${cut.replace(/[\s,;:.–-]+$/, "")}…`;
}

/** Everything in one file, to keep it or to take it to another browser. */
function exportAll() {
  const { key, ...others } = settings;
  const all = JSON.stringify({ loki: 1, settings: others, chats }, null, 1);
  const url = URL.createObjectURL(new Blob([all], { type: "application/json" }));
  el("a", { href: url, download: `loki-${new Date().toISOString().slice(0, 10)}.json` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

/** Take over such a file; answers with the number of new chats. */
async function importAll(file) {
  const all = JSON.parse(await file.text());
  if (!all?.loki || !Array.isArray(all.chats)) throw new Error("This file was not saved by Loki.");
  const known = new Set(chats.map((chat) => chat.id));
  const added = all.chats.filter((chat) =>
    /^[\w-]{1,64}$/.test(chat?.id) && !known.has(chat.id) && Array.isArray(chat.turns));
  for (const chat of added) {
    for (const turn of chat.turns) turn.done = true;
    await store.put(chat);
  }
  chats = [...chats, ...added].sort((a, b) => (b.changed ?? 0) - (a.changed ?? 0));
  for (const [key, chosen] of Object.entries(all.settings ?? {})) if (optionOf[key]) settings[key] = chosen;
  saveSettings();
  applySettings();
  showChats();
  return added.length;
}
