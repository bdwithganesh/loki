"use strict";

/* Menus: what goes with a message, the model and its thinking, and what to do with a chat. */

const menu = { anchor: null };

/** Open a menu at a button. An entry: {label, icon, hint, act, checked, one, heading, node, end}. */
function openMenu(anchor, entries, { right = false } = {}) {
  const box = $("menu");
  const again = menu.anchor === anchor;
  closeMenu();
  if (again) return;
  menu.anchor = anchor;
  anchor.setAttribute("aria-expanded", "true");
  box.replaceChildren(...entries.filter(Boolean).map(menuEntry));
  box.showPopover();
  // It opens where there is more room, and never leaves the window.
  const at = anchor.getBoundingClientRect();
  const above = at.top > innerHeight - at.bottom;
  box.style.maxHeight = `${Math.max(160, (above ? at.top : innerHeight - at.bottom) - 16)}px`;
  const { width, height } = box.getBoundingClientRect();
  const left = right ? at.right - width : at.left;
  box.style.left = `${Math.max(8, Math.min(left, innerWidth - width - 8))}px`;
  box.style.top = `${above ? at.top - height - 6 : at.bottom + 6}px`;
  (box.querySelector('[aria-checked="true"]') ?? box.querySelector("button"))?.focus({ preventScroll: false });
}

function menuEntry(entry) {
  if (entry.node) return entry.node;
  if (entry.heading) return el("p", { className: "quiet" }, entry.heading);
  const { label, hint, act, checked, one } = entry;
  const node = button("", () => {
    closeMenu(true);
    act();
  }, entry.end ? "end" : "");
  node.append(entry.mark ?? (entry.icon ? icon(entry.icon) : ""), el("span", { className: "task" }, label), el("span", { className: "quiet" }, hint ?? ""));
  node.setAttribute("role", checked === undefined ? "menuitem" : one ? "menuitemradio" : "menuitemcheckbox");
  if (checked !== undefined) {
    node.setAttribute("aria-checked", String(checked));
    if (checked) node.append(icon("check"));
  }
  return node;
}

function closeMenu(back = false) {
  const { anchor } = menu;
  if (!anchor) return;
  menu.anchor = null;
  anchor.removeAttribute("aria-expanded");
  $("menu").hidePopover();
  if (back) anchor.focus();
}

$("menu").addEventListener("keydown", (event) => {
  const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
  if (event.key === "Escape" || event.key === "Tab") {
    event.preventDefault();
    event.stopPropagation();
    closeMenu(true);
  } else if (step) {
    event.preventDefault();
    const all = [...$("menu").querySelectorAll("button")];
    all[(all.indexOf(document.activeElement) + step + all.length) % all.length]?.focus();
  }
});
addEventListener("pointerdown", (event) => {
  if (menu.anchor && !$("menu").contains(event.target) && !menu.anchor.contains(event.target)) closeMenu();
}, true);
addEventListener("resize", () => closeMenu());

/* ---------- What goes with a message ---------- */

function openAdd() {
  const files = server.vision || (server.files && !value("plain"));
  const tools = !value("plain");
  openMenu($("add"), [
    files && { label: server.vision ? "Pictures and files" : "Files", icon: "clip", act: () => $("files").click() },
    tools && { label: "Search the web", icon: "web", checked: value("web"), act: () => {
      choose("web", !value("web"));
      readAhead();
      $("prompt").focus();
    } },
    tools && server.skills.length && { heading: "Skill" },
    ...(tools && server.skills.length ? [["", "Chosen by itself"], ...server.skills.map(({ name }) => [name, titleOf(name)]), ["none", "None"]] : [])
      .map(([name, label]) => ({ label, one: true, checked: composer.skill === name, act: () => chooseSkill(name) })),
    !files && !tools && { heading: "This model answers alone: tools are switched off in the settings." },
  ]);
}

function chooseSkill(name) {
  composer.skill = name;
  showComposer();
  $("prompt").focus();
}

/* ---------- The model and its thinking ---------- */

const EFFORTS = { "": "Automatic", none: "Off", low: "Low", medium: "Medium", high: "High" };

async function openModels() {
  const anchor = $("model");
  if (menu.anchor === anchor) return closeMenu(true);
  if (!panel.about) await followServer();
  const { models = [], model: now, locked } = panel.about ?? {};
  const thinking = el("div", { className: "ways" }, ...Object.entries(EFFORTS).map(([key, label]) => {
    const node = button(label, () => {
      choose("effort", key);
      closeMenu(true);
    });
    node.setAttribute("role", "menuitemradio");
    node.setAttribute("aria-checked", String(value("effort") === key));
    return node;
  }));
  thinking.setAttribute("role", "group");
  thinking.setAttribute("aria-label", "Thinking");
  openMenu(anchor, [
    { heading: "Model" },
    ...models.map((model) => ({
      label: model.name, one: true, checked: model.id === now, hint: model.vision ? `${gb(model.bytes)}, sees images` : gb(model.bytes),
      act: () => model.id !== now && (locked ? openSettings("model") : useModel(model.id)),
    })),
    { label: "Get models, or load this one differently", icon: "settings", act: () => openSettings("model") },
    { heading: "Thinking" },
    { node: thinking },
  ], { right: true });
}

/* ---------- What to do with a chat ---------- */

function openChatMenu(chat, anchor, right = false) {
  openMenu(anchor, [
    { label: "Rename", icon: "edit", act: () => rename(chat) },
    { label: chat.pinned ? "Do not keep at the top" : "Keep at the top", icon: "pin", act: () => {
      chat.pinned = !chat.pinned;
      store.put(chat).catch(() => {});
      showChats();
    } },
    { label: "Save as text", icon: "save", act: () => saveAsText(chat) },
    { label: "Delete", icon: "trash", end: true, act: () => removeChats([chat], "Chat deleted.") },
  ], { right });
}

let renaming = null;

/** The name of the chat becomes a field: in the list, or above the chat if the list is away. */
function rename(chat) {
  renaming = null;
  showChats();
  const row = [...$("chats").children].find((each) => each.chat === chat);
  const seen = row && row.getBoundingClientRect().width > 0 && getComputedStyle($("rail")).visibility !== "hidden";
  const place = seen ? row.querySelector(".open") : $("title");
  const field = el("input", { type: "text", className: "name", value: chat.title, maxLength: 200, dir: "auto" });
  field.setAttribute("aria-label", "Name of the chat");
  renaming = chat;
  const done = (keep) => {
    if (renaming !== chat) return;
    renaming = null;
    const name = field.value.replace(/\s+/g, " ").trim();
    if (keep && name && name !== chat.title) {
      chat.title = name;
      store.put(chat).catch(() => {});
    }
    field.replaceWith(place);
    showChats();
    showTitle();
  };
  field.addEventListener("keydown", (event) => {
    if (event.isComposing) return;
    if (event.key === "Enter" || event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      done(event.key === "Enter");
    }
  });
  field.addEventListener("blur", () => done(true));
  place.replaceWith(field);
  field.focus();
  field.select();
}

/** The chat as Markdown, to read or to give to others. */
function saveAsText(chat) {
  const parts = chat.turns.flatMap((turn) => {
    const { text, files = [] } = turn.question;
    const asked = text.split("\n").map((line) => `> ${line}`).join("\n");
    return [asked, files.length ? `Files: ${files.join(", ")}` : "", readTurn(turn).answer ?? ""];
  });
  const url = URL.createObjectURL(new Blob([[`# ${chat.title}`, ...parts].filter(Boolean).join("\n\n"), "\n"], { type: "text/markdown" }));
  el("a", { href: url, download: `${chat.title.replace(/[\\/:*?"<>|]+/g, " ").slice(0, 60).trim() || "chat"}.md` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

/* ---------- Things to try ---------- */

const TRAVEL = { each: "Write a short entry for a travel guide about {}: what to see, what to eat, and when to go.",
  tasks: "Lisbon\nKyoto\nJaipur\nCusco\nTbilisi\nMarrakesh\nHanoi\nBergen\nValletta\nOaxaca\nLuang Prabang\nLjubljana" };

/** What to begin with, by kinds. A text that ends in a colon waits for the rest. */
const STARTERS = {
  Write: ["Write a friendly reminder about an invoice that was due two weeks ago", "Say this in fewer words, and keep every fact:", "Write a toast for my sister's wedding, two minutes long"],
  Build: ["Build a page that splits a restaurant bill between friends", "Build a timer for boiling eggs, with a sound at the end", "Write a Python script that sorts photos into folders by month"],
  Calculate: [["Add a table and ask what stands out in it", "What stands out in this table? Name the three most important findings."],
    "What does a loan of 200,000 € at 3.5 % over 20 years cost in total?", "On which day of the week does each month of 2027 begin?"],
  Draw: [["Make a short video of a sunrise over the sea", "Make a video of 6 seconds: the sun rises over a calm sea, and its light spreads on the waves."],
    "Draw the planets side by side, in their true relative sizes", "Draw a poster for a jazz evening on Friday at 8 pm"],
  "Many at once": [["Let 12 agents write a travel guide together", TRAVEL], ["Give every line of a list an agent of its own", { each: "", tasks: "" }]],
};

function showStarters(kind = "") {
  const place = $("starters");
  if (!kind) {
    place.replaceChildren(...Object.keys(STARTERS).map((name) => button(name, () => showStarters(name), "kind")));
    return;
  }
  place.replaceChildren(...STARTERS[kind].map((starter) => {
    const [label, does] = Array.isArray(starter) ? starter : [starter, starter];
    return button(label.replace(/:$/, "…"), () => start(does), "starter");
  }), iconButton("close", "Other things to try", () => {
    showStarters();
    place.firstChild.focus();
  }));
  place.firstChild.focus();
}

function start(does) {
  showStarters();
  if (typeof does === "string") {
    $("prompt").value = does.endsWith(":") ? `${does}\n\n` : does;
    fitPrompt();
    $("prompt").focus();
    return;
  }
  openBoard();
  $("each").value = does.each;
  $("tasks").value = does.tasks;
  fitForm();
  (does.tasks ? $("start-agents") : $("tasks")).focus();
}

$("add").addEventListener("click", openAdd);
$("model").addEventListener("click", openModels);
$("title").addEventListener("click", () => openChatMenu(current, $("title")));
