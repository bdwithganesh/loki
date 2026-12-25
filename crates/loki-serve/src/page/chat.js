"use strict";

/* The page around the chat: the list of chats, the box for messages, and the start. */

const LONGEST_IMAGE_SIDE = 2048;
const MAX_IMAGES = 8;

/* ---------- The server ---------- */

function setState(text, loading, facts = "") {
  if ($("state").textContent !== text) $("state").textContent = text;
  $("facts").textContent = facts;
  document.body.classList.toggle("loading", loading);
}

/** Ask whether the model can answer; tells how long to wait before the next time. */
async function checkServer() {
  let wait = 5000;
  try {
    const response = await fetch("health", { cache: "no-store" });
    const body = await response.json();
    if (response.ok) {
      if (!server.ready) await meetModel();
    } else {
      const code = body.error?.code;
      server.ready = false;
      if (code === "no_model") {
        setState("Choose a model to begin", false);
        showModel("No model");
        $("pick-model").hidden = false;
      } else if (code === "model_loading") {
        setState("Loading the model…", true);
      } else {
        setState(body.error?.message ?? `The server has a problem: ${body.reason}`, false);
        $("pick-model").hidden = false;
      }
      wait = 1000;
    }
  } catch {
    server.ready = false;
    setState("The server is not running. Start it with loki serve.", false);
    wait = 2000;
  }
  showSend();
  fitForm();
  return wait;
}

/** Follow the server until the model can answer, and notice when it goes away. */
async function watchServer() {
  setTimeout(watchServer, await checkServer());
}

/** The name without what only tells how the file was packed. */
const shortName = (name) => name.replace(/[-_.](?:UD[-_])?(?:I?Q\d\w*|BF16|F16|F32)(?=$|[-_.]).*$/i, "") || name;

function showModel(name) {
  server.name = name;
  $("model").firstChild.textContent = shortName(name);
  $("model").title = `${name}: model and thinking`;
}

async function meetModel() {
  const response = await request("props");
  if (response.status === 401) {
    setState("This server needs its API key", false);
    if (!$("settings").open) openSettings("server", "key");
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
  showModel(props.model_alias || "The model");
  document.title = `${server.name} on Loki`;
  $("pick-model").hidden = true;
  await meetTools();
  const facts = [`remembers ${server.capacity.toLocaleString()} tokens of a chat`];
  if (server.vision) facts.unshift("sees images");
  setState("What shall we work on?", false, `${shortName(server.name)} answers on this computer. It ${facts.join(" and ")}.`);
  showComposer();
  showFill();
  if (current?.turns.length) showTurns();
  readAhead();
}

/** Ask what the harness offers: files, skills and who answers searches. */
async function meetTools() {
  const response = await request("v1/agent");
  if (!response.ok) return;
  const about = await response.json();
  server.files = about.files;
  server.workspace = about.workspace;
  server.skills = about.skills;
  $("board-web").title = `Let the agents search ${about.search} and read web pages`;
  $("workspace").hidden = !about.workspace;
  $("workspace").textContent = about.workspace ? `Works in ${about.workspace}` : "";
  const was = $("board-skill").value;
  $("board-skill").replaceChildren(
    el("option", { value: "" }, "Skill: automatic"),
    ...about.skills.map(({ name, description }) => el("option", { value: name, title: description }, titleOf(name))),
    el("option", { value: "none" }, "No skill"));
  $("board-skill").value = was;
}

/* ---------- The list of chats ---------- */

const DAY = 86400000;
function ageOf(chat) {
  const today = new Date().setHours(0, 0, 0, 0);
  const at = chat.changed ?? Date.now();
  if (chat.pinned) return "At the top";
  return at >= today ? "Today" : at >= today - DAY ? "Yesterday" : at >= today - 7 * DAY ? "This week" : "Before";
}

function showChats() {
  // A name is being written there.
  if (renaming) return;
  const shown = new Set();
  const rows = [];
  let age = "";
  for (const chat of [...chats.filter((each) => each.pinned), ...chats.filter((each) => !each.pinned)]) {
    const { group } = chat;
    if (group && shown.has(group.id)) continue;
    if (group) shown.add(group.id);
    if (ageOf(chat) !== age) {
      age = ageOf(chat);
      rows.push(el("li", { className: "age" }, age));
    }
    const members = group ? chats.filter((each) => each.group?.id === group.id) : [chat];
    const states = members.map(stateOf);
    const state = ["asking", "working", "waiting", "news", "failed"].find((each) => states.includes(each)) ?? "idle";
    const title = group ? group.name : chat.title;
    const open = button("", () => (group ? openBoard(group.id) : openChat(chat)), "open");
    open.title = title;
    open.append(el("span", { className: "task", dir: "auto" }, title), state === "idle" ? "" : ring(state));
    if (group) {
      const at = states.filter((each) => ["asking", "working", "waiting"].includes(each)).length;
      open.append(el("span", { className: "count" }, at ? `${members.length - at}/${members.length}` : String(members.length)));
    } else if (state === "asking") {
      open.append(el("span", { className: "count" }, "asks you"));
    }
    const isCurrent = $("board").hidden ? members.includes(current) : Boolean(group) && board.group === group.id;
    if (isCurrent) open.setAttribute("aria-current", "true");
    let more;
    if (group) {
      more = iconButton("trash", `Delete ${title}`, () => removeChats(members, "Agents deleted."), "more");
    } else {
      more = iconButton("more", `What to do with ${title}`, () => openChatMenu(chat, more), "more");
      more.setAttribute("aria-haspopup", "menu");
    }
    const row = el("li", {}, open, more);
    row.chat = group ? null : chat;
    rows.push(row);
  }
  $("chats").replaceChildren(...rows);
  const at = busy();
  const asking = chats.filter((chat) => stateOf(chat) === "asking").length;
  const parts = [asking && `${asking} ask${asking === 1 ? "s" : ""} you`, at > asking && `${at - asking} at work`, queue.length && `${queue.length} wait`];
  $("at-work").textContent = parts.filter(Boolean).join(", ");
}

/** The name of the chat above it, and what else belongs there. */
function showTitle() {
  const talks = $("board").hidden;
  const has = talks && current?.turns.length > 0;
  $("title").hidden = !has;
  $("title").firstChild.textContent = has ? current.title : "";
  $("open-files").hidden = !has || !server.files || !filesOf(current).length;
}

/** The files that a chat was given or that were made in it, newest first. */
const filesOf = (chat) => [...new Set(chat.turns.flatMap((turn) => [...(turn.question.files ?? []), ...(turn.done ? readTurn(turn).made : [])]))].reverse();

function closeRail() {
  document.body.classList.remove("rail-open");
  $("open-rail").setAttribute("aria-expanded", "false");
}

function openChat(chat) {
  closeDesk();
  board.group = null;
  $("board").hidden = true;
  $("talk").hidden = false;
  current = chat ?? newChat();
  if (current.news) {
    current.news = false;
    saveChat(current);
  }
  cancelEdit();
  forgetSkill();
  closeRail();
  showChats();
  showTitle();
  showStarters();
  showTurns();
  showFill();
  showSend();
  $("to-group").hidden = !current.group;
  $("to-group").textContent = current.group ? `Back to “${current.group.name.slice(0, 40)}”` : "";
  follow(true);
  $("prompt").focus();
  if (!current.turns.length) readAhead();
}

/** A skill was chosen for the message that was not sent; another chat begins without it. */
function forgetSkill() {
  composer.skill = "";
  showComposer();
}

/** Remove a chat for good, with its files. */
function forget(chat) {
  store.remove(chat);
  if (server.files && !server.workspace) request(`v1/agent/files/${chat.id}`, { method: "DELETE" }).catch(() => {});
}

function removeChats(gone, text) {
  const before = chats;
  const wasOpen = gone.includes(current) && $("board").hidden;
  const { group } = board;
  gone.forEach(stop);
  chats = chats.filter((chat) => !gone.includes(chat));
  if (wasOpen) openChat(null);
  else if (group && gone[0].group?.id === group) openBoard();
  showChats();
  let undone = false;
  offerNote(text, "Undo", () => {
    undone = true;
    const added = chats.filter((chat) => !before.includes(chat));
    chats = [...added, ...before];
    if (wasOpen) openChat(gone[0]);
    showChats();
  });
  // They are deleted for good once this cannot be undone any more.
  setTimeout(() => {
    if (!undone) gone.forEach(forget);
  }, 7500);
}

/** A new chat that begins like this one, up to an answer. */
function branch(chat, index) {
  const copy = { ...newChat(), title: `${chat.title.slice(0, 70)} (branch)`, used: chat.used };
  copy.turns = structuredClone(chat.turns.slice(0, index + 1));
  chats = [copy, ...chats];
  saveChat(copy);
  openChat(copy);
}

let noteTimer = 0;
/** Tell something in short, with something to do about it. */
function offerNote(text, label = "", act = null) {
  const note = $("toast");
  note.firstElementChild.textContent = text;
  const does = note.lastElementChild;
  does.hidden = !act;
  does.textContent = label;
  does.onclick = () => {
    note.hidePopover?.();
    act();
  };
  // Above an open window as well.
  if (note.showPopover) {
    if (note.matches(":popover-open")) note.hidePopover();
    note.showPopover();
  }
  clearTimeout(noteTimer);
  noteTimer = setTimeout(() => note.hidePopover?.(), 7000);
}

const short = (count) => (count < 1000 ? String(count) : count < 999500 ? `${+(count / 1000).toFixed(count < 9950 ? 1 : 0)}k` : `${+(count / 1048576).toFixed(1)}M`);

/** The O of the wordmark: the part of the model's context this chat takes up. */
function showFill() {
  const used = current?.used ?? 0;
  const share = server.capacity ? Math.min(100, (100 * used) / server.capacity) : 0;
  document.documentElement.style.setProperty("--used", share.toFixed(2));
  const place = $("fill");
  place.hidden = !used || !server.capacity || !$("board").hidden;
  place.lastElementChild.textContent = `${short(used)} of ${short(server.capacity)}`;
  place.title = `This chat takes up ${used.toLocaleString()} of the ${server.capacity.toLocaleString()} tokens that the model can remember.`;
}

/** Keep the end in view unless the reader has scrolled away from it. */
const follow = (() => {
  let last = 0;
  let is = true;
  return (force) => {
    const box = $("scroll");
    if (force) is = true;
    else if (box.scrollTop < last - 4) is = false;
    if (box.scrollHeight - box.scrollTop - box.clientHeight < 60) is = true;
    if (is) box.scrollTop = box.scrollHeight;
    last = box.scrollTop;
    showWay();
  };
})();

/** The way back to the end, for those who have scrolled up. */
function showWay() {
  const box = $("scroll");
  $("to-end").hidden = !current?.turns.length || box.scrollHeight - box.scrollTop - box.clientHeight < 240;
}

/* ---------- The box for messages ---------- */

/** What goes with the next message: {name, url} for pictures, {name, files} for files. */
let attached = [];
let editing = null;
const composer = { note: null, skill: "" };

function showComposer() {
  const tools = !value("plain");
  $("board-web").setAttribute("aria-pressed", String(value("web")));
  const effort = value("effort");
  $("effort-now").textContent = effort ? { none: "No thinking" }[effort] ?? EFFORTS[effort] : "";
  // What goes with the message stays in sight, and one use of it takes it away.
  const chip = (drawing, label, act) => {
    const node = button("", act);
    node.append(icon(drawing), el("span", {}, label), icon("close"));
    node.title = `Without ${label}`;
    node.setAttribute("aria-label", `${label}: take it away`);
    return el("li", {}, node);
  };
  $("with").replaceChildren(
    tools && value("web") ? chip("web", "Web", () => {
      choose("web", false);
      readAhead();
    }) : "",
    tools && composer.skill ? chip("skill", composer.skill === "none" ? "No skill" : titleOf(composer.skill), () => chooseSkill("")) : "");
}

function showSend() {
  const node = $("send");
  const works = jobs.has(current);
  node.replaceChildren(icon(works ? "stop" : "send"));
  node.setAttribute("aria-label", works ? "Stop" : "Send");
  node.title = works ? "Stop (Esc)" : value("enterSends") ? "Send (Enter)" : "Send (Ctrl Enter)";
  const loading = attached.some((item) => item.loading);
  node.disabled = !works && (!server.ready || loading || !($("prompt").value.trim() || attached.length));
}

function fitPrompt() {
  const prompt = $("prompt");
  prompt.style.height = "auto";
  prompt.style.height = `${prompt.scrollHeight}px`;
  showSend();
}

function showAttached() {
  const chips = attached.map((item) => {
    const remove = button("", () => {
      attached = attached.filter((other) => other !== item);
      showAttached();
    });
    remove.append(icon("close"));
    remove.setAttribute("aria-label", `Remove ${item.name}`);
    return el("li", {},
      item.url ? el("img", { src: item.url, alt: item.name, title: item.name }) : el("span", {}, item.name),
      item.loading ? el("span", { className: "quiet" }, "Reading…") : remove);
  });
  if (composer.note) {
    const remove = button("", () => {
      composer.note = null;
      showAttached();
    });
    remove.append(icon("close"));
    remove.setAttribute("aria-label", `Remove: ${composer.note.label}`);
    chips.push(el("li", {}, el("span", {}, composer.note.label), remove));
  }
  $("attached").replaceChildren(...chips);
  showSend();
}

/** Draw a picture or a frame of a video in a sensible size. */
function shrink(source, width, height, longest, type) {
  const scale = Math.min(1, longest / Math.max(width, height));
  const canvas = el("canvas", {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  });
  canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL(type, 0.92);
}

/** Any image the browser can read becomes a JPEG or PNG. */
async function readImage(file) {
  const bitmap = await createImageBitmap(file);
  const type = file.type === "image/jpeg" ? "image/jpeg" : "image/png";
  return shrink(bitmap, bitmap.width, bitmap.height, LONGEST_IMAGE_SIDE, type);
}

const clock = (time) => `${Math.floor(time / 60)}:${String(Math.floor(time % 60)).padStart(2, "0")}`;

/** Models see pictures, not videos: take some at even distances. */
async function readVideo(file) {
  const video = el("video", { src: URL.createObjectURL(file), muted: true, preload: "auto" });
  const event = (name) => new Promise((done, failed) => {
    video.addEventListener(name, done, { once: true });
    video.addEventListener("error", () => failed(new Error("This browser cannot play the video.")), { once: true });
  });
  await event("loadeddata");
  const count = Math.max(2, Math.min(MAX_IMAGES, Math.ceil(video.duration)));
  const frames = [];
  for (let i = 0; i < count; i++) {
    const time = (video.duration * (i + 0.5)) / count;
    video.currentTime = time;
    await event("seeked");
    frames.push({ time, url: shrink(video, video.videoWidth, video.videoHeight, 768, "image/jpeg") });
  }
  URL.revokeObjectURL(video.src);
  return frames;
}

async function attach(files) {
  for (const file of files) {
    const picture = file.type.startsWith("image/") && file.type !== "image/svg+xml";
    const film = file.type.startsWith("video/");
    const item = { name: file.name, loading: true };
    const pictures = attached.filter((other) => other.url).length;
    try {
      if (film) {
        if (!server.vision) throw new Error("This model cannot see videos.");
        if (pictures) throw new Error("Send a video in a message of its own.");
        attached.push(item);
        showAttached();
        const frames = await readVideo(file);
        attached = attached.filter((other) => other !== item);
        attached.push(...frames.map(({ time, url }) => ({ name: `${file.name} at ${clock(time)}`, url, time, film: file.name })));
        showAttached();
        continue;
      }
      if (picture && pictures >= MAX_IMAGES) throw new Error(`A message can have ${MAX_IMAGES} images.`);
      if (!picture && (!server.files || value("plain"))) throw new Error("Only images can be added here.");
      attached.push(item);
      showAttached();
      if (picture) item.url = await readImage(file);
      if (server.files && !value("plain")) {
        const name = file.name.replace(/[\\/:*?"<>|]+/g, "_");
        const saved = await saveFile(current, server.workspace ? `attachments/${name}` : name, file);
        item.files = saved.texts?.length ? saved.texts : [saved.path];
      }
      item.loading = false;
    } catch (error) {
      attached = attached.filter((other) => other !== item);
      offerNote(picture ? `${file.name} is not an image this browser can read.` : `${file.name}: ${error.message}`);
    }
    showAttached();
  }
}

function startEdit(chat, index) {
  if (chat !== current || !$("board").hidden) openChat(chat);
  if (jobs.has(chat)) return;
  editing = index;
  const { text, images = [], files = [], skill } = chat.turns[index].question;
  $("prompt").value = text;
  const others = files.filter((file) => !images.some((image) => image.file === file));
  attached = [
    ...images.map((image) => ({ ...image, files: image.file ? [image.file] : undefined })),
    ...others.map((file) => ({ name: file, files: [file] })),
  ];
  composer.skill = skill ?? "";
  $("editing").hidden = false;
  $("editing-what").textContent = index + 1 === chat.turns.length ? "The first message and its answer stay beside the new ones." : "Sending replaces this message and what came after it.";
  showAttached();
  showComposer();
  fitPrompt();
  $("prompt").focus();
}

function cancelEdit() {
  if (editing !== null) $("prompt").value = "";
  attached = [];
  composer.note = null;
  editing = null;
  $("editing").hidden = true;
  showAttached();
  fitPrompt();
}

function sendMessage() {
  if (jobs.has(current)) {
    stop(current);
    return;
  }
  if ($("send").disabled) return;
  const text = $("prompt").value.trim();
  const pictures = attached.filter((item) => item.url);
  const question = {
    text,
    images: pictures.map(({ name, url, files, time, film }) => ({ name, url, file: files?.[0], time, film })),
    files: attached.flatMap((item) => item.files ?? []),
  };
  const film = pictures.find((item) => item.film)?.film;
  if (film) {
    const times = pictures.filter((item) => item.film).map((item) => clock(item.time)).join(", ");
    question.note = `[The pictures are frames of the video ${film}, at ${times}.]`;
  }
  if (composer.note) question.note = composer.note.text;
  if (composer.skill) question.skill = composer.skill;
  // The last message stays as it was beside the new one.
  let before = [];
  if (editing !== null) {
    const [{ before: earlier = [], after = [], ...old }, ...rest] = current.turns.splice(editing);
    if (!rest.length) before = [...earlier, old, ...after];
  }
  if (!current.turns.length) current.title = titleFrom(text) || attached[0]?.name || "Image";
  current.turns.push({ question, messages: [], done: false, ...(before.length ? { before } : {}) });
  chats = [current, ...chats.filter((chat) => chat !== current)];
  $("prompt").value = composer.skill = "";
  editing = null;
  cancelEdit();
  showComposer();
  saveChat(current);
  showTitle();
  ask(current, current.turns.length - 1);
}

/* ---------- Settings that change the page ---------- */

function applySettings() {
  const root = document.documentElement;
  const theme = value("theme");
  const dark = theme ? theme === "dark" : !matchMedia("(prefers-color-scheme: light)").matches;
  root.dataset.theme = dark ? "dark" : "light";
  root.dataset.accent = value("accent");
  root.style.setProperty("--size", `${value("size")}%`);
  root.style.setProperty("--wide", `${value("wide")}rem`);
  root.classList.toggle("calm", value("calm"));
  showComposer();
  showSend();
  letIn();
  if (current?.turns.length && $("board").hidden) showTurns();
}

/* ---------- Start ---------- */

$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage();
});
$("prompt").addEventListener("input", fitPrompt);
$("prompt").addEventListener("keydown", (event) => {
  if (event.isComposing) return;
  if (event.key === "Enter" && (value("enterSends") ? !event.shiftKey : event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    if (!jobs.has(current)) sendMessage();
  } else if (event.key === "ArrowUp" && !$("prompt").value && current.turns.length && editing === null) {
    event.preventDefault();
    startEdit(current, current.turns.length - 1);
  }
});
$("prompt").addEventListener("paste", (event) => {
  if (event.clipboardData.files.length) attach(event.clipboardData.files);
});
$("files").addEventListener("change", async () => {
  await attach($("files").files);
  $("files").value = "";
});
$("board-web").addEventListener("click", () => {
  choose("web", !value("web"));
  readAhead();
});
$("scroll").addEventListener("scroll", showWay, { passive: true });
$("to-end").addEventListener("click", () => follow(true));
$("open-files").addEventListener("click", () => ($("desk").hidden ? openDesk(current, filesOf(current)[0]) : closeDesk()));
addEventListener("dragover", (event) => {
  event.preventDefault();
  $("composer").classList.toggle("drop", server.vision || (server.files && !value("plain")));
});
addEventListener("dragleave", () => $("composer").classList.remove("drop"));
addEventListener("drop", (event) => {
  event.preventDefault();
  $("composer").classList.remove("drop");
  if ($("board").hidden) attach(event.dataTransfer.files);
});

function toggleRail() {
  const small = matchMedia("(max-width: 46rem)").matches;
  const open = small ? document.body.classList.toggle("rail-open") : !document.body.classList.toggle("rail-shut");
  $("open-rail").setAttribute("aria-expanded", String(open));
  if (!small) {
    settings.railShut = !open || undefined;
    saveSettings();
  }
}

addEventListener("keydown", (event) => {
  const dialog = document.querySelector("dialog[open]");
  const key = event.key.toLowerCase();
  if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey) {
    const does = { k: () => openPalette(), ",": () => openSettings(), b: toggleRail }[key];
    if (!does) return;
    event.preventDefault();
    if (dialog) dialog.close();
    does();
  } else if (event.altKey && !event.ctrlKey && !dialog && ["KeyN", "KeyA"].includes(event.code)) {
    event.preventDefault();
    if (event.code === "KeyN") openChat(null);
    else openBoard();
  } else if (event.key === "Escape" && !dialog) {
    if (document.body.classList.contains("rail-open")) closeRail();
    else if ($("board").hidden && jobs.has(current)) stop(current);
    else if (editing !== null) cancelEdit();
    else if (document.body.classList.contains("desk-wide")) widenDesk(false);
    else if (!$("desk").hidden) closeDesk();
  }
});
$("cancel-edit").addEventListener("click", cancelEdit);
$("new-chat").addEventListener("click", () => openChat(null));
$("open-board").addEventListener("click", () => openBoard());
$("find").addEventListener("click", () => openPalette());
$("home").addEventListener("click", () => openChat(null));
for (const id of ["open-rail", "show-rail"]) $(id).addEventListener("click", toggleRail);
$("main").addEventListener("click", (event) => {
  if (!event.target.closest("#show-rail")) closeRail();
});
$("open-settings").addEventListener("click", () => openSettings());
$("pick-model").addEventListener("click", () => openSettings("model"));
$("to-group").addEventListener("click", () => openBoard(current.group.id));
matchMedia("(prefers-color-scheme: light)").addEventListener("change", applySettings);

document.body.classList.toggle("rail-shut", settings.railShut === true);
current = newChat();
applySettings();
openChat(null);
loadChats();
watchServer();
