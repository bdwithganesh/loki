"use strict";

/* The settings, and the box for all commands (Ctrl+K). */

const SECTIONS = {
  model: ["Model", "Which model answers, and how it is loaded."],
  answers: ["Answers", "How the model writes."],
  tools: ["Tools", "What the model may use."],
  checks: ["Checks", "Against made-up facts and wrong results."],
  memory: ["Memory", "What new chats know of earlier ones. It is kept on the computer that runs Loki."],
  agents: ["Agents", "Work of many at the same time."],
  skills: ["Skills", "Instructions for kinds of work. The fitting one is chosen by itself; you can write your own."],
  look: ["Appearance", "How this page looks and behaves."],
  server: ["Server", "This Loki, and how other programs reach it."],
  data: ["Chats and data", "Chats and settings are kept in this browser, files of chats on the computer that runs Loki."],
  keys: ["Shortcuts", "What the keyboard can do."],
};

const panel = { section: "model", about: null, chosen: "", drafts: {}, timer: 0, skill: null };

const gb = (bytes) => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(bytes < 1e10 ? 1 : 0)} GB` : `${Math.round(bytes / 1e6)} MB`);
const gib = (mib) => (mib === undefined ? "" : String(+(mib / 1024).toFixed(2)));

/* ---------- The controls ---------- */

/** A line of the settings: what it is, its control, and the way back to the standard. */
function line(label, help, control, { changed = false, reset, wide = false, key = "" } = {}) {
  const words = el("div", { className: "words" }, el(control.id ? "label" : "span", { className: "name" }, label));
  if (control.id) words.firstChild.htmlFor = control.id;
  if (help) words.append(el("p", { className: "quiet" }, help));
  const back = reset && changed ? button("Reset", reset, "reset") : null;
  if (back) back.setAttribute("aria-label", `Reset: ${label}`);
  const node = el("div", { className: `line${wide ? " wide" : ""}` }, words, el("div", { className: "control" }, back, control));
  if (key) node.dataset.key = key;
  return node;
}

function toggle(id, is, change) {
  const node = el("input", { type: "checkbox", className: "switch", id, checked: is });
  node.setAttribute("role", "switch");
  node.addEventListener("change", () => change(node.checked));
  return node;
}

function pick(id, values, is, change) {
  const node = el("select", { id }, ...Object.entries(values).map(([key, label]) => el("option", { value: key }, label)));
  node.value = is ?? "";
  node.addEventListener("change", () => change(node.value));
  return node;
}

/** The line of a setting from the table. */
function optionLine(option) {
  const { key, kind, label, help } = option;
  const id = `set-${key}`;
  const redo = () => showPane(key);
  const set = (chosen) => {
    if (chosen === true) option.needs?.();
    const before = isChanged(key);
    choose(key, chosen);
    if (before !== isChanged(key)) redo();
  };
  let control;
  if (kind === "switch") control = toggle(id, value(key), set);
  else if (kind === "choice") control = pick(id, option.values, value(key), set);
  else if (kind === "long") {
    control = el("textarea", { id, rows: 5, dir: "auto", placeholder: option.hint, value: value(key) });
    control.addEventListener("change", () => set(control.value.trim() ? control.value : ""));
  } else if (kind === "number") {
    control = el("input", { id, type: "number", min: option.least, max: option.most, step: 1, placeholder: option.hint ?? "", value: value(key) ?? "" });
    control.addEventListener("change", () => control.checkValidity() ? set(Number.isFinite(control.valueAsNumber) ? control.valueAsNumber : undefined) : control.reportValidity());
  } else {
    const { least, most, step, unit = "" } = option;
    const known = value(key);
    const slider = el("input", { id, type: "range", min: least, max: most, step, value: known ?? (key === "temperature" ? 0.8 : key === "topP" ? 0.95 : least) });
    const shown = el("output", {}, known === undefined ? "Standard" : `${known}${unit}`);
    slider.addEventListener("input", () => (shown.textContent = `${slider.value}${unit}`));
    slider.addEventListener("change", () => set(slider.valueAsNumber));
    control = el("div", { className: "slider" }, slider, shown);
    const node = line(label, help, control, { changed: isChanged(key), reset: () => { choose(key); redo(); }, key });
    node.querySelector(".name").replaceWith(el("label", { className: "name", htmlFor: id }, label));
    return node;
  }
  return line(label, help, control, { changed: isChanged(key), reset: () => { choose(key); redo(); }, wide: kind === "long", key });
}

/* ---------- The window ---------- */

async function openSettings(section, key) {
  panel.section = section ?? panel.section;
  $("find-setting").value = "";
  if (!$("settings").open) $("settings").showModal();
  showPane(key);
  followServer();
}

function showPane(key) {
  const words = $("find-setting").value.toLowerCase().split(/\s+/).filter(Boolean);
  $("sections").replaceChildren(...Object.entries(SECTIONS).map(([name, [title]]) => {
    const node = button(title, () => {
      Object.assign(panel, { section: name, skill: null });
      $("find-setting").value = "";
      showPane();
      $("pane").scrollTop = 0;
    });
    if (!words.length && name === panel.section) node.setAttribute("aria-current", "true");
    return el("li", {}, node);
  }));
  const pane = $("pane");
  const top = pane.scrollTop;
  if (words.length) {
    const found = OPTIONS.filter((option) => {
      const text = `${SECTIONS[option.section][0]} ${option.label} ${option.help ?? ""}`.toLowerCase();
      return words.every((word) => text.includes(word));
    });
    const loading = loadLinesWith(words);
    pane.replaceChildren(el("h2", {}, "Found"), ...found.map(optionLine), ...loading,
      found.length || loading.length ? "" : el("p", { className: "quiet" }, "No setting has these words."));
    return;
  }
  const [title, about] = SECTIONS[panel.section];
  const own = { model: modelPane, skills: skillsPane, server: serverPane, data: dataPane, keys: keysPane }[panel.section];
  const more = { tools: searchLines, memory: memoryPane }[panel.section];
  pane.replaceChildren(el("h2", {}, title), el("p", { className: "quiet about" }, about),
    ...(own ? own() : []),
    ...OPTIONS.filter((option) => option.section === panel.section).map(optionLine),
    ...(more ? more() : []));
  pane.scrollTop = top;
  if (key) {
    const node = pane.querySelector(`[data-key="${CSS.escape(key)}"]`);
    node?.scrollIntoView({ block: "nearest" });
    node?.querySelector("input, select, textarea")?.focus();
  }
}

/** Ask the server about itself while the settings are open or something goes on. */
async function followServer() {
  clearTimeout(panel.timer);
  let about = null;
  try {
    about = await answerOf(await request("v1/server", { cache: "no-store" }));
  } catch {
    /* It may be starting; the page says so. */
  }
  const was = panel.about;
  panel.about = about ?? was;
  const running = about?.changing || (about?.download && !about.download.model && !about.download.error);
  if (about) {
    if (was?.changing && !about.changing) changedModel(about);
    if (was?.download && !was.download.model && about.download?.model) offerNote(`${about.download.name} is downloaded.`);
    const typing = $("pane").contains(document.activeElement) && document.activeElement.matches("input:not([type=checkbox]), textarea, select");
    const kept = (about) => (panel.section === "server" ? about?.parked : 0);
    const moved = JSON.stringify([kept(was), was?.models, was?.now, was?.changing, was?.problem, was?.model, Boolean(was?.download), was?.download?.error, was?.search]) !==
      JSON.stringify([kept(about), about.models, about.now, about.changing, about.problem, about.model, Boolean(about.download), about.download?.error, about.search]);
    if ($("settings").open && ["model", "server", "tools"].includes(panel.section) && !$("find-setting").value && moved && !typing) showPane();
    showDownload();
  }
  if ($("settings").open || running) panel.timer = setTimeout(followServer, running ? 700 : 3000);
}

async function changedModel(about) {
  if (about.problem) offerNote("The model could not be changed.", "Why", () => openSettings("model"));
  server.ready = false;
  await checkServer();
}

/* ---------- Model ---------- */

function modelPane() {
  const { about } = panel;
  if (!about) return [el("p", {}, "The server does not answer yet.")];
  const nodes = [];
  if (about.locked) {
    nodes.push(el("p", { className: "warning" }, "Other computers can reach this server, so the model can only be changed here if it was started with --api-key."));
  }
  if (about.problem) nodes.push(el("p", { className: "problem", role: "alert" }, about.problem));
  panel.chosen ||= about.model ?? "";
  const list = el("ul", { className: "models" });
  for (const model of about.models) {
    const loaded = model.id === about.model;
    const chosen = model.id === panel.chosen;
    const facts = [gb(model.bytes), model.context ? `${model.context.toLocaleString()} tokens` : "", model.vision ? "sees images" : ""].filter(Boolean).join(", ");
    const head = button("", () => {
      panel.chosen = chosen ? "" : model.id;
      showPane();
    }, "head");
    const state = loaded ? (about.changing ? "working" : "done") : "idle";
    head.append(ring(state), el("span", { className: "task" }, model.name), el("span", { className: "quiet" }, loaded ? (about.changing ? "is being loaded…" : "answers now") : facts));
    head.setAttribute("aria-expanded", String(chosen));
    list.append(el("li", { className: chosen ? "open" : "" }, head, chosen ? loadForm(model, loaded) : null));
  }
  nodes.push(about.models.length ? list : el("p", {}, "There is no model on this computer yet. Get one below."));
  nodes.push(el("h3", {}, "Get another model"), ...downloadForm());
  return nodes;
}

/** How a model is loaded. Nothing changes until the button is used, as loading takes a while. */
function loadForm(model, loaded) {
  const { about } = panel;
  const kept = about.choices[model.id] ?? {};
  const draft = (panel.drafts[model.id] ??= { ...kept });
  const now = loaded ? about.now : null;
  const set = (name, chosen) => {
    if (chosen === undefined || chosen === "" || Number.isNaN(chosen)) delete draft[name];
    else draft[name] = chosen;
  };
  const number = (name, { least, most, step = 1, hint, scale = 1 }) => {
    const node = el("input", { id: `load-${name}`, type: "number", min: least, max: most, step, placeholder: hint,
      value: draft[name] === undefined ? "" : scale === 1 ? draft[name] : gib(draft[name]) });
    node.addEventListener("input", () => set(name, node.value === "" || !node.checkValidity() ? undefined : Math.round(node.valueAsNumber * scale)));
    return node;
  };
  const choice = (name, values) => pick(`load-${name}`, values, draft[name] ?? "", (chosen) => set(name, chosen));
  const automatic = (text) => (text ? `Automatic (${text})` : "Automatic");
  const layers = number("gpu_layers", { least: 0, most: model.layers ?? 999, hint: automatic(model.layers ? `of ${model.layers}` : "") });
  layers.value = draft.gpu_layers ?? "";
  layers.addEventListener("input", () => set("gpu_layers", layers.value === "" ? undefined : String(layers.valueAsNumber)));
  // What most people want to change, with one use of a button.
  const uses = { long: { slots: 1 }, "": {}, many: { slots: 20 } };
  const use = Object.keys(uses).find((key) => uses[key].slots === draft.slots && draft.context === undefined);
  const made = pick("load-use", { long: "One long chat", "": "Some of each", many: "20 agents at once", ...(use === undefined ? { own: "My own numbers" } : {}) }, use ?? "own", (chosen) => {
    delete draft.slots;
    delete draft.context;
    Object.assign(draft, uses[chosen]);
    showPane();
  });
  const lines = [
    model.together ? line("Made for", "Sets the next two. The memory is divided so that the model stays on the graphics processor.", made) : null,
    line("Memory for a chat, in tokens", `The more, the longer a chat can be.${model.context ? ` The model was made for up to ${model.context.toLocaleString()}.` : ""}`,
      number("context", { least: 256, most: 1048576, hint: automatic(draft.slots === kept.slots ? now?.context?.toLocaleString() : "") })),
    line("Answers at the same moment", model.together ? "Further agents and chats take turns. Every one of these needs memory of its own."
      : "Further agents and chats take turns. This kind of model makes its answers one after the other, so more than 2 rarely help.",
      number("slots", { least: 1, most: 64, hint: automatic(kept.slots === undefined ? now?.slots : "") })),
    line("Processor", about.gpus.length ? `This computer has ${about.gpus.join(" and ")}.` : "This computer has no graphics processor that Loki can use.",
      choice("device", { "": "Automatic", gpu: "Graphics processor", cpu: "Main processor" })),
    line("Layers on the graphics processor", "Fewer layers need less of its memory, and are slower.", layers),
    line("Most graphics memory, in GB", "",
      number("vram_mib", { least: 0.1, most: 1024, step: 0.1, scale: 1024, hint: "Automatic" })),
    line("Format of the memory", "8 bits need half the space, and may lose a little precision in long chats.",
      choice("kv_type", { "": "Automatic", f16: "16 bits", int8: "8 bits" })),
    line("Main memory for waiting chats, in GB", "Chats that wait for their turn are kept there, and go on without being read again.",
      number("parking_mib", { least: 0, most: 1024, step: 0.1, scale: 1024, hint: "Automatic" })),
    line("Disk for what was read, in GB", "Files, instructions and chats are not read again, also after a restart. 0 keeps nothing on the disk.",
      number("disk_mib", { least: 0, most: 4096, step: 0.1, scale: 1024, hint: "Automatic" })),
  ];
  if (model.vision) {
    lines.push(line("See images", "Takes some more graphics memory.", toggle("load-vision", draft.vision !== false, (is) => set("vision", is ? undefined : false))));
  }
  const load = button(loaded ? "Load again with these settings" : "Use this model", () => useModel(model.id, { ...draft }), "main");
  load.disabled = about.locked || about.changing;
  const standard = button("All automatic", () => {
    panel.drafts[model.id] = {};
    showPane();
  }, "plain");
  const facts = [now?.backend, now?.quantization?.join(", "), now?.parameters ? `${(now.parameters / 1e9).toFixed(1)} billion parameters` : ""].filter(Boolean);
  return el("div", { className: "inside" }, facts.length ? el("p", { className: "quiet" }, facts.join("; ")) : null,
    ...(now?.warnings ?? []).map((warning) => el("p", { className: "quiet" }, warning)),
    ...lines, el("p", { className: "buttons" }, load, standard));
}

/** What can be set about loading the model in use, as far as it has all of the words. */
function loadLinesWith(words) {
  const { about } = panel;
  const model = about?.models.find(({ id }) => id === about.model);
  if (!model) return [];
  const form = loadForm(model, true);
  const lines = [...form.querySelectorAll(".line")].filter((node) => {
    const text = `model ${node.querySelector(".words").textContent}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
  return lines.length ? [el("h3", {}, `How ${model.name} is loaded`), ...lines, form.querySelector(".buttons")] : [];
}

async function useModel(id, choices) {
  if (jobs.size && !confirmed(`${jobs.size === 1 ? "The answer" : `The ${jobs.size} answers`} in the making will end. Use the button again to go on.`)) return;
  try {
    await answerOf(await send("POST", "v1/server", choices ? { model: id, choices } : { model: id }));
    server.ready = false;
    setState("Loading the model…", true);
    $("model").firstChild.textContent = shortName(id);
    showSend();
    if (panel.about) panel.about.changing = true;
    delete panel.drafts[id];
    panel.chosen = id;
    followServer();
  } catch (error) {
    offerNote(error.message);
  }
}

/** Ask once more before something that cannot be undone: the second use within 8 s counts. */
let asked = { text: "", at: 0 };
function confirmed(text) {
  if (asked.text === text && performance.now() - asked.at < 8000) {
    asked.text = "";
    return true;
  }
  asked = { text, at: performance.now() };
  offerNote(text);
  return false;
}

function downloadForm() {
  const { about } = panel;
  if (!about.models_folder) return [el("p", { className: "quiet" }, "This server has no folder for models.")];
  const name = el("input", { id: "get-name", type: "text", placeholder: "owner/name:Q4_K_M", autocomplete: "off", spellcheck: false });
  const get = button("Download", () => startDownload(name.value), "main");
  name.addEventListener("keydown", (event) => {
    if (event.key === "Enter") startDownload(name.value);
  });
  const free = about.catalog.map((entry) => el("li", {}, el("span", { className: "task" }, entry.name),
    el("span", { className: "quiet" }, `${gb(entry.bytes)}. ${entry.about}`), button("Download", () => startDownload(entry.id))));
  return [
    el("div", { id: "downloading", hidden: true }, el("p", {}), el("div", { className: "bar" }), button("Cancel", endDownload)),
    line("From Hugging Face", `The name or address of a repository with GGUF files. They are saved in ${about.models_folder}.`, el("div", { className: "pair" }, name, get), { wide: true }),
    free.length ? el("ul", { className: "catalog" }, ...free) : "",
  ];
}

function showDownload() {
  const place = $("downloading");
  const download = panel.about?.download;
  if (!place) return;
  place.hidden = !download;
  if (!download) return;
  const share = download.total ? (100 * download.done) / download.total : 0;
  place.children[0].textContent = download.error ? `${download.name}: ${download.error}`
    : download.model ? `${download.name} is downloaded.`
      : download.total ? `${download.name}: ${gb(download.done)} of ${gb(download.total)}` : `Looking for ${download.name}…`;
  place.children[0].className = download.error ? "problem" : "";
  place.children[1].style.setProperty("--done", `${download.model ? 100 : share}%`);
  place.children[2].textContent = download.model || download.error ? "Close" : "Cancel";
}

async function startDownload(model) {
  if (!model.trim()) return;
  try {
    await answerOf(await send("POST", "v1/server/download", { model }));
    await followServer();
    showPane();
    showDownload();
  } catch (error) {
    offerNote(error.message);
  }
}

async function endDownload() {
  await request("v1/server/download", { method: "DELETE" }).catch(() => {});
  if (panel.about) panel.about.download = null;
  showDownload();
}

/* ---------- Who answers searches ---------- */

function searchLines() {
  const search = panel.about?.search;
  if (!search) return [];
  const save = async (chosen) => {
    try {
      await answerOf(await send("POST", "v1/server", { search: chosen }));
      await followServer();
      await meetTools();
      showPane();
    } catch (error) {
      offerNote(error.message);
    }
  };
  const field = (id, type, hint, known, make) => {
    const node = el("input", { id, type, placeholder: hint, value: known ?? "", autocomplete: "off" });
    node.addEventListener("change", () => node.value.trim() && save(make(node.value.trim())));
    return node;
  };
  const by = panel.search ?? search.by;
  const nodes = [line("Searches are answered by", "Wikipedia needs no account. SearXNG is a search engine that you run yourself.",
    pick("search-by", { wikipedia: "Wikipedia", searxng: "SearXNG", brave: "Brave Search" }, by, (chosen) => {
      panel.search = chosen === "wikipedia" ? null : chosen;
      if (chosen === "wikipedia") save({ by: "wikipedia" });
      else showPane();
    }))];
  if (by === "searxng") nodes.push(line("Address of SearXNG", "", field("search-address", "url", "For example localhost:8888", search.address, (address) => ({ by, address }))));
  if (by === "brave") {
    nodes.push(line("Key for Brave Search", search.has_key ? "A key is saved. It is never shown again." : "It is saved on the computer that runs Loki.",
      field("search-key", "password", search.has_key ? "Saved" : "", "", (key) => ({ by, key }))));
  }
  return nodes;
}

/* ---------- Skills ---------- */

function skillsPane() {
  if (panel.skill) return skillForm(panel.skill);
  const place = el("ul", { className: "skills" }, el("li", { className: "quiet" }, "Reading the skills…"));
  request("v1/skills").then(answerOf).then(({ skills }) => {
    place.replaceChildren(...skills.map((skill) => {
      const isOff = settings.skillsOff?.includes(skill.name);
      const words = el("div", { className: "words" }, button(titleOf(skill.name), () => editSkill(skill), "name"),
        el("p", { className: "quiet" }, skill.description));
      const use = toggle(`skill-${skill.name}`, !isOff, (is) => {
        const others = (settings.skillsOff ?? []).filter((name) => name !== skill.name);
        settings.skillsOff = is ? others : [...others, skill.name];
        saveSettings();
      });
      use.setAttribute("aria-label", `Use the skill ${titleOf(skill.name)}`);
      return el("li", { className: "line" }, words, el("div", { className: "control" }, skill.yours ? el("span", { className: "quiet" }, "yours") : null, use));
    }));
  }).catch((error) => place.replaceChildren(el("li", { className: "problem" }, error.message)));
  return [el("p", { className: "buttons" }, button("Write a skill", () => editSkill({ name: "", description: "", body: "", yours: true }), "main")), place];
}

const titleOf = (name) => (name ? name[0].toUpperCase() + name.slice(1).replaceAll("-", " ") : "");

function editSkill(skill) {
  panel.skill = skill;
  showPane();
}

function skillForm(skill) {
  const isNew = !skill.name;
  const name = el("input", { id: "skill-name", type: "text", value: titleOf(skill.name), placeholder: "Meeting notes", disabled: !isNew });
  const about = el("input", { id: "skill-about", type: "text", value: skill.description, placeholder: "Write the minutes of a meeting from notes", dir: "auto" });
  const body = el("textarea", { id: "skill-body", rows: 16, value: skill.body, dir: "auto", placeholder: "Step by step, what the model has to do and to look out for." });
  const back = () => editSkill(null);
  const call = async (method) => {
    const file = (skill.name || name.value).trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    try {
      const path = `v1/skills/${encodeURIComponent(file || "-")}`;
      await answerOf(await (method === "PUT" ? send("PUT", path, { description: about.value, body: body.value }) : request(path, { method })));
      await meetTools();
      back();
    } catch (error) {
      offerNote(error.message);
    }
  };
  return [
    line("Name", isNew ? "" : skill.yours ? "" : "This skill comes with Loki. If you save it, your version is used in its place.", name),
    line("When to use it", "One sentence. The model chooses the skill by it.", about, { wide: true }),
    line("Instructions", "", body, { wide: true }),
    el("p", { className: "buttons" }, button("Save skill", () => call("PUT"), "main"), button("Back", back, "plain"),
      skill.yours && !isNew ? button("Delete skill", () => confirmed("The skill will be deleted. Use the button again to go on.") && call("DELETE"), "plain") : null),
  ];
}

/* ---------- Memory ---------- */

const daysAgo = (at) => {
  const days = Math.floor((new Date().setHours(0, 0, 0, 0) - 1000 * at) / DAY) + 1;
  return days <= 0 ? "today" : days === 1 ? "yesterday" : `${days} days ago`;
};

function memoryPane() {
  const place = el("div", {}, el("p", { className: "quiet" }, "Reading the memory…"));
  const show = () => request("v1/memory", { cache: "no-store" }).then(answerOf)
    .then(({ memories }) => place.replaceChildren(...(memories.length ? memories.flatMap((memory) => memoryNodes(memory, show))
      : [el("p", { className: "quiet" }, "This server has no folder where it could keep something.")])))
    .catch((error) => place.replaceChildren(el("p", { className: "problem" }, error.message)));
  show();
  return [place];
}

/** One memory: a box for a new note, the notes, and what was asked and changed in a workspace. */
function memoryNodes({ name, folder, count, entries }, show) {
  const call = async (method, path, body) => {
    try {
      const options = body ? { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : { method };
      await answerOf(await request(`v1/memory/${name}${path}`, options));
      await show();
    } catch (error) {
      offerNote(error.message);
    }
  };
  const row = (entry, words, more) => {
    const forget = button("Forget", () => call("DELETE", `/${entry.id}`));
    forget.setAttribute("aria-label", `Forget: ${words.slice(0, 60)}`);
    return el("li", {}, el("div", {}, el("p", { dir: "auto" }, words), el("p", { className: "quiet" }, more)), forget);
  };
  const of = (kind) => entries.filter((entry) => entry.kind === kind);
  const text = el("input", { type: "text", id: `note-${name}`, dir: "auto", placeholder: folder ? "Tests run with: make check" : "I write in Hindi and like short answers" });
  const add = () => text.value.trim() && call("POST", "", { text: text.value });
  text.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.isComposing) add();
  });
  const list = (rows, nothing) => rows.length ? el("ul", { className: "entries" }, ...rows) : el("p", { className: "quiet" }, nothing);
  const folded = (title, rows) => rows.length
    ? el("details", { className: "entries-of" }, el("summary", {}, `${title} (${rows.length})`), el("ul", { className: "entries" }, ...rows)) : "";
  const did = { new: "New file", gone: "Deleted", changed: "Changed" };
  const names = (label, list) => (list?.length ? `${label} ${list.join(", ")}` : "");
  return [
    el("h3", {}, folder ? `Project ${folder.split(/[\\/]/).filter(Boolean).at(-1)}` : "All chats"),
    line(folder ? "A note about this project" : "A note for all chats", folder ? "Chats in this workspace and coding tools that Loki has started get it."
      : "The model also notes by itself what you tell it about you and your wishes.",
    el("div", { className: "pair" }, text, button("Keep note", add)), { wide: true }),
    list(of("note").map((note) => row(note, note.text, daysAgo(note.at))), "No notes yet."),
    folded("What was asked", of("task").map((task) => row(task, task.asked, [daysAgo(task.at), task.answer].filter(Boolean).join(": ")))),
    folded("What was changed", of("change").map((change) => row(change, `${did[change.how] ?? change.how}: ${change.path}`,
      [daysAgo(change.at), names("added", change.added), names("changed", change.altered), names("removed", change.removed), change.why && `for: ${change.why}`].filter(Boolean).join("; ")))),
    count ? el("p", { className: "buttons" }, button(folder ? "Forget all about this project" : "Forget all notes", () =>
      confirmed("This cannot be undone. Use the button again to go on.") && call("DELETE", ""), "plain")) : "",
  ];
}

/* ---------- Server, data and keys ---------- */

function serverPane() {
  const { about } = panel;
  const key = el("input", { id: "set-key", type: "password", autocomplete: "off", value: settings.key ?? "", placeholder: "Only if the server asks for one" });
  key.addEventListener("change", async () => {
    settings.key = key.value.trim() || undefined;
    saveSettings();
    server.ready = false;
    await checkServer();
    followServer();
  });
  const nodes = [line("API key", "Of the server that this page belongs to.", key)];
  const address = new URL("v1", location.href).href;
  nodes.push(line("Address for other programs", "Programs for OpenAI or Anthropic can use the model there.",
    el("div", { className: "pair" }, el("code", {}, address), copyButton(() => address))));
  if (!about) return nodes;
  const { now, parked, memory } = about;
  const facts = [
    ["Version", about.version],
    ["Model", now ? `${server.name}, ${now.architecture}` : "none"],
    ["Runs on", now?.backend],
    ["Memory of a chat", now ? `${now.context.toLocaleString()} tokens, ${now.kv_type}` : ""],
    ["Answers at the same moment", now?.slots],
    ["Agents at work", about.agents],
    ["Requests that wait", about.waiting],
    ["Chats kept in main memory", parked ? `${parked.conversations}, ${gb(parked.bytes)} of ${gb(parked.limit_bytes)}; ${parked.returned} went on from there` : ""],
    ["Kept on the disk", parked?.disk_limit_bytes ? `${gb(parked.disk_bytes)} of ${gb(parked.disk_limit_bytes)}` : ""],
    ["Main memory", `${gb(memory.free)} free of ${gb(memory.total)}`],
    ["Graphics processors", about.gpus.join(", ")],
  ].filter(([, fact]) => fact !== undefined && fact !== "" && fact !== null);
  nodes.push(el("dl", { className: "facts" }, ...facts.flatMap(([name, fact]) => [el("dt", {}, name), el("dd", {}, String(fact))])));
  if (parked?.disk_bytes || parked?.bytes) {
    nodes.push(line("What was read and kept", "Chats, files and instructions that the model does not have to read again. Without it the next answers take longer once.",
      button("Clear", async () => {
        try {
          await answerOf(await request("v1/cache/clear", { method: "POST" }));
          offerNote("Cleared.");
          followServer();
        } catch (error) {
          offerNote(error.message);
        }
      })));
  }
  return nodes;
}

function dataPane() {
  const file = el("input", { type: "file", accept: ".json,application/json", hidden: true });
  file.addEventListener("change", async () => {
    try {
      const count = await importAll(file.files[0]);
      offerNote(count === 1 ? "One chat was added." : `${count} chats were added.`);
    } catch (error) {
      offerNote(error.message);
    }
    file.value = "";
  });
  const removeAll = () => {
    if (!confirmed(`All ${chats.length} chats and their files will be deleted for good. Use the button again to go on.`)) return;
    for (const chat of chats) {
      stop(chat);
      forget(chat);
    }
    chats = [];
    openChat(null);
  };
  return [
    line("Save everything to a file", `${chats.length} chats and the settings, without the API key.`, button("Export", exportAll)),
    line("Take over such a file", "Chats that are here already stay as they are.", el("div", {}, button("Import", () => file.click()), file)),
    line("Settings", "Everything on this page as it was in the beginning. Chats stay.", button("Reset all settings", () => {
      if (!confirmed("All settings of this page will be reset. Use the button again to go on.")) return;
      const { key } = settings;
      settings = key ? { key } : {};
      saveSettings();
      applySettings();
      showPane();
    })),
    line("Chats", "", button("Delete all chats", removeAll)),
  ];
}

const KEYS = [
  ["Find a chat, command, model or setting", "Ctrl K"], ["New chat", "Alt N"], ["Agents", "Alt A"], ["Settings", "Ctrl ,"],
  ["Hide or show the list of chats", "Ctrl B"], ["Stop the answer, or close what is open", "Esc"],
  ["Change the last message, in an empty box", "↑"], ["A new line in the message", "Shift Enter"],
];
const keysPane = () => [el("dl", { className: "facts" }, ...KEYS.flatMap(([what, keys]) =>
  [el("dt", {}, what), el("dd", {}, ...keys.split(" ").map((key) => el("kbd", {}, key)))]))];

$("find-setting").addEventListener("input", () => showPane());
$("close-settings").addEventListener("click", () => $("settings").close());
$("settings").addEventListener("click", (event) => {
  if (event.target === $("settings")) $("settings").close();
});

/* ---------- All commands in one box ---------- */

const palette = { items: [], shown: [], at: 0 };

/** What can be done, for the words that were typed. `scope` shows one kind only. */
function commands(scope) {
  const list = [
    { kind: "Do", name: "New chat", hint: "Alt N", act: () => openChat(null) },
    { kind: "Do", name: "Start many agents", hint: "Alt A", act: () => openBoard() },
    ...jobs.size ? [{ kind: "Do", name: "Stop all answers in the making", act: () => [...jobs.keys()].forEach(stop) }] : [],
    ...Object.entries(SECTIONS).map(([name, [title]]) => ({ kind: "Settings", name: title, act: () => openSettings(name) })),
    ...(panel.about?.models ?? []).map((model) => ({
      kind: "Model", name: model.name, hint: model.id === panel.about.model ? "answers now" : gb(model.bytes),
      act: () => (model.id === panel.about.model ? openSettings("model") : useModel(model.id)),
    })),
    ...server.skills.map(({ name, description }) => ({ kind: "Skill", name: titleOf(name), hint: description, act: () => {
      if (!$("board").hidden) openChat(null);
      chooseSkill(name);
    } })),
    ...OPTIONS.map((option) => option.kind === "switch"
      ? { kind: "Setting", name: option.label, hint: value(option.key) ? "on" : "off", act: () => {
        if (!value(option.key)) option.needs?.();
        choose(option.key, !value(option.key));
        offerNote(`${option.label}: ${value(option.key) ? "on" : "off"}`);
      } }
      : { kind: "Setting", name: option.label, act: () => openSettings(option.section, option.key) }),
    ...groups().map((group) => ({ kind: "Agents", name: group.name, hint: `${group.chats.length} agents`, act: () => openBoard(group.id) })),
    ...chats.filter((chat) => !chat.group).map((chat) => ({ kind: "Chat", name: chat.title, chat, act: () => openChat(chat) })),
  ];
  return scope ? list.filter((item) => item.kind === scope) : list;
}

function openPalette(scope = "") {
  palette.items = commands(scope);
  palette.scope = scope;
  $("command").value = "";
  $("command").placeholder = scope === "Model" ? "Which model shall answer?" : "Find a chat, command, model or setting";
  if (!$("palette").open) $("palette").showModal();
  showCommands();
  if (!panel.about || scope === "Model") {
    followServer().then(() => {
      palette.items = commands(scope);
      if ($("palette").open) showCommands();
    });
  }
}

/** Where a chat has all of the words, in short, or nothing. */
function findInside(chat, words) {
  for (const { question, messages } of chat.turns) {
    for (const text of [question.text, ...messages.filter((message) => message.role === "assistant").map((message) => message.content)]) {
      const line = String(text ?? "").replace(/[*`#|]+/g, " ").replace(/\s+/g, " ");
      const small = line.toLowerCase();
      if (!words.every((word) => small.includes(word))) continue;
      const at = Math.max(0, small.indexOf(words[0]) - 24);
      return `${at ? "…" : ""}${line.slice(at, at + 70)}`;
    }
  }
  return "";
}

function showCommands() {
  const words = $("command").value.toLowerCase().split(/\s+/).filter(Boolean);
  const named = palette.items.filter((item) => words.every((word) => `${item.kind} ${item.name}`.toLowerCase().includes(word)));
  const inside = words.join("").length < 3 ? [] : palette.items.filter((item) => item.chat && !named.includes(item)).map((item) => ({ ...item, hint: findInside(item.chat, words) })).filter((item) => item.hint);
  const found = [...named, ...inside];
  // Without words: what can be done, and the last chats.
  const idle = !words.length && !palette.scope;
  palette.shown = (idle ? [...found.filter((item) => item.kind === "Do"), ...found.filter((item) => ["Chat", "Agents"].includes(item.kind)).slice(0, 6), ...found.filter((item) => item.kind === "Model")] : found).slice(0, 60);
  palette.at = 0;
  $("commands").replaceChildren(...palette.shown.map((item, i) => {
    const node = el("li", { id: `command-${i}`, onclick: () => runCommand(i) }, el("span", { className: "kind" }, item.kind),
      el("span", { className: "task", dir: "auto" }, item.name), el("span", { className: "quiet" }, item.hint ?? ""));
    node.setAttribute("role", "option");
    return node;
  }), palette.shown.length ? "" : el("li", { className: "quiet" }, "Nothing has these words."));
  markCommand();
}

function markCommand() {
  [...$("commands").children].forEach((node, i) => node.setAttribute("aria-selected", String(i === palette.at)));
  $("command").setAttribute("aria-activedescendant", palette.shown.length ? `command-${palette.at}` : "");
  $("commands").children[palette.at]?.scrollIntoView({ block: "nearest" });
}

function runCommand(i) {
  const item = palette.shown[i];
  $("palette").close();
  item?.act();
}

$("command").addEventListener("input", showCommands);
$("command").addEventListener("keydown", (event) => {
  const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
  if (step && palette.shown.length) {
    event.preventDefault();
    palette.at = (palette.at + step + palette.shown.length) % palette.shown.length;
    markCommand();
  } else if (event.key === "Enter" && !event.isComposing) {
    event.preventDefault();
    runCommand(palette.at);
  }
});
$("palette").addEventListener("click", (event) => {
  if (event.target === $("palette")) $("palette").close();
});
