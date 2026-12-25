"use strict";

/* Files of a chat, the panel that shows them, and the two tools that run in the browser:
   show_page and make_image. Whatever a model wrote runs in the frame of preview.html,
   which has no origin and no network. */

const TYPES = {
  png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", gif: "image/gif",
  svg: "image/svg+xml", webm: "video/webm", mp4: "video/mp4", mp3: "audio/mpeg", wav: "audio/wav",
};
const ending = (path) => path.split(".").pop().toLowerCase();
const isPage = (path) => ["html", "htm", "svg"].includes(ending(path));
const isPicture = (path) => ["png", "jpg", "jpeg", "webp", "gif"].includes(ending(path));
const isVideo = (path) => ["webm", "mp4"].includes(ending(path));
const isAudio = (path) => ["mp3", "wav"].includes(ending(path));
const isBinary = (path) => isPicture(path) || isVideo(path) || isAudio(path) || ["pdf", "docx", "xlsx", "pptx", "zip"].includes(ending(path));

/* ---------- Files on the server ---------- */

const fileUrl = (chat, path) =>
  `v1/agent/files/${chat.id}/${path.split("/").map(encodeURIComponent).join("/")}`;

async function readFile(chat, path) {
  const response = await request(fileUrl(chat, path), { cache: "no-store" });
  if (!response.ok) throw new Error(await errorText(response));
  return new Blob([await response.arrayBuffer()], { type: TYPES[ending(path)] ?? "text/plain" });
}

/** Save a file; answers with the name it got, and the names of the texts read from it. */
async function saveFile(chat, path, body, replace = false) {
  const response = await request(`${fileUrl(chat, path)}${replace ? "?replace=true" : ""}`, { method: "PUT", body });
  if (!response.ok) throw new Error(await errorText(response));
  return response.json();
}

async function listFiles(chat) {
  const response = await request(`v1/agent/files/${chat.id}`, { cache: "no-store" });
  return response.ok ? (await response.json()).files : [];
}

const asDataUrl = (blob) => new Promise((done, failed) => {
  const reader = new FileReader();
  reader.onload = () => done(reader.result);
  reader.onerror = () => failed(reader.error);
  reader.readAsDataURL(blob);
});

/** Give `node` a file as its source once it has arrived. */
function showSource(node, chat, path) {
  readFile(chat, path).then((blob) => {
    node.src = URL.createObjectURL(blob);
    node.onload = node.onloadeddata = () => URL.revokeObjectURL(node.src);
  }).catch(() => node.replaceWith(el("p", { className: "quiet" }, `${path} is not there any more.`)));
  return node;
}

async function download(chat, path) {
  try {
    const url = URL.createObjectURL(await readFile(chat, path));
    el("a", { href: url, download: path.split("/").pop() }).click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch (error) {
    offerNote(error.message);
  }
}

/* ---------- The frame for pages and drawings ---------- */

/** Give a job to a new frame inside `place` and wait for its answer. */
function runInFrame(place, job, { width, patience }) {
  const frame = el("iframe", { src: "preview.html", title: "Preview" });
  frame.setAttribute("sandbox", "allow-scripts allow-forms allow-pointer-lock");
  place.replaceChildren(frame);
  frame.wide = width;
  frame.fit = () => {
    const room = place.clientWidth;
    const wide = frame.wide || room;
    const scale = Math.min(1, room / wide);
    frame.style.width = `${wide}px`;
    frame.style.height = `${place.clientHeight / scale}px`;
    frame.style.transform = `scale(${scale})`;
    frame.style.marginLeft = `${Math.max(0, (room - wide) / 2)}px`;
  };
  frame.fit();
  return new Promise((done) => {
    const channel = new MessageChannel();
    const late = setTimeout(() => {
      done({ errors: ["No answer: the script does not come to an end. Look for an endless loop."] });
      frame.remove();
    }, patience);
    channel.port1.onmessage = (event) => {
      clearTimeout(late);
      done(event.data);
    };
    frame.onload = () => {
      frame.onload = null;
      frame.contentWindow.postMessage(job, "*", [channel.port2]);
    };
  });
}

/** A drawing on a page: in its own size, or smaller if there is less room. */
function drawingPage(text) {
  const page = new DOMParser().parseFromString(text, "text/html");
  const drawing = page.querySelector("svg");
  const [width, height] = ["width", "height"].map((name) => parseFloat(drawing?.getAttribute(name)));
  if (width && height && !drawing.hasAttribute("viewBox")) drawing.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const style = "body{display:grid;align-content:center;min-height:100vh;margin:0}body>svg{display:block;max-width:100%;height:auto;margin:0 auto}";
  return `<!doctype html><style>${style}</style>${page.body.innerHTML}`;
}

/** A page with the styles, scripts and pictures of its folder inside it. */
async function wholePage(chat, path) {
  const text = await (await readFile(chat, path)).text();
  if (ending(path) === "svg") return drawingPage(text);
  const page = new DOMParser().parseFromString(text, "text/html");
  const folder = path.includes("/") ? path.slice(0, path.lastIndexOf("/") + 1) : "";
  const inner = (address) => {
    if (!address || /^([a-z][a-z0-9+.-]*:|\/\/|#)/i.test(address)) return null;
    const parts = [];
    for (const part of `${address.startsWith("/") ? "" : folder}${address.split(/[?#]/)[0]}`.split("/")) {
      if (part === "..") parts.pop();
      else if (part && part !== ".") parts.push(part);
    }
    return parts.join("/");
  };
  let changed = false;
  const replace = async (node, name, make) => {
    const file = inner(node.getAttribute(name));
    if (!file) return;
    try {
      await make(await readFile(chat, file));
      changed = true;
    } catch {
      /* The page then reports that the file is missing. */
    }
  };
  for (const node of page.querySelectorAll("link[rel~=stylesheet][href]")) {
    await replace(node, "href", async (blob) => {
      const style = page.createElement("style");
      style.textContent = await blob.text();
      node.replaceWith(style);
    });
  }
  for (const node of page.querySelectorAll("script[src]")) {
    await replace(node, "src", async (blob) => {
      node.textContent = (await blob.text()).replace(/<\/script/gi, "<\\/script");
      node.removeAttribute("src");
      // Scripts of a file with defer ran after the page; those inside it do not wait.
      if (node.defer) page.body.append(node);
    });
  }
  for (const node of page.querySelectorAll("img[src], source[src], video[src], audio[src]")) {
    await replace(node, "src", async (blob) => node.setAttribute("src", await asDataUrl(blob)));
  }
  return changed ? `<!doctype html>${page.documentElement.outerHTML}` : text;
}

/* ---------- The panel ---------- */

const desk = { chat: null, path: "", source: false, width: 0, run: 0 };

/** Whether the user is looking at this chat, so that its files may take the panel. */
const isOpen = (chat) => chat === current && $("board").hidden;

/** Work of other chats runs behind the page. */
function backstage() {
  const place = el("div");
  $("backstage").append(place);
  return place;
}

function closeDesk() {
  desk.run++;
  desk.path = "";
  document.body.classList.remove("desk-open");
  widenDesk(false);
  $("desk").hidden = true;
  $("stage").replaceChildren();
}

async function openDesk(chat, path, { source = false, width = 0 } = {}) {
  Object.assign(desk, { chat, path, source, width });
  $("desk").hidden = false;
  document.body.classList.add("desk-open");
  showDeskHead();
  return showStage();
}

async function showDeskHead() {
  const { chat, path } = desk;
  const pick = $("desk-file");
  const files = (await listFiles(chat)).map((file) => file.path);
  if (desk.chat !== chat || desk.path !== path) return;
  if (path && !files.includes(path)) files.unshift(path);
  pick.replaceChildren(...files.slice(0, 500).map((name) => el("option", { value: name }, name)));
  pick.value = path;
  $("desk-ways").hidden = !isPage(path);
  $("desk-page").setAttribute("aria-pressed", String(!desk.source));
  $("desk-source").setAttribute("aria-pressed", String(desk.source));
  $("desk-copy").hidden = isBinary(path) || (isPage(path) && !desk.source);
  $("desk-again").hidden = !isPage(path) || desk.source;
  $("desk-width").hidden = !isPage(path) || desk.source;
  $("desk-width").value = String([0, 390, 1200].includes(desk.width) ? desk.width : 0);
}

/** The panel over the whole window, and back. */
function widenDesk(wide) {
  document.body.classList.toggle("desk-wide", wide);
  $("desk-wide").setAttribute("aria-pressed", String(wide));
  $("desk-wide").title = wide ? "Show the chat again" : "Use the whole window";
}

/** Show the file, and tell what a page reports about itself. */
async function showStage(wantsPicture = false) {
  const { chat, path, source, width } = desk;
  const run = ++desk.run;
  const stage = $("stage");
  stage.className = isPage(path) && !source ? "page" : "";
  try {
    if (isPage(path) && !source) {
      const html = await wholePage(chat, path);
      if (run !== desk.run) return { errors: ["Another file was opened meanwhile."] };
      return await runInFrame(stage, { kind: "page", html, wantsPicture }, { width, patience: 15000 });
    }
    if (isPicture(path)) stage.replaceChildren(showSource(el("img", { alt: path }), chat, path));
    else if (isVideo(path)) stage.replaceChildren(showSource(el("video", { controls: true, loop: true }), chat, path));
    else if (isAudio(path)) stage.replaceChildren(showSource(el("audio", { controls: true }), chat, path));
    else if (isBinary(path)) stage.replaceChildren(el("p", { className: "quiet" }, "This kind of file cannot be shown here. Download it to open it."));
    else {
      const text = await (await readFile(chat, path)).text();
      if (run !== desk.run) return null;
      const shown = text.length > 400000 ? `${text.slice(0, 400000)}\n…` : text;
      stage.replaceChildren(el("pre", { tabIndex: 0 }, el("code", {}, ...colored(shown, ending(path)))));
    }
  } catch (error) {
    if (run === desk.run) stage.replaceChildren(el("p", { className: "problem" }, error.message));
    return { errors: [error.message] };
  }
  return null;
}

/* ---------- Tools that run here ---------- */

/** Make a call of the model; answers with the messages for it. */
async function runHere(chat, call) {
  const make = call.name === "show_page" ? toolShowPage : toolMakeImage;
  let result;
  try {
    result = await make(chat, call.arguments);
  } catch (error) {
    result = { ok: false, text: error.message };
  }
  const message = { role: "tool", tool_call_id: call.id, name: call.name, content: result.text };
  if (!result.ok) message.failed = true;
  if (result.saved) message.saved = result.saved;
  const messages = [message];
  if (result.picture && server.vision) {
    messages.push({ role: "user", note: true, content: [
      { type: "image_url", image_url: { url: result.picture } },
      { type: "text", text: `[Picture from ${call.name}]` },
    ] });
  }
  return messages;
}

async function toolShowPage(chat, { path, width, test }) {
  if (isPicture(path)) {
    const picture = await asDataUrl(await readFile(chat, path));
    if (isOpen(chat)) openDesk(chat, path);
    return { ok: true, text: `The user sees ${path}.`, picture };
  }
  if (!isPage(path)) return { ok: false, text: "show_page shows HTML files and pictures only." };
  const window = Math.min(Math.max(Number(width) || 1200, 320), 1920);
  if (test || !isOpen(chat)) {
    // The user gets the page as it begins, not as the test leaves it.
    if (isOpen(chat)) openDesk(chat, path);
    const place = backstage();
    const job = { kind: "page", html: await wholePage(chat, path), wantsPicture: server.vision, test };
    const result = await runInFrame(place, job, { width: window, patience: 24000 });
    place.remove();
    return toldOfPage(path, window, result);
  }
  Object.assign(desk, { chat, path, source: false, width: window });
  $("desk").hidden = false;
  document.body.classList.add("desk-open");
  showDeskHead();
  const result = await showStage(server.vision);
  // For the user the page fills the panel again.
  desk.width = 0;
  showDeskHead();
  const frame = $("stage").firstElementChild;
  if (frame?.fit) {
    frame.wide = 0;
    frame.fit();
  }
  return toldOfPage(path, window, result);
}

/** What a page has reported, for the model. */
function toldOfPage(path, window, result) {
  const errors = result?.errors ?? [];
  const layout = result?.layout ?? [];
  const tested = result?.tested;
  const lines = [`The user sees ${path} in a window ${window}px wide.`];
  if (tested) lines.push(tested.lines.length ? "Your test printed:" : "Your test ran and printed nothing. Print what the page shows, to know that it is right.", ...tested.lines);
  if (errors.length) lines.push("Errors:", ...errors.map((text) => `- ${text}`));
  if (layout.length) lines.push("Layout:", ...layout.map((text) => `- ${text}`));
  if (!errors.length && !layout.length) lines.push("No errors, and the layout check found nothing.");
  return { ok: !errors.length && !tested?.failed, text: lines.join("\n"), picture: result?.picture };
}

async function toolMakeImage(chat, { path, width, height, code, inputs, seconds }) {
  const size = (value) => Math.min(Math.max(Math.round(Number(value) || 0), 1), 4096);
  const video = Number(seconds) > 0;
  let name = path.replace(/^\/+/, "");
  if (video && !isVideo(name)) name = `${name.replace(/\.\w+$/, "")}.webm`;
  if (!video && !isPicture(name)) name = `${name.replace(/\.\w+$/, "")}.png`;
  const pictures = [];
  for (const input of inputs ?? []) pictures.push(await asDataUrl(await readFile(chat, input)));
  const open = isOpen(chat);
  let place = $("stage");
  if (open) {
    Object.assign(desk, { chat, path: name, source: false, width: 0 });
    desk.run++;
    $("desk").hidden = false;
    document.body.classList.add("desk-open");
    place.className = "page";
  } else {
    place = backstage();
  }
  const length = Math.min(Number(seconds) || 0, 20);
  const kind = TYPES[ending(name)];
  const job = {
    kind: "image", code, width: size(width), height: size(height), inputs: pictures, seconds: length,
    type: ["image/jpeg", "image/webp"].includes(kind) ? kind : "image/png",
  };
  const result = await runInFrame(place, job, { width: 0, patience: 30000 + length * 1500 });
  if (!open) place.remove();
  if (result.errors?.length) return { ok: false, text: `The program failed:\n- ${result.errors.join("\n- ")}` };
  const saved = await saveFile(chat, name, new Blob([result.bytes], { type: result.type }), true);
  if (open && isOpen(chat)) await openDesk(chat, saved.path);
  const what = video ? `a video of ${length} seconds` : "a picture";
  const lines = [`Saved ${saved.path}, ${what} with ${job.width} × ${job.height} pixels. The user sees it.`, ...result.notes];
  if (saved.path !== name) lines.push(`There was a ${name} already, so the name of the new one is ${saved.path}.`);
  return { ok: true, text: lines.join("\n"), picture: result.picture, saved: saved.path };
}

/* ---------- Its buttons ---------- */

$("desk-file").addEventListener("change", () => openDesk(desk.chat, $("desk-file").value));
$("desk-page").addEventListener("click", () => openDesk(desk.chat, desk.path));
$("desk-source").addEventListener("click", () => openDesk(desk.chat, desk.path, { source: true }));
$("desk-again").addEventListener("click", () => showStage());
$("desk-wide").addEventListener("click", () => widenDesk(!document.body.classList.contains("desk-wide")));
$("desk-copy").addEventListener("click", async () => {
  try {
    const copied = await copy(await (await readFile(desk.chat, desk.path)).text());
    offerNote(copied ? "Copied." : "Copying failed.");
  } catch (error) {
    offerNote(error.message);
  }
});
$("desk-width").addEventListener("change", () => openDesk(desk.chat, desk.path, { width: Number($("desk-width").value) }));
$("desk-save").addEventListener("click", () => download(desk.chat, desk.path));
$("desk-close").addEventListener("click", closeDesk);

/* The line between chat and panel can be moved. */
$("desk-edge").addEventListener("pointerdown", (event) => {
  const edge = $("desk-edge");
  edge.setPointerCapture(event.pointerId);
  document.body.classList.add("sizing");
  const move = ({ clientX }) => {
    const share = Math.min(75, Math.max(25, 100 * (1 - clientX / innerWidth)));
    document.documentElement.style.setProperty("--desk", `${share.toFixed(1)}%`);
  };
  edge.addEventListener("pointermove", move);
  edge.addEventListener("lostpointercapture", () => {
    edge.removeEventListener("pointermove", move);
    document.body.classList.remove("sizing");
  }, { once: true });
});
$("desk-edge").addEventListener("keydown", (event) => {
  const step = { ArrowLeft: 4, ArrowRight: -4 }[event.key];
  if (!step) return;
  const now = (100 * $("desk").clientWidth) / innerWidth;
  document.documentElement.style.setProperty("--desk", `${Math.min(75, Math.max(25, now + step)).toFixed(1)}%`);
});
new ResizeObserver(() => $("stage").firstElementChild?.fit?.()).observe($("stage"));
