"use strict";

const $ = (id) => document.getElementById(id);

/** Build an element: el("p", {className: "quiet"}, "text", childNode). */
function el(tag, props, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

function button(label, onclick, className = "") {
  return el("button", { type: "button", className, onclick }, label);
}

/** A drawing of index.html. */
function icon(name) {
  const space = "http://www.w3.org/2000/svg";
  const node = document.createElementNS(space, "svg");
  node.setAttribute("class", "icon");
  node.setAttribute("viewBox", "0 0 20 20");
  node.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(space, "use");
  use.setAttribute("href", `#i-${name}`);
  node.append(use);
  return node;
}

/** A button that is only a drawing; what it does is said to those who point at it or cannot see it. */
function iconButton(name, label, onclick, className = "") {
  const node = button("", onclick, `round ${className}`.trim());
  node.append(icon(name));
  node.title = label;
  node.setAttribute("aria-label", label);
  return node;
}

function copyButton(text, label = "Copy") {
  const node = button(label, async () => {
    const copied = await copy(text());
    node.textContent = copied ? "Copied" : "Copying failed";
    setTimeout(() => (node.textContent = label), 1500);
  });
  return node;
}

/** The same as a drawing, which becomes a check mark for a moment. */
function copyIcon(text, label) {
  const node = iconButton("copy", label, async () => {
    const copied = await copy(text());
    node.replaceChildren(icon(copied ? "check" : "close"));
    node.title = copied ? "Copied" : "Copying failed";
    setTimeout(() => {
      node.replaceChildren(icon("copy"));
      node.title = label;
    }, 1500);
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

/* ---------- Markdown, built as nodes: text from the model never becomes HTML ---------- */

const FENCE = /^(\s*)(`{3,}|~{3,})\s*([^\s`]*)/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(\s+|$)/;
const HEADING = /^#{1,6}\s+/;
const RULE = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/;
const FORMULA = /^\s*(?:\$\$|\\\[)/;
const FORMULA_END = /(?:\$\$|\\\])\s*$/;
const DIVIDER = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

/** A formula of its own begins here: nothing but it stands on its lines. */
const isFormulaStart = (line) => FORMULA.test(line) && !/(?:\$\$|\\\])\s*\S/.test(line.replace(FORMULA, ""));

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
    } else if (isFormulaStart(line)) {
      const alone = FORMULA_END.test(line.replace(FORMULA, "")) && line.trim().length > 3;
      while (!alone && end < lines.length && !FORMULA_END.test(lines[end])) end++;
      take(alone ? end : Math.min(end + 1, lines.length));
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
        end < lines.length && lines[end].trim() && !FENCE.test(lines[end]) && !HEADING.test(lines[end]) && !isFormulaStart(lines[end]) &&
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
  if (FORMULA.test(source) && FORMULA_END.test(source.replace(FORMULA, ""))) {
    return el("div", { className: "formula", tabIndex: 0 }, formula(source.replace(FORMULA, "").replace(FORMULA_END, "").trim(), true));
  }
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
    el("pre", { tabIndex: 0 }, el("code", {}, ...colored(code, fence[3] ?? ""))));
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

const AMOUNT = /^[~≈<>≤≥±+−–-]?\s?[€$£¥₹]?\s?\d[\d.,\s'’]*\s?(?:[%‰€$£¥₹°×x]|[A-Za-zµ°]{1,4}(?:\/[A-Za-z]{1,3})?[²³]?)?$|^[–—-]$/;

function table(lines) {
  const cells = (line) =>
    line.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((cell) => cell.trim().replaceAll("\\|", "|"));
  // Numbers stand below each other, whether or not the model has thought of it.
  const [marks, body] = [cells(lines[1]), lines.slice(2).map(cells)];
  const isNumber = marks.map((mark, i) => (/-:$/.test(mark) && !mark.startsWith(":"))
    || (body.some((row) => row[i]) && body.every((row) => !row[i] || AMOUNT.test(row[i].replaceAll("**", "")))));
  const row = (tag, line) => el("tr", {}, ...cells(line).map((cell, i) => el(tag, { dir: "auto", className: isNumber[i] ? "number" : "" }, ...inline(cell))));
  return el("div", { className: "table" },
    el("table", {},
      el("thead", {}, row("th", lines[0])),
      el("tbody", {}, ...lines.slice(2).map((line) => row("td", line)))));
}

const INLINE = new RegExp([
  /\\\(([^]+?)\\\)/, // 1 formula
  /\$\$([^$]+?)\$\$/, // 2 formula
  // A sum of money is no formula: "$5 and $10" has a space or a digit where one ends.
  /(?<![\w$\\])\$(?=[^\s$])([^$\n]*?[^\s$\\])\$(?![\w$])/, // 3 formula
  /\\([\\`*_{}[\]()#+\-.!|~>$])/, // 4 escaped character
  /(?<ticks>`+)([^]*?[^`])\k<ticks>(?!`)/, // 5, 6 code
  /\*\*(?=\S)([^]*?\S)\*\*/, // 7 bold
  /(?<![\w])__(?=\S)([^]*?\S)__(?![\w])/, // 8 bold
  /(?<![\w*])\*(?=[^\s*])([^*]*?[^\s*])\*(?![\w*])/, // 9 italic
  /(?<![\w])_(?=[^\s_])([^_]*?[^\s_])_(?![\w])/, // 10 italic
  /~~(?=\S)([^]*?\S)~~/, // 11 struck out
  /!?\[([^\]]*)\]\(\s*<?((?:[^\s()<>]|\([^\s()]*\))+)>?(?:\s+"[^"]*")?\s*\)/, // 12, 13 link or image
  /(https?:\/\/[^\s<>"'`)\]]*[^\s<>"'`)\].,;:!?])/, // 14 bare address
].map((part) => part.source).join("|"), "g");

function inline(text) {
  const out = [];
  let last = 0;
  for (const match of text.matchAll(INLINE)) {
    out.push(...plain(text.slice(last, match.index)));
    last = match.index + match[0].length;
    const [whole, tex, tex2, tex3, escaped, , code, bold, bold2, italic, italic2, struck, label, target, address] = match;
    if (tex ?? tex2 ?? tex3) out.push(formula(tex ?? tex2 ?? tex3));
    else if (escaped !== undefined) out.push(escaped);
    else if (code !== undefined) out.push(el("code", {}, code.replace(/^ (.*) $/, "$1")));
    else if (bold ?? bold2) out.push(el("strong", {}, ...inline(bold ?? bold2)));
    else if (italic ?? italic2) out.push(el("em", {}, ...inline(italic ?? italic2)));
    else if (struck !== undefined) out.push(el("s", {}, ...inline(struck)));
    else out.push(link(address ?? target, address ?? (label || target), whole));
  }
  out.push(...plain(text.slice(last)));
  return out;
}

/** A number like 5 136, which must not be divided between two lines. */
const GROUPED = /(?<![\d.,])\d{1,3}(?: \d{3})+(?!\d)/g;

/** Text in which two spaces or a backslash before a line end break the line. */
function plain(text) {
  text = text.replace(GROUPED, (number) => number.replaceAll(" ", "\u00a0"));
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
