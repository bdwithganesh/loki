"use strict";

/* Formulas: the part of TeX that models write becomes MathML, which browsers draw by
   themselves. What is not known stays as it was written. */

const SIGNS = {
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ϵ", varepsilon: "ε", zeta: "ζ", eta: "η", theta: "θ", vartheta: "ϑ",
  iota: "ι", kappa: "κ", lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", rho: "ρ", sigma: "σ", varsigma: "ς", tau: "τ",
  upsilon: "υ", phi: "ϕ", varphi: "φ", chi: "χ", psi: "ψ", omega: "ω", Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ",
  Xi: "Ξ", Pi: "Π", Sigma: "Σ", Upsilon: "Υ", Phi: "Φ", Psi: "Ψ", Omega: "Ω", infty: "∞", partial: "∂", nabla: "∇",
  hbar: "ℏ", ell: "ℓ", emptyset: "∅", varnothing: "∅", Re: "ℜ", Im: "ℑ", aleph: "ℵ", angle: "∠", degree: "°", prime: "′",
};
const OPERATORS = {
  times: "×", cdot: "⋅", div: "÷", pm: "±", mp: "∓", ast: "∗", star: "⋆", circ: "∘", bullet: "∙", oplus: "⊕", otimes: "⊗",
  le: "≤", leq: "≤", ge: "≥", geq: "≥", ne: "≠", neq: "≠", approx: "≈", equiv: "≡", sim: "∼", simeq: "≃", cong: "≅",
  propto: "∝", ll: "≪", gg: "≫", in: "∈", notin: "∉", ni: "∋", subset: "⊂", subseteq: "⊆", supset: "⊃", supseteq: "⊇",
  cup: "∪", cap: "∩", setminus: "∖", forall: "∀", exists: "∃", neg: "¬", lnot: "¬", land: "∧", wedge: "∧", lor: "∨", vee: "∨",
  to: "→", rightarrow: "→", leftarrow: "←", leftrightarrow: "↔", Rightarrow: "⇒", Leftarrow: "⇐", Leftrightarrow: "⇔",
  implies: "⟹", iff: "⟺", mapsto: "↦", longrightarrow: "⟶", uparrow: "↑", downarrow: "↓", perp: "⊥", parallel: "∥", mid: "∣",
  ldots: "…", dots: "…", cdots: "⋯", vdots: "⋮", ddots: "⋱", therefore: "∴", because: "∵", colon: ":",
};
const LARGE = { sum: "∑", prod: "∏", coprod: "∐", bigcup: "⋃", bigcap: "⋂", int: "∫", iint: "∬", iiint: "∭", oint: "∮" };
const FENCES = { langle: "⟨", rangle: "⟩", lfloor: "⌊", rfloor: "⌋", lceil: "⌈", rceil: "⌉", lvert: "|", rvert: "|", lVert: "‖", rVert: "‖", vert: "|", Vert: "‖", "{": "{", "}": "}", "|": "‖" };
const NAMES = new Set("arccos arcsin arctan arg cos cosh cot csc deg det dim exp gcd hom inf ker lg lim liminf limsup ln log max min mod Pr sec sin sinh sup tan tanh".split(" "));
const UNDER = new Set("lim liminf limsup max min sup inf det gcd Pr".split(" "));
const ACCENTS_OF = { hat: "^", widehat: "^", bar: "¯", vec: "→", overrightarrow: "→", dot: "˙", ddot: "¨", tilde: "~", widetilde: "~", overbrace: "⏞" };
const SPACES = { ",": ".17em", ":": ".22em", ">": ".22em", ";": ".28em", " ": ".28em", "!": "-.17em", quad: "1em", qquad: "2em", enspace: ".5em" };
const DOUBLE = { C: "ℂ", H: "ℍ", N: "ℕ", P: "ℙ", Q: "ℚ", R: "ℝ", Z: "ℤ" };
const SIDES = { pmatrix: ["(", ")"], bmatrix: ["[", "]"], Bmatrix: ["{", "}"], vmatrix: ["|", "|"], Vmatrix: ["‖", "‖"], cases: ["{", ""] };

function math(name, given, ...children) {
  const node = document.createElementNS("http://www.w3.org/1998/Math/MathML", name);
  for (const [key, text] of Object.entries(given ?? {})) node.setAttribute(key, text);
  node.append(...children);
  return node;
}

/** The formula as a node, or its source if it cannot be read. */
function formula(source, block = false) {
  try {
    const parts = source.match(/\\[A-Za-z]+\*?|\\[^]|\d+(?:[.,]\d+)*|\s+|[^]/gu) ?? [];
    const reader = { parts, at: 0, block };
    const row = readRow(reader, () => false);
    return math("math", block ? { display: "block" } : {}, row);
  } catch {
    return el("code", {}, source);
  }
}

const isSpace = (part) => part !== undefined && /^\s/.test(part);

/** Everything until `ends` says so, in one row. */
function readRow(reader, ends) {
  const nodes = [];
  while (reader.at < reader.parts.length && !ends(reader.parts[reader.at])) {
    if (isSpace(reader.parts[reader.at])) reader.at++;
    else nodes.push(readScripts(reader));
  }
  return nodes.length === 1 ? nodes[0] : math("mrow", null, ...nodes);
}

/** One thing with what stands below and above it. */
function readScripts(reader) {
  const base = "^_".includes(reader.parts[reader.at]) ? math("mrow") : readOne(reader);
  let [low, high] = [null, null];
  for (;;) {
    while (isSpace(reader.parts[reader.at])) reader.at++;
    const part = reader.parts[reader.at];
    if (part === "'") {
      let text = "";
      while (reader.parts[reader.at] === "'") {
        text += "′";
        reader.at++;
      }
      high = math("mo", null, text);
    } else if (part === "_" || part === "^") {
      reader.at++;
      while (isSpace(reader.parts[reader.at])) reader.at++;
      const script = readOne(reader);
      if (part === "_") low = script;
      else high = high ? math("mrow", null, high, script) : script;
    } else {
      break;
    }
  }
  const [under, over, both] = base.limits && reader.block ? ["munder", "mover", "munderover"] : ["msub", "msup", "msubsup"];
  if (low && high) return math(both, null, base, low, high);
  if (low) return math(under, null, base, low);
  return high ? math(over, null, base, high) : base;
}

/** The text of a group in braces, as it is written. */
function readText(reader) {
  while (isSpace(reader.parts[reader.at])) reader.at++;
  if (reader.parts[reader.at] !== "{") return reader.parts[reader.at++] ?? "";
  let depth = 0;
  let text = "";
  do {
    const part = reader.parts[reader.at++];
    if (part === undefined) throw new Error("a brace is missing");
    if (part === "{") depth++;
    if (part === "}") depth--;
    if (!(part === "{" && depth === 1) && depth) text += part;
  } while (depth);
  return text;
}

function readArgument(reader) {
  while (isSpace(reader.parts[reader.at])) reader.at++;
  return readOne(reader);
}

const fence = (part) => {
  const name = part?.startsWith("\\") ? FENCES[part.slice(1)] : part;
  if (name === undefined) throw new Error("no bracket");
  return name === "." ? "" : name;
};
const bracket = (text, form) => math("mo", { stretchy: "true", fence: "true", form }, text);

function readOne(reader) {
  const part = reader.parts[reader.at++];
  if (part === undefined) throw new Error("something is missing");
  if (part === "{") {
    const row = readRow(reader, (next) => next === "}");
    if (reader.parts[reader.at++] !== "}") throw new Error("a brace is missing");
    return row;
  }
  if (part === "}" || part === "&") throw new Error("a brace is missing");
  if (/^\d/.test(part)) return math("mn", null, part);
  if (!part.startsWith("\\")) {
    if (/\p{L}/u.test(part)) return math("mi", null, part);
    if ("()[]|".includes(part)) return math("mo", { stretchy: "false" }, part);
    return math("mo", null, { "-": "−", "*": "∗" }[part] ?? part);
  }
  const name = part.slice(1);
  if (SIGNS[name]) return math("mi", null, SIGNS[name]);
  if (OPERATORS[name]) return math("mo", null, OPERATORS[name]);
  if (LARGE[name]) {
    const node = math("mo", { largeop: "true" }, LARGE[name]);
    node.limits = !name.endsWith("int");
    return node;
  }
  if (NAMES.has(name)) {
    const node = math("mi", { mathvariant: "normal", class: "name" }, name);
    node.limits = UNDER.has(name);
    return node;
  }
  if (SPACES[name]) return math("mspace", { width: SPACES[name] });
  if (FENCES[name]) return math("mo", { stretchy: "false" }, FENCES[name]);
  switch (name) {
    case "frac": case "dfrac": case "tfrac": case "cfrac":
      return math("mfrac", null, readArgument(reader), readArgument(reader));
    case "binom":
      return math("mrow", null, bracket("(", "prefix"), math("mfrac", { linethickness: "0" }, readArgument(reader), readArgument(reader)), bracket(")", "postfix"));
    case "sqrt": {
      if (reader.parts[reader.at] !== "[") return math("msqrt", null, readArgument(reader));
      reader.at++;
      const root = readRow(reader, (next) => next === "]");
      reader.at++;
      return math("mroot", null, readArgument(reader), root);
    }
    case "text": case "textrm": case "textbf": case "textit": case "mbox":
      return math("mtext", null, readText(reader).replace(/^\s|\s$/g, "\u00a0"));
    case "mathrm": case "operatorname": case "operatorname*": case "mathsf": case "mathtt":
      return math("mi", { mathvariant: "normal" }, readText(reader));
    case "mathbb": return math("mi", null, [...readText(reader)].map((letter) => DOUBLE[letter] ?? letter).join(""));
    case "mathbf": case "boldsymbol": case "bm": return math("mrow", { class: "heavy" }, readArgument(reader));
    case "overline": case "boxed": return math("mrow", { class: name }, readArgument(reader));
    case "bmod": return math("mo", { lspace: ".25em", rspace: ".25em" }, "mod");
    case "pmod": return math("mrow", null, math("mspace", { width: ".5em" }), math("mo", { stretchy: "false" }, "("), math("mi", { mathvariant: "normal", class: "name" }, "mod"), readArgument(reader), math("mo", { stretchy: "false" }, ")"));
    case "mathcal": case "mathit": return readArgument(reader);
    case "displaystyle": case "textstyle": case "limits": case "nolimits": return math("mrow");
    case "underline": return math("munder", null, readArgument(reader), math("mo", { stretchy: "true" }, "_"));
    case "underbrace": return math("munder", null, readArgument(reader), math("mo", { stretchy: "true" }, "⏟"));
    case "left": {
      const open = fence(reader.parts[reader.at++]);
      const row = readRow(reader, (next) => next === "\\right");
      if (reader.parts[reader.at++] !== "\\right") throw new Error("a bracket is missing");
      return math("mrow", null, bracket(open, "prefix"), row, bracket(fence(reader.parts[reader.at++]), "postfix"));
    }
    case "big": case "Big": case "bigg": case "Bigg": case "bigl": case "bigr": case "Bigl": case "Bigr":
      return math("mo", null, fence(reader.parts[reader.at++]));
    case "begin": return readTable(reader);
    case "%": case "$": case "#": case "&": case "_": return math("mo", null, name);
    default:
      if (ACCENTS_OF[name]) return math("mover", { accent: "true" }, readArgument(reader), math("mo", { stretchy: String(name.length > 5) }, ACCENTS_OF[name]));
      return math("mtext", null, part);
  }
}

/** Matrices, cases and lines that stand below each other. */
function readTable(reader) {
  const name = readText(reader).replace("*", "");
  const isEnd = (part) => part === "&" || part === "\\\\" || part === "\\end";
  if (name === "array") readText(reader);
  const rows = [[]];
  for (;;) {
    rows.at(-1).push(readRow(reader, isEnd));
    const part = reader.parts[reader.at++];
    if (part === "\\\\") rows.push([]);
    else if (part === "\\end") break;
    else if (part !== "&") throw new Error("the end is missing");
  }
  readText(reader);
  const lines = rows.filter((row) => row.length > 1 || row[0].childNodes.length);
  const kind = name === "cases" ? "cases" : /align|split|gather/.test(name) ? "aligned" : "matrix";
  const table = math("mtable", { class: kind }, ...lines.map((row) => math("mtr", null, ...row.map((cell) => math("mtd", null, cell)))));
  const [open, close] = SIDES[name] ?? [];
  return open === undefined ? table : math("mrow", null, bracket(open, "prefix"), table, bracket(close, "postfix"));
}
