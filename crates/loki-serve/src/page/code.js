"use strict";

/* Colors for code: words of the language, texts, numbers and notes. One expression for each
   family of languages is enough to read by; it is no parser. */

const WORDS = {
  js: "async await break case catch class const continue debugger default delete do else enum export extends false finally for from function get if implements import in instanceof interface let new null of private protected public readonly return set static super switch this throw true try type typeof undefined var void while with yield",
  python: "False None True and as assert async await break case class continue def del elif else except finally for from global if import in is lambda match nonlocal not or pass raise return self try while with yield",
  rust: "as async await box break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type union unsafe use where while",
  c: "alignas auto bool break case catch char class const constexpr continue default delete do double else enum explicit extern false final float for friend func go goto if import inline int interface let long map namespace new nil null nullptr operator override package private protected public range return select short signed sizeof static string struct super switch template this throw throws true try typedef typename union unsigned using val var virtual void volatile when while",
  sh: "case do done elif else esac exit export fi for function if in local return set then until while",
  sql: "add all alter and as asc between by case constraint create default delete desc distinct drop else end exists foreign from full group having if in index inner insert into is join key left like limit not null offset on or order outer primary references right select set table then union unique update values view when where with",
  data: "false null true yes no on off",
};
const NOTES = { slash: /\/\/[^\n]*|\/\*[^]*?(?:\*\/|$)/, hash: /(?<![^\s;({])#[^\n]*/, dash: /--[^\n]*|\/\*[^]*?(?:\*\/|$)/, css: /\/\*[^]*?(?:\*\/|$)/ };
const TEXTS = {
  plain: /"(?:\\[^]|[^"\\\n])*"?|'(?:\\[^]|[^'\\\n])*'?/,
  js: /"(?:\\[^]|[^"\\\n])*"?|'(?:\\[^]|[^'\\\n])*'?|`(?:\\[^]|[^`\\])*`?/,
  python: /[rbfuRBFU]{0,2}(?:"""[^]*?(?:"""|$)|'''[^]*?(?:'''|$)|"(?:\\[^]|[^"\\\n])*"?|'(?:\\[^]|[^'\\\n])*'?)/,
  // A quote before a name is a lifetime.
  rust: /b?"(?:\\[^]|[^"\\])*"?|'(?:\\.[^']*|[^'\\\n])'/,
};
const NUMBER = /\b(?:0[xXbBoO][\da-fA-F_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?)\w*/;

const family = (words, notes, texts) => new RegExp(
  `(?<note>${notes.source})|(?<text>${texts.source})|(?<number>${NUMBER.source})|(?<word>\\b(?:${words.split(" ").join("|")})\\b)`,
  words === WORDS.sql ? "gi" : "g");
const FAMILIES = {
  js: family(WORDS.js, NOTES.slash, TEXTS.js),
  python: family(WORDS.python, NOTES.hash, TEXTS.python),
  rust: family(WORDS.rust, NOTES.slash, TEXTS.rust),
  c: family(WORDS.c, NOTES.slash, TEXTS.js),
  sh: family(WORDS.sh, NOTES.hash, TEXTS.plain),
  sql: family(WORDS.sql, NOTES.dash, TEXTS.plain),
  data: family(WORDS.data, NOTES.hash, TEXTS.plain),
  css: /(?<note>\/\*[^]*?(?:\*\/|$))|(?<text>"[^"\n]*"?|'[^'\n]*'?)|(?<number>#[\da-fA-F]{3,8}\b|-?\b\d*\.?\d+(?:%|[a-z]+)?)|(?<word>@[\w-]+|--[\w-]+|[\w-]+(?=\s*:[^:{]*[;}\n]))/g,
  html: /(?<note><!--[^]*?(?:-->|$))|(?<word><\/?[A-Za-z][\w:-]*|\/?>)|(?<text>"[^"]*"?|'[^'\n]*'(?=[\s>/]))|(?<number>\s[\w:@-]+(?==["']))/g,
};
const LANGUAGES = {
  js: "js javascript mjs cjs jsx ts typescript tsx", python: "python py python3", rust: "rust rs",
  c: "c h cpp c++ cc hpp cs csharp java kotlin kt go golang swift scala dart php zig wgsl glsl hlsl",
  sh: "sh bash shell zsh console powershell ps1 ruby rb perl make makefile dockerfile r", sql: "sql",
  data: "json jsonc yaml yml toml ini conf env", css: "css scss less", html: "html htm xml svg vue",
};
const FAMILY_OF = Object.fromEntries(Object.entries(LANGUAGES).flatMap(([name, all]) => all.split(" ").map((each) => [each, name])));

/** The code as text with colored parts. Long files stay plain, so that the page stays quick. */
function colored(code, language) {
  const name = FAMILY_OF[language.toLowerCase()];
  const parts = FAMILIES[name];
  if (!parts || code.length > 60000) return [code];
  if (name === "html") {
    // A page has other languages in it.
    const inside = code.match(/^([^]*?<(script|style)\b[^>]*>)([^]*?)(<\/\2>[^]*)$/i);
    if (inside) return [...marked(inside[1], parts), ...colored(inside[3], inside[2].toLowerCase() === "style" ? "css" : "js"), ...colored(inside[4], language)];
  }
  return marked(code, parts);
}

function marked(code, parts) {
  const nodes = [];
  let last = 0;
  for (const match of code.matchAll(parts)) {
    if (!match[0]) continue;
    const [kind] = Object.entries(match.groups).find(([, text]) => text !== undefined);
    nodes.push(code.slice(last, match.index), el("span", { className: `code-${kind}` }, match[0]));
    last = match.index + match[0].length;
  }
  nodes.push(code.slice(last));
  return nodes;
}
