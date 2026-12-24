//! The readable text of an HTML page.

use reqwest::Url;

use super::web::Page;

/// Elements whose content is not text to read.
const HIDDEN: [&str; 11] = [
    "script", "style", "noscript", "svg", "template", "nav", "footer", "form", "iframe", "aside",
    "button",
];
/// Elements that begin a new line.
const BLOCKS: [&str; 24] = [
    "p",
    "div",
    "br",
    "li",
    "tr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "section",
    "article",
    "ul",
    "ol",
    "table",
    "blockquote",
    "pre",
    "header",
    "main",
    "dt",
    "dd",
    "figcaption",
    "hr",
];

/// Text without tags and entities, on one line.
pub fn plain(html: &str) -> String {
    let mut text = String::new();
    for part in Parts(html) {
        if let Part::Text(part) = part {
            text.push_str(&entities(part));
        }
    }
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn read(html: &str, base: &Url) -> Page {
    let title = between(html, "<title", "</title>")
        .map(plain)
        .unwrap_or_default();
    // What the page is about, without what surrounds it on every page of the site.
    let whole = between(html, "<body", "</body>").unwrap_or(html);
    let main =
        between(html, "<main", "</main>").or_else(|| between(html, "<article", "</article>"));
    let (mut text, mut links) = extract(main.unwrap_or(whole), base);
    if main.is_some() && text.len() < 400 {
        (text, links) = extract(whole, base);
    }
    Page {
        address: base.to_string(),
        title,
        text,
        links,
    }
}

/// What is inside of the first element with these tags.
fn between<'a>(html: &'a str, open: &str, close: &str) -> Option<&'a str> {
    // Searching without regard to case must not change where the bytes are.
    let lower = html.to_ascii_lowercase();
    let mut from = 0;
    let start = loop {
        let at = from + lower[from..].find(open)?;
        let after = at + open.len();
        // `<mainframe` is not `<main`.
        if !lower[after..].starts_with(|c: char| c.is_ascii_alphanumeric() || c == '-') {
            break after + lower[after..].find('>')? + 1;
        }
        from = after;
    };
    let end = lower[start..]
        .rfind(close)
        .map_or(html.len(), |end| start + end);
    Some(&html[start..end])
}

fn extract(html: &str, base: &Url) -> (String, Vec<(String, String)>) {
    let mut text = String::new();
    let mut links: Vec<(String, String)> = Vec::new();
    let mut hidden: Option<(String, usize)> = None;
    let mut link: Option<(String, usize)> = None;
    let mut pre = false;
    for part in Parts(html) {
        match part {
            Part::Text(part) if hidden.is_none() => {
                let part = entities(part);
                if pre {
                    text.push_str(&part);
                    continue;
                }
                let spaced = part.starts_with(char::is_whitespace);
                if spaced && !text.ends_with(['\n', ' ']) {
                    text.push(' ');
                }
                let words: Vec<&str> = part.split_whitespace().collect();
                text.push_str(&words.join(" "));
                if part.ends_with(char::is_whitespace) && !words.is_empty() {
                    text.push(' ');
                }
            }
            Part::Text(_) => {}
            Part::Tag { name, closing, tag } => {
                if let Some((element, depth)) = &mut hidden {
                    if *element == name {
                        *depth = if closing { *depth - 1 } else { *depth + 1 };
                        if *depth == 0 {
                            hidden = None;
                        }
                    }
                    continue;
                }
                if HIDDEN.contains(&name.as_str()) {
                    if !closing && !tag.ends_with('/') {
                        hidden = Some((name, 1));
                    }
                    continue;
                }
                if BLOCKS.contains(&name.as_str()) {
                    while text.ends_with(' ') {
                        text.pop();
                    }
                    let heading = name.len() == 2 && name.starts_with('h') && name != "hr";
                    let apart = matches!(name.as_str(), "p" | "table" | "pre" | "blockquote");
                    let breaks = if heading || apart { "\n\n" } else { "\n" };
                    while !text.ends_with(breaks) {
                        text.push('\n');
                    }
                    if !closing && heading {
                        let level = usize::from(name.as_bytes()[1] - b'0');
                        text.push_str(&"#".repeat(level));
                        text.push(' ');
                    }
                    if !closing && name == "li" {
                        text.push_str("- ");
                    }
                    pre = name == "pre" && !closing;
                }
                if matches!(name.as_str(), "td" | "th") && !closing && !text.ends_with('\n') {
                    text.push_str(" | ");
                }
                if name == "a" && !closing {
                    let target = attribute(tag, "href").and_then(|href| base.join(&href).ok());
                    let target = target.filter(|url| matches!(url.scheme(), "http" | "https"));
                    link = target.map(|url| (url.to_string(), text.len()));
                } else if name == "a" {
                    if let Some((address, from)) = link.take() {
                        let label = text.get(from..).unwrap_or_default().trim().to_owned();
                        let new = !links.iter().any(|(_, known)| *known == address);
                        if !label.is_empty() && !address.contains('#') && new {
                            links.push((label, address));
                        }
                    }
                }
            }
        }
    }
    (squeeze(&text), links)
}

/// No more than one empty line in a row, and no empty list items or headings.
fn squeeze(text: &str) -> String {
    let mut lines: Vec<&str> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if matches!(line.trim(), "-" | "|") || line.trim_matches(['#', ' ']).is_empty() {
            if lines.last().is_some_and(|last| !last.is_empty()) {
                lines.push("");
            }
        } else {
            lines.push(line);
        }
    }
    lines.join("\n").trim().to_owned()
}

fn attribute(tag: &str, name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let mut from = 0;
    loop {
        let at = from + lower[from..].find(name)?;
        from = at + name.len();
        let begins = lower[..at].ends_with(char::is_whitespace);
        let Some(value) = tag[from..].trim_start().strip_prefix('=') else {
            continue;
        };
        if !begins {
            continue;
        }
        let value = value.trim_start();
        let value = match value.chars().next()? {
            quote @ ('"' | '\'') => value[1..].split(quote).next()?,
            _ => value
                .split(|c: char| c.is_whitespace() || c == '>')
                .next()?,
        };
        return Some(entities(value));
    }
}

enum Part<'a> {
    Text(&'a str),
    Tag {
        name: String,
        closing: bool,
        tag: &'a str,
    },
}

struct Parts<'a>(&'a str);

impl<'a> Iterator for Parts<'a> {
    type Item = Part<'a>;

    fn next(&mut self) -> Option<Part<'a>> {
        loop {
            let html = self.0;
            if html.is_empty() {
                return None;
            }
            if let Some(rest) = html.strip_prefix("<!--") {
                self.0 = rest.find("-->").map_or("", |end| &rest[end + 3..]);
                continue;
            }
            let is_tag = |rest: &str| {
                rest.starts_with(|c: char| c.is_ascii_alphabetic() || matches!(c, '/' | '!' | '?'))
            };
            if let Some(rest) = html.strip_prefix('<').filter(|rest| is_tag(rest)) {
                let end = tag_end(rest);
                let tag = &rest[..end];
                self.0 = rest.get(end + 1..).unwrap_or_default();
                let closing = tag.starts_with('/');
                let name = tag.trim_start_matches('/');
                let name = name.split(|c: char| !c.is_ascii_alphanumeric() && c != '-');
                let name = name
                    .into_iter()
                    .next()
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                // What is inside of these is not HTML.
                if !closing && matches!(name.as_str(), "script" | "style") {
                    let close = format!("</{name}");
                    let lower = self.0.to_ascii_lowercase();
                    self.0 = lower.find(&close).map_or("", |at| &self.0[at..]);
                }
                return Some(Part::Tag { name, closing, tag });
            }
            let first = html.chars().next().map_or(0, char::len_utf8);
            let next = html[first..].find('<').map_or(html.len(), |at| at + first);
            self.0 = &html[next..];
            return Some(Part::Text(&html[..next]));
        }
    }
}

/// The place of the `>` that ends a tag; those in quotes do not.
fn tag_end(tag: &str) -> usize {
    let mut quote = None;
    for (at, c) in tag.char_indices() {
        match (quote, c) {
            (None, '>') => return at,
            (None, '"' | '\'') => quote = Some(c),
            (Some(open), c) if open == c => quote = None,
            _ => {}
        }
    }
    // An open quote: take the first end there is.
    tag.find('>').unwrap_or(tag.len())
}

fn entities(text: &str) -> String {
    const NAMED: [(&str, &str); 26] = [
        ("amp", "&"),
        ("lt", "<"),
        ("gt", ">"),
        ("quot", "\""),
        ("apos", "'"),
        ("nbsp", " "),
        ("ndash", "–"),
        ("mdash", "—"),
        ("hellip", "…"),
        ("lsquo", "‘"),
        ("rsquo", "’"),
        ("ldquo", "“"),
        ("rdquo", "”"),
        ("laquo", "«"),
        ("raquo", "»"),
        ("bull", "•"),
        ("middot", "·"),
        ("copy", "©"),
        ("reg", "®"),
        ("trade", "™"),
        ("deg", "°"),
        ("times", "×"),
        ("euro", "€"),
        ("pound", "£"),
        ("rarr", "→"),
        ("minus", "−"),
    ];
    if !text.contains('&') {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.find(';').filter(|&end| end <= 10);
        let decoded = end.and_then(|end| {
            let name = &rest[1..end];
            let number = name.strip_prefix('#').and_then(|number| {
                let hex = number.strip_prefix(['x', 'X']);
                let code = match hex {
                    Some(hex) => u32::from_str_radix(hex, 16),
                    None => number.parse(),
                };
                char::from_u32(code.ok()?).map(String::from)
            });
            let named = NAMED.iter().find(|(known, _)| *known == name);
            Some((number.or_else(|| named.map(|(_, c)| c.to_string()))?, end))
        });
        match decoded {
            Some((character, end)) => {
                out.push_str(&character);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_become_text() {
        let html = r##"<!doctype html><html><head><title>A &amp; B</title><style>p{}</style></head>
<body><nav><a href="/x">Menu</a></nav><MAIN class="a>b"><h1>Prices</h1><p>From&nbsp;2024 on,
  the <b>price</b> is 5&#8239;&euro;.<!-- not <p>this</p> --></p><ul><li>One</li><li><a href="/two?a=1&amp;b=2">Two</a></li></ul>
<script>if (a < b) document.write("<p>no</p>")</script><table><tr><th>Name<th>Age</tr><tr><td>Ann<td>7</tr></table>
<pre>x
  y</pre></MAIN><footer>Imprint</footer></body></html>"##;
        let page = read(html, &Url::parse("https://example.org/dir/").unwrap());
        assert_eq!(page.title, "A & B");
        let text = page.text;
        assert!(
            text.starts_with("# Prices\n\nFrom 2024 on, the price is 5 €."),
            "{text}"
        );
        assert!(text.contains("- One\n- Two\n"), "{text}");
        assert!(text.contains("Name | Age\nAnn | 7\n"), "{text}");
        assert!(text.contains("x\n  y"), "{text}");
        for hidden in ["Menu", "Imprint", "this", "write"] {
            assert!(!text.contains(hidden), "{hidden} in {text}");
        }
        let link = (
            "Two".to_owned(),
            "https://example.org/two?a=1&b=2".to_owned(),
        );
        assert_eq!(page.links, [link]);
    }

    #[test]
    fn broken_pages_do_not_hurt() {
        let base = Url::parse("https://example.org/").unwrap();
        for html in [
            "<",
            "<a href='",
            "é<é>",
            "<script>",
            "a < b & c &bogus; &#xFFFFFFFF;",
            "<!--",
            "</p></p>",
        ] {
            read(html, &base);
        }
        assert_eq!(plain("a < b &amp;&amp; <i>c</i>"), "a < b && c");
    }
}
