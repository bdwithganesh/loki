//! Finding passages in texts by their words (BM25), for documents that are too long to be
//! read whole and for choosing a skill.

use std::collections::HashMap;

/// Lines of a passage.
const LINES: usize = 12;

#[derive(Debug, Clone, PartialEq)]
pub struct Passage {
    pub path: String,
    /// Of its first line, counted from 1.
    pub line: usize,
    pub text: String,
    pub score: f64,
    /// The [`Part`] that it is from: its name and first line.
    pub part: Option<(String, usize)>,
}

/// Lines that are found as a whole, such as a function with the comment above it.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    /// The first line and the one after the last, counted from 0.
    pub from: usize,
    pub to: usize,
    pub name: String,
}

/// Words that questions are made of, and that say nothing about what is wanted. The last
/// ones are Hindi in Latin letters.
const COMMON: &str = "\
    a about after all an and any are as at be been before but by can could did do does done \
    every exactly explain find for from gets get getting give has have how i if in into is \
    it its let like list many me much my name names need of on or our out please project \
    code repo repository file files function functions should show so some such tell than \
    that the their them then there these they this those to up us use used uses using want \
    was we were what when where which while who why will with work works would you your \
    happens happen add fix change make write \
    aur bhi hai hain ho hota hoti hote ka kahan kaha kaise karo karta karti karna kaun ke ki \
    kis ko konsa kya kyu kyun main mein mujhe par se wala wali ye yeh";

/// Words with nearly the same meaning in programs and in questions about them. Who asks
/// for the "graphics card" does not know that the code says "adapter".
const RELATED: &str = "\
choose pick select decide determine prefer
remove delete drop erase clear evict discard forget purge
create build construct generate produce new
start begin launch spawn init initialize open setup
stop end finish cancel abort halt terminate shutdown interrupt close quit
check verify validate ensure confirm assert test
key token credential auth authorize authenticate password secret login
allow permit permission grant access trusted
refuse reject deny forbid block disallow prevent denied away
picture image photo pixel bitmap
vision picture image
graphics gpu adapter vulkan
card adapter gpu
device adapter gpu hardware
memory ram vram heap allocation
word token
probability logit sample distribution softmax
convert transform turn render format encode translate
prompt template render
read parse decode load fetch scan
save store persist keep write cache park
send post submit publish emit reply respond redirect
error failure fail problem wrong invalid broken bad
fast speed quick performance latency throughput
limit max maximum bound budget quota cap depth
nested recursion depth recursive
deep depth recursion
size length count bytes amount
wait pause sleep idle timeout delay park
folder directory path dir root
inside outside escape within enclosed contain
message chat conversation session dialog history turn
client user visitor browser peer
request call query
site origin host domain
address url uri location link href
network internet socket connection
split chunk part piece divide segment shard
part range partial chunk slice
bytes range chunk
join merge combine concat resolve together
copy clone duplicate replicate
move transfer migrate relocate
change update modify edit alter replace patch
compare equal same diff difference match
shorten shorter truncate trim compress summary summarize shrink reduce compact cut fold fit
small minimal minimize smallest minimum tiny
large big huge maximum
lock mutex guard semaphore exclusive
parallel concurrent thread simultaneous worker
display print draw view paint
resume continue again retry partial
again reuse repeat retry alive
used reuse alive
timer timeout deadline clock timestamp
setting config option preference parameter argument flag
checksum hash digest crc sha
run execute eval invoke launch
safe sandbox isolate secure
name identifier symbol ident
type struct class symbol
language grammar syntax
mistake typo misspell suggest similar
suggest mean similar recommend
special escape quote character
unpack extract decompress inflate unzip
pack archive compress deflate zip
sign signature certificate
handler route endpoint router
follow redirect
tasks job work queue
take steal pop pull acquire
hold withhold buffer retain suppress
sequence sequences string prefix";

/// The groups of [`RELATED`] by the stem of each word.
fn related() -> &'static HashMap<String, Vec<String>> {
    static RELATED_WORDS: std::sync::OnceLock<HashMap<String, Vec<String>>> =
        std::sync::OnceLock::new();
    RELATED_WORDS.get_or_init(|| {
        let mut related: HashMap<String, Vec<String>> = HashMap::new();
        for group in RELATED.lines().map(words) {
            for (at, word) in group.iter().enumerate() {
                let others = group.iter().enumerate().filter(|(other, _)| *other != at);
                let known = related.entry(word.clone()).or_default();
                known.extend(others.map(|(_, other)| other.clone()));
            }
        }
        related
    })
}

/// The words of a question as they are written, without those that are in every question.
pub fn telling(query: &str) -> Vec<&str> {
    let words = query.split(|c: char| !c.is_alphanumeric());
    let is_common = |word: &&str| {
        let word = word.to_lowercase();
        COMMON.split_whitespace().any(|common| common == word)
    };
    words
        .filter(|word| word.len() > 1 && !is_common(word))
        .collect()
}

/// The telling words of each question in a request, for `most` of them.
pub fn questions(request: &str, most: usize) -> Vec<String> {
    let mut questions: Vec<Vec<&str>> = Vec::new();
    for sentence in request.split(['?', '.', '!', ';', ',', ':', '\n']) {
        for part in sentence.split(" and ").flat_map(|part| part.split(" aur ")) {
            let mut words = telling(part);
            words.truncate(12);
            match questions.last_mut() {
                // A single word goes on with what was said before.
                Some(before) if words.len() == 1 && before.len() < 12 => before.append(&mut words),
                _ if words.is_empty() => {}
                _ => questions.push(words),
            }
        }
    }
    questions.truncate(most);
    questions.into_iter().map(|words| words.join(" ")).collect()
}

/// The words of a question that say what it is about, each once. All if there are no others.
pub fn topic(query: &str) -> Vec<String> {
    let of = |word: &str| -> Vec<String> {
        words(word)
            .into_iter()
            .chain(humps(word).flat_map(words))
            .collect()
    };
    let mut topic: Vec<String> = telling(query).into_iter().flat_map(of).collect();
    topic.retain(|word| word.len() > 1);
    if topic.is_empty() {
        let all = query.split(|c: char| !c.is_alphanumeric());
        topic = all.flat_map(of).collect();
    }
    topic.sort();
    topic.dedup();
    topic
}

/// The words of a text in lower case, without the endings that English plurals and verbs
/// add. Scripts without spaces give pairs of characters.
pub fn words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() {
            continue;
        }
        let word = word.to_lowercase();
        let dense = |c: char| matches!(c as u32, 0x0e00..=0x0eff | 0x3040..=0x30ff | 0x3400..=0x9fff | 0xac00..=0xd7af);
        if word.chars().any(dense) {
            let characters: Vec<char> = word.chars().collect();
            if characters.len() < 2 {
                words.push(word);
            } else {
                words.extend(characters.windows(2).map(|pair| pair.iter().collect()));
            }
            continue;
        }
        words.push(stem(&word).to_owned());
    }
    words
}

fn stem(word: &str) -> &str {
    if !word.is_ascii() || word.len() < 5 {
        let short = word.strip_suffix('s').filter(|short| short.len() == 3);
        let is_plural = |short: &&str| !short.ends_with(['s', 'i', 'u']);
        return short.filter(is_plural).unwrap_or(word);
    }
    let long = |stem: &str| stem.len() >= 3;
    let mut stem = word;
    for ending in ["ing", "ies", "ed", "es", "s"] {
        let cut = word.strip_suffix(ending);
        if let Some(cut) = cut.filter(|cut| long(cut) && !cut.ends_with('s')) {
            stem = cut;
            // `stopped` and `running`, but not `called`.
            let mut last = stem.bytes().rev();
            let (last, before) = (last.next(), last.next());
            if ending != "s"
                && last == before
                && matches!(
                    last,
                    Some(b'b' | b'd' | b'g' | b'm' | b'n' | b'p' | b'r' | b't')
                )
            {
                stem = &stem[..stem.len() - 1];
            }
            break;
        }
    }
    // `selection` and `select`, `minimization` and `minimize`.
    if let Some(cut) = stem.strip_suffix("ation").filter(|cut| cut.ends_with("iz")) {
        stem = cut;
    } else if let Some(cut) = stem.strip_suffix("ion") {
        if long(cut) && (cut.ends_with('t') || cut.ends_with("ss")) {
            stem = cut;
        }
    }
    // `queries` and `query`, `cached` and `cache`.
    let cut = stem.strip_suffix(['e', 'y']);
    cut.filter(|cut| long(cut)).unwrap_or(stem)
}

/// How well each of `texts` fits `query`.
pub fn scores<T: AsRef<str>>(texts: &[T], query: &str) -> Vec<f64> {
    let mut wanted = words(query);
    wanted.sort();
    wanted.dedup();
    let counts: Vec<(HashMap<String, f64>, f64)> = texts
        .iter()
        .map(|text| {
            let words = words(text.as_ref());
            let length = words.len() as f64;
            let mut counts = HashMap::new();
            for word in words {
                if wanted.binary_search(&word).is_ok() {
                    *counts.entry(word).or_insert(0.0) += 1.0;
                }
            }
            (counts, length)
        })
        .collect();
    let average = counts.iter().map(|(_, length)| length).sum::<f64>() / texts.len().max(1) as f64;
    let mut scores = vec![0.0; texts.len()];
    for word in &wanted {
        let with = counts
            .iter()
            .filter(|(counts, _)| counts.contains_key(word));
        let with = with.count() as f64;
        let rare = ((texts.len() as f64 - with + 0.5) / (with + 0.5) + 1.0).ln();
        for ((counts, length), score) in counts.iter().zip(&mut scores) {
            if let Some(count) = counts.get(word) {
                let size = 0.25 + 0.75 * length / average.max(1.0);
                *score += rare * count * 2.2 / (count + 1.2 * size);
            }
        }
    }
    scores
}

/// The parts of names like `GpuContext`, for programs.
fn humps(word: &str) -> impl Iterator<Item = &str> {
    let mut cuts = vec![0];
    let mut before = ' ';
    for (at, c) in word.char_indices() {
        if c.is_uppercase() && before.is_lowercase() {
            cuts.push(at);
        }
        before = c;
    }
    cuts.push(word.len());
    let count = cuts.len();
    (0..count - 1)
        .map(move |at| &word[cuts[at]..cuts[at + 1]])
        .filter(move |_| count > 2)
}

/// Something that is searched for in many texts, of which each is seen only once.
pub struct Query {
    /// Its words with those that mean the same, sorted: for which word of the query each
    /// stands, and how much it counts.
    known: Vec<(String, usize, u16)>,
    /// Words of the query.
    count: usize,
    exact: String,
}

/// What a text has of it.
#[derive(Default)]
pub struct Found {
    /// The best passages with their length and how often they have each wanted word.
    passages: Vec<(Passage, f64, Vec<u16>)>,
    /// Passages of the text, how many of them have each word, and their length in all.
    count: usize,
    with: Vec<f64>,
    length: f64,
}

/// Lines of a part that are looked at together.
const LONGEST: usize = 48;
/// Lines from the inside of a part.
const INSIDE: usize = 4;
/// Passages of one text that are remembered.
const PER_TEXT: usize = 8;

/// What a word of the query counts, and one with nearly the same meaning.
const SAME: u16 = 4;
const ALIKE: u16 = 1;

impl Query {
    pub fn new(query: &str) -> Self {
        let wanted = topic(query);
        let mut known: Vec<(String, usize, u16)> = Vec::new();
        for (at, word) in wanted.iter().enumerate() {
            known.push((word.clone(), at, SAME));
            let mut alike: Vec<&String> = related().get(word).into_iter().flatten().collect();
            alike.sort();
            alike.dedup();
            // A word of the query stands for itself.
            alike.retain(|other| !wanted.contains(other));
            known.extend(alike.into_iter().map(|other| (other.clone(), at, ALIKE)));
        }
        known.sort();
        Self {
            count: wanted.len(),
            known,
            exact: query.trim().trim_matches('"').to_lowercase(),
        }
    }

    /// Count the words of the query in `words`, for each of them.
    fn count(&self, words: &[String]) -> Vec<u16> {
        let mut counts = vec![0u16; self.count];
        for word in words {
            let from = self.known.partition_point(|(known, ..)| known < word);
            for (_, at, units) in self.known[from..]
                .iter()
                .take_while(|(known, ..)| known == word)
            {
                counts[*at] = counts[*at].saturating_add(*units);
            }
        }
        counts
    }

    /// How many words of the query are in the parts of a name, and how many it has.
    pub fn in_name(&self, parts: &[String]) -> (f64, usize) {
        (shares(&self.count(parts)), self.count)
    }

    /// Look at one text, whose `parts` follow each other and stay whole. In a `program` parts
    /// of names count as words.
    pub fn read(&self, path: &str, text: &str, program: bool, parts: &[Part]) -> Found {
        let lower = if text.is_ascii() {
            text.to_ascii_lowercase()
        } else {
            text.to_lowercase()
        };
        let mut found = Found {
            with: vec![0.0; self.count],
            ..Found::default()
        };
        // Words begin with their stems.
        if !self
            .known
            .iter()
            .any(|(word, ..)| lower.contains(word.as_str()))
        {
            found.count = parts.len().max((text.len() / 40).div_ceil(LINES / 2));
            // Half of each passage is also in the next one, and a word has about six letters.
            found.length = text.len() as f64 / 3.0;
            return found;
        }
        let words_of = |text: &str| {
            let mut all = words(text);
            if program {
                let names = text.split(|c: char| !c.is_alphanumeric());
                all.extend(names.flat_map(humps).flat_map(words));
            }
            (all.len() as f64, self.count(&all))
        };
        let lines: Vec<&str> = text.lines().collect();
        let counted: Vec<(f64, Vec<u16>)> = lines.iter().map(|line| words_of(line)).collect();
        let (_, in_path) = words_of(path);

        // The parts, and windows over what is between them.
        let mut pieces: Vec<(usize, usize, Option<&Part>)> = Vec::new();
        let windows = |from: usize, to: usize, pieces: &mut Vec<_>| {
            for line in (from..to).step_by(LINES / 2) {
                pieces.push((line, (line + LINES).min(to), None));
                if line + LINES >= to {
                    break;
                }
            }
        };
        let mut at = 0;
        for part in parts {
            let to = part.to.min(lines.len());
            if part.from < at || part.from >= to {
                continue;
            }
            windows(at, part.from, &mut pieces);
            // A long one is found by what one place in it says.
            for from in (part.from..to).step_by(LONGEST) {
                pieces.push((from, (from + LONGEST).min(to), Some(part)));
            }
            at = to;
        }
        windows(at, lines.len(), &mut pieces);

        let mut best: Vec<(usize, usize, Option<&Part>, f64, Vec<u16>)> = Vec::new();
        for (from, to, part) in pieces {
            let mut length = 0.0;
            let mut counts = vec![0u16; self.count];
            for (words, some) in &counted[from..to] {
                length += words;
                for (count, some) in counts.iter_mut().zip(some) {
                    *count = count.saturating_add(*some);
                }
            }
            found.count += 1;
            found.length += length;
            for (with, count) in found.with.iter_mut().zip(&counts) {
                *with += f64::from((*count).min(SAME)) / f64::from(SAME);
            }
            if counts.iter().all(|&count| count == 0) {
                continue;
            }
            // Its comment, first line and name say what it is for.
            let first = part.filter(|part| part.from == from);
            if first.is_some() {
                let notes = lines[from..to]
                    .iter()
                    .take_while(|line| is_note(line))
                    .count();
                for (_, some) in &counted[from..(from + notes + 1).min(to)] {
                    for (count, some) in counts.iter_mut().zip(some) {
                        *count = count.saturating_add(*some);
                    }
                }
            }
            let in_name = first.map(|part| words_of(&part.name).1);
            for (count, more) in counts.iter_mut().zip(in_name.into_iter().flatten()) {
                *count += 6 * more.min(SAME);
            }
            for (count, more) in counts.iter_mut().zip(&in_path) {
                *count += more.min(&SAME);
            }
            best.push((from, to, part, length, counts));
        }
        if best.len() > PER_TEXT {
            let worth =
                |(from, to, _, _, counts): &(usize, usize, Option<&Part>, f64, Vec<u16>)| {
                    let different = (shares(counts) * 8.0) as usize;
                    let all: usize = counts
                        .iter()
                        .map(|&count| usize::from(count.min(4 * SAME)))
                        .sum();
                    let exact = lines[*from..*to]
                        .join("\n")
                        .to_lowercase()
                        .contains(&self.exact);
                    std::cmp::Reverse((exact, different, all))
                };
            best.sort_by_cached_key(worth);
            best.truncate(PER_TEXT);
        }
        found.passages = best
            .into_iter()
            .map(|(from, to, part, length, counts)| {
                let text = match part {
                    Some(_) => self.excerpt(&lines, &counted, from, to),
                    None => lines[from..to].join("\n"),
                };
                let passage = Passage {
                    path: path.to_owned(),
                    line: from + 1,
                    text,
                    score: 0.0,
                    part: part.map(|part| (part.name.clone(), part.from + 1)),
                };
                (passage, length, counts)
            })
            .collect();
        found
    }

    /// The comment above a part, its first line, and the lines inside that fit best.
    fn excerpt(
        &self,
        lines: &[&str],
        counted: &[(f64, Vec<u16>)],
        from: usize,
        to: usize,
    ) -> String {
        let notes = lines[from..to]
            .iter()
            .take_while(|line| is_note(line))
            .count();
        let mut shown: Vec<usize> = (from..from + notes.min(4)).collect();
        let first = from + notes;
        shown.extend(first..(first + 2).min(to));
        let inside = first + 2;
        let fits = |at: usize| {
            let mut some = vec![false; self.count];
            for (_, counts) in &counted[at..(at + INSIDE).min(to)] {
                for (some, count) in some.iter_mut().zip(counts) {
                    *some |= *count > 0;
                }
            }
            some.into_iter().filter(|some| *some).count()
        };
        // The first of the best.
        let best = (inside..to).rev().max_by_key(|&at| fits(at));
        if let Some(best) = best.filter(|&at| fits(at) > 0) {
            // It may begin with lines that have none.
            let has = |at: &usize| counted[*at].1.iter().any(|&count| count > 0);
            let best = (best..to).find(has).unwrap_or(best);
            shown.extend(best..(best + INSIDE).min(to));
        }
        let mut text = String::new();
        let mut next = from;
        for at in shown {
            if at < next {
                continue;
            }
            if at > next {
                text.push_str("  …\n");
            }
            let line: String = lines[at].chars().take(160).collect();
            text.push_str(&format!("{}: {line}\n", at + 1));
            next = at + 1;
        }
        text.trim_end().to_owned()
    }

    /// The best passages of all texts. Those that contain the query word for word come first.
    pub fn best(&self, found: Vec<Found>, most: usize) -> Vec<Passage> {
        let count = found.iter().map(|found| found.count).sum::<usize>() as f64;
        let length = found.iter().map(|found| found.length).sum::<f64>();
        let average = (length / count.max(1.0)).max(1.0);
        let rare: Vec<f64> = (0..self.count)
            .map(|word| {
                let with = found.iter().filter_map(|found| found.with.get(word));
                let with = with.sum::<f64>();
                ((count - with + 0.5).max(0.5) / (with + 0.5) + 1.0).ln()
            })
            .collect();
        let mut passages: Vec<Passage> = Vec::new();
        for (mut passage, length, counts) in found.into_iter().flat_map(|found| found.passages) {
            let size = 0.25 + 0.75 * length / average;
            let scores = counts.iter().zip(&rare).map(|(&count, rare)| {
                let count = f64::from(count) / f64::from(SAME);
                rare * count * 2.2 / (count + 1.2 * size)
            });
            // Several of the words together say more than one of them often.
            let share = 0.4 + 0.6 * shares(&counts) / counts.len().max(1) as f64;
            passage.score = share * scores.sum::<f64>();
            if !self.exact.is_empty() && passage.text.to_lowercase().contains(&self.exact) {
                passage.score += 100.0;
            }
            passages.push(passage);
        }
        passages.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut best: Vec<Passage> = Vec::new();
        for passage in passages {
            let overlaps = |other: &Passage| {
                let near = other.line.abs_diff(passage.line) < LINES;
                let same = other.part == passage.part && (near || other.part.is_some());
                other.path == passage.path && same
            };
            if !best.iter().any(overlaps) {
                best.push(passage);
            }
            if best.len() == most {
                break;
            }
        }
        best
    }
}

/// Is this line of a program a comment, or an attribute of what follows?
pub fn is_note(line: &str) -> bool {
    let line = line.trim_start();
    let signs = ["//", "/*", "*", "#", "@", "--"];
    signs.iter().any(|sign| line.starts_with(sign))
}

/// How many words were found. One with nearly the same meaning is a part of one.
fn shares(counts: &[u16]) -> f64 {
    let share = |&count: &u16| match count {
        0 => 0.0,
        count if count >= SAME => 1.0,
        _ => 0.6,
    };
    counts.iter().map(share).sum()
}

/// The passages of `files`, pairs of a path and a text, that fit `query` best.
pub fn search(
    files: impl IntoIterator<Item = (String, String)>,
    query: &str,
    most: usize,
) -> Vec<Passage> {
    let query = Query::new(query);
    let files = files.into_iter();
    let found = files.map(|(path, text)| query.read(&path, &text, false, &[]));
    query.best(found.collect(), most)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_passage_with_the_rare_words_wins() {
        let filler = |i: usize| format!("Entry {i}: the station reported wind and pressure.");
        let mut lines: Vec<String> = (0..500).map(filler).collect();
        lines[333] = "The access numbers of the archive are kept by Ms Okafor.".into();
        let file = ("log.txt".to_owned(), lines.join("\n"));
        let found = search([file], "who keeps the archive access number?", 3);
        assert!(found[0].text.contains("Okafor"));
        assert!((322..=334).contains(&found[0].line));
    }

    #[test]
    fn names_in_programs_have_parts() {
        let query = Query::new("gpu context");
        let text = "fn a() {}\nstruct GpuContext {}\n";
        assert!(!query
            .best(vec![query.read("a.rs", text, true, &[])], 1)
            .is_empty());
        assert!(query
            .best(vec![query.read("a.rs", text, false, &[])], 1)
            .is_empty());
        let query = Query::new("GpuContext");
        let found = query.read("a.txt", "the context of the gpu", false, &[]);
        assert_eq!(query.best(vec![found], 1).len(), 1);
    }

    #[test]
    fn functions_stay_whole_and_common_words_do_not_count() {
        let mut lines = vec!["//! Slots of the server.".to_owned(), String::new()];
        lines.push("/// Take the slot that is free.".to_owned());
        lines.push("fn choose_slot() {".to_owned());
        lines.extend((0..40).map(|i| format!("    let x{i} = {i};")));
        lines.push("    let request = next();".to_owned());
        lines.push("}".to_owned());
        lines.extend((0..200).map(|i| format!("// where does the file go and what is it {i}")));
        let part = Part {
            from: 2,
            to: 46,
            name: "choose_slot".to_owned(),
        };
        let query = Query::new("Where does it choose the slot of a request, and what is that?");
        let found = query.read("a.rs", &lines.join("\n"), true, &[part]);
        let best = query.best(vec![found], 3);
        assert_eq!(best[0].part, Some(("choose_slot".to_owned(), 3)));
        assert_eq!(best[0].line, 3);
        assert!(
            best[0].text.contains("4: fn choose_slot() {"),
            "{}",
            best[0].text
        );
        assert!(
            best[0].text.contains("45:     let request"),
            "{}",
            best[0].text
        );
        assert!(!best[0].text.contains("let x20"), "{}", best[0].text);
        assert_eq!(
            topic("What does the code do?"),
            ["code", "do", "doe", "the", "what"]
        );
    }

    #[test]
    fn a_request_can_have_several_questions() {
        let request = "Where does the server pick a slot, and what happens to the old \
                       conversation in it? Name the functions.\nKeep it short, please.";
        assert_eq!(
            questions(request, 3),
            ["server pick slot", "old conversation", "Keep short"]
        );
        assert_eq!(questions("Fix the tests and the docs", 3), ["tests docs"]);
    }

    #[test]
    fn related_words_and_other_forms_are_found() {
        assert_eq!(words("caching caches cached cache"), ["cach"; 4]);
        assert_eq!(
            words("queries query stopped stop"),
            ["quer", "quer", "stop", "stop"]
        );
        assert_eq!(words("selection selected"), ["select"; 2]);
        let texts = [
            ("a.rs", "/// The card of the player.\nfn card() {}"),
            ("b.rs", "/// Prefer the fast adapter.\nfn pick_adapter() {}"),
            ("c.rs", "fn computer() {}"),
        ];
        let query = Query::new("Which graphics card is chosen?");
        let part = |name: &str| Part {
            from: 0,
            to: 2,
            name: name.to_owned(),
        };
        let read = |(path, text): &(&str, &str)| query.read(path, text, true, &[part("x")]);
        let best = query.best(texts.iter().map(read).collect(), 2);
        assert_eq!(best[0].path, "b.rs", "{best:?}");
    }

    #[test]
    fn exact_text_comes_first_and_other_scripts_work() {
        let files = [
            ("a.txt".to_owned(), "price price price list".to_owned()),
            ("b.txt".to_owned(), "the price list of 2024".to_owned()),
            (
                "c.txt".to_owned(),
                "東京タワーの高さは333メートルです".to_owned(),
            ),
        ];
        assert_eq!(search(files.clone(), "price list of", 1)[0].path, "b.txt");
        assert_eq!(search(files.clone(), "東京タワー", 1)[0].path, "c.txt");
        assert!(search(files, "zebra", 5).is_empty());
    }
}
