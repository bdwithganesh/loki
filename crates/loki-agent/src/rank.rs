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
        return word;
    }
    for ending in ["ing", "ies", "ed", "es", "s"] {
        if let Some(stem) = word.strip_suffix(ending) {
            if stem.len() >= 3 && !stem.ends_with('s') {
                return stem;
            }
        }
    }
    word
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
    wanted: Vec<String>,
    exact: String,
}

/// What a text has of it.
#[derive(Default)]
pub struct Found {
    /// The best passages with their length and how often they have each wanted word.
    passages: Vec<(Passage, f64, Vec<u16>)>,
    /// Passages of the text, how many of them have each word, and their length in all.
    count: usize,
    with: Vec<usize>,
    length: f64,
}

/// Passages of one text that are remembered.
const PER_TEXT: usize = 8;

impl Query {
    pub fn new(query: &str) -> Self {
        let mut wanted = words(query);
        for word in query.split(|c: char| !c.is_alphanumeric()) {
            wanted.extend(humps(word).flat_map(words));
        }
        wanted.sort();
        wanted.dedup();
        Self {
            wanted,
            exact: query.trim().trim_matches('"').to_lowercase(),
        }
    }

    /// Look at one text. In a `program` parts of names count as words.
    pub fn read(&self, path: &str, text: &str, program: bool) -> Found {
        let lower = if text.is_ascii() {
            text.to_ascii_lowercase()
        } else {
            text.to_lowercase()
        };
        let mut found = Found {
            with: vec![0; self.wanted.len()],
            ..Found::default()
        };
        // Words begin with their stems.
        if !self.wanted.iter().any(|word| lower.contains(word.as_str())) {
            found.count = (text.len() / 40).div_ceil(LINES / 2);
            // Half of each passage is also in the next one, and a word has about six letters.
            found.length = text.len() as f64 / 3.0;
            return found;
        }
        let lines: Vec<&str> = text.lines().collect();
        let counted: Vec<(f64, Vec<u16>)> = lines
            .iter()
            .map(|line| {
                let mut counts = vec![0; self.wanted.len()];
                let mut all = words(line);
                if program {
                    let names = line.split(|c: char| !c.is_alphanumeric());
                    all.extend(names.flat_map(humps).flat_map(words));
                }
                for word in &all {
                    if let Ok(at) = self.wanted.binary_search(word) {
                        counts[at] += 1;
                    }
                }
                (all.len() as f64, counts)
            })
            .collect();
        for line in (0..lines.len()).step_by(LINES / 2) {
            let end = (line + LINES).min(lines.len());
            let mut length = 0.0;
            let mut counts = vec![0u16; self.wanted.len()];
            for (words, some) in &counted[line..end] {
                length += words;
                for (count, some) in counts.iter_mut().zip(some) {
                    *count = count.saturating_add(*some);
                }
            }
            found.count += 1;
            found.length += length;
            for (with, count) in found.with.iter_mut().zip(&counts) {
                *with += usize::from(*count > 0);
            }
            if counts.iter().any(|&count| count > 0) {
                let passage = Passage {
                    path: path.to_owned(),
                    line: line + 1,
                    text: lines[line..end].join("\n"),
                    score: 0.0,
                };
                found.passages.push((passage, length, counts));
            }
            if end == lines.len() {
                break;
            }
        }
        if found.passages.len() > PER_TEXT {
            let worth = |(passage, _, counts): &(Passage, f64, Vec<u16>)| {
                let different = counts.iter().filter(|&&count| count > 0).count();
                let all: usize = counts.iter().map(|&count| usize::from(count.min(4))).sum();
                let exact = passage.text.to_lowercase().contains(&self.exact);
                std::cmp::Reverse((exact, different, all))
            };
            found.passages.sort_by_cached_key(worth);
            found.passages.truncate(PER_TEXT);
        }
        found
    }

    /// The best passages of all texts. Those that contain the query word for word come first.
    pub fn best(&self, found: Vec<Found>, most: usize) -> Vec<Passage> {
        let count = found.iter().map(|found| found.count).sum::<usize>() as f64;
        let length = found.iter().map(|found| found.length).sum::<f64>();
        let average = (length / count.max(1.0)).max(1.0);
        let rare: Vec<f64> = (0..self.wanted.len())
            .map(|word| {
                let with = found.iter().filter_map(|found| found.with.get(word));
                let with = with.sum::<usize>() as f64;
                ((count - with + 0.5).max(0.5) / (with + 0.5) + 1.0).ln()
            })
            .collect();
        let mut passages: Vec<Passage> = Vec::new();
        for (mut passage, length, counts) in found.into_iter().flat_map(|found| found.passages) {
            let size = 0.25 + 0.75 * length / average;
            let scores = counts.iter().zip(&rare).map(|(&count, rare)| {
                let count = f64::from(count);
                rare * count * 2.2 / (count + 1.2 * size)
            });
            passage.score = scores.sum();
            if !self.exact.is_empty() && passage.text.to_lowercase().contains(&self.exact) {
                passage.score += 100.0;
            }
            passages.push(passage);
        }
        passages.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut best: Vec<Passage> = Vec::new();
        for passage in passages {
            let overlaps = |other: &Passage| {
                other.path == passage.path && other.line.abs_diff(passage.line) < LINES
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

/// The passages of `files`, pairs of a path and a text, that fit `query` best.
pub fn search(
    files: impl IntoIterator<Item = (String, String)>,
    query: &str,
    most: usize,
) -> Vec<Passage> {
    let query = Query::new(query);
    let files = files.into_iter();
    let found = files.map(|(path, text)| query.read(&path, &text, false));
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
            .best(vec![query.read("a.rs", text, true)], 1)
            .is_empty());
        assert!(query
            .best(vec![query.read("a.rs", text, false)], 1)
            .is_empty());
        let query = Query::new("GpuContext");
        let found = query.read("a.txt", "the context of the gpu", false);
        assert_eq!(query.best(vec![found], 1).len(), 1);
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
