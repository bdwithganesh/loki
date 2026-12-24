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

/// The passages of `files`, pairs of a path and a text, that fit `query` best. Those that
/// contain it word for word come first.
pub fn search(
    files: impl IntoIterator<Item = (String, String)>,
    query: &str,
    most: usize,
) -> Vec<Passage> {
    let mut passages = Vec::new();
    for (path, text) in files {
        let lines: Vec<&str> = text.lines().collect();
        // Half of each passage is also in the next one, so that none cuts an answer apart.
        for line in (0..lines.len()).step_by(LINES / 2) {
            let end = (line + LINES).min(lines.len());
            passages.push(Passage {
                path: path.clone(),
                line: line + 1,
                text: lines[line..end].join("\n"),
                score: 0.0,
            });
            if end == lines.len() {
                break;
            }
        }
    }
    let texts: Vec<&str> = passages
        .iter()
        .map(|passage| passage.text.as_str())
        .collect();
    let exact = query.trim().trim_matches('"').to_lowercase();
    let scores: Vec<f64> = scores(&texts, query)
        .into_iter()
        .zip(&texts)
        .map(|(score, text)| {
            let found = !exact.is_empty() && text.to_lowercase().contains(&exact);
            score + if found { 100.0 } else { 0.0 }
        })
        .collect();
    for (passage, score) in passages.iter_mut().zip(scores) {
        passage.score = score;
    }
    passages.retain(|passage| passage.score > 0.0);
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
