//! Decoding ahead of the sampler.
//!
//! A [`Lookahead`] sits between a decode loop and a runner that can forward
//! several tokens in one pass for little more than the price of one. After every
//! sampled token the loop asks for the logits behind it, as it would without
//! speculation. The lookahead forwards that token together with guesses of its
//! successors; as long as the sampler keeps choosing the guessed tokens, their
//! logits are already there. The first other choice drops the rest.
//!
//! The sampler therefore sees the logits of exactly the tokens it chose, in the
//! same order, whether or not a guess was right: output does not depend on the
//! guesses, for greedy and random sampling, penalties, constraints and log
//! probabilities alike.
//!
//! Guesses come from two places: the draft block of the model (next-token
//! prediction), which is right most of the time for one token, and earlier
//! occurrences of the most recent tokens, which continue it for free and pay off
//! when the output repeats or quotes something.

use crate::EngineError;

/// A predicted token and its probability in the draft block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Draft {
    pub token: u32,
    pub probability: f32,
}

/// Predictions of a speculative pass after each token it forwarded.
#[derive(Debug, Clone, Default)]
pub struct Speculation {
    /// The model's greedy choice after each token. The given tokens may exceed
    /// what one pass can hold; only as many as there are choices were forwarded.
    pub greedy: Vec<u32>,
    /// For each token, a draft of the token after its greedy choice. Empty
    /// without a draft block or at the end of the context.
    pub drafts: Vec<Draft>,
    /// Continuation of the last draft.
    pub chain: Vec<Draft>,
}

/// What a [`Lookahead`] needs from a runner.
pub trait SpeculativeRunner {
    /// Tokens the context can hold.
    fn capacity(&self) -> usize;
    /// Tokens forwarded so far.
    fn position(&self) -> usize;
    /// Drop the tokens from position `len` on.
    fn rewind(&mut self, len: usize) -> Result<(), EngineError>;
    /// Whether the model has a usable draft block.
    fn can_draft(&self) -> bool;
    /// Predict up to `count` tokens after `anchor`, the next token of the
    /// sequence, which has not been forwarded yet.
    fn draft(&mut self, anchor: u32, count: usize) -> Result<Vec<Draft>, EngineError>;
    /// Forward `tokens` from `position()` on, or as many as one pass can hold, and
    /// predict what follows each of them. `rewind` can then drop all but the first
    /// at no cost.
    fn speculate(&mut self, tokens: &[u32], need_logits: bool) -> Result<Speculation, EngineError>;
    /// Logits after each token of the last `speculate` that asked for them.
    fn logit_rows(&self) -> &[f32];
}

/// Tokens a pass can hold at most.
const MAX_PASS_TOKENS: usize = 8;
/// Shortest and longest repeated context that a continuation is copied from.
const LOOKUP_MIN: usize = 3;
const LOOKUP_MAX: usize = 16;
/// A copied token is forwarded if it is expected to be reached and right with at
/// least this probability: an extra token makes a pass about 20 % longer and an
/// accepted one saves half a pass.
const LOOKUP_WORTH: f32 = 0.4;
/// Weight of the latest outcome in the hit rates of the lookup, and what an
/// unused match adds to its rate, so that a bad source is tried again later.
const LOOKUP_RATE_STEP: f32 = 0.1;
const LOOKUP_RECOVERY: f32 = 0.01;

/// See the module documentation.
#[derive(Debug, Clone)]
pub struct Lookahead {
    max_drafts: usize,
    need_logits: bool,
    /// Tokens of the last pass from position `start` on. Those up to index `row`
    /// were chosen by the sampler.
    tokens: Vec<u32>,
    start: usize,
    row: usize,
    ahead: Speculation,
    /// First copied token of the pass and the class of its match length.
    copied: Option<(usize, usize)>,
    /// Hit rate of copied tokens by length of the repeated context.
    rates: [f32; 3],
    rounds: usize,
    offered: usize,
    accepted: usize,
}

impl Lookahead {
    /// Guess at most `max_drafts` tokens per pass. `need_logits` makes
    /// [`Self::logits`] available besides [`Self::greedy`].
    pub fn new(max_drafts: usize, need_logits: bool) -> Self {
        Self {
            max_drafts: max_drafts.min(MAX_PASS_TOKENS - 1),
            need_logits,
            tokens: Vec::new(),
            start: 0,
            row: 0,
            ahead: Speculation::default(),
            copied: None,
            rates: [0.35, 0.6, 0.85],
            rounds: 0,
            offered: 0,
            accepted: 0,
        }
    }

    /// Make the prediction after the last token of `history` available, the token
    /// the sampler chose last. `history` holds the whole sequence.
    pub fn advance(
        &mut self,
        runner: &mut impl SpeculativeRunner,
        history: &[u32],
    ) -> Result<(), EngineError> {
        let Some((&token, before)) = history.split_last() else {
            return Err(EngineError::Inference(
                "lookahead needs the last token of the sequence".into(),
            ));
        };
        let pos = before.len();
        let next = self.row + 1;
        if self.start + next == pos && self.tokens.get(next) == Some(&token) {
            self.row = next;
            self.accepted += 1;
            return Ok(());
        }
        self.record_lookup();

        let follows = self.start + next == pos && self.ahead.greedy.get(self.row) == Some(&token);
        let known = self.ahead.drafts.get(self.row).filter(|_| follows).copied();
        // Forget the last pass first, so that an error leaves nothing behind.
        self.tokens.clear();
        self.ahead = Speculation::default();
        self.copied = None;
        runner.rewind(pos)?;
        if runner.position() != pos {
            return Err(EngineError::Inference(format!(
                "lookahead at position {pos}, runner at {}",
                runner.position()
            )));
        }
        let room = self
            .max_drafts
            .min(runner.capacity().saturating_sub(pos + 1));
        let mut tokens = vec![token];
        if room > 0 {
            let draft = match known {
                Some(draft) => Some(draft),
                None if runner.can_draft() => runner.draft(token, 1)?.first().copied(),
                None => None,
            };
            tokens.extend(draft.map(|draft| draft.token));
        }
        let first_copy = tokens.len();
        let copied = self.look_up(history, &tokens[1..], room + 1 - first_copy);
        if let Some((class, copies)) = copied {
            tokens.extend_from_slice(copies);
            self.copied = Some((first_copy, class));
        }

        self.ahead = runner.speculate(&tokens, self.need_logits)?;
        tokens.truncate(self.ahead.greedy.len());
        self.start = pos;
        self.row = 0;
        self.rounds += 1;
        self.offered += tokens.len() - 1;
        self.tokens = tokens;
        Ok(())
    }

    /// Whether [`Self::logits`] is available.
    pub fn needs_logits(&self) -> bool {
        self.need_logits
    }

    /// The model's greedy choice after the last token given to `advance`.
    pub fn greedy(&self) -> u32 {
        self.ahead.greedy[self.row]
    }

    /// The logits after the last token given to `advance`.
    pub fn logits<'a>(&self, runner: &'a impl SpeculativeRunner) -> &'a [f32] {
        let rows = runner.logit_rows();
        let width = rows.len() / self.ahead.greedy.len().max(1);
        &rows[self.row * width..(self.row + 1) * width]
    }

    /// Passes, guesses forwarded and guesses the sampler chose.
    pub fn stats(&self) -> (usize, usize, usize) {
        (self.rounds, self.offered, self.accepted)
    }

    /// Continuation of the longest repeated context at the end of `history` plus
    /// `drafts`, as far as it is worth forwarding, with its rate class. Among
    /// equally long matches the latest wins.
    fn look_up<'a>(
        &mut self,
        history: &'a [u32],
        drafts: &[u32],
        room: usize,
    ) -> Option<(usize, &'a [u32])> {
        let tail: Vec<u32> = {
            let all = history.iter().rev().take(LOOKUP_MAX);
            drafts
                .iter()
                .rev()
                .chain(all)
                .take(LOOKUP_MAX)
                .copied()
                .collect()
        };
        let mut best = (0, 0);
        // `end` tokens of the history precede the continuation, at least one.
        for end in (LOOKUP_MIN..history.len()).rev() {
            if history[end - 1] != tail[0] {
                continue;
            }
            let earlier = history[..end].iter().rev();
            let length = earlier.zip(&tail).take_while(|(a, b)| a == b).count();
            if length > best.0 {
                best = (length, end);
                if length == LOOKUP_MAX {
                    break;
                }
            }
        }
        let (length, end) = best;
        if length < LOOKUP_MIN {
            return None;
        }
        let class = match length {
            ..=4 => 0,
            5..=8 => 1,
            _ => 2,
        };
        let rate = self.rates[class];
        let mut reached = rate;
        let mut worth = 0;
        while worth < room && reached >= LOOKUP_WORTH {
            worth += 1;
            reached *= rate;
        }
        if worth == 0 && room > 0 {
            self.rates[class] += LOOKUP_RECOVERY;
        }
        let copies = &history[end..history.len().min(end + worth)];
        (!copies.is_empty()).then_some((class, copies))
    }

    /// Update the hit rate of the lookup with the copied tokens of the last pass
    /// that the sampler decided on.
    fn record_lookup(&mut self) {
        let Some((first, class)) = self.copied.take() else {
            return;
        };
        for index in first..self.tokens.len().min(self.row + 2) {
            let hit = if index <= self.row { 1.0 } else { 0.0 };
            self.rates[class] += LOOKUP_RATE_STEP * (hit - self.rates[class]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model that continues `text` and has never seen anything else. Its draft
    /// block is wrong at every position in `misses`.
    struct Script {
        text: Vec<u32>,
        misses: Vec<usize>,
        seen: Vec<u32>,
        capacity: usize,
        pass: usize,
        drafting: bool,
        rows: Vec<f32>,
        passes: Vec<usize>,
        draft_calls: usize,
    }

    const VOCAB: usize = 50;

    impl Script {
        fn new(text: Vec<u32>, misses: &[usize]) -> Self {
            Self {
                capacity: text.len() + 20,
                text,
                misses: misses.to_vec(),
                seen: Vec::new(),
                pass: MAX_PASS_TOKENS,
                drafting: true,
                rows: Vec::new(),
                passes: Vec::new(),
                draft_calls: 0,
            }
        }

        /// Token at `pos`; a sequence that left the script continues with 0.
        fn next(&self, seen: &[u32]) -> u32 {
            let on_script = self.text.get(..seen.len()) == Some(seen);
            let next = self.text.get(seen.len());
            next.filter(|_| on_script).copied().unwrap_or(0)
        }

        fn drafted(&self, seen: &[u32]) -> Draft {
            let token = self.next(seen);
            let miss = self.misses.contains(&seen.len());
            Draft {
                token: if miss { token + 1 } else { token },
                probability: 0.9,
            }
        }
    }

    impl SpeculativeRunner for Script {
        fn capacity(&self) -> usize {
            self.capacity
        }
        fn position(&self) -> usize {
            self.seen.len()
        }
        fn rewind(&mut self, len: usize) -> Result<(), EngineError> {
            self.seen.truncate(len);
            Ok(())
        }
        fn can_draft(&self) -> bool {
            self.drafting
        }
        fn draft(&mut self, anchor: u32, _count: usize) -> Result<Vec<Draft>, EngineError> {
            self.draft_calls += 1;
            let mut seen = self.seen.clone();
            seen.push(anchor);
            Ok(vec![self.drafted(&seen)])
        }
        fn speculate(
            &mut self,
            tokens: &[u32],
            need_logits: bool,
        ) -> Result<Speculation, EngineError> {
            assert!(self.seen.len() + tokens.len() <= self.capacity);
            let mut out = Speculation::default();
            self.rows.clear();
            for &token in &tokens[..tokens.len().min(self.pass)] {
                self.seen.push(token);
                let greedy = self.next(&self.seen);
                out.greedy.push(greedy);
                if self.drafting {
                    let mut seen = self.seen.clone();
                    seen.push(greedy);
                    out.drafts.push(self.drafted(&seen));
                }
                if need_logits {
                    let row = (0..VOCAB).map(|t| (t == greedy as usize) as u32 as f32);
                    self.rows.extend(row);
                }
            }
            self.passes.push(out.greedy.len());
            Ok(out)
        }
        fn logit_rows(&self) -> &[f32] {
            &self.rows
        }
    }

    /// Decode the script after its first `prompt` tokens; `pick` may override the
    /// greedy choice for a position.
    fn decode(
        script: &mut Script,
        prompt: usize,
        count: usize,
        look: &mut Lookahead,
        pick: impl Fn(usize) -> Option<u32>,
    ) -> Vec<u32> {
        let mut history = script.text[..prompt].to_vec();
        script.seen = history.clone();
        let mut next = script.next(&history);
        while history.len() < prompt + count {
            history.push(pick(history.len()).unwrap_or(next));
            look.advance(script, &history).unwrap();
            next = look.greedy();
            assert_eq!(next, script.next(&history), "at {}", history.len());
            if look.need_logits {
                let logits = look.logits(script);
                assert_eq!(logits.len(), VOCAB);
                assert_eq!(logits[next as usize], 1.0);
            }
        }
        history.split_off(prompt)
    }

    fn unique(count: u32) -> Vec<u32> {
        (0..count).map(|i| 1 + i % 47).collect()
    }

    #[test]
    fn right_drafts_halve_the_passes_and_wrong_ones_only_cost_their_pass() {
        let mut script = Script::new(unique(45), &[]);
        let mut look = Lookahead::new(1, true);
        assert_eq!(
            decode(&mut script, 3, 40, &mut look, |_| None),
            unique(45)[3..43]
        );
        assert_eq!(script.passes, vec![2; 20]);
        // Only the first token needs a separate draft.
        assert_eq!(script.draft_calls, 1);
        assert_eq!(look.stats(), (20, 20, 20));

        let mut script = Script::new(unique(45), &[7, 8, 20]);
        let mut look = Lookahead::new(1, true);
        assert_eq!(
            decode(&mut script, 3, 40, &mut look, |_| None),
            unique(45)[3..43]
        );
        let (rounds, offered, accepted) = look.stats();
        assert_eq!(rounds + accepted, 40);
        assert_eq!(offered, rounds);
        assert!(rounds <= 23, "{rounds}");
    }

    #[test]
    fn choices_other_than_the_greedy_one_are_followed() {
        let mut script = Script::new(unique(45), &[]);
        let mut look = Lookahead::new(4, true);
        // The sampler leaves the script at position 12.
        let out = decode(&mut script, 3, 30, &mut look, |pos| {
            (pos == 12).then_some(49)
        });
        assert_eq!(out[..9], unique(45)[3..12]);
        assert_eq!(out[9], 49);
        assert!(out[10..].iter().all(|&t| t == 0));
        assert!(script.draft_calls >= 2);
    }

    #[test]
    fn repeated_text_is_copied_in_long_passes() {
        let mut text = unique(40);
        text.extend(unique(40));
        let mut script = Script::new(text.clone(), &[]);
        let mut look = Lookahead::new(7, false);
        assert_eq!(
            decode(&mut script, 41, 36, &mut look, |_| None),
            text[41..77]
        );
        assert!(script.passes.contains(&8), "{:?}", script.passes);
        assert!(script.passes.len() < 12, "{:?}", script.passes);

        // The same without a draft block.
        let mut script = Script::new(text.clone(), &[]);
        script.drafting = false;
        let mut look = Lookahead::new(7, false);
        assert_eq!(
            decode(&mut script, 45, 30, &mut look, |_| None),
            text[45..75]
        );
        assert_eq!(script.draft_calls, 0);
        assert!(script.passes.len() < 10, "{:?}", script.passes);
    }

    #[test]
    fn misleading_repetition_stops_long_copies() {
        // Every occurrence of 1, 2, 3 continues differently.
        let text: Vec<u32> = (0..30).flat_map(|i| [1, 2, 3, 10 + i]).collect();
        let mut script = Script::new(text.clone(), &[]);
        script.drafting = false;
        let mut look = Lookahead::new(7, false);
        assert_eq!(
            decode(&mut script, 8, 100, &mut look, |_| None),
            text[8..108]
        );
        assert!(look.rates[0] < 0.4, "{:?}", look.rates);
        let late = &script.passes[script.passes.len() - 20..];
        assert!(late.iter().all(|&pass| pass <= 2), "{late:?}");
        assert!(
            late.iter().filter(|&&pass| pass == 1).count() > 5,
            "{late:?}"
        );
    }

    #[test]
    fn passes_respect_the_context_and_the_runner() {
        let text = vec![5; 40];
        let mut script = Script::new(text.clone(), &[]);
        script.capacity = 40;
        script.pass = 3;
        let mut look = Lookahead::new(7, true);
        // The last token fills the context and leaves no room for a draft.
        assert_eq!(decode(&mut script, 6, 34, &mut look, |_| None).len(), 34);
        assert!(script.passes.iter().all(|&pass| pass <= 3));
        assert_eq!(script.position(), 40);

        let mut look = Lookahead::new(0, true);
        let mut script = Script::new(text, &[]);
        decode(&mut script, 6, 10, &mut look, |_| None);
        assert_eq!(script.passes, vec![1; 10]);
        assert!(look.advance(&mut script, &[]).is_err());
    }
}
