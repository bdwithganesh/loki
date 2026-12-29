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
//! Guesses come from three places: the draft block of the model (next-token
//! prediction), which is right most of the time for one token; a small draft model,
//! which guesses several tokens but takes time of its own; and earlier occurrences of
//! the most recent tokens, which continue it for free and pay off when the output
//! repeats or quotes something.

use crate::sampler::{Rng, Shortlist, Taste};
use crate::EngineError;

/// A predicted token and its probability in the draft block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Draft {
    pub token: u32,
    pub probability: f32,
}

/// What has to be known after each token of a pass.
#[derive(Debug, Clone, Copy)]
pub enum Need<'a> {
    /// The most likely token.
    Greedy,
    /// Enough for a choice like this, in [`Speculation::lists`], or else the logits.
    Choice(&'a Taste),
    /// The logits of all tokens.
    Logits,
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
    /// The likely tokens after each token, if [`Need::Choice`] asked for them and they are
    /// enough. The logits are not there then.
    pub lists: Vec<Shortlist>,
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
    /// Whether drafts come from a model of its own, which takes time for them but
    /// guesses several tokens in a row.
    fn has_draft_model(&self) -> bool {
        false
    }
    /// Time that a draft of `count` tokens takes, and a pass with `tokens`, relative to
    /// a pass with one token.
    fn draft_time(&self, _count: usize) -> f32 {
        0.0
    }
    fn pass_time(&self, tokens: usize) -> f32 {
        1.0 + 0.2 * tokens.saturating_sub(1) as f32
    }
    /// Predict up to `count` tokens after `anchor`, the next token of the
    /// sequence, which has not been forwarded yet. With `taste` the tokens after it are
    /// going to be chosen, if not always the most likely one.
    fn draft(
        &mut self,
        anchor: u32,
        count: usize,
        taste: Option<&Taste>,
    ) -> Result<Vec<Draft>, EngineError>;
    /// How likely each guess among the tokens of the next `speculate` is reached and right.
    fn expect(&mut self, _chances: &[f32]) {}
    /// Forward `tokens` from `position()` on, or as many as one pass can hold, and
    /// predict what follows each of them. `rewind` can then drop all but the first
    /// at no cost.
    fn speculate(&mut self, tokens: &[u32], need: Need<'_>) -> Result<Speculation, EngineError>;
    /// Logits after each token of the last `speculate` that asked for them.
    fn logit_rows(&self) -> &[f32];
}

/// Tokens a pass can hold at most.
const MAX_PASS_TOKENS: usize = 8;
/// Shortest and longest repeated context that a continuation is copied from.
const LOOKUP_MIN: usize = 3;
const LOOKUP_MAX: usize = 16;
/// History length above which `Lookahead::look_up` switches from a reverse linear scan
/// to an incremental 3-gram chain index.
const LOOKUP_INDEX_THRESHOLD: usize = 2048;
/// Hash buckets for the 3-gram lookup index (power of two; 512 KiB).
const LOOKUP_TABLE_LEN: usize = 1 << 17;
const LOOKUP_TABLE_MASK: usize = LOOKUP_TABLE_LEN - 1;
/// Most recent occurrences of the trailing 3-gram checked per lookup.
const LOOKUP_MAX_PROBES: usize = 128;
/// A copied token is forwarded if it is expected to be reached and right with at
/// least this probability: an extra token makes a pass about 20 % longer and an
/// accepted one saves half a pass.
const LOOKUP_WORTH: f32 = 0.4;
/// Weight of the latest outcome in the hit rates of the lookup, and what an
/// unused match adds to its rate, so that a bad source is tried again later.
const LOOKUP_RATE_STEP: f32 = 0.1;
const LOOKUP_RECOVERY: f32 = 0.01;
/// With this hit rate, copied tokens take the place of those of a draft model.
const LOOKUP_ALONE: f32 = 0.8;
/// Weight of the latest pass in what is known about a draft model.
const DRAFT_STEP: f32 = 0.06;
/// Drafts are too sure of themselves. This power of their probability was closest to the
/// truth in 8,000 guesses for thinking models, with and without random choices.
const DRAFT_POWER: f32 = 1.4;
/// Tokens to go without a draft model that does not pay off, at first and at most.
const DRAFT_PAUSES: (usize, usize) = (16, 256);

/// Whether a draft model is worth its time for the text at hand.
#[derive(Debug, Clone)]
struct DraftHabits {
    /// Tokens to ask for.
    count: usize,
    /// Tokens and time of recent passes with a draft.
    tokens: f32,
    time: f32,
    /// How often a guess is right, relative to a power of the probability that the draft
    /// gives it, see [`DRAFT_POWER`].
    trust: f32,
    /// Tokens until the next draft, and how many there will be if that one fails.
    pause: usize,
    next_pause: usize,
    /// Time of the last pass and the guesses of a draft in it, with their probability.
    last: Option<(f32, Vec<f32>)>,
}

impl Default for DraftHabits {
    fn default() -> Self {
        Self {
            count: 4,
            tokens: 2.0,
            time: 1.5,
            trust: 0.97,
            pause: 0,
            next_pause: DRAFT_PAUSES.0,
            last: None,
        }
    }
}

impl DraftHabits {
    /// How likely a guess is right that the draft gives this probability.
    fn chance(&self, probability: f32) -> f32 {
        (probability.powf(DRAFT_POWER) * self.trust).min(1.0)
    }

    /// How many guesses to ask for, up to `room`: all if they cost next to nothing.
    fn ask(&self, room: usize, runner: &impl SpeculativeRunner) -> usize {
        let count = self.count.min(room);
        let time = |count: usize| runner.draft_time(count) + runner.pass_time(count + 1);
        if time(room) <= 1.1 * time(count) {
            room
        } else {
            count
        }
    }

    /// Only the first `guesses` were in the last pass.
    fn ran(&mut self, guesses: usize) {
        if let Some((_, drafts)) = &mut self.last {
            drafts.truncate(guesses);
        }
    }

    /// How many of `drafts` a pass should take: as many as give the most tokens in the
    /// least time.
    fn worth(&self, drafts: &[Draft], runner: &impl SpeculativeRunner) -> usize {
        let mut best = (0, 0.0);
        let (mut reached, mut tokens) = (1.0, 1.0);
        for count in 1..=drafts.len() {
            reached *= self.chance(drafts[count - 1].probability);
            tokens += reached;
            let time = runner.draft_time(drafts.len()) + runner.pass_time(count + 1);
            if tokens / time > best.1 {
                best = (count, tokens / time);
            }
        }
        best.0
    }

    /// Learn from the last pass, of whose guesses the first `accepted` were right.
    fn learn(&mut self, accepted: usize) {
        let Some((time, drafts)) = self.last.take() else {
            return;
        };
        // Copied tokens may follow the drafts.
        let accepted = accepted.min(drafts.len());
        let learn = |known: &mut f32, new: f32| *known += DRAFT_STEP * (new - *known);
        learn(&mut self.tokens, 1.0 + accepted as f32);
        learn(&mut self.time, time);
        for (index, probability) in drafts.iter().enumerate().take(accepted + 1) {
            let right = if index < accepted { 1.0 } else { 0.0 };
            self.trust += DRAFT_STEP * (right - self.chance(*probability));
            self.trust = self.trust.clamp(0.4, 1.2);
        }
        // Ask for a few more than have been of use.
        self.count = (accepted + 3).max(self.count - 1).max(3);
        if self.tokens < self.time {
            self.pause = self.next_pause;
            self.next_pause = (2 * self.next_pause).min(DRAFT_PAUSES.1);
            // The next draft gets a new chance, but not many.
            (self.tokens, self.time) = (1.6, 1.5);
        } else if self.tokens > 1.2 * self.time {
            self.next_pause = DRAFT_PAUSES.0;
        }
    }
}

/// Incremental 3-gram chain index over long token histories so prompt lookup stays
/// O(1) per decode round instead of scanning hundreds of thousands of tokens linearly.
#[derive(Debug, Clone, Default)]
struct NgramIndex {
    head: Vec<u32>,
    prev: Vec<u32>,
    indexed_len: usize,
    first_token: u32,
    last_token: u32,
}

impl NgramIndex {
    fn hash3(a: u32, b: u32, c: u32) -> usize {
        let mut x = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (c as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((x ^ (x >> 27)) as usize) & LOOKUP_TABLE_MASK
    }

    fn update(&mut self, history: &[u32]) {
        if history.len() <= LOOKUP_MIN {
            return;
        }
        let diverged = self.indexed_len > history.len()
            || (self.indexed_len > 0
                && (history[0] != self.first_token
                    || history[self.indexed_len - 1] != self.last_token));
        if diverged {
            self.head.fill(0);
            self.prev.clear();
            self.indexed_len = 0;
        }
        if self.head.is_empty() {
            self.head.resize(LOOKUP_TABLE_LEN, 0);
        }
        let start_end = self.indexed_len.max(LOOKUP_MIN);
        if start_end < history.len() {
            self.prev.resize(history.len(), 0);
            for end in start_end..history.len() {
                let h = Self::hash3(history[end - 3], history[end - 2], history[end - 1]);
                self.prev[end] = self.head[h];
                self.head[h] = end as u32;
            }
            self.indexed_len = history.len();
            self.first_token = history[0];
            self.last_token = history[history.len() - 1];
        }
    }

    fn best_match(&mut self, history: &[u32], tail: &[u32]) -> (usize, usize) {
        if tail.len() < LOOKUP_MIN || history.len() <= LOOKUP_MIN {
            return (0, 0);
        }
        self.update(history);
        let mut best = (0, 0);
        let mut cur = self.head[Self::hash3(tail[2], tail[1], tail[0])] as usize;
        let mut probes = 0usize;
        while cur >= LOOKUP_MIN && probes < LOOKUP_MAX_PROBES {
            probes += 1;
            if history[cur - 1] == tail[0]
                && history[cur - 2] == tail[1]
                && history[cur - 3] == tail[2]
            {
                let mut length = LOOKUP_MIN;
                let max_len = tail.len().min(cur);
                while length < max_len && history[cur - 1 - length] == tail[length] {
                    length += 1;
                }
                if length > best.0 {
                    best = (length, cur);
                    if length == LOOKUP_MAX {
                        break;
                    }
                }
            }
            cur = self.prev[cur] as usize;
        }
        best
    }
}

/// See the module documentation.
#[derive(Debug, Clone)]
pub struct Lookahead {
    max_drafts: usize,
    need_logits: bool,
    /// How the sampler is going to choose, if not the most likely token.
    taste: Option<Taste>,
    /// Nothing else decides about the tokens.
    only_taste: bool,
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
    habits: DraftHabits,
    index: NgramIndex,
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
            taste: None,
            only_taste: false,
            tokens: Vec::new(),
            start: 0,
            row: 0,
            ahead: Speculation::default(),
            copied: None,
            rates: [0.35, 0.6, 0.85],
            habits: DraftHabits::default(),
            index: NgramIndex::default(),
            rounds: 0,
            offered: 0,
            accepted: 0,
        }
    }

    /// Tell how the sampler is going to choose the tokens after the next [`Self::advance`],
    /// so that guesses can be chosen in the same way. If `only` that decides,
    /// [`Self::choose`] may do it without the logits.
    pub fn expect(&mut self, taste: Option<Taste>, only: bool) {
        self.taste = taste;
        self.only_taste = only;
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
        self.habits.learn(self.row);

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
        // How likely each guess is right if the ones before it are.
        let mut chances = Vec::new();
        if runner.has_draft_model() {
            for draft in self.model_drafts(runner, history, token, room)? {
                tokens.push(draft.token);
                chances.push(self.habits.chance(draft.probability));
            }
        } else if room > 0 {
            let draft = match known {
                Some(draft) => Some(draft),
                None if runner.can_draft() => runner
                    .draft(token, 1, self.taste.as_ref())?
                    .first()
                    .copied(),
                None => None,
            };
            if let Some(draft) = draft {
                tokens.push(draft.token);
                chances.push(draft.probability);
            }
        }
        let first_copy = tokens.len();
        let copied = self.look_up(history, &tokens[1..], room + 1 - first_copy);
        if let Some((class, copies)) = copied {
            tokens.extend_from_slice(copies);
            chances.resize(tokens.len() - 1, self.rates[class]);
            self.copied = Some((first_copy, class));
        }
        let mut reached = 1.0;
        for chance in &mut chances {
            reached *= *chance;
            *chance = reached;
        }
        runner.expect(&chances);

        let need = match &self.taste {
            _ if !self.need_logits => Need::Greedy,
            Some(taste) if self.only_taste => Need::Choice(taste),
            _ => Need::Logits,
        };
        self.ahead = runner.speculate(&tokens, need)?;
        tokens.truncate(self.ahead.greedy.len());
        self.habits.ran(tokens.len() - 1);
        self.start = pos;
        self.row = 0;
        self.rounds += 1;
        self.offered += tokens.len() - 1;
        self.tokens = tokens;
        Ok(())
    }

    /// Guesses of a draft model for what follows `token`, the last one of `history`.
    fn model_drafts(
        &mut self,
        runner: &mut impl SpeculativeRunner,
        history: &[u32],
        token: u32,
        room: usize,
    ) -> Result<Vec<Draft>, EngineError> {
        if self.habits.pause > 0 {
            self.habits.pause -= 1;
            return Ok(Vec::new());
        }
        // Text that repeats needs no model.
        let copied = self.look_up(history, &[], room);
        let sure = copied.is_some_and(|(class, _)| self.rates[class] >= LOOKUP_ALONE);
        let count = self.habits.ask(room, runner);
        if sure || count == 0 || !runner.can_draft() {
            return Ok(Vec::new());
        }
        let mut drafts = runner.draft(token, count, self.taste.as_ref())?;
        if drafts.is_empty() {
            return Ok(Vec::new());
        }
        let time = runner.draft_time(drafts.len());
        drafts.truncate(self.habits.worth(&drafts, runner));
        let time = time + runner.pass_time(1 + drafts.len());
        let sure = drafts.iter().map(|draft| draft.probability).collect();
        self.habits.last = Some((time, sure));
        Ok(drafts)
    }

    /// Whether [`Self::logits`] is available.
    pub fn has_logits(&self) -> bool {
        self.need_logits && self.ahead.lists.is_empty()
    }

    /// The token after the last one given to `advance`, chosen with `rng` as
    /// [`Self::expect`] said. `None` if that takes the logits.
    pub fn choose(&self, rng: &mut Rng) -> Option<u32> {
        let list = self.ahead.lists.get(self.row)?;
        self.taste.as_ref()?.pick(list, rng)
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
        if room == 0 || history.len() <= LOOKUP_MIN {
            return None;
        }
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
        if tail.len() < LOOKUP_MIN {
            return None;
        }
        let best = if history.len() > LOOKUP_INDEX_THRESHOLD {
            self.index.best_match(history, &tail)
        } else {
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
            best
        };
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
        /// Drafts come from a model of its own.
        model: bool,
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
                model: false,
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
        fn has_draft_model(&self) -> bool {
            self.model
        }
        fn draft_time(&self, count: usize) -> f32 {
            0.1 + 0.02 * count as f32
        }
        fn pass_time(&self, tokens: usize) -> f32 {
            0.9 + 0.1 * tokens as f32
        }
        fn draft(
            &mut self,
            anchor: u32,
            count: usize,
            _taste: Option<&Taste>,
        ) -> Result<Vec<Draft>, EngineError> {
            self.draft_calls += 1;
            let mut seen = self.seen.clone();
            seen.push(anchor);
            let mut drafts = Vec::new();
            for _ in 0..if self.model { count } else { 1 } {
                drafts.push(self.drafted(&seen));
                seen.push(drafts[drafts.len() - 1].token);
            }
            Ok(drafts)
        }
        fn speculate(
            &mut self,
            tokens: &[u32],
            need: Need<'_>,
        ) -> Result<Speculation, EngineError> {
            assert!(self.seen.len() + tokens.len() <= self.capacity);
            let mut out = Speculation::default();
            self.rows.clear();
            for &token in &tokens[..tokens.len().min(self.pass)] {
                self.seen.push(token);
                let greedy = self.next(&self.seen);
                out.greedy.push(greedy);
                if self.drafting && !self.model {
                    let mut seen = self.seen.clone();
                    seen.push(greedy);
                    out.drafts.push(self.drafted(&seen));
                }
                if !matches!(need, Need::Greedy) {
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
    fn a_draft_model_guesses_more_while_it_is_right_and_rests_when_it_is_not() {
        let mut script = Script::new(unique(45), &[20]);
        script.model = true;
        let mut look = Lookahead::new(7, true);
        assert_eq!(
            decode(&mut script, 3, 40, &mut look, |_| None),
            unique(45)[3..43]
        );
        assert!(script.passes.contains(&8), "{:?}", script.passes);
        assert!(script.passes.len() < 12, "{:?}", script.passes);

        let all: Vec<usize> = (0..400).collect();
        let text: Vec<u32> = (0..410).map(|i| (i * i * 7 + i / 3) % 48).collect();
        let mut script = Script::new(text.clone(), &all);
        script.model = true;
        let mut look = Lookahead::new(7, false);
        assert_eq!(
            decode(&mut script, 3, 390, &mut look, |_| None),
            text[3..393]
        );
        assert!(script.draft_calls < 60, "{} drafts", script.draft_calls);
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

    #[test]
    fn long_history_ngram_index_matches_linear_lookup_and_handles_growth() {
        // Build a history above LOOKUP_INDEX_THRESHOLD with a unique repeated pattern
        // early on, a longer repeat later, and incremental decode growth.
        let mut history: Vec<u32> = (0..4_000u32).map(|i| 100 + (i % 997)).collect();
        let pattern = [10u32, 11, 12, 13, 14, 15, 16, 17];
        history[500..508].copy_from_slice(&pattern);
        history[508..512].copy_from_slice(&[70, 71, 72, 73]);
        history[3_100..3_108].copy_from_slice(&pattern);
        history[3_108..3_112].copy_from_slice(&[80, 81, 82, 83]);
        // Append the pattern prefix so the latest occurrence (3100) must win.
        history.extend_from_slice(&pattern);

        let mut look = Lookahead::new(4, false);
        let (class, copies) = look.look_up(&history, &[], 4).expect("match found");
        assert_eq!(class, 1); // length 8 -> class 1 (initial rate 0.6 -> worth 1 token)
        assert_eq!(copies, &[80]);

        // Grow history incrementally with a brand new longer match (length 10) and confirm
        // the incremental update picks it up without rebuilding from scratch.
        let longer = [20u32, 21, 22, 23, 24, 25, 26, 27, 28, 29];
        history.extend_from_slice(&longer);
        history.extend_from_slice(&[90, 91, 92, 93]);
        history.extend_from_slice(&longer);
        let (class2, copies2) = look.look_up(&history, &[], 4).expect("longer match found");
        assert_eq!(class2, 2); // length 10 -> class 2 (rate 0.85 -> worth 4 tokens)
        assert_eq!(copies2, &[90, 91, 92, 93]);

        // Test draft continuation lookup (`drafts` non-empty).
        let base_len = history.len() - 1;
        let (class3, copies3) = look
            .look_up(&history[..base_len], &[29], 4)
            .expect("draft match found");
        assert_eq!(class3, 2);
        assert_eq!(copies3, &[90, 91, 92, 93]);

        // Test shrinking/diverging history cleanly rebuilds the index.
        let mut alt: Vec<u32> = (0..3_000u32).map(|i| 500 + (i % 701)).collect();
        alt[100..110].copy_from_slice(&longer);
        alt[110..114].copy_from_slice(&[61, 62, 63, 64]);
        alt.extend_from_slice(&longer);
        let (class4, copies4) = look.look_up(&alt, &[], 4).expect("rebuilt match found");
        assert_eq!(class4, 2);
        assert_eq!(copies4, &[61, 62, 63, 64]);
    }
}
