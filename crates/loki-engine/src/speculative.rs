//! Speculative decoding helpers: mode selection, prompt-lookup n-gram
//! drafting, adaptive cost-based drafting gate and greedy verification over
//! batched target logits.
//!
//! Speculation is only applied to deterministic greedy requests
//! (`temperature <= 0` or `top_k == 1`). A draft token is accepted only when
//! it equals the target's greedy choice under the exact same logits and
//! penalties, so outputs are identical to non-speculative decoding; the
//! verification math itself lives in [`verify_greedy`] and is unit tested with
//! synthetic logits.

use serde::{Deserialize, Serialize};

use crate::sampler::{greedy_token, SamplingParams};
use crate::EngineError;

/// Default maximum number of draft tokens proposed per speculative round.
pub const DEFAULT_DRAFT_MAX: usize = 6;
/// Hard upper bound on drafts per round. The verification batch feeds one
/// chunk of at most this many tokens (the GPU batch matvec tile is 8 tokens).
pub const SPEC_MAX_DRAFTS: usize = 8;

/// Shortest prompt-lookup n-gram length.
pub const PROMPT_LOOKUP_MIN_NGRAM: usize = 2;
/// Longest prompt-lookup n-gram length.
pub const PROMPT_LOOKUP_MAX_NGRAM: usize = 4;

/// Non-speculative tokens generated after an unproductive round before the
/// drafter is probed again (doubles on each consecutive failure).
pub const GATE_COOLDOWN_BASE: usize = 48;
/// Upper bound on the adaptive cooldown.
pub const GATE_COOLDOWN_MAX: usize = 128;
/// Consecutive unproductive rounds after which drafting is disabled for the
/// rest of the request (a productive round resets the counter).
pub const GATE_MAX_UNPRODUCTIVE: u32 = 4;
/// Safety margin on the measured-cost profitability test for ordinary rounds:
/// a round must be at least 25% cheaper than the accepted tokens' ordinary
/// single-token forwards to count as productive.
pub const GATE_PROFIT_MARGIN: f64 = 1.25;
/// Looser margin for high-acceptance rounds (at least 75% of drafts accepted,
/// i.e. `accepted * 4 >= proposed * 3`): such rounds are structurally close to
/// linear speedup, so a small timing spike should not trigger a backoff.
pub const GATE_PROFIT_MARGIN_STRONG: f64 = 1.05;

/// Speculative decoding mode.
///
/// None of the modes changes the output. By default only models with their own
/// next-token prediction speculate; the other drafters are opt-in because even
/// with adaptive gating an occasional unproductive probe adds measurable overhead
/// to short non-repetitive prompts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpeculativeMode {
    /// `Mtp` if the model and its backend support it, otherwise `Off`.
    #[default]
    Default,
    /// Never speculate.
    Off,
    /// Prompt-lookup drafting, or the draft GGUF model when `draft_model` is
    /// configured.
    Auto,
    /// Prompt-lookup n-gram drafting (model-agnostic, no draft model).
    Prompt,
    /// Draft GGUF model (`draft_model` is required).
    Draft,
    /// Multi-token prediction: the model's own next-token prediction block plus
    /// lookup of repeated text (Qwen4 on the GPU). Applies to every request, see
    /// [`crate::lookahead`].
    Mtp,
}

impl SpeculativeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            SpeculativeMode::Default => "default",
            SpeculativeMode::Off => "off",
            SpeculativeMode::Auto => "auto",
            SpeculativeMode::Prompt => "prompt",
            SpeculativeMode::Draft => "draft",
            SpeculativeMode::Mtp => "mtp",
        }
    }

    /// Whether the caller asked for speculation, as opposed to accepting it.
    pub fn is_requested(self) -> bool {
        !matches!(self, SpeculativeMode::Default | SpeculativeMode::Off)
    }

    /// Parse a mode name (case-insensitive). Accepts `prompt-lookup` / `lookup`
    /// as aliases for `prompt`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "default" => Some(SpeculativeMode::Default),
            "off" | "none" | "disabled" => Some(SpeculativeMode::Off),
            "mtp" => Some(SpeculativeMode::Mtp),
            "auto" => Some(SpeculativeMode::Auto),
            "prompt" | "lookup" | "prompt-lookup" | "prompt_lookup" => {
                Some(SpeculativeMode::Prompt)
            }
            "draft" | "model" | "draft-model" | "draft_model" => Some(SpeculativeMode::Draft),
            _ => None,
        }
    }
}

impl std::fmt::Display for SpeculativeMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Prompt-lookup drafter: propose up to `max_drafts` tokens that followed the
/// most recent earlier occurrence of a suffix of `history`.
///
/// `history` is the accepted token stream (prompt plus generated tokens). The
/// longest n-gram (`PROMPT_LOOKUP_MAX_NGRAM` down to `PROMPT_LOOKUP_MIN_NGRAM`)
/// wins; among equal-length matches the most recent one wins. A match must
/// start strictly before the current suffix (`s + n < history.len()`), so the
/// suffix never matches itself; the proposal is the continuation
/// `history[s + n .. s + n + max_drafts]` clipped to the known history.
pub fn prompt_lookup(history: &[u32], max_drafts: usize) -> Vec<u32> {
    if max_drafts == 0 || history.len() <= PROMPT_LOOKUP_MIN_NGRAM {
        return Vec::new();
    }
    let len = history.len();
    let max_n = PROMPT_LOOKUP_MAX_NGRAM.min(len - 1);
    for n in (PROMPT_LOOKUP_MIN_NGRAM..=max_n).rev() {
        let tail = &history[len - n..];
        // Candidate start positions 0..=len-n-1 (strictly earlier than the tail).
        let mut s = len - n - 1;
        loop {
            if &history[s..s + n] == tail {
                let start = s + n;
                let end = start.saturating_add(max_drafts).min(len);
                return history[start..end].to_vec();
            }
            if s == 0 {
                break;
            }
            s -= 1;
        }
    }
    Vec::new()
}

/// Adaptive cost-based gating for speculative drafting.
///
/// A verification round is only worth keeping when the time it took to
/// propose + verify the drafts is smaller than the time the accepted drafts
/// would have cost as ordinary single-token forwards (see
/// [`round_is_profitable`]). That test self-calibrates to the backend (CPU,
/// full GPU or hybrid), model size and draft length without hard-coded speed
/// assumptions.
///
/// - A productive round keeps drafting active and clears the failure streak.
/// - An unproductive round (zero accepted drafts, or measured savings below
///   the safety margin) starts a cooldown measured in non-speculative tokens;
///   after the cooldown one probe round is allowed.
/// - Each consecutive unproductive round doubles the cooldown (capped at
///   `GATE_COOLDOWN_MAX`); after `GATE_MAX_UNPRODUCTIVE` in a row drafting is
///   disabled for the rest of the request. A short request therefore wastes
///   at most one unproductive round.
#[derive(Debug, Clone)]
pub struct DraftGate {
    enabled: bool,
    cooldown_left: usize,
    unproductive: u32,
    soft_unproductive: u32,
}

impl Default for DraftGate {
    fn default() -> Self {
        Self::new()
    }
}

impl DraftGate {
    pub fn new() -> Self {
        Self {
            enabled: true,
            cooldown_left: 0,
            unproductive: 0,
            soft_unproductive: 0,
        }
    }

    /// Whether the next round may draft.
    pub fn allows_draft(&self) -> bool {
        self.enabled && self.cooldown_left == 0
    }

    /// Call once per non-speculatively generated token to count down a
    /// cooldown.
    pub fn note_single_token(&mut self) {
        if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
        }
    }

    /// Remaining non-speculative tokens before the next probe.
    pub fn cooldown_left(&self) -> usize {
        self.cooldown_left
    }

    /// Whether drafting was disabled for the rest of the request.
    pub fn disabled_for_request(&self) -> bool {
        !self.enabled
    }

    /// Record whether the last verification round paid off.
    ///
    /// `strong_acceptance` marks rounds where at least 75% of the proposed
    /// drafts were accepted. Those are treated as productive unless the
    /// measured-cost test fails twice in a row, so a single timing spike does
    /// not shut down a drafter that is clearly hitting.
    pub fn record_round(&mut self, productive: bool, strong_acceptance: bool) {
        if !self.enabled {
            return;
        }
        if productive {
            self.unproductive = 0;
            self.soft_unproductive = 0;
            self.cooldown_left = 0;
            return;
        }
        if strong_acceptance {
            self.soft_unproductive = self.soft_unproductive.saturating_add(1);
            if self.soft_unproductive < 2 {
                return;
            }
            self.soft_unproductive = 0;
        } else {
            self.soft_unproductive = 0;
        }
        self.unproductive = self.unproductive.saturating_add(1);
        if self.unproductive >= GATE_MAX_UNPRODUCTIVE {
            self.enabled = false;
            self.cooldown_left = 0;
            return;
        }
        let shift = (self.unproductive - 1).min(3);
        self.cooldown_left = (GATE_COOLDOWN_BASE << shift).min(GATE_COOLDOWN_MAX);
    }
}

/// Whether a round accepted at least 75% of the proposed drafts.
pub fn is_strong_acceptance(accepted: usize, proposed: usize) -> bool {
    proposed > 0 && accepted * 4 >= proposed * 3
}

/// Decide whether a verification round paid for itself.
///
/// `round_compute_ms` is the time spent proposing + verifying the drafts
/// (target batch forward, logits readback and draft computation);
/// `single_forward_ms` is the estimated time of one ordinary single-token
/// target forward. A round that accepts `accepted` drafts emits `accepted + 1`
/// tokens, and the final correction/bonus token is itself a single forward, so
/// the round wins when `round_compute_ms < accepted * single_forward_ms`
/// (with a safety margin). A round with zero accepted drafts never wins.
pub fn round_is_profitable(
    accepted: usize,
    proposed: usize,
    round_compute_ms: f64,
    single_forward_ms: f64,
) -> bool {
    if accepted == 0 || single_forward_ms <= 0.0 {
        return false;
    }
    let margin = if is_strong_acceptance(accepted, proposed) {
        GATE_PROFIT_MARGIN_STRONG
    } else {
        GATE_PROFIT_MARGIN
    };
    round_compute_ms * margin < accepted as f64 * single_forward_ms
}

/// Result of greedy verification of a draft batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyOutcome {
    /// Number of draft tokens accepted (`0..=drafts.len()`).
    pub accepted: usize,
    /// Tokens the target emits in order: the accepted drafts followed by the
    /// target's correction token (on a mismatch) or bonus token (when every
    /// draft was accepted). Always `accepted + 1` tokens.
    pub tokens: Vec<u32>,
}

/// Verify `drafts` against the target's greedy choices.
///
/// - `logits` is the target distribution for the next position (given all
///   previously accepted tokens); it is mutated in place exactly like
///   `sample_token` would (NaN cleanup and penalties).
/// - `counts` holds token counts for prompt + accepted tokens before this
///   round and is not modified; a working copy is advanced as drafts are
///   accepted, mirroring sequential decoding.
/// - `rows` is flattened `[drafts.len(), n_vocab]` target logits: row `i` is
///   the distribution after feeding `drafts[0..=i]`.
///
/// Draft `i` is accepted iff it equals the target's greedy token at that
/// position (same `greedy_token` path as `sample_token` for greedy requests).
pub fn verify_greedy(
    logits: &mut [f32],
    counts: &[u32],
    drafts: &[u32],
    rows: &[f32],
    params: &SamplingParams,
    n_vocab: usize,
) -> Result<VerifyOutcome, EngineError> {
    if drafts.is_empty() {
        return Err(EngineError::Inference(
            "verify_greedy requires at least one draft token".to_string(),
        ));
    }
    if n_vocab == 0 || logits.len() != n_vocab {
        return Err(EngineError::Inference(format!(
            "verify_greedy: logits length {} does not match n_vocab {n_vocab}",
            logits.len()
        )));
    }
    let expected_rows = drafts.len().checked_mul(n_vocab).ok_or_else(|| {
        EngineError::Inference("verify_greedy: logits row size overflow".to_string())
    })?;
    if rows.len() != expected_rows {
        return Err(EngineError::Inference(format!(
            "verify_greedy: got {} logits values for {} drafts x {} vocab",
            rows.len(),
            drafts.len(),
            n_vocab
        )));
    }
    let mut work: Vec<u32> = counts.to_vec();
    if work.len() < n_vocab {
        work.resize(n_vocab, 0);
    }
    let mut tokens: Vec<u32> = Vec::with_capacity(drafts.len() + 1);
    let mut scratch: Vec<f32> = vec![0.0; n_vocab];

    let first = greedy_token(logits, &work, params)?;
    if drafts[0] != first {
        tokens.push(first);
        return Ok(VerifyOutcome {
            accepted: 0,
            tokens,
        });
    }
    tokens.push(drafts[0]);
    work[first as usize] = work[first as usize].saturating_add(1);

    for (i, &draft) in drafts.iter().enumerate().skip(1) {
        let row = &rows[(i - 1) * n_vocab..i * n_vocab];
        scratch.copy_from_slice(row);
        let target = greedy_token(&mut scratch, &work, params)?;
        if draft == target {
            tokens.push(draft);
            work[target as usize] = work[target as usize].saturating_add(1);
        } else {
            tokens.push(target);
            return Ok(VerifyOutcome {
                accepted: i,
                tokens,
            });
        }
    }

    // Every draft matched: emit one bonus token from the last verification row.
    let last = &rows[(drafts.len() - 1) * n_vocab..drafts.len() * n_vocab];
    scratch.copy_from_slice(last);
    let bonus = greedy_token(&mut scratch, &work, params)?;
    tokens.push(bonus);
    Ok(VerifyOutcome {
        accepted: drafts.len(),
        tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(winner: usize, n_vocab: usize) -> Vec<f32> {
        let mut r = vec![-10.0f32; n_vocab];
        r[winner] = 10.0;
        r
    }

    #[test]
    fn mode_parsing_and_display() {
        for (s, m) in [
            ("default", SpeculativeMode::Default),
            ("off", SpeculativeMode::Off),
            ("mtp", SpeculativeMode::Mtp),
            ("AUTO", SpeculativeMode::Auto),
            ("prompt", SpeculativeMode::Prompt),
            ("prompt-lookup", SpeculativeMode::Prompt),
            ("draft", SpeculativeMode::Draft),
        ] {
            assert_eq!(SpeculativeMode::parse(s), Some(m));
            assert_eq!(m.as_str(), m.to_string());
        }
        assert_eq!(SpeculativeMode::parse("bogus"), None);
        assert_eq!(SpeculativeMode::default(), SpeculativeMode::Default);
        assert!(!SpeculativeMode::Default.is_requested());
        assert!(!SpeculativeMode::Off.is_requested());
        assert!(SpeculativeMode::Mtp.is_requested());
    }

    #[test]
    fn prompt_lookup_finds_recent_longest_match() {
        // 4-gram [4,5,1,2] occurred earlier and was followed by [3,4,5,1,2].
        let history = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];
        assert_eq!(prompt_lookup(&history, 4), vec![3, 4, 5, 1]);
        assert_eq!(prompt_lookup(&history, 8), vec![3, 4, 5, 1, 2]);
    }

    #[test]
    fn prompt_lookup_prefers_most_recent_of_same_length() {
        // Suffix [7,8] occurs earlier at index 1 (followed by 9,4,5) and at
        // index 6 (followed by 5,4,6); the more recent occurrence wins.
        let history = vec![3, 7, 8, 9, 4, 5, 7, 8, 5, 4, 6, 7, 8];
        assert_eq!(prompt_lookup(&history, 3), vec![5, 4, 6]);
    }

    #[test]
    fn prompt_lookup_falls_back_to_shorter_ngrams() {
        // No 4-gram match; the 3-gram [1,2,3] occurred at index 5 followed by [5,1,2].
        let history = vec![1, 2, 3, 4, 9, 1, 2, 3, 5, 1, 2, 3];
        assert_eq!(prompt_lookup(&history, 3), vec![5, 1, 2]);
    }

    #[test]
    fn prompt_lookup_no_match_returns_empty() {
        assert!(prompt_lookup(&[1, 2, 3, 4, 5], 3).is_empty());
        assert!(prompt_lookup(&[1, 2], 3).is_empty());
        assert!(prompt_lookup(&[], 3).is_empty());
        assert!(prompt_lookup(&[1, 2, 3], 0).is_empty());
    }

    #[test]
    fn prompt_lookup_never_matches_the_tail_against_itself() {
        // A run of identical tokens may only propose what is actually known to
        // follow an earlier occurrence (here a single token), never extra
        // copies synthesized by overlapping the tail with itself.
        assert_eq!(prompt_lookup(&[7, 7, 7, 7, 7], 4), vec![7]);
        assert_eq!(prompt_lookup(&[7, 7, 7, 7, 7, 7], 4), vec![7]);
        assert_eq!(prompt_lookup(&[1, 2, 1, 2], 4), vec![1, 2]);
    }

    #[test]
    fn gate_backs_off_probes_and_disables() {
        let mut gate = DraftGate::new();
        assert!(gate.allows_draft());
        // First unproductive round starts the first cooldown.
        gate.record_round(false, false);
        assert!(!gate.allows_draft());
        assert_eq!(gate.cooldown_left(), GATE_COOLDOWN_BASE);
        for _ in 0..GATE_COOLDOWN_BASE - 1 {
            gate.note_single_token();
            assert!(!gate.allows_draft());
        }
        gate.note_single_token();
        assert!(gate.allows_draft());

        // Probe fails again: cooldown doubles.
        gate.record_round(false, false);
        assert!(!gate.allows_draft());
        assert_eq!(
            gate.cooldown_left(),
            (GATE_COOLDOWN_BASE * 2).min(GATE_COOLDOWN_MAX)
        );
        for _ in 0..gate.cooldown_left() {
            gate.note_single_token();
        }
        assert!(gate.allows_draft());

        // Third failure: cooldown doubles again (capped).
        gate.record_round(false, false);
        assert_eq!(
            gate.cooldown_left(),
            (GATE_COOLDOWN_BASE * 4).min(GATE_COOLDOWN_MAX)
        );
        for _ in 0..gate.cooldown_left() {
            gate.note_single_token();
        }
        assert!(gate.allows_draft());

        // Fourth consecutive unproductive round disables drafting for good.
        gate.record_round(false, false);
        assert!(!gate.allows_draft());
        assert!(gate.disabled_for_request());
        assert_eq!(gate.cooldown_left(), 0);
        gate.record_round(true, false);
        assert!(!gate.allows_draft());
    }

    #[test]
    fn gate_productive_round_resets_backoff() {
        let mut gate = DraftGate::new();
        gate.record_round(false, false);
        assert_eq!(gate.cooldown_left(), GATE_COOLDOWN_BASE);
        for _ in 0..GATE_COOLDOWN_BASE {
            gate.note_single_token();
        }
        // A productive probe clears the streak and the cooldown.
        gate.record_round(true, false);
        assert!(gate.allows_draft());
        assert_eq!(gate.cooldown_left(), 0);
        // The next unproductive round starts over at the base cooldown rather
        // than continuing the earlier streak.
        gate.record_round(false, false);
        assert_eq!(gate.cooldown_left(), GATE_COOLDOWN_BASE);
    }

    #[test]
    fn profitability_test_uses_measured_round_cost() {
        // Zero accepted drafts is never profitable.
        assert!(!round_is_profitable(0, 5, 1.0, 10.0));
        // GPU-like weak round: 2 of 5 accepted, ~10 ms verify vs 7 ms single.
        assert!(round_is_profitable(2, 5, 10.0, 7.0)); // 12.5 < 14.0
        assert!(!round_is_profitable(1, 5, 10.0, 7.0)); // 12.5 < 7.0 false
                                                        // CPU-like: batch verify ~27 ms vs 7 ms single forward.
        assert!(round_is_profitable(5, 5, 27.0, 7.0)); // 28.35 < 35.0
        assert!(!round_is_profitable(3, 5, 27.0, 7.0)); // 33.75 < 21.0 false
                                                        // Ordinary rounds keep the 25% margin and reject near-ties.
        assert!(!round_is_profitable(2, 5, 12.5, 7.0)); // 15.6 < 14.0 false
        assert!(!round_is_profitable(4, 8, 28.0, 7.0)); // 35.0 < 28.0 false
                                                        // High-acceptance rounds use the looser 5% margin: 4 of 5 accepted.
        assert!(is_strong_acceptance(4, 5));
        assert!(!is_strong_acceptance(3, 5));
        assert!(round_is_profitable(4, 5, 26.0, 7.0)); // 27.3 < 28.0
        assert!(!round_is_profitable(4, 5, 28.0, 7.0)); // 29.4 < 28.0 false
        assert!(!round_is_profitable(3, 5, 5.0, 0.0));
    }

    #[test]
    fn gate_tolerates_one_timing_spike_on_strong_rounds() {
        let mut gate = DraftGate::new();
        // High-acceptance round measured unproductive once: keep drafting.
        gate.record_round(false, true);
        assert!(gate.allows_draft());
        assert_eq!(gate.cooldown_left(), 0);
        // A productive round clears the soft miss.
        gate.record_round(true, true);
        gate.record_round(false, true);
        assert!(gate.allows_draft());
        // Two consecutive misses on strong rounds start a cooldown.
        gate.record_round(false, true);
        assert!(!gate.allows_draft());
        assert_eq!(gate.cooldown_left(), GATE_COOLDOWN_BASE);
        // Weak-acceptance rounds are not tolerated: strike immediately.
        let mut gate = DraftGate::new();
        gate.record_round(false, false);
        assert!(!gate.allows_draft());
    }

    #[test]
    fn verify_accepts_all_and_emits_bonus() {
        let n = 4;
        let drafts = [1u32, 2];
        let mut rows = Vec::new();
        rows.extend(row(2, n));
        rows.extend(row(3, n));
        let mut logits = row(1, n);
        let counts = [0u32; 4];
        let params = SamplingParams::greedy(8);
        let out = verify_greedy(&mut logits, &counts, &drafts, &rows, &params, n).unwrap();
        assert_eq!(out.accepted, 2);
        assert_eq!(out.tokens, vec![1, 2, 3]);
    }

    #[test]
    fn verify_mismatch_at_first_position_returns_correction() {
        let n = 4;
        let drafts = [1u32, 2];
        let mut rows = Vec::new();
        rows.extend(row(2, n));
        rows.extend(row(3, n));
        let mut logits = row(0, n);
        let counts = [0u32; 4];
        let params = SamplingParams::greedy(8);
        let out = verify_greedy(&mut logits, &counts, &drafts, &rows, &params, n).unwrap();
        assert_eq!(out.accepted, 0);
        assert_eq!(out.tokens, vec![0]);
    }

    #[test]
    fn verify_mismatch_in_middle_stops_at_correction() {
        let n = 4;
        let drafts = [1u32, 2, 3];
        let mut rows = Vec::new();
        rows.extend(row(2, n)); // after draft 1 → next greedy is 2 (draft 2 accepted)
        rows.extend(row(0, n)); // after draft 2 → next greedy is 0 (draft 3 rejected)
        rows.extend(row(3, n)); // unused
        let mut logits = row(1, n);
        let counts = [0u32; 4];
        let params = SamplingParams::greedy(8);
        let out = verify_greedy(&mut logits, &counts, &drafts, &rows, &params, n).unwrap();
        assert_eq!(out.accepted, 2);
        assert_eq!(out.tokens, vec![1, 2, 0]);
    }

    #[test]
    fn verify_applies_penalties_with_accepted_counts_only() {
        // Vocab 3. Drafts [0, 1]. After draft 0 is accepted, token 1 already
        // has count 1 from the prompt plus the accepted draft 0 (count 1), so
        // with frequency_penalty = 2.5 the raw 5.0 for token 1 becomes 2.5,
        // below token 2's 3.0. Draft 1 is rejected and the correction is 2.
        let n = 3;
        let params = SamplingParams {
            max_tokens: 8,
            temperature: 0.0,
            frequency_penalty: 2.5,
            ..SamplingParams::default()
        };
        let mut logits = row(0, n);
        let mut counts = [0u32; 3];
        counts[1] = 1; // token 1 already appeared once in the prompt
                       // Row after draft 0: token 1 raw 5.0, token 2 raw 3.0. The second row
                       // (after draft 1) is unused because draft 1 is rejected.
        let rows = vec![0.0, 5.0, 3.0, 3.0, 0.0, 0.0];
        let drafts = [0u32, 1];
        let out = verify_greedy(&mut logits, &counts, &drafts, &rows, &params, n).unwrap();
        // Draft 0 accepted; draft 1 is rejected because penalized token 1
        // scores 5 - 2.5*1 = 2.5 < 3 (token 2). Correction is token 2.
        assert_eq!(out.accepted, 1);
        assert_eq!(out.tokens, vec![0, 2]);
        // Original counts must be untouched.
        assert_eq!(counts, [0, 1, 0]);
    }

    #[test]
    fn verify_rejects_bad_shapes() {
        let params = SamplingParams::greedy(4);
        let mut logits = vec![1.0, 2.0];
        assert!(verify_greedy(&mut logits, &[], &[], &[], &params, 2).is_err());
        assert!(verify_greedy(&mut logits, &[], &[0], &[1.0], &params, 2).is_err());
        assert!(verify_greedy(&mut logits, &[], &[0], &[1.0, 2.0], &params, 2).is_ok());
        assert!(verify_greedy(&mut logits, &[], &[0], &[1.0, 2.0], &params, 3).is_err());
    }
}
