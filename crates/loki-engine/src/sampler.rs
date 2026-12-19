//! Token sampling: penalties, temperature, top-k, top-p and min-p.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::EngineError;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingParams {
    /// Maximum number of new tokens. `0` means "until EOS or the context is full".
    pub max_tokens: usize,
    /// `0.0` selects greedy decoding.
    pub temperature: f32,
    pub top_p: f32,
    /// `0` disables top-k filtering.
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    /// Ignore the model's own EOS token ids (vLLM/llama.cpp `ignore_eos`).
    pub ignore_eos: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            stop: Vec::new(),
            stop_token_ids: Vec::new(),
            ignore_eos: false,
        }
    }
}

impl SamplingParams {
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            temperature: 0.0,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        let bad = |msg: &str| Err(EngineError::InvalidSampling(msg.to_string()));
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return bad("temperature must be finite and >= 0");
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return bad("top_p must be in (0, 1]");
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p >= 1.0 {
            return bad("min_p must be in [0, 1)");
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return bad("repetition_penalty must be finite and > 0");
        }
        if !self.frequency_penalty.is_finite() || !self.presence_penalty.is_finite() {
            return bad("frequency_penalty and presence_penalty must be finite");
        }
        Ok(())
    }
}

/// Small deterministic PRNG (SplitMix64) so generations are reproducible by seed.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)` with 24 bits of precision.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }
}

fn apply_penalties(logits: &mut [f32], counts: &[u32], params: &SamplingParams) {
    let rep = params.repetition_penalty;
    let freq = params.frequency_penalty;
    let pres = params.presence_penalty;
    if rep == 1.0 && freq == 0.0 && pres == 0.0 {
        return;
    }
    for (i, &c) in counts.iter().enumerate().take(logits.len()) {
        if c == 0 {
            continue;
        }
        let l = &mut logits[i];
        if rep != 1.0 {
            if *l > 0.0 {
                *l /= rep;
            } else {
                *l *= rep;
            }
        }
        *l -= freq * c as f32 + pres;
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

/// Validate a token-id logit bias map for an engine vocabulary.
///
/// Biases must be finite and in `[-100, 100]` (OpenAI's range); token ids must
/// be inside the vocabulary and appear at most once, so repeated entries cannot
/// stack past the ±100 cap. Returns `EngineError::InvalidToken` for an
/// out-of-range id and `EngineError::InvalidSampling` for an invalid bias or a
/// duplicate token id.
pub fn validate_logit_bias(logit_bias: &[(u32, f32)], n_vocab: usize) -> Result<(), EngineError> {
    if logit_bias.is_empty() {
        return Ok(());
    }
    let mut seen = std::collections::HashSet::with_capacity(logit_bias.len());
    for &(id, bias) in logit_bias {
        if id as usize >= n_vocab {
            return Err(EngineError::InvalidToken(id));
        }
        if !bias.is_finite() || !(-100.0..=100.0).contains(&bias) {
            return Err(EngineError::InvalidSampling(
                "logit_bias values must be finite and in [-100, 100]".to_string(),
            ));
        }
        if !seen.insert(id) {
            return Err(EngineError::InvalidSampling(format!(
                "logit_bias contains duplicate token id {id}"
            )));
        }
    }
    Ok(())
}

/// Add token-id biases to `logits` in place.
///
/// This is called on the raw logits before [`crate::grammar::JsonConstraint`]
/// masking (mask-after-bias), so a positive bias can never resurrect a token
/// disallowed by a JSON grammar; masking sets disallowed entries to `-inf`.
pub fn apply_logit_bias(logits: &mut [f32], logit_bias: &[(u32, f32)]) -> Result<(), EngineError> {
    if logit_bias.is_empty() {
        return Ok(());
    }
    validate_logit_bias(logit_bias, logits.len())?;
    for &(id, bias) in logit_bias {
        logits[id as usize] += bias;
    }
    Ok(())
}

/// Whether `sample_token` takes its deterministic greedy branch for `params`
/// (`temperature <= 0` or `top_k == 1`). Such requests do not consume RNG
/// state and are eligible for speculative decoding.
pub fn is_deterministic_greedy(params: &SamplingParams) -> bool {
    params.temperature <= 0.0 || params.top_k == 1
}

/// Replace NaNs with `-inf` and apply repetition/frequency/presence penalties.
fn sanitize_and_penalize(logits: &mut [f32], counts: &[u32], params: &SamplingParams) {
    for l in logits.iter_mut() {
        if l.is_nan() {
            *l = f32::NEG_INFINITY;
        }
    }
    if !counts.is_empty() {
        apply_penalties(logits, counts, params);
    }
}

/// Sanitize NaN logits and apply penalties in place, producing the *effective*
/// logits used for both sampling and log-probability reporting (after logit
/// bias and grammar masking have already been applied by the caller).
pub fn prepare_logits(
    logits: &mut [f32],
    counts: &[u32],
    params: &SamplingParams,
) -> Result<(), EngineError> {
    params.validate()?;
    if logits.is_empty() {
        return Err(EngineError::Inference(
            "cannot sample from empty logits".into(),
        ));
    }
    sanitize_and_penalize(logits, counts, params);
    Ok(())
}

/// Deterministic greedy selection: the exact branch `sample_token` takes when
/// `temperature <= 0` or `top_k == 1`. Mutates `logits` in place (NaN cleanup
/// and penalties) and never touches the RNG, so it can be used to verify
/// speculative drafts row by row.
pub fn greedy_token(
    logits: &mut [f32],
    counts: &[u32],
    params: &SamplingParams,
) -> Result<u32, EngineError> {
    prepare_logits(logits, counts, params)?;
    let tok = argmax(logits);
    if logits[tok as usize] == f32::NEG_INFINITY {
        return Err(EngineError::Inference("all logits are -inf".into()));
    }
    Ok(tok)
}

/// Sample from logits already prepared by [`prepare_logits`] (NaNs cleaned
/// and penalties applied). Does not mutate `logits`.
pub fn sample_from_prepared_logits(
    logits: &mut [f32],
    params: &SamplingParams,
    rng: &mut Rng,
) -> Result<u32, EngineError> {
    params.validate()?;
    if logits.is_empty() {
        return Err(EngineError::Inference(
            "cannot sample from empty logits".into(),
        ));
    }

    if is_deterministic_greedy(params) {
        let tok = argmax(logits);
        if logits[tok as usize] == f32::NEG_INFINITY {
            return Err(EngineError::Inference("all logits are -inf".into()));
        }
        return Ok(tok);
    }

    let inv_temp = 1.0 / params.temperature;
    let mut max_logit = f32::NEG_INFINITY;
    for &l in logits.iter() {
        let s = l * inv_temp;
        if s > max_logit {
            max_logit = s;
        }
    }
    if !max_logit.is_finite() {
        return Err(EngineError::Inference("all logits are non-finite".into()));
    }
    let mut sum = 0.0f64;
    let mut candidates: Vec<(f32, u32)> = Vec::with_capacity(logits.len());
    for (i, &l) in logits.iter().enumerate() {
        let e = ((l * inv_temp) - max_logit).exp();
        if e > 0.0 && e.is_finite() {
            sum += e as f64;
            candidates.push((e, i as u32));
        }
    }
    if candidates.is_empty() || sum <= 0.0 {
        return Err(EngineError::Inference(
            "softmax produced no valid candidates".into(),
        ));
    }
    let inv_sum = (1.0 / sum) as f32;
    for c in candidates.iter_mut() {
        c.0 *= inv_sum;
    }
    let max_prob = 1.0f32.min(1.0 / sum as f32);

    // min-p filtering relative to the most likely token.
    if params.min_p > 0.0 {
        let threshold = params.min_p * max_prob;
        candidates.retain(|c| c.0 >= threshold);
    }

    // top-k filtering.
    if params.top_k > 0 && candidates.len() > params.top_k {
        let k = params.top_k;
        candidates.select_nth_unstable_by(k - 1, |a, b| {
            b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal)
        });
        candidates.truncate(k);
    }
    candidates.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

    // top-p (nucleus) filtering: keep the smallest prefix whose cumulative mass >= top_p.
    let mut keep = candidates.len();
    if params.top_p < 1.0 {
        let mut cum = 0.0f32;
        for (i, c) in candidates.iter().enumerate() {
            cum += c.0;
            if cum >= params.top_p {
                keep = i + 1;
                break;
            }
        }
    }
    candidates.truncate(keep.max(1));

    let total: f64 = candidates.iter().map(|c| c.0 as f64).sum();
    if total <= 0.0 {
        return Ok(candidates[0].1);
    }
    let r = rng.next_f32() as f64 * total;
    let mut acc = 0.0f64;
    for &(p, id) in &candidates {
        acc += p as f64;
        if r < acc {
            return Ok(id);
        }
    }
    Ok(candidates[candidates.len() - 1].1)
}

/// Apply penalties and sample one token from `logits`.
pub fn sample_token(
    logits: &mut [f32],
    counts: &[u32],
    params: &SamplingParams,
    rng: &mut Rng,
) -> Result<u32, EngineError> {
    prepare_logits(logits, counts, params)?;
    sample_from_prepared_logits(logits, params, rng)
}

/// Per-token log-probability capture used by the engine.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobData {
    /// Log-softmax probability of the chosen token under the effective logits.
    pub logprob: f32,
    /// Up to the requested number of most likely tokens (chosen token
    /// guaranteed when `top_n > 0`), sorted descending by logprob with ties
    /// broken by ascending token id; entries are `(token_id, logprob)`.
    pub top: Vec<(u32, f32)>,
}

/// Compute the log-softmax of `logits` and the top-`top_n` token logprobs.
///
/// `logits` must already be the effective logits (after logit bias, grammar
/// masking and sampler penalties). Masked `-inf` entries contribute zero mass
/// and are never returned in `top`. `top_n == 0` returns only the chosen
/// token's logprob and an empty top list. When `top_n > 0` the chosen token is
/// always included in `top` (if it ranks below `top_n`, it replaces the
/// lowest-ranked returned entry) so the list has at most `top_n` entries.
pub fn log_softmax_top(
    logits: &[f32],
    chosen: u32,
    top_n: usize,
) -> Result<TokenLogprobData, EngineError> {
    if logits.is_empty() {
        return Err(EngineError::Inference(
            "cannot compute logprobs from empty logits".into(),
        ));
    }
    let chosen_idx = chosen as usize;
    if chosen_idx >= logits.len() {
        return Err(EngineError::InvalidToken(chosen));
    }
    let mut max_logit = f32::NEG_INFINITY;
    for &l in logits {
        if l.is_finite() && l > max_logit {
            max_logit = l;
        }
    }
    if !max_logit.is_finite() {
        return Err(EngineError::Inference(
            "logprobs require at least one finite logit".into(),
        ));
    }
    let chosen_logit = logits[chosen_idx];
    if !chosen_logit.is_finite() {
        return Err(EngineError::Inference(
            "chosen token has a non-finite logit".into(),
        ));
    }
    let n = top_n.min(logits.len());
    // `top` holds (logit, token_id) sorted best-first: higher logit, then
    // smaller id for deterministic tie ordering.
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(n);
    let mut sum_exp = 0.0f64;
    for (i, &l) in logits.iter().enumerate() {
        if !l.is_finite() {
            continue;
        }
        sum_exp += ((l - max_logit) as f64).exp();
        if n == 0 {
            continue;
        }
        let id = i as u32;
        if top.len() == n {
            let (worst_logit, worst_id) = *top.last().expect("non-empty top");
            if l < worst_logit || (l == worst_logit && id >= worst_id) {
                continue;
            }
        }
        let pos = top.partition_point(|&(tl, tid)| tl > l || (tl == l && tid < id));
        top.insert(pos, (l, id));
        if top.len() > n {
            top.pop();
        }
    }
    if !(sum_exp > 0.0) || !sum_exp.is_finite() {
        return Err(EngineError::Inference(
            "logprobs normalization failed (non-finite sum)".into(),
        ));
    }
    let ln_sum = sum_exp.ln();
    let to_logprob = |l: f32| -> f32 { (((l - max_logit) as f64) - ln_sum) as f32 };
    let chosen_logprob = to_logprob(chosen_logit);
    if n > 0 && !top.iter().any(|&(_, id)| id == chosen) {
        if top.len() == n {
            top.pop();
        }
        let pos = top.partition_point(|&(tl, tid)| {
            tl > chosen_logit || (tl == chosen_logit && tid < chosen)
        });
        top.insert(pos, (chosen_logit, chosen));
    }
    let top_out: Vec<(u32, f32)> = top.into_iter().map(|(l, id)| (id, to_logprob(l))).collect();
    Ok(TokenLogprobData {
        logprob: chosen_logprob,
        top: top_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax_after_penalties() {
        let mut logits = vec![1.0, 5.0, 2.0];
        let counts = vec![0, 0, 0];
        let params = SamplingParams::greedy(8);
        let mut rng = Rng::new(1);
        assert_eq!(
            sample_token(&mut logits, &counts, &params, &mut rng).unwrap(),
            1
        );

        let counts = vec![0, 4, 0];
        let mut params = params;
        params.frequency_penalty = 1.0;
        assert_eq!(
            sample_token(&mut logits, &counts, &params, &mut rng).unwrap(),
            2
        );
    }

    #[test]
    fn top_k_one_is_greedy_and_seed_is_deterministic() {
        let mut logits = vec![0.1, 0.2, 0.3, 0.4];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 2,
            top_p: 0.9,
            seed: Some(42),
            ..SamplingParams::default()
        };
        let mut r1 = Rng::new(42);
        let mut r2 = Rng::new(42);
        for _ in 0..10 {
            let a = sample_token(&mut logits, &[], &params, &mut r1).unwrap();
            let b = sample_token(&mut logits, &[], &params, &mut r2).unwrap();
            assert_eq!(a, b);
            assert!(a == 2 || a == 3);
        }
    }

    #[test]
    fn validates_parameters() {
        let mut p = SamplingParams::default();
        p.top_p = 0.0;
        assert!(p.validate().is_err());
        p = SamplingParams::default();
        p.temperature = -1.0;
        assert!(p.validate().is_err());
    }

    #[test]
    fn greedy_token_matches_sample_token_greedy_branch() {
        let mut params = SamplingParams::greedy(8);
        params.frequency_penalty = 0.5;
        let counts = vec![1u32, 2, 0, 0];
        let base = vec![f32::NAN, 2.0, 1.0, 1.5];
        let mut a = base.clone();
        let mut b = base.clone();
        let mut rng = Rng::new(123);
        let s = sample_token(&mut a, &counts, &params, &mut rng).unwrap();
        let g = greedy_token(&mut b, &counts, &params).unwrap();
        assert_eq!(s, g);
        assert_eq!(a, b);

        // top_k == 1 selects the deterministic greedy branch too.
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            ..SamplingParams::default()
        };
        assert!(is_deterministic_greedy(&params));
        assert!(!is_deterministic_greedy(&SamplingParams::default()));
        let mut a = base.clone();
        let mut rng = Rng::new(1);
        let s = sample_token(&mut a, &counts, &params, &mut rng).unwrap();
        let mut b = base.clone();
        assert_eq!(s, greedy_token(&mut b, &[], &params).unwrap());
    }

    #[test]
    fn log_softmax_top_matches_manual_values_masks_and_ties() {
        let logits = vec![1.0f32, 2.0, f32::NEG_INFINITY, 2.0, -1.0];
        let d = log_softmax_top(&logits, 1, 3).unwrap();
        // Ties at logit 2.0 (ids 1 and 3) are ordered by ascending token id,
        // then id 0 (logit 1.0); the masked -inf entry is excluded.
        assert_eq!(
            d.top.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![1, 3, 0]
        );
        let sum = (1.0f64 - 2.0).exp() + 1.0 + 1.0 + (-1.0f64 - 2.0).exp();
        let expected_chosen = -(sum.ln());
        assert!((d.logprob as f64 - expected_chosen).abs() < 1e-6);
        assert!(d.logprob <= 0.0);
        assert!(d.top[0].1 >= d.top[1].1);
        assert!(d.top[1].1 >= d.top[2].1);
        assert!((d.top[0].1 - d.top[1].1).abs() < 1e-6);
        assert!((d.top[0].1 as f64 + sum.ln()).abs() < 1e-6);

        // Masked -inf logits contribute no probability mass.
        let with_mask = log_softmax_top(&[1.0, 2.0, f32::NEG_INFINITY], 0, 2).unwrap();
        let without_mask = log_softmax_top(&[1.0, 2.0], 0, 2).unwrap();
        assert!((with_mask.logprob - without_mask.logprob).abs() < 1e-6);
        assert_eq!(
            with_mask.top.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![1, 0]
        );
    }

    #[test]
    fn log_softmax_top_includes_chosen_and_supports_zero_top() {
        let logits = [5.0f32, 4.0, 3.0];
        // Chosen token ranks below the requested top list: it replaces the
        // lowest-ranked entry so the list stays sorted and includes chosen.
        let d = log_softmax_top(&logits, 2, 2).unwrap();
        assert_eq!(
            d.top.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert!(d.top[0].1 >= d.top[1].1);
        assert!((d.top[1].1 - d.logprob).abs() < 1e-6);

        // top_n = 0 returns only the chosen logprob.
        let d0 = log_softmax_top(&logits, 1, 0).unwrap();
        assert!(d0.top.is_empty());
        assert!(d0.logprob <= 0.0 && d0.logprob.is_finite());

        // Ties prefer the lower id; choosing the higher id forces it in.
        let tie = [2.0f32, 2.0];
        let dt = log_softmax_top(&tie, 0, 1).unwrap();
        assert_eq!(dt.top[0].0, 0);
        let dt_chosen = log_softmax_top(&tie, 1, 1).unwrap();
        assert_eq!(dt_chosen.top[0].0, 1);
        assert!(dt_chosen.top[0].1 <= 0.0);

        // Non-finite chosen / empty logits / out-of-range ids are errors.
        assert!(log_softmax_top(&[f32::NEG_INFINITY, 1.0], 0, 2).is_err());
        assert!(log_softmax_top(&[], 0, 2).is_err());
        assert!(log_softmax_top(&[1.0], 3, 2).is_err());
    }

    #[test]
    fn logit_bias_and_penalties_define_effective_logprobs() {
        let mut logits = vec![1.0f32, 1.0, 1.0, f32::NEG_INFINITY];
        apply_logit_bias(&mut logits, &[(2, 3.0)]).unwrap();
        assert_eq!(logits[2], 4.0);
        // A large positive bias must not resurrect a masked (-inf) token:
        // -inf + 100 remains -inf.
        apply_logit_bias(&mut logits, &[(3, 100.0)]).unwrap();
        assert!(logits[3] == f32::NEG_INFINITY);
        assert!(apply_logit_bias(&mut logits, &[(0, 100.1)]).is_err());
        assert!(apply_logit_bias(&mut logits, &[(4, 1.0)]).is_err());

        // Penalties apply on top of biases in prepare_logits.
        let counts = vec![1u32, 0, 0, 0];
        let mut params = SamplingParams::greedy(4);
        params.frequency_penalty = 1.0;
        prepare_logits(&mut logits, &counts, &params).unwrap();
        assert!((logits[0] - 0.0).abs() < 1e-6);
        assert_eq!(logits[2], 4.0);
        let mut rng = Rng::new(7);
        let chosen = sample_from_prepared_logits(&mut logits, &params, &mut rng).unwrap();
        assert_eq!(chosen, 2);
        let lp = log_softmax_top(&logits, chosen, 2).unwrap();
        let sum = (-4.0f64).exp() + (-3.0f64).exp() + 1.0;
        assert!((lp.logprob as f64 + sum.ln()).abs() < 1e-5);
        assert!(lp.logprob <= 0.0);
        assert_eq!(lp.top[0].0, 2);
        assert_eq!(lp.top[1].0, 1);

        assert!(validate_logit_bias(&[(5, 1.0)], 4).is_err());
        assert!(validate_logit_bias(&[(0, -100.1)], 4).is_err());
        assert!(validate_logit_bias(&[(0, f32::NAN)], 4).is_err());
        assert!(validate_logit_bias(&[(0, f32::INFINITY)], 4).is_err());
        assert!(validate_logit_bias(&[(0, f32::NEG_INFINITY)], 4).is_err());
        assert!(validate_logit_bias(&[(0, 100.0), (3, -100.0)], 4).is_ok());
        // Duplicate token ids cannot stack two in-range biases past the +/-100 cap.
        let err = validate_logit_bias(&[(1, 100.0), (1, 100.0)], 4).unwrap_err();
        assert!(matches!(err, EngineError::InvalidSampling(_)));
        assert!(err.to_string().contains("duplicate token id 1"), "{err}");
        assert!(apply_logit_bias(&mut vec![0.0f32; 4], &[(2, 1.0), (2, 1.0)]).is_err());
    }
}
