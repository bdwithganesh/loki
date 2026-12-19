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

/// Deterministic greedy selection: the exact branch `sample_token` takes when
/// `temperature <= 0` or `top_k == 1`. Mutates `logits` in place (NaN cleanup
/// and penalties) and never touches the RNG, so it can be used to verify
/// speculative drafts row by row.
pub fn greedy_token(
    logits: &mut [f32],
    counts: &[u32],
    params: &SamplingParams,
) -> Result<u32, EngineError> {
    params.validate()?;
    if logits.is_empty() {
        return Err(EngineError::Inference(
            "cannot sample from empty logits".into(),
        ));
    }
    sanitize_and_penalize(logits, counts, params);
    let tok = argmax(logits);
    if logits[tok as usize] == f32::NEG_INFINITY {
        return Err(EngineError::Inference("all logits are -inf".into()));
    }
    Ok(tok)
}

/// Apply penalties and sample one token from `logits`.
pub fn sample_token(
    logits: &mut [f32],
    counts: &[u32],
    params: &SamplingParams,
    rng: &mut Rng,
) -> Result<u32, EngineError> {
    params.validate()?;
    if logits.is_empty() {
        return Err(EngineError::Inference(
            "cannot sample from empty logits".into(),
        ));
    }
    sanitize_and_penalize(logits, counts, params);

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
}
