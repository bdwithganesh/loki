//! Token sampling: penalties, temperature, top-k, top-p and min-p.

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

/// Largest value; NaNs are ignored.
fn largest(logits: &[f32]) -> f32 {
    // Lanes let the compiler vectorize the scan, which matters for vocabularies
    // of 250k tokens.
    let mut lanes = [f32::NEG_INFINITY; 16];
    let blocks = logits.chunks_exact(lanes.len());
    let tail = blocks.remainder();
    for block in blocks {
        for (max, &v) in lanes.iter_mut().zip(block) {
            *max = if v > *max { v } else { *max };
        }
    }
    let values = lanes.iter().chain(tail);
    values.fold(f32::NEG_INFINITY, |max, &v| if v > max { v } else { max })
}

/// Index of the first largest value; NaNs are ignored.
pub(crate) fn argmax(logits: &[f32]) -> u32 {
    let best = largest(logits);
    logits.iter().position(|&v| v == best).unwrap_or(0) as u32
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

/// Whether the largest unmodified logit alone decides every token.
pub(crate) fn is_plain_greedy(params: &SamplingParams) -> bool {
    is_deterministic_greedy(params)
        && params.repetition_penalty == 1.0
        && params.frequency_penalty == 0.0
        && params.presence_penalty == 0.0
}

/// Replace NaNs with `-inf` and apply repetition/frequency/presence penalties.
fn sanitize_and_penalize(logits: &mut [f32], counts: &[u32], params: &SamplingParams) {
    // Unconditional stores let the compiler vectorize this scan.
    for l in logits.iter_mut() {
        *l = if l.is_nan() { f32::NEG_INFINITY } else { *l };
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
    let max_logit = largest(logits) * inv_temp;
    if !max_logit.is_finite() {
        return Err(EngineError::Inference("all logits are non-finite".into()));
    }
    let weights = Weights {
        logits,
        inv_temp,
        max_logit,
    };
    let mut band: Vec<Candidate> = Vec::new();
    let sum = weights.gather(WEIGHT_BANDS[0], f32::INFINITY, &mut band);
    // The most likely token has a weight of about 1.
    if band.is_empty() || !sum.is_finite() {
        return Err(EngineError::Inference(
            "softmax produced no valid candidates".into(),
        ));
    }
    let inv_sum = (1.0 / sum) as f32;
    let min_prob = if params.min_p > 0.0 {
        params.min_p * inv_sum.min(1.0)
    } else {
        0.0
    };
    let top_k = match params.top_k {
        0 => usize::MAX,
        k => k,
    };
    let limited = min_prob > 0.0 || top_k < logits.len() || params.top_p < 1.0;
    let random = rng.next_f32() as f64;

    // Go through the candidates in order of falling probability, one band after
    // the other, until a filter says stop. Without filters all candidates count,
    // and the walk can stop at the chosen one.
    let mut kept: Vec<(f32, u32)> = Vec::new();
    let mut mass = 0.0f64;
    'bands: for (index, &lower) in WEIGHT_BANDS.iter().enumerate() {
        if index > 0 {
            let upper = WEIGHT_BANDS[index - 1];
            if upper * inv_sum < min_prob {
                break;
            }
            band.clear();
            weights.gather(lower, upper, &mut band);
        }
        band.sort_unstable();
        for candidate in &band {
            let id = candidate.id();
            let prob = candidate.weight() * inv_sum;
            // min-p compares with the most likely token.
            if prob < min_prob || kept.len() == top_k {
                break 'bands;
            }
            kept.push((prob, id));
            mass += prob as f64;
            // top-p keeps the smallest prefix with at least this mass.
            if params.top_p < 1.0 && mass >= params.top_p as f64 {
                break 'bands;
            }
            if !limited && random < mass {
                return Ok(id);
            }
        }
    }
    let threshold = random * mass;
    let mut reached = 0.0f64;
    for &(prob, id) in &kept {
        reached += prob as f64;
        if threshold < reached {
            return Ok(id);
        }
    }
    let last = kept.last().map(|&(_, id)| id);
    last.or(band.first().map(|c| c.id()))
        .ok_or_else(|| EngineError::Inference("no candidate passed the filters".into()))
}

/// Lower ends of the weight bands that the candidates are gathered in. Weights are
/// relative to the most likely token, so few candidates are in the first band, and
/// the filters rarely let the others matter.
const WEIGHT_BANDS: [f32; 3] = [1e-3, 1e-7, f32::MIN_POSITIVE];

/// A token and its positive weight, ordered by falling weight, then by id.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate(u64);

impl Candidate {
    fn new(weight: f32, id: u32) -> Self {
        Self((!weight.to_bits() as u64) << 32 | id as u64)
    }

    fn weight(self) -> f32 {
        f32::from_bits(!(self.0 >> 32) as u32)
    }

    fn id(self) -> u32 {
        self.0 as u32
    }
}

/// Logits that are looked at together, a multiple of the lanes of a sum.
const WEIGHT_BLOCK: usize = 64;

/// Softmax weights relative to the most likely token.
struct Weights<'a> {
    logits: &'a [f32],
    inv_temp: f32,
    /// Largest logit times `inv_temp`.
    max_logit: f32,
}

impl Weights<'_> {
    /// Append the tokens with weights from `lower` to below `upper` to `band` and
    /// return the sum of all weights.
    fn gather(&self, lower: f32, upper: f32, band: &mut Vec<Candidate>) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            return unsafe { self.gather_avx2(lower, upper, band) };
        }
        self.gather_blocks(lower, upper, band)
    }

    /// The same operations as `gather_blocks` on wider vectors.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_avx2(&self, lower: f32, upper: f32, band: &mut Vec<Candidate>) -> f64 {
        self.gather_blocks(lower, upper, band)
    }

    #[inline(always)]
    fn gather_blocks(&self, lower: f32, upper: f32, band: &mut Vec<Candidate>) -> f64 {
        let mut total = 0.0f64;
        let mut weights = [0.0f32; WEIGHT_BLOCK];
        for (index, block) in self.logits.chunks(WEIGHT_BLOCK).enumerate() {
            let weights = &mut weights[..block.len()];
            for (weight, &logit) in weights.iter_mut().zip(block) {
                *weight = exp_nonpositive(logit * self.inv_temp - self.max_logit);
            }
            total += sum_f32(weights);
            let hits = weights
                .iter()
                .fold(0u32, |n, &w| n + ((w >= lower) as u32 & (w < upper) as u32));
            if hits == 0 {
                continue;
            }
            for (at, &weight) in weights.iter().enumerate() {
                if weight >= lower && weight < upper {
                    band.push(Candidate::new(weight, (index * WEIGHT_BLOCK + at) as u32));
                }
            }
        }
        total
    }
}

/// Sum of at most `WEIGHT_BLOCK` values.
#[inline(always)]
fn sum_f32(values: &[f32]) -> f64 {
    let mut lanes = [0.0f32; 8];
    let blocks = values.chunks_exact(lanes.len());
    let tail: f32 = blocks.remainder().iter().sum();
    for block in blocks {
        for (lane, &v) in lanes.iter_mut().zip(block) {
            *lane += v;
        }
    }
    lanes.iter().map(|&v| v as f64).sum::<f64>() + tail as f64
}

/// `exp(x)` for `x <= 0` to within 2 ulp, 0 below -87 and for NaN. Unlike the
/// function of the standard library it can be vectorized.
#[inline(always)]
fn exp_nonpositive(x: f32) -> f32 {
    const LOWEST: f32 = -87.0;
    // Adding this rounds to an integer, which the low bits then hold.
    const ROUND: f32 = 12_582_912.0;
    let clamped = if x > LOWEST { x } else { LOWEST };
    let shifted = clamped * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = clamped - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let mut y = 1.987_569_1e-4;
    y = y * r + 1.398_2e-3;
    y = y * r + 8.333_452e-3;
    y = y * r + 4.166_579_6e-2;
    y = y * r + 1.666_666_5e-1;
    y = y * r + 0.5;
    y = y * r * r + r + 1.0;
    let scale = f32::from_bits(shifted.to_bits().wrapping_add(127) << 23);
    if x > LOWEST {
        y * scale
    } else {
        0.0
    }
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
    let max_logit = largest(logits);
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
    for (index, block) in logits.chunks(WEIGHT_BLOCK).enumerate() {
        let worst = if top.len() == n {
            top.last().map_or(f32::INFINITY, |&(l, _)| l)
        } else {
            f32::NEG_INFINITY
        };
        // Equal logits rank by id, so later ones never replace earlier ones.
        if block.iter().fold(0, |hits, &l| hits + (l > worst) as u32) == 0 {
            continue;
        }
        for (at, &l) in block.iter().enumerate() {
            let full = top.len() == n;
            if !l.is_finite() || full && top.last().is_none_or(|&(worst, _)| l <= worst) {
                continue;
            }
            if full {
                top.pop();
            }
            let pos = top.partition_point(|&(tl, _)| tl >= l);
            top.insert(pos, (l, (index * WEIGHT_BLOCK + at) as u32));
        }
    }
    let weights = Weights {
        logits,
        inv_temp: 1.0,
        max_logit,
    };
    let sum_exp = weights.gather(f32::INFINITY, f32::INFINITY, &mut Vec::new());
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

    /// The filters one after the other on the sorted softmax of all tokens.
    fn sample_by_sorting(logits: &[f32], params: &SamplingParams, random: f64) -> u32 {
        let scaled = |l: f32| (l / params.temperature) as f64;
        let max = logits.iter().map(|&l| scaled(l)).fold(f64::MIN, f64::max);
        let sum: f64 = logits.iter().map(|&l| (scaled(l) - max).exp()).sum();
        let mut all: Vec<(f64, u32)> = logits
            .iter()
            .zip(0..)
            .map(|(&l, id)| ((scaled(l) - max).exp() / sum, id))
            .collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        all.retain(|c| c.0 >= params.min_p as f64 / sum);
        if params.top_k > 0 {
            all.truncate(params.top_k);
        }
        let mut mass = 0.0;
        let nucleus = all.iter().position(|c| {
            mass += c.0;
            params.top_p < 1.0 && mass >= params.top_p as f64
        });
        all.truncate(nucleus.map_or(all.len(), |last| last + 1));
        let mut left = random * all.iter().map(|c| c.0).sum::<f64>();
        let hit = all.iter().find(|c| {
            left -= c.0;
            left < 0.0
        });
        hit.unwrap_or(&all[all.len() - 1]).1
    }

    #[test]
    fn sampling_matches_filters_on_the_sorted_softmax() {
        let mut noise = Rng::new(3);
        // Few likely tokens above many unlikely ones, some of them masked.
        let mut logits: Vec<f32> = (0..5000).map(|_| 9.0 * noise.next_f32()).collect();
        for (i, l) in logits.iter_mut().enumerate() {
            match i % 97 {
                0 => *l += 9.0,
                5 => *l = f32::NEG_INFINITY,
                _ => {}
            }
        }
        let filters = [
            (0, 1.0, 0.0),
            (40, 0.95, 0.0),
            (0, 0.9, 0.0),
            (0, 1.0, 0.05),
            (300, 1.0, 1e-5),
            (0, 0.9999, 0.0),
            (7, 0.5, 0.2),
        ];
        for (top_k, top_p, min_p) in filters {
            for temperature in [0.3, 0.8, 1.0, 4.0] {
                let params = SamplingParams {
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    ..SamplingParams::default()
                };
                let (mut rng, mut same_rng) = (Rng::new(9), Rng::new(9));
                for _ in 0..50 {
                    let random = same_rng.next_f32() as f64;
                    assert_eq!(
                        sample_token(&mut logits, &[], &params, &mut rng).unwrap(),
                        sample_by_sorting(&logits, &params, random),
                        "{params:?} at {random}"
                    );
                }
            }
        }
    }

    #[test]
    fn exp_nonpositive_is_accurate() {
        for i in 0..=87_000 {
            let x = i as f32 * -1e-3;
            let (got, want) = (exp_nonpositive(x) as f64, (x as f64).exp());
            assert!(
                x <= -87.0 || (got / want - 1.0).abs() < 2.5e-7,
                "{x}: {got} {want}"
            );
        }
        assert_eq!(exp_nonpositive(0.0), 1.0);
        assert_eq!(exp_nonpositive(-200.0), 0.0);
        assert_eq!(exp_nonpositive(f32::NEG_INFINITY), 0.0);
        assert_eq!(exp_nonpositive(f32::NAN), 0.0);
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
