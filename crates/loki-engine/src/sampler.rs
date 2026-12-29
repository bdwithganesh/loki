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
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

/// Step of the counter of [`Rng`].
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// The finalizer of SplitMix64.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ GOLDEN,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN);
        mix(self.state)
    }

    /// The luck for the next choice of a token.
    fn luck(&mut self) -> Luck {
        Luck(self.next_u64())
    }

    /// Uniform float in `[0, 1)` with 24 bits of precision.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }
}

/// The random part of the choice of one token: a time for every token. If tokens turn up at
/// random, each as often as it is likely, then the first one to turn up is a sample of
/// their distribution. Two models that choose with the same luck mostly agree, even where
/// neither of them is sure.
#[derive(Clone, Copy)]
struct Luck(u64);

/// Stands for all tokens that are not looked at one by one, and for the choice among them.
const OTHERS: u64 = u64::MAX;
const AMONG_OTHERS: u64 = u64::MAX - 1;

impl Luck {
    /// Between 0 and 1, both excluded.
    fn uniform(self, what: u64) -> f64 {
        let bits = mix(self.0 ^ mix(what.wrapping_add(1).wrapping_mul(GOLDEN)));
        ((bits >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    }

    /// How long a token takes to turn up that does so once in a unit of time on average.
    fn wait(self, what: u64) -> f64 {
        -self.uniform(what).ln()
    }
}

/// How the next tokens of a sequence are going to be chosen, for guesses that are chosen in
/// the same way.
#[derive(Debug, Clone)]
pub struct Taste {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    rng: Rng,
}

/// The likely tokens after some text, out of all logits.
#[derive(Debug, Clone, Default)]
pub struct Shortlist {
    /// All tokens with a logit from `bound` on, the largest first, then by id.
    pub(crate) tokens: Vec<(u32, f32)>,
    pub(crate) bound: f32,
    /// Softmax weights of all tokens relative to the most likely one, at the temperature of
    /// the [`Taste`].
    pub(crate) sum: f64,
}

/// Tokens that a shortlist is asked for at most.
#[cfg(feature = "gpu")]
pub(crate) const MOST_LISTED: usize = 256;

impl Taste {
    /// For the choices with `rng` from here on. `None` if they are not random.
    pub(crate) fn new(params: &SamplingParams, rng: &Rng) -> Option<Self> {
        (!is_deterministic_greedy(params)).then(|| Self {
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            rng: rng.clone(),
        })
    }

    /// What a shortlist needs for [`Self::pick`], as a rule: at least so many tokens, all with
    /// logits up to so far below the largest one, and the weights at this inverse
    /// temperature.
    #[cfg(feature = "gpu")]
    pub(crate) fn list(&self) -> (usize, f32, f32) {
        let least = if self.top_k > MOST_LISTED {
            0
        } else {
            self.top_k
        };
        // A little more than the first band of weights.
        let reach = -1.01 * WEIGHT_BANDS[0].ln() * self.temperature;
        (least, reach, 1.0 / self.temperature)
    }

    /// The random numbers for a later choice, 0 for the next one.
    #[cfg(feature = "gpu")]
    pub(crate) fn rng(&self, choice: usize) -> Rng {
        let mut rng = self.rng.clone();
        (0..choice).for_each(|_| _ = rng.next_u64());
        rng
    }

    /// The token that [`sample_from_prepared_logits`] chooses from all logits with the same
    /// random numbers. `None` if that takes more than the list.
    pub(crate) fn pick(&self, list: &Shortlist, rng: &mut Rng) -> Option<u32> {
        let inv_temp = 1.0 / self.temperature;
        let max_logit = list.tokens.first()?.1 * inv_temp;
        let weight = |logit: f32| exp_nonpositive(logit * inv_temp - max_logit);
        if !max_logit.is_finite() || !list.sum.is_finite() || list.sum <= 0.0 {
            return None;
        }
        // Others may have the weight of the last ones.
        let known = weight(list.bound).max(f32::MIN_POSITIVE);
        let limited = self.top_k > 0 || self.top_p < 1.0 || self.min_p > 0.0;
        if !limited && known >= WEIGHT_BANDS[0] {
            return None;
        }
        let weights = list.tokens.iter().map(|&(id, logit)| (weight(logit), id));
        let mut candidates: Vec<Candidate> = weights
            .filter(|&(weight, _)| weight > known && (limited || weight >= WEIGHT_BANDS[0]))
            .map(|(weight, id)| Candidate::new(weight, id))
            .collect();
        candidates.sort_unstable();
        let mut walk = Walk::new(self.top_k, self.top_p, self.min_p, list.sum, rng.luck());
        let mut done = walk.done(&candidates) || known * walk.inv_sum < walk.min_prob;
        let (time, token) = walk.first?;
        if !limited {
            done = walk.others().0 >= time;
        }
        done.then_some(token)
    }

    /// Choose the next token among candidates with their logits, all of the likely ones.
    /// Returns its index and how sure the choice is, from 0 to 1.
    pub(crate) fn choose(&mut self, candidates: &[(u32, f32)]) -> Option<(usize, f32)> {
        let luck = self.rng.luck();
        let logit = |i: usize| candidates[i].1 as f64;
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        order.sort_by(|&a, &b| logit(b).total_cmp(&logit(a)));
        let most = logit(*order.first()?);
        let temperature = self.temperature as f64;
        let weight = |i: usize| ((logit(i) - most) / temperature).exp();
        let all: f64 = order.iter().map(|&i| weight(i)).sum();
        if !all.is_finite() {
            return None;
        }
        let mut mass = 0.0;
        let mut best = (order[0], f64::INFINITY);
        let waits = |i: usize| luck.wait(candidates[i].0 as u64);
        for (rank, &i) in order.iter().enumerate() {
            let beyond = self.top_k > 0 && rank >= self.top_k
                || self.top_p < 1.0 && mass >= self.top_p as f64 * all
                || weight(i) < self.min_p as f64;
            if rank > 0 && beyond {
                break;
            }
            mass += weight(i);
            let time = waits(i) / weight(i);
            if time < best.1 {
                best = (i, time);
            }
        }
        // Luck is worth as much as a change of the logits.
        let lucky = |i: usize| logit(i) - temperature * waits(i).ln();
        let lead = lucky(best.0);
        let near: f64 = order
            .iter()
            .map(|&i| (lucky(i) - lead).min(0.0).exp())
            .sum();
        Some((best.0, (1.0 / near) as f32))
    }
}

/// Goes through the candidates in order of falling probability until a filter says stop. The
/// one that turns up first is chosen.
struct Walk {
    top_k: usize,
    top_p: f32,
    min_prob: f32,
    inv_sum: f32,
    luck: Luck,
    kept: usize,
    mass: f64,
    /// When a token turned up, and which one.
    first: Option<(f64, u32)>,
}

impl Walk {
    /// `sum` has the weights of all tokens relative to the most likely one.
    fn new(top_k: usize, top_p: f32, min_p: f32, sum: f64, luck: Luck) -> Self {
        let inv_sum = (1.0 / sum) as f32;
        Self {
            top_k: if top_k == 0 { usize::MAX } else { top_k },
            top_p,
            // min-p compares with the most likely token.
            min_prob: if min_p > 0.0 {
                min_p * inv_sum.min(1.0)
            } else {
                0.0
            },
            inv_sum,
            luck,
            kept: 0,
            mass: 0.0,
            first: None,
        }
    }

    /// Look at the next candidates. Whether those after them do not count.
    fn done(&mut self, candidates: &[Candidate]) -> bool {
        for candidate in candidates {
            let prob = candidate.weight() * self.inv_sum;
            if prob < self.min_prob || self.kept == self.top_k {
                return true;
            }
            self.kept += 1;
            self.mass += prob as f64;
            let time = self.luck.wait(candidate.id() as u64) / prob as f64;
            if self.first.is_none_or(|(least, _)| time < least) {
                self.first = Some((time, candidate.id()));
            }
            // top-p keeps the smallest prefix with at least this mass.
            if self.top_p < 1.0 && self.mass >= self.top_p as f64 {
                return true;
            }
        }
        self.kept == self.top_k
    }

    /// When the first of the tokens that have not been looked at turns up, and how much
    /// probability they have together.
    fn others(&self) -> (f64, f64) {
        let rest = (1.0 - self.mass).max(0.0);
        (self.luck.wait(OTHERS) / rest, rest)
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

/// Whether earlier tokens change the logits.
pub(crate) fn has_penalties(params: &SamplingParams) -> bool {
    params.repetition_penalty != 1.0
        || params.frequency_penalty != 0.0
        || params.presence_penalty != 0.0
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
    let limited =
        params.min_p > 0.0 || params.top_p < 1.0 || (1..logits.len()).contains(&params.top_k);
    let (top_k, top_p, min_p) = (params.top_k, params.top_p, params.min_p);
    let mut walk = Walk::new(top_k, top_p, min_p, sum, rng.luck());
    band.sort_unstable();
    if limited {
        let mut bounds = WEIGHT_BANDS.windows(2);
        while !walk.done(&band) {
            let Some(bounds) = bounds.next() else {
                break;
            };
            if bounds[0] * walk.inv_sum < walk.min_prob {
                break;
            }
            band.clear();
            weights.gather(bounds[1], bounds[0], &mut band);
            band.sort_unstable();
        }
    } else {
        // All tokens count. The unlikely ones wait together.
        walk.done(&band);
        let (time, rest) = walk.others();
        if walk.first.is_none_or(|(least, _)| time < least) {
            let mut left = walk.luck.uniform(AMONG_OTHERS) * rest * sum;
            'found: for bounds in WEIGHT_BANDS.windows(2) {
                band.clear();
                weights.gather(bounds[1], bounds[0], &mut band);
                for candidate in &band {
                    walk.first = Some((time, candidate.id()));
                    left -= candidate.weight() as f64;
                    if left < 0.0 {
                        break 'found;
                    }
                }
            }
        }
    }
    let chosen = walk.first.map(|(_, id)| id);
    chosen.ok_or_else(|| EngineError::Inference("no candidate passed the filters".into()))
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
pub(crate) mod tests {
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
    fn sample_by_sorting(logits: &[f32], params: &SamplingParams, luck: Luck) -> u32 {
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
        let time = |c: &(f64, u32)| luck.wait(c.1 as u64) / c.0;
        let first = all.iter().min_by(|a, b| time(a).total_cmp(&time(b)));
        first.unwrap().1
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
                    assert_eq!(
                        sample_token(&mut logits, &[], &params, &mut rng).unwrap(),
                        sample_by_sorting(&logits, &params, same_rng.luck()),
                        "{params:?}"
                    );
                }
            }
        }
    }

    /// The list of all tokens from a bound on, as a GPU makes it.
    pub(crate) fn listed(logits: &[f32], least: usize, reach: f32, inv_temp: f32) -> Shortlist {
        let mut tokens: Vec<(u32, f32)> = (0..).zip(logits.iter().copied()).collect();
        tokens.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let best = tokens[0].1;
        let last = tokens[least.clamp(1, tokens.len()) - 1].1;
        let bound = last.min(best - reach);
        tokens.retain(|&(_, logit)| logit >= bound);
        let weight = |&l: &f32| ((l - best) as f64 * inv_temp as f64).exp();
        Shortlist {
            tokens,
            bound,
            sum: logits.iter().map(weight).sum(),
        }
    }

    /// A shortlist gives the choice among all tokens, or says that it is too short.
    #[cfg(feature = "gpu")]
    #[test]
    fn shortlists_give_the_same_choice() {
        let mut noise = Rng::new(8);
        let (mut picked, mut asked) = (0, 0);
        for round in 0..300 {
            let spread = [3.0, 9.0, 30.0][round % 3];
            let mut logits: Vec<f32> = (0..3000).map(|_| spread * noise.next_f32()).collect();
            // Some of them alike.
            for i in 0..100 {
                logits[7 * i] = logits[7 * i + 1];
            }
            for (top_k, top_p, min_p) in [
                (0, 1.0, 0.0),
                (40, 0.95, 0.0),
                (0, 0.8, 0.0),
                (0, 1.0, 0.1),
                (5, 1.0, 0.0),
            ] {
                let params = SamplingParams {
                    temperature: [0.3, 0.7, 1.0][round / 3 % 3],
                    top_k,
                    top_p,
                    min_p,
                    ..SamplingParams::default()
                };
                let mut rng = Rng::new(round as u64);
                let taste = Taste::new(&params, &rng).unwrap();
                let (least, reach, inv_temp) = taste.list();
                let list = listed(&logits, least, reach, inv_temp);
                asked += 1;
                if let Some(token) = taste.pick(&list, &mut rng.clone()) {
                    let all = sample_token(&mut logits, &[], &params, &mut rng).unwrap();
                    assert_eq!(token, all, "{params:?}");
                    picked += 1;
                }
            }
        }
        assert!(picked > asked / 2, "{picked} of {asked}");
    }

    /// Tokens come up as often as they should, those of the lower bands too.
    #[test]
    fn samples_have_the_distribution_of_the_softmax() {
        // A likely token, some less likely ones, and many that are rare one by one.
        let mut logits = vec![0.0f32, -1.0, -2.0, -2.0, f32::NEG_INFINITY];
        logits.extend([-9.0; 3000]);
        logits.extend([-17.0; 60]);
        let weights: Vec<f64> = logits.iter().map(|&l| (l as f64).exp()).collect();
        let all: f64 = weights.iter().sum();
        const DRAWS: usize = 200_000;
        for (top_p, expected) in [
            (1.0, weights.iter().map(|w| w / all).collect::<Vec<f64>>()),
            // Two tokens make up 68 %, and the first one half.
            (0.65, {
                let two = weights[0] + weights[1];
                vec![weights[0] / two, weights[1] / two]
            }),
        ] {
            let params = SamplingParams {
                temperature: 1.0,
                top_k: 0,
                top_p,
                ..SamplingParams::default()
            };
            let mut rng = Rng::new(5);
            let mut seen = vec![0usize; logits.len()];
            let mut same_as_before = 0;
            let mut before = u32::MAX;
            for _ in 0..DRAWS {
                let token = sample_from_prepared_logits(&mut logits, &params, &mut rng).unwrap();
                seen[token as usize] += 1;
                same_as_before += (token == before) as usize;
                before = token;
            }
            let close = |count: usize, chance: f64, what: &str| {
                let mean = chance * DRAWS as f64;
                let deviation = (mean * (1.0 - chance)).sqrt();
                assert!(
                    (count as f64 - mean).abs() < 4.5 * deviation + 1.0,
                    "{what} {count} times instead of {mean:.0}, top-p {top_p}"
                );
            };
            for token in 0..5 {
                let chance = expected.get(token).copied().unwrap_or(0.0);
                close(seen[token], chance, &format!("token {token}"));
            }
            let rare = |from: usize, to: usize| -> f64 {
                expected.get(from..to).map_or(0.0, |part| part.iter().sum())
            };
            close(seen[5..3005].iter().sum(), rare(5, 3005), "rare ones");
            close(seen[5..1505].iter().sum(), rare(5, 1505), "half of them");
            close(seen[3005..].iter().sum(), rare(3005, 3065), "rarest ones");
            // One choice does not depend on the one before.
            let again = expected.iter().map(|p| p * p).sum();
            close(same_as_before, again, "the same twice");
        }
    }

    /// Guesses with the same luck agree with the choice more often than the likeliest
    /// token does.
    #[test]
    fn the_same_luck_makes_the_same_choice() {
        let mut noise = Rng::new(11);
        let params = SamplingParams {
            temperature: 0.8,
            ..SamplingParams::default()
        };
        let mut rng = Rng::new(4);
        let (mut exact, mut close, mut likeliest) = (0, 0, 0);
        let mut sureness = [(0.0f32, 0usize); 2];
        for _ in 0..2000 {
            let mut logits: Vec<f32> = (0..60).map(|_| 6.0 * noise.next_f32()).collect();
            let candidates = |change: f32, noise: &mut Rng| -> Vec<(u32, f32)> {
                let near = |&l: &f32| l + change * (noise.next_f32() - 0.5);
                (0..).zip(logits.iter().map(near)).collect()
            };
            let same = candidates(0.0, &mut noise);
            let changed = candidates(0.6, &mut noise);
            let taste = Taste::new(&params, &rng).unwrap();
            let guess = taste.clone().choose(&same).unwrap().0 as u32;
            let (near, sure) = taste.clone().choose(&changed).unwrap();
            let best = argmax(&logits);
            let token = sample_token(&mut logits, &[], &params, &mut rng).unwrap();
            exact += (token == guess) as usize;
            close += (token == near as u32) as usize;
            likeliest += (token == best) as usize;
            let group = &mut sureness[(token == near as u32) as usize];
            *group = (group.0 + sure, group.1 + 1);
        }
        assert_eq!(exact, 2000);
        assert!(close > 1500 && likeliest < 800, "{close} {likeliest}");
        let [wrong, right] = sureness.map(|(sum, count)| sum / count as f32);
        assert!(right > wrong + 0.1, "{right} {wrong}");
        // The most likely token needs no luck.
        assert!(Taste::new(&SamplingParams::greedy(8), &rng).is_none());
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
