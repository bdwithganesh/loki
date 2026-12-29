//! Passes that the slots share.
//!
//! Every slot asks for the next tokens of its own sequence, from its own thread. Those that
//! ask at the same time get one pass for all, see [`Meeting`].

use super::prompt::{Part, PromptPass, FEW, FEWEST_TOKENS, ROWS, TOKENS};
use super::*;
use crate::gpu_attention::QUERIES;
use crate::gpu_draft::{DraftPart, SEQUENCES};
use crate::gpu_layers::FEW_TO;
use crate::gpu_shortlist::{self, Listed};
use crate::meeting::Meeting;
use crate::sampler::Shortlist;

/// Tokens of a pass that takes a part of a prompt along. Other sequences wait for it. Two of
/// them are for [`TOKENS`] of the prompt.
const MIXED_TOKENS: usize = TOKENS / 2 + FEW_TO;
/// Fewest tokens of a second prompt that are worth its attention, unless it ends there.
const WORTH: usize = 64;

pub(super) type Rounds = Meeting<Job, Done>;

/// What a pass can take.
#[derive(Clone, Copy, Debug)]
pub(super) struct Room {
    pub(super) tokens: usize,
    /// The results of a token are the same in every pass, not only in those with up to
    /// [`FEW_TO`] tokens.
    pub(super) mixed: bool,
}

/// What a sequence wants to know after its tokens.
#[derive(Clone, Debug)]
pub(super) enum Wanted {
    Logits,
    /// The most likely token.
    Greedy,
    /// Enough for these choices.
    Choice(Taste),
}

impl Wanted {
    /// The list that has it, if there is one.
    fn listed(&self) -> Option<Listed> {
        match self {
            Self::Logits => None,
            Self::Greedy => Some(Listed::first()),
            Self::Choice(taste) => Some(Listed::choice(taste)),
        }
    }

    /// Whether the list has all that is wanted after a token.
    fn is_in(&self, list: &Shortlist, token: usize) -> bool {
        match self {
            Self::Logits => false,
            Self::Greedy => true,
            Self::Choice(taste) => taste.pick(list, &mut taste.rng(token)).is_some(),
        }
    }
}

/// What a pass gave for the tokens.
pub(super) enum Found {
    /// The logits, or hidden states for the processor.
    Floats(Vec<f32>),
    /// What was [`Wanted`], for each token.
    Lists(Vec<Shortlist>),
}

impl Found {
    pub(super) fn floats(self) -> Result<Vec<f32>, EngineError> {
        match self {
            Self::Floats(floats) => Ok(floats),
            Self::Lists(_) => Err(gpu_err("lists instead of logits")),
        }
    }
}

/// The place of a prompt among those that wait, the least one first: `number` counts them,
/// and `rest` tokens are left. A later one goes first only if it is so much shorter that
/// waiting would be worse. No prompt waits for ever, as later ones get larger numbers.
pub(super) fn turn(number: u64, rest: usize) -> u64 {
    const LATER: u64 = 256;
    number * LATER + rest as u64
}

pub(super) enum Work {
    Pass {
        /// Normalised embeddings of the tokens.
        x: Vec<f32>,
        tokens: usize,
        /// How many of the last tokens are to get logits, if all of them run.
        logits: usize,
        wanted: Wanted,
        caches: Arc<Vec<wgpu::BindGroup>>,
        capacity: usize,
        /// How likely the tokens after the first are of use, if they are guesses.
        chances: Vec<f32>,
        /// The place among the prompts, see [`turn`].
        turn: u64,
    },
    /// So many tokens after this one, which comes next.
    Guess { anchor: u32, count: usize },
}

pub(super) struct Job {
    /// Position of the first token.
    pub(super) start: usize,
    /// Comes back with the answer.
    pub(super) draft: Option<DraftCache>,
    pub(super) work: Work,
}

pub(super) enum Answer {
    /// How many tokens ran, and what became of them.
    Pass(usize, Found),
    /// What [`DraftModel::choose`] needs. Nothing if the draft model does not know the text.
    Guess {
        candidates: Vec<Vec<(u32, f32)>>,
        gates: Vec<f32>,
    },
}

pub(super) struct Done {
    pub(super) draft: Option<DraftCache>,
    pub(super) result: Result<Answer, EngineError>,
}

impl Room {
    /// Time of a round of guesses and a pass with so many tokens after them, relative to a
    /// pass with one. Measured on an RTX 4080.
    fn time(&self, tokens: usize) -> f32 {
        let extra = tokens.saturating_sub(1) as f32;
        if self.mixed {
            // The kernels take 16 tokens or 32.
            let more = if tokens <= FEW_TO { 0.0 } else { 0.4 };
            1.25 + more + 0.008 * extra
        } else {
            1.2 + 0.08 * extra + 0.008 * extra * extra
        }
    }
}

/// Tokens that a sequence wants in a pass, and how many of them are to get logits.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Wish<'a> {
    tokens: usize,
    logits: usize,
    /// How likely the tokens after the first are of use, if they are guesses.
    chances: &'a [f32],
    turn: u64,
}

impl Wish<'_> {
    /// The last token and guesses of what follows, not a prompt.
    fn is_step(&self) -> bool {
        self.tokens <= FEW && self.logits == self.tokens
    }
}

/// How likely a guess is right if the ones before it are, before they are there.
const USUAL: f32 = 0.7;

/// How many of `most` places each sequence gets. All get one. The others go to the guesses
/// that are the most likely to be of use, as long as they give more tokens in less time.
/// `wants` has how many places each sequence wants, and the chances of its guesses.
fn share(wants: &[(usize, &[f32])], most: usize, time: impl Fn(usize) -> f32) -> Vec<usize> {
    let mut given = vec![1; wants.len()];
    let mut tokens = wants.len() as f32;
    let mut best = (tokens / time(wants.len()), given.clone());
    for total in wants.len() + 1..=most {
        let chance = |i: usize| {
            let (wants, chances) = wants[i];
            let known = chances.get(given[i] - 1).copied();
            let usual = || USUAL.powi(given[i] as i32);
            (given[i] < wants).then(|| known.unwrap_or_else(usual))
        };
        let next = (0..wants.len()).filter_map(|i| Some((chance(i)?, i)));
        // The first one of equal ones.
        let next = next.reduce(|a, b| if b.0 > a.0 { b } else { a });
        let Some((chance, i)) = next else {
            break;
        };
        given[i] += 1;
        tokens += chance;
        if tokens / time(total) > best.0 {
            best = (tokens / time(total), given.clone());
        }
    }
    best.1
}

/// Tokens of a prompt that a pass for up to `most` takes. The results must not depend on
/// how a prompt is divided. So parts end after whole groups of the tokens that share their
/// attention, and more than [`FEW_TO`] tokens stay for the next pass, since so few have
/// other kernels.
fn chunk(rest: usize, most: usize) -> usize {
    if rest <= most {
        return rest;
    }
    let most = (most / QUERIES * QUERIES).max(1);
    if rest - most <= FEW_TO && most > 2 * FEW_TO {
        most - FEW_TO.next_multiple_of(QUERIES)
    } else {
        most
    }
}

/// Which of these a pass takes, and how many tokens of each. Prompts come one after the
/// other: together, none would be done before the last one.
fn plan(wishes: &[Wish<'_>], room: Room) -> Vec<(usize, usize)> {
    let mut prompts: Vec<usize> = (0..wishes.len())
        .filter(|&i| !wishes[i].is_step())
        .collect();
    prompts.sort_by_key(|&i| wishes[i].turn);
    if !room.mixed && wishes.first().is_some_and(|first| !first.is_step()) {
        let first = prompts[0];
        return vec![(first, chunk(wishes[first].tokens, room.tokens))];
    }
    let steps = (0..wishes.len()).filter(|&i| wishes[i].is_step());
    let steps: Vec<usize> = steps.take(SEQUENCES).collect();
    let wants: Vec<(usize, &[f32])> = steps
        .iter()
        .map(|&i| (wishes[i].tokens, wishes[i].chances))
        .collect();
    let given = if !room.mixed {
        share(&wants, FEW_TO, |tokens| room.time(tokens))
    } else if prompts.is_empty() {
        share(&wants, ROWS, |tokens| room.time(tokens))
    } else {
        // The prompt takes the time.
        share(&wants, FEW_TO, |_| 1.0)
    };
    let mut plan: Vec<(usize, usize)> = steps.into_iter().zip(given).collect();
    if !room.mixed {
        return plan;
    }
    let taken: usize = plan.iter().map(|(_, tokens)| tokens).sum();
    let tokens = if taken > 0 {
        room.tokens.min(MIXED_TOKENS)
    } else {
        room.tokens
    };
    let all = tokens - taken;
    let (mut left, mut few) = (all, ROWS - taken);
    for i in prompts {
        let tokens = chunk(wishes[i].tokens, left);
        // One row for the logits, unless each token has one.
        let rows = if tokens <= FEW_TO { tokens } else { 1 };
        // The rest of a pass is too little for a part of a long prompt.
        let least = if left == all { FEW_TO + 1 } else { WORTH };
        let too_little = tokens < wishes[i].tokens.min(least);
        if plan.len() == SEQUENCES || too_little || tokens > left || rows > few {
            break;
        }
        few -= rows;
        left -= tokens;
        plan.push((i, tokens));
    }
    plan
}

/// Which of the waiting jobs are done together, and how many tokens of each. Guesses come
/// first: what is made of them can then join the passes that wait.
fn choose<'a>(jobs: &[&'a Job], room: Room) -> Vec<(usize, usize)> {
    let guesses = jobs
        .iter()
        .enumerate()
        .filter_map(|(i, job)| match job.work {
            Work::Guess { count, .. } => Some((i, (count + 1, &[] as &[f32]))),
            Work::Pass { .. } => None,
        });
    let guesses = guesses.take(SEQUENCES);
    let (guesses, wants): (Vec<usize>, Vec<(usize, &[f32])>) = guesses.unzip();
    if !guesses.is_empty() {
        let most = if room.mixed { ROWS } else { FEW_TO };
        let given = share(&wants, most, |tokens| room.time(tokens));
        return guesses.into_iter().zip(given).collect();
    }
    let wish = |job: &&'a Job| match &job.work {
        Work::Pass {
            tokens,
            logits,
            chances,
            turn,
            ..
        } => Wish {
            tokens: *tokens,
            logits: *logits,
            chances,
            turn: *turn,
        },
        Work::Guess { .. } => unreachable!("there are none"),
    };
    let wishes: Vec<Wish<'_>> = jobs.iter().map(wish).collect();
    plan(&wishes, room)
}

impl MuseGlimmerGpuShared {
    /// What the passes for several tokens can take. `None` if the kernels for them do not
    /// fit the model or its memory.
    pub(super) fn room(&self) -> Option<Room> {
        *self.room.get_or_init(|| {
            let pass = &mut *self.prompt.lock().unwrap_or_else(PoisonError::into_inner);
            let new = |tokens| PromptPass::new(self, tokens);
            let pass = pass.get(FEWEST_TOKENS, TOKENS, new)?;
            Some(Room {
                tokens: pass.tokens,
                mixed: pass.on_cores(),
            })
        })
    }

    /// Get a job of sequence `who` done, together with those of others.
    pub(super) fn join(&self, who: u64, room: Room, job: Job) -> Result<Done, EngineError> {
        let done = self.rounds.join(
            who,
            job,
            |jobs| choose(jobs, room),
            |jobs| self.run_round(jobs),
        );
        done.ok_or_else(|| gpu_err("the pass of several sequences failed"))
    }

    fn run_round(&self, mut jobs: Vec<(Job, usize)>) -> Vec<Done> {
        let guesses =
            matches!(jobs.first(), Some((job, _)) if matches!(job.work, Work::Guess { .. }));
        let scopes = ErrorScope::new(&self.device);
        let answers = if guesses {
            self.run_guesses(&mut jobs)
        } else {
            self.run_passes(&mut jobs)
        };
        let errors = scopes.finish().map_err(|errors| {
            let start = jobs.first().map_or(0, |(job, _)| job.start);
            let message = |what: &str, err: &wgpu::Error| {
                format!("{what} in a Muse-Glimmer pass at position {start}: {err}")
            };
            scope_failure(
                errors,
                |err| message("out of memory", err),
                |err| message("wgpu validation error", err),
            )
        });
        let failed = match errors.and(answers) {
            Ok(answers) => {
                let done = |((job, _), answer): ((Job, usize), Answer)| Done {
                    draft: job.draft,
                    result: Ok(answer),
                };
                return jobs.into_iter().zip(answers).map(done).collect();
            }
            Err(err) => err.to_string(),
        };
        let done = |(job, _): (Job, usize)| Done {
            draft: job.draft,
            result: Err(EngineError::Inference(failed.clone())),
        };
        jobs.into_iter().map(done).collect()
    }

    fn run_passes(&self, jobs: &mut [(Job, usize)]) -> Result<Vec<Answer>, EngineError> {
        let mut pass = self.prompt.lock().unwrap_or_else(PoisonError::into_inner);
        let OnDemand::Ready(pass) = &mut *pass else {
            return Err(gpu_err("there are no buffers for a pass"));
        };
        let n_embd = self.cfg.n_embd;
        let mut inputs = Vec::new();
        let mut parts = Vec::new();
        let mut floats = Vec::new();
        let mut wants = Vec::new();
        for (job, count) in jobs {
            let Work::Pass {
                x,
                tokens,
                logits,
                wanted,
                caches,
                capacity,
                ..
            } = &job.work
            else {
                return Err(gpu_err("a guess among the passes"));
            };
            let logits = if logits == tokens {
                *count
            } else if self.full_gpu && count == tokens {
                *logits
            } else {
                0
            };
            let logits = if self.full_gpu { logits } else { 0 };
            inputs.push(&x[..*count * n_embd]);
            let listed = wanted.listed().filter(|_| logits > 0);
            wants.push((wanted, logits));
            floats.push(match listed {
                Some(_) => logits * gpu_shortlist::FLOATS,
                None if self.full_gpu => logits * self.cfg.n_vocab,
                None => *count * n_embd,
            });
            parts.push(Part {
                caches,
                capacity: *capacity,
                start: job.start,
                tokens: *count,
                logits,
                listed,
                draft: job.draft.as_mut(),
            });
        }
        let model = self.draft.get().map(RwLock::write);
        let mut model = model.map(|model| model.unwrap_or_else(PoisonError::into_inner));
        pass.run(self, &mut parts, &inputs, model.as_deref_mut())?;
        drop(model);
        let results = pass.results(self, &floats)?;
        let mut answers = Vec::new();
        let mut row = 0;
        for ((part, floats), (wanted, logits)) in parts.iter().zip(results).zip(wants) {
            let rows = row..row + logits;
            row = rows.end;
            let found = if part.listed.is_some() {
                let lists = floats.chunks_exact(gpu_shortlist::FLOATS).enumerate();
                let list = |(token, floats)| {
                    gpu_shortlist::read(floats).filter(|list| wanted.is_in(list, token))
                };
                match lists.map(list).collect() {
                    Some(lists) => Found::Lists(lists),
                    // Something needs a longer look.
                    None => Found::Floats(pass.logits(self, rows)?),
                }
            } else {
                Found::Floats(floats)
            };
            answers.push(Answer::Pass(part.tokens, found));
        }
        Ok(answers)
    }

    fn run_guesses(&self, jobs: &mut [(Job, usize)]) -> Result<Vec<Answer>, EngineError> {
        let mut pass = self.prompt.lock().unwrap_or_else(PoisonError::into_inner);
        let (OnDemand::Ready(pass), Some(model)) = (&mut *pass, self.draft.get()) else {
            return Err(gpu_err("there is no draft model"));
        };
        let mut model = model.write().unwrap_or_else(PoisonError::into_inner);
        let row = |token: u32| {
            self.gguf
                .tensor_row_f32("token_embd.weight", token as usize)
        };
        let mask = row(model.cfg.mask_token)?;
        let mut x = Vec::new();
        let mut parts = Vec::new();
        let mut guesses = Vec::new();
        for (job, tokens) in jobs {
            let (Work::Guess { anchor, .. }, Some(cache)) = (&job.work, &mut job.draft) else {
                return Err(gpu_err("a pass among the guesses"));
            };
            let count = (*tokens - 1).min(model.most_guesses());
            let count = if model.knows(cache, job.start) {
                count
            } else {
                0
            };
            guesses.push(count);
            if count > 0 {
                x.extend(row(*anchor)?);
                x.extend(mask.repeat(count));
                parts.push(DraftPart {
                    cache,
                    start: job.start,
                    tokens: count + 1,
                });
            }
        }
        let mut answers = Vec::new();
        if parts.is_empty() {
            let nothing = |_| Answer::Guess {
                candidates: Vec::new(),
                gates: Vec::new(),
            };
            return Ok(guesses.into_iter().map(nothing).collect());
        }
        let listed = pass.guess(self, &mut model, &mut parts, &x)?;
        let sizes = |each: usize| guesses.iter().map(|n| n * each).collect::<Vec<_>>();
        let n_vocab = self.cfg.n_vocab;
        let floats = if listed {
            gpu_shortlist::FLOATS
        } else {
            n_vocab
        };
        let results = pass.results(self, &sizes(floats))?;
        let gates = model.read_gates(&sizes(model.cfg.rank))?;
        let top_k = model.cfg.top_k;
        let mut row = 0;
        for ((results, gates), &count) in results.into_iter().zip(gates).zip(&guesses) {
            let rows = row..row + count;
            row = rows.end;
            let from_logits = |logits: &[f32]| {
                let rows = logits.chunks_exact(n_vocab);
                rows.map(|logits| model.candidates(logits)).collect()
            };
            let candidates = if listed {
                let lists = results.chunks_exact(floats).map(|floats| {
                    let mut tokens = gpu_shortlist::read(floats)?.tokens;
                    tokens.truncate(top_k);
                    Some(tokens)
                });
                match lists.collect() {
                    Some(lists) => lists,
                    None => from_logits(&pass.logits(self, rows)?),
                }
            } else {
                from_logits(&results)
            };
            answers.push(Answer::Guess { candidates, gates });
        }
        Ok(answers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIXED: Room = Room {
        tokens: 256,
        mixed: true,
    };

    fn step(tokens: usize) -> Wish<'static> {
        Wish {
            tokens,
            logits: tokens,
            chances: &[],
            turn: 0,
        }
    }

    fn prompt(tokens: usize) -> Wish<'static> {
        Wish {
            logits: 1,
            ..step(tokens)
        }
    }

    #[test]
    fn places_go_to_the_best_guesses() {
        let any = |_| 1.0;
        let wants = |tokens: &[usize]| -> Vec<(usize, &[f32])> {
            tokens
                .iter()
                .map(|&tokens| (tokens, &[] as &[f32]))
                .collect()
        };
        assert_eq!(share(&wants(&[8, 2, 8]), 32, any), [8, 2, 8]);
        assert_eq!(share(&wants(&[8, 2, 8]), 12, any), [5, 2, 5]);
        assert_eq!(share(&wants(&[8; 8]), 32, any), [4; 8]);
        assert_eq!(share(&wants(&[]), 3, any), [0; 0]);
        let (sure, unsure) = (&[0.9f32, 0.8, 0.7][..], &[0.3f32, 0.1, 0.0][..]);
        assert_eq!(share(&[(4, unsure), (4, sure)], 6, any), [2, 4]);
        // Four sequences stay within the 16 tokens that cost little more than one. For
        // eight, that would be too few.
        let time = |tokens| MIXED.time(tokens);
        assert_eq!(share(&wants(&[8]), ROWS, time), [8]);
        assert_eq!(share(&wants(&[8, 8]), ROWS, time), [8, 8]);
        assert_eq!(share(&wants(&[8; 4]), ROWS, time), [4; 4]);
        assert_eq!(share(&wants(&[8; 8]), ROWS, time), [4; 8]);
    }

    /// No part of a prompt has up to [`FEW_TO`] tokens unless the whole prompt has.
    #[test]
    fn prompts_have_no_short_rest() {
        for most in [64, 96, 115, 256] {
            for length in 1..700 {
                let mut rest = length;
                while rest > 0 {
                    let tokens = chunk(rest, most);
                    assert!((1..=most).contains(&tokens));
                    assert!(tokens > FEW_TO || length <= FEW_TO, "{length} by {most}");
                    assert!(tokens % QUERIES == 0 || tokens == rest);
                    rest -= tokens;
                }
            }
        }
    }

    #[test]
    fn a_pass_takes_what_fits() {
        assert_eq!(plan(&[step(5), step(8)], MIXED), [(0, 5), (1, 8)]);
        assert_eq!(plan(&[prompt(1000)], MIXED), [(0, 256)]);
        assert_eq!(plan(&[prompt(100), prompt(50)], MIXED), [(0, 100), (1, 50)]);
        // The one that came first is first, unless the other one is much shorter.
        assert!(turn(7, 1000) < turn(8, 800) && turn(7, 1000) > turn(8, 700));
        assert!(turn(7, 20_000) < turn(100, 1));
        let [mut late, mut early] = [prompt(1000), prompt(300)];
        (late.turn, early.turn) = (turn(8, 1000), turn(7, 300));
        assert_eq!(plan(&[late, early], MIXED), [(1, 256)]);
        early.tokens = 44;
        assert_eq!(plan(&[late, early], MIXED), [(1, 44), (0, 208)]);
        // The steps come along with a part of the prompt.
        let mixed = plan(&[prompt(1000), step(8), step(8), step(8)], MIXED);
        assert_eq!(mixed, [(1, 6), (2, 5), (3, 5), (0, 128)]);
        // One short prompt has room beside them.
        let short = plan(&[prompt(10), prompt(12), step(8), step(8)], MIXED);
        assert_eq!(short, [(2, 8), (3, 8), (0, 10)]);
        assert_eq!(plan(&[step(4); 12], MIXED).len(), SEQUENCES);
    }

    #[test]
    fn some_kernels_take_prompts_alone() {
        let room = Room {
            tokens: 64,
            mixed: false,
        };
        assert_eq!(plan(&[prompt(1000), step(3)], room), [(0, 64)]);
        assert_eq!(plan(&[step(3), prompt(1000)], room), [(0, 3)]);
        let steps = plan(&[step(8), step(8), step(8)], room);
        assert!(steps.iter().map(|(_, tokens)| tokens).sum::<usize>() <= FEW_TO);
    }

    /// Whatever waits, a pass has room for it and takes the oldest job.
    #[test]
    fn plans_keep_the_limits() {
        for seed in 0..20_000 {
            let numbers = crate::on_demand::tests::noise(seed + 1, 31);
            let number = |i: usize, most: usize| (numbers[i].abs() * most as f32) as usize;
            let wishes: Vec<Wish<'_>> = (0..1 + number(0, 9))
                .map(|i| match number(3 * i + 1, 4) {
                    0 => prompt(1 + number(3 * i + 2, 30)),
                    1 => prompt(1 + number(3 * i + 2, 600)),
                    // More of the prompt follows, so nobody needs logits yet.
                    2 => Wish {
                        logits: 0,
                        ..prompt(1 + number(3 * i + 2, [4, 300][number(3 * i + 3, 2)]))
                    },
                    _ => step(1 + number(3 * i + 2, FEW)),
                })
                .collect();
            for (tokens, mixed) in [(256, true), (64, true), (256, false)] {
                let plan = plan(&wishes, Room { tokens, mixed });
                let sum = |of: &dyn Fn(usize, usize) -> usize| -> usize {
                    plan.iter().map(|&(i, tokens)| of(i, tokens)).sum()
                };
                assert!(!plan.is_empty() && plan.len() <= SEQUENCES);
                assert!(plan
                    .iter()
                    .all(|&(i, n)| (1..=wishes[i].tokens).contains(&n)));
                assert!(sum(&|_, n| n) <= tokens);
                assert!(sum(&|_, n| if n <= FEW_TO { n } else { 0 }) <= ROWS);
                let logits = |i: usize, n: usize| match wishes[i] {
                    wish if wish.is_step() => n,
                    wish if wish.tokens == n => wish.logits,
                    _ => 0,
                };
                assert!(sum(&logits) <= ROWS);
            }
        }
    }
}
