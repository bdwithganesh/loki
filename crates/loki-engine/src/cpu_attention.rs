//! Attention of one or many tokens over the cached keys and values on the CPU.
//!
//! The positions are processed in spans. A task computes for some tokens and one key
//! head the scores of a span, turns them into weights relative to the largest one and
//! adds up the values. Spans are then merged like in a softmax over all of them. So
//! the keys and values of a span are read once and converted once for all heads and
//! tokens that need them.

use std::cell::RefCell;

use half::f16;

use crate::cpu_vector::{combine, dots, exp, flat_mut, grow, versions, weights_of, Line, Simd};
use crate::cpu_vector::{flat, WIDEST};
use crate::forward::{convert_f16_to_f32, SendPtr};
use crate::par::parallel_chunks;

/// Positions whose scores are weighted together.
const SPAN: usize = 256;
/// Positions that are converted together: they fit into the L1 cache.
const BLOCK: usize = 32;
/// Tokens of a prompt that share the converted keys and values.
const TOKENS: usize = 8;

/// Cached keys or values of one layer: `[position][head][length]`.
#[derive(Clone, Copy)]
pub(crate) enum Cached<'a> {
    F16(&'a [f16]),
    F32(&'a [f32]),
    /// Every head of a position is multiplied with a scale.
    I8(&'a [i8], &'a [f32]),
}

#[derive(Clone, Copy)]
pub(crate) struct Attention<'a> {
    pub(crate) keys: Cached<'a>,
    pub(crate) values: Cached<'a>,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) key_len: usize,
    pub(crate) value_len: usize,
    /// Positions that fit into the cache. The one after them takes the place of the first.
    pub(crate) rows: usize,
    /// A token sees itself and the ones before it, this many in all.
    pub(crate) window: usize,
}

/// Intermediate results of [`Attention::run`], reused between calls.
#[derive(Default)]
pub(crate) struct Scratch {
    queries: Vec<Line>,
    /// The spans of a single token: `[key head][span][query][value]`.
    parts: Vec<Line>,
    /// Largest score and sum of the weights, for each query of `parts`.
    totals: Vec<[f32; 2]>,
}

/// Buffers of a thread.
#[derive(Default)]
struct Local {
    rows: Vec<Line>,
    scores: Vec<Line>,
    sums: Vec<Line>,
    totals: Vec<[f32; 2]>,
}

thread_local! {
    static LOCAL: RefCell<Local> = RefCell::default();
}

/// No position was seen yet.
const NOTHING: [f32; 2] = [f32::NEG_INFINITY, 0.0];

impl Cached<'_> {
    /// Convert `rows` positions of `head` from `first` on into rows of `stride` values,
    /// zeros at their ends, and ask for the ones after them. The cache is a ring of
    /// `ring` positions.
    #[allow(clippy::too_many_arguments)]
    fn load(
        self,
        first: usize,
        rows: usize,
        ring: usize,
        head: usize,
        heads: usize,
        len: usize,
        out: &mut [f32],
    ) {
        let stride = len.next_multiple_of(WIDEST);
        let mut place = first % ring;
        for out in out.chunks_exact_mut(stride).take(rows) {
            let index = place * heads + head;
            place = if place + 1 == ring { 0 } else { place + 1 };
            let at = index * len;
            let ahead = (index + 8 * heads) * len;
            out[len..].fill(0.0);
            match self {
                Self::F16(all) => {
                    prefetch(all, ahead, len);
                    convert_f16_to_f32(&all[at..at + len], &mut out[..len]);
                }
                Self::F32(all) => {
                    prefetch(all, ahead, len);
                    out[..len].copy_from_slice(&all[at..at + len]);
                }
                Self::I8(all, scales) => {
                    prefetch(all, ahead, len);
                    let scale = scales[index];
                    for (out, value) in out[..len].iter_mut().zip(&all[at..at + len]) {
                        *out = f32::from(*value) * scale;
                    }
                }
            }
        }
    }
}

/// Ask for `len` values at `at`: with several heads per position, the hardware does not
/// see the pattern.
#[inline(always)]
fn prefetch<T>(all: &[T], at: usize, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if let Some(values) = all.get(at..at + len) {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        for line in values.chunks(64 / size_of::<T>()) {
            // SAFETY: a hint for an address within the slice.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast()) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (all, at, len);
}

/// Queries of a task and the part of the cache that they look at.
#[derive(Clone, Copy)]
struct Work {
    kv_head: usize,
    /// First query head and how many share the key head.
    head: usize,
    group: usize,
    /// First token of the batch and how many.
    token: usize,
    tokens: usize,
    /// Position of the first token of the batch.
    start: usize,
    /// First position of the span.
    span: usize,
}

impl Attention<'_> {
    /// Attention of the tokens at positions `start..`, whose keys and values are in the
    /// cache already. `queries` is `[token][head][key_len]`, `out` is
    /// `[token][head][value_len]`.
    pub(crate) fn run(
        &self,
        queries: &[f32],
        start: usize,
        out: &mut [f32],
        scratch: &mut Scratch,
    ) {
        let (query_dim, out_dim) = (self.heads * self.key_len, self.heads * self.value_len);
        let tokens = queries.len() / query_dim;
        assert!(queries.len() == tokens * query_dim && out.len() == tokens * out_dim);
        let query_stride = self.key_len.next_multiple_of(WIDEST);
        let value_stride = self.value_len.next_multiple_of(WIDEST);
        grow(&mut scratch.queries, tokens * self.heads * query_stride);
        let scale = 1.0 / (self.key_len as f32).sqrt();
        let padded = flat_mut(&mut scratch.queries).chunks_exact_mut(query_stride);
        for (padded, query) in padded.zip(queries.chunks_exact(self.key_len)) {
            let (values, rest) = padded.split_at_mut(query.len());
            for (value, query) in values.iter_mut().zip(query) {
                *value = query * scale;
            }
            rest.fill(0.0);
        }
        let queries = flat(&scratch.queries);
        let group = self.heads.div_ceil(self.kv_heads);
        let heads_of = |kv_head: usize| {
            let head = (kv_head * group).min(self.heads);
            (head, group.min(self.heads - head))
        };
        let out = SendPtr(out.as_mut_ptr());
        let write = |token: usize, head: usize, sums: &[f32], total: f32| {
            let to = (token * self.heads + head) * self.value_len;
            for (i, sum) in sums[..self.value_len].iter().enumerate() {
                // SAFETY: every token and head belongs to one task.
                unsafe { out.write(to + i, sum / total) };
            }
        };
        // Spans before the window of the first token are left out.
        let first_span = (start + 1).saturating_sub(self.window) / SPAN;
        let spans = (start + tokens).div_ceil(SPAN) - first_span;
        if tokens > 1 {
            let tiles = tokens.div_ceil(TOKENS);
            parallel_chunks(tiles * self.kv_heads, 1, |task| {
                let (tile, kv_head) = (task / self.kv_heads, task % self.kv_heads);
                let (head, group) = heads_of(kv_head);
                let token = tile * TOKENS;
                let mut work = Work {
                    kv_head,
                    head,
                    group,
                    token,
                    tokens: TOKENS.min(tokens - token),
                    start,
                    span: 0,
                };
                LOCAL.with_borrow_mut(|local| {
                    let count = work.tokens * group;
                    let mut sums = std::mem::take(&mut local.sums);
                    let mut totals = std::mem::take(&mut local.totals);
                    grow(&mut sums, 2 * count * value_stride);
                    totals.clear();
                    totals.resize(2 * count, NOTHING);
                    let (all, part) = flat_mut(&mut sums).split_at_mut(count * value_stride);
                    let (all_totals, part_totals) = totals.split_at_mut(count);
                    for span in 0..spans {
                        work.span = (first_span + span) * SPAN;
                        self.span(work, queries, part, part_totals, local);
                        // SAFETY: the version is one for this computer.
                        unsafe { merge(all, all_totals, part, part_totals) };
                    }
                    for query in 0..count {
                        let sums = &all[query * value_stride..][..value_stride];
                        let (token, head) = (token + query / group, head + query % group);
                        write(token, head, sums, all_totals[query][1]);
                    }
                    local.sums = sums;
                    local.totals = totals;
                });
            });
            return;
        }
        let part_len = group * value_stride;
        let parts = spans * self.kv_heads;
        grow(&mut scratch.parts, parts * part_len);
        if scratch.totals.len() < parts * group {
            scratch.totals.resize(parts * group, NOTHING);
        }
        let sums = SendPtr(scratch.parts.as_mut_ptr().cast());
        let totals = SendPtr(scratch.totals.as_mut_ptr().cast());
        // SAFETY of the calls: only one task at a time uses a part.
        let part = |index: usize, group: usize| unsafe {
            (
                std::slice::from_raw_parts_mut(
                    sums.get().add(index * part_len),
                    group * value_stride,
                ),
                std::slice::from_raw_parts_mut(
                    totals
                        .get()
                        .cast::<[f32; 2]>()
                        .add(index * (part_len / value_stride)),
                    group,
                ),
            )
        };
        parallel_chunks(parts, 1, |index| {
            let (kv_head, span) = (index / spans, index % spans);
            let (head, group) = heads_of(kv_head);
            let work = Work {
                kv_head,
                head,
                group,
                token: 0,
                tokens: 1,
                start,
                span: (first_span + span) * SPAN,
            };
            let (sums, totals) = part(index, group);
            LOCAL.with_borrow_mut(|local| self.span(work, queries, sums, totals, local));
        });
        for kv_head in 0..self.kv_heads {
            let (head, group) = heads_of(kv_head);
            let (all, all_totals) = part(kv_head * spans, group);
            for span in 1..spans {
                let (sums, totals) = part(kv_head * spans + span, group);
                // SAFETY: the version is one for this computer.
                unsafe { merge(all, all_totals, sums, totals) };
            }
            for query in 0..group {
                let sums = &all[query * value_stride..][..value_stride];
                write(0, head + query, sums, all_totals[query][1]);
            }
        }
    }

    /// Weighted sums of the values of one span, not divided by the sum of the weights.
    fn span(
        &self,
        work: Work,
        queries: &[f32],
        sums: &mut [f32],
        totals: &mut [[f32; 2]],
        local: &mut Local,
    ) {
        let query_stride = self.key_len.next_multiple_of(WIDEST);
        let value_stride = self.value_len.next_multiple_of(WIDEST);
        let count = work.tokens * work.group;
        let end = (work.start + work.token + work.tokens).min(work.span + SPAN);
        // The first position that the first token sees.
        let oldest = (work.start + work.token + 1).saturating_sub(self.window);
        let begin = work.span + oldest.saturating_sub(work.span) / BLOCK * BLOCK;
        sums[..count * value_stride].fill(0.0);
        if end <= begin {
            totals[..count].fill(NOTHING);
            return;
        }
        grow(&mut local.rows, BLOCK * query_stride.max(value_stride));
        grow(&mut local.scores, (count + work.tokens) * SPAN);
        let rows = flat_mut(&mut local.rows);
        let scores = &mut flat_mut(&mut local.scores)[..count * SPAN];
        scores.fill(0.0);
        // The heads of a token are next to each other, the tokens are not.
        let query = |token: usize| {
            &queries[((work.token + token) * self.heads + work.head) * query_stride..]
                [..work.group * query_stride]
        };
        for first in (begin..end).step_by(BLOCK) {
            let count = BLOCK.min(end - first);
            self.keys.load(
                first,
                count,
                self.rows,
                work.kv_head,
                self.kv_heads,
                self.key_len,
                rows,
            );
            for token in 0..work.tokens {
                let scores = &mut scores[token * work.group * SPAN + first - work.span..];
                // SAFETY: `BLOCK` positions of `group` queries fit into the buffers.
                unsafe {
                    score(query(token), query_stride, rows, count, scores);
                }
            }
        }
        for (i, (scores, total)) in scores.chunks_exact_mut(SPAN).zip(&mut *totals).enumerate() {
            // A token does not see the ones after it, nor those before its window.
            let next = work.start + work.token + i / work.group + 1;
            let used = next.saturating_sub(work.span).min(SPAN);
            let hidden = next.saturating_sub(self.window);
            let hidden = hidden.saturating_sub(work.span).min(SPAN);
            if hidden >= used {
                scores.fill(0.0);
                *total = NOTHING;
                continue;
            }
            scores[..hidden].fill(f32::NEG_INFINITY);
            // SAFETY: the version is one for this computer.
            unsafe { weigh(scores, used, total) };
            scores[..hidden].fill(0.0);
        }
        for first in (begin..end).step_by(BLOCK) {
            let positions = BLOCK.min(end - first);
            self.values.load(
                first,
                positions,
                self.rows,
                work.kv_head,
                self.kv_heads,
                self.value_len,
                rows,
            );
            // SAFETY: `positions` rows and weights and `count` sums are in the buffers.
            unsafe {
                add_values(
                    &scores[first - work.span..],
                    rows,
                    positions,
                    value_stride,
                    count,
                    sums,
                );
            }
        }
    }
}

#[inline(always)]
unsafe fn score_body<S: Simd>(
    queries: &[f32],
    stride: usize,
    rows: &[f32],
    count: usize,
    scores: &mut [f32],
) {
    let vectors = (queries.as_ptr(), stride, queries.len() / stride);
    let rows = (rows.as_ptr(), stride, count);
    dots::<S>(vectors, rows, stride, (scores.as_mut_ptr(), SPAN));
}

#[inline(always)]
unsafe fn weigh_body<S: Simd>(scores: &mut [f32], used: usize, total: &mut [f32; 2]) {
    let len = used.next_multiple_of(WIDEST);
    scores[len..].fill(0.0);
    weights_of::<S>(scores.as_mut_ptr(), used, len, total);
}

#[inline(always)]
unsafe fn add_values_body<S: Simd>(
    weights: &[f32],
    rows: &[f32],
    positions: usize,
    stride: usize,
    count: usize,
    sums: &mut [f32],
) {
    let weights = (weights.as_ptr(), SPAN, count);
    let rows = (rows.as_ptr(), stride, positions);
    combine::<S>(weights, rows, stride, (sums.as_mut_ptr(), stride));
}

/// Add the sums of another span: the weights of both are relative to their own
/// largest score.
#[inline(always)]
unsafe fn merge_body<S: Simd>(
    all: &mut [f32],
    all_totals: &mut [[f32; 2]],
    part: &[f32],
    part_totals: &[[f32; 2]],
) {
    if all_totals.is_empty() {
        return;
    }
    let stride = all.len() / all_totals.len();
    for (query, (total, new)) in all_totals.iter_mut().zip(part_totals).enumerate() {
        if new[0] == f32::NEG_INFINITY {
            continue;
        }
        if total[0] == f32::NEG_INFINITY {
            // Nothing was added yet: `all` still has the sums of an earlier call.
            all[query * stride..][..stride].copy_from_slice(&part[query * stride..][..stride]);
            *total = *new;
            continue;
        }
        let largest = total[0].max(new[0]);
        let mut factors = [0.0; WIDEST];
        exp(S::splat(total[0] - largest)).store(factors.as_mut_ptr());
        let old = factors[0];
        exp(S::splat(new[0] - largest)).store(factors.as_mut_ptr());
        let added = factors[0];
        let (all, part) = (
            &mut all[query * stride..][..stride],
            &part[query * stride..][..stride],
        );
        let mut at = 0;
        while at < stride {
            let to = all.as_mut_ptr().add(at);
            let sum = S::load(part.as_ptr().add(at)).mul(S::splat(added));
            S::load(to).mul_add(S::splat(old), sum).store(to);
            at += S::LANES;
        }
        *total = [largest, total[1] * old + new[1] * added];
    }
}

versions! {
    unsafe fn score(
        queries: &[f32],
        stride: usize,
        rows: &[f32],
        count: usize,
        scores: &mut [f32],
    ) = score_body;
}
versions! {
    unsafe fn weigh(scores: &mut [f32], used: usize, total: &mut [f32; 2]) = weigh_body;
}
versions! {
    unsafe fn add_values(
        weights: &[f32],
        rows: &[f32],
        positions: usize,
        stride: usize,
        count: usize,
        sums: &mut [f32],
    ) = add_values_body;
}
versions! {
    unsafe fn merge(
        all: &mut [f32],
        all_totals: &mut [[f32; 2]],
        part: &[f32],
        part_totals: &[[f32; 2]],
    ) = merge_body;
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::vec::HalfFloatVecExt;

    fn noise(n: usize, seed: usize) -> Vec<f32> {
        let value = |i: usize| (i * 7919 + seed * 104_729) % 1009;
        (0..n).map(|i| value(i) as f32 / 504.5 - 1.0).collect()
    }

    /// Buffers are reused, and what an earlier call left in them must not show up in a
    /// result, not even as a tiny number instead of zero.
    #[test]
    fn a_batch_does_not_depend_on_earlier_ones() {
        // Rows of 20 values have padding.
        for len in [32, 20] {
            zeros_stay_zeros(len);
        }
    }

    fn zeros_stay_zeros(len: usize) {
        let (heads, tokens) = (2, 24);
        let all = tokens * heads;
        let (keys, scales) = (vec![1i8; all * len], vec![0.5f32; all]);
        let queries = noise(all * len, 3);
        let run = |value: i8, scale: f32| {
            let (values, value_scales) = (vec![value; all * len], vec![scale; all]);
            let attention = Attention {
                keys: Cached::I8(&keys, &scales),
                values: Cached::I8(&values, &value_scales),
                heads,
                kv_heads: heads,
                key_len: len,
                value_len: len,
                rows: usize::MAX,
                window: usize::MAX,
            };
            let mut out = vec![0.0; all * len];
            attention.run(&queries, 0, &mut out, &mut Scratch::default());
            out
        };
        for earlier in [1.0, f32::NAN] {
            for _ in 0..8 {
                run(100, earlier);
            }
            let out = run(0, 1.0);
            assert!(out.iter().all(|x| x.to_bits() == 0), "after {earlier}");
        }
    }

    /// Softmax over all scores, as in the textbook.
    fn expected(a: &Attention, q: &[f32], k: &[f32], v: &[f32], last: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for head in 0..a.heads {
            let q = &q[head * a.key_len..][..a.key_len];
            let kv_head = head / a.heads.div_ceil(a.kv_heads);
            let row = |all: &[f32], pos: usize, len: usize| {
                all[(pos * a.kv_heads + kv_head) * len..][..len].to_vec()
            };
            let oldest = (last + 1).saturating_sub(a.window);
            let scores: Vec<f64> = (oldest..=last)
                .map(|pos| {
                    let k = row(k, pos, a.key_len);
                    let dot: f64 = q.iter().zip(k).map(|(q, k)| f64::from(q * k)).sum();
                    dot / (a.key_len as f64).sqrt()
                })
                .collect();
            let largest = scores.iter().copied().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - largest).exp()).collect();
            let total: f64 = weights.iter().sum();
            for i in 0..a.value_len {
                let value = |pos: usize| f64::from(row(v, pos, a.value_len)[i]);
                let sum: f64 = (oldest..=last)
                    .map(|pos| weights[pos - oldest] * value(pos))
                    .sum();
                out.push((sum / total) as f32);
            }
        }
        out
    }

    #[test]
    fn attention_matches_a_plain_softmax_for_any_number_of_tokens() {
        for (heads, kv_heads, key_len, value_len, positions) in [
            (4, 2, 16, 16, 9),
            (3, 3, 8, 24, 300),
            (8, 1, 64, 64, 2 * SPAN),
            (6, 2, 20, 12, 2 * SPAN + 45),
        ] {
            let k = noise(positions * kv_heads * key_len, 1);
            let v = noise(positions * kv_heads * value_len, 2);
            let q = noise(positions * heads * key_len, 3);
            let q: Vec<f32> = q.iter().map(|q| q * 3.0).collect();
            let half = |values: &[f32]| Vec::<f16>::from_f32_slice(values);
            let (k16, v16) = (half(&k), half(&v));
            let scales = |values: &[f32], len: usize| -> (Vec<i8>, Vec<f32>) {
                let mut small = vec![0; values.len()];
                let scales = values
                    .chunks(len)
                    .zip(small.chunks_mut(len))
                    .map(|(x, q)| crate::forward::quantize_head_i8(x, q));
                let scales = scales.collect();
                (small, scales)
            };
            let ((k8, ks), (v8, vs)) = (scales(&k, key_len), scales(&v, value_len));
            let caches = [
                (Cached::F16(&k16), Cached::F16(&v16), 2e-3),
                (Cached::I8(&k8, &ks), Cached::I8(&v8, &vs), 3e-2),
            ];
            for (keys, values, tolerance) in caches {
                let attention = Attention {
                    keys,
                    values,
                    heads,
                    kv_heads,
                    key_len,
                    value_len,
                    rows: positions,
                    window: usize::MAX,
                };
                let (q_len, o_len) = (heads * key_len, heads * value_len);
                let mut scratch = Scratch::default();
                let mut single = vec![0.0; positions * o_len];
                for (pos, out) in single.chunks_mut(o_len).enumerate() {
                    attention.run(&q[pos * q_len..][..q_len], pos, out, &mut scratch);
                }
                for pos in [0, 7, positions - 1] {
                    let expected = expected(&attention, &q[pos * q_len..], &k, &v, pos);
                    for (a, b) in single[pos * o_len..].iter().zip(&expected) {
                        assert!((a - b).abs() < tolerance, "{heads} heads at {pos}: {a} {b}");
                    }
                }
                for (start, count) in [(0, positions), (positions - 5, 5), (2, 3)] {
                    let mut out = vec![0.0; count * o_len];
                    let q = &q[start * q_len..][..count * q_len];
                    attention.run(q, start, &mut out, &mut scratch);
                    assert_eq!(out, single[start * o_len..][..count * o_len]);
                }
            }
        }
    }

    /// A cache that has only room for a window and the tokens of a pass.
    #[test]
    fn windows_and_rings_match_a_plain_softmax() {
        let (heads, kv_heads, len, positions, most) = (4, 2, 20, 900, 64);
        let k = noise(positions * kv_heads * len, 1);
        let v = noise(positions * kv_heads * len, 2);
        let q = noise(positions * heads * len, 3);
        let (kv_len, q_len) = (kv_heads * len, heads * len);
        let mut scratch = Scratch::default();
        for window in [1, 4, SPAN - 1, SPAN, SPAN + 1, 300] {
            let rows = window + most - 1;
            // What is in the ring after the token at `last`. Older values are gone.
            let ring = |all: &[f32], last: usize| {
                let mut ring = vec![1e6; rows * kv_len];
                for pos in (last + 1).saturating_sub(rows)..=last {
                    ring[pos % rows * kv_len..][..kv_len]
                        .copy_from_slice(&all[pos * kv_len..][..kv_len]);
                }
                ring
            };
            for (start, count) in [(0, 1), (0, most), (200, most), (250, 9), (836, most)] {
                let (keys, values) = (ring(&k, start + count - 1), ring(&v, start + count - 1));
                let attention = Attention {
                    keys: Cached::F32(&keys),
                    values: Cached::F32(&values),
                    heads,
                    kv_heads,
                    key_len: len,
                    value_len: len,
                    rows,
                    window,
                };
                let mut out = vec![0.0; count * q_len];
                let queries = &q[start * q_len..][..count * q_len];
                attention.run(queries, start, &mut out, &mut scratch);
                for (i, out) in out.chunks(q_len).enumerate() {
                    let pos = start + i;
                    let query = &q[pos * q_len..][..q_len];
                    let expected = expected(&attention, query, &k, &v, pos);
                    for (a, b) in out.iter().zip(&expected) {
                        assert!((a - b).abs() < 1e-5, "window {window} at {pos}: {a} {b}");
                    }
                    let mut single = vec![0.0; q_len];
                    attention.run(query, pos, &mut single, &mut scratch);
                    assert_eq!(out, single, "window {window} at {pos}");
                }
            }
        }
    }
}
