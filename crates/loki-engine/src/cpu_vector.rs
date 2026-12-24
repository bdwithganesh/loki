//! Vector registers for the kernels of the CPU, and small functions on them.
//!
//! A kernel is written once as a generic function over [`Simd`] and compiled for
//! every instruction set by [`versions`]. The same input gives the same result bit
//! for bit on one computer, however the work is split.

/// Values per register of the widest instruction set. Buffers of the kernels are
/// padded to a multiple of it.
pub(crate) const WIDEST: usize = 16;

/// A cache line: loads that straddle two of them take twice as long.
#[repr(align(64))]
#[derive(Clone, Copy, Default)]
pub(crate) struct Line(#[allow(dead_code)] [f32; WIDEST]);

/// `values` as a flat slice.
pub(crate) fn flat(lines: &[Line]) -> &[f32] {
    // SAFETY: `Line` is an array of `WIDEST` values without padding.
    unsafe { std::slice::from_raw_parts(lines.as_ptr().cast(), lines.len() * WIDEST) }
}

/// `values` as a flat slice.
pub(crate) fn flat_mut(lines: &mut [Line]) -> &mut [f32] {
    // SAFETY: as in `flat`.
    unsafe { std::slice::from_raw_parts_mut(lines.as_mut_ptr().cast(), lines.len() * WIDEST) }
}

/// Make room for `values` values.
pub(crate) fn grow(lines: &mut Vec<Line>, values: usize) {
    let needed = values.div_ceil(WIDEST);
    if lines.len() < needed {
        lines.resize(needed, Line::default());
    }
}

/// A register of `f32` values.
///
/// # Safety
/// The computer has the instruction set of the type, and pointers are valid for
/// [`Self::LANES`] values.
pub(crate) unsafe trait Simd: Copy {
    const LANES: usize;
    /// Vectors that go through a kernel together: as many as the registers can hold
    /// the sums of, with four rows each.
    const TILE: usize;

    unsafe fn splat(value: f32) -> Self;
    unsafe fn load(from: *const f32) -> Self;
    unsafe fn store(self, to: *mut f32);
    unsafe fn add(self, other: Self) -> Self;
    unsafe fn sub(self, other: Self) -> Self;
    unsafe fn mul(self, other: Self) -> Self;
    unsafe fn div(self, other: Self) -> Self;
    unsafe fn min(self, other: Self) -> Self;
    unsafe fn max(self, other: Self) -> Self;
    /// `self * factor + summand`
    unsafe fn mul_add(self, factor: Self, summand: Self) -> Self;
    /// The lowest bits of the mantissa as the exponent of the result.
    unsafe fn exponent(self) -> Self;
    unsafe fn sum(self) -> f32;
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Simd;
    use std::arch::x86_64::*;

    unsafe impl Simd for __m512 {
        const LANES: usize = 16;
        const TILE: usize = 4;

        #[inline(always)]
        unsafe fn splat(value: f32) -> Self {
            _mm512_set1_ps(value)
        }
        #[inline(always)]
        unsafe fn load(from: *const f32) -> Self {
            _mm512_loadu_ps(from)
        }
        #[inline(always)]
        unsafe fn store(self, to: *mut f32) {
            _mm512_storeu_ps(to, self)
        }
        #[inline(always)]
        unsafe fn add(self, other: Self) -> Self {
            _mm512_add_ps(self, other)
        }
        #[inline(always)]
        unsafe fn sub(self, other: Self) -> Self {
            _mm512_sub_ps(self, other)
        }
        #[inline(always)]
        unsafe fn mul(self, other: Self) -> Self {
            _mm512_mul_ps(self, other)
        }
        #[inline(always)]
        unsafe fn div(self, other: Self) -> Self {
            _mm512_div_ps(self, other)
        }
        #[inline(always)]
        unsafe fn min(self, other: Self) -> Self {
            _mm512_min_ps(self, other)
        }
        #[inline(always)]
        unsafe fn max(self, other: Self) -> Self {
            _mm512_max_ps(self, other)
        }
        #[inline(always)]
        unsafe fn mul_add(self, factor: Self, summand: Self) -> Self {
            _mm512_fmadd_ps(self, factor, summand)
        }
        #[inline(always)]
        unsafe fn exponent(self) -> Self {
            let bits = _mm512_slli_epi32::<23>(_mm512_castps_si512(self));
            _mm512_castsi512_ps(_mm512_add_epi32(bits, _mm512_set1_epi32(0x3f80_0000)))
        }
        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            _mm512_reduce_add_ps(self)
        }
    }

    unsafe impl Simd for __m256 {
        const LANES: usize = 8;
        const TILE: usize = 2;

        #[inline(always)]
        unsafe fn splat(value: f32) -> Self {
            _mm256_set1_ps(value)
        }
        #[inline(always)]
        unsafe fn load(from: *const f32) -> Self {
            _mm256_loadu_ps(from)
        }
        #[inline(always)]
        unsafe fn store(self, to: *mut f32) {
            _mm256_storeu_ps(to, self)
        }
        #[inline(always)]
        unsafe fn add(self, other: Self) -> Self {
            _mm256_add_ps(self, other)
        }
        #[inline(always)]
        unsafe fn sub(self, other: Self) -> Self {
            _mm256_sub_ps(self, other)
        }
        #[inline(always)]
        unsafe fn mul(self, other: Self) -> Self {
            _mm256_mul_ps(self, other)
        }
        #[inline(always)]
        unsafe fn div(self, other: Self) -> Self {
            _mm256_div_ps(self, other)
        }
        #[inline(always)]
        unsafe fn min(self, other: Self) -> Self {
            _mm256_min_ps(self, other)
        }
        #[inline(always)]
        unsafe fn max(self, other: Self) -> Self {
            _mm256_max_ps(self, other)
        }
        #[inline(always)]
        unsafe fn mul_add(self, factor: Self, summand: Self) -> Self {
            _mm256_fmadd_ps(self, factor, summand)
        }
        #[inline(always)]
        unsafe fn exponent(self) -> Self {
            let bits = _mm256_slli_epi32::<23>(_mm256_castps_si256(self));
            _mm256_castsi256_ps(_mm256_add_epi32(bits, _mm256_set1_epi32(0x3f80_0000)))
        }
        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            let halves = _mm_add_ps(
                _mm256_castps256_ps128(self),
                _mm256_extractf128_ps::<1>(self),
            );
            halves.sum()
        }
    }

    /// Every x86-64 processor has these.
    unsafe impl Simd for __m128 {
        const LANES: usize = 4;
        const TILE: usize = 2;

        #[inline(always)]
        unsafe fn splat(value: f32) -> Self {
            _mm_set1_ps(value)
        }
        #[inline(always)]
        unsafe fn load(from: *const f32) -> Self {
            _mm_loadu_ps(from)
        }
        #[inline(always)]
        unsafe fn store(self, to: *mut f32) {
            _mm_storeu_ps(to, self)
        }
        #[inline(always)]
        unsafe fn add(self, other: Self) -> Self {
            _mm_add_ps(self, other)
        }
        #[inline(always)]
        unsafe fn sub(self, other: Self) -> Self {
            _mm_sub_ps(self, other)
        }
        #[inline(always)]
        unsafe fn mul(self, other: Self) -> Self {
            _mm_mul_ps(self, other)
        }
        #[inline(always)]
        unsafe fn div(self, other: Self) -> Self {
            _mm_div_ps(self, other)
        }
        #[inline(always)]
        unsafe fn min(self, other: Self) -> Self {
            _mm_min_ps(self, other)
        }
        #[inline(always)]
        unsafe fn max(self, other: Self) -> Self {
            _mm_max_ps(self, other)
        }
        #[inline(always)]
        unsafe fn mul_add(self, factor: Self, summand: Self) -> Self {
            _mm_add_ps(_mm_mul_ps(self, factor), summand)
        }
        #[inline(always)]
        unsafe fn exponent(self) -> Self {
            let bits = _mm_slli_epi32::<23>(_mm_castps_si128(self));
            _mm_castsi128_ps(_mm_add_epi32(bits, _mm_set1_epi32(0x3f80_0000)))
        }
        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            let pairs = _mm_add_ps(self, _mm_movehl_ps(self, self));
            _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps::<1>(pairs, pairs)))
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::Simd;
    use std::arch::aarch64::*;

    unsafe impl Simd for float32x4_t {
        const LANES: usize = 4;
        const TILE: usize = 4;

        #[inline(always)]
        unsafe fn splat(value: f32) -> Self {
            vdupq_n_f32(value)
        }
        #[inline(always)]
        unsafe fn load(from: *const f32) -> Self {
            vld1q_f32(from)
        }
        #[inline(always)]
        unsafe fn store(self, to: *mut f32) {
            vst1q_f32(to, self)
        }
        #[inline(always)]
        unsafe fn add(self, other: Self) -> Self {
            vaddq_f32(self, other)
        }
        #[inline(always)]
        unsafe fn sub(self, other: Self) -> Self {
            vsubq_f32(self, other)
        }
        #[inline(always)]
        unsafe fn mul(self, other: Self) -> Self {
            vmulq_f32(self, other)
        }
        #[inline(always)]
        unsafe fn div(self, other: Self) -> Self {
            vdivq_f32(self, other)
        }
        #[inline(always)]
        unsafe fn min(self, other: Self) -> Self {
            vminq_f32(self, other)
        }
        #[inline(always)]
        unsafe fn max(self, other: Self) -> Self {
            vmaxq_f32(self, other)
        }
        #[inline(always)]
        unsafe fn mul_add(self, factor: Self, summand: Self) -> Self {
            vfmaq_f32(summand, self, factor)
        }
        #[inline(always)]
        unsafe fn exponent(self) -> Self {
            let bits = vshlq_n_s32::<23>(vreinterpretq_s32_f32(self));
            vreinterpretq_f32_s32(vaddq_s32(bits, vdupq_n_s32(0x3f80_0000)))
        }
        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            vaddvq_f32(self)
        }
    }
}

/// Four values on processors without a version of their own.
#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct Plain([f32; 4]);

#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), allow(dead_code))]
impl Plain {
    #[inline(always)]
    fn with(self, other: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        let ([a, b, c, d], [e, g, h, i]) = (self.0, other.0);
        Self([f(a, e), f(b, g), f(c, h), f(d, i)])
    }
}

unsafe impl Simd for Plain {
    const LANES: usize = 4;
    const TILE: usize = 2;

    #[inline(always)]
    unsafe fn splat(value: f32) -> Self {
        Self([value; 4])
    }
    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        Self(from.cast::<[f32; 4]>().read_unaligned())
    }
    #[inline(always)]
    unsafe fn store(self, to: *mut f32) {
        to.cast::<[f32; 4]>().write_unaligned(self.0)
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        self.with(other, |a, b| a + b)
    }
    #[inline(always)]
    unsafe fn sub(self, other: Self) -> Self {
        self.with(other, |a, b| a - b)
    }
    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        self.with(other, |a, b| a * b)
    }
    #[inline(always)]
    unsafe fn div(self, other: Self) -> Self {
        self.with(other, |a, b| a / b)
    }
    #[inline(always)]
    unsafe fn min(self, other: Self) -> Self {
        self.with(other, |a, b| if a < b { a } else { b })
    }
    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        self.with(other, |a, b| if a > b { a } else { b })
    }
    #[inline(always)]
    unsafe fn mul_add(self, factor: Self, summand: Self) -> Self {
        self.mul(factor).add(summand)
    }
    #[inline(always)]
    unsafe fn exponent(self) -> Self {
        let bits = |x: f32| (x.to_bits() << 23).wrapping_add(0x3f80_0000);
        self.with(self, |x, _| f32::from_bits(bits(x)))
    }
    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        (self.0[0] + self.0[2]) + (self.0[1] + self.0[3])
    }
}

/// Compile the generic function `$body` for every instruction set and define `$name`,
/// which calls the best one of this computer.
///
/// The body has to be `#[inline(always)]`, and so has everything in it that uses
/// registers: only then do the instructions become part of the version.
macro_rules! versions {
    ($(#[$about:meta])* $vis:vis unsafe fn $name:ident($($arg:ident: $ty:ty),* $(,)?) = $body:ident;) => {
        $(#[$about])*
        #[allow(clippy::too_many_arguments)]
        $vis unsafe fn $name($($arg: $ty),*) {
            #[cfg(target_arch = "x86_64")]
            {
                use loki_gguf::quant::{simd_backend, SimdBackend};
                use std::arch::x86_64::{__m128, __m256, __m512};

                #[allow(clippy::too_many_arguments)]
                #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
                unsafe fn avx512($($arg: $ty),*) {
                    $body::<__m512>($($arg),*)
                }
                #[allow(clippy::too_many_arguments)]
                #[target_feature(enable = "avx2,fma")]
                unsafe fn avx2($($arg: $ty),*) {
                    $body::<__m256>($($arg),*)
                }
                match simd_backend() {
                    SimdBackend::Avx512 => avx512($($arg),*),
                    SimdBackend::Avx2 => avx2($($arg),*),
                    SimdBackend::Neon | SimdBackend::Scalar => $body::<__m128>($($arg),*),
                }
            }
            #[cfg(target_arch = "aarch64")]
            $body::<std::arch::aarch64::float32x4_t>($($arg),*);
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            $body::<$crate::cpu_vector::Plain>($($arg),*);
        }
    };
}
pub(crate) use versions;

/// `e^x` with an error of about one unit in the last place, 0 far below zero.
#[inline(always)]
pub(crate) unsafe fn exp<S: Simd>(x: S) -> S {
    let x = x.max(S::splat(-87.3)).min(S::splat(88.0));
    // Adding this number leaves the rounded value in the lowest bits.
    let shift = S::splat(12_582_912.0);
    let shifted = x.mul_add(S::splat(std::f32::consts::LOG2_E), shift);
    let n = shifted.sub(shift);
    let r = n.mul_add(S::splat(-0.693_145_75), x);
    let r = n.mul_add(S::splat(-1.428_606_8e-6), r);
    let mut sum = S::splat(1.987_569_1e-4);
    sum = sum.mul_add(r, S::splat(1.398_199_9e-3));
    sum = sum.mul_add(r, S::splat(8.333_452e-3));
    sum = sum.mul_add(r, S::splat(4.166_579_6e-2));
    sum = sum.mul_add(r, S::splat(0.166_666_67));
    sum = sum.mul_add(r, S::splat(0.5));
    let small = sum.mul_add(r.mul(r), r).add(S::splat(1.0));
    small.mul(shifted.exponent())
}

/// Sums of products of `Q` vectors with `R` rows of `len` values, added to `out[q][r]`.
///
/// The loops count, because the compiler does not keep the registers of an array in
/// registers when it is moved into an iterator.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
unsafe fn dot_tile<S: Simd, const Q: usize, const R: usize>(
    (vectors, vector_stride): (*const f32, usize),
    (rows, row_stride): (*const f32, usize),
    len: usize,
    (out, out_stride): (*mut f32, usize),
) {
    let mut sums = [[S::splat(0.0); R]; Q];
    let mut row = [S::splat(0.0); R];
    let mut at = 0;
    while at < len {
        for r in 0..R {
            row[r] = S::load(rows.add(r * row_stride + at));
        }
        for q in 0..Q {
            let vector = S::load(vectors.add(q * vector_stride + at));
            for r in 0..R {
                sums[q][r] = vector.mul_add(row[r], sums[q][r]);
            }
        }
        at += S::LANES;
    }
    for q in 0..Q {
        for r in 0..R {
            *out.add(q * out_stride + r) += sums[q][r].sum();
        }
    }
}

/// Add `Σ weights[q][r] * rows[r]` to `out[q]`.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
unsafe fn combine_tile<S: Simd, const Q: usize, const R: usize>(
    (weights, weight_stride): (*const f32, usize),
    (rows, row_stride): (*const f32, usize),
    len: usize,
    (out, out_stride): (*mut f32, usize),
) {
    let mut row = [S::splat(0.0); R];
    let mut at = 0;
    while at < len {
        for r in 0..R {
            row[r] = S::load(rows.add(r * row_stride + at));
        }
        for q in 0..Q {
            let to = out.add(q * out_stride + at);
            let mut sum = S::load(to);
            for r in 0..R {
                sum = S::splat(*weights.add(q * weight_stride + r)).mul_add(row[r], sum);
            }
            sum.store(to);
        }
        at += S::LANES;
    }
}

/// Split `vectors` × `rows` into tiles that fit into the registers.
macro_rules! tiles {
    ($(#[$about:meta])* $name:ident, $tile:ident, $rows_of_out:expr) => {
        $(#[$about])*
        #[inline(always)]
        pub(crate) unsafe fn $name<S: Simd>(
            vectors: (*const f32, usize, usize),
            rows: (*const f32, usize, usize),
            len: usize,
            out: (*mut f32, usize),
        ) {
            let (first, stride, count) = vectors;
            let (first_row, row_stride, row_count) = rows;
            let mut q = 0;
            while q < count {
                let tile = if count - q >= S::TILE { S::TILE } else { 1 };
                let mut r = 0;
                while r < row_count {
                    let four = row_count - r >= 4;
                    let (by_row, by_out): (usize, usize) = $rows_of_out(r);
                    let vectors = (first.add(q * stride + by_row), stride);
                    let rows = (first_row.add(r * row_stride), row_stride);
                    let out = (out.0.add(q * out.1 + by_out), out.1);
                    match (tile, four) {
                        (4, true) => $tile::<S, 4, 4>(vectors, rows, len, out),
                        (4, false) => $tile::<S, 4, 1>(vectors, rows, len, out),
                        (2, true) => $tile::<S, 2, 4>(vectors, rows, len, out),
                        (2, false) => $tile::<S, 2, 1>(vectors, rows, len, out),
                        (_, true) => $tile::<S, 1, 4>(vectors, rows, len, out),
                        (_, false) => $tile::<S, 1, 1>(vectors, rows, len, out),
                    }
                    r += if four { 4 } else { 1 };
                }
                q += tile;
            }
        }
    };
}

tiles! {
    /// Add the products of `(first, stride, count)` vectors and rows of `len` values,
    /// a multiple of [`WIDEST`], to `out[vector][row]`.
    dots, dot_tile, |r| (0, r)
}
tiles! {
    /// Add the rows of `len` values, a multiple of [`WIDEST`], times
    /// `weights[vector][row]` to `out[vector]`.
    combine, combine_tile, |r| (r, 0)
}

#[inline(always)]
unsafe fn activate_register<S: Simd>(gate: *const f32, up: *mut f32) {
    let gate = S::load(gate);
    let falling = exp(S::splat(0.0).sub(gate)).add(S::splat(1.0));
    gate.div(falling).mul(S::load(up)).store(up);
}

#[inline(always)]
unsafe fn activate_body<S: Simd>(gate: &[f32], up: &mut [f32]) {
    assert_eq!(gate.len(), up.len());
    let whole = up.len() / S::LANES * S::LANES;
    let mut at = 0;
    while at < whole {
        activate_register::<S>(gate.as_ptr().add(at), up.as_mut_ptr().add(at));
        at += S::LANES;
    }
    let (gate, up) = (&gate[whole..], &mut up[whole..]);
    if !up.is_empty() {
        let (mut g, mut u) = ([0.0; WIDEST], [0.0; WIDEST]);
        g[..up.len()].copy_from_slice(gate);
        u[..up.len()].copy_from_slice(up);
        // Fewer values are left than a register holds.
        activate_register::<S>(g.as_ptr(), u.as_mut_ptr());
        up.copy_from_slice(&u[..up.len()]);
    }
}

/// Turn `scores` into the weights `e^(score - largest)`. `len` is a multiple of
/// [`WIDEST`], and the first `used` scores count. `result` gets the largest score and
/// the sum of the weights.
#[inline(always)]
pub(crate) unsafe fn weights_of<S: Simd>(
    scores: *mut f32,
    used: usize,
    len: usize,
    result: &mut [f32; 2],
) {
    let mut largest = f32::NEG_INFINITY;
    for i in 0..used {
        largest = largest.max(*scores.add(i));
    }
    let offset = S::splat(largest);
    let mut at = 0;
    while at < len {
        exp(S::load(scores.add(at)).sub(offset)).store(scores.add(at));
        at += S::LANES;
    }
    for i in used..len {
        *scores.add(i) = 0.0;
    }
    let mut sum = S::splat(0.0);
    at = 0;
    while at < len {
        sum = sum.add(S::load(scores.add(at)));
        at += S::LANES;
    }
    *result = [largest, sum.sum()];
}

#[allow(clippy::needless_range_loop)]
#[inline(always)]
unsafe fn sum_of_squares_body<S: Simd>(x: &[f32], result: &mut f32) {
    let mut sums = [S::splat(0.0); 4];
    let step = 4 * S::LANES;
    let whole = x.len() / step * step;
    let mut at = 0;
    while at < whole {
        for i in 0..4 {
            let x = S::load(x.as_ptr().add(at + i * S::LANES));
            sums[i] = x.mul_add(x, sums[i]);
        }
        at += step;
    }
    *result = sums[0].add(sums[1]).add(sums[2].add(sums[3])).sum();
    for x in &x[whole..] {
        *result += x * x;
    }
}

versions! {
    unsafe fn activate_best(gate: &[f32], up: &mut [f32]) = activate_body;
}
versions! {
    unsafe fn sum_of_squares_best(x: &[f32], result: &mut f32) = sum_of_squares_body;
}

/// `up = silu(gate) * up`
pub(crate) fn activate(gate: &[f32], up: &mut [f32]) {
    // SAFETY: the version is one for this computer.
    unsafe { activate_best(gate, up) }
}

pub(crate) fn sum_of_squares(x: &[f32]) -> f32 {
    let mut result = 0.0;
    // SAFETY: the version is one for this computer.
    unsafe { sum_of_squares_best(x, &mut result) };
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as f32 / u32::MAX as f32 * 2.0 - 1.0
        };
        (0..n).map(|_| next()).collect()
    }

    /// Compare all functions of one instruction set with plain loops.
    #[inline(always)]
    unsafe fn check<S: Simd>() {
        for i in -1000..=1000 {
            let x = i as f32 * 0.0871;
            let mut y = [0.0; WIDEST];
            exp(S::splat(x)).store(y.as_mut_ptr());
            assert!((y[0] / x.exp() - 1.0).abs() < 3e-7, "e^{x} = {}", y[0]);
        }
        let mut y = [0.0; WIDEST];
        exp(S::splat(-1e9)).store(y.as_mut_ptr());
        assert!(y[0] < 2e-38);
        let (len, stride) = (48, 64);
        for (vectors, rows) in [(1, 1), (1, 7), (3, 4), (4, 5), (7, 9), (9, 8)] {
            let x = noise(vectors * stride, 1);
            let w = noise(rows * stride, 2);
            let mut out = vec![0.5; vectors * 16];
            dots::<S>(
                (x.as_ptr(), stride, vectors),
                (w.as_ptr(), stride, rows),
                len,
                (out.as_mut_ptr(), 16),
            );
            for (i, out) in out.iter().enumerate() {
                let (v, r) = (i / 16, i % 16);
                let mut expected = 0.5;
                if r < rows {
                    let pairs = x[v * stride..][..len].iter().zip(&w[r * stride..]);
                    expected += pairs.map(|(x, w)| x * w).sum::<f32>();
                }
                assert!((out - expected).abs() < 1e-5, "{vectors} x {rows}");
            }
            let factors = noise(vectors * 16, 3);
            let mut out = vec![0.5; vectors * stride];
            combine::<S>(
                (factors.as_ptr(), 16, vectors),
                (w.as_ptr(), stride, rows),
                len,
                (out.as_mut_ptr(), stride),
            );
            for (i, out) in out.iter().enumerate() {
                let (v, column) = (i / stride, i % stride);
                let mut expected = 0.5;
                for r in 0..if column < len { rows } else { 0 } {
                    expected += factors[v * 16 + r] * w[r * stride + column];
                }
                assert!((out - expected).abs() < 1e-5, "{vectors} x {rows}");
            }
        }
        for n in [1, 15, 16, 67] {
            let (gate, up) = (noise(n, 4), noise(n, 5));
            let mut out = up.clone();
            activate_body::<S>(&gate, &mut out);
            for i in 0..n {
                let expected = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
                assert!((out[i] - expected).abs() < 1e-6);
            }
            let mut sum = 0.0;
            sum_of_squares_body::<S>(&gate, &mut sum);
            assert!((sum - gate.iter().map(|x| x * x).sum::<f32>()).abs() < 1e-5);
        }
        let mut scores = noise(32, 6);
        let largest = scores[..21].iter().copied().fold(f32::MIN, f32::max);
        let expected: Vec<f32> = scores.iter().map(|s| (s - largest).exp()).collect();
        let mut result = [0.0; 2];
        weights_of::<S>(scores.as_mut_ptr(), 21, 32, &mut result);
        assert_eq!(result[0], largest);
        assert!((result[1] - expected[..21].iter().sum::<f32>()).abs() < 1e-4);
        for (i, weight) in scores.iter().enumerate() {
            let expected = if i < 21 { expected[i] } else { 0.0 };
            assert!((weight - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn every_instruction_set_computes_the_same() {
        // SAFETY: the instruction sets are there.
        unsafe {
            check::<Plain>();
            #[cfg(target_arch = "aarch64")]
            check::<std::arch::aarch64::float32x4_t>();
            #[cfg(target_arch = "x86_64")]
            {
                use std::arch::x86_64::{__m128, __m256, __m512};
                check::<__m128>();
                #[target_feature(enable = "avx2,fma")]
                unsafe fn avx2() {
                    check::<__m256>()
                }
                #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
                unsafe fn avx512() {
                    check::<__m512>()
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    avx2();
                }
                if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq") {
                    avx512();
                }
            }
        }
    }
}
