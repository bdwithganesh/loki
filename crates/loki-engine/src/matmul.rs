//! Dense `f32` matrix product for the vision tower.

use loki_gguf::quant::{simd_backend, SimdBackend};

/// Destination of [`products`]: value `(row, input)` is `row * row_stride +
/// input * input_stride` values behind the pointer.
#[derive(Clone, Copy)]
pub(crate) struct Output {
    pub ptr: *mut f32,
    pub row_stride: usize,
    pub input_stride: usize,
}

// SAFETY: a plain address; `products` states what its callers have to ensure.
unsafe impl Send for Output {}
unsafe impl Sync for Output {}

impl Output {
    /// The same matrix from `row` and `input` on.
    ///
    /// # Safety
    /// That value has to be inside the matrix.
    pub unsafe fn at(self, row: usize, input: usize) -> Self {
        let offset = row * self.row_stride + input * self.input_stride;
        Self {
            ptr: self.ptr.add(offset),
            ..self
        }
    }
}

/// Write the dot product of every row of `rows` with every row of `inputs`,
/// both with `cols` values per row.
///
/// # Safety
/// `out` has to be valid for a value per row and input, and nothing else may
/// access these values meanwhile.
pub(crate) unsafe fn products(rows: &[f32], inputs: &[f32], cols: usize, out: Output) {
    match simd_backend() {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 => products_avx512(rows, inputs, cols, out),
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2 => products_avx2(rows, inputs, cols, out),
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => products_neon(rows, inputs, cols, out),
        _ => tiles::<1, 1>(rows, inputs, cols, out, [scalar; 4]),
    }
}

/// Products of a few rows and inputs at `rows`, `inputs`.
type Kernel = unsafe fn(*const f32, *const f32, usize, Output);

/// Cover the product with tiles of `R` rows and `I` inputs, and with smaller
/// ones at the edges. `kernels` are for `R x I`, `R x 1`, `1 x I` and `1 x 1`.
#[inline(always)]
unsafe fn tiles<const R: usize, const I: usize>(
    rows: &[f32],
    inputs: &[f32],
    cols: usize,
    out: Output,
    kernels: [Kernel; 4],
) {
    let (n_rows, n_inputs) = (rows.len() / cols, inputs.len() / cols);
    let mut input = 0;
    while input < n_inputs {
        let many_inputs = input + I <= n_inputs;
        let mut row = 0;
        while row < n_rows {
            let many_rows = row + R <= n_rows;
            let kernel = kernels[usize::from(!many_rows) * 2 + usize::from(!many_inputs)];
            kernel(
                rows.as_ptr().add(row * cols),
                inputs.as_ptr().add(input * cols),
                cols,
                out.at(row, input),
            );
            row += if many_rows { R } else { 1 };
        }
        input += if many_inputs { I } else { 1 };
    }
}

unsafe fn scalar(row: *const f32, input: *const f32, cols: usize, out: Output) {
    let mut sum = 0.0;
    for c in 0..cols {
        sum += *row.add(c) * *input.add(c);
    }
    *out.ptr = sum;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn products_avx512(rows: &[f32], inputs: &[f32], cols: usize, out: Output) {
    let kernels: [Kernel; 4] = [
        kernel_avx512::<4, 6>,
        kernel_avx512::<4, 1>,
        kernel_avx512::<1, 6>,
        kernel_avx512::<1, 1>,
    ];
    tiles::<4, 6>(rows, inputs, cols, out, kernels)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn kernel_avx512<const R: usize, const I: usize>(
    rows: *const f32,
    inputs: *const f32,
    cols: usize,
    out: Output,
) {
    use std::arch::x86_64::*;
    let mut sums = [[_mm512_setzero_ps(); I]; R];
    let mut c = 0;
    while c < cols {
        let left = (cols - c).min(16);
        let mask = (u32::MAX >> (32 - left)) as __mmask16;
        let mut row = [_mm512_setzero_ps(); R];
        for (r, row) in row.iter_mut().enumerate() {
            *row = _mm512_maskz_loadu_ps(mask, rows.add(r * cols + c));
        }
        for i in 0..I {
            let input = _mm512_maskz_loadu_ps(mask, inputs.add(i * cols + c));
            for r in 0..R {
                sums[r][i] = _mm512_fmadd_ps(row[r], input, sums[r][i]);
            }
        }
        c += 16;
    }
    for (r, sums) in sums.iter().enumerate() {
        for (i, sum) in sums.iter().enumerate() {
            *out.at(r, i).ptr = _mm512_reduce_add_ps(*sum);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn products_avx2(rows: &[f32], inputs: &[f32], cols: usize, out: Output) {
    let kernels: [Kernel; 4] = [
        kernel_avx2::<2, 5>,
        kernel_avx2::<2, 1>,
        kernel_avx2::<1, 5>,
        kernel_avx2::<1, 1>,
    ];
    tiles::<2, 5>(rows, inputs, cols, out, kernels)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_avx2<const R: usize, const I: usize>(
    rows: *const f32,
    inputs: *const f32,
    cols: usize,
    out: Output,
) {
    use std::arch::x86_64::*;
    let mut sums = [[_mm256_setzero_ps(); I]; R];
    let whole = cols / 8 * 8;
    let mut c = 0;
    while c < whole {
        let mut row = [_mm256_setzero_ps(); R];
        for (r, row) in row.iter_mut().enumerate() {
            *row = _mm256_loadu_ps(rows.add(r * cols + c));
        }
        for i in 0..I {
            let input = _mm256_loadu_ps(inputs.add(i * cols + c));
            for r in 0..R {
                sums[r][i] = _mm256_fmadd_ps(row[r], input, sums[r][i]);
            }
        }
        c += 8;
    }
    for (r, sums) in sums.iter().enumerate() {
        for (i, sum) in sums.iter().enumerate() {
            let mut lanes = [0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), *sum);
            let mut sum: f32 = lanes.iter().sum();
            for c in whole..cols {
                sum += *rows.add(r * cols + c) * *inputs.add(i * cols + c);
            }
            *out.at(r, i).ptr = sum;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn products_neon(rows: &[f32], inputs: &[f32], cols: usize, out: Output) {
    let kernels: [Kernel; 4] = [
        kernel_neon::<4, 4>,
        kernel_neon::<4, 1>,
        kernel_neon::<1, 4>,
        kernel_neon::<1, 1>,
    ];
    tiles::<4, 4>(rows, inputs, cols, out, kernels)
}

#[cfg(target_arch = "aarch64")]
unsafe fn kernel_neon<const R: usize, const I: usize>(
    rows: *const f32,
    inputs: *const f32,
    cols: usize,
    out: Output,
) {
    use std::arch::aarch64::*;
    let mut sums = [[vdupq_n_f32(0.0); I]; R];
    let whole = cols / 4 * 4;
    for c in (0..whole).step_by(4) {
        let mut row = [vdupq_n_f32(0.0); R];
        for (r, row) in row.iter_mut().enumerate() {
            *row = vld1q_f32(rows.add(r * cols + c));
        }
        for i in 0..I {
            let input = vld1q_f32(inputs.add(i * cols + c));
            for r in 0..R {
                sums[r][i] = vfmaq_f32(sums[r][i], row[r], input);
            }
        }
    }
    for (r, sums) in sums.iter().enumerate() {
        for (i, sum) in sums.iter().enumerate() {
            let mut sum = vaddvq_f32(*sum);
            for c in whole..cols {
                sum += *rows.add(r * cols + c) * *inputs.add(i * cols + c);
            }
            *out.at(r, i).ptr = sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_matches_plain_loops() {
        let value = |i: usize| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0;
        for (n_rows, n_inputs, cols) in [(1, 1, 1), (9, 13, 35), (4, 6, 16), (3, 5, 72)] {
            let rows: Vec<f32> = (0..n_rows * cols).map(value).collect();
            let inputs: Vec<f32> = (0..n_inputs * cols).map(|i| value(i * 3 + 5)).collect();
            type Products = unsafe fn(&[f32], &[f32], usize, Output);
            #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
            let mut backends: Vec<Products> = vec![products];
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                backends.push(products_avx2);
            }
            for backend in backends {
                let mut out = vec![f32::NAN; n_rows * n_inputs];
                let to = Output {
                    ptr: out.as_mut_ptr(),
                    row_stride: 1,
                    input_stride: n_rows,
                };
                // SAFETY: `out` has a value per row and input.
                unsafe { backend(&rows, &inputs, cols, to) };
                for (i, input) in inputs.chunks_exact(cols).enumerate() {
                    for (r, row) in rows.chunks_exact(cols).enumerate() {
                        let want: f32 = row.iter().zip(input).map(|(a, b)| a * b).sum();
                        let got = out[i * n_rows + r];
                        assert!((got - want).abs() < 1e-4, "{r} {i}: {got} {want}");
                    }
                }
            }
        }
    }
}
