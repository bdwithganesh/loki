//! Products of quantized matrices with the vectors of many tokens on the CPU.
//!
//! Every row of a matrix is read and decoded once and multiplied with all tokens while
//! it is in the cache. Formats with blocks of 256 values are multiplied as integers
//! (see [`loki_gguf::quant_batch`]), the others as floating-point numbers.

use std::cell::RefCell;
use std::sync::Mutex;

use loki_gguf::quant::{
    dequantize_row, dequantize_row_simd, dot_row, dot_simd_supported, GgmlType, QuantError,
};
use loki_gguf::quant_batch::{dot_rows, min_vectors, BatchScratch, VectorBatch, BATCH_ROWS};

use crate::cpu_vector::{dots, flat, flat_mut, grow, versions, Line, Simd, WIDEST};
use crate::forward::{MatView, SendPtr, PARALLEL_MIN_BYTES};
use crate::par::parallel_for;
use crate::EngineError;

/// Columns that are decoded together: four rows of them take half of an L1 cache. A
/// multiple of the block size of every format.
const STEP: usize = 1024;

/// How a matrix is multiplied.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Way {
    /// Token by token, straight from the quantized row.
    Rows,
    Integers,
    Floats,
}

fn way(ty: GgmlType, cols: usize, tokens: usize) -> Way {
    let integers = min_vectors(ty).filter(|_| cols % 256 == 0);
    // Decoding a row pays off for a single token already if there are no instructions
    // that multiply it as it is.
    let fused = dot_simd_supported(ty);
    match integers {
        _ if fused && tokens < integers.unwrap_or(4) => Way::Rows,
        Some(_) => Way::Integers,
        None => Way::Floats,
    }
}

/// The vectors of the tokens, prepared for the matrices that they meet.
#[derive(Default)]
pub(crate) struct Inputs {
    tokens: usize,
    cols: usize,
    integers: bool,
    rounded: VectorBatch,
    /// `[token][column]`, padded to a multiple of [`WIDEST`] columns.
    floats: Vec<Line>,
    members: Vec<usize>,
}

impl Inputs {
    /// Make room for `tokens` vectors that are multiplied with `matrices`.
    pub(crate) fn prepare(&mut self, matrices: &[MatView], tokens: usize) {
        let cols = matrices.first().map_or(0, |m| m.cols);
        debug_assert!(matrices.iter().all(|m| m.cols == cols));
        (self.tokens, self.cols) = (tokens, cols);
        self.integers = matrices
            .iter()
            .any(|m| way(m.ty, cols, tokens) == Way::Integers);
        if self.integers {
            self.rounded.resize(tokens, cols);
        }
        grow(&mut self.floats, tokens * cols.next_multiple_of(WIDEST));
        self.members.clear();
        self.members.extend(0..tokens);
    }

    /// Set the vector of `token`.
    ///
    /// # Safety
    /// No other thread may access the same vector at the same time.
    pub(crate) unsafe fn set(&self, token: usize, x: &[f32]) {
        assert!(token < self.tokens && x.len() == self.cols);
        let stride = self.cols.next_multiple_of(WIDEST);
        let to = self.floats.as_ptr().cast_mut().cast::<f32>();
        // SAFETY: `prepare` made room, and only this thread uses the vector.
        unsafe {
            let to = std::slice::from_raw_parts_mut(to.add(token * stride), stride);
            to[..x.len()].copy_from_slice(x);
            to[x.len()..].fill(0.0);
            if self.integers {
                self.rounded.set(token, x);
            }
        }
    }

    fn vector(&self, token: usize) -> &[f32] {
        &flat(&self.floats)[token * self.cols.next_multiple_of(WIDEST)..][..self.cols]
    }
}

/// Buffers of a thread.
#[derive(Default)]
struct Local {
    integers: BatchScratch,
    rows: Vec<Line>,
    sums: Vec<[f32; BATCH_ROWS]>,
}

thread_local! {
    static LOCAL: RefCell<Local> = RefCell::default();
}

/// Multiply matrices with the same inputs: `[token][row]` of each goes to the output
/// next to it.
pub(crate) fn multiply(
    products: &mut [(MatView, &mut [f32])],
    inputs: &Inputs,
) -> Result<(), EngineError> {
    // Groups of rows of all matrices, one after the other.
    let mut tasks = Vec::with_capacity(products.len());
    let mut groups = 0;
    let mut bytes = 0;
    for (matrix, out) in products.iter_mut() {
        if matrix.cols != inputs.cols || out.len() != matrix.rows * inputs.tokens {
            return Err(EngineError::Inference(format!(
                "a matrix with {} rows and {} columns does not fit to {} vectors of {} and {} results",
                matrix.rows,
                matrix.cols,
                inputs.tokens,
                inputs.cols,
                out.len()
            )));
        }
        let way = way(matrix.ty, matrix.cols, inputs.tokens);
        tasks.push((groups, *matrix, way, SendPtr(out.as_mut_ptr())));
        groups += matrix.rows.div_ceil(BATCH_ROWS);
        bytes += matrix.rows * matrix.row_bytes;
    }
    let failed: Mutex<Option<QuantError>> = Mutex::new(None);
    let run = |group: usize| {
        let task = tasks.partition_point(|task| task.0 <= group) - 1;
        let (first, matrix, way, out) = &tasks[task];
        let result = LOCAL.with_borrow_mut(|local| {
            rows(
                matrix,
                *way,
                (group - first) * BATCH_ROWS,
                inputs,
                out,
                local,
            )
        });
        if let Err(error) = result {
            let mut failed = failed
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            failed.get_or_insert(error);
        }
    };
    if bytes * inputs.tokens < PARALLEL_MIN_BYTES {
        (0..groups).for_each(run);
    } else {
        parallel_for(groups, run);
    }
    match failed
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    {
        Some(error) => Err(error.into()),
        None => Ok(()),
    }
}

/// Multiply [`BATCH_ROWS`] rows from `first` on.
fn rows(
    matrix: &MatView,
    way: Way,
    first: usize,
    inputs: &Inputs,
    out: &SendPtr,
    local: &mut Local,
) -> Result<(), QuantError> {
    let (ty, bytes) = (matrix.ty, matrix.row_bytes);
    let row = |row: usize| &matrix.bytes[row * bytes..(row + 1) * bytes];
    let count = BATCH_ROWS.min(matrix.rows - first);
    // SAFETY of the calls: only this task writes the products of these rows, and the
    // output has room for all rows and tokens.
    let write = |token: usize, r: usize, value: f32| unsafe {
        out.write(token * matrix.rows + first + r, value)
    };
    if way == Way::Rows || (way == Way::Integers && count < BATCH_ROWS) {
        for r in 0..count {
            for token in 0..inputs.tokens {
                write(token, r, dot_row(ty, row(first + r), inputs.vector(token))?);
            }
        }
        return Ok(());
    }
    if way == Way::Integers {
        let rows = |first: usize| {
            std::array::from_fn(|r| match first + r < matrix.rows {
                true => row(first + r),
                false => &[],
            })
        };
        let (rows, next) = (rows(first), rows(first + BATCH_ROWS));
        let scratch = &mut local.integers;
        return dot_rows(
            ty,
            rows,
            next,
            &inputs.rounded,
            &inputs.members,
            scratch,
            |token, values| {
                for (r, value) in values.into_iter().enumerate() {
                    write(token, r, value);
                }
            },
        );
    }
    local.sums.clear();
    local.sums.resize(inputs.tokens, [0.0; BATCH_ROWS]);
    grow(&mut local.rows, BATCH_ROWS * STEP);
    let decoded = flat_mut(&mut local.rows);
    let stride = matrix.cols.next_multiple_of(WIDEST);
    let block_bytes = |cols: usize| cols / ty.block_size() * ty.type_size();
    for at in (0..matrix.cols).step_by(STEP) {
        let cols = STEP.min(matrix.cols - at);
        for r in 0..count {
            let part = &row(first + r)[block_bytes(at)..block_bytes(at + cols)];
            let decoded = &mut decoded[r * STEP..(r + 1) * STEP];
            decoded[cols..].fill(0.0);
            if !dequantize_row_simd(ty, part, &mut decoded[..cols]) {
                dequantize_row(ty, part, &mut decoded[..cols])?;
            }
        }
        let vectors = &flat(&inputs.floats)[at..];
        // SAFETY: `count` rows of `STEP` values and one array of sums per token.
        unsafe {
            add_products(
                vectors,
                stride,
                inputs.tokens,
                decoded,
                count,
                cols.next_multiple_of(WIDEST),
                &mut local.sums,
            );
        }
    }
    for (token, sums) in local.sums.iter().enumerate() {
        for (r, sum) in sums[..count].iter().enumerate() {
            write(token, r, *sum);
        }
    }
    Ok(())
}

#[inline(always)]
unsafe fn add_products_body<S: Simd>(
    vectors: &[f32],
    stride: usize,
    tokens: usize,
    rows: &[f32],
    count: usize,
    cols: usize,
    sums: &mut [[f32; BATCH_ROWS]],
) {
    let vectors = (vectors.as_ptr(), stride, tokens);
    let rows = (rows.as_ptr(), STEP, count);
    dots::<S>(vectors, rows, cols, (sums.as_mut_ptr().cast(), BATCH_ROWS));
}

versions! {
    unsafe fn add_products(
        vectors: &[f32],
        stride: usize,
        tokens: usize,
        rows: &[f32],
        count: usize,
        cols: usize,
        sums: &mut [[f32; BATCH_ROWS]],
    ) = add_products_body;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::mat_view_from_bytes;
    use loki_gguf::quant_convert::encode_f32;

    fn noise(n: usize, seed: usize) -> Vec<f32> {
        let value = |i: usize| (i * 7919 + seed * 104_729) % 1009;
        (0..n).map(|i| value(i) as f32 / 504.5 - 1.0).collect()
    }

    #[test]
    fn products_match_the_ones_of_single_tokens() {
        let types = [
            (GgmlType::F32, 72),
            (GgmlType::F16, 200),
            (GgmlType::BF16, 1040),
            (GgmlType::Q8_0, 2080),
            (GgmlType::Q4_0, 96),
            (GgmlType::Q4_K, 256),
            (GgmlType::Q6_K, 2560),
        ];
        for (ty, cols) in types {
            let matrix = |rows: usize| encode_f32(&noise(rows * cols, rows), ty).unwrap();
            let (first, second) = (matrix(9), matrix(130));
            let views = [&first, &second].map(|m| mat_view_from_bytes(ty, cols, m).unwrap());
            for tokens in [1, 3, 4, 7, 34] {
                let x = noise(tokens * cols, 5);
                let mut inputs = Inputs::default();
                inputs.prepare(&views, tokens);
                for (token, x) in x.chunks(cols).enumerate() {
                    // SAFETY: there is only this thread.
                    unsafe { inputs.set(token, x) };
                }
                let mut outs = views.map(|view| vec![0.0; view.rows * tokens]);
                let [a, b] = &mut outs;
                multiply(&mut [(views[0], a), (views[1], b)], &inputs).unwrap();
                for (view, out) in views.iter().zip(&outs) {
                    for (i, out) in out.iter().enumerate() {
                        let (token, row) = (i / view.rows, i % view.rows);
                        let row = &view.bytes[row * view.row_bytes..][..view.row_bytes];
                        let expected = dot_row(ty, row, &x[token * cols..][..cols]).unwrap();
                        let close = (out - expected).abs() < 2e-3 * (cols as f32).sqrt() / 16.0;
                        assert!(close, "{ty:?} x {tokens}: {out} {expected}");
                    }
                }
                let wrong = &mut [(views[0], &mut outs[1][..])];
                assert!(multiply(wrong, &inputs).is_err());
            }
        }
    }
}
