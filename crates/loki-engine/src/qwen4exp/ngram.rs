//! Hashed n-gram row addressing for the per-layer embedding table.
//!
//! The table is addressed by independent hash heads, one per (n-gram order,
//! slot). Each head owns a prime-sized range of rows inside the shared table;
//! the row for a token combines the current token with its predecessors up to
//! the largest order, restarting after an end-of-sequence marker.

use loki_gguf::{quant::dequantize_row, GgufFile};
use rayon::prelude::*;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum NgramError {
    #[error("invalid n-gram hash specification: {0}")]
    InvalidSpec(String),
    #[error("n-gram table lookup failed: {0}")]
    Lookup(String),
}

/// Parameters from which the hash constants are derived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramHashSpec {
    /// Token vocabulary size; bounds the multipliers.
    pub vocab_size: u64,
    /// Largest n-gram order; orders `2..=ngram_size` are hashed.
    pub ngram_size: usize,
    /// Number of hash heads per n-gram order.
    pub heads_per_ngram: usize,
    /// Zero-based position among the PLE layers.
    pub ple_layer_index: usize,
    /// Base from which each head's prime vocabulary size is taken.
    pub vocab_base: u64,
    /// Divisor the combined table row count is rounded up to.
    pub divisible_by: u64,
    /// Seed used to derive the per-order multipliers.
    pub seed: u64,
}

/// Derived hash constants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramConstants {
    /// Largest n-gram order.
    pub order: usize,
    /// Number of hash heads per order.
    pub heads_per_order: usize,
    /// One multiplier per context position, newest first.
    pub multipliers: Vec<u64>,
    /// Row count of each head, head-major over orders.
    pub head_vocab: Vec<u64>,
    /// First table row of each head.
    pub head_offset: Vec<u64>,
    /// Padded table row count.
    pub rows: u64,
}

impl NgramConstants {
    /// Number of hash heads (rows addressed per token).
    pub fn heads(&self) -> usize {
        self.head_vocab.len()
    }

    /// Number of predecessor tokens retained between steps.
    pub fn context_len(&self) -> usize {
        self.order.saturating_sub(1)
    }

    /// Derive the constants exactly as the reference derives them.
    pub fn derive(spec: &NgramHashSpec) -> Result<Self, NgramError> {
        if spec.vocab_size == 0
            || spec.ngram_size < 2
            || spec.heads_per_ngram == 0
            || spec.vocab_base < 2
            || spec.divisible_by == 0
        {
            return Err(NgramError::InvalidSpec("specification out of range".into()));
        }
        let order = spec.ngram_size;
        let heads = (order - 1) * spec.heads_per_ngram;

        // Keep every token * multiplier product below 2^63 so signed and
        // unsigned 64-bit arithmetic agree.
        let max_long = i64::MAX as u64;
        let half = (max_long / spec.vocab_size) / 2;
        if half == 0 {
            return Err(NgramError::InvalidSpec(
                "vocabulary leaves no multiplier range".into(),
            ));
        }
        let base_seed = spec
            .seed
            .wrapping_add(10007u64.wrapping_mul(spec.ple_layer_index as u64));
        let mut multipliers = Vec::with_capacity(order);
        for i in 0..order {
            let mixed = splitmix64(
                base_seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1)),
            );
            multipliers.push(2 * (mixed % half) + 1);
        }

        let skip = spec.ple_layer_index as u64 * heads as u64;
        let want = skip + heads as u64;
        let mut head_vocab = Vec::with_capacity(heads);
        let mut candidate = spec.vocab_base;
        let mut found = 0u64;
        while found < want {
            if is_prime(candidate) {
                if found >= skip {
                    head_vocab.push(candidate);
                }
                found += 1;
            }
            candidate = candidate
                .checked_add(1)
                .ok_or_else(|| NgramError::InvalidSpec("prime search overflow".into()))?;
        }
        let mut head_offset = Vec::with_capacity(heads);
        let mut offset = 0u64;
        for &vocab in &head_vocab {
            head_offset.push(offset);
            offset = offset
                .checked_add(vocab)
                .ok_or_else(|| NgramError::InvalidSpec("table row overflow".into()))?;
        }
        let rows = offset
            .checked_add(spec.divisible_by - 1)
            .ok_or_else(|| NgramError::InvalidSpec("table row overflow".into()))?
            / spec.divisible_by
            * spec.divisible_by;
        Ok(Self {
            order,
            heads_per_order: spec.heads_per_ngram,
            multipliers,
            head_vocab,
            head_offset,
            rows,
        })
    }

    /// Compute the row ids for one token and advance `previous` (newest first).
    ///
    /// `out` must hold one entry per head, in head-major order over n-gram
    /// orders. `previous` is initialized to `eos` and has length `order - 1`.
    pub fn row_ids(
        &self,
        previous: &mut [i32],
        token: u32,
        eos: i32,
        vocab_size: u32,
        out: &mut [u64],
    ) -> Result<(), NgramError> {
        let heads = self.heads();
        let order = self.order;
        if previous.len() + 1 != order || self.multipliers.len() != order {
            return Err(NgramError::InvalidSpec(
                "context does not match constants".into(),
            ));
        }
        if out.len() != heads {
            return Err(NgramError::InvalidSpec("row output length mismatch".into()));
        }
        if token >= vocab_size {
            return Err(NgramError::Lookup(format!(
                "token {token} outside vocabulary {vocab_size}"
            )));
        }
        if eos < 0 || eos as u32 >= vocab_size {
            return Err(NgramError::InvalidSpec("eos outside vocabulary".into()));
        }
        if order > 8 {
            return Err(NgramError::InvalidSpec(
                "n-gram order exceeds implementation limit".into(),
            ));
        }
        let mut window = [0u64; 8];
        window[0] = token as u64;
        let mut cut = false;
        for s in 1..order {
            let pred = previous[s - 1];
            window[s] = if cut { eos as u64 } else { pred as u64 };
            cut = cut || pred == eos;
        }
        let mut mixed = window[0].wrapping_mul(self.multipliers[0]);
        for ord in 2..=order {
            mixed ^= window[ord - 1].wrapping_mul(self.multipliers[ord - 1]);
            for slot in 0..self.heads_per_order {
                let head = (ord - 2) * self.heads_per_order + slot;
                out[head] = mixed % self.head_vocab[head] + self.head_offset[head];
            }
        }
        for s in (1..previous.len()).rev() {
            previous[s] = previous[s - 1];
        }
        previous[0] = token as i32;
        Ok(())
    }

    /// Initialize a predecessor context for a fresh sequence.
    pub fn sequence_start(&self, eos: i32) -> Vec<i32> {
        vec![eos; self.context_len()]
    }
}

/// Look up and dequantize one table row per head into `out`.
///
/// The table tensor is `[row_width, rows]` (row-major rows of `row_width`
/// values). `out.len()` must equal `row_ids.len() * row_width`.
pub fn lookup_rows(
    gguf: &GgufFile,
    tensor: &str,
    row_ids: &[u64],
    out: &mut [f32],
) -> Result<(), NgramError> {
    let info = gguf
        .tensor(tensor)
        .ok_or_else(|| NgramError::Lookup(format!("missing tensor '{tensor}'")))?;
    if info.dims.len() != 2 {
        return Err(NgramError::Lookup(format!(
            "tensor '{tensor}' is not a matrix"
        )));
    }
    let row_width = usize::try_from(info.dims[0])
        .map_err(|_| NgramError::Lookup("row width overflow".into()))?;
    let table_rows = info.rows();
    let ty = info.ty;
    let bs = ty.block_size();
    let ts = ty.type_size();
    if row_width % bs != 0 {
        return Err(NgramError::Lookup(format!(
            "row width {row_width} is not a multiple of block size {bs}"
        )));
    }
    let row_bytes = row_width / bs * ts;
    let expected_out = row_ids
        .len()
        .checked_mul(row_width)
        .ok_or_else(|| NgramError::Lookup("output length overflow".into()))?;
    if out.len() != expected_out {
        return Err(NgramError::Lookup("output length mismatch".into()));
    }
    let bytes = gguf
        .tensor_bytes_of(info)
        .map_err(|e| NgramError::Lookup(e.to_string()))?;
    let expected_bytes = table_rows
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| NgramError::Lookup("table byte size overflow".into()))?;
    if bytes.len() as u64 != expected_bytes {
        return Err(NgramError::Lookup(format!(
            "tensor '{tensor}' has {} bytes, expected {expected_bytes}",
            bytes.len()
        )));
    }
    let gather = |(&row, dst): (&u64, &mut [f32])| {
        if row >= table_rows {
            return Err(NgramError::Lookup(format!(
                "row {row} exceeds table rows {table_rows}"
            )));
        }
        let start = usize::try_from(row)
            .ok()
            .and_then(|r| r.checked_mul(row_bytes))
            .ok_or_else(|| NgramError::Lookup("row offset overflow".into()))?;
        let src = &bytes[start..start + row_bytes];
        dequantize_row(ty, src, dst).map_err(|e| NgramError::Lookup(e.to_string()))
    };
    if row_ids.len() < 2 || row_width == 0 {
        return row_ids
            .iter()
            .zip(out.chunks_exact_mut(row_width.max(1)))
            .try_for_each(gather);
    }
    // Rows are scattered over a table far larger than the page cache, so most
    // of the time is spent waiting for page reads. Overlap them.
    row_ids
        .par_iter()
        .zip(out.par_chunks_exact_mut(row_width))
        .try_for_each(gather)
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
    let mut a = a % m;
    let mut b = b % m;
    let mut result = 0u64;
    while b != 0 {
        if b & 1 != 0 {
            result = if result >= m - a {
                result - (m - a)
            } else {
                result + a
            };
        }
        a = if a >= m - a { a - (m - a) } else { a + a };
        b >>= 1;
    }
    result
}

fn pow_mod(mut base: u64, mut exponent: u64, m: u64) -> u64 {
    let mut result = 1u64;
    base %= m;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = mul_mod(result, base, m);
        }
        base = mul_mod(base, base, m);
        exponent >>= 1;
    }
    result
}

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n % p == 0 {
            return n == p;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d & 1 == 0 {
        d >>= 1;
        s += 1;
    }
    for a in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_constants() -> NgramConstants {
        NgramConstants::derive(&NgramHashSpec {
            vocab_size: 248_320,
            ngram_size: 3,
            heads_per_ngram: 8,
            ple_layer_index: 0,
            vocab_base: 10_000_000,
            divisible_by: 512,
            seed: 1234,
        })
        .unwrap()
    }

    #[test]
    fn derived_constants_match_model_metadata() {
        let c = model_constants();
        assert_eq!(c.order, 3);
        assert_eq!(c.heads_per_order, 8);
        assert_eq!(c.heads(), 16);
        assert_eq!(
            c.multipliers,
            vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        assert_eq!(
            c.head_vocab,
            vec![
                10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
                10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
                10_000_303, 10_000_339
            ]
        );
        assert_eq!(c.head_offset[0], 0);
        assert_eq!(c.head_offset[15], 150_002_747);
        assert_eq!(c.rows, 160_003_584);
        assert_eq!(c.rows % 512, 0);
    }

    #[test]
    fn row_ids_match_independent_hash_vectors() {
        let c = model_constants();
        let eos = 248_044i32;
        let vocab = 248_320u32;
        let mut prev = c.sequence_start(eos);
        assert_eq!(prev, vec![eos, eos]);
        let mut out = [0u64; 16];

        // First token: both predecessors are EOS, so every n-gram is padded.
        c.row_ids(&mut prev, 42, eos, vocab, &mut out).unwrap();
        let m0 = c.multipliers[0];
        let m1 = c.multipliers[1];
        let m2 = c.multipliers[2];
        let mix2 = (42u64.wrapping_mul(m0)) ^ ((eos as u64).wrapping_mul(m1));
        let mix3 = mix2 ^ ((eos as u64).wrapping_mul(m2));
        for h in 0..8 {
            assert_eq!(out[h], mix2 % c.head_vocab[h] + c.head_offset[h]);
            assert_eq!(
                out[h + 8],
                mix3 % c.head_vocab[h + 8] + c.head_offset[h + 8]
            );
        }
        assert_eq!(prev, vec![42, eos]);

        // Second token combines with one real predecessor and EOS before it.
        c.row_ids(&mut prev, 7, eos, vocab, &mut out).unwrap();
        let mix2 = 7u64.wrapping_mul(m0) ^ 42u64.wrapping_mul(m1);
        let mix3 = mix2 ^ (eos as u64).wrapping_mul(m2);
        for h in 0..8 {
            assert_eq!(out[h], mix2 % c.head_vocab[h] + c.head_offset[h]);
            assert_eq!(
                out[h + 8],
                mix3 % c.head_vocab[h + 8] + c.head_offset[h + 8]
            );
        }
        assert_eq!(prev, vec![7, 42]);

        // Third token sees the full three-token window.
        c.row_ids(&mut prev, 99, eos, vocab, &mut out).unwrap();
        let mix2 = 99u64.wrapping_mul(m0) ^ 7u64.wrapping_mul(m1);
        let mix3 = mix2 ^ 42u64.wrapping_mul(m2);
        for h in 0..8 {
            assert_eq!(out[h], mix2 % c.head_vocab[h] + c.head_offset[h]);
            assert_eq!(
                out[h + 8],
                mix3 % c.head_vocab[h + 8] + c.head_offset[h + 8]
            );
        }

        // An EOS predecessor cuts every older predecessor to EOS as well.
        let mut prev = c.sequence_start(eos);
        c.row_ids(&mut prev, eos as u32, eos, vocab, &mut out)
            .unwrap();
        c.row_ids(&mut prev, 5, eos, vocab, &mut out).unwrap();
        let mix2 = 5u64.wrapping_mul(m0) ^ (eos as u64).wrapping_mul(m1);
        let mix3 = mix2 ^ (eos as u64).wrapping_mul(m2);
        for h in 0..8 {
            assert_eq!(out[h], mix2 % c.head_vocab[h] + c.head_offset[h]);
            assert_eq!(
                out[h + 8],
                mix3 % c.head_vocab[h + 8] + c.head_offset[h + 8]
            );
        }
        // A predecessor before an EOS is still read normally; only positions
        // strictly older than an EOS are cut.
        c.row_ids(&mut prev, 5, eos, vocab, &mut out).unwrap();
        let mix2 = 5u64.wrapping_mul(m0) ^ 5u64.wrapping_mul(m1);
        let mix3 = mix2 ^ (eos as u64).wrapping_mul(m2);
        assert_eq!(out[8], mix3 % c.head_vocab[8] + c.head_offset[8]);
        assert_eq!(out[0], mix2 % c.head_vocab[0] + c.head_offset[0]);
    }

    #[test]
    fn lookup_rows_decodes_q8_0_table_rows_exactly() {
        use loki_gguf::quant_convert::encode_f32;
        use loki_gguf::{GgmlType, GgufBuilder, Value};

        let rows = 4usize;
        let width = 128usize;
        let mut raw_rows: Vec<Vec<u8>> = Vec::new();
        let mut decoded_rows: Vec<Vec<f32>> = Vec::new();
        for r in 0..rows {
            let vals: Vec<f32> = (0..width)
                .map(|i| ((r * 131 + i * 7) % 97) as f32 * 0.03125 - 1.5)
                .collect();
            let encoded = encode_f32(&vals, GgmlType::Q8_0).unwrap();
            // 128 values = 4 Q8_0 blocks x 34 bytes = 136 bytes per row.
            assert_eq!(encoded.len(), width / 32 * 34);
            let mut decoded = vec![0f32; width];
            dequantize_row(GgmlType::Q8_0, &encoded, &mut decoded).unwrap();
            raw_rows.push(encoded);
            decoded_rows.push(decoded);
        }
        let mut data = Vec::new();
        for row in &raw_rows {
            data.extend_from_slice(row);
        }
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("test".into()));
        b.add_tensor(
            "per_layer_token_embd.weight",
            &[width as u64, rows as u64],
            GgmlType::Q8_0,
            data,
        );
        let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();

        let ids = [2u64, 0, 3];
        let mut out = vec![0f32; ids.len() * width];
        lookup_rows(&gguf, "per_layer_token_embd.weight", &ids, &mut out).unwrap();
        for (slot, &row) in ids.iter().enumerate() {
            let got = &out[slot * width..(slot + 1) * width];
            assert_eq!(got, decoded_rows[row as usize].as_slice());
            // The lookup must also match the raw Q8_0 row bytes directly.
            let raw = &raw_rows[row as usize];
            let mut direct = vec![0f32; width];
            dequantize_row(GgmlType::Q8_0, raw, &mut direct).unwrap();
            assert_eq!(got, direct.as_slice());
        }
        // Row out of range and wrong output length are rejected.
        let mut one = vec![0f32; width];
        assert!(lookup_rows(
            &gguf,
            "per_layer_token_embd.weight",
            &[rows as u64],
            &mut one
        )
        .is_err());
        assert!(lookup_rows(&gguf, "per_layer_token_embd.weight", &[0, 1], &mut one).is_err());
    }

    #[test]
    fn row_ids_wrap_like_u64_and_reject_bad_inputs() {
        let c = model_constants();
        let eos = 248_044i32;
        let vocab = 248_320u32;
        let mut prev = c.sequence_start(eos);
        let mut out = [0u64; 16];
        assert!(c.row_ids(&mut prev, vocab, eos, vocab, &mut out).is_err());
        assert!(c.row_ids(&mut prev, 0, eos, vocab, &mut out[..8]).is_err());
        // Large token ids still multiply and xor modulo 2^64.
        let t = vocab - 1;
        let t2 = vocab - 2;
        c.row_ids(&mut prev, t, eos, vocab, &mut out).unwrap();
        c.row_ids(&mut prev, t2, eos, vocab, &mut out).unwrap();
        let mix3 = ((t2 as u64).wrapping_mul(c.multipliers[0])
            ^ (t as u64).wrapping_mul(c.multipliers[1]))
            ^ ((eos as u64).wrapping_mul(c.multipliers[2]));
        assert_eq!(out[15], mix3 % c.head_vocab[15] + c.head_offset[15]);
    }
}
