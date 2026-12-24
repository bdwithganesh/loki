// Weights of quantized rows, four at a time, for the kernels that multiply a matrix
// with vectors. Uses `B0`, the words of the weights, and for the IQ types `TABLES`.
// `gpu_gemm.rs` repeats the part after the marker for kernels with several matrices.
//
// `rows_KIND` tells where rows of a matrix at word `at` begin: counted in words, or
// in half words for types whose rows may end within a word. `head_KIND` reads what
// the 32 weights of segment `s` of the row at `rb` share, `four_KIND` decodes weights
// `4 k .. 4 k + 4` of them. Quantized bits go straight into the mantissa of a float
// in [1, 2).

struct Head {
    at: vec2<u32>,
    shift: vec2<u32>,
    // The data starts in the middle of a word.
    odd: bool,
    q: vec2<u32>,
    bits: u32,
    // Of the first and the second 16 weights.
    scale: vec2<f32>,
    add: vec2<f32>,
};

const ONE: vec4<u32> = vec4<u32>(0x3f800000u);

fn pick(v: vec2<f32>, k: u32) -> f32 {
    return select(v.y, v.x, k < 4u);
}

// Four signed bytes, divided by 256.
fn signed_bytes(v: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(
        (vec4<u32>(v << 15u, v << 7u, v >> 1u, v >> 9u) & vec4<u32>(0x7f8000u))
            ^ vec4<u32>(0x3fc00000u)) - vec4<f32>(1.5);
}

// Four magnitudes divided by 256, negated by the low four bits of `signs`.
fn with_signs(w: u32, signs: u32) -> vec4<f32> {
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(w << 15u, w << 7u, w >> 1u, w >> 9u) & vec4<u32>(0x7f8000u)) | ONE)
        - vec4<f32>(1.0);
    let s = vec4<u32>(signs << 31u, signs << 30u, signs << 29u, signs << 28u)
        & vec4<u32>(0x80000000u);
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(f) ^ s);
}

// Seven sign bits and their parity, for the half `k & 1` of eight weights.
fn sign_bits(mask: u32, k: u32) -> u32 {
    let signs = (mask & 127u) | ((countOneBits(mask & 127u) & 1u) << 7u);
    return signs >> ((k & 1u) * 4u);
}

// Entries of the table of the IQ4 types for the low nibbles of the bytes of `v`,
// divided by 256.
fn iq4_values(v: u32) -> vec4<f32> {
    let n = vec4<u32>(v, v >> 8u, v >> 16u, v >> 24u);
    let b2 = (n & vec4<u32>(4u)) != vec4<u32>(0u);
    let b3 = (n & vec4<u32>(8u)) != vec4<u32>(0u);
    // -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113, plus 128
    let words = select(
        select(vec4<u32>(0x3f2d1801u), vec4<u32>(0x766a5d4fu), b2),
        select(vec4<u32>(0xa6998d81u), vec4<u32>(0xf1d9c5b5u), b2),
        b3);
    let entry = words >> ((n & vec4<u32>(3u)) * 8u);
    return bitcast<vec4<f32>>(
        ((entry & vec4<u32>(255u)) << vec4<u32>(15u)) | ONE) - vec4<f32>(1.5);
}

// First words of the grids in `TABLES`. Entries of eight weights take two words.
const GRID_IQ3_XXS: u32 = 0u;
const GRID_IQ2_XXS: u32 = 256u;
const GRID_IQ2_XS: u32 = 768u;
const GRID_IQ1: u32 = 1792u;
const GRID_IQ3_S: u32 = 5888u;
const GRID_IQ2_S: u32 = 6400u;

fn rows_f32(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * (cols);
}
fn rows_f16(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * (cols / 2u);
}
fn rows_q8_gpu(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * ((cols >> 5u) * 9u);
}
fn rows_q8_0(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * ((cols >> 5u) * 34u / 4u);
}
fn rows_q2k(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * ((cols >> 8u) * 21u);
}
fn rows_q3k(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 8u) * 55u);
}
fn rows_q4k(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * ((cols >> 8u) * 36u);
}
fn rows_q5k(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * ((cols >> 8u) * 44u);
}
fn rows_q6k(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 8u) * 105u);
}
fn rows_iq4_xs(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * ((cols >> 8u) * 34u);
}
fn rows_iq3_xxs(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 8u) * 49u);
}
fn rows_iq2_xxs(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 8u) * 33u);
}
fn rows_iq2_xs(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 8u) * 37u);
}
fn rows_iq1_m(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * ((cols >> 8u) * 14u);
}
fn rows_q4_0(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 5u) * 9u);
}
fn rows_q4_1(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * ((cols >> 5u) * 5u);
}
fn rows_q5_0(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 5u) * 11u);
}
fn rows_q5_1(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(at) + row * ((cols >> 5u) * 6u);
}
fn rows_iq4_nl(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 5u) * 9u);
}
fn rows_iq3_s(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 8u) * 55u);
}
fn rows_iq2_s(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 8u) * 41u);
}

// ==== weights in B0 ====

// The word that starts at `at`, or two bytes later.
fn word(at: u32, odd: bool) -> u32 {
    if (odd) {
        return (B0[at] >> 16u) | (B0[at + 1u] << 16u);
    }
    return B0[at];
}

// Half a word at an even byte offset.
fn half(off: u32) -> u32 {
    return (B0[off >> 2u] >> ((off & 2u) * 8u)) & 0xffffu;
}

fn half_float(off: u32) -> f32 {
    return unpack2x16float(half(off)).x;
}

fn head_f32(rb: u32, s: u32) -> Head {
    var h: Head;
    h.at.x = rb + s * 32u;
    return h;
}
fn four_f32(h: Head, k: u32) -> vec4<f32> {
    let at = h.at.x + k * 4u;
    return bitcast<vec4<f32>>(vec4<u32>(B0[at], B0[at + 1u], B0[at + 2u], B0[at + 3u]));
}

fn head_f16(rb: u32, s: u32) -> Head {
    var h: Head;
    h.at.x = rb + s * 16u;
    return h;
}
fn four_f16(h: Head, k: u32) -> vec4<f32> {
    let at = h.at.x + k * 2u;
    return vec4<f32>(unpack2x16float(B0[at]), unpack2x16float(B0[at + 1u]));
}

// The Q8_0 of the standard models: blocks of 32 x i8 and the largest value as f32.
fn head_q8_gpu(rb: u32, s: u32) -> Head {
    var h: Head;
    h.at.x = rb + s * 9u;
    h.scale.x = bitcast<f32>(B0[h.at.x + 8u]) * (256.0 / 127.0);
    return h;
}
fn four_q8_gpu(h: Head, k: u32) -> vec4<f32> {
    return h.scale.x * signed_bytes(B0[h.at.x + k]);
}

// Q8_0: 34-byte blocks (f16 scale, 32 x i8).
fn head_q8_0(rb: u32, s: u32) -> Head {
    var h: Head;
    let odd = (s & 1u) == 1u;
    let o = rb + (s * 17u) / 2u;
    let scales = unpack2x16float(B0[o]);
    h.at.x = o + (s & 1u);
    h.odd = !odd;
    h.scale.x = 256.0 * select(scales.x, scales.y, odd);
    return h;
}
fn four_q8_0(h: Head, k: u32) -> vec4<f32> {
    return h.scale.x * signed_bytes(word(h.at.x + k, h.odd));
}

// The older types have blocks of 32 values with half-precision scales, the ones with
// `_1` also a minimum. The low nibbles belong to the first 16 values.
fn head_q4_0(rb: u32, s: u32) -> Head {
    var h: Head;
    let bo = rb * 2u + s * 18u;
    h.at.x = (bo + 2u) >> 2u;
    h.odd = (bo & 2u) == 0u;
    h.scale.x = 16.0 * half_float(bo);
    return h;
}
fn four_q4_0(h: Head, k: u32) -> vec4<f32> {
    let v = word(h.at.x + (k & 3u), h.odd) >> (k & 4u);
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 19u, v << 11u, v << 3u, v >> 5u) & vec4<u32>(0x780000u)) | ONE)
        - vec4<f32>(1.5);
    return h.scale.x * f;
}

fn head_q4_1(rb: u32, s: u32) -> Head {
    var h: Head;
    let bb = rb + s * 5u;
    let d = unpack2x16float(B0[bb]);
    h.at.x = bb + 1u;
    h.scale.x = 16.0 * d.x;
    h.add.x = d.y;
    return h;
}
fn four_q4_1(h: Head, k: u32) -> vec4<f32> {
    let v = B0[h.at.x + (k & 3u)] >> (k & 4u);
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 19u, v << 11u, v << 3u, v >> 5u) & vec4<u32>(0x780000u)) | ONE)
        - vec4<f32>(1.0);
    return h.scale.x * f + vec4<f32>(h.add.x);
}

// Q5_0, Q5_1: a word with the fifth bits before the nibbles.
fn head_q5_0(rb: u32, s: u32) -> Head {
    var h: Head;
    let bo = rb * 2u + s * 22u;
    let at = (bo + 2u) >> 2u;
    h.odd = (bo & 2u) == 0u;
    h.at.x = at + 1u;
    h.bits = word(at, h.odd);
    h.scale.x = 32.0 * half_float(bo);
    return h;
}
fn four_q5_0(h: Head, k: u32) -> vec4<f32> {
    let v = word(h.at.x + (k & 3u), h.odd) >> (k & 4u);
    let b = h.bits >> (k * 4u);
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 18u, v << 10u, v << 2u, v >> 6u) & vec4<u32>(0x3c0000u))
            | (vec4<u32>(b << 22u, b << 21u, b << 20u, b << 19u) & vec4<u32>(0x400000u))
            | ONE) - vec4<f32>(1.5);
    return h.scale.x * f;
}

fn head_q5_1(rb: u32, s: u32) -> Head {
    var h: Head;
    let bb = rb + s * 6u;
    let d = unpack2x16float(B0[bb]);
    h.at.x = bb + 2u;
    h.bits = B0[bb + 1u];
    h.scale.x = 32.0 * d.x;
    h.add.x = d.y;
    return h;
}
fn four_q5_1(h: Head, k: u32) -> vec4<f32> {
    let v = B0[h.at.x + (k & 3u)] >> (k & 4u);
    let b = h.bits >> (k * 4u);
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 18u, v << 10u, v << 2u, v >> 6u) & vec4<u32>(0x3c0000u))
            | (vec4<u32>(b << 22u, b << 21u, b << 20u, b << 19u) & vec4<u32>(0x400000u))
            | ONE) - vec4<f32>(1.0);
    return h.scale.x * f + vec4<f32>(h.add.x);
}

// IQ4_NL: like Q4_0 with the table of the IQ4 types.
fn head_iq4_nl(rb: u32, s: u32) -> Head {
    var h = head_q4_0(rb, s);
    h.scale.x = 16.0 * h.scale.x;
    return h;
}
fn four_iq4_nl(h: Head, k: u32) -> vec4<f32> {
    return h.scale.x * iq4_values(word(h.at.x + (k & 3u), h.odd) >> (k & 4u));
}

// Q2_K: 84-byte super-blocks: 16 scales and minimums of 4 bits, values, d, dmin.
fn head_q2k(rb: u32, s: u32) -> Head {
    var h: Head;
    let bb = rb + (s >> 3u) * 21u;
    let j = s & 7u;
    let sc = B0[bb + (j >> 1u)] >> ((j & 1u) * 16u);
    let d = unpack2x16float(B0[bb + 20u]);
    h.at.x = bb + 4u + (j >> 2u) * 8u;
    h.shift.x = (j & 3u) * 2u;
    h.scale = 4.0 * d.x * vec2<f32>(vec2<u32>(sc & 15u, (sc >> 8u) & 15u));
    h.add = -d.y * vec2<f32>(vec2<u32>((sc >> 4u) & 15u, (sc >> 12u) & 15u));
    return h;
}
fn four_q2k(h: Head, k: u32) -> vec4<f32> {
    let v = B0[h.at.x + k] >> h.shift.x;
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 21u, v << 13u, v << 5u, v >> 3u) & vec4<u32>(0x600000u)) | ONE)
        - vec4<f32>(1.0);
    return pick(h.scale, k) * f + vec4<f32>(pick(h.add, k));
}

// Q3_K: 110-byte super-blocks with the third bit of each value apart.
fn head_q3k(rb: u32, s: u32) -> Head {
    var h: Head;
    let bo = rb * 2u + (s >> 3u) * 110u;
    let bw = bo >> 2u;
    let odd = (bo & 2u) != 0u;
    let j = s & 7u;
    let pair = j >> 1u;
    let nibbles = word(bw + 24u + (pair & 1u), odd) >> ((pair >> 1u) * 4u);
    let high = word(bw + 26u, odd) >> (pair * 2u);
    let sc = ((nibbles & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4u)) >> ((j & 1u) * 16u);
    let last = B0[bw + 27u];
    let d = unpack2x16float(select(last, last >> 16u, odd)).x;
    h.at = vec2<u32>(bw, bw + 8u + (j >> 2u) * 8u);
    h.shift = vec2<u32>(j, (j & 3u) * 2u);
    h.odd = odd;
    h.scale = 8.0 * d
        * vec2<f32>(vec2<i32>(vec2<u32>(sc & 63u, (sc >> 8u) & 63u)) - vec2<i32>(32));
    return h;
}
fn four_q3k(h: Head, k: u32) -> vec4<f32> {
    let b = word(h.at.x + k, h.odd) >> h.shift.x;
    let v = word(h.at.y + k, h.odd) >> h.shift.y;
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 20u, v << 12u, v << 4u, v >> 4u) & vec4<u32>(0x300000u))
            | (vec4<u32>(b << 22u, b << 14u, b << 6u, b >> 2u) & vec4<u32>(0x400000u))
            | ONE) - vec4<f32>(1.5);
    return pick(h.scale, k) * f;
}

// 6-bit scale and minimum of sub-block `j` of a Q4_K/Q5_K super-block.
fn scale_min(bb: u32, j: u32) -> vec2<f32> {
    let sh = (j & 3u) * 8u;
    let a = B0[bb + 1u] >> sh;
    let b = B0[bb + 2u] >> sh;
    let c = B0[bb + 3u] >> sh;
    let lo = vec2<u32>(a & 63u, b & 63u);
    let hi = vec2<u32>(
        (c & 15u) | (((a >> 6u) & 3u) << 4u),
        ((c >> 4u) & 15u) | (((b >> 6u) & 3u) << 4u));
    return unpack2x16float(B0[bb]) * vec2<f32>(select(lo, hi, j >= 4u));
}

// Q4_K: 144-byte super-blocks of eight 32-value sub-blocks.
fn head_q4k(rb: u32, s: u32) -> Head {
    var h: Head;
    let bb = rb + (s >> 3u) * 36u;
    let j = s & 7u;
    let sm = scale_min(bb, j);
    h.at.x = bb + 4u + (j >> 1u) * 8u;
    h.shift.x = (j & 1u) * 4u;
    h.scale.x = 16.0 * sm.x;
    h.add.x = -sm.y;
    return h;
}
fn four_q4k(h: Head, k: u32) -> vec4<f32> {
    let v = B0[h.at.x + k] >> h.shift.x;
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 19u, v << 11u, v << 3u, v >> 5u) & vec4<u32>(0x780000u)) | ONE)
        - vec4<f32>(1.0);
    return h.scale.x * f + vec4<f32>(h.add.x);
}

// Q5_K: 176-byte super-blocks, the fifth bit of each value stored separately.
fn head_q5k(rb: u32, s: u32) -> Head {
    var h: Head;
    let bb = rb + (s >> 3u) * 44u;
    let j = s & 7u;
    let sm = scale_min(bb, j);
    h.at = vec2<u32>(bb + 4u, bb + 12u + (j >> 1u) * 8u);
    h.shift = vec2<u32>(j, (j & 1u) * 4u);
    h.scale.x = 32.0 * sm.x;
    h.add.x = -sm.y;
    return h;
}
fn four_q5k(h: Head, k: u32) -> vec4<f32> {
    let b = B0[h.at.x + k] >> h.shift.x;
    let v = B0[h.at.y + k] >> h.shift.y;
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 18u, v << 10u, v << 2u, v >> 6u) & vec4<u32>(0x3c0000u))
            | (vec4<u32>(b << 22u, b << 14u, b << 6u, b >> 2u) & vec4<u32>(0x400000u))
            | ONE) - vec4<f32>(1.0);
    return h.scale.x * f + vec4<f32>(h.add.x);
}

// Q6_K: 210-byte super-blocks.
fn head_q6k(rb: u32, s: u32) -> Head {
    var h: Head;
    let bo = rb * 2u + (s >> 3u) * 210u;
    let upper = (s >> 2u) & 1u;
    let quarter = s & 3u;
    let sc = half(bo + 192u + upper * 8u + quarter * 2u);
    h.at = vec2<u32>(
        (bo + upper * 64u + (quarter & 1u) * 32u) >> 2u,
        (bo + 128u + upper * 32u) >> 2u);
    h.shift = vec2<u32>((quarter >> 1u) * 4u, quarter * 2u);
    h.odd = (bo & 2u) != 0u;
    h.scale = 64.0 * half_float(bo + 208u) * vec2<f32>(
        f32(bitcast<i32>(sc << 24u) >> 24u), f32(bitcast<i32>(sc << 16u) >> 24u));
    return h;
}
fn four_q6k(h: Head, k: u32) -> vec4<f32> {
    let v = word(h.at.x + k, h.odd) >> h.shift.x;
    let b = word(h.at.y + k, h.odd) >> h.shift.y;
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 17u, v << 9u, v << 1u, v >> 7u) & vec4<u32>(0x1e0000u))
            | (vec4<u32>(b << 21u, b << 13u, b << 5u, b >> 3u) & vec4<u32>(0x600000u))
            | ONE) - vec4<f32>(1.5);
    return pick(h.scale, k) * f;
}

// IQ4_XS: 136-byte super-blocks of eight sub-blocks with 6-bit scales (low
// nibbles, then high bits) and nibbles that index a fixed table.
fn head_iq4_xs(rb: u32, s: u32) -> Head {
    var h: Head;
    let bb = rb + (s >> 3u) * 34u;
    let j = s & 7u;
    let first = B0[bb];
    let scale = ((B0[bb + 1u] >> (j * 4u)) & 15u) | (((first >> (16u + j * 2u)) & 3u) << 4u);
    h.at.x = bb + 2u + j * 4u;
    h.scale.x = 256.0 * unpack2x16float(first).x * f32(i32(scale) - 32);
    return h;
}
fn four_iq4_xs(h: Head, k: u32) -> vec4<f32> {
    return h.scale.x * iq4_values(B0[h.at.x + (k & 3u)] >> (k & 4u));
}

// IQ3_XXS: 98-byte super-blocks. A byte selects four magnitudes; a word per
// segment holds a 4-bit scale and four 7-bit sign masks.
fn head_iq3_xxs(rb: u32, s: u32) -> Head {
    var h: Head;
    let bo = rb * 2u + (s >> 3u) * 98u;
    let j = s & 7u;
    let odd = (bo & 2u) == 0u;
    let at = (bo + 2u + j * 8u) >> 2u;
    h.q = vec2<u32>(word(at, odd), word(at + 1u, odd));
    h.bits = word((bo + 66u + j * 4u) >> 2u, odd);
    h.scale.x = 128.0 * half_float(bo) * (0.5 + f32(h.bits >> 28u));
    return h;
}
fn four_iq3_xxs(h: Head, k: u32) -> vec4<f32> {
    let entry = (select(h.q.y, h.q.x, k < 4u) >> ((k & 3u) * 8u)) & 255u;
    let signs = sign_bits(h.bits >> (7u * (k >> 1u)), k);
    return h.scale.x * with_signs(TABLES[GRID_IQ3_XXS + entry], signs);
}

// IQ2_XXS: 66-byte super-blocks. A byte selects eight magnitudes.
fn head_iq2_xxs(rb: u32, s: u32) -> Head {
    var h: Head;
    let bo = rb * 2u + (s >> 3u) * 66u;
    let odd = (bo & 2u) == 0u;
    let at = (bo + 2u + (s & 7u) * 8u) >> 2u;
    h.q.x = word(at, odd);
    h.bits = word(at + 1u, odd);
    h.scale.x = 64.0 * half_float(bo) * (0.5 + f32(h.bits >> 28u));
    return h;
}
fn four_iq2_xxs(h: Head, k: u32) -> vec4<f32> {
    let l = k >> 1u;
    let entry = (h.q.x >> (l * 8u)) & 255u;
    let signs = sign_bits(h.bits >> (7u * l), k);
    return h.scale.x * with_signs(TABLES[GRID_IQ2_XXS + entry * 2u + (k & 1u)], signs);
}

// IQ2_XS: 74-byte super-blocks. Nine bits select eight magnitudes, seven more
// are signs; 4-bit scales for 16 weights.
fn head_iq2_xs(rb: u32, s: u32) -> Head {
    var h: Head;
    let bo = rb * 2u + (s >> 3u) * 74u;
    let j = s & 7u;
    let odd = (bo & 2u) == 0u;
    let at = (bo + 2u + j * 8u) >> 2u;
    let sc = half(bo + 66u + (j & 6u)) >> ((j & 1u) * 8u);
    h.q = vec2<u32>(word(at, odd), word(at + 1u, odd));
    h.scale = 64.0 * half_float(bo)
        * (vec2<f32>(0.5) + vec2<f32>(vec2<u32>(sc & 15u, (sc >> 4u) & 15u)));
    return h;
}
fn four_iq2_xs(h: Head, k: u32) -> vec4<f32> {
    let w = select(h.q.y, h.q.x, k < 4u) >> (((k >> 1u) & 1u) * 16u);
    let magnitudes = TABLES[GRID_IQ2_XS + (w & 511u) * 2u + (k & 1u)];
    return pick(h.scale, k) * with_signs(magnitudes, sign_bits(w >> 9u, k));
}

// IQ3_S: 110-byte super-blocks. Nine bits select four magnitudes, the ninth ones are
// apart; a sign bit per weight and 4-bit scales for 32 weights.
fn head_iq3_s(rb: u32, s: u32) -> Head {
    var h: Head;
    let bo = rb * 2u + (s >> 3u) * 110u;
    let j = s & 7u;
    let odd = (bo & 2u) == 0u;
    let at = (bo + 2u + j * 8u) >> 2u;
    h.q = vec2<u32>(word(at, odd), word(at + 1u, odd));
    h.shift.x = half(bo + 66u + (j & 6u)) >> ((j & 1u) * 8u);
    h.bits = word((bo + 74u + j * 4u) >> 2u, odd);
    let sc = (half(bo + 106u + (j >> 2u) * 2u) >> ((j & 3u) * 4u)) & 15u;
    h.scale.x = 256.0 * half_float(bo) * f32(2u * sc + 1u);
    return h;
}
fn four_iq3_s(h: Head, k: u32) -> vec4<f32> {
    let entry = ((select(h.q.y, h.q.x, k < 4u) >> ((k & 3u) * 8u)) & 255u)
        | (((h.shift.x >> k) & 1u) << 8u);
    return h.scale.x * with_signs(TABLES[GRID_IQ3_S + entry], h.bits >> (k * 4u));
}

// IQ2_S: 82-byte super-blocks. Ten bits select eight magnitudes; a sign bit per
// weight and 4-bit scales for 16 weights.
fn head_iq2_s(rb: u32, s: u32) -> Head {
    var h: Head;
    let bo = rb * 2u + (s >> 3u) * 82u;
    let j = s & 7u;
    let odd = (bo & 2u) == 0u;
    let sc = half(bo + 74u + (j & 6u)) >> ((j & 1u) * 8u);
    h.q.x = word((bo + 2u + j * 4u) >> 2u, odd);
    h.shift.x = half(bo + 66u + (j & 6u)) >> ((j & 1u) * 8u);
    h.bits = word((bo + 34u + j * 4u) >> 2u, odd);
    h.scale = 64.0 * half_float(bo)
        * (vec2<f32>(0.5) + vec2<f32>(vec2<u32>(sc & 15u, (sc >> 4u) & 15u)));
    return h;
}
fn four_iq2_s(h: Head, k: u32) -> vec4<f32> {
    let l = k >> 1u;
    let entry = ((h.q.x >> (l * 8u)) & 255u) | (((h.shift.x >> (l * 2u)) & 3u) << 8u);
    let magnitudes = TABLES[GRID_IQ2_S + entry * 2u + (k & 1u)];
    return pick(h.scale, k) * with_signs(magnitudes, h.bits >> (k * 4u));
}

// IQ1_M: 56-byte super-blocks. Eleven bits select eight values of -1, 0 and 1,
// another one the sign of an offset of 1/8; 3-bit scales for 16 weights.
fn head_iq1_m(rb: u32, s: u32) -> Head {
    var h: Head;
    let bb = rb + (s >> 3u) * 14u;
    let j = s & 7u;
    let a = B0[bb + 12u];
    let b = B0[bb + 13u];
    let d = unpack2x16float(((a >> 12u) & 0xfu) | ((a >> 24u) & 0xf0u)
        | ((b >> 4u) & 0xf00u) | ((b >> 16u) & 0xf000u)).x;
    let sc = (select(b, a, j < 4u) >> (((j >> 1u) & 1u) * 16u)) >> ((j & 1u) * 6u);
    h.q.x = B0[bb + j];
    h.bits = B0[bb + 8u + (j >> 1u)] >> ((j & 1u) * 16u);
    h.scale = d * vec2<f32>(vec2<u32>(2u * (sc & 7u) + 1u, 2u * ((sc >> 3u) & 7u) + 1u));
    return h;
}
fn four_iq1_m(h: Head, k: u32) -> vec4<f32> {
    let l = k >> 1u;
    let high = h.bits >> (l * 4u);
    let entry = ((h.q.x >> (l * 8u)) & 255u) | ((high & 7u) << 8u);
    let delta = select(0.125, -0.125, (high & 8u) != 0u);
    let values = 256.0 * signed_bytes(TABLES[GRID_IQ1 + entry * 2u + (k & 1u)]);
    return pick(h.scale, k) * (values + vec4<f32>(delta));
}
