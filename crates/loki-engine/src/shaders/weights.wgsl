// Weights of quantized rows, four at a time, for the kernels that multiply a matrix
// with vectors. Uses `B0`, the weights in units of 16 bytes, and for the IQ types
// `TABLES`. `gpu_gemm.rs` repeats the part after the marker for kernels with several
// matrices.
//
// What such a kernel costs is mostly the number of loads, no matter whether they get 4
// or 16 bytes. So the weights come in chunks of `SPAN_KIND` segments of 32, whose bits
// share as many units as possible:
//
//   rows_KIND  where rows of a matrix at word `at` begin: counted in words, or in half
//              words for types whose rows may end within a word.
//   head_KIND  begins with the chunk at segment `s` of the row at `rb`. A chunk takes
//              `2 SPAN_KIND` steps of 16 weights; the first one will be `start`, which
//              is zero or half of them.
//   load_KIND  gets the bits for the next step.
//   part_KIND  which 16 weights of the chunk these are.
//   four_KIND  decodes weights `4 c .. 4 c + 4` of them.
//
// Matrices begin with a unit. Quantized bits go straight into the mantissa of a float
// in [1, 2).

struct Head {
    // Where the streams of bits begin, in units or in half words.
    at: vec2<u32>,
    // The units in which the next bits of the streams begin.
    next_a: vec4<u32>,
    next_b: vec4<u32>,
    // What all steps share.
    info: vec4<u32>,
    more: vec4<u32>,
    first: u32,
    d: vec2<f32>,
    // For the 16 weights of the last step.
    a: vec4<u32>,
    b: vec4<u32>,
    k: u32,
    scale: f32,
    add: f32,
};

const ONE: vec4<u32> = vec4<u32>(0x3f800000u);

// Signed byte `i` of two words.
fn signed_byte(v: vec2<u32>, i: u32) -> f32 {
    return f32(bitcast<i32>(v[i >> 2u] << (24u - (i & 3u) * 8u)) >> 24u);
}

// The 16 bytes that begin `at < 8` half words after the start of `a`, which `b`
// follows.
fn join(a: vec4<u32>, b: vec4<u32>, at: u32) -> vec4<u32> {
    let two = (at & 4u) != 0u;
    let one = (at & 2u) != 0u;
    let v = select(a, vec4<u32>(a.zw, b.xy), two);
    let end = select(b.xy, b.zw, two);
    let w = select(v, vec4<u32>(v.yzw, end.x), one);
    let last = select(end.x, end.y, one);
    let odd = (w >> vec4<u32>(16u)) | (vec4<u32>(w.yzw, last) << vec4<u32>(16u));
    return select(w, odd, (at & 1u) != 0u);
}

// Four signed bytes, as 1.5 + byte / 256.
fn signed_bytes(v: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(
        (vec4<u32>(v << 15u, v << 7u, v >> 1u, v >> 9u) & vec4<u32>(0x7f8000u))
            ^ vec4<u32>(0x3fc00000u));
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

// The low nibbles of the bytes of `v`, as 1 + nibble / 16.
fn nibbles(v: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(
        (vec4<u32>(v << 19u, v << 11u, v << 3u, v >> 5u) & vec4<u32>(0x780000u)) | ONE);
}

// Entries of the table of the IQ4 types for the low nibbles of the bytes of `v`.
//
// The entries, -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113, are the
// nearest integers of a polynomial of `1 + nibble / 16`. The large constant leaves no
// bits for fractions.
fn iq4_values(v: u32) -> vec4<f32> {
    let f = nibbles(v);
    var sum = fma(vec4<f32>(103.9299545288086), f, vec4<f32>(-288.36676025390625));
    sum = fma(sum, f, vec4<f32>(-109.7056655883789));
    sum = fma(sum, f, vec4<f32>(1055.575439453125));
    return fma(sum, f, vec4<f32>(12582024.0)) - vec4<f32>(12582912.0);
}

// 6-bit scale and minimum of sub-block `j` of the Q4_K/Q5_K super-block that begins
// with `info`.
fn scale_min(info: vec4<u32>, j: u32) -> vec2<f32> {
    let v = info >> vec4<u32>((j & 3u) * 8u);
    let low = v.yz & vec2<u32>(63u);
    let high = (vec2<u32>(v.w, v.w >> 4u) & vec2<u32>(15u))
        | ((v.yz >> vec2<u32>(2u)) & vec2<u32>(48u));
    return unpack2x16float(info.x) * vec2<f32>(select(low, high, j >= 4u));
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
fn rows_iq1_s(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 8u) * 25u);
}
fn rows_q2_0(at: u32, row: vec4<u32>, cols: u32) -> vec4<u32> {
    return vec4<u32>(2u * at) + row * ((cols >> 6u) * 9u);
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

// The word `at`.
fn word(at: u32) -> u32 {
    return B0[at >> 2u][at & 3u];
}

// The half word `at`.
fn half(at: u32) -> u32 {
    return (word(at >> 1u) >> ((at & 1u) * 16u)) & 0xffffu;
}

fn half_float(at: u32) -> f32 {
    return unpack2x16float(half(at)).x;
}

// The 8 bytes from half word `at` on.
fn pair(at: u32) -> vec2<u32> {
    let a = B0[at >> 3u];
    var b = a;
    if ((at & 7u) > 4u) {
        b = B0[(at >> 3u) + 1u];
    }
    return join(a, b, at & 7u).xy;
}

// The 16 bytes from half word `at` on.
fn unit(at: u32) -> vec4<u32> {
    return join(B0[at >> 3u], B0[(at >> 3u) + 1u], at & 7u);
}

// Prepare to load unit `n` and the following ones of a stream that begins at half
// word `at`, first the one of the stream `a`, then the one of `b`.
fn begin_a(h: ptr<function, Head>, at: u32, n: u32) {
    (*h).at.x = at;
    (*h).next_a = B0[(at >> 3u) + n];
}
fn begin_b(h: ptr<function, Head>, at: u32, n: u32) {
    (*h).at.y = at;
    (*h).next_b = B0[(at >> 3u) + n];
}
fn load_a(h: ptr<function, Head>, n: u32) {
    let at = (*h).at.x;
    let next = B0[(at >> 3u) + n + 1u];
    (*h).a = join((*h).next_a, next, at & 7u);
    (*h).next_a = next;
}
fn load_b(h: ptr<function, Head>, n: u32) {
    let at = (*h).at.y;
    let next = B0[(at >> 3u) + n + 1u];
    (*h).b = join((*h).next_b, next, at & 7u);
    (*h).next_b = next;
}

const SPAN_f32: u32 = 1u;
fn head_f32(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    h.at.x = rb / 4u + s * 8u;
    return h;
}
fn load_f32(h: ptr<function, Head>, step: u32) {
    (*h).k = step * 4u;
}
fn part_f32(step: u32) -> u32 {
    return step;
}
fn four_f32(h: Head, c: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(B0[h.at.x + h.k + c]);
}

const SPAN_f16: u32 = 1u;
fn head_f16(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    h.at.x = 2u * rb + s * 32u;
    return h;
}
fn load_f16(h: ptr<function, Head>, step: u32) {
    let at = (*h).at.x + step * 16u;
    (*h).a = unit(at);
    (*h).b = unit(at + 8u);
}
fn part_f16(step: u32) -> u32 {
    return step;
}
fn four_f16(h: Head, c: u32) -> vec4<f32> {
    let v = select(h.b, h.a, c < 2u);
    let w = select(v.zw, v.xy, (c & 1u) == 0u);
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}

// The Q8_0 of the standard models: blocks of 32 x i8 and the largest value as f32.
const SPAN_q8_gpu: u32 = 1u;
fn head_q8_gpu(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + s * 9u;
    begin_a(&h, 2u * at, start);
    h.scale = bitcast<f32>(word(at + 8u)) * (256.0 / 127.0);
    h.add = -1.5 * h.scale;
    return h;
}
fn load_q8_gpu(h: ptr<function, Head>, step: u32) {
    load_a(h, step);
}
fn part_q8_gpu(step: u32) -> u32 {
    return step;
}
fn four_q8_gpu(h: Head, c: u32) -> vec4<f32> {
    return h.scale * signed_bytes(h.a[c]) + vec4<f32>(h.add);
}

// Begin with a block at half word `at`, which `first` contains: a half-precision
// scale, then the weights. A float of 1.5 will stand for a weight of zero, and one that
// is 1 larger for `most`.
fn begin_block(h: ptr<function, Head>, at: u32, first: vec4<u32>, most: f32) {
    (*h).scale = most * unpack2x16float(first[(at >> 1u) & 3u] >> ((at & 1u) * 16u)).x;
    (*h).add = -1.5 * (*h).scale;
    (*h).at.x = at + 1u;
    (*h).next_a = first;
    if ((at & 7u) == 7u) {
        (*h).next_a = B0[(at >> 3u) + 1u];
    }
}

// Q8_0: 34-byte blocks (f16 scale, 32 x i8).
const SPAN_q8_0: u32 = 2u;
fn head_q8_0(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = 2u * rb + (s + start / 2u) * 17u;
    h.first = start;
    begin_block(&h, at, B0[at >> 3u], 256.0);
    return h;
}
fn load_q8_0(h: ptr<function, Head>, step: u32) {
    if (step == 2u && (*h).first == 0u) {
        begin_block(h, (*h).at.x + 16u, (*h).next_a, 256.0);
    }
    load_a(h, step & 1u);
}
fn part_q8_0(step: u32) -> u32 {
    return step;
}
fn four_q8_0(h: Head, c: u32) -> vec4<f32> {
    return h.scale * signed_bytes(h.a[c]) + vec4<f32>(h.add);
}

// The older types have blocks of 32 values with half-precision scales, the ones with
// `_1` also a minimum. The low nibbles belong to the first 16 values.
const SPAN_q4_0: u32 = 2u;
fn head_q4_0(rb: u32, s: u32, start: u32) -> Head {
    return head_nibbles(rb, s, start, 16.0);
}
fn load_q4_0(h: ptr<function, Head>, step: u32) {
    load_nibbles(h, step, 16.0);
}
fn part_q4_0(step: u32) -> u32 {
    return step;
}
fn four_q4_0(h: Head, c: u32) -> vec4<f32> {
    return h.scale * nibbles(h.a[c]) + vec4<f32>(h.add);
}

fn head_nibbles(rb: u32, s: u32, start: u32, most: f32) -> Head {
    var h: Head;
    let at = rb + (s + start / 2u) * 9u;
    h.first = start;
    begin_block(&h, at, B0[at >> 3u], most);
    return h;
}
fn load_nibbles(h: ptr<function, Head>, step: u32, most: f32) {
    if ((step & 1u) == 1u) {
        (*h).a = (*h).a >> vec4<u32>(4u);
        return;
    }
    if (step == 2u && (*h).first == 0u) {
        begin_block(h, (*h).at.x + 8u, (*h).next_a, most);
    }
    load_a(h, 0u);
}

const SPAN_q4_1: u32 = 1u;
fn head_q4_1(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let bb = rb + s * 5u;
    let d = unpack2x16float(word(bb));
    h.a = unit(2u * bb + 2u);
    h.scale = 16.0 * d.x;
    h.add = d.y - 16.0 * d.x;
    return h;
}
fn load_q4_1(h: ptr<function, Head>, step: u32) {
    (*h).a = (*h).a >> vec4<u32>(4u * step);
}
fn part_q4_1(step: u32) -> u32 {
    return step;
}
fn four_q4_1(h: Head, c: u32) -> vec4<f32> {
    return h.scale * nibbles(h.a[c]) + vec4<f32>(h.add);
}

// Q5_0, Q5_1: a word with the fifth bits before the nibbles.
const SPAN_q5_0: u32 = 1u;
fn head_q5_0(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + s * 11u;
    h.a = unit(at + 3u);
    h.first = pair(at + 1u).x;
    h.scale = 32.0 * half_float(at);
    h.add = -1.5 * h.scale;
    return h;
}
fn load_q5_0(h: ptr<function, Head>, step: u32) {
    (*h).a = (*h).a >> vec4<u32>(4u * step);
    (*h).k = 16u * step;
}
fn part_q5_0(step: u32) -> u32 {
    return step;
}
fn four_q5_0(h: Head, c: u32) -> vec4<f32> {
    let v = h.a[c];
    let b = h.first >> (h.k + c * 4u);
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 18u, v << 10u, v << 2u, v >> 6u) & vec4<u32>(0x3c0000u))
            | (vec4<u32>(b << 22u, b << 21u, b << 20u, b << 19u) & vec4<u32>(0x400000u))
            | ONE);
    return h.scale * f + vec4<f32>(h.add);
}

const SPAN_q5_1: u32 = 1u;
fn head_q5_1(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = 2u * (rb + s * 6u);
    let first = pair(at);
    let d = unpack2x16float(first.x);
    h.a = unit(at + 4u);
    h.first = first.y;
    h.scale = 32.0 * d.x;
    h.add = d.y - 32.0 * d.x;
    return h;
}
fn load_q5_1(h: ptr<function, Head>, step: u32) {
    load_q5_0(h, step);
}
fn part_q5_1(step: u32) -> u32 {
    return step;
}
fn four_q5_1(h: Head, c: u32) -> vec4<f32> {
    return four_q5_0(h, c);
}

// IQ4_NL: like Q4_0 with the table of the IQ4 types.
const SPAN_iq4_nl: u32 = 2u;
fn head_iq4_nl(rb: u32, s: u32, start: u32) -> Head {
    return head_nibbles(rb, s, start, 1.0);
}
fn load_iq4_nl(h: ptr<function, Head>, step: u32) {
    load_nibbles(h, step, 1.0);
}
fn part_iq4_nl(step: u32) -> u32 {
    return step;
}
fn four_iq4_nl(h: Head, c: u32) -> vec4<f32> {
    return h.scale * iq4_values(h.a[c]);
}

// Q2_K: 84-byte super-blocks: 16 scales and minimums of 4 bits, values, d, dmin. Four
// segments share 32 bytes.
const SPAN_q2k: u32 = 4u;
fn head_q2k(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let bb = rb + (s >> 3u) * 21u;
    let upper = (s >> 2u) & 1u;
    let scales = pair(2u * bb + upper * 4u);
    h.info = vec4<u32>(scales, 0u, 0u);
    h.d = unpack2x16float(word(bb + 20u));
    begin_a(&h, 2u * bb + 8u + upper * 16u, start / 4u);
    return h;
}
fn load_q2k(h: ptr<function, Head>, step: u32) {
    let segment = step & 3u;
    if (segment == 0u) {
        load_a(h, step / 4u);
    } else {
        (*h).a = (*h).a >> vec4<u32>(2u);
    }
    let i = part_q2k(step);
    let sm = (*h).info[i >> 2u] >> ((i & 3u) * 8u);
    (*h).scale = 4.0 * (*h).d.x * f32(sm & 15u);
    (*h).add = -(*h).d.y * f32((sm >> 4u) & 15u) - (*h).scale;
}
fn part_q2k(step: u32) -> u32 {
    return (step & 3u) * 2u + (step >> 2u);
}
fn four_q2k(h: Head, c: u32) -> vec4<f32> {
    let v = h.a[c];
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 21u, v << 13u, v << 5u, v >> 3u) & vec4<u32>(0x600000u)) | ONE);
    return h.scale * f + vec4<f32>(h.add);
}

// Q3_K: 110-byte super-blocks. All segments share 32 bytes with the third bit of each
// value, and four of them 32 bytes with the others.
const SPAN_q3k: u32 = 4u;
fn head_q3k(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + (s >> 3u) * 55u;
    h.first = s & 4u;
    // Low bits of the scales of 16 weights, high ones, and `d`.
    h.info = unit(at + 48u);
    h.d.x = 8.0 * unpack2x16float(h.info.w).x;
    begin_a(&h, at, start / 4u);
    begin_b(&h, at + 16u + h.first * 4u, start / 4u);
    return h;
}
fn load_q3k(h: ptr<function, Head>, step: u32) {
    let segment = step & 3u;
    if (segment == 0u) {
        load_a(h, step / 4u);
        load_b(h, step / 4u);
        (*h).a = (*h).a >> vec4<u32>((*h).first);
    } else {
        (*h).a = (*h).a >> vec4<u32>(1u);
        (*h).b = (*h).b >> vec4<u32>(2u);
    }
    let i = (*h).first * 2u + part_q3k(step);
    let low = ((*h).info[(i >> 2u) & 1u] >> ((i & 3u) * 8u + (i >> 3u) * 4u)) & 15u;
    let high = ((*h).info.z >> ((i & 3u) * 8u + (i >> 2u) * 2u)) & 3u;
    (*h).scale = (*h).d.x * f32(i32(low | (high << 4u)) - 32);
    (*h).add = -1.5 * (*h).scale;
}
fn part_q3k(step: u32) -> u32 {
    return (step & 3u) * 2u + (step >> 2u);
}
fn four_q3k(h: Head, c: u32) -> vec4<f32> {
    let b = h.a[c];
    let v = h.b[c];
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 20u, v << 12u, v << 4u, v >> 4u) & vec4<u32>(0x300000u))
            | (vec4<u32>(b << 22u, b << 14u, b << 6u, b >> 2u) & vec4<u32>(0x400000u))
            | ONE);
    return h.scale * f + vec4<f32>(h.add);
}

// Q4_K: 144-byte super-blocks of eight 32-value sub-blocks. Two of them share 32
// bytes, one has the low and the other the high nibbles.
const SPAN_q4k: u32 = 2u;
fn head_q4k(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let bb = (rb + (s >> 3u) * 36u) >> 2u;
    h.info = B0[bb];
    h.first = s & 7u;
    h.at.x = bb + 1u + h.first;
    return h;
}
fn load_q4k(h: ptr<function, Head>, step: u32) {
    if ((step & 1u) == 0u) {
        (*h).a = B0[(*h).at.x + step / 2u];
    } else {
        (*h).a = (*h).a >> vec4<u32>(4u);
    }
    let sm = scale_min((*h).info, (*h).first + (step & 1u));
    (*h).scale = 16.0 * sm.x;
    (*h).add = -sm.y - (*h).scale;
}
fn part_q4k(step: u32) -> u32 {
    return (step & 1u) * 2u + (step >> 1u);
}
fn four_q4k(h: Head, c: u32) -> vec4<f32> {
    return h.scale * nibbles(h.a[c]) + vec4<f32>(h.add);
}

// Q5_K: 176-byte super-blocks: like Q4_K after 32 bytes that all sub-blocks share, with
// the fifth bit of each value.
const SPAN_q5k: u32 = 4u;
fn head_q5k(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let bb = (rb + (s >> 3u) * 44u) >> 2u;
    h.info = B0[bb];
    h.next_a = B0[bb + 1u];
    h.next_b = B0[bb + 2u];
    h.first = s & 7u;
    h.at.x = bb + 3u + h.first;
    return h;
}
fn load_q5k(h: ptr<function, Head>, step: u32) {
    if ((step & 1u) == 0u) {
        (*h).a = B0[(*h).at.x + step / 2u];
    } else {
        (*h).a = (*h).a >> vec4<u32>(4u);
    }
    let j = (*h).first + (part_q5k(step) >> 1u);
    (*h).b = select((*h).next_b, (*h).next_a, (step & 2u) == 0u) >> vec4<u32>(j);
    let sm = scale_min((*h).info, j);
    (*h).scale = 32.0 * sm.x;
    (*h).add = -sm.y - (*h).scale;
}
fn part_q5k(step: u32) -> u32 {
    return (step & 4u) + (step & 1u) * 2u + ((step >> 1u) & 1u);
}
fn four_q5k(h: Head, c: u32) -> vec4<f32> {
    let v = h.a[c];
    let b = h.b[c];
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 18u, v << 10u, v << 2u, v >> 6u) & vec4<u32>(0x3c0000u))
            | (vec4<u32>(b << 22u, b << 14u, b << 6u, b >> 2u) & vec4<u32>(0x400000u))
            | ONE);
    return h.scale * f + vec4<f32>(h.add);
}

// Q6_K: 210-byte super-blocks. Of four segments, two have the low and two the high
// nibbles of 64 bytes, and all share 32 bytes with the other two bits.
const SPAN_q6k: u32 = 4u;
fn head_q6k(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + (s >> 3u) * 105u;
    let upper = (s >> 2u) & 1u;
    let bits = at + 64u + upper * 16u;
    let middle = B0[(bits >> 3u) + 1u];
    h.next_b = join(B0[bits >> 3u], middle, bits & 7u);
    h.more = join(middle, B0[(bits >> 3u) + 2u], bits & 7u);
    // The scales, and `d` in the half word after them.
    let end = B0[(at + 104u) >> 3u];
    let scales = join(B0[(at + 96u) >> 3u], end, at & 7u);
    h.info = vec4<u32>(select(scales.zw, scales.xy, upper == 0u), 0u, 0u);
    h.d.x = 64.0 * unpack2x16float(end[(at >> 1u) & 3u] >> ((at & 1u) * 16u)).x;
    begin_a(&h, at + upper * 32u, start / 2u);
    return h;
}
fn load_q6k(h: ptr<function, Head>, step: u32) {
    if ((step & 1u) == 0u) {
        load_a(h, step / 2u);
    } else {
        (*h).a = (*h).a >> vec4<u32>(4u);
    }
    let part = part_q6k(step);
    (*h).b = select((*h).more, (*h).next_b, (part & 1u) == 0u) >> vec4<u32>(part & 6u);
    (*h).scale = (*h).d.x * signed_byte((*h).info.xy, part);
    (*h).add = -1.5 * (*h).scale;
}
fn part_q6k(step: u32) -> u32 {
    return (step & 1u) * 4u + (step >> 1u);
}
fn four_q6k(h: Head, c: u32) -> vec4<f32> {
    let v = h.a[c];
    let b = h.b[c];
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 17u, v << 9u, v << 1u, v >> 7u) & vec4<u32>(0x1e0000u))
            | (vec4<u32>(b << 21u, b << 13u, b << 5u, b >> 3u) & vec4<u32>(0x600000u))
            | ONE);
    return h.scale * f + vec4<f32>(h.add);
}

// IQ4_XS: 136-byte super-blocks of eight sub-blocks with 6-bit scales (low
// nibbles, then high bits) and nibbles that index a fixed table.
const SPAN_iq4_xs: u32 = 4u;
fn head_iq4_xs(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = 2u * (rb + (s >> 3u) * 34u);
    h.first = s & 7u;
    let scales = pair(at);
    h.info = vec4<u32>(scales, 0u, 0u);
    h.d.x = unpack2x16float(scales.x).x;
    begin_a(&h, at + 4u + h.first * 8u, start / 2u);
    return h;
}
fn load_iq4_xs(h: ptr<function, Head>, step: u32) {
    if ((step & 1u) == 0u) {
        load_a(h, step / 2u);
    } else {
        (*h).a = (*h).a >> vec4<u32>(4u);
    }
    let j = (*h).first + step / 2u;
    let info = (*h).info.xy;
    let scale = ((info.y >> (j * 4u)) & 15u) | (((info.x >> (16u + j * 2u)) & 3u) << 4u);
    (*h).scale = (*h).d.x * f32(i32(scale) - 32);
}
fn part_iq4_xs(step: u32) -> u32 {
    return step;
}
fn four_iq4_xs(h: Head, c: u32) -> vec4<f32> {
    return h.scale * iq4_values(h.a[c]);
}

// IQ3_XXS: 98-byte super-blocks. A byte selects four magnitudes; a word per
// segment holds a 4-bit scale and four 7-bit sign masks.
const SPAN_iq3_xxs: u32 = 1u;
fn head_iq3_xxs(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + (s >> 3u) * 49u;
    let j = s & 7u;
    h.info = vec4<u32>(pair(at + 1u + j * 4u), pair(at + 33u + j * 2u));
    h.scale = 128.0 * half_float(at) * (0.5 + f32(h.info.z >> 28u));
    return h;
}
fn load_iq3_xxs(h: ptr<function, Head>, step: u32) {
    (*h).k = step * 4u;
}
fn part_iq3_xxs(step: u32) -> u32 {
    return step;
}
fn four_iq3_xxs(h: Head, c: u32) -> vec4<f32> {
    let k = h.k + c;
    let entry = (h.info[k >> 2u] >> (c * 8u)) & 255u;
    let signs = sign_bits(h.info.z >> (7u * (k >> 1u)), k);
    return h.scale * with_signs(TABLES[GRID_IQ3_XXS + entry], signs);
}

// IQ2_XXS: 66-byte super-blocks. A byte selects eight magnitudes.
const SPAN_iq2_xxs: u32 = 1u;
fn head_iq2_xxs(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + (s >> 3u) * 33u;
    h.info = vec4<u32>(pair(at + 1u + (s & 7u) * 4u), 0u, 0u);
    h.scale = 64.0 * half_float(at) * (0.5 + f32(h.info.y >> 28u));
    return h;
}
fn load_iq2_xxs(h: ptr<function, Head>, step: u32) {
    (*h).k = step * 4u;
}
fn part_iq2_xxs(step: u32) -> u32 {
    return step;
}
fn four_iq2_xxs(h: Head, c: u32) -> vec4<f32> {
    let k = h.k + c;
    let l = k >> 1u;
    let entry = (h.info.x >> (l * 8u)) & 255u;
    let signs = sign_bits(h.info.y >> (7u * l), k);
    return h.scale * with_signs(TABLES[GRID_IQ2_XXS + entry * 2u + (k & 1u)], signs);
}

// IQ2_XS: 74-byte super-blocks. Nine bits select eight magnitudes, seven more
// are signs; 4-bit scales for 16 weights.
const SPAN_iq2_xs: u32 = 1u;
fn head_iq2_xs(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + (s >> 3u) * 37u;
    let j = s & 7u;
    let sc = half(at + 33u + (j >> 1u)) >> ((j & 1u) * 8u);
    h.info = vec4<u32>(pair(at + 1u + j * 4u), 0u, 0u);
    h.d = 64.0 * half_float(at)
        * (vec2<f32>(0.5) + vec2<f32>(vec2<u32>(sc & 15u, (sc >> 4u) & 15u)));
    return h;
}
fn load_iq2_xs(h: ptr<function, Head>, step: u32) {
    (*h).k = step * 4u;
    (*h).scale = (*h).d[step];
}
fn part_iq2_xs(step: u32) -> u32 {
    return step;
}
fn four_iq2_xs(h: Head, c: u32) -> vec4<f32> {
    let k = h.k + c;
    let w = h.info[k >> 2u] >> (((k >> 1u) & 1u) * 16u);
    let magnitudes = TABLES[GRID_IQ2_XS + (w & 511u) * 2u + (k & 1u)];
    return h.scale * with_signs(magnitudes, sign_bits(w >> 9u, k));
}

// IQ3_S: 110-byte super-blocks. Nine bits select four magnitudes, the ninth ones are
// apart; a sign bit per weight and 4-bit scales for 32 weights.
const SPAN_iq3_s: u32 = 1u;
fn head_iq3_s(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + (s >> 3u) * 55u;
    let j = s & 7u;
    let ninth = half(at + 33u + (j >> 1u)) >> ((j & 1u) * 8u);
    h.info = vec4<u32>(pair(at + 1u + j * 4u), pair(at + 37u + j * 2u).x, ninth);
    let sc = (half(at + 53u + (j >> 2u)) >> ((j & 3u) * 4u)) & 15u;
    h.scale = 256.0 * half_float(at) * f32(2u * sc + 1u);
    return h;
}
fn load_iq3_s(h: ptr<function, Head>, step: u32) {
    (*h).k = step * 4u;
}
fn part_iq3_s(step: u32) -> u32 {
    return step;
}
fn four_iq3_s(h: Head, c: u32) -> vec4<f32> {
    let k = h.k + c;
    let entry = ((h.info[k >> 2u] >> (c * 8u)) & 255u) | (((h.info.w >> k) & 1u) << 8u);
    return h.scale * with_signs(TABLES[GRID_IQ3_S + entry], h.info.z >> (k * 4u));
}

// IQ2_S: 82-byte super-blocks. Ten bits select eight magnitudes; a sign bit per
// weight and 4-bit scales for 16 weights.
const SPAN_iq2_s: u32 = 1u;
fn head_iq2_s(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + (s >> 3u) * 41u;
    let j = s & 7u;
    let high = half(at + 33u + (j >> 1u)) >> ((j & 1u) * 8u);
    let sc = half(at + 37u + (j >> 1u)) >> ((j & 1u) * 8u);
    h.info = vec4<u32>(pair(at + 1u + j * 2u).x, pair(at + 17u + j * 2u).x, high, 0u);
    h.d = 64.0 * half_float(at)
        * (vec2<f32>(0.5) + vec2<f32>(vec2<u32>(sc & 15u, (sc >> 4u) & 15u)));
    return h;
}
fn load_iq2_s(h: ptr<function, Head>, step: u32) {
    (*h).k = step * 4u;
    (*h).scale = (*h).d[step];
}
fn part_iq2_s(step: u32) -> u32 {
    return step;
}
fn four_iq2_s(h: Head, c: u32) -> vec4<f32> {
    let k = h.k + c;
    let l = k >> 1u;
    let entry = ((h.info.x >> (l * 8u)) & 255u) | (((h.info.z >> (l * 2u)) & 3u) << 8u);
    let magnitudes = TABLES[GRID_IQ2_S + entry * 2u + (k & 1u)];
    return h.scale * with_signs(magnitudes, h.info.y >> (k * 4u));
}

// IQ1_M: 56-byte super-blocks. Eleven bits select eight values of -1, 0 and 1,
// another one the sign of an offset of 1/8; 3-bit scales for 16 weights.
const SPAN_iq1_m: u32 = 1u;
fn head_iq1_m(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let bb = rb + (s >> 3u) * 14u;
    let j = s & 7u;
    let end = pair(2u * bb + 24u);
    let d = unpack2x16float(((end.x >> 12u) & 0xfu) | ((end.x >> 24u) & 0xf0u)
        | ((end.y >> 4u) & 0xf00u) | ((end.y >> 16u) & 0xf000u)).x;
    let sc = (select(end.y, end.x, j < 4u) >> (((j >> 1u) & 1u) * 16u)) >> ((j & 1u) * 6u);
    let high = word(bb + 8u + (j >> 1u)) >> ((j & 1u) * 16u);
    h.info = vec4<u32>(word(bb + j), high, 0u, 0u);
    h.d = d * vec2<f32>(vec2<u32>(2u * (sc & 7u) + 1u, 2u * ((sc >> 3u) & 7u) + 1u));
    return h;
}
fn load_iq1_m(h: ptr<function, Head>, step: u32) {
    (*h).k = step * 4u;
    (*h).scale = (*h).d[step];
}
fn part_iq1_m(step: u32) -> u32 {
    return step;
}
fn four_iq1_m(h: Head, c: u32) -> vec4<f32> {
    let k = h.k + c;
    let l = k >> 1u;
    let high = h.info.y >> (l * 4u);
    let entry = ((h.info.x >> (l * 8u)) & 255u) | ((high & 7u) << 8u);
    let delta = select(0.125, -0.125, (high & 8u) != 0u);
    let values = signed_bytes(TABLES[GRID_IQ1 + entry * 2u + (k & 1u)]) - vec4<f32>(1.5);
    return h.scale * (256.0 * values + vec4<f32>(delta));
}

// IQ1_S: 50-byte super-blocks. Like IQ1_M, but a half word per segment has the upper bits
// of its entries, a 3-bit scale and the sign of the offset.
const SPAN_iq1_s: u32 = 1u;
fn head_iq1_s(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + (s >> 3u) * 25u;
    let j = s & 7u;
    let high = half(at + 17u + j);
    h.info = vec4<u32>(pair(at + 1u + j * 2u).x, high, 0u, 0u);
    h.scale = half_float(at) * f32(2u * ((high >> 12u) & 7u) + 1u);
    h.add = select(0.125, -0.125, (high & 0x8000u) != 0u);
    return h;
}
fn load_iq1_s(h: ptr<function, Head>, step: u32) {
    (*h).k = step * 4u;
}
fn part_iq1_s(step: u32) -> u32 {
    return step;
}
fn four_iq1_s(h: Head, c: u32) -> vec4<f32> {
    let k = h.k + c;
    let l = k >> 1u;
    let entry = ((h.info.x >> (l * 8u)) & 255u) | (((h.info.y >> (l * 3u)) & 7u) << 8u);
    let values = signed_bytes(TABLES[GRID_IQ1 + entry * 2u + (k & 1u)]) - vec4<f32>(1.5);
    return h.scale * (256.0 * values + vec4<f32>(h.add));
}

// Q2_0: 18-byte blocks of 64 weights (f16 scale, 2 bits each for -1, 0, 1 and 2).
const SPAN_q2_0: u32 = 2u;
fn head_q2_0(rb: u32, s: u32, start: u32) -> Head {
    var h: Head;
    let at = rb + (s >> 1u) * 9u;
    h.info = unit(at + 1u);
    h.scale = 4.0 * half_float(at);
    h.add = -1.25 * h.scale;
    return h;
}
fn load_q2_0(h: ptr<function, Head>, step: u32) {
    (*h).k = step;
}
fn part_q2_0(step: u32) -> u32 {
    return step;
}
fn four_q2_0(h: Head, c: u32) -> vec4<f32> {
    let v = h.info[h.k] >> (c * 8u);
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(v << 21u, v << 19u, v << 17u, v << 15u) & vec4<u32>(0x600000u)) | ONE);
    return h.scale * f + vec4<f32>(h.add);
}
