// Dot products of 32 quantized weights with one activation segment, shared by
// the raw-weight kernels. The including shader declares the weight binding as
// `B0: array<u32>` and fills `xs`, `xsum_lo` and `xsum_hi`.
//
// Weights are decoded without integer-to-float conversions: the quantized bits
// are placed in the mantissa of a float in [1, 2). Subtracting the centre 1.5 is
// exact, so no precision is lost to the offset. Formats with a per-block minimum
// apply it once per segment through the activation sum.
//
// `rb` is the word offset of the row and `s` the index of the 32-value segment.

// Current activation segment and the sums of its two halves.
var<private> xs: array<vec4<f32>, 8>;
var<private> xsum_lo: f32;
var<private> xsum_hi: f32;

fn u16_even(off: u32, base: u32) -> u32 {
    return (B0[base + (off >> 2u)] >> ((off & 2u) * 8u)) & 0xffffu;
}

const ONE: vec4<u32> = vec4<u32>(0x3f800000u);
const CENTRE: vec4<f32> = vec4<f32>(1.5);

// ---- segment decoders: dot product of 32 weights with `xs` ----

// Q8_0: 34-byte blocks (f16 scale, 32 x i8). `s` is the block index.
fn dot32_q8_0(rb: u32, s: u32) -> f32 {
    let o = rb + (s * 17u) / 2u;
    let odd = (s & 1u) == 1u;
    var prev = B0[o];
    let scales = unpack2x16float(prev);
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let next = B0[o + 1u + k];
        let v = select((prev >> 16u) | (next << 16u), next, odd);
        // 1 + (q + 128) / 256, minus the centre: q / 256
        let f = bitcast<vec4<f32>>(
            (vec4<u32>(v << 15u, v << 7u, v >> 1u, v >> 9u) & vec4<u32>(0x7f8000u))
                ^ vec4<u32>(0x3fc00000u)) - CENTRE;
        acc = acc + dot(f, xs[k]);
        prev = next;
    }
    return select(scales.x, scales.y, odd) * 256.0 * acc;
}

// Q3_K: 110-byte super-blocks. The third bit of each value is stored apart from
// the lower two; odd blocks start in the middle of a word.
fn dot32_q3k(rb: u32, s: u32) -> f32 {
    let bo = (s >> 3u) * 110u;
    let bw = rb + (bo >> 2u);
    let odd = (bo & 2u) != 0u;
    let j = s & 7u;
    let qw = bw + 8u + (j >> 2u) * 8u;
    let sh = (j & 3u) * 2u;
    var hp = B0[bw];
    var qp = B0[qw];
    var acc = vec2<f32>(0.0);
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let hn = B0[bw + 1u + k];
        let qn = B0[qw + 1u + k];
        let h = select(hp, (hp >> 16u) | (hn << 16u), odd) >> j;
        let v = select(qp, (qp >> 16u) | (qn << 16u), odd) >> sh;
        // n / 8 - 1 / 2
        let f = bitcast<vec4<f32>>(
            (vec4<u32>(v << 20u, v << 12u, v << 4u, v >> 4u) & vec4<u32>(0x300000u))
                | (vec4<u32>(h << 22u, h << 14u, h << 6u, h >> 2u) & vec4<u32>(0x400000u))
                | ONE) - CENTRE;
        let part = dot(f, xs[k]);
        acc = acc + select(vec2<f32>(0.0, part), vec2<f32>(part, 0.0), k < 4u);
        hp = hn;
        qp = qn;
    }
    // 6-bit scales: low nibbles in the first two words, high bits in the third.
    let w = vec4<u32>(B0[bw + 24u], B0[bw + 25u], B0[bw + 26u], B0[bw + 27u]);
    let r = select(w.xyz, (w.xyz >> vec3<u32>(16u)) | (w.yzw << vec3<u32>(16u)), odd);
    let pair = j >> 1u;
    let nibbles = select(r.x, r.y, (pair & 1u) == 1u) >> ((pair >> 1u) * 4u);
    let sc = ((nibbles & 0x0f0f0f0fu) | (((r.z >> (pair * 2u)) & 0x03030303u) << 4u))
        >> ((j & 1u) * 16u);
    let scales = vec2<f32>(vec2<i32>(vec2<u32>(sc & 63u, (sc >> 8u) & 63u)) - vec2<i32>(32));
    let d = unpack2x16float(select(w.w, w.w >> 16u, odd)).x;
    return d * 8.0 * dot(scales, acc);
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
fn dot32_q4k(rb: u32, s: u32) -> f32 {
    let bb = rb + (s >> 3u) * 36u;
    let j = s & 7u;
    let sm = scale_min(bb, j);
    let q = bb + 4u + (j >> 1u) * 8u;
    let sh = (j & 1u) * 4u;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let v = B0[q + k] >> sh;
        // n / 16 - 1 / 2
        let f = bitcast<vec4<f32>>(
            (vec4<u32>(v << 19u, v << 11u, v << 3u, v >> 5u) & vec4<u32>(0x780000u)) | ONE)
            - CENTRE;
        acc = acc + dot(f, xs[k]);
    }
    // scale * n - min, with n = 16 * (f + 0.5)
    return 16.0 * sm.x * acc + (8.0 * sm.x - sm.y) * (xsum_lo + xsum_hi);
}

// Q5_K: 176-byte super-blocks, the fifth bit of each value stored separately.
fn dot32_q5k(rb: u32, s: u32) -> f32 {
    let bb = rb + (s >> 3u) * 44u;
    let j = s & 7u;
    let sm = scale_min(bb, j);
    let q = bb + 12u + (j >> 1u) * 8u;
    let sh = (j & 1u) * 4u;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let h = B0[bb + 4u + k] >> j;
        let v = B0[q + k] >> sh;
        // n / 32 - 1 / 2
        let f = bitcast<vec4<f32>>(
            (vec4<u32>(v << 18u, v << 10u, v << 2u, v >> 6u) & vec4<u32>(0x3c0000u))
                | (vec4<u32>(h << 22u, h << 14u, h << 6u, h >> 2u) & vec4<u32>(0x400000u))
                | ONE) - CENTRE;
        acc = acc + dot(f, xs[k]);
    }
    // scale * n - min, with n = 32 * (f + 0.5)
    return 32.0 * sm.x * acc + (16.0 * sm.x - sm.y) * (xsum_lo + xsum_hi);
}

// Q6_K: 210-byte super-blocks; odd blocks start in the middle of a word.
fn dot32_q6k(rb: u32, s: u32) -> f32 {
    let bo = (s >> 3u) * 210u;
    let half = (s >> 2u) & 1u;
    let quarter = s & 3u;
    let odd = (bo & 2u) != 0u;
    let lw = rb + ((bo + half * 64u + (quarter & 1u) * 32u) >> 2u);
    let hw = rb + ((bo + 128u + half * 32u) >> 2u);
    let lsh = (quarter >> 1u) * 4u;
    let hsh = quarter * 2u;
    var lp = B0[lw];
    var hp = B0[hw];
    var acc = vec2<f32>(0.0);
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let ln = B0[lw + 1u + k];
        let hn = B0[hw + 1u + k];
        let v = select(lp, (lp >> 16u) | (ln << 16u), odd) >> lsh;
        let h = select(hp, (hp >> 16u) | (hn << 16u), odd) >> hsh;
        // n / 64 - 1 / 2
        let f = bitcast<vec4<f32>>(
            (vec4<u32>(v << 17u, v << 9u, v << 1u, v >> 7u) & vec4<u32>(0x1e0000u))
                | (vec4<u32>(h << 21u, h << 13u, h << 5u, h >> 3u) & vec4<u32>(0x600000u))
                | ONE) - CENTRE;
        let part = dot(f, xs[k]);
        acc = acc + select(vec2<f32>(0.0, part), vec2<f32>(part, 0.0), k < 4u);
        lp = ln;
        hp = hn;
    }
    let sc = u16_even(bo + 192u + half * 8u + quarter * 2u, rb);
    let scales = vec2<f32>(
        f32(bitcast<i32>(sc << 24u) >> 24u), f32(bitcast<i32>(sc << 16u) >> 24u));
    let d = unpack2x16float(u16_even(bo + 208u, rb)).x;
    return d * 64.0 * dot(scales, acc);
}

// IQ4_XS: 136-byte super-blocks of eight 32-value sub-blocks with 6-bit scales
// (low nibbles, then high bits) and nibbles that index a fixed table.
fn dot32_iq4_xs(rb: u32, s: u32) -> f32 {
    let bb = rb + (s >> 3u) * 34u;
    let j = s & 7u;
    let head = B0[bb];
    let scale = ((B0[bb + 1u] >> (j * 4u)) & 15u) | (((head >> (16u + j * 2u)) & 3u) << 4u);
    let q = bb + 2u + j * 4u;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let v = B0[q + k];
        acc = acc + dot(iq4_values(v), xs[k]) + dot(iq4_values(v >> 4u), xs[k + 4u]);
    }
    let d = unpack2x16float(head).x * f32(i32(scale) - 32);
    return d * 256.0 * acc;
}

// Table entries of the low nibbles of the bytes of `v`, divided by 256.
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
    return bitcast<vec4<f32>>(((entry & vec4<u32>(255u)) << vec4<u32>(15u)) | ONE) - CENTRE;
}

// Plain F32 weights.
fn dot32_f32(rb: u32, s: u32) -> f32 {
    let at = rb + s * 32u;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let w = at + k * 4u;
        acc = acc + dot(
            bitcast<vec4<f32>>(vec4<u32>(B0[w], B0[w + 1u], B0[w + 2u], B0[w + 3u])), xs[k]);
    }
    return acc;
}

fn row_words_f32(cols: u32) -> u32 { return cols; }
fn row_words_iq4_xs(cols: u32) -> u32 { return (cols >> 8u) * 34u; }
fn row_words_q8_0(cols: u32) -> u32 { return (cols >> 5u) * 34u / 4u; }
fn row_words_q3k(cols: u32) -> u32 { return (cols >> 8u) * 110u / 4u; }
fn row_words_q4k(cols: u32) -> u32 { return (cols >> 8u) * 36u; }
fn row_words_q5k(cols: u32) -> u32 { return (cols >> 8u) * 44u; }
fn row_words_q6k(cols: u32) -> u32 { return (cols >> 8u) * 210u / 4u; }
