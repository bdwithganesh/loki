// Decoders for rows of quantized weights, the counterpart of `weights.wgsl` in half
// floats. A lane gets 32 of the CHUNK = 128 columns of a chunk, in eight quads of four
// neighbours. Every KIND defines:
//
//   ROW     half words of 256 columns
//   fetch   loads what share `part` (one of four) of a chunk needs, for the row at
//           half word `start`
//   decode  turns that into weights, times BOOST
//   place   which quad of the chunk quad `i` of a share is
//
// Bits go straight into the mantissas of half floats in [1, 2). What is subtracted from
// these is exact, so that only one rounding is left.
//
// Loads take whole words and shift them: with a choice between words instead, the shader
// compiler of a driver crashed.

const uint CHUNK = 128;
const uint QUADS = 8;

// Keeps small weights away from the least half floats. `gpu_cores.rs` divides by it.
const float BOOST = 64.0;

const uint ONES = 0x3c003c00;

// The half word `at`.
uint half_word(uint at) {
    return bitfieldExtract(W0[at >> 1], int(at & 1) * 16, 16);
}

float half_float(uint at) {
    return unpackHalf2x16(half_word(at)).x;
}

// The 4, 8 and 16 bytes from half word `at` on.
uint single(uint at) {
    const uint i = at >> 1;
    const uint shift = (at & 1) * 16;
    return (W0[i] >> shift) | (W0[i + 1] << 1 << (31 - shift));
}
uvec2 pair(uint at) {
    const uint i = at >> 1;
    const uint shift = (at & 1) * 16;
    const uvec2 w = uvec2(W0[i], W0[i + 1]);
    return (w >> shift) | (uvec2(w.y, W0[i + 2]) << 1 << (31 - shift));
}
uvec4 unit(uint at) {
    const uint i = at >> 1;
    const uint shift = (at & 1) * 16;
    const uvec4 w = uvec4(W0[i], W0[i + 1], W0[i + 2], W0[i + 3]);
    return (w >> shift) | (uvec4(w.yzw, W0[i + 4]) << 1 << (31 - shift));
}

// Four half floats from the bits of two each.
f16vec4 halves(uvec2 bits) {
    return f16vec4(unpackFloat2x16(bits.x), unpackFloat2x16(bits.y));
}

// Bytes 0 and 1 of `v` in the upper bits of half words, 2 and 3 in those of others.
uvec2 spread(uint v) {
    return uvec2((v << 8 & 0xff00) | (v << 16 & 0xff000000), (v >> 8 & 0xff00) | (v & 0xff000000));
}

// Four bytes as 1 + byte / 256.
f16vec4 bytes(uint v) {
    return halves((spread(v) >> 6) | ONES);
}

// Four signed bytes, divided by 256.
f16vec4 signed_bytes(uint v) {
    return bytes(v ^ 0x80808080) - float16_t(1.5);
}

// The low nibbles of four bytes, divided by 16.
f16vec4 nibbles(uint v) {
    return halves((uvec2((v & 15) | (v << 8 & 0xf0000), (v >> 16 & 15) | (v >> 8 & 0xf0000)) << 6) | ONES)
        - float16_t(1.0);
}

// Four magnitudes divided by 256, negated by half `k` of the eight bits of `signs`. A
// product puts two of these where the signs of half floats are.
f16vec4 with_signs(uint magnitudes, uint signs, uint k) {
    const f16vec4 f = bytes(magnitudes) - float16_t(1.0);
    const uvec2 s = signs * (uvec2(0x40008000, 0x10002000) >> (4 * k));
    return halves(uvec2(packFloat2x16(f.xy), packFloat2x16(f.zw)) ^ (s & 0x80008000));
}

// Seven sign bits and their parity.
uint eight_signs(uint mask) {
    return (mask & 127) | ((bitCount(mask & 127) & 1) << 7);
}

// Where the table of a type begins in `TABLES` (`table_words` and `half_table_words` of
// `gpu_gemm.rs`), in entries: magnitudes of four or eight weights, eight signed values for
// the IQ1 types, and for IQ4_XS two half floats for a pair of nibbles.
#if defined(KIND_iq3_xxs)
#define FROM TABLES
const uint FIRST = 0;
#elif defined(KIND_iq3_s)
#define FROM TABLES
const uint FIRST = 5888;
#elif defined(KIND_iq4_xs)
#define FROM TABLES
const uint FIRST = 8448;
#elif defined(KIND_iq2_xxs)
#define FROM TABLES2
const uint FIRST = 128;
#elif defined(KIND_iq2_xs)
#define FROM TABLES2
const uint FIRST = 384;
#elif defined(KIND_iq2_s)
#define FROM TABLES2
const uint FIRST = 3200;
#elif defined(KIND_iq1_m) || defined(KIND_iq1_s)
#define FROM TABLES2
const uint FIRST = 896;
#endif
#define TABLE(i) FROM[FIRST + (i)]

#if defined(KIND_iq3_xxs)
// 98-byte super-blocks. A byte selects four magnitudes; a word per segment of 32 holds a
// 4-bit scale and four 7-bit sign masks.
const uint ROW = 49;
struct Raw {
    uvec2 entries;
    uint info;
    float d;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = start + (chunk >> 1) * ROW;
    const uint j = (chunk & 1) * 4 + part;
    return Raw(pair(at + 1 + j * 4), single(at + 33 + j * 2), half_float(at));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    const float16_t scale = float16_t(128.0 * BOOST * raw.d * (0.5 + float(raw.info >> 28)));
    [[unroll]] for (uint l = 0; l < 4; l++) {
        const uint signs = eight_signs(raw.info >> (7 * l));
        const uint entries = raw.entries[l >> 1] >> ((l & 1) * 16);
        const uint a = TABLE(entries & 255);
        const uint b = TABLE(bitfieldExtract(entries, 8, 8));
        quads[2 * l] = scale * with_signs(a, signs, 0);
        quads[2 * l + 1] = scale * with_signs(b, signs, 1);
    }
}

#elif defined(KIND_iq2_xxs)
// 66-byte super-blocks. A byte selects eight magnitudes.
const uint ROW = 33;
struct Raw {
    uvec2 info;
    float d;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = start + (chunk >> 1) * ROW;
    return Raw(pair(at + 1 + ((chunk & 1) * 4 + part) * 4), half_float(at));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    const float16_t scale = float16_t(64.0 * BOOST * raw.d * (0.5 + float(raw.info.y >> 28)));
    [[unroll]] for (uint l = 0; l < 4; l++) {
        const uint signs = eight_signs(raw.info.y >> (7 * l));
        const uvec2 entry = TABLE(bitfieldExtract(raw.info.x, int(8 * l), 8));
        quads[2 * l] = scale * with_signs(entry.x, signs, 0);
        quads[2 * l + 1] = scale * with_signs(entry.y, signs, 1);
    }
}

#elif defined(KIND_iq2_xs)
// 74-byte super-blocks. Nine bits select eight magnitudes, seven more are signs; 4-bit
// scales for 16 weights.
const uint ROW = 37;
struct Raw {
    uvec2 info;
    uint scales;
    float d;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = start + (chunk >> 1) * ROW;
    const uint j = (chunk & 1) * 4 + part;
    return Raw(pair(at + 1 + j * 4), half_word(at + 33 + (j >> 1)) >> ((j & 1) * 8), half_float(at));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    [[unroll]] for (uint l = 0; l < 4; l++) {
        const float16_t scale = float16_t(
            64.0 * BOOST * raw.d * (0.5 + float((raw.scales >> ((l >> 1) * 4)) & 15)));
        const uint w = raw.info[l >> 1] >> ((l & 1) * 16);
        const uint signs = eight_signs(w >> 9);
        const uvec2 entry = TABLE(w & 511);
        quads[2 * l] = scale * with_signs(entry.x, signs, 0);
        quads[2 * l + 1] = scale * with_signs(entry.y, signs, 1);
    }
}

#elif defined(KIND_iq3_s)
// 110-byte super-blocks. Nine bits select four magnitudes, the ninth ones are apart; a
// sign bit per weight and 4-bit scales for 32 weights.
const uint ROW = 55;
struct Raw {
    uvec2 entries;
    uint signs;
    uint ninth;
    uint scales;
    float d;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = start + (chunk >> 1) * ROW;
    const uint j = (chunk & 1) * 4 + part;
    return Raw(
        pair(at + 1 + j * 4),
        single(at + 37 + j * 2),
        half_word(at + 33 + (j >> 1)) >> ((j & 1) * 8),
        half_word(at + 53 + (j >> 2)) >> ((j & 3) * 4),
        half_float(at));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    const float16_t scale = float16_t(256.0 * BOOST * raw.d * float(2 * (raw.scales & 15) + 1));
    [[unroll]] for (uint k = 0; k < 8; k++) {
        const uint entry = bitfieldExtract(raw.entries[k >> 2], int(k & 3) * 8, 8)
            | (bitfieldExtract(raw.ninth, int(k), 1) << 8);
        const uint signs = bitfieldExtract(raw.signs, int(k >> 1) * 8, 8);
        quads[k] = scale * with_signs(TABLE(entry), signs, k & 1);
    }
}

#elif defined(KIND_iq2_s)
// 82-byte super-blocks. Ten bits select eight magnitudes; a sign bit per weight and 4-bit
// scales for 16 weights.
const uint ROW = 41;
struct Raw {
    uint entries;
    uint signs;
    uint high;
    uint scales;
    float d;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = start + (chunk >> 1) * ROW;
    const uint j = (chunk & 1) * 4 + part;
    const uint shift = (j & 1) * 8;
    return Raw(
        single(at + 1 + j * 2),
        single(at + 17 + j * 2),
        half_word(at + 33 + (j >> 1)) >> shift,
        half_word(at + 37 + (j >> 1)) >> shift,
        half_float(at));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    [[unroll]] for (uint l = 0; l < 4; l++) {
        const float16_t scale = float16_t(
            64.0 * BOOST * raw.d * (0.5 + float((raw.scales >> ((l >> 1) * 4)) & 15)));
        const uint entry = bitfieldExtract(raw.entries, int(8 * l), 8)
            | (bitfieldExtract(raw.high, int(2 * l), 2) << 8);
        const uint signs = bitfieldExtract(raw.signs, int(8 * l), 8);
        const uvec2 magnitudes = TABLE(entry);
        quads[2 * l] = scale * with_signs(magnitudes.x, signs, 0);
        quads[2 * l + 1] = scale * with_signs(magnitudes.y, signs, 1);
    }
}

#elif defined(KIND_iq1_m)
// 56-byte super-blocks. Eleven bits select eight values of -1, 0 and 1, another one the
// sign of an offset of 1/8; 3-bit scales for 16 weights.
const uint ROW = 28;
struct Raw {
    uint entries;
    uint high;
    uvec2 end;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = (start + (chunk >> 1) * ROW) >> 1;
    const uint j = (chunk & 1) * 4 + part;
    return Raw(
        W0[at + j],
        W0[at + 8 + (j >> 1)] >> ((j & 1) * 16),
        uvec2(W0[at + 12], W0[at + 13]));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    const uvec2 end = raw.end;
    const float d = unpackHalf2x16(((end.x >> 12) & 0xf) | ((end.x >> 24) & 0xf0)
        | ((end.y >> 4) & 0xf00) | ((end.y >> 16) & 0xf000)).x;
    const uint scales = end[chunk & 1] >> ((part >> 1) * 16 + (part & 1) * 6);
    [[unroll]] for (uint l = 0; l < 4; l++) {
        const float scale = BOOST * d * float(2 * ((scales >> ((l >> 1) * 3)) & 7) + 1);
        const uint high = raw.high >> (4 * l);
        const uint entry = bitfieldExtract(raw.entries, int(8 * l), 8) | ((high & 7) << 8);
        const uvec2 values = TABLE(entry);
        const float16_t most = float16_t(256.0 * scale);
        const float16_t delta = float16_t(scale * (0.125 - 0.25 * float((high >> 3) & 1)));
        quads[2 * l] = most * signed_bytes(values.x) + delta;
        quads[2 * l + 1] = most * signed_bytes(values.y) + delta;
    }
}

#elif defined(KIND_iq1_s)
// 50-byte super-blocks. Like IQ1_M, but a half word per segment has the upper bits of its
// entries, a 3-bit scale and the sign of the offset.
const uint ROW = 25;
struct Raw {
    uint entries;
    uint high;
    float d;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = start + (chunk >> 1) * ROW;
    const uint j = (chunk & 1) * 4 + part;
    return Raw(single(at + 1 + j * 2), half_word(at + 17 + j), half_float(at));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    const float scale = BOOST * raw.d * float(2 * ((raw.high >> 12) & 7) + 1);
    const float16_t most = float16_t(256.0 * scale);
    const float16_t delta = float16_t(scale * (0.125 - 0.25 * float(raw.high >> 15)));
    [[unroll]] for (uint l = 0; l < 4; l++) {
        const uint entry = bitfieldExtract(raw.entries, int(8 * l), 8)
            | (bitfieldExtract(raw.high, int(3 * l), 3) << 8);
        const uvec2 values = TABLE(entry);
        quads[2 * l] = most * signed_bytes(values.x) + delta;
        quads[2 * l + 1] = most * signed_bytes(values.y) + delta;
    }
}

#elif defined(KIND_iq4_xs)
// 136-byte super-blocks of eight segments with 6-bit scales (low nibbles, then high bits)
// and nibbles that index a fixed table.
const uint ROW = 68;
struct Raw {
    uvec4 v;
    uvec2 info;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = (start + (chunk >> 1) * ROW) >> 1;
    const uint i = at + 2 + ((chunk & 1) * 4 + part) * 4;
    return Raw(uvec4(W0[i], W0[i + 1], W0[i + 2], W0[i + 3]), uvec2(W0[at], W0[at + 1]));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    const uint j = (chunk & 1) * 4 + part;
    const uint bits = ((raw.info.y >> (j * 4)) & 15) | (((raw.info.x >> (16 + j * 2)) & 3) << 4);
    const float16_t scale =
        float16_t(BOOST * unpackHalf2x16(raw.info.x).x * float(int(bits) - 32));
    [[unroll]] for (uint k = 0; k < 8; k++) {
        const uint v = (raw.v[k & 3] >> (k & 4)) & 0x0f0f0f0f;
        const uint w = v | (v >> 4);
        quads[k] = scale * halves(uvec2(
            TABLE(w & 255), TABLE(bitfieldExtract(w, 16, 8))));
    }
}

#elif defined(KIND_q2k)
// 84-byte super-blocks: 16 scales and minimums of 4 bits, values, d, dmin. Four segments
// share 32 bytes.
const uint ROW = 42;
struct Raw {
    uvec2 v;
    uvec2 scales;
    vec2 d;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = (start + (chunk >> 1) * ROW) >> 1;
    const uint upper = chunk & 1;
    const uint i = at + 4 + upper * 8 + part * 2;
    return Raw(
        uvec2(W0[i], W0[i + 1]),
        uvec2(W0[at + upper * 2], W0[at + upper * 2 + 1]),
        unpackHalf2x16(W0[at + 20]));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    [[unroll]] for (uint n = 0; n < 4; n++) {
        const uint info = raw.scales[n >> 1] >> ((n & 1) * 16 + (part >> 1) * 8);
        const float16_t scale = float16_t(4.0 * BOOST * raw.d.x * float(info & 15));
        const float16_t least = float16_t(-BOOST * raw.d.y * float((info >> 4) & 15));
        [[unroll]] for (uint c = 0; c < 2; c++) {
            const uint v = (raw.v[c] >> (2 * n)) & 0x03030303;
            const f16vec4 q = halves(spread(v) | ONES) - float16_t(1.0);
            quads[n * 2 + c] = scale * q + least;
        }
    }
}
#define PLACE (i >> 1) * 8 + part * 2 + (i & 1)

#elif defined(KIND_q3k)
// 110-byte super-blocks. All segments share 32 bytes with the third bit of each value,
// and four of them 32 bytes with the others.
const uint ROW = 55;
struct Raw {
    uvec2 high;
    uvec2 low;
    uvec4 info;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = start + (chunk >> 1) * ROW;
    return Raw(
        pair(at + part * 4),
        pair(at + 16 + (chunk & 1) * 16 + part * 4),
        unit(at + 48));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    const uint upper = chunk & 1;
    const float d = 8.0 * BOOST * unpackHalf2x16(raw.info.w).x;
    [[unroll]] for (uint n = 0; n < 4; n++) {
        const uint i = upper * 8 + n * 2 + (part >> 1);
        const uint low = (raw.info[(i >> 2) & 1] >> ((i & 3) * 8 + (i >> 3) * 4)) & 15;
        const uint high = (raw.info.z >> ((i & 3) * 8 + (i >> 2) * 2)) & 3;
        const float16_t scale = float16_t(d * float(int(low | (high << 4)) - 32));
        [[unroll]] for (uint c = 0; c < 2; c++) {
            const uint v = ((raw.low[c] >> (2 * n)) & 0x03030303)
                | (((raw.high[c] >> (n + upper * 4)) & 0x01010101) << 2);
            quads[n * 2 + c] = scale * (halves((spread(v) >> 1) | ONES) - float16_t(1.5));
        }
    }
}
#define PLACE (i >> 1) * 8 + part * 2 + (i & 1)

#elif defined(KIND_q4k) || defined(KIND_q5k)
// Super-blocks of eight sub-blocks of 32. Two of them share 32 bytes, one has the low
// and the other the high nibbles. Q5_K has 32 bytes more, with the fifth bits of all.
#ifdef KIND_q4k
const uint ROW = 72;
const uint VALUES = 1;
#else
const uint ROW = 88;
const uint VALUES = 3;
#endif
struct Raw {
    uvec4 info;
    uvec4 v;
#ifdef KIND_q5k
    uvec4 fifth;
#endif
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = (start + (chunk >> 1) * ROW) >> 3;
    return Raw(
        B0[at],
        B0[at + VALUES + (chunk & 1) * 4 + part]
#ifdef KIND_q5k
        , B0[at + 1 + (part & 1)]
#endif
    );
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    [[unroll]] for (uint n = 0; n < 2; n++) {
        const uint j = (chunk & 1) * 4 + (part & 2) + n;
        // A 6-bit scale and minimum.
        const uvec4 info = raw.info >> ((j & 3) * 8);
        const uvec2 low = info.yz & 63;
        const uvec2 high = (uvec2(info.w, info.w >> 4) & 15) | ((info.yz >> 2) & 48);
        const vec2 sm = BOOST * unpackHalf2x16(raw.info.x) * vec2(j >= 4 ? high : low);
        const float16_t least = float16_t(-sm.y);
        [[unroll]] for (uint c = 0; c < 4; c++) {
            const uint v = (raw.v[c] >> (4 * n)) & 0x0f0f0f0f;
#ifdef KIND_q4k
            const f16vec4 q = nibbles(v);
            quads[n * 4 + c] = float16_t(16.0 * sm.x) * q + least;
#else
            const uint w = v | (((raw.fifth[c] >> j) & 0x01010101) << 4);
            const f16vec4 q = halves((spread(w) >> 3) | ONES) - float16_t(1.0);
            quads[n * 4 + c] = float16_t(32.0 * sm.x) * q + least;
#endif
        }
    }
}
#define PLACE (part >> 1) * 16 + (i >> 2) * 8 + (part & 1) * 4 + (i & 3)

#elif defined(KIND_q6k)
// 210-byte super-blocks. Of four segments, two have the low and two the high nibbles of
// 64 bytes, and all share 32 bytes with the other two bits.
const uint ROW = 105;
struct Raw {
    uvec4 v;
    uvec4 more;
    uvec2 scales;
    float d;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = start + (chunk >> 1) * ROW;
    const uint upper = chunk & 1;
    return Raw(
        unit(at + upper * 32 + part * 8),
        unit(at + 64 + upper * 16 + (part & 1) * 8),
        pair(at + 96 + upper * 4),
        half_float(at + 104));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    [[unroll]] for (uint n = 0; n < 2; n++) {
        const int sc = bitfieldExtract(int(raw.scales[n]), int(part) * 8, 8);
        const float16_t scale = float16_t(64.0 * BOOST * raw.d * float(sc));
        [[unroll]] for (uint c = 0; c < 4; c++) {
            const uint w = ((raw.v[c] >> (4 * n)) & 0x0f0f0f0f)
                | (((raw.more[c] >> (4 * n + (part & 2))) & 0x03030303) << 4);
            quads[n * 4 + c] = scale * (halves((spread(w) >> 4) | ONES) - float16_t(1.5));
        }
    }
}
#define PLACE (i >> 2) * 16 + part * 4 + (i & 3)

#elif defined(KIND_q8_0)
// 34-byte blocks (f16 scale, 32 x i8).
const uint ROW = 136;
struct Raw {
    uvec4 a;
    uvec4 b;
    float d;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = start + (chunk * 4 + part) * 17;
    return Raw(unit(at + 1), unit(at + 9), half_float(at));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    const float16_t scale = float16_t(256.0 * BOOST * raw.d);
    [[unroll]] for (uint k = 0; k < 4; k++) {
        quads[k] = scale * signed_bytes(raw.a[k]);
        quads[k + 4] = scale * signed_bytes(raw.b[k]);
    }
}

#elif defined(KIND_q2_0)
// 18-byte blocks of 64 weights (f16 scale, 2 bits each for -1, 0, 1 and 2).
const uint ROW = 36;
struct Raw {
    uvec2 v;
    float d;
};
Raw fetch(uint start, uint chunk, uint part) {
    const uint at = start + (chunk * 2 + (part >> 1)) * 9;
    return Raw(pair(at + 1 + (part & 1) * 4), half_float(at));
}
void decode(Raw raw, uint chunk, uint part, out f16vec4 quads[QUADS]) {
    const float16_t scale = float16_t(4.0 * BOOST * raw.d);
    [[unroll]] for (uint k = 0; k < 8; k++) {
        const uint v = raw.v[k >> 2] >> ((k & 3) * 8);
        const uvec2 bits = (uvec2(v << 8, v << 4) & 0x300) | (uvec2(v << 22, v << 18) & 0x3000000);
        quads[k] = scale * (halves(bits | ONES) - float16_t(1.25));
    }
}
#endif

#ifndef PLACE
#define PLACE part * 8 + i
#endif
uint place(uint i, uint part) {
    return PLACE;
}
