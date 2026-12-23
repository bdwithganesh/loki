// GLM-5.3-Flash (`glm5-next`) routed-expert projections, four rows per
// workgroup (see `quant_gemv4.wgsl` for the dense counterpart).
//
// Same bindings, parameters and results as `glm5_gemv.wgsl`, which keeps the
// one-row kernels for shapes this file does not cover: rows must be a multiple
// of 4, columns of 64, and activation offsets of 4.
//
// The Rust side prepends `quant_segments.wgsl` and instantiates the KIND section
// per expert weight type.

struct GemvParams {
    rows: u32,
    cols: u32,
    w_word_off: u32,
    x_off: u32,
    y_off: u32,
    clamp_bits: u32,
    w2_off: u32,
    rank_words: u32,
    x_rank_stride: u32,
    y_rank_stride: u32,
    head_words: u32,
    _p0: u32,
    _p1: vec4<u32>,
    _p2: vec4<u32>,
    _p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> P: GemvParams;
@group(0) @binding(1) var<storage, read_write> B0: array<u32>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> TABLES: array<u32>;

var<workgroup> red_a: array<vec4<f32>, 32>;
var<workgroup> red_b: array<vec4<f32>, 32>;

fn load_x(at: u32) {
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        xs[k] = X[at + k];
    }
    xsum_lo = dot(xs[0] + xs[1] + xs[2] + xs[3], vec4<f32>(1.0));
    xsum_hi = dot(xs[4] + xs[5] + xs[6] + xs[7], vec4<f32>(1.0));
}

fn reduce_a(lane: u32) {
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red_a[lane] = red_a[lane] + red_a[lane + stride];
        }
        workgroupBarrier();
    }
}

fn reduce_ab(lane: u32) {
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red_a[lane] = red_a[lane] + red_a[lane + stride];
            red_b[lane] = red_b[lane] + red_b[lane + stride];
        }
        workgroupBarrier();
    }
}

fn four_rows(group: u32) -> vec4<u32> {
    return vec4<u32>(group * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
}

// First IQ3_XXS grid word in `TABLES`.
const IQ3XXS_GRID: u32 = 32u;

fn u16_at(base: u32, off: u32) -> u32 {
    return (B0[base + (off >> 2u)] >> ((off & 2u) * 8u)) & 0xffffu;
}

// IQ3_XXS: 98-byte super-blocks. Every byte selects a grid entry of four
// magnitudes; the 32-bit word of each segment holds a 4-bit scale and four
// 7-bit sign masks whose eighth bit is their parity.
fn dot32_iq3_xxs(rb: u32, s: u32) -> f32 {
    let bo = (s >> 3u) * 98u;
    let j = s & 7u;
    let q = bo + 2u + j * 8u;
    let a = bo + 66u + j * 4u;
    let aux = u16_at(rb, a) | (u16_at(rb, a + 2u) << 16u);
    var acc: f32 = 0.0;
    for (var l: u32 = 0u; l < 4u; l = l + 1u) {
        let mask = (aux >> (7u * l)) & 127u;
        let signs = mask | ((countOneBits(mask) & 1u) << 7u);
        let pair = u16_at(rb, q + l * 2u);
        let g0 = TABLES[IQ3XXS_GRID + (pair & 255u)];
        let g1 = TABLES[IQ3XXS_GRID + (pair >> 8u)];
        acc = acc + dot(signed_bytes(g0, signs), xs[l * 2u])
            + dot(signed_bytes(g1, signs >> 4u), xs[l * 2u + 1u]);
    }
    // Magnitudes are scaled by 1 / 256 in `signed_bytes`.
    let d = unpack2x16float(u16_at(rb, bo)).x;
    return d * (0.5 + f32(aux >> 28u)) * 128.0 * acc;
}

// Bytes of `w` divided by 256, negated where the low four bits of `signs` are set.
fn signed_bytes(w: u32, signs: u32) -> vec4<f32> {
    let f = bitcast<vec4<f32>>(
        (vec4<u32>(w << 15u, w << 7u, w >> 1u, w >> 9u) & vec4<u32>(0x7f8000u)) | ONE)
        - vec4<f32>(1.0);
    let s = vec4<u32>(signs << 31u, signs << 30u, signs << 29u, signs << 28u)
        & vec4<u32>(0x80000000u);
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(f) ^ s);
}

fn row_words_iq3_xxs(cols: u32) -> u32 { return (cols >> 8u) * 98u / 4u; }

// ==== KIND kernels ====

// Gate and up projections with clamped SwiGLU, grid = (rows / 4, ranks).
@compute @workgroup_size(32)
fn experts_gate_up4_KIND(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let segs = P.cols >> 5u;
    let xb = P.x_off >> 2u;
    let gb = vec4<u32>(P.w_word_off + wg.y * P.rank_words)
        + four_rows(wg.x) * row_words_KIND(P.cols);
    let ub = gb + vec4<u32>(P.w2_off);
    var g = vec4<f32>(0.0);
    var u = vec4<f32>(0.0);
    for (var s: u32 = lane; s < segs; s = s + 32u) {
        load_x(xb + s * 8u);
        g = g + vec4<f32>(
            dot32_KIND(gb.x, s), dot32_KIND(gb.y, s),
            dot32_KIND(gb.z, s), dot32_KIND(gb.w, s));
        u = u + vec4<f32>(
            dot32_KIND(ub.x, s), dot32_KIND(ub.y, s),
            dot32_KIND(ub.z, s), dot32_KIND(ub.w, s));
    }
    red_a[lane] = g;
    red_b[lane] = u;
    reduce_ab(lane);
    if (lane == 0u) {
        var gate = red_a[0];
        var up = red_b[0];
        if (P.clamp_bits != 0u) {
            let limit = vec4<f32>(bitcast<f32>(P.clamp_bits));
            gate = min(gate, limit);
            up = clamp(up, -limit, limit);
        }
        Y[((P.y_off + wg.y * P.y_rank_stride) >> 2u) + wg.x] =
            gate / (vec4<f32>(1.0) + exp(-gate)) * up;
    }
}

// Down projection, grid = (rows / 4, ranks).
@compute @workgroup_size(32)
fn experts_down4_KIND(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let segs = P.cols >> 5u;
    let xb = (P.x_off + wg.y * P.x_rank_stride) >> 2u;
    let rb = vec4<u32>(P.w_word_off + wg.y * P.rank_words)
        + four_rows(wg.x) * row_words_KIND(P.cols);
    var sum = vec4<f32>(0.0);
    for (var s: u32 = lane; s < segs; s = s + 32u) {
        load_x(xb + s * 8u);
        sum = sum + vec4<f32>(
            dot32_KIND(rb.x, s), dot32_KIND(rb.y, s),
            dot32_KIND(rb.z, s), dot32_KIND(rb.w, s));
    }
    red_a[lane] = sum;
    reduce_a(lane);
    if (lane == 0u) {
        Y[((P.y_off + wg.y * P.y_rank_stride) >> 2u) + wg.x] = red_a[0];
    }
}
