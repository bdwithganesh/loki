// Dense matrices of Qwen4 (`qwen4exp`) times the vectors of many tokens.
//
// Like `gemm.wgsl`: a workgroup loads and decodes each weight once for 16 vectors, and
// stages the activations in workgroup memory once for all of its rows. `many.rs` adds
// constants that divide the work, and makes a kernel of the part after the marker for
// every kind of weights (KIND):
//
//   LANES   invocations.
//   BLOCKS  how many of them share four rows, each with a part of the columns.
//   QUADS   LANES / BLOCKS, groups of four rows.
//   WAVE    tokens for which the results of the blocks are added up at a time.
//
// The buffers and parameters are those of `qwen4_quant.wgsl`.

struct ManyParams {
    rows: u32,
    cols: u32,
    // First vec4 of the weights; first word if they are F32.
    weights: u32,
    // First words of the vectors.
    x: u32,
    y: u32,
    // 1: SiLU of the results times `factor`, 3: only for the first `epilogue_rows`.
    epilogue: u32,
    factor: f32,
    _p0: u32,
    _p1: u32,
    // Words between the vectors of two tokens.
    x_step: u32,
    y_step: u32,
    epilogue_rows: u32,
    // Vectors in all. A token has `inner` of them, so many words apart.
    vectors: u32,
    inner: u32,
    x_inner: u32,
    y_inner: u32,
    _p2: vec2<u32>,
    // First vec4 of the scales of packed Q8_0 weights.
    scales: u32,
    _p3: u32,
    _p4: vec4<u32>,
};

@group(0) @binding(0) var<uniform> P: ManyParams;
@group(0) @binding(1) var<storage, read_write> B0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

const TOKENS: u32 = 16u;

// Vec4s of columns that are staged at a time, and those of an invocation: some or a half
// of the segments of 32 columns that share a scale.
const STAGE: u32 = 32u;
const MINE: u32 = STAGE / BLOCKS;

// The staged vectors, later the sums of the blocks: how many invocations a GPU keeps
// running at a time depends on the workgroup memory that each of them takes.
var<workgroup> xs: array<vec4<f32>, 512>;  // STAGE * TOKENS

// Four Q8_0 weights / 256.
fn q8_values(v: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(
        (vec4<u32>(v << 15u, v << 7u, v >> 1u, v >> 9u) & vec4<u32>(0x7f8000u))
            ^ vec4<u32>(0x3fc00000u)) - vec4<f32>(1.5);
}

// Weights of four rows, a vector per column, in columns `4 c .. 4 c + 4`.
fn columns_q8(quad: u32, c: u32, scale: vec4<f32>) -> mat4x4<f32> {
    let v = B0[P.weights + quad * (P.cols >> 2u) + c];
    return mat4x4<f32>(
        q8_values(v.x) * scale, q8_values(v.y) * scale,
        q8_values(v.z) * scale, q8_values(v.w) * scale);
}

// 256 times the scales of four packed rows in segment `s`.
fn scale_q8(quad: u32, s: u32) -> vec4<f32> {
    let at = quad * (P.cols >> 5u) + s;
    let pair = B0[P.scales + (at >> 1u)];
    let half = select(pair.xy, pair.zw, (at & 1u) == 1u);
    return 256.0 * vec4<f32>(unpack2x16float(half.x), unpack2x16float(half.y));
}

fn row_bf16(row: u32, c: u32) -> vec4<f32> {
    let at = min(row, P.rows - 1u) * (P.cols >> 2u) + c;
    let v = B0[P.weights + (at >> 1u)];
    let half = select(v.xy, v.zw, (at & 1u) == 1u);
    return bitcast<vec4<f32>>(
        vec4<u32>(half.x << 16u, half.x, half.y << 16u, half.y) & vec4<u32>(0xffff0000u));
}
fn columns_bf16(quad: u32, c: u32, scale: vec4<f32>) -> mat4x4<f32> {
    return transpose(mat4x4<f32>(
        row_bf16(quad * 4u, c), row_bf16(quad * 4u + 1u, c),
        row_bf16(quad * 4u + 2u, c), row_bf16(quad * 4u + 3u, c)));
}
fn scale_bf16(quad: u32, s: u32) -> vec4<f32> {
    return vec4<f32>(1.0);
}

fn row_f32(row: u32, c: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(B0[((P.weights + min(row, P.rows - 1u) * P.cols) >> 2u) + c]);
}
fn columns_f32(quad: u32, c: u32, scale: vec4<f32>) -> mat4x4<f32> {
    return transpose(mat4x4<f32>(
        row_f32(quad * 4u, c), row_f32(quad * 4u + 1u, c),
        row_f32(quad * 4u + 2u, c), row_f32(quad * 4u + 3u, c)));
}
fn scale_f32(quad: u32, s: u32) -> vec4<f32> {
    return vec4<f32>(1.0);
}

fn finish(v: f32, row: u32) -> f32 {
    if (P.epilogue == 1u || (P.epilogue == 3u && row < P.epilogue_rows)) {
        let x = v * P.factor;
        return x / (1.0 + exp(-x));
    }
    return v;
}

// Four rows of the product with vector `v`.
fn store(v: u32, quad: u32, values: vec4<f32>) {
    if (v >= P.vectors) {
        return;
    }
    let to = P.y + v / P.inner * P.y_step + v % P.inner * P.y_inner;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
        let row = quad * 4u + r;
        if (row < P.rows) {
            Y[to + row] = finish(values[r], row);
        }
    }
}

// ==== product ====

// Grid: (vectors / 16, rows / (4 QUADS)).
@compute @workgroup_size(LANES)
fn many_KIND(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let block = lane / QUADS;
    let first = wg.x * TOKENS;
    let quad = wg.y * QUADS + lane % QUADS;
    // Invocations past the end repeat the last rows and store nothing.
    let q = min(quad, (P.rows - 1u) >> 2u);
    var starts: array<u32, TOKENS>;
    for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
        let v = min(first + t, P.vectors - 1u);
        starts[t] = (P.x + v / P.inner * P.x_step + v % P.inner * P.x_inner) >> 2u;
    }
    // The last columns may not fill the stage.
    let vecs = P.cols >> 2u;
    var sums: array<vec4<f32>, TOKENS>;
    for (var s: u32 = 0u; s < vecs; s = s + STAGE) {
        // Neighbours load neighbouring columns: a load then touches few cache lines.
        for (var i: u32 = lane; i < STAGE * TOKENS; i = i + LANES) {
            let c = i % STAGE;
            let t = i / STAGE;
            if (s + c < vecs) {
                xs[c * TOKENS + t] = X[starts[t] + s + c];
            }
        }
        workgroupBarrier();
        let mine = s + block * MINE;
        var scale = vec4<f32>(0.0);
        for (var j: u32 = 0u; j < MINE; j = j + 1u) {
            let c = mine + j;
            if (c < vecs) {
                if (j % 8u == 0u) {
                    scale = scale_KIND(q, c >> 3u);
                }
                let w = columns_KIND(q, c, scale);
                for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
                    let x = xs[(block * MINE + j) * TOKENS + t];
                    sums[t] = fma(w[3], x.wwww, fma(w[2], x.zzzz,
                        fma(w[1], x.yyyy, fma(w[0], x.xxxx, sums[t]))));
                }
            }
        }
        workgroupBarrier();
    }
    if (BLOCKS == 1u) {
        for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
            store(first + t, quad, sums[t]);
        }
        return;
    }
    for (var t: u32 = 0u; t < TOKENS; t = t + WAVE) {
        for (var i: u32 = 0u; i < WAVE; i = i + 1u) {
            xs[i * LANES + lane] = sums[t + i];
        }
        workgroupBarrier();
        // An invocation adds up the blocks for a token and four rows.
        let i = lane / QUADS;
        if (i < WAVE) {
            let at = i * LANES + lane % QUADS;
            var sum = xs[at];
            for (var b: u32 = 1u; b < BLOCKS; b = b + 1u) {
                sum = sum + xs[at + b * QUADS];
            }
            store(first + t + i, quad, sum);
        }
        workgroupBarrier();
    }
}
