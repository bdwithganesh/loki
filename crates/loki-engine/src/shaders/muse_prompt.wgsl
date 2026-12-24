// Steps of the Muse-Glimmer layers for the tokens of a prompt, apart from the matrices
// and the attention. Every region of `act` holds `[token][vector][n]`; offsets and
// sizes count vec4s.

struct Params {
    a: u32,
    b: u32,
    out: u32,
    n: u32,
    // Vectors per token.
    vectors: u32,
    // Position of the first token.
    start: u32,
    // Rows of the cache.
    span: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> aux: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> kv: array<vec2<u32>>;

const LANES: u32 = 64u;

var<workgroup> red: array<f32, LANES>;

// What normalises the vector at `at`.
fn scale_of(lane: u32, at: u32) -> f32 {
    var sum = 0.0;
    for (var i: u32 = lane; i < p.n; i = i + LANES) {
        let v = act[at + i];
        sum += dot(v, v);
    }
    red[lane] = sum;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 2u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride] + red[lane + 2u * stride]
                + red[lane + 3u * stride];
        }
        workgroupBarrier();
    }
    return inverseSqrt(red[0] / f32(p.n * 4u) + p.eps);
}

// `out = normalised a * gains b`. Grid: (vectors, tokens).
@compute @workgroup_size(LANES)
fn norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let at = (wg.y * p.vectors + wg.x) * p.n;
    let scale = scale_of(lane, p.a + at);
    for (var i: u32 = lane; i < p.n; i = i + LANES) {
        act[p.out + at + i] = act[p.a + at + i] * scale * aux[p.b + i];
    }
}

// `out += normalised a * gains b`. Grid: (vectors, tokens).
@compute @workgroup_size(LANES)
fn add_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let at = (wg.y * p.vectors + wg.x) * p.n;
    let scale = scale_of(lane, p.a + at);
    for (var i: u32 = lane; i < p.n; i = i + LANES) {
        act[p.out + at + i] += act[p.a + at + i] * scale * aux[p.b + i];
    }
}

// Rotates the pairs of `a` by the position times the frequencies `b`.
// Grid: (vec4s per token / 64, tokens).
@compute @workgroup_size(LANES)
fn rope(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = wg.x * LANES + lane;
    if (i >= p.vectors * p.n) {
        return;
    }
    let d = i % p.n;
    let four = aux[p.b + d / 2u];
    let angle = f32(p.start + wg.y) * select(four.xy, four.zw, d % 2u == 1u);
    let cs = cos(angle);
    let sn = sin(angle);
    let at = p.a + wg.y * p.vectors * p.n + i;
    let v = act[at];
    let x = v.xz * cs - v.yw * sn;
    let y = v.xz * sn + v.yw * cs;
    act[at] = vec4<f32>(x.x, y.x, x.y, y.y);
}

fn halves(v: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}

// Keys `a` and values `b` of a position share a row. Grid: (n / 64, tokens).
@compute @workgroup_size(LANES)
fn store(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = wg.x * LANES + lane;
    if (i < p.n) {
        let row = (p.start + wg.y) % p.span * 2u * p.n;
        kv[row + i] = halves(act[p.a + wg.y * p.n + i]);
        kv[row + p.n + i] = halves(act[p.b + wg.y * p.n + i]);
    }
}

// `out = a * sigmoid(b)`. Grid: (n / 64, tokens).
@compute @workgroup_size(LANES)
fn sigmoid_gate(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = wg.x * LANES + lane;
    if (i < p.n) {
        let at = wg.y * p.n + i;
        act[p.out + at] = act[p.a + at] / (vec4<f32>(1.0) + exp(-act[p.b + at]));
    }
}

// `out = silu(a) * b`. Grid: (n / 64, tokens).
@compute @workgroup_size(LANES)
fn silu_gate(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = wg.x * LANES + lane;
    if (i < p.n) {
        let at = wg.y * p.n + i;
        let a = act[p.a + at];
        act[p.out + at] = a / (vec4<f32>(1.0) + exp(-a)) * act[p.b + at];
    }
}
