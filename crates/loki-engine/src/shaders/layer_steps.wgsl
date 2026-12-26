// Steps of the layers of a dense model for one or many tokens, apart from the matrices and
// the attention. A region of `act` has `vectors` of `n` for every token, and those of the
// next token `step` further on; all of these count vec4s.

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
    a_step: u32,
    b_step: u32,
    out_step: u32,
    // Largest logit, or 0.
    cap: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> aux: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> kv: array<vec2<u32>>;
// Word view of the same cache binding, for the int8 store.
@group(0) @binding(4) var<storage, read_write> kv_words: array<u32>;

const LANES: u32 = 64u;
// Of the kernels that normalise. Every layer waits four times for one of them.
const NORM_LANES: u32 = 256u;

var<workgroup> red: array<f32, NORM_LANES>;

// What normalises the vector at `at`.
fn scale_of(lane: u32, at: u32) -> f32 {
    var sum = 0.0;
    for (var i: u32 = lane; i < p.n; i = i + NORM_LANES) {
        let v = act[at + i];
        sum += dot(v, v);
    }
    red[lane] = sum;
    workgroupBarrier();
    for (var stride: u32 = 64u; stride > 0u; stride = stride >> 2u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride] + red[lane + 2u * stride]
                + red[lane + 3u * stride];
        }
        workgroupBarrier();
    }
    return inverseSqrt(red[0] / f32(p.n * 4u) + p.eps);
}

// `out = normalised a * gains b`. Grid: (vectors, tokens).
@compute @workgroup_size(NORM_LANES)
fn norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let a = p.a + wg.y * p.a_step + wg.x * p.n;
    let out = p.out + wg.y * p.out_step + wg.x * p.n;
    let scale = scale_of(lane, a);
    for (var i: u32 = lane; i < p.n; i = i + NORM_LANES) {
        act[out + i] = act[a + i] * scale * aux[p.b + i];
    }
}

// `out += normalised a * gains b`. Grid: (vectors, tokens).
@compute @workgroup_size(NORM_LANES)
fn add_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let a = p.a + wg.y * p.a_step + wg.x * p.n;
    let out = p.out + wg.y * p.out_step + wg.x * p.n;
    let scale = scale_of(lane, a);
    for (var i: u32 = lane; i < p.n; i = i + NORM_LANES) {
        act[out + i] += act[a + i] * scale * aux[p.b + i];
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
    let at = p.a + wg.y * p.a_step + i;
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
        kv[row + i] = halves(act[p.a + wg.y * p.a_step + i]);
        kv[row + p.n + i] = halves(act[p.b + wg.y * p.b_step + i]);
    }
}

// Packed int8 keys and values of one position and head, with one f32 absmax scale
// per head: row = K (p.n words), V (p.n words), then p.n / p.vectors K scales and as
// many V scales. `p.vectors` is the vec4s (and words) of a head; `p.a`/`p.b` are
// `(token, head)` grids; `p.span` is the ring/table rows. Grid: (heads, tokens).
@compute @workgroup_size(LANES)
fn store_i8(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let head = wg.x;
    let hd4 = p.vectors;
    let heads = p.n / hd4;
    if (head >= heads) {
        return;
    }
    let token = wg.y;
    let slot = (p.start + token) % p.span;
    let row_words = 2u * p.n + 2u * heads;
    let row = slot * row_words;
    let k_at = p.a + token * p.a_step + head * hd4;
    let v_at = p.b + token * p.b_step + head * hd4;
    var kmax: f32 = 0.0;
    var vmax: f32 = 0.0;
    for (var d: u32 = lane; d < hd4; d = d + LANES) {
        let k = abs(act[k_at + d]);
        let v = abs(act[v_at + d]);
        kmax = max(kmax, max(max(k.x, k.y), max(k.z, k.w)));
        vmax = max(vmax, max(max(v.x, v.y), max(v.z, v.w)));
    }
    red[lane] = kmax;
    workgroupBarrier();
    for (var stride: u32 = LANES / 2u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red[lane] = max(red[lane], red[lane + stride]);
        }
        workgroupBarrier();
    }
    let kamax = red[0];
    red[lane] = vmax;
    workgroupBarrier();
    for (var stride: u32 = LANES / 2u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red[lane] = max(red[lane], red[lane + stride]);
        }
        workgroupBarrier();
    }
    let vamax = red[0];
    var kscale: f32 = 0.0;
    var kinv: f32 = 0.0;
    if (kamax > 1.0e-30 && kamax < 3.0e38) {
        kscale = kamax;
        kinv = 1.0 / kamax;
    }
    var vscale: f32 = 0.0;
    var vinv: f32 = 0.0;
    if (vamax > 1.0e-30 && vamax < 3.0e38) {
        vscale = vamax;
        vinv = 1.0 / vamax;
    }
    if (lane == 0u) {
        let scale_at = row + 2u * p.n;
        kv_words[scale_at + head] = bitcast<u32>(kscale);
        kv_words[scale_at + heads + head] = bitcast<u32>(vscale);
    }
    for (var d: u32 = lane; d < hd4; d = d + LANES) {
        kv_words[row + head * hd4 + d] = pack4x8snorm(act[k_at + d] * kinv);
        kv_words[row + p.n + head * hd4 + d] = pack4x8snorm(act[v_at + d] * vinv);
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
        let gate = act[p.b + wg.y * p.b_step + i];
        act[p.out + wg.y * p.out_step + i] =
            act[p.a + wg.y * p.a_step + i] / (vec4<f32>(1.0) + exp(-gate));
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
        let a = act[p.a + wg.y * p.a_step + i];
        act[p.out + wg.y * p.out_step + i] =
            a / (vec4<f32>(1.0) + exp(-a)) * act[p.b + wg.y * p.b_step + i];
    }
}

// Scales the logits `a` by `eps` and bends them to stay below `cap`.
// Grid: (n / 64, tokens).
@compute @workgroup_size(LANES)
fn bend(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = wg.x * LANES + lane;
    if (i < p.n) {
        let at = p.a + wg.y * p.a_step + i;
        let v = act[at] * p.eps;
        if (p.cap > 0.0) {
            act[at] = p.cap * tanh(v / p.cap);
        } else {
            act[at] = v;
        }
    }
}

// `out = a`, into the buffer at `kv`. Grid: (n / 64, tokens).
@compute @workgroup_size(LANES)
fn save(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = wg.x * LANES + lane;
    if (i < p.n) {
        let v = bitcast<vec4<u32>>(act[p.a + wg.y * p.a_step + i]);
        let at = (p.out + wg.y * p.out_step + i) * 2u;
        kv[at] = v.xy;
        kv[at + 1u] = v.zw;
    }
}

// Sums of the vector `a` of a token and those of the tokens before it, as many as there
// are `vectors`, each value with a weight of its own. Its first part is constant and
// begins at vec4 `start` of `aux`; the second, `b`, is the same for 4 `span` values.
fn convolved(token: u32, i: u32) -> vec4<f32> {
    let groups = p.n / p.span;
    var sum = vec4<f32>(0.0);
    for (var back: u32 = 0u; back < min(p.vectors, token + 1u); back = back + 1u) {
        let group = back * groups + i / p.span;
        let dynamic = act[p.b + token * p.b_step + group / 4u][group % 4u];
        let weights = aux[p.start + back * p.n + i] + dynamic;
        sum += weights * act[p.a + (token - back) * p.a_step + i];
    }
    return sum;
}

// `out = convolved a`. Grid: (n / 64, tokens).
@compute @workgroup_size(LANES)
fn convolve(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = wg.x * LANES + lane;
    if (i < p.n) {
        act[p.out + wg.y * p.out_step + i] = convolved(wg.y, i);
    }
}

// `out += convolved a`. Grid: (n / 64, tokens).
@compute @workgroup_size(LANES)
fn add_convolved(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = wg.x * LANES + lane;
    if (i < p.n) {
        act[p.out + wg.y * p.out_step + i] += convolved(wg.y, i);
    }
}
