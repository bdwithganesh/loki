// Take rows with the queries, keys and values of a patch apart: for every head its patches one
// after the other, in the order of the attention pattern. All offsets count values.

struct Heads {
    patches: u32,
    /// Heads of the queries, and of the keys and of the values.
    queries: u32,
    kv: u32,
    dim: u32,
    /// Values of a row in `X`.
    step: u32,
    /// Where vectors begin in `W`, or NONE: a bias, and the weights of an RMS norm of heads.
    bias: u32,
    query_norm: u32,
    key_norm: u32,
    eps: f32,
    /// A head begins with `groups` groups of `2 * pairs` values, in which value `i` rotates
    /// with value `i + pairs`.
    groups: u32,
    pairs: u32,
    /// In `T`: the patch at every place, and the cosines of every patch, then the sines.
    order: u32,
    angles: u32,
};

const NONE: u32 = 0xffffffffu;
const LANES: u32 = 64u;

@group(0) @binding(0) var<uniform> P: Heads;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read> T: array<u32>;

var<workgroup> head: array<f32, 128>;

fn weight_of(norm: u32, d: u32) -> f32 {
    if (norm == NONE) {
        return 1.0;
    }
    return W[norm + d];
}

// Grid: (heads of queries, keys and values, places).
@compute @workgroup_size(LANES)
fn split(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let column = wg.x * P.dim;
    let origin = T[P.order + wg.y];
    for (var d: u32 = lane; d < P.dim; d = d + LANES) {
        var value = X[origin * P.step + column + d];
        if (P.bias != NONE) {
            value += W[P.bias + column + d];
        }
        head[d] = value;
    }
    workgroupBarrier();
    var norm = NONE;
    if (wg.x < P.queries) {
        norm = P.query_norm;
    } else if (wg.x < P.queries + P.kv) {
        norm = P.key_norm;
    }
    var scale = 1.0;
    if (norm != NONE) {
        var sum = 0.0;
        for (var d: u32 = 0u; d < P.dim; d = d + 1u) {
            sum += head[d] * head[d];
        }
        scale = inverseSqrt(sum / f32(P.dim) + P.eps);
    }
    let to = (wg.x * P.patches + wg.y) * P.dim;
    let angles = P.groups * P.pairs;
    for (var d: u32 = lane; d < P.dim; d = d + LANES) {
        var value = head[d] * weight_of(norm, d);
        if (wg.x < P.queries + P.kv && d < 2u * angles) {
            let i = d % (2u * P.pairs);
            let angle = d / (2u * P.pairs) * P.pairs + i % P.pairs;
            let at = P.angles + origin * angles + angle;
            let cosine = bitcast<f32>(T[at]);
            let sine = bitcast<f32>(T[at + P.patches * angles]);
            if (i < P.pairs) {
                let other = d + P.pairs;
                value = value * cosine - head[other] * weight_of(norm, other) * sine;
            } else {
                let other = d - P.pairs;
                value = value * cosine + head[other] * weight_of(norm, other) * sine;
            }
        }
        Y[to + d] = value * scale;
    }
}
