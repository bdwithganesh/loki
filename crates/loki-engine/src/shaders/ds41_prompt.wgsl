// DeepSeek-V4.1-Flash: the tokens of a prompt batch, side by side.
//
// The Rust side puts these constants in front (`4`: counted in vec4s):
// H4, HC            hidden size, residual streams of a token
// HEADS, HD4        attention heads and their size
// R4                rotated values at the end of a head
// IH, ID4           heads of the indexer and their size
// WINDOW            positions that every query sees
// TOP               compressed rows that a query sees at most
// BLOCK, BLOCKS     rows per candidate block, and blocks to choose rows from
// STACK, MIX, TURNS places in `K`: residual streams; per token the mixing weights
//                   of the attention and of the experts; sines and cosines
// SHARED            place in `K` of the results of the shared experts
//
// `K` holds what all tokens of the chunk keep from layer to layer, `A` what a batch
// needs within a layer. Offsets count vec4s, those in `W` and `L` single values.
//
// Variables in loops have an initial value, because the compiler sets the implied
// zeros only once.

struct Params {
    // Token of the chunk that the batch starts with, and its position.
    first: u32,
    position: u32,
    x: u32,
    y: u32,
    // Size and number of the heads of a row.
    len: u32,
    heads: u32,
    weights: u32,
    mode: u32,
    ratio: u32,
    turns: u32,
    // First token of the batch that this dispatch handles.
    token: u32,
    scores: u32,
    width: u32,
    list: u32,
    keep: u32,
    blocks: u32,
    scale: f32,
    eps: f32,
    iterations: u32,
    base: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> K: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> A: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> S: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> W: array<f32>;
// Compressed rows or keys of the indexer of one layer.
@group(0) @binding(5) var<storage, read_write> C: array<vec4<f32>>;
// Inputs or summed results of the experts, for all tokens of the chunk.
@group(0) @binding(6) var<storage, read_write> E: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> L: array<u32>;

const LANES: u32 = 64u;
const LOWEST: f32 = -1e30;
// Vec4s of the mixing weights: before a block, after it, and between the streams.
const MIX_VEC4S: u32 = 6u;

var<workgroup> red: array<vec4<f32>, LANES>;

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn weights4(at: u32) -> vec4<f32> {
    return vec4<f32>(W[at], W[at + 1u], W[at + 2u], W[at + 3u]);
}

// Sum of the values of all lanes.
fn total(lane: u32, value: vec4<f32>) -> vec4<f32> {
    red[lane] = value;
    workgroupBarrier();
    for (var stride: u32 = LANES / 2u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride];
        }
        workgroupBarrier();
    }
    let sum = red[0];
    workgroupBarrier();
    return sum;
}

// ---- Residual streams ----

// Start with the embeddings, in `E`, in every stream. Grid: tokens.
@compute @workgroup_size(LANES)
fn expand(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let token = P.first + wg.x;
    for (var i: u32 = lane; i < HC * H4; i = i + LANES) {
        K[STACK + token * HC * H4 + i] = E[token * H4 + i % H4];
    }
    if (lane == 0u) {
        K[P.y + token * MIX_VEC4S] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    }
}

// Mixing weights from their projection at `x`: scaled, activated, and those
// between the streams balanced so that rows and columns add up to one.
// Grid: tokens.
@compute @workgroup_size(LANES)
fn mixes(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let token = P.first + wg.x;
    var square = 0.0;
    for (var i: u32 = lane; i < HC * H4; i = i + LANES) {
        let value = K[STACK + token * HC * H4 + i];
        square += dot(value, value);
    }
    let norm = 1.0 / sqrt(total(lane, vec4<f32>(square)).x / f32(HC * H4 * 4u) + P.eps);
    if (lane != 0u) {
        return;
    }
    let tiny = P.scale;
    let source = (P.x + wg.x * P.len) * 4u;
    var before = vec4<f32>(0.0);
    var after = vec4<f32>(0.0);
    // `columns[k][s]`: how much of stream `s` goes to stream `k`.
    var columns = array<vec4<f32>, 4>();
    for (var s: u32 = 0u; s < HC; s = s + 1u) {
        let b = source + s;
        before[s] = sigmoid(A[b / 4u][b % 4u] * norm * W[P.weights] + W[P.base + s]) + tiny;
        let a = b + HC;
        after[s] = 2.0
            * sigmoid(A[a / 4u][a % 4u] * norm * W[P.weights + 1u] + W[P.base + HC + s]);
        var row = vec4<f32>(0.0);
        var most = -3.4028234e38;
        for (var k: u32 = 0u; k < HC; k = k + 1u) {
            let i = (2u + s) * HC + k;
            let at = source + i;
            row[k] = A[at / 4u][at % 4u] * norm * W[P.weights + 2u] + W[P.base + i];
            most = max(most, row[k]);
        }
        var sum = 0.0;
        for (var k: u32 = 0u; k < HC; k = k + 1u) {
            row[k] = exp(row[k] - most);
            sum += row[k];
        }
        for (var k: u32 = 0u; k < HC; k = k + 1u) {
            columns[k][s] = row[k] / sum + tiny;
        }
    }
    let ones = vec4<f32>(1.0);
    for (var i: u32 = 0u; i < max(P.iterations, 1u); i = i + 1u) {
        if (i > 0u) {
            let rows = vec4<f32>(tiny) + columns[0] + columns[1] + columns[2] + columns[3];
            for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                columns[k] = columns[k] / rows;
            }
        }
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            columns[k] = columns[k] / (tiny + dot(columns[k], ones));
        }
    }
    let to = P.y + token * MIX_VEC4S;
    K[to] = before;
    K[to + 1u] = after;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        K[to + 2u + k] = columns[k];
    }
}

fn mixed_streams(at: u32, weights: vec4<f32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var s: u32 = 0u; s < HC; s = s + 1u) {
        sum += weights[s] * K[at + s * H4];
    }
    return sum;
}

// Weighted sum of the streams, normalized. With `mode` 1 the result goes to `E`.
// Grid: tokens.
@compute @workgroup_size(LANES)
fn pre_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let token = P.first + wg.x;
    let stack = STACK + token * HC * H4;
    let weights = K[P.x + token * MIX_VEC4S];
    var square = 0.0;
    for (var i: u32 = lane; i < H4; i = i + LANES) {
        let value = mixed_streams(stack + i, weights);
        square += dot(value, value);
    }
    let norm = 1.0 / sqrt(total(lane, vec4<f32>(square)).x / f32(H4 * 4u) + P.eps);
    for (var i: u32 = lane; i < H4; i = i + LANES) {
        let value =
            weights4(P.weights + i * 4u) * mixed_streams(stack + i, weights) * norm;
        if (P.mode == 1u) {
            E[token * H4 + i] = value;
        } else {
            A[P.y + wg.x * H4 + i] = value;
        }
    }
}

// Mix the streams and add the result of a block: the vectors at `x`, or with
// `mode` 1 those of the shared and of the routed experts. Grid: tokens.
@compute @workgroup_size(LANES)
fn post(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let token = P.first + wg.x;
    let mix = P.y + token * MIX_VEC4S;
    let after = K[mix + 1u];
    for (var i: u32 = lane; i < H4; i = i + LANES) {
        var result: vec4<f32> = vec4<f32>(0.0);
        if (P.mode == 1u) {
            result = K[SHARED + token * H4 + i] + E[token * H4 + i];
        } else {
            result = A[P.x + wg.x * H4 + i];
        }
        let stack = STACK + token * HC * H4 + i;
        var mixed = array<vec4<f32>, HC>();
        for (var s: u32 = 0u; s < HC; s = s + 1u) {
            mixed[s] = after[s] * result + mixed_streams(stack, K[mix + 2u + s]);
        }
        for (var s: u32 = 0u; s < HC; s = s + 1u) {
            K[stack + s * H4] = mixed[s];
        }
    }
}

// Inject n-gram embeddings into a stream, as far as they fit to it. A projection
// has a key for every stream and then the value. Grid: (streams, tokens).
@compute @workgroup_size(LANES)
fn engram_gate(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let stream = STACK + ((P.first + wg.y) * HC + wg.x) * H4;
    let projection = P.x + wg.y * (HC + 1u) * H4;
    let key = projection + wg.x * H4;
    var sums = vec4<f32>(0.0);
    for (var i: u32 = lane; i < H4; i = i + LANES) {
        let h = K[stream + i];
        let k = A[key + i];
        let gate = weights4(P.weights + (wg.x * H4 + i) * 4u);
        sums += vec4<f32>(dot(h, h), dot(k, k), dot(h * gate, k), 0.0);
    }
    sums = total(lane, sums);
    let mean = 1.0 / f32(H4 * 4u);
    let match_ = sums.z / sqrt(sums.x * mean + P.eps) / sqrt(sums.y * mean + P.eps) * P.scale;
    let size = sqrt(max(abs(match_), 1e-6));
    let open = sigmoid(select(size, -size, match_ < 0.0));
    for (var i: u32 = lane; i < H4; i = i + LANES) {
        K[stream + i] += open * A[projection + HC * H4 + i];
    }
}

// ---- Rows of `A`, `heads` times `len` vec4s each ----

// Grid: rows.
@compute @workgroup_size(LANES)
fn norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = P.x + wg.x * P.len;
    var square = 0.0;
    for (var i: u32 = lane; i < P.len; i = i + LANES) {
        square += dot(A[row + i], A[row + i]);
    }
    let scale = 1.0 / sqrt(total(lane, vec4<f32>(square)).x / f32(P.len * 4u) + P.eps);
    for (var i: u32 = lane; i < P.len; i = i + LANES) {
        A[row + i] = weights4(P.weights + i * 4u) * A[row + i] * scale;
    }
}

// Rotate the ends of the heads by the position, or back with `mode` 1. Row `i`
// takes the angles `turns + i * ratio`. Grid: rows.
@compute @workgroup_size(LANES)
fn rope(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = P.x + wg.x * P.heads * P.len;
    let turns = TURNS + (P.turns + wg.x * P.ratio) * R4;
    let direction = select(1.0, -1.0, P.mode == 1u);
    for (var i: u32 = lane; i < P.heads * R4; i = i + LANES) {
        let at = row + i / R4 * P.len + P.len - R4 + i % R4;
        // Sine and cosine of two pairs.
        let turn = K[turns + i % R4];
        let v = A[at];
        A[at] = v * turn.yyww + vec4<f32>(-v.y, v.x, -v.w, v.z) * turn.xxzz * direction;
    }
}

fn exponent(x: vec4<f32>) -> vec4<i32> {
    return vec4<i32>((bitcast<vec4<u32>>(x) >> vec4<u32>(23u)) & vec4<u32>(255u))
        - vec4<i32>(127);
}

fn power_of_two(e: vec4<i32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(e + vec4<i32>(127)) << vec4<u32>(23u));
}

// Nearest value of the 8 bit format E4M3, at most 448.
fn e4m3(x: vec4<f32>) -> vec4<f32> {
    let v = clamp(x, vec4<f32>(-448.0), vec4<f32>(448.0));
    let step = power_of_two(max(exponent(v), vec4<i32>(-6)) - vec4<i32>(3));
    return round(v / step) * step;
}

// Nearest value of the 4 bit format E2M1, at most 6.
fn e2m1(x: vec4<f32>) -> vec4<f32> {
    let v = clamp(x, vec4<f32>(-6.0), vec4<f32>(6.0));
    let step = power_of_two(max(exponent(v), vec4<i32>(0)) - vec4<i32>(1));
    return round(v / step) * step;
}

fn next_power_of_two(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    return bitcast<f32>(((bits + 0x007fffffu) >> 23u) << 23u);
}

// Round rows of `len` vec4s as the model does for its cache.
// `mode` 0: E4M3, 1: E2M1, both in groups of 32 values whose scale is a power of
// two; 2: E2M1 in groups of 16 with a scale in E4M3. Grid: rows.
@compute @workgroup_size(LANES)
fn quantize(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let size = select(8u, 4u, P.mode == 2u);
    for (var group: u32 = lane; group < P.len / size; group = group + LANES) {
        let at = P.x + wg.x * P.len + group * size;
        var most = 0.0;
        for (var i: u32 = 0u; i < size; i = i + 1u) {
            let v = abs(A[at + i]);
            most = max(most, max(max(v.x, v.y), max(v.z, v.w)));
        }
        var scale = 0.0;
        if (P.mode == 0u) {
            scale = next_power_of_two(max(most, 1e-4) * (1.0 / 448.0));
        } else if (P.mode == 1u) {
            scale = next_power_of_two(max(most, 6.0 * 1.1754944e-38) * (1.0 / 6.0));
        } else {
            scale = e4m3(vec4<f32>(max(most, 6.0 / 512.0) / 6.0)).x;
        }
        for (var i: u32 = 0u; i < size; i = i + 1u) {
            let v = A[at + i] / scale;
            if (P.mode == 0u) {
                A[at + i] = e4m3(v) * scale;
            } else {
                A[at + i] = e2m1(v) * scale;
            }
        }
    }
}

// Copy rows from the ring of `keep` rows at `list` in `S`, or to it with `mode` 1.
// The first row belongs to `position`, which may lie before the text. Grid: rows.
@compute @workgroup_size(LANES)
fn ring(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let position = bitcast<i32>(P.position) + i32(wg.x);
    if (position < 0) {
        return;
    }
    let slot = P.list + u32(position) % P.keep * P.len;
    let row = P.x + wg.x * P.len;
    for (var i: u32 = lane; i < P.len; i = i + LANES) {
        if (P.mode == 1u) {
            S[slot + i] = A[row + i];
        } else {
            A[row + i] = S[slot + i];
        }
    }
}

// Add rows to a cache. Grid: rows.
@compute @workgroup_size(LANES)
fn append(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    for (var i: u32 = lane; i < P.len; i = i + LANES) {
        C[(P.position + wg.x) * P.len + i] = A[P.x + wg.x * P.len + i];
    }
}

// Condense groups of `ratio` rows at `x` with the weights at `scores`, value by
// value. Grid: groups.
@compute @workgroup_size(LANES)
fn pool(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let source = (P.list + wg.x * P.ratio) * P.len;
    for (var i: u32 = lane; i < P.len; i = i + LANES) {
        var most = A[P.scores + source + i];
        for (var s: u32 = 1u; s < P.ratio; s = s + 1u) {
            most = max(most, A[P.scores + source + s * P.len + i]);
        }
        var sum = vec4<f32>(0.0);
        var result = vec4<f32>(0.0);
        for (var s: u32 = 0u; s < P.ratio; s = s + 1u) {
            let weight = exp(A[P.scores + source + s * P.len + i] - most);
            sum += weight;
            result += weight * A[P.x + source + s * P.len + i];
        }
        A[P.y + wg.x * P.len + i] = result / sum;
    }
}

// Gates at `x` times values at `y`, both limited. Grid: rows.
@compute @workgroup_size(LANES)
fn activate(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let limit = vec4<f32>(P.scale);
    for (var i: u32 = lane; i < P.len; i = i + LANES) {
        let gate = min(A[P.x + wg.x * P.len + i], limit);
        let value = clamp(A[P.y + wg.x * P.len + i], -limit, limit);
        A[P.x + wg.x * P.len + i] = gate / (vec4<f32>(1.0) + exp(-gate)) * value;
    }
}

// ---- Choice of the compressed rows ----
//
// `mode` 0: a token chooses among all rows up to its own; 1: among those of the
// blocks in its list; 2: it chooses the blocks.

fn visible(t: u32) -> u32 {
    return (P.position + t + 1u) / P.ratio;
}

fn choices(t: u32) -> u32 {
    let rows = visible(t);
    let blocks = (rows + BLOCK - 1u) / BLOCK;
    if (P.mode == 2u) {
        return blocks;
    }
    if (P.mode == 1u) {
        // The newest block, the only one that may be incomplete, is always listed.
        return rows - (blocks - min(blocks, BLOCKS)) * BLOCK;
    }
    return rows;
}

fn chosen(t: u32, choice: u32) -> u32 {
    if (P.mode == 1u) {
        let block = L[P.blocks + (P.first + t) * BLOCKS + choice / BLOCK];
        return block * BLOCK + choice % BLOCK;
    }
    return choice;
}

// How well rows fit to the query at `x`, weighted by head with the values at `y`.
// Grid: (rows / 64, tokens).
@compute @workgroup_size(LANES)
fn score(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let t = P.token + wg.y;
    let choice = wg.x * LANES + lane;
    if (choice >= choices(t)) {
        return;
    }
    let row = chosen(t, choice) * ID4;
    var key: array<vec4<f32>, ID4>;
    for (var i: u32 = 0u; i < ID4; i = i + 1u) {
        key[i] = C[row + i];
    }
    var sum = 0.0;
    for (var h: u32 = 0u; h < IH; h = h + 1u) {
        let query = P.x + (t * IH + h) * ID4;
        var product = 0.0;
        for (var i: u32 = 0u; i < ID4; i = i + 1u) {
            product += dot(A[query + i], key[i]);
        }
        let weight = A[P.y + t * ((IH + 3u) / 4u) + h / 4u][h % 4u];
        sum += max(product, 0.0) * weight * P.scale;
    }
    L[P.scores + wg.y * P.width + choice] = bitcast<u32>(sum);
}

// Best score of every block, with the newest block in front of all others.
// Grid: (blocks / 64, tokens).
@compute @workgroup_size(LANES)
fn block_best(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let rows = visible(P.token + wg.y);
    let block = wg.x * LANES + lane;
    if (block * BLOCK >= rows) {
        return;
    }
    let source = P.scores + wg.y * P.width;
    var best = -3.4028234e38;
    for (var r: u32 = block * BLOCK; r < min(rows, (block + 1u) * BLOCK); r = r + 1u) {
        best = max(best, bitcast<f32>(L[source + r]));
    }
    if ((block + 1u) * BLOCK >= rows) {
        best = 3.4028234e38;
    }
    L[P.list + wg.y * P.keep + block] = bitcast<u32>(best);
}

const SORTERS: u32 = 256u;
var<workgroup> digits: array<atomic<u32>, 256>;
var<workgroup> counts: array<vec2<u32>, SORTERS>;
var<workgroup> found: u32;
var<workgroup> rest: u32;

// Unsigned integers in the order of the scores.
fn sort_key(score: u32) -> u32 {
    return score ^ select(0x80000000u, 0xffffffffu, (score >> 31u) != 0u);
}

// The `keep` best choices of a token in ascending order; of equal ones the first.
// Grid: tokens.
@compute @workgroup_size(SORTERS)
fn select_top(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let t = P.token + wg.x;
    let n = choices(t);
    let source = P.scores + wg.x * P.width;
    let to = P.list + (P.first + t) * P.keep;
    if (n <= P.keep) {
        for (var i: u32 = lane; i < n; i = i + SORTERS) {
            L[to + i] = chosen(t, i);
        }
        return;
    }
    // The score of the last one, digit by digit. `rest` is its rank among those
    // that begin with the digits found.
    if (lane == 0u) {
        rest = P.keep;
        found = 0u;
    }
    workgroupBarrier();
    for (var round: u32 = 0u; round < 4u; round = round + 1u) {
        let shift = 24u - 8u * round;
        let prefix = found;
        atomicStore(&digits[lane], 0u);
        workgroupBarrier();
        for (var i: u32 = lane; i < n; i = i + SORTERS) {
            let key = sort_key(L[source + i]) >> shift;
            if (round == 0u || (key >> 8u) == prefix) {
                atomicAdd(&digits[key & 255u], 1u);
            }
        }
        workgroupBarrier();
        if (lane == 0u) {
            var digit = 255u;
            loop {
                let count = atomicLoad(&digits[digit]);
                if (count >= rest || digit == 0u) {
                    break;
                }
                rest -= count;
                digit -= 1u;
            }
            found = (prefix << 8u) | digit;
        }
        workgroupBarrier();
    }
    let last = found;
    let equal = rest;
    let share = (n + SORTERS - 1u) / SORTERS;
    let begin = lane * share;
    let end = min(begin + share, n);
    var mine = vec2<u32>(0u);
    for (var i: u32 = begin; i < end; i = i + 1u) {
        let key = sort_key(L[source + i]);
        mine += vec2<u32>(u32(key > last), u32(key == last));
    }
    counts[lane] = mine;
    workgroupBarrier();
    if (lane == 0u) {
        var sum = vec2<u32>(0u);
        for (var i: u32 = 0u; i < SORTERS; i = i + 1u) {
            let count = counts[i];
            counts[i] = sum;
            sum += count;
        }
    }
    workgroupBarrier();
    // Better and equal ones before the choice at hand.
    var seen = counts[lane];
    for (var i: u32 = begin; i < end; i = i + 1u) {
        let key = sort_key(L[source + i]);
        if (key > last) {
            L[to + seen.x + min(seen.y, equal)] = chosen(t, i);
            seen.x += 1u;
        } else if (key == last) {
            if (seen.y < equal) {
                L[to + seen.x + seen.y] = chosen(t, i);
            }
            seen.y += 1u;
        }
    }
}

// ---- Attention ----

const GROUP: u32 = 16u;
const QUADS: u32 = 4u;
// Vec4s of a head that a lane computes.
const DIMS: u32 = (HD4 + LANES - 1u) / LANES;
const SUMS: u32 = GROUP * DIMS;

// Weights per position of a span, for four heads each.
var<workgroup> grid: array<vec4<f32>, 256>;
var<workgroup> top: array<vec4<f32>, QUADS>;
var<workgroup> decay: array<vec4<f32>, QUADS>;
var<workgroup> weight_sums: array<vec4<f32>, QUADS>;

// All heads share the rows, which are keys and values at once: the last positions
// at `blocks` in `A`, and the chosen compressed rows in `C`. The softmax runs along
// with spans of 64 rows: whenever a larger score turns up, the sums so far shrink
// to match. Grid: (heads / 16, tokens).
@compute @workgroup_size(LANES)
fn attend(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let t = wg.y;
    let queries = P.x + (t * HEADS + wg.x * GROUP) * HD4;
    let heads = min(GROUP, HEADS - wg.x * GROUP);
    let near = min(P.position + t + 1u, WINDOW);
    let near_rows = P.weights + (WINDOW + t - near) * HD4;
    var far = 0u;
    if (P.keep > 0u) {
        far = min(P.keep, choices(t));
    }
    let list = P.list + (P.first + t) * P.keep;
    if (lane < QUADS) {
        top[lane] = vec4<f32>(LOWEST);
        weight_sums[lane] = vec4<f32>(0.0);
    }
    var sum = array<vec4<f32>, SUMS>();
    let near_spans = (near + LANES - 1u) / LANES;
    let spans = near_spans + (far + LANES - 1u) / LANES;
    for (var s: u32 = 0u; s < spans; s = s + 1u) {
        workgroupBarrier();
        let is_near = s < near_spans;
        let first = select(s - near_spans, s, is_near) * LANES;
        let count = min(LANES, select(far, near, is_near) - first);
        var score = array<vec4<f32>, QUADS>();
        if (lane < count) {
            var row = near_rows + (first + lane) * HD4;
            if (!is_near) {
                row = L[list + first + lane] * HD4;
            }
            for (var d: u32 = 0u; d < HD4; d = d + 1u) {
                var key: vec4<f32> = vec4<f32>(0.0);
                if (is_near) {
                    key = A[row + d];
                } else {
                    key = C[row + d];
                }
                for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                    let at = queries + q * 4u * HD4 + d;
                    score[q] += vec4<f32>(
                        dot(A[at], key), dot(A[at + HD4], key),
                        dot(A[at + 2u * HD4], key), dot(A[at + 3u * HD4], key));
                }
            }
        }
        for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
            grid[q * LANES + lane] =
                select(vec4<f32>(LOWEST), score[q] * P.scale, lane < count);
        }
        workgroupBarrier();
        // Sixteen lanes per four heads, then one.
        let column = lane / 16u * LANES + lane % 16u;
        red[lane] = max(max(grid[column], grid[column + 16u]),
            max(grid[column + 32u], grid[column + 48u]));
        workgroupBarrier();
        if (lane < QUADS) {
            var most = top[lane];
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                most = max(most, red[lane * 16u + i]);
            }
            decay[lane] = exp(top[lane] - most);
            top[lane] = most;
        }
        workgroupBarrier();
        for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
            grid[q * LANES + lane] = exp(grid[q * LANES + lane] - top[q]);
        }
        workgroupBarrier();
        var weighted = array<vec4<f32>, SUMS>();
        for (var p: u32 = 0u; p < count; p = p + 1u) {
            var row = near_rows + (first + p) * HD4;
            if (!is_near) {
                row = L[list + first + p] * HD4;
            }
            for (var i: u32 = 0u; i < DIMS; i = i + 1u) {
                let d = i * LANES + lane;
                if (d >= HD4) {
                    break;
                }
                var value: vec4<f32> = vec4<f32>(0.0);
                if (is_near) {
                    value = A[row + d];
                } else {
                    value = C[row + d];
                }
                for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                    let weight = grid[q * LANES + p];
                    let to = (i * QUADS + q) * 4u;
                    weighted[to] += weight.x * value;
                    weighted[to + 1u] += weight.y * value;
                    weighted[to + 2u] += weight.z * value;
                    weighted[to + 3u] += weight.w * value;
                }
            }
        }
        for (var i: u32 = 0u; i < SUMS; i = i + 1u) {
            sum[i] = sum[i] * decay[i / 4u % QUADS][i % 4u] + weighted[i];
        }
        red[lane] = grid[column] + grid[column + 16u] + grid[column + 32u] + grid[column + 48u];
        workgroupBarrier();
        if (lane < QUADS) {
            var weights = weight_sums[lane] * decay[lane];
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                weights += red[lane * 16u + i];
            }
            weight_sums[lane] = weights;
        }
    }
    workgroupBarrier();
    for (var h: u32 = 0u; h < heads; h = h + 1u) {
        // Every head may also attend to nothing, with a score of its own.
        let sink = exp(W[P.base + wg.x * GROUP + h] - top[h / 4u][h % 4u]);
        let scale = 1.0 / (weight_sums[h / 4u][h % 4u] + sink);
        for (var i: u32 = 0u; i < DIMS; i = i + 1u) {
            let d = i * LANES + lane;
            if (d < HD4) {
                A[P.y + (t * HEADS + wg.x * GROUP + h) * HD4 + d] = sum[i * GROUP + h] * scale;
            }
        }
    }
}
