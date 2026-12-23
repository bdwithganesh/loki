// Attention of MiniMax-M3 on the GPU, next to the caches of a sequence.
//
// The Rust side puts these constants in front:
// HD4, ID4   vec4s of a head of the attention and of the indexer
// GROUP      query heads per key/value head, at most 16
// KV         key/value heads, each with one indexer head
// BLOCK      positions of a block, a multiple of SPAN <= 64
// TOP, LOCAL blocks a query sees, and how many of them are the latest ones
//
// Offsets and lengths of the scratch buffer X count vec4s. A query looks at whole
// blocks: at all of them, or at the best TOP by the indexer.
//
// Variables in loops have an initial value, because the compiler sets the implied
// zeros only once.

struct Params {
    // Position of the first token of the chunk, and how many tokens it has.
    start: u32,
    tokens: u32,
    x: u32,
    y: u32,
    // `norm_rope`: vec4s per head, heads per token, row of the weights.
    len: u32,
    heads: u32,
    norm: u32,
    eps: f32,
    // Sines and cosines, `half` vec4s each per token.
    rotation: u32,
    half: u32,
    // Chosen blocks of every query, and scores of the queries of a batch.
    lists: u32,
    scores: u32,
    first: u32,
    queries: u32,
    blocks: u32,
    scale: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> K: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> V: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> I: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> W: array<vec4<f32>>;

const LANES: u32 = 64u;
const LOWEST: f32 = -1e30;
const QUADS: u32 = (GROUP + 3u) / 4u;
const TOP4: u32 = (TOP + 3u) / 4u;
// Lanes that share a vec4 of the result take different query heads.
const PARTS: u32 = VALUE_PARTS;
const PART_QUADS: u32 = (QUADS + PARTS - 1u) / PARTS;
const PART_HEADS: u32 = PART_QUADS * 4u;

// Vectors of the queries, `[query][vec4]`.
var<workgroup> queries: array<vec4<f32>, QUERY_VEC4S>;
// Per position of a span and four queries.
var<workgroup> grid: array<vec4<f32>, 256>;
var<workgroup> red: array<vec4<f32>, LANES>;
var<workgroup> top: array<vec4<f32>, 4>;
var<workgroup> decay: array<vec4<f32>, 4>;
var<workgroup> total: array<vec4<f32>, 4>;

fn half4(words: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(words.x), unpack2x16float(words.y));
}

// Normalise every head and rotate its first dimensions by the position, in place.
// Grid: (heads, tokens).
@compute @workgroup_size(LANES)
fn norm_rope(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let at = P.x + (wg.y * P.heads + wg.x) * P.len;
    var value = vec4<f32>(0.0);
    if (lane < P.len) {
        value = X[at + lane];
    }
    red[lane] = vec4<f32>(dot(value, value));
    workgroupBarrier();
    for (var stride: u32 = LANES / 2u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane < P.len) {
        let scale = 1.0 / sqrt(red[0].x / f32(P.len * 4u) + P.eps);
        value = value * scale * W[P.norm + lane];
        grid[lane] = value;
    }
    workgroupBarrier();
    if (lane < P.half) {
        let turn = P.rotation + wg.y * 2u * P.half + lane;
        let sine = X[turn];
        let cosine = X[turn + P.half];
        let other = grid[lane + P.half];
        X[at + lane] = value * cosine - other * sine;
        X[at + lane + P.half] = other * cosine + value * sine;
    } else if (lane >= 2u * P.half && lane < P.len) {
        X[at + lane] = value;
    }
}

fn half_words(value: vec4<f32>) -> vec2<u32> {
    let v = clamp(value, vec4<f32>(-65504.0), vec4<f32>(65504.0));
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}

// Append rows to the caches. Grid: tokens.
@compute @workgroup_size(LANES)
fn store_k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    for (var i: u32 = lane; i < KV * HD4; i = i + LANES) {
        K[(P.start + wg.x) * KV * HD4 + i] = half_words(X[P.x + wg.x * KV * HD4 + i]);
    }
}

@compute @workgroup_size(LANES)
fn store_v(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    for (var i: u32 = lane; i < KV * HD4; i = i + LANES) {
        V[(P.start + wg.x) * KV * HD4 + i] = half_words(X[P.x + wg.x * KV * HD4 + i]);
    }
}

@compute @workgroup_size(LANES)
fn store_i(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    for (var i: u32 = lane; i < ID4; i = i + LANES) {
        I[(P.start + wg.x) * ID4 + i] = X[P.x + wg.x * ID4 + i];
    }
}

// Best product of a query of the indexer with the keys of a block.
// Grid: (queries / 16, blocks).
@compute @workgroup_size(LANES)
fn block_scores(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    for (var i: u32 = lane; i < 16u * ID4; i = i + LANES) {
        queries[i] = X[P.x + (P.first + wg.x * 16u) * ID4 + i];
    }
    workgroupBarrier();
    var best: array<vec4<f32>, 4>;
    for (var q: u32 = 0u; q < 4u; q = q + 1u) {
        best[q] = vec4<f32>(LOWEST);
    }
    for (var p: u32 = lane; p < BLOCK; p = p + LANES) {
        var sum = array<vec4<f32>, 4>();
        let row = (wg.y * BLOCK + p) * ID4;
        for (var d: u32 = 0u; d < ID4; d = d + 1u) {
            let key = I[row + d];
            for (var q: u32 = 0u; q < 4u; q = q + 1u) {
                let at = q * 4u * ID4 + d;
                sum[q] += vec4<f32>(
                    dot(queries[at], key), dot(queries[at + ID4], key),
                    dot(queries[at + 2u * ID4], key), dot(queries[at + 3u * ID4], key));
            }
        }
        for (var q: u32 = 0u; q < 4u; q = q + 1u) {
            best[q] = max(best[q], sum[q]);
        }
    }
    for (var q: u32 = 0u; q < 4u; q = q + 1u) {
        grid[q * LANES + lane] = best[q];
    }
    workgroupBarrier();
    reduce_max(lane, 4u);
    if (lane < 4u) {
        var most = red[lane * 16u];
        for (var i: u32 = 1u; i < 16u; i = i + 1u) {
            most = max(most, red[lane * 16u + i]);
        }
        let row = (P.queries + 15u) / 16u * 4u;
        X[P.scores + wg.y * row + wg.x * 4u + lane] = most;
    }
}

// Maxima of 64 rows of `grid` for each of `quads` columns, 16 parts of them in
// `red`.
fn reduce_max(lane: u32, quads: u32) {
    if (lane < quads * 16u) {
        let column = lane / 16u * LANES;
        var most = grid[column + lane % 16u];
        for (var p: u32 = lane % 16u + 16u; p < LANES; p = p + 16u) {
            most = max(most, grid[column + p]);
        }
        red[lane] = most;
    }
    workgroupBarrier();
}

// The better score comes first, and the later block among equal ones.
fn before(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x > b.x || (a.x == b.x && a.y > b.y);
}

// The latest blocks and the best of the others. Grid: queries.
@compute @workgroup_size(LANES)
fn block_select(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let query = P.first + wg.x;
    let current = (P.start + query / KV) / BLOCK;
    let row = (P.queries + 15u) / 16u * 4u;
    var picks: array<vec4<f32>, TOP4>;
    for (var r: u32 = 0u; r < min(LOCAL, TOP); r = r + 1u) {
        picks[r / 4u][r % 4u] = f32(current - min(r, current));
    }
    var last = vec2<f32>(-LOWEST, 0.0);
    for (var r: u32 = LOCAL; r < TOP; r = r + 1u) {
        var mine = vec2<f32>(LOWEST * 2.0, 0.0);
        for (var b: u32 = lane; b + LOCAL <= current; b = b + LANES) {
            let score = X[P.scores + b * row + wg.x / 4u][wg.x % 4u];
            let candidate = vec2<f32>(score, f32(b));
            if (before(last, candidate) && before(candidate, mine)) {
                mine = candidate;
            }
        }
        red[lane] = vec4<f32>(mine, 0.0, 0.0);
        workgroupBarrier();
        for (var stride: u32 = LANES / 2u; stride > 0u; stride = stride / 2u) {
            if (lane < stride && before(red[lane + stride].xy, red[lane].xy)) {
                red[lane] = red[lane + stride];
            }
            workgroupBarrier();
        }
        last = red[0].xy;
        picks[r / 4u][r % 4u] = last.y;
        workgroupBarrier();
    }
    if (lane < TOP4) {
        X[P.lists + query * TOP4 + lane] = picks[lane];
    }
}

// All query heads of a key/value head. The softmax runs along with the spans of
// positions: whenever a larger score turns up, the sums so far shrink to match.
// Grid: (tokens, KV).
@compute @workgroup_size(LANES)
fn attend(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let position = P.start + wg.x;
    let visible = position / BLOCK + 1u;
    let list = P.lists + (wg.x * KV + wg.y) * TOP4;
    let heads = (wg.x * KV + wg.y) * GROUP;
    for (var i: u32 = lane; i < GROUP * HD4; i = i + LANES) {
        queries[i] = X[P.x + heads * HD4 + i];
    }
    if (lane < 4u) {
        top[lane] = vec4<f32>(LOWEST);
        total[lane] = vec4<f32>(0.0);
    }
    let dim = lane % HD4;
    let part = lane / HD4;
    var sum: array<vec4<f32>, PART_HEADS>;
    let spans = min(visible, TOP) * (BLOCK / SPAN);
    for (var s: u32 = 0u; s < spans; s = s + 1u) {
        var block = s / (BLOCK / SPAN);
        if (visible > TOP) {
            block = u32(X[list + block / 4u][block % 4u]);
        }
        let first = block * BLOCK + s % (BLOCK / SPAN) * SPAN;
        workgroupBarrier();
        if (lane < SPAN) {
            var score = array<vec4<f32>, QUADS>();
            let row = ((first + lane) * KV + wg.y) * HD4;
            for (var d: u32 = 0u; d < HD4; d = d + 1u) {
                let key = half4(K[row + d]);
                for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                    let at = q * 4u * HD4 + d;
                    score[q] += vec4<f32>(
                        dot(queries[at], key), dot(queries[at + HD4], key),
                        dot(queries[at + 2u * HD4], key), dot(queries[at + 3u * HD4], key));
                }
            }
            let hidden = first + lane > position;
            for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                grid[q * LANES + lane] =
                    select(score[q] * P.scale, vec4<f32>(LOWEST), hidden);
            }
        } else {
            for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                grid[q * LANES + lane] = vec4<f32>(LOWEST);
            }
        }
        workgroupBarrier();
        reduce_max(lane, QUADS);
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
        if (part < PARTS) {
            var weighted = array<vec4<f32>, PART_HEADS>();
            for (var p: u32 = 0u; p < SPAN; p = p + 1u) {
                let value = half4(V[((first + p) * KV + wg.y) * HD4 + dim]);
                for (var q: u32 = 0u; q < PART_QUADS; q = q + 1u) {
                    let weight = grid[(part * PART_QUADS + q) % QUADS * LANES + p];
                    weighted[q * 4u] += weight.x * value;
                    weighted[q * 4u + 1u] += weight.y * value;
                    weighted[q * 4u + 2u] += weight.z * value;
                    weighted[q * 4u + 3u] += weight.w * value;
                }
            }
            for (var q: u32 = 0u; q < PART_QUADS; q = q + 1u) {
                let shrink = decay[(part * PART_QUADS + q) % QUADS];
                sum[q * 4u] = sum[q * 4u] * shrink.x + weighted[q * 4u];
                sum[q * 4u + 1u] = sum[q * 4u + 1u] * shrink.y + weighted[q * 4u + 1u];
                sum[q * 4u + 2u] = sum[q * 4u + 2u] * shrink.z + weighted[q * 4u + 2u];
                sum[q * 4u + 3u] = sum[q * 4u + 3u] * shrink.w + weighted[q * 4u + 3u];
            }
        }
        if (lane < QUADS * 16u) {
            let column = lane / 16u * LANES;
            var weights = grid[column + lane % 16u];
            for (var p: u32 = lane % 16u + 16u; p < LANES; p = p + 16u) {
                weights += grid[column + p];
            }
            red[lane] = weights;
        }
        workgroupBarrier();
        if (lane < QUADS) {
            var weights = total[lane] * decay[lane];
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                weights += red[lane * 16u + i];
            }
            total[lane] = weights;
        }
    }
    workgroupBarrier();
    if (part < PARTS) {
        for (var h: u32 = 0u; h < PART_HEADS; h = h + 1u) {
            let head = part * PART_HEADS + h;
            if (head < GROUP) {
                X[P.y + (heads + head) * HD4 + dim] = sum[h] / total[head / 4u][head % 4u];
            }
        }
    }
}
