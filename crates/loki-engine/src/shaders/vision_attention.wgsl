// Attention of the patches of an image: every place sees a range of places before and after it.
//
// As in `attention.wgsl`, a workgroup reads the keys and values once for all of its queries, and
// the softmax runs along: whenever a larger score turns up, the sums so far shrink to match.
//
// The Rust side puts HD4, the vec4s of a head, in front.

struct Attend {
    patches: u32,
    queries: u32,
    kv: u32,
    /// First place of this dispatch.
    first: u32,
    /// Where the scores of keys without a value begin in `W`, or NONE.
    sinks: u32,
    /// In `T`: the patch at every place, and the range of places that it sees.
    order: u32,
    ranges: u32,
    scale: f32,
    /// Vec4s of a row in `Y`.
    step: u32,
};

const NONE: u32 = 0xffffffffu;
const LANES: u32 = 64u;
const LOWEST: f32 = -1e30;
/// Queries of a workgroup, and groups of four of them.
const QUERIES: u32 = 16u;
const QUADS: u32 = 4u;
// Lanes that share a vec4 of the result take different queries.
const PARTS: u32 = min(LANES / HD4, QUADS);
const PART_QUADS: u32 = (QUADS + PARTS - 1u) / PARTS;
const QUERY_VEC4S: u32 = QUERIES * HD4;
const CELLS: u32 = LANES * QUADS;

@group(0) @binding(0) var<uniform> P: Attend;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> T: array<u32>;

var<workgroup> queries: array<vec4<f32>, QUERY_VEC4S>;
// Per place of a span and four queries.
var<workgroup> grid: array<vec4<f32>, CELLS>;
var<workgroup> red: array<vec4<f32>, LANES>;
var<workgroup> top: array<vec4<f32>, QUADS>;
var<workgroup> decay: array<vec4<f32>, QUADS>;
var<workgroup> total: array<vec4<f32>, QUADS>;

// Grid: (heads of the queries, places / QUERIES).
@compute @workgroup_size(LANES)
fn attend(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let head = wg.x;
    let place = P.first + wg.y * QUERIES;
    let count = min(QUERIES, P.patches - place);
    for (var i: u32 = lane; i < QUERIES * HD4; i = i + LANES) {
        // Queries after the last one repeat it.
        let query = place + min(i / HD4, count - 1u);
        queries[i] = X[(head * P.patches + query) * HD4 + i % HD4];
    }
    var begins: array<vec4<u32>, QUADS>;
    var ends: array<vec4<u32>, QUADS>;
    var from_place = P.patches;
    var to_place = 0u;
    for (var q: u32 = 0u; q < QUERIES; q = q + 1u) {
        let at = P.ranges + 2u * (place + min(q, count - 1u));
        let begin = T[at];
        let end = T[at + 1u];
        begins[q / 4u][q % 4u] = begin;
        ends[q / 4u][q % 4u] = end;
        from_place = min(from_place, begin);
        to_place = max(to_place, end);
    }
    let kv_head = head * P.kv / P.queries;
    let keys = (P.queries + kv_head) * P.patches * HD4;
    let values = keys + P.kv * P.patches * HD4;
    let dim = lane % HD4;
    let part = lane / HD4;
    if (lane < QUADS) {
        var most = LOWEST;
        if (P.sinks != NONE) {
            most = W[P.sinks + head];
        }
        top[lane] = vec4<f32>(most);
        total[lane] = vec4<f32>(select(1.0, 0.0, P.sinks == NONE));
    }
    var sum = array<array<vec4<f32>, 4>, PART_QUADS>();
    for (var first: u32 = from_place; first < to_place; first = first + LANES) {
        workgroupBarrier();
        var score = array<vec4<f32>, QUADS>();
        let other = first + lane;
        if (other < to_place) {
            for (var d: u32 = 0u; d < HD4; d = d + 1u) {
                let key = X[keys + other * HD4 + d];
                for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                    let at = q * 4u * HD4 + d;
                    score[q] += vec4<f32>(
                        dot(queries[at], key), dot(queries[at + HD4], key),
                        dot(queries[at + 2u * HD4], key), dot(queries[at + 3u * HD4], key));
                }
            }
        }
        for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
            let hidden = (vec4<u32>(other) < begins[q]) | (vec4<u32>(other) >= ends[q]);
            grid[q * LANES + lane] = select(score[q] * P.scale, vec4<f32>(LOWEST), hidden);
        }
        workgroupBarrier();
        let column = lane / 16u * LANES;
        var most = grid[column + lane % 16u];
        for (var i: u32 = lane % 16u + 16u; i < LANES; i = i + 16u) {
            most = max(most, grid[column + i]);
        }
        red[lane] = most;
        workgroupBarrier();
        if (lane < QUADS) {
            most = top[lane];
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
            var weighted = array<array<vec4<f32>, 4>, PART_QUADS>();
            for (var i: u32 = 0u; i < min(LANES, to_place - first); i = i + 1u) {
                let value = X[values + (first + i) * HD4 + dim];
                for (var q: u32 = 0u; q < PART_QUADS; q = q + 1u) {
                    let weight = grid[(part * PART_QUADS + q) % QUADS * LANES + i];
                    weighted[q][0] += weight.x * value;
                    weighted[q][1] += weight.y * value;
                    weighted[q][2] += weight.z * value;
                    weighted[q][3] += weight.w * value;
                }
            }
            for (var q: u32 = 0u; q < PART_QUADS; q = q + 1u) {
                let shrink = decay[(part * PART_QUADS + q) % QUADS];
                sum[q][0] = sum[q][0] * shrink.x + weighted[q][0];
                sum[q][1] = sum[q][1] * shrink.y + weighted[q][1];
                sum[q][2] = sum[q][2] * shrink.z + weighted[q][2];
                sum[q][3] = sum[q][3] * shrink.w + weighted[q][3];
            }
        }
        var weights = grid[column + lane % 16u];
        for (var i: u32 = lane % 16u + 16u; i < LANES; i = i + 16u) {
            weights += grid[column + i];
        }
        red[lane] = weights;
        workgroupBarrier();
        if (lane < QUADS) {
            weights = total[lane] * decay[lane];
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                weights += red[lane * 16u + i];
            }
            total[lane] = weights;
        }
    }
    workgroupBarrier();
    if (part >= PARTS) {
        return;
    }
    for (var i: u32 = 0u; i < PART_QUADS * 4u; i = i + 1u) {
        let query = part * PART_QUADS * 4u + i;
        if (query < count) {
            let origin = T[P.order + place + query];
            Y[origin * P.step + head * HD4 + dim] =
                sum[i / 4u][i % 4u] / total[query / 4u][query % 4u];
        }
    }
}
