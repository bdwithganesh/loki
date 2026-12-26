// Attention for caches of packed signed bytes with per-head f32 absmax scales:
// of the tokens of a prompt (`attend`), of a single token with the positions
// split among many workgroups (`part` and `join`), or of a few tokens with both
// (`share` and `merge`), where the results of a token are the same to the last
// bit no matter how many others there are. Mirrors `attention.wgsl`.
//
// The Rust side puts these in front:
// HD4      vec4s (or 4-value words) of a head
// GROUP    query heads per key/value head
// BATCH    tokens that a workgroup handles; QUERIES = GROUP * BATCH <= 16
// SPLITS   most parts of the positions
// RING     if the caches may be rings, and the tokens see only a window
// p        the parameters, `AttendParams`
// act      vec4s: queries and results
// kv       the caches, u32 words: each row holds K (kv_dim/4 words), V
//          (kv_dim/4 words), then n_kv_head f32 K scales and n_kv_head f32 V
//          scales; p.kv_step is the row stride in words, p.keys is 0, p.values
//          is kv_dim/4, and the scales of a head begin at row + 2 * p.values.
// first_position(), token_count(), kv_offset() (in words of `kv`)
//
// `part` and `join` also take a token of each of several sequences: `row`, for which
// these functions may then differ. The queries and results of a row follow those of
// the one before, and so do its parts.
//
// All queries of a workgroup share the keys and values, which are read once for them.
// The softmax runs along with the spans of positions: whenever a larger score turns
// up, the sums so far shrink to match.
//
// Variables in loops have an initial value, because the compiler sets the implied
// zeros only once.

const LANES: u32 = 64u;
const LOWEST: f32 = -1e30;
const QUADS: u32 = (QUERIES + 3u) / 4u;
// Lanes that share a vec4 of the result take different queries.
const PARTS: u32 = min(LANES / HD4, QUADS);
const PART_QUADS: u32 = (QUADS + PARTS - 1u) / PARTS;

// Vectors of the queries, `[query][vec4]`.
var<workgroup> queries: array<vec4<f32>, QUERY_VEC4S>;
// Per position of a span and four queries.
var<workgroup> grid: array<vec4<f32>, 256>;
var<workgroup> red: array<vec4<f32>, LANES>;
var<workgroup> top: array<vec4<f32>, 4>;
var<workgroup> decay: array<vec4<f32>, 4>;
var<workgroup> total: array<vec4<f32>, 4>;
// Position of the token of every query.
var<private> ends: array<vec4<u32>, QUADS>;
var<private> row: u32 = 0u;
// Sums of the values for the queries of this lane, to be divided by `total`.
var<private> sum: array<array<vec4<f32>, 4>, PART_QUADS>;

// Row of the caches with a position, and the row itself.
fn slot_of(position: u32) -> u32 {
    if (RING) {
        return position % p.span;
    }
    return position;
}

fn row_of(position: u32) -> u32 {
    return slot_of(position) * p.kv_step;
}

// Vec4 of `act` with the vector of query `i`, relative to those of the first token.
// `step` is the distance between those of two tokens.
fn vector(head: u32, first_token: u32, i: u32, step: u32) -> u32 {
    let each = select(step, p.kv_heads * GROUP * HD4, step == 0u);
    return (first_token + i / GROUP) * each + (head * GROUP + i % GROUP) * HD4;
}

// First position that the token at `position` sees.
fn first_seen(position: u32) -> u32 {
    if (RING && position >= p.window) {
        return position + 1u - p.window;
    }
    return 0u;
}

fn is_hidden(position: u32, q: u32) -> vec4<bool> {
    let later = vec4<u32>(position) > ends[q];
    if (RING && p.both > 0u) {
        return (!later & (ends[q] - vec4<u32>(position) >= vec4<u32>(p.window)))
            | vec4<bool>(position >= seen_end(0u));
    }
    if (RING) {
        return later | (ends[q] - vec4<u32>(position) >= vec4<u32>(p.window));
    }
    return later;
}

// Sums over the positions from `from_position` up to `positions`, for the vectors in
// `queries`. `kv_at` is where the head begins in the rows of the caches.
fn sum_positions(lane: u32, kv_at: u32, from_position: u32, positions: u32) {
    let keys = p.keys + kv_at;
    let values = p.values + kv_at;
    let kv_head = kv_at / HD4;
    // K and V words of a row precede the 2 * kv_heads scales; p.keys is 0.
    let scale_at = p.keys + 2u * p.values;
    let dim = lane % HD4;
    let part = lane / HD4;
    if (lane < 4u) {
        top[lane] = vec4<f32>(LOWEST);
        total[lane] = vec4<f32>(0.0);
    }
    sum = array<array<vec4<f32>, 4>, PART_QUADS>();
    for (var first: u32 = from_position; first < positions; first = first + LANES) {
        workgroupBarrier();
        var score = array<vec4<f32>, QUADS>();
        let position = first + lane;
        if (position < positions) {
            let slot = slot_of(position);
            let row = keys + slot * p.kv_step;
            let k_scale = bitcast<f32>(kv[scale_at + slot * p.kv_step + kv_head]);
            for (var d: u32 = 0u; d < HD4; d = d + 1u) {
                let key = unpack4x8snorm(kv[row + d]) * k_scale;
                for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                    let at = q * 4u * HD4 + d;
                    score[q] += vec4<f32>(
                        dot(queries[at], key), dot(queries[at + HD4], key),
                        dot(queries[at + 2u * HD4], key), dot(queries[at + 3u * HD4], key));
                }
            }
        }
        for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
            grid[q * LANES + lane] = select(
                score[q] * p.scale, vec4<f32>(LOWEST), is_hidden(position, q));
        }
        workgroupBarrier();
        if (lane < QUADS * 16u) {
            let column = lane / 16u * LANES;
            var most = grid[column + lane % 16u];
            for (var i: u32 = lane % 16u + 16u; i < LANES; i = i + 16u) {
                most = max(most, grid[column + i]);
            }
            red[lane] = most;
        }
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
        if (part < PARTS) {
            var weighted = array<array<vec4<f32>, 4>, PART_QUADS>();
            for (var i: u32 = 0u; i < min(LANES, positions - first); i = i + 1u) {
                let v_slot = slot_of(first + i);
                let v_scale = bitcast<f32>(
                    kv[scale_at + v_slot * p.kv_step + p.kv_heads + kv_head]);
                let value = unpack4x8snorm(kv[values + v_slot * p.kv_step + dim]) * v_scale;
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
        if (lane < QUADS * 16u) {
            let column = lane / 16u * LANES;
            var weights = grid[column + lane % 16u];
            for (var i: u32 = lane % 16u + 16u; i < LANES; i = i + 16u) {
                weights += grid[column + i];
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
}

// Get the queries of the tokens of this workgroup, the first of which is at `start`.
fn take_queries(lane: u32, head: u32, first_token: u32, tokens: u32, start: u32) {
    for (var i: u32 = lane; i < tokens * GROUP * HD4; i = i + LANES) {
        queries[i] = act[p.q + vector(head, first_token, i / HD4, p.q_step) + i % HD4];
    }
    for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
        ends[q] = vec4<u32>(start)
            + (vec4<u32>(q * 4u) + vec4<u32>(0u, 1u, 2u, 3u)) / GROUP;
    }
}

// Grid: (key/value heads, tokens / BATCH).
@compute @workgroup_size(LANES)
fn attend(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first_token = wg.y * BATCH;
    let tokens = min(token_count() - first_token, BATCH);
    let start = first_position() + first_token;
    take_queries(lane, wg.x, first_token, tokens, start);
    sum_positions(lane, kv_offset() + wg.x * HD4, first_seen(start), start + tokens);
    let part = lane / HD4;
    if (part < PARTS) {
        for (var i: u32 = 0u; i < PART_QUADS * 4u; i = i + 1u) {
            let query = part * PART_QUADS * 4u + i;
            if (query < tokens * GROUP) {
                act[p.out + vector(wg.x, first_token, query, p.out_step) + lane % HD4] =
                    sum[i / 4u][i % 4u] / total[query / 4u][query % 4u];
            }
        }
    }
}

// Positions per part, for `n` of them in all.
fn part_positions(n: u32) -> u32 {
    return LANES * max(1u, (n + LANES * SPLITS - 1u) / (LANES * SPLITS));
}

// Result for a head: HD4 vec4s of the sum, then its largest score and total weight.
fn part_at(split: u32, head: u32) -> u32 {
    return p.parts + ((row * SPLITS + split) * p.kv_heads * GROUP + head) * (HD4 + 1u);
}

// Vec4s before the queries and the results of the row.
fn row_vectors() -> u32 {
    return row * p.kv_heads * GROUP * HD4;
}

// Grid: (key/value heads, parts, rows).
@compute @workgroup_size(LANES)
fn part(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    row = wg.z;
    let head = wg.x * GROUP;
    let end = first_position() + 1u;
    let seen = first_seen(first_position());
    let positions = part_positions(end - seen);
    let first = seen + wg.y * positions;
    if (first >= end) {
        // Another row has more positions.
        return;
    }
    for (var i: u32 = lane; i < GROUP * HD4; i = i + LANES) {
        queries[i] = act[p.q + row_vectors() + head * HD4 + i];
    }
    for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
        ends[q] = vec4<u32>(first_position());
    }
    sum_positions(lane, kv_offset() + wg.x * HD4, first, min(first + positions, end));
    let own = lane / HD4;
    if (own < PARTS) {
        for (var i: u32 = 0u; i < PART_QUADS * 4u; i = i + 1u) {
            let query = own * PART_QUADS * 4u + i;
            if (query < GROUP) {
                act[part_at(wg.y, head + query) + lane % HD4] = sum[i / 4u][i % 4u];
            }
        }
    }
    if (lane < GROUP) {
        act[part_at(wg.y, head + lane) + HD4] =
            vec4<f32>(top[lane / 4u][lane % 4u], total[lane / 4u][lane % 4u], 0.0, 0.0);
    }
}

// Grid: (heads of the queries, 1, rows).
@compute @workgroup_size(LANES)
fn join(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    row = wg.z;
    let n = first_position() + 1u - first_seen(first_position());
    let positions = part_positions(n);
    let splits = (n + positions - 1u) / positions;
    join_parts(lane, 0u, splits, wg.x, p.out + row_vectors() + wg.x * HD4);
}

// Combine `splits` parts of the results for a head, from `first` on.
fn join_parts(lane: u32, first: u32, splits: u32, head: u32, out: u32) {
    for (var s: u32 = lane; s < splits; s = s + LANES) {
        grid[s] = act[part_at(first + s, head) + HD4];
    }
    workgroupBarrier();
    var most = LOWEST;
    for (var s: u32 = 0u; s < splits; s = s + 1u) {
        most = max(most, grid[s].x);
    }
    var weights = 0.0;
    for (var s: u32 = 0u; s < splits; s = s + 1u) {
        weights += exp(grid[s].x - most) * grid[s].y;
    }
    let shares = LANES / HD4;
    let share = lane / HD4;
    var joined = vec4<f32>(0.0);
    if (share < shares) {
        for (var s: u32 = share; s < splits; s = s + shares) {
            joined += exp(grid[s].x - most) * act[part_at(first + s, head) + lane % HD4];
        }
    }
    red[lane] = joined;
    workgroupBarrier();
    if (lane < HD4) {
        for (var s: u32 = 1u; s < shares; s = s + 1u) {
            joined += red[s * HD4 + lane];
        }
        act[out + lane] = joined / weights;
    }
}

// Parts begin at multiples of `p.part`, so that a token sums the same positions in the
// same order whatever tokens it shares the pass with.
fn first_shared() -> u32 {
    return first_seen(first_position()) / p.part;
}

// One more than the last position seen by tokens that end before `end`.
fn seen_end(end: u32) -> u32 {
    return select(end, first_position() + token_count(), p.both > 0u);
}

// Grid: (key/value heads, parts, tokens / BATCH).
@compute @workgroup_size(LANES)
fn share(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first_token = wg.z * BATCH;
    let tokens = min(token_count() - first_token, BATCH);
    let start = first_position() + first_token;
    let first = (first_shared() + wg.y) * p.part;
    let end = min(first + p.part, seen_end(start + tokens));
    if (first >= end || first + p.part <= first_seen(start)) {
        // Nothing that these tokens see.
        return;
    }
    take_queries(lane, wg.x, first_token, tokens, start);
    sum_positions(lane, kv_offset() + wg.x * HD4, first, end);
    let own = lane / HD4;
    if (own < PARTS) {
        for (var i: u32 = 0u; i < PART_QUADS * 4u; i = i + 1u) {
            let query = own * PART_QUADS * 4u + i;
            if (query < tokens * GROUP) {
                row = first_token + query / GROUP;
                let head = wg.x * GROUP + query % GROUP;
                act[part_at(wg.y, head) + lane % HD4] = sum[i / 4u][i % 4u];
            }
        }
    }
    if (lane < tokens * GROUP) {
        row = first_token + lane / GROUP;
        act[part_at(wg.y, wg.x * GROUP + lane % GROUP) + HD4] =
            vec4<f32>(top[lane / 4u][lane % 4u], total[lane / 4u][lane % 4u], 0.0, 0.0);
    }
}

// Grid: (heads of the queries, tokens).
@compute @workgroup_size(LANES)
fn merge(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    row = wg.y;
    let position = first_position() + wg.y;
    let first = first_seen(position) / p.part;
    let out = p.out + vector(0u, wg.y, 0u, p.out_step) + wg.x * HD4;
    let parts = (seen_end(position + 1u) - 1u) / p.part + 1u - first;
    join_parts(lane, first - first_shared(), parts, wg.x, out);
}
