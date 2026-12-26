// Attention of Qwen4 and the scores that select the positions it looks at. Follows the
// declarations of `qwen4_ops.wgsl`. The engine puts constants in front:
//
//   HD4           vec4s of a head.
//   QUERIES       query heads that share a head of keys and values.
//   KEY_WAVE      vec4s of a key that are loaded at a time, a divisor of HD4.
//   INDEX_HEADS   heads of the index queries.
//   INDEX_VEC4S   vec4s of an index key.
//   SCORE_TOKENS  tokens that a workgroup of `indexer_scores` takes.
//
// Loads take a GPU much longer than products, so whatever needs a key or value shares it,
// and many loads are in flight together.

const LANES: u32 = 256u;
const LOWEST: f32 = -1e30;
const QUADS: u32 = (QUERIES + 3u) / 4u;
// Lanes with the same part of the vectors take the values of different positions.
const PARTS: u32 = LANES / HD4;
const VALUE_WAVE: u32 = 8u;
// Sizes of arrays.
const HEADS: u32 = QUADS * 4u;
const QUERY_VEC4S: u32 = HEADS * HD4;
const GRID: u32 = QUADS * LANES;
const REDUCED: u32 = QUADS * 16u;
// Sums for the queries, then greatest scores and sums of the weights.
const PARTIAL_VEC4S: u32 = QUERY_VEC4S + 2u * QUADS;

// By quad of queries, column and lane of a vec4: a value of each of the four queries.
var<workgroup> queries: array<vec4<f32>, QUERY_VEC4S>;
// Scores, then weights, of the positions that the lanes are at.
var<workgroup> grid: array<vec4<f32>, GRID>;
var<workgroup> rows: array<u32, LANES>;
var<workgroup> v_scales: array<f32, LANES>;
var<workgroup> red: array<vec4<f32>, REDUCED>;
var<workgroup> top: array<vec4<f32>, QUADS>;
var<workgroup> decay: array<vec4<f32>, QUADS>;
var<workgroup> total: array<vec4<f32>, QUADS>;

// First vec4 of query `i` of a head of keys, relative to the vectors of a token.
fn query_at(kv_head: u32, i: u32) -> u32 {
    return (kv_head * QUERIES + i) * HD4;
}

// B0 = q, B1 = gate_sig, B2 = keys, B3 = values (half floats), B4 = attended positions
// u32, B5 = out attn_out. P.c = values of all heads of keys, P.e = first position,
// P.off0, 1, 4, 5, 6, P.f0 = 1/sqrt(head). With P.d == 0 a token attends to every position up
// to its own; otherwise to the positions in B4: P.n of selected blocks and those after the
// last complete block of P.d tokens.
//
// One workgroup per head of keys (x) and token (y). The softmax runs along with the spans
// of positions: whenever a larger score turns up, the sums so far shrink to match.
//
// For a few tokens, spans that follow each other would leave most of the GPU without work.
// With P.a > 1, that many workgroups (x) share them. Each writes what it has to P.off6, and
// `qsa_attention_join` combines it.
@compute @workgroup_size(LANES)
fn qsa_attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let slot = wg.y * P.h;
    let split = wg.x % P.a;
    let kv_head = wg.x / P.a;
    let pos_end = P.e + wg.y + 1u;
    var attended = pos_end;
    if (P.d != 0u) {
        attended = P.n + pos_end % P.d;
    }
    // Spans for every one of the workgroups.
    let share = ((attended - 1u) / LANES / P.a + 1u) * LANES;
    let end = min(attended, (split + 1u) * share);
    let step = P.c / 4u;
    for (var i: u32 = lane; i < QUADS * HD4; i = i + LANES) {
        let first = i / HD4 * 4u;
        var four = mat4x4<f32>();
        for (var q: u32 = 0u; q < 4u; q = q + 1u) {
            if (first + q < QUERIES) {
                four[q] = V0[(P.off0 + slot) / 4u + query_at(kv_head, first + q) + i % HD4];
            }
        }
        let turned = transpose(four);
        queries[i * 4u] = turned[0];
        queries[i * 4u + 1u] = turned[1];
        queries[i * 4u + 2u] = turned[2];
        queries[i * 4u + 3u] = turned[3];
    }
    if (lane < QUADS) {
        top[lane] = vec4<f32>(LOWEST);
        total[lane] = vec4<f32>(0.0);
    }
    let dim = lane % HD4;
    let part = lane / HD4;
    // Sums of the values for the queries, to be divided by `total`.
    var sums = array<vec4<f32>, HEADS>();
    for (var first: u32 = split * share; first < end; first = first + LANES) {
        workgroupBarrier();
        var score = array<vec4<f32>, QUADS>();
        var row = kv_head * HD4;
        let j = first + lane;
        if (j < end) {
            var position = j;
            if (P.d != 0u) {
                position = B4[P.off4 + slot + j];
            }
            row = row + position * step;
            for (var d: u32 = 0u; d < HD4; d = d + KEY_WAVE) {
                var keys = array<vec4<f32>, KEY_WAVE>();
                for (var i: u32 = 0u; i < KEY_WAVE; i = i + 1u) {
                    keys[i] = halves(H2[row + d + i]);
                }
                for (var i: u32 = 0u; i < KEY_WAVE; i = i + 1u) {
                    let key = keys[i];
                    for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                        let at = (q * HD4 + d + i) * 4u;
                        score[q] = fma(queries[at + 3u], key.wwww,
                            fma(queries[at + 2u], key.zzzz,
                            fma(queries[at + 1u], key.yyyy,
                            fma(queries[at], key.xxxx, score[q]))));
                    }
                }
            }
        }
        rows[lane] = row;
        for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
            grid[q * LANES + lane] = select(
                vec4<f32>(LOWEST), score[q] * fp(P.f0), j < end);
        }
        workgroupBarrier();
        for (var i: u32 = lane; i < REDUCED; i = i + LANES) {
            let column = i / 16u * LANES + i % 16u;
            var most = grid[column];
            for (var at: u32 = 16u; at < LANES; at = at + 16u) {
                most = max(most, grid[column + at]);
            }
            red[i] = most;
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
            for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                let shrink = decay[q];
                for (var i: u32 = 0u; i < 4u; i = i + 1u) {
                    sums[q * 4u + i] = sums[q * 4u + i] * shrink[i];
                }
            }
            for (var from_lane: u32 = part; from_lane < LANES;
                from_lane = from_lane + VALUE_WAVE * PARTS) {
                var values = array<vec4<f32>, VALUE_WAVE>();
                for (var i: u32 = 0u; i < VALUE_WAVE; i = i + 1u) {
                    values[i] = halves(H3[rows[min(from_lane + i * PARTS, LANES - 1u)] + dim]);
                }
                for (var i: u32 = 0u; i < VALUE_WAVE; i = i + 1u) {
                    let at = from_lane + i * PARTS;
                    if (at < LANES) {
                        for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                            let weights = grid[q * LANES + at];
                            sums[q * 4u] = fma(weights.xxxx, values[i], sums[q * 4u]);
                            sums[q * 4u + 1u] = fma(weights.yyyy, values[i], sums[q * 4u + 1u]);
                            sums[q * 4u + 2u] = fma(weights.zzzz, values[i], sums[q * 4u + 2u]);
                            sums[q * 4u + 3u] = fma(weights.wwww, values[i], sums[q * 4u + 3u]);
                        }
                    }
                }
            }
        }
        for (var i: u32 = lane; i < REDUCED; i = i + LANES) {
            let column = i / 16u * LANES + i % 16u;
            var weights = grid[column];
            for (var at: u32 = 16u; at < LANES; at = at + 16u) {
                weights = weights + grid[column + at];
            }
            red[i] = weights;
        }
        workgroupBarrier();
        if (lane < QUADS) {
            var weights = fma(total[lane], decay[lane], red[lane * 16u]);
            for (var i: u32 = 1u; i < 16u; i = i + 1u) {
                weights = weights + red[lane * 16u + i];
            }
            total[lane] = weights;
        }
    }
    workgroupBarrier();
    let partial = (P.off6 + slot) / 4u + wg.x * PARTIAL_VEC4S;
    if (P.a > 1u && lane < QUADS) {
        V5[partial + QUERY_VEC4S + lane] = top[lane];
        V5[partial + QUERY_VEC4S + QUADS + lane] = total[lane];
    }
    // Add up the parts, for one query of every quad at a time.
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        workgroupBarrier();
        for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
            grid[q * LANES + lane] = sums[q * 4u + i];
        }
        workgroupBarrier();
        for (var at: u32 = lane; at < QUADS * HD4; at = at + LANES) {
            let quad = at / HD4;
            let query = quad * 4u + i;
            if (query < QUERIES) {
                var sum = grid[quad * LANES + at % HD4];
                for (var other: u32 = 1u; other < PARTS; other = other + 1u) {
                    sum = sum + grid[quad * LANES + other * HD4 + at % HD4];
                }
                if (P.a > 1u) {
                    V5[partial + query * HD4 + at % HD4] = sum;
                } else {
                    let to = slot / 4u + query_at(kv_head, query) + at % HD4;
                    V5[P.off5 / 4u + to] = sum / total[quad][i] * V1[P.off1 / 4u + to];
                }
            }
        }
    }
}

// Same as `qsa_attention`, reading packed int8 keys/values from B2/B3 (`unpack4x8snorm`)
// and per-(position, kv_head) f32 absmax scales from B6 (`[pos, 2 * n_head_kv]`).
@compute @workgroup_size(LANES)
fn qsa_attention_i8(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let slot = wg.y * P.h;
    let split = wg.x % P.a;
    let kv_head = wg.x / P.a;
    let kv_heads = P.c / (HD4 * 4u);
    let pos_end = P.e + wg.y + 1u;
    var attended = pos_end;
    if (P.d != 0u) {
        attended = P.n + pos_end % P.d;
    }
    let share = ((attended - 1u) / LANES / P.a + 1u) * LANES;
    let end = min(attended, (split + 1u) * share);
    let step = P.c / 4u;
    for (var i: u32 = lane; i < QUADS * HD4; i = i + LANES) {
        let first = i / HD4 * 4u;
        var four = mat4x4<f32>();
        for (var q: u32 = 0u; q < 4u; q = q + 1u) {
            if (first + q < QUERIES) {
                four[q] = V0[(P.off0 + slot) / 4u + query_at(kv_head, first + q) + i % HD4];
            }
        }
        let turned = transpose(four);
        queries[i * 4u] = turned[0];
        queries[i * 4u + 1u] = turned[1];
        queries[i * 4u + 2u] = turned[2];
        queries[i * 4u + 3u] = turned[3];
    }
    if (lane < QUADS) {
        top[lane] = vec4<f32>(LOWEST);
        total[lane] = vec4<f32>(0.0);
    }
    let dim = lane % HD4;
    let part = lane / HD4;
    var sums = array<vec4<f32>, HEADS>();
    for (var first: u32 = split * share; first < end; first = first + LANES) {
        workgroupBarrier();
        var score = array<vec4<f32>, QUADS>();
        var row = kv_head * HD4;
        var k_scale: f32 = 0.0;
        var v_scale: f32 = 0.0;
        let j = first + lane;
        if (j < end) {
            var position = j;
            if (P.d != 0u) {
                position = B4[P.off4 + slot + j];
            }
            row = row + position * step;
            let sbase = position * 2u * kv_heads;
            k_scale = bitcast<f32>(B6[sbase + kv_head]);
            v_scale = bitcast<f32>(B6[sbase + kv_heads + kv_head]);
            for (var d: u32 = 0u; d < HD4; d = d + KEY_WAVE) {
                var keys = array<vec4<f32>, KEY_WAVE>();
                for (var i: u32 = 0u; i < KEY_WAVE; i = i + 1u) {
                    keys[i] = unpack4x8snorm(B2[row + d + i]);
                }
                for (var i: u32 = 0u; i < KEY_WAVE; i = i + 1u) {
                    let key = keys[i];
                    for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                        let at = (q * HD4 + d + i) * 4u;
                        score[q] = fma(queries[at + 3u], key.wwww,
                            fma(queries[at + 2u], key.zzzz,
                            fma(queries[at + 1u], key.yyyy,
                            fma(queries[at], key.xxxx, score[q]))));
                    }
                }
            }
        }
        rows[lane] = row;
        v_scales[lane] = v_scale;
        let k_factor = k_scale * fp(P.f0);
        for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
            grid[q * LANES + lane] = select(
                vec4<f32>(LOWEST), score[q] * k_factor, j < end);
        }
        workgroupBarrier();
        for (var i: u32 = lane; i < REDUCED; i = i + LANES) {
            let column = i / 16u * LANES + i % 16u;
            var most = grid[column];
            for (var at: u32 = 16u; at < LANES; at = at + 16u) {
                most = max(most, grid[column + at]);
            }
            red[i] = most;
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
            for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                let shrink = decay[q];
                for (var i: u32 = 0u; i < 4u; i = i + 1u) {
                    sums[q * 4u + i] = sums[q * 4u + i] * shrink[i];
                }
            }
            for (var from_lane: u32 = part; from_lane < LANES;
                from_lane = from_lane + VALUE_WAVE * PARTS) {
                var values = array<vec4<f32>, VALUE_WAVE>();
                for (var i: u32 = 0u; i < VALUE_WAVE; i = i + 1u) {
                    let idx = min(from_lane + i * PARTS, LANES - 1u);
                    values[i] = unpack4x8snorm(B3[rows[idx] + dim]) * v_scales[idx];
                }
                for (var i: u32 = 0u; i < VALUE_WAVE; i = i + 1u) {
                    let at = from_lane + i * PARTS;
                    if (at < LANES) {
                        for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
                            let weights = grid[q * LANES + at];
                            sums[q * 4u] = fma(weights.xxxx, values[i], sums[q * 4u]);
                            sums[q * 4u + 1u] = fma(weights.yyyy, values[i], sums[q * 4u + 1u]);
                            sums[q * 4u + 2u] = fma(weights.zzzz, values[i], sums[q * 4u + 2u]);
                            sums[q * 4u + 3u] = fma(weights.wwww, values[i], sums[q * 4u + 3u]);
                        }
                    }
                }
            }
        }
        for (var i: u32 = lane; i < REDUCED; i = i + LANES) {
            let column = i / 16u * LANES + i % 16u;
            var weights = grid[column];
            for (var at: u32 = 16u; at < LANES; at = at + 16u) {
                weights = weights + grid[column + at];
            }
            red[i] = weights;
        }
        workgroupBarrier();
        if (lane < QUADS) {
            var weights = fma(total[lane], decay[lane], red[lane * 16u]);
            for (var i: u32 = 1u; i < 16u; i = i + 1u) {
                weights = weights + red[lane * 16u + i];
            }
            total[lane] = weights;
        }
    }
    workgroupBarrier();
    let partial = (P.off6 + slot) / 4u + wg.x * PARTIAL_VEC4S;
    if (P.a > 1u && lane < QUADS) {
        V5[partial + QUERY_VEC4S + lane] = top[lane];
        V5[partial + QUERY_VEC4S + QUADS + lane] = total[lane];
    }
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        workgroupBarrier();
        for (var q: u32 = 0u; q < QUADS; q = q + 1u) {
            grid[q * LANES + lane] = sums[q * 4u + i];
        }
        workgroupBarrier();
        for (var at: u32 = lane; at < QUADS * HD4; at = at + LANES) {
            let quad = at / HD4;
            let query = quad * 4u + i;
            if (query < QUERIES) {
                var sum = grid[quad * LANES + at % HD4];
                for (var other: u32 = 1u; other < PARTS; other = other + 1u) {
                    sum = sum + grid[quad * LANES + other * HD4 + at % HD4];
                }
                if (P.a > 1u) {
                    V5[partial + query * HD4 + at % HD4] = sum;
                } else {
                    let to = slot / 4u + query_at(kv_head, query) + at % HD4;
                    V5[P.off5 / 4u + to] = sum / total[quad][i] * V1[P.off1 / 4u + to];
                }
            }
        }
    }
}

// Combines the results of the P.a workgroups of `qsa_attention` for a head of keys (x) and
// token (y). Same buffers and parameters.
@compute @workgroup_size(LANES)
fn qsa_attention_join(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let slot = wg.y * P.h;
    let partials = (P.off6 + slot) / 4u + wg.x * P.a * PARTIAL_VEC4S;
    for (var at: u32 = lane; at < QUERIES * HD4; at = at + LANES) {
        let query = at / HD4;
        let ends = partials + QUERY_VEC4S + query / 4u;
        var greatest = LOWEST;
        for (var split: u32 = 0u; split < P.a; split = split + 1u) {
            greatest = max(greatest, V5[ends + split * PARTIAL_VEC4S][query % 4u]);
        }
        var sum = vec4<f32>(0.0);
        var weights = 0.0;
        for (var split: u32 = 0u; split < P.a; split = split + 1u) {
            let from_split = split * PARTIAL_VEC4S;
            let shrink = exp(V5[ends + from_split][query % 4u] - greatest);
            sum = fma(vec4<f32>(shrink), V5[partials + from_split + at], sum);
            weights = fma(shrink, V5[ends + from_split + QUADS][query % 4u], weights);
        }
        let to = slot / 4u + query_at(wg.x, 0u) + at;
        V5[P.off5 / 4u + to] = sum / weights * V1[P.off1 / 4u + to];
    }
}

const INDEX_QUADS: u32 = (INDEX_HEADS + 3u) / 4u;
const INDEX_WAVE: u32 = 8u;
const SCORES: u32 = SCORE_TOKENS * INDEX_QUADS;
const INDEX_STAGED: u32 = SCORES * INDEX_WAVE * 4u;

// By token, quad of heads, column and lane of a vec4: a value of each of the four heads.
var<workgroup> index_queries: array<vec4<f32>, INDEX_STAGED>;

// B0 = iq, B1 = pooled (half floats), B2 = scores [tokens, P.c]. P.b = first position,
// P.d = compress ratio, P.g = tokens, P.off0, P.f0 = 1/sqrt(index key). An invocation per
// block. A token scores the blocks that are complete at its position.
//
// Grid: (blocks / 256, tokens / SCORE_TOKENS).
@compute @workgroup_size(LANES)
fn indexer_scores(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let block = wg.x * LANES + lane;
    let first = wg.y * SCORE_TOKENS;
    var sums = array<vec4<f32>, SCORES>();
    for (var d: u32 = 0u; d < INDEX_VEC4S; d = d + INDEX_WAVE) {
        workgroupBarrier();
        for (var i: u32 = lane; i < SCORES * INDEX_WAVE; i = i + LANES) {
            let column = d + i % INDEX_WAVE;
            let quad = i / INDEX_WAVE % INDEX_QUADS;
            let token = first + i / (INDEX_WAVE * INDEX_QUADS);
            var four = mat4x4<f32>();
            for (var h: u32 = 0u; h < 4u; h = h + 1u) {
                if (quad * 4u + h < INDEX_HEADS && token < P.g && column < INDEX_VEC4S) {
                    four[h] = V0[(P.off0 + token * P.h) / 4u
                        + (quad * 4u + h) * INDEX_VEC4S + column];
                }
            }
            let turned = transpose(four);
            index_queries[i * 4u] = turned[0];
            index_queries[i * 4u + 1u] = turned[1];
            index_queries[i * 4u + 2u] = turned[2];
            index_queries[i * 4u + 3u] = turned[3];
        }
        workgroupBarrier();
        var keys = array<vec4<f32>, INDEX_WAVE>();
        for (var i: u32 = 0u; i < INDEX_WAVE; i = i + 1u) {
            if (d + i < INDEX_VEC4S) {
                keys[i] = halves(H1[block * INDEX_VEC4S + d + i]);
            }
        }
        for (var i: u32 = 0u; i < INDEX_WAVE; i = i + 1u) {
            let key = keys[i];
            for (var t: u32 = 0u; t < SCORES; t = t + 1u) {
                let at = (t * INDEX_WAVE + i) * 4u;
                sums[t] = fma(index_queries[at + 3u], key.wwww,
                    fma(index_queries[at + 2u], key.zzzz,
                    fma(index_queries[at + 1u], key.yyyy,
                    fma(index_queries[at], key.xxxx, sums[t]))));
            }
        }
    }
    for (var t: u32 = 0u; t < SCORE_TOKENS; t = t + 1u) {
        var score = 0.0;
        for (var q: u32 = 0u; q < INDEX_QUADS; q = q + 1u) {
            let heads = max(sums[t * INDEX_QUADS + q], vec4<f32>(0.0));
            score = score + heads.x + heads.y + heads.z + heads.w;
        }
        if (first + t < P.g && block < (P.b + first + t + 1u) / P.d) {
            B2[(first + t) * P.c + block] = bitcast<u32>(score * fp(P.f0));
        }
    }
}
