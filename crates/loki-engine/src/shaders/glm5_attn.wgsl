// The latent attention of GLM-5.3-Flash as matrix products.
//
// All heads and all tokens attend to the same latent rows, so the scores are the
// product of the queries and the rows, and the results the product of the
// probabilities and the rows. A workgroup of the products handles 16 queries of
// one token and reads each weight once for them.
//
// The token at position `p` attends to its `p + 1` positions as long as they are
// in at most `P.groups` groups of `P.h`. Beyond that it attends to selected
// groups and the unfinished one, listed as positions at `off1`.
//
// Needs heads in multiples of 16 and latents of a multiple of 64 values.

struct OpsParams {
    // Most positions that a token of the dispatch attends to.
    n: u32,
    // Values of a latent row.
    k: u32,
    groups: u32,
    group_size: u32,
    // Queries, positions, results and probabilities of the first token.
    off0: u32,
    off1: u32,
    off2: u32,
    off3: u32,
    off4: u32,
    off5: u32,
    off6: u32,
    off7: u32,
    // Heads.
    a: u32,
    // Words of the probabilities of a head.
    b: u32,
    // The rows in `L` are the attended ones already.
    c: u32,
    first_token: u32,
    tokens: u32,
    n_step: u32,
    // Position of token 0 (not of the first one of the dispatch).
    g: u32,
    h: u32,
    f0: u32,
    f1: u32,
    f2: u32,
    f3: u32,
    step0: u32,
    step1: u32,
    step2: u32,
    step3: u32,
    step4: u32,
    step5: u32,
    step6: u32,
    step7: u32,
};

@group(0) @binding(0) var<uniform> P: OpsParams;
@group(0) @binding(1) var<storage, read_write> S: array<vec4<f32>>;
// Latent rows as half floats.
@group(0) @binding(2) var<storage, read_write> L: array<vec2<u32>>;
// The same buffer as `S`, for the positions.
@group(0) @binding(3) var<storage, read_write> I: array<u32>;

const QUERIES: u32 = 16u;
// Groups of four rows and blocks of 32 columns per workgroup.
const QUADS: u32 = 16u;
const BLOCKS: u32 = 2u;
const LANES: u32 = 32u;

var<workgroup> xs: array<vec4<f32>, 256>;  // BLOCKS * 8 * QUERIES
var<workgroup> parts: array<vec4<f32>, 512>;  // LANES * QUERIES
var<workgroup> reduced: array<f32, 64>;

// Queries are counted over the heads of all tokens of the dispatch.
fn token_of(query: u32) -> u32 {
    return P.first_token + query / P.a;
}

fn attended(token: u32) -> u32 {
    let end = P.g + token + 1u;
    return min(end / P.h, P.groups) * P.h + end % P.h;
}

fn is_listed(token: u32) -> bool {
    return P.c == 0u && (P.g + token + 1u) / P.h > P.groups;
}

// Row of the `j`-th attended position.
fn row(token: u32, listed: bool, j: u32) -> u32 {
    if (listed) {
        return I[P.off1 + token * P.step1 + j] * (P.k / 4u);
    }
    return j * (P.k / 4u);
}

fn query_at(query: u32) -> u32 {
    return (P.off0 + token_of(query) * P.step0 + query % P.a * P.k) / 4u;
}

fn result_at(query: u32) -> u32 {
    return (P.off2 + token_of(query) * P.step2 + query % P.a * P.k) / 4u;
}

fn probs_at(query: u32) -> u32 {
    return (P.off3 + token_of(query) * P.step3 + query % P.a * P.b) / 4u;
}

fn latents(at: u32) -> vec4<f32> {
    let v = L[at];
    return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
}

// Add up the parts of the column blocks: the results of rows `4 q .. 4 q + 4` are
// in `parts[q * BLOCKS * QUERIES + query]` then.
fn add_blocks(lane: u32) {
    for (var i: u32 = lane; i < QUADS * QUERIES; i = i + LANES) {
        let first = i / QUERIES * BLOCKS * QUERIES + i % QUERIES;
        parts[first] += parts[first + QUERIES];
    }
}

// Grid: (queries / 16, positions / 64).
@compute @workgroup_size(LANES)
fn attn_scores(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first = wg.x * QUERIES;
    let quad = wg.y * QUADS + lane / BLOCKS;
    let block = lane % BLOCKS;
    let token = token_of(first);
    let listed = is_listed(token);
    // Whatever is behind the last position is masked later.
    let last = attended(token) - 1u;
    let j = min(vec4<u32>(quad * 4u) + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(last));
    let rows = vec4<u32>(
        row(token, listed, j.x), row(token, listed, j.y),
        row(token, listed, j.z), row(token, listed, j.w));
    var starts: array<u32, QUERIES>;
    for (var q: u32 = 0u; q < QUERIES; q = q + 1u) {
        starts[q] = query_at(first + q);
    }
    var total: array<vec4<f32>, QUERIES>;
    for (var base: u32 = 0u; base < P.k / 4u; base = base + BLOCKS * 8u) {
        for (var i: u32 = lane; i < BLOCKS * 8u * QUERIES; i = i + LANES) {
            xs[i] = S[starts[i % QUERIES] + base + i / QUERIES];
        }
        workgroupBarrier();
        for (var k: u32 = block * 8u; k < block * 8u + 8u; k = k + 1u) {
            let l0 = latents(rows.x + base + k);
            let l1 = latents(rows.y + base + k);
            let l2 = latents(rows.z + base + k);
            let l3 = latents(rows.w + base + k);
            for (var q: u32 = 0u; q < QUERIES; q = q + 1u) {
                let x = xs[k * QUERIES + q];
                total[q] += vec4<f32>(dot(l0, x), dot(l1, x), dot(l2, x), dot(l3, x));
            }
        }
        workgroupBarrier();
    }
    for (var q: u32 = 0u; q < QUERIES; q = q + 1u) {
        parts[lane * QUERIES + q] = total[q];
    }
    workgroupBarrier();
    add_blocks(lane);
    workgroupBarrier();
    let scale = bitcast<f32>(P.f0);
    for (var i: u32 = lane; i < QUADS * QUERIES; i = i + LANES) {
        let q = i % QUERIES;
        S[probs_at(first + q) + wg.y * QUADS + i / QUERIES] =
            scale * parts[i / QUERIES * BLOCKS * QUERIES + q];
    }
}

fn is_attended(i: u32, count: u32) -> vec4<bool> {
    return vec4<u32>(i * 4u) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(count);
}

// Turn the scores of a query into probabilities. Grid: (queries).
@compute @workgroup_size(64)
fn attn_softmax(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let count = attended(token_of(wg.x));
    let at = probs_at(wg.x);
    let end = (P.n + 63u) / 64u * 16u;
    var most = vec4<f32>(-1.0e30);
    for (var i: u32 = lane; i < end; i = i + 64u) {
        most = max(most, select(vec4<f32>(-1.0e30), S[at + i], is_attended(i, count)));
    }
    reduced[lane] = max(max(most.x, most.y), max(most.z, most.w));
    workgroupBarrier();
    if (lane == 0u) {
        for (var i: u32 = 1u; i < 64u; i = i + 1u) {
            reduced[0] = max(reduced[0], reduced[i]);
        }
    }
    let highest = workgroupUniformLoad(&reduced[0]);
    var sum = 0.0;
    for (var i: u32 = lane; i < end; i = i + 64u) {
        let e = select(
            vec4<f32>(0.0), exp(S[at + i] - vec4<f32>(highest)), is_attended(i, count));
        S[at + i] = e;
        sum = sum + dot(e, vec4<f32>(1.0));
    }
    reduced[lane] = sum;
    workgroupBarrier();
    if (lane == 0u) {
        for (var i: u32 = 1u; i < 64u; i = i + 1u) {
            reduced[0] += reduced[i];
        }
    }
    let total = workgroupUniformLoad(&reduced[0]);
    let inverse = select(0.0, 1.0 / total, total > 0.0);
    for (var i: u32 = lane; i < end; i = i + 64u) {
        S[at + i] = S[at + i] * inverse;
    }
}

// Grid: (queries / 16, values per row / 64).
@compute @workgroup_size(LANES)
fn attn_values(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first = wg.x * QUERIES;
    let quad = wg.y * QUADS + lane / BLOCKS;
    let block = lane % BLOCKS;
    let token = token_of(first);
    let listed = is_listed(token);
    let last = attended(token) - 1u;
    var starts: array<u32, QUERIES>;
    for (var q: u32 = 0u; q < QUERIES; q = q + 1u) {
        starts[q] = probs_at(first + q);
    }
    var total: array<vec4<f32>, QUERIES>;
    for (var base: u32 = 0u; base * 4u <= last; base = base + BLOCKS * 8u) {
        for (var i: u32 = lane; i < BLOCKS * 8u * QUERIES; i = i + LANES) {
            xs[i] = S[starts[i % QUERIES] + base + i / QUERIES];
        }
        workgroupBarrier();
        for (var k: u32 = block * 8u; k < block * 8u + 8u; k = k + 1u) {
            // The probabilities behind the last position are zero.
            let j = min(vec4<u32>((base + k) * 4u) + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(last));
            let l0 = latents(row(token, listed, j.x) + quad);
            let l1 = latents(row(token, listed, j.y) + quad);
            let l2 = latents(row(token, listed, j.z) + quad);
            let l3 = latents(row(token, listed, j.w) + quad);
            for (var q: u32 = 0u; q < QUERIES; q = q + 1u) {
                let x = xs[k * QUERIES + q];
                total[q] += l0 * x.x + l1 * x.y + l2 * x.z + l3 * x.w;
            }
        }
        workgroupBarrier();
    }
    for (var q: u32 = 0u; q < QUERIES; q = q + 1u) {
        parts[lane * QUERIES + q] = total[q];
    }
    workgroupBarrier();
    add_blocks(lane);
    workgroupBarrier();
    for (var i: u32 = lane; i < QUADS * QUERIES; i = i + LANES) {
        let q = i % QUERIES;
        S[result_at(first + q) + wg.y * QUADS + i / QUERIES] =
            parts[i / QUERIES * BLOCKS * QUERIES + q];
    }
}
