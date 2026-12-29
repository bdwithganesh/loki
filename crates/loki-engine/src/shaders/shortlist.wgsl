// The likely tokens of rows of logits, so that the processor does not have to go through all
// of them. The Rust side puts MOST in front, how many a list has room for.
//
// A list has all tokens whose logit is not below a bound, in no order. In front of them is
// a vec4 with their number, the sum of the softmax weights of all tokens relative to the
// largest one, the largest logit and the bound. If there are more tokens than room, the
// number says so.

struct Params {
    // In vec4s: the first row, and the distance to the next one.
    logits: u32,
    logits_step: u32,
    // The same for the lists.
    lists: u32,
    lists_step: u32,
    // Vec4s of a row.
    n: u32,
    // How many tokens a list has at least, up to 1024.
    least: u32,
    // The bound is at least so far below the largest logit.
    reach: f32,
    // Of the weights, or 0 if their sum is not needed.
    inv_temperature: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> act: array<vec4<f32>>;

const LANES: u32 = 256u;
const BINS: u32 = 64u;
const LOWEST: f32 = -3.4e38;

var<workgroup> most: array<f32, LANES>;
var<workgroup> least: array<f32, LANES>;
var<workgroup> sums: array<f32, LANES>;
var<workgroup> bins: array<atomic<u32>, BINS>;
var<workgroup> found: atomic<u32>;
var<workgroup> bound: f32;

// Grid: rows.
@compute @workgroup_size(LANES)
fn shortlist(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = p.logits + wg.x * p.logits_step;
    let list = p.lists + wg.x * p.lists_step;

    // Every lane has the largest logits of four parts of the row.
    var tops = vec4<f32>(LOWEST);
    for (var i: u32 = lane; i < p.n; i = i + LANES) {
        tops = max(tops, act[row + i]);
    }
    most[lane] = max(max(tops.x, tops.y), max(tops.z, tops.w));
    // Of the parts that have any tokens.
    let there = select(tops, vec4<f32>(-LOWEST), tops <= vec4<f32>(LOWEST));
    least[lane] = min(min(there.x, there.y), min(there.z, there.w));
    workgroupBarrier();
    for (var stride: u32 = 64u; stride > 0u; stride = stride >> 2u) {
        if (lane < stride) {
            most[lane] = max(max(most[lane], most[lane + stride]),
                max(most[lane + 2u * stride], most[lane + 3u * stride]));
            least[lane] = min(min(least[lane], least[lane + stride]),
                min(least[lane + 2u * stride], least[lane + 3u * stride]));
        }
        workgroupBarrier();
    }
    let best = most[0];

    // As many parts as tokens are wanted have a logit above the bound, so there are at
    // least as many of them.
    let width = max((best - least[0]) / f32(BINS), 1e-6);
    if (p.least > 0u) {
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            if (tops[i] > LOWEST) {
                let bin = u32(clamp((best - tops[i]) / width, 0.0, f32(BINS - 1u)));
                atomicAdd(&bins[bin], 1u);
            }
        }
    }
    workgroupBarrier();
    if (lane == 0u) {
        var lowest = best - p.reach;
        if (p.least > 0u) {
            var parts: u32 = 0u;
            var last: u32 = 0u;
            for (var bin: u32 = 0u; bin < BINS && parts < p.least; bin = bin + 1u) {
                parts += atomicLoad(&bins[bin]);
                last = bin;
            }
            let enough = best - (f32(last) + 1.01) * width;
            lowest = min(lowest, select(LOWEST, enough, parts >= p.least));
        }
        bound = lowest;
    }
    workgroupBarrier();

    let from_here = bound;
    var sum = 0.0;
    for (var i: u32 = lane; i < p.n; i = i + LANES) {
        let logits = act[row + i];
        let hits = logits >= vec4<f32>(from_here);
        if (any(hits)) {
            for (var j: u32 = 0u; j < 4u; j = j + 1u) {
                if (hits[j]) {
                    let place = atomicAdd(&found, 1u);
                    if (place < MOST) {
                        act[list + 1u + place] = vec4<f32>(f32(4u * i + j), logits[j], 0.0, 0.0);
                    }
                }
            }
        }
        if (p.inv_temperature > 0.0) {
            sum += dot(exp((logits - best) * p.inv_temperature), vec4<f32>(1.0));
        }
    }
    sums[lane] = sum;
    workgroupBarrier();
    for (var stride: u32 = 64u; stride > 0u; stride = stride >> 2u) {
        if (lane < stride) {
            sums[lane] = sums[lane] + sums[lane + stride] + sums[lane + 2u * stride]
                + sums[lane + 3u * stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        act[list] = vec4<f32>(f32(atomicLoad(&found)), sums[0], best, from_here);
    }
}
