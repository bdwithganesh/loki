// Last step of an attention head: the sum of the values, weighted.
//
// The lanes of the workgroup share the positions as well as the parts of the vector.
// If each lane went through all positions, a long context would keep the GPU waiting
// for one load after the other.
//
// The kernels define `weighted(t, q)`: values `4 q .. 4 q + 4` of position `t`, times
// the weight of the position.

const VALUE_LANES: u32 = 256u;

var<workgroup> value_sums: array<vec4<f32>, VALUE_LANES>;

// Values `4 lane .. 4 lane + 4` of the sum over `n` positions, for the lanes below
// `quads`.
fn sum_values(lane: u32, n: u32, quads: u32) -> vec4<f32> {
    let shares = VALUE_LANES / quads;
    let share = lane / quads;
    var sum = vec4<f32>(0.0);
    if (share < shares) {
        for (var t: u32 = share; t < n; t = t + shares) {
            sum += weighted(t, lane % quads);
        }
    }
    value_sums[lane] = sum;
    workgroupBarrier();
    if (lane < quads) {
        for (var s: u32 = 1u; s < shares; s = s + 1u) {
            sum += value_sums[s * quads + lane];
        }
    }
    return sum;
}
