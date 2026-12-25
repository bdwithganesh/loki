// The steps of an image encoder that take every row of patch values by itself. The products
// with matrices between them are those of `gemm.wgsl`. Offsets and widths count vec4s.

struct Rows {
    width: u32,
    x_step: u32,
    y_step: u32,
    /// Where a vector begins in `W`, or NONE.
    weight: u32,
    bias: u32,
    /// Subtract the mean.
    center: u32,
    eps: f32,
    /// Limit on the gate and the values that it lets through.
    limit: f32,
};

const NONE: u32 = 0xffffffffu;
const LANES: u32 = 64u;

@group(0) @binding(0) var<uniform> P: Rows;
@group(0) @binding(1) var<storage, read> W: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;

var<workgroup> parts: array<f32, LANES>;

fn bias_at(i: u32) -> vec4<f32> {
    if (P.bias == NONE) {
        return vec4<f32>(0.0);
    }
    return W[P.bias + i];
}

fn sum_of_parts() -> f32 {
    var sum = 0.0;
    for (var i: u32 = 0u; i < LANES; i = i + 1u) {
        sum += parts[i];
    }
    return sum;
}

// Grid: (rows).
@compute @workgroup_size(LANES)
fn normalize(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let source = wg.x * P.x_step;
    let count = f32(P.width * 4u);
    var sum = 0.0;
    for (var i: u32 = lane; i < P.width; i = i + LANES) {
        sum += dot(X[source + i], vec4<f32>(1.0));
    }
    parts[lane] = sum;
    workgroupBarrier();
    let mean = select(0.0, sum_of_parts() / count, P.center == 1u);
    workgroupBarrier();
    sum = 0.0;
    for (var i: u32 = lane; i < P.width; i = i + LANES) {
        let value = X[source + i] - mean;
        sum += dot(value, value);
    }
    parts[lane] = sum;
    workgroupBarrier();
    let scale = inverseSqrt(sum_of_parts() / count + P.eps);
    for (var i: u32 = lane; i < P.width; i = i + LANES) {
        Y[wg.x * P.y_step + i] = (X[source + i] - mean) * scale * W[P.weight + i] + bias_at(i);
    }
}

// Add rows and a bias to what is there. Grid: (rows).
@compute @workgroup_size(LANES)
fn add(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    for (var i: u32 = lane; i < P.width; i = i + LANES) {
        Y[wg.x * P.y_step + i] += X[wg.x * P.x_step + i] + bias_at(i);
    }
}

// Abramowitz & Stegun 7.1.26, as on the processor.
fn erf(x: vec4<f32>) -> vec4<f32> {
    let a = min(abs(x), vec4<f32>(9.0));
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t * (0.254829592 + t * (-0.284496736
        + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return select(vec4<f32>(1.0), vec4<f32>(-1.0), x < vec4<f32>(0.0))
        * (1.0 - poly * exp(-a * a));
}

fn activation(x: vec4<f32>) -> vec4<f32> {
    if (TANH) {
        // Large arguments overflow in some drivers.
        let bent = clamp(0.7978845608 * (x + 0.044715 * x * x * x), vec4<f32>(-20.0), vec4<f32>(20.0));
        return 0.5 * x * (1.0 + tanh(bent));
    }
    return 0.5 * x * (1.0 + erf(x * 0.70710678118));
}

// Apply the function to `Y`, or let the gate in `X`, whose bias is at `P.weight`, decide what
// remains. What pads the rows becomes 0. Grid: (rows).
@compute @workgroup_size(LANES)
fn activate(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    for (var i: u32 = lane; i < P.y_step; i = i + LANES) {
        let at = wg.x * P.y_step + i;
        if (i >= P.width) {
            Y[at] = vec4<f32>(0.0);
            continue;
        }
        let value = Y[at] + bias_at(i);
        if (GATED) {
            var gate = X[wg.x * P.x_step + i];
            if (P.weight != NONE) {
                gate += W[P.weight + i];
            }
            gate = min(gate, vec4<f32>(P.limit));
            let open = gate / (1.0 + exp(min(-gate, vec4<f32>(80.0))));
            Y[at] = open * clamp(value, vec4<f32>(-P.limit), vec4<f32>(P.limit));
        } else {
            Y[at] = activation(value);
        }
    }
}
