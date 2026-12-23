// Elementwise steps of the MiniMax-M3 forward pass on the scratch buffer.
// Offsets and lengths count vec4s; `rows` tokens are stored back to back.

struct OpParams {
    len: u32,
    rows: u32,
    x: u32,
    a: u32,
    b: u32,
    y: u32,
    w: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> P: OpParams;
@group(0) @binding(1) var<storage, read_write> W: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;

const NONE: u32 = 0xffffffffu;
const LIMIT: f32 = 7.0;
const ALPHA: f32 = 1.702;

var<workgroup> squares: array<f32, 64>;

// y = x / sqrt(mean(x^2) + eps) * w, one workgroup per token.
@compute @workgroup_size(64)
fn rms_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if (wg.x >= P.rows) {
        return;
    }
    let first = wg.x * P.len;
    var sum = 0.0;
    for (var i = lane; i < P.len; i = i + 64u) {
        let v = X[P.x + first + i];
        sum = sum + dot(v, v);
    }
    squares[lane] = sum;
    workgroupBarrier();
    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            squares[lane] = squares[lane] + squares[lane + stride];
        }
        workgroupBarrier();
    }
    let scale = 1.0 / sqrt(squares[0] / f32(P.len * 4u) + P.eps);
    for (var i = lane; i < P.len; i = i + 64u) {
        X[P.y + first + i] = X[P.x + first + i] * scale * W[P.w + i];
    }
}

// x += a + b (b optional). Grid: (len / 64, rows).
@compute @workgroup_size(64)
fn residual(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.len || id.y >= P.rows) {
        return;
    }
    let i = id.y * P.len + id.x;
    var add = X[P.a + i];
    if (P.b != NONE) {
        add = add + X[P.b + i];
    }
    X[P.x + i] = X[P.x + i] + add;
}

// y = (clamp(b) + 1) * g * sigmoid(ALPHA * g) with g = min(a, LIMIT). Same grid.
@compute @workgroup_size(64)
fn swiglu(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.len || id.y >= P.rows) {
        return;
    }
    let i = id.y * P.len + id.x;
    let g = min(X[P.a + i], vec4<f32>(LIMIT));
    let u = clamp(X[P.b + i], vec4<f32>(-LIMIT), vec4<f32>(LIMIT));
    X[P.y + i] = (u + 1.0) * g / (1.0 + exp(-ALPHA * g));
}
