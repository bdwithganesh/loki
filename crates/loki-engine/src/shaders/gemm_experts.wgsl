// The experts of a layer for the tokens that they serve, see `gpu_stream.rs`.
//
// The `gates` bring the workgroup memory to 16 KiB, which every Vulkan device has.

struct Params {
    tokens: u32,
    // Word offset in `B0` of the routes: per token its index and its weight.
    routes: u32,
    n_embd: u32,
    n_ff: u32,
    // Word offsets of the matrices in `B0`.
    gate: u32,
    up: u32,
    down: u32,
    activation: u32,
    limit: f32,
    _p0: u32,
    _p1: vec2<u32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> B0: array<u32>;
// Inputs `[all tokens, n_embd]` of `gate_up`, `[tokens, n_ff]` of `down`.
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
// Results `[tokens, n_ff]` of `gate_up`, sums `[all tokens, n_embd]` of `down`.
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> TABLES: array<u32>;

var<workgroup> gates: array<vec4<f32>, 256>;  // QUADS * TOKENS

// First word of the activations of token `t` of this expert.
fn input_expert(t: u32) -> u32 {
    return B0[P.routes + 2u * t] * (P.n_embd / 4u);
}
fn input_hidden(t: u32) -> u32 {
    return t * (P.n_ff / 4u);
}

fn activate(gate: vec4<f32>, up: vec4<f32>) -> vec4<f32> {
    var g = gate;
    var u = up;
    var slope = 1.0;
    if (P.activation != 0u) {
        g = min(g, vec4<f32>(P.limit));
        u = clamp(u, vec4<f32>(-P.limit), vec4<f32>(P.limit));
    }
    if (P.activation == 2u) {
        u = u + vec4<f32>(1.0);
        slope = 1.702;
    }
    return g / (vec4<f32>(1.0) + exp(-slope * g)) * u;
}

// Grid: (tokens / 16, rows / 64).
@compute @workgroup_size(LANES)
fn gate_up(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first_quad = wg.y * QUADS;
    let first_token = wg.x * TOKENS;
    product_gate(lane, first_quad, first_token, P.gate, P.n_embd);
    for (var i: u32 = lane; i < QUADS * TOKENS; i = i + LANES) {
        gates[i] = parts[i / TOKENS * BLOCKS * TOKENS + i % TOKENS];
    }
    product_up(lane, first_quad, first_token, P.up, P.n_embd);
    for (var i: u32 = lane; i < QUADS * TOKENS; i = i + LANES) {
        let t = first_token + i % TOKENS;
        let q = first_quad + i / TOKENS;
        if (t < P.tokens && q * 4u < P.n_ff) {
            let up = parts[i / TOKENS * BLOCKS * TOKENS + i % TOKENS];
            Y[t * (P.n_ff / 4u) + q] = activate(gates[i], up);
        }
    }
}

// Add the weighted results to the sums of the tokens.
@compute @workgroup_size(LANES)
fn down(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first_quad = wg.y * QUADS;
    let first_token = wg.x * TOKENS;
    product_down(lane, first_quad, first_token, P.down, P.n_ff);
    for (var i: u32 = lane; i < QUADS * TOKENS; i = i + LANES) {
        let t = first_token + i % TOKENS;
        let q = first_quad + i / TOKENS;
        if (t < P.tokens && q * 4u < P.n_embd) {
            let route = P.routes + 2u * t;
            let weight = bitcast<f32>(B0[route + 1u]);
            Y[B0[route] * (P.n_embd / 4u) + q] +=
                weight * parts[i / TOKENS * BLOCKS * TOKENS + i % TOKENS];
        }
    }
}
