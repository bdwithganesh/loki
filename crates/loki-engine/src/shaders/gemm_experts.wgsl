// The experts of a layer for the tokens that they serve, see `gpu_stream.rs`.

struct Params {
    tokens: u32,
    // Unit of `B0` where the routes begin: per token its index and its weight.
    routes: u32,
    n_embd: u32,
    n_ff: u32,
    // Words of `B0` where the matrices begin.
    gate: u32,
    up: u32,
    down: u32,
    activation: u32,
    limit: f32,
    _p0: u32,
    _p1: vec2<u32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> B0: array<vec4<u32>>;
// Inputs `[all tokens, n_embd]` of `gate_up`, `[tokens, n_ff]` of `down`.
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
// Results `[tokens, n_ff]` of `gate_up`, sums `[all tokens, n_embd]` of `down`.
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> TABLES: array<u32>;

var<private> gates: array<vec4<f32>, TOKENS>;

// Index and weight of token `t` of this expert.
fn route(t: u32) -> vec2<u32> {
    let two = B0[P.routes + t / 2u];
    return select(two.zw, two.xy, t % 2u == 0u);
}

// First activations of token `t` of this expert.
fn input_expert(t: u32) -> u32 {
    return route(t).x * (P.n_embd / 4u);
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

// Grid: (tokens / 16, rows / (4 QUADS)).
@compute @workgroup_size(LANES)
fn gate_up(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first_quad = wg.y * QUADS;
    let first_token = wg.x * TOKENS;
    product_gate(lane, first_quad, first_token, P.gate, P.n_embd);
    gates = total;
    product_up(lane, first_quad, first_token, P.up, P.n_embd);
    let q = first_quad + lane;
    if (lane >= QUADS || q * 4u >= P.n_ff) {
        return;
    }
    for (var i: u32 = 0u; i < min(TOKENS, P.tokens - first_token); i = i + 1u) {
        Y[(first_token + i) * (P.n_ff / 4u) + q] = activate(gates[i], total[i]);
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
    let q = first_quad + lane;
    if (lane >= QUADS || q * 4u >= P.n_embd) {
        return;
    }
    for (var i: u32 = 0u; i < min(TOKENS, P.tokens - first_token); i = i + 1u) {
        let to = route(first_token + i);
        Y[to.x * (P.n_embd / 4u) + q] += bitcast<f32>(to.y) * total[i];
    }
}
