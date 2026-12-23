// Qwen4 (`qwen4exp`) GPU elementwise, recurrent-state, attention and MoE
// helper kernels. Every entry point uses the shared Qwen4 ops binding layout:
//   binding 0: uniform OpsParams (32 u32 words)
//   bindings 1..8 (B0..B7): storage buffers (f32 values are bitcast u32 words;
//   permutation tables and attended-position lists are plain u32 words)
// which lets the Rust side reuse one bind-group layout and pipeline layout for
// all entry points. Buffer roles are documented on every entry point.

struct OpsParams {
    n: u32,
    k: u32,
    groups: u32,
    group_size: u32,
    off0: u32,
    off1: u32,
    off2: u32,
    off3: u32,
    off4: u32,
    off5: u32,
    off6: u32,
    off7: u32,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
    f0: u32,
    f1: u32,
    f2: u32,
    f3: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
    _p6: u32,
    _p7: u32,
};

@group(0) @binding(0) var<uniform> P: OpsParams;
@group(0) @binding(1) var<storage, read_write> B0: array<u32>;
@group(0) @binding(2) var<storage, read_write> B1: array<u32>;
@group(0) @binding(3) var<storage, read_write> B2: array<u32>;
@group(0) @binding(4) var<storage, read_write> B3: array<u32>;
@group(0) @binding(5) var<storage, read_write> B4: array<u32>;
@group(0) @binding(6) var<storage, read_write> B5: array<u32>;
@group(0) @binding(7) var<storage, read_write> B6: array<u32>;
@group(0) @binding(8) var<storage, read_write> B7: array<u32>;
// vec4 views of the same bindings (an entry point uses one view per binding).
@group(0) @binding(1) var<storage, read_write> V0: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> V1: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> V2: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> V3: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> V4: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> V5: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> V6: array<vec4<f32>>;
// Four half floats per element.
@group(0) @binding(3) var<storage, read_write> H2: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> H3: array<vec2<u32>>;

var<workgroup> sh_g: array<f32, 256>;
var<workgroup> sh_f: array<f32, 2056>;
var<workgroup> sh_s: f32;
var<workgroup> sh_u: array<u32, 256>;
var<workgroup> sh_v: array<vec4<f32>, 256>;
var<workgroup> sh_key: atomic<u32>;
var<workgroup> sh_idx: atomic<u32>;

// Recurrent inputs live in rings indexed by position, so dropping rejected
// tokens only moves the position back. Rings hold the history a kernel reads
// plus the last `RECENT_POSITIONS` positions (same constant on the host).
const RECENT_POSITIONS: u32 = 16u;

fn r0(i: u32) -> f32 { return bitcast<f32>(B0[i]); }
fn r1(i: u32) -> f32 { return bitcast<f32>(B1[i]); }
fn r2(i: u32) -> f32 { return bitcast<f32>(B2[i]); }
fn r3(i: u32) -> f32 { return bitcast<f32>(B3[i]); }
fn r4(i: u32) -> f32 { return bitcast<f32>(B4[i]); }
fn r5(i: u32) -> f32 { return bitcast<f32>(B5[i]); }
fn r6(i: u32) -> f32 { return bitcast<f32>(B6[i]); }
fn r7(i: u32) -> f32 { return bitcast<f32>(B7[i]); }
fn w0(i: u32, v: f32) { B0[i] = bitcast<u32>(v); }
fn w1(i: u32, v: f32) { B1[i] = bitcast<u32>(v); }
fn w2(i: u32, v: f32) { B2[i] = bitcast<u32>(v); }
fn w3(i: u32, v: f32) { B3[i] = bitcast<u32>(v); }
fn w4(i: u32, v: f32) { B4[i] = bitcast<u32>(v); }
fn w5(i: u32, v: f32) { B5[i] = bitcast<u32>(v); }
fn w6(i: u32, v: f32) { B6[i] = bitcast<u32>(v); }
fn w7(i: u32, v: f32) { B7[i] = bitcast<u32>(v); }

fn fp(v: u32) -> f32 { return bitcast<f32>(v); }
fn halves(v: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
}
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn silu(x: f32) -> f32 { return x * sigmoid(x); }
fn softplus(x: f32) -> f32 {
    if (x > 20.0) {
        return x;
    }
    // Stable log1p(exp(x)) matching the CPU `exp(x).ln_1p()` closely: for
    // small u the Taylor series avoids the log(1+u) cancellation error.
    let u = exp(x);
    if (u < 1.0e-3) {
        return u * (1.0 + u * (-0.5 + u * (0.33333334 - 0.25 * u)));
    }
    return log(1.0 + u);
}

// Raw GGUF byte helpers on B0 (word-aligned base + byte offset).
fn b0_byte(base: u32, off: u32) -> u32 {
    return (B0[base + (off >> 2u)] >> ((off & 3u) * 8u)) & 0xffu;
}
fn b0_u16(base: u32, off: u32) -> u32 {
    let w = base + (off >> 2u);
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return B0[w] & 0xffffu;
    }
    if (sh == 16u) {
        return (B0[w] >> 16u) & 0xffffu;
    }
    let lo = B0[w] >> sh;
    let hi = B0[w + 1u] << (32u - sh);
    return (lo | hi) & 0xffffu;
}
fn b0_f16(base: u32, off: u32) -> f32 {
    return unpack2x16float(b0_u16(base, off)).x;
}
fn b0_i8(b: u32) -> i32 {
    let v = i32(b);
    if (b >= 128u) {
        return v - 256;
    }
    return v;
}

fn reduce_sum_256(v: f32, tid: u32) -> f32 {
    sh_g[tid] = v;
    workgroupBarrier();
    if (tid < 16u) {
        var r = sh_g[tid];
        for (var i: u32 = tid + 16u; i < 256u; i = i + 16u) {
            r = r + sh_g[i];
        }
        sh_g[tid] = r;
    }
    workgroupBarrier();
    var r = sh_g[0];
    for (var i: u32 = 1u; i < 16u; i = i + 1u) {
        r = r + sh_g[i];
    }
    workgroupBarrier();
    return r;
}

fn reduce_max_256(v: f32, tid: u32) -> f32 {
    sh_g[tid] = v;
    workgroupBarrier();
    if (tid < 16u) {
        var r = sh_g[tid];
        for (var i: u32 = tid + 16u; i < 256u; i = i + 16u) {
            r = max(r, sh_g[i]);
        }
        sh_g[tid] = r;
    }
    workgroupBarrier();
    var r = sh_g[0];
    for (var i: u32 = 1u; i < 16u; i = i + 1u) {
        r = max(r, sh_g[i]);
    }
    workgroupBarrier();
    return r;
}

// RoPE partial rotation from a shared head-sized source row `sh_f[0..hd]`
// into `dst_base + d`; `src` must be in sh_f. Only threads with tid < hd
// write. Caller guarantees rope_dim <= hd. B3 holds the frequencies, then the
// time, row and column of every position, which take turns by frequency.
fn rope_from_shared(tid: u32, hd: u32, rope_dim: u32, pos: u32) -> f32 {
    let half = rope_dim / 2u;
    let v = sh_f[tid];
    if (tid >= rope_dim) {
        return v;
    }
    let is_lo = tid < half;
    let j = select(tid - half, tid, is_lo);
    let partner = select(tid - half, tid + half, is_lo);
    let pv = sh_f[partner];
    let angle = f32(B3[half + pos * 3u + j % 3u]) * r3(j);
    let c = cos(angle);
    let s = sin(angle);
    if (is_lo) {
        return v * c - pv * s;
    }
    return v * c + pv * s;
}

// The same with the table in B2: a helper cannot choose its buffer.
fn rope_from_shared_b2(tid: u32, hd: u32, rope_dim: u32, pos: u32) -> f32 {
    let half = rope_dim / 2u;
    let v = sh_f[tid];
    if (tid >= rope_dim) {
        return v;
    }
    let is_lo = tid < half;
    let j = select(tid - half, tid, is_lo);
    let partner = select(tid - half, tid + half, is_lo);
    let pv = sh_f[partner];
    let angle = f32(B2[half + pos * 3u + j % 3u]) * r2(j);
    let c = cos(angle);
    let s = sin(angle);
    if (is_lo) {
        return v * c - pv * s;
    }
    return v * c + pv * s;
}

// ---- Norms ----
// B0 = in, B1 = weight, B2 = out. P.groups = groups, P.group_size = gs,
// P.off0/1/2 offsets, P.f0 = eps, P.a == 1 -> repeat weight per group else
// full-length weight. One workgroup per group.
@compute @workgroup_size(256)
fn rms_norm_groups(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let g = wg.x;
    if (g >= P.groups) {
        return;
    }
    let gs = P.group_size;
    let base = g * gs;
    let td = wg.y * P.h;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < gs; i = i + 256u) {
        let x = r0(P.off0 + td + base + i);
        ss = ss + x * x;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(gs) + fp(P.f0));
    for (var i: u32 = tid; i < gs; i = i + 256u) {
        let x = r0(P.off0 + td + base + i);
        let w = select(r1(P.off1 + base + i), r1(P.off1 + i), P.a == 1u);
        w2(P.off2 + td + base + i, x * inv * w);
    }
}

// ---- GDN ----
// Gated delta-rule mixer between its input and output projections: causal
// convolution of queries, keys and values, normalized queries and keys, state
// update, and the normalized, gated output of each value head.
// B0 = scratch: projections (q | k | v | gate) at P.off0, (beta | alpha) at
// P.off3, tiled output at P.off5; B1 = GDN state; B2 = aux: convolution taps at
// P.off2, ssm_a at P.off6, dt_bias at P.off7, output norm at P.group_size;
// B3 = perm u32: stored place of each value head, whose heads of one key head
// are adjacent here and P.n / P.a apart in the projections.
// P.k = head_dim (<= 128), P.a = value heads per key head, P.n = value heads,
// P.f = first position, P.g = tokens, P.f0 / P.f1 = epsilon and query scale,
// P.f2 = epsilon of the output norm.
//
// B1 starts with the ring of convolution inputs at P.off1 [P.groups positions,
// channels], followed by the state matrices at P.off4.
//
// The stored state covers the first P.d tokens of the sequence. The P.b tokens
// between it and this pass are replayed from the journal at P.e, which holds
// (k, v, gates) per head for the last `RECENT_POSITIONS` positions. The state
// is stored again once it covers P.c tokens more (0 = keep the old one), and
// tokens after that point go to the journal, so they can still be dropped.
//
// One workgroup per value head: 32 lanes over vec4 state columns times 8 parts
// of 16 state rows; each lane keeps its 16 values in registers for all tokens.
fn gdn_reduce_parts(tid: u32) {
    workgroupBarrier();
    for (var stride: u32 = 128u; stride >= 32u; stride = stride >> 1u) {
        if (tid < stride) {
            sh_v[tid] = sh_v[tid] + sh_v[tid + stride];
        }
        workgroupBarrier();
    }
}

fn v0_at(i: u32) -> f32 { return V0[i >> 2u][i & 3u]; }
fn v2_at(i: u32) -> f32 { return V2[i >> 2u][i & 3u]; }

// One token of a value head: query, key and value (32 vec4s each).
var<workgroup> sh_c: array<vec4<f32>, 96>;

// Sums of `part` over lanes 0..32 and 32..64, left in sh_g[0] and sh_g[1].
fn gdn_reduce_pair(part: f32, tid: u32) {
    if (tid < 64u) {
        sh_g[tid] = part;
    }
    workgroupBarrier();
    if (tid < 16u) {
        let at = 64u + tid;
        let first = tid * 4u;
        sh_g[at] = sh_g[first] + sh_g[first + 1u] + sh_g[first + 2u] + sh_g[first + 3u];
    }
    workgroupBarrier();
    if (tid < 2u) {
        let first = 64u + tid * 8u;
        sh_g[tid] = (sh_g[first] + sh_g[first + 1u] + sh_g[first + 2u] + sh_g[first + 3u])
            + (sh_g[first + 4u] + sh_g[first + 5u] + sh_g[first + 6u] + sh_g[first + 7u]);
    }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn gdn_step(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let vh = wg.x;
    if (vh >= P.n) {
        return;
    }
    let hd = P.k;
    let cols = hd >> 2u;
    let kh = vh / P.a;
    let ph = B3[vh];
    let sb = (P.off4 + vh * hd * hd) >> 2u;
    let entry_vecs = 2u * cols + 1u;
    let c = tid & 31u;
    let q0 = (tid >> 5u) * 4u;

    // Four channels of the convolution per lane: 32 lanes each for query, key
    // and value.
    let part = tid >> 5u;
    let k_heads = P.n / P.a;
    let channels = 2u * k_heads + P.n;
    let convolves = part < 3u && c < cols;
    var head = part * k_heads + kh;
    var stored = head;
    if (part == 2u) {
        head = 2u * k_heads + vh;
        stored = 2u * k_heads + ph;
    }
    let ring = (P.off1 >> 2u) + head * cols + c;
    let raw = (P.off0 >> 2u) + stored * cols + c;
    var taps: array<vec4<f32>, 4>;
    var h: array<vec4<f32>, 3>;
    if (convolves) {
        let at = (P.off2 >> 2u) + head * hd + c * 4u;
        let a = V2[at];
        let b = V2[at + 1u];
        let d = V2[at + 2u];
        let e = V2[at + 3u];
        taps[0] = vec4<f32>(a.x, b.x, d.x, e.x);
        taps[1] = vec4<f32>(a.y, b.y, d.y, e.y);
        taps[2] = vec4<f32>(a.z, b.z, d.z, e.z);
        taps[3] = vec4<f32>(a.w, b.w, d.w, e.w);
        for (var j: u32 = 0u; j < 3u; j = j + 1u) {
            let back = 3u - j;
            if (P.f >= back) {
                h[j] = V1[ring + ((P.f - back) % P.groups) * channels * cols];
            }
        }
    }
    var state: array<vec4<f32>, 16>;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        if (c < cols && q0 + i < cols) {
            let at = sb + (q0 + i) * hd + c;
            state[i * 4u] = V1[at];
            state[i * 4u + 1u] = V1[at + cols];
            state[i * 4u + 2u] = V1[at + 2u * cols];
            state[i * 4u + 3u] = V1[at + 3u * cols];
        }
    }
    for (var s: u32 = 0u; s < P.b + P.g; s = s + 1u) {
        let replayed = s < P.b;
        let td = (s - P.b) * P.h;
        let entry = (P.e >> 2u) + (((P.d + s) % RECENT_POSITIONS) * P.n + vh) * entry_vecs;
        var k = array<vec4<f32>, 4>();
        var q = array<vec4<f32>, 4>();
        var v = vec4<f32>(0.0);
        var gates = vec2<f32>(0.0);
        if (replayed) {
            for (var i: u32 = 0u; i < 4u; i = i + 1u) {
                if (q0 + i < cols) {
                    k[i] = V1[entry + q0 + i];
                }
            }
            if (c < cols) {
                v = V1[entry + cols + c];
            }
            gates = V1[entry + 2u * cols].xy;
        } else {
            var y = vec4<f32>(0.0);
            if (convolves) {
                let x = V0[raw + (td >> 2u)];
                y = taps[0] * h[0] + taps[1] * h[1] + taps[2] * h[2] + taps[3] * x;
                y = y * (1.0 / (1.0 + exp(-y)));
                h[0] = h[1];
                h[1] = h[2];
                h[2] = x;
                V1[ring + ((P.f + s - P.b) % P.groups) * channels * cols] = x;
            }
            if (part < 3u) {
                sh_c[tid] = y;
            }
            gdn_reduce_pair(dot(y, y), tid);
            let q_scale = 1.0 / sqrt(sh_g[0] + fp(P.f0)) * fp(P.f1);
            let k_scale = 1.0 / sqrt(sh_g[1] + fp(P.f0));
            for (var i: u32 = 0u; i < 4u; i = i + 1u) {
                q[i] = sh_c[q0 + i] * q_scale;
                k[i] = sh_c[32u + q0 + i] * k_scale;
            }
            v = sh_c[64u + c];
            gates = vec2<f32>(v0_at(P.off3 + td + P.n + ph), v0_at(P.off3 + td + ph));
        }
        let beta_t = sigmoid(gates.y);
        let decay = exp(v2_at(P.off6 + vh) * softplus(gates.x + v2_at(P.off7 + vh)));
        var kv = vec4<f32>(0.0);
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let k4 = k[i];
            kv = kv + state[i * 4u] * k4.x + state[i * 4u + 1u] * k4.y
                + state[i * 4u + 2u] * k4.z + state[i * 4u + 3u] * k4.w;
        }
        sh_v[tid] = kv * decay;
        gdn_reduce_parts(tid);
        if (tid < 32u) {
            sh_v[tid] = (v - sh_v[tid]) * beta_t;
        }
        workgroupBarrier();
        let delta = sh_v[c];
        workgroupBarrier();
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let k4 = k[i];
            state[i * 4u] = state[i * 4u] * decay + k4.x * delta;
            state[i * 4u + 1u] = state[i * 4u + 1u] * decay + k4.y * delta;
            state[i * 4u + 2u] = state[i * 4u + 2u] * decay + k4.z * delta;
            state[i * 4u + 3u] = state[i * 4u + 3u] * decay + k4.w * delta;
        }
        if (!replayed) {
            var o = vec4<f32>(0.0);
            for (var i: u32 = 0u; i < 4u; i = i + 1u) {
                let q4 = q[i];
                o = o + state[i * 4u] * q4.x;
                o = o + state[i * 4u + 1u] * q4.y;
                o = o + state[i * 4u + 2u] * q4.z;
                o = o + state[i * 4u + 3u] * q4.w;
            }
            sh_v[tid] = o;
            gdn_reduce_parts(tid);
            // Output norm, gate, and the order of the output projection.
            let core = sh_v[c];
            gdn_reduce_pair(dot(core, core), tid);
            if (tid < cols) {
                let inv = 1.0 / sqrt(sh_g[0] / f32(hd) + fp(P.f2));
                let gate = V0[((P.off0 + td) >> 2u) + (channels + ph) * cols + c];
                let tiled = (vh % P.a) * k_heads + kh;
                V0[((P.off5 + td + tiled * hd) >> 2u) + c] =
                    core * inv * V2[(P.group_size >> 2u) + c] * (1.0 / (1.0 + exp(-gate)));
            }
            workgroupBarrier();
            if (s >= P.c) {
                for (var i: u32 = 0u; i < 4u; i = i + 1u) {
                    if (c == 0u && q0 + i < cols) {
                        V1[entry + q0 + i] = k[i];
                    }
                }
                if (tid < cols) {
                    V1[entry + cols + tid] = v;
                }
                if (tid == 0u) {
                    V1[entry + 2u * cols] = vec4<f32>(gates, 0.0, 0.0);
                }
            }
        }
        if (s + 1u == P.c) {
            for (var i: u32 = 0u; i < 4u; i = i + 1u) {
                if (c < cols && q0 + i < cols) {
                    let at = sb + (q0 + i) * hd + c;
                    V1[at] = state[i * 4u];
                    V1[at + cols] = state[i * 4u + 1u];
                    V1[at + 2u * cols] = state[i * 4u + 2u];
                    V1[at + 3u * cols] = state[i * 4u + 3u];
                }
            }
        }
    }
}

// ---- hyper-connection ----
// Fused hyper-connection write + grouped RMS norm of the updated stack:
// replaces `hc_write` + `rms_norm_groups` with one workgroup per stream.
// B0 = stack, B1 = y, B2 = norm weight (aux), B3 = xnorm, B4 = hc_raw.
// P.n = hidden, P.groups = streams, P.off0 = stack, P.off1 = y,
// P.off2 = xnorm, P.off3 = hc_raw, P.off4 = norm weight, P.f0 = eps.
@compute @workgroup_size(256)
fn hc_write_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let s = wg.x;
    if (s >= P.groups) {
        return;
    }
    let n4 = P.n >> 2u;
    let td = wg.y * P.h;
    let scale = 2.0 * sigmoid(r4(P.off3 + td + s) / f32(P.groups));
    let stack = ((P.off0 + td) >> 2u) + s * n4;
    let y = (P.off1 + td) >> 2u;
    let xnorm = ((P.off2 + td) >> 2u) + s * n4;
    let gain = (P.off4 >> 2u) + s * n4;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < n4; i = i + 256u) {
        let v = V0[stack + i] + V1[y + i] * scale;
        V0[stack + i] = v;
        ss = ss + dot(v, v);
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(P.n) + fp(P.f0));
    for (var i: u32 = tid; i < n4; i = i + 256u) {
        V3[xnorm + i] = V0[stack + i] * inv * V2[gain + i];
    }
}

// ---- PLE (CPU table lookup, GPU projections / conv / injection) ----
// B0 = key, B1 = norm_key, B2 = stack, B3 = norm_query, B4 = out gate.
// P.n = hidden, P.groups = streams, P.off0..4, P.f0 = eps,
// P.f1 = 1 / sqrt(hidden). One workgroup per stream (x) and token (y).
@compute @workgroup_size(256)
fn ple_norm_gate(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let s = wg.x;
    if (s >= P.groups) {
        return;
    }
    let n = P.n;
    let td = wg.y * P.h;
    let gain = s * n;
    let base = td + gain;
    var sk: f32 = 0.0;
    var sq: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let k = r0(P.off0 + base + i);
        let q = r2(P.off2 + base + i);
        sk = sk + k * k;
        sq = sq + q * q;
    }
    let tk = reduce_sum_256(sk, tid);
    let tq = reduce_sum_256(sq, tid);
    let eps = fp(P.f0);
    let invk = 1.0 / sqrt(tk / f32(n) + eps);
    let invq = 1.0 / sqrt(tq / f32(n) + eps);
    var part: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let kn = r0(P.off0 + base + i) * invk * r1(P.off1 + gain + i);
        let qn = r2(P.off2 + base + i) * invq * r3(P.off3 + gain + i);
        part = part + kn * qn;
    }
    let total = reduce_sum_256(part, tid);
    if (tid == 0u) {
        let g = total * fp(P.f1);
        var gate = 0.0;
        if (g != 0.0) {
            let root = sqrt(max(abs(g), 1e-6));
            gate = select(-root, root, g > 0.0);
        }
        w4(P.off4 + td + s, sigmoid(gate));
    }
}

// B0 = value, B1 = gate [streams], B2 = norm_conv, B3 = out gated,
// B4 = out gated_normed. P.n = hidden, P.groups = streams, P.off0..4,
// P.f0 = eps. One workgroup per stream (x) and token (y).
@compute @workgroup_size(256)
fn ple_gate_rmsnorm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let s = wg.x;
    if (s >= P.groups) {
        return;
    }
    let n = P.n;
    let td = wg.y * P.h;
    let gain = s * n;
    let base = td + gain;
    let g = r1(P.off1 + td + s);
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let v = g * r0(P.off0 + td + i);
        ss = ss + v * v;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(n) + fp(P.f0));
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let v = g * r0(P.off0 + td + i);
        w3(P.off3 + base + i, v);
        w4(P.off4 + base + i, v * inv * r2(P.off2 + gain + i));
    }
}

// Value of `B3` for channel c at `back` positions before `pos` in a ring of P.c
// positions of P.n channels; zero before the start of the sequence.
fn ple_past(c: u32, pos: u32, back: u32) -> f32 {
    if (pos < back) {
        return 0.0;
    }
    return r3(P.off3 + ((pos - back) % P.c) * P.n + c);
}

// B0 = gated_normed, B1 = gated, B2 = taps, B3 = input ring, B4 = stack.
// P.n = width, P.a = dilation, P.b = first position, P.c = ring positions,
// P.g = tokens, P.off0..4.
@compute @workgroup_size(256)
fn ple_conv_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= P.n) {
        return;
    }
    let dil = P.a;
    let t0 = r2(P.off2 + c * 4u);
    let t1 = r2(P.off2 + c * 4u + 1u);
    let t2 = r2(P.off2 + c * 4u + 2u);
    let t3 = r2(P.off2 + c * 4u + 3u);
    for (var t: u32 = 0u; t < P.g; t = t + 1u) {
        let at = t * P.h + c;
        let pos = P.b + t;
        let x = r0(P.off0 + at);
        let y = t0 * ple_past(c, pos, 3u * dil) + t1 * ple_past(c, pos, 2u * dil)
            + t2 * ple_past(c, pos, dil) + t3 * x;
        w3(P.off3 + (pos % P.c) * P.n + c, x);
        w4(P.off4 + at, r4(P.off4 + at) + r1(P.off1 + at) + silu(y));
    }
}

// ---- sparse (QSA) attention ----
// B0 = q_gate_raw, B1 = q_norm, B2 = rotary table, B3 = out q, B4 = out gate.
// P.n = n_head, P.k = hd, P.a = rope_dim, P.b = pos, P.off0..4, P.f0 = eps.
// One workgroup per query head.
@compute @workgroup_size(256)
fn qsa_q_norm_rope_gate(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let h = wg.x;
    if (h >= P.n) {
        return;
    }
    let td = wg.y * P.h;
    let hd = P.k;
    let src = P.off0 + td + h * 2u * hd;
    var ss: f32 = 0.0;
    if (tid < hd) {
        let x = r0(src + tid);
        ss = x * x;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(hd) + fp(P.f0));
    if (tid < hd) {
        sh_f[tid] = r0(src + tid) * inv * r1(P.off1 + tid);
    }
    workgroupBarrier();
    if (tid < hd) {
        let v = rope_from_shared_b2(tid, hd, P.a, P.b + wg.y);
        w3(P.off3 + td + h * hd + tid, v);
        w4(P.off4 + td + h * hd + tid, sigmoid(r0(src + hd + tid)));
    }
    workgroupBarrier();
}

// B0 = k_raw, B1 = v_raw, B2 = k_norm, B3 = rotary table, B4 = kv_k, B5 = kv_v
// (half floats). P.n = n_head_kv, P.k = hd, P.a = rope_dim, P.b = pos,
// P.c = kvdim, P.off0..2, P.f0 = eps.
@compute @workgroup_size(256)
fn qsa_k_norm_rope_store(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let h = wg.x;
    if (h >= P.n) {
        return;
    }
    let td = wg.y * P.h;
    let pos = P.b + wg.y;
    let hd = P.k;
    var ss: f32 = 0.0;
    if (tid < hd) {
        let x = r0(P.off0 + td + h * hd + tid);
        ss = x * x;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(hd) + fp(P.f0));
    if (tid < hd) {
        sh_f[tid] = r0(P.off0 + td + h * hd + tid) * inv * r2(P.off2 + tid);
    }
    workgroupBarrier();
    if (tid < hd && (tid & 1u) == 0u) {
        let k = vec2<f32>(
            rope_from_shared(tid, hd, P.a, pos),
            rope_from_shared(tid + 1u, hd, P.a, pos),
        );
        let raw = P.off1 + td + h * hd + tid;
        let dst = (pos * P.c + h * hd + tid) >> 1u;
        B4[dst] = pack2x16float(k);
        B5[dst] = pack2x16float(vec2<f32>(r1(raw), r1(raw + 1u)));
    }
    workgroupBarrier();
}

// B0 = iq_raw, B1 = index_q_norm, B2 = rotary table, B3 = out iq.
// P.n = iheads, P.k = idim, P.a = rope_dim, P.b = pos, P.off0..3, P.f0 = eps.
@compute @workgroup_size(256)
fn indexer_q_norm_rope(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let h = wg.x;
    if (h >= P.n) {
        return;
    }
    let td = wg.y * P.h;
    let hd = P.k;
    var ss: f32 = 0.0;
    if (tid < hd) {
        let x = r0(P.off0 + td + h * hd + tid);
        ss = x * x;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(hd) + fp(P.f0));
    if (tid < hd) {
        sh_f[tid] = r0(P.off0 + td + h * hd + tid) * inv * r1(P.off1 + tid);
    }
    workgroupBarrier();
    if (tid < hd) {
        let v = rope_from_shared_b2(tid, hd, P.a, P.b + wg.y);
        w3(P.off3 + td + h * hd + tid, v);
    }
    workgroupBarrier();
}

// B0 = ik_raw, B1 = ring of raw keys [P.e positions, idim], B2 = index_k_norm,
// B3 = rotary table, B4 = pooled (half floats). P.k = idim, P.a = rope_dim,
// P.b = first position, P.d = compress ratio, P.off0..2, P.f0 = eps. One workgroup per token (y): the
// token's key enters the ring, and the last token of a block writes the
// normalized mean key of the block.
@compute @workgroup_size(256)
fn indexer_pool(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let k = P.k;
    let ratio = P.d;
    let pos = P.b + wg.y;
    if (tid < k) {
        w1(P.off1 + (pos % P.e) * k + tid, r0(P.off0 + wg.y * P.h + tid));
    }
    if ((pos + 1u) % ratio != 0u) {
        return;
    }
    let start = pos + 1u - ratio;
    var mean = 0.0;
    if (tid < k) {
        // Keys of this pass come from the scratch slots: their ring rows are
        // being written by other workgroups.
        for (var p: u32 = start; p <= pos; p = p + 1u) {
            if (p >= P.b) {
                mean = mean + r0(P.off0 + (p - P.b) * P.h + tid);
            } else {
                mean = mean + r1(P.off1 + (p % P.e) * k + tid);
            }
        }
        mean = mean / f32(ratio);
    }
    let total = reduce_sum_256(mean * mean, tid);
    let inv = 1.0 / sqrt(total / f32(k) + fp(P.f0));
    if (tid < k) {
        sh_f[tid] = mean * inv * r2(P.off2 + tid);
    }
    workgroupBarrier();
    if (tid < k && (tid & 1u) == 0u) {
        B4[((pos / ratio) * k + tid) >> 1u] = pack2x16float(vec2<f32>(
            rope_from_shared(tid, k, P.a, start),
            rope_from_shared(tid + 1u, k, P.a, start),
        ));
    }
}

// B0 = iq, B1 = pooled (half floats), B2 = scores [tokens, P.c]. P.k = idim,
// P.a = iheads, P.b = first position, P.d = compress ratio, P.g = tokens, P.off0,
// P.f0 = 1/sqrt(idim). One workgroup per block and token: the x axis holds up to
// `SCORE_ROW` blocks, further blocks follow after the P.g tokens of the y axis. A
// token scores the blocks that are complete at its position.
const SCORE_ROW: u32 = 32768u;
@compute @workgroup_size(256)
fn indexer_scores(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let token = wg.y % P.g;
    let b = wg.x + (wg.y / P.g) * SCORE_ROW;
    if (b >= (P.b + token + 1u) / P.d) {
        return;
    }
    let td = token * P.h;
    let k = P.k;
    if (tid == 0u) {
        sh_s = 0.0;
    }
    workgroupBarrier();
    for (var h: u32 = 0u; h < P.a; h = h + 1u) {
        var part: f32 = 0.0;
        if (tid < k) {
            let at = b * k + tid;
            let key = unpack2x16float(B1[at >> 1u])[at & 1u];
            part = r0(P.off0 + td + h * k + tid) * key;
        }
        let dot = reduce_sum_256(part, tid);
        if (tid == 0u) {
            sh_s = sh_s + max(dot, 0.0);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        w2(token * P.c + b, sh_s * fp(P.f0));
    }
}

// Sum over 16 vec4s from `part` of query (in `sh_v`) times key. All loads are in
// flight together: their latency dominates.
fn attention_score(key: u32, part: u32) -> f32 {
    let k0 = halves(H2[key + 0u]);
    let k1 = halves(H2[key + 1u]);
    let k2 = halves(H2[key + 2u]);
    let k3 = halves(H2[key + 3u]);
    let k4 = halves(H2[key + 4u]);
    let k5 = halves(H2[key + 5u]);
    let k6 = halves(H2[key + 6u]);
    let k7 = halves(H2[key + 7u]);
    let k8 = halves(H2[key + 8u]);
    let k9 = halves(H2[key + 9u]);
    let k10 = halves(H2[key + 10u]);
    let k11 = halves(H2[key + 11u]);
    let k12 = halves(H2[key + 12u]);
    let k13 = halves(H2[key + 13u]);
    let k14 = halves(H2[key + 14u]);
    let k15 = halves(H2[key + 15u]);
    return 0.0
        + dot(k0, sh_v[part + 0u]) + dot(k1, sh_v[part + 1u])
        + dot(k2, sh_v[part + 2u]) + dot(k3, sh_v[part + 3u])
        + dot(k4, sh_v[part + 4u]) + dot(k5, sh_v[part + 5u])
        + dot(k6, sh_v[part + 6u]) + dot(k7, sh_v[part + 7u])
        + dot(k8, sh_v[part + 8u]) + dot(k9, sh_v[part + 9u])
        + dot(k10, sh_v[part + 10u]) + dot(k11, sh_v[part + 11u])
        + dot(k12, sh_v[part + 12u]) + dot(k13, sh_v[part + 13u])
        + dot(k14, sh_v[part + 14u]) + dot(k15, sh_v[part + 15u]);
}

// Position and weight of the attended entry `j`; entries past `natt` weigh nothing.
fn attended(j: u32, natt: u32, positions: u32, indirect: bool) -> vec2<u32> {
    let at = min(j, natt - 1u);
    var pos = at;
    if (indirect) {
        pos = B4[positions + at];
    }
    return vec2<u32>(pos, bitcast<u32>(select(0.0, sh_f[at], j < natt)));
}

// Weighted sum of the values of eight attended entries `j`, `j + 4`, ...
fn attention_values(j: u32, natt: u32, positions: u32, indirect: bool, value: u32) -> vec4<f32> {
    let stride = P.c >> 2u;
    let a0 = attended(j + 0u, natt, positions, indirect);
    let a1 = attended(j + 4u, natt, positions, indirect);
    let a2 = attended(j + 8u, natt, positions, indirect);
    let a3 = attended(j + 12u, natt, positions, indirect);
    let a4 = attended(j + 16u, natt, positions, indirect);
    let a5 = attended(j + 20u, natt, positions, indirect);
    let a6 = attended(j + 24u, natt, positions, indirect);
    let a7 = attended(j + 28u, natt, positions, indirect);
    let v0 = halves(H3[value + a0.x * stride]);
    let v1 = halves(H3[value + a1.x * stride]);
    let v2 = halves(H3[value + a2.x * stride]);
    let v3 = halves(H3[value + a3.x * stride]);
    let v4 = halves(H3[value + a4.x * stride]);
    let v5 = halves(H3[value + a5.x * stride]);
    let v6 = halves(H3[value + a6.x * stride]);
    let v7 = halves(H3[value + a7.x * stride]);
    return v0 * bitcast<f32>(a0.y)
        + v1 * bitcast<f32>(a1.y)
        + v2 * bitcast<f32>(a2.y)
        + v3 * bitcast<f32>(a3.y)
        + v4 * bitcast<f32>(a4.y)
        + v5 * bitcast<f32>(a5.y)
        + v6 * bitcast<f32>(a6.y)
        + v7 * bitcast<f32>(a7.y);
}

// B0 = q, B1 = gate_sig, B2 = kv_k, B3 = kv_v (half floats), B4 = attended
// positions u32, B5 = out attn_out. P.k = hd, P.a = n_head, P.b = n_head_kv,
// P.c = kvdim, P.e = first position, P.off0, 1, 4, 5, P.f0 = 1/sqrt(hd). With P.d == 0 a token
// attends to every position up to its own; otherwise to the positions in B4:
// P.n of selected blocks and those after the last complete block of P.d tokens.
// One workgroup per query head (x) and token (y); hd <= 256 and a multiple of
// four, at most 2056 attended positions.
@compute @workgroup_size(256)
fn qsa_attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let h = wg.x;
    if (h >= P.a) {
        return;
    }
    let hd = P.k;
    let vecs = hd >> 2u;
    let td = wg.y * P.h;
    let pos_end = P.e + wg.y + 1u;
    let indirect = P.d != 0u;
    var natt = pos_end;
    if (indirect) {
        natt = P.n + pos_end % P.d;
    }
    let positions = P.off4 + td;
    let kvh = h / (P.a / P.b);
    let head = td + h * hd;
    // Phase 1: one score per lane and turn.
    if (tid < 64u) {
        var q = vec4<f32>(0.0);
        if (tid < vecs) {
            q = V0[((P.off0 + head) >> 2u) + tid];
        }
        sh_v[tid] = q;
    }
    workgroupBarrier();
    var greatest = -1.0e30;
    for (var j: u32 = tid; j < natt; j = j + 256u) {
        var pos = j;
        if (indirect) {
            pos = B4[positions + j];
        }
        let key = (kvh * hd + pos * P.c) >> 2u;
        var score: f32 = 0.0;
        for (var part: u32 = 0u; part < vecs; part = part + 16u) {
            score = score + attention_score(key + part, part);
        }
        score = score * fp(P.f0);
        greatest = max(greatest, score);
        sh_f[j] = score;
    }
    // Phase 2: softmax over scores.
    let maxv = reduce_max_256(greatest, tid);
    var local_sum: f32 = 0.0;
    for (var j: u32 = tid; j < natt; j = j + 256u) {
        let e = exp(sh_f[j] - maxv);
        sh_f[j] = e;
        local_sum = local_sum + e;
    }
    let sumv = reduce_sum_256(local_sum, tid);
    let inv_sum = select(0.0, 1.0 / sumv, sumv > 0.0);
    // Phase 3: weighted sum of the values, gated. Every fourth entry per lane.
    let i = tid & 63u;
    var acc = vec4<f32>(0.0);
    if (i < vecs) {
        let value = ((kvh * hd) >> 2u) + i;
        for (var j: u32 = tid >> 6u; j < natt; j = j + 32u) {
            acc = acc + attention_values(j, natt, positions, indirect, value);
        }
    }
    sh_v[tid] = acc;
    workgroupBarrier();
    if (tid < vecs) {
        let sum = sh_v[tid] + sh_v[tid + 64u] + sh_v[tid + 128u] + sh_v[tid + 192u];
        V5[((P.off5 + head) >> 2u) + tid] =
            sum * inv_sum * V1[((P.off1 + head) >> 2u) + tid];
    }
}

// ---- MoE ----
// Map an f32 score to an order-preserving u32 key matching Rust `f32::total_cmp`
// (used for deterministic top-k tie/NaN ordering).
fn f32_key(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    if ((b >> 31u) != 0u) {
        return b ^ 0xffffffffu;
    }
    return b ^ 0x80000000u;
}

// B0 = router logits [n], B1 = [k indices, 1 non-finite flag] u32 per token,
// B2 = top weights f32 [k]. P.n = n_expert (<= 256), P.a = top_k (<= 8),
// P.off0..2, P.h = token stride (0 for single token). Single workgroup per token
// (grid.y = token), one lane per expert: softmax over all experts, then top-k
// with normalized weights (ties prefer lower expert indices; non-finite logits
// set the flag so the host rejects them instead of producing an undefined
// selection), matching CPU `moe_route` for all finite inputs.
//
// The top-k ranks by counting: the eight best of every 16 experts, then all
// 128 of these.
@compute @workgroup_size(256)
fn moe_route_select(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let n = P.n;
    let k = P.a;
    let td = wg.y * P.h;
    let idx_base = P.off1 + wg.y * (k + 1u);
    let w_base = P.off2 + td;
    if (tid == 0u) {
        atomicStore(&sh_key, 0u);
        atomicStore(&sh_idx, 0u);
    }
    workgroupBarrier();
    var logit: f32 = 0.0;
    if (tid < n) {
        logit = r0(P.off0 + td + tid);
        atomicMax(&sh_key, f32_key(logit));
        if (((bitcast<u32>(logit) >> 23u) & 0xffu) == 0xffu) {
            atomicStore(&sh_idx, 1u);
        }
    }
    workgroupBarrier();
    if (atomicLoad(&sh_idx) != 0u) {
        if (tid < k) {
            B1[idx_base + tid] = 0u;
            w2(w_base + tid, 0.0);
        }
        if (tid == 0u) {
            B1[idx_base + k] = 1u;
        }
        return;
    }
    // Probabilities up to a factor; lanes without an expert rank last.
    let key = atomicLoad(&sh_key);
    let greatest = bitcast<f32>(select(~key, key ^ 0x80000000u, (key >> 31u) != 0u));
    let p = select(-1.0, exp(logit - greatest), tid < n);
    sh_f[tid] = p;
    workgroupBarrier();
    let block = tid & 0xf0u;
    var rank: u32 = 0u;
    for (var i: u32 = block; i < block + 16u; i = i + 1u) {
        let other = sh_f[i];
        rank = rank + u32(other > p || (other == p && i < tid));
    }
    if (rank < 8u) {
        sh_g[(block >> 1u) + rank] = p;
        sh_u[(block >> 1u) + rank] = tid;
    }
    workgroupBarrier();
    if (tid < 128u) {
        let q = sh_g[tid];
        let expert = sh_u[tid];
        rank = 0u;
        for (var i: u32 = 0u; i < 128u; i = i + 1u) {
            let other = sh_g[i];
            // Candidates of a block are sorted, blocks are in expert order.
            rank = rank + u32(other > q || (other == q && i < tid));
        }
        if (rank < k) {
            B1[idx_base + rank] = expert;
            sh_f[256u + rank] = q;
        }
    }
    workgroupBarrier();
    if (tid < k) {
        var sum: f32 = 0.0;
        for (var i: u32 = 0u; i < k; i = i + 1u) {
            sum = sum + sh_f[256u + i];
        }
        w2(w_base + tid, sh_f[256u + tid] / sum);
    }
    if (tid == 0u) {
        B1[idx_base + k] = 0u;
    }
}

// B0 = routed expert down outputs [ranks, hidden], B1 = shared expert down,
// B2 = shared score dot scalar, B3 = routing weights [ranks], B4 = stack,
// B5 = xnorm out, B6 = norm weight (aux), B7 = hc_raw. Fuses `moe_combine`, the FFN
// hyper-connection write and the next grouped RMS norm into one dispatch per
// stream. P.n = hidden, P.groups = streams, P.a = ranks,
// P.off0..7 = exp_down_tmp, sh_down, dot, top_w, stack, xnorm, norm, hc_raw;
// P.f0 = eps.
@compute @workgroup_size(256)
fn moe_combine_hc_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let s = wg.x;
    if (s >= P.groups) {
        return;
    }
    let n4 = P.n >> 2u;
    let td = wg.y * P.h;
    let inj = 2.0 * sigmoid(r7(P.off7 + td + s) / f32(P.groups));
    let shared_scale = sigmoid(r2(P.off2 + td));
    let down = (P.off0 + td) >> 2u;
    let shexp = (P.off1 + td) >> 2u;
    let stack = ((P.off4 + td) >> 2u) + s * n4;
    let xnorm = ((P.off5 + td) >> 2u) + s * n4;
    let gain = (P.off6 >> 2u) + s * n4;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < n4; i = i + 256u) {
        var acc = shared_scale * V1[shexp + i];
        for (var r: u32 = 0u; r < P.a; r = r + 1u) {
            acc = acc + r3(P.off3 + td + r) * V0[down + r * n4 + i];
        }
        let v = V4[stack + i] + acc * inj;
        V4[stack + i] = v;
        ss = ss + dot(v, v);
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(P.n) + fp(P.f0));
    for (var i: u32 = tid; i < n4; i = i + 256u) {
        V5[xnorm + i] = V4[stack + i] * inv * V6[gain + i];
    }
}

// GPU-side indexer block selection + attended-position construction.
// B0 = scores [tokens, P.c], B1 = positions u32 output.
// P.k = budget_blocks, P.a = compress ratio, P.b = first position, P.off1.
// One workgroup per token (y). Emits the same ascending
// attended positions as the CPU `select_indexer_blocks` +
// `indexer_attended_positions` (top-k with ties preferring lower block
// indices, then every token of selected blocks plus the trailing tokens).
@compute @workgroup_size(256)
fn indexer_select_attended(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let k = P.k;
    let ratio = P.a;
    let tokens = P.b + wg.y + 1u;
    let n = tokens / ratio;
    let tail_count = tokens % ratio;
    let scores = wg.y * P.c;
    let positions = P.off1 + wg.y * P.h;
    // Radix select the k-th largest score key.
    var prefix: u32 = 0u;
    var kleft: u32 = k;
    for (var bi: i32 = 31; bi >= 0; bi = bi - 1) {
        let sh = u32(bi);
        let bit = 1u << sh;
        let want = (prefix >> sh) | 1u;
        var cnt: f32 = 0.0;
        for (var i: u32 = tid; i < n; i = i + 256u) {
            if ((f32_key(r0(scores + i)) >> sh) == want) {
                cnt = cnt + 1.0;
            }
        }
        let ones = u32(reduce_sum_256(cnt, tid));
        if (ones >= kleft) {
            prefix = prefix | bit;
        } else {
            kleft = kleft - ones;
        }
    }
    let thr = prefix;
    var gt_cnt: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        if (f32_key(r0(scores + i)) > thr) {
            gt_cnt = gt_cnt + 1.0;
        }
    }
    let gt = u32(reduce_sum_256(gt_cnt, tid));
    let tie_quota = k - gt;
    let chunk = (n + 255u) / 256u;
    let start = tid * chunk;
    let end = min(start + chunk, n);
    var ties: u32 = 0u;
    for (var i: u32 = start; i < end; i = i + 1u) {
        if (f32_key(r0(scores + i)) == thr) {
            ties = ties + 1u;
        }
    }
    sh_u[tid] = ties;
    workgroupBarrier();
    if (tid == 0u) {
        var acc: u32 = 0u;
        for (var t: u32 = 0u; t < 256u; t = t + 1u) {
            let v = sh_u[t];
            sh_u[t] = acc;
            acc = acc + v;
        }
    }
    workgroupBarrier();
    let ties_before = sh_u[tid];
    var sel: u32 = 0u;
    var tie_local: u32 = 0u;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let key = f32_key(r0(scores + i));
        if (key > thr) {
            sel = sel + 1u;
        } else if (key == thr) {
            if (ties_before + tie_local < tie_quota) {
                sel = sel + 1u;
            }
            tie_local = tie_local + 1u;
        }
    }
    workgroupBarrier();
    sh_u[tid] = sel;
    workgroupBarrier();
    if (tid == 0u) {
        var acc: u32 = 0u;
        for (var t: u32 = 0u; t < 256u; t = t + 1u) {
            let v = sh_u[t];
            sh_u[t] = acc;
            acc = acc + v;
        }
    }
    workgroupBarrier();
    var out_idx = sh_u[tid] * ratio;
    var tie_local2: u32 = 0u;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let key = f32_key(r0(scores + i));
        var chosen = false;
        if (key > thr) {
            chosen = true;
        } else if (key == thr) {
            if (ties_before + tie_local2 < tie_quota) {
                chosen = true;
            }
            tie_local2 = tie_local2 + 1u;
        }
        if (chosen) {
            for (var r: u32 = 0u; r < ratio; r = r + 1u) {
                B1[positions + out_idx + r] = i * ratio + r;
            }
            out_idx = out_idx + ratio;
        }
    }
    if (tid == 0u) {
        let tail_base = k * ratio;
        for (var r: u32 = 0u; r < tail_count; r = r + 1u) {
            B1[positions + tail_base + r] = n * ratio + r;
        }
    }
}

// ---- Next-token prediction block ----
// B0 = raw Q8_0 token embeddings, B1 = draft state (token ring of P.c positions
// at P.off0, residual ring of P.e positions at P.off1), B2 = aux, B3 = out.
// P.n = hidden, P.groups = streams, P.b = first position, P.d = bytes per
// embedding row, P.off2 = embedding norm, P.off3 = residual norm, P.off4 = out,
// P.f0 = eps. One workgroup per stream (x) and token (y) writes the normalized
// embedding of the token followed by a normalized residual stream: the one the
// target left at the previous position (zero before the first), or at P.a - 1
// for positions after P.a, which the target has not reached.
@compute @workgroup_size(256)
fn mtp_input(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let n = P.n;
    let pos = P.b + wg.y;
    let row = B1[P.off0 + pos % P.c] * P.d;
    let stream = wg.x * n;
    let residual = P.off1 + ((min(pos, P.a) + P.e - 1u) % P.e) * n * P.groups + stream;
    let out = P.off4 + wg.y * P.h + 2u * stream;
    var se: f32 = 0.0;
    var sh: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let block = row + (i / 32u) * 34u;
        let e = b0_f16(0u, block) * f32(b0_i8(b0_byte(0u, block + 2u + i % 32u)));
        let x = select(0.0, r1(residual + i), pos != 0u);
        w3(out + i, e);
        w3(out + n + i, x);
        se = se + e * e;
        sh = sh + x * x;
    }
    let te = reduce_sum_256(se, tid);
    let th = reduce_sum_256(sh, tid);
    let ie = 1.0 / sqrt(te / f32(n) + fp(P.f0));
    let ih = 1.0 / sqrt(th / f32(n) + fp(P.f0));
    for (var i: u32 = tid; i < n; i = i + 256u) {
        w3(out + i, r3(out + i) * ie * r2(P.off2 + i));
        w3(out + n + i, r3(out + n + i) * ih * r2(P.off3 + stream + i));
    }
}

// Copies the residual streams of each token to the ring of `mtp_input`.
// B0 = stack, B1 = draft state. P.n = width, P.b = first position,
// P.e = ring positions, P.off0 = stack, P.off1 = residual ring.
@compute @workgroup_size(256)
fn mtp_save_residual(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let n4 = P.n >> 2u;
    let src = (P.off0 + wg.y * P.h) >> 2u;
    let dst = (P.off1 >> 2u) + ((P.b + wg.y) % P.e) * n4;
    for (var i: u32 = wg.x * 256u + tid; i < n4; i = i + P.d * 256u) {
        V1[dst + i] = V0[src + i];
    }
}

// Greedy choice among the first P.n logits (P.off0) of each token (y), first
// step: for every SELECT_SPAN of them (x) the greatest value, its lowest index
// and the sum of exp(value - greatest) go to P.off3. B0 = scratch.
const SELECT_SPAN: u32 = 4096u;

@compute @workgroup_size(256)
fn select_spans(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let end = min((wg.x + 1u) * SELECT_SPAN, P.n);
    let logits = P.off0 + wg.y * P.h;
    var best = bitcast<f32>(0xff800000u);
    var at = wg.x * SELECT_SPAN + tid;
    for (var i: u32 = at; i < end; i = i + 256u) {
        let v = r0(logits + i);
        if (v > best) {
            best = v;
            at = i;
        }
    }
    let top = select_greatest(best, at, tid);
    // Keeps a span without finite values from cancelling to NaN.
    let origin = max(top, -3.0e38);
    var sum: f32 = 0.0;
    for (var i: u32 = wg.x * SELECT_SPAN + tid; i < end; i = i + 256u) {
        sum = sum + exp(r0(logits + i) - origin);
    }
    let token = sh_u[0];
    workgroupBarrier();
    let total = reduce_sum_256(sum, tid);
    if (tid == 0u) {
        let out = P.off3 + wg.y * P.h + wg.x * 3u;
        w0(out, top);
        B0[out + 1u] = token;
        w0(out + 2u, total);
    }
}

// Greatest value of the workgroup; sh_u[0] receives its index. Ties go to the
// lowest index.
fn select_greatest(value: f32, index: u32, tid: u32) -> f32 {
    sh_g[tid] = value;
    sh_u[tid] = index;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            let v = sh_g[tid + stride];
            if (v > sh_g[tid] || (v == sh_g[tid] && sh_u[tid + stride] < sh_u[tid])) {
                sh_g[tid] = v;
                sh_u[tid] = sh_u[tid + stride];
            }
        }
        workgroupBarrier();
    }
    let top = sh_g[0];
    workgroupBarrier();
    return top;
}

// Second step, over at most 256 spans. B1 = draft state: the choice after the
// token at position P.b - 1 + y enters the ring of P.c positions at P.off1 as
// position P.b + y, and its probability the ring at P.off2.
@compute @workgroup_size(256)
fn select_greedy(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let part = P.off3 + wg.y * P.h + tid * 3u;
    let used = tid * SELECT_SPAN < P.n;
    var best = bitcast<f32>(0xff800000u);
    var at: u32 = 0xffffffffu;
    if (used) {
        best = r0(part);
        at = B0[part + 1u];
    }
    let top = select_greatest(best, at, tid);
    let token = sh_u[0];
    workgroupBarrier();
    var sum: f32 = 0.0;
    if (used) {
        sum = r0(part + 2u) * exp(best - top);
    }
    let total = reduce_sum_256(sum, tid);
    if (tid == 0u) {
        let slot = (P.b + wg.y) % P.c;
        B1[P.off1 + slot] = token;
        w1(P.off2 + slot, 1.0 / total);
    }
}
