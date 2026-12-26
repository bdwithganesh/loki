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
@group(0) @binding(2) var<storage, read_write> H1: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> H2: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> H3: array<vec2<u32>>;

fn fp(v: u32) -> f32 { return bitcast<f32>(v); }
fn halves(v: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
}

// ==== kernels ====
// `qwen4_attention.wgsl` uses what is above this line.

var<workgroup> sh_g: array<f32, 256>;
var<workgroup> sh_f: array<f32, 2056>;
var<workgroup> sh_s: f32;
var<workgroup> sh_u: array<u32, 256>;
var<workgroup> sh_h: array<atomic<u32>, 256>;
var<workgroup> sh_v: array<vec4<f32>, 256>;
var<workgroup> sh_key: atomic<u32>;
var<workgroup> sh_idx: atomic<u32>;
// Atomic view of binding 3, used only by `indexer_radix_hist`.
@group(0) @binding(3) var<storage, read_write> A2: array<atomic<u32>>;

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

// ---- Steps that the kernels for few tokens have built in ----
// Mixes the normalized streams of every token (y): the mean of
// sigmoid(up) * xnorm. B0 = up [streams, hidden], B1 = xnorm, B2 = mixed.
// P.n = hidden, P.groups = streams, P.off0..2. Grid x = hidden / 256.
@compute @workgroup_size(64)
fn hc_mix(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let n4 = P.n >> 2u;
    let i = wg.x * 64u + tid;
    if (i >= n4) {
        return;
    }
    let td = wg.y * P.h;
    let up = ((P.off0 + td) >> 2u) + i;
    let xnorm = ((P.off1 + td) >> 2u) + i;
    var acc = vec4<f32>(0.0);
    for (var s: u32 = 0u; s < P.groups; s = s + 1u) {
        acc = acc + V1[xnorm + s * n4] / (vec4<f32>(1.0) + exp(-V0[up + s * n4]));
    }
    V2[((P.off2 + td) >> 2u) + i] = acc / f32(P.groups);
}

// silu(gate) * up of the shared expert for every token (y). B0 = gate, then up,
// B1 = out. P.n = values of each, P.off0..1. Grid x = P.n / 256.
@compute @workgroup_size(64)
fn gated_product(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let n4 = P.n >> 2u;
    let i = wg.x * 64u + tid;
    if (i >= n4) {
        return;
    }
    let td = wg.y * P.h;
    let gate = V0[((P.off0 + td) >> 2u) + i];
    let up = V0[((P.off0 + td) >> 2u) + n4 + i];
    V1[((P.off1 + td) >> 2u) + i] = gate / (vec4<f32>(1.0) + exp(-gate)) * up;
}

// Copies the embedding of every token (y) to all of its streams (x).
// B0 = embeddings [tokens, hidden], B1 = stack. P.n = hidden, P.off0..1.
@compute @workgroup_size(64)
fn embed_streams(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let n4 = P.n >> 2u;
    let row = (P.off0 >> 2u) + wg.y * n4;
    let to = ((P.off1 + wg.y * P.h) >> 2u) + wg.x * n4;
    for (var i: u32 = tid; i < n4; i = i + 64u) {
        V1[to + i] = V0[row + i];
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

// B0 = k_raw, B1 = v_raw, B2 = k_norm, B3 = rotary table, B4 = kv_k (packed 4 x i8),
// B5 = kv_v (packed 4 x i8), B6 = kv_scales [pos, 2 * n_head_kv] f32 absmax.
// P.n = n_head_kv, P.k = hd (multiple of 4, <= 256), P.a = rope_dim, P.b = pos,
// P.c = kvdim, P.off0..2, P.f0 = eps.
@compute @workgroup_size(256)
fn qsa_k_norm_rope_store_i8(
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
    var kval: f32 = 0.0;
    var vval: f32 = 0.0;
    if (tid < hd) {
        kval = rope_from_shared(tid, hd, P.a, pos);
        vval = r1(P.off1 + td + h * hd + tid);
    }
    workgroupBarrier();
    let k_amax = reduce_max_256(abs(kval), tid);
    let v_amax = reduce_max_256(abs(vval), tid);
    if (tid < hd) {
        sh_f[tid] = kval;
        sh_f[256u + tid] = vval;
    }
    workgroupBarrier();
    var k_scale: f32 = 0.0;
    var k_inv: f32 = 0.0;
    if (k_amax > 1.0e-30 && k_amax < 3.0e38) {
        k_scale = k_amax;
        k_inv = 1.0 / k_amax;
    }
    var v_scale: f32 = 0.0;
    var v_inv: f32 = 0.0;
    if (v_amax > 1.0e-30 && v_amax < 3.0e38) {
        v_scale = v_amax;
        v_inv = 1.0 / v_amax;
    }
    if (tid == 0u) {
        let sbase = pos * 2u * P.n;
        B6[sbase + h] = bitcast<u32>(k_scale);
        B6[sbase + P.n + h] = bitcast<u32>(v_scale);
    }
    let words = hd >> 2u;
    if (tid < words) {
        let base = tid * 4u;
        let k4 = vec4<f32>(
            sh_f[base],
            sh_f[base + 1u],
            sh_f[base + 2u],
            sh_f[base + 3u],
        ) * k_inv;
        let v4 = vec4<f32>(
            sh_f[256u + base],
            sh_f[256u + base + 1u],
            sh_f[256u + base + 2u],
            sh_f[256u + base + 3u],
        ) * v_inv;
        let dst = ((pos * P.c + h * hd) >> 2u) + tid;
        B4[dst] = pack4x8snorm(k4);
        B5[dst] = pack4x8snorm(v4);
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
// P.b = first position, P.d = compress ratio, P.off0..2, P.f0 = eps. One workgroup
// per token (y): the token's key enters the ring, and the last token of a block
// writes the normalized mean key of the block. The tokens of a pass that is longer
// than the ring would overwrite keys that others still read: it does the second for
// P.g tokens first (P.f = 1), then the first (P.f = 2).
@compute @workgroup_size(256)
fn indexer_pool(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let k = P.k;
    let ratio = P.d;
    let pos = P.b + wg.y;
    if (P.f == 2u && wg.y + P.e < P.g) {
        return;
    }
    if (tid < k && P.f != 1u) {
        w1(P.off1 + (pos % P.e) * k + tid, r0(P.off0 + wg.y * P.h + tid));
    }
    if ((pos + 1u) % ratio != 0u || P.f == 2u) {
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
// Uses a 4-pass 8-bit (256-bin) shared-memory radix select instead of 32
// bit-by-bit passes, and tracks `gt` across passes to skip a separate pass.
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
    if (k > 0u) {
        // 4-pass 8-bit radix select for the k-th largest score key.
        var prefix: u32 = 0u;
        var mask: u32 = 0u;
        var kleft: u32 = k;
        for (var round: u32 = 0u; round < 4u; round = round + 1u) {
            let sh = 24u - round * 8u;
            atomicStore(&sh_h[tid], 0u);
            workgroupBarrier();
            for (var i: u32 = tid; i < n; i = i + 256u) {
                let key = f32_key(r0(scores + i));
                if ((key & mask) == prefix) {
                    atomicAdd(&sh_h[(key >> sh) & 0xffu], 1u);
                }
            }
            workgroupBarrier();
            sh_u[tid] = atomicLoad(&sh_h[tid]);
            workgroupBarrier();
            if (tid == 0u) {
                var acc: u32 = 0u;
                var chosen: u32 = 0u;
                for (var b: i32 = 255; b >= 0; b = b - 1) {
                    let c = sh_u[u32(b)];
                    if (acc + c >= kleft) {
                        chosen = u32(b);
                        break;
                    }
                    acc = acc + c;
                }
                sh_u[0] = chosen;
                sh_u[1] = acc;
            }
            workgroupBarrier();
            let chosen = sh_u[0];
            let gt_delta = sh_u[1];
            prefix = prefix | (chosen << sh);
            mask = mask | (0xffu << sh);
            kleft = kleft - gt_delta;
        }
        let thr = prefix;
        let tie_quota = kleft;
        let chunk = (n + 255u) / 256u;
        let start = min(tid * chunk, n);
        let end = min(start + chunk, n);
        var gt_local: u32 = 0u;
        var ties_local: u32 = 0u;
        for (var i: u32 = start; i < end; i = i + 1u) {
            let key = f32_key(r0(scores + i));
            if (key > thr) {
                gt_local = gt_local + 1u;
            } else if (key == thr) {
                ties_local = ties_local + 1u;
            }
        }
        sh_u[tid] = ties_local;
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
        var tie_take: u32 = 0u;
        if (ties_before < tie_quota) {
            tie_take = min(ties_local, tie_quota - ties_before);
        }
        let sel = gt_local + tie_take;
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
        var tie_emitted: u32 = 0u;
        for (var i: u32 = start; i < end; i = i + 1u) {
            let key = f32_key(r0(scores + i));
            var chosen = false;
            if (key > thr) {
                chosen = true;
            } else if (key == thr && tie_emitted < tie_take) {
                chosen = true;
                tie_emitted = tie_emitted + 1u;
            }
            if (chosen) {
                for (var r: u32 = 0u; r < ratio; r = r + 1u) {
                    B1[positions + out_idx + r] = i * ratio + r;
                }
                out_idx = out_idx + ratio;
            }
        }
    }
    if (tid == 0u) {
        let tail_base = k * ratio;
        for (var r: u32 = 0u; r < tail_count; r = r + 1u) {
            B1[positions + tail_base + r] = n * ratio + r;
        }
    }
}

// ---- Multi-workgroup 8-bit radix indexer selection ----
// Scratch layout per token at `P.off2 + wg.y * P.h` (400 u32 words):
//   [0..256)   histogram bins
//   [256]      prefix (becomes threshold after 4th pass)
//   [257]      kleft
//   [258]      tie_quota
//   [260..292) per-workgroup tie counts (up to 32 groups)
//   [292..324) per-workgroup strictly-greater counts
//   [324..356) per-workgroup ties prefix sum
//   [356..388) per-workgroup output-block prefix sum
const RADIX_ST_PREFIX: u32 = 256u;
const RADIX_ST_KLEFT: u32 = 257u;
const RADIX_ST_TIE_QUOTA: u32 = 258u;
const RADIX_WG_TIES: u32 = 260u;
const RADIX_WG_GT: u32 = 292u;
const RADIX_WG_TIES_BEFORE: u32 = 324u;
const RADIX_WG_OUT_BEFORE: u32 = 356u;

fn reduce_sum_u32_256(val: u32, tid: u32) -> u32 {
    sh_u[tid] = val;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sh_u[tid] = sh_u[tid] + sh_u[tid + stride];
        }
        workgroupBarrier();
    }
    return sh_u[0];
}

// B2 = scratch. Grid = (1, m). Zeroes histogram and initializes state.
@compute @workgroup_size(256)
fn indexer_radix_init(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let base = P.off2 + wg.y * P.h;
    B2[base + tid] = 0u;
    if (tid == 0u) {
        B2[base + RADIX_ST_PREFIX] = 0u;
        B2[base + RADIX_ST_KLEFT] = P.k;
        B2[base + RADIX_ST_TIE_QUOTA] = P.k;
    }
}

// B0 = scores, A2 = scratch (atomic view). Grid = (P.f, m).
// P.a = ratio, P.b = pos, P.c = blocks stride, P.d = shift, P.e = mask, P.f = groups.
@compute @workgroup_size(256)
fn indexer_radix_hist(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let tokens = P.b + wg.y + 1u;
    let n = tokens / P.a;
    let scores = wg.y * P.c;
    let base = P.off2 + wg.y * P.h;
    let wg_chunk = (n + P.f - 1u) / P.f;
    let wg_start = min(wg.x * wg_chunk, n);
    let wg_end = min(wg_start + wg_chunk, n);
    var prefix: u32 = 0u;
    if (P.e != 0u) {
        prefix = atomicLoad(&A2[base + RADIX_ST_PREFIX]);
    }
    atomicStore(&sh_h[tid], 0u);
    workgroupBarrier();
    for (var i: u32 = wg_start + tid; i < wg_end; i = i + 256u) {
        let key = f32_key(r0(scores + i));
        if ((key & P.e) == prefix) {
            atomicAdd(&sh_h[(key >> P.d) & 0xffu], 1u);
        }
    }
    workgroupBarrier();
    let c = atomicLoad(&sh_h[tid]);
    if (c != 0u) {
        atomicAdd(&A2[base + tid], c);
    }
}

// B2 = scratch. Grid = (1, m). Picks winning byte, updates prefix/kleft, zeroes histogram.
@compute @workgroup_size(256)
fn indexer_radix_step(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let base = P.off2 + wg.y * P.h;
    sh_u[tid] = B2[base + tid];
    B2[base + tid] = 0u;
    workgroupBarrier();
    if (tid == 0u) {
        let kleft = B2[base + RADIX_ST_KLEFT];
        var acc: u32 = 0u;
        var chosen: u32 = 0u;
        for (var b: i32 = 255; b >= 0; b = b - 1) {
            let c = sh_u[u32(b)];
            if (acc + c >= kleft) {
                chosen = u32(b);
                break;
            }
            acc = acc + c;
        }
        B2[base + RADIX_ST_PREFIX] = B2[base + RADIX_ST_PREFIX] | (chosen << P.d);
        let rem = kleft - acc;
        B2[base + RADIX_ST_KLEFT] = rem;
        B2[base + RADIX_ST_TIE_QUOTA] = rem;
    }
}

// B0 = scores, B2 = scratch. Grid = (P.f, m). Counts gt and ties per workgroup slice.
@compute @workgroup_size(256)
fn indexer_radix_count(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let tokens = P.b + wg.y + 1u;
    let n = tokens / P.a;
    let scores = wg.y * P.c;
    let base = P.off2 + wg.y * P.h;
    let thr = B2[base + RADIX_ST_PREFIX];
    let wg_chunk = (n + P.f - 1u) / P.f;
    let wg_start = min(wg.x * wg_chunk, n);
    let wg_end = min(wg_start + wg_chunk, n);
    var gt_local: u32 = 0u;
    var ties_local: u32 = 0u;
    for (var i: u32 = wg_start + tid; i < wg_end; i = i + 256u) {
        let key = f32_key(r0(scores + i));
        if (key > thr) {
            gt_local = gt_local + 1u;
        } else if (key == thr) {
            ties_local = ties_local + 1u;
        }
    }
    let total_gt = reduce_sum_u32_256(gt_local, tid);
    workgroupBarrier();
    let total_ties = reduce_sum_u32_256(ties_local, tid);
    if (tid == 0u) {
        B2[base + RADIX_WG_GT + wg.x] = total_gt;
        B2[base + RADIX_WG_TIES + wg.x] = total_ties;
    }
}

// B2 = scratch. Grid = (1, m). Prefix-sums per-workgroup tie and output-block offsets.
@compute @workgroup_size(256)
fn indexer_radix_prefix(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    if (tid == 0u) {
        let base = P.off2 + wg.y * P.h;
        let tie_quota = B2[base + RADIX_ST_TIE_QUOTA];
        var ties_acc: u32 = 0u;
        var out_acc: u32 = 0u;
        for (var g: u32 = 0u; g < P.f; g = g + 1u) {
            let gt_g = B2[base + RADIX_WG_GT + g];
            let ties_g = B2[base + RADIX_WG_TIES + g];
            B2[base + RADIX_WG_TIES_BEFORE + g] = ties_acc;
            B2[base + RADIX_WG_OUT_BEFORE + g] = out_acc;
            var take_g: u32 = 0u;
            if (ties_acc < tie_quota) {
                take_g = min(ties_g, tie_quota - ties_acc);
            }
            ties_acc = ties_acc + ties_g;
            out_acc = out_acc + gt_g + take_g;
        }
    }
}

// B0 = scores, B1 = scratch (positions at P.off1, radix scratch at P.off2). Grid = (P.f, m).
@compute @workgroup_size(256)
fn indexer_radix_emit(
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
    let base = P.off2 + wg.y * P.h;
    let thr = B1[base + RADIX_ST_PREFIX];
    let tie_quota = B1[base + RADIX_ST_TIE_QUOTA];
    let wg_ties_before = B1[base + RADIX_WG_TIES_BEFORE + wg.x];
    let wg_out_before = B1[base + RADIX_WG_OUT_BEFORE + wg.x];
    let wg_gt = B1[base + RADIX_WG_GT + wg.x];
    let wg_ties = B1[base + RADIX_WG_TIES + wg.x];
    let has_work = wg_gt != 0u || (wg_ties != 0u && wg_ties_before < tie_quota);
    let wg_chunk = (n + P.f - 1u) / P.f;
    let wg_start = min(wg.x * wg_chunk, n);
    let wg_end = min(wg_start + wg_chunk, n);
    let wg_len = wg_end - wg_start;
    let lane_chunk = (wg_len + 255u) / 256u;
    let l_start = min(wg_start + tid * lane_chunk, wg_end);
    let l_end = min(l_start + lane_chunk, wg_end);

    var gt_local: u32 = 0u;
    var ties_local: u32 = 0u;
    if (has_work) {
        for (var i: u32 = l_start; i < l_end; i = i + 1u) {
            let key = f32_key(r0(scores + i));
            if (key > thr) {
                gt_local = gt_local + 1u;
            } else if (key == thr) {
                ties_local = ties_local + 1u;
            }
        }
    }
    sh_u[tid] = ties_local;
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
    let ties_before = wg_ties_before + sh_u[tid];
    var tie_take: u32 = 0u;
    if (ties_before < tie_quota) {
        tie_take = min(ties_local, tie_quota - ties_before);
    }
    let sel = gt_local + tie_take;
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
    var out_idx = (wg_out_before + sh_u[tid]) * ratio;
    var tie_emitted: u32 = 0u;
    if (has_work) {
        for (var i: u32 = l_start; i < l_end; i = i + 1u) {
            let key = f32_key(r0(scores + i));
            var chosen = false;
            if (key > thr) {
                chosen = true;
            } else if (key == thr && tie_emitted < tie_take) {
                chosen = true;
                tie_emitted = tie_emitted + 1u;
            }
            if (chosen) {
                for (var r: u32 = 0u; r < ratio; r = r + 1u) {
                    B1[positions + out_idx + r] = i * ratio + r;
                }
                out_idx = out_idx + ratio;
            }
        }
    }
    if (wg.x + 1u == P.f && tid == 0u) {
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
// for positions after P.a, which the target has not reached. If P.f = 1, the tokens
// are at P.off5 of B3, and the residual streams of the pass in the slots at P.off6.
@compute @workgroup_size(256)
fn mtp_input(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let n = P.n;
    let pos = P.b + wg.y;
    var token = 0u;
    if (P.f == 1u) {
        token = B3[P.off5 + wg.y];
    } else {
        token = B1[P.off0 + pos % P.c];
    }
    let row = token * P.d;
    let stream = wg.x * n;
    let in_slot = P.f == 1u && wg.y > 0u;
    let slot = P.off6 + (wg.y - 1u) * P.h + stream;
    let residual = P.off1 + ((min(pos, P.a) + P.e - 1u) % P.e) * n * P.groups + stream;
    let out = P.off4 + wg.y * P.h + 2u * stream;
    var se: f32 = 0.0;
    var sh: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let block = row + (i / 32u) * 34u;
        let e = b0_f16(0u, block) * f32(b0_i8(b0_byte(0u, block + 2u + i % 32u)));
        var x = 0.0;
        if (in_slot) {
            x = r3(slot + i);
        } else if (pos != 0u) {
            x = r1(residual + i);
        }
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
