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

var<workgroup> sh_g: array<f32, 256>;
var<workgroup> sh_f: array<f32, 2056>;
var<workgroup> sh_s: f32;
var<workgroup> sh_u: array<u32, 256>;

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
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sh_g[tid] = sh_g[tid] + sh_g[tid + stride];
        }
        workgroupBarrier();
    }
    let r = sh_g[0];
    workgroupBarrier();
    return r;
}

fn reduce_max_256(v: f32, tid: u32) -> f32 {
    sh_g[tid] = v;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sh_g[tid] = max(sh_g[tid], sh_g[tid + stride]);
        }
        workgroupBarrier();
    }
    let r = sh_g[0];
    workgroupBarrier();
    return r;
}

// RoPE partial rotation from a shared head-sized source row `sh_f[0..hd]`
// into `dst_base + d`; `src` must be in sh_f. Only threads with tid < hd
// write. Caller guarantees rope_dim <= hd.
fn rope_from_shared(tid: u32, hd: u32, rope_dim: u32, pos: f32, inv_base: u32) -> f32 {
    let half = rope_dim / 2u;
    let v = sh_f[tid];
    if (tid >= rope_dim) {
        return v;
    }
    let is_lo = tid < half;
    let j = select(tid - half, tid, is_lo);
    let partner = select(tid - half, tid + half, is_lo);
    let pv = sh_f[partner];
    let angle = pos * r3(inv_base + j);
    let c = cos(angle);
    let s = sin(angle);
    if (is_lo) {
        return v * c - pv * s;
    }
    return v * c + pv * s;
}

// Could not pass buffer selection to a helper; RoPE uses B3 as inv_freq in
// all norm+rope kernels below. This variant reads inv_freq from B2.
fn rope_from_shared_b2(tid: u32, hd: u32, rope_dim: u32, pos: f32, inv_base: u32) -> f32 {
    let half = rope_dim / 2u;
    let v = sh_f[tid];
    if (tid >= rope_dim) {
        return v;
    }
    let is_lo = tid < half;
    let j = select(tid - half, tid, is_lo);
    let partner = select(tid - half, tid + half, is_lo);
    let pv = sh_f[partner];
    let angle = pos * r2(inv_base + j);
    let c = cos(angle);
    let s = sin(angle);
    if (is_lo) {
        return v * c - pv * s;
    }
    return v * c + pv * s;
}

// ---- Embedding / token row gather ----
// B0 = token_embd weights (Q8_0), B1 = out 4-stream stack. P.n = hidden (cols),
// P.a = token, P.groups = streams, P.off0 = weight word offset,
// P.off1 = stack float offset. Writes all streams in one dispatch.
@compute @workgroup_size(256)
fn embed_row_q8_0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) {
        return;
    }
    let nblocks = P.n >> 5u;
    let rb = P.off0 + (P.a * nblocks * 34u) / 4u;
    let blk = i >> 5u;
    let inb = i & 31u;
    let d = b0_f16(rb, blk * 34u);
    let q = b0_i8(b0_byte(rb, blk * 34u + 2u + inb));
    let val = d * f32(q);
    for (var s: u32 = 0u; s < P.groups; s = s + 1u) {
        w1(P.off1 + s * P.n + i, val);
    }
}

// B0 = token_embd weights (F32 words), B1 = out 4-stream stack.
// P.n = hidden, P.a = token, P.groups = streams, P.off0 = weight word offset,
// P.off1 = stack float offset.
@compute @workgroup_size(256)
fn embed_row_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) {
        return;
    }
    let val = r0(P.off0 + P.a * P.n + i);
    for (var s: u32 = 0u; s < P.groups; s = s + 1u) {
        w1(P.off1 + s * P.n + i, val);
    }
}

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

// B0 = in, B1 = out. P.n = heads, P.k = head_dim, P.off0/1 offsets,
// P.f0 = eps, P.f1 = post scale. One workgroup per head.
@compute @workgroup_size(256)
fn l2norm_heads(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let h = wg.x;
    if (h >= P.n) {
        return;
    }
    let hd = P.k;
    let base = h * hd;
    let td = wg.y * P.h;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < hd; i = i + 256u) {
        let x = r0(P.off0 + td + base + i);
        ss = ss + x * x;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total + fp(P.f0));
    // P.b > 0 selects a two-segment scale: heads < P.b use f1, others 1.0
    // (GDN query heads normalized+scaled, key heads only normalized).
    let scale = select(select(1.0, fp(P.f1), P.b == 0u), fp(P.f1), h < P.b);
    for (var i: u32 = tid; i < hd; i = i + 256u) {
        w1(P.off1 + td + base + i, r0(P.off0 + td + base + i) * inv * scale);
    }
}

// ---- GDN ----
// B0 = qkv_raw, B1 = conv history (this layer), B2 = out conv, B3 = taps,
// B4 = perm u32. P.n = channels, P.a = value_start, P.b = hd, P.off0..4.
@compute @workgroup_size(256)
fn gdn_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= P.n) {
        return;
    }
    var raw_row = c;
    if (c >= P.a) {
        let r = c - P.a;
        raw_row = P.a + B4[r / P.b] * P.b + (r % P.b);
    }
    let nt = max(P.g, 1u);
    for (var t: u32 = 0u; t < nt; t = t + 1u) {
        let td = t * P.h;
        let x = r0(P.off0 + td + raw_row);
        let t0 = r3(P.off3 + c * 4u);
        let t1 = r3(P.off3 + c * 4u + 1u);
        let t2 = r3(P.off3 + c * 4u + 2u);
        let t3 = r3(P.off3 + c * 4u + 3u);
        let hb = P.off1 + c * 3u;
        let h0 = r1(hb);
        let h1 = r1(hb + 1u);
        let h2 = r1(hb + 2u);
        let y = t0 * h0 + t1 * h1 + t2 * h2 + t3 * x;
        w1(hb, h1);
        w1(hb + 1u, h2);
        w1(hb + 2u, x);
        w2(P.off2 + td + c, silu(y));
    }
}

// B0 = scratch (q|k|v|beta_alpha), B1 = GDN state, B2 = aux (ssm_a, dt_bias),
// B3 = perm u32. Computes per-head gates inline (no separate gates dispatch).
// P.k = head_dim, P.a = per_key (v_heads / k_heads), P.n = v_heads,
// P.off0 = q, P.off1 = k, P.off2 = v, P.off3 = beta_alpha_raw,
// P.off4 = state, P.off5 = out, P.off6 = ssm_a, P.off7 = dt_bias.
// One workgroup per value head.
@compute @workgroup_size(128)
fn gdn_delta(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let vh = wg.x;
    if (vh >= P.n) {
        return;
    }
    let tid = lid3.x;
    let hd = P.k;
    let kh = vh / P.a;
    let ph = B3[vh];
    let sb = P.off4 + vh * hd * hd;
    let nt = max(P.g, 1u);
    for (var t: u32 = 0u; t < nt; t = t + 1u) {
        let td = t * P.h;
        let a_raw = r0(P.off3 + td + P.n + ph);
        let b_raw = r0(P.off3 + td + ph);
        let g = r2(P.off6 + vh) * softplus(a_raw + r2(P.off7 + vh));
        let beta_t = sigmoid(b_raw);
        let decay = exp(g);
        let qb = P.off0 + td + kh * hd;
        let kb = P.off1 + td + kh * hd;
        let vb = P.off2 + td + vh * hd;
        let ob = P.off5 + td + vh * hd;
        for (var i: u32 = tid; i < hd; i = i + 128u) {
            var kv: f32 = 0.0;
            for (var d: u32 = 0u; d < hd; d = d + 1u) {
                let idx = sb + d * hd + i;
                let s = r1(idx) * decay;
                w1(idx, s);
                kv = kv + s * r0(kb + d);
            }
            let delta = (r0(vb + i) - kv) * beta_t;
            var o: f32 = 0.0;
            for (var d: u32 = 0u; d < hd; d = d + 1u) {
                let idx = sb + d * hd + i;
                let ns = r1(idx) + r0(kb + d) * delta;
                w1(idx, ns);
                o = o + ns * r0(qb + d);
            }
            w0(ob + i, o);
        }
    }
}

// B0 = core, B1 = qkv_raw, B2 = ssm_norm, B3 = perm u32, B4 = out x_tiled.
// P.n = v_heads, P.k = hd, P.a = k_heads, P.c = z start (value_start + vdim),
// P.off0..4, P.f0 = eps. One workgroup per stored tiled value head.
@compute @workgroup_size(256)
fn gdn_out_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let t = wg.x;
    if (t >= P.n) {
        return;
    }
    let td = wg.y * P.h;
    let hd = P.k;
    let per_key = P.n / P.a;
    let grouped = (t % P.a) * per_key + t / P.a;
    let cbase = P.off0 + td + grouped * hd;
    var ss: f32 = 0.0;
    for (var d: u32 = tid; d < hd; d = d + 256u) {
        let x = r0(cbase + d);
        ss = ss + x * x;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(hd) + fp(P.f0));
    let zbase = P.off1 + td + P.c + B3[grouped] * hd;
    for (var d: u32 = tid; d < hd; d = d + 256u) {
        let x = r0(cbase + d);
        let z = r1(zbase + d);
        w4(P.off4 + td + t * hd + d, x * inv * r2(P.off2 + d) * sigmoid(z));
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
    let n = P.n;
    let td = wg.y * P.h;
    let base = s * n;
    let scale = 2.0 * sigmoid(r4(P.off3 + td + s) / f32(P.groups));
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let v = r0(P.off0 + td + base + i) + r1(P.off1 + td + i) * scale;
        w0(P.off0 + td + base + i, v);
        ss = ss + v * v;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(n) + fp(P.f0));
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let v = r0(P.off0 + td + base + i);
        w3(P.off2 + td + base + i, v * inv * r2(P.off4 + base + i));
    }
}

// ---- PLE (CPU table lookup, GPU projections / conv / injection) ----
// B0 = key, B1 = norm_key, B2 = stack, B3 = norm_query, B4 = out gate.
// P.n = hidden, P.groups = streams, P.off0..4, P.f0 = eps,
// P.f1 = 1 / sqrt(hidden). One workgroup per stream.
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
    let base = s * n;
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
    var dot: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let kn = r0(P.off0 + base + i) * invk * r1(P.off1 + base + i);
        let qn = r2(P.off2 + base + i) * invq * r3(P.off3 + base + i);
        dot = dot + kn * qn;
    }
    let td = reduce_sum_256(dot, tid);
    if (tid == 0u) {
        let g = td * fp(P.f1);
        var gate = 0.0;
        if (g != 0.0) {
            let root = sqrt(max(abs(g), 1e-6));
            gate = select(-root, root, g > 0.0);
        }
        w4(P.off4 + s, sigmoid(gate));
    }
}

// B0 = value, B1 = gate [streams], B2 = norm_conv, B3 = out gated,
// B4 = out gated_normed. P.n = hidden, P.groups = streams, P.off0..4,
// P.f0 = eps. One workgroup per stream.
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
    let base = s * n;
    let g = r1(P.off1 + s);
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let v = g * r0(P.off0 + i);
        ss = ss + v * v;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(n) + fp(P.f0));
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let v = g * r0(P.off0 + i);
        w3(P.off3 + base + i, v);
        w4(P.off4 + base + i, v * inv * r2(P.off2 + base + i));
    }
}

// B0 = gated_normed, B1 = gated, B2 = taps, B3 = conv history, B4 = stack.
// P.n = width, P.a = dilation, P.c = history length per channel (3*dilation),
// P.off0..4.
@compute @workgroup_size(256)
fn ple_conv_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= P.n) {
        return;
    }
    let x = r0(P.off0 + c);
    let dil = P.a;
    let hlen = P.c;
    let hb = P.off3 + c * hlen;
    let t0 = r2(P.off2 + c * 4u);
    let t1 = r2(P.off2 + c * 4u + 1u);
    let t2 = r2(P.off2 + c * 4u + 2u);
    let t3 = r2(P.off2 + c * 4u + 3u);
    let y = t0 * r3(hb) + t1 * r3(hb + dil) + t2 * r3(hb + 2u * dil) + t3 * x;
    for (var j: u32 = 0u; j + 1u < hlen; j = j + 1u) {
        w3(hb + j, r3(hb + j + 1u));
    }
    w3(hb + hlen - 1u, x);
    w4(P.off4 + c, r4(P.off4 + c) + r1(P.off1 + c) + silu(y));
}

// ---- sparse (QSA) attention ----
// B0 = q_gate_raw, B1 = q_norm, B2 = inv_freq, B3 = out q, B4 = out gate.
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
    let posf = f32(P.b + wg.y);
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
        let v = rope_from_shared_b2(tid, hd, P.a, posf, P.off2);
        w3(P.off3 + td + h * hd + tid, v);
        w4(P.off4 + td + h * hd + tid, sigmoid(r0(src + hd + tid)));
    }
    workgroupBarrier();
}

// B0 = k_raw, B1 = v_raw, B2 = k_norm, B3 = inv_freq, B4 = kv_k, B5 = kv_v.
// P.n = n_head_kv, P.k = hd, P.a = rope_dim, P.b = pos, P.c = kvdim,
// P.off0..5, P.f0 = eps.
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
    if (tid < hd) {
        let v = rope_from_shared(tid, hd, P.a, f32(pos), P.off3);
        let dst = P.off4 + pos * P.c + h * hd + tid;
        w4(dst, v);
        w5(P.off5 + pos * P.c + h * hd + tid, r1(P.off1 + td + h * hd + tid));
    }
    workgroupBarrier();
}

// B0 = iq_raw, B1 = index_q_norm, B2 = inv_freq, B3 = out iq.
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
    let posf = f32(P.b + wg.y);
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
        let v = rope_from_shared_b2(tid, hd, P.a, posf, P.off2);
        w3(P.off3 + td + h * hd + tid, v);
    }
    workgroupBarrier();
}

// B0 = ik_raw, B1 = tail_sum, B2 = index_k_norm, B3 = inv_freq, B4 = pooled.
// P.k = idim, P.a = rope_dim, P.b = block_start_pos, P.c = write flag,
// P.d = compress ratio, P.e = block index, P.off0..4, P.f0 = eps.
// Single workgroup.
@compute @workgroup_size(256)
fn indexer_tail_pool(
    @builtin(local_invocation_index) tid: u32,
) {
    let k = P.k;
    var new_sum = 0.0;
    var mean = 0.0;
    if (tid < k) {
        new_sum = r1(P.off1 + tid) + r0(P.off0 + tid);
        mean = new_sum / f32(P.d);
    }
    // RMS norm over the mean vector (computed unconditionally).
    var ss: f32 = 0.0;
    if (tid < k) {
        ss = mean * mean;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(k) + fp(P.f0));
    if (tid < k) {
        sh_f[tid] = mean * inv * r2(P.off2 + tid);
    }
    workgroupBarrier();
    if (P.c == 1u) {
        if (tid < k) {
            let v = rope_from_shared(tid, k, P.a, f32(P.b), P.off3);
            w4(P.off4 + P.e * k + tid, v);
            w1(P.off1 + tid, 0.0);
        }
    } else {
        if (tid < k) {
            w1(P.off1 + tid, new_sum);
        }
    }
    workgroupBarrier();
}

// B0 = iq, B1 = pooled, B2 = scores. P.n = blocks, P.k = idim,
// P.a = iheads, P.off0..2, P.f0 = 1/sqrt(idim). One workgroup per block.
@compute @workgroup_size(256)
fn indexer_scores(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let b = wg.x;
    if (b >= P.n) {
        return;
    }
    let k = P.k;
    if (tid == 0u) {
        sh_s = 0.0;
    }
    workgroupBarrier();
    for (var h: u32 = 0u; h < P.a; h = h + 1u) {
        var part: f32 = 0.0;
        if (tid < k) {
            part = r0(P.off0 + h * k + tid) * r1(P.off1 + b * k + tid);
        }
        let dot = reduce_sum_256(part, tid);
        if (tid == 0u) {
            sh_s = sh_s + max(dot, 0.0);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        w2(P.off2 + b, sh_s * fp(P.f0));
    }
}

// B0 = q, B1 = gate_sig, B2 = kv_k, B3 = kv_v, B4 = attended positions u32,
// B5 = out attn_out. P.n = n_attended, P.k = hd, P.a = n_head,
// P.b = n_head_kv, P.c = kvdim, P.off0..5, P.f0 = 1/sqrt(hd),
// P.f1 != 0 selects indirect positions via B4, otherwise positions are 0..n-1.
// One workgroup per query head; hd <= 256, n_attended <= 2056.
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
    let td = wg.y * P.h;
    let natt = P.n + wg.y;
    let group = P.a / P.b;
    let kvh = h / group;
    let qb = P.off0 + td + h * hd;
    let kb = P.off2 + kvh * hd;
    let vb = P.off3 + kvh * hd;
    let gate_b = P.off1 + td + h * hd;
    let out_b = P.off5 + td + h * hd;
    let gid = tid >> 5u;
    let lane = tid & 31u;
    let indirect = bitcast<u32>(P.f1) != 0u;
    // Phase 1: scores for 8 positions per iteration (one 32-lane group each).
    var base_j: u32 = 0u;
    for (; base_j < natt; base_j = base_j + 8u) {
        let j = base_j + gid;
        var part: f32 = 0.0;
        if (j < natt) {
            let pos = select(j, B4[P.off4 + j], indirect);
            for (var m: u32 = 0u; m < 8u; m = m + 1u) {
                let d = lane * 8u + m;
                if (d < hd) {
                    part = part + r0(qb + d) * r2(kb + pos * P.c + d);
                }
            }
        }
        sh_g[tid] = part;
        workgroupBarrier();
        for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
            if (lane < stride) {
                let idx = gid * 32u + lane;
                sh_g[idx] = sh_g[idx] + sh_g[idx + stride];
            }
            workgroupBarrier();
        }
        if (lane == 0u && j < natt) {
            sh_f[j] = sh_g[gid * 32u] * fp(P.f0);
        }
        workgroupBarrier();
    }
    // Phase 2: softmax over scores.
    var local_max = -1.0e30;
    for (var j: u32 = tid; j < natt; j = j + 256u) {
        local_max = max(local_max, sh_f[j]);
    }
    let maxv = reduce_max_256(local_max, tid);
    var local_sum: f32 = 0.0;
    for (var j: u32 = tid; j < natt; j = j + 256u) {
        let e = exp(sh_f[j] - maxv);
        sh_f[j] = e;
        local_sum = local_sum + e;
    }
    let sumv = reduce_sum_256(local_sum, tid);
    let inv_sum = select(0.0, 1.0 / sumv, sumv > 0.0);
    for (var j: u32 = tid; j < natt; j = j + 256u) {
        sh_f[j] = sh_f[j] * inv_sum;
    }
    workgroupBarrier();
    // Phase 3: weighted V sum, gated.
    if (tid < hd) {
        var acc: f32 = 0.0;
        for (var j: u32 = 0u; j < natt; j = j + 1u) {
            let pos = select(j, B4[P.off4 + j], indirect);
            acc = acc + sh_f[j] * r3(vb + pos * P.c + tid);
        }
        w5(out_b + tid, acc * r1(gate_b + tid));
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
// B2 = top weights f32 [k]. P.n = n_expert, P.a = top_k, P.off0..2, P.h = token
// stride (0 for single token). Single workgroup per token (grid.y = token):
// softmax over all experts then top-k with normalized weights (ties prefer
// lower expert indices; non-finite logits set the flag so the host rejects
// them instead of producing an undefined selection), matching CPU `moe_route`
// for all finite inputs.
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
    var local_max: f32 = bitcast<f32>(0xff800000u);
    var local_bad: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let v = r0(P.off0 + td + i);
        if (v > local_max) {
            local_max = v;
        }
        let bits = bitcast<u32>(v);
        if (((bits >> 23u) & 0xffu) == 0xffu) {
            local_bad = 1.0;
        }
    }
    let maxv = reduce_max_256(local_max, tid);
    let any_bad = reduce_max_256(local_bad, tid);
    var local_sum: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        local_sum = local_sum + exp(r0(P.off0 + td + i) - maxv);
    }
    let sumv = reduce_sum_256(local_sum, tid);
    let inv_sum = select(0.0, 1.0 / sumv, sumv > 0.0);
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let e = exp(r0(P.off0 + td + i) - maxv);
        sh_f[i] = select(e, e * inv_sum, sumv > 0.0);
    }
    workgroupBarrier();
    if (tid == 0u) {
        B1[idx_base + k] = select(0u, 1u, any_bad > 0.5);
        if (any_bad > 0.5) {
            for (var rr: u32 = 0u; rr < k; rr = rr + 1u) {
                B1[idx_base + rr] = 0u;
                w2(w_base + rr, 0.0);
            }
        } else {
            var wsum: f32 = 0.0;
            // Top-k over the shared probabilities with total-order keys and a
            // sentinel (-1.0, below every probability) for selected slots.
            for (var rr: u32 = 0u; rr < k; rr = rr + 1u) {
                var best: f32 = 0.0;
                var best_key: u32 = 0u;
                var best_i: u32 = n;
                for (var i: u32 = 0u; i < n; i = i + 1u) {
                    let v = sh_f[i];
                    let vk = f32_key(v);
                    if (best_i == n || vk > best_key || (vk == best_key && i < best_i)) {
                        best = v;
                        best_key = vk;
                        best_i = i;
                    }
                }
                B1[idx_base + rr] = best_i;
                w2(w_base + rr, best);
                wsum = wsum + best;
                sh_f[best_i] = -1.0;
            }
            if (wsum > 0.0) {
                let inv = 1.0 / wsum;
                for (var rr: u32 = 0u; rr < k; rr = rr + 1u) {
                    w2(w_base + rr, r2(w_base + rr) * inv);
                }
            }
        }
    }
}

// B0 = routed expert down outputs [ranks, hidden], B1 = shared expert down,
// B2 = shared score dot scalar, B3 = routing weights [ranks], B4 = stack,
// B5 = xnorm out, B6 = norm weight (aux). Fuses `moe_combine`, the FFN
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
    let n = P.n;
    let td = wg.y * P.h;
    let base = s * n;
    let inj = 2.0 * sigmoid(r4(P.off7 + td + s) / f32(P.groups));
    let shared_scale = sigmoid(r2(P.off2 + td));
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        var acc = shared_scale * r1(P.off1 + td + i);
        for (var r: u32 = 0u; r < P.a; r = r + 1u) {
            acc = acc + r3(P.off3 + td + r) * r0(P.off0 + td + r * n + i);
        }
        let v = r4(P.off4 + td + base + i) + acc * inj;
        w4(P.off4 + td + base + i, v);
        ss = ss + v * v;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(n) + fp(P.f0));
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let v = r4(P.off4 + td + base + i);
        w5(P.off5 + td + base + i, v * inv * r6(P.off6 + base + i));
    }
}

// GPU-side indexer block selection + attended-position construction.
// B0 = scores [complete_blocks], B1 = positions u32 output.
// P.n = complete_blocks, P.k = budget_blocks, P.a = compress ratio,
// P.b = tail_count, P.c = tail_start, P.off0/1. Emits the same ascending
// attended positions as the CPU `select_indexer_blocks` +
// `indexer_attended_positions` (top-k with ties preferring lower block
// indices, then every token of selected blocks plus the trailing tokens).
@compute @workgroup_size(256)
fn indexer_select_attended(@builtin(local_invocation_index) tid: u32) {
    let n = P.n;
    let k = P.k;
    let ratio = P.a;
    let tail_count = P.b;
    // Radix select the k-th largest score key.
    var prefix: u32 = 0u;
    var kleft: u32 = k;
    for (var bi: i32 = 31; bi >= 0; bi = bi - 1) {
        let sh = u32(bi);
        let bit = 1u << sh;
        let want = (prefix >> sh) | 1u;
        var cnt: f32 = 0.0;
        for (var i: u32 = tid; i < n; i = i + 256u) {
            if ((f32_key(r0(P.off0 + i)) >> sh) == want) {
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
        if (f32_key(r0(P.off0 + i)) > thr) {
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
        if (f32_key(r0(P.off0 + i)) == thr) {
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
        let key = f32_key(r0(P.off0 + i));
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
        let key = f32_key(r0(P.off0 + i));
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
                B1[P.off1 + out_idx + r] = i * ratio + r;
            }
            out_idx = out_idx + ratio;
        }
    }
    if (tid == 0u) {
        let tail_base = k * ratio;
        for (var r: u32 = 0u; r < tail_count; r = r + 1u) {
            B1[P.off1 + tail_base + r] = P.c + r;
        }
    }
}

// B0 = target, P.n = words, P.off0 = word offset. Zero fills f32 words.
@compute @workgroup_size(256)
fn zero_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) {
        return;
    }
    w0(P.off0 + i, 0.0);
}

