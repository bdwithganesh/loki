// GLM-5.3-Flash (`glm5-next`) GPU elementwise, mHC, KDA, MLA/indexer,
// MoE-routing and state kernels.
//
// Every entry point shares the GLM5 ops binding layout:
//   binding 0: uniform OpsParams (32 u32 words, dynamic offset)
//   bindings 1..8 (B0..B7): storage buffers (f32 values are bitcast u32 words
//   unless an entry point documents plain u32 data such as position indices).
// Workgroup sizes are 256; reductions use the 256-lane shared scratch.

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
var<workgroup> sh_u: array<u32, 512>;
var<workgroup> sh_s: f32;
var<workgroup> kda_q: array<f32, 128>;
var<workgroup> kda_k: array<f32, 128>;
var<workgroup> kda_decay: array<f32, 128>;
var<workgroup> kda_beta: f32;

fn r0(i: u32) -> f32 {
    return bitcast<f32>(B0[i]);
}
fn r1(i: u32) -> f32 {
    return bitcast<f32>(B1[i]);
}
// Half float `i` of B1.
fn half1(i: u32) -> f32 {
    return unpack2x16float(B1[i >> 1u])[i & 1u];
}
fn r2(i: u32) -> f32 {
    return bitcast<f32>(B2[i]);
}
fn r3(i: u32) -> f32 {
    return bitcast<f32>(B3[i]);
}
fn w0(i: u32, v: f32) {
    B0[i] = bitcast<u32>(v);
}
fn w1(i: u32, v: f32) {
    B1[i] = bitcast<u32>(v);
}
fn w2(i: u32, v: f32) {
    B2[i] = bitcast<u32>(v);
}
fn w3(i: u32, v: f32) {
    B3[i] = bitcast<u32>(v);
}
fn fp(v: u32) -> f32 {
    return bitcast<f32>(v);
}
fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}
fn silu(x: f32) -> f32 {
    return x * sigmoid(x);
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

// Raw byte helpers on B0 (word-aligned base + byte offset).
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

// ---- embedding ----
@compute @workgroup_size(256)
fn embed_q8_0(@builtin(global_invocation_id) gid: vec3<u32>) {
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

@compute @workgroup_size(256)
fn embed_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) {
        return;
    }
    let val = r0(P.off0 + P.a * P.n + i);
    for (var s: u32 = 0u; s < P.groups; s = s + 1u) {
        w1(P.off1 + s * P.n + i, val);
    }
}

// ---- norms ----
// B0 = in, B1 = weight, B2 = out. P.n = len, P.groups = rows, off0/1/2, f0 eps.
@compute @workgroup_size(256)
fn rmsnorm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let row = wg.x;
    if (row >= P.groups) {
        return;
    }
    let n = P.n;
    let base = row * n;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let x = r0(P.off0 + base + i);
        ss = ss + x * x;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(n) + fp(P.f0));
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let x = r0(P.off0 + base + i);
        w2(P.off2 + base + i, x * inv * r1(P.off1 + i));
    }
}

// B0 = in, B1 = out. P.n len, off0/1, f0 eps.
@compute @workgroup_size(256)
fn rmsnorm_unweighted(@builtin(local_invocation_index) tid: u32) {
    let n = P.n;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let x = r0(P.off0 + i);
        ss = ss + x * x;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(n) + fp(P.f0));
    for (var i: u32 = tid; i < n; i = i + 256u) {
        w1(P.off1 + i, r0(P.off0 + i) * inv);
    }
}

// B0 = in, B1 = weight, B2 = bias, B3 = out. P.n len, off0..3, f0 eps.
@compute @workgroup_size(256)
fn layernorm(@builtin(local_invocation_index) tid: u32) {
    let n = P.n;
    var sum: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        sum = sum + r0(P.off0 + i);
    }
    let total = reduce_sum_256(sum, tid);
    let mean = total / f32(n);
    var var_sum: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let d = r0(P.off0 + i) - mean;
        var_sum = var_sum + d * d;
    }
    let vtotal = reduce_sum_256(var_sum, tid);
    let inv = 1.0 / sqrt(vtotal / f32(n) + fp(P.f0));
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let v = (r0(P.off0 + i) - mean) * inv * r1(P.off1 + i) + r2(P.off2 + i);
        w3(P.off3 + i, v);
    }
}

// KDA q/k per-head L2 normalisation + query scale.
// B0 = q/k input, B0 outputs. P.n = heads, P.k = head dim, off0 q_in,
// off1 k_in, off2 q_out, off3 k_out, f0 eps, f1 query scale.
@compute @workgroup_size(256)
fn l2norm_qk(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let h = wg.x;
    if (h >= P.n) {
        return;
    }
    let dim = P.k;
    let base = h * dim;
    var ssq: f32 = 0.0;
    var ssk: f32 = 0.0;
    for (var d: u32 = tid; d < dim; d = d + 256u) {
        let q = r0(P.off0 + base + d);
        let k = r0(P.off1 + base + d);
        ssq = ssq + q * q;
        ssk = ssk + k * k;
    }
    let tq = reduce_sum_256(ssq, tid);
    let tk = reduce_sum_256(ssk, tid);
    let eps = fp(P.f0);
    let invq = 1.0 / sqrt(tq + eps) * fp(P.f1);
    let invk = 1.0 / sqrt(tk + eps);
    for (var d: u32 = tid; d < dim; d = d + 256u) {
        w0(P.off2 + base + d, r0(P.off0 + base + d) * invq);
        w0(P.off3 + base + d, r0(P.off1 + base + d) * invk);
    }
}

// ---- KDA ----
// B0 = raw q|k|v, B1 = taps (aux), B2 = conv history state, B3 = conv out.
// P.n channel count, off0..3; grid covers ceil(n/256).
@compute @workgroup_size(256)
fn kda_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= P.n) {
        return;
    }
    let x = r0(P.off0 + c);
    let t0 = r1(P.off1 + c * 4u);
    let t1 = r1(P.off1 + c * 4u + 1u);
    let t2 = r1(P.off1 + c * 4u + 2u);
    let t3 = r1(P.off1 + c * 4u + 3u);
    let hb = P.off2 + c * 3u;
    let h0 = r2(hb);
    let h1 = r2(hb + 1u);
    let h2 = r2(hb + 2u);
    let y = t0 * h0 + t1 * h1 + t2 * h2 + t3 * x;
    w2(hb, h1);
    w2(hb + 1u, h2);
    w2(hb + 2u, x);
    w3(P.off3 + c, silu(y));
}

// B0 = f, B1 = aux (ssm_a off1, dt_bias off2), B2 = decay out off3.
// P.n total heads*dim, P.a heads, P.k dim, f0 gate lower bound.
@compute @workgroup_size(256)
fn kda_gate_decay(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) {
        return;
    }
    let h = i / P.k;
    let logit = (-r1(P.off1 + h)) * (r0(P.off0 + i) + r1(P.off2 + i));
    let g = fp(P.f0) * sigmoid(logit);
    w2(P.off3 + i, exp(g));
}

// B0 = scratch (q off0, k off1, v off2, decay off3, beta_raw off4, out off5),
// B1 = KDA delta state (absolute offset off6). P.n = heads, P.k = dim.
@compute @workgroup_size(256)
fn kda_delta(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let h = wg.x;
    if (h >= P.n) {
        return;
    }
    let dim = P.k;
    let base = h * dim;
    if (tid < dim) {
        kda_q[tid] = r0(P.off0 + base + tid);
        kda_k[tid] = r0(P.off1 + base + tid);
        kda_decay[tid] = r0(P.off3 + base + tid);
    }
    if (tid == 0u) {
        kda_beta = sigmoid(r0(P.off4 + h));
    }
    workgroupBarrier();
    if (tid < dim) {
        let i = tid;
        let sb = P.off6 + h * dim * dim;
        var mem: f32 = 0.0;
        for (var d: u32 = 0u; d < dim; d = d + 1u) {
            let idx = sb + d * dim + i;
            let s = r1(idx) * kda_decay[d];
            w1(idx, s);
            mem = mem + s * kda_k[d];
        }
        let delta = (r0(P.off2 + base + i) - mem) * kda_beta;
        var o: f32 = 0.0;
        for (var d: u32 = 0u; d < dim; d = d + 1u) {
            let idx = sb + d * dim + i;
            let ns = r1(idx) + kda_k[d] * delta;
            w1(idx, ns);
            o = o + ns * kda_q[d];
        }
        w0(P.off5 + base + i, o);
    }
}

// B0 = core off0, gate raw off1, out off3; B2 = aux ssm_norm off2.
// P.n = heads, P.k = dim, f0 eps.
@compute @workgroup_size(256)
fn kda_gated_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let h = wg.x;
    if (h >= P.n) {
        return;
    }
    let dim = P.k;
    let base = h * dim;
    var ss: f32 = 0.0;
    for (var d: u32 = tid; d < dim; d = d + 256u) {
        let x = r0(P.off0 + base + d);
        ss = ss + x * x;
    }
    let total = reduce_sum_256(ss, tid);
    let inv = 1.0 / sqrt(total / f32(dim) + fp(P.f0));
    for (var d: u32 = tid; d < dim; d = d + 256u) {
        let x = r0(P.off0 + base + d);
        let z = r0(P.off1 + base + d);
        w0(P.off3 + base + d, x * inv * r2(P.off2 + d) * sigmoid(z));
    }
}

// ---- indexer ----
// B0 = scratch (k_norm off0, gates off1); B1 = state (tail_k off2,
// tail_gate off3); B2 = aux ape off5; B3 = idx_keys (half floats).
// P.n = dim, P.groups = kpool, P.a = tail row, P.b = completing, P.c = group idx.
@compute @workgroup_size(256)
fn indexer_update(@builtin(local_invocation_index) tid: u32) {
    let dim = P.n;
    let kpool = P.groups;
    let tail_row = P.a;
    for (var d: u32 = tid; d < dim; d = d + 256u) {
        w1(P.off2 + tail_row * dim + d, r0(P.off0 + d));
        w1(P.off3 + tail_row * dim + d, r0(P.off1 + d));
    }
    workgroupBarrier();
    if (P.b != 0u) {
        for (var d: u32 = tid; d < dim; d = d + 256u) {
            // Two lanes compute the halves of one word.
            var mx: f32 = -1.0e30;
            for (var j: u32 = 0u; j < kpool; j = j + 1u) {
                let logit = r1(P.off3 + j * dim + d) + r2(P.off5 + j * dim + d);
                mx = max(mx, logit);
            }
            var sum: f32 = 0.0;
            for (var j: u32 = 0u; j < kpool; j = j + 1u) {
                let logit = r1(P.off3 + j * dim + d) + r2(P.off5 + j * dim + d);
                sum = sum + exp(logit - mx);
            }
            var acc: f32 = 0.0;
            for (var j: u32 = 0u; j < kpool; j = j + 1u) {
                let logit = r1(P.off3 + j * dim + d) + r2(P.off5 + j * dim + d);
                let w = exp(logit - mx) / sum;
                acc = acc + w * r1(P.off2 + j * dim + d);
            }
            sh_g[d] = acc;
        }
        workgroupBarrier();
        if (tid < dim && (tid & 1u) == 0u) {
            B3[(P.c * dim + tid) >> 1u] = pack2x16float(vec2<f32>(sh_g[tid], sh_g[tid + 1u]));
        }
    }
}

// B0 = q off0, weights off1; B1 = idx_keys (half floats); B2 = scores out.
// P.n = complete groups, P.k = dim, P.a = heads, f0 = 1/sqrt(dim).
@compute @workgroup_size(256)
fn indexer_scores(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let g = wg.x + wg.y * 65535u;
    if (g >= P.n) {
        return;
    }
    let dim = P.k;
    let heads = P.a;
    var acc: f32 = 0.0;
    for (var h: u32 = 0u; h < heads; h = h + 1u) {
        var part: f32 = 0.0;
        if (tid < dim) {
            part = r0(P.off0 + h * dim + tid) * half1(g * dim + tid);
        }
        let dot = reduce_sum_256(part, tid);
        if (tid == 0u) {
            acc = acc + r0(P.off1 + h) * max(dot * fp(P.f0), 0.0);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        w2(g, acc * fp(P.f1));
    }
}

fn f32_key(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    if ((b >> 31u) != 0u) {
        return b ^ 0xffffffffu;
    }
    return b ^ 0x80000000u;
}

// B0 = scores off0; B1 = positions u32 off1.
// P.n = complete groups, P.k = budget groups, P.a = kpool, P.b = tail_count,
// P.c = tail_start.
@compute @workgroup_size(256)
fn indexer_select_attended(@builtin(local_invocation_index) tid: u32) {
    let n = P.n;
    let k = P.k;
    let ratio = P.a;
    let tail_count = P.b;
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

// ---- MLA attention ----
// Collects the attended rows of a latent cache in host memory, which every head
// would read again. B0 = positions u32 off1, B1 = latent cache, B2 = rows out.
// P.n = attended count, P.k = words per row (at most 256), P.c = indirect flag.
@compute @workgroup_size(256)
fn gather_rows(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let j = wg.x;
    if (j >= P.n || tid >= P.k) {
        return;
    }
    var pos = j;
    if (P.c != 0u) {
        pos = B0[P.off1 + j];
    }
    B2[j * P.k + tid] = B1[pos * P.k + tid];
}

// B0 = scratch (q_abs off0, positions u32 off1, agg out off2);
// B1 = latent cache (half floats).
// P.n = attended count, P.k = kv_lora, P.a = heads, P.c = indirect flag,
// f0 = scale.
@compute @workgroup_size(256)
fn mla_attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let h = wg.x;
    if (h >= P.a) {
        return;
    }
    let kv = P.k;
    let natt = P.n;
    let indirect = P.c != 0u;
    let gid = tid >> 5u;
    let lane = tid & 31u;
    let qb = P.off0 + h * kv;
    var base_j: u32 = 0u;
    loop {
        if (base_j >= natt) {
            break;
        }
        let j = base_j + gid;
        var part: f32 = 0.0;
        if (j < natt) {
            var pos = j;
            if (indirect) {
                pos = B0[P.off1 + j];
            }
            for (var d: u32 = lane; d < kv; d = d + 32u) {
                part = part + r0(qb + d) * half1(pos * kv + d);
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
        base_j = base_j + 8u;
    }
    var local_max: f32 = -1.0e30;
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
    for (var d: u32 = tid; d < kv; d = d + 256u) {
        var acc: f32 = 0.0;
        for (var j: u32 = 0u; j < natt; j = j + 1u) {
            var pos = j;
            if (indirect) {
                pos = B0[P.off1 + j];
            }
            acc = acc + sh_f[j] * half1(pos * kv + d);
        }
        w0(P.off2 + h * kv + d, acc);
    }
}

// ---- MoE routing / clamp / combine ----
// B0 = router logits scratch off0; B1 = aux bias off1; B2 = top indices
// scratch off2 (u32); B3 = top weights scratch off3.
// P.n = experts, P.a = top_k, f0 = scale.
@compute @workgroup_size(256)
fn moe_route(@builtin(local_invocation_index) tid: u32) {
    let n = P.n;
    let k = P.a;
    for (var i: u32 = tid; i < n; i = i + 256u) {
        sh_f[i] = sigmoid(r0(P.off0 + i));
        sh_u[i] = 0u;
    }
    workgroupBarrier();
    if (tid == 0u) {
        var wsum: f32 = 0.0;
        for (var rr: u32 = 0u; rr < k; rr = rr + 1u) {
            var best_i: u32 = n;
            var best_key: u32 = 0u;
            var best_score: f32 = 0.0;
            for (var i: u32 = 0u; i < n; i = i + 1u) {
                if (sh_u[i] != 0u) {
                    continue;
                }
                let score = sh_f[i];
                let choice = score + r1(P.off1 + i);
                let key = f32_key(choice);
                if (best_i == n || key > best_key || (key == best_key && i < best_i)) {
                    best_i = i;
                    best_key = key;
                    best_score = score;
                }
            }
            sh_u[best_i] = 1u;
            B2[P.off2 + rr] = best_i;
            w3(P.off3 + rr, best_score);
            wsum = wsum + best_score;
        }
        let inv = 1.0 / (wsum + 1.0e-20);
        let scale = fp(P.f0);
        for (var rr: u32 = 0u; rr < k; rr = rr + 1u) {
            w3(P.off3 + rr, r3(P.off3 + rr) * inv * scale);
        }
    }
}

// B0 = gate off0, up off1, out off2. P.n len, f0 clamp limit.
@compute @workgroup_size(256)
fn clamped_swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) {
        return;
    }
    let lim = fp(P.f0);
    let g = min(r0(P.off0 + i), lim);
    let u = clamp(r1(P.off1 + i), -lim, lim);
    w2(P.off2 + i, silu(g) * u);
}

// B0 = shared out off0, B1 = expert down out [top_k, hidden] off1,
// B2 = top weights off2, B3 = ffn out off3. P.n = hidden, P.a = top_k.
@compute @workgroup_size(256)
fn moe_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = P.n;
    if (i >= n) {
        return;
    }
    var acc = r0(P.off0 + i);
    for (var r: u32 = 0u; r < P.a; r = r + 1u) {
        acc = acc + r2(P.off2 + r) * r1(P.off1 + r * n + i);
    }
    w3(P.off3 + i, acc);
}

// ---- mHC ----
// B0 = scratch (proj off0, pre out off3, post out off4, comb out off5);
// B1 = aux (base off1, scale off2). P.a = sinkhorn iters, P.f0 = eps.
@compute @workgroup_size(256)
fn hc_plan(@builtin(local_invocation_index) tid: u32) {
    if (tid != 0u) {
        return;
    }
    let eps = fp(P.f0);
    let iters = P.a;
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        let pre = sigmoid(r0(P.off0 + s) * r1(P.off2) + r1(P.off1 + s)) + eps;
        w0(P.off3 + s, pre);
        let post = 2.0 * sigmoid(r0(P.off0 + 4u + s) * r1(P.off2 + 1u) + r1(P.off1 + 4u + s));
        w0(P.off4 + s, post);
    }
    var comb: array<f32, 16>;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
        var row: array<f32, 4>;
        var mx: f32 = -1.0e30;
        for (var c: u32 = 0u; c < 4u; c = c + 1u) {
            let idx = 8u + r * 4u + c;
            let v = r0(P.off0 + idx) * r1(P.off2 + 2u) + r1(P.off1 + idx);
            row[c] = v;
            mx = max(mx, v);
        }
        var sum: f32 = 0.0;
        for (var c: u32 = 0u; c < 4u; c = c + 1u) {
            row[c] = exp(row[c] - mx);
            sum = sum + row[c];
        }
        let inv = select(0.0, 1.0 / sum, sum > 0.0);
        for (var c: u32 = 0u; c < 4u; c = c + 1u) {
            comb[r * 4u + c] = row[c] * inv + eps;
        }
    }
    // Initial column pass, then (iters - 1) row/column pass pairs.
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        var sum: f32 = 0.0;
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            sum = sum + comb[r * 4u + c];
        }
        let denom = sum + eps;
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            comb[r * 4u + c] = comb[r * 4u + c] / denom;
        }
    }
    for (var it: u32 = 1u; it < iters; it = it + 1u) {
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            var sum: f32 = 0.0;
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                sum = sum + comb[r * 4u + c];
            }
            let denom = sum + eps;
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                comb[r * 4u + c] = comb[r * 4u + c] / denom;
            }
        }
        for (var c: u32 = 0u; c < 4u; c = c + 1u) {
            var sum: f32 = 0.0;
            for (var r: u32 = 0u; r < 4u; r = r + 1u) {
                sum = sum + comb[r * 4u + c];
            }
            let denom = sum + eps;
            for (var r: u32 = 0u; r < 4u; r = r + 1u) {
                comb[r * 4u + c] = comb[r * 4u + c] / denom;
            }
        }
    }
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        w0(P.off5 + i, comb[i]);
    }
}

// B0 = stack off0, B1 = plan pre off1, B2 = collapsed out off2. P.n hidden.
@compute @workgroup_size(256)
fn hc_collapse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let n = P.n;
    if (d >= n) {
        return;
    }
    var acc: f32 = 0.0;
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        acc = acc + r1(P.off1 + s) * r0(P.off0 + s * n + d);
    }
    w2(P.off2 + d, acc);
}

// B0 = stack in/out off0, B1 = block out off1, B2 = post off2, B3 = comb off3.
// P.n = hidden.
@compute @workgroup_size(256)
fn hc_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let n = P.n;
    if (d >= n) {
        return;
    }
    var res: array<f32, 4>;
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        res[s] = r0(P.off0 + s * n + d);
    }
    let y = r1(P.off1 + d);
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        var acc = r2(P.off2 + s) * y;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            acc = acc + r3(P.off3 + j * 4u + s) * res[j];
        }
        w0(P.off0 + s * n + d, acc);
    }
}

// B0 = stack off0, B1 = mean-collapsed out off1. P.n = hidden.
@compute @workgroup_size(256)
fn stream_mean(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let n = P.n;
    if (d >= n) {
        return;
    }
    var acc: f32 = 0.0;
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        acc = acc + r0(P.off0 + s * n + d);
    }
    w1(P.off1 + d, acc * 0.25);
}

// ---- generic copies / zero ----
// B0 src off0, B1 dst off1 (in half floats, even), P.n len (even).
@compute @workgroup_size(256)
fn store_halves(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x * 2u;
    if (i >= P.n) {
        return;
    }
    let pair = vec2<f32>(r0(P.off0 + i), r0(P.off0 + i + 1u));
    B1[(P.off1 + i) >> 1u] = pack2x16float(pair);
}

// B0 target off0, P.n words, P.a = grid-stride in words (grid_x * 256).
@compute @workgroup_size(256)
fn zero_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let stride = P.a;
    var i = gid.x;
    loop {
        if (i >= P.n) {
            break;
        }
        B0[P.off0 + i] = 0u;
        i = i + stride;
    }
}
