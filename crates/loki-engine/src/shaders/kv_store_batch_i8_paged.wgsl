// Paged int8 KV store (batched prefill/verify path), one token per wg.y.
//
// wg.x selects 0..n_head_kv = K heads, n_head_kv..2*n_head_kv = V heads.
// Same quantization arithmetic as `kv_store_batch_i8.wgsl`; only addressing
// changes. Page layout (u32 words):
//   [K rows: P * k_words_tok][V rows: P * v_words_tok]
//   [K scales: n_head_kv * P][V scales: n_head_kv * P][pad]

struct Params {
    k_in: u32,
    v_in: u32,
    k_words_tok: u32,
    v_words_tok: u32,
    n_head_kv: u32,
    key_dim: u32,
    value_dim: u32,
    table_base: u32,
    page_words: u32,
    page_shift: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    _pad4: u32,
    _pad5: u32,
};

struct BatchState {
    start_pos: u32,
    tokens: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: BatchState;
@group(0) @binding(5) var<storage, read_write> pool: array<u32>;
@group(0) @binding(6) var<storage, read> page_table: array<u32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let tok = wg.y;
    if (tok >= state.tokens) {
        return;
    }
    let lid = lid3.x;
    let is_v = wg.x >= p.n_head_kv;
    let h = select(wg.x, wg.x - p.n_head_kv, is_v);
    let pos = state.start_pos + tok;
    let head_dim = select(p.key_dim, p.value_dim, is_v);
    let words_per_token = select(p.k_words_tok, p.v_words_tok, is_v);
    let in_base = select(p.k_in, p.v_in, is_v) + tok * (words_per_token * 4u) + h * head_dim;
    let p_size = 1u << p.page_shift;
    let mask = p_size - 1u;
    let page_v_off = p_size * p.k_words_tok;
    let page_ks_off = p_size * (p.k_words_tok + p.v_words_tok);
    let page_vs_off = page_ks_off + p.n_head_kv * p_size;
    let slot = page_table[p.table_base + (pos >> p.page_shift)];
    let off = pos & mask;
    let page_base = slot * p.page_words;

    var amax: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= head_dim) {
            break;
        }
        amax = max(amax, abs(act[in_base + i]));
        i = i + 256u;
    }
    red[lid] = amax;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = max(red[lid], red[lid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let amaxv = red[0];

    var stored: f32 = 0.0;
    var inv: f32 = 0.0;
    if (amaxv > 1.0e-30 && amaxv < 3.0e38) {
        stored = amaxv;
        inv = 127.0 / amaxv;
    }
    if (lid == 0u) {
        let scale_word = select(page_ks_off, page_vs_off, is_v) + h * p_size + off;
        pool[page_base + scale_word] = bitcast<u32>(stored);
    }

    let word_count = head_dim >> 2u;
    var w: u32 = lid;
    loop {
        if (w >= word_count) {
            break;
        }
        var word: u32 = 0u;
        var j: u32 = 0u;
        loop {
            if (j >= 4u) {
                break;
            }
            let x = act[in_base + w * 4u + j];
            let q = i32(clamp(round(x * inv), -127.0, 127.0));
            word = word | ((bitcast<u32>(q) & 0xffu) << (j * 8u));
            j = j + 1u;
        }
        let data_word = select(off * p.k_words_tok, page_v_off + off * p.v_words_tok, is_v)
            + h * word_count + w;
        pool[page_base + data_word] = word;
        w = w + 256u;
    }
}
