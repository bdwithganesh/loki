//! Long passes: hundreds of prompt tokens at a time.
//!
//! The short passes of the parent module read every weight once for up to eight tokens
//! and fetch the experts of few tokens, which is right for decoding. A prompt gains
//! from more: here the products take 16 tokens per weight (`qwen4_many.wgsl`,
//! `qwen4_experts_many.wgsl`), and an expert that comes over PCIe serves all tokens of
//! the pass that want it (`qwen4_expert_places.wgsl`). The steps between the products
//! are those of short passes, so the sequence state is the same. Results may differ
//! from those of short passes in the last bits, because sums are added up in another
//! order.

use super::*;
use crate::gpu_gemm::{self, Groups};

/// Most tokens of a long pass.
pub(super) const PASS_TOKENS: usize = 512;
/// Fewest tokens for which one is worth it.
const FEWEST_TOKENS: usize = 16;
/// Long passes queued on the GPU at a time: one more than the one it works on.
const MAX_QUEUED: usize = 2;
/// Words for index scores. Few enough tokens at a time that theirs fit.
const SCORE_WORDS: usize = 1 << 22;
/// Vec4s of columns that a dense kernel stages at a time.
const DENSE_STAGE: usize = 32;
/// Invocations and blocks of columns of the workgroups of dense kernels. Many blocks give
/// more of the GPU work on a small matrix, few read the vectors less often.
const DENSE_SHAPES: [(usize, usize); 2] = [(128, 2), (128, 8)];
/// Kernels by weights and shape.
const DENSE_Q8: [&str; 2] = ["many_q8_few_blocks", "many_q8_many_blocks"];
const DENSE_BF16: [&str; 2] = ["many_bf16_few_blocks", "many_bf16_many_blocks"];
const DENSE_F32: [&str; 2] = ["many_f32_few_blocks", "many_f32_many_blocks"];
/// Results (rows times vectors) from which few blocks are enough for a large GPU.
const FEW_BLOCKS_FROM: usize = 1 << 20;
/// Groups of the kernels for experts.
const SIZES: [Groups; 2] = [Groups::Small, Groups::Large];

/// Name of the weights in `weights.wgsl`, and the kernels for experts with them: gate
/// and up, down, both by groups.
type ExpertKernels = (&'static str, [&'static str; 2], [&'static str; 2]);

fn expert_kernels(kind: GemvKind) -> Option<ExpertKernels> {
    macro_rules! kernels {
        ($kind:literal) => {
            Some((
                $kind,
                [
                    concat!("many_gate_up_", $kind, "_small"),
                    concat!("many_gate_up_", $kind, "_large"),
                ],
                [
                    concat!("many_down_", $kind, "_small"),
                    concat!("many_down_", $kind, "_large"),
                ],
            ))
        };
    }
    match kind {
        GemvKind::Q8_0 => kernels!("q8_0"),
        GemvKind::F32 => kernels!("f32"),
        GemvKind::Q4K => kernels!("q4k"),
        GemvKind::Q5K => kernels!("q5k"),
        GemvKind::Q6K => kernels!("q6k"),
        GemvKind::Bf16 | GemvKind::Q8Halves => None,
    }
}

fn pick(names: [&'static str; 2], rows: usize, tokens: usize) -> (&'static str, Groups) {
    let groups = Groups::of(rows, tokens);
    (names[(groups == Groups::Large) as usize], groups)
}

/// First words of what a long pass needs besides [`ScratchOffsets`].
#[derive(Clone, Copy)]
struct Regions {
    /// Rows of the tokens, one after the other.
    embeddings: u32,
    ngrams: u32,
    draft_tokens: u32,
    /// See `qwen4_expert_places.wgsl`.
    order: u32,
    experts: u32,
    items: u32,
    fetch: u32,
    /// In the slot of each token.
    hc_up: u32,
    shared_gate_up: u32,
}

/// What long passes need, before anything is allocated.
pub(super) struct Plan {
    so: ScratchOffsets,
    at: Regions,
    words: u64,
    kinds: Vec<GemvKind>,
}

impl Plan {
    /// `None` if the kernels cannot handle this model or GPU.
    pub(super) fn new(
        limits: &wgpu::Limits,
        cfg: &Qwen4ExpConfig,
        layers: &[LayerW],
        dense: &DensePool,
        output: usize,
        draft: bool,
    ) -> Option<Self> {
        let whole = |n: usize| n % 4 == 0;
        let dims = [cfg.n_embd, cfg.n_ff_expert, cfg.n_ff_shared, cfg.hc_lowrank];
        let mut matrices = dense.matrices.iter().enumerate();
        let supported = cfg.n_expert <= 256
            && limits.max_compute_workgroup_storage_size >= gpu_gemm::WORKGROUP_BYTES
            && dims.into_iter().all(whole)
            && matrices.all(|(i, matrix)| i == output || whole(matrix.cols))
            && layers.iter().all(|layer| {
                let moe = &layer.moe;
                [&moe.gate_exps, &moe.up_exps, &moe.down_exps]
                    .into_iter()
                    .all(|tensor| {
                        expert_kernels(tensor.kind).is_some()
                            && whole(tensor.rows_per_expert)
                            && tensor.cols % 64 == 0
                    })
            });
        if !supported {
            return None;
        }
        let mut kinds = Vec::new();
        for layer in layers {
            for kind in [layer.moe.gate_exps.kind, layer.moe.down_exps.kind] {
                if !kinds.contains(&kind) {
                    kinds.push(kind);
                }
            }
        }
        let (so, at, words) = regions(cfg, draft);
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size as u64);
        (words <= u32::MAX as u64 && words * 4 <= limit).then_some(Self {
            so,
            at,
            words,
            kinds,
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        (self.words + SCORE_WORDS as u64) * 4
    }

    pub(super) fn allocate(self, device: &wgpu::Device) -> LongPasses {
        let buffer = |label: &str, words: u64| storage_buffer(device, label, words * 4);
        LongPasses {
            scratch: buffer("loki-qwen4-prompt", self.words),
            scores: buffer("loki-qwen4-prompt-scores", SCORE_WORDS as u64),
            so: self.so,
            at: self.at,
            turn: Mutex::new(()),
        }
    }

    pub(super) fn add_pipelines(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        pipes: &mut HashMap<&'static str, wgpu::ComputePipeline>,
    ) {
        let module = |label: &str, source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let mut add = |module: &wgpu::ShaderModule, entry| {
            pipes.insert(entry, make_pipe(device, layout, module, entry));
        };
        let places = module(
            "loki-qwen4-expert-places",
            include_str!("../../shaders/qwen4_expert_places.wgsl").into(),
        );
        add(&places, "expert_sort");
        add(&places, "expert_place");
        for (i, shape) in DENSE_SHAPES.into_iter().enumerate() {
            let names = [DENSE_Q8, DENSE_BF16, DENSE_F32].map(|names| names[i]);
            let dense = module("loki-qwen4-many", dense_source(shape, names));
            for name in names {
                add(&dense, name);
            }
        }
        for (i, groups) in SIZES.into_iter().enumerate() {
            for &kind in &self.kinds {
                let Some((weights, gate_up, down)) = expert_kernels(kind) else {
                    continue;
                };
                let source = experts_source(weights, groups)
                    .replace("fn many_gate_up(", &format!("fn {}(", gate_up[i]))
                    .replace("fn many_down(", &format!("fn {}(", down[i]));
                let experts = module("loki-qwen4-experts-many", source);
                add(&experts, gate_up[i]);
                add(&experts, down[i]);
            }
        }
    }
}

fn dense_source((lanes, blocks): (usize, usize), names: [&str; 3]) -> String {
    let (common, product) = include_str!("../../shaders/qwen4_many.wgsl")
        .split_once("// ==== product ====")
        .expect("qwen4_many.wgsl has a product section");
    let quads = lanes / blocks;
    let wave = blocks.min(DENSE_STAGE * gpu_gemm::GROUP_TOKENS / lanes);
    let mut out = format!(
        "const LANES: u32 = {lanes}u;\nconst BLOCKS: u32 = {blocks}u;\n\
         const QUADS: u32 = {quads}u;\nconst WAVE: u32 = {wave}u;\n{common}",
    );
    for (kind, name) in ["q8", "bf16", "f32"].into_iter().zip(names) {
        out += &product.replace("many_KIND", name).replace("KIND", kind);
    }
    out
}

fn experts_source(weights: &str, groups: Groups) -> String {
    let products = ["gate", "up", "down"].map(|name| (name, weights, "rank"));
    let entries = include_str!("../../shaders/qwen4_experts_many.wgsl");
    // The tokens of a workgroup are those of its item.
    gpu_gemm::with_products(&products, groups, entries).replace("P.tokens", "item.z")
}

/// Offsets in the scratch buffer of long passes, and its words. Only one pass uses it
/// at a time, and steps that follow each other share the same words.
fn regions(cfg: &Qwen4ExpConfig, draft: bool) -> (ScratchOffsets, Regions, u64) {
    /// Hands out words. Kernels read them as vec4s.
    struct Words(u64);
    impl Words {
        fn take(&mut self, n: usize) -> u32 {
            self.0 = self.0.next_multiple_of(4);
            let at = self.0;
            self.0 += n as u64;
            at.min(u32::MAX as u64) as u32
        }
    }
    let hidden = cfg.n_embd;
    let width = cfg.hc_width();
    let streams = cfg.hc_count;
    let top_k = cfg.n_expert_used.max(1);
    let mut kept = Words(0);
    let stack = kept.take(width);
    let xnorm = kept.take(width);
    let mixed = kept.take(hidden);
    let mixed2 = kept.take(hidden);
    let y = kept.take(hidden);
    let hc_low = kept.take(cfg.hc_lowrank + streams);
    let from = kept.0.next_multiple_of(4);

    let mut mix = Words(from);
    let hc_up = mix.take(width);

    let mut gdn = Words(from);
    let vdim = cfg.gdn_value_dim();
    let qkv = gdn.take(cfg.gdn_conv_channels() + vdim + 2 * cfg.gdn_v_heads);
    let beta_alpha = qkv + (cfg.gdn_conv_channels() + vdim) as u32;
    let x_tiled = gdn.take(vdim);

    let mut qsa = Words(from);
    let (qdim, kvdim) = (cfg.q_dim(), cfg.kv_dim());
    let (iqdim, idim) = (cfg.indexer_q_dim(), cfg.indexer_head_dim);
    let q_gate_raw = qsa.take(2 * qdim + 2 * kvdim);
    let iq_raw = qsa.take(iqdim + idim);
    let q_normed = qsa.take(qdim);
    let gate_sig = qsa.take(qdim);
    let iq = qsa.take(iqdim);
    let positions = qsa.take(MAX_ATTENDED);
    let attn_out = qsa.take(qdim);

    let mut moe = Words(from);
    let router_logits = moe.take(cfg.n_expert + 1);
    let top_w = moe.take(top_k);
    let exp_h_all = moe.take(top_k * cfg.n_ff_expert);
    let exp_down_tmp = moe.take(top_k * hidden);
    let shared_gate_up = moe.take(2 * cfg.n_ff_shared);
    let sh_h = moe.take(cfg.n_ff_shared);
    let sh_down = moe.take(hidden);

    let mut ple = Words(from);
    let ple_key = ple.take(width + hidden);
    let ple_gate = ple.take(HC_STREAMS);
    let ple_gated = ple.take(width);
    let ple_gated_normed = ple.take(width);

    let mut block = Words(from);
    let draft_in = block.take(if draft { 2 * width } else { 0 });

    let ends = [mix, gdn, qsa, moe, ple, block].map(|words| words.0);
    let slot = ends.into_iter().max().unwrap_or(from).next_multiple_of(4);

    let mut all = Words(slot * PASS_TOKENS as u64);
    let ranks = PASS_TOKENS * top_k;
    let at = Regions {
        embeddings: all.take(PASS_TOKENS * hidden),
        ngrams: all.take(PASS_TOKENS * hidden),
        draft_tokens: all.take(PASS_TOKENS),
        order: all.take(ranks),
        experts: all.take(3 * cfg.n_expert),
        items: all.take(1 + 3 * most_items(cfg, ranks)),
        fetch: all.take(1 + 2 * cfg.n_expert),
        hc_up,
        shared_gate_up,
    };
    let so = ScratchOffsets {
        stack,
        mixed,
        mixed2,
        y,
        xnorm,
        hc_low,
        hc_raw: hc_low + cfg.hc_lowrank as u32,
        qkv,
        beta_alpha,
        x_tiled,
        q_gate_raw,
        q_normed,
        gate_sig,
        k_raw: q_gate_raw + 2 * qdim as u32,
        v_raw: q_gate_raw + (2 * qdim + kvdim) as u32,
        iq_raw,
        iq,
        ik_raw: iq_raw + iqdim as u32,
        positions,
        select_scratch: 0,
        attn_out,
        // Only short passes have a use for it.
        attn_partial: attn_out,
        router_logits,
        sh_h,
        sh_down,
        dot: router_logits + cfg.n_expert as u32,
        exp_h_all,
        exp_down_tmp,
        top_w,
        ple_emb: at.ngrams,
        ple_key,
        ple_value: ple_key + width as u32,
        ple_gate,
        ple_gated,
        ple_gated_normed,
        draft_in,
        routes: all.take(PASS_TOKENS * (top_k + 1)),
        total_words: slot.min(u32::MAX as u64) as u32,
        // Only short passes compute logits and look up experts by rank.
        logits: 0,
        draft_logits: 0,
        spans: 0,
        head_limits: 0,
        expert_slots: 0,
        expert_fetch: 0,
        expert_stats: 0,
    };
    (so, at, all.0.next_multiple_of(4))
}

/// Most items of up to 16 ranks of the same expert among `ranks`.
fn most_items(cfg: &Qwen4ExpConfig, ranks: usize) -> usize {
    ranks / gpu_gemm::GROUP_TOKENS + cfg.n_expert.min(ranks)
}

/// The buffers of long passes, which all sequences share.
pub(super) struct LongPasses {
    so: ScratchOffsets,
    at: Regions,
    scratch: wgpu::Buffer,
    pub(super) scores: wgpu::Buffer,
    /// Taken while a pass is recorded and submitted.
    turn: Mutex<()>,
}

impl LongPasses {
    pub(super) fn bytes(&self) -> u64 {
        self.scratch.size() + self.scores.size()
    }

    fn work(&self) -> Work<'_> {
        Work {
            scratch: &self.scratch,
            so: self.so,
            long: Some(self),
        }
    }
}

/// The vectors of a product: `inner` for every token, `count` in all.
struct Vectors {
    count: usize,
    inner: usize,
    /// First words, and distances between the vectors of two tokens and within a token.
    x: u32,
    x_step: u32,
    x_inner: u32,
    y: u32,
    y_step: u32,
    y_inner: u32,
}

impl Batch<'_> {
    /// Product of a dense matrix with many vectors in `buf`.
    fn many(
        &mut self,
        weight: Matrix<'_>,
        buf: &wgpu::Buffer,
        v: Vectors,
        (epilogue, scale, epilogue_rows): Epilogue,
    ) {
        let names = match weight.kind {
            GemvKind::Q8_0 => DENSE_Q8,
            GemvKind::Bf16 => DENSE_BF16,
            GemvKind::F32 => DENSE_F32,
            kind => {
                self.error.get_or_insert_with(|| {
                    format!("qwen4exp gpu: no product of {kind:?} weights with many tokens")
                });
                return;
            }
        };
        let shape = (weight.rows * v.count < FEW_BLOCKS_FROM) as usize;
        let (lanes, blocks) = DENSE_SHAPES[shape];
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = weight.rows as u32;
        p[1] = weight.cols as u32;
        p[2] = weight.weight_off();
        p[3] = v.x;
        p[4] = v.y;
        p[5] = epilogue;
        p[6] = scale.to_bits();
        p[9] = v.x_step;
        p[10] = v.y_step;
        p[11] = epilogue_rows;
        p[12] = v.count as u32;
        p[13] = v.inner as u32;
        p[14] = v.x_inner;
        p[15] = v.y_inner;
        p[18] = weight.scales;
        let d = &self.shared.dummy;
        let grid = (
            v.count.div_ceil(gpu_gemm::GROUP_TOKENS) as u32,
            weight.rows.div_ceil(4 * lanes / blocks) as u32,
        );
        self.dispatch(
            names[shape],
            &p,
            [weight.buf, buf, buf, d, d, d, d, d],
            grid,
        );
    }
}

impl Work<'_> {
    /// `weight` times the vectors at `x` of the first `tokens` slots.
    pub(super) fn gemm(
        &self,
        batch: &mut Batch<'_>,
        weight: Matrix<'_>,
        x: u32,
        y: u32,
        tokens: usize,
    ) {
        self.gemm_epi(batch, weight, x, y, tokens, (0, 0.0, 0));
    }

    pub(super) fn gemm_epi(
        &self,
        batch: &mut Batch<'_>,
        weight: Matrix<'_>,
        x: u32,
        y: u32,
        tokens: usize,
        epilogue: Epilogue,
    ) {
        let step = self.so.total_words;
        if self.long.is_none() {
            batch.gemm_epi(weight, self.scratch, x, y, step, tokens, epilogue);
            return;
        }
        let vectors = Vectors {
            count: tokens,
            inner: 1,
            x,
            x_step: step,
            x_inner: 0,
            y,
            y_step: step,
            y_inner: 0,
        };
        batch.many(weight, self.scratch, vectors, epilogue);
    }
}

impl LongPasses {
    /// Mix of the normalized streams into `out`, by the low-rank projections.
    pub(super) fn hc_mix(
        &self,
        batch: &mut Batch<'_>,
        up: Matrix<'_>,
        out: u32,
        streams: usize,
        tokens: usize,
    ) {
        let (work, so) = (self.work(), &self.so);
        let hidden = up.rows / streams;
        work.gemm(batch, up, so.hc_low, self.at.hc_up, tokens);
        let p = OpParams::new()
            .n(hidden)
            .groups(streams)
            .off(0, self.at.hc_up)
            .off(1, so.xnorm)
            .off(2, out)
            .h(so.total_words);
        let (s, d) = (&self.scratch, &batch.shared.dummy);
        batch.ops(
            "hc_mix",
            p,
            [s, s, s, d, d, d, d, d],
            (hidden.div_ceil(256) as u32, tokens as u32),
        );
    }

    /// Projections of the n-gram rows.
    pub(super) fn ngram_keys(
        &self,
        batch: &mut Batch<'_>,
        rows: &[f32],
        weight: Matrix<'_>,
        tokens: usize,
    ) {
        let bytes = bytemuck::cast_slice(rows);
        let at = self.at.ngrams as u64 * 4;
        batch.shared.queue.write_buffer(&self.scratch, at, bytes);
        let vectors = Vectors {
            count: tokens,
            inner: 1,
            x: self.at.ngrams,
            x_step: weight.cols as u32,
            x_inner: 0,
            y: self.so.ple_key,
            y_step: self.so.total_words,
            y_inner: 0,
        };
        batch.many(weight, &self.scratch, vectors, (0, 0.0, 0));
    }

    /// The shared expert, all but its score.
    pub(super) fn shared_expert(&self, batch: &mut Batch<'_>, moe: &MoeW, tokens: usize) {
        let (work, so, shared) = (self.work(), &self.so, batch.shared);
        let gate_up = shared.weights.matrix(moe.sh_gateup);
        let ff = gate_up.rows / 2;
        work.gemm(batch, gate_up, so.mixed2, self.at.shared_gate_up, tokens);
        let p = OpParams::new()
            .n(ff)
            .off(0, self.at.shared_gate_up)
            .off(1, so.sh_h)
            .h(so.total_words);
        let (s, d) = (&self.scratch, &shared.dummy);
        batch.ops(
            "gated_product",
            p,
            [s, s, d, d, d, d, d, d],
            (ff.div_ceil(256) as u32, tokens as u32),
        );
        let down = shared.weights.matrix(moe.sh_down);
        work.gemm(batch, down, so.sh_h, so.sh_down, tokens);
    }

    /// The routed experts of `layer` for all tokens. The counters are at word `stats` of
    /// the buffer.
    pub(super) fn routed_experts(
        &self,
        batch: &mut Batch<'_>,
        experts: &GpuExperts,
        layer: usize,
        tokens: usize,
        stats: (&wgpu::Buffer, u32),
    ) {
        let (so, at, shared) = (&self.so, &self.at, batch.shared);
        let cfg = &shared.cfg;
        let moe = &shared.layers[layer].moe;
        let (n_expert, slots) = (cfg.n_expert, experts.slots);
        let top_k = moe.top_k;
        let ranks = tokens * top_k;
        let step = so.total_words;
        let slot_vecs = moe.slot_stride() / 16;
        let table = (layer * GpuExperts::meta_words(n_expert, slots)) as u32;
        let (s, d) = (&self.scratch, &shared.dummy);
        let (host, cache) = (&experts.host[layer], &experts.cache[layer]);
        let mut place = [
            n_expert as u32,
            slots as u32,
            ranks as u32,
            top_k as u32,
            table,
            so.routes,
            at.order,
            at.experts,
            at.items,
            at.fetch,
            stats.1,
            slot_vecs as u32,
            moe.copies_by_row() as u32,
            0,
            0,
            0,
        ];
        let tables = [s, &experts.meta, stats.0, d, d, d, d, d];
        batch.dispatch("expert_sort", &place, tables, (1, 1));

        let mut fetch = [0u32; 12];
        fetch[0] = n_expert as u32;
        fetch[7] = at.fetch;
        fetch[9] = slot_vecs as u32;
        let (ge, de) = (&moe.gate_exps, &moe.down_exps);
        let (ff, hidden) = (ge.rows_per_expert, de.rows_per_expert);
        let quad_vecs =
            |tensor: &ExpertTensor| (4 * tensor.sub_bytes / tensor.rows_per_expert / 16) as u32;
        let lists = [top_k as u32, at.order, at.items, 0];
        let slot_words = (moe.slot_stride() / 4) as u32;
        let words = |bytes: usize| (bytes / 4) as u32;
        let gate_up = [
            [
                ff as u32,
                ge.cols as u32,
                words(moe.gate_off()),
                words(moe.up_off()),
            ],
            [slot_words, quad_vecs(ge), so.mixed2, step],
            [0, so.exp_h_all, step, ff as u32],
            lists,
        ];
        let down = [
            [hidden as u32, de.cols as u32, words(moe.down_off()), 0],
            [slot_words, quad_vecs(de), so.exp_h_all, step],
            [ff as u32, so.exp_down_tmp, step, hidden as u32],
            lists,
        ];
        let kernels = expert_kernels(ge.kind).zip(expert_kernels(de.kind));
        let Some(((_, gate_up_names, _), (_, _, down_names))) = kernels else {
            batch.error.get_or_insert_with(|| {
                "qwen4exp gpu: experts of a kind that long passes cannot use".into()
            });
            return;
        };
        let items = most_items(cfg, ranks) as u32;
        let wanted = n_expert.min(ranks);
        let buffers = [cache, s, s, s, host, d, d, d];
        for round in 0..wanted.div_ceil(slots) {
            place[13] = (round > 0) as u32;
            batch.dispatch("expert_place", &place, tables, (1, 1));
            batch.dispatch(
                "expert_fetch",
                &fetch,
                [s, &experts.meta, host, cache, d, d, d, d],
                (
                    slot_vecs.div_ceil(FETCH_GROUP_VECS) as u32,
                    wanted.min(slots) as u32,
                ),
            );
            let (entry, groups) = pick(gate_up_names, 2 * ff, ranks);
            let grid = (groups.grid(1, ff, 1).1, items);
            batch.dispatch(entry, bytemuck::cast_slice(&gate_up), buffers, grid);
            let (entry, groups) = pick(down_names, hidden, ranks);
            let grid = (groups.grid(1, hidden, 1).1, items);
            batch.dispatch(entry, bytemuck::cast_slice(&down), buffers, grid);
            // Little enough at a time that a slow GPU, or one that is out of memory and
            // reads its own over PCIe, finishes before the driver takes it for dead.
            batch.send();
        }
    }
}

impl Qwen4ExpGpuRunner {
    /// Tokens of a long pass over the next `remaining` ones, if one is worth it.
    pub(super) fn long_pass_len(&self, remaining: usize) -> Option<usize> {
        self.shared.long.as_ref()?;
        let len = remaining
            .min(PASS_TOKENS)
            .min(self.same_attention(self.pos));
        (len >= FEWEST_TOKENS).then_some(len)
    }

    /// Prompt tokens that are best handed over at once.
    pub fn prompt_chunk(&self) -> usize {
        match self.shared.long {
            Some(_) => PASS_TOKENS,
            None => PREFILL_CHUNK_TOKENS,
        }
    }

    /// Forward the `tokens` of a long pass from the current position, all of which are
    /// final. With `last`, the logits after the last one are read back.
    pub(super) fn forward_long(&mut self, tokens: &[u32], last: bool) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let Some(long) = &shared.long else {
            return Err(EngineError::Inference(
                "qwen4exp gpu: no long passes".into(),
            ));
        };
        let (start, m) = (self.pos, tokens.len());
        let end = start + m;
        self.check_tokens(tokens)?;
        self.confirm_draft_context(start, tokens);
        let ngram_rows = match shared.ple {
            Some(_) => Some(self.gather_ngram_rows(tokens)?),
            None => None,
        };
        let _turn = long.turn.lock().map_err(|_| EngineError::LockPoisoned)?;
        let mut batch = Batch::new(&shared, self.gpu_id);
        if shared.mtp.is_some() && self.draft_pos < start {
            // It needs tokens from the ring that this pass replaces.
            self.record_draft_context(&shared, &mut batch, start)?;
            batch.submit()?;
        }
        self.write_long_inputs(long, start, tokens)?;

        let work = long.work();
        let (so, d) = (&work.so, &shared.dummy);
        let p = OpParams::new()
            .n(cfg.n_embd)
            .off(0, long.at.embeddings)
            .off(1, so.stack)
            .h(so.total_words);
        batch.ops(
            "embed_streams",
            p,
            [work.scratch, work.scratch, d, d, d, d, d, d],
            (cfg.hc_count as u32, m as u32),
        );
        let pass = Pass { pos: start, m };
        let commit = StateCommit {
            replayed: start - self.committed,
            first: self.committed,
            fold: end - self.committed,
        };
        self.record_layers(&shared, &mut batch, &work, pass, commit, ngram_rows)?;
        if last {
            let slot = Work {
                so: so.token(m - 1),
                long: None,
                ..work
            };
            let (down, up) = (shared.out_hc_down, shared.out_hc_up);
            self.hc_read(&mut batch, &slot, 1, down, up, slot.so.mixed, false);
            let mut p = [0u32; GEMV_UNIFORM_WORDS];
            p[3] = slot.so.mixed;
            p[4] = self.so.logits;
            p[12] = 1;
            let head = shared.weights.matrix(shared.output);
            batch.dense(head, &long.scratch, &self.scratch, p);
        }
        if shared.mtp.is_some() {
            self.record_long_draft_context(&shared, &mut batch, long, pass)?;
            let recent = m.min(DRAFT_RING_POSITIONS);
            self.write_draft_tokens(end - recent, &tokens[m - recent..]);
            self.draft_pos = end;
            self.ahead.clear();
        }
        if last {
            self.read_results(&mut batch, 0, 1)?;
        } else {
            batch.submit()?;
            let submitted = batch.submitted.take();
            self.limit_queued_passes(submitted, MAX_QUEUED);
        }
        self.pos = end;
        self.written = self.written.max(end);
        self.committed = end;
        self.tokens.extend_from_slice(tokens);
        Ok(())
    }

    /// Embeddings, and for the draft block the tokens themselves.
    fn write_long_inputs(
        &self,
        long: &LongPasses,
        start: usize,
        tokens: &[u32],
    ) -> Result<(), EngineError> {
        let mut rows = vec![0.0f32; tokens.len() * self.shared.cfg.n_embd];
        for (t, row) in rows.chunks_exact_mut(self.shared.cfg.n_embd).enumerate() {
            self.embedding(start + t, tokens[t], row)?;
        }
        let queue = &self.shared.queue;
        let at = long.at.embeddings as u64 * 4;
        queue.write_buffer(&long.scratch, at, bytemuck::cast_slice(&rows));
        let at = long.at.draft_tokens as u64 * 4;
        queue.write_buffer(&long.scratch, at, bytemuck::cast_slice(tokens));
        Ok(())
    }

    /// Let the draft block see the tokens of a long pass, whose final residual streams are
    /// in their slots, and keep what it needs of them for the next tokens.
    fn record_long_draft_context<'a>(
        &self,
        shared: &'a Qwen4ExpGpuShared,
        batch: &mut Batch<'a>,
        long: &LongPasses,
        pass: Pass,
    ) -> Result<(), EngineError> {
        let cfg = &shared.cfg;
        let mtp = shared.mtp.as_ref().ok_or_else(draft_block_missing)?;
        let work = long.work();
        let so = &work.so;
        let (hidden, streams) = (cfg.n_embd, cfg.hc_count);
        let d = &shared.dummy;
        let p = OpParams::new()
            .n(hidden)
            .groups(streams)
            .a((pass.pos + pass.m) as u32)
            .b(pass.pos as u32)
            .c(DRAFT_RING_POSITIONS as u32)
            .d(mtp.embedding_row_bytes)
            .e(DRAFT_RING_POSITIONS as u32)
            .f(1)
            .off(0, DRAFT_TOKENS_OFF as u32)
            .off(1, DRAFT_RESIDUAL_OFF as u32)
            .off(2, mtp.embedding_norm)
            .off(3, mtp.residual_norm)
            .off(4, so.draft_in)
            .off(5, long.at.draft_tokens)
            .off(6, so.stack)
            .f0(cfg.rms_eps)
            .h(so.total_words);
        batch.ops(
            "mtp_input",
            p,
            [
                &mtp.embedding,
                &self.draft_state,
                &shared.aux,
                work.scratch,
                d,
                d,
                d,
                d,
            ],
            (streams as u32, pass.m as u32),
        );
        let recent = pass.m.min(DRAFT_RING_POSITIONS);
        let first = pass.m - recent;
        let newest = Pass {
            pos: pass.pos + first,
            m: recent,
        };
        self.save_residual(batch, &work.token(first), newest);
        let proj = shared.weights.matrix(mtp.proj);
        let vectors = Vectors {
            count: pass.m * streams,
            inner: streams,
            x: so.draft_in,
            x_step: so.total_words,
            x_inner: proj.cols as u32,
            y: so.stack,
            y_step: so.total_words,
            y_inner: proj.rows as u32,
        };
        batch.many(proj, work.scratch, vectors, (0, 0.0, 0));
        let commit = StateCommit::default();
        let block = cfg.n_layer;
        self.record_layer(shared, batch, &work, block, pass, pass.m, false, commit)
    }
}
