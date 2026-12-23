//! Long prompts, layer by layer.
//!
//! The GPU takes its part of a layer in batches of tokens. The experts of the
//! layer then run on the CPU once for the whole chunk, so that their weights are
//! read from disk and memory and decoded once for all tokens that need them.

use super::*;
use crate::gpu_stream::ExpertStream;

/// Shorter prompts run token by token.
pub(super) const MIN_TOKENS: usize = 4;
/// Tokens per batch on the GPU.
const BATCH_TOKENS: usize = 128;

/// Buffers for the prompt tokens of one pass over all layers.
pub(super) struct LongChunk {
    /// Scratch arena of a batch.
    scratch: wgpu::Buffer,
    /// What the tokens keep between the batches, see [`Kept`].
    kept: wgpu::Buffer,
    stream: ExpertStream,
    /// Router logits and expert inputs.
    readback: wgpu::Buffer,
}

/// Fields of the scratch arena that a token needs again after its experts.
#[derive(Clone, Copy)]
struct Kept {
    field: u32,
    /// Bytes per token.
    bytes: u64,
    /// Bytes per token of the fields before it.
    before: u64,
}

impl Kept {
    /// The residual streams come first: dense layers need nothing else.
    fn fields(shared: &Glm5NextGpuShared) -> [Self; 4] {
        let so = &shared.scratch;
        let mut before = 0;
        [so.stack, so.hc_post, so.hc_comb, so.shared_out].map(|field| {
            let bytes = field_words(shared, field) as u64 * 4;
            before += bytes;
            Self {
                field,
                bytes,
                before: before - bytes,
            }
        })
    }
}

fn field_words(shared: &Glm5NextGpuShared, at: u32) -> u32 {
    let field = shared.scratch_fields.iter().find(|field| field.at == at);
    field.map_or(0, |field| field.words)
}

impl LongChunk {
    fn new(
        shared: &Glm5NextGpuShared,
        host: &HostExperts,
        tokens: usize,
    ) -> Result<Self, EngineError> {
        let so = &shared.scratch;
        // The logits are the last field, and only the last token has any.
        let arena = u64::from(so.logits) * 4 * BATCH_TOKENS as u64;
        let kept: u64 = Kept::fields(shared).iter().map(|kept| kept.bytes).sum();
        let read = field_words(shared, so.router_logits) + field_words(shared, so.normed);
        let count = tokens as u64;
        let stream = ExpertStream::new(&shared.device, &shared.queue, host, tokens)?;
        let resize = Resize::begin(&shared.device, &shared.queue);
        let near = Placement::Vram;
        Ok(Self {
            stream,
            scratch: resize.allocate("loki-glm5-batch-scratch", arena, near)?,
            kept: resize.allocate("loki-glm5-long-kept", kept * count, near)?,
            readback: readback_buffer(
                &shared.device,
                "loki-glm5-long-readback",
                read as usize * tokens,
            ),
        })
    }
}

/// How a chunk ended.
enum Outcome {
    /// With the logits, if they were wanted.
    Done(Option<Vec<f32>>),
    /// The state has to go back to this position.
    Cancelled(usize),
}

/// Tokens of a chunk that the GPU takes at once.
#[derive(Clone, Copy)]
struct Part {
    at: usize,
    len: usize,
}

impl Glm5NextGpuRunner {
    /// Prompt tokens per pass over the layers, if the experts run on the CPU.
    pub(super) fn long_chunk_tokens(&self) -> Option<usize> {
        let shared = &self.shared;
        let host = shared.host.as_ref()?;
        let whole = shared.gpu_layers == shared.cfg.text_layers;
        let tight = shared.cfg.n_embd % 4 == 0;
        (whole && tight).then(|| host.prompt_chunk_tokens())
    }

    /// Keep a copy of the state at `pos` when the next prompt passes it, as
    /// [`Self::checkpoint`] does at the current position. Returns whether the
    /// runner is able to.
    pub fn checkpoint_at(&mut self, pos: usize) -> bool {
        let able = self.long_chunk_tokens().is_some();
        self.mark = able.then_some(pos);
        able
    }

    /// Append `tokens` to the sequence. When the request is cancelled midway, the
    /// position stays behind the end and there are no logits.
    pub(super) fn prefill_long(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        match self.run_chunks(tokens, want_logits)? {
            Outcome::Done(logits) => Ok(logits),
            Outcome::Cancelled(start) => {
                self.wind_back(start)?;
                Ok(None)
            }
        }
    }

    fn run_chunks(&mut self, tokens: &[u32], want_logits: bool) -> Result<Outcome, EngineError> {
        let shared = Arc::clone(&self.shared);
        let vocab = shared.cfg.n_vocab;
        if let Some(&token) = tokens.iter().find(|&&token| token as usize >= vocab) {
            return Err(EngineError::InvalidToken(token));
        }
        let (Some(most), Some(host)) = (self.long_chunk_tokens(), shared.host.as_ref()) else {
            return Err(EngineError::Inference(
                "glm5-next gpu: long prompts need the host experts".into(),
            ));
        };
        let _ops = shared
            .device_op_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut long = shared
            .long_chunk
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if long.is_none() {
            *long = Some(LongChunk::new(&shared, host, most)?);
        }
        let Some(long) = long.as_mut() else {
            return Ok(Outcome::Done(None));
        };
        let _awake = shared.awake.as_ref().map(GpuKeepAwake::hold);
        let end = self.pos + tokens.len();
        let mut logits = None;
        for chunk in tokens.chunks(most) {
            let next = self.pos + chunk.len();
            let scopes = DeviceErrorScopes::new(&shared.device);
            let result = self.run_chunk(&shared, host, long, chunk, want_logits && next == end);
            let scoped = scopes.finish();
            let outcome = result?;
            scoped.map_err(|errors| scope_failure(errors, "GPU prefill"))?;
            match outcome {
                Outcome::Done(last) => logits = last,
                cancelled => return Ok(cancelled),
            }
        }
        long.stream.shrink();
        Ok(Outcome::Done(logits))
    }

    fn run_chunk(
        &mut self,
        shared: &Glm5NextGpuShared,
        host: &HostExperts,
        long: &mut LongChunk,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Outcome, EngineError> {
        let cfg = &shared.cfg;
        let so = shared.scratch;
        let start = self.pos;
        let count = tokens.len();
        host.begin_scan();
        self.host_exec.computed.clear();

        // A checkpoint within the chunk needs a batch that ends there.
        let mark = self.mark.and_then(|mark| mark.checked_sub(start));
        let mark = mark.filter(|mark| (1..count).contains(mark));
        if mark.is_some() {
            self.mark = None;
        }
        let mut parts: Vec<Part> = Vec::new();
        for (from, to) in [(0, mark.unwrap_or(0)), (mark.unwrap_or(0), count)] {
            parts.extend((from..to).step_by(BATCH_TOKENS).map(|at| Part {
                at,
                len: BATCH_TOKENS.min(to - at),
            }));
        }
        let mut checkpoints = std::mem::take(&mut self.checkpoints);
        checkpoints.forget_after(start);
        let copy = mark.and_then(|mark| {
            let state = [&self.state];
            checkpoints.begin(&shared.device, &shared.queue, start + mark, &state, ())
        });
        let copy = copy.and_then(|copies| copies.first());
        let layout = state_layout(cfg, shared.gpu_layers)?;

        for part in &parts {
            let mut batch = self.batch(shared, long, part.len);
            for token in 0..part.len {
                let at = part.at + token;
                batch.select(token, 1);
                batch.embed(self.images.row(start + at), tokens[at], so);
            }
            keep(&mut batch, long, *part, count, 1);
            batch.submit()?;
        }
        // The sums of the experts of the previous layer are still to be added.
        let mut sums = false;
        // Experts that the previous layer needed.
        let mut needed = 0;
        for layer in 0..shared.gpu_layers {
            if crate::cancel::requested() {
                // The state is somewhere between the start and the end.
                checkpoints.forget_after(start);
                self.checkpoints = checkpoints;
                self.pos = start + count;
                self.tokens.extend_from_slice(tokens);
                return Ok(Outcome::Cancelled(start));
            }
            let moe = shared.layers[layer].moe.as_ref();
            if moe.is_some() {
                // The disk works while the GPU does.
                host.prefetch_scan(layer, needed);
            }
            for part in &parts {
                let mut batch = self.batch(shared, long, part.len);
                load(&mut batch, long, *part, count, sums);
                let pos = start + part.at;
                batch.layer(layer, &self.state, &self.positions, pos, so)?;
                keep(
                    &mut batch,
                    long,
                    *part,
                    count,
                    if moe.is_some() { 4 } else { 1 },
                );
                if moe.is_some() {
                    read_inputs(&mut batch, long, *part, count);
                }
                if let (Some(copy), true) = (copy, mark == Some(part.at + part.len)) {
                    let (from, to) = layout.range(cfg, layer);
                    batch.copies.push(BufferCopy {
                        from: (&self.state, from * 4),
                        to: (copy, from * 4),
                        size: (to - from) * 4,
                    });
                }
                batch.submit()?;
            }
            sums = moe.is_some();
            if let Some(moe) = moe {
                needed = long_experts(shared, host, long, layer, moe, count)?;
            }
        }
        eprintln!(
            "TIC {count} tokens: [_, wait, visit, gpu, eval] {:?} {:?}",
            crate::host_experts::tics(),
            host.stats()
        );
        {
            let mut p = PROF.lock().unwrap();
            let mut l: Vec<_> = p
                .iter()
                .map(|(k, v)| (v.0 - 50e-6 * v.1 as f64, v.1, *k))
                .collect();
            l.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (t, n, k) in l.iter().take(45) {
                eprintln!("PROF {:8.1} ms {n:6} x {k:?}", t * 1e3);
            }
            p.clear();
        }
        let last = Part {
            at: count - 1,
            len: 1,
        };
        let logits = if want_logits {
            let mut batch = Batch::new(shared, self.gpu_id, &self.scratch);
            load(&mut batch, long, last, count, sums);
            batch.output(so)?;
            batch.submit()?;
            self.logits = read_f32_from_inner(
                &shared.device,
                &shared.queue,
                &self.scratch,
                so.logits,
                cfg.n_vocab,
                &self.logits_rb,
            )?;
            Some(self.logits.clone())
        } else {
            None
        };
        self.checkpoints = checkpoints;
        self.pos = start + count;
        self.tokens.extend_from_slice(tokens);
        Ok(Outcome::Done(logits))
    }

    fn batch<'a>(
        &self,
        shared: &'a Glm5NextGpuShared,
        long: &'a LongChunk,
        len: usize,
    ) -> Batch<'a> {
        Batch::many(shared, self.gpu_id, &long.scratch, BATCH_TOKENS, len)
    }
}

/// Run the experts of a layer for all tokens of the chunk. Returns how many
/// different ones there were.
fn long_experts(
    shared: &Glm5NextGpuShared,
    host: &HostExperts,
    long: &mut LongChunk,
    layer: usize,
    moe: &MoeW,
    count: usize,
) -> Result<usize, EngineError> {
    let cfg = &shared.cfg;
    let logits = field_words(shared, shared.scratch.router_logits) as usize;
    let bytes = (count * (logits + cfg.n_embd) * 4) as u64;
    let t = std::time::Instant::now();
    let words = map_read_u32(&shared.device, &long.readback, bytes)?;
    crate::host_experts::tic(if shared.cfg.is_mla(layer) { 5 } else { 3 }, t);
    let (logits_of, x) = bytemuck::cast_slice::<u32, f32>(&words).split_at(count * logits);
    let used = cfg.moe.used.max(1);
    let mut routes = Vec::with_capacity(count * used);
    let t = std::time::Instant::now();
    for (token, logits) in logits_of.chunks_exact(logits).enumerate() {
        let (experts, weights) = moe_route(
            &logits[..cfg.moe.experts],
            &moe.router_bias_values,
            used,
            cfg.moe.scale,
            cfg.moe.weights_norm,
        );
        routes.extend(
            experts
                .into_iter()
                .zip(weights)
                .map(|(expert, weight)| RoutedExpert {
                    token: token as u32,
                    expert: expert as u32,
                    weight,
                }),
        );
    }
    let different = long.stream.evaluate(host, layer, x, &routes);
    crate::host_experts::tic(4, t);
    different
}

/// Copy the first `fields` of [`Kept`] out of the scratch arena after the batch.
fn keep<'a>(batch: &mut Batch<'a>, long: &'a LongChunk, part: Part, count: usize, fields: usize) {
    for kept in &Kept::fields(batch.shared)[..fields] {
        let (at, _) = batch.place(kept.field);
        batch.copies.push(BufferCopy {
            from: (batch.scratch, u64::from(at) * 4),
            to: (&long.kept, kept.place(part, count)),
            size: kept.bytes * part.len as u64,
        });
    }
}

impl Kept {
    /// Where a part of a chunk of `count` tokens is in [`LongChunk::kept`].
    fn place(&self, part: Part, count: usize) -> u64 {
        self.before * count as u64 + self.bytes * part.at as u64
    }
}

/// Copy the residual streams into the scratch arena and, with `sums`, finish the
/// MoE layer before.
fn load(batch: &mut Batch<'_>, long: &LongChunk, part: Part, count: usize, sums: bool) {
    let so = batch.shared.scratch;
    let fields = if sums { 4 } else { 1 };
    for kept in &Kept::fields(batch.shared)[..fields] {
        let (at, _) = batch.place(kept.field);
        let size = kept.bytes * part.len as u64;
        let (scratch, from) = (batch.scratch, kept.place(part, count));
        batch.copy_before(&long.kept, from, scratch, u64::from(at) * 4, size);
    }
    if !sums {
        return;
    }
    let (at, step) = batch.place(so.ffn_out);
    let bytes = u64::from(step) * 4;
    let (scratch, from) = (batch.scratch, bytes * part.at as u64);
    let size = bytes * part.len as u64;
    batch.copy_before(long.stream.sums(), from, scratch, u64::from(at) * 4, size);
    let hidden = batch.shared.cfg.n_embd;
    let d = &batch.shared.dummy;
    let p = OpParams::new()
        .n(hidden)
        .at(0, so.shared_out)
        .at(1, so.ffn_out);
    batch.ops(
        "add",
        p,
        [scratch, scratch, d, d, d, d, d, d],
        (grid_ceil(hidden, 256), 1),
    );
    batch.hc_combine(so, so.ffn_out);
}

/// Copy the router logits and the expert inputs to [`LongChunk::readback`], and
/// the inputs to where the experts on the GPU expect them.
fn read_inputs<'a>(batch: &mut Batch<'a>, long: &'a LongChunk, part: Part, count: usize) {
    let so = batch.shared.scratch;
    let mut start = 0;
    for field in [so.router_logits, so.normed] {
        let (at, step) = batch.place(field);
        let bytes = u64::from(step) * 4;
        batch.copies.push(BufferCopy {
            from: (batch.scratch, u64::from(at) * 4),
            to: (&long.readback, start + bytes * part.at as u64),
            size: bytes * part.len as u64,
        });
        start += bytes * count as u64;
    }
    let (at, step) = batch.place(so.normed);
    let bytes = u64::from(step) * 4;
    batch.copies.push(BufferCopy {
        from: (batch.scratch, u64::from(at) * 4),
        to: (long.stream.inputs(), bytes * part.at as u64),
        size: bytes * part.len as u64,
    });
}
