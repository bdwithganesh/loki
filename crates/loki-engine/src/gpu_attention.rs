//! Attention kernels for caches of half floats, see `shaders/attention.wgsl`.

use bytemuck::{Pod, Zeroable};

/// Queries that a workgroup handles at most.
pub(crate) const QUERIES: usize = 16;
/// Most parts of the positions of a single token.
pub(crate) const SPLITS: usize = 256;
/// Positions per part, up to the most parts.
const PART: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct AttendParams {
    /// In vec4s of the scratch buffer.
    pub(crate) q: u32,
    pub(crate) out: u32,
    /// In pairs of words of the cache.
    pub(crate) keys: u32,
    pub(crate) values: u32,
    pub(crate) kv_heads: u32,
    /// Distance between the rows of two positions.
    pub(crate) kv_step: u32,
    pub(crate) scale: f32,
    /// Parts of a single token, in vec4s of the scratch buffer.
    pub(crate) parts: u32,
    /// Rows of the cache, and positions that a token sees. Only for [`Bindings`] with
    /// a ring.
    pub(crate) span: u32,
    pub(crate) window: u32,
    /// Position of the first token, and their number, if the bindings take them from
    /// here.
    pub(crate) start: u32,
    pub(crate) tokens: u32,
    /// Distance between the queries of two tokens, and between their results, in vec4s
    /// of the scratch buffer. 0 if those of a token directly follow the others.
    pub(crate) q_step: u32,
    pub(crate) out_step: u32,
    /// Positions per part for `share` and `merge`, a multiple of 64.
    pub(crate) part: u32,
    /// 1 if every token of `share` and `merge` also sees those after it. Needs a ring.
    pub(crate) both: u32,
}

const PARAMS: &str = "
struct AttendParams {
    q: u32,
    out: u32,
    keys: u32,
    values: u32,
    kv_heads: u32,
    kv_step: u32,
    scale: f32,
    parts: u32,
    span: u32,
    window: u32,
    start: u32,
    tokens: u32,
    q_step: u32,
    out_step: u32,
    part: u32,
    both: u32,
};
";

/// Declarations of `p`, `act`, `kv`, `first_position`, `token_count` and `kv_offset`.
#[derive(Clone, Copy)]
pub(crate) struct Bindings {
    pub(crate) source: &'static str,
    /// If the caches may be rings.
    pub(crate) ring: bool,
    /// Most parts of the positions of a token.
    pub(crate) splits: usize,
    /// If the caches hold packed int8 K/V rows with per-head f32 absmax scales
    /// (`shaders/attention_i8.wgsl`) instead of pairs of half floats.
    pub(crate) int8: bool,
}

/// If the kernels work for heads of this size and `group` of them per key/value head.
pub(crate) fn fits(head: usize, group: usize) -> bool {
    [32, 64, 128].contains(&head) && group <= QUERIES
}

pub(crate) fn source(head: usize, group: usize, batch: usize, bindings: Bindings) -> String {
    let queries = group * batch;
    let mut source: String = [
        ("HD4", head / 4),
        ("GROUP", group),
        ("BATCH", batch),
        ("QUERIES", queries),
        ("QUERY_VEC4S", queries.next_multiple_of(4) * head / 4),
        ("SPLITS", bindings.splits),
    ]
    .iter()
    .map(|(name, value)| format!("const {name}: u32 = {value}u;\n"))
    .collect();
    source.push_str(&format!("const RING: bool = {};\n", bindings.ring));
    source.push_str(PARAMS);
    source.push_str(bindings.source);
    if bindings.int8 {
        source.push_str(include_str!("shaders/attention_i8.wgsl"));
    } else {
        source.push_str(include_str!("shaders/attention.wgsl"));
    }
    source
}

/// Parts for a token that attends to `positions`, `splits` at most.
pub(crate) fn parts(positions: usize, splits: usize) -> u32 {
    let each = 64 * positions.div_ceil(64 * splits).max(PART / 64);
    positions.div_ceil(each) as u32
}

/// Positions per part for `share` and `merge` with caches of `rows` rows. Does not
/// change from token to token, unlike [`parts`].
pub(crate) fn shared_part(rows: usize, splits: usize) -> usize {
    PART * rows.div_ceil(PART * splits).max(1)
}

/// Floats for the parts of `heads` queries with up to `positions`.
pub(crate) fn part_floats(head: usize, heads: usize, positions: usize) -> usize {
    positions.div_ceil(PART).min(SPLITS) * heads * (head + 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::on_demand::tests::noise;
    use half::f16;
    use wgpu::util::DeviceExt;

    const BINDINGS: Bindings = Bindings {
        source: "
@group(0) @binding(0) var<uniform> p: AttendParams;
@group(0) @binding(1) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> kv: array<vec2<u32>>;
fn first_position() -> u32 { return p.start; }
fn token_count() -> u32 { return p.tokens; }
fn kv_offset() -> u32 { return 0u; }
",
        ring: true,
        splits: 4,
        int8: false,
    };
    const HEAD: usize = 32;
    const GROUP: usize = 4;
    const KV_HEADS: usize = 2;
    const HEADS: usize = GROUP * KV_HEADS;
    /// Rows of the ring.
    const ROWS: usize = 400;
    /// Floats between the queries of two tokens.
    const STEP: usize = HEADS * HEAD + 8;

    /// Results of `share` and `merge` for tokens from position `start` on.
    fn shared(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        [queries, cache]: [&[f32]; 2],
        (start, tokens, batch): (usize, usize, usize),
        (window, both): (usize, bool),
    ) -> Vec<f32> {
        let part = shared_part(ROWS, BINDINGS.splits);
        let out = tokens * STEP;
        let parts = 2 * out;
        let params = AttendParams {
            q: 0,
            out: (out / 4) as u32,
            keys: 0,
            values: (KV_HEADS * HEAD / 4) as u32,
            kv_heads: KV_HEADS as u32,
            kv_step: (KV_HEADS * HEAD / 2) as u32,
            scale: 1.0 / (HEAD as f32).sqrt(),
            parts: (parts / 4) as u32,
            span: ROWS as u32,
            window: window as u32,
            start: start as u32,
            tokens: tokens as u32,
            q_step: (STEP / 4) as u32,
            out_step: (STEP / 4) as u32,
            part: part as u32,
            both: u32::from(both),
        };
        let mut act = queries.to_vec();
        act.resize(parts + tokens * BINDINGS.splits * HEADS * (HEAD + 4), 0.0);
        let halves: Vec<u16> = cache.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let buffers = [
            buffer(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM),
            buffer(bytemuck::cast_slice(&act), storage),
            buffer(bytemuck::cast_slice(&halves), storage),
        ];
        let mut encoder = device.create_command_encoder(&Default::default());
        let source = source(HEAD, GROUP, batch, BINDINGS);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let first = (start + 1).saturating_sub(window) / part;
        let splits = (start + tokens - 1) / part + 1 - first;
        for (entry_point, grid) in [
            ("share", [KV_HEADS, splits, tokens.div_ceil(batch)]),
            ("merge", [HEADS, tokens, 1]),
        ] {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point,
                compilation_options: Default::default(),
            });
            // `merge` does not read the cache.
            let bindings = if entry_point == "share" { 3 } else { 2 };
            let entries: Vec<_> = (0..)
                .zip(&buffers[..bindings])
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            let [x, y, z] = grid.map(|n| n as u32);
            pass.dispatch_workgroups(x, y, z);
        }
        let size = act.len() as u64 * 4;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&buffers[1], 0, &staging, 0, size);
        queue.submit(Some(encoder.finish()));
        let got = crate::gpu_headless::read_mapped_buffer(device, &staging, size as usize);
        let got = got.unwrap();
        let floats = got
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]));
        floats.skip(out).take(out).collect()
    }

    #[test]
    fn tokens_that_share_a_pass_get_the_same_results_as_alone() {
        let Ok((_, device, queue)) = crate::gpu::test_shared_device() else {
            eprintln!("no GPU, skipped");
            return;
        };
        let gpu = (&*device, &*queue);
        const TOKENS: usize = 7;
        let row = 2 * KV_HEADS * HEAD;
        let cache = noise(3, ROWS * row);
        let queries: Vec<f32> = noise(5, TOKENS * STEP).iter().map(|v| 4.0 * v).collect();
        // At the start, across a border between parts, and after the ring wrapped around.
        for start in [0, 61, 253, 397, 2 * ROWS + 60] {
            for (window, both) in [(300, false), (300, true), (3, false), (3, true)] {
                let got = shared(gpu, [&queries, &cache], (start, TOKENS, 4), (window, both));
                for token in 0..TOKENS {
                    let position = start + token;
                    let seen = (position + 1).saturating_sub(window)..if both {
                        start + TOKENS
                    } else {
                        position + 1
                    };
                    for head in 0..HEADS {
                        let query = &queries[token * STEP + head * HEAD..][..HEAD];
                        let of = |position: usize, value: usize| {
                            let at =
                                (position % ROWS) * row + (value * KV_HEADS + head / GROUP) * HEAD;
                            let floats = &cache[at..at + HEAD];
                            floats.iter().map(|&v| f64::from(f16::from_f32(v)))
                        };
                        let weights: Vec<f64> = seen
                            .clone()
                            .map(|at| {
                                let dot = of(at, 0).zip(query).map(|(k, &q)| k * f64::from(q));
                                (dot.sum::<f64>() / (HEAD as f64).sqrt()).exp()
                            })
                            .collect();
                        let total: f64 = weights.iter().sum();
                        let mut want = [0.0f64; HEAD];
                        for (at, weight) in seen.clone().zip(&weights) {
                            for (want, value) in want.iter_mut().zip(of(at, 1)) {
                                *want += weight / total * value;
                            }
                        }
                        let got = &got[token * STEP + head * HEAD..][..HEAD];
                        for (got, want) in got.iter().zip(want) {
                            assert!(
                                (f64::from(*got) - want).abs() < 2e-5,
                                "from {start}, window {window}, both {both}, token {token}: \
                                 {got} instead of {want}"
                            );
                        }
                    }
                }
                if both {
                    continue;
                }
                for (first, tokens, batch) in [(0, 1, 1), (4, 1, 1), (6, 1, 1), (2, 3, 4)] {
                    let queries = &queries[first * STEP..][..tokens * STEP];
                    let place = (start + first, tokens, batch);
                    let alone = shared(gpu, [queries, &cache], place, (window, both));
                    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect();
                    let together = &got[first * STEP..][..tokens * STEP];
                    let [a, b]: [Vec<u32>; 2] = [bits(&alone), bits(together)];
                    assert!(
                        a == b,
                        "from {start}, window {window}, {tokens} from {first} on"
                    );
                }
            }
        }
    }
}
