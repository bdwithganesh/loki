//! Kernels that multiply a quantized matrix with the vectors of many tokens.
//!
//! One vector needs every weight once, so a GPU spends its time on loading and
//! decoding them. With many tokens that is done once for 16 of them, which makes
//! a product several times cheaper per token.

use half::f16;
use loki_gguf::quant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};
use loki_gguf::GgmlType;

pub(crate) use crate::planner::weight_kind as kind;

/// Tokens that a workgroup of these kernels handles.
pub(crate) const GROUP_TOKENS: usize = 16;
/// Workgroup memory that they need at most.
pub(crate) const WORKGROUP_BYTES: u32 = 16_384;
/// Buffers with weights must have a multiple of this size: the kernels load units of
/// it, and one that is not complete would read as another.
pub(crate) const UNIT_BYTES: usize = 16;

/// The rows that a workgroup takes, and how its invocations divide them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Groups {
    /// 128 rows and four blocks of columns, so that small matrices give work to more of
    /// the GPU.
    Small,
    /// 512 rows. Saves adding up the blocks, and stages the activations less often.
    Large,
}

impl Groups {
    pub(crate) const ALL: [Self; 2] = [Self::Small, Self::Large];

    /// The faster ones for so many rows, of all matrices that are multiplied at the
    /// same time, and tokens.
    pub(crate) fn of(rows: usize, tokens: usize) -> Self {
        if rows * tokens < LARGE_FROM {
            Self::Small
        } else {
            Self::Large
        }
    }

    /// Invocations of a workgroup, and blocks of columns.
    fn shape(self) -> (usize, usize) {
        match self {
            Self::Small => (128, 4),
            Self::Large => (128, 1),
        }
    }

    /// Workgroups for `heads` matrices.
    pub(crate) fn grid(self, tokens: usize, rows: usize, heads: usize) -> (u32, u32, u32) {
        let (lanes, blocks) = self.shape();
        (
            tokens.div_ceil(GROUP_TOKENS) as u32,
            rows.div_ceil(lanes / blocks * 4) as u32,
            heads as u32,
        )
    }

    /// For matrices whose weights come in chunks of up to `span` segments.
    fn constants(self, span: usize) -> String {
        let (lanes, blocks) = self.shape();
        let (quads, chunks) = (lanes / blocks, blocks.div_ceil(2));
        let staged = 8 * span * chunks * GROUP_TOKENS;
        // Not more than fit where the activations were.
        let wave = (8 * chunks * GROUP_TOKENS / lanes).min(GROUP_TOKENS);
        let halves = blocks / chunks;
        format!(
            "const LANES: u32 = {lanes}u;\n\
             const BLOCKS: u32 = {blocks}u;\n\
             const QUADS: u32 = {quads}u;\n\
             const CHUNKS: u32 = {chunks}u;\n\
             const HALVES: u32 = {halves}u;\n\
             const STAGED: u32 = {staged}u;\n\
             const WAVE: u32 = {wave}u;\n",
        )
    }
}

/// Results with which [`Groups::Large`] gives work to all of a large GPU.
const LARGE_FROM: usize = 1 << 20;

const WEIGHTS: &str = include_str!("shaders/weights.wgsl");
const PRODUCT: &str = include_str!("shaders/gemm.wgsl");

/// Whether the kernels can handle matrices of this shape.
pub(crate) fn fits(ty: GgmlType, rows: usize, cols: usize, row_bytes: usize) -> bool {
    // Rows of the types with a fraction of a word per block may end within a word.
    kind(ty).is_some() && rows % 4 == 0 && cols % ty.block_size().max(64) == 0 && row_bytes % 2 == 0
}

/// Parameters of the kernel [`dense`]. Offsets and steps count words and are
/// multiples of 4, the ones of the weights excepted.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DenseParams {
    pub rows: u32,
    pub cols: u32,
    pub weights: u32,
    /// Vector of the first token, and the distance to the one of the next.
    pub x: u32,
    pub y: u32,
    pub x_step: u32,
    pub y_step: u32,
    pub tokens: u32,
    /// Distance between the matrices of two heads.
    pub head_words: u32,
    pub padding: [u32; 3],
}

/// The decoders of `weights.wgsl` for matrices in several buffers, each given as a
/// prefix for its functions and the name of the buffer.
pub(crate) fn weights_in(matrices: &[(String, String)]) -> String {
    let (common, decoders) = WEIGHTS
        .split_once("// ==== weights in B0 ====")
        .expect("weights.wgsl has a section for the buffer");
    let mut out = common.to_string();
    for (prefix, buffer) in matrices {
        let mut decoders = decoders.replace("B0[", &format!("{buffer}["));
        for function in [
            "word(",
            "half(",
            "half_float(",
            "pair(",
            "unit(",
            "begin_",
            "head_",
            "load_",
            "four_",
            "part_",
            "SPAN_",
        ] {
            decoders = decoders.replace(function, &format!("{prefix}{function}"));
        }
        out.push_str(&decoders);
    }
    out
}

/// `SPAN_KIND` of `weights.wgsl`.
fn span(kind: &str) -> usize {
    let (_, value) = WEIGHTS
        .split_once(&format!("const SPAN_{kind}: u32 = "))
        .expect("weights.wgsl has a span for every kind");
    let digits = value.split('u').next();
    digits.and_then(|n| n.parse().ok()).expect("it is a number")
}

/// Kernel `dense` for weights of `kind`. `bindings` declares `B0` (weights in units of
/// 16 bytes), `X` and `Y` (vectors) and `TABLES` ([`table_words`]) next to the
/// parameters at binding 0.
pub(crate) fn dense(kind: &str, groups: Groups, bindings: &str) -> String {
    let entry = include_str!("shaders/gemm_dense.wgsl");
    with_products(
        &[("dense", kind, "vector")],
        groups,
        &format!("{DENSE_PARAMS}{bindings}{entry}"),
    )
}

/// Most tokens for which [`dense_few`] is faster than [`dense`].
pub(crate) const FEW_TOKENS: usize = 8;
/// Rows that a workgroup of [`dense_few`] takes.
const FEW_GROUP_ROWS: usize = 8;

/// Kernel `dense` for up to `tokens` tokens.
fn dense_few(kind: &str, tokens: usize, bindings: &str) -> String {
    let quads = FEW_GROUP_ROWS / 4;
    // An invocation begins where the weights of these types begin with a unit.
    let steps = if ["q2k", "q3k", "q2_0"].contains(&kind) {
        4
    } else {
        2
    };
    let weights = weights_in(&[(String::new(), "B0".to_string())]);
    let mut out = format!(
        "{weights}\n{DENSE_PARAMS}{bindings}\n\
         const TOKENS: u32 = {tokens}u;\nconst QUADS: u32 = {quads}u;\n\
         const STEPS: u32 = {steps}u;\n"
    );
    for line in include_str!("shaders/gemm_few.wgsl").lines() {
        let (line, note) = line.split_once(" // per ").unwrap_or((line, ""));
        let (quads, tokens) = match note {
            "quad" => (quads, 1),
            "token" => (1, tokens),
            "quad and token" => (quads, tokens),
            _ => (1, 1),
        };
        for (quad, token) in (0..quads).flat_map(|q| (0..tokens).map(move |t| (q, t))) {
            let line = line.replace("KIND", kind);
            // Numbers have no underscore before them, names do.
            let line = line.replace(" _Qu", &format!(" {quad}u"));
            let line = line.replace(" _Tu", &format!(" {token}u"));
            let line = line.replace("_Q", &format!("_{quad}"));
            out.push_str(&line.replace("_T", &format!("_{token}")));
            out.push('\n');
        }
    }
    out
}

/// Matrices with fewer rows leave most of the GPU without work unless they are
/// divided by columns.
const FEW_ROWS: usize = 512;

/// Rows that a workgroup of [`Division::Single`] takes.
const SINGLE_GROUP_ROWS: usize = 64;

/// How a kernel divides the work on a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Division {
    /// In blocks of rows and tokens, which share the decoded weights.
    Blocks(Groups),
    /// In rows and columns, for so many tokens or fewer.
    FewTokens(usize),
    /// Every token and four rows apart. For `F32`.
    FewRows,
    /// Value by value, for `F32` matrices of any shape.
    Single,
}

impl Division {
    /// The best for matrices of `rows` rows and so many `tokens`, if there is a kernel.
    pub(crate) fn of(
        ty: GgmlType,
        (rows, cols): (usize, usize),
        row_bytes: usize,
        tokens: usize,
    ) -> Option<Self> {
        let single = ty == GgmlType::F32;
        if single && rows <= FEW_ROWS && rows % 4 == 0 && cols % 4 == 0 {
            Some(Self::FewRows)
        } else if fits(ty, rows, cols, row_bytes) {
            Some(Self::Blocks(Groups::of(rows, tokens)))
        } else {
            single.then_some(Self::Single)
        }
    }

    /// A division for up to [`FEW_TOKENS`] tokens at a time that gives each of them the
    /// same results, to the last bit, with any number of others.
    pub(crate) fn few(
        ty: GgmlType,
        (rows, cols): (usize, usize),
        row_bytes: usize,
        tokens: usize,
    ) -> Option<Self> {
        if ty == GgmlType::F32 && rows % 4 == 0 && cols % 4 == 0 {
            return Some(Self::FewRows);
        }
        let fits = fits(ty, rows, cols, row_bytes) && rows % FEW_GROUP_ROWS == 0;
        (fits && tokens <= FEW_TOKENS).then_some(Self::FewTokens(tokens))
    }

    /// Like [`dense`].
    pub(crate) fn source(self, kind: &str, bindings: &str) -> String {
        match self {
            Self::Blocks(groups) => dense(kind, groups, bindings),
            Self::FewTokens(tokens) => dense_few(kind, tokens, bindings),
            Self::FewRows => {
                let entry = include_str!("shaders/gemm_few_rows.wgsl");
                format!("{DENSE_PARAMS}{bindings}{entry}")
            }
            Self::Single => {
                let bindings = bindings
                    .replace("vec4<f32>", "f32")
                    .replace("vec4<u32>", "u32");
                let entry = include_str!("shaders/gemm_small.wgsl");
                format!("{DENSE_PARAMS}{bindings}{entry}")
            }
        }
    }

    /// Workgroups for `heads` matrices of `rows` rows.
    pub(crate) fn grid(self, tokens: usize, rows: usize, heads: usize) -> (u32, u32, u32) {
        match self {
            Self::FewRows => (rows.div_ceil(4) as u32, tokens as u32, heads as u32),
            Self::Blocks(groups) => groups.grid(tokens, rows, heads),
            Self::FewTokens(most) => (
                rows.div_ceil(FEW_GROUP_ROWS) as u32,
                tokens.div_ceil(most) as u32,
                heads as u32,
            ),
            Self::Single => (
                tokens.div_ceil(GROUP_TOKENS) as u32,
                rows.div_ceil(SINGLE_GROUP_ROWS) as u32,
                heads as u32,
            ),
        }
    }
}

const DENSE_PARAMS: &str = "
struct DenseParams {
    rows: u32,
    cols: u32,
    weights: u32,
    x: u32,
    y: u32,
    x_step: u32,
    y_step: u32,
    tokens: u32,
    head_words: u32,
    _p0: u32,
    _p1: vec2<u32>,
};
@group(0) @binding(0) var<uniform> P: DenseParams;
";

/// The kernels of `entries` with the functions `product_NAME`, given as name, kind
/// of weights and name of the input.
pub(crate) fn with_products(
    products: &[(&str, &str, &str)],
    groups: Groups,
    entries: &str,
) -> String {
    let (common, product) = PRODUCT
        .split_once("// ==== product ====")
        .expect("gemm.wgsl has a product section");
    let weights = weights_in(&[(String::new(), "B0".to_string())]);
    let spans = products.iter().map(|(_, kind, _)| span(kind));
    let constants = groups.constants(spans.max().unwrap_or(1));
    let mut out = format!("{weights}\n{constants}{common}\n");
    for (name, kind, input) in products {
        out.push_str(
            &product
                .replace("NAME", name)
                .replace("KIND", kind)
                .replace("SOURCE", input),
        );
    }
    out + entries
}

/// Grids of the IQ types, in the order that `weights.wgsl` expects in `TABLES`, and what
/// other kernels want to find there.
pub(crate) fn table_words() -> Vec<u32> {
    let pairs = |grid: &[u64]| -> Vec<u32> {
        let words = grid.iter().flat_map(|&v| [v as u32, (v >> 32) as u32]);
        words.collect()
    };
    let mut words = IQ3XXS_GRID.to_vec();
    words.extend(pairs(&IQ2XXS_GRID));
    words.extend(pairs(&IQ2XS_GRID));
    words.extend(pairs(&IQ1S_GRID));
    words.extend(IQ3S_GRID);
    words.extend(pairs(&IQ2S_GRID));
    // For `shaders/cores/decode.glsl`: values of the IQ4 types for each pair of nibbles, as
    // half floats.
    let value = |nibble: usize| u32::from(f16::from_f32(IQ4_VALUES[nibble]).to_bits());
    words.extend((0..256).map(|v| value(v & 15) | value(v >> 4) << 16));
    words
}

const IQ4_VALUES: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::on_demand::tests::{blocks, noise, MORE_TYPES, TYPES};
    use wgpu::util::DeviceExt;

    const BINDINGS: &str = "
@group(0) @binding(1) var<storage, read_write> B0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> TABLES: array<u32>;
";

    /// Every kernel against products of the decoded weights, with gaps between the
    /// vectors and two matrices per tensor.
    #[test]
    fn dense_kernels_match_decoded_weights() {
        let Ok((_, device, queue)) = crate::gpu::test_shared_device() else {
            eprintln!("no GPU, skipped");
            return;
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[0, 1, 2, 3, 4].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match binding {
                        0 => wgpu::BufferBindingType::Uniform,
                        _ => wgpu::BufferBindingType::Storage { read_only: false },
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let buffer = |bytes: &[u8], more: wgpu::BufferUsages| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | more,
            })
        };
        let none = wgpu::BufferUsages::empty();
        let tables = buffer(bytemuck::cast_slice(&table_words()), none);
        const HEADS: usize = 2;
        const TOKENS: usize = 21;
        let types = TYPES.into_iter().chain(MORE_TYPES);
        let quantized = types.flat_map(|ty| {
            // Rows of blocks of 32 may end in the middle of a super-block.
            let cols = if ty.block_size() == 32 { 832 } else { 768 };
            [
                (ty, 100, cols, Division::Blocks(Groups::Small)),
                (ty, 64, 1024, Division::Blocks(Groups::Large)),
                (ty, 104, cols, Division::FewTokens(5)),
            ]
        });
        let single = [
            (24, 256, Division::FewRows),
            (512, 60, Division::FewRows),
            (640, 256, Division::Blocks(Groups::Small)),
            (30, 256, Division::Single),
            (516, 20, Division::Single),
        ];
        let single = single.map(|(rows, cols, division)| (GgmlType::F32, rows, cols, division));
        for (ty, rows, cols, division) in quantized.chain(single) {
            let row_bytes = cols / ty.block_size() * ty.type_size();
            let chosen = Division::of(ty, (rows, cols), row_bytes, TOKENS);
            match division {
                Division::Blocks(_) | Division::FewTokens(_) => {
                    assert!(matches!(chosen, Some(Division::Blocks(_))))
                }
                _ => assert_eq!(chosen, Some(division), "{ty:?}"),
            }
            let values = HEADS * rows * cols;
            let mut weights = vec![0.0f32; values];
            let mut bytes = if ty == GgmlType::F32 {
                bytemuck::cast_slice(&noise(rows as u64, values)).to_vec()
            } else {
                blocks(ty, rows as u64, values)
            };
            for (row, bytes) in weights
                .chunks_exact_mut(cols)
                .zip(bytes.chunks_exact(row_bytes))
            {
                loki_gguf::quant::dequantize_row(ty, bytes, row).unwrap();
            }
            bytes.resize(bytes.len().next_multiple_of(UNIT_BYTES), 0);
            let (x_step, y_step) = (HEADS * cols + 4, (HEADS * rows).next_multiple_of(4) + 8);
            let x = noise(7, 4 + TOKENS * x_step);
            let y = vec![0.0f32; 8 + TOKENS * y_step];
            let params = DenseParams {
                rows: rows as u32,
                cols: cols as u32,
                weights: 0,
                x: 4,
                y: 8,
                x_step: x_step as u32,
                y_step: y_step as u32,
                tokens: TOKENS as u32,
                head_words: (rows * row_bytes / 4) as u32,
                padding: [0; 3],
            };
            let uniform = wgpu::BufferUsages::UNIFORM;
            let buffers = [
                &buffer(bytemuck::bytes_of(&params), uniform),
                &buffer(&bytes, none),
                &buffer(bytemuck::cast_slice(&x), none),
                &buffer(bytemuck::cast_slice(&y), none),
                &tables,
            ];
            let entries: Vec<wgpu::BindGroupEntry<'_>> = (0..)
                .zip(buffers)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &entries,
            });
            let multiply = |division: Division| -> Vec<f32> {
                let source = division.source(kind(ty).unwrap(), BINDINGS);
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: "dense",
                    compilation_options: Default::default(),
                });
                let size = y.len() as u64 * 4;
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bindings, &[]);
                    let grid = division.grid(TOKENS, rows, HEADS);
                    pass.dispatch_workgroups(grid.0, grid.1, grid.2);
                }
                encoder.copy_buffer_to_buffer(buffers[3], 0, &staging, 0, size);
                queue.submit(Some(encoder.finish()));
                let got = crate::gpu_headless::read_mapped_buffer(&device, &staging, size as usize);
                got.unwrap()
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
                    .collect()
            };
            let got = multiply(division);
            if let Division::FewTokens(_) = division {
                // A token must not notice how many others there are.
                for tokens in [1, 2, FEW_TOKENS] {
                    let same = multiply(Division::FewTokens(tokens));
                    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect();
                    let [a, b]: [Vec<u32>; 2] = [bits(&got), bits(&same)];
                    assert!(a == b, "{ty:?} differs for {tokens} tokens at a time");
                }
            }
            for token in 0..TOKENS {
                for head in 0..HEADS {
                    let x = &x[4 + token * x_step + head * cols..][..cols];
                    for row in 0..rows {
                        let weights = &weights[(head * rows + row) * cols..][..cols];
                        let products = || weights.iter().zip(x).map(|(w, x)| f64::from(w * x));
                        let want: f64 = products().sum();
                        let size: f64 = products().map(f64::abs).sum();
                        let got = f64::from(got[8 + token * y_step + head * rows + row]);
                        assert!(
                            (got - want).abs() <= 3e-6 * size + 1e-9,
                            "{ty:?} {rows} x {cols}, token {token}, head {head}, row {row}: \
                             {got} instead of {want}",
                        );
                    }
                }
            }
        }
    }

    /// Milliseconds that the kernels take for a billion weights, in matrices of `SHAPES`
    /// (ROWSxCOLS,...) times `TOKENS` vectors.
    #[test]
    #[ignore = "a measurement, needs a fast GPU"]
    fn dense_speed() {
        let tokens = std::env::var("TOKENS").map_or(256, |n| n.parse().unwrap());
        let gpu = crate::gpu_headless::open().unwrap();
        let (device, queue) = (gpu.device, gpu.queue);
        let entry = |binding: u32, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, storage(true)),
                entry(2, storage(false)),
                entry(3, storage(false)),
                entry(4, storage(true)),
            ],
        });
        let bindings = BINDINGS.replacen("read_write> B0", "read> B0", 1).replacen(
            "read_write> TABLES",
            "read> TABLES",
            1,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shapes = std::env::var("SHAPES").unwrap_or("8192x4096".into());
        for shape in shapes.split(',') {
            let (rows, cols) = shape.split_once('x').unwrap();
            let (rows, cols): (usize, usize) = (rows.parse().unwrap(), cols.parse().unwrap());
            let wanted = std::env::var("TYPES").unwrap_or("Q4_K,IQ4_XS,Q5_K,Q6_K,Q8_0".into());
            let types = TYPES.into_iter().chain(MORE_TYPES);
            let types = types.filter(|ty| {
                let name = format!("{ty:?}");
                wanted == "all" || wanted.split(',').any(|wanted| wanted == name)
            });
            for ty in types {
                let row_bytes = cols / ty.block_size() * ty.type_size();
                // No pattern that the GPU could compress.
                let mut state = 1u64;
                let bytes: Vec<u8> = (0..(rows * row_bytes).div_ceil(16) * 2)
                    .flat_map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (state ^ (state >> 29)).to_le_bytes()
                    })
                    .collect();
                let params = DenseParams {
                    rows: rows as u32,
                    cols: cols as u32,
                    weights: 0,
                    x: 0,
                    y: 0,
                    x_step: cols as u32,
                    y_step: rows as u32,
                    tokens: tokens as u32,
                    head_words: 0,
                    padding: [0; 3],
                };
                let buffer = |contents: &[u8], usage| {
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents,
                        usage,
                    })
                };
                let storage = wgpu::BufferUsages::STORAGE;
                let floats = |n: usize| buffer(bytemuck::cast_slice(&vec![0.5f32; n]), storage);
                let buffers = [
                    buffer(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM),
                    buffer(&bytes, storage),
                    floats(tokens * cols),
                    floats(tokens * rows),
                    buffer(bytemuck::cast_slice(&table_words()), storage),
                ];
                let entries: Vec<_> = (0..)
                    .zip(&buffers)
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect();
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &entries,
                });
                let mut line = format!("{ty:?} {rows} x {cols}:");
                let blocks = Groups::ALL.map(Division::Blocks);
                let blocks = blocks.into_iter().filter(|_| std::env::var("FEW").is_err());
                let few = Division::few(ty, (rows, cols), row_bytes, tokens);
                for division in blocks.chain(few) {
                    let source = division.source(kind(ty).unwrap(), &bindings);
                    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: None,
                        source: wgpu::ShaderSource::Wgsl(source.into()),
                    });
                    let pipeline =
                        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: None,
                            layout: Some(&pipeline_layout),
                            module: &module,
                            entry_point: "dense",
                            compilation_options: Default::default(),
                        });
                    let run = |times: usize| {
                        let mut encoder = device.create_command_encoder(&Default::default());
                        for _ in 0..times {
                            let mut pass = encoder.begin_compute_pass(&Default::default());
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(0, &group, &[]);
                            let grid = division.grid(tokens, rows, 1);
                            pass.dispatch_workgroups(grid.0, grid.1, grid.2);
                        }
                        let start = std::time::Instant::now();
                        queue.submit(Some(encoder.finish()));
                        device.poll(wgpu::Maintain::Wait);
                        start.elapsed().as_secs_f64() / times as f64
                    };
                    // Long enough for the GPU to raise its clock.
                    let weights = (rows * cols) as f64;
                    let times = (1.5e11 / weights / (tokens + 2) as f64).ceil() as usize;
                    run(times);
                    let best = (0..3).map(|_| run(times)).fold(f64::MAX, f64::min);
                    line += &format!("  {division:?} {:.3}", best * 1e12 / weights);
                }
                eprintln!("{line}");
            }
        }
    }
}
