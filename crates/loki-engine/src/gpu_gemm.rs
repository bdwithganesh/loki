//! Kernels that multiply a quantized matrix with the vectors of many tokens.
//!
//! One vector needs every weight once, so a GPU spends its time on loading and
//! decoding them. With many tokens that is done once for 16 of them, which makes
//! a product several times cheaper per token.

use loki_gguf::quant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};
use loki_gguf::GgmlType;

pub(crate) use crate::planner::weight_kind as kind;

/// Tokens and rows that a workgroup of these kernels handles.
pub(crate) const GROUP_TOKENS: usize = 16;
pub(crate) const GROUP_ROWS: usize = 64;
/// Workgroup memory that [`experts`] needs, which is more than for [`dense`].
pub(crate) const WORKGROUP_BYTES: u32 = 16_384;

const WEIGHTS: &str = include_str!("shaders/weights.wgsl");
const PRODUCT: &str = include_str!("shaders/gemm.wgsl");

/// Whether the kernels can handle matrices of this shape.
pub(crate) fn fits(ty: GgmlType, rows: usize, cols: usize, row_bytes: usize) -> bool {
    // Rows of the types with a fraction of a word per block may end within a word.
    kind(ty).is_some() && rows % 4 == 0 && cols % ty.block_size().max(64) == 0 && row_bytes % 2 == 0
}

/// Kernels `gate_up` and `down` for experts with these kinds of weights.
pub(crate) fn experts([gate, up, down]: [&str; 3]) -> String {
    let products = [
        ("gate", gate, "expert"),
        ("up", up, "expert"),
        ("down", down, "hidden"),
    ];
    with_products(&products, include_str!("shaders/gemm_experts.wgsl"))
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
            "scale_min(",
            "head_",
            "four_",
        ] {
            decoders = decoders.replace(function, &format!("{prefix}{function}"));
        }
        out.push_str(&decoders);
    }
    out
}

/// Kernel `dense` for weights of `kind`. `bindings` declares `B0` (weights), `X`
/// and `Y` (vectors) and `TABLES` ([`table_words`]) next to the parameters at
/// binding 0.
pub(crate) fn dense(kind: &str, bindings: &str) -> String {
    let entry = include_str!("shaders/gemm_dense.wgsl");
    with_products(
        &[("dense", kind, "vector")],
        &format!("{DENSE_PARAMS}{bindings}{entry}"),
    )
}

/// Matrices with fewer rows leave most of the GPU without work unless they are
/// divided by columns.
const FEW_ROWS: usize = 512;

/// How a kernel divides the work on a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Division {
    /// In blocks of rows and tokens, which share the decoded weights.
    Blocks,
    /// Every token and four rows apart. For `F32`.
    FewRows,
    /// Value by value, for `F32` matrices of any shape.
    Single,
}

impl Division {
    /// The best for matrices of `rows` rows, if there is a kernel.
    pub(crate) fn of(ty: GgmlType, rows: usize, cols: usize, row_bytes: usize) -> Option<Self> {
        let single = ty == GgmlType::F32;
        if single && rows <= FEW_ROWS && rows % 4 == 0 && cols % 4 == 0 {
            Some(Self::FewRows)
        } else if fits(ty, rows, cols, row_bytes) {
            Some(Self::Blocks)
        } else {
            single.then_some(Self::Single)
        }
    }

    /// Like [`dense`].
    pub(crate) fn source(self, kind: &str, bindings: &str) -> String {
        match self {
            Self::Blocks => dense(kind, bindings),
            Self::FewRows => {
                let entry = include_str!("shaders/gemm_few_rows.wgsl");
                format!("{DENSE_PARAMS}{bindings}{entry}")
            }
            Self::Single => {
                let bindings = bindings.replace("vec4<f32>", "f32");
                let entry = include_str!("shaders/gemm_small.wgsl");
                format!("{DENSE_PARAMS}{bindings}{entry}")
            }
        }
    }

    /// Workgroups for `heads` matrices of `rows` rows.
    pub(crate) fn grid(self, tokens: usize, rows: usize, heads: usize) -> (u32, u32, u32) {
        match self {
            Self::FewRows => (rows.div_ceil(4) as u32, tokens as u32, heads as u32),
            Self::Blocks | Self::Single => dense_grid(tokens, rows, heads),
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

/// Workgroups of [`dense`] for `heads` matrices.
pub(crate) fn dense_grid(tokens: usize, rows: usize, heads: usize) -> (u32, u32, u32) {
    (
        tokens.div_ceil(GROUP_TOKENS) as u32,
        rows.div_ceil(GROUP_ROWS) as u32,
        heads as u32,
    )
}

/// The kernels of `entries` with the functions `product_NAME`, given as name, kind
/// of weights and name of the input.
pub(crate) fn with_products(products: &[(&str, &str, &str)], entries: &str) -> String {
    let (common, product) = PRODUCT
        .split_once("// ==== product ====")
        .expect("gemm.wgsl has a product section");
    let weights = weights_in(&[(String::new(), "B0".to_string())]);
    let mut out = format!("{weights}\n{common}\n");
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

/// Grids of the IQ types, in the order that `weights.wgsl` expects in `TABLES`.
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
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_stream::tests::{blocks, noise, MORE_TYPES, TYPES};
    use wgpu::util::DeviceExt;

    const BINDINGS: &str = "
@group(0) @binding(1) var<storage, read_write> B0: array<u32>;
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
                (ty, 100, cols, Division::Blocks),
                (ty, 64, 1024, Division::Blocks),
            ]
        });
        let single = [
            (24, 256, Division::FewRows),
            (512, 60, Division::FewRows),
            (640, 256, Division::Blocks),
            (30, 256, Division::Single),
            (516, 20, Division::Single),
        ];
        let single = single.map(|(rows, cols, division)| (GgmlType::F32, rows, cols, division));
        for (ty, rows, cols, division) in quantized.chain(single) {
            let row_bytes = cols / ty.block_size() * ty.type_size();
            assert_eq!(
                Division::of(ty, rows, cols, row_bytes),
                Some(division),
                "{ty:?}"
            );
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
            bytes.resize(bytes.len().next_multiple_of(4), 0);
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
            let got: Vec<f32> = got
                .unwrap()
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
                .collect();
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
}
