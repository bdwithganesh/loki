//! Products of quantized matrices on the units that some GPUs have for small matrices.
//!
//! They multiply 16 rows with the vectors of 16 tokens at a time, so fast that a pass with
//! 16 tokens takes about as long as one with a single token takes elsewhere. WGSL does not
//! know them, so the kernels are SPIR-V, made of the files in `shaders/cores`. Where the GPU
//! or its driver is not made for that, [`crate::gpu_gemm`] does all the work.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use loki_gguf::GgmlType;
use wgpu::util::DeviceExt;

use crate::gpu_gemm;
use crate::gpu_layers::{
    bind_group, read_floats, Matrix, Region, StepParams, Steps, UNIFORM_BYTES,
};
use crate::EngineError;

/// Tokens of a block. A kernel takes one or two of them.
const BLOCK: usize = 16;
/// Rows that a workgroup takes.
const ROWS: usize = 16;

macro_rules! kernel {
    ($name:literal) => {
        include_bytes!(concat!("shaders/cores/spv/", $name, ".spv"))
    };
}

/// The kernels for one and two blocks of tokens.
fn product(ty: GgmlType) -> Option<[&'static [u8]; 2]> {
    use GgmlType as T;
    Some(match ty {
        T::IQ1_S => [kernel!("iq1_s_1"), kernel!("iq1_s_2")],
        T::IQ1_M => [kernel!("iq1_m_1"), kernel!("iq1_m_2")],
        T::IQ2_XXS => [kernel!("iq2_xxs_1"), kernel!("iq2_xxs_2")],
        T::IQ2_XS => [kernel!("iq2_xs_1"), kernel!("iq2_xs_2")],
        T::IQ2_S => [kernel!("iq2_s_1"), kernel!("iq2_s_2")],
        T::IQ3_XXS => [kernel!("iq3_xxs_1"), kernel!("iq3_xxs_2")],
        T::IQ3_S => [kernel!("iq3_s_1"), kernel!("iq3_s_2")],
        T::IQ4_XS => [kernel!("iq4_xs_1"), kernel!("iq4_xs_2")],
        T::Q2_0 => [kernel!("q2_0_1"), kernel!("q2_0_2")],
        T::Q2_K => [kernel!("q2k_1"), kernel!("q2k_2")],
        T::Q3_K => [kernel!("q3k_1"), kernel!("q3k_2")],
        T::Q4_K => [kernel!("q4k_1"), kernel!("q4k_2")],
        T::Q5_K => [kernel!("q5k_1"), kernel!("q5k_2")],
        T::Q6_K => [kernel!("q6k_1"), kernel!("q6k_2")],
        T::Q8_0 => [kernel!("q8_0_1"), kernel!("q8_0_2")],
        _ => return None,
    })
}

/// What a device needs for the kernels. Nothing if the GPU does not have such units, or if
/// `LOKI_GPU_CORES` is 0.
pub(crate) fn features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let needed = wgpu::Features::SPIRV_SHADER_PASSTHROUGH | wgpu::Features::SHADER_F16;
    let wanted = std::env::var_os("LOKI_GPU_CORES").is_none_or(|value| value != "0");
    if wanted && adapter.features().contains(needed) && fits(adapter) {
        needed
    } else {
        wgpu::Features::empty()
    }
}

#[cfg(any(windows, target_os = "linux"))]
fn fits(adapter: &wgpu::Adapter) -> bool {
    // `VK_COMPONENT_TYPE_FLOAT16_KHR`, `VK_COMPONENT_TYPE_FLOAT32_KHR` and
    // `VK_SCOPE_SUBGROUP_KHR`.
    let (half, float, subgroup_scope) = (0, 1, 3);
    // SAFETY: the closure only reads properties.
    let known = unsafe {
        adapter.as_hal::<wgpu::hal::api::Vulkan, _, _>(|adapter| {
            adapter.map(|adapter| adapter.cooperative_matrices())
        })
    };
    let Some((matrices, subgroup)) = known else {
        return false;
    };
    subgroup == 32
        && matrices.iter().any(|m| {
            [m.m_size, m.n_size, m.k_size] == [16; 3]
                && [m.a_type, m.b_type, m.c_type, m.result_type] == [half, half, float, float]
                && m.scope == subgroup_scope
        })
}

#[cfg(not(any(windows, target_os = "linux")))]
fn fits(_adapter: &wgpu::Adapter) -> bool {
    false
}

/// Element of a matrix of 16 rows that belongs to a lane at an index, for the first factor
/// (weights) and the second one (vectors), as row and column.
fn place(lane: usize, index: usize) -> [(usize, usize); 2] {
    // Four neighbouring columns and two tokens or rows, each of them in two halves.
    let quad = (lane & 3) * 2 + (index & 1) + (index >> 1 & 1) * 8;
    let line = (lane >> 2) + (index >> 2) * 8;
    [(line, quad), (quad, line)]
}

/// The vectors that a product takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Input {
    /// Normalised `a` times the gains `b`.
    Norm,
    /// `a * sigmoid(b)`
    Sigmoid,
    /// `silu(a) * b`
    Silu,
    /// `a`
    Same,
}

/// Parameters of `product.comp`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProductParams {
    rows: u32,
    cols: u32,
    weights: u32,
    x: u32,
    y: u32,
    y_step: u32,
    tokens: u32,
    scales: u32,
}

/// Where the vectors of the next products are, in units of 16 bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Halves {
    pub(crate) at: u32,
    /// What brings the results of each token back to scale.
    pub(crate) scales: u32,
}

impl Halves {
    /// Floats for the vectors of `cols` of every 16 tokens.
    pub(crate) const fn floats(cols: usize) -> usize {
        cols * BLOCK / 2
    }

    /// How often these are needed for so many tokens.
    pub(crate) const fn blocks(tokens: usize) -> usize {
        tokens.div_ceil(BLOCK)
    }
}

/// The kernels of a device that has units for matrices.
pub(crate) struct Cores {
    layout: wgpu::PipelineLayout,
    products: HashMap<(GgmlType, usize), wgpu::ComputePipeline>,
    /// In the order of [`Input`].
    inputs: [wgpu::ComputePipeline; 4],
}

impl Cores {
    /// `None` if the device cannot use the kernels. `bindings` is
    /// [`crate::gpu_layers::bind_group_layout`].
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bindings: &wgpu::BindGroupLayout,
    ) -> Option<Self> {
        let needed = wgpu::Features::SPIRV_SHADER_PASSTHROUGH | wgpu::Features::SHADER_F16;
        if !device.features().contains(needed) {
            return None;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-cores"),
            bind_group_layouts: &[bindings],
            push_constant_ranges: &[],
        });
        match expected_places(device, queue, bindings, &layout) {
            Ok(true) => {}
            Ok(false) => {
                eprintln!("[loki] GPU: the driver divides matrices in an unknown way, so they are multiplied without its matrix units");
                return None;
            }
            Err(err) => {
                eprintln!("[loki] GPU: the matrix units are not used: {err}");
                return None;
            }
        }
        let inputs = [
            kernel!("norm") as &[u8],
            kernel!("sigmoid"),
            kernel!("silu"),
            kernel!("copy"),
        ];
        let inputs = inputs.map(|code| pipeline(device, &layout, code));
        Some(Self {
            layout,
            products: HashMap::new(),
            inputs,
        })
    }

    /// Whether there is a kernel for a matrix.
    pub(crate) fn fits(matrix: &Matrix) -> bool {
        // Blocks of the types with super-blocks are 256 weights long, the others shorter.
        let block = matrix.ty.block_size().max(128);
        product(matrix.ty).is_some()
            && matrix.cols > 0
            && matrix.cols % block == 0
            && matrix.rows % 4 == 0
            && matrix.row_bytes == matrix.cols / matrix.ty.block_size() * matrix.ty.type_size()
            && matrix.first * matrix.row_bytes % gpu_gemm::UNIT_BYTES == 0
    }

    /// Make the kernel for a matrix times so many tokens, unless it exists.
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, matrix: &Matrix, tokens: usize) {
        let blocks = blocks(tokens);
        let layout = &self.layout;
        self.products.entry((matrix.ty, blocks)).or_insert_with(|| {
            let code = product(matrix.ty).expect("checked before");
            pipeline(device, layout, code[blocks - 1])
        });
    }

    /// Prepare the vectors for products, from that of token `first` on. `params` are those
    /// of the step in `layer_steps.wgsl` that gives them; its results go to `to` instead.
    pub(crate) fn input<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        bindings: &'a wgpu::BindGroup,
        input: Input,
        params: &StepParams,
        to: Halves,
        first: usize,
    ) -> Result<(), EngineError> {
        let params = StepParams {
            out: to.at,
            start: to.scales,
            span: first as u32,
            ..*params
        };
        steps.run(&self.inputs[input as usize], bindings, &params, 1)
    }

    /// A matrix times the vectors at `from`. Its weights are in `bindings`.
    pub(crate) fn multiply<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        (matrix, bindings): (&Matrix, &'a wgpu::BindGroup),
        from: Halves,
        to: Region,
    ) -> Result<(), EngineError> {
        let blocks = blocks(steps.tokens);
        let kernel = self.products.get(&(matrix.ty, blocks));
        let kernel = kernel
            .ok_or_else(|| EngineError::Inference("gpu: a matrix without a kernel".to_string()))?;
        let params = ProductParams {
            rows: matrix.rows as u32,
            cols: matrix.cols as u32,
            weights: (matrix.first * matrix.row_bytes / 4) as u32,
            x: from.at,
            y: to.at,
            y_step: to.step,
            tokens: steps.tokens as u32,
            scales: from.scales,
        };
        let grid = (
            matrix.rows.div_ceil(ROWS) as u32,
            steps.tokens.div_ceil(blocks * BLOCK) as u32,
            1,
        );
        steps.dispatch(kernel, bindings, &params, grid)
    }
}

/// Blocks per kernel for a pass with so many tokens.
fn blocks(tokens: usize) -> usize {
    if tokens <= BLOCK {
        1
    } else {
        2
    }
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    code: &[u8],
) -> wgpu::ComputePipeline {
    let source = wgpu::util::make_spirv_raw(code);
    // SAFETY: the code comes from the files in `shaders/cores`. It stays within the regions
    // that its parameters give, and the caller has made sure that the device knows all of
    // its capabilities.
    let module = unsafe {
        device.create_shader_module_spirv(&wgpu::ShaderModuleDescriptorSpirV {
            label: Some("loki-cores"),
            source,
        })
    };
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("loki-cores"),
        layout: Some(layout),
        module: &module,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

/// Whether the driver gives every lane those elements of a matrix that the kernels expect,
/// and multiplies as it should.
fn expected_places(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bindings: &wgpu::BindGroupLayout,
    layout: &wgpu::PipelineLayout,
) -> Result<bool, EngineError> {
    const N: usize = 16;
    const LANES: usize = 256;
    // 256 half floats, what `places.comp` gives for each lane, and a product.
    const FLOATS: usize = 128 + LANES * N + N * N;
    let mut data = vec![0.0f32; FLOATS];
    let numbers = bytemuck::cast_slice_mut::<f32, u16>(&mut data);
    for (i, value) in numbers.iter_mut().take(N * N).enumerate() {
        *value = half::f16::from_f32(i as f32).to_bits();
    }
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-cores-places"),
            contents,
            usage,
        })
    };
    let storage = wgpu::BufferUsages::STORAGE;
    let act = buffer(
        bytemuck::cast_slice(&data),
        storage | wgpu::BufferUsages::COPY_SRC,
    );
    let uniform = buffer(&[0; UNIFORM_BYTES as usize], wgpu::BufferUsages::UNIFORM);
    let none = [(); 3].map(|()| buffer(&[0; 16], storage));
    let buffers = [&uniform, &act, &none[0], &none[1], &none[2]];
    let group = bind_group(device, bindings, "loki-cores-places", buffers);
    let results = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("loki-cores-places"),
        size: (FLOATS * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let kernel = pipeline(device, layout, kernel!("places"));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&kernel);
        pass.set_bind_group(0, &group, &[0]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&act, 0, &results, 0, (FLOATS * 4) as u64);
    queue.submit(Some(encoder.finish()));
    let found = read_floats(device, &results, FLOATS)?;
    let (lanes, sums) = found[128..].split_at(LANES * N);
    let places = lanes.chunks_exact(N).enumerate().all(|(lane, numbers)| {
        (0..8).all(|i| {
            let number = |(row, col): (usize, usize)| (row * N + col) as f32;
            place(lane % 32, i).map(number) == [numbers[i], numbers[8 + i]]
        })
    });
    let sums = sums.iter().enumerate().all(|(i, &sum)| {
        let (row, col) = (i / N, i % N);
        let products = (0..N).map(|k| (row * N + k) * (k * N + col));
        sum == products.sum::<usize>() as f32 + 0.5
    });
    Ok(places && sums)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_layers::{
        bind_group_layout, gated, norm, read_floats, steps_module, ParamWriter, Products, Regions,
    };
    use crate::on_demand::tests::{blocks, noise, MORE_TYPES, TYPES};

    /// The compiled kernels are those of the sources next to them.
    #[test]
    fn kernels_belong_to_their_sources() {
        let sources = [
            include_str!("shaders/cores/product.comp"),
            include_str!("shaders/cores/decode.glsl"),
            include_str!("shaders/cores/halve.comp"),
            include_str!("shaders/cores/places.comp"),
        ];
        let bytes: Vec<u8> = sources.concat().bytes().filter(|&b| b != b'\r').collect();
        let mut length = bytes.len();
        let mut more = Vec::new();
        while length > 0 {
            more.push(length as u8);
            length >>= 8;
        }
        // `cksum` of POSIX.
        let sum = bytes.iter().chain(&more).fold(0u32, |sum, &byte| {
            (0..8).fold(sum ^ u32::from(byte) << 24, |sum, _| {
                sum << 1 ^ if sum >> 31 == 1 { 0x04c1_1db7 } else { 0 }
            })
        });
        let known = include_str!("shaders/cores/spv/sources.cksum").trim();
        assert_eq!((!sum).to_string(), known, "run shaders/cores/build.sh");
    }

    /// Every kernel against products of the decoded weights, for vectors from every step.
    /// To the last bit, a token does not depend on the others.
    #[test]
    fn products_match_decoded_weights() {
        let Ok((_, device, queue)) = crate::gpu::test_shared_device() else {
            eprintln!("no GPU, skipped");
            return;
        };
        let layout = bind_group_layout(&device);
        if Cores::new(&device, &queue, &layout).is_none() {
            eprintln!("no units for matrices, skipped");
            return;
        }
        const TOKENS: usize = 40;
        const ROWS: usize = 100;
        const FIRST: usize = 16;
        let buffer = |bytes: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage: usage | wgpu::BufferUsages::COPY_DST,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let stride = u64::from(device.limits().min_uniform_buffer_offset_alignment);
        let stride = stride.max(UNIFORM_BYTES);
        let uniform = buffer(&vec![0; stride as usize * 8], wgpu::BufferUsages::UNIFORM);
        let module = steps_module(&device);
        let plain = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        // Not used if there are units for matrices.
        let fallback = crate::gpu_layers::make_pipeline(&device, &plain, "norm", &module, "norm");
        let inputs = [Input::Norm, Input::Sigmoid, Input::Silu, Input::Same];
        let types = TYPES.into_iter().chain(MORE_TYPES);
        let types: Vec<GgmlType> = types.filter(|&ty| product(ty).is_some()).collect();
        assert_eq!(types.len(), 15);
        for (index, ty) in types.into_iter().enumerate() {
            let cols = if index % 2 == 0 { 1024 } else { 768 };
            let input = inputs[index % 4];
            let row_bytes = cols / ty.block_size() * ty.type_size();
            let mut bytes = blocks(ty, index as u64, (FIRST + ROWS) * cols);
            let mut weights = vec![0.0f32; (FIRST + ROWS) * cols];
            for (row, bytes) in weights
                .chunks_exact_mut(cols)
                .zip(bytes.chunks_exact(row_bytes))
            {
                loki_gguf::quant::dequantize_row(ty, bytes, row).unwrap();
            }
            bytes.resize(bytes.len().next_multiple_of(gpu_gemm::UNIT_BYTES), 0);
            let matrix = Matrix {
                ty,
                rows: ROWS,
                cols,
                row_bytes,
                first: FIRST,
            };
            assert!(Cores::fits(&matrix), "{ty:?}");

            let mut regions = Regions::default();
            let a = regions.add(cols, TOKENS);
            let b = regions.add(cols + 4, TOKENS);
            let y = regions.add(ROWS + 8, TOKENS);
            let halves = regions.add(Halves::floats(cols), Halves::blocks(TOKENS));
            let scales = regions.add(TOKENS, 1);
            let halves = Halves {
                at: halves.at,
                scales: scales.at,
            };
            // Vectors of very different sizes.
            let size = |token: usize| [1.0f32, 3e-4, 50.0][token % 3];
            let mut act = vec![0.0f32; (regions.bytes() / 4) as usize];
            for token in 0..TOKENS {
                let at = |region: Region| region.from_token(token).at as usize * 4;
                let values = noise(token as u64 + 100, 2 * cols);
                for (i, value) in values[..cols].iter().enumerate() {
                    act[at(a) + i] = value * size(token);
                }
                act[at(b)..][..cols].copy_from_slice(&values[cols..]);
            }
            let gains = noise(3, cols);
            let mut constants = gpu_gemm::table_words();
            constants.resize(constants.len().next_multiple_of(4), 0);
            let gains_at = constants.len() as u32;
            constants.extend(gains.iter().map(|v| v.to_bits()));

            let mut products = Products::new(
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[&layout],
                    push_constant_ranges: &[],
                }),
                Cores::new(&device, &queue, &layout).map(|cores| (cores, halves)),
            );
            let scratch = buffer(
                bytemuck::cast_slice(&act),
                storage | wgpu::BufferUsages::COPY_SRC,
            );
            let constants = buffer(bytemuck::cast_slice(&constants), storage);
            let weights_buffer = buffer(&bytes, storage);
            let none = buffer(&[0; 16], storage);
            let buffers = [&uniform, &scratch, &constants, &weights_buffer, &none];
            let bindings = bind_group(&device, &layout, "cores", buffers);
            for tokens in [1, TOKENS, 5, 16, 17] {
                products.prepare(&device, &matrix, tokens);
            }

            // The products for some tokens of `act`, which stand at `first` in the pass.
            let run = |from: usize, tokens: usize, first: usize| -> Vec<f32> {
                let mut params = ParamWriter::new(Vec::new(), stride, 8);
                let mut encoder = device.create_command_encoder(&Default::default());
                let mut steps = Steps::new(&mut encoder, &mut params, tokens);
                let (a, b) = (a.from_token(from), b.from_token(from));
                let params_of = match input {
                    Input::Norm => norm(a, gains_at, a, cols, 1e-5),
                    _ => gated(a, b, a, cols),
                };
                let fallback = (&fallback, 1);
                steps
                    .input(&products, input, fallback, &bindings, &params_of, first)
                    .unwrap();
                steps.tokens = first + tokens;
                steps
                    .multiply(&products, (&matrix, &bindings), a, y)
                    .unwrap();
                drop(steps);
                queue.write_buffer(&uniform, 0, &params.data);
                let floats = (y.step as usize) * 4 * TOKENS;
                let results = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: (floats * 4) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(&scratch, y.byte(), &results, 0, (floats * 4) as u64);
                queue.submit(Some(encoder.finish()));
                let got = read_floats(&device, &results, floats).unwrap();
                let rows = got
                    .chunks_exact(y.step as usize * 4)
                    .skip(first)
                    .take(tokens);
                rows.flat_map(|row| row[..ROWS].to_vec()).collect()
            };
            let all = run(0, TOKENS, 0);
            for token in 0..TOKENS {
                let at = |region: Region| region.from_token(token).at as usize * 4;
                let (a, b) = (&act[at(a)..][..cols], &act[at(b)..][..cols]);
                let mean = a.iter().map(|a| a * a).sum::<f32>() / cols as f32;
                let x: Vec<f32> = (0..cols)
                    .map(|i| match input {
                        Input::Norm => a[i] / (mean + 1e-5).sqrt() * gains[i],
                        Input::Sigmoid => a[i] / (1.0 + (-b[i]).exp()),
                        Input::Silu => a[i] / (1.0 + (-a[i]).exp()) * b[i],
                        Input::Same => a[i],
                    })
                    .collect();
                let rows = weights[FIRST * cols..].chunks_exact(cols);
                for (row, (weights, got)) in rows.zip(&all[token * ROWS..][..ROWS]).enumerate() {
                    let products = weights.iter().zip(&x).map(|(w, x)| f64::from(w * x));
                    let (sum, size) =
                        products.fold((0.0, 0.0), |(sum, size), p| (sum + p, size + p.abs()));
                    let off = (f64::from(*got) - sum).abs();
                    assert!(
                        off <= 1e-3 * size + 1e-12,
                        "{ty:?} after {input:?}, token {token}, row {row}: {got}, not {sum}"
                    );
                }
            }
            for (from, tokens, first) in [(7, 1, 0), (3, 5, 0), (20, 16, 0), (0, 17, 0), (9, 5, 13)]
            {
                let some = run(from, tokens, first);
                let same = some.iter().zip(&all[from * ROWS..]);
                let differ = same.filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(
                    differ, 0,
                    "{ty:?}: {tokens} tokens from {from} on at {first}"
                );
            }
        }
    }
}
