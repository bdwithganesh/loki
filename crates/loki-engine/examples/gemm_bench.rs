//! Temporary: shapes of the batched Q8_0 matrix product.
use loki_engine::gpu_headless;
use std::fmt::Write;
use std::time::Instant;

const FILE: &str = include_str!("../src/shaders/gemm_q8_0.wgsl");
const HEAD: &str = "
struct GemvParams { rows: u32, cols: u32, in_off: u32, out_off: u32, res_off: u32, row_start: u32, n_tokens: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> B0: array<u32>;
@group(0) @binding(2) var<uniform> p: GemvParams;
fn q8(v: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>((vec4<u32>(v << 15u, v << 7u, v >> 1u, v >> 9u) & vec4<u32>(0x7f8000u)) ^ vec4<u32>(0x3fc00000u)) - vec4<f32>(1.5);
}
";

/// `quads` groups of four rows and `tt` tokens per invocation, `lanes` column parts.
fn direct(quads: usize, tt: usize, lanes: usize) -> String {
    let rows = quads * 4;
    let mut w = String::from(HEAD);
    writeln!(
        w,
        "var<workgroup> part: array<vec4<f32>, {}>;",
        lanes * tt * quads
    )
    .unwrap();
    writeln!(w, "@compute @workgroup_size({lanes}) fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let group = wg.x; let token = wg.z * {tt}u; let segs = p.cols >> 5u; let stride = p.cols >> 2u; let rw = segs * 17u / 2u;
    let xb = (p.in_off + token * p.cols) >> 2u;").unwrap();
    for r in 0..rows {
        writeln!(
            w,
            "let rb{r} = (p.row_start + group * {rows}u + {r}u) * rw;"
        )
        .unwrap();
    }
    for t in 0..tt {
        for q in 0..quads {
            writeln!(w, "var a{q}_{t} = vec4<f32>(0.0);").unwrap();
        }
    }
    writeln!(w, "for (var s: u32 = lane; s < segs; s = s + {lanes}u) {{ let at = (s * 17u) / 2u; let odd = (s & 1u) == 1u; let x0 = xb + s * 8u;").unwrap();
    for r in 0..rows {
        writeln!(w, "var v{r} = B0[rb{r} + at]; let h{r} = unpack2x16float(v{r}); let c{r} = select(h{r}.x, h{r}.y, odd) * 256.0;").unwrap();
    }
    writeln!(w, "for (var k: u32 = 0u; k < 8u; k = k + 1u) {{").unwrap();
    for r in 0..rows {
        writeln!(w, "let n{r} = B0[rb{r} + at + 1u + k]; let w{r} = q8(select((v{r} >> 16u) | (n{r} << 16u), n{r}, odd)) * c{r}; v{r} = n{r};").unwrap();
    }
    for t in 0..tt {
        writeln!(w, "let x_{t} = act[x0 + k + {t}u * stride];").unwrap();
        for q in 0..quads {
            let b = 4 * q;
            writeln!(w, "a{q}_{t} += vec4<f32>(dot(w{}, x_{t}), dot(w{}, x_{t}), dot(w{}, x_{t}), dot(w{}, x_{t}));", b, b + 1, b + 2, b + 3).unwrap();
        }
    }
    writeln!(w, "}} }}").unwrap();
    for t in 0..tt {
        for q in 0..quads {
            writeln!(
                w,
                "part[lane * {}u + {}u] = a{q}_{t};",
                tt * quads,
                t * quads + q
            )
            .unwrap();
        }
    }
    writeln!(
        w,
        "workgroupBarrier();
    for (var i: u32 = lane; i < {n}u; i = i + {lanes}u) {{
        var sum = vec4<f32>(0.0);
        for (var l: u32 = 0u; l < {lanes}u; l = l + 1u) {{ sum = sum + part[l * {n}u + i]; }}
        let t = token + i / {quads}u; if (t < p.n_tokens) {{
        let at = (t * p.rows) / 4u + group * {quads}u + i % {quads}u;
        if (p.res_off != 0xffffffffu) {{ sum = sum + act[(p.res_off >> 2u) + at]; }}
        act[(p.out_off >> 2u) + at] = sum; }}
    }} }}",
        n = tt * quads
    )
    .unwrap();
    w
}

/// Activations staged in workgroup memory: `groups` times `quads` row quads,
/// `parts` column parts.
fn staged(groups: usize, quads: usize, parts: usize, tt: usize) -> String {
    let lanes = groups * parts;
    let tile = parts * tt * 8;
    let rows = quads * 4;
    let mut w = String::from(HEAD);
    writeln!(
        w,
        "var<workgroup> xt: array<vec4<f32>, {tile}>; var<workgroup> part: array<vec4<f32>, {}>;",
        lanes * tt * quads
    )
    .unwrap();
    writeln!(w, "@compute @workgroup_size({lanes}) fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let mine = lane / {parts}u; let col = lane % {parts}u;
    let group = wg.x * {groups}u + mine; let token = wg.z * {tt}u; let segs = p.cols >> 5u; let stride = p.cols >> 2u; let rw = segs * 17u / 2u;
    let xb = (p.in_off + token * p.cols) >> 2u;").unwrap();
    for r in 0..rows {
        writeln!(
            w,
            "let rb{r} = (p.row_start + group * {rows}u + {r}u) * rw;"
        )
        .unwrap();
    }
    for t in 0..tt {
        for q in 0..quads {
            writeln!(w, "var a{q}_{t} = vec4<f32>(0.0);").unwrap();
        }
    }
    writeln!(w, "for (var base: u32 = 0u; base < segs; base = base + {parts}u) {{
        for (var i: u32 = lane; i < {tile}u; i = i + {lanes}u) {{ xt[i] = act[xb + base * 8u + (i / {tt}u) + (i % {tt}u) * stride]; }}
        workgroupBarrier();
        let s = base + col; let at = (s * 17u) / 2u; let odd = (s & 1u) == 1u; let x0 = col * {}u;", 8 * tt).unwrap();
    for r in 0..rows {
        writeln!(w, "var v{r} = B0[rb{r} + at]; let h{r} = unpack2x16float(v{r}); let c{r} = select(h{r}.x, h{r}.y, odd) * 256.0;").unwrap();
    }
    writeln!(w, "for (var k: u32 = 0u; k < 8u; k = k + 1u) {{").unwrap();
    for r in 0..rows {
        writeln!(w, "let n{r} = B0[rb{r} + at + 1u + k]; let w{r} = q8(select((v{r} >> 16u) | (n{r} << 16u), n{r}, odd)) * c{r}; v{r} = n{r};").unwrap();
    }
    for t in 0..tt {
        writeln!(w, "let x_{t} = xt[x0 + k * {tt}u + {t}u];").unwrap();
        for q in 0..quads {
            let b = 4 * q;
            writeln!(w, "a{q}_{t} += vec4<f32>(dot(w{}, x_{t}), dot(w{}, x_{t}), dot(w{}, x_{t}), dot(w{}, x_{t}));", b, b + 1, b + 2, b + 3).unwrap();
        }
    }
    writeln!(w, "}} workgroupBarrier(); }}").unwrap();
    for t in 0..tt {
        for q in 0..quads {
            writeln!(
                w,
                "part[((mine * {quads}u + {q}u) * {tt}u + {t}u) * {parts}u + col] = a{q}_{t};"
            )
            .unwrap();
        }
    }
    writeln!(w, "workgroupBarrier();
    for (var i: u32 = lane; i < {n}u; i = i + {lanes}u) {{
        var sum = vec4<f32>(0.0);
        for (var l: u32 = 0u; l < {parts}u; l = l + 1u) {{ sum = sum + part[i * {parts}u + l]; }}
        let t = token + i % {tt}u; let g = wg.x * {}u + i / {tt}u; if (t < p.n_tokens && g * 4u < p.rows) {{
        let at = (t * p.rows) / 4u + g;
        if (p.res_off != 0xffffffffu) {{ sum = sum + act[(p.res_off >> 2u) + at]; }}
        act[(p.out_off >> 2u) + at] = sum; }}
    }} }}", groups * quads, n = groups * quads * tt).unwrap();
    w
}

fn main() {
    let gpu = gpu_headless::open().expect("gpu");
    let (device, queue) = (&gpu.device, &gpu.queue);
    println!(
        "wg storage {}",
        device.limits().max_compute_workgroup_storage_size
    );
    let tokens: usize = std::env::var("TOKENS").map_or(32, |t| t.parse().unwrap());
    let (rows, cols) = (14848usize, 4096usize);
    let buf = |label, size: usize, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size as u64,
            usage,
            mapped_at_creation: false,
        })
    };
    let st =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
    let out_off = tokens * cols;
    let act = buf("act", (out_off + tokens * rows) * 4, st);
    let mut z = 7u64;
    let mut rnd = || {
        z = z
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (z >> 40) as u32
    };
    let x: Vec<f32> = (0..tokens * cols)
        .map(|_| (rnd() & 0xffff) as f32 / 32768.0 - 1.0)
        .collect();
    queue.write_buffer(&act, 0, bytemuck::cast_slice(&x));
    let mut w = vec![0u8; rows * cols / 32 * 34];
    for b in w.chunks_exact_mut(34) {
        b[..2].copy_from_slice(&[0x11, 0x18]);
        for v in &mut b[2..] {
            *v = rnd() as u8;
            if *v == 128 {
                *v = 0
            }
        }
    }
    // Several matrices, so that none stays in the cache of the GPU.
    let weights: Vec<_> = (0..8)
        .map(|_| {
            let b = buf("w", w.len(), st);
            queue.write_buffer(&b, 0, &w);
            b
        })
        .collect();
    let params = [
        rows as u32,
        cols as u32,
        0,
        out_off as u32,
        u32::MAX,
        0,
        tokens as u32,
        0,
    ];
    let uni = buf(
        "p",
        32,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    queue.write_buffer(&uni, 0, bytemuck::cast_slice(&params));
    let read = buf(
        "read",
        tokens * rows * 4,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let segments = format!(
        "{}{}",
        include_str!("../src/shaders/quant_segments.wgsl"),
        include_str!("../src/shaders/mimo2_gemv4_q8.wgsl")
    );
    let mut variants: Vec<(String, String, [u32; 3])> = vec![(
        "today".into(),
        segments.replace("LANES", "32"),
        [rows as u32 / 4, 1, 1],
    )];
    let only: Vec<String> = std::env::args().skip(1).collect();
    for (q, t, l) in [
        (1usize, 8usize, 32usize),
        (1, 16, 16),
        (1, 16, 32),
        (1, 16, 64),
        (1, 32, 32),
        (2, 8, 32),
        (2, 8, 64),
        (2, 16, 32),
    ] {
        variants.push((
            format!("direct quads {q} tokens {t} lanes {l}"),
            direct(q, t, l),
            [(rows / 4 / q) as u32, 1, (tokens / t) as u32],
        ));
    }
    for (g, q, c, t) in [
        (32usize, 1usize, 2usize, 16usize),
        (32, 2, 2, 16),
        (16, 2, 2, 16),
        (16, 2, 4, 16),
        (32, 2, 2, 8),
        (32, 2, 4, 8),
        (16, 2, 4, 8),
        (64, 1, 2, 16),
        (24, 1, 2, 16),
        (16, 1, 2, 16),
        (32, 1, 3, 16),
        (16, 2, 2, 32),
        (32, 1, 2, 32),
    ] {
        variants.push((
            format!("staged groups {g} quads {q} parts {c} tokens {t}"),
            staged(g, q, c, t),
            [(rows / 4).div_ceil(g * q) as u32, 1, (tokens / t) as u32],
        ));
    }
    variants.push((
        "staged file".into(),
        FILE.into(),
        [(rows / 64) as u32, 1, (tokens / 16) as u32],
    ));
    let swapped = FILE
        .replace("(wg.x + wg.y * 65535u)", "wg.z")
        .replace("wg.z * TOKENS", "wg.x * TOKENS");
    variants.push((
        "staged file tokens first".into(),
        swapped.clone(),
        [(tokens / 16) as u32, 1, (rows / 64) as u32],
    ));
    let t32 = swapped
        .replace("TOKENS: u32 = 16u", "TOKENS: u32 = 32u")
        .replace(", 256>", ", 512>")
        .replace(", 512>;  // LANES", ", 1024>;  // LANES");
    variants.push((
        "staged file 32 tokens".into(),
        t32,
        [(tokens / 32) as u32, 1, (rows / 64) as u32],
    ));
    let mut want: Vec<f32> = Vec::new();
    for (name, source, size) in variants {
        if !only.is_empty() && name != "today" && !only.iter().any(|o| name.contains(o.as_str())) {
            continue;
        }
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let start = Instant::now();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("k"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("k"),
            layout: None,
            module: &module,
            entry_point: "main",
            compilation_options: Default::default(),
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            println!("{name}: {e}");
            continue;
        }
        let compile = start.elapsed().as_secs_f64();
        let layout = pipeline.get_bind_group_layout(0);
        let bg: Vec<wgpu::BindGroup> = weights
            .iter()
            .map(|weights| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: act.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: weights.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: uni.as_entire_binding(),
                        },
                    ],
                })
            })
            .collect();
        let run = |n: usize| {
            let start = Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            for i in 0..n {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg[i % bg.len()], &[]);
                pass.dispatch_workgroups(size[0], size[1], size[2]);
            }
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::Maintain::Wait);
            start.elapsed().as_secs_f64()
        };
        run(8);
        let best = (0..3).map(|_| run(24) / 24.0).fold(f64::MAX, f64::min);
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(
            &act,
            (out_off * 4) as u64,
            &read,
            0,
            (tokens * rows * 4) as u64,
        );
        queue.submit(Some(enc.finish()));
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        let _ = device.poll(wgpu::Maintain::Wait);
        let got: Vec<f32> = bytemuck::cast_slice(&read.slice(..).get_mapped_range()).to_vec();
        read.unmap();
        if want.is_empty() {
            want = got.clone();
        }
        let diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        println!(
            "{name}: {:.2} ms, {:.2} T products/s, difference {diff:.1e}, compile {compile:.1}s",
            best * 1e3,
            (rows * cols * tokens) as f64 / best / 1e12
        );
    }
}
