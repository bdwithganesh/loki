//! Lists of the likely tokens, which spare the way of all logits to the processor. See
//! `shaders/shortlist.wgsl`.

use bytemuck::{Pod, Zeroable};

use crate::gpu_layers::{make_pipeline, shader, Region};
use crate::sampler::{Shortlist, Taste, MOST_LISTED};

/// Tokens that a list has room for.
const ROOM: usize = 511;
/// Floats of a list.
pub(crate) const FLOATS: usize = 4 * (1 + ROOM);

/// Which tokens a list has.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Listed {
    /// So many at least, if there are as many.
    least: usize,
    /// All with a logit up to so far below the largest one.
    reach: f32,
    /// For the weights of all tokens, or 0 if nobody needs their sum.
    inv_temperature: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ListParams {
    logits: u32,
    logits_step: u32,
    lists: u32,
    lists_step: u32,
    n: u32,
    least: u32,
    reach: f32,
    inv_temperature: f32,
}

impl Listed {
    /// The most likely token.
    pub(crate) fn first() -> Self {
        Self::default()
    }

    /// So many of the most likely tokens, among others. `None` if a list may be too short.
    pub(crate) fn most(count: usize) -> Option<Self> {
        (count <= MOST_LISTED).then_some(Self {
            least: count,
            ..Self::default()
        })
    }

    /// What a random choice needs, as a rule.
    pub(crate) fn choice(taste: &Taste) -> Self {
        let (least, reach, inv_temperature) = taste.list();
        Self {
            least,
            reach,
            inv_temperature,
        }
    }

    /// For rows of `tokens` logits, a multiple of four.
    pub(crate) fn params(self, logits: Region, lists: Region, tokens: usize) -> ListParams {
        ListParams {
            logits: logits.at,
            logits_step: logits.step,
            lists: lists.at,
            lists_step: lists.step,
            n: (tokens / 4) as u32,
            least: self.least as u32,
            reach: self.reach,
            inv_temperature: self.inv_temperature,
        }
    }
}

/// The kernel, for a grid of rows.
pub(crate) fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    let source = include_str!("shaders/shortlist.wgsl");
    let source = format!("const MOST: u32 = {ROOM}u;\n{source}");
    let module = shader(device, "loki-shortlist", &source);
    make_pipeline(device, layout, "loki-shortlist", &module, "shortlist")
}

/// The list in the [`FLOATS`] that the kernel wrote. `None` if there were more tokens than
/// room, or no numbers.
pub(crate) fn read(floats: &[f32]) -> Option<Shortlist> {
    let (&[count, sum, _, bound], entries) = floats.split_first_chunk()?;
    let count = count as usize;
    if !(1..=ROOM).contains(&count) {
        return None;
    }
    let entries = entries.chunks_exact(4).take(count);
    let mut tokens: Vec<(u32, f32)> = entries.map(|e| (e[0] as u32, e[1])).collect();
    tokens.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    Some(Shortlist {
        tokens,
        bound,
        sum: sum as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_layers::{read_parts, Regions};
    use crate::on_demand::tests::noise;
    use crate::sampler::{tests::listed, Rng, SamplingParams};
    use wgpu::util::DeviceExt;

    /// The lists for rows of logits, made by the GPU. Every other row belongs to nobody.
    fn lists(rows: &[Vec<f32>], what: Listed) -> Option<Vec<Option<Shortlist>>> {
        let (_, device, queue) = crate::gpu::create_gpu_device().ok()?;
        let tokens = rows[0].len();
        let mut regions = Regions::default();
        regions.add(12, 1);
        let lists = regions.add(FLOATS, rows.len());
        let logits = regions.add(tokens, rows.len());
        let mut floats = vec![7.0f32; regions.bytes() as usize / 4];
        for (row, values) in rows.iter().enumerate() {
            let at = logits.from_token(row).byte() as usize / 4;
            floats[at..at + tokens].copy_from_slice(values);
        }
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let act = buffer(bytemuck::cast_slice(&floats), usage);
        let params = what.params(logits, lists, tokens);
        let params = buffer(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, storage),
            ],
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[(0, &params), (1, &act)].map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let kernel = pipeline(&device, &layout);
        let bytes = (rows.len() * FLOATS * 4) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&kernel);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(rows.len() as u32, 1, 1);
        drop(pass);
        encoder.copy_buffer_to_buffer(&act, lists.byte(), &staging, 0, bytes);
        queue.submit(Some(encoder.finish()));
        let floats = read_parts(&device, &staging, &vec![FLOATS; rows.len()]).unwrap();
        Some(floats.iter().map(|floats| read(floats)).collect())
    }

    /// Rows with about 60 likely tokens above many others, as a model has them.
    fn rows(tokens: usize) -> Vec<Vec<f32>> {
        (0..5)
            .map(|row| {
                let mut logits = noise(row + 1, tokens);
                for (i, logit) in logits.iter_mut().enumerate() {
                    let likely = (i as u64 * 7919 + row) % (tokens as u64 / 20 + 1) < 3;
                    *logit = *logit * 3.0 + if likely { 9.0 } else { 0.0 };
                }
                // Equal ones, and one that must not come.
                logits[tokens / 2] = logits[tokens / 3];
                logits[tokens - 1] = 13.0;
                logits[tokens - 7] = 13.0;
                logits[5] = f32::NEG_INFINITY;
                logits
            })
            .collect()
    }

    #[test]
    fn lists_have_the_likely_tokens() {
        for tokens in [64, 1000, 20_000, 202_048] {
            let rows = rows(tokens);
            for what in [
                Listed::first(),
                Listed::most(16).unwrap(),
                Listed::most(50).unwrap(),
                Listed {
                    least: 40,
                    reach: 4.0,
                    inv_temperature: 1.4,
                },
                Listed {
                    least: 0,
                    reach: 5.0,
                    inv_temperature: 0.7,
                },
            ] {
                let Some(lists) = lists(&rows, what) else {
                    eprintln!("skipped: no GPU");
                    return;
                };
                for (row, list) in rows.iter().zip(lists) {
                    let list = list.unwrap_or_else(|| panic!("{what:?} of {tokens}: too long"));
                    // All but the one that must not come.
                    let (least, reach) = (what.least.min(tokens - 1), what.reach);
                    let want = listed(row, least, reach, what.inv_temperature);
                    // The bound may lie lower, but nothing above it is missing.
                    assert!(list.bound <= want.bound, "{what:?} of {tokens}");
                    let mut all = listed(row, tokens, 0.0, 1.0).tokens;
                    all.retain(|&(_, logit)| logit >= list.bound);
                    assert_eq!(list.tokens, all, "{what:?} of {tokens}");
                    assert!(list.tokens.len() >= least);
                    if what.inv_temperature > 0.0 {
                        let off = list.sum / want.sum - 1.0;
                        assert!(off.abs() < 1e-5, "{what:?} of {tokens}: {off}");
                    }
                }
            }
        }
    }

    /// More tokens than a list has room for are no list, nor are no numbers.
    #[test]
    fn long_lists_are_none() {
        let even = vec![vec![1.0f32; 4000], vec![f32::NEG_INFINITY; 4000]];
        let Some(lists) = lists(&even, Listed::first()) else {
            eprintln!("skipped: no GPU");
            return;
        };
        assert!(lists[0].is_none());
        // Nothing can be chosen.
        assert!(lists[1].is_none());
    }

    /// The GPU's list and all logits lead to the same token.
    #[test]
    fn choices_from_lists_are_those_from_all_logits() {
        let mut rows = rows(20_000);
        for temperature in [0.5, 0.7, 1.0] {
            let params = SamplingParams {
                temperature,
                ..SamplingParams::default()
            };
            let mut rng = Rng::new(3);
            let taste = Taste::new(&params, &rng).unwrap();
            let Some(lists) = lists(&rows, Listed::choice(&taste)) else {
                eprintln!("skipped: no GPU");
                return;
            };
            for _ in 0..50 {
                for (row, list) in rows.iter_mut().zip(&lists) {
                    let mut same = rng.clone();
                    let all = crate::sampler::sample_token(row, &[], &params, &mut rng).unwrap();
                    let picked = taste.pick(list.as_ref().unwrap(), &mut same);
                    assert_eq!(picked, Some(all), "at {temperature}");
                }
            }
        }
    }
}
