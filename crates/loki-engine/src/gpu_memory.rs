//! How much video memory there is, and buffers that take no more than they need.

use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::gpu_gemm::UNIT_BYTES;
use crate::memory::HostMemory;

const MIB: u64 = 1024 * 1024;

/// Video memory that programs find free on a card with 16 GB. The default budgets
/// of the backends were chosen on one.
const TUNED_MIB: u64 = 15_280;

/// `wgpu` gives larger buffers memory of their own.
const LARGEST_SHARED: u64 = 32 * MIB;
/// Smaller buffers waste too little to care.
const SMALLEST_EXACT: u64 = MIB;

/// Video memory of the GPU in MiB that this process may use, less than there is if
/// other programs need some too. Asked once, before the model takes its share.
/// `None` if the graphics API does not tell.
pub fn available_mib() -> Option<u64> {
    static AVAILABLE: OnceLock<Option<u64>> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        let (adapter, _) = crate::gpu::pick_adapter().ok()?;
        let kind = adapter.get_info().device_type;
        let bytes = platform::available(&adapter)?;
        let bytes = match (kind, HostMemory::cached().total_bytes()) {
            // It is main memory, which the rest of the system needs as well.
            (wgpu::DeviceType::IntegratedGpu, Some(total)) => bytes.min(total / 3),
            _ => bytes,
        };
        Some(bytes / MIB)
    })
}

/// Video memory in bytes that this process may still take, if the graphics API tells.
pub(crate) fn left(device: &wgpu::Device) -> Option<u64> {
    platform::left(device)
}

/// MiB that the default budgets leave for the image encoder.
static FOR_IMAGES: AtomicU64 = AtomicU64::new(0);

/// Let the default budgets of the model that is loaded next leave so much video memory free.
/// Once the memory is full, the driver moves parts of the model out of it, and reading a
/// prompt took three times as long.
pub(crate) fn leave_free(bytes: u64) {
    FOR_IMAGES.store(bytes.div_ceil(MIB), Ordering::Relaxed);
}

/// Default budget in MiB of a backend that asks for `base_mib` on a card with 16 GB:
/// what remains if as much stays free as there.
pub fn default_vram_budget_mib_for(memory: &HostMemory, base_mib: u64, low_memory: bool) -> u64 {
    let base = available_mib().map_or(base_mib, |available| {
        scaled(base_mib, available, FOR_IMAGES.load(Ordering::Relaxed))
    });
    crate::memory::default_vram_budget_mib_for(memory, base, low_memory)
}

/// [`default_vram_budget_mib_for`] for this computer.
pub fn default_vram_budget_mib(base_mib: u64, low_memory: bool) -> u64 {
    default_vram_budget_mib_for(&HostMemory::cached(), base_mib, low_memory)
}

fn scaled(base_mib: u64, available_mib: u64, for_images: u64) -> u64 {
    // For the driver, kernels and intermediate results. Models with a smaller base leave more
    // than they need: MiMo took 12.0 of 15 GiB with images.
    let beside = TUNED_MIB.saturating_sub(base_mib).max(for_images);
    available_mib
        .saturating_sub(beside)
        .max(available_mib / 2)
        .max(1)
}

/// A buffer for weights.
///
/// `wgpu` rounds the memory of buffers below 32 MiB up to the next power of two,
/// which wastes one to two GiB on the matrices of a large model. These buffers have
/// memory of their own.
pub(crate) struct WeightBuffer {
    buffer: wgpu::Buffer,
    /// Freed after the buffer.
    _memory: Option<platform::Memory>,
}

impl WeightBuffer {
    /// For storage and copies. If there is no memory left, the error scope of the
    /// device gets to know.
    pub(crate) fn new(device: &Arc<wgpu::Device>, label: &str, bytes: u64) -> Self {
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        // The kernels load weights in units.
        let bytes = bytes.max(1).next_multiple_of(UNIT_BYTES as u64);
        let descriptor = wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage,
            mapped_at_creation: false,
        };
        let wasted = bytes.next_power_of_two() - bytes;
        if (SMALLEST_EXACT..LARGEST_SHARED).contains(&bytes) && wasted > bytes / 16 {
            if let Some((buffer, memory)) = platform::exact(device, &descriptor) {
                return Self {
                    buffer,
                    _memory: Some(memory),
                };
            }
        }
        Self {
            buffer: device.create_buffer(&descriptor),
            _memory: None,
        }
    }
}

impl WeightBuffer {
    /// A buffer that starts with `bytes`.
    pub(crate) fn init(
        device: &Arc<wgpu::Device>,
        queue: &wgpu::Queue,
        label: &str,
        bytes: &[u8],
    ) -> Self {
        let buffer = Self::new(device, label, bytes.len() as u64);
        let whole = bytes.len() / 4 * 4;
        queue.write_buffer(&buffer, 0, &bytes[..whole]);
        if whole < bytes.len() {
            let mut last = [0u8; 4];
            last[..bytes.len() - whole].copy_from_slice(&bytes[whole..]);
            queue.write_buffer(&buffer, whole as u64, &last);
        }
        buffer
    }
}

impl Deref for WeightBuffer {
    type Target = wgpu::Buffer;

    fn deref(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

/// Without Vulkan.
#[cfg(not(any(windows, target_os = "linux")))]
mod platform {
    use super::*;

    pub(super) enum Memory {}

    pub(super) fn available(_: &wgpu::Adapter) -> Option<u64> {
        // Apple's GPUs may use about two thirds of the main memory.
        HostMemory::cached()
            .total_bytes()
            .map(|total| total / 3 * 2)
    }

    pub(super) fn left(_: &wgpu::Device) -> Option<u64> {
        None
    }

    pub(super) fn exact(
        _: &Arc<wgpu::Device>,
        _: &wgpu::BufferDescriptor<'_>,
    ) -> Option<(wgpu::Buffer, Memory)> {
        None
    }
}

#[cfg(any(windows, target_os = "linux"))]
use vulkan as platform;

#[cfg(any(windows, target_os = "linux"))]
pub(crate) mod vulkan {
    use std::sync::Arc;

    use ash::vk;
    use wgpu::hal::api::Vulkan;

    /// Memory of a buffer that `wgpu` did not allocate.
    pub(crate) struct Memory {
        device: Arc<wgpu::Device>,
        memory: vk::DeviceMemory,
    }

    impl Drop for Memory {
        fn drop(&mut self) {
            self.device.poll(wgpu::Maintain::Wait);
            // SAFETY: the GPU is done with the buffer, which its owner drops too.
            unsafe {
                self.device.as_hal::<Vulkan, _, _>(|device| {
                    if let Some(device) = device {
                        device.raw_device().free_memory(self.memory, None);
                    }
                });
            }
        }
    }

    /// Bytes of the largest heap in video memory that this process may use.
    pub(super) fn available(adapter: &wgpu::Adapter) -> Option<u64> {
        // SAFETY: only queries.
        unsafe {
            adapter.as_hal::<Vulkan, _, _>(|adapter| {
                let adapter = adapter?;
                let gpu = adapter.raw_physical_device();
                let (heap, budget) = heap(adapter.shared_instance(), gpu)?;
                Some(match budget {
                    Some([budget, _]) => budget.min(heap),
                    // The rest is a guess at what the system keeps.
                    None => heap / 16 * 15,
                })
            })
        }
    }

    /// Bytes of that heap that this process may still take.
    pub(super) fn left(device: &wgpu::Device) -> Option<u64> {
        // SAFETY: only queries.
        let known = unsafe {
            device.as_hal::<Vulkan, _, _>(|device| {
                let device = device?;
                heap(device.shared_instance(), device.raw_physical_device())
            })
        };
        let (heap, budget) = known??;
        budget.map(|[budget, used]| budget.min(heap).saturating_sub(used))
    }

    /// Size of the largest heap in video memory and, if the driver tells, how much of it
    /// this process may use and does use.
    unsafe fn heap(
        shared: &wgpu::hal::vulkan::InstanceShared,
        gpu: vk::PhysicalDevice,
    ) -> Option<(u64, Option<[u64; 2]>)> {
        let instance = shared.raw_instance();
        let properties = instance.get_physical_device_memory_properties(gpu);
        let heaps = &properties.memory_heaps[..properties.memory_heap_count as usize];
        let (index, heap) = heaps
            .iter()
            .enumerate()
            .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, heap)| heap.size)?;
        let version = instance
            .get_physical_device_properties(gpu)
            .api_version
            .min(shared.instance_api_version());
        let extensions = instance.enumerate_device_extension_properties(gpu);
        let tells = version >= vk::API_VERSION_1_1
            && extensions.is_ok_and(|extensions| {
                extensions.iter().any(|extension| {
                    let name = std::ffi::CStr::from_ptr(extension.extension_name.as_ptr());
                    name == vk::ExtMemoryBudgetFn::name()
                })
            });
        if !tells {
            return Some((heap.size, None));
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::builder().push_next(&mut budget);
        instance.get_physical_device_memory_properties2(gpu, &mut properties);
        let known = [budget.heap_budget[index], budget.heap_usage[index]];
        Some((heap.size, Some(known)))
    }

    /// A buffer with memory of exactly its size.
    pub(super) fn exact(
        device: &Arc<wgpu::Device>,
        descriptor: &wgpu::BufferDescriptor<'_>,
    ) -> Option<(wgpu::Buffer, Memory)> {
        type Flags = vk::MemoryPropertyFlags;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let avoided = Flags::HOST_VISIBLE | Flags::LAZILY_ALLOCATED;
        let kind = [Flags::DEVICE_LOCAL, avoided];
        let (raw, memory, _) = allocate(device, descriptor.size, usage, kind, false)
            // GPUs without memory of their own have no other kind.
            .or_else(|| {
                let kind = [Flags::DEVICE_LOCAL, Flags::LAZILY_ALLOCATED];
                allocate(device, descriptor.size, usage, kind, false)
            })?;
        // SAFETY: `raw` was created by this device with these usages and has memory.
        // The caller writes the contents before anything reads them.
        let buffer = unsafe {
            device.create_buffer_from_hal::<Vulkan>(
                wgpu::hal::vulkan::Device::buffer_from_raw(raw),
                descriptor,
            )
        };
        Some((buffer, memory))
    }

    /// A buffer of `bytes` in memory with the first `kind` of properties and none of
    /// the second, and where it is mapped if it should be.
    pub(crate) fn allocate(
        owner: &Arc<wgpu::Device>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        kind: [vk::MemoryPropertyFlags; 2],
        map: bool,
    ) -> Option<(vk::Buffer, Memory, *mut u8)> {
        // SAFETY: nothing here destroys what belongs to `wgpu`.
        let made = unsafe {
            owner.as_hal::<Vulkan, _, _>(|device| {
                let device = device?;
                let properties = device
                    .shared_instance()
                    .raw_instance()
                    .get_physical_device_memory_properties(device.raw_physical_device());
                let device = device.raw_device();
                let info = vk::BufferCreateInfo::builder()
                    .size(bytes)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE);
                let buffer = device.create_buffer(&info, None).ok()?;
                let made = back(device, &properties, buffer, kind, map);
                if made.is_none() {
                    device.destroy_buffer(buffer, None);
                }
                made.map(|(memory, at)| (buffer, memory, at))
            })
        };
        let (buffer, memory, at) = made.flatten()?;
        let memory = Memory {
            device: Arc::clone(owner),
            memory,
        };
        Some((buffer, memory, at))
    }

    /// Give `buffer` memory.
    unsafe fn back(
        device: &ash::Device,
        properties: &vk::PhysicalDeviceMemoryProperties,
        buffer: vk::Buffer,
        [wanted, avoided]: [vk::MemoryPropertyFlags; 2],
        map: bool,
    ) -> Option<(vk::DeviceMemory, *mut u8)> {
        type Flags = vk::MemoryPropertyFlags;
        let needs = device.get_buffer_memory_requirements(buffer);
        // AMD has a second kind of such memory for special devices only.
        let avoided = avoided | Flags::DEVICE_COHERENT_AMD | Flags::PROTECTED;
        let types = &properties.memory_types[..properties.memory_type_count as usize];
        let index = types.iter().enumerate().position(|(index, ty)| {
            needs.memory_type_bits & (1 << index) != 0
                && ty.property_flags.contains(wanted)
                && !ty.property_flags.intersects(avoided)
        })?;
        // The window onto video memory may be small and is needed by others too.
        let heap = properties.memory_heaps[types[index].heap_index as usize].size;
        if map && needs.size > heap / 16 {
            return None;
        }
        let info = vk::MemoryAllocateInfo::builder()
            .allocation_size(needs.size)
            .memory_type_index(index as u32);
        let memory = device.allocate_memory(&info, None).ok()?;
        let bound = device.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
            if map {
                device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            } else {
                Ok(std::ptr::null_mut())
            }
        });
        match bound {
            Ok(at) => Some((memory, at.cast())),
            Err(_) => {
                device.free_memory(memory, None);
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_follow_the_video_memory() {
        // The card of the defaults.
        assert_eq!(scaled(12_288, TUNED_MIB, 0), 12_288);
        assert_eq!(scaled(14_336, TUNED_MIB, 0), 14_336);
        // Larger and smaller ones, and one that another program uses too.
        assert_eq!(scaled(12_288, TUNED_MIB + 8192, 0), 12_288 + 8192);
        assert_eq!(scaled(12_288, 11_264, 0), 8272);
        assert_eq!(scaled(12_288, 3584, 0), 1792);
        // With images, there is room beside the first already.
        assert_eq!(scaled(12_288, TUNED_MIB, 400), 12_288);
        assert_eq!(scaled(15_360, TUNED_MIB, 400), TUNED_MIB - 400);
        // More than there is.
        assert_eq!(scaled(20_480, TUNED_MIB, 0), TUNED_MIB);
        assert_eq!(scaled(15_360, 0, 0), 1);
    }

    #[test]
    fn weight_buffers_keep_their_contents() {
        let Ok((_, device, queue)) = crate::gpu::test_shared_device() else {
            eprintln!("no GPU, skipped");
            return;
        };
        // 5 MiB: `wgpu` would take 8.
        let words: Vec<u32> = (0..5 << 18)
            .map(|i: u32| i.wrapping_mul(0x9e37_79b9))
            .collect();
        let bytes = words.len() as u64 * 4;
        let buffer = WeightBuffer::new(&device, "weights", bytes);
        if cfg!(any(windows, target_os = "linux")) {
            eprintln!("memory of its own: {}", buffer._memory.is_some());
        }
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&words));
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, bytes);
        queue.submit(Some(encoder.finish()));
        drop(buffer);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::Maintain::Wait);
        let view = readback.slice(..).get_mapped_range();
        assert_eq!(bytemuck::cast_slice::<u8, u32>(&view), words);
        eprintln!("available: {:?} MiB", available_mib());
    }
}
