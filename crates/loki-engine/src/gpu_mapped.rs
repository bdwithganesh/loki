//! Video memory that the CPU writes directly.
//!
//! `wgpu` fills video memory in two steps: the CPU writes to main memory and the
//! GPU copies it, during which it does nothing else. Most systems map some or all
//! of the video memory into the address space of the CPU ("resizable BAR"), and
//! then the CPU can put data straight where the kernels read them, while the GPU
//! works on something else. GPUs without memory of their own skip a copy that way.

use std::ops::Range;

/// A storage and uniform buffer in video memory, mapped for writing as long as it
/// lives.
pub(crate) struct MappedBuffer {
    buffer: wgpu::Buffer,
    at: *mut u8,
    len: usize,
    #[cfg(any(windows, target_os = "linux"))]
    _memory: vulkan::Memory,
}

// SAFETY: the pointer belongs to the buffer, and writing through it is up to the
// callers of `slice`.
unsafe impl Send for MappedBuffer {}
unsafe impl Sync for MappedBuffer {}

impl MappedBuffer {
    /// `None` if the backend or the GPU cannot do that, or has no room.
    #[cfg(any(windows, target_os = "linux"))]
    pub(crate) fn new(
        device: &std::sync::Arc<wgpu::Device>,
        label: &str,
        len: usize,
    ) -> Option<Self> {
        let len = len.max(16).next_multiple_of(16);
        let (raw, memory, at) = vulkan::allocate(device, len as u64)?;
        // SAFETY: `raw` was created by this device with these usages, has memory,
        // and its contents may be anything.
        let buffer = unsafe {
            device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(
                wgpu::hal::vulkan::Device::buffer_from_raw(raw),
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: len as u64,
                    usage: vulkan::USAGE,
                    mapped_at_creation: false,
                },
            )
        };
        Some(Self {
            buffer,
            at,
            len,
            _memory: memory,
        })
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    pub(crate) fn new(_: &std::sync::Arc<wgpu::Device>, _: &str, _: usize) -> Option<Self> {
        None
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Bytes of the buffer. They should only be written, reading is very slow.
    ///
    /// # Safety
    ///
    /// Until the slice is gone, nobody else may use the range, neither on the CPU
    /// nor in submitted work of the GPU.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice(&self, range: Range<usize>) -> &mut [u8] {
        assert!(range.start <= range.end && range.end <= self.len);
        std::slice::from_raw_parts_mut(self.at.add(range.start), range.len())
    }
}

#[cfg(any(windows, target_os = "linux"))]
mod vulkan {
    use ash::vk;
    use std::sync::Arc;
    use wgpu::hal::api::Vulkan;

    pub(super) const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
        .union(wgpu::BufferUsages::UNIFORM)
        .union(wgpu::BufferUsages::COPY_SRC);

    pub(super) struct Memory {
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

    /// A buffer of `len` bytes, its memory, and where that is mapped.
    pub(super) fn allocate(
        owner: &Arc<wgpu::Device>,
        len: u64,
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
                    .size(len)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::UNIFORM_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE);
                let buffer = device.create_buffer(&info, None).ok()?;
                let made = back(device, &properties, buffer);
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

    /// Give `buffer` video memory and map it.
    unsafe fn back(
        device: &ash::Device,
        properties: &vk::PhysicalDeviceMemoryProperties,
        buffer: vk::Buffer,
    ) -> Option<(vk::DeviceMemory, *mut u8)> {
        type Flags = vk::MemoryPropertyFlags;
        let needs = device.get_buffer_memory_requirements(buffer);
        let wanted = Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
        // AMD has a second kind of such memory for special devices only.
        let avoided = Flags::DEVICE_COHERENT_AMD | Flags::PROTECTED;
        let types = &properties.memory_types[..properties.memory_type_count as usize];
        let index = types.iter().enumerate().position(|(index, ty)| {
            needs.memory_type_bits & (1 << index) != 0
                && ty.property_flags.contains(wanted)
                && !ty.property_flags.intersects(avoided)
        })?;
        // The window onto video memory may be small and is needed by others too.
        let heap = properties.memory_heaps[types[index].heap_index as usize].size;
        if needs.size > heap / 16 {
            return None;
        }
        let info = vk::MemoryAllocateInfo::builder()
            .allocation_size(needs.size)
            .memory_type_index(index as u32);
        let memory = device.allocate_memory(&info, None).ok()?;
        let mapped = device.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
            device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        });
        match mapped {
            Ok(at) => Some((memory, at.cast())),
            Err(_) => {
                device.free_memory(memory, None);
                None
            }
        }
    }
}
