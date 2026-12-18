#![expect(unsafe_code, reason = "Vulkan compute pipeline and dispatch via ash")]

use std::sync::Arc;

use ash::vk;
use mln_engine::image::{GpuImage, WeakGpuImage};
use mln_gfx::Size;
use mln_vulkan::{Device, VulkanImage};

use super::{SHEET_HEIGHT, SHEET_WIDTH};

const COMP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/forecast_sheet.spv"));
const MAX_SLOTS: u32 = 8;

struct OwnedImage {
    device: Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

impl Drop for OwnedImage {
    fn drop(&mut self) {
        let vk_dev = self.device.ash_device();
        // SAFETY: `VulkanImage` drops only after the last submit copying it finishes.
        unsafe {
            vk_dev.destroy_image_view(self.view, None);
            vk_dev.destroy_image(self.image, None);
            vk_dev.free_memory(self.memory, None);
        }
    }
}

struct Slot {
    owned: Arc<OwnedImage>,
    descriptor: vk::DescriptorSet,
    frame: WeakGpuImage,
}

pub(super) struct Painter {
    device: Device,
    set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    fence_pending: bool,
    slots: Vec<Slot>,
}

impl Painter {
    pub(super) fn new(device: &Device) -> Option<Self> {
        let vk_dev = device.ash_device();
        let raw = device.raw();
        // SAFETY: `device` is a valid Vulkan device owned by the map.
        unsafe {
            let binding = vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE);
            let set_layout = vk_dev
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding)),
                    None,
                )
                .ok()?;
            let pool_size =
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: MAX_SLOTS };
            let descriptor_pool = vk_dev
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(MAX_SLOTS)
                        .pool_sizes(std::slice::from_ref(&pool_size)),
                    None,
                )
                .ok()?;
            let push = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: size_of::<f32>() as u32,
            };
            let pipeline_layout = vk_dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&set_layout))
                        .push_constant_ranges(std::slice::from_ref(&push)),
                    None,
                )
                .ok()?;

            let words: Vec<u32> =
                COMP_SPV.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let module = vk_dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).ok()?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"cs_main");
            let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(pipeline_layout);
            let pipeline = vk_dev.create_compute_pipelines(vk::PipelineCache::null(), &[info], None).ok()?[0];
            vk_dev.destroy_shader_module(module, None);

            let command_pool = vk_dev
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                        .queue_family_index(raw.queue_family_index),
                    None,
                )
                .ok()?;
            let command_buffer = vk_dev
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .ok()?[0];
            let fence = vk_dev.create_fence(&vk::FenceCreateInfo::default(), None).ok()?;

            Some(Self {
                device: device.clone(),
                set_layout,
                descriptor_pool,
                pipeline_layout,
                pipeline,
                command_pool,
                command_buffer,
                fence,
                fence_pending: false,
                slots: Vec::new(),
            })
        }
    }

    pub(super) fn matches(&self, device: &Device) -> bool {
        self.device.ash_device().handle() == device.ash_device().handle()
    }

    pub(super) fn render(&mut self, seconds: f32) -> Option<GpuImage> {
        let idx = if let Some(i) = self.slots.iter().position(|slot| !slot.frame.is_live()) {
            i
        } else if (self.slots.len() as u32) < MAX_SLOTS {
            let owned = allocate_slot(&self.device)?;
            let vk_dev = self.device.ash_device();
            // SAFETY: descriptor pool has capacity for `MAX_SLOTS` storage-image sets.
            let descriptor = unsafe {
                let set = vk_dev
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(self.descriptor_pool)
                            .set_layouts(std::slice::from_ref(&self.set_layout)),
                    )
                    .ok()?[0];
                let img_info = vk::DescriptorImageInfo {
                    image_view: owned.view,
                    image_layout: vk::ImageLayout::GENERAL,
                    ..Default::default()
                };
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(std::slice::from_ref(&img_info));
                vk_dev.update_descriptor_sets(&[write], &[]);
                set
            };
            self.slots.push(Slot { owned: Arc::new(owned), descriptor, frame: WeakGpuImage::default() });
            self.slots.len() - 1
        } else {
            return None;
        };
        let owned = Arc::clone(&self.slots[idx].owned);
        let descriptor = self.slots[idx].descriptor;
        let vk_dev = self.device.ash_device();

        // SAFETY: `self.fence` guards `self.command_buffer`, and `with_queue`
        // serializes submission on the shared Vulkan queue.
        unsafe {
            if self.fence_pending {
                vk_dev.wait_for_fences(&[self.fence], true, u64::MAX).ok()?;
                vk_dev.reset_fences(&[self.fence]).ok()?;
                self.fence_pending = false;
            }
            vk_dev.reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty()).ok()?;
            vk_dev
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .ok()?;
            let subresource = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_general = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                .image(owned.image)
                .subresource_range(subresource);
            vk_dev.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_general],
            );
            vk_dev.cmd_bind_pipeline(self.command_buffer, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            vk_dev.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[descriptor],
                &[],
            );
            vk_dev.cmd_push_constants(
                self.command_buffer,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &seconds.to_ne_bytes(),
            );
            vk_dev.cmd_dispatch(self.command_buffer, SHEET_WIDTH / 8, SHEET_HEIGHT / 8, 1);
            let to_src = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .image(owned.image)
                .subresource_range(subresource);
            vk_dev.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src],
            );
            vk_dev.end_command_buffer(self.command_buffer).ok()?;

            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.command_buffer));
            self.device.with_queue(|queue| vk_dev.queue_submit(queue, &[submit], self.fence)).ok()?;
            self.fence_pending = true;
        }

        // SAFETY: `owned.image` is R8G8B8A8_UNORM with TRANSFER_SRC usage,
        // transitioned to TRANSFER_SRC_OPTIMAL after compute writes on the
        // shared queue, and `owned` keeps it alive until all copies finish.
        let image = unsafe { VulkanImage::new(&self.device, owned.image, Size::new(SHEET_WIDTH, SHEET_HEIGHT), owned) };
        let handle = GpuImage::new(image);
        self.slots[idx].frame = handle.downgrade();
        Some(handle)
    }
}

impl Drop for Painter {
    fn drop(&mut self) {
        let vk_dev = self.device.ash_device();
        // SAFETY: wait for our own command buffer before destroying pipeline objects.
        unsafe {
            if self.fence_pending {
                let _ = vk_dev.wait_for_fences(&[self.fence], true, u64::MAX);
            }
            vk_dev.destroy_fence(self.fence, None);
            vk_dev.destroy_command_pool(self.command_pool, None);
            vk_dev.destroy_pipeline(self.pipeline, None);
            vk_dev.destroy_pipeline_layout(self.pipeline_layout, None);
            vk_dev.destroy_descriptor_pool(self.descriptor_pool, None);
            vk_dev.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

fn allocate_slot(device: &Device) -> Option<OwnedImage> {
    let vk_dev = device.ash_device();
    let instance = device.ash_instance();
    let physical = device.raw().physical_device;
    // SAFETY: standard Vulkan storage image, device-local memory, and view setup.
    unsafe {
        let image = vk_dev
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D { width: SHEET_WIDTH, height: SHEET_HEIGHT, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .ok()?;
        let req = vk_dev.get_image_memory_requirements(image);
        let mem_props = instance.get_physical_device_memory_properties(physical);
        let mem_type = (0..mem_props.memory_type_count).find(|&i| {
            (req.memory_type_bits & (1 << i)) != 0
                && mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })?;
        let memory = vk_dev
            .allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type),
                None,
            )
            .ok()?;
        vk_dev.bind_image_memory(image, memory, 0).ok()?;
        let view = vk_dev
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
            .ok()?;
        Some(OwnedImage { device: device.clone(), image, memory, view })
    }
}
