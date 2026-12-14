//! Vulkan format, aspect, layout, and barrier helpers.

use ash::vk;
use mln_gfx::gpu::validation::TextureInfo as Info;
use mln_gfx::gpu::{GpuError, TextureFormat, TextureUsage};

use super::Texture;

pub(super) fn vk_error(what: &str) -> impl FnOnce(vk::Result) -> GpuError + '_ {
    move |error| match error {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            GpuError::OutOfMemory(format!("{what}: {error}"))
        }
        _ => GpuError::Invalid(format!("{what}: {error}")),
    }
}

pub(super) fn aspect(format: TextureFormat) -> vk::ImageAspectFlags {
    if format.has_stencil() {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else if format.is_depth() {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

/// The layout a texture of `usage` stays in between commands.
pub(super) fn resting_layout(format: TextureFormat, usage: TextureUsage) -> vk::ImageLayout {
    if usage.sampled {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    } else if usage.render_target && format.is_depth() {
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    } else if usage.render_target {
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    } else {
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
    }
}

/// Of `aspect`, `level_count` mip levels from `base_mip_level`.
pub(super) fn levels(aspect: vk::ImageAspectFlags, base_mip_level: u32, level_count: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level, level_count, base_array_layer: 0, layer_count: 1 }
}

pub(super) fn clear_color(color: mln_gfx::Rgba) -> vk::ClearValue {
    vk::ClearValue { color: vk::ClearColorValue { float32: [color.r, color.g, color.b, color.a] } }
}

pub(super) fn texture_info(texture: &Texture) -> Info {
    Info { format: Some(texture.format), size: texture.size, usage: texture.usage }
}

/// A barrier that moves `texture` between queue families, in its resting
/// layout.
pub(super) fn ownership_barrier(
    texture: &Texture,
    (from, to): (u32, u32),
    (src_access, dst_access): (vk::AccessFlags, vk::AccessFlags),
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(texture.layout)
        .new_layout(texture.layout)
        .src_queue_family_index(from)
        .dst_queue_family_index(to)
        .image(texture.image.image())
        .subresource_range(levels(texture.aspect, 0, texture.mip_levels))
}

/// Records a barrier between all memory accesses of `stages`.
pub(super) fn memory_barrier(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    (src_stage, dst_stage): (vk::PipelineStageFlags, vk::PipelineStageFlags),
    (src_access, dst_access): (vk::AccessFlags, vk::AccessFlags),
) {
    let barrier = vk::MemoryBarrier::default().src_access_mask(src_access).dst_access_mask(dst_access);
    // SAFETY: the command buffer is recording outside a render pass.
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}
