//! The [`Gpu`] interface on Vulkan.

mod helpers;
mod pipeline;

use std::any::Any;
use std::collections::VecDeque;
use std::collections::hash_map::Entry;
use std::mem::ManuallyDrop;

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocator;
use mln_gfx::Size;
use mln_gfx::gpu::validation::{
    self, BindingsTags, BufferInfo, GeometryTags, LayoutTags, Lookup, PipelineTags, SamplerInfo, ShaderBinding,
    TextureInfo as Info, no_pass, open_pass,
};
use mln_gfx::gpu::{
    BindingsDesc, BindingsId, BufferDesc, BufferId, BufferRange, BufferUsage, BufferWindows, Caps, ClipDepthRange,
    CompileJob, Draw, FramebufferOrigin, GeometryDesc, GeometryId, Gpu, GpuError, LoadOp, PassDesc, PassState,
    PipelineDesc, PipelineId, PipelineKey, ReadbackId, ResourceId, SampleCounts, SamplerId, ShaderId, ShaderKey,
    SlotMap, StagingPages, StencilClearMethod, StoreOp, TextureDesc, TextureFormat, TextureId, TextureRegion,
    TextureUsage, VertexStep, Wait, WindowRing,
};
use mln_gfx::prepared::Prepared;
use mln_gfx::shaders::bindings::TextureSlot;
use mln_gfx::shaders::layout::{
    self, DescriptorSetType, IMAGE_TEXTURE_COUNT, UBO_INDEX_PUSH_CONSTANT_SIZE, image_sampler_binding,
    image_texture_binding,
};
use mln_gfx::shaders::program::Program;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureFilterType, TextureWrapType};
use mln_gfx::util_hash::HashMap;
use mln_gfx::video::ImportedPlanes;
#[cfg(unix)]
use mln_gfx::video::{DmaBufPlane, GpuFrame, PlaneLayout};

use self::helpers::{
    aspect, levels, memory_barrier, ownership_barrier, resting_layout, texture_dst_sync, texture_info, vk_error,
    vk_sample_count,
};
use self::pipeline::build_pipeline;
use crate::allocation::{BufferAllocation, ImageAllocation, transition_image};
use crate::custom_layer::{CustomLayerEncoder, CustomLayerPass};
use crate::descriptor_set::{
    DescriptorPoolGrowable, VERTEX_STAGE_STORAGE_BUFFERS, buffer_shape, build_descriptor_set_layout,
    build_pipeline_layout,
};
use crate::device::Device;
use crate::offline;

/// The sets each descriptor pool starts with room for.
const DESCRIPTOR_POOL_SIZE: u32 = 256;

/// The largest write that goes into the command buffer itself
/// (`vkCmdUpdateBuffer`) rather than through a staging buffer.
const MAX_INLINE_WRITE: usize = 65536;

struct Buffer {
    allocation: BufferAllocation,
    size: u64,
    usage: BufferUsage,
    /// The `uploads_epoch` of the last write to it, for a buffer that
    /// writes reach through `uploads`.
    written: u64,
    /// The windows of a uniform or storage buffer.
    windows: Option<BufferWindows>,
}

/// Copies `bytes` into `allocation` at `offset` in host-visible memory.
fn copy_mapped(allocation: &BufferAllocation, offset: usize, bytes: &[u8]) {
    let into = allocation.mapped_buffer();
    debug_assert!(!into.is_null());
    // SAFETY: the mapping holds the range, outside `bytes`, which no
    // batch in flight reads (`VulkanGpu::open_window`, `VulkanGpu::stage`).
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), into.add(offset), bytes.len());
    }
}

/// A texture's image: one this backend made, one it imported, which stays
/// the caller's, or a plane of a video frame that it imported.
enum Image {
    Owned(ImageAllocation),
    Imported {
        image: vk::Image,
        view: vk::ImageView,
    },
    /// A dmabuf video frame plane, destroyed by this backend along with `keep_alive`.
    #[cfg(unix)]
    Video {
        plane: crate::video_import::Plane,
        keep_alive: mln_gfx::gpu::GpuImage,
    },
}

impl Image {
    fn image(&self) -> vk::Image {
        match self {
            Image::Owned(allocation) => allocation.image(),
            Image::Imported { image, .. } => *image,
            #[cfg(unix)]
            Image::Video { plane, .. } => plane.image,
        }
    }

    fn image_view(&self) -> vk::ImageView {
        match self {
            Image::Owned(allocation) => allocation.image_view(),
            Image::Imported { view, .. } => *view,
            #[cfg(unix)]
            Image::Video { plane, .. } => plane.view,
        }
    }

    /// The view of level 0, which framebuffers take.
    fn level_view(&self) -> vk::ImageView {
        match self {
            Image::Owned(allocation) => allocation.level_view(),
            Image::Imported { view, .. } => *view,
            #[cfg(unix)]
            Image::Video { plane, .. } => plane.view,
        }
    }
}

struct Texture {
    image: Image,
    format: TextureFormat,
    vk_format: vk::Format,
    size: Size,
    usage: TextureUsage,
    aspect: vk::ImageAspectFlags,
    mipmapped: bool,
    mip_levels: u32,
    sample_count: u8,
    /// The layout the image is in between commands, at every level.
    layout: vk::ImageLayout,
    /// The queue family that each flush whose passes draw into the image
    /// releases it to.
    release_to: Option<u32>,
    /// Whether it is in `release_to`'s hands.
    released: bool,
    /// The semaphores that the next flush whose passes draw into it, or
    /// that reads it back, waits for: of
    /// [`wait_before_using`](VulkanGpu::wait_before_using).
    waits: Vec<(vk::Semaphore, Option<u64>, vk::PipelineStageFlags)>,
}

/// An image made elsewhere, such as a swapchain's or a host's, for
/// [`VulkanGpu::import_image`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportedImage {
    pub image: vk::Image,
    /// A 2D view of its one mip level and layer, of each of its aspects.
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub size: Size,
    /// What its `VkImageUsageFlags` allow: `sampled` with `SAMPLED`,
    /// `render_target` with a color or depth-stencil attachment's,
    /// `copy_src` with `TRANSFER_SRC`.
    pub usage: TextureUsage,
    /// The layout it is in when imported, which commands that use it leave
    /// it in again. A pass that clears it reads nothing of it, so its first
    /// pass may also find it `UNDEFINED`, such as a swapchain image's.
    pub layout: vk::ImageLayout,
    /// The queue family that holds it, such as `VK_QUEUE_FAMILY_EXTERNAL`,
    /// and that each submit that draws into it releases it to again; `None`
    /// for one that stays with the device's queue. A pass or readback that
    /// reads it acquires it first; one that clears it doesn't need to. Such
    /// an image isn't sampled.
    pub release_to: Option<u32>,
}

/// A compiled program.
pub(crate) struct Shader {
    program: &'static Program,
    vertex: vk::ShaderModule,
    fragment: vk::ShaderModule,
    /// The bindings its stages use, by descriptor set.
    bindings: [Vec<(u32, layout::Resource)>; DescriptorSetType::COUNT],
    /// What its stages read from its bindings.
    reads: Vec<ShaderBinding>,
    /// Bitmask of texture slots read in the vertex stage.
    vertex_texture_slots: u8,
    /// Bit i selects the uniform for property i in the offline stages.
    uniforms: Option<u32>,
    /// Inputs present in SPIR-V but unused by this specialization.
    unused: Vec<(u32, vk::Format)>,
}

impl Shader {
    /// `location`, where the program has an attribute there that steps by
    /// `step`.
    fn location(&self, step: VertexStep, location: u32) -> Result<u32, GpuError> {
        match self.program.attribute_at(location as usize) {
            Some((at, _)) if at == step => Ok(location),
            _ => Err(GpuError::invalid(format!("{} has no {step:?} attribute at {location}", self.program.name))),
        }
    }
}

struct Pipeline {
    pipeline: vk::Pipeline,
    tags: PipelineTags,
    placeholder: bool,
}

/// A resource a descriptor set binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Resource {
    Buffer(BufferRange),
    Texture(TextureId),
    Sampler(SamplerId),
}

/// What a descriptor set is made from. The bindings its shader doesn't use
/// bind placeholders.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SetKey {
    set: DescriptorSetType,
    resources: Vec<(u32, Resource)>,
}

/// A descriptor set that bindings of the same resources share, which goes
/// back to its pool once the last of them is destroyed and the submits that
/// may use it have finished. A set that binds a uniform or storage buffer
/// has one for each of their windows; another has one.
struct DescriptorSet {
    /// The set of each window, with the pool it came from.
    sets: Vec<(vk::DescriptorSet, usize)>,
    /// The live bindings that share it.
    users: u32,
}

/// A shader's descriptor sets, by set index, as the keys of
/// [`VulkanGpu::descriptor_sets`].
struct Bindings {
    sets: [Option<SetKey>; DescriptorSetType::COUNT],
    /// The sets to bind in each window, by set index, `null` for a set the
    /// shader doesn't read.
    handles: Vec<[vk::DescriptorSet; DescriptorSetType::COUNT]>,
    /// Render-target textures these bindings expose to the vertex stage.
    vertex_render_targets: Vec<TextureId>,
    tags: BindingsTags,
}

/// The vertex buffers and offsets, and the index buffer, of draws.
struct Geometry {
    buffers: Vec<vk::Buffer>,
    offsets: Vec<u64>,
    index_buffer: vk::Buffer,
    tags: GeometryTags,
}

/// An attachment of a render pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AttachmentKey {
    format: vk::Format,
    /// The layout the image is in before and after the pass.
    layout: vk::ImageLayout,
    /// Whether the pass keeps the color or depth, rather than clearing it.
    load: bool,
    /// Whether the pass keeps the stencil, for a format with one.
    stencil_load: bool,
    /// Whether the pass stores the color or depth when it ends, rather than
    /// leaving it undefined.
    store: bool,
    /// Whether the pass stores the stencil when it ends, for a format with
    /// one.
    stencil_store: bool,
}

/// A single-sampled color resolve attachment of a multisampled render pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ResolveKey {
    format: vk::Format,
    /// The layout the resolve image is left in after the pass.
    layout: vk::ImageLayout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RenderPassKey {
    sample_count: u8,
    color: Option<AttachmentKey>,
    resolve: Option<ResolveKey>,
    depth_stencil: Option<AttachmentKey>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FramebufferKey {
    render_pass: vk::RenderPass,
    color: Option<TextureId>,
    resolve: Option<TextureId>,
    depth_stencil: Option<TextureId>,
}

/// A texture's texels, copied into a buffer the CPU reads.
struct Readback {
    staging: BufferAllocation,
    /// The bytes of the texels, at the start of `staging`.
    len: usize,
    /// The serial of the submit that copies them.
    serial: u64,
}

/// A submit the GPU may still be running.
struct Submission {
    serial: u64,
    fence: vk::Fence,
    command_buffers: Vec<vk::CommandBuffer>,
}

/// Something to destroy once the submits that may use it are done.
enum Garbage {
    Buffer(BufferAllocation),
    Image(ImageAllocation),
    Sampler(vk::Sampler),
    Pipeline(vk::Pipeline),
    Framebuffer(vk::Framebuffer),
    DescriptorSet(DescriptorSetType, usize, vk::DescriptorSet),
    /// A caller's objects, which [`VulkanGpu::destroy_later`] destroys.
    Task(Box<dyn FnOnce(&ash::Device)>),
}

/// The open render pass, and what the draws in it set so far: `None` or a
/// null set where a draw sets it again.
struct OpenPass {
    state: PassState,
    render_pass: vk::RenderPass,
    extent: vk::Extent2D,
    sample_count: u8,
    color_format: vk::Format,
    depth_stencil_format: vk::Format,
    /// Whether the depth attachment has a stencil, which
    /// [`Gpu::clear_stencil`] clears.
    has_stencil: bool,
    sets: [vk::DescriptorSet; DescriptorSetType::COUNT],
    placeholder_slot: Option<u32>,
}

impl OpenPass {
    /// Forgets what the draws set, as after a custom layer drew.
    fn forget_state(&mut self) {
        self.state.forget();
        self.sets = [vk::DescriptorSet::null(); DescriptorSetType::COUNT];
        self.placeholder_slot = None;
    }
}

/// A [`Gpu`] on a Vulkan [`Device`].
///
/// Each flush is one batch on the device's queue, made holding the host's
/// lock on it where the host submits to it too
/// ([`Device::with_queue_lock`]): the commands of the writes and new
/// textures since the last flush, then those of its passes, which draws
/// record into at once. A destroyed resource waits in one list, keyed by
/// the serial of the next submit, and goes once the submits up to it have
/// finished.
///
/// Bindings are a descriptor set for each set of the shared pipeline layout
/// that their shader uses (`mln_gfx::shaders::layout`), shared by bindings of the
/// same resources. `globalIndex` is a push constant.
pub struct VulkanGpu {
    /// Before `device`: it drops while the device it frees memory on lives.
    allocator: Allocator,
    device: Device,
    /// The pool of the command buffers, which only this `Gpu` uses.
    command_pool: vk::CommandPool,
    /// The frames that may be in flight.
    max_frames: u32,
    caps: Caps,
    set_layouts: [vk::DescriptorSetLayout; DescriptorSetType::COUNT],
    pipeline_layout: vk::PipelineLayout,
    /// The device's shared pipeline cache (`device::Shared::pipeline_cache`),
    /// seeded once per device from the process or disk cache.
    pipeline_cache: vk::PipelineCache,
    /// The pipeline of each key that `prepare_pipeline`'s job builds, until
    /// `create_pipeline` takes it or its shader goes.
    prepared_pipelines: HashMap<PipelineKey, Prepared<Result<vk::Pipeline, GpuError>>>,
    descriptor_pools: [DescriptorPoolGrowable; DescriptorSetType::COUNT],
    /// The format of `Depth24PlusStencil8` textures.
    depth24_stencil8: vk::Format,
    /// Whether `VK_FORMAT_D16_UNORM` supports `SAMPLED_IMAGE_FILTER_LINEAR_BIT`
    /// in optimal tiling (optional in Vulkan 1.0–1.3).
    depth16_linear_filtering: bool,
    /// The physical device's memory types, for `LAZILY_ALLOCATED` MSAA images.
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// Whether the physical device exposes a `LAZILY_ALLOCATED` memory type.
    has_lazily_allocated_memory: bool,
    /// The widths that lines may be drawn at, where the device draws wide
    /// lines.
    line_widths: Option<(f32, f32)>,
    /// Bound where a descriptor set has a binding its shader doesn't use,
    /// and destroyed in `drop`.
    placeholder_buffer: ManuallyDrop<BufferAllocation>,
    placeholder_image: ManuallyDrop<ImageAllocation>,
    placeholder_sampler: vk::Sampler,

    /// The serial of the next submit.
    next_serial: u64,
    /// What was destroyed, or used once, with the serial of the submit
    /// after which it goes.
    garbage: Vec<(u64, Garbage)>,
    /// The memory that the copies of writes read, by the serial of the
    /// submit that copies.
    staging: StagingPages<BufferAllocation>,
    buffers: SlotMap<BufferId, Buffer>,
    textures: SlotMap<TextureId, Texture>,
    samplers: SlotMap<SamplerId, (vk::Sampler, bool)>,
    shaders: SlotMap<ShaderId, Shader>,
    layout_tags: LayoutTags,
    pipelines: SlotMap<PipelineId, Pipeline>,
    bindings: SlotMap<BindingsId, Bindings>,
    geometries: SlotMap<GeometryId, Geometry>,
    /// What the live pipelines, bindings and geometry were made of.
    dependents: validation::Dependents,
    /// The descriptor sets of the live bindings, by what they bind, which
    /// bindings of equal resources share.
    descriptor_sets: HashMap<SetKey, DescriptorSet>,
    render_passes: HashMap<RenderPassKey, vk::RenderPass>,
    framebuffers: HashMap<FramebufferKey, vk::Framebuffer>,

    /// The windows of uniform and storage buffers across batches in flight.
    windows: WindowRing,
    /// The commands of the writes since the last flush.
    uploads: Option<vk::CommandBuffer>,
    /// A number that changes at each barrier between writes in `uploads`,
    /// so that a write to a buffer written since the last one barriers.
    uploads_epoch: u64,
    /// The commands of the passes since the last flush.
    frame: Option<vk::CommandBuffer>,
    /// The textures that passes since the last flush drew into, which go
    /// to another queue family after them.
    drawn: Vec<TextureId>,
    /// Sampled render targets written by passes since the last attachment-to-
    /// `VERTEX_SHADER` barrier.
    pending_vertex_sync: Vec<TextureId>,
    /// Render targets read in `VERTEX_SHADER` since the last `VERTEX_SHADER`-to-
    /// attachment execution barrier.
    vertex_read_textures: Vec<TextureId>,
    #[cfg(unix)]
    video: crate::video_import::VideoSync,
    pass: Option<OpenPass>,
    /// The serial of the last submit known to have finished.
    finished_serial: u64,
    in_flight: VecDeque<Submission>,
    free_command_buffers: Vec<vk::CommandBuffer>,
    free_fences: Vec<vk::Fence>,
    readbacks: SlotMap<ReadbackId, Readback>,
    /// The semaphores that the batch being built waits for, with the value a
    /// timeline reaches (0 for a binary semaphore) and the stages that wait.
    waits: Vec<(vk::Semaphore, u64, vk::PipelineStageFlags)>,
    /// The semaphores that the next submit signals, with a timeline's
    /// value.
    signals: Vec<(vk::Semaphore, u64)>,
    /// Whether a wait or signal of the next submit is of a timeline.
    timeline: bool,
    /// The timestamps of each pass, where the device writes them.
    #[cfg(feature = "bench")]
    timer: Option<crate::bench::Timer>,
}

impl VulkanGpu {
    /// A backend on `device`. Fails if the device can't make its pipeline
    /// layout or the placeholders it binds.
    pub fn new(device: &Device) -> Result<VulkanGpu, GpuError> {
        VulkanGpu::with_frames(device, 1)
    }

    /// A backend on `device` with `max_frames` frames in flight.
    pub(crate) fn with_frames(device: &Device, max_frames: u32) -> Result<VulkanGpu, GpuError> {
        let shared = &device.shared;
        let mut allocator =
            crate::allocation::allocator(device).map_err(|error| GpuError::invalid(error.to_string()))?;
        let raw = shared.device();
        let placeholder_buffer = BufferAllocation::create(
            raw,
            &mut allocator,
            256,
            vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER,
            MemoryLocation::GpuOnly,
            "Gpu_PlaceholderBuffer",
        )
        .ok_or_else(|| GpuError::invalid("Vulkan couldn't make the placeholder buffer"))?;
        let placeholder_image = ImageAllocation::create(
            raw,
            &mut allocator,
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::SAMPLED),
            MemoryLocation::GpuOnly,
            "Gpu_PlaceholderImage",
        );
        let Some(mut placeholder_image) = placeholder_image else {
            placeholder_buffer.destroy(raw, &mut allocator);
            return Err(GpuError::invalid("Vulkan couldn't make the placeholder image"));
        };
        if !placeholder_image.create_view(raw, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR, 1) {
            placeholder_image.destroy(raw, &mut allocator);
            placeholder_buffer.destroy(raw, &mut allocator);
            return Err(GpuError::invalid("Vulkan couldn't make the placeholder image's view"));
        }

        // SAFETY: plain queries of the GPU.
        let d24s8 = unsafe {
            shared
                .instance()
                .get_physical_device_format_properties(shared.physical_device(), vk::Format::D24_UNORM_S8_UINT)
        };
        let depth24_stencil8 =
            if d24s8.optimal_tiling_features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
                vk::Format::D24_UNORM_S8_UINT
            } else {
                vk::Format::D32_SFLOAT_S8_UINT
            };
        let d16 = unsafe {
            shared.instance().get_physical_device_format_properties(shared.physical_device(), vk::Format::D16_UNORM)
        };
        let depth16_linear_filtering =
            d16.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
        let memory_properties =
            unsafe { shared.instance().get_physical_device_memory_properties(shared.physical_device()) };
        let mem_type_count = (memory_properties.memory_type_count as usize).min(memory_properties.memory_types.len());
        let has_lazily_allocated_memory = memory_properties.memory_types[..mem_type_count]
            .iter()
            .any(|ty| ty.property_flags.contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED));

        let properties = shared.properties();
        let limits = &properties.limits;
        let supported_samples = limits.framebuffer_color_sample_counts
            & limits.framebuffer_depth_sample_counts
            & limits.framebuffer_stencil_sample_counts;
        let mut sample_counts = SampleCounts::ONE;
        for (flag, count) in
            [(vk::SampleCountFlags::TYPE_2, 2), (vk::SampleCountFlags::TYPE_4, 4), (vk::SampleCountFlags::TYPE_8, 8)]
        {
            if supported_samples.contains(flag) {
                sample_counts = sample_counts.with(count);
            }
        }
        let line_widths = (shared.enabled_features().wide_lines == vk::TRUE).then(|| limits.line_width_range.into());
        let caps = Caps {
            buffer_offset_alignment: limits
                .min_uniform_buffer_offset_alignment
                .max(limits.min_storage_buffer_offset_alignment) as u32,
            max_texture_size: limits.max_image_dimension2_d,
            half_float_render_targets: true,
            clip_depth: ClipDepthRange::ZeroToOne,
            framebuffer_origin: FramebufferOrigin::TopLeft,
            stencil_clear: StencilClearMethod::Command,
            cpu_rasterizer: properties.device_type == vk::PhysicalDeviceType::CPU,
            max_line_width: line_widths.map_or(1.0, |(_, max)| max),
            binds_vertex_buffers: limits.max_per_stage_descriptor_storage_buffers as usize
                >= VERTEX_STAGE_STORAGE_BUFFERS,
            shader_tile_clip: false,
            sample_counts,
        };
        let pool = |kind: DescriptorSetType, textures: usize| {
            let shape = buffer_shape(kind, caps.binds_vertex_buffers);
            DescriptorPoolGrowable::new(
                DESCRIPTOR_POOL_SIZE,
                (shape.storage + shape.vertex) as u32,
                shape.uniform as u32,
                textures as u32,
            )
        };
        // At least two, so that the CPU writes the next batch's while the
        // GPU runs the last.
        let window_count = max_frames.max(2) as usize;

        // Made with null handles, which `drop` destroys as it does the
        // others if a step below fails.
        let mut gpu = VulkanGpu {
            allocator,
            device: device.clone(),
            command_pool: vk::CommandPool::null(),
            max_frames,
            caps,
            set_layouts: [vk::DescriptorSetLayout::null(); DescriptorSetType::COUNT],
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline_cache: vk::PipelineCache::null(),
            prepared_pipelines: HashMap::default(),
            descriptor_pools: [
                pool(DescriptorSetType::Global, 0),
                pool(DescriptorSetType::Layer, 0),
                pool(DescriptorSetType::DrawableUniform, 0),
                pool(DescriptorSetType::DrawableImage, IMAGE_TEXTURE_COUNT),
            ],
            depth24_stencil8,
            depth16_linear_filtering,
            memory_properties,
            has_lazily_allocated_memory,
            line_widths,
            placeholder_buffer: ManuallyDrop::new(placeholder_buffer),
            placeholder_image: ManuallyDrop::new(placeholder_image),
            placeholder_sampler: vk::Sampler::null(),
            next_serial: 1,
            garbage: Vec::new(),
            staging: StagingPages::default(),
            buffers: SlotMap::with_key(),
            textures: SlotMap::with_key(),
            samplers: SlotMap::with_key(),
            shaders: SlotMap::with_key(),
            layout_tags: LayoutTags::default(),
            pipelines: SlotMap::with_key(),
            bindings: SlotMap::with_key(),
            geometries: SlotMap::with_key(),
            dependents: validation::Dependents::default(),
            descriptor_sets: HashMap::default(),
            render_passes: HashMap::default(),
            framebuffers: HashMap::default(),
            windows: WindowRing::new(window_count),
            uploads: None,
            uploads_epoch: 0,
            frame: None,
            drawn: Vec::new(),
            pending_vertex_sync: Vec::new(),
            vertex_read_textures: Vec::new(),
            #[cfg(unix)]
            video: crate::video_import::VideoSync::default(),
            pass: None,
            finished_serial: 0,
            in_flight: VecDeque::new(),
            free_command_buffers: Vec::new(),
            free_fences: Vec::new(),
            readbacks: SlotMap::with_key(),
            waits: Vec::new(),
            signals: Vec::new(),
            timeline: false,
            #[cfg(feature = "bench")]
            timer: None,
        };
        #[cfg(feature = "bench")]
        {
            gpu.timer = crate::bench::Timer::new(device);
        }
        let create_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(shared.queue_family_index());
        // SAFETY: the queue family is the device's.
        gpu.command_pool =
            unsafe { raw.create_command_pool(&create_info, None) }.map_err(vk_error("the command pool"))?;
        for kind in DescriptorSetType::ALL {
            gpu.set_layouts[kind as usize] =
                build_descriptor_set_layout(device, kind, gpu.caps.binds_vertex_buffers).map_err(GpuError::invalid)?;
        }
        gpu.pipeline_layout =
            build_pipeline_layout(device, &gpu.set_layouts, UBO_INDEX_PUSH_CONSTANT_SIZE, "Gpu_PipelineLayout")
                .map_err(GpuError::invalid)?;
        gpu.pipeline_cache = shared.pipeline_cache().map_err(vk_error("the pipeline cache"))?;
        // SAFETY: the create info is valid for the device.
        gpu.placeholder_sampler = unsafe { gpu.vk().create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(vk_error("the placeholder sampler"))?;
        let uploads = gpu.uploads()?;
        transition_image(
            gpu.vk(),
            uploads,
            gpu.placeholder_image.image(),
            levels(vk::ImageAspectFlags::COLOR, 0, 1),
            (vk::ImageLayout::UNDEFINED, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            (vk::AccessFlags::empty(), vk::AccessFlags::SHADER_READ),
            (
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
            ),
        );
        Ok(gpu)
    }

    fn vk(&self) -> &ash::Device {
        self.device.shared.device()
    }

    /// The device the backend renders on.
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    #[cfg(test)]
    pub(crate) fn pipeline_cache_handle(&self) -> vk::PipelineCache {
        self.pipeline_cache
    }

    /// The frames that may be in flight.
    pub(crate) fn max_frames(&self) -> u32 {
        self.max_frames
    }

    /// Takes an image made elsewhere, such as a swapchain's or a host's, as
    /// a texture of this backend. Its format is one that a
    /// [`TextureFormat`] names, as this backend makes it. Destroying the
    /// texture forgets the image, which stays the caller's: the caller keeps
    /// it alive until the submits that use it have finished
    /// ([`Gpu::flush`] that waits, or a semaphore of
    /// [`signal_after_next_submit`](Self::signal_after_next_submit)).
    ///
    /// Fails with [`GpuError::unsupported`] for a format that no
    /// [`TextureFormat`] names, and with [`GpuError::invalid`] for a sampled
    /// image of another queue family.
    pub fn import_image(&mut self, imported: &ImportedImage) -> Result<TextureId, GpuError> {
        if imported.usage.sampled && imported.release_to.is_some() {
            return Err(GpuError::invalid("a sampled image of another queue family"));
        }
        let format = self
            .texture_format(imported.format)
            .ok_or_else(|| GpuError::unsupported(format!("importing an image of {:?}", imported.format)))?;
        let image = Image::Imported { image: imported.image, view: imported.view };
        Ok(self.textures.insert(Texture {
            image,
            format,
            vk_format: imported.format,
            size: imported.size,
            usage: imported.usage,
            aspect: aspect(format),
            mipmapped: false,
            mip_levels: 1,
            sample_count: 1,
            layout: imported.layout,
            release_to: imported.release_to,
            released: imported.release_to.is_some(),
            waits: Vec::new(),
        }))
    }

    /// Imports a dmabuf video frame's planes as sampled textures holding
    /// `keep_alive`; the next successful submit acquires them from
    /// `VK_QUEUE_FAMILY_FOREIGN_EXT` after the decoder's sync-file fences.
    #[cfg(unix)]
    fn import_dma_buf(
        &mut self,
        fourcc: u32,
        modifier: u64,
        size: Size,
        planes: &[DmaBufPlane],
        keep_alive: &mln_gfx::gpu::GpuImage,
    ) -> Result<(PlaneLayout, Vec<TextureId>), GpuError> {
        let (layout, imported, semaphores) = crate::video_import::import(self, fourcc, modifier, size, planes)?;
        self.video.add(&imported, semaphores);
        let textures = imported
            .into_iter()
            .map(|plane| {
                let (format, vk_format, plane_size) = (plane.format, plane.vk_format, plane.size);
                self.textures.insert(Texture {
                    image: Image::Video { plane, keep_alive: keep_alive.clone() },
                    format,
                    vk_format,
                    size: plane_size,
                    usage: TextureUsage { sampled: true, ..TextureUsage::default() },
                    aspect: vk::ImageAspectFlags::COLOR,
                    mipmapped: false,
                    mip_levels: 1,
                    sample_count: 1,
                    layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    release_to: None,
                    released: false,
                    waits: Vec::new(),
                })
            })
            .collect();
        Ok((layout, textures))
    }

    #[cfg(unix)]
    fn discard_pending_video(&mut self, image: vk::Image) -> bool {
        let Some(waits) = self.video.discard(image) else { return false };
        for semaphore in waits {
            // SAFETY: the entire import was discarded before submission.
            unsafe { self.vk().destroy_semaphore(semaphore, None) };
        }
        true
    }

    /// Records `VK_QUEUE_FAMILY_FOREIGN_EXT` acquire (`acquire = true`) or
    /// release (`acquire = false`) barriers for `images`.
    #[cfg(unix)]
    fn record_video_barriers(
        &self,
        command_buffer: vk::CommandBuffer,
        images: impl Iterator<Item = vk::Image>,
        acquire: bool,
    ) {
        let queue = self.device.shared.queue_family_index();
        let (layouts, dst_access, queues, stages) = if acquire {
            (
                (vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                vk::AccessFlags::SHADER_READ,
                (vk::QUEUE_FAMILY_FOREIGN_EXT, queue),
                (vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::FRAGMENT_SHADER),
            )
        } else {
            (
                (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL),
                vk::AccessFlags::empty(),
                (queue, vk::QUEUE_FAMILY_FOREIGN_EXT),
                (vk::PipelineStageFlags::FRAGMENT_SHADER, vk::PipelineStageFlags::BOTTOM_OF_PIPE),
            )
        };
        let barriers: Vec<_> = images
            .map(|image| {
                vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(layouts.0)
                    .new_layout(layouts.1)
                    .dst_access_mask(dst_access)
                    .src_queue_family_index(queues.0)
                    .dst_queue_family_index(queues.1)
                    .subresource_range(levels(vk::ImageAspectFlags::COLOR, 0, 1))
            })
            .collect();
        if barriers.is_empty() {
            return;
        }
        // SAFETY: recording outside a render pass; every image is alive in `layouts.0`.
        unsafe {
            self.vk().cmd_pipeline_barrier(
                command_buffer,
                stages.0,
                stages.1,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
    }

    /// Submits foreign-queue release barriers for all acquired video planes
    /// and waits on that submission's fence before teardown destroys images
    /// and drops `keep_alive` owners.
    #[cfg(unix)]
    fn release_acquired_video_planes_for_drop(&mut self) {
        let images: Vec<_> = self
            .video
            .releases
            .iter()
            .copied()
            .chain(self.textures.values().filter_map(|t| match &t.image {
                Image::Video { plane, .. } => Some(plane.image),
                _ => None,
            }))
            .filter(|image| !self.video.acquires().any(|pending| pending == *image))
            .collect();
        for semaphore in self.video.waits() {
            // SAFETY: these semaphores were never submitted.
            unsafe { self.vk().destroy_semaphore(semaphore, None) };
        }
        if self.device.lost().is_some() || images.is_empty() {
            return;
        }
        let Ok(command_buffer) = self.begin_command_buffer() else {
            return;
        };
        self.record_video_barriers(command_buffer, images.into_iter(), false);
        let device = self.device.shared.device();
        // SAFETY: `command_buffer` is recording and its images stay alive until after `wait_for_fences`.
        if self
            .device
            .note_loss("releasing video planes on drop", unsafe { device.end_command_buffer(command_buffer) })
            .is_err()
        {
            return;
        }
        // SAFETY: the fence is made, waited for, and destroyed here.
        let Ok(fence) = (unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }) else {
            return;
        };
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&command_buffer));
        // `with_queue` calls `note_loss` on the Vulkan submit result without
        // marking a healthy shared device lost on a host queue-lock refusal.
        if self.device.with_queue(|queue| unsafe { device.queue_submit(queue, &[submit], fence) }).is_ok() {
            // SAFETY: `fence` was attached to the successful submit above.
            let _ = self.device.note_loss("waiting for video plane release on drop", unsafe {
                device.wait_for_fences(&[fence], true, u64::MAX)
            });
        }
        // SAFETY: `fence` is either signaled or was never submitted.
        unsafe { device.destroy_fence(fence, None) };
    }

    /// `texture`, as an import of its image would describe it.
    #[cfg(test)]
    pub(crate) fn as_imported(&self, texture: TextureId) -> Option<ImportedImage> {
        let texture = self.textures.get(texture)?;
        Some(ImportedImage {
            image: texture.image.image(),
            view: texture.image.image_view(),
            format: texture.vk_format,
            size: texture.size,
            usage: texture.usage,
            layout: texture.layout,
            release_to: texture.release_to,
        })
    }

    /// The `VkBuffer` of `buffer`, for commands of the caller's, such as an
    /// overlay's.
    #[must_use]
    pub fn raw_buffer(&self, buffer: BufferId) -> Option<vk::Buffer> {
        self.buffers.get(buffer).map(|entry| entry.allocation.buffer())
    }

    /// The view of `texture`, and the layout it is in between commands, for
    /// commands of the caller's, such as an overlay's.
    #[must_use]
    pub fn raw_texture(&self, texture: TextureId) -> Option<(vk::ImageView, vk::ImageLayout)> {
        self.textures.get(texture).map(|entry| (entry.image.image_view(), entry.layout))
    }

    /// The `VkSampler` of `sampler`, for commands of the caller's, such as
    /// an overlay's.
    #[must_use]
    pub fn raw_sampler(&self, sampler: SamplerId) -> Option<vk::Sampler> {
        self.samplers.get(sampler).map(|&(sampler, _)| sampler)
    }

    /// Runs `destroy` with the device once the submits so far, and the
    /// next one, have finished, or when the `Gpu` is dropped: for objects of
    /// the caller's that their commands use.
    pub fn destroy_later(&mut self, destroy: impl FnOnce(&ash::Device) + 'static) {
        self.discard(Garbage::Task(Box::new(destroy)));
    }

    /// Destroys `garbage` once the submits so far, and the next one, have
    /// finished.
    fn discard(&mut self, garbage: Garbage) {
        self.garbage.push((self.next_serial, garbage));
    }

    /// Has the next flush whose passes draw into `texture`, or the next
    /// readback of it, wait for `semaphore` before the commands of `stages`
    /// run: a timeline until it reaches `value`, or a binary semaphore,
    /// whose `value` is `None`, until it is signaled. The flushes before it
    /// don't wait.
    pub fn wait_before_using(
        &mut self,
        texture: TextureId,
        semaphore: vk::Semaphore,
        value: Option<u64>,
        stages: vk::PipelineStageFlags,
    ) -> Result<(), GpuError> {
        let texture = self.textures.get_mut(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        texture.waits.push((semaphore, value, stages));
        Ok(())
    }

    /// Has the batch being built wait for what `textures` wait for. When
    /// `after_acquire` is true, an explicit queue-family ownership acquire
    /// barrier was recorded for the pass, so waits are widened to
    /// `ALL_COMMANDS` (without `VK_KHR_maintenance8`, the acquire barrier's
    /// source stage mask is ignored).
    fn take_waits(&mut self, textures: impl IntoIterator<Item = TextureId>, after_acquire: bool) {
        for id in textures {
            let Some(texture) = self.textures.get_mut(id) else { continue };
            for (semaphore, value, stages) in std::mem::take(&mut texture.waits) {
                self.timeline |= value.is_some();
                let stages = if after_acquire { vk::PipelineStageFlags::ALL_COMMANDS } else { stages };
                self.waits.push((semaphore, value.unwrap_or(0), stages));
            }
        }
    }

    /// Has the next flush signal `semaphore` once its commands and those
    /// submitted before it finish: a timeline with `value`, or a binary
    /// semaphore, whose `value` is `None`. A flush without passes signals
    /// it too.
    pub fn signal_after_next_submit(&mut self, semaphore: vk::Semaphore, value: Option<u64>) {
        self.timeline |= value.is_some();
        self.signals.push((semaphore, value.unwrap_or(0)));
    }

    /// Acquires each texture of `uses` whose contents are read, the `bool`,
    /// back from the queue family that a submit released it to. Returns
    /// whether any explicit queue-family acquire barrier was recorded. A use
    /// that reads nothing of it needs it in no queue family's hands.
    fn acquire(
        &mut self,
        command_buffer: vk::CommandBuffer,
        uses: impl IntoIterator<Item = (TextureId, bool)>,
    ) -> bool {
        let queue = self.device.shared.queue_family_index();
        let mut barriers = Vec::new();
        for (id, load) in uses {
            let Some(texture) = self.textures.get_mut(id) else { continue };
            let (Some(from), true) = (texture.release_to.filter(|_| texture.released), load) else {
                texture.released = false;
                continue;
            };
            texture.released = false;
            let access = if texture.format.is_depth() {
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
            } else {
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
            };
            barriers.push(ownership_barrier(texture, (from, queue), (vk::AccessFlags::empty(), access)));
        }
        if barriers.is_empty() {
            return false;
        }
        // SAFETY: the command buffer is recording outside a render pass, and
        // the images are in their resting layouts.
        unsafe {
            self.vk().cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
        true
    }

    /// Releases the textures that the passes since the last flush drew into
    /// and that go to another queue family, after those passes.
    fn release(&mut self, command_buffer: vk::CommandBuffer) {
        let queue = self.device.shared.queue_family_index();
        let mut barriers = Vec::new();
        for id in std::mem::take(&mut self.drawn) {
            let Some(texture) = self.textures.get_mut(id) else { continue };
            let Some(to) = texture.release_to.filter(|_| !texture.released) else { continue };
            texture.released = true;
            let access = if texture.format.is_depth() {
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
            } else {
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
            };
            barriers.push(ownership_barrier(texture, (queue, to), (access, vk::AccessFlags::empty())));
        }
        if barriers.is_empty() {
            return;
        }
        // SAFETY: the command buffer is recording outside a render pass, and
        // the images are in their resting layouts.
        unsafe {
            self.vk().cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
    }

    pub(crate) fn vk_format(&self, format: TextureFormat) -> vk::Format {
        match format {
            TextureFormat::R8Unorm => vk::Format::R8_UNORM,
            TextureFormat::Rg8Unorm => vk::Format::R8G8_UNORM,
            TextureFormat::R16Float => vk::Format::R16_SFLOAT,
            TextureFormat::R32Float => vk::Format::R32_SFLOAT,
            TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
            TextureFormat::Rgba8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
            TextureFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
            TextureFormat::Bgra8UnormSrgb => vk::Format::B8G8R8A8_SRGB,
            TextureFormat::Rgb10a2Unorm => vk::Format::A2B10G10R10_UNORM_PACK32,
            TextureFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
            TextureFormat::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
            TextureFormat::Depth16Unorm => vk::Format::D16_UNORM,
            TextureFormat::Depth32Float => vk::Format::D32_SFLOAT,
            TextureFormat::Depth24PlusStencil8 => self.depth24_stencil8,
            TextureFormat::Depth32FloatStencil8 => vk::Format::D32_SFLOAT_S8_UINT,
        }
    }

    /// A command buffer, recording.
    fn begin_command_buffer(&mut self) -> Result<vk::CommandBuffer, GpuError> {
        let command_buffer = if let Some(command_buffer) = self.free_command_buffers.pop() {
            command_buffer
        } else {
            let allocate_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: the pool is the backend's, which only this thread uses.
            unsafe { self.vk().allocate_command_buffers(&allocate_info) }
                .map_err(vk_error("allocating a command buffer"))?[0]
        };
        let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer isn't pending: it is new, or its
        // submission's fence has signaled. Beginning it resets it, as its
        // pool allows.
        if let Err(error) = unsafe { self.vk().begin_command_buffer(command_buffer, &begin_info) } {
            self.free_command_buffers.push(command_buffer);
            return Err(vk_error("beginning a command buffer")(error));
        }
        Ok(command_buffer)
    }

    /// The command buffer of the writes since the last flush, which waits
    /// for the submits before it.
    fn uploads(&mut self) -> Result<vk::CommandBuffer, GpuError> {
        if let Some(uploads) = self.uploads {
            return Ok(uploads);
        }
        let uploads = self.begin_command_buffer()?;
        memory_barrier(
            self.device.shared.device(),
            uploads,
            (vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER),
            (vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE),
        );
        self.uploads = Some(uploads);
        self.uploads_epoch += 1;
        Ok(uploads)
    }

    /// The command buffer of the passes since the last flush.
    fn frame(&mut self) -> Result<vk::CommandBuffer, GpuError> {
        if let Some(frame) = self.frame {
            return Ok(frame);
        }
        let frame = self.begin_command_buffer()?;
        self.frame = Some(frame);
        Ok(frame)
    }

    /// Copies `data` into staging memory that the next submit's copies
    /// read, at an offset that every texel size divides: the buffer and the
    /// offset.
    fn stage(&mut self, data: &[u8]) -> Result<(vk::Buffer, u64), GpuError> {
        let (device, allocator) = (self.device.shared.device(), &mut self.allocator);
        let (staging, from) =
            self.staging.take(self.next_serial, self.finished_serial, data.len() as u64, 16, |size| {
                BufferAllocation::create(
                    device,
                    allocator,
                    size as usize,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    MemoryLocation::CpuToGpu,
                    "Gpu_Staging",
                )
                .ok_or_else(|| GpuError::invalid("Vulkan couldn't make a staging buffer"))
            })?;
        copy_mapped(staging, from as usize, data);
        Ok((staging.buffer(), from))
    }

    /// The window of uniform and storage buffers that the batch being built
    /// reads. Its first call in a batch waits for the batch that read the
    /// window before, then brings the window up to date.
    fn open_window(&mut self) -> Result<usize, GpuError> {
        let serial = self.next_serial;
        if let Some(window) = self.windows.opened(serial) {
            return Ok(window);
        }
        if let Some(wait) = self.windows.wait_serial(serial) {
            self.wait_for(wait)?;
        }
        let buffers = &mut self.buffers;
        Ok(self.windows.activate(serial, |id, sync| {
            if let Some(Buffer { allocation, windows: Some(windows), .. }) = buffers.get_mut(id) {
                sync.sync(windows, |offset, bytes| copy_mapped(allocation, offset, bytes));
            }
        }))
    }

    /// Takes back what the finished submits used, and destroys what waited
    /// for them.
    fn collect_garbage(&mut self) {
        let device = self.device.shared.device();
        let signaled = |fence| {
            // SAFETY: the fences are this backend's.
            self.device.note_loss("checking a fence", unsafe { device.get_fence_status(fence) }).unwrap_or(false)
        };
        while let Some(submission) = self.in_flight.pop_front_if(|submission| signaled(submission.fence)) {
            self.finished_serial = submission.serial;
            self.free_command_buffers.extend(submission.command_buffers);
            self.free_fences.push(submission.fence);
        }
        let finished = self.finished_serial;
        #[cfg(feature = "bench")]
        if let Some(timer) = &mut self.timer {
            timer.finished(device, finished);
        }
        self.staging.trim(finished, |staging| staging.destroy(device, &mut self.allocator));
        let done: Vec<_> = self.garbage.extract_if(.., |(serial, _)| *serial <= finished).collect();
        for (_, garbage) in done {
            self.destroy_now(garbage);
        }
    }

    fn destroy_now(&mut self, garbage: Garbage) {
        let device = self.device.shared.device();
        // SAFETY: the submits that used it have finished, and nothing
        // recorded since names it.
        unsafe {
            match garbage {
                Garbage::Buffer(buffer) => buffer.destroy(device, &mut self.allocator),
                Garbage::Image(image) => image.destroy(device, &mut self.allocator),
                Garbage::Sampler(sampler) => device.destroy_sampler(sampler, None),
                Garbage::Pipeline(pipeline) => device.destroy_pipeline(pipeline, None),
                Garbage::Framebuffer(framebuffer) => device.destroy_framebuffer(framebuffer, None),
                Garbage::DescriptorSet(kind, pool, set) => {
                    self.descriptor_pools[kind as usize].give_back(pool, set);
                }
                Garbage::Task(destroy) => destroy(device),
            }
        }
    }

    /// Takes a share of the descriptor set of `key`, which live bindings
    /// share, made on first use. [`release_sets`](Self::release_sets) gives
    /// it back.
    fn descriptor_set(&mut self, key: &SetKey) -> Result<(), GpuError> {
        if let Some(set) = self.descriptor_sets.get_mut(key) {
            set.users += 1;
            return Ok(());
        }
        let kind = key.set;
        let resource = |binding: u32| key.resources.iter().find(|(b, _)| *b == binding).map(|&(_, resource)| resource);

        let mut buffer_infos = Vec::new();
        // The bytes between the windows of each buffer, 0 for one without.
        let mut strides = Vec::new();
        let mut image_infos = Vec::new();
        // The descriptors in binding order: (binding, type, index into the
        // infos).
        let mut descriptors = Vec::new();
        if kind == DescriptorSetType::DrawableImage {
            for index in TextureSlot::all() {
                for (binding, descriptor_type) in [
                    (image_texture_binding(index), vk::DescriptorType::SAMPLED_IMAGE),
                    (image_sampler_binding(index), vk::DescriptorType::SAMPLER),
                ] {
                    let info = match resource(binding) {
                        Some(Resource::Texture(id)) => {
                            let texture = self.textures.get(id).ok_or_else(|| GpuError::unknown_id("texture"))?;
                            vk::DescriptorImageInfo::default()
                                .image_view(texture.image.image_view())
                                .image_layout(texture.layout)
                        }
                        Some(Resource::Sampler(id)) => {
                            let (sampler, _) = *self.samplers.get(id).ok_or_else(|| GpuError::unknown_id("sampler"))?;
                            vk::DescriptorImageInfo::default().sampler(sampler)
                        }
                        _ if descriptor_type == vk::DescriptorType::SAMPLER => {
                            vk::DescriptorImageInfo::default().sampler(self.placeholder_sampler)
                        }
                        _ => vk::DescriptorImageInfo::default()
                            .image_view(self.placeholder_image.image_view())
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                    };
                    descriptors.push((binding, descriptor_type, image_infos.len()));
                    image_infos.push(info);
                }
            }
        } else {
            let shape = buffer_shape(kind, self.caps.binds_vertex_buffers);
            for binding in 0..shape.len() as u32 {
                let storage = shape.is_storage(binding as usize);
                let info = if let Some(Resource::Buffer(BufferRange { buffer: id, offset, size })) = resource(binding) {
                    let buffer = self.buffers.get(id).ok_or_else(|| GpuError::unknown_id("buffer"))?;
                    let expected = match binding as usize {
                        binding if binding < shape.storage => BufferUsage::Storage,
                        binding if binding < shape.storage + shape.uniform => BufferUsage::Uniform,
                        _ => BufferUsage::Vertex,
                    };
                    if buffer.usage != expected {
                        return Err(GpuError::invalid(format!(
                            "a {:?} buffer bound where the shader reads a {expected:?} buffer",
                            buffer.usage
                        )));
                    }
                    strides.push(buffer.windows.as_ref().map_or(0, BufferWindows::stride));
                    vk::DescriptorBufferInfo::default().buffer(buffer.allocation.buffer()).offset(offset).range(size)
                } else {
                    strides.push(0);
                    vk::DescriptorBufferInfo::default()
                        .buffer(self.placeholder_buffer.buffer())
                        .offset(0)
                        .range(vk::WHOLE_SIZE)
                };
                let descriptor_type =
                    if storage { vk::DescriptorType::STORAGE_BUFFER } else { vk::DescriptorType::UNIFORM_BUFFER };
                descriptors.push((binding, descriptor_type, buffer_infos.len()));
                buffer_infos.push(info);
            }
        }

        let device = self.device.shared.device();
        let windows = if strides.iter().any(|&stride| stride > 0) { self.windows.count() } else { 1 };
        let mut sets = Vec::with_capacity(windows);
        for window in 0..windows {
            let Some((set, pool)) =
                self.descriptor_pools[kind as usize].allocate(device, self.set_layouts[kind as usize])
            else {
                for &(set, pool) in &sets {
                    self.descriptor_pools[kind as usize].give_back(pool, set);
                }
                return Err(GpuError::invalid("Vulkan couldn't allocate a descriptor set"));
            };
            let window_infos: Vec<vk::DescriptorBufferInfo> = buffer_infos
                .iter()
                .zip(&strides)
                .map(|(&info, &stride)| info.offset(info.offset + window as u64 * stride))
                .collect();
            let writes: Vec<vk::WriteDescriptorSet<'_>> = descriptors
                .iter()
                .map(|&(binding, descriptor_type, index)| {
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding)
                        .descriptor_type(descriptor_type);
                    if kind == DescriptorSetType::DrawableImage {
                        write.image_info(std::slice::from_ref(&image_infos[index]))
                    } else {
                        write.buffer_info(std::slice::from_ref(&window_infos[index]))
                    }
                })
                .collect();
            // SAFETY: the set is new, and the writes name live resources of
            // the descriptor types of its layout.
            unsafe { device.update_descriptor_sets(&writes, &[]) };
            sets.push((set, pool));
        }
        self.descriptor_sets.insert(key.clone(), DescriptorSet { sets, users: 1 });
        Ok(())
    }

    /// Gives back the shares of the descriptor sets of `keys`: a set that
    /// no live bindings share goes back to its pool once the submits that
    /// may use it have finished.
    fn release_sets(&mut self, keys: impl IntoIterator<Item = SetKey>) {
        for key in keys {
            let kind = key.set;
            let Entry::Occupied(mut set) = self.descriptor_sets.entry(key) else { continue };
            set.get_mut().users -= 1;
            if set.get().users > 0 {
                continue;
            }
            for (handle, pool) in set.remove().sets {
                self.discard(Garbage::DescriptorSet(kind, pool, handle));
            }
        }
    }

    /// The format a texture of `format` has, `None` for a format no
    /// texture has.
    pub(crate) fn texture_format(&self, format: vk::Format) -> Option<TextureFormat> {
        TextureFormat::ALL.into_iter().find(|&candidate| self.vk_format(candidate) == format)
    }

    /// A command buffer, recording, for a target to record native commands
    /// into, such as an overlay's: [`submit_recording`](Self::submit_recording)
    /// submits it after the work recorded before then, and
    /// [`abandon_recording`](Self::abandon_recording) drops it.
    pub(crate) fn begin_recording(&mut self) -> Result<vk::CommandBuffer, GpuError> {
        self.begin_command_buffer()
    }

    /// Flushes the work recorded so far, then `command_buffer`, of
    /// [`begin_recording`](Self::begin_recording). Fails while a pass is
    /// open.
    pub(crate) fn submit_recording(&mut self, command_buffer: vk::CommandBuffer) -> Result<(), GpuError> {
        if self.pass.is_some() {
            self.abandon_recording(command_buffer);
            return Err(open_pass("a flush"));
        }
        self.collect_garbage();
        self.submit_batch(Some(command_buffer))
    }

    /// Discards an unsubmitted command buffer, whether or not recording ended.
    pub(crate) fn abandon_recording(&mut self, command_buffer: vk::CommandBuffer) {
        // SAFETY: the buffer belongs to this pool and was never submitted.
        unsafe {
            if self.vk().reset_command_buffer(command_buffer, vk::CommandBufferResetFlags::empty()).is_ok() {
                self.free_command_buffers.push(command_buffer);
            } else {
                self.vk().free_command_buffers(self.command_pool, &[command_buffer]);
            }
        }
    }

    /// The render pass that draws over `texture`, a color render target,
    /// keeping what it holds, and its framebuffer and extent: for native
    /// commands, such as an overlay's, recorded into a command buffer of
    /// [`begin_recording`](Self::begin_recording). The pass leaves the
    /// texture in the layout it found it in.
    pub(crate) fn load_pass(
        &mut self,
        texture: TextureId,
    ) -> Result<(vk::RenderPass, vk::Framebuffer, vk::Extent2D), GpuError> {
        let entry = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        let size = entry.size;
        let sample_count = entry.sample_count;
        let color = AttachmentKey {
            format: entry.vk_format,
            layout: entry.layout,
            load: true,
            stencil_load: false,
            store: true,
            stencil_store: false,
        };
        let render_pass =
            self.render_pass(RenderPassKey { sample_count, color: Some(color), resolve: None, depth_stencil: None })?;
        let framebuffer = self.framebuffer(render_pass, Some(texture), None, None, size)?;
        Ok((render_pass, framebuffer, vk::Extent2D { width: size.width, height: size.height }))
    }

    /// Drops what `texture` still waits for, which no flush takes now.
    /// Returns whether it waited for something, which no pass took.
    pub(crate) fn forget_waits(&mut self, texture: TextureId) -> bool {
        self.textures.get_mut(texture).is_some_and(|texture| {
            let waited = !texture.waits.is_empty();
            texture.waits.clear();
            waited
        })
    }

    /// Has the next flush wait for what `texture` still waits for
    /// ([`wait_before_using`](Self::wait_before_using)), as when nothing of
    /// a frame used it.
    pub(crate) fn take_waits_into_next_submit(&mut self, texture: TextureId) {
        self.take_waits([texture], false);
    }

    /// Has the commands submitted from now on wait for every command
    /// submitted to the queue before then, such as a host's reads of an
    /// image that they draw into.
    pub(crate) fn wait_for_queue(&mut self) -> Result<(), GpuError> {
        let uploads = self.uploads()?;
        // SAFETY: the command buffer is recording outside a render pass. An
        // execution dependency is enough: the earlier work only reads what
        // the later work writes.
        unsafe {
            self.vk().cmd_pipeline_barrier(
                uploads,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[],
            );
        }
        Ok(())
    }

    /// The serial of the last submit, 0 before the first.
    pub(crate) fn last_serial(&self) -> u64 {
        self.next_serial - 1
    }

    /// Submits a batch of the writes since the last flush, the passes
    /// since then, which release what they drew into to its queue family,
    /// then `recorded`, with the waits and signals of the next submit.
    fn submit_batch(&mut self, recorded: Option<vk::CommandBuffer>) -> Result<(), GpuError> {
        #[cfg(unix)]
        {
            if self.video.acquires().next().is_some() {
                let _ = self.uploads()?;
            }
            if !self.video.releases.is_empty() {
                let _ = self.frame()?;
            }
        }
        let mut command_buffers = Vec::with_capacity(3);
        if let Some(uploads) = self.uploads.take() {
            #[cfg(unix)]
            self.record_video_barriers(uploads, self.video.acquires(), true);
            memory_barrier(
                self.device.shared.device(),
                uploads,
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::VERTEX_INPUT
                        | vk::PipelineStageFlags::VERTEX_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                ),
                (
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::INDEX_READ | vk::AccessFlags::VERTEX_ATTRIBUTE_READ | vk::AccessFlags::SHADER_READ,
                ),
            );
            command_buffers.push(uploads);
        }
        if let Some(frame) = self.frame.take() {
            self.release(frame);
            #[cfg(unix)]
            self.record_video_barriers(frame, self.video.releases.iter().copied(), false);
            command_buffers.push(frame);
            #[cfg(feature = "bench")]
            if let Some(timer) = &mut self.timer {
                timer.submitted(self.next_serial);
            }
        }
        command_buffers.extend(recorded);
        let submitted = self.submit_commands(&command_buffers);
        // The batch consumes its surface semaphores even on failure. The
        // surface can destroy them before the next submit.
        self.waits.clear();
        self.signals.clear();
        self.timeline = false;
        let fence = match submitted {
            Ok(fence) => fence,
            Err(error) => {
                #[cfg(unix)]
                {
                    // Only planes both acquired and released in the abandoned
                    // frame can be forgotten. Retry the rest on the next submit.
                    let mut releases = std::mem::take(&mut self.video.releases);
                    releases.retain(|&image| !self.discard_pending_video(image));
                    self.video.releases = releases;
                }
                // A fence failure can leave buffers recording. A lost device
                // can still have the submission pending, so leave those
                // buffers with their pool until teardown.
                if self.device.lost().is_none() {
                    for buffer in command_buffers {
                        self.abandon_recording(buffer);
                    }
                }
                return Err(error);
            }
        };
        #[cfg(unix)]
        {
            let video = std::mem::take(&mut self.video);
            if video.waits().next().is_some() {
                self.destroy_later(move |device| {
                    for semaphore in video.waits() {
                        // SAFETY: the submit that waited for it has finished.
                        unsafe { device.destroy_semaphore(semaphore, None) };
                    }
                });
            }
        }
        let serial = self.next_serial;
        self.in_flight.push_back(Submission { serial, fence, command_buffers });
        self.next_serial = serial + 1;
        // Saved off this thread once no new pipeline has come for a while,
        // even if nothing is drawn after.
        self.device.shared.schedule_pipeline_cache_save();
        Ok(())
    }

    /// Ends and submits the batch, returning the fence that tracks it.
    fn submit_commands(&mut self, command_buffers: &[vk::CommandBuffer]) -> Result<vk::Fence, GpuError> {
        let fence = match self.free_fences.pop() {
            // SAFETY: the fence's submission has finished.
            Some(fence) => {
                self.device.note_loss("resetting a fence", unsafe { self.vk().reset_fences(&[fence]) }).map(|()| fence)
            }
            // SAFETY: the create info is valid for the device.
            None => self
                .device
                .note_loss("making a fence", unsafe { self.vk().create_fence(&vk::FenceCreateInfo::default(), None) }),
        }
        .map_err(vk_error("making a fence"))?;
        let device = self.device.shared.device();
        // SAFETY: the command buffers are recording, and their commands
        // name live resources.
        let ended = command_buffers.iter().try_for_each(|&command_buffer| {
            self.device.note_loss("ending a command buffer", unsafe { device.end_command_buffer(command_buffer) })
        });
        #[cfg(unix)]
        let video_waits = self.video.waits().map(|s| (s, 0, vk::PipelineStageFlags::ALL_COMMANDS));
        #[cfg(not(unix))]
        let video_waits = std::iter::empty();
        let mut wait_semaphores = Vec::new();
        let mut wait_values = Vec::new();
        let mut wait_stages = Vec::new();
        for (semaphore, value, stages) in self.waits.iter().copied().chain(video_waits) {
            wait_semaphores.push(semaphore);
            wait_values.push(value);
            wait_stages.push(stages);
        }
        let signal_semaphores: Vec<vk::Semaphore> = self.signals.iter().map(|&(semaphore, _)| semaphore).collect();
        let signal_values: Vec<u64> = self.signals.iter().map(|&(_, value)| value).collect();
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        let mut submit_info = vk::SubmitInfo::default()
            .command_buffers(command_buffers)
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .signal_semaphores(&signal_semaphores);
        // A timeline semaphore needs its value, even zero.
        if self.timeline {
            submit_info = submit_info.push_next(&mut timeline_info);
        }
        // SAFETY: the submission names live objects of the device, and the
        // queue is held for the call.
        let submitted = ended.and_then(|()| {
            self.device.with_queue(|queue| unsafe { device.queue_submit(queue, &[submit_info], fence) })
        });
        if let Err(error) = submitted {
            self.free_fences.push(fence);
            return Err(vk_error("submitting")(error));
        }
        Ok(fence)
    }

    /// Blocks until the submit of `serial` has finished.
    pub(crate) fn wait_for(&mut self, serial: u64) -> Result<(), GpuError> {
        if serial <= self.finished_serial {
            return Ok(());
        }
        let fence = self
            .in_flight
            .iter()
            .find(|submission| submission.serial == serial)
            .ok_or_else(|| GpuError::invalid(format!("submit {serial} was never made")))?
            .fence;
        // SAFETY: the fence is this backend's, and its submission was made.
        let waited = unsafe { self.vk().wait_for_fences(&[fence], true, u64::MAX) };
        self.device.note_loss("waiting for a submit", waited).map_err(vk_error("waiting for a submit"))?;
        self.collect_garbage();
        Ok(())
    }

    /// Has the batch being built wait for what the attachments of `pass`
    /// wait for, and acquires those it loads back from the queue family
    /// that a flush released them to.
    fn acquire_attachments(&mut self, command_buffer: vk::CommandBuffer, pass: &PassDesc<'_>) {
        let resolve = pass.color.and_then(|color| color.resolve_target);
        let attachments =
            [pass.color.map(|color| color.texture), resolve, pass.depth_stencil.map(|depth| depth.texture)];
        let loads = [
            pass.color.map(|attachment| (attachment.texture, attachment.load == LoadOp::Load)),
            resolve.map(|id| (id, false)),
            pass.depth_stencil.map(|attachment| {
                (attachment.texture, attachment.depth == LoadOp::Load || attachment.stencil == LoadOp::Load)
            }),
        ];
        let acquired = self.acquire(command_buffer, loads.into_iter().flatten());
        self.take_waits(attachments.into_iter().flatten(), acquired);
        for id in attachments.into_iter().flatten() {
            if self.textures.get(id).is_some_and(|texture| texture.release_to.is_some()) && !self.drawn.contains(&id) {
                self.drawn.push(id);
            }
        }
    }

    /// Synchronizes vertex-stage reads of render-target textures before `pass`:
    /// - RAW: if a previously written sampled render target is not targeted by
    ///   `pass`, make attachment writes visible to `VERTEX_SHADER` (since
    ///   vertex-stage bindings may be created lazily after `begin_pass`).
    /// - WAR: if an attachment of `pass` was read in `VERTEX_SHADER` since the
    ///   last barrier, wait for `VERTEX_SHADER` before overwriting it.
    fn sync_vertex_render_targets(&mut self, command_buffer: vk::CommandBuffer, pass: &PassDesc<'_>) {
        let color = pass.color.map(|attachment| attachment.texture);
        let resolve = pass.color.and_then(|attachment| attachment.resolve_target);
        let depth = pass.depth_stencil.map(|attachment| attachment.texture);
        let needs_raw =
            self.pending_vertex_sync.iter().any(|&id| Some(id) != color && Some(id) != resolve && Some(id) != depth);
        let attachment_stages = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
        if needs_raw {
            memory_barrier(
                self.device.shared.device(),
                command_buffer,
                (attachment_stages, vk::PipelineStageFlags::VERTEX_SHADER),
                (
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                ),
            );
            self.pending_vertex_sync.clear();
        }
        let needs_war = [color, resolve, depth].into_iter().flatten().any(|id| self.vertex_read_textures.contains(&id));
        if needs_war {
            // SAFETY: recording outside a render pass. Execution-only WAR
            // barrier: `VERTEX_SHADER` only reads the attachment.
            unsafe {
                self.vk().cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::VERTEX_SHADER,
                    attachment_stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[],
                );
            }
            self.vertex_read_textures.clear();
        }
    }

    /// Records any sampled attachments that `pass` writes so a later pass
    /// reading them in `VERTEX_SHADER` synchronizes with their writes.
    fn note_pass_sampled_writes(&mut self, pass: &PassDesc<'_>) {
        let written = [
            pass.color.filter(|attachment| attachment.store == StoreOp::Store).map(|attachment| attachment.texture),
            pass.color.and_then(|attachment| attachment.resolve_target),
            pass.depth_stencil
                .filter(|attachment| attachment.depth_store == StoreOp::Store)
                .map(|attachment| attachment.texture),
        ];
        for id in written.into_iter().flatten() {
            if self.textures.get(id).is_some_and(|texture| texture.usage.sampled)
                && !self.pending_vertex_sync.contains(&id)
            {
                self.pending_vertex_sync.push(id);
            }
        }
    }

    /// Takes a share of each descriptor set of `desc`'s shader that binds what
    /// `desc` binds, and returns their keys.
    fn descriptor_sets(
        &mut self,
        desc: &BindingsDesc<'_>,
    ) -> Result<[Option<SetKey>; DescriptorSetType::COUNT], GpuError> {
        let mut sets: [Option<SetKey>; DescriptorSetType::COUNT] = Default::default();
        if let Err(error) = self.take_sets(desc, &mut sets) {
            self.release_sets(sets.into_iter().flatten());
            return Err(error);
        }
        Ok(sets)
    }

    /// Takes the shares of [`descriptor_sets`](Self::descriptor_sets) into
    /// `sets`, up to the first that fails.
    fn take_sets(
        &mut self,
        desc: &BindingsDesc<'_>,
        sets: &mut [Option<SetKey>; DescriptorSetType::COUNT],
    ) -> Result<(), GpuError> {
        for kind in DescriptorSetType::ALL {
            let shader = self.shaders.require(desc.shader)?;
            let bindings = &shader.bindings[kind as usize];
            if bindings.is_empty() {
                continue;
            }
            let mut resources = Vec::with_capacity(bindings.len());
            for &(binding, read) in bindings {
                let resource = match read {
                    layout::Resource::Buffer(id) => desc.buffer(id).map(Resource::Buffer),
                    layout::Resource::Texture(slot) => {
                        desc.texture(slot).map(|(texture, _)| Resource::Texture(texture))
                    }
                    layout::Resource::Sampler(slot) => {
                        desc.texture(slot).map(|(_, sampler)| Resource::Sampler(sampler))
                    }
                };
                let resource = resource.ok_or_else(|| {
                    GpuError::invalid(format!("{} reads {read:?}, which no entry binds", shader.program.name))
                })?;
                resources.push((binding, resource));
            }
            let key = SetKey { set: kind, resources };
            self.descriptor_set(&key)?;
            sets[kind as usize] = Some(key);
        }
        Ok(())
    }

    /// What the checks read of the buffers and textures.
    fn lookup(&self) -> (impl Fn(BufferId) -> Option<BufferInfo> + '_, impl Fn(TextureId) -> Option<Info> + '_) {
        let buffer =
            |id| self.buffers.get(id).map(|buffer: &Buffer| BufferInfo { usage: buffer.usage, size: buffer.size });
        let texture = |id| self.textures.get(id).map(texture_info);
        (buffer, texture)
    }
}

/// What the checks read of `texture`.
impl Gpu for VulkanGpu {
    fn caps(&self) -> &Caps {
        &self.caps
    }

    /// Imports dmabufs, with `VK_EXT_external_memory_dma_buf` and
    /// `VK_EXT_image_drm_format_modifier`, an image for each plane.
    fn import_sampled_planes(&mut self, source: &mln_gfx::gpu::GpuImage) -> Result<ImportedPlanes, GpuError> {
        #[cfg(unix)]
        if let Some(frame) = source.downcast_ref::<GpuFrame>() {
            return match frame {
                GpuFrame::DmaBuf { fourcc, modifier, size, planes, color } => {
                    let (layout, planes) = self.import_dma_buf(*fourcc, *modifier, *size, planes, source)?;
                    Ok(ImportedPlanes { layout, planes, color: *color, external: false })
                }
                frame => Err(GpuError::unsupported(format!("importing {} video frames", frame.kind()))),
            };
        }
        #[cfg(not(unix))]
        let _ = source;
        Err(GpuError::unsupported("importing external planes on Vulkan"))
    }

    fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<BufferId, GpuError> {
        let usage = match desc.usage {
            // A shader may read a vertex buffer as a storage buffer.
            BufferUsage::Vertex if self.caps.binds_vertex_buffers => {
                vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER
            }
            BufferUsage::Vertex => vk::BufferUsageFlags::VERTEX_BUFFER,
            BufferUsage::Index => vk::BufferUsageFlags::INDEX_BUFFER,
            BufferUsage::Uniform => vk::BufferUsageFlags::UNIFORM_BUFFER,
            BufferUsage::Storage => vk::BufferUsageFlags::STORAGE_BUFFER,
        };
        let size = desc.size.max(4).next_multiple_of(4);
        let windowed = matches!(desc.usage, BufferUsage::Uniform | BufferUsage::Storage);
        let windows = windowed.then(|| self.windows.new_buffer(size, u64::from(self.caps.buffer_offset_alignment)));
        let total = windows.as_ref().map_or(size, |w| w.stride() * self.windows.count() as u64) as usize;
        let allocation = if windowed {
            BufferAllocation::create(
                self.device.shared.device(),
                &mut self.allocator,
                total,
                usage,
                MemoryLocation::CpuToGpu,
                desc.label,
            )
        } else {
            BufferAllocation::create(
                self.device.shared.device(),
                &mut self.allocator,
                size as usize,
                usage | vk::BufferUsageFlags::TRANSFER_DST,
                MemoryLocation::GpuOnly,
                desc.label,
            )
        }
        .ok_or_else(|| GpuError::invalid(format!("{}: Vulkan couldn't make the buffer", desc.label)))?;
        self.device.set_debug_name(allocation.buffer(), desc.label);
        if windows.is_some() {
            // SAFETY: the mapping holds every window, which nothing reads yet.
            unsafe {
                std::ptr::write_bytes(allocation.mapped_buffer(), 0, total);
            };
        }
        Ok(self.buffers.insert(Buffer { allocation, size, usage: desc.usage, written: 0, windows }))
    }

    fn write_buffer(&mut self, buffer: BufferId, offset: u64, data: &[u8]) -> Result<(), GpuError> {
        let entry = self.buffers.require(buffer)?;
        validation::check_write(offset, data.len(), entry.size)?;
        if data.is_empty() {
            return Ok(());
        }
        let start = offset as usize;
        if let Some(windows) = &entry.windows {
            if windows.matches(start, data) {
                return Ok(());
            }
            let window = self.open_window()?;
            let Buffer { allocation, windows: Some(windows), .. } = self.buffers.require_mut(buffer)? else {
                return Err(GpuError::unknown_id("buffer"));
            };
            self.windows.write(buffer, windows, window, start, data, |at, bytes| copy_mapped(allocation, at, bytes));
            return Ok(());
        }
        let target = entry.allocation.buffer();
        let uploads = self.uploads()?;
        // After the writes recorded before it to the buffer, which may
        // overlap it. Writes to other buffers don't.
        let entry = self.buffers.get_mut(buffer).ok_or_else(|| GpuError::unknown_id("buffer"))?;
        if entry.written == self.uploads_epoch {
            memory_barrier(
                self.device.shared.device(),
                uploads,
                (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER),
                (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_WRITE),
            );
            self.uploads_epoch += 1;
        }
        entry.written = self.uploads_epoch;
        if data.len() <= MAX_INLINE_WRITE {
            // SAFETY: the command buffer is recording outside a render
            // pass, and the write fits the buffer in multiples of 4.
            unsafe { self.vk().cmd_update_buffer(uploads, target, offset, data) };
            return Ok(());
        }
        let (staging, from) = self.stage(data)?;
        let region = vk::BufferCopy { src_offset: from, dst_offset: offset, size: data.len() as u64 };
        // SAFETY: the command buffer is recording outside a render pass,
        // and the copy fits both buffers.
        unsafe { self.vk().cmd_copy_buffer(uploads, staging, target, &[region]) };
        Ok(())
    }

    fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<TextureId, GpuError> {
        let sample_count = validation::check_samples(desc, self.caps.sample_counts)?;
        let mip_levels = validation::check_mips(desc)?;
        let format = desc.format;
        let vk_format = self.vk_format(format);
        let aspect = aspect(format);
        let usage = desc.usage;
        if usage.sampled && format.has_stencil() {
            return Err(GpuError::unsupported(format!("sampling a {format:?} texture")));
        }
        let mut vk_usage = vk::ImageUsageFlags::empty();
        let mut features = vk::FormatFeatureFlags::empty();
        if usage.sampled {
            vk_usage |= vk::ImageUsageFlags::SAMPLED;
            if !format.is_depth() {
                vk_usage |= vk::ImageUsageFlags::TRANSFER_DST;
            }
            features |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
        }
        if usage.render_target {
            if format.is_depth() {
                vk_usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
                features |= vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
            } else {
                vk_usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
                features |= vk::FormatFeatureFlags::COLOR_ATTACHMENT;
            }
        }
        if usage.copy_src {
            vk_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        if desc.mipmapped {
            // Each level is blitted from the one before.
            vk_usage |= vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
            features |= vk::FormatFeatureFlags::BLIT_SRC
                | vk::FormatFeatureFlags::BLIT_DST
                | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        }
        if vk_usage.is_empty() {
            return Err(GpuError::invalid(format!("{}: a texture without a usage", desc.label)));
        }
        // SAFETY: a plain query of the GPU.
        let properties = unsafe {
            let shared = &self.device.shared;
            shared.instance().get_physical_device_format_properties(shared.physical_device(), vk_format)
        };
        if !properties.optimal_tiling_features.contains(features) {
            return Err(GpuError::unsupported(format!("{format:?} textures for {usage:?}, {mip_levels} levels")));
        }
        let max = self.caps.max_texture_size;
        let size = desc.size;
        if size.width == 0 || size.height == 0 || size.width > max || size.height > max {
            return Err(GpuError::invalid(format!("{}: a texture of {}x{}", desc.label, size.width, size.height)));
        }

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D { width: size.width, height: size.height, depth: 1 })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk_sample_count(sample_count))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let mut image = if desc.usage.transient && self.has_lazily_allocated_memory {
            let transient_info = image_info.usage(vk_usage | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT);
            ImageAllocation::create_lazily_allocated(
                self.device.shared.device(),
                &self.memory_properties,
                &transient_info,
            )
            .or_else(|| {
                ImageAllocation::create(
                    self.device.shared.device(),
                    &mut self.allocator,
                    &image_info,
                    MemoryLocation::GpuOnly,
                    desc.label,
                )
            })
        } else {
            ImageAllocation::create(
                self.device.shared.device(),
                &mut self.allocator,
                &image_info,
                MemoryLocation::GpuOnly,
                desc.label,
            )
        }
        .ok_or_else(|| GpuError::invalid(format!("{}: Vulkan couldn't make the texture", desc.label)))?;
        if !image.create_view(self.vk(), vk_format, aspect, mip_levels) {
            image.destroy(self.device.shared.device(), &mut self.allocator);
            return Err(GpuError::invalid(format!("{}: Vulkan couldn't make the texture's view", desc.label)));
        }
        self.device.set_debug_name(image.image(), desc.label);

        let layout = resting_layout(format, usage);
        let uploads = match self.uploads() {
            Ok(uploads) => uploads,
            Err(error) => {
                image.destroy(self.device.shared.device(), &mut self.allocator);
                return Err(error);
            }
        };
        let (dst_stage, dst_access) = texture_dst_sync(format, usage, desc.mipmapped);
        transition_image(
            self.device.shared.device(),
            uploads,
            image.image(),
            levels(aspect, 0, mip_levels),
            (vk::ImageLayout::UNDEFINED, layout),
            (vk::AccessFlags::empty(), dst_access),
            (vk::PipelineStageFlags::TOP_OF_PIPE, dst_stage),
        );
        Ok(self.textures.insert(Texture {
            image: Image::Owned(image),
            format,
            vk_format,
            size,
            usage,
            aspect,
            mipmapped: desc.mipmapped,
            mip_levels,
            sample_count,
            layout,
            release_to: None,
            released: false,
            waits: Vec::new(),
        }))
    }

    fn copy_texture(
        &mut self,
        texture: TextureId,
        source: mln_gfx::gpu::CopySource<'_>,
        regions: &[mln_gfx::gpu::TextureCopy],
    ) -> Result<(), GpuError> {
        use mln_gfx::gpu::CopySource;
        if self.pass.is_some() {
            return Err(open_pass("copying an image"));
        }
        let id = match source {
            CopySource::Texture(id) => id,
            CopySource::External(image) => return self.write_texture_from_gpu(texture, image, regions),
        };
        let src = self.textures.get(id).ok_or_else(|| GpuError::unknown_id("source texture"))?;
        let dst = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        if src.image.image() == dst.image.image()
            || !src.usage.copy_src
            || !dst.usage.sampled
            || src.format != TextureFormat::Rgba8Unorm
            || dst.format != TextureFormat::Rgba8Unorm
        {
            return Err(GpuError::invalid("incompatible Vulkan texture copy"));
        }
        #[cfg(unix)]
        if matches!(dst.image, Image::Video { .. }) {
            return Err(GpuError::invalid("a write to a video frame's plane"));
        }
        let color = vk::ImageAspectFlags::COLOR;
        let range = levels(color, 0, 1);
        let layer =
            vk::ImageSubresourceLayers { aspect_mask: color, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let mut copies = Vec::with_capacity(regions.len());
        for copy in regions {
            copy.validate(src.size, dst.size)?;
            let r = copy.source;
            copies.push(
                vk::ImageCopy::default()
                    .src_subresource(layer)
                    .dst_subresource(layer)
                    .src_offset(vk::Offset3D { x: r.x as i32, y: r.y as i32, z: 0 })
                    .dst_offset(vk::Offset3D { x: copy.x as i32, y: copy.y as i32, z: 0 })
                    .extent(vk::Extent3D { width: r.size.width, height: r.size.height, depth: 1 }),
            );
        }
        if copies.is_empty() {
            return Ok(());
        }

        let (from, to) = (src.image.image(), dst.image.image());
        let (old_src, old_dst) = (src.layout, dst.layout);
        let frame = self.frame()?;
        let acquired = self.acquire(frame, [(id, true)]);
        self.take_waits([id], acquired);
        let device = self.device.shared.device();
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let read = vk::AccessFlags::TRANSFER_READ;
        let write = vk::AccessFlags::TRANSFER_WRITE;
        let from_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let to_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let memory = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        transition_image(device, frame, from, range, (old_src, from_layout), (memory, read), (all, transfer));
        transition_image(device, frame, to, range, (old_dst, to_layout), (memory, write), (all, transfer));
        // SAFETY: distinct live images in transfer layouts with validated regions.
        unsafe {
            device.cmd_copy_image(frame, from, from_layout, to, to_layout, &copies);
        }
        transition_image(device, frame, from, range, (from_layout, old_src), (read, memory), (transfer, all));
        transition_image(device, frame, to, range, (to_layout, old_dst), (write, memory), (transfer, all));
        Ok(())
    }

    fn write_texture_from_gpu(
        &mut self,
        texture: TextureId,
        source: &mln_gfx::gpu::GpuImage,
        regions: &[mln_gfx::gpu::TextureCopy],
    ) -> Result<(), GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("copying an image"));
        }
        let dst = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        #[cfg(unix)]
        if let Image::Video { .. } = dst.image {
            return Err(GpuError::invalid("a write to a video frame's plane"));
        }
        let (image, layout, aspect, dst_size, dst_ok) = (
            dst.image.image(),
            dst.layout,
            dst.aspect,
            dst.size,
            dst.usage.sampled && dst.format == TextureFormat::Rgba8Unorm,
        );
        if !dst_ok {
            return Err(GpuError::invalid("incompatible Vulkan image destination"));
        }

        // Validate source type, compatibility, and copy rectangles BEFORE
        // allocating a command buffer or importing temporary Vulkan handles.
        let (src_size, src_layout, src_external_family, is_ahb) = if let Some(src) =
            source.downcast_ref::<crate::VulkanImage>()
        {
            if src.device != self.device.ash_device().handle() || image == src.image || src.image == vk::Image::null() {
                return Err(GpuError::invalid("incompatible Vulkan image"));
            }
            let external_family = match src.owner {
                crate::ImageOwner::GraphicsQueue => None,
                crate::ImageOwner::External => Some(vk::QUEUE_FAMILY_EXTERNAL),
                crate::ImageOwner::Foreign => Some(if self.device.features().foreign_queue_family {
                    vk::QUEUE_FAMILY_FOREIGN_EXT
                } else {
                    vk::QUEUE_FAMILY_EXTERNAL
                }),
            };
            (src.size, src.layout, external_family, false)
        } else {
            #[cfg(target_os = "android")]
            if let Some(ahb) = source.downcast_ref::<mln_gfx::gpu::AndroidHardwareBufferImage>() {
                let family = if self.device.features().foreign_queue_family {
                    vk::QUEUE_FAMILY_FOREIGN_EXT
                } else {
                    vk::QUEUE_FAMILY_EXTERNAL
                };
                (ahb.size(), vk::ImageLayout::GENERAL, Some(family), true)
            } else {
                return Err(GpuError::unsupported("expected a Vulkan image or Android hardware buffer"));
            }
            #[cfg(not(target_os = "android"))]
            return Err(GpuError::unsupported("expected a Vulkan image"));
        };

        let layer =
            vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let mut copies = Vec::with_capacity(regions.len());
        for copy in regions {
            copy.validate(src_size, dst_size)?;
            let r = copy.source;
            copies.push(
                vk::ImageCopy::default()
                    .src_subresource(layer)
                    .dst_subresource(layer)
                    .src_offset(vk::Offset3D { x: r.x as i32, y: r.y as i32, z: 0 })
                    .dst_offset(vk::Offset3D { x: copy.x as i32, y: copy.y as i32, z: 0 })
                    .extent(vk::Extent3D { width: r.size.width, height: r.size.height, depth: 1 }),
            );
        }
        if copies.is_empty() {
            return Ok(());
        }

        // Acquire the upload command buffer BEFORE importing any temporary
        // AHardwareBuffer image or sync-fd semaphore so a failure here leaks nothing.
        let uploads = self.uploads()?;

        #[cfg(target_os = "android")]
        let ahb_import: Option<(vk::Image, vk::DeviceMemory)>;
        let src_image = if is_ahb {
            #[cfg(target_os = "android")]
            {
                let ahb = source
                    .downcast_ref::<mln_gfx::gpu::AndroidHardwareBufferImage>()
                    .ok_or_else(|| GpuError::invalid("missing Android hardware buffer"))?;
                let (vk_img, vk_mem) = crate::image::import_android_hardware_buffer(&self.device, ahb)?;
                ahb_import = Some((vk_img, vk_mem));
                vk_img
            }
            #[cfg(not(target_os = "android"))]
            {
                return Err(GpuError::unsupported("expected a Vulkan image"));
            }
        } else {
            #[cfg(target_os = "android")]
            {
                ahb_import = None;
            }
            source.downcast_ref::<crate::VulkanImage>().ok_or_else(|| GpuError::invalid("missing Vulkan image"))?.image
        };

        // Import any producer-ready sync fd (duplicating so retries / multiple
        // atlas pages can each wait on it), cleaning up `ahb_import` on error.
        #[cfg(unix)]
        let import_sync_fd = |fd: std::os::fd::OwnedFd| -> Result<vk::Semaphore, GpuError> {
            use std::os::fd::{FromRawFd as _, IntoRawFd as _, OwnedFd};
            let loader = self
                .device
                .shared
                .semaphore_fd()
                .ok_or_else(|| GpuError::unsupported("the Vulkan device imports no sync file descriptors"))?;
            let vk_device = self.device.shared.device();
            // SAFETY: valid create info on `vk_device`.
            let sem = self
                .device
                .note_loss("creating a sync-fd semaphore", unsafe {
                    vk_device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                })
                .map_err(vk_error("creating a sync-fd semaphore"))?;
            let raw = fd.into_raw_fd();
            let info = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(sem)
                .flags(vk::SemaphoreImportFlags::TEMPORARY)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                .fd(raw);
            // SAFETY: `sem` is new; Vulkan takes ownership of `raw` on success.
            if let Err(err) =
                self.device.note_loss("importing a sync file descriptor", unsafe { loader.import_semaphore_fd(&info) })
            {
                // SAFETY: import failed; we still own both `raw` and `sem`.
                unsafe {
                    drop(OwnedFd::from_raw_fd(raw));
                    vk_device.destroy_semaphore(sem, None);
                }
                return Err(vk_error("importing a sync file descriptor")(err));
            }
            Ok(sem)
        };

        let ready_stage = if src_external_family.is_some() {
            vk::PipelineStageFlags::ALL_COMMANDS
        } else {
            vk::PipelineStageFlags::TRANSFER
        };
        let sync_result: Result<vk::Semaphore, GpuError> = if is_ahb {
            #[cfg(target_os = "android")]
            {
                match source.downcast_ref::<mln_gfx::gpu::AndroidHardwareBufferImage>() {
                    Some(ahb) => match ahb
                        .dup_sync_fd()
                        .map_err(|e| GpuError::invalid(format!("duplicating sync fd failed: {e}")))
                    {
                        Ok(Some(fd)) => import_sync_fd(fd).inspect(|&sem| self.waits.push((sem, 0, ready_stage))),
                        Ok(None) => Ok(vk::Semaphore::null()),
                        Err(err) => Err(err),
                    },
                    None => Err(GpuError::invalid("missing Android hardware buffer")),
                }
            }
            #[cfg(not(target_os = "android"))]
            {
                Ok(vk::Semaphore::null())
            }
        } else {
            let src =
                source.downcast_ref::<crate::VulkanImage>().ok_or_else(|| GpuError::invalid("missing Vulkan image"))?;
            match &src.ready {
                None => Ok(vk::Semaphore::null()),
                Some(crate::image::VulkanReady::TimelineSemaphore { semaphore, value }) => {
                    if *semaphore != vk::Semaphore::null() {
                        self.timeline = true;
                        self.waits.push((*semaphore, *value, ready_stage));
                    }
                    Ok(vk::Semaphore::null())
                }
                #[cfg(unix)]
                Some(crate::image::VulkanReady::SyncFd(fd)) => {
                    let dup = fd.try_clone().map_err(|e| GpuError::invalid(format!("duplicating sync fd failed: {e}")));
                    dup.and_then(import_sync_fd).inspect(|&sem| self.waits.push((sem, 0, ready_stage)))
                }
            }
        };
        let imported_sem = match sync_result {
            Ok(sem) => sem,
            Err(err) => {
                #[cfg(target_os = "android")]
                if let Some((img, mem)) = ahb_import {
                    let vk_device = self.device.shared.device();
                    // SAFETY: neither handle has been referenced by a command buffer.
                    unsafe {
                        vk_device.destroy_image(img, None);
                        vk_device.free_memory(mem, None);
                    }
                }
                return Err(err);
            }
        };

        let device = self.device.shared.device();
        let range = levels(aspect, 0, 1);
        let transfer = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let stages = (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER);
        if let Some(external_family) = src_external_family {
            let barrier = vk::ImageMemoryBarrier::default()
                .image(src_image)
                .subresource_range(range)
                .old_layout(src_layout)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .src_queue_family_index(external_family)
                .dst_queue_family_index(self.device.shared.queue_family_index());
            // SAFETY: acquiring the imported external image onto our graphics queue.
            unsafe {
                device.cmd_pipeline_barrier(
                    uploads,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
            }
        } else if src_layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
            transition_image(
                device,
                uploads,
                src_image,
                range,
                (src_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                (vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::TRANSFER_READ),
                (vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER),
            );
        }
        transition_image(
            device,
            uploads,
            image,
            range,
            (layout, transfer),
            (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_WRITE),
            stages,
        );
        // SAFETY: the host guarantees the source usage and lifetime; both
        // layouts are now transfer-optimal.
        unsafe {
            device.cmd_copy_image(uploads, src_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, image, transfer, &copies);
        }
        if let Some(external_family) = src_external_family {
            let barrier = vk::ImageMemoryBarrier::default()
                .image(src_image)
                .subresource_range(range)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(src_layout)
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::empty())
                .src_queue_family_index(self.device.shared.queue_family_index())
                .dst_queue_family_index(external_family);
            // SAFETY: releasing the external image back to its producer queue family and layout.
            unsafe {
                device.cmd_pipeline_barrier(
                    uploads,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
            }
        } else if src_layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
            transition_image(
                device,
                uploads,
                src_image,
                range,
                (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, src_layout),
                (vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::empty()),
                (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::BOTTOM_OF_PIPE),
            );
        }
        transition_image(
            device,
            uploads,
            image,
            range,
            (transfer, layout),
            (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::empty()),
            stages,
        );
        let lease = source.clone();
        self.destroy_later(move |dev| {
            // SAFETY: this submission's fence has signaled (or the GPU is dropping).
            unsafe {
                if imported_sem != vk::Semaphore::null() {
                    dev.destroy_semaphore(imported_sem, None);
                }
                #[cfg(target_os = "android")]
                if let Some((img, mem)) = ahb_import {
                    dev.destroy_image(img, None);
                    dev.free_memory(mem, None);
                }
            }
            drop(lease);
        });
        Ok(())
    }

    fn write_texture(&mut self, texture: TextureId, region: TextureRegion, data: &[u8]) -> Result<(), GpuError> {
        let entry = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        if !entry.usage.sampled {
            return Err(GpuError::invalid("a write to a texture that isn't sampled"));
        }
        #[cfg(unix)]
        if let Image::Video { .. } = entry.image {
            return Err(GpuError::invalid("a write to a video frame's plane"));
        }
        region.write_bytes_per_row(entry.size, entry.format, data)?;
        let size = region.size;
        if data.is_empty() {
            return Ok(());
        }
        let (image, layout, aspect) = (entry.image.image(), entry.layout, entry.aspect);
        let uploads = self.uploads()?;
        let (staging, from) = self.stage(data)?;

        let device = self.device.shared.device();
        let range = levels(aspect, 0, 1);
        transition_image(
            device,
            uploads,
            image,
            range,
            (layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
            (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_WRITE),
            (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER),
        );
        let copy = vk::BufferImageCopy::default()
            .buffer_offset(from)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: region.x as i32, y: region.y as i32, z: 0 })
            .image_extent(vk::Extent3D { width: size.width, height: size.height, depth: 1 });
        // SAFETY: the image is in the transfer destination layout, and the
        // staging buffer holds the region's texels.
        unsafe {
            device.cmd_copy_buffer_to_image(uploads, staging, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]);
        }
        transition_image(
            device,
            uploads,
            image,
            range,
            (vk::ImageLayout::TRANSFER_DST_OPTIMAL, layout),
            (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::empty()),
            (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER),
        );
        Ok(())
    }

    /// Blits each level from the one before, in the frame's commands.
    fn generate_mipmaps(&mut self, texture: TextureId) -> Result<(), GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("generating mips"));
        }
        let entry = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        if !entry.mipmapped {
            return Err(GpuError::invalid("generating the mips of a texture without them"));
        }
        let (image, layout, size, count) = (entry.image.image(), entry.layout, entry.size, entry.mip_levels);
        if count == 1 {
            return Ok(());
        }
        let frame = self.frame()?;
        let device = self.device.shared.device();
        let color = vk::ImageAspectFlags::COLOR;
        let barrier = |range, (old, new), (src, dst)| {
            vk::ImageMemoryBarrier::default()
                .image(image)
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src)
                .dst_access_mask(dst)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .subresource_range(range)
        };
        let shader_stages = vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let extent = |level: u32| {
            let offset = |length: u32| (length >> level).max(1) as i32;
            [vk::Offset3D::default(), vk::Offset3D { x: offset(size.width), y: offset(size.height), z: 1 }]
        };
        let layers = |mip_level| vk::ImageSubresourceLayers {
            aspect_mask: color,
            mip_level,
            base_array_layer: 0,
            layer_count: 1,
        };
        // SAFETY: the command buffer is recording outside a render pass,
        // the image is in `layout` at every level until the first barrier,
        // and each blit reads a level in the source layout that the blit
        // before wrote.
        unsafe {
            // After the passes that drew level 0 and the shaders that read
            // any level, level 0 is the first blit's source and the others
            // its destinations.
            device.cmd_pipeline_barrier(
                frame,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | shader_stages | transfer,
                transfer,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        levels(color, 0, 1),
                        (layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                        (
                            vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::TRANSFER_READ,
                        ),
                    ),
                    barrier(
                        levels(color, 1, count - 1),
                        (layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                        (vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE),
                    ),
                ],
            );
            for level in 1..count {
                let blit = vk::ImageBlit::default()
                    .src_subresource(layers(level - 1))
                    .src_offsets(extent(level - 1))
                    .dst_subresource(layers(level))
                    .dst_offsets(extent(level));
                device.cmd_blit_image(
                    frame,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[blit],
                    vk::Filter::LINEAR,
                );
                device.cmd_pipeline_barrier(
                    frame,
                    transfer,
                    transfer,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(
                        levels(color, level, 1),
                        (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                        (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ),
                    )],
                );
            }
            device.cmd_pipeline_barrier(
                frame,
                transfer,
                shader_stages,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    levels(color, 0, count),
                    (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, layout),
                    (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ),
                )],
            );
        }
        self.pending_vertex_sync.retain(|&pending| pending != texture);
        Ok(())
    }

    fn create_sampler(&mut self, state: SamplerState) -> Result<SamplerId, GpuError> {
        let filter = match state.filter {
            TextureFilterType::Linear if state.compare.is_none() || self.depth16_linear_filtering => vk::Filter::LINEAR,
            TextureFilterType::Linear | TextureFilterType::Nearest => vk::Filter::NEAREST,
        };
        let address_mode = |wrap| match wrap {
            TextureWrapType::Repeat => vk::SamplerAddressMode::REPEAT,
            TextureWrapType::Clamp => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        };
        let mipmapped = state.uses_mipmaps();
        let mut create_info = vk::SamplerCreateInfo::default()
            .mag_filter(filter)
            .min_filter(filter)
            .mipmap_mode(if mipmapped { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .address_mode_u(address_mode(state.wrap_u))
            .address_mode_v(address_mode(state.wrap_v))
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            // Without mips, level 0 only.
            .max_lod(if mipmapped { vk::LOD_CLAMP_NONE } else { 0.0 });
        let anisotropy = state.anisotropy();
        if anisotropy > 1 && self.device.shared.enabled_features().sampler_anisotropy == vk::TRUE {
            let max = self.device.shared.properties().limits.max_sampler_anisotropy;
            create_info = create_info.anisotropy_enable(true).max_anisotropy(max.min(f32::from(anisotropy)));
        }
        if let Some(compare) = state.compare {
            create_info = create_info.compare_enable(true).compare_op(crate::vk_state::compare_op(compare));
        }
        // SAFETY: the create info is valid for the device.
        let sampler = unsafe { self.vk().create_sampler(&create_info, None) }.map_err(vk_error("sampler"))?;
        Ok(self.samplers.insert((sampler, state.compare.is_some())))
    }

    fn create_shader(&mut self, key: &ShaderKey) -> Result<ShaderId, GpuError> {
        let shader = self.load_shader(key)?;
        Ok(self.shaders.insert(shader))
    }

    fn prepares_shaders(&self) -> bool {
        true
    }

    /// Warm the same cache that `create_shader` reads. Errors are reported
    /// there, on the thread requesting the shader.
    fn prepare_shader(&mut self, key: &ShaderKey) -> Option<CompileJob> {
        let key = key.clone();
        Some(Box::new(move || {
            let _ = offline::load(&key);
        }))
    }

    fn create_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Result<PipelineId, GpuError> {
        let placeholder = !self.shaders.require(desc.shader)?.unused.is_empty();
        let pipeline = self.create_vk_pipeline(desc)?;
        let layout = self.layout_tags.tag(desc.shader, desc.vertex_buffers);
        let tags = PipelineTags { shader: desc.shader, layout, targets: desc.targets };
        Ok(self.dependents.insert_pipeline(&mut self.pipelines, desc.shader, Pipeline { pipeline, tags, placeholder }))
    }

    fn prepares_pipelines(&self) -> bool {
        true
    }

    /// Builds the pipeline on the job's thread, which the `create_pipeline`
    /// of an equal `desc` takes.
    fn prepare_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Option<CompileJob> {
        let inputs = self.pipeline_inputs(desc).ok()?;
        let (device, cache, layout) = (self.vk().clone(), self.pipeline_cache, self.pipeline_layout);
        let (prepared, job) = Prepared::new(move || build_pipeline(&device, cache, layout, &inputs));
        if let Some(Ok(pipeline)) = self.prepared_pipelines.insert(desc.to_key(), prepared).and_then(Prepared::take) {
            self.discard(Garbage::Pipeline(pipeline));
        }
        Some(job)
    }

    fn create_bindings(&mut self, desc: &BindingsDesc<'_>) -> Result<BindingsId, GpuError> {
        let shader = self.shaders.require(desc.shader)?;
        let elements = {
            let (buffer, texture) = self.lookup();
            let sampler = |id| self.samplers.get(id).map(|&(_, compare)| SamplerInfo { compare });
            let lookup = Lookup { buffer: &buffer, texture: &texture, sampler: &sampler };
            validation::check_bindings(
                desc,
                &shader.reads,
                self.caps.buffer_offset_alignment,
                self.caps.binds_vertex_buffers,
                &lookup,
            )?
        };
        let sets = self.descriptor_sets(desc)?;
        let mut vertex_render_targets = Vec::new();
        let vertex_texture_slots = self.shaders.require(desc.shader)?.vertex_texture_slots;
        if vertex_texture_slots != 0 {
            for slot in TextureSlot::all() {
                if vertex_texture_slots & (1u8 << slot.index()) == 0 {
                    continue;
                }
                if let Some((id, _)) = desc.texture(slot)
                    && self.textures.get(id).is_some_and(|texture| texture.usage.render_target)
                    && !vertex_render_targets.contains(&id)
                {
                    vertex_render_targets.push(id);
                }
            }
        }
        let mut handles = vec![[vk::DescriptorSet::null(); DescriptorSetType::COUNT]; self.windows.count()];
        for (index, key) in sets.iter().enumerate() {
            let Some(set) = key.as_ref().and_then(|key| self.descriptor_sets.get(key)) else { continue };
            for (window, handles) in handles.iter_mut().enumerate() {
                handles[index] = set.sets[window % set.sets.len()].0;
            }
        }
        let tags = BindingsTags { shader: desc.shader, elements };
        Ok(self.dependents.insert_bindings(
            &mut self.bindings,
            desc,
            Bindings { sets, handles, vertex_render_targets, tags },
        ))
    }

    fn create_geometry(&mut self, desc: &GeometryDesc<'_>) -> Result<GeometryId, GpuError> {
        self.shaders.check(desc.shader)?;
        let ranges = {
            let (buffer, _) = self.lookup();
            validation::check_geometry(desc, &buffer)?
        };
        let native = |id| Ok::<_, GpuError>(self.buffers.require(id)?.allocation.buffer());
        let buffers =
            desc.vertex_buffers.iter().map(|binding| native(binding.slice.buffer)).collect::<Result<_, _>>()?;
        let offsets = desc.vertex_buffers.iter().map(|binding| binding.slice.offset).collect();
        let index_buffer = native(desc.index_buffer)?;
        let layouts = desc.vertex_buffers.iter().map(|binding| binding.layout);
        let tags = GeometryTags { layout: self.layout_tags.tag(desc.shader, layouts), ranges };
        Ok(self.dependents.insert_geometry(
            &mut self.geometries,
            desc,
            Geometry { buffers, offsets, index_buffer, tags },
        ))
    }

    /// Forgets `resource`, whose native objects go once the submits that
    /// may use them have finished. A shader's modules go at once: the
    /// pipelines made of them don't need them.
    fn destroy(&mut self, resource: ResourceId) -> Result<(), GpuError> {
        self.dependents.destroy(resource)?;
        match resource {
            ResourceId::Buffer(id) => {
                if let Some(buffer) = self.buffers.remove(id) {
                    self.discard(Garbage::Buffer(buffer.allocation));
                }
            }
            ResourceId::Texture(id) => {
                self.pending_vertex_sync.retain(|&pending| pending != id);
                self.vertex_read_textures.retain(|&read| read != id);
                let Some(texture) = self.textures.remove(id) else { return Ok(()) };
                let framebuffers = self.framebuffers.extract_if(|key, _| {
                    key.color == Some(id) || key.resolve == Some(id) || key.depth_stencil == Some(id)
                });
                let framebuffers: Vec<_> = framebuffers.map(|(_, framebuffer)| framebuffer).collect();
                for framebuffer in framebuffers {
                    self.discard(Garbage::Framebuffer(framebuffer));
                }
                match texture.image {
                    Image::Owned(image) => self.discard(Garbage::Image(image)),
                    Image::Imported { .. } => {}
                    #[cfg(unix)]
                    Image::Video { plane, keep_alive } => {
                        if self.frame.is_some() || !self.discard_pending_video(plane.image) {
                            self.video.releases.push(plane.image);
                            self.destroy_later(move |device| {
                                // SAFETY: the submits that sampled and released the
                                // plane have finished.
                                unsafe { plane.destroy(device) };
                                drop(keep_alive);
                            });
                        } else {
                            // SAFETY: never acquired and no open frame references it.
                            unsafe { plane.destroy(self.vk()) };
                            drop(keep_alive);
                        }
                    }
                }
            }
            ResourceId::Sampler(id) => {
                if let Some((sampler, _)) = self.samplers.remove(id) {
                    self.discard(Garbage::Sampler(sampler));
                }
            }
            ResourceId::Shader(id) => {
                let unused: Vec<_> =
                    self.prepared_pipelines.extract_if(|key, _| key.shader == id).map(|(_, p)| p).collect();
                for prepared in unused {
                    if let Some(Ok(pipeline)) = prepared.take() {
                        self.discard(Garbage::Pipeline(pipeline));
                    }
                }
                if let Some(shader) = self.shaders.remove(id) {
                    // SAFETY: the pipelines made of the modules don't need
                    // them, and nothing else does.
                    unsafe {
                        self.vk().destroy_shader_module(shader.vertex, None);
                        self.vk().destroy_shader_module(shader.fragment, None);
                    }
                }
            }
            ResourceId::Pipeline(id) => {
                if let Some(pipeline) = self.pipelines.remove(id) {
                    self.discard(Garbage::Pipeline(pipeline.pipeline));
                }
            }
            ResourceId::Bindings(id) => {
                if let Some(bindings) = self.bindings.remove(id) {
                    self.release_sets(bindings.sets.into_iter().flatten());
                }
            }
            ResourceId::Geometry(id) => drop(self.geometries.remove(id)),
            ResourceId::Readback(id) => {
                if let Some(Readback { staging, .. }) = self.readbacks.remove(id) {
                    self.discard(Garbage::Buffer(staging));
                }
            }
        }
        Ok(())
    }

    fn begin_pass(&mut self, desc: &PassDesc<'_>) -> Result<(), GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("a pass"));
        }
        let target = {
            let (_, texture) = self.lookup();
            validation::check_pass(desc, &texture)?
        };
        self.open_window()?;
        let frame = self.frame()?;
        self.acquire_attachments(frame, desc);
        self.sync_vertex_render_targets(frame, desc);
        let (render_pass, extent) = self.begin_render_pass(frame, desc)?;
        self.note_pass_sampled_writes(desc);
        let format = |attachment: Option<TextureId>| {
            attachment.and_then(|id| self.textures.get(id)).map_or(vk::Format::UNDEFINED, |texture| texture.vk_format)
        };
        let sample_count = desc
            .color
            .map(|attachment| attachment.texture)
            .or_else(|| desc.depth_stencil.map(|attachment| attachment.texture))
            .and_then(|id| self.textures.get(id))
            .map_or(1, |texture| texture.sample_count);
        self.pass = Some(OpenPass {
            state: PassState::new(target),
            render_pass,
            extent,
            sample_count,
            color_format: format(desc.color.map(|attachment| attachment.texture)),
            depth_stencil_format: format(desc.depth_stencil.map(|attachment| attachment.texture)),
            has_stencil: desc
                .depth_stencil
                .and_then(|attachment| self.textures.get(attachment.texture))
                .is_some_and(|texture| texture.format.has_stencil()),
            sets: [vk::DescriptorSet::null(); DescriptorSetType::COUNT],
            placeholder_slot: None,
        });
        Ok(())
    }

    fn draw(&mut self, draw: &Draw) -> Result<(), GpuError> {
        let open = self.pass.as_mut().ok_or_else(|| no_pass("a draw"))?;
        let pipeline = self.pipelines.require(draw.pipeline)?;
        let bindings = self.bindings.require(draw.bindings)?;
        let geometry = self.geometries.require(draw.geometry)?;
        validation::check_draw(draw, open.state.target.targets, &pipeline.tags, &bindings.tags, &geometry.tags)?;
        let Some(command_buffer) = self.frame else {
            return Err(no_pass("a draw"));
        };
        let device = self.device.shared.device();
        // SAFETY (each command): the command buffer is recording inside the
        // pass's render pass, which the pipeline is compatible with; what
        // the draw names is live, and its checks passed. The descriptor
        // sets have the layouts of their indices in the shared pipeline
        // layout.
        if open.state.set_pipeline(draw.pipeline) {
            // Arm's Mali drivers lose the device when a draw relies on the
            // sets bound before a pipeline change, though the shared
            // layout keeps them bound, so each pipeline gets them again.
            open.sets = [vk::DescriptorSet::null(); DescriptorSetType::COUNT];
            unsafe { device.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline.pipeline) };
        }
        let handles = &bindings.handles[self.windows.current_window()];
        for kind in DescriptorSetType::ALL {
            let set = handles[kind as usize];
            if set != vk::DescriptorSet::null() && open.sets[kind as usize] != set {
                unsafe {
                    device.cmd_bind_descriptor_sets(
                        command_buffer,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        kind.set_index(),
                        &[set],
                        &[],
                    );
                }
                open.sets[kind as usize] = set;
            }
        }
        if open.state.set_global_index(draw.global_index) {
            unsafe {
                device.cmd_push_constants(
                    command_buffer,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &draw.global_index.to_ne_bytes(),
                );
            }
        }
        if open.state.set_geometry(draw.geometry) {
            unsafe {
                if !geometry.buffers.is_empty() {
                    device.cmd_bind_vertex_buffers(command_buffer, 0, &geometry.buffers, &geometry.offsets);
                }
                device.cmd_bind_index_buffer(command_buffer, geometry.index_buffer, 0, vk::IndexType::UINT16);
            }
        }
        let next = geometry.buffers.len() as u32;
        if open.placeholder_slot.is_some_and(|slot| slot < next) {
            open.placeholder_slot = None;
        }
        if pipeline.placeholder && open.placeholder_slot != Some(next) {
            // The zero-stride binding follows the geometry. A subsequent
            // geometry with more buffers can overwrite it.
            unsafe {
                device.cmd_bind_vertex_buffers(command_buffer, next, &[self.placeholder_buffer.buffer()], &[0]);
            }
            open.placeholder_slot = Some(next);
        }
        let changes = open.state.update_dynamic(draw.dynamic);
        let extent = open.extent;
        if let Some((min_depth, max_depth)) = changes.depth_range {
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth,
                max_depth,
            };
            unsafe { device.cmd_set_viewport(command_buffer, 0, &[viewport]) };
        }
        if let Some(scissor) = changes.scissor {
            let rect = vk::Rect2D {
                offset: vk::Offset2D { x: scissor.x as i32, y: scissor.y as i32 },
                extent: vk::Extent2D { width: scissor.width, height: scissor.height },
            };
            unsafe { device.cmd_set_scissor(command_buffer, 0, &[rect]) };
        }
        if let Some(reference) = changes.stencil_reference {
            unsafe {
                device.cmd_set_stencil_reference(
                    command_buffer,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    u32::from(reference),
                );
            }
        }
        if let Some(color) = changes.blend_constant {
            unsafe { device.cmd_set_blend_constants(command_buffer, &[color.r, color.g, color.b, color.a]) };
        }
        // Every pipeline has the line width dynamic, which only lines read.
        if let Some((min, max)) = self.line_widths
            && let Some(width) = changes.line_width
        {
            unsafe { device.cmd_set_line_width(command_buffer, width.clamp(min, max)) };
        }
        if !bindings.vertex_render_targets.is_empty() {
            for &id in &bindings.vertex_render_targets {
                if !self.vertex_read_textures.contains(&id) {
                    self.vertex_read_textures.push(id);
                }
            }
        }
        unsafe {
            device.cmd_draw_indexed(
                command_buffer,
                draw.index_count,
                draw.instance_count,
                draw.first_index,
                i32::from(draw.base_vertex),
                draw.first_instance,
            );
        }
        Ok(())
    }

    /// Clears the stencil aspect alone over the pass's whole render area,
    /// which is the framebuffer's single layer. A clear inside a render
    /// pass runs in rasterization order with the draws around it, as their
    /// stencil writes do, so it needs no barrier; it ignores the bound
    /// pipeline and dynamic state (scissor, write mask), and leaves them
    /// bound for the draws after it.
    fn clear_stencil(&mut self, value: u32) -> Result<(), GpuError> {
        let open = self.pass.as_ref().ok_or_else(|| no_pass("a stencil clear"))?;
        let Some(command_buffer) = self.frame else {
            return Err(no_pass("a stencil clear"));
        };
        let extent = open.extent;
        if !open.has_stencil || extent.width == 0 || extent.height == 0 {
            return Ok(());
        }
        let attachment = vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::STENCIL,
            color_attachment: 0,
            clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: value } },
        };
        let rect = vk::ClearRect {
            rect: vk::Rect2D { offset: vk::Offset2D::default(), extent },
            base_array_layer: 0,
            layer_count: 1,
        };
        // SAFETY: the command buffer is recording inside the pass's render
        // pass, whose subpass's depth attachment has a stencil; the rect is
        // its render area, and the framebuffer has one layer.
        unsafe { self.vk().cmd_clear_attachments(command_buffer, &[attachment], &[rect]) };
        Ok(())
    }

    /// Lends the frame's command buffer, inside the open pass's render pass
    /// or outside any.
    fn lend(&mut self, f: &mut dyn FnMut(&mut dyn Any)) -> Result<(), GpuError> {
        let device = self.device.raw();
        let command_buffer = self.frame()?;
        let Some(open) = &mut self.pass else {
            f(&mut CustomLayerEncoder { device, command_buffer });
            return Ok(());
        };
        f(&mut CustomLayerPass {
            device,
            command_buffer,
            render_pass: open.render_pass,
            subpass: 0,
            samples: vk_sample_count(open.sample_count),
            color_format: open.color_format,
            depth_stencil_format: open.depth_stencil_format,
            extent: open.extent,
        });
        open.forget_state();
        Ok(())
    }

    fn end_pass(&mut self) -> Result<(), GpuError> {
        self.pass.take().ok_or_else(|| no_pass("the end of a pass"))?;
        if let Some(command_buffer) = self.frame {
            // SAFETY: the command buffer is recording inside a render pass.
            unsafe { self.vk().cmd_end_render_pass(command_buffer) };
            self.device.end_debug_label(command_buffer);
            #[cfg(feature = "bench")]
            if let Some(timer) = &mut self.timer {
                timer.end(self.device.shared.device(), command_buffer);
            }
        }
        Ok(())
    }

    fn flush(&mut self, wait: Wait) -> Result<(), GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("a flush"));
        }
        self.collect_garbage();
        self.submit_batch(None)?;
        if wait == Wait::UntilDone {
            return self.wait_for(self.last_serial());
        }
        Ok(())
    }

    /// Copies into a host-visible buffer after the passes so far, and
    /// flushes.
    fn read_texture(&mut self, texture: TextureId, region: TextureRegion) -> Result<ReadbackId, GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("a readback"));
        }
        let readback = validation::check_readback(self.textures.get(texture).map(texture_info), region)?;
        let frame = self.frame()?;
        let acquired = self.acquire(frame, [(texture, true)]);
        self.take_waits([texture], acquired);
        let (image, layout, dst_stage, dst_access) = {
            let entry = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
            let (dst_stage, dst_access) = texture_dst_sync(entry.format, entry.usage, entry.mipmapped);
            (entry.image.image(), entry.layout, dst_stage, dst_access)
        };
        let staging = BufferAllocation::create(
            self.device.shared.device(),
            &mut self.allocator,
            readback.len(),
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
            "Gpu_Readback",
        )
        .ok_or_else(|| GpuError::invalid("Vulkan couldn't make a readback buffer"))?;
        let device = self.device.shared.device();
        let range = levels(vk::ImageAspectFlags::COLOR, 0, 1);
        transition_image(
            device,
            frame,
            image,
            range,
            (layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ),
            (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER),
        );
        let copy = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: region.x as i32, y: region.y as i32, z: 0 })
            .image_extent(vk::Extent3D { width: region.size.width, height: region.size.height, depth: 1 });
        // SAFETY: the image is in the transfer source layout, and the
        // buffer holds the region's texels.
        unsafe {
            device.cmd_copy_image_to_buffer(
                frame,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                staging.buffer(),
                &[copy],
            );
        }
        transition_image(
            device,
            frame,
            image,
            range,
            (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, layout),
            (vk::AccessFlags::empty(), dst_access),
            (vk::PipelineStageFlags::TRANSFER, dst_stage),
        );
        memory_barrier(
            device,
            frame,
            (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST),
            (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ),
        );
        let serial = self.next_serial;
        if let Err(error) = self.flush(Wait::No) {
            self.discard(Garbage::Buffer(staging));
            return Err(error);
        }
        Ok(self.readbacks.insert(Readback { staging, len: readback.len(), serial }))
    }

    fn take_readback(&mut self, readback: ReadbackId, wait: Wait) -> Result<Option<Vec<u8>>, GpuError> {
        let serial = self.readbacks.get(readback).ok_or_else(|| GpuError::unknown_id("readback"))?.serial;
        if wait == Wait::UntilDone {
            if let Err(error) = self.wait_for(serial) {
                if let Some(Readback { staging, .. }) = self.readbacks.remove(readback) {
                    self.discard(Garbage::Buffer(staging));
                }
                return Err(error);
            }
        } else {
            self.collect_garbage();
        }
        if serial > self.finished_serial {
            return Ok(None);
        }
        let Readback { staging, len, .. } =
            self.readbacks.remove(readback).ok_or_else(|| GpuError::unknown_id("readback"))?;
        // SAFETY: the copy has finished, and the mapping starts with the
        // region's `len` bytes of texels.
        let texels = unsafe { std::slice::from_raw_parts(staging.mapped_buffer(), len) }.to_vec();
        staging.destroy(self.device.shared.device(), &mut self.allocator);
        Ok(Some(texels))
    }
}

impl Drop for VulkanGpu {
    fn drop(&mut self) {
        #[cfg(unix)]
        self.release_acquired_video_planes_for_drop();
        self.device.wait_idle();
        for (_, prepared) in std::mem::take(&mut self.prepared_pipelines) {
            if let Some(Ok(pipeline)) = prepared.take() {
                self.discard(Garbage::Pipeline(pipeline));
            }
        }
        self.collect_garbage();
        let (device, allocator) = (self.device.shared.device(), &mut self.allocator);
        for (_, buffer) in self.buffers.drain() {
            buffer.allocation.destroy(device, allocator);
        }
        for (_, texture) in self.textures.drain() {
            match texture.image {
                Image::Owned(image) => image.destroy(device, allocator),
                Image::Imported { .. } => {}
                #[cfg(unix)]
                Image::Video { plane, keep_alive } => {
                    // SAFETY: the device is idle.
                    unsafe { plane.destroy(device) };
                    drop(keep_alive);
                }
            }
        }
        for (_, Readback { staging, .. }) in self.readbacks.drain() {
            staging.destroy(device, allocator);
        }
        self.staging.free(|staging| staging.destroy(device, allocator));
        // SAFETY: taken here only, and never used after.
        unsafe {
            ManuallyDrop::take(&mut self.placeholder_buffer).destroy(device, allocator);
            ManuallyDrop::take(&mut self.placeholder_image).destroy(device, allocator);
        }
        for (_, garbage) in std::mem::take(&mut self.garbage) {
            self.destroy_now(garbage);
        }
        let device = self.device.shared.device();
        #[cfg(feature = "bench")]
        if let Some(timer) = &mut self.timer {
            timer.destroy(device);
        }
        // SAFETY: the device has finished this backend's work, so nothing
        // uses what is destroyed here; the command buffers go with their
        // pool, and the descriptor sets with theirs.
        unsafe {
            device.destroy_command_pool(self.command_pool, None);
            for fence in self.in_flight.drain(..).map(|submission| submission.fence).chain(self.free_fences.drain(..)) {
                device.destroy_fence(fence, None);
            }
            // Schedule a debounced save if pipelines were created without a
            // following submit; the shared cache itself stays alive on the
            // device and flushes synchronously once when the device drops.
            self.device.shared.schedule_pipeline_cache_save();
            for (_, pipeline) in self.pipelines.drain() {
                device.destroy_pipeline(pipeline.pipeline, None);
            }
            for (_, shader) in self.shaders.drain() {
                device.destroy_shader_module(shader.vertex, None);
                device.destroy_shader_module(shader.fragment, None);
            }
            for (_, (sampler, _)) in self.samplers.drain() {
                device.destroy_sampler(sampler, None);
            }
            device.destroy_sampler(self.placeholder_sampler, None);
            for pool in &mut self.descriptor_pools {
                for info in pool.pools.drain(..) {
                    device.destroy_descriptor_pool(info.pool, None);
                }
            }
            for (_, framebuffer) in self.framebuffers.drain() {
                device.destroy_framebuffer(framebuffer, None);
            }
            for (_, render_pass) in self.render_passes.drain() {
                device.destroy_render_pass(render_pass, None);
            }
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            for layout in self.set_layouts {
                device.destroy_descriptor_set_layout(layout, None);
            }
        }
    }
}
