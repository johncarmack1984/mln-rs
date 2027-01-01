//! Shader modules, render pass/framebuffer caching, and graphics pipeline creation for Vulkan.

use ash::vk;
use mln_gfx::Size;
use mln_gfx::color_mode::BlendFunction;
use mln_gfx::gfx_types::DrawModeType;
use mln_gfx::gpu::validation::ShaderBinding;
use mln_gfx::gpu::{
    FixedState, GpuError, LoadOp, PassDesc, PipelineDesc, ShaderKey, StoreOp, TargetFormats, TextureId, VertexStep,
};
use mln_gfx::prepared::Prepared;
use mln_gfx::shaders::layout::{self, DescriptorSetType};
use mln_gfx::types::CompareFunction;

use super::helpers::{clear_color, vk_error, vk_sample_count};
use super::{AttachmentKey, FramebufferKey, RenderPassKey, ResolveKey, Shader, VulkanGpu};
use crate::{offline, vk_state};

impl VulkanGpu {
    /// Loads the stage pair and builds the binding table for `key`.
    pub(super) fn load_shader(&self, key: &ShaderKey) -> Result<Shader, GpuError> {
        let program = key.program();
        let name = program.name;
        let invalid = |e: String| GpuError::invalid(format!("{name}: {e}"));
        let stages = offline::load(key).map_err(invalid)?;
        let mut bindings: [Vec<(u32, layout::Resource)>; DescriptorSetType::COUNT] = Default::default();
        let mut reads = Vec::new();
        let mut bind = |kind: DescriptorSetType, binding, resource, size| {
            let set = &mut bindings[kind as usize];
            if !set.contains(&(binding, resource)) {
                set.push((binding, resource));
            }
            let read = match resource {
                layout::Resource::Buffer(id) => ShaderBinding::Buffer { id, min_size: size },
                layout::Resource::Texture(slot) | layout::Resource::Sampler(slot) => {
                    ShaderBinding::Texture { slot, depth_compare: program.is_depth_compare(slot) }
                }
            };
            ShaderBinding::merge(&mut reads, read);
        };
        let mut unused = Vec::new();
        let mut uniforms = None;
        for buffer in key.buffers() {
            let (kind, binding) = layout::buffer_binding(&buffer)
                .ok_or_else(|| GpuError::invalid(format!("{name}: no binding for {}", buffer.name)))?;
            bind(kind, binding, layout::Resource::Buffer(buffer.id), buffer.min_size() as u64);
        }
        let mut vertex_texture_slots = 0u8;
        for (slot, texture) in key.textures() {
            if texture.stages.vertex() {
                vertex_texture_slots |= 1u8 << slot.index();
            }
            bind(
                DescriptorSetType::DrawableImage,
                layout::image_texture_binding(slot),
                layout::Resource::Texture(slot),
                0,
            );
            if texture.sampled() {
                bind(
                    DescriptorSetType::DrawableImage,
                    layout::image_sampler_binding(slot),
                    layout::Resource::Sampler(slot),
                    0,
                );
            }
        }
        if mln_gfx::shaders::spirv::specializes_paint(key) {
            uniforms = Some(key.uniform_mask());
            for (location, _, attribute) in program.locations() {
                if key.includes(attribute.variants) && !key.reads(attribute) {
                    unused.push((location as u32, vk_state::format(attribute.format)));
                }
            }
        }
        let create = |words: &[u32]| {
            let info = vk::ShaderModuleCreateInfo::default().code(words);
            // SAFETY: the pack contains validated SPIR-V for this program and stage.
            unsafe { self.vk().create_shader_module(&info, None) }.map_err(vk_error(name))
        };
        let vertex = create(&stages.vertex)?;
        let fragment = create(&stages.fragment).inspect_err(|_| {
            // SAFETY: no pipeline uses this module yet.
            unsafe { self.vk().destroy_shader_module(vertex, None) };
        })?;
        for set in &mut bindings {
            set.sort_unstable_by_key(|&(binding, _)| binding);
        }
        self.device.set_debug_name(vertex, &format!("{name}.vert"));
        self.device.set_debug_name(fragment, &format!("{name}.frag"));
        Ok(Shader { program, vertex, fragment, bindings, reads, vertex_texture_slots, uniforms, unused })
    }

    /// The render pass of `key`, made on first use.
    pub(super) fn render_pass(&mut self, key: RenderPassKey) -> Result<vk::RenderPass, GpuError> {
        if let Some(&render_pass) = self.render_passes.get(&key) {
            return Ok(render_pass);
        }
        let samples = vk_sample_count(key.sample_count);
        let load_op = |load| if load { vk::AttachmentLoadOp::LOAD } else { vk::AttachmentLoadOp::CLEAR };
        let store_op = |store| if store { vk::AttachmentStoreOp::STORE } else { vk::AttachmentStoreOp::DONT_CARE };
        let mut attachments = Vec::with_capacity(3);
        let mut color_ref = Vec::with_capacity(1);
        let mut resolve_ref = Vec::with_capacity(1);
        let mut depth_ref = None;
        if let Some(color) = key.color {
            color_ref.push(
                vk::AttachmentReference::default()
                    .attachment(attachments.len() as u32)
                    .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            );
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(color.format)
                    .samples(samples)
                    .load_op(load_op(color.load))
                    .store_op(store_op(color.store))
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(if color.load { color.layout } else { vk::ImageLayout::UNDEFINED })
                    .final_layout(color.layout),
            );
        }
        if let Some(depth) = key.depth_stencil {
            depth_ref = Some(
                vk::AttachmentReference::default()
                    .attachment(attachments.len() as u32)
                    .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            );
            let loads = depth.load || depth.stencil_load;
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(depth.format)
                    .samples(samples)
                    .load_op(load_op(depth.load))
                    .store_op(store_op(depth.store))
                    .stencil_load_op(load_op(depth.stencil_load))
                    .stencil_store_op(store_op(depth.stencil_store))
                    .initial_layout(if loads { depth.layout } else { vk::ImageLayout::UNDEFINED })
                    .final_layout(depth.layout),
            );
        }
        if key.color.is_some()
            && let Some(resolve) = key.resolve
        {
            resolve_ref.push(
                vk::AttachmentReference::default()
                    .attachment(attachments.len() as u32)
                    .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            );
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(resolve.format)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(resolve.layout),
            );
        }
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref);
        if !resolve_ref.is_empty() {
            subpass = subpass.resolve_attachments(&resolve_ref);
        }
        if let Some(depth_ref) = &depth_ref {
            subpass = subpass.depth_stencil_attachment(depth_ref);
        }
        // Each pass synchronizes attachment writes with later fragment
        // sampling, attachment accesses, and transfers, while keeping
        // `VERTEX_SHADER` out of the external dependencies so mobile TBDR GPUs
        // can overlap the next pass's vertex/binning work with this pass's
        // fragment work. Render targets read in a vertex stage (such as
        // terrain `ground_depth`) get targeted `VERTEX_SHADER` barriers before
        // passes that read or overwrite them (`VulkanGpu::begin_pass`).
        let attachment_stages = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
        let attachment_writes =
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
        let attachment_access =
            attachment_writes | vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ;
        let fragment = vk::PipelineStageFlags::FRAGMENT_SHADER;
        let dependencies = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(attachment_stages | fragment | vk::PipelineStageFlags::TRANSFER)
                .dst_stage_mask(attachment_stages | fragment)
                .src_access_mask(attachment_writes | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(attachment_access | vk::AccessFlags::SHADER_READ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(attachment_stages)
                .dst_stage_mask(attachment_stages | fragment | vk::PipelineStageFlags::TRANSFER)
                .src_access_mask(attachment_writes)
                .dst_access_mask(attachment_access | vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ),
        ];
        let subpasses = [subpass];
        let create_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        // SAFETY: the create info points at live state.
        let render_pass =
            unsafe { self.vk().create_render_pass(&create_info, None) }.map_err(vk_error("creating a render pass"))?;
        self.render_passes.insert(key, render_pass);
        Ok(render_pass)
    }

    /// A render pass that pipelines drawing into `targets` are made for:
    /// any pass with attachments of these formats can use them.
    pub(super) fn compatible_render_pass(&mut self, targets: TargetFormats) -> Result<vk::RenderPass, GpuError> {
        let color = targets.color.map(|format| AttachmentKey {
            format: self.vk_format(format),
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            load: false,
            stencil_load: false,
            store: true,
            stencil_store: false,
        });
        let depth_stencil = targets.depth_stencil.map(|format| AttachmentKey {
            format: self.vk_format(format),
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            load: false,
            stencil_load: false,
            store: true,
            stencil_store: true,
        });
        self.render_pass(RenderPassKey { sample_count: targets.sample_count, color, resolve: None, depth_stencil })
    }

    pub(super) fn create_vk_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Result<vk::Pipeline, GpuError> {
        let prepared = (!self.prepared_pipelines.is_empty())
            .then(|| self.prepared_pipelines.remove(&desc.to_key()).and_then(Prepared::take))
            .flatten();
        // A build that failed fails again here, as without the job.
        let pipeline = if let Some(Ok(pipeline)) = prepared {
            pipeline
        } else {
            let inputs = self.pipeline_inputs(desc)?;
            build_pipeline(self.vk(), self.pipeline_cache, self.pipeline_layout, &inputs)?
        };
        let name = self.shaders.get(desc.shader).map_or("", |shader| shader.program.name);
        self.device.shared.mark_pipeline_cache_dirty();
        self.device.set_debug_name(pipeline, &format!("{name}_pipeline"));
        Ok(pipeline)
    }

    /// What the pipeline of `desc` is built of, which a job can take to
    /// another thread: its vertex input, its state, its shader's modules
    /// and the render pass its targets are compatible with.
    pub(super) fn pipeline_inputs(&mut self, desc: &PipelineDesc<'_>) -> Result<PipelineInputs, GpuError> {
        // Vulkan has no line loops; a strip would leave the loop open.
        if desc.state.primitive == DrawModeType::LineLoop {
            return Err(GpuError::unsupported(format!("{:?} primitives", desc.state.primitive)));
        }
        if !matches!(desc.targets.sample_count, 1 | 2 | 4 | 8 | 16) {
            return Err(GpuError::invalid(format!("invalid sample count {}", desc.targets.sample_count)));
        }
        if !self.caps.sample_counts.contains(desc.targets.sample_count) {
            return Err(GpuError::unsupported(format!("sample count {} not supported", desc.targets.sample_count)));
        }
        let shader = self.shaders.get(desc.shader).ok_or_else(|| GpuError::unknown_id("shader"))?;
        let mut input_bindings = Vec::with_capacity(desc.vertex_buffers.len());
        let mut input_attributes = Vec::new();
        for (slot, layout) in desc.vertex_buffers.iter().enumerate() {
            input_bindings.push(
                vk::VertexInputBindingDescription::default().binding(slot as u32).stride(layout.stride).input_rate(
                    match layout.step {
                        VertexStep::Vertex => vk::VertexInputRate::VERTEX,
                        VertexStep::Instance => vk::VertexInputRate::INSTANCE,
                    },
                ),
            );
            for attribute in &layout.attributes {
                input_attributes.push(
                    vk::VertexInputAttributeDescription::default()
                        .location(shader.location(layout.step, attribute.location)?)
                        .binding(slot as u32)
                        .format(vk_state::format(attribute.format))
                        .offset(attribute.offset),
                );
            }
        }
        // Vulkan requires a binding for each input declared in SPIR-V,
        // including those whose uses specialize away.
        if !shader.unused.is_empty() {
            let slot = input_bindings.len() as u32;
            input_bindings.push(vk::VertexInputBindingDescription::default().binding(slot));
            for &(location, format) in &shader.unused {
                if !input_attributes.iter().any(|a| a.location == location) {
                    input_attributes.push(
                        vk::VertexInputAttributeDescription::default().location(location).binding(slot).format(format),
                    );
                }
            }
        }
        let uniforms = shader.uniforms;
        let (name, vertex, fragment) = (shader.program.name, shader.vertex, shader.fragment);
        let render_pass = self.compatible_render_pass(desc.targets)?;
        Ok(PipelineInputs {
            name,
            input_bindings,
            input_attributes,
            state: desc.state,
            samples: vk_sample_count(desc.targets.sample_count),
            has_color: desc.targets.color.is_some(),
            has_depth_stencil: desc.targets.depth_stencil.is_some(),
            dynamic_line_width: self.line_widths.is_some(),
            uniforms,
            vertex,
            fragment,
            render_pass,
        })
    }

    /// The framebuffer of `render_pass` over the attachments, made on first
    /// use.
    pub(super) fn framebuffer(
        &mut self,
        render_pass: vk::RenderPass,
        color: Option<TextureId>,
        resolve: Option<TextureId>,
        depth_stencil: Option<TextureId>,
        size: Size,
    ) -> Result<vk::Framebuffer, GpuError> {
        let key = FramebufferKey { render_pass, color, resolve, depth_stencil };
        if let Some(&framebuffer) = self.framebuffers.get(&key) {
            return Ok(framebuffer);
        }
        let views: Vec<vk::ImageView> = [color, depth_stencil, resolve]
            .into_iter()
            .flatten()
            .map(|id| self.textures.get(id).map(|texture| texture.image.level_view()))
            .collect::<Option<_>>()
            .ok_or_else(|| GpuError::unknown_id("texture"))?;
        let create_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&views)
            .width(size.width)
            .height(size.height)
            .layers(1);
        // SAFETY: the views are of live images of the pass's formats and of
        // at least `size`.
        let framebuffer =
            unsafe { self.vk().create_framebuffer(&create_info, None) }.map_err(vk_error("creating a framebuffer"))?;
        self.framebuffers.insert(key, framebuffer);
        Ok(framebuffer)
    }

    /// Begins the render pass of `pass`, which the shared validation
    /// passed, in `command_buffer`, and returns it and its attachments'
    /// extent.
    pub(super) fn begin_render_pass(
        &mut self,
        command_buffer: vk::CommandBuffer,
        pass: &PassDesc<'_>,
    ) -> Result<(vk::RenderPass, vk::Extent2D), GpuError> {
        let lookup = |id| self.textures.get(id).ok_or_else(|| GpuError::unknown_id("texture"));
        let mut size = None;
        let mut sample_count = 1;
        let mut key = RenderPassKey { sample_count: 1, color: None, resolve: None, depth_stencil: None };
        let mut clear_values = Vec::with_capacity(2);
        if let Some(attachment) = pass.color {
            let texture = lookup(attachment.texture)?;
            size = Some(texture.size);
            sample_count = texture.sample_count;
            key.color = Some(AttachmentKey {
                format: texture.vk_format,
                layout: texture.layout,
                load: attachment.load == LoadOp::Load,
                stencil_load: false,
                store: attachment.store == StoreOp::Store,
                stencil_store: false,
            });
            clear_values.push(match attachment.load {
                LoadOp::Clear(color) => clear_color(color),
                LoadOp::Load => vk::ClearValue::default(),
            });
            if let Some(resolve_id) = attachment.resolve_target {
                let resolve = lookup(resolve_id)?;
                key.resolve = Some(ResolveKey { format: resolve.vk_format, layout: resolve.layout });
            }
        }
        if let Some(attachment) = pass.depth_stencil {
            let texture = lookup(attachment.texture)?;
            size = Some(texture.size);
            sample_count = texture.sample_count;
            key.depth_stencil = Some(AttachmentKey {
                format: texture.vk_format,
                layout: texture.layout,
                load: attachment.depth == LoadOp::Load,
                stencil_load: texture.format.has_stencil() && attachment.stencil == LoadOp::Load,
                store: attachment.depth_store == StoreOp::Store,
                stencil_store: texture.format.has_stencil() && attachment.stencil_store == StoreOp::Store,
            });
            let depth = match attachment.depth {
                LoadOp::Clear(depth) => depth,
                LoadOp::Load => 0.0,
            };
            let stencil = match attachment.stencil {
                LoadOp::Clear(stencil) => stencil,
                LoadOp::Load => 0,
            };
            clear_values.push(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil } });
        }
        key.sample_count = sample_count;
        let size = size.ok_or_else(|| GpuError::invalid(format!("{}: a pass without attachments", pass.label)))?;
        let render_pass = self.render_pass(key)?;
        let framebuffer = self.framebuffer(
            render_pass,
            pass.color.map(|attachment| attachment.texture),
            pass.color.and_then(|attachment| attachment.resolve_target),
            pass.depth_stencil.map(|attachment| attachment.texture),
            size,
        )?;

        let extent = vk::Extent2D { width: size.width, height: size.height };
        let full = vk::Rect2D { offset: vk::Offset2D::default(), extent };
        let begin_info = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(full)
            .clear_values(&clear_values);
        let device = self.device.shared.device();
        // On a tiled GPU a timestamp inside the pass can miss most of the rendering work.
        #[cfg(feature = "bench")]
        if let Some(timer) = &mut self.timer {
            timer.begin(device, command_buffer);
        }
        self.device.begin_debug_label(command_buffer, pass.label, [0.0, 0.0, 0.0, 0.0]);
        // SAFETY: the command buffer is recording outside a render pass, and
        // the framebuffer is of the render pass.
        unsafe { device.cmd_begin_render_pass(command_buffer, &begin_info, vk::SubpassContents::INLINE) };
        Ok((render_pass, extent))
    }
}

/// What a pipeline is built of ([`VulkanGpu::pipeline_inputs`]).
pub(super) struct PipelineInputs {
    name: &'static str,
    input_bindings: Vec<vk::VertexInputBindingDescription>,
    input_attributes: Vec<vk::VertexInputAttributeDescription>,
    state: FixedState,
    samples: vk::SampleCountFlags,
    has_color: bool,
    has_depth_stencil: bool,
    /// Whether draws set the line width.
    dynamic_line_width: bool,
    uniforms: Option<u32>,
    vertex: vk::ShaderModule,
    fragment: vk::ShaderModule,
    render_pass: vk::RenderPass,
}

/// Builds the pipeline of `inputs` on `device` with `layout`, through
/// `cache`, which any thread may do.
pub(super) fn build_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    inputs: &PipelineInputs,
) -> Result<vk::Pipeline, GpuError> {
    let state = &inputs.state;
    let name = inputs.name;
    let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&inputs.input_bindings)
        .vertex_attribute_descriptions(&inputs.input_attributes);
    let input_assembly_state =
        vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk_state::primitive_topology(state.primitive));
    let viewport_state = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);

    let raster_state = vk::PipelineRasterizationStateCreateInfo::default()
        .cull_mode(if state.cull.enabled { vk_state::cull_mode(state.cull.side) } else { vk::CullModeFlags::NONE })
        .front_face(vk_state::front_face(state.cull.winding))
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0);
    let multisample_state = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(inputs.samples);

    let has_depth_stencil = inputs.has_depth_stencil;
    let stencil = &state.stencil;
    let stencil_op = vk::StencilOpState::default()
        .compare_op(vk_state::compare_op(stencil.test.func()))
        .compare_mask(stencil.test.masked().unwrap_or(0xFF))
        .write_mask(stencil.write_mask)
        .pass_op(vk_state::stencil_op(stencil.pass))
        .fail_op(vk_state::stencil_op(stencil.fail))
        .depth_fail_op(vk_state::stencil_op(stencil.depth_fail));
    let depth = &state.depth;
    // Vulkan writes depth only where it tests it.
    let depth_test = has_depth_stencil && (depth.write || depth.compare != CompareFunction::Always);
    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_test)
        .depth_write_enable(has_depth_stencil && depth.write)
        .depth_compare_op(vk_state::compare_op(depth.compare))
        .stencil_test_enable(has_depth_stencil && !stencil.is_disabled())
        .front(stencil_op)
        .back(stencil_op)
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0);

    let blend = state.blend;
    let mask = state.color_mask;
    let mut color_mask = vk::ColorComponentFlags::empty();
    for (enabled, bit) in [
        (mask.r, vk::ColorComponentFlags::R),
        (mask.g, vk::ColorComponentFlags::G),
        (mask.b, vk::ColorComponentFlags::B),
        (mask.a, vk::ColorComponentFlags::A),
    ] {
        if enabled {
            color_mask |= bit;
        }
    }
    let blend_op = vk_state::blend_op(blend.equation());
    let src_factor = vk_state::blend_factor(blend.src_factor());
    let dst_factor = vk_state::blend_factor(blend.dst_factor());
    let color_blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(!matches!(blend, BlendFunction::Replace))
        .color_blend_op(blend_op)
        .src_color_blend_factor(src_factor)
        .dst_color_blend_factor(dst_factor)
        .alpha_blend_op(blend_op)
        .src_alpha_blend_factor(src_factor)
        .dst_alpha_blend_factor(dst_factor)
        .color_write_mask(color_mask)];
    // A pipeline without a color target blends into no attachment.
    let color_blend_attachments = if inputs.has_color { &color_blend_attachments[..] } else { &[] };
    let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default().attachments(color_blend_attachments);

    // The state that commands set is dynamic in every pipeline, so
    // binding one keeps what was set.
    let dynamic_states = [
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::STENCIL_REFERENCE,
        vk::DynamicState::BLEND_CONSTANTS,
        vk::DynamicState::LINE_WIDTH,
    ];
    let dynamic_states = &dynamic_states[..4 + usize::from(inputs.dynamic_line_width)];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic_states);

    let mut shader_stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(inputs.vertex)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(inputs.fragment)
            .name(c"main"),
    ];
    let entries = [vk::SpecializationMapEntry::default().constant_id(0).size(size_of::<u32>())];
    let specialization;
    if let Some(mask) = &inputs.uniforms {
        specialization = vk::SpecializationInfo::default().map_entries(&entries).data(bytemuck::bytes_of(mask));
        for stage in &mut shader_stages {
            *stage = stage.specialization_info(&specialization);
        }
    }
    let create_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&shader_stages)
        .vertex_input_state(&vertex_input_state)
        .input_assembly_state(&input_assembly_state)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster_state)
        .multisample_state(&multisample_state)
        .depth_stencil_state(&depth_stencil_state)
        .color_blend_state(&color_blend_state)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(inputs.render_pass);
    // SAFETY: the create info points at live state, and the modules, the
    // layout and the render pass are the backend's, which outlive the call.
    let pipeline = unsafe { device.create_graphics_pipelines(cache, &[create_info], None) }
        .map_err(|(_, error)| vk_error(&format!("{name} pipeline"))(error))?[0];
    Ok(pipeline)
}
