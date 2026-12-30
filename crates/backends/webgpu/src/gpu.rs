//! The [`Gpu`] interface directly on the browser's WebGPU API.

use std::any::Any;
use std::rc::{Rc, Weak};

use mln_gfx::color_mode::BlendFunction;
use mln_gfx::gfx_types::{AttributeDataType, DrawModeType};
use mln_gfx::gpu::validation::{
    self, BindingsTags, BufferInfo, GeometryTags, LayoutTags, Lookup, PipelineTags, SamplerInfo, ShaderBinding,
    TextureInfo, no_pass, open_pass,
};
use mln_gfx::gpu::{
    BindingsDesc, BindingsId, BufferDesc, BufferId, BufferRange, BufferUsage, Caps, ClipDepthRange, Draw, DynamicState,
    FixedState, FramebufferOrigin, GeometryDesc, GeometryId, Gpu, GpuError, LoadOp, PageSlot, Pages, PassDesc,
    PassState, PipelineDesc, PipelineId, ReadbackId, ResourceId, SampleCounts, SamplerId, Scissor, ShaderId, ShaderKey,
    SlotMap, StencilClearMethod, StoreOp, TargetFormats, TextureDesc, TextureFormat, TextureId, TextureRegion,
    TextureUsage, VertexBufferLayout, VertexStep, Wait,
};
use mln_gfx::shaders::program::Program;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{
    ColorBlendEquationType, ColorBlendFactorType, CompareFunction, CullFaceSideType, CullFaceWindingType,
    StencilOpType, TextureFilterType, TextureWrapType,
};
use mln_gfx::util_hash::HashMap;
use mln_gfx::webgpu::bundles::{self, BundleCache, BundleDraw, BundleFormats, MIN_BUNDLE_DRAWS};
use mln_gfx::webgpu::declaration::{self, BindingKind, DrawIndex, LayoutEntry};
use mln_gfx::webgpu::{self, mipmaps};
use mln_gfx::{Rgba, Size};
use wasm_bindgen::JsValue;

use super::device::Device;
use super::js::{
    self, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT, Handle, NO_FORMAT, bgl_kind, buffer_usage, cmd,
    shader_stage, texture_usage,
};
use crate::index_table::IndexTable;
use crate::writes::Writes;

/// Shared page size for small-to-medium geometry (vertex/index) buffers
/// (suballocates buffers up to `GEOMETRY_PAGE / 4` = 64 KiB).
const GEOMETRY_PAGE: u32 = 256 << 10;

/// Shared page size for uniform buffers so per-layer uniform slots coalesce.
const UNIFORM_PAGE: u32 = 64 << 10;

/// Shared page size for per-draw storage buffers (`PROJECTION_ID`, drawable
/// blocks) so per-frame uploads coalesce into fewer `queue.writeBuffer` calls.
const STORAGE_PAGE: u32 = 128 << 10;

/// Minimum bind-group table length before pruning dead [`Weak`] entries.
const BIND_GROUPS_GC_MIN: usize = 512;

/// Storage+vertex usage for vertex buffers read as storage buffers.
const VERTEX_USAGES: u32 = buffer_usage::VERTEX | buffer_usage::STORAGE;

/// Storage buffers a vertex stage may read for `Caps::binds_vertex_buffers`.
const VERTEX_STAGE_STORAGE_BUFFERS: u32 = 5;

/// Small uniform/storage buffer alignment within a shared page.
const UNIFORM_ALIGNMENT: u32 = 256;

/// The frame's command encoder outside the map's render pass, for a custom
/// layer's prerender. End every pass begun on the `GPUCommandEncoder`
/// before returning. The map finishes and submits the encoder.
pub struct CustomLayerEncoder {
    pub device: JsValue,
    pub queue: JsValue,
    pub encoder: JsValue,
}

/// The map's render pass at a custom layer's place in the style.
///
/// Set the layer's own pipeline, bind groups, buffers and dynamic state.
/// The map sets its state again on the next draw. Use the `GPURenderPassEncoder`
/// only during the callback and leave it open for the map.
pub struct CustomLayerPass {
    pub device: JsValue,
    pub queue: JsValue,
    pub pass: JsValue,
    pub color_format: TextureFormat,
    /// `None` when the pass has no depth-stencil attachment.
    pub depth_stencil_format: Option<TextureFormat>,
    pub sample_count: u32,
}

pub(crate) fn texture_format_code(format: TextureFormat) -> u8 {
    match format {
        TextureFormat::R8Unorm => 0,
        TextureFormat::R16Float => 1,
        TextureFormat::R32Float => 2,
        TextureFormat::Rgba8Unorm => 3,
        TextureFormat::Rgba8UnormSrgb => 4,
        TextureFormat::Bgra8Unorm => 5,
        TextureFormat::Bgra8UnormSrgb => 6,
        TextureFormat::Rgb10a2Unorm => 7,
        TextureFormat::Rgba16Float => 8,
        TextureFormat::Rgba32Float => 9,
        TextureFormat::Depth16Unorm => 10,
        TextureFormat::Depth32Float => 11,
        TextureFormat::Depth24PlusStencil8 => 12,
        TextureFormat::Depth32FloatStencil8 => 13,
        TextureFormat::Rg8Unorm => 14,
    }
}

pub(crate) fn texture_format_from_code(code: u32) -> Option<TextureFormat> {
    match code {
        0 => Some(TextureFormat::R8Unorm),
        1 => Some(TextureFormat::R16Float),
        2 => Some(TextureFormat::R32Float),
        3 => Some(TextureFormat::Rgba8Unorm),
        4 => Some(TextureFormat::Rgba8UnormSrgb),
        5 => Some(TextureFormat::Bgra8Unorm),
        6 => Some(TextureFormat::Bgra8UnormSrgb),
        7 => Some(TextureFormat::Rgb10a2Unorm),
        8 => Some(TextureFormat::Rgba16Float),
        9 => Some(TextureFormat::Rgba32Float),
        10 => Some(TextureFormat::Depth16Unorm),
        11 => Some(TextureFormat::Depth32Float),
        12 => Some(TextureFormat::Depth24PlusStencil8),
        13 => Some(TextureFormat::Depth32FloatStencil8),
        14 => Some(TextureFormat::Rg8Unorm),
        _ => None,
    }
}

fn compare_code(func: CompareFunction) -> u32 {
    match func {
        CompareFunction::Never => 0,
        CompareFunction::Less => 1,
        CompareFunction::Equal => 2,
        CompareFunction::LessEqual => 3,
        CompareFunction::Greater => 4,
        CompareFunction::NotEqual => 5,
        CompareFunction::GreaterEqual => 6,
        CompareFunction::Always => 7,
    }
}

fn stencil_op_code(op: StencilOpType) -> u32 {
    match op {
        StencilOpType::Zero => 0,
        StencilOpType::Keep => 1,
        StencilOpType::Replace => 2,
        StencilOpType::Increment => 3,
        StencilOpType::Decrement => 4,
        StencilOpType::Invert => 5,
        StencilOpType::IncrementWrap => 6,
        StencilOpType::DecrementWrap => 7,
    }
}

fn blend_equation_code(equation: ColorBlendEquationType) -> u32 {
    match equation {
        ColorBlendEquationType::Add => 0,
        ColorBlendEquationType::Subtract => 1,
        ColorBlendEquationType::ReverseSubtract => 2,
        ColorBlendEquationType::Max => 3,
    }
}

fn blend_factor_code(factor: ColorBlendFactorType) -> u32 {
    match factor {
        ColorBlendFactorType::Zero => 0,
        ColorBlendFactorType::One => 1,
        ColorBlendFactorType::SrcColor => 2,
        ColorBlendFactorType::OneMinusSrcColor => 3,
        ColorBlendFactorType::SrcAlpha => 4,
        ColorBlendFactorType::OneMinusSrcAlpha => 5,
        ColorBlendFactorType::DstAlpha => 6,
        ColorBlendFactorType::OneMinusDstAlpha => 7,
        ColorBlendFactorType::DstColor => 8,
        ColorBlendFactorType::OneMinusDstColor => 9,
        ColorBlendFactorType::SrcAlphaSaturate => 10,
        ColorBlendFactorType::ConstantColor => 11,
        ColorBlendFactorType::OneMinusConstantColor => 12,
        ColorBlendFactorType::ConstantAlpha => 13,
        ColorBlendFactorType::OneMinusConstantAlpha => 14,
    }
}

fn vertex_format_code(kind: AttributeDataType) -> Option<u32> {
    Some(match kind {
        AttributeDataType::Byte => 0,
        AttributeDataType::Byte2 => 1,
        AttributeDataType::Byte4 => 2,
        AttributeDataType::UByte => 3,
        AttributeDataType::UByte2 => 4,
        AttributeDataType::UByte4 => 5,
        AttributeDataType::UByte4Normalized => 6,
        AttributeDataType::Short => 7,
        AttributeDataType::Short2 => 8,
        AttributeDataType::Short4 => 9,
        AttributeDataType::UShort => 10,
        AttributeDataType::UShort2 => 11,
        AttributeDataType::UShort4 => 12,
        AttributeDataType::Int => 13,
        AttributeDataType::Int2 => 14,
        AttributeDataType::Int3 => 15,
        AttributeDataType::Int4 => 16,
        AttributeDataType::UInt => 17,
        AttributeDataType::UInt2 => 18,
        AttributeDataType::UInt3 => 19,
        AttributeDataType::UInt4 => 20,
        AttributeDataType::Float => 21,
        AttributeDataType::Float2 => 22,
        AttributeDataType::Float3 => 23,
        AttributeDataType::Float4 => 24,
        AttributeDataType::Byte3
        | AttributeDataType::UByte3
        | AttributeDataType::Short3
        | AttributeDataType::UShort3 => {
            return None;
        }
    })
}

fn topology_code(mode: DrawModeType) -> Option<u32> {
    Some(match mode {
        DrawModeType::Points => 0,
        DrawModeType::Lines => 1,
        DrawModeType::LineStrip => 2,
        DrawModeType::TriangleStrip => 3,
        DrawModeType::Triangles => 4,
        DrawModeType::LineLoop | DrawModeType::TriangleFan => return None,
    })
}

fn pack_layout_words(entries: &[LayoutEntry]) -> Vec<u32> {
    use mln_gfx::shaders::program::Stages;
    let mut words = Vec::with_capacity(entries.len() * 3);
    for entry in entries {
        let visibility = match entry.visibility {
            Stages::Vertex => shader_stage::VERTEX,
            Stages::Fragment => shader_stage::FRAGMENT,
            Stages::Both => shader_stage::VERTEX | shader_stage::FRAGMENT,
        };
        let kind = match entry.kind {
            BindingKind::Uniform => bgl_kind::UNIFORM,
            BindingKind::Storage => bgl_kind::READ_ONLY_STORAGE,
            BindingKind::Filtering => bgl_kind::SAMPLER_FILTERING,
            BindingKind::NonFiltering => bgl_kind::SAMPLER_NON_FILTERING,
            BindingKind::Comparison => bgl_kind::COMPARISON,
            BindingKind::Depth => bgl_kind::DEPTH,
            BindingKind::Float { filterable: true } => bgl_kind::TEXTURE_FLOAT,
            BindingKind::Float { filterable: false } => bgl_kind::TEXTURE_UNFILTERABLE_FLOAT,
        };
        words.extend([entry.binding, visibility, kind]);
    }
    words
}

fn cached_layout(
    device: u32,
    cache: &mut HashMap<Vec<u32>, Rc<Handle>>,
    entries: &[LayoutEntry],
) -> Option<Rc<Handle>> {
    if entries.is_empty() {
        return None;
    }
    let words = pack_layout_words(entries);
    if let Some(existing) = cache.get(&words) {
        return Some(Rc::clone(existing));
    }
    let handle = Rc::new(Handle::new(js::create_bind_group_layout(device, &words)));
    cache.insert(words, Rc::clone(&handle));
    Some(handle)
}

fn pipeline_uses_stencil_ref(desc: &PipelineDesc<'_>) -> bool {
    let has_stencil = desc.targets.depth_stencil.is_some_and(TextureFormat::has_stencil);
    if !has_stencil || desc.state.stencil.is_disabled() {
        return false;
    }
    let stencil = desc.state.stencil;
    let test_reads_ref = !matches!(stencil.test.func(), CompareFunction::Always | CompareFunction::Never);
    let op_writes_ref = matches!(stencil.fail, StencilOpType::Replace)
        || matches!(stencil.depth_fail, StencilOpType::Replace)
        || matches!(stencil.pass, StencilOpType::Replace);
    test_reads_ref || op_writes_ref
}

fn factor_uses_blend_constant(factor: ColorBlendFactorType) -> bool {
    matches!(
        factor,
        ColorBlendFactorType::ConstantColor
            | ColorBlendFactorType::OneMinusConstantColor
            | ColorBlendFactorType::ConstantAlpha
            | ColorBlendFactorType::OneMinusConstantAlpha
    )
}

fn pipeline_uses_blend_constant(desc: &PipelineDesc<'_>) -> bool {
    let blend = desc.state.blend;
    blend != BlendFunction::Replace
        && (factor_uses_blend_constant(blend.src_factor()) || factor_uses_blend_constant(blend.dst_factor()))
}

#[derive(Clone, Copy)]
enum PageKind {
    Uniform,
    Storage,
    Geometry,
}

struct Buffer {
    buffer: u32,
    usage: BufferUsage,
    offset: u64,
    size: u64,
    written: Option<u64>,
    slot: Option<(PageKind, PageSlot)>,
}

struct Texture {
    texture: u32,
    owned: bool,
    transient: bool,
    format: Option<TextureFormat>,
    size: Size,
    usage: TextureUsage,
    sample_count: u8,
    compute_mips: bool,
    view: u32,
    mip_count: u32,
    attachment: Option<Handle>,
    chain: Option<Handle>,
}

impl Texture {
    fn attachment(&self) -> u32 {
        self.attachment.as_ref().map_or(self.view, Handle::id)
    }

    fn info(&self) -> TextureInfo {
        TextureInfo { format: self.format, size: self.size, usage: self.usage, sample_count: self.sample_count }
    }
}

fn promote_transient(device_id: u32, tex: &mut Texture, format: TextureFormat, deferred_destroy: &mut Vec<u32>) {
    deferred_destroy.push(tex.texture);
    js::free(tex.view);
    tex.texture = js::create_texture(
        device_id,
        tex.size.width,
        tex.size.height,
        1,
        tex.sample_count,
        texture_format_code(format),
        texture_usage::RENDER_ATTACHMENT,
    );
    tex.view = js::create_texture_view(tex.texture, 0, 0);
    tex.transient = false;
}

fn emit(buf: &mut Vec<u32>, words: &[u32]) {
    buf.extend_from_slice(words);
}

struct Shader {
    program: &'static Program,
    vs: Handle,
    fs: Handle,
    buffers: Option<Rc<Handle>>,
    textures: Option<Rc<Handle>>,
    buffer_count: usize,
    index: DrawIndex,
    pipeline_layout: Handle,
    reads: Vec<ShaderBinding>,
}

impl Shader {
    fn location(&self, step: VertexStep, location: u32) -> Option<u32> {
        match self.program.attribute_at(location as usize) {
            Some((at, _)) if at == step => Some(location),
            _ => None,
        }
    }
}

struct Pipeline {
    pipeline: Handle,
    tags: PipelineTags,
    uses_stencil_ref: bool,
    uses_blend_constant: bool,
}

struct BindGroup {
    slot: u32,
    group: Rc<Handle>,
}

struct Bindings {
    groups: Vec<BindGroup>,
    layouts: [u32; 2],
    index: DrawIndex,
    tags: BindingsTags,
}

struct Geometry {
    /// `(buffer_handle, offset, size)` for each vertex buffer slot.
    vertex_buffers: Vec<(u32, u32, u32)>,
    index_buffer: u32,
    /// First u16 in the page. Adjacent slices share one index binding.
    first_index: u32,
    tags: GeometryTags,
}

struct Readback {
    buffer: u32,
    buffer_size: u64,
    padded_bytes_per_row: usize,
    bytes_per_row: usize,
    rows: usize,
    state: u32,
}

#[derive(Default)]
struct BoundResources {
    vertex_buffers: Vec<(u32, u32, u32)>,
    index_buffer: Option<u32>,
    groups: [Option<Rc<Handle>>; 2],
    layouts: [u32; 2],
}

impl BoundResources {
    fn clear(&mut self) {
        self.vertex_buffers.clear();
        self.index_buffer = None;
        self.groups = [None, None];
        self.layouts = [0; 2];
    }
}

#[derive(Clone, Copy)]
struct PendingDynamic {
    depth_range: (f32, f32),
    scissor: Scissor,
    stencil_reference: Option<u8>,
    blend_constant: Option<Rgba>,
}

struct OpenPass {
    pass: u32,
    state: PassState,
    color_format: Option<TextureFormat>,
    depth_stencil_format: Option<TextureFormat>,
    sample_count: u8,
    bound: BoundResources,
    pending_dynamic: Option<PendingDynamic>,
    max_index: Option<u32>,
}

impl OpenPass {
    fn forget_state(&mut self) {
        self.state.forget();
        self.bound.clear();
    }

    fn forget_bundle_state(&mut self) {
        self.state.pipeline = None;
        self.state.bindings = None;
        self.state.global_index = None;
        self.state.geometry = None;
        self.bound.clear();
    }
}

/// A [`Gpu`] directly on the browser's WebGPU API.
pub struct WebGpu {
    device: Device,
    caps: Caps,
    index_table: Option<IndexTable>,
    buffers: SlotMap<BufferId, Buffer>,
    uniform_pages: Pages<u32>,
    storage_pages: Pages<u32>,
    geometry_pages: Pages<u32>,
    storage_alignment: u64,
    writes: Writes,
    textures: SlotMap<TextureId, Texture>,
    samplers: SlotMap<SamplerId, (Handle, bool)>,
    shaders: SlotMap<ShaderId, Shader>,
    bind_group_layouts: HashMap<Vec<u32>, Rc<Handle>>,
    bind_groups: HashMap<Box<[u32]>, Weak<Handle>>,
    bind_groups_gc_threshold: usize,
    layout_tags: LayoutTags,
    pipelines: SlotMap<PipelineId, Pipeline>,
    bindings: SlotMap<BindingsId, Bindings>,
    geometries: SlotMap<GeometryId, Geometry>,
    dependents: validation::Dependents,
    readbacks: SlotMap<ReadbackId, Readback>,
    mip_pipelines: [Option<Handle>; TextureFormat::ALL.len()],
    spare_readback: Option<(u32, u64)>,
    encoder: Option<u32>,
    image_sources: Vec<mln_gfx::gpu::GpuImage>,
    pass: Option<OpenPass>,
    pending_draws: Vec<BundleDraw>,
    cmd_buf: Vec<u32>,
    bundle_buf: Vec<u32>,
    bundles: BundleCache<(TextureFormat, u8), Rc<Handle>>,
    // The LRU may evict a bundle before the pass reaches JavaScript.
    recorded: Vec<Rc<Handle>>,
    /// Owned `GPUBuffer` / `GPUTexture` handles whose `.destroy()` is deferred
    /// until the next `queue.submit` completes recording.
    deferred_destroy: Vec<u32>,
}

impl WebGpu {
    #[must_use]
    pub fn new(device: &Device) -> WebGpu {
        let limits = device.limits();
        let caps = Caps {
            buffer_offset_alignment: limits
                .min_uniform_buffer_offset_alignment
                .max(limits.min_storage_buffer_offset_alignment),
            max_texture_size: limits.max_texture_dimension_2d,
            half_float_render_targets: true,
            clip_depth: ClipDepthRange::ZeroToOne,
            framebuffer_origin: FramebufferOrigin::TopLeft,
            stencil_clear: StencilClearMethod::Draw,
            cpu_rasterizer: limits.is_fallback_adapter,
            max_line_width: 1.0,
            binds_vertex_buffers: limits.max_storage_buffers_per_shader_stage >= VERTEX_STAGE_STORAGE_BUFFERS,
            shader_tile_clip: true,
            sample_counts: SampleCounts::ONE.with(4),
        };
        WebGpu {
            index_table: (!device.limits().immediates).then(|| IndexTable::new(device)),
            device: device.clone(),
            caps,
            buffers: SlotMap::with_key(),
            uniform_pages: Pages::new(UNIFORM_PAGE as usize),
            storage_pages: Pages::new(STORAGE_PAGE as usize),
            geometry_pages: Pages::new(GEOMETRY_PAGE as usize),
            storage_alignment: u64::from(limits.min_storage_buffer_offset_alignment).max(COPY_BUFFER_ALIGNMENT),
            writes: Writes::default(),
            textures: SlotMap::with_key(),
            samplers: SlotMap::with_key(),
            shaders: SlotMap::with_key(),
            bind_group_layouts: HashMap::default(),
            bind_groups: HashMap::default(),
            bind_groups_gc_threshold: BIND_GROUPS_GC_MIN,
            layout_tags: LayoutTags::default(),
            pipelines: SlotMap::with_key(),
            bindings: SlotMap::with_key(),
            geometries: SlotMap::with_key(),
            dependents: validation::Dependents::default(),
            readbacks: SlotMap::with_key(),
            mip_pipelines: std::array::from_fn(|_| None),
            spare_readback: None,
            encoder: None,
            image_sources: Vec::new(),
            pass: None,
            pending_draws: Vec::new(),
            cmd_buf: Vec::new(),
            bundle_buf: Vec::new(),
            bundles: BundleCache::default(),
            recorded: Vec::new(),
            deferred_destroy: Vec::new(),
        }
    }

    /// The device shared with this renderer.
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Imports an externally owned browser `GPUTexture` handle (such as a
    /// canvas swapchain texture or surface depth texture).
    pub(crate) fn import_texture_handle(
        &mut self,
        texture: u32,
        size: Size,
        format: Option<TextureFormat>,
        usage: TextureUsage,
    ) -> TextureId {
        let view = js::create_texture_view(texture, 0, 0);
        self.textures.insert(Texture {
            texture,
            owned: false,
            transient: false,
            format,
            size,
            usage,
            sample_count: 1,
            compute_mips: false,
            view,
            mip_count: 0,
            attachment: None,
            chain: None,
        })
    }

    pub(crate) fn texture_view(&self, id: TextureId) -> Option<JsValue> {
        self.textures.get(id).map(|texture| js::get_handle(texture.view))
    }

    fn release(&mut self) {
        for pages in [&mut self.uniform_pages, &mut self.storage_pages, &mut self.geometry_pages] {
            pages.release_with(0, true, |buffer| self.deferred_destroy.push(buffer));
        }
        if !self.deferred_destroy.is_empty() {
            js::retire(&self.deferred_destroy);
            self.deferred_destroy.clear();
        }
    }

    fn take_error(&self) -> Result<(), GpuError> {
        if let Some(error) = self.device.take_error() {
            return Err(GpuError::Invalid(error));
        }
        Ok(())
    }

    fn flush_pass(&mut self) -> Result<(), GpuError> {
        if self.pass.is_some() {
            self.flush_pending_draws()?;
            if let Some(open) = self.pass.as_ref()
                && !self.cmd_buf.is_empty()
            {
                js::exec_cmds(open.pass, &self.cmd_buf);
                self.cmd_buf.clear();
                self.recorded.clear();
            }
        }
        Ok(())
    }

    fn submit(&mut self) {
        self.writes.flush(self.device.queue_id());
        if let Some(enc) = self.encoder.take() {
            js::submit(self.device.queue_id(), enc);
        }
        self.writes.submitted();
        // Later writes on this queue now follow every copy of these images.
        self.image_sources.clear();
        self.release();
    }

    fn info(&self) -> (impl Fn(BufferId) -> Option<BufferInfo> + '_, impl Fn(TextureId) -> Option<TextureInfo> + '_) {
        let buffer =
            |id| self.buffers.get(id).map(|buffer: &Buffer| BufferInfo { usage: buffer.usage, size: buffer.size });
        let texture = |id| self.textures.get(id).map(Texture::info);
        (buffer, texture)
    }

    fn flush_pending_draws(&mut self) -> Result<(), GpuError> {
        if self.pending_draws.is_empty() {
            return Ok(());
        }
        let WebGpu {
            device,
            index_table,
            pipelines,
            bindings,
            geometries,
            bundles,
            pending_draws,
            cmd_buf,
            bundle_buf,
            pass,
            deferred_destroy,
            recorded,
            ..
        } = self;
        let Some(open) = pass.as_mut() else {
            pending_draws.clear();
            return Ok(());
        };
        if let Some(pending) = open.pending_dynamic.take() {
            let prev = open.state.dynamic();
            let stencil_reference =
                pending.stencil_reference.or_else(|| prev.map(|d| d.stencil_reference)).unwrap_or(0);
            let blend_constant = pending
                .blend_constant
                .or_else(|| prev.map(|d| d.blend_constant))
                .unwrap_or_else(|| Rgba::new(0.0, 0.0, 0.0, 0.0));
            let dynamic = DynamicState {
                depth_range: pending.depth_range,
                scissor: pending.scissor,
                stencil_reference,
                blend_constant,
                line_width: 1.0,
            };
            let changes = open.state.update_dynamic(dynamic);
            if let Some((min, max)) = changes.depth_range {
                let size = open.state.target.size;
                emit(cmd_buf, &[cmd::SET_VIEWPORT, size.width, size.height, min.to_bits(), max.to_bits()]);
            }
            if let Some(Scissor { x, y, width, height }) = changes.scissor {
                emit(cmd_buf, &[cmd::SET_SCISSOR, x, y, width, height]);
            }
            if let Some(reference) = changes.stencil_reference {
                emit(cmd_buf, &[cmd::SET_STENCIL_REF, u32::from(reference)]);
            }
            if let Some(color) = changes.blend_constant {
                emit(
                    cmd_buf,
                    &[
                        cmd::SET_BLEND_CONSTANT,
                        color.r.to_bits(),
                        color.g.to_bits(),
                        color.b.to_bits(),
                        color.a.to_bits(),
                    ],
                );
            }
        }
        if let (Some(max_index), Some(index_table)) = (open.max_index.take(), index_table.as_mut())
            && !index_table.contains(max_index)
        {
            // A command already in the stream can still name the old group.
            if !cmd_buf.is_empty() {
                js::exec_cmds(open.pass, cmd_buf);
                cmd_buf.clear();
                recorded.clear();
            }
            index_table.reserve(device, max_index, deferred_destroy);
            bundles.clear();
        }

        let mut handled_bundle = false;
        let mut result = Ok(());
        if pending_draws.len() >= MIN_BUNDLE_DRAWS {
            let formats = BundleFormats {
                color: open.color_format.map(|f| (f, open.sample_count)),
                depth_stencil: open.depth_stencil_format.map(|f| (f, open.sample_count)),
            };
            match bundles.lookup(formats, pending_draws) {
                bundles::Lookup::Hit(bundle) => {
                    recorded.push(Rc::clone(bundle));
                    emit(cmd_buf, &[cmd::EXECUTE_BUNDLE, bundle.id()]);
                    open.forget_bundle_state();
                    handled_bundle = true;
                }
                bundles::Lookup::Promote { hash } => {
                    bundle_buf.clear();
                    let mut ids = DrawIds::default();
                    let mut bound = BoundResources::default();
                    result = encode_draw_run(
                        bundle_buf,
                        &mut ids,
                        &mut bound,
                        pending_draws,
                        index_table.as_ref(),
                        pipelines,
                        bindings,
                        geometries,
                    );
                    if result.is_ok() {
                        let color_fmt = open.color_format.map_or(NO_FORMAT, texture_format_code);
                        let depth_fmt = open.depth_stencil_format.map_or(NO_FORMAT, texture_format_code);

                        let bundle_id =
                            js::record_bundle(device.id(), color_fmt, depth_fmt, open.sample_count, bundle_buf);
                        let bundle = bundles.insert(hash, formats, pending_draws, Rc::new(Handle::new(bundle_id)));
                        recorded.push(Rc::clone(bundle));
                        emit(cmd_buf, &[cmd::EXECUTE_BUNDLE, bundle.id()]);
                        open.forget_bundle_state();
                    }
                    handled_bundle = true;
                }
                bundles::Lookup::FirstSight => {}
            }
        }
        if !handled_bundle {
            result = encode_direct_draws(
                cmd_buf,
                open,
                pending_draws,
                index_table.as_ref(),
                pipelines,
                bindings,
                geometries,
            );
        }
        pending_draws.clear();
        result
    }
}

impl Drop for WebGpu {
    fn drop(&mut self) {
        if let Some(open) = &self.pass {
            js::end_pass(open.pass);
        }
        if let Some(enc) = self.encoder {
            js::free(enc);
        }
        for buf in self.buffers.values() {
            if buf.slot.is_none() {
                js::destroy_free(buf.buffer);
            }
        }
        for pages in [&mut self.uniform_pages, &mut self.storage_pages, &mut self.geometry_pages] {
            for buffer in pages.drain_buffers() {
                js::destroy_free(buffer);
            }
        }
        for tex in self.textures.values() {
            js::free(tex.view);
            if tex.owned {
                js::destroy_free(tex.texture);
            } else {
                js::free(tex.texture);
            }
        }
        for rb in self.readbacks.values() {
            js::free(rb.state);
            js::destroy_free(rb.buffer);
        }
        if let Some((buf, _)) = self.spare_readback {
            js::destroy_free(buf);
        }
        js::retire(&self.deferred_destroy);
    }
}

#[derive(Default)]
struct DrawIds {
    pipeline: Option<PipelineId>,
    bindings: Option<BindingsId>,
    global_index: Option<u32>,
    geometry: Option<GeometryId>,
}

#[expect(clippy::too_many_arguments, reason = "disjoint field borrows of WebGpu")]
fn encode_draw_run(
    out: &mut Vec<u32>,
    ids: &mut DrawIds,
    bound: &mut BoundResources,
    draws: &[BundleDraw],
    index_table: Option<&IndexTable>,
    pipelines: &SlotMap<PipelineId, Pipeline>,
    bindings_map: &SlotMap<BindingsId, Bindings>,
    geometries: &SlotMap<GeometryId, Geometry>,
) -> Result<(), GpuError> {
    for draw in draws {
        let pipeline = pipelines.require(draw.pipeline)?;
        let bindings = bindings_map.require(draw.bindings)?;
        let geometry = geometries.require(draw.geometry)?;
        if ids.pipeline != Some(draw.pipeline) {
            ids.pipeline = Some(draw.pipeline);
            emit(out, &[cmd::SET_PIPELINE, pipeline.pipeline.id()]);
        }
        if ids.bindings != Some(draw.bindings) {
            ids.bindings = Some(draw.bindings);
            if bound.layouts[0] != bindings.layouts[0] {
                bound.groups = [None, None];
                bound.layouts = bindings.layouts;
            } else if bound.layouts[1] != bindings.layouts[1] {
                bound.groups[1] = None;
                bound.layouts[1] = bindings.layouts[1];
            }
            for group in &bindings.groups {
                let slot = group.slot as usize;
                let id = group.group.id();
                if bound.groups[slot].as_deref().map(Handle::id) != Some(id) {
                    bound.groups[slot] = Some(Rc::clone(&group.group));
                    emit(out, &[cmd::SET_BIND_GROUP, group.slot, id]);
                }
            }
        }
        match bindings.index {
            DrawIndex::Immediate if ids.global_index != Some(draw.global_index) => {
                emit(out, &[cmd::SET_DRAW_INDEX, draw.global_index]);
                ids.global_index = Some(draw.global_index);
            }
            // Set even where a draw repeats the last one's index, as the
            // ranges of one mesh do. Dynamic offsets last until the next
            // `setBindGroup`, but in the render bundles of Safari versions
            // without the fix below, only until the next draw, and the one
            // after it reads index 0.
            // Spec: https://gpuweb.github.io/gpuweb/#dom-gpubindingcommandsmixin-setbindgroup
            // Fix: https://commits.webkit.org/326480@main
            DrawIndex::Uniform(slot) => {
                let (group, offset) = index_table
                    .and_then(|table| table.get(draw.global_index))
                    .ok_or_else(|| GpuError::Invalid("missing draw index".into()))?;
                emit(out, &[cmd::SET_BIND_GROUP_DYNAMIC, slot, group, offset]);
                if let Some(held) = bound.groups.get_mut(slot as usize) {
                    *held = None;
                }
            }
            _ => {}
        }
        if ids.geometry != Some(draw.geometry) {
            ids.geometry = Some(draw.geometry);
            for (slot, &vb) in geometry.vertex_buffers.iter().enumerate() {
                if bound.vertex_buffers.get(slot) != Some(&vb) {
                    emit(out, &[cmd::SET_VERTEX_BUFFER, slot as u32, vb.0, vb.1, vb.2]);
                    match bound.vertex_buffers.get_mut(slot) {
                        Some(entry) => *entry = vb,
                        None => bound.vertex_buffers.push(vb),
                    }
                }
            }
            if bound.index_buffer != Some(geometry.index_buffer) {
                emit(out, &[cmd::SET_INDEX_BUFFER, geometry.index_buffer]);
                bound.index_buffer = Some(geometry.index_buffer);
            }
        }
        emit(
            out,
            &[
                cmd::DRAW_INDEXED,
                draw.index_count,
                draw.instance_count,
                geometry.first_index.saturating_add(draw.first_index),
                u32::from(draw.base_vertex),
                draw.first_instance,
            ],
        );
    }
    Ok(())
}

fn encode_direct_draws(
    out: &mut Vec<u32>,
    open: &mut OpenPass,
    draws: &[BundleDraw],
    index_table: Option<&IndexTable>,
    pipelines: &SlotMap<PipelineId, Pipeline>,
    bindings_map: &SlotMap<BindingsId, Bindings>,
    geometries: &SlotMap<GeometryId, Geometry>,
) -> Result<(), GpuError> {
    let mut ids = DrawIds {
        pipeline: open.state.pipeline,
        bindings: open.state.bindings,
        global_index: open.state.global_index,
        geometry: open.state.geometry,
    };
    let result =
        encode_draw_run(out, &mut ids, &mut open.bound, draws, index_table, pipelines, bindings_map, geometries);
    open.state.pipeline = ids.pipeline;
    open.state.bindings = ids.bindings;
    open.state.global_index = ids.global_index;
    open.state.geometry = ids.geometry;
    result
}

fn pack_pipeline_cfg(
    shader: &Shader,
    layouts: &[VertexBufferLayout],
    state: &FixedState,
    targets: TargetFormats,
) -> Result<Vec<u32>, GpuError> {
    let topology = topology_code(state.primitive)
        .ok_or_else(|| GpuError::Unsupported(format!("WebGPU topology {:?}", state.primitive)))?;

    let cull = if !state.cull.enabled {
        0u32
    } else if state.cull.side == CullFaceSideType::Front {
        1
    } else {
        2
    };
    let write_mask = u32::from(state.color_mask.r)
        | (u32::from(state.color_mask.g) << 1)
        | (u32::from(state.color_mask.b) << 2)
        | (u32::from(state.color_mask.a) << 3);
    let mut cfg = Vec::with_capacity(21 + layouts.len() * 12);
    cfg.extend([
        u32::from(targets.color.map_or(NO_FORMAT, texture_format_code)),
        u32::from(targets.depth_stencil.map_or(NO_FORMAT, texture_format_code)),
        u32::from(targets.sample_count),
        write_mask,
        u32::from(state.blend != BlendFunction::Replace),
        blend_equation_code(state.blend.equation()),
        blend_factor_code(state.blend.src_factor()),
        blend_factor_code(state.blend.dst_factor()),
        topology,
        u32::from(state.cull.winding != CullFaceWindingType::CounterClockwise),
        cull,
        u32::from(state.depth.write),
        compare_code(state.depth.compare),
        u32::from(!state.stencil.is_disabled()),
        compare_code(state.stencil.test.func()),
        stencil_op_code(state.stencil.fail),
        stencil_op_code(state.stencil.depth_fail),
        stencil_op_code(state.stencil.pass),
        state.stencil.test.masked().unwrap_or(0xff),
        state.stencil.write_mask,
        layouts.len() as u32,
    ]);
    for layout in layouts {
        emit(
            &mut cfg,
            &[layout.stride, u32::from(matches!(layout.step, VertexStep::Instance)), layout.attributes.len() as u32],
        );
        for attr in &layout.attributes {
            let fmt = vertex_format_code(attr.format)
                .ok_or_else(|| GpuError::Unsupported(format!("WebGPU vertex format {:?}", attr.format)))?;
            let location = shader
                .location(layout.step, attr.location)
                .ok_or_else(|| GpuError::Invalid(format!("unknown vertex attribute {}", attr.location)))?;
            emit(&mut cfg, &[fmt, attr.offset, location]);
        }
    }
    Ok(cfg)
}

impl Gpu for WebGpu {
    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<BufferId, GpuError> {
        let size = desc
            .size
            .checked_next_multiple_of(COPY_BUFFER_ALIGNMENT)
            .filter(|&n| n <= u64::from(self.device.limits().max_buffer_size))
            .ok_or_else(|| GpuError::Invalid(format!("{} exceeds the WebGPU buffer size limit", desc.label)))?;
        let dev = self.device.id();
        let (kind, pages, page_size, alignment, usage) = match desc.usage {
            BufferUsage::Vertex => (
                PageKind::Geometry,
                &mut self.geometry_pages,
                GEOMETRY_PAGE,
                self.storage_alignment,
                VERTEX_USAGES | buffer_usage::INDEX,
            ),
            BufferUsage::Index => (
                PageKind::Geometry,
                &mut self.geometry_pages,
                GEOMETRY_PAGE,
                COPY_BUFFER_ALIGNMENT,
                VERTEX_USAGES | buffer_usage::INDEX,
            ),
            BufferUsage::Uniform => (
                PageKind::Uniform,
                &mut self.uniform_pages,
                UNIFORM_PAGE,
                u64::from(UNIFORM_ALIGNMENT),
                buffer_usage::UNIFORM | buffer_usage::STORAGE,
            ),
            BufferUsage::Storage => (
                PageKind::Storage,
                &mut self.storage_pages,
                STORAGE_PAGE,
                self.storage_alignment,
                buffer_usage::UNIFORM | buffer_usage::STORAGE,
            ),
        };
        let create = |bytes| js::create_buffer(dev, bytes, usage | buffer_usage::COPY_DST);
        let (buffer, offset, written, slot) = if size <= u64::from(page_size / 4) {
            let bytes = match kind {
                PageKind::Geometry => size.max(COPY_BUFFER_ALIGNMENT),
                PageKind::Storage | PageKind::Uniform => size.max(4).next_multiple_of(alignment),
            };
            let (buffer, slot) =
                pages.allocate(bytes as usize, alignment as usize, |bytes| Ok(create(bytes as f64)))?;
            (buffer, slot.range.start as u64, Some(0), Some((kind, slot)))
        } else {
            (create(size as f64), 0, None, None)
        };
        Ok(self.buffers.insert(Buffer { buffer, usage: desc.usage, offset, size, written, slot }))
    }

    fn write_buffer(&mut self, buffer: BufferId, offset: u64, data: &[u8]) -> Result<(), GpuError> {
        let entry = self.buffers.get_mut(buffer).ok_or(GpuError::UnknownId("buffer"))?;
        validation::check_write(offset, data.len(), entry.size)?;
        let end = offset + data.len() as u64;
        // Fill through the alignment padding so adjacent slots can share
        // a single upload, without overwriting any previous partial write.
        let padded = match (&mut entry.written, &entry.slot) {
            (Some(written), Some((_, slot))) if end >= *written => {
                *written = end;
                slot.range.len() as u64 - offset
            }
            _ => data.len() as u64,
        };
        self.writes.write_padded(self.device.queue_id(), entry.buffer, entry.offset + offset, data, padded);
        Ok(())
    }

    fn write_buffer_from_host(
        &mut self,
        buffer: BufferId,
        offset: u64,
        data: &js_sys::Uint8Array,
    ) -> Result<(), GpuError> {
        let entry = self.buffers.get_mut(buffer).ok_or(GpuError::UnknownId("buffer"))?;
        let len = data.length() as usize;
        let padded = len.checked_next_multiple_of(4).ok_or_else(|| GpuError::Invalid("host write too large".into()))?;
        validation::check_write(offset, padded, entry.size)?;
        let len = len as u64;
        if let Some(written) = &mut entry.written {
            *written = (*written).max(offset + len);
        }
        let buf = entry.buffer;
        let at = entry.offset + offset;
        let aligned = len & !(COPY_BUFFER_ALIGNMENT - 1);
        self.writes.write_from_host(&self.device, buf, at, data, aligned)?;
        if aligned < len {
            let mut tail = [0u8; COPY_BUFFER_ALIGNMENT as usize];
            data.subarray(aligned as u32, len as u32).copy_to(&mut tail[..(len - aligned) as usize]);
            self.writes.write_padded(self.device.queue_id(), buf, at + aligned, &tail, COPY_BUFFER_ALIGNMENT);
        }
        Ok(())
    }

    fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<TextureId, GpuError> {
        let max = self.caps.max_texture_size;
        if desc.size.width == 0 || desc.size.height == 0 || desc.size.width > max || desc.size.height > max {
            return Err(GpuError::Invalid(format!("{}: a texture of {:?}", desc.label, desc.size)));
        }
        if desc.usage.sampled && desc.format.has_stencil() {
            return Err(GpuError::Unsupported(format!("{}: sampling a {:?} texture", desc.label, desc.format)));
        }
        let sample_count = validation::check_samples(desc, self.caps.sample_counts)?;
        let mip_level_count = validation::check_mips(desc)?;
        if desc.format == TextureFormat::Depth32FloatStencil8 && !self.device.limits().has_depth32float_stencil8 {
            return Err(GpuError::Unsupported("depth32float-stencil8".into()));
        }
        let mut usage = 0u32;
        if desc.usage.sampled {
            usage |= texture_usage::TEXTURE_BINDING;
            if !desc.format.is_depth() {
                usage |= texture_usage::COPY_DST;
            }
        }
        // `copyExternalImageToTexture` writes only to textures with `RENDER_ATTACHMENT`.
        if desc.usage.sampled && desc.format == TextureFormat::Rgba8Unorm {
            usage |= texture_usage::RENDER_ATTACHMENT;
        }
        if desc.usage.render_target {
            usage |= texture_usage::RENDER_ATTACHMENT;
        }
        if desc.usage.copy_src {
            usage |= texture_usage::COPY_SRC;
        }
        let mut compute_mips = false;
        if desc.mipmapped {
            if desc.format == TextureFormat::Rgba8Unorm && self.device.limits().supports_compute_mipmaps() {
                usage |= texture_usage::STORAGE_BINDING;
                compute_mips = true;
            } else {
                usage |= texture_usage::RENDER_ATTACHMENT;
            }
        }
        let transient = (desc.usage.transient || (desc.format.is_depth() && sample_count == 1))
            && usage == texture_usage::RENDER_ATTACHMENT
            && self.device.limits().transient_attachments;
        if transient {
            usage |= texture_usage::TRANSIENT_ATTACHMENT;
        }
        let fmt = texture_format_code(desc.format);
        let tex = js::create_texture(
            self.device.id(),
            desc.size.width,
            desc.size.height,
            mip_level_count,
            sample_count,
            fmt,
            usage,
        );
        let view = js::create_texture_view(tex, 0, 0);
        let attachment = desc.mipmapped.then(|| Handle::new(js::create_texture_view(tex, 0, 1)));
        Ok(self.textures.insert(Texture {
            texture: tex,
            owned: true,
            transient,
            format: Some(desc.format),
            size: desc.size,
            usage: desc.usage,
            sample_count,
            compute_mips,
            view,
            mip_count: if desc.mipmapped { mip_level_count } else { 0 },
            attachment,
            chain: None,
        }))
    }

    fn write_texture(&mut self, texture: TextureId, region: TextureRegion, data: &[u8]) -> Result<(), GpuError> {
        let entry = self.textures.get(texture).ok_or(GpuError::UnknownId("texture"))?;
        if !entry.usage.sampled || entry.format.is_some_and(TextureFormat::is_depth) {
            return Err(GpuError::Invalid("texture does not take writes".into()));
        }
        let format = entry.format.ok_or_else(|| GpuError::Invalid("unknown texture format".into()))?;
        let bytes_per_row = region.write_bytes_per_row(entry.size, format, data)?;
        js::write_texture(
            self.device.queue_id(),
            entry.texture,
            region.x,
            region.y,
            region.size.width,
            region.size.height,
            bytes_per_row as u32,
            data,
        );
        self.writes.note_queue_write();
        Ok(())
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
        let (src, size) = match source {
            CopySource::Texture(id) => {
                let entry = self.textures.get(id).ok_or(GpuError::UnknownId("source texture"))?;
                if !entry.usage.copy_src || entry.format != Some(TextureFormat::Rgba8Unorm) {
                    return Err(GpuError::Invalid("incompatible WebGPU source".into()));
                }
                (entry.texture, entry.size)
            }
            CopySource::External(source) => {
                let image = source
                    .downcast_ref::<crate::WebGpuImage>()
                    .ok_or_else(|| GpuError::Unsupported("expected a WebGPU image".into()))?;
                if image.device().id() != self.device.id() && !js::same_object(image.device().id(), self.device.id()) {
                    return Err(GpuError::Invalid("wrong WebGPU device".into()));
                }
                (image.slot(), image.size())
            }
        };
        let entry = self.textures.get(texture).ok_or(GpuError::UnknownId("texture"))?;
        if !entry.usage.sampled
            || entry.format != Some(TextureFormat::Rgba8Unorm)
            || src == entry.texture
            || (matches!(source, CopySource::External(_)) && js::same_object(src, entry.texture))
        {
            return Err(GpuError::Invalid("incompatible WebGPU image".into()));
        }
        let mut packed = Vec::with_capacity(regions.len() * 6);
        for copy in regions {
            copy.validate(size, entry.size)?;
            let r = copy.source;
            packed.extend_from_slice(&[r.x, r.y, copy.x, copy.y, r.size.width, r.size.height]);
        }
        if packed.is_empty() {
            return Ok(());
        }
        let dev = self.device.id();
        let enc = *self.encoder.get_or_insert_with(|| js::create_command_encoder(dev));
        js::copy_texture_regions(enc, src, entry.texture, &packed);
        if let CopySource::External(source) = source {
            self.image_sources.push(source.clone());
        }
        Ok(())
    }

    fn write_texture_from_bitmap(
        &mut self,
        texture: TextureId,
        x: u32,
        y: u32,
        bitmap: &web_sys::ImageBitmap,
    ) -> Result<(), GpuError> {
        let entry = self.textures.get(texture).ok_or(GpuError::UnknownId("texture"))?;
        if !entry.usage.sampled || entry.format != Some(TextureFormat::Rgba8Unorm) {
            return Err(GpuError::Invalid("bitmap requires a sampled RGBA8 texture".into()));
        }
        let (width, height) = (bitmap.width(), bitmap.height());
        if width == 0
            || height == 0
            || width > entry.size.width.saturating_sub(x)
            || height > entry.size.height.saturating_sub(y)
        {
            return Err(GpuError::Invalid("bitmap is closed or outside the texture".into()));
        }
        js::copy_external_image(self.device.queue_id(), entry.texture, x, y, width, height, bitmap)
            .map_err(|e| GpuError::Invalid(format!("copying an ImageBitmap: {e:?}")))?;
        self.writes.note_queue_write();
        Ok(())
    }

    fn generate_mipmaps(&mut self, texture: TextureId) -> Result<(), GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("generating mips"));
        }
        let entry = self.textures.get_mut(texture).ok_or(GpuError::UnknownId("texture"))?;
        if entry.mip_count == 0 {
            return Err(GpuError::Invalid("texture has no mip chain".into()));
        }
        let format =
            texture_format_code(entry.format.ok_or_else(|| GpuError::Invalid("unknown texture format".into()))?);
        let dev = self.device.id();
        let enc = *self.encoder.get_or_insert_with(|| js::create_command_encoder(dev));
        let compute = entry.compute_mips;
        let chain = entry.chain.get_or_insert_with(|| {
            let pipeline = self.mip_pipelines[usize::from(format)].get_or_insert_with(|| {
                let source = if compute { mipmaps::COMPUTE_SHADER } else { mipmaps::SHADER };
                Handle::new(js::mip_pipeline(dev, source, format, compute))
            });
            Handle::new(js::mip_chain(dev, pipeline.id(), entry.texture, entry.mip_count, compute))
        });
        js::generate_mips(enc, chain.id(), entry.size.width, entry.size.height, compute);
        Ok(())
    }

    fn create_sampler(&mut self, state: SamplerState) -> Result<SamplerId, GpuError> {
        let flags = u32::from(state.filter == TextureFilterType::Linear)
            | (u32::from(state.wrap_u == TextureWrapType::Repeat) << 1)
            | (u32::from(state.wrap_v == TextureWrapType::Repeat) << 2)
            | (u32::from(state.uses_mipmaps()) << 3);
        let sampler = js::create_sampler(
            self.device.id(),
            flags,
            u16::from(state.anisotropy()),
            state.compare.map_or(u8::MAX, |v| compare_code(v) as u8),
        );
        Ok(self.samplers.insert((Handle::new(sampler), state.compare.is_some())))
    }

    fn create_shader(&mut self, key: &ShaderKey) -> Result<ShaderId, GpuError> {
        let program = key.program();
        let source =
            program.sources.wgsl.ok_or_else(|| GpuError::Unsupported(format!("{} has no WGSL", program.name)))?;
        let webgpu::Shader { vertex, fragment, declaration } =
            webgpu::specialize(key, source, self.device.limits().immediates)?;
        let dev = self.device.id();
        let buffers = cached_layout(dev, &mut self.bind_group_layouts, &declaration.buffers);
        let textures = cached_layout(dev, &mut self.bind_group_layouts, &declaration.textures);
        let mut layouts = [buffers.as_deref().map_or(0, Handle::id), textures.as_deref().map_or(0, Handle::id), 0];
        let immediate_size = match declaration.index {
            DrawIndex::Immediate => 4,
            DrawIndex::Uniform(group) => {
                layouts[group as usize] = self
                    .index_table
                    .as_ref()
                    .ok_or_else(|| GpuError::Invalid("missing draw index table".into()))?
                    .layout();
                0
            }
            DrawIndex::Unused => 0,
        };
        let count = layouts.iter().rposition(|&id| id != 0).map_or(0, |i| i + 1);
        Ok(self.shaders.insert(Shader {
            program,
            vs: Handle::new(js::create_shader_module(dev, &vertex)),
            fs: Handle::new(js::create_shader_module(dev, &fragment)),
            buffers,
            textures,
            buffer_count: declaration.buffers.len(),
            index: declaration.index,
            pipeline_layout: Handle::new(js::create_pipeline_layout(dev, &layouts[..count], immediate_size)),
            reads: declaration.reads,
        }))
    }

    fn create_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Result<PipelineId, GpuError> {
        if !matches!(desc.targets.sample_count, 1 | 2 | 4 | 8 | 16) {
            return Err(GpuError::Invalid(format!("invalid sample count {}", desc.targets.sample_count)));
        }
        if !self.caps.sample_counts.contains(desc.targets.sample_count) {
            return Err(GpuError::Unsupported(format!("WebGPU sample count {}", desc.targets.sample_count)));
        }
        let shader = self.shaders.require(desc.shader)?;
        let cfg = pack_pipeline_cfg(shader, desc.vertex_buffers, &desc.state, desc.targets)?;
        let pipeline = js::create_render_pipeline(
            self.device.id(),
            shader.pipeline_layout.id(),
            shader.vs.id(),
            shader.fs.id(),
            &cfg,
        );
        let layout = self.layout_tags.tag(desc.shader, desc.vertex_buffers);
        let tags = PipelineTags { shader: desc.shader, layout, targets: desc.targets };
        let uses_stencil_ref = pipeline_uses_stencil_ref(desc);
        let uses_blend_constant = pipeline_uses_blend_constant(desc);
        Ok(self.dependents.insert_pipeline(
            &mut self.pipelines,
            desc.shader,
            Pipeline { pipeline: Handle::new(pipeline), tags, uses_stencil_ref, uses_blend_constant },
        ))
    }

    fn create_bindings(&mut self, desc: &BindingsDesc<'_>) -> Result<BindingsId, GpuError> {
        let elements = {
            let shader = self.shaders.require(desc.shader)?;
            let (buffer, texture) = self.info();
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
        let Self {
            device,
            buffers,
            textures,
            samplers,
            shaders,
            bind_groups,
            bind_groups_gc_threshold,
            bindings,
            dependents,
            ..
        } = self;
        let shader = shaders.require(desc.shader)?;
        let (buf_reads, tex_reads) = shader.reads.split_at(shader.buffer_count);
        let mut groups = Vec::with_capacity(2);
        let layouts =
            [shader.buffers.as_deref().map_or(0, Handle::id), shader.textures.as_deref().map_or(0, Handle::id)];
        let mut data = Vec::new();
        for (slot, layout, reads) in [
            (declaration::BUFFER_GROUP, shader.buffers.as_deref(), buf_reads),
            (declaration::TEXTURE_GROUP, shader.textures.as_deref(), tex_reads),
        ] {
            let Some(layout) = layout else {
                continue;
            };
            let layout_id = layout.id();
            data.clear();
            data.push(layout_id);
            for &read in reads {
                let missing = || GpuError::Invalid(format!("{} has no entry for {read:?}", shader.program.name));
                match read {
                    ShaderBinding::Buffer { id, .. } => {
                        let BufferRange { buffer: buf_id, offset, size } = desc.buffer(id).ok_or_else(missing)?;
                        let buffer = buffers.require(buf_id)?;
                        data.extend([
                            id.index() as u32,
                            0,
                            buffer.buffer,
                            (buffer.offset + offset) as u32,
                            size as u32,
                        ]);
                    }
                    ShaderBinding::Texture { slot, .. } => {
                        let (tex_id, sampler_id) = desc.texture(slot).ok_or_else(missing)?;
                        let (sampler_binding, binding) = declaration::texture_bindings(slot);
                        if shader.program.textures[slot.index()].sampled() {
                            data.extend([sampler_binding, 1, samplers.require(sampler_id)?.0.id(), 0, 0]);
                        }
                        data.extend([binding, 1, textures.require(tex_id)?.view, 0, 0]);
                    }
                }
            }
            let group = if let Some(existing) = bind_groups.get(data.as_slice()).and_then(Weak::upgrade) {
                existing
            } else {
                if bind_groups.len() >= *bind_groups_gc_threshold {
                    bind_groups.retain(|_, weak| weak.strong_count() > 0);
                    *bind_groups_gc_threshold = (bind_groups.len() * 2).max(BIND_GROUPS_GC_MIN);
                }
                let created = Rc::new(Handle::new(js::create_bind_group(device.id(), layout_id, &data[1..])));
                bind_groups.insert(data.as_slice().into(), Rc::downgrade(&created));
                created
            };
            groups.push(BindGroup { slot, group });
        }
        let tags = BindingsTags { shader: desc.shader, elements };
        Ok(dependents.insert_bindings(bindings, desc, Bindings { groups, layouts, index: shader.index, tags }))
    }

    fn create_geometry(&mut self, desc: &GeometryDesc<'_>) -> Result<GeometryId, GpuError> {
        self.shaders.check(desc.shader)?;
        let ranges = {
            let (buffer, _) = self.info();
            validation::check_geometry(desc, &buffer)?
        };
        let slice = |id: BufferId, offset: u64| {
            let buffer = self.buffers.require(id)?;
            let start = (buffer.offset + offset) as u32;
            let len = (buffer.size - offset) as u32;
            Ok::<_, GpuError>((buffer.buffer, start, len))
        };
        let mut vertex_buffers = Vec::with_capacity(desc.vertex_buffers.len());
        for binding in desc.vertex_buffers {
            vertex_buffers.push(slice(binding.slice.buffer, binding.slice.offset)?);
        }
        // Draw validation bounds the indices to this allocation even though
        // the pass binds the whole page.
        let index = self.buffers.require(desc.index_buffer)?;
        let index_buffer = index.buffer;
        let first_index = (index.offset / 2) as u32;
        let layouts = desc.vertex_buffers.iter().map(|binding| binding.layout);
        let tags = GeometryTags { layout: self.layout_tags.tag(desc.shader, layouts), ranges };
        Ok(self.dependents.insert_geometry(
            &mut self.geometries,
            desc,
            Geometry { vertex_buffers, index_buffer, first_index, tags },
        ))
    }

    fn destroy(&mut self, resource: ResourceId) -> Result<(), GpuError> {
        self.flush_pass()?;
        self.dependents.destroy(resource)?;
        self.bundles.evict_resource(resource);
        match resource {
            ResourceId::Buffer(id) => {
                if let Some(buf) = self.buffers.remove(id) {
                    match buf.slot {
                        Some((PageKind::Uniform, slot)) => self.uniform_pages.retire(slot, 0),
                        Some((PageKind::Storage, slot)) => self.storage_pages.retire(slot, 0),
                        Some((PageKind::Geometry, slot)) => self.geometry_pages.retire(slot, 0),
                        None => self.deferred_destroy.push(buf.buffer),
                    }
                }
            }
            ResourceId::Texture(id) => {
                if let Some(tex) = self.textures.remove(id) {
                    js::free(tex.view);
                    if tex.owned {
                        self.deferred_destroy.push(tex.texture);
                    } else {
                        js::free(tex.texture);
                    }
                }
            }
            ResourceId::Sampler(id) => drop(self.samplers.remove(id)),
            ResourceId::Shader(id) => drop(self.shaders.remove(id)),
            ResourceId::Pipeline(id) => drop(self.pipelines.remove(id)),
            ResourceId::Bindings(id) => {
                if let Some(open) = &mut self.pass {
                    open.state.bindings = None;
                    open.bound.groups = [None, None];
                }
                drop(self.bindings.remove(id));
            }
            ResourceId::Geometry(id) => drop(self.geometries.remove(id)),
            ResourceId::Readback(id) => {
                if let Some(rb) = self.readbacks.remove(id) {
                    js::free(rb.state);
                    js::destroy_free(rb.buffer);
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
            let (_, texture) = self.info();
            validation::check_pass(desc, &texture)?
        };
        let mut clear = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let (c_view, color_format, c_load, c_store, resolve_view, c_samples) = if let Some(a) = desc.color {
            let resolve_view = match a.resolve_target {
                Some(id) => self.textures.require(id)?.attachment(),
                None => 0,
            };
            let tex = self.textures.require(a.texture)?;
            let load = match a.load {
                LoadOp::Load => 0u8,
                LoadOp::Clear(c) => {
                    clear[0] = c.r;
                    clear[1] = c.g;
                    clear[2] = c.b;
                    clear[3] = c.a;
                    1u8
                }
            };
            let store = u8::from(a.store == StoreOp::Store);
            (tex.attachment(), tex.format, load, store, resolve_view, Some(tex.sample_count))
        } else {
            (0, None, 0, 0, 0, None)
        };
        let (d_view, depth_stencil_format, d_ops, d_samples) = if let Some(a) = desc.depth_stencil {
            let tex = self.textures.require_mut(a.texture)?;
            let fmt = tex.format;
            if tex.transient
                && let Some(format) = fmt
            {
                let discards = matches!(a.depth, LoadOp::Clear(_))
                    && a.depth_store == StoreOp::Discard
                    && (!format.has_stencil()
                        || (matches!(a.stencil, LoadOp::Clear(_)) && a.stencil_store == StoreOp::Discard));
                if !discards {
                    // A composite can suspend the main pass and resume it later.
                    // Promote once, before the first store. Earlier passes discarded
                    // both aspects, so there is nothing to copy.
                    promote_transient(self.device.id(), tex, format, &mut self.deferred_destroy);
                }
            }
            let mut ops = u32::from(a.depth_store == StoreOp::Store) << 1;
            if let LoadOp::Clear(v) = a.depth {
                ops |= 1;
                clear[4] = v;
            }
            if fmt.is_some_and(TextureFormat::has_stencil) {
                ops |= 4 | (u32::from(a.stencil_store == StoreOp::Store) << 4);
                if let LoadOp::Clear(v) = a.stencil {
                    ops |= 8;
                    clear[5] = v as f32;
                }
            }
            (tex.attachment(), fmt, ops, Some(tex.sample_count))
        } else {
            (0, None, 0, None)
        };
        let sample_count = c_samples.or(d_samples).unwrap_or(1);
        let dev = self.device.id();
        let enc = *self.encoder.get_or_insert_with(|| js::create_command_encoder(dev));
        let pass = js::begin_render_pass(enc, c_view, c_load, c_store, resolve_view, d_view, d_ops, &clear);
        self.cmd_buf.clear();
        self.recorded.clear();
        self.pass = Some(OpenPass {
            pass,
            state: PassState::with_dynamic(
                target,
                DynamicState {
                    depth_range: (0.0, 1.0),
                    scissor: Scissor::whole(target.size),
                    stencil_reference: 0,
                    blend_constant: Rgba::new(0.0, 0.0, 0.0, 0.0),
                    line_width: 1.0,
                },
            ),
            color_format,
            depth_stencil_format,
            sample_count,
            bound: BoundResources::default(),
            pending_dynamic: None,
            max_index: None,
        });
        Ok(())
    }

    fn draw(&mut self, draw: &Draw) -> Result<(), GpuError> {
        let (target, indexed, uses_stencil_ref, uses_blend_constant) = {
            let open = self.pass.as_ref().ok_or_else(|| no_pass("a draw"))?;
            let pipeline = self.pipelines.require(draw.pipeline)?;
            let bindings = self.bindings.require(draw.bindings)?;
            let geometry = self.geometries.require(draw.geometry)?;
            validation::check_draw(draw, open.state.target.targets, &pipeline.tags, &bindings.tags, &geometry.tags)?;
            (
                open.state.target,
                matches!(bindings.index, DrawIndex::Uniform(_)),
                pipeline.uses_stencil_ref,
                pipeline.uses_blend_constant,
            )
        };
        if indexed && !self.index_table.as_ref().is_some_and(|table| table.supports(draw.global_index)) {
            return Err(GpuError::Invalid(format!("draw index {} exceeds the device buffer limit", draw.global_index)));
        }
        let scissor = draw.dynamic.scissor.clamp(target.size);
        let draw_stencil = uses_stencil_ref.then_some(draw.dynamic.stencil_reference);
        let draw_blend = uses_blend_constant.then_some(draw.dynamic.blend_constant);
        let split = !self.pending_draws.is_empty()
            && self.pass.as_ref().and_then(|open| open.pending_dynamic).is_some_and(|pending| {
                pending.depth_range != draw.dynamic.depth_range
                    || pending.scissor != scissor
                    || (pending.stencil_reference.is_some()
                        && draw_stencil.is_some()
                        && pending.stencil_reference != draw_stencil)
                    || (pending.blend_constant.is_some()
                        && draw_blend.is_some()
                        && pending.blend_constant != draw_blend)
            });
        if split {
            self.flush_pending_draws()?;
        }
        let open = self.pass.as_mut().ok_or_else(|| no_pass("a draw"))?;
        let prev = open.pending_dynamic;
        open.pending_dynamic = Some(PendingDynamic {
            depth_range: draw.dynamic.depth_range,
            scissor,
            stencil_reference: draw_stencil.or(prev.and_then(|p| p.stencil_reference)),
            blend_constant: draw_blend.or(prev.and_then(|p| p.blend_constant)),
        });
        if indexed {
            open.max_index = Some(open.max_index.unwrap_or(0).max(draw.global_index));
        }
        self.pending_draws.push(BundleDraw::from(draw));
        Ok(())
    }

    fn lend(&mut self, f: &mut dyn FnMut(&mut dyn Any)) -> Result<(), GpuError> {
        self.flush_pass()?;
        let device = js::get_handle(self.device.id());
        let queue = js::get_handle(self.device.queue_id());
        if let Some(open) = &mut self.pass {
            let color_format =
                open.color_format.ok_or_else(|| GpuError::Unsupported("custom layer in a depth-only pass".into()))?;
            let pass = js::get_handle(open.pass);
            let mut lent = CustomLayerPass {
                device,
                queue,
                pass,
                color_format,
                depth_stencil_format: open.depth_stencil_format,
                sample_count: u32::from(open.sample_count),
            };
            f(&mut lent);
            open.forget_state();
            return Ok(());
        }
        let dev = self.device.id();
        let enc_id = *self.encoder.get_or_insert_with(|| js::create_command_encoder(dev));
        let encoder = js::get_handle(enc_id);
        let mut lent = CustomLayerEncoder { device, queue, encoder };
        f(&mut lent);
        Ok(())
    }

    fn end_pass(&mut self) -> Result<(), GpuError> {
        self.flush_pass()?;
        let open = self.pass.take().ok_or_else(|| no_pass("the end of a pass"))?;
        js::end_pass(open.pass);
        Ok(())
    }

    fn flush(&mut self, wait: Wait) -> Result<(), GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("a flush"));
        }
        if let Some(reason) = self.device.lost() {
            return Err(GpuError::Invalid(reason.to_owned()));
        }
        if wait == Wait::No && self.encoder.is_none() && self.writes.is_empty() {
            self.release();
            return self.take_error();
        }
        self.submit();
        self.take_error()
    }

    fn read_texture(&mut self, texture: TextureId, region: TextureRegion) -> Result<ReadbackId, GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("a readback"));
        }
        let info = self.textures.get(texture).map(Texture::info);
        let readback = validation::check_readback(info, region)?;
        let tex_handle = self.textures.get(texture).ok_or(GpuError::UnknownId("texture"))?.texture;
        let padded_bytes_per_row = readback.bytes_per_row.next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
        let (width, rows) = (region.size.width, region.size.height);
        let size = padded_bytes_per_row
            .checked_mul(rows as usize)
            .filter(|&n| n <= self.device.limits().max_buffer_size as usize)
            .ok_or_else(|| GpuError::Invalid("readback exceeds the device buffer limit".into()))?
            as u64;
        let dev = self.device.id();
        let buffer = match self.spare_readback.take() {
            Some((buf, cap)) if cap == size => buf,
            old => {
                if let Some((old_buf, _)) = old {
                    self.deferred_destroy.push(old_buf);
                }
                js::create_buffer(dev, size as f64, buffer_usage::COPY_DST | buffer_usage::MAP_READ)
            }
        };
        let enc = *self.encoder.get_or_insert_with(|| js::create_command_encoder(dev));
        js::copy_texture_to_buffer(
            enc,
            tex_handle,
            region.x,
            region.y,
            width,
            rows,
            buffer,
            padded_bytes_per_row as u32,
        );
        self.submit();
        let state = js::start_readback(buffer);
        Ok(self.readbacks.insert(Readback {
            buffer,
            buffer_size: size,
            padded_bytes_per_row,
            bytes_per_row: readback.bytes_per_row,
            rows: rows as usize,
            state,
        }))
    }

    fn take_readback(&mut self, readback: ReadbackId, _wait: Wait) -> Result<Option<Vec<u8>>, GpuError> {
        let entry = self.readbacks.require(readback)?;
        let status = js::poll_readback(entry.state);
        if status == 0 {
            return Ok(None);
        }
        let rb = self.readbacks.take(readback)?;
        if status == 2 {
            js::free(rb.state);
            js::destroy_free(rb.buffer);
            return Err(GpuError::Invalid("mapping a readback failed".into()));
        }
        let mut texels = vec![0u8; rb.bytes_per_row * rb.rows];
        if let Err(error) = js::finish_readback(
            rb.buffer,
            rb.state,
            rb.padded_bytes_per_row as u32,
            rb.bytes_per_row as u32,
            rb.rows as u32,
            &mut texels,
        ) {
            js::destroy_free(rb.buffer);
            return Err(GpuError::Invalid(format!("reading mapped bytes: {error:?}")));
        }
        if let Some((old_buf, _)) = self.spare_readback.replace((rb.buffer, rb.buffer_size)) {
            js::destroy_free(old_buf);
        }
        Ok(Some(texels))
    }
}
