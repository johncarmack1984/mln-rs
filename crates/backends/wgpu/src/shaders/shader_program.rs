//! WGSL programs and their pipelines. Shader modules and pipelines are
//! created inside a validation error scope, so that a WGSL compile error or a
//! rejected pipeline is an `Err`.

use std::borrow::Cow;

use mln_gfx::color_mode::BlendFunction;
use mln_gfx::gfx_types::{AttributeDataType, DrawModeType};
use mln_gfx::gpu::validation::ShaderBinding;
use mln_gfx::gpu::{FixedState, GpuError, ShaderKey, VertexBufferLayout, VertexStep};
use mln_gfx::shaders::program::Program;
use mln_gfx::shaders::source::WgslSource;
use mln_gfx::types::{
    ColorBlendEquationType, ColorBlendFactorType, CompareFunction, CullFaceSideType, CullFaceWindingType, StencilOpType,
};
use mln_gfx::util_hash::HashMap;
use mln_gfx::webgpu::declaration::{BindingKind, DrawIndex, LayoutEntry};

use crate::shaders::declaration::{BUFFER_GROUP, Declaration, TEXTURE_GROUP};

/// Reports allocation failure first because using a resource that failed
/// to allocate can also trigger a validation error.
pub(crate) fn validated<T>(device: &wgpu::Device, create: impl FnOnce() -> T) -> Result<T, wgpu::Error> {
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = create();
    let validation = pollster::block_on(validation.pop());
    let internal = pollster::block_on(internal.pop());
    let oom = pollster::block_on(oom.pop());
    match oom.or(validation).or(internal) {
        None => Ok(value),
        Some(error) => Err(error),
    }
}

/// The error of the call that `what` names, which failed with `error`.
pub(crate) fn wgpu_error(what: &str, error: &wgpu::Error) -> GpuError {
    match error {
        wgpu::Error::OutOfMemory { .. } => GpuError::OutOfMemory(format!("{what}: {error}")),
        _ => GpuError::Invalid(format!("{what}: {error}")),
    }
}

/// `source` for wgpu: natively, the module naga parses it to. Parsing the
/// WGSL is most of what creating a shader costs, and every renderer creates
/// the same shaders, so the process parses each source once. A source that
/// doesn't parse goes as WGSL, for wgpu to report its error.
fn shader_source(source: &str) -> wgpu::ShaderSource<'_> {
    match parsed(source) {
        Some(module) => wgpu::ShaderSource::Naga(Cow::Owned(module)),
        None => wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    }
}

/// The module naga parses `source` to, parsed once a process; `None` for a
/// source that doesn't parse.
fn parsed(source: &str) -> Option<wgpu::naga::Module> {
    use parking_lot::Mutex;

    static PARSED: Mutex<Option<HashMap<String, wgpu::naga::Module>>> = Mutex::new(None);
    if let Some(module) = PARSED.lock().get_or_insert_default().get(source) {
        return Some(module.clone());
    }
    let module = wgpu::naga::front::wgsl::parse_str(source).ok()?;
    PARSED.lock().get_or_insert_default().insert(source.to_owned(), module.clone());
    Some(module)
}

fn webgpu_blend_operation(equation: ColorBlendEquationType) -> wgpu::BlendOperation {
    match equation {
        ColorBlendEquationType::Add => wgpu::BlendOperation::Add,
        ColorBlendEquationType::Subtract => wgpu::BlendOperation::Subtract,
        ColorBlendEquationType::ReverseSubtract => wgpu::BlendOperation::ReverseSubtract,
        ColorBlendEquationType::Max => wgpu::BlendOperation::Max,
    }
}

fn webgpu_blend_factor(factor: ColorBlendFactorType) -> wgpu::BlendFactor {
    use ColorBlendFactorType as F;
    match factor {
        F::Zero => wgpu::BlendFactor::Zero,
        F::One => wgpu::BlendFactor::One,
        F::SrcColor => wgpu::BlendFactor::Src,
        F::OneMinusSrcColor => wgpu::BlendFactor::OneMinusSrc,
        F::SrcAlpha => wgpu::BlendFactor::SrcAlpha,
        F::OneMinusSrcAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
        F::DstAlpha => wgpu::BlendFactor::DstAlpha,
        F::OneMinusDstAlpha => wgpu::BlendFactor::OneMinusDstAlpha,
        F::DstColor => wgpu::BlendFactor::Dst,
        F::OneMinusDstColor => wgpu::BlendFactor::OneMinusDst,
        F::SrcAlphaSaturate => wgpu::BlendFactor::SrcAlphaSaturated,
        F::ConstantColor | F::ConstantAlpha => wgpu::BlendFactor::Constant,
        F::OneMinusConstantColor | F::OneMinusConstantAlpha => wgpu::BlendFactor::OneMinusConstant,
    }
}

/// The topology of `draw_mode_type`; `None` for the loops and fans WebGPU
/// lacks.
fn to_primitive_topology(draw_mode_type: DrawModeType) -> Option<wgpu::PrimitiveTopology> {
    Some(match draw_mode_type {
        DrawModeType::Points => wgpu::PrimitiveTopology::PointList,
        DrawModeType::Lines => wgpu::PrimitiveTopology::LineList,
        DrawModeType::LineStrip => wgpu::PrimitiveTopology::LineStrip,
        DrawModeType::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
        DrawModeType::Triangles => wgpu::PrimitiveTopology::TriangleList,
        DrawModeType::LineLoop | DrawModeType::TriangleFan => return None,
    })
}

pub(crate) fn compare_function(func: CompareFunction) -> wgpu::CompareFunction {
    use CompareFunction as C;
    match func {
        C::Never => wgpu::CompareFunction::Never,
        C::Less => wgpu::CompareFunction::Less,
        C::Equal => wgpu::CompareFunction::Equal,
        C::LessEqual => wgpu::CompareFunction::LessEqual,
        C::Greater => wgpu::CompareFunction::Greater,
        C::NotEqual => wgpu::CompareFunction::NotEqual,
        C::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
        C::Always => wgpu::CompareFunction::Always,
    }
}

/// Translates `mln_gfx`'s [`mln_gfx::gpu::StencilState`] into `wgpu::StencilState`.
pub(crate) fn stencil_state(state: &mln_gfx::gpu::StencilState) -> wgpu::StencilState {
    if state.is_disabled() {
        return wgpu::StencilState::default();
    }
    let face = wgpu::StencilFaceState {
        compare: compare_function(state.test.func()),
        fail_op: to_stencil_op(state.fail),
        depth_fail_op: to_stencil_op(state.depth_fail),
        pass_op: to_stencil_op(state.pass),
    };
    wgpu::StencilState {
        front: face,
        back: face,
        read_mask: state.test.masked().unwrap_or(0xFF),
        write_mask: state.write_mask,
    }
}

fn to_stencil_op(op: StencilOpType) -> wgpu::StencilOperation {
    use StencilOpType as O;
    match op {
        O::Zero => wgpu::StencilOperation::Zero,
        O::Keep => wgpu::StencilOperation::Keep,
        O::Replace => wgpu::StencilOperation::Replace,
        O::Increment => wgpu::StencilOperation::IncrementClamp,
        O::Decrement => wgpu::StencilOperation::DecrementClamp,
        O::Invert => wgpu::StencilOperation::Invert,
        O::IncrementWrap => wgpu::StencilOperation::IncrementWrap,
        O::DecrementWrap => wgpu::StencilOperation::DecrementWrap,
    }
}

/// The vertex format that a shader input of `kind` reads, if WebGPU has
/// one.
pub(crate) fn vertex_format(kind: AttributeDataType) -> Option<wgpu::VertexFormat> {
    use AttributeDataType as A;
    use wgpu::VertexFormat as F;
    Some(match kind {
        A::Byte => F::Sint8,
        A::Byte2 => F::Sint8x2,
        A::Byte4 => F::Sint8x4,
        A::UByte => F::Uint8,
        A::UByte2 => F::Uint8x2,
        A::UByte4 => F::Uint8x4,
        A::UByte4Normalized => F::Unorm8x4,
        A::Short => F::Sint16,
        A::Short2 => F::Sint16x2,
        A::Short4 => F::Sint16x4,
        A::UShort => F::Uint16,
        A::UShort2 => F::Uint16x2,
        A::UShort4 => F::Uint16x4,
        A::Int => F::Sint32,
        A::Int2 => F::Sint32x2,
        A::Int3 => F::Sint32x3,
        A::Int4 => F::Sint32x4,
        A::UInt => F::Uint32,
        A::UInt2 => F::Uint32x2,
        A::UInt3 => F::Uint32x3,
        A::UInt4 => F::Uint32x4,
        A::Float => F::Float32,
        A::Float2 => F::Float32x2,
        A::Float3 => F::Float32x3,
        A::Float4 => F::Float32x4,
        A::Byte3 | A::UByte3 | A::Short3 | A::UShort3 => return None,
    })
}

/// A WGSL program: its vertex and fragment modules, and its bind group
/// layouts as its declaration has them.
pub(crate) struct ShaderProgram {
    device: wgpu::Device,
    vertex_shader_module: wgpu::ShaderModule,
    fragment_shader_module: wgpu::ShaderModule,
    buffers: Option<wgpu::BindGroupLayout>,
    textures: Option<wgpu::BindGroupLayout>,
    buffer_count: usize,
    pub(crate) reads: Vec<ShaderBinding>,
    /// The group that holds only `globalIndex` (see
    /// [`index_group`](Self::index_group)).
    index_group: Option<u32>,
    pipeline_layout: wgpu::PipelineLayout,
    program: &'static Program,
}

impl ShaderProgram {
    /// The program `program`, from `vertex_source` and `fragment_source`,
    /// its WGSL preprocessed already, with the bindings of `declaration`
    /// and `index_layout` for its index group (see
    /// [`index_group`](Self::index_group)).
    ///
    /// Fails if either source is empty or doesn't compile.
    pub(crate) fn new(
        device: &wgpu::Device,
        index_layout: &wgpu::BindGroupLayout,
        vertex_source: &str,
        fragment_source: &str,
        program: &'static Program,
        declaration: Declaration,
    ) -> Result<Self, GpuError> {
        let name = program.name;
        let create_module = |stage: &str, source: &str| -> Result<wgpu::ShaderModule, GpuError> {
            if source.trim_ascii().is_empty() {
                return Err(GpuError::Invalid(format!("shader {name} has no {stage} stage")));
            }
            let label = format!("{name} {stage}");
            validated(device, || {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&label),
                    source: shader_source(source),
                })
            })
            .map_err(|error| wgpu_error(&format!("shader {name}'s {stage} stage"), &error))
        };
        let vertex_shader_module = create_module("vertex", vertex_source)?;
        let fragment_shader_module = create_module("fragment", fragment_source)?;

        let index_group = match declaration.index {
            DrawIndex::Uniform(slot) => Some(slot),
            DrawIndex::Unused => None,
            DrawIndex::Immediate => return Err(GpuError::Unsupported("WGSL immediate data".into())),
        };
        // The layouts are device objects too, which a device out of memory
        // fails to make.
        let (buffers, textures, pipeline_layout) = validated(device, || {
            let layout = |label, entries: &[LayoutEntry]| {
                (!entries.is_empty()).then(|| {
                    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some(label),
                        entries: &entries.iter().map(layout_entry).collect::<Vec<_>>(),
                    })
                })
            };
            let buffers = layout("Shader buffers", &declaration.buffers);
            let textures = layout("Shader textures", &declaration.textures);
            // A texture-only shader leaves group zero empty. The index follows
            // the last occupied group, so it can take the texture group's slot.
            let mut layouts = [buffers.as_ref(), textures.as_ref(), None];
            if let Some(group) = index_group {
                layouts[group as usize] = Some(index_layout);
            }
            let count = layouts.iter().rposition(Option::is_some).map_or(0, |i| i + 1);
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &layouts[..count],
                immediate_size: 0,
            });
            (buffers, textures, pipeline_layout)
        })
        .map_err(|error| wgpu_error(&format!("shader {name}'s layouts"), &error))?;

        Ok(ShaderProgram {
            device: device.clone(),
            vertex_shader_module,
            fragment_shader_module,
            buffers,
            textures,
            buffer_count: declaration.buffers.len(),
            reads: declaration.reads,
            index_group,
            pipeline_layout,
            program,
        })
    }

    /// The groups a draw supplies, with their logical reads in declaration order.
    pub(crate) fn groups(&self) -> impl Iterator<Item = (u32, &wgpu::BindGroupLayout, &[ShaderBinding])> {
        let (buffers, textures) = self.reads.split_at(self.buffer_count);
        [
            self.buffers.as_ref().map(|layout| (BUFFER_GROUP, layout, buffers)),
            self.textures.as_ref().map(|layout| (TEXTURE_GROUP, layout, textures)),
        ]
        .into_iter()
        .flatten()
    }

    pub(crate) fn sampled(&self, slot: mln_gfx::shaders::bindings::TextureSlot) -> bool {
        self.program.textures[slot.index()].sampled()
    }

    /// The group that holds only `globalIndex`, the index of the draw's
    /// entries in the layer's UBO vectors, at binding [`GLOBAL_INDEX_ID`](mln_gfx::shaders::bindings::GLOBAL_INDEX_ID).
    /// Its layout is the index table's, and a draw binds it with the dynamic
    /// offset of its index, so its other groups bind only what it shares
    /// with the layer's other draws.
    pub(crate) fn index_group(&self) -> Option<u32> {
        self.index_group
    }

    pub(crate) fn name(&self) -> &str {
        self.program.name
    }

    /// The shader location of the program's attribute at `location`, if it
    /// steps by `step`: its location.
    fn location(&self, step: VertexStep, location: u32) -> Option<u32> {
        match self.program.attribute_at(location as usize) {
            Some((at, _)) if at == step => Some(location),
            _ => None,
        }
    }

    /// The pipeline of this program with `state`, reading vertex buffers of
    /// `layouts`, drawing into a `color` attachment and a `depth_stencil`
    /// one, either of which may be absent.
    /// Fails with [`GpuError::Unsupported`] for a primitive WebGPU lacks: a
    /// line loop or a triangle fan.
    pub(crate) fn render_pipeline(
        &self,
        layouts: &[VertexBufferLayout],
        state: &FixedState,
        color_format: Option<wgpu::TextureFormat>,
        depth_stencil_format: Option<wgpu::TextureFormat>,
        sample_count: u8,
    ) -> Result<wgpu::RenderPipeline, GpuError> {
        let attributes = layouts
            .iter()
            .map(|layout| {
                layout
                    .attributes
                    .iter()
                    .map(|attribute| {
                        let format = vertex_format(attribute.format).ok_or_else(|| {
                            GpuError::Unsupported(format!("vertex attribute format {:?}", attribute.format))
                        })?;
                        let shader_location = self.location(layout.step, attribute.location).ok_or_else(|| {
                            GpuError::Invalid(format!("{} has no attribute at {}", self.name(), attribute.location))
                        })?;
                        Ok(wgpu::VertexAttribute { format, offset: u64::from(attribute.offset), shader_location })
                    })
                    .collect::<Result<Vec<_>, GpuError>>()
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = layouts
            .iter()
            .zip(&attributes)
            .map(|(layout, attributes)| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: u64::from(layout.stride),
                    step_mode: match layout.step {
                        VertexStep::Vertex => wgpu::VertexStepMode::Vertex,
                        VertexStep::Instance => wgpu::VertexStepMode::Instance,
                    },
                    attributes,
                })
            })
            .collect();

        // `Replace` writes the fragment's color as it is.
        let blend = (state.blend != BlendFunction::Replace).then(|| {
            let component = wgpu::BlendComponent {
                operation: webgpu_blend_operation(state.blend.equation()),
                src_factor: webgpu_blend_factor(state.blend.src_factor()),
                dst_factor: webgpu_blend_factor(state.blend.dst_factor()),
            };
            wgpu::BlendState { color: component, alpha: component }
        });
        let mut write_mask = wgpu::ColorWrites::empty();
        write_mask.set(wgpu::ColorWrites::RED, state.color_mask.r);
        write_mask.set(wgpu::ColorWrites::GREEN, state.color_mask.g);
        write_mask.set(wgpu::ColorWrites::BLUE, state.color_mask.b);
        write_mask.set(wgpu::ColorWrites::ALPHA, state.color_mask.a);
        let targets = [color_format.map(|format| wgpu::ColorTargetState { format, blend, write_mask })];

        let topology = to_primitive_topology(state.primitive)
            .ok_or_else(|| GpuError::Unsupported(format!("{:?} primitives", state.primitive)))?;
        let primitive = wgpu::PrimitiveState {
            topology,
            strip_index_format: matches!(state.primitive, DrawModeType::LineStrip | DrawModeType::TriangleStrip)
                .then_some(wgpu::IndexFormat::Uint16),
            front_face: if state.cull.winding == CullFaceWindingType::CounterClockwise {
                wgpu::FrontFace::Ccw
            } else {
                wgpu::FrontFace::Cw
            },
            cull_mode: if !state.cull.enabled {
                None
            } else if state.cull.side == CullFaceSideType::Front {
                Some(wgpu::Face::Front)
            } else {
                Some(wgpu::Face::Back)
            },
            ..Default::default()
        };

        let depth_stencil = depth_stencil_format.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(state.depth.write),
            depth_compare: Some(compare_function(state.depth.compare)),
            stencil: stencil_state(&state.stencil),
            bias: wgpu::DepthBiasState::default(),
        });

        let device = &self.device;
        validated(device, || {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(self.program.name),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.vertex_shader_module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &buffers,
                },
                primitive,
                depth_stencil,
                multisample: wgpu::MultisampleState {
                    count: u32::from(sample_count.max(1)),
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.fragment_shader_module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: crate::gpu::color_slots(&targets),
                }),
                multiview_mask: None,
                cache: None,
            })
        })
        .map_err(|error| wgpu_error(&format!("{} pipeline", self.program.name), &error))
    }
}

/// Compiles the program of `key` from `source`: the common prelude, the
/// declarations of the key's variant ([`Declaration`]), the program's own
/// prelude and each stage, preprocessed with the key's defines.
pub(crate) fn compile(
    device: &wgpu::Device,
    index_layout: &wgpu::BindGroupLayout,
    key: &ShaderKey,
    source: &'static WgslSource,
) -> Result<ShaderProgram, GpuError> {
    let shader = mln_gfx::webgpu::specialize(key, source, false)?;
    ShaderProgram::new(device, index_layout, &shader.vertex, &shader.fragment, key.program(), shader.declaration)
}

fn layout_entry(entry: &LayoutEntry) -> wgpu::BindGroupLayoutEntry {
    use mln_gfx::shaders::program::Stages;
    use wgpu::{BindingType, SamplerBindingType, TextureSampleType};
    let visibility = match entry.visibility {
        Stages::Vertex => wgpu::ShaderStages::VERTEX,
        Stages::Fragment => wgpu::ShaderStages::FRAGMENT,
        Stages::Both => wgpu::ShaderStages::VERTEX_FRAGMENT,
    };
    let ty = match entry.kind {
        BindingKind::Uniform | BindingKind::Storage => BindingType::Buffer {
            ty: if matches!(entry.kind, BindingKind::Uniform) {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage { read_only: true }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        BindingKind::Filtering => BindingType::Sampler(SamplerBindingType::Filtering),
        BindingKind::NonFiltering => BindingType::Sampler(SamplerBindingType::NonFiltering),
        BindingKind::Comparison => BindingType::Sampler(SamplerBindingType::Comparison),
        BindingKind::Depth | BindingKind::Float { .. } => BindingType::Texture {
            sample_type: if let BindingKind::Float { filterable } = entry.kind {
                TextureSampleType::Float { filterable }
            } else {
                TextureSampleType::Depth
            },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
    };
    wgpu::BindGroupLayoutEntry { binding: entry.binding, visibility, ty, count: None }
}
