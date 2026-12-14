//! Shader compilation, vertex descriptors, and Metal pipeline reflection.

use mln_gfx::gpu::validation::ShaderBinding;
use mln_gfx::gpu::{GpuError, ShaderKey, VertexAttribute as GpuVertexAttribute, VertexBufferLayout, VertexStep};
use mln_gfx::shaders::bindings::{BufferBinding, GLOBAL_INDEX_ID, TextureSlot};
use mln_gfx::shaders::program::Program;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{NSObject, NSObjectProtocol as _, ProtocolObject};
use objc2::sel;
use objc2_foundation::{NSDictionary, NSString};
use objc2_metal::{
    MTLBinding, MTLBindingType, MTLBufferBinding, MTLCompileOptions, MTLDevice, MTLFunction, MTLLanguageVersion,
    MTLLibrary, MTLRenderPipelineReflection, MTLVertexDescriptor, MTLVertexStepFunction,
};

use super::conv::vertex_format;
use super::{Binding, MAX_BUFFERS, Resource};
use crate::Id;
use crate::shaders::shader_source::{compose, first_vertex_buffer};

/// The vertex descriptor of `layouts` for the attributes of `program` that
/// `active` marks by index, and the buffer index each layout's slot binds
/// at, `None` for a slot without such attributes.
///
/// A shader variant that takes a property as a uniform doesn't declare its
/// attribute, which the layouts still hold. Metal rejects a layout that no
/// attribute reads, so such a slot gets no layout and binds no buffer.
///
/// The slots bind in order from the program's first vertex buffer index
/// ([`first_vertex_buffer`]), which is past the indexes of the shader's own
/// buffers. Which attributes a slot holds is the layouts' choice, not the
/// tables' grouping of them.
pub(super) fn vertex_descriptor<'a>(
    program: &Program,
    active: u32,
    layouts: impl ExactSizeIterator<Item = &'a VertexBufferLayout>,
) -> Result<(Retained<MTLVertexDescriptor>, Vec<Option<usize>>), GpuError> {
    let descriptor = MTLVertexDescriptor::vertexDescriptor();
    let name = program.name;
    let first = first_vertex_buffer(program);
    let mut buffer_indices: Vec<Option<usize>> = Vec::with_capacity(layouts.len());
    for (slot, layout) in layouts.enumerate() {
        let mut attributes = Vec::with_capacity(layout.attributes.len());
        for attribute in &layout.attributes {
            let location = attribute.location as usize;
            if program.attribute_at(location).is_none_or(|(step, _)| step != layout.step) {
                return Err(GpuError::Invalid(format!("{name} has no {:?} attribute at {location}", layout.step)));
            }
            if active & (1 << location) != 0 {
                attributes.push((attribute, location));
            }
        }
        if attributes.is_empty() {
            buffer_indices.push(None);
            continue;
        }
        let buffer_index = first.map(|first| first + slot).filter(|&index| index < MAX_BUFFERS).ok_or_else(|| {
            GpuError::Unsupported(format!("{name}: vertex buffer slot {slot} past Metal's buffer indexes"))
        })?;
        for (attribute, location) in attributes {
            let format = vertex_format(attribute.format);
            // SAFETY: the shaders' attribute indexes are below Metal's 31,
            // and the buffer index below MAX_BUFFERS.
            unsafe {
                let descriptor = descriptor.attributes().objectAtIndexedSubscript(location);
                descriptor.setFormat(format);
                descriptor.setOffset(attribute.offset as usize);
                descriptor.setBufferIndex(buffer_index);
            }
        }
        // SAFETY: as above.
        unsafe {
            let descriptor = descriptor.layouts().objectAtIndexedSubscript(buffer_index);
            descriptor.setStride(layout.stride as usize);
            descriptor.setStepFunction(match layout.step {
                VertexStep::Vertex => MTLVertexStepFunction::PerVertex,
                VertexStep::Instance => MTLVertexStepFunction::PerInstance,
            });
            descriptor.setStepRate(1);
        }
        buffer_indices.push(Some(buffer_index));
    }
    Ok((descriptor, buffer_indices))
}

/// The layouts of the pipeline that [`MetalGpu::reflect`] reflects: each
/// attribute of `program` in a buffer of its own. A stride is a multiple of
/// 4 bytes, which pre-`Apple5` GPUs (`Apple1`–`Apple4`, A7–A11) require of a
/// pipeline: they reject the 2 bytes of a `Byte2` attribute, such as the
/// line programs' `offset_normal`.
pub(super) fn reflection_layouts(program: &Program) -> Vec<VertexBufferLayout> {
    program
        .locations()
        .map(|(location, step, attribute)| VertexBufferLayout {
            stride: attribute.format.stride().next_multiple_of(4) as u32,
            step,
            attributes: vec![GpuVertexAttribute { location: location as u32, format: attribute.format, offset: 0 }],
        })
        .collect()
}

/// The attribute indexes that `function`, a vertex function, reads, by bit.
pub(super) fn active_attributes(function: &ProtocolObject<dyn MTLFunction>) -> u32 {
    function.vertexAttributes().map_or(0, |attributes| {
        attributes
            .iter()
            .filter(|attribute| attribute.isActive())
            .fold(0, |active, attribute| active | 1 << attribute.attributeIndex())
    })
}

/// A resource that a pipeline's vertex or fragment function takes, as Metal
/// reflects it.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Reflected {
    pub(super) vertex: bool,
    /// Whether the function reads it.
    pub(super) used: bool,
    /// Whether it is an argument of the function, not a buffer of the vertex
    /// descriptor that its `[[stage_in]]` reads.
    pub(super) argument: bool,
    pub(super) index: usize,
    pub(super) kind: ReflectedKind,
    /// The size of a buffer's data, 0 for another resource.
    pub(super) buffer_size: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReflectedKind {
    Buffer,
    Texture,
    Sampler,
    Other,
}

/// What the functions of the pipeline of `reflection` take. Metal reflects
/// them as `MTLBinding`s from macOS 13 and iOS 16, and before that as the
/// `MTLArgument`s those replace.
///
/// On iOS 16 (outside Xcode's Queue Debugging), `MTLBinding.isUsed` returns
/// `false` for every binding of every pipeline while `MTLArgument.isActive`
/// reports the actual usage. When `MTLBinding`s report nothing used, fall
/// back to `MTLArgument`s rather than binding nothing and faulting the GPU.
pub(super) fn reflected(reflection: &MTLRenderPipelineReflection) -> Vec<Reflected> {
    if !reflection.respondsToSelector(sel!(vertexBindings)) {
        return reflected_arguments(reflection);
    }
    let mut reflected = Vec::new();
    for (vertex, stage) in [(true, reflection.vertexBindings()), (false, reflection.fragmentBindings())] {
        for binding in stage.to_vec() {
            let kind = match binding.r#type() {
                MTLBindingType::Buffer => ReflectedKind::Buffer,
                MTLBindingType::Texture => ReflectedKind::Texture,
                MTLBindingType::Sampler => ReflectedKind::Sampler,
                _ => ReflectedKind::Other,
            };
            let buffer_size = if kind == ReflectedKind::Buffer {
                // SAFETY: Metal reflects a buffer binding as an
                // MTLBufferBinding, which ProtocolObject wraps alike.
                let buffer = unsafe { &*std::ptr::from_ref(&*binding).cast::<ProtocolObject<dyn MTLBufferBinding>>() };
                buffer.bufferDataSize()
            } else {
                0
            };
            reflected.push(Reflected {
                vertex,
                used: binding.isUsed(),
                argument: binding.isArgument(),
                index: binding.index(),
                kind,
                buffer_size,
            });
        }
    }
    if needs_argument_fallback(&reflected) && reflection.respondsToSelector(sel!(vertexArguments)) {
        return reflected_arguments(reflection);
    }
    reflected
}

/// Whether `reflected` hits the iOS 16 `MTLBinding.isUsed` bug, which marks
/// every binding unused.
pub(super) fn needs_argument_fallback(reflected: &[Reflected]) -> bool {
    !reflected.is_empty() && reflected.iter().all(|binding| !binding.used)
}

/// [`reflected`] from the `MTLArgument`s of `reflection`.
#[expect(deprecated, reason = "MTLBinding needs iOS 16 and its isUsed is broken on iOS 16")]
pub(super) fn reflected_arguments(reflection: &MTLRenderPipelineReflection) -> Vec<Reflected> {
    use objc2_metal::MTLArgumentType;

    let mut reflected = Vec::new();
    for (vertex, stage) in [(true, reflection.vertexArguments()), (false, reflection.fragmentArguments())] {
        for argument in stage.iter().flat_map(|arguments| arguments.to_vec()) {
            let kind = match argument.r#type() {
                MTLArgumentType::Buffer => ReflectedKind::Buffer,
                MTLArgumentType::Texture => ReflectedKind::Texture,
                MTLArgumentType::Sampler => ReflectedKind::Sampler,
                _ => ReflectedKind::Other,
            };
            reflected.push(Reflected {
                vertex,
                used: argument.isActive(),
                // Metal names a buffer of the vertex descriptor
                // `vertexBuffer.N`, which no MSL identifier can be.
                argument: !argument.name().to_string().starts_with("vertexBuffer."),
                index: argument.index(),
                kind,
                buffer_size: if kind == ReflectedKind::Buffer { argument.bufferDataSize() } else { 0 },
            });
        }
    }
    reflected
}

/// What a pipeline reads by its `reflected` resources, besides its vertex
/// buffers at `vertex_buffer_indices`: where in its argument tables, and by
/// the shaders' ids, as the shared checks read it.
///
/// Fails for a vertex function that reads a buffer from the indexes the
/// vertex buffers bind at other than through its attributes: which slot's
/// buffer it would read depends on the layouts, and no check bounds it.
pub(super) fn shader_bindings(
    reflected: &[Reflected],
    program: &Program,
    vertex_buffer_indices: &[Option<usize>],
) -> Result<(Vec<Binding>, Vec<ShaderBinding>), GpuError> {
    let name = program.name;
    let first_vertex_buffer = first_vertex_buffer(program);
    let mut bindings: Vec<Binding> = Vec::new();
    let mut reads: Vec<ShaderBinding> = Vec::new();
    for &Reflected { vertex, used, argument, index, kind, buffer_size } in reflected {
        if !used {
            continue;
        }
        let texture_id = || match (program.textures.get(index), TextureSlot::try_from(index as u32)) {
            (Some(texture), Ok(slot)) if !texture.is_unused() => Ok(slot),
            _ => Err(GpuError::Invalid(format!("{name} reads texture {index}, which it doesn't declare"))),
        };
        let resource = match kind {
            // An argument of the vertex function, not its `[[stage_in]]`.
            ReflectedKind::Buffer if vertex && argument && first_vertex_buffer.is_some_and(|first| index >= first) => {
                return Err(GpuError::Invalid(format!(
                    "{name} reads buffer {index}, where the vertex buffers bind, other than as attributes"
                )));
            }
            ReflectedKind::Buffer if vertex && vertex_buffer_indices.contains(&Some(index)) => continue,
            ReflectedKind::Buffer if index == GLOBAL_INDEX_ID.index() => Resource::GlobalIndex,
            ReflectedKind::Buffer => Resource::Buffer(
                BufferBinding::new(index)
                    .ok_or_else(|| GpuError::Invalid(format!("{name} reads buffer {index}, which is no buffer id")))?,
            ),
            ReflectedKind::Texture => Resource::Texture(texture_id()?),
            ReflectedKind::Sampler => Resource::Sampler(texture_id()?),
            ReflectedKind::Other => continue,
        };
        let read = match resource {
            Resource::GlobalIndex => None,
            Resource::Buffer(id) => Some(ShaderBinding::Buffer { id, min_size: buffer_size as u64 }),
            Resource::Texture(slot) | Resource::Sampler(slot) => {
                Some(ShaderBinding::Texture { slot, depth_compare: program.is_depth_compare(slot) })
            }
        };
        if let Some(read) = read {
            ShaderBinding::merge(&mut reads, read);
        }
        match bindings.iter_mut().find(|binding| binding.resource == resource && binding.index == index) {
            Some(binding) if vertex => binding.vertex = true,
            Some(binding) => binding.fragment = true,
            None => bindings.push(Binding { resource, index, vertex, fragment: !vertex }),
        }
    }
    Ok((bindings, reads))
}

/// A shader's vertex function, and its fragment function, if it has one.
pub(super) type Functions = (Id<dyn MTLFunction>, Option<Id<dyn MTLFunction>>);

/// Compiles the MSL of `key`'s program with its defines, in an autorelease
/// pool of its own. Fails with [`GpuError::Unsupported`] for a program
/// without MSL.
pub(super) fn compile_shader(device: &ProtocolObject<dyn MTLDevice>, key: &ShaderKey) -> Result<Functions, GpuError> {
    let program = key.program();
    let source = program.sources.msl.ok_or_else(|| GpuError::Unsupported(format!("{} has no MSL", program.name)))?;
    let text = compose(source, program)?;
    autoreleasepool(|_| {
        compile(
            device,
            program.name,
            &text,
            source.vertex_main_function,
            source.fragment_main_function,
            key.define_values().iter().map(|(name, value)| (&**name, &**value)),
            source.fast_math,
        )
    })
}

/// Compiles `source`, with `defines` as preprocessor macros and with fast
/// math if `fast_math`, and finds its `vertex` function and its `fragment`
/// one, if named.
pub(crate) fn compile<'a>(
    device: &ProtocolObject<dyn MTLDevice>,
    name: &str,
    source: &str,
    vertex: &str,
    fragment: &str,
    defines: impl IntoIterator<Item = (&'a str, &'a str)>,
    fast_math: bool,
) -> Result<Functions, GpuError> {
    let (keys, values): (Vec<_>, Vec<_>) = defines
        .into_iter()
        .map(|(key, value)| (NSString::from_str(key), Retained::into_super(NSString::from_str(value))))
        .unzip();
    let keys: Vec<&NSString> = keys.iter().map(|key| &**key).collect();
    let defines: Retained<NSDictionary<NSString, NSObject>> = NSDictionary::from_retained_objects(&keys, &values);
    let options = MTLCompileOptions::new();
    // SAFETY: the dictionary maps strings to strings, as Metal expects.
    unsafe { options.setPreprocessorMacros(Some(&defines)) };
    // Fast math is Metal's default.
    if !fast_math {
        #[expect(deprecated, reason = "its replacement, mathMode, needs macOS 15 and iOS 18")]
        options.setFastMathEnabled(false);
    }
    options.setLanguageVersion(MTLLanguageVersion::Version2_4);
    // Lets the position outputs marked [[invariant]] be computed the same
    // way in every shader.
    options.setPreserveInvariance(true);

    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        .map_err(|error| GpuError::Invalid(format!("{name}: {}", error.localizedDescription())))?;
    let function = |function: &str| {
        library
            .newFunctionWithName(&NSString::from_str(function))
            .ok_or_else(|| GpuError::Invalid(format!("{name} has no function {function}")))
    };
    let vertex = function(vertex)?;
    let fragment = if fragment.is_empty() { None } else { Some(function(fragment)?) };
    Ok((vertex, fragment))
}
