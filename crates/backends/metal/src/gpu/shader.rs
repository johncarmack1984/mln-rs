//! Shader compilation, declarative binding tables, and vertex descriptors.

use mln_gfx::gpu::validation::ShaderBinding;
use mln_gfx::gpu::{GpuError, ShaderKey, VertexBufferLayout, VertexStep};
use mln_gfx::shaders::bindings::GLOBAL_INDEX_ID;
use mln_gfx::shaders::program::{BufferKind, Program};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{NSObject, ProtocolObject};
use objc2_foundation::{NSDictionary, NSString};
use objc2_metal::{
    MTLCompileOptions, MTLDevice, MTLFunction, MTLLanguageVersion, MTLLibrary, MTLVertexDescriptor,
    MTLVertexStepFunction,
};

use super::conv::vertex_format;
use super::{MAX_BUFFERS, Resource, ShaderTable, Slot};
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

/// The attribute indexes that `function`, a vertex function, reads, by bit.
pub(super) fn active_attributes(function: &ProtocolObject<dyn MTLFunction>) -> u32 {
    function.vertexAttributes().map_or(0, |attributes| {
        attributes
            .iter()
            .filter(|attribute| attribute.isActive())
            .fold(0, |active, attribute| active | 1 << attribute.attributeIndex())
    })
}

/// Derives what `key`'s shaders read, and at which Metal argument-table slots,
/// from the program declarations (matching `shaders::declarations`).
pub(super) fn shader_table(key: &ShaderKey, has_fragment: bool) -> ShaderTable {
    let mut bindings: Vec<(Resource, Slot)> = Vec::new();
    let mut reads: Vec<ShaderBinding> = Vec::new();
    let mut global_vertex = false;
    let mut global_fragment = false;
    let mut push = |resource: Resource, index: usize, vertex: bool, fragment: bool| {
        if !vertex && !fragment {
            return;
        }
        match bindings.iter_mut().find(|(bound, _)| *bound == resource) {
            Some((_, slot)) => {
                slot.vertex |= vertex;
                slot.fragment |= fragment;
            }
            None => bindings.push((resource, Slot { index, vertex, fragment })),
        }
    };
    for buffer in key.buffers() {
        let vertex = buffer.stages.vertex();
        let fragment = buffer.stages.fragment() && has_fragment;
        if !vertex && !fragment {
            continue;
        }
        if matches!(buffer.kind, BufferKind::Storage { .. }) {
            global_vertex |= vertex;
            global_fragment |= fragment;
        }
        push(Resource::Buffer(buffer.id), buffer.id.index(), vertex, fragment);
        ShaderBinding::merge(&mut reads, ShaderBinding::Buffer { id: buffer.id, min_size: buffer.min_size() as u64 });
    }
    if global_vertex || global_fragment {
        push(Resource::GlobalIndex, GLOBAL_INDEX_ID.index(), global_vertex, global_fragment);
    }
    for (slot, texture) in key.textures() {
        let vertex = texture.stages.vertex();
        let fragment = texture.stages.fragment() && has_fragment;
        if !vertex && !fragment {
            continue;
        }
        let index = slot.index();
        push(Resource::Texture(slot), index, vertex, fragment);
        if texture.sampled() {
            push(Resource::Sampler(slot), index, vertex, fragment);
        }
        ShaderBinding::merge(&mut reads, ShaderBinding::Texture { slot, depth_compare: texture.is_depth_compare() });
    }
    ShaderTable { bindings, reads }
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
fn compile<'a>(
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
