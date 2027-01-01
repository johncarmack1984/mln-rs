//! Descriptor sets shared by Vulkan and D3D12. A layer storage buffer
//! and a layer uniform can have the same logical id in different programs.
//! Each has its own binding because the descriptor type is fixed by the layout.

use crate::gpu::GpuError;
use crate::shaders::bindings::{
    BUFFER_IDS, BufferBinding, FIRST_UNIFORM_ID, FIRST_VERTICES_ID, GLOBAL_INDEX_ID, MAX_TEXTURES, TextureSlot,
    VERTEX_DRAW_ID, VERTICES_SLOTS,
};
use crate::shaders::program::{BufferKind, Program, ProgramBuffer};

/// The descriptor sets of a pipeline layout, by set index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DescriptorSetType {
    Global,
    Layer,
    DrawableUniform,
    DrawableImage,
}

impl DescriptorSetType {
    pub const COUNT: usize = 4;
    pub const ALL: [DescriptorSetType; Self::COUNT] = [
        DescriptorSetType::Global,
        DescriptorSetType::Layer,
        DescriptorSetType::DrawableUniform,
        DescriptorSetType::DrawableImage,
    ];

    /// The descriptor set in Vulkan and register space in D3D12.
    #[must_use]
    pub const fn set_index(self) -> u32 {
        self as u32
    }

    /// The logical buffer id at a descriptor binding of this set.
    #[must_use]
    pub fn buffer_id(self, binding: u32) -> Option<BufferBinding> {
        let binding = binding as usize;
        match self {
            Self::Global => GLOBAL_UNIFORMS.buffer(binding),
            Self::Layer => LAYER_STORAGE.buffer(binding).or_else(|| LAYER_UNIFORMS.buffer(binding)),
            Self::DrawableUniform => DRAW_UNIFORMS.buffer(binding).or_else(|| VERTICES.buffer(binding)),
            Self::DrawableImage => None,
        }
    }

    /// The buffers of the type's sets; none for the image set.
    #[must_use]
    pub const fn buffer_shape(self) -> BufferSetShape {
        match self {
            DescriptorSetType::Global => BufferSetShape { storage: 0, uniform: GLOBAL_UNIFORM_COUNT, vertex: 0 },
            DescriptorSetType::Layer => {
                BufferSetShape { storage: LAYER_STORAGE_COUNT, uniform: LAYER_UNIFORM_COUNT, vertex: 0 }
            }
            DescriptorSetType::DrawableUniform => {
                BufferSetShape { storage: 0, uniform: DRAWABLE_UNIFORM_COUNT, vertex: DRAWABLE_VERTEX_COUNT }
            }
            DescriptorSetType::DrawableImage => BufferSetShape { storage: 0, uniform: 0, vertex: 0 },
        }
    }
}

/// The descriptors of a buffer set: `storage` storage buffers from binding
/// 0, then `uniform` uniform buffers, then `vertex` storage buffers that bind
/// vertex buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferSetShape {
    pub storage: usize,
    pub uniform: usize,
    pub vertex: usize,
}

impl BufferSetShape {
    /// How many bindings the set has.
    #[must_use]
    pub const fn len(self) -> usize {
        self.storage + self.uniform + self.vertex
    }

    /// Whether the set has no bindings.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Whether `binding` is a storage buffer's, rather than a uniform
    /// buffer's.
    #[must_use]
    pub const fn is_storage(self, binding: usize) -> bool {
        binding < self.storage || binding >= self.storage + self.uniform
    }
}

/// The uniform buffers of the global set, bound at their ids: the paint
/// parameters and the global index.
pub const GLOBAL_UNIFORM_COUNT: usize = GLOBAL_INDEX_ID.index() + 1;

/// The storage buffers of the layer set: the bindings from 0
/// (`layerSSBOStartId` in the GLSL), for the ids from [`VERTEX_DRAW_ID`] up
/// to that of the storage buffer that both stages read.
pub const LAYER_STORAGE_COUNT: usize = FIRST_UNIFORM_ID.index() + 1 - VERTEX_DRAW_ID.index();
/// The uniform buffers of the layer set: the bindings from
/// `LAYER_STORAGE_COUNT` (`layerUBOStartId` in the GLSL).
pub const LAYER_UNIFORM_COUNT: usize = BUFFER_IDS - FIRST_UNIFORM_ID.index();

/// The uniform buffers of the drawable set: the bindings from 0
/// (`drawableUBOStartId` in the GLSL).
pub const DRAWABLE_UNIFORM_COUNT: usize = BUFFER_IDS - VERTEX_DRAW_ID.index();

/// The vertex buffers of the drawable set, which the pulled shaders read as
/// storage buffers: the bindings after its uniform buffers, for the ids
/// from [`FIRST_VERTICES_ID`].
pub const DRAWABLE_VERTEX_COUNT: usize = VERTICES_SLOTS;

/// The number of texture slots in the image set.
pub const IMAGE_TEXTURE_COUNT: usize = MAX_TEXTURES;
/// Preserve the first three texture and sampler bindings in compiled plugin
/// shaders. Additional texture and sampler pairs follow those six bindings.
pub const IMAGE_SAMPLER_START: usize = 3;

/// A contiguous run of logical buffer ids with the same descriptor type.
struct BufferRange {
    first_id: usize,
    first_binding: usize,
    count: usize,
}

impl BufferRange {
    fn binding(&self, id: BufferBinding) -> Option<u32> {
        let offset = id.index().checked_sub(self.first_id)?;
        (offset < self.count).then_some((self.first_binding + offset) as u32)
    }

    fn buffer(&self, binding: usize) -> Option<BufferBinding> {
        let offset = binding.checked_sub(self.first_binding)?;
        if offset >= self.count {
            return None;
        }
        BufferBinding::new(self.first_id + offset)
    }
}

const GLOBAL_UNIFORMS: BufferRange = BufferRange { first_id: 0, first_binding: 0, count: GLOBAL_UNIFORM_COUNT };
const LAYER_STORAGE: BufferRange =
    BufferRange { first_id: VERTEX_DRAW_ID.index(), first_binding: 0, count: LAYER_STORAGE_COUNT };
const LAYER_UNIFORMS: BufferRange =
    BufferRange { first_id: FIRST_UNIFORM_ID.index(), first_binding: LAYER_STORAGE_COUNT, count: LAYER_UNIFORM_COUNT };
const DRAW_UNIFORMS: BufferRange =
    BufferRange { first_id: VERTEX_DRAW_ID.index(), first_binding: 0, count: DRAWABLE_UNIFORM_COUNT };
const VERTICES: BufferRange = BufferRange {
    first_id: FIRST_VERTICES_ID.index(),
    first_binding: DRAWABLE_UNIFORM_COUNT,
    count: DRAWABLE_VERTEX_COUNT,
};

/// The descriptor for a buffer, if its id is valid for its kind.
#[must_use]
pub fn buffer_binding(buffer: &ProgramBuffer) -> Option<(DescriptorSetType, u32)> {
    let (set, range) = match buffer.kind {
        BufferKind::Uniform(_) if buffer.id.index() < GLOBAL_UNIFORM_COUNT => {
            (DescriptorSetType::Global, GLOBAL_UNIFORMS)
        }
        BufferKind::Uniform(_) => (DescriptorSetType::Layer, LAYER_UNIFORMS),
        BufferKind::Storage { .. } => (DescriptorSetType::Layer, LAYER_STORAGE),
        BufferKind::DrawUniform(_) => (DescriptorSetType::DrawableUniform, DRAW_UNIFORMS),
        BufferKind::Vertices(_) => (DescriptorSetType::DrawableUniform, VERTICES),
    };
    Some((set, range.binding(buffer.id)?))
}

/// The binding in the image set of the program's texture at `slot`.
#[must_use]
pub const fn image_texture_binding(slot: TextureSlot) -> u32 {
    let index = slot.index();
    if index < IMAGE_SAMPLER_START { index as u32 } else { (index * 2) as u32 }
}

/// The binding in the image set of the sampler of the program's texture at
/// `slot`.
#[must_use]
pub const fn image_sampler_binding(slot: TextureSlot) -> u32 {
    let index = slot.index();
    if index < IMAGE_SAMPLER_START { (IMAGE_SAMPLER_START + index) as u32 } else { (index * 2 + 1) as u32 }
}

/// The size of the push constants of the general pipeline layout: the
/// drawable's index into its layer's consolidated buffers (`int ubo_index`).
pub const UBO_INDEX_PUSH_CONSTANT_SIZE: u32 = size_of::<u32>() as u32;

/// What a descriptor binding in the shared layout names: a buffer by its id,
/// or a texture or its sampler by the texture's slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Resource {
    Buffer(BufferBinding),
    Texture(TextureSlot),
    Sampler(TextureSlot),
}

/// The set and resource of `binding` in `set` of the shared layout: the
/// inverse of the `*_binding` functions. `None` for an unknown set or a
/// binding past its set's range.
#[must_use]
pub fn resource(set: u32, binding: u32) -> Option<(DescriptorSetType, Resource)> {
    let set = *DescriptorSetType::ALL.get(set as usize)?;
    let resource = match set {
        DescriptorSetType::DrawableImage => {
            let slot = TextureSlot::all()
                .find(|&slot| image_texture_binding(slot) == binding || image_sampler_binding(slot) == binding)?;
            if image_texture_binding(slot) == binding { Resource::Texture(slot) } else { Resource::Sampler(slot) }
        }
        _ => Resource::Buffer(set.buffer_id(binding)?),
    };
    Some((set, resource))
}

/// The set and resource of `binding` in `set` of the shared layout, checked
/// against `program`'s declared textures.
pub fn resource_for(program: &Program, set: u32, binding: u32) -> Result<(DescriptorSetType, Resource), GpuError> {
    let Some((set_type, resource)) = resource(set, binding) else {
        return Err(GpuError::invalid(format!("{}: no binding {binding} in descriptor set {set}", program.name)));
    };
    if let Resource::Texture(slot) | Resource::Sampler(slot) = resource {
        match program.textures.get(slot.index()) {
            Some(texture) if !texture.is_unused() => {}
            _ => {
                return Err(GpuError::invalid(format!("{}: no texture at slot {slot} of set {set}", program.name)));
            }
        }
    }
    Ok((set_type, resource))
}
