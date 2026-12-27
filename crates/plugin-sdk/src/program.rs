//! Host-agnostic shader program descriptors and owned [`Program`] handles.

use std::sync::Arc;

use crate::backend::ProgramHandle;
use crate::error::{Error, Result};

/// Which shader stages read a buffer, paint parameters, or texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderStages {
    Vertex,
    Fragment,
    Both,
}

/// How a shader program receives its tile/frame projection uniforms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProjectionUniforms {
    #[default]
    None,
    PerDraw,
    Own,
}

/// Which compiled shader variants include a buffer, attribute, or texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Variants<'a> {
    #[default]
    All,
    Standing,
    PerVertex,
    Defined(&'a str),
}

/// Member type inside a shader uniform or storage block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockMemberType {
    Float,
    Int,
    Uint,
    Vec2,
    Vec3,
    Vec4,
    Mat4,
    Vec4Array(u32),
}

/// Field description inside a [`BlockDesc`].
#[derive(Clone, Copy, Debug)]
pub struct BlockMember<'a> {
    pub name: &'a str,
    pub ty: BlockMemberType,
    pub offset: u32,
}

impl<'a> BlockMember<'a> {
    #[must_use]
    pub const fn new(name: &'a str, ty: BlockMemberType, offset: u32) -> Self {
        Self { name, ty, offset }
    }
}

/// Std140/std430 buffer block layout description.
#[derive(Clone, Copy, Debug)]
pub struct BlockDesc<'a> {
    pub name: &'a str,
    pub byte_size: u32,
    pub members: &'a [BlockMember<'a>],
}

/// Binding kind for a shader buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferKind {
    Uniform,
    DrawUniform,
    Storage,
    VerticesUint,
    VerticesFloat,
}

/// Descriptor for one uniform, storage, or vertex-data buffer declared by a program.
#[derive(Clone, Copy, Debug)]
pub struct BufferDesc<'a> {
    pub name: &'a str,
    pub kind: BufferKind,
    pub slot: u32,
    pub stages: ShaderStages,
    pub variants: Variants<'a>,
    pub block: Option<BlockDesc<'a>>,
    pub storage_stride: u32,
}

/// Vertex or instance attribute data format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttributeFormat {
    Byte,
    Byte2,
    Byte3,
    Byte4,
    UByte,
    UByte2,
    UByte3,
    UByte4,
    Short,
    Short2,
    Short3,
    Short4,
    UShort,
    UShort2,
    UShort3,
    UShort4,
    Int,
    Int2,
    Int3,
    Int4,
    UInt,
    UInt2,
    UInt3,
    UInt4,
    Float,
    Float2,
    Float3,
    Float4,
    UByte4Normalized,
}

/// Vertex or instance attribute declared by a program.
#[derive(Clone, Copy, Debug)]
pub struct AttributeDesc<'a> {
    pub name: &'a str,
    pub format: AttributeFormat,
    pub variants: Variants<'a>,
}

impl<'a> AttributeDesc<'a> {
    #[must_use]
    pub const fn new(name: &'a str, format: AttributeFormat) -> Self {
        Self { name, format, variants: Variants::All }
    }

    #[must_use]
    pub const fn standing(name: &'a str, format: AttributeFormat) -> Self {
        Self { name, format, variants: Variants::Standing }
    }
}

/// How a shader samples a texture binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureRead {
    Filtered,
    Unfiltered,
    Texels,
    /// Depth texture sampled with hardware comparison filtering (shadow maps).
    DepthCompare,
}

/// Texture binding slot declared by a program.
///
/// Use [`TextureDesc::UNUSED`] for an unoccupied slot to keep binding indices
/// aligned with shader source declarations.
#[derive(Clone, Copy, Debug)]
pub struct TextureDesc<'a> {
    pub name: &'a str,
    pub read: TextureRead,
    pub stages: ShaderStages,
    pub variants: Variants<'a>,
}

impl TextureDesc<'_> {
    /// Placeholder for an unused texture slot.
    pub const UNUSED: Self =
        Self { name: "", read: TextureRead::Filtered, stages: ShaderStages::Fragment, variants: Variants::All };
}

/// GLSL ES precision qualifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlslPrecision {
    Low,
    Medium,
    High,
}

/// WGSL shader source strings.
#[derive(Clone, Copy, Debug)]
pub struct WgslSource<'a> {
    pub vertex: &'a str,
    pub fragment: &'a str,
    pub prelude: &'a str,
}

/// Metal Shading Language source strings.
///
/// The vertex and fragment functions' parameter lists end with the
/// placeholders `MLN_VERTEX_BINDINGS` and `MLN_FRAGMENT_BINDINGS`, where the
/// host puts the parameters of the buffers and textures that each stage
/// reads, `paintParams` among them, as in
/// `half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS)`.
#[derive(Clone, Copy, Debug)]
pub struct MslSource<'a> {
    pub vertex_main_function: &'a str,
    pub fragment_main_function: &'a str,
    pub source: &'a str,
    pub fast_math: bool,
}

/// HLSL 2021 source required for D3D12. Both stages see the variant's
/// defines, generated declarations, backend helpers and `shared` before
/// their own `main` entry point. Use `shared` for the struct passed from
/// the vertex stage to the pixel stage, including `SV_Position`.
///
/// `VertexInput` has a field `a_<name>` for each active attribute. Buffers
/// use their declared names. Read per-draw storage at `[ubo_index]`.
/// Matrices are column-major and transform a vector with `mul(matrix, v)`.
/// A texture named `image` becomes `image_texture`, with `image_sampler`
/// for sampled reads. If the vertex stage references `first_vertex` or
/// `first_instance`, D3D12 declares and binds the draw's base vertex and
/// first instance offsets automatically. The pixel stage returns a color
/// with `SV_Target`.
#[derive(Clone, Copy, Debug)]
pub struct HlslSource<'a> {
    pub shared: &'a str,
    pub vertex: &'a str,
    pub fragment: &'a str,
}

/// GLSL ES precision override for members of a uniform block.
#[derive(Clone, Copy, Debug)]
pub struct GlslEsMemberPrecision<'a> {
    pub block_name: &'a str,
    pub precision: GlslPrecision,
    pub member_names: &'a [&'a str],
}

/// GLSL ES precision override for vertex attributes.
#[derive(Clone, Copy, Debug)]
pub struct GlslEsAttributePrecision<'a> {
    pub precision: GlslPrecision,
    pub attribute_names: &'a [&'a str],
}

/// GLSL ES 3.00 shader source strings and precision overrides.
#[derive(Clone, Copy, Debug)]
pub struct GlslEsSource<'a> {
    pub vertex: &'a str,
    pub fragment: &'a str,
    pub member_precisions: &'a [GlslEsMemberPrecision<'a>],
    pub attribute_precisions: &'a [GlslEsAttributePrecision<'a>],
    pub highp_samplers: &'a [&'a str],
}

/// Include a Vulkan shader pack only on platforms with Vulkan support.
#[must_use]
pub const fn vulkan_pack(bytes: &[u8]) -> Option<&[u8]> {
    if cfg!(any(target_family = "wasm", all(target_vendor = "apple", not(target_os = "macos")))) {
        None
    } else {
        Some(bytes)
    }
}

/// Complete multi-backend shader program descriptor.
#[derive(Clone, Copy, Debug)]
pub struct ProgramDesc<'a> {
    pub name: &'a str,
    pub buffers: &'a [BufferDesc<'a>],
    /// The stages that read the frame's paint parameters, which the host
    /// declares to them as `paintParams`. The [fog](crate::shaders#fog)
    /// reads them in the fragment stage.
    pub paint_params: Option<ShaderStages>,
    pub projection: ProjectionUniforms,
    /// Whether the vertex stage honors `projection.depth_offset` in
    /// `applyLayerDepth` on non-globe projections (positive for a fixed `[0, 1]`
    /// viewport sublayer depth, negative to flatten clip Z to `0.0` under a
    /// per-layer viewport depth range). Requires `projection != ProjectionUniforms::None`.
    pub clip_layer_depth: bool,
    pub attributes: &'a [AttributeDesc<'a>],
    pub instance_attributes: &'a [AttributeDesc<'a>],
    pub textures: &'a [TextureDesc<'a>],
    pub properties: &'a [&'a str],
    pub wgsl: Option<WgslSource<'a>>,
    pub msl: Option<MslSource<'a>>,
    pub hlsl: Option<HlslSource<'a>>,
    /// Versioned Vulkan shader pack generated by `mln_glsl` for this layout.
    /// Include every projection and extra define combination the meshes use.
    pub spirv: Option<&'a [u8]>,
    pub glsl_es: Option<GlslEsSource<'a>>,
}

/// How many textures a program can sample: a [`TextureSlot`] is below it.
pub const MAX_TEXTURES: usize = 3;

/// The slot of one of a program's textures, from
/// [`Program::texture_slot`], which a mesh of the program binds the texture
/// at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureSlot(u32);

impl TextureSlot {
    /// The slot's number, as the host gave it.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The id that a mesh of a program binds one of the program's buffers at,
/// from [`Program::buffer_id`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferBinding(u32);

impl BufferBinding {
    /// The id's number, as the host gave it.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Owned handle to a validated host shader program.
#[derive(Clone, Debug)]
pub struct Program {
    inner: Arc<dyn ProgramHandle>,
}

impl Program {
    /// Wraps a host-provided program handle.
    #[doc(hidden)]
    #[must_use]
    pub fn from_handle(inner: Arc<dyn ProgramHandle>) -> Self {
        Self { inner }
    }

    /// Accesses the underlying host handle (for host backend downcasting).
    #[doc(hidden)]
    #[must_use]
    pub fn handle(&self) -> &dyn ProgramHandle {
        &*self.inner
    }

    /// Resolves the binding id of a named buffer declared by this program.
    pub fn buffer_id(&self, name: &str) -> Result<BufferBinding> {
        self.inner.buffer_id(name).map(BufferBinding)
    }

    /// Resolves the slot of a named texture declared by this program.
    pub fn texture_slot(&self, name: &str) -> Result<TextureSlot> {
        let slot = self.inner.texture_slot(name)?;
        if slot as usize >= MAX_TEXTURES {
            return Err(Error::invalid_argument(format!(
                "the host gave texture '{name}' slot {slot}, past the maximum ({MAX_TEXTURES})"
            )));
        }
        Ok(TextureSlot(slot))
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;

    use super::*;

    #[derive(Debug)]
    struct Slots(u32);

    impl ProgramHandle for Slots {
        fn buffer_id(&self, _: &str) -> Result<u32> {
            Ok(0)
        }

        fn texture_slot(&self, _: &str) -> Result<u32> {
            Ok(self.0)
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn texture_slots_past_the_maximum_are_rejected() {
        let slot = |host: u32| Program::from_handle(Arc::new(Slots(host))).texture_slot("image");
        assert_eq!(slot(MAX_TEXTURES as u32 - 1).map(TextureSlot::get), Ok(MAX_TEXTURES as u32 - 1));
        assert!(slot(MAX_TEXTURES as u32).is_err());
        assert!(slot(u32::MAX).is_err());
    }
}
