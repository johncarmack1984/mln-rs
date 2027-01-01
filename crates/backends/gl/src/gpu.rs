//! The [`Gpu`] interface on OpenGL.

mod elements;
mod helpers;

use std::any::Any;
use std::ops::{Deref, DerefMut, RangeInclusive};
#[cfg(not(target_family = "wasm"))]
use std::sync::Arc;

#[cfg(not(target_family = "wasm"))]
use glow::HasContext;
use mln_gfx::Size;
use mln_gfx::gpu::validation::{
    self, BindingsTags, BufferInfo, GeometryTags, LayoutTags, Lookup, PipelineTags, SamplerInfo, ShaderBinding,
    TextureInfo, no_pass, open_pass,
};
use mln_gfx::gpu::{
    BindingsDesc, BindingsId, BufferDesc, BufferId, BufferRange, BufferUsage, Caps, ClipDepthRange, CompileJob, Draw,
    DrawOffsets, FixedState, FramebufferOrigin, GeometryDesc, GeometryId, Gpu, GpuError, Id as _, IdData, LoadOp,
    PassDesc, PassState, PipelineDesc, PipelineId, ReadbackId, ResourceId, SampleCounts, SamplerId, ShaderId,
    ShaderKey, SlotMap, StencilClearMethod, StoreOp, TextureDesc, TextureFormat, TextureId, TextureRegion,
    TextureUsage, VertexBufferLayout, VertexStep, Wait,
};
use mln_gfx::shaders::bindings::{BlockBinding, BufferBinding, TextureSlot};
use mln_gfx::shaders::block::{MemberType, UniformBlock};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::{BufferKind, PROJECTION, Projection};
use mln_gfx::texture2d::{MAX_ACTIVE_TEXTURE_UNITS, SamplerState};
use mln_gfx::types::TextureFilterType;
use mln_gfx::util_hash::HashMap;
#[cfg(all(unix, not(target_vendor = "apple"), not(target_os = "android")))]
use mln_gfx::video::DmaBufPlane;
#[cfg(any(target_os = "android", target_env = "ohos"))]
use mln_gfx::video::YuvColor;
#[cfg(all(unix, not(target_vendor = "apple")))]
use mln_gfx::video::{GpuFrame, ImportedPlanes, PlaneLayout};

use self::elements::{Buffer, BufferObject, Elements, ElementsId};
#[cfg(not(target_family = "wasm"))]
pub(crate) use self::helpers::mesa_version;
pub(crate) use self::helpers::read_pixels;
use self::helpers::{
    attribute_pointers, buffer_target, build_error, delete_buffer, delete_program, delete_vertex_arrays,
    discarded_attachments, set_state, take_errors, texture_format,
};
use crate::bytes::Bytes;
use crate::custom_layer::{CustomLayerEncoder, CustomLayerPass, lend_context};
use crate::enums::{self, AttributeFormat};
#[cfg(target_arch = "wasm32")]
use crate::glow;
use crate::renderer_backend::GlContext;
use crate::shaders::declarations::{self, Stage, default_flat_uniform};
use crate::shaders::precision;
#[cfg(not(target_family = "wasm"))]
use crate::shaders::shader_source::uniform_block;
use crate::shaders::shader_source::{StorageWindows, compose};
use crate::state::State;
#[cfg(not(target_family = "wasm"))]
use crate::types::FenceID;
use crate::types::{
    BufferID, FramebufferID, Gl, ProgramID, RenderbufferID, SamplerID, ShaderID, TextureID, UniformLocationID,
    VertexArrayID,
};
#[cfg(all(unix, not(target_vendor = "apple"), not(target_os = "android")))]
use crate::video_import::DmaBufImages;

/// `GL_TEXTURE_MAX_ANISOTROPY_EXT` (`EXT_texture_filter_anisotropic`).
const TEXTURE_MAX_ANISOTROPY: u32 = 0x84FE;
/// `GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT` (`EXT_texture_filter_anisotropic`).
const MAX_TEXTURE_MAX_ANISOTROPY: u32 = 0x84FF;

/// A backend-owned GL attachment object deleted when its [`TextureId`] goes.
#[derive(Clone, Copy)]
enum OwnedGlObject {
    Texture(TextureID),
    Renderbuffer(RenderbufferID),
}

/// What a texture is to GL.
enum Object {
    /// A texture, which the backend deletes with its texture if it made it
    /// (`owned`).
    Texture { name: TextureID, owned: bool },
    /// A multisampled renderbuffer owned by the backend.
    Renderbuffer { name: RenderbufferID },
    /// A host `WebGLTexture`, imported for rendering into a framebuffer. The
    /// host owns it, so the backend never deletes it.
    #[cfg(target_family = "wasm")]
    WebTexture(web_sys::WebGlTexture),
    /// An attachment of a framebuffer made elsewhere, `None` for the
    /// default framebuffer, which passes draw into as it is.
    Framebuffer(Option<FramebufferID>),
    /// A texture over a plane of a video frame that the backend imported,
    /// a `GL_TEXTURE_EXTERNAL_OES` one if `external`. Destroying it deletes
    /// the GL texture and defers dropping `lease` until the next flush's
    /// fence completes.
    #[cfg(all(unix, not(target_vendor = "apple")))]
    Video { name: TextureID, external: bool, lease: mln_gfx::gpu::GpuImage },
}

impl Object {
    /// The GL texture, unless it is a renderbuffer, a framebuffer's attachment,
    /// or a host WebGL texture outside `glow`'s table.
    fn name(&self) -> Option<TextureID> {
        match *self {
            Object::Texture { name, .. } => Some(name),
            Object::Renderbuffer { .. } => None,
            #[cfg(target_family = "wasm")]
            Object::WebTexture(_) => None,
            Object::Framebuffer(_) => None,
            #[cfg(all(unix, not(target_vendor = "apple")))]
            Object::Video { name, .. } => Some(name),
        }
    }

    /// The GL texture or renderbuffer that the backend made, which it deletes.
    fn owned(&self) -> Option<OwnedGlObject> {
        match *self {
            Object::Texture { name, owned: true } => Some(OwnedGlObject::Texture(name)),
            Object::Renderbuffer { name } => Some(OwnedGlObject::Renderbuffer(name)),
            #[cfg(all(unix, not(target_vendor = "apple")))]
            Object::Video { name, .. } => Some(OwnedGlObject::Texture(name)),
            _ => None,
        }
    }

    /// Whether it is a `GL_TEXTURE_EXTERNAL_OES` texture.
    #[cfg(not(target_family = "wasm"))]
    fn external(&self) -> bool {
        match *self {
            #[cfg(all(unix, not(target_vendor = "apple")))]
            Object::Video { external, .. } => external,
            _ => false,
        }
    }
}

struct Texture {
    object: Object,
    size: Size,
    format: TextureFormat,
    usage: TextureUsage,
    mipmapped: bool,
    sample_count: u8,
}

struct Sampler {
    object: SamplerID,
    /// Non-mipmapped twin used when a mipmapped sampler is bound to a
    /// single-level texture, so drivers such as older Mesa llvmpipe do not
    /// apply anisotropic multi-tap filtering on level 0.
    unmipmapped: Option<SamplerID>,
    /// Whether this sampler performs hardware depth comparison.
    compare: bool,
}

/// A uniform or storage block of a program.
pub(crate) struct Block {
    /// The uniform or storage buffer id it reads, which is its binding
    /// point.
    pub(crate) id: BlockBinding,
    /// `GL_UNIFORM_BLOCK_DATA_SIZE` (or the declared block byte size when
    /// lowered to default-block uniforms).
    #[cfg(not(target_family = "wasm"))]
    pub(crate) size: usize,
    /// How this block receives data at draw time.
    backing: BlockBacking,
}

impl Block {
    /// The storage element stride in bytes when this block reads a storage
    /// buffer, or `None` when it reads a uniform buffer.
    fn element_size(&self) -> Option<usize> {
        match &self.backing {
            #[cfg(not(target_family = "wasm"))]
            BlockBacking::Ubo { elements } => elements.as_ref().map(|e| e.size),
            BlockBacking::Uniforms { element_size, .. } => *element_size,
        }
    }
}

/// How a [`Block`] is bound or uploaded to GL.
enum BlockBacking {
    /// Backed by a `GL_UNIFORM_BUFFER` binding point.
    #[cfg(not(target_family = "wasm"))]
    Ubo {
        /// Where the block holds a window of a storage buffer's elements, its
        /// elements; `None` where it reads a uniform buffer.
        elements: Option<BlockElements>,
    },
    /// Lowered to default-block GLSL uniforms whose active members are
    /// uploaded individually (zero UBOs).
    Uniforms {
        /// Storage element stride in bytes when this block reads a storage
        /// buffer, or `None` when it reads a uniform buffer.
        element_size: Option<usize>,
        fields: Vec<UniformField>,
        /// Word-level mirror of the last uploaded values for `fields`
        /// (concatenated in `fields` order). Empty until the first upload.
        last_words: Vec<u32>,
        last_upload: Option<UniformStamp>,
    },
}

/// Identifies the exact buffer slice and content revision last uploaded to a
/// default-block uniform target of a program.
#[derive(Clone, Copy, PartialEq, Eq)]
struct UniformStamp {
    source: IdData,
    offset: usize,
    version: u64,
}

/// One active member of a default-block uniform block.
struct UniformField<L = UniformLocationID> {
    location: L,
    offset: usize,
    ty: MemberType,
}

fn member_word_len(ty: MemberType) -> usize {
    match ty {
        MemberType::Float | MemberType::Int | MemberType::Uint => 1,
        MemberType::Vec2 => 2,
        MemberType::Vec3 => 3,
        MemberType::Vec4 | MemberType::UVec4 => 4,
        MemberType::Mat4 => 16,
        MemberType::Vec4Array(n) => n * 4,
    }
}

/// The elements of a storage buffer bound one aligned element at a time.
#[cfg(not(target_family = "wasm"))]
struct BlockElements {
    /// The size of an element.
    size: usize,
    /// The aligned stride between elements in the GL buffer.
    stride: usize,
}

/// A linked program and where it reads what the bindings and vertex
/// buffers give it.
pub(crate) struct Program {
    name: &'static str,
    object: ProgramID,
    pub(crate) blocks: Vec<Block>,
    /// The slots of the textures it samples. A texture's sampler reads the
    /// texture unit of its slot.
    pub(crate) textures: Vec<TextureSlot>,
    /// Precomputed bindings checked by [`validation::check_bindings`].
    reads: Vec<ShaderBinding>,
    /// The GL location of each per-vertex attribute, by the program's
    /// location of it.
    pub(crate) vertex_locations: Vec<(u32, u32)>,
    /// The GL location of each per-instance attribute, likewise.
    instance_locations: Vec<(u32, u32)>,
}

/// A program whose stages GL compiles and links, which nothing asked the
/// outcome of yet, and its shaders, which hold a failed compile's log.
struct Build {
    object: ProgramID,
    stages: [ShaderID; 2],
}

/// The textures of a framebuffer made elsewhere, which
/// [`GlGpu::import_framebuffer`] takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FramebufferTextures {
    pub(crate) color: Option<TextureId>,
    pub(crate) depth_stencil: Option<TextureId>,
}

impl Program {
    /// The GL location of the attribute at the program's `location`, which
    /// steps by `step`.
    fn location(&self, step: VertexStep, location: u32) -> Option<u32> {
        let locations = match step {
            VertexStep::Vertex => &self.vertex_locations,
            VertexStep::Instance => &self.instance_locations,
        };
        locations.iter().find(|&&(attribute, _)| attribute == location).map(|&(_, gl_location)| gl_location)
    }
}

struct Pipeline {
    program: ProgramID,
    state: FixedState,
    tags: PipelineTags,
}

/// Where a draw reads a uniform block from.
enum BlockRange {
    /// `size` bytes from `offset` of a uniform buffer (`gl_buffer` is `None`
    /// when the backend uploads uniform blocks as default-block uniforms).
    Uniform {
        buffer: BufferId,
        #[cfg(not(target_family = "wasm"))]
        gl_buffer: Option<BufferID>,
        offset: u64,
        #[cfg(not(target_family = "wasm"))]
        size: u64,
    },
    /// The element at the draw's global index of a storage buffer's
    /// elements, from element `first`, in the window that holds it.
    Element { elements: ElementsId, first: u64 },
}

struct BoundBlock {
    /// The block's binding point.
    #[cfg(not(target_family = "wasm"))]
    id: BlockBinding,
    range: BlockRange,
    /// The size of the block.
    #[cfg(not(target_family = "wasm"))]
    size: usize,
}

/// A texture a draw samples, at the texture unit of its id.
struct TextureBinding {
    unit: u32,
    /// The GL texture, `None` for a framebuffer's attachment.
    texture: Option<TextureID>,
    /// Whether the texture is a `GL_TEXTURE_EXTERNAL_OES` one.
    #[cfg(not(target_family = "wasm"))]
    external: bool,
    sampler: SamplerID,
}

/// What a program's draws bind: its uniform blocks and textures.
struct Bindings {
    blocks: Vec<BoundBlock>,
    textures: Vec<TextureBinding>,
    /// Whether a block reads an element of a storage buffer, which the
    /// global index picks.
    elements: bool,
    tags: BindingsTags,
}

impl Bindings {
    /// Binds the uniform blocks of `program` for a draw at `global_index`,
    /// uploading the storage buffers' `elements` they read. When `rebind` is
    /// false, only per-draw storage elements (`BlockRange::Element`) are
    /// updated; unchanged uniform blocks and textures are skipped. `gl`'s
    /// context is current, with the state `state`, `uploads` hands it the
    /// elements' bytes, and `spaced` is the scratch [`Elements::upload`]
    /// spaces them out in.
    fn bind(
        &self,
        (gl, state, uploads): (&Gl, &mut State, Bytes<'_>),
        (buffers, elements, spaced): (&mut SlotMap<BufferId, Buffer>, &mut SlotMap<ElementsId, Elements>, &mut Vec<u8>),
        program: &mut Program,
        global_index: u32,
        rebind: bool,
    ) -> Result<(), GpuError> {
        #[cfg(target_family = "wasm")]
        let _ = (uploads, spaced);
        state.use_program(gl, Some(program.object));
        for (block, of) in self.blocks.iter().zip(&mut program.blocks) {
            match (&block.range, &mut of.backing) {
                (BlockRange::Uniform { .. }, _) if !rebind => {}
                #[cfg(not(target_family = "wasm"))]
                (BlockRange::Uniform { buffer, gl_buffer: Some(object), offset, size }, BlockBacking::Ubo { .. }) => {
                    let entry = buffers.get_mut(*buffer).ok_or_else(|| GpuError::unknown_id("buffer"))?;
                    // SAFETY: the context is current; `bind_uniform_buffer_range` follows.
                    unsafe { entry.ensure_allocated(gl, state) };
                    state.bind_uniform_buffer_range(gl, block.id, *object, *offset as i32, *size as i32);
                }
                #[cfg(not(target_family = "wasm"))]
                (BlockRange::Element { elements: key, first }, BlockBacking::Ubo { elements: Some(of) }) => {
                    let elements = elements.get_mut(*key).ok_or_else(|| GpuError::unknown_id("buffer"))?;
                    let object = elements.upload((gl, state, uploads), spaced, of.size, of.stride)?;
                    let index = *first + u64::from(global_index);
                    let offset = index * of.stride as u64;
                    state.bind_uniform_buffer_range(gl, block.id, object, offset as i32, block.size as i32);
                }
                (
                    BlockRange::Uniform { buffer, offset, .. },
                    BlockBacking::Uniforms { element_size: None, fields, last_words, last_upload },
                ) => {
                    let entry = buffers.get(*buffer).ok_or_else(|| GpuError::unknown_id("buffer"))?;
                    let offset = *offset as usize;
                    let stamp = UniformStamp { source: buffer.data(), offset, version: entry.version };
                    if *last_upload != Some(stamp) {
                        let bytes = entry.contents.get(offset..).unwrap_or(&[]);
                        let mut sink = gl;
                        // SAFETY: `program.object` is in use and `fields` belong to it.
                        unsafe { upload_struct_fields(&mut sink, fields, bytes, last_words) };
                        *last_upload = Some(stamp);
                    }
                }
                (
                    BlockRange::Element { elements: key, first },
                    BlockBacking::Uniforms { element_size: Some(element_size), fields, last_words, last_upload },
                ) => {
                    let entry = elements.get(*key).ok_or_else(|| GpuError::unknown_id("buffer"))?;
                    let index = (*first + u64::from(global_index)) as usize;
                    let offset = index.saturating_mul(*element_size);
                    let stamp = UniformStamp { source: key.data(), offset, version: entry.version };
                    if *last_upload != Some(stamp) {
                        let bytes = entry.data.get(offset..).unwrap_or(&[]);
                        let mut sink = gl;
                        // SAFETY: `program.object` is in use and `fields` belong to it.
                        unsafe { upload_struct_fields(&mut sink, fields, bytes, last_words) };
                        *last_upload = Some(stamp);
                    }
                }
                _ => return Err(GpuError::unknown_id("shader")),
            }
        }
        if rebind {
            for binding in &self.textures {
                #[cfg(not(target_family = "wasm"))]
                match binding.texture {
                    Some(texture) if binding.external => state.bind_external_texture(gl, binding.unit, Some(texture)),
                    texture => state.bind_texture(gl, binding.unit, texture),
                }
                #[cfg(target_family = "wasm")]
                state.bind_texture(gl, binding.unit, binding.texture);
                state.bind_sampler(gl, binding.unit, Some(binding.sampler));
            }
        }
        Ok(())
    }
}

/// Destination for default-block uniform uploads (`&Gl` in production, a
/// recorder in unit tests).
trait UniformSink {
    type Location;

    /// # Safety
    ///
    /// The GL context is current and `location` belongs to the active program
    /// with the matching GLSL type.
    unsafe fn uniform_1_f32(&mut self, location: &Self::Location, x: f32);
    unsafe fn uniform_1_i32(&mut self, location: &Self::Location, x: i32);
    unsafe fn uniform_1_u32(&mut self, location: &Self::Location, x: u32);
    unsafe fn uniform_2_f32(&mut self, location: &Self::Location, x: f32, y: f32);
    unsafe fn uniform_3_f32(&mut self, location: &Self::Location, x: f32, y: f32, z: f32);
    unsafe fn uniform_4_f32(&mut self, location: &Self::Location, x: f32, y: f32, z: f32, w: f32);
    unsafe fn uniform_4_u32(&mut self, location: &Self::Location, x: u32, y: u32, z: u32, w: u32);
    unsafe fn uniform_4_f32_slice(&mut self, location: &Self::Location, values: &[f32]);
    unsafe fn uniform_matrix_4_f32_slice(&mut self, location: &Self::Location, values: &[f32]);
}

impl UniformSink for &Gl {
    type Location = UniformLocationID;

    unsafe fn uniform_1_f32(&mut self, location: &UniformLocationID, x: f32) {
        // SAFETY: caller's preconditions.
        unsafe { (*self).uniform_1_f32(Some(location), x) };
    }

    unsafe fn uniform_1_i32(&mut self, location: &UniformLocationID, x: i32) {
        // SAFETY: caller's preconditions.
        unsafe { (*self).uniform_1_i32(Some(location), x) };
    }

    unsafe fn uniform_1_u32(&mut self, location: &UniformLocationID, x: u32) {
        // SAFETY: caller's preconditions.
        unsafe { (*self).uniform_1_u32(Some(location), x) };
    }

    unsafe fn uniform_2_f32(&mut self, location: &UniformLocationID, x: f32, y: f32) {
        // SAFETY: caller's preconditions.
        unsafe { (*self).uniform_2_f32(Some(location), x, y) };
    }

    unsafe fn uniform_3_f32(&mut self, location: &UniformLocationID, x: f32, y: f32, z: f32) {
        // SAFETY: caller's preconditions.
        unsafe { (*self).uniform_3_f32(Some(location), x, y, z) };
    }

    unsafe fn uniform_4_f32(&mut self, location: &UniformLocationID, x: f32, y: f32, z: f32, w: f32) {
        // SAFETY: caller's preconditions.
        unsafe { (*self).uniform_4_f32(Some(location), x, y, z, w) };
    }

    unsafe fn uniform_4_u32(&mut self, location: &UniformLocationID, x: u32, y: u32, z: u32, w: u32) {
        // SAFETY: caller's preconditions.
        unsafe { (*self).uniform_4_u32(Some(location), x, y, z, w) };
    }

    unsafe fn uniform_4_f32_slice(&mut self, location: &UniformLocationID, values: &[f32]) {
        // SAFETY: caller's preconditions.
        unsafe { (*self).uniform_4_f32_slice(Some(location), values) };
    }

    unsafe fn uniform_matrix_4_f32_slice(&mut self, location: &UniformLocationID, values: &[f32]) {
        // SAFETY: caller's preconditions.
        unsafe { (*self).uniform_matrix_4_f32_slice(Some(location), false, values) };
    }
}

fn words_changed(cached: &mut [u32], words: &[u32], has_last: bool) -> bool {
    if has_last && cached == words {
        return false;
    }
    cached.copy_from_slice(words);
    true
}

/// Uploads each active `field` of a default-block uniform block from `bytes`
/// (zero-padded if shorter) to the program in use, skipping any field whose
/// bit pattern matches `last_words`.
///
/// # Safety
///
/// The context is current and every `field.location` belongs to the program
/// in use with the matching GLSL type.
unsafe fn upload_struct_fields<S: UniformSink>(
    sink: &mut S,
    fields: &[UniformField<S::Location>],
    bytes: &[u8],
    last_words: &mut Vec<u32>,
) {
    let has_last = !last_words.is_empty();
    // Fast path for the common Mercator projection block: one `mat4` at byte 0.
    if let [field] = fields
        && field.ty == MemberType::Mat4
        && field.offset == 0
        && let Some(prefix) = bytes.get(..64)
        && let Ok(mat) = bytemuck::try_cast_slice::<u8, u32>(prefix)
    {
        if has_last && last_words.as_slice() == mat {
            return;
        }
        if has_last {
            last_words.copy_from_slice(mat);
        } else {
            last_words.extend_from_slice(mat);
        }
        // SAFETY: caller's preconditions.
        unsafe { sink.uniform_matrix_4_f32_slice(&field.location, bytemuck::cast_slice(mat)) };
        return;
    }
    if !has_last {
        let total_words = fields.iter().map(|f| member_word_len(f.ty)).sum();
        last_words.resize(total_words, 0);
    }
    let aligned_words = bytemuck::try_cast_slice::<u8, u32>(&bytes[..bytes.len() & !3]).ok();
    let word = |off: usize| -> u32 {
        if let Some(words) = aligned_words
            && off.is_multiple_of(4)
        {
            return words.get(off >> 2).copied().unwrap_or(0);
        }
        bytes.get(off..off + 4).and_then(|s| <[u8; 4]>::try_from(s).ok()).map_or(0, u32::from_ne_bytes)
    };
    let mut cursor = 0;
    for field in fields {
        let word_len = member_word_len(field.ty);
        let Some(cached) = last_words.get_mut(cursor..cursor + word_len) else {
            break;
        };
        cursor += word_len;
        let loc = &field.location;
        let off = field.offset;
        // SAFETY: caller's preconditions.
        unsafe {
            match field.ty {
                MemberType::Float => {
                    let w = word(off);
                    if words_changed(cached, &[w], has_last) {
                        sink.uniform_1_f32(loc, f32::from_bits(w));
                    }
                }
                MemberType::Int => {
                    let w = word(off);
                    if words_changed(cached, &[w], has_last) {
                        sink.uniform_1_i32(loc, w as i32);
                    }
                }
                MemberType::Uint => {
                    let w = word(off);
                    if words_changed(cached, &[w], has_last) {
                        sink.uniform_1_u32(loc, w);
                    }
                }
                MemberType::Vec2 => {
                    let w = [word(off), word(off + 4)];
                    if words_changed(cached, &w, has_last) {
                        sink.uniform_2_f32(loc, f32::from_bits(w[0]), f32::from_bits(w[1]));
                    }
                }
                MemberType::Vec3 => {
                    let w = [word(off), word(off + 4), word(off + 8)];
                    if words_changed(cached, &w, has_last) {
                        sink.uniform_3_f32(loc, f32::from_bits(w[0]), f32::from_bits(w[1]), f32::from_bits(w[2]));
                    }
                }
                MemberType::Vec4 => {
                    let w = [word(off), word(off + 4), word(off + 8), word(off + 12)];
                    if words_changed(cached, &w, has_last) {
                        sink.uniform_4_f32(
                            loc,
                            f32::from_bits(w[0]),
                            f32::from_bits(w[1]),
                            f32::from_bits(w[2]),
                            f32::from_bits(w[3]),
                        );
                    }
                }
                MemberType::UVec4 => {
                    let w = [word(off), word(off + 4), word(off + 8), word(off + 12)];
                    if words_changed(cached, &w, has_last) {
                        sink.uniform_4_u32(loc, w[0], w[1], w[2], w[3]);
                    }
                }
                MemberType::Mat4 => {
                    let slice = bytes.get(off..).unwrap_or(&[]);
                    with_u32_words(slice, 16, |words| {
                        if words_changed(cached, words, has_last) {
                            sink.uniform_matrix_4_f32_slice(loc, bytemuck::cast_slice(words));
                        }
                    });
                }
                MemberType::Vec4Array(n) => {
                    let slice = bytes.get(off..).unwrap_or(&[]);
                    with_u32_words(slice, n * 4, |words| {
                        if words_changed(cached, words, has_last) {
                            sink.uniform_4_f32_slice(loc, bytemuck::cast_slice(words));
                        }
                    });
                }
            }
        }
    }
}

/// Calls `f` with `count` 4-byte native-endian words from `bytes`, zero-copy
/// when aligned and long enough, otherwise zero-padded in a stack or heap
/// buffer.
fn with_u32_words(bytes: &[u8], count: usize, f: impl FnOnce(&[u32])) {
    const STACK: usize = 256;
    if let Some(prefix) = bytes.get(..count * 4)
        && let Ok(slice) = bytemuck::try_cast_slice::<u8, u32>(prefix)
    {
        f(slice);
        return;
    }
    let fill = |buf: &mut [u32]| {
        for (slot, &chunk) in buf.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *slot = u32::from_ne_bytes(chunk);
        }
    };
    if count <= STACK {
        let mut buf = [0u32; STACK];
        fill(&mut buf[..count]);
        f(&buf[..count]);
    } else {
        let mut buf = vec![0u32; count];
        fill(&mut buf);
        f(&buf);
    }
}

/// A vertex attribute as `glVertexAttribPointer` takes it.
struct AttributePointer {
    location: u32,
    buffer: BufferID,
    format: AttributeFormat,
    stride: i32,
    offset: i32,
    divisor: u32,
}

/// The vertex buffers and index buffer of draws, and a vertex array for
/// each base vertex and first instance they draw from, which OpenGL ES 3.0
/// draws don't take, so the attributes start at them.
struct Geometry {
    /// The shader whose program's attribute locations the vertex arrays
    /// take.
    shader: ShaderId,
    layouts: Vec<VertexBufferLayout>,
    has_instance_attributes: bool,
    vertex_buffers: Vec<(BufferId, BufferID, u64)>,
    index_buffer: (BufferId, BufferID),
    vertex_arrays: Vec<(DrawOffsets, VertexArrayID)>,
    tags: GeometryTags,
}

/// Destination framebuffer for an open pass's MSAA resolve blit.
#[derive(Clone, Copy)]
struct PassResolve {
    framebuffer: Option<FramebufferID>,
    /// Lazily cached single-sampled FBO matching the MSAA color format, used
    /// when resolving into a default framebuffer that may lack alpha
    /// (GLES 3.0 / WebGL2 forbid multisampled format-converting blits).
    intermediate: Option<FramebufferID>,
}

/// Lazily cached single-sampled color FBO for two-step MSAA resolves into
/// default framebuffers whose format may differ from the MSAA renderbuffer's.
#[derive(Clone, Copy)]
struct ResolveScratch {
    framebuffer: FramebufferID,
    renderbuffer: RenderbufferID,
    size: Size,
    format: TextureFormat,
}

/// The open pass, and what the draws in it set so far. The context is
/// current while it is open, for its draws.
///
/// The geometry key includes its base vertex and first instance.
struct OpenPass {
    state: PassState<(GeometryId, DrawOffsets)>,
    framebuffer: Option<FramebufferID>,
    /// Whether the pass names a color and a depth-stencil attachment.
    attachments: (bool, bool),
    /// What the pass does with its color attachment when it ends.
    color_store: StoreOp,
    /// Single-sampled resolve target to blit into when the pass ends.
    resolve: Option<PassResolve>,
    /// The depth/stencil attachments of `framebuffer` that the pass discards
    /// when it ends, for `glInvalidateFramebuffer`.
    discards: Vec<u32>,
    /// The attachments' ids (including any resolve target).
    textures: Vec<TextureId>,
    /// The attachments destroyed while the pass draws into them, whose
    /// framebuffers, and GL objects if the backend made them, go when it
    /// ends: deleting an attachment of the bound framebuffer detaches it.
    destroyed: Vec<(TextureId, Option<OwnedGlObject>)>,
}

/// Whether `renderer` names an Adreno 3xx GPU, either directly
/// (`"Adreno (TM) 308"`) or wrapped by ANGLE
/// (`"ANGLE (Qualcomm, Adreno (TM) 308, OpenGL ES 3.0 ...)"`).
fn is_adreno_3xx(renderer: &str) -> bool {
    let mut rest = renderer;
    while let Some((_, after)) = rest.split_once("Adreno") {
        let digits = after.trim_start();
        let digits = digits.strip_prefix("(TM)").unwrap_or(digits).trim_start();
        let bytes = digits.as_bytes();
        if bytes.len() >= 3
            && bytes[0] == b'3'
            && bytes[1].is_ascii_digit()
            && bytes[2].is_ascii_digit()
            && !bytes.get(3).is_some_and(u8::is_ascii_digit)
        {
            return true;
        }
        rest = after;
    }
    false
}

/// Returns the best available GPU renderer identifier for `context`.
///
/// On WebGL2, Chrome and Safari mask `GL_RENDERER` to `"WebKit WebGL"` (or
/// empty) and expose the GPU through `WEBGL_debug_renderer_info`. Query
/// `UNMASKED_RENDERER_WEBGL` only for those placeholders so Firefox (including
/// Resist Fingerprinting, which reports `"Mozilla"`) avoids triggering the
/// deprecated extension warning.
fn renderer_string(context: &GlContext) -> String {
    // SAFETY: the context is current.
    let renderer = unsafe { context.gl().get_parameter_string(glow::RENDERER) };
    #[cfg(target_family = "wasm")]
    if renderer.is_empty() || renderer == "WebKit WebGL" {
        const UNMASKED_RENDERER_WEBGL: u32 = 0x9246;
        let webgl2 = context.webgl2();
        if webgl2.get_extension("WEBGL_debug_renderer_info").ok().flatten().is_some()
            && let Ok(value) = webgl2.get_parameter(UNMASKED_RENDERER_WEBGL)
            && let Some(unmasked) = value.as_string()
            && !unmasked.is_empty()
        {
            return unmasked;
        }
    }
    renderer
}

/// Driver-specific workarounds derived once from `GL_RENDERER` and
/// `GL_VERSION` when a [`GlGpu`] starts.
#[derive(Clone, Copy, Debug)]
struct GlQuirks {
    /// Before Mesa 25.1, `llvmpipe` picks too coarse a mip when it samples
    /// anisotropically, which blurs even a texture drawn at its own size, so
    /// its samplers take no anisotropy.
    coarse_anisotropy: bool,
    /// Whether each program link is flushed before the program draws.
    ///
    /// Adreno 3xx drivers (seen on an Adreno 308, Android 11) can draw a
    /// program's instances wrong for the rest of the context's life when
    /// the program links and draws instanced in the same submission. On
    /// some launches but not others, most of the fill-extrusion walls go
    /// missing. Neither GL errors nor the readable state show it, and any
    /// flush or finish in between prevents it. See
    /// <https://github.com/maplibre/mln-rs/issues/1754>.
    flushes_after_link: bool,
    /// On macOS VMs (`AppleParavirtDevice`), ANGLE's Metal backend can
    /// return zeroed pixels when reading from a color-only readback FBO
    /// immediately after drawing to a separate FBO without a `glFinish`.
    finish_before_readback: bool,
    /// Whether a pass invalidates only the depth or stencil that it clears,
    /// and keeps what it loads even where it doesn't store it.
    ///
    /// Adreno drivers (seen on an Adreno 619, Android 15) can let a pass's
    /// invalidation of a whole depth-stencil texture reach the passes before
    /// it in the same flush: a pass that loads the texture, between one that
    /// clears and stores it and one that loads it and discards it, tests
    /// against depth that isn't the clear's. A layer composite that draws
    /// with the frame's depth then draws nothing. A flush between the passes
    /// prevents it, as does keeping either the depth or the stencil.
    keeps_loaded_depth_stencil: bool,
    /// Whether the driver builds a program inside the calls that start its
    /// build, though it has `KHR_parallel_shader_compile`.
    ///
    /// Mesa (seen on iris, Mesa 26.0) compiles and links inside
    /// `glCompileShader` and `glLinkProgram`, and gives only what its
    /// drivers compile after them to other threads.
    builds_inside_calls: bool,
}

impl GlQuirks {
    fn from_driver(renderer: &str, vendor_info: &str) -> Self {
        #[cfg(not(target_family = "wasm"))]
        let coarse_anisotropy =
            renderer.contains("llvmpipe") && mesa_version(vendor_info).is_some_and(|version| version < (25, 1));
        #[cfg(target_family = "wasm")]
        let coarse_anisotropy = false;
        let flushes_after_link = is_adreno_3xx(renderer);
        let finish_before_readback =
            cfg!(target_os = "macos") && (renderer.contains("ANGLE") || renderer.contains("Paravirt"));
        let keeps_loaded_depth_stencil = renderer.starts_with("Adreno");
        #[cfg(not(target_family = "wasm"))]
        let builds_inside_calls = mesa_version(vendor_info).is_some();
        #[cfg(target_family = "wasm")]
        let builds_inside_calls = {
            let _ = vendor_info;
            false
        };
        Self {
            coarse_anisotropy,
            flushes_after_link,
            finish_before_readback,
            keeps_loaded_depth_stencil,
            builds_inside_calls,
        }
    }
}

/// A [`Gpu`] on an OpenGL ES 3.0, WebGL2 or desktop OpenGL 3.3 context,
/// which it makes current inside each call.
///
/// GL keeps a deleted object until the commands so far are done with it,
/// so destroying a resource deletes its GL objects at once, with the
/// context current.
///
/// What a pass draws is stored bottom row first, as GL stores it, so its
/// scissors, and readbacks, which count rows from the top, are flipped. A
/// texture's written rows read back in the other order.
///
/// A storage buffer is a uniform buffer of its elements, of the size the
/// shader's block reads, so bindings bind one from a whole number of
/// elements.
///
/// A readback reads the texels at once, since GL runs the commands before
/// it first: a texture of 8-bit red or RGBA texels, which GL reads as RGBA.
pub struct GlGpu {
    context: GlContext,
    /// `GL_RENDERER`: the name of the GL implementation.
    renderer: String,
    #[cfg(not(target_family = "wasm"))]
    desktop: bool,
    /// Whether the context has `glInvalidateFramebuffer`, which passes
    /// discard their depth and stencil with: OpenGL ES 3.0 and WebGL2 do,
    /// desktop OpenGL from 4.3 or with `ARB_invalidate_subdata`.
    invalidates: bool,
    caps: Caps,
    /// The most anisotropy that samplers filter with: 1 without
    /// `EXT_texture_filter_anisotropic`, or where it blurs.
    max_anisotropy: f32,
    /// The widths that lines may be drawn at.
    line_widths: RangeInclusive<f32>,
    /// The vertex array bound outside draws, which takes the index buffers
    /// that writes bind, made by the first call that makes the context
    /// current.
    vertex_array: Option<VertexArrayID>,
    buffers: SlotMap<BufferId, Buffer>,
    /// The storage buffers' elements.
    elements: SlotMap<ElementsId, Elements>,
    /// Scratch for the storage buffers' elements spaced out for an upload,
    /// where their windows space them.
    spaced: Vec<u8>,
    textures: SlotMap<TextureId, Texture>,
    samplers: SlotMap<SamplerId, Sampler>,
    shaders: SlotMap<ShaderId, Program>,
    /// The build of each key that `prepare_shader` started, until the
    /// `create_shader` of the key takes it.
    prepared: HashMap<ShaderKey, Build>,
    /// Whether GL builds programs off the renderer thread after the calls
    /// that start a build return: a browser WebGL 2 context (whose GPU
    /// process compiles and links asynchronously even without
    /// `KHR_parallel_shader_compile`), or a native context with
    /// `KHR_parallel_shader_compile`, unless its driver builds inside the
    /// calls all the same (`GlQuirks::builds_inside_calls`). Any other
    /// context builds them one after another, inside those calls or before
    /// it answers the first question about any of them, so builds started
    /// ahead of their draws would only move the wait, and add to it the
    /// builds of the programs that no draw comes to use.
    builds_ahead: bool,
    layout_tags: LayoutTags,
    pipelines: SlotMap<PipelineId, Pipeline>,
    bindings: SlotMap<BindingsId, Bindings>,
    geometries: SlotMap<GeometryId, Geometry>,
    /// What the live pipelines, bindings and geometry were made of.
    dependents: validation::Dependents,
    /// Whether the default framebuffer is known to preserve destination alpha.
    default_framebuffer_has_alpha: bool,
    /// The framebuffer of each pair of attachments a pass has drawn into,
    /// or a readback has read.
    framebuffers: HashMap<(Option<TextureId>, Option<TextureId>), FramebufferID>,
    /// Reusable framebuffer for copying from host textures (`write_texture_from_gpu`)
    /// without per-frame FBO creation or completeness stalls.
    copy_framebuffer: Option<FramebufferID>,
    /// Lazily cached single-sampled FBO for two-step MSAA resolves into
    /// default framebuffers whose format may lack alpha.
    resolve_scratch: Option<ResolveScratch>,
    pass: Option<OpenPass>,
    /// The texels each readback read.
    readbacks: SlotMap<ReadbackId, Vec<u8>>,
    /// How storage buffers bind as `std140` uniform blocks: packed 16 KiB
    /// windows on modern WebGL2 (capped to 2 KiB on Adreno 3xx), or one
    /// element per uniform block on native OpenGL / OpenGL ES.
    storage_windows: StorageWindows,
    /// Driver-specific workarounds detected at context creation.
    quirks: GlQuirks,
    /// The share-group device, when created from one, used to drain textures
    /// retired by [`crate::GlImage::owned`].
    #[cfg(not(target_family = "wasm"))]
    device: Option<crate::device::Device>,
    /// Dynamic GPU image leases copied since the last [`flush`](Gpu::flush),
    /// fenced together once per submission instead of flushing per copy.
    #[cfg(not(target_family = "wasm"))]
    pending_frame_images: Vec<mln_gfx::gpu::GpuImage>,
    /// Dynamic GPU image batches held until their submission fence completes.
    #[cfg(not(target_family = "wasm"))]
    in_flight_images: Vec<(FenceID, Vec<mln_gfx::gpu::GpuImage>)>,
    /// The time queries of each pass, where the context has them.
    #[cfg(feature = "bench")]
    timer: Option<crate::bench::Timer>,
    /// The display's dmabuf imports, loaded by the first video frame in a
    /// dmabuf: `None` where the display imports none.
    #[cfg(all(unix, not(target_vendor = "apple"), not(target_os = "android")))]
    dma_buf_images: std::cell::OnceCell<Option<DmaBufImages>>,
}

/// MSAA sample counts supported across color and depth-stencil renderbuffers.
///
/// Queries per-format sample counts rather than inferring from `GL_MAX_SAMPLES`,
/// since implementations with sparse support (for example 4× only) round lower
/// requested counts up when allocating a renderbuffer.
fn supported_sample_counts(context: &GlContext, desktop: bool, has_internalformat_query: bool) -> SampleCounts {
    const FORMATS: [u32; 2] = [glow::RGBA8, glow::DEPTH24_STENCIL8];

    #[cfg(target_family = "wasm")]
    {
        use wasm_bindgen::JsCast as _;
        let _ = (desktop, has_internalformat_query);
        let webgl2 = context.webgl2();
        let mut supported = SampleCounts::ONE.with(2).with(4).with(8);
        for format in FORMATS {
            let mut format_counts = SampleCounts::ONE;
            if let Ok(value) = webgl2.get_internalformat_parameter(glow::RENDERBUFFER, format, glow::SAMPLES)
                && let Some(array) = value.dyn_ref::<js_sys::Int32Array>()
            {
                for sample in array.to_vec() {
                    if let Ok(count) = u8::try_from(sample)
                        && matches!(count, 2 | 4 | 8)
                    {
                        format_counts = format_counts.with(count);
                    }
                }
            }
            supported = supported.intersection(format_counts);
        }
        supported
    }

    #[cfg(not(target_family = "wasm"))]
    {
        let gl = context.gl();
        // SAFETY: the context is current; `glGetInternalformativ` is core in
        // OpenGL ES 3.0 and desktop OpenGL 4.2 / `GL_ARB_internalformat_query`.
        unsafe {
            let max_samples = gl.get_parameter_i32(glow::MAX_SAMPLES);
            if !desktop || has_internalformat_query {
                let mut supported = SampleCounts::ONE.with(2).with(4).with(8);
                for format in FORMATS {
                    let mut count = [0i32];
                    gl.get_internal_format_i32_slice(glow::RENDERBUFFER, format, glow::NUM_SAMPLE_COUNTS, &mut count);
                    let mut format_counts = SampleCounts::ONE;
                    if count[0] > 0 {
                        let mut samples = vec![0i32; count[0] as usize];
                        gl.get_internal_format_i32_slice(glow::RENDERBUFFER, format, glow::SAMPLES, &mut samples);
                        for sample in samples {
                            if sample <= max_samples
                                && let Ok(count) = u8::try_from(sample)
                                && matches!(count, 2 | 4 | 8)
                            {
                                format_counts = format_counts.with(count);
                            }
                        }
                    }
                    supported = supported.intersection(format_counts);
                }
                let _ = take_errors(gl);
                return supported;
            }
            let mut supported = SampleCounts::ONE;
            for count in [2u8, 4, 8] {
                if i32::from(count) <= max_samples {
                    supported = supported.with(count);
                }
            }
            supported
        }
    }
}

impl GlGpu {
    /// A backend on a context of its own in `device`'s share group.
    #[cfg(test)]
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn new(device: &crate::device::Device) -> Result<GlGpu, mln_gfx::Error> {
        let (gl, platform) = device.create_context()?;
        Ok(GlGpu::on(GlContext::new(gl, platform)).with_device(device.clone()))
    }

    /// Copies `regions` from an Android `AHardwareBuffer` imported via
    /// `EGL_ANDROID_image_native_buffer`, waiting on its optional sync fd.
    #[cfg(target_os = "android")]
    fn copy_from_android_hardware_buffer(
        &mut self,
        dest: TextureID,
        source: &mln_gfx::gpu::GpuImage,
        ahb: &mln_gfx::gpu::AndroidHardwareBufferImage,
        regions: &[mln_gfx::gpu::TextureCopy],
    ) -> Result<(), GpuError> {
        use std::ffi::c_void;
        use std::os::fd::IntoRawFd as _;

        use khronos_egl as egl;

        const NATIVE_BUFFER_ANDROID: egl::Enum = 0x3140;
        const IMAGE_PRESERVED: egl::Int = 0x30D2;
        const SYNC_NATIVE_FENCE: egl::Enum = 0x3144;
        const SYNC_NATIVE_FENCE_FD: egl::Int = 0x3145;

        type GetNativeClientBuffer = unsafe extern "system" fn(*const c_void) -> *mut c_void;
        type CreateImage =
            unsafe extern "system" fn(*mut c_void, *mut c_void, egl::Enum, *mut c_void, *const egl::Int) -> *mut c_void;
        type DestroyImage = unsafe extern "system" fn(*mut c_void, *mut c_void) -> egl::Boolean;
        type ImageTargetTexture2D = unsafe extern "system" fn(u32, *mut c_void);
        type CreateSync = unsafe extern "system" fn(*mut c_void, egl::Enum, *const egl::Int) -> *mut c_void;
        type WaitSync = unsafe extern "system" fn(*mut c_void, *mut c_void, egl::Int) -> egl::Int;
        type DestroySync = unsafe extern "system" fn(*mut c_void, *mut c_void) -> egl::Boolean;

        struct AhbProcs {
            get_client_buf: GetNativeClientBuffer,
            create_img: CreateImage,
            destroy_img: DestroyImage,
            bind_img: ImageTargetTexture2D,
            sync: Option<(CreateSync, WaitSync, DestroySync)>,
        }

        static PROCS: std::sync::OnceLock<Option<AhbProcs>> = std::sync::OnceLock::new();

        let Some(device) = self.device.clone() else {
            return Err(GpuError::unsupported("OpenGL AHardwareBuffer import requires an EGL device"));
        };
        let (egl_lib, display) = device.display();
        let procs = PROCS
            .get_or_init(|| {
                let lookup = |name: &str| egl_lib.get_proc_address(name).map(|f| f as *const c_void);
                // SAFETY: EGL extension function pointers loaded from the active EGL library.
                unsafe {
                    let get_client_buf = std::mem::transmute::<*const c_void, GetNativeClientBuffer>(lookup(
                        "eglGetNativeClientBufferANDROID",
                    )?);
                    let create_img = std::mem::transmute::<*const c_void, CreateImage>(lookup("eglCreateImageKHR")?);
                    let destroy_img = std::mem::transmute::<*const c_void, DestroyImage>(lookup("eglDestroyImageKHR")?);
                    let bind_img = std::mem::transmute::<*const c_void, ImageTargetTexture2D>(lookup(
                        "glEGLImageTargetTexture2DOES",
                    )?);
                    let sync = lookup("eglCreateSyncKHR")
                        .zip(lookup("eglWaitSyncKHR"))
                        .zip(lookup("eglDestroySyncKHR"))
                        .map(|((c, w), d)| {
                            (
                                std::mem::transmute::<*const c_void, CreateSync>(c),
                                std::mem::transmute::<*const c_void, WaitSync>(w),
                                std::mem::transmute::<*const c_void, DestroySync>(d),
                            )
                        });
                    Some(AhbProcs { get_client_buf, create_img, destroy_img, bind_img, sync })
                }
            })
            .as_ref()
            .ok_or_else(|| GpuError::unsupported("EGL lacks Android hardware buffer image import extensions"))?;
        let sync_fd = ahb
            .dup_sync_fd()
            .map_err(|e| GpuError::invalid(format!("duplicating AHardwareBuffer sync_fd failed: {e}")))?;
        let sync_fns = if sync_fd.is_some() {
            Some(procs.sync.ok_or_else(|| GpuError::unsupported("EGL lacks native fence sync extensions"))?)
        } else {
            None
        };
        let (get_client_buf, create_img, destroy_img, bind_img) =
            (procs.get_client_buf, procs.create_img, procs.destroy_img, procs.bind_img);

        self.current(|gpu| {
            if let (Some(fd), Some((create_sync, wait_sync, destroy_sync))) = (sync_fd, sync_fns) {
                let raw = fd.into_raw_fd();
                let attrs = [SYNC_NATIVE_FENCE_FD, raw, egl::NONE];
                // SAFETY: `raw` is a valid sync fd; EGL takes ownership on success.
                let sync = unsafe { create_sync(display.as_ptr(), SYNC_NATIVE_FENCE, attrs.as_ptr()) };
                if sync.is_null() {
                    // SAFETY: EGL did not take ownership of `raw`.
                    unsafe { libc::close(raw) };
                    return Err(GpuError::invalid("eglCreateSyncKHR failed for AHardwareBuffer sync_fd"));
                }
                // SAFETY: current context waits on the imported fence, then destroys handle.
                unsafe {
                    wait_sync(display.as_ptr(), sync, 0);
                    destroy_sync(display.as_ptr(), sync);
                }
            }

            let fbo = if let Some(fbo) = gpu.copy_framebuffer {
                fbo
            } else {
                // SAFETY: context is current.
                let fbo = unsafe { gpu.context.gl().create_framebuffer() }.map_err(GpuError::invalid)?;
                gpu.copy_framebuffer = Some(fbo);
                fbo
            };
            // SAFETY: `ahb` holds a live `AHardwareBuffer*`.
            let client = unsafe { get_client_buf(ahb.buffer() as *const c_void) };
            if client.is_null() {
                return Err(GpuError::invalid("eglGetNativeClientBufferANDROID returned null"));
            }
            let attrs = [IMAGE_PRESERVED, egl::TRUE as egl::Int, egl::NONE];
            // SAFETY: `client` is valid for `display`.
            let egl_image = unsafe {
                create_img(display.as_ptr(), std::ptr::null_mut(), NATIVE_BUFFER_ANDROID, client, attrs.as_ptr())
            };
            if egl_image.is_null() {
                return Err(GpuError::invalid("eglCreateImageKHR failed for AHardwareBuffer"));
            }

            let (gl, state) = gpu.context.parts();
            // SAFETY: context is current.
            let temp_tex = match unsafe { gl.create_texture() } {
                Ok(t) => t,
                Err(e) => {
                    // SAFETY: clean up `egl_image`.
                    unsafe { destroy_img(display.as_ptr(), egl_image) };
                    return Err(GpuError::invalid(e));
                }
            };
            state.activate_texture(gl, 0, Some(temp_tex));
            // SAFETY: `temp_tex` is bound to `GL_TEXTURE_2D` and `egl_image` is live.
            unsafe { bind_img(glow::TEXTURE_2D, egl_image) };
            state.bind_framebuffer(gl, Some(fbo));
            // SAFETY: attaching the EGLImage-backed texture to our copy FBO.
            unsafe {
                gl.framebuffer_texture_2d(
                    glow::FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::TEXTURE_2D,
                    Some(temp_tex),
                    0,
                );
            }
            state.activate_texture(gl, 0, Some(dest));
            for copy in regions {
                let r = copy.source;
                // SAFETY: `fbo` has the RGBA8 AHardwareBuffer attached and `dest` is bound.
                unsafe {
                    gl.copy_tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        copy.x as i32,
                        copy.y as i32,
                        r.x as i32,
                        r.y as i32,
                        r.size.width as i32,
                        r.size.height as i32,
                    );
                }
            }
            // SAFETY: detach FBO and destroy temporary GL texture and EGLImage;
            // the AHardwareBuffer lease is fenced at the end of the frame.
            unsafe {
                gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, None, 0);
                state.forget_texture(temp_tex);
                gl.delete_texture(temp_tex);
                destroy_img(display.as_ptr(), egl_image);
            }
            gpu.pending_frame_images.push(source.clone());
            Ok(())
        })
    }

    /// Associates this backend with `device` so retired owned images are
    /// deleted on its active GL context.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn with_device(mut self, device: crate::device::Device) -> Self {
        self.device = Some(device);
        self
    }

    /// A backend on `context`.
    pub(crate) fn on(mut context: GlContext) -> GlGpu {
        context.make_current();
        let gl = context.gl();
        #[cfg(not(target_family = "wasm"))]
        let desktop = !gl.version().is_embedded;
        #[cfg(target_family = "wasm")]
        let desktop = false;
        // SAFETY: the context is current, and the parameters and the
        // capability are GL ES 3.0's or desktop OpenGL 3.0's.
        let (caps, max_anisotropy, line_widths, renderer, invalidates, quirks, builds_ahead) = unsafe {
            #[cfg(not(target_family = "wasm"))]
            if desktop {
                // OpenGL ES encodes what it writes to an sRGB framebuffer as
                // sRGB; desktop OpenGL only with this.
                gl.enable(glow::FRAMEBUFFER_SRGB);
            }
            let alignment = gl.get_parameter_i32(glow::UNIFORM_BUFFER_OFFSET_ALIGNMENT);
            let max_texture_size = gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE);
            let extensions = gl.supported_extensions();
            let has = |name: &str| extensions.contains(name) || extensions.contains(&format!("GL_{name}"));
            #[cfg(not(target_family = "wasm"))]
            let (invalidates, has_internalformat_query, vendor_info) = {
                let version = gl.version();
                (
                    !desktop || (version.major, version.minor) >= (4, 3) || has("ARB_invalidate_subdata"),
                    (version.major, version.minor) >= (4, 2) || has("ARB_internalformat_query"),
                    version.vendor_info.as_str(),
                )
            };
            #[cfg(target_family = "wasm")]
            let (invalidates, has_internalformat_query, vendor_info) = (true, false, "");
            // Mesa's software rasterizers, also under zink, whose renderer
            // names the Vulkan device it runs on.
            let renderer = renderer_string(&context);
            let quirks = GlQuirks::from_driver(&renderer, vendor_info);
            let max_anisotropy = if has("EXT_texture_filter_anisotropic") && !quirks.coarse_anisotropy {
                gl.get_parameter_f32(MAX_TEXTURE_MAX_ANISOTROPY).max(1.0)
            } else {
                1.0
            };
            // Desktop OpenGL draws into half floats without an extension.
            let half_float_render_targets =
                desktop || has("EXT_color_buffer_half_float") || has("EXT_color_buffer_float");
            #[cfg(not(target_family = "wasm"))]
            let line_widths = {
                let mut line_widths = [1.0f32; 2];
                gl.get_parameter_f32_slice(glow::ALIASED_LINE_WIDTH_RANGE, &mut line_widths);
                line_widths
            };
            #[cfg(target_family = "wasm")]
            let line_widths = [1.0f32; 2];
            // A forward-compatible desktop context (and browser WebGL2, which
            // uses quad outlines to preserve shader tile clipping) draws no
            // wide lines.
            #[cfg(not(target_family = "wasm"))]
            let forward_compatible = desktop
                && gl.get_parameter_i32(glow::CONTEXT_FLAGS) as u32 & glow::CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT != 0;
            #[cfg(target_family = "wasm")]
            let forward_compatible = false;
            let max_line_width =
                if forward_compatible || cfg!(target_family = "wasm") { 1.0 } else { line_widths[1].max(1.0) };
            let sample_counts = supported_sample_counts(&context, desktop, has_internalformat_query);
            let caps = Caps {
                buffer_offset_alignment: alignment.max(1) as u32,
                max_texture_size: max_texture_size.max(0) as u32,
                half_float_render_targets,
                clip_depth: ClipDepthRange::NegativeOneToOne,
                framebuffer_origin: FramebufferOrigin::BottomLeft,
                stencil_clear: StencilClearMethod::Draw,
                cpu_rasterizer: renderer.contains("llvmpipe") || renderer.contains("softpipe"),
                max_line_width,
                binds_vertex_buffers: false,
                shader_tile_clip: cfg!(target_family = "wasm"),
                sample_counts,
            };
            let builds_ahead = (cfg!(target_family = "wasm")
                || has("KHR_parallel_shader_compile")
                || has("ARB_parallel_shader_compile"))
                && !quirks.builds_inside_calls;
            #[cfg(not(target_family = "wasm"))]
            if builds_ahead {
                // As many threads as the driver has for it: some start with
                // none.
                gl.max_shader_compiler_threads(u32::MAX);
            }
            (
                caps,
                max_anisotropy,
                line_widths[0].min(1.0)..=max_line_width,
                renderer,
                invalidates,
                quirks,
                builds_ahead,
            )
        };
        #[cfg(target_family = "wasm")]
        let default_framebuffer_has_alpha =
            context.webgl2().get_context_attributes().and_then(|attrs| attrs.get_alpha()).unwrap_or(true);
        // A native window can supply an RGB default framebuffer even though
        // we describe its color as RGBA. Its destination alpha always reads as one.
        #[cfg(not(target_family = "wasm"))]
        let default_framebuffer_has_alpha = false;
        #[cfg(feature = "bench")]
        let timer = crate::bench::Timer::new(gl, caps.cpu_rasterizer);
        context.done_current();
        #[cfg(target_family = "wasm")]
        let storage_windows = StorageWindows::DefaultUniforms;
        #[cfg(not(target_family = "wasm"))]
        let storage_windows = StorageWindows::Single;
        GlGpu {
            context,
            renderer,
            #[cfg(not(target_family = "wasm"))]
            desktop,
            invalidates,
            caps,
            max_anisotropy,
            line_widths,
            vertex_array: None,
            buffers: SlotMap::with_key(),
            elements: SlotMap::with_key(),
            spaced: Vec::new(),
            textures: SlotMap::with_key(),
            samplers: SlotMap::with_key(),
            shaders: SlotMap::with_key(),
            prepared: HashMap::default(),
            builds_ahead,
            layout_tags: LayoutTags::default(),
            pipelines: SlotMap::with_key(),
            bindings: SlotMap::with_key(),
            geometries: SlotMap::with_key(),
            dependents: validation::Dependents::default(),
            default_framebuffer_has_alpha,
            framebuffers: HashMap::default(),
            copy_framebuffer: None,
            resolve_scratch: None,
            pass: None,
            readbacks: SlotMap::with_key(),
            storage_windows,
            quirks,
            #[cfg(not(target_family = "wasm"))]
            device: None,
            #[cfg(not(target_family = "wasm"))]
            pending_frame_images: Vec::new(),
            #[cfg(not(target_family = "wasm"))]
            in_flight_images: Vec::new(),
            #[cfg(feature = "bench")]
            timer,
            #[cfg(all(unix, not(target_vendor = "apple"), not(target_os = "android")))]
            dma_buf_images: std::cell::OnceCell::new(),
        }
    }

    /// Overrides storage window layout for unit tests.
    #[cfg(test)]
    pub(crate) fn set_storage_windows(&mut self, windows: StorageWindows) {
        self.storage_windows = windows;
    }

    /// Has the context current until the returned guard drops.
    pub(crate) fn enter(&mut self) -> CurrentGpu<'_> {
        self.context.make_current();
        CurrentGpu(self)
    }

    /// Runs `f` with the context current, with the vertex array of calls
    /// outside draws bound. What `f` binds, the open pass's next draw binds
    /// again.
    fn current<T>(&mut self, f: impl FnOnce(&mut GlGpu) -> T) -> T {
        let mut current = self.enter();
        let gpu = &mut *current;
        if let Some(pass) = &mut gpu.pass {
            pass.state.forget();
        }
        if gpu.vertex_array.is_none() {
            // SAFETY: the context is current. A failure leaves no vertex
            // array bound, which GL reports at the draws.
            gpu.vertex_array = unsafe { gpu.context.gl().create_vertex_array() }.ok();
        }
        let (gl, state) = gpu.context.parts();
        state.bind_vertex_array(gl, gpu.vertex_array);
        f(gpu)
    }

    /// Runs `delete`, which deletes GL objects, with the context current.
    /// It binds nothing, so the open pass's state stays.
    fn delete(&mut self, delete: impl FnOnce(&Gl, &mut State)) {
        let mut current = self.enter();
        let (gl, state) = current.context.parts();
        delete(gl, state);
    }

    /// The context the `GlGpu` calls.
    #[cfg(any(test, target_family = "wasm"))]
    pub(crate) fn context(&self) -> &GlContext {
        &self.context
    }

    /// The context the `GlGpu` calls, which its targets make current around
    /// their own calls to it.
    pub(crate) fn context_mut(&mut self) -> &mut GlContext {
        &mut self.context
    }

    /// `GL_RENDERER`: the name of the GL implementation.
    pub(crate) fn renderer_name(&self) -> &str {
        &self.renderer
    }

    /// Ends a lend of the `GlGpu` (`GlScope`): on a context that a host
    /// draws on too, what the host draws samples with its textures' own
    /// parameters. Elsewhere the samplers stay bound for the next frame,
    /// and code that the backend lends the context to unbinds them first
    /// (`lend_context`, an overlay). In debug builds, logs an error GL
    /// recorded, which waits for GL to run every call so far.
    pub(crate) fn end_frame(&mut self) {
        self.current(|gpu| {
            #[cfg(not(target_family = "wasm"))]
            if let Some(device) = &gpu.device {
                device.drain_retired_textures(gpu.context.gl());
            }
            let shared = gpu.context.shared_with_host();
            let (gl, state) = gpu.context.parts();
            if shared {
                state.unbind_samplers(gl);
            }
            #[cfg(target_family = "wasm")]
            gl.flush_cmds();
        });
    }

    /// The textures of a dmabuf video frame's planes, each over an
    /// `EGLImage` of a one- or two-channel DRM format that a
    /// `GL_TEXTURE_2D` texture samples, which hold `lease` while they live.
    #[cfg(all(unix, not(target_vendor = "apple"), not(target_os = "android")))]
    fn import_dma_buf(
        &mut self,
        fourcc: u32,
        modifier: u64,
        size: Size,
        planes: &[DmaBufPlane],
        lease: &mln_gfx::gpu::GpuImage,
    ) -> Result<(PlaneLayout, Vec<TextureId>), GpuError> {
        let (layout, formats) = mln_gfx::video::validate_dma_buf(fourcc, modifier, size, planes.len())?;
        let created = self.current(|gpu| {
            let images = *gpu.dma_buf_images.get_or_init(|| DmaBufImages::load(gpu.context.gl(), gpu.device.as_ref()));
            let images = images.ok_or_else(|| GpuError::unsupported("dmabufs on this EGL display"))?;
            let (gl, state) = gpu.context.parts();
            let mut created = Vec::with_capacity(formats.len());
            for (plane, fmt) in planes.iter().zip(formats) {
                let plane_size = fmt.size(size);
                let step = images.create(plane, fmt.fourcc, modifier, plane_size).and_then(|image| {
                    let texture = video_texture(gl, state, |state, texture| {
                        state.activate_texture(gl, 0, Some(texture));
                        // SAFETY: the context is current with the new texture bound.
                        unsafe {
                            image.bind();
                            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, 0);
                        }
                    })?;
                    Ok((texture, plane_size, fmt.format))
                });
                match step {
                    Ok(entry) => created.push(entry),
                    Err(error) => {
                        for (texture, ..) in created {
                            state.forget_texture(texture);
                            // SAFETY: context is current and texture was created above.
                            unsafe { gl.delete_texture(texture) };
                        }
                        return Err(error);
                    }
                }
            }
            Ok(created)
        })?;
        let usage = TextureUsage { sampled: true, ..TextureUsage::default() };
        let textures = created
            .into_iter()
            .map(|(name, plane_size, format)| {
                let object = Object::Video { name, external: false, lease: lease.clone() };
                self.textures.insert(Texture {
                    object,
                    size: plane_size,
                    format,
                    usage,
                    mipmapped: false,
                    sample_count: 1,
                })
            })
            .collect();
        Ok((layout, textures))
    }

    /// A video frame of `buffer`, an Android hardware buffer or an
    /// `OpenHarmony` native buffer, as an external texture that samples it
    /// as RGB, which holds `lease` until the GPU is done reading it. OpenGL ES
    /// only.
    #[cfg(any(target_os = "android", target_env = "ohos"))]
    fn import_external(
        &mut self,
        buffer: *mut std::ffi::c_void,
        color: YuvColor,
        lease: mln_gfx::gpu::GpuImage,
    ) -> Result<ImportedPlanes, GpuError> {
        if self.desktop {
            return Err(GpuError::unsupported("importing video frames on desktop OpenGL"));
        }
        let (name, size) = self.current(|gpu| {
            let (gl, state) = gpu.context.parts();
            crate::video_frame::import(gl, state, buffer)
        })?;
        let object = Object::Video { name, external: true, lease };
        let usage = TextureUsage { sampled: true, ..TextureUsage::default() };
        let format = TextureFormat::Rgba8Unorm;
        let texture = self.textures.insert(Texture { object, size, format, usage, mipmapped: false, sample_count: 1 });
        Ok(ImportedPlanes { layout: PlaneLayout::Rgba, planes: vec![texture], color, external: true })
    }
    #[cfg(not(target_family = "wasm"))]
    /// Takes a `GL_TEXTURE_2D` texture made elsewhere, such as a host's in
    /// the context's share group, of `desc`'s size, format, usage and mips,
    /// as a texture of this backend. Destroying it forgets it; the texture
    /// stays the caller's.
    pub(crate) fn import_texture(&mut self, texture: TextureID, desc: &TextureDesc<'_>) -> TextureId {
        let object = Object::Texture { name: texture, owned: false };
        let (size, format, usage, mipmapped, sample_count) =
            (desc.size, desc.format, desc.usage, desc.mipmapped, desc.sample_count);
        self.textures.insert(Texture { object, size, format, usage, mipmapped, sample_count })
    }

    #[cfg(target_family = "wasm")]
    /// Takes a host `WebGLTexture` of `desc`'s size, format, usage and mips
    /// as a render-target texture of this backend. Destroying it deletes its
    /// cached framebuffers and forgets it; the texture stays the host's.
    pub(crate) fn import_web_texture(&mut self, texture: web_sys::WebGlTexture, desc: &TextureDesc<'_>) -> TextureId {
        let object = Object::WebTexture(texture);
        let (size, format, usage, mipmapped, sample_count) =
            (desc.size, desc.format, desc.usage, desc.mipmapped, desc.sample_count);
        self.textures.insert(Texture { object, size, format, usage, mipmapped, sample_count })
    }

    /// Takes a framebuffer made elsewhere, of `size` pixels, such as a
    /// window surface's default framebuffer (`None`) or a host's, as
    /// textures of this backend: its color attachment of the format
    /// `color`, which readbacks read, and its depth and stencil attachment
    /// of the format `depth_stencil`. A pass draws into them together, or
    /// into one of them alone. Destroying them forgets them; the framebuffer
    /// stays the caller's.
    pub(crate) fn import_framebuffer(
        &mut self,
        framebuffer: Option<FramebufferID>,
        size: Size,
        color: Option<TextureFormat>,
        depth_stencil: Option<TextureFormat>,
    ) -> FramebufferTextures {
        let mut attachment = |format, copy_src| {
            self.textures.insert(Texture {
                object: Object::Framebuffer(framebuffer),
                size,
                format,
                usage: TextureUsage { render_target: true, copy_src, ..TextureUsage::default() },
                mipmapped: false,
                sample_count: 1,
            })
        };
        FramebufferTextures {
            color: color.map(|format| attachment(format, true)),
            depth_stencil: depth_stencil.map(|format| attachment(format, false)),
        }
    }

    /// How many framebuffers the `GlGpu` made and keeps.
    #[cfg(test)]
    pub(crate) fn framebuffer_count(&self) -> usize {
        self.framebuffers.len()
    }

    /// An import of the GL texture of `texture`, which this backend made.
    #[cfg(test)]
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn import_again(&mut self, texture: TextureId) -> Option<TextureId> {
        let entry = self.textures.get(texture)?;
        let desc = TextureDesc {
            label: "imported",
            size: entry.size,
            format: entry.format,
            usage: entry.usage,
            mipmapped: entry.mipmapped,
            sample_count: entry.sample_count,
        };
        Some(self.import_texture(entry.object.name()?, &desc))
    }

    /// Runs `f` with the context current, and forgets the GL state after.
    #[cfg(test)]
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn with_gl<T>(&mut self, f: impl FnOnce(&Gl) -> T) -> T {
        self.current(|gpu| {
            let (gl, state) = gpu.context.parts();
            let result = f(gl);
            state.set_dirty();
            result
        })
    }

    #[cfg(not(target_family = "wasm"))]
    /// Has the commands that follow wait, on the GPU, for `fence`, a
    /// `GLsync` in the context's share group such as a host's, which it
    /// then deletes.
    pub(crate) fn wait_sync(&mut self, fence: FenceID) {
        // SAFETY: the caller's fence, in the share group, which the call
        // takes.
        self.current(|gpu| unsafe {
            gpu.context.gl().wait_sync(fence, 0, glow::TIMEOUT_IGNORED);
            gpu.context.gl().delete_sync(fence);
        });
    }

    #[cfg(not(target_family = "wasm"))]
    /// A `GLsync` that signals once the commands so far finish, flushed so
    /// that a wait for it in another context of the share group ends. The
    /// caller deletes it with [`delete_sync`](Self::delete_sync).
    pub(crate) fn fence_sync(&mut self) -> Result<FenceID, GpuError> {
        // SAFETY: the context is current; the flush sends the fence to the
        // GPU.
        self.current(|gpu| unsafe {
            let fence = gpu.context.gl().fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0).map_err(GpuError::invalid)?;
            gpu.context.gl().flush();
            Ok(fence)
        })
    }

    #[cfg(not(target_family = "wasm"))]
    /// Deletes `fence`, which [`fence_sync`](Self::fence_sync) made.
    pub(crate) fn delete_sync(&mut self, fence: FenceID) {
        // SAFETY: the fence is alive, and the call takes it.
        self.current(|gpu| unsafe { gpu.context.gl().delete_sync(fence) });
    }

    /// Whether fragment shaders default to highp floats on OpenGL ES.
    fn highp_fragment(&self) -> bool {
        // Mesa's CPU rasterizers lower mediump to half floats, which cost
        // them more instructions than highp.
        self.caps.cpu_rasterizer
    }

    /// What the program of a shader of `key` reads, whose fragment shader
    /// defaults to highp if `highp_fragment`, as
    /// [`compile`](Self::compile)'s does. Its GL program is deleted.
    #[cfg(test)]
    pub(crate) fn program(&mut self, key: &ShaderKey, highp_fragment: bool) -> Result<Program, GpuError> {
        let program = self.current(|gpu| gpu.compile(key, highp_fragment))?;
        self.delete(|gl, state| delete_program(gl, state, program.object));
        Ok(program)
    }

    /// Builds the program of `key` at once. On OpenGL ES, its fragment
    /// shader defaults to highp floats if `highp_fragment`, and to mediump
    /// otherwise.
    fn compile(&mut self, key: &ShaderKey, highp_fragment: bool) -> Result<Program, GpuError> {
        // In debug builds, drain any errors recorded before the build so
        // `build_error` attributes only this build's errors. Skip the
        // synchronous `glGetError` round-trip in release builds.
        if cfg!(debug_assertions) {
            for _error in take_errors(self.context.gl()) {}
        }
        let build = self.start_build(key, highp_fragment)?;
        let object = self.linked(key, build).map_err(|message| build_error(self.context.gl(), message))?;
        self.describe(key, object)
    }

    /// Starts the build of the program of `key`, whose fragment shader
    /// defaults to highp as [`compile`](Self::compile)'s does: compiles its
    /// stages and links them, without asking GL how either went, which
    /// would wait for it. A driver that builds on threads of its own builds
    /// on after the calls return, the stages at once.
    fn start_build(&mut self, key: &ShaderKey, highp_fragment: bool) -> Result<Build, GpuError> {
        let declared = key.program();
        let name = declared.name;
        let source = declared.sources.glsl_es.ok_or_else(|| GpuError::unsupported(format!("{name} has no GLSL ES")))?;
        // Desktop OpenGL compiles GLSL ES 3.00 only with
        // `GL_ARB_ES3_compatibility`, and every 3.3 context the GLSL 3.30
        // that the shaders are as well: what they use of GLSL ES is in it,
        // and it ignores their precision qualifiers.
        #[cfg(not(target_family = "wasm"))]
        let version = if self.desktop { "#version 330 core\n" } else { "#version 300 es\n" };
        #[cfg(target_family = "wasm")]
        let version = "#version 300 es\n";
        let defines: String =
            key.define_values().iter().flat_map(|(name, value)| ["#define ", name, " ", value, "\n"]).collect();
        let fragment_defines = if highp_fragment { "#define HIGHP_FRAGMENT\n" } else { "" };
        let windows = self.storage_windows;
        let gl = self.context.gl();
        let shader = |stage, stage_defines| {
            let text = compose(source, key, stage, &[version, &defines, stage_defines].concat(), windows)
                .map_err(|error| GpuError::invalid(format!("{name}: {error}")))?;
            let stage = match stage {
                Stage::Vertex => glow::VERTEX_SHADER,
                Stage::Fragment => glow::FRAGMENT_SHADER,
            };
            // GL makes no shader or program object only when it runs out of
            // memory or loses its context, which a later build may not.
            // SAFETY: the shader is new.
            unsafe {
                let shader: ShaderID = gl.create_shader(stage).map_err(GpuError::out_of_memory)?;
                gl.shader_source(shader, &text);
                gl.compile_shader(shader);
                Ok(shader)
            }
        };
        let vertex = shader(Stage::Vertex, "")?;
        // SAFETY: the shaders are alive and no program has them until the
        // new program does.
        unsafe {
            let made = shader(Stage::Fragment, fragment_defines).and_then(|fragment| {
                let program = gl.create_program().map_err(GpuError::out_of_memory).inspect_err(|_| {
                    gl.delete_shader(fragment);
                })?;
                Ok((fragment, program))
            });
            let (fragment, object) = made.inspect_err(|_| gl.delete_shader(vertex))?;
            gl.attach_shader(object, vertex);
            gl.attach_shader(object, fragment);
            gl.link_program(object);
            Ok(Build { object, stages: [vertex, fragment] })
        }
    }

    /// The program of `build`, the build of `key`, once it links, which
    /// this waits for, or why it doesn't: the log of a stage that doesn't
    /// compile, or else the link's. GL links no program of a stage that
    /// doesn't compile, so the link's outcome is the only one a build that
    /// works is asked for.
    #[expect(clippy::needless_pass_by_value, reason = "the build ends here: its shaders are deleted")]
    fn linked(&mut self, key: &ShaderKey, build: Build) -> Result<ProgramID, String> {
        let name = key.program().name;
        let flushes_after_link = self.quirks.flushes_after_link;
        let (gl, state) = self.context.parts();
        let Build { object, stages } = build;
        // SAFETY: the program and its shaders are alive, and the program is
        // deleted if it doesn't link.
        unsafe {
            let failure = if gl.get_program_link_status(object) {
                None
            } else {
                let stage = stages.into_iter().find(|&stage| !gl.get_shader_compile_status(stage));
                Some(match stage {
                    Some(stage) => format!("{name} doesn't compile: {}", gl.get_shader_info_log(stage)),
                    None => format!("{name} doesn't link: {}", gl.get_program_info_log(object)),
                })
            };
            for stage in stages {
                gl.delete_shader(stage);
            }
            if let Some(message) = failure {
                delete_program(gl, state, object);
                Err(message)
            } else {
                if flushes_after_link {
                    gl.flush();
                }
                Ok(object)
            }
        }
    }

    /// What the linked program `object` of `key` reads, which is deleted
    /// where it reads what the backend can't give it.
    fn describe(&mut self, key: &ShaderKey, object: ProgramID) -> Result<Program, GpuError> {
        let declared = key.program();
        let name = declared.name;
        let alignment = self.caps.buffer_offset_alignment as usize;
        let windows = self.storage_windows;
        let (gl, state) = self.context.parts();
        let mut program = Program {
            name,
            object,
            blocks: Vec::new(),
            textures: Vec::with_capacity(declared.textures.len()),
            reads: Vec::with_capacity(declared.buffers.len() + declared.textures.len()),
            vertex_locations: Vec::with_capacity(declared.attributes.len()),
            instance_locations: Vec::with_capacity(declared.instance_attributes.len()),
        };
        // A closure, so that its early returns reach the program's deletion
        // below.
        let mut describe = || -> Result<(), GpuError> {
            // SAFETY: the program is alive and linked, and the indexes and
            // names asked about are the ones it reports or its sources declare.
            unsafe {
                if windows.uses_default_uniforms() {
                    let projection = (declared.projection != Projection::None).then(|| {
                        let element_size =
                            (declared.projection == Projection::PerDraw).then_some(ProjectionUBO::BLOCK.size);
                        (PROJECTION.id, "projection", ProjectionUBO::BLOCK, element_size, true)
                    });
                    let others = declarations::blocks(declared).filter_map(|(buffer, _)| {
                        let block = buffer.block()?;
                        let element_size = match buffer.kind {
                            BufferKind::Storage { stride, .. } => Some(stride),
                            _ => None,
                        };
                        Some((buffer.id, buffer.name, block, element_size, element_size.is_some()))
                    });
                    for (binding, buffer_name, block, element_size, flat) in projection.into_iter().chain(others) {
                        let BufferBinding::Block(id) = binding else { continue };
                        let mut fields = Vec::new();
                        for member in block.members.iter().filter(|m| !precision::is_pad(m)) {
                            let uniform_name = if flat {
                                default_flat_uniform(buffer_name, member.name)
                            } else {
                                format!("{buffer_name}.{}", member.name)
                            };
                            if let Some(location) = gl.get_uniform_location(object, &uniform_name) {
                                fields.push(UniformField { location, offset: member.offset, ty: member.ty });
                            }
                        }
                        if !fields.is_empty() {
                            let min_size = element_size.unwrap_or(block.size) as u64;
                            program.reads.push(ShaderBinding::Buffer { id: id.into(), min_size });
                            program.blocks.push(Block {
                                id,
                                #[cfg(not(target_family = "wasm"))]
                                size: block.size,
                                backing: BlockBacking::Uniforms {
                                    element_size,
                                    fields,
                                    last_words: Vec::new(),
                                    last_upload: None,
                                },
                            });
                        }
                    }
                } else {
                    #[cfg(not(target_family = "wasm"))]
                    {
                        let block_count =
                            gl.get_program_parameter_i32(object, glow::ACTIVE_UNIFORM_BLOCKS).max(0) as u32;
                        (0..block_count).try_for_each(|index| {
                            let block_name = gl.get_active_uniform_block_name(object, index);
                            let info = uniform_block(declared, &block_name, alignment).ok_or_else(|| {
                                GpuError::invalid(format!("{name}'s uniform block {block_name} has no buffer"))
                            })?;
                            let size =
                                gl.get_active_uniform_block_parameter_i32(object, index, glow::UNIFORM_BLOCK_DATA_SIZE);
                            gl.uniform_block_binding(object, index, info.id.index() as u32);
                            let elements = info.elements.map(|(size, stride)| BlockElements { size, stride });
                            let block_size = size.max(0) as usize;
                            let min_size = elements.as_ref().map_or(block_size, |e| e.size) as u64;
                            program.reads.push(ShaderBinding::Buffer { id: info.id.into(), min_size });
                            program.blocks.push(Block {
                                id: info.id,
                                size: block_size,
                                backing: BlockBacking::Ubo { elements },
                            });
                            Ok(())
                        })?;
                    }
                    #[cfg(target_family = "wasm")]
                    let _ = alignment;
                }

                state.use_program(gl, Some(object));
                for (slot, texture) in
                    TextureSlot::all().zip(declared.textures).filter(|(_, texture)| !texture.is_unused())
                {
                    if let Some(location) = gl.get_uniform_location(object, &format!("u_{}", texture.name)) {
                        if slot.index() >= MAX_ACTIVE_TEXTURE_UNITS as usize {
                            return Err(GpuError::unsupported(format!("{name} samples texture slot {slot}")));
                        }
                        gl.uniform_1_i32(Some(&location), slot.index() as i32);
                        program.textures.push(slot);
                        program.reads.push(ShaderBinding::Texture { slot, depth_compare: texture.is_depth_compare() });
                    }
                }
                for (location, step, attribute) in declared.locations() {
                    if let Some(gl_location) = gl.get_attrib_location(object, &format!("a_{}", attribute.name)) {
                        let locations = match step {
                            VertexStep::Vertex => &mut program.vertex_locations,
                            VertexStep::Instance => &mut program.instance_locations,
                        };
                        locations.push((location as u32, gl_location));
                    }
                }
                Ok(())
            }
        };
        let described = describe();
        if described.is_err() {
            delete_program(gl, state, object);
        }
        described.map(|()| program)
    }

    /// The framebuffer of `color` and `depth_stencil`, made on first use,
    /// for what `label` names, or the imported framebuffer they are of.
    fn framebuffer_of(
        &mut self,
        color: Option<TextureId>,
        depth_stencil: Option<TextureId>,
        label: &str,
    ) -> Result<Option<FramebufferID>, GpuError> {
        let GlGpu { textures, context, framebuffers, .. } = self;
        let imported = |id: Option<TextureId>| match &id.and_then(|id| textures.get(id))?.object {
            Object::Framebuffer(framebuffer) => Some(*framebuffer),
            Object::Texture { .. } | Object::Renderbuffer { .. } => None,
            #[cfg(target_family = "wasm")]
            Object::WebTexture(_) => None,
            #[cfg(all(unix, not(target_vendor = "apple")))]
            Object::Video { .. } => None,
        };
        match (imported(color), imported(depth_stencil)) {
            (None, None) => {}
            (Some(framebuffer), None) if depth_stencil.is_none() => return Ok(framebuffer),
            (None, Some(framebuffer)) if color.is_none() => return Ok(framebuffer),
            (Some(color), Some(depth_stencil)) if color == depth_stencil => return Ok(color),
            _ => {
                return Err(GpuError::invalid(format!(
                    "{label}: an attachment of an imported framebuffer with another framebuffer's"
                )));
            }
        }
        if let Some(&framebuffer) = framebuffers.get(&(color, depth_stencil)) {
            return Ok(Some(framebuffer));
        }
        let color_texture = color.and_then(|id| textures.get(id));
        let depth_texture = depth_stencil.and_then(|id| textures.get(id));
        let color_object = color_texture.map(|texture| &texture.object);
        let depth_object = depth_texture.map(|texture| {
            let attachment =
                if texture.format.has_stencil() { glow::DEPTH_STENCIL_ATTACHMENT } else { glow::DEPTH_ATTACHMENT };
            (attachment, &texture.object)
        });
        let check_completeness = cfg!(any(not(target_family = "wasm"), debug_assertions))
            || color_texture.is_some_and(|texture| !guaranteed_webgl2_attachment(texture))
            || depth_texture.is_some_and(|texture| !guaranteed_webgl2_attachment(texture));
        let attach = |context: &GlContext, attachment: u32, object: &Object| match object {
            Object::Texture { name, .. } => {
                // SAFETY: the framebuffer is bound and the texture is alive.
                unsafe {
                    context.gl().framebuffer_texture_2d(
                        glow::FRAMEBUFFER,
                        attachment,
                        glow::TEXTURE_2D,
                        Some(*name),
                        0,
                    );
                }
            }
            Object::Renderbuffer { name } => {
                // SAFETY: the framebuffer is bound and the renderbuffer is alive.
                unsafe {
                    context.gl().framebuffer_renderbuffer(
                        glow::FRAMEBUFFER,
                        attachment,
                        glow::RENDERBUFFER,
                        Some(*name),
                    );
                }
            }
            #[cfg(target_family = "wasm")]
            Object::WebTexture(texture) => {
                context.webgl2().framebuffer_texture_2d(
                    web_sys::WebGl2RenderingContext::FRAMEBUFFER,
                    attachment,
                    web_sys::WebGl2RenderingContext::TEXTURE_2D,
                    Some(texture),
                    0,
                );
            }
            Object::Framebuffer(_) => {}
            // A video frame's plane is only sampled, so no pass or readback
            // attaches it.
            #[cfg(all(unix, not(target_vendor = "apple")))]
            Object::Video { .. } => {}
        };
        // SAFETY: the framebuffer is new, the textures are alive, and the
        // framebuffer is deleted if GL can't draw into them.
        let framebuffer = unsafe {
            let (gl, state) = context.parts();
            let framebuffer = gl.create_framebuffer().map_err(GpuError::invalid)?;
            state.bind_framebuffer(gl, Some(framebuffer));
            if let Some(object) = color_object {
                attach(context, glow::COLOR_ATTACHMENT0, object);
            } else {
                // Desktop OpenGL 3.3 finds a framebuffer incomplete where a
                // draw or read buffer has no attachment.
                let gl = context.gl();
                gl.draw_buffers(&[glow::NONE]);
                gl.read_buffer(glow::NONE);
            }
            if let Some((attachment, object)) = depth_object {
                attach(context, attachment, object);
            }
            // `checkFramebufferStatus` forces a synchronous GPU-process round-trip
            // in Chromium WebGL2, stalling frames whenever a terrain drape or
            // offscreen target creates an FBO. Release WebGL2 skips it when every
            // attachment is a backend-owned texture/renderbuffer of a format the
            // WebGL2 spec guarantees renderable.
            if check_completeness {
                let status = context.gl().check_framebuffer_status(glow::FRAMEBUFFER);
                if status != glow::FRAMEBUFFER_COMPLETE {
                    let (gl, state) = context.parts();
                    state.forget_framebuffer(framebuffer);
                    gl.delete_framebuffer(framebuffer);
                    return Err(GpuError::invalid(format!(
                        "{label}: GL can't draw into its attachments ({status:#x})"
                    )));
                }
            }
            framebuffer
        };
        framebuffers.insert((color, depth_stencil), framebuffer);
        Ok(Some(framebuffer))
    }

    /// Returns a lazily cached single-sampled color FBO of `size` and `format`,
    /// used as the intermediate target when resolving MSAA into a default
    /// framebuffer whose format may lack alpha. The context is current.
    fn resolve_scratch_fbo(&mut self, size: Size, format: TextureFormat) -> Result<FramebufferID, GpuError> {
        if let Some(scratch) = self.resolve_scratch
            && scratch.size == size
            && scratch.format == format
        {
            return Ok(scratch.framebuffer);
        }
        let (internal_format, _, _) = texture_format(format)
            .ok_or_else(|| GpuError::unsupported(format!("{format:?} resolve target on OpenGL ES 3.0")))?;
        let (gl, state) = self.context.parts();
        if let Some(old) = self.resolve_scratch.take() {
            state.forget_framebuffer(old.framebuffer);
            // SAFETY: the context is current and `old` is owned by this backend.
            unsafe {
                gl.delete_framebuffer(old.framebuffer);
                gl.delete_renderbuffer(old.renderbuffer);
            }
        }
        // SAFETY: the context is current; objects are cleaned up on error.
        let (framebuffer, renderbuffer) = unsafe {
            let renderbuffer = gl.create_renderbuffer().map_err(GpuError::invalid)?;
            gl.bind_renderbuffer(glow::RENDERBUFFER, Some(renderbuffer));
            gl.renderbuffer_storage(glow::RENDERBUFFER, internal_format, size.width as i32, size.height as i32);
            gl.bind_renderbuffer(glow::RENDERBUFFER, None);
            let framebuffer = match gl.create_framebuffer() {
                Ok(fb) => fb,
                Err(error) => {
                    gl.delete_renderbuffer(renderbuffer);
                    return Err(GpuError::invalid(error));
                }
            };
            state.bind_framebuffer(gl, Some(framebuffer));
            gl.framebuffer_renderbuffer(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::RENDERBUFFER,
                Some(renderbuffer),
            );
            if cfg!(any(not(target_family = "wasm"), debug_assertions)) || !guaranteed_webgl2_renderable(format) {
                let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
                if status != glow::FRAMEBUFFER_COMPLETE {
                    state.forget_framebuffer(framebuffer);
                    gl.delete_framebuffer(framebuffer);
                    gl.delete_renderbuffer(renderbuffer);
                    return Err(GpuError::invalid(format!(
                        "GL can't create single-sampled resolve scratch framebuffer ({status:#x})"
                    )));
                }
            }
            (framebuffer, renderbuffer)
        };
        self.resolve_scratch = Some(ResolveScratch { framebuffer, renderbuffer, size, format });
        Ok(framebuffer)
    }

    /// Deletes the framebuffers that draw into `texture`, and `owned`, its
    /// GL texture or renderbuffer if the backend made it.
    fn delete_texture(&mut self, texture: TextureId, owned: Option<OwnedGlObject>) {
        let mut current = self.enter();
        let gpu = &mut *current;
        let (gl, state) = gpu.context.parts();
        gpu.framebuffers.retain(|&(color, depth_stencil), &mut framebuffer| {
            if color != Some(texture) && depth_stencil != Some(texture) {
                return true;
            }
            state.forget_framebuffer(framebuffer);
            // SAFETY: the framebuffer is alive, and only this map has it.
            unsafe { gl.delete_framebuffer(framebuffer) };
            false
        });
        match owned {
            Some(OwnedGlObject::Texture(name)) => {
                state.forget_texture(name);
                // SAFETY: the texture is alive, and only this backend's.
                unsafe { gl.delete_texture(name) };
            }
            Some(OwnedGlObject::Renderbuffer(name)) => {
                // SAFETY: the renderbuffer is alive, and only this backend's.
                unsafe { gl.delete_renderbuffer(name) };
            }
            None => {}
        }
    }

    /// Binds the vertex array of `geometry` that draws from `bases`, the
    /// base vertex and first instance, made at its first draw.
    fn bind_vertex_array(&mut self, geometry: GeometryId, bases: DrawOffsets) -> Result<VertexArrayID, GpuError> {
        let entry = self.geometries.get_mut(geometry).ok_or_else(|| GpuError::unknown_id("geometry"))?;
        let (gl, state) = self.context.parts();
        if let Some(&(_, vertex_array)) = entry.vertex_arrays.iter().find(|(made, _)| *made == bases) {
            state.bind_vertex_array(gl, Some(vertex_array));
            return Ok(vertex_array);
        }
        let program = self.shaders.get(entry.shader).ok_or_else(|| GpuError::unknown_id("shader"))?;
        let pointers = attribute_pointers(entry, program, bases)?;
        // SAFETY: the context is current.
        let vertex_array = unsafe { gl.create_vertex_array() }.map_err(GpuError::invalid)?;
        state.bind_vertex_array(gl, Some(vertex_array));
        if let Some(buffer) = self.buffers.get_mut(entry.index_buffer.0) {
            // SAFETY: `vertex_array` is bound and `index_buffer` is bound below.
            unsafe { buffer.ensure_allocated(gl, state) };
        }
        for &(id, _, _) in &entry.vertex_buffers {
            if let Some(buffer) = self.buffers.get_mut(id) {
                // SAFETY: the context is current and each vertex buffer is bound below.
                unsafe { buffer.ensure_allocated(gl, state) };
            }
        }
        // SAFETY: the new vertex array is bound, the buffers are alive and
        // the locations are the program's.
        unsafe {
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(entry.index_buffer.1));
            for pointer in &pointers {
                gl.enable_vertex_attrib_array(pointer.location);
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(pointer.buffer));
                gl.vertex_attrib_pointer_f32(
                    pointer.location,
                    pointer.format.components,
                    pointer.format.kind,
                    pointer.format.normalized,
                    pointer.stride,
                    pointer.offset,
                );
                gl.vertex_attrib_divisor(pointer.location, pointer.divisor);
            }
        }
        entry.vertex_arrays.push((bases, vertex_array));
        Ok(vertex_array)
    }

    /// Binds the open pass's framebuffer, with the viewport over it.
    fn bind_pass(&mut self) {
        let Some(pass) = &self.pass else { return };
        let (gl, state) = self.context.parts();
        let size = pass.state.target.size;
        state.bind_framebuffer(gl, pass.framebuffer);
        state.set_viewport(gl, (0, 0, size.width as i32, size.height as i32));
    }
}

impl GlGpu {
    /// What the checks read of the buffers and textures.
    fn lookup(&self) -> (impl Fn(BufferId) -> Option<BufferInfo> + '_, impl Fn(TextureId) -> Option<TextureInfo> + '_) {
        let buffer =
            |id| self.buffers.get(id).map(|buffer: &Buffer| BufferInfo { usage: buffer.usage, size: buffer.size });
        let texture = |id| {
            self.textures.get(id).map(|texture: &Texture| TextureInfo {
                format: Some(texture.format),
                size: texture.size,
                usage: texture.usage,
                sample_count: texture.sample_count,
            })
        };
        (buffer, texture)
    }
}

impl Gpu for GlGpu {
    fn preserves_alpha(&self, color: TextureId) -> bool {
        if self.textures.get(color).is_some_and(|texture| matches!(texture.object, Object::Framebuffer(None))) {
            return self.default_framebuffer_has_alpha;
        }
        true
    }

    fn caps(&self) -> &Caps {
        &self.caps
    }

    /// Imports dmabufs on Linux, the BSDs and `OpenHarmony`, a texture for
    /// each plane, and Android's hardware buffers and `OpenHarmony`'s native
    /// buffers on OpenGL ES as external textures that sample them as RGB.
    #[cfg(all(unix, not(target_vendor = "apple")))]
    fn import_sampled_planes(&mut self, source: &mln_gfx::gpu::GpuImage) -> Result<ImportedPlanes, GpuError> {
        let Some(frame) = source.downcast_ref::<GpuFrame>() else {
            return Err(GpuError::unsupported("importing external planes on OpenGL"));
        };
        match frame {
            #[cfg(not(target_os = "android"))]
            GpuFrame::DmaBuf { fourcc, modifier, size, planes, color } => {
                let (layout, planes) = self.import_dma_buf(*fourcc, *modifier, *size, planes, source)?;
                Ok(ImportedPlanes { layout, planes, color: *color, external: false })
            }
            #[cfg(target_os = "android")]
            GpuFrame::AndroidHardwareBuffer { buffer, color } => {
                self.import_external(buffer.as_ptr(), *color, source.clone())
            }
            #[cfg(target_env = "ohos")]
            GpuFrame::OhosNativeBuffer { buffer, color } => {
                self.import_external(buffer.as_ptr(), *color, source.clone())
            }
            frame => Err(GpuError::unsupported(format!("importing {} video frames", frame.kind()))),
        }
    }
    fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<BufferId, GpuError> {
        let size = desc.size.next_multiple_of(4);
        let unsupported = || GpuError::unsupported(format!("{size} bytes"));
        if desc.usage == BufferUsage::Storage {
            let data = vec![0u8; usize::try_from(size).map_err(|_| unsupported())?];
            let elements = Elements {
                object: None,
                data,
                dirty: 0..0,
                #[cfg(not(target_family = "wasm"))]
                layout: None,
                #[cfg(not(target_family = "wasm"))]
                capacity: 0,
                version: 0,
            };
            let object = BufferObject::Elements(self.elements.insert(elements));
            let buffer = Buffer {
                object,
                usage: desc.usage,
                size,
                allocated: false,
                contents: Vec::new(),
                uploaded: 0..0,
                version: 0,
            };
            return Ok(self.buffers.insert(buffer));
        }
        if desc.usage == BufferUsage::Uniform && self.storage_windows.uses_default_uniforms() {
            let contents = vec![0u8; usize::try_from(size).map_err(|_| unsupported())?];
            let buffer = Buffer {
                object: BufferObject::CpuUniform,
                usage: desc.usage,
                size,
                allocated: false,
                contents,
                uploaded: 0..0,
                version: 0,
            };
            return Ok(self.buffers.insert(buffer));
        }
        let gl_size = i32::try_from(size).map_err(|_| unsupported())?;
        let object = {
            let current = self.enter();
            // SAFETY: the context is current. Storage is allocated on the first
            // write or lazily if a draw binds the buffer before any write.
            unsafe { current.context.gl().create_buffer() }.map_err(GpuError::invalid)?
        };
        let contents = if desc.usage == BufferUsage::Uniform { vec![0; gl_size as usize] } else { Vec::new() };
        let object = BufferObject::Buffer(object);
        Ok(self.buffers.insert(Buffer {
            object,
            usage: desc.usage,
            size,
            allocated: false,
            contents,
            uploaded: 0..0,
            version: 0,
        }))
    }

    fn write_buffer(&mut self, buffer: BufferId, offset: u64, data: &[u8]) -> Result<(), GpuError> {
        let entry = self.buffers.get_mut(buffer).ok_or_else(|| GpuError::unknown_id("buffer"))?;
        validation::check_write(offset, data.len(), entry.size)?;
        let (usage, object) = match entry.object {
            BufferObject::Buffer(object) => (entry.usage, object),
            BufferObject::CpuUniform => {
                if entry.write_uniform(offset as usize, data)
                    && let Some(pass) = &mut self.pass
                {
                    pass.state.bindings = None;
                }
                return Ok(());
            }
            BufferObject::Elements(key) => {
                let elements = self.elements.get_mut(key).ok_or_else(|| GpuError::unknown_id("buffer"))?;
                // The open pass's next draw uploads them.
                if elements.write(offset as usize, data)
                    && let Some(pass) = &mut self.pass
                {
                    pass.state.bindings = None;
                }
                return Ok(());
            }
        };
        if usage == BufferUsage::Uniform && !entry.write_uniform(offset as usize, data) {
            return Ok(());
        }
        let size = entry.size;
        let allocated = entry.allocated;
        entry.allocated = true;
        self.current(|gpu| {
            let target = buffer_target(usage);
            // SAFETY: the buffer is alive; the vertex array of calls outside
            // draws takes an index buffer.
            unsafe {
                gpu.context.gl().bind_buffer(target, Some(object));
                if !allocated && offset == 0 && data.len() as u64 == size {
                    let hint = if usage == BufferUsage::Uniform { glow::DYNAMIC_DRAW } else { glow::STATIC_DRAW };
                    gpu.context.bytes().buffer_data(target, data, hint);
                } else {
                    if !allocated {
                        gpu.context.gl().buffer_data_size(target, size as i32, glow::DYNAMIC_DRAW);
                    }
                    if !data.is_empty() {
                        gpu.context.bytes().buffer_sub_data(target, offset as i32, data);
                    }
                }
            }
        });
        Ok(())
    }

    /// Writes from the JS array with a single `bufferData` on a full first
    /// write or `bufferSubData` otherwise, except to a storage or uniform
    /// buffer, whose bytes are kept in wasm memory.
    #[cfg(target_family = "wasm")]
    fn write_buffer_from_host(
        &mut self,
        buffer: BufferId,
        offset: u64,
        data: &js_sys::Uint8Array,
    ) -> Result<(), GpuError> {
        let entry = self.buffers.get_mut(buffer).ok_or_else(|| GpuError::unknown_id("buffer"))?;
        let len = data.length() as usize;
        validation::check_write(offset, len.next_multiple_of(4), entry.size)?;
        let len = len as u64;
        let end = offset + len.next_multiple_of(4);
        // A uniform buffer's bytes are kept in wasm memory too.
        let object = match entry.object {
            BufferObject::Buffer(object) if entry.usage != BufferUsage::Uniform => Some(object),
            _ => None,
        };
        let Some(object) = object else {
            let mut bytes = data.to_vec();
            bytes.resize(bytes.len().next_multiple_of(4), 0);
            return self.write_buffer(buffer, offset, &bytes);
        };
        let usage = entry.usage;
        let size = entry.size;
        let allocated = entry.allocated;
        entry.allocated = true;
        self.current(|gpu| {
            let target = buffer_target(usage);
            let gl = gpu.context.gl();
            // SAFETY: the buffer is alive and holds the bytes written.
            unsafe { gl.bind_buffer(target, Some(object)) };
            if !allocated && offset == 0 && len == size {
                gpu.context.webgl2().buffer_data_with_array_buffer_view(target, data, glow::STATIC_DRAW);
                return;
            }
            if !allocated {
                let hint = if offset == 0 && end == size { glow::STATIC_DRAW } else { glow::DYNAMIC_DRAW };
                // SAFETY: the buffer is bound to `target` and `size` was validated at creation.
                unsafe { gl.buffer_data_size(target, size as i32, hint) };
            }
            gpu.context.webgl2().buffer_sub_data_with_f64_and_array_buffer_view(target, offset as f64, data);
            // Zeros over the rest of the last word, as the trait asks.
            let zeros = [0u8; 4];
            let tail = &zeros[..(end - offset - len) as usize];
            if !tail.is_empty() {
                // SAFETY: as above, and the word is inside the buffer.
                unsafe { gpu.context.bytes().buffer_sub_data(target, (offset + len) as i32, tail) };
            }
        });
        Ok(())
    }

    fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<TextureId, GpuError> {
        let (internal_format, format, kind) = texture_format(desc.format)
            .ok_or_else(|| GpuError::unsupported(format!("{:?} textures on OpenGL ES 3.0", desc.format)))?;
        let max = self.caps.max_texture_size;
        if desc.size.width == 0 || desc.size.height == 0 || desc.size.width > max || desc.size.height > max {
            return Err(GpuError::invalid(format!("{}: a texture of {:?}", desc.label, desc.size)));
        }
        let sample_count = validation::check_samples(desc, self.caps.sample_counts)?;
        let levels = validation::check_mips(desc)?;
        let object = if sample_count > 1 {
            let name = self.current(|gpu| {
                let gl = gpu.context.gl();
                for _error in take_errors(gl) {}
                // SAFETY: the context is current, `internal_format` is a sized
                // renderbuffer format, and `sample_count` was validated against `Caps::sample_counts`.
                unsafe {
                    let object = gl.create_renderbuffer().map_err(GpuError::invalid)?;
                    gl.bind_renderbuffer(glow::RENDERBUFFER, Some(object));
                    gl.renderbuffer_storage_multisample(
                        glow::RENDERBUFFER,
                        i32::from(sample_count),
                        internal_format,
                        desc.size.width as i32,
                        desc.size.height as i32,
                    );
                    gl.bind_renderbuffer(glow::RENDERBUFFER, None);
                    if let Some(error) = take_errors(gl).max_by_key(|&e| e == glow::OUT_OF_MEMORY) {
                        gl.delete_renderbuffer(object);
                        let message = format!(
                            "{}: multisampled renderbuffer ({:?}, {}x) failed (GL error {error:#x})",
                            desc.label, desc.format, sample_count
                        );
                        return Err(match error {
                            glow::OUT_OF_MEMORY => GpuError::out_of_memory(message),
                            glow::INVALID_OPERATION => GpuError::unsupported(message),
                            _ => GpuError::invalid(message),
                        });
                    }
                    Ok::<_, GpuError>(object)
                }
            })?;
            Object::Renderbuffer { name }
        } else {
            let name = self.current(|gpu| {
                let (gl, state) = gpu.context.parts();
                // SAFETY: the texture is new, and its format, internal format
                // and type are a combination GL ES 3.0 takes.
                unsafe {
                    let object = gl.create_texture().map_err(GpuError::invalid)?;
                    state.activate_texture(gl, 0, Some(object));
                    for level in 0..levels {
                        gl.tex_image_2d(
                            glow::TEXTURE_2D,
                            level as i32,
                            internal_format as i32,
                            (desc.size.width >> level).max(1) as i32,
                            (desc.size.height >> level).max(1) as i32,
                            0,
                            format,
                            kind,
                            glow::PixelUnpackData::Slice(None),
                        );
                    }
                    // Its levels and no more, so that it is complete.
                    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, levels as i32 - 1);
                    Ok::<_, GpuError>(object)
                }
            })?;
            Object::Texture { name, owned: true }
        };
        let (size, format, usage, mipmapped) = (desc.size, desc.format, desc.usage, desc.mipmapped);
        Ok(self.textures.insert(Texture { object, size, format, usage, mipmapped, sample_count }))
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
        let entry = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        #[cfg(all(unix, not(target_vendor = "apple")))]
        if let Object::Video { .. } = entry.object {
            return Err(GpuError::invalid("a write to a video frame's plane"));
        }
        let dest = entry.object.name().ok_or_else(|| GpuError::unknown_id("destination texture"))?;
        let dst_size = entry.size;
        if entry.format != TextureFormat::Rgba8Unorm || !entry.usage.sampled {
            return Err(GpuError::invalid("incompatible GL image destination"));
        }

        let source = match source {
            CopySource::External(source) => source,
            CopySource::Texture(id) => {
                let src = self.textures.get(id).ok_or_else(|| GpuError::unknown_id("source texture"))?;
                if !src.usage.copy_src
                    || src.format != TextureFormat::Rgba8Unorm
                    || src.sample_count != 1
                    || id == texture
                    || src.object.name() == Some(dest)
                {
                    return Err(GpuError::invalid("incompatible GL source"));
                }
                let size = src.size;
                let flip = src.usage.render_target;
                for copy in regions {
                    copy.validate(size, dst_size)?;
                }
                return self.current(|gpu| {
                    let read = gpu.framebuffer_of(Some(id), None, "copy source")?;
                    let draw = gpu.framebuffer_of(Some(texture), None, "copy destination")?;
                    let (gl, state) = gpu.context.parts();
                    state.set_scissor(gl, None);
                    // SAFETY: both framebuffers are complete, single-sample RGBA8
                    // and the rectangles were validated against their attachments.
                    unsafe {
                        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, read);
                        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, draw);
                        for copy in regions {
                            let r = copy.source;
                            // A rendered image has its first row at the top of the
                            // framebuffer. Sampled images store that row at texel 0.
                            let y = |row: u32| if flip { (size.height - row) as i32 } else { row as i32 };
                            gl.blit_framebuffer(
                                r.x as i32,
                                y(r.y),
                                (r.x + r.size.width) as i32,
                                y(r.y + r.size.height),
                                copy.x as i32,
                                copy.y as i32,
                                (copy.x + r.size.width) as i32,
                                (copy.y + r.size.height) as i32,
                                glow::COLOR_BUFFER_BIT,
                                glow::NEAREST,
                            );
                        }
                    }
                    state.dirty_framebuffer();
                    Ok(())
                });
            }
        };
        #[cfg(target_os = "android")]
        if let Some(ahb) = source.downcast_ref::<mln_gfx::gpu::AndroidHardwareBufferImage>() {
            for copy in regions {
                copy.validate(ahb.size(), dst_size)?;
            }
            if regions.is_empty() {
                return Ok(());
            }
            return self.copy_from_android_hardware_buffer(dest, source, ahb, regions);
        }

        let image =
            source.downcast_ref::<crate::GlImage>().ok_or_else(|| GpuError::unsupported("expected a GL image"))?;
        for copy in regions {
            copy.validate(image.size, dst_size)?;
        }
        if regions.is_empty() {
            return Ok(());
        }
        self.current(|gpu| {
            #[cfg(not(target_family = "wasm"))]
            let src_name = {
                let name = glow::NativeTexture(image.texture);
                // SAFETY: the context is current. is_texture accepts any name.
                if name == dest || !unsafe { gpu.context.gl().is_texture(name) } {
                    return Err(GpuError::invalid("invalid GL image"));
                }
                name
            };
            #[cfg(not(target_family = "wasm"))]
            if let Some(fence) = image.ready_fence {
                // SAFETY: the host keeps `fence` live in this share group until
                // the `GpuImage` drops.
                unsafe { gpu.context.gl().wait_sync(fence, 0, glow::TIMEOUT_IGNORED) };
            }
            let fbo = if let Some(fbo) = gpu.copy_framebuffer {
                fbo
            } else {
                // SAFETY: the context is current.
                let fbo = unsafe { gpu.context.gl().create_framebuffer() }.map_err(GpuError::invalid)?;
                gpu.copy_framebuffer = Some(fbo);
                fbo
            };
            let (gl, state) = gpu.context.parts();
            state.bind_framebuffer(gl, Some(fbo));
            #[cfg(not(target_family = "wasm"))]
            // SAFETY: `fbo` is bound and `src_name` is a live texture in the context/share group.
            unsafe {
                gl.framebuffer_texture_2d(
                    glow::FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::TEXTURE_2D,
                    Some(src_name),
                    0,
                );
            }
            #[cfg(target_family = "wasm")]
            gpu.context.webgl2().framebuffer_texture_2d(
                web_sys::WebGl2RenderingContext::FRAMEBUFFER,
                web_sys::WebGl2RenderingContext::COLOR_ATTACHMENT0,
                web_sys::WebGl2RenderingContext::TEXTURE_2D,
                Some(image.texture.raw()),
                0,
            );
            let (gl, state) = gpu.context.parts();
            state.activate_texture(gl, 0, Some(dest));
            for copy in regions {
                let r = copy.source;
                // SAFETY: `fbo` has the RGBA8 source attached and `dest` is bound
                // on unit 0. Both rectangles were validated above.
                unsafe {
                    gl.copy_tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        copy.x as i32,
                        copy.y as i32,
                        r.x as i32,
                        r.y as i32,
                        r.size.width as i32,
                        r.size.height as i32,
                    );
                }
            }
            // Detach the host texture so the cached FBO doesn't retain it.
            #[cfg(not(target_family = "wasm"))]
            {
                // SAFETY: `fbo` is still bound.
                unsafe {
                    gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, None, 0);
                }
                gpu.pending_frame_images.push(source.clone());
            }
            #[cfg(target_family = "wasm")]
            gpu.context.webgl2().framebuffer_texture_2d(
                web_sys::WebGl2RenderingContext::FRAMEBUFFER,
                web_sys::WebGl2RenderingContext::COLOR_ATTACHMENT0,
                web_sys::WebGl2RenderingContext::TEXTURE_2D,
                None,
                0,
            );
            Ok(())
        })
    }

    fn write_texture(&mut self, texture: TextureId, region: TextureRegion, data: &[u8]) -> Result<(), GpuError> {
        let entry = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        if !entry.usage.sampled {
            return Err(GpuError::invalid("a write to a texture that isn't sampled"));
        }
        #[cfg(all(unix, not(target_vendor = "apple")))]
        if let Object::Video { .. } = entry.object {
            return Err(GpuError::invalid("a write to a video frame's plane"));
        }
        region.write_bytes_per_row(entry.size, entry.format, data)?;
        let object = entry.object.name().ok_or_else(|| GpuError::invalid("a write to a framebuffer"))?;
        let format = entry.format;
        let (_, gl_format, kind) = texture_format(format).ok_or_else(|| GpuError::unknown_id("texture"))?;
        self.current(|gpu| {
            let (gl, state, uploads) = gpu.context.parts_with_bytes();
            state.set_pixel_store_unpack_alignment(gl, 1);
            state.activate_texture(gl, 0, Some(object));
            let rect = [region.x as i32, region.y as i32, region.size.width as i32, region.size.height as i32];
            // SAFETY: the texture is alive, and `data` holds the region's
            // texels, which are inside it.
            unsafe { uploads.tex_sub_image_2d(rect, gl_format, kind, data) };
        });
        Ok(())
    }

    /// Writes the bitmap with `texSubImage2D`, which takes an `ImageBitmap`'s
    /// texels as they are. Per the WebGL specification, `UNPACK_FLIP_Y_WEBGL`,
    /// `UNPACK_PREMULTIPLY_ALPHA_WEBGL`, and
    /// `UNPACK_COLORSPACE_CONVERSION_WEBGL` are ignored for `ImageBitmap`
    /// sources (those options are baked into `createImageBitmap`), so we do
    /// not query or mutate them here.
    #[cfg(target_family = "wasm")]
    fn write_texture_from_bitmap(
        &mut self,
        texture: TextureId,
        x: u32,
        y: u32,
        bitmap: &web_sys::ImageBitmap,
    ) -> Result<(), GpuError> {
        let entry = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        if !entry.usage.sampled || entry.format != TextureFormat::Rgba8Unorm {
            return Err(GpuError::invalid("a bitmap written to a texture that isn't sampled RGBA8"));
        }
        let (width, height) = (bitmap.width(), bitmap.height());
        if width == 0 || height == 0 {
            return Err(GpuError::invalid("a bitmap that was closed or transferred"));
        }
        if width > entry.size.width.saturating_sub(x) || height > entry.size.height.saturating_sub(y) {
            return Err(GpuError::invalid("a bitmap written outside its texture"));
        }
        let object = entry.object.name().ok_or_else(|| GpuError::invalid("a write to a framebuffer"))?;
        let (_, gl_format, kind) = texture_format(entry.format).ok_or_else(|| GpuError::unknown_id("texture"))?;
        self.current(|gpu| {
            let (gl, state) = gpu.context.parts();
            state.activate_texture(gl, 0, Some(object));
            gpu.context.webgl2().tex_sub_image_2d_with_u32_and_u32_and_image_bitmap(
                glow::TEXTURE_2D,
                0,
                x as i32,
                y as i32,
                gl_format,
                kind,
                bitmap,
            )
        })
        .map_err(|error| GpuError::invalid(format!("texSubImage2D of a bitmap: {error:?}")))
    }

    fn generate_mipmaps(&mut self, texture: TextureId) -> Result<(), GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("generating mips"));
        }
        let entry = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        let object = entry
            .object
            .name()
            .filter(|_| entry.mipmapped)
            .ok_or_else(|| GpuError::invalid("generating the mips of a texture without them"))?;
        self.current(|gpu| {
            let (gl, state) = gpu.context.parts();
            state.activate_texture(gl, 0, Some(object));
            // SAFETY: the texture is alive, and its levels are allocated.
            unsafe { gl.generate_mipmap(glow::TEXTURE_2D) };
        });
        Ok(())
    }

    fn create_sampler(&mut self, state: SamplerState) -> Result<SamplerId, GpuError> {
        let anisotropy = f32::from(state.anisotropy()).min(self.max_anisotropy);
        let sampler = self.current(|gpu| {
            let gl = gpu.context.gl();
            let make = |min_filter: i32, max_anisotropy: f32| {
                // SAFETY: the sampler is new, and the parameters are GL ES 3.0's
                // or the anisotropy extension's, which the context has.
                unsafe {
                    let sampler = gl.create_sampler().map_err(GpuError::invalid)?;
                    gl.sampler_parameter_i32(sampler, glow::TEXTURE_MIN_FILTER, min_filter);
                    gl.sampler_parameter_i32(sampler, glow::TEXTURE_MAG_FILTER, enums::texture_filter(state.filter));
                    gl.sampler_parameter_i32(sampler, glow::TEXTURE_WRAP_S, enums::texture_wrap(state.wrap_u));
                    gl.sampler_parameter_i32(sampler, glow::TEXTURE_WRAP_T, enums::texture_wrap(state.wrap_v));
                    if max_anisotropy > 1.0 {
                        gl.sampler_parameter_f32(sampler, TEXTURE_MAX_ANISOTROPY, max_anisotropy);
                    }
                    if let Some(compare) = state.compare {
                        gl.sampler_parameter_i32(
                            sampler,
                            glow::TEXTURE_COMPARE_MODE,
                            glow::COMPARE_REF_TO_TEXTURE as i32,
                        );
                        gl.sampler_parameter_i32(
                            sampler,
                            glow::TEXTURE_COMPARE_FUNC,
                            enums::compare_function(compare) as i32,
                        );
                    }
                    Ok::<_, GpuError>(sampler)
                }
            };
            let mipmapped = state.uses_mipmaps();
            let min_filter = match (state.filter, mipmapped) {
                (TextureFilterType::Nearest, false) => glow::NEAREST,
                (TextureFilterType::Linear, false) => glow::LINEAR,
                (TextureFilterType::Nearest, true) => glow::NEAREST_MIPMAP_LINEAR,
                (TextureFilterType::Linear, true) => glow::LINEAR_MIPMAP_LINEAR,
            };
            let object = make(min_filter as i32, anisotropy)?;
            let unmipmapped = if mipmapped {
                match make(enums::texture_filter(state.filter), 1.0) {
                    Ok(twin) => Some(twin),
                    Err(error) => {
                        // SAFETY: `object` was just created and is not bound.
                        unsafe { gl.delete_sampler(object) };
                        return Err(error);
                    }
                }
            } else {
                None
            };
            Ok::<_, GpuError>(Sampler { object, unmipmapped, compare: state.compare.is_some() })
        })?;
        Ok(self.samplers.insert(sampler))
    }

    fn create_shader(&mut self, key: &ShaderKey) -> Result<ShaderId, GpuError> {
        let highp_fragment = self.highp_fragment();
        let program = self.current(|gpu| {
            // A build started ahead that fails is built again, so that the
            // errors GL recorded for the failure are its own.
            let prepared = gpu.prepared.remove(key).and_then(|build| gpu.linked(key, build).ok());
            match prepared {
                Some(object) => gpu.describe(key, object),
                None => gpu.compile(key, highp_fragment),
            }
        })?;
        Ok(self.shaders.insert(program))
    }

    fn prepares_shaders(&self) -> bool {
        self.builds_ahead
    }

    /// Starts the build in GL, which has no job for another thread: a
    /// context is one thread's. The build of a key that was prepared before
    /// and not taken stands.
    fn prepare_shader(&mut self, key: &ShaderKey) -> Option<CompileJob> {
        if self.builds_ahead && !self.prepared.contains_key(key) {
            let highp_fragment = self.highp_fragment();
            // A build that doesn't start is `create_shader`'s to report.
            let build = self.enter().start_build(key, highp_fragment);
            if let Ok(build) = build {
                self.prepared.insert(key.clone(), build);
            }
        }
        None
    }

    fn create_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Result<PipelineId, GpuError> {
        let program = self.shaders.get(desc.shader).ok_or_else(|| GpuError::unknown_id("shader"))?;
        for (step, locations) in
            [(VertexStep::Vertex, &program.vertex_locations), (VertexStep::Instance, &program.instance_locations)]
        {
            for &(id, _) in locations {
                let given = desc.vertex_buffers.iter().any(|layout| {
                    layout.step == step && layout.attributes.iter().any(|attribute| attribute.location == id)
                });
                if !given {
                    return Err(GpuError::invalid(format!(
                        "{} reads attribute {id}, which no buffer gives",
                        program.name
                    )));
                }
            }
        }
        let layout = self.layout_tags.tag(desc.shader, desc.vertex_buffers);
        let tags = PipelineTags { shader: desc.shader, layout, targets: desc.targets };
        Ok(self.dependents.insert_pipeline(
            &mut self.pipelines,
            desc.shader,
            Pipeline { program: program.object, state: desc.state, tags },
        ))
    }

    fn create_bindings(&mut self, desc: &BindingsDesc<'_>) -> Result<BindingsId, GpuError> {
        let program = self.shaders.require(desc.shader)?;
        let elements = {
            let (buffer, texture) = self.lookup();
            let sampler = |id| self.samplers.get(id).map(|sampler| SamplerInfo { compare: sampler.compare });
            let lookup = Lookup { buffer: &buffer, texture: &texture, sampler: &sampler };
            validation::check_bindings(
                desc,
                &program.reads,
                self.caps.buffer_offset_alignment,
                self.caps.binds_vertex_buffers,
                &lookup,
            )?
        };
        let invalid = |block: &Block, problem: &str| {
            GpuError::invalid(format!("{}: {} block {}: {problem}", desc.label, program.name, block.id))
        };
        let mut blocks = Vec::with_capacity(program.blocks.len());
        for block in &program.blocks {
            let BufferRange { buffer: buffer_id, offset, size } =
                desc.buffer(block.id.into()).ok_or_else(|| invalid(block, "no entry binds it"))?;
            let buffer = self.buffers.require(buffer_id)?;
            let range = match (buffer.object, block.element_size()) {
                (BufferObject::Elements(elements), Some(element_size)) => {
                    if !offset.is_multiple_of(element_size as u64) {
                        return Err(invalid(block, "a storage buffer bound between elements"));
                    }
                    BlockRange::Element { elements, first: offset / element_size as u64 }
                }
                (BufferObject::Elements(_), None) => {
                    return Err(invalid(block, "a storage buffer bound to a block that reads no elements"));
                }
                (BufferObject::Buffer(gl_buffer), None) => {
                    #[cfg(target_family = "wasm")]
                    let _ = gl_buffer;
                    BlockRange::Uniform {
                        buffer: buffer_id,
                        #[cfg(not(target_family = "wasm"))]
                        gl_buffer: Some(gl_buffer),
                        offset,
                        #[cfg(not(target_family = "wasm"))]
                        size,
                    }
                }
                (BufferObject::CpuUniform, None) => BlockRange::Uniform {
                    buffer: buffer_id,
                    #[cfg(not(target_family = "wasm"))]
                    gl_buffer: None,
                    offset,
                    #[cfg(not(target_family = "wasm"))]
                    size,
                },
                (BufferObject::Buffer(_) | BufferObject::CpuUniform, Some(_)) => {
                    return Err(invalid(block, "a uniform buffer bound to a block of a storage buffer's elements"));
                }
            };
            #[cfg(target_family = "wasm")]
            let _ = size;
            blocks.push(BoundBlock {
                #[cfg(not(target_family = "wasm"))]
                id: block.id,
                range,
                #[cfg(not(target_family = "wasm"))]
                size: block.size,
            });
        }
        let mut textures = Vec::with_capacity(program.textures.len());
        for &texture_slot in &program.textures {
            let (texture, sampler) = desc.texture(texture_slot).ok_or_else(|| {
                GpuError::invalid(format!("{} samples texture {texture_slot}, which no entry binds", program.name))
            })?;
            let texture_entry = self.textures.require(texture)?;
            let sampler_entry = self.samplers.require(sampler)?;
            textures.push(TextureBinding {
                unit: texture_slot.index() as u32,
                texture: texture_entry.object.name(),
                #[cfg(not(target_family = "wasm"))]
                external: texture_entry.object.external(),
                sampler: if texture_entry.mipmapped {
                    sampler_entry.object
                } else {
                    sampler_entry.unmipmapped.unwrap_or(sampler_entry.object)
                },
            });
        }
        let has_elements = blocks.iter().any(|block| matches!(block.range, BlockRange::Element { .. }));
        let tags = BindingsTags { shader: desc.shader, elements };
        Ok(self.dependents.insert_bindings(
            &mut self.bindings,
            desc,
            Bindings { blocks, textures, elements: has_elements, tags },
        ))
    }

    fn create_geometry(&mut self, desc: &GeometryDesc<'_>) -> Result<GeometryId, GpuError> {
        self.shaders.check(desc.shader)?;
        let ranges = {
            let (buffer, _) = self.lookup();
            validation::check_geometry(desc, &buffer)?
        };
        let native = |id| match self.buffers.require(id)?.object {
            BufferObject::Buffer(object) => Ok(object),
            BufferObject::CpuUniform | BufferObject::Elements(_) => {
                Err(GpuError::invalid("geometry of a uniform or storage buffer"))
            }
        };
        let vertex_buffers = desc
            .vertex_buffers
            .iter()
            .map(|binding| Ok((binding.slice.buffer, native(binding.slice.buffer)?, binding.slice.offset)))
            .collect::<Result<Vec<_>, GpuError>>()?;
        let index_buffer = (desc.index_buffer, native(desc.index_buffer)?);
        let layouts = desc.vertex_buffers.iter().map(|binding| binding.layout);
        let has_instance_attributes = desc.vertex_buffers.iter().any(|b| b.layout.step == VertexStep::Instance);
        let tags = GeometryTags { layout: self.layout_tags.tag(desc.shader, layouts.clone()), ranges };
        Ok(self.dependents.insert_geometry(
            &mut self.geometries,
            desc,
            Geometry {
                shader: desc.shader,
                layouts: layouts.cloned().collect(),
                has_instance_attributes,
                vertex_buffers,
                index_buffer,
                vertex_arrays: Vec::new(),
                tags,
            },
        ))
    }

    /// Deletes the GL objects of `resource`, which GL keeps until the
    /// commands so far are done with them. An attachment of the open pass
    /// goes when the pass ends.
    fn destroy(&mut self, resource: ResourceId) -> Result<(), GpuError> {
        self.dependents.destroy(resource)?;
        match resource {
            ResourceId::Buffer(id) => {
                let Some(buffer) = self.buffers.remove(id) else { return Ok(()) };
                let object = match buffer.object {
                    BufferObject::Buffer(object) => Some(object),
                    BufferObject::CpuUniform => None,
                    BufferObject::Elements(key) => self.elements.remove(key).and_then(|elements| elements.object),
                };
                if let Some(object) = object {
                    self.delete(|gl, state| delete_buffer(gl, state, object));
                }
            }
            ResourceId::Texture(id) => {
                let Some(texture) = self.textures.remove(id) else { return Ok(()) };
                let owned = texture.object.owned();
                #[cfg(all(unix, not(target_vendor = "apple")))]
                if let Object::Video { lease, .. } = texture.object {
                    self.pending_frame_images.push(lease);
                }
                match &mut self.pass {
                    Some(pass) if pass.textures.contains(&id) => pass.destroyed.push((id, owned)),
                    _ => self.delete_texture(id, owned),
                }
            }
            ResourceId::Sampler(id) => {
                if let Some(sampler) = self.samplers.remove(id) {
                    self.delete(|gl, state| {
                        for object in [Some(sampler.object), sampler.unmipmapped].into_iter().flatten() {
                            state.forget_sampler(object);
                            // SAFETY: the sampler is alive, and only this backend's.
                            unsafe { gl.delete_sampler(object) };
                        }
                    });
                }
            }
            ResourceId::Shader(id) => {
                if let Some(program) = self.shaders.remove(id) {
                    self.delete(|gl, state| delete_program(gl, state, program.object));
                }
            }
            ResourceId::Pipeline(id) => drop(self.pipelines.remove(id)),
            ResourceId::Bindings(id) => drop(self.bindings.remove(id)),
            ResourceId::Geometry(id) => {
                if let Some(geometry) = self.geometries.remove(id) {
                    self.delete(|gl, state| delete_vertex_arrays(gl, state, &geometry));
                }
            }
            ResourceId::Readback(id) => drop(self.readbacks.remove(id)),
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
        let color = desc.color.map(|attachment| attachment.texture);
        let color_store = desc.color.map_or(StoreOp::Store, |attachment| attachment.store);
        let resolve_target = desc.color.and_then(|attachment| attachment.resolve_target);
        let depth_stencil = desc.depth_stencil.map(|attachment| attachment.texture);
        let (framebuffer, resolve) = self.current(|gpu| -> Result<_, GpuError> {
            let framebuffer = gpu.framebuffer_of(color, depth_stencil, desc.label)?;
            let resolve = match resolve_target {
                Some(resolve_id) => {
                    let resolve_fb = gpu.framebuffer_of(Some(resolve_id), None, desc.label)?;
                    let needs_intermediate = resolve_fb.is_none()
                        && gpu.textures.get(resolve_id).is_some_and(|t| matches!(t.object, Object::Framebuffer(None)))
                        && !gpu.preserves_alpha(resolve_id);
                    let intermediate = if needs_intermediate {
                        let format =
                            color.and_then(|id| gpu.textures.get(id)).map_or(TextureFormat::Rgba8Unorm, |t| t.format);
                        Some(gpu.resolve_scratch_fbo(target.size, format)?)
                    } else {
                        None
                    };
                    Some(PassResolve { framebuffer: resolve_fb, intermediate })
                }
                None => None,
            };
            Ok((framebuffer, resolve))
        })?;
        let textures = [color, depth_stencil, resolve_target].into_iter().flatten().collect();
        let discards = match desc.depth_stencil {
            Some(attachment) if self.invalidates => {
                let has_stencil =
                    self.textures.get(attachment.texture).is_some_and(|texture| texture.format.has_stencil());
                discarded_attachments(framebuffer, attachment, has_stencil, self.quirks.keeps_loaded_depth_stencil)
            }
            _ => Vec::new(),
        };
        // Ended by `end_pass`.
        self.context.make_current();
        self.pass = Some(OpenPass {
            state: PassState::new(target),
            framebuffer,
            attachments: (color.is_some(), depth_stencil.is_some()),
            color_store,
            resolve,
            discards,
            textures,
            destroyed: Vec::new(),
        });
        #[cfg(feature = "bench")]
        if let Some(timer) = &mut self.timer {
            // The pass has the context current.
            timer.begin(self.context.gl());
        }
        let clear_color = desc.color.and_then(|attachment| match attachment.load {
            LoadOp::Clear(color) => Some(color),
            LoadOp::Load => None,
        });
        let (clear_depth, clear_stencil) = desc.depth_stencil.map_or((None, None), |attachment| {
            let has_stencil = self.textures.get(attachment.texture).is_some_and(|texture| texture.format.has_stencil());
            let depth = match attachment.depth {
                LoadOp::Clear(depth) => Some(depth),
                LoadOp::Load => None,
            };
            let stencil = match attachment.stencil {
                LoadOp::Clear(stencil) if has_stencil => Some(stencil as i32),
                _ => None,
            };
            (depth, stencil)
        });
        self.current(|gpu| {
            gpu.bind_pass();
            let (gl, state) = gpu.context.parts();
            state.clear(gl, clear_color, clear_depth, clear_stencil);
        });
        Ok(())
    }

    fn draw(&mut self, draw: &Draw) -> Result<(), GpuError> {
        let open = self.pass.as_ref().ok_or_else(|| no_pass("a draw"))?;
        let pipeline = self.pipelines.require(draw.pipeline)?;
        let bindings = self.bindings.require(draw.bindings)?;
        let geometry = self.geometries.require(draw.geometry)?;
        validation::check_draw(draw, open.state.target.targets, &pipeline.tags, &bindings.tags, &geometry.tags)?;
        let changed = open.state.pipeline != Some(draw.pipeline);
        set_state(self.context.parts(), open, pipeline, changed, &draw.dynamic, &self.line_widths);
        let rebind = open.state.bindings != Some(draw.bindings);
        if rebind || bindings.elements && open.state.global_index != Some(draw.global_index) {
            let program = self.shaders.get_mut(pipeline.tags.shader).ok_or_else(|| GpuError::unknown_id("shader"))?;
            let (buffers, elements, spaced) = (&mut self.buffers, &mut self.elements, &mut self.spaced);
            bindings.bind(
                self.context.parts_with_bytes(),
                (buffers, elements, spaced),
                program,
                draw.global_index,
                rebind,
            )?;
        }
        let bases = draw.offsets();
        // The Android 8.0 emulator's GLES driver draws nothing when a draw that
        // isn't instanced reads per-instance attributes, so one instance of
        // them is an instanced draw too.
        let instanced = draw.instance_count > 1 || geometry.has_instance_attributes;
        let mode = enums::draw_mode(pipeline.state.primitive);
        if open.state.geometry != Some((draw.geometry, bases)) {
            if let Some(&(_, vertex_array)) = geometry.vertex_arrays.iter().find(|(made, _)| *made == bases) {
                let (gl, state) = self.context.parts();
                state.bind_vertex_array(gl, Some(vertex_array));
            } else {
                self.bind_vertex_array(draw.geometry, bases)?;
            }
        }
        if let Some(open) = &mut self.pass {
            open.state.pipeline = Some(draw.pipeline);
            open.state.bindings = Some(draw.bindings);
            open.state.global_index = Some(draw.global_index);
            open.state.geometry = Some((draw.geometry, bases));
            open.state.record_dynamic(draw.dynamic);
        }
        let gl = self.context.gl();
        let (count, offset) = (draw.index_count as i32, (u64::from(draw.first_index) * 2) as i32);
        // SAFETY: the draw's checks passed; its vertex array, program,
        // blocks and textures are bound.
        unsafe {
            match draw.instance_count {
                0 => {}
                n if instanced => gl.draw_elements_instanced(mode, count, glow::UNSIGNED_SHORT, offset, n as i32),
                _ => gl.draw_elements(mode, count, glow::UNSIGNED_SHORT, offset),
            }
        }
        Ok(())
    }

    /// Lends the current context: inside a pass, with its framebuffer bound
    /// and the viewport covering it.
    fn lend(&mut self, f: &mut dyn FnMut(&mut dyn Any)) -> Result<(), GpuError> {
        let Some(open) = &self.pass else {
            return self.current(|gpu| {
                let mut encoder = CustomLayerEncoder {
                    #[cfg(not(target_family = "wasm"))]
                    gl: Arc::clone(gpu.context.gl_shared()),
                    #[cfg(target_arch = "wasm32")]
                    webgl2: gpu.context.webgl2_raw().clone(),
                };
                let (gl, state) = gpu.context.parts();
                lend_context(gl, state, || f(&mut encoder));
                Ok(())
            });
        };
        let (framebuffer, size) = (open.framebuffer, open.state.target.size);
        let mut current = self.enter();
        let gpu = &mut *current;
        gpu.bind_pass();
        #[cfg(target_arch = "wasm32")]
        let web_framebuffer = framebuffer.and_then(Gl::web_framebuffer);
        let mut lent = CustomLayerPass {
            #[cfg(not(target_family = "wasm"))]
            gl: Arc::clone(gpu.context.gl_shared()),
            #[cfg(target_arch = "wasm32")]
            webgl2: gpu.context.webgl2_raw().clone(),
            #[cfg(not(target_family = "wasm"))]
            framebuffer,
            #[cfg(target_arch = "wasm32")]
            web_framebuffer,
            size,
        };
        let (gl, state) = gpu.context.parts();
        state.set_scissor(gl, None);
        lend_context(gl, state, || f(&mut lent));
        gpu.bind_pass();
        if let Some(open) = &mut gpu.pass {
            open.state.forget();
        }
        Ok(())
    }

    fn end_pass(&mut self) -> Result<(), GpuError> {
        let pass = self.pass.take().ok_or_else(|| no_pass("the end of a pass"))?;
        let mut discards = pass.discards;
        if self.invalidates && pass.attachments.0 && pass.color_store == StoreOp::Discard {
            discards.push(if pass.framebuffer.is_some() { glow::COLOR_ATTACHMENT0 } else { glow::COLOR });
        }
        if pass.resolve.is_some() || !discards.is_empty() {
            let size = pass.state.target.size;
            let invalidates = self.invalidates;
            self.current(|gpu| {
                let (gl, state) = gpu.context.parts();
                if let Some(resolve) = pass.resolve {
                    let (w, h) = (size.width as i32, size.height as i32);
                    // Scissor clips glBlitFramebuffer in GL/GLES.
                    state.set_scissor(gl, None);
                    // SAFETY: the context is current, both framebuffers are
                    // complete and match the pass dimensions, and scissor is off.
                    unsafe {
                        if let Some(intermediate) = resolve.intermediate {
                            // Two-step resolve for GLES 3.0 / WebGL2 when the
                            // default framebuffer may lack alpha: MSAA -> same-format
                            // single-sampled FBO, then single-sampled -> default FBO.
                            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, pass.framebuffer);
                            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(intermediate));
                            gl.blit_framebuffer(0, 0, w, h, 0, 0, w, h, glow::COLOR_BUFFER_BIT, glow::NEAREST);

                            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(intermediate));
                            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, resolve.framebuffer);
                            gl.blit_framebuffer(0, 0, w, h, 0, 0, w, h, glow::COLOR_BUFFER_BIT, glow::NEAREST);

                            if invalidates {
                                gl.invalidate_framebuffer(glow::READ_FRAMEBUFFER, &[glow::COLOR_ATTACHMENT0]);
                            }
                        } else {
                            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, pass.framebuffer);
                            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, resolve.framebuffer);
                            gl.blit_framebuffer(0, 0, w, h, 0, 0, w, h, glow::COLOR_BUFFER_BIT, glow::NEAREST);
                        }
                    }
                    // Separate READ/DRAW bindings diverged from `State`'s single
                    // `GL_FRAMEBUFFER` cache.
                    state.dirty_framebuffer();
                    if discards.is_empty() {
                        state.bind_framebuffer(gl, resolve.framebuffer);
                    }
                }
                if !discards.is_empty() {
                    state.bind_framebuffer(gl, pass.framebuffer);
                    // SAFETY: the context is current and has the call, and the
                    // framebuffer bound has the attachments.
                    unsafe { gl.invalidate_framebuffer(glow::FRAMEBUFFER, &discards) };
                }
            });
        }
        #[cfg(target_family = "wasm")]
        self.context.gl().flush_cmds();
        #[cfg(feature = "bench")]
        if let Some(timer) = &mut self.timer {
            // The pass has the context current.
            timer.end(self.context.gl());
        }
        for &(id, owned) in &pass.destroyed {
            self.delete_texture(id, owned);
        }
        // Ends `begin_pass`'s.
        self.context.done_current();
        Ok(())
    }

    /// Has GL run the commands so far, which with `wait` blocks until it
    /// has.
    fn flush(&mut self, wait: Wait) -> Result<(), GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("a flush"));
        }
        let blocking = wait == Wait::UntilDone;
        #[cfg(feature = "bench")]
        let has_timer = self.timer.is_some();
        #[cfg(not(feature = "bench"))]
        let has_timer = false;
        #[cfg(not(target_family = "wasm"))]
        let has_in_flight = !self.pending_frame_images.is_empty() || !self.in_flight_images.is_empty();
        #[cfg(target_family = "wasm")]
        let has_in_flight = false;
        #[cfg(target_family = "wasm")]
        self.context.gl().flush_cmds();
        if !blocking && !has_timer && !has_in_flight {
            return Ok(());
        }
        self.current(|gpu| {
            if blocking {
                // SAFETY: the context is current.
                unsafe { gpu.context.gl().finish() };
            }
            #[cfg(not(target_family = "wasm"))]
            {
                let gl = gpu.context.gl();
                if !gpu.pending_frame_images.is_empty() {
                    let batch = std::mem::take(&mut gpu.pending_frame_images);
                    if blocking {
                        drop(batch);
                    } else {
                        // SAFETY: the context is current.
                        if let Ok(fence) = unsafe { gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0) } {
                            // SAFETY: the context is current; flush so the fence is submitted.
                            unsafe { gl.flush() };
                            gpu.in_flight_images.push((fence, batch));
                        } else {
                            // Never drop leases while GPU reads may still be in flight.
                            // SAFETY: the context is current.
                            unsafe { gl.finish() };
                            drop(batch);
                        }
                    }
                }
                // SAFETY: the context is current.
                unsafe {
                    drain_in_flight_images(gl, &mut gpu.in_flight_images, blocking);
                }
            }
            #[cfg(feature = "bench")]
            if let Some(timer) = &mut gpu.timer {
                timer.collect(gpu.context.gl());
            }
        });
        Ok(())
    }

    fn read_texture(&mut self, texture: TextureId, region: TextureRegion) -> Result<ReadbackId, GpuError> {
        if self.pass.is_some() {
            return Err(open_pass("a readback"));
        }
        let readback = {
            let (_, info) = self.lookup();
            validation::check_readback(info(texture), region)?
        };
        let entry = self.textures.get(texture).ok_or_else(|| GpuError::unknown_id("texture"))?;
        let height = entry.size.height;
        let red = match readback.format {
            TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => false,
            TextureFormat::R8Unorm => true,
            format => return Err(GpuError::unsupported(format!("reading {format:?} texels back"))),
        };
        let rgba = self.current(|gpu| {
            let finish_before_readback = gpu.quirks.finish_before_readback;
            let framebuffer = gpu.framebuffer_of(Some(texture), None, "readback")?;
            let (gl, state, bytes) = gpu.context.parts_with_bytes();
            state.bind_framebuffer(gl, framebuffer);
            if finish_before_readback {
                // SAFETY: the context is current.
                unsafe {
                    gl.finish();
                }
            }
            // GL records an error instead of failing a call, and a failed
            // read leaves the zeros `read_pixels` starts with, which look like
            // a blank frame. Errors recorded before the read belong to other
            // calls: they're logged, so that what follows is the read's.
            for _error in take_errors(gl) {}
            let rgba = read_pixels((gl, state, bytes), height, region);
            if let Some(error) = take_errors(gl).next() {
                return Err(GpuError::invalid(format!("reading the texture back failed (GL error {error:#x})")));
            }
            // Reading the pixels waited for the passes before it.
            #[cfg(feature = "bench")]
            if let Some(timer) = &mut gpu.timer {
                timer.collect(gl);
            }
            Ok::<_, GpuError>(rgba)
        })?;
        let texels = if red { rgba.as_chunks::<4>().0.iter().map(|&[red, ..]| red).collect() } else { rgba };
        Ok(self.readbacks.insert(texels))
    }

    fn take_readback(&mut self, readback: ReadbackId, _wait: Wait) -> Result<Option<Vec<u8>>, GpuError> {
        self.readbacks.take(readback).map(Some)
    }
}

impl Drop for GlGpu {
    /// Deletes the backend's objects.
    fn drop(&mut self) {
        // An open pass has the context current already.
        let destroyed = if let Some(pass) = self.pass.take() {
            pass.destroyed
        } else {
            self.context.make_current();
            Vec::new()
        };
        let mut textures = Vec::new();
        for (_, texture) in self.textures.drain() {
            if let Some(name) = texture.object.owned() {
                textures.push(name);
            }
            #[cfg(all(unix, not(target_vendor = "apple")))]
            if let Object::Video { lease, .. } = texture.object {
                self.pending_frame_images.push(lease);
            }
        }
        let (gl, state) = self.context.parts();
        let buffers = self.buffers.drain().filter_map(|(_, buffer)| match buffer.object {
            BufferObject::Buffer(object) => Some(object),
            BufferObject::CpuUniform | BufferObject::Elements(_) => None,
        });
        for buffer in buffers.chain(self.elements.drain().filter_map(|(_, elements)| elements.object)) {
            delete_buffer(gl, state, buffer);
        }
        for (_, program) in self.shaders.drain() {
            delete_program(gl, state, program.object);
        }
        for (_, build) in self.prepared.drain() {
            for stage in build.stages {
                // SAFETY: the shader is alive, and only the backend's.
                unsafe { gl.delete_shader(stage) };
            }
            delete_program(gl, state, build.object);
        }
        for (_, geometry) in self.geometries.drain() {
            delete_vertex_arrays(gl, state, &geometry);
        }
        #[cfg(feature = "bench")]
        if let Some(timer) = &mut self.timer {
            timer.destroy(gl);
        }
        // SAFETY: the context is current, and the objects are alive and
        // only this backend's.
        unsafe {
            for owned in destroyed.into_iter().filter_map(|(_, owned)| owned).chain(textures) {
                match owned {
                    OwnedGlObject::Texture(name) => {
                        state.forget_texture(name);
                        gl.delete_texture(name);
                    }
                    OwnedGlObject::Renderbuffer(name) => {
                        gl.delete_renderbuffer(name);
                    }
                }
            }
            for (_, sampler) in self.samplers.drain() {
                for object in [Some(sampler.object), sampler.unmipmapped].into_iter().flatten() {
                    state.forget_sampler(object);
                    gl.delete_sampler(object);
                }
            }
            for &framebuffer in self.framebuffers.values().chain(self.copy_framebuffer.iter()) {
                state.forget_framebuffer(framebuffer);
                gl.delete_framebuffer(framebuffer);
            }
            if let Some(scratch) = self.resolve_scratch.take() {
                state.forget_framebuffer(scratch.framebuffer);
                gl.delete_framebuffer(scratch.framebuffer);
                gl.delete_renderbuffer(scratch.renderbuffer);
            }
            if let Some(vertex_array) = self.vertex_array {
                state.forget_vertex_array(vertex_array);
                gl.delete_vertex_array(vertex_array);
            }
        }
        // Finish any unfenced pending copies/video reads and wait on in-flight
        // fences so `GpuImage` leases drop only after GL textures are deleted
        // and GPU reads complete.
        #[cfg(not(target_family = "wasm"))]
        {
            if !self.pending_frame_images.is_empty() {
                // SAFETY: the context is current.
                unsafe { gl.finish() };
                self.pending_frame_images.clear();
            }
            // SAFETY: the context is current.
            unsafe {
                drain_in_flight_images(gl, &mut self.in_flight_images, true);
            }
        }
        #[cfg(not(target_family = "wasm"))]
        if let Some(device) = &self.device {
            device.drain_retired_textures(gl);
        }
        // Ends this call's, or `begin_pass`'s.
        self.context.done_current();
    }
}

/// Polls (or waits on when `wait` is true) fences guarding `write_texture_from_gpu`
/// copy batches and drops completed `GpuImage` leases.
#[cfg(not(target_family = "wasm"))]
unsafe fn drain_in_flight_images(gl: &Gl, in_flight: &mut Vec<(FenceID, Vec<mln_gfx::gpu::GpuImage>)>, wait: bool) {
    let mut keep = Vec::new();
    for (fence, batch) in in_flight.drain(..) {
        let flags = if wait { glow::SYNC_FLUSH_COMMANDS_BIT } else { 0 };
        let status = loop {
            let timeout = if wait { i32::MAX } else { 0 };
            // SAFETY: `gl` is current and `fence` is a live sync object from this context.
            let status = unsafe { gl.client_wait_sync(fence, flags, timeout) };
            if !wait || status != glow::TIMEOUT_EXPIRED {
                break status;
            }
        };
        if wait || status == glow::ALREADY_SIGNALED || status == glow::CONDITION_SATISFIED {
            // SAFETY: `fence` is no longer needed.
            unsafe { gl.delete_sync(fence) };
            drop(batch);
        } else {
            keep.push((fence, batch));
        }
    }
    *in_flight = keep;
}

/// A [`GlGpu`] with its context current until it drops
/// ([`GlGpu::enter`]).
pub(crate) struct CurrentGpu<'a>(&'a mut GlGpu);

impl Deref for CurrentGpu<'_> {
    type Target = GlGpu;

    fn deref(&self) -> &GlGpu {
        self.0
    }
}

impl DerefMut for CurrentGpu<'_> {
    fn deref_mut(&mut self) -> &mut GlGpu {
        self.0
    }
}

impl Drop for CurrentGpu<'_> {
    fn drop(&mut self) {
        self.0.context.done_current();
    }
}

#[cfg(all(unix, not(target_vendor = "apple")))]
pub(crate) fn image_error(error: Option<khronos_egl::Error>, message: String) -> GpuError {
    match error {
        Some(khronos_egl::Error::BadAlloc) => GpuError::out_of_memory(message),
        _ => GpuError::unsupported(message),
    }
}

/// The context is current and `bind` attaches the image to the new texture.
#[cfg(all(unix, not(target_vendor = "apple")))]
pub(crate) fn video_texture(
    gl: &Gl,
    state: &mut State,
    bind: impl FnOnce(&mut State, TextureID),
) -> Result<TextureID, GpuError> {
    take_errors(gl).for_each(drop);
    // SAFETY: the context is current, and the texture is owned here until success.
    let texture = unsafe { gl.create_texture() }
        .map_err(|message| texture_error(take_errors(gl)).unwrap_or_else(|| GpuError::invalid(message)))?;
    bind(state, texture);
    if let Some(error) = texture_error(take_errors(gl)) {
        state.forget_texture(texture);
        // SAFETY: the texture was created above and did not escape.
        unsafe { gl.delete_texture(texture) };
        return Err(error);
    }
    Ok(texture)
}

#[cfg(any(test, all(unix, not(target_vendor = "apple"))))]
/// GL reports errors in arbitrary order. Allocation failure is retryable
/// even when another error flag is also set.
fn texture_error(errors: impl Iterator<Item = u32>) -> Option<GpuError> {
    let error = errors.max_by_key(|&e| e == glow::OUT_OF_MEMORY)?;
    let message = format!("importing a video texture: OpenGL error {error:#x}");
    Some(if error == glow::OUT_OF_MEMORY { GpuError::out_of_memory(message) } else { GpuError::unsupported(message) })
}

/// Whether WebGL2 guarantees `format` is color- or depth/stencil-renderable
/// without an optional extension (excluding floating-point color formats,
/// which require `EXT_color_buffer_float` / `EXT_color_buffer_half_float`).
fn guaranteed_webgl2_renderable(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::R8Unorm
            | TextureFormat::Rg8Unorm
            | TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Rgb10a2Unorm
            | TextureFormat::Depth16Unorm
            | TextureFormat::Depth32Float
            | TextureFormat::Depth24PlusStencil8
            | TextureFormat::Depth32FloatStencil8
    )
}

/// Whether `texture` is a backend-owned WebGL2 texture or renderbuffer whose
/// format is guaranteed renderable without checking framebuffer completeness.
fn guaranteed_webgl2_attachment(texture: &Texture) -> bool {
    matches!(texture.object, Object::Texture { .. } | Object::Renderbuffer { .. })
        && guaranteed_webgl2_renderable(texture.format)
}

#[cfg(test)]
mod video_tests {
    use super::*;

    #[test]
    fn allocation_failure_does_not_rule_out_future_imports() {
        let errors = [glow::INVALID_OPERATION, glow::OUT_OF_MEMORY, glow::INVALID_VALUE];
        assert!(
            matches!(texture_error(errors.into_iter()), Some(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::OutOfMemory(_)))
        );
        assert!(
            matches!(texture_error([glow::INVALID_OPERATION].into_iter()), Some(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Unsupported(_)))
        );
    }
}

#[cfg(test)]
mod storage_window_tests {
    use super::*;

    #[test]
    fn detects_adreno_3xx_renderers_directly_and_under_angle() {
        assert!(is_adreno_3xx("Adreno (TM) 308"));
        assert!(is_adreno_3xx("Adreno (TM) 330"));
        assert!(is_adreno_3xx("Adreno 306"));
        assert!(is_adreno_3xx("ANGLE (Qualcomm, Adreno (TM) 308, OpenGL ES 3.0 V@0502.0)"));
        assert!(!is_adreno_3xx("Adreno (TM) 619"));
        assert!(!is_adreno_3xx("ANGLE (Qualcomm, Adreno (TM) 830, OpenGL ES 3.2)"));
        assert!(!is_adreno_3xx("Adreno (TM) 3000"));
        assert!(!is_adreno_3xx("ANGLE (Apple, ANGLE Metal Renderer: Apple M5 Pro, Unspecified Version)"));
        assert!(!is_adreno_3xx("Apple M1, or similar"));
        assert!(!is_adreno_3xx("WebKit WebGL"));
    }

    #[test]
    fn guaranteed_webgl2_renderable_excludes_float_and_bgra_formats() {
        assert!(guaranteed_webgl2_renderable(TextureFormat::Rgba8Unorm));
        assert!(guaranteed_webgl2_renderable(TextureFormat::R8Unorm));
        assert!(guaranteed_webgl2_renderable(TextureFormat::Depth24PlusStencil8));
        assert!(guaranteed_webgl2_renderable(TextureFormat::Depth32Float));
        assert!(!guaranteed_webgl2_renderable(TextureFormat::R16Float));
        assert!(!guaranteed_webgl2_renderable(TextureFormat::Rgba16Float));
        assert!(!guaranteed_webgl2_renderable(TextureFormat::Rgba32Float));
        assert!(!guaranteed_webgl2_renderable(TextureFormat::Bgra8Unorm));
    }
}

#[cfg(test)]
mod uniform_dedup_tests {
    use super::*;

    #[derive(Default)]
    struct RecordingSink {
        emitted: Vec<(&'static str, Vec<u32>)>,
    }

    impl UniformSink for RecordingSink {
        type Location = &'static str;

        unsafe fn uniform_1_f32(&mut self, location: &&'static str, x: f32) {
            self.emitted.push((*location, vec![x.to_bits()]));
        }

        unsafe fn uniform_1_i32(&mut self, location: &&'static str, x: i32) {
            self.emitted.push((*location, vec![x as u32]));
        }

        unsafe fn uniform_1_u32(&mut self, location: &&'static str, x: u32) {
            self.emitted.push((*location, vec![x]));
        }

        unsafe fn uniform_2_f32(&mut self, location: &&'static str, x: f32, y: f32) {
            self.emitted.push((*location, vec![x.to_bits(), y.to_bits()]));
        }

        unsafe fn uniform_3_f32(&mut self, location: &&'static str, x: f32, y: f32, z: f32) {
            self.emitted.push((*location, vec![x.to_bits(), y.to_bits(), z.to_bits()]));
        }

        unsafe fn uniform_4_f32(&mut self, location: &&'static str, x: f32, y: f32, z: f32, w: f32) {
            self.emitted.push((*location, vec![x.to_bits(), y.to_bits(), z.to_bits(), w.to_bits()]));
        }

        unsafe fn uniform_4_u32(&mut self, location: &&'static str, x: u32, y: u32, z: u32, w: u32) {
            self.emitted.push((*location, vec![x, y, z, w]));
        }

        unsafe fn uniform_4_f32_slice(&mut self, location: &&'static str, values: &[f32]) {
            self.emitted.push((*location, values.iter().map(|v| v.to_bits()).collect()));
        }

        unsafe fn uniform_matrix_4_f32_slice(&mut self, location: &&'static str, values: &[f32]) {
            self.emitted.push((*location, values.iter().map(|v| v.to_bits()).collect()));
        }
    }

    fn build_fields(spec: &[(&'static str, usize, MemberType)]) -> Vec<UniformField<&'static str>> {
        spec.iter().map(|&(location, offset, ty)| UniformField { location, offset, ty }).collect()
    }

    #[test]
    fn struct_upload_only_emits_fields_whose_words_changed() {
        let fields = build_fields(&[
            ("matrix", 0, MemberType::Mat4),
            ("color", 64, MemberType::Vec4),
            ("offset", 80, MemberType::Vec2),
            ("opacity", 88, MemberType::Float),
            ("flags", 92, MemberType::Int),
            ("bits", 96, MemberType::UVec4),
        ]);
        let mut data = [0u32; 28];
        data[0] = 1.0f32.to_bits();
        data[16] = 0.5f32.to_bits();
        data[20] = 2.0f32.to_bits();
        data[22] = 0.75f32.to_bits();
        data[23] = 3;
        data[24] = 0x1234_5678;

        let mut sink = RecordingSink::default();
        let mut last_words = Vec::new();

        // First upload emits all 6 fields.
        unsafe { upload_struct_fields(&mut sink, &fields, bytemuck::cast_slice(&data), &mut last_words) };
        let names: Vec<&str> = sink.emitted.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["matrix", "color", "offset", "opacity", "flags", "bits"]);

        // Identical bytes emit nothing.
        sink.emitted.clear();
        unsafe { upload_struct_fields(&mut sink, &fields, bytemuck::cast_slice(&data), &mut last_words) };
        assert_eq!(sink.emitted, Vec::new());

        // Changing only `matrix` emits ONLY `matrix`.
        data[15] = 4.0f32.to_bits();
        unsafe { upload_struct_fields(&mut sink, &fields, bytemuck::cast_slice(&data), &mut last_words) };
        assert_eq!(sink.emitted.len(), 1);
        assert_eq!(sink.emitted[0].0, "matrix");
        assert_eq!(sink.emitted[0].1[15], 4.0f32.to_bits());

        // Changing only `bits` emits ONLY `bits`.
        sink.emitted.clear();
        data[27] = 99;
        unsafe { upload_struct_fields(&mut sink, &fields, bytemuck::cast_slice(&data), &mut last_words) };
        assert_eq!(sink.emitted.len(), 1);
        assert_eq!(sink.emitted[0].0, "bits");
        assert_eq!(sink.emitted[0].1, [0x1234_5678, 0, 0, 99]);

        // Changing only `opacity` (including +0.0 vs -0.0) emits ONLY `opacity`.
        sink.emitted.clear();
        data[22] = 0.0f32.to_bits();
        unsafe { upload_struct_fields(&mut sink, &fields, bytemuck::cast_slice(&data), &mut last_words) };
        assert_eq!(sink.emitted.len(), 1);
        assert_eq!(sink.emitted[0].0, "opacity");

        sink.emitted.clear();
        data[22] = (-0.0f32).to_bits();
        unsafe { upload_struct_fields(&mut sink, &fields, bytemuck::cast_slice(&data), &mut last_words) };
        assert_eq!(sink.emitted.len(), 1);
        assert_eq!(sink.emitted[0].0, "opacity");
    }

    #[test]
    fn single_mat4_at_zero_deduplicates_and_handles_unaligned_and_short_bytes() {
        let fields = build_fields(&[("matrix", 0, MemberType::Mat4)]);
        let mut mat = [0.0f32; 16];
        mat[0] = 1.0;
        mat[5] = 2.0;
        mat[10] = 3.0;
        mat[15] = 1.0;

        let mut sink = RecordingSink::default();
        let mut last_words = Vec::new();

        // First upload emits the 16-word matrix.
        unsafe { upload_struct_fields(&mut sink, &fields, bytemuck::cast_slice(&mat), &mut last_words) };
        assert_eq!(sink.emitted.len(), 1);
        assert_eq!(sink.emitted[0].0, "matrix");
        assert_eq!(sink.emitted[0].1[5], 2.0f32.to_bits());

        // Identical bytes emit nothing.
        sink.emitted.clear();
        unsafe { upload_struct_fields(&mut sink, &fields, bytemuck::cast_slice(&mat), &mut last_words) };
        assert_eq!(sink.emitted, Vec::new());

        // Unaligned byte slice with a changed element emits the updated matrix.
        mat[12] = -7.5;
        let mut padded = [0u8; 65];
        padded[1..65].copy_from_slice(bytemuck::cast_slice(&mat));
        unsafe { upload_struct_fields(&mut sink, &fields, &padded[1..65], &mut last_words) };
        assert_eq!(sink.emitted.len(), 1);
        assert_eq!(sink.emitted[0].1[12], (-7.5f32).to_bits());

        // Short slice (fewer than 64 bytes) zero-pads without panicking.
        sink.emitted.clear();
        unsafe { upload_struct_fields(&mut sink, &fields, &[0u8; 16], &mut last_words) };
        assert_eq!(sink.emitted.len(), 1);
        assert_eq!(sink.emitted[0].1, [0; 16]);
    }
}
