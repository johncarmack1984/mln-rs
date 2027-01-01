//! The interface a GPU backend implements: resources the backend owns and
//! the caller names by id, objects prepared from them, and draws.
//!
//! A [`Gpu`] keeps each kind of resource in a slot map keyed by its id, so a
//! resource holds no pointer back to the backend, and the caller decides
//! when one goes. What a draw reads is prepared ahead of it, and checked
//! then: a [`ShaderId`]'s pipelines ([`Gpu::create_pipeline`]), the buffers
//! and textures it binds ([`Gpu::create_bindings`]) and its vertex and
//! index buffers ([`Gpu::create_geometry`]). A [`Draw`] names one of each,
//! between [`Gpu::begin_pass`] and [`Gpu::end_pass`], and the backend
//! records it at once.
//!
//! Bindings use the shaders' own numbering: a buffer binds at the id the
//! program declares it at, or the engine's
//! ([`shaders::bindings`](crate::shaders::bindings)), and a texture and a
//! vertex attribute at the slot and location the program declares them at
//! ([`Program`]). Each
//! backend maps them to its own slots, groups, descriptor sets or shader
//! locations.

mod ids;
#[cfg(not(target_family = "wasm"))]
mod once_cache;
mod pages;
mod pass;
mod staging;
pub mod validation;
mod windows;

use std::any::Any;
use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, Weak};

pub use self::ids::{
    BindingsId, BufferId, GeometryId, Id, IdData, PipelineId, ReadbackId, ResourceId, SamplerId, ShaderId, SlotMap,
    TextureId,
};
#[cfg(not(target_family = "wasm"))]
pub use self::once_cache::OnceCache;
pub use self::pages::{PageSlot, Pages};
pub use self::pass::{DynamicChanges, PassState};
pub use self::staging::StagingPages;
pub use self::windows::{BufferWindows, WindowRing, WindowSync};
use crate::color_mode::{BlendFunction, Mask, Rgba};
use crate::cull_face_mode::CullFaceMode;
use crate::depth_mode::DepthMode;
use crate::gfx_types::{AttributeDataType, DrawModeType};
use crate::projection_variant::ProjectionVariant;
use crate::shaders::bindings::{BufferBinding, TextureSlot};
use crate::shaders::program::{
    Attribute, CLIP_LAYER_DEPTH_DEFINE, Define, ENGINE_DEFINES, GLOBE_DEFINE, Program, ProgramBuffer, ProgramTexture,
    PropertySet, TERRAIN_DEFINE, UNIFORM_DEFINE_PREFIX, Variants,
};
use crate::size::Size;
use crate::stencil_mode::{StencilMode, Test};
use crate::texture2d::SamplerState;
use crate::types::{CompareFunction, DepthMaskType, StencilOpType};
use crate::video::ImportedPlanes;

/// Why a [`Gpu`] call failed.
///
/// Boxed so `Result<(), GpuError>` is one pointer wide.
#[derive(Clone, Debug, thiserror::Error)]
#[error("{}", .0)]
pub struct GpuError(Box<GpuErrorKind>);

/// The failure kind carried by [`GpuError`].
#[derive(Clone, Debug, thiserror::Error)]
pub enum GpuErrorKind {
    /// The call named a resource this backend doesn't have: one another
    /// backend made, or one already destroyed.
    #[error("no such {0}")]
    UnknownId(&'static str),
    /// A destroy of a resource that live pipelines, bindings or geometry
    /// were made of, which debug builds refuse.
    #[error("the {0} is in use by pipelines, bindings or geometry")]
    InUse(&'static str),
    /// The backend can't make what the descriptor asks for, such as a
    /// texture format the device lacks.
    #[error("unsupported: {0}")]
    Unsupported(Cow<'static, str>),
    /// The backend rejected the call: a shader that doesn't compile, a
    /// descriptor its API refuses, bindings missing a buffer their shader
    /// reads, or a draw past its geometry.
    #[error("{0}")]
    Invalid(Cow<'static, str>),
    /// The device ran out of memory for the call. The same call may succeed
    /// once memory is freed.
    #[error("out of memory: {0}")]
    OutOfMemory(Cow<'static, str>),
}

impl GpuError {
    #[cold]
    #[inline(never)]
    fn boxed(kind: GpuErrorKind) -> Self {
        Self(Box::new(kind))
    }

    #[cold]
    #[must_use]
    pub fn unknown_id(what: &'static str) -> Self {
        Self::boxed(GpuErrorKind::UnknownId(what))
    }

    #[cold]
    #[must_use]
    pub fn in_use(what: &'static str) -> Self {
        Self::boxed(GpuErrorKind::InUse(what))
    }

    #[cold]
    pub fn unsupported(message: impl Into<Cow<'static, str>>) -> Self {
        Self::boxed(GpuErrorKind::Unsupported(message.into()))
    }

    #[cold]
    pub fn invalid(message: impl Into<Cow<'static, str>>) -> Self {
        Self::boxed(GpuErrorKind::Invalid(message.into()))
    }

    #[cold]
    pub fn out_of_memory(message: impl Into<Cow<'static, str>>) -> Self {
        Self::boxed(GpuErrorKind::OutOfMemory(message.into()))
    }

    /// The underlying failure kind.
    #[must_use]
    pub fn kind(&self) -> &GpuErrorKind {
        &self.0
    }
}

/// Set of power-of-two MSAA sample counts (`1`, `2`, `4`, `8`, `16`) that a
/// backend's render targets support.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SampleCounts(u8);

impl Default for SampleCounts {
    fn default() -> Self {
        Self::ONE
    }
}

impl SampleCounts {
    pub const ONE: Self = Self(1 << 0);
    pub const TWO: Self = Self(1 << 1);
    pub const FOUR: Self = Self(1 << 2);
    pub const EIGHT: Self = Self(1 << 3);
    pub const SIXTEEN: Self = Self(1 << 4);

    const fn bit(count: u8) -> Option<u8> {
        match count {
            1 => Some(1 << 0),
            2 => Some(1 << 1),
            4 => Some(1 << 2),
            8 => Some(1 << 3),
            16 => Some(1 << 4),
            _ => None,
        }
    }

    /// Whether `count` is in this set.
    #[must_use]
    pub const fn contains(self, count: u8) -> bool {
        match Self::bit(count) {
            Some(bit) => self.0 & bit != 0,
            None => false,
        }
    }

    /// Returns `self` with `count` added (ignoring values other than 1, 2, 4, 8, 16).
    #[must_use]
    pub const fn with(self, count: u8) -> Self {
        match Self::bit(count) {
            Some(bit) => Self(self.0 | bit),
            None => self,
        }
    }

    /// Returns the intersection of two sets.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Resolves a requested sample count to the highest supported count in
    /// `self` that does not exceed `requested`, or `1` when `requested <= 1`
    /// or no multisampled count at or below `requested` is supported.
    #[must_use]
    pub const fn resolve(self, requested: u32) -> u8 {
        const CANDIDATES: [u8; 4] = [16, 8, 4, 2];
        if requested <= 1 {
            return 1;
        }
        let mut i = 0;
        while i < CANDIDATES.len() {
            let count = CANDIDATES[i];
            if (count as u32) <= requested && self.contains(count) {
                return count;
            }
            i += 1;
        }
        1
    }

    /// The highest sample count in this set, or `1` if empty.
    #[must_use]
    pub const fn max_count(self) -> u8 {
        self.resolve(16)
    }
}

/// What a backend's device allows, and how the renderer draws on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Caps {
    /// The alignment of the offset a uniform or storage buffer binds at.
    pub buffer_offset_alignment: u32,
    /// The widest and tallest texture.
    pub max_texture_size: u32,
    /// Whether passes draw into textures of `Rgba16Float`.
    pub half_float_render_targets: bool,
    pub clip_depth: ClipDepthRange,
    /// Where texel `(0, 0)` of a render target lies in NDC.
    pub framebuffer_origin: FramebufferOrigin,
    /// How the renderer clears the stencil inside a pass.
    pub stencil_clear: StencilClearMethod,
    /// Whether the device rasterizes on the CPU, as Mesa's llvmpipe and
    /// lavapipe do. Their vertex pipeline runs once per instance, so an
    /// instanced draw costs about as much as a draw of each instance.
    pub cpu_rasterizer: bool,
    /// The widest line in pixels that a pipeline of line primitives draws
    /// ([`DynamicState::line_width`]): 1 on a device without wide lines.
    pub max_line_width: f32,
    /// Whether bindings bind [`Vertex`](BufferUsage::Vertex) buffers too,
    /// which shaders read as storage buffers. The renderer draws the walls
    /// of fill extrusions there as quads whose vertex shader reads the
    /// bucket's vertices by vertex index, rather than as instances.
    pub binds_vertex_buffers: bool,
    /// Whether flat 2D fill and line layers clip disjoint tiles in their
    /// fragment shader rather than against per-tile stencil masks. WebGPU sets
    /// this so consecutive tile draws share stencil state and can be recorded
    /// into `RenderBundle`s (`GPURenderBundleEncoder` cannot change stencil
    /// reference values), and browser WebGL2 sets it to eliminate per-tile
    /// clip-mask draws and `stencilFunc` call overhead; native backends keep
    /// hardware stencil clipping so mobile TBDR GPUs retain full early-Z/HSR.
    pub shader_tile_clip: bool,
    /// MSAA sample counts supported for color and depth-stencil render targets.
    pub sample_counts: SampleCounts,
}

impl Caps {
    /// True when this build can only target the browser's WebGPU backend
    /// (`mln_webgpu` on `wasm32`, with no other shader languages compiled in).
    const WEB_WEBGPU_ONLY: bool = cfg!(all(
        target_family = "wasm",
        feature = "wgsl",
        not(any(feature = "glsl-es", feature = "msl", feature = "hlsl", feature = "glsl", feature = "spirv")),
    ));

    /// True when this build can only target the browser's WebGL2 backend
    /// (`mln_gl` on `wasm32`, with no other shader languages compiled in).
    const WEB_WEBGL2_ONLY: bool = cfg!(all(
        target_family = "wasm",
        feature = "glsl-es",
        not(any(feature = "wgsl", feature = "msl", feature = "hlsl", feature = "glsl", feature = "spirv")),
    ));

    /// Whether passes can draw into `Rgba16Float` textures.
    ///
    /// Constant `true` on browser WebGPU-only builds (`rgba16float` is core
    /// WebGPU); remains runtime on WebGL2 where `EXT_color_buffer_float` /
    /// `EXT_color_buffer_half_float` is an optional extension.
    #[inline]
    #[must_use]
    pub const fn half_float_render_targets(&self) -> bool {
        if Self::WEB_WEBGPU_ONLY { true } else { self.half_float_render_targets }
    }

    /// How clip-space depth is mapped on this device.
    #[inline]
    #[must_use]
    pub const fn clip_depth(&self) -> ClipDepthRange {
        if Self::WEB_WEBGPU_ONLY {
            ClipDepthRange::ZeroToOne
        } else if Self::WEB_WEBGL2_ONLY {
            ClipDepthRange::NegativeOneToOne
        } else {
            self.clip_depth
        }
    }

    /// Where texel `(0, 0)` of a rendered texture lies in NDC.
    #[inline]
    #[must_use]
    pub const fn framebuffer_origin(&self) -> FramebufferOrigin {
        if Self::WEB_WEBGPU_ONLY {
            FramebufferOrigin::TopLeft
        } else if Self::WEB_WEBGL2_ONLY {
            FramebufferOrigin::BottomLeft
        } else {
            self.framebuffer_origin
        }
    }

    /// How the renderer clears the stencil inside an open pass.
    #[inline]
    #[must_use]
    pub const fn stencil_clear(&self) -> StencilClearMethod {
        if Self::WEB_WEBGPU_ONLY || Self::WEB_WEBGL2_ONLY { StencilClearMethod::Draw } else { self.stencil_clear }
    }

    /// Whether the renderer should avoid instanced geometry fallbacks for
    /// native CPU rasterizers (`llvmpipe`, `lavapipe`, WARP).
    #[inline]
    #[must_use]
    pub const fn cpu_rasterizer(&self) -> bool {
        if Self::WEB_WEBGPU_ONLY || Self::WEB_WEBGL2_ONLY { false } else { self.cpu_rasterizer }
    }

    /// The widest line in pixels supported by line primitives.
    #[inline]
    #[must_use]
    pub const fn max_line_width(&self) -> f32 {
        if Self::WEB_WEBGPU_ONLY || Self::WEB_WEBGL2_ONLY { 1.0 } else { self.max_line_width }
    }

    /// Whether vertex buffers can also be bound as read-only storage buffers.
    #[inline]
    #[must_use]
    pub const fn binds_vertex_buffers(&self) -> bool {
        if Self::WEB_WEBGPU_ONLY {
            true
        } else if Self::WEB_WEBGL2_ONLY {
            false
        } else {
            self.binds_vertex_buffers
        }
    }

    /// Whether flat 2D fill and line layers clip disjoint tiles in their
    /// fragment shader rather than against per-tile stencil masks.
    #[inline]
    #[must_use]
    pub const fn shader_tile_clip(&self) -> bool {
        if Self::WEB_WEBGPU_ONLY || Self::WEB_WEBGL2_ONLY { true } else { self.shader_tile_clip }
    }

    /// MSAA sample counts supported for color and depth-stencil render targets.
    #[inline]
    #[must_use]
    pub const fn sample_counts(&self) -> SampleCounts {
        if Self::WEB_WEBGPU_ONLY { SampleCounts::ONE.with(4) } else { self.sample_counts }
    }
}

/// How the renderer clears the stencil of an open pass's depth attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StencilClearMethod {
    /// By drawing zero over every mask it drew.
    Draw,
    /// With [`Gpu::clear_stencil`], which keeps the pass open.
    Command,
    /// By ending the pass and beginning one that loads its depth and clears
    /// its stencil.
    NewPass,
}

/// How a graphics API's clip space holds depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClipDepthRange {
    /// Clip z from 0 to w: Metal, Vulkan, D3D12 and WebGPU.
    ZeroToOne,
    /// Clip z from -w to w: OpenGL.
    NegativeOneToOne,
}

/// Where texel `(0, 0)` of a rendered texture lies when sampled back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FramebufferOrigin {
    /// Top-left (NDC y = +1 maps to v = 0): Metal, Vulkan, D3D12 and WebGPU.
    TopLeft,
    /// Bottom-left (NDC y = -1 maps to v = 0): OpenGL and WebGL.
    BottomLeft,
}

/// How a buffer is bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferUsage {
    Vertex,
    /// 16-bit indices.
    Index,
    Uniform,
    Storage,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferDesc<'a> {
    pub label: &'a str,
    pub usage: BufferUsage,
    /// The size in bytes, which the backend may round up.
    pub size: u64,
}

/// The texel formats of textures and render targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    R8Unorm,
    /// Two 8-bit channels, red and green: the interleaved chroma of an NV12
    /// video frame.
    Rg8Unorm,
    R16Float,
    R32Float,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Bgra8Unorm,
    Bgra8UnormSrgb,
    Rgb10a2Unorm,
    Rgba16Float,
    Rgba32Float,
    Depth16Unorm,
    Depth32Float,
    Depth24PlusStencil8,
    Depth32FloatStencil8,
}

impl TextureFormat {
    /// Every format.
    pub const ALL: [TextureFormat; 15] = [
        TextureFormat::R8Unorm,
        TextureFormat::Rg8Unorm,
        TextureFormat::R16Float,
        TextureFormat::R32Float,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Bgra8Unorm,
        TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Rgb10a2Unorm,
        TextureFormat::Rgba16Float,
        TextureFormat::Rgba32Float,
        TextureFormat::Depth16Unorm,
        TextureFormat::Depth32Float,
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32FloatStencil8,
    ];

    /// The bytes a texel of a color format takes in
    /// [`write_texture`](Gpu::write_texture)'s data; `None` for a depth
    /// format.
    #[must_use]
    pub const fn bytes_per_texel(self) -> Option<u32> {
        match self {
            TextureFormat::R8Unorm => Some(1),
            TextureFormat::R16Float | TextureFormat::Rg8Unorm => Some(2),
            TextureFormat::R32Float
            | TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Bgra8Unorm
            | TextureFormat::Bgra8UnormSrgb
            | TextureFormat::Rgb10a2Unorm => Some(4),
            TextureFormat::Rgba16Float => Some(8),
            TextureFormat::Rgba32Float => Some(16),
            TextureFormat::Depth16Unorm
            | TextureFormat::Depth32Float
            | TextureFormat::Depth24PlusStencil8
            | TextureFormat::Depth32FloatStencil8 => None,
        }
    }

    #[must_use]
    pub const fn is_depth(self) -> bool {
        matches!(
            self,
            TextureFormat::Depth16Unorm
                | TextureFormat::Depth32Float
                | TextureFormat::Depth24PlusStencil8
                | TextureFormat::Depth32FloatStencil8
        )
    }

    #[must_use]
    pub const fn has_stencil(self) -> bool {
        matches!(self, TextureFormat::Depth24PlusStencil8 | TextureFormat::Depth32FloatStencil8)
    }

    /// Whether a texture of the format can be
    /// [`mipmapped`](TextureDesc::mipmapped): a color format that every
    /// backend filters and draws into, as making its mips takes. (A backend
    /// may still lack a format, as GL lacks the BGRA ones.)
    #[must_use]
    pub const fn mipmappable(self) -> bool {
        !self.is_depth() && !matches!(self, TextureFormat::R32Float | TextureFormat::Rgba32Float)
    }
}

/// What a texture is used for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureUsage {
    /// Shaders sample it, and [`write_texture`](Gpu::write_texture) fills
    /// it.
    pub sampled: bool,
    /// Passes draw into it.
    pub render_target: bool,
    /// Its texels are copied out after a pass, for a readback.
    pub copy_src: bool,
    /// Contents live only within a single render pass: every pass over the
    /// texture must clear on load and discard on store (after any resolve).
    /// Backends may back it with on-chip tile memory instead of RAM.
    pub transient: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct TextureDesc<'a> {
    pub label: &'a str,
    pub size: Size,
    pub format: TextureFormat,
    pub usage: TextureUsage,
    /// Whether the texture has a full chain of mip levels, each half the
    /// size of the one before, rounded down, to 1×1, which
    /// [`generate_mipmaps`](Gpu::generate_mipmaps) fills from level 0.
    /// Passes, writes and readbacks reach level 0 only.
    /// [`validation::check_mips`] says what such a texture is.
    pub mipmapped: bool,
    /// Samples per pixel: `1` for a regular texture, or a power-of-two sample
    /// count in [`Caps::sample_counts`] for a multisampled render-target-only
    /// attachment (`render_target && !sampled && !copy_src && !mipmapped`).
    pub sample_count: u8,
}

impl TextureDesc<'_> {
    /// The number of mip levels of the texture: 1 without mips.
    #[must_use]
    pub fn mip_level_count(&self) -> u32 {
        if self.mipmapped { self.size.width.max(self.size.height).max(1).bit_width() } else { 1 }
    }
}

/// Backend-native GPU texture accepted by [`Gpu::write_texture_from_gpu`],
/// implemented by each backend's image type (`MetalImage`, `VulkanImage`,
/// `D3d12Image`, `GlImage`, `WebGpuImage`).
pub trait GpuImageSource: Any + Send + Sync {}

/// A shared, immutable handle to a backend-native GPU texture.
///
/// Cloning is cheap (reference-counted) so multiple style images can reference
/// regions of one texture and release it (along with any attached ownership
/// guard) together once no consumer holds it or has an in-flight GPU copy.
#[derive(Clone)]
pub struct GpuImage(Arc<GpuImageInner>);

struct GpuImageInner {
    source: Arc<dyn Any + Send + Sync>,
    /// Owners attached via [`GpuImage::with_owner`], kept in place so weak
    /// references stay attached and declared after `source` so `source` drops first.
    owners: parking_lot::Mutex<Vec<Arc<dyn Any + Send + Sync>>>,
}

impl GpuImage {
    /// Wraps a backend-native image so it can be shared across frames.
    #[must_use]
    pub fn new<T: GpuImageSource>(source: T) -> Self {
        Self(Arc::new(GpuImageInner { source: Arc::new(source), owners: parking_lot::Mutex::new(Vec::new()) }))
    }

    /// Keeps `owner` alive until the last reference to this image (including
    /// any in-flight GPU copy submission) drops. Calling this multiple times
    /// retains every owner and drops them after the source without dissociating
    /// existing [`WeakGpuImage`] handles.
    #[must_use]
    pub fn with_owner(self, owner: Arc<dyn Any + Send + Sync>) -> Self {
        self.0.owners.lock().push(owner);
        self
    }

    /// Borrows the underlying backend image when it has type `T`.
    #[must_use]
    pub fn downcast_ref<T: GpuImageSource>(&self) -> Option<&T> {
        self.0.source.downcast_ref::<T>()
    }

    /// Whether two handles refer to the exact same underlying image allocation.
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Creates a weak handle so a producer can tell when its texture is free
    /// for reuse.
    #[must_use]
    pub fn downgrade(&self) -> WeakGpuImage {
        WeakGpuImage(Arc::downgrade(&self.0))
    }
}

impl<T: GpuImageSource> From<T> for GpuImage {
    fn from(source: T) -> Self {
        Self::new(source)
    }
}

impl fmt::Debug for GpuImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuImage").finish_non_exhaustive()
    }
}

/// Non-owning reference to a [`GpuImage`], for producer texture pools.
#[derive(Clone)]
pub struct WeakGpuImage(Weak<GpuImageInner>);

/// An Android `AHardwareBuffer*` imported as a cross-API dynamic GPU image,
/// consumable by both Vulkan and OpenGL ES backends without CPU readback.
#[cfg(target_os = "android")]
pub struct AndroidHardwareBufferImage {
    buffer: usize,
    size: Size,
    sync_fd: Option<std::os::fd::OwnedFd>,
}

#[cfg(target_os = "android")]
impl GpuImageSource for AndroidHardwareBufferImage {}

#[cfg(target_os = "android")]
impl AndroidHardwareBufferImage {
    /// Wraps a retained `AHardwareBuffer*` address (`buffer`) of `size`
    /// (`AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM`, top row first).
    ///
    /// # Safety
    /// `buffer` must be a valid non-null `AHardwareBuffer*` whose format is
    /// RGBA8888, whose dimensions match `size`, and whose reference count is
    /// kept alive (for example via [`GpuImage::with_owner`]) until this image
    /// drops.
    #[expect(unsafe_code, reason = "constructor wraps a caller-owned raw AHardwareBuffer pointer")]
    #[must_use]
    pub unsafe fn new(buffer: usize, size: Size) -> Self {
        Self { buffer, size, sync_fd: None }
    }

    /// Supplies a producer-ready Android sync fence fd to wait on before
    /// copying from this buffer.
    #[must_use]
    pub fn with_sync_fd(mut self, fd: std::os::fd::OwnedFd) -> Self {
        self.sync_fd = Some(fd);
        self
    }

    /// The underlying `AHardwareBuffer*` address.
    #[must_use]
    pub fn buffer(&self) -> usize {
        self.buffer
    }

    /// Dimensions in pixels.
    #[must_use]
    pub fn size(&self) -> Size {
        self.size
    }

    /// Duplicates the producer-ready sync fence fd so a backend copy can
    /// import it without consuming the stored fd (allowing retries or copies
    /// to multiple atlas pages).
    pub fn dup_sync_fd(&self) -> std::io::Result<Option<std::os::fd::OwnedFd>> {
        self.sync_fd.as_ref().map(std::os::fd::OwnedFd::try_clone).transpose()
    }
}

impl Default for WeakGpuImage {
    fn default() -> Self {
        Self(Weak::new())
    }
}

impl WeakGpuImage {
    /// Upgrades to a strong [`GpuImage`] if any consumer still holds it.
    #[must_use]
    pub fn upgrade(&self) -> Option<GpuImage> {
        self.0.upgrade().map(GpuImage)
    }

    /// Whether any consumer or in-flight GPU copy still holds the image.
    #[must_use]
    pub fn is_live(&self) -> bool {
        self.0.strong_count() > 0
    }
}

impl fmt::Debug for WeakGpuImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeakGpuImage").field("live", &self.is_live()).finish()
    }
}

/// A renderer-owned texture or a native allocation with its producer's synchronization.
#[derive(Clone, Copy)]
pub enum CopySource<'a> {
    /// Render targets are read top-first into texture row zero.
    Texture(TextureId),
    External(&'a GpuImage),
}

/// One unscaled level-zero copy between textures.
#[derive(Clone, Copy, Debug)]
pub struct TextureCopy {
    pub source: TextureRegion,
    pub x: u32,
    pub y: u32,
}

impl TextureCopy {
    /// Checks both rectangles before encoding a copy of an RGBA8 image.
    pub fn validate(&self, source: Size, destination: Size) -> Result<(), GpuError> {
        if self.source.size.is_empty() {
            return Err(GpuError::invalid("empty image region"));
        }
        self.source.bytes_per_row(source, TextureFormat::Rgba8Unorm)?;
        TextureRegion { x: self.x, y: self.y, size: self.source.size }
            .bytes_per_row(destination, TextureFormat::Rgba8Unorm)?;
        Ok(())
    }
}

/// The texels at `x`, `y` of `size` that a write replaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureRegion {
    pub x: u32,
    pub y: u32,
    pub size: Size,
}

impl TextureRegion {
    /// The whole of a texture of `size`.
    #[must_use]
    pub fn whole(size: Size) -> TextureRegion {
        TextureRegion { x: 0, y: 0, size }
    }

    /// The bytes in each row of this region of a texture of `size` and
    /// `format`, as [`write_texture`](Gpu::write_texture) takes them and
    /// [`take_readback`](Gpu::take_readback) returns them. Fails for a depth
    /// format, or a region past the texture's edges.
    pub fn bytes_per_row(&self, size: Size, format: TextureFormat) -> Result<usize, GpuError> {
        let bytes_per_texel = format
            .bytes_per_texel()
            .ok_or_else(|| GpuError::invalid(format!("{format:?} textures have no texels to copy")))?;
        let past = |start: u32, length: u32, limit: u32| u64::from(start) + u64::from(length) > u64::from(limit);
        if past(self.x, self.size.width, size.width) || past(self.y, self.size.height, size.height) {
            return Err(GpuError::invalid(format!("{self:?} of a texture of {size:?}")));
        }
        Ok(self.size.width as usize * bytes_per_texel as usize)
    }

    /// The bytes in each row of `data` that
    /// [`write_texture`](Gpu::write_texture) writes to this region of a
    /// texture of `size` and `format`. Fails as
    /// [`bytes_per_row`](Self::bytes_per_row) does, and for `data` of
    /// another length.
    pub fn write_bytes_per_row(&self, size: Size, format: TextureFormat, data: &[u8]) -> Result<usize, GpuError> {
        let bytes_per_row = self.bytes_per_row(size, format)?;
        let expected = bytes_per_row * self.size.height as usize;
        if data.len() != expected {
            return Err(GpuError::invalid(format!("a write of {} bytes to a region of {expected}", data.len())));
        }
        Ok(bytes_per_row)
    }
}

/// Whether a vertex buffer advances per vertex or per instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexStep {
    Vertex,
    Instance,
}

/// An attribute of a vertex buffer: the program's attribute at `location`
/// ([`Program::location`]) reads `format` from `offset` bytes into each
/// element. It is one of the program's per-vertex attributes in a
/// [`VertexStep::Vertex`] buffer, and of its per-instance ones in a
/// [`VertexStep::Instance`] buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttribute {
    pub location: u32,
    pub format: AttributeDataType,
    pub offset: u32,
}

/// The layout of the vertex buffer in one slot.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VertexBufferLayout {
    /// The bytes between elements.
    pub stride: u32,
    pub step: VertexStep,
    pub attributes: Vec<VertexAttribute>,
}

/// A variant of a program: what its shaders are compiled with, from the
/// source the backend has registered for the program. Two keys are equal
/// where they compile the same shaders.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShaderKey {
    program: &'static Program,
    projection: ProjectionVariant,
    uniforms: PropertySet,
    /// The program's [`defines`](Program::defines) it has, a bit by index.
    defines: u8,
    /// The defines given by name ([`with_named_define`](Self::with_named_define)),
    /// each once, in name order.
    named: Option<Arc<[NamedDefine]>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct NamedDefine {
    name: Box<str>,
    value: Box<str>,
}

/// Why [`ShaderKey::with_named_define`] refused a define.
#[derive(Debug, thiserror::Error)]
#[error("invalid define {name:?}: {reason}")]
pub struct InvalidDefine {
    name: String,
    reason: &'static str,
}

impl ShaderKey {
    /// The variant of `program` for Mercator that reads every property per
    /// vertex, with none of its defines.
    #[must_use]
    pub fn new(program: &'static Program) -> ShaderKey {
        ShaderKey {
            program,
            projection: ProjectionVariant::Mercator,
            uniforms: PropertySet::default(),
            defines: 0,
            named: None,
        }
    }

    /// The variant of `program` for `projection` that reads `uniforms` from
    /// their uniforms.
    #[must_use]
    pub fn variant(program: &'static Program, projection: ProjectionVariant, uniforms: PropertySet) -> ShaderKey {
        ShaderKey { projection, uniforms, ..ShaderKey::new(program) }
    }

    /// The variant that reads `uniforms` from their uniforms instead.
    #[must_use]
    pub fn with_uniforms(self, uniforms: PropertySet) -> ShaderKey {
        ShaderKey { uniforms, ..self }
    }

    /// The variant with `define` too, where the program declares it.
    #[must_use]
    pub fn with_define(mut self, define: Define) -> ShaderKey {
        self.set_define(define, true);
        self
    }

    /// Adds `define` if `enabled`, and removes it otherwise, where the
    /// program declares it. Whether the key changed.
    pub fn set_define(&mut self, define: Define, enabled: bool) -> bool {
        let Some(index) = self.program.define_index(define.name()) else {
            return false;
        };
        let defines = if enabled { self.defines | 1 << index } else { self.defines & !(1 << index) };
        let changed = defines != self.defines;
        self.defines = defines;
        changed
    }

    /// The variant with the define `name` of `value` (`""` for none) too:
    /// one the program declares, which has no value, or another that none
    /// of the engine's defines name, for a program made at run time.
    /// Giving the same name two different values is an error.
    pub fn with_named_define(mut self, name: &str, value: &str) -> Result<ShaderKey, InvalidDefine> {
        let invalid = |reason| InvalidDefine { name: name.to_owned(), reason };
        let identifier = name.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
            && name.bytes().next().is_some_and(|byte| !byte.is_ascii_digit());
        if !identifier {
            return Err(invalid("not an identifier"));
        }
        if ENGINE_DEFINES.contains(&name) || name.starts_with(UNIFORM_DEFINE_PREFIX) {
            return Err(invalid("the engine sets it"));
        }
        if value.contains(['\n', '\r']) {
            return Err(invalid("its value spans lines"));
        }
        if let Some(index) = self.program.define_index(name) {
            if !value.is_empty() {
                return Err(invalid("the program declares it without a value"));
            }
            self.defines |= 1 << index;
            return Ok(self);
        }
        let mut named = self.named.as_deref().unwrap_or_default().to_vec();
        match named.binary_search_by(|other| other.name.as_ref().cmp(name)) {
            Ok(at) if named[at].value.as_ref() != value => return Err(invalid("already has a different value")),
            Ok(_) => return Ok(self),
            Err(at) => named.insert(at, NamedDefine { name: name.into(), value: value.into() }),
        }
        self.named = Some(named.into());
        Ok(self)
    }

    #[must_use]
    pub fn program(&self) -> &'static Program {
        self.program
    }

    #[must_use]
    pub fn projection(&self) -> ProjectionVariant {
        self.projection
    }

    /// The properties read from uniforms, one bit per property in declaration order.
    #[must_use]
    pub fn uniform_mask(&self) -> u32 {
        u32::from(self.uniforms.bits())
    }

    /// Each define it compiles with, by name with its value (`""` for none),
    /// in the order of their `NAME` or `NAME=value` text.
    #[must_use]
    pub fn define_values(&self) -> Vec<(Cow<'_, str>, Cow<'_, str>)> {
        let bare = |name: &'static str| (Cow::Borrowed(name), Cow::Borrowed(""));
        let program = self.program;
        let mut defines = Vec::new();
        if program.clip_layer_depth {
            defines.push(bare(CLIP_LAYER_DEPTH_DEFINE));
        }
        for (index, property) in program.properties.iter().enumerate() {
            if self.uniforms.contains(index) {
                defines.push((Cow::Owned(format!("{UNIFORM_DEFINE_PREFIX}{}", property.name)), Cow::Borrowed("")));
            }
        }
        if self.projection.is_globe() {
            defines.push(bare(GLOBE_DEFINE));
        }
        if self.projection.stands() {
            defines.push(bare(TERRAIN_DEFINE));
        }
        for (index, &name) in program.defines.iter().enumerate().take(Define::CAPACITY) {
            if self.defines & 1 << index != 0 {
                defines.push(bare(name));
            }
        }
        for define in self.named.iter().flat_map(|named| named.iter()) {
            defines.push((Cow::Borrowed(&*define.name), Cow::Borrowed(&*define.value)));
        }
        defines.sort_by(|(a, a_value), (b, b_value)| define_text(a, a_value).cmp(define_text(b, b_value)));
        defines.dedup();
        defines
    }

    /// Whether the variant reads the program's property `name` from its
    /// uniform.
    fn reads_uniform(&self, name: &str) -> bool {
        self.program.property_index(name).is_some_and(|index| self.uniforms.contains(index))
    }

    /// Whether the variant is one of `variants`.
    #[must_use]
    pub fn includes(&self, variants: Variants) -> bool {
        match variants {
            Variants::All => true,
            Variants::Standing => self.projection.stands(),
            Variants::PerVertex => {
                let properties = self.program.properties.len();
                properties == 0 || (0..properties).any(|index| !self.uniforms.contains(index))
            }
            Variants::Defined(name) => self.defines_name(name),
        }
    }

    /// Whether the variant compiles with a define of `name`
    /// ([`define_values`](Self::define_values)).
    fn defines_name(&self, name: &str) -> bool {
        let engine = match name {
            GLOBE_DEFINE => self.projection.is_globe(),
            TERRAIN_DEFINE => self.projection.stands(),
            CLIP_LAYER_DEPTH_DEFINE => self.program.clip_layer_depth,
            _ => name.strip_prefix(UNIFORM_DEFINE_PREFIX).is_some_and(|property| self.reads_uniform(property)),
        };
        engine
            || self.program.define_index(name).is_some_and(|index| self.defines & 1 << index != 0)
            || self.named.iter().flat_map(|named| named.iter()).any(|define| &*define.name == name)
    }

    /// The buffers declared by this variant, including engine blocks.
    pub fn buffers(&self) -> impl Iterator<Item = ProgramBuffer> {
        self.program.all_buffers().filter(|buffer| self.includes(buffer.variants))
    }

    /// The textures declared by this variant, at their original slots.
    pub fn textures(&self) -> impl Iterator<Item = (TextureSlot, &'static ProgramTexture)> {
        TextureSlot::all()
            .zip(self.program.textures)
            .filter(|(_, texture)| !texture.is_unused() && self.includes(texture.variants))
    }

    /// Whether the variant's shaders declare the program's `attribute`: not
    /// where it reads the property of the attribute's name from its uniform,
    /// nor outside the attribute's variants.
    #[must_use]
    pub fn reads(&self, attribute: &Attribute) -> bool {
        self.includes(attribute.variants) && !self.reads_uniform(attribute.name)
    }
}

/// The text of the define `name` of `value`: `NAME`, or `NAME=value`.
fn define_text<'a>(name: &'a str, value: &'a str) -> impl Iterator<Item = u8> + 'a {
    let equals = if value.is_empty() { "" } else { "=" };
    name.bytes().chain(equals.bytes()).chain(value.bytes())
}

/// The depth test and write of a pipeline. Its depth range is each draw's
/// ([`DynamicState::depth_range`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthState {
    pub compare: CompareFunction,
    pub write: bool,
}

impl From<&DepthMode> for DepthState {
    fn from(mode: &DepthMode) -> DepthState {
        DepthState { compare: mode.func, write: mode.mask == DepthMaskType::ReadWrite }
    }
}

/// The stencil test and operations of a pipeline, on both faces. The
/// reference value is each draw's ([`DynamicState::stencil_reference`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilState {
    /// The comparison, and the mask it reads through.
    pub test: Test,
    pub write_mask: u32,
    pub fail: StencilOpType,
    pub depth_fail: StencilOpType,
    pub pass: StencilOpType,
}

impl StencilState {
    /// Whether the state leaves the stencil buffer alone: it always passes
    /// and writes nothing.
    #[must_use]
    pub fn is_disabled(&self) -> bool {
        self.test == Test::Always
            && self.write_mask == 0
            && self.fail == StencilOpType::Keep
            && self.depth_fail == StencilOpType::Keep
            && self.pass == StencilOpType::Keep
    }
}

impl From<&StencilMode> for StencilState {
    fn from(mode: &StencilMode) -> StencilState {
        StencilState {
            test: mode.test,
            write_mask: mode.mask,
            fail: mode.fail,
            depth_fail: mode.depth_fail,
            pass: mode.pass,
        }
    }
}

/// The fixed-function state of a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FixedState {
    pub primitive: DrawModeType,
    pub cull: CullFaceMode,
    /// The blend of both color and alpha. Its constant is each draw's
    /// ([`DynamicState::blend_constant`]).
    pub blend: BlendFunction,
    pub color_mask: Mask,
    pub depth: DepthState,
    pub stencil: StencilState,
}

/// The formats and sample count of the attachments a pipeline draws into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TargetFormats {
    /// `None` for a pass without a color attachment, which only tests and
    /// writes depth and stencil.
    pub color: Option<TextureFormat>,
    pub depth_stencil: Option<TextureFormat>,
    /// Samples per pixel of the pass's attachments (`1` when not multisampled).
    pub sample_count: u8,
}

impl TargetFormats {
    /// Single-sampled attachment formats (`sample_count: 1`).
    #[must_use]
    pub const fn single(color: Option<TextureFormat>, depth_stencil: Option<TextureFormat>) -> Self {
        Self { color, depth_stencil, sample_count: 1 }
    }
}

/// The work of a compile that a backend hands its caller to run on another
/// thread ([`Gpu::prepare_shader`], [`Gpu::prepare_pipeline`]).
pub type CompileJob = Box<dyn FnOnce() + Send>;

/// What [`Gpu::create_pipeline`] makes a pipeline of.
#[derive(Clone, Copy, Debug)]
pub struct PipelineDesc<'a> {
    pub shader: ShaderId,
    /// The layout of each vertex buffer slot, from slot 0.
    pub vertex_buffers: &'a [VertexBufferLayout],
    pub state: FixedState,
    pub targets: TargetFormats,
}

impl PipelineDesc<'_> {
    /// An owned [`PipelineKey`] equal to this descriptor.
    #[must_use]
    pub fn to_key(self) -> PipelineKey {
        PipelineKey {
            shader: self.shader,
            vertex_buffers: self.vertex_buffers.to_vec(),
            state: self.state,
            targets: self.targets,
        }
    }
}

/// A [`PipelineDesc`] that owns its layouts. Equal keys make
/// interchangeable pipelines, so a caller keeps one pipeline per key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub shader: ShaderId,
    pub vertex_buffers: Vec<VertexBufferLayout>,
    pub state: FixedState,
    pub targets: TargetFormats,
}

impl PipelineKey {
    #[must_use]
    pub fn desc(&self) -> PipelineDesc<'_> {
        PipelineDesc {
            shader: self.shader,
            vertex_buffers: &self.vertex_buffers,
            state: self.state,
            targets: self.targets,
        }
    }
}

/// What bindings bind at one of the shaders' ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindGroupEntry {
    /// `size` bytes of `buffer` from `offset`, at uniform or storage buffer
    /// id `id`. A shader reads a [`Vertex`](BufferUsage::Vertex) buffer as
    /// a storage buffer ([`Caps::binds_vertex_buffers`]).
    Buffer { id: BufferBinding, buffer: BufferId, offset: u64, size: u64 },
    /// `texture`, sampled with `sampler`, at the program's texture slot
    /// `slot` ([`Program::texture_slot`]).
    Texture { slot: TextureSlot, texture: TextureId, sampler: SamplerId },
}

/// What [`Gpu::create_bindings`] makes bindings of.
#[derive(Clone, Copy, Debug)]
pub struct BindingsDesc<'a> {
    pub label: &'a str,
    /// The shader whose draws bind them.
    pub shader: ShaderId,
    /// Everything the shader reads, each id once, and possibly more, which
    /// the bindings leave out: the frame's, the layer's and the draw's
    /// buffers and textures together.
    pub entries: &'a [BindGroupEntry],
}

/// `size` bytes of `buffer` from `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferRange {
    pub buffer: BufferId,
    pub offset: u64,
    pub size: u64,
}

/// `buffer` from `offset` to its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferSlice {
    pub buffer: BufferId,
    pub offset: u64,
}

impl BindingsDesc<'_> {
    /// The range of the buffer bound at `id`.
    #[must_use]
    pub fn buffer(&self, id: BufferBinding) -> Option<BufferRange> {
        self.entries.iter().find_map(|entry| match *entry {
            BindGroupEntry::Buffer { id: entry_id, buffer, offset, size } if entry_id == id => {
                Some(BufferRange { buffer, offset, size })
            }
            _ => None,
        })
    }

    /// The texture and sampler bound at `slot`.
    #[must_use]
    pub fn texture(&self, slot: TextureSlot) -> Option<(TextureId, SamplerId)> {
        self.entries.iter().find_map(|entry| match *entry {
            BindGroupEntry::Texture { slot: entry_slot, texture, sampler } if entry_slot == slot => {
                Some((texture, sampler))
            }
            _ => None,
        })
    }
}

/// A vertex buffer slot of geometry: the slice its elements start at, and
/// their layout, as the pipelines that draw the geometry have it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexBufferBinding<'a> {
    pub layout: &'a VertexBufferLayout,
    pub slice: BufferSlice,
}

/// What [`Gpu::create_geometry`] makes geometry of.
#[derive(Clone, Copy, Debug)]
pub struct GeometryDesc<'a> {
    /// The shader whose draws read it.
    pub shader: ShaderId,
    /// Each vertex buffer slot, from slot 0.
    pub vertex_buffers: &'a [VertexBufferBinding<'a>],
    /// The 16-bit indices, from the buffer's start.
    pub index_buffer: BufferId,
}

/// What a pass does with an attachment's contents before it draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoadOp<T> {
    /// Keeps them.
    Load,
    /// Clears them to the value.
    Clear(T),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorAttachment {
    pub texture: TextureId,
    pub load: LoadOp<Rgba>,
    /// What the pass does with `texture`'s contents when it ends.
    pub store: StoreOp,
    /// Single-sampled color render target that `texture` resolves into when
    /// the pass ends (`Some` only when `texture` is multisampled).
    pub resolve_target: Option<TextureId>,
}

impl ColorAttachment {
    /// A color attachment stored when the pass ends, with no MSAA resolve.
    #[must_use]
    pub const fn stored(texture: TextureId, load: LoadOp<Rgba>) -> Self {
        Self { texture, load, store: StoreOp::Store, resolve_target: None }
    }

    /// A multisampled color attachment resolved into `resolve_target` and
    /// discarded when the pass ends.
    #[must_use]
    pub const fn resolved(texture: TextureId, load: LoadOp<Rgba>, resolve_target: TextureId) -> Self {
        Self { texture, load, store: StoreOp::Discard, resolve_target: Some(resolve_target) }
    }
}

/// What a pass does with an attachment's contents when it ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StoreOp {
    /// Keeps them, for what reads the attachment or loads it next.
    Store,
    /// Leaves them undefined, which spares a tiled GPU writing them out to
    /// memory. A pass that loads the attachment next reads undefined
    /// contents.
    Discard,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthStencilAttachment {
    pub texture: TextureId,
    pub depth: LoadOp<f32>,
    /// Ignored for a format without stencil.
    pub stencil: LoadOp<u32>,
    pub depth_store: StoreOp,
    /// Ignored for a format without stencil.
    pub stencil_store: StoreOp,
}

impl DepthStencilAttachment {
    /// The attachment of `texture` that clears its depth to 1 and its
    /// stencil to 0, and does with both as `store` says when the pass ends.
    #[must_use]
    pub fn cleared(texture: TextureId, store: StoreOp) -> Self {
        Self { texture, depth: LoadOp::Clear(1.0), stencil: LoadOp::Clear(0), depth_store: store, stencil_store: store }
    }

    /// The attachment of `texture` that loads its depth and stencil as they
    /// are, and stores them when the pass ends.
    #[must_use]
    pub fn loaded(texture: TextureId) -> Self {
        Self {
            texture,
            depth: LoadOp::Load,
            stencil: LoadOp::Load,
            depth_store: StoreOp::Store,
            stencil_store: StoreOp::Store,
        }
    }
}

/// A render pass: the attachments its draws draw into, of one size and
/// sample count. Color, depth and stencil are stored or discarded as their
/// [`StoreOp`]s say, and a multisampled color attachment resolves into its
/// `resolve_target` when one is given.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassDesc<'a> {
    pub label: &'a str,
    pub color: Option<ColorAttachment>,
    pub depth_stencil: Option<DepthStencilAttachment>,
}

/// The area of the attachments that draws may write to, in pixels from the
/// top left.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scissor {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Scissor {
    /// The whole of an attachment of `size`.
    #[must_use]
    pub fn whole(size: Size) -> Self {
        Self { x: 0, y: 0, width: size.width, height: size.height }
    }

    /// Whether the area covers no pixels.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// This area clipped to an attachment of `size`.
    #[must_use]
    pub fn clamp(self, size: Size) -> Self {
        let x = self.x.min(size.width);
        let y = self.y.min(size.height);
        Self { x, y, width: self.width.min(size.width - x), height: self.height.min(size.height - y) }
    }
}

/// The state of a draw that its pipeline leaves to it. Draws map clip space
/// to the pass's whole attachments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicState {
    /// The depths that clip z maps to, from near to far.
    pub depth_range: (f32, f32),
    pub scissor: Scissor,
    pub stencil_reference: u8,
    /// The constant the pipeline's `Constant*` blend factors read.
    pub blend_constant: Rgba,
    /// The width in pixels of the lines that a pipeline of line primitives
    /// draws, up to [`Caps::max_line_width`].
    pub line_width: f32,
}

/// A draw of `index_count` of the geometry's indices from `first_index`,
/// offset by `base_vertex`, for each of `instance_count` instances from
/// `first_instance`. A vertex's index, as a shader reads it, includes
/// `base_vertex`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    pub pipeline: PipelineId,
    pub bindings: BindingsId,
    pub geometry: GeometryId,
    pub first_index: u32,
    pub index_count: u32,
    /// Apple's paravirtual GPU, that of macOS virtual machines, draws nothing
    /// at a base vertex past `u16::MAX`.
    pub base_vertex: u16,
    pub first_instance: u32,
    pub instance_count: u32,
    /// The value shaders read as `globalIndex`: the index of the draw's
    /// elements in the storage buffers its bindings bind.
    pub global_index: u32,
    pub dynamic: DynamicState,
}

impl Draw {
    /// Its base vertex and first instance.
    #[must_use]
    pub fn offsets(&self) -> DrawOffsets {
        DrawOffsets { base_vertex: self.base_vertex, first_instance: self.first_instance }
    }
}

/// The vertex and the instance that a [`Draw`] reads its per-vertex and
/// per-instance buffers from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DrawOffsets {
    pub base_vertex: u16,
    pub first_instance: u32,
}

/// Whether a GPU submission or readback blocks the calling thread until the
/// GPU has finished the work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wait {
    /// Submit or poll without blocking.
    No,
    /// Block until the GPU has finished, on a backend that can block.
    UntilDone,
}

/// A GPU backend. It owns what its `create_*` calls make, until
/// [`destroy`](Gpu::destroy).
///
/// An id names a resource of the backend that made it, which keeps it in a
/// [`SlotMap`]. Another backend's id names nothing there: a call that names
/// one fails with [`GpuError::unknown_id`], and destroying it does nothing.
///
/// The caller destroys what was made of a resource before the resource:
/// pipelines before their shader, and bindings and geometry before the
/// buffers, textures, samplers and shader they were made of. In debug
/// builds, destroying a resource that live pipelines, bindings or geometry
/// were made of fails with [`GpuError::in_use`] and keeps it, as every
/// backend checks with [`validation::Dependents`]; release builds don't
/// check, and a draw with what was made of a destroyed resource is then
/// the caller's error.
///
/// A destroyed resource's id is invalid from the call on: a later call that
/// names it fails with [`GpuError::unknown_id`], and destroying it again
/// does nothing. The backend keeps the native object alive while the work
/// recorded before the call, flushed or not, still reads it.
///
/// A draw reads what the buffers and textures it binds hold when the work
/// is flushed, or what they held when it was recorded, for each write since
/// it was recorded; work flushed later reads what the writes wrote. A write
/// made while a pass is open, to a texture or to a buffer that isn't
/// [`Uniform`](BufferUsage::Uniform) or [`Storage`](BufferUsage::Storage),
/// reaches the work after the pass, but the pass's later draws may read
/// what it held before.
pub trait Gpu {
    fn caps(&self) -> &Caps;

    /// Whether a draw can read the destination alpha written by earlier
    /// draws to this color attachment, including through fixed-function blending.
    fn preserves_alpha(&self, _color: TextureId) -> bool {
        true
    }

    /// Makes a buffer of `desc`, whose contents are undefined until written.
    fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<BufferId, GpuError>;
    /// Writes `data` at `offset` bytes into `buffer`. `offset` and the
    /// length of `data` are multiples of 4.
    fn write_buffer(&mut self, buffer: BufferId, offset: u64, data: &[u8]) -> Result<(), GpuError>;
    /// Writes the bytes of `data`, which are in a JS array, at `offset`
    /// bytes into `buffer`. `offset` is a multiple of 4. A length that isn't
    /// writes zeros to the rest of the last word. A backend that can write
    /// from the array overrides this, which copies the bytes into wasm
    /// memory first.
    #[cfg(target_family = "wasm")]
    fn write_buffer_from_host(
        &mut self,
        buffer: BufferId,
        offset: u64,
        data: &js_sys::Uint8Array,
    ) -> Result<(), GpuError> {
        let mut bytes = data.to_vec();
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        self.write_buffer(buffer, offset, &bytes)
    }

    /// Makes a texture of `desc`. Fails as [`validation::check_mips`] does,
    /// and for a size or format the backend doesn't make.
    fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<TextureId, GpuError>;
    /// Writes `data`, the region's texels in rows from the top with no
    /// padding, to `region` of `texture`, which is
    /// [`sampled`](TextureUsage::sampled).
    fn write_texture(&mut self, texture: TextureId, region: TextureRegion, data: &[u8]) -> Result<(), GpuError>;
    /// Copies premultiplied RGBA8 texels from a backend-native image into
    /// a sampled RGBA8 texture, outside a pass. Coordinates use the same
    /// row order as `write_texture`. Keep the source alive until completion.
    fn write_texture_from_gpu(
        &mut self,
        texture: TextureId,
        source: &GpuImage,
        regions: &[TextureCopy],
    ) -> Result<(), GpuError> {
        self.copy_texture(texture, CopySource::External(source), regions)
    }

    /// Copies level-zero RGBA8 regions outside a pass. Copies from a local
    /// texture execute after preceding passes and before subsequent draws.
    fn copy_texture(
        &mut self,
        _texture: TextureId,
        _source: CopySource<'_>,
        _regions: &[TextureCopy],
    ) -> Result<(), GpuError> {
        Err(GpuError::unsupported("GPU image import"))
    }

    /// Writes the texels of `bitmap`, premultiplied RGBA8 as the browser
    /// decoded them, rows from the top and without a colour conversion, to
    /// the region of its size at `x`, `y` of `texture`, which is
    /// [`sampled`](TextureUsage::sampled) and
    /// [`Rgba8Unorm`](TextureFormat::Rgba8Unorm). The texels go from the
    /// bitmap to the GPU without entering wasm memory. A backend that can
    /// upload a bitmap overrides this, which fails with
    /// [`GpuError::unsupported`].
    #[cfg(target_family = "wasm")]
    fn write_texture_from_bitmap(
        &mut self,
        _texture: TextureId,
        _x: u32,
        _y: u32,
        _bitmap: &web_sys::ImageBitmap,
    ) -> Result<(), GpuError> {
        Err(GpuError::unsupported("image bitmap uploads"))
    }

    /// Fills mip levels 1 and on of `texture`, which is
    /// [`mipmapped`](TextureDesc::mipmapped), each with the average of the
    /// texels of the level before, from what level 0 holds once the work
    /// recorded so far is done. Fails while a pass is open, and for a
    /// texture without mips.
    fn generate_mipmaps(&mut self, texture: TextureId) -> Result<(), GpuError>;

    fn create_sampler(&mut self, state: SamplerState) -> Result<SamplerId, GpuError>;

    /// Compiles the program of `key`. Fails with [`GpuError::unsupported`]
    /// for a program the backend has no source for.
    fn create_shader(&mut self, key: &ShaderKey) -> Result<ShaderId, GpuError>;
    /// Starts compiling the program of `key` ahead of a
    /// [`create_shader`](Self::create_shader) of it, for a caller that
    /// expects to draw with it: returns the part of the compile the backend
    /// does off the calling thread, as a job for the caller to run on
    /// another thread, or `None` where it has none, as by default, or where
    /// its API compiles on threads of its own once the call returns. A
    /// later `create_shader` of `key` takes what the compile made, waiting
    /// for it only while it runs, and compiles as it would have without it
    /// where the job hasn't started or the caller dropped it. Either way it
    /// fails as it would have without the call.
    fn prepare_shader(&mut self, _key: &ShaderKey) -> Option<CompileJob> {
        None
    }
    /// Whether [`prepare_shader`](Self::prepare_shader) starts compiles,
    /// which a caller works out the keys of the shaders it expects to draw
    /// with for: not by default.
    fn prepares_shaders(&self) -> bool {
        false
    }
    /// Makes a pipeline of `desc`'s shader and state. Fails with
    /// [`GpuError::unsupported`] for a primitive the backend doesn't draw.
    fn create_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Result<PipelineId, GpuError>;
    /// Starts compiling the pipeline of `desc` ahead of a
    /// [`create_pipeline`](Self::create_pipeline) of an equal `desc`, as
    /// [`prepare_shader`](Self::prepare_shader) starts a shader's: returns
    /// the part of the compile the backend does off the calling thread, as a
    /// job for the caller to run on another thread, or `None` where it has
    /// none, as by default. The later `create_pipeline` takes what the job
    /// made, and fails as it would have without the job; one that comes
    /// while the job runs waits for it or compiles the pipeline itself, as
    /// the backend does. The job may read `desc.shader`'s objects: the
    /// caller runs or drops it before it destroys the shader.
    fn prepare_pipeline(&mut self, _desc: &PipelineDesc<'_>) -> Option<CompileJob> {
        None
    }
    /// Whether [`prepare_pipeline`](Self::prepare_pipeline) returns jobs,
    /// which a caller works out the keys of its pipelines for: not by
    /// default.
    fn prepares_pipelines(&self) -> bool {
        false
    }
    /// Makes the bindings of `desc`'s entries that its shader reads. Fails
    /// as [`validation::check_bindings`] does: for an entry of a buffer of
    /// another usage than [`Uniform`](BufferUsage::Uniform) or
    /// [`Storage`](BufferUsage::Storage), or
    /// [`Vertex`](BufferUsage::Vertex) where
    /// [`Caps::binds_vertex_buffers`] says, a range outside its buffer or at
    /// an offset the backend doesn't align, a texture that isn't
    /// [`sampled`](TextureUsage::sampled), two entries of one id, or a
    /// buffer or texture the shader reads and no entry binds.
    fn create_bindings(&mut self, desc: &BindingsDesc<'_>) -> Result<BindingsId, GpuError>;
    /// Makes geometry of `desc`'s buffers. Fails as
    /// [`validation::check_geometry`] does: for a buffer of another usage
    /// than [`Vertex`](BufferUsage::Vertex) or the index buffer's
    /// [`Index`](BufferUsage::Index), an offset past a buffer's end, or a
    /// buffer for each layout but not one.
    fn create_geometry(&mut self, desc: &GeometryDesc<'_>) -> Result<GeometryId, GpuError>;

    /// Imports an external image's plane(s) for sampling in a conversion pass
    /// (for multi-planar YUV or BGRA buffers that cannot use
    /// [`write_texture_from_gpu`](Self::write_texture_from_gpu)).
    /// The backend retains `source` (and any owners attached via
    /// [`GpuImage::with_owner`]) until all GPU reads finish. Unsupported
    /// formats fail with [`GpuError::unsupported`], letting a decoder switch
    /// to frames in memory.
    fn import_sampled_planes(&mut self, _source: &GpuImage) -> Result<ImportedPlanes, GpuError> {
        Err(GpuError::unsupported("importing external video planes"))
    }

    /// Destroys `resource`, or drops a readback without reading it. Fails,
    /// destroying nothing, as [`validation::Dependents::destroy`] does.
    fn destroy(&mut self, resource: ResourceId) -> Result<(), GpuError>;

    /// Begins a pass over `desc`'s attachments, which are render targets of
    /// one size, a color one and a depth one, at least one of them. Fails
    /// while a pass is open.
    fn begin_pass(&mut self, desc: &PassDesc<'_>) -> Result<(), GpuError>;
    /// Draws `draw` into the open pass. Fails, drawing nothing, outside a
    /// pass, for a pipeline of other target formats than the pass's
    /// attachments, for bindings or geometry made for another shader or
    /// vertex layouts than the pipeline's, for indices or instances past
    /// the geometry's buffers, and for a global index past the elements of
    /// the storage buffers the bindings bind. The contents of the indices
    /// are the caller's to keep inside the vertex buffers.
    fn draw(&mut self, draw: &Draw) -> Result<(), GpuError>;
    /// Sets the whole stencil of the open pass's depth attachment to
    /// `value`, keeping its depth and color, as the draws after it see it;
    /// nothing for a pass without a stencil. Fails outside a pass, and with
    /// [`GpuError::unsupported`] on a backend whose
    /// [`Caps::stencil_clear`] isn't [`StencilClearMethod::Command`].
    fn clear_stencil(&mut self, _value: u32) -> Result<(), GpuError> {
        Err(GpuError::unsupported("clearing the stencil inside a pass"))
    }
    /// Lends the backend's own commands to `f`: inside the open pass, its
    /// `CustomLayerPass`, which records into the pass after its draws so
    /// far; outside a pass, its `CustomLayerEncoder`, which records after
    /// the work so far. The docs of each say what `f` may record.
    fn lend(&mut self, f: &mut dyn FnMut(&mut dyn Any)) -> Result<(), GpuError>;
    /// Ends the open pass, storing its color attachment, and its depth and
    /// stencil as their [`StoreOp`]s say.
    fn end_pass(&mut self) -> Result<(), GpuError>;
    /// Sends the work recorded so far to the GPU; with [`Wait::UntilDone`],
    /// then blocks until the GPU has finished it, on a backend that can block.
    /// Fails while a pass is open.
    fn flush(&mut self, wait: Wait) -> Result<(), GpuError>;

    /// Starts copying `region` of `texture`, whose `y` counts rows from the
    /// top as passes do, out of the GPU, once the work recorded so far is
    /// done, which it flushes: later work and writes don't change what the
    /// copy holds. [`take_readback`](Self::take_readback) reads it. Fails
    /// while a pass is open, as [`validation::check_readback`] does, or
    /// with [`GpuError::unsupported`] for a format the backend reads no
    /// texels of.
    fn read_texture(&mut self, texture: TextureId, region: TextureRegion) -> Result<ReadbackId, GpuError>;
    /// The texels that `readback` copied, in the texture's format and with
    /// no padding, as [`write_texture`](Self::write_texture) takes them, in
    /// rows from the top as passes count them. (A backend that stores what
    /// passes draw bottom row first reads a written texture's rows back in
    /// the other order.) `None` while the GPU hasn't finished the copy;
    /// with [`Wait::UntilDone`], the call blocks until it has, except on a
    /// backend that can't block, which returns `None` as with [`Wait::No`].
    /// Once the call returns texels or fails, `readback` is gone.
    fn take_readback(&mut self, readback: ReadbackId, wait: Wait) -> Result<Option<Vec<u8>>, GpuError>;
}

/// The texels of `region` of `texture` once the work recorded so far is
/// done: [`read_texture`](Gpu::read_texture), then a
/// [`take_readback`](Gpu::take_readback) that waits. Fails with
/// [`GpuError::unsupported`] on a backend that can't block.
pub fn read_texels(
    gpu: &mut (impl Gpu + ?Sized),
    texture: TextureId,
    region: TextureRegion,
) -> Result<Vec<u8>, GpuError> {
    let readback = gpu.read_texture(texture, region)?;
    if let Some(texels) = gpu.take_readback(readback, Wait::UntilDone)? {
        return Ok(texels);
    }
    gpu.destroy(ResourceId::Readback(readback))?;
    Err(GpuError::unsupported("waiting for a readback"))
}

/// Destroys `resources`, of which no bindings or geometry were made, such as
/// a frame target's textures and readbacks. Logs a failure, which only a
/// caller that made bindings or geometry of one of them causes.
pub fn destroy_unused(gpu: &mut (impl Gpu + ?Sized), resources: impl IntoIterator<Item = ResourceId>) {
    for resource in resources {
        if let Err(_error) = gpu.destroy(resource) {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::program::{Projection, Property};
    use crate::shaders::source::Sources;

    const fn program(name: &'static str) -> Program {
        Program {
            name,
            buffers: &[],
            paint_params: None,
            projection: Projection::None,
            clip_layer_depth: false,
            attributes: &[],
            instance_attributes: &[],
            textures: &[],
            properties: &[],
            defines: &[],
            sources: Sources::NONE,
        }
    }

    fn defines(key: &ShaderKey) -> Vec<String> {
        let text = |(name, value): &(Cow<'_, str>, Cow<'_, str>)| {
            if value.is_empty() { name.to_string() } else { format!("{name}={value}") }
        };
        key.define_values().iter().map(text).collect()
    }

    #[test]
    fn a_define_has_one_value() {
        static P: Program = program("P");
        let key = ShaderKey::new(&P).with_named_define("A", "1").unwrap();
        assert!(key.with_named_define("A", "2").is_err());
    }

    #[test]
    fn named_defines_ignore_order_and_repeats() {
        static P: Program = program("P");
        let key = ShaderKey::new(&P).with_named_define("B", "").unwrap();
        let key = key.with_named_define("A", "").unwrap().with_named_define("B", "").unwrap();
        assert_eq!(key, ShaderKey::new(&P).with_named_define("A", "").unwrap().with_named_define("B", "").unwrap());
        assert_eq!(defines(&key), ["A", "B"]);
    }

    #[test]
    fn shader_keys_of_two_programs_differ() {
        static P: Program = program("P");
        static Q: Program = program("Q");
        assert_ne!(ShaderKey::new(&P), ShaderKey::new(&Q));
    }

    #[test]
    fn a_program_that_clips_to_its_layers_depth_always_defines_it() {
        static P: Program = program("P");
        static CLIPPED: Program = Program { clip_layer_depth: true, ..program("CLIPPED") };
        assert_eq!(defines(&ShaderKey::new(&P)), Vec::<String>::new());
        assert_eq!(defines(&ShaderKey::new(&CLIPPED)), ["CLIP_LAYER_DEPTH"]);
    }

    #[test]
    fn a_variant_defines_its_projection() {
        static P: Program = program("P");
        let variant = |projection| ShaderKey::variant(&P, projection, PropertySet::default());
        assert_eq!(defines(&variant(ProjectionVariant::Mercator)), Vec::<String>::new());
        assert_eq!(defines(&variant(ProjectionVariant::Globe)), ["PROJECTION_GLOBE"]);
        assert_eq!(defines(&variant(ProjectionVariant::Terrain)), ["TERRAIN"]);
        assert_eq!(defines(&variant(ProjectionVariant::GlobeTerrain)), ["PROJECTION_GLOBE", "TERRAIN"]);
    }

    #[test]
    fn a_variant_defines_the_uniforms_it_reads_in_text_order() {
        static PROPERTIES: [Property; 3] = [Property::new("color"), Property::new("opacity"), Property::new("arc")];
        static P: Program = Program { properties: &PROPERTIES, ..program("P") };
        let variant = |uniforms| ShaderKey::variant(&P, ProjectionVariant::Mercator, uniforms);
        assert_eq!(defines(&variant(PropertySet::default())), Vec::<String>::new());
        assert_eq!(
            defines(&variant(PropertySet::of(&P, |property| property.name != "color"))),
            ["HAS_UNIFORM_u_arc", "HAS_UNIFORM_u_opacity"]
        );
        assert_eq!(
            defines(&variant(PropertySet::of(&P, |_| true))),
            ["HAS_UNIFORM_u_arc", "HAS_UNIFORM_u_color", "HAS_UNIFORM_u_opacity"]
        );
    }

    #[test]
    fn declared_defines_join_a_variants_in_text_order() {
        static P: Program =
            Program { clip_layer_depth: true, defines: &["ELEVATION_COLOR", "TILE_CLIP"], ..program("P") };
        let key = ShaderKey::variant(&P, ProjectionVariant::GlobeTerrain, PropertySet::default());
        let key = key.with_define(P.define("TILE_CLIP")).with_define(P.define("ELEVATION_COLOR"));
        assert_eq!(defines(&key), ["CLIP_LAYER_DEPTH", "ELEVATION_COLOR", "PROJECTION_GLOBE", "TERRAIN", "TILE_CLIP"]);
    }

    #[test]
    fn declared_defines_ignore_order_and_repeats() {
        static P: Program = Program { defines: &["ELEVATION_COLOR", "TILE_CLIP"], ..program("P") };
        let (tile_clip, elevation_color) = (P.define("TILE_CLIP"), P.define("ELEVATION_COLOR"));
        assert_eq!(
            ShaderKey::new(&P).with_define(tile_clip).with_define(elevation_color),
            ShaderKey::new(&P).with_define(elevation_color).with_define(tile_clip).with_define(tile_clip)
        );
    }

    #[test]
    fn a_declared_define_may_be_added_by_its_name() {
        static P: Program = Program { defines: &["TILE_CLIP"], ..program("P") };
        assert_eq!(
            ShaderKey::new(&P).with_named_define("TILE_CLIP", "").unwrap(),
            ShaderKey::new(&P).with_define(P.define("TILE_CLIP"))
        );
    }

    #[test]
    fn setting_a_define_says_whether_the_key_changed() {
        static P: Program = Program { defines: &["TILE_CLIP"], ..program("P") };
        let tile_clip = P.define("TILE_CLIP");
        let mut toggled = ShaderKey::new(&P);
        assert!(toggled.set_define(tile_clip, true));
        assert!(!toggled.set_define(tile_clip, true));
        assert!(toggled.set_define(tile_clip, false));
        assert_eq!(toggled, ShaderKey::new(&P));
    }

    #[test]
    fn another_programs_define_leaves_a_key_alone() {
        static P: Program = Program { defines: &["TILE_CLIP"], ..program("P") };
        static Q: Program = program("Q");
        let mut key = ShaderKey::new(&Q);
        assert!(!key.set_define(P.define("TILE_CLIP"), true));
        assert_eq!(key, ShaderKey::new(&Q));
    }

    #[test]
    fn a_named_define_joins_the_keys_defines_with_its_value() {
        static P: Program = program("P");
        let key = ShaderKey::variant(&P, ProjectionVariant::Terrain, PropertySet::default());
        let key = key.with_named_define("ZZZ", "").unwrap().with_named_define("FOO", "1").unwrap();
        assert_eq!(defines(&key), ["FOO=1", "TERRAIN", "ZZZ"]);
    }

    #[test]
    fn a_named_define_must_not_be_one_the_engine_sets() {
        static P: Program = program("P");
        let refused = |name, value| ShaderKey::new(&P).with_named_define(name, value).unwrap_err().to_string();
        assert_eq!(refused("TERRAIN", ""), r#"invalid define "TERRAIN": the engine sets it"#);
        assert_eq!(refused("PROJECTION_GLOBE", ""), r#"invalid define "PROJECTION_GLOBE": the engine sets it"#);
        assert_eq!(refused("CLIP_LAYER_DEPTH", ""), r#"invalid define "CLIP_LAYER_DEPTH": the engine sets it"#);
        assert_eq!(refused("HAS_UNIFORM_u_color", ""), r#"invalid define "HAS_UNIFORM_u_color": the engine sets it"#);
        assert_eq!(
            defines(&ShaderKey::new(&P).with_named_define("DEVICE_PIXEL_RATIO", "3.0").unwrap()),
            ["DEVICE_PIXEL_RATIO=3.0"]
        );
    }

    #[test]
    fn a_named_define_must_be_an_identifier() {
        static P: Program = program("P");
        let refused = |name| ShaderKey::new(&P).with_named_define(name, "").unwrap_err().to_string();
        assert_eq!(refused(""), r#"invalid define "": not an identifier"#);
        assert_eq!(refused("FOO BAR"), r#"invalid define "FOO BAR": not an identifier"#);
        assert_eq!(refused("FOO=1"), r#"invalid define "FOO=1": not an identifier"#);
        assert_eq!(refused("1FOO"), r#"invalid define "1FOO": not an identifier"#);
    }

    #[test]
    fn a_named_defines_value_must_not_span_lines() {
        static P: Program = program("P");
        let refused = ShaderKey::new(&P).with_named_define("FOO", "1\n#define TERRAIN").unwrap_err();
        assert_eq!(refused.to_string(), r#"invalid define "FOO": its value spans lines"#);
    }

    #[test]
    fn a_declared_define_takes_no_value() {
        static P: Program = Program { defines: &["TILE_CLIP"], ..program("P") };
        let refused = ShaderKey::new(&P).with_named_define("TILE_CLIP", "1").unwrap_err();
        assert_eq!(refused.to_string(), r#"invalid define "TILE_CLIP": the program declares it without a value"#);
    }

    #[test]
    fn a_variant_includes_the_items_of_each_define_it_compiles_with() {
        static PROPERTIES: [Property; 2] = [Property::new("color"), Property::new("arc")];
        static P: Program = Program {
            clip_layer_depth: true,
            properties: &PROPERTIES,
            defines: &["ELEVATION_COLOR", "TILE_CLIP"],
            ..program("P")
        };
        let color = PropertySet::of(&P, |property| property.name == "color");
        let key = ShaderKey::variant(&P, ProjectionVariant::Globe, color);
        let key = key.with_define(P.define("TILE_CLIP")).with_named_define("FOO", "1").unwrap();
        assert!(key.includes(Variants::Defined("PROJECTION_GLOBE")));
        assert!(!key.includes(Variants::Defined("TERRAIN")));
        assert!(key.includes(Variants::Defined("CLIP_LAYER_DEPTH")));
        assert!(key.includes(Variants::Defined("HAS_UNIFORM_u_color")));
        assert!(!key.includes(Variants::Defined("HAS_UNIFORM_u_arc")));
        assert!(key.includes(Variants::Defined("TILE_CLIP")));
        assert!(!key.includes(Variants::Defined("ELEVATION_COLOR")));
        assert!(key.includes(Variants::Defined("FOO")));
        assert!(!key.includes(Variants::Defined("BAR")));
    }

    #[test]
    fn texture_writes_fit_their_region_and_texture() {
        let size = Size { width: 4, height: 2 };
        let region = TextureRegion { x: 1, y: 0, size: Size { width: 3, height: 2 } };
        assert_eq!(region.write_bytes_per_row(size, TextureFormat::Rgba8Unorm, &[0; 24]).ok(), Some(12));
        assert!(region.write_bytes_per_row(size, TextureFormat::Rgba8Unorm, &[0; 20]).is_err());
        assert!(region.write_bytes_per_row(size, TextureFormat::Depth32Float, &[0; 24]).is_err());
        let past = TextureRegion { x: 2, ..region };
        assert!(past.write_bytes_per_row(size, TextureFormat::Rgba8Unorm, &[0; 24]).is_err());
    }

    #[test]
    fn a_disabled_stencil_mode_leaves_the_stencil_alone() {
        assert!(StencilState::from(&StencilMode::disabled()).is_disabled());
        assert!(!StencilState::from(&StencilMode { mask: 0xFF, ..StencilMode::disabled() }).is_disabled());
    }

    #[test]
    fn sample_counts_resolve_clamps_down_to_supported() {
        let one_four = SampleCounts::ONE.with(4);
        assert_eq!(one_four.resolve(0), 1);
        assert_eq!(one_four.resolve(1), 1);
        assert_eq!(one_four.resolve(2), 1);
        assert_eq!(one_four.resolve(3), 1);
        assert_eq!(one_four.resolve(4), 4);
        assert_eq!(one_four.resolve(8), 4);
        assert_eq!(one_four.resolve(u32::MAX), 4);

        let one_two_four = SampleCounts::ONE.with(2).with(4);
        assert_eq!(one_two_four.resolve(2), 2);
        assert_eq!(one_two_four.resolve(3), 2);
        assert_eq!(one_two_four.resolve(4), 4);
        assert_eq!(one_two_four.resolve(8), 4);
        assert_eq!(one_two_four.max_count(), 4);

        assert_eq!(SampleCounts::ONE.resolve(4), 1);
        assert!(!SampleCounts::ONE.with(3).contains(3));
    }

    #[test]
    fn with_owner_preserves_weak_tracking_and_drops_owners_after_source() {
        struct DropOrder(Arc<parking_lot::Mutex<Vec<&'static str>>>, &'static str);
        impl Drop for DropOrder {
            fn drop(&mut self) {
                self.0.lock().push(self.1);
            }
        }
        impl GpuImageSource for DropOrder {}

        let order = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let image = GpuImage::new(DropOrder(Arc::clone(&order), "source"));
        let weak = image.downgrade();
        let decorated = image.with_owner(Arc::new(DropOrder(Arc::clone(&order), "owner")));
        assert!(weak.is_live());
        let upgraded = weak.upgrade().expect("weak handle must stay attached after with_owner");
        assert!(decorated.ptr_eq(&upgraded));
        drop(decorated);
        assert!(weak.is_live());
        assert!(order.lock().is_empty());
        drop(upgraded);
        assert!(!weak.is_live());
        assert_eq!(&*order.lock(), &["source", "owner"]);
    }

    #[test]
    fn caps_accessors_reflect_runtime_fields() {
        let a = Caps {
            buffer_offset_alignment: 256,
            max_texture_size: 4096,
            half_float_render_targets: false,
            clip_depth: ClipDepthRange::NegativeOneToOne,
            framebuffer_origin: FramebufferOrigin::BottomLeft,
            stencil_clear: StencilClearMethod::Command,
            cpu_rasterizer: true,
            max_line_width: 4.0,
            binds_vertex_buffers: false,
            shader_tile_clip: false,
            sample_counts: SampleCounts::ONE.with(2),
        };
        assert!(!a.half_float_render_targets());
        assert_eq!(a.clip_depth(), ClipDepthRange::NegativeOneToOne);
        assert_eq!(a.framebuffer_origin(), FramebufferOrigin::BottomLeft);
        assert_eq!(a.stencil_clear(), StencilClearMethod::Command);
        assert!(a.cpu_rasterizer());
        assert_eq!(a.max_line_width(), 4.0);
        assert!(!a.binds_vertex_buffers());
        assert!(!a.shader_tile_clip());
        assert_eq!(a.sample_counts(), SampleCounts::ONE.with(2));

        let b = Caps {
            buffer_offset_alignment: 64,
            max_texture_size: 16384,
            half_float_render_targets: true,
            clip_depth: ClipDepthRange::ZeroToOne,
            framebuffer_origin: FramebufferOrigin::TopLeft,
            stencil_clear: StencilClearMethod::NewPass,
            cpu_rasterizer: false,
            max_line_width: 1.0,
            binds_vertex_buffers: true,
            shader_tile_clip: true,
            sample_counts: SampleCounts::ONE.with(4).with(8),
        };
        assert!(b.half_float_render_targets());
        assert_eq!(b.clip_depth(), ClipDepthRange::ZeroToOne);
        assert_eq!(b.framebuffer_origin(), FramebufferOrigin::TopLeft);
        assert_eq!(b.stencil_clear(), StencilClearMethod::NewPass);
        assert!(!b.cpu_rasterizer());
        assert_eq!(b.max_line_width(), 1.0);
        assert!(b.binds_vertex_buffers());
        assert!(b.shader_tile_clip());
        assert_eq!(b.sample_counts(), SampleCounts::ONE.with(4).with(8));
    }
}
