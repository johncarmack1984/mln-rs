//! The backend-independent graphics layer: the [`gpu::Gpu`] interface a
//! backend implements, and the renderer data drawn through it. `mln_webgpu`
//! implements it on browser WebGPU, `mln_wgpu` on native `wgpu`, `mln_mtl`
//! on Metal, `mln_vulkan` on Vulkan, `mln_d3d12` on Direct3D 12 and `mln_gl`
//! on OpenGL ES 3.0 and WebGL2.
//!
//! A backend's `RendererBackend` owns its `Gpu` and lends it, to the
//! renderer and to the `FrameTarget` that the renderer draws into; the `Gpu`
//! owns the renderer's buffers, textures and the groups of buffers its
//! draws bind, which the renderer keeps in `mln_engine`. The targets that
//! draw into rings of the host's textures, or of images they export, are
//! generic over each backend's part, in [`ring`]. What each program reads, and
//! the text it compiles from, is in `shaders::program`; the renderer
//! declares the programs.
//!
//! gfx and the backends log through `tracing`, as the rest of the library
//! does, under targets that name the event: `<crate>::render` for
//! devices, frames and presenting, and `<crate>::graphics_backend` for the
//! calls of a graphics API's platform layer, such as EGL's or WGL's.

#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

pub mod backend;
pub mod color_mode;
pub mod cull_face_mode;
pub mod depth_mode;
#[cfg(not(target_family = "wasm"))]
pub mod disk_cache;
pub mod draw_mode;
pub mod error;
pub mod export;
pub mod frame;
pub mod gfx_types;
pub mod gpu;
pub mod offscreen_target;
#[cfg(not(target_family = "wasm"))]
pub mod prepared;
pub mod projection_variant;
pub mod renderer_backend;
pub mod rendering_stats;
pub mod ring;
pub mod shaders;
mod size;
pub mod stencil_mode;
pub mod texture2d;
pub mod types;
pub mod util_hash;
pub mod video;
#[cfg(feature = "wgsl")]
#[doc(hidden)]
pub mod webgpu;
pub mod window;

pub use backend::PowerPreference;
pub use color_mode::{ColorMode, Rgba};
/// The `tracing` targets of this crate's events (see the crate docs).
mod log_target {
    pub(crate) const RENDER: &str = "mln_gfx::render";
}

pub use cull_face_mode::CullFaceMode;
pub use depth_mode::DepthMode;
pub use draw_mode::DrawMode;
pub use error::{Error, ErrorKind};

/// Embeds a generated Vulkan SPIR-V pack when the `spirv` feature is on, or an
/// empty slice when it is off or while `tools/spirv` is compiling the
/// shader-owning crates before the packs exist.
#[cfg(feature = "spirv")]
#[macro_export]
#[doc(hidden)]
macro_rules! include_spirv {
    ($path:literal) => {{
        #[cfg(not(mln_generate_spirv))]
        const BYTES: &[u8] = include_bytes!($path);
        #[cfg(mln_generate_spirv)]
        const BYTES: &[u8] = &[];
        BYTES
    }};
}

/// Embeds an empty slice when the `spirv` feature is off, so non-Vulkan builds
/// do not require precompiled `.br` packs on disk.
#[cfg(not(feature = "spirv"))]
#[macro_export]
#[doc(hidden)]
macro_rules! include_spirv {
    ($path:literal) => {
        &[] as &[u8]
    };
}
pub use export::{
    DepthStencilFormat, DepthStencilFormats, DmaBufFormat, DmaBufPlane, ExportKind, ExportKinds, ExportPlan,
    ExportedFrame, ExportedImage, ExportedRing, FrameDepth, NativeTexture,
};
pub use frame::{
    ConsumerSync, FrameImage, FramePixels, FrameTarget, GpuSync, Handoff, ProducerSync, SharedFd, SharedHandle,
    SyncKind, SyncKinds, SyncPlan,
};
pub use gfx_types::{AttributeDataType, DrawModeType, PrimitiveType};
pub use renderer_backend::RendererBackend;
pub use size::Size;
pub use stencil_mode::StencilMode;
pub use types::DepthMaskType;
pub use window::Window;
