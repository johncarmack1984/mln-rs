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

/// Shared compile-time shader minification helper parameterized by language
/// enablement and nested block comment syntax.
#[macro_export]
#[doc(hidden)]
macro_rules! minify_shader {
    ($enabled:expr, $nested:expr, $source:expr) => {{
        const __RAW: &str = $source;
        const __ENABLED: bool = $enabled;
        const __MINIFY: bool = __ENABLED && $crate::shaders::minify::ENABLED;
        const __LEN: usize = if __MINIFY { $crate::shaders::minify::minified_len(__RAW, $nested) } else { 0 };
        const __BYTES: [u8; __LEN] =
            if __MINIFY { $crate::shaders::minify::minify_bytes(__RAW, $nested) } else { [0; __LEN] };
        if __MINIFY {
            $crate::shaders::minify::from_utf8(&__BYTES)
        } else if __ENABLED {
            __RAW
        } else {
            ""
        }
    }};
}

/// Minifies a WGSL snippet at compile time when the `wgsl` feature and
/// [`shaders::minify::ENABLED`] are on, returns it verbatim in debug builds
/// with `wgsl` enabled, or yields `""` when `wgsl` is disabled.
#[macro_export]
#[doc(hidden)]
macro_rules! minify_wgsl {
    ($source:expr) => {
        $crate::minify_shader!($crate::shaders::source::Sources::WGSL_ENABLED, true, $source)
    };
}

/// Minifies a [`shaders::source::WgslSource`] at compile time when the `wgsl`
/// feature and [`shaders::minify::ENABLED`] are on.
#[macro_export]
#[doc(hidden)]
macro_rules! minify_wgsl_source {
    (@opt $field:expr) => {
        if $field.is_some() {
            Some($crate::minify_wgsl!(match $field {
                Some(s) => s,
                None => "",
            }))
        } else {
            None
        }
    };
    ($source:expr) => {{
        const __SRC: &$crate::shaders::source::WgslSource = &$source;
        $crate::shaders::source::WgslSource {
            vertex: $crate::minify_wgsl_source!(@opt __SRC.vertex),
            fragment: $crate::minify_wgsl_source!(@opt __SRC.fragment),
            prelude: $crate::minify_wgsl_source!(@opt __SRC.prelude),
        }
    }};
}

/// Minifies a GLSL ES snippet at compile time when the `glsl-es` feature and
/// [`shaders::minify::ENABLED`] are on, returns it verbatim in debug builds
/// with `glsl-es` enabled, or yields `""` when `glsl-es` is disabled.
#[macro_export]
#[doc(hidden)]
macro_rules! minify_glsl_es {
    ($source:expr) => {
        $crate::minify_shader!($crate::shaders::source::Sources::GLSL_ES_ENABLED, false, $source)
    };
}

/// Builds a compile-time minified [`shaders::source::GlslEsSource`] from a
/// [`shaders::source::GlslSource`] and its [`shaders::source::GlslEsDeclarations`].
///
/// The original `GlslSource` stays untouched for offline Vulkan SPIR-V
/// generation (`mln_glsl`).
#[macro_export]
#[doc(hidden)]
macro_rules! glsl_es_source {
    ($source:expr, $declarations:expr) => {{
        const __SRC: &$crate::shaders::source::GlslSource = &$source;
        $crate::shaders::source::GlslEsSource {
            vertex: $crate::minify_glsl_es!(__SRC.vertex),
            fragment: $crate::minify_glsl_es!(__SRC.fragment),
            declarations: $declarations,
        }
    }};
}

/// Minifies an MSL snippet at compile time when the `msl` feature and
/// [`shaders::minify::ENABLED`] are on, returns it verbatim in debug builds
/// with `msl` enabled, or yields `""` when `msl` is disabled.
#[macro_export]
#[doc(hidden)]
macro_rules! minify_msl {
    ($source:expr) => {
        $crate::minify_shader!($crate::shaders::source::Sources::MSL_ENABLED, false, $source)
    };
}

/// Minifies an [`shaders::source::MslSource`] at compile time when the `msl`
/// feature and [`shaders::minify::ENABLED`] are on.
#[macro_export]
#[doc(hidden)]
macro_rules! minify_msl_source {
    ($source:expr) => {{
        const __SRC: &$crate::shaders::source::MslSource = &$source;
        $crate::shaders::source::MslSource {
            vertex_main_function: __SRC.vertex_main_function,
            fragment_main_function: __SRC.fragment_main_function,
            source: $crate::minify_msl!(__SRC.source),
            fast_math: __SRC.fast_math,
        }
    }};
}

/// Minifies an HLSL snippet at compile time when the `hlsl` feature and
/// [`shaders::minify::ENABLED`] are on, returns it verbatim in debug builds
/// with `hlsl` enabled, or yields `""` when `hlsl` is disabled.
#[macro_export]
#[doc(hidden)]
macro_rules! minify_hlsl {
    ($source:expr) => {
        $crate::minify_shader!($crate::shaders::source::Sources::HLSL_ENABLED, false, $source)
    };
}

/// Builds a [`shaders::source::VertexPrelude`] with compile-time minified
/// `wgsl`, `msl`, `hlsl`, and `glsl_es` stages, leaving `glsl` untouched for
/// offline Vulkan SPIR-V generation.
#[macro_export]
#[doc(hidden)]
macro_rules! vertex_prelude {
    ($wgsl:expr, $msl:expr, $hlsl:expr, $glsl:expr) => {
        $crate::shaders::source::VertexPrelude {
            wgsl: $crate::minify_wgsl!($wgsl),
            msl: $crate::minify_msl!($msl),
            hlsl: $crate::minify_hlsl!($hlsl),
            glsl: if $crate::shaders::source::Sources::GLSL_ENABLED { $glsl } else { "" },
            glsl_es: $crate::minify_glsl_es!($glsl),
        }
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
