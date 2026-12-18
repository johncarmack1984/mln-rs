//! The OpenGL backend: a `mln_gfx::gpu::Gpu` on the `glow` bindings, which
//! call OpenGL ES 3.0 or desktop OpenGL 3.3 natively and WebGL2 in a
//! browser, with its shaders and the targets the renderer draws frames into.
//!
//! - A layer's per-drawable UBOs arrive as one buffer of every drawable's.
//!   OpenGL ES 3.0 has no storage buffers to index in the shader, so a draw
//!   binds its element of that buffer as the uniform block.
//! - Scissor rectangles arrive with a top-left origin and are flipped here.
//!
//! On desktop OpenGL 3.3 or later, the backend compiles GLSL as
//! `#version 330 core` and enables sRGB encoding for writes to an sRGB
//! framebuffer. Both work on either profile and independently of EGL.
//!
//! A [`RendererBackend`] renders on a [`Device`], an EGL share group or one
//! context that its backends take turns in, or on Windows a WGL share group,
//! into an `OffscreenTarget`'s textures. A `SurfaceTarget` presents to a
//! Wayland, X11 or Android window through EGL from a context of the window's
//! display, or to a Win32 window through WGL from a context of its own, and a
//! `CanvasTarget` draws into the canvas of a WebGL2 context. An
//! `ExportedTarget` renders into dmabufs, hardware buffers on Android, or DXGI
//! shared textures on Windows, that it allocates.
//!
//! The backend and its targets make their context current inside each call
//! that uses it.

#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]
#![expect(unsafe_code, reason = "OpenGL through glow is the FFI here")]

#[cfg(feature = "bench")]
#[doc(hidden)]
pub mod bench;
mod bytes;
mod custom_layer;
mod enums;
mod frame_image;
mod gpu;
mod renderer_backend;
mod shaders;
mod state;
mod types;

#[cfg(not(target_arch = "wasm32"))]
mod borrowed_target;
#[cfg(target_arch = "wasm32")]
pub mod canvas_target;
#[cfg(not(target_arch = "wasm32"))]
mod device;
#[cfg(not(target_arch = "wasm32"))]
mod egl;
#[cfg(any(windows, all(unix, not(target_vendor = "apple"))))]
pub mod exported_target;
#[cfg(any(windows, all(unix, not(target_vendor = "apple"))))]
mod overlay;
#[cfg(all(unix, not(target_vendor = "apple")))]
pub mod surface_target;
#[cfg(target_arch = "wasm32")]
mod web_borrowed;
#[cfg(windows)]
mod wgl;
#[cfg(windows)]
pub mod wgl_surface_target;

/// The `tracing` targets of this crate's events (`mln_gfx`'s crate docs).
mod log_target {
    pub(crate) const GENERAL: &str = "mln_gl::general";
    #[cfg_attr(
        any(target_family = "wasm", all(target_vendor = "apple", not(target_os = "macos"))),
        expect(dead_code, reason = "these targets log no native EGL/WGL device creation")
    )]
    pub(crate) const RENDER: &str = "mln_gl::render";
    pub(crate) const GRAPHICS_BACKEND: &str = "mln_gl::graphics_backend";
}

#[cfg(not(target_arch = "wasm32"))]
pub use borrowed_target::{BorrowedTarget, BorrowedTextures, GlRing, HostSurface, HostSurfaceTarget};
#[cfg(target_arch = "wasm32")]
pub use canvas_target::{CanvasTarget, WebCanvas};
pub use custom_layer::{CustomLayerEncoder, CustomLayerPass};
#[cfg(not(target_arch = "wasm32"))]
pub use device::{Api, Device, DeviceOptions};
#[cfg(any(windows, all(unix, not(target_vendor = "apple"))))]
pub use exported_target::{ExportedTarget, GlExporter};
pub use glow;
pub use gpu::GlGpu;
#[cfg(any(windows, all(unix, not(target_vendor = "apple"))))]
pub use overlay::{Overlay, OverlayTarget};
#[cfg(target_arch = "wasm32")]
pub use web_borrowed::{BorrowedTarget, BorrowedTextures, WebGlDevice, WebGlRing, WebTexture};
/// Frames drawn into textures of the library's and read back.
#[cfg(not(target_arch = "wasm32"))]
pub type OffscreenTarget = mln_gfx::offscreen_target::OffscreenTarget<GlGpu>;
#[cfg(not(target_arch = "wasm32"))]
pub use renderer_backend::SharedContext;
pub use renderer_backend::{GlScope, RendererBackend};
#[cfg(all(unix, not(target_vendor = "apple")))]
pub use surface_target::SurfaceTarget;
#[cfg(windows)]
pub use wgl_surface_target::SurfaceTarget;

#[cfg(test)]
mod tests;

/// A renderable RGBA8 2D texture, with the first row of the image at GL
/// row zero. Finish writes before publication or use the renderer's context,
/// and keep the texture immutable until all references are gone.
pub struct GlImage {
    #[cfg(not(target_family = "wasm"))]
    pub(crate) texture: std::num::NonZeroU32,
    #[cfg(target_family = "wasm")]
    pub(crate) texture: WebTexture,
    pub(crate) size: mln_gfx::Size,
    owner: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

impl mln_gfx::gpu::GpuImageSource for GlImage {}

impl GlImage {
    /// Imports a host GL texture from the renderer's context or share group.
    ///
    /// # Safety
    /// `texture` must be a valid, renderable, single-sample RGBA8 2D texture
    /// of `size` with row zero at the top. Keep its storage and contents
    /// intact until the image is dropped; on another context, use a fresh
    /// texture since the GPU may still have queued reads.
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub unsafe fn new(texture: std::num::NonZeroU32, size: mln_gfx::Size) -> Self {
        Self { texture, size, owner: None }
    }

    /// Imports a host GL texture from `device`'s share group and transfers
    /// deletion to `device` once the final reference drops.
    ///
    /// # Safety
    /// `texture` must be a valid, renderable, single-sample RGBA8 2D texture
    /// of `size` with row zero at the top in `device`'s share group. Do not
    /// modify or delete `texture` after this call.
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub unsafe fn owned(device: &Device, texture: std::num::NonZeroU32, size: mln_gfx::Size) -> Self {
        struct DeferredDelete {
            device: Device,
            texture: std::num::NonZeroU32,
        }
        impl Drop for DeferredDelete {
            fn drop(&mut self) {
                self.device.retire_texture(self.texture);
            }
        }
        // SAFETY: caller's contract; `DeferredDelete` retires `texture` only
        // after all references to this image drop.
        unsafe { Self::new(texture, size) }
            .with_owner(std::sync::Arc::new(DeferredDelete { device: device.clone(), texture }))
    }

    /// Retains a `WebGLTexture` from the renderer's shared WebGL2 context.
    /// The texture must be a renderable, single-sample RGBA8 2D texture of
    /// `size` with row zero at the top, left immutable after publication.
    #[cfg(target_family = "wasm")]
    #[must_use]
    pub fn new(texture: WebTexture, size: mln_gfx::Size) -> Self {
        Self { texture, size, owner: None }
    }

    /// Keeps `owner` alive until all copies of this image have been issued.
    #[must_use]
    pub fn with_owner(mut self, owner: std::sync::Arc<dyn std::any::Any + Send + Sync>) -> Self {
        self.owner = Some(owner);
        self
    }
}
