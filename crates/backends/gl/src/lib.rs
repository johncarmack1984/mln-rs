//! The OpenGL backend: a `mln_gfx::gpu::Gpu` calling OpenGL ES 3.0 or desktop
//! OpenGL 3.3 natively (via `glow`) and batched WebGL2 in a browser, with its
//! shaders and the targets the renderer draws frames into.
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
#![cfg_attr(
    all(target_vendor = "apple", not(all(target_os = "macos", feature = "macos"))),
    expect(rustdoc::broken_intra_doc_links, reason = "the crate docs link to items that these targets compile out")
)]
#![cfg(any(not(target_vendor = "apple"), all(target_os = "macos", feature = "macos")))]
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
#[cfg(any(target_os = "android", target_env = "ohos"))]
mod video_frame;
#[cfg(all(unix, not(target_vendor = "apple"), not(target_os = "android")))]
mod video_import;
#[cfg(target_arch = "wasm32")]
mod web_borrowed;
#[cfg(any(target_family = "wasm", test))]
mod web_cmd;
#[cfg(target_family = "wasm")]
mod web_gl;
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
#[cfg(not(target_arch = "wasm32"))]
pub use glow;
pub use gpu::GlGpu;
#[cfg(any(windows, all(unix, not(target_vendor = "apple"))))]
pub use overlay::{Overlay, OverlayTarget};
#[cfg(target_arch = "wasm32")]
pub use web_borrowed::{AllocatedWebTexture, BorrowedTarget, BorrowedTextures, WebGlDevice, WebGlRing, WebTexture};
#[cfg(target_arch = "wasm32")]
pub(crate) use web_gl::glow;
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
/// row zero. Finish writes before publication (or pass a `GLsync` fence via
/// [`GlImage::wait_fence`]) or use the renderer's context, and keep the
/// texture and any ready fence immutable until all references are gone.
pub struct GlImage {
    #[cfg(not(target_family = "wasm"))]
    pub(crate) texture: std::num::NonZeroU32,
    #[cfg(target_family = "wasm")]
    pub(crate) texture: WebTexture,
    pub(crate) size: mln_gfx::Size,
    #[cfg(not(target_family = "wasm"))]
    pub(crate) ready_fence: Option<glow::NativeFence>,
    owner: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

#[cfg(not(target_family = "wasm"))]
// SAFETY: `GLuint` names and immutable `GLsync` handles in a share group may be
// sent across threads; all consumers only read them.
unsafe impl Send for GlImage {}
#[cfg(not(target_family = "wasm"))]
// SAFETY: `GlImage` is immutable after creation; all consumers only read it.
unsafe impl Sync for GlImage {}

impl mln_gfx::gpu::GpuImageSource for GlImage {}

impl GlImage {
    /// Imports a host GL texture from the renderer's context or share group.
    ///
    /// # Safety
    /// `texture` must be a valid, renderable, single-sample RGBA8 2D texture
    /// of `size` with row zero at the top. Keep its storage and contents
    /// intact until the image is dropped; on another context, use a fresh
    /// texture or wait for the release callback since the GPU may still have
    /// queued reads.
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub unsafe fn new(texture: std::num::NonZeroU32, size: mln_gfx::Size) -> Self {
        Self { texture, size, ready_fence: None, owner: None }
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

    /// Waits on a producer `GLsync` fence before copying from this texture.
    /// The caller retains ownership of `fence` and must keep it live until the
    /// enclosing [`mln_gfx::gpu::GpuImage`] drops.
    ///
    /// # Safety
    /// `fence` must be a valid, live `GLsync` in the renderer's share group
    /// until the enclosing [`mln_gfx::gpu::GpuImage`] drops.
    #[cfg(not(target_family = "wasm"))]
    pub unsafe fn wait_fence(&mut self, fence: glow::NativeFence) {
        self.ready_fence = Some(fence);
    }

    /// Retains a `WebGLTexture` from the renderer's shared WebGL2 context.
    /// The texture must be a renderable, single-sample RGBA8 2D texture of
    /// `size` with row zero at the top, left immutable after publication.
    #[cfg(target_family = "wasm")]
    #[must_use]
    pub fn new(texture: WebTexture, size: mln_gfx::Size) -> Self {
        Self { texture, size, owner: None }
    }

    /// Keeps `owner` alive until all GPU copies of this image have finished
    /// (or the frame drops).
    #[must_use]
    pub fn with_owner(mut self, owner: std::sync::Arc<dyn std::any::Any + Send + Sync>) -> Self {
        self.owner = Some(owner);
        self
    }
}

/// An engine-allocated writable `RGBA8` `GL_TEXTURE_2D` in a native GL share
/// group, backing `mln_gpu_texture`.
#[cfg(not(target_family = "wasm"))]
pub struct AllocatedTexture {
    size: mln_gfx::Size,
    storage: std::sync::Arc<OwnedGlTexture>,
}

#[cfg(not(target_family = "wasm"))]
struct OwnedGlTexture {
    device: Device,
    texture: std::num::NonZeroU32,
}

#[cfg(not(target_family = "wasm"))]
impl Drop for OwnedGlTexture {
    fn drop(&mut self) {
        self.device.retire_texture(self.texture);
    }
}

#[cfg(not(target_family = "wasm"))]
impl AllocatedTexture {
    pub(crate) fn new(device: Device, texture: std::num::NonZeroU32, size: mln_gfx::Size) -> Self {
        Self { size, storage: std::sync::Arc::new(OwnedGlTexture { device, texture }) }
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.storage.device
    }

    #[must_use]
    pub fn texture(&self) -> std::num::NonZeroU32 {
        self.storage.texture
    }

    #[must_use]
    pub fn size(&self) -> mln_gfx::Size {
        self.size
    }

    /// Creates a publishable [`mln_gfx::gpu::GpuImage`] referencing this
    /// allocation, optionally waiting on a caller-owned `ready_fence`.
    ///
    /// # Safety
    /// If `ready_fence` is `Some`, it must be a live `GLsync` in this device's
    /// share group until the returned [`mln_gfx::gpu::GpuImage`] drops.
    #[must_use]
    pub unsafe fn as_frame(&self, ready_fence: Option<glow::NativeFence>) -> mln_gfx::gpu::GpuImage {
        // SAFETY: `storage` keeps the texture alive until all GPU copies finish.
        let mut image = unsafe { GlImage::new(self.storage.texture, self.size) };
        if let Some(fence) = ready_fence {
            // SAFETY: caller's contract on `ready_fence`.
            unsafe { image.wait_fence(fence) };
        }
        let storage: std::sync::Arc<dyn std::any::Any + Send + Sync> =
            std::sync::Arc::<OwnedGlTexture>::clone(&self.storage);
        mln_gfx::gpu::GpuImage::new(image).with_owner(storage)
    }
}
