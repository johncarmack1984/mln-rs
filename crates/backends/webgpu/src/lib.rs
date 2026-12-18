//! WebGPU on the browser's device and queue. A renderer records a pass in
//! Wasm and hands its commands to the browser together.

#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

#[cfg(target_family = "wasm")]
mod borrowed_target;
#[cfg(target_family = "wasm")]
mod device;
#[cfg(target_family = "wasm")]
mod gpu;
#[cfg(target_family = "wasm")]
mod image;
#[cfg(target_family = "wasm")]
mod index_table;
#[cfg(target_family = "wasm")]
mod js;
#[cfg(target_family = "wasm")]
mod surface_target;
#[cfg(any(target_family = "wasm", test))]
mod writes;

#[cfg(target_family = "wasm")]
mod log_target {
    pub(crate) const RENDER: &str = "mln_webgpu::render";
}

#[cfg(target_family = "wasm")]
pub use borrowed_target::{BorrowedTarget, BorrowedTextures, Texture, WebGpuRing, depth_stencil_format};
#[cfg(target_family = "wasm")]
pub use device::{Device, DeviceOptions, PowerPreference, RendererBackend, SurfaceFormat};
#[cfg(target_family = "wasm")]
pub use gpu::{CustomLayerEncoder, CustomLayerPass, WebGpu};
#[cfg(target_family = "wasm")]
pub use image::WebGpuImage;
#[cfg(target_family = "wasm")]
pub use surface_target::{Overlay, OverlayTarget, SurfaceOptions, SurfaceTarget};

/// Frames drawn into textures of the library's and read back.
#[cfg(target_family = "wasm")]
pub type OffscreenTarget = mln_gfx::offscreen_target::OffscreenTarget<WebGpu>;
