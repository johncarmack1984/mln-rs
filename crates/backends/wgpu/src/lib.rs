//! The WebGPU backend, on the `wgpu` crate: [`WebGpu`], the backend's
//! [`Gpu`](mln_gfx::gpu::Gpu), with its shaders, and the targets the
//! renderer draws frames into.
//!
//! A [`RendererBackend`] renders on a [`Device`], into an
//! [`OffscreenTarget`], a [`SurfaceTarget`] or a [`BorrowedTarget`] built on
//! it.

#![cfg(not(target_family = "wasm"))]
#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

#[cfg(feature = "bench")]
#[doc(hidden)]
pub mod bench;
mod borrowed_target;
use mln_gfx::webgpu::bundles;
mod custom_layer;
mod device;
mod gpu;
mod index_table;
mod mipmaps;
mod renderer_backend;
mod shaders;
mod surface_target;
mod writes;

/// The `tracing` targets of this crate's events (`mln_gfx`'s crate docs).
mod log_target {
    pub(crate) const RENDER: &str = "mln_wgpu::render";
}

pub use borrowed_target::{BorrowedTarget, BorrowedTextures, WebGpuRing, depth_stencil_format};
pub use custom_layer::{CustomLayerEncoder, CustomLayerPass};
pub use device::{Device, DeviceOptions};
pub use gpu::WebGpu;
pub use renderer_backend::RendererBackend;
pub use surface_target::{Overlay, OverlayTarget, SurfaceOptions, SurfaceTarget};

/// Frames drawn into textures of the library's and read back.
pub type OffscreenTarget = mln_gfx::offscreen_target::OffscreenTarget<WebGpu>;

#[cfg(test)]
mod tests;

/// A single-sample RGBA8 texture with `COPY_SRC` usage on the map's device.
/// Submit producer writes on the same queue before publication. The producer
/// must not destroy or overwrite the texture while the frame is held.
pub struct WebGpuImage {
    device: wgpu::Device,
    texture: wgpu::Texture,
}

impl mln_gfx::gpu::GpuImageSource for WebGpuImage {}

impl WebGpuImage {
    /// Retains a host texture made on `device`.
    #[must_use]
    pub fn new(device: &Device, texture: wgpu::Texture) -> Self {
        Self { device: device.device().clone(), texture }
    }

    /// Allocates a renderable image for the producer to fill.
    pub fn allocate(device: &Device, size: mln_gfx::Size) -> Result<Self, mln_gfx::Error> {
        if size.is_empty() || size.width.max(size.height) > device.device().limits().max_texture_dimension_2d {
            return Err(mln_gfx::Error::invalid_argument("invalid WebGPU image size"));
        }
        let texture = device.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("dynamic style image"),
            size: wgpu::Extent3d { width: size.width, height: size.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Ok(Self::new(device, texture))
    }

    /// The producer's render target.
    #[must_use]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }
}
