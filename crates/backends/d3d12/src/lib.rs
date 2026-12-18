//! The D3D12 backend: `D3d12Gpu`, the backend's `mln_gfx::gpu::Gpu`, on the
//! `windows` crate's bindings, with its shaders and offscreen frames.
//!
//! `ShaderCompiler` loads DXC from `dxcompiler.dll` at run time and
//! compiles each program's HLSL variants to DXIL.
//!
//! A `RendererBackend` renders on a `Device`, which backends on any thread
//! share, into an `OffscreenTarget`, a `SurfaceTarget`, a `BorrowedTarget`
//! or an `ExportedTarget` built on it.
//!
//! The crate is empty except on Windows.

#![cfg(windows)]
#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]
#![expect(unsafe_code, reason = "D3D12 and DXC through the windows crate are the FFI here")]

#[cfg(feature = "bench")]
#[doc(hidden)]
pub mod bench;
mod borrowed_target;
mod conv;
mod custom_layer;
mod device;
pub mod exported_target;
mod gpu;
mod heaps;
mod memory;
mod mipmaps;
mod renderer_backend;
mod root_signature;
mod shaders;
mod surface_target;

/// The `tracing` targets of this crate's events (`mln_gfx`'s crate docs).
mod log_target {
    pub(crate) const RENDER: &str = "mln_d3d12::render";
}

pub use borrowed_target::{BorrowedTarget, BorrowedTextures, D3d12Ring, depth_stencil_format};
pub use custom_layer::{CustomLayerEncoder, CustomLayerPass};
pub use device::Device;
pub use exported_target::{D3d12Exporter, ExportedTarget};
pub use gpu::D3d12Gpu;
/// Frames drawn into textures of the library's and read back.
pub type OffscreenTarget = mln_gfx::offscreen_target::OffscreenTarget<D3d12Gpu>;
pub use mln_gfx::shaders::program::Stage as ShaderStage;
pub use renderer_backend::RendererBackend;
pub use shaders::{CompiledProgram, ShaderCompiler};
pub use surface_target::{Composition, Overlay, OverlayTarget, SurfaceTarget};
pub use windows;

#[cfg(test)]
mod tests;

/// A host image held through the last submission that copies it.
pub struct D3d12Image {
    pub(crate) resource: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
}

impl mln_gfx::gpu::GpuImageSource for D3d12Image {}

impl D3d12Image {
    /// Imports a host texture.
    ///
    /// # Safety
    /// `resource` must be a single-sample 2D `DXGI_FORMAT_R8G8B8A8_UNORM`
    /// texture in `D3D12_RESOURCE_STATE_COPY_SOURCE`. Finish producer writes
    /// before publishing and keep the resource and its contents intact until
    /// dropped, including while pending command lists run.
    #[must_use]
    pub unsafe fn new(resource: windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> Self {
        Self { resource }
    }
}
