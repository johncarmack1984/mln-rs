//! The Vulkan backend: [`VulkanGpu`], the backend's `mln_gfx::gpu::Gpu`, on
//! the `ash` bindings, with its shaders and the targets the renderer draws
//! frames into.
//!
//! Both map programs and plugins supply offline-compiled SPIR-V. The
//! driver specializes the paint properties when creating a pipeline.
//!
//! A `RendererBackend` renders on a `Device`, which backends on any thread
//! share, into an `OffscreenTarget`, a `SurfaceTarget`, a `BorrowedTarget` or
//! an `ExportedTarget` built on it.
//!
//! The crate is empty on Apple platforms other than macOS and in the browser
//! build.

#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]
#![cfg_attr(
    any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm"),
    expect(rustdoc::broken_intra_doc_links, reason = "the crate docs link to items that these targets compile out")
)]
#![cfg(not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm")))]
#![expect(unsafe_code, reason = "Vulkan through ash is the FFI here")]

mod allocation;
#[cfg(target_os = "android")]
mod android_hardware_buffer;
#[cfg(feature = "bench")]
#[doc(hidden)]
pub mod bench;
mod borrowed_target;
mod custom_layer;
mod descriptor_set;
pub mod device;
pub mod exported_target;
mod gpu;
mod offline;
mod pipeline_cache;
mod renderer_backend;
mod surface_resource;
mod surface_target;
mod vk_state;
#[cfg(windows)]
mod win32;
mod window;

/// The `tracing` targets of this crate's events (`mln_gfx`'s crate docs).
mod log_target {
    pub(crate) const RENDER: &str = "mln_vulkan::render";
}

pub use ash;
pub use borrowed_target::{
    BorrowedDepth, BorrowedImage, BorrowedImages, BorrowedTarget, ConsumerWait, ImageOwner, VulkanRing,
};
pub use custom_layer::{CustomLayerEncoder, CustomLayerPass};
pub use device::{AdapterId, Device, EnabledFeatures, HostDevice, QueueLease, QueueLock, RawDevice};
pub use exported_target::{ExportedImages, ExportedTarget, VulkanExporter};
pub use gpu::{ImportedImage, VulkanGpu};
/// Frames drawn into textures of the library's and read back.
pub type OffscreenTarget = mln_gfx::offscreen_target::OffscreenTarget<VulkanGpu>;
pub use renderer_backend::RendererBackend;
pub use surface_target::{HostSurface, Overlay, OverlayTarget, SurfaceTarget};

#[cfg(test)]
mod tests;

/// A host allocation held through the last submission that copies it.
pub struct VulkanImage {
    device: ash::vk::Device,
    image: ash::vk::Image,
    size: mln_gfx::Size,
    _owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
}

impl mln_gfx::gpu::GpuImageSource for VulkanImage {}

impl VulkanImage {
    /// Imports the top level of a host image.
    ///
    /// # Safety
    /// `image` must be a single-sample 2D `R8G8B8A8_UNORM` image of `size`
    /// made on `device` with `TRANSFER_SRC` usage, owned by its graphics queue
    /// family and ready for transfer reads in `TRANSFER_SRC_OPTIMAL`. Keep the
    /// allocation and its contents and layout intact until `owner` is dropped.
    pub unsafe fn new(
        device: &Device,
        image: ash::vk::Image,
        size: mln_gfx::Size,
        owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Self {
        Self { device: device.ash_device().handle(), image, size, _owner: owner }
    }
}
