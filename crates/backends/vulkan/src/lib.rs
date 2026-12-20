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
    any(all(target_vendor = "apple", not(all(target_os = "macos", feature = "macos"))), target_family = "wasm"),
    expect(rustdoc::broken_intra_doc_links, reason = "the crate docs link to items that these targets compile out")
)]
#![cfg(any(not(any(target_vendor = "apple", target_family = "wasm")), all(target_os = "macos", feature = "macos")))]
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
pub mod image;
mod offline;
mod pipeline_cache;
mod renderer_backend;
mod surface_resource;
mod surface_target;
#[cfg(unix)]
mod video_import;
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
pub use image::{AllocatedImage, VulkanExport, VulkanImage, VulkanReady};
/// Frames drawn into textures of the library's and read back.
pub type OffscreenTarget = mln_gfx::offscreen_target::OffscreenTarget<VulkanGpu>;
pub use renderer_backend::RendererBackend;
pub use surface_target::{HostSurface, Overlay, OverlayTarget, SurfaceTarget};

#[cfg(test)]
mod tests;
