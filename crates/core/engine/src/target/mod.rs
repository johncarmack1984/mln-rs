//! GPU devices, surfaces, rings, frame demands, and thread-local render targets.

mod attachment;
#[cfg(has_any_backend)]
mod backends;
mod device;
mod frame;
mod local;
mod ring;
mod session;

pub use attachment::{MapTarget, RingPlan, physical_size};
#[doc(hidden)]
pub use attachment::{RendererFactory, TargetChange, TargetKind, TargetPlan};
#[doc(hidden)]
pub use device::DeviceLease;
#[cfg(target_family = "wasm")]
#[doc(hidden)]
pub use device::WebSurface;
pub use device::{
    Adapter, BackendType, BorrowedRing, CanvasFormat, ConsumerSync, DepthStencilFormat, DepthStencilFormats, Device,
    DeviceOptions, DmaBufFormat, DmaBufPlane, ExportKind, ExportKinds, ExportPlan, ExportedImage, ExportedRing,
    FrameDepth, FrameTexture, FrameTextureKind, GlApi, GpuSync, NativeTexture, PowerPreference, SharedFd, SharedHandle,
    Surface, SurfaceOverlay, SurfaceType, SyncKind, SyncKinds, SyncPlan,
};
pub use frame::{DemandMode, DemandOrigin, FrameDemand, FrameDisposition, FrameResult};
pub use local::{BackendRef, LocalTarget};
use mln_style::error::Error;
#[cfg(has_any_backend)]
use mln_style::error::ErrorKind;
use mln_style::size::Size;
#[cfg(has_wasm_webgpu)]
use mln_webgpu as webgpu_backend;
#[cfg(has_native_webgpu)]
use mln_wgpu as webgpu_backend;
pub use ring::{AcquiredFrame, DiscardFrameError, ReleaseFrameError};
#[doc(hidden)]
pub use ring::{PublishedFrame, RingPick, RingState};
#[doc(hidden)]
pub use session::{
    FrameBlock, FrameOutput, ResizeOutcome, SetRingOutcome, SlotReleaseOutcome, StillProgress, TargetSession,
};

/// Parses `MLN_RENDER_BACKEND` (`metal`, `vulkan`, `d3d12`, `gl`,
/// `gl-desktop`, or `webgpu`), returning `Ok(None)` when unset. Not API.
#[doc(hidden)]
pub fn backend_from_env() -> Result<Option<(BackendType, DeviceOptions)>, Error> {
    let Ok(name) = std::env::var("MLN_RENDER_BACKEND") else {
        return Ok(None);
    };
    let mut options = DeviceOptions::default();
    let backend = match name.to_ascii_lowercase().as_str() {
        "metal" => BackendType::Metal,
        "vulkan" => BackendType::Vulkan,
        "d3d12" => BackendType::D3D12,
        "gl" => BackendType::OpenGL,
        "gl-desktop" => {
            options.gl_api = GlApi::Gl;
            BackendType::OpenGL
        }
        "webgpu" => BackendType::WebGPU,
        other => return Err(Error::invalid_argument(format!("MLN_RENDER_BACKEND names no backend: {other}"))),
    };
    Ok(Some((backend, options)))
}

/// A graphics backend's `error` as the engine's.
#[cfg(has_any_backend)]
pub(crate) fn gfx_error(error: mln_gfx::Error) -> Error {
    let kind = match error.kind() {
        mln_gfx::ErrorKind::InvalidArgument => ErrorKind::InvalidArgument,
        mln_gfx::ErrorKind::InvalidState => ErrorKind::InvalidState,
        mln_gfx::ErrorKind::Unsupported => ErrorKind::Unsupported,
        mln_gfx::ErrorKind::Failed => ErrorKind::Failed,
        mln_gfx::ErrorKind::NotFound => ErrorKind::NotFound,
    };
    Error::new(kind, error.into_message())
}

/// `size` as the graphics backends take it.
pub(crate) fn gfx_size(size: Size) -> mln_gfx::Size {
    mln_gfx::Size::new(size.width, size.height)
}
