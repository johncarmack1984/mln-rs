//! Thread-safe handles over mln-rs's maps, which mirror
//! the C API (`mln-rs-c`) one to one.
//!
//! A [`Runtime`] owns a thread, and the file sources, cache and offline
//! regions of its maps. Each [`Map`] lives on its runtime's thread, and its
//! handle sends commands there: they run in the order sent, across the
//! runtime and all its maps, and report through a [`Reply`]. A map
//! publishes a [`MapSnapshot`] after each command, which any thread reads
//! without waiting, and the events of the runtime and its maps reach one
//! handler in batches. Attaching a [`RenderTarget`] with
//! [`Map::attach_target`] draws a map's frames offscreen or onto a surface, on
//! the runtime's thread, or on the host's graphics thread through its
//! [`DriverWork`].
//!
//! The synchronous, single-thread core that these handles drive is
//! `mln_engine::map`'s; [`Map::with_core`] runs a closure on it.
//!
//! Sessions render with the backends of the crate's features: `metal`,
//! `vulkan`, `d3d12` and `gl`, on by default, and `webgpu`, each where its
//! platform has it. A session's [`Device`] picks its backend.
//!
//! In the browser (wasm32-unknown-unknown, without threads), a runtime's
//! thread and its sessions' are the one that made the runtime: their work
//! runs in short tasks on that thread's event loop (`web::pump`),
//! never inside the call that sent it, and nothing blocks. Sessions present
//! to a canvas (`Surface::web_canvas`) with the browser's WebGPU or WebGL2,
//! and put their tiles' workers in Web Workers.

#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

#[cfg(not(any(feature = "webgpu", has_metal, has_vulkan, has_d3d12, feature = "gl")))]
compile_error!(
    "mln_runtime renders with at least one backend: enable `webgpu`, `metal`, `vulkan`, `gl` or, on Windows, `d3d12`"
);

mod completion;
mod event;
mod map;
#[cfg(has_cache_database)]
mod offline;
#[cfg(not(has_cache_database))]
#[path = "offline_none.rs"]
mod offline;
mod offline_update;
mod render;
mod runtime;
mod style;
#[cfg(all(feature = "testing", not(target_family = "wasm")))]
#[doc(hidden)]
pub mod testing;
#[cfg(target_family = "wasm")]
pub mod web;

/// The registrations that a runtime's maps, their renderers and their tile
/// workers share: the expression functions, the layer types, the source
/// types and the projections.
pub mod registry {
    pub use mln_builtins::register_builtins;
    pub use mln_engine::{Registry, RegistryBuilder};
    pub use mln_style::crs::{Crs, CrsBounds, CrsConverter, CrsLatLng, CrsPoint, DistanceMetric, TileMatrixSet};
    pub use mln_style::expression::Functions;
    pub use mln_style::expression::functions::RegisterError;
}

/// The `tracing` targets of this crate's events. Each names the event that
/// `mln_c` reports it under (`mln_c::logging`).
mod log_target {
    pub(crate) const GENERAL: &str = "mln_runtime::general";
    pub(crate) const CRASH: &str = "mln_runtime::crash";
    pub(crate) const RENDER: &str = "mln_runtime::render";
}

pub use completion::Reply;
pub use event::{EventHandler, EventMask, EventSource, EventType, RuntimeEvent, RuntimeEventKind};
pub use map::{Applied, CameraQuery, CommandGroup, Map, MapId, MapOptions, MapSettings};
pub use mln_engine::camera::{
    AxisElasticity, BearingLimit, CameraElasticity, CameraFitArea, CameraFitOptions, CameraFitUpdate, CameraProjection,
    ClipDepthRange, FrameTransform, GlobePanMode, LogicalExtent, NorthDirection, PaddingKeep, PitchLimit, Pole, Spring,
    TileOptions, ViewConverter, ViewportOptions,
};
pub use mln_engine::map::{FeatureState, FeatureStateSelector, MapSnapshot};
pub use mln_engine::query::{RenderedQueryOptions, SourceQueryOptions};
pub use mln_engine::resources::{CacheDatabaseOperation, ResourceProvider, ResourceRequest, is_managed_http_header};
pub use mln_engine::storage::network_status::{
    NetworkController, NetworkGuard, NetworkMode, NetworkStatus, Status as NetworkReachability,
};
pub use mln_engine::{frame_pacer, network_mode, network_status, set_network_mode};
pub use mln_style::error::{Error, ErrorKind};
pub use offline::Offline;
pub use offline_update::OfflineRegionUpdate;
pub use render::{
    AcquiredFrame, Adapter, AttachOptions, BackendRef, BackendType, BorrowedRing, CanvasFormat, ConsumerSync,
    DemandMode, DemandOrigin, DepthStencilFormat, DepthStencilFormats, Device, DeviceOptions, DmaBufFormat,
    DmaBufPlane, Driver, DriverWork, ExportKind, ExportKinds, ExportPlan, ExportedImage, ExportedRing, FrameDemand,
    FrameDepth, FrameDisposition, FrameResult, FrameTexture, FrameTextureKind, FrameView, GlApi, GpuSync, LocalTarget,
    NativeTexture, PowerPreference, RenderSessionCapabilities, RenderSessionSnapshot, RenderSessionState, RenderTarget,
    RenderedQueryGeometry, ServiceOutcome, SharedFd, SharedHandle, Surface, SurfaceType, SyncKind, SyncKinds, SyncPlan,
    Wake,
};
pub use runtime::{Runtime, RuntimeOptions};
pub use style::{ImageSourceContent, LayerInfo, SourceOptions, VideoPlayback, VideoSourceUpdate};
