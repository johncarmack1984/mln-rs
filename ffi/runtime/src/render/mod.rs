//! Render sessions: the renderers that draw maps into their targets.

mod driver;
mod session;
mod target;
mod worker;

pub use driver::{DriverWork, ServiceOutcome};
pub use mln_engine::query::RenderedQueryGeometry;
pub use mln_engine::target::{
    BackendRef, DemandMode, DemandOrigin, FrameDemand, FrameDisposition, FrameResult, LocalTarget,
};
pub use session::{AcquiredFrame, FrameView, RenderSessionCapabilities, RenderSessionSnapshot, RenderSessionState};
pub(crate) use session::{CoreFinishGuard, CoreWorkGuard, SessionId, SessionShared, WorkId, attach};
pub use target::{
    Adapter, AttachOptions, BackendType, BorrowedRing, CanvasFormat, ConsumerSync, DepthStencilFormat,
    DepthStencilFormats, Device, DeviceOptions, DmaBufFormat, DmaBufPlane, Driver, ExportKind, ExportKinds, ExportPlan,
    ExportedImage, ExportedRing, FrameDepth, FrameTexture, FrameTextureKind, GlApi, GpuSync, NativeTexture,
    PowerPreference, RenderTarget, Surface, SurfaceType, SyncKind, SyncKinds, SyncPlan, Wake,
};
pub(crate) use worker::{CoreSession, SessionQueue, Turn, Worker, build_core, post_caller, run_core, run_core_in_task};
