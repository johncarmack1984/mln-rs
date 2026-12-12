//! What a render session renders into, and how it attaches.

use std::sync::Arc;

pub(crate) use mln_engine::target::DeviceLease;
#[cfg(target_family = "wasm")]
use mln_engine::target::WebSurface;
pub use mln_engine::target::{
    Adapter, BackendType, BorrowedRing, CanvasFormat, ConsumerSync, DepthStencilFormat, DepthStencilFormats, Device,
    DeviceOptions, DmaBufFormat, DmaBufPlane, ExportKind, ExportKinds, ExportPlan, ExportedImage, ExportedRing,
    FrameDepth, FrameTexture, FrameTextureKind, GlApi, GpuSync, NativeTexture, PowerPreference, Surface, SurfaceType,
    SyncKind, SyncKinds, SyncPlan,
};
#[cfg(target_family = "wasm")]
use mln_gfx::Window;
use mln_style::error::Error;
use mln_style::size::Size;

/// A callback that tells the host about something it should act on, such as
/// frame results to drain. It runs on a library thread and must not block.
pub type Wake = Arc<dyn Fn() + Send + Sync>;

/// A host wake may panic without interrupting the other deliveries in the turn.
pub(crate) fn run_wake(wake: Wake) {
    let _ = mln_engine::exec::panic::catch(|| wake());
    let _ = mln_engine::exec::panic::catch(move || drop(wake));
}

/// The thread that runs a render session's graphics work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Driver {
    /// The runtime's thread.
    #[default]
    CoreWorker,
    /// The host's graphics thread, which runs the work through the session's
    /// [`DriverWork`](crate::DriverWork).
    CallerThread,
}

/// How a session attaches to its map.
#[derive(Clone, Default)]
pub struct AttachOptions {
    pub driver: Driver,
    /// Runs when frame results wait for
    /// [`drain_frame_results`](crate::Map::drain_frame_results),
    /// and not again until a drain takes them.
    pub frame_wake: Option<Wake>,
    /// Runs when the map has something new to draw, and not again until the
    /// host demands a frame, or while the map has no target. A map
    /// without one can have a frame pacer demand its frames instead
    /// ([`Map::set_frame_pacer`](crate::Map::set_frame_pacer)).
    pub redraw_wake: Option<Wake>,
    /// Runs when a [`Driver::CallerThread`] session has work for
    /// [`DriverWork::service`](crate::DriverWork::service), and not again
    /// until a service starts.
    pub driver_work_wake: Option<Wake>,
    /// The kinds of sync that the host can wait for before it reads a
    /// borrowed ring's frame. The session picks the one of them that its
    /// target supports and that waits least: see [`SyncKinds::pick`].
    pub producer_sync_kinds: SyncKinds,
}

impl std::fmt::Debug for AttachOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttachOptions")
            .field("driver", &self.driver)
            .field("frame_wake", &self.frame_wake.is_some())
            .field("redraw_wake", &self.redraw_wake.is_some())
            .field("driver_work_wake", &self.driver_work_wake.is_some())
            .field("producer_sync_kinds", &self.producer_sync_kinds)
            .finish()
    }
}

/// What a render session renders into. The session builds it into the
/// backend's objects on the thread that renders, on `device`, or on a device
/// that [`Device::new`] makes when that is `None`. The device's backend is
/// the session's.
#[derive(Debug)]
pub enum RenderTarget {
    /// An image of `size` logical pixels, rendered at the map's pixel ratio,
    /// whose pixels [`read_texture`](crate::Map::read_texture)
    /// reads.
    Offscreen { size: Size, device: Option<Device> },
    /// A surface of `size` logical pixels, rendered at the map's pixel ratio,
    /// that shows each frame that the session renders. Without a device, a
    /// window renders on the platform's native backend where that takes
    /// windows, and on WebGPU otherwise (on Apple's platforms, whose Metal
    /// takes a layer); a Metal layer renders on Metal.
    ///
    /// A frame finishes as
    /// [`TargetNotReady`](crate::FrameDisposition::TargetNotReady) while the
    /// surface can't show it: while a window is minimized or has no client
    /// area, or the surface has an empty extent or gives no image for it.
    ///
    /// [`release_target`](crate::Map::release_target) lets go of
    /// the surface, and [`set_surface`](crate::Map::set_surface)
    /// gives the map another one.
    Surface { size: Size, surface: Surface, device: Option<Device> },
    /// A ring of the host's textures of `size` logical pixels, on `device`,
    /// whose backend is the ring's. Each frame goes to the host, which
    /// takes it with [`acquire_frame`](crate::Map::acquire_frame)
    /// and gives it back once it has read it. The ring's textures set the
    /// size in pixels, and [`set_ring`](crate::Map::set_ring)
    /// gives the map new ones.
    Borrowed { size: Size, ring: BorrowedRing, device: Device },
    /// A ring of images of `size` logical pixels, rendered at the map's
    /// pixel ratio, that the map allocates on `device` and shares with
    /// the host in a kind of `ring.kinds`: the first, by
    /// [`ExportKind::BY_PREFERENCE`], that the device exports. Without a
    /// device, the map renders on the first of [`Device::new`]'s
    /// backends whose device exports one. Each frame goes to the host, which
    /// takes it with [`acquire_frame`](crate::Map::acquire_frame)
    /// and gives it back once it has read it.
    /// [`resize`](crate::Map::resize) gives the ring images of a
    /// new size, and the frames that the host holds keep theirs.
    Exported { size: Size, ring: ExportedRing, device: Option<Device> },
}

impl RenderTarget {
    /// Validates and plans this FFI render target using `mln_engine`'s shared
    /// [`TargetPlan`](mln_engine::target::TargetPlan).
    pub(crate) fn plan(self, producer_sync_kinds: SyncKinds) -> Result<mln_engine::target::TargetPlan<Surface>, Error> {
        let target = match self {
            RenderTarget::Offscreen { size, device } => mln_engine::MapTarget::Offscreen { size, device },
            RenderTarget::Surface { size, surface, device } => mln_engine::MapTarget::Surface { size, surface, device },
            RenderTarget::Borrowed { size, ring, device } => {
                mln_engine::MapTarget::Borrowed { size, ring, device, producer_sync_kinds }
            }
            RenderTarget::Exported { size, ring, device } => {
                mln_engine::MapTarget::Exported { size, ring, device, producer_sync_kinds }
            }
        };
        target.plan()
    }
}

/// A surface on its way to the worker of a session, which takes it on the
/// session's thread.
///
/// In the browser, a canvas waits on the instance's thread, in the
/// session's side there (`crate::web`), and the surface carries its key.
#[cfg(not(target_family = "wasm"))]
pub(crate) struct SentSurface(Surface);

/// A surface on its way to the worker of a session, which takes it on the
/// session's thread.
///
/// In the browser, a canvas waits on the instance's thread, in the
/// session's side there (`crate::web`), and the surface carries its key.
#[cfg(target_family = "wasm")]
pub(crate) enum SentSurface {
    Window(Arc<dyn Window>),
    WebCanvas { canvas: crate::web::HandedCanvas, format: Option<CanvasFormat> },
}

impl SentSurface {
    /// `surface`, on its way to the worker of a session.
    pub(crate) fn new(surface: Surface) -> SentSurface {
        #[cfg(not(target_family = "wasm"))]
        {
            SentSurface(surface)
        }
        #[cfg(target_family = "wasm")]
        match surface.into_web_surface() {
            WebSurface::Window(window) => SentSurface::Window(window),
            WebSurface::WebCanvas { canvas, format } => {
                SentSurface::WebCanvas { canvas: crate::web::hand_canvas(canvas), format }
            }
        }
    }

    /// The surface, on the session's thread. In the browser, fails with
    /// [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) when its canvas no
    /// longer waits there.
    #[cfg_attr(
        not(target_family = "wasm"),
        expect(clippy::unnecessary_wraps, reason = "only the browser's canvases wait for their session's thread")
    )]
    pub(crate) fn receive(self) -> Result<Surface, Error> {
        #[cfg(not(target_family = "wasm"))]
        {
            Ok(self.0)
        }
        #[cfg(target_family = "wasm")]
        match self {
            SentSurface::Window(window) => Ok(Surface::from_web_surface(WebSurface::Window(window))),
            SentSurface::WebCanvas { canvas, format } => {
                let canvas = canvas.take().ok_or_else(|| Error::invalid_state("the surface's canvas is gone"))?;
                Ok(Surface::from_web_surface(WebSurface::WebCanvas { canvas, format }))
            }
        }
    }

    /// In the browser, whether a session without a device presents to the
    /// surface with WebGPU.
    #[cfg(target_family = "wasm")]
    pub(crate) fn presents_with_web_gpu(&self) -> bool {
        matches!(self, SentSurface::WebCanvas { .. }) && cfg!(feature = "webgpu")
    }

    /// In the browser, the canvas of a canvas surface.
    #[cfg(all(target_family = "wasm", feature = "gl"))]
    pub(crate) fn canvas(&self) -> Option<wasm_bindgen::JsValue> {
        match self {
            SentSurface::WebCanvas { canvas, .. } => canvas.get(),
            SentSurface::Window(_) => None,
        }
    }
}
