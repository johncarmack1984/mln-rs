//! Render-target planning, renderer installation and still-image reporting.

use std::sync::Arc;

use mln_style::error::Error;
use mln_style::size::Size;

use super::device::{
    BorrowedRing, Device, DeviceLease, ExportKind, ExportPlan, ExportedRing, Surface, SurfaceOverlay, SurfaceType,
    SyncKind, SyncKinds, SyncPlan,
};
use super::local::LocalTarget;
use crate::camera::LogicalExtent;
use crate::exec::event_queue::Waker;
use crate::exec::pool::Pool;
use crate::text::GlyphCache;
use crate::text::font_face_engine::FontFaceEngine;
use crate::text::local_fonts::LocalGlyphs;
use crate::{Registry, Renderer, RendererEvent, RendererEvents};

/// Converts logical `size` at `scale_factor` to physical pixels.
pub fn physical_size(size: Size, scale_factor: f64) -> Result<Size, Error> {
    if size.is_empty() {
        return Err(Error::invalid_argument("logical size dimensions must be positive"));
    }
    crate::map::validate_scale_factor(scale_factor)?;
    LogicalExtent::new(size, scale_factor)
        .physical_size()
        .ok_or_else(|| Error::invalid_argument("scaled extent dimensions are too large"))
}

/// What a [`crate::Map`] renders into when attached via [`crate::Map::set_target`].
#[derive(Debug)]
pub enum MapTarget {
    /// An offscreen target of `size` logical pixels, rendered at the map's
    /// scale factor, whose pixels [`crate::Map::read_pixels`] reads back.
    Offscreen { size: Size, device: Option<Device> },
    /// A surface of `size` logical pixels, rendered at the map's scale factor,
    /// presenting each rendered frame.
    Surface { size: Size, surface: Surface, device: Option<Device> },
    /// A ring of the host's textures of `size` logical pixels, on `device`,
    /// whose backend is the ring's. Each rendered frame goes to the host via
    /// [`crate::Map::acquire_frame`], which returns it with
    /// [`crate::Map::release_frame`] or [`crate::Map::discard_frame`].
    ///
    /// The ring's textures determine the physical pixel size. Call
    /// [`crate::Map::set_ring`] to supply new textures (for example on resize)
    /// while keeping the renderer, tiles, and map state.
    ///
    /// `producer_sync_kinds` lists the sync kinds the host can wait for before
    /// reading a frame ([`SyncKinds::NONE`] selects [`SyncKind::CpuComplete`]
    /// where supported, or [`SyncKind::QueueOrder`] otherwise: see
    /// [`SyncKinds::pick`]).
    Borrowed { size: Size, ring: BorrowedRing, device: Device, producer_sync_kinds: SyncKinds },
    /// A ring of images of `size` logical pixels, rendered at the map's scale
    /// factor, that the map allocates on `device` (or the first backend whose
    /// device exports one of `ring.kinds` when `device` is `None`) and shares
    /// with the host in a kind of `ring.kinds`.
    ///
    /// Each rendered frame goes to the host via [`crate::Map::acquire_frame`].
    /// [`crate::Map::resize`] reallocates the ring at the new size while any
    /// frames the host still holds keep their previous images until released.
    ///
    /// `producer_sync_kinds` lists the sync kinds the host can wait for before
    /// reading a frame ([`SyncKinds::NONE`] selects [`SyncKind::CpuComplete`]
    /// where supported, or [`SyncKind::QueueOrder`] otherwise: see
    /// [`SyncKinds::pick`]).
    Exported { size: Size, ring: ExportedRing, device: Option<Device>, producer_sync_kinds: SyncKinds },
}

/// Negotiated configuration of an attached borrowed or exported texture ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RingPlan {
    /// Number of texture slots in the ring.
    pub depth: usize,
    /// Producer sync kind attached to each frame returned by
    /// [`crate::Map::acquire_frame`].
    pub producer: SyncKind,
    /// Consumer sync kinds accepted by [`crate::Map::release_frame`].
    pub consumer: SyncKinds,
    /// Export mechanism chosen for an exported ring, or `None` for a borrowed
    /// ring.
    pub export_kind: Option<ExportKind>,
}

/// Capabilities fixed when a target is attached, available even off its graphics thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum TargetKind {
    Offscreen,
    Surface,
    Ring(RingPlan),
}

/// An operation on an existing attachment. A restore may reuse the negotiated export plan.
#[doc(hidden)]
pub enum TargetChange<'a> {
    Resize,
    Surface(Result<(), Error>),
    Borrowed { depth: usize, pixels: mln_gfx::Size },
    Exported(Option<&'a ExportedRing>),
    Release,
}

impl TargetChange<'_> {
    /// Inspect the host window before locking session state. Report its
    /// error only after checking that the attachment accepts a surface.
    #[must_use]
    pub fn surface(surface: &Surface) -> Self {
        Self::Surface(
            surface.surface_type().map_or(Ok(()), SurfaceType::check_available).and_then(|()| surface.check_area()),
        )
    }

    #[must_use]
    pub fn borrowed(ring: &BorrowedRing) -> Self {
        Self::Borrowed { depth: ring.depth(), pixels: ring.physical_size() }
    }
}

impl TargetKind {
    #[must_use]
    pub fn ring(self) -> Option<RingPlan> {
        match self {
            Self::Ring(plan) => Some(plan),
            _ => None,
        }
    }

    pub fn check_readback(self) -> Result<(), Error> {
        if self != Self::Offscreen {
            return Err(Error::unsupported("only an offscreen target can read its frames back"));
        }
        Ok(())
    }

    /// Check before resizing the map or queuing GPU work. Only resizing an
    /// exported ring can preserve images still held by the host.
    pub fn check(self, change: TargetChange<'_>, acquired: bool) -> Result<(), Error> {
        use TargetChange::{Borrowed, Exported, Release, Resize, Surface};
        match (self, change) {
            (Self::Ring(RingPlan { export_kind: None, .. }), Resize) => {
                return Err(Error::unsupported("a borrowed ring is sized by its owner: give it new textures instead"));
            }
            (_, Resize) | (Self::Surface, Release) => return Ok(()),
            (Self::Surface, Surface(area)) => return area,
            (Self::Offscreen, _) => return Err(Error::unsupported("an offscreen session keeps its target")),
            (Self::Ring(plan), Borrowed { depth, pixels }) if plan.export_kind.is_none() => {
                if depth != plan.depth {
                    return Err(Error::invalid_argument("replacement ring depth must match the attached ring depth"));
                }
                if pixels.is_empty() {
                    return Err(Error::invalid_argument("a borrowed ring needs textures of a size"));
                }
            }
            (Self::Ring(RingPlan { export_kind: Some(kind), depth, .. }), Exported(request)) => {
                if request.is_some_and(|ring| ring.depth != depth || !ring.kinds.contains(kind)) {
                    return Err(Error::invalid_argument(
                        "an exported ring takes the depth and kinds that it attached with",
                    ));
                }
            }
            (Self::Ring(_), Release) => {}
            (_, Surface(_)) => return Err(Error::unsupported("a texture ring takes no native surface")),
            (_, Borrowed { .. }) => {
                return Err(Error::unsupported("only a borrowed ring takes a caller-owned texture"));
            }
            (_, Exported(_)) => {
                return Err(Error::unsupported("only an exported ring target restores exported images"));
            }
        }
        if acquired {
            return Err(Error::invalid_state(
                "release or discard every acquired frame before replacing or releasing the ring",
            ));
        }
        Ok(())
    }
}

enum PlannedKind<S> {
    Offscreen(Option<Device>),
    Surface { surface: S, device: Option<Device> },
    Borrowed { ring: BorrowedRing, device: Device, producer: SyncKind },
    Exported { ring: ExportedRing, device: Device, kind: ExportKind, producer: SyncKind },
}

/// Validated render target ready to build into a [`LocalTarget`].
///
/// Parameterized by the surface transport `S` so callers can wrap `!Send`
/// browser canvases across queue boundaries before building.
#[doc(hidden)]
pub struct TargetPlan<S = Surface> {
    size: Size,
    ring: Option<RingPlan>,
    kind: PlannedKind<S>,
}

impl MapTarget {
    /// Validates the target's size, surface, ring, sync kinds, and device.
    #[doc(hidden)]
    pub fn plan(self) -> Result<TargetPlan<Surface>, Error> {
        match self {
            MapTarget::Offscreen { size, device } => {
                if size.is_empty() {
                    return Err(Error::invalid_argument("logical size dimensions must be positive"));
                }
                Ok(TargetPlan { size, ring: None, kind: PlannedKind::Offscreen(device) })
            }
            MapTarget::Surface { size, surface, device } => {
                if let Some(kind) = surface.surface_type() {
                    kind.check_device(device.as_ref())?;
                }
                if let Some(backend) = surface.host_backend()
                    && !device
                        .as_ref()
                        .is_some_and(|device| device.presents_to_host_surfaces() && device.backend() == backend)
                {
                    return Err(Error::unsupported(
                        "only a device of the surface's instance or share group presents to it",
                    ));
                }
                if device.is_none() && !surface.needs_no_device() {
                    return Err(Error::invalid_argument("a surface that the host made needs the host's device"));
                }
                surface.check_area()?;
                surface.check_pixel_format(device.as_ref())?;
                if size.is_empty() {
                    return Err(Error::invalid_argument("logical size dimensions must be positive"));
                }
                Ok(TargetPlan { size, ring: None, kind: PlannedKind::Surface { surface, device } })
            }
            MapTarget::Borrowed { size, ring, device, producer_sync_kinds } => {
                TargetPlan::borrowed(size, ring, device, producer_sync_kinds)
            }
            MapTarget::Exported { size, ring, device, producer_sync_kinds } => {
                TargetPlan::exported(size, ring, device, producer_sync_kinds)
            }
        }
    }
}

impl TargetPlan<Surface> {
    /// Validates and plans a borrowed texture ring target.
    pub fn borrowed(
        size: Size,
        ring: BorrowedRing,
        device: Device,
        producer_sync_kinds: SyncKinds,
    ) -> Result<Self, Error> {
        if !ring.takes_depth_on(&device) {
            return Err(Error::unsupported("the device draws no depth into textures of the ring's depth format"));
        }
        let SyncPlan { producer, consumer } = device.borrowed_sync_kinds(&ring)?;
        let picked = producer_sync_kinds
            .pick(producer)
            .ok_or_else(|| Error::unsupported("render target supports none of the requested producer sync kinds"))?;
        if ring.depth() == 0 || ring.physical_size().is_empty() {
            return Err(Error::invalid_argument("a borrowed ring needs textures of a size"));
        }
        if size.is_empty() {
            return Err(Error::invalid_argument("logical size dimensions must be positive"));
        }
        let ring_plan = RingPlan { depth: ring.depth(), producer: picked, consumer, export_kind: None };
        Ok(TargetPlan { size, ring: Some(ring_plan), kind: PlannedKind::Borrowed { ring, device, producer: picked } })
    }

    /// Validates and plans an exported texture ring target.
    pub fn exported(
        size: Size,
        ring: ExportedRing,
        device: Option<Device>,
        producer_sync_kinds: SyncKinds,
    ) -> Result<Self, Error> {
        if ring.depth == 0 {
            return Err(Error::invalid_argument("an exported ring needs at least one image"));
        }
        if ring.kinds.is_empty() {
            return Err(Error::invalid_argument("an exported ring needs a kind of image to share"));
        }
        if size.is_empty() {
            return Err(Error::invalid_argument("logical size dimensions must be positive"));
        }
        let device = match device {
            Some(device) => device,
            None => Device::for_exported_ring(&ring)?,
        };
        let ExportPlan { kind: export_kind, sync: SyncPlan { producer, consumer } } = device.export_plan(&ring)?;
        let picked = producer_sync_kinds
            .pick(producer)
            .ok_or_else(|| Error::unsupported("render target supports none of the requested producer sync kinds"))?;
        let ring_plan = RingPlan { depth: ring.depth, producer: picked, consumer, export_kind: Some(export_kind) };
        Ok(TargetPlan {
            size,
            ring: Some(ring_plan),
            kind: PlannedKind::Exported { ring, device, kind: export_kind, producer: picked },
        })
    }
}

impl<S> TargetPlan<S> {
    #[must_use]
    pub fn kind(&self) -> TargetKind {
        match self.ring {
            Some(plan) => TargetKind::Ring(plan),
            None if self.is_presenting() => TargetKind::Surface,
            None => TargetKind::Offscreen,
        }
    }

    /// Logical size of the planned target.
    #[must_use]
    pub fn size(&self) -> Size {
        self.size
    }

    /// Whether the planned target presents to a surface.
    #[must_use]
    pub fn is_presenting(&self) -> bool {
        matches!(self.kind, PlannedKind::Surface { .. })
    }

    /// Negotiated ring plan for borrowed and exported rings.
    #[must_use]
    pub fn ring(&self) -> Option<&RingPlan> {
        self.ring.as_ref()
    }

    /// Borrowed ring handle, if this is a borrowed-ring target.
    #[must_use]
    pub fn borrowed_ring(&self) -> Option<&BorrowedRing> {
        match &self.kind {
            PlannedKind::Borrowed { ring, .. } => Some(ring),
            _ => None,
        }
    }

    /// Converts the planned surface using `f`.
    pub fn map_surface<U>(self, f: impl FnOnce(S) -> U) -> TargetPlan<U> {
        let kind = match self.kind {
            PlannedKind::Offscreen(device) => PlannedKind::Offscreen(device),
            PlannedKind::Surface { surface, device } => PlannedKind::Surface { surface: f(surface), device },
            PlannedKind::Borrowed { ring, device, producer } => PlannedKind::Borrowed { ring, device, producer },
            PlannedKind::Exported { ring, device, kind, producer } => {
                PlannedKind::Exported { ring, device, kind, producer }
            }
        };
        TargetPlan { size: self.size, ring: self.ring, kind }
    }

    /// Fallibly converts the planned surface using `f`.
    pub fn try_map_surface<U>(self, f: impl FnOnce(S) -> Result<U, Error>) -> Result<TargetPlan<U>, Error> {
        let kind = match self.kind {
            PlannedKind::Offscreen(device) => PlannedKind::Offscreen(device),
            PlannedKind::Surface { surface, device } => PlannedKind::Surface { surface: f(surface)?, device },
            PlannedKind::Borrowed { ring, device, producer } => PlannedKind::Borrowed { ring, device, producer },
            PlannedKind::Exported { ring, device, kind, producer } => {
                PlannedKind::Exported { ring, device, kind, producer }
            }
        };
        Ok(TargetPlan { size: self.size, ring: self.ring, kind })
    }

    /// Wraps any host device in a revocable [`DeviceLease`].
    #[must_use]
    pub fn lease_devices(self) -> (Self, DeviceLease) {
        #[cfg(not(has_any_backend))]
        {
            (self, DeviceLease::default())
        }
        #[cfg(has_any_backend)]
        {
            let lease_some = |device: Option<Device>| match device.map(Device::lease) {
                Some((device, lease)) => (Some(device), lease),
                None => (None, DeviceLease::default()),
            };
            let (kind, lease) = match self.kind {
                PlannedKind::Offscreen(device) => {
                    let (device, lease) = lease_some(device);
                    (PlannedKind::Offscreen(device), lease)
                }
                PlannedKind::Surface { surface, device } => {
                    let (device, lease) = lease_some(device);
                    (PlannedKind::Surface { surface, device }, lease)
                }
                PlannedKind::Borrowed { ring, device, producer } => {
                    let (device, lease) = device.lease();
                    (PlannedKind::Borrowed { ring, device, producer }, lease)
                }
                PlannedKind::Exported { ring, device, kind, producer } => {
                    let (device, lease) = device.lease();
                    (PlannedKind::Exported { ring, device, kind, producer }, lease)
                }
            };
            (TargetPlan { size: self.size, ring: self.ring, kind }, lease)
        }
    }

    /// On `wasm32`, whether building this plan needs an asynchronously
    /// requested browser WebGPU device.
    #[cfg(target_family = "wasm")]
    #[must_use]
    pub fn needs_web_gpu_device(&self, surface_uses_web_gpu: impl FnOnce(&S) -> bool) -> bool {
        match &self.kind {
            PlannedKind::Offscreen(None) => cfg!(feature = "webgpu"),
            PlannedKind::Surface { device: None, surface } => surface_uses_web_gpu(surface),
            _ => false,
        }
    }

    /// In the browser, a promise that resolves once the browser restores the
    /// lost WebGL2 context of the canvas that this plan presents to with a
    /// context of the library's, which building the plan waits for: `None`
    /// when there is nothing to wait for. `canvas_of` gives a surface's
    /// canvas.
    #[cfg(has_webgl)]
    #[must_use]
    pub fn web_gl_context_restored(
        &self,
        canvas_of: impl FnOnce(&S) -> Option<wasm_bindgen::JsValue>,
    ) -> Option<js_sys::Promise> {
        let PlannedKind::Surface { surface, device } = &self.kind else { return None };
        let library_context = match device {
            None => !cfg!(feature = "webgpu"),
            Some(Device::WebGl { wrapped: None, .. }) => true,
            Some(_) => false,
        };
        if !library_context {
            return None;
        }
        mln_gl::canvas_target::context_restored(&canvas_of(surface)?)
    }

    /// On `wasm32` with WebGPU enabled, installs a browser WebGPU device into
    /// a plan that requested one.
    #[cfg(has_wasm_webgpu)]
    pub fn set_web_gpu_device(&mut self, device: Device) {
        match &mut self.kind {
            PlannedKind::Offscreen(slot @ None) | PlannedKind::Surface { device: slot @ None, .. } => {
                *slot = Some(device);
            }
            _ => {}
        }
    }
}

impl TargetPlan<Surface> {
    /// On `wasm32`, asynchronously acquires a WebGPU device when needed, and
    /// waits for the browser to restore the lost WebGL2 context of the
    /// canvas that the plan presents to.
    #[cfg(target_family = "wasm")]
    #[cfg_attr(
        not(any(has_wasm_webgpu, has_webgl)),
        expect(
            clippy::unused_async,
            clippy::unused_async_trait_impl,
            reason = "awaits the browser's WebGPU device or WebGL2 context when either is enabled"
        )
    )]
    pub async fn prepare_web_gpu(&mut self) -> Result<(), Error> {
        #[cfg(has_wasm_webgpu)]
        if self.needs_web_gpu_device(Surface::presents_with_web_gpu) {
            let device = Device::request_web_gpu().await?;
            self.set_web_gpu_device(device);
        }
        #[cfg(has_webgl)]
        if let Some(restored) = self.web_gl_context_restored(Surface::canvas) {
            let _ = crate::web::promise_future(&restored).await;
        }
        Ok(())
    }

    /// On `wasm32`, runs the same preparation as [`prepare_web_gpu`](Self::prepare_web_gpu)
    /// without Rust futures, passing the ready plan to `on_ready`.
    #[cfg(target_family = "wasm")]
    #[doc(hidden)]
    pub fn start_prepare(self, on_ready: impl FnOnce(Result<Self, Error>) + 'static) {
        self.start_prepare_boxed(Box::new(on_ready));
    }

    #[cfg(target_family = "wasm")]
    fn start_prepare_boxed(self, on_ready: Box<dyn FnOnce(Result<Self, Error>)>) {
        #[cfg(has_wasm_webgpu)]
        if self.needs_web_gpu_device(Surface::presents_with_web_gpu) {
            let mut this = self;
            let promise = Device::request_web_gpu_promise();
            crate::web::settle_promise(&promise, move |outcome| match Device::web_gpu_from_request_result(outcome) {
                Ok(device) => {
                    this.set_web_gpu_device(device);
                    this.finish_web_gl_prepare(on_ready);
                }
                Err(error) => on_ready(Err(error)),
            });
            return;
        }
        self.finish_web_gl_prepare(on_ready);
    }

    #[cfg(target_family = "wasm")]
    fn finish_web_gl_prepare(self, on_ready: Box<dyn FnOnce(Result<Self, Error>)>) {
        #[cfg(has_webgl)]
        if let Some(restored) = self.web_gl_context_restored(Surface::canvas) {
            crate::web::settle_promise(&restored, move |_| {
                on_ready(Ok(self));
            });
            return;
        }
        on_ready(Ok(self));
    }

    /// Builds the thread-local GPU target for this plan at `physical` pixels.
    pub fn build(self, physical: Size, overlay: Option<SurfaceOverlay>) -> Result<LocalTarget, Error> {
        match self.kind {
            PlannedKind::Offscreen(device) => LocalTarget::offscreen(device, physical),
            PlannedKind::Surface { surface, device } => LocalTarget::surface(surface, overlay, device, physical),
            PlannedKind::Borrowed { ring, device, producer } => LocalTarget::borrowed(device, ring, producer),
            PlannedKind::Exported { ring, device, kind, producer } => {
                LocalTarget::exported(device, &ring, kind, physical, producer)
            }
        }
    }
}

/// Dependencies needed to construct a [`Renderer`] on a [`LocalTarget`].
#[doc(hidden)]
#[derive(Clone)]
pub struct RendererFactory {
    pub(crate) glyph_cache: Arc<GlyphCache>,
    pub(crate) font_face_engine: Arc<dyn FontFaceEngine>,
    pub(crate) registry: Arc<Registry>,
    pub(crate) local_glyphs: LocalGlyphs,
    pub(crate) text_language: Option<Arc<str>>,
    pub(crate) pool: Pool,
    pub(crate) tile_worker_instances: usize,
    #[cfg(target_family = "wasm")]
    pub(crate) web_plugins: crate::web::tile_workers::WebPluginsHandle,
}

impl RendererFactory {
    /// Returns a clone of this factory using `local_glyphs`.
    #[must_use]
    pub fn with_local_glyphs(&self, local_glyphs: LocalGlyphs) -> Self {
        RendererFactory { local_glyphs, ..self.clone() }
    }

    /// Returns a clone of this factory shaping text in `text_language`.
    #[must_use]
    pub fn with_text_language(&self, text_language: Option<Arc<str>>) -> Self {
        RendererFactory { text_language, ..self.clone() }
    }

    /// The factory's shared [`Registry`].
    #[must_use]
    pub fn registry(&self) -> &Arc<Registry> {
        &self.registry
    }

    /// The factory's shared background [`Pool`].
    #[must_use]
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Installs a [`Renderer`] onto `local` if none is installed yet.
    pub fn install(
        &self,
        local: &mut LocalTarget,
        pixel_ratio: f32,
        tile_cache_enabled: bool,
        waker: &Waker,
        event_queue: Option<&RendererEvents>,
    ) {
        local.renderer_or(|gpu| {
            let mut renderer = Renderer::with_fonts(
                gpu,
                pixel_ratio,
                self.local_glyphs.clone(),
                Arc::clone(&self.glyph_cache),
                Arc::clone(&self.font_face_engine),
                Arc::clone(&self.registry),
                Arc::clone(waker),
                &self.pool,
            );
            renderer.set_tile_cache_enabled(tile_cache_enabled);
            renderer.set_text_language(self.text_language.as_deref());
            if let Some(events) = event_queue {
                renderer.set_event_queue(Some(events.clone()));
            } else {
                renderer.set_event_buffering(true);
            }
            set_tile_workers(
                &mut renderer,
                &self.registry,
                #[cfg(target_family = "wasm")]
                &self.web_plugins,
                self.tile_worker_instances,
            );
            renderer
        });
    }
}

fn set_tile_workers(
    renderer: &mut Renderer,
    registry: &Arc<Registry>,
    #[cfg(target_family = "wasm")] web_plugins: &crate::web::tile_workers::WebPluginsHandle,
    instances: usize,
) {
    #[cfg(target_family = "wasm")]
    {
        let _ = instances;
        if let Some(workers) = crate::web::tile_workers(registry, web_plugins) {
            renderer.set_tile_workers(workers);
        }
    }
    #[cfg(not(target_family = "wasm"))]
    if instances > 0 {
        use crate::worker::worker_codec::{RemoteWorkers, ThreadWorkerInstances};
        let layout = Arc::clone(registry);
        renderer.set_tile_workers(RemoteWorkers::new(Arc::clone(registry), move |replies| {
            Box::new(ThreadWorkerInstances::new(instances, layout, &replies))
        }));
    }
}

/// How a frame drawn against a pending still image ended.
#[derive(Clone, Copy, Debug)]
pub(super) enum StillOutcome {
    /// The frame went through its handoff and may complete the still image.
    Handed,
    /// The frame was drawn for a host demand rather than the still image.
    ForDemand,
    /// A presenting surface dropped the frame.
    Dropped,
}

/// Clears `still_image` on frame-finished reports that must not
/// complete a pending still image: frames drawn for a host demand, or frames
/// dropped by a surface without an error.
pub(super) fn disown_still(events: &mut [RendererEvent], outcome: StillOutcome) {
    if matches!(outcome, StillOutcome::Handed) {
        return;
    }
    for event in events {
        if let RendererEvent::RenderFrameFinished { still_image, error, .. } = event
            && (matches!(outcome, StillOutcome::ForDemand) || error.is_none())
        {
            *still_image = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mln_style::error::Error;

    use super::{StillOutcome, disown_still};
    use crate::{RenderMode, RendererEvent, Repaint, StillImageId, UpdateId};

    fn still() -> StillImageId {
        StillImageId::new(NonZeroU64::new(7).expect("7 isn't 0"))
    }

    fn still_ended(failed: bool, outcome: StillOutcome) -> Option<StillImageId> {
        let mut events = [RendererEvent::RenderFrameFinished {
            mode: RenderMode::Full,
            repaint: Repaint::Idle,
            placement_changed: false,
            still_image: Some(still()),
            update_id: UpdateId::default(),
            stats: Arc::default(),
            error: failed.then(|| Error::failed("the device was reset")),
        }];
        disown_still(&mut events, outcome);
        let [RendererEvent::RenderFrameFinished { still_image, .. }] = events else { unreachable!() };
        still_image
    }

    #[test]
    fn a_frame_ends_its_still_when_handed_over_or_failed_but_not_for_a_demand() {
        for (failed, outcome, ended) in [
            (false, StillOutcome::Handed, true),
            (true, StillOutcome::Handed, true),
            (true, StillOutcome::Dropped, true),
            (false, StillOutcome::Dropped, false),
            (false, StillOutcome::ForDemand, false),
            (true, StillOutcome::ForDemand, false),
        ] {
            assert_eq!(ended.then(still), still_ended(failed, outcome), "failed {failed}, {outcome:?}");
        }
    }
}
