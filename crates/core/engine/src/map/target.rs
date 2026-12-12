//! GPU render target attachment, frame driving, and renderer queries on
//! [`Map`].

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use mln_style::bitmap::PremultipliedImage;
use mln_style::error::Error;
use mln_style::feature::PropertyMap;
use mln_style::size::Size;
use mln_style::time::Instant;

#[cfg(feature = "bench")]
use crate::Renderer;
#[cfg(feature = "bench")]
use crate::RenderingStats;
use crate::camera::LogicalExtent;
use crate::exec::event_queue::Waker;
use crate::map::Map;
use crate::map::map::MAX_GROUND_MOVES_PER_STILL;
use crate::map::options::MapMode;
use crate::query::{FeatureExtensionValue, RenderedQueryGeometry, RenderedQueryOptions, SourceQueryOptions};
pub use crate::target::MapTarget;
use crate::target::{
    AcquiredFrame, BackendRef, BorrowedRing, ConsumerSync, DemandMode, DemandOrigin, Device, DiscardFrameError,
    FrameDisposition, FrameResult, GpuSync, ReleaseFrameError, RendererFactory, ResizeOutcome, RingPick, RingPlan,
    RingState, SetRingOutcome, SlotReleaseOutcome, Surface, SurfaceOverlay, TargetPlan, TargetSession, physical_size,
};
use crate::text::local_fonts::LocalGlyphs;
use crate::tile::feature::Feature;
use crate::{RendererEvent, log_target};

fn next_ring_id() -> u64 {
    static NEXT_RING_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_RING_ID.fetch_add(1, Ordering::Relaxed)
}

/// Ring slot state owned by [`Map`] alongside its [`TargetSession`].
pub(super) struct AttachedRing {
    pub(super) id: u64,
    plan: RingPlan,
    pub(super) state: RingState,
}

/// GPU target session and ring state currently attached to a [`Map`].
pub(super) struct AttachedTarget {
    pub(super) session: TargetSession,
    pub(super) ring: Option<AttachedRing>,
}

impl Map {
    // MARK: - Target lifecycle

    /// Attaches a GPU render target and creates a [`crate::Renderer`] for it,
    /// tearing down any previously attached target on success.
    ///
    /// Resizes the logical map to the target's logical size.
    pub fn set_target(&mut self, target: MapTarget) -> Result<(), Error> {
        let plan = target.plan()?;
        self.attach_planned_target(plan)
    }

    /// In the browser, asynchronously acquires a WebGPU device when needed and
    /// attaches `target`, then completes synchronously as
    /// [`set_target`](Self::set_target).
    #[cfg(target_family = "wasm")]
    pub async fn set_target_async(&mut self, target: MapTarget) -> Result<(), Error> {
        let mut plan = target.plan()?;
        plan.prepare_web_gpu().await?;
        self.attach_planned_target(plan)
    }

    fn attach_planned_target(&mut self, plan: TargetPlan<Surface>) -> Result<(), Error> {
        let factory = self.renderer_factory()?;
        let size = plan.size();
        let scale_factor = self.scale_factor();
        let physical = physical_size(size, scale_factor)?;
        let ring_plan = plan.ring().copied();
        let borrowed_ring = plan.borrowed_ring().cloned();
        let overlay = plan.is_presenting().then(|| self.overlay.take()).flatten();
        let mut local = plan.build(physical, overlay)?;
        let waker = self.renderer_waker();
        factory.install(&mut local, self.pixel_ratio(), self.tile_cache_enabled, &waker, None);
        let session = TargetSession::new(local, factory, size, scale_factor, borrowed_ring);

        if self.snapshot().view.extent.size != size {
            self.set_size_logical(size)?;
        }

        self.clear_target();
        self.target_generation += 1;
        let ring = ring_plan.map(|plan| AttachedRing { id: next_ring_id(), plan, state: RingState::new(plan.depth) });
        self.attached = Some(AttachedTarget { session, ring });
        Ok(())
    }

    /// Replaces the surface of an attached presenting target at logical `size`.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) when
    /// no target is attached, and
    /// [`ErrorKind::Unsupported`](mln_style::error::ErrorKind) when the
    /// attached target is not a surface target.
    pub fn set_surface(&mut self, size: Size, surface: Surface) -> Result<(), Error> {
        if size.is_empty() {
            return Err(Error::invalid_argument("the target's size must not be empty"));
        }
        let scale_factor = self.scale_factor();
        let _ = physical_size(size, scale_factor)?;
        {
            let attached =
                self.attached.as_ref().ok_or_else(|| Error::invalid_state("the map has no attached render target"))?;
            if !attached.session.local().is_presenting() {
                return Err(Error::unsupported("only a surface target presents to another surface"));
            }
        }
        if self.snapshot().view.extent.size != size {
            self.set_size_logical(size)?;
        }
        let overlay = self.overlay.take();
        let waker = self.renderer_waker();
        self.target_generation += 1;
        let Some(attached) = self.attached.as_mut() else {
            return Err(Error::invalid_state("the map has no attached render target"));
        };
        attached.session.set_surface(size, scale_factor, surface, overlay, &waker, None)
    }

    /// Sets the overlay drawn over frames presented to the next surface target
    /// attached via [`set_target`](Self::set_target) or
    /// [`set_surface`](Self::set_surface).
    pub fn set_overlay(&mut self, overlay: Option<SurfaceOverlay>) {
        self.overlay = overlay;
    }

    /// Tears down and detaches the current render target, preserving the map's
    /// style, camera, and feature state.
    pub fn clear_target(&mut self) {
        if let Some(attached) = self.attached.take() {
            for event in attached.session.tear_down() {
                self.handle_renderer_event(event);
            }
        }
    }

    /// Detaches the current render target after a lost or abandoned GPU
    /// context, calling `lose_context` instead of destroying dead GPU objects.
    pub fn abandon_target(&mut self) {
        if let Some(attached) = self.attached.take() {
            let keep = attached.session.local().device().abandon_keeps_graphics();
            attached.session.abandon(keep);
        }
    }

    /// Whether a GPU render target is currently attached.
    #[must_use]
    pub fn has_target(&self) -> bool {
        self.attached.is_some()
    }

    /// The attached target's graphics backend, if a target is attached.
    #[must_use]
    pub fn backend(&self) -> Option<BackendRef<'_>> {
        self.attached.as_ref().map(|attached| attached.session.local().backend())
    }

    /// The attached target's GPU device, if a target is attached.
    #[must_use]
    pub fn device(&self) -> Option<&Device> {
        self.attached.as_ref().map(|attached| attached.session.local().device())
    }

    /// Negotiated configuration of the attached borrowed or exported texture
    /// ring, or `None` when no ring target is attached.
    #[must_use]
    pub fn ring_plan(&self) -> Option<RingPlan> {
        Some(self.attached.as_ref()?.ring.as_ref()?.plan)
    }

    /// Number of ring frames currently acquired by the host.
    #[must_use]
    pub fn acquired_frames(&self) -> usize {
        self.attached.as_ref().and_then(|attached| attached.ring.as_ref()).map_or(0, |ring| ring.state.acquired_count())
    }

    /// Takes the newest unacquired frame rendered into the attached borrowed
    /// or exported ring, discarding any older unacquired frames so the host
    /// always receives the latest one.
    ///
    /// Returns `Ok(None)` when no new frame has been rendered since the last
    /// acquisition, `Err(InvalidState)` when no target is attached, and
    /// `Err(Unsupported)` when the attached target is not a ring target.
    pub fn acquire_frame(&mut self) -> Result<Option<AcquiredFrame>, Error> {
        let attached =
            self.attached.as_mut().ok_or_else(|| Error::invalid_state("the map has no attached render target"))?;
        let ring =
            attached.ring.as_mut().ok_or_else(|| Error::unsupported("only a ring target exposes acquired frames"))?;
        let Some((slot, published)) = ring.state.acquire_newest() else {
            return Ok(None);
        };
        Ok(Some(AcquiredFrame::new(ring.id, slot, published, ring.plan.consumer)))
    }

    /// Hands an acquired ring `frame` back once the host's reads reach
    /// `consumer`: the target waits for `consumer` before rendering into the
    /// slot again, and takes ownership of any sync file or GL fence it names.
    ///
    /// When `frame` does not belong to this map's currently attached ring
    /// ([`ErrorKind::InvalidState`](mln_style::error::ErrorKind)) or the ring
    /// does not support `consumer.sync.kind`
    /// ([`ErrorKind::Unsupported`](mln_style::error::ErrorKind)), the error
    /// returns `frame` and `consumer` unconsumed so the caller can retry or
    /// call [`discard_frame`](Self::discard_frame). When installing the wait
    /// fails in the backend, the slot is un-acquired (and quarantined unless
    /// retired or [`SyncKind::CpuComplete`](crate::target::SyncKind::CpuComplete))
    /// and `frame`/`consumer` are `None`.
    #[expect(
        clippy::result_large_err,
        reason = "returns the unconsumed frame and consumer sync so the caller can retry or discard it"
    )]
    pub fn release_frame(&mut self, frame: AcquiredFrame, consumer: ConsumerSync) -> Result<(), ReleaseFrameError> {
        let Some(attached) = self.attached.as_mut() else {
            return Err(ReleaseFrameError {
                error: Error::invalid_state("the map has no attached render target"),
                frame: Some(frame),
                consumer: Some(consumer),
            });
        };
        let Some(ring) = attached.ring.as_mut().filter(|ring| ring.id == frame.ring_id) else {
            return Err(ReleaseFrameError {
                error: Error::invalid_state("the frame does not belong to this map's current render target"),
                frame: Some(frame),
                consumer: Some(consumer),
            });
        };
        let kind = consumer.sync.kind;
        if !ring.plan.consumer.contains(kind) {
            return Err(ReleaseFrameError {
                error: Error::unsupported("render target does not support this gpu sync kind"),
                frame: Some(frame),
                consumer: Some(consumer),
            });
        }
        let slot = frame.slot();
        match attached.session.release_slot(slot, consumer) {
            SlotReleaseOutcome::Released => {
                ring.state.complete_release(slot, Some(kind), true);
                Ok(())
            }
            SlotReleaseOutcome::AlreadyReleased => {
                ring.state.complete_release(slot, Some(kind), false);
                Ok(())
            }
            SlotReleaseOutcome::Failed(error) => {
                ring.state.complete_release(slot, Some(kind), false);
                Err(ReleaseFrameError { error, frame: None, consumer: None })
            }
        }
    }

    /// Gives an acquired ring `frame` up without a consumer sync: the target
    /// quarantines the slot and never renders into its texture again while it
    /// remains in the ring across [`set_ring`](Self::set_ring) replacements,
    /// until [`release_target`](Self::release_target) releases the ring or the
    /// texture is replaced with a different one, unless the frame was already
    /// retired by an exported-ring [`resize`](Self::resize).
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) when
    /// `frame` does not belong to this map's currently attached ring, returning
    /// `frame` intact so the caller can pass it to its owning map.
    #[expect(
        clippy::result_large_err,
        reason = "returns the unconsumed frame so the caller can pass it to its owning map"
    )]
    pub fn discard_frame(&mut self, frame: AcquiredFrame) -> Result<(), DiscardFrameError> {
        let Some(attached) = self.attached.as_mut() else {
            return Err(DiscardFrameError {
                error: Error::invalid_state("the map has no attached render target"),
                frame,
            });
        };
        let Some(ring) = attached.ring.as_mut().filter(|ring| ring.id == frame.ring_id) else {
            return Err(DiscardFrameError {
                error: Error::invalid_state("the frame does not belong to this map's current render target"),
                frame,
            });
        };
        let slot = frame.slot();
        attached.session.discard_slot(slot);
        ring.state.mark_discarded(slot);
        Ok(())
    }

    /// Replaces the textures of an attached borrowed ring and updates the
    /// map's logical `extent` in lockstep, keeping the renderer, tiles, and
    /// map state alive.
    ///
    /// Returns the [`GpuSync`] after which the map's own GPU work on textures
    /// removed from the ring has finished (or
    /// [`SyncKind::CpuComplete`](crate::target::SyncKind::CpuComplete) when
    /// the ring had already been released or was unchanged); any host reads
    /// left outstanding by [`discard_frame`](Self::discard_frame) must still
    /// complete before destroying or reusing those textures. Textures kept in
    /// the replacement ring remain in use by the map. Any object named by the
    /// returned sync belongs to the target and stays valid until the next
    /// `set_ring`, [`set_target`](Self::set_target) / `set_target_async`,
    /// [`release_target`](Self::release_target),
    /// [`clear_target`](Self::clear_target),
    /// [`abandon_target`](Self::abandon_target), or map drop.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) when
    /// no target is attached or frames are still acquired, with
    /// [`ErrorKind::Unsupported`](mln_style::error::ErrorKind) when the
    /// attached target is not a borrowed ring, and with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) when
    /// `extent` is invalid or `ring`'s depth or pixel size is invalid.
    pub fn set_ring(&mut self, extent: LogicalExtent, ring: BorrowedRing) -> Result<GpuSync, Error> {
        let LogicalExtent { size, scale_factor } = extent;
        if size.is_empty() {
            return Err(Error::invalid_argument("logical size dimensions must be positive"));
        }
        let _ = crate::map::validate_scale_factor(scale_factor)?;
        let _ = physical_size(size, scale_factor)?;
        let current = self.snapshot().view.extent;
        let attached =
            self.attached.as_mut().ok_or_else(|| Error::invalid_state("the map has no attached render target"))?;
        let attached_ring = attached
            .ring
            .as_mut()
            .ok_or_else(|| Error::unsupported("only a borrowed ring target takes replacement textures"))?;
        if attached_ring.plan.export_kind.is_some() {
            return Err(Error::unsupported(
                "an exported ring allocates its own images; use resize or restore_exported",
            ));
        }
        if attached_ring.state.acquired_count() != 0 {
            return Err(Error::invalid_state("release or discard every acquired frame before replacing the ring"));
        }
        if ring.depth() != attached_ring.plan.depth {
            return Err(Error::invalid_argument("replacement ring depth must match the attached ring depth"));
        }
        if ring.physical_size().is_empty() {
            return Err(Error::invalid_argument("a borrowed ring needs textures of a size"));
        }
        let sync = match attached.session.set_ring(size, scale_factor, ring)? {
            SetRingOutcome::Unchanged(sync) => return Ok(sync),
            SetRingOutcome::Replaced { sync, previous } => {
                if let Some(current) = attached.session.borrowed_ring() {
                    attached_ring.state.on_set_ring(previous.as_ref(), current);
                }
                sync
            }
        };
        self.target_generation += 1;
        if current.size != size {
            self.set_size_logical(size)?;
        }
        self.set_scale_factor_logical(scale_factor)?;
        Ok(sync)
    }

    /// Releases the attached surface, borrowed ring textures, or exported ring
    /// images while keeping the renderer, cached tiles, and map state alive.
    ///
    /// For a borrowed ring, returns `Some(GpuSync)` after which the host may
    /// safely destroy or reuse its textures. Subsequent [`render`](Self::render)
    /// calls return [`FrameDisposition::TargetNotReady`] until
    /// [`set_surface`](Self::set_surface), [`set_ring`](Self::set_ring), or
    /// [`restore_exported`](Self::restore_exported) supplies a new target.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) when
    /// no target is attached or ring frames are still acquired, and with
    /// [`ErrorKind::Unsupported`](mln_style::error::ErrorKind) for an offscreen
    /// target.
    pub fn release_target(&mut self) -> Result<Option<GpuSync>, Error> {
        let attached =
            self.attached.as_mut().ok_or_else(|| Error::invalid_state("the map has no attached render target"))?;
        if attached.session.local().is_offscreen() {
            return Err(Error::unsupported("an offscreen target cannot release its backing image; use clear_target"));
        }
        if let Some(ring) = attached.ring.as_ref()
            && ring.state.acquired_count() != 0
        {
            return Err(Error::invalid_state("release or discard every acquired frame before releasing the target"));
        }
        let sync = attached.session.release_target()?;
        attached.session.mark_target_changed();
        if let Some(ring) = attached.ring.as_mut() {
            ring.state.reset_slots();
        }
        self.target_generation += 1;
        Ok(sync)
    }

    /// Allocates fresh images for an attached exported ring at logical
    /// `extent` (for example after [`release_target`](Self::release_target)),
    /// keeping the renderer, tiles, and map state alive.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) when
    /// no target is attached or ring frames are still acquired, and with
    /// [`ErrorKind::Unsupported`](mln_style::error::ErrorKind) when the
    /// attached target is not an exported ring.
    pub fn restore_exported(&mut self, extent: LogicalExtent) -> Result<(), Error> {
        let LogicalExtent { size, scale_factor } = extent;
        if size.is_empty() {
            return Err(Error::invalid_argument("logical size dimensions must be positive"));
        }
        let _ = crate::map::validate_scale_factor(scale_factor)?;
        let _ = physical_size(size, scale_factor)?;
        let current = self.snapshot().view.extent;
        {
            let attached =
                self.attached.as_mut().ok_or_else(|| Error::invalid_state("the map has no attached render target"))?;
            let attached_ring = attached
                .ring
                .as_mut()
                .filter(|ring| ring.plan.export_kind.is_some())
                .ok_or_else(|| Error::unsupported("only an exported ring target restores exported images"))?;
            if attached_ring.state.acquired_count() != 0 {
                return Err(Error::invalid_state(
                    "release or discard every acquired frame before restoring exported images",
                ));
            }
            attached.session.restore_exported(size, scale_factor)?;
            attached_ring.state.reset_slots();
        }
        self.target_generation += 1;
        if current.size != size {
            self.set_size_logical(size)?;
        }
        self.set_scale_factor_logical(scale_factor)?;
        Ok(())
    }

    /// Resizes the map's logical extent and updates the attached renderer's
    /// pixel ratio and target framebuffer size in lockstep.
    ///
    /// For an exported ring, reallocates the ring's images at the new physical
    /// size while keeping any acquired frames' previous images alive until
    /// released or discarded. For a borrowed ring, fails with
    /// [`ErrorKind::Unsupported`](mln_style::error::ErrorKind): call
    /// [`set_ring`](Self::set_ring) with new textures instead.
    pub fn resize(&mut self, extent: LogicalExtent) -> Result<(), Error> {
        if self.ring_plan().is_some_and(|plan| plan.export_kind.is_none()) {
            return Err(Error::unsupported(
                "a borrowed ring is sized by its owner: call set_ring with new textures instead",
            ));
        }
        let LogicalExtent { size, scale_factor } = extent;
        if size.is_empty() {
            return Err(Error::invalid_argument("logical size dimensions must be positive"));
        }
        let _ = crate::map::validate_scale_factor(scale_factor)?;
        let _ = physical_size(size, scale_factor)?;
        let current = self.snapshot().view.extent;
        if current.size == size && current.scale_factor == scale_factor {
            return Ok(());
        }
        if let Some(attached) = self.attached.as_mut() {
            let ring = &attached.ring;
            let outcome = attached
                .session
                .resize(size, scale_factor, || ring.as_ref().map_or_else(Vec::new, |ring| ring.state.held_slots()))?;
            if let ResizeOutcome::Resized { reallocated_exported } = outcome {
                self.target_generation += 1;
                if reallocated_exported && let Some(ring) = attached.ring.as_mut() {
                    ring.state.on_exported_resized();
                }
            }
        }
        if current.size != size {
            self.set_size_logical(size)?;
        }
        self.set_scale_factor_logical(scale_factor)?;
        Ok(())
    }

    // MARK: - Rendering

    /// Advances the frame clock, receives any ready tiles, processes pending
    /// events, and draws a frame if `mode` and the map's state call for one.
    ///
    /// Returns [`FrameDisposition::TargetNotReady`] when no target is attached
    /// or the target cannot accept a frame right now, and
    /// [`FrameDisposition::NoUpdate`] when nothing changed and `mode` is not
    /// [`DemandMode::Force`].
    pub fn render(&mut self, mode: DemandMode) -> Result<FrameResult, Error> {
        self.frame_clock().set(Some(Instant::now()));
        if self.mode() == MapMode::Continuous {
            if self.is_animating() {
                self.sample_frame();
            }
            if let Some(at) = self.repaint_at() {
                let now = self.frame_clock().held().unwrap_or_else(Instant::now);
                if now >= at {
                    self.trigger_repaint();
                }
            }
        }
        self.process_events();

        let latest_generation = self.update_generation();
        let origin = if self.still_image_pending() { DemandOrigin::StillImage } else { DemandOrigin::Host(0) };

        let Some(attached) = self.attached.as_mut() else {
            return Ok(FrameResult::unrendered(origin, FrameDisposition::TargetNotReady, latest_generation));
        };

        if let Some(error) = attached.session.device_lost() {
            tracing::error!(target: log_target::RENDER, error = %error.message, "The render target's device was lost");
            // The lost device or context holds none of the target's graphics
            // objects any more, so the abandon keeps nothing.
            if let Some(attached) = self.attached.take() {
                attached.session.abandon(false);
            }
            if self.still_image_pending() {
                self.handle_renderer_event(RendererEvent::ResourceError(error.clone()));
            }
            return Err(error);
        }

        if let Some(ring) = &attached.ring {
            let local = attached.session.local();
            let released =
                if ring.plan.export_kind.is_some() { local.exported_size().is_none() } else { local.ring_released() };
            if released || ring.state.all_quarantined() {
                return Ok(FrameResult::unrendered(origin, FrameDisposition::TargetNotReady, latest_generation));
            }
        } else if !attached.session.local_mut().ready_for_frame() {
            if attached.session.local().is_offscreen() && self.still_image_pending() {
                let error = Error::invalid_state(crate::target::OFFSCREEN_NO_PIXELS_MESSAGE);
                self.handle_renderer_event(RendererEvent::ResourceError(error));
            }
            return Ok(FrameResult::unrendered(origin, FrameDisposition::TargetNotReady, latest_generation));
        }

        let Some(mut update) = self.latest_update() else {
            return Ok(FrameResult::unrendered(origin, FrameDisposition::NoUpdate, latest_generation));
        };

        let changed =
            self.attached.as_ref().is_some_and(|attached| attached.session.has_unrendered_change(update.generation));
        if mode != DemandMode::Force && !changed {
            return Ok(FrameResult::unrendered(origin, FrameDisposition::NoUpdate, update.generation));
        }

        let selected_slot = if let Some(ring) = self.attached.as_mut().and_then(|attached| attached.ring.as_mut()) {
            match ring.state.pick_slot() {
                RingPick::Slot(slot) => Some(slot),
                RingPick::Full | RingPick::Quarantined => {
                    return Ok(FrameResult::unrendered(origin, FrameDisposition::TargetNotReady, update.generation));
                }
                RingPick::None => None,
            }
        } else {
            None
        };

        let mut ground_retries: u32 = 0;
        let max_retries = MAX_GROUND_MOVES_PER_STILL + 1;

        loop {
            let mut output = {
                let Some(attached) = self.attached.as_mut() else {
                    return Ok(FrameResult::unrendered(origin, FrameDisposition::TargetNotReady, update.generation));
                };
                attached.session.render_into_slot(origin, &update, self.target_generation, selected_slot, true, None)
            };

            let saw_ground_or_sync = output
                .events
                .iter()
                .any(|event| matches!(event, RendererEvent::TerrainElevation(_) | RendererEvent::Invalidate));

            for event in output.events {
                self.handle_renderer_event(event);
            }
            self.process_reports();
            self.resolve_gesture_ends();

            // Still images with terrain elevation or synchronous sources may
            // return `None` from `renderer.update()` while emitting
            // `TerrainElevation` or `Invalidate` that bumps the map's update.
            // Settle synchronously within the bounded ground-move budget.
            if output.handoff_none
                && saw_ground_or_sync
                && self.still_image_pending()
                && ground_retries < max_retries
                && let Some(next_update) = self.latest_update()
                && next_update.generation > update.generation
            {
                ground_retries += 1;
                update = next_update;
                continue;
            }

            if output.result.disposition == FrameDisposition::Rendered {
                output.result.needs_repaint |=
                    self.is_animating() || self.update_generation() > update.generation || self.repaint_at().is_some();
            }
            if let Some((slot, mut published)) = output.slot
                && let Some(ring) = self.attached.as_mut().and_then(|attached| attached.ring.as_mut())
            {
                if let Some(frame) = published.as_mut() {
                    frame.result = output.result.clone();
                }
                ring.state.finish_slot(slot, published);
            }
            return Ok(output.result);
        }
    }

    /// Renders a complete still image on an attached offscreen target and reads
    /// its pixels back.
    ///
    /// Requires a [`MapMode::Static`] or [`MapMode::Tile`] map with an attached
    /// offscreen target. On native targets, waits for asynchronous resources
    /// and tiles using a condition variable until the still image finishes or
    /// fails.
    pub fn render_still(&mut self) -> Result<PremultipliedImage, Error> {
        let Some(attached) = self.attached.as_ref() else {
            return Err(Error::invalid_state("the map has no attached render target"));
        };
        if !attached.session.local().is_offscreen() {
            return Err(Error::unsupported("only an offscreen target can read its still image pixels back"));
        }
        self.request_still_image()?;

        #[cfg(not(target_family = "wasm"))]
        {
            use parking_lot::{Condvar, Mutex};

            struct RestoreWaker<'a> {
                map: &'a mut Map,
                previous: Option<Waker>,
            }
            impl Drop for RestoreWaker<'_> {
                fn drop(&mut self) {
                    self.map.set_waker(self.previous.take());
                }
            }

            let signal = Arc::new((Mutex::new(false), Condvar::new()));
            let previous_waker = self.waker_slot.lock().clone();
            let wake_signal = Arc::clone(&signal);
            let chained = previous_waker.clone();
            let temp_waker: Waker = Arc::new(move || {
                *wake_signal.0.lock() = true;
                wake_signal.1.notify_one();
                if let Some(prev) = &chained {
                    prev();
                }
            });
            self.set_waker(Some(temp_waker));

            let guard = RestoreWaker { map: self, previous: previous_waker };
            loop {
                guard.map.process_events();
                if let Some(result) = guard.map.take_still_image() {
                    result?;
                    return guard.map.read_pixels();
                }
                if let Err(error) = guard.map.render(DemandMode::IfChanged) {
                    let _ = guard.map.take_still_image();
                    return Err(error);
                }
                if let Some(result) = guard.map.take_still_image() {
                    result?;
                    return guard.map.read_pixels();
                }
                if !guard.map.still_image_pending() {
                    return Err(Error::failed("the still image request ended without a result"));
                }
                let mut woken = signal.0.lock();
                if !*woken && !guard.map.has_pending_update() {
                    signal.1.wait(&mut woken);
                }
                *woken = false;
            }
        }

        #[cfg(target_family = "wasm")]
        {
            self.process_events();
            if let Err(error) = self.render(DemandMode::IfChanged) {
                let _ = self.take_still_image();
                return Err(error);
            }
            if let Some(result) = self.take_still_image() {
                result?;
                return self.read_pixels();
            }
            let error = Error::unsupported(
                "blocking render_still cannot wait for asynchronous resources on wasm; use request_still_image",
            );
            self.handle_renderer_event(RendererEvent::ResourceError(error.clone()));
            let _ = self.take_still_image();
            Err(error)
        }
    }

    /// Reads back the last rendered frame from an attached offscreen target.
    pub fn read_pixels(&mut self) -> Result<PremultipliedImage, Error> {
        let Some(attached) = self.attached.as_mut() else {
            return Err(Error::invalid_state("the map has no attached render target"));
        };
        attached.session.read_pixels()
    }

    /// Frees cached renderer memory and flushes released GPU objects.
    pub fn reduce_memory_use(&mut self) {
        let events = self.attached.as_mut().map(|attached| attached.session.reduce_memory_use()).unwrap_or_default();
        for event in events {
            self.handle_renderer_event(event);
        }
    }

    /// Clears the renderer's cached tiles, sources, and layers so the next
    /// render reloads them.
    pub fn clear_data(&mut self) {
        let events = self.attached.as_mut().map(|attached| attached.session.clear_data()).unwrap_or_default();
        for event in events {
            self.handle_renderer_event(event);
        }
    }

    // MARK: - Queries

    /// The sources from the attached target's most recent render attempt,
    /// even if it drew no frame. Returns `None` before the first attempt.
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) when the map has no target.
    pub fn rendered_sources(&self) -> Result<Option<&mln_style::SourceList>, Error> {
        let Some(attached) = self.attached.as_ref() else {
            return Err(Error::invalid_state("the map has no attached render target"));
        };
        Ok(attached.session.sources())
    }

    /// Queries rendered features intersecting `geometry` (in logical pixels).
    pub fn query_rendered_features(
        &mut self,
        geometry: &RenderedQueryGeometry,
        options: &RenderedQueryOptions,
    ) -> Result<Vec<Feature>, Error> {
        // Validate geometry up front even if no target is attached.
        let _ = geometry.points()?;
        let (result, events) = {
            let Some(attached) = self.attached.as_mut() else {
                return Err(Error::invalid_state("the map has no attached render target"));
            };
            attached.session.query_rendered_features(geometry, options)
        };
        for event in events {
            self.handle_renderer_event(event);
        }
        result
    }

    /// Queries features directly from a loaded source on the attached renderer.
    pub fn query_source_features(
        &mut self,
        source_id: &str,
        options: &SourceQueryOptions,
    ) -> Result<Vec<Feature>, Error> {
        let (result, events) = {
            let Some(attached) = self.attached.as_mut() else {
                return Err(Error::invalid_state("the map has no attached render target"));
            };
            attached.session.query_source_features(source_id, options)
        };
        for event in events {
            self.handle_renderer_event(event);
        }
        result
    }

    /// Queries a feature extension (such as `supercluster` children/leaves) on
    /// the attached renderer.
    pub fn query_feature_extensions(
        &self,
        source_id: &str,
        feature: &Feature,
        extension: &str,
        extension_field: &str,
        args: Option<&PropertyMap>,
    ) -> Result<FeatureExtensionValue, Error> {
        let Some(attached) = self.attached.as_ref() else {
            return Err(Error::invalid_state("the map has no attached render target"));
        };
        attached.session.query_feature_extensions(source_id, feature, extension, extension_field, args)
    }

    // MARK: - Testing & bench helpers

    /// Holds the map's frame clock at `instant` for deterministic tests and
    /// benchmarks.
    #[cfg(any(test, feature = "testing", feature = "bench"))]
    #[doc(hidden)]
    pub fn hold_frame_clock(&mut self, instant: Instant) {
        self.frame_clock().hold(Some(instant));
    }

    /// Releases a previously held frame clock.
    #[cfg(any(test, feature = "testing", feature = "bench"))]
    #[doc(hidden)]
    pub fn release_frame_clock(&mut self) {
        self.frame_clock().hold(None);
    }

    /// Waits for all submitted GPU work on the attached target to complete.
    #[cfg(feature = "bench")]
    #[doc(hidden)]
    pub fn finish_gpu_work(&mut self) {
        if let Some(attached) = self.attached.as_mut() {
            attached.session.local_mut().with_gpu(|gpu| {
                let _ = gpu.flush(true);
            });
        }
    }

    /// Returns the attached renderer's [`RenderingStats`], or default stats if
    /// no target is attached.
    #[cfg(feature = "bench")]
    #[doc(hidden)]
    #[must_use]
    pub fn rendering_stats(&self) -> RenderingStats {
        self.attached
            .as_ref()
            .and_then(|attached| attached.session.local().renderer())
            .map(Renderer::rendering_stats)
            .unwrap_or_default()
    }

    /// Local glyph rasterizer and system-font chooser settings for `system_fonts`
    /// and `local_ideographs`.
    #[doc(hidden)]
    #[must_use]
    pub fn local_glyphs_for(system_fonts: bool, local_ideographs: bool) -> LocalGlyphs {
        #[cfg_attr(
            not(any(feature = "system-fonts", target_family = "wasm")),
            expect(unused_mut, reason = "only mutated with system-fonts or wasm rasterizer")
        )]
        let mut local = LocalGlyphs { ideographs: local_ideographs, ..LocalGlyphs::default() };
        if system_fonts {
            #[cfg(all(feature = "system-fonts", not(target_family = "wasm")))]
            {
                local.chooser = Some(Arc::new(crate::text::system_fonts::SystemFonts));
            }
            #[cfg(target_family = "wasm")]
            {
                let font_family = "sans-serif".to_owned();
                local.rasterizer =
                    Some(Arc::new(crate::text::browser_glyph_rasterizer::BrowserGlyphRasterizer::new(font_family)));
            }
        }
        local
    }

    // MARK: - Internal helpers

    fn renderer_factory(&self) -> Result<RendererFactory, Error> {
        let context = self
            .context
            .as_ref()
            .ok_or_else(|| Error::invalid_state("attaching a render target requires a Map created from a Context"))?;
        Ok(context
            .renderer_factory(Self::local_glyphs_for(self.system_fonts, self.local_ideographs))
            .with_text_language(self.text_language.clone()))
    }

    fn renderer_waker(&self) -> Waker {
        let tiles_dirty = Arc::clone(&self.tiles_dirty);
        let waker_slot = Arc::clone(&self.waker_slot);
        Arc::new(move || {
            tiles_dirty.store(true, Ordering::Release);
            let waker = waker_slot.lock().clone();
            if let Some(waker) = waker {
                waker();
            }
        })
    }

    pub(super) fn receive_tiles_and_drain(&mut self) {
        if !self.tiles_dirty.swap(false, Ordering::AcqRel) {
            return;
        }
        let events = self.attached.as_mut().map(|attached| attached.session.receive_tiles()).unwrap_or_default();
        for event in events {
            self.handle_renderer_event(event);
        }
    }
}
