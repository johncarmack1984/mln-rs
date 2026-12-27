//! Single-threaded render target, texture ring and frame state.

use std::sync::Arc;

use mln_gfx::Handoff;
use mln_style::bitmap::PremultipliedImage;
use mln_style::error::Error;
use mln_style::feature::PropertyMap;
use mln_style::size::Size;

use super::attachment::{RendererFactory, StillOutcome, disown_still, physical_size};
use super::device::{BorrowedRing, ConsumerSync, GpuSync, Surface, SurfaceOverlay, SyncKind};
use super::frame::{DemandMode, DemandOrigin, FrameDisposition, FrameResult};
use super::local::LocalTarget;
use super::ring::{PublishedFrame, RingPick, RingState};
use crate::exec::event_queue::Waker;
use crate::query::{FeatureExtensionValue, RenderedQueryGeometry, RenderedQueryOptions, SourceQueryOptions};
use crate::tile::feature::Feature;
use crate::{Renderer, RendererEvent, RendererEvents, Repaint, Update};

/// What a driver should do with the pending still after a frame attempt.
#[derive(Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum StillProgress {
    Finished,
    WaitForUpdate,
    WaitForTarget,
    Retry,
}

/// The result, renderer events and ring handoff from one render attempt.
#[doc(hidden)]
pub struct FrameOutput {
    pub result: FrameResult,
    pub events: Vec<RendererEvent>,
    /// Ring slot rendered into, paired with the published frame (or `None`
    /// when nothing was published so the caller frees the slot).
    slot: Option<(usize, Option<PublishedFrame>)>,
    /// Whether the target entered `LocalTarget::render` (vs failing readiness
    /// before starting a render pass).
    pub entered_render: bool,
    pub still: StillProgress,
    /// Whether `LocalTarget::render` returned `None` (no handoff produced).
    pub(crate) handoff_none: bool,
}

impl FrameOutput {
    /// Make the handoff visible with the final frame metadata, or free the
    /// reserved slot. The caller synchronizes this with publishing the result.
    pub fn finish_slot(&mut self, ring: &mut RingState) {
        if let Some((slot, mut published)) = self.slot.take() {
            if let Some(frame) = published.as_mut() {
                frame.result.needs_repaint = self.result.needs_repaint;
            }
            ring.finish_slot(slot, published);
        }
    }
}

/// Why a frame could not proceed. A driver can park an asynchronous demand
/// for an update or a slot. A synchronous caller returns immediately.
#[doc(hidden)]
pub enum FrameBlock {
    WaitForUpdate(FrameDisposition),
    RingFull,
    /// Terminal. Discard the session and its ring, including any reserved slot.
    DeviceLost(Error),
}

/// Outcome of [`TargetSession::set_ring`].
#[doc(hidden)]
pub enum SetRingOutcome {
    /// The ring, size, and scale factor were unchanged and the ring was active.
    Unchanged(GpuSync),
    /// The new ring replaced `previous`.
    Replaced { sync: GpuSync, previous: Option<BorrowedRing> },
}

/// Outcome of [`TargetSession::resize`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeOutcome {
    /// Logical size and scale factor were already current.
    Unchanged,
    /// Target resized (`reallocated_exported` is true when an exported ring
    /// allocated new images and its ring state needs `on_exported_resized`).
    Resized { reallocated_exported: bool },
}

/// Outcome of [`TargetSession::release_slot`].
#[doc(hidden)]
pub enum SlotReleaseOutcome {
    /// The borrowed ring had already been released; mark the slot released
    /// without treating it as a failure.
    AlreadyReleased,
    /// The backend accepted the consumer sync.
    Released,
    /// The backend failed to install the consumer sync wait.
    Failed(Error),
}

/// An attached render target with its logical extent and frame generations.
#[doc(hidden)]
pub struct TargetSession {
    local: LocalTarget,
    factory: RendererFactory,
    sources: Option<Arc<mln_style::SourceList>>,
    rendered_update: u64,
    has_frame: bool,
    size: Size,
    scale_factor: f64,
    target_changed: bool,
    frame_generation: u64,
    borrowed_ring: Option<BorrowedRing>,
}

impl TargetSession {
    /// How many graphics objects an attached target holds (the target itself
    /// and the renderer's resources).
    pub const GRAPHICS_OBJECTS: u32 = 2;

    /// A target with its renderer installed by `factory`.
    #[must_use]
    pub fn new(
        local: LocalTarget,
        factory: RendererFactory,
        size: Size,
        scale_factor: f64,
        borrowed_ring: Option<BorrowedRing>,
    ) -> Self {
        Self {
            local,
            factory,
            sources: None,
            rendered_update: 0,
            has_frame: false,
            size,
            scale_factor,
            target_changed: true,
            frame_generation: 0,
            borrowed_ring,
        }
    }

    #[must_use]
    pub fn local(&self) -> &LocalTarget {
        &self.local
    }

    pub fn local_mut(&mut self) -> &mut LocalTarget {
        &mut self.local
    }

    #[must_use]
    pub fn rendered_update(&self) -> u64 {
        self.rendered_update
    }

    #[must_use]
    pub fn size(&self) -> Size {
        self.size
    }

    #[must_use]
    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    #[must_use]
    pub fn borrowed_ring(&self) -> Option<&BorrowedRing> {
        self.borrowed_ring.as_ref()
    }

    #[must_use]
    pub fn sources(&self) -> Option<&mln_style::SourceList> {
        self.sources.as_deref()
    }

    #[must_use]
    pub(crate) fn device_lost(&self) -> Option<Error> {
        self.local.lost()
    }

    /// Whether `update_generation` or the target itself changed since the last
    /// render.
    #[must_use]
    pub fn has_unrendered_change(&self, update_generation: u64) -> bool {
        update_generation > 0 && (update_generation != self.rendered_update || self.target_changed)
    }

    /// Evaluates and draws one demand. Reserve the slot and snapshot the
    /// target generation together, without holding a lock during GPU work.
    pub fn render_frame(
        &mut self,
        origin: DemandOrigin,
        mode: DemandMode,
        latest: Option<&Update>,
        reserve: impl FnOnce(bool) -> (RingPick, u64),
        queued_events: Option<&RendererEvents>,
    ) -> Result<FrameOutput, FrameBlock> {
        let generation = latest.map_or(0, |update| update.generation);
        let still_owner = origin == DemandOrigin::StillImage;
        let unrendered = |disposition, still, slot: Option<usize>, entered_render, events| FrameOutput {
            result: FrameResult::unrendered(origin, disposition, generation),
            events,
            slot: slot.map(|slot| (slot, None)),
            entered_render,
            still,
            handoff_none: !entered_render,
        };
        if let Some(error) = self.device_lost() {
            return Err(FrameBlock::DeviceLost(error));
        }
        let update = latest.filter(|_| mode == DemandMode::Force || self.has_unrendered_change(generation));
        let released = self.local.released();
        let (pick, target_generation) = reserve(update.is_some() && !released);
        let unavailable = released || pick == RingPick::Quarantined;
        if update.is_none() && mode == DemandMode::WaitForUpdate {
            return Err(FrameBlock::WaitForUpdate(if unavailable {
                FrameDisposition::TargetNotReady
            } else {
                FrameDisposition::NoUpdate
            }));
        }
        if unavailable {
            return Ok(unrendered(
                FrameDisposition::TargetNotReady,
                StillProgress::WaitForTarget,
                None,
                false,
                Vec::new(),
            ));
        }
        let Some(update) = update else {
            return Ok(unrendered(FrameDisposition::NoUpdate, StillProgress::WaitForUpdate, None, false, Vec::new()));
        };
        let slot = match pick {
            RingPick::Full => return Err(FrameBlock::RingFull),
            RingPick::None | RingPick::Quarantined => None,
            RingPick::Slot(slot) => Some(slot),
        };
        let ready = slot.is_none_or(|slot| self.local.select_slot(slot).is_ok()) && self.local.ready_for_frame();
        // Beginning a frame can itself discover a lost device.
        if let Some(error) = self.device_lost() {
            return Err(FrameBlock::DeviceLost(error));
        }
        if !ready {
            if still_owner && self.local.is_offscreen() {
                let error = Error::invalid_state(
                    "the offscreen target has no pixels at its size and scale factor, or more than the device's textures take",
                );
                return Ok(unrendered(
                    FrameDisposition::NoUpdate,
                    StillProgress::Finished,
                    slot,
                    false,
                    vec![RendererEvent::ResourceError(error)],
                ));
            }
            return Ok(unrendered(FrameDisposition::TargetNotReady, StillProgress::Retry, slot, false, Vec::new()));
        }
        let handoff = self.local.render(&update.parameters);
        let mut events = match queued_events {
            Some(queue) => queue.take(),
            None => self.take_events(),
        };
        // Submitting or presenting a frame can discover a lost device or context.
        if let Some(error) = self.device_lost() {
            return Err(FrameBlock::DeviceLost(error));
        }
        let dropped = matches!(handoff, Some(Err(_)))
            || (self.local.is_presenting() && matches!(handoff, Some(Ok(Handoff::Dropped))));
        let outcome = if !still_owner {
            StillOutcome::ForDemand
        } else if dropped {
            StillOutcome::Dropped
        } else {
            StillOutcome::Handed
        };
        disown_still(&mut events, outcome);
        // A failed tile counts as loaded. A frame containing it can finish
        // a still request with an error, but must never enter the ring.
        let still_failed = still_owner
            && update.parameters.still_image.is_some_and(|pending| {
                events.iter().any(|event| match event {
                    RendererEvent::ResourceError(_) => true,
                    RendererEvent::RenderFrameFinished { error, still_image, .. } => {
                        error.is_some() && *still_image == Some(pending)
                    }
                    _ => false,
                })
            });
        if dropped {
            let disposition = if still_failed { FrameDisposition::NoUpdate } else { FrameDisposition::TargetNotReady };
            let still = if still_failed { StillProgress::Finished } else { StillProgress::Retry };
            return Ok(unrendered(disposition, still, slot, true, events));
        }

        let report = events.iter().rev().find_map(|event| match event {
            RendererEvent::RenderFrameFinished { mode, repaint, .. } => Some((*mode, *repaint != Repaint::Idle)),
            _ => None,
        });
        // Upload can discover that a decoder frame needs a replacement.
        // Keep the still pending and release its slot until the player wakes us.
        let partial = still_owner && matches!(report, Some((crate::RenderMode::Partial, _)));
        if still_failed || partial {
            // A completed draw overwrites the offscreen pixels, even when
            // the still request failed and no frame can be published.
            if report.is_some() {
                self.has_frame = false;
            }
            self.record_update(update, still_owner, FrameDisposition::NoUpdate);
            let still = if still_failed { StillProgress::Finished } else { StillProgress::WaitForUpdate };
            return Ok(unrendered(FrameDisposition::NoUpdate, still, slot, true, events));
        }
        let result = match report {
            Some((mode, needs_repaint)) => {
                self.frame_generation += 1;
                FrameResult {
                    disposition: FrameDisposition::Rendered,
                    origin,
                    map_update_generation: update.generation,
                    generation: target_generation,
                    frame_generation: self.frame_generation,
                    needs_repaint,
                    view: Some(update.parameters.view.map_view(self.scale_factor)),
                    mode,
                    transform: self.local.renderer().and_then(Renderer::frame_transform),
                }
            }
            None => FrameResult::unrendered(origin, FrameDisposition::NoUpdate, update.generation),
        };
        self.record_update(update, still_owner, result.disposition);
        let handoff_none = handoff.is_none();
        let slot = slot.map(|slot| {
            let published = match handoff {
                Some(Ok(Handoff::GivenBack { slot: given, sync })) if given == slot && report.is_some() => {
                    let texture = self.borrowed_ring.as_ref().and_then(|ring| ring.texture(slot, self.local.device()));
                    Some(PublishedFrame { result: result.clone(), sync, texture })
                }
                Some(Ok(Handoff::Queued { slot: given, sync })) if given == slot && report.is_some() => {
                    let texture = self.local.exported_texture(slot);
                    Some(PublishedFrame { result: result.clone(), sync, texture })
                }
                _ => None,
            };
            (slot, published)
        });
        let still = if report.is_some() { StillProgress::Finished } else { StillProgress::WaitForUpdate };
        Ok(FrameOutput { result, events, slot, entered_render: true, still, handoff_none })
    }

    fn record_update(&mut self, update: &Update, still_owner: bool, disposition: FrameDisposition) {
        let sources = update.parameters.style.sources();
        if let Some(previous) = self.sources.replace(Arc::clone(sources))
            && !Arc::ptr_eq(&previous, sources)
            && let Some(renderer) = self.local.renderer()
        {
            if still_owner && update.parameters.still_image.is_some() {
                drop(previous);
            } else {
                renderer.drop_on_workers(previous);
            }
        }

        self.rendered_update = update.generation;
        self.target_changed = false;
        self.has_frame |= disposition == FrameDisposition::Rendered;
    }

    // MARK: - Target and ring operations

    fn set_extent(&mut self, size: Size, scale_factor: f64) {
        if let Some(renderer) = self.local.renderer_mut() {
            renderer.set_pixel_ratio(scale_factor as f32);
        }
        self.size = size;
        self.scale_factor = scale_factor;
        self.has_frame = false;
        self.target_changed = true;
    }

    /// Releases a ring slot back to the backend with `consumer`.
    pub fn release_slot(&mut self, slot: usize, consumer: ConsumerSync) -> SlotReleaseOutcome {
        if self.local.ring_released() {
            return SlotReleaseOutcome::AlreadyReleased;
        }
        match self.local.release_slot(slot, consumer) {
            Ok(()) => SlotReleaseOutcome::Released,
            Err(error) => SlotReleaseOutcome::Failed(error),
        }
    }

    /// Discards a ring slot on the backend without a consumer sync.
    pub fn discard_slot(&mut self, slot: usize) {
        let _ = self.local.discard_slot(slot);
    }

    /// Replaces the borrowed ring at `size` and `scale_factor`.
    #[cfg_attr(
        not(has_any_backend),
        expect(
            unreachable_code,
            clippy::redundant_clone,
            reason = "BorrowedRing is uninhabited when no graphics backend is enabled"
        )
    )]
    pub fn set_ring(&mut self, size: Size, scale_factor: f64, ring: BorrowedRing) -> Result<SetRingOutcome, Error> {
        if self.borrowed_ring.as_ref() == Some(&ring)
            && !self.local.ring_released()
            && self.size == size
            && self.scale_factor == scale_factor
        {
            return Ok(SetRingOutcome::Unchanged(GpuSync::of(SyncKind::CpuComplete)));
        }
        let sync = self.local.set_ring(ring.clone())?;
        self.set_extent(size, scale_factor);
        let previous = self.borrowed_ring.replace(ring);
        Ok(SetRingOutcome::Replaced { sync, previous })
    }

    /// Resizes the target to logical `size` at `scale_factor`.
    ///
    /// When resizing an exported ring to a new physical size, invokes
    /// `prepare_exported` to collect held slot indices without holding caller
    /// locks across the GPU call.
    pub fn resize(
        &mut self,
        size: Size,
        scale_factor: f64,
        prepare_exported: impl FnOnce() -> Vec<usize>,
    ) -> Result<ResizeOutcome, Error> {
        let physical = physical_size(size, scale_factor)?;
        if self.size == size && self.scale_factor == scale_factor {
            return Ok(ResizeOutcome::Unchanged);
        }
        let reallocated_exported = match self.local.exported_size() {
            Some(current) if current == physical => false,
            Some(_) => self.local.resize_exported(physical, &prepare_exported())?,
            None => {
                self.local.resize(physical);
                false
            }
        };
        self.set_extent(size, scale_factor);
        Ok(ResizeOutcome::Resized { reallocated_exported })
    }

    /// Allocates fresh images for an exported ring at `size` and `scale_factor`.
    pub fn restore_exported(&mut self, size: Size, scale_factor: f64) -> Result<(), Error> {
        let physical = physical_size(size, scale_factor)?;
        self.local.restore_exported(physical)?;
        self.set_extent(size, scale_factor);
        Ok(())
    }

    /// Releases the presenting surface, borrowed ring, or exported ring images
    /// while keeping the renderer alive.
    pub fn release_target(&mut self) -> Result<Option<GpuSync>, Error> {
        let sync = self.local.release_surface()?;
        self.has_frame = false;
        self.borrowed_ring = None;
        Ok(sync)
    }

    /// Replaces the presenting surface at `size` and `scale_factor`.
    /// If replacement fails, resizes the previous surface to the new extent.
    pub fn set_surface(
        &mut self,
        size: Size,
        scale_factor: f64,
        surface: Surface,
        overlay: Option<SurfaceOverlay>,
        waker: &Waker,
        event_queue: Option<&RendererEvents>,
    ) -> Result<(), Error> {
        let physical = physical_size(size, scale_factor)?;
        if !self.local.is_presenting() {
            return Err(Error::unsupported("only a surface target presents to another surface"));
        }
        self.set_extent(size, scale_factor);
        let tile_cache_enabled = self.local.renderer().is_some_and(Renderer::tile_cache_enabled);
        let replaced = self.local.set_surface(surface, overlay, physical);
        match replaced {
            Ok(true) => {
                self.factory.install(&mut self.local, scale_factor as f32, tile_cache_enabled, waker, event_queue);
                Ok(())
            }
            Ok(false) => Ok(()),
            Err(error) => {
                self.local.resize(physical);
                Err(error)
            }
        }
    }

    /// Reads back the last rendered frame from an offscreen target.
    pub fn read_pixels(&mut self) -> Result<PremultipliedImage, Error> {
        if !self.has_frame {
            return Err(Error::invalid_state("the map has no rendered frame since its target was attached or resized"));
        }
        self.local.read_image()
    }

    /// Frees cached renderer memory and returns any renderer events produced.
    pub fn reduce_memory_use(&mut self) -> Vec<RendererEvent> {
        self.local
            .with_renderer(|renderer, gpu| {
                renderer.reduce_memory_use(gpu);
                renderer.take_events()
            })
            .unwrap_or_default()
    }

    /// Clears cached tiles, sources, and layers on the renderer, resets
    /// `rendered_update`, and returns any renderer events produced.
    pub fn clear_data(&mut self) -> Vec<RendererEvent> {
        self.rendered_update = 0;
        self.local
            .with_renderer(|renderer, gpu| {
                renderer.clear_data(gpu);
                renderer.take_events()
            })
            .unwrap_or_default()
    }

    /// Logs the attached renderer's sources and tiles.
    pub fn dump_debug_logs(&self) {
        if let Some(renderer) = self.local.renderer() {
            renderer.dump_debug_logs();
        }
    }

    /// Receives finished background tile/glyph replies and returns buffered
    /// renderer events.
    pub fn receive_tiles(&mut self) -> Vec<RendererEvent> {
        let Some(renderer) = self.local.renderer_mut() else {
            return Vec::new();
        };
        renderer.receive_tiles();
        renderer.take_events()
    }

    /// Drains buffered events from the attached renderer.
    pub fn take_events(&mut self) -> Vec<RendererEvent> {
        self.local.renderer_mut().map_or_default(Renderer::take_events)
    }

    /// Queries rendered features intersecting `geometry`, clipped to
    /// the session's current logical size.
    pub fn query_rendered_features(
        &mut self,
        geometry: &RenderedQueryGeometry,
        options: &RenderedQueryOptions,
    ) -> (Result<Vec<Feature>, Error>, Vec<RendererEvent>) {
        if let Err(error) = geometry.points() {
            return (Err(error), Vec::new());
        }
        let Some(clipped) = geometry.clone().within(self.size) else {
            return (Ok(Vec::new()), Vec::new());
        };
        let points = match clipped.points() {
            Ok(points) => points,
            Err(error) => return (Err(error), Vec::new()),
        };
        let Some(renderer) = self.local.renderer_mut() else {
            return (Err(Error::invalid_state("the map has no attached renderer")), Vec::new());
        };
        let result = renderer.query_rendered_features(&points, options);
        (result, renderer.take_events())
    }

    /// Queries features directly from a loaded source on the attached renderer.
    pub fn query_source_features(
        &mut self,
        source_id: &str,
        options: &SourceQueryOptions,
    ) -> (Result<Vec<Feature>, Error>, Vec<RendererEvent>) {
        let Some(renderer) = self.local.renderer_mut() else {
            return (Err(Error::invalid_state("the map has no attached renderer")), Vec::new());
        };
        let result = renderer.query_source_features(source_id, options);
        (result, renderer.take_events())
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
        let Some(renderer) = self.local.renderer() else {
            return Err(Error::invalid_state("the map has no attached renderer"));
        };
        renderer.query_feature_extensions(source_id, feature, extension, extension_field, args)
    }

    /// Drains pending renderer events and tears down the renderer cleanly.
    #[must_use]
    pub fn tear_down(mut self) -> Vec<RendererEvent> {
        let events = self.take_events();
        self.local.tear_down_renderer();
        events
    }

    /// Tears down the renderer while returning the [`LocalTarget`] so open
    /// frame views can keep its sync/texture objects alive. When
    /// `lose_context` is true, marks the renderer's GPU context as lost first.
    #[must_use]
    pub fn tear_down_keeping_target(mut self, lose_context: bool) -> LocalTarget {
        if lose_context && let Some(renderer) = self.local.renderer_mut() {
            renderer.lose_context();
        }
        self.local.tear_down_renderer();
        self.local
    }

    /// Marks the renderer's GPU context as lost and either forgets or drops the
    /// target depending on `keep_graphics`.
    pub fn abandon(mut self, keep_graphics: bool) {
        if let Some(renderer) = self.local.renderer_mut() {
            renderer.lose_context();
        }
        if keep_graphics {
            self.borrowed_ring = None;
            std::mem::forget(self);
        }
    }
}
