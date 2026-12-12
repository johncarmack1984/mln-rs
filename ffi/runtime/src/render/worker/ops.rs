use mln_builtins::sources::ClusterQueries;
use mln_engine::query::{RenderedQueryGeometry, RenderedQueryOptions, SourceQueryOptions};
use mln_engine::target::{FrameDisposition, ResizeOutcome, SetRingOutcome, SlotReleaseOutcome, physical_size};
use mln_engine::tile::feature::Feature;
use mln_gfx::{ConsumerSync, GpuSync};
use mln_style::bitmap::PremultipliedImage;
use mln_style::error::Error;
use mln_style::size::Size;

use super::{Worker, target_lost};
use crate::render::session::RenderSessionState;
use crate::render::target::{BorrowedRing, Surface};
use crate::runtime::Outbox;

impl Worker {
    /// Publishes the new target extent and advances its generation.
    fn sync_target_state(&self, has_target: Option<bool>) {
        let Some(session) = self.session.as_ref() else { return };
        let mut state = self.shared.state.lock();
        state.size = session.size();
        state.scale_factor = session.scale_factor();
        state.generation = state.map.as_ref().map_or(state.generation + 1, |map| map.next_target_generation());
        if let Some(has_target) = has_target {
            state.has_target = has_target;
        }
    }

    /// The host gave the ring's `slot` back with its `consumer` sync: the
    /// next frame rendered into it waits for that.
    pub(crate) fn release_slot(&mut self, slot: usize, consumer: ConsumerSync, sequence: u64, turn: &mut Outbox) {
        // Raise each parked demand's sequence so its retry waits for commands
        // sent before the slot came back, including any ring replacement.
        if !self.parked.is_empty()
            && self.channel.as_ref().is_some_and(|channel| channel.published.applied() < sequence)
        {
            while let Some(mut pending) = self.parked.pop_back() {
                pending.demand.sequence = pending.demand.sequence.max(sequence);
                self.queue.push_front(pending);
            }
        }
        let kind = consumer.sync.kind;
        let outcome = match self.session.as_mut() {
            Some(session) => session.release_slot(slot, consumer),
            None => SlotReleaseOutcome::Failed(target_lost()),
        };
        let (succeeded, error) = match outcome {
            SlotReleaseOutcome::AlreadyReleased => {
                self.shared.state.lock().ring.complete_release(slot, Some(kind), false);
                return self.pump(turn);
            }
            SlotReleaseOutcome::Released => (true, None),
            SlotReleaseOutcome::Failed(error) => (false, Some(error)),
        };
        let failed = {
            let mut state = self.shared.state.lock();
            state.ring.complete_release(slot, Some(kind), succeeded);
            match error {
                Some(error) if self.session.is_some() && state.lifecycle == RenderSessionState::Attached => {
                    state.lifecycle = RenderSessionState::Failed;
                    state.failure = Some(error);
                    true
                }
                _ => false,
            }
        };
        if failed {
            self.end_demands(FrameDisposition::Failed, turn);
            self.drop_gfx();
            return self.run_queued(turn);
        }
        self.pump(turn);
    }

    /// The host gave up the ring's `slot`, which the session quarantined.
    pub(crate) fn discard_slot(&mut self, slot: usize, turn: &mut Outbox) {
        if let Some(session) = self.session.as_mut() {
            session.discard_slot(slot);
        }
        self.pump(turn);
    }

    /// Renders into `ring` from now on, at `size` logical pixels, after the
    /// map resized.
    pub(crate) fn set_ring(
        &mut self,
        size: Size,
        scale_factor: f64,
        ring: &BorrowedRing,
        turn: &mut Outbox,
    ) -> Result<GpuSync, Error> {
        let latest = self.latest_generation();
        let session = self.session.as_mut().ok_or_else(target_lost)?;
        let (sync, previous) = match session.set_ring(size, scale_factor, ring.clone())? {
            SetRingOutcome::Unchanged(sync) => {
                for (_, seen) in &mut self.waiting {
                    *seen = latest;
                }
                return Ok(sync);
            }
            SetRingOutcome::Replaced { sync, previous } => (sync, previous),
        };
        self.shared.state.lock().ring.on_set_ring(previous.as_ref(), ring);
        self.ring_ready(turn);
        Ok(sync)
    }

    fn ring_ready(&mut self, turn: &mut Outbox) {
        self.parked.extend(self.waiting.drain(..).map(|(pending, _)| pending));
        self.sync_target_state(Some(true));
        self.wake_for_redraw(turn);
        self.shared.queue.post(Worker::still_image_changed);
    }

    // MARK: - Target and renderer operations

    /// Resizes the target, and draws at `scale_factor`, after the map resized.
    pub(crate) fn resize(&mut self, size: Size, scale_factor: f64, turn: &mut Outbox) -> Result<(), Error> {
        let _ = physical_size(size, scale_factor)?;
        let session = self.session.as_mut().ok_or_else(target_lost)?;
        let outcome = session.resize(size, scale_factor, || self.shared.state.lock().ring.prepare_exported_resize());
        match outcome {
            Ok(ResizeOutcome::Unchanged) => Ok(()),
            Ok(ResizeOutcome::Resized { reallocated_exported }) => {
                if reallocated_exported {
                    self.shared.state.lock().ring.on_exported_resized();
                }
                self.sync_target_state(None);
                self.wake_for_redraw(turn);
                Ok(())
            }
            Err(error) => {
                self.fail(error.clone(), turn);
                Err(error)
            }
        }
    }

    /// Gives an exported ring new images of `size` logical pixels at
    /// `scale_factor`, also after a release, and renders the demands that wait.
    pub(crate) fn restore_exported(&mut self, size: Size, scale_factor: f64, turn: &mut Outbox) -> Result<(), Error> {
        let _ = physical_size(size, scale_factor)?;
        let session = self.session.as_mut().ok_or_else(target_lost)?;
        if let Err(error) = session.restore_exported(size, scale_factor) {
            self.fail(error.clone(), turn);
            return Err(error);
        }
        self.shared.state.lock().ring.reset_slots();
        self.ring_ready(turn);
        Ok(())
    }

    /// Lets go of a surface session's surface, or of a ring's textures, and
    /// ends the demands on their way.
    pub(crate) fn release_target(&mut self, demands: u64, turn: &mut Outbox) -> Result<Option<GpuSync>, Error> {
        let sync = self.session.as_mut().ok_or_else(target_lost)?.release_target()?;
        {
            let mut state = self.shared.state.lock();
            state.has_target = false;
            state.redraw_armed = true;
            if let Some(pacing) = state.pacing.as_mut() {
                pacing.clear();
            }
            state.ring.reset_slots();
        }
        self.end_demands_through(demands, FrameDisposition::TargetNotReady, turn);
        Ok(sync)
    }

    /// Presents to `surface` from now on, at `size` logical pixels, after
    /// the map resized.
    pub(crate) fn set_surface(
        &mut self,
        size: Size,
        scale_factor: f64,
        surface: Surface,
        turn: &mut Outbox,
    ) -> Result<(), Error> {
        let _ = physical_size(size, scale_factor)?;
        let waker = super::init::invalidate(&self.events);
        let session = self.session.as_mut().ok_or_else(target_lost)?;
        if !session.local().is_presenting() {
            return Err(Error::unsupported("only a surface target presents to another surface"));
        }
        let replaced = session.set_surface(size, scale_factor, surface, None, &waker, Some(&self.events));
        // Even a failed replacement resizes the previous surface.
        self.sync_target_state(replaced.is_ok().then_some(true));
        if replaced.is_ok() {
            self.wake_for_redraw(turn);
            self.shared.queue.post(Worker::still_image_changed);
        }
        replaced
    }

    pub(crate) fn reduce_memory_use(&mut self) -> Result<(), Error> {
        let events = self.session.as_mut().ok_or_else(target_lost)?.reduce_memory_use();
        self.forward(events);
        Ok(())
    }

    pub(crate) fn clear_data(&mut self, turn: &mut Outbox) -> Result<(), Error> {
        let events = self.session.as_mut().ok_or_else(target_lost)?.clear_data();
        self.forward(events);
        if let Some(still) = &mut self.still {
            still.tried = None;
            self.shared.queue.post(Worker::still_image_changed);
        }
        self.wake_for_redraw(turn);
        Ok(())
    }

    pub(crate) fn read_texture(&mut self) -> Result<PremultipliedImage, Error> {
        self.session.as_mut().ok_or_else(target_lost)?.read_pixels()
    }

    pub(crate) fn query_rendered_features(
        &mut self,
        geometry: &RenderedQueryGeometry,
        options: &RenderedQueryOptions,
    ) -> Result<Vec<Feature>, Error> {
        let (result, events) =
            self.session.as_mut().ok_or_else(target_lost)?.query_rendered_features(geometry, options);
        self.forward(events);
        result
    }

    pub(crate) fn query_source_features(
        &mut self,
        source_id: &str,
        options: &SourceQueryOptions,
    ) -> Result<Vec<Feature>, Error> {
        let (result, events) = self.session.as_mut().ok_or_else(target_lost)?.query_source_features(source_id, options);
        self.forward(events);
        result
    }

    /// Runs `read` on the clusters of the clustered GeoJSON source `source_id`
    /// of the last render, with the children of its cluster `cluster_id`.
    pub(crate) fn cluster<T>(
        &mut self,
        source_id: &str,
        cluster_id: u32,
        read: impl FnOnce(&dyn ClusterQueries, Vec<mln_style::feature::Feature<f64>>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let session = self.session.as_ref().ok_or_else(target_lost)?;
        mln_builtins::query_cluster(session.sources(), source_id, cluster_id, read)
    }
}
