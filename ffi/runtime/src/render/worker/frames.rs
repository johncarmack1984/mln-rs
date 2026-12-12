use std::collections::VecDeque;
use std::sync::atomic::Ordering;

use mln_engine::target::{
    DemandMode, DemandOrigin, FrameDisposition, FrameOutput, FrameResult, OFFSCREEN_NO_PIXELS_MESSAGE, PublishedFrame,
    RingPick, TargetSession,
};
use mln_engine::{RendererEvent, StillImageId, Update};
use mln_style::error::Error;

use super::{MapChannel, Task, Turn, Worker};
use crate::render::session::{DemandGuard, RenderSessionState, SessionShared};

/// A host or paced demand and the work that must land before it can draw.
pub(super) struct PendingDemand {
    mode: DemandMode,
    pub(super) origin: DemandOrigin,
    /// How many caller-driven resizes must land before this frame.
    resizes: u64,
    /// The last map command sent before the demand.
    sequence: u64,
    /// The animation sample the frame needs, or zero if none.
    sample: u64,
    /// The demand's place among the demands that reached the session.
    serial: u64,
    _guard: DemandGuard,
}

pub(super) struct StillDemand {
    request: StillImageId,
    /// A resource was still loading at this generation. Wait for a newer update.
    pub(super) tried: Option<u64>,
}

/// Work that waits for the work sent before it: resizes that haven't
/// landed, and demands that wait for the map's commands.
pub(super) struct Behind {
    /// How many of the session's resizes must land first.
    resizes: u64,
    /// How many demands reached the session before the work.
    demands: u64,
    task: Task,
}

/// The first command after `applied` that a demand in `queue` waits for, or
/// `u64::MAX` for none.
fn first_awaited(queue: &VecDeque<PendingDemand>, applied: u64) -> u64 {
    queue.iter().map(|pending| pending.sequence).filter(|sequence| *sequence > applied).min().unwrap_or(u64::MAX)
}

impl Worker {
    fn resizes_landed(&self) -> u64 {
        match &self.channel {
            MapChannel::Caller(caller) => caller.resizes_landed,
            MapChannel::Core(_) | MapChannel::Unbound => 0,
        }
    }

    /// Whether the resizes and map work that `pending` waits for have landed:
    /// earlier resizes, commands sent before it, and its frame sample.
    fn ran(&self, pending: &PendingDemand, turn: &Turn<'_>) -> bool {
        match &self.channel {
            MapChannel::Core(_) => {
                let Some(entry) = self.core_entry(turn) else { return true };
                let published = entry.published();
                pending.sequence <= published.applied() && pending.sample <= published.sampled()
            }
            MapChannel::Caller(caller) => {
                pending.resizes <= caller.resizes_landed
                    && pending.sequence <= caller.map_applied
                    && pending.sample <= caller.map_sampled
            }
            MapChannel::Unbound => false,
        }
    }

    /// Takes a demand of `origin` in `mode`, which supersedes the demands
    /// with its mode on their way unless it forces a frame.
    #[expect(clippy::too_many_arguments, reason = "the demand, what it waits for, and where its result goes")]
    pub(crate) fn demand(
        &mut self,
        mode: DemandMode,
        origin: DemandOrigin,
        resizes: u64,
        sequence: u64,
        sample: u64,
        guard: DemandGuard,
        turn: &mut Turn<'_>,
    ) {
        if self.torn_down {
            let result = FrameResult::unrendered(origin, FrameDisposition::TargetNotReady, 0);
            return self.shared.publish(result, turn);
        }
        if mode != DemandMode::Force {
            let latest = self.latest_generation(turn);
            let mut keep = |pending: &PendingDemand| {
                if pending.mode != mode {
                    return true;
                }
                self.shared
                    .publish(FrameResult::unrendered(pending.origin, FrameDisposition::Superseded, latest), turn);
                false
            };
            self.parked.retain(&mut keep);
            self.queue.retain(&mut keep);
            self.waiting.retain(|(pending, _)| keep(pending));
        }
        self.demands_received += 1;
        self.queue.push_back(PendingDemand {
            mode,
            origin,
            _guard: guard,
            resizes,
            sequence,
            sample,
            serial: self.demands_received,
        });
        self.pump(turn);
    }

    /// Evaluates the demands whose commands ran, then the demand of a still
    /// image that the map waits for, then the demands whose update came: an
    /// update that the image's frame showed is no news to them.
    pub(crate) fn pump(&mut self, turn: &mut Turn<'_>) {
        if self.torn_down {
            return;
        }
        if !self.is_bound() {
            if self.unbound {
                self.end_demands(FrameDisposition::Failed, turn);
            }
            return self.run_queued(turn);
        }
        while !self.parked.is_empty() {
            let latest = self.latest(turn);
            if self.retargeting() {
                self.run_queued(turn);
                return self.still_image_changed(turn);
            }
            let Some(pending) = self.parked.pop_front() else { break };
            if let Some(pending) = self.evaluate_with(pending, latest.as_ref(), turn) {
                self.parked.push_front(pending);
                self.run_queued(turn);
                return self.still_image_changed(turn);
            }
        }
        self.run_queued(turn);
        self.still_image_changed(turn);
        if self.waiting.is_empty() {
            return;
        }
        let latest = self.latest(turn);
        if self.retargeting() {
            return;
        }
        let generation = latest.as_ref().map_or(0, |update| update.generation);
        let ready: Vec<_> = self.waiting.extract_if(.., |(_, seen)| generation > *seen).collect();
        for (pending, _) in ready {
            if let Some(pending) = self.evaluate_with(pending, latest.as_ref(), turn) {
                self.parked.push_back(pending);
            }
        }
    }

    /// A ring replacement is counted before the map publishes its resize.
    /// Only draw an update sampled before checking this count.
    fn retargeting(&self) -> bool {
        self.shared.state.lock().pending_retargets != 0
    }

    /// Runs the demands whose map commands ran and the work that waits
    /// behind earlier work, in the order they came, until each has to wait.
    pub(super) fn run_queued(&mut self, turn: &mut Turn<'_>) {
        if !matches!(self.channel, MapChannel::Caller(_)) {
            self.run_ready(turn);
            if let Some(entry) = self.core_entry(turn) {
                let awaited = first_awaited(&self.queue, entry.published().applied());
                self.shared.awaited_command.store(awaited, Ordering::SeqCst);
            }
            return;
        }
        if let MapChannel::Caller(caller) = &mut self.channel {
            caller.map_sampled = caller.map_sampled.max(caller.map_published.sampled());
        }
        loop {
            self.run_ready(turn);
            let MapChannel::Caller(caller) = &mut self.channel else { return };
            let awaited = first_awaited(&self.queue, caller.map_applied);
            self.shared.awaited_command.store(awaited, Ordering::SeqCst);
            // The map may have applied the command before it saw our wait,
            // in which case it sent no wake. Check again after publishing it.
            let applied = caller.map_published.applied();
            if awaited == u64::MAX || applied < awaited {
                return;
            }
            caller.map_applied = applied;
        }
    }

    /// Runs what [`run_queued`](Self::run_queued) runs, with the map's
    /// commands that the session knows ran.
    fn run_ready(&mut self, turn: &mut Turn<'_>) {
        loop {
            let front = self.queue.front().map(|pending| (pending.serial, self.ran(pending, turn)));
            let work_first =
                self.behind.front().is_some_and(|behind| front.is_none_or(|(serial, _)| behind.demands < serial));
            let evaluable = !self.torn_down && self.is_bound() && self.parked.is_empty();
            if !work_first && evaluable && front.is_some_and(|(_, ready)| ready) {
                if let Some(pending) = self.queue.pop_front()
                    && let Some(pending) = self.evaluate(pending, turn)
                {
                    self.parked.push_back(pending);
                }
                continue;
            }
            let resizes_landed = self.resizes_landed();
            let waits = |behind: &Behind| {
                behind.resizes > resizes_landed
                    || self.queue.iter().any(|pending| pending.serial <= behind.demands && !self.ran(pending, turn))
            };
            match self.behind.front() {
                Some(behind) if !waits(behind) => {
                    if let Some(behind) = self.behind.pop_front() {
                        (behind.task)(self, turn);
                    }
                }
                _ => return,
            }
        }
    }

    /// Returns the demand if every usable slot is busy.
    fn evaluate(&mut self, pending: PendingDemand, turn: &mut Turn<'_>) -> Option<PendingDemand> {
        let latest = self.latest(turn);
        self.evaluate_with(pending, latest.as_ref(), turn)
    }

    fn evaluate_with(
        &mut self,
        pending: PendingDemand,
        latest: Option<&Update>,
        turn: &mut Turn<'_>,
    ) -> Option<PendingDemand> {
        let origin = pending.origin;
        let generation = latest.map_or(0, |update| update.generation);
        let Some(session) = self.session.as_mut() else {
            let failed = self.shared.state.lock().lifecycle == RenderSessionState::Failed;
            let disposition = if failed { FrameDisposition::Failed } else { FrameDisposition::TargetNotReady };
            self.shared.publish(FrameResult::unrendered(origin, disposition, generation), turn);
            return None;
        };
        if let Some(error) = session.device_lost() {
            self.log_and_fail_device_lost(error, turn);
            self.shared.publish(FrameResult::unrendered(origin, FrameDisposition::Failed, generation), turn);
            return None;
        }
        let draw = match latest {
            Some(update) if pending.mode == DemandMode::Force || session.has_unrendered_change(generation) => {
                let (pick, target_generation) = self.shared.pick_slot();
                match pick {
                    RingPick::Full => return Some(pending),
                    RingPick::Quarantined => Err(FrameDisposition::TargetNotReady),
                    RingPick::Slot(slot) => Ok((update, Some(slot), target_generation)),
                    RingPick::None => Ok((update, None, target_generation)),
                }
            }
            _ if pending.mode == DemandMode::WaitForUpdate => {
                self.waiting.push((pending, generation));
                return None;
            }
            _ => Err(FrameDisposition::NoUpdate),
        };
        let rendered = match draw {
            Ok((update, slot, target_generation)) => {
                self.rendering = Some(pending);
                let output = session.render_into_slot(
                    origin,
                    update,
                    target_generation,
                    slot,
                    false,
                    self.reporting.queued_events(),
                );
                let pending = self.rendering.take();
                let rendered = output.result.disposition == FrameDisposition::Rendered;
                self.publish_output(output, turn);
                drop(pending);
                rendered
            }
            Err(disposition) => {
                self.shared.publish(FrameResult::unrendered(origin, disposition, generation), turn);
                drop(pending);
                false
            }
        };
        // An update arriving while this demand was pending had its wake held back.
        if self.latest_generation(turn) != generation || (rendered && self.map_animating(turn)) {
            self.wake_for_redraw(turn);
        }
        None
    }

    /// The still image that waits for a frame, which the updates that ask
    /// for it carry, or `None`.
    pub(super) fn pending_still_image(&self, turn: &Turn<'_>) -> Option<StillImageId> {
        match &self.channel {
            MapChannel::Core(_) => self.core_entry(turn)?.published().pending_still_image(),
            MapChannel::Caller(caller) => caller.map_published.pending_still_image(),
            MapChannel::Unbound => None,
        }
    }

    /// A still demand ends when its request goes away, renders or fails.
    /// Loading resources need a newer update to retry, but a busy slot or
    /// dropped surface frame can retry the same one. Publish the result before
    /// forwarding events that may complete or fail the request.
    pub(crate) fn still_image_changed(&mut self, turn: &mut Turn<'_>) {
        let pending = self.pending_still_image(turn);
        let origin = DemandOrigin::StillImage;
        if self.still.as_ref().is_some_and(|still| Some(still.request) != pending) {
            self.still = None;
            self.shared.publish(
                FrameResult::unrendered(origin, FrameDisposition::NoUpdate, self.latest_generation(turn)),
                turn,
            );
        }
        let Some(pending) = pending else { return };
        if self.still.is_none() {
            if self.still_rendered.is_some_and(|rendered| pending <= rendered) || !self.can_render() {
                return;
            }
            self.still = Some(StillDemand { request: pending, tried: None });
        }
        if Some(pending) == self.still_failing {
            return;
        }
        let Some(update) = self.latest(turn) else { return };
        if update.parameters.still_image != Some(pending)
            || self.still.as_ref().and_then(|still| still.tried) == Some(update.generation)
            || self.retargeting()
        {
            return;
        }
        let Some(session) = self.session.as_mut() else { return };
        // Beginning a frame can itself reveal a lost device.
        let ready = session.local_mut().ready_for_frame();
        if let Some(error) = session.device_lost() {
            return self.log_and_fail_device_lost(error, turn);
        }
        let unrendered = |disposition| FrameResult::unrendered(origin, disposition, update.generation);
        if !ready {
            if session.local().is_offscreen() {
                self.still = None;
                self.still_rendered = Some(pending);
                self.shared.publish(unrendered(FrameDisposition::NoUpdate), turn);
                let error = Error::invalid_state(OFFSCREEN_NO_PIXELS_MESSAGE);
                self.forward(vec![RendererEvent::ResourceError(error)], turn);
            }
            return;
        }
        let (pick, target_generation) = self.shared.pick_slot();
        let slot = match pick {
            RingPick::Full => return,
            RingPick::Quarantined => {
                self.still = None;
                return self.shared.publish(unrendered(FrameDisposition::TargetNotReady), turn);
            }
            RingPick::None => None,
            RingPick::Slot(slot) => Some(slot),
        };
        let mut frame =
            session.render_into_slot(origin, &update, target_generation, slot, true, self.reporting.queued_events());
        // A failed tile counts as loaded, but the incomplete frame must not
        // become available for acquisition.
        let failed = frame.events.iter().any(|event| match event {
            RendererEvent::ResourceError(_) => true,
            RendererEvent::RenderFrameFinished { error, still_image, .. } => {
                error.is_some() && *still_image == Some(pending)
            }
            _ => false,
        });
        if failed || frame.result.disposition == FrameDisposition::Rendered {
            self.still = None;
            self.still_rendered = Some(pending);
            if failed {
                frame.result = unrendered(FrameDisposition::NoUpdate);
                frame.slot = slot.map(|slot| (slot, None));
            }
            return self.publish_output(frame, turn);
        }
        // A dropped surface frame may retry without a newer update.
        if frame.result.disposition == FrameDisposition::NoUpdate
            && let Some(still) = self.still.as_mut()
        {
            still.tried = Some(update.generation);
        }
        if let Some((slot, published)) = frame.slot {
            self.shared.state.lock().ring.finish_slot(slot, published);
        }
        self.forward(frame.events, turn);
    }

    /// Whether the session can render a frame for a demand of its own: it
    /// attached, has a target, and a ring with a texture it may render into.
    fn can_render(&self) -> bool {
        if self.torn_down || !self.is_bound() || self.session.is_none() {
            return false;
        }
        let state = self.shared.state.lock();
        state.lifecycle == RenderSessionState::Attached && state.has_target && !state.ring.all_quarantined()
    }

    /// Publishes a [`FrameOutput`]: updates graphics-object count, publishes
    /// the frame result and ring slot atomically, then forwards renderer
    /// events to the map.
    fn publish_output(&mut self, output: FrameOutput, turn: &mut Turn<'_>) {
        if output.entered_render {
            let mut state = self.shared.state.lock();
            state.graphics_objects = state.graphics_objects.max(TargetSession::GRAPHICS_OBJECTS);
        }
        self.shared.publish_frame(output.slot, output.result, turn);
        self.forward(output.events, turn);
    }

    /// Ends host demands in delivery order, then the still image. Each guard
    /// remains live until its result is visible to the host.
    pub(super) fn end_demands(&mut self, disposition: FrameDisposition, turn: &mut Turn<'_>) -> bool {
        let latest = self.latest_generation(turn);
        let mut ended_host = false;
        let waiting = self.waiting.drain(..).map(|(pending, _)| pending);
        for pending in self.parked.drain(..).chain(self.queue.drain(..)).chain(waiting) {
            self.shared.publish(FrameResult::unrendered(pending.origin, disposition, latest), turn);
            ended_host = true;
        }
        if self.still.take().is_some() {
            self.shared.publish(FrameResult::unrendered(DemandOrigin::StillImage, disposition, latest), turn);
        }
        ended_host
    }

    /// Ends every demand on its way as a barrier does, then demands the
    /// still image again, if one waits, once the barrier ran.
    pub(crate) fn barrier(&mut self, turn: &mut Turn<'_>) {
        if let Some(pacing) = self.shared.state.lock().pacing.as_mut() {
            pacing.clear_credit();
        }
        let ended = self.end_demands(FrameDisposition::NoUpdate, turn);
        if ended
            && let Some(session) = self.session.as_ref()
            && self.latest(turn).is_some_and(|update| update.generation != session.rendered_update())
        {
            self.wake_for_redraw(turn);
        }
        self.shared.sink.post(Worker::still_image_changed);
    }

    /// Runs `task` after the work sent before it: once `resizes` of the
    /// session's resizes have landed, and the demands that came before it
    /// and wait for the map's commands have rendered or ended.
    pub(crate) fn after_earlier_work(
        &mut self,
        resizes: u64,
        task: impl FnOnce(&mut Worker, &mut Turn<'_>) + Send + 'static,
        turn: &mut Turn<'_>,
    ) {
        if self.behind.is_empty() && self.queue.is_empty() && resizes <= self.resizes_landed() {
            task(self, turn);
            return;
        }
        self.behind.push_back(Behind { resizes, demands: self.demands_received, task: Box::new(task) });
        self.run_queued(turn);
    }

    pub(super) fn resize_landed(&mut self, turn: &mut Turn<'_>) {
        if let MapChannel::Caller(caller) = &mut self.channel {
            caller.resizes_landed += 1;
        }
        self.pump(turn);
    }
}

impl SessionShared {
    /// Picks a slot and reads the target generation that the frame will show.
    fn pick_slot(&self) -> (RingPick, u64) {
        let mut state = self.state.lock();
        (state.ring.pick_slot(), state.generation)
    }

    /// Queues a frame result for the host, and wakes it unless it was woken
    /// since its last drain.
    pub(super) fn publish(&self, result: FrameResult, turn: &mut Turn<'_>) {
        self.publish_frame(None, result, turn);
    }

    /// Publishes a frame: ends the ring `slot` it rendered into, with what
    /// the host may acquire of it, and queues its result as `publish` does.
    /// The slot, the result and the session's frame generation change under
    /// one lock, so a snapshot shows a frame only once its result can be
    /// drained and, in a ring, its slot acquired.
    fn publish_frame(&self, slot: Option<(usize, Option<PublishedFrame>)>, result: FrameResult, turn: &mut Turn<'_>) {
        let wake = {
            let mut state = self.state.lock();
            if let Some((slot, published)) = slot {
                state.ring.finish_slot(slot, published);
            }
            state.frame_generation = state.frame_generation.max(result.frame_generation);
            state.results.push(result);
            let wake = !state.frame_woken;
            state.frame_woken = true;
            wake.then(|| state.frame_wake.clone()).flatten()
        };
        if let Some(wake) = wake {
            turn.push(move || wake());
        }
    }
}
