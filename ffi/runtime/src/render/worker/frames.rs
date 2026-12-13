use std::collections::VecDeque;
use std::sync::atomic::Ordering;

use mln_engine::target::{
    DemandMode, DemandOrigin, FrameBlock, FrameDisposition, FrameOutput, FrameResult, RingPick, RingState,
    StillProgress, TargetSession,
};
use mln_engine::{StillImageId, Update};

use super::{Task, Worker};
use crate::render::session::{PreparedDemand, RenderSessionState, SessionShared};
use crate::render::target::{Driver, run_wake};
use crate::runtime::Outbox;

/// A host or paced demand and the work that must land before it can draw.
pub(super) struct PendingDemand {
    pub(super) demand: PreparedDemand,
    /// The demand's place among the demands that reached the session.
    serial: u64,
    /// A retry follows a pending replacement even if it has to rejoin the
    /// command queue. A first attempt keeps the target order at submission.
    retry: bool,
}

pub(super) struct StillDemand {
    request: StillImageId,
    serial: u64,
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
    queue.iter().map(|pending| pending.demand.sequence).filter(|sequence| *sequence > applied).min().unwrap_or(u64::MAX)
}

impl Worker {
    /// A demand supersedes those with the same mode unless it forces a frame.
    pub(crate) fn demand(&mut self, demand: PreparedDemand, turn: &mut Outbox) {
        if self.torn_down {
            let result = FrameResult::unrendered(demand.origin, FrameDisposition::TargetNotReady, 0);
            return self.shared.publish(result, turn);
        }
        if demand.mode != DemandMode::Force {
            let latest = self.latest_generation();
            let mut keep = |pending: &PendingDemand| {
                if pending.demand.mode != demand.mode {
                    return true;
                }
                self.shared.publish(
                    FrameResult::unrendered(pending.demand.origin, FrameDisposition::Superseded, latest),
                    turn,
                );
                false
            };
            self.parked.retain(&mut keep);
            self.queue.retain(&mut keep);
            self.waiting.retain(|(pending, _)| keep(pending));
        }
        self.demands_received += 1;
        self.queue.push_back(PendingDemand { demand, serial: self.demands_received, retry: false });
        self.pump(turn);
    }

    /// Evaluates the demands whose commands ran, then the demand of a still
    /// image that the map waits for, then the demands whose update came: an
    /// update that the image's frame showed is no news to them.
    pub(crate) fn pump(&mut self, turn: &mut Outbox) {
        if self.torn_down {
            return;
        }
        if self.channel.is_none() {
            if self.unbound {
                self.end_demands(FrameDisposition::Failed, turn);
            }
            return self.run_queued(turn);
        }
        while !self.yielding
            && let Some(pending) = self.parked.pop_front()
        {
            if let Some(pending) = self.evaluate(pending, turn) {
                self.parked.push_front(pending);
                self.run_queued(turn);
                return self.still_image_changed(turn);
            }
        }
        self.run_queued(turn);
        self.still_image_changed(turn);
        if self.yielding || self.waiting.is_empty() {
            return;
        }
        let latest = self.latest();
        if self.retargeting() {
            return;
        }
        let generation = latest.as_ref().map_or(0, |update| update.generation);
        while !self.yielding {
            let Some((pending, _)) = self.waiting.extract_if(.., |(_, seen)| generation > *seen).next() else {
                break;
            };
            if let Some(pending) = self.evaluate_with(pending, latest.as_ref(), turn) {
                self.parked.push_back(pending);
            }
        }
    }

    /// Sample the update first. Once a ring replacement is queued or the map
    /// starts resizing, waiting and parked demands hold off for the new target.
    fn retargeting(&self) -> bool {
        let state = self.shared.state.lock();
        // The counts can diverge for a dropped or abandoned resize only when the session is ending.
        state.pending_retargets != 0 || state.resizes_started > self.resizes_landed
    }

    /// Runs the demands whose map commands ran and the work that waits
    /// behind earlier work, in the order they came, until each has to wait.
    pub(super) fn run_queued(&mut self, turn: &mut Outbox) {
        if self.channel.is_none() && !self.unbound {
            return;
        }
        while !self.yielding {
            let applied = self.channel.as_ref().map_or(0, |channel| channel.published.applied());
            let sampled = self.channel.as_ref().map_or(0, |channel| channel.published.sampled());
            self.run_ready(applied, sampled, turn);
            let Some(channel) = &self.channel else { return };
            let awaited = first_awaited(&self.queue, applied);
            self.shared.awaited_command.store(awaited, Ordering::SeqCst);
            // The map may have applied the command before it saw our wait,
            // in which case it sent no wake. Check again after publishing it.
            if awaited == u64::MAX || channel.published.applied() < awaited {
                return;
            }
        }
    }

    /// Runs what [`run_queued`](Self::run_queued) runs, with the map's
    /// commands that the session knows ran.
    fn run_ready(&mut self, applied: u64, sampled: u64, turn: &mut Outbox) {
        // Use one snapshot for both the demand and work behind it: a
        // concurrent publication mustn't let the latter overtake the former.
        while !self.yielding {
            let ran = |demand: &PreparedDemand| {
                demand.resizes <= self.resizes_landed && demand.sequence <= applied && demand.sample <= sampled
            };
            let front = self.queue.front().map(|pending| (pending.serial, ran(&pending.demand)));
            let work_first =
                self.behind.front().is_some_and(|behind| front.is_none_or(|(serial, _)| behind.demands < serial));
            let evaluable = !self.torn_down && self.channel.is_some() && self.parked.is_empty();
            if !work_first && evaluable && front.is_some_and(|(_, ready)| ready) {
                if let Some(pending) = self.queue.pop_front()
                    && let Some(pending) = self.evaluate(pending, turn)
                {
                    self.parked.push_back(pending);
                }
                continue;
            }
            let resizes_landed = self.resizes_landed;
            let waits = |behind: &Behind| {
                behind.resizes > resizes_landed
                    || self.queue.iter().any(|pending| pending.serial <= behind.demands && !ran(&pending.demand))
            };
            match self.behind.front() {
                Some(behind) if !waits(behind) => {
                    if let Some(behind) = self.behind.pop_front() {
                        // Keep later demands on the worker so panic recovery can fail them.
                        (behind.task)(self, behind.demands, turn);
                        if self.queue.back().is_some_and(|pending| pending.serial > behind.demands) {
                            self.yielding = self.shared.driver == Driver::CoreWorker;
                        }
                    }
                }
                _ => return,
            }
        }
    }

    /// Returning a slot can move a parked demand back to the command
    /// queue. Both paths must wait for any replacement already in flight.
    fn evaluate(&mut self, pending: PendingDemand, turn: &mut Outbox) -> Option<PendingDemand> {
        let latest = self.latest();
        if pending.retry && self.session.is_some() && self.retargeting() {
            return Some(pending);
        }
        self.evaluate_with(pending, latest.as_ref(), turn)
    }

    fn evaluate_with(
        &mut self,
        mut pending: PendingDemand,
        latest: Option<&Update>,
        turn: &mut Outbox,
    ) -> Option<PendingDemand> {
        let origin = pending.demand.origin;
        let generation = latest.map_or(0, |update| update.generation);
        let Some(session) = self.session.as_mut() else {
            let failed = self.shared.state.lock().lifecycle == RenderSessionState::Failed;
            let disposition = if failed { FrameDisposition::Failed } else { FrameDisposition::TargetNotReady };
            self.shared.publish(FrameResult::unrendered(origin, disposition, generation), turn);
            return None;
        };
        let mode = pending.demand.mode;
        pending.retry = true;
        self.rendering = Some(pending);
        let attempt =
            session.render_frame(origin, mode, latest, |draw| self.shared.pick_slot(draw), Some(&self.events));
        let rendered = match attempt {
            Err(FrameBlock::RingFull) => return self.rendering.take(),
            Err(FrameBlock::WaitForUpdate(_)) => {
                self.waiting.push((self.rendering.take()?, generation));
                return None;
            }
            Err(FrameBlock::DeviceLost(error)) => {
                self.log_and_fail_device_lost(&error, turn);
                return None;
            }
            Ok(output) => {
                let rendered = output.result.disposition == FrameDisposition::Rendered;
                self.publish_output(output, turn);
                rendered
            }
        };
        self.rendering = None;
        // An update arriving while this demand was pending had its wake held back.
        if self.latest_generation() != generation || (rendered && self.map_animating()) {
            self.wake_for_redraw(turn);
        }
        None
    }

    /// The still image that waits for a frame, which the updates that ask
    /// for it carry, or `None`.
    pub(super) fn pending_still_image(&self) -> Option<StillImageId> {
        self.channel.as_ref()?.reader.pending_still_image()
    }

    /// Reconcile the worker's demand with the map's published request.
    /// A host frame can discover device loss ahead of the still's own wake.
    pub(super) fn sync_still(&mut self, pending: Option<StillImageId>, turn: &mut Outbox) -> Option<StillImageId> {
        let origin = DemandOrigin::StillImage;
        if self.still.as_ref().is_some_and(|still| Some(still.request) != pending) {
            self.still = None;
            self.shared
                .publish(FrameResult::unrendered(origin, FrameDisposition::NoUpdate, self.latest_generation()), turn);
        }
        pending.filter(|id| self.still_rendered.is_none_or(|rendered| *id > rendered))
    }

    /// Register a demand even if a terminal failure prevents drawing it.
    pub(super) fn begin_still(&mut self, request: StillImageId) {
        if self.still.is_none() {
            self.demands_received += 1;
            self.still = Some(StillDemand { request, serial: self.demands_received, tried: None });
        }
    }

    /// A still demand ends when its request goes away, renders or fails.
    /// Loading resources need a newer update to retry, but a busy slot or
    /// dropped surface frame can retry the same one. Publish the result before
    /// forwarding events that may complete or fail the request.
    pub(crate) fn still_image_changed(&mut self, turn: &mut Outbox) {
        let pending = self.pending_still_image();
        if self.yielding {
            if pending.is_some() || self.still.is_some() {
                self.shared.queue.post(Worker::still_image_changed);
            }
            return;
        }
        let Some(pending) = self.sync_still(pending, turn) else { return };
        if self.still.is_none() && !self.can_render() {
            return;
        }
        self.begin_still(pending);
        let origin = DemandOrigin::StillImage;
        if Some(pending) == self.still_failing {
            return;
        }
        let Some(update) = self.latest() else { return };
        if update.parameters.still_image != Some(pending)
            || self.still.as_ref().and_then(|still| still.tried) == Some(update.generation)
            || self.retargeting()
        {
            return;
        }
        let Some(session) = self.session.as_mut() else { return };
        let mut frame = match session.render_frame(
            origin,
            DemandMode::Force,
            Some(&update),
            |draw| self.shared.pick_slot(draw),
            Some(&self.events),
        ) {
            Err(FrameBlock::DeviceLost(error)) => return self.log_and_fail_device_lost(&error, turn),
            Err(FrameBlock::RingFull | FrameBlock::WaitForUpdate(_)) => return,
            Ok(frame) => frame,
        };
        match frame.still {
            StillProgress::Finished | StillProgress::WaitForTarget => {
                self.still = None;
                // A new target can still satisfy a request that lost its ring.
                if frame.still == StillProgress::Finished {
                    self.still_rendered = Some(pending);
                }
                return self.publish_output(frame, turn);
            }
            StillProgress::WaitForUpdate => {
                if let Some(still) = self.still.as_mut() {
                    still.tried = Some(update.generation);
                }
            }
            StillProgress::Retry => {}
        }
        self.yielding = frame.entered_render && self.shared.driver == Driver::CoreWorker;
        frame.finish_slot(&mut self.shared.state.lock().ring);
        self.forward(frame.events);
    }

    /// Whether the session can render a frame for a demand of its own: it
    /// attached, has a target, and a ring with a texture it may render into.
    fn can_render(&self) -> bool {
        if self.torn_down || self.channel.is_none() || self.session.is_none() {
            return false;
        }
        let state = self.shared.state.lock();
        state.lifecycle == RenderSessionState::Attached && state.has_target && !state.ring.all_quarantined()
    }

    /// Publishes a [`FrameOutput`]: updates graphics-object count, publishes
    /// the frame result and ring slot atomically, then forwards renderer
    /// events to the map.
    fn publish_output(&mut self, mut output: FrameOutput, turn: &mut Outbox) {
        if output.entered_render {
            self.yielding = self.shared.driver == Driver::CoreWorker;
            let mut state = self.shared.state.lock();
            state.graphics_objects = state.graphics_objects.max(TargetSession::GRAPHICS_OBJECTS);
        }
        let events = std::mem::take(&mut output.events);
        self.shared.publish_frame(turn, |ring| {
            output.finish_slot(ring);
            output.result
        });
        self.forward(events);
    }

    /// Ends host demands in delivery order, then the still image. Each guard
    /// remains live until its result is visible to the host.
    pub(super) fn end_demands(&mut self, disposition: FrameDisposition, turn: &mut Outbox) {
        self.end_demands_through(self.demands_received, disposition, turn);
    }

    pub(super) fn end_demands_through(
        &mut self,
        serial: u64,
        disposition: FrameDisposition,
        turn: &mut Outbox,
    ) -> bool {
        let latest = self.latest_generation();
        let mut ended_host = false;
        // Later host demands cannot reach parked or waiting before the deferred work runs.
        let earlier = self.queue.partition_point(|pending| pending.serial <= serial);
        let waiting = self.waiting.drain(..).map(|(pending, _)| pending);
        for pending in self.parked.drain(..).chain(self.queue.drain(..earlier)).chain(waiting) {
            self.shared.publish(FrameResult::unrendered(pending.demand.origin, disposition, latest), turn);
            ended_host = true;
        }
        if self.still.take_if(|still| still.serial <= serial).is_some() {
            self.shared.publish(FrameResult::unrendered(DemandOrigin::StillImage, disposition, latest), turn);
        }
        ended_host
    }

    /// Ends demands that preceded the barrier, then demands the
    /// still image again, if one waits, once the barrier ran.
    pub(crate) fn barrier(&mut self, demands: u64, turn: &mut Outbox) {
        if let Some(pacing) = self.shared.state.lock().pacing.as_mut() {
            pacing.clear_credit();
        }
        let ended = self.end_demands_through(demands, FrameDisposition::NoUpdate, turn);
        if ended
            && let Some(session) = self.session.as_ref()
            && self.latest().is_some_and(|update| update.generation != session.rendered_update())
        {
            self.wake_for_redraw(turn);
        }
        self.shared.queue.post(Worker::still_image_changed);
    }

    /// Runs `task` after the work sent before it: once `resizes` of the
    /// session's resizes have landed, and the demands that came before it
    /// and wait for the map's commands have rendered or ended.
    pub(crate) fn after_earlier_work(
        &mut self,
        resizes: u64,
        task: impl FnOnce(&mut Worker, u64, &mut Outbox) + Send + 'static,
        turn: &mut Outbox,
    ) {
        if self.channel.is_some() && self.behind.is_empty() && self.queue.is_empty() && resizes <= self.resizes_landed {
            task(self, self.demands_received, turn);
            return;
        }
        self.behind.push_back(Behind { resizes, demands: self.demands_received, task: Box::new(task) });
        self.run_queued(turn);
    }

    pub(super) fn resize_landed(&mut self, turn: &mut Outbox) {
        self.resizes_landed += 1;
        self.pump(turn);
    }
}

impl SessionShared {
    /// Picks a slot and reads the target generation that the frame will show.
    fn pick_slot(&self, draw: bool) -> (RingPick, u64) {
        let mut state = self.state.lock();
        (state.ring.pick_slot(draw), state.generation)
    }

    /// Queues a frame result for the host, and wakes it unless it was woken
    /// since its last drain.
    pub(super) fn publish(&self, result: FrameResult, turn: &mut Outbox) {
        self.publish_frame(turn, |_| result);
    }

    /// Publishes a frame: ends the ring `slot` it rendered into, with what
    /// the host may acquire of it, and queues its result as `publish` does.
    /// The slot, the result and the session's frame generation change under
    /// one lock, so a snapshot shows a frame only once its result can be
    /// drained and, in a ring, its slot acquired.
    fn publish_frame(&self, turn: &mut Outbox, finish: impl FnOnce(&mut RingState) -> FrameResult) {
        let wake = {
            let mut state = self.state.lock();
            let result = finish(&mut state.ring);
            state.frame_generation = state.frame_generation.max(result.frame_generation);
            state.results.push(result);
            let wake = !state.frame_woken;
            state.frame_woken = true;
            wake.then(|| state.frame_wake.clone()).flatten()
        };
        if let Some(wake) = wake {
            turn.push(move || run_wake(wake));
        }
    }
}
