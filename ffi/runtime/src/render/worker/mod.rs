//! A render session's worker: its renderer, its frame demands, and the work
//! that the handle sends it.
//!
//! The driver services the same queue on the runtime or host thread.

mod frames;
mod init;
mod ops;

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mln_engine::exec::queue::{PostEffect, Queue};
use mln_engine::target::{FrameDisposition, FrameResult, LocalTarget, TargetSession};
use mln_engine::{RendererEvent, RendererEvents, StillImageId, Update, UpdateReader};
use mln_style::error::Error;

use self::frames::{Behind, PendingDemand, StillDemand};
pub(crate) use self::init::Init;
#[cfg(target_family = "wasm")]
pub(crate) use self::init::{cancel_preparing, prepare};
use super::session::{RedrawAction, RenderSessionState, SessionShared, WorkId};
use super::target::{Driver, Wake, run_wake};
use crate::completion::Resolver;
use crate::log_target;
use crate::map::Published as MapPublished;
use crate::runtime::Outbox;

/// The driver's queue. Each task runs under the graphics gate and delivers
/// its replies and wakes after unlocking.
#[derive(Clone, Default)]
pub(crate) struct SessionQueue(Queue<Worker>);

impl SessionQueue {
    pub(crate) fn set_waker(&self, wake: Option<Wake>) {
        self.0.set_waker(wake);
    }

    pub(crate) fn wake(&self) {
        self.0.wake();
    }

    pub(crate) fn close(&self) {
        self.0.close();
    }

    pub(crate) fn run_one(&self, worker: &mut Worker) {
        self.0.run_one(worker);
    }

    pub(super) fn has_pending(&self) -> bool {
        self.0.has_pending()
    }

    pub(crate) fn post(&self, task: impl FnOnce(&mut Worker, &mut Outbox) + Send + 'static) {
        self.0.post(move |worker| worker.run(task));
    }

    pub(crate) fn post_deferred(&self, task: impl FnOnce(&mut Worker, &mut Outbox) + Send + 'static) -> PostEffect {
        self.0.post_deferred(move |worker| worker.run(task))
    }
}

/// Work for a session's worker and the last demand serial that precedes it.
type Task = Box<dyn FnOnce(&mut Worker, u64, &mut Outbox) + Send>;

/// Tells the session's thread that a resize sent to the map has
/// landed: [`land`](Self::land) when the resize reaches the session, or on
/// drop when it never does.
pub(crate) struct ResizeLanding(Option<SessionQueue>);

impl ResizeLanding {
    pub(crate) fn new(queue: SessionQueue) -> Self {
        ResizeLanding(Some(queue))
    }

    pub(crate) fn land(mut self, worker: &mut Worker, turn: &mut Outbox) {
        self.0 = None;
        worker.resize_landed(turn);
    }
}

impl Drop for ResizeLanding {
    fn drop(&mut self) {
        if let Some(queue) = self.0.take() {
            queue.post(Worker::resize_landed);
        }
    }
}

/// The updates and command progress the map publishes, and where its
/// renderer sends events back.
struct MapChannel {
    reader: UpdateReader,
    map_events: RendererEvents,
    update_scheduled: Arc<AtomicBool>,
    published: Arc<MapPublished>,
}

/// A render session's worker.
pub(crate) struct Worker {
    /// Replies and wakes from the last task, for delivery after the driver
    /// unlocks and the runtime publishes the renderer's reports.
    pub(super) outbox: Outbox,
    shared: Arc<SessionShared>,
    /// Single-threaded render-target session, `None` once build failed or
    /// after teardown.
    session: Option<TargetSession>,
    events: RendererEvents,
    channel: Option<MapChannel>,
    resizes_landed: u64,
    /// The demands in the order they came, each waiting until the map ran
    /// the commands sent before it.
    queue: VecDeque<PendingDemand>,
    /// Demands waiting for an update newer than the one they saw.
    waiting: Vec<(PendingDemand, u64)>,
    /// Demands waiting for a ring slot, in arrival order.
    parked: VecDeque<PendingDemand>,
    /// Keep the guard through panic recovery until the failure is published.
    rendering: Option<PendingDemand>,
    /// Core tasks leave draws after a frame or barrier to another turn.
    yielding: bool,
    still: Option<StillDemand>,
    still_rendered: Option<StillImageId>,
    still_failing: Option<StillImageId>,
    torn_down: bool,
    /// Whether the map refused to bind the session, which then never gets
    /// an update to render.
    unbound: bool,
    /// Whether the session ended: its worker has no more work for it.
    pub(crate) finished: bool,
    /// Counts host, paced and still demands that reached the session.
    demands_received: u64,
    /// The work that waits for the work sent before it, in the order sent.
    behind: VecDeque<Behind>,
    /// The target that a teardown keeps while views name their sync
    /// objects, until the last view ends.
    viewed: Option<LocalTarget>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.drop_gfx();
    }
}

fn target_lost() -> Error {
    Error::target_lost("the render session lost its renderer")
}

impl Worker {
    fn run(&mut self, task: impl FnOnce(&mut Worker, &mut Outbox)) {
        let shared = Arc::clone(&self.shared);
        let mut outbox = std::mem::take(&mut self.outbox);
        {
            let _gate = shared.gate.lock();
            let ran = mln_engine::exec::panic::catch(|| {
                if !self.torn_down && shared.state.lock().lifecycle == RenderSessionState::Abandoned {
                    self.tear_down(&mut outbox);
                }
                task(self, &mut outbox);
                if self.yielding
                    && !self.torn_down
                    && (!self.parked.is_empty()
                        || !self.queue.is_empty()
                        || !self.behind.is_empty()
                        || !self.waiting.is_empty())
                {
                    self.shared.queue.post(Worker::pump);
                }
            });
            if let Err(message) = ran {
                self.fail_after_panic(&message, &mut outbox);
            }
        }
        self.yielding = false;
        self.outbox = outbox;
    }

    fn new(shared: Arc<SessionShared>, init: Init) -> Worker {
        let mut outbox = Outbox::default();
        let events = RendererEvents::new();
        let queue = shared.queue.clone();
        events.set_waker(Some(Arc::new(move || queue.post(Worker::forward_events))));
        let needs_renderer = shared.state.lock().needs_renderer(shared.driver);
        let built = needs_renderer.then(|| match mln_engine::exec::panic::catch(|| init.build(&events)) {
            Ok(result) => result,
            Err(message) => {
                tracing::error!(
                    target: log_target::CRASH,
                    error = message,
                    "The render session stopped after a panic in the library"
                );
                Err(Error::failed(format!("the render session stopped after a panic in the library: {message}")))
            }
        });
        let session = match built {
            Some(Ok(session)) => {
                let mut state = shared.state.lock();
                state.graphics_objects = TargetSession::GRAPHICS_OBJECTS - 1;
                state.abandon_keeps_graphics = session.local().device().abandon_keeps_graphics();
                drop(state);
                Some(session)
            }
            Some(Err(error)) => {
                let attach = {
                    let mut state = shared.state.lock();
                    if state.lifecycle == RenderSessionState::Attaching {
                        state.lifecycle = RenderSessionState::Failed;
                    }
                    state.failure = Some(error.clone());
                    state.attach.take()
                };
                if let Some(attach) = attach {
                    outbox.resolve(attach, Err(error));
                }
                None
            }
            None => None,
        };
        Worker {
            outbox,
            shared,
            session,
            events,
            channel: None,
            resizes_landed: 0,
            queue: VecDeque::new(),
            waiting: Vec::new(),
            parked: VecDeque::new(),
            rendering: None,
            yielding: false,
            still: None,
            still_rendered: None,
            still_failing: None,
            torn_down: false,
            unbound: false,
            finished: false,
            demands_received: 0,
            behind: VecDeque::new(),
            viewed: None,
        }
    }

    /// The completion of the work `id`, unless an abandon completed it.
    pub(crate) fn take_work<T: Send + 'static>(&self, id: WorkId) -> Option<Resolver<T>> {
        self.shared.take_work(id)
    }

    // MARK: - The map

    /// Connects the worker to its map and reports the attach before a
    /// subsequent task runs the demands and operations waiting for it.
    pub(crate) fn bound(
        &mut self,
        reader: UpdateReader,
        events: RendererEvents,
        published: Arc<MapPublished>,
        turn: &mut Outbox,
    ) {
        if self.torn_down {
            return;
        }
        let update_scheduled = Arc::new(AtomicBool::new(false));
        let scheduled = Arc::clone(&update_scheduled);
        let queue = self.shared.queue.clone();
        // A caller-driven session's thread runs only when the host services
        // it, which the host may do only once it knows to draw, so the map's
        // thread tells it of the update.
        let redraw = (self.shared.driver == Driver::CallerThread).then(|| Arc::downgrade(&self.shared));
        reader.set_waker(Some(Arc::new(move || {
            if let Some(wake) =
                redraw.as_ref().and_then(std::sync::Weak::upgrade).and_then(|shared| shared.take_redraw_wake())
            {
                run_wake(wake);
            }
            if !scheduled.swap(true, Ordering::SeqCst) {
                queue.post(Worker::on_update);
            }
        })));
        self.channel = Some(MapChannel { reader, map_events: events, update_scheduled, published });
        let attach = {
            let mut state = self.shared.state.lock();
            if state.lifecycle == RenderSessionState::Attaching {
                state.lifecycle = RenderSessionState::Attached;
            }
            state.attach.take()
        };
        if let Some(attach) = attach {
            turn.resolve(attach, Ok(()));
        }
        // A new session has the map's latest update to draw.
        if self.session.is_some() && self.latest().is_some() {
            self.wake_for_redraw(turn);
        }
        // The demands that came while the session attached wait for the
        // attach to complete, which the outbox delivers once this task ends,
        // so they render in a task of their own.
        self.shared.queue.post(Worker::pump);
    }

    /// The map couldn't bind the session.
    pub(crate) fn bind_failed(&mut self, error: Error, turn: &mut Outbox) {
        let attach = {
            let mut state = self.shared.state.lock();
            if state.lifecycle == RenderSessionState::Attaching {
                state.lifecycle = RenderSessionState::Failed;
                state.failure = Some(error.clone());
            }
            state.attach.take()
        };
        self.unbound = true;
        if let Some(attach) = attach {
            turn.resolve(attach, Err(error));
        }
        self.drop_gfx();
        self.shared.queue.post(Worker::pump);
    }

    /// The map published an update.
    fn on_update(&mut self, turn: &mut Outbox) {
        if let Some(channel) = &self.channel {
            channel.update_scheduled.store(false, Ordering::SeqCst);
        }
        self.pump(turn);
        // A demand that is already queued or parked answers this update once
        // its map work lands; waking for a redraw meanwhile would disarm
        // `redraw_armed` and make a frame pacer demand a duplicate frame.
        if let Some(session) = self.session.as_ref()
            && self.queue.is_empty()
            && self.parked.is_empty()
            && self.latest().is_some_and(|update| update.generation != session.rendered_update())
        {
            self.wake_for_redraw(turn);
        }
    }

    /// Tells the host that the map has something new to draw, unless it was
    /// told since its last demand, or the session has no target. When a paced
    /// session has an unspent refresh credit, runs the demand inline so work
    /// queued behind this task (such as a barrier) sees the frame.
    fn wake_for_redraw(&mut self, turn: &mut Outbox) {
        match self.shared.take_redraw_action() {
            Some(RedrawAction::Wake(wake)) => turn.push(move || run_wake(wake)),
            Some(RedrawAction::Demand { demand, follow_up }) => {
                turn.push(move || run_wake(follow_up));
                self.demand(demand, turn);
            }
            None => {}
        }
    }

    fn latest(&self) -> Option<Update> {
        self.channel.as_ref()?.reader.latest()
    }

    fn latest_generation(&self) -> u64 {
        self.channel.as_ref().map_or(0, |channel| channel.reader.generation())
    }

    fn map_animating(&self) -> bool {
        self.channel.as_ref().is_some_and(|channel| channel.published.animating())
    }

    /// Passes the renderer's events on to the map. The renderer asks for an
    /// update when something arrives for its tiles: it takes it in now, so
    /// that the work it starts runs before the next frame.
    fn forward_events(&mut self, _: &mut Outbox) {
        if let Some(renderer) = self.session.as_mut().and_then(|s| s.local_mut().renderer_mut()) {
            renderer.receive_tiles();
        }
        self.forward(self.events.take());
    }

    fn forward(&mut self, events: Vec<RendererEvent>) {
        if events.is_empty() {
            return;
        }
        // The map fails the still image that waits when it takes a resource
        // error, so a frame for that image drawn before the map says so would
        // show a failed image.
        if events.iter().any(|event| matches!(event, RendererEvent::ResourceError(_))) {
            self.still_failing = self.pending_still_image();
        }
        if let Some(channel) = &self.channel {
            for event in events {
                channel.map_events.push(event);
            }
        }
    }

    // MARK: - Failure and lifecycle

    /// Logs device loss and fails the attached session.
    pub(super) fn log_and_fail_device_lost(&mut self, error: &Error, turn: &mut Outbox) {
        if self.fail(error.clone(), turn) {
            tracing::error!(target: log_target::RENDER, error = %error.message(), "The render session's device was lost");
        }
    }

    /// Fails the attached session with `error`, ending the demands on their
    /// way, and lets go of its renderer and target.
    fn fail(&mut self, error: Error, turn: &mut Outbox) -> bool {
        let pending = {
            let mut state = self.shared.state.lock();
            if self.session.is_none() || state.lifecycle != RenderSessionState::Attached {
                drop(state);
                self.finish_rendering(FrameDisposition::TargetNotReady, turn);
                return false;
            }
            state.lifecycle = RenderSessionState::Failed;
            state.failure = Some(error.clone());
            // Snapshot the request at the transition, before exposing Failed.
            self.pending_still_image()
        };
        self.finish_rendering(FrameDisposition::Failed, turn);
        let pending = self.sync_still(pending, turn);
        if let Some(request) = pending {
            self.begin_still(request);
        }
        self.end_demands(FrameDisposition::Failed, turn);
        if let Some(request) = pending {
            self.forward(vec![RendererEvent::StillImageFailed { request, error }]);
        }
        self.drop_gfx();
        let map = self.shared.state.lock().map.clone();
        if let Some(map) = map {
            map.clear_gpu_frames(self.shared.id).finish();
        }
        self.run_queued(turn);
        true
    }

    // Even if detach already claimed the session, finish the demand in hand
    // before the rest of the queue. Parking it again would prevent detach.
    fn finish_rendering(&mut self, disposition: FrameDisposition, turn: &mut Outbox) {
        if let Some(pending) = self.rendering.take() {
            let result = FrameResult::unrendered(pending.demand.origin, disposition, self.latest_generation());
            self.shared.publish(result, turn);
        }
    }

    /// Fails the session after a panic in its work, a bug in the library:
    /// it lets go of its renderer and target, which the panic may have left
    /// half-changed, and ends the attach and the demands on their way. A
    /// detach or release still ends the session.
    fn fail_after_panic(&mut self, message: &str, turn: &mut Outbox) {
        self.yielding = false;
        let error = Error::failed(format!("the render session stopped after a panic in the library: {message}"));
        tracing::error!(target: log_target::CRASH, error = message, "The render session stopped after a panic in the library");
        let attach = {
            let mut state = self.shared.state.lock();
            if matches!(state.lifecycle, RenderSessionState::Attaching | RenderSessionState::Attached) {
                state.lifecycle = RenderSessionState::Failed;
                state.failure = Some(error.clone());
            }
            state.attach.take()
        };
        if let Some(attach) = attach {
            turn.resolve(attach, Err(error));
        }
        // A second panic, such as a layer panicking during teardown, must
        // not strand a barrier or detach waiting behind the failed frame.
        let _ = mln_engine::exec::panic::catch(|| {
            self.finish_rendering(FrameDisposition::Failed, turn);
            self.end_demands(FrameDisposition::Failed, turn);
        });
        let _ = mln_engine::exec::panic::catch(|| self.drop_gfx());
        let _ = mln_engine::exec::panic::catch(|| self.run_queued(turn));
    }

    /// Lets go of the map's updates and the graphics objects, and ends the
    /// demands on their way.
    fn tear_down(&mut self, turn: &mut Outbox) {
        // A custom layer can panic during teardown. The driver must still
        // finish the detach or abandon and retire the session's wakes.
        if let Err(message) = mln_engine::exec::panic::catch(|| self.tear_down_inner(turn)) {
            self.fail_after_panic(&message, turn);
        }
    }

    fn tear_down_inner(&mut self, turn: &mut Outbox) {
        self.end_demands(FrameDisposition::TargetNotReady, turn);
        self.torn_down = true;
        self.events.set_waker(None);
        self.forward_events(turn);
        self.channel = None;
        let attach = self.shared.state.lock().attach.take();
        if let Some(attach) = attach {
            turn.resolve(attach, Err(Error::target_lost("the render session ended before it attached")));
        }
        self.drop_gfx();
    }

    /// Lets go of the renderer and its target: frees them, unless the
    /// session keeps them until the process exits. While a view is open on
    /// one of the ring's frames, the target and its backend stay until the
    /// last view ends.
    fn drop_gfx(&mut self) {
        let Some(session) = self.session.take() else { return };
        let (keep, viewed, abandoned) = {
            let mut state = self.shared.state.lock();
            state.graphics_objects = 0;
            state.views_closed = true;
            state.viewed_teardown = state.views != 0 && !state.keep_graphics;
            (state.keep_graphics, state.viewed_teardown, state.lifecycle == RenderSessionState::Abandoned)
        };
        if keep {
            session.abandon(true);
        } else if viewed {
            self.viewed = Some(session.tear_down_keeping_target(abandoned));
        } else if abandoned {
            session.abandon(false);
        }
    }

    /// The last view of the session's frames ended: lets go of the target
    /// that a teardown kept for it. Once dropped, `is_done()` becomes true and
    /// the driver drops the worker.
    pub(crate) fn release_viewed(&mut self) {
        let _ = self.viewed.take();
        self.shared.lease.revoke();
    }

    /// Shutdown can overtake the detach queued by a driver's own callback.
    /// Retire the renderer now, keeping the target until its last view ends.
    pub(super) fn shut_down(&mut self) -> bool {
        if !self.finished {
            self.run(Worker::detach);
            self.outbox.send();
        }
        self.viewed.is_some()
    }

    /// Whether the session's worker is done with it: the session ended, and
    /// no view keeps its target.
    pub(crate) fn is_done(&self) -> bool {
        self.finished && self.viewed.is_none()
    }

    /// Lets go of the session on its thread.
    pub(crate) fn close(mut self, outbox: &mut Outbox) {
        if !self.torn_down {
            self.tear_down(outbox);
        }
    }

    /// Detaches the session: it lets go of its graphics objects and its map,
    /// and ends, without waiting for the map's thread, which a host's
    /// completion may hold. The map unbinds the session before it binds
    /// another.
    pub(crate) fn detach(&mut self, turn: &mut Outbox) {
        self.tear_down(turn);
        let map = self.shared.state.lock().map.clone();
        if let Some(map) = map {
            map.unbind_session(self.shared.id).finish();
        }
        self.finish(turn);
    }

    /// Ends the session: it lets go of the map and wakes, and completes the
    /// detach and the releases.
    pub(crate) fn finish(&mut self, turn: &mut Outbox) {
        let (waiters, map, wakes) = {
            let mut state = self.shared.state.lock();
            (state.take_waiters(), state.map.take(), state.take_wakes(self.shared.driver))
        };
        let shared = Arc::clone(&self.shared);
        let revoke_lease = self.viewed.is_none();
        // Keep the session in `Detaching` until the wakes have retired so a
        // racing `release()` queues here instead of resolving before `wakes`
        // and the caller-driven queue waker drop, and release the map's target
        // claim only after wake retirement so `Map::release()` cannot resolve
        // while wake user-data release callbacks are still running.
        turn.push(move || {
            drop(wakes);
            if revoke_lease {
                shared.clear_driver_waker();
                shared.lease.revoke();
            }
            if let Some(map) = &map {
                map.release_target_claim(shared.id);
            }
            drop(map);
            let extra = {
                let mut state = shared.state.lock();
                if state.lifecycle == RenderSessionState::Detaching {
                    state.lifecycle = RenderSessionState::Detached;
                }
                state.take_waiters()
            };
            waiters.settle(&Ok(()), target_lost);
            extra.settle(&Ok(()), target_lost);
        });
        self.finished = true;
    }
}
