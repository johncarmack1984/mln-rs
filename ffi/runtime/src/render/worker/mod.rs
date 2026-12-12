//! A render session's worker: its renderer, its frame demands, and the work
//! that the handle sends it.
//!
//! For [`Driver::CoreWorker`], the worker lives directly inside
//! [`RuntimeCore::core_sessions`] and runs on the runtime's [`CoreQueue`] with
//! direct access to [`RuntimeCore::maps`] and per-session panic isolation.
//! For [`Driver::CallerThread`], the worker lives inside
//! [`DriverWork`](super::DriverWork) and runs on the host's graphics thread
//! via [`SessionQueue`], synchronizing with the map through [`UpdateReader`]
//! and [`RendererEvents`].

mod frames;
mod init;
mod ops;

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mln_engine::exec::event_queue::Waker;
use mln_engine::exec::queue::{PostEffect, Queue};
use mln_engine::target::{FrameDisposition, FrameResult, LocalTarget, TargetSession};
use mln_engine::{RendererEvent, RendererEvents, StillImageId, Update, UpdateReader};
use mln_style::error::Error;

use self::frames::{Behind, PendingDemand, StillDemand};
pub(crate) use self::init::{Init, build_caller, build_core};
#[cfg(target_family = "wasm")]
pub(crate) use self::init::{cancel_preparing, prepare};
use super::session::{RedrawAction, RenderSessionState, SessionId, SessionShared, WorkId};
use super::target::run_wake;
use crate::completion::Resolver;
use crate::log_target;
use crate::map::{MapEntry, MapId, Published as MapPublished};
use crate::runtime::{CoreQueue, CoreState, Outbox, RuntimeCore};

/// The work of a caller-driven session's graphics thread, which owns the
/// session's worker once it is built.
pub(crate) type SessionQueue = Queue<Option<Worker>>;

/// Per-task execution context for a [`Worker`]: the session's outbox and, on
/// `Driver::CoreWorker`, direct access to [`RuntimeCore`] and the map's outbox.
pub(crate) struct Turn<'a> {
    pub(crate) outbox: &'a mut Outbox,
    map: MapAccess<'a>,
}

enum MapAccess<'a> {
    Core { runtime: &'a mut RuntimeCore, map_outbox: &'a mut Outbox },
    Caller,
}

impl<'a> Turn<'a> {
    fn caller(outbox: &'a mut Outbox) -> Self {
        Turn { outbox, map: MapAccess::Caller }
    }

    fn core(outbox: &'a mut Outbox, runtime: &'a mut RuntimeCore, map_outbox: &'a mut Outbox) -> Self {
        Turn { outbox, map: MapAccess::Core { runtime, map_outbox } }
    }

    pub(crate) fn resolve<T: 'static>(&mut self, resolver: Resolver<T>, result: Result<T, Error>) {
        self.outbox.resolve(resolver, result);
    }

    pub(super) fn push(&mut self, delivery: impl FnOnce() + 'static) {
        self.outbox.push(delivery);
    }

    fn map_entry(&self, id: MapId) -> Option<&MapEntry> {
        match &self.map {
            MapAccess::Core { runtime, .. } => runtime.maps.get(&id),
            MapAccess::Caller => None,
        }
    }
}

/// A core-worker render session stored inside [`RuntimeCore`].
pub(crate) enum CoreSession {
    /// On `wasm32`, waiting for an async WebGPU device before building the
    /// worker. Tasks posted meanwhile wait here in FIFO order.
    #[cfg(target_family = "wasm")]
    Preparing(VecDeque<Task>),
    /// Active worker owned directly by [`RuntimeCore`].
    Active(Box<Worker>),
}

/// Where a render session's tasks are delivered.
#[derive(Clone)]
pub(crate) enum SessionSink {
    Core { queue: CoreQueue, id: SessionId },
    Caller(SessionQueue),
}

impl SessionSink {
    /// Posts `task` to run on the session's worker after earlier work.
    pub(crate) fn post(&self, task: impl FnOnce(&mut Worker, &mut Turn<'_>) + Send + 'static) {
        self.post_deferred(task).finish();
    }

    /// Enqueues under the session lock. Finish the post after unlocking.
    pub(crate) fn post_deferred(&self, task: impl FnOnce(&mut Worker, &mut Turn<'_>) + Send + 'static) -> PostEffect {
        match self {
            SessionSink::Core { queue, id } => {
                let id = *id;
                queue.post_deferred(move |core| run_core(core, id, task))
            }
            SessionSink::Caller(queue) => queue.post_deferred(move |worker| run_caller(worker, task)),
        }
    }

    /// Wakes a caller-driven session's driver-work wake.
    pub(crate) fn wake(&self) {
        if let SessionSink::Caller(queue) = self {
            queue.wake();
        }
    }
}

/// Runs `task` on a caller-driven session's queue, after the work sent before.
pub(crate) fn post_caller(queue: &SessionQueue, task: impl FnOnce(&mut Worker, &mut Turn<'_>) + Send + 'static) {
    queue.post_deferred(move |worker| run_caller(worker, task)).finish();
}

/// Runs `task` on a caller-driven session, then delivers what it sends to the
/// host, with the session unlocked: a driver call, which the delivery is part
/// of. A session that was abandoned lets go of its graphics objects first.
fn run_caller(worker: &mut Option<Worker>, task: impl FnOnce(&mut Worker, &mut Turn<'_>)) {
    let Some(worker) = worker.as_mut() else { return };
    let shared = Arc::clone(&worker.shared);
    let _call = shared.enter_call();
    let mut outbox = Outbox::default();
    {
        let _gate = shared.gate.lock();
        let mut turn = Turn::caller(&mut outbox);
        let ran = mln_engine::exec::panic::catch(|| {
            if !worker.torn_down && shared.state.lock().lifecycle == RenderSessionState::Abandoned {
                worker.tear_down(&mut turn);
            }
            task(worker, &mut turn);
        });
        if let Err(message) = ran {
            worker.fail_after_panic(&message, &mut turn);
        }
    }
    outbox.deliver();
}

/// Executes `task` on core-worker session `id` with direct access to
/// `runtime.maps` and per-session panic isolation.
fn exec_core(
    runtime: &mut RuntimeCore,
    id: SessionId,
    task: impl FnOnce(&mut Worker, &mut Turn<'_>) + Send + 'static,
) -> Option<(Arc<SessionShared>, Outbox, Outbox)> {
    #[cfg_attr(
        not(target_family = "wasm"),
        expect(clippy::manual_let_else, reason = "wasm adds CoreSession::Preparing arm")
    )]
    let mut worker = match runtime.core_sessions.remove(&id) {
        #[cfg(target_family = "wasm")]
        Some(CoreSession::Preparing(mut pending)) => {
            pending.push_back(Box::new(task));
            runtime.core_sessions.insert(id, CoreSession::Preparing(pending));
            return None;
        }
        Some(CoreSession::Active(worker)) => worker,
        None => return None,
    };
    let shared = Arc::clone(&worker.shared);
    let mut session_outbox = Outbox::default();
    let mut map_outbox = Outbox::default();
    let done = {
        let _call = shared.enter_call();
        let _gate = shared.gate.lock();
        let mut turn = Turn::core(&mut session_outbox, runtime, &mut map_outbox);
        let ran = mln_engine::exec::panic::catch(|| {
            if !worker.torn_down && shared.state.lock().lifecycle == RenderSessionState::Abandoned {
                worker.tear_down(&mut turn);
            }
            task(&mut worker, &mut turn);
            worker.drain_core_events(&mut turn);
        });
        if let Err(message) = ran {
            worker.fail_after_panic(&message, &mut turn);
        }
        worker.is_done()
    };
    if done {
        let _ = mln_engine::exec::panic::catch(move || drop(worker));
    } else {
        runtime.core_sessions.insert(id, CoreSession::Active(worker));
    }
    Some((shared, session_outbox, map_outbox))
}

fn deliver_core(shared: &SessionShared, session_outbox: Outbox, map_outbox: Outbox) {
    let call = shared.enter_call();
    session_outbox.deliver();
    drop(call);
    map_outbox.deliver();
}

/// Runs `task` on the core-worker session `id` directly on the runtime's
/// [`CoreQueue`], with per-session panic isolation so a panic in the session
/// fails only that session and never poisons the runtime.
pub(crate) fn run_core(
    core: &mut CoreState,
    id: SessionId,
    task: impl FnOnce(&mut Worker, &mut Turn<'_>) + Send + 'static,
) {
    let Some(runtime) = core.as_mut() else { return };
    if let Some((shared, session_outbox, map_outbox)) = exec_core(runtime, id, task) {
        deliver_core(&shared, session_outbox, map_outbox);
    }
}

/// Releases the deferred `viewed` target for core-worker session `id`, whether
/// the runtime is still live or draining open [`FrameView`](crate::FrameView)s
/// after shutdown.
pub(crate) fn release_viewed_core(core: &mut CoreState, id: SessionId) {
    match core {
        CoreState::Live(_) => run_core(core, id, |worker, _| worker.release_viewed()),
        CoreState::DrainingViews { viewed, queue } => {
            if let Some(mut worker) = viewed.remove(&id) {
                let _ = mln_engine::exec::panic::catch(move || {
                    worker.release_viewed();
                    drop(worker);
                });
            }
            if viewed.is_empty() {
                let queue = queue.clone();
                *core = CoreState::Stopped;
                queue.stop();
            }
        }
        CoreState::Stopped => {}
    }
}

/// Runs `task` on the core-worker session `id` from inside an existing
/// [`RuntimeCore`] task, deferring its outbox delivery onto `runtime_outbox`
/// so map events deliver first and host callbacks never observe `RuntimeCore`
/// borrowed.
pub(crate) fn run_core_in_task(
    runtime: &mut RuntimeCore,
    id: SessionId,
    task: impl FnOnce(&mut Worker, &mut Turn<'_>) + Send + 'static,
    runtime_outbox: &mut Outbox,
) {
    if let Some((shared, session_outbox, map_outbox)) = exec_core(runtime, id, task) {
        runtime_outbox.push(move || deliver_core(&shared, session_outbox, map_outbox));
    }
}

/// On `wasm32`, finishes preparing a core-worker session once its async WebGPU
/// device request has settled, builds its worker, and drains any deferred tasks
/// inline in FIFO order before newer queue tasks can run.
#[cfg(target_family = "wasm")]
pub(crate) fn finish_preparing_core(core: &mut CoreState, shared: &Arc<SessionShared>) {
    let Some(runtime) = core.as_mut() else { return };
    let id = shared.id;
    let pending = match runtime.core_sessions.remove(&id) {
        Some(CoreSession::Preparing(pending)) => pending,
        Some(other) => {
            runtime.core_sessions.insert(id, other);
            return;
        }
        None => return,
    };
    let mut outbox = Outbox::default();
    build_core(runtime, shared, &mut outbox);
    outbox.deliver();
    for task in pending {
        run_core(core, id, task);
    }
}

/// Work for a session's worker.
pub(crate) type Task = Box<dyn FnOnce(&mut Worker, &mut Turn<'_>) + Send>;

/// Tells a caller-driven session's thread that a resize sent to the map has
/// landed: [`land`](Self::land) when the resize reaches the session, or on
/// drop when it never does.
pub(crate) struct ResizeLanding(Option<SessionQueue>);

impl ResizeLanding {
    pub(crate) fn new(queue: SessionQueue) -> Self {
        ResizeLanding(Some(queue))
    }

    pub(crate) fn land(mut self, worker: &mut Worker, turn: &mut Turn<'_>) {
        self.0 = None;
        worker.resize_landed(turn);
    }
}

impl Drop for ResizeLanding {
    fn drop(&mut self) {
        if let Some(queue) = self.0.take() {
            post_caller(&queue, Worker::resize_landed);
        }
    }
}

/// How the session's renderer reports tile arrivals and frame events.
pub(super) enum RendererReporting {
    /// `Driver::CoreWorker`: renderer buffers events internally and wakes
    /// `CoreQueue` directly with a coalesced dirty flag.
    Direct { waker: Waker, dirty: Arc<AtomicBool> },
    /// `Driver::CallerThread`: renderer pushes events into a thread-safe
    /// queue whose waker posts `Worker::forward_events` onto `SessionQueue`.
    Queued(RendererEvents),
}

impl RendererReporting {
    fn for_sink(sink: &SessionSink) -> Self {
        match sink {
            SessionSink::Core { queue, id } => {
                let dirty = Arc::new(AtomicBool::new(false));
                let flag = Arc::clone(&dirty);
                let queue = queue.downgrade();
                let id = *id;
                let waker: Waker = Arc::new(move || {
                    if !flag.swap(true, Ordering::SeqCst)
                        && let Some(queue) = queue.upgrade()
                    {
                        queue.post(move |core| run_core(core, id, Worker::receive_tiles_core));
                    }
                });
                RendererReporting::Direct { waker, dirty }
            }
            SessionSink::Caller(queue) => {
                let events = RendererEvents::new();
                let queue = queue.clone();
                events.set_waker(Some(Arc::new(move || {
                    post_caller(&queue, Worker::forward_events);
                })));
                RendererReporting::Queued(events)
            }
        }
    }

    fn queued_events(&self) -> Option<&RendererEvents> {
        match self {
            Self::Direct { .. } => None,
            Self::Queued(events) => Some(events),
        }
    }

    pub(super) fn waker_and_queue(&self) -> (Waker, Option<&RendererEvents>) {
        match self {
            RendererReporting::Direct { waker, .. } => (Arc::clone(waker), None),
            RendererReporting::Queued(events) => (init::invalidate(events), Some(events)),
        }
    }
}

/// Cross-thread synchronization state kept only for `Driver::CallerThread`.
pub(super) struct CallerChannel {
    pub(super) reader: UpdateReader,
    pub(super) map_events: RendererEvents,
    pub(super) update_scheduled: Arc<AtomicBool>,
    pub(super) map_published: Arc<MapPublished>,
    pub(super) map_applied: u64,
    pub(super) map_sampled: u64,
    pub(super) resizes_landed: u64,
}

/// How a bound worker communicates with its map.
pub(super) enum MapChannel {
    Unbound,
    Core(MapId),
    Caller(Box<CallerChannel>),
}

/// A render session's worker.
pub(crate) struct Worker {
    shared: Arc<SessionShared>,
    /// Single-threaded render-target session, `None` once build failed or
    /// after teardown.
    session: Option<TargetSession>,
    reporting: RendererReporting,
    channel: MapChannel,
    /// The demands in the order they came, each waiting until the map ran
    /// the commands sent before it.
    queue: VecDeque<PendingDemand>,
    /// Demands waiting for an update newer than the one they saw.
    waiting: Vec<(PendingDemand, u64)>,
    /// Demands waiting for a ring slot, in arrival order.
    parked: VecDeque<PendingDemand>,
    /// Keep the guard through panic recovery until the failure is published.
    rendering: Option<PendingDemand>,
    still: Option<StillDemand>,
    still_rendered: Option<StillImageId>,
    still_failing: Option<StillImageId>,
    torn_down: bool,
    /// Whether the map refused to bind the session, which then never gets
    /// an update to render.
    unbound: bool,
    /// Whether the session ended: its worker has no more work for it.
    pub(crate) finished: bool,
    /// Counts the host's demands that reached the session.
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
    fn new(shared: Arc<SessionShared>, init: Init, outbox: &mut Outbox) -> Worker {
        let reporting = RendererReporting::for_sink(&shared.sink);
        // A session that a detach or abandon reached first needs no renderer.
        let attaching = shared.state.lock().lifecycle == RenderSessionState::Attaching;
        let built = attaching.then(|| match mln_engine::exec::panic::catch(|| init.build(&reporting)) {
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
            shared,
            session,
            reporting,
            channel: MapChannel::Unbound,
            queue: VecDeque::new(),
            waiting: Vec::new(),
            parked: VecDeque::new(),
            rendering: None,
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

    /// Binds a core-worker session directly to `map_id` in `RuntimeCore::maps`.
    pub(crate) fn bound_core(&mut self, map_id: MapId, turn: &mut Turn<'_>) {
        if self.torn_down {
            return;
        }
        self.channel = MapChannel::Core(map_id);
        self.finish_bind(turn);
    }

    /// Binds a caller-driven session to its map in command `sequence`, using
    /// its cross-thread `reader` and `events` queues.
    pub(crate) fn bound_caller(
        &mut self,
        sequence: u64,
        reader: UpdateReader,
        events: RendererEvents,
        published: Arc<MapPublished>,
        turn: &mut Turn<'_>,
    ) {
        if self.torn_down {
            return;
        }
        let update_scheduled = Arc::new(AtomicBool::new(false));
        let scheduled = Arc::clone(&update_scheduled);
        let sink = self.shared.sink.clone();
        // A caller-driven session's thread runs only when the host services
        // it, which the host may do only once it knows to draw, so the map's
        // thread tells it of the update.
        let redraw = Arc::downgrade(&self.shared);
        reader.set_waker(Some(Arc::new(move || {
            if let Some(wake) = redraw.upgrade().and_then(|shared| shared.take_redraw_wake()) {
                run_wake(wake);
            }
            if !scheduled.swap(true, Ordering::SeqCst) {
                sink.post(Worker::on_caller_update);
            }
        })));
        self.channel = MapChannel::Caller(Box::new(CallerChannel {
            reader,
            map_events: events,
            update_scheduled,
            map_published: published,
            map_applied: sequence,
            map_sampled: 0,
            resizes_landed: 0,
        }));
        self.finish_bind(turn);
    }

    fn finish_bind(&mut self, turn: &mut Turn<'_>) {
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
        if self.session.is_some() && self.latest(turn).is_some() {
            self.wake_for_redraw(turn);
        }
        // The demands that came while the session attached wait for the
        // attach to complete, which the outbox delivers once this task ends,
        // so they render in a task of their own.
        self.shared.sink.post(Worker::pump);
    }

    /// The map couldn't bind the session.
    pub(crate) fn bind_failed(&mut self, error: Error, turn: &mut Turn<'_>) {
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
        self.end_demands(FrameDisposition::Failed, turn);
        self.drop_gfx();
        self.run_queued(turn);
    }

    /// The map ran its command `sequence`, and published what it changed.
    pub(crate) fn map_applied(&mut self, sequence: u64, turn: &mut Turn<'_>) {
        if let MapChannel::Caller(caller) = &mut self.channel {
            caller.map_applied = caller.map_applied.max(sequence);
        }
        self.pump(turn);
    }

    /// The map took its frame sample `sample`, and published the update.
    pub(crate) fn map_sampled(&mut self, sample: u64, turn: &mut Turn<'_>) {
        if let MapChannel::Caller(caller) = &mut self.channel {
            caller.map_sampled = caller.map_sampled.max(sample);
        }
        self.pump(turn);
    }

    /// The map published an update or changed its still image, on a core worker.
    pub(crate) fn on_core_map_update(&mut self, turn: &mut Turn<'_>) {
        if let (MapChannel::Core(map_id), MapAccess::Core { runtime, .. }) = (&self.channel, &mut turn.map)
            && let Some(entry) = runtime.maps.get_mut(map_id)
        {
            entry.clear_core_notify();
        }
        self.on_update_common(turn);
    }

    /// The map published an update, on a caller-driven session.
    fn on_caller_update(&mut self, turn: &mut Turn<'_>) {
        if let MapChannel::Caller(caller) = &self.channel {
            caller.update_scheduled.store(false, Ordering::SeqCst);
        }
        self.on_update_common(turn);
    }

    fn on_update_common(&mut self, turn: &mut Turn<'_>) {
        self.pump(turn);
        // A demand that is already queued or parked answers this update once
        // its map work lands; waking for a redraw meanwhile would disarm
        // `redraw_armed` and make a frame pacer demand a duplicate frame.
        if let Some(session) = self.session.as_ref()
            && self.queue.is_empty()
            && self.parked.is_empty()
            && self.latest(turn).is_some_and(|update| update.generation != session.rendered_update())
        {
            self.wake_for_redraw(turn);
        }
    }

    /// Tells the host that the map has something new to draw, unless it was
    /// told since its last demand, or the session has no target. When a paced
    /// session has an unspent refresh credit, runs the demand inline so work
    /// queued behind this task (such as a barrier) sees the frame.
    fn wake_for_redraw(&mut self, turn: &mut Turn<'_>) {
        match self.shared.take_redraw_action() {
            Some(RedrawAction::Wake(wake)) => turn.push(move || run_wake(wake)),
            Some(RedrawAction::Demand { demand, follow_up }) => {
                turn.push(move || run_wake(follow_up));
                self.demand(demand, turn);
            }
            None => {}
        }
    }

    pub(super) fn is_bound(&self) -> bool {
        !matches!(self.channel, MapChannel::Unbound)
    }

    pub(super) fn core_entry<'a>(&self, turn: &'a Turn<'_>) -> Option<&'a MapEntry> {
        let MapChannel::Core(map_id) = self.channel else { return None };
        turn.map_entry(map_id)
    }

    pub(super) fn latest(&self, turn: &Turn<'_>) -> Option<Update> {
        match &self.channel {
            MapChannel::Core(map_id) => turn.map_entry(*map_id)?.map.latest_update(),
            MapChannel::Caller(caller) => caller.reader.latest(),
            MapChannel::Unbound => None,
        }
    }

    pub(super) fn latest_generation(&self, turn: &Turn<'_>) -> u64 {
        match &self.channel {
            MapChannel::Core(map_id) => turn.map_entry(*map_id).map_or(0, |e| e.map.update_generation()),
            MapChannel::Caller(caller) => caller.reader.generation(),
            MapChannel::Unbound => 0,
        }
    }

    pub(super) fn map_animating(&self, turn: &Turn<'_>) -> bool {
        match &self.channel {
            MapChannel::Core(map_id) => turn.map_entry(*map_id).is_some_and(|e| e.published().animating()),
            MapChannel::Caller(caller) => caller.map_published.animating(),
            MapChannel::Unbound => false,
        }
    }

    pub(super) fn take_renderer_events(&mut self) -> Vec<RendererEvent> {
        match &self.reporting {
            RendererReporting::Direct { .. } => {
                self.session.as_mut().map(TargetSession::take_events).unwrap_or_default()
            }
            RendererReporting::Queued(events) => events.take(),
        }
    }

    /// Background tiles/glyphs woke a core-worker renderer: receives tiles,
    /// drains events straight into the map and flushes in the same turn, then
    /// handles any resulting update or still-image change immediately.
    fn receive_tiles_core(&mut self, turn: &mut Turn<'_>) {
        if self.torn_down {
            return;
        }
        if let RendererReporting::Direct { dirty, .. } = &self.reporting {
            dirty.store(false, Ordering::SeqCst);
        }
        let mut events = self.session.as_mut().map(TargetSession::receive_tiles).unwrap_or_default();
        if !events.iter().any(|event| matches!(event, RendererEvent::Invalidate)) {
            events.push(RendererEvent::Invalidate);
        }
        self.forward_with_notify(events, turn, false);
        self.on_core_map_update(turn);
    }

    /// Drains any buffered renderer events produced by non-render core-worker
    /// operations (such as queries or `clear_data`) straight into the map.
    fn drain_core_events(&mut self, turn: &mut Turn<'_>) {
        if matches!(self.reporting, RendererReporting::Direct { .. }) {
            let events = self.take_renderer_events();
            self.forward(events, turn);
        }
    }

    /// Passes the renderer's events on to the map. The renderer asks for an
    /// update when something arrives for its tiles: it takes it in now, so
    /// that the work it starts runs before the next frame.
    fn forward_events(&mut self, turn: &mut Turn<'_>) {
        if let Some(renderer) = self.session.as_mut().and_then(|s| s.local_mut().renderer_mut()) {
            renderer.receive_tiles();
        }
        let events = self.take_renderer_events();
        self.forward(events, turn);
    }

    pub(super) fn forward(&mut self, events: Vec<RendererEvent>, turn: &mut Turn<'_>) {
        self.forward_with_notify(events, turn, true);
    }

    fn forward_with_notify(&mut self, events: Vec<RendererEvent>, turn: &mut Turn<'_>, notify_core: bool) {
        if events.is_empty() {
            return;
        }
        // The map fails the still image that waits when it takes a resource
        // error, so a frame for that image drawn before the map says so would
        // show a failed image.
        if events.iter().any(|event| matches!(event, RendererEvent::ResourceError(_))) {
            self.still_failing = self.pending_still_image(turn);
        }
        match (&self.channel, &mut turn.map) {
            (MapChannel::Core(map_id), MapAccess::Core { runtime, map_outbox }) => {
                crate::map::flush_core_events(runtime, *map_id, events, map_outbox, notify_core);
            }
            (MapChannel::Caller(caller), _) => {
                for event in events {
                    caller.map_events.push(event);
                }
            }
            _ => {}
        }
    }

    // MARK: - Failure and lifecycle

    /// Logs device loss and fails the attached session.
    pub(super) fn log_and_fail_device_lost(&mut self, error: Error, turn: &mut Turn<'_>) {
        tracing::error!(target: log_target::RENDER, error = %error.message, "The render session's device was lost");
        self.fail(error, turn);
    }

    /// Fails the attached session with `error`, ending the demands on their
    /// way, and lets go of its renderer and target.
    fn fail(&mut self, error: Error, turn: &mut Turn<'_>) {
        let failed = {
            let mut state = self.shared.state.lock();
            let attached = self.session.is_some() && state.lifecycle == RenderSessionState::Attached;
            if attached {
                state.lifecycle = RenderSessionState::Failed;
                state.failure = Some(error);
            }
            attached
        };
        if failed {
            self.end_demands(FrameDisposition::Failed, turn);
            self.drop_gfx();
            self.run_queued(turn);
        }
    }

    /// Fails the session after a panic in its work, a bug in the library:
    /// it lets go of its renderer and target, which the panic may have left
    /// half-changed, and ends the attach and the demands on their way. A
    /// detach or release still ends the session.
    fn fail_after_panic(&mut self, message: &str, turn: &mut Turn<'_>) {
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
        // These run on the state that the panic left, so they may panic too.
        let _ = mln_engine::exec::panic::catch(|| {
            if let Some(pending) = self.rendering.take() {
                let result = FrameResult::unrendered(
                    pending.demand.origin,
                    FrameDisposition::Failed,
                    self.latest_generation(turn),
                );
                self.shared.publish(result, turn);
            }
            self.end_demands(FrameDisposition::Failed, turn);
            self.drop_gfx();
            self.run_queued(turn);
        });
    }

    /// Lets go of the map's updates and the graphics objects, and ends the
    /// demands on their way.
    pub(crate) fn tear_down(&mut self, turn: &mut Turn<'_>) {
        self.end_demands(FrameDisposition::TargetNotReady, turn);
        self.torn_down = true;
        if let MapChannel::Caller(caller) = &self.channel {
            caller.reader.set_waker(None);
        }
        if let RendererReporting::Queued(events) = &self.reporting {
            events.set_waker(None);
        }
        self.forward_events(turn);
        self.drop_gfx();
        self.channel = MapChannel::Unbound;
        let attach = self.shared.state.lock().attach.take();
        if let Some(attach) = attach {
            turn.resolve(attach, Err(Error::target_lost("the render session ended before it attached")));
        }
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
            let viewed = state.views != 0 && !state.keep_graphics;
            state.viewed_teardown |= viewed;
            (state.keep_graphics, viewed, state.lifecycle == RenderSessionState::Abandoned)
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
    /// the caller (`run_core` or `DriverWork::service`) drops the worker.
    pub(crate) fn release_viewed(&mut self) {
        let _ = self.viewed.take();
        self.shared.lease.revoke();
    }

    /// Whether this worker is holding a target alive for open
    /// [`FrameView`](crate::FrameView)s.
    pub(crate) fn has_viewed(&self) -> bool {
        self.viewed.is_some()
    }

    /// Whether the session's worker is done with it: the session ended, and
    /// no view keeps its target.
    pub(crate) fn is_done(&self) -> bool {
        self.finished && self.viewed.is_none()
    }

    /// Lets go of a caller-driven session on its thread, which runs no more of
    /// its work.
    pub(crate) fn close(mut self, outbox: &mut Outbox) {
        if !self.torn_down {
            self.tear_down(&mut Turn::caller(outbox));
        }
    }

    /// Detaches the session: it lets go of its graphics objects and its map,
    /// and ends, without waiting for the map's thread, which a host's
    /// completion may hold. The map unbinds the session before it binds
    /// another.
    pub(crate) fn detach(&mut self, turn: &mut Turn<'_>) {
        // A panic in the teardown, such as a custom layer's, still detaches
        // the session.
        if let Err(message) = mln_engine::exec::panic::catch(|| self.tear_down(turn)) {
            self.fail_after_panic(&message, turn);
        }
        let map = self.shared.state.lock().map.clone();
        if let Some(map) = map {
            match &mut turn.map {
                MapAccess::Core { runtime, .. } => crate::map::unbind(runtime, map.id(), self.shared.id),
                MapAccess::Caller => map.unbind_session(self.shared.id),
            }
        }
        self.finish(turn);
    }

    /// Ends the session: it lets go of the map and wakes, and completes the
    /// detach and the releases.
    pub(crate) fn finish(&mut self, turn: &mut Turn<'_>) {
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
