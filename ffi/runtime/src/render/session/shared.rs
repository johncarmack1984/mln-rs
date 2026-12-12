use std::any::Any;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::thread::ThreadId;
use std::time::Duration;

use mln_engine::target::{DemandMode, DemandOrigin, FrameResult, RingState};
use mln_style::error::Error;
use mln_style::size::Size;
use parking_lot::Mutex;

use super::{DemandGuard, RenderSessionCapabilities, RenderSessionState};
use crate::completion::Resolver;
use crate::frame_pacer::{FramePacer, PacingController, RefreshWaiter};
use crate::log_target;
use crate::map::MapShared;
use crate::render::target::{DeviceLease, Driver, Wake};
#[cfg(target_family = "wasm")]
use crate::render::worker::CoreSession;
use crate::render::worker::{self, SessionQueue, SessionSink, Worker};

/// The ID of a render session, unique in the process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SessionId(pub(crate) u64);

/// Work sent to a session's worker, whose completion an abandon or runtime
/// stop can fail at once instead of waiting for the worker to run it.
pub(crate) trait PendingWork: Any + Send {
    fn fail(self: Box<Self>, error: Error);
}

impl<T: Send + 'static> PendingWork for Resolver<T> {
    fn fail(self: Box<Self>, error: Error) {
        (*self).resolve(Err(error));
    }
}

/// The ID of a piece of work that waits for a session's worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct WorkId(u64);

/// Cancels a registered [`WorkId`] if a core-worker task drops before running
/// (such as when a panic stopped the runtime or its queue closed).
pub(crate) struct CoreWorkGuard {
    shared: Arc<SessionShared>,
    work: Option<WorkId>,
}

impl CoreWorkGuard {
    pub(crate) fn new(shared: &Arc<SessionShared>, work: WorkId) -> Self {
        Self { shared: Arc::clone(shared), work: Some(work) }
    }

    pub(crate) fn disarm(&mut self) {
        self.work = None;
    }
}

impl Drop for CoreWorkGuard {
    fn drop(&mut self) {
        if let Some(work) = self.work.take()
            && let Some(pending) = self.shared.take_pending(work)
        {
            pending.fail(Error::cancelled("the runtime stopped before the command ran"));
        }
    }
}

/// Finishes a core-worker session's lifecycle waiters if its attach or detach
/// task drops before running (such as when a panic stopped the runtime or its
/// queue closed).
pub(crate) struct CoreFinishGuard {
    shared: Option<Arc<SessionShared>>,
}

impl CoreFinishGuard {
    pub(crate) fn new(shared: &Arc<SessionShared>) -> Self {
        Self { shared: Some(Arc::clone(shared)) }
    }

    pub(crate) fn disarm(&mut self) {
        self.shared = None;
    }
}

impl Drop for CoreFinishGuard {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            shared.finish_without_worker();
        }
    }
}

/// The state that a session's handle and its worker share.
pub(crate) struct SessionState {
    pub(crate) lifecycle: RenderSessionState,
    pub(crate) released: bool,
    pub(crate) size: Size,
    /// The scale factor that the target has, as `size` does.
    pub(crate) scale_factor: f64,
    /// The scale factor of the last resize sent, which a later resize that
    /// names none keeps.
    pub(crate) sent_scale_factor: f64,
    pub(crate) generation: u64,
    pub(crate) frame_generation: u64,
    pub(crate) failure: Option<Error>,
    /// Whether the session has a target to render to: false from a release
    /// of its target until it gets a new one.
    pub(crate) has_target: bool,
    /// The frame results that wait for a drain.
    pub(crate) results: Vec<FrameResult>,
    /// Whether the frame wake ran since the last drain.
    pub(crate) frame_woken: bool,
    /// Whether the redraw wake may run: from the last demand until it runs.
    /// Once it ran, the map has something new to draw that no demand has
    /// answered.
    pub(crate) redraw_armed: bool,
    /// Host frame demands that haven't been evaluated or ended yet: while one
    /// is on its way, redraw wakes wait so that an earlier update can't disarm
    /// the wake that the demand answers.
    pub(crate) pending_demands: usize,
    /// The frame pacer that takes the redraw wake's place, while one paces
    /// the session.
    pub(crate) pacing: Option<Pacing>,
    /// The attach's completion, until the map binds the session.
    pub(crate) attach: Option<Resolver<()>>,
    /// The completions of the detaches on their way.
    pub(crate) detach_waiters: Vec<Resolver<()>>,
    /// The completions of the releases on their way.
    pub(crate) release_waiters: Vec<Resolver<()>>,
    /// The completions of the work that waits for the session's worker.
    pub(super) pending: BTreeMap<WorkId, Box<dyn PendingWork>>,
    pub(super) next_work: u64,
    /// The target's map, until the target lets go of it.
    pub(crate) map: Option<Arc<MapShared>>,
    /// What the session's worker builds the renderer from, until it does:
    /// an [`Init`](crate::render::worker::Init). It is boxed as `Any` so that
    /// the state names no graphics types, whose auto traits are deep to prove
    /// for every type that holds a map handle.
    pub(crate) init: Option<Box<dyn Any + Send>>,
    /// Counts the resizes sent on a caller-driven session, which run on the
    /// map's thread before they reach the session's.
    pub(crate) resizes_sent: u64,
    /// How many graphics objects the session's worker holds.
    pub(crate) graphics_objects: u32,
    /// Whether the session's worker keeps its graphics objects until the
    /// process exits, instead of freeing them, when the session ends.
    pub(crate) keep_graphics: bool,
    /// Whether an abandon keeps the graphics objects on any thread, as
    /// `Device::abandon_keeps_graphics` says of the session's device.
    pub(crate) abandon_keeps_graphics: bool,
    /// The slots of a borrowed or exported ring, empty for another target.
    pub(crate) ring: RingState,
    /// How many of the ring's frames the host holds.
    pub(crate) acquired_frames: u32,
    /// The ring replacements and releases on their way: no frame is
    /// acquired until they ran, since the frames published before one name
    /// textures it replaces or lets go of.
    pub(crate) pending_retargets: u32,
    /// How many views are open on the session's acquired frames.
    pub(crate) views: u32,
    /// Whether the session's worker keeps graphics objects that the open
    /// views name, which it lets go of once the last view ends.
    pub(crate) viewed_teardown: bool,
    pub(crate) frame_wake: Option<Wake>,
    pub(crate) redraw_wake: Option<Wake>,
    /// On a core worker (where no driver waker is installed), keeps the host's
    /// `driver_work_wake` registration alive until teardown.
    pub(crate) driver_work_wake: Option<Wake>,
}

impl SessionState {
    /// Keeps `resolver` until the session's worker takes it.
    pub(super) fn register<T: Send + 'static>(&mut self, resolver: Resolver<T>) -> WorkId {
        self.next_work += 1;
        let id = WorkId(self.next_work);
        self.pending.insert(id, Box::new(resolver));
        id
    }

    /// What an end of the session completes, once the state is unlocked.
    pub(crate) fn take_waiters(&mut self) -> Waiters {
        Waiters {
            attach: self.attach.take(),
            pending: std::mem::take(&mut self.pending).into_values().collect(),
            detaches: std::mem::take(&mut self.detach_waiters),
            releases: std::mem::take(&mut self.release_waiters),
        }
    }

    /// Retires the host wake registrations so their user data drops during
    /// teardown even if the caller still holds a `Map` clone.
    pub(crate) fn take_wakes(&mut self) -> (Option<Wake>, Option<Wake>, Option<Wake>) {
        (self.frame_wake.take(), self.redraw_wake.take(), self.driver_work_wake.take())
    }
}

/// The completions that wait for a session when it ends.
pub(crate) struct Waiters {
    attach: Option<Resolver<()>>,
    pending: Vec<Box<dyn PendingWork>>,
    detaches: Vec<Resolver<()>>,
    releases: Vec<Resolver<()>>,
}

impl Waiters {
    /// Completes the releases, and the detaches with `detached`. The attach
    /// and the work that never ran fail with `lost`.
    pub(crate) fn settle(self, detached: &Result<(), Error>, lost: impl Fn() -> Error) {
        if let Some(attach) = self.attach {
            attach.resolve(Err(lost()));
        }
        for work in self.pending {
            work.fail(lost());
        }
        for waiter in self.detaches {
            waiter.resolve(detached.clone());
        }
        for waiter in self.releases {
            waiter.resolve(Ok(()));
        }
    }
}

/// Who abandons a session.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Abandoner {
    /// The host, through the handle.
    Host,
    /// The library, for a session that the host released, or stopped
    /// servicing.
    Library,
}

/// A session's frame pacer, and what waits for its refreshes.
pub(crate) struct Pacing {
    pub(super) pacer: Arc<FramePacer>,
    /// The session, as the pacer calls it back. Each pacing has its own, so
    /// a refresh that an earlier pacing asked for demands nothing.
    waiter: Arc<dyn RefreshWaiter>,
    controller: PacingController,
}

impl Pacing {
    pub(super) fn new(pacer: Arc<FramePacer>, session: Weak<SessionShared>) -> Self {
        Self { pacer, waiter: Arc::new(PacedSession(session)), controller: PacingController::new() }
    }

    /// Drops any follow-up or refresh credit so the next update waits for its
    /// own refresh.
    pub(crate) fn clear(&mut self) {
        self.controller.clear();
    }

    /// Drops an unspent refresh credit without cancelling an already-scheduled
    /// follow-up refresh.
    pub(crate) fn clear_credit(&mut self) {
        self.controller.clear_credit();
    }

    /// What asks the pacer for a refresh, in place of the redraw wake.
    pub(super) fn request(&self) -> Wake {
        let (pacer, waiter) = (Arc::clone(&self.pacer), Arc::clone(&self.waiter));
        Arc::new(move || pacer.request(&waiter))
    }
}

/// What a redraw wake should do: notify the host/pacer, or immediately spend a
/// paced session's unspent refresh credit.
pub(crate) enum RedrawAction {
    Wake(Wake),
    Demand {
        mode: DemandMode,
        origin: DemandOrigin,
        resizes: u64,
        sequence: u64,
        sample: u64,
        guard: DemandGuard,
        follow_up: Wake,
    },
}

/// A paced session, as its pacer holds it while it waits for a refresh.
struct PacedSession(Weak<SessionShared>);

impl RefreshWaiter for PacedSession {
    fn refresh(&self, _time: Duration) {
        if let Some(shared) = self.0.upgrade() {
            shared.demand_paced(self);
        }
    }
}

pub(crate) struct SessionShared {
    pub(crate) id: SessionId,
    pub(crate) driver: Driver,
    /// Where the session's tasks run: on the runtime's [`CoreQueue`] for
    /// [`Driver::CoreWorker`], or on a dedicated [`SessionQueue`] for
    /// [`Driver::CallerThread`].
    pub(crate) sink: SessionSink,
    /// The thread that runs the session's work, once it is known: the
    /// runtime's thread for a core worker, and the host's graphics thread for
    /// a caller-driven session once it takes the driver work.
    pub(crate) thread: Arc<OnceLock<ThreadId>>,
    pub(crate) state: Mutex<SessionState>,
    /// Held while the session's worker runs a task, so an abandon waits for
    /// the graphics work in progress.
    pub(crate) gate: Mutex<()>,
    /// The session's lease on the host's device, which an abandon revokes,
    /// since graphics objects that it keeps hold the device.
    pub(crate) lease: DeviceLease,
    /// Whether the session's thread is inside a driver call: a core worker
    /// running a task and delivering what it sent the host, or a service of
    /// a caller-driven session.
    pub(crate) in_call: AtomicBool,
    pub(super) capabilities: RenderSessionCapabilities,
    pub(super) driver_work_taken: AtomicBool,
    /// Whether the driver-work wake may run: from the start of the last
    /// service until it runs.
    pub(crate) driver_armed: Arc<AtomicBool>,
    /// The first of the map's commands that the session's work waits for, or
    /// `u64::MAX` for none: the map tells the session's thread when it ran a
    /// command only from that one on, so a command that no work waits for
    /// wakes neither a caller's driver nor a core worker.
    pub(crate) awaited_command: Arc<AtomicU64>,
    /// In the browser, whether a caller-driven session waits for the device
    /// that it asked the browser's WebGPU for: its services build nothing
    /// until the device is there, and the driver-work wake runs then.
    pub(crate) preparing: AtomicBool,
}

impl SessionShared {
    /// The dedicated [`SessionQueue`] of a caller-driven session, or `None`
    /// for a core worker.
    pub(crate) fn caller_queue(&self) -> Option<&SessionQueue> {
        match &self.sink {
            SessionSink::Caller(queue) => Some(queue),
            SessionSink::Core { .. } => None,
        }
    }

    /// The completion of the work `id`, unless an end of the session
    /// completed it first.
    pub(crate) fn take_work<T: Send + 'static>(&self, id: WorkId) -> Option<Resolver<T>> {
        let work: Box<dyn Any + Send> = self.state.lock().pending.remove(&id)?;
        work.downcast::<Resolver<T>>().ok().map(|resolver| *resolver)
    }

    /// Removes the pending work `id` regardless of its result type.
    pub(crate) fn take_pending(&self, id: WorkId) -> Option<Box<dyn PendingWork>> {
        self.state.lock().pending.remove(&id)
    }

    /// Completes a core-worker session's lifecycle waiters when its worker is
    /// gone (e.g. because a panic stopped the runtime before detach ran).
    pub(crate) fn finish_without_worker(&self) {
        let (waiters, map, wakes) = {
            let mut state = self.state.lock();
            if state.lifecycle == RenderSessionState::Detaching {
                state.lifecycle = RenderSessionState::Detached;
            }
            (state.take_waiters(), state.map.take(), state.take_wakes())
        };
        if let Some(map) = &map {
            map.release_target_claim(self.id);
        }
        drop(wakes);
        drop(map);
        waiters.settle(&Ok(()), || Error::cancelled("the runtime stopped before the command ran"));
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn is_released(&self) -> bool {
        self.state.lock().released
    }

    /// Takes the action for a redraw wake on the worker thread: either a wake
    /// for the host/pacer, or an immediate demand that spends an unspent
    /// refresh credit inline before later queued work (such as a barrier).
    pub(crate) fn take_redraw_action(self: &Arc<Self>) -> Option<RedrawAction> {
        let mut state = self.state.lock();
        let wake = state.redraw_armed
            && state.pending_demands == 0
            && state.has_target
            && state.lifecycle == RenderSessionState::Attached;
        if !wake {
            return None;
        }
        if state.pacing.as_ref().is_some_and(|pacing| pacing.controller.has_credit()) {
            let Ok((resizes, sequence, sample, guard)) = self.prepare_demand_locked(&mut state) else {
                return None;
            };
            if let Some(pacing) = state.pacing.as_mut() {
                pacing.controller.note_demanded();
                let follow_up = pacing.request();
                return Some(RedrawAction::Demand {
                    mode: DemandMode::IfChanged,
                    origin: DemandOrigin::Paced,
                    resizes,
                    sequence,
                    sample,
                    guard,
                    follow_up,
                });
            }
            // Drop `state` before `guard` so `DemandGuard::drop` never re-locks `self.state`.
            drop(state);
            drop(guard);
            return None;
        }
        state.redraw_armed = false;
        match &state.pacing {
            Some(pacing) => Some(RedrawAction::Wake(pacing.request())),
            None => state.redraw_wake.clone().map(RedrawAction::Wake),
        }
    }

    /// The redraw wake that tells the host the map has something new to
    /// draw, unless the host was told since its last demand, a demand is on
    /// its way, or the session has no target. The host isn't told again until
    /// its next demand.
    ///
    /// When a paced session holds an unspent refresh credit, this spends it by
    /// queuing the frame demand and returns the follow-up refresh request.
    pub(crate) fn take_redraw_wake(self: &Arc<Self>) -> Option<Wake> {
        with_unlocked_wakes(|| match self.take_redraw_action()? {
            RedrawAction::Wake(wake) => Some(wake),
            RedrawAction::Demand { mode, origin, resizes, sequence, sample, guard, follow_up } => {
                self.sink.post(move |worker, turn| {
                    worker.demand(mode, origin, resizes, sequence, sample, guard, turn);
                });
                Some(follow_up)
            }
        })
    }

    /// Records a demand against the session's state and returns its ordering
    /// markers and pending guard. The state is locked.
    fn prepare_demand_locked(
        self: &Arc<Self>,
        state: &mut SessionState,
    ) -> Result<(u64, u64, u64, DemandGuard), Error> {
        check_usable(state)?;
        if state.ring.all_quarantined() {
            return Err(Error::invalid_state(
                "every texture of the ring is quarantined: give the session new textures",
            ));
        }
        let resizes = state.resizes_sent;
        let (sequence, sample) = state.map.as_ref().map_or((0, 0), |map| (map.sent_sequence(), map.frame_demanded()));
        state.redraw_armed = true;
        state.pending_demands += 1;
        Ok((resizes, sequence, sample, DemandGuard(Arc::clone(self))))
    }

    /// Sends a demand of `origin` in `mode` to the session's worker. The
    /// state is locked.
    pub(super) fn demand_locked(
        self: &Arc<Self>,
        state: &mut SessionState,
        mode: DemandMode,
        origin: DemandOrigin,
    ) -> Result<(), Error> {
        let (resizes, sequence, sample, guard) = self.prepare_demand_locked(state)?;
        self.sink.post(move |worker, turn| {
            worker.demand(mode, origin, resizes, sequence, sample, guard, turn);
        });
        Ok(())
    }

    /// Demands the frame that the map has to draw at `waiter`'s refresh,
    /// unless a demand came first or `waiter`'s pacing ended.
    fn demand_paced(self: &Arc<Self>, waiter: &PacedSession) {
        with_unlocked_wakes(|| {
            let next_refresh = {
                let mut state = self.state.lock();
                let current = state
                    .pacing
                    .as_ref()
                    .is_some_and(|pacing| core::ptr::addr_eq(Arc::as_ptr(&pacing.waiter), core::ptr::from_ref(waiter)));
                if !current {
                    return;
                }
                if state.redraw_armed || !state.has_target {
                    let has_target = state.has_target;
                    let Some(pacing) = state.pacing.as_mut() else { return };
                    pacing.controller.note_quiet_refresh(has_target).then(|| pacing.request())
                } else if self.demand_locked(&mut state, DemandMode::IfChanged, DemandOrigin::Paced).is_ok()
                    && let Some(pacing) = state.pacing.as_mut()
                {
                    pacing.controller.note_demanded();
                    Some(pacing.request())
                } else {
                    state.redraw_armed = true;
                    None
                }
            };
            if let Some(request) = next_refresh {
                request();
            }
        });
    }

    /// Starts a detach on the session's worker, after the work sent before.
    /// The state is locked, and the session usable or failed.
    pub(super) fn start_detach(self: &Arc<Self>, state: &mut SessionState) {
        state.lifecycle = RenderSessionState::Detaching;
        // A session still waiting to build doesn't wait on for its teardown.
        #[cfg(target_family = "wasm")]
        worker::cancel_preparing(self.id);
        match &self.sink {
            SessionSink::Core { queue, id } => {
                let id = *id;
                let mut guard = CoreFinishGuard::new(self);
                queue.post(move |core| {
                    worker::run_core(core, id, move |worker, turn| {
                        guard.disarm();
                        worker.detach(turn);
                    });
                });
            }
            SessionSink::Caller(queue) => worker::post_caller(queue, Worker::detach),
        }
    }

    /// Releases the target without waiting: it detaches, unless it is
    /// detached or abandoned already, and every call on it fails after.
    pub(crate) fn dispose(self: &Arc<Self>, done: Option<Resolver<()>>) -> Result<(), Error> {
        {
            let mut state = self.state.lock();
            if state.released {
                return Err(released());
            }
            state.released = true;
            state.pacing = None;
        }
        self.finish_release_for_map(done, true, false);
        Ok(())
    }

    /// Atomically checks that orderly release is allowed (no acquired frames
    /// held when `check_frames` is true) and marks the target as released so no
    /// concurrent `acquire_frame()` can race between checking and teardown.
    pub(crate) fn reserve_for_map_release(&self, check_frames: bool, keep_graphics: bool) -> Result<(), Error> {
        let mut state = self.state.lock();
        if check_frames
            && matches!(state.lifecycle, RenderSessionState::Attaching | RenderSessionState::Attached)
            && state.acquired_frames != 0
        {
            return Err(Error::invalid_state("release every acquired frame before the map is released"));
        }
        state.released = true;
        state.pacing = None;
        if keep_graphics {
            state.keep_graphics = true;
        }
        Ok(())
    }

    /// Completes teardown of a target already marked released.
    pub(crate) fn finish_release_for_map(
        self: &Arc<Self>,
        done: Option<Resolver<()>>,
        force_abandon_caller: bool,
        keep_graphics: bool,
    ) {
        with_unlocked_wakes(|| {
            if keep_graphics {
                let immediate = {
                    let mut state = self.state.lock();
                    if matches!(state.lifecycle, RenderSessionState::Detached | RenderSessionState::Abandoned) {
                        Some(done)
                    } else {
                        state.release_waiters.extend(done);
                        None
                    }
                };
                if let Some(done) = immediate {
                    if let Some(done) = done {
                        done.resolve(Ok(()));
                    }
                    return;
                }
                if self.abandon_locked(Abandoner::Library, true).is_err() {
                    let mut state = self.state.lock();
                    if !matches!(
                        state.lifecycle,
                        RenderSessionState::Detaching | RenderSessionState::Detached | RenderSessionState::Abandoned
                    ) {
                        self.start_detach(&mut state);
                    }
                }
                return;
            }
            let mut state = self.state.lock();
            match state.lifecycle {
                RenderSessionState::Detached | RenderSessionState::Abandoned => {
                    drop(state);
                    self.sink.clear_waker();
                    if let Some(done) = done {
                        done.resolve(Ok(()));
                    }
                }
                RenderSessionState::Attaching | RenderSessionState::Failed if self.driver == Driver::CallerThread => {
                    state.release_waiters.extend(done);
                    drop(state);
                    self.abandon_or_detach();
                }
                RenderSessionState::Attached | RenderSessionState::Detaching
                    if self.driver == Driver::CallerThread && force_abandon_caller =>
                {
                    state.release_waiters.extend(done);
                    drop(state);
                    self.abandon_or_detach();
                }
                RenderSessionState::Detaching => {
                    state.release_waiters.extend(done);
                }
                RenderSessionState::Attaching | RenderSessionState::Attached | RenderSessionState::Failed => {
                    self.start_detach(&mut state);
                    state.release_waiters.extend(done);
                }
            }
        });
    }

    /// Abandons the released session, or detaches it when its own work
    /// holds the gate, which only it could here.
    fn abandon_or_detach(self: &Arc<Self>) {
        if self.abandon(Abandoner::Library).is_err() {
            let mut state = self.state.lock();
            if state.lifecycle != RenderSessionState::Abandoned {
                self.start_detach(&mut state);
            }
        }
    }

    /// Stops the session at once, as [`Map::abandon_target`](crate::Map::abandon_target)
    /// documents, and returns how many graphics objects it keeps. The library
    /// may abandon a released session too.
    pub(crate) fn abandon(&self, by: Abandoner) -> Result<u32, Error> {
        with_unlocked_wakes(|| self.abandon_locked(by, false))
    }

    /// Marks the session's thread as inside a driver call until the guard
    /// drops.
    pub(crate) fn enter_call(&self) -> InCall<'_> {
        InCall { shared: self, previous: self.in_call.swap(true, Ordering::SeqCst) }
    }

    /// Abandons the session, which keeps its graphics objects until the
    /// process exits if `keep_graphics`, and returns how many it keeps.
    ///
    /// A driver call can't be waited for on its own thread, where the
    /// session's callbacks run inside it, and a host's service on another
    /// thread is the host's to end, so either is busy. A core worker's call
    /// on another thread is waited for. An unbuilt core-worker session skips
    /// the teardown wait because it has created no graphics objects.
    /// A caller-driven session abandoned off its thread keeps its graphics
    /// objects, which only its thread may free. Once this returns, the host
    /// may destroy what they were made on.
    pub(super) fn abandon_locked(&self, by: Abandoner, keep_graphics: bool) -> Result<u32, Error> {
        let on_driver = self.thread.get() == Some(&std::thread::current().id());
        if self.in_call.load(Ordering::SeqCst) {
            if on_driver {
                return Err(Error::busy("the render session's driver call is running on this thread"));
            }
            if self.driver == Driver::CallerThread && by == Abandoner::Host {
                return Err(Error::busy("the render session's driver work is running on another thread"));
            }
        }
        let off_thread = self.driver == Driver::CallerThread && !on_driver;
        let gate = if on_driver {
            self.gate.try_lock().ok_or_else(|| Error::busy("the render session is rendering on this thread"))?
        } else {
            self.gate.lock()
        };
        let (waiters, map, wakes, kept, unbuilt) = {
            let mut state = self.state.lock();
            if by == Abandoner::Host && state.released {
                return Err(released());
            }
            match state.lifecycle {
                RenderSessionState::Attaching
                | RenderSessionState::Attached
                | RenderSessionState::Detaching
                | RenderSessionState::Failed => {}
                RenderSessionState::Detached | RenderSessionState::Abandoned => {
                    return Err(Error::invalid_state("the render session was detached or abandoned"));
                }
            }
            // The views keep the frames' sync objects in place, which the
            // abandon would let go of. A library's abandon, of a session
            // that the host released, keeps them until the views end.
            if by == Abandoner::Host && state.views != 0 {
                return Err(Error::busy("a view is open on one of the render session's acquired frames"));
            }
            state.lifecycle = RenderSessionState::Abandoned;
            state.keep_graphics |= keep_graphics || off_thread || state.abandon_keeps_graphics;
            let kept = if state.keep_graphics { state.graphics_objects } else { 0 };
            (state.take_waiters(), state.map.take(), state.take_wakes(), kept, state.init.is_some())
        };
        #[cfg(target_family = "wasm")]
        worker::cancel_preparing(self.id);
        let torn_down = match &self.sink {
            SessionSink::Core { queue, id } => {
                let id = *id;
                let map_id = map.as_ref().map(|map| map.id());
                if let Some(map) = &map {
                    map.release_target_claim(id);
                }
                // An unbuilt worker will see Abandoned and skip graphics.
                // Its queue may still be waiting for this very claim callback.
                let (sender, receiver) = if on_driver || unbuilt {
                    (None, None)
                } else {
                    let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
                    (Some(tx), Some(rx))
                };
                queue.post(move |core| {
                    if let Some(runtime) = core.as_mut() {
                        if let Some(map_id) = map_id {
                            crate::map::unbind(runtime, map_id, id);
                        }
                        #[cfg(target_family = "wasm")]
                        if matches!(runtime.core_sessions.get(&id), Some(CoreSession::Preparing(_))) {
                            runtime.core_sessions.remove(&id);
                        }
                    }
                    worker::run_core(core, id, Worker::finish);
                    if let Some(sender) = sender {
                        let _ = sender.send(());
                    }
                });
                receiver
            }
            SessionSink::Caller(queue) => {
                match &map {
                    // The map unbinds the session before another can attach.
                    Some(map) => {
                        map.unbind_caller_session_then(self.id, queue.clone(), Worker::finish);
                        map.release_target_claim(self.id);
                    }
                    None => worker::post_caller(queue, Worker::finish),
                }
                None
            }
        };
        drop(gate);
        if let Some(receiver) = torn_down {
            // A runtime that ended drops the task, and the sender with it.
            let _ = receiver.recv();
        }
        // Off the session's thread, the session makes no more graphics
        // calls: a core worker tore down above, and a caller-driven session
        // keeps its graphics objects. On it, the teardown that follows
        // still needs the device.
        if !on_driver {
            self.lease.revoke();
        }
        if kept != 0 {
            let reason = if keep_graphics {
                "it was abandoned without graphics calls"
            } else if off_thread {
                "only the thread that services it may free them"
            } else {
                "only a detach frees OpenGL and WebGPU objects"
            };
            tracing::warn!(
                target: log_target::RENDER,
                count = kept,
                reason,
                "An abandoned render session keeps graphics objects until the process exits"
            );
        }
        let lost = || Error::target_lost("the render session was abandoned");
        drop(wakes);
        if by == Abandoner::Library {
            self.sink.clear_waker();
        }
        drop(map);
        waiters.settle(&Err(lost()), lost);
        Ok(kept)
    }
}

/// Marks a session's thread as inside a driver call, as
/// [`SessionShared::enter_call`] does.
pub(crate) struct InCall<'a> {
    shared: &'a SessionShared,
    previous: bool,
}

impl Drop for InCall<'_> {
    fn drop(&mut self) {
        self.shared.in_call.store(self.previous, Ordering::SeqCst);
    }
}

pub(super) fn released() -> Error {
    Error::invalid_state("the render session was released")
}

/// Fails unless the session takes work: it is attaching or attached, and
/// not released.
pub(super) fn check_usable(state: &SessionState) -> Result<(), Error> {
    if state.released {
        return Err(released());
    }
    match state.lifecycle {
        RenderSessionState::Attaching | RenderSessionState::Attached => Ok(()),
        RenderSessionState::Failed => {
            Err(state.failure.clone().unwrap_or_else(|| Error::failed("the render session failed")))
        }
        RenderSessionState::Detaching | RenderSessionState::Detached | RenderSessionState::Abandoned => {
            Err(Error::invalid_state("the render session is not attached: it was detached or abandoned"))
        }
    }
}

thread_local! {
    /// The driver wakes that this thread's posts asked for during a handle
    /// call, which may hold the session's locks.
    static DEFERRED_WAKES: Cell<Option<Vec<Wake>>> = const { Cell::new(None) };
}

/// Restores the outer `DEFERRED_WAKES` state on normal exit or unwind so a
/// panic inside `with_unlocked_wakes` can never strand wakes deferred forever.
struct DeferredWakesGuard {
    outer: Option<Vec<Wake>>,
}

impl Drop for DeferredWakesGuard {
    fn drop(&mut self) {
        let outer = self.outer.take();
        let wakes = DEFERRED_WAKES.with(|deferred| {
            let wakes = deferred.take().unwrap_or_default();
            match outer {
                // The outer call runs them.
                Some(mut outer) => {
                    outer.extend(wakes);
                    deferred.set(Some(outer));
                    Vec::new()
                }
                None => wakes,
            }
        });
        for wake in wakes {
            if let Err(panic) = mln_engine::exec::panic::catch(move || wake()) {
                tracing::error!(target: log_target::GENERAL, error = %panic, "deferred wake panicked");
            }
        }
    }
}

/// Runs `call`, which may post to a session's queue with the session's locks
/// held, then the driver wakes that its posts asked for, with nothing locked.
pub(crate) fn with_unlocked_wakes<R>(call: impl FnOnce() -> R) -> R {
    let outer = DEFERRED_WAKES.with(|deferred| deferred.replace(Some(Vec::new())));
    let _guard = DeferredWakesGuard { outer };
    call()
}

/// Runs `wake` now, or once the handle call on this thread returns.
pub(super) fn wake_unlocked(wake: &Wake) {
    let deferred = DEFERRED_WAKES.with(|deferred| match deferred.take() {
        Some(mut wakes) => {
            wakes.push(Arc::clone(wake));
            deferred.set(Some(wakes));
            true
        }
        None => false,
    });
    if !deferred {
        wake();
    }
}
