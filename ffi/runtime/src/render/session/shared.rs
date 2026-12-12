use std::any::Any;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::thread::ThreadId;
use std::time::Duration;

use mln_engine::exec::queue::PostEffect;
use mln_engine::target::{DemandMode, DemandOrigin, FrameResult, RingState};
use mln_style::error::Error;
use mln_style::size::Size;
use parking_lot::Mutex;

use super::{DemandGuard, RenderSessionCapabilities, RenderSessionState};
use crate::completion::Resolver;
use crate::frame_pacer::{FramePacer, PacingController, RefreshWaiter};
use crate::log_target;
use crate::map::MapShared;
use crate::render::target::{DeviceLease, Driver, Wake, run_wake};
#[cfg(target_family = "wasm")]
use crate::render::worker;
use crate::render::worker::{SessionQueue, Worker};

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
    /// Counts the resizes sent to the session, which run on the
    /// map's thread before they reach the session's.
    pub(crate) resizes_sent: u64,
    /// Resizes the map has begun. A draw must wait for the target to catch up.
    pub(crate) resizes_started: u64,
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
    /// Teardown closed admission before deciding whether to keep the target
    /// for existing views.
    pub(crate) views_closed: bool,
    /// The target was retained for the last view to release. A subsequent
    /// abandon may change `keep_graphics` after that decision.
    pub(crate) viewed_teardown: bool,
    pub(crate) frame_wake: Option<Wake>,
    pub(crate) redraw_wake: Option<Wake>,
    /// A caller-driven session keeps this until it clears the queue waker,
    /// which can outlive the other wakes while the host holds a view.
    pub(crate) driver_work_wake: Option<Wake>,
}

impl SessionState {
    /// A core worker must finish accepted resizes before detaching. A
    /// caller-thread driver can detach before the map replies to a resize,
    /// since the host may be holding the runtime thread until detach ends.
    pub(crate) fn needs_renderer(&self, driver: Driver) -> bool {
        self.lifecycle == RenderSessionState::Attaching
            || (driver == Driver::CoreWorker
                && self.lifecycle == RenderSessionState::Detaching
                && self.resizes_sent != 0)
    }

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
    pub(crate) fn take_wakes(&mut self, driver: Driver) -> (Option<Wake>, Option<Wake>, Option<Wake>) {
        let core_wake = match driver {
            Driver::CoreWorker => self.driver_work_wake.take(),
            Driver::CallerThread => None,
        };
        (self.frame_wake.take(), self.redraw_wake.take(), core_wake)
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
    Demand { demand: PreparedDemand, follow_up: Wake },
}

/// A demand and the ordering markers recorded under the session lock.
pub(crate) struct PreparedDemand {
    pub(crate) mode: DemandMode,
    pub(crate) origin: DemandOrigin,
    /// How many resizes must land before this frame.
    pub(crate) resizes: u64,
    /// The last map command sent before the demand.
    pub(crate) sequence: u64,
    /// The animation sample the frame needs, or zero if none.
    pub(crate) sample: u64,
    _guard: DemandGuard,
}

/// A demand queues an animation sample, when needed, before the worker task.
#[must_use]
pub(super) struct DemandPosts {
    sample: PostEffect,
    demand: PostEffect,
}

impl DemandPosts {
    pub(super) fn finish(self) {
        self.sample.finish();
        self.demand.finish();
    }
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
    pub(crate) queue: SessionQueue,
    /// The thread that runs the session's work, once it is known: the
    /// runtime's thread for a core worker, and the host's graphics thread for
    /// a caller-driven session once it takes the driver work.
    pub(crate) thread: OnceLock<ThreadId>,
    pub(crate) state: Mutex<SessionState>,
    /// Held while the session's worker runs a task, so an abandon waits for
    /// the graphics work in progress.
    pub(crate) gate: Mutex<()>,
    /// The session's lease on the host's device, which an abandon revokes,
    /// since graphics objects that it keeps hold the device.
    pub(crate) lease: DeviceLease,
    /// Whether the driver is servicing the queue, including its callbacks.
    pub(crate) in_call: AtomicBool,
    pub(super) capabilities: RenderSessionCapabilities,
    /// Runtime service waits for the host to publish this claim. The
    /// callback may abandon the session, so it must leave the graphics gate free.
    pub(crate) claim_gate: Mutex<()>,
    /// Whether the driver-work wake may run: from the start of the last
    /// service until it runs.
    pub(crate) driver_armed: Arc<AtomicBool>,
    /// The first of the map's commands that the session's work waits for, or
    /// `u64::MAX` for none: the map tells the session's thread when it ran a
    /// command only from that one on, so a command that no work waits for
    /// wakes neither a caller's driver nor a core worker.
    pub(crate) awaited_command: Arc<AtomicU64>,
    /// In the browser, whether the session waits for the device
    /// that it asked the browser's WebGPU for: its services build nothing
    /// until the device is there, and the driver-work wake runs then.
    pub(crate) preparing: AtomicBool,
}

impl SessionShared {
    /// Coalesce notifications until the driver has drained its queue.
    pub(crate) fn set_driver_waker(&self, wake: impl Fn() + Send + Sync + 'static) {
        let armed = Arc::clone(&self.driver_armed);
        self.queue.set_waker(Some(Arc::new(move || {
            if armed.swap(false, Ordering::SeqCst) {
                wake();
            }
        })));
    }

    /// Retires the driver wake outside the queue and session locks.
    pub(crate) fn clear_driver_waker(&self) {
        self.queue.set_waker(None);
        let wake = self.state.lock().driver_work_wake.take();
        drop(wake);
    }

    /// The completion of the work `id`, unless an end of the session
    /// completed it first.
    pub(crate) fn take_work<T: Send + 'static>(&self, id: WorkId) -> Option<Resolver<T>> {
        let work: Box<dyn Any + Send> = self.state.lock().pending.remove(&id)?;
        work.downcast::<Resolver<T>>().ok().map(|resolver| *resolver)
    }

    /// The runtime stopped before it could build or finish servicing this
    /// session. Cancel everything it accepted, including tasks still in the
    /// map queue, and leave a failed target available for detach or abandon.
    pub(crate) fn runtime_stopped(&self) {
        let mut state = self.state.lock();
        match state.lifecycle {
            RenderSessionState::Attaching | RenderSessionState::Attached => {
                state.lifecycle = RenderSessionState::Failed;
                state.failure = Some(Error::failed("the runtime stopped"));
            }
            RenderSessionState::Detaching => state.lifecycle = RenderSessionState::Detached,
            _ => {}
        }
        self.end_without_driver(state, || Error::cancelled("the runtime stopped before the command ran"));
    }

    /// No driver will drain these tasks. A queued demand holds the session
    /// alive and locks its state on drop, so close the queue after unlocking.
    fn end_without_driver(&self, mut state: parking_lot::MutexGuard<'_, SessionState>, lost: impl Fn() -> Error) {
        let waiters = state.take_waiters();
        let map = state.map.take();
        let wakes = state.take_wakes(self.driver);
        let init = state.init.take();
        drop(state);
        #[cfg(target_family = "wasm")]
        worker::cancel_preparing(self.id);
        self.clear_driver_waker();
        self.queue.close();
        drop((wakes, init));
        self.lease.revoke();
        if let Some(map) = map {
            if self.driver == Driver::CallerThread {
                map.unbind_session(self.id).finish();
            }
            map.release_target_claim(self.id);
        }
        waiters.settle(&Ok(()), lost);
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
            let (demand, post) =
                self.prepare_demand_locked(&mut state, DemandMode::IfChanged, DemandOrigin::Paced).ok()?;
            let follow_up = state.pacing.as_mut().map(|pacing| {
                pacing.controller.note_demanded();
                pacing.request()
            });
            drop(state);
            post.finish();
            return Some(RedrawAction::Demand { demand, follow_up: follow_up? });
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
        match self.take_redraw_action()? {
            RedrawAction::Wake(wake) => Some(wake),
            RedrawAction::Demand { demand, follow_up } => {
                self.queue.post(move |worker, turn| worker.demand(demand, turn));
                Some(follow_up)
            }
        }
    }

    /// Records a demand against the session's state and returns its ordering
    /// markers and pending guard. The state is locked.
    fn prepare_demand_locked(
        self: &Arc<Self>,
        state: &mut SessionState,
        mode: DemandMode,
        origin: DemandOrigin,
    ) -> Result<(PreparedDemand, PostEffect), Error> {
        check_usable(state)?;
        if state.ring.all_quarantined() {
            return Err(Error::invalid_state(
                "every texture of the ring is quarantined: give the session new textures",
            ));
        }
        let sequence = state.map.as_ref().map_or(0, |map| map.sent_sequence());
        let (sample, post) = state.map.as_ref().map_or((0, PostEffect::empty()), |map| map.frame_demanded());
        state.redraw_armed = true;
        state.pending_demands += 1;
        let demand = PreparedDemand {
            mode,
            origin,
            resizes: state.resizes_sent,
            sequence,
            sample,
            _guard: DemandGuard(Arc::clone(self)),
        };
        Ok((demand, post))
    }

    /// Sends a demand of `origin` in `mode` to the session's worker. The
    /// state is locked.
    pub(super) fn demand_locked(
        self: &Arc<Self>,
        state: &mut SessionState,
        mode: DemandMode,
        origin: DemandOrigin,
    ) -> Result<DemandPosts, Error> {
        let (demand, sample) = self.prepare_demand_locked(state, mode, origin)?;
        let demand = self.queue.post_deferred(move |worker, turn| worker.demand(demand, turn));
        Ok(DemandPosts { sample, demand })
    }

    /// Demands the frame that the map has to draw at `waiter`'s refresh,
    /// unless a demand came first or `waiter`'s pacing ended.
    fn demand_paced(self: &Arc<Self>, waiter: &PacedSession) {
        let mut state = self.state.lock();
        let current = state
            .pacing
            .as_ref()
            .is_some_and(|pacing| core::ptr::addr_eq(Arc::as_ptr(&pacing.waiter), core::ptr::from_ref(waiter)));
        if !current {
            return;
        }
        let has_target = state.has_target;
        let (next_refresh, posts) = if state.redraw_armed || !has_target {
            let Some(pacing) = state.pacing.as_mut() else { return };
            (pacing.controller.note_quiet_refresh(has_target).then(|| pacing.request()), None)
        } else if let Ok(posts) = self.demand_locked(&mut state, DemandMode::IfChanged, DemandOrigin::Paced) {
            let request = state.pacing.as_mut().map(|pacing| {
                pacing.controller.note_demanded();
                pacing.request()
            });
            (request, Some(posts))
        } else {
            state.redraw_armed = true;
            return;
        };
        drop(state);
        if let Some(request) = next_refresh {
            run_wake(request);
        }
        if let Some(posts) = posts {
            posts.finish();
        }
    }

    /// Starts a detach on the session's worker, after the work sent before.
    /// The state is locked, and the session usable or failed.
    pub(super) fn start_detach(&self, mut state: parking_lot::MutexGuard<'_, SessionState>) {
        if self.thread.get().is_none() {
            state.lifecycle = RenderSessionState::Detached;
            return self
                .end_without_driver(state, || Error::target_lost("the render session ended before it attached"));
        }
        state.lifecycle = RenderSessionState::Detaching;
        if state.map.is_none() {
            drop(state);
            return self.runtime_stopped();
        }
        #[cfg(target_family = "wasm")]
        worker::cancel_preparing(self.id);
        let resizes = state.resizes_sent;
        let post = match self.driver {
            Driver::CoreWorker => self.queue.post_deferred(move |worker, turn| {
                worker.after_earlier_work(resizes, |worker, _, turn| worker.detach(turn), turn);
            }),
            // The host may be holding the runtime thread until detach completes.
            Driver::CallerThread => self.queue.post_deferred(Worker::detach),
        };
        drop(state);
        post.finish();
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
        let mut state = self.state.lock();
        if matches!(state.lifecycle, RenderSessionState::Detached | RenderSessionState::Abandoned) {
            drop(state);
            if !keep_graphics && self.driver == Driver::CallerThread {
                self.clear_driver_waker();
            }
            if let Some(done) = done {
                done.resolve(Ok(()));
            }
            return;
        }
        state.release_waiters.extend(done);
        let abandon_caller = self.driver == Driver::CallerThread
            && (force_abandon_caller
                || matches!(state.lifecycle, RenderSessionState::Attaching | RenderSessionState::Failed));
        if keep_graphics || abandon_caller {
            drop(state);
            // A driver call on this thread may hold the gate. Detach instead.
            if self.abandon(Abandoner::Library, keep_graphics).is_ok() {
                return;
            }
            state = self.state.lock();
        }
        if !matches!(
            state.lifecycle,
            RenderSessionState::Detaching | RenderSessionState::Detached | RenderSessionState::Abandoned
        ) {
            self.start_detach(state);
        }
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
    pub(crate) fn abandon(&self, by: Abandoner, keep_graphics: bool) -> Result<u32, Error> {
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
            if self.thread.get().is_none() {
                drop(gate);
                self.end_without_driver(state, || Error::target_lost("the render session was abandoned"));
                return Ok(0);
            }
            state.keep_graphics |= keep_graphics || off_thread || state.abandon_keeps_graphics;
            let kept = if state.keep_graphics { state.graphics_objects } else { 0 };
            (state.take_waiters(), state.map.take(), state.take_wakes(self.driver), kept, state.init.is_some())
        };
        #[cfg(target_family = "wasm")]
        worker::cancel_preparing(self.id);
        // Order unbinding before another attachment can claim the map.
        let unbind = map.as_ref().map(|map| map.unbind_session(self.id));
        // An unbuilt worker skips graphics. Its thread may be waiting for
        // the very claim callback that is abandoning this target.
        let (sender, torn_down) = if self.driver == Driver::CoreWorker && !on_driver && !unbuilt {
            let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let post = self.queue.post_deferred(move |worker, outbox| {
            worker.finish(outbox);
            if let Some(sender) = sender {
                outbox.push(move || drop(sender));
            }
        });
        drop(gate);
        if let Some(unbind) = unbind {
            unbind.finish();
        }
        if let Some(map) = &map {
            map.release_target_claim(self.id);
        }
        post.finish();
        if let Some(receiver) = torn_down {
            // Closing the queue also drops the sender if the runtime failed.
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
        if by == Abandoner::Library && self.driver == Driver::CallerThread {
            self.clear_driver_waker();
        }
        drop(map);
        waiters.settle(&Err(lost()), lost);
        Ok(kept)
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
