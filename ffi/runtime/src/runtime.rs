//! A runtime: the thread that its maps and core-worker render sessions live on,
//! backed by a passive [`mln_engine::Context`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

pub use mln_engine::ContextOptions as RuntimeOptions;
use mln_engine::Registry;
use mln_engine::exec::pool::Pool;
use mln_engine::exec::queue::{PostEffect, Queue, TimedTask};
#[cfg(not(target_family = "wasm"))]
use mln_engine::exec::thread::Joined;
use mln_engine::resources::{CacheDatabaseOperation, ResourceProvider};
#[cfg(has_cache_database)]
use mln_engine::storage::DatabaseFileSource;
use mln_engine::storage::resource::Kind;
use mln_engine::storage::resource_transform::FinishedCallback;
use mln_engine::target::RendererFactory;
use mln_engine::text::local_fonts::LocalGlyphs;
use mln_style::collections::VecMap;
use mln_style::error::Error;
use mln_style::hash::HashMap;
use mln_style::time::Instant;
use parking_lot::Mutex;

use self::burst::{BurstCounter, BurstTicket};
use crate::completion::{Reply, Resolver};
use crate::event::{EventHandler, RuntimeEvent};
use crate::map::{Applied, Map, MapEntry, MapId, MapOptions, MapShared, Published};
use crate::offline::Offline;
use crate::render::{Driver, DriverWork, SessionId, SessionShared};

/// Thread identity for same-thread checks; zero-sized on single-threaded `wasm32`.
#[cfg(not(target_family = "wasm"))]
pub(crate) type ThreadId = std::thread::ThreadId;
#[cfg(target_family = "wasm")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ThreadId;

pub(crate) fn current_thread_id() -> ThreadId {
    #[cfg(not(target_family = "wasm"))]
    {
        std::thread::current().id()
    }
    #[cfg(target_family = "wasm")]
    {
        ThreadId
    }
}

/// A runtime: a thread of its own that holds maps and core-worker render
/// sessions, and the resource loading, cache and offline regions that they
/// share.
///
/// Every call returns at once. Commands run on the runtime's thread in the
/// order they were sent, across the runtime and all its maps, and report
/// through a [`Reply`]. `Clone` is another handle to the same runtime,
/// and any thread may use one.
///
/// The runtime lives until [`release`](Self::release) or
/// [`dispose`](Self::dispose), or until its last handle and its last map
/// are dropped. A handler or provider that holds a handle keeps it alive
/// until then.
///
/// Unless the runtime was released or disposed, the drop of the last of its
/// handles and maps returns once the runtime's threads have ended: its own
/// and its file sources'. A worker that loads over HTTP and is stuck in a
/// name lookup or a TCP connect is waited for up to a second, then left to
/// end alone. The host's handlers, providers and transforms that the runtime
/// holds are dropped on its thread meanwhile, so they mustn't wait for the
/// thread that drops it. A drop on a thread of the library, such as in a
/// handler or callback that the library runs, doesn't wait: it leaves the
/// runtime's threads to end alone.
///
/// A panic in the work of the runtime or its maps is a bug in the library,
/// and stops the runtime instead of the process. It logs the panic, the
/// command that panicked fails with
/// [`ErrorKind::Failed`](mln_style::error::ErrorKind), those that waited are
/// cancelled, and the commands sent to the runtime and its maps after fail
/// with `ErrorKind::Failed`. Release its maps and the runtime then.
#[derive(Clone)]
pub struct Runtime {
    pub(crate) shared: Arc<RuntimeShared>,
}

impl std::fmt::Debug for Runtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Runtime").field("thread", &self.shared.thread).finish()
    }
}

mod burst {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The count of the tasks that were posted into a burst and haven't begun.
    #[derive(Clone, Default)]
    pub(super) struct BurstCounter(Arc<AtomicUsize>);

    /// Proof that [`BurstCounter::count_task`] counted a task.
    pub(super) struct BurstTicket(());

    impl BurstCounter {
        /// Counts a task that is about to be posted.
        #[must_use]
        pub(super) fn count_task(&self) -> BurstTicket {
            self.0.fetch_add(1, Ordering::SeqCst);
            BurstTicket(())
        }

        /// Uncounts the task that `ticket` stands for as it begins, and
        /// returns the count from before.
        pub(super) fn redeem(&self, _ticket: BurstTicket) -> usize {
            self.0.fetch_sub(1, Ordering::SeqCst)
        }
    }
}

struct Lifecycle {
    released: bool,
    live_maps: usize,
    shut_down: bool,
}

pub(crate) struct RuntimeShared {
    queue: CoreQueue,
    /// The tasks that [`post`](Self::post) sent and the thread hasn't run.
    queued: BurstCounter,
    thread: ThreadId,
    lifecycle: Mutex<Lifecycle>,
    /// Why the runtime stopped, once a panic in its work stopped it.
    failure: Arc<OnceLock<Error>>,
    next_map_id: AtomicU64,
    /// Shared caches, registry, pool, and tile-worker settings for renderers
    /// attached to maps of this runtime.
    pub(crate) renderer_factory: RendererFactory,
    /// The runtime's thread, which the drop waits for after the shutdown
    /// unless a release or disposal detached it, except in the browser,
    /// where the thread is the host's.
    #[cfg(not(target_family = "wasm"))]
    thread_end: Option<Joined>,
}

impl RuntimeShared {
    /// Runs `task` on the runtime's thread, after everything sent before it,
    /// in the burst of the tasks queued with it.
    pub(crate) fn post(&self, task: impl FnOnce(&mut RuntimeCore, &mut Outbox) + Send + 'static) {
        self.post_deferred(task).finish();
    }

    /// Like [`post`](Self::post), deferring callbacks until the caller unlocks.
    pub(crate) fn post_deferred(
        &self,
        task: impl FnOnce(&mut RuntimeCore, &mut Outbox) + Send + 'static,
    ) -> PostEffect {
        let ticket = self.queued.count_task();
        self.queue.post_deferred(move |core| run(core, task, Some(ticket)))
    }

    /// Install a runtime-owned driver before binding, once the host has
    /// published the claim. If the runtime stopped, there will be no driver
    /// to receive the binding or cancel pending work.
    pub(crate) fn post_bind(
        &self,
        map: MapId,
        session: Arc<SessionShared>,
        task: impl FnOnce(&mut RuntimeCore, &mut Outbox) + Send + 'static,
    ) -> PostEffect {
        if session.driver == Driver::CallerThread {
            return self.post_deferred(task);
        }
        let ticket = self.queued.count_task();
        self.queue.post_deferred(move |core| {
            drop(session.claim_gate.lock());
            if let Some(runtime) = core.as_mut() {
                runtime.drive(map, session);
                run(core, task, Some(ticket));
            } else {
                session.runtime_stopped();
            }
        })
    }

    /// Posts `task` to remove a closed map, decrements `live_maps`, and
    /// triggers shutdown if the runtime was already disposed and this was its
    /// last map. Runs `stopped` if the runtime already let go of its state.
    ///
    /// Both the enqueue and the decrement happen under `lifecycle` so
    /// `live_maps` is decremented before `task` (and its reply) can run, and
    /// map removal is always ordered before shutdown.
    pub(crate) fn remove_map<V: Send + 'static>(
        &self,
        value: V,
        task: impl FnOnce(&mut RuntimeCore, &mut Outbox, V) + Send + 'static,
        stopped: impl FnOnce(V) + Send + 'static,
    ) {
        let ticket = self.queued.count_task();
        let (shut_down, post) = {
            let mut lifecycle = self.lifecycle.lock();
            lifecycle.live_maps -= 1;
            let shut_down = lifecycle.released && lifecycle.live_maps == 0 && !lifecycle.shut_down;
            lifecycle.shut_down |= shut_down;
            let post = self.queue.try_post(move |core| {
                if core.is_live() {
                    run(core, move |core, outbox| task(core, outbox, value), Some(ticket));
                } else {
                    stopped(value);
                }
            });
            (shut_down, post)
        };
        match post {
            Ok(post) => post.finish(),
            Err(rejected) => rejected(&mut CoreState::Stopped),
        }
        if shut_down {
            #[cfg(not(target_family = "wasm"))]
            self.shut_down(None, None);
            #[cfg(target_family = "wasm")]
            self.shut_down(None);
        }
    }

    /// Runs `task` on the runtime's thread, after everything sent before it,
    /// outside the bursts of the tasks that [`post`](Self::post) sends: it
    /// neither starts one nor counts in one.
    pub(crate) fn post_apart(&self, task: impl FnOnce(&mut RuntimeCore, &mut Outbox) + Send + 'static) -> PostEffect {
        self.queue.post_deferred(move |core| run(core, task, None))
    }

    /// Orders `task` before shutdown or returns it to drop after unlocking.
    pub(crate) fn post_if_running(
        &self,
        task: impl FnOnce(&mut RuntimeCore, &mut Outbox) + Send + 'static,
    ) -> PostEffect {
        let lifecycle = self.lifecycle.lock();
        if lifecycle.shut_down { PostEffect::drop_later(task) } else { self.post_deferred(task) }
    }

    pub(crate) fn thread(&self) -> ThreadId {
        self.thread
    }

    /// Leaves the runtime's thread to end alone, for a release or disposal,
    /// which don't wait for it.
    #[cfg_attr(
        target_family = "wasm",
        expect(clippy::unused_self, reason = "wasm32 has no dedicated runtime thread to detach")
    )]
    fn detach_thread(&self) {
        #[cfg(not(target_family = "wasm"))]
        if let Some(thread) = &self.thread_end {
            thread.detach();
        }
    }

    fn check_live(&self) -> Result<(), Error> {
        if self.lifecycle.lock().released {
            return Err(released());
        }
        self.check_running()
    }

    /// Fails once a panic in the runtime's work stopped it.
    pub(crate) fn check_running(&self) -> Result<(), Error> {
        self.failure.get().map_or(Ok(()), |failure| Err(failure.clone()))
    }

    /// Tears the runtime down on its thread, after the commands sent before.
    /// When `on_shutdown` is given, notifies it once `RuntimeCore` has dropped
    /// with whether core-worker views are still keeping the queue alive.
    fn shut_down(
        &self,
        release: Option<Resolver<()>>,
        #[cfg(not(target_family = "wasm"))] on_shutdown: Option<std::sync::mpsc::SyncSender<bool>>,
    ) {
        let queue = self.queue.clone();
        let pool = self.renderer_factory.pool().clone();
        self.queue.post(move |core| {
            let mut drivers = HashMap::default();
            if let CoreState::Live(mut runtime) = std::mem::replace(core, CoreState::Stopped) {
                drivers = std::mem::take(&mut runtime.drivers);
                drivers.retain(|_, driver| driver.shut_down());
                // Drop maps, event handler, and `Context`
                // (which shuts down the cache database and network file source).
                drop(runtime);
            }
            if let Some(done) = release {
                pool.shut_down_and_wait();
                queue.post(move |_| done.resolve(Ok(())));
            }
            let draining = !drivers.is_empty();
            if draining {
                *core = CoreState::DrainingViews { drivers, queue };
            } else {
                queue.stop();
            }
            #[cfg(not(target_family = "wasm"))]
            if let Some(tx) = on_shutdown {
                let _ = tx.send(draining);
            }
        });
    }
}

impl Drop for RuntimeShared {
    /// Shuts the runtime down unless it has, then waits for its thread as
    /// `thread_end` drops (detaching the thread when open [`FrameView`](crate::FrameView)s
    /// still keep the queue draining so dropping the runtime on the view's
    /// thread never deadlocks).
    fn drop(&mut self) {
        if !self.lifecycle.get_mut().shut_down {
            #[cfg(not(target_family = "wasm"))]
            {
                if self.thread_end.is_some() && !mln_engine::exec::thread::is_library_thread() {
                    let (tx, rx) = std::sync::mpsc::sync_channel(1);
                    self.shut_down(None, Some(tx));
                    if rx.recv() == Ok(true) {
                        self.detach_thread();
                    }
                    return;
                }
                self.shut_down(None, None);
            }
            #[cfg(target_family = "wasm")]
            self.shut_down(None);
        }
    }
}

/// The error of a call that needs the cache database, on a runtime without one.
#[cfg(not(has_cache_database))]
pub(crate) fn no_database() -> Error {
    Error::unsupported(if cfg!(target_family = "wasm") {
        "the browser build has no cache database: the browser caches the requests"
    } else {
        "mln-rs was built without its `sqlite-cache` feature, so it has no cache database"
    })
}

fn released() -> Error {
    Error::invalid_state("the runtime was released")
}

/// State owned by the runtime thread's [`CoreQueue`].
pub(crate) enum CoreState {
    Live(Box<RuntimeCore>),
    /// Only torn-down sessions holding targets for open
    /// [`FrameView`](crate::FrameView)s remain. The queue stops once the
    /// last view releases its target on this thread.
    DrainingViews {
        drivers: HashMap<SessionId, DriverWork>,
        queue: CoreQueue,
    },
    Stopped,
}

impl CoreState {
    fn service_driver(&mut self, id: SessionId, map: MapId) {
        if let Self::DrainingViews { drivers, queue } = self {
            if let Some(driver) = drivers.get(&id) {
                let _ = driver.service();
                if driver.is_finished() {
                    drivers.remove(&id);
                }
            }
            if drivers.is_empty() {
                queue.stop();
                *self = Self::Stopped;
            }
            return;
        }
        run(self, |core, _| core.ready.lock().sessions.push_back((id, map)), None);
    }

    pub(crate) fn is_live(&self) -> bool {
        matches!(self, CoreState::Live(_))
    }

    pub(crate) fn as_mut(&mut self) -> Option<&mut RuntimeCore> {
        match self {
            CoreState::Live(runtime) => Some(runtime),
            CoreState::DrainingViews { .. } | CoreState::Stopped => None,
        }
    }

    fn take_live(&mut self) -> Option<Box<RuntimeCore>> {
        if self.is_live() {
            match std::mem::replace(self, CoreState::Stopped) {
                CoreState::Live(runtime) => Some(runtime),
                CoreState::DrainingViews { .. } | CoreState::Stopped => None,
            }
        } else {
            None
        }
    }
}

/// The work of a runtime's thread, which owns the runtime's state.
pub(crate) type CoreQueue = Queue<CoreState>;

/// Posts a database callback's result back onto `queue` so SQLite work never
/// blocks the runtime thread.
#[cfg(has_cache_database)]
pub(crate) fn reply_on<T: Send + 'static, E: Into<Error>>(
    queue: CoreQueue,
    resolver: Resolver<T>,
) -> impl FnOnce(Result<T, E>) + Send + 'static {
    move |result| {
        let result = result.map_err(Into::into);
        queue.post(move |_| resolver.resolve(result));
    }
}

/// Where a runtime's background work runs, and where its results come back.
#[derive(Clone)]
pub(crate) struct Background {
    pub(crate) pool: Pool,
    pub(crate) queue: CoreQueue,
}

/// Posts `task` to the runtime thread that runs `queue`.
pub(crate) fn post(queue: &CoreQueue, task: impl FnOnce(&mut RuntimeCore, &mut Outbox) + Send + 'static) {
    queue.post(move |core| run(core, task, None));
}

/// Posts `task` to the runtime thread that runs `queue`, to run once
/// `deadline` passed.
pub(crate) fn post_at(
    queue: &CoreQueue,
    deadline: Instant,
    task: impl FnOnce(&mut RuntimeCore, &mut Outbox) + Send + 'static,
) -> TimedTask {
    queue.post_at(deadline, move |core| run(core, task, None))
}

/// Runs `task` on the runtime's state, then delivers what it sends to the
/// host. A task that comes after the runtime shut down drops, which cancels
/// its completions. A task that [`RuntimeShared::post`] or
/// [`RuntimeShared::remove_map`] sent runs in its burst.
fn run(core: &mut CoreState, task: impl FnOnce(&mut RuntimeCore, &mut Outbox), ticket: Option<BurstTicket>) {
    let Some(state) = core.as_mut() else { return };
    let mut outbox = Outbox { deliveries: std::mem::take(&mut state.spare_deliveries) };
    state.ready.lock().active = true;
    let ran = mln_engine::exec::panic::catch(|| {
        let in_burst = ticket.is_some();
        if let Some(ticket) = ticket {
            state.begin_burst_task(ticket);
        }
        task(state, &mut outbox);
        if in_burst {
            state.end_burst_task(&mut outbox);
        }
        // Only the drivers woken by this task run inline. Work that comes
        // from their service or callbacks takes its own turn on the queue.
        state.ready.lock().active = false;
        loop {
            let next = state.ready.lock().sessions.pop_front();
            let Some((id, map)) = next else { break };
            outbox.send();
            state.service_driver(id, map, &mut outbox);
        }
    });
    match ran {
        Ok(()) => state.spare_deliveries = outbox.deliver(),
        Err(message) => {
            fail(core, &message);
            outbox.deliver();
        }
    }
}

/// Stops the runtime after a panic in its work, a bug in the library: its
/// state drops, as at a shutdown, which cancels the completions of the
/// commands that it held, and the commands sent from now on fail.
fn fail(core: &mut CoreState, message: &str) {
    let Some(state) = core.take_live() else { return };
    let error = Error::failed(format!("the runtime stopped after a panic in the library: {message}"));
    let _ = state.failure.set(error);
    // The panic may have left the state half-changed, so its drop may panic
    // too.
    let _ = mln_engine::exec::panic::catch(move || drop(state));
}

/// What a task sends to the host: event batches and results, in order. They
/// go out once the task is done with the runtime's state, so host code that
/// runs never finds it borrowed.
#[derive(Default)]
pub(crate) struct Outbox {
    deliveries: Vec<Box<dyn FnOnce()>>,
}

impl Outbox {
    pub(crate) fn push(&mut self, delivery: impl FnOnce() + 'static) {
        self.deliveries.push(Box::new(delivery));
    }

    pub(crate) fn resolve<T: 'static>(&mut self, resolver: Resolver<T>, result: Result<T, Error>) {
        // A success whose result is discarded runs nothing.
        if resolver.discards() && result.is_ok() {
            return resolver.resolve(result);
        }
        self.push(move || resolver.resolve(result));
    }

    /// Delivers what the outbox holds, and returns its emptied buffer.
    pub(crate) fn deliver(mut self) -> Vec<Box<dyn FnOnce()>> {
        self.send();
        self.deliveries
    }

    pub(crate) fn send(&mut self) {
        for delivery in self.deliveries.drain(..) {
            delivery();
        }
    }
}

/// Driver wakes from inside a runtime task, drained before the task returns.
/// Other threads and browser calls between tasks post to the core queue.
#[derive(Default)]
struct ReadyDrivers {
    active: bool,
    sessions: VecDeque<(SessionId, MapId)>,
}

/// The runtime's state, on its thread.
pub(crate) struct RuntimeCore {
    /// Drivers serviced by the runtime thread. Declared
    /// first so they tear down before maps and the shared context.
    drivers: HashMap<SessionId, DriverWork>,
    ready: Arc<Mutex<ReadyDrivers>>,
    /// Declared before `context`, so the maps drop before the file sources they
    /// use.
    pub(crate) maps: VecMap<MapId, MapEntry>,
    pub(crate) event_handler: Option<EventHandler>,
    /// Passive engine context owning the registry, worker pool, glyph cache,
    /// font face engine, file sources, cache database, and resource hooks.
    pub(crate) context: mln_engine::Context,
    /// The runtime's thread's work.
    pub(crate) queue: CoreQueue,
    /// [`RuntimeShared::queued`].
    queued: BurstCounter,
    /// [`RuntimeShared::failure`].
    failure: Arc<OnceLock<Error>>,
    /// The tasks of the burst in progress that haven't finished.
    burst_left: usize,
    /// Whether the maps hold their updates back for the burst.
    holding: bool,
    /// The buffer of the outbox that the next task takes, so that each task
    /// reuses the last one's.
    spare_deliveries: Vec<Box<dyn FnOnce()>>,
}

impl RuntimeCore {
    fn new(
        context: mln_engine::Context,
        queue: CoreQueue,
        queued: BurstCounter,
        failure: Arc<OnceLock<Error>>,
    ) -> Self {
        RuntimeCore {
            drivers: HashMap::default(),
            ready: Arc::default(),
            maps: VecMap::new(),
            event_handler: None,
            context,
            queue,
            queued,
            failure,
            burst_left: 0,
            holding: false,
            spare_deliveries: Vec::new(),
        }
    }

    /// The runtime owns the driver until its graphics work ends, including
    /// any target kept alive by an open frame view.
    fn drive(&mut self, map: MapId, shared: Arc<SessionShared>) {
        let id = shared.id;
        let ready = Arc::clone(&self.ready);
        let queue = self.queue.downgrade();
        let thread = current_thread_id();
        shared.set_driver_waker(move || {
            if current_thread_id() == thread {
                let mut ready = ready.lock();
                if ready.active {
                    ready.sessions.push_back((id, map));
                    return;
                }
            }
            if let Some(queue) = queue.upgrade() {
                queue.post(move |core| core.service_driver(id, map));
            }
        });
        self.drivers.insert(id, DriverWork::new(shared));
    }

    fn service_driver(&mut self, id: SessionId, map: MapId, outbox: &mut Outbox) {
        let Some(driver) = self.drivers.remove(&id) else { return };
        let _ = driver.service_with(|queue, worker| {
            if let Some(entry) = self.maps.get(&map) {
                if entry.collect_reports(|| queue.run_one(worker)) {
                    crate::map::flush(self, map, outbox);
                }
            } else {
                queue.run_one(worker);
            }
            outbox.send();
        });
        if !driver.is_finished() {
            self.drivers.insert(id, driver);
        }
    }

    /// Starts a task that [`RuntimeShared::post`] sent. The tasks that were
    /// queued when a burst's first one starts make up the burst, and while a
    /// burst of more than one runs, the maps hold their updates back, so that
    /// a render session draws what the whole burst changed in one frame. A
    /// task sent during a burst is in the next one, so a host that keeps
    /// sending holds no update back for longer than a burst.
    fn begin_burst_task(&mut self, ticket: BurstTicket) {
        let queued = self.queued.redeem(ticket);
        if self.burst_left == 0 {
            self.burst_left = queued;
            self.holding = queued > 1;
            if self.holding {
                self.maps.values_mut().for_each(|entry| entry.map.hold_updates());
            }
        }
    }

    /// Ends a task of the burst, and after its last, shows what the maps
    /// held back, and tells their sessions what ran meanwhile.
    fn end_burst_task(&mut self, outbox: &mut Outbox) {
        self.burst_left = self.burst_left.saturating_sub(1);
        if self.burst_left > 0 || !std::mem::take(&mut self.holding) {
            return;
        }
        let ids: Vec<MapId> = self.maps.keys().copied().collect();
        for id in ids {
            if let Some(entry) = self.maps.get_mut(&id) {
                entry.map.release_updates();
            }
            crate::map::flush(self, id, outbox);
            if let Some(entry) = self.maps.get_mut(&id) {
                crate::map::report_held(entry);
            }
        }
    }

    /// Whether the maps hold their updates back for a burst.
    pub(crate) fn holding_updates(&self) -> bool {
        self.holding
    }

    /// Where the runtime's background work runs, and its results come back.
    pub(crate) fn background(&self) -> Background {
        Background { pool: self.context.pool().clone(), queue: self.queue.clone() }
    }

    /// Sends `events` to the event handler.
    pub(crate) fn send_events(&self, events: Vec<RuntimeEvent>, outbox: &mut Outbox) {
        if events.is_empty() {
            return;
        }
        if let Some(handler) = self.event_handler.clone() {
            outbox.push(move || handler(&events));
        }
    }
}

impl Runtime {
    /// Starts a runtime and its thread, with the built-in registrations.
    ///
    /// In the browser, the runtime's thread is the one that calls this, which
    /// a wasm instance has only one of, and the runtime never blocks it: its
    /// commands run in tasks of their own on the browser's event loop
    /// (`web::pump`), never inside the call that sends them.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) when the
    /// cache database file can't be opened or created, or `user_agent` isn't a
    /// valid HTTP `User-Agent` header value, and in the browser
    /// with [`ErrorKind::Unsupported`](mln_style::error::ErrorKind) for a cache path.
    pub fn new(options: &RuntimeOptions) -> Result<Runtime, Error> {
        Self::with_registry(options, mln_builtins::registry())
    }

    /// Starts a runtime and its thread, whose maps parse their styles
    /// against `registry`, and whose renderers and tile workers use it. In
    /// the browser, the tile workers' Web Workers must serve with registries
    /// filled by the same calls (`web::tile_worker::serve`), or use
    /// `with_registry_and_web_worker_plan` (available on `wasm32`)
    /// when `registry` was assembled from custom built-in and plugin steps.
    ///
    /// Fails as [`new`](Self::new) does.
    pub fn with_registry(options: &RuntimeOptions, registry: Arc<Registry>) -> Result<Runtime, Error> {
        let context = mln_engine::Context::with_registry(options, registry)?;
        Self::from_context(context)
    }

    /// Starts a runtime as [`with_registry`](Self::with_registry) does, and
    /// configures browser tile workers according to `plan`.
    ///
    /// Fails as [`new`](Self::new) does.
    #[cfg(target_family = "wasm")]
    pub fn with_registry_and_web_worker_plan(
        options: &RuntimeOptions,
        registry: Arc<Registry>,
        plan: crate::web::WebWorkerRegistryPlan,
    ) -> Result<Runtime, Error> {
        let context = mln_engine::Context::with_registry_and_web_worker_plan(options, registry, plan)?;
        Self::from_context(context)
    }

    fn from_context(context: mln_engine::Context) -> Result<Runtime, Error> {
        // The first map that uses the system's fonts waits until their
        // matcher loads. Loading it from the runtime's start lets that
        // overlap whatever the host does before it creates the map.
        #[cfg(all(feature = "system-fonts", not(target_family = "wasm")))]
        mln_engine::text::system_fonts::prefetch();
        let queued = BurstCounter::default();
        let failure = Arc::new(OnceLock::new());
        let queue = CoreQueue::default();
        let renderer_factory = context.renderer_factory(LocalGlyphs::default());
        // A panic in a task of the runtime's maps or their sessions stops the
        // runtime, as one on its thread does.
        let failing = queue.downgrade();
        renderer_factory.pool().set_panic_handler(Some(Arc::new(move |message| {
            if let Some(queue) = failing.upgrade() {
                queue.post(move |core| fail(core, &message));
            }
        })));
        #[cfg(not(target_family = "wasm"))]
        let (thread, thread_end) = Self::start(context, queue.clone(), queued.clone(), Arc::clone(&failure))?;
        #[cfg(target_family = "wasm")]
        let thread = Self::start(context, queue.clone(), queued.clone(), Arc::clone(&failure))?;
        Ok(Runtime {
            shared: Arc::new(RuntimeShared {
                queue,
                queued,
                thread,
                lifecycle: Mutex::new(Lifecycle { released: false, live_maps: 0, shut_down: false }),
                failure,
                next_map_id: AtomicU64::new(1),
                renderer_factory,
                #[cfg(not(target_family = "wasm"))]
                thread_end,
            }),
        })
    }

    /// Builds the runtime's state on a thread of its own, which owns it and
    /// runs `queue` until the runtime shuts down.
    #[cfg(not(target_family = "wasm"))]
    fn start(
        context: mln_engine::Context,
        queue: CoreQueue,
        queued: BurstCounter,
        failure: Arc<OnceLock<Error>>,
    ) -> Result<(ThreadId, Option<Joined>), Error> {
        // Its maps' frames, and the core worker's renders, are made here.
        let thread = mln_engine::exec::thread::spawn_with_priority(
            "Runtime",
            mln_engine::exec::thread::Priority::Display,
            move || {
                // A renderer forgotten with its graphics can keep a pool
                // handle, so stop the workers when the runtime thread exits.
                struct StopPool(Pool);
                impl Drop for StopPool {
                    fn drop(&mut self) {
                        self.0.shut_down();
                    }
                }
                let _stop_pool = StopPool(context.pool().clone());
                queue.run_until_closed(|| {
                    CoreState::Live(Box::new(RuntimeCore::new(context, queue.clone(), queued, failure)))
                });
            },
        )
        .map_err(|error| Error::failed(format!("can't start the runtime's thread: {error}")))?;
        let thread_id = thread.thread().id();
        // The thread ends by itself once the runtime shuts down.
        Ok((thread_id, Some(Joined::new(thread))))
    }

    /// Builds the runtime's state on this thread, where the instance's pump
    /// runs `queue` with it until the runtime shuts down.
    #[cfg(target_family = "wasm")]
    #[expect(clippy::unnecessary_wraps, reason = "the threads of other builds can fail to start")]
    fn start(
        context: mln_engine::Context,
        queue: CoreQueue,
        queued: BurstCounter,
        failure: Arc<OnceLock<Error>>,
    ) -> Result<ThreadId, Error> {
        let core = CoreState::Live(Box::new(RuntimeCore::new(context, queue.clone(), queued, failure)));
        crate::web::drive(queue, core);
        Ok(current_thread_id())
    }

    /// What the runtime's maps parse against, their renderers draw and
    /// their tile workers lay out.
    #[must_use]
    pub fn registry(&self) -> &Arc<Registry> {
        self.shared.renderer_factory.registry()
    }

    /// Sends a command to the runtime's thread.
    fn command<T: Send + 'static>(
        &self,
        reply: Reply<T>,
        command: impl FnOnce(&mut RuntimeCore, &mut Outbox, Resolver<T>) + Send + 'static,
    ) -> Result<(), Error> {
        self.shared.check_live()?;
        let resolver = reply.into_resolver();
        self.shared.post(move |core, outbox| command(core, outbox, resolver));
        Ok(())
    }

    /// Sends a command that runs on the runtime's state and completes at once.
    pub(crate) fn apply<T: Send + 'static>(
        &self,
        reply: Reply<T>,
        apply: impl FnOnce(&mut RuntimeCore) -> Result<T, Error> + Send + 'static,
    ) -> Result<(), Error> {
        self.command(reply, move |core, outbox, resolver| {
            let result = apply(core);
            outbox.resolve(resolver, result);
        })
    }

    /// Creates a map on the runtime.
    ///
    /// The map's handle is ready at once, and the commands sent to it wait
    /// for the map to be built. The creation reply runs before the event
    /// handler sees any events from this map. If building fails, `reply`
    /// reports why and those commands fail with
    /// [`ErrorKind::InvalidState`](mln_style::error::ErrorKind).
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for an
    /// empty size or a pixel ratio that isn't finite and positive.
    pub fn create_map(&self, options: MapOptions, reply: Reply<Applied>) -> Result<Map, Error> {
        self.create_map_with(options, reply, Ok)
    }

    /// Like [`create_map`](Self::create_map), running `before_post` with the
    /// map handle before posting creation to the runtime's thread.
    ///
    /// Use this when the caller must publish the handle (for example, in an
    /// FFI handle table and out-parameter) before `reply` or creation events
    /// can observe it. If `before_post` returns `Err`, creation is not posted
    /// and `reply` is dropped without running.
    #[doc(hidden)]
    pub fn create_map_with<R, E: From<Error>>(
        &self,
        options: MapOptions,
        reply: Reply<Applied>,
        before_post: impl FnOnce(Map) -> Result<R, E>,
    ) -> Result<R, E> {
        // The hook may retain a handle even if publication fails. Retire
        // it through the same once-only removal that returns the reservation
        // when the last handle drops.
        struct Reservation {
            map: Map,
            committed: bool,
        }

        impl Drop for Reservation {
            fn drop(&mut self) {
                if !self.committed {
                    let _ = self.map.dispose(Reply::ignore());
                }
            }
        }

        let size = options.map.size;
        if size.is_empty() {
            return Err(Error::invalid_argument("the map's size must not be empty").into());
        }
        mln_engine::map::validate_scale_factor(options.map.scale_factor)?;
        self.shared.check_running()?;
        {
            let mut lifecycle = self.shared.lifecycle.lock();
            if lifecycle.released {
                return Err(released().into());
            }
            lifecycle.live_maps += 1;
        }
        let id = MapId(self.shared.next_map_id.fetch_add(1, Ordering::Relaxed));
        let published = Arc::new(Published::new(options.event_mask));
        let map = Map::new(MapShared::new(id, Arc::clone(&self.shared), &options, Arc::clone(&published)));
        let mut reservation = Reservation { map, committed: false };
        let result = before_post(reservation.map.clone())?;
        let resolver = reply.into_resolver();
        reservation.committed = true;
        self.shared.post(move |core, outbox| crate::map::create(core, id, &options, published, resolver, outbox));
        Ok(result)
    }

    /// Sends the events of the runtime and its maps to `handler`, in batches
    /// on the runtime's thread. It replaces the handler before.
    pub fn set_event_handler(
        &self,
        handler: impl Fn(&[RuntimeEvent]) + Send + Sync + 'static,
        reply: Reply<()>,
    ) -> Result<(), Error> {
        let handler: EventHandler = Arc::new(handler);
        self.command(reply, move |core, outbox, resolver| {
            let previous = core.event_handler.replace(handler);
            outbox.push(move || drop(previous));
            outbox.resolve(resolver, Ok(()));
        })
    }

    /// Stops sending events to a handler.
    pub fn clear_event_handler(&self, reply: Reply<()>) -> Result<(), Error> {
        self.command(reply, move |core, outbox, resolver| {
            let previous = core.event_handler.take();
            outbox.push(move || drop(previous));
            outbox.resolve(resolver, Ok(()));
        })
    }

    /// Serves the runtime's network requests that `provider` serves through
    /// it, and the rest as usual. It replaces the provider before.
    pub fn set_resource_provider(&self, provider: impl ResourceProvider, reply: Reply<()>) -> Result<(), Error> {
        self.apply(reply, move |core| {
            core.context.set_resource_provider(provider);
            Ok(())
        })
    }

    /// Removes the resource provider, so the library loads every request
    /// itself.
    pub fn clear_resource_provider(&self, reply: Reply<()>) -> Result<(), Error> {
        self.apply(reply, |core| {
            core.context.clear_resource_provider();
            Ok(())
        })
    }

    /// Changes the runtime's network requests before they go out:
    /// `transform` gets the resource's kind and URL, and answers through the
    /// callback, now or later and on any thread, with the URL to load instead
    /// and the HTTP headers to add, or the error to fail the request with.
    /// It runs before every attempt of a request, a retry or a revalidation
    /// too, with the URL as requested. It replaces the transform before.
    ///
    /// Header names that the library manages, such as `Range` or `Host`, are
    /// dropped, and a later value of a name replaces an earlier one. `Accept`
    /// and `User-Agent` replace the defaults the library sends. A redirect
    /// to another origin drops the headers.
    ///
    /// In the browser, cross-origin requests with added headers require the
    /// server's CORS preflight, and requests with added headers do not follow
    /// redirects so headers cannot leak across origins.
    pub fn set_resource_transform(
        &self,
        transform: impl Fn(Kind, &str, FinishedCallback) + Send + Sync + 'static,
        reply: Reply<()>,
    ) -> Result<(), Error> {
        self.apply(reply, move |core| {
            core.context.set_resource_transform(transform);
            Ok(())
        })
    }

    /// Stops changing network requests.
    pub fn clear_resource_transform(&self, reply: Reply<()>) -> Result<(), Error> {
        self.apply(reply, |core| {
            core.context.clear_resource_transform();
            Ok(())
        })
    }

    /// Runs a maintenance action on the cache database or in-memory ambient
    /// cache.
    ///
    /// Fails with [`ErrorKind::Unsupported`](mln_style::error::ErrorKind)
    /// when there is no ambient cache: in the browser, or natively with
    /// neither `sqlite-cache` nor `memory-cache`.
    #[cfg_attr(
        not(any(has_cache_database, has_memory_cache)),
        expect(clippy::unused_self, reason = "the call of a runtime with a cache")
    )]
    pub fn run_cache_database_operation(
        &self,
        operation: CacheDatabaseOperation,
        reply: Reply<()>,
    ) -> Result<(), Error> {
        #[cfg(has_cache_database)]
        {
            self.command(reply, move |core, _, resolver| {
                let database = core.context.cache_database();
                let reply = reply_on(core.queue.clone(), resolver);
                database.maintain(operation, reply);
            })
        }
        #[cfg(all(not(has_cache_database), has_memory_cache))]
        {
            self.apply(reply, move |core| core.context.run_cache_database_operation(operation))
        }
        #[cfg(not(any(has_cache_database, has_memory_cache)))]
        {
            let _ = (operation, reply);
            Err(no_database())
        }
    }

    /// Limits the ambient cache to `size` bytes. Offline regions don't count
    /// toward it.
    ///
    /// Fails with [`ErrorKind::Unsupported`](mln_style::error::ErrorKind)
    /// when there is no ambient cache: in the browser, or natively with
    /// neither `sqlite-cache` nor `memory-cache`.
    #[cfg_attr(
        not(any(has_cache_database, has_memory_cache)),
        expect(clippy::unused_self, reason = "the call of a runtime with a cache")
    )]
    pub fn set_maximum_ambient_cache_size(&self, size: u64, reply: Reply<()>) -> Result<(), Error> {
        #[cfg(has_cache_database)]
        {
            self.command(reply, move |core, _, resolver| {
                core.context
                    .cache_database()
                    .set_maximum_ambient_cache_size(size, reply_on(core.queue.clone(), resolver));
            })
        }
        #[cfg(all(not(has_cache_database), has_memory_cache))]
        {
            self.apply(reply, move |core| core.context.set_maximum_ambient_cache_size(size))
        }
        #[cfg(not(any(has_cache_database, has_memory_cache)))]
        {
            let _ = (size, reply);
            Err(no_database())
        }
    }

    /// The offline regions in the runtime's cache database.
    #[must_use]
    pub fn offline(&self) -> Offline<'_> {
        Offline::new(self)
    }

    /// Submits an asynchronous offline-database operation on the runtime's
    /// cache database without blocking the runtime thread.
    #[cfg(has_cache_database)]
    pub(crate) fn offline_command<T: Send + 'static>(
        &self,
        reply: Reply<T>,
        command: impl FnOnce(&DatabaseFileSource, &RuntimeCore, Resolver<T>) + Send + 'static,
    ) -> Result<(), Error> {
        self.command(reply, move |core, _, resolver| command(core.context.cache_database(), core, resolver))
    }

    /// Shuts the runtime down. `reply` reports when its thread has
    /// let go of its maps' resources, its file sources, and its worker pool
    /// (joining those threads, subject to the 1-second cap on stuck HTTP
    /// lookups/connects). Only the runtime's own thread still returns after
    /// delivering the reply.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) while the
    /// runtime has maps that aren't released, or when the runtime was
    /// released already. Every call on the runtime fails the same way after.
    pub fn release(&self, reply: Reply<()>) -> Result<(), Error> {
        {
            let mut lifecycle = self.shared.lifecycle.lock();
            if lifecycle.released {
                return Err(released());
            }
            if lifecycle.live_maps > 0 {
                return Err(Error::invalid_state("release the runtime's maps first"));
            }
            lifecycle.released = true;
            lifecycle.shut_down = true;
        }
        self.shared.detach_thread();
        #[cfg(not(target_family = "wasm"))]
        self.shared.shut_down(Some(reply.into_resolver()), None);
        #[cfg(target_family = "wasm")]
        self.shared.shut_down(Some(reply.into_resolver()));
        Ok(())
    }

    /// Releases the runtime whatever its state, without waiting: it shuts
    /// down once its last map is released, and nothing waits for its thread
    /// to end. Every call on the runtime fails with
    /// [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) after.
    pub fn dispose(&self) -> Result<(), Error> {
        let shut_down = {
            let mut lifecycle = self.shared.lifecycle.lock();
            if lifecycle.released {
                return Err(released());
            }
            lifecycle.released = true;
            let shut_down = lifecycle.live_maps == 0;
            lifecycle.shut_down |= shut_down;
            shut_down
        };
        self.shared.detach_thread();
        if shut_down {
            #[cfg(not(target_family = "wasm"))]
            self.shared.shut_down(None, None);
            #[cfg(target_family = "wasm")]
            self.shared.shut_down(None);
        }
        Ok(())
    }
}

// Handles cross threads; the core never leaves its own.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Runtime>();
    assert_send_sync::<Map>();
};

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::cell::Cell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::channel;

    use super::{Reply, Runtime, RuntimeOptions};

    #[expect(clippy::unwrap_used, reason = "test helper")]
    fn wait<T: Send + 'static>(send: impl FnOnce(Reply<T>) -> Result<(), mln_style::error::Error>) -> T {
        let (tx, rx) = channel();
        send(Reply::callback(move |result| tx.send(result).unwrap())).unwrap();
        rx.recv().unwrap().unwrap()
    }

    #[test]
    fn releasing_a_runtime_joins_its_worker_pool_threads() {
        struct SetOnDrop(Arc<AtomicBool>);
        impl Drop for SetOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        thread_local! {
            static ENDED: Cell<Option<SetOnDrop>> = const { Cell::new(None) };
        }

        let runtime = Runtime::new(&RuntimeOptions::default()).unwrap();
        let ended = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ended);
        let (started, worker_started) = channel();
        runtime.shared.renderer_factory.pool().spawn(move || {
            ENDED.with(|slot| slot.set(Some(SetOnDrop(flag))));
            started.send(()).unwrap();
        });
        worker_started.recv().unwrap();
        wait(|reply| runtime.release(reply));
        assert!(ended.load(Ordering::SeqCst), "the runtime's worker pool thread still ran after release completed");
    }

    #[test]
    fn releasing_core_sessions_runs_on_the_runtimes_thread_and_clears_state() {
        use mln_style::size::Size;

        use crate::map::MapOptions;
        use crate::render::{AttachOptions, RenderTarget};

        let runtime = Runtime::new(&RuntimeOptions::default()).unwrap();
        let (created_tx, created_rx) = channel();
        let map = runtime
            .create_map(MapOptions::default(), Reply::callback(move |res| created_tx.send(res).unwrap()))
            .unwrap();
        created_rx.recv().unwrap().unwrap();
        let runtime_thread = runtime.shared.thread();

        for detach_first in [false, true] {
            let target = RenderTarget::Offscreen { size: Size::new(16, 16), device: None };
            wait(|reply| map.attach_target(target, AttachOptions::default(), reply));

            let (tx, rx) = channel();
            map.render_barrier(Reply::callback(move |_| {
                tx.send(std::thread::current().id()).unwrap();
            }))
            .unwrap();
            assert_eq!(rx.recv().unwrap(), runtime_thread, "core-worker target should run on the runtime thread");

            if detach_first {
                wait(|reply| map.detach_target(reply));
            } else {
                map.abandon_target().unwrap();
            }
            let remaining = wait(|reply| runtime.apply(reply, |core| Ok(core.drivers.len())));
            assert_eq!(remaining, 0, "core session entry was not removed after teardown (detach_first={detach_first})");
        }

        wait(|reply| map.release(reply));
        wait(|reply| runtime.release(reply));
    }
}
