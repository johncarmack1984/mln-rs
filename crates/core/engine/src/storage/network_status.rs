//! Whether the network is reachable, controlled manually or driven by the
//! operating system's network reachability monitor.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Weak};
#[cfg(not(target_family = "wasm"))]
use std::time::Duration;

use mln_style::collections::VecMap;
#[cfg(not(target_family = "wasm"))]
use mln_style::time::Instant;
use parking_lot::Mutex;
#[cfg(not(target_family = "wasm"))]
use parking_lot::{Condvar, MutexGuard};

#[cfg(not(target_family = "wasm"))]
use crate::exec::{panic, thread};
use crate::storage::network_monitor::{self, MonitorCallback, PlatformMonitor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Status {
    Online,
    Offline,
}

/// How [`NetworkController`] decides whether the library may use the network.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum NetworkMode {
    /// Follows operating-system network reachability while at least one
    /// consumer is active; assumes online if the platform cannot monitor it.
    #[default]
    Automatic,
    /// Permits network requests regardless of operating-system reachability.
    Online,
    /// Disables network requests regardless of operating-system reachability.
    Offline,
}

/// What an observer runs when the network becomes reachable again.
type Observer = Arc<dyn Fn() + Send + Sync>;

/// The network's reachability, which the host or OS monitor sets and the
/// online file sources that share it follow: while it's offline, their
/// requests fail with a connection error without a transfer, and when it comes
/// back online or the path changes, requests that failed for want of a
/// connection retry at once.
///
/// It starts online. Two statuses are equal only when they are the same one.
pub struct NetworkStatus {
    online: AtomicBool,
    observers: Mutex<VecMap<u64, Observer>>,
    next_id: AtomicU64,
}

impl Default for NetworkStatus {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for NetworkStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetworkStatus").field("status", &self.get()).finish_non_exhaustive()
    }
}

impl PartialEq for NetworkStatus {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for NetworkStatus {}

impl NetworkStatus {
    /// A status that is online.
    #[must_use]
    pub const fn new() -> Self {
        NetworkStatus {
            online: AtomicBool::new(true),
            observers: Mutex::new(VecMap::new()),
            next_id: AtomicU64::new(1),
        }
    }

    #[must_use]
    pub fn get(&self) -> Status {
        if self.online.load(Ordering::SeqCst) { Status::Online } else { Status::Offline }
    }

    /// Sets the status. Going from offline to online tells the observers
    /// that the network is reachable again.
    pub fn set(&self, status: Status) {
        if status == Status::Offline {
            self.online.store(false, Ordering::SeqCst);
        } else if !self.online.swap(true, Ordering::SeqCst) {
            self.reachable();
        }
    }

    /// Runs `observer` each time the network becomes reachable, on the thread
    /// that reports it, until the returned subscription drops.
    pub(crate) fn subscribe(self: &Arc<Self>, observer: impl Fn() + Send + Sync + 'static) -> Subscription {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.observers.lock().insert(id, Arc::new(observer));
        Subscription { status: Arc::downgrade(self), id }
    }

    /// Tells the observers that the network is reachable, unless the status
    /// is offline.
    pub fn reachable(&self) {
        if !self.online.load(Ordering::SeqCst) {
            return;
        }
        // Not under the lock, so that an observer may subscribe or drop a
        // subscription.
        let observers: Vec<Observer> = self.observers.lock().values().cloned().collect();
        for observer in observers {
            observer();
        }
    }
}

/// An observer of a [`NetworkStatus`], which stops observing when this drops.
pub(crate) struct Subscription {
    status: Weak<NetworkStatus>,
    id: u64,
}

impl Drop for Subscription {
    fn drop(&mut self) {
        if let Some(status) = self.status.upgrade() {
            status.observers.lock().remove(&self.id);
        }
    }
}

type StartMonitorFn = Box<dyn Fn(MonitorCallback) -> Option<Box<dyn PlatformMonitor>> + Send + Sync>;

/// How long the OS monitor keeps running after its last consumer lets go, so
/// that a consumer that comes back soon reuses it instead of having the
/// operating system register a new one.
#[cfg(not(target_family = "wasm"))]
const IDLE_TIMEOUT: Duration = Duration::from_secs(5);

/// Where a [`NetworkController`] reads the time for its idle timeout.
#[cfg(not(target_family = "wasm"))]
enum Clock {
    System,
    /// A test's clock, which moves only when the test advances it.
    #[cfg(test)]
    Held(Arc<tests::HeldClock>),
}

#[cfg(not(target_family = "wasm"))]
impl Clock {
    fn now(&self) -> Instant {
        match self {
            Clock::System => Instant::now(),
            #[cfg(test)]
            Clock::Held(clock) => clock.read(),
        }
    }

    /// Waits for `condvar` to wake `state`'s holder, or until `deadline`.
    fn wait_until(&self, condvar: &Condvar, state: &mut MutexGuard<'_, MonitorState>, now: Instant, deadline: Instant) {
        match self {
            Clock::System => {
                let _ = condvar.wait_for(state, deadline.saturating_duration_since(now));
            }
            // The test wakes the waiter when it advances the clock.
            #[cfg(test)]
            Clock::Held(_) => condvar.wait(state),
        }
    }
}

struct MonitorState {
    mode: NetworkMode,
    users: usize,
    generation: u64,
    monitor: Option<Box<dyn PlatformMonitor>>,
    observed: Option<Status>,
    /// When a monitor without consumers stops; `None` keeps it running.
    #[cfg(not(target_family = "wasm"))]
    idle_until: Option<Instant>,
    /// Whether a thread waits for `idle_until` to stop the monitor.
    #[cfg(not(target_family = "wasm"))]
    reaping: bool,
}

/// Coordinates [`NetworkMode`] and a lazily started, reference-counted OS
/// network reachability monitor driving a shared [`NetworkStatus`].
///
/// The OS monitor starts when [`NetworkMode::Automatic`] is active **and** a
/// [`NetworkGuard`] from [`acquire`](Self::acquire) is alive. After the last
/// guard drops, it keeps running for a few seconds, so that consumers that
/// come and go reuse it, and then a short-lived thread stops it; dropping a
/// guard never waits for the OS. Leaving automatic mode stops it at once. The
/// OS monitor stops outside the state lock so OS callbacks cannot deadlock
/// during teardown.
pub struct NetworkController {
    status: Arc<NetworkStatus>,
    /// Serializes monitor start/stop transitions. OS callbacks never acquire
    /// this lock, so dropping a monitor that waits for an OS callback thread
    /// cannot deadlock.
    lifecycle: Mutex<()>,
    /// Short-lived lock protecting mode, refcount, generation, and observed
    /// status. Never held while starting or dropping a [`PlatformMonitor`].
    state: Mutex<MonitorState>,
    /// Wakes the thread waiting to stop an idle monitor when `state` changes.
    #[cfg(not(target_family = "wasm"))]
    idle: Condvar,
    #[cfg(not(target_family = "wasm"))]
    idle_timeout: Duration,
    #[cfg(not(target_family = "wasm"))]
    clock: Clock,
    start_monitor: StartMonitorFn,
}

impl std::fmt::Debug for NetworkController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.state.lock();
        f.debug_struct("NetworkController")
            .field("mode", &state.mode)
            .field("status", &self.status.get())
            .field("users", &state.users)
            .field("monitoring", &state.monitor.is_some())
            .finish_non_exhaustive()
    }
}

static GLOBAL_CONTROLLER: LazyLock<Arc<NetworkController>> = LazyLock::new(NetworkController::new);

impl NetworkController {
    /// The process-wide controller used by runtimes when no custom
    /// [`NetworkStatus`] is supplied, and by the C API's `mln_network_*`
    /// functions. Defaults to [`NetworkMode::Automatic`].
    #[must_use]
    pub fn global() -> &'static Arc<Self> {
        &GLOBAL_CONTROLLER
    }

    /// Creates an isolated controller in [`NetworkMode::Automatic`] backed by
    /// the current platform's OS network monitor.
    #[must_use]
    pub fn new() -> Arc<Self> {
        #[cfg(not(target_family = "wasm"))]
        {
            Self::with_starter(Box::new(network_monitor::start), IDLE_TIMEOUT, Clock::System)
        }
        #[cfg(target_family = "wasm")]
        {
            Arc::new(Self {
                status: Arc::new(NetworkStatus::new()),
                lifecycle: Mutex::new(()),
                state: Mutex::new(MonitorState {
                    mode: NetworkMode::Automatic,
                    users: 0,
                    generation: 0,
                    monitor: None,
                    observed: None,
                }),
                start_monitor: Box::new(network_monitor::start),
            })
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn with_starter(start_monitor: StartMonitorFn, idle_timeout: Duration, clock: Clock) -> Arc<Self> {
        Arc::new(Self {
            status: Arc::new(NetworkStatus::new()),
            lifecycle: Mutex::new(()),
            state: Mutex::new(MonitorState {
                mode: NetworkMode::Automatic,
                users: 0,
                generation: 0,
                monitor: None,
                observed: None,
                idle_until: None,
                reaping: false,
            }),
            idle: Condvar::new(),
            idle_timeout,
            clock,
            start_monitor,
        })
    }

    /// The underlying [`NetworkStatus`] driven by this controller.
    #[must_use]
    pub fn status(&self) -> &Arc<NetworkStatus> {
        &self.status
    }

    /// The current effective reachability ([`Status::Online`] or
    /// [`Status::Offline`]).
    #[must_use]
    pub fn effective_status(&self) -> Status {
        self.status.get()
    }

    /// The currently configured [`NetworkMode`].
    #[must_use]
    pub fn mode(&self) -> NetworkMode {
        self.state.lock().mode
    }

    /// The [`mode`](Self::mode) and the
    /// [`effective_status`](Self::effective_status) together, as one
    /// [`set_mode`](Self::set_mode) left them.
    #[must_use]
    pub fn mode_and_status(&self) -> (NetworkMode, Status) {
        let state = self.state.lock();
        (state.mode, self.status.get())
    }

    /// Sets the [`NetworkMode`].
    ///
    /// Switching to [`NetworkMode::Automatic`] starts the OS monitor if at
    /// least one [`NetworkGuard`] is held; switching to [`NetworkMode::Online`]
    /// or [`NetworkMode::Offline`] stops any running OS monitor immediately.
    pub fn set_mode(self: &Arc<Self>, mode: NetworkMode) {
        let _lifecycle = self.lifecycle.lock();
        let (old_monitor, start_gen) = {
            let mut state = self.state.lock();
            if state.mode == mode {
                return;
            }
            state.mode = mode;
            match mode {
                NetworkMode::Online => {
                    state.generation = state.generation.wrapping_add(1);
                    state.observed = None;
                    let old = state.monitor.take();
                    self.status.set(Status::Online);
                    (old, None)
                }
                NetworkMode::Offline => {
                    state.generation = state.generation.wrapping_add(1);
                    state.observed = None;
                    let old = state.monitor.take();
                    self.status.set(Status::Offline);
                    (old, None)
                }
                NetworkMode::Automatic => {
                    // Assume online until an OS observation says otherwise.
                    self.status.set(Status::Online);
                    if state.users > 0 && state.monitor.is_none() {
                        state.generation = state.generation.wrapping_add(1);
                        state.observed = None;
                        (None, Some(state.generation))
                    } else {
                        (None, None)
                    }
                }
            }
        };

        // A thread waiting to stop an idle monitor has nothing left to stop.
        #[cfg(not(target_family = "wasm"))]
        self.idle.notify_all();
        // Stop any previous monitor outside `state` so its callbacks can exit.
        drop(old_monitor);

        if let Some(generation) = start_gen {
            self.start_monitor_for(generation);
        }
    }

    /// Keeps OS monitoring active (while in [`NetworkMode::Automatic`]) until
    /// the returned [`NetworkGuard`] is dropped.
    #[must_use]
    pub fn acquire(self: &Arc<Self>) -> NetworkGuard {
        let _lifecycle = self.lifecycle.lock();
        let (dead_monitor, start_gen) = {
            let mut state = self.state.lock();
            let dead = self.retire_if_dead(&mut state);
            state.users += 1;
            #[cfg(not(target_family = "wasm"))]
            if state.users == 1 && state.reaping {
                // The idle monitor serves this consumer; its reaper can go.
                self.idle.notify_all();
            }
            if (state.users == 1 || dead.is_some()) && state.mode == NetworkMode::Automatic && state.monitor.is_none() {
                state.generation = state.generation.wrapping_add(1);
                state.observed = None;
                (dead, Some(state.generation))
            } else {
                (dead, None)
            }
        };
        drop(dead_monitor);

        if let Some(generation) = start_gen {
            self.start_monitor_for(generation);
        }

        NetworkGuard { controller: Arc::clone(self), released: false }
    }

    /// Attempts to start the OS monitor if this controller is in
    /// [`NetworkMode::Automatic`] with active consumers and no monitor is
    /// currently running (for example, after `mln_android_init()` runs).
    #[cfg_attr(
        not(any(target_os = "android", test)),
        expect(dead_code, reason = "called from Android initialization and tests")
    )]
    pub(crate) fn refresh_monitor(self: &Arc<Self>) {
        let _lifecycle = self.lifecycle.lock();
        let (dead_monitor, start_gen) = {
            let mut state = self.state.lock();
            let dead = self.retire_if_dead(&mut state);
            if state.mode == NetworkMode::Automatic && state.users > 0 && state.monitor.is_none() {
                state.generation = state.generation.wrapping_add(1);
                state.observed = None;
                (dead, Some(state.generation))
            } else {
                (dead, None)
            }
        };
        drop(dead_monitor);

        if let Some(generation) = start_gen {
            self.start_monitor_for(generation);
        }
    }

    fn release_guard(self: &Arc<Self>) {
        let _lifecycle = self.lifecycle.lock();
        #[cfg(not(target_family = "wasm"))]
        let mut reap = false;
        let old_monitor = {
            let mut state = self.state.lock();
            state.users = state.users.saturating_sub(1);
            if state.users > 0 || state.monitor.is_none() {
                None
            } else {
                #[cfg(target_family = "wasm")]
                {
                    // The browser's monitor is two event listeners, and its one
                    // thread can't wait out a timeout, so it stops immediately.
                    self.retire(&mut state)
                }
                #[cfg(not(target_family = "wasm"))]
                if self.idle_timeout.is_zero() || state.monitor.as_ref().is_some_and(|monitor| !monitor.is_alive()) {
                    self.retire(&mut state)
                } else {
                    // Keep the monitor for a consumer that comes back soon.
                    state.idle_until = self.clock.now().checked_add(self.idle_timeout);
                    if state.reaping {
                        self.idle.notify_all();
                    } else if state.idle_until.is_some() {
                        state.reaping = true;
                        reap = true;
                    }
                    None
                }
            }
        };
        drop(old_monitor);

        #[cfg(not(target_family = "wasm"))]
        if reap {
            let controller = Arc::clone(self);
            if let Err(_error) = thread::spawn("NetworkMonitorIdle", move || controller.reap_when_idle()) {
                let old_monitor = {
                    let mut state = self.state.lock();
                    state.reaping = false;
                    if state.users == 0 { self.retire(&mut state) } else { None }
                };
                drop(old_monitor);
            }
        }
    }

    /// Takes the running monitor out of service, for the caller to stop
    /// outside `state`. Without one in automatic mode, the status falls back
    /// to online; explicit modes keep theirs.
    fn retire(&self, state: &mut MonitorState) -> Option<Box<dyn PlatformMonitor>> {
        state.generation = state.generation.wrapping_add(1);
        state.observed = None;
        if state.mode == NetworkMode::Automatic {
            self.status.set(Status::Online);
        }
        state.monitor.take()
    }

    /// Takes a monitor that died out of service, so that it isn't reused.
    fn retire_if_dead(&self, state: &mut MonitorState) -> Option<Box<dyn PlatformMonitor>> {
        if state.monitor.as_ref().is_some_and(|monitor| !monitor.is_alive()) { self.retire(state) } else { None }
    }

    /// Waits until the idle monitor's time is up, then stops it, unless a
    /// consumer came back, automatic mode ended, or the monitor stopped.
    #[cfg(not(target_family = "wasm"))]
    fn reap_when_idle(&self) {
        let result = panic::catch(|| {
            let old_monitor = {
                let mut state = self.state.lock();
                loop {
                    if state.users > 0 || state.mode != NetworkMode::Automatic || state.monitor.is_none() {
                        state.reaping = false;
                        return;
                    }
                    let Some(deadline) = state.idle_until else {
                        state.reaping = false;
                        return;
                    };
                    let now = self.clock.now();
                    if now >= deadline {
                        break;
                    }
                    self.clock.wait_until(&self.idle, &mut state, now, deadline);
                }
                state.reaping = false;
                self.retire(&mut state)
            };
            drop(old_monitor);
        });
        if let Err(_message) = result {
            self.state.lock().reaping = false;
        }
    }

    /// Starts the platform monitor outside `state.lock()`. Must be called while
    /// holding `self.lifecycle`.
    fn start_monitor_for(self: &Arc<Self>, generation: u64) {
        let weak = Arc::downgrade(self);
        let callback: MonitorCallback = Arc::new(move |observed, path_changed| {
            if let Some(controller) = weak.upgrade() {
                controller.on_observation(generation, observed, path_changed);
            }
        });

        let monitor = (self.start_monitor)(callback);
        let discard = {
            let mut state = self.state.lock();
            if state.generation == generation && state.mode == NetworkMode::Automatic && state.users > 0 {
                if let Some(monitor) = monitor {
                    state.monitor = Some(monitor);
                } else {
                    // Startup failed after possibly publishing an initial
                    // offline observation. Invalidate any callbacks from that
                    // attempt and restore the online fallback.
                    state.generation = state.generation.wrapping_add(1);
                    state.observed = None;
                    self.status.set(Status::Online);
                }
                None
            } else {
                monitor
            }
        };
        drop(discard);
    }

    fn on_observation(&self, generation: u64, observed: Status, path_changed: bool) {
        let mut state = self.state.lock();
        if state.generation != generation || state.mode != NetworkMode::Automatic {
            return;
        }
        let previous = state.observed.replace(observed);
        match observed {
            Status::Offline => self.status.set(Status::Offline),
            Status::Online => {
                if self.status.get() == Status::Offline {
                    self.status.set(Status::Online);
                } else if path_changed && previous == Some(Status::Online) {
                    self.status.reachable();
                }
            }
        }
    }
}

/// Keeps a [`NetworkController`]'s OS reachability monitor active until
/// dropped.
pub struct NetworkGuard {
    controller: Arc<NetworkController>,
    released: bool,
}

impl std::fmt::Debug for NetworkGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetworkGuard").finish_non_exhaustive()
    }
}

impl Drop for NetworkGuard {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.controller.release_guard();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::thread::ThreadId;

    use super::*;

    fn counting(status: &Arc<NetworkStatus>) -> (Subscription, Arc<AtomicUsize>) {
        let count = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&count);
        let subscription = status.subscribe(move || {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        (subscription, count)
    }

    #[test]
    fn going_back_online_tells_the_observers() {
        let status = Arc::new(NetworkStatus::new());
        let (_subscription, count) = counting(&status);
        assert_eq!(Status::Online, status.get());
        status.set(Status::Online);
        assert_eq!(0, count.load(Ordering::SeqCst));
        status.set(Status::Offline);
        assert_eq!(Status::Offline, status.get());
        assert_eq!(0, count.load(Ordering::SeqCst));
        status.set(Status::Online);
        assert_eq!(1, count.load(Ordering::SeqCst));
    }

    #[test]
    fn an_offline_status_reports_nothing_reachable() {
        let status = Arc::new(NetworkStatus::new());
        let (_subscription, count) = counting(&status);
        status.reachable();
        status.set(Status::Offline);
        status.reachable();
        assert_eq!(1, count.load(Ordering::SeqCst));
    }

    #[test]
    fn a_dropped_subscription_hears_nothing() {
        let status = Arc::new(NetworkStatus::new());
        let (subscription, count) = counting(&status);
        drop(subscription);
        status.reachable();
        assert_eq!(0, count.load(Ordering::SeqCst));
    }

    #[test]
    fn statuses_are_equal_only_to_themselves() {
        let (a, b) = (Arc::new(NetworkStatus::new()), Arc::new(NetworkStatus::new()));
        assert_eq!(a, Arc::clone(&a));
        assert_ne!(a, b);
    }

    struct FakeMonitor {
        stopped: Arc<AtomicUsize>,
        /// The thread each monitor stops on.
        stopped_on: mpsc::Sender<ThreadId>,
        alive: Arc<AtomicBool>,
        on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
    }

    impl PlatformMonitor for FakeMonitor {
        fn is_alive(&self) -> bool {
            self.alive.load(Ordering::SeqCst)
        }
    }

    impl Drop for FakeMonitor {
        fn drop(&mut self) {
            if let Some(on_drop) = self.on_drop.take() {
                on_drop();
            }
            self.stopped.fetch_add(1, Ordering::SeqCst);
            let _ = self.stopped_on.send(std::thread::current().id());
        }
    }

    struct FakeHarness {
        starts: Arc<AtomicUsize>,
        stops: Arc<AtomicUsize>,
        callbacks: Arc<Mutex<Vec<MonitorCallback>>>,
        available: Arc<AtomicBool>,
        stopped_on: mpsc::Receiver<ThreadId>,
        /// Whether each monitor started is alive, in the order they started.
        alive: Arc<Mutex<Vec<Arc<AtomicBool>>>>,
    }

    /// A clock that moves only when a test advances it, and that counts its
    /// reads so the test can tell when a waiter has seen the new time.
    pub(super) struct HeldClock {
        time: Mutex<(Instant, u64)>,
        read: Condvar,
    }

    impl HeldClock {
        fn new() -> Arc<Self> {
            Arc::new(Self { time: Mutex::new((Instant::now(), 0)), read: Condvar::new() })
        }

        pub(super) fn read(&self) -> Instant {
            let mut time = self.time.lock();
            time.1 += 1;
            self.read.notify_all();
            time.0
        }

        /// Moves the clock on by `by`, wakes `controller`'s idle monitor's
        /// thread, and waits for that thread to read the new time.
        fn advance(&self, controller: &NetworkController, by: Duration) {
            let reads = {
                // Under the controller's state lock, which the thread holds from
                // reading the clock until it waits, so it can't miss the wake.
                let _state = controller.state.lock();
                let mut time = self.time.lock();
                time.0 += by;
                controller.idle.notify_all();
                time.1
            };
            let mut time = self.time.lock();
            while time.1 == reads {
                self.read.wait(&mut time);
            }
        }
    }

    impl FakeHarness {
        /// A controller whose monitors stop as soon as the last guard drops.
        fn new() -> (Self, Arc<NetworkController>) {
            Self::timed(Duration::ZERO, Clock::System)
        }

        fn timed(idle_timeout: Duration, clock: Clock) -> (Self, Arc<NetworkController>) {
            let starts = Arc::new(AtomicUsize::new(0));
            let stops = Arc::new(AtomicUsize::new(0));
            let callbacks = Arc::new(Mutex::new(Vec::<MonitorCallback>::new()));
            let available = Arc::new(AtomicBool::new(true));
            let (sender, stopped_on) = mpsc::channel();
            let alive = Arc::new(Mutex::new(Vec::<Arc<AtomicBool>>::new()));

            let s = Arc::clone(&starts);
            let monitors_alive = Arc::clone(&alive);
            let st = Arc::clone(&stops);
            let cbs = Arc::clone(&callbacks);
            let avail = Arc::clone(&available);

            let controller = NetworkController::with_starter(
                Box::new(move |cb| {
                    s.fetch_add(1, Ordering::SeqCst);
                    if !avail.load(Ordering::SeqCst) {
                        return None;
                    }
                    cbs.lock().push(Arc::clone(&cb));
                    let cb_on_drop = cb;
                    let monitor_alive = Arc::new(AtomicBool::new(true));
                    monitors_alive.lock().push(Arc::clone(&monitor_alive));
                    Some(Box::new(FakeMonitor {
                        stopped: Arc::clone(&st),
                        stopped_on: sender.clone(),
                        alive: monitor_alive,
                        // Verify that invoking a callback during Drop does not deadlock.
                        on_drop: Some(Box::new(move || cb_on_drop(Status::Offline, true))),
                    }))
                }),
                idle_timeout,
                clock,
            );

            (Self { starts, stops, callbacks, available, stopped_on, alive }, controller)
        }

        /// Ends the `index`th monitor's watch, as a worker that failed would.
        fn kill(&self, index: usize) {
            self.alive.lock()[index].store(false, Ordering::SeqCst);
        }

        fn emit(&self, index: usize, status: Status, path_changed: bool) {
            let cb = Arc::clone(&self.callbacks.lock()[index]);
            cb(status, path_changed);
        }
    }

    #[test]
    fn controller_starts_lazily_refcounts_and_stops_cleanly() {
        let (harness, controller) = FakeHarness::new();
        assert_eq!(controller.mode(), NetworkMode::Automatic);
        assert_eq!(controller.effective_status(), Status::Online);
        assert_eq!(harness.starts.load(Ordering::SeqCst), 0);

        let g1 = controller.acquire();
        assert_eq!(harness.starts.load(Ordering::SeqCst), 1);
        let g2 = controller.acquire();
        assert_eq!(harness.starts.load(Ordering::SeqCst), 1);

        harness.emit(0, Status::Offline, false);
        assert_eq!(controller.effective_status(), Status::Offline);

        drop(g1);
        assert_eq!(harness.stops.load(Ordering::SeqCst), 0);
        assert_eq!(controller.effective_status(), Status::Offline);

        // Dropping the last guard stops the monitor (even when drop invokes a
        // callback) and resets automatic status to online.
        drop(g2);
        assert_eq!(harness.stops.load(Ordering::SeqCst), 1);
        assert_eq!(controller.effective_status(), Status::Online);

        // Stale callbacks from the retired generation are ignored.
        harness.emit(0, Status::Offline, true);
        assert_eq!(controller.effective_status(), Status::Online);
    }

    #[test]
    fn controller_mode_overrides_stop_and_restart_monitor() {
        let (harness, controller) = FakeHarness::new();
        let (_sub, reachable_count) = counting(controller.status());
        let _guard = controller.acquire();
        assert_eq!(harness.starts.load(Ordering::SeqCst), 1);

        harness.emit(0, Status::Offline, false);
        assert_eq!(controller.effective_status(), Status::Offline);

        controller.set_mode(NetworkMode::Online);
        assert_eq!(harness.stops.load(Ordering::SeqCst), 1);
        assert_eq!(controller.effective_status(), Status::Online);
        assert_eq!(reachable_count.load(Ordering::SeqCst), 1);

        // Stale offline event has no effect while forced online.
        harness.emit(0, Status::Offline, true);
        assert_eq!(controller.effective_status(), Status::Online);

        controller.set_mode(NetworkMode::Offline);
        assert_eq!(controller.effective_status(), Status::Offline);
        assert_eq!(harness.starts.load(Ordering::SeqCst), 1);

        // Returning to automatic restarts the monitor and assumes online until
        // an offline observation arrives.
        controller.set_mode(NetworkMode::Automatic);
        assert_eq!(harness.starts.load(Ordering::SeqCst), 2);
        assert_eq!(controller.effective_status(), Status::Online);
        assert_eq!(reachable_count.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn controller_notifies_reachable_on_online_path_change() {
        let (harness, controller) = FakeHarness::new();
        let (_sub, reachable_count) = counting(controller.status());
        let _guard = controller.acquire();

        // Initial online report does not trigger a spurious retry.
        harness.emit(0, Status::Online, false);
        assert_eq!(reachable_count.load(Ordering::SeqCst), 0);

        // Switching networks while staying online (e.g. Wi-Fi -> cellular)
        // notifies observers so failed requests retry immediately.
        harness.emit(0, Status::Online, true);
        assert_eq!(reachable_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn controller_degrades_to_online_and_refreshes_when_monitor_becomes_available() {
        let (harness, controller) = FakeHarness::new();
        harness.available.store(false, Ordering::SeqCst);

        let _guard = controller.acquire();
        assert_eq!(harness.starts.load(Ordering::SeqCst), 1);
        assert_eq!(controller.effective_status(), Status::Online);

        // Once the platform becomes ready (e.g. after mln_android_init),
        // refresh_monitor attaches without recreating runtimes.
        harness.available.store(true, Ordering::SeqCst);
        controller.refresh_monitor();
        assert_eq!(harness.starts.load(Ordering::SeqCst), 2);
        harness.emit(0, Status::Offline, false);
        assert_eq!(controller.effective_status(), Status::Offline);
    }

    #[test]
    fn failed_startup_restores_online_fallback_after_offline_observation() {
        let stale_cb = Arc::new(Mutex::new(None::<MonitorCallback>));
        let stale_cb_start = Arc::clone(&stale_cb);
        let controller = NetworkController::with_starter(
            Box::new(move |callback: MonitorCallback| {
                callback(Status::Offline, false);
                *stale_cb_start.lock() = Some(callback);
                None
            }),
            Duration::ZERO,
            Clock::System,
        );

        let _guard = controller.acquire();
        assert_eq!(controller.effective_status(), Status::Online);

        // Late callbacks from the failed startup attempt are ignored.
        if let Some(callback) = stale_cb.lock().as_ref() {
            callback(Status::Offline, false);
        }
        assert_eq!(controller.effective_status(), Status::Online);
    }

    #[test]
    fn a_consumer_that_comes_back_while_the_monitor_idles_reuses_it() {
        // How long the monitor idles before the consumer comes back, if the
        // test moves the clock at all.
        for (idle_timeout, idle_for) in [(Duration::from_secs(5), Some(Duration::from_secs(4))), (Duration::MAX, None)]
        {
            let clock = HeldClock::new();
            let (harness, controller) = FakeHarness::timed(idle_timeout, Clock::Held(Arc::clone(&clock)));
            let guard = controller.acquire();
            harness.emit(0, Status::Offline, false);
            drop(guard);
            if let Some(idle_for) = idle_for {
                clock.advance(&controller, idle_for);
            }

            // The idle monitor still drives the status, and the next consumer
            // reuses it.
            assert_eq!(harness.stops.load(Ordering::SeqCst), 0);
            assert_eq!(controller.effective_status(), Status::Offline);
            let guard = controller.acquire();
            assert_eq!(harness.starts.load(Ordering::SeqCst), 1);
            harness.emit(0, Status::Online, false);
            assert_eq!(controller.effective_status(), Status::Online);
            drop(guard);

            // Leaving automatic mode stops the idle monitor at once.
            controller.set_mode(NetworkMode::Offline);
            assert_eq!(harness.stops.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn a_monitor_that_died_is_replaced_instead_of_reused() {
        let clock = HeldClock::new();
        let (harness, controller) = FakeHarness::timed(Duration::from_secs(5), Clock::Held(clock));
        let first = controller.acquire();

        // The next consumer replaces a monitor that died in service.
        harness.kill(0);
        let second = controller.acquire();
        assert_eq!(harness.starts.load(Ordering::SeqCst), 2);
        assert_eq!(harness.stops.load(Ordering::SeqCst), 1);

        // A monitor that died doesn't idle for the next consumer, which starts
        // a new one.
        harness.kill(1);
        drop(first);
        drop(second);
        assert_eq!(harness.stops.load(Ordering::SeqCst), 2);
        let _third = controller.acquire();
        assert_eq!(harness.starts.load(Ordering::SeqCst), 3);
        harness.emit(2, Status::Offline, false);
        assert_eq!(controller.effective_status(), Status::Offline);
    }

    #[test]
    fn an_idle_monitor_stops_off_the_callers_thread_once_its_time_is_up() {
        let clock = HeldClock::new();
        let idle_timeout = Duration::from_secs(5);
        let (harness, controller) = FakeHarness::timed(idle_timeout, Clock::Held(Arc::clone(&clock)));
        drop(controller.acquire());

        // Just before its time is up, the monitor keeps running.
        clock.advance(&controller, idle_timeout.checked_sub(Duration::from_nanos(1)).unwrap());
        assert!(controller.state.lock().monitor.is_some());
        assert_eq!(harness.stops.load(Ordering::SeqCst), 0);

        // Then it stops, on the thread that waited for it.
        clock.advance(&controller, Duration::from_nanos(1));
        assert_ne!(harness.stopped_on.recv().unwrap(), std::thread::current().id());
        assert_eq!(controller.effective_status(), Status::Online);
        assert_eq!(harness.starts.load(Ordering::SeqCst), 1);

        // The next consumer starts a new one.
        let _guard = controller.acquire();
        assert_eq!(harness.starts.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn platform_monitor_starts_and_stops_cleanly() {
        let controller = NetworkController::new();
        let guard = controller.acquire();
        let _ = controller.effective_status();
        drop(guard);
    }
}
