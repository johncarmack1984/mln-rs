//! The source on macOS, iOS and tvOS: a `CADisplayLink`.

/// Every pacer's display link runs on one thread that the library starts for
/// them, on a run loop that runs for the rest of the process, so a pacer
/// needs no run loop of the host's. A display link and its run loop aren't
/// thread-safe, so once the link is in that run loop, the pacer touches it
/// only on that thread: a call from another thread runs a task there. A link
/// that the main thread makes, as `AppKit` and `UIKit` ask, goes to that
/// thread before anything else uses it. A display link retains its target
/// until it is invalidated, so the target reaches the pacer through
/// [`Vsyncs`], which holds it weakly.
#[cfg(any(target_os = "macos", target_os = "ios", target_os = "tvos"))]
pub(crate) mod display_link {
    use core::ffi::c_void;
    use core::ptr::NonNull;
    use std::collections::VecDeque;
    use std::sync::mpsc;
    #[cfg(not(target_os = "macos"))]
    use std::sync::{Arc, Weak};
    use std::thread::{self, ThreadId};
    use std::time::Duration;

    #[cfg(not(target_os = "macos"))]
    use block2::RcBlock;
    use mln_style::error::Error;
    #[cfg(not(target_os = "macos"))]
    use objc2::rc::Weak as ObjcWeak;
    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::{AnyClass, AnyObject, NSObject};
    #[cfg(not(target_os = "macos"))]
    use objc2::runtime::{NSObjectProtocol, ProtocolObject};
    use objc2::{AllocAnyThread, DefinedClass, MainThreadMarker, define_class, msg_send, sel};
    use objc2_core_foundation::{
        CFRetained, CFRunLoop, CFRunLoopSource, CFRunLoopSourceContext, kCFRunLoopDefaultMode,
    };
    use objc2_foundation::{NSDefaultRunLoopMode, NSRunLoop};
    #[cfg(not(target_os = "macos"))]
    use objc2_foundation::{
        NSNotification, NSNotificationCenter, NSNotificationName, NSOperationQueue, NSProcessInfo,
        NSProcessInfoPowerStateDidChangeNotification, NSProcessInfoThermalStateDidChangeNotification,
    };
    use objc2_quartz_core::{CADisplayLink, CAFrameRateRange, CAFrameRateRangeDefault};
    use parking_lot::Mutex;

    use crate::exec::thread::{Priority, set_current_priority};
    use crate::frame_pacer::{Limit, VsyncSource, Vsyncs};

    // NSView and NSScreen, which make the display links on macOS, are
    // AppKit's.
    #[cfg(target_os = "macos")]
    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {}

    // UIScreen and the screen/app notifications that refresh its maximum frame
    // rate are UIKit's.
    #[cfg(not(target_os = "macos"))]
    #[link(name = "UIKit", kind = "framework")]
    unsafe extern "C" {
        static UIScreenModeDidChangeNotification: &'static NSNotificationName;
        static UIApplicationDidBecomeActiveNotification: &'static NSNotificationName;
    }

    type Task = Box<dyn FnOnce() + Send>;

    /// The tasks that wait for the link thread.
    static TASKS: Mutex<VecDeque<Task>> = Mutex::new(VecDeque::new());

    /// The link thread, once it started.
    static THREAD: Mutex<Option<&'static LinkThread>> = Mutex::new(None);

    /// The pacers' display links while they live, which a test refreshes in
    /// place of the display ([`Refreshes`]).
    #[cfg(any(test, feature = "testing"))]
    static LINKS: Mutex<TrackedLinks> = Mutex::new(TrackedLinks { links: Vec::new(), resumes: Vec::new() });

    /// Notified when a display link in [`LINKS`] resumes.
    #[cfg(any(test, feature = "testing"))]
    static RESUMED: parking_lot::Condvar = parking_lot::Condvar::new();

    /// The pacers' display links, by the thread that made each pacer, which
    /// is a test's.
    #[cfg(any(test, feature = "testing"))]
    struct TrackedLinks {
        /// Each link, with where it reports its refreshes and the thread
        /// that made its pacer.
        links: Vec<(Link, Vsyncs, ThreadId)>,
        /// How many times the links of each thread's pacers resumed.
        resumes: Vec<(ThreadId, u64)>,
    }

    #[cfg(any(test, feature = "testing"))]
    impl TrackedLinks {
        /// How many times the links of `maker`'s pacers resumed.
        fn resumes(&self, maker: ThreadId) -> u64 {
            self.resumes.iter().find(|(thread, _)| *thread == maker).map_or(0, |(_, resumes)| *resumes)
        }

        /// Counts a resume of `link`.
        fn resumed(&mut self, link: &Link) {
            let Some(&(_, _, maker)) = self.links.iter().find(|(tracked, ..)| tracked.is(link)) else {
                return;
            };
            match self.resumes.iter_mut().find(|(thread, _)| *thread == maker) {
                Some((_, resumes)) => *resumes += 1,
                None => self.resumes.push((maker, 1)),
            }
            RESUMED.notify_all();
        }
    }

    /// A Core Foundation object that the link thread and its callers share.
    struct Shared<T: ?Sized>(CFRetained<T>);

    // SAFETY: the run loop and its source are used from other threads only
    // through CFRunLoopSourceSignal() and CFRunLoopWakeUp(), which are
    // thread-safe.
    unsafe impl<T: ?Sized> Send for Shared<T> {}
    // SAFETY: as for `Send`.
    unsafe impl<T: ?Sized> Sync for Shared<T> {}

    struct LinkThread {
        id: ThreadId,
        run_loop: Shared<CFRunLoop>,
        /// Signalled to run the tasks.
        source: Shared<CFRunLoopSource>,
    }

    impl LinkThread {
        /// The thread, which starts on first use.
        fn get() -> Result<&'static Self, Error> {
            let mut started = THREAD.lock();
            if let Some(thread) = *started {
                return Ok(thread);
            }
            let (ready, readied) = mpsc::channel();
            thread::Builder::new()
                .name("MLN frame pacer".into())
                .spawn(move || run(&ready))
                .map_err(|error| Error::failed(format!("the frame pacer could not start its thread: {error}")))?;
            let thread =
                readied.recv().map_err(|_| Error::failed("the frame pacer's thread could not start its run loop"))?;
            let thread: &'static Self = Box::leak(Box::new(thread));
            *started = Some(thread);
            Ok(thread)
        }

        fn is_current(&self) -> bool {
            thread::current().id() == self.id
        }

        /// Runs `task` on the thread, after the tasks sent before it.
        fn send(&self, task: impl FnOnce() + Send + 'static) {
            TASKS.lock().push_back(Box::new(task));
            self.source.0.signal();
            self.run_loop.0.wake_up();
        }

        /// Runs `task` on the thread and waits for its result, which is
        /// `None` when the task panicked.
        fn call<R: Send + 'static>(&self, task: impl FnOnce() -> R + Send + 'static) -> Option<R> {
            if self.is_current() {
                return Some(task());
            }
            let (done, result) = mpsc::sync_channel(1);
            self.send(move || {
                let _ = done.send(task());
            });
            result.recv().ok()
        }
    }

    /// The link thread's body.
    fn run(ready: &mpsc::Sender<LinkThread>) {
        // A vsync that waits behind other work delays the frames it demands.
        set_current_priority(Priority::Display);
        let Some(run_loop) = CFRunLoop::current() else {
            return;
        };
        let mut context = CFRunLoopSourceContext {
            version: 0,
            info: core::ptr::null_mut(),
            retain: None,
            release: None,
            copyDescription: None,
            equal: None,
            hash: None,
            schedule: None,
            cancel: None,
            perform: Some(perform),
        };
        // SAFETY: a version 0 context whose callbacks take no `info`.
        let Some(source) = (unsafe { CFRunLoopSource::new(None, 0, &raw mut context) }) else {
            return;
        };
        // SAFETY: a constant of Core Foundation's.
        let mode = unsafe { kCFRunLoopDefaultMode };
        // The source also keeps the run loop running: a run loop returns at
        // once while its mode has no source, as it has while no pacer has a
        // display link.
        run_loop.add_source(Some(&source), mode);
        let thread = LinkThread { id: thread::current().id(), run_loop: Shared(run_loop), source: Shared(source) };
        if ready.send(thread).is_err() {
            return;
        }
        loop {
            CFRunLoop::run();
        }
    }

    /// The source's callback, on the link thread: runs the tasks that wait.
    unsafe extern "C-unwind" fn perform(_info: *mut c_void) {
        loop {
            let Some(task) = TASKS.lock().pop_front() else {
                return;
            };
            // A panic stays on this side of the run loop.
            crate::frame_pacer::catch_callback((), || autoreleasepool(|_| task()));
        }
    }

    fn default_range() -> CAFrameRateRange {
        // SAFETY: a constant of Core Animation's.
        unsafe { CAFrameRateRangeDefault }
    }

    fn limit_range(limit: Limit) -> CAFrameRateRange {
        let rate = limit.frames_per_second() as f32;
        CAFrameRateRange { minimum: rate, maximum: rate, preferred: rate }
    }

    /// The frame rate range a link asks for without a limit on a screen whose
    /// maximum rate is `highest` frames per second.
    ///
    /// On iPhone, a link left at `CAFrameRateRangeDefault` calls back at 60 Hz
    /// even on a 120 Hz screen, so the range prefers the screen's highest rate. Core Animation rejects a range with a nonzero maximum and
    /// a zero minimum, so the minimum is half the maximum and at least 60 Hz,
    /// clamped to `highest` for lower-rate displays.
    #[cfg(any(test, not(target_os = "macos")))]
    fn range_for_rate(highest: isize, default: CAFrameRateRange) -> CAFrameRateRange {
        if highest <= 0 {
            return default;
        }
        let highest = highest as f32;
        let minimum = (highest / 2.0).max(60.0).min(highest);
        CAFrameRateRange { minimum, maximum: highest, preferred: highest }
    }

    /// The link's active limit and unlimited range on iOS and tvOS, where the
    /// screen's maximum rate can change with Low Power Mode, thermal state, or
    /// display mode changes.
    #[cfg(any(test, not(target_os = "macos")))]
    struct RateState {
        limit: Option<Limit>,
        unlimited: CAFrameRateRange,
        invalidated: bool,
    }

    #[cfg(any(test, not(target_os = "macos")))]
    impl RateState {
        fn new(limit: Option<Limit>, unlimited: CAFrameRateRange) -> Self {
            Self { limit, unlimited, invalidated: false }
        }

        /// Applies `limit`, returning the range to set on the display link.
        fn set_limit(&mut self, limit: Option<Limit>) -> CAFrameRateRange {
            self.limit = limit;
            match limit {
                Some(limit) => limit_range(limit),
                None => self.unlimited,
            }
        }

        /// Updates the range used without a limit, returning it when the
        /// display link should apply it now.
        fn set_unlimited(&mut self, unlimited: CAFrameRateRange) -> Option<CAFrameRateRange> {
            if self.unlimited == unlimited {
                return None;
            }
            self.unlimited = unlimited;
            (!self.invalidated && self.limit.is_none()).then_some(unlimited)
        }

        fn invalidate(&mut self) {
            self.invalidated = true;
        }
    }

    #[cfg(not(target_os = "macos"))]
    struct LinkInner {
        link: Retained<CADisplayLink>,
        rate: Mutex<RateState>,
    }

    // SAFETY: the link's methods run only on the thread that makes it, until
    // it hands the link to the link thread, and on the link thread after;
    // other threads only retain and release it, which is thread-safe.
    #[cfg(not(target_os = "macos"))]
    unsafe impl Send for LinkInner {}
    // SAFETY: as for `Send`.
    #[cfg(not(target_os = "macos"))]
    unsafe impl Sync for LinkInner {}

    /// A display link, which only the link thread uses.
    #[cfg(target_os = "macos")]
    #[derive(Clone)]
    struct Link(Retained<CADisplayLink>);

    // SAFETY: the link's methods run only on the thread that makes it, until
    // it hands the link to the link thread, and on the link thread after;
    // other threads only retain and release it, which is thread-safe.
    #[cfg(target_os = "macos")]
    unsafe impl Send for Link {}
    // SAFETY: as for `Send`.
    #[cfg(target_os = "macos")]
    unsafe impl Sync for Link {}

    /// A display link, which only the link thread uses.
    #[cfg(not(target_os = "macos"))]
    struct Link(Arc<LinkInner>);

    #[cfg(not(target_os = "macos"))]
    impl Clone for Link {
        fn clone(&self) -> Self {
            Self(Arc::clone(&self.0))
        }
    }

    impl Link {
        fn raw(&self) -> &CADisplayLink {
            #[cfg(target_os = "macos")]
            {
                &self.0
            }
            #[cfg(not(target_os = "macos"))]
            {
                &self.0.link
            }
        }

        /// Resumes the link, which calls back at the next refresh. Runs on
        /// the link thread.
        fn resume(&self) {
            self.raw().setPaused(false);
            #[cfg(any(test, feature = "testing"))]
            {
                LINKS.lock().resumed(self);
            }
        }

        /// Lets a display with a variable refresh rate slow down to `limit`,
        /// or, without one, run at its own rate again. Runs on the link
        /// thread.
        fn set_limit(&self, limit: Option<Limit>) {
            #[cfg(target_os = "macos")]
            let range = match limit {
                Some(limit) => limit_range(limit),
                None => default_range(),
            };
            #[cfg(not(target_os = "macos"))]
            let range = self.0.rate.lock().set_limit(limit);
            self.raw().setPreferredFrameRateRange(range);
        }

        /// Updates the screen's unlimited range after a display or system
        /// state change. Runs on the link thread.
        #[cfg(not(target_os = "macos"))]
        fn set_unlimited(&self, unlimited: CAFrameRateRange) {
            let range = self.0.rate.lock().set_unlimited(unlimited);
            if let Some(range) = range {
                self.0.link.setPreferredFrameRateRange(range);
            }
        }

        #[cfg(not(target_os = "macos"))]
        fn downgrade(&self) -> Weak<LinkInner> {
            Arc::downgrade(&self.0)
        }

        /// Runs on the link thread.
        fn add_to_current_run_loop(&self) {
            // SAFETY: the link thread's own run loop.
            unsafe { self.raw().addToRunLoop_forMode(&NSRunLoop::currentRunLoop(), NSDefaultRunLoopMode) };
        }

        /// Runs on the link thread.
        fn invalidate(&self) {
            #[cfg(not(target_os = "macos"))]
            self.0.rate.lock().invalidate();
            self.raw().invalidate();
        }

        /// Refreshes the link at `time`, as the display would, unless it is
        /// paused, as after the display's refresh. Runs on the link thread.
        #[cfg(any(test, feature = "testing"))]
        fn refresh_unless_paused(&self, vsyncs: &Vsyncs, time: Duration) {
            if !self.raw().isPaused() {
                refreshed(self.raw(), vsyncs, time);
            }
        }

        /// Whether this is `other`.
        #[cfg(any(test, feature = "testing"))]
        fn is(&self, other: &Link) -> bool {
            core::ptr::eq(self.raw(), other.raw())
        }
    }

    define_class!(
        // SAFETY: NSObject has no subclassing requirements, and the class
        // doesn't implement `Drop`.
        #[unsafe(super(NSObject))]
        #[name = "MLNRustFramePacerTarget"]
        #[ivars = Vsyncs]
        struct Target;

        impl Target {
            /// The display link's callback, on the link thread.
            #[unsafe(method(vsync:))]
            fn vsync(&self, link: &CADisplayLink) {
                crate::frame_pacer::catch_callback((), || {
                    // The timestamp is in seconds on the host's monotonic clock.
                    let time = Duration::try_from_secs_f64(link.timestamp()).unwrap_or_default();
                    refreshed(link, self.ivars(), time);
                });
            }
        }
    );

    /// A refresh of `link` at `time`, on the link thread: pauses the link,
    /// which calls back no more until the pacer schedules another refresh,
    /// and reports the refresh to `vsyncs`.
    fn refreshed(link: &CADisplayLink, vsyncs: &Vsyncs, time: Duration) {
        link.setPaused(true);
        vsyncs.vsync(time);
    }

    impl Target {
        fn new(vsyncs: Vsyncs) -> Retained<Self> {
            let this = Self::alloc().set_ivars(vsyncs);
            // SAFETY: NSObject's initializer.
            unsafe { msg_send![super(this), init] }
        }
    }

    /// An `NSView` on macOS, or a `UIView` on iOS and tvOS, whose window's
    /// display a pacer follows.
    #[derive(Clone, Copy)]
    pub(crate) struct View(pub(crate) NonNull<c_void>);

    impl View {
        /// The view, retained. Runs on the main thread.
        fn retain(self) -> Result<Retained<AnyObject>, Error> {
            // SAFETY: the caller's view, which `for_view`'s contract makes a
            // view.
            unsafe { Retained::retain(self.0.as_ptr().cast::<AnyObject>()) }
                .ok_or_else(|| Error::invalid_argument("the frame pacer's view is null"))
        }
    }

    /// What makes the link: the view, whose link follows its window between
    /// displays, or the main `NSScreen`. Runs on the main thread, or without
    /// a view, on any.
    #[cfg(target_os = "macos")]
    fn link_owner(view: Option<View>) -> Result<Retained<AnyObject>, Error> {
        if let Some(view) = view {
            return view.retain();
        }
        let no_display = || Error::failed("the system has no display for the pacer to follow");
        let screens = AnyClass::get(c"NSScreen").ok_or_else(no_display)?;
        // SAFETY: `+[NSScreen screens]`, an array of screens, or nil without
        // a window server.
        let screens: Option<Retained<AnyObject>> = unsafe { msg_send![screens, screens] };
        // SAFETY: `-[NSArray firstObject]`, the main display, or nil.
        let screen: Option<Retained<AnyObject>> = unsafe { msg_send![&*screens.ok_or_else(no_display)?, firstObject] };
        screen.ok_or_else(no_display)
    }

    /// What makes the link: the view's window's `UIScreen`, or none for the
    /// main screen's. Runs on the main thread when `view` is `Some`.
    #[cfg(not(target_os = "macos"))]
    fn link_owner(view: Option<View>) -> Result<Option<Retained<AnyObject>>, Error> {
        let Some(view) = view else {
            return Ok(None);
        };
        let view = view.retain()?;
        // SAFETY: `-[UIView window]`, or nil for a view in no window.
        let window: Option<Retained<AnyObject>> = unsafe { msg_send![&*view, window] };
        let window = window.ok_or_else(|| Error::invalid_state("the frame pacer's view is in no window"))?;
        // SAFETY: `-[UIWindow screen]`, which is never nil.
        let screen: Retained<AnyObject> = unsafe { msg_send![&*window, screen] };
        Ok(Some(screen))
    }

    /// A new display link, paused and at `limit`, that reports to `vsyncs`.
    /// macOS's link calls back at its display's highest rate with the default
    /// range, and follows the view's window to a display with another.
    #[cfg(target_os = "macos")]
    fn new_link(vsyncs: Vsyncs, limit: Option<Limit>, view: Option<View>) -> Result<Link, Error> {
        let target = Target::new(vsyncs);
        let owner = link_owner(view)?;
        // SAFETY: `-[NSObject respondsToSelector:]`. macOS 14 added the method
        // to NSView and NSScreen.
        let available: bool = unsafe { msg_send![&*owner, respondsToSelector: sel!(displayLinkWithTarget:selector:)] };
        if !available {
            return Err(Error::unsupported("the frame pacer needs macOS 14 or later"));
        }
        // SAFETY: `-[NSView displayLinkWithTarget:selector:]` or
        // `-[NSScreen displayLinkWithTarget:selector:]`, with a target that
        // implements the selector.
        let link: Option<Retained<CADisplayLink>> =
            unsafe { msg_send![&*owner, displayLinkWithTarget: &*target, selector: sel!(vsync:)] };
        let link = Link(link.ok_or_else(|| Error::failed("the system has no display for the pacer to follow"))?);
        link.0.setPaused(true);
        if limit.is_some() {
            link.set_limit(limit);
        }
        Ok(link)
    }

    /// A new display link, paused and at `limit`, that reports to `vsyncs`
    /// and asks for `unlimited` without a limit.
    #[cfg(not(target_os = "macos"))]
    fn new_link(
        vsyncs: Vsyncs,
        limit: Option<Limit>,
        screen: Option<&AnyObject>,
        unlimited: CAFrameRateRange,
    ) -> Result<Link, Error> {
        let target = Target::new(vsyncs);
        let link = match screen {
            Some(screen) => {
                // SAFETY: `-[UIScreen displayLinkWithTarget:selector:]`, with
                // a target that implements the selector.
                let link: Option<Retained<CADisplayLink>> =
                    unsafe { msg_send![screen, displayLinkWithTarget: &*target, selector: sel!(vsync:)] };
                link.ok_or_else(|| Error::failed("the system has no display for the pacer to follow"))?
            }
            // SAFETY: a target that implements the selector.
            None => unsafe { CADisplayLink::displayLinkWithTarget_selector(&target, sel!(vsync:)) },
        };
        let link = Link(Arc::new(LinkInner { link, rate: Mutex::new(RateState::new(limit, unlimited)) }));
        link.0.link.setPaused(true);
        let initial = match limit {
            Some(limit) => limit_range(limit),
            None => unlimited,
        };
        if initial != default_range() {
            link.0.link.setPreferredFrameRateRange(initial);
        }
        Ok(link)
    }

    /// The unlimited range for `screen` (or the main `UIScreen`). Runs on the
    /// main thread.
    #[cfg(not(target_os = "macos"))]
    fn screen_unlimited_range(_main: MainThreadMarker, screen: &AnyObject) -> CAFrameRateRange {
        // SAFETY: `-[UIScreen maximumFramesPerSecond]`, on the main thread.
        let highest: isize = unsafe { msg_send![screen, maximumFramesPerSecond] };
        range_for_rate(highest, default_range())
    }

    /// The unlimited range for `UIScreen.mainScreen`. Runs on the main thread.
    #[cfg(not(target_os = "macos"))]
    fn main_screen_unlimited_range(main: MainThreadMarker) -> Option<CAFrameRateRange> {
        let screens = AnyClass::get(c"UIScreen")?;
        // SAFETY: `+[UIScreen mainScreen]`, on the main thread.
        let screen: Option<Retained<AnyObject>> = unsafe { msg_send![screens, mainScreen] };
        screen.map(|screen| screen_unlimited_range(main, &screen))
    }

    /// A weak reference to a `UIScreen`, loaded only on the main thread.
    #[cfg(not(target_os = "macos"))]
    struct WeakScreen(ObjcWeak<AnyObject>);

    // SAFETY: `WeakScreen` is only dereferenced on the main thread via
    // `objc_loadWeakRetained`; dropping it calls `objc_destroyWeak`, which is
    // thread-safe and never invokes `dealloc` on the screen.
    #[cfg(not(target_os = "macos"))]
    unsafe impl Send for WeakScreen {}
    // SAFETY: as for `Send`.
    #[cfg(not(target_os = "macos"))]
    unsafe impl Sync for WeakScreen {}

    #[cfg(not(target_os = "macos"))]
    impl WeakScreen {
        fn new(screen: &AnyObject) -> Self {
            Self(ObjcWeak::new(screen))
        }

        fn unlimited_range(&self, main: MainThreadMarker) -> Option<CAFrameRateRange> {
            let screen = self.0.load()?;
            Some(screen_unlimited_range(main, &screen))
        }
    }

    /// Which `UIScreen` an observer reads `maximumFramesPerSecond` from.
    #[cfg(not(target_os = "macos"))]
    enum ObservedScreen {
        Main,
        Screen(WeakScreen),
    }

    #[cfg(not(target_os = "macos"))]
    impl ObservedScreen {
        fn unlimited_range(&self) -> Option<CAFrameRateRange> {
            let main = MainThreadMarker::new()?;
            match self {
                Self::Main => main_screen_unlimited_range(main),
                Self::Screen(screen) => screen.unlimited_range(main),
            }
        }
    }

    /// Reads the screen's maximum refresh rate on the main thread and updates
    /// `link` on `thread` while the pacer still lives.
    #[cfg(not(target_os = "macos"))]
    fn refresh_unlimited(thread: &'static LinkThread, link: &Weak<LinkInner>, screen: &ObservedScreen) {
        let Some(link) = link.upgrade() else {
            return;
        };
        let Some(range) = screen.unlimited_range() else {
            return;
        };
        let link = Link(link);
        thread.send(move || link.set_unlimited(range));
    }

    #[cfg(not(target_os = "macos"))]
    struct ObserverToken(Retained<ProtocolObject<dyn NSObjectProtocol>>);

    // SAFETY: `NSNotificationCenter` observer tokens are opaque objects whose
    // only use is `removeObserver:`, which Apple documents as thread-safe.
    #[cfg(not(target_os = "macos"))]
    unsafe impl Send for ObserverToken {}
    // SAFETY: as for `Send`.
    #[cfg(not(target_os = "macos"))]
    unsafe impl Sync for ObserverToken {}

    /// Watches the notifications that can change `UIScreen.maximumFramesPerSecond`
    /// (display mode, Low Power Mode, thermal throttling, and returning to the
    /// foreground) on the main queue and updates the link's unlimited range.
    #[cfg(not(target_os = "macos"))]
    struct ScreenObservers {
        tokens: [ObserverToken; 4],
    }

    #[cfg(not(target_os = "macos"))]
    impl ScreenObservers {
        /// Starts observing screen and system rate changes for `link`. When
        /// `fetch_main_now` is true (a main-screen pacer made off the main
        /// thread), also dispatches a one-shot read of `UIScreen.mainScreen`
        /// to the main queue.
        fn new(thread: &'static LinkThread, link: &Link, screen: Option<&AnyObject>, fetch_main_now: bool) -> Self {
            let main_queue = NSOperationQueue::mainQueue();
            let center = NSNotificationCenter::defaultCenter();
            let observed = screen.map(WeakScreen::new).map_or(ObservedScreen::Main, ObservedScreen::Screen);

            let weak_link = link.downgrade();
            let block = RcBlock::new(move |_notification: NonNull<NSNotification>| {
                crate::frame_pacer::catch_callback((), || {
                    autoreleasepool(|_| refresh_unlimited(thread, &weak_link, &observed));
                });
            });

            // Foundation requires reading `thermalState` before registering
            // for `NSProcessInfoThermalStateDidChangeNotification`.
            let _ = NSProcessInfo::processInfo().thermalState();

            // SAFETY: UIKit's and Foundation's notification name constants.
            let names: [&NSNotificationName; 4] = unsafe {
                [
                    UIScreenModeDidChangeNotification,
                    NSProcessInfoPowerStateDidChangeNotification,
                    NSProcessInfoThermalStateDidChangeNotification,
                    UIApplicationDidBecomeActiveNotification,
                ]
            };
            let tokens = names.map(|name| {
                // SAFETY: `name` is a notification name constant, `main_queue`
                // is the main operation queue, and `block` captures only
                // `Send + Sync` state. No sender filter is passed, so a
                // disconnected external `UIScreen` can deallocate safely; the
                // callback reads through `WeakScreen`.
                let token = unsafe {
                    center.addObserverForName_object_queue_usingBlock(Some(name), None, Some(&main_queue), &block)
                };
                ObserverToken(token)
            });

            if fetch_main_now {
                let weak_link = link.downgrade();
                let block = RcBlock::new(move || {
                    crate::frame_pacer::catch_callback((), || {
                        autoreleasepool(|_| refresh_unlimited(thread, &weak_link, &ObservedScreen::Main));
                    });
                });
                // SAFETY: `block` captures only `Send + Sync` state and runs
                // on the main queue.
                unsafe { main_queue.addOperationWithBlock(&block) };
            }

            Self { tokens }
        }
    }

    #[cfg(not(target_os = "macos"))]
    impl Drop for ScreenObservers {
        fn drop(&mut self) {
            let center = NSNotificationCenter::defaultCenter();
            for token in &self.tokens {
                // SAFETY: `token` is an observer returned by
                // `addObserverForName:object:queue:usingBlock:`.
                unsafe { center.removeObserver(token.0.as_ref()) };
            }
        }
    }

    /// A pacer's display link.
    pub(crate) struct DisplayLinkSource {
        #[cfg(not(target_os = "macos"))]
        _observers: ScreenObservers,
        thread: &'static LinkThread,
        link: Link,
    }

    impl DisplayLinkSource {
        /// A source on a link of `view`'s window's display, or of the main
        /// display. A view's link is made on the main thread, which must run
        /// this, and on macOS so is the main display's when this runs there.
        pub(crate) fn new(vsyncs: Vsyncs, limit: Option<Limit>, view: Option<View>) -> Result<Self, Error> {
            let main = MainThreadMarker::new();
            if view.is_some() && main.is_none() {
                return Err(Error::invalid_state("a frame pacer for a view must be made on the main thread"));
            }
            let failed = || Error::failed("the frame pacer's thread failed to take its display link");
            #[cfg(any(test, feature = "testing"))]
            let reports = vsyncs.clone();

            #[cfg(target_os = "macos")]
            let (thread, link) = {
                let thread = LinkThread::get()?;
                let link = if view.is_some() || main.is_some() {
                    let link = new_link(vsyncs, limit, view)?;
                    let added = link.clone();
                    // A link calls back on the thread whose run loop it is in.
                    thread.call(move || added.add_to_current_run_loop()).ok_or_else(failed)?;
                    link
                } else {
                    thread
                        .call(move || {
                            let link = new_link(vsyncs, limit, None)?;
                            link.add_to_current_run_loop();
                            Ok::<_, Error>(link)
                        })
                        .ok_or_else(failed)??
                };
                (thread, link)
            };

            #[cfg(not(target_os = "macos"))]
            let (observers, thread, link) = {
                let screen = link_owner(view)?;
                let unlimited = match (main, screen.as_deref()) {
                    (Some(main), Some(screen)) => screen_unlimited_range(main, screen),
                    (Some(main), None) => main_screen_unlimited_range(main).unwrap_or_else(default_range),
                    (None, _) => default_range(),
                };
                let thread = LinkThread::get()?;
                let link = if let Some(screen) = screen.as_deref() {
                    let link = new_link(vsyncs, limit, Some(screen), unlimited)?;
                    let added = link.clone();
                    // A link calls back on the thread whose run loop it is in.
                    thread.call(move || added.add_to_current_run_loop()).ok_or_else(failed)?;
                    link
                } else {
                    thread
                        .call(move || {
                            let link = new_link(vsyncs, limit, None, unlimited)?;
                            link.add_to_current_run_loop();
                            Ok::<_, Error>(link)
                        })
                        .ok_or_else(failed)??
                };
                let observers = ScreenObservers::new(thread, &link, screen.as_deref(), main.is_none());
                (observers, thread, link)
            };

            #[cfg(any(test, feature = "testing"))]
            LINKS.lock().links.push((link.clone(), reports, thread::current().id()));
            Ok(Self {
                #[cfg(not(target_os = "macos"))]
                _observers: observers,
                thread,
                link,
            })
        }
    }

    impl VsyncSource for DisplayLinkSource {
        fn schedule(&self) {
            if self.thread.is_current() {
                return self.link.resume();
            }
            let link = self.link.clone();
            self.thread.send(move || link.resume());
        }

        /// Runs later even on the link thread, after the changes sent before
        /// it, so that the link ends with the last limit.
        fn set_limit(&self, limit: Option<Limit>) {
            let link = self.link.clone();
            self.thread.send(move || link.set_limit(limit));
        }
    }

    impl Drop for DisplayLinkSource {
        /// Invalidates the link, which lets go of its target. It runs later
        /// even on the link thread, which can drop the pacer from its own
        /// callback.
        fn drop(&mut self) {
            #[cfg(any(test, feature = "testing"))]
            LINKS.lock().links.retain(|(link, ..)| !link.is(&self.link));
            let link = self.link.clone();
            self.thread.send(move || link.invalidate());
        }
    }

    /// The display refreshes that a test gives the display links of the
    /// pacers that its thread makes, in place of the display, which calls
    /// back at no refresh while it sleeps. A refresh of the display that
    /// comes first calls back as the test's would, so a test that waits for
    /// its waiters' calls passes whether the display sleeps or not. Tests
    /// that run at once on threads of one process refresh only their own
    /// pacers' links.
    #[cfg(any(test, feature = "testing"))]
    pub struct Refreshes {
        /// The test's thread.
        maker: ThreadId,
        /// The resumes of its pacers' links that the last refresh answered.
        answered: u64,
    }

    #[cfg(any(test, feature = "testing"))]
    impl Refreshes {
        /// Refreshes that answer the links of this thread's pacers that
        /// resume from now on.
        #[must_use]
        #[expect(clippy::new_without_default, reason = "it counts the schedules from its making")]
        pub fn new() -> Self {
            let maker = thread::current().id();
            Refreshes { maker, answered: LINKS.lock().resumes(maker) }
        }

        /// Waits until a link of this thread's pacers resumes since the last
        /// refresh, as when its pacer schedules a refresh, then refreshes
        /// each of them that waits for one at `time`, on the link thread, as
        /// the display would.
        pub fn refresh_when_scheduled(&mut self, time: Duration) -> Result<(), Error> {
            let thread = LinkThread::get()?;
            let links = {
                let mut links = LINKS.lock();
                loop {
                    let resumes = links.resumes(self.maker);
                    if resumes != self.answered {
                        self.answered = resumes;
                        break;
                    }
                    RESUMED.wait(&mut links);
                }
                links
                    .links
                    .iter()
                    .filter(|(.., maker)| *maker == self.maker)
                    .map(|(link, vsyncs, _)| (link.clone(), vsyncs.clone()))
                    .collect::<Vec<_>>()
            };
            thread
                .call(move || {
                    for (link, vsyncs) in &links {
                        link.refresh_unless_paused(vsyncs, time);
                    }
                })
                .ok_or_else(|| Error::failed("a display link's refresh panicked"))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn range_for_rate_prefers_highest_with_nonzero_minimum() {
            let default = default_range();
            assert_eq!(range_for_rate(0, default), default);
            assert_eq!(range_for_rate(-60, default), default);
            assert_eq!(range_for_rate(50, default), CAFrameRateRange { minimum: 50.0, maximum: 50.0, preferred: 50.0 });
            assert_eq!(range_for_rate(60, default), CAFrameRateRange { minimum: 60.0, maximum: 60.0, preferred: 60.0 });
            assert_eq!(
                range_for_rate(120, default),
                CAFrameRateRange { minimum: 60.0, maximum: 120.0, preferred: 120.0 }
            );
            assert_eq!(
                range_for_rate(240, default),
                CAFrameRateRange { minimum: 120.0, maximum: 240.0, preferred: 240.0 }
            );
        }

        #[test]
        fn rate_state_applies_unlimited_updates_only_without_a_limit_or_invalidation() {
            let r60 = CAFrameRateRange { minimum: 60.0, maximum: 60.0, preferred: 60.0 };
            let r120 = CAFrameRateRange { minimum: 60.0, maximum: 120.0, preferred: 120.0 };
            let r30 = CAFrameRateRange { minimum: 30.0, maximum: 30.0, preferred: 30.0 };

            let mut state = RateState::new(None, r60);
            // Same range is a no-op; a higher ceiling applies immediately.
            assert_eq!(state.set_unlimited(r60), None);
            assert_eq!(state.set_unlimited(r120), Some(r120));

            // While limited, ceiling updates are stored without overriding the limit.
            assert_eq!(state.set_limit(Limit::new(30)), r30);
            assert_eq!(state.set_unlimited(r60), None);
            assert_eq!(state.set_limit(None), r60);

            // Once invalidated, observer ceiling updates do not touch the link.
            state.invalidate();
            assert_eq!(state.set_unlimited(r120), None);
        }
    }
}
