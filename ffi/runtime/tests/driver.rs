// Render sessions that the host's thread drives: the driver work, its wake,
// and the session's lifecycle without a thread of its own.

#![expect(clippy::disallowed_types, reason = "single-threaded test harness")]

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use mln_engine::map::MapMode;
use mln_runtime::{
    AttachOptions, BackendType, DemandMode, DemandOrigin, Driver, DriverWork, ErrorKind, FrameDemand, FrameDisposition,
    FrameResult, LogicalExtent, Map, MapOptions, RenderSessionState, RenderTarget, Reply, Runtime, ServiceOutcome,
    Wake,
};
use mln_style::size::Size;

use crate::support::{
    Count, create_map, device_of, lends, map_with, runtime, solid_map, solid_style, start, until, wait,
};

const SIZE: Size = Size { width: 64, height: 64 };

/// A continuous map with a style of one color.
fn map_of(runtime: &Runtime, color: &str) -> Map {
    solid_map(runtime, MapMode::Continuous, color)
}

fn offscreen() -> RenderTarget {
    crate::support::offscreen(SIZE)
}

fn caller_options() -> AttachOptions {
    AttachOptions { driver: Driver::CallerThread, ..AttachOptions::default() }
}

type ReplyReceiver<T> = std::sync::mpsc::Receiver<Result<T, mln_runtime::Error>>;

/// A reply whose delivery also adds to `wakes`, so a servicing loop waiting on
/// `wakes` wakes when a reply completes on another thread.
fn waking_reply<T: Send + 'static>(wakes: &Count) -> (Reply<T>, ReplyReceiver<T>) {
    let (sender, receiver) = std::sync::mpsc::channel();
    let wakes = wakes.clone();
    let reply = Reply::callback(move |result| {
        let _ = sender.send(result);
        wakes.add();
    });
    (reply, receiver)
}

/// A caller-driven session's driver work, and a count of the session's
/// driver work wakes and of the replies that the test waits for, which
/// the host waits on between services.
pub(super) struct Driven {
    driver: DriverWork,
    wakes: Count,
}

impl Driven {
    /// Takes the driver work of `map`, whose driver work wake adds to `wakes`.
    fn of(map: &Map, wakes: Count) -> Driven {
        Driven { driver: map.take_driver_work().unwrap(), wakes }
    }

    pub(super) fn service(&self) -> Result<ServiceOutcome, mln_runtime::Error> {
        self.driver.service()
    }

    /// Services the session until `done` holds, and not once it does: a
    /// service after the session's end fails.
    fn service_until(&self, mut done: impl FnMut() -> bool) {
        until(&self.wakes, || {
            done() || {
                self.driver.service().unwrap();
                done()
            }
        });
    }

    pub(super) fn reply<T: Send + 'static>(&self) -> (Reply<T>, ReplyReceiver<T>) {
        waking_reply(&self.wakes)
    }

    /// Services the session until `receiver` completes, and returns its result.
    #[expect(clippy::needless_pass_by_value, reason = "consumes the one-shot receiver")]
    pub(super) fn serviced<T>(&self, receiver: ReplyReceiver<T>) -> Result<T, mln_runtime::Error> {
        let mut result = None;
        self.service_until(|| {
            result = result.take().or_else(|| receiver.try_recv().ok());
            result.is_some()
        });
        result.unwrap()
    }

    /// Sends a command with a reply that wakes the host, services the session
    /// until it completes, and returns its result.
    fn send<T: Send + 'static>(
        &self,
        f: impl FnOnce(Reply<T>) -> Result<(), mln_runtime::Error>,
    ) -> Result<T, mln_runtime::Error> {
        let (reply, receiver) = self.reply();
        f(reply)?;
        self.serviced(receiver)
    }

    /// Services the session until it has a frame result, and takes it.
    pub(super) fn take_one(&self, map: &Map) -> FrameResult {
        let mut results = Vec::new();
        self.service_until(|| {
            results.extend(map.drain_frame_results().unwrap());
            !results.is_empty()
        });
        assert_eq!(1, results.len(), "{results:?}");
        results.swap_remove(0)
    }

    fn center_pixel(&self, map: &Map) -> [u8; 4] {
        crate::support::center_pixel(&self.send(|r| map.read_texture(r)).unwrap())
    }

    /// Releases `map`, servicing its target until the release completes.
    pub(super) fn release(&self, map: &Map) {
        self.send(|r| map.release(r)).unwrap();
    }

    /// Services until a service leaves no wake behind, once the runtime's
    /// thread has run what the service sent it: work that comes in during a
    /// service wakes the host again.
    pub(super) fn settle(&self, map: &Map) {
        loop {
            let seen = self.wakes.get();
            self.service().unwrap();
            wait(|r| map.camera(r));
            if self.wakes.get() == seen {
                return;
            }
        }
    }
}

/// Starts attaching a caller-driven target to `map`, whose driver work wake
/// adds to `wakes` after it calls the one of `options`.
pub(super) fn start_attach(
    map: &Map,
    target: RenderTarget,
    mut options: AttachOptions,
    wakes: Count,
) -> (ReplyReceiver<()>, Driven) {
    options.driver = Driver::CallerThread;
    options.driver_work_wake = Some(wakes.wake_after(options.driver_work_wake.take()));
    let (reply, attached) = waking_reply(&wakes);
    map.attach_target(target, options, reply).unwrap();
    let driven = Driven::of(map, wakes);
    (attached, driven)
}

/// Attaches a caller-driven offscreen target to `map`, and returns its driver
/// work.
fn attach(map: &Map, options: AttachOptions) -> Driven {
    attach_counting(map, options, Count::default())
}

/// [`attach`], with a driver work wake that adds to `wakes`.
fn attach_counting(map: &Map, options: AttachOptions, wakes: Count) -> Driven {
    let (attached, driven) = start_attach(map, offscreen(), options, wakes);
    driven.serviced(attached).unwrap();
    driven
}

#[test]
fn a_demand_made_while_attaching_fails_when_the_map_cant_bind_the_session() {
    let runtime = runtime();
    let options = MapOptions {
        map: mln_engine::map::MapOptions {
            size: Size::new(256, 256),
            fallback_font_faces: Some("not font faces".to_owned()),
            ..Default::default()
        },
        ..Default::default()
    };
    let (map, created) = create_map(&runtime, options);
    assert!(created.wait().is_err());
    let (attached, driven) = start_attach(&map, offscreen(), caller_options(), Count::default());
    // The runtime refused the bind before it ran this command.
    wait(|r| runtime.clear_event_handler(r));
    map.demand_frame(FrameDemand::new(DemandMode::Force, 3)).unwrap();
    assert!(driven.serviced(attached).is_err());
    let result = driven.take_one(&map);
    assert_eq!((DemandOrigin::Host(3), FrameDisposition::Failed), (result.origin, result.disposition));
}

#[test]
fn a_caller_driven_session_works_only_when_serviced() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let wakes = Count::default();
    let (attached, driven) = start_attach(&map, offscreen(), caller_options(), wakes.clone());
    assert_eq!(Driver::CallerThread, map.render_capabilities().unwrap().driver);
    // The attach waits for the host's thread, and woke it before it returned.
    assert_eq!(1, wakes.get());
    assert_eq!(RenderSessionState::Attaching, map.render_snapshot().unwrap().unwrap().state);
    assert!(attached.try_recv().is_err());

    driven.serviced(attached).unwrap();
    assert_eq!(RenderSessionState::Attached, map.render_snapshot().unwrap().unwrap().state);

    map.demand_frame(FrameDemand::new(DemandMode::Force, 3)).unwrap();
    let result = driven.take_one(&map);
    assert_eq!((DemandOrigin::Host(3), FrameDisposition::Rendered), (result.origin, result.disposition));
    assert_eq!([255, 0, 0, 255], driven.center_pixel(&map));

    driven.release(&map);
}

#[test]
fn driver_work_is_taken_once_and_only_from_a_caller_driven_session() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    wait(|r| map.attach_target(offscreen(), AttachOptions::default(), r));
    assert_eq!(ErrorKind::Unsupported, map.take_driver_work().unwrap_err().kind);
    wait(|r| map.detach_target(r));

    let driven = attach(&map, caller_options());
    assert_eq!(ErrorKind::InvalidState, map.take_driver_work().unwrap_err().kind);
    // Another thread can't take it either.
    let other = map.clone();
    let taken = std::thread::spawn(move || other.take_driver_work().map(drop).unwrap_err().kind);
    assert_eq!(ErrorKind::InvalidState, taken.join().unwrap());
    driven.release(&map);
}

#[test]
fn the_driver_wake_runs_once_until_a_service() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let driven = attach(&map, caller_options());
    let wakes = driven.wakes.clone();
    driven.settle(&map);

    let before = wakes.get();
    for token in 0..3 {
        map.demand_frame(FrameDemand::new(DemandMode::Force, token)).unwrap();
    }
    assert_eq!(before + 1, wakes.get());
    driven.service().unwrap();
    let results = map.drain_frame_results().unwrap();
    assert_eq!(3, results.len());
    driven.settle(&map);
    let before = wakes.get();
    map.demand_frame(FrameDemand::new(DemandMode::Force, 4)).unwrap();
    assert_eq!(before + 1, wakes.get());
    assert_eq!(DemandOrigin::Host(4), driven.take_one(&map).origin);
    driven.release(&map);
}

thread_local! {
    /// The driver work of the session whose wakes service it again.
    static REENTRANT: RefCell<Option<DriverWork>> = const { RefCell::new(None) };
}

#[test]
fn a_service_inside_a_service_is_busy() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let busy = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&busy);
    let host = std::thread::current().id();
    // The frame wake runs inside the service that publishes the result.
    let frame_wake: Wake = Arc::new(move || {
        if std::thread::current().id() == host {
            let status = REENTRANT.with(|driver| driver.borrow().as_ref().map(DriverWork::service));
            if let Some(Err(error)) = status {
                assert_eq!(ErrorKind::Busy, error.kind);
                counted.fetch_add(1, Ordering::SeqCst);
            }
        }
    });
    let Driven { driver, wakes } = attach(&map, AttachOptions { frame_wake: Some(frame_wake), ..caller_options() });
    REENTRANT.with(|slot| *slot.borrow_mut() = Some(driver));
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    until(&wakes, || {
        REENTRANT.with(|driver| driver.borrow().as_ref().map(DriverWork::service)).unwrap().unwrap();
        busy.load(Ordering::SeqCst) > 0
    });
    assert_eq!(1, map.drain_frame_results().unwrap().len());
    let driver = REENTRANT.with(|slot| slot.borrow_mut().take()).unwrap();
    Driven { driver, wakes }.release(&map);
}

#[test]
fn a_detached_target_detaches_at_its_next_service() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let driven = attach(&map, caller_options());
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    driven.take_one(&map);

    let (reply, detached) = driven.reply();
    map.detach_target(reply).unwrap();
    // The runtime's thread runs what it had to before the read.
    wait(|r| map.camera(r));
    assert!(detached.try_recv().is_err(), "the target retired before its detach was serviced");
    assert_eq!(RenderSessionState::Detaching, map.render_snapshot().unwrap().unwrap().state);
    driven.serviced(detached).unwrap();
    assert!(driven.driver.is_finished());
    assert_eq!(ServiceOutcome::Ended, driven.service().unwrap());

    wait(|r| map.attach_target(offscreen(), AttachOptions::default(), r));
    wait(|r| map.release(r));
}

#[test]
fn a_target_released_while_attaching_lets_go_without_a_service() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let attached = start(|r| map.attach_target(offscreen(), caller_options(), r));
    let driver = map.take_driver_work().unwrap();
    wait(|r| map.release(r));
    assert_eq!(ErrorKind::TargetLost, attached.wait().unwrap_err().kind);
    assert_eq!(ServiceOutcome::Ended, driver.service().unwrap());
    assert!(driver.is_finished());
}

#[test]
fn an_abandon_completes_pending_work_at_once() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let Driven { driver, .. } = attach(&map, caller_options());
    let pending = start(|r| map.reduce_memory_use(r));
    map.demand_frame(FrameDemand::new(DemandMode::Force, 6)).unwrap();
    map.abandon_target().unwrap();
    assert_eq!(ErrorKind::TargetLost, pending.try_recv().unwrap().unwrap_err().kind);
    assert_eq!(RenderSessionState::Abandoned, map.render_snapshot().unwrap().unwrap().state);

    // The next service lets go of the graphics objects, reports that the
    // session ended, and finishes the queued demand.
    assert_eq!(ServiceOutcome::Ended, driver.service().unwrap());
    assert!(driver.is_finished());
    let results = map.drain_frame_results().unwrap();
    assert_eq!(1, results.len(), "{results:?}");
    assert_eq!((DemandOrigin::Host(6), FrameDisposition::TargetNotReady), (results[0].origin, results[0].disposition));

    // And an abandoned target frees the map at once, even before its driver is
    // serviced again.
    let Driven { driver: second_driver, .. } = attach(&map, caller_options());
    map.abandon_target().unwrap();
    wait(|r| map.attach_target(offscreen(), AttachOptions::default(), r));
    assert_eq!(ServiceOutcome::Ended, second_driver.service().unwrap());
    assert!(second_driver.is_finished());
    wait(|r| map.release(r));
}

/// A release of a map whose target waits for its first service abandons it at
/// once, and completes the work on its way there, on the releasing thread,
/// inside `release`: a target command sent from one of those callbacks runs at
/// once instead of deadlocking.
#[test]
fn a_send_from_a_completion_that_a_release_settles_runs_at_once() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let attached = start(|r| map.attach_target(offscreen(), caller_options(), r));
    let (sent, received) = std::sync::mpsc::channel();
    let inner = map.clone();
    map.render_barrier(Reply::callback(move |result| {
        let resent = inner.render_barrier(Reply::callback(|_| panic!("the callback ran")));
        sent.send((result, resent)).unwrap();
    }))
    .unwrap();
    map.release(Reply::callback(|result| result.unwrap())).unwrap();
    let (result, resent) = received.recv().unwrap();
    assert_eq!(ErrorKind::TargetLost, result.unwrap_err().kind);
    assert_eq!(ErrorKind::InvalidState, resent.unwrap_err().kind);
    assert_eq!(ErrorKind::TargetLost, attached.wait().unwrap_err().kind);
}

#[test]
fn a_map_dispose_abandons_a_caller_driven_target_without_a_service() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let Driven { driver, .. } = attach(&map, caller_options());
    wait(|r| map.dispose(r));
    assert_eq!(ServiceOutcome::Ended, driver.service().unwrap());
    assert!(driver.is_finished());
}

#[test]
fn an_abandon_on_the_drivers_thread_keeps_only_open_gl_objects() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    // What an abandon keeps before the first frame and after it: an OpenGL
    // session's target, and its renderer's objects once it drew.
    for (backend, kept) in [(BackendType::Vulkan, [0, 0]), (BackendType::D3D12, [0, 0]), (BackendType::OpenGL, [1, 2])]
    {
        let Some(device) = device_of(backend) else { continue };
        for (rendered, kept) in kept.into_iter().enumerate() {
            let target = RenderTarget::Offscreen { size: SIZE, device: Some(device.clone()) };
            let (attached, driven) = start_attach(&map, target, caller_options(), Count::default());
            driven.serviced(attached).unwrap();
            if rendered == 1 {
                map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
                driven.take_one(&map);
            }
            assert_eq!(kept, map.abandon_target().unwrap(), "{backend:?}");
            assert_eq!(ServiceOutcome::Ended, driven.service().unwrap());
        }
    }
}

#[test]
fn a_map_command_that_no_work_waits_for_wakes_no_driver() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let driven = attach(&map, caller_options());
    driven.settle(&map);
    let before = driven.wakes.get();
    wait(|r| map.style_url(r));
    assert_eq!(before, driven.wakes.get());
    // A demand waits for the commands sent before it, and wakes the driver.
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    assert_eq!(before + 1, driven.wakes.get());
    assert_eq!(FrameDisposition::Rendered, driven.take_one(&map).disposition);
    driven.release(&map);
}

#[test]
fn a_caller_driven_session_asks_for_a_redraw_before_a_service() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let redraws = Count::default();
    let driven = attach(&map, AttachOptions { redraw_wake: Some(redraws.wake()), ..caller_options() });
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    driven.take_one(&map);
    let before = redraws.get();
    // The host hears of the change from the map's thread, and services the
    // session only once it demands the frame.
    wait(|r| map.set_style_json(solid_style("#0000ff"), r));
    redraws.wait_for(before + 1);
    map.demand_frame(FrameDemand::new(DemandMode::IfChanged, 2)).unwrap();
    assert_eq!(FrameDisposition::Rendered, driven.take_one(&map).disposition);
    // The queued update that woke the host doesn't wake it again once its
    // demand answers it.
    assert_eq!(before + 1, redraws.get());
    driven.release(&map);
}

#[test]
fn dropping_the_driver_work_abandons_the_session() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let driven = attach(&map, caller_options());
    let pending = start(|r| map.reduce_memory_use(r));
    drop(driven);
    assert_eq!(RenderSessionState::Abandoned, map.render_snapshot().unwrap().unwrap().state);
    assert_eq!(ErrorKind::TargetLost, pending.wait().unwrap_err().kind);
    wait(|r| map.attach_target(offscreen(), AttachOptions::default(), r));
    wait(|r| map.release(r));
}

#[test]
fn one_thread_drives_the_sessions_of_two_maps() {
    let runtime = runtime();
    let red = map_of(&runtime, "#ff0000");
    let blue = map_of(&runtime, "#0000ff");
    // One count of both sessions' wakes, which the thread waits on.
    let wakes = Count::default();
    let red_driven = attach_counting(&red, caller_options(), wakes.clone());
    let blue_driven = attach_counting(&blue, caller_options(), wakes.clone());
    for (map, token) in [(&red, 1), (&blue, 2)] {
        map.demand_frame(FrameDemand::new(DemandMode::Force, token)).unwrap();
    }
    let mut red_results = Vec::new();
    let mut blue_results = Vec::new();
    until(&wakes, || {
        red_driven.service().unwrap();
        blue_driven.service().unwrap();
        red_results.extend(red.drain_frame_results().unwrap());
        blue_results.extend(blue.drain_frame_results().unwrap());
        !red_results.is_empty() && !blue_results.is_empty()
    });
    assert_eq!([255, 0, 0, 255], red_driven.center_pixel(&red));
    assert_eq!([0, 0, 255, 255], blue_driven.center_pixel(&blue));
    red_driven.release(&red);
    blue_driven.release(&blue);
}

#[test]
fn a_read_before_resize_sees_the_frame_demanded_before_it() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let driven = attach(&map, caller_options());
    map.demand_frame(FrameDemand::new(DemandMode::Force, 0)).unwrap();
    let (reply, pixels) = driven.reply();
    map.read_texture(reply).unwrap();
    let (reply, resized) = driven.reply();
    map.resize(LogicalExtent::new(Size::new(32, 48), 1.0), reply).unwrap();
    // Let the map start resizing before the driver services the earlier draw.
    wait(|r| map.camera(r));
    assert_eq!(SIZE, driven.serviced(pixels).unwrap().size);
    driven.serviced(resized).unwrap();
    driven.release(&map);
}

#[test]
fn a_caller_driven_session_resizes_in_order_with_frames() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let driven = attach(&map, caller_options());
    let (reply, resized) = driven.reply();
    map.resize(LogicalExtent::new(Size::new(32, 48), 1.0), reply).unwrap();
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    let applied = driven.serviced(resized).unwrap();
    let result = driven.take_one(&map);
    assert_eq!(FrameDisposition::Rendered, result.disposition);
    assert!(result.map_update_generation >= applied.render_update_generation);
    assert_eq!(Size::new(32, 48), result.view.unwrap().extent.size);
    assert_eq!(2, map.render_snapshot().unwrap().unwrap().generation);
    driven.release(&map);
}

#[test]
fn a_deferred_barrier_completes_when_drawing_and_deinitializing_a_layer_both_panic() {
    struct PanickingLayer(Arc<AtomicBool>);

    impl lends::LendingHost for PanickingLayer {
        fn prerender(&self, _: &mut lends::PrerenderParameters<'_>) {
            panic!("drawing the layer");
        }

        fn deinitialize(&self) {
            self.0.store(true, Ordering::SeqCst);
            panic!("deinitializing the layer");
        }
    }

    let runtime = lends::runtime();
    let map = map_of(&runtime, "#ff0000");
    let driven = attach(&map, caller_options());
    let deinitialized = Arc::new(AtomicBool::new(false));
    wait(|r| lends::add_layer(&map, "panics", PanickingLayer(Arc::clone(&deinitialized)), r));

    // Let the driver defer the barrier behind a frame waiting for a map command.
    let (open, gate) = std::sync::mpsc::channel::<()>();
    map.with_core(move |_| gate.recv().unwrap(), Reply::ignore()).unwrap();
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    let barrier = start(|r| map.render_barrier(r));
    driven.service().unwrap();
    assert!(barrier.try_recv().is_err());
    open.send(()).unwrap();

    assert_eq!(FrameDisposition::Failed, driven.take_one(&map).disposition);
    assert!(deinitialized.load(Ordering::SeqCst));
    barrier.try_recv().expect("the driver completed the deferred barrier").unwrap();
    driven.release(&map);
}

#[test]
fn panicking_wakes_leave_the_frame_and_the_reentrant_barrier_reply_intact() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let frames = Count::default();
    let (tx, rx) = std::sync::mpsc::channel();
    let reader = map.clone();
    let armed = Arc::new(AtomicBool::new(false));
    let once = Arc::clone(&armed);
    let wake: Wake = Arc::new(move || {
        if once.swap(false, Ordering::SeqCst) {
            let tx = tx.clone();
            reader.render_barrier(Reply::callback(move |result| tx.send(result).unwrap())).unwrap();
            panic!("host driver wake panicked");
        }
    });
    let counted = frames.clone();
    let frame_wake: Wake = Arc::new(move || {
        counted.add();
        panic!("host frame wake panicked");
    });
    let options = AttachOptions { driver_work_wake: Some(wake), frame_wake: Some(frame_wake), ..caller_options() };
    let driven = attach(&map, options);
    driven.settle(&map);
    armed.store(true, Ordering::SeqCst);
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    driven.service().unwrap();
    assert_eq!(frames.get(), 1);
    assert_eq!(map.drain_frame_results().unwrap()[0].origin, DemandOrigin::Host(1));
    rx.try_recv().unwrap().unwrap();
    driven.release(&map);
}

#[test]
fn a_driver_wake_can_retire_itself_even_if_both_the_wake_and_its_drop_panic() {
    struct PanicOnDrop(Count);

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            self.0.add();
            panic!("host driver wake panicked on drop");
        }
    }

    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let drops = Count::default();
    let held = PanicOnDrop(drops.clone());
    let target = map.clone();
    let wake: Wake = Arc::new(move || {
        let _held = &held;
        let driver = target.take_driver_work().unwrap();
        drop(driver);
        panic!("host driver wake panicked after retiring itself");
    });
    let options = AttachOptions { driver_work_wake: Some(wake), ..caller_options() };
    let attached = start(|reply| {
        map.attach_target_with(
            offscreen(),
            options,
            |_, _| {
                // Let the bind reply land before the initial wake on this thread.
                wait(|r| map.camera(r));
            },
            reply,
        )
    });
    assert_eq!(drops.get(), 1);
    assert_eq!(attached.wait().unwrap_err().kind, ErrorKind::TargetLost);
    wait(|r| map.release(r));
}

#[test]
fn the_driver_wake_runs_with_the_session_unlocked() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let cell = Arc::new(OnceLock::<Map>::new());
    let reads = Count::default();
    let (reader, counted) = (Arc::clone(&cell), reads.clone());
    // The wake reads the session's state, which a lock held across the wake
    // would deadlock.
    let wake: Wake = Arc::new(move || {
        if let Some(map) = reader.get() {
            map.render_snapshot().unwrap().unwrap();
            map.render_capabilities().unwrap();
            counted.add();
        }
    });
    let driven = attach(&map, AttachOptions { driver_work_wake: Some(wake), ..caller_options() });
    cell.set(map.clone()).unwrap();
    driven.settle(&map);
    let before = reads.get();
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    assert_eq!(before + 1, reads.get());
    driven.take_one(&map);
    driven.settle(&map);
    let before = reads.get();
    let (reply, detached) = driven.reply();
    map.detach_target(reply).unwrap();
    assert_eq!(before + 1, reads.get());
    driven.serviced(detached).unwrap();
    wait(|r| map.release(r));
}

thread_local! {
    /// The driver work that `a_service_from_the_driver_wake_is_never_busy`'s
    /// wake services.
    static FROM_WAKE: RefCell<Option<DriverWork>> = const { RefCell::new(None) };
}

/// Stops the wake and drops the driver work before the thread's locals go,
/// so that a failing test fails with its own message.
struct FromWakeGuard(Arc<AtomicBool>);

impl Drop for FromWakeGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
        drop(FROM_WAKE.try_with(|slot| slot.borrow_mut().take()));
    }
}

#[test]
fn a_service_from_the_driver_wake_is_never_busy() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let host = std::thread::current().id();
    let busy = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&busy);
    let active = Arc::new(AtomicBool::new(true));
    let live = Arc::clone(&active);
    // The host services from the wake whenever it comes on its own thread,
    // until the test ends.
    let wake: Wake = Arc::new(move || {
        if live.load(Ordering::SeqCst) && std::thread::current().id() == host {
            let status = FROM_WAKE.with(|driver| driver.borrow().as_ref().map(DriverWork::service));
            if let Some(Err(error)) = status
                && error.kind == ErrorKind::Busy
            {
                counted.fetch_add(1, Ordering::SeqCst);
            }
        }
    });
    let cell = Arc::new(OnceLock::<Map>::new());
    let reader = Arc::clone(&cell);
    let demanded = Arc::new(AtomicBool::new(false));
    let once = Arc::clone(&demanded);
    // The first frame demands another from inside the service, which used to
    // wake the driver there.
    let frame_wake: Wake = Arc::new(move || {
        if let Some(map) = reader.get()
            && !once.swap(true, Ordering::SeqCst)
        {
            map.demand_frame(FrameDemand::new(DemandMode::Force, 2)).unwrap();
        }
    });
    let options = AttachOptions { driver_work_wake: Some(wake), frame_wake: Some(frame_wake), ..caller_options() };
    let Driven { driver, wakes } = attach(&map, options);
    cell.set(map.clone()).unwrap();
    FROM_WAKE.with(|slot| *slot.borrow_mut() = Some(driver));
    let guard = FromWakeGuard(Arc::clone(&active));
    let mut tokens = Vec::new();
    for token in [1, 3, 4, 5] {
        map.demand_frame(FrameDemand::new(DemandMode::Force, token)).unwrap();
        let want = if token == 1 { 2 } else { tokens.len() + 1 };
        until(&wakes, || {
            FROM_WAKE.with(|driver| driver.borrow().as_ref().map(DriverWork::service)).unwrap().unwrap();
            tokens.extend(map.drain_frame_results().unwrap().iter().filter_map(|result| match result.origin {
                DemandOrigin::Host(token) => Some(token),
                _ => None,
            }));
            tokens.len() >= want
        });
    }
    assert_eq!(vec![1, 2, 3, 4, 5], tokens);
    assert_eq!(0, busy.load(Ordering::SeqCst), "a service from the wake was busy");
    active.store(false, Ordering::SeqCst);
    let driver = FROM_WAKE.with(|slot| slot.borrow_mut().take()).unwrap();
    Driven { driver, wakes }.release(&map);
    drop(guard);
}

#[test]
fn work_sent_inside_a_service_runs_there_without_a_wake() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let cell = Arc::new(OnceLock::<Map>::new());
    let reader = Arc::clone(&cell);
    let demanded = Arc::new(AtomicBool::new(false));
    let once = Arc::clone(&demanded);
    // The frame wake runs inside the service, and demands another frame
    // there, once.
    let frame_wake: Wake = Arc::new(move || {
        if let Some(map) = reader.get()
            && !once.swap(true, Ordering::SeqCst)
        {
            map.demand_frame(FrameDemand::new(DemandMode::Force, 2)).unwrap();
        }
    });
    let options = AttachOptions { frame_wake: Some(frame_wake), ..caller_options() };
    let driven = attach(&map, options);
    let wakes = driven.wakes.clone();
    cell.set(map.clone()).unwrap();
    driven.settle(&map);
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    let before = wakes.get();
    driven.service().unwrap();
    assert!(demanded.load(Ordering::SeqCst));
    let results = map.drain_frame_results().unwrap();
    let origins: Vec<_> = results.iter().map(|result| result.origin).collect();
    assert_eq!(vec![DemandOrigin::Host(1), DemandOrigin::Host(2)], origins);
    // The service ran the demand sent inside it without a wake, and the host
    // gets the wake for work that comes after the service.
    assert_eq!(before, wakes.get(), "a wake inside the service");
    map.demand_frame(FrameDemand::new(DemandMode::Force, 3)).unwrap();
    assert!(wakes.get() > before, "no wake for work after the service");
    assert_eq!(DemandOrigin::Host(3), driven.take_one(&map).origin);
    driven.release(&map);
}

#[test]
fn an_abandon_from_a_completion_inside_a_service_is_busy() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let driven = attach(&map, caller_options());
    let (sender, receiver) = std::sync::mpsc::channel();
    let abandoned = map.clone();
    map.render_barrier(Reply::callback(move |result| {
        let _ = sender.send((result, abandoned.abandon_target().map_err(|error| error.kind)));
    }))
    .unwrap();
    let mut received = None;
    driven.service_until(|| {
        received = received.take().or_else(|| receiver.try_recv().ok());
        received.is_some()
    });
    let (result, abandon) = received.unwrap();
    result.unwrap();
    assert_eq!(Err(ErrorKind::Busy), abandon);
    assert_eq!(RenderSessionState::Attached, map.render_snapshot().unwrap().unwrap().state);
    driven.release(&map);
}

#[test]
fn an_abandon_while_another_thread_services_is_busy() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let cell = Arc::new(OnceLock::<Map>::new());
    let (sender, receiver) = std::sync::mpsc::channel();
    let reader = Arc::clone(&cell);
    let host = std::thread::current().id();
    // The frame wake runs inside the host's service, and has another thread
    // abandon the session meanwhile.
    let frame_wake: Wake = Arc::new(move || {
        if std::thread::current().id() == host
            && let Some(map) = reader.get().cloned()
        {
            let abandon = std::thread::spawn(move || map.abandon_target().map_err(|error| error.kind));
            let _ = sender.send(abandon.join().unwrap());
        }
    });
    let driven = attach(&map, AttachOptions { frame_wake: Some(frame_wake), ..caller_options() });
    cell.set(map.clone()).unwrap();
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    driven.take_one(&map);
    assert_eq!(Err(ErrorKind::Busy), receiver.try_recv().unwrap());
    assert_eq!(RenderSessionState::Attached, map.render_snapshot().unwrap().unwrap().state);
    driven.release(&map);
}

#[test]
fn an_abandon_off_the_drivers_thread_keeps_the_graphics_objects() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let driven = attach(&map, caller_options());
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    driven.take_one(&map);
    let other = map.clone();
    // Only the driver's thread may free them, and the host may destroy what
    // they were made on once the abandon returns.
    let kept = std::thread::spawn(move || other.abandon_target()).join().unwrap().unwrap();
    assert_eq!(2, kept);
    assert_eq!(RenderSessionState::Abandoned, map.render_snapshot().unwrap().unwrap().state);
    assert_eq!(ServiceOutcome::Ended, driven.service().unwrap());
    assert!(driven.driver.is_finished());
    wait(|r| map.release(r));
}

#[test]
fn a_caller_driven_session_renders_the_tiles_that_its_workers_parse() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    let style = r##"{"version":8,"sources":{"points":{"type":"geojson","data":{"type":"Feature","properties":{},
        "geometry":{"type":"Point","coordinates":[0,0]}}}},"layers":[{"id":"bg","type":"background",
        "paint":{"background-color":"#ff0000"}},{"id":"circle","type":"circle","source":"points",
        "paint":{"circle-radius":20,"circle-color":"#0000ff"}}]}"##;
    wait(|r| map.set_style_json(style, r));
    let driven = attach(&map, caller_options());
    // The first frame finds the tile still parsing, and a frame after it
    // has parsed draws the circle.
    let mut token = 0;
    while center_pixel_after(&driven, &map, &mut token) != [0, 0, 255, 255] {}
    driven.release(&map);
}

/// Renders a frame, forced the first time and then one that waits for the
/// map's next update, and reads its center pixel.
fn center_pixel_after(driven: &Driven, map: &Map, token: &mut u64) -> [u8; 4] {
    *token += 1;
    let mode = if *token == 1 { DemandMode::Force } else { DemandMode::WaitForUpdate };
    map.demand_frame(FrameDemand::new(mode, *token)).unwrap();
    driven.take_one(map);
    driven.center_pixel(map)
}

// A still image that fails while the next one waits behind it ends its own
// demand, and the next one gets a demand of its own: each image's demand
// finishes with a result.
#[test]
fn each_still_image_ends_its_own_demand() {
    use mln_engine::storage::response::Reason;
    use mln_engine::storage::{ResourceError, Response};
    use mln_runtime::ResourceRequest;

    let runtime = runtime();
    // The first tile fails, and every later one is empty.
    let requests = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&requests);
    wait(|r| {
        runtime.set_resource_provider(
            move |request: ResourceRequest| {
                let response = if counter.fetch_add(1, Ordering::SeqCst) == 0 {
                    let error = ResourceError::new(Reason::Other, "no tile here");
                    Response { error: Some(Box::new(error)), ..Response::default() }
                } else {
                    Response { no_content: true, ..Response::default() }
                };
                let _ = request.respond(response);
            },
            r,
        )
    });
    let options = MapOptions {
        map: mln_engine::map::MapOptions { size: SIZE, map_mode: MapMode::Static, ..Default::default() },
        ..Default::default()
    };
    let map = map_with(&runtime, options);
    wait(|r| {
        map.set_style_json(
            r##"{"version":8,"sources":{"tiles":{"type":"vector","tiles":["custom://tiles/{z}/{x}/{y}.pbf"],"minzoom":0,"maxzoom":0}},"layers":[{"id":"bg","type":"background","paint":{"background-color":"#ff0000"}},{"id":"fill","type":"fill","source":"tiles","source-layer":"any"}]}"##,
            r,
        )
    });
    let driven = attach(&map, caller_options());

    // The session renders the first image until its tile fails, and the map
    // fails the image on the runtime's thread, then tells the session. The
    // test syncs with the runtime's thread before each service, and stops
    // servicing once the image has failed, so that the session hears of the
    // failure only after the map waits for the second image already. The
    // failure needs no service, so it wakes the loop itself.
    let (reply, failed) = driven.reply();
    map.request_still_image(reply).unwrap();
    let first = loop {
        let seen = driven.wakes.get();
        // A read behind the task that fails the image completes after it.
        wait(|r| map.camera(r));
        if let Ok(result) = failed.try_recv() {
            break result;
        }
        driven.service().unwrap();
        driven.wakes.wait_for(seen + 1);
    };
    assert_eq!(ErrorKind::Failed, first.unwrap_err().kind);
    let (reply, second) = driven.reply();
    map.request_still_image(reply).unwrap();
    // A read behind the request: the map waits for the second image.
    wait(|r| map.camera(r));
    driven.serviced(second).unwrap();
    let results = map.drain_frame_results().unwrap();
    let ends: Vec<_> = results.iter().map(|result| (result.origin, result.disposition)).collect();
    assert_eq!(
        vec![
            (DemandOrigin::StillImage, FrameDisposition::NoUpdate),
            (DemandOrigin::StillImage, FrameDisposition::Rendered),
        ],
        ends
    );
    driven.release(&map);
}

#[test]
fn a_caller_driven_attach_wakes_the_driver_only_after_with_returns() {
    let runtime = runtime();
    let map = map_of(&runtime, "#ff0000");
    // Abandoning inside `on_claim` must leave the driver unwoken: the wake must
    // neither have been queued before `on_claim` nor run from the runtime's
    // thread while `on_claim` is still publishing the target.
    let wakes = Count::default();
    let wake = wakes.wake();
    let registered = Arc::downgrade(&wake);
    let options = AttachOptions { driver_work_wake: Some(wake), ..caller_options() };
    let attached = start(|r| {
        map.attach_target_with(
            offscreen(),
            options,
            |_, _| {
                wait(|r| map.camera(r));
                assert_eq!(0, wakes.get(), "driver-work wake ran before attach_target_with returned");
                map.abandon_target().unwrap();
            },
            r,
        )
    });
    assert_eq!(0, wakes.get(), "driver-work wake ran for a target abandoned inside attach_target_with");
    assert_eq!(Err(ErrorKind::TargetLost), attached.wait().map_err(|error| error.kind));

    assert!(registered.upgrade().is_none());

    // A normal attach wakes the driver once after `on_claim` returns.
    let published = Arc::new(AtomicBool::new(false));
    let seen_early = Arc::new(AtomicBool::new(false));
    let wakes = Count::default();
    let flag = Arc::clone(&published);
    let early = Arc::clone(&seen_early);
    let wake: Wake = Arc::new(move || {
        if !flag.load(Ordering::SeqCst) {
            early.store(true, Ordering::SeqCst);
        }
    });
    let options = AttachOptions { driver_work_wake: Some(wakes.wake_after(Some(wake))), ..caller_options() };
    let (reply, attached) = waking_reply(&wakes);
    map.attach_target_with(
        offscreen(),
        options,
        |_, _| {
            wait(|r| map.camera(r));
            published.store(true, Ordering::SeqCst);
        },
        reply,
    )
    .unwrap();
    assert!(!seen_early.load(Ordering::SeqCst), "driver-work wake ran before attach_target_with published the target");
    assert_eq!(1, wakes.get(), "driver-work wake did not run after attach_target_with returned");
    let driven = Driven::of(&map, wakes);
    driven.serviced(attached).unwrap();
    driven.release(&map);
}
