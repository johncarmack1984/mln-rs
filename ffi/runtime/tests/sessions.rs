// Offscreen render sessions: frame demands and their results, the session's
// work, still images, queries and the session's lifecycle.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::channel;

use mln_builtins::sources::Page;
use mln_engine::TileOperation;
use mln_engine::camera::{AnimationOptions, CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_engine::geo::ScreenCoordinate;
use mln_engine::map::{MapEvent, MapMode};
use mln_engine::storage::chrono::Timestamp;
use mln_engine::storage::resource::Kind;
use mln_engine::storage::response::{Caching, Reason};
use mln_engine::storage::{ResourceError, Response};
use mln_runtime::{
    AttachOptions, DemandMode, DemandOrigin, Driver, ErrorKind, EventMask, FrameDemand, FrameDisposition, FrameResult,
    LogicalExtent, Map, MapOptions, RenderSessionState, RenderedQueryGeometry, RenderedQueryOptions, Reply,
    ResourceRequest, Runtime, RuntimeEvent, RuntimeEventKind, SourceQueryOptions,
};
use mln_style::geo::LatLng;
use mln_style::size::Size;
use mln_style::time::Instant;
use mln_style::unitbezier::UnitBezier;
use parking_lot::Mutex;

use crate::support::lends::{self, LendingHost};
use crate::support::{
    Count, EventLog, ReplyWaiter, Session, eventually, map_with, offscreen, runtime, solid_map, solid_style, start,
    until, wait, wait_err,
};

const SIZE: Size = Size { width: 64, height: 64 };

fn map_in_mode(runtime: &Runtime, mode: MapMode) -> Map {
    let options = MapOptions {
        map: mln_engine::map::MapOptions { size: Size::new(256, 256), map_mode: mode, ..Default::default() },
        ..Default::default()
    };
    map_with(runtime, options)
}

/// A continuous map with a red style.
fn red_map(runtime: &Runtime) -> Map {
    solid_map(runtime, MapMode::Continuous, "#ff0000")
}

/// An offscreen session of `SIZE` that has attached.
fn attach(map: &Map) -> Session {
    attach_with(map, AttachOptions::default())
}

/// An offscreen session of `SIZE` that has attached with `options`.
fn attach_with(map: &Map, options: AttachOptions) -> Session {
    let (session, attached) = Session::attach(map, offscreen(SIZE), options).unwrap();
    attached.wait().unwrap();
    session
}

fn demand(map: &Map, mode: DemandMode, token: u64) {
    map.demand_frame(FrameDemand::new(mode, token)).unwrap();
}

/// Renders until a frame shows the map settled: fully loaded, wanting no
/// further frame, and drawing the newest update. A later demand that doesn't
/// force a frame then finds nothing new.
fn render_until_idle(map: &Map, session: &Session) {
    wait(|r| map.camera(r));
    let mut mode = DemandMode::IfChanged;
    loop {
        demand(session, mode, 0);
        let frame = session.take_one();
        match frame.disposition {
            FrameDisposition::Rendered => {
                let snapshot = map.snapshot().unwrap();
                if frame.mode == mln_engine::RenderMode::Full
                    && !frame.needs_repaint
                    && !snapshot.transition_in_progress
                    && frame.map_update_generation >= snapshot.update_generation
                {
                    return;
                }
                mode = DemandMode::WaitForUpdate;
            }
            FrameDisposition::NoUpdate => mode = DemandMode::Force,
            disposition => panic!("a frame finished as {disposition:?}"),
        }
    }
}

/// Holds the runtime's thread until the returned sender sends or drops.
fn hold_runtime(map: &Map) -> std::sync::mpsc::Sender<()> {
    let (open, gate) = channel::<()>();
    let (entered, parked) = channel::<()>();
    map.with_core(
        move |_| {
            let _ = entered.send(());
            let _ = gate.recv();
        },
        Reply::ignore(),
    )
    .unwrap();
    parked.recv().unwrap();
    open
}

fn zoom(map: &Map, zoom: f64) -> ReplyWaiter<mln_runtime::Applied> {
    start(|r| {
        map.update_camera(
            CameraUpdate { camera: CameraOptions { zoom: Some(zoom), ..Default::default() }, ..Default::default() },
            r,
        )
    })
}

/// Holds `map`'s frame clock at `time`, which its animations then sample at
/// and its camera commands start from.
fn hold_clock(map: &Map, time: Instant) {
    wait(|r| map.with_core(move |core| core.frame_clock().hold(Some(time)), r));
}

/// The time on `map`'s frame clock, which a frame demand sets.
fn clock(map: &Map) -> Instant {
    wait(|r| map.with_core(|core| core.frame_clock().get(), r)).expect("a demand set the frame clock")
}

/// The premultiplied RGBA of the center pixel of the map's last frame,
/// which is `size` pixels.
#[track_caller]
fn center_pixel(map: &Map, size: Size) -> [u8; 4] {
    let image = wait(|r| map.read_texture(r));
    assert_eq!(size, image.size);
    crate::support::center_pixel(&image)
}

// MARK: - Frames

#[test]
fn a_forced_demand_renders_the_map() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    let capabilities = session.render_capabilities().unwrap();
    assert!(capabilities.readback);
    assert_eq!(Driver::CoreWorker, capabilities.driver);
    assert_eq!(RenderSessionState::Attached, session.render_snapshot().unwrap().unwrap().state);

    demand(&session, DemandMode::Force, 7);
    let result = session.take_one();
    assert_eq!(DemandOrigin::Host(7), result.origin);
    assert_eq!(FrameDisposition::Rendered, result.disposition);
    assert_eq!(1, result.frame_generation);
    assert_eq!(SIZE, result.view.unwrap().extent.size);
    assert_eq!([255, 0, 0, 255], center_pixel(&session, SIZE));
    assert_eq!(1, session.render_snapshot().unwrap().unwrap().frame_generation);
}

#[test]
fn a_frame_wake_sees_the_loaded_map() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let reader = map.clone();
    let (tx, rx) = channel();
    let options = AttachOptions {
        frame_wake: Some(Arc::new(move || {
            let _ = tx.send(reader.snapshot().unwrap().fully_loaded);
        })),
        ..AttachOptions::default()
    };
    let session = attach_with(&map, options);
    loop {
        demand(&session, DemandMode::Force, 1);
        let loaded = rx.recv().unwrap();
        if session.take_one().mode == mln_engine::RenderMode::Full {
            assert!(loaded);
            break;
        }
    }
    wait(|r| map.detach_target(r));
}

#[test]
fn a_frame_demanded_from_its_wake_yields_to_another_map() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let other = red_map(&runtime);
    let target = map.clone();
    let (tx, rx) = channel();
    let options = AttachOptions {
        frame_wake: Some(Arc::new(move || {
            let frame = target.drain_frame_results().unwrap().remove(0);
            if frame.origin == DemandOrigin::Host(1) {
                let sent = tx.clone();
                other
                    .camera(Reply::callback(move |result| {
                        let _ = sent.send(result.map(|_| "camera"));
                    }))
                    .unwrap();
                demand(&target, DemandMode::Force, 2);
            } else {
                let _ = tx.send(Ok("frame"));
            }
        })),
        ..AttachOptions::default()
    };
    let session = attach_with(&map, options);
    demand(&session, DemandMode::Force, 1);
    assert_eq!("camera", rx.recv().unwrap().unwrap());
    assert_eq!("frame", rx.recv().unwrap().unwrap());
    wait(|r| map.detach_target(r));
}

#[test]
fn queued_force_demands_yield_to_another_map() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let other = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);
    let open = hold_runtime(&other);
    demand(&session, DemandMode::Force, 1);
    demand(&session, DemandMode::Force, 2);
    let seen = start(|r| other.with_core(move |_| map.drain_frame_results().unwrap(), r));
    drop(open);
    let mut frames = seen.wait().unwrap();
    assert!(frames.len() <= 1);
    frames.extend(session.take_results(2 - frames.len()));
    assert_eq!(DemandOrigin::Host(1), frames[0].origin);
    assert_eq!(DemandOrigin::Host(2), frames[1].origin);
}

#[test]
fn force_demands_queued_before_bind_yield_to_another_map() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let other = red_map(&runtime);
    let target = map.clone();
    let (tx, rx) = channel();
    let options = AttachOptions {
        frame_wake: Some(Arc::new(move || {
            let reader = target.clone();
            let sent = tx.clone();
            other
                .with_core(
                    move |_| {
                        let _ = sent.send(reader.render_snapshot().unwrap().unwrap().frame_generation);
                    },
                    Reply::ignore(),
                )
                .unwrap();
        })),
        ..AttachOptions::default()
    };
    let (barrier, completed) = ReplyWaiter::pair();
    wait(|reply| {
        map.attach_target_with(
            offscreen(SIZE),
            options,
            |_, _| {
                demand(&map, DemandMode::Force, 1);
                demand(&map, DemandMode::Force, 2);
                map.render_barrier(barrier).unwrap();
                demand(&map, DemandMode::Force, 3);
            },
            reply,
        )
    });
    assert_eq!(1, rx.recv().unwrap());
    completed.wait().unwrap();
    wait(|r| map.render_barrier(r));
    let results = map.drain_frame_results().unwrap();
    let rendered: Vec<_> = results
        .iter()
        .filter(|frame| frame.disposition == FrameDisposition::Rendered)
        .map(|frame| frame.origin)
        .collect();
    assert_eq!([DemandOrigin::Host(1), DemandOrigin::Host(2), DemandOrigin::Host(3)], rendered.as_slice());
    wait(|r| map.detach_target(r));
}

#[test]
fn frame_results_wake_the_host_once_until_it_drains() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    let wakes = &session.frame_wakes;
    demand(&session, DemandMode::Force, 1);
    demand(&session, DemandMode::Force, 2);
    // The barrier completes after both frames, and their wakes, ran.
    wait(|r| session.render_barrier(r));
    assert_eq!(1, wakes.get());
    let origins: Vec<DemandOrigin> =
        session.drain_frame_results().unwrap().iter().map(|result| result.origin).collect();
    assert_eq!([DemandOrigin::Host(1), DemandOrigin::Host(2)], origins.as_slice());
    assert_eq!(session.drain_frame_results().unwrap(), Vec::<FrameResult>::new());
    demand(&session, DemandMode::Force, 3);
    assert_eq!(DemandOrigin::Host(3), session.take_one().origin);
    // The frame's wake reaches the host after its result does.
    wait(|r| session.render_barrier(r));
    assert_eq!(2, wakes.get());
}

#[test]
fn a_demand_without_changes_renders_nothing() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);
    demand(&session, DemandMode::IfChanged, 2);
    let result = session.take_one();
    assert_eq!(FrameDisposition::NoUpdate, result.disposition);
    assert_eq!(0, result.frame_generation);
    assert_eq!(None, result.view);
}

// The runtime's thread is held while the first command is sent, so the
// session has an older update to draw when the demand reaches it, and the
// frame must show the command.
#[test]
fn a_demand_shows_the_commands_sent_before_it() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);

    let open = hold_runtime(&map);
    let moved = zoom(&map, 3.0);
    demand(&session, DemandMode::IfChanged, 631);
    drop(open);

    let applied = moved.wait().unwrap();
    let result = session.take_one();
    assert_eq!(DemandOrigin::Host(631), result.origin);
    assert_eq!(FrameDisposition::Rendered, result.disposition);
    assert!(result.map_update_generation >= applied.render_update_generation);
    assert_eq!(3.0, result.view.unwrap().camera.zoom);
}

/// Starts a linear ease of the center along the equator to `longitude`, and
/// waits until it runs.
fn start_ease(map: &Map, longitude: f64, duration: std::time::Duration) -> ReplyWaiter<mln_runtime::Applied> {
    let ease = start(|r| {
        map.update_camera(
            CameraUpdate {
                mode: CameraUpdateMode::Ease,
                camera: CameraOptions { center: Some(LatLng::new(0.0, longitude).unwrap()), ..Default::default() },
                animation: AnimationOptions {
                    duration: Some(duration),
                    easing: Some(UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
                    ..Default::default()
                },
                ..Default::default()
            },
            r,
        )
    });
    // A query runs after the command.
    wait(|r| map.camera(r));
    ease
}

/// Demands a frame, and waits for it to render.
fn rendered_frame(session: &Session, mode: DemandMode, token: u64) -> FrameResult {
    demand(session, mode, token);
    let result = session.take_one();
    assert_eq!(FrameDisposition::Rendered, result.disposition);
    result
}

fn longitude(result: &FrameResult) -> f64 {
    result.view.as_ref().unwrap().camera.center.longitude()
}

/// How many frames' reports have reached the map, among a map's `events`.
fn frame_reports(events: &[RuntimeEvent]) -> u64 {
    events.iter().filter(|event| matches!(&event.kind, RuntimeEventKind::Map(MapEvent::RenderFrameFinished(_)))).count()
        as u64
}

/// Waits until every frame that `map` drew has reached the map, whose
/// events `events` logs.
fn wait_for_frame_reports(events: &EventLog, map: &Map) {
    let drawn = map.render_snapshot().unwrap().unwrap().frame_generation;
    events.wait_until(|events| frame_reports(events) == drawn);
}

// A host demands each frame at its display's pace, so the camera moves
// evenly only when each frame samples the animation at its demand, not when
// the runtime's thread last updated the map after a frame: here, when the
// first frame's report reached the map, a second before the second demand.
#[test]
fn a_demand_shows_the_animations_as_of_its_call() {
    let runtime = runtime();
    let events = EventLog::install(&runtime);
    let map = red_map(&runtime);
    wait(|r| map.set_event_mask(EventMask::ALL_MAP_EVENTS, r));
    let session = attach(&map);
    render_until_idle(&map, &session);
    let start = clock(&map);
    hold_clock(&map, start);

    let duration = std::time::Duration::from_secs(5);
    let _ease = start_ease(&map, 100.0, duration);
    hold_clock(&map, start + duration / 5);
    let first = rendered_frame(&session, DemandMode::IfChanged, 1);
    wait_for_frame_reports(&events, &session);
    hold_clock(&map, start + duration * 2 / 5);
    let second = rendered_frame(&session, DemandMode::IfChanged, 2);

    // The map solves the easing curve to a thousandth of the duration.
    let slack = 100.0 / 1000.0;
    assert!((longitude(&first) - 20.0).abs() <= slack, "{}", longitude(&first));
    assert!((longitude(&second) - 40.0).abs() <= slack, "{}", longitude(&second));
}

// Every demand sets the map's frame clock, a still frame's too, so a camera
// command starts from the latest frame and not from the last frame of an
// animation that ended since. The engine's transform tests cover how
// commands start from the clock.
#[test]
fn every_demand_sets_the_maps_frame_clock() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);

    for (token, mode) in [(1, DemandMode::Force), (2, DemandMode::IfChanged)] {
        let before = clock(&map);
        demand(&session, mode, token);
        session.take_one();
        let after = clock(&map);
        assert!(before < after, "{mode:?}: the clock stayed at {before:?}");
    }
}

// A frame demand's sample is not a command of the host's: it neither
// numbers one nor keeps the map's commands from counting as applied.
#[test]
fn frame_demands_send_the_map_no_commands() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);
    let start = clock(&map);
    hold_clock(&map, start);

    let _ease = start_ease(&map, 100.0, std::time::Duration::from_secs(5));
    for token in 1..=3 {
        hold_clock(&map, start + std::time::Duration::from_millis(16 * token));
        let sent = map.sent_sequence();
        rendered_frame(&session, DemandMode::IfChanged, token);
        assert_eq!((map.sent_sequence(), map.applied_sequence()), (sent, sent));
    }
}

// Demands that come while the runtime's thread is busy share one sample:
// the map updates once, for the latest of them, however many waited.
#[test]
fn demands_share_a_frame_sample_while_the_runtimes_thread_is_busy() {
    let runtime = runtime();
    let events = EventLog::install(&runtime);
    let map = red_map(&runtime);
    wait(|r| map.set_event_mask(EventMask::ALL_MAP_EVENTS, r));
    let other = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);
    hold_clock(&map, clock(&map));
    let _ease = start_ease(&map, 100.0, std::time::Duration::from_secs(5));
    // Every frame drawn so far has reached the map.
    wait_for_frame_reports(&events, &session);

    let open = hold_runtime(&other);
    let latest = map.snapshot().unwrap().update_generation;
    for token in 1..=4 {
        demand(&session, DemandMode::Force, token);
    }
    drop(open);
    let frames = session.take_results(4);
    let updates: Vec<u64> = frames.iter().map(|frame| frame.map_update_generation).collect();
    assert_eq!(updates, [latest + 1; 4], "{frames:?}");
}

// While the runtime's thread runs queued commands as one burst, it holds
// their update back until the last, and so does it hold back that they ran:
// a frame that waits for one of them can't draw the update before it.
#[test]
fn a_bursts_commands_count_as_applied_once_its_update_shows() {
    let runtime = runtime();
    let map = red_map(&runtime);

    let open = hold_runtime(&map);
    let zoomed = zoom(&map, 3.0);
    let probe = map.clone();
    let seen = start(|r| map.with_core(move |_| probe.applied_sequence(), r));
    drop(open);
    let zoomed = zoomed.wait().unwrap();
    assert!(seen.wait().unwrap() < zoomed.sequence);
    // Both count once the burst ends.
    assert!(map.applied_sequence() > zoomed.sequence);
}

// The frame clock reaches the map through the runtime's thread, which a
// caller-driven still map's frames don't wait for.
#[test]
fn a_demand_on_a_still_map_does_not_wait_for_the_runtimes_thread() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let other = red_map(&runtime);
    let options = AttachOptions { driver: Driver::CallerThread, ..AttachOptions::default() };
    let attached = start(|r| map.attach_target(offscreen(SIZE), options, r));
    let driver = map.take_driver_work().unwrap();
    let mut attached_result = None;
    eventually(|| {
        attached_result = attached_result.take().or_else(|| attached.try_recv().ok());
        if attached_result.is_none() {
            driver.service().unwrap();
            attached_result = attached.try_recv().ok();
        }
        attached_result.is_some()
    });
    attached_result.unwrap().unwrap();
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    eventually(|| {
        driver.service().unwrap();
        !map.drain_frame_results().unwrap().is_empty()
    });

    let open = hold_runtime(&other);
    map.demand_frame(FrameDemand::new(DemandMode::Force, 651)).unwrap();
    let mut results = Vec::new();
    eventually(|| {
        driver.service().unwrap();
        results.extend(map.drain_frame_results().unwrap());
        !results.is_empty()
    });
    drop(open);
    assert_eq!(1, results.len(), "{results:?}");
    assert_eq!(DemandOrigin::Host(651), results[0].origin);
    assert_eq!(FrameDisposition::Rendered, results[0].disposition);
    let released = start(|r| map.release(r));
    let mut released_result = None;
    eventually(|| {
        if !driver.is_finished() {
            let _ = driver.service();
        }
        released_result = released_result.take().or_else(|| released.try_recv().ok());
        released_result.is_some()
    });
    released_result.unwrap().unwrap();
}

#[test]
fn a_demand_behind_a_command_without_an_update_finishes() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);

    let open = hold_runtime(&map);
    // No transition has this ID, so cancelling it changes nothing.
    let cancelled = start(|r| map.cancel_camera_transitions_with_id(1, r));
    demand(&session, DemandMode::IfChanged, 641);
    drop(open);
    cancelled.wait().unwrap();
    let result = session.take_one();
    assert_eq!(DemandOrigin::Host(641), result.origin);
    assert_eq!(FrameDisposition::NoUpdate, result.disposition);
}

#[test]
fn a_waiting_demand_renders_the_next_map_update() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);
    let idle = map.snapshot().unwrap().update_generation;

    demand(&session, DemandMode::WaitForUpdate, 601);
    // Work that the session runs after the demand, and that publishes no
    // update.
    wait(|r| session.read_texture(r));
    assert_eq!(session.drain_frame_results().unwrap(), Vec::<FrameResult>::new());
    zoom(&map, 2.0).wait().unwrap();
    let result = session.take_one();
    assert_eq!(DemandOrigin::Host(601), result.origin);
    assert_eq!(FrameDisposition::Rendered, result.disposition);
    assert!(result.map_update_generation > idle);
}

#[test]
fn a_burst_of_queued_commands_renders_in_one_frame() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);
    demand(&session, DemandMode::WaitForUpdate, 621);

    // The commands wait behind the held thread, and then run as one burst.
    let open = hold_runtime(&map);
    let zooms: Vec<_> = (1..=8).map(|step| zoom(&map, f64::from(step))).collect();
    drop(open);
    let applied: Vec<_> = zooms.into_iter().map(|zoom| zoom.wait().unwrap()).collect();
    let last = applied.last().unwrap();
    let result = session.take_one();
    assert_eq!((DemandOrigin::Host(621), FrameDisposition::Rendered), (result.origin, result.disposition));
    assert_eq!(last.render_update_generation, result.map_update_generation);
    assert_eq!(map.snapshot().unwrap().update_generation, result.map_update_generation);
}

#[test]
fn a_waiting_demand_ends_by_supersession_barrier_or_detach() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);

    demand(&session, DemandMode::WaitForUpdate, 611);
    demand(&session, DemandMode::WaitForUpdate, 612);
    wait(|r| session.render_barrier(r));
    let results = session.take_results(2);
    assert_eq!((DemandOrigin::Host(611), FrameDisposition::Superseded), (results[0].origin, results[0].disposition));
    assert_eq!((DemandOrigin::Host(612), FrameDisposition::NoUpdate), (results[1].origin, results[1].disposition));

    demand(&session, DemandMode::WaitForUpdate, 613);
    wait(|r| session.detach_target(r));
    let result = session.take_one();
    assert_eq!((DemandOrigin::Host(613), FrameDisposition::TargetNotReady), (result.origin, result.disposition));
}

#[test]
fn a_detach_ends_a_demand_waiting_for_commands() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let options = AttachOptions { driver: Driver::CallerThread, ..AttachOptions::default() };
    let attached = start(|r| map.attach_target(offscreen(SIZE), options, r));
    let driver = map.take_driver_work().unwrap();
    let mut attached_result = None;
    eventually(|| {
        attached_result = attached_result.take().or_else(|| attached.try_recv().ok());
        if attached_result.is_none() {
            driver.service().unwrap();
            attached_result = attached.try_recv().ok();
        }
        attached_result.is_some()
    });
    attached_result.unwrap().unwrap();
    map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap();
    eventually(|| {
        driver.service().unwrap();
        !map.drain_frame_results().unwrap().is_empty()
    });

    let open = hold_runtime(&map);
    let moved = zoom(&map, 3.0);
    map.demand_frame(FrameDemand::new(DemandMode::Force, 661)).unwrap();
    // The detach completes on the caller's thread while the map's thread stays
    // held, before the command sent ahead of it runs.
    let detached = start(|r| map.detach_target(r));
    let mut detached_result = None;
    eventually(|| {
        if !driver.is_finished() {
            let _ = driver.service();
        }
        detached_result = detached_result.take().or_else(|| detached.try_recv().ok());
        detached_result.is_some()
    });
    detached_result.unwrap().unwrap();
    assert!(moved.try_recv().is_err());
    let results = map.drain_frame_results().unwrap();
    assert_eq!(1, results.len(), "{results:?}");
    assert_eq!(
        (DemandOrigin::Host(661), FrameDisposition::TargetNotReady),
        (results[0].origin, results[0].disposition)
    );
    drop(open);
    moved.wait().unwrap();
}

#[test]
fn a_frame_leaves_out_what_an_open_command_group_holds() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);

    let group = map.command_group().unwrap();
    wait(|r| map.set_style_layer_property("bg", "background-color", "\"#0000ff\"", r));
    demand(&session, DemandMode::Force, 1);
    assert_eq!(FrameDisposition::Rendered, session.take_one().disposition);
    assert_eq!([255, 0, 0, 255], center_pixel(&session, SIZE));

    wait(|r| map.set_style_layer_property("bg", "background-color", "\"#00ff00\"", r));
    wait(|r| group.end(r));
    render_until_idle(&map, &session);
    assert_eq!([0, 255, 0, 255], center_pixel(&session, SIZE));
}

#[test]
fn a_resize_applies_while_a_command_group_holds_the_update() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    wait(|r| map.begin_command_group(r));
    wait(|r| session.resize(LogicalExtent::new(Size::new(96, 48), 1.0), r));
    assert_eq!(Size::new(96, 48), map.snapshot().unwrap().view.extent.size);
    assert_eq!(Size::new(96, 48), session.render_snapshot().unwrap().unwrap().extent.size);
    wait(|r| session.detach_target(r));
    wait(|r| map.end_command_group(r));
}

#[test]
fn a_redraw_wake_sees_the_camera_that_triggered_it() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let reader = map.clone();
    let (tx, rx) = channel();
    let options = AttachOptions {
        redraw_wake: Some(Arc::new(move || {
            let _ = tx.send(reader.snapshot().unwrap().view.camera.zoom);
        })),
        ..AttachOptions::default()
    };
    let session = attach_with(&map, options);
    render_until_idle(&map, &session);
    wait(|r| session.render_barrier(r));
    rx.try_iter().for_each(drop);
    zoom(&map, 3.0).wait().unwrap();
    assert_eq!(3.0, rx.recv().unwrap());
    wait(|r| map.detach_target(r));
}

#[test]
fn the_redraw_wake_runs_once_per_demand() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let redraws = Count::default();
    let session = attach_with(&map, AttachOptions { redraw_wake: Some(redraws.wake()), ..AttachOptions::default() });
    render_until_idle(&map, &session);
    let before = redraws.get();

    zoom(&map, 2.0).wait().unwrap();
    redraws.wait_for(before + 1);
    zoom(&map, 3.0).wait().unwrap();
    wait(|r| session.read_texture(r));
    assert_eq!(before + 1, redraws.get());
    demand(&session, DemandMode::IfChanged, 1);
    assert_eq!(FrameDisposition::Rendered, session.take_one().disposition);
    zoom(&map, 4.0).wait().unwrap();
    redraws.wait_for(before + 2);
}

// The map samples a running animation only for a frame demand, so a host
// that demands frames only when woken draws it to its end only if each of its
// frames wakes the host for the next, the frames that showed the map's latest
// update too.
#[test]
fn each_frame_of_an_animation_wakes_the_host_for_the_next() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let redraws = Count::default();
    let session = attach_with(&map, AttachOptions { redraw_wake: Some(redraws.wake()), ..AttachOptions::default() });
    render_until_idle(&map, &session);
    let start = clock(&map);
    hold_clock(&map, start);

    let before = redraws.get();
    let _ease = start_ease(&map, 100.0, std::time::Duration::from_secs(5));
    redraws.wait_for(before + 1);
    for token in 1..=50 {
        let woken = redraws.get();
        hold_clock(&map, start + std::time::Duration::from_millis(16 * token));
        rendered_frame(&session, DemandMode::IfChanged, token);
        redraws.wait_for(woken + 1);
    }
}

#[test]
fn a_new_session_wakes_for_the_map_it_has_to_draw() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let redraws = Count::default();
    let session = attach_with(&map, AttachOptions { redraw_wake: Some(redraws.wake()), ..AttachOptions::default() });
    redraws.wait_for(1);
    demand(&session, DemandMode::IfChanged, 1);
    assert_eq!(FrameDisposition::Rendered, session.take_one().disposition);
}

// MARK: - Resizing

#[test]
fn resizes_apply_in_order_and_publish_generations() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    demand(&session, DemandMode::Force, 301);
    let old = session.take_one();

    assert_eq!(
        ErrorKind::InvalidArgument,
        session.resize(LogicalExtent::new(Size::new(0, 48), 1.0), Reply::ignore()).unwrap_err().kind()
    );
    demand(&session, DemandMode::Force, 302);
    let size = Size::new(96, 48);
    let applied = wait(|r| session.resize(LogicalExtent::new(size, 1.0), r));
    assert_eq!(old.generation, session.take_one().generation);
    assert_eq!(ErrorKind::InvalidState, wait_err(|r| session.read_texture(r)).kind());

    demand(&session, DemandMode::Force, 303);
    let new = session.take_one();
    assert!(new.generation > old.generation);
    assert!(new.frame_generation > old.frame_generation);
    assert!(new.map_update_generation >= applied.render_update_generation);
    assert_eq!(size, new.view.unwrap().extent.size);
    assert_eq!([255, 0, 0, 255], center_pixel(&session, size));
    let snapshot = session.render_snapshot().unwrap().unwrap();
    assert_eq!(size, snapshot.extent.size);
    assert_eq!(1.0, snapshot.extent.scale_factor);
    assert_eq!(new.generation, snapshot.generation);
    assert_eq!(size, map.snapshot().unwrap().view.extent.size);
}

#[test]
fn a_session_renders_at_its_maps_pixel_ratio() {
    let runtime = runtime();
    let options = MapOptions {
        map: mln_engine::map::MapOptions { size: SIZE, scale_factor: 2.0, ..Default::default() },
        ..Default::default()
    };
    let map = map_with(&runtime, options);
    wait(|r| map.set_style_json(solid_style("#ff0000"), r));
    let session = attach(&map);
    assert_eq!(2.0, session.render_snapshot().unwrap().unwrap().extent.scale_factor);
    render_until_idle(&map, &session);
    assert_eq!([255, 0, 0, 255], center_pixel(&session, Size::new(128, 128)));
}

// A window that moves to a display of another density keeps its session.
#[test]
fn a_resize_changes_the_scale_factor_of_the_map_and_its_next_session() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);
    let invalid =
        |scale_factor| session.resize(LogicalExtent::new(SIZE, scale_factor), Reply::ignore()).unwrap_err().kind();
    assert_eq!(ErrorKind::InvalidArgument, invalid(0.0));
    assert_eq!(ErrorKind::InvalidArgument, invalid(f64::NAN));
    assert_eq!(ErrorKind::InvalidArgument, invalid(1e9));
    assert_eq!(1.0, map.scale_factor());
    assert_eq!(1.0, session.render_snapshot().unwrap().unwrap().extent.scale_factor);

    wait(|r| session.resize(LogicalExtent::new(Size::new(32, 16), 2.5), r));
    assert_eq!(LogicalExtent::new(Size::new(32, 16), 2.5), session.render_snapshot().unwrap().unwrap().extent);
    assert_eq!(2.5, map.scale_factor());
    demand(&session, DemandMode::Force, 1);
    assert_eq!(2.5, session.take_one().view.unwrap().extent.scale_factor);
    assert_eq!([255, 0, 0, 255], center_pixel(&session, Size::new(80, 40)));

    // A resize that keeps the scale factor, and a new target, keep it too.
    wait(|r| session.resize(LogicalExtent::new(Size::new(16, 16), 2.5), r));
    demand(&session, DemandMode::Force, 2);
    assert_eq!(2.5, session.take_one().view.unwrap().extent.scale_factor);
    let prev_gen = session.render_snapshot().unwrap().unwrap().generation;
    wait(|r| session.detach_target(r));
    let next = attach(&map);
    let next_snapshot = next.render_snapshot().unwrap().unwrap();
    assert_eq!(2.5, next_snapshot.extent.scale_factor);
    assert!(next_snapshot.generation > prev_gen);
    render_until_idle(&map, &next);
    assert_eq!([255, 0, 0, 255], center_pixel(&next, Size::new(160, 160)));
}

#[test]
fn a_core_detach_waits_for_an_accepted_resize() {
    let runtime = runtime();
    let map = red_map(&runtime);
    for while_attaching in [false, true] {
        if !while_attaching {
            wait(|r| map.attach_target(offscreen(SIZE), AttachOptions::default(), r));
        }
        let open = hold_runtime(&map);
        if while_attaching {
            map.attach_target(offscreen(SIZE), AttachOptions::default(), Reply::ignore()).unwrap();
        }
        let extent = LogicalExtent::new(Size::new(96, 80), 1.0);
        let resized = start(|r| map.resize(extent, r));
        let detached = start(|r| map.detach_target(r));
        drop(open);
        detached.wait().unwrap();
        resized.try_recv().unwrap().unwrap();
        assert_eq!(extent, map.render_snapshot().unwrap().unwrap().extent);
    }
}

#[test]
fn work_sent_after_a_resize_waits_for_it() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    let before = session.render_snapshot().unwrap().unwrap().generation;
    // The resize runs on the map's thread first, and the barrier waits for
    // it to reach the session.
    let open = hold_runtime(&map);
    session.resize(LogicalExtent::new(Size::new(96, 80), 1.0), Reply::ignore()).unwrap();
    let barrier = start(|r| session.render_barrier(r));
    drop(open);
    barrier.wait().unwrap();
    let snapshot = session.render_snapshot().unwrap().unwrap();
    assert_eq!(Size::new(96, 80), snapshot.extent.size);
    assert_eq!(before + 1, snapshot.generation);
}

/// A barrier's reply runs on the target's thread every time, and a failed send
/// drops the reply without running its callback.
#[test]
fn reply_delivers_on_the_sessions_thread() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    let sender = std::thread::current().id();
    for _ in 0..50 {
        let (sent, received) = channel();
        session
            .render_barrier(Reply::callback(move |result| {
                sent.send((result, std::thread::current().id())).unwrap();
            }))
            .unwrap();
        let (result, thread) = received.recv().unwrap();
        result.unwrap();
        assert_ne!(sender, thread);
    }
    wait(|r| session.detach_target(r));
    // A failed send runs no callback.
    let ran = Arc::new(AtomicBool::new(false));
    let callback_ran = Arc::clone(&ran);
    let error =
        session.render_barrier(Reply::callback(move |_| callback_ran.store(true, Ordering::SeqCst))).unwrap_err();
    assert_eq!(ErrorKind::InvalidState, error.kind());
    assert!(!ran.load(Ordering::SeqCst));
}

/// An attach, resize, detach or release on a core worker delivers its reply on
/// the target's thread every time.
#[test]
fn lifecycle_replies_deliver_on_the_sessions_thread() {
    let runtime = runtime();
    let sender = std::thread::current().id();
    let (sent, received) = channel();
    let delivered = move |name: &'static str| {
        let sent = sent.clone();
        move |result: Result<(), mln_runtime::Error>| sent.send((name, result, std::thread::current().id())).unwrap()
    };
    let check = || {
        let (name, result, thread) = received.recv().unwrap();
        result.unwrap_or_else(|error| panic!("{name}: {error:?}"));
        assert_ne!(sender, thread, "{name} ran on the sending thread");
    };
    for round in 0..4 {
        let map = red_map(&runtime);
        map.attach_target(offscreen(SIZE), AttachOptions::default(), Reply::callback(delivered("attach"))).unwrap();
        assert!(map.target_id().is_some());
        check();
        for step in 1..=2 {
            let extent = LogicalExtent::new(Size::new(SIZE.width + step, SIZE.height), 1.0);
            let resized = delivered("resize");
            map.resize(extent, Reply::callback(move |result| resized(result.map(drop)))).unwrap();
            check();
        }
        // Detached on even rounds, and released attached on odd ones.
        if round % 2 == 0 {
            map.detach_target(Reply::callback(delivered("detach"))).unwrap();
        } else {
            map.release(Reply::callback(delivered("release"))).unwrap();
        }
        check();
    }
}

// MARK: - Lifecycle

#[test]
fn attaching_sizes_the_map_and_holds_it() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let _session = attach(&map);
    assert_eq!(SIZE, map.snapshot().unwrap().view.extent.size);

    let second = map.attach_target(offscreen(SIZE), AttachOptions::default(), Reply::ignore()).unwrap_err();
    assert_eq!(ErrorKind::InvalidState, second.kind());
    let resized = Size::new(32, 48);
    wait(|r| map.resize(LogicalExtent::new(resized, 1.0), r));
    assert_eq!(resized, map.snapshot().unwrap().view.extent.size);
    assert_eq!(resized, map.render_snapshot().unwrap().unwrap().extent.size);

    wait(|r| map.detach_target(r));
    let _other = attach(&map);
    wait(|r| map.release(r));
}

#[test]
fn disposing_a_map_tears_down_its_target_too() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let _session = attach(&map);
    let disposed = start(|r| map.dispose(r));
    assert_eq!(ErrorKind::InvalidState, map.snapshot().unwrap_err().kind());
    assert_eq!(ErrorKind::InvalidState, map.dispose(Reply::ignore()).unwrap_err().kind());
    assert_eq!(ErrorKind::InvalidState, map.demand_frame(FrameDemand::new(DemandMode::Force, 1)).unwrap_err().kind());
    disposed.wait().unwrap();
    wait(|r| runtime.release(r));
}

#[test]
fn attach_rejects_an_empty_target() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let empty = map.attach_target(offscreen(Size::new(0, 64)), AttachOptions::default(), Reply::ignore()).unwrap_err();
    assert_eq!(ErrorKind::InvalidArgument, empty.kind());
    // It didn't leave the map with a target.
    drop(attach(&map));
}

#[test]
fn a_barrier_sent_while_attaching_completes_after_the_attach() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let open = hold_runtime(&map);
    let (tx, rx) = channel();
    let attached = tx.clone();
    map.attach_target(
        offscreen(SIZE),
        AttachOptions::default(),
        Reply::callback(move |result| {
            let _ = attached.send(result.map(|()| "attach"));
        }),
    )
    .unwrap();
    map.render_barrier(Reply::callback(move |result| {
        let _ = tx.send(result.map(|()| "barrier"));
    }))
    .unwrap();
    drop(open);
    assert_eq!("attach", rx.recv().unwrap().unwrap());
    assert_eq!("barrier", rx.recv().unwrap().unwrap());
}

#[test]
fn a_demand_made_while_attaching_renders_after_the_attach() {
    let runtime = runtime();
    let map = red_map(&runtime);
    // The held thread binds the session only after the demand reached it.
    let open = hold_runtime(&map);
    let frame_wakes = Count::default();
    let options = AttachOptions { frame_wake: Some(frame_wakes.wake()), ..AttachOptions::default() };
    let (sender, completed) = channel();
    let drained = map.clone();
    map.attach_target(
        offscreen(SIZE),
        options,
        Reply::callback(move |result| {
            let _ = sender.send(result.map(|()| drained.drain_frame_results().unwrap().len()));
        }),
    )
    .unwrap();
    demand(&map, DemandMode::Force, 5);
    drop(open);
    // The attach completes before the demand renders.
    assert_eq!(0, completed.recv().unwrap().unwrap());
    let mut results = Vec::new();
    until(&frame_wakes, || {
        results.extend(map.drain_frame_results().unwrap());
        !results.is_empty()
    });
    assert_eq!(1, results.len(), "{results:?}");
    let result = &results[0];
    assert_eq!((DemandOrigin::Host(5), FrameDisposition::Rendered), (result.origin, result.disposition));
}

#[test]
fn a_detached_session_frees_its_map_and_refuses_work() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    wait(|r| session.detach_target(r));
    assert_eq!(RenderSessionState::Detached, session.render_snapshot().unwrap().unwrap().state);

    let refused = |error: mln_runtime::Error| assert_eq!(ErrorKind::InvalidState, error.kind());
    refused(session.demand_frame(FrameDemand::default()).unwrap_err());
    refused(session.render_barrier(Reply::ignore()).unwrap_err());
    refused(session.reduce_memory_use(Reply::ignore()).unwrap_err());
    refused(session.clear_data(Reply::ignore()).unwrap_err());
    refused(session.read_texture(Reply::ignore()).unwrap_err());
    refused(session.detach_target(Reply::ignore()).unwrap_err());
    refused(session.abandon_target().unwrap_err());
    assert_eq!(RenderSessionState::Detached, session.render_snapshot().unwrap().unwrap().state);

    let _other = attach(&map);
    wait(|r| map.release(r));
    refused(map.render_snapshot().unwrap_err());
    refused(map.dispose(Reply::ignore()).unwrap_err());
}

#[test]
fn a_core_target_can_be_abandoned_while_publishing_its_claim() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let error = wait_err(|reply| {
        map.attach_target_with(
            offscreen(SIZE),
            AttachOptions::default(),
            |_, _| {
                assert_eq!(0, map.abandon_target().unwrap());
            },
            reply,
        )
    });
    assert_eq!(ErrorKind::TargetLost, error.kind());
    let next = attach(&map);
    wait(|r| next.detach_target(r));
}

#[test]
fn abandon_ends_pending_work_and_frees_the_map_at_once() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);
    demand(&session, DemandMode::WaitForUpdate, 9);
    wait(|r| session.read_texture(r));

    session.abandon_target().unwrap();
    assert_eq!(RenderSessionState::Abandoned, session.render_snapshot().unwrap().unwrap().state);
    let result = session.take_one();
    assert_eq!((DemandOrigin::Host(9), FrameDisposition::TargetNotReady), (result.origin, result.disposition));
    assert_eq!(ErrorKind::InvalidState, session.demand_frame(FrameDemand::default()).unwrap_err().kind());
    assert_eq!(ErrorKind::InvalidState, session.abandon_target().unwrap_err().kind());

    let other = attach(&map);
    render_until_idle(&map, &other);
}

#[test]
fn an_abandon_from_a_completion_that_the_worker_delivers_is_busy() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    demand(&session, DemandMode::Force, 1);
    session.take_one();
    let (sender, receiver) = channel();
    let abandoned = session.clone();
    session
        .reduce_memory_use(Reply::callback(move |result| {
            let _ = sender.send((result, abandoned.abandon_target().map_err(|error| error.kind())));
        }))
        .unwrap();
    let (result, abandon) = receiver.recv().unwrap();
    result.unwrap();
    assert_eq!(Err(ErrorKind::Busy), abandon);
    assert_eq!(RenderSessionState::Attached, session.render_snapshot().unwrap().unwrap().state);
    // Off the worker's thread, the abandon waits for its call.
    session.abandon_target().unwrap();
}

#[test]
fn an_abandon_that_keeps_graphics_counts_the_renderer_and_its_backend() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    demand(&session, DemandMode::Force, 1);
    session.take_one();
    demand(&session, DemandMode::WaitForUpdate, 2);

    assert_eq!(2, session.abandon_target_keeping_graphics().unwrap());
    assert_eq!(RenderSessionState::Abandoned, session.render_snapshot().unwrap().unwrap().state);
    let result = session.take_one();
    assert_eq!((DemandOrigin::Host(2), FrameDisposition::TargetNotReady), (result.origin, result.disposition));
    assert_eq!(ErrorKind::InvalidState, session.abandon_target_keeping_graphics().unwrap_err().kind());

    let other = attach(&map);
    render_until_idle(&map, &other);
}

#[test]
fn a_map_dispose_that_keeps_graphics_releases_the_map_at_once() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    demand(&session, DemandMode::Force, 1);
    session.take_one();

    wait(|r| map.dispose_keeping_graphics(r));
    assert_eq!(ErrorKind::InvalidState, map.render_snapshot().unwrap_err().kind());
    assert_eq!(ErrorKind::InvalidState, map.dispose_keeping_graphics(Reply::ignore()).unwrap_err().kind());

    // A map whose target detached already is only released.
    let other_map = red_map(&runtime);
    let other = attach(&other_map);
    render_until_idle(&other_map, &other);
    wait(|r| other.detach_target(r));
    wait(|r| other_map.dispose_keeping_graphics(r));
    wait(|r| runtime.release(r));
}

#[test]
fn work_queued_before_an_abandon_completes_as_target_lost() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    let open = hold_runtime(&map);
    let extent = map.snapshot().unwrap().view.extent;
    // The resize waits on the held runtime queue while another thread marks
    // the session abandoned and waits for teardown once the queue unblocks.
    let resized = start(|r| session.resize(LogicalExtent::new(Size::new(32, 32), 1.0), r));
    let abandoning = session.clone();
    let abandoned = std::thread::spawn(move || abandoning.abandon_target().unwrap());
    eventually(|| session.render_snapshot().unwrap().unwrap().state == RenderSessionState::Abandoned);
    drop(open);
    abandoned.join().unwrap();
    assert_eq!(ErrorKind::TargetLost, resized.wait().unwrap_err().kind());
    assert_eq!(extent, map.snapshot().unwrap().view.extent);
}

#[test]
fn dropping_the_last_map_handle_detaches_its_target_and_frees_the_runtime() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    drop((session, map));
    wait(|r| runtime.release(r));
}

#[test]
fn maintenance_work_runs_in_order_with_frames() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    demand(&session, DemandMode::Force, 1);
    wait(|r| session.reduce_memory_use(r));
    assert_eq!(1, session.drain_frame_results().unwrap().len());
    wait(|r| session.clear_data(r));
    demand(&session, DemandMode::IfChanged, 2);
    wait(|r| session.read_texture(r));
    let result = session.drain_frame_results().unwrap();
    assert_eq!(1, result.len());
    assert_eq!((DemandOrigin::Host(2), FrameDisposition::Rendered), (result[0].origin, result[0].disposition));
    assert_eq!(ErrorKind::Unsupported, session.release_target(Reply::ignore()).unwrap_err().kind());
}

#[test]
fn maintenance_work_waits_behind_a_demand_for_map_commands() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    render_until_idle(&map, &session);
    let open = hold_runtime(&map);
    let zoomed = zoom(&map, 2.0);
    demand(&session, DemandMode::Force, 1);
    // The work completes once the demand rendered, which waits for the zoom
    // that the held runtime hasn't applied yet.
    let (sender, receiver) = channel();
    let drained = session.clone();
    session
        .reduce_memory_use(Reply::callback(move |result| {
            let _ = sender.send((result, drained.drain_frame_results().unwrap()));
        }))
        .unwrap();
    drop(open);
    zoomed.wait().unwrap();
    let (result, results) = receiver.recv().unwrap();
    result.unwrap();
    assert_eq!(1, results.len(), "{results:?}");
    assert_eq!((DemandOrigin::Host(1), FrameDisposition::Rendered), (results[0].origin, results[0].disposition));
}

// MARK: - Still images

#[test]
fn a_static_map_renders_still_images() {
    let runtime = runtime();
    let map = solid_map(&runtime, MapMode::Static, "#ff0000");
    let session = attach(&map);

    wait(|r| map.request_still_image(r));
    let results = session.drain_frame_results().unwrap();
    let last = results.last().unwrap();
    assert_eq!((DemandOrigin::StillImage, FrameDisposition::Rendered), (last.origin, last.disposition));
    assert_eq!([255, 0, 0, 255], center_pixel(&session, SIZE));

    wait(|r| map.set_style_json(solid_style("#00ff00"), r));
    wait(|r| map.request_still_image(r));
    assert_eq!([0, 255, 0, 255], center_pixel(&session, SIZE));
}

#[test]
fn a_tile_map_session_resizes_between_still_images() {
    let runtime = runtime();
    let map = solid_map(&runtime, MapMode::Tile, "#ff0000");
    let session = attach(&map);
    wait(|r| map.request_still_image(r));
    let size = Size::new(96, 48);
    wait(|r| session.resize(LogicalExtent::new(size, 1.0), r));
    wait(|r| map.request_still_image(r));
    assert_eq!([255, 0, 0, 255], center_pixel(&session, size));
}

#[test]
fn a_still_image_waits_for_a_session() {
    let runtime = runtime();
    let map = solid_map(&runtime, MapMode::Static, "#ff0000");
    let still = start(|r| map.request_still_image(r));
    // A read behind the request.
    wait(|r| map.camera(r));
    assert!(still.try_recv().is_err());
    let session = attach(&map);
    still.wait().unwrap();
    assert_eq!([255, 0, 0, 255], center_pixel(&session, SIZE));
}

#[test]
fn a_still_image_fails_on_a_continuous_map_or_inside_a_command_group() {
    let runtime = runtime();
    let map = red_map(&runtime);
    assert_eq!(ErrorKind::InvalidState, map.request_still_image(Reply::ignore()).unwrap_err().kind());
    let map = map_in_mode(&runtime, MapMode::Static);
    wait(|r| map.begin_command_group(r));
    assert_eq!(ErrorKind::InvalidState, wait_err(|r| map.request_still_image(r)).kind());
    wait(|r| map.end_command_group(r));
}

#[test]
fn map_release_cancels_the_pending_still_image() {
    let runtime = runtime();
    // The image waits for a session.
    let map = solid_map(&runtime, MapMode::Static, "#ff0000");
    let pending = start(|r| map.request_still_image(r));
    assert_eq!(ErrorKind::InvalidState, wait_err(|r| map.request_still_image(r)).kind());
    wait(|r| map.release(r));
    assert_eq!(ErrorKind::Cancelled, pending.wait().unwrap_err().kind());
}

/// One vector source with one tile at zoom 0, which a still image of a
/// 64 by 64 map needs.
const TILED_STYLE: &str = r##"{"version":8,"sources":{"tiles":{"type":"vector","tiles":["custom://tiles/{z}/{x}/{y}.pbf"],"minzoom":0,"maxzoom":0}},"layers":[{"id":"bg","type":"background","paint":{"background-color":"#ff0000"}},{"id":"fill","type":"fill","source":"tiles","source-layer":"any"}]}"##;

/// A tile without content, which loads as an empty tile.
fn empty_tile() -> Response {
    Response::no_content()
}

/// A static map of `TILED_STYLE` whose provider holds the first tile
/// request, so that a still image waits for the test to answer it, and
/// answers every later one with an empty tile.
struct HeldTile {
    map: Map,
    held: Arc<Mutex<Option<ResourceRequest>>>,
    requests: Count,
}

impl HeldTile {
    fn new(runtime: &Runtime) -> HeldTile {
        let held = Arc::new(Mutex::new(None));
        let requests = Count::default();
        let (holder, counter) = (Arc::clone(&held), requests.clone());
        wait(|r| {
            runtime.set_resource_provider(
                move |request: ResourceRequest| {
                    // Counted under the lock, so that a test that sees the first
                    // request counted finds it held once it takes the lock.
                    let mut held = holder.lock();
                    let first = counter.get() == 0;
                    counter.add();
                    if first {
                        *held = Some(request);
                    } else {
                        drop(held);
                        // A request that the renderer cancelled meanwhile takes no
                        // answer.
                        let _ = request.respond(empty_tile());
                    }
                },
                r,
            )
        });
        let map = map_in_mode(runtime, MapMode::Static);
        wait(|r| map.set_style_json(TILED_STYLE, r));
        HeldTile { map, held, requests }
    }

    /// Waits until the renderer has asked for the tile `count` times.
    fn wait_for_requests(&self, count: usize) {
        self.requests.wait_for(count);
    }

    /// Answers the held request with an empty tile, unless the renderer
    /// cancelled it.
    fn answer(&self) {
        let request = self.held.lock().take();
        if let Some(request) = request {
            let _ = request.respond(empty_tile());
        }
    }
}

fn origins_and_dispositions(results: &[FrameResult]) -> Vec<(DemandOrigin, FrameDisposition)> {
    results.iter().map(|result| (result.origin, result.disposition)).collect()
}

#[test]
fn a_still_image_waits_for_the_next_session() {
    let runtime = runtime();
    let held = HeldTile::new(&runtime);
    let still = start(|r| held.map.request_still_image(r));
    let first = attach(&held.map);
    held.wait_for_requests(1);
    wait(|r| first.detach_target(r));
    let ended = first.drain_frame_results().unwrap();
    assert_eq!(vec![(DemandOrigin::StillImage, FrameDisposition::TargetNotReady)], origins_and_dispositions(&ended));
    assert!(still.try_recv().is_err());

    // The detach cancelled the held request, so the next session's renderer
    // asks for the tile again, and gets an empty one.
    let second = attach(&held.map);
    still.wait().unwrap();
    let rendered = second.drain_frame_results().unwrap();
    assert_eq!(vec![(DemandOrigin::StillImage, FrameDisposition::Rendered)], origins_and_dispositions(&rendered));
    assert_eq!([255, 0, 0, 255], center_pixel(&second, SIZE));
    held.answer();
}

#[test]
fn a_barrier_ends_a_still_image_demand_until_the_next() {
    let runtime = runtime();
    let held = HeldTile::new(&runtime);
    let session = attach(&held.map);
    let still = start(|r| held.map.request_still_image(r));
    held.wait_for_requests(1);
    wait(|r| session.render_barrier(r));
    let ended = session.take_one();
    assert_eq!((DemandOrigin::StillImage, FrameDisposition::NoUpdate), (ended.origin, ended.disposition));
    assert!(still.try_recv().is_err());

    // The demand that the barrier made again renders the image once the
    // tile loads.
    held.answer();
    still.wait().unwrap();
    let rendered = session.drain_frame_results().unwrap();
    assert_eq!(vec![(DemandOrigin::StillImage, FrameDisposition::Rendered)], origins_and_dispositions(&rendered));
}

#[test]
fn host_demands_and_a_still_image_demand_never_replace_each_other() {
    let runtime = runtime();
    let held = HeldTile::new(&runtime);
    let session = attach(&held.map);
    let still = start(|r| held.map.request_still_image(r));
    held.wait_for_requests(1);
    demand(&session, DemandMode::WaitForUpdate, 7);
    held.answer();
    still.wait().unwrap();
    // Each demand ends once, with a result of its own, and the image's frame
    // draws the map. How the host's demand ends depends on what it finds
    // when the session evaluates it, which can happen only after the map has
    // applied the still image's command:
    // - Usually the image's frame has shown the latest update, and a static
    //   map publishes another only for its next still image, so the demand
    //   waits until the barrier ends it with no update.
    // - The map may publish an update that the session hasn't served the
    //   image with yet: the demand draws it first. While the tile is still
    //   held, that frame shows nothing, and the demand ends with no update;
    //   once the tile has loaded, the demand's frame draws the map.
    wait(|r| session.render_barrier(r));
    let results = origins_and_dispositions(&session.take_results(2));
    assert!(
        results.contains(&(DemandOrigin::StillImage, FrameDisposition::Rendered))
            && results.iter().any(|entry| matches!(
                entry,
                (DemandOrigin::Host(7), FrameDisposition::NoUpdate | FrameDisposition::Rendered)
            )),
        "{results:?}"
    );
}

#[test]
fn a_still_image_that_fails_ends_its_demand() {
    let runtime = runtime();
    wait(|r| {
        runtime.set_resource_provider(
            |request: ResourceRequest| {
                let error = ResourceError::new(Reason::Other, "no tile here");
                let _ = request.respond(Response::error(error));
            },
            r,
        )
    });
    let map = map_in_mode(&runtime, MapMode::Static);
    wait(|r| map.set_style_json(TILED_STYLE, r));
    let session = attach(&map);
    assert_eq!(ErrorKind::Failed, wait_err(|r| map.request_still_image(r)).kind());
    let ended = session.take_one();
    assert_eq!((DemandOrigin::StillImage, FrameDisposition::NoUpdate), (ended.origin, ended.disposition));
    assert_eq!(ErrorKind::InvalidState, wait_err(|r| session.read_texture(r)).kind());
}

// MARK: - The tile cache

/// One vector source with tiles up to zoom 14.
const TILE_CACHE_STYLE: &str = r#"{"version":8,"sources":{"tiles":{"type":"vector","tiles":["custom://tiles/{z}/{x}/{y}.pbf"],"minzoom":0,"maxzoom":14}},"layers":[{"id":"lines","type":"line","source":"tiles","source-layer":"any"}]}"#;

/// Serves empty tiles that are fresh for years, so a request for a tile that
/// the map kept only revalidates it. It counts the other requests, the
/// loads, and holds them while the test says so.
#[derive(Clone, Default)]
struct TileServer {
    loads: Arc<AtomicUsize>,
    /// The loads that wait, or `None` while the server answers at once.
    held: Arc<Mutex<Option<Vec<ResourceRequest>>>>,
}

impl TileServer {
    fn answer(request: ResourceRequest, revalidation: bool) {
        let caching = Caching { expires: Some(Timestamp::from_secs(4_102_444_800)), ..Caching::default() };
        let mut response = if revalidation { Response::not_modified() } else { empty_tile() };
        response.caching = caching;
        let _ = request.respond(response);
    }

    fn serve(&self, request: ResourceRequest) {
        let revalidation = request.resource().prior.as_ref().is_some_and(|p| p.caching.expires.is_some());
        if request.resource().kind == Kind::Tile && !revalidation {
            self.loads.fetch_add(1, Ordering::SeqCst);
            if let Some(held) = self.held.lock().as_mut() {
                return held.push(request);
            }
        }
        TileServer::answer(request, revalidation);
    }

    fn hold(&self) {
        *self.held.lock() = Some(Vec::new());
    }

    fn release(&self) {
        let held = self.held.lock().take();
        for request in held.unwrap_or_default() {
            TileServer::answer(request, false);
        }
    }
}

/// Whether `event` reports that the map looked for a tile of zoom 0 in the
/// cache, as it does once the tiles of a view fall back on their parents all
/// the way up.
fn looked_up_zoom_0(event: &RuntimeEvent) -> bool {
    matches!(
        &event.kind,
        RuntimeEventKind::Map(MapEvent::TileAction { op: TileOperation::RequestedFromCache, id, .. })
            if id.canonical.z == 0
    )
}

/// Renders still images of a view, of a view elsewhere, and of the first
/// view again, and returns how many tiles the first image loads and how many
/// the last one does. The ambient cache is off, so a tile that the map let
/// go loads again. The tiles of the first two views load only once the map
/// has looked for their parents in the cache, up to zoom 0: as with tiles
/// that take a while to load, the map then holds many tiles that load
/// nothing.
fn render_and_return(tile_cache_enabled: Option<bool>) -> (usize, usize) {
    let runtime = runtime();
    wait(|r| runtime.set_maximum_ambient_cache_size(0, r));
    let server = TileServer::default();
    let serving = server.clone();
    wait(|r| runtime.set_resource_provider(move |request: ResourceRequest| serving.serve(request), r));
    let size = Size::new(256, 256);
    let mut options = MapOptions {
        map: mln_engine::map::MapOptions { size, map_mode: MapMode::Static, ..Default::default() },
        ..Default::default()
    };
    if let Some(enabled) = tile_cache_enabled {
        options.map.tile_cache_enabled = enabled;
    }
    let map = map_with(&runtime, options);
    wait(|r| map.set_style_json(TILE_CACHE_STYLE, r));
    wait(|r| map.attach_target(offscreen(size), AttachOptions::default(), r));
    let render_at = |latitude: f64, longitude: f64, fall_back: bool| {
        let camera = CameraOptions {
            center: Some(LatLng::new(latitude, longitude).unwrap()),
            zoom: Some(10.0),
            ..CameraOptions::default()
        };
        wait(|r| map.update_camera(CameraUpdate { camera, ..CameraUpdate::default() }, r));
        let log = fall_back.then(|| {
            server.hold();
            EventLog::install(&runtime)
        });
        let still = start(|r| map.request_still_image(r));
        if let Some(log) = log {
            log.wait_for(looked_up_zoom_0);
            server.release();
        }
        still.wait().unwrap();
        server.loads.load(Ordering::SeqCst)
    };
    let first = render_at(0.0, 0.0, true);
    let elsewhere = render_at(40.0, 100.0, true);
    let returning = render_at(0.0, 0.0, false) - elsewhere;
    (first, returning)
}

/// A map keeps the tiles that left its view, by default, unless its tile
/// cache is off: then it loads them again.
#[test]
fn a_map_keeps_the_tiles_that_left_the_view_unless_its_tile_cache_is_off() {
    for (tile_cache_enabled, keeps) in [(None, true), (Some(true), true), (Some(false), false)] {
        let (first, returning) = render_and_return(tile_cache_enabled);
        assert!(first > 0);
        assert_eq!(if keeps { 0 } else { first }, returning, "{tile_cache_enabled:?}");
    }
}

// MARK: - Queries

/// Two points on the center row, "west" at x 18 and "east" at x 46, which
/// the "circles" layer draws, and a clustered source of three points close
/// together, which no layer draws.
const QUERY_STYLE: &str = r#"{
  "version": 8,
  "sources": {
    "points": {"type": "geojson", "data": {"type": "FeatureCollection", "features": [
      {"type": "Feature", "id": 1, "properties": {"name": "west"}, "geometry": {"type": "Point", "coordinates": [-10, 0]}},
      {"type": "Feature", "id": 2, "properties": {"name": "east"}, "geometry": {"type": "Point", "coordinates": [10, 0]}}
    ]}},
    "clustered": {"type": "geojson", "cluster": true, "clusterMaxZoom": 5, "data": {"type": "FeatureCollection", "features": [
      {"type": "Feature", "properties": {"n": 1}, "geometry": {"type": "Point", "coordinates": [0, 0]}},
      {"type": "Feature", "properties": {"n": 2}, "geometry": {"type": "Point", "coordinates": [0.01, 0]}},
      {"type": "Feature", "properties": {"n": 3}, "geometry": {"type": "Point", "coordinates": [0, 0.01]}}
    ]}}
  },
  "layers": [
    {"id": "circles", "type": "circle", "source": "points", "paint": {"circle-radius": 4}},
    {"id": "clusters", "type": "circle", "source": "clustered", "paint": {"circle-radius": 2, "circle-opacity": 0}}
  ]
}"#;

/// A session of a map at zoom 0 around (0, 0) that has drawn `QUERY_STYLE`
/// with every source loaded.
fn query_session(runtime: &Runtime) -> (Map, Session) {
    styled_query_session(runtime, QUERY_STYLE, |session| {
        wait(|r| session.query_source_features("points", SourceQueryOptions::default(), r)).len() == 2
    })
}

/// A session of a map at zoom 0 around (0, 0) that has drawn `style` with
/// every source loaded, for which `ready` holds.
fn styled_query_session(runtime: &Runtime, style: &str, ready: impl Fn(&Map) -> bool) -> (Map, Session) {
    let map = map_in_mode(runtime, MapMode::Continuous);
    wait(|r| map.set_style_json(style, r));
    wait(|r| {
        map.update_camera(
            CameraUpdate {
                camera: CameraOptions { zoom: Some(0.0), center: Some(LatLng::default()), ..Default::default() },
                ..Default::default()
            },
            r,
        )
    });
    let session = attach(&map);
    render_until_idle(&map, &session);
    assert!(ready(&session), "the sources loaded without the features");
    (map, session)
}

/// Two fill layers of different sources and two of one source, all drawing
/// the whole view, in the order back, middle, front, top.
const OVERLAPPING_STYLE: &str = r##"{
  "version": 8,
  "sources": {
    "back": {"type": "geojson", "data": {"type": "Feature", "properties": {"name": "back"},
      "geometry": {"type": "Polygon", "coordinates": [[[-170, -80], [170, -80], [170, 80], [-170, 80], [-170, -80]]]}}},
    "front": {"type": "geojson", "data": {"type": "Feature", "properties": {"name": "front"},
      "geometry": {"type": "Polygon", "coordinates": [[[-170, -80], [170, -80], [170, 80], [-170, 80], [-170, -80]]]}}}
  },
  "layers": [
    {"id": "back", "type": "fill", "source": "back", "paint": {"fill-color": "#0000ff"}},
    {"id": "middle", "type": "fill", "source": "front", "paint": {"fill-color": "#00ff00"}},
    {"id": "front", "type": "fill", "source": "front", "paint": {"fill-color": "#ff0000"}},
    {"id": "top", "type": "fill", "source": "back", "paint": {"fill-color": "#ffff00"}}
  ]
}"##;

#[test]
fn rendered_queries_return_the_front_layer_first() {
    let runtime = runtime();
    let layers = |session: &Map, options| -> Vec<String> {
        let center = RenderedQueryGeometry::Point(ScreenCoordinate::new(32.0, 32.0));
        wait(|r| session.query_rendered_features(center, options, r)).into_iter().map(|feature| feature.layer).collect()
    };
    let (_map, session) = styled_query_session(&runtime, OVERLAPPING_STYLE, |session| {
        layers(session, RenderedQueryOptions::default()).len() == 4
    });

    assert_eq!(["top", "front", "middle", "back"], layers(&session, RenderedQueryOptions::default()).as_slice());
    // The order of the requested layers doesn't matter.
    let back_then_front = RenderedQueryOptions::new(Some(vec!["back".into(), "front".into()]), None);
    assert_eq!(["front", "back"], layers(&session, back_then_front).as_slice());
}

/// A rendered query finds what the session's last frame drew, within the
/// target, and the session rejects bad geometry before it sends a query.
#[test]
fn rendered_queries_find_what_the_last_frame_drew_and_reject_bad_geometry() {
    let runtime = runtime();
    let (_map, session) = query_session(&runtime);
    let east = RenderedQueryGeometry::Point(ScreenCoordinate::new(46.0, 32.0));
    let hits = wait(|r| session.query_rendered_features(east, RenderedQueryOptions::default(), r));
    assert_eq!(1, hits.len(), "{hits:?}");
    assert_eq!(("circles", "points"), (hits[0].layer.as_str(), hits[0].source.as_str()));
    // A box past every edge covers the whole target, and one outside it
    // covers nothing.
    let beyond = RenderedQueryGeometry::Box {
        min: ScreenCoordinate::new(-4096.0, -4096.0),
        max: ScreenCoordinate::new(4096.0, 4096.0),
    };
    let circles = RenderedQueryOptions::new(Some(vec!["circles".into()]), None);
    assert_eq!(2, wait(|r| session.query_rendered_features(beyond, circles, r)).len());
    let line =
        RenderedQueryGeometry::LineString(vec![ScreenCoordinate::new(10.0, 32.0), ScreenCoordinate::new(26.0, 32.0)]);
    assert_eq!(1, wait(|r| session.query_rendered_features(line, RenderedQueryOptions::default(), r)).len());
    let outside =
        RenderedQueryGeometry::Box { min: ScreenCoordinate::new(100.0, 0.0), max: ScreenCoordinate::new(200.0, 64.0) };
    assert_eq!(wait(|r| session.query_rendered_features(outside, RenderedQueryOptions::default(), r)), Vec::new());

    let invalid = |geometry| {
        session.query_rendered_features(geometry, RenderedQueryOptions::default(), Reply::ignore()).unwrap_err().kind()
    };
    assert_eq!(ErrorKind::InvalidArgument, invalid(RenderedQueryGeometry::LineString(Vec::new())));
    assert_eq!(ErrorKind::InvalidArgument, invalid(RenderedQueryGeometry::Point(ScreenCoordinate::new(f64::NAN, 0.0))));
    let empty_source = session.query_source_features("", SourceQueryOptions::default(), Reply::ignore()).unwrap_err();
    assert_eq!(ErrorKind::InvalidArgument, empty_source.kind());
}

#[test]
fn cluster_queries_read_a_clustered_source_and_fail_with_the_kind_of_their_error() {
    let runtime = runtime();
    let (_map, session) = query_session(&runtime);
    let clusters = wait(|r| session.query_source_features("clustered", SourceQueryOptions::default(), r));
    let cluster_id = clusters
        .iter()
        .find_map(|feature| match feature.properties.get("cluster_id") {
            Some(mln_style::feature::Value::Uint(id)) => Some(*id as u32),
            Some(mln_style::feature::Value::Int(id)) => Some(*id as u32),
            Some(mln_style::feature::Value::Double(id)) => Some(*id as u32),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no cluster in {clusters:?}"));

    assert_ne!(
        wait(|r| session.cluster_children("clustered", cluster_id, r)),
        Vec::<mln_style::feature::Feature>::new()
    );
    assert_eq!(3, wait(|r| session.cluster_leaves("clustered", cluster_id, Page { limit: 10, offset: 0 }, r)).len());
    assert!(wait(|r| session.cluster_expansion_zoom("clustered", cluster_id, r)) > 0);

    assert_eq!(ErrorKind::NotFound, wait_err(|r| session.cluster_children("missing", cluster_id, r)).kind());
    assert_eq!(ErrorKind::InvalidArgument, wait_err(|r| session.cluster_children("points", cluster_id, r)).kind());
    assert_eq!(ErrorKind::NotFound, wait_err(|r| session.cluster_children("clustered", 0, r)).kind());
    // A limit of 0 still checks the cluster ID.
    assert_eq!(
        ErrorKind::NotFound,
        wait_err(|r| session.cluster_leaves("clustered", 0, Page { limit: 0, offset: 0 }, r)).kind()
    );
}

// MARK: - Panics

/// A layer whose drawing hits a bug.
struct PanickingLayer;

impl LendingHost for PanickingLayer {
    fn prerender(&self, _parameters: &mut lends::PrerenderParameters<'_>) {
        panic!("a bug in the library");
    }
}

#[test]
fn a_panic_on_the_sessions_thread_fails_the_session() {
    let runtime = lends::runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    wait(|r| lends::add_layer(&map, "panics", PanickingLayer, r));
    demand(&session, DemandMode::Force, 1);
    let result = session.take_one();
    assert_eq!((DemandOrigin::Host(1), FrameDisposition::Failed), (result.origin, result.disposition));
    let snapshot = session.render_snapshot().unwrap().unwrap();
    assert_eq!(RenderSessionState::Failed, snapshot.state);
    let failure = snapshot.failure.unwrap();
    assert_eq!(ErrorKind::Failed, failure.kind());
    assert!(failure.message().contains("a bug in the library"), "{failure:?}");
    // The target detaches as a failed one does, and the map and runtime go on.
    wait(|r| session.detach_target(r));
    wait(|r| map.request_repaint(r));
    wait(|r| map.release(r));
}

#[test]
fn a_runtime_that_a_panic_stopped_ends_the_work_of_its_sessions() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    let open = hold_runtime(&map);
    let panicked = start(|r| map.with_core(|_| panic!("a bug in the library"), r));
    // The map's side of the resize waits behind the panic, which drops it.
    let resized = start(|r| session.resize(LogicalExtent::new(Size::new(64, 64), 1.0), r));
    drop(open);
    assert_eq!(ErrorKind::Failed, panicked.wait().unwrap_err().kind());
    assert_eq!(ErrorKind::Cancelled, resized.wait().unwrap_err().kind());
    // The session's thread ends once it unbinds from the stopped map.
    session.abandon_target().unwrap();
    drop(session);
    wait(|r| map.release(r));
}

#[test]
fn a_runtime_panic_before_binding_cancels_the_attach_and_queued_work() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let open = hold_runtime(&map);
    let panicked = start(|r| map.with_core(|_| panic!("a bug in the library"), r));
    let attached = start(|r| map.attach_target(offscreen(SIZE), AttachOptions::default(), r));
    let barrier = start(|r| map.render_barrier(r));
    drop(open);

    assert_eq!(ErrorKind::Failed, panicked.wait().unwrap_err().kind());
    assert_eq!(ErrorKind::Cancelled, attached.wait().unwrap_err().kind());
    assert_eq!(ErrorKind::Cancelled, barrier.wait().unwrap_err().kind());
    wait(|r| map.detach_target(r));
    wait(|r| map.release(r));
    wait(|r| runtime.release(r));
}

/// A layer whose teardown hits a bug.
struct PanickingTeardown;

impl LendingHost for PanickingTeardown {
    fn deinitialize(&self) {
        panic!("a bug in the library");
    }
}

#[test]
fn a_panic_in_a_detach_still_detaches_the_session() {
    let runtime = lends::runtime();
    let map = red_map(&runtime);
    let session = attach(&map);
    wait(|r| lends::add_layer(&map, "panics", PanickingTeardown, r));
    demand(&session, DemandMode::Force, 1);
    assert_eq!(FrameDisposition::Rendered, session.take_one().disposition);
    wait(|r| session.detach_target(r));
    assert_eq!(RenderSessionState::Detached, session.render_snapshot().unwrap().unwrap().state);
    wait(|r| map.release(r));
}
