//! A continuous map that a test draws as a display does: a frame each time
//! the map has something new to draw, on a frame clock that the test holds
//! from the map's first frame on.
//! The clock moves on by one frame's time after each frame that animates,
//! so fades and transitions take as many frames on every machine, and the
//! test waits only on the map's wakes and events.

use std::cell::Cell;
use std::time::{Duration, Instant};

use mln_engine::camera::FrameClock;
use mln_engine::map::{MapEvent, MapMode, RenderFrameStatus};
use mln_runtime::{
    AttachOptions, DemandMode, FrameDisposition, FrameResult, Map, MapOptions, RenderTarget, Runtime, RuntimeEvent,
    RuntimeEventKind, RuntimeOptions,
};
#[cfg(has_native_webgpu)]
use mln_style::bitmap::PremultipliedImage;
use mln_style::size::Size;

use crate::support::{Count, EventLog, Session, TestRuntime, map_with, test_device, until, wait};

/// How far a continuous test map's held frame clock moves on after a frame
/// that animates.
const FRAME: Duration = Duration::from_millis(16);

/// Whether `event` reports that the map went idle.
pub(crate) fn is_idle(event: &RuntimeEvent) -> bool {
    matches!(event.kind, RuntimeEventKind::Map(MapEvent::Idle))
}

/// Sets the runtime's event handler to one that records the events, and
/// adds to the returned count after each batch.
fn record_events(runtime: &Runtime) -> (EventLog, Count) {
    let (events, signals) = (EventLog::default(), Count::default());
    let (recorder, signal) = (events.clone(), signals.clone());
    wait(|r| {
        runtime.set_event_handler(
            move |batch| {
                recorder.push(batch);
                signal.add();
            },
            r,
        )
    });
    (events, signals)
}

/// A runtime, a continuous map on it, and an offscreen render session that
/// draws the map on a held frame clock, with the runtime's events recorded.
pub(crate) struct Display {
    // The session before the map, and the map before the runtime.
    pub(crate) session: Session,
    pub(crate) map: Map,
    pub(crate) events: EventLog,
    _runtime: TestRuntime,
    /// The calls of the session's redraw wake.
    redraws: Count,
    /// Grows after each call of the session's redraw wake and each batch of
    /// the runtime's events.
    signals: Count,
    /// The map's held frame clock.
    clock: FrameClock,
    /// The calls of the redraw wake that a frame demanded since drew.
    redraws_drawn: Cell<usize>,
}

impl Display {
    /// A continuous map of `size`, drawn into an offscreen target on
    /// [`test_device`].
    pub(crate) fn new(size: Size) -> Display {
        let runtime = TestRuntime(Runtime::new(&RuntimeOptions::default()).expect("a runtime"));
        let map_options = MapOptions {
            map: mln_engine::map::MapOptions {
                size,
                map_mode: MapMode::Continuous,
                system_fonts: false,
                local_ideographs: false,
                ..Default::default()
            },
            ..MapOptions::default()
        };
        let map = map_with(&runtime, map_options);
        let target = RenderTarget::Offscreen { size, device: test_device() };
        Display::of(runtime, map, target)
    }

    /// `map`, a continuous map of `runtime`, drawn into `target`, with the
    /// runtime's events from now on recorded.
    pub(crate) fn of(runtime: TestRuntime, map: Map, target: RenderTarget) -> Display {
        let (events, signals) = record_events(&runtime);
        let clock = wait(|r| map.with_core(|core| core.frame_clock(), r));
        clock.hold(Some(Instant::now()));
        let redraws = Count::default();
        let attach = AttachOptions {
            // The redraw count grows before the signal that wakes a wait.
            redraw_wake: Some(signals.wake_after(Some(redraws.wake()))),
            ..AttachOptions::default()
        };
        let (session, attached) = Session::attach(&map, target, attach).expect("a render session");
        attached.wait().expect("the session attaches");
        let display =
            Display { session, map, events, _runtime: runtime, redraws, signals, clock, redraws_drawn: Cell::new(0) };
        display.frame(DemandMode::Force);
        display
    }

    /// Moves the held frame clock on by `duration`, and has the map show
    /// itself at the new time.
    fn advance(&self, duration: Duration) {
        self.clock.hold(Some(self.clock.held().expect("a held clock") + duration));
        wait(|r| self.map.request_repaint(r));
    }

    /// Lets go of the held frame clock: frame demands set it from then on,
    /// and the runtime schedules what the last frame waits for on the
    /// system's clock.
    pub(crate) fn release_clock(&self) {
        // A command, so that the runtime schedules the map's repaint then.
        wait(|r| self.map.with_core(|core| core.frame_clock().hold(None), r));
    }

    /// Loads the style from JSON text, and waits until it has parsed.
    #[track_caller]
    pub(crate) fn load_json(&self, json: &str) {
        wait(|r| self.map.set_style_json(json, r));
    }

    /// The pixels of the frame the session rendered last.
    #[cfg(has_native_webgpu)]
    #[track_caller]
    pub(crate) fn image(&self) -> PremultipliedImage {
        wait(|r| self.session.read_texture(r))
    }

    /// The status that the map reported for the frame of `result`, which
    /// rendered, once it reached the map's events: the renderer counts the
    /// session's frames as the session does.
    #[track_caller]
    fn frame_status(&self, result: &FrameResult) -> RenderFrameStatus {
        let drawn = result.frame_generation;
        assert!(drawn > 0, "the frame didn't render");
        let event = self.events.wait_for(|event| {
            matches!(&event.kind, RuntimeEventKind::Map(MapEvent::RenderFrameFinished(status))
                if u64::try_from(status.rendering_stats.num_frames) == Ok(drawn))
        });
        let RuntimeEventKind::Map(MapEvent::RenderFrameFinished(status)) = event.kind else {
            unreachable!("the event is the frame's status");
        };
        status
    }

    /// Demands a frame in `mode`, and waits for its result. For a frame
    /// that rendered, also waits for the status that the map reported for
    /// it.
    #[track_caller]
    pub(crate) fn frame(&self, mode: DemandMode) -> (FrameResult, Option<RenderFrameStatus>) {
        // The demand draws what the redraw wakes before it told of.
        self.redraws_drawn.set(self.redraws.get());
        let result = self.session.next_frame(mode);
        let status = (result.disposition == FrameDisposition::Rendered).then(|| self.frame_status(&result));
        (result, status)
    }

    /// Waits for an event from the `since`th on that `wanted` takes.
    #[cfg(has_native_webgpu)]
    pub(crate) fn wait_for_event<T>(&self, since: usize, mut wanted: impl FnMut(&RuntimeEvent) -> Option<T>) -> T {
        let mut found = None;
        self.events.wait_until(|events| {
            found = events.get(since..).and_then(|events| events.iter().find_map(&mut wanted));
            found.is_some()
        });
        found.expect("the wait ends with the event")
    }

    /// Draws the frames that the map asks for until it goes idle. Returns
    /// the statuses of the frames that rendered.
    ///
    /// A frame can show everything loaded with nothing left to animate
    /// while the map still works on a change in the background, such as
    /// new GeoJSON data: only the map's `Idle` says that no frame follows.
    #[track_caller]
    pub(crate) fn settle(&self) -> Vec<RenderFrameStatus> {
        let since = self.event_count();
        let mut statuses = Vec::new();
        loop {
            let mut redraw = false;
            until(&self.signals, || {
                redraw = self.redraws.get() > self.redraws_drawn.get();
                redraw || self.events.events()[since..].iter().any(is_idle)
            });
            if !redraw {
                return statuses;
            }
            let Some(status) = self.frame(DemandMode::IfChanged).1 else { continue };
            let animating = status.needs_repaint;
            statuses.push(status);
            if animating {
                self.advance(FRAME);
            }
        }
    }

    /// The number of events so far.
    pub(crate) fn event_count(&self) -> usize {
        self.events.events().len()
    }
}
