//! Shared gesture recognizer turning pointers, touch pinches, and deltas into
//! camera calls on a [`GestureCamera`].

use glam::DVec2;
use mln_style::unitbezier::UnitBezier;

use crate::camera::{
    AnchoredMomentum, AnimationOptions, CameraDelta, CameraMomentum, CameraOptions, CameraUpdate, CameraUpdateMode,
    CameraVelocity, GesturePhase, MomentumGlide, TransitionOutcome,
};
use crate::geo::ScreenCoordinate;
use crate::gestures::camera::{GestureCamera, PendingEnd};
use crate::gestures::input::{DragAction, Fling, GestureEvent, Input, Modes, NotchSource, PointerFlags, PointerKind};
use crate::gestures::notches::NotchWatch;
use crate::gestures::options::{Axis, GestureAnchor, GestureOptions, InvalidGestureOptions};
use crate::gestures::velocity::VelocityTracker;

/// CSS `ease` control points for discrete step eases and box zooms.
const EASE_X1: f64 = 0.25;
const EASE_Y1: f64 = 0.1;
const EASE_X2: f64 = 0.25;
const EASE_Y2: f64 = 1.0;
const EASE: UnitBezier = UnitBezier::new(EASE_X1, EASE_Y1, EASE_X2, EASE_Y2);
/// Window after a pinch drops to one finger during which the staged release
/// carries over and the remaining finger's lift motion is ignored.
const STAGED_RELEASE_MS: f64 = 100.0;
/// Time before two fingers decide they are not tilting when only one moves.
const PITCH_DECIDE_MS: f64 = 100.0;
/// Handle length for retargeted step eases preserving instantaneous slope.
const STEP_EASE_HANDLE: f64 = 0.27;
const STEP_EASE_DONE: f64 = 1e-9;
/// Maximum buffered moves kept while [`Mode::PendingDrag`] waits on the host.
const MAX_PENDING_MOVES: usize = 256;

/// Five camera motion channels: `[pan.x, pan.y, zoom, bearing, pitch]`.
const PARTS: usize = 5;
const PAN_X: usize = 0;
const PAN_Y: usize = 1;
const ZOOM: usize = 2;
const BEARING: usize = 3;
const PITCH: usize = 4;

type AnchoredParts = [(f64, Option<DVec2>); PARTS];

fn to_vec2(p: ScreenCoordinate) -> DVec2 {
    DVec2::new(p.x, p.y)
}

fn to_screen(v: DVec2) -> ScreenCoordinate {
    ScreenCoordinate::new(v.x, v.y)
}

fn scalar_parts(axis: Axis, value: f64, anchor: Option<DVec2>) -> AnchoredParts {
    let mut parts = [(0.0, None); PARTS];
    parts[ZOOM + axis.index()] = (value, anchor);
    parts
}

#[derive(Clone, Copy, Debug)]
struct Pointer {
    id: u32,
    kind: PointerKind,
    position: DVec2,
    down: DVec2,
    down_at: f64,
    drag_action: DragAction,
    flags: PointerFlags,
}

#[derive(Clone, Copy, Debug)]
struct Pinch {
    start: [DVec2; 2],
    last: [DVec2; 2],
    min_diameter: f64,
    can_transform: bool,
    admitted: bool,
    claimed: bool,
    zooming: bool,
    rotating: bool,
    /// Undecided (`None`), tilting (`Some(true)`), or pinch/twist (`Some(false)`).
    pitch: Option<bool>,
    single_since: Option<f64>,
    panning: bool,
    tap: bool,
}

impl Pinch {
    fn start(
        pointers: &[Pointer],
        options: &GestureOptions,
        already_claimed: bool,
        from_press: bool,
        now: f64,
    ) -> Self {
        let [a, b] = [pointers[0].position, pointers[1].position];
        let vector = b - a;
        let can_transform = pointers[0].flags.allow_pinch && pointers[1].flags.allow_pinch;
        let pitch_on = can_transform && options.axes.pitch.enabled && options.gestures.pinch.pitch;
        let continue_pan = already_claimed && can_transform && options.axes.pan.enabled && options.gestures.pinch.pan;
        Self {
            start: [a, b],
            last: [a, b],
            min_diameter: vector.length(),
            can_transform,
            admitted: already_claimed,
            claimed: continue_pan,
            zooming: false,
            rotating: false,
            pitch: (!pitch_on || continue_pan || vector.y.abs() > vector.x.abs()).then_some(false),
            single_since: None,
            panning: continue_pan,
            tap: from_press && now - pointers[0].down_at < options.metrics.double_tap_interval.as_secs_f64() * 1000.0,
        }
    }

    /// Advances pinch recognition for new finger positions, returning any
    /// camera delta parts and whether the bearing velocity tracker must reset.
    fn step(
        &mut self,
        points: [DVec2; 2],
        downs: [DVec2; 2],
        options: &GestureOptions,
        now: f64,
    ) -> (Option<AnchoredParts>, bool) {
        let [a, b] = points;
        let [la, lb] = self.last;
        let vector = b - a;
        let tap_slop = options.metrics.double_tap_slop;
        if self.tap && (a.distance(downs[0]) > tap_slop || b.distance(downs[1]) > tap_slop) {
            self.tap = false;
        }
        if !self.can_transform {
            self.last = points;
            return (None, false);
        }
        let mid = (a + b) * 0.5;
        let distance = vector.length();
        self.min_diameter = self.min_diameter.min(distance);
        let start_mid = (self.start[0] + self.start[1]) * 0.5;
        let start_vec = self.start[1] - self.start[0];
        let start_dist = start_vec.length();

        if !self.admitted {
            let pan_travel = (mid - start_mid).length();
            let zoom_travel = if start_dist > 0.0 {
                (distance - start_dist).abs() * distance.min(start_dist) / (2.0 * start_dist)
            } else {
                distance * 0.5
            };
            let rotate_travel = angle(start_vec, vector).to_radians().abs() * (self.min_diameter * 0.5);
            if pan_travel.max(zoom_travel).max(rotate_travel) <= options.metrics.touch_slop {
                self.last = points;
                return (None, false);
            }
            self.admitted = true;
        }

        let opts = options.gestures.pinch;
        let axes = &options.axes;
        if !(axes.pitch.enabled && opts.pitch) {
            self.pitch = Some(false);
        }
        if self.pitch.is_none() {
            let slop = options.metrics.pinch_pitch_slop;
            let (da, db) = (a - self.start[0], b - self.start[1]);
            let moved = |v: DVec2| {
                let len = v.length();
                len > 0.0 && len >= slop
            };
            match (moved(da), moved(db)) {
                (true, true) => {
                    let vertical = |v: DVec2| v.y.abs() > v.x.abs();
                    self.pitch = Some(vertical(da) && vertical(db) && (da.y > 0.0) == (db.y > 0.0));
                }
                (true, false) | (false, true) => {
                    let since = *self.single_since.get_or_insert(now);
                    if now - since >= PITCH_DECIDE_MS {
                        self.pitch = Some(false);
                    }
                }
                (false, false) => {}
            }
            if self.pitch.is_none() {
                return (None, false);
            }
        }
        if self.pitch == Some(true) {
            self.last = points;
            self.tap = false;
            self.claimed = true;
            let pitch = f64::midpoint(a.y - la.y, b.y - lb.y) * opts.pitch_per_px;
            return (Some(scalar_parts(Axis::Pitch, pitch, None)), false);
        }

        let last_mid = (la + lb) * 0.5;
        let last_dist = (lb - la).length();
        if !(axes.zoom.enabled && opts.zoom) {
            self.zooming = false;
        } else if !self.zooming && (distance / start_dist).log2().abs() >= options.metrics.pinch_zoom_threshold {
            self.zooming = true;
        }
        let rotate_on = axes.bearing.enabled && opts.rotate && (opts.rotate_during_zoom || !self.zooming);
        let mut reset_bearing = false;
        if !rotate_on {
            reset_bearing = std::mem::replace(&mut self.rotating, false);
        } else if !self.rotating {
            let threshold = options.metrics.pinch_rotate_threshold / (std::f64::consts::PI * self.min_diameter) * 360.0;
            if angle(start_vec, vector).abs() >= threshold {
                self.rotating = true;
            }
        }
        if !(axes.pan.enabled && opts.pan) {
            self.panning = false;
        } else if !self.panning
            && (self.zooming || self.rotating || (mid - start_mid).length() > options.metrics.touch_slop)
        {
            self.panning = true;
        }

        let pan = if self.panning { mid - last_mid } else { DVec2::ZERO };
        let zoom = if self.zooming && last_dist > 0.0 { (distance / last_dist).log2() } else { 0.0 };
        let bearing = if self.rotating { -angle(lb - la, vector) } else { 0.0 };
        self.last = points;
        if pan == DVec2::ZERO && zoom == 0.0 && bearing == 0.0 {
            return (None, reset_bearing);
        }
        self.claimed = true;
        self.tap = false;
        let parts = [
            (pan.x, Some(mid)),
            (pan.y, Some(mid)),
            (zoom, resolve_anchor(opts.zoom_anchor, mid)),
            (bearing, resolve_anchor(opts.rotate_anchor, mid)),
            (0.0, None),
        ];
        (Some(parts), reset_bearing)
    }
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Idle,
    /// Single pointer held within slop; `tap_drag` marks a double-tap candidate.
    Press {
        tap_drag: bool,
        long_pressed: bool,
    },
    /// `DragAction::Defer` crossed slop and buffers moves until `DragDecision`.
    PendingDrag,
    Pan,
    /// Box-zoom drag from `pointers[0].down` to `pointers[0].position`.
    BoxZoom,
    /// Single-pointer rotate/tilt anchored per options at `pointers[0].down`.
    Rotate,
    /// Active double-tap-and-drag zoom (already crossed slop).
    TapDrag,
    Pinch(Pinch),
    /// Single pointer moved past slop without an active drag.
    NoDrag {
        staged_release: bool,
    },
    /// Unrecognized multi-pointer (3+) or post-cancel state until all lift.
    Ignored,
}

/// Release speeds per second across `[pan.x, pan.y, zoom, bearing, pitch]`,
/// paired with anchors `[pan, zoom, bearing, pitch]`.
#[derive(Clone, Copy, Debug, Default)]
struct Release {
    speeds: [f64; PARTS],
    anchors: [Option<DVec2>; 4],
}

impl Release {
    fn is_empty(&self) -> bool {
        self.speeds == [0.0; PARTS]
    }

    fn into_momentum(self, caught_glide: Option<CameraVelocity>, options: &GestureOptions) -> CameraMomentum {
        let caught = caught_glide.unwrap_or_default();
        let pan_v = DVec2::new(self.speeds[PAN_X], self.speeds[PAN_Y]);
        let pan = options.axes.pan.enabled.then_some(options.axes.pan.momentum).flatten().and_then(|decay| {
            if pan_v == DVec2::ZERO || pan_v.length() < decay.min_speed {
                return None;
            }
            let caught = to_vec2(caught.pan);
            let velocity = if pan_v.dot(caught) > 0.0 { pan_v + caught } else { pan_v };
            Some(MomentumGlide { velocity: to_screen(velocity), decay })
        });
        let caught_scalars = [caught.zoom, caught.bearing, caught.pitch];
        let [zoom, bearing, pitch] = Axis::ALL.map(|axis| {
            let idx = axis.index();
            let part = options.axis(axis);
            let speed = self.speeds[ZOOM + idx];
            let caught_v = caught_scalars[idx];
            AnchoredMomentum {
                glide: part.enabled.then_some(part.momentum).flatten().and_then(|decay| {
                    if speed == 0.0 || speed.abs() < decay.min_speed {
                        return None;
                    }
                    let velocity =
                        if caught_v != 0.0 && caught_v.signum() == speed.signum() { speed + caught_v } else { speed };
                    Some(MomentumGlide { velocity, decay })
                }),
                anchor: self.anchors[1 + idx].map(to_screen),
                snap: part.enabled.then_some(part.snap).flatten(),
            }
        });
        CameraMomentum { pan, pan_anchor: self.anchors[0].map(to_screen), zoom, bearing, pitch }
    }
}

/// Cumulative gesture motion and release velocity trackers, reusing sample
/// buffers across gestures.
#[derive(Debug, Default)]
struct Tracking {
    totals: [f64; PARTS],
    anchors: [Option<DVec2>; 4],
    trackers: [VelocityTracker; PARTS],
    staged: Option<(f64, Release)>,
    not_before: f64,
}

impl Tracking {
    fn reset(&mut self, now: f64) {
        self.totals = [0.0; PARTS];
        self.anchors = [None; 4];
        self.staged = None;
        self.not_before = 0.0;
        for tracker in &mut self.trackers {
            tracker.reset();
        }
        self.record(now, [(0.0, None); PARTS]);
    }

    fn record(&mut self, now: f64, parts: AnchoredParts) {
        let pan_moved = parts[PAN_X].0 != 0.0 || parts[PAN_Y].0 != 0.0;
        if pan_moved {
            self.totals[PAN_X] += parts[PAN_X].0;
            self.totals[PAN_Y] += parts[PAN_Y].0;
            self.anchors[0] = if parts[PAN_X].0 == 0.0 { parts[PAN_Y].1 } else { parts[PAN_X].1 };
        }
        for i in 0..3 {
            let (delta, anchor) = parts[ZOOM + i];
            self.totals[ZOOM + i] += delta;
            if delta != 0.0 {
                self.anchors[1 + i] = anchor;
            }
        }
        if now < self.not_before {
            return;
        }
        let moved = [pan_moved, pan_moved, parts[ZOOM].0 != 0.0, parts[BEARING].0 != 0.0, parts[PITCH].0 != 0.0];
        let start = self.trackers.iter().all(VelocityTracker::is_empty);
        for ((tracker, total), moved) in self.trackers.iter_mut().zip(self.totals).zip(moved) {
            if moved || start || !tracker.is_empty() {
                tracker.add(now, total);
            }
        }
    }

    fn release(&mut self, now: f64) -> Release {
        let [x, y, z, b, p] = self.trackers.each_ref().map(|t| t.velocity(now));
        let pan_ok = x.is_finite() && y.is_finite();
        let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
        let speeds = [if pan_ok { x } else { 0.0 }, if pan_ok { y } else { 0.0 }, finite(z), finite(b), finite(p)];
        let mut release = Release { speeds, anchors: self.anchors };
        if let Some((at, staged)) = self.staged.take()
            && now - at <= STAGED_RELEASE_MS
        {
            if release.speeds[PAN_X] == 0.0 && release.speeds[PAN_Y] == 0.0 {
                release.speeds[PAN_X] = staged.speeds[PAN_X];
                release.speeds[PAN_Y] = staged.speeds[PAN_Y];
                release.anchors[0] = staged.anchors[0];
            }
            for i in 0..3 {
                if release.speeds[ZOOM + i] == 0.0 {
                    release.speeds[ZOOM + i] = staged.speeds[ZOOM + i];
                    release.anchors[1 + i] = staged.anchors[1 + i];
                }
            }
        }
        release
    }

    fn stage(&mut self, now: f64) {
        let release = self.release(now);
        self.staged = Some((now, release));
        for tracker in &mut self.trackers {
            tracker.reset();
        }
        self.not_before = now + STAGED_RELEASE_MS;
    }
}

#[derive(Clone, Copy, Debug)]
struct DeltaGesture {
    idle_until: f64,
    eases: [Option<StepEase>; PARTS],
}

#[derive(Clone, Copy, Debug)]
struct StepEase {
    start: f64,
    distance: f64,
    applied: f64,
    anchor: Option<DVec2>,
    x1: f64,
    y1: f64,
}

impl StepEase {
    fn retarget(
        ease: Option<Self>,
        step: f64,
        anchor: Option<DVec2>,
        now: f64,
        duration: f64,
        limit: impl Fn(f64) -> f64,
    ) -> Self {
        let (distance, (x1, y1)) = match ease {
            Some(ease) if ease.progress(now, duration) < 1.0 => {
                let distance = limit(ease.distance - ease.applied + step);
                let slope = if distance == 0.0 { 0.0 } else { ease.speed(now, duration) * duration / distance };
                let x1 = STEP_EASE_HANDLE / (1.0 + slope * slope).sqrt();
                (distance, (x1, slope * x1))
            }
            Some(ease) => (limit(ease.distance - ease.applied + step), (EASE_X1, EASE_Y1)),
            None => (limit(step), (EASE_X1, EASE_Y1)),
        };
        Self { start: now, distance, applied: 0.0, anchor, x1, y1 }
    }

    fn curve(&self) -> UnitBezier {
        UnitBezier::new(self.x1, self.y1, EASE_X2, EASE_Y2)
    }

    fn progress(&self, now: f64, duration: f64) -> f64 {
        ((now - self.start) / duration).clamp(0.0, 1.0)
    }

    fn value(&self, now: f64, duration: f64) -> f64 {
        let t = self.progress(now, duration);
        self.distance * if t >= 1.0 { 1.0 } else { self.curve().solve(t, 1e-6) }
    }

    fn speed(&self, now: f64, duration: f64) -> f64 {
        let dt = 1.0;
        (self.value(now + dt, duration) - self.value(now, duration)) / dt
    }
}

/// When a recognizer next needs [`GestureRecognizer::tick`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NextTick {
    /// Every display frame, while a delta eases or a gesture may reach a notch.
    Frame,
    /// At this time, on the inputs' clock: when a press becomes a long press,
    /// or idle deltas end.
    At(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Finish {
    Cancel,
    Stop,
    Settle,
    Glide,
}

#[derive(Clone, Copy, Debug)]
struct PendingTap {
    id: u32,
    position: DVec2,
    at: f64,
    kind: PointerKind,
    confirm_at: Option<f64>,
}

/// Recognizes pointer, touch, and delta gestures for one map and drives its
/// [`GestureCamera`], continuing releases with the map's momentum.
#[derive(Debug)]
pub struct GestureRecognizer<C> {
    camera: C,
    options: GestureOptions,
    pointers: Vec<Pointer>,
    mode: Mode,
    tracking: Tracking,
    begun: bool,
    release_end: Option<PendingEnd>,
    caught_glide: Option<PendingEnd>,
    last_tap: Option<PendingTap>,
    modes: Modes,
    deltas: Option<DeltaGesture>,
    notch_watch: Option<NotchWatch>,
    watch_end: Option<PendingEnd>,
    pending_moves: Vec<(f64, DVec2)>,
    events: Vec<GestureEvent>,
}

impl<C: GestureCamera> GestureRecognizer<C> {
    /// A recognizer that moves `camera`, with the default options.
    pub fn new(camera: C) -> Self {
        Self::with(camera, GestureOptions::default())
    }

    /// A recognizer that moves `camera`, with `options`, which must be in range.
    pub fn with_options(camera: C, options: GestureOptions) -> Result<Self, InvalidGestureOptions> {
        options.validate()?;
        Ok(Self::with(camera, options))
    }

    fn with(camera: C, options: GestureOptions) -> Self {
        Self {
            camera,
            options,
            pointers: Vec::new(),
            mode: Mode::Idle,
            tracking: Tracking::default(),
            begun: false,
            release_end: None,
            caught_glide: None,
            last_tap: None,
            modes: Modes::default(),
            deltas: None,
            notch_watch: None,
            watch_end: None,
            pending_moves: Vec::new(),
            events: Vec::new(),
        }
    }

    #[must_use]
    pub fn options(&self) -> &GestureOptions {
        &self.options
    }

    /// The camera that the recognizer drives.
    #[must_use]
    pub fn camera(&self) -> &C {
        &self.camera
    }

    /// Mutable access to the camera that the recognizer drives.
    pub fn camera_mut(&mut self) -> &mut C {
        &mut self.camera
    }

    /// Consumes the recognizer and returns the camera it drove.
    #[must_use]
    pub fn into_camera(self) -> C {
        self.camera
    }

    /// Takes effect with the next input (and for gesture recognition, the next
    /// gesture), if the options are in range.
    pub fn set_options(&mut self, options: GestureOptions) -> Result<(), InvalidGestureOptions> {
        options.validate()?;
        self.options = options;
        Ok(())
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_active(&self) -> bool {
        !matches!(self.mode, Mode::Idle) || self.deltas.is_some()
    }

    /// Whether a pointer gesture has crossed its thresholds and is actively
    /// driving the camera or a box zoom.
    #[must_use]
    pub fn pointer_gesture_active(&self) -> bool {
        match self.mode {
            Mode::Pan => self.pan_drag_enabled(),
            Mode::Rotate => self.options.axes.bearing.enabled || self.options.axes.pitch.enabled,
            Mode::BoxZoom => self.box_zoom_enabled(),
            Mode::TapDrag => self.options.axes.zoom.enabled && self.options.gestures.tap_drag.enabled,
            Mode::Pinch(pinch) => pinch.claimed && self.has_enabled_pinch_transform(),
            _ => false,
        }
    }

    /// The box a box-zoom drag zooms to, corner to corner in logical pixels,
    /// while it is drawn: hosts show it.
    #[must_use]
    pub fn box_zoom(&self) -> Option<[ScreenCoordinate; 2]> {
        if !self.box_zoom_enabled() || !matches!(self.mode, Mode::BoxZoom) {
            return None;
        }
        let pointer = self.pointers.first()?;
        Some([to_screen(pointer.down), to_screen(pointer.position)])
    }

    /// When the recognizer next needs [`tick`](Self::tick).
    #[must_use]
    pub fn next_tick(&self) -> Option<NextTick> {
        let easing = self.deltas.is_some_and(|d| d.eases.iter().any(Option::is_some));
        let held_still = matches!(self.mode, Mode::Press { .. } | Mode::PendingDrag);
        if easing || (self.notch_watch.is_some() && !held_still) {
            return Some(NextTick::Frame);
        }
        let long_press = match self.pointers[..] {
            [p] if matches!(self.mode, Mode::Press { long_pressed: false, .. }) => {
                Some(p.down_at + self.long_press_ms())
            }
            _ => None,
        };
        let single_tap = self.last_tap.and_then(|tap| tap.confirm_at);
        let idle = self.deltas.map(|d| d.idle_until);
        long_press.into_iter().chain(single_tap).chain(idle).min_by(f64::total_cmp).map(NextTick::At)
    }

    /// Taps, long presses and notches recognized since the last call.
    pub fn take_events(&mut self) -> Vec<GestureEvent> {
        std::mem::take(&mut self.events)
    }

    /// A host's own command to an absolute camera through the recognizer: stops
    /// conflicting delta eases and runs as an update of an active gesture or a
    /// standalone gesture. `update.phase` is ignored.
    pub fn step_to(&mut self, update: &CameraUpdate) {
        let set = &update.camera;
        let center = set.center.is_some();
        if let Some(gesture) = self.deltas.as_mut() {
            for (ease, stop) in gesture.eases.iter_mut().zip([
                center,
                center,
                set.zoom.is_some(),
                set.bearing.is_some(),
                set.pitch.is_some(),
            ]) {
                if stop {
                    *ease = None;
                }
            }
        }
        if !self.begun {
            self.notch_watch = None;
            self.watch_end = None;
        }
        if let Some(watch) = &mut self.notch_watch {
            let current = self.camera.camera();
            let moves = |to: Option<f64>, from: Option<f64>| to.is_some() && to != from;
            watch.drive([
                moves(set.zoom, current.zoom),
                moves(set.bearing, current.bearing),
                moves(set.pitch, current.pitch),
            ]);
        }
        let phase = if self.begun { GesturePhase::Update } else { GesturePhase::End };
        self.camera.update_camera(&CameraUpdate { phase, ..*update });
    }

    /// Times long presses and single-tap confirmations, steps discrete delta
    /// eases, ends idle deltas, and samples notches at `now` (ms).
    pub fn tick(&mut self, now: f64) -> Option<NextTick> {
        self.confirm_single_tap(now);
        if matches!(self.mode, Mode::Press { long_pressed: false, .. })
            && let [pointer] = self.pointers[..]
            && now - pointer.down_at >= self.long_press_ms()
        {
            if let Mode::Press { long_pressed, .. } = &mut self.mode {
                *long_pressed = true;
            }
            self.last_tap = None;
            self.events.push(GestureEvent::LongPress { id: pointer.id, position: to_screen(pointer.position) });
        }
        self.delta_frame(now);
        if let Some(watch) = &mut self.notch_watch {
            let source = if self.begun { NotchSource::Active } else { NotchSource::Momentum };
            watch.sample(&self.camera.camera(), &self.options, now, source, &mut self.events);
            if !self.begun && self.watch_end.as_ref().is_none_or(PendingEnd::has_ended) {
                self.notch_watch = None;
                self.watch_end = None;
            }
        }
        self.next_tick()
    }

    /// Handles one input at host time `now`, in milliseconds. Returns whether
    /// the map used it.
    pub fn handle(&mut self, input: Input, now: f64) -> bool {
        match input {
            Input::PointerDown { id, kind, position, drag_action, flags } => {
                let position = to_vec2(position);
                self.down(Pointer { id, kind, position, down: position, down_at: now, drag_action, flags })
            }
            Input::PointerMove { id, position } => self.moved(id, to_vec2(position), now),
            Input::PointerUp { id, position } => self.up(id, Some(to_vec2(position)), now),
            Input::PointerCancel { id } => self.up(id, None, now),
            Input::Modes(modes) => {
                self.modes = modes;
                false
            }
            Input::Delta { anchor, discrete, pan, zoom, bearing, pitch } => {
                self.delta(anchor.map(to_vec2), discrete, [pan.x, pan.y, zoom, bearing, pitch], now)
            }
            Input::DeltaEnd { fling } => self.delta_end(fling, now),
            Input::DeltaCancel => self.delta_cancel(now),
            Input::DragDecision { id, drag_action } => self.drag_decision(id, drag_action),
            Input::ConfirmTap { id } => self.confirm_tap(id),
        }
    }

    fn pan_drag_enabled(&self) -> bool {
        self.options.axes.pan.enabled && self.options.gestures.drag.pan
    }

    fn box_zoom_enabled(&self) -> bool {
        self.options.gestures.box_zoom.enabled && self.options.axes.zoom.enabled
    }

    fn has_enabled_pinch_transform(&self) -> bool {
        let (p, a) = (self.options.gestures.pinch, &self.options.axes);
        (a.pan.enabled && p.pan)
            || (a.zoom.enabled && p.zoom)
            || (a.bearing.enabled && p.rotate)
            || (a.pitch.enabled && p.pitch)
    }

    fn enabled_parts(&self) -> [bool; PARTS] {
        let a = &self.options.axes;
        [a.pan.enabled, a.pan.enabled, a.zoom.enabled, a.bearing.enabled, a.pitch.enabled]
    }

    fn slop(&self, kind: PointerKind) -> f64 {
        match kind {
            PointerKind::Touch | PointerKind::Pen => self.options.metrics.touch_slop,
            PointerKind::Mouse => self.options.metrics.pointer_slop,
        }
    }

    fn double_tap_interval_ms(&self) -> f64 {
        self.options.metrics.double_tap_interval.as_secs_f64() * 1000.0
    }

    fn long_press_ms(&self) -> f64 {
        self.options.metrics.long_press.as_secs_f64() * 1000.0
    }

    fn step_duration_ms(&self) -> f64 {
        self.options.gestures.deltas.step_duration.as_secs_f64() * 1000.0
    }

    fn delta_idle_ms(&self) -> f64 {
        self.options.gestures.deltas.idle.as_secs_f64() * 1000.0
    }

    fn confirm_single_tap(&mut self, now: f64) {
        if let Some(tap) = self.last_tap
            && tap.confirm_at.is_some_and(|at| now >= at)
        {
            self.last_tap = None;
            self.events.push(GestureEvent::SingleTap { id: tap.id, position: to_screen(tap.position) });
        }
    }

    fn confirm_tap(&mut self, id: u32) -> bool {
        if let Some(tap) = self.last_tap
            && tap.id == id
            && tap.confirm_at.is_some()
        {
            self.last_tap = None;
            self.events.push(GestureEvent::SingleTap { id: tap.id, position: to_screen(tap.position) });
            return true;
        }
        false
    }

    fn begin(&mut self) {
        if self.begun {
            return;
        }
        self.begun = true;
        self.caught_glide = self.release_end.take().filter(|end| end.take().is_none());
        let watches = Axis::ALL.into_iter().any(|axis| {
            let opt = self.options.axis(axis);
            opt.enabled && !opt.notches.is_empty()
        });
        self.notch_watch = watches.then(|| NotchWatch::new(&self.camera.camera(), &self.options));
        self.watch_end = None;
        let phase = if self.options.interrupt_animations {
            GesturePhase::Begin
        } else {
            self.camera.cancel_transitions_with_id(self.options.transition_id);
            GesturePhase::Update
        };
        self.camera.apply_camera_delta(&CameraDelta { phase, ..CameraDelta::default() });
    }

    /// Applies non-zero parts coalesced by shared anchor into minimal
    /// `CameraDelta` updates in axis order.
    fn apply_parts(&mut self, mut parts: AnchoredParts, apply_detents: bool) {
        for i in 0..PARTS {
            if parts[i].0 == 0.0 {
                continue;
            }
            let anchor = parts[i].1;
            let mut g = [0.0; PARTS];
            for j in i..PARTS {
                if parts[j].0 != 0.0 && parts[j].1 == anchor {
                    g[j] = parts[j].0;
                    parts[j].0 = 0.0;
                }
            }
            let delta = CameraDelta {
                offset: (g[PAN_X] != 0.0 || g[PAN_Y] != 0.0).then(|| ScreenCoordinate::new(g[PAN_X], g[PAN_Y])),
                scale: (g[ZOOM] != 0.0).then(|| g[ZOOM].exp2()),
                bearing: (g[BEARING] != 0.0).then_some(g[BEARING]),
                pitch: (g[PITCH] != 0.0).then_some(g[PITCH]),
                anchor: anchor.map(to_screen),
                phase: GesturePhase::Update,
                ..CameraDelta::default()
            };
            self.begin();
            if let Some(watch) = &mut self.notch_watch {
                watch.drive([delta.scale.is_some(), delta.bearing.is_some(), delta.pitch.is_some()]);
            }
            let detents = if apply_detents { Axis::ALL.map(|a| self.options.axis(a).detent) } else { [None; 3] };
            let active = [delta.scale.is_some(), delta.bearing.is_some(), delta.pitch.is_some()];
            if active.into_iter().zip(detents).any(|(on, d)| on && d.is_some_and(|d| d.is_enabled())) {
                self.camera.apply_camera_delta_with_detents(&delta, detents);
            } else {
                self.camera.apply_camera_delta(&delta);
            }
        }
    }

    fn end_phase(&mut self, momentum: Option<&CameraMomentum>, now: f64) {
        if !std::mem::replace(&mut self.begun, false) {
            return;
        }
        if let Some(watch) = &mut self.notch_watch {
            watch.sample(&self.camera.camera(), &self.options, now, NotchSource::Active, &mut self.events);
            if let Some(m) = momentum {
                watch.drive([m.zoom.glide.is_some(), m.bearing.glide.is_some(), m.pitch.glide.is_some()]);
            }
        }
        let delta = CameraDelta {
            momentum: momentum.copied(),
            animation: AnimationOptions {
                transition_id: Some(self.options.transition_id),
                ..AnimationOptions::default()
            },
            phase: GesturePhase::End,
            ..CameraDelta::default()
        };
        let end = self.camera.release(&delta);
        if self.notch_watch.as_ref().is_some_and(|w| w.watches_any(&self.options)) {
            self.watch_end = Some(end.clone());
        } else {
            self.notch_watch = None;
            self.watch_end = None;
        }
        if momentum.is_some() {
            self.release_end = Some(end);
        }
    }

    fn cancel_phase(&mut self) {
        self.notch_watch = None;
        self.watch_end = None;
        if !std::mem::replace(&mut self.begun, false) {
            return;
        }
        let phase = if self.options.interrupt_animations {
            GesturePhase::Cancel
        } else {
            self.camera.cancel_transitions_with_id(self.options.transition_id);
            GesturePhase::End
        };
        self.camera.apply_camera_delta(&CameraDelta { phase, ..CameraDelta::default() });
    }

    fn delta_frame(&mut self, now: f64) {
        let Some(mut gesture) = self.deltas else { return };
        let duration = self.step_duration_ms();
        let max_zoom = self.options.gestures.deltas.max_step_zoom;
        let idle_ms = self.delta_idle_ms();
        let mut pending: AnchoredParts = [(0.0, None); PARTS];
        for ((part, slot), enabled) in gesture.eases.iter_mut().enumerate().zip(self.enabled_parts()) {
            let Some(mut ease) = *slot else { continue };
            if !enabled {
                *slot = None;
                continue;
            }
            let mut amount = if duration > 0.0 { ease.value(now, duration) } else { ease.distance } - ease.applied;
            if part == ZOOM && duration > 0.0 {
                amount = amount.clamp(-max_zoom, max_zoom);
            }
            ease.applied += amount;
            pending[part] = (amount, ease.anchor);
            let done = (duration == 0.0 || ease.progress(now, duration) >= 1.0)
                && (ease.distance - ease.applied).abs() <= STEP_EASE_DONE;
            *slot = (!done).then_some(ease);
            if done {
                gesture.idle_until = gesture.idle_until.max(now + idle_ms);
            }
        }
        if !self.begun && pending.iter().any(|(amount, _)| *amount != 0.0) {
            self.begun = true;
            self.tracking.reset(now);
            self.camera.apply_camera_delta(&CameraDelta { phase: GesturePhase::Update, ..CameraDelta::default() });
        }
        self.apply_parts(pending, false);
        if gesture.eases.iter().all(Option::is_none) && now >= gesture.idle_until {
            self.deltas = None;
            if matches!(self.mode, Mode::Idle) {
                self.end_phase(None, now);
            }
            return;
        }
        self.deltas = Some(gesture);
    }

    fn can_pan_drag(&self, pointer: Pointer) -> bool {
        pointer.drag_action == DragAction::Pan && self.pan_drag_enabled()
    }

    fn resolve_drag_mode(&self, drag_action: DragAction) -> Mode {
        let action = match drag_action {
            DragAction::Pan if self.modes.rotate => DragAction::Rotate,
            DragAction::Pan if self.modes.box_zoom => DragAction::BoxZoom,
            other => other,
        };
        match action {
            DragAction::Defer => Mode::PendingDrag,
            DragAction::Rotate => Mode::Rotate,
            DragAction::BoxZoom if self.box_zoom_enabled() => Mode::BoxZoom,
            DragAction::Pan if self.pan_drag_enabled() => Mode::Pan,
            _ => Mode::NoDrag { staged_release: false },
        }
    }

    fn drag_parts(&self, from: DVec2, to: DVec2) -> Option<AnchoredParts> {
        let delta = to - from;
        match self.mode {
            Mode::Rotate => {
                let drag = self.options.gestures.drag;
                let bearing =
                    if self.options.axes.bearing.enabled { delta.x * drag.rotate_bearing_per_px } else { 0.0 };
                let pitch = if self.options.axes.pitch.enabled { delta.y * drag.rotate_pitch_per_px } else { 0.0 };
                if bearing == 0.0 && pitch == 0.0 {
                    return None;
                }
                let anchor = resolve_anchor(drag.rotate_anchor, self.pointers[0].down);
                Some([(0.0, None), (0.0, None), (0.0, None), (bearing, anchor), (pitch, anchor)])
            }
            Mode::Pan if self.pan_drag_enabled() => {
                Some([(delta.x, Some(to)), (delta.y, Some(to)), (0.0, None), (0.0, None), (0.0, None)])
            }
            _ => None,
        }
    }

    fn drag_step(&mut self, from: DVec2, to: DVec2, now: f64) {
        if let Some(parts) = self.drag_parts(from, to) {
            self.apply_parts(parts, true);
            self.tracking.record(now, parts);
        }
    }

    fn drag_decision(&mut self, id: u32, drag_action: DragAction) -> bool {
        if drag_action == DragAction::Defer {
            return false;
        }
        let [pointer] = self.pointers.as_mut_slice() else { return false };
        if pointer.id != id || pointer.drag_action != DragAction::Defer {
            return false;
        }
        match self.mode {
            Mode::Press { tap_drag: false, .. } => {
                pointer.drag_action = drag_action;
                true
            }
            Mode::PendingDrag => {
                let (down, position) = (pointer.down, pointer.position);
                pointer.drag_action = drag_action;
                let moves = std::mem::take(&mut self.pending_moves);
                self.mode = self.resolve_drag_mode(drag_action);
                if matches!(self.mode, Mode::Pan | Mode::Rotate) {
                    if position != down
                        && let Some(parts) = self.drag_parts(down, position)
                    {
                        self.apply_parts(parts, true);
                    }
                    if let Some(&(first_at, mut prev)) = moves.first() {
                        self.tracking.reset(first_at);
                        for &(at, pos) in &moves[1..] {
                            if let Some(parts) = self.drag_parts(prev, pos) {
                                self.tracking.record(at, parts);
                            }
                            prev = pos;
                        }
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn down(&mut self, pointer: Pointer) -> bool {
        let Pointer { id, kind, position, down_at: now, .. } = pointer;
        if self.pointers.iter().any(|p| p.id == id) {
            return false;
        }
        let touch = kind == PointerKind::Touch;
        if !touch && !self.pointers.is_empty() {
            return false;
        }
        self.pointers.push(pointer);
        self.deltas = None;
        self.begin();
        self.confirm_single_tap(now);
        match (self.mode, self.pointers.len()) {
            (Mode::Idle, 1) => {
                let follows = self.follows_tap(kind, position, now);
                if follows {
                    if let Some(tap) = &mut self.last_tap {
                        tap.confirm_at = None;
                    }
                } else if let Some(tap) = self.last_tap.take()
                    && tap.confirm_at.is_some()
                {
                    self.events.push(GestureEvent::SingleTap { id: tap.id, position: to_screen(tap.position) });
                }
                let tap_drag = self.options.gestures.tap_drag.enabled
                    && self.options.axes.zoom.enabled
                    && pointer.flags.allow_tap_drag
                    && follows;
                self.mode = Mode::Press { tap_drag, long_pressed: false };
                self.tracking.reset(now);
            }
            (
                Mode::Press { .. }
                | Mode::PendingDrag
                | Mode::Pan
                | Mode::TapDrag
                | Mode::NoDrag { .. }
                | Mode::Rotate
                | Mode::BoxZoom,
                2,
            ) if touch
                && (!matches!(self.mode, Mode::Rotate | Mode::BoxZoom)
                    || (self.pointers[0].flags.allow_pinch && self.pointers[1].flags.allow_pinch)) =>
            {
                self.last_tap = None;
                self.pending_moves.clear();
                let from_press = matches!(self.mode, Mode::Press { tap_drag: false, .. });
                let pinch = Pinch::start(&self.pointers, &self.options, self.pointer_gesture_active(), from_press, now);
                self.mode = Mode::Pinch(pinch);
                self.tracking.record(now, [(0.0, None); PARTS]);
            }
            _ => {
                self.pending_moves.clear();
                self.mode = Mode::Ignored;
            }
        }
        true
    }

    fn moved(&mut self, id: u32, position: DVec2, now: f64) -> bool {
        let Some(index) = self.pointers.iter().position(|p| p.id == id) else { return false };
        let last = self.pointers[index].position;
        let slop = self.slop(self.pointers[index].kind);
        self.pointers[index].position = position;
        match self.mode {
            Mode::Press { tap_drag: true, .. } => {
                if position.distance(self.pointers[0].down) > slop {
                    self.mode = Mode::TapDrag;
                    self.tap_drag_step(position.y - last.y, now);
                }
            }
            Mode::TapDrag => self.tap_drag_step(position.y - last.y, now),
            Mode::Press { tap_drag: false, .. } => {
                let pointer = self.pointers[index];
                if position.distance(pointer.down) > slop {
                    self.last_tap = None;
                    self.mode = self.resolve_drag_mode(pointer.drag_action);
                    match self.mode {
                        Mode::PendingDrag => {
                            self.pending_moves.clear();
                            self.pending_moves.push((pointer.down_at, pointer.down));
                            self.pending_moves.push((now, position));
                            self.events.push(GestureEvent::DragPending {
                                id: pointer.id,
                                origin: to_screen(pointer.down),
                                position: to_screen(position),
                            });
                        }
                        Mode::Pan | Mode::Rotate => self.drag_step(pointer.down, position, now),
                        Mode::NoDrag { .. } => return false,
                        _ => {}
                    }
                }
            }
            Mode::PendingDrag => {
                if self.pending_moves.len() >= MAX_PENDING_MOVES {
                    self.pending_moves.drain(..MAX_PENDING_MOVES / 2);
                }
                self.pending_moves.push((now, position));
            }
            Mode::Pan | Mode::Rotate => self.drag_step(last, position, now),
            Mode::Pinch(mut pinch) if self.pointers.len() < 2 => {
                let down = self.pointers[0].down;
                if pinch.tap && position.distance(down) > self.options.metrics.double_tap_slop {
                    pinch.tap = false;
                }
                let can_pan = self.can_pan_drag(self.pointers[0]);
                if position.distance(down) > slop || (!pinch.tap && !can_pan) {
                    if can_pan {
                        self.mode = Mode::Pan;
                        self.drag_step(down, position, now);
                    } else {
                        self.mode = Mode::NoDrag { staged_release: false };
                        return false;
                    }
                } else {
                    self.mode = Mode::Pinch(pinch);
                }
            }
            Mode::Pinch(mut pinch) => {
                if index > 1 {
                    return false;
                }
                let points = [self.pointers[0].position, self.pointers[1].position];
                let downs = [self.pointers[0].down, self.pointers[1].down];
                let (parts, reset_bearing) = pinch.step(points, downs, &self.options, now);
                if reset_bearing {
                    self.tracking.trackers[BEARING].reset();
                }
                if let Some(parts) = parts {
                    let focal = parts.map(|p| if p.1.is_some() { p } else { (0.0, None) });
                    let center = parts.map(|p| if p.1.is_none() { p } else { (0.0, None) });
                    self.apply_parts(focal, true);
                    self.apply_parts(center, true);
                    self.tracking.record(now, parts);
                }
                let handled = pinch.can_transform && self.has_enabled_pinch_transform();
                self.mode = Mode::Pinch(pinch);
                return handled;
            }
            Mode::BoxZoom => {}
            Mode::NoDrag { .. } | Mode::Idle | Mode::Ignored => return false,
        }
        true
    }

    fn tap_drag_step(&mut self, dy: f64, now: f64) {
        if self.options.axes.zoom.enabled && self.options.gestures.tap_drag.enabled {
            let td = self.options.gestures.tap_drag;
            let parts = scalar_parts(Axis::Zoom, dy * td.zoom_per_px, resolve_anchor(td.anchor, self.pointers[0].down));
            self.apply_parts(parts, true);
            self.tracking.record(now, parts);
        }
    }

    fn up(&mut self, id: u32, position: Option<DVec2>, now: f64) -> bool {
        let Some(index) = self.pointers.iter().position(|p| p.id == id) else { return false };
        let pointer = self.pointers.remove(index);
        let cancelled = position.is_none();
        if cancelled && !self.pointers.is_empty() {
            self.finish(now, Finish::Cancel);
            self.mode = Mode::Ignored;
            return true;
        }
        let end = |finish: Finish| if cancelled { Finish::Cancel } else { finish };
        match self.mode {
            Mode::Pinch(pinch) if !self.pointers.is_empty() => {
                let tap = pinch.tap && now - pointer.down_at < self.double_tap_interval_ms();
                self.mode = if tap {
                    Mode::Pinch(pinch)
                } else if !pinch.claimed {
                    if self.can_pan_drag(self.pointers[0]) {
                        self.pointers[0].down = self.pointers[0].position;
                        Mode::Press { tap_drag: false, long_pressed: true }
                    } else {
                        Mode::NoDrag { staged_release: false }
                    }
                } else {
                    self.tracking.stage(now);
                    if self.can_pan_drag(self.pointers[0]) { Mode::Pan } else { Mode::NoDrag { staged_release: true } }
                };
            }
            Mode::Pinch(pinch) => {
                self.finish(now, end(if pinch.tap { Finish::Settle } else { Finish::Glide }));
                if pinch.tap && !cancelled {
                    let mid = (pinch.last[0] + pinch.last[1]) * 0.5;
                    self.events.push(GestureEvent::TwoFingerTap { position: to_screen(mid) });
                    let two = self.options.gestures.two_finger_tap;
                    if two.enabled {
                        self.tap_zoom(mid, two.zoom_levels, two.anchor, now);
                    }
                }
            }
            Mode::Pan if !self.pointers.is_empty() => {}
            Mode::Press { tap_drag, long_pressed } if self.pointers.is_empty() => {
                if tap_drag {
                    self.last_tap = None;
                }
                self.finish(now, end(Finish::Settle));
                if !cancelled && !long_pressed {
                    let pos = if tap_drag { pointer.down } else { pointer.position };
                    if now - pointer.down_at >= self.long_press_ms() {
                        self.last_tap = None;
                        self.events.push(GestureEvent::LongPress { id: pointer.id, position: to_screen(pos) });
                    } else if tap_drag {
                        let screen = to_screen(pos);
                        self.events.extend([
                            GestureEvent::Tap { id: pointer.id, position: screen },
                            GestureEvent::DoubleTap { id: pointer.id, position: screen },
                        ]);
                        self.double_tap_zoom(pointer, pos, now);
                    } else {
                        self.tap(pointer, now);
                    }
                }
            }
            Mode::TapDrag if self.pointers.is_empty() => {
                self.last_tap = None;
                self.finish(now, end(Finish::Glide));
            }
            Mode::BoxZoom => {
                self.finish(now, end(Finish::Stop));
                if !cancelled && self.box_zoom_enabled() {
                    self.zoom_to_box(pointer.down, position.unwrap_or(pointer.position));
                }
            }
            Mode::Pan | Mode::Rotate => self.finish(now, end(Finish::Glide)),
            Mode::NoDrag { staged_release } if self.pointers.is_empty() => {
                self.finish(now, end(if staged_release { Finish::Glide } else { Finish::Stop }));
            }
            Mode::PendingDrag => {
                self.pending_moves.clear();
                if self.pointers.is_empty() {
                    self.finish(now, end(Finish::Stop));
                }
            }
            _ if self.pointers.is_empty() => self.finish(now, end(Finish::Stop)),
            _ => {}
        }
        true
    }

    fn tap(&mut self, pointer: Pointer, now: f64) {
        let (id, position) = (pointer.id, pointer.position);
        self.events.push(GestureEvent::Tap { id, position: to_screen(position) });
        if self.follows_tap(pointer.kind, pointer.down, pointer.down_at) {
            self.last_tap = None;
            self.events.push(GestureEvent::DoubleTap { id, position: to_screen(position) });
            self.double_tap_zoom(pointer, position, now);
        } else {
            let interval = self.double_tap_interval_ms();
            if interval == 0.0 {
                self.last_tap = None;
                self.events.push(GestureEvent::SingleTap { id, position: to_screen(position) });
            } else {
                self.last_tap =
                    Some(PendingTap { id, position, at: now, kind: pointer.kind, confirm_at: Some(now + interval) });
            }
        }
    }

    fn double_tap_zoom(&mut self, pointer: Pointer, at: DVec2, now: f64) {
        let dt = self.options.gestures.double_tap;
        if dt.enabled {
            let levels = if pointer.flags.zoom_out || self.modes.zoom_out { -dt.zoom_levels } else { dt.zoom_levels };
            self.tap_zoom(at, levels, dt.anchor, now);
        }
    }

    fn tap_zoom(&mut self, at: DVec2, levels: f64, anchor: GestureAnchor, now: f64) {
        if levels != 0.0 {
            self.delta(resolve_anchor(anchor, at), true, [0.0, 0.0, levels, 0.0, 0.0], now);
        }
    }

    fn finish(&mut self, now: f64, finish: Finish) {
        self.pending_moves.clear();
        match finish {
            Finish::Cancel => {
                self.mode = Mode::Idle;
                self.caught_glide = None;
                self.deltas = None;
                self.last_tap = None;
                self.cancel_phase();
            }
            Finish::Stop => {
                self.mode = Mode::Idle;
                self.caught_glide = None;
                self.end_phase(None, now);
            }
            Finish::Settle => self.release(Release::default(), false, now),
            Finish::Glide => {
                let release = self.tracking.release(now);
                self.release(release, true, now);
            }
        }
    }

    fn release(&mut self, mut release: Release, inferred: bool, now: f64) {
        self.mode = Mode::Idle;
        if inferred {
            let camera = self.camera.camera();
            for axis in Axis::ALL {
                let speed = &mut release.speeds[ZOOM + axis.index()];
                if *speed != 0.0
                    && let (Some(detent), Some(cur)) = (self.options.axis(axis).detent, axis.value(&camera))
                {
                    *speed *= detent.gain(cur, axis.circular());
                }
            }
        }
        let caught_glide = self
            .caught_glide
            .take()
            .and_then(|end| end.take())
            .filter(|end| self.options.carry_caught_glide && end.outcome == TransitionOutcome::Cancelled)
            .map(|end| end.velocity);
        let momentum = release.into_momentum(caught_glide, &self.options);
        self.end_phase(Some(&momentum), now);
    }

    fn follows_tap(&self, kind: PointerKind, position: DVec2, now: f64) -> bool {
        self.last_tap.is_some_and(|tap| {
            tap.kind == kind
                && now - tap.at < self.double_tap_interval_ms()
                && tap.position.distance(position) < self.options.metrics.double_tap_slop
        })
    }

    fn zoom_to_box(&mut self, a: DVec2, b: DVec2) {
        let size = (b - a).abs();
        if size.x < 1.0 || size.y < 1.0 {
            return;
        }
        let Some((center, zoom)) = self.camera.camera_for_box(to_screen(a), to_screen(b)) else { return };
        let range = self.camera.zoom_range();
        let target = zoom.max(range.min).min(range.max);
        let duration = self.options.gestures.box_zoom.duration;
        let (mode, animation) = if duration.is_zero() {
            (CameraUpdateMode::Jump, AnimationOptions::default())
        } else {
            (
                CameraUpdateMode::Ease,
                AnimationOptions {
                    duration: Some(duration),
                    easing: Some(EASE),
                    transition_id: Some(self.options.transition_id),
                    ..AnimationOptions::default()
                },
            )
        };
        self.step_to(&CameraUpdate {
            mode,
            camera: CameraOptions { center: Some(center), zoom: Some(target), ..Default::default() },
            animation,
            phase: GesturePhase::None,
        });
    }

    fn delta(&mut self, anchor: Option<DVec2>, discrete: bool, mut amounts: [f64; PARTS], now: f64) -> bool {
        for (amount, on) in amounts.iter_mut().zip(self.enabled_parts()) {
            if !on || !amount.is_finite() {
                *amount = 0.0;
            }
        }
        if amounts == [0.0; PARTS] {
            return false;
        }
        let duration = self.step_duration_ms();
        let max_zoom = self.options.gestures.deltas.max_step_zoom;
        let mut gesture = self.deltas.unwrap_or(DeltaGesture { idle_until: now, eases: [None; PARTS] });
        gesture.idle_until = now + self.delta_idle_ms();
        if !self.begun {
            self.tracking.reset(now);
        }
        self.begin();
        if discrete && duration > 0.0 {
            for (part, amount) in amounts.into_iter().enumerate() {
                if amount != 0.0 {
                    gesture.eases[part] =
                        Some(StepEase::retarget(gesture.eases[part], amount, anchor, now, duration, |v| {
                            if part == ZOOM { within_zoom_range(&self.camera, v) } else { v }
                        }));
                }
            }
        } else {
            amounts[ZOOM] = if discrete {
                within_zoom_range(&self.camera, amounts[ZOOM])
            } else {
                amounts[ZOOM].clamp(-max_zoom, max_zoom)
            };
            let parts = amounts.map(|v| (v, anchor));
            self.apply_parts(parts, !discrete);
            if !discrete && matches!(self.mode, Mode::Idle) {
                self.tracking.record(now, parts);
            }
        }
        self.deltas = Some(gesture);
        true
    }

    fn delta_end(&mut self, fling: Option<Fling>, now: f64) -> bool {
        if !matches!(self.mode, Mode::Idle) {
            return false;
        }
        let under_way = self.begun && self.deltas.is_some();
        let release = match fling {
            Some(fling) => self.fling_release(fling),
            None if under_way => self.tracking.release(now),
            None => return false,
        };
        if !under_way {
            if release.is_empty() {
                return false;
            }
            self.begin();
        }
        if self.deltas.is_some_and(|d| d.eases.iter().all(Option::is_none)) {
            self.deltas = None;
        }
        self.release(release, fling.is_none(), now);
        true
    }

    fn fling_release(&self, fling: Fling) -> Release {
        let anchor = fling.anchor.map(to_vec2);
        let raw = [fling.pan.x, fling.pan.y, fling.zoom, fling.bearing, fling.pitch];
        let mut speeds = [0.0; PARTS];
        for ((slot, val), on) in speeds.iter_mut().zip(raw).zip(self.enabled_parts()) {
            if on && val.is_finite() {
                *slot = val;
            }
        }
        if !fling.pan.x.is_finite() || !fling.pan.y.is_finite() {
            speeds[PAN_X] = 0.0;
            speeds[PAN_Y] = 0.0;
        }
        Release { speeds, anchors: [anchor; 4] }
    }

    fn delta_cancel(&mut self, now: f64) -> bool {
        if !matches!(self.mode, Mode::Idle) || self.deltas.is_none() {
            return false;
        }
        self.finish(now, Finish::Cancel);
        true
    }
}

fn resolve_anchor(anchor: GestureAnchor, focal: DVec2) -> Option<DVec2> {
    match anchor {
        GestureAnchor::FocalPoint => Some(focal),
        GestureAnchor::CameraCenter => None,
    }
}

fn within_zoom_range(camera: &impl GestureCamera, levels: f64) -> f64 {
    let zoom = camera.camera().zoom.unwrap_or(0.0);
    let range = camera.zoom_range();
    levels.clamp((range.min - zoom).min(0.0), (range.max - zoom).max(0.0))
}

fn angle(a: DVec2, b: DVec2) -> f64 {
    a.perp_dot(b).atan2(a.dot(b)).to_degrees()
}

#[cfg(test)]
#[path = "recognizer_test/mod.rs"]
mod recognizer_test;
