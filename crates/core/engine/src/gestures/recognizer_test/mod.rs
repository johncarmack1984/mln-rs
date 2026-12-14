// The rig holds the transform's clock and moves it a frame at a time: each
// frame samples the animations 16 ms after the one before, and commands
// start at the latest frame's time, however slowly the test runs. The
// rig's camera is a bare transform (`TestCamera`), which needs no renderer.

use std::ops::{Deref, DerefMut};
use std::time::Duration;

use approx::assert_abs_diff_eq;
use mln_style::geo::{LatLng, LatLngBounds, WrapMode};
use mln_style::hash::HashMap;
use mln_style::range::Range;
use mln_style::size::Size;
use mln_style::time::Instant;

use super::*;
use crate::camera::transform::{CameraCommandId, Transform, TransformEvent};
use crate::camera::{CameraLimits, ConstrainMode, MomentumDecay, MomentumSnap, ViewProjection};
use crate::gestures::{Axis, Detent, Notch};
use crate::map::{CameraChange, CameraParts};

/// A transform as the recognizer's camera. It sets its releases' commands'
/// ends, and keeps each camera change that started.
struct TestCamera {
    transform: Transform,
    /// Where the end of each release's command goes, until it ends.
    ends: HashMap<CameraCommandId, PendingEnd>,
    changes: Vec<CameraChange>,
    /// The momentum of the last release.
    released: Option<CameraMomentum>,
}

impl TestCamera {
    /// Takes what the transform reported.
    fn take_events(&mut self) {
        for event in self.transform.drain_events() {
            match event {
                TransformEvent::CommandEnded(end) => {
                    if let Some(pending) = self.ends.remove(&end.command) {
                        pending.set(end.end);
                    }
                }
                TransformEvent::CameraWillChange(change) => self.changes.push(change),
                _ => {}
            }
        }
    }
}

impl Deref for TestCamera {
    type Target = Transform;

    fn deref(&self) -> &Transform {
        &self.transform
    }
}

impl DerefMut for TestCamera {
    fn deref_mut(&mut self) -> &mut Transform {
        &mut self.transform
    }
}

impl GestureCamera for TestCamera {
    fn viewport(&self) -> Size {
        self.transform.state().view().size()
    }

    fn camera(&self) -> CameraOptions {
        self.transform.camera_options(None)
    }

    fn zoom_range(&self) -> Range<f64> {
        let state = self.transform.state();
        crate::gestures::zoom_range(state, state.view().center(WrapMode::Unwrapped).latitude())
    }

    fn lat_lng_for_pixel(&self, pixel: ScreenCoordinate) -> Option<LatLng> {
        self.transform.screen_coordinate_to_lat_lng(&pixel, WrapMode::Unwrapped).ok()
    }

    fn camera_for_box(&self, a: ScreenCoordinate, b: ScreenCoordinate) -> Option<(LatLng, f64)> {
        crate::camera::ViewConverter::from_engine_view(self.transform.view().clone()).camera_for_box(a, b)
    }

    fn apply_camera_delta(&mut self, delta: &CameraDelta) {
        let applied = self.transform.apply_camera_delta(delta);
        assert!(applied.is_ok(), "{applied:?}");
        self.take_events();
    }

    fn release(&mut self, delta: &CameraDelta) -> PendingEnd {
        self.released = delta.momentum;
        let command = self.transform.apply_camera_delta(delta).expect("a valid delta");
        let end = PendingEnd::default();
        self.ends.insert(command, end.clone());
        self.take_events();
        end
    }

    fn update_camera(&mut self, update: &CameraUpdate) {
        self.transform.update_camera(update);
        self.take_events();
    }

    fn cancel_transitions_with_id(&mut self, transition_id: u64) {
        self.transform.cancel_transitions_with_id(transition_id);
        self.take_events();
    }
}

fn transform() -> Transform {
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(Size::new(800, 600)).unwrap();
    transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(35.68, 139.7).unwrap()),
        zoom: Some(12.0),
        ..Default::default()
    });
    transform
}

fn p(x: f64, y: f64) -> ScreenCoordinate {
    ScreenCoordinate::new(x, y)
}

fn distance(a: ScreenCoordinate, b: ScreenCoordinate) -> f64 {
    (a.x - b.x).hypot(a.y - b.y)
}

const ROTATE: Modes = Modes { rotate: true, box_zoom: false, zoom_out: false };
const BOX: Modes = Modes { rotate: false, box_zoom: true, zoom_out: false };

/// A discrete delta, as a host maps a wheel's `n` detents: a third of a level
/// each, scrolling down zooming out.
fn detents(at: ScreenCoordinate, n: f64) -> Input {
    zoom_delta(at, true, -n / 3.0)
}

/// A continuous delta, as a host maps a trackpad's scroll: 1/300 level per
/// pixel, scrolling down zooming out.
fn pixels(at: ScreenCoordinate, px: f64) -> Input {
    zoom_delta(at, false, -px / 300.0)
}

fn zoom_delta(position: ScreenCoordinate, discrete: bool, zoom: f64) -> Input {
    Input::Delta { anchor: Some(position), discrete, pan: p(0.0, 0.0), zoom, bearing: 0.0, pitch: 0.0 }
}

/// A discrete delta that pans, turns or tilts, as a host maps a key.
fn key(pan: ScreenCoordinate, bearing: f64, pitch: f64) -> Input {
    Input::Delta { anchor: None, discrete: true, pan, zoom: 0.0, bearing, pitch }
}

struct Rig {
    input: GestureRecognizer<TestCamera>,
    now: f64,
    time: Instant,
}

impl Rig {
    fn new() -> Self {
        Self::with(&GestureOptions::default())
    }

    fn with(options: &GestureOptions) -> Self {
        let mut camera = transform();
        let time = crate::tests::hold_clock(&camera.frame_clock());
        camera.drain_events().for_each(drop);
        let camera = TestCamera { transform: camera, ends: HashMap::default(), changes: Vec::new(), released: None };
        Rig { input: GestureRecognizer::with_options(camera, options.clone()).unwrap(), now: 1000.0, time }
    }

    fn center(&self) -> LatLng {
        self.input.camera.camera().center.unwrap()
    }

    fn zoom(&self) -> f64 {
        self.input.camera.camera().zoom.unwrap()
    }

    fn bearing(&self) -> f64 {
        self.input.camera.camera().bearing.unwrap()
    }

    fn pitch(&self) -> f64 {
        self.input.camera.camera().pitch.unwrap()
    }

    fn unproject(&self, at: ScreenCoordinate) -> LatLng {
        self.input.camera.lat_lng_for_pixel(at).unwrap()
    }

    fn project(&self, ground: LatLng) -> ScreenCoordinate {
        self.input.camera.lat_lng_to_screen_coordinate(&ground)
    }

    fn send(&mut self, input: Input) {
        self.input.handle(input, self.now);
    }

    fn down(&mut self, id: u32, kind: PointerKind, x: f64, y: f64) {
        self.down_action(id, kind, x, y, DragAction::Pan, PointerFlags::for_kind(kind));
    }

    fn down_action(
        &mut self,
        id: u32,
        kind: PointerKind,
        x: f64,
        y: f64,
        drag_action: DragAction,
        flags: PointerFlags,
    ) {
        self.send(Input::PointerDown { id, kind, position: p(x, y), drag_action, flags });
    }

    fn down_with(&mut self, id: u32, kind: PointerKind, x: f64, y: f64, modes: Modes) {
        let drag_action = if modes.rotate {
            DragAction::Rotate
        } else if modes.box_zoom {
            DragAction::BoxZoom
        } else {
            DragAction::Pan
        };
        let mut flags = PointerFlags::for_kind(kind);
        flags.zoom_out = modes.zoom_out;
        self.down_action(id, kind, x, y, drag_action, flags);
    }

    fn to(&mut self, id: u32, x: f64, y: f64) {
        self.send(Input::PointerMove { id, position: p(x, y) });
    }

    fn up(&mut self, id: u32, x: f64, y: f64) {
        self.send(Input::PointerUp { id, position: p(x, y) });
    }

    /// One update of a pinch the platform recognized around (200, 200), as a
    /// host sends it: scaling by `scale` and turning the fingers `rotation`
    /// degrees clockwise.
    fn pinch(&mut self, scale: f64, rotation: f64) {
        let (anchor, pan) = (Some(p(200.0, 200.0)), p(0.0, 0.0));
        self.send(Input::Delta { anchor, discrete: false, pan, zoom: scale.log2(), bearing: -rotation, pitch: 0.0 });
    }

    /// A scroll the platform recognized, as Android Auto's `onScroll`: the
    /// content moves `dx` px right, at once.
    fn scroll(&mut self, dx: f64) {
        self.send(Input::Delta { anchor: None, discrete: false, pan: p(dx, 0.0), zoom: 0.0, bearing: 0.0, pitch: 0.0 });
    }

    fn delta_end(&mut self, fling: Option<Fling>) -> bool {
        self.input.handle(Input::DeltaEnd { fling }, self.now)
    }

    /// One display frame: 16 ms on, for the recognizer and the transform.
    /// Returns whether either needs another.
    fn frame(&mut self) -> bool {
        self.now += 16.0;
        // The recognizer has work of its own: deltas easing or idling, or a
        // deadline. Frames that only watch a gesture for notches wait for
        // input.
        let next = self.input.tick(self.now);
        let gesture = self.input.deltas.is_some() || matches!(next, Some(NextTick::At(_)));
        self.time += Duration::from_millis(16);
        self.input.camera.update_transitions(Some(self.time));
        self.input.camera.frame_clock().hold(Some(self.time));
        self.input.camera.take_events();
        gesture || self.input.camera.in_transition()
    }

    /// Runs frames until nothing moves; returns how many.
    fn settle(&mut self) -> u32 {
        let mut frames = 0;
        while self.frame() {
            frames += 1;
            assert!(frames < 1000, "settles");
        }
        frames
    }

    /// A mouse drag from `x` to the right at `speed` px per 16 ms move,
    /// released at once; returns where the ground under its start ends up
    /// once everything settles, relative to the release point.
    fn fling(&mut self, x: f64, speed: f64) -> f64 {
        let ground = self.unproject(p(x, 300.0));
        self.down(1, PointerKind::Mouse, x, 300.0);
        let mut at = x;
        for _ in 0..8 {
            self.now += 16.0;
            at += speed;
            self.to(1, at, 300.0);
        }
        self.up(1, at, 300.0);
        self.settle();
        self.project(ground).x - at
    }
}

/// The pan friction's glide from `speed` px/s: (v − 10 px/s) / (ln 2 / 140 ms).
fn glide(speed: f64) -> f64 {
    (speed - 10.0) / (std::f64::consts::LN_2 / 0.14)
}

/// A rig on the globe, centered at `latitude`.
fn globe_rig(latitude: f64, zoom: f64, pitch: f64) -> Rig {
    let mut rig = Rig::new();
    rig.input.camera.set_projection(ViewProjection::vertical_perspective());
    rig.input.camera.jump_to(&CameraOptions {
        center: Some(LatLng::new(latitude, 20.0).unwrap()),
        zoom: Some(zoom),
        pitch: Some(pitch),
        ..Default::default()
    });
    rig
}

/// The points from `from` to `to`, at most `step` px apart.
fn line(from: ScreenCoordinate, to: ScreenCoordinate, step: f64) -> Vec<ScreenCoordinate> {
    let steps = (distance(from, to) / step).ceil();
    (0..=steps as u32)
        .map(|i| {
            let t = f64::from(i) / steps;
            p(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t)
        })
        .collect()
}

/// Taps at `x, y`, presses there again and drags `dy` down in 16 px moves a
/// frame apart, then holds still before lifting, or lifts at once to glide.
fn tap_drag(rig: &mut Rig, x: f64, y: f64, dy: f64, glide: bool) {
    rig.down(1, PointerKind::Touch, x, y);
    rig.up(1, x, y);
    rig.now += 150.0;
    rig.down(1, PointerKind::Touch, x, y);
    let mut at = y;
    while (at - y).abs() < dy.abs() {
        rig.now += 16.0;
        at += 16.0 * dy.signum();
        rig.to(1, x, at);
        rig.frame();
    }
    if !glide {
        rig.now += 300.0;
    }
    rig.up(1, x, at);
    rig.settle();
}

mod deltas_and_notches;
mod pan_and_drag;
mod pinch_and_zoom;
mod taps;
