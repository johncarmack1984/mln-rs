//! The camera the recognizer moves: `mln_runtime::Map`, and in this crate's
//! tests a bare transform.

use std::sync::Arc;

use mln_style::geo::LatLng;
use mln_style::range::Range;
use mln_style::size::Size;
use parking_lot::Mutex;

use crate::camera::{CameraDelta, CameraOptions, CameraUpdate, TransformState, TransitionEnd};
use crate::geo::ScreenCoordinate;
use crate::gestures::options::{Axis, Detent};

/// Filters continuous axis deltas in `delta` against the live `camera` pose
/// using `detents` (`[zoom, bearing, pitch]`), returning the adjusted delta.
#[must_use]
pub fn apply_detents(camera: &CameraOptions, delta: &CameraDelta, detents: [Option<Detent>; 3]) -> CameraDelta {
    let mut out = delta.clone();
    let step = |axis: Axis, value: f64| -> f64 {
        match (detents[axis.index()], axis.value(camera)) {
            (Some(detent), Some(cur)) => detent.step(cur, value, axis.circular()) - cur,
            _ => value,
        }
    };
    if let (Some(scale), Some(detent), Some(cur)) =
        (out.scale.filter(|s| *s > 0.0), detents[Axis::Zoom.index()], Axis::Zoom.value(camera))
    {
        out.scale = Some((detent.step(cur, scale.log2(), Axis::Zoom.circular()) - cur).exp2());
    }
    if let Some(bearing) = out.bearing {
        out.bearing = Some(step(Axis::Bearing, bearing));
    }
    if let Some(pitch) = out.pitch {
        out.pitch = Some(step(Axis::Pitch, pitch));
    }
    out
}

/// What the recognizer needs from a camera: to read it, and
/// the map's two camera calls, which carry each change's gesture
/// phase. The calls may apply later, as a runtime's commands do: the
/// recognizer reads what the camera shows by then. It is the recognizer's
/// only tie to the map.
pub trait GestureCamera {
    /// The viewport's width and height, in logical pixels.
    fn viewport(&self) -> Size;
    fn camera(&self) -> CameraOptions;
    /// The least and greatest zoom the camera may take at its center (see
    /// [`zoom_range`]).
    fn zoom_range(&self) -> Range<f64>;
    fn lat_lng_for_pixel(&self, pixel: ScreenCoordinate) -> Option<LatLng>;
    /// The `(center, zoom)` that fits the screen box from `a` to `b` (logical
    /// pixels, y down) in the viewport, or `None` when the box is degenerate or
    /// covers no visible ground (such as a box drawn in the sky).
    fn camera_for_box(&self, a: ScreenCoordinate, b: ScreenCoordinate) -> Option<(LatLng, f64)> {
        let width = (b.x - a.x).abs();
        let height = (b.y - a.y).abs();
        if width < 1.0 || height < 1.0 {
            return None;
        }
        let center = self.lat_lng_for_pixel(ScreenCoordinate::new(f64::midpoint(a.x, b.x), f64::midpoint(a.y, b.y)))?;
        let Size { width: vw, height: vh } = self.viewport();
        let zoom_delta = (f64::from(vw) / width).min(f64::from(vh) / height).log2();
        let current_zoom = self.camera().zoom.unwrap_or(0.0);
        zoom_delta.is_finite().then_some((center, current_zoom + zoom_delta))
    }
    /// Applies a delta as [`Map::apply_camera_delta`](crate::map::Map::apply_camera_delta)
    /// does. The recognizer only sends valid deltas.
    fn apply_camera_delta(&mut self, delta: &CameraDelta);
    /// Applies a delta after filtering continuous axes through `detents`
    /// (`[zoom, bearing, pitch]`) against the camera's live pose in command
    /// order. Synchronous cameras inherit the default.
    fn apply_camera_delta_with_detents(&mut self, delta: &CameraDelta, detents: [Option<Detent>; 3]) {
        let filtered = apply_detents(&self.camera(), delta, detents);
        self.apply_camera_delta(&filtered);
    }
    /// Applies a gesture's last delta, as `apply_camera_delta` does, and
    /// returns how its command ends: the end of the momentum it starts,
    /// whose speed a press that stops it can carry.
    fn release(&mut self, delta: &CameraDelta) -> PendingEnd;
    fn update_camera(&mut self, update: &CameraUpdate);
    fn cancel_transitions_with_id(&mut self, transition_id: u64);
}

/// Where a camera command's end arrives: the camera keeps a clone and sets
/// it when the command ends, and the recognizer takes it.
#[derive(Clone, Debug, Default)]
pub struct PendingEnd(Arc<Mutex<Option<TransitionEnd>>>);

impl PendingEnd {
    pub fn set(&self, end: TransitionEnd) {
        *self.0.lock() = Some(end);
    }

    /// The command's end, once it has come; `None` before.
    #[must_use]
    pub(crate) fn take(&self) -> Option<TransitionEnd> {
        self.0.lock().take()
    }

    #[must_use]
    pub(crate) fn has_ended(&self) -> bool {
        self.0.lock().is_some()
    }
}

/// The least and greatest zoom that `state` may take at `latitude`: on the
/// globe the least falls toward the poles, and `ConstrainMode::Screen` bounds
/// raise it to the zoom they fill the screen at.
#[must_use]
pub fn zoom_range(state: &TransformState, latitude: f64) -> Range<f64> {
    let min = state.min_zoom_at_latitude(latitude);
    let min = state.min_zoom_for_screen_bounds().map_or(min, |bounds| min.max(bounds));
    let max = state.limits().max_zoom;
    // Bounds too small to fill the screen at the greatest zoom hold the
    // camera there.
    Range::new(min.min(max), max)
}
