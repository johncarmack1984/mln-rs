//! The camera the recognizer moves: `mln_runtime::Map`, and in this crate's
//! tests a bare transform.

use mln_style::geo::LatLng;

use crate::camera::{CameraDelta, CameraUpdate};
use crate::geo::ScreenCoordinate;

/// Camera queries and commands used by the recognizer. A runtime may queue
/// commands, so a query sees the latest published state.
pub trait GestureCamera {
    /// Minimum and maximum zoom relative to the current zoom.
    fn zoom_headroom(&self) -> (f64, f64);
    /// The `(center, zoom)` that fits the screen box from `a` to `b` (logical
    /// pixels, y down) in the viewport, or `None` when the box is degenerate or
    /// covers no visible ground (such as a box drawn in the sky).
    fn camera_for_box(&self, a: ScreenCoordinate, b: ScreenCoordinate) -> Option<(LatLng, f64)>;
    /// Applies a delta as [`Map::apply_camera_delta`](crate::map::Map::apply_camera_delta)
    /// does. The recognizer only sends valid deltas.
    fn apply_camera_delta(&mut self, delta: &CameraDelta);
    fn update_camera(&mut self, update: &CameraUpdate);
}
