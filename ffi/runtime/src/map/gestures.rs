//! A map as the camera that `mln_engine::gestures`' recognizer moves: it reads the
//! map's published snapshot and ground, and sends camera commands, without
//! waiting for them.

use mln_engine::camera::{CameraDelta, CameraUpdate};
use mln_engine::geo::ScreenCoordinate;
use mln_engine::gestures::GestureCamera;
use mln_style::geo::LatLng;

use crate::completion::Reply;
use crate::log_target;
use crate::map::Map;

/// Logs a command that a released map refused, which the recognizer can't
/// act on.
fn sent<T>(result: Result<T, mln_style::error::Error>) -> Option<T> {
    result
        .map_err(
            |error| tracing::warn!(target: log_target::GENERAL, error = %error, "A gesture's camera command failed"),
        )
        .ok()
}

impl GestureCamera for Map {
    fn zoom_headroom(&self) -> (f64, f64) {
        self.published(|state| state.zoom_headroom).unwrap_or_default()
    }

    fn camera_for_box(&self, a: ScreenCoordinate, b: ScreenCoordinate) -> Option<(LatLng, f64)> {
        self.view_converter(None).ok()?.camera_for_box(a, b)
    }

    fn apply_camera_delta(&mut self, delta: &CameraDelta) {
        sent(Map::apply_camera_delta(self, delta.clone(), Reply::ignore()));
    }

    fn update_camera(&mut self, update: &CameraUpdate) {
        sent(Map::update_camera(self, update.clone(), Reply::ignore()));
    }
}
