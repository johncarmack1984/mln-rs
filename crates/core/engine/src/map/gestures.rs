//! [`GestureCamera`] implementation for [`Map`], so
//! `GestureRecognizer<mln_engine::Map>` drives the map directly.

use mln_style::geo::LatLng;

use super::Map;
use crate::camera::{CameraDelta, CameraUpdate};
use crate::geo::ScreenCoordinate;
use crate::gestures::GestureCamera;
use crate::log_target;

impl GestureCamera for Map {
    fn zoom_headroom(&self) -> (f64, f64) {
        self.transform_state().zoom_headroom()
    }

    fn camera_for_box(&self, a: ScreenCoordinate, b: ScreenCoordinate) -> Option<(LatLng, f64)> {
        self.view_converter().camera_for_box(a, b)
    }

    fn apply_camera_delta(&mut self, delta: &CameraDelta) {
        if let Err(error) = self.apply_camera_delta(delta) {
            tracing::warn!(target: log_target::GENERAL, error = %error, "A gesture's camera delta failed");
        }
    }

    fn update_camera(&mut self, update: &CameraUpdate) {
        let _ = self.update_camera(update);
    }
}
