//! A map as the camera that `mln_engine::gestures`' recognizer moves: it reads the
//! map's published snapshot and ground, and sends camera commands, without
//! waiting for them.

use mln_engine::camera::{CameraDelta, CameraOptions, CameraUpdate};
use mln_engine::geo::ScreenCoordinate;
use mln_engine::gestures::{Detent, GestureCamera, PendingEnd};
use mln_style::geo::{LatLng, WrapMode};
use mln_style::range::Range;
use mln_style::size::Size;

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
    fn viewport(&self) -> Size {
        self.published(|state| state.snapshot.view.extent.size).unwrap_or_default()
    }

    fn camera(&self) -> CameraOptions {
        self.published(|state| CameraOptions::from(state.snapshot.view.camera)).unwrap_or_default()
    }

    fn zoom_range(&self) -> Range<f64> {
        self.published(|state| state.zoom_range).unwrap_or(Range::new(0.0, 0.0))
    }

    /// On the ground the map draws, so that a box zoom over terrain centers
    /// on the ground it boxed, and in the projection it draws in.
    fn lat_lng_for_pixel(&self, pixel: ScreenCoordinate) -> Option<LatLng> {
        self.view_converter(None).ok()?.lat_lng_for_pixel(&pixel, WrapMode::Unwrapped).ok()
    }

    fn camera_for_box(&self, a: ScreenCoordinate, b: ScreenCoordinate) -> Option<(LatLng, f64)> {
        self.view_converter(None).ok()?.camera_for_box(a, b)
    }

    fn apply_camera_delta(&mut self, delta: &CameraDelta) {
        sent(Map::apply_camera_delta(self, delta.clone(), Reply::ignore()));
    }

    fn apply_camera_delta_with_detents(&mut self, delta: &CameraDelta, detents: [Option<Detent>; 3]) {
        sent(self.apply_gesture_delta(delta.clone(), detents, Reply::ignore()));
    }

    fn release(&mut self, delta: &CameraDelta) -> PendingEnd {
        let end = PendingEnd::default();
        let ended = end.clone();
        sent(self.apply_camera_delta_then(
            delta.clone(),
            move |result| {
                if let Ok(result) = result {
                    ended.set(result);
                }
            },
            Reply::ignore(),
        ));
        end
    }

    fn update_camera(&mut self, update: &CameraUpdate) {
        sent(Map::update_camera(self, update.clone(), Reply::ignore()));
    }

    fn cancel_transitions_with_id(&mut self, transition_id: u64) {
        sent(self.cancel_camera_transitions_with_id(transition_id, Reply::ignore()));
    }
}
