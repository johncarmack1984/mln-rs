//! Feedback from the axes a gesture actually moves.

use std::sync::Arc;
use std::time::Duration;

use mln_style::error::Error;
use mln_style::time::Instant;

use super::{CameraParts, Transform, TransformEvent};
use crate::camera::constraints::PeriodicGrid;
use crate::camera::{CameraAxis as Axis, CameraNotch, CameraNotches, Notch, NotchSource};

#[derive(Default)]
pub(super) struct NotchTracker([AxisTracker; 3]);

#[derive(Default)]
struct AxisTracker {
    // Offsets from the last sampled value to the edges of the band already
    // visited. All grids on an axis share the same capture and rearm radii.
    disarmed: [f64; 2],
    last_value: Option<f64>,
    last_event: Option<Instant>,
}

impl AxisTracker {
    fn sample(&mut self, axis: Axis, notches: &[Notch], from: f64, to: f64, now: Instant) -> Option<(f64, u32)> {
        let circular = axis.circular();
        let travel = PeriodicGrid::signed_delta(circular, from, to);
        if travel == 0.0 {
            return None;
        }
        // An unsampled camera jump invalidates the band from the earlier pose,
        // while keeping the axis's cooldown intact.
        if self.last_value.is_some_and(|prev| PeriodicGrid::signed_delta(circular, prev, from).abs() > 1e-9) {
            self.disarmed = [0.0; 2];
        }
        self.last_value = Some(to);
        let capture = if axis == Axis::Zoom { 0.02 } else { 1.0 };
        let low = self.disarmed[0].min(-capture);
        let high = self.disarmed[1].max(capture);
        // Move the band with the camera, rearming points more than two
        // capture radii away, even during cooldown.
        self.disarmed = [(low - travel).clamp(-2.0 * capture, -capture), (high - travel).clamp(capture, 2.0 * capture)];
        if self.last_event.is_some_and(|last| now.saturating_duration_since(last) < Duration::from_millis(50)) {
            return None;
        }
        let (begin, end) =
            if travel > 0.0 { (from + high, from + travel + capture) } else { (from + low, from + travel - capture) };
        if (travel > 0.0 && end <= begin) || (travel < 0.0 && end >= begin) {
            return None;
        }
        let hit = notches.iter().find_map(|notch| {
            let grid = PeriodicGrid::new(notch.spacing, notch.offset, circular)?;
            grid.first_after(begin, end).map(|value| (value, notch.kind))
        })?;
        self.last_event = Some(now);
        Some(hit)
    }
}

impl NotchTracker {
    pub(super) fn reset(&mut self) {
        for tracker in &mut self.0 {
            tracker.disarmed = [0.0; 2];
            tracker.last_value = None;
        }
    }
}

impl Transform {
    pub(crate) fn set_notches(&mut self, notches: CameraNotches) -> Result<(), Error> {
        notches.validate()?;
        let old = [&self.notches.zoom, &self.notches.bearing, &self.notches.pitch];
        let new = [&notches.zoom, &notches.bearing, &notches.pitch];
        for (tracker, (before, after)) in self.notch_tracker.0.iter_mut().zip(old.into_iter().zip(new)) {
            if before != after {
                tracker.disarmed = [0.0; 2];
                tracker.last_value = None;
            }
        }
        self.notches = Arc::new(notches);
        Ok(())
    }

    pub(crate) fn notches(&self) -> &Arc<CameraNotches> {
        &self.notches
    }

    pub(super) fn axis_values(&self) -> [f64; 3] {
        Axis::ALL.map(|axis| axis.state_value(&self.state))
    }

    pub(super) fn sample_notches(&mut self, start: [f64; 3], parts: CameraParts, source: NotchSource) {
        let grids = [&self.notches.zoom, &self.notches.bearing, &self.notches.pitch];
        let mut now = None;
        for (axis, driven) in Axis::ALL.into_iter().zip([parts.zoom, parts.bearing, parts.pitch]) {
            let i = axis.index();
            if !driven || grids[i].is_empty() {
                continue;
            }
            let now = *now.get_or_insert_with(|| self.clock_now());
            let to = axis.state_value(&self.state);
            if let Some((value, kind)) = self.notch_tracker.0[i].sample(axis, grids[i], start[i], to, now) {
                self.events.push(TransformEvent::CameraNotch(CameraNotch { axis, value, kind, source }));
            }
        }
    }
}

#[cfg(test)]
#[path = "tests/notches.rs"]
mod tests;
