//! Notches: the values of the zoom, bearing and pitch where gestures report
//! feedback, from MapLibre Compose's `BearingHapticDetector`, for every
//! axis.

use crate::camera::CameraOptions;
use crate::camera::constraints::PeriodicGrid;
use crate::gestures::input::{GestureEvent, NotchSource};
use crate::gestures::options::{Axis, GestureOptions, Notch};

/// The most notches of one [`Notch`] that a single sample checks: a move
/// that crosses more reports one event all the same.
const MAX_CROSSED: usize = 64;
/// Feedback comes at most this often on an axis, in milliseconds; a notch
/// reached sooner still disarms, so it can't replay later.
const MIN_INTERVAL_MS: f64 = 50.0;

impl Axis {
    /// How near a notch a value reaches it, and how far it then moves away
    /// before the notch rearms, in the axis's unit. Compose's 1° and 2° for
    /// bearing, and pitch too; zoom's are provisional.
    fn capture_and_rearm(self) -> (f64, f64) {
        match self {
            Axis::Zoom => (0.02, 0.04),
            Axis::Bearing | Axis::Pitch => (1.0, 2.0),
        }
    }
}

/// One notch of a [`Notch`]: its index in the axis's list, and its step from
/// the offset (within a turn, for bearing).
type Key = (usize, i64);

/// The notches of one axis during one gesture.
#[derive(Debug, Default)]
struct AxisWatch {
    /// The value at the last sample.
    last: Option<f64>,
    /// Notches reached and not yet left far enough to rearm.
    disarmed: Vec<Key>,
    /// When the last event came, on the recognizer's clock.
    last_event: Option<f64>,
    /// Whether the gesture has moved the axis itself.
    driven: bool,
}

/// Watches the camera for notches from the start of a gesture until it, its
/// glide and its snap end. An axis reports once the gesture has moved it
/// ([`drive`](Self::drive)): until then the camera can carry it along, as a
/// pan on the globe carries the zoom, without feedback.
#[derive(Debug, Default)]
pub(crate) struct NotchWatch {
    axes: [AxisWatch; 3],
}

impl NotchWatch {
    /// Starts watching where the camera is: a notch it starts at doesn't
    /// report until the value leaves it and comes back.
    pub(crate) fn new(camera: &CameraOptions, options: &GestureOptions) -> NotchWatch {
        let mut watch = NotchWatch::default();
        for (axis, state) in Axis::ALL.into_iter().zip(&mut watch.axes) {
            let Some(value) = axis.value(camera) else { continue };
            let (capture, _) = axis.capture_and_rearm();
            state.last = Some(value);
            for_each_reached(axis, &options.axis(axis).notches, value, 0.0, capture, |key| state.disarmed.push(key));
        }
        watch
    }

    /// The gesture moves these axes itself, now or in the glide and snap of
    /// its release: they report from here on.
    pub(crate) fn drive(&mut self, zoom: bool, bearing: bool, pitch: bool) {
        for (state, driven) in self.axes.iter_mut().zip([zoom, bearing, pitch]) {
            state.driven |= driven;
        }
    }

    /// Whether any enabled axis with configured notches has been driven by the
    /// gesture.
    pub(crate) fn watches_any(&self, options: &GestureOptions) -> bool {
        Axis::ALL.into_iter().zip(&self.axes).any(|(axis, state)| {
            let axis_options = options.axis(axis);
            state.driven && axis_options.enabled && !axis_options.notches.is_empty()
        })
    }

    /// Samples the camera at `now`, and pushes an event with `source` for each
    /// driven axis that reached an armed notch since the last sample.
    pub(crate) fn sample(
        &mut self,
        camera: &CameraOptions,
        options: &GestureOptions,
        now: f64,
        source: NotchSource,
        events: &mut Vec<GestureEvent>,
    ) {
        for (axis, state) in Axis::ALL.into_iter().zip(&mut self.axes) {
            let axis_options = options.axis(axis);
            let Some(to) = axis.value(camera) else { continue };
            let Some(from) = state.last.replace(to) else { continue };
            if !axis_options.enabled || axis_options.notches.is_empty() {
                continue;
            }
            let (capture, rearm) = axis.capture_and_rearm();
            let notches = &axis_options.notches;
            if !state.driven {
                // Watching starts over wherever the camera carries the axis:
                // a notch it rests on when the gesture takes it up is silent,
                // as one a gesture starts at is.
                state.disarmed.clear();
                for_each_reached(axis, notches, to, 0.0, capture, |key| state.disarmed.push(key));
                continue;
            }
            let travel = PeriodicGrid::signed_delta(axis.circular(), from, to);
            if travel == 0.0 {
                continue;
            }
            let mut first = None;
            for_each_reached(axis, notches, from, travel, capture, |key| {
                if !state.disarmed.contains(&key) {
                    state.disarmed.push(key);
                    first.get_or_insert(key);
                }
            });
            state.disarmed.retain(|&key| {
                notches
                    .get(key.0)
                    .and_then(|n| PeriodicGrid::new(n.spacing, n.offset, axis.circular()))
                    .is_some_and(|grid| PeriodicGrid::distance(axis.circular(), grid.value_at(key.1), to) <= rearm)
            });
            let Some((index, step)) = first else { continue };
            if state.last_event.is_some_and(|last| now - last < MIN_INTERVAL_MS) {
                continue;
            }
            state.last_event = Some(now);
            let notch = notches[index];
            let value = PeriodicGrid::new(notch.spacing, notch.offset, axis.circular())
                .map_or(notch.offset, |grid| grid.value_at(step));
            events.push(GestureEvent::Notch { axis, value, kind: notch.kind, source });
        }
    }
}

/// Visits the notches that a move from `from` by `travel` reaches, within
/// `capture` of its path, in the order of the axis's list (zero heap
/// allocation).
fn for_each_reached(axis: Axis, notches: &[Notch], from: f64, travel: f64, capture: f64, mut visit: impl FnMut(Key)) {
    let (low, high) = (from + travel.min(0.0) - capture, from + travel.max(0.0) + capture);
    for (index, notch) in notches.iter().enumerate() {
        if let Some(grid) = PeriodicGrid::new(notch.spacing, notch.offset, axis.circular()) {
            grid.for_each_step_in_range(low, high, MAX_CROSSED, |step| visit((index, step)));
        }
    }
}

#[cfg(test)]
#[path = "notches_test.rs"]
mod notches_test;
