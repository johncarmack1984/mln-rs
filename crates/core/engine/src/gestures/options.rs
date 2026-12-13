//! How gestures move each part of the camera, how individual gestures behave,
//! and the recognizer's platform and accessibility metrics.

use std::f64::consts::PI;
use std::time::Duration;

use crate::camera::constraints::PeriodicGrid;
use crate::camera::{CameraOptions, InvalidMomentum, MomentumDecay, MomentumSnap};

/// Magnetic resistance around values every `spacing` from `offset`, in the
/// axis's unit, while a continuous gesture actively moves the axis. Bearing
/// detents lie within one turn from `offset`, as snaps and notches do.
///
/// Inside `±width` of each target, movement gain dips smoothly to
/// `1 - strength` at the target (`0.0` = pass-through, `1.0` = zero slope at
/// the target) via a strictly monotonic, invertible Hann well with no jump on
/// entry or exit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detent {
    /// Positive distance between detent targets, in the axis's unit.
    pub spacing: f64,
    /// Origin of the detent grid, in the axis's unit.
    pub offset: f64,
    /// Half-width of the magnetic well on each side of a target, in the axis's
    /// unit. Non-negative; clamped to at most half the cell spacing when
    /// applied. Setting `width` or `strength` to `0.0` disables the detent.
    pub width: f64,
    /// Resistance at the center of the well, in `[0.0, 1.0]`.
    pub strength: f64,
}

impl Detent {
    /// Gentle detent at whole zoom levels: `±0.15` level well at `0.5` strength.
    pub const ZOOM: Detent = Detent { spacing: 1.0, offset: 0.0, width: 0.15, strength: 0.5 };
    /// Gentle magnetic north detent: `±12°` well around `0°` at `0.5` strength.
    pub const BEARING: Detent = Detent { spacing: 360.0, offset: 0.0, width: 12.0, strength: 0.5 };
    /// Gentle flat-pitch detent: `±10°` well around `0°` at `0.5` strength.
    pub const PITCH: Detent = Detent { spacing: 90.0, offset: 0.0, width: 10.0, strength: 0.5 };

    /// Whether this detent applies any resistance.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.spacing.is_finite()
            && self.spacing > 0.0
            && self.offset.is_finite()
            && self.width.is_finite()
            && self.width > 0.0
            && self.strength.is_finite()
            && self.strength > 0.0
            && self.strength <= 1.0
    }

    pub(crate) fn is_valid(&self) -> bool {
        self.spacing.is_finite()
            && self.spacing > 0.0
            && self.offset.is_finite()
            && self.width.is_finite()
            && self.width >= 0.0
            && self.strength.is_finite()
            && (0.0..=1.0).contains(&self.strength)
    }

    /// Maps a continuous raw input `delta` from `current` through the detent
    /// well, returning the new displayed axis value.
    #[must_use]
    pub(crate) fn step(&self, current: f64, delta: f64, circular: bool) -> f64 {
        if !self.is_enabled() || delta == 0.0 || !current.is_finite() || !delta.is_finite() {
            return current + delta;
        }
        let s = self.strength;
        let result = if circular {
            self.step_circular(current, delta, s)
        } else {
            let cell = self.spacing;
            let displayed_w = self.width.min(0.5 * cell);
            let raw_w = displayed_w / (1.0 - 0.5 * s);
            let debt = raw_w - displayed_w;
            let raw_cell = cell + 2.0 * debt;
            if !raw_cell.is_finite() || raw_cell <= 0.0 {
                return current + delta;
            }

            let k = ((current - self.offset) / cell).round();
            let target = self.offset + k * cell;
            let r_next = inv_well(current - target, raw_w, s) + delta;
            let cell_shift = (r_next / raw_cell).round();
            let r_wrapped = r_next - cell_shift * raw_cell;
            target + cell_shift * cell + eval_well(r_wrapped, raw_w, s)
        };
        if result.is_finite() { result } else { current + delta }
    }

    /// Circular bearing detent: targets lie within one turn from `offset`
    /// (`0, spacing, …, (n-1)*spacing` modulo 360°), matching snaps and notches.
    fn step_circular(&self, current: f64, delta: f64, s: f64) -> f64 {
        let Some(grid) = PeriodicGrid::new(self.spacing, self.offset, true) else {
            return current + delta;
        };
        let (spacing, n, last_gap) = grid.circular_layout();
        let displayed_w = self.width.min(0.5 * spacing).min(0.5 * last_gap);
        if displayed_w <= 0.0 {
            return current + delta;
        }
        let raw_w = displayed_w / (1.0 - 0.5 * s);
        let debt = raw_w - displayed_w;
        let raw_step = spacing + 2.0 * debt;
        let raw_turn = 360.0 + 2.0 * n * debt;
        if !raw_turn.is_finite() || raw_turn <= 0.0 {
            return current + delta;
        }

        let rel = current - self.offset;
        let turn = (rel / 360.0).floor();
        let u = rel - turn * 360.0;
        let (target_u, target_r) = PeriodicGrid::circular_target(u, spacing, 360.0, n)
            .map_or((360.0, raw_turn), |idx| (idx * spacing, idx * raw_step));
        let r_next = target_r + inv_well(u - target_u, raw_w, s) + delta;
        let turn_shift = (r_next / raw_turn).floor();
        let r_in_turn = r_next - turn_shift * raw_turn;
        let (next_target_u, next_target_r) = PeriodicGrid::circular_target(r_in_turn, raw_step, raw_turn, n)
            .map_or((360.0, raw_turn), |idx| (idx * spacing, idx * raw_step));
        self.offset + (turn + turn_shift) * 360.0 + next_target_u + eval_well(r_in_turn - next_target_r, raw_w, s)
    }

    /// Instantaneous movement gain `dy / dr ∈ [1 - strength, 1]` at displayed
    /// value `current`.
    #[must_use]
    pub(crate) fn gain(&self, current: f64, circular: bool) -> f64 {
        if !self.is_enabled() || !current.is_finite() {
            return 1.0;
        }
        let Some(grid) = PeriodicGrid::new(self.spacing, self.offset, circular) else {
            return 1.0;
        };
        let s = self.strength;
        let displayed_w = if circular {
            let (spacing, _, last_gap) = grid.circular_layout();
            self.width.min(0.5 * spacing).min(0.5 * last_gap)
        } else {
            self.width.min(0.5 * self.spacing)
        };
        let y = -grid.nearest_delta(current);
        if displayed_w <= 0.0 || !y.is_finite() || y.abs() >= displayed_w {
            return 1.0;
        }
        let raw_w = displayed_w / (1.0 - 0.5 * s);
        let r = inv_well(y, raw_w, s);
        let gain = 1.0 - 0.5 * s * (1.0 + (PI * r / raw_w).cos());
        if gain.is_finite() { gain } else { 1.0 }
    }
}

/// Forward Hann-integral magnetic well: `C^2`-smooth everywhere, strictly
/// increasing on `(-∞, +∞)` for all `s ∈ [0, 1]`, with gain `1 - s` at `r = 0`
/// and `1` for `|r| >= w`.
fn eval_well(r: f64, w: f64, s: f64) -> f64 {
    let debt = 0.5 * s * w;
    if r >= w {
        r - debt
    } else if r <= -w {
        r + debt
    } else {
        (1.0 - 0.5 * s) * r - (debt / PI) * (PI * r / w).sin()
    }
}

/// Exact inverse of [`eval_well`] via closed form outside the well and
/// bracketed Newton/bisection inside `[-w, w]`.
fn inv_well(y: f64, w: f64, s: f64) -> f64 {
    let debt = 0.5 * s * w;
    let y_w = w - debt;
    if y >= y_w {
        return y + debt;
    }
    if y <= -y_w {
        return y - debt;
    }
    let sign = y.signum();
    let target = y.abs();
    let mut lo = 0.0;
    let mut hi = w;
    let mut r = if y_w > 0.0 { target * (w / y_w) } else { 0.0 };
    let tol = 1e-13 * w.max(1.0);
    for _ in 0..56 {
        let f = eval_well(r, w, s) - target;
        if f == 0.0 || hi - lo <= tol {
            break;
        }
        if f < 0.0 {
            lo = r;
        } else {
            hi = r;
        }
        let df = 1.0 - 0.5 * s * (1.0 + (PI * r / w).cos());
        let step = if df > 0.0 { f / df } else { f64::NAN };
        let newton = r - step;
        if newton > lo && newton < hi {
            r = newton;
            if step.abs() <= tol {
                break;
            }
        } else {
            r = f64::midpoint(lo, hi);
        }
    }
    sign * r
}

/// Values every `spacing` from `offset`, in the part's unit, that report a
/// [`GestureEvent::Notch`](crate::gestures::GestureEvent::Notch) as a gesture moves the
/// part to or across one, for the host to play as haptic feedback. Bearing
/// notches lie within one turn from the offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Notch {
    /// Positive.
    pub spacing: f64,
    pub offset: f64,
    /// The host's name for the feedback, such as which haptic to play, which
    /// the notch's events carry.
    pub kind: u32,
}

impl Notch {
    /// A bearing of 0.
    pub(crate) const BEARING: Notch = Notch { spacing: 360.0, offset: 0.0, kind: 0 };
}

/// The point that a gesture's zoom or rotation holds in place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GestureAnchor {
    /// The gesture's focal point: pointer position, pinch midpoint, or press
    /// point.
    #[default]
    FocalPoint,
    /// The camera's center, which the viewport's padding offsets.
    CameraCenter,
}

/// How gestures move the map's content.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanOptions {
    /// Whether gestures pan: drags, two fingers moving together, and deltas.
    pub enabled: bool,
    /// How a release glides; without it, the pan stops where the gesture
    /// leaves it.
    pub momentum: Option<MomentumDecay>,
}

/// How gestures move the zoom, the bearing or the pitch.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisOptions {
    /// Whether gestures move the part.
    pub enabled: bool,
    /// How a release glides; without it, the part stops where the gesture
    /// leaves it.
    pub momentum: Option<MomentumDecay>,
    /// Where the part settles once its glide ends, after a gesture that
    /// changed it.
    pub snap: Option<MomentumSnap>,
    /// Magnetic well resistance while a continuous gesture moves the part.
    pub detent: Option<Detent>,
    /// Where the part reports notches while the recognizer's gestures, their
    /// glides and their snaps move it. Several notches at one value report
    /// one event, with the kind of the first in the list.
    pub notches: Vec<Notch>,
}

/// One part of the camera that a gesture moves along a single value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// In zoom levels.
    Zoom,
    /// In degrees clockwise from north, or from a registered projection's y
    /// axis.
    Bearing,
    /// In degrees from looking straight down.
    Pitch,
}

impl Axis {
    pub(crate) const ALL: [Axis; 3] = [Axis::Zoom, Axis::Bearing, Axis::Pitch];

    pub(crate) fn index(self) -> usize {
        match self {
            Axis::Zoom => 0,
            Axis::Bearing => 1,
            Axis::Pitch => 2,
        }
    }

    pub(crate) fn circular(self) -> bool {
        self == Axis::Bearing
    }

    pub(crate) fn value(self, camera: &CameraOptions) -> Option<f64> {
        match self {
            Axis::Zoom => camera.zoom,
            Axis::Bearing => camera.bearing,
            Axis::Pitch => camera.pitch,
        }
        .filter(|value| value.is_finite())
    }
}

/// Camera-level rules: what each camera part is allowed to do, and how it
/// glides, settles, and emits haptic notches regardless of which gesture moved
/// it.
#[derive(Clone, Debug, PartialEq)]
pub struct GestureAxes {
    pub pan: PanOptions,
    pub zoom: AxisOptions,
    pub bearing: AxisOptions,
    pub pitch: AxisOptions,
}

impl Default for GestureAxes {
    fn default() -> Self {
        let axis =
            |momentum: MomentumDecay, snap: Option<MomentumSnap>, detent: Option<Detent>, notches: Vec<Notch>| {
                AxisOptions { enabled: true, momentum: Some(momentum), snap, detent, notches }
            };
        GestureAxes {
            pan: PanOptions { enabled: true, momentum: Some(MomentumDecay::PAN) },
            zoom: axis(MomentumDecay::ZOOM, None, None, Vec::new()),
            bearing: axis(
                MomentumDecay::BEARING,
                Some(MomentumSnap::BEARING),
                Some(Detent::BEARING),
                vec![Notch::BEARING],
            ),
            pitch: axis(MomentumDecay::PITCH, None, None, Vec::new()),
        }
    }
}

/// How single-pointer drags move the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragOptions {
    /// Whether single-pointer pan drags pan the map.
    pub pan: bool,
    /// Degrees of bearing per logical pixel of rightward rotate drag; negative
    /// reverses.
    pub rotate_bearing_per_px: f64,
    /// Degrees of pitch per logical pixel of downward rotate drag; negative
    /// tilts up as the pointer drags up.
    pub rotate_pitch_per_px: f64,
    /// The point held fixed while a rotate drag turns or tilts the map.
    pub rotate_anchor: GestureAnchor,
}

impl Default for DragOptions {
    fn default() -> Self {
        DragOptions {
            pan: true,
            rotate_bearing_per_px: 0.5,
            rotate_pitch_per_px: -0.5,
            rotate_anchor: GestureAnchor::CameraCenter,
        }
    }
}

/// How two-pointer pinch, twist, and tilt gestures move the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinchOptions {
    /// Whether two fingers moving together pan the map.
    pub pan: bool,
    /// Whether spreading or closing two fingers zooms the map.
    pub zoom: bool,
    /// Whether twisting two fingers rotates the map.
    pub rotate: bool,
    /// Whether dragging two fingers vertically tilts the map.
    pub pitch: bool,
    /// When false, a pinch does not rotate once it starts zooming.
    pub rotate_during_zoom: bool,
    /// The point held fixed while a pinch zooms.
    pub zoom_anchor: GestureAnchor,
    /// The point held fixed while a pinch rotates.
    pub rotate_anchor: GestureAnchor,
    /// Degrees of pitch per logical pixel of downward two-finger drag;
    /// negative tilts up as fingers move up.
    pub pitch_per_px: f64,
}

impl Default for PinchOptions {
    fn default() -> Self {
        PinchOptions {
            pan: true,
            zoom: true,
            rotate: true,
            pitch: true,
            rotate_during_zoom: true,
            zoom_anchor: GestureAnchor::FocalPoint,
            rotate_anchor: GestureAnchor::FocalPoint,
            pitch_per_px: -0.5,
        }
    }
}

/// How a double-tap drag (quick zoom) zooms the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TapDragOptions {
    /// Whether a held second press after a tap zooms on drag instead of
    /// panning.
    pub enabled: bool,
    /// Zoom levels per logical pixel downward; negative zooms in as the
    /// pointer moves up.
    pub zoom_per_px: f64,
    /// The point held fixed while zooming.
    pub anchor: GestureAnchor,
}

impl Default for TapDragOptions {
    fn default() -> Self {
        TapDragOptions { enabled: true, zoom_per_px: 1.0 / 128.0, anchor: GestureAnchor::CameraCenter }
    }
}

/// How a double tap or two-finger tap zooms the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TapZoomOptions {
    /// Whether the tap zooms the camera. When false, the tap still reports its
    /// [`GestureEvent`](crate::gestures::GestureEvent) for the host to handle.
    pub enabled: bool,
    /// Zoom levels added on tap; negative zooms out.
    pub zoom_levels: f64,
    /// The point held fixed while zooming.
    pub anchor: GestureAnchor,
}

impl TapZoomOptions {
    /// Default double-tap zoom: one level in around the tap.
    pub const DOUBLE_TAP: Self = Self { enabled: true, zoom_levels: 1.0, anchor: GestureAnchor::FocalPoint };
    /// Default two-finger-tap zoom: one level out around the fingers' middle.
    pub const TWO_FINGER_TAP: Self = Self { enabled: true, zoom_levels: -1.0, anchor: GestureAnchor::FocalPoint };
}

/// How a box-zoom drag zooms the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxZoomOptions {
    /// Whether box-zoom drags draw a box and zoom to it on release.
    pub enabled: bool,
    /// How long the ease into the boxed bounds lasts; zero jumps immediately.
    pub duration: Duration,
}

impl Default for BoxZoomOptions {
    fn default() -> Self {
        BoxZoomOptions { enabled: true, duration: Duration::from_millis(500) }
    }
}

/// How discrete and continuous deltas (wheel, trackpad, keys, rotary, tap
/// zooms) step and end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaOptions {
    /// How long a discrete delta eases; zero applies the full delta immediately
    /// within the zoom range without stepping across frames.
    pub step_duration: Duration,
    /// Maximum zoom levels applied in one step for continuous deltas and eased
    /// discrete steps; eased discrete deltas carry the rest to later frames.
    /// Does not cap immediate discrete deltas when `step_duration` is zero.
    /// Finite and at least `1e-6`.
    pub max_step_zoom: f64,
    /// Deltas remain one gesture until this long after their last input and
    /// ease.
    pub idle: Duration,
}

impl Default for DeltaOptions {
    fn default() -> Self {
        DeltaOptions { step_duration: Duration::from_millis(200), max_step_zoom: 1.0, idle: Duration::from_millis(200) }
    }
}

/// Per-gesture recognition and mapping rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GestureBehavior {
    pub drag: DragOptions,
    pub pinch: PinchOptions,
    pub tap_drag: TapDragOptions,
    pub double_tap: TapZoomOptions,
    pub two_finger_tap: TapZoomOptions,
    pub box_zoom: BoxZoomOptions,
    pub deltas: DeltaOptions,
}

impl Default for GestureBehavior {
    fn default() -> Self {
        GestureBehavior {
            drag: DragOptions::default(),
            pinch: PinchOptions::default(),
            tap_drag: TapDragOptions::default(),
            double_tap: TapZoomOptions::DOUBLE_TAP,
            two_finger_tap: TapZoomOptions::TWO_FINGER_TAP,
            box_zoom: BoxZoomOptions::default(),
            deltas: DeltaOptions::default(),
        }
    }
}

/// Platform and accessibility metrics: slops, timeouts, and multi-touch
/// recognition thresholds. Distances are in logical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GestureMetrics {
    /// How far a touch or pen gesture may move before it starts; drags,
    /// tap-drags, and two-finger transforms start past it.
    pub touch_slop: f64,
    /// How far a mouse press may move and still be a tap; drags start past it.
    pub pointer_slop: f64,
    /// Maximum distance between the two taps of a double tap, and maximum
    /// travel of a two-finger tap's fingers.
    pub double_tap_slop: f64,
    /// Maximum time between the two taps of a double tap, and between the two
    /// fingers of a two-finger tap.
    pub double_tap_interval: Duration,
    /// How long a press stays still to become a long press (positive).
    pub long_press: Duration,
    /// Zoom levels a pinch spreads or closes before it starts zooming.
    pub pinch_zoom_threshold: f64,
    /// Logical pixels along the fingers' circle a twist travels before it
    /// starts rotating.
    pub pinch_rotate_threshold: f64,
    /// Logical pixels both fingers must move before two-finger tilt vs pinch
    /// is decided.
    pub pinch_pitch_slop: f64,
}

impl Default for GestureMetrics {
    fn default() -> Self {
        GestureMetrics {
            touch_slop: 8.0,
            pointer_slop: 3.0,
            double_tap_slop: 40.0,
            double_tap_interval: Duration::from_millis(300),
            long_press: Duration::from_millis(500),
            pinch_zoom_threshold: 0.1,
            pinch_rotate_threshold: 25.0,
            pinch_pitch_slop: 2.0,
        }
    }
}

/// Why [`GestureOptions`] are out of range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum InvalidGestureOptions {
    #[error("the momentum of {0}: {1}")]
    Momentum(&'static str, InvalidMomentum),
    #[error("the snap of {0}: {1}")]
    Snap(&'static str, InvalidMomentum),
    #[error("the detent of {0} needs a positive spacing, finite offset, non-negative width, and strength in [0, 1]")]
    Detent(&'static str),
    #[error("a notch of {0} needs a positive spacing and a finite offset")]
    Notch(&'static str),
    #[error("gesture rates and tap zoom levels must be finite")]
    Rate,
    #[error("deltas.max_step_zoom must be finite and at least 1e-6")]
    MaxStepZoom,
    #[error("gesture metric {0} must be finite and not negative")]
    Metric(&'static str),
    #[error("long_press must be positive")]
    LongPress,
}

/// How the recognizer moves each part of the camera, interprets gestures, and
/// applies platform slops and timeouts.
#[derive(Clone, Debug, PartialEq)]
pub struct GestureOptions {
    pub axes: GestureAxes,
    pub gestures: GestureBehavior,
    pub metrics: GestureMetrics,

    /// Whether a release that catches the recognizer's last glide (a flick
    /// that interrupts a glide going its way) adds that glide's speed, as
    /// `UIScrollView`, Android's scroll flywheel and Compose do. Each part's
    /// decay still caps the speed.
    pub(crate) carry_caught_glide: bool,
    /// Whether a press stops every camera animation, so that the map holds
    /// still under it, or only the recognizer's own.
    pub(crate) interrupt_animations: bool,
    /// The [`AnimationOptions::transition_id`](crate::camera::AnimationOptions::transition_id)
    /// of the eases and momentum the recognizer starts.
    pub(crate) transition_id: u64,
}

impl GestureOptions {
    /// The options of `axis`.
    #[must_use]
    pub(crate) fn axis(&self, axis: Axis) -> &AxisOptions {
        match axis {
            Axis::Zoom => &self.axes.zoom,
            Axis::Bearing => &self.axes.bearing,
            Axis::Pitch => &self.axes.pitch,
        }
    }

    /// Checks every axis's momentum, snap and notches, every gesture rate, and
    /// every platform metric.
    pub fn validate(&self) -> Result<(), InvalidGestureOptions> {
        let momentum = |name, momentum: Option<MomentumDecay>| {
            momentum
                .map_or(Ok(()), |decay| decay.validate().map_err(|error| InvalidGestureOptions::Momentum(name, error)))
        };
        momentum("pan", self.axes.pan.momentum)?;
        for (name, part) in [("zoom", &self.axes.zoom), ("bearing", &self.axes.bearing), ("pitch", &self.axes.pitch)] {
            momentum(name, part.momentum)?;
            if let Some(snap) = part.snap {
                snap.validate().map_err(|error| InvalidGestureOptions::Snap(name, error))?;
            }
            if let Some(detent) = part.detent
                && !detent.is_valid()
            {
                return Err(InvalidGestureOptions::Detent(name));
            }
            let valid = |notch: &Notch| notch.spacing.is_finite() && notch.spacing > 0.0 && notch.offset.is_finite();
            if !part.notches.iter().all(valid) {
                return Err(InvalidGestureOptions::Notch(name));
            }
        }
        let rates = [
            self.gestures.drag.rotate_bearing_per_px,
            self.gestures.drag.rotate_pitch_per_px,
            self.gestures.pinch.pitch_per_px,
            self.gestures.tap_drag.zoom_per_px,
            self.gestures.double_tap.zoom_levels,
            self.gestures.two_finger_tap.zoom_levels,
        ];
        if !rates.iter().all(|value| value.is_finite()) {
            return Err(InvalidGestureOptions::Rate);
        }
        if !self.gestures.deltas.max_step_zoom.is_finite() || self.gestures.deltas.max_step_zoom < 1e-6 {
            return Err(InvalidGestureOptions::MaxStepZoom);
        }
        for (name, value) in [
            ("touch_slop", self.metrics.touch_slop),
            ("pointer_slop", self.metrics.pointer_slop),
            ("double_tap_slop", self.metrics.double_tap_slop),
            ("pinch_zoom_threshold", self.metrics.pinch_zoom_threshold),
            ("pinch_rotate_threshold", self.metrics.pinch_rotate_threshold),
            ("pinch_pitch_slop", self.metrics.pinch_pitch_slop),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(InvalidGestureOptions::Metric(name));
            }
        }
        if self.metrics.long_press.is_zero() {
            return Err(InvalidGestureOptions::LongPress);
        }
        Ok(())
    }
}

impl Default for GestureOptions {
    fn default() -> Self {
        GestureOptions {
            axes: GestureAxes::default(),
            gestures: GestureBehavior::default(),
            metrics: GestureMetrics::default(),
            carry_caught_glide: true,
            interrupt_animations: true,
            // "gestures" in ASCII.
            transition_id: 0x6765_7374_7572_6573,
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;

    #[test]
    fn detent_zero_width_or_strength_is_identity() {
        let zero_strength = Detent { strength: 0.0, ..Detent::BEARING };
        let zero_width = Detent { width: 0.0, ..Detent::BEARING };
        for detent in [zero_strength, zero_width] {
            assert!(!detent.is_enabled());
            assert!(detent.is_valid());
            assert_abs_diff_eq!(detent.step(-5.0, 10.0, true), 5.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn detent_is_step_size_invariant_and_invertible() {
        for strength in [0.25, 0.5, 0.9, 1.0] {
            let detent = Detent { strength, ..Detent::BEARING };
            let start = -20.0;
            let total = 65.0;
            let one_step = detent.step(start, total, true);
            let mut many_steps = start;
            for _ in 0..150 {
                let next = detent.step(many_steps, total / 150.0, true);
                assert!(next > many_steps, "must stay strictly monotonic at strength {strength}");
                many_steps = next;
            }
            assert_abs_diff_eq!(many_steps, one_step, epsilon = 1e-9);
            // Total absorbed debt crossing the full displayed `±width` well once
            // is `2 * (raw_w - width) = s * width / (1 - s / 2)`.
            let total_debt = strength * detent.width / (1.0 - 0.5 * strength);
            assert_abs_diff_eq!(one_step, start + total - total_debt, epsilon = 1e-9);
            // Reversing returns to the exact starting point.
            assert_abs_diff_eq!(detent.step(one_step, -total, true), start, epsilon = 1e-9);
        }
    }

    #[test]
    fn detent_gain_dips_at_center_and_matches_displayed_width() {
        let detent = Detent::BEARING;
        let eps = 1e-4;
        let gain_at = |x: f64| (detent.step(x, eps, true) - x) / eps;
        assert_abs_diff_eq!(gain_at(0.0), 1.0 - detent.strength, epsilon = 1e-4);

        // Strictly below 1.0 inside the configured displayed ±12° well, including
        // past ±9° (where a raw-space well would have ended early).
        for deg in [-11.0, -10.0, -9.0, 9.0, 10.0, 11.0] {
            let gain = gain_at(deg);
            assert!(gain > 1.0 - detent.strength && gain < 1.0 - 1e-3, "gain at {deg}° was {gain}");
            assert_abs_diff_eq!(detent.gain(deg, true), gain, epsilon = 1e-3);
        }
        // Smoothly reaches 1.0 at and beyond the ±12° displayed edge.
        for deg in [-20.0, -12.0, 12.0, 20.0] {
            assert_abs_diff_eq!(gain_at(deg), 1.0, epsilon = 1e-4);
            assert_abs_diff_eq!(detent.gain(deg, true), 1.0, epsilon = 1e-9);
        }
    }

    #[test]
    fn circular_detent_with_non_divisor_spacing_matches_modulo_360() {
        let detent = Detent { spacing: 200.0, offset: 0.0, width: 10.0, strength: 0.5 };
        // Starting at -1° and 359° must advance by the exact same displayed delta.
        let a = detent.step(-1.0, 20.0, true) - (-1.0);
        let b = detent.step(359.0, 20.0, true) - 359.0;
        assert_abs_diff_eq!(a, b, epsilon = 1e-9);
        // Step-size invariance across the 360° seam.
        let one = detent.step(185.0, 200.0, true);
        let mut many = 185.0;
        for _ in 0..200 {
            many = detent.step(many, 1.0, true);
        }
        assert_abs_diff_eq!(many, one, epsilon = 1e-9);
    }

    #[test]
    fn detent_validation_rejects_out_of_range_fields() {
        for bad in [
            Detent { spacing: 0.0, ..Detent::BEARING },
            Detent { spacing: -10.0, ..Detent::BEARING },
            Detent { offset: f64::NAN, ..Detent::BEARING },
            Detent { width: -1.0, ..Detent::BEARING },
            Detent { strength: -0.1, ..Detent::BEARING },
            Detent { strength: 1.1, ..Detent::BEARING },
            Detent { strength: f64::INFINITY, ..Detent::BEARING },
        ] {
            let mut options = GestureOptions::default();
            options.axes.bearing.detent = Some(bad);
            assert!(matches!(options.validate(), Err(InvalidGestureOptions::Detent("bearing"))), "{bad:?}");
        }
        // Extreme valid subnormal spacing falls back cleanly instead of producing NaN.
        let tiny = Detent { spacing: f64::MIN_POSITIVE, offset: 0.0, width: 0.15, strength: 0.5 };
        assert_abs_diff_eq!(tiny.step(12.0, 0.5, false), 12.5, epsilon = 1e-12);
        assert_abs_diff_eq!(tiny.gain(12.0, false), 1.0, epsilon = 1e-12);
    }
}
