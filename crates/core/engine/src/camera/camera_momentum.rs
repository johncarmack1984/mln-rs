// The `PAN`, `ZOOM`, `BEARING` and `PITCH` constants are each part's default,
// so that every host and map start from the same glide.

use std::time::Duration;

use mln_style::error::Error;

use super::feel::{CameraAxis, Detent};
use crate::geo::ScreenCoordinate;
use crate::map::events::CameraParts;

/// A unit cubic Bézier, from (0, 0) to (1, 1), with these control points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentumEasing {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

impl MomentumEasing {
    /// The curve that camera animations ease along by default.
    pub(crate) const DEFAULT: MomentumEasing = MomentumEasing { x1: 0.0, y1: 0.0, x2: 0.25, y2: 1.0 };
    /// The curve that Android's scroll fling follows.
    pub(crate) const ANDROID_FLING: MomentumEasing = MomentumEasing { x1: 0.175, y1: 0.5, x2: 0.35, y2: 1.0 };
}

impl Default for MomentumEasing {
    fn default() -> Self {
        MomentumEasing::DEFAULT
    }
}

/// How a glide unfolds from its release speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MomentumDecayModel {
    /// The speed halves every `half_life`, until it drops to `stop_speed`.
    /// `UIScrollView`'s normal deceleration is a half-life of 346 ms, and its
    /// fast deceleration 69 ms.
    Friction { half_life: Duration, stop_speed: f64 },
    /// The glide lasts `duration` × (speed / `reference_speed`)^`exponent`
    /// and follows `easing`, starting at the release speed: it covers the
    /// speed × its duration ÷ the curve's starting slope, `y1` / `x1`.
    /// `exponent` is above -1, so a faster release glides farther.
    /// [`MomentumDecay::ANDROID_FLING`] is Android's `OverScroller`.
    Curve { reference_speed: f64, duration: Duration, exponent: f64, easing: MomentumEasing },
}

/// How one part of a release glides, in the part's unit: logical pixels for
/// pan, zoom levels for zoom, and degrees for bearing and pitch, with speeds
/// per second.
///
/// Each part has a default (`PAN`, `ZOOM`, `BEARING` and `PITCH`), which
/// struct update starts from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentumDecay {
    pub model: MomentumDecayModel,
    /// A slower release doesn't glide.
    pub min_speed: f64,
    /// A faster release counts as this speed.
    pub max_speed: f64,
    /// The farthest the part glides. A release that would glide farther
    /// counts as the speed that glides this far.
    pub max_distance: f64,
}

impl MomentumDecay {
    /// Friction with a 140 ms half-life, stopping at 1 unit per second, with
    /// no limits.
    pub(crate) const DEFAULT: MomentumDecay = MomentumDecay {
        model: MomentumDecayModel::Friction { half_life: Duration::from_millis(140), stop_speed: 1.0 },
        min_speed: 0.0,
        max_speed: f64::INFINITY,
        max_distance: f64::INFINITY,
    };
    /// Stops at 10 px/s, needs a release of at least 200 px/s, and counts one
    /// faster than 10 000 px/s as 10 000.
    pub const PAN: MomentumDecay = MomentumDecay {
        model: MomentumDecayModel::Friction { half_life: Duration::from_millis(140), stop_speed: 10.0 },
        min_speed: 200.0,
        max_speed: 10_000.0,
        ..MomentumDecay::DEFAULT
    };
    /// Stops at 0.01 levels/s and glides at most 2.5 levels.
    pub const ZOOM: MomentumDecay = MomentumDecay {
        model: MomentumDecayModel::Friction { half_life: Duration::from_millis(140), stop_speed: 0.01 },
        max_distance: 2.5,
        ..MomentumDecay::DEFAULT
    };
    /// Stops at 1°/s and needs at least 60°/s.
    pub const BEARING: MomentumDecay = MomentumDecay { min_speed: 60.0, ..MomentumDecay::DEFAULT };
    /// Stops at 1°/s and needs at least 5°/s.
    pub const PITCH: MomentumDecay = MomentumDecay { min_speed: 5.0, ..MomentumDecay::DEFAULT };
    /// Android's scroll fling, in its density-independent pixels, which are
    /// logical pixels: its `OverScroller` glides a 1000 dp/s fling about
    /// 194 dp over 555 ms, longer as `speed^0.736`. It needs Android's
    /// minimum fling of 50 dp/s and caps it at Android's maximum, 8000.
    pub const ANDROID_FLING: MomentumDecay = MomentumDecay {
        model: MomentumDecayModel::Curve {
            reference_speed: 1000.0,
            duration: Duration::from_micros(555_182),
            exponent: 0.736_267_6,
            easing: MomentumEasing::ANDROID_FLING,
        },
        min_speed: 50.0,
        max_speed: 8000.0,
        max_distance: f64::INFINITY,
    };

    /// Checks that every number is in range: speeds, distances and durations
    /// positive (`min_speed` may be 0, and the maximums infinite), and a
    /// curve's control points within [0, 1] with a rising start.
    pub fn validate(&self) -> Result<(), Error> {
        let positive = |value: f64| value.is_finite() && value > 0.0;
        let limits =
            self.min_speed.is_finite() && self.min_speed >= 0.0 && self.max_speed > 0.0 && self.max_distance > 0.0;
        let model = match self.model {
            MomentumDecayModel::Friction { half_life, stop_speed } => !half_life.is_zero() && positive(stop_speed),
            MomentumDecayModel::Curve { reference_speed, duration, exponent, easing } => {
                let MomentumEasing { x1, y1, x2, y2 } = easing;
                positive(reference_speed)
                    && !duration.is_zero()
                    && exponent.is_finite()
                    && exponent > -1.0
                    && [x1, y1, x2, y2].iter().all(|value| (0.0..=1.0).contains(value))
                    && x1 > 0.0
                    && y1 > 0.0
            }
        };
        if limits && model {
            Ok(())
        } else {
            Err(Error::invalid_argument(
                "a momentum decay needs positive speeds, distances and durations, a minimum speed that isn't \
                 negative, and a curve within [0, 1] that starts rising",
            ))
        }
    }
}

impl Default for MomentumDecay {
    fn default() -> Self {
        MomentumDecay::DEFAULT
    }
}

/// Per-axis glide decay rules owned by the map's camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraMomentum {
    pub pan: Option<MomentumDecay>,
    pub zoom: Option<MomentumDecay>,
    pub bearing: Option<MomentumDecay>,
    pub pitch: Option<MomentumDecay>,
}

impl CameraMomentum {
    /// Default friction glides on every axis.
    pub const DEFAULT: Self = Self {
        pan: Some(MomentumDecay::PAN),
        zoom: Some(MomentumDecay::ZOOM),
        bearing: Some(MomentumDecay::BEARING),
        pitch: Some(MomentumDecay::PITCH),
    };

    /// Disables gliding on every axis.
    pub const NONE: Self = Self { pan: None, zoom: None, bearing: None, pitch: None };

    #[must_use]
    pub(crate) fn get(&self, axis: CameraAxis) -> Option<MomentumDecay> {
        match axis {
            CameraAxis::Zoom => self.zoom,
            CameraAxis::Bearing => self.bearing,
            CameraAxis::Pitch => self.pitch,
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        for decay in [self.pan, self.zoom, self.bearing, self.pitch].into_iter().flatten() {
            decay.validate()?;
        }
        Ok(())
    }
}

impl Default for CameraMomentum {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Raw gesture release velocities and anchors, in each part's unit per second:
/// logical pixels/s for pan, zoom levels/s for zoom, and degrees/s for bearing
/// and pitch.
///
/// The map applies its configured [`CameraMomentum`] and
/// [`CameraDetents`](crate::camera::CameraDetents) to these velocities when a
/// gesture ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraRelease {
    /// Axes enabled for post-release glide and snap. Defaults to all four axes.
    pub axes: CameraParts,
    /// Velocities inferred from pointer motion still need the camera's detent
    /// gain applied; explicit platform flings do not.
    pub inferred: bool,
    pub pan: ScreenCoordinate,
    /// The screen point the pan held as it was released. On the globe with
    /// the bearing free, the pan glides on turning the planet as a drag there
    /// turned it; without one, as a drag around the view's center.
    pub pan_anchor: Option<ScreenCoordinate>,
    pub zoom: f64,
    pub zoom_anchor: Option<ScreenCoordinate>,
    pub bearing: f64,
    pub bearing_anchor: Option<ScreenCoordinate>,
    pub pitch: f64,
    pub pitch_anchor: Option<ScreenCoordinate>,
}

impl CameraRelease {
    #[must_use]
    pub(crate) fn allows(&self, axis: CameraAxis) -> bool {
        match axis {
            CameraAxis::Zoom => self.axes.zoom,
            CameraAxis::Bearing => self.axes.bearing,
            CameraAxis::Pitch => self.axes.pitch,
        }
    }
}

impl Default for CameraRelease {
    fn default() -> Self {
        Self {
            axes: CameraParts { pan: true, zoom: true, bearing: true, pitch: true },
            inferred: false,
            pan: ScreenCoordinate::default(),
            pan_anchor: None,
            zoom: 0.0,
            zoom_anchor: None,
            bearing: 0.0,
            bearing_anchor: None,
            pitch: 0.0,
            pitch_anchor: None,
        }
    }
}

/// How one part glides after release: from `velocity`, per second, by `decay`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MomentumGlide<T> {
    pub(crate) velocity: T,
    pub(crate) decay: MomentumDecay,
}

/// How a gesture's zoom, bearing or pitch keeps changing after release.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct AnchoredMomentum {
    pub(crate) glide: Option<MomentumGlide<f64>>,
    pub(crate) anchor: Option<ScreenCoordinate>,
    pub(crate) snap: Option<Detent>,
}

/// Resolved per-part momentum plan executed by [`Transform`](crate::camera::transform::Transform).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct MomentumPlan {
    pub(crate) pan: Option<MomentumGlide<ScreenCoordinate>>,
    pub(crate) pan_anchor: Option<ScreenCoordinate>,
    pub(crate) zoom: AnchoredMomentum,
    pub(crate) bearing: AnchoredMomentum,
    pub(crate) pitch: AnchoredMomentum,
}
