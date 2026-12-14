use mln_style::error::Error;
use mln_style::geo::LatLngBounds;

use crate::camera::camera_limits::{BearingLimit, CameraElasticity, PitchLimit};
use crate::camera::mode::{ConstrainMode, GlobePanMode};
use crate::camera::{AnimationOptions, CameraDetents, CameraMomentum, CameraNotches};

/// Options for updating a map's camera settings (limits, elasticity, detents,
/// notches, and momentum). All fields are optional; omitted fields keep their
/// current values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraSettingsOptions {
    /// Sets the latitude and longitude bounds to which the camera is
    /// constrained.
    pub bounds: Option<LatLngBounds>,
    /// Sets how the map constrains the camera to the world or `bounds`.
    pub constrain_mode: Option<ConstrainMode>,
    /// Sets the maximum zoom level.
    pub max_zoom: Option<f64>,
    /// Sets the minimum zoom level.
    pub min_zoom: Option<f64>,
    /// Sets the maximum pitch ceiling, in degrees (fixed or zoom-curved).
    pub max_pitch: Option<PitchLimit>,
    /// Sets the minimum pitch, in degrees.
    pub min_pitch: Option<f64>,
    /// Sets the bearing constraint, in degrees.
    pub bearing: Option<BearingLimit>,
    /// Sets how pan, fling, and anchored zoom move the camera on a globe.
    pub globe_pan_mode: Option<GlobePanMode>,
    /// Sets interactive rubber-band and spring-back elasticity (pitch and
    /// bearing overscroll in degrees).
    pub elasticity: Option<CameraElasticity>,
    /// Preferred stops per axis: mid-gesture magnetic resistance and post-glide
    /// settling snaps.
    pub detents: Option<CameraDetents>,
    /// Feedback grids reported as camera notch events during interactive motion.
    pub notches: Option<CameraNotches>,
    /// Per-axis glide decay rules after a gesture releases.
    pub momentum: Option<CameraMomentum>,
    /// Optional animation used when moving the camera inside newly tightened
    /// limits. `None` (or a zero duration) jumps immediately.
    pub animation: Option<AnimationOptions>,
}

impl CameraSettingsOptions {
    #[must_use]
    pub(crate) fn has_limit_change(&self) -> bool {
        self.bounds.is_some()
            || self.constrain_mode.is_some()
            || self.max_zoom.is_some()
            || self.min_zoom.is_some()
            || self.max_pitch.is_some()
            || self.min_pitch.is_some()
            || self.bearing.is_some()
            || self.globe_pan_mode.is_some()
            || self.elasticity.is_some()
    }

    #[must_use]
    pub(crate) fn has_feel_change(&self) -> bool {
        self.detents.is_some() || self.notches.is_some() || self.momentum.is_some()
    }

    pub(crate) fn validate_feel(&self) -> Result<(), Error> {
        if let Some(detents) = self.detents {
            detents.validate()?;
        }
        if let Some(notches) = &self.notches {
            notches.validate()?;
        }
        if let Some(momentum) = self.momentum {
            momentum.validate()?;
        }
        Ok(())
    }
}
