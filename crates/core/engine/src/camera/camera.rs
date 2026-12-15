use std::time::Duration;

use glam::{DQuat, DVec3};
use mln_style::geo::LatLng;
use mln_style::unitbezier::UnitBezier;

use crate::geo::{EdgeInsets, Focus, ScreenCoordinate};

/// Various options for describing the viewpoint of a map. All fields are
/// optional.
/// A partial command replaces animations of its specified fields. Omitted
/// fields keep their original animation timing. Flights couple center and
/// zoom; anchored commands couple center with their specified fields but
/// `focus`.
/// Replacing any member of a coupled group stops that group.
/// Anchor and center points are mutually exclusive, with preference for the
/// center point when both are set.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraOptions {
    /// Coordinate at the center of the map. Its longitude also picks the copy
    /// of the world that the camera is in, which the camera keeps outside
    /// -180 to 180, unless the map's bounds or
    /// [`ConstrainMode::WidthAndHeight`](crate::camera::ConstrainMode::WidthAndHeight)
    /// constrain it.
    pub center: Option<LatLng>,
    /// Altitude of the center of the map, in meters above sea level, which
    /// terrain that clamps the center (the map's `center_clamped_to_ground`)
    /// decides instead.
    pub center_altitude: Option<f64>,
    /// Where `center` draws, as a fraction of the visible area, the view less
    /// the viewport's padding ([`Camera::focus`](crate::camera::Camera::focus)).
    /// Commands animate it as they do the bearing. Must be valid
    /// ([`Focus::is_valid`]): a command with a focus that isn't, as with a NaN
    /// zoom, doesn't start.
    pub focus: Option<Focus>,
    /// Point of reference for `zoom` and `bearing`, assuming an origin at the
    /// top-left corner of the view: a command keeps the location under it in
    /// place, over terrain the ground drawn there.
    pub anchor: Option<ScreenCoordinate>,
    /// Zero-based zoom level. Constrained to the minimum and maximum zoom
    /// levels.
    pub zoom: Option<f64>,
    /// The rotation from north, in degrees clockwise. In a registered
    /// projection, the rotation is from the projection's y axis, which
    /// needn't point north.
    pub bearing: Option<f64>,
    /// Pitch toward the horizon measured in degrees, with 0 deg resulting in
    /// a two-dimensional map.
    pub pitch: Option<f64>,
    /// Roll, measured in degrees.
    pub roll: Option<f64>,
    /// Field of view, measured in degrees.
    pub fov: Option<f64>,
}

/// How a camera fits an area in the map's view.
///
/// The fit's frame is the visible area, the view less the viewport's
/// padding, less `margin`. The fitted camera draws its center at the focal
/// point, its `focus` of the way across the visible area. Its center is
/// `center`, or else the one that puts the area's middle there: on the flat
/// map, the middle of the box around the area as the fitted camera draws
/// it, and on the globe the area's middle on the ground, which is the
/// center of bounds, or for other locations the middle of the box around
/// them on a map that draws each at its distance and direction from their
/// average.
///
/// The flat map's fit centers the area's picture on the focal point, not in
/// the frame, so that at any tilt `focus` says where the area goes and
/// `margin` only how much room it keeps: with the focal point in the
/// frame's middle the area fills the frame, and with it elsewhere the area
/// reaches the frame's edge on the nearer side. On the globe, a tilted
/// camera draws the nearer half of the area larger and the planet curves
/// away, so there the area can reach one edge of the frame and leave room
/// at the opposite one wherever the focal point is.
///
/// The fitted zoom is the highest that keeps the area inside the frame and
/// on the ground the view draws, under the flat map's horizon and on the
/// side of the globe the camera sees, no higher than `max_zoom`, within the
/// map's zoom limits. An area that needs a lower zoom than the limits allow
/// gets the lowest, as does one that no zoom shows whole on the globe, or
/// that reaches past a focal point on the frame's edge. A tilted camera
/// that the lowest zoom stops has the center of the one that would fit the
/// area, and draws the area's middle off the focal point. Of bounds on the
/// globe, the fit keeps the corners and the middles of the edges inside the
/// frame, and the edges bulge past it a little between them.
///
/// A fit fails with
/// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) where the
/// frame is empty or the focal point is outside it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraFitOptions {
    /// The space to leave between the area and each edge of the visible
    /// area. It doesn't move the focal point: a fit meant to center the area
    /// in a frame off the visible area's middle sets `focus` to the frame's
    /// middle.
    pub margin: EdgeInsets,
    /// The fitted camera's focus. `None` keeps the map's.
    pub focus: Option<Focus>,
    /// The fitted camera's center, which the area fits around, as a
    /// navigation camera follows its location with the route ahead in view.
    /// `None` is the center that puts the area's middle at the focal
    /// point.
    pub center: Option<LatLng>,
    /// The rotation from north, in degrees clockwise. In a registered
    /// projection, the rotation is from the projection's y axis, which
    /// needn't point north. `None` keeps the map's.
    pub bearing: Option<f64>,
    /// The tilt toward the horizon, in degrees. `None` keeps the map's.
    pub pitch: Option<f64>,
    /// The highest zoom the fit may choose. The map's zoom limits apply
    /// either way.
    pub max_zoom: Option<f64>,
}

/// Various options for describing a transition between viewpoints with
/// animation. All fields are optional; the default values depend on how
/// this struct is used.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnimationOptions {
    /// Time to animate to the viewpoint defined herein.
    pub duration: Option<Duration>,
    /// Average velocity of a [`CameraUpdateMode::Fly`] transition, measured
    /// in screenfuls per second, assuming a linear timing curve.
    pub velocity: Option<f64>,
    /// Zero-based zoom level at the peak of a [`CameraUpdateMode::Fly`]
    /// transition's flight path.
    pub min_zoom: Option<f64>,
    /// The longest a [`CameraUpdateMode::Fly`] transition may take: a flight
    /// whose duration, set or derived from the velocity, exceeds it jumps
    /// instead. `None` caps nothing beyond what [`Duration`] holds: a derived
    /// duration it can't hold jumps too. Other camera commands ignore it.
    pub max_duration: Option<Duration>,
    /// The easing timing curve of the transition.
    pub easing: Option<UnitBezier>,
    /// Caller-chosen identity of the command, which
    /// `Map::cancel_transitions_with_id` matches. Several commands may share
    /// one.
    pub transition_id: Option<u64>,
}

/// How a camera command ended, as the C API's
/// `mln_camera_transition_outcome` reports it. A command that ended in more
/// than one way reports [`Cancelled`](Self::Cancelled) if any of it was
/// cancelled, otherwise [`Closed`](Self::Closed) if any of it was closed,
/// and otherwise [`Replaced`](Self::Replaced) if any of it was replaced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TransitionOutcome {
    /// The camera finished the change.
    #[default]
    Completed,
    /// `cancel_transitions` or `cancel_transitions_with_id`, a gesture's
    /// begin or cancel phase, free camera options, or a resize or a change of
    /// the viewport's padding that moved the camera back inside its bounds
    /// stopped it. A command that fails before it moves the camera also
    /// reports this.
    Cancelled,
    /// A later command took every field that the command (or a momentum part)
    /// was still animating, so it stopped. A later command that takes only
    /// some of them leaves it animating the rest.
    Replaced,
    /// The map closed before the change ended.
    Closed,
}

/// How fast each part of a camera change moves, in its own unit per second.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CameraVelocity {
    /// Logical pixels per second that the map's content moves on screen.
    pub(crate) pan: ScreenCoordinate,
    /// Zoom levels per second.
    pub(crate) zoom: f64,
    /// Degrees per second.
    pub(crate) bearing: f64,
    /// Degrees per second.
    pub(crate) pitch: f64,
}

/// How a camera command ended, once every field of it has: completed,
/// cancelled, replaced by later commands, or closed with the map. Other
/// commands may still be animating. The C API reports the same outcomes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransitionEnd {
    pub outcome: TransitionOutcome,
    /// The generation of the first snapshot of the map that shows where the
    /// change left the camera, as `mln_runtime`'s map handles report it. 0
    /// when the map closed first, and from the map itself, which ends a
    /// change before it counts the change's generation.
    pub generation: u64,
}

impl AnimationOptions {
    #[must_use]
    pub fn new(d: Duration) -> Self {
        AnimationOptions { duration: Some(d), ..Default::default() }
    }
}

/// Various options for accessing physical properties of the underlying camera
/// entity. A direct access to these properties allows more flexible and
/// precise controlling of the camera while also being fully compatible and
/// interchangeable with `CameraOptions`. All fields are optional.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FreeCameraOptions {
    /// Position of the camera in the map's world square, whose unit is the
    /// width of tile 0/0/0: slightly modified web mercator coordinates on a
    /// Mercator map, where 1 unit is the width of the projected world instead
    /// of the "mercator meter", and a registered projection's on a map drawn
    /// in one. Coordinate [0, 0, 0] is the north-west (top-left) corner and
    /// [1, 1, 0] is the south-east (bottom-right) corner. Z coordinate is the
    /// altitude in the same units, at the scale the map draws heights at, and
    /// must respect minimum and maximum zoom values. Zoom is automatically
    /// computed from the altitude (z).
    pub position: Option<DVec3>,
    /// Orientation of the camera as a unit quaternion. On a map in a
    /// registered projection, it turns from the north of the projection's
    /// grid.
    pub orientation: Option<DQuat>,
}

/// Where a camera change stands in a gesture, as the C API's
/// `mln_gesture_phase` defines it. `Begin` and `Update` mark a gesture in
/// progress, and `End` and `Cancel` end it; a gesture whose end starts
/// momentum stays in progress until the momentum ends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GesturePhase {
    /// The change isn't part of a gesture: a command.
    #[default]
    None,
    /// The gesture starts. This cancels every running camera animation
    /// before the change applies.
    Begin,
    /// The gesture continues. To start a gesture that keeps the running
    /// animations, start it with this phase instead of `Begin`.
    Update,
    /// The gesture's last change, which may carry its momentum.
    End,
    /// The platform cancelled the gesture. This also cancels every running
    /// camera animation after the change applies.
    Cancel,
}

/// A change to the camera from where it is now, as a gesture makes it
/// (the C API's `mln_camera_delta`).
///
/// The pan and the anchored change are separate camera commands, because an
/// explicit center overrides an anchor; the anchored change reads the camera
/// after the pan. The delta's command ends once both have ended.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraDelta {
    /// Moves the map's content this far on the screen, as a drag does.
    pub offset: Option<ScreenCoordinate>,
    /// Multiplies the map's scale: 2 zooms in by one level.
    pub scale: Option<f64>,
    /// Degrees to add to the bearing.
    pub bearing: Option<f64>,
    /// Degrees to add to the pitch.
    pub pitch: Option<f64>,
    /// The screen point that `scale`, `bearing` and `pitch` keep in place,
    /// and that a drag's `offset` holds: on the globe the location under it
    /// follows the drag, and over terrain, in a delta of [`GesturePhase::None`], the ground
    /// drawn under it does, while a flat map moves the same wherever it is
    /// held. It needs one of them, and it combines with `offset` and one of
    /// the others only in a delta without a duration.
    pub anchor: Option<ScreenCoordinate>,
    /// Raw release velocities and anchors when the gesture ends, which only a
    /// delta in the [`GesturePhase::End`] phase carries. The map applies its
    /// configured [`CameraMomentum`](crate::camera::CameraMomentum) and
    /// [`CameraDetents`](crate::camera::CameraDetents) to the release; snaps apply
    /// only to axes the gesture changed. With a release, `animation` may set
    /// only its transition id, and the command ends when the resulting
    /// momentum does.
    pub release: Option<crate::camera::CameraRelease>,
    pub animation: AnimationOptions,
    pub phase: GesturePhase,
    /// When `Some(id)` on [`GesturePhase::Begin`] or [`GesturePhase::Cancel`],
    /// interrupts only running transitions tagged with `id` (and captures
    /// caught glide velocity only from them) instead of all transitions.
    pub interrupt_only: Option<u64>,
    /// A wheel or key step covers its exact distance even across a detent.
    pub discrete: bool,
}

/// How [`CameraUpdate`] moves the camera.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CameraUpdateMode {
    /// At once; the animation's duration is ignored.
    #[default]
    Jump,
    Ease,
    Fly,
}

/// Moves the camera to absolute values, as the C API's
/// `mln_camera_update` does: the counterpart of [`CameraDelta`] for
/// commands and gestures that know where the camera should go.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraUpdate {
    pub mode: CameraUpdateMode,
    pub camera: CameraOptions,
    pub animation: AnimationOptions,
    pub phase: GesturePhase,
}

/// Why a [`CameraDelta`] was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum CameraError {
    /// An offset, anchor, bearing or pitch isn't finite.
    #[error("camera delta offset, anchor, bearing and pitch must be finite")]
    NotFinite,
    /// The scale isn't finite and positive.
    #[error("camera delta scale must be finite and positive")]
    InvalidScale,
    /// An anchor needs an offset, scale, bearing or pitch to hold in place.
    #[error("a camera delta anchor requires scale, bearing, or pitch, or an offset to hold")]
    AnchorWithoutChange,
    /// Only a delta in the end phase carries a release.
    #[error("only a camera delta in the end phase carries a release")]
    ReleaseOutsideEnd,
    /// A delta with a release sets only its animation's transition id: the
    /// release's momentum, not an animation, moves the camera.
    #[error("a camera delta with a release sets only the transition ID of its animation")]
    ReleaseWithAnimation,
    /// An anchor combines with an offset and a scale, bearing or pitch only
    /// in an immediate delta: an anchored ease couples the center with its
    /// fields, so it would replace an animated pan.
    #[error("a camera delta anchor combines with offset only in an immediate delta")]
    AnimatedAnchoredOffset,
}

impl CameraDelta {
    /// Checks the delta. An anchor with only an offset is the point a drag
    /// holds, which the globe needs.
    pub fn validate(&self) -> Result<(), CameraError> {
        let finite_point = |p: Option<ScreenCoordinate>| p.is_none_or(|p| p.x.is_finite() && p.y.is_finite());
        if !finite_point(self.offset)
            || !finite_point(self.anchor)
            || !self.bearing.is_none_or(f64::is_finite)
            || !self.pitch.is_none_or(f64::is_finite)
        {
            return Err(CameraError::NotFinite);
        }
        if self.scale.is_some_and(|scale| !scale.is_finite() || scale <= 0.0) {
            return Err(CameraError::InvalidScale);
        }
        let anchored = self.scale.is_some() || self.bearing.is_some() || self.pitch.is_some();
        if self.anchor.is_some() && !anchored && self.offset.is_none() {
            return Err(CameraError::AnchorWithoutChange);
        }
        if let Some(release) = self.release {
            if !release.pan.x.is_finite()
                || !release.pan.y.is_finite()
                || !release.zoom.is_finite()
                || !release.bearing.is_finite()
                || !release.pitch.is_finite()
                || !finite_point(release.pan_anchor)
                || !finite_point(release.zoom_anchor)
                || !finite_point(release.bearing_anchor)
                || !finite_point(release.pitch_anchor)
            {
                return Err(CameraError::NotFinite);
            }
            if self.phase != GesturePhase::End {
                return Err(CameraError::ReleaseOutsideEnd);
            }
            let a = &self.animation;
            if a.duration.is_some()
                || a.velocity.is_some()
                || a.min_zoom.is_some()
                || a.max_duration.is_some()
                || a.easing.is_some()
            {
                return Err(CameraError::ReleaseWithAnimation);
            }
        }
        if self.offset.is_some()
            && self.anchor.is_some()
            && anchored
            && self.animation.duration.is_some_and(|duration| duration > Duration::ZERO)
        {
            return Err(CameraError::AnimatedAnchoredOffset);
        }
        Ok(())
    }
}
