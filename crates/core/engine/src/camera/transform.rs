//! The map's camera: commands, animations, gestures, momentum, and terrain rules.

use std::f64::consts::PI;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::size::Size;
use mln_style::time::Instant;
use parking_lot::Mutex;

use crate::camera::constraints::{AxisRegimes, BearingLatch, Regime};
use crate::camera::view::Pose;
use crate::camera::{
    AnimationOptions, CameraDetents, CameraLimits, CameraMomentum, CameraNotches, CameraOptions, CameraProjection,
    CenterAndBearing, ConstrainMode, FreeCameraOptions, GlobePanMode, MercatorZoom, NorthOrientation, PaddingKeep,
    ProjectionResolver, TransformState, TransitionEnd, VerticalPerspectiveProjection, View,
};
use crate::geo::{EdgeInsets, ScreenCoordinate};
use crate::log_target;

pub(crate) mod anchor;
mod animation;
mod gesture;
mod motion;
mod notches;
mod physics;
mod terrain;

use gesture::GestureState;
use motion::{CommandLedger, PathSpec, Track};
pub(crate) use terrain::{TerrainGround, lowest_ground};

use crate::map::events::{CameraChange, CameraChangeSource, CameraMotionState, CameraParts};

pub(crate) const STALE_FRAME_TIME: Duration = Duration::from_millis(100);
const BEARING_LOCK_RETURN_MIN_DURATION: Duration = Duration::from_millis(500);
const BEARING_LOCK_RETURN_MAX_DURATION: Duration = Duration::from_millis(900);

fn normalize_angle(angle: f64, anchor_angle: f64) -> f64 {
    if angle.is_nan() || anchor_angle.is_nan() {
        return 0.0;
    }
    let delta = angle - anchor_angle;
    if delta.abs() <= PI { angle } else { anchor_angle + mln_style::math::wrap(delta, -PI, PI) }
}

fn lat_lng(lat: f64, lon: f64) -> LatLng {
    LatLng::saturating(lat, lon, WrapMode::Unwrapped)
}

fn frame_unproject(world: &WorldMapping, p: &Point<f64>, scale: f64, wrap_mode: WrapMode) -> Option<LatLng> {
    world
        .unproject(p, scale, wrap_mode)
        .map_err(|e| {
            tracing::error!(target: log_target::GENERAL, error = %e.message(), "An animation frame's point has no location");
        })
        .ok()
}

/// Identifies a camera command started on [`Transform`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CameraCommandId(u64);

/// How a camera command ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommandEnd {
    pub command: CameraCommandId,
    pub(crate) transition_id: Option<u64>,
    pub end: TransitionEnd,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum TransformEvent {
    CameraWillChange(CameraChange),
    CameraIsChanging(CameraMotionState),
    CameraDidChange(CameraChange),
    CameraNotch(crate::camera::CameraNotch),
    CameraMotionChanged(CameraMotionState),
    CommandEnded(CommandEnd),
}

/// Camera properties owned by a motion. An anchor can own the center
/// without a pan being part of the gesture reported to the host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CameraFields(u8);

impl CameraFields {
    pub(super) const NONE: Self = Self(0);
    pub(super) const CENTER: Self = Self(1 << 0);
    pub(super) const ZOOM: Self = Self(1 << 1);
    pub(crate) const POSITION: Self = Self(Self::CENTER.0 | Self::ZOOM.0);
    const BEARING: Self = Self(1 << 2);
    const PITCH: Self = Self(1 << 3);
    const FOCUS: Self = Self(1 << 4);
    const ALTITUDE: Self = Self(1 << 5);
    const ROLL: Self = Self(1 << 6);
    const FOV: Self = Self(1 << 7);

    fn is_empty(self) -> bool {
        self == Self::NONE
    }
    fn intersects(self, other: Self) -> bool {
        !(self & other).is_empty()
    }
    pub(super) fn contains(self, other: Self) -> bool {
        self & other == other
    }
    fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }
}

impl From<&CameraOptions> for CameraFields {
    fn from(c: &CameraOptions) -> Self {
        let mut fields = Self::NONE;
        for (present, field) in [
            (c.center.is_some(), Self::CENTER),
            (c.zoom.is_some(), Self::ZOOM),
            (c.bearing.is_some(), Self::BEARING),
            (c.pitch.is_some(), Self::PITCH),
            (c.focus.is_some(), Self::FOCUS),
            (c.center_altitude.is_some(), Self::ALTITUDE),
            (c.roll.is_some(), Self::ROLL),
            (c.fov.is_some(), Self::FOV),
        ] {
            if present {
                fields |= field;
            }
        }
        fields
    }
}

impl std::ops::BitOr for CameraFields {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::ops::BitOrAssign for CameraFields {
    fn bitor_assign(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

impl std::ops::BitAnd for CameraFields {
    type Output = Self;
    fn bitand(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

/// Shared host frame clock (or held clock for deterministic testing).
#[derive(Clone, Debug, Default)]
pub struct FrameClock(Arc<Mutex<ClockTime>>);

#[derive(Clone, Copy, Debug, Default)]
enum ClockTime {
    #[default]
    Unset,
    Frame(Instant),
    Held(Instant),
}

impl FrameClock {
    pub fn set(&self, time: Option<Instant>) {
        let mut clock = self.0.lock();
        if !matches!(*clock, ClockTime::Held(_)) {
            *clock = time.map_or(ClockTime::Unset, ClockTime::Frame);
        }
    }

    pub fn hold(&self, time: Option<Instant>) {
        *self.0.lock() = time.map_or(ClockTime::Unset, ClockTime::Held);
    }

    #[must_use]
    pub fn get(&self) -> Option<Instant> {
        let time = *self.0.lock();
        match time {
            ClockTime::Unset => None,
            ClockTime::Frame(t) | ClockTime::Held(t) => Some(t),
        }
    }

    #[must_use]
    pub fn held(&self) -> Option<Instant> {
        let time = *self.0.lock();
        if let ClockTime::Held(t) = time { Some(t) } else { None }
    }
}

#[derive(Clone, Copy, Default)]
struct Command {
    id: Option<CameraCommandId>,
    source: CameraChangeSource,
    parts: CameraParts,
}

pub struct Transform {
    state: TransformState,
    tracks: Vec<Track>,
    events: Vec<TransformEvent>,
    next_command: u64,
    ledger: CommandLedger,
    gesture: GestureState,
    reported_motion: CameraMotionState,
    detents: CameraDetents,
    momentum: CameraMomentum,
    notches: Arc<CameraNotches>,
    notch_tracker: notches::NotchTracker,
    moving: CameraFields,
    frame_time: FrameClock,
    terrain: Option<TerrainGround>,
    last_frame: Option<Instant>,
    bearing_latch: BearingLatch,
}

impl Transform {
    #[must_use]
    pub fn new(constrain_mode: ConstrainMode) -> Self {
        Self::from_state(TransformState::new(constrain_mode))
    }

    pub(crate) fn from_state(state: TransformState) -> Self {
        static DEFAULT_NOTCHES: LazyLock<Arc<CameraNotches>> = LazyLock::new(Arc::default);
        let bearing_latch = BearingLatch::from_state(&state);
        Self {
            state,
            tracks: Vec::new(),
            events: Vec::new(),
            next_command: 0,
            ledger: CommandLedger::default(),
            gesture: GestureState::default(),
            reported_motion: CameraMotionState::default(),
            detents: CameraDetents::DEFAULT,
            momentum: CameraMomentum::DEFAULT,
            notches: Arc::clone(&DEFAULT_NOTCHES),
            notch_tracker: notches::NotchTracker::default(),
            moving: CameraFields::NONE,
            frame_time: FrameClock::default(),
            terrain: None,
            last_frame: None,
            bearing_latch,
        }
    }

    pub(crate) fn drain_events(&mut self) -> std::vec::Drain<'_, TransformEvent> {
        self.events.drain(..)
    }

    fn emit(&mut self, event: TransformEvent) {
        self.events.push(event);
    }

    #[must_use]
    pub(crate) fn motion_state(&self) -> CameraMotionState {
        CameraMotionState {
            gesture_in_progress: self.is_gesture_in_progress(),
            transition_in_progress: self.in_transition(),
        }
    }

    pub(super) fn sync_motion_state(&mut self) {
        let current = self.motion_state();
        if current != self.reported_motion {
            self.reported_motion = current;
            self.events.push(TransformEvent::CameraMotionChanged(current));
        }
    }

    fn stamped_change(&self, mut change: CameraChange) -> CameraChange {
        let motion = self.motion_state();
        change.gesture_in_progress = motion.gesture_in_progress;
        change.transition_in_progress = motion.transition_in_progress;
        change
    }

    pub(super) fn emit_camera_will_change(&mut self, change: CameraChange) {
        let change = self.stamped_change(change);
        self.events.push(TransformEvent::CameraWillChange(change));
    }

    pub(super) fn emit_camera_is_changing(&mut self) {
        let motion = self.motion_state();
        self.events.push(TransformEvent::CameraIsChanging(motion));
    }

    pub(super) fn emit_camera_did_change(&mut self, change: CameraChange) {
        let change = self.stamped_change(change);
        self.events.push(TransformEvent::CameraDidChange(change));
    }

    // MARK: - View & Camera

    /// Resizes the view, keeping the center. Running changes go on, and
    /// those that hold a location under a pixel hold it where the focal
    /// point's move put it. Under bounds that the new size makes move the
    /// center, the running changes stop. Fails for an empty size.
    pub fn resize(&mut self, size: Size) -> Result<(), Error> {
        if size.is_empty() {
            return Err(Error::invalid_argument("failed to resize: size is empty"));
        }
        if self.view().size() != size {
            self.reframe(PaddingKeep::Center, |state| state.set_size(size));
        }
        Ok(())
    }

    /// Sets the viewport's padding at once, keeping what `keep` says, as
    /// [`reframe`](Self::reframe) does. Leaves the padding as it is for an
    /// inset that is negative or not finite.
    #[cfg(test)]
    pub(crate) fn set_padding(&mut self, padding: &EdgeInsets, keep: PaddingKeep) {
        self.set_frame(padding, keep, self.view().north_orientation());
    }

    /// Sets the viewport's padding and north orientation together so a single
    /// viewport update constrains against the final frame rather than an
    /// intermediate one.
    pub(crate) fn set_frame(&mut self, padding: &EdgeInsets, keep: PaddingKeep, orientation: NorthOrientation) {
        let valid_padding = padding.is_valid();
        if !valid_padding {
            tracing::warn!(
                target: log_target::GENERAL,
                ?padding,
                "The viewport's padding must be finite and at least 0; keeping the padding"
            );
        }
        let padding_changed = valid_padding && self.view().padding() != *padding;
        let orientation_changed = self.view().north_orientation() != orientation;
        if padding_changed {
            self.reframe(keep, |state| {
                state.set_padding(padding);
                if orientation_changed {
                    state.set_north_orientation(orientation);
                }
            });
        } else if orientation_changed {
            self.set_north_orientation(orientation);
        }
    }

    /// Changes the view's frame, its size or its padding, as `change` does.
    /// Running changes go on along their own paths, and under bounds that
    /// the new frame makes move the center, they stop.
    ///
    /// [`PaddingKeep::Center`] keeps the center's location, and a change
    /// that holds a location under a pixel holds it where the focal point's
    /// move put it. [`PaddingKeep::Picture`] keeps the pixels that changes
    /// hold, and makes the location drawn at the new focal point, from
    /// [`location_shown_at`](Self::location_shown_at), the center, unless
    /// the view shows none there or a running change moves the center along
    /// a path of its own.
    fn reframe(&mut self, keep: PaddingKeep, change: impl FnOnce(&mut TransformState)) {
        self.emit_camera_will_change(CameraChange::default());
        let mut next = self.state.clone();
        change(&mut next);
        let (from, to) = (self.view().focal_point(), next.view().focal_point());
        let (held, shown) = match keep {
            PaddingKeep::Center => (self.held_locations(), None),
            PaddingKeep::Picture if self.center_follows_a_path() => (Vec::new(), None),
            PaddingKeep::Picture => (Vec::new(), self.location_shown_at(&to)),
        };
        self.state = next;
        if let Some((center, center_altitude)) = shown {
            let pose = Pose { center_altitude, ..self.state.pose_at_center(center) };
            self.state.commit_pose(pose, CameraFields::CENTER, self.regimes(), None);
        }
        if self.in_transition() && self.state.screen_clamps_current() {
            self.cancel_transitions_inner();
        }
        self.state.commit_pose(self.view().params().pose, CameraFields::NONE, self.regimes(), None);
        self.move_held_pixels(&held, ScreenCoordinate::new(to.x - from.x, to.y - from.y));
        self.emit_camera_did_change(CameraChange::default());
        self.sync_motion_state();
    }

    /// The location that `pixel` shows, and its altitude: under terrain that
    /// clamps the center, the ground drawn there, and elsewhere the plane at
    /// the center's altitude. `None` where it shows none, as in the sky or
    /// the space around the globe.
    fn location_shown_at(&self, pixel: &ScreenCoordinate) -> Option<(LatLng, f64)> {
        let view = self.view();
        if let Some(TerrainGround { elevation: Some(ground), clamped: true }) = &self.terrain
            && let Some(hit) = view.ground_at_pixel(pixel, &**ground)
        {
            return Some((hit.location(view.world(), WrapMode::Unwrapped), hit.height));
        }
        let height = view.center_altitude();
        if !anchor::sees_plane(view, pixel, height) {
            return None;
        }
        let location = view.screen_coordinate_to_lat_lng_at(pixel, height, WrapMode::Unwrapped).ok()?;
        Some((location, height))
    }

    #[must_use]
    pub(crate) fn camera_options(&self) -> CameraOptions {
        self.state.camera_options()
    }

    pub(crate) fn jump_to(&mut self, camera: &CameraOptions) -> CameraCommandId {
        self.command(|transform, cmd| transform.ease(cmd, camera, &AnimationOptions::default()))
    }

    fn globe_on_screen(&self) -> bool {
        self.view().is_globe() && !self.view().size().is_empty()
    }

    #[cfg(test)]
    pub(crate) fn move_by(
        &mut self,
        offset: &ScreenCoordinate,
        animation: &AnimationOptions,
    ) -> Result<CameraCommandId, Error> {
        self.move_by_with_anchor(offset, None, animation)
    }

    #[cfg(test)]
    pub(crate) fn move_by_with_anchor(
        &mut self,
        offset: &ScreenCoordinate,
        anchor: Option<ScreenCoordinate>,
        animation: &AnimationOptions,
    ) -> Result<CameraCommandId, Error> {
        let mut moved = Ok(());
        let command = self.command(|transform, cmd| moved = transform.move_by_now(cmd, offset, anchor, animation));
        moved.map(|()| command)
    }

    fn move_by_now(
        &mut self,
        cmd: Command,
        offset: &ScreenCoordinate,
        anchor: Option<ScreenCoordinate>,
        animation: &AnimationOptions,
    ) -> Result<(), Error> {
        let view_center = self.view().focal_point();
        let interactive_elastic = cmd.source != CameraChangeSource::Command
            && self.gesture.is_active()
            && animation.duration.is_none_or(|d| d.is_zero());
        let elastic_pan = interactive_elastic && self.state.limits().elasticity.pan.is_enabled();
        let during = if elastic_pan {
            AxisRegimes { pan: Regime::Elastic, ..AxisRegimes::RESTING }
        } else {
            AxisRegimes::RESTING
        };

        if self.globe_on_screen() {
            if offset.x.is_nan() || offset.y.is_nan() {
                return Err(Error::invalid_argument("offset must not be NaN"));
            }
            if !offset.x.is_finite() || !offset.y.is_finite() {
                return Err(Error::invalid_argument("offset must not be infinite"));
            }
            if let Some(duration) = animation.duration.filter(|d| !d.is_zero()) {
                if self.is_globe_trackball() {
                    let start = CenterAndBearing {
                        center: self.view().center(WrapMode::Unwrapped),
                        bearing: mln_style::math::rad2deg(self.view().bearing_rad()),
                    };
                    let end = VerticalPerspectiveProjection::fling_camera(self.view(), &view_center, offset);
                    let path = animation::Path::turn(self.view(), start, end);
                    let fields = CameraOptions {
                        center: Some(end.center),
                        zoom: Some(self.view().zoom()),
                        bearing: Some(end.bearing),
                        ..Default::default()
                    };
                    self.start_path(cmd, &fields, animation, path, PathSpec { duration, ..Default::default() });
                } else {
                    let mut center = VerticalPerspectiveProjection::pan_center(self.view(), offset);
                    let lon = self.view().center(WrapMode::Unwrapped).longitude();
                    if (center.longitude() - lon).abs() > 180.0 {
                        center = lat_lng(center.latitude(), lon + 179.5f64.copysign(center.longitude() - lon));
                    }
                    self.ease(cmd, &CameraOptions { center: Some(center), ..Default::default() }, animation);
                }
                return Ok(());
            }

            let free_bearing = self.is_globe_trackball();
            let from = anchor.map(|a| ScreenCoordinate::new(a.x - offset.x, a.y - offset.y));
            let held = self.gesture.take_drag_hold(self.state.revision(), from, |g| match g {
                gesture::DragGrip::Trackball(_) => free_bearing,
                gesture::DragGrip::Location(_) => !free_bearing,
                gesture::DragGrip::Plane(_) => false,
            });
            let height = match (&held, anchor.zip(from)) {
                (Some(h), _) => h.height,
                (None, Some((a, f))) => self.anchor_height(&f, &a),
                (None, None) => self.view().center_altitude(),
            };
            let on_globe = |pt: &ScreenCoordinate| {
                VerticalPerspectiveProjection::screen_coordinate_hits_globe(self.view(), pt, height)
            };
            let grab = anchor.filter(|a| on_globe(a)).unwrap_or(view_center);
            let mut next_hold = None;
            let mut bearing = None;

            let mut held_grip = held.map(|h| h.grip);
            let center = if !free_bearing
                && let Some((a, f)) = anchor.zip(from)
                && on_globe(&a)
                && let Some(loc) = match held_grip.take() {
                    Some(gesture::DragGrip::Location(l)) => Some(l),
                    _ if on_globe(&f) => {
                        self.view().screen_coordinate_to_lat_lng_at(&f, height, WrapMode::Unwrapped).ok()
                    }
                    _ => None,
                }
                && let Some(c) = VerticalPerspectiveProjection::drag_center_holding(self.view(), &loc, &a, height)
            {
                next_hold = Some((gesture::DragGrip::Location(loc), a));
                c
            } else if free_bearing {
                let drag = anchor
                    .zip(from)
                    .filter(|(a, _)| on_globe(a))
                    .and_then(|(a, f)| {
                        let grip = match held_grip.take() {
                            Some(gesture::DragGrip::Trackball(t)) => t,
                            _ => VerticalPerspectiveProjection::trackball_grab(self.view(), &f, height),
                        };
                        let drag = VerticalPerspectiveProjection::trackball_drag(
                            &grip,
                            &a,
                            height,
                            &self.view().center(WrapMode::Unwrapped),
                        )?;
                        next_hold = Some((gesture::DragGrip::Trackball(grip), a));
                        Some(drag)
                    })
                    .unwrap_or_else(|| VerticalPerspectiveProjection::drag_camera(self.view(), &grab, offset, height));
                bearing = Some(drag.bearing);
                drag.center
            } else {
                VerticalPerspectiveProjection::drag_center(self.view(), &grab, offset, height)
            };

            let (center, pan_overscrolled) = if elastic_pan { self.elastic_step_pan(center) } else { (center, false) };
            self.ease_with(
                cmd,
                &CameraOptions { center: Some(center), bearing, ..Default::default() },
                animation,
                during,
                None,
            );
            let hold = (!pan_overscrolled).then(|| {
                next_hold.map(|(grip, cursor)| gesture::DragHold {
                    cursor,
                    revision: self.state.revision(),
                    height,
                    grip,
                })
            });
            self.gesture.set_drag_hold(hold.flatten());
            return Ok(());
        }

        // Flat / registered projection pan.
        let mut center_offset = *offset;
        let (pitch, len) = (self.view().pitch(), offset.x.hypot(offset.y));
        if anchor.is_none() && pitch > 0.0 && len > 0.0 {
            let h = f64::from(self.view().size().height);
            let max_off = ((0.5 * h / (self.view().fov() / 2.0).tan() / pitch.tan()).abs() * 0.75).max(h);
            if max_off < len {
                let s = max_off / len;
                center_offset = ScreenCoordinate::new(offset.x * s, offset.y * s);
            }
        }
        let point_on_screen = ScreenCoordinate::new(view_center.x - center_offset.x, view_center.y - center_offset.y);
        let mut next_plane = None;
        let (from, to, height) = if let Some(anchor) = anchor {
            let grabbed = ScreenCoordinate::new(anchor.x - offset.x, anchor.y - offset.y);
            let plane = if self.gesture.is_active()
                && let Some(gesture::DragHold { grip: gesture::DragGrip::Plane(plane), .. }) = self
                    .gesture
                    .take_drag_hold(self.state.revision(), Some(grabbed), |g| matches!(g, gesture::DragGrip::Plane(_)))
            {
                plane
            } else if let Some(h) = self.grabbed_height(&grabbed) {
                gesture::DragPlane::Height(h)
            } else if anchor::sees_plane(self.view(), &grabbed, self.view().center_altitude()) {
                gesture::DragPlane::Center
            } else {
                gesture::DragPlane::Height(self.view().center_altitude())
            };
            next_plane = Some((anchor, plane));
            match plane {
                gesture::DragPlane::Height(h) => (grabbed, anchor, self.clamp_anchor_height(h)),
                gesture::DragPlane::Center => (point_on_screen, view_center, self.view().center_altitude()),
            }
        } else {
            self.gesture.set_drag_hold(None);
            (point_on_screen, view_center, self.view().center_altitude())
        };
        let mut center = self.center_panning_on_plane(&from, &to, height)?;
        if elastic_pan {
            center = self.elastic_step_pan(center).0;
        }
        self.ease_with(cmd, &CameraOptions { center: Some(center), ..Default::default() }, animation, during, None);
        if self.gesture.is_active() && animation.duration.is_none_or(|d| d.is_zero()) {
            self.gesture.set_drag_hold(next_plane.map(|(cursor, plane)| gesture::DragHold {
                cursor,
                revision: self.state.revision(),
                height: 0.0,
                grip: gesture::DragGrip::Plane(plane),
            }));
        }
        Ok(())
    }

    pub(crate) fn detents(&self) -> CameraDetents {
        self.detents
    }

    pub(crate) fn set_detents(&mut self, detents: CameraDetents) -> Result<(), Error> {
        detents.validate()?;
        self.detents = detents;
        Ok(())
    }

    pub(crate) fn momentum(&self) -> CameraMomentum {
        self.momentum
    }

    pub(crate) fn set_momentum(&mut self, momentum: &CameraMomentum) -> Result<(), Error> {
        momentum.validate()?;
        self.momentum = *momentum;
        Ok(())
    }

    // MARK: - Limits & bearing lock

    #[cfg(test)]
    #[expect(
        clippy::large_types_passed_by_value,
        reason = "CameraLimits is Copy and mirrors TransformState::set_limits"
    )]
    pub(crate) fn set_limits(&mut self, limits: CameraLimits) -> Result<(), Error> {
        if self.state.apply_limits(&limits)? {
            self.cancel_elastic_transitions();
            self.bearing_latch.sync(&self.state);
            self.sync_motion_state();
        }
        Ok(())
    }

    pub(crate) fn limit_destination(
        &mut self,
        limits: &CameraLimits,
        animated: bool,
    ) -> Result<Option<CameraOptions>, Error> {
        let (changed, constrain_changed) = self.state.set_limits_deferred(limits)?;
        if !changed {
            return Ok(None);
        }
        self.cancel_elastic_transitions();
        self.bearing_latch.sync(&self.state);
        if animated && constrain_changed {
            let shift = self.state.rebase_copy_for_limits();
            if shift != 0.0 {
                self.shift_tracks_longitude(shift);
            }
        }

        let before = self.view();
        let target = if !animated && constrain_changed {
            let mut preview = self.state.clone();
            preview.rebase_copy_for_limits();
            preview.resolve_pose(preview.view().params().pose, CameraFields::NONE, AxisRegimes::RESTING, None)
        } else {
            self.state.resolve_pose(before.params().pose, CameraFields::NONE, AxisRegimes::RESTING, None)
        };
        let (from, to) = (before.center(WrapMode::Unwrapped), target.center());
        let moved = (to.latitude() - from.latitude()).abs() > 1e-9 || (to.longitude() - from.longitude()).abs() > 1e-9;
        let zoomed = moved || (target.zoom() - before.mercator_zoom()).abs() > 1e-9;
        let tilted = (target.pose.pitch - before.pitch()).abs() > 1e-9;
        let turned = mln_style::math::wrap(target.pose.bearing - before.bearing_rad(), -PI, PI).abs() > 1e-6;
        if !(zoomed || tilted || turned) {
            self.sync_motion_state();
            return Ok(None);
        }
        Ok(Some(CameraOptions {
            center: moved.then_some(to),
            zoom: zoomed.then_some(target.zoom().as_f64()),
            pitch: tilted.then(|| mln_style::math::rad2deg(target.pose.pitch)),
            bearing: turned.then(|| mln_style::math::rad2deg(target.pose.bearing)),
            ..Default::default()
        }))
    }

    pub(crate) fn for_query(&self) -> Self {
        Self::from_state(self.state.clone())
    }

    pub(crate) fn at_zoom(&self, zoom: f64) -> TransformState {
        let mut state = self.state.clone();
        state.set_projection(self.state.projection_at(MercatorZoom::from_public(zoom)));
        state
    }

    #[must_use]
    pub(super) fn is_globe_trackball(&self) -> bool {
        self.state.limits().globe_pan_mode == GlobePanMode::Trackball && !self.bearing_latch.is_locked()
    }

    pub(super) fn latch_bearing_lock(&mut self) -> Option<f64> {
        self.bearing_latch.latch(&self.state, self.regimes().zoom == Regime::Elastic)
    }

    pub(super) fn update_bearing_lock(&mut self) {
        self.update_bearing_lock_at(None);
    }

    pub(super) fn update_bearing_lock_at(&mut self, start: Option<Instant>) {
        if self.regimes().bearing == Regime::Elastic {
            return;
        }
        let Some(target_bearing) = self.latch_bearing_lock() else {
            self.cancel_bearing_return();
            return;
        };
        let target_rad = mln_style::math::deg2rad(target_bearing);
        let delta = mln_style::math::wrap(self.view().bearing_rad() - target_rad, -PI, PI).abs();
        if delta <= 1e-6 || self.is_easing_bearing_to(target_rad) {
            return;
        }
        let min_ms = BEARING_LOCK_RETURN_MIN_DURATION.as_secs_f64() * 1000.0;
        let max_ms = BEARING_LOCK_RETURN_MAX_DURATION.as_secs_f64() * 1000.0;
        let duration =
            Duration::from_millis((min_ms + (max_ms - min_ms) * (delta / PI).clamp(0.0, 1.0)).round() as u64);
        self.ease_bearing_return(target_bearing, duration, start);
    }

    pub(crate) fn set_frustum_offset(&mut self, frustum_offset: &EdgeInsets) {
        self.state.set_frustum_offset(frustum_offset);
    }

    #[cfg(test)]
    pub(crate) fn set_projection(&mut self, projection: crate::camera::ViewProjection) {
        self.set_projection_resolver(ProjectionResolver::Fixed(projection));
    }

    pub(crate) fn set_projection_resolver(&mut self, resolver: ProjectionResolver) {
        let shift = self.state.set_projection_resolver(resolver, self.regimes());
        if shift != 0.0 {
            self.shift_tracks_longitude(shift);
        }
    }

    #[cfg(test)]
    pub(crate) fn set_globe_pan_mode(&mut self, mode: GlobePanMode) {
        let mut limits = *self.state.limits();
        limits.globe_pan_mode = mode;
        let _ = self.set_limits(limits);
    }

    #[cfg(test)]
    pub(crate) fn is_location_occluded(&self, lat_lng: &LatLng) -> bool {
        self.view().is_location_occluded(lat_lng)
    }

    pub(crate) fn set_north_orientation(&mut self, orientation: NorthOrientation) {
        self.state.set_north_orientation(orientation);
        self.state.commit_pose(self.view().params().pose, CameraFields::NONE, self.regimes(), None);
    }

    pub(crate) fn set_center_clamped_to_ground(&mut self, clamped: bool) {
        self.state.set_center_clamped_to_ground(clamped);
    }

    pub(crate) fn set_camera_projection(&mut self, projection: CameraProjection) {
        self.state.set_camera_projection(projection);
    }

    // MARK: - Frame clock & accessors

    pub(crate) fn set_frame_time(&mut self, time: Option<Instant>) {
        self.frame_time.set(time);
    }
    pub(crate) fn frame_clock(&self) -> FrameClock {
        self.frame_time.clone()
    }
    pub(crate) fn frame_time(&self) -> Option<Instant> {
        self.fresh_frame_time(Instant::now())
    }

    fn fresh_frame_time(&self, now: Instant) -> Option<Instant> {
        let time = *self.frame_time.0.lock();
        match time {
            ClockTime::Held(t) => Some(t),
            ClockTime::Frame(t) => (now.saturating_duration_since(t) <= STALE_FRAME_TIME).then_some(t),
            ClockTime::Unset => None,
        }
    }

    fn now(&self) -> Instant {
        let now = Instant::now();
        self.fresh_frame_time(now).unwrap_or(now)
    }

    pub(crate) fn clock_now(&self) -> Instant {
        self.frame_time.held().unwrap_or_else(Instant::now)
    }

    #[must_use]
    pub(crate) fn is_camera_moving(&self) -> bool {
        self.gesture.in_progress() || self.moving.intersects(CameraFields::POSITION | CameraFields::BEARING)
    }

    #[must_use]
    pub(crate) fn state(&self) -> &TransformState {
        &self.state
    }

    #[must_use]
    pub fn view(&self) -> &View {
        self.state.view()
    }

    #[cfg(test)]
    pub(crate) fn is_rotating(&self) -> bool {
        self.moving.contains(CameraFields::BEARING)
    }
    #[cfg(test)]
    pub(crate) fn is_scaling(&self) -> bool {
        self.moving.contains(CameraFields::ZOOM)
    }
    #[cfg(test)]
    pub(crate) fn is_panning(&self) -> bool {
        self.moving.contains(CameraFields::CENTER)
    }

    #[must_use]
    pub(crate) fn lat_lng_to_screen_coordinate(&self, lat_lng: &LatLng) -> ScreenCoordinate {
        self.view().lat_lng_to_screen_coordinate(lat_lng)
    }
    pub(crate) fn screen_coordinate_to_lat_lng(
        &self,
        point: &ScreenCoordinate,
        wrap_mode: WrapMode,
    ) -> Result<LatLng, Error> {
        self.view().screen_coordinate_to_lat_lng(point, wrap_mode)
    }
    pub(crate) fn screen_coordinate_to_lat_lng_at(
        &self,
        point: &ScreenCoordinate,
        height: f64,
        wrap_mode: WrapMode,
    ) -> Result<LatLng, Error> {
        self.view().screen_coordinate_to_lat_lng_at(point, height, wrap_mode)
    }

    pub(crate) fn set_free_camera_options(&mut self, options: &FreeCameraOptions) {
        self.cancel_transitions();
        self.state.set_free_camera_options(options);
        self.bearing_latch.sync(&self.state);
    }
}

fn nanos_from_secs(seconds: f64) -> Option<Duration> {
    (seconds >= 0.0 && seconds * 1e9 < u64::MAX as f64).then(|| Duration::from_nanos((seconds * 1e9) as u64))
}

#[cfg(test)]
mod tests;
