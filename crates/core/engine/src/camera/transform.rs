//! The map's camera: commands, animations, gestures, momentum, and terrain rules.

use std::f64::consts::PI;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use mln_style::crs::WorldMapping;
use mln_style::error::Error;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::size::Size;
use mln_style::time::Instant;
use parking_lot::Mutex;

use crate::camera::transform_state::{AxisRegimes, BearingLatch, Regime};
use crate::camera::{
    AnimationOptions, CameraLimits, CameraOptions, CameraProjection, CenterAndBearing, ConstrainMode,
    FreeCameraOptions, GlobePanMode, NorthOrientation, TransformState, TransitionEnd, VerticalPerspectiveProjection,
    View, ViewProjection,
};
use crate::geo::{EdgeInsets, ScreenCoordinate};
use crate::log_target;

pub(crate) mod anchor;
mod animation;
mod gesture;
mod motion;
mod physics;
mod terrain;

use gesture::GestureState;
use motion::{CommandLedger, LimitSettle, PathSpec, Track};
pub(crate) use terrain::{TerrainGround, lowest_ground};

use crate::map::events::{CameraChange, CameraChangeSource, CameraParts};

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

fn frame_edge_insets(top: f64, left: f64, bottom: f64, right: f64) -> Option<EdgeInsets> {
    if [top, left, bottom, right].iter().any(|v| v.is_nan()) {
        tracing::error!(target: log_target::GENERAL, "an animation frame's insets are NaN");
        return None;
    }
    Some(EdgeInsets::new(top, left, bottom, right))
}

fn frame_unproject(world: &WorldMapping, p: &Point<f64>, scale: f64, wrap_mode: WrapMode) -> Option<LatLng> {
    world.unproject(p, scale, wrap_mode).map_err(|e| {
        tracing::error!(target: log_target::GENERAL, error = %e.message, "An animation frame's point has no location");
    }).ok()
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
    CameraIsChanging,
    CameraDidChange(CameraChange),
    CommandEnded(CommandEnd),
}

pub(crate) type ProjectionForZoomFn = Rc<dyn Fn(f64) -> ViewProjection>;

const CENTER: u16 = 1 << 0;
const ZOOM: u16 = 1 << 1;
const BEARING: u16 = 1 << 2;
const PITCH: u16 = 1 << 3;
const PADDING: u16 = 1 << 4;
const ALTITUDE: u16 = 1 << 5;
const ROLL: u16 = 1 << 6;
const FOV: u16 = 1 << 7;

fn camera_fields(c: &CameraOptions) -> u16 {
    let bit = |on: bool, b: u16| if on { b } else { 0 };
    bit(c.center.is_some(), CENTER)
        | bit(c.zoom.is_some(), ZOOM)
        | bit(c.bearing.is_some(), BEARING)
        | bit(c.pitch.is_some(), PITCH)
        | bit(c.padding.is_some(), PADDING)
        | bit(c.center_altitude.is_some(), ALTITUDE)
        | bit(c.roll.is_some(), ROLL)
        | bit(c.fov.is_some(), FOV)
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
    moving: u16,
    frame_time: FrameClock,
    projection_for_zoom: Option<ProjectionForZoomFn>,
    terrain: Option<TerrainGround>,
    last_frame: Option<Instant>,
    requested: Option<terrain::Asked>,
    bearing_latch: BearingLatch,
}

impl Transform {
    #[must_use]
    pub fn new(constrain_mode: ConstrainMode) -> Self {
        Self::from_state(TransformState::new(constrain_mode))
    }

    pub(crate) fn from_state(state: TransformState) -> Self {
        let bearing_latch = BearingLatch::from_state(&state);
        Self {
            state,
            tracks: Vec::new(),
            events: Vec::new(),
            next_command: 0,
            ledger: CommandLedger::default(),
            gesture: GestureState::default(),
            moving: 0,
            frame_time: FrameClock::default(),
            projection_for_zoom: None,
            terrain: None,
            last_frame: None,
            requested: None,
            bearing_latch,
        }
    }

    pub(crate) fn drain_events(&mut self) -> std::vec::Drain<'_, TransformEvent> {
        self.events.drain(..)
    }

    fn emit(&mut self, event: TransformEvent) {
        self.events.push(event);
    }

    fn begin_placement(&mut self) {
        self.requested = None;
    }

    // MARK: - View & Camera

    /// Resizes the view, keeping the center. Running changes go on, and
    /// those that hold a location under a pixel hold it where the resize
    /// moved it. Under bounds that the new size makes move the center, the
    /// running changes stop. Fails for an empty size.
    pub fn resize(&mut self, size: Size) -> Result<(), Error> {
        if size.is_empty() {
            return Err(Error::invalid_argument("failed to resize: size is empty"));
        }
        if self.view().size() == size {
            return Ok(());
        }
        self.emit(TransformEvent::CameraWillChange(CameraChange::default()));
        let held = self.held_locations();
        let center_before = self.view().padding().center_in(self.view().size());
        self.state.set_size(size);
        let (scale, center) = self.state.constrain_screen(self.view().scale());
        if let Some(center) = center {
            if self.in_transition() {
                self.cancel_transitions();
            }
            self.state.set_lat_lng_zoom(&center, crate::camera::scale_zoom(scale));
        } else {
            self.state.constrain_position(scale);
        }
        self.sync_projection();
        let center_after = self.view().padding().center_in(self.view().size());
        let shift = ScreenCoordinate::new(center_after.x - center_before.x, center_after.y - center_before.y);
        self.move_held_pixels(&held, shift);
        self.emit(TransformEvent::CameraDidChange(CameraChange::default()));
        Ok(())
    }

    #[must_use]
    pub(crate) fn camera_options(&self, padding: Option<EdgeInsets>) -> CameraOptions {
        self.state.camera_options(padding)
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
        let view_center = self.view().padding().center_in(self.view().size());
        let interactive_elastic = cmd.source != CameraChangeSource::Command
            && self.gesture.is_active()
            && animation.duration.is_none_or(|d| d.is_zero());
        let elastic_pan = interactive_elastic && self.state.limits().elasticity.pan.is_enabled();
        let settle = if interactive_elastic && (elastic_pan || self.regimes().is_elastic()) {
            LimitSettle::Elastic
        } else {
            LimitSettle::None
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
                    let mut center = self.state.constrained_center(
                        &VerticalPerspectiveProjection::pan_center(self.view(), offset),
                        self.view().zoom(),
                    );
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
            let held = self.gesture.take_drag_hold(self.state.view().params(), from, |g| match g {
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
            let mut center = if !free_bearing
                && let Some((a, f)) = anchor.zip(from)
                && on_globe(&a)
                && let Some(loc) = match held_grip.take() {
                    Some(gesture::DragGrip::Location(l)) => Some(l),
                    _ if on_globe(&f) => self.view().location_at_pixel(&f, height, WrapMode::Unwrapped).ok(),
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

            let pan_overscrolled;
            (center, pan_overscrolled) = if elastic_pan {
                self.elastic_step_pan(center)
            } else {
                (self.state.constrained_center(&center, self.view().zoom()), false)
            };
            let mut zoom = self.view().zoom_at_latitude(center.latitude());
            if !interactive_elastic || self.regimes().zoom != Regime::Elastic {
                zoom = self.elastic_zoom_axis(center.latitude()).clamp_resting(zoom);
            }
            self.ease_with(
                cmd,
                &CameraOptions { center: Some(center), zoom: Some(zoom), bearing, ..Default::default() },
                animation,
                settle,
                None,
            );
            let hold = (!pan_overscrolled).then(|| {
                next_hold.map(|(grip, cursor)| gesture::DragHold {
                    cursor,
                    at: self.view().params().clone(),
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
                && let Some(gesture::DragHold { grip: gesture::DragGrip::Plane(plane), .. }) =
                    self.gesture.take_drag_hold(self.state.view().params(), Some(grabbed), |g| {
                        matches!(g, gesture::DragGrip::Plane(_))
                    }) {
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
        self.ease_with(cmd, &CameraOptions { center: Some(center), ..Default::default() }, animation, settle, None);
        if self.gesture.is_active() && animation.duration.is_none_or(|d| d.is_zero()) {
            self.gesture.set_drag_hold(next_plane.map(|(cursor, plane)| gesture::DragHold {
                cursor,
                at: self.view().params().clone(),
                height: 0.0,
                grip: gesture::DragGrip::Plane(plane),
            }));
        }
        Ok(())
    }

    // MARK: - Limits & bearing lock

    #[cfg(test)]
    #[expect(
        clippy::large_types_passed_by_value,
        reason = "CameraLimits is Copy and mirrors TransformState::set_limits"
    )]
    pub(crate) fn set_limits(&mut self, limits: CameraLimits) -> Result<(), Error> {
        self.state.set_limits(limits)?;
        self.cancel_elastic_transitions();
        self.sync_projection();
        self.bearing_latch.sync(&self.state);
        Ok(())
    }

    pub(crate) fn limit_destination(
        &mut self,
        limits: &CameraLimits,
        animated: bool,
    ) -> Result<Option<CameraOptions>, Error> {
        let (bounds_changed, constrain_changed) = self.state.set_limits_deferred(limits)?;
        self.cancel_elastic_transitions();
        self.bearing_latch.sync(&self.state);
        if animated && (bounds_changed || constrain_changed) {
            let shift = self.state.rebase_copy_for_limits();
            if shift != 0.0 {
                self.shift_tracks_longitude(shift);
            }
        }

        let before = self.view();
        let mut clamped = self.state.clone();
        if !animated && (bounds_changed || constrain_changed) {
            clamped.rebase_copy_for_limits();
        }
        clamped.clamp_to_limits();
        let projection = self.projection_at(clamped.view().zoom());
        let crosses = projection != before.params().projection;
        if crosses {
            clamped = self.state.clone();
            clamped.reproject(projection);
            clamped.clamp_to_limits();
        }
        let target = clamped.view();
        let (from, to) = (before.center(WrapMode::Unwrapped), target.center(WrapMode::Unwrapped));
        let moved = (to.latitude() - from.latitude()).abs() > 1e-9 || (to.longitude() - from.longitude()).abs() > 1e-9;
        let zoomed = moved || (target.zoom() - before.zoom()).abs() > 1e-9;
        let tilted = (target.pitch() - before.pitch()).abs() > 1e-9;
        let turned = mln_style::math::wrap(target.bearing_rad() - before.bearing_rad(), -PI, PI).abs() > 1e-6;
        if !(zoomed || tilted || turned) {
            return Ok(None);
        }
        let reorient = crosses && !animated;
        Ok(Some(CameraOptions {
            center: moved.then_some(to),
            zoom: zoomed.then_some(target.zoom()),
            pitch: (tilted || reorient).then(|| mln_style::math::rad2deg(target.pitch())),
            bearing: (turned || reorient).then(|| mln_style::math::rad2deg(target.bearing_rad())),
            ..Default::default()
        }))
    }

    pub(crate) fn projection_at(&self, zoom: f64) -> ViewProjection {
        self.projection_for_zoom.as_ref().map_or_else(|| self.view().params().projection.clone(), |law| law(zoom))
    }

    pub(super) fn is_globe_at_zoom(&self, zoom: f64) -> bool {
        self.projection_at(zoom).globe_transition() > 0.0
    }

    pub(crate) fn for_query(&self) -> Self {
        let mut query = Self::from_state(self.state.clone());
        query.projection_for_zoom = self.projection_for_zoom.clone();
        query
    }

    pub(crate) fn at_zoom(&self, zoom: f64) -> TransformState {
        let mut state = self.state.clone();
        state.reproject(self.projection_at(zoom));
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

    pub(crate) fn set_projection(&mut self, projection: ViewProjection) {
        if self.view().params().projection == projection {
            return;
        }
        let (changed, shift) = self.state.reproject(projection);
        if changed && self.regimes() == AxisRegimes::RESTING {
            self.state.clamp_orientation(AxisRegimes::RESTING, None);
        }
        if shift != 0.0 {
            self.shift_tracks_longitude(shift);
        }
    }

    pub(crate) fn set_projection_for_zoom(&mut self, projection_for_zoom: Option<ProjectionForZoomFn>) {
        self.projection_for_zoom = projection_for_zoom;
        self.sync_projection();
    }

    pub(super) fn sync_projection(&mut self) {
        if self.projection_for_zoom.is_some() {
            let projection = self.projection_at(self.view().zoom());
            self.set_projection(projection);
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
        self.state.constrain_position(self.view().scale());
        self.sync_projection();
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
        self.gesture.in_progress() || self.moving & (CENTER | ZOOM | BEARING) != 0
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
        self.moving & BEARING != 0
    }
    #[cfg(test)]
    pub(crate) fn is_scaling(&self) -> bool {
        self.moving & ZOOM != 0
    }
    #[cfg(test)]
    pub(crate) fn is_panning(&self) -> bool {
        self.moving & CENTER != 0
    }

    #[must_use]
    pub(crate) fn lat_lng_to_screen_coordinate(&self, lat_lng: &LatLng) -> ScreenCoordinate {
        self.view().pixel_at(lat_lng, 0.0)
    }
    pub(crate) fn world_to_screen_coordinate(&self, world: &Point<f64>) -> ScreenCoordinate {
        self.view().world_to_pixel(world)
    }
    pub(crate) fn screen_coordinate_to_lat_lng(
        &self,
        point: &ScreenCoordinate,
        wrap_mode: WrapMode,
    ) -> Result<LatLng, Error> {
        self.view().location_at_pixel(point, 0.0, wrap_mode)
    }
    pub(crate) fn screen_coordinate_to_lat_lng_at(
        &self,
        point: &ScreenCoordinate,
        height: f64,
        wrap_mode: WrapMode,
    ) -> Result<LatLng, Error> {
        self.view().location_at_pixel(point, height, wrap_mode)
    }

    pub(crate) fn set_free_camera_options(&mut self, options: &FreeCameraOptions) {
        self.cancel_transitions();
        if self.state.set_free_camera_options(options) {
            self.begin_placement();
            self.sync_projection();
        }
        self.bearing_latch.sync(&self.state);
    }
}

fn nanos_from_secs(seconds: f64) -> Option<Duration> {
    (seconds >= 0.0 && seconds * 1e9 < u64::MAX as f64).then(|| Duration::from_nanos((seconds * 1e9) as u64))
}

#[cfg(test)]
mod tests;
