//! The map's camera: the commands, animations, gestures and momentum that
//! move it within its limits.
//!
//! Every animated motion — eases, flights, globe turns, velocity glides,
//! elastic springs and target snaps — runs as a `Track` in `motion` and
//! `physics`, coordinated by `CommandLedger`. The transform calls no
//! observer: it queues what happens as `TransformEvent`s, which its owner
//! drains once the call returns, so no callback runs while the transform
//! changes. Over terrain, the rules of `terrain` stand the camera on the
//! ground and keep its eye above it.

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

use crate::camera::vertical_perspective_projection::TrackballHold;
use crate::camera::{
    AnimationOptions, BearingLimit, CameraLimits, CameraOptions, CameraProjection, CenterAndBearing, ConstrainMode,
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

/// A frame time older than this is stale, and counts as unset (see
/// `Transform::set_frame_time`): longer than a frame at 10 fps, so any host
/// that draws sets a fresh one first.
pub(crate) const STALE_FRAME_TIME: Duration = Duration::from_millis(100);

/// Apparent-zoom hysteresis above [`BearingLimit::LockedBelow::min_zoom`]
/// before an interactive bearing lock unlocks, preventing lock/unlock flicker
/// when pinching right around the threshold.
pub(super) const BEARING_LOCK_HYSTERESIS: f64 = 0.25;

/// Duration range of the smooth ease back to the locked bearing after an
/// interactive zoom crosses below a bearing-lock threshold, scaled by angular
/// distance so small turns settle gently and large turns don't whip around.
const BEARING_LOCK_RETURN_MIN_DURATION: Duration = Duration::from_millis(500);
const BEARING_LOCK_RETURN_MAX_DURATION: Duration = Duration::from_millis(900);

/// `angle`, in radians, moved by whole turns to within half a turn of
/// `anchor_angle`, so that interpolating between them turns the short way.
fn normalize_angle(angle: f64, anchor_angle: f64) -> f64 {
    if angle.is_nan() || anchor_angle.is_nan() {
        return 0.0;
    }
    let delta = angle - anchor_angle;
    if delta.abs() <= PI { angle } else { anchor_angle + mln_style::math::wrap(delta, -PI, PI) }
}

/// A `LatLng` from coordinates the transform state keeps valid, saturating
/// any that aren't (see [`LatLng::saturating`]).
fn lat_lng(lat: f64, lon: f64) -> LatLng {
    LatLng::saturating(lat, lon, WrapMode::Unwrapped)
}

/// An animation frame's insets, or `None` when one is NaN (infinite insets
/// interpolate to NaN): the frame keeps the insets it has.
fn frame_edge_insets(top: f64, left: f64, bottom: f64, right: f64) -> Option<EdgeInsets> {
    if [top, left, bottom, right].iter().any(|value| value.is_nan()) {
        tracing::error!(target: log_target::GENERAL, "an animation frame's insets are NaN");
        return None;
    }
    Some(EdgeInsets::new(top, left, bottom, right))
}

/// An animation frame's [`WorldMapping::unproject`], or `None` (logged) for
/// a point with no `LatLng`, such as NaN: the frame keeps the center and
/// zoom, as [`frame_edge_insets`] does.
fn frame_unproject(world: &WorldMapping, p: &Point<f64>, scale: f64, wrap_mode: WrapMode) -> Option<LatLng> {
    world.unproject(p, scale, wrap_mode).map_err(|e| {
            tracing::error!(target: log_target::GENERAL, error = %e.message, "An animation frame's point has no location");
        })
        .ok()
}

/// Identifies a camera command that the transform started, in the
/// `TransformEvent::CommandEnded` that reports its end. Each command the
/// transform starts gets its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CameraCommandId(u64);

/// How a camera command ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommandEnd {
    pub command: CameraCommandId,
    /// The command's [`AnimationOptions::transition_id`].
    pub(crate) transition_id: Option<u64>,
    pub end: TransitionEnd,
}

/// What the transform reports, in order, for its owner to drain with
/// [`Transform::drain_events`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum TransformEvent {
    CameraWillChange(CameraChange),
    CameraIsChanging,
    CameraDidChange(CameraChange),
    /// A command ended: every command ends exactly once, unless the
    /// transform is dropped with the command still running (see
    /// [`Transform::close`]).
    CommandEnded(CommandEnd),
}

pub(crate) type ProjectionForZoomFn = Rc<dyn Fn(f64) -> ViewProjection>;

// The camera fields that a command sets and owns, as bits.
const CENTER: u16 = 1 << 0;
const ZOOM: u16 = 1 << 1;
const BEARING: u16 = 1 << 2;
const PITCH: u16 = 1 << 3;
const PADDING: u16 = 1 << 4;
const ALTITUDE: u16 = 1 << 5;
const ROLL: u16 = 1 << 6;
const FOV: u16 = 1 << 7;

/// The fields a command sets.
fn camera_fields(camera: &CameraOptions) -> u16 {
    let field = |set: bool, field: u16| if set { field } else { 0 };
    field(camera.center.is_some(), CENTER)
        | field(camera.zoom.is_some(), ZOOM)
        | field(camera.bearing.is_some(), BEARING)
        | field(camera.pitch.is_some(), PITCH)
        | field(camera.padding.is_some(), PADDING)
        | field(camera.center_altitude.is_some(), ALTITUDE)
        | field(camera.roll.is_some(), ROLL)
        | field(camera.fov.is_some(), FOV)
}

/// The time of the latest frame that a map's host drew, which the map's
/// animations sample at and its camera commands start from (see
/// `Transform::set_frame_time`), or the time it is held at. A clone shares
/// the clock, so the thread that draws can set it while the map lives on
/// another.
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
    /// Sets the latest frame's time, or unsets it, unless the clock is
    /// held.
    pub fn set(&self, time: Option<Instant>) {
        let mut clock = self.0.lock();
        if !matches!(*clock, ClockTime::Held(_)) {
            *clock = time.map_or(ClockTime::Unset, ClockTime::Frame);
        }
    }

    /// Holds the map's time at `time`, or with `None`, lets go of it.
    /// While held, the map takes it for the time now: its animations and
    /// fades sample at it, its camera commands start from it, and the
    /// changes it schedules come once the holder moves it past them. It
    /// never goes stale, and frame times leave it as it is.
    pub fn hold(&self, time: Option<Instant>) {
        *self.0.lock() = time.map_or(ClockTime::Unset, ClockTime::Held);
    }

    /// The latest frame's time, or the held time.
    #[must_use]
    pub fn get(&self) -> Option<Instant> {
        let time = *self.0.lock();
        match time {
            ClockTime::Unset => None,
            ClockTime::Frame(time) | ClockTime::Held(time) => Some(time),
        }
    }

    /// The time the clock is held at.
    #[must_use]
    pub fn held(&self) -> Option<Instant> {
        let time = *self.0.lock();
        match time {
            ClockTime::Held(time) => Some(time),
            _ => None,
        }
    }
}

/// The motion's origin and the command, if any, that waits for it.
#[derive(Clone, Copy, Default)]
struct Command {
    id: Option<CameraCommandId>,
    source: CameraChangeSource,
    parts: CameraParts,
}

pub struct Transform {
    state: TransformState,

    tracks: Vec<Track>,
    /// What the transform reports, for [`Self::drain_events`].
    events: Vec<TransformEvent>,
    next_command: u64,
    /// Tracks command completion, multi-part outcomes, and leftover velocity.
    ledger: CommandLedger,
    /// Over terrain, a gesture holds the altitude, and comes to rest on the
    /// ground as it ends (see `terrain`).
    gesture: GestureState,
    /// The fields that the running commands move (`CENTER`, `ZOOM`,
    /// `BEARING`), as of the last frame.
    moving: u16,
    /// The host's current frame time (see [`Self::set_frame_time`]).
    frame_time: FrameClock,
    projection_for_zoom: Option<ProjectionForZoomFn>,
    globe_drag_hold: Option<GlobeDragHold>,
    /// The terrain the camera stands on ([`Self::set_terrain`]).
    terrain: Option<TerrainGround>,
    /// The time of the last frame that composed the commands' cameras,
    /// from which the altitude over terrain heads on
    /// ([`Self::ease_altitude`]).
    last_frame: Option<Instant>,
    /// The camera at rest whose eye the terrain raised, while nothing else
    /// moved it ([`Self::follow_terrain`]).
    requested: Option<terrain::Asked>,
    /// Whether interactive bearing is currently locked by [`BearingLimit`],
    /// including hysteresis above [`BearingLimit::LockedBelow::min_zoom`].
    bearing_locked: bool,
    /// Raw screen anchor (top-left, y down) remembered across an elastic pull
    /// and its spring-back so mid-bounce catch/lift and `GesturePhase::Cancel`
    /// pivot around the user's anchor.
    elastic_anchor: Option<ScreenCoordinate>,
}

/// What a drag on the globe holds under the cursor, from the step that
/// grabbed it. The next step carries the drag on if it starts where that
/// one ended, at `cursor` with the camera and the view as that step left
/// them; any other step grabs anew under where it starts.
#[derive(Clone, Debug)]
struct GlobeDragHold {
    grip: GlobeGrip,
    /// The height in meters of the sphere the drag holds.
    height: f64,
    cursor: ScreenCoordinate,
}

#[derive(Clone, Debug)]
enum GlobeGrip {
    /// With the bearing held, the location the drag holds under the cursor.
    Location(LatLng),
    /// With the bearing free, where the drag grabbed the planet, which each
    /// step turns it from.
    Trackball(TrackballHold),
}

impl Transform {
    #[must_use]
    pub fn new(constrain_mode: ConstrainMode) -> Self {
        Self::from_state(TransformState::new(constrain_mode))
    }

    pub(crate) fn from_state(state: TransformState) -> Self {
        let bearing_locked = state.is_bearing_locked_now();
        Transform {
            state,
            tracks: Vec::new(),
            events: Vec::new(),
            next_command: 0,
            ledger: CommandLedger::default(),
            gesture: GestureState::default(),
            moving: 0,
            frame_time: FrameClock::default(),
            projection_for_zoom: None,
            globe_drag_hold: None,
            terrain: None,
            last_frame: None,
            requested: None,
            bearing_locked,
            elastic_anchor: None,
        }
    }

    /// Drains what the transform reported since the last call, oldest
    /// first. The transform keeps its buffer for what it reports next.
    pub(crate) fn drain_events(&mut self) -> std::vec::Drain<'_, TransformEvent> {
        self.events.drain(..)
    }

    fn emit(&mut self, event: TransformEvent) {
        self.events.push(event);
    }

    /// A newly placed camera takes over from the last terrain correction
    /// and invalidates any grip unless the drag itself hands it forward.
    fn begin_placement(&mut self) {
        self.requested = None;
        self.globe_drag_hold = None;
    }

    // MARK: - Map View

    pub fn resize(&mut self, size: Size) -> Result<(), Error> {
        if size.is_empty() {
            return Err(Error::invalid_argument("failed to resize: size is empty"));
        }

        if self.state.view().size() == size {
            return Ok(());
        }

        self.emit(TransformEvent::CameraWillChange(CameraChange::default()));
        self.globe_drag_hold = None;
        self.state.set_size(size);
        let (scale, center) = self.state.constrain_screen(self.state.view().scale());
        if let Some(center) = center {
            // Turns out that if you resize during a transition any changes
            // made to the state will be ignored :( So if we have to constrain
            // because of a resize and a transition is in progress - cancel
            // the transition!
            if self.in_transition() {
                self.cancel_transitions();
            }

            // Setting x and y isn't enough to change the center: Cc and Bc
            // must change too, which `set_lat_lng_zoom` does.
            let zoom = crate::camera::scale_zoom(scale);
            self.state.set_lat_lng_zoom(&center, zoom);
            self.sync_projection();
            self.emit(TransformEvent::CameraDidChange(CameraChange::default()));

            return Ok(());
        }
        self.state.constrain_position(scale);
        self.sync_projection();

        self.emit(TransformEvent::CameraDidChange(CameraChange::default()));
        Ok(())
    }

    // MARK: - Camera

    /// Returns the current camera options.
    #[must_use]
    pub(crate) fn camera_options(&self, padding: Option<EdgeInsets>) -> CameraOptions {
        self.state.camera_options(padding)
    }

    /// Change any combination of center, zoom, bearing, and pitch, without a
    /// transition. Omitted options keep their current animations.
    pub(crate) fn jump_to(&mut self, camera: &CameraOptions) -> CameraCommandId {
        self.command(|transform, cmd| transform.ease(cmd, camera, &AnimationOptions::default()))
    }

    // MARK: - Position

    /// Whether the globe is drawn on a sized screen, so screen points reach
    /// it. Before the first resize, screen-point gestures are Mercator's.
    fn globe_on_screen(&self) -> bool {
        self.state.view().is_globe() && !self.state.view().size().is_empty()
    }

    /// Pans the map by the given amount.
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a NaN
    /// or infinite offset.
    #[cfg(test)]
    pub(crate) fn move_by(
        &mut self,
        offset: &ScreenCoordinate,
        animation: &AnimationOptions,
    ) -> Result<CameraCommandId, Error> {
        self.move_by_with_anchor(offset, None, animation)
    }

    /// Moves the map by `offset`. A drag on the globe turns the planet so
    /// that the location under `anchor` follows the cursor. The ground under
    /// the cursor before the move follows it, on the plane at that ground's
    /// height, or on the globe the sphere: sea level on the flat map, the
    /// drawn ground over terrain ([`Self::set_terrain`]); without an anchor,
    /// or with one that grabs no ground, the map moves on the plane or the
    /// sphere at the center's altitude. On the globe, with the
    /// bearing held, steps that follow one another, each starting at the
    /// `anchor` of the one before with the camera as it left it, hold the
    /// location the first of them grabbed, wherever
    /// [`VerticalPerspectiveProjection::drag_center_holding`] has a center
    /// that does; with the bearing free, such steps turn the planet from
    /// where the first of them grabbed it, while the cursor stays on the
    /// planet ([`VerticalPerspectiveProjection::trackball_drag`]). Fails as
    /// [`move_by`](Self::move_by) does.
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
        let size = self.state.view().size();
        let view_center = self.state.view().padding().center_in(size);
        let fling_duration = animation.duration.filter(|duration| *duration > Duration::ZERO);
        let globe = self.globe_on_screen();
        if globe && (offset.x.is_nan() || offset.y.is_nan()) {
            return Err(Error::invalid_argument("offset must not be NaN"));
        }
        if globe && (!offset.x.is_finite() || !offset.y.is_finite()) {
            return Err(Error::invalid_argument("offset must not be infinite"));
        }
        if globe
            && let Some(duration) = fling_duration
            && self.is_globe_trackball()
        {
            // A fling with the bearing free turns the planet on about the axis
            // the drag turned it about, so it carries on over a pole instead
            // of spinning round it.
            let start = CenterAndBearing {
                center: self.view().center(WrapMode::Unwrapped),
                bearing: mln_style::math::rad2deg(self.view().bearing_rad()),
            };
            let end = VerticalPerspectiveProjection::fling_camera(self.state.view(), &view_center, offset);
            let start_zoom = self.view().zoom();
            let path = animation::Path::turn(self.view(), start, end);
            // The fling sets the center, the zoom that keeps the planet's
            // size and the bearing.
            let fields = CameraOptions {
                center: Some(end.center),
                zoom: Some(start_zoom),
                bearing: Some(end.bearing),
                ..Default::default()
            };
            self.start_path(cmd, &fields, animation, path, PathSpec { duration, ..PathSpec::default() });
            return Ok(());
        }

        if globe && fling_duration.is_some() {
            // An animated move, a fling, eases to the center a pan by the
            // offset gives, not to the location under the offset's far end,
            // which for a long one can be off the planet or over a pole. It
            // stops short of half a turn, which the ease would take the other
            // way round.
            let mut center = self.state.constrained_center(
                &VerticalPerspectiveProjection::pan_center(self.state.view(), offset),
                self.view().zoom(),
            );
            let longitude = self.view().center(WrapMode::Unwrapped).longitude();
            if (center.longitude() - longitude).abs() > 180.0 {
                center = lat_lng(center.latitude(), longitude + 179.5f64.copysign(center.longitude() - longitude));
            }
            self.ease(cmd, &CameraOptions { center: Some(center), ..Default::default() }, animation);
            return Ok(());
        }

        if globe {
            // A drag turns the globe by one rotation that brings the location
            // under the cursor back under it with the bearing held, around the
            // cursor when it is on the planet and around the center otherwise.
            // With a free bearing the rotation turns the bearing too, so the
            // location stays under the cursor.
            //
            // With the bearing held, that rotation loses the turn it would
            // give the bearing, so step after step the location slips from
            // under the cursor. Where a center holds it there exactly, the
            // drag takes that center instead, for the location its first step
            // grabbed. A step the exact center isn't for doesn't hold: the
            // step after it grabs anew, so the drag goes from one way to the
            // other without a jump.
            //
            // With a free bearing, each step's rotation turns the view a
            // little about its own axis, which adds up over a drag that comes
            // back to where it started. While the cursor is on the planet the
            // drag turns it from where its first step grabbed it instead, in
            // one rotation, and goes on step by step where it can't.
            //
            // The location is on the sphere at the height of the ground the
            // drag grabbed, or else at the center's altitude, as the planes
            // of a drag on Mercator are.
            let free_bearing = self.is_globe_trackball();
            let from = anchor.map(|anchor| ScreenCoordinate::new(anchor.x - offset.x, anchor.y - offset.y));
            let held = self.globe_drag_hold.take().filter(|held| {
                from.is_some_and(|from| (held.cursor.x - from.x).hypot(held.cursor.y - from.y) < 1e-3)
                    && matches!(held.grip, GlobeGrip::Trackball(_)) == free_bearing
            });
            let height = match (&held, anchor.zip(from)) {
                (Some(held), _) => held.height,
                (None, Some((anchor, from))) => self.anchor_height(&from, &anchor),
                (None, None) => self.view().center_altitude(),
            };
            let (held_location, held_trackball) = match held.map(|held| held.grip) {
                Some(GlobeGrip::Location(location)) => (Some(location), None),
                Some(GlobeGrip::Trackball(trackball)) => (None, Some(trackball)),
                None => (None, None),
            };
            let on_globe = |state: &TransformState, point: &ScreenCoordinate| {
                VerticalPerspectiveProjection::screen_coordinate_hits_globe(state.view(), point, height)
            };
            let grab = match anchor {
                Some(anchor) if on_globe(&self.state, &anchor) => anchor,
                _ => view_center,
            };
            let mut camera = CameraOptions::default();
            let hold = match anchor.zip(from) {
                Some((anchor, from)) if !free_bearing && on_globe(&self.state, &anchor) => {
                    let location = match held_location {
                        Some(location) => Some(location),
                        None if on_globe(&self.state, &from) => {
                            self.state.view().location_at_pixel(&from, height, WrapMode::Unwrapped).ok()
                        }
                        None => None,
                    };
                    location.and_then(|location| {
                        VerticalPerspectiveProjection::drag_center_holding(
                            self.state.view(),
                            &location,
                            &anchor,
                            height,
                        )
                        .map(|center| (GlobeGrip::Location(location), anchor, center))
                    })
                }
                _ => None,
            };
            let mut trackball = None;
            let mut center = if let Some((_, _, center)) = hold {
                center
            } else if free_bearing {
                let turned = match anchor.zip(from) {
                    Some((anchor, from)) if on_globe(&self.state, &anchor) => {
                        let grip = held_trackball.unwrap_or_else(|| {
                            VerticalPerspectiveProjection::trackball_grab(self.state.view(), &from, height)
                        });
                        let drag = VerticalPerspectiveProjection::trackball_drag(
                            &grip,
                            &anchor,
                            height,
                            &self.view().center(WrapMode::Unwrapped),
                        );
                        trackball = drag.is_some().then_some((GlobeGrip::Trackball(grip), anchor));
                        drag
                    }
                    _ => None,
                };
                let drag = turned.unwrap_or_else(|| {
                    VerticalPerspectiveProjection::drag_camera(self.state.view(), &grab, offset, height)
                });
                camera = CameraOptions { bearing: Some(drag.bearing), ..camera };
                drag.center
            } else {
                VerticalPerspectiveProjection::drag_center(self.state.view(), &grab, offset, height)
            };
            let interactive_elastic = cmd.source != CameraChangeSource::Command
                && self.gesture.is_active()
                && animation.duration.is_none_or(|d| d.is_zero());
            let elastic_pan_step = interactive_elastic && self.state.limits().elasticity.pan.is_enabled();
            center = if elastic_pan_step {
                self.elastic_step_pan(center)
            } else {
                self.state.constrained_center(&center, self.view().zoom())
            };
            let mut zoom = self.view().zoom_at_latitude(center.latitude());
            if !interactive_elastic || !self.is_elastic_zoom_active() {
                zoom = self.elastic_zoom_axis(center.latitude()).clamp_resting(zoom);
            }
            let settle = if interactive_elastic && (elastic_pan_step || self.has_any_elastic_active()) {
                LimitSettle::Elastic
            } else {
                LimitSettle::None
            };
            let target = CameraOptions { center: Some(center), zoom: Some(zoom), ..camera };
            self.ease_with(cmd, &target, animation, settle, None);
            self.globe_drag_hold = if self.has_pan_overscroll() {
                None
            } else {
                hold.map(|(grip, cursor, _)| (grip, cursor)).or(trackball).map(|(grip, cursor)| GlobeDragHold {
                    grip,
                    height,
                    cursor,
                })
            };
            return Ok(());
        }

        let size = self.state.view().size();
        let center = self.state.view().padding().center_in(size);
        let mut center_offset = *offset;

        // Keep a large unanchored move short of the horizon so a single call
        // cannot jump across the world.
        let pitch = self.state.view().pitch();
        let offset_length = offset.x.hypot(offset.y);
        if anchor.is_none() && pitch > 0.0 && offset_length > 0.0 {
            let camera_to_center = 0.5 * f64::from(size.height) / (self.state.view().fov() / 2.0).tan();
            let pixels_to_horizon = (camera_to_center / pitch.tan()).abs();
            // must be < 1 to keep the offset short of the horizon
            let horizon_factor = 0.75;
            let max_offset = (pixels_to_horizon * horizon_factor).max(f64::from(size.height));
            let scale = max_offset / offset_length;
            if scale < 1.0 {
                center_offset = ScreenCoordinate::new(offset.x * scale, offset.y * scale);
            }
        }

        let point_on_screen = ScreenCoordinate::new(center.x - center_offset.x, center.y - center_offset.y);
        // On an anchored drag, capture the plane once at drag start and hold
        // it while the cursor moves continuously across steps, so sweeping
        // over ridges or across the horizon doesn't switch planes mid-drag.
        let (from, to, height) = if let Some(anchor) = anchor {
            let grabbed = ScreenCoordinate::new(anchor.x - offset.x, anchor.y - offset.y);
            let plane = if let Some((cursor, plane)) = self.gesture.pan_hold()
                && (cursor.x - grabbed.x).hypot(cursor.y - grabbed.y) < 1e-3
            {
                plane
            } else if let Some(height) = self.grabbed_height(&grabbed) {
                gesture::DragPlane::Height(height)
            } else {
                // Over terrain, `grabbed_height` is `None` both in the sky
                // (above the horizon) and over undrawn terrain below it. A
                // sky-started drag uses the center's altitude at the pointer so
                // panning stays continuous across the horizon; undrawn terrain
                // below the horizon falls back to the view center.
                let view = self.view();
                let center_alt = view.center_altitude();
                if anchor::sees_plane(view, &grabbed, center_alt) {
                    gesture::DragPlane::Center
                } else {
                    gesture::DragPlane::Height(center_alt)
                }
            };
            self.gesture.set_pan_hold(Some((anchor, plane)));
            match plane {
                gesture::DragPlane::Height(height) => (grabbed, anchor, self.clamp_anchor_height(height)),
                gesture::DragPlane::Center => (point_on_screen, center, self.view().center_altitude()),
            }
        } else {
            self.gesture.set_pan_hold(None);
            (point_on_screen, center, self.view().center_altitude())
        };
        let interactive_elastic = cmd.source != CameraChangeSource::Command
            && self.gesture.is_active()
            && animation.duration.is_none_or(|d| d.is_zero());
        let elastic_pan_step = interactive_elastic && self.state.limits().elasticity.pan.is_enabled();
        let mut center = self.center_panning_on_plane(&from, &to, height)?;
        if elastic_pan_step {
            center = self.elastic_step_pan(center);
        }
        let settle = if interactive_elastic && (elastic_pan_step || self.has_any_elastic_active()) {
            LimitSettle::Elastic
        } else {
            LimitSettle::None
        };
        let target = CameraOptions { center: Some(center), ..Default::default() };
        self.ease_with(cmd, &target, animation, settle, None);
        Ok(())
    }

    // MARK: - Limits

    /// Sets the limits the camera moves within (see
    /// [`TransformState::set_limits`]).
    #[cfg(test)]
    #[expect(
        clippy::large_types_passed_by_value,
        reason = "CameraLimits is Copy and mirrors TransformState::set_limits"
    )]
    pub(crate) fn set_limits(&mut self, limits: CameraLimits) -> Result<(), Error> {
        self.state.set_limits(limits)?;
        self.cancel_elastic_transitions();
        self.sync_projection();
        self.sync_bearing_lock();
        Ok(())
    }

    /// Install the limits, leaving the live pose at the start of a possible
    /// ease. Only changed fields should take over running commands.
    pub(crate) fn limit_destination(
        &mut self,
        limits: &CameraLimits,
        animated: bool,
    ) -> Result<Option<CameraOptions>, Error> {
        self.state.set_limits_deferred(limits)?;
        self.cancel_elastic_transitions();
        self.sync_bearing_lock();

        let before = self.view();
        let mut clamped = self.state.clone();
        clamped.clamp_to_limits();
        let projection = self.projection_at(clamped.view().zoom());
        let crosses = projection != before.params().projection;
        if crosses {
            clamped = self.state.clone();
            clamped.reproject(projection);
            clamped.clamp_to_limits();
        }
        let target = clamped.view();
        let from = before.center(WrapMode::Unwrapped);
        let to = target.center(WrapMode::Unwrapped);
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

    /// Synchronizes the interactive bearing lock state with the current
    /// apparent zoom and limits.
    pub(crate) fn sync_bearing_lock(&mut self) {
        self.bearing_locked = self.state.is_bearing_locked_now();
    }

    /// Evaluates the hysteresis-aware bearing lock state for a delta or gesture
    /// targeting `(zoom, latitude, globe)`.
    #[must_use]
    pub(super) fn bearing_locked_at(&self, zoom: f64, latitude: f64, globe: bool) -> bool {
        match self.state.limits().bearing {
            BearingLimit::Free => false,
            BearingLimit::Locked { .. } => true,
            BearingLimit::LockedBelow { min_zoom, .. } => {
                let z = TransformState::apparent_zoom_for(zoom, latitude, globe);
                if self.bearing_locked { z < min_zoom + BEARING_LOCK_HYSTERESIS } else { z < min_zoom }
            }
        }
    }

    /// The style projection at the given public zoom.
    pub(crate) fn projection_at(&self, zoom: f64) -> ViewProjection {
        self.projection_for_zoom.as_ref().map_or_else(|| self.view().params().projection.clone(), |law| law(zoom))
    }

    pub(super) fn is_globe_at_zoom(&self, zoom: f64) -> bool {
        self.projection_at(zoom).globe_transition() > 0.0
    }

    /// A bounds query follows the same projection law as a live jump, including
    /// when the requested zoom crosses a projection boundary.
    pub(crate) fn for_query(&self) -> Self {
        let mut query = Self::from_state(self.state.clone());
        query.projection_for_zoom = self.projection_for_zoom.clone();
        query
    }

    /// Evaluate a fit in the geometry at the candidate zoom.
    pub(crate) fn at_zoom(&self, zoom: f64) -> TransformState {
        let mut state = self.state.clone();
        state.reproject(self.projection_at(zoom));
        state
    }

    /// Whether globe pan, fling, and anchored zoom use trackball rotation
    /// (free 3D rotation over poles). Falls back to turntable while bearing
    /// is locked.
    #[must_use]
    pub(super) fn is_globe_trackball(&self) -> bool {
        self.state.limits().globe_pan_mode == GlobePanMode::Trackball && !self.bearing_locked
    }

    /// Updates interactive bearing lock hysteresis from the current apparent
    /// zoom without starting any transition, returning the locked bearing in
    /// degrees if currently locked.
    pub(super) fn latch_bearing_lock(&mut self) -> Option<f64> {
        self.latch_bearing_at(self.is_elastic_zoom_active())
    }

    fn latch_bearing_at(&mut self, elastic_zoom: bool) -> Option<f64> {
        match self.state.limits().bearing {
            BearingLimit::Free => {
                self.bearing_locked = false;
                None
            }
            BearingLimit::Locked { bearing } => {
                self.bearing_locked = true;
                Some(bearing)
            }
            BearingLimit::LockedBelow { min_zoom, bearing } => {
                let lat = self.view().center(WrapMode::Unwrapped).latitude();
                let zoom = if elastic_zoom {
                    self.view().zoom().max(crate::camera::constraints::zoom_axis(&self.state, lat, false).rest_min)
                } else {
                    self.view().zoom()
                };
                let z = TransformState::apparent_zoom_for(zoom, lat, self.view().is_globe());
                if !self.bearing_locked && z < min_zoom {
                    self.bearing_locked = true;
                } else if self.bearing_locked && z >= min_zoom + BEARING_LOCK_HYSTERESIS {
                    self.bearing_locked = false;
                }
                self.bearing_locked.then_some(bearing)
            }
        }
    }

    /// Updates interactive bearing lock hysteresis from the current apparent
    /// zoom and, when locked, smoothly eases bearing back to the locked angle.
    pub(super) fn update_bearing_lock(&mut self) {
        self.update_bearing_lock_at(None);
    }

    /// Like [`Self::update_bearing_lock`], anchoring a newly started return
    /// ease at `start` when provided (e.g. the frame timestamp in
    /// `update_transitions`).
    pub(super) fn update_bearing_lock_at(&mut self, start: Option<Instant>) {
        if self.is_elastic_bearing_active() {
            return;
        }
        let Some(target_bearing) = self.latch_bearing_lock() else {
            self.cancel_bearing_return();
            return;
        };
        let target_rad = mln_style::math::deg2rad(target_bearing);
        let delta = mln_style::math::wrap(self.view().bearing_rad() - target_rad, -PI, PI).abs();
        if delta <= 1e-6 {
            return;
        }
        // Keep an already-running return-to-locked-bearing ease instead of
        // restarting its timer on every gesture step.
        if self.is_easing_bearing_to(target_rad) {
            return;
        }
        let fraction = (delta / PI).clamp(0.0, 1.0);
        let min_ms = BEARING_LOCK_RETURN_MIN_DURATION.as_secs_f64() * 1000.0;
        let max_ms = BEARING_LOCK_RETURN_MAX_DURATION.as_secs_f64() * 1000.0;
        let duration = Duration::from_millis((min_ms + (max_ms - min_ms) * fraction).round() as u64);
        self.ease_bearing_return(target_bearing, duration, start);
    }

    pub(crate) fn set_frustum_offset(&mut self, frustum_offset: &EdgeInsets) {
        self.globe_drag_hold = None;
        self.state.set_frustum_offset(frustum_offset);
    }

    // MARK: - Projection

    /// Sets what the view draws in (see [`TransformState::set_projection`]).
    pub(crate) fn set_projection(&mut self, projection: ViewProjection) {
        if self.view().params().projection == projection {
            return;
        }
        self.globe_drag_hold = None;
        if self.is_settling_limits() || self.has_elastic_spring() {
            self.state.reproject(projection);
        } else {
            self.state.set_projection(projection);
        }
    }

    /// The projection the style gives at a zoom, which constrains an
    /// animation's target as it constrains a jump.
    pub(crate) fn set_projection_for_zoom(&mut self, projection_for_zoom: Option<ProjectionForZoomFn>) {
        self.globe_drag_hold = None;
        self.projection_for_zoom = projection_for_zoom;
        self.sync_projection();
    }

    /// Keeps the view's projection consistent with the zoom-projection law.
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
        self.state.view().is_location_occluded(lat_lng)
    }

    // MARK: - North Orientation

    pub(crate) fn set_north_orientation(&mut self, orientation: NorthOrientation) {
        self.globe_drag_hold = None;
        self.state.set_north_orientation(orientation);
        self.state.constrain_position(self.state.view().scale());
        self.sync_projection();
    }

    /// Sets whether the center stands on the terrain. The map hands the
    /// setting to [`set_terrain`](Self::set_terrain) on its next update.
    pub(crate) fn set_center_clamped_to_ground(&mut self, clamped: bool) {
        self.state.set_center_clamped_to_ground(clamped);
    }

    // MARK: - Camera projection

    pub(crate) fn set_camera_projection(&mut self, projection: CameraProjection) {
        self.globe_drag_hold = None;
        self.state.set_camera_projection(projection);
    }

    // MARK: - Frame clock

    /// Puts the camera's animations on the host's frame clock: commands start
    /// at the latest frame's time rather than at `Instant::now()` when they are
    /// made, and the map samples them at it. Each frame then shows its
    /// animations exactly one frame further on, whenever the input or the
    /// map's update ran, and an animation started between frames moves by
    /// that frame's interval on the next one: no frame repeats the
    /// camera, and none skips ahead. `None` goes back to `Instant::now()`.
    ///
    /// Orbis starts animations on the first frame after the call, which
    /// keeps the camera still for that frame; a glide that continues a drag
    /// would pause there.
    pub(crate) fn set_frame_time(&mut self, time: Option<Instant>) {
        self.frame_time.set(time);
    }

    /// The clock that [`set_frame_time`](Self::set_frame_time) sets.
    pub(crate) fn frame_clock(&self) -> FrameClock {
        self.frame_time.clone()
    }

    /// The host's frame time, unless it is stale: older than
    /// [`STALE_FRAME_TIME`], as when the host stopped drawing frames or
    /// forgot to set it this frame. A stale frame time would start a command
    /// in the past, which the next frame would show already under way or
    /// over.
    pub(crate) fn frame_time(&self) -> Option<Instant> {
        self.fresh_frame_time(Instant::now())
    }

    fn fresh_frame_time(&self, now: Instant) -> Option<Instant> {
        let time = *self.frame_time.0.lock();
        match time {
            ClockTime::Held(time) => Some(time),
            ClockTime::Frame(time) => (now.saturating_duration_since(time) <= STALE_FRAME_TIME).then_some(time),
            ClockTime::Unset => None,
        }
    }

    /// When commands start: the frame time, or now.
    fn now(&self) -> Instant {
        let now = Instant::now();
        self.fresh_frame_time(now).unwrap_or(now)
    }

    /// The map's time now, by which the changes it schedules come: the
    /// held time, or the system's clock's.
    pub(crate) fn clock_now(&self) -> Instant {
        self.frame_time.held().unwrap_or_else(Instant::now)
    }

    /// Whether a gesture or a command moves the camera: the renderer draws
    /// such frames for speed rather than crispness.
    #[must_use]
    pub(crate) fn is_camera_moving(&self) -> bool {
        self.gesture.in_progress() || self.moving & (CENTER | ZOOM | BEARING) != 0
    }

    // MARK: - Transform state

    #[must_use]
    pub(crate) fn state(&self) -> &TransformState {
        &self.state
    }

    /// The view the camera shows now.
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

    // MARK: Conversion and projection

    #[must_use]
    pub(crate) fn lat_lng_to_screen_coordinate(&self, lat_lng: &LatLng) -> ScreenCoordinate {
        self.view().pixel_at(lat_lng, 0.0)
    }

    /// The screen point (y down) of a place in the world square, at sea
    /// level on the flat map.
    pub(crate) fn world_to_screen_coordinate(&self, world: &Point<f64>) -> ScreenCoordinate {
        self.view().world_to_pixel(world)
    }

    /// The location under `point`, in screen coordinates (y down).
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a NaN
    /// or infinite point.
    pub(crate) fn screen_coordinate_to_lat_lng(
        &self,
        point: &ScreenCoordinate,
        wrap_mode: WrapMode,
    ) -> Result<LatLng, Error> {
        self.view().location_at_pixel(point, 0.0, wrap_mode)
    }

    /// Where the line of sight through `point` (y down) meets the plane
    /// `height` meters above sea level, on which the camera's moves solve
    /// (see `anchor`). Fails as
    /// [`View::screen_coordinate_to_lat_lng_at`].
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
        self.sync_bearing_lock();
    }
}

/// `seconds` truncated to whole nanoseconds; `None`
/// when negative, NaN, or too long for a `Duration` made of nanoseconds. The
/// bound is exclusive because `u64::MAX` rounds up as a double.
fn nanos_from_secs(seconds: f64) -> Option<Duration> {
    (seconds >= 0.0 && seconds * 1e9 < u64::MAX as f64).then(|| Duration::from_nanos((seconds * 1e9) as u64))
}

#[cfg(test)]
mod tests;
