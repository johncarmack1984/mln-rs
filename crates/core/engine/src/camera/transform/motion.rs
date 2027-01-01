//! Unified camera motion scheduler and command ledger.

use std::f64::consts::PI;
use std::time::Duration;

use glam::DVec3;
use mln_style::constants::{DEFAULT_TRANSITION_EASE, TILE_SIZE_D};
use mln_style::geo::{LatLng, UnwrappedLatLng, WrapMode};
use mln_style::time::Instant;
use mln_style::unitbezier::UnitBezier;

use super::anchor::sees_plane;
use super::animation::Path;
use super::gesture::GestureSerial;
use super::physics::{GlidePlan, GlideTurn, ScalarPhase, ScalarTrack};
use super::{CameraCommandId, CameraFields, CameraParts, Command, CommandEnd, Transform, TransformEvent};
use crate::camera::constraints::{AxisRegimes, BearingLatch, PanSpringPlan, Regime};
use crate::camera::view::Pose;
use crate::camera::{
    AnimationOptions, ApparentZoom, CameraOptions, CameraVelocity, Elevation, MercatorZoom, NotchSource,
    TransformState, TransitionEnd, TransitionOutcome, VerticalPerspectiveProjection,
};
use crate::geo::{Focus, ScreenCoordinate};
use crate::log_target;
use crate::map::events::{CameraChange, CameraChangeMode, CameraChangeSource, CameraMotionState};

// MARK: - Command ledger

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct GroupId(u64);

pub(super) struct CommandGroup {
    pub(super) id: GroupId,
    pub(super) command: Option<CameraCommandId>,
    pub(super) transition_id: Option<u64>,
    pub(super) change: CameraChange,
    pub(super) gesture: Option<GestureSerial>,
    pub(super) live: u32,
    pub(super) outcome: TransitionOutcome,
}

impl CommandGroup {
    fn end(&self) -> TransitionEnd {
        TransitionEnd { outcome: self.outcome, generation: 0 }
    }
}

struct CommandJoin {
    command: CameraCommandId,
    remaining: u32,
    outcome: TransitionOutcome,
}

/// Priority: `Cancelled > Closed > Replaced > Completed`.
fn merge_outcome(a: TransitionOutcome, b: TransitionOutcome) -> TransitionOutcome {
    match (a, b) {
        (TransitionOutcome::Cancelled, _) | (_, TransitionOutcome::Cancelled) => TransitionOutcome::Cancelled,
        (TransitionOutcome::Closed, _) | (_, TransitionOutcome::Closed) => TransitionOutcome::Closed,
        (TransitionOutcome::Replaced, _) | (_, TransitionOutcome::Replaced) => TransitionOutcome::Replaced,
        _ => TransitionOutcome::Completed,
    }
}

#[derive(Default)]
pub(super) struct CommandLedger {
    next_group: u64,
    groups: Vec<CommandGroup>,
    joins: Vec<CommandJoin>,
}

impl CommandLedger {
    pub(super) fn open_group(
        &mut self,
        command: Option<CameraCommandId>,
        transition_id: Option<u64>,
        change: CameraChange,
        gesture: Option<GestureSerial>,
        live: u32,
    ) -> GroupId {
        let id = GroupId(self.next_group);
        self.next_group += 1;
        self.groups.push(CommandGroup {
            id,
            command,
            transition_id,
            change,
            gesture,
            live,
            outcome: TransitionOutcome::Completed,
        });
        id
    }

    pub(super) fn group_transition_id(&self, id: GroupId) -> Option<u64> {
        self.groups.iter().find(|g| g.id == id).and_then(|g| g.transition_id)
    }

    pub(super) fn group_live(&self, id: GroupId) -> u32 {
        self.groups.iter().find(|g| g.id == id).map_or(0, |g| g.live)
    }

    pub(super) fn has_gesture(&self, serial: GestureSerial) -> bool {
        self.groups.iter().any(|g| g.gesture == Some(serial))
    }

    pub(super) fn finish_track(&mut self, id: GroupId, outcome: TransitionOutcome) -> Option<CommandGroup> {
        let idx = self.groups.iter().position(|g| g.id == id)?;
        let g = &mut self.groups[idx];
        g.outcome = merge_outcome(g.outcome, outcome);
        g.live = g.live.saturating_sub(1);
        (g.live == 0).then(|| self.groups.remove(idx))
    }

    pub(super) fn join_ends(&mut self, id: Option<CameraCommandId>, count: u32) {
        if let Some(command) = id.filter(|_| count > 1) {
            self.joins.push(CommandJoin { command, remaining: count, outcome: TransitionOutcome::Completed });
        }
    }

    pub(super) fn resolve_end(
        &mut self,
        command: Option<CameraCommandId>,
        transition_id: Option<u64>,
        mut end: TransitionEnd,
    ) -> Option<CommandEnd> {
        let command = command?;
        if let Some(idx) = self.joins.iter().position(|j| j.command == command) {
            let join = &mut self.joins[idx];
            join.remaining = join.remaining.saturating_sub(1);
            join.outcome = merge_outcome(join.outcome, end.outcome);
            if join.remaining > 0 {
                return None;
            }
            end.outcome = join.outcome;
            self.joins.swap_remove(idx);
        }
        Some(CommandEnd { command, transition_id, end })
    }
}

// MARK: - Track model

#[derive(Clone, Copy, PartialEq)]
pub(super) struct AnchorHold {
    pub(super) screen: ScreenCoordinate,
    pub(super) location: LatLng,
    pub(super) height: f64,
}

pub(super) struct PathTrack {
    pub(super) path: Path,
    pub(super) duration: Duration,
    pub(super) easing: Option<UnitBezier>,
    pub(super) anchor: Option<AnchorHold>,
    pivot: Option<Pivot>,
    pub(super) implicit_zoom_fields: CameraFields,
    pub(super) during: AxisRegimes,
}

pub(super) enum TrackKind {
    Path(Box<PathTrack>),
    PanGlide { glide: GlidePlan, applied: f64, total: ScreenCoordinate, turn: Option<GlideTurn> },
    PanSpring { plan: PanSpringPlan, start: Duration },
    Scalar(ScalarTrack),
}

pub(super) struct Track {
    pub(super) group: GroupId,
    pub(super) fields: CameraFields,
    pub(super) coupled_fields: CameraFields,
    pub(super) moving_fields: CameraFields,
    pub(super) source: CameraChangeSource,
    pub(super) notch_parts: CameraParts,
    pub(super) start: Instant,
    pub(super) last_elapsed: Duration,
    pub(super) kind: TrackKind,
    pub(super) finished: bool,
}

impl Track {
    fn as_path(&self) -> Option<&PathTrack> {
        if let TrackKind::Path(p) = &self.kind { Some(p) } else { None }
    }

    fn as_path_mut(&mut self) -> Option<&mut PathTrack> {
        if let TrackKind::Path(p) = &mut self.kind { Some(p) } else { None }
    }

    pub(super) fn during(&self) -> AxisRegimes {
        self.as_path().filter(|_| !self.finished).map_or(AxisRegimes::RESTING, |p| p.during)
    }

    pub(super) fn is_path(&self) -> bool {
        self.as_path().is_some()
    }

    fn is_zero_duration_path(&self) -> bool {
        self.as_path().is_some_and(|p| p.duration.is_zero())
    }

    pub(super) fn is_command(&self) -> bool {
        self.source == CameraChangeSource::Command && self.is_path()
    }

    pub(super) fn is_spring(&self) -> bool {
        !self.finished
            && matches!(
                self.kind,
                TrackKind::PanSpring { .. } | TrackKind::Scalar(ScalarTrack { phase: ScalarPhase::Spring { .. }, .. })
            )
    }

    fn is_idle_pending_snap(&self) -> bool {
        matches!(self.kind, TrackKind::Scalar(ScalarTrack { phase: ScalarPhase::PendingSnap, .. }))
    }

    pub(super) fn keyframe(&self, state: &TransformState, t: f64) -> Option<Keyframe> {
        self.as_path().map(|p| p.path.sample(state, t))
    }

    pub(super) fn end_center(&self, state: &TransformState, frame: &Pose, ground: &dyn Elevation) -> LatLng {
        let Some(path) = self.as_path() else { return frame.center(state.view().world()).wrapped() };
        let end = path.path.sample(state, 1.0);
        match path.anchor {
            Some(hold) => {
                let mut camera = *frame;
                self.fields.overlay(&mut camera, &end.pose(state));
                anchored_end(state, camera, hold, ground)
            }
            None => end.center.wrapped(),
        }
    }

    pub(super) fn velocity(&self) -> CameraVelocity {
        match &self.kind {
            TrackKind::PanGlide { glide, total, .. } => {
                let share = glide.speed(self.last_elapsed);
                CameraVelocity { pan: ScreenCoordinate::new(total.x * share, total.y * share), ..Default::default() }
            }
            TrackKind::Scalar(ScalarTrack { axis, phase: ScalarPhase::Glide { glide, total, .. }, .. }) => {
                axis.velocity(total * glide.speed(self.last_elapsed))
            }
            _ => CameraVelocity::default(),
        }
    }

    fn eased_progress(&self, now: Option<Instant>) -> f64 {
        let Some(p) = self.as_path() else { return 1.0 };
        let t = match now {
            Some(now) if !p.duration.is_zero() => mln_style::math::clamp_f64(
                now.saturating_duration_since(self.start).div_duration_f64(p.duration),
                0.0,
                1.0,
            ),
            _ => 1.0,
        };
        if t == 1.0 { 1.0 } else { p.easing.unwrap_or(DEFAULT_TRANSITION_EASE).solve(t, 0.001) }
    }

    pub(super) fn share(&self, now: Option<Instant>) -> f64 {
        let k = self.eased_progress(now);
        self.as_path().map_or(k, |p| p.path.share(k))
    }

    pub(super) fn remaining(&self, now: Option<Instant>) -> Duration {
        self.as_path().map_or(Duration::ZERO, |p| p.duration.saturating_sub(self.elapsed(now)))
    }

    pub(super) fn elapsed(&self, now: Option<Instant>) -> Duration {
        now.map_or(Duration::MAX, |now| now.saturating_duration_since(self.start))
    }

    fn has_run_out(&self, now: Option<Instant>) -> bool {
        self.finished
            || self
                .as_path()
                .is_some_and(|p| now.is_none_or(|now| now >= self.start && self.elapsed(Some(now)) >= p.duration))
    }
}

// MARK: - Keyframe & placement

#[derive(Clone, Copy)]
pub(super) struct Keyframe {
    pub(super) center: UnwrappedLatLng,
    pub(super) zoom: MercatorZoom,
    pub(super) bearing: f64,
    pub(super) pitch: f64,
    pub(super) roll: f64,
    pub(super) fov: f64,
    pub(super) center_altitude: f64,
    pub(super) focus: Focus,
}

impl Keyframe {
    pub(super) fn of(view: &crate::camera::View) -> Self {
        Self {
            center: view.center_unwrapped(),
            zoom: view.mercator_zoom(),
            bearing: view.bearing_rad(),
            pitch: view.pitch(),
            roll: view.roll(),
            fov: view.fov(),
            center_altitude: view.center_altitude(),
            focus: view.focus(),
        }
    }

    fn pose(&self, state: &TransformState) -> Pose {
        Pose {
            focus: self.focus,
            fov: self.fov,
            bearing: self.bearing,
            roll: self.roll,
            pitch: self.pitch,
            center_altitude: self.center_altitude,
            ..state.pose_at(self.center.unwrapped(), self.zoom)
        }
    }
}

impl CameraFields {
    fn overlay(self, pose: &mut Pose, value: &Pose) {
        if self.contains(Self::CENTER) {
            pose.center_point = value.center_point;
        }
        if self.contains(Self::ZOOM) {
            pose.scale = value.scale;
        }
        if self.contains(Self::BEARING) {
            pose.bearing = value.bearing;
        }
        if self.contains(Self::PITCH) {
            pose.pitch = value.pitch;
        }
        if self.contains(Self::FOCUS) {
            pose.focus = value.focus;
        }
        if self.contains(Self::ALTITUDE) {
            pose.center_altitude = value.center_altitude;
        }
        if self.contains(Self::ROLL) {
            pose.roll = value.roll;
        }
        if self.contains(Self::FOV) {
            pose.fov = value.fov;
        }
    }
}

#[derive(Clone, Copy)]
struct Pivot {
    raw: ScreenCoordinate,
    changes_bearing: bool,
    changes_pitch: bool,
}

pub(super) struct Frame {
    pub(super) pose: Pose,
    fields: CameraFields,
    pub(super) regimes: AxisRegimes,
    pub(super) latch: Option<BearingLatch>,
    pub(super) anchor: Option<(AnchorHold, Option<usize>)>,
    pivot: Option<Pivot>,
}

impl Frame {
    pub(super) fn new(pose: Pose, fields: CameraFields, regimes: AxisRegimes, latch: Option<BearingLatch>) -> Self {
        Self { pose, fields, regimes, latch, anchor: None, pivot: None }
    }
}

pub(super) fn anchored_end(
    state: &TransformState,
    mut camera: Pose,
    hold: AnchorHold,
    ground: &dyn Elevation,
) -> LatLng {
    let mut state = state.clone();
    camera.center_altitude = state.view().center_altitude();
    state.commit_pose(camera, CameraFields::POSITION, AxisRegimes::RESTING, None);
    let anchor = &hold.screen;
    if state.view().is_globe() || !sees_plane(state.view(), anchor, hold.height) {
        return state.view().center(WrapMode::Wrapped);
    }
    let _ = state.hold_location(&hold.location, anchor, hold.height, AxisRegimes::RESTING, None);
    let view = state.view();
    let center = view.center(WrapMode::Unwrapped);
    let on_ground = view.line_of_sight(anchor).and_then(|(near, far)| {
        let world = view.world().project(&center, 1.0 / TILE_SIZE_D);
        let at = DVec3::new(world.x, world.y, view.center_altitude());
        view.ground_along(at - (far - near), at + (far - near), ground)
    });
    view.world().wrap(on_ground.map_or(center, |hit| hit.location(view.world(), WrapMode::Unwrapped)))
}

fn same_zoom(target: f64, current: f64) -> bool {
    (target - current).abs() <= 1e-9
}

#[derive(Default, Clone, Copy)]
pub(super) struct PathSpec {
    pub(super) start: Option<Instant>,
    pub(super) duration: Duration,
    pub(super) flight: bool,
    pub(super) synchronous: bool,
    pub(super) implicit_zoom_fields: CameraFields,
    pub(super) during: AxisRegimes,
}

// MARK: - Transform scheduler

impl Transform {
    pub(super) fn resolve_conditioned_anchor(
        &self,
        anchor: ScreenCoordinate,
        changes_zoom: bool,
        changes_bearing: bool,
        changes_pitch: bool,
    ) -> Option<AnchorHold> {
        let mut height = self.anchor_height(&anchor, &anchor);
        let mut point = anchor;
        if self.view().is_globe() {
            if !changes_zoom && (changes_bearing || changes_pitch) {
                point = VerticalPerspectiveProjection::conditioned_pivot_anchor(
                    self.view(),
                    &point,
                    height,
                    changes_pitch,
                )?;
            }
        } else if changes_zoom {
            (point, height) = self.conditioned_zoom_anchor(&anchor, height)?;
            if changes_pitch {
                point = self.conditioned_flat_pivot_anchor(&point, height, changes_bearing, true)?;
            }
        } else if changes_bearing || changes_pitch {
            point = self.conditioned_flat_pivot_anchor(&anchor, height, changes_bearing, changes_pitch)?;
        }
        if !self.view().has_lat_lng_at(&point, height) {
            return None;
        }
        self.view().screen_coordinate_to_lat_lng_at(&point, height, WrapMode::Unwrapped).map(|location| AnchorHold { screen: point, location, height }).map_err(|e| {
            tracing::error!(target: log_target::GENERAL, error = %e.message(), "Ignoring an anchor that has no location");
        }).ok()
    }

    fn apply_anchor(
        &mut self,
        hold: AnchorHold,
        index: Option<usize>,
        globe_anchor: Option<(LatLng, ApparentZoom)>,
        before_center: UnwrappedLatLng,
        regimes: AxisRegimes,
        latch: Option<BearingLatch>,
    ) {
        let zoom = self.view().apparent_zoom();
        if let Some((location, zoom_before)) = globe_anchor
            && self.globe_on_screen()
            && (zoom - zoom_before).abs() > 1e-9
        {
            let zoom_delta = zoom - zoom_before;
            if let Some((center, bearing)) = VerticalPerspectiveProjection::zoom_around_point(
                self.view(),
                &hold.screen,
                &location,
                hold.height,
                zoom_delta,
                self.is_globe_trackball(),
            ) {
                let mut pose = self.state.pose_at_center(center);
                if let Some(bearing) = bearing {
                    pose.bearing = bearing;
                }
                self.state.commit_pose(pose, CameraFields::CENTER, regimes, latch);
            }
            if let Some(index) = index
                && zoom_delta < 0.0
                && let Ok(now_under) =
                    self.view().screen_coordinate_to_lat_lng_at(&hold.screen, hold.height, WrapMode::Unwrapped)
                && let Some(anchor) = self.tracks[index].as_path_mut().and_then(|p| p.anchor.as_mut())
            {
                anchor.location = now_under;
            }
            return;
        }
        if !self.view().is_globe() && !sees_plane(self.view(), &hold.screen, hold.height) {
            self.state.commit_pose(
                self.state.pose_at_center(before_center.unwrapped()),
                CameraFields::CENTER,
                regimes,
                latch,
            );
            if let Some(index) = index {
                if let Some(path) = self.tracks[index].as_path_mut() {
                    path.anchor = None;
                }
                self.tracks[index].fields.remove(CameraFields::CENTER);
            }
            return;
        }
        if let Err(e) = self.state.hold_location(&hold.location, &hold.screen, hold.height, regimes, latch) {
            tracing::error!(target: log_target::GENERAL, error = %e.message(), "Can't hold the anchor at its location");
        }
    }

    pub(super) fn shift_tracks_longitude(&mut self, delta: f64) {
        for track in &mut self.tracks {
            match &mut track.kind {
                TrackKind::Path(path_track) => {
                    path_track.path.shift_longitude(delta);
                    if let Some(anchor) = &mut path_track.anchor {
                        anchor.location = LatLng::saturating(
                            anchor.location.latitude(),
                            anchor.location.longitude() + delta,
                            WrapMode::Unwrapped,
                        );
                    }
                }
                TrackKind::PanSpring { plan, .. } => plan.shift_longitude(delta),
                TrackKind::PanGlide { .. } | TrackKind::Scalar(_) => {}
            }
        }
    }

    fn compose_frame(
        &self,
        samples: impl Iterator<Item = (Pose, CameraFields, AxisRegimes, CameraChangeSource)>,
    ) -> Frame {
        let mut frame = Frame::new(self.view().params().pose, CameraFields::NONE, self.regimes(), None);
        let mut interactive = false;
        let mut command_bearing = false;
        for (pose, fields, regimes, source) in samples {
            fields.overlay(&mut frame.pose, &pose);
            frame.fields |= fields;
            frame.regimes = frame.regimes.merge(regimes);
            interactive |= source != CameraChangeSource::Command;
            command_bearing |= source == CameraChangeSource::Command && fields.contains(CameraFields::BEARING);
        }
        frame.latch = (interactive && !command_bearing).then_some(self.bearing_latch);
        frame
    }

    fn evaluate_frame(
        &mut self,
        mut frame: Frame,
        now: Option<Instant>,
        submission: Option<(CameraChangeSource, Option<AnchorHold>)>,
    ) {
        let lands = self.plan_altitude(&mut frame.pose, now, submission);
        self.place_frame(frame);
        if lands {
            self.stand_on_ground();
        }
        self.keep_clear_of_ground();
    }

    pub(super) fn place_frame(&mut self, mut frame: Frame) {
        if let Some(pivot) = frame.pivot.take() {
            // The two operations can have different usable anchors. Solve
            // the second ray in the view that the zoom actually produced.
            let (bearing, pitch) = (frame.pose.bearing, frame.pose.pitch);
            let regimes = frame.regimes;
            frame.pose.bearing = self.view().bearing_rad();
            frame.pose.pitch = self.view().pitch();
            frame.regimes.bearing = Regime::Elastic;
            frame.regimes.pitch = Regime::Elastic;
            self.place_anchored(&frame);
            frame.pose = Pose { bearing, pitch, ..self.view().params().pose };
            frame.regimes = regimes;
            frame.anchor = self
                .resolve_conditioned_anchor(pivot.raw, false, pivot.changes_bearing, pivot.changes_pitch)
                .map(|h| (h, None));
        }
        self.place_anchored(&frame);
    }

    fn place_anchored(&mut self, frame: &Frame) {
        let Some((mut hold, index)) = frame.anchor else {
            let shift = self.state.commit_pose(frame.pose, frame.fields, frame.regimes, frame.latch);
            if shift != 0.0 {
                self.shift_tracks_longitude(shift);
            }
            return;
        };
        let mut before = self.view().center_unwrapped();
        let globe = self.globe_on_screen().then(|| {
            let loc = self
                .view()
                .screen_coordinate_to_lat_lng_at(&hold.screen, hold.height, WrapMode::Unwrapped)
                .unwrap_or_else(|e| {
                    tracing::error!(
                        target: log_target::GENERAL,
                        error = %e.message(),
                        "Zooming around the anchor's location at the start, as it has none now"
                    );
                    hold.location
                });
            (loc, self.view().apparent_zoom())
        });
        let shift = self.state.commit_pose(frame.pose, frame.fields, frame.regimes, frame.latch);
        if shift != 0.0 {
            before = UnwrappedLatLng::saturating(before.latitude(), before.longitude() + shift);
            self.shift_tracks_longitude(shift);
            hold.location =
                LatLng::saturating(hold.location.latitude(), hold.location.longitude() + shift, WrapMode::Unwrapped);
        }
        self.apply_anchor(hold, index, globe, before, frame.regimes, frame.latch);
    }

    fn active_track_anchor(&self) -> Option<(AnchorHold, Option<usize>)> {
        self.tracks.iter().enumerate().rev().find_map(|(idx, t)| {
            t.as_path()?.anchor.filter(|_| t.fields.contains(CameraFields::CENTER)).map(|hold| (hold, Some(idx)))
        })
    }

    /// Whether a running change moves the center along a path of its own,
    /// as a flight, an ease to a center and a pan's spring back inside the
    /// bounds do, rather than holding a location under a pixel or moving
    /// the center on from where it is.
    pub(super) fn center_follows_a_path(&self) -> bool {
        self.tracks.iter().any(|t| match &t.kind {
            TrackKind::Path(path) => t.fields.contains(CameraFields::CENTER) && path.anchor.is_none(),
            TrackKind::PanSpring { .. } => true,
            TrackKind::PanGlide { .. } | TrackKind::Scalar(_) => false,
        })
    }

    /// The location under each pixel that a running change holds, with its
    /// height: an anchored command's, an anchored glide's, and a rubber
    /// band's, in the order [`move_held_pixels`](Self::move_held_pixels)
    /// visits them. `None` for a pixel that shows no location.
    pub(super) fn held_locations(&self) -> Vec<Option<(LatLng, f64)>> {
        let under = |pixel: &ScreenCoordinate| {
            let height = self.anchor_height(pixel, pixel);
            self.view()
                .screen_coordinate_to_lat_lng_at(pixel, height, WrapMode::Unwrapped)
                .ok()
                .map(|location| (location, height))
        };
        self.tracks
            .iter()
            .filter_map(|t| match &t.kind {
                TrackKind::Path(path) => path.anchor.map(|hold| Some((hold.location, hold.height))),
                TrackKind::Scalar(scalar) => scalar.anchor.as_ref().map(under),
                TrackKind::PanGlide { .. } | TrackKind::PanSpring { .. } => None,
            })
            .chain(self.gesture.elastic_anchor.as_ref().map(under))
            .collect()
    }

    /// Moves each pixel that a running change holds to where its location,
    /// from [`held_locations`](Self::held_locations), is now, so that the
    /// change goes on holding the location where a change of the view moved
    /// it. A pixel that showed no location moves by `shift`.
    pub(super) fn move_held_pixels(&mut self, locations: &[Option<(LatLng, f64)>], shift: ScreenCoordinate) {
        let view = self.state.view();
        let pixels = self
            .tracks
            .iter_mut()
            .filter_map(|t| match &mut t.kind {
                TrackKind::Path(path) => path.anchor.as_mut().map(|hold| &mut hold.screen),
                TrackKind::Scalar(scalar) => scalar.anchor.as_mut(),
                TrackKind::PanGlide { .. } | TrackKind::PanSpring { .. } => None,
            })
            .chain(self.gesture.elastic_anchor.as_mut());
        for (pixel, location) in pixels.zip(locations) {
            let moved = location
                .map(|(location, height)| view.lat_lng_to_screen_coordinate_at(&location, height))
                .filter(|p| p.x.is_finite() && p.y.is_finite());
            *pixel = moved.unwrap_or(ScreenCoordinate::new(pixel.x + shift.x, pixel.y + shift.y));
        }
    }

    // MARK: Immediate & animated path submission

    pub(super) fn start_path(
        &mut self,
        cmd: Command,
        camera: &CameraOptions,
        animation: &AnimationOptions,
        path: Path,
        spec: PathSpec,
    ) {
        let PathSpec { start, duration, flight, synchronous, implicit_zoom_fields, during } = spec;
        let mut fields = CameraFields::from(camera) | implicit_zoom_fields;
        if self.clamped() {
            fields.remove(CameraFields::ALTITUDE);
        }
        let mut coupled_fields = if flight { CameraFields::POSITION } else { CameraFields::NONE };
        fields |= coupled_fields;
        let mut path = PathTrack {
            path,
            duration,
            easing: animation.easing,
            anchor: None,
            pivot: None,
            implicit_zoom_fields,
            during,
        };
        let target = path.path.sample(&self.state, 1.0).pose(&self.state);
        let zoom = crate::camera::scale_zoom(target.scale);
        let dz = (!duration.is_zero() || fields.contains(CameraFields::ZOOM)) && !same_zoom(zoom, self.view().zoom());
        let db = fields.contains(CameraFields::BEARING) && (target.bearing - self.view().bearing_rad()).abs() > 1e-12;
        let dp = fields.contains(CameraFields::PITCH) && (target.pitch - self.view().pitch()).abs() > 1e-12;
        let raw_anchor = camera.anchor.filter(|_| camera.center.is_none());
        if let Some(raw) = raw_anchor {
            path.anchor = if duration.is_zero() && dz && (db || dp) {
                let zoom_hold = self.resolve_conditioned_anchor(raw, true, false, false);
                if zoom_hold != self.resolve_conditioned_anchor(raw, false, db, dp) {
                    path.pivot = Some(Pivot { raw, changes_bearing: db, changes_pitch: dp });
                }
                zoom_hold
            } else {
                self.resolve_conditioned_anchor(raw, dz, db, dp)
            };
        }
        if path.anchor.is_some() || path.pivot.is_some() {
            fields |= CameraFields::CENTER;
            // The focus only places the center that holding the anchor
            // decides, so it goes on alone when a later command takes the
            // center.
            coupled_fields = fields;
            coupled_fields.remove(CameraFields::FOCUS);
        }
        if fields.is_empty() {
            path.duration = Duration::ZERO;
        }
        let change = CameraChange {
            mode: if path.duration.is_zero() { CameraChangeMode::Immediate } else { CameraChangeMode::Animated },
            source: cmd.source,
            parts: cmd.parts,
            ..CameraChange::default()
        };
        let (finished_groups, interrupted) = if during == AxisRegimes::PHYSICAL && !path.duration.is_zero() {
            let (groups, physical, spring) = self.reap_tracks(|_, _| true, |_, _| TransitionOutcome::Cancelled);
            (groups, physical || spring)
        } else {
            self.release_fields(fields)
        };

        if synchronous {
            self.update_movement_flags();
            self.finish_groups(finished_groups, interrupted);
            self.emit_camera_will_change(change);
            let mut frame = self.compose_frame(std::iter::once((target, fields, during, cmd.source)));
            frame.pivot = path.pivot;
            frame.anchor =
                if raw_anchor.is_none() { self.active_track_anchor() } else { path.anchor.map(|h| (h, None)) };
            self.evaluate_frame(frame, Some(self.now()), Some((cmd.source, path.anchor)));
            self.come_to_rest();
            self.report_end(cmd.id, animation.transition_id, TransitionEnd::default());
            self.emit_camera_did_change(change);
            return;
        }

        let mut moving_fields = CameraFields::NONE;
        if flight || path.anchor.is_some() || camera.center != Some(self.view().center(WrapMode::Unwrapped)) {
            moving_fields |= CameraFields::CENTER;
        }
        if flight || zoom != self.view().zoom() {
            moving_fields |= CameraFields::ZOOM;
        }
        if target.bearing != self.view().bearing_rad() {
            moving_fields |= CameraFields::BEARING;
        }
        let start = start.unwrap_or_else(|| self.now());
        let duration = path.duration;
        let group = self.ledger.open_group(cmd.id, animation.transition_id, change, None, 1);
        self.tracks.push(Track {
            group,
            fields,
            coupled_fields,
            moving_fields,
            source: cmd.source,
            notch_parts: cmd.parts,
            start,
            last_elapsed: Duration::ZERO,
            kind: TrackKind::Path(Box::new(path)),
            finished: false,
        });
        self.update_movement_flags();
        self.finish_groups(finished_groups, interrupted);
        self.emit_camera_will_change(change);

        if duration.is_zero() {
            let index = self.tracks.len() - 1;
            self.apply_path_tracks(Some(index), Some(start));
            let track = self.tracks.remove(index);
            let done = self.ledger.finish_track(track.group, TransitionOutcome::Completed);
            self.update_movement_flags();
            if let Some(group) = done {
                self.finish_groups(vec![group], false);
            }
        }
    }

    // MARK: Frame update loop

    pub(crate) fn update_transitions(&mut self, now: Option<Instant>) {
        if self.tracks.is_empty() {
            return;
        }
        let start = self.axis_values();
        let ran_interactive = self.tracks.iter().any(|t| t.source != CameraChangeSource::Command);
        if self.tracks.iter().any(Track::is_path) {
            self.apply_path_tracks(None, now);
        }
        let mut ran_physics = false;
        for index in 0..self.tracks.len() {
            if !self.tracks[index].is_path() {
                ran_physics = true;
                self.step_physics_track(index, now);
            }
        }
        if ran_physics {
            self.keep_clear_of_ground();
        }
        if ran_interactive {
            let mut active = CameraParts::default();
            let mut momentum = CameraParts::default();
            for track in &self.tracks {
                let parts = match track.source {
                    CameraChangeSource::Gesture if self.gesture.is_active() => &mut active,
                    CameraChangeSource::Momentum => &mut momentum,
                    _ => continue,
                };
                parts.zoom |= track.notch_parts.zoom && track.fields.contains(CameraFields::ZOOM);
                parts.bearing |= track.notch_parts.bearing && track.fields.contains(CameraFields::BEARING);
                parts.pitch |= track.notch_parts.pitch && track.fields.contains(CameraFields::PITCH);
            }
            self.sample_notches(start, active, NotchSource::Active);
            self.sample_notches(start, momentum, NotchSource::Momentum);
        }
        let (completed, _, _) =
            self.reap_tracks(|t, _| t.has_run_out(now) || t.fields.is_empty(), |_, _| TransitionOutcome::Completed);
        self.update_movement_flags();
        if self.in_transition() {
            self.emit_camera_is_changing();
        }
        self.finish_groups(completed, false);
        if ran_interactive {
            self.update_bearing_lock_at(now);
        }
        self.sync_motion_state();
    }

    fn apply_path_tracks(&mut self, only: Option<usize>, now: Option<Instant>) {
        // A completing path contributes its endpoint but loses any temporary
        // exemption before placement, including for concurrent physics steps.
        let range = only.map_or(0..self.tracks.len(), |index| index..index + 1);
        for track in &mut self.tracks[range.clone()] {
            if track.during().has_physical_only() && track.has_run_out(now) {
                track.finished = true;
            }
        }
        let active = &self.tracks[range];
        let mut frame = self.compose_frame(active.iter().filter_map(|track| {
            let path = track.as_path()?;
            let pose = path.path.sample(&self.state, track.eased_progress(now)).pose(&self.state);
            Some((pose, track.fields, track.during(), track.source))
        }));
        frame.pivot = active.iter().find_map(|track| track.as_path()?.pivot);
        frame.anchor = self.active_track_anchor().or_else(|| {
            let raw = self.active_scalar_anchor(None)?;
            let current = &self.view().params().pose;
            self.resolve_conditioned_anchor(
                raw,
                frame.pose.scale != current.scale,
                frame.pose.bearing != current.bearing,
                frame.pose.pitch != current.pitch,
            )
            .map(|h| (h, None))
        });
        self.evaluate_frame(frame, now, None);
    }

    // MARK: Lifecycle, reaping, cancellation & queries

    pub(super) fn update_movement_flags(&mut self) {
        self.moving = self.tracks.iter().fold(CameraFields::NONE, |m, t| m | (t.fields & t.moving_fields));
    }

    pub(super) fn finish_groups(&mut self, groups: Vec<CommandGroup>, clamp_limits: bool) {
        if clamp_limits && !self.tracks.iter().any(|t| t.during().has_physical_only()) && !self.has_elastic_spring() {
            self.state.commit_pose(self.view().params().pose, CameraFields::NONE, AxisRegimes::RESTING, None);
            self.bearing_latch.sync(&self.state);
        }
        if !self.has_elastic_spring() && !self.gesture.is_active() {
            self.gesture.elastic_anchor = None;
        }
        for group in &groups {
            self.end_gesture_momentum(group.gesture);
        }
        if !groups.is_empty() {
            self.come_to_rest();
        }
        for group in groups {
            self.report_end(group.command, group.transition_id, group.end());
            self.emit_camera_did_change(group.change);
        }
    }

    /// Unified track reaper for field replacement, completion, cancellation, and close.
    fn reap_tracks(
        &mut self,
        mut pred: impl FnMut(&Track, &CommandLedger) -> bool,
        mut outcome_fn: impl FnMut(&Track, &CommandLedger) -> TransitionOutcome,
    ) -> (Vec<CommandGroup>, bool, bool) {
        let ledger = &mut self.ledger;
        let (mut interrupted_physical, mut interrupted_spring) = (false, false);
        let mut groups = Vec::new();
        self.tracks.retain(|track| {
            if !pred(track, ledger) {
                return true;
            }
            interrupted_physical |= track.during().has_physical_only();
            interrupted_spring |= track.is_spring();
            let outcome = outcome_fn(track, ledger);
            if let Some(group) = ledger.finish_track(track.group, outcome) {
                groups.push(group);
            }
            false
        });
        (groups, interrupted_physical, interrupted_spring)
    }

    pub(super) fn release_fields(&mut self, fields: CameraFields) -> (Vec<CommandGroup>, bool) {
        for active in &mut self.tracks {
            let mut replaced = fields;
            let coupled = active.coupled_fields & active.fields;
            if coupled.intersects(replaced) {
                replaced |= coupled;
            }
            if replaced.contains(CameraFields::ZOOM)
                && let Some(p) = active.as_path()
            {
                replaced |= p.implicit_zoom_fields;
            }
            active.fields.remove(replaced);
        }
        let (groups, physical, spring) = self.reap_tracks(
            |t, _| t.fields.is_empty(),
            |t, ledger| {
                if t.is_idle_pending_snap() && ledger.group_live(t.group) > 1 {
                    TransitionOutcome::Completed
                } else {
                    TransitionOutcome::Replaced
                }
            },
        );
        (groups, physical || spring)
    }

    fn stop_tracks(&mut self, pred: impl FnMut(&Track, &CommandLedger) -> bool) -> bool {
        let before = self.tracks.len();
        let (groups, physical, spring) = self.reap_tracks(pred, |_, _| TransitionOutcome::Cancelled);
        if self.tracks.len() == before {
            return false;
        }
        self.update_movement_flags();
        self.finish_groups(groups, physical || spring);
        true
    }

    fn active_scalar_anchor(&self, filter: Option<u64>) -> Option<ScreenCoordinate> {
        let matches = |t: &Track| filter.is_none_or(|id| self.ledger.group_transition_id(t.group) == Some(id));
        if self.tracks.iter().any(|t| matches(t) && matches!(t.kind, TrackKind::PanGlide { .. })) {
            return None;
        }
        self.tracks.iter().rev().find_map(|t| {
            if matches(t)
                && t.fields.contains(CameraFields::CENTER)
                && let TrackKind::Scalar(s) = t.kind
            {
                s.anchor
            } else {
                None
            }
        })
    }

    fn path_end(&self, field: CameraFields) -> Option<Keyframe> {
        self.tracks.iter().rev().find(|t| t.fields.contains(field))?.keyframe(&self.state, 1.0)
    }

    #[must_use]
    pub(super) fn is_settling_limits(&self) -> bool {
        self.tracks.iter().any(|t| t.during() == AxisRegimes::PHYSICAL)
    }

    #[must_use]
    pub(super) fn has_bearing_return_transition(&self) -> bool {
        self.tracks.iter().any(|t| t.during() == AxisRegimes::BEARING_RETURN)
    }

    #[must_use]
    pub(crate) fn in_transition(&self) -> bool {
        self.tracks.iter().any(|t| !t.is_zero_duration_path())
    }

    #[must_use]
    pub(super) fn is_easing_bearing_to(&self, target_bearing: f64) -> bool {
        self.tracks.iter().any(|t| {
            t.fields.contains(CameraFields::BEARING)
                && t.keyframe(&self.state, 1.0)
                    .is_some_and(|f| mln_style::math::wrap(f.bearing - target_bearing, -PI, PI).abs() <= 1e-6)
        })
    }

    #[must_use]
    pub(super) fn end_zoom(&self) -> MercatorZoom {
        self.path_end(CameraFields::ZOOM).map_or_else(|| self.view().mercator_zoom(), |k| k.zoom)
    }

    #[must_use]
    pub(super) fn end_center(&self) -> LatLng {
        self.path_end(CameraFields::CENTER)
            .map_or_else(|| self.view().center(WrapMode::Unwrapped), |k| k.center.unwrapped())
    }

    pub(super) fn cancel_elastic_transitions(&mut self) {
        self.gesture.elastic_anchor = None;
        let before = self.tracks.len();
        let (groups, _, _) = self.reap_tracks(
            |t, _| t.is_spring(),
            |t, ledger| {
                if ledger.group_live(t.group) <= 1 {
                    TransitionOutcome::Cancelled
                } else {
                    TransitionOutcome::Completed
                }
            },
        );
        if self.tracks.len() != before {
            self.update_movement_flags();
            self.finish_groups(groups, false);
        }
    }

    pub(super) fn cancel_bearing_return(&mut self) {
        self.stop_tracks(|t, _| t.during() == AxisRegimes::BEARING_RETURN);
    }

    pub(super) fn cancel_transitions_inner(&mut self) {
        self.gesture.elastic_anchor = None;
        self.stop_tracks(|_, _| true);
    }

    pub(crate) fn cancel_transitions(&mut self) {
        self.cancel_transitions_inner();
        self.sync_motion_state();
    }

    pub(super) fn cancel_transitions_for_gesture_begin(&mut self, filter: Option<u64>) {
        let anchor = self.active_scalar_anchor(filter).or(self.gesture.elastic_anchor);
        let before = self.tracks.len();
        let (groups, physical, _) = self.reap_tracks(
            |t, ledger| filter.is_none_or(|id| ledger.group_transition_id(t.group) == Some(id)),
            |_, _| TransitionOutcome::Cancelled,
        );
        if self.tracks.len() != before {
            self.update_movement_flags();
            self.finish_groups(groups, physical);
        }
        self.gesture.elastic_anchor = anchor;
    }

    pub(crate) fn cancel_transitions_with_id(&mut self, transition_id: u64) -> bool {
        let stopped = self.stop_tracks(|t, ledger| ledger.group_transition_id(t.group) == Some(transition_id));
        if stopped {
            self.sync_motion_state();
        }
        stopped
    }

    pub(crate) fn close(&mut self) {
        self.gesture = super::GestureState::default();
        // Teardown closes command completions without emitting map events (no `CameraDidChange`).
        self.reported_motion = CameraMotionState::default();
        let (groups, _, _) = self.reap_tracks(|_, _| true, |_, _| TransitionOutcome::Closed);
        for group in groups {
            self.report_end(group.command, group.transition_id, group.end());
        }
        self.update_movement_flags();
    }

    pub(super) fn command(&mut self, start: impl FnOnce(&mut Self, Command)) -> CameraCommandId {
        let id = CameraCommandId(self.next_command);
        self.next_command += 1;
        start(self, Command { id: Some(id), ..Command::default() });
        self.sync_motion_state();
        id
    }

    pub(super) fn join_ends(&mut self, id: Option<CameraCommandId>, count: u32) {
        self.ledger.join_ends(id, count);
    }

    fn report_end(&mut self, command: Option<CameraCommandId>, transition_id: Option<u64>, end: TransitionEnd) {
        if let Some(ended) = self.ledger.resolve_end(command, transition_id, end) {
            self.emit(TransformEvent::CommandEnded(ended));
        }
    }

    pub(super) fn end_unstarted(
        &mut self,
        id: Option<CameraCommandId>,
        animation: &AnimationOptions,
        outcome: TransitionOutcome,
    ) {
        self.report_end(id, animation.transition_id, TransitionEnd { outcome, ..TransitionEnd::default() });
    }
}
