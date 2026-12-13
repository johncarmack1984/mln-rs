//! Unified camera motion scheduler and command ledger.
//!
//! Every animated camera motion — eases, flights, globe turns, velocity glides,
//! elastic springs, and target snaps — lives as a [`Track`] in one flat list,
//! owned by a [`CommandGroup`] in [`CommandLedger`]. Field replacement,
//! cancellation, movement reporting, elastic bounds, and command completion all
//! flow through this single scheduler.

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
use super::physics::{GlidePlan, GlideTurn, ScalarAxis, ScalarPhase, ScalarTrack};
use super::terrain::TerrainGround;
use super::{
    ALTITUDE, BEARING, CENTER, CameraCommandId, Command, CommandEnd, FOV, PADDING, PITCH, ROLL, Transform,
    TransformEvent, ZOOM, camera_fields,
};
use crate::camera::constraints::PanSpringPlan;
use crate::camera::transform_state::ElasticAxes;
use crate::camera::{
    AnimationOptions, BearingLimit, CameraOptions, CameraPlacement, CameraVelocity, Elevation, TransformState,
    TransitionEnd, TransitionOutcome, VerticalPerspectiveProjection,
};
use crate::geo::{EdgeInsets, ScreenCoordinate};
use crate::log_target;
use crate::map::events::{CameraChange, CameraChangeMode, CameraChangeSource};

// MARK: - Command ledger

/// Groups the tracks started by a single camera change (`CameraWillChange` /
/// `CameraDidChange`), such as one ease/flight or one multi-axis momentum
/// release.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct GroupId(u64);

/// Tracks completion, leftover velocity, and event emission for a live group
/// of tracks.
pub(super) struct CommandGroup {
    pub(super) id: GroupId,
    pub(super) command: Option<CameraCommandId>,
    pub(super) transition_id: Option<u64>,
    pub(super) change: CameraChange,
    pub(super) gesture: Option<GestureSerial>,
    pub(super) live: u32,
    pub(super) outcome: TransitionOutcome,
    pub(super) velocity: CameraVelocity,
}

impl CommandGroup {
    fn end(&self) -> TransitionEnd {
        TransitionEnd { outcome: self.outcome, velocity: self.velocity, generation: 0 }
    }
}

/// Joins the completion of a command that starts two separate changes (e.g. a
/// `CameraDelta` with both an offset and a scale/bearing/pitch ease).
struct CommandJoin {
    command: CameraCommandId,
    remaining: u32,
    outcome: TransitionOutcome,
}

/// Priority when combining outcomes across tracks of one command:
/// `Cancelled > Closed > Replaced > Completed`.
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
            velocity: CameraVelocity::default(),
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

    pub(super) fn finish_track(
        &mut self,
        id: GroupId,
        outcome: TransitionOutcome,
        velocity: CameraVelocity,
    ) -> Option<CommandGroup> {
        let index = self.groups.iter().position(|g| g.id == id)?;
        let group = &mut self.groups[index];
        group.outcome = merge_outcome(group.outcome, outcome);
        group.velocity.pan.x += velocity.pan.x;
        group.velocity.pan.y += velocity.pan.y;
        group.velocity.zoom += velocity.zoom;
        group.velocity.bearing += velocity.bearing;
        group.velocity.pitch += velocity.pitch;
        group.live = group.live.saturating_sub(1);
        if group.live == 0 { Some(self.groups.remove(index)) } else { None }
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
        if let Some(index) = self.joins.iter().position(|j| j.command == command) {
            let join = &mut self.joins[index];
            join.remaining = join.remaining.saturating_sub(1);
            join.outcome = merge_outcome(join.outcome, end.outcome);
            if join.remaining > 0 {
                return None;
            }
            end.outcome = join.outcome;
            self.joins.swap_remove(index);
        }
        Some(CommandEnd { command, transition_id, end })
    }
}

// MARK: - Unified track model

/// How a track interacts with camera limits on intermediate frames (`t < 1`).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum LimitSettle {
    #[default]
    None,
    /// Animated `set_bounds` tightening: takes exclusive ownership of active
    /// tracks and eases from the previous pose into the tightened limits.
    Limits,
    /// Interactive bearing-lock return ease: relaxes only bearing while
    /// coexisting with interactive zoom or momentum.
    BearingReturn,
    /// Interactive elastic rubber-band step or analytical spring-back.
    Elastic,
}

#[derive(Clone, Copy)]
pub(super) struct AnchorHold {
    pub(super) screen: ScreenCoordinate,
    pub(super) location: LatLng,
    pub(super) height: f64,
}

/// Path-only payload for time-eased commands (`ease_to`, `fly_to`, globe turns).
pub(super) struct PathTrack {
    pub(super) path: Path,
    pub(super) duration: Duration,
    pub(super) easing: Option<UnitBezier>,
    pub(super) anchor: Option<AnchorHold>,
    /// Fields claimed implicitly because a zoom change clamped orientation or
    /// dipped pitch along a flight arc.
    pub(super) implicit_zoom_fields: u16,
    pub(super) settle: LimitSettle,
}

pub(super) enum TrackKind {
    Path(Box<PathTrack>),
    PanGlide { glide: GlidePlan, applied: f64, total: ScreenCoordinate, turn: Option<GlideTurn> },
    PanSpring { plan: PanSpringPlan, start: Duration },
    Scalar(ScalarTrack),
}

/// One active motion track inside [`Transform`].
pub(super) struct Track {
    pub(super) group: GroupId,
    /// Owned property bits; replacement removes bits from this mask.
    pub(super) fields: u16,
    /// Replacing any coupled bit relinquishes the whole coupled group.
    pub(super) coupled_fields: u16,
    /// Properties classified as moving (intersected with `fields` for
    /// `is_camera_moving`).
    pub(super) moving_fields: u16,
    pub(super) source: CameraChangeSource,
    pub(super) start: Instant,
    /// Elapsed time of the latest frame that advanced this track, used to
    /// report leftover glide velocity on early stop.
    pub(super) last_elapsed: Duration,
    pub(super) kind: TrackKind,
    /// Set once a physics track lands or stops, so active-spring queries in
    /// the remainder of the same frame stop treating it as elastic before the
    /// frame reaps finished tracks.
    pub(super) finished: bool,
}

impl Track {
    fn as_path(&self) -> Option<&PathTrack> {
        if let TrackKind::Path(p) = &self.kind { Some(p) } else { None }
    }

    fn as_path_mut(&mut self) -> Option<&mut PathTrack> {
        if let TrackKind::Path(p) = &mut self.kind { Some(p) } else { None }
    }

    pub(super) fn settle(&self) -> LimitSettle {
        self.as_path().map_or(LimitSettle::None, |p| p.settle)
    }

    pub(super) fn is_path(&self) -> bool {
        self.as_path().is_some()
    }

    pub(super) fn is_command(&self) -> bool {
        self.source == CameraChangeSource::Command && self.is_path()
    }

    pub(super) fn is_pan_spring(&self) -> bool {
        !self.finished && matches!(self.kind, TrackKind::PanSpring { .. })
    }

    pub(super) fn is_scalar_spring(&self, axis: ScalarAxis) -> bool {
        !self.finished
            && matches!(self.kind, TrackKind::Scalar(ScalarTrack { axis: a, phase: ScalarPhase::Spring { .. }, .. }) if a == axis)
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

    pub(super) fn sample_path(&self, state: &TransformState, t: f64) -> Option<Keyframe> {
        self.as_path().map(|p| p.path.sample(state, t))
    }

    pub(super) fn end_center(&self, state: &TransformState, frame: &Keyframe, ground: &dyn Elevation) -> LatLng {
        let end = self.sample_path(state, 1.0).unwrap_or(*frame);
        match self.as_path().and_then(|p| p.anchor) {
            Some(hold) => {
                let mut camera = *frame;
                camera.compose(&end, self.fields);
                anchored_end(state, &camera, &hold.screen, &hold.location, hold.height, ground)
            }
            None => end.center.wrapped(),
        }
    }

    fn velocity(&self) -> CameraVelocity {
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
        let Some(p) = self.as_path() else {
            return 1.0;
        };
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

// MARK: - Keyframe and placement policy

/// A complete sample in camera units. Every property a track owns is
/// composed directly, so unchanged angles retain their exact radians.
#[derive(Clone, Copy)]
pub(super) struct Keyframe {
    pub(super) center: UnwrappedLatLng,
    pub(super) zoom: f64,
    /// Clockwise bearing in radians.
    pub(super) bearing: f64,
    pub(super) pitch: f64,
    pub(super) roll: f64,
    pub(super) fov: f64,
    pub(super) center_altitude: f64,
    pub(super) padding: Option<EdgeInsets>,
}

impl Keyframe {
    pub(super) fn of(view: &crate::camera::View) -> Self {
        Self {
            center: view.center_unwrapped(),
            zoom: view.zoom(),
            bearing: view.bearing_rad(),
            pitch: view.pitch(),
            roll: view.roll(),
            fov: view.fov(),
            center_altitude: view.center_altitude(),
            padding: Some(view.padding()),
        }
    }

    fn compose(&mut self, value: &Self, fields: u16) {
        if fields & CENTER != 0 {
            self.center = value.center;
        }
        if fields & ZOOM != 0 {
            self.zoom = value.zoom;
        }
        if fields & BEARING != 0 {
            self.bearing = value.bearing;
        }
        if fields & PITCH != 0 {
            self.pitch = value.pitch;
        }
        if fields & PADDING != 0 && value.padding.is_some() {
            self.padding = value.padding;
        }
        if fields & ALTITUDE != 0 {
            self.center_altitude = value.center_altitude;
        }
        if fields & ROLL != 0 {
            self.roll = value.roll;
        }
        if fields & FOV != 0 {
            self.fov = value.fov;
        }
    }

    fn placement(&self) -> CameraPlacement {
        CameraPlacement {
            padding: self.padding,
            fov: Some(self.fov),
            bearing: Some(self.bearing),
            roll: Some(self.roll),
            pitch: Some(self.pitch),
            center_altitude: Some(self.center_altitude),
            lat_lng_zoom: Some((self.center, self.zoom)),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct PlacePolicy {
    pub(super) settling_limits: bool,
    pub(super) elastic: ElasticAxes,
    pub(super) enforce_pitch: bool,
    pub(super) enforce_bearing: bool,
}

impl PlacePolicy {
    const STRICT: Self =
        Self { settling_limits: false, elastic: ElasticAxes::NONE, enforce_pitch: true, enforce_bearing: true };
}

fn place(state: &mut TransformState, mut sample: CameraPlacement, policy: PlacePolicy) {
    if policy.settling_limits {
        sample.pitch = sample.pitch.map(|p| {
            mln_style::math::clamp_f64(p, crate::camera::constants::PITCH_MIN, crate::camera::constants::PITCH_MAX)
        });
    }
    state.place_camera(sample, policy.elastic, policy.settling_limits);
    if !policy.settling_limits {
        state.clamp_orientation_now(policy.enforce_pitch, policy.enforce_bearing);
    }
}

fn anchored_end(
    state: &TransformState,
    camera: &Keyframe,
    anchor: &ScreenCoordinate,
    location: &LatLng,
    height: f64,
    ground: &dyn Elevation,
) -> LatLng {
    let mut state = state.clone();
    let sample = CameraPlacement { center_altitude: None, ..camera.placement() };
    place(&mut state, sample, PlacePolicy::STRICT);
    if state.view().is_globe() || !sees_plane(state.view(), anchor, height) {
        return state.view().center(WrapMode::Wrapped);
    }
    let _ = state.hold_location(location, anchor, height, ElasticAxes::NONE);
    let view = state.view();
    let center = view.center(WrapMode::Unwrapped);
    let on_ground = view.pixel_ray(anchor).and_then(|(near, far)| {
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
    pub(super) implicit_zoom_fields: u16,
    pub(super) settle: LimitSettle,
}

// MARK: - Transform unified scheduler

impl Transform {
    // MARK: Anchor resolution & frame placement

    pub(super) fn resolve_conditioned_anchor(
        &self,
        anchor: ScreenCoordinate,
        changes_zoom: bool,
        changes_bearing: bool,
        changes_pitch: bool,
    ) -> Option<(ScreenCoordinate, LatLng, f64)> {
        let mut height = self.anchor_height(&anchor, &anchor);
        let mut point = anchor;
        if self.state.view().is_globe() {
            if !changes_zoom && (changes_bearing || changes_pitch) {
                point = VerticalPerspectiveProjection::conditioned_pivot_anchor(
                    self.state.view(),
                    &point,
                    height,
                    changes_pitch,
                )?;
            }
        } else if changes_zoom && !changes_bearing && !changes_pitch {
            (point, height) = self.conditioned_zoom_anchor(&anchor, height)?;
        } else if changes_bearing || changes_pitch {
            if changes_zoom {
                (point, height) = self.conditioned_zoom_anchor(&anchor, height)?;
                if changes_pitch {
                    point = self.conditioned_flat_pivot_anchor(&point, height, changes_bearing, true)?;
                }
            } else {
                point = self.conditioned_flat_pivot_anchor(&anchor, height, changes_bearing, changes_pitch)?;
            }
        }
        if !self.state.view().has_lat_lng_at(&point, height) {
            return None;
        }
        match self.state.view().location_at_pixel(&point, height, WrapMode::Unwrapped) {
            Ok(lat_lng) => Some((point, lat_lng, height)),
            Err(e) => {
                tracing::error!(target: log_target::GENERAL, error = %e.message, "Ignoring an anchor that has no location");
                None
            }
        }
    }

    fn resolve_anchor(
        &self,
        camera: &CameraOptions,
        changes_zoom: bool,
        changes_bearing: bool,
        changes_pitch: bool,
    ) -> Option<AnchorHold> {
        let anchor = if camera.center.is_some() { None } else { camera.anchor }?;
        let (screen, location, height) =
            self.resolve_conditioned_anchor(anchor, changes_zoom, changes_bearing, changes_pitch)?;
        Some(AnchorHold { screen, location, height })
    }

    fn globe_anchor_zoom_start(&self, hold: AnchorHold) -> Option<(LatLng, f64)> {
        if !self.globe_on_screen() {
            return None;
        }
        let location =
            self.state.view().location_at_pixel(&hold.screen, hold.height, WrapMode::Unwrapped).unwrap_or_else(|e| {
                tracing::error!(
                    target: log_target::GENERAL,
                    error = %e.message,
                    "Zooming around the anchor's location at the start, as it has none now"
                );
                hold.location
            });
        Some((location, self.state.view().zoom()))
    }

    fn apply_anchor(
        &mut self,
        hold: AnchorHold,
        index: Option<usize>,
        globe_zoom_around: Option<(LatLng, f64)>,
        before_center: UnwrappedLatLng,
        elastic: ElasticAxes,
    ) {
        if let Some((location, zoom_before)) = globe_zoom_around
            && self.globe_on_screen()
            && !same_zoom(self.state.view().zoom(), zoom_before)
        {
            let zoom_delta = self.state.view().zoom() - zoom_before;
            let free_bearing = self.is_globe_trackball();
            VerticalPerspectiveProjection::zoom_around_point(
                &mut self.state,
                &hold.screen,
                &location,
                hold.height,
                zoom_delta,
                free_bearing,
                elastic,
            );
            if let Some(index) = index
                && zoom_delta < 0.0
                && let Ok(now_under) =
                    self.state.view().location_at_pixel(&hold.screen, hold.height, WrapMode::Unwrapped)
                && let Some(path) = self.tracks[index].as_path_mut()
                && let Some(anchor) = &mut path.anchor
            {
                anchor.location = now_under;
            }
            return;
        }
        if !self.view().is_globe() && !sees_plane(self.view(), &hold.screen, hold.height) {
            let zoom = self.view().zoom();
            self.state.set_position(&before_center, zoom, elastic);
            if let Some(index) = index {
                if let Some(path) = self.tracks[index].as_path_mut() {
                    path.anchor = None;
                }
                self.tracks[index].fields &= !CENTER;
            }
            return;
        }
        if let Err(e) = self.state.hold_location(&hold.location, &hold.screen, hold.height, elastic) {
            tracing::error!(target: log_target::GENERAL, error = %e.message, "Can't hold the anchor at its location");
        }
    }

    pub(super) fn apply_frame(
        &mut self,
        mut sample: CameraPlacement,
        policy: PlacePolicy,
        anchored: Option<(AnchorHold, Option<usize>)>,
    ) {
        let before = self.view().center_unwrapped();
        let globe = anchored.and_then(|(hold, _)| self.globe_anchor_zoom_start(hold));
        if let Some((center, zoom)) = &mut sample.lat_lng_zoom
            && let Some(projection) = &self.projection_for_zoom
        {
            self.state.project_focus(projection(*zoom), center);
        }
        place(&mut self.state, sample, policy);
        if let Some((hold, index)) = anchored {
            self.apply_anchor(hold, index, globe, before, policy.elastic);
            if !policy.settling_limits {
                self.state.clamp_orientation_now(policy.enforce_pitch, policy.enforce_bearing);
            }
        }
    }

    fn finish_placement(&mut self, lands: bool) {
        if lands {
            self.stand_on_ground();
        }
        self.keep_clear_of_ground();
    }

    fn active_track_anchor(&self) -> Option<(AnchorHold, Option<usize>)> {
        self.tracks.iter().enumerate().rev().find_map(|(index, track)| {
            let hold = track.as_path()?.anchor.filter(|_| track.fields & CENTER != 0)?;
            Some((hold, Some(index)))
        })
    }

    // MARK: Immediate & animated path submission

    /// Applies an immediate (zero-duration) camera command without allocating
    /// a `Track` or `CommandGroup`.
    pub(super) fn apply_immediate(
        &mut self,
        cmd: Command,
        camera: &CameraOptions,
        animation: &AnimationOptions,
        target: &Keyframe,
        settle: LimitSettle,
    ) {
        let mut fields = camera_fields(camera);
        if self.clamped() {
            fields &= !ALTITUDE;
        }
        let changes_zoom = fields & ZOOM != 0 && !same_zoom(target.zoom, self.state.view().zoom());
        let changes_bearing = fields & BEARING != 0 && (target.bearing - self.state.view().bearing_rad()).abs() > 1e-12;
        let changes_pitch = fields & PITCH != 0 && (target.pitch - self.state.view().pitch()).abs() > 1e-12;
        let raw_anchor = if camera.center.is_some() { None } else { camera.anchor };
        let (own_anchor, split_pivot) = if let Some(raw) = raw_anchor
            && changes_zoom
            && (changes_bearing || changes_pitch)
        {
            let zoom_anchor = self.resolve_conditioned_anchor(raw, true, false, false);
            let pivot_anchor = self.resolve_conditioned_anchor(raw, false, changes_bearing, changes_pitch);
            let hold = zoom_anchor.map(|(screen, location, height)| AnchorHold { screen, location, height });
            if zoom_anchor == pivot_anchor { (hold, None) } else { (hold, Some(raw)) }
        } else {
            (self.resolve_anchor(camera, changes_zoom, changes_bearing, changes_pitch), None)
        };
        if own_anchor.is_some() || split_pivot.is_some() {
            fields |= CENTER;
        }

        if !self.tracks.is_empty() {
            let (groups, interrupted) = self.release_fields(fields);
            self.update_movement_flags();
            self.finish_groups(groups, interrupted, true);
        }

        if fields != 0 {
            self.begin_placement();
        }
        let change = CameraChange { mode: CameraChangeMode::Immediate, source: cmd.source, parts: cmd.parts };
        self.emit(TransformEvent::CameraWillChange(change));

        let anchored = own_anchor
            .map(|hold| (hold, None))
            .or_else(|| if raw_anchor.is_some() { None } else { self.active_track_anchor() });

        let mut frame = Keyframe::of(self.view());
        frame.compose(target, fields);
        let mut lands = false;
        if self.terrain.is_some() {
            self.last_frame = Some(self.now());
            if let Some(TerrainGround { elevation: Some(ground), clamped: true }) = &self.terrain
                && !self.gesture_holds_altitude()
                && cmd.source == CameraChangeSource::Command
            {
                let end = match own_anchor {
                    Some(hold) => {
                        anchored_end(&self.state, &frame, &hold.screen, &hold.location, hold.height, &**ground)
                    }
                    None => frame.center.wrapped(),
                };
                if let Some(altitude) = ground.ground_at(end) {
                    frame.center_altitude = altitude;
                    lands = true;
                }
            }
        }

        let elastic_settle = settle == LimitSettle::Elastic;
        let interactive = cmd.source != CameraChangeSource::Command;
        let elastic = ElasticAxes {
            zoom: (elastic_settle && self.state.limits().elasticity.zoom.is_enabled() && fields & ZOOM != 0)
                || (interactive && self.is_elastic_zoom_active()),
            pan: (elastic_settle && self.state.limits().elasticity.pan.is_enabled() && camera.center.is_some())
                || (interactive && self.is_elastic_pan_active()),
        };
        let policy = PlacePolicy {
            settling_limits: false,
            elastic,
            enforce_pitch: !(elastic_settle && (fields & PITCH != 0 || self.is_elastic_pitch_active())),
            enforce_bearing: !elastic_settle && cmd.source == CameraChangeSource::Command,
        };
        let mut sample = frame.placement();
        if let Some(raw) = split_pivot {
            let pivot =
                CameraPlacement { bearing: sample.bearing.take(), pitch: sample.pitch.take(), ..Default::default() };
            self.apply_frame(sample, PlacePolicy { enforce_pitch: false, enforce_bearing: false, ..policy }, anchored);
            let anchor = self
                .resolve_conditioned_anchor(raw, false, changes_bearing, changes_pitch)
                .map(|(screen, location, height)| (AnchorHold { screen, location, height }, None));
            self.apply_frame(pivot, policy, anchor);
        } else {
            self.apply_frame(sample, policy, anchored);
        }
        self.finish_placement(lands);
        self.come_to_rest();
        self.sync_projection();

        self.report_end(
            cmd.id,
            animation.transition_id,
            TransitionEnd { outcome: TransitionOutcome::Completed, velocity: CameraVelocity::default(), generation: 0 },
        );
        self.emit(TransformEvent::CameraDidChange(change));
    }

    /// Starts one animated (or terrain-synced zero-duration) path track.
    pub(super) fn start_path(
        &mut self,
        cmd: Command,
        camera: &CameraOptions,
        animation: &AnimationOptions,
        path: Path,
        spec: PathSpec,
    ) {
        let PathSpec { start, duration, flight, implicit_zoom_fields, settle } = spec;
        let mut fields = camera_fields(camera);
        if self.clamped() {
            fields &= !ALTITUDE;
        }
        let mut coupled_fields = if flight { CENTER | ZOOM } else { 0 };
        fields |= coupled_fields;

        let target = path.sample(&self.state, 1.0);
        let changes_zoom = !same_zoom(target.zoom, self.view().zoom());
        let changes_bearing = fields & BEARING != 0 && (target.bearing - self.view().bearing_rad()).abs() > 1e-12;
        let changes_pitch = fields & PITCH != 0 && (target.pitch - self.view().pitch()).abs() > 1e-12;
        let anchor = self.resolve_anchor(camera, changes_zoom, changes_bearing, changes_pitch);
        if anchor.is_some() {
            fields |= CENTER;
            coupled_fields = fields;
        }

        let moving_fields =
            (if flight || anchor.is_some() || camera.center != Some(self.view().center(WrapMode::Unwrapped)) {
                CENTER
            } else {
                0
            }) | (if flight || target.zoom != self.view().zoom() { ZOOM } else { 0 })
                | (if target.bearing == self.view().bearing_rad() { 0 } else { BEARING });

        let start = start.unwrap_or_else(|| self.now());
        let duration = if fields != 0 { duration } else { Duration::ZERO };
        let mode = if duration == Duration::ZERO { CameraChangeMode::Immediate } else { CameraChangeMode::Animated };
        let change = CameraChange { mode, source: cmd.source, parts: cmd.parts };
        let track_settle =
            if duration > Duration::ZERO || settle == LimitSettle::Elastic { settle } else { LimitSettle::None };

        let (finished_groups, interrupted) = if track_settle == LimitSettle::Limits {
            self.extract_tracks(|_| true, TransitionOutcome::Cancelled, true)
        } else {
            self.release_fields(fields)
        };

        let group = self.ledger.open_group(cmd.id, animation.transition_id, change, None, 1);
        self.tracks.push(Track {
            group,
            fields,
            coupled_fields,
            moving_fields,
            source: cmd.source,
            start,
            last_elapsed: Duration::ZERO,
            kind: TrackKind::Path(Box::new(PathTrack {
                path,
                duration,
                easing: animation.easing,
                anchor,
                implicit_zoom_fields,
                settle: track_settle,
            })),
            finished: false,
        });
        self.update_movement_flags();
        self.finish_groups(finished_groups, interrupted, true);

        self.emit(TransformEvent::CameraWillChange(change));

        if duration == Duration::ZERO {
            let index = self.tracks.len() - 1;
            self.begin_placement();
            self.apply_path_tracks(Some(index), Some(start));
            let track = self.tracks.remove(index);
            let done = self.ledger.finish_track(track.group, TransitionOutcome::Completed, CameraVelocity::default());
            self.update_movement_flags();
            self.sync_projection();
            if let Some(group) = done {
                self.finish_groups(vec![group], false, true);
            }
        }
    }

    // MARK: Unified frame update loop

    /// Advances every running track (paths, glides, springs, snaps) to `now`
    /// and finishes the ones that have run out; `None` finishes all tracks.
    pub(crate) fn update_transitions(&mut self, now: Option<Instant>) {
        if self.tracks.is_empty() {
            self.sync_projection();
            return;
        }

        self.begin_placement();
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

        let (completed_groups, _) =
            self.extract_tracks(|t| t.has_run_out(now) || t.fields == 0, TransitionOutcome::Completed, false);
        self.update_movement_flags();
        // Sync projection before emitting `CameraIsChanging`/`CameraDidChange`
        // so observers see the projection matching the landed zoom.
        self.sync_projection();
        if !self.tracks.is_empty() {
            self.emit(TransformEvent::CameraIsChanging);
        }

        self.finish_groups(completed_groups, false, true);
        self.sync_projection();
        if ran_interactive {
            self.update_bearing_lock_at(now);
        }
    }

    fn apply_path_tracks(&mut self, only: Option<usize>, now: Option<Instant>) {
        let current = Keyframe::of(self.view());
        let mut camera = current;

        let active = match only {
            Some(index) => &self.tracks[index..=index],
            None => &self.tracks[..],
        };
        for track in active {
            if let Some(sample) = track.sample_path(&self.state, track.eased_progress(now)) {
                camera.compose(&sample, track.fields);
            }
        }
        let settling_limits = active.iter().any(|t| t.settle() == LimitSettle::Limits && !t.has_run_out(now));
        let elastic_step =
            |field: u16| active.iter().any(|t| t.settle() == LimitSettle::Elastic && t.fields & field != 0);
        let elastic = ElasticAxes {
            zoom: elastic_step(ZOOM) || self.is_elastic_zoom_active(),
            pan: elastic_step(CENTER) || self.is_elastic_pan_active(),
        };
        let elastic_pitch = elastic_step(PITCH) || self.is_elastic_pitch_active();
        let elastic_bearing = elastic_step(BEARING) || self.is_elastic_bearing_active();
        let interactive_bearing_crossing = !self.bearing_locked
            && matches!(self.state.limits().bearing, BearingLimit::LockedBelow { .. })
            && active.iter().any(|t| t.source != CameraChangeSource::Command)
            && !active.iter().any(|t| t.source == CameraChangeSource::Command && t.fields & BEARING != 0);
        let settling_bearing =
            active.iter().any(|t| t.settle() != LimitSettle::None && t.fields & BEARING != 0 && !t.has_run_out(now))
                || interactive_bearing_crossing
                || elastic_bearing;
        let lands = self.ease_altitude(&mut camera, now);

        let anchored = self.active_track_anchor().or_else(|| {
            let raw_anchor = self.active_scalar_anchor()?;
            let (screen, location, height) = self.resolve_conditioned_anchor(
                raw_anchor,
                camera.zoom != current.zoom,
                camera.bearing != current.bearing,
                camera.pitch != current.pitch,
            )?;
            Some((AnchorHold { screen, location, height }, None))
        });

        self.apply_frame(
            camera.placement(),
            PlacePolicy {
                settling_limits,
                elastic,
                enforce_pitch: !settling_limits && !elastic_pitch,
                enforce_bearing: !settling_limits && !settling_bearing,
            },
            anchored,
        );
        self.finish_placement(lands);
    }

    // MARK: Lifecycle, replacement, cancellation, queries

    pub(super) fn update_movement_flags(&mut self) {
        self.moving = self.tracks.iter().fold(0, |moving, t| moving | (t.fields & t.moving_fields));
    }

    pub(super) fn finish_groups(&mut self, groups: Vec<CommandGroup>, interrupted_settle: bool, clamp_elastic: bool) {
        if interrupted_settle
            && !self.tracks.iter().any(|t| t.settle() != LimitSettle::None)
            && !self.has_elastic_spring()
        {
            self.state.clamp_to_limits();
            self.sync_projection();
            self.sync_bearing_lock();
        }
        if clamp_elastic && !self.has_elastic_spring() && !self.gesture.is_active() {
            self.elastic_anchor = None;
        }
        for group in &groups {
            self.end_gesture_momentum(group.gesture);
        }
        if !groups.is_empty() {
            self.come_to_rest();
        }
        for group in groups {
            self.report_end(group.command, group.transition_id, group.end());
            self.emit(TransformEvent::CameraDidChange(group.change));
        }
    }

    pub(super) fn release_fields(&mut self, fields: u16) -> (Vec<CommandGroup>, bool) {
        for active in &mut self.tracks {
            let mut replaced = fields;
            let coupled = active.coupled_fields & active.fields;
            if coupled & replaced != 0 {
                replaced |= coupled;
            }
            if replaced & ZOOM != 0
                && let Some(p) = active.as_path()
            {
                replaced |= p.implicit_zoom_fields;
            }
            active.fields &= !replaced;
        }
        let removed: Vec<_> = self.tracks.extract_if(.., |t| t.fields == 0).collect();
        let mut interrupted = false;
        let mut groups = Vec::new();
        for track in removed {
            interrupted |=
                matches!(track.settle(), LimitSettle::Limits | LimitSettle::BearingReturn) || track.is_spring();
            let outcome = if track.is_idle_pending_snap() && self.ledger.group_live(track.group) > 1 {
                TransitionOutcome::Completed
            } else {
                TransitionOutcome::Replaced
            };
            if let Some(group) = self.ledger.finish_track(track.group, outcome, CameraVelocity::default()) {
                groups.push(group);
            }
        }
        (groups, interrupted)
    }

    fn extract_tracks(
        &mut self,
        mut pred: impl FnMut(&Track) -> bool,
        outcome: TransitionOutcome,
        clamp_elastic: bool,
    ) -> (Vec<CommandGroup>, bool) {
        let removed: Vec<_> = self.tracks.extract_if(.., |t| pred(t)).collect();
        let report_vel = matches!(outcome, TransitionOutcome::Cancelled | TransitionOutcome::Closed);
        let mut interrupted = false;
        let mut groups = Vec::new();
        for track in removed {
            if matches!(track.settle(), LimitSettle::Limits | LimitSettle::BearingReturn)
                || (clamp_elastic && track.is_spring())
            {
                interrupted = true;
            }
            let vel = if report_vel { track.velocity() } else { CameraVelocity::default() };
            if let Some(group) = self.ledger.finish_track(track.group, outcome, vel) {
                groups.push(group);
            }
        }
        (groups, interrupted)
    }

    fn stop_tracks(&mut self, pred: impl FnMut(&Track) -> bool, clamp_elastic: bool) -> bool {
        let before = self.tracks.len();
        let (groups, interrupted) = self.extract_tracks(pred, TransitionOutcome::Cancelled, clamp_elastic);
        if self.tracks.len() == before {
            return false;
        }
        self.update_movement_flags();
        self.finish_groups(groups, interrupted, clamp_elastic);
        true
    }

    fn active_scalar_anchor(&self) -> Option<ScreenCoordinate> {
        if self.tracks.iter().any(|t| matches!(t.kind, TrackKind::PanGlide { .. } | TrackKind::PanSpring { .. })) {
            return None;
        }
        self.tracks.iter().rev().find_map(|t| if let TrackKind::Scalar(s) = t.kind { s.anchor } else { None })
    }

    fn path_end(&self, field: u16) -> Option<Keyframe> {
        self.tracks.iter().rev().find(|t| t.fields & field != 0)?.sample_path(&self.state, 1.0)
    }

    #[must_use]
    pub(super) fn is_settling_limits(&self) -> bool {
        self.tracks.iter().any(|t| t.settle() == LimitSettle::Limits)
    }

    #[must_use]
    pub(super) fn has_bearing_return_transition(&self) -> bool {
        self.tracks.iter().any(|t| t.settle() == LimitSettle::BearingReturn)
    }

    #[must_use]
    pub(crate) fn in_transition(&self) -> bool {
        !self.tracks.is_empty()
    }

    #[must_use]
    pub(super) fn is_easing_bearing_to(&self, target_bearing: f64) -> bool {
        self.tracks.iter().any(|track| {
            track.fields & BEARING != 0
                && track
                    .sample_path(&self.state, 1.0)
                    .is_some_and(|frame| mln_style::math::wrap(frame.bearing - target_bearing, -PI, PI).abs() <= 1e-6)
        })
    }

    #[must_use]
    pub(crate) fn end_padding(&self) -> EdgeInsets {
        self.tracks
            .iter()
            .find(|t| t.fields & PADDING != 0)
            .and_then(|t| t.sample_path(&self.state, 1.0)?.padding)
            .unwrap_or_else(|| self.state.view().padding())
    }

    #[must_use]
    pub(super) fn end_zoom(&self) -> f64 {
        self.path_end(ZOOM).map_or_else(|| self.state.view().zoom(), |k| k.zoom)
    }

    #[must_use]
    pub(super) fn end_center(&self) -> LatLng {
        self.path_end(CENTER).map_or_else(|| self.state.view().center(WrapMode::Unwrapped), |k| k.center.unwrapped())
    }

    #[must_use]
    pub(crate) fn center_stops_padding(&self) -> bool {
        self.tracks.iter().any(|t| {
            let coupled = t.coupled_fields & t.fields;
            coupled & (CENTER | PADDING) == CENTER | PADDING
        })
    }

    /// Stops active elastic springs while leaving concurrent non-spring glides
    /// and snaps intact; only marks a group `Cancelled` when removing its last
    /// live track so surviving glides still report `Completed`.
    pub(super) fn cancel_elastic_transitions(&mut self) {
        self.elastic_anchor = None;
        let removed: Vec<_> = self.tracks.extract_if(.., |t| t.is_spring()).collect();
        if removed.is_empty() {
            return;
        }
        let mut groups = Vec::new();
        for track in removed {
            let outcome = if self.ledger.group_live(track.group) <= 1 {
                TransitionOutcome::Cancelled
            } else {
                TransitionOutcome::Completed
            };
            if let Some(group) = self.ledger.finish_track(track.group, outcome, CameraVelocity::default()) {
                groups.push(group);
            }
        }
        self.update_movement_flags();
        self.finish_groups(groups, false, false);
    }

    pub(super) fn cancel_bearing_return(&mut self) {
        self.stop_tracks(|t| t.settle() == LimitSettle::BearingReturn, true);
    }

    pub(crate) fn cancel_transitions(&mut self) {
        self.elastic_anchor = None;
        self.stop_tracks(|_| true, true);
    }

    pub(super) fn cancel_transitions_for_gesture_begin(&mut self) {
        if let Some(anchor) = self.active_scalar_anchor() {
            self.elastic_anchor = Some(anchor);
        }
        self.stop_tracks(|_| true, false);
    }

    pub(crate) fn cancel_transitions_with_id(&mut self, transition_id: u64) -> bool {
        let matching: Vec<GroupId> = self
            .tracks
            .iter()
            .filter(|t| self.ledger.group_transition_id(t.group) == Some(transition_id))
            .map(|t| t.group)
            .collect();
        if matching.is_empty() {
            return false;
        }
        self.stop_tracks(|t| matching.contains(&t.group), true)
    }

    pub(crate) fn close(&mut self) {
        let (groups, _) = self.extract_tracks(|_| true, TransitionOutcome::Closed, false);
        for group in groups {
            self.report_end(group.command, group.transition_id, group.end());
        }
        self.update_movement_flags();
    }

    pub(super) fn command(&mut self, start: impl FnOnce(&mut Self, Command)) -> CameraCommandId {
        let id = CameraCommandId(self.next_command);
        self.next_command += 1;
        start(self, Command { id: Some(id), ..Command::default() });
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
