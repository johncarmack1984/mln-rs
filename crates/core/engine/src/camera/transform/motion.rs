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
use super::terrain::TerrainGround;
use super::{
    ALTITUDE, BEARING, CENTER, CameraCommandId, Command, CommandEnd, FOV, PADDING, PITCH, ROLL, Transform,
    TransformEvent, ZOOM, camera_fields,
};
use crate::camera::constraints::PanSpringPlan;
use crate::camera::transform_state::{AxisRegimes, BearingLatch, Regime};
use crate::camera::{
    AnimationOptions, CameraOptions, CameraPlacement, CameraVelocity, Elevation, TransformState, TransitionEnd,
    TransitionOutcome, VerticalPerspectiveProjection,
};
use crate::geo::{EdgeInsets, ScreenCoordinate};
use crate::log_target;
use crate::map::events::{CameraChange, CameraChangeMode, CameraChangeSource};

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
    pub(super) velocity: CameraVelocity,
}

impl CommandGroup {
    fn end(&self) -> TransitionEnd {
        TransitionEnd { outcome: self.outcome, velocity: self.velocity, generation: 0 }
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
        vel: CameraVelocity,
    ) -> Option<CommandGroup> {
        let idx = self.groups.iter().position(|g| g.id == id)?;
        let g = &mut self.groups[idx];
        g.outcome = merge_outcome(g.outcome, outcome);
        g.velocity.pan.x += vel.pan.x;
        g.velocity.pan.y += vel.pan.y;
        g.velocity.zoom += vel.zoom;
        g.velocity.bearing += vel.bearing;
        g.velocity.pitch += vel.pitch;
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

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum LimitSettle {
    #[default]
    None,
    Limits,
    BearingReturn,
    Elastic,
}

#[derive(Clone, Copy)]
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
    pub(super) implicit_zoom_fields: u16,
    pub(super) settle: LimitSettle,
}

pub(super) enum TrackKind {
    Path(Box<PathTrack>),
    PanGlide { glide: GlidePlan, applied: f64, total: ScreenCoordinate, turn: Option<GlideTurn> },
    PanSpring { plan: PanSpringPlan, start: Duration },
    Scalar(ScalarTrack),
}

pub(super) struct Track {
    pub(super) group: GroupId,
    pub(super) fields: u16,
    pub(super) coupled_fields: u16,
    pub(super) moving_fields: u16,
    pub(super) source: CameraChangeSource,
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

    pub(super) fn settle(&self) -> LimitSettle {
        self.as_path().map_or(LimitSettle::None, |p| p.settle)
    }

    pub(super) fn is_path(&self) -> bool {
        self.as_path().is_some()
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
    pub(super) zoom: f64,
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

fn anchored_end(
    state: &TransformState,
    camera: &Keyframe,
    anchor: &ScreenCoordinate,
    location: &LatLng,
    height: f64,
    ground: &dyn Elevation,
) -> LatLng {
    let mut state = state.clone();
    state.place_camera(CameraPlacement { center_altitude: None, ..camera.placement() }, AxisRegimes::RESTING, None);
    if state.view().is_globe() || !sees_plane(state.view(), anchor, height) {
        return state.view().center(WrapMode::Wrapped);
    }
    let _ = state.hold_location(location, anchor, height, AxisRegimes::RESTING);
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

// MARK: - Transform scheduler

fn elastic_fields(fields: u16, e: crate::camera::CameraElasticity) -> AxisRegimes {
    let reg = |on: bool| if on { Regime::Elastic } else { Regime::Resting };
    AxisRegimes {
        pan: reg(fields & CENTER != 0 && e.pan.is_enabled()),
        zoom: reg(fields & ZOOM != 0 && e.zoom.is_enabled()),
        pitch: reg(fields & PITCH != 0 && e.pitch.is_enabled()),
        bearing: reg(fields & BEARING != 0 && e.bearing.is_enabled()),
    }
}

impl Transform {
    pub(super) fn command_regimes(&self, source: CameraChangeSource, settle: LimitSettle, fields: u16) -> AxisRegimes {
        let base = if source == CameraChangeSource::Command { AxisRegimes::RESTING } else { self.regimes() };
        if settle == LimitSettle::Elastic {
            base.merge(elastic_fields(fields, self.state.limits().elasticity))
        } else {
            base
        }
    }

    pub(super) fn resolve_conditioned_anchor(
        &self,
        anchor: ScreenCoordinate,
        changes_zoom: bool,
        changes_bearing: bool,
        changes_pitch: bool,
    ) -> Option<(ScreenCoordinate, LatLng, f64)> {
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
        self.view().location_at_pixel(&point, height, WrapMode::Unwrapped).map(|ll| (point, ll, height)).map_err(|e| {
            tracing::error!(target: log_target::GENERAL, error = %e.message, "Ignoring an anchor that has no location");
        }).ok()
    }

    fn resolve_anchor(&self, camera: &CameraOptions, dz: bool, db: bool, dp: bool) -> Option<AnchorHold> {
        let anchor = camera.center.is_none().then_some(camera.anchor).flatten()?;
        let (screen, location, height) = self.resolve_conditioned_anchor(anchor, dz, db, dp)?;
        Some(AnchorHold { screen, location, height })
    }

    fn apply_anchor(
        &mut self,
        hold: AnchorHold,
        index: Option<usize>,
        globe_zoom_around: Option<(LatLng, f64)>,
        before_center: UnwrappedLatLng,
        regimes: AxisRegimes,
    ) {
        if let Some((location, zoom_before)) = globe_zoom_around
            && self.globe_on_screen()
            && !same_zoom(self.view().zoom(), zoom_before)
        {
            let zoom_delta = self.view().zoom() - zoom_before;
            let trackball = self.is_globe_trackball();
            VerticalPerspectiveProjection::zoom_around_point(
                &mut self.state,
                &hold.screen,
                &location,
                hold.height,
                zoom_delta,
                trackball,
                regimes,
            );
            if let Some(index) = index
                && zoom_delta < 0.0
                && let Ok(now_under) = self.view().location_at_pixel(&hold.screen, hold.height, WrapMode::Unwrapped)
                && let Some(anchor) = self.tracks[index].as_path_mut().and_then(|p| p.anchor.as_mut())
            {
                anchor.location = now_under;
            }
            return;
        }
        if !self.view().is_globe() && !sees_plane(self.view(), &hold.screen, hold.height) {
            self.state.set_position(&before_center, self.view().zoom(), regimes);
            if let Some(index) = index {
                if let Some(path) = self.tracks[index].as_path_mut() {
                    path.anchor = None;
                }
                self.tracks[index].fields &= !CENTER;
            }
            return;
        }
        if let Err(e) = self.state.hold_location(&hold.location, &hold.screen, hold.height, regimes) {
            tracing::error!(target: log_target::GENERAL, error = %e.message, "Can't hold the anchor at its location");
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

    pub(super) fn apply_frame(
        &mut self,
        mut sample: CameraPlacement,
        regimes: AxisRegimes,
        latch: Option<BearingLatch>,
        mut anchored: Option<(AnchorHold, Option<usize>)>,
    ) {
        let mut before = self.view().center_unwrapped();
        let globe = anchored.and_then(|(hold, _)| {
            self.globe_on_screen().then(|| {
                let loc = self.view().location_at_pixel(&hold.screen, hold.height, WrapMode::Unwrapped).unwrap_or_else(|e| {
                    tracing::error!(target: log_target::GENERAL, error = %e.message, "Zooming around the anchor's location at the start, as it has none now");
                    hold.location
                });
                (loc, self.view().zoom())
            })
        });
        if let Some((center, zoom)) = &mut sample.lat_lng_zoom
            && let Some(projection) = &self.projection_for_zoom
        {
            let (_, shift) = self.state.project_focus(projection(*zoom), center);
            if shift != 0.0 {
                before = UnwrappedLatLng::saturating(before.latitude(), before.longitude() + shift);
                self.shift_tracks_longitude(shift);
                if let Some((hold, _)) = &mut anchored {
                    hold.location = LatLng::saturating(
                        hold.location.latitude(),
                        hold.location.longitude() + shift,
                        WrapMode::Unwrapped,
                    );
                }
            }
        }
        self.state.place_camera(sample, regimes, latch);
        if let Some((hold, index)) = anchored {
            self.apply_anchor(hold, index, globe, before, regimes);
            self.state.clamp_orientation(regimes, latch);
        }
    }

    fn finish_placement(&mut self, lands: bool) {
        if lands {
            self.stand_on_ground();
        }
        self.keep_clear_of_ground();
    }

    fn active_track_anchor(&self) -> Option<(AnchorHold, Option<usize>)> {
        self.tracks
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, t)| t.as_path()?.anchor.filter(|_| t.fields & CENTER != 0).map(|hold| (hold, Some(idx))))
    }

    /// The location under each pixel that a running change holds, with its
    /// height: an anchored command's, an anchored glide's, and a rubber
    /// band's, in the order [`move_held_pixels`](Self::move_held_pixels)
    /// visits them. `None` for a pixel that shows no location.
    pub(super) fn held_locations(&self) -> Vec<Option<(LatLng, f64)>> {
        let under = |pixel: &ScreenCoordinate| {
            let height = self.anchor_height(pixel, pixel);
            self.view().location_at_pixel(pixel, height, WrapMode::Unwrapped).ok().map(|location| (location, height))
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
                .map(|(location, height)| view.pixel_at(&location, height))
                .filter(|p| p.x.is_finite() && p.y.is_finite());
            *pixel = moved.unwrap_or(ScreenCoordinate::new(pixel.x + shift.x, pixel.y + shift.y));
        }
    }

    fn orientation_changes(&self, fields: u16, target: &Keyframe, check_zoom_field: bool) -> (bool, bool, bool) {
        let dz = (!check_zoom_field || fields & ZOOM != 0) && !same_zoom(target.zoom, self.view().zoom());
        let db = fields & BEARING != 0 && (target.bearing - self.view().bearing_rad()).abs() > 1e-12;
        let dp = fields & PITCH != 0 && (target.pitch - self.view().pitch()).abs() > 1e-12;
        (dz, db, dp)
    }

    // MARK: Immediate & animated path submission

    pub(super) fn apply_immediate(
        &mut self,
        cmd: Command,
        camera: &CameraOptions,
        animation: &AnimationOptions,
        target: &Keyframe,
        settle: LimitSettle,
    ) {
        let mut fields = camera_fields(camera) & if self.clamped() { !ALTITUDE } else { u16::MAX };
        let (dz, db, dp) = self.orientation_changes(fields, target, true);
        let raw_anchor = camera.center.is_none().then_some(camera.anchor).flatten();
        let (own_anchor, split_pivot) = if let Some(raw) = raw_anchor
            && dz
            && (db || dp)
        {
            let za = self.resolve_conditioned_anchor(raw, true, false, false);
            let pa = self.resolve_conditioned_anchor(raw, false, db, dp);
            let hold = za.map(|(screen, location, height)| AnchorHold { screen, location, height });
            if za == pa { (hold, None) } else { (hold, Some(raw)) }
        } else {
            (self.resolve_anchor(camera, dz, db, dp), None)
        };
        if own_anchor.is_some() || split_pivot.is_some() {
            fields |= CENTER;
        }
        if !self.tracks.is_empty() {
            let (groups, interrupted) = self.release_fields(fields);
            self.update_movement_flags();
            self.finish_groups(groups, interrupted);
        }
        if fields != 0 {
            self.begin_placement();
        }
        let change = CameraChange { mode: CameraChangeMode::Immediate, source: cmd.source, parts: cmd.parts };
        self.emit(TransformEvent::CameraWillChange(change));

        let anchored = own_anchor
            .map(|h| (h, None))
            .or_else(|| raw_anchor.is_none().then(|| self.active_track_anchor()).flatten());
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
                if let Some(alt) = ground.ground_at(end) {
                    frame.center_altitude = alt;
                    lands = true;
                }
            }
        }

        let mut regimes = self.command_regimes(cmd.source, settle, camera_fields(camera));
        if cmd.source != CameraChangeSource::Command {
            regimes.bearing = Regime::Elastic;
        }
        let mut sample = frame.placement();
        if let Some(raw) = split_pivot {
            let pivot =
                CameraPlacement { bearing: sample.bearing.take(), pitch: sample.pitch.take(), ..Default::default() };
            self.apply_frame(
                sample,
                AxisRegimes { pitch: Regime::Elastic, bearing: Regime::Elastic, ..regimes },
                None,
                anchored,
            );
            let anchor = self
                .resolve_conditioned_anchor(raw, false, db, dp)
                .map(|(screen, location, height)| (AnchorHold { screen, location, height }, None));
            self.apply_frame(pivot, regimes, None, anchor);
        } else {
            self.apply_frame(sample, regimes, None, anchored);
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

    pub(super) fn start_path(
        &mut self,
        cmd: Command,
        camera: &CameraOptions,
        animation: &AnimationOptions,
        path: Path,
        spec: PathSpec,
    ) {
        let PathSpec { start, duration, flight, implicit_zoom_fields, settle } = spec;
        let mut fields = camera_fields(camera) & if self.clamped() { !ALTITUDE } else { u16::MAX };
        let mut coupled_fields = if flight { CENTER | ZOOM } else { 0 };
        fields |= coupled_fields;

        let target = path.sample(&self.state, 1.0);
        let (dz, db, dp) = self.orientation_changes(fields, &target, false);
        let anchor = self.resolve_anchor(camera, dz, db, dp);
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
        let change = CameraChange {
            mode: if duration.is_zero() { CameraChangeMode::Immediate } else { CameraChangeMode::Animated },
            source: cmd.source,
            parts: cmd.parts,
        };
        let track_settle =
            if !duration.is_zero() || settle == LimitSettle::Elastic { settle } else { LimitSettle::None };

        let (finished_groups, interrupted) = if track_settle == LimitSettle::Limits {
            let (groups, settle, spring) = self.reap_tracks(|_, _| true, |_, _| TransitionOutcome::Cancelled, true);
            (groups, settle || spring)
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
        self.finish_groups(finished_groups, interrupted);
        self.emit(TransformEvent::CameraWillChange(change));

        if duration.is_zero() {
            let index = self.tracks.len() - 1;
            self.begin_placement();
            self.apply_path_tracks(Some(index), Some(start));
            let track = self.tracks.remove(index);
            let done = self.ledger.finish_track(track.group, TransitionOutcome::Completed, CameraVelocity::default());
            self.update_movement_flags();
            self.sync_projection();
            if let Some(group) = done {
                self.finish_groups(vec![group], false);
            }
        }
    }

    // MARK: Frame update loop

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
        let (completed, _, _) =
            self.reap_tracks(|t, _| t.has_run_out(now) || t.fields == 0, |_, _| TransitionOutcome::Completed, false);
        self.update_movement_flags();
        if !self.tracks.is_empty() {
            self.emit(TransformEvent::CameraIsChanging);
        }
        self.finish_groups(completed, false);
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
        let regimes = if active.iter().any(|t| t.settle() == LimitSettle::Limits && !t.has_run_out(now)) {
            AxisRegimes::EXEMPT
        } else {
            let elastic_mask =
                active.iter().filter(|t| t.settle() == LimitSettle::Elastic).fold(0u16, |m, t| m | t.fields);
            let mut r = self.elastic_regimes().merge(elastic_fields(elastic_mask, self.state.limits().elasticity));
            if active.iter().any(|t| t.settle() != LimitSettle::None && t.fields & BEARING != 0 && !t.has_run_out(now))
            {
                r.bearing = Regime::Exempt;
            }
            r
        };
        let command_bearing = active.iter().all(|t| t.source == CameraChangeSource::Command)
            || active.iter().any(|t| t.source == CameraChangeSource::Command && t.fields & BEARING != 0);
        let latch = (!command_bearing).then_some(self.bearing_latch);
        let lands = self.ease_altitude(&mut camera, now);
        let anchored = self.active_track_anchor().or_else(|| {
            let raw = self.active_scalar_anchor()?;
            let (screen, location, height) = self.resolve_conditioned_anchor(
                raw,
                camera.zoom != current.zoom,
                camera.bearing != current.bearing,
                camera.pitch != current.pitch,
            )?;
            Some((AnchorHold { screen, location, height }, None))
        });
        self.apply_frame(camera.placement(), regimes, latch, anchored);
        self.finish_placement(lands);
    }

    // MARK: Lifecycle, reaping, cancellation & queries

    pub(super) fn update_movement_flags(&mut self) {
        self.moving = self.tracks.iter().fold(0, |m, t| m | (t.fields & t.moving_fields));
    }

    pub(super) fn finish_groups(&mut self, groups: Vec<CommandGroup>, clamp_limits: bool) {
        if clamp_limits && !self.tracks.iter().any(|t| t.settle() != LimitSettle::None) && !self.has_elastic_spring() {
            self.state.clamp_to_limits();
            self.sync_projection();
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
            self.emit(TransformEvent::CameraDidChange(group.change));
        }
    }

    /// Unified track reaper for field replacement, completion, cancellation, and close.
    fn reap_tracks(
        &mut self,
        mut pred: impl FnMut(&Track, &CommandLedger) -> bool,
        mut outcome_fn: impl FnMut(&Track, &CommandLedger) -> TransitionOutcome,
        report_velocity: bool,
    ) -> (Vec<CommandGroup>, bool, bool) {
        let ledger = &mut self.ledger;
        let removed: Vec<_> = self.tracks.extract_if(.., |t| pred(t, ledger)).collect();
        let (mut interrupted_settle, mut interrupted_spring) = (false, false);
        let mut groups = Vec::new();
        for track in removed {
            interrupted_settle |= matches!(track.settle(), LimitSettle::Limits | LimitSettle::BearingReturn);
            interrupted_spring |= track.is_spring();
            let outcome = outcome_fn(&track, ledger);
            let vel = if report_velocity { track.velocity() } else { CameraVelocity::default() };
            if let Some(group) = ledger.finish_track(track.group, outcome, vel) {
                groups.push(group);
            }
        }
        (groups, interrupted_settle, interrupted_spring)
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
        let (groups, settle, spring) = self.reap_tracks(
            |t, _| t.fields == 0,
            |t, ledger| {
                if t.is_idle_pending_snap() && ledger.group_live(t.group) > 1 {
                    TransitionOutcome::Completed
                } else {
                    TransitionOutcome::Replaced
                }
            },
            false,
        );
        (groups, settle || spring)
    }

    fn stop_tracks(&mut self, pred: impl FnMut(&Track, &CommandLedger) -> bool) -> bool {
        let before = self.tracks.len();
        let (groups, settle, spring) = self.reap_tracks(pred, |_, _| TransitionOutcome::Cancelled, true);
        if self.tracks.len() == before {
            return false;
        }
        self.update_movement_flags();
        self.finish_groups(groups, settle || spring);
        true
    }

    fn active_scalar_anchor(&self) -> Option<ScreenCoordinate> {
        if self.tracks.iter().any(|t| matches!(t.kind, TrackKind::PanGlide { .. })) {
            return None;
        }
        self.tracks.iter().rev().find_map(|t| {
            if t.fields & CENTER != 0
                && let TrackKind::Scalar(s) = t.kind
            {
                s.anchor
            } else {
                None
            }
        })
    }

    fn path_end(&self, field: u16) -> Option<Keyframe> {
        self.tracks.iter().rev().find(|t| t.fields & field != 0)?.sample_path(&self.state, 1.0)
    }

    #[must_use]
    pub(super) fn is_settling_limits(&self) -> bool {
        self.tracks.iter().any(|t| !t.finished && t.settle() == LimitSettle::Limits)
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
        self.tracks.iter().any(|t| {
            t.fields & BEARING != 0
                && t.sample_path(&self.state, 1.0)
                    .is_some_and(|f| mln_style::math::wrap(f.bearing - target_bearing, -PI, PI).abs() <= 1e-6)
        })
    }

    #[must_use]
    pub(crate) fn end_padding(&self) -> EdgeInsets {
        self.path_end(PADDING).and_then(|k| k.padding).unwrap_or_else(|| self.view().padding())
    }

    #[must_use]
    pub(super) fn end_zoom(&self) -> f64 {
        self.path_end(ZOOM).map_or_else(|| self.view().zoom(), |k| k.zoom)
    }

    #[must_use]
    pub(super) fn end_center(&self) -> LatLng {
        self.path_end(CENTER).map_or_else(|| self.view().center(WrapMode::Unwrapped), |k| k.center.unwrapped())
    }

    #[must_use]
    pub(crate) fn center_stops_padding(&self) -> bool {
        self.tracks.iter().any(|t| (t.coupled_fields & t.fields) & (CENTER | PADDING) == CENTER | PADDING)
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
            false,
        );
        if self.tracks.len() != before {
            self.update_movement_flags();
            self.finish_groups(groups, false);
        }
    }

    pub(super) fn cancel_bearing_return(&mut self) {
        self.stop_tracks(|t, _| t.settle() == LimitSettle::BearingReturn);
    }

    pub(crate) fn cancel_transitions(&mut self) {
        self.gesture.elastic_anchor = None;
        self.stop_tracks(|_, _| true);
    }

    pub(super) fn cancel_transitions_for_gesture_begin(&mut self) {
        let anchor = self.active_scalar_anchor().or(self.gesture.elastic_anchor);
        let before = self.tracks.len();
        let (groups, settle, _) = self.reap_tracks(|_, _| true, |_, _| TransitionOutcome::Cancelled, true);
        if self.tracks.len() != before {
            self.update_movement_flags();
            self.finish_groups(groups, settle);
        }
        self.gesture.elastic_anchor = anchor;
    }

    pub(crate) fn cancel_transitions_with_id(&mut self, transition_id: u64) -> bool {
        self.stop_tracks(|t, ledger| ledger.group_transition_id(t.group) == Some(transition_id))
    }

    pub(crate) fn close(&mut self) {
        let (groups, _, _) = self.reap_tracks(|_, _| true, |_, _| TransitionOutcome::Closed, true);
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
