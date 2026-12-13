//! Post-gesture physics tracks: velocity glides, elastic rubber-banding and
//! spring-back, wall-cushioning, and target snaps.

use std::f64::consts::PI;
use std::time::Duration;

use mln_style::constants::DEFAULT_TRANSITION_EASE;
use mln_style::geo::{LatLng, UnwrappedLatLng, WrapMode};
use mln_style::time::Instant;
use mln_style::unitbezier::UnitBezier;

use super::gesture::GestureSerial;
use super::motion::{AnchorHold, PlacePolicy, Track, TrackKind};
use super::{BEARING, CENTER, CameraCommandId, PITCH, Transform, TransformEvent, ZOOM, nanos_from_secs};
use crate::camera::constraints::{
    AxisDomain, AxisSpringPlan, BEARING_EPS, PanSpace, PanSpringPlan, PeriodicGrid, ReleaseSprings, bearing_lock_axis,
    coast_axis, pitch_axis, zoom_axis,
};
use crate::camera::transform_state::ElasticAxes;
use crate::camera::vertical_perspective_projection::GlobeTurn;
use crate::camera::{
    AnchoredMomentum, AnimationOptions, BearingLimit, CameraMomentum, CameraPlacement, CameraVelocity, MomentumDecay,
    MomentumDecayModel, MomentumEasing, MomentumGlide, MomentumSnap, TransformState, TransitionOutcome,
    VerticalPerspectiveProjection,
};
use crate::geo::{ScreenCoordinate, world_size};
use crate::log_target;
use crate::map::events::{CameraChange, CameraChangeMode, CameraChangeSource, CameraParts};

// MARK: - Glide plan & snap math

/// How far one part of a momentum moves, over how long, and along which
/// curve.
#[derive(Clone, Copy, Default)]
pub(super) struct GlidePlan {
    pub(super) distance: f64,
    pub(super) duration: Duration,
    /// For friction, the decay rate per second.
    rate: f64,
    /// For a planned glide, the curve it follows.
    pub(super) easing: Option<MomentumEasing>,
}

impl GlidePlan {
    /// Plans a release at `speed` by `decay`, or returns nothing when it
    /// doesn't move. A decay out of range doesn't move either.
    pub(super) fn plan(speed: f64, decay: &MomentumDecay) -> Option<GlidePlan> {
        if decay.validate().is_err() || speed.is_nan() || speed <= 0.0 || speed < decay.min_speed {
            return None;
        }
        let speed = speed.min(decay.max_speed);
        match decay.model {
            MomentumDecayModel::Friction { half_life, stop_speed } => {
                let rate = std::f64::consts::LN_2 / half_life.as_secs_f64();
                let speed = speed.min(stop_speed + rate * decay.max_distance);
                if speed <= stop_speed {
                    return None;
                }
                GlidePlan::new((speed - stop_speed) / rate, (speed / stop_speed).ln() / rate, rate, None)
            }
            MomentumDecayModel::Curve { reference_speed, duration, exponent, easing } => {
                let slope = easing.y1 / easing.x1;
                let seconds = |speed: f64| duration.as_secs_f64() * (speed / reference_speed).powf(exponent);
                let distance = |speed: f64| speed * seconds(speed) / slope;
                let speed = if distance(speed) > decay.max_distance {
                    speed * (decay.max_distance / distance(speed)).powf(1.0 / (1.0 + exponent))
                } else {
                    speed
                };
                GlidePlan::new(distance(speed), seconds(speed), 0.0, Some(easing))
            }
        }
    }

    fn new(distance: f64, seconds: f64, rate: f64, easing: Option<MomentumEasing>) -> Option<GlidePlan> {
        if !distance.is_finite() || distance <= 0.0 {
            return None;
        }
        let duration = nanos_from_secs(seconds).filter(|duration| !duration.is_zero())?;
        Some(GlidePlan { distance, duration, rate, easing })
    }

    fn scalar(glide: &MomentumGlide<f64>) -> Option<(GlidePlan, f64)> {
        let plan = GlidePlan::plan(glide.velocity.abs(), &glide.decay)?;
        Some((plan, plan.distance.copysign(glide.velocity)))
    }

    fn pan(glide: &MomentumGlide<ScreenCoordinate>) -> Option<(GlidePlan, ScreenCoordinate)> {
        let velocity = glide.velocity;
        let speed = velocity.x.hypot(velocity.y);
        let plan = GlidePlan::plan(speed, &glide.decay)?;
        let scale = plan.distance / speed;
        Some((plan, ScreenCoordinate::new(velocity.x * scale, velocity.y * scale)))
    }

    fn progress(&self, elapsed: Duration) -> f64 {
        if elapsed >= self.duration {
            return 1.0;
        }
        if elapsed.is_zero() {
            return 0.0;
        }
        let t = elapsed.as_secs_f64();
        let total = self.duration.as_secs_f64();
        match self.easing {
            None => (-self.rate * t).exp_m1() / (-self.rate * total).exp_m1(),
            Some(easing) => UnitBezier::new(easing.x1, easing.y1, easing.x2, easing.y2).solve(t / total, 1e-6),
        }
    }

    pub(super) fn speed(&self, elapsed: Duration) -> f64 {
        if elapsed >= self.duration {
            return 0.0;
        }
        let t = elapsed.as_secs_f64();
        let total = self.duration.as_secs_f64();
        let Some(easing) = self.easing else {
            return self.rate * (-self.rate * t).exp() / -(-self.rate * total).exp_m1();
        };
        let ease = UnitBezier::new(easing.x1, easing.y1, easing.x2, easing.y2);
        let p = ease.solve_curve_x(t / total, 1e-6).max(1e-6);
        let cy = 3.0 * easing.y1;
        let by = 3.0 * (easing.y2 - easing.y1) - cy;
        let ay = 1.0 - cy - by;
        let dy = (3.0 * ay * p + 2.0 * by) * p + cy;
        let dx = ease.sample_curve_derivative_x(p);
        if dx > 0.0 { dy / dx / total } else { 0.0 }
    }

    fn advance(&self, elapsed: Duration, applied: &mut f64) -> (f64, bool) {
        let progress = self.progress(elapsed);
        (progress - std::mem::replace(applied, progress), progress >= 1.0)
    }
}

fn snap_delta(value: f64, snap: &MomentumSnap, circular: bool) -> f64 {
    let Some(grid) = PeriodicGrid::new(snap.spacing, snap.offset, circular) else {
        return 0.0;
    };
    let delta = grid.nearest_delta(value);
    if delta.abs() <= snap.tolerance { delta } else { 0.0 }
}

// MARK: - Scalar & pan physics track payloads

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ScalarAxis {
    Zoom,
    Bearing,
    Pitch,
}

impl ScalarAxis {
    const ALL: [Self; 3] = [Self::Zoom, Self::Bearing, Self::Pitch];

    const fn field(self) -> u16 {
        match self {
            Self::Zoom => ZOOM,
            Self::Bearing => BEARING,
            Self::Pitch => PITCH,
        }
    }

    const fn part(self) -> CameraParts {
        CameraParts {
            pan: false,
            zoom: matches!(self, Self::Zoom),
            bearing: matches!(self, Self::Bearing),
            pitch: matches!(self, Self::Pitch),
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Zoom => 0,
            Self::Bearing => 1,
            Self::Pitch => 2,
        }
    }

    const fn is_circular(self) -> bool {
        matches!(self, Self::Bearing)
    }

    fn value(self, state: &TransformState) -> f64 {
        match self {
            Self::Zoom => state.view().zoom(),
            Self::Bearing => mln_style::math::rad2deg(state.view().bearing_rad()),
            Self::Pitch => mln_style::math::rad2deg(state.view().pitch()),
        }
    }

    fn momentum_of(self, m: &CameraMomentum) -> AnchoredMomentum {
        match self {
            Self::Zoom => m.zoom,
            Self::Bearing => m.bearing,
            Self::Pitch => m.pitch,
        }
    }

    pub(super) fn velocity(self, speed: f64) -> CameraVelocity {
        let mut v = CameraVelocity::default();
        match self {
            Self::Zoom => v.zoom = speed,
            Self::Bearing => v.bearing = speed,
            Self::Pitch => v.pitch = speed,
        }
        v
    }
}

#[derive(Clone, Copy)]
pub(super) struct GlideTurn {
    turn: GlobeTurn,
    radius: f64,
}

#[derive(Clone, Copy)]
pub(super) enum ScalarPhase {
    Glide { glide: GlidePlan, total: f64, applied: f64 },
    Spring { plan: AxisSpringPlan, start: Duration },
    Snap { delta: f64, start: Duration, applied: f64 },
    PendingSnap,
}

#[derive(Clone, Copy)]
pub(super) struct ScalarTrack {
    pub(super) axis: ScalarAxis,
    pub(super) phase: ScalarPhase,
    pub(super) anchor: Option<ScreenCoordinate>,
    pub(super) snap: Option<MomentumSnap>,
}

enum PanStep {
    Moved,
    Stopped,
    Bounced(PanSpringPlan),
}

enum ScalarStep {
    Moved,
    Stopped,
    Bounced(AxisSpringPlan),
}

// MARK: - Transform physics & elasticity

impl Transform {
    // MARK: Elastic domain queries & stepping

    pub(super) fn elastic_zoom_axis(&self, latitude: f64) -> AxisDomain {
        zoom_axis(&self.state, latitude, false)
    }

    pub(super) fn elastic_pitch_axis(&self, zoom: f64, latitude: f64, globe: bool) -> AxisDomain {
        pitch_axis(&self.state, zoom, latitude, globe)
    }

    #[must_use]
    pub(super) fn has_pan_overscroll(&self) -> bool {
        if !self.state.limits().elasticity.pan.is_enabled() {
            return false;
        }
        let center = self.view().center(WrapMode::Unwrapped);
        let space = PanSpace::for_pose(self.view().zoom(), center.latitude(), self.view().is_globe());
        let Some((u, v)) = space.coords(&self.state, &center) else {
            return false;
        };
        let (ua, va) = space.axes(&self.state);
        ua.is_some_and(|a| a.is_overscrolled(u)) || va.is_some_and(|a| a.is_overscrolled(v))
    }

    #[must_use]
    pub(super) fn has_pan_spring(&self) -> bool {
        self.tracks.iter().any(Track::is_pan_spring)
    }

    #[must_use]
    pub(super) fn has_elastic_spring(&self) -> bool {
        self.tracks.iter().any(Track::is_spring)
    }

    #[must_use]
    pub(super) fn is_elastic_pan_active(&self) -> bool {
        self.has_pan_spring() || (self.gesture.is_active() && self.has_pan_overscroll())
    }

    #[must_use]
    pub(super) fn is_elastic_zoom_active(&self) -> bool {
        self.tracks.iter().any(|t| t.is_scalar_spring(ScalarAxis::Zoom))
            || (self.gesture.is_active()
                && self.state.limits().elasticity.zoom.is_enabled()
                && self
                    .elastic_zoom_axis(self.view().center(WrapMode::Unwrapped).latitude())
                    .is_overscrolled(self.view().zoom()))
    }

    #[must_use]
    pub(super) fn is_elastic_pitch_active(&self) -> bool {
        self.tracks.iter().any(|t| t.is_scalar_spring(ScalarAxis::Pitch))
            || (self.gesture.is_active()
                && self.state.limits().elasticity.pitch.is_enabled()
                && self
                    .elastic_pitch_axis(
                        self.view().zoom(),
                        self.view().center(WrapMode::Unwrapped).latitude(),
                        self.view().is_globe(),
                    )
                    .is_overscrolled(self.view().pitch()))
    }

    #[must_use]
    pub(super) fn is_elastic_bearing_active(&self) -> bool {
        if self.tracks.iter().any(|t| t.is_scalar_spring(ScalarAxis::Bearing)) {
            return true;
        }
        let cfg = self.state.limits().elasticity.bearing;
        if !self.gesture.is_active()
            || !self.bearing_locked
            || !cfg.is_enabled()
            || self.has_bearing_return_transition()
        {
            return false;
        }
        let Some(locked_deg) = self.state.limits().bearing.locked_bearing() else {
            return false;
        };
        let offset = mln_style::math::wrap(self.view().bearing_rad() - mln_style::math::deg2rad(locked_deg), -PI, PI);
        offset.abs() > BEARING_EPS.over && offset.abs() < cfg.max_overscroll_rad()
    }

    #[must_use]
    pub(super) fn has_any_elastic_active(&self) -> bool {
        self.is_elastic_pan_active()
            || self.is_elastic_zoom_active()
            || self.is_elastic_pitch_active()
            || self.is_elastic_bearing_active()
    }

    #[must_use]
    fn active_elastic_axes(&self) -> ElasticAxes {
        ElasticAxes { zoom: self.is_elastic_zoom_active(), pan: self.is_elastic_pan_active() }
    }

    pub(super) fn elastic_step_pan(&self, raw_center: LatLng) -> LatLng {
        if !self.state.limits().elasticity.pan.is_enabled() {
            return if self.view().is_globe() {
                self.state.constrained_center(&raw_center, self.view().zoom())
            } else {
                raw_center
            };
        }
        let cur = self.view().center(WrapMode::Unwrapped);
        let globe = self.view().is_globe();
        let space = PanSpace::for_pose(self.view().zoom(), cur.latitude(), globe);
        let (Some((cu, cv)), Some((ru, rv))) =
            (space.coords(&self.state, &cur), space.coords(&self.state, &raw_center))
        else {
            return raw_center;
        };
        let du = if globe { mln_style::math::wrap(ru - cu, -180.0, 180.0) } else { ru - cu };
        let (ua, va) = space.axes(&self.state);
        space.unproject(
            &self.state,
            ua.map_or(cu + du, |a| a.step(cu, du)),
            va.map_or(cv + (rv - cv), |a| a.step(cv, rv - cv)),
        )
    }

    pub(super) fn elastic_step_zoom(&self, zoom_delta: f64) -> f64 {
        self.elastic_zoom_axis(self.view().center(WrapMode::Unwrapped).latitude()).step(self.view().zoom(), zoom_delta)
    }

    pub(super) fn elastic_step_pitch(&self, pitch_delta_deg: f64, resolved_zoom: f64) -> f64 {
        let lat = self.view().center(WrapMode::Unwrapped).latitude();
        let globe = self.is_globe_at_zoom(resolved_zoom);
        mln_style::math::rad2deg(
            self.elastic_pitch_axis(resolved_zoom, lat, globe)
                .step(self.view().pitch(), mln_style::math::deg2rad(pitch_delta_deg)),
        )
    }

    pub(super) fn elastic_step_bearing(&self, bearing_delta_deg: f64, locked_deg: f64) -> Option<f64> {
        let cfg = self.state.limits().elasticity.bearing;
        if !cfg.is_enabled() {
            return None;
        }
        let offset = mln_style::math::wrap(self.view().bearing_rad() - mln_style::math::deg2rad(locked_deg), -PI, PI);
        if offset.abs() >= cfg.max_overscroll_rad() {
            return None;
        }
        let next = bearing_lock_axis(&self.state).step(offset, mln_style::math::deg2rad(bearing_delta_deg));
        Some(locked_deg + mln_style::math::rad2deg(next))
    }

    pub(super) fn elastic_release_springs(&self, momentum: Option<&CameraMomentum>, cancel: bool) -> ReleaseSprings {
        let elasticity = self.state.limits().elasticity;
        let cur_center = self.view().center(WrapMode::Unwrapped);
        let zoom = self.view().zoom();
        let mut springs = ReleaseSprings::default();

        if elasticity.zoom.is_enabled() {
            let v = if cancel { 0.0 } else { momentum.and_then(|m| m.zoom.glide.as_ref()).map_or(0.0, |g| g.velocity) };
            springs.zoom =
                self.elastic_zoom_axis(cur_center.latitude()).spring_from_release(zoom, v, elasticity.zoom.spring());
        }

        let rest_zoom = springs.zoom.map_or(zoom, |z| z.rest);
        let rest_globe = self.is_globe_at_zoom(rest_zoom);
        if elasticity.pan.is_enabled() {
            let space = PanSpace::for_pose(rest_zoom, cur_center.latitude(), rest_globe);
            if let Some((cu, cv)) = space.coords(&self.state, &cur_center) {
                let (ua, va) = space.axes(&self.state);
                let (u_eps, v_eps) = space.eps();
                let v_screen = if cancel {
                    ScreenCoordinate::new(0.0, 0.0)
                } else {
                    momentum.and_then(|m| m.pan.as_ref()).map_or(ScreenCoordinate::new(0.0, 0.0), |g| g.velocity)
                };
                let (vu, vv) = space.velocity(self.view(), v_screen);
                let spring = elasticity.pan.spring();
                let u_plan = ua.and_then(|a| a.spring_from_release(cu, vu, spring));
                let v_plan = va.and_then(|a| a.spring_from_release(cv, vv, spring));
                if u_plan.is_some() || v_plan.is_some() {
                    springs.pan = Some(PanSpringPlan {
                        space,
                        u: u_plan.unwrap_or_else(|| coast_axis(cu, vu, ua, spring, u_eps)),
                        v: v_plan.unwrap_or_else(|| coast_axis(cv, vv, va, spring, v_eps)),
                    });
                }
            }
        }

        let rest_lat = springs.pan.map_or(cur_center.latitude(), |p| p.rest_center(&self.state).latitude());
        if elasticity.pitch.is_enabled() {
            let v = if cancel {
                0.0
            } else {
                momentum.and_then(|m| m.pitch.glide.as_ref()).map_or(0.0, |g| g.velocity * PI / 180.0)
            };
            springs.pitch = self.elastic_pitch_axis(rest_zoom, rest_lat, rest_globe).spring_from_release(
                self.view().pitch(),
                v,
                elasticity.pitch.spring(),
            );
        }

        if elasticity.bearing.is_enabled()
            && self.bearing_locked
            && !self.has_bearing_return_transition()
            && let Some(locked_deg) = self.state.limits().bearing.locked_bearing()
        {
            let locked_rad = mln_style::math::deg2rad(locked_deg);
            let offset = mln_style::math::wrap(self.view().bearing_rad() - locked_rad, -PI, PI);
            if offset.abs() < elasticity.bearing.max_overscroll_rad() {
                let v = if cancel {
                    0.0
                } else {
                    momentum.and_then(|m| m.bearing.glide.as_ref()).map_or(0.0, |g| g.velocity * PI / 180.0)
                };
                if let Some(mut plan) =
                    bearing_lock_axis(&self.state).spring_from_release(offset, v, elasticity.bearing.spring())
                {
                    plan.rest += locked_rad;
                    plan.phys_min += locked_rad;
                    plan.phys_max += locked_rad;
                    springs.bearing = Some(plan);
                }
            }
        }

        springs
    }

    fn pan_wall_spring(&self, raw_center: &LatLng, velocity_screen: ScreenCoordinate) -> Option<PanSpringPlan> {
        let cfg = self.state.limits().elasticity.pan;
        if !cfg.is_enabled() {
            return None;
        }
        let globe = self.view().is_globe();
        let cur = self.view().center(WrapMode::Unwrapped);
        let raw_checked = if globe { self.state.bounds_copy(raw_center).unwrapped() } else { *raw_center };
        let space = PanSpace::for_pose(self.view().zoom(), cur.latitude(), globe);
        let (cu, cv) = space.coords(&self.state, &cur)?;
        let (ru, rv) = space.coords(&self.state, &raw_checked)?;
        let (ua, va) = space.axes(&self.state);
        let (vu, vv) = space.velocity(self.view(), velocity_screen);
        let spring = cfg.spring();
        let u_wall = ua.and_then(|a| a.spring_from_wall_hit(ru, cu, vu, spring));
        let v_wall = va.and_then(|a| a.spring_from_wall_hit(rv, cv, vv, spring));
        if u_wall.is_none() && v_wall.is_none() {
            return None;
        }
        let (u_eps, v_eps) = space.eps();
        Some(PanSpringPlan {
            space,
            u: u_wall.unwrap_or_else(|| coast_axis(cu, vu, ua, spring, u_eps)),
            v: v_wall.unwrap_or_else(|| coast_axis(cv, vv, va, spring, v_eps)),
        })
    }

    // MARK: Momentum & elastic release submission

    #[cfg(test)]
    pub(crate) fn start_momentum(&mut self, options: &CameraMomentum, animation: &AnimationOptions) -> CameraCommandId {
        self.command(|transform, cmd| {
            transform.start_momentum_now(cmd.id, options, &ReleaseSprings::default(), animation, None);
        })
    }

    /// Starts unified post-gesture tracks (glides, elastic release springs,
    /// and target snaps); `gesture` is the serial of the gesture it continues.
    pub(super) fn start_momentum_now(
        &mut self,
        id: Option<CameraCommandId>,
        options: &CameraMomentum,
        springs: &ReleaseSprings,
        animation: &AnimationOptions,
        gesture: Option<GestureSerial>,
    ) {
        let change_of = |mode: CameraChangeMode, parts: CameraParts| CameraChange {
            mode,
            source: CameraChangeSource::Momentum,
            parts,
        };

        let mut moving = 0u16;
        let mut settling = 0u16;
        let mut moving_parts = CameraParts::default();
        let mut settling_parts = CameraParts::default();
        let mut planned: Vec<(u16, u16, TrackKind)> = Vec::new();
        let mut immediate_pan: Option<LatLng> = None;
        let mut pan_is_spring = false;

        if let Some(plan) = springs.pan {
            if plan.duration().is_zero() {
                immediate_pan = Some(plan.rest_center(&self.state));
                settling |= CENTER;
                settling_parts.pan = true;
            } else {
                pan_is_spring = true;
                planned.push((CENTER, CENTER, TrackKind::PanSpring { plan, start: Duration::ZERO }));
                moving |= CENTER;
                moving_parts.pan = true;
            }
        } else if let Some((glide, total)) = options.pan.as_ref().and_then(GlidePlan::pan) {
            let turn = self.glide_turn(options.pan_anchor, &total);
            let fields = if turn.is_some() { CENTER | BEARING } else { CENTER };
            planned.push((fields, fields, TrackKind::PanGlide { glide, applied: 0.0, total, turn }));
            moving |= fields;
            moving_parts.pan = true;
        }

        let mut instant = true;
        let mut immediate_scalars: [Option<(f64, Option<ScreenCoordinate>)>; 3] = [None; 3];
        let mut instant_snaps: [Option<(MomentumSnap, Option<ScreenCoordinate>)>; 3] = [None; 3];
        let mut has_zoom_spring = false;

        for axis in ScalarAxis::ALL {
            let AnchoredMomentum { glide, anchor, snap } = axis.momentum_of(options);
            let camera_part = axis.part();
            let field = axis.field();
            if let Some(plan) = springs.scalar(axis.index()) {
                let effective_anchor = if pan_is_spring { None } else { anchor.or(self.elastic_anchor) };
                let fields = field | if effective_anchor.is_some() { CENTER } else { 0 };
                if plan.duration.is_zero() {
                    immediate_scalars[axis.index()] = Some((plan.rest, effective_anchor));
                    settling |= fields;
                    settling_parts = settling_parts | camera_part;
                } else {
                    has_zoom_spring |= axis == ScalarAxis::Zoom;
                    planned.push((
                        fields,
                        fields,
                        TrackKind::Scalar(ScalarTrack {
                            axis,
                            phase: ScalarPhase::Spring { plan, start: Duration::ZERO },
                            anchor: effective_anchor,
                            snap: None,
                        }),
                    ));
                    moving |= fields;
                    moving_parts = moving_parts | camera_part;
                }
                continue;
            }

            let effective_anchor = if pan_is_spring { None } else { anchor };
            let fields = field | if effective_anchor.is_some() { CENTER } else { 0 };
            if let Some((glide, total)) = glide.as_ref().and_then(GlidePlan::scalar) {
                planned.push((
                    fields,
                    fields,
                    TrackKind::Scalar(ScalarTrack {
                        axis,
                        phase: ScalarPhase::Glide { glide, total, applied: 0.0 },
                        anchor: effective_anchor,
                        snap,
                    }),
                ));
                moving |= fields;
                moving_parts = moving_parts | camera_part;
                if let Some(snap) = snap {
                    settling |= fields;
                    settling_parts = settling_parts | camera_part;
                    instant &= snap.duration == Duration::ZERO;
                }
            } else if let Some(snap) = snap
                && snap_delta(axis.value(&self.state), &snap, axis.is_circular()) != 0.0
            {
                settling |= fields;
                settling_parts = settling_parts | camera_part;
                if snap.duration == Duration::ZERO {
                    instant_snaps[axis.index()] = Some((snap, effective_anchor));
                } else {
                    instant = false;
                    planned.push((
                        fields,
                        0,
                        TrackKind::Scalar(ScalarTrack {
                            axis,
                            phase: ScalarPhase::PendingSnap,
                            anchor: effective_anchor,
                            snap: Some(snap),
                        }),
                    ));
                }
            }
        }

        let apply_immediate_springs = |transform: &mut Self| {
            if immediate_pan.is_some() || immediate_scalars.iter().any(Option::is_some) {
                transform.begin_placement();
            }
            if let Some(center) = immediate_pan {
                let zoom_spring = has_zoom_spring || transform.is_elastic_zoom_active();
                let zoom = if transform.view().is_globe() && !zoom_spring {
                    transform.view().zoom_at_latitude(center.latitude())
                } else {
                    transform.view().zoom()
                };
                transform.set_physics_lat_lng_zoom(center, zoom, ElasticAxes { zoom: zoom_spring, pan: false });
            }
            for axis in ScalarAxis::ALL {
                if let Some((rest, anchor)) = immediate_scalars[axis.index()] {
                    transform.apply_scalar_spring_value(axis, rest, anchor, true);
                }
            }
        };

        let start = self.now();

        if moving == 0 && (settling == 0 || instant) {
            if settling != 0 {
                let (groups, interrupted) = self.release_fields(settling);
                self.update_movement_flags();
                self.finish_groups(groups, interrupted, true);
                self.emit(TransformEvent::CameraWillChange(change_of(CameraChangeMode::Immediate, settling_parts)));
                self.begin_placement();
                apply_immediate_springs(self);
                for axis in ScalarAxis::ALL {
                    if let Some((snap, anchor)) = instant_snaps[axis.index()] {
                        let delta = snap_delta(axis.value(&self.state), &snap, axis.is_circular());
                        self.step_scalar(axis, delta, None, anchor);
                    }
                }
                self.keep_clear_of_ground();
                self.sync_projection();
            }
            self.end_gesture_momentum(gesture);
            let rests = self.come_to_rest();
            if settling == 0 && rests {
                self.emit(TransformEvent::CameraWillChange(change_of(
                    CameraChangeMode::Immediate,
                    CameraParts::default(),
                )));
            }
            self.end_unstarted(id, animation, TransitionOutcome::Completed);
            if settling != 0 || rests {
                self.emit(TransformEvent::CameraDidChange(change_of(CameraChangeMode::Immediate, settling_parts)));
            }
            return;
        }

        for axis in ScalarAxis::ALL {
            if let Some((snap, anchor)) = instant_snaps[axis.index()] {
                let fields = axis.field() | if anchor.is_some() { CENTER } else { 0 };
                planned.push((
                    fields,
                    0,
                    TrackKind::Scalar(ScalarTrack { axis, phase: ScalarPhase::PendingSnap, anchor, snap: Some(snap) }),
                ));
            }
        }

        let fields = moving | settling;
        let change = change_of(CameraChangeMode::Animated, moving_parts | settling_parts);
        let (finished_groups, interrupted) = self.release_fields(fields);
        apply_immediate_springs(self);

        let group = self.ledger.open_group(id, animation.transition_id, change, gesture, planned.len() as u32);
        for (fields, moving_fields, kind) in planned {
            self.tracks.push(Track {
                group,
                fields,
                coupled_fields: fields,
                moving_fields,
                source: CameraChangeSource::Momentum,
                start,
                last_elapsed: Duration::ZERO,
                kind,
                finished: false,
            });
        }
        self.update_movement_flags();
        self.finish_groups(finished_groups, interrupted, true);
        self.emit(TransformEvent::CameraWillChange(change));
    }

    // MARK: Physics track stepping

    pub(super) fn step_physics_track(&mut self, index: usize, now: Option<Instant>) {
        let elapsed = self.tracks[index].elapsed(now);
        self.tracks[index].last_elapsed = elapsed;
        let group = self.tracks[index].group;

        match self.tracks[index].kind {
            TrackKind::Path(_) => {}
            TrackKind::PanGlide { glide, mut applied, total, turn } => {
                let (fraction, done) = glide.advance(elapsed, &mut applied);
                let speed = glide.speed(elapsed);
                let velocity = ScreenCoordinate::new(total.x * speed, total.y * speed);
                if fraction != 0.0 {
                    let elastic_zoom = self.is_elastic_zoom_active();
                    let step = match turn {
                        Some(turn) if self.globe_on_screen() => {
                            self.step_glide_turn(&turn, glide.distance * fraction, velocity, elastic_zoom)
                        }
                        _ => self.step_pan(
                            ScreenCoordinate::new(total.x * fraction, total.y * fraction),
                            velocity,
                            elastic_zoom,
                        ),
                    };
                    match step {
                        PanStep::Moved => {
                            self.clamp_physics_limits();
                            if done {
                                self.tracks[index].finished = true;
                            } else {
                                self.tracks[index].kind = TrackKind::PanGlide { glide, applied, total, turn };
                            }
                        }
                        PanStep::Stopped => self.tracks[index].finished = true,
                        PanStep::Bounced(plan) => {
                            self.tracks[index].fields = CENTER;
                            self.tracks[index].coupled_fields = CENTER;
                            self.tracks[index].moving_fields |= CENTER;
                            self.tracks[index].kind = TrackKind::PanSpring { plan, start: elapsed };
                            for other in &mut self.tracks {
                                if other.group == group
                                    && let TrackKind::Scalar(scalar) = &mut other.kind
                                {
                                    scalar.anchor = None;
                                    other.fields &= !CENTER;
                                    other.coupled_fields = other.fields;
                                }
                            }
                            self.clamp_physics_limits();
                        }
                    }
                } else if done {
                    self.tracks[index].finished = true;
                } else {
                    self.tracks[index].kind = TrackKind::PanGlide { glide, applied, total, turn };
                }
            }
            TrackKind::PanSpring { plan, start } => {
                let t = elapsed.saturating_sub(start).as_secs_f64();
                let finished = now.is_none() || t >= plan.duration().as_secs_f64();
                let center = plan.sample(&self.state, t, finished);
                let zoom_spring = self.is_elastic_zoom_active();
                let zoom = if self.view().is_globe() && !zoom_spring {
                    self.view().zoom_at_latitude(center.latitude())
                } else {
                    self.view().zoom()
                };
                if finished {
                    self.tracks[index].finished = true;
                }
                self.set_physics_lat_lng_zoom(
                    center,
                    zoom,
                    ElasticAxes { zoom: zoom_spring, pan: !finished || zoom_spring },
                );
                self.clamp_physics_limits();
            }
            TrackKind::Scalar(mut scalar) => {
                let anchor = if self.has_pan_spring() { None } else { scalar.anchor };
                let mut became_idle = false;
                match scalar.phase {
                    ScalarPhase::Glide { glide, total, mut applied } => {
                        let (fraction, done) = glide.advance(elapsed, &mut applied);
                        let velocity = total * glide.speed(elapsed);
                        if fraction != 0.0 {
                            match self.step_scalar(scalar.axis, total * fraction, Some(velocity), anchor) {
                                ScalarStep::Moved if !done => {
                                    scalar.phase = ScalarPhase::Glide { glide, total, applied };
                                }
                                ScalarStep::Moved | ScalarStep::Stopped => became_idle = true,
                                ScalarStep::Bounced(plan) => {
                                    scalar.phase = ScalarPhase::Spring { plan, start: elapsed };
                                    scalar.snap = None;
                                    self.tracks[index].moving_fields |= self.tracks[index].fields;
                                }
                            }
                        } else if done {
                            became_idle = true;
                        } else {
                            scalar.phase = ScalarPhase::Glide { glide, total, applied };
                        }
                    }
                    ScalarPhase::Spring { plan, start } => {
                        let t = elapsed.saturating_sub(start).as_secs_f64();
                        let finished = now.is_none() || t >= plan.duration.as_secs_f64();
                        let value = plan.sample(t, finished);
                        if finished {
                            self.tracks[index].finished = true;
                        }
                        self.apply_scalar_spring_value(scalar.axis, value, anchor, finished);
                    }
                    ScalarPhase::Snap { delta, start, mut applied } => {
                        if let Some(MomentumSnap { duration: snap_dur, .. }) = scalar.snap {
                            let t = if snap_dur.is_zero() || now.is_none() {
                                1.0
                            } else {
                                mln_style::math::clamp_f64(
                                    elapsed.saturating_sub(start).div_duration_f64(snap_dur),
                                    0.0,
                                    1.0,
                                )
                            };
                            let eased = if t >= 1.0 { 1.0 } else { DEFAULT_TRANSITION_EASE.solve(t, 0.001) };
                            let fraction = eased - std::mem::replace(&mut applied, eased);
                            let moved = fraction == 0.0
                                || matches!(
                                    self.step_scalar(scalar.axis, delta * fraction, None, anchor),
                                    ScalarStep::Moved
                                );
                            if t >= 1.0 || !moved {
                                self.tracks[index].finished = true;
                            } else {
                                scalar.phase = ScalarPhase::Snap { delta, start, applied };
                            }
                        } else {
                            self.tracks[index].finished = true;
                        }
                    }
                    ScalarPhase::PendingSnap => became_idle = true,
                }

                if became_idle {
                    if let Some(snap) = scalar.snap.take() {
                        let delta = snap_delta(scalar.axis.value(&self.state), &snap, scalar.axis.is_circular());
                        if delta == 0.0 {
                            self.tracks[index].finished = true;
                        } else if snap.duration.is_zero() || now.is_none() {
                            self.step_scalar(scalar.axis, delta, None, anchor);
                            self.tracks[index].finished = true;
                        } else {
                            scalar.snap = Some(snap);
                            scalar.phase = ScalarPhase::Snap { delta, start: elapsed, applied: 0.0 };
                            self.tracks[index].moving_fields |= self.tracks[index].fields;
                        }
                    } else {
                        self.tracks[index].finished = true;
                    }
                }
                self.tracks[index].kind = TrackKind::Scalar(scalar);
            }
        }
    }

    fn set_physics_lat_lng_zoom(&mut self, center: LatLng, zoom: f64, elastic: ElasticAxes) {
        self.apply_frame(
            CameraPlacement { lat_lng_zoom: Some((UnwrappedLatLng::as_given(center), zoom)), ..Default::default() },
            PlacePolicy { elastic, settling_limits: false, enforce_pitch: false, enforce_bearing: false },
            None,
        );
    }

    fn apply_scalar_spring_value(
        &mut self,
        axis: ScalarAxis,
        value: f64,
        anchor: Option<ScreenCoordinate>,
        finished: bool,
    ) {
        let mut elastic = self.active_elastic_axes();
        if axis == ScalarAxis::Zoom {
            elastic.zoom = !finished;
        }
        self.place_scalar(axis, value, anchor, elastic);
    }

    fn place_scalar(&mut self, axis: ScalarAxis, value: f64, anchor: Option<ScreenCoordinate>, elastic: ElasticAxes) {
        let anchor = anchor
            .and_then(|p| {
                self.resolve_conditioned_anchor(
                    p,
                    axis == ScalarAxis::Zoom,
                    axis == ScalarAxis::Bearing,
                    axis == ScalarAxis::Pitch,
                )
            })
            .map(|(screen, location, height)| (AnchorHold { screen, location, height }, None));
        let mut sample = CameraPlacement::default();
        match axis {
            ScalarAxis::Zoom => sample.lat_lng_zoom = Some((self.view().center_unwrapped(), value)),
            ScalarAxis::Bearing => sample.bearing = Some(mln_style::math::wrap(value, -PI, PI)),
            ScalarAxis::Pitch => sample.pitch = Some(value),
        }
        self.apply_frame(
            sample,
            PlacePolicy { elastic, settling_limits: false, enforce_pitch: false, enforce_bearing: false },
            anchor,
        );
        self.clamp_physics_limits();
    }

    fn clamp_physics_limits(&mut self) {
        let pitch_elastic = self.is_elastic_pitch_active();
        let bearing_elastic = self.is_elastic_bearing_active();
        let projection = self.projection_at(self.view().zoom());
        if self.state.reproject(projection) {
            let hold_bearing = bearing_elastic
                || (matches!(self.state.limits().bearing, BearingLimit::LockedBelow { .. }) && !self.bearing_locked);
            self.state.clamp_orientation_now(!pitch_elastic, !hold_bearing);
        }
        if !pitch_elastic {
            let max_pitch = self.state.max_pitch_now();
            if self.state.view().pitch() > max_pitch {
                self.state.set_pitch(max_pitch);
            }
        }
        self.latch_bearing_at(self.is_elastic_zoom_active());
    }

    fn step_scalar(
        &mut self,
        axis: ScalarAxis,
        delta: f64,
        wall_velocity: Option<f64>,
        anchor: Option<ScreenCoordinate>,
    ) -> ScalarStep {
        let elastic = self.active_elastic_axes();
        match axis {
            ScalarAxis::Bearing => {
                if !self.bearing_locked {
                    let target = self.view().bearing_rad() + mln_style::math::deg2rad(delta);
                    self.place_scalar(ScalarAxis::Bearing, target, anchor, elastic);
                }
                ScalarStep::Moved
            }
            ScalarAxis::Zoom => {
                let before = self.state.view().zoom();
                let raw = before + delta;
                let lat = self.view().center_unwrapped().latitude();
                let target = zoom_axis(&self.state, lat, false).clamp_resting(raw);
                self.place_scalar(ScalarAxis::Zoom, target, anchor, ElasticAxes { zoom: false, pan: elastic.pan });
                if let Some(velocity) = wall_velocity
                    && self.state.limits().elasticity.zoom.is_enabled()
                    && let Some(plan) =
                        self.elastic_zoom_axis(self.view().center(WrapMode::Unwrapped).latitude()).spring_from_wall_hit(
                            raw,
                            self.view().zoom(),
                            velocity,
                            self.state.limits().elasticity.zoom.spring(),
                        )
                {
                    return ScalarStep::Bounced(plan);
                }
                if self.state.view().zoom() == before { ScalarStep::Stopped } else { ScalarStep::Moved }
            }
            ScalarAxis::Pitch => {
                let before = self.state.view().pitch();
                let raw = before + mln_style::math::deg2rad(delta);
                let target = mln_style::math::clamp_f64(raw, self.state.limits().min_pitch, self.state.max_pitch_now());
                if target != before {
                    self.place_scalar(ScalarAxis::Pitch, target, anchor, elastic);
                }
                if let Some(velocity_deg) = wall_velocity
                    && self.state.limits().elasticity.pitch.is_enabled()
                    && let Some(plan) = self
                        .elastic_pitch_axis(
                            self.view().zoom(),
                            self.view().center(WrapMode::Unwrapped).latitude(),
                            self.view().is_globe(),
                        )
                        .spring_from_wall_hit(
                            raw,
                            self.view().pitch(),
                            mln_style::math::deg2rad(velocity_deg),
                            self.state.limits().elasticity.pitch.spring(),
                        )
                {
                    return ScalarStep::Bounced(plan);
                }
                if self.state.view().pitch() == before { ScalarStep::Stopped } else { ScalarStep::Moved }
            }
        }
    }

    fn step_pan(&mut self, offset: ScreenCoordinate, velocity: ScreenCoordinate, elastic_zoom: bool) -> PanStep {
        const MAX_STEP: f64 = 16.0;
        const MAX_STEPS: f64 = 100.0;
        let distance = offset.x.hypot(offset.y);
        if distance.is_nan() || distance <= 0.0 {
            return PanStep::Moved;
        }
        let before = self.view().center(WrapMode::Unwrapped);
        let steps = f64::min((distance / MAX_STEP).ceil(), MAX_STEPS);
        let step = ScreenCoordinate::new(offset.x / steps, offset.y / steps);
        let bounded = self.state.limits().bounds.is_some();

        for _ in 0..steps as u32 {
            if self.globe_on_screen() {
                if let Some(plan) = self.step_globe_pan(&step, velocity, elastic_zoom) {
                    return PanStep::Bounced(plan);
                }
                continue;
            }
            let center = self.state.view().padding().center_in(self.state.view().size());
            let point = ScreenCoordinate::new(center.x - step.x, center.y - step.y);
            let unwrapped = match self.center_panning_on_plane(&point, &center, self.view().center_altitude()) {
                Ok(lat_lng) => lat_lng,
                Err(e) => {
                    tracing::error!(target: log_target::GENERAL, error = %e.message, "Stopping a momentum step that has no location");
                    break;
                }
            };
            let target = if bounded { unwrapped } else { self.view().world().wrap(unwrapped) };
            self.set_physics_lat_lng_zoom(target, self.view().zoom(), ElasticAxes { zoom: elastic_zoom, pan: false });
            if let Some(plan) = self.pan_wall_spring(&unwrapped, velocity) {
                return PanStep::Bounced(plan);
            }
        }
        if self.view().center(WrapMode::Unwrapped) == before { PanStep::Stopped } else { PanStep::Moved }
    }

    fn glide_turn(&self, anchor: Option<ScreenCoordinate>, total: &ScreenCoordinate) -> Option<GlideTurn> {
        let view = self.view();
        let length = total.x.hypot(total.y);
        if !self.globe_on_screen() || !self.is_globe_trackball() || length.is_nan() || length <= 0.0 {
            return None;
        }
        let height = anchor.map_or(view.center_altitude(), |anchor| self.anchor_height(&anchor, &anchor));
        let turn = VerticalPerspectiveProjection::drag_turn(
            view,
            anchor.as_ref(),
            &ScreenCoordinate::new(total.x / length, total.y / length),
            height,
        )?;
        Some(GlideTurn { turn, radius: self.globe_radius_pixels() })
    }

    fn globe_radius_pixels(&self) -> f64 {
        VerticalPerspectiveProjection::globe_radius_pixels(
            world_size(self.view().scale()),
            self.view().center(WrapMode::Unwrapped).latitude(),
        )
    }

    fn step_glide_turn(
        &mut self,
        turn: &GlideTurn,
        pixels: f64,
        velocity: ScreenCoordinate,
        elastic_zoom: bool,
    ) -> PanStep {
        let angle = pixels * turn.turn.radians_per_pixel * turn.radius / self.globe_radius_pixels();
        if !angle.is_finite() {
            return PanStep::Stopped;
        }
        let before = (self.view().center(WrapMode::Unwrapped), self.view().bearing_rad());
        let camera = VerticalPerspectiveProjection::turn_camera(self.state.view(), &turn.turn, angle);
        self.set_globe_center_and_bearing(&camera.center, Some(camera.bearing), elastic_zoom);
        if let Some(plan) = self.pan_wall_spring(&camera.center, velocity) {
            return PanStep::Bounced(plan);
        }
        if (self.view().center(WrapMode::Unwrapped), self.view().bearing_rad()) == before {
            PanStep::Stopped
        } else {
            PanStep::Moved
        }
    }

    fn step_globe_pan(
        &mut self,
        step: &ScreenCoordinate,
        velocity: ScreenCoordinate,
        elastic_zoom: bool,
    ) -> Option<PanSpringPlan> {
        let view = self.state.view();
        let view_center = view.padding().center_in(view.size());
        let height = view.center_altitude();
        let (center, bearing) = if self.is_globe_trackball() {
            let drag = VerticalPerspectiveProjection::drag_camera(view, &view_center, step, height);
            (drag.center, Some(drag.bearing))
        } else {
            (VerticalPerspectiveProjection::drag_center(view, &view_center, step, height), None)
        };
        self.set_globe_center_and_bearing(&center, bearing, elastic_zoom);
        self.pan_wall_spring(&center, velocity)
    }

    fn set_globe_center_and_bearing(&mut self, center: &LatLng, bearing: Option<f64>, elastic_zoom: bool) {
        let elastic = ElasticAxes { zoom: elastic_zoom, pan: false };
        let sample = CameraPlacement {
            lat_lng_zoom: Some(self.state.globe_position(*center, elastic)),
            bearing: bearing.map(mln_style::math::deg2rad),
            ..Default::default()
        };
        self.apply_frame(
            sample,
            PlacePolicy { elastic, settling_limits: false, enforce_pitch: false, enforce_bearing: false },
            None,
        );
    }
}
