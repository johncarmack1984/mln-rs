//! Post-gesture physics tracks: velocity glides, elastic rubber-banding and
//! spring-back, wall-cushioning, and target snaps.

use std::f64::consts::PI;
use std::time::Duration;

use mln_style::constants::DEFAULT_TRANSITION_EASE;
use mln_style::geo::{LatLng, UnwrappedLatLng, WrapMode};
use mln_style::time::Instant;
use mln_style::unitbezier::UnitBezier;

use super::gesture::GestureSerial;
use super::motion::{AnchorHold, Track, TrackKind};
use super::{BEARING, CENTER, CameraCommandId, PITCH, Transform, TransformEvent, ZOOM, nanos_from_secs};
use crate::camera::constraints::{
    AxisDomain, AxisSpringPlan, PanSpace, PanSpringPlan, PeriodicGrid, ReleaseSprings, bearing_lock_axis, coast_axis,
    pitch_axis, zoom_axis,
};
use crate::camera::transform_state::{AxisRegimes, Regime};
use crate::camera::vertical_perspective_projection::GlobeTurn;
use crate::camera::{
    AnchoredMomentum, AnimationOptions, CameraMomentum, CameraPlacement, CameraVelocity, MomentumDecay,
    MomentumDecayModel, MomentumEasing, MomentumGlide, MomentumSnap, TransformState, TransitionOutcome,
    VerticalPerspectiveProjection,
};
use crate::geo::{ScreenCoordinate, world_size};
use crate::gestures::Axis;
use crate::log_target;
use crate::map::events::{CameraChange, CameraChangeMode, CameraChangeSource, CameraParts};

#[derive(Clone, Copy, Default)]
pub(super) struct GlidePlan {
    pub(super) distance: f64,
    pub(super) duration: Duration,
    rate: f64,
    pub(super) easing: Option<MomentumEasing>,
}

impl GlidePlan {
    pub(super) fn plan(speed: f64, decay: &MomentumDecay) -> Option<Self> {
        if decay.validate().is_err() || speed.is_nan() || speed <= 0.0 || speed < decay.min_speed {
            return None;
        }
        let speed = speed.min(decay.max_speed);
        let (distance, seconds, rate, easing) = match decay.model {
            MomentumDecayModel::Friction { half_life, stop_speed } => {
                let rate = std::f64::consts::LN_2 / half_life.as_secs_f64();
                let speed = speed.min(stop_speed + rate * decay.max_distance);
                if speed <= stop_speed {
                    return None;
                }
                ((speed - stop_speed) / rate, (speed / stop_speed).ln() / rate, rate, None)
            }
            MomentumDecayModel::Curve { reference_speed, duration, exponent, easing } => {
                let slope = easing.y1 / easing.x1;
                let secs = |v: f64| duration.as_secs_f64() * (v / reference_speed).powf(exponent);
                let dist = |v: f64| v * secs(v) / slope;
                let speed = if dist(speed) > decay.max_distance {
                    speed * (decay.max_distance / dist(speed)).powf(1.0 / (1.0 + exponent))
                } else {
                    speed
                };
                (dist(speed), secs(speed), 0.0, Some(easing))
            }
        };
        if !distance.is_finite() || distance <= 0.0 {
            return None;
        }
        let duration = nanos_from_secs(seconds).filter(|d| !d.is_zero())?;
        Some(Self { distance, duration, rate, easing })
    }

    fn scalar(glide: &MomentumGlide<f64>) -> Option<(Self, f64)> {
        let plan = Self::plan(glide.velocity.abs(), &glide.decay)?;
        Some((plan, plan.distance.copysign(glide.velocity)))
    }

    fn pan(glide: &MomentumGlide<ScreenCoordinate>) -> Option<(Self, ScreenCoordinate)> {
        let v = glide.velocity;
        let speed = v.x.hypot(v.y);
        let plan = Self::plan(speed, &glide.decay)?;
        let s = plan.distance / speed;
        Some((plan, ScreenCoordinate::new(v.x * s, v.y * s)))
    }

    fn progress(&self, elapsed: Duration) -> f64 {
        if elapsed >= self.duration {
            return 1.0;
        }
        if elapsed.is_zero() {
            return 0.0;
        }
        let (t, total) = (elapsed.as_secs_f64(), self.duration.as_secs_f64());
        match self.easing {
            None => (-self.rate * t).exp_m1() / (-self.rate * total).exp_m1(),
            Some(e) => UnitBezier::new(e.x1, e.y1, e.x2, e.y2).solve(t / total, 1e-6),
        }
    }

    pub(super) fn speed(&self, elapsed: Duration) -> f64 {
        if elapsed >= self.duration {
            return 0.0;
        }
        let (t, total) = (elapsed.as_secs_f64(), self.duration.as_secs_f64());
        let Some(e) = self.easing else {
            return self.rate * (-self.rate * t).exp() / -(-self.rate * total).exp_m1();
        };
        let ease = UnitBezier::new(e.x1, e.y1, e.x2, e.y2);
        let p = ease.solve_curve_x(t / total, 1e-6).max(1e-6);
        let cy = 3.0 * e.y1;
        let by = 3.0 * (e.y2 - e.y1) - cy;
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
    PeriodicGrid::new(snap.spacing, snap.offset, circular)
        .map(|g| g.nearest_delta(value))
        .filter(|d| d.abs() <= snap.tolerance)
        .unwrap_or(0.0)
}

impl Axis {
    fn field(self) -> u16 {
        [ZOOM, BEARING, PITCH][self.index()]
    }

    fn part(self) -> CameraParts {
        CameraParts {
            pan: false,
            zoom: matches!(self, Self::Zoom),
            bearing: matches!(self, Self::Bearing),
            pitch: matches!(self, Self::Pitch),
        }
    }

    fn state_value(self, state: &TransformState) -> f64 {
        match self {
            Self::Zoom => state.view().zoom(),
            Self::Bearing => mln_style::math::rad2deg(state.view().bearing_rad()),
            Self::Pitch => mln_style::math::rad2deg(state.view().pitch()),
        }
    }

    fn momentum_of(self, m: &CameraMomentum) -> AnchoredMomentum {
        [m.zoom, m.bearing, m.pitch][self.index()]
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
    pub(super) axis: Axis,
    pub(super) phase: ScalarPhase,
    pub(super) anchor: Option<ScreenCoordinate>,
    pub(super) snap: Option<MomentumSnap>,
}

enum StepResult<P> {
    Moved,
    Stopped,
    Bounced(P),
}

impl Transform {
    // MARK: Elastic queries & rubber-band stepping

    pub(super) fn elastic_zoom_axis(&self, latitude: f64) -> AxisDomain {
        zoom_axis(&self.state, latitude, self.view().is_globe(), false)
    }

    pub(super) fn elastic_pitch_axis(&self, zoom: f64, latitude: f64, globe: bool) -> AxisDomain {
        pitch_axis(&self.state, zoom, latitude, globe)
    }

    #[must_use]
    pub(super) fn has_elastic_spring(&self) -> bool {
        self.tracks.iter().any(|t| !t.finished && t.is_spring())
    }

    #[must_use]
    pub(super) fn elastic_regimes(&self) -> AxisRegimes {
        let mut r = AxisRegimes::RESTING;
        for t in &self.tracks {
            if t.finished {
                continue;
            }
            match t.kind {
                TrackKind::PanSpring { .. } => r.pan = Regime::Elastic,
                TrackKind::Scalar(ScalarTrack { axis: Axis::Zoom, phase: ScalarPhase::Spring { .. }, .. }) => {
                    r.zoom = Regime::Elastic;
                }
                TrackKind::Scalar(ScalarTrack { axis: Axis::Bearing, phase: ScalarPhase::Spring { .. }, .. }) => {
                    r.bearing = Regime::Elastic;
                }
                TrackKind::Scalar(ScalarTrack { axis: Axis::Pitch, phase: ScalarPhase::Spring { .. }, .. }) => {
                    r.pitch = Regime::Elastic;
                }
                _ => {}
            }
        }
        if !self.gesture.is_active() {
            return r;
        }
        let e = self.state.limits().elasticity;
        let center = self.view().center(WrapMode::Unwrapped);
        let (lat, zoom, globe) = (center.latitude(), self.view().zoom(), self.view().is_globe());
        if r.pan == Regime::Resting && e.pan.is_enabled() {
            let space = PanSpace::for_pose(zoom, lat, globe);
            if space.coords(&self.state, &center).is_some_and(|(u, v)| {
                let (ua, va) = space.axes(&self.state);
                ua.is_some_and(|a| a.is_overscrolled(u)) || va.is_some_and(|a| a.is_overscrolled(v))
            }) {
                r.pan = Regime::Elastic;
            }
        }
        if r.zoom == Regime::Resting && e.zoom.is_enabled() && self.elastic_zoom_axis(lat).is_overscrolled(zoom) {
            r.zoom = Regime::Elastic;
        }
        if r.pitch == Regime::Resting
            && e.pitch.is_enabled()
            && self.elastic_pitch_axis(zoom, lat, globe).is_overscrolled(self.view().pitch())
        {
            r.pitch = Regime::Elastic;
        }
        if r.bearing == Regime::Resting
            && e.bearing.is_enabled()
            && self.bearing_latch.is_locked()
            && !self.has_bearing_return_transition()
            && self.state.limits().bearing.locked_bearing().is_some_and(|locked_deg| {
                let off =
                    mln_style::math::wrap(self.view().bearing_rad() - mln_style::math::deg2rad(locked_deg), -PI, PI);
                bearing_lock_axis(&self.state).is_overscrolled(off) && off.abs() < e.bearing.max_overscroll_rad()
            })
        {
            r.bearing = Regime::Elastic;
        }
        r
    }

    #[must_use]
    pub(super) fn regimes(&self) -> AxisRegimes {
        if self.is_settling_limits() { AxisRegimes::EXEMPT } else { self.elastic_regimes() }
    }

    pub(super) fn elastic_step_pan(&self, raw_center: LatLng) -> (LatLng, bool) {
        if !self.state.limits().elasticity.pan.is_enabled() {
            let target = if self.view().is_globe() {
                self.state.constrained_center(&raw_center, self.view().zoom())
            } else {
                raw_center
            };
            return (target, false);
        }
        let (cur, globe) = (self.view().center(WrapMode::Unwrapped), self.view().is_globe());
        let space = PanSpace::for_pose(self.view().zoom(), cur.latitude(), globe);
        let (Some((cu, cv)), Some((ru, rv))) =
            (space.coords(&self.state, &cur), space.coords(&self.state, &raw_center))
        else {
            return (raw_center, false);
        };
        let du = if globe { mln_style::math::wrap(ru - cu, -180.0, 180.0) } else { ru - cu };
        let (ua, va) = space.axes(&self.state);
        let next_u = ua.map_or(cu + du, |a| a.step(cu, du));
        let next_v = va.map_or(cv + (rv - cv), |a| a.step(cv, rv - cv));
        let over = ua.is_some_and(|a| a.is_overscrolled(next_u)) || va.is_some_and(|a| a.is_overscrolled(next_v));
        (space.unproject(&self.state, next_u, next_v), over)
    }

    pub(super) fn elastic_step_zoom(&self, zoom_delta: f64) -> f64 {
        self.elastic_zoom_axis(self.view().center(WrapMode::Unwrapped).latitude()).step(self.view().zoom(), zoom_delta)
    }

    pub(super) fn elastic_step_pitch(&self, pitch_delta_deg: f64, resolved_zoom: f64) -> f64 {
        let lat = self.view().center(WrapMode::Unwrapped).latitude();
        mln_style::math::rad2deg(
            self.elastic_pitch_axis(resolved_zoom, lat, self.is_globe_at_zoom(resolved_zoom))
                .step(self.view().pitch(), mln_style::math::deg2rad(pitch_delta_deg)),
        )
    }

    pub(super) fn elastic_step_bearing(&self, bearing_delta_deg: f64, locked_deg: f64) -> Option<f64> {
        let cfg = self.state.limits().elasticity.bearing;
        if !cfg.is_enabled() {
            return None;
        }
        let offset = mln_style::math::wrap(self.view().bearing_rad() - mln_style::math::deg2rad(locked_deg), -PI, PI);
        (offset.abs() < cfg.max_overscroll_rad()).then(|| {
            locked_deg
                + mln_style::math::rad2deg(
                    bearing_lock_axis(&self.state).step(offset, mln_style::math::deg2rad(bearing_delta_deg)),
                )
        })
    }

    pub(super) fn elastic_release_springs(&self, momentum: Option<&CameraMomentum>, cancel: bool) -> ReleaseSprings {
        let e = self.state.limits().elasticity;
        let cur = self.view().center(WrapMode::Unwrapped);
        let zoom = self.view().zoom();
        let mut springs = ReleaseSprings::default();
        let scalar_vel = |axis: Axis| -> f64 {
            if cancel { 0.0 } else { momentum.and_then(|m| axis.momentum_of(m).glide).map_or(0.0, |g| g.velocity) }
        };

        if e.zoom.is_enabled() {
            springs.scalars[0] = self.elastic_zoom_axis(cur.latitude()).spring_from_release(
                zoom,
                scalar_vel(Axis::Zoom),
                e.zoom.spring(),
            );
        }
        let rest_zoom = springs.scalars[0].map_or(zoom, |z| z.rest);
        let rest_globe = self.is_globe_at_zoom(rest_zoom);

        if e.pan.is_enabled() {
            let space = PanSpace::for_pose(rest_zoom, cur.latitude(), rest_globe);
            if let Some((cu, cv)) = space.coords(&self.state, &cur) {
                let (ua, va) = space.axes(&self.state);
                let (u_eps, v_eps) = space.eps();
                let v_scr = if cancel {
                    ScreenCoordinate::new(0.0, 0.0)
                } else {
                    momentum.and_then(|m| m.pan.as_ref()).map_or(ScreenCoordinate::new(0.0, 0.0), |g| g.velocity)
                };
                let (vu, vv) = space.velocity(self.view(), v_scr);
                let sp = e.pan.spring();
                let (up, vp) = (
                    ua.and_then(|a| a.spring_from_release(cu, vu, sp)),
                    va.and_then(|a| a.spring_from_release(cv, vv, sp)),
                );
                if up.is_some() || vp.is_some() {
                    springs.pan = Some(PanSpringPlan {
                        space,
                        u: up.unwrap_or_else(|| coast_axis(cu, vu, ua, sp, u_eps)),
                        v: vp.unwrap_or_else(|| coast_axis(cv, vv, va, sp, v_eps)),
                    });
                }
            }
        }

        let rest_lat = springs.pan.map_or(cur.latitude(), |p| p.rest_center(&self.state).latitude());
        if e.pitch.is_enabled() {
            let v = mln_style::math::deg2rad(scalar_vel(Axis::Pitch));
            springs.scalars[2] = self.elastic_pitch_axis(rest_zoom, rest_lat, rest_globe).spring_from_release(
                self.view().pitch(),
                v,
                e.pitch.spring(),
            );
        }
        if e.bearing.is_enabled()
            && self.bearing_latch.is_locked()
            && !self.has_bearing_return_transition()
            && let Some(locked_deg) = self.state.limits().bearing.locked_bearing()
        {
            let locked_rad = mln_style::math::deg2rad(locked_deg);
            let offset = mln_style::math::wrap(self.view().bearing_rad() - locked_rad, -PI, PI);
            if offset.abs() < e.bearing.max_overscroll_rad()
                && let Some(mut plan) = bearing_lock_axis(&self.state).spring_from_release(
                    offset,
                    mln_style::math::deg2rad(scalar_vel(Axis::Bearing)),
                    e.bearing.spring(),
                )
            {
                plan.rest += locked_rad;
                plan.phys_min += locked_rad;
                plan.phys_max += locked_rad;
                springs.scalars[1] = Some(plan);
            }
        }
        springs
    }

    fn pan_wall_spring(&self, raw_center: &LatLng, velocity_screen: ScreenCoordinate) -> Option<PanSpringPlan> {
        let cfg = self.state.limits().elasticity.pan;
        if !cfg.is_enabled() {
            return None;
        }
        let (globe, cur) = (self.view().is_globe(), self.view().center(WrapMode::Unwrapped));
        let raw = if globe { self.state.bounds_copy(raw_center).unwrapped() } else { *raw_center };
        let space = PanSpace::for_pose(self.view().zoom(), cur.latitude(), globe);
        let ((cu, cv), (ru, rv)) = (space.coords(&self.state, &cur)?, space.coords(&self.state, &raw)?);
        let ((ua, va), (vu, vv)) = (space.axes(&self.state), space.velocity(self.view(), velocity_screen));
        let sp = cfg.spring();
        let (uw, vw) = (
            ua.and_then(|a| a.spring_from_wall_hit(ru, cu, vu, sp)),
            va.and_then(|a| a.spring_from_wall_hit(rv, cv, vv, sp)),
        );
        if uw.is_none() && vw.is_none() {
            return None;
        }
        let (u_eps, v_eps) = space.eps();
        Some(PanSpringPlan {
            space,
            u: uw.unwrap_or_else(|| coast_axis(cu, vu, ua, sp, u_eps)),
            v: vw.unwrap_or_else(|| coast_axis(cv, vv, va, sp, v_eps)),
        })
    }

    // MARK: Momentum & elastic release submission

    #[cfg(test)]
    pub(crate) fn start_momentum(&mut self, options: &CameraMomentum, animation: &AnimationOptions) -> CameraCommandId {
        self.command(|transform, cmd| {
            transform.start_momentum_now(cmd.id, options, &ReleaseSprings::default(), animation, None);
        })
    }

    pub(super) fn start_momentum_now(
        &mut self,
        id: Option<CameraCommandId>,
        options: &CameraMomentum,
        springs: &ReleaseSprings,
        animation: &AnimationOptions,
        gesture: Option<GestureSerial>,
    ) {
        let change_of = |mode, parts| CameraChange { mode, source: CameraChangeSource::Momentum, parts };
        let (mut moving, mut settling) = (0u16, 0u16);
        let (mut moving_parts, mut settling_parts) = (CameraParts::default(), CameraParts::default());
        let mut planned: Vec<(u16, u16, TrackKind)> = Vec::new();
        let mut immediate_pan = None;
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
            let f = if turn.is_some() { CENTER | BEARING } else { CENTER };
            planned.push((f, f, TrackKind::PanGlide { glide, applied: 0.0, total, turn }));
            moving |= f;
            moving_parts.pan = true;
        }

        let mut instant = true;
        let mut immediate_scalars = [None; 3];
        let mut instant_snaps = [None; 3];

        for axis in Axis::ALL {
            let AnchoredMomentum { glide, anchor, snap } = axis.momentum_of(options);
            let (part, field, idx) = (axis.part(), axis.field(), axis.index());
            if let Some(plan) = springs.scalars[idx] {
                let eff = if pan_is_spring { None } else { anchor.or(self.gesture.elastic_anchor) };
                let f = field | if eff.is_some() { CENTER } else { 0 };
                if plan.duration.is_zero() {
                    immediate_scalars[idx] = Some((plan.rest, eff));
                    settling |= f;
                    settling_parts = settling_parts | part;
                } else {
                    planned.push((
                        f,
                        f,
                        TrackKind::Scalar(ScalarTrack {
                            axis,
                            phase: ScalarPhase::Spring { plan, start: Duration::ZERO },
                            anchor: eff,
                            snap: None,
                        }),
                    ));
                    moving |= f;
                    moving_parts = moving_parts | part;
                }
                continue;
            }
            let eff = if pan_is_spring { None } else { anchor };
            let f = field | if eff.is_some() { CENTER } else { 0 };
            if let Some((glide, total)) = glide.as_ref().and_then(GlidePlan::scalar) {
                planned.push((
                    f,
                    f,
                    TrackKind::Scalar(ScalarTrack {
                        axis,
                        phase: ScalarPhase::Glide { glide, total, applied: 0.0 },
                        anchor: eff,
                        snap,
                    }),
                ));
                moving |= f;
                moving_parts = moving_parts | part;
                if let Some(snap) = snap {
                    settling |= f;
                    settling_parts = settling_parts | part;
                    instant &= snap.duration == Duration::ZERO;
                }
            } else if let Some(snap) = snap
                && snap_delta(axis.state_value(&self.state), &snap, axis.circular()) != 0.0
            {
                settling |= f;
                settling_parts = settling_parts | part;
                if snap.duration == Duration::ZERO {
                    instant_snaps[idx] = Some((snap, eff));
                } else {
                    instant = false;
                    planned.push((
                        f,
                        0,
                        TrackKind::Scalar(ScalarTrack {
                            axis,
                            phase: ScalarPhase::PendingSnap,
                            anchor: eff,
                            snap: Some(snap),
                        }),
                    ));
                }
            }
        }

        let apply_immediate_springs = |t: &mut Self| {
            if immediate_pan.is_some() || immediate_scalars.iter().any(Option::is_some) {
                t.begin_placement();
            }
            if let Some(center) = immediate_pan {
                let z_sp = t.regimes().zoom == Regime::Elastic;
                let zoom = if t.view().is_globe() && !z_sp {
                    t.view().zoom_at_latitude(center.latitude())
                } else {
                    t.view().zoom()
                };
                t.set_physics_lat_lng_zoom(center, zoom, z_sp, false);
            }
            for axis in Axis::ALL {
                if let Some((rest, anchor)) = immediate_scalars[axis.index()] {
                    let r = t.regimes();
                    t.place_scalar(
                        axis,
                        rest,
                        anchor,
                        t.physics_regimes(axis != Axis::Zoom && r.zoom == Regime::Elastic, r.pan == Regime::Elastic),
                    );
                }
            }
        };

        let start = self.now();
        if moving == 0 && (settling == 0 || instant) {
            if settling != 0 {
                let (groups, interrupted) = self.release_fields(settling);
                self.update_movement_flags();
                self.finish_groups(groups, interrupted);
                self.emit(TransformEvent::CameraWillChange(change_of(CameraChangeMode::Immediate, settling_parts)));
                self.begin_placement();
                apply_immediate_springs(self);
                for axis in Axis::ALL {
                    if let Some((snap, anchor)) = instant_snaps[axis.index()] {
                        self.step_scalar(
                            axis,
                            snap_delta(axis.state_value(&self.state), &snap, axis.circular()),
                            None,
                            anchor,
                        );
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

        for axis in Axis::ALL {
            if let Some((snap, anchor)) = instant_snaps[axis.index()] {
                let f = axis.field() | if anchor.is_some() { CENTER } else { 0 };
                planned.push((
                    f,
                    0,
                    TrackKind::Scalar(ScalarTrack { axis, phase: ScalarPhase::PendingSnap, anchor, snap: Some(snap) }),
                ));
            }
        }
        let change = change_of(CameraChangeMode::Animated, moving_parts | settling_parts);
        let (finished_groups, interrupted) = self.release_fields(moving | settling);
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
        apply_immediate_springs(self);
        self.update_movement_flags();
        self.finish_groups(finished_groups, interrupted);
        self.emit(TransformEvent::CameraWillChange(change));
    }

    // MARK: Physics track stepping

    pub(super) fn step_physics_track(&mut self, index: usize, now: Option<Instant>) {
        let elapsed = self.tracks[index].elapsed(now);
        self.tracks[index].last_elapsed = elapsed;

        match self.tracks[index].kind {
            TrackKind::Path(_) => {}
            TrackKind::PanGlide { glide, mut applied, total, turn } => {
                let (fraction, done) = glide.advance(elapsed, &mut applied);
                let speed = glide.speed(elapsed);
                let velocity = ScreenCoordinate::new(total.x * speed, total.y * speed);
                let step = if fraction == 0.0 {
                    StepResult::Moved
                } else {
                    let ez = self.regimes().zoom == Regime::Elastic;
                    match turn {
                        Some(turn) if self.globe_on_screen() => {
                            self.step_glide_turn(&turn, glide.distance * fraction, velocity, ez)
                        }
                        _ => self.step_pan(ScreenCoordinate::new(total.x * fraction, total.y * fraction), velocity, ez),
                    }
                };
                match step {
                    StepResult::Moved => {
                        if fraction != 0.0 {
                            self.clamp_physics_limits();
                        }
                        if done {
                            self.tracks[index].finished = true;
                        } else {
                            self.tracks[index].kind = TrackKind::PanGlide { glide, applied, total, turn };
                        }
                    }
                    StepResult::Stopped => self.tracks[index].finished = true,
                    StepResult::Bounced(plan) => {
                        self.tracks[index].fields = CENTER;
                        self.tracks[index].coupled_fields = CENTER;
                        self.tracks[index].moving_fields |= CENTER;
                        self.tracks[index].kind = TrackKind::PanSpring { plan, start: elapsed };
                        for other in &mut self.tracks {
                            if matches!(other.kind, TrackKind::Scalar(_)) {
                                other.fields &= !CENTER;
                                other.coupled_fields = other.fields;
                            }
                        }
                        self.clamp_physics_limits();
                    }
                }
            }
            TrackKind::PanSpring { plan, start } => {
                let t = elapsed.saturating_sub(start).as_secs_f64();
                let finished = now.is_none() || t >= plan.duration().as_secs_f64();
                let center = plan.sample(&self.state, t, finished);
                if finished {
                    self.tracks[index].finished = true;
                }
                let r = self.regimes();
                let ez = r.zoom == Regime::Elastic;
                let zoom = if self.view().is_globe() && !ez {
                    self.view().zoom_at_latitude(center.latitude())
                } else {
                    self.view().zoom()
                };
                self.set_physics_lat_lng_zoom(center, zoom, ez, r.pan == Regime::Elastic || ez);
                self.clamp_physics_limits();
            }
            TrackKind::Scalar(mut scalar) => {
                let anchor = (self.tracks[index].fields & CENTER != 0).then_some(scalar.anchor).flatten();
                let mut became_idle = false;
                match scalar.phase {
                    ScalarPhase::Glide { glide, total, mut applied } => {
                        let (fraction, done) = glide.advance(elapsed, &mut applied);
                        let step = if fraction == 0.0 {
                            StepResult::Moved
                        } else {
                            self.step_scalar(scalar.axis, total * fraction, Some(total * glide.speed(elapsed)), anchor)
                        };
                        match step {
                            StepResult::Moved if !done => scalar.phase = ScalarPhase::Glide { glide, total, applied },
                            StepResult::Moved | StepResult::Stopped => became_idle = true,
                            StepResult::Bounced(plan) => {
                                scalar.phase = ScalarPhase::Spring { plan, start: elapsed };
                                scalar.snap = None;
                                self.tracks[index].moving_fields |= self.tracks[index].fields;
                            }
                        }
                    }
                    ScalarPhase::Spring { plan, start } => {
                        let t = elapsed.saturating_sub(start).as_secs_f64();
                        let finished = now.is_none() || t >= plan.duration.as_secs_f64();
                        if finished {
                            self.tracks[index].finished = true;
                        }
                        let r = self.regimes();
                        self.place_scalar(
                            scalar.axis,
                            plan.sample(t, finished),
                            anchor,
                            self.physics_regimes(r.zoom == Regime::Elastic, r.pan == Regime::Elastic),
                        );
                    }
                    ScalarPhase::Snap { delta, start, mut applied } => {
                        let Some(MomentumSnap { duration: dur, .. }) = scalar.snap else {
                            self.tracks[index].finished = true;
                            self.tracks[index].kind = TrackKind::Scalar(scalar);
                            return;
                        };
                        let t = if dur.is_zero() || now.is_none() {
                            1.0
                        } else {
                            mln_style::math::clamp_f64(elapsed.saturating_sub(start).div_duration_f64(dur), 0.0, 1.0)
                        };
                        let eased = if t >= 1.0 { 1.0 } else { DEFAULT_TRANSITION_EASE.solve(t, 0.001) };
                        let fraction = eased - std::mem::replace(&mut applied, eased);
                        let moved = fraction == 0.0
                            || matches!(
                                self.step_scalar(scalar.axis, delta * fraction, None, anchor),
                                StepResult::Moved
                            );
                        if t >= 1.0 || !moved {
                            self.tracks[index].finished = true;
                        } else {
                            scalar.phase = ScalarPhase::Snap { delta, start, applied };
                        }
                    }
                    ScalarPhase::PendingSnap => became_idle = true,
                }
                if became_idle {
                    if let Some(snap) = scalar.snap.take() {
                        let delta = snap_delta(scalar.axis.state_value(&self.state), &snap, scalar.axis.circular());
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

    fn physics_regimes(&self, zoom_elastic: bool, pan_elastic: bool) -> AxisRegimes {
        AxisRegimes {
            pan: if pan_elastic { Regime::Elastic } else { Regime::Resting },
            zoom: if zoom_elastic { Regime::Elastic } else { Regime::Resting },
            pitch: self.regimes().pitch,
            bearing: Regime::Elastic,
        }
    }

    fn set_physics_lat_lng_zoom(&mut self, center: LatLng, zoom: f64, zoom_elastic: bool, pan_elastic: bool) {
        let regimes = self.physics_regimes(zoom_elastic, pan_elastic);
        self.apply_frame(
            CameraPlacement { lat_lng_zoom: Some((UnwrappedLatLng::as_given(center), zoom)), ..Default::default() },
            regimes,
            None,
            None,
        );
    }

    fn place_scalar(&mut self, axis: Axis, value: f64, anchor: Option<ScreenCoordinate>, regimes: AxisRegimes) {
        let anchor = anchor
            .and_then(|p| {
                self.resolve_conditioned_anchor(p, axis == Axis::Zoom, axis == Axis::Bearing, axis == Axis::Pitch)
            })
            .map(|(screen, location, height)| (AnchorHold { screen, location, height }, None));
        let mut sample = CameraPlacement::default();
        match axis {
            Axis::Zoom => sample.lat_lng_zoom = Some((self.view().center_unwrapped(), value)),
            Axis::Bearing => sample.bearing = Some(mln_style::math::wrap(value, -PI, PI)),
            Axis::Pitch => sample.pitch = Some(value),
        }
        self.apply_frame(sample, regimes, None, anchor);
        self.clamp_physics_limits();
    }

    fn clamp_physics_limits(&mut self) {
        let regimes = self.regimes();
        if self.state.reproject(self.projection_at(self.view().zoom())) {
            self.state.clamp_orientation(regimes, Some(self.bearing_latch));
        }
        self.latch_bearing_lock();
    }

    fn step_scalar(
        &mut self,
        axis: Axis,
        delta: f64,
        wall_velocity: Option<f64>,
        anchor: Option<ScreenCoordinate>,
    ) -> StepResult<AxisSpringPlan> {
        let r = self.regimes();
        let regimes = self.physics_regimes(r.zoom == Regime::Elastic, r.pan == Regime::Elastic);
        if axis == Axis::Bearing {
            if !self.bearing_latch.is_locked() {
                self.place_scalar(axis, self.view().bearing_rad() + mln_style::math::deg2rad(delta), anchor, regimes);
            }
            return StepResult::Moved;
        }
        let is_zoom = axis == Axis::Zoom;
        let before = if is_zoom { self.view().zoom() } else { self.view().pitch() };
        let raw = before + if is_zoom { delta } else { mln_style::math::deg2rad(delta) };
        let target = if is_zoom {
            self.elastic_zoom_axis(self.view().center_unwrapped().latitude()).clamp_resting(raw)
        } else {
            mln_style::math::clamp_f64(raw, self.state.limits().min_pitch, self.state.max_pitch_now())
        };
        if is_zoom || target != before {
            let step_regimes = if is_zoom { self.physics_regimes(false, r.pan == Regime::Elastic) } else { regimes };
            self.place_scalar(axis, target, anchor, step_regimes);
        }
        if let Some(vel) = wall_velocity {
            let lat = self.view().center(WrapMode::Unwrapped).latitude();
            let (enabled, dom, cur, v_in, sp) = if is_zoom {
                let c = self.state.limits().elasticity.zoom;
                (c.is_enabled(), self.elastic_zoom_axis(lat), self.view().zoom(), vel, c.spring())
            } else {
                let c = self.state.limits().elasticity.pitch;
                (
                    c.is_enabled(),
                    self.elastic_pitch_axis(self.view().zoom(), lat, self.view().is_globe()),
                    self.view().pitch(),
                    mln_style::math::deg2rad(vel),
                    c.spring(),
                )
            };
            if enabled && let Some(plan) = dom.spring_from_wall_hit(raw, cur, v_in, sp) {
                return StepResult::Bounced(plan);
            }
        }
        let after = if is_zoom { self.view().zoom() } else { self.view().pitch() };
        if after == before { StepResult::Stopped } else { StepResult::Moved }
    }

    fn step_pan(
        &mut self,
        offset: ScreenCoordinate,
        velocity: ScreenCoordinate,
        elastic_zoom: bool,
    ) -> StepResult<PanSpringPlan> {
        const MAX_STEP: f64 = 16.0;
        const MAX_STEPS: f64 = 100.0;
        let distance = offset.x.hypot(offset.y);
        if distance.is_nan() || distance <= 0.0 {
            return StepResult::Moved;
        }
        let before = self.view().center(WrapMode::Unwrapped);
        let steps = f64::min((distance / MAX_STEP).ceil(), MAX_STEPS);
        let step = ScreenCoordinate::new(offset.x / steps, offset.y / steps);
        let bounded = self.state.limits().bounds.is_some();

        for _ in 0..steps as u32 {
            if self.globe_on_screen() {
                if let Some(plan) = self.step_globe_pan(&step, velocity, elastic_zoom) {
                    return StepResult::Bounced(plan);
                }
                continue;
            }
            let center = self.view().padding().center_in(self.view().size());
            let pt = ScreenCoordinate::new(center.x - step.x, center.y - step.y);
            let unwrapped = match self.center_panning_on_plane(&pt, &center, self.view().center_altitude()) {
                Ok(ll) => ll,
                Err(e) => {
                    tracing::error!(target: log_target::GENERAL, error = %e.message, "Stopping a momentum step that has no location");
                    break;
                }
            };
            let target = if bounded { unwrapped } else { self.view().world().wrap(unwrapped) };
            self.set_physics_lat_lng_zoom(target, self.view().zoom(), elastic_zoom, false);
            if let Some(plan) = self.pan_wall_spring(&unwrapped, velocity) {
                return StepResult::Bounced(plan);
            }
        }
        if self.view().center(WrapMode::Unwrapped) == before { StepResult::Stopped } else { StepResult::Moved }
    }

    fn glide_turn(&self, anchor: Option<ScreenCoordinate>, total: &ScreenCoordinate) -> Option<GlideTurn> {
        let len = total.x.hypot(total.y);
        if !self.globe_on_screen() || !self.is_globe_trackball() || len.is_nan() || len <= 0.0 {
            return None;
        }
        let height = anchor.map_or(self.view().center_altitude(), |a| self.anchor_height(&a, &a));
        let turn = VerticalPerspectiveProjection::drag_turn(
            self.view(),
            anchor.as_ref(),
            &ScreenCoordinate::new(total.x / len, total.y / len),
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
    ) -> StepResult<PanSpringPlan> {
        let angle = pixels * turn.turn.radians_per_pixel * turn.radius / self.globe_radius_pixels();
        if !angle.is_finite() {
            return StepResult::Stopped;
        }
        let before = (self.view().center(WrapMode::Unwrapped), self.view().bearing_rad());
        let camera = VerticalPerspectiveProjection::turn_camera(self.view(), &turn.turn, angle);
        self.set_globe_center_and_bearing(&camera.center, Some(camera.bearing), elastic_zoom);
        if let Some(plan) = self.pan_wall_spring(&camera.center, velocity) {
            return StepResult::Bounced(plan);
        }
        if (self.view().center(WrapMode::Unwrapped), self.view().bearing_rad()) == before {
            StepResult::Stopped
        } else {
            StepResult::Moved
        }
    }

    fn step_globe_pan(
        &mut self,
        step: &ScreenCoordinate,
        velocity: ScreenCoordinate,
        elastic_zoom: bool,
    ) -> Option<PanSpringPlan> {
        let view = self.view();
        let (vc, height) = (view.padding().center_in(view.size()), view.center_altitude());
        let (center, bearing) = if self.is_globe_trackball() {
            let drag = VerticalPerspectiveProjection::drag_camera(view, &vc, step, height);
            (drag.center, Some(drag.bearing))
        } else {
            (VerticalPerspectiveProjection::drag_center(view, &vc, step, height), None)
        };
        self.set_globe_center_and_bearing(&center, bearing, elastic_zoom);
        self.pan_wall_spring(&center, velocity)
    }

    fn set_globe_center_and_bearing(&mut self, center: &LatLng, bearing: Option<f64>, elastic_zoom: bool) {
        let regimes = self.physics_regimes(elastic_zoom, false);
        let sample = CameraPlacement {
            lat_lng_zoom: Some(self.state.globe_position(*center, regimes)),
            bearing: bearing.map(mln_style::math::deg2rad),
            ..Default::default()
        };
        self.apply_frame(sample, regimes, None, None);
    }
}
