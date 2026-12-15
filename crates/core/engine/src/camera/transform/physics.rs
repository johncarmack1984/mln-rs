//! Post-gesture physics tracks: velocity glides, elastic rubber-banding and
//! spring-back, wall-cushioning, and target snaps.

use std::f64::consts::PI;
use std::time::Duration;

use mln_style::constants::DEFAULT_TRANSITION_EASE;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::time::Instant;
use mln_style::unitbezier::UnitBezier;

use super::motion::{Frame, Track, TrackKind};
use super::{CameraCommandId, CameraFields, Transform, TransformEvent, nanos_from_secs};
use crate::camera::constraints::{
    AxisRegimes, AxisSpringPlan, PanSpace, PanSpringPlan, PeriodicGrid, Regime, ReleaseSprings, coast_axis,
};
use crate::camera::vertical_perspective_projection::GlobeTurn;
use crate::camera::{
    AnchoredMomentum, AnimationOptions, CameraAxis as Axis, CameraVelocity, Detent, GesturePhase, MercatorZoom,
    MomentumDecay, MomentumDecayModel, MomentumEasing, MomentumGlide, MomentumPlan, NotchSource, TransformState,
    TransitionOutcome, VerticalPerspectiveProjection, View,
};
use crate::geo::ScreenCoordinate;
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

fn snap_delta(value: f64, detent: &Detent, circular: bool) -> f64 {
    PeriodicGrid::new(detent.spacing, detent.offset, circular)
        .map(|g| g.nearest_delta(value))
        .filter(|d| d.abs() <= detent.snap_tolerance)
        .unwrap_or(0.0)
}

impl Axis {
    fn field(self) -> CameraFields {
        [CameraFields::ZOOM, CameraFields::BEARING, CameraFields::PITCH][self.index()]
    }

    fn part(self) -> CameraParts {
        CameraParts {
            pan: false,
            zoom: matches!(self, Self::Zoom),
            bearing: matches!(self, Self::Bearing),
            pitch: matches!(self, Self::Pitch),
        }
    }

    pub(super) fn state_value(self, state: &TransformState) -> f64 {
        match self {
            Self::Zoom => state.view().zoom(),
            Self::Bearing => mln_style::math::rad2deg(state.view().bearing_rad()),
            Self::Pitch => mln_style::math::rad2deg(state.view().pitch()),
        }
    }

    fn momentum_of(self, m: &MomentumPlan) -> AnchoredMomentum {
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
    pub(super) snap: Option<Detent>,
}

enum StepResult<P> {
    Moved,
    Stopped,
    Bounced(P),
}

impl PanSpace {
    #[must_use]
    fn velocity(self, view: &View, v_screen: ScreenCoordinate) -> (f64, f64) {
        let (sin, cos) = (-view.bearing_rad() + view.north_orientation_angle() - view.roll()).sin_cos();
        let vx_world = v_screen.x * cos + v_screen.y * sin;
        let vy_world = -v_screen.x * sin + v_screen.y * cos;
        match self {
            Self::Flat { scale } => {
                let ratio = scale / view.scale().max(1e-9);
                (-vx_world * ratio, -vy_world * ratio)
            }
            Self::Globe { lon_dpp, lat_dpp, .. } => (-vx_world * lon_dpp, vy_world * lat_dpp),
        }
    }
}

impl Transform {
    // MARK: Elastic queries & rubber-band stepping

    #[must_use]
    pub(super) fn has_elastic_spring(&self) -> bool {
        self.tracks.iter().any(Track::is_spring)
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
        let domain = self.state.domain();
        let e = self.state.limits().elasticity;
        let center = self.view().center(WrapMode::Unwrapped);
        let (lat, zoom) = (center.latitude(), self.view().mercator_zoom());
        if r.pan == Regime::Resting && e.pan.is_enabled() {
            let space = domain.pan(zoom, lat);
            if space.coords(self.view().world(), &center).is_some_and(|(u, v)| {
                let (ua, va) = space.axes(&domain, AxisRegimes::RESTING);
                ua.is_some_and(|a| a.is_overscrolled(u)) || va.is_some_and(|a| a.is_overscrolled(v))
            }) {
                r.pan = Regime::Elastic;
            }
        }
        if r.zoom == Regime::Resting && e.zoom.is_enabled() && domain.zoom(lat, false).is_overscrolled(zoom.as_f64()) {
            r.zoom = Regime::Elastic;
        }
        if r.pitch == Regime::Resting
            && e.pitch.is_enabled()
            && domain.pitch(self.view().ground_zoom()).is_overscrolled(self.view().pitch())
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
                domain.bearing_lock_axis().is_overscrolled(off) && off.abs() < e.bearing.max_overscroll_rad()
            })
        {
            r.bearing = Regime::Elastic;
        }
        r
    }

    #[must_use]
    pub(super) fn regimes(&self) -> AxisRegimes {
        self.tracks.iter().fold(self.elastic_regimes(), |regimes, track| regimes.merge(track.during()))
    }

    pub(super) fn elastic_step_pan(&self, raw_center: LatLng) -> (LatLng, bool) {
        if !self.state.limits().elasticity.pan.is_enabled() {
            return (raw_center, false);
        }
        let (cur, globe) = (self.view().center(WrapMode::Unwrapped), self.view().is_globe());
        let domain = self.state.domain();
        let space = domain.pan(self.view().mercator_zoom(), cur.latitude());
        let (Some((cu, cv)), Some((ru, rv))) =
            (space.coords(self.view().world(), &cur), space.coords(self.view().world(), &raw_center))
        else {
            return (raw_center, false);
        };
        let du = if globe { mln_style::math::wrap(ru - cu, -180.0, 180.0) } else { ru - cu };
        let (ua, va) = space.axes(&domain, AxisRegimes::RESTING);
        let next_u = ua.map_or(cu + du, |a| a.step(cu, du));
        let next_v = va.map_or(cv + (rv - cv), |a| a.step(cv, rv - cv));
        let over = ua.is_some_and(|a| a.is_overscrolled(next_u)) || va.is_some_and(|a| a.is_overscrolled(next_v));
        (space.unproject(self.view().world(), next_u, next_v), over)
    }

    pub(super) fn elastic_step_zoom(&self, zoom_delta: f64) -> f64 {
        self.state
            .domain()
            .zoom(self.view().center(WrapMode::Unwrapped).latitude(), false)
            .step(self.view().zoom(), zoom_delta)
    }

    pub(super) fn elastic_step_pitch(&self, pitch_delta_deg: f64, resolved_zoom: f64) -> f64 {
        let lat = self.view().center(WrapMode::Unwrapped).latitude();
        mln_style::math::rad2deg(
            self.state
                .domain()
                .pitch(self.state.ground_zoom_at(MercatorZoom::from_public(resolved_zoom), lat))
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
                    self.state.domain().bearing_lock_axis().step(offset, mln_style::math::deg2rad(bearing_delta_deg)),
                )
        })
    }

    pub(super) fn elastic_release_springs(&self, momentum: Option<&MomentumPlan>, cancel: bool) -> ReleaseSprings {
        let occupied =
            if cancel { self.tracks.iter().fold(CameraFields::NONE, |f, t| f | t.fields) } else { CameraFields::NONE };
        let e = self.state.limits().elasticity;
        let cur = self.view().center(WrapMode::Unwrapped);
        let zoom = self.view().zoom();
        let mut springs = ReleaseSprings::default();
        let scalar_vel = |axis: Axis| -> f64 {
            if cancel { 0.0 } else { momentum.and_then(|m| axis.momentum_of(m).glide).map_or(0.0, |g| g.velocity) }
        };

        if e.zoom.is_enabled() && !occupied.contains(CameraFields::ZOOM) {
            springs.scalars[0] = self.state.domain().zoom(cur.latitude(), false).spring_from_release(
                zoom,
                scalar_vel(Axis::Zoom),
                e.zoom.spring(),
            );
        }
        let rest_zoom = MercatorZoom::from_public(springs.scalars[0].map_or(zoom, |z| z.rest));
        let projection = self.state.projection_at(rest_zoom);

        if e.pan.is_enabled() && !occupied.contains(CameraFields::CENTER) {
            let domain = self.state.domain_for(&projection);
            let space = domain.pan(rest_zoom, cur.latitude());
            if let Some((cu, cv)) = space.coords(projection.world(), &cur) {
                let (ua, va) = space.axes(&domain, AxisRegimes::RESTING);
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

        let rest_lat = springs.pan.map_or(cur.latitude(), |p| p.rest_center(projection.world()).latitude());
        if e.pitch.is_enabled() && !occupied.contains(CameraFields::PITCH) {
            let v = mln_style::math::deg2rad(scalar_vel(Axis::Pitch));
            springs.scalars[2] = self
                .state
                .domain()
                .pitch(projection.ground_zoom(projection.apparent_zoom(rest_zoom, rest_lat)))
                .spring_from_release(self.view().pitch(), v, e.pitch.spring());
        }
        if e.bearing.is_enabled()
            && !occupied.contains(CameraFields::BEARING)
            && self.bearing_latch.is_locked()
            && !self.has_bearing_return_transition()
            && let Some(locked_deg) = self.state.limits().bearing.locked_bearing()
        {
            let locked_rad = mln_style::math::deg2rad(locked_deg);
            let offset = mln_style::math::wrap(self.view().bearing_rad() - locked_rad, -PI, PI);
            if offset.abs() < e.bearing.max_overscroll_rad()
                && let Some(mut plan) = self.state.domain().bearing_lock_axis().spring_from_release(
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
        let raw = if globe { self.state.domain().bounds_copy(*raw_center) } else { *raw_center };
        let domain = self.state.domain();
        let space = domain.pan(self.view().mercator_zoom(), cur.latitude());
        let ((cu, cv), (ru, rv)) = (space.coords(self.view().world(), &cur)?, space.coords(self.view().world(), &raw)?);
        let ((ua, va), (vu, vv)) =
            (space.axes(&domain, AxisRegimes::RESTING), space.velocity(self.view(), velocity_screen));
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
    pub(crate) fn start_momentum(&mut self, options: &MomentumPlan, animation: &AnimationOptions) -> CameraCommandId {
        self.command(|transform, cmd| {
            transform.start_momentum_now(cmd.id, options, &ReleaseSprings::default(), animation, GesturePhase::None);
        })
    }

    pub(super) fn start_momentum_now(
        &mut self,
        id: Option<CameraCommandId>,
        options: &MomentumPlan,
        springs: &ReleaseSprings,
        animation: &AnimationOptions,
        phase: GesturePhase,
    ) {
        let gesture = (phase != GesturePhase::None).then_some(self.gesture.serial);
        let report_notches = phase == GesturePhase::End && self.gesture.is_gliding();
        let change_of = |mode, parts| CameraChange { mode, source: CameraChangeSource::Momentum, parts };
        let (mut moving, mut settling) = (CameraFields::NONE, CameraFields::NONE);
        let (mut moving_parts, mut settling_parts) = (CameraParts::default(), CameraParts::default());
        let mut planned: Vec<(CameraFields, CameraFields, TrackKind)> = Vec::new();
        let mut immediate_pan = None;
        let mut pan_is_spring = false;

        if let Some(plan) = springs.pan {
            if plan.duration().is_zero() {
                immediate_pan = Some(plan.rest_center(self.view().world()));
                settling |= CameraFields::CENTER;
                settling_parts.pan = true;
            } else {
                pan_is_spring = true;
                planned.push((
                    CameraFields::CENTER,
                    CameraFields::CENTER,
                    TrackKind::PanSpring { plan, start: Duration::ZERO },
                ));
                moving |= CameraFields::CENTER;
                moving_parts.pan = true;
            }
        } else if let Some((glide, total)) = options.pan.as_ref().and_then(GlidePlan::pan) {
            let turn = self.glide_turn(options.pan_anchor, &total);
            let f = if turn.is_some() { CameraFields::CENTER | CameraFields::BEARING } else { CameraFields::CENTER };
            planned.push((f, f, TrackKind::PanGlide { glide, applied: 0.0, total, turn }));
            moving |= f;
            moving_parts.pan = true;
        }

        let mut instant = true;
        let mut immediate_scalars = [None; 3];
        let mut instant_snaps = [None; 3];

        let occupied_center =
            phase == GesturePhase::Cancel && self.tracks.iter().any(|t| t.fields.contains(CameraFields::CENTER));
        for axis in Axis::ALL {
            let AnchoredMomentum { glide, anchor, snap } = axis.momentum_of(options);
            let (part, field, idx) = (axis.part(), axis.field(), axis.index());
            if let Some(plan) = springs.scalars[idx] {
                let eff = if pan_is_spring {
                    None
                } else {
                    anchor.or_else(|| (!occupied_center).then_some(self.gesture.elastic_anchor).flatten())
                };
                let f = field | if eff.is_some() { CameraFields::CENTER } else { CameraFields::NONE };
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
            let f = field | if eff.is_some() { CameraFields::CENTER } else { CameraFields::NONE };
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
                    instant &= snap.snap_duration == Duration::ZERO;
                }
            } else if let Some(snap) = snap
                && snap_delta(axis.state_value(&self.state), &snap, axis.circular()) != 0.0
            {
                settling |= f;
                settling_parts = settling_parts | part;
                if snap.snap_duration == Duration::ZERO {
                    instant_snaps[idx] = Some((snap, eff));
                } else {
                    instant = false;
                    planned.push((
                        f,
                        CameraFields::NONE,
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

        let start_values = self.axis_values();
        let land_springs = |t: &mut Self| {
            if let Some(center) = immediate_pan {
                let z_sp = t.regimes().zoom == Regime::Elastic;
                t.place_pan(center, z_sp, false);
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
        if moving.is_empty() && (settling.is_empty() || instant) {
            if !settling.is_empty() {
                let (groups, interrupted) = self.release_fields(settling);
                self.update_movement_flags();
                self.finish_groups(groups, interrupted);
                self.emit(TransformEvent::CameraWillChange(change_of(CameraChangeMode::Immediate, settling_parts)));
                land_springs(self);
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
            }
            if report_notches {
                self.sample_notches(start_values, settling_parts, NotchSource::Momentum);
            }
            self.end_gesture_momentum(gesture);
            let rests = self.come_to_rest();
            if settling.is_empty() && rests {
                self.emit(TransformEvent::CameraWillChange(change_of(
                    CameraChangeMode::Immediate,
                    CameraParts::default(),
                )));
            }
            self.end_unstarted(id, animation, TransitionOutcome::Completed);
            if !settling.is_empty() || rests {
                self.emit(TransformEvent::CameraDidChange(change_of(CameraChangeMode::Immediate, settling_parts)));
            }
            return;
        }

        for axis in Axis::ALL {
            if let Some((snap, anchor)) = instant_snaps[axis.index()] {
                let f = axis.field() | if anchor.is_some() { CameraFields::CENTER } else { CameraFields::NONE };
                planned.push((
                    f,
                    CameraFields::NONE,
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
                notch_parts: match &kind {
                    TrackKind::Scalar(scalar) if report_notches => scalar.axis.part(),
                    _ => CameraParts::default(),
                },
                start,
                last_elapsed: Duration::ZERO,
                kind,
                finished: false,
            });
        }
        land_springs(self);
        if report_notches {
            self.sample_notches(start_values, settling_parts, NotchSource::Momentum);
        }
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
                            self.latch_bearing_lock();
                        }
                        if done {
                            self.tracks[index].finished = true;
                        } else {
                            self.tracks[index].kind = TrackKind::PanGlide { glide, applied, total, turn };
                        }
                    }
                    StepResult::Stopped => self.tracks[index].finished = true,
                    StepResult::Bounced(plan) => {
                        self.tracks[index].fields = CameraFields::CENTER;
                        self.tracks[index].coupled_fields = CameraFields::CENTER;
                        self.tracks[index].moving_fields |= CameraFields::CENTER;
                        self.tracks[index].kind = TrackKind::PanSpring { plan, start: elapsed };
                        for other in &mut self.tracks {
                            if matches!(other.kind, TrackKind::Scalar(_)) {
                                other.fields.remove(CameraFields::CENTER);
                                other.coupled_fields = other.fields;
                            }
                        }
                        self.latch_bearing_lock();
                    }
                }
            }
            TrackKind::PanSpring { plan, start } => {
                let t = elapsed.saturating_sub(start).as_secs_f64();
                let finished = now.is_none() || t >= plan.duration().as_secs_f64();
                let center = plan.sample(self.view().world(), t, finished);
                if finished {
                    self.tracks[index].finished = true;
                }
                let r = self.regimes();
                let ez = r.zoom == Regime::Elastic;
                self.place_pan(center, ez, r.pan == Regime::Elastic || ez);
                self.latch_bearing_lock();
            }
            TrackKind::Scalar(mut scalar) => {
                let anchor =
                    (self.tracks[index].fields.contains(CameraFields::CENTER)).then_some(scalar.anchor).flatten();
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
                                let track = &mut self.tracks[index];
                                track.moving_fields |= track.fields;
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
                        let Some(Detent { snap_duration: dur, .. }) = scalar.snap else {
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
                        } else if snap.snap_duration.is_zero() || now.is_none() {
                            self.step_scalar(scalar.axis, delta, None, anchor);
                            self.tracks[index].finished = true;
                        } else {
                            scalar.snap = Some(snap);
                            scalar.phase = ScalarPhase::Snap { delta, start: elapsed, applied: 0.0 };
                            let track = &mut self.tracks[index];
                            track.moving_fields |= track.fields;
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
        let mut regimes = self.regimes();
        if regimes.pan != Regime::PhysicalOnly {
            regimes.pan = if pan_elastic { Regime::Elastic } else { Regime::Resting };
        }
        if regimes.zoom != Regime::PhysicalOnly {
            regimes.zoom = if zoom_elastic { Regime::Elastic } else { Regime::Resting };
        }
        regimes
    }

    fn place_pan(&mut self, center: LatLng, zoom_elastic: bool, pan_elastic: bool) {
        let regimes = self.physics_regimes(zoom_elastic, pan_elastic);
        // A concurrent zoom spring owns Mercator zoom even as the center moves.
        let mut fields = CameraFields::CENTER;
        if zoom_elastic {
            fields |= CameraFields::ZOOM;
        }
        self.place_frame(Frame::new(self.state.pose_at_center(center), fields, regimes, Some(self.bearing_latch)));
    }

    fn place_scalar(&mut self, axis: Axis, value: f64, anchor: Option<ScreenCoordinate>, regimes: AxisRegimes) {
        let mut frame = Frame::new(self.view().params().pose, axis.field(), regimes, Some(self.bearing_latch));
        frame.anchor = anchor
            .and_then(|p| {
                self.resolve_conditioned_anchor(p, axis == Axis::Zoom, axis == Axis::Bearing, axis == Axis::Pitch)
            })
            .map(|h| (h, None));
        match axis {
            Axis::Zoom => frame.pose.scale = crate::camera::zoom_scale(value),
            Axis::Bearing => frame.pose.bearing = mln_style::math::wrap(value, -PI, PI),
            Axis::Pitch => frame.pose.pitch = value,
        }
        self.place_frame(frame);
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
        if is_zoom {
            let step_regimes = self.physics_regimes(false, r.pan == Regime::Elastic);
            self.place_scalar(axis, raw, anchor, step_regimes);
        } else {
            let target = self.state.domain().pitch(self.view().ground_zoom()).clamp_resting(raw);
            if target != before {
                self.place_scalar(axis, target, anchor, regimes);
            }
        }
        if let Some(vel) = wall_velocity {
            let lat = self.view().center(WrapMode::Unwrapped).latitude();
            let (enabled, dom, cur, v_in, sp) = if is_zoom {
                let c = self.state.limits().elasticity.zoom;
                (c.is_enabled(), self.state.domain().zoom(lat, false), self.view().zoom(), vel, c.spring())
            } else {
                let c = self.state.limits().elasticity.pitch;
                (
                    c.is_enabled(),
                    self.state.domain().pitch(self.view().ground_zoom()),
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
            self.place_pan(unwrapped, elastic_zoom, false);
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
        Some(GlideTurn { turn, radius: self.view().globe_radius() })
    }

    fn step_glide_turn(
        &mut self,
        turn: &GlideTurn,
        pixels: f64,
        velocity: ScreenCoordinate,
        elastic_zoom: bool,
    ) -> StepResult<PanSpringPlan> {
        let angle = pixels * turn.turn.radians_per_pixel * turn.radius / self.view().globe_radius();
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
        let mut pose = self.state.pose_at_center(*center);
        let mut fields = CameraFields::CENTER;
        if let Some(bearing) = bearing {
            pose.bearing = mln_style::math::deg2rad(bearing);
            fields |= CameraFields::BEARING;
        }
        self.place_frame(Frame::new(pose, fields, regimes, Some(self.bearing_latch)));
    }
}
