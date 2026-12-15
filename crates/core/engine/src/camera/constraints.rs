//! Single constraint domain for camera limits, clamping, rubber-banding,
//! elastic spring-back, and periodic target grids across all projections.

use std::f64::consts::PI;
use std::time::Duration;

use mln_style::constants::TILE_SIZE_D;
use mln_style::crs::{WorldBox, WorldMapping};
use mln_style::geo::{LatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::size::Size;

use crate::camera::constants::{MAX_ZOOM, MIN_ZOOM, PITCH_MAX, PITCH_MIN};
use crate::camera::mode::ConstrainMode;
use crate::camera::vertical_perspective_projection::VerticalPerspectiveProjection;
use crate::camera::view::{NorthOrientation, Pose, scale_zoom, zoom_scale};
use crate::camera::{
    ApparentZoom, BearingLimit, CameraLimits, CameraOptions, GroundZoom, MercatorZoom, Spring, TransformState,
    ViewProjection, rubber_band, rubber_band_inv,
};
use crate::geo::{Focus, world_size};

const BEARING_LOCK_HYSTERESIS: f64 = 0.25;

/// Pans hold the planet at a fixed apparent size through latitude constraints.
#[derive(Clone, Copy, Debug)]
pub(super) enum ZoomIntent {
    Absolute,
    KeepApparent(ApparentZoom),
}

/// Limit enforcement rule for a single camera axis during placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Regime {
    #[default]
    Resting,
    Elastic,
    PhysicalOnly,
}

/// Per-axis limit rules passed to [`CameraDomain::constrain_pose`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AxisRegimes {
    pub(crate) pan: Regime,
    pub(crate) zoom: Regime,
    pub(crate) pitch: Regime,
    pub(crate) bearing: Regime,
}

impl AxisRegimes {
    pub(crate) const RESTING: Self =
        Self { pan: Regime::Resting, zoom: Regime::Resting, pitch: Regime::Resting, bearing: Regime::Resting };
    pub(crate) const PHYSICAL: Self = Self {
        pan: Regime::PhysicalOnly,
        zoom: Regime::PhysicalOnly,
        pitch: Regime::PhysicalOnly,
        bearing: Regime::PhysicalOnly,
    };

    pub(crate) const BEARING_RETURN: Self = Self { bearing: Regime::PhysicalOnly, ..Self::RESTING };
    pub(crate) const POSITION: Self = Self { pitch: Regime::Elastic, bearing: Regime::Elastic, ..Self::RESTING };

    pub(crate) fn merge(self, other: Self) -> Self {
        Self {
            pan: self.pan.max(other.pan),
            zoom: self.zoom.max(other.zoom),
            pitch: self.pitch.max(other.pitch),
            bearing: self.bearing.max(other.bearing),
        }
    }

    pub(crate) const fn is_elastic(self) -> bool {
        matches!(self.pan, Regime::Elastic)
            || matches!(self.zoom, Regime::Elastic)
            || matches!(self.pitch, Regime::Elastic)
            || matches!(self.bearing, Regime::Elastic)
    }

    pub(crate) fn has_physical_only(self) -> bool {
        [self.pan, self.zoom, self.pitch, self.bearing].contains(&Regime::PhysicalOnly)
    }
}

/// Hysteresis latch for [`BearingLimit`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BearingLatch {
    locked: bool,
}

impl BearingLatch {
    pub(crate) fn from_state(state: &TransformState) -> Self {
        Self { locked: state.domain().bearing(state.view().ground_zoom(), None).is_some() }
    }

    pub(crate) const fn is_locked(self) -> bool {
        self.locked
    }

    pub(crate) fn eval_at(self, limit: BearingLimit, ground: GroundZoom) -> Option<f64> {
        match limit {
            BearingLimit::Free => None,
            BearingLimit::Locked { bearing } => Some(bearing),
            BearingLimit::LockedBelow { min_zoom, bearing } => {
                let threshold = GroundZoom::from_limit(min_zoom);
                (ground < if self.locked { threshold + BEARING_LOCK_HYSTERESIS } else { threshold }).then_some(bearing)
            }
        }
    }

    pub(crate) fn latch(&mut self, state: &TransformState, elastic_zoom: bool) -> Option<f64> {
        let mut ground = state.view().ground_zoom();
        if elastic_zoom {
            let projection = &state.view().params().projection;
            let lat = state.view().center(WrapMode::Unwrapped).latitude();
            let floor = state.domain().zoom(lat, false).rest_min;
            ground =
                ground.max(projection.ground_zoom(projection.apparent_zoom(MercatorZoom::from_public(floor), lat)));
        }
        let locked = self.eval_at(state.limits().bearing, ground);
        self.locked = locked.is_some();
        locked
    }

    pub(crate) fn sync(&mut self, state: &TransformState) {
        self.locked = state.domain().bearing(state.view().ground_zoom(), None).is_some();
    }

    pub(crate) fn set(&mut self, locked: bool) {
        self.locked = locked;
    }
}

/// Maximum latitude (degrees) for elastic globe pole overscroll.
pub(crate) const MAX_ELASTIC_GLOBE_LAT: f64 = 89.9;
/// Maximum pitch (radians) for elastic overscroll (below the 89.25° horizon cap).
pub(crate) const MAX_ELASTIC_PITCH: f64 = 88.0 * PI / 180.0;

pub(crate) const ZOOM_EPS: AxisTolerances = AxisTolerances { pos: 1e-3, vel: 1e-2, over: 1e-9, wall: 1e-3 };
pub(crate) const ANGLE_EPS: AxisTolerances =
    AxisTolerances { pos: 0.05 * PI / 180.0, vel: 0.5 * PI / 180.0, over: 1e-9, wall: 1e-3 };
pub(crate) const BEARING_EPS: AxisTolerances =
    AxisTolerances { pos: 0.05 * PI / 180.0, vel: 0.5 * PI / 180.0, over: 1e-6, wall: 1e-3 };
pub(crate) const FLAT_PAN_EPS: AxisTolerances = AxisTolerances { pos: 0.5, vel: 20.0, over: 1e-4, wall: 1.0 };

fn globe_pan_eps(dpp: f64) -> AxisTolerances {
    AxisTolerances {
        pos: (FLAT_PAN_EPS.pos * dpp).max(1e-6),
        vel: (FLAT_PAN_EPS.vel * dpp).max(1e-5),
        over: 1e-6,
        wall: 1e-3,
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AxisTolerances {
    pub(crate) pos: f64,
    pub(crate) vel: f64,
    pub(crate) over: f64,
    pub(crate) wall: f64,
}

/// 1D constraint specification: resting range, physical safety envelope,
/// rubber-band caps/slope, and settling tolerances.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AxisDomain {
    pub(crate) rest_min: f64,
    pub(crate) rest_max: f64,
    pub(crate) phys_min: f64,
    pub(crate) phys_max: f64,
    pub(crate) d_low: f64,
    pub(crate) d_high: f64,
    pub(crate) resistance: f64,
    pub(crate) eps: AxisTolerances,
}

impl AxisDomain {
    #[must_use]
    pub(crate) fn new(
        rest_min: f64,
        rest_max: f64,
        phys_min: f64,
        phys_max: f64,
        max_overscroll: f64,
        resistance: f64,
        eps: AxisTolerances,
    ) -> Self {
        let rest_min = rest_min.min(rest_max);
        let cap = max_overscroll.max(0.0);
        Self {
            rest_min,
            rest_max,
            phys_min,
            phys_max,
            d_low: (rest_min - phys_min).max(0.0).min(cap),
            d_high: (phys_max - rest_max).max(0.0).min(cap),
            resistance: resistance.clamp(0.0, 1.0),
            eps,
        }
    }

    #[must_use]
    pub(crate) fn clamp_resting(self, value: f64) -> f64 {
        mln_style::math::clamp_f64(value, self.rest_min, self.rest_max)
    }

    #[must_use]
    pub(crate) fn clamp_physical(self, value: f64) -> f64 {
        mln_style::math::clamp_f64(value, self.phys_min, self.phys_max)
    }

    #[must_use]
    pub(crate) fn clamp_elastic(self, value: f64) -> f64 {
        mln_style::math::clamp_f64(value, self.rest_min - self.d_low, self.rest_max + self.d_high)
    }

    /// `(rest, displacement, side_cap)` if `value` is outside resting bounds beyond `eps.over`.
    #[must_use]
    pub(crate) fn overscroll(self, value: f64) -> Option<(f64, f64, f64)> {
        if value > self.rest_max + self.eps.over {
            Some((self.rest_max, value - self.rest_max, self.d_high))
        } else if value < self.rest_min - self.eps.over {
            Some((self.rest_min, value - self.rest_min, self.d_low))
        } else {
            None
        }
    }

    #[must_use]
    pub(crate) fn is_overscrolled(self, value: f64) -> bool {
        self.overscroll(value).is_some()
    }

    /// Applies one interactive delta with invertible rubber-band resistance.
    #[must_use]
    pub(crate) fn step(self, current: f64, delta: f64) -> f64 {
        let map = |value: f64, tol: f64, f: fn(f64, f64, f64) -> f64| {
            let (wall, d) = if value > self.rest_max + tol {
                (self.rest_max, self.d_high)
            } else if value < self.rest_min - tol {
                (self.rest_min, self.d_low)
            } else {
                return value;
            };
            if d > 0.0 && self.resistance > 0.0 { wall + f(value - wall, d, self.resistance) } else { wall }
        };
        map(map(current, 1e-12, rubber_band_inv) + delta, 0.0, rubber_band)
    }

    /// Builds a spring-back plan when `current` is overscrolled on release.
    #[must_use]
    pub(crate) fn spring_from_release(self, current: f64, v_raw: f64, spring: Spring) -> Option<AxisSpringPlan> {
        let (rest, x0, d_side) = self.overscroll(current)?;
        let v0 = cap_spring_velocity(
            x0,
            displayed_release_velocity(v_raw, x0, d_side, self.resistance),
            spring,
            d_side * 0.98,
        );
        let duration = spring.settling_duration(x0, v0, self.eps.pos, self.eps.vel);
        Some(AxisSpringPlan { rest, x0, v0, phys_min: self.phys_min, phys_max: self.phys_max, spring, duration })
    }

    /// Builds a velocity-preserving wall-cushion spring when a momentum step hits a resting wall.
    #[must_use]
    pub(crate) fn spring_from_wall_hit(
        self,
        raw: f64,
        current: f64,
        v_in: f64,
        spring: Spring,
    ) -> Option<AxisSpringPlan> {
        if !v_in.is_finite() || v_in.abs() <= self.eps.vel {
            return None;
        }
        let (wall, d_side) =
            if raw > self.rest_max + self.eps.over && current >= self.rest_max - self.eps.wall && v_in > 0.0 {
                (self.rest_max, self.d_high)
            } else if raw < self.rest_min - self.eps.over && current <= self.rest_min + self.eps.wall && v_in < 0.0 {
                (self.rest_min, self.d_low)
            } else {
                return None;
            };
        if d_side <= self.eps.over.max(1e-6) {
            return None;
        }
        let v0 = cap_spring_velocity(0.0, v_in * self.resistance, spring, d_side * 0.9);
        if v0.abs() <= self.eps.vel {
            return None;
        }
        let duration = spring.settling_duration(0.0, v0, self.eps.pos, self.eps.vel);
        (!duration.is_zero()).then_some(AxisSpringPlan {
            rest: wall,
            x0: 0.0,
            v0,
            phys_min: self.phys_min,
            phys_max: self.phys_max,
            spring,
            duration,
        })
    }
}

/// Parameters for one axis of an analytical spring-back motion.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AxisSpringPlan {
    pub(crate) rest: f64,
    pub(crate) x0: f64,
    pub(crate) v0: f64,
    pub(crate) phys_min: f64,
    pub(crate) phys_max: f64,
    pub(crate) spring: Spring,
    pub(crate) duration: Duration,
}

impl AxisSpringPlan {
    fn fixed(value: f64) -> Self {
        Self {
            rest: value,
            x0: 0.0,
            v0: 0.0,
            phys_min: f64::NEG_INFINITY,
            phys_max: f64::INFINITY,
            spring: Spring::DEFAULT,
            duration: Duration::ZERO,
        }
    }

    #[must_use]
    pub(crate) fn sample(&self, elapsed_secs: f64, finished: bool) -> f64 {
        if finished || self.duration.is_zero() || elapsed_secs >= self.duration.as_secs_f64() {
            return self.rest;
        }
        let (disp, _) = self.spring.sample(self.x0, self.v0, elapsed_secs);
        mln_style::math::clamp_f64(self.rest + disp, self.phys_min, self.phys_max)
    }
}

/// Critically damped orthogonal pan coast (`x0 = -v0 / ω₀`), cushioning corner hits when bounded.
#[must_use]
pub(crate) fn coast_axis(
    cur: f64,
    v0: f64,
    axis: Option<AxisDomain>,
    spring: Spring,
    eps: AxisTolerances,
) -> AxisSpringPlan {
    let coast = Spring { response: spring.response, damping_ratio: 1.0 };
    let w0 = coast.angular_frequency();
    if !v0.is_finite() || v0.abs() <= eps.vel || w0 <= 0.0 {
        return AxisSpringPlan::fixed(cur);
    }
    let natural = cur + v0 / w0;
    let (rest, v_eff, phys_min, phys_max) = match axis {
        Some(a) => {
            let hit = if natural > a.rest_max {
                Some((a.rest_max, a.d_high * 0.9, 1.0))
            } else if natural < a.rest_min {
                Some((a.rest_min, a.d_low * 0.9, -1.0))
            } else {
                None
            };
            let (rest, v) = match hit {
                Some((wall, d_side, dir)) => {
                    let v = if d_side > 0.0 {
                        cap_spring_velocity(0.0, v0, coast, d_side)
                    } else {
                        let max_v = ((wall - cur) * dir).max(0.0) * w0;
                        v0.clamp(-max_v, max_v)
                    };
                    (wall, v)
                }
                None => (natural, v0),
            };
            (rest, v, a.phys_min, a.phys_max)
        }
        None => (natural, v0, f64::NEG_INFINITY, f64::INFINITY),
    };
    let x0 = cur - rest;
    let duration = coast.settling_duration(x0, v_eff, eps.pos, eps.vel);
    AxisSpringPlan { rest, x0, v0: v_eff, phys_min, phys_max, spring: coast, duration }
}

fn cap_spring_velocity(x0: f64, v0: f64, spring: Spring, max_excursion: f64) -> f64 {
    if !v0.is_finite() || v0 == 0.0 || max_excursion <= 0.0 {
        return 0.0;
    }
    if x0 != 0.0 && x0.signum() != v0.signum() {
        return v0;
    }
    let remaining = (max_excursion - x0.abs()).max(0.0);
    if remaining <= 0.0 {
        return 0.0;
    }
    let peak = spring.peak_excursion_from_velocity(v0);
    if peak > remaining && peak > 0.0 { v0 * (remaining / peak) } else { v0 }
}

fn displayed_release_velocity(v_raw: f64, u0: f64, d: f64, resistance: f64) -> f64 {
    if !v_raw.is_finite() || v_raw == 0.0 || d <= 0.0 || resistance <= 0.0 {
        return 0.0;
    }
    let ratio = (1.0 - (u0.abs() / d)).clamp(0.0, 1.0);
    v_raw * resistance.min(1.0) * ratio * ratio
}

/// Insets `[lo, hi]` by `lo_in` on the low side and `hi_in` on the high side.
/// When the interval is narrower than `lo_in + hi_in`, collapses to the point
/// that balances the overshoot on both sides while staying inside `[lo, hi]`.
fn inset_interval(lo: f64, hi: f64, lo_in: f64, hi_in: f64) -> (f64, f64) {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let (a, b) = (lo + lo_in, hi - hi_in);
    if a <= b {
        (a, b)
    } else {
        let mid = mln_style::math::clamp_f64(f64::midpoint(a, b), lo, hi);
        (mid, mid)
    }
}

/// The bounds in pixels at zoom zero. Only the viewport inset depends on
/// the chosen scale. Neither the floor nor the inset needs a camera matrix.
#[derive(Clone, Copy)]
struct ScreenBounds {
    floor: f64,
    u: (f64, f64),
    v: (f64, f64),
}

impl ScreenBounds {
    fn new(world: &WorldMapping, center_world_box: WorldBox, size: Size, rotated_north: bool) -> Self {
        let valid = world.valid_world_box();
        let WorldBox { min, max } = center_world_box;
        let (min_x, max_x) =
            if world.wraps() { (min.x, max.x) } else { (min.x.max(valid.min.x), max.x.min(valid.max.x)) };
        let ne = Point::new(max_x * TILE_SIZE_D, min.y.max(valid.min.y) * TILE_SIZE_D);
        let sw = Point::new(min_x * TILE_SIZE_D, max.y.min(valid.max.y) * TILE_SIZE_D);
        let (u_span, v_span) = if rotated_north { (size.height, size.width) } else { (size.width, size.height) };
        let floor = scale_zoom(f64::max(f64::from(u_span) / (ne.x - sw.x), f64::from(v_span) / (sw.y - ne.y)));
        Self { floor, u: (sw.x, ne.x), v: (ne.y, sw.y) }
    }

    fn inset(self, insets: ((f64, f64), (f64, f64)), scale: f64) -> ((f64, f64), (f64, f64)) {
        let half = 0.5 * world_size(scale);
        let axis = |(lo, hi): (f64, f64), (lo_in, hi_in): (f64, f64)| {
            inset_interval(lo * scale - half, hi * scale - half, lo_in, hi_in)
        };
        (axis(self.u, insets.0), axis(self.v, insets.1))
    }
}

fn center_pixels(world: &WorldMapping, center: &LatLng, scale: f64) -> Option<(f64, f64)> {
    let p = world.project_from_center(center, scale);
    (p.x.is_finite() && p.y.is_finite()).then_some((p.x, p.y))
}

/// Limits in the geometry of a candidate projection. All queries are independent
/// of the camera matrices, including previews of a different zoom.
#[derive(Clone, Copy)]
pub(crate) struct CameraDomain<'a> {
    limits: &'a CameraLimits,
    projection: &'a ViewProjection,
    size: Size,
    north: NorthOrientation,
    focus: Focus,
    center_world_box: WorldBox,
    current: &'a crate::camera::View,
    screen: Option<ScreenBounds>,
}

impl<'a> CameraDomain<'a> {
    pub(crate) fn new(
        limits: &'a CameraLimits,
        projection: &'a ViewProjection,
        center_world_box: WorldBox,
        current: &'a crate::camera::View,
    ) -> Self {
        let size = current.size();
        let north = current.north_orientation();
        let focus = current.focus();
        let rotated_north = matches!(north, NorthOrientation::Leftwards | NorthOrientation::Rightwards);
        let screen = limits
            .bounds
            .as_ref()
            .filter(|_| limits.constrain_mode == ConstrainMode::Screen)
            .map(|_| ScreenBounds::new(projection.world(), center_world_box, size, rotated_north));
        Self { limits, projection, size, north, focus, center_world_box, current, screen }
    }

    fn with_focus(self, focus: Focus) -> Self {
        Self { focus, ..self }
    }

    fn rotated_north(&self) -> bool {
        matches!(self.north, NorthOrientation::Leftwards | NorthOrientation::Rightwards)
    }

    /// Distances from the focal point to the edges of the whole view, mapped
    /// onto world axes as `((west, east), (north, south))` in logical pixels.
    fn view_insets(&self, focus: Focus) -> ((f64, f64), (f64, f64)) {
        let (width, height) = (f64::from(self.size.width), f64::from(self.size.height));
        let focal = self.current.focal_point_for(focus);
        // Padding may exceed the view's size before a resize; clamping keeps
        // both side insets non-negative and summing to the view's span.
        let left = mln_style::math::clamp_f64(focal.x, 0.0, width);
        let right = width - left;
        let top = mln_style::math::clamp_f64(focal.y, 0.0, height);
        let bottom = height - top;
        match self.north {
            NorthOrientation::Upwards => ((left, right), (top, bottom)),
            NorthOrientation::Downwards => ((right, left), (bottom, top)),
            NorthOrientation::Rightwards => ((top, bottom), (right, left)),
            NorthOrientation::Leftwards => ((bottom, top), (left, right)),
        }
    }

    pub(crate) fn min_scale_for_mode(&self, mode: ConstrainMode, min_scale: f64) -> f64 {
        let world = self.projection.world();
        if matches!(mode, ConstrainMode::None | ConstrainMode::Screen)
            || !world.wraps()
            || self.projection.globe_transition() > 0.0
        {
            return min_scale;
        }
        let valid = world.valid_world_box();
        let span = f64::from(if self.rotated_north() { self.size.width } else { self.size.height });
        let world_span = (valid.max.y - valid.min.y) * TILE_SIZE_D;
        if world_span <= 0.0 {
            return min_scale;
        }
        mln_style::math::fmax(min_scale, span / world_span)
    }

    pub(crate) fn min_zoom(&self) -> ApparentZoom {
        let min = zoom_scale(self.limits.min_zoom);
        let floor = self.min_scale_for_mode(self.limits.constrain_mode, min);
        ApparentZoom::from_limit(if floor == min { self.limits.min_zoom } else { scale_zoom(floor) })
    }

    pub(crate) fn screen_floor(&self) -> Option<f64> {
        self.screen.filter(|_| !self.size.is_empty()).map(|b| b.floor)
    }

    fn relaxes_screen_bounds(&self, regimes: AxisRegimes) -> bool {
        regimes.pan != Regime::Resting || (regimes.zoom != Regime::Resting && self.limits.elasticity.pan.is_enabled())
    }

    pub(crate) fn bounds_copy(&self, center: LatLng) -> LatLng {
        match &self.limits.bounds {
            Some(bounds) if self.projection.world().wraps() => bounds.nearest_copy(&center).unwrapped(),
            _ => center,
        }
    }

    pub(super) fn screen_zoom(&self, zoom: MercatorZoom, regimes: AxisRegimes) -> MercatorZoom {
        if (!self.relaxes_screen_bounds(regimes) || regimes.zoom == Regime::Resting)
            && let Some(floor) = self.screen_floor()
        {
            return zoom.max(MercatorZoom::from_public(floor.min(self.limits.max_zoom)));
        }
        zoom
    }

    /// Planning starts at the current center when the screen floor raises
    /// zoom. Placement always insets the actual center, even after anchoring.
    /// Returns the clamped center when the screen bounds constrain the preview
    /// position; only writes `camera.center` (and drops `camera.anchor`) when
    /// the screen floor raised zoom or the caller asked for a center, so
    /// anchored and focus-only commands keep their own field ownership.
    pub(super) fn plan_screen(
        &self,
        camera: &mut CameraOptions,
        requested: MercatorZoom,
        zoom: MercatorZoom,
        regimes: AxisRegimes,
    ) -> Option<LatLng> {
        let bounds = self.screen?;
        if self.relaxes_screen_bounds(regimes) {
            return None;
        }
        let raised = zoom - requested > 1e-6;
        let world = self.projection.world();
        camera.center = camera.center.map(|c| self.bounds_copy(c));
        let center = camera.center.filter(|_| !raised).unwrap_or_else(|| self.current.center(WrapMode::Unwrapped));
        let scale = zoom.to_scale();
        let (u, v) = center_pixels(world, &center, scale)?;
        let focus = camera.focus.filter(Focus::is_valid).unwrap_or(self.focus);
        let ((left, right), (top, bottom)) = bounds.inset(self.view_insets(focus), scale);
        let (cu, cv) = (mln_style::math::clamp_f64(u, left, right), mln_style::math::clamp_f64(v, top, bottom));
        if raised || (u, v) != (cu, cv) {
            let clamped = world.unproject_from_center(&Point::new(cu, cv), scale, WrapMode::Unwrapped);
            if raised || camera.center.is_some() {
                camera.anchor = None;
                camera.center = Some(clamped);
            }
            return Some(clamped);
        }
        None
    }

    fn pole_limit(&self, apparent: ApparentZoom, latitude: f64) -> Option<f64> {
        if self.limits.constrain_mode == ConstrainMode::None || self.projection.globe_transition() == 0.0 {
            return None;
        }
        let max = self.projection.apparent_zoom(MercatorZoom::from_public(self.limits.max_zoom), latitude);
        Some(VerticalPerspectiveProjection::max_latitude(self.size, apparent.clamp(self.min_zoom(), max)))
    }

    pub(crate) fn pan(&self, zoom: MercatorZoom, latitude: f64) -> PanSpace {
        PanSpace::for_pose(zoom, latitude, self.projection)
    }

    /// Flat / registered 2D center bounds `(u_axis, v_axis)` in world pixels from world center at `scale`.
    #[must_use]
    fn flat_pan_axes(&self, scale: f64, regimes: AxisRegimes) -> (Option<AxisDomain>, Option<AxisDomain>) {
        let (world, limits, center_world_box) = (self.projection.world(), self.limits, self.center_world_box);
        let ws = world_size(scale);
        let mode = limits.constrain_mode;
        let cfg = limits.elasticity.pan;
        let max_over = if cfg.is_enabled() { cfg.max_overscroll } else { 0.0 };

        if regimes.pan == Regime::Resting && mode == ConstrainMode::None && !(world.wraps() && limits.bounds.is_some())
        {
            return (None, None);
        }

        let valid = world.valid_world_box();
        let elastic = world.elastic_world_box();
        let phys_u = if world.wraps() {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            ((elastic.min.x - 0.5) * ws, (elastic.max.x - 0.5) * ws)
        };
        let phys_v = ((elastic.min.y - 0.5) * ws, (elastic.max.y - 0.5) * ws);

        let view_insets = self.view_insets(self.focus);
        let (mut u_range, mut v_range) = if regimes.pan == Regime::Elastic {
            // Even an unbounded axis has a physical edge during overscroll.
            (Some(phys_u), Some(phys_v))
        } else if !self.relaxes_screen_bounds(regimes)
            && let Some(bounds) = self.screen
        {
            let (ur, vr) = bounds.inset(view_insets, scale);
            (Some(ur), Some(vr))
        } else if !world.wraps() || (mode != ConstrainMode::Screen && limits.bounds.is_some()) {
            let WorldBox { min, max } = center_world_box;
            let u = if world.wraps() { (min.x, max.x) } else { (min.x.max(valid.min.x), max.x.min(valid.max.x)) };
            let v = (min.y.max(valid.min.y), max.y.min(valid.max.y));
            (Some(((u.0 - 0.5) * ws, (u.1 - 0.5) * ws)), Some(((v.0 - 0.5) * ws, (v.1 - 0.5) * ws)))
        } else {
            (None, None)
        };

        if world.wraps() && matches!(mode, ConstrainMode::HeightOnly | ConstrainMode::WidthAndHeight) {
            let inset_range = |range: Option<(f64, f64)>, lo_w: f64, hi_w: f64, (lo_in, hi_in): (f64, f64)| {
                let (lim_lo, lim_hi) = inset_interval((lo_w - 0.5) * ws, (hi_w - 0.5) * ws, lo_in, hi_in);
                Some(range.map_or((lim_lo, lim_hi), |(a, b)| (a.clamp(lim_lo, lim_hi), b.clamp(lim_lo, lim_hi))))
            };
            let (u_insets, v_insets) = view_insets;
            v_range = inset_range(v_range, valid.min.y, valid.max.y, v_insets);
            if mode == ConstrainMode::WidthAndHeight {
                u_range = inset_range(u_range, valid.min.x, valid.max.x, u_insets);
            }
        }

        let build = |range: Option<(f64, f64)>, (pmin, pmax): (f64, f64)| {
            range.map(|(a, b)| {
                let lo = a.min(b).clamp(pmin, pmax);
                AxisDomain::new(
                    lo,
                    lo.max(a.max(b).clamp(pmin, pmax)),
                    pmin,
                    pmax,
                    max_over,
                    cfg.resistance,
                    FLAT_PAN_EPS,
                )
            })
        };
        (build(u_range, phys_u), build(v_range, phys_v))
    }

    /// Globe 2D center bounds `(lon_axis, lat_axis)` in degrees at `(zoom, latitude)`.
    #[must_use]
    fn globe_pan_axes(
        &self,
        regimes: AxisRegimes,
        zoom: MercatorZoom,
        latitude: f64,
        lon_dpp: f64,
        lat_dpp: f64,
    ) -> (Option<AxisDomain>, Option<AxisDomain>) {
        let limits = self.limits;
        let (mode, cfg) = (limits.constrain_mode, limits.elasticity.pan);
        let (lon_over, lat_over) =
            if cfg.is_enabled() { (cfg.max_overscroll * lon_dpp, cfg.max_overscroll * lat_dpp) } else { (0.0, 0.0) };

        let pole_max = self.pole_limit(self.projection.apparent_zoom(zoom, latitude), latitude);
        let phys_max_lat = pole_max.unwrap_or(MAX_ELASTIC_GLOBE_LAT).max(MAX_ELASTIC_GLOBE_LAT);

        let geo_bounds =
            limits.bounds.filter(|_| !self.relaxes_screen_bounds(regimes) || mode != ConstrainMode::Screen).map(|b| {
                if let Some(bounds) = self.screen {
                    let scale = zoom.to_scale();
                    let ((u_min, u_max), (v_min, v_max)) = bounds.inset(self.view_insets(self.focus), scale);
                    let world = self.projection.world();
                    let sw = world.unproject_from_center(&Point::new(u_min, v_max), scale, WrapMode::Unwrapped);
                    let ne = world.unproject_from_center(&Point::new(u_max, v_min), scale, WrapMode::Unwrapped);
                    (
                        sw.longitude().min(ne.longitude()),
                        sw.longitude().max(ne.longitude()),
                        sw.latitude().min(ne.latitude()),
                        sw.latitude().max(ne.latitude()),
                    )
                } else {
                    (b.west().min(b.east()), b.west().max(b.east()), b.south().min(b.north()), b.south().max(b.north()))
                }
            });

        let lon_axis = geo_bounds.map(|(west, east, ..)| {
            AxisDomain::new(
                west,
                east,
                f64::NEG_INFINITY,
                f64::INFINITY,
                lon_over,
                cfg.resistance,
                globe_pan_eps(lon_dpp),
            )
        });
        let lat_range = match (geo_bounds, pole_max) {
            (Some((_, _, south, north)), Some(max_lat)) => {
                Some((south.clamp(-max_lat, max_lat), north.clamp(-max_lat, max_lat)))
            }
            (Some((_, _, south, north)), None) => Some((south, north)),
            (None, Some(max_lat)) => Some((-max_lat, max_lat)),
            (None, None) if regimes.pan == Regime::Elastic => Some((-phys_max_lat, phys_max_lat)),
            (None, None) => None,
        };
        let lat_axis = lat_range.map(|(lo, hi)| {
            let lo = lo.min(hi).clamp(-phys_max_lat, phys_max_lat);
            AxisDomain::new(
                lo,
                lo.max(hi.clamp(-phys_max_lat, phys_max_lat)),
                -phys_max_lat,
                phys_max_lat,
                lat_over,
                cfg.resistance,
                globe_pan_eps(lat_dpp),
            )
        });
        (lon_axis, lat_axis)
    }

    #[must_use]
    pub(crate) fn zoom(&self, latitude: f64, relax_screen: bool) -> AxisDomain {
        let (limits, projection) = (self.limits, self.projection);
        let cfg = limits.elasticity.zoom;
        let rest_max = limits.max_zoom;
        let globe = projection.globe_transition() > 0.0;
        let base_rest = if globe {
            projection.zoom_for_apparent(ApparentZoom::from_limit(limits.min_zoom), latitude).as_f64()
        } else {
            self.min_zoom().as_f64()
        };
        let screen_floor = self.screen_floor();
        let raise = |base: f64| screen_floor.map_or(base, |floor| base.max(floor.min(rest_max)));
        let rest_min = if relax_screen { base_rest } else { raise(base_rest) }.min(rest_max);

        let base_phys = if globe {
            projection.zoom_for_apparent(ApparentZoom::from_limit(MIN_ZOOM), latitude).as_f64()
        } else {
            let min_scale = zoom_scale(MIN_ZOOM);
            let floor = self.min_scale_for_mode(limits.constrain_mode, min_scale);
            if floor == min_scale { MIN_ZOOM } else { scale_zoom(floor) }
        };
        let phys_min = if limits.elasticity.pan.is_enabled() { base_phys } else { raise(base_phys) }.min(rest_min);
        let max_over = if cfg.is_enabled() { cfg.max_overscroll } else { 0.0 };
        AxisDomain::new(rest_min, rest_max, phys_min, MAX_ZOOM.max(rest_max), max_over, cfg.resistance, ZOOM_EPS)
    }

    /// A fit or free camera needs an angle to solve for its zoom. Apply the
    /// zoom-dependent ceiling once the center and scale are known.
    pub(crate) fn trial_pitch(&self, pitch: f64) -> f64 {
        mln_style::math::clamp_f64(pitch, self.limits.min_pitch_rad(), self.limits.max_pitch_rad())
    }

    #[must_use]
    pub(crate) fn pitch(&self, ground: GroundZoom) -> AxisDomain {
        let limits = self.limits;
        let cfg = limits.elasticity.pitch;
        let rest_max = limits.max_pitch_rad_at(ground);
        let rest_min = limits.min_pitch_rad().min(rest_max);
        let max_over = if cfg.is_enabled() { cfg.max_overscroll_rad() } else { 0.0 };
        AxisDomain::new(
            rest_min,
            rest_max,
            (-MAX_ELASTIC_PITCH).min(rest_min),
            MAX_ELASTIC_PITCH.max(rest_max),
            max_over,
            cfg.resistance,
            ANGLE_EPS,
        )
    }

    #[must_use]
    pub(crate) fn bearing_lock_axis(&self) -> AxisDomain {
        let cfg = self.limits.elasticity.bearing;
        let d = if cfg.is_enabled() { cfg.max_overscroll_rad() } else { 0.0 };
        AxisDomain::new(0.0, 0.0, -d, d, d, cfg.resistance, BEARING_EPS)
    }

    pub(crate) fn bearing(&self, ground: GroundZoom, latch: Option<BearingLatch>) -> Option<f64> {
        match latch {
            None => self.limits.bearing.locked_bearing_rad_at(ground),
            Some(l) if l.is_locked() => l.eval_at(self.limits.bearing, ground).map(mln_style::math::deg2rad),
            Some(_) => None,
        }
    }

    pub(super) fn constrain_pose(
        &self,
        mut pose: Pose,
        intent: ZoomIntent,
        regimes: AxisRegimes,
        latch: Option<BearingLatch>,
    ) -> Pose {
        let current = &self.current.params().pose;
        if !pose.focus.x.is_finite() {
            pose.focus.x = current.focus.x;
        }
        if !pose.focus.y.is_finite() {
            pose.focus.y = current.focus.y;
        }
        // An easing that overshoots carries the focus past the visible area.
        // Clamp before constraining position so the view edge insets use this
        // pose's focal point.
        pose.focus.x = mln_style::math::clamp_f64(pose.focus.x, 0.0, 1.0);
        pose.focus.y = mln_style::math::clamp_f64(pose.focus.y, 0.0, 1.0);
        if let Some((center_point, scale)) = self.position(&pose, intent, regimes) {
            pose.center_point = center_point;
            pose.scale = scale;
        } else {
            pose.center_point = current.center_point;
            pose.scale = current.scale;
        }
        pose.fov = pose.fov.clamp(crate::camera::MIN_FIELD_OF_VIEW, crate::camera::MAX_FIELD_OF_VIEW);
        for (field, fallback) in [
            (&mut pose.bearing, current.bearing),
            (&mut pose.pitch, current.pitch),
            (&mut pose.roll, current.roll),
            (&mut pose.fov, current.fov),
            (&mut pose.center_altitude, current.center_altitude),
        ] {
            if !field.is_finite() {
                *field = fallback;
            }
        }
        let ground = pose.ground_zoom(self.projection);
        let pitch = match regimes.pitch {
            Regime::Resting => self.pitch(ground).clamp_resting(pose.pitch),
            Regime::PhysicalOnly => pose.pitch.clamp(PITCH_MIN, PITCH_MAX),
            Regime::Elastic => pose.pitch,
        };
        if (pitch - pose.pitch).abs() > 1e-12 {
            pose.pitch = pitch;
        }
        if regimes.bearing == Regime::Resting
            && let Some(locked) = self.bearing(ground, latch)
            && mln_style::math::wrap(pose.bearing - locked, -PI, PI).abs() > 1e-12
        {
            pose.bearing = locked;
        }
        pose
    }

    fn position(&self, pose: &Pose, intent: ZoomIntent, regimes: AxisRegimes) -> Option<(Point<f64>, f64)> {
        if !(pose.scale.is_finite()
            && pose.scale > 0.0
            && pose.center_point.x.is_finite()
            && pose.center_point.y.is_finite())
        {
            return None;
        }
        let world = self.projection.world();
        let original = pose.center(world);
        let mut center = original;
        if regimes.pan == Regime::Resting
            && world.wraps()
            && let Some(bounds) = &self.limits.bounds
        {
            center = bounds.constrain(&center);
        }
        let lat = center.latitude();
        let relax = self.relaxes_screen_bounds(regimes);
        let zoom_at = |latitude| {
            let zoom = match intent {
                ZoomIntent::Absolute => MercatorZoom::from_scale(pose.scale),
                ZoomIntent::KeepApparent(apparent) => self.projection.zoom_for_apparent(apparent, latitude),
            };
            match regimes.zoom {
                Regime::Resting => MercatorZoom::from_public(self.zoom(latitude, relax).clamp_resting(zoom.as_f64())),
                Regime::Elastic => MercatorZoom::from_public(self.zoom(latitude, relax).clamp_physical(zoom.as_f64())),
                Regime::PhysicalOnly => zoom.clamp(
                    self.projection.zoom_for_apparent(ApparentZoom::from_limit(MIN_ZOOM), latitude),
                    MercatorZoom::from_public(MAX_ZOOM),
                ),
            }
        };
        let zoom = zoom_at(lat);
        let mut scale = zoom.to_scale();
        let ws = world_size(scale);
        let point =
            if center == original { pose.center_point } else { world.project_from_center(&center, 1.0 / TILE_SIZE_D) };
        let (x, y) = (point.x * ws, point.y * ws);
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        if regimes.pan == Regime::PhysicalOnly {
            return Some((point, scale));
        }

        let space = self.pan(zoom, lat);
        let domain = self.with_focus(pose.focus);
        let (ua, va) = space.axes(&domain, regimes);
        let clamp = |value, axis: Option<AxisDomain>| {
            axis.map_or(value, |a| {
                if regimes.pan == Regime::Elastic { a.clamp_physical(value) } else { a.clamp_resting(value) }
            })
        };
        let point = match space {
            PanSpace::Globe { .. } => {
                let lon = clamp(center.longitude(), ua);
                let lat = clamp(lat, va);
                if lat != center.latitude() {
                    scale = zoom_at(lat).to_scale();
                }
                if (lon, lat) == (center.longitude(), center.latitude()) {
                    point
                } else {
                    world.project_from_center(&LatLng::saturating(lat, lon, WrapMode::Unwrapped), 1.0 / TILE_SIZE_D)
                }
            }
            PanSpace::Flat { .. } => {
                let (u, v) = (clamp(x, ua), clamp(y, va));
                if (x, y) == (u, v) { point } else { Point::new(u / ws, v / ws) }
            }
        };
        (point.x.is_finite() && point.y.is_finite()).then_some((point, scale))
    }
}

/// 2D coordinate space for pan elasticity and springs: world pixels from center
/// on flat/registered projections, or `(lon, lat)` degrees on the globe.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PanSpace {
    Flat { scale: f64 },
    Globe { zoom: MercatorZoom, lat: f64, lon_dpp: f64, lat_dpp: f64 },
}

impl PanSpace {
    #[must_use]
    fn for_pose(zoom: MercatorZoom, lat: f64, projection: &ViewProjection) -> Self {
        if projection.globe_transition() > 0.0 {
            let radius_px = VerticalPerspectiveProjection::globe_radius_at(projection.apparent_zoom(zoom, lat));
            let lat_dpp = if !radius_px.is_finite() || radius_px <= 1e-6 { 0.0 } else { (180.0 / PI) / radius_px };
            let lon_dpp = lat_dpp / mln_style::math::deg2rad(lat).cos().max(0.05);
            Self::Globe { zoom, lat, lon_dpp, lat_dpp }
        } else {
            Self::Flat { scale: zoom.to_scale() }
        }
    }

    #[must_use]
    pub(crate) fn coords(self, world: &WorldMapping, center: &LatLng) -> Option<(f64, f64)> {
        match self {
            Self::Flat { scale } => center_pixels(world, center, scale),
            Self::Globe { .. } => Some((center.longitude(), center.latitude())),
        }
    }

    #[must_use]
    pub(crate) fn unproject(self, world: &WorldMapping, u: f64, v: f64) -> LatLng {
        match self {
            Self::Flat { scale } => world.unproject_from_center(&Point::new(u, v), scale, WrapMode::Unwrapped),
            Self::Globe { .. } => LatLng::saturating(v, u, WrapMode::Unwrapped),
        }
    }

    #[must_use]
    pub(crate) fn eps(self) -> (AxisTolerances, AxisTolerances) {
        match self {
            Self::Flat { .. } => (FLAT_PAN_EPS, FLAT_PAN_EPS),
            Self::Globe { lon_dpp, lat_dpp, .. } => (globe_pan_eps(lon_dpp), globe_pan_eps(lat_dpp)),
        }
    }

    #[must_use]
    pub(crate) fn axes(
        self,
        domain: &CameraDomain<'_>,
        regimes: AxisRegimes,
    ) -> (Option<AxisDomain>, Option<AxisDomain>) {
        match self {
            Self::Flat { scale } => domain.flat_pan_axes(scale, regimes),
            Self::Globe { zoom, lat, lon_dpp, lat_dpp } => domain.globe_pan_axes(regimes, zoom, lat, lon_dpp, lat_dpp),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PanSpringPlan {
    pub(crate) space: PanSpace,
    pub(crate) u: AxisSpringPlan,
    pub(crate) v: AxisSpringPlan,
}

impl PanSpringPlan {
    #[must_use]
    pub(crate) fn duration(&self) -> Duration {
        self.u.duration.max(self.v.duration)
    }

    #[must_use]
    pub(crate) fn sample(&self, world: &WorldMapping, elapsed_secs: f64, finished: bool) -> LatLng {
        self.space.unproject(world, self.u.sample(elapsed_secs, finished), self.v.sample(elapsed_secs, finished))
    }

    #[must_use]
    pub(crate) fn rest_center(&self, world: &WorldMapping) -> LatLng {
        self.sample(world, 0.0, true)
    }

    pub(crate) fn shift_longitude(&mut self, delta_deg: f64) {
        let delta_u = match self.space {
            PanSpace::Flat { scale } => (delta_deg / mln_style::constants::DEGREES_MAX) * world_size(scale),
            PanSpace::Globe { .. } => delta_deg,
        };
        self.u.rest += delta_u;
        self.u.phys_min += delta_u;
        self.u.phys_max += delta_u;
    }
}

/// Spring-back plans built on gesture release (`scalars = [zoom, bearing, pitch]`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ReleaseSprings {
    pub(crate) pan: Option<PanSpringPlan>,
    pub(crate) scalars: [Option<AxisSpringPlan>; 3],
}

impl ReleaseSprings {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.pan.is_none() && self.scalars.iter().all(Option::is_none)
    }
}

/// Shared 1D periodic target grid (linear or modulo 360°) for snaps, detents, and notches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PeriodicGrid {
    pub(crate) spacing: f64,
    pub(crate) offset: f64,
    pub(crate) period: Option<f64>,
}

impl PeriodicGrid {
    #[must_use]
    pub(crate) fn new(spacing: f64, offset: f64, circular: bool) -> Option<Self> {
        (spacing.is_finite() && spacing > 0.0 && offset.is_finite()).then_some(Self {
            spacing,
            offset,
            period: circular.then_some(360.0),
        })
    }

    #[must_use]
    pub(crate) fn circular_layout(&self) -> (f64, f64, f64) {
        let period = self.period.unwrap_or(360.0);
        let spacing = self.spacing.min(period);
        let count = (period / spacing).ceil();
        let n = if period - (count - 1.0) * spacing <= 1e-9 * spacing { (count - 1.0).max(1.0) } else { count };
        (spacing, n, (period - (n - 1.0) * spacing).max(0.0))
    }

    #[must_use]
    pub(crate) fn circular_target(pos: f64, step: f64, total: f64, n: f64) -> Option<f64> {
        if pos > f64::midpoint((n - 1.0) * step, total) { None } else { Some((pos / step).round().clamp(0.0, n - 1.0)) }
    }

    #[must_use]
    pub(crate) fn nearest_delta(&self, value: f64) -> f64 {
        match self.period {
            Some(period) => {
                let (spacing, n, _) = self.circular_layout();
                let rel = value - self.offset;
                let turn = rel - period * (rel / period).floor();
                Self::circular_target(turn, spacing, period, n).map_or(period, |idx| idx * spacing) - turn
            }
            None => self.offset + ((value - self.offset) / self.spacing).round() * self.spacing - value,
        }
    }

    #[must_use]
    pub(crate) fn signed_delta(circular: bool, from: f64, to: f64) -> f64 {
        if circular { mln_style::math::wrap(to - from, -180.0, 180.0) } else { to - from }
    }

    /// First grid value strictly past `begin` in the direction of `end`, up to
    /// and including `end`.
    #[must_use]
    pub(crate) fn first_after(&self, begin: f64, end: f64) -> Option<f64> {
        if !begin.is_finite() || !end.is_finite() || begin == end {
            return None;
        }
        let forward = end > begin;
        let Some(period) = self.period else {
            // Reducing the offset by IEEE remainder keeps the grid phase exact
            // even when `offset` is far from `begin` (e.g., `2^60` or `2^1023`).
            let span = GridSpan {
                origin: self.offset % self.spacing,
                spacing: self.spacing,
                min_k: f64::NEG_INFINITY,
                max_k: f64::INFINITY,
                max_value: f64::INFINITY,
            };
            let overflow_v = if forward { begin.next_up() } else { begin.next_down() };
            return span.first_after(begin, end, overflow_v, |value, _| Some(value));
        };
        let (spacing, n, _) = self.circular_layout();
        let last = if n.is_finite() { (n - 1.0).max(0.0) } else { f64::INFINITY };
        let base_offset = mln_style::math::wrap(self.offset, 0.0, period);
        let wrapped_begin = mln_style::math::wrap(begin, 0.0, period);
        let accept = |value: f64, step: Option<f64>| {
            let wrapped = if step == Some(0.0) { base_offset } else { mln_style::math::wrap(value, 0.0, period) };
            if (value - begin).abs() >= 0.5 * period {
                return Some(wrapped);
            }
            let directed = if forward {
                mln_style::math::wrap(wrapped - wrapped_begin, 0.0, period)
            } else {
                mln_style::math::wrap(wrapped_begin - wrapped, 0.0, period)
            };
            (directed > 0.0 && directed <= 0.5 * period).then_some(wrapped)
        };
        let overflow_v = if forward {
            let target = if wrapped_begin == period.next_down() { 0.0 } else { wrapped_begin.next_up() };
            let min_step = mln_style::math::wrap(target - wrapped_begin, 0.0, period);
            begin.next_up().max(begin + min_step)
        } else {
            let target = if wrapped_begin == 0.0 { period.next_down() } else { wrapped_begin.next_down() };
            let min_step = mln_style::math::wrap(wrapped_begin - target, 0.0, period);
            begin.next_down().min(begin - min_step)
        };
        let t0 = ((begin - base_offset) / period).floor();
        if !t0.is_finite() {
            return None;
        }
        let turns = if forward { [t0 - 1.0, t0, t0 + 1.0, t0 + 2.0] } else { [t0 + 1.0, t0, t0 - 1.0, t0 - 2.0] };
        for turn in turns {
            let origin = base_offset + period * turn;
            let span = GridSpan { origin, spacing, min_k: 0.0, max_k: last, max_value: (origin + period).next_down() };
            if let Some(hit) = span.first_after(begin, end, overflow_v, accept) {
                return Some(hit);
            }
        }
        None
    }
}

struct GridSpan {
    origin: f64,
    spacing: f64,
    min_k: f64,
    max_k: f64,
    max_value: f64,
}

impl GridSpan {
    fn first_after(
        &self,
        begin: f64,
        end: f64,
        overflow_v: f64,
        accept: impl Fn(f64, Option<f64>) -> Option<f64>,
    ) -> Option<f64> {
        let forward = end > begin;
        let in_bounds = |k: f64| k >= self.min_k && k <= self.max_k;
        let past_begin = |v: f64| if forward { v > begin } else { v < begin };
        let within_end = |v: f64| if forward { v <= end } else { v >= end };
        let overflow_candidate = |delta_finite: bool| {
            let min_step = if forward { overflow_v - begin } else { begin - overflow_v };
            if !delta_finite && self.spacing > min_step {
                return None;
            }
            let v = if forward { overflow_v.max(begin + self.spacing) } else { overflow_v.min(begin - self.spacing) };
            let span_lo =
                if self.min_k.is_finite() { self.origin + self.min_k * self.spacing } else { f64::NEG_INFINITY };
            let span_hi = if self.max_k.is_finite() {
                (self.origin + self.max_k * self.spacing).min(self.max_value)
            } else {
                self.max_value
            };
            if !within_end(v) || v < span_lo || v > span_hi {
                return None;
            }
            accept(v, None)
        };
        let scan = |mut k: f64| {
            for _ in 0..5 {
                if !in_bounds(k) {
                    return Some(None);
                }
                let v = k.mul_add(self.spacing, self.origin);
                if v > self.max_value && forward {
                    return Some(None);
                }
                if past_begin(v) && v <= self.max_value {
                    if !within_end(v) {
                        return Some(None);
                    }
                    if let Some(hit) = accept(v, Some(k)) {
                        return Some(Some(hit));
                    }
                }
                k = step_index(k, forward);
            }
            None
        };

        let delta = begin - self.origin;
        let raw = delta / self.spacing;
        if !raw.is_finite() {
            return overflow_candidate(delta.is_finite());
        }
        let initial = if forward { (raw.floor() - 1.0).max(self.min_k) } else { (raw.ceil() + 1.0).min(self.max_k) };
        if let Some(result) = scan(initial) {
            return result;
        }

        // `spacing` is finer than the floating-point resolution of `origin + x`
        // around `begin`; jump directly to the nearest representable value past `begin`.
        let mut x = overflow_v - self.origin;
        for _ in 0..4 {
            if past_begin(self.origin + x) && accept(self.origin + x, None).is_some() {
                break;
            }
            x = if forward { x.next_up() } else { x.next_down() };
        }
        let raw_k = x / self.spacing;
        if !raw_k.is_finite() {
            return overflow_candidate(x.is_finite());
        }
        let jumped = if forward { raw_k.ceil().max(self.min_k) } else { raw_k.floor().min(self.max_k) };
        scan(jumped).flatten()
    }
}

fn step_index(k: f64, forward: bool) -> f64 {
    if forward { (k + 1.0).max(k.next_up()) } else { (k - 1.0).min(k.next_down()) }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;

    #[test]
    fn axis_domain_step_is_continuous_invertible_and_catches_mid_bounce() {
        let axis = AxisDomain::new(2.0, 22.0, 0.0, 25.5, 0.75, 0.55, ZOOM_EPS);
        let z1 = axis.step(22.0, 0.5);
        assert!(z1 > 22.0 && z1 < 22.75);
        assert_abs_diff_eq!(z1 - 22.0, rubber_band(0.5, axis.d_high, axis.resistance), epsilon = 1e-12);
        let z2 = axis.step(z1, 0.5);
        assert!(z2 > z1 && z2 < 22.75);
        assert_abs_diff_eq!(z2 - 22.0, rubber_band(1.0, axis.d_high, axis.resistance), epsilon = 1e-12);
        assert_abs_diff_eq!(axis.step(z2, -1.0), 22.0, epsilon = 1e-12);
        let z_catch = axis.step(22.35, 0.0);
        assert_abs_diff_eq!(z_catch, 22.35, epsilon = 1e-9);
        assert!(axis.step(z_catch, 0.2) > z_catch);
    }

    #[test]
    fn axis_domain_step_crosses_zero_smoothly_for_locked_bearing() {
        let d = 15.0_f64.to_radians();
        let axis = AxisDomain::new(0.0, 0.0, -d, d, d, 0.45, BEARING_EPS);
        let pos = axis.step(0.0, 20.0_f64.to_radians());
        assert!(pos > 0.0 && pos < d);
        let neg = axis.step(pos, -40.0_f64.to_radians());
        assert_abs_diff_eq!(neg, -rubber_band(20.0_f64.to_radians(), d, axis.resistance), epsilon = 1e-12);
    }

    #[test]
    fn periodic_grid_agrees_across_linear_and_circular_seams() {
        let linear = PeriodicGrid::new(1.0, 0.0, false).unwrap();
        assert_abs_diff_eq!(linear.nearest_delta(2.3), -0.3, epsilon = 1e-12);
        assert_eq!(linear.first_after(-0.2, 2.1), Some(0.0));
        assert_eq!(linear.first_after(0.0, 2.1), Some(1.0));
        assert_eq!(linear.first_after(2.1, -0.2), Some(2.0));

        let circular = PeriodicGrid::new(200.0, 0.0, true).unwrap();
        assert_abs_diff_eq!(circular.nearest_delta(350.0), 10.0, epsilon = 1e-12);
        assert_abs_diff_eq!(circular.nearest_delta(195.0), 5.0, epsilon = 1e-12);
        assert_eq!(circular.first_after(-10.0, 210.0), Some(0.0));
        assert_eq!(circular.first_after(0.0, 210.0), Some(200.0));
        assert_eq!(circular.first_after(200.0, 370.0), Some(0.0));
        assert_eq!(circular.first_after(360.0, 190.0), Some(200.0));

        let near = PeriodicGrid::new(119.999_999_99, 0.0, true).unwrap();
        assert_eq!(near.circular_layout().1, 3.0);
        assert_eq!(near.first_after(-1.0, 361.0), Some(0.0));
        assert_abs_diff_eq!(near.first_after(360.0, 230.0).unwrap(), 239.999_999_98, epsilon = 1e-9);

        // Large linear offsets reduce to grid phase without skipping steps or overflowing,
        // and FMA preserves exact inclusive endpoints after phase reduction.
        let huge_int = PeriodicGrid::new(1.0, 2.0_f64.powi(60), false).unwrap();
        assert_eq!(huge_int.first_after(11.0, 13.0), Some(12.0));
        let huge_exp = PeriodicGrid::new(0.25, 2.0_f64.powi(1023), false).unwrap();
        assert_eq!(huge_exp.first_after(11.0, 13.0), Some(11.25));
        let inclusive = PeriodicGrid::new(0.1, 1.22, false).unwrap();
        assert_eq!(inclusive.first_after(1.2, 1.22), Some(1.22));

        // Circular wrapping never reports the silent starting edge, continues past it,
        // and preserves inclusive endpoint hits across 0°/360°.
        let north = PeriodicGrid::new(360.0, 0.0, true).unwrap();
        assert_eq!(north.first_after(-0.1, 0.0), Some(0.0));
        let tiny_circ = PeriodicGrid::new(f64::from_bits(1), 0.0, true).unwrap();
        let hit = tiny_circ.first_after(0.0, -2.0).expect("subnormal circular notch");
        assert!((358.0..360.0).contains(&hit), "{hit}");
        assert_eq!(tiny_circ.first_after(0.0, -1e-20), None);
        let seam = PeriodicGrid::new(59.9, 300.0, true).unwrap();
        assert_eq!(seam.first_after(359.9 - 360.0, 1.0), None);
        assert_abs_diff_eq!(seam.first_after(359.9 - 360.0, 60.0).unwrap(), 59.8, epsilon = 1e-12);
    }
}
