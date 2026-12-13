//! Single constraint domain for camera limits, clamping, rubber-banding, and
//! elastic spring-back across flat, registered, and globe projections.
//!
//! Hard limits (`rest_min..=rest_max`), physical safety envelopes
//! (`phys_min..=phys_max`), invertible rubber-band resistance, and analytical
//! spring-back / wall-cushion plans all derive from one [`AxisDomain`] per axis.

use std::f64::consts::PI;
use std::time::Duration;

use mln_style::constants::TILE_SIZE_D;
use mln_style::crs::WorldBox;
use mln_style::geo::{LatLng, LatLngBounds, WrapMode};
use mln_style::geometry::Point;

use crate::camera::constants::{MAX_ZOOM, MIN_ZOOM};
use crate::camera::mode::ConstrainMode;
use crate::camera::vertical_perspective_projection::VerticalPerspectiveProjection;
use crate::camera::view::{NorthOrientation, View, scale_zoom, zoom_scale};
use crate::camera::{CameraLimits, Spring, TransformState, rubber_band, rubber_band_inv};
use crate::geo::{ScreenCoordinate, world_size};

/// Maximum latitude (degrees) allowed during interactive elastic Mercator pan
/// overscroll, strictly below the ±90° pole singularity so world projection
/// stays finite and invertible.
pub(crate) const MAX_ELASTIC_MERCATOR_LAT: f64 = 89.5;

/// Maximum latitude (degrees) allowed during interactive elastic globe pole
/// overscroll when resting `max_latitude` is below 90°.
pub(crate) const MAX_ELASTIC_GLOBE_LAT: f64 = 89.9;

/// Maximum pitch allowed during interactive elastic overscroll, strictly below
/// `view.rs`'s `89.25°` horizon cap. Its negation is the floor: past a flat
/// map, the camera leans the other way, so the stretch mirrors the one past
/// the maximum.
pub(crate) const MAX_ELASTIC_PITCH: f64 = 88.0 * PI / 180.0;

pub(crate) const ZOOM_EPS: AxisTolerances = AxisTolerances { pos: 1e-3, vel: 1e-2, over: 1e-9, wall: 1e-3 };
pub(crate) const ANGLE_EPS: AxisTolerances =
    AxisTolerances { pos: 0.05 * PI / 180.0, vel: 0.5 * PI / 180.0, over: 1e-9, wall: 1e-3 };
pub(crate) const BEARING_EPS: AxisTolerances =
    AxisTolerances { pos: 0.05 * PI / 180.0, vel: 0.5 * PI / 180.0, over: 1e-6, wall: 1e-3 };
pub(crate) const FLAT_PAN_EPS: AxisTolerances = AxisTolerances { pos: 0.5, vel: 20.0, over: 1e-4, wall: 1.0 };

#[derive(Clone, Copy, Debug)]
pub(crate) struct AxisTolerances {
    /// Settling position threshold (axis units).
    pub(crate) pos: f64,
    /// Settling velocity threshold (axis units/sec).
    pub(crate) vel: f64,
    /// Minimum displacement past resting limits treated as overscroll.
    pub(crate) over: f64,
    /// Proximity to the resting wall required to trigger a wall bounce.
    pub(crate) wall: f64,
}

/// Unified 1D constraint specification: resting range, physical safety
/// envelope, rubber-band caps/slope, and settling tolerances.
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
        let d_low = (rest_min - phys_min).max(0.0).min(max_overscroll.max(0.0));
        let d_high = (phys_max - rest_max).max(0.0).min(max_overscroll.max(0.0));
        Self { rest_min, rest_max, phys_min, phys_max, d_low, d_high, resistance: resistance.clamp(0.0, 1.0), eps }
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

    /// Returns `(rest, displacement, side_cap)` if `value` is outside resting
    /// bounds beyond `eps.over`.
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
    /// Reconstructs the unresisted position from `current` via
    /// [`rubber_band_inv`] so mid-bounce catches and dynamic limit shifts
    /// resume continuously with zero stored pull state.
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
        let raw_next = map(current, 1e-12, rubber_band_inv) + delta;
        map(raw_next, 0.0, rubber_band)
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

    /// Builds a velocity-preserving wall-cushion spring when a momentum step
    /// targeting `raw` hits a resting wall at `current` with velocity `v_in`.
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
        if duration.is_zero() {
            return None;
        }
        Some(AxisSpringPlan {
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

/// Smooth velocity-continuous coast on a non-overscrolled orthogonal pan axis
/// using a critically damped spring (`x0 = -v0 / ω₀`), which produces monotonic
/// exponential deceleration with zero overshoot and cushions corner hits when
/// bounded.
#[must_use]
pub(crate) fn coast_axis(
    cur: f64,
    v0: f64,
    axis: Option<AxisDomain>,
    spring: Spring,
    eps: AxisTolerances,
) -> AxisSpringPlan {
    if !v0.is_finite() || v0.abs() <= eps.vel {
        return AxisSpringPlan::fixed(cur);
    }
    let coast_spring = Spring { response: spring.response, damping_ratio: 1.0 };
    let w0 = coast_spring.angular_frequency();
    if w0 <= 0.0 {
        return AxisSpringPlan::fixed(cur);
    }
    let natural_rest = cur + v0 / w0;
    let (rest, v_eff, phys_min, phys_max) = match axis {
        Some(a) => {
            let clamped = if natural_rest > a.rest_max {
                Some((a.rest_max, a.d_high * 0.9, 1.0))
            } else if natural_rest < a.rest_min {
                Some((a.rest_min, a.d_low * 0.9, -1.0))
            } else {
                None
            };
            let (rest, v) = match clamped {
                Some((wall, d_side, dir)) => {
                    let v = if d_side > 0.0 {
                        cap_spring_velocity(0.0, v0, coast_spring, d_side)
                    } else {
                        let max_speed = ((wall - cur) * dir).max(0.0) * w0;
                        v0.clamp(-max_speed, max_speed)
                    };
                    (wall, v)
                }
                None => (natural_rest, v0),
            };
            (rest, v, a.phys_min, a.phys_max)
        }
        None => (natural_rest, v0, f64::NEG_INFINITY, f64::INFINITY),
    };
    let x0 = cur - rest;
    let duration = coast_spring.settling_duration(x0, v_eff, eps.pos, eps.vel);
    AxisSpringPlan { rest, x0, v0: v_eff, phys_min, phys_max, spring: coast_spring, duration }
}

/// Caps spring entry velocity `v0` so that the spring excursion starting from
/// `(x0, v0)` stays inside `max_excursion` on the overscroll side.
fn cap_spring_velocity(x0: f64, v0: f64, spring: Spring, max_excursion: f64) -> f64 {
    if !v0.is_finite() || v0 == 0.0 || max_excursion <= 0.0 {
        return 0.0;
    }
    if x0 == 0.0 {
        let peak = spring.peak_excursion_from_velocity(v0);
        if peak > max_excursion && peak > 0.0 { v0 * (max_excursion / peak) } else { v0 }
    } else if x0.signum() == v0.signum() {
        let remaining = (max_excursion - x0.abs()).max(0.0);
        if remaining <= 0.0 {
            return 0.0;
        }
        let extra = spring.peak_excursion_from_velocity(v0);
        if extra > remaining && extra > 0.0 { v0 * (remaining / extra) } else { v0 }
    } else {
        v0
    }
}

/// Scales raw finger release velocity `v_raw` by the rubber-band derivative
/// `c * (1 - |u0| / d)^2` at current overscroll `u0`.
fn displayed_release_velocity(v_raw: f64, u0: f64, d: f64, resistance: f64) -> f64 {
    if !v_raw.is_finite() || v_raw == 0.0 || d <= 0.0 || resistance <= 0.0 {
        return 0.0;
    }
    let ratio = (1.0 - (u0.abs() / d)).clamp(0.0, 1.0);
    v_raw * resistance.min(1.0) * ratio * ratio
}

/// Positive world-pixel coordinates from the world's center (`focus * world_size`),
/// or `None` where `world` has no finite projection for `center`.
#[must_use]
pub(crate) fn focus_pixels(view: &View, center: &LatLng, scale: f64) -> Option<(f64, f64)> {
    let p = view.world().project_from_center(center, scale);
    (p.x.is_finite() && p.y.is_finite()).then_some((p.x, p.y))
}

fn rotated_north(view: &View) -> bool {
    matches!(view.north_orientation(), NorthOrientation::Leftwards | NorthOrientation::Rightwards)
}

/// The bounds' north-east and south-west corners in positive world pixels at
/// `scale`. A registered projection uses the corners of `center_world_box`
/// clipped to its valid world rectangle.
#[must_use]
pub(crate) fn bounds_corners(
    view: &View,
    center_world_box: WorldBox,
    bounds: &LatLngBounds,
    scale: f64,
) -> (Point<f64>, Point<f64>) {
    let world = view.world();
    if world.is_mercator() {
        return (world.project(&bounds.northeast(), scale), world.project(&bounds.southwest(), scale));
    }
    let ws = world_size(scale);
    let valid = world.valid_world_box();
    let WorldBox { min, max } = center_world_box;
    (
        Point::new(max.x.min(valid.max.x) * ws, min.y.max(valid.min.y) * ws),
        Point::new(min.x.max(valid.min.x) * ws, max.y.min(valid.max.y) * ws),
    )
}

/// Resting center ranges `((u_min, u_max), (v_min, v_max))` in positive world
/// pixels from world center for [`ConstrainMode::Screen`] with `bounds` at
/// `scale`.
#[must_use]
pub(crate) fn screen_inset_ranges(
    view: &View,
    center_world_box: WorldBox,
    bounds: &LatLngBounds,
    scale: f64,
) -> ((f64, f64), (f64, f64)) {
    let half_ws = 0.5 * world_size(scale);
    let size = view.size();
    let (ne, sw) = bounds_corners(view, center_world_box, bounds, scale);
    let inset = |lo: f64, hi: f64, span: f64| {
        if hi - lo >= span {
            let a = lo + 0.5 * span - half_ws;
            let b = hi - 0.5 * span - half_ws;
            (a.min(b), a.max(b))
        } else {
            let mid = f64::midpoint(lo, hi) - half_ws;
            (mid, mid)
        }
    };
    (inset(sw.x, ne.x, f64::from(size.width)), inset(ne.y, sw.y, f64::from(size.height)))
}

/// The lowest scale `constrain_mode` permits for `min_scale`: raises scale on
/// flat Mercator so the world fills the viewport height (or width when north is
/// rotated).
#[must_use]
pub(crate) fn min_scale_for_mode(view: &View, constrain_mode: ConstrainMode, min_scale: f64) -> f64 {
    if matches!(constrain_mode, ConstrainMode::None | ConstrainMode::Screen)
        || !view.world().is_mercator()
        || view.is_globe()
    {
        return min_scale;
    }
    let size = view.size();
    let span = f64::from(if rotated_north(view) { size.width } else { size.height });
    mln_style::math::fmax(min_scale, span / TILE_SIZE_D)
}

/// The lowest zoom [`ConstrainMode::Screen`] allows so `bounds` fill the
/// viewport. `None` in other modes, without bounds, or with an empty viewport.
#[must_use]
pub(crate) fn min_zoom_for_screen_bounds(
    view: &View,
    limits: &CameraLimits,
    center_world_box: WorldBox,
) -> Option<f64> {
    let bounds = limits.bounds?;
    if limits.constrain_mode != ConstrainMode::Screen || view.size().is_empty() {
        return None;
    }
    let (ne, sw) = bounds_corners(view, center_world_box, &bounds, 1.0);
    let size = view.size();
    let scale_x = f64::from(size.width) / (ne.x - sw.x);
    let scale_y = f64::from(size.height) / (sw.y - ne.y);
    Some(scale_zoom(f64::max(scale_x, scale_y)))
}

/// Single source of truth for flat / registered 2D center bounds `(u_axis, v_axis)`
/// in positive world pixels from the world's center (`focus * world_size`) at
/// `scale`.
///
/// Feeds both hard clamping (`TransformState`) and interactive pan elasticity
/// (`PanSpace::Flat`). `None` means the axis is unbounded.
#[must_use]
pub(crate) fn flat_pan_axes(
    view: &View,
    limits: &CameraLimits,
    center_world_box: WorldBox,
    scale: f64,
    include_bounds: bool,
) -> (Option<AxisDomain>, Option<AxisDomain>) {
    let world = view.world();
    let ws = world_size(scale);
    let size = view.size();
    let (width, height) = (f64::from(size.width), f64::from(size.height));
    let mode = limits.constrain_mode;
    let cfg = limits.elasticity.pan;
    let max_over = if cfg.is_enabled() { cfg.max_overscroll } else { 0.0 };

    if !world.is_mercator()
        && mode == ConstrainMode::None
        && !(include_bounds && world.wraps() && limits.bounds.is_some())
    {
        return (None, None);
    }

    // Physical Envelope 1 domain in positive world pixels from center.
    let (phys_u, phys_v) = if world.is_mercator() {
        let max_v = focus_pixels(view, &LatLng::saturating(MAX_ELASTIC_MERCATOR_LAT, 0.0, WrapMode::Unwrapped), scale)
            .map_or(ws * 0.5, |(_, v)| v.abs());
        ((f64::NEG_INFINITY, f64::INFINITY), (-max_v, max_v))
    } else {
        let valid = world.valid_world_box();
        let pu = if world.wraps() {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            ((valid.min.x - 0.5) * ws, (valid.max.x - 0.5) * ws)
        };
        (pu, ((valid.min.y - 0.5) * ws, (valid.max.y - 0.5) * ws))
    };

    // Resting ranges `(u_range, v_range)` before clamping into `(phys_u, phys_v)`.
    let (mut u_range, mut v_range) = if include_bounds
        && mode == ConstrainMode::Screen
        && let Some(bounds) = limits.bounds
    {
        let (ur, vr) = screen_inset_ranges(view, center_world_box, &bounds, scale);
        (Some(ur), Some(vr))
    } else if !world.is_mercator() {
        let valid = world.valid_world_box();
        let WorldBox { min, max } = center_world_box;
        let u = (!(world.wraps() && limits.bounds.is_none()))
            .then_some(((min.x.max(valid.min.x) - 0.5) * ws, (max.x.min(valid.max.x) - 0.5) * ws));
        let v = Some(((min.y.max(valid.min.y) - 0.5) * ws, (max.y.min(valid.max.y) - 0.5) * ws));
        (u, v)
    } else if include_bounds && let Some(bounds) = limits.bounds {
        match (focus_pixels(view, &bounds.southwest(), scale), focus_pixels(view, &bounds.northeast(), scale)) {
            (Some((sw_u, sw_v)), Some((ne_u, ne_v))) => {
                (Some((sw_u.min(ne_u), sw_u.max(ne_u))), Some((ne_v.min(sw_v), ne_v.max(sw_v))))
            }
            _ => (None, None),
        }
    } else {
        (None, None)
    };

    if world.is_mercator() && matches!(mode, ConstrainMode::HeightOnly | ConstrainMode::WidthAndHeight) {
        let max_v = ((ws - if rotated_north(view) { width } else { height }) / 2.0).max(0.0);
        v_range = Some(v_range.map_or((-max_v, max_v), |(lo, hi)| (lo.clamp(-max_v, max_v), hi.clamp(-max_v, max_v))));
        if mode == ConstrainMode::WidthAndHeight {
            let max_u = ((ws - if rotated_north(view) { height } else { width }) / 2.0).max(0.0);
            u_range =
                Some(u_range.map_or((-max_u, max_u), |(lo, hi)| (lo.clamp(-max_u, max_u), hi.clamp(-max_u, max_u))));
        }
    }

    let build = |range: Option<(f64, f64)>, (pmin, pmax): (f64, f64)| {
        range.map(|(a, b)| {
            let lo = a.min(b).clamp(pmin, pmax);
            let hi = lo.max(a.max(b).clamp(pmin, pmax));
            AxisDomain::new(lo, hi, pmin, pmax, max_over, cfg.resistance, FLAT_PAN_EPS)
        })
    };
    (build(u_range, phys_u), build(v_range, phys_v))
}

/// Single source of truth for globe 2D center bounds `(lon_axis, lat_axis)` in
/// degrees at `(zoom, latitude)`.
#[must_use]
pub(crate) fn globe_pan_axes(
    state: &TransformState,
    zoom: f64,
    latitude: f64,
    lon_dpp: f64,
    lat_dpp: f64,
) -> (Option<AxisDomain>, Option<AxisDomain>) {
    let view = state.view();
    let limits = state.limits();
    let mode = limits.constrain_mode;
    let cfg = limits.elasticity.pan;
    let (lon_over, lat_over) =
        if cfg.is_enabled() { (cfg.max_overscroll * lon_dpp, cfg.max_overscroll * lat_dpp) } else { (0.0, 0.0) };
    let tol = |dpp: f64| AxisTolerances {
        pos: (FLAT_PAN_EPS.pos * dpp).max(1e-6),
        vel: (FLAT_PAN_EPS.vel * dpp).max(1e-5),
        over: 1e-6,
        wall: 1e-3,
    };

    let pole_max = if mode == ConstrainMode::None {
        None
    } else {
        Some(VerticalPerspectiveProjection::max_latitude(
            view,
            mln_style::math::clamp_f64(zoom, state.min_zoom_at_latitude(latitude), limits.max_zoom),
        ))
    };
    let phys_max_lat = pole_max.unwrap_or(MAX_ELASTIC_GLOBE_LAT).max(MAX_ELASTIC_GLOBE_LAT);

    let geo_bounds = limits.bounds.map(|b| {
        if mode == ConstrainMode::Screen {
            let scale = zoom_scale(zoom);
            let ((u_min, u_max), (v_min, v_max)) = screen_inset_ranges(view, state.center_world_box(), &b, scale);
            let world = view.world();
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
        AxisDomain::new(west, east, f64::NEG_INFINITY, f64::INFINITY, lon_over, cfg.resistance, tol(lon_dpp))
    });

    let lat_range = match (geo_bounds, pole_max) {
        (Some((_, _, south, north)), Some(max_lat)) => {
            Some((south.clamp(-max_lat, max_lat), north.clamp(-max_lat, max_lat)))
        }
        (Some((_, _, south, north)), None) => Some((south, north)),
        (None, Some(max_lat)) => Some((-max_lat, max_lat)),
        (None, None) => None,
    };
    let lat_axis = lat_range.map(|(lo, hi)| {
        let lo = lo.min(hi).clamp(-phys_max_lat, phys_max_lat);
        let hi = lo.max(hi.clamp(-phys_max_lat, phys_max_lat));
        AxisDomain::new(lo, hi, -phys_max_lat, phys_max_lat, lat_over, cfg.resistance, tol(lat_dpp))
    });
    (lon_axis, lat_axis)
}

/// Zoom axis domain at `latitude`. When `relax_screen` is true (e.g. during an
/// elastic pan on `ConstrainMode::Screen`), `rest_min` omits the screen-bounds
/// floor.
#[must_use]
pub(crate) fn zoom_axis(state: &TransformState, latitude: f64, relax_screen: bool) -> AxisDomain {
    let limits = state.limits();
    let cfg = limits.elasticity.zoom;
    let rest_max = limits.max_zoom;
    let base_rest = if state.view().is_globe() { state.min_zoom_at_latitude(latitude) } else { state.min_zoom() };
    let screen_floor = min_zoom_for_screen_bounds(state.view(), limits, state.center_world_box());
    let rest_min = if relax_screen {
        base_rest
    } else {
        screen_floor.map_or(base_rest, |floor| base_rest.max(floor.min(rest_max)))
    }
    .min(rest_max);

    let base_phys = if state.view().is_globe() {
        TransformState::globe_zoom(MIN_ZOOM, latitude)
    } else {
        let min_scale = zoom_scale(MIN_ZOOM);
        let floor = min_scale_for_mode(state.view(), limits.constrain_mode, min_scale);
        if floor == min_scale { MIN_ZOOM } else { scale_zoom(floor) }
    };
    let phys_min = if limits.elasticity.pan.is_enabled() {
        base_phys
    } else {
        screen_floor.map_or(base_phys, |floor| base_phys.max(floor.min(rest_max)))
    }
    .min(rest_min);
    let phys_max = MAX_ZOOM.max(rest_max);
    let max_over = if cfg.is_enabled() { cfg.max_overscroll } else { 0.0 };
    AxisDomain::new(rest_min, rest_max, phys_min, phys_max, max_over, cfg.resistance, ZOOM_EPS)
}

/// Pitch axis domain (radians) at `(zoom, latitude, globe)`.
#[must_use]
pub(crate) fn pitch_axis(state: &TransformState, zoom: f64, latitude: f64, globe: bool) -> AxisDomain {
    let limits = state.limits();
    let cfg = limits.elasticity.pitch;
    let rest_max = state.max_pitch_at(zoom, latitude, globe);
    let rest_min = limits.min_pitch.min(rest_max);
    let phys_min = (-MAX_ELASTIC_PITCH).min(rest_min);
    let phys_max = MAX_ELASTIC_PITCH.max(rest_max);
    let max_over = if cfg.is_enabled() { cfg.max_overscroll_rad() } else { 0.0 };
    AxisDomain::new(rest_min, rest_max, phys_min, phys_max, max_over, cfg.resistance, ANGLE_EPS)
}

/// Locked-bearing offset domain (CW radians around the locked bearing).
#[must_use]
pub(crate) fn bearing_lock_axis(state: &TransformState) -> AxisDomain {
    let cfg = state.limits().elasticity.bearing;
    let d = if cfg.is_enabled() { cfg.max_overscroll_rad() } else { 0.0 };
    AxisDomain::new(0.0, 0.0, -d, d, d, cfg.resistance, BEARING_EPS)
}

/// Uniform 2D coordinate space for pan elasticity and springs: positive world
/// pixels `(u, v)` from world center on flat/registered projections, or
/// `(lon, lat)` degrees on the globe.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PanSpace {
    Flat { scale: f64 },
    Globe { zoom: f64, lat: f64, lon_dpp: f64, lat_dpp: f64 },
}

impl PanSpace {
    #[must_use]
    pub(crate) fn for_pose(zoom: f64, lat: f64, globe: bool) -> Self {
        if globe {
            let radius_px = VerticalPerspectiveProjection::globe_radius_pixels(world_size(zoom_scale(zoom)), lat);
            let lat_dpp = if !radius_px.is_finite() || radius_px <= 1e-6 { 0.0 } else { (180.0 / PI) / radius_px };
            let lon_dpp = lat_dpp / mln_style::math::deg2rad(lat).cos().max(0.05);
            Self::Globe { zoom, lat, lon_dpp, lat_dpp }
        } else {
            Self::Flat { scale: zoom_scale(zoom) }
        }
    }

    #[must_use]
    pub(crate) fn coords(self, state: &TransformState, center: &LatLng) -> Option<(f64, f64)> {
        match self {
            Self::Flat { scale } => focus_pixels(state.view(), center, scale),
            Self::Globe { .. } => Some((center.longitude(), center.latitude())),
        }
    }

    #[must_use]
    pub(crate) fn unproject(self, state: &TransformState, u: f64, v: f64) -> LatLng {
        match self {
            Self::Flat { scale } => {
                state.view().world().unproject_from_center(&Point::new(u, v), scale, WrapMode::Unwrapped)
            }
            Self::Globe { .. } => LatLng::saturating(v, u, WrapMode::Unwrapped),
        }
    }

    #[must_use]
    pub(crate) fn eps(self) -> (AxisTolerances, AxisTolerances) {
        match self {
            Self::Flat { .. } => (FLAT_PAN_EPS, FLAT_PAN_EPS),
            Self::Globe { lon_dpp, lat_dpp, .. } => {
                let tol = |dpp: f64| AxisTolerances {
                    pos: (FLAT_PAN_EPS.pos * dpp).max(1e-6),
                    vel: (FLAT_PAN_EPS.vel * dpp).max(1e-5),
                    over: 1e-6,
                    wall: 1e-3,
                };
                (tol(lon_dpp), tol(lat_dpp))
            }
        }
    }

    /// Converts screen-space pan velocity (logical px/s) into `(vu, vv)` in
    /// this space's coordinate units.
    #[must_use]
    pub(crate) fn velocity(self, view: &View, v_screen: ScreenCoordinate) -> (f64, f64) {
        let theta = -view.bearing_rad() + view.north_orientation_angle() - view.roll();
        let (sin, cos) = theta.sin_cos();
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

    #[must_use]
    pub(crate) fn axes(self, state: &TransformState) -> (Option<AxisDomain>, Option<AxisDomain>) {
        match self {
            Self::Flat { scale } => flat_pan_axes(state.view(), state.limits(), state.center_world_box(), scale, true),
            Self::Globe { zoom, lat, lon_dpp, lat_dpp } => globe_pan_axes(state, zoom, lat, lon_dpp, lat_dpp),
        }
    }
}

/// 2D pan/bounds spring-back plan in a [`PanSpace`]. Moves only the center.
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
    pub(crate) fn sample(&self, state: &TransformState, elapsed_secs: f64, finished: bool) -> LatLng {
        self.space.unproject(state, self.u.sample(elapsed_secs, finished), self.v.sample(elapsed_secs, finished))
    }

    #[must_use]
    pub(crate) fn rest_center(&self, state: &TransformState) -> LatLng {
        self.sample(state, 0.0, true)
    }
}

/// Spring-back plans built on gesture release for any overscrolled axes.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ReleaseSprings {
    pub(crate) pan: Option<PanSpringPlan>,
    pub(crate) zoom: Option<AxisSpringPlan>,
    /// Bearing in CW radians around the locked bearing.
    pub(crate) bearing: Option<AxisSpringPlan>,
    /// Pitch angle in radians.
    pub(crate) pitch: Option<AxisSpringPlan>,
}

impl ReleaseSprings {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.pan.is_none() && self.zoom.is_none() && self.bearing.is_none() && self.pitch.is_none()
    }

    #[must_use]
    pub(crate) fn scalar(&self, part: usize) -> Option<AxisSpringPlan> {
        match part {
            0 => self.zoom,
            1 => self.bearing,
            _ => self.pitch,
        }
    }
}

/// Clamps world-pixel focus `(u, v)` at `scale` to the constrain mode's hard
/// resting bounds (Mercator / registered world edges, globe pole latitude, or
/// screen-inset bounds when `apply_screen_bounds` is true).
#[must_use]
pub(crate) fn clamp_pan_pixels(
    view: &View,
    limits: &CameraLimits,
    center_world_box: WorldBox,
    scale: f64,
    u: f64,
    v: f64,
    apply_screen_bounds: bool,
) -> (f64, f64) {
    let mode = limits.constrain_mode;
    if mode == ConstrainMode::Screen {
        if apply_screen_bounds && let Some(bounds) = &limits.bounds {
            let ((u_min, u_max), (v_min, v_max)) = screen_inset_ranges(view, center_world_box, bounds, scale);
            return (mln_style::math::clamp_f64(u, u_min, u_max), mln_style::math::clamp_f64(v, v_min, v_max));
        }
        return (u, v);
    }
    if mode == ConstrainMode::None {
        return (u, v);
    }
    if view.is_globe() {
        let max_lat = VerticalPerspectiveProjection::max_latitude(view, scale_zoom(scale));
        let max_v = focus_pixels(view, &LatLng::saturating(max_lat, 0.0, WrapMode::Unwrapped), scale)
            .map_or(f64::INFINITY, |(_, mv)| mv.abs());
        return (u, mln_style::math::clamp_f64(v, -max_v, max_v));
    }
    let (u_axis, v_axis) = flat_pan_axes(view, limits, center_world_box, scale, false);
    (u_axis.map_or(u, |a| a.clamp_resting(u)), v_axis.map_or(v, |a| a.clamp_resting(v)))
}

// MARK: - Shared periodic target grid (snaps, detents, notches)

/// A 1D periodic target grid at `offset + k * spacing`, optionally wrapped
/// within one `period` (360° for circular bearings, where targets lie at
/// `0, spacing, …, (n-1)*spacing` modulo `period`).
///
/// Shared across momentum snaps, gesture detents, and haptic notch detection
/// so all three agree on circular wrap seams and non-divisor spacings.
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

    /// Circular layout within one turn: `(spacing, target_count, last_gap)`.
    #[must_use]
    pub(crate) fn circular_layout(&self) -> (f64, f64, f64) {
        let period = self.period.unwrap_or(360.0);
        let spacing = self.spacing.min(period);
        let count = (period / spacing).ceil();
        let n = if period - (count - 1.0) * spacing <= 1e-9 * spacing { (count - 1.0).max(1.0) } else { count };
        let last_gap = (period - (n - 1.0) * spacing).max(0.0);
        (spacing, n, last_gap)
    }

    /// Index `0..n` of the nearest target on a periodic grid of length `total`
    /// with targets at `0, step, …, (n-1)*step`, or `None` when wrapped to
    /// `total`.
    #[must_use]
    pub(crate) fn circular_target(pos: f64, step: f64, total: f64, n: f64) -> Option<f64> {
        if pos > f64::midpoint((n - 1.0) * step, total) { None } else { Some((pos / step).round().clamp(0.0, n - 1.0)) }
    }

    /// Shortest signed displacement from `value` to the nearest target on the
    /// grid, using [`Self::circular_layout`] when circular so snaps, detents,
    /// and notches share one target set.
    #[must_use]
    pub(crate) fn nearest_delta(&self, value: f64) -> f64 {
        match self.period {
            Some(period) => {
                let (spacing, n, _) = self.circular_layout();
                let rel = value - self.offset;
                let turn = rel - period * (rel / period).floor();
                let target = Self::circular_target(turn, spacing, period, n).map_or(period, |idx| idx * spacing);
                target - turn
            }
            None => self.offset + ((value - self.offset) / self.spacing).round() * self.spacing - value,
        }
    }

    /// Target value at `step`; wrapped into `[0, period)` when circular.
    #[must_use]
    pub(crate) fn value_at(&self, step: i64) -> f64 {
        let value = self.offset + step as f64 * self.spacing;
        match self.period {
            Some(period) => mln_style::math::wrap(value, 0.0, period),
            None => value,
        }
    }

    /// Shortest signed delta from `from` to `to`, respecting circular wrap.
    #[must_use]
    pub(crate) fn signed_delta(circular: bool, from: f64, to: f64) -> f64 {
        if circular { mln_style::math::wrap(to - from, -180.0, 180.0) } else { to - from }
    }

    /// Unsigned distance between `a` and `b`, respecting circular wrap.
    #[must_use]
    pub(crate) fn distance(circular: bool, a: f64, b: f64) -> f64 {
        Self::signed_delta(circular, a, b).abs()
    }

    /// Calls `visit` for each target step index lying inside `[low, high]`,
    /// stopping after `max_steps` total indices across all turns (zero heap
    /// allocation, using [`Self::circular_layout`] for circular grids).
    pub(crate) fn for_each_step_in_range(&self, low: f64, high: f64, max_steps: usize, mut visit: impl FnMut(i64)) {
        let mut emitted = 0usize;
        let mut emit_between = |lo: f64, hi: f64, min: f64, max: f64, spacing: f64| -> bool {
            if emitted >= max_steps {
                return true;
            }
            let remaining = (max_steps - emitted) as i64;
            let first = ((lo - self.offset) / spacing).ceil().max(min) as i64;
            let end = ((hi - self.offset) / spacing).floor().min(max) as i64;
            for step in first..=end.min(first.saturating_add(remaining - 1)) {
                visit(step);
                emitted += 1;
            }
            emitted >= max_steps
        };
        let Some(period) = self.period else {
            emit_between(low, high, f64::MIN, f64::MAX, self.spacing);
            return;
        };
        let (spacing, n, _) = self.circular_layout();
        let last = (n - 1.0).max(0.0);
        let first_turn = ((low - self.offset) / period).floor() as i64;
        let last_turn = ((high - self.offset) / period).floor() as i64;
        for turn in first_turn..=last_turn {
            let shift = period * turn as f64;
            if emit_between(low - shift, high - shift, 0.0, last, spacing) {
                break;
            }
        }
    }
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

        let z3 = axis.step(z2, -1.0);
        assert_abs_diff_eq!(z3, 22.0, epsilon = 1e-12);

        let z_catch = axis.step(22.35, 0.0);
        assert_abs_diff_eq!(z_catch, 22.35, epsilon = 1e-9);
        let z_more = axis.step(z_catch, 0.2);
        assert!(z_more > z_catch && z_more < 22.75);
    }

    #[test]
    fn axis_domain_step_crosses_zero_smoothly_for_locked_bearing() {
        let d = 15.0_f64.to_radians();
        let axis = AxisDomain::new(0.0, 0.0, -d, d, d, 0.45, BEARING_EPS);

        let pos = axis.step(0.0, 20.0_f64.to_radians());
        assert!(pos > 0.0 && pos < d);
        let neg = axis.step(pos, -40.0_f64.to_radians());
        assert!(neg < 0.0 && neg > -d);
        assert_abs_diff_eq!(neg, -rubber_band(20.0_f64.to_radians(), d, axis.resistance), epsilon = 1e-12);
    }

    #[test]
    fn periodic_grid_agrees_across_linear_and_circular_seams() {
        let collect = |grid: PeriodicGrid, lo: f64, hi: f64, cap: usize| {
            let mut out = Vec::new();
            grid.for_each_step_in_range(lo, hi, cap, |s| out.push(s));
            out
        };
        let linear = PeriodicGrid::new(1.0, 0.0, false).unwrap();
        assert_abs_diff_eq!(linear.nearest_delta(2.3), -0.3, epsilon = 1e-12);
        assert_eq!(collect(linear, -0.2, 2.1, 16), vec![0, 1, 2]);

        let circular = PeriodicGrid::new(200.0, 0.0, true).unwrap();
        assert_abs_diff_eq!(circular.nearest_delta(350.0), 10.0, epsilon = 1e-12);
        assert_abs_diff_eq!(circular.nearest_delta(195.0), 5.0, epsilon = 1e-12);
        assert_abs_diff_eq!(circular.value_at(1), 200.0, epsilon = 1e-12);
        assert_eq!(collect(circular, -10.0, 210.0, 16), vec![0, 1]);

        // Near-divisor spacing deduplicates the seam target consistently
        // across layout, nearest_delta, and step iteration.
        let near = PeriodicGrid::new(119.999_999_99, 0.0, true).unwrap();
        assert_eq!(near.circular_layout().1, 3.0);
        assert_eq!(collect(near, -1.0, 361.0, 16), vec![0, 1, 2, 0]);
        // Cap applies across turns, not per turn.
        assert_eq!(collect(near, -1.0, 361.0, 2), vec![0, 1]);
    }
}
