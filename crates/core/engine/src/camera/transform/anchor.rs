//! The planes that the camera's moves solve on, or on the globe the
//! spheres. A move around an anchor, a drag, a pinch, a turn or a tilt,
//! whether a command, a gesture or a momentum makes it, holds the location
//! its pointer grabbed under the pointer, on the plane at the height of the
//! ground it grabbed: over terrain the drawn ground, which is what the
//! pointer is on, and on the flat map sea level. A move without an anchor,
//! or around one whose line of sight doesn't meet the ground, moves the map
//! on the plane or the sphere at the center's altitude, which keeps the
//! center where it draws.

use mln_style::error::Error;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::geometry::Point;

use super::Transform;
use crate::camera::view::max_mercator_horizon_angle;
use crate::camera::{VerticalPerspectiveProjection, View};
use crate::geo::ScreenCoordinate;

/// How near the view's center, in squared pixels, an anchor stands at it:
/// a move around it leaves the center where it is.
const NEAR_CENTER: f64 = 1e-2;

/// How far up from the center to the eye, as a share of the way, the plane
/// a move holds its grabbed ground on can stand. Ground higher up is so
/// near the eye that a pointer's move holding it would carry the camera
/// only a sliver as far, and a drag into a hill would all but stop.
const MAX_ANCHOR_RISE: f64 = 0.9;

/// The most ground pixels (at the view's zoom) a flat-map pan moves per screen
/// pixel along the camera's forward axis. Below this gain, a drag holds the
/// grabbed ground 1:1 under the pointer; approaching the horizon and into the
/// sky, the gain saturates smoothly here instead of blowing up toward infinity.
const MAX_PAN_VERTICAL_GAIN: f64 = 3.0;

/// The most ground pixels (at the view's zoom) a flat-map pan moves per screen
/// pixel across the horizon. Keeps horizontal panning 1:1 at the view center
/// at every pitch while capping sideways speed near and above the horizon.
const MAX_PAN_HORIZONTAL_GAIN: f64 = 2.0;

/// Anchor ground reach (in units of [`anchor_reach_unit`]) up to which an
/// anchored zoom holds the ground under the pointer 1:1. Past this reach
/// toward the horizon, the effective ground reach saturates smoothly toward
/// [`ZOOM_ANCHOR_MAX_REACH`].
pub(crate) const ZOOM_ANCHOR_EXACT_REACH: f64 = 1.0;

/// Maximum effective ground reach (in units of [`anchor_reach_unit`]) of an
/// anchored zoom at the horizon.
pub(crate) const ZOOM_ANCHOR_MAX_REACH: f64 = 1.5;

/// Height above the horizon (as a fraction of viewport height) over which a
/// sky-anchored zoom decays smoothly from [`ZOOM_ANCHOR_MAX_REACH`] to a
/// center-anchored zoom.
pub(crate) const ZOOM_SKY_FADE_HEIGHT: f64 = 0.2;

/// Ground reach (in units of [`anchor_reach_unit`]) at which an anchored
/// bearing pivot begins sliding toward the view center, and where it reaches
/// the center.
pub(crate) const PIVOT_BEARING_EXACT_REACH: f64 = 1.2;
pub(crate) const PIVOT_BEARING_CENTERED_REACH: f64 = 2.4;

/// Dimensionless pitch-pivot sensitivity (`reach / (unit * cos_incidence)`)
/// at which an anchored pitch pivot begins sliding toward the view center,
/// and where it reaches the center. Captures the quadratic `1 / q^2` blowup
/// of tilting around a near-horizon anchor.
pub(crate) const PIVOT_PITCH_EXACT_SENSITIVITY: f64 = 3.0;
pub(crate) const PIVOT_PITCH_CENTERED_SENSITIVITY: f64 = 8.0;

/// Reference pixel scale for anchor reach thresholds: the camera-to-center
/// distance, or the viewport half-diagonal on ultrawide views so every
/// on-screen pixel at 0° pitch stays inside the exact zone.
pub(crate) fn anchor_reach_unit(view: &View) -> f64 {
    let size = view.size();
    let d = 0.5 * f64::from(size.height) / (view.perspective_fov() / 2.0).tan();
    let half_diag = 0.5 * f64::from(size.width).hypot(f64::from(size.height));
    d.max(half_diag)
}

/// C^1 hyperbolic saturation: identity up to `exact`, smoothly approaching
/// `max` as `value -> infinity`.
pub(crate) fn saturate_reach(value: f64, exact: f64, max: f64) -> f64 {
    if value <= exact {
        return value;
    }
    let room = max - exact;
    let excess = value - exact;
    exact + room * excess / (room + excess)
}

/// Smoothstep from 0 at `edge0` to 1 at `edge1` with zero slope at both ends.
/// Edges may be given in either order.
pub(crate) fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Unrolled camera screen frame about the padded view center for flat-map
/// horizon math (`u` right along the horizon, `v` up toward the horizon), of
/// an upright view, including when the camera leans backwards.
pub(crate) struct FlatCameraFrame {
    center: ScreenCoordinate,
    pub(crate) d: f64,
    pub(crate) sin_psi: f64,
    pub(crate) cos_psi: f64,
    pub(crate) sin_p: f64,
    pub(crate) cos_p: f64,
}

impl FlatCameraFrame {
    pub(crate) fn from_view(view: &View) -> Self {
        let size = view.size();
        let center = view.padding().center_in(size);
        let d = 0.5 * f64::from(size.height) / (view.perspective_fov() / 2.0).tan();
        let (pitch, roll) = view.upright_pitch_and_roll();
        let (sin_psi, cos_psi) = (roll - view.north_orientation_angle()).sin_cos();
        let (sin_p, cos_p) = pitch.sin_cos();
        Self { center, d, sin_psi, cos_psi, sin_p, cos_p }
    }

    pub(crate) fn to_unrolled(&self, p: &ScreenCoordinate) -> (f64, f64) {
        let sx = p.x - self.center.x;
        let sy = self.center.y - p.y;
        (sx * self.cos_psi + sy * self.sin_psi, -sx * self.sin_psi + sy * self.cos_psi)
    }

    pub(crate) fn to_screen(&self, u: f64, v: f64) -> ScreenCoordinate {
        let sx = u * self.cos_psi - v * self.sin_psi;
        let sy = u * self.sin_psi + v * self.cos_psi;
        ScreenCoordinate::new(self.center.x + sx, self.center.y - sy)
    }

    fn q(&self, v: f64) -> f64 {
        self.cos_p - (v / self.d) * self.sin_p
    }
}

impl Transform {
    /// The height of the plane on which a move around `anchor` (y down)
    /// holds the ground the pointer grabbed under `grabbed`, the pointer
    /// before the move: the ground's height, but no higher than
    /// [`MAX_ANCHOR_RISE`] of the way up from the center to the eye, where
    /// higher ground slips from under the pointer as smoothly as it rises
    /// past that. On the globe the plane is the sphere at that height.
    ///
    /// `None`, for the plane at the center's altitude, where the pointer
    /// grabbed no ground ([`Self::grabbed_height`]), for a pivot (`grabbed`
    /// is `anchor`) at the view's center, and where the plane can't hold the
    /// anchor or the grabbed point ([`sees_plane`]), such as one above the
    /// horizon.
    pub(super) fn anchor_plane(&self, grabbed: &ScreenCoordinate, anchor: &ScreenCoordinate) -> Option<f64> {
        let view = self.view();
        let altitude = view.center_altitude();
        let ceiling = altitude + MAX_ANCHOR_RISE * (view.eye_position().z - altitude);
        let height = self.grabbed_height(grabbed)?.min(ceiling);
        let center = view.padding().center_in(view.size());
        // A pivot at the center leaves the center where it is.
        let pivot = grabbed == anchor && (anchor.x - center.x).powi(2) + (anchor.y - center.y).powi(2) < NEAR_CENTER;
        let sees = |point: &ScreenCoordinate| sees_plane(view, point, height);
        (!pivot && sees(anchor) && sees(grabbed)).then_some(height)
    }

    /// The height of the ground a move grabs under `grabbed` (y down): over
    /// terrain, the drawn ground that the point's line of sight meets, or
    /// `None` where it meets none or before any was drawn; on the flat map,
    /// sea level.
    pub(super) fn grabbed_height(&self, grabbed: &ScreenCoordinate) -> Option<f64> {
        let Some(terrain) = &self.terrain else { return Some(0.0) };
        let view = self.view();
        Some(view.ground_at_pixel(grabbed, terrain.elevation.as_deref()?)?.height)
    }

    /// Clamps a plane height below the camera eye by [`MAX_ANCHOR_RISE`] of the
    /// way up from the center to the eye.
    pub(super) fn clamp_anchor_height(&self, height: f64) -> f64 {
        let view = self.view();
        let altitude = view.center_altitude();
        let ceiling = altitude + MAX_ANCHOR_RISE * (view.eye_position().z - altitude);
        height.min(ceiling)
    }

    /// The height of the plane, or on the globe the sphere, on which a move
    /// around `anchor` (y down) holds the location the pointer grabbed under
    /// `grabbed` ([`Self::anchor_plane`]), or else the center's altitude.
    pub(super) fn anchor_height(&self, grabbed: &ScreenCoordinate, anchor: &ScreenCoordinate) -> f64 {
        self.anchor_plane(grabbed, anchor).unwrap_or(self.view().center_altitude())
    }

    /// The center that moves the location on the plane `height` meters
    /// above sea level under `from` to `to`, both screen points (y down),
    /// unwrapped.
    pub(super) fn center_moving_on_plane(
        &self,
        from: &ScreenCoordinate,
        to: &ScreenCoordinate,
        height: f64,
    ) -> Result<LatLng, Error> {
        let location = self.screen_coordinate_to_lat_lng_at(from, height, WrapMode::Unwrapped)?;
        self.state.center_for_lat_lng_at(&location, to, height)
    }

    /// The center that pans the flat map on the plane `height` meters above
    /// sea level from `from` to `to` (both screen points, y down), unwrapped.
    ///
    /// While both endpoints lie in the well-conditioned perspective zone
    /// (vertical gain at most [`MAX_PAN_VERTICAL_GAIN`] and horizontal gain at
    /// most [`MAX_PAN_HORIZONTAL_GAIN`]) on the map surface, this matches
    /// [`Self::center_moving_on_plane`] so grabbed ground stays 1:1 under the
    /// pointer. Approaching the horizon and into the sky, both gains saturate
    /// smoothly with no discontinuity across the horizon and no sideways drift
    /// for vertical drags in the sky.
    pub(super) fn center_panning_on_plane(
        &self,
        from: &ScreenCoordinate,
        to: &ScreenCoordinate,
        height: f64,
    ) -> Result<LatLng, Error> {
        let view = self.view();
        let size = view.size();
        if !from.x.is_finite()
            || !from.y.is_finite()
            || !to.x.is_finite()
            || !to.y.is_finite()
            || size.is_empty()
            || view.params().camera_projection.is_oblique()
            || view.is_globe()
        {
            return self.center_moving_on_plane(from, to, height);
        }

        let frame = FlatCameraFrame::from_view(view);
        let d = frame.d;
        let eye_height_px = (view.eye_position().z - height) / view.meters_per_pixel();
        let h0 = eye_height_px / d;

        let (u1, v1) = frame.to_unrolled(from);
        let (u2, v2) = frame.to_unrolled(to);

        let (sin_p, cos_p) = (frame.sin_p, frame.cos_p);
        let (dx_ground, dy_ground) = if !h0.is_finite() || h0 <= 0.0 {
            (u2 - u1, (v2 - v1) * MAX_PAN_VERTICAL_GAIN)
        } else if sin_p.abs() < 1e-9 {
            if sees_plane(view, from, height) && sees_plane(view, to, height) {
                return self.center_moving_on_plane(from, to, height);
            }
            let scale = h0 / cos_p;
            ((u2 - u1) * scale, (v2 - v1) * scale)
        } else {
            let (q1, q2) = (frame.q(v1), frame.q(v2));
            let q_y_min = (h0 / MAX_PAN_VERTICAL_GAIN).sqrt();
            let q_x_min = h0 / MAX_PAN_HORIZONTAL_GAIN;
            let q_exact_min = q_y_min.max(q_x_min);

            if q1 >= q_exact_min && q2 >= q_exact_min && sees_plane(view, from, height) && sees_plane(view, to, height)
            {
                return self.center_moving_on_plane(from, to, height);
            }

            // C^1 vertical potential: exact below `v_y0` (where `q == q_y_min`),
            // linear at `MAX_PAN_VERTICAL_GAIN` above `v_y0` across the horizon
            // and into the sky.
            let v_y0 = d * (cos_p - q_y_min) / sin_p;
            let y_at = |v: f64, qv: f64| {
                if qv >= q_y_min {
                    h0 * d / (sin_p * qv)
                } else {
                    h0 * d / (sin_p * q_y_min) + MAX_PAN_VERTICAL_GAIN * (v - v_y0)
                }
            };
            let dy = y_at(v2, q2) - y_at(v1, q1);

            // Horizontal gain caps smoothly at `MAX_PAN_HORIZONTAL_GAIN`.
            let gx = |qv: f64| h0 / qv.max(q_x_min);
            let dx_horiz = f64::midpoint(gx(q1), gx(q2)) * (u2 - u1);

            // C^1 perspective convergence potential: matches `h0 / q` in the
            // exact zone, tapers smoothly to zero slope at the horizon (`q == 0`),
            // and stays constant in the sky (`q <= 0`).
            let conv_at = |qv: f64| {
                if qv >= q_y_min {
                    h0 / qv
                } else if qv > 0.0 {
                    h0 / q_y_min + 0.5 * MAX_PAN_VERTICAL_GAIN * (q_y_min * q_y_min - qv * qv) / q_y_min
                } else {
                    1.5 * h0 / q_y_min
                }
            };
            let dx_conv = f64::midpoint(u1, u2) * (conv_at(q2) - conv_at(q1));

            (dx_horiz + dx_conv, dy)
        };

        // Shift the center by `-(dx_ground, dy_ground)` in the camera's ground
        // basis (world pixels: x east, y south).
        let (sin_b, cos_b) = view.upright_bearing_rad().sin_cos();
        let world_dx = -dx_ground * cos_b - dy_ground * sin_b;
        let world_dy = -dx_ground * sin_b + dy_ground * cos_b;

        let scale = view.scale();
        let world = view.world();
        let center_coord = world.project(&view.center(WrapMode::Unwrapped), scale);
        world.unproject(&Point::new(center_coord.x + world_dx, center_coord.y + world_dy), scale, WrapMode::Unwrapped)
    }

    /// Conditions an anchored flat-map zoom at `anchor` (y down) on plane
    /// `height`, returning the screen point and plane height to hold, or
    /// `None` to zoom around the padded view center.
    ///
    /// Inside [`ZOOM_ANCHOR_EXACT_REACH`], this returns the raw anchor and
    /// `height` untouched so normal-tilt and foreground zooms stay 1:1 under
    /// the pointer. Approaching the horizon, the effective ground reach
    /// saturates smoothly toward [`ZOOM_ANCHOR_MAX_REACH`] while preserving the
    /// direction toward the pointer; above the horizon it decays smoothly to
    /// center-zoom over [`ZOOM_SKY_FADE_HEIGHT`] of the viewport height.
    pub(super) fn conditioned_zoom_anchor(
        &self,
        anchor: &ScreenCoordinate,
        height: f64,
    ) -> Option<(ScreenCoordinate, f64)> {
        let view = self.view();
        let size = view.size();
        if !anchor.x.is_finite()
            || !anchor.y.is_finite()
            || size.is_empty()
            || view.params().camera_projection.is_oblique()
            || view.is_globe()
        {
            return Some((*anchor, height));
        }
        let frame = FlatCameraFrame::from_view(view);
        if frame.sin_p.abs() < 1e-9 {
            return Some((*anchor, height));
        }

        let (u, v) = frame.to_unrolled(anchor);
        let q = frame.q(v);
        let unit = anchor_reach_unit(view);
        // Pure zoom displacement scales `(cos_p * u, v) / q` regardless of
        // plane height `h`. Write `w = (cos_p * u, v)` so the horizon (`q = 0`)
        // has no singularity.
        let (wx, wy) = (frame.cos_p * u, v);
        let w_len = wx.hypot(wy);
        // Fold the far-plane margin into `r_max` and `r_exact` along this ray's
        // forward component (`tilde_y <= r_far`) before the exact/saturated
        // split so crossing `r_exact` stays continuous even past 88.2° pitch,
        // without restricting foreground (`v <= 0`) anchors.
        let max_v = frame.d * (max_mercator_horizon_angle() - view.pitch().abs()).tan() * 0.95;
        let (r_exact, r_max) = if v > 0.0 {
            if max_v <= 0.0 {
                return None;
            }
            let q_far = frame.q(max_v);
            let r_far = if q_far > 1e-9 { max_v / q_far } else { f64::INFINITY };
            let (dir_y, dir_len) =
                if q > 0.0 { (wy, w_len) } else { (frame.d / frame.sin_p, u.hypot(frame.d / frame.sin_p)) };
            let r_far_ray = if dir_y > 1e-12 { r_far * (dir_len / dir_y) } else { f64::INFINITY };
            let r_max = (ZOOM_ANCHOR_MAX_REACH * unit).min(r_far_ray);
            let r_exact = (ZOOM_ANCHOR_EXACT_REACH * unit).min(0.8 * r_max);
            (r_exact, r_max)
        } else {
            (ZOOM_ANCHOR_EXACT_REACH * unit, ZOOM_ANCHOR_MAX_REACH * unit)
        };

        if q > 0.0 && w_len <= r_exact * q && sees_plane(view, anchor, height) {
            return Some((*anchor, height));
        }

        // Past the edge of a registered projection on visible ground, hold
        // nothing rather than pulling an out-of-domain anchor inward.
        if q > 0.0
            && let Some((near, far)) = view.pixel_ray(anchor)
            && far.z < near.z
            && far.z <= height
            && height < near.z
            && !view.has_lat_lng_at(anchor, height)
        {
            return None;
        }

        let (tilde_x, tilde_y) = if q > 0.0 {
            if w_len <= r_exact * q {
                (wx / q, wy / q)
            } else if w_len <= 1e-12 {
                return None;
            } else {
                let room = r_max - r_exact;
                let excess_q = w_len - r_exact * q;
                let r_tilde = if room > 0.0 { r_exact + room * excess_q / (room * q + excess_q) } else { r_max };
                (r_tilde * wx / w_len, r_tilde * wy / w_len)
            }
        } else {
            let v_horizon = frame.d * frame.cos_p / frame.sin_p;
            let sky_fade = smoothstep(ZOOM_SKY_FADE_HEIGHT * f64::from(size.height), 0.0, v - v_horizon);
            if sky_fade <= 0.0 {
                return None;
            }
            let (hx, hy) = (u, frame.d / frame.sin_p);
            let h_len = hx.hypot(hy);
            if h_len <= 1e-12 {
                return None;
            }
            let r_tilde = r_max * sky_fade;
            (r_tilde * hx / h_len, r_tilde * hy / h_len)
        };

        // Project the bounded ground offset back to a screen point on the
        // center-altitude plane (`h0 = cos_p`). Because `r_tilde <= r_far`,
        // `tilde_v <= max_v` holds automatically.
        let denom = tilde_y * frame.sin_p + frame.d;
        if denom <= 1e-9 || !denom.is_finite() {
            return None;
        }
        let tilde_u = tilde_x * frame.d / denom;
        let tilde_v = frame.d * tilde_y * frame.cos_p / denom;

        let out = frame.to_screen(tilde_u, tilde_v);
        let center_alt = view.center_altitude();
        sees_plane(view, &out, center_alt).then_some((out, center_alt))
    }

    /// Conditions an anchored flat-map bearing or pitch pivot at `anchor`
    /// (y down) on plane `height`, returning the screen point to pivot
    /// around, or `None` to pivot around the padded view center.
    ///
    /// Slides smoothly toward the padded view center as the pivot's ground
    /// swing per radian grows past [`PIVOT_BEARING_EXACT_REACH`] (or
    /// [`PIVOT_PITCH_EXACT_SENSITIVITY`] when pitching, which blows up as
    /// `1 / q^2`), reaching the center well before the horizon.
    pub(super) fn conditioned_flat_pivot_anchor(
        &self,
        anchor: &ScreenCoordinate,
        height: f64,
        changes_bearing: bool,
        changes_pitch: bool,
    ) -> Option<ScreenCoordinate> {
        let view = self.view();
        let size = view.size();
        if !anchor.x.is_finite()
            || !anchor.y.is_finite()
            || size.is_empty()
            || view.params().camera_projection.is_oblique()
            || view.is_globe()
        {
            return Some(*anchor);
        }
        let frame = FlatCameraFrame::from_view(view);
        if frame.sin_p.abs() < 1e-9 {
            return Some(*anchor);
        }
        if !sees_plane(view, anchor, height) {
            return None;
        }

        let (u, v) = frame.to_unrolled(anchor);
        let q = frame.q(v);
        if q <= 1e-9 {
            return None;
        }
        let eye_height_px = (view.eye_position().z - height) / view.meters_per_pixel();
        let h0 = eye_height_px / frame.d;
        if !h0.is_finite() || h0 <= 0.0 {
            return None;
        }

        let x_ground = h0 * u / q;
        let y_ground = h0 * (frame.d * frame.sin_p + v * frame.cos_p) / q - frame.d * frame.sin_p;
        let reach = x_ground.hypot(y_ground);
        let unit = anchor_reach_unit(view);
        let norm_reach = reach / unit;

        let mut weight = 1.0_f64;
        if changes_bearing {
            weight = weight.min(smoothstep(PIVOT_BEARING_CENTERED_REACH, PIVOT_BEARING_EXACT_REACH, norm_reach));
        }
        if changes_pitch {
            let pitch_sensitivity = norm_reach / q;
            weight = weight.min(smoothstep(
                PIVOT_PITCH_CENTERED_SENSITIVITY,
                PIVOT_PITCH_EXACT_SENSITIVITY,
                pitch_sensitivity,
            ));
            let q_far = max_mercator_horizon_angle().cos();
            weight = weight.min(smoothstep(q_far, q_far * 2.5, q));
        }

        if weight <= 0.0 {
            return None;
        }
        if weight >= 1.0 {
            return Some(*anchor);
        }
        Some(ScreenCoordinate::new(
            frame.center.x + (anchor.x - frame.center.x) * weight,
            frame.center.y + (anchor.y - frame.center.y) * weight,
        ))
    }
}

/// Whether a move can hold a location on the plane `height` meters above
/// sea level under `point` of `view`, measured from the top edge (y down):
/// whether the point's line of sight starts above the plane and descends to
/// meet it before the far plane, which the view fits to the horizon, at a
/// place with a location of its own ([`View::has_lat_lng_at`]), which past a
/// registered projection's edge it hasn't. It asks the line itself, which a
/// roll turns away from the screen's rows. On the globe the plane is the sphere
/// at that height, which the eye must be above and the line must meet. Never
/// while the view shows nothing.
pub(super) fn sees_plane(view: &View, point: &ScreenCoordinate, height: f64) -> bool {
    if view.is_globe() {
        let above =
            view.globe_camera_position().length() > 1.0 + height / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS;
        return above && VerticalPerspectiveProjection::screen_coordinate_hits_globe(view, point, height);
    }
    let Some((near, far)) = view.pixel_ray(point) else { return false };
    far.z < near.z && far.z <= height && height < near.z && view.has_lat_lng_at(point, height)
}
