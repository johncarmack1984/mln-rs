//! Ground/sphere anchor planes and near-horizon pan/zoom/pivot conditioning.

use mln_style::error::Error;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::geometry::Point;

use super::Transform;
use crate::camera::view::max_mercator_horizon_angle;
use crate::camera::{VerticalPerspectiveProjection, View};
use crate::geo::ScreenCoordinate;

const NEAR_CENTER: f64 = 1e-2;
const MAX_ANCHOR_RISE: f64 = 0.9;
const MAX_PAN_VERTICAL_GAIN: f64 = 3.0;
const MAX_PAN_HORIZONTAL_GAIN: f64 = 2.0;

pub(crate) const ZOOM_ANCHOR_EXACT_REACH: f64 = 1.0;
pub(crate) const ZOOM_ANCHOR_MAX_REACH: f64 = 1.5;
pub(crate) const ZOOM_SKY_FADE_HEIGHT: f64 = 0.2;
pub(crate) const PIVOT_BEARING_EXACT_REACH: f64 = 1.2;
pub(crate) const PIVOT_BEARING_CENTERED_REACH: f64 = 2.4;
pub(crate) const PIVOT_PITCH_EXACT_SENSITIVITY: f64 = 3.0;
pub(crate) const PIVOT_PITCH_CENTERED_SENSITIVITY: f64 = 8.0;

pub(crate) fn anchor_reach_unit(view: &View) -> f64 {
    let size = view.size();
    let d = 0.5 * f64::from(size.height) / (view.perspective_fov() / 2.0).tan();
    d.max(0.5 * f64::from(size.width).hypot(f64::from(size.height)))
}

/// C^1 hyperbolic saturation: identity up to `exact`, approaching `max` smoothly.
pub(crate) fn saturate_reach(value: f64, exact: f64, max: f64) -> f64 {
    if value <= exact {
        return value;
    }
    let (room, excess) = (max - exact, value - exact);
    exact + room * excess / (room + excess)
}

pub(crate) fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Unrolled camera screen frame about the padded view center (`u` right, `v` up toward horizon).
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
        let (sx, sy) = (p.x - self.center.x, self.center.y - p.y);
        (sx * self.cos_psi + sy * self.sin_psi, -sx * self.sin_psi + sy * self.cos_psi)
    }

    pub(crate) fn to_screen(&self, u: f64, v: f64) -> ScreenCoordinate {
        ScreenCoordinate::new(
            self.center.x + u * self.cos_psi - v * self.sin_psi,
            self.center.y - (u * self.sin_psi + v * self.cos_psi),
        )
    }

    fn q(&self, v: f64) -> f64 {
        self.cos_p - (v / self.d) * self.sin_p
    }
}

fn can_condition_flat(view: &View, p: &ScreenCoordinate) -> bool {
    p.x.is_finite()
        && p.y.is_finite()
        && !view.size().is_empty()
        && !view.params().camera_projection.is_oblique()
        && !view.is_globe()
}

impl Transform {
    pub(super) fn clamp_anchor_height(&self, height: f64) -> f64 {
        let view = self.view();
        let alt = view.center_altitude();
        height.min(alt + MAX_ANCHOR_RISE * (view.eye_position().z - alt))
    }

    pub(super) fn anchor_plane(&self, grabbed: &ScreenCoordinate, anchor: &ScreenCoordinate) -> Option<f64> {
        let view = self.view();
        let height = self.clamp_anchor_height(self.grabbed_height(grabbed)?);
        let center = view.padding().center_in(view.size());
        let pivot = grabbed == anchor && (anchor.x - center.x).powi(2) + (anchor.y - center.y).powi(2) < NEAR_CENTER;
        (!pivot && sees_plane(view, anchor, height) && sees_plane(view, grabbed, height)).then_some(height)
    }

    pub(super) fn grabbed_height(&self, grabbed: &ScreenCoordinate) -> Option<f64> {
        let Some(terrain) = &self.terrain else { return Some(0.0) };
        Some(self.view().ground_at_pixel(grabbed, terrain.elevation.as_deref()?)?.height)
    }

    pub(super) fn anchor_height(&self, grabbed: &ScreenCoordinate, anchor: &ScreenCoordinate) -> f64 {
        self.anchor_plane(grabbed, anchor).unwrap_or(self.view().center_altitude())
    }

    pub(super) fn center_moving_on_plane(
        &self,
        from: &ScreenCoordinate,
        to: &ScreenCoordinate,
        height: f64,
    ) -> Result<LatLng, Error> {
        let location = self.screen_coordinate_to_lat_lng_at(from, height, WrapMode::Unwrapped)?;
        self.state.center_for_lat_lng_at(&location, to, height)
    }

    /// Flat-map pan on plane `height` with smooth gain saturation near/above the horizon.
    pub(super) fn center_panning_on_plane(
        &self,
        from: &ScreenCoordinate,
        to: &ScreenCoordinate,
        height: f64,
    ) -> Result<LatLng, Error> {
        let view = self.view();
        if !can_condition_flat(view, from) || !to.x.is_finite() || !to.y.is_finite() {
            return self.center_moving_on_plane(from, to, height);
        }
        let frame = FlatCameraFrame::from_view(view);
        let d = frame.d;
        let h0 = (view.eye_position().z - height) / view.meters_per_pixel() / d;
        let ((u1, v1), (u2, v2)) = (frame.to_unrolled(from), frame.to_unrolled(to));
        let (sin_p, cos_p) = (frame.sin_p, frame.cos_p);

        let (dx_ground, dy_ground) = if !h0.is_finite() || h0 <= 0.0 {
            (u2 - u1, (v2 - v1) * MAX_PAN_VERTICAL_GAIN)
        } else if sin_p.abs() < 1e-9 {
            if sees_plane(view, from, height) && sees_plane(view, to, height) {
                return self.center_moving_on_plane(from, to, height);
            }
            let s = h0 / cos_p;
            ((u2 - u1) * s, (v2 - v1) * s)
        } else {
            let (q1, q2) = (frame.q(v1), frame.q(v2));
            let q_y_min = (h0 / MAX_PAN_VERTICAL_GAIN).sqrt();
            let q_x_min = h0 / MAX_PAN_HORIZONTAL_GAIN;
            let q_exact = q_y_min.max(q_x_min);
            if q1 >= q_exact && q2 >= q_exact && sees_plane(view, from, height) && sees_plane(view, to, height) {
                return self.center_moving_on_plane(from, to, height);
            }
            let v_y0 = d * (cos_p - q_y_min) / sin_p;
            let y_at = |v: f64, qv: f64| {
                if qv >= q_y_min {
                    h0 * d / (sin_p * qv)
                } else {
                    h0 * d / (sin_p * q_y_min) + MAX_PAN_VERTICAL_GAIN * (v - v_y0)
                }
            };
            let gx = |qv: f64| h0 / qv.max(q_x_min);
            let conv_at = |qv: f64| {
                if qv >= q_y_min {
                    h0 / qv
                } else if qv > 0.0 {
                    h0 / q_y_min + 0.5 * MAX_PAN_VERTICAL_GAIN * (q_y_min * q_y_min - qv * qv) / q_y_min
                } else {
                    1.5 * h0 / q_y_min
                }
            };
            (
                f64::midpoint(gx(q1), gx(q2)) * (u2 - u1) + f64::midpoint(u1, u2) * (conv_at(q2) - conv_at(q1)),
                y_at(v2, q2) - y_at(v1, q1),
            )
        };

        let (sin_b, cos_b) = view.upright_bearing_rad().sin_cos();
        let (scale, world) = (view.scale(), view.world());
        let cc = world.project(&view.center(WrapMode::Unwrapped), scale);
        world.unproject(
            &Point::new(cc.x - dx_ground * cos_b - dy_ground * sin_b, cc.y - dx_ground * sin_b + dy_ground * cos_b),
            scale,
            WrapMode::Unwrapped,
        )
    }

    pub(super) fn conditioned_zoom_anchor(
        &self,
        anchor: &ScreenCoordinate,
        height: f64,
    ) -> Option<(ScreenCoordinate, f64)> {
        let view = self.view();
        if !can_condition_flat(view, anchor) {
            return Some((*anchor, height));
        }
        let frame = FlatCameraFrame::from_view(view);
        if frame.sin_p.abs() < 1e-9 {
            return Some((*anchor, height));
        }
        let (u, v) = frame.to_unrolled(anchor);
        let q = frame.q(v);
        let unit = anchor_reach_unit(view);
        let (wx, wy) = (frame.cos_p * u, v);
        let w_len = wx.hypot(wy);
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
            ((ZOOM_ANCHOR_EXACT_REACH * unit).min(0.8 * r_max), r_max)
        } else {
            (ZOOM_ANCHOR_EXACT_REACH * unit, ZOOM_ANCHOR_MAX_REACH * unit)
        };

        if q > 0.0 && w_len <= r_exact * q && sees_plane(view, anchor, height) {
            return Some((*anchor, height));
        }
        if q > 0.0
            && let Some((near, far)) = view.line_of_sight(anchor)
            && far.z < near.z
            && far.z <= height
            && height < near.z
            && !view.has_lat_lng_at(anchor, height)
        {
            return None;
        }

        let (tx, ty) = if q > 0.0 {
            if w_len <= r_exact * q {
                (wx / q, wy / q)
            } else if w_len <= 1e-12 {
                return None;
            } else {
                let (room, excess_q) = (r_max - r_exact, w_len - r_exact * q);
                let r_tilde = if room > 0.0 { r_exact + room * excess_q / (room * q + excess_q) } else { r_max };
                (r_tilde * wx / w_len, r_tilde * wy / w_len)
            }
        } else {
            let sky_fade = smoothstep(
                ZOOM_SKY_FADE_HEIGHT * f64::from(view.size().height),
                0.0,
                v - frame.d * frame.cos_p / frame.sin_p,
            );
            let (hx, hy) = (u, frame.d / frame.sin_p);
            let h_len = hx.hypot(hy);
            if sky_fade <= 0.0 || h_len <= 1e-12 {
                return None;
            }
            let r_tilde = r_max * sky_fade;
            (r_tilde * hx / h_len, r_tilde * hy / h_len)
        };

        let denom = ty * frame.sin_p + frame.d;
        if denom <= 1e-9 || !denom.is_finite() {
            return None;
        }
        let out = frame.to_screen(tx * frame.d / denom, frame.d * ty * frame.cos_p / denom);
        let alt = view.center_altitude();
        sees_plane(view, &out, alt).then_some((out, alt))
    }

    pub(super) fn conditioned_flat_pivot_anchor(
        &self,
        anchor: &ScreenCoordinate,
        height: f64,
        changes_bearing: bool,
        changes_pitch: bool,
    ) -> Option<ScreenCoordinate> {
        let view = self.view();
        if !can_condition_flat(view, anchor) {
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
        let h0 = (view.eye_position().z - height) / view.meters_per_pixel() / frame.d;
        if q <= 1e-9 || !h0.is_finite() || h0 <= 0.0 {
            return None;
        }
        let x_g = h0 * u / q;
        let y_g = h0 * (frame.d * frame.sin_p + v * frame.cos_p) / q - frame.d * frame.sin_p;
        let norm_reach = x_g.hypot(y_g) / anchor_reach_unit(view);

        let mut weight = 1.0_f64;
        if changes_bearing {
            weight = weight.min(smoothstep(PIVOT_BEARING_CENTERED_REACH, PIVOT_BEARING_EXACT_REACH, norm_reach));
        }
        if changes_pitch {
            weight =
                weight.min(smoothstep(PIVOT_PITCH_CENTERED_SENSITIVITY, PIVOT_PITCH_EXACT_SENSITIVITY, norm_reach / q));
            let q_far = max_mercator_horizon_angle().cos();
            weight = weight.min(smoothstep(q_far, q_far * 2.5, q));
        }
        if weight <= 0.0 {
            None
        } else if weight >= 1.0 {
            Some(*anchor)
        } else {
            Some(ScreenCoordinate::new(
                frame.center.x + (anchor.x - frame.center.x) * weight,
                frame.center.y + (anchor.y - frame.center.y) * weight,
            ))
        }
    }
}

pub(super) fn sees_plane(view: &View, point: &ScreenCoordinate, height: f64) -> bool {
    if view.is_globe() {
        let above =
            view.globe_camera_position().length() > 1.0 + height / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS;
        return above && VerticalPerspectiveProjection::screen_coordinate_hits_globe(view, point, height);
    }
    let Some((near, far)) = view.line_of_sight(point) else { return false };
    far.z < near.z && far.z <= height && height < near.z && view.has_lat_lng_at(point, height)
}
