use std::sync::Arc;

use glam::Vec3;
use mln_style::expression::Dependency;
use mln_style::light::{Light, LightPaint};
use mln_style::property::{EvaluatedProperties, TransitioningProperties};
use mln_style::{PropertyEvaluationParameters, TransitionParameters};

use crate::camera::View;
use crate::render::shadow::{globe_light_position, light_position};

/// Evaluated per-frame lighting vectors and RGB terms for ground, terrain,
/// globe, and shadow shading.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct GroundLight {
    /// Normalized light direction in the map frame (`x` east, `y` south, `z` up).
    pub(crate) map_dir: [f32; 3],
    /// Normalized light direction in the globe's unit-sphere frame.
    pub(crate) globe_dir: [f32; 3],
    /// Ambient light RGB (`ambient_color * ambient_intensity`, or
    /// `color * (1 - intensity)` when unset).
    pub(crate) ambient: [f32; 3],
    /// Direct light RGB (`color * intensity`).
    pub(crate) direct: [f32; 3],
    /// Flat horizontal `N · L` (`clamp(map_dir.z, 0.0, 1.0)`).
    pub(crate) flat_ndotl: f32,
}

impl GroundLight {
    /// Derives normalized directional vectors and ambient/direct RGB terms from
    /// `light` in `view`.
    #[must_use]
    pub(crate) fn of(light: LightPaint<'_>, view: &View) -> Self {
        let normalize = |raw: [f32; 3]| {
            let v = Vec3::from_array(raw);
            let len = v.length();
            if len.is_finite() && len > 1e-6 { (v / len).to_array() } else { [0.0, 0.0, 1.0] }
        };
        let map_dir = normalize(light_position(light, view));
        let globe_dir = normalize(globe_light_position(light, view));
        let intensity = light.intensity().clamp(0.0, 1.0);
        let [lr, lg, lb, _] = light.color().to_premultiplied();
        let direct = [lr * intensity, lg * intensity, lb * intensity];
        let ambient = if let Some((color, ambient_intensity)) = light.ambient() {
            let i = ambient_intensity.clamp(0.0, 1.0);
            let [r, g, b, _] = color.to_premultiplied();
            [r * i, g * i, b * i]
        } else {
            let i = 1.0 - intensity;
            [lr * i, lg * i, lb * i]
        };
        let flat_ndotl = map_dir[2].clamp(0.0, 1.0);
        Self { map_dir, globe_dir, ambient, direct, flat_ndotl }
    }

    /// Per-channel RGB lighting factor `mix(1, min(1, ambient + direct * flat_ndotl), lighting_mix)`
    /// for flat horizontal Mercator surfaces (used for solid background clears).
    #[must_use]
    pub(crate) fn flat_factor(&self, lighting_mix: f32) -> [f32; 3] {
        let mix = lighting_mix.clamp(0.0, 1.0);
        if mix <= 0.0 {
            return [1.0; 3];
        }
        std::array::from_fn(|c| {
            let lit = (self.ambient[c] + self.direct[c] * self.flat_ndotl).min(1.0);
            1.0 + (lit - 1.0) * mix
        })
    }

    /// Per-channel relative darkening `(1 - shadowed / unshadowed)` on flat
    /// horizontal ground for effective `shadow_intensity` in `[0, 1]`.
    ///
    /// The shadow pass multiplies an already lit surface, so both colors
    /// must include the layer's mix before taking their ratio.
    #[must_use]
    pub(crate) fn shadow_darkening_rgb(&self, shadow_intensity: f32, neutral: f32, mix: f32) -> [f32; 3] {
        if mix <= 0.0 {
            return [neutral; 3];
        }
        let s = shadow_intensity.clamp(0.0, 1.0);
        let unshadowed = self.flat_factor(mix);
        std::array::from_fn(|c| {
            if unshadowed[c] <= 1e-5 {
                return 0.0;
            }
            let lit = (self.ambient[c] + self.direct[c] * self.flat_ndotl * (1.0 - s)).min(1.0);
            let shadowed = (1.0 - mix) * (1.0 - neutral) + mix * lit;
            (1.0 - shadowed / unshadowed[c]).clamp(0.0, 1.0)
        })
    }
}

pub(crate) struct RenderLight {
    pub(crate) light: Arc<Light>,
    transitioning: TransitioningProperties,
    evaluated: EvaluatedProperties,
}

impl RenderLight {
    #[must_use]
    pub(crate) fn new(light: Arc<Light>) -> Self {
        let transitioning = light.untransitioned();
        RenderLight { light, transitioning, evaluated: EvaluatedProperties::defaults(Light::schema()) }
    }

    pub(crate) fn transition(&mut self, parameters: &TransitionParameters) {
        let prior = std::mem::take(&mut self.transitioning);
        self.transitioning = self.light.transitioned(parameters, prior);
    }

    pub(crate) fn evaluate(&mut self, parameters: &PropertyEvaluationParameters) {
        self.evaluated = self.transitioning.evaluate_with_previous(Light::schema(), parameters, &self.evaluated);
    }

    pub(crate) fn dependencies(&self) -> Dependency {
        self.transitioning.dependencies()
    }

    pub(crate) fn has_transition(&self) -> bool {
        self.transitioning.has_transition()
    }

    /// The light as last evaluated, or the spec's defaults before the first
    /// evaluation.
    pub(crate) fn evaluated(&self) -> LightPaint<'_> {
        LightPaint::new(&self.evaluated)
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use mln_style::color::Color;
    use mln_style::light::{Light, LightPaint, slots};
    use mln_style::property::{EvalProp, EvaluatedProperties};
    use mln_style::types::{LightAnchorType, Position};

    use super::GroundLight;
    use crate::camera::{NorthOrientation, TransformState, View};

    /// Light properties evaluated to the spec's defaults, except for
    /// `values`, which set constants by slot.
    fn evaluated_light(values: impl IntoIterator<Item = (usize, EvalProp)>) -> EvaluatedProperties {
        let mut light = EvaluatedProperties::defaults(Light::schema());
        for (slot, value) in values {
            if let Some(target) = light.get_mut(slot) {
                *target = value;
            }
        }
        light
    }

    fn light_with(
        position: Position,
        color: Color,
        intensity: f32,
        ambient_color: Option<Color>,
        ambient_intensity: Option<f32>,
    ) -> EvaluatedProperties {
        evaluated_light([
            (slots::ANCHOR, EvalProp::constant(LightAnchorType::Map)),
            (slots::POSITION, EvalProp::constant(position)),
            (slots::COLOR, EvalProp::constant(color)),
            (slots::INTENSITY, EvalProp::constant(intensity)),
            (slots::AMBIENT_COLOR, EvalProp::constant(ambient_color.unwrap_or(Color::NONE))),
            (
                slots::AMBIENT_INTENSITY,
                EvalProp::constant(ambient_intensity.unwrap_or(mln_style::interpolate::NO_NUMBER)),
            ),
        ])
    }

    fn with_anchor(mut light: EvaluatedProperties, anchor: LightAnchorType) -> EvaluatedProperties {
        if let Some(target) = light.get_mut(slots::ANCHOR) {
            *target = EvalProp::constant(anchor);
        }
        light
    }

    #[test]
    fn ground_light_normalizes_direction_and_matches_ambient_fallback() {
        let view = View::default();
        // Legacy r=1.15 should normalize to unit length.
        let props = light_with(Position::new([1.15, 210.0, 60.0]), Color::white(), 0.5, None, None);
        let gl = GroundLight::of(LightPaint::new(&props), &view);
        let len = (gl.map_dir[0].powi(2) + gl.map_dir[1].powi(2) + gl.map_dir[2].powi(2)).sqrt();
        assert_abs_diff_eq!(len, 1.0, epsilon = 1e-5);
        // Polar angle 60° => cos(60°) = 0.5.
        assert_abs_diff_eq!(gl.flat_ndotl, 0.5, epsilon = 1e-5);
        assert_abs_diff_eq!(gl.ambient[0], 0.5, epsilon = 1e-5);
        assert_abs_diff_eq!(gl.direct[0], 0.5, epsilon = 1e-5);
        // At mix = 1: ambient + direct * ndotl = 0.5 + 0.5 * 0.5 = 0.75.
        assert_abs_diff_eq!(gl.flat_factor(1.0)[0], 0.75, epsilon = 1e-5);
        assert_abs_diff_eq!(gl.flat_factor(0.0)[0], 1.0, epsilon = 1e-5);
        assert_abs_diff_eq!(gl.flat_factor(0.5)[0], 0.875, epsilon = 1e-5);
    }

    #[test]
    fn ground_shadow_darkening_shifts_warm_sun_toward_cool_ambient() {
        let view = View::default();
        // Overhead warm orange sun + cool blue ambient.
        let props = light_with(
            Position::new([1.0, 0.0, 0.0]),
            Color::rgba(1.0, 0.5, 0.0, 1.0),
            0.8,
            Some(Color::rgba(0.2, 0.4, 1.0, 1.0)),
            Some(0.5),
        );
        let gl = GroundLight::of(LightPaint::new(&props), &view);
        let d = gl.shadow_darkening_rgb(1.0, 0.8, 1.0);
        // Red loses almost all light (unshadowed = 0.1 + 0.8 = 0.9, shadowed = 0.1 => darkening = 8/9).
        assert_abs_diff_eq!(d[0], 8.0 / 9.0, epsilon = 1e-5);
        // Blue has zero direct light, so shadow removes nothing (unshadowed = shadowed = 0.5 => darkening = 0).
        assert_abs_diff_eq!(d[2], 0.0, epsilon = 1e-5);
        assert!(d[0] > d[1] && d[1] > d[2]);

        let half_lit = gl.flat_factor(0.5);
        let half_darkening = gl.shadow_darkening_rgb(1.0, 0.8, 0.5);
        // Half neutral shadow (0.2), half ambient ([0.1, 0.2, 0.5]).
        assert_abs_diff_eq!(half_lit[0] * (1.0 - half_darkening[0]), 0.15, epsilon = 1e-5);
        assert_abs_diff_eq!(half_lit[1] * (1.0 - half_darkening[1]), 0.20, epsilon = 1e-5);
        assert_abs_diff_eq!(half_lit[2] * (1.0 - half_darkening[2]), 0.35, epsilon = 1e-5);
    }

    #[test]
    fn a_viewport_light_turns_with_the_north_orientation() {
        let light = with_anchor(
            light_with(Position::new([1.5, 90.0, 90.0]), Color::white(), 0.5, None, None),
            LightAnchorType::Viewport,
        );
        let mut state = TransformState::default();
        state.set_size(mln_style::size::Size::new(512, 512));
        state.set_lat_lng_zoom(&mln_style::geo::UnwrappedLatLng::new(0.0, 0.0).unwrap(), 1.0);
        state.set_north_orientation(NorthOrientation::Downwards);
        // With north down, the right side of the view is west of the center.
        let sun = GroundLight::of(LightPaint::new(&light), state.view());
        assert_abs_diff_eq!(glam::Vec3::from_array(sun.globe_dir), -glam::Vec3::X, epsilon = 1e-5);
    }

    #[test]
    fn globe_dir_points_toward_sun_for_cardinal_azimuths() {
        let view = View::default(); // centered at (0, 0): east=(1,0,0), north=(0,1,0), up=(0,0,1)
        let east_sun = light_with(Position::new([1.0, 90.0, 60.0]), Color::white(), 0.5, None, None);
        let gl_east = GroundLight::of(LightPaint::new(&east_sun), &view);
        assert!(gl_east.globe_dir[0] > 0.8, "azimuth 90° should point east: {:?}", gl_east.globe_dir);
        assert_abs_diff_eq!(gl_east.globe_dir[1], 0.0, epsilon = 1e-5);
        assert_abs_diff_eq!(gl_east.globe_dir[2], 0.5, epsilon = 1e-5);

        let north_sun = light_with(Position::new([1.0, 0.0, 60.0]), Color::white(), 0.5, None, None);
        let gl_north = GroundLight::of(LightPaint::new(&north_sun), &view);
        assert_abs_diff_eq!(gl_north.globe_dir[0], 0.0, epsilon = 1e-5);
        assert!(gl_north.globe_dir[1] > 0.8, "azimuth 0° should point north: {:?}", gl_north.globe_dir);
        assert_abs_diff_eq!(gl_north.globe_dir[2], 0.5, epsilon = 1e-5);
    }

    #[test]
    fn planet_anchor_stays_fixed_on_earth_and_projects_continuously_to_local_frame() {
        let light = with_anchor(
            light_with(Position::new([1.5, 90.0, 90.0]), Color::white(), 0.5, None, None),
            LightAnchorType::Planet,
        );

        // Sun at [r, 90°, 90°] in Earth's frame sits over (0°N, 90°E) => +X.
        let mut state_a = TransformState::default();
        state_a.set_size(mln_style::size::Size::new(512, 512));
        state_a.set_lat_lng_zoom(&mln_style::geo::UnwrappedLatLng::new(0.0, 0.0).unwrap(), 1.0);
        let sun_a = GroundLight::of(LightPaint::new(&light), state_a.view());
        assert_abs_diff_eq!(glam::Vec3::from_array(sun_a.globe_dir), glam::Vec3::X, epsilon = 1e-5);
        assert_abs_diff_eq!(sun_a.flat_ndotl, 0.0, epsilon = 1e-5);

        // Panning to (0°N, 90°E) leaves globe_dir unchanged (+X) and puts the sun overhead locally.
        let mut state_b = TransformState::default();
        state_b.set_size(mln_style::size::Size::new(512, 512));
        state_b.set_lat_lng_zoom(&mln_style::geo::UnwrappedLatLng::new(0.0, 90.0).unwrap(), 1.0);
        state_b.set_bearing_rad(55.0_f64.to_radians());
        let sun_b = GroundLight::of(LightPaint::new(&light), state_b.view());
        assert_abs_diff_eq!(glam::Vec3::from_array(sun_b.globe_dir), glam::Vec3::X, epsilon = 1e-5);
        assert_abs_diff_eq!(sun_b.flat_ndotl, 1.0, epsilon = 1e-5);

        // Panning to (0°N, 160°E) keeps globe_dir at +X (70° west of center, still above horizon: cos(70°)).
        let mut state_c = TransformState::default();
        state_c.set_size(mln_style::size::Size::new(512, 512));
        state_c.set_lat_lng_zoom(&mln_style::geo::UnwrappedLatLng::new(0.0, 160.0).unwrap(), 1.0);
        let sun_c = GroundLight::of(LightPaint::new(&light), state_c.view());
        assert_abs_diff_eq!(glam::Vec3::from_array(sun_c.globe_dir), glam::Vec3::X, epsilon = 1e-5);
        assert_abs_diff_eq!(sun_c.flat_ndotl, 70.0_f32.to_radians().cos(), epsilon = 1e-4);
        // Sun is west of 160°E, so map_dir.x (pointing away from sun = east) is positive.
        assert!(sun_c.map_dir[0] > 0.9, "shadow direction should point east: {:?}", sun_c.map_dir);
    }
}
