//! Sky fog for ground and standing layers.

use mln_style::color::Color;
use mln_style::sky::SkyPaint;

use crate::camera::{VerticalPerspectiveProjection, View};

/// Frame-wide inputs to the fragment shader's `mln_fog` helper.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fog {
    /// Linear, through a gamma of 2.2, and premultiplied.
    pub(crate) fog_color: [f32; 4],
    /// Linear and premultiplied, as `fog_color`.
    pub(crate) horizon_color: [f32; 4],
    /// Sky color in premultiplied sRGB, as in the sky pass.
    pub(crate) sky_color: [f32; 4],
    /// The flat sky gradient over ground during a projection transition.
    pub(crate) sky_gradient: [f32; 4],
    /// Camera distances at which fog depth is zero and one, in pixels.
    pub(crate) depth_range: [f32; 2],
    /// Where in the depth the fog starts, from 0 to 1. At 1 there is no fog.
    pub(crate) ground_blend: f32,
    /// Where in the depth the fog starts to turn to the horizon's color,
    /// from 0 to 1.
    pub(crate) horizon_blend: f32,
}

impl Fog {
    /// No fog.
    pub(crate) const NONE: Fog = Fog {
        fog_color: [0.0; 4],
        horizon_color: [0.0; 4],
        sky_color: [0.0; 4],
        sky_gradient: [0.0; 4],
        depth_range: [0.0; 2],
        ground_blend: 1.0,
        horizon_blend: 1.0,
    };

    /// Whether a layer needs depth to apply the fog.
    pub(crate) fn covers(&self) -> bool {
        self.ground_blend < 1.0 && self.depth_range[1] > self.depth_range[0]
    }
}

/// The fog visible in this view.
///
/// At low pitch the far plane sits just beyond the top of the viewport,
/// so fade in from 60° to 70° to avoid fogging nearby ground.
pub(crate) fn evaluate(sky: Option<SkyPaint<'_>>, view: &View) -> Fog {
    let Some(sky) = sky else {
        return Fog::NONE;
    };
    let pitch = view.upright_pitch_and_roll().0.to_degrees();
    let mut opacity = ((pitch - 60.0) / 10.0).clamp(0.0, 1.0);
    let ground_blend = sky.fog_ground_blend().clamp(0.0, 1.0);
    if opacity <= 0.0 || ground_blend >= 1.0 {
        return Fog::NONE;
    }

    let mut range = [view.camera_to_sea_level_distance(), view.ground_far_z()];
    let mut sky_gradient = [0.0; 4];
    let globe = view.projection_transition();
    if globe > 0.0 {
        let camera = view.globe_camera_position().length();
        let altitude = super::sky_pass::atmosphere_altitude_blend(camera - 1.0);
        let atmosphere = sky.atmosphere_blend().clamp(0.0, 1.0).max(sky.resolved_atmosphere_rim_blend());
        let visible = (1.0 - altitude) * (1.0 - altitude * f64::from(atmosphere));

        // The ray to the limb is tangent to the surface. When the center
        // lies beyond it, no visible ground is farther than the center.
        let surface = 1.0 + view.center_altitude().min(0.0) / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS;
        let horizon = ((camera - surface) * (camera + surface)).max(0.0).sqrt() * view.globe_radius();
        let center = view.camera_to_center_distance();
        if horizon > center {
            opacity *= (1.0 - globe) + globe * visible;
            if globe < 1.0 {
                // Curved ground can extend into the flat sky. Continue
                // its gradient past the flat far plane, fading its slope
                // as the flat horizon gives way to the globe's limb.
                let band = f64::from(sky.sky_horizon_blend()) * f64::from(view.size().height) * 0.5;
                let scale = (1.0 - globe) / band.max(1e-6);
                let normal = view.up_the_map() * scale;
                sky_gradient =
                    [normal.x as f32, -normal.y as f32, (view.sky_horizon() * scale) as f32, range[1].recip() as f32];
            }
            range = blend_depth_ranges(range, [center, horizon], globe);
        } else {
            opacity *= 1.0 - globe;
        }
    }
    if opacity <= 0.0 {
        return Fog::NONE;
    }
    let opacity = opacity as f32;
    Fog {
        fog_color: linear(sky.fog_color(), opacity),
        horizon_color: linear(sky.horizon_color(), opacity),
        sky_color: sky.sky_color().to_premultiplied().map(|v| v * opacity),
        sky_gradient,
        depth_range: range.map(|v| v as f32),
        ground_blend,
        horizon_blend: sky.horizon_fog_blend().clamp(0.0, 1.0),
    }
}

/// Perspective depth is a - b / w. Blend the coefficients once per frame
/// and recover the distances where the blended depth is zero and one.
fn blend_depth_ranges(flat: [f64; 2], curved: [f64; 2], t: f64) -> [f64; 2] {
    if t >= 1.0 || flat[1] <= flat[0] {
        return curved;
    }
    let a = (1.0 - t) * flat[1] / (flat[1] - flat[0]);
    let b = t * curved[1] / (curved[1] - curved[0]);
    let slope = a * flat[0] + b * curved[0];
    [slope / (a + b), slope / (a + b - 1.0)]
}

/// `color` in linear sRGB components through a gamma of 2.2, premultiplied by
/// its alpha times `opacity`.
fn linear(color: Color, opacity: f32) -> [f32; 4] {
    let [r, g, b, a] = color.to_srgb();
    let alpha = a * opacity;
    if alpha <= 0.0 {
        return [0.0; 4];
    }
    [r.powf(2.2) * alpha, g.powf(2.2) * alpha, b.powf(2.2) * alpha, alpha]
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use mln_style::MapProjection;
    use mln_style::geo::UnwrappedLatLng;
    use mln_style::property::{EvalProp, EvaluatedProperties};
    use mln_style::size::Size;
    use mln_style::sky::slots;

    use super::*;
    use crate::camera::{CameraLimits, TransformState, ViewProjection};
    use crate::render::sky::evaluated_sky;

    /// A sky of a translucent orange fog that starts halfway through the
    /// depth, toward a blue horizon from 0.8.
    fn sky_with(overrides: impl IntoIterator<Item = (usize, EvalProp)>) -> EvaluatedProperties {
        let base = [
            (slots::FOG_COLOR, EvalProp::constant(Color::rgba(1.0, 0.5, 0.0, 0.5))),
            (slots::HORIZON_COLOR, EvalProp::constant(Color::rgba(0.0, 0.0, 1.0, 1.0))),
            (slots::FOG_GROUND_BLEND, EvalProp::constant(0.5_f32)),
            (slots::HORIZON_FOG_BLEND, EvalProp::constant(0.8_f32)),
        ];
        evaluated_sky(base.into_iter().chain(overrides))
    }

    fn sky() -> EvaluatedProperties {
        sky_with([])
    }

    /// A view of terrain pitched `pitch` degrees, its center 1 km up.
    fn pitched(pitch: f64) -> TransformState {
        let mut state = TransformState::default();
        state.set_limits(CameraLimits::widest()).unwrap();
        state.set_size(Size::new(512, 384));
        state.set_lat_lng_zoom(&UnwrappedLatLng::new(46.5, 7.9).unwrap(), 12.0);
        state.set_center_altitude(1000.0);
        state.set_pitch(pitch.to_radians());
        state.set_terrain_min_elevation(Some(500.0));
        state
    }

    #[test]
    fn near_the_surface_fog_fades_in_with_pitch_in_both_projections() {
        let between = |transition| {
            ViewProjection::between(MapProjection::mercator(), MapProjection::vertical_perspective(), transition)
                .unwrap()
        };
        let cases = [
            (Some(sky()), 30.0, ViewProjection::mercator(), None),
            (Some(sky()), 60.0, ViewProjection::mercator(), None),
            (Some(sky()), 65.0, ViewProjection::mercator(), Some(0.5)),
            (Some(sky()), 70.0, ViewProjection::mercator(), Some(1.0)),
            (Some(sky()), 85.0, ViewProjection::mercator(), Some(1.0)),
            (Some(sky()), 85.0, between(0.25), Some(1.0)),
            (Some(sky()), 85.0, ViewProjection::vertical_perspective(), Some(1.0)),
            (None, 85.0, ViewProjection::mercator(), None),
        ];
        for (sky, pitch, projection, expected) in cases {
            let mut state = pitched(pitch);
            state.set_projection(projection.clone());
            let fog = evaluate(sky.as_ref().map(SkyPaint::new), state.view());
            match expected {
                Some(opacity) => assert_abs_diff_eq!(fog.horizon_color[3], opacity, epsilon = 1e-6),
                None => assert_eq!(Fog::NONE, fog, "pitch {pitch}, {projection:?}"),
            }
        }
    }

    /// A transparent fog color has no color, rather than the NaNs of
    /// unpremultiplying it.
    #[test]
    fn a_transparent_fog_color_has_no_color() {
        let sky = sky_with([(slots::FOG_COLOR, EvalProp::constant(Color::default()))]);
        assert_eq!([0.0; 4], evaluate(Some(SkyPaint::new(&sky)), pitched(75.0).view()).fog_color);
    }

    /// The blends are clamped to 0..=1, since the style's sky passes on
    /// whatever its expressions evaluate to.
    #[test]
    fn the_blends_are_clamped_to_0_and_1() {
        let sky = sky_with([
            (slots::FOG_GROUND_BLEND, EvalProp::constant(-0.5_f32)),
            (slots::HORIZON_FOG_BLEND, EvalProp::constant(1.5_f32)),
        ]);
        let fog = evaluate(Some(SkyPaint::new(&sky)), pitched(75.0).view());
        assert_eq!((0.0, 1.0), (fog.ground_blend, fog.horizon_blend));
    }
}
