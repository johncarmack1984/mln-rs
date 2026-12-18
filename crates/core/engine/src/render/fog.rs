//! Sky fog for flat maps and terrain.

use mln_style::color::Color;

use crate::camera::View;
use crate::render::sky::EvaluatedSky;

/// Frame-wide inputs to the fragment shader's `mln_fog` helper.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fog {
    /// Linear, through a gamma of 2.2, and premultiplied.
    pub(crate) fog_color: [f32; 4],
    /// Linear and premultiplied, as `fog_color`.
    pub(crate) horizon_color: [f32; 4],
    /// Camera distances to sea level and the far plane, in pixels.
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
/// The fog's depth runs from the camera's distance to sea level to the far
/// plane. At low pitch the far plane sits just beyond the top of the
/// viewport, so fade in from 60° to 70° to avoid fogging nearby ground.
/// The globe's atmosphere takes over as the projection changes.
pub(crate) fn evaluate(sky: Option<&EvaluatedSky>, view: &View) -> Fog {
    let Some(sky) = sky else {
        return Fog::NONE;
    };
    let pitch = view.upright_pitch_and_roll().0.to_degrees();
    let opacity = ((pitch - 60.0) / 10.0).clamp(0.0, 1.0) * (1.0 - view.projection_transition()).clamp(0.0, 1.0);
    if opacity <= 0.0 {
        return Fog::NONE;
    }
    let opacity = opacity as f32;
    Fog {
        fog_color: linear(sky.fog_color.uniform(), opacity),
        horizon_color: linear(sky.horizon_color.uniform(), opacity),
        depth_range: [view.camera_to_sea_level_distance() as f32, view.ground_far_z() as f32],
        ground_blend: sky.fog_ground_blend.uniform().clamp(0.0, 1.0),
        horizon_blend: sky.horizon_fog_blend.uniform().clamp(0.0, 1.0),
    }
}

/// `color` in linear sRGB components through a gamma of 2.2, premultiplied by
/// its alpha times `opacity`.
fn linear(color: &Color, opacity: f32) -> [f32; 4] {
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
    use mln_style::property::evaluated::Evaluated;
    use mln_style::size::Size;

    use super::*;
    use crate::camera::{CameraLimits, TransformState, ViewProjection};

    /// A sky of a translucent orange fog that starts halfway through the
    /// depth, toward a blue horizon from 0.8.
    fn sky() -> EvaluatedSky {
        EvaluatedSky {
            fog_color: Evaluated::Constant(Color::rgba(1.0, 0.5, 0.0, 0.5)),
            horizon_color: Evaluated::Constant(Color::rgba(0.0, 0.0, 1.0, 1.0)),
            fog_ground_blend: Evaluated::Constant(0.5),
            horizon_fog_blend: Evaluated::Constant(0.8),
            ..EvaluatedSky::default()
        }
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

    /// The fog fades in from 60° to 70° of pitch, and out as the view turns
    /// to the globe; there is none without a sky.
    #[test]
    fn the_fog_fades_in_with_the_pitch_and_out_toward_the_globe() {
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
            (Some(sky()), 85.0, between(0.25), Some(0.75)),
            (Some(sky()), 85.0, ViewProjection::vertical_perspective(), None),
            (None, 85.0, ViewProjection::mercator(), None),
        ];
        for (sky, pitch, projection, expected) in cases {
            let mut state = pitched(pitch);
            state.set_projection(projection.clone());
            let fog = evaluate(sky.as_ref(), state.view());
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
        let sky = EvaluatedSky { fog_color: Evaluated::Constant(Color::default()), ..sky() };
        assert_eq!([0.0; 4], evaluate(Some(&sky), pitched(75.0).view()).fog_color);
    }

    /// The blends are clamped to 0..=1, since the style's sky passes on
    /// whatever its expressions evaluate to.
    #[test]
    fn the_blends_are_clamped_to_0_and_1() {
        let sky = EvaluatedSky {
            fog_ground_blend: Evaluated::Constant(-0.5),
            horizon_fog_blend: Evaluated::Constant(1.5),
            ..sky()
        };
        let fog = evaluate(Some(&sky), pitched(75.0).view());
        assert_eq!((0.0, 1.0), (fog.ground_blend, fog.horizon_blend));
    }
}
