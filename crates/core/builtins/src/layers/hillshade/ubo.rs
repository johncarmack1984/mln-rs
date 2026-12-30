//! The hillshades' uniform and storage blocks.

use mln_gfx::shaders::block::uniform_block;

use super::ground_frames::HillshadeGroundFrame;

/// Maximum number of illumination sources supported.
pub const MAX_ILLUMINATION_SOURCES: usize = 4;

uniform_block! {
    /// The hillshade shader's per-tile storage block, holding only fields that
    /// vary by tile.
    pub struct HillshadeTilePropsUBO {
        /// The ground's frame at the tile's top left, top right, bottom left
        /// and bottom right corners, `[north x, north y, log2_east_stretch,
        /// log2_north_stretch]`.
        pub ground_frames: [[f32; 4]; 4],
        /// UV transform `[scale, offset_x, offset_y, 0.0]` for an adjacent
        /// plain drape composited beneath hillshade in `TERRAIN_HILLSHADE`.
        pub below_coords: [f32; 4],
        /// UV transform `[scale, offset_x, offset_y, 0.0]` for an adjacent
        /// plain drape composited above hillshade in `TERRAIN_HILLSHADE`.
        pub above_coords: [f32; 4],
        /// Vertical midpoint curvature of `log2(stretch)` along east and north
        /// (`center - corner_avg`), weighted by `4 * row_t * (1 - row_t)`.
        pub scale_curve: [f32; 2],
        pub pad0: f32,
        pub pad1: f32,
    }
}

impl HillshadeTilePropsUBO {
    /// The block of a tile whose ground has `frame` at its corners and center.
    #[must_use]
    pub(crate) fn new(frame: HillshadeGroundFrame) -> HillshadeTilePropsUBO {
        HillshadeTilePropsUBO {
            ground_frames: frame.corners,
            below_coords: [0.0; 4],
            above_coords: [0.0; 4],
            scale_curve: frame.scale_curve,
            pad0: 0.0,
            pad1: 0.0,
        }
    }

    /// The block of a terrain hillshade tile with optional adjacent plain
    /// drape UV transforms beneath (`below`) and/or above (`above`) it.
    #[must_use]
    pub(crate) fn with_neighbors(
        frame: HillshadeGroundFrame,
        below: Option<[f32; 4]>,
        above: Option<[f32; 4]>,
    ) -> HillshadeTilePropsUBO {
        HillshadeTilePropsUBO {
            ground_frames: frame.corners,
            below_coords: below.unwrap_or([0.0; 4]),
            above_coords: above.unwrap_or([0.0; 4]),
            scale_curve: frame.scale_curve,
            pad0: 0.0,
            pad1: 0.0,
        }
    }
}

/// The standard method's `curve_rate` and `curve_scale` for `exaggeration`,
/// which scale a slope `s` from 0 to π/2 exponentially to
/// `(b^s - 1) / (b^(π/2) - 1) * π/2`, of the base `b = 1.875 - 1.75 *
/// exaggeration`.
pub(crate) fn standard_slope_curve(exaggeration: f32) -> (f32, f32) {
    const MAX_SLOPE: f64 = std::f64::consts::FRAC_PI_2;
    let base = 1.875 - 1.75 * f64::from(exaggeration.clamp(0.0, 1.0));
    let ln_base = base.ln();
    if ln_base.is_nan() || ln_base.abs() < 1e-3 {
        return (0.0, 0.0);
    }
    (base.log2() as f32, (MAX_SLOPE / (ln_base * MAX_SLOPE).exp_m1()) as f32)
}

uniform_block! {
    /// Evaluated properties that do not depend on the tile. The
    /// colors are the premultiplied `mln::Color` as r, g, b, a floats.
    pub struct HillshadeEvaluatedPropsUBO {
        pub accent: [f32; 4],
        /// Precomputed light directions per source:
        /// `[sin(az) * cos(alt), -cos(az) * cos(alt), sin(alt), az]`.
        pub light_dirs: [[f32; 4]; MAX_ILLUMINATION_SOURCES],
        pub shadows: [[f32; 4]; MAX_ILLUMINATION_SOURCES],
        pub highlights: [[f32; 4]; MAX_ILLUMINATION_SOURCES],
        pub exaggeration: f32,
        pub method: i32,
        pub num_lights: i32,
        pub lighting_mix: f32,
        /// How the standard method scales a slope `s`, in radians:
        /// `(exp2(curve_rate * s) - 1) * curve_scale`, or `s` itself where
        /// `curve_rate` is 0.
        pub curve_rate: f32,
        pub curve_scale: f32,
        /// Non-zero when `drape_below` is composited beneath hillshade in
        /// `TERRAIN_HILLSHADE`.
        pub has_below: i32,
        /// Non-zero when `drape_above` is composited above hillshade in
        /// `TERRAIN_HILLSHADE`.
        pub has_above: i32,
        /// Unit vector `[-sin(az), cos(az)]` for `light_dirs[0]` so
        /// `sin(aspect + az) = dot(deriv, azimuth_dir) / length(deriv)`.
        pub azimuth_dir: [f32; 2],
        /// Precomputed `clamp(exaggeration * 2.0, 0.0, 1.0)` for `STANDARD`.
        pub standard_intensity: f32,
        pub pad0: f32,
    }
}

uniform_block! {
    /// The hillshade prepare shader's per-drawable uniform block.
    pub struct HillshadePrepareDrawableUBO {
        pub matrix: [f32; 4 * 4],
    }
}

uniform_block! {
    /// The hillshade prepare shader's per-tile uniform block.
    pub struct HillshadePrepareTilePropsUBO {
        /// How the DEM's texels decode, as [`mln_engine::tile::dem::DemUnpack`] does:
        /// the weights of a texel's red, green and blue channels, from 0 to 255,
        /// then the base added to their sum.
        pub unpack: [f32; 4],
        pub dimension: [f32; 2],
        pub zoom: f32,
        /// What the sum is multiplied by, to meters.
        pub unpack_scale: f32,
        /// The log2 of the zoom 0 world's width in meters, which with the
        /// zoom gives the meters a DEM pixel spans.
        pub log2_world_width: f32,
        pub pad1: f32,
        pub pad2: f32,
        pub pad3: f32,
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::*;

    fn exact_scaled_slope(exaggeration: f64, slope: f64) -> f64 {
        let ln_base = (1.875 - 1.75 * exaggeration).ln();
        if ln_base == 0.0 {
            return slope;
        }
        (ln_base * slope).exp_m1() / (ln_base * FRAC_PI_2).exp_m1() * FRAC_PI_2
    }

    #[test]
    fn standard_slope_curve_follows_the_exponential_scaling_through_a_base_of_one() {
        for exaggeration in [0.0, 0.25, 0.49, 0.4998, 0.499_999, 0.5, 0.500_001, 0.5003, 0.51, 0.75, 1.0_f32] {
            let (curve_rate, curve_scale) = standard_slope_curve(exaggeration);
            for step in 0..=32 {
                let slope = FRAC_PI_2 * f64::from(step) / 32.0;
                let s = slope as f32;
                let scaled = if curve_rate == 0.0 { s } else { ((curve_rate * s).exp2() - 1.0) * curve_scale };
                let exact = exact_scaled_slope(f64::from(exaggeration), slope);
                assert!(
                    (f64::from(scaled) - exact).abs() < 4e-4,
                    "exaggeration {exaggeration}, slope {slope}: {scaled} != {exact}"
                );
            }
        }
    }

    #[test]
    fn algebraic_standard_hillshade_matches_trig_reference() {
        use std::f64::consts::PI;

        fn half_minus_asin_over_pi(ax: f32) -> f32 {
            let p = ((-0.006_888_639 * ax + 0.024_822_189) * ax - 0.067_895_9) * ax + 0.5;
            (1.0 - ax).sqrt() * p
        }

        for exaggeration in [0.0, 0.1, 0.3, 0.5, 0.75, 1.0_f32] {
            let (curve_rate, curve_scale) = standard_slope_curve(exaggeration);
            for az_deg in [0.0, 45.0, 90.0, 180.0, 270.0, 335.0, -37.5_f64] {
                let az = az_deg.to_radians();
                let az_dir = [-(az as f32).sin(), (az as f32).cos()];
                for &(dx, dy) in &[
                    (0.0_f32, 0.0_f32),
                    (1e-4, 0.0),
                    (0.0, -1e-4),
                    (0.0, 1.0),
                    (0.0, -1.0),
                    (1.0, 0.0),
                    (-1.0, 0.0),
                    (0.3, 0.7),
                    (-1.5, 0.8),
                    (2.4, -3.1),
                    (4.0, -4.0),
                    (-0.02, -0.05),
                ] {
                    // Reference trig formula.
                    let slope_ref = (0.625 * f64::from(dx).hypot(f64::from(dy))).atan();
                    let scaled_ref = exact_scaled_slope(f64::from(exaggeration), slope_ref);
                    let cos_ref = scaled_ref.cos();
                    let sin_ref = scaled_ref.sin();
                    let aspect_ref = if dx != 0.0 {
                        f64::from(dy).atan2(-f64::from(dx))
                    } else if dy > 0.0 {
                        FRAC_PI_2
                    } else {
                        -FRAC_PI_2
                    };
                    let u = (aspect_ref + az + PI) / PI + 0.5;
                    let shade_ref = ((u - 2.0 * (u / 2.0).floor()) - 1.0).abs();

                    // Shader's algebraic + minimax formula.
                    let sx = dx * 0.625;
                    let sy = dy * 0.625;
                    let s2 = sx * sx + sy * sy;
                    if s2 <= 0.0 {
                        assert!((1.0 - cos_ref).abs() < 1e-12 && sin_ref.abs() < 1e-12);
                        continue;
                    }
                    let inv_s = 1.0 / s2.sqrt();
                    let s_len = s2 * inv_s;
                    let mut cos_s = 1.0 / (1.0 + s2).sqrt();
                    let mut sin_s = s_len * cos_s;
                    if curve_rate != 0.0 {
                        let slope = (PI as f32) * (0.5 - half_minus_asin_over_pi(sin_s.min(1.0)));
                        let scaled = ((curve_rate * slope).exp2() - 1.0) * curve_scale;
                        cos_s = scaled.cos();
                        sin_s = scaled.sin();
                    }
                    let sin_phi = ((sx * az_dir[0] + sy * az_dir[1]) * inv_s).clamp(-1.0, 1.0);
                    let t = half_minus_asin_over_pi(sin_phi.abs());
                    let shade = if sin_phi < 0.0 { t } else { 1.0 - t };

                    assert!((f64::from(cos_s) - cos_ref).abs() < 2e-4, "cos mismatch");
                    assert!((f64::from(sin_s) - sin_ref).abs() < 2e-4, "sin mismatch");
                    assert!((f64::from(shade) - shade_ref).abs() < 2e-5, "shade mismatch");
                }
            }
        }
    }
}
