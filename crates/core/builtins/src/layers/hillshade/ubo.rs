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
}
