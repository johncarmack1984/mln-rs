//! The terrain's blocks, and the lights of a hillshade's slopes, which the
//! terrain's surface shades a drape of a hillshade's slopes with, as the
//! hillshade does.

use mln_gfx::shaders::block::uniform_block;

uniform_block! {
    /// A terrain tile's draw block, an entry of the storage buffer that the
    /// terrain's draws index by `globalIndex`. The tile projects through its
    /// entry of the programs' [`PROJECTION`](mln_gfx::shaders::program::PROJECTION)
    /// buffer.
    pub struct TerrainDrawableUBO {
        /// Where the tile reads its DEM: the scale and offset that map the
        /// tile's uv to the DEM's (`uv * scale + offset`), then the DEM's width
        /// in pixels. A width of 0 is flat ground.
        pub dem_coords: [f32; 4],
        /// Where the tile reads its drape: the scale and offset that map the
        /// tile's uv to the drape texture's (`uv * scale + offset`), for
        /// sampling an ancestor's stand-in drape while the tile's own drape
        /// renders. Identity is `[1.0, 0.0, 0.0, 0.0]`.
        pub drape_coords: [f32; 4],
        /// `[u_offset, v_offset, u_scale, v_scale]` for flat Mercator tile
        /// shadow coordinates when `SHADOWS` is enabled.
        pub shadow_flat: [f32; 4],
        /// `[origin_u, origin_v, origin_z, 0.0]` for globe anchor-relative
        /// shadow coordinates when `SHADOWS` is enabled.
        pub shadow_globe: [f32; 4],
    }
}

/// How the terrain's surface stands: how its DEM's texels decode to
/// heights, as [`crate::tile::dem::DemUnpack`] does, the exaggeration, and how
/// far the surface's skirts reach down. The first members of a
/// [`TerrainSurfaceUBO`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TerrainProps {
    /// The weights of a texel's red, green and blue channels, from 0 to
    /// 255, then the base added to their sum.
    pub unpack: [f32; 4],
    /// What the sum is multiplied by, to meters.
    pub unpack_scale: f32,
    pub exaggeration: f32,
    /// In meters.
    pub skirt_length: f32,
}

/// The fog over the terrain's surface, from the style's `sky`, the last
/// members of a [`TerrainSurfaceUBO`]. It covers a fragment of the surface
/// by how far along the view it is: from none at `ground_blend` of the depth
/// range to all at its far end, in `fog_color` that turns to `horizon_color`
/// past `horizon_blend`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TerrainFog {
    /// Linear, through a gamma of 2.2, and premultiplied.
    pub fog_color: [f32; 4],
    /// Linear and premultiplied, as `fog_color`.
    pub horizon_color: [f32; 4],
    /// The distances along the view, in pixels, at which the fog's depth is
    /// 0 and 1, the second beyond the first where there is fog. The depth
    /// between them is a perspective depth, which grows fastest near the
    /// first.
    pub depth_range: [f32; 2],
    /// Where in the depth the fog starts, from 0 to 1. At 1 there is no fog.
    pub ground_blend: f32,
    /// Where in the depth the fog starts to turn to the horizon's color,
    /// from 0 to 1.
    pub horizon_blend: f32,
}

impl TerrainFog {
    /// No fog.
    pub const NONE: TerrainFog = TerrainFog {
        fog_color: [0.0; 4],
        horizon_color: [0.0; 4],
        depth_range: [0.0; 2],
        ground_blend: 1.0,
        horizon_blend: 1.0,
    };
}

uniform_block! {
    /// The uniform block of the terrain's programs: how the surface stands
    /// ([`TerrainProps`]), which its vertex stage reads, the fog over it
    /// ([`TerrainFog`]), which its fragment stage reads, and per-frame shadow
    /// receiver parameters read under `SHADOWS`.
    pub struct TerrainSurfaceUBO {
        pub unpack: [f32; 4],
        pub unpack_scale: f32,
        pub exaggeration: f32,
        pub skirt_length: f32,
        pub pad0: f32,
        pub fog_color: [f32; 4],
        pub horizon_color: [f32; 4],
        pub depth_range: [f32; 2],
        pub ground_blend: f32,
        pub horizon_blend: f32,
        /// `[ground_darkening, depth_bias, 0.0, 0.0]`.
        pub shadow_params: [f32; 4],
        /// `[shear_u, shear_v, z_scale, z_offset]` for flat Mercator elevation terms.
        pub shadow_flat_z: [f32; 4],
        /// Rows 0..2 of the globe shadow linear 3×3 transform (`w = 0`).
        pub shadow_globe_row0: [f32; 4],
        pub shadow_globe_row1: [f32; 4],
        pub shadow_globe_row2: [f32; 4],
    }
}

impl TerrainSurfaceUBO {
    /// The block of a surface that stands as `props` say, under `fog`.
    #[must_use]
    pub const fn new(props: &TerrainProps, fog: &TerrainFog) -> TerrainSurfaceUBO {
        TerrainSurfaceUBO {
            unpack: props.unpack,
            unpack_scale: props.unpack_scale,
            exaggeration: props.exaggeration,
            skirt_length: props.skirt_length,
            pad0: 0.0,
            fog_color: fog.fog_color,
            horizon_color: fog.horizon_color,
            depth_range: fog.depth_range,
            ground_blend: fog.ground_blend,
            horizon_blend: fog.horizon_blend,
            shadow_params: [0.0; 4],
            shadow_flat_z: [0.0; 4],
            shadow_globe_row0: [0.0; 4],
            shadow_globe_row1: [0.0; 4],
            shadow_globe_row2: [0.0; 4],
        }
    }

    /// The block of a shadow-receiving surface under `fog` and per-frame shadow state.
    #[must_use]
    pub const fn with_shadow(
        props: &TerrainProps,
        fog: &TerrainFog,
        shadow_params: [f32; 4],
        shadow_frame: crate::render::shadow::ShadowFrameReceiver,
    ) -> TerrainSurfaceUBO {
        TerrainSurfaceUBO {
            shadow_params,
            shadow_flat_z: shadow_frame.flat_z,
            shadow_globe_row0: shadow_frame.globe_rows[0],
            shadow_globe_row1: shadow_frame.globe_rows[1],
            shadow_globe_row2: shadow_frame.globe_rows[2],
            ..TerrainSurfaceUBO::new(props, fog)
        }
    }
}

/// Maximum number of illumination sources supported
pub const MAX_ILLUMINATION_SOURCES: usize = 4;

uniform_block! {
    /// The hillshade shader's per-tile uniform block, which
    /// [`HillshadeTilePropsUBO::new`] makes.
    pub struct HillshadeTilePropsUBO {
        pub exaggeration: f32,
        pub method: i32,
        pub num_lights: i32,
        /// How the standard method scales a slope `s`, in radians:
        /// `(exp2(curve_rate * s) - 1) * curve_scale`, or `s` itself where
        /// `curve_rate` is 0.
        pub curve_rate: f32,
        pub curve_scale: f32,
        pub pad0: f32,
        /// Vertical midpoint curvature of `log2(stretch)` along east and north
        /// (`center - corner_avg`), weighted by `4 * row_t * (1 - row_t)`.
        pub scale_curve: [f32; 2],
        /// The ground's frame at the tile's top left, top right, bottom left
        /// and bottom right corners, `[north x, north y, log2_east_stretch,
        /// log2_north_stretch]`: the direction north points to and the log2
        /// stretch from prepared world-extent meters to ground meters along
        /// east and north, blended across the tile: one of the
        /// [`HillshadeGroundFrames`](crate::geo::HillshadeGroundFrames), the
        /// map's for a light anchored to the map, and the viewport's for one
        /// anchored to the viewport, whose azimuths already turn with the
        /// bearing.
        pub ground_frames: [[f32; 4]; 4],
    }
}

impl HillshadeTilePropsUBO {
    /// The block of a tile whose ground has `frame` at its corners and center,
    /// of a hillshade of `exaggeration`, shaded by `method` with `num_lights`
    /// lights.
    #[must_use]
    pub fn new(
        frame: crate::geo::HillshadeGroundFrame,
        exaggeration: f32,
        method: i32,
        num_lights: i32,
    ) -> HillshadeTilePropsUBO {
        let (curve_rate, curve_scale) = standard_slope_curve(exaggeration);
        HillshadeTilePropsUBO {
            exaggeration,
            method,
            num_lights,
            curve_rate,
            curve_scale,
            pad0: 0.0,
            scale_curve: frame.scale_curve,
            ground_frames: frame.corners,
        }
    }
}

/// The standard method's `curve_rate` and `curve_scale` for `exaggeration`,
/// which scale a slope `s` from 0 to π/2 exponentially to
/// `(b^s - 1) / (b^(π/2) - 1) * π/2`, of the base `b = 1.875 - 1.75 *
/// exaggeration`: `log2(b)` and `(π/2) / (b^(π/2) - 1)`. The exaggeration
/// is clamped to the style spec's range, 0 to 1, which keeps `b` positive.
///
/// Near a base of 1, an exaggeration near 0.5, the scaling approaches `s`
/// itself, and `b^s - 1` cancels: a 32-bit `exp2`'s error in it, a few
/// 1e-7, outweighs the curve's distance from `s`, at most
/// `|ln b| * (π/2)² / 8`. Within `|ln b| < 1e-3` the slope stays as it is,
/// so that neither error passes 4e-4 radians, and nothing divides by a
/// vanishing `b^(π/2) - 1`.
fn standard_slope_curve(exaggeration: f32) -> (f32, f32) {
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
        pub altitudes: [f32; 4],
        pub azimuths: [f32; 4],
        pub shadows: [[f32; 4]; MAX_ILLUMINATION_SOURCES],
        pub highlights: [[f32; 4]; MAX_ILLUMINATION_SOURCES],
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::*;

    /// The standard method's scaling of `slope` for `exaggeration`, in
    /// 64-bit floats: the slope itself where the base is 1.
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
            let ubo = HillshadeTilePropsUBO::new(crate::geo::HILLSHADE_SQUARE_AXES, exaggeration, 0, 1);
            for step in 0..=32 {
                let slope = FRAC_PI_2 * f64::from(step) / 32.0;
                let s = slope as f32;
                // As the shaders do, in 32-bit floats.
                let scaled =
                    if ubo.curve_rate == 0.0 { s } else { ((ubo.curve_rate * s).exp2() - 1.0) * ubo.curve_scale };
                let exact = exact_scaled_slope(f64::from(exaggeration), slope);
                assert!(
                    (f64::from(scaled) - exact).abs() < 4e-4,
                    "exaggeration {exaggeration}, slope {slope}: {scaled} != {exact}"
                );
            }
        }
    }
}
