//! The lines' blocks.

use bytemuck::{Pod, Zeroable};
use mln_gfx::shaders::block::uniform_block;

//
// Line

uniform_block! {
    /// The line shader's per-drawable uniform block.
    pub struct LineDrawableUBO {
        /// Origin and XY scale mapping the visible part to a full tile.
        pub tile_part: [f32; 4],
        /// Rows 0..=7 of the 16×16 uncovered-cell bitmask (`cy >> 1` selects word).
        pub tile_mask_0: [u32; 4],
        /// Rows 8..=15 of the 16×16 uncovered-cell bitmask.
        pub tile_mask_1: [u32; 4],
        pub shadow_flat: [f32; 4],
        pub shadow_globe: [f32; 4],
        pub ratio: f32,

        // Interpolations
        pub color_t: f32,
        pub blur_t: f32,
        pub opacity_t: f32,
        pub gapwidth_t: f32,
        pub offset_t: f32,
        pub width_t: f32,
        /// The rows of the tile's color ramp, under a gradient.
        pub ramp_height: f32,
        pub row_layout: u32,
        pub pad1: f32,
        pub pad2: f32,
        pub pad3: f32,
    }
}

//
// Line pattern

uniform_block! {
    /// The line pattern shader's per-drawable uniform block.
    pub struct LinePatternDrawableUBO {
        /// Origin and XY scale mapping the visible part to a full tile.
        pub tile_part: [f32; 4],
        /// Rows 0..=7 of the 16×16 uncovered-cell bitmask (`cy >> 1` selects word).
        pub tile_mask_0: [u32; 4],
        /// Rows 8..=15 of the 16×16 uncovered-cell bitmask.
        pub tile_mask_1: [u32; 4],
        pub shadow_flat: [f32; 4],
        pub shadow_globe: [f32; 4],
        pub ratio: f32,

        // Interpolations
        pub blur_t: f32,
        pub opacity_t: f32,
        pub gapwidth_t: f32,
        pub offset_t: f32,
        pub width_t: f32,
        pub pattern_from_t: f32,
        pub pattern_to_t: f32,
        pub floorwidth_t: f32,
        pub row_layout: u32,
        pub pad2: f32,
        pub pad3: f32,
    }
}

uniform_block! {
    /// The line pattern shader's per-tile uniform block.
    pub struct LinePatternTilePropsUBO {
        pub pattern_from: [f32; 4],
        pub pattern_to: [f32; 4],
        /// `[tile_zoom_ratio, from_scale, to_scale, fade]`.
        pub scale: [f32; 4],
        pub texsize: [f32; 2],
        pub pad1: f32,
        pub pad2: f32,
    }
}

//
// Line SDF

uniform_block! {
    /// The line SDF shader's per-drawable uniform block.
    pub struct LineSDFDrawableUBO {
        /// Origin and XY scale mapping the visible part to a full tile.
        pub tile_part: [f32; 4],
        /// Rows 0..=7 of the 16×16 uncovered-cell bitmask (`cy >> 1` selects word).
        pub tile_mask_0: [u32; 4],
        /// Rows 8..=15 of the 16×16 uncovered-cell bitmask.
        pub tile_mask_1: [u32; 4],
        pub shadow_flat: [f32; 4],
        pub shadow_globe: [f32; 4],
        pub patternscale_a: [f32; 2],
        pub patternscale_b: [f32; 2],
        /// A uniform pattern's center or the atlas height for per-feature patterns.
        pub tex_y_a_or_atlas_height: f32,
        pub tex_y_b: f32,
        pub ratio: f32,

        // Interpolations
        pub color_t: f32,
        pub blur_t: f32,
        pub opacity_t: f32,
        pub gapwidth_t: f32,
        pub offset_t: f32,
        pub width_t: f32,
        pub floorwidth_t: f32,
        pub row_layout: u32,
        /// The rows of the tile's color ramp, under dashes over a gradient.
        pub ramp_height: f32,
    }
}

uniform_block! {
    /// The line SDF shader's per-tile uniform block.
    pub struct LineSDFTilePropsUBO {
        pub sdfgamma: f32,
        pub mix: f32,
        pub pad1: f32,
        pub pad2: f32,
    }
}

uniform_block! {
    /// Evaluated properties that do not depend on the tile.
    pub struct LineEvaluatedPropsUBO {
        pub color: [f32; 4],
        pub blur: f32,
        pub opacity: f32,
        pub gapwidth: f32,
        pub offset: f32,
        pub width: f32,
        pub floorwidth: f32,
        pub lighting_mix: f32,
        pub raised_opacity: f32,
        pub line_pass: u32,
        pub pad1: f32,
        pub pad2: f32,
        pub pad3: f32,
    }
}

uniform_block! {
    /// Shadow darkening and bias, and the frame's receiver transform.
    pub struct LineShadowUBO {
        pub intensity: f32,
        pub ground_darkening: f32,
        pub depth_bias: f32,
        pub penumbra: f32,
        pub flat_z: [f32; 4],
        pub row0: [f32; 4],
        pub row1: [f32; 4],
        pub row2: [f32; 4],
    }
}

/// Any line per-drawable uniform block, as large as the largest,
/// `LineSDFDrawableUBO`'s 144 bytes: the element of the buffer that the draws
/// of a layer's programs write.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(16))]
pub struct LineDrawableUnionUBO {
    bytes: [u8; 144],
}
const _: () = assert!(size_of::<LineDrawableUnionUBO>() == 9 * 16);

/// Any line per-tile uniform block, as large as the largest,
/// `LinePatternTilePropsUBO`'s 64 bytes: the element of the buffer that the
/// draws of a layer's programs write.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(16))]
pub struct LineTilePropsUnionUBO {
    bytes: [u8; 64],
}
const _: () = assert!(size_of::<LineTilePropsUnionUBO>() == 4 * 16);
