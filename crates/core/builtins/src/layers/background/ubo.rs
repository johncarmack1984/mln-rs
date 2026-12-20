//! The backgrounds' blocks.

use mln_gfx::shaders::block::uniform_block;

uniform_block! {
    /// Evaluated properties that do not depend on the tile.
    /// `color` is the premultiplied color as r, g, b, a floats.
    pub struct BackgroundPropsUBO {
        pub color: [f32; 4],
        pub opacity: f32,
        pub pad1: f32,
        pub pad2: f32,
        pub pad3: f32,
    }
}

uniform_block! {
    /// The background pattern shader's per-drawable uniform block.
    pub struct BackgroundPatternDrawableUBO {
        pub pixel_coord_upper: [f32; 2],
        pub pixel_coord_lower: [f32; 2],
        pub tile_units_to_pixels: f32,
        pub pad1: f32,
        pub pad2: f32,
        pub pad3: f32,
    }
}

uniform_block! {
    /// Evaluated properties that do not depend on the tile.
    pub struct BackgroundPatternPropsUBO {
        pub pattern_tl_a: [f32; 2],
        pub pattern_br_a: [f32; 2],
        pub pattern_tl_b: [f32; 2],
        pub pattern_br_b: [f32; 2],
        pub pattern_size_a: [f32; 2],
        pub pattern_size_b: [f32; 2],
        pub scale_a: f32,
        pub scale_b: f32,
        pub mix: f32,
        pub opacity: f32,
        /// The size of the layer's pattern atlas, in texels.
        pub texsize: [f32; 2],
        pub pad1: f32,
        pub pad2: f32,
    }
}
