//! The color reliefs' blocks.

use mln_gfx::shaders::block::uniform_block;

uniform_block! {
    /// The color relief shader's per-tile uniform block.
    pub struct ColorReliefTilePropsUBO {
        pub dimension: [f32; 2], // Texture dimensions
        pub color_ramp_size: i32, // Number of color stops
        pub pad_tile0: f32,
    }
}

uniform_block! {
    /// The color relief shader's evaluated properties uniform block.
    pub struct ColorReliefEvaluatedPropsUBO {
        pub opacity: f32,
        pub pad_eval0: f32,
        pub pad_eval1: f32,
        pub pad_eval2: f32,
    }
}
