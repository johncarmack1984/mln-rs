//! Uniform blocks for engine-drawn ground shadow passes.

use mln_gfx::shaders::block::uniform_block;

uniform_block! {
    /// Per-draw compact affine shadow receiver coordinates (`32` bytes) for
    /// [`GROUND_SHADOW`](super::programs::GROUND_SHADOW).
    pub struct GroundShadowDrawableUBO {
        /// `[u_offset, v_offset, u_scale, v_scale]` for flat Mercator tile coordinates.
        pub shadow_flat: [f32; 4],
        /// `[origin_u, origin_v, origin_z, 0.0]` for globe anchor-relative offsets.
        pub shadow_globe: [f32; 4],
    }
}

uniform_block! {
    /// Shared per-frame parameters for [`GROUND_SHADOW`](super::programs::GROUND_SHADOW).
    pub struct GroundShadowPropsUBO {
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
