//! The fill extrusions' blocks.

use mln_gfx::shaders::block::uniform_block;

uniform_block! {
    /// The fill extrusion shader's per-drawable uniform block (`144` bytes).
    pub struct FillExtrusionDrawableUBO {
        pub pixel_coord_upper: [f32; 2],
        pub pixel_coord_lower: [f32; 2],
        pub height_factor: f32,
        pub tile_ratio: f32,

        // Interpolations
        pub base_t: f32,
        pub height_t: f32,
        pub color_t: f32,
        pub opacity_t: f32,
        pub roof_height_t: f32,
        pub roof_color_t: f32,
        /// The paint row layout. The high bit marks vertices with a
        /// feature index, even for uniform layers sharing the same geometry.
        pub row_layout: u32,
        /// How much `FillExtrusionGroundOcclusionShader` darkens the ground
        /// at a wall, from 0 to 1.
        pub ground_occlusion_intensity: f32,
        /// How far from a wall it darkens the ground: in meters, then in
        /// the tile's units.
        pub ground_occlusion_radius: [f32; 2],
        /// `[origin_u, origin_v, du_dx, du_dy]` for flat Mercator shadow projection.
        pub shadow_flat: [f32; 4],
        /// `[origin_u, origin_v, origin_z]` for globe shadow projection.
        pub shadow_globe: [f32; 3],
        /// Number of vertices in `wallVertices`, used by pulled shaders to guard
        /// storage-buffer reads on out-of-bounds hardware IDVS lanes.
        pub vertex_count: u32,
        /// Origin and scale mapping the uncovered part to a full tile.
        pub tile_part: [f32; 4],
        /// Rows 0..=7 of the 16×16 uncovered-cell bitmask (`cy >> 1` selects word).
        pub tile_mask_0: [u32; 4],
        /// Rows 8..=15 of the 16×16 uncovered-cell bitmask.
        pub tile_mask_1: [u32; 4],
    }
}

uniform_block! {
    /// The fill extrusion shader's per-tile uniform block.
    pub struct FillExtrusionTilePropsUBO {
        pub pattern_from: [f32; 4],
        pub pattern_to: [f32; 4],
        pub texsize: [f32; 2],
        /// The pixel ratios of the from and to images.
        pub pixel_ratio_from: f32,
        pub pixel_ratio_to: f32,
    }
}

uniform_block! {
    /// Evaluated properties that do not depend on the tile. `color`
    /// is the premultiplied color as r, g, b, a floats, and `roof_color` that
    /// of the roofs, negative where the layer has no one roof color.
    /// `roof_height` is negative for roofs as high as their shape's pitch
    /// makes them, which their vertices hold. `opacity` is what the
    /// draws multiply their color by, besides each extrusion's own opacity
    /// where it has one. `light_position` uses inward wall normals in the
    /// map frame. `globe_light_position` points toward the sun in the
    /// unit sphere's frame. The variants that darken the
    /// walls near the ground read how much, from 0 to 1
    /// (`wall_occlusion_intensity`), and over how many meters up the walls
    /// the darkening fades (`wall_occlusion_radius`).
    pub struct FillExtrusionPropsUBO {
        pub color: [f32; 4],
        /// Ambient RGB scaled by its intensity, with w set to 1 for an
        /// explicit override and 0 for the implicit shading model.
        pub ambient_light: [f32; 4],
        pub light_color: [f32; 3],
        pub wall_occlusion_intensity: f32,
        pub light_position: [f32; 3],
        pub base: f32,
        pub height: f32,
        pub light_intensity: f32,
        pub vertical_gradient: f32,
        pub opacity: f32,
        pub fade: f32,
        pub from_scale: f32,
        pub to_scale: f32,
        pub wall_occlusion_radius: f32,
        pub globe_light_position: [f32; 3],
        pub roof_height: f32,
        pub roof_color: [f32; 4],
        /// `[intensity, depth_bias, penumbra, texel_size]` when shadows are active.
        pub shadow_params: [f32; 4],
        /// `[foreshortening, dv_dz, depth_scale, depth_offset]` for flat Mercator shadow projection.
        pub shadow_flat_z: [f32; 4],
        /// Rows 0..2 of the globe shadow linear 3×3 transform (`w = 0`).
        pub shadow_globe_row0: [f32; 4],
        pub shadow_globe_row1: [f32; 4],
        pub shadow_globe_row2: [f32; 4],
    }
}
