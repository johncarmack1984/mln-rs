use crate::shaders::block::uniform_block;

uniform_block! {
    /// The global paint parameters uniform block.
    ///
    /// Fog is disabled for an empty depth range or a ground blend of 1.
    /// Terrain drapes disable it until the surface samples them.
    pub struct GlobalPaintParamsUBO {
        pub units_to_pixels: [f32; 2],
        pub world_size: [f32; 2],
        pub camera_to_center_distance: f32,
        pub symbol_fade_change: f32,
        pub aspect_ratio: f32,
        pub pixel_ratio: f32,
        pub map_zoom: f32,
        /// Non-zero when a flat map ends at a horizon inside the view.
        pub shows_horizon: i32,
        /// Greatest clip w of a visible point, in camera pixels.
        pub far_z: f32,
        pub pad3: f32,
        /// The fog's color: linear sRGB components through a gamma of 2.2,
        /// premultiplied by its alpha, which weighs how strongly it tints.
        pub fog_color: [f32; 4],
        /// The color the fog turns to toward the horizon, linear and
        /// premultiplied as `fog_color`.
        pub fog_horizon_color: [f32; 4],
        /// The distances along the view, in pixels of the clip w, at which
        /// the fog's depth is 0 and 1. The depth between them is a
        /// perspective depth, which grows fastest near the first.
        pub fog_depth_range: [f32; 2],
        /// Where in the fog's depth the fog starts, from 0 to 1.
        pub fog_ground_blend: f32,
        /// Where in the fog's depth the fog starts to turn to
        /// `fog_horizon_color`, from 0 to 1.
        pub fog_horizon_blend: f32,
        /// Ambient light RGB (`ambient_color * ambient_intensity`, or
        /// `color * (1 - intensity)` when unset), and `w` = flat horizontal
        /// `clamp(L_map.z, 0, 1)`.
        pub light_ambient: [f32; 4],
        /// Direct light RGB (`color * intensity`), with `w` unused (`0`).
        pub light_direct: [f32; 4],
        /// Normalized directional light in globe unit-sphere space, and `w` =
        /// `projection_transition`.
        pub light_globe_dir: [f32; 4],
        /// Premultiplied sRGB sky color, weighted by fog opacity.
        pub fog_sky_color: [f32; 4],
        /// Gradient normal and horizon distance in units of the sky
        /// blend, then reciprocal flat far distance (zero when disabled).
        pub fog_sky_gradient: [f32; 4],
    }
}

uniform_block! {
    /// The per-drawable projection uniform block; see
    /// `ProjectionData`. On the globe, `matrix` takes a point on the unit sphere
    /// relative to `anchor` to clip space, so the shaders only handle a tile's
    /// points as small offsets from it.
    pub struct ProjectionUBO {
        pub matrix: [f32; 4 * 4],
        pub fallback_matrix: [f32; 4 * 4],
        pub tile_mercator_coords: [f32; 4],
        pub clipping_plane: [f32; 4],
        pub projection_transition: f32,
        pub depth_offset: f32,
        /// Tile-unit translation the sphere path adds; the fallback matrix
        /// carries its own.
        pub translate: [f32; 2],
        /// The tile's anchor on the unit sphere, and the clipping plane's value
        /// there in W.
        pub anchor: [f32; 4],
        /// The sine and cosine of the anchor's longitude, then of its latitude.
        pub anchor_angles: [f32; 4],
    }
}
