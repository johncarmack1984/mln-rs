//! The terrain's uniform blocks.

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
        /// Reciprocal horizontal meters per DEM texel along the grid axes at
        /// the tile's north and south edges: `[inv_mx_n, inv_my_n, inv_mx_s, inv_my_s]`.
        pub dem_scale: [f32; 4],
        /// `[origin_u, origin_v, du_dx, du_dy]` for flat Mercator tile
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

uniform_block! {
    /// The uniform block of the terrain's programs: how the surface stands
    /// ([`TerrainProps`]), per-stack directional/ambient lighting (`LIGHTING`),
    /// and per-frame shadow receiver parameters (`SHADOWS`).
    pub struct TerrainSurfaceUBO {
        pub unpack: [f32; 4],
        pub unpack_scale: f32,
        pub exaggeration: f32,
        pub skirt_length: f32,
        pub ground_darkening: f32,
        /// `[L_map.x, L_map.y, L_map.z, lighting_mix]`.
        pub light_dir: [f32; 4],
        /// `[L_globe.x, L_globe.y, L_globe.z, projection_transition]`.
        pub globe_light_dir: [f32; 4],
        /// `[ambient_r, ambient_g, ambient_b, shadow_intensity]`.
        pub light_ambient: [f32; 4],
        /// `[direct_r, direct_g, direct_b, shadow_depth_bias]`.
        pub light_direct: [f32; 4],
        /// `[shadow_penumbra, 0.0, 0.0, 0.0]`.
        pub shadow_filter: [f32; 4],
        /// `[foreshortening, dv_dz, depth_scale, depth_offset]` for flat Mercator elevation terms.
        pub shadow_flat_z: [f32; 4],
        /// Rows 0..2 of the globe shadow linear 3×3 transform (`w = 0`).
        pub shadow_globe_row0: [f32; 4],
        pub shadow_globe_row1: [f32; 4],
        pub shadow_globe_row2: [f32; 4],
    }
}

impl TerrainSurfaceUBO {
    /// The block of a surface that stands as `props` say.
    #[must_use]
    pub const fn new(props: &TerrainProps) -> TerrainSurfaceUBO {
        TerrainSurfaceUBO {
            unpack: props.unpack,
            unpack_scale: props.unpack_scale,
            exaggeration: props.exaggeration,
            skirt_length: props.skirt_length,
            ground_darkening: 0.0,
            light_dir: [0.0; 4],
            globe_light_dir: [0.0; 4],
            light_ambient: [0.0; 4],
            light_direct: [0.0; 4],
            shadow_filter: [0.0; 4],
            shadow_flat_z: [0.0; 4],
            shadow_globe_row0: [0.0; 4],
            shadow_globe_row1: [0.0; 4],
            shadow_globe_row2: [0.0; 4],
        }
    }

    /// The block of a surface with per-stack lighting and optional shadow state.
    #[must_use]
    pub(crate) fn for_frame(
        props: &TerrainProps,
        light: &crate::render::light::GroundLight,
        lighting_mix: f32,
        projection_transition: f32,
        shadow: Option<&crate::render::shadow::FrameShadow>,
    ) -> TerrainSurfaceUBO {
        let mut block = TerrainSurfaceUBO {
            light_dir: [light.map_dir[0], light.map_dir[1], light.map_dir[2], lighting_mix],
            globe_light_dir: [light.globe_dir[0], light.globe_dir[1], light.globe_dir[2], projection_transition],
            light_ambient: [light.ambient[0], light.ambient[1], light.ambient[2], 0.0],
            light_direct: [light.direct[0], light.direct[1], light.direct[2], 0.0],
            ..TerrainSurfaceUBO::new(props)
        };
        if let Some(shadow) = shadow {
            let params = shadow.params();
            let receiver = shadow.frame_receiver();
            block.ground_darkening = params.ground_darkening;
            block.light_ambient[3] = params.intensity;
            block.light_direct[3] = params.depth_bias;
            block.shadow_filter = [params.penumbra, 0.0, 0.0, 0.0];
            block.shadow_flat_z = receiver.flat_z;
            [block.shadow_globe_row0, block.shadow_globe_row1, block.shadow_globe_row2] = receiver.globe_rows;
        }
        block
    }
}
