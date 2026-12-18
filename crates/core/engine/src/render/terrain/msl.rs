//! The MSL of the terrain's programs, and the snippets of the ground that
//! other programs include.

use mln_gfx::shaders::source::MslSource;

/// The height rule of `crate::tile::dem`, over the DEM tile a draw reads: its
/// RGBA8 texels behind a two-texel border, decoded by a `TerrainSurfaceUBO`.
/// A macro, so that `concat!` puts it in the sources of the programs that
/// read the DEM.
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_msl_ground_height {
    () => {
        r#"

// The height in meters of the DEM's bordered texel at `texel`, clamped to the
// texture.
static float ground_texel_height(texture2d<float, access::read> dem, int2 texel,
                                 device const TerrainSurfaceUBO& props) {
    const int2 last = int2(int(dem.get_width()), int(dem.get_height())) - 1;
    const float3 rgb = round(dem.read(uint2(clamp(texel, int2(0), last))).rgb * 255.0);
    return (rgb.r * props.unpack.x + rgb.g * props.unpack.y + rgb.b * props.unpack.z + props.unpack.w) *
        props.unpack_scale;
}

// The height in meters, exaggerated, at `pos` in tile units of a tile that
// reads its DEM at `dem_coords`: the DEM uv's scale and offset, then the DEM's
// width in pixels, 0 for flat ground.
static float ground_height(float2 pos, float4 dem_coords, texture2d<float, access::read> dem,
                           device const TerrainSurfaceUBO& props) {
    const float dim = dem_coords.w;
    if (dim == 0.0) {
        return 0.0;
    }
    const float2 coord = (pos / 8192.0 * dem_coords.x + dem_coords.yz) * dim + 1.5;
    const float2 first = floor(coord);
    const float2 f = coord - first;
    const int2 texel = int2(first);
    const float tl = ground_texel_height(dem, texel, props);
    const float tr = ground_texel_height(dem, texel + int2(1, 0), props);
    const float bl = ground_texel_height(dem, texel + int2(0, 1), props);
    const float br = ground_texel_height(dem, texel + int2(1, 1), props);
    const float top = tl * (1.0 - f.x) + tr * f.x;
    const float bottom = bl * (1.0 - f.x) + br * f.x;
    return (top * (1.0 - f.y) + bottom * f.y) * props.exaggeration;
}

"#
    };
}
pub(crate) use crate::terrain_msl_ground_height as ground_height;

/// Builds an MSL terrain surface shader ([`MslSource`]): with no arguments for
/// plain drapes, or with `($defs, $shade)` to inject custom fragment-stage
/// helpers and shading (`color`, `in.tile_pos`, `in.cap` -> `shaded`).
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_msl_surface {
    () => {
        $crate::terrain_msl_surface!("", "")
    };
    ($defs:expr, $shade:expr) => {
        mln_gfx::shaders::source::MslSource {
            vertex_main_function: r"vertexMain",
            fragment_main_function: r"fragmentMain",
            source: concat!(
                $crate::terrain_msl_ground_height!(),
                $defs,
                $crate::shadow_msl_project!(),
                $crate::shadow_msl_sample!(),
                r"
// The height of the surface's vertex at `pos`, in tile units of a tile that
// reads its DEM at `dem_coords`: the ground's, or sea level at a pole.
static float surface_height(float2 pos, float4 dem_coords, texture2d<float, access::read> dem,
                            device const TerrainSurfaceUBO& props) {
    if (pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y) {
        return 0.0;
    }
    return ground_height(pos, dem_coords, dem, props);
}

struct FragmentStage {
    float4 position [[position, invariant]];
    float2 drape_pos;
    // The position within the tile itself, 0 to 1 from its top left
    // corner, for custom surface shading.
    float2 tile_pos;
    // Past 0 on a cap to a pole, whose vertex at the pole has 1.
    float cap;
#if defined(SHADOWS)
    float3 shadow_coord;
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    device const TerrainDrawableUBO& drawable = drawableVector[uboIndex];
    device const ProjectionUBO& projection = projectionVector[uboIndex];
    const float2 pos = float2(vertx.pos.xy);
    const float skirt = float(vertx.pos.z);
    const float height = surface_height(pos, drawable.dem_coords, ground_dem, terrain);
    const float elev = height - skirt * terrain.skirt_length;
    const float4 position = projectTileFor3D(pos, elev, projection);
    const float2 tile_pos = clamp(pos / 8192.0, float2(0.0), float2(1.0));
    FragmentStage out;
    out.position = position;
    out.drape_pos = tile_pos * drawable.drape_coords.x + drawable.drape_coords.yz;
    out.tile_pos = tile_pos;
    out.cap = pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y ? 1.0 : 0.0;
#if defined(SHADOWS)
    out.shadow_coord = shadow_coord_3d(
        pos,
        elev,
        drawable.shadow_flat,
        terrain.shadow_flat_z,
        drawable.shadow_globe.xyz,
        terrain.shadow_globe_row0.xyz,
        terrain.shadow_globe_row1.xyz,
        terrain.shadow_globe_row2.xyz,
        projection
    );
#endif
    return out;
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    const float4 color = drape.sample(drape_sampler, in.drape_pos);
    float4 shaded = color;
",
                $shade,
                r"
#if defined(SHADOWS)
    const float occluded = shadow_occluded(in.shadow_coord, terrain.shadow_params.y, shadow_map, shadow_map_sampler);
    const float shadow_factor = 1.0 - terrain.shadow_params.x * occluded;
    shaded.rgb *= shadow_factor;
#endif
    return half4(mln_fog(shaded, in.position.w, paintParams));
}
"
            ),
            fast_math: false,
        }
    };
}

/// The terrain's surface: a tile's grid, raised to the heights of the tile's
/// DEM with its skirts lowered and projected through the tile's entry of
/// `projectionVector`, in the colors of the tile's drape. A pole's vertices
/// stand at sea level. Rows of a pass's texture are stored north first, as
/// the drape is read.
pub(crate) const TERRAIN: MslSource = terrain_msl_surface!();

/// The ground's depth: the surface's grid, raised and projected as
/// `TERRAIN` does, writing each pixel's eye distance, an `f32`'s bits,
/// least significant byte first, as the texel's channels.
pub(crate) const TERRAIN_DEPTH: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: concat!(
        ground_height!(),
        r"
// The height of the surface's vertex at `pos`, in tile units of a tile that
// reads its DEM at `dem_coords`: the ground's, or sea level at a pole.
static float surface_height(float2 pos, float4 dem_coords, texture2d<float, access::read> dem,
                            device const TerrainSurfaceUBO& props) {
    if (pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y) {
        return 0.0;
    }
    return ground_height(pos, dem_coords, dem, props);
}

struct FragmentStage {
    float4 position [[position, invariant]];
    // The eye distance, which interpolates exactly across a triangle.
    float distance;
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    device const TerrainDrawableUBO& drawable = drawableVector[uboIndex];
    device const ProjectionUBO& projection = projectionVector[uboIndex];
    const float2 pos = float2(vertx.pos.xy);
    const float skirt = float(vertx.pos.z);
    const float height = surface_height(pos, drawable.dem_coords, ground_dem, terrain);
    const float4 position = projectTileFor3D(pos, height - skirt * terrain.skirt_length, projection);
    return {
        .position = position,
        .distance = position.w,
    };
}

float4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    const uint bits = as_type<uint>(in.distance);
    const uint4 bytes = uint4(bits, bits >> 8, bits >> 16, bits >> 24) & uint4(255);
    return float4(bytes) / 255.0;
}
"
    ),
    // Fast math would let the compiler fuse or reorder the f32 operations of
    // the terrain's height rule, which the CPU does one at a time, in order
    // (`crate::tile::dem`).
    fast_math: false,
};
