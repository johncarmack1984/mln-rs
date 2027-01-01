//! The MSL of the terrain's programs, and the snippets of the ground that
//! other programs include.

use mln_gfx::shaders::source::MslSource;

/// The height rule of `crate::tile::dem`, over the DEM tile a draw reads: its
/// RGBA8 texels behind a two-texel border, decoded by a `TerrainSurfaceUBO`,
/// plus `surface_height`.
pub const GROUND_HEIGHT: &str = mln_gfx::minify_msl!(
    r"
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

// The height of the surface's vertex at `pos`, in tile units of a tile that
// reads its DEM at `dem_coords`: the ground's, or sea level at a pole.
static float surface_height(float2 pos, float4 dem_coords, texture2d<float, access::read> dem,
                            device const TerrainSurfaceUBO& props) {
    if (pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y) {
        return 0.0;
    }
    return ground_height(pos, dem_coords, dem, props);
}
"
);

#[doc(hidden)]
pub const SURFACE_SLOPE: &str = mln_gfx::minify_msl!(
    r"
#if defined(LIGHTING)
static float2 surface_slope(float2 pos, float4 dem_coords, float4 dem_scale, float tile_y,
                            texture2d<float, access::read> dem, device const TerrainSurfaceUBO& props) {
    const float dim = dem_coords.w;
    if (dim == 0.0 || pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y) {
        return float2(0.0, 0.0);
    }
    const float2 coord = (pos / 8192.0 * dem_coords.x + dem_coords.yz) * dim + 1.5;
    const float2 first = floor(coord);
    const float2 f = coord - first;
    const int2 texel = int2(first);
    const float c00 = ground_texel_height(dem, texel, props);
    const float c10 = ground_texel_height(dem, texel + int2(1, 0), props);
    const float c01 = ground_texel_height(dem, texel + int2(0, 1), props);
    const float c11 = ground_texel_height(dem, texel + int2(1, 1), props);
    const float top = c00 * (1.0 - f.x) + c10 * f.x;
    const float bottom = c01 * (1.0 - f.x) + c11 * f.x;

    const float l0 = ground_texel_height(dem, texel + int2(-1, 0), props);
    const float l1 = ground_texel_height(dem, texel + int2(-1, 1), props);
    const float r0 = ground_texel_height(dem, texel + int2(2, 0), props);
    const float r1 = ground_texel_height(dem, texel + int2(2, 1), props);
    const float u0 = ground_texel_height(dem, texel + int2(0, -1), props);
    const float u1 = ground_texel_height(dem, texel + int2(1, -1), props);
    const float d0 = ground_texel_height(dem, texel + int2(0, 2), props);
    const float d1 = ground_texel_height(dem, texel + int2(1, 2), props);

    const float h_left = (l0 * (1.0 - f.x) + c00 * f.x) * (1.0 - f.y) + (l1 * (1.0 - f.x) + c01 * f.x) * f.y;
    const float h_right = (c10 * (1.0 - f.x) + r0 * f.x) * (1.0 - f.y) + (c11 * (1.0 - f.x) + r1 * f.x) * f.y;
    const float h_up = (u0 * (1.0 - f.x) + u1 * f.x) * (1.0 - f.y) + top * f.y;
    const float h_down = bottom * (1.0 - f.y) + (d0 * (1.0 - f.x) + d1 * f.x) * f.y;

    const float2 inv_m = mix(dem_scale.xy, dem_scale.zw, tile_y);
    const float slope_x = (h_right - h_left) * 0.5 * props.exaggeration * inv_m.x;
    const float slope_y = (h_down - h_up) * 0.5 * props.exaggeration * inv_m.y;
    return float2(slope_x, slope_y);
}
#endif
"
);

#[doc(hidden)]
pub const SURFACE_VERTEX_HEAD: &str = mln_gfx::minify_msl!(
    r"
FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    device const TerrainDrawableUBO& drawable = drawableVector[uboIndex];
    device const ProjectionUBO& projection = projectionVector[uboIndex];
    const float2 pos = float2(vertx.pos.xy);
    const float skirt = float(vertx.pos.z);
    const float2 tile_pos = clamp(pos / 8192.0, float2(0.0), float2(1.0));
    const float height = surface_height(pos, drawable.dem_coords, ground_dem, terrain);
#if defined(LIGHTING)
    const float2 slope = surface_slope(pos, drawable.dem_coords, drawable.dem_scale, tile_pos.y, ground_dem, terrain);
    const float3 normal = normalize(float3(slope, 1.0));
#endif
    const float elev = height - skirt * terrain.skirt_length;
    const float4 position = projectTileFor3D(pos, elev, projection);
    FragmentStage out;
    out.position = position;
    out.drape_pos = tile_pos * drawable.drape_coords.x + drawable.drape_coords.yz;
"
);

#[doc(hidden)]
pub const SURFACE_VERTEX_TAIL: &str = mln_gfx::minify_msl!(
    r"
#if defined(SHADOWS)
#if defined(PROJECTION_GLOBE)
    const float3 radial = normalize(projection.anchor.xyz + projectToSphere(pos + projection.translate, pos, projection));
    const float sun = mix(terrain.light_dir.z, dot(terrain.globe_light_dir.xyz, radial), terrain.globe_light_dir.w);
    const float daylight = smoothstep(0.0, 0.15, sun);
#else
    const float daylight = 1.0;
#endif
    const float3 shadow_pos = shadow_coord_3d(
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
    out.shadow_coord = float4(shadow_pos, daylight);
#endif
#if defined(LIGHTING)
#if defined(PROJECTION_GLOBE)
    const float3 up = normalize(projection.anchor.xyz + projectToSphere(pos + projection.translate, pos, projection));
    const float3 east_raw = float3(up.z, 0.0, -up.x);
    const float east_len = length(east_raw);
    const float3 east = east_len > 1e-6 ? east_raw / east_len : float3(1.0, 0.0, 0.0);
    const float3 south = cross(east, up);
    const float3 lg = terrain.globe_light_dir.xyz;
    const float3 turned = float3(-dot(lg, east), -dot(lg, south), dot(lg, up));
    const float3 local_light = mix(terrain.light_dir.xyz, turned, terrain.globe_light_dir.w);
    out.ndotl = clamp(dot(normal, local_light), 0.0, 1.0);
#else
    out.ndotl = clamp(dot(normal, terrain.light_dir.xyz), 0.0, 1.0);
#endif
#endif
    return out;
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
"
);

#[doc(hidden)]
pub const SURFACE_LIGHTING: &str = mln_gfx::minify_msl!(
    r"
#if defined(SHADOWS)
    const float daylight = in.shadow_coord.w;
    const float occluded = shadow_occluded(in.shadow_coord.xyz, terrain.light_direct.w, terrain.shadow_filter.x, daylight > 0.0, true, shadow_map, shadow_map_sampler) * daylight;
    const float neutral = 1.0 - terrain.ground_darkening * occluded;
#else
    const float neutral = 1.0;
#endif
#if defined(LIGHTING)
    const float ndotl = clamp(in.ndotl, 0.0, 1.0);
#if defined(SHADOWS)
    const float direct = ndotl * (1.0 - terrain.light_ambient.w * occluded);
#else
    const float direct = ndotl;
#endif
    const float3 lit = min(float3(1.0), terrain.light_ambient.rgb + terrain.light_direct.rgb * direct);
    shaded.rgb *= mix(float3(neutral), lit, terrain.light_dir.w);
#else
    shaded.rgb *= neutral;
#endif
    return half4(mln_fog_at(shaded, in.position.w, in.position.xy, paintParams));
}
"
);

/// Builds an MSL terrain surface shader ([`MslSource`]): with no arguments for
/// plain drapes, or with `($extra_varyings, $vertex_extra, [$defs...], $shade)`
/// to inject extra varyings, vertex computations (`pos`, `tile_pos`, `out`),
/// fragment helper sections, and shading that defines `float4 shaded`.
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_msl_surface {
    () => {
        $crate::terrain_msl_surface!(
            "",
            "",
            [],
            "    float4 shaded = drape.sample(drape_sampler, in.drape_pos);\n"
        )
    };
    ($extra_varyings:expr, $vertex_extra:expr, [$($def:expr),* $(,)?], $shade:expr) => {
        mln_gfx::shaders::source::MslSource {
            vertex_main_function: r"vertexMain",
            fragment_main_function: r"fragmentMain",
            source: &[
                $crate::shaders::terrain::msl::GROUND_HEIGHT,
                $($def,)*
                mln_gfx::minify_msl!("#if defined(SHADOWS)\n"),
                $crate::draw::shadow::msl::SHADOW_PROJECT,
                $crate::draw::shadow::msl::SHADOW_SAMPLE,
                mln_gfx::minify_msl!("#endif\n"),
                $crate::shaders::terrain::msl::SURFACE_SLOPE,
                mln_gfx::minify_msl!(concat!(
                    r"
struct FragmentStage {
    float4 position [[position, invariant]];
    float2 drape_pos;
#if defined(SHADOWS)
    float4 shadow_coord;
#endif
#if defined(LIGHTING)
    float ndotl;
#endif
",
                    $extra_varyings,
                    r"
};
"
                )),
                $crate::shaders::terrain::msl::SURFACE_VERTEX_HEAD,
                mln_gfx::minify_msl!($vertex_extra),
                $crate::shaders::terrain::msl::SURFACE_VERTEX_TAIL,
                mln_gfx::minify_msl!($shade),
                $crate::shaders::terrain::msl::SURFACE_LIGHTING,
            ],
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
    source: &[
        GROUND_HEIGHT,
        mln_gfx::minify_msl!(
            r"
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
    ],
    // Fast math would let the compiler fuse or reorder the f32 operations of
    // the terrain's height rule, which the CPU does one at a time, in order
    // (`crate::tile::dem`).
    fast_math: false,
};
