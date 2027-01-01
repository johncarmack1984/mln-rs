use mln_gfx::shaders::source::HlslSource;

pub const GROUND_HEIGHT: &str = mln_gfx::minify_hlsl!(
    r"
// The height in meters of the DEM's bordered texel at `texel`, clamped to the
// texture, decoded by `terrain`.
float ground_texel_height(int2 texel) {
    int2 last = texture_size(ground_dem_texture) - 1;
    float3 rgb = round(ground_dem_texture.Load(int3(clamp(texel, (int2)0, last), 0)).rgb * 255.0);
    float4 unpack = terrain.unpack;
    return (rgb.r * unpack.x + rgb.g * unpack.y + rgb.b * unpack.z + unpack.w) * terrain.unpack_scale;
}

// The height in meters, exaggerated, at `pos` in tile units of a tile that
// reads its DEM at `dem_coords`: the DEM uv's scale and offset, then the
// DEM's width in pixels, 0 for flat ground.
float ground_height(float2 pos, float4 dem_coords) {
    float dim = dem_coords.w;
    if (dim == 0.0) {
        return 0.0;
    }
    float2 coord = (pos / 8192.0 * dem_coords.x + dem_coords.yz) * dim + 1.5;
    float2 first = floor(coord);
    float2 f = coord - first;
    int2 texel = int2(first);
    float tl = ground_texel_height(texel);
    float tr = ground_texel_height(texel + int2(1, 0));
    float bl = ground_texel_height(texel + int2(0, 1));
    float br = ground_texel_height(texel + int2(1, 1));
    float top = tl * (1.0 - f.x) + tr * f.x;
    float bottom = bl * (1.0 - f.x) + br * f.x;
    return (top * (1.0 - f.y) + bottom * f.y) * terrain.exaggeration;
}

// The height of the surface's vertex at `pos`, in tile units of a tile that
// reads its DEM at `dem_coords`: the ground's, or sea level at a pole.
float surface_height(float2 pos, float4 dem_coords) {
    if (pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y) {
        return 0.0;
    }
    return ground_height(pos, dem_coords);
}
"
);

pub const SURFACE_SLOPE: &str = mln_gfx::minify_hlsl!(
    r"
#ifdef LIGHTING
float2 surface_slope(float2 pos, float4 dem_coords, float4 dem_scale, float tile_y) {
    float dim = dem_coords.w;
    if (dim == 0.0 || pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y) {
        return float2(0.0, 0.0);
    }
    float2 coord = (pos / 8192.0 * dem_coords.x + dem_coords.yz) * dim + 1.5;
    float2 first = floor(coord);
    float2 f = coord - first;
    int2 texel = int2(first);
    float c00 = ground_texel_height(texel);
    float c10 = ground_texel_height(texel + int2(1, 0));
    float c01 = ground_texel_height(texel + int2(0, 1));
    float c11 = ground_texel_height(texel + int2(1, 1));
    float top = c00 * (1.0 - f.x) + c10 * f.x;
    float bottom = c01 * (1.0 - f.x) + c11 * f.x;

    float l0 = ground_texel_height(texel + int2(-1, 0));
    float l1 = ground_texel_height(texel + int2(-1, 1));
    float r0 = ground_texel_height(texel + int2(2, 0));
    float r1 = ground_texel_height(texel + int2(2, 1));
    float u0 = ground_texel_height(texel + int2(0, -1));
    float u1 = ground_texel_height(texel + int2(1, -1));
    float d0 = ground_texel_height(texel + int2(0, 2));
    float d1 = ground_texel_height(texel + int2(1, 2));

    float h_left = (l0 * (1.0 - f.x) + c00 * f.x) * (1.0 - f.y) + (l1 * (1.0 - f.x) + c01 * f.x) * f.y;
    float h_right = (c10 * (1.0 - f.x) + r0 * f.x) * (1.0 - f.y) + (c11 * (1.0 - f.x) + r1 * f.x) * f.y;
    float h_up = (u0 * (1.0 - f.x) + u1 * f.x) * (1.0 - f.y) + top * f.y;
    float h_down = bottom * (1.0 - f.y) + (d0 * (1.0 - f.x) + d1 * f.x) * f.y;

    float2 inv_m = lerp(dem_scale.xy, dem_scale.zw, tile_y);
    float slope_x = (h_right - h_left) * 0.5 * terrain.exaggeration * inv_m.x;
    float slope_y = (h_down - h_up) * 0.5 * terrain.exaggeration * inv_m.y;
    return float2(slope_x, slope_y);
}
#endif
"
);

/// Completes a terrain fragment after any custom shading of the drape.
pub const SURFACE_LIGHTING: &str = mln_gfx::minify_hlsl!(
    r"
#ifdef SHADOWS
    float daylight = input.shadow_coord.w;
    float occluded = shadow_occluded(input.shadow_coord.xyz, terrain.light_direct.w, terrain.shadow_filter.x, daylight > 0.0, true) * daylight;
    float neutral = 1.0 - terrain.ground_darkening * occluded;
#else
    float neutral = 1.0;
#endif
#ifdef LIGHTING
    float ndotl = clamp(input.ndotl, 0.0, 1.0);
#ifdef SHADOWS
    float direct = ndotl * (1.0 - terrain.light_ambient.w * occluded);
#else
    float direct = ndotl;
#endif
    float3 lit = min((float3)(1.0), terrain.light_ambient.rgb + terrain.light_direct.rgb * direct);
    shaded.rgb *= lerp((float3)(neutral), lit, terrain.light_dir.w);
#else
    shaded.rgb *= neutral;
#endif
    return mln_fog(shaded, input.position);
}
"
);

#[doc(hidden)]
pub const SURFACE_VERTEX_HEAD: &str = mln_gfx::minify_hlsl!(
    r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    float2 pos = float2(input.a_pos.xy);
    float skirt = float(input.a_pos.z);
    float2 tile_pos = clamp(pos / 8192.0, (float2)0.0, (float2)1.0);
    float height = surface_height(pos, drawableVector[ubo_index].dem_coords);
#ifdef LIGHTING
    float2 slope = surface_slope(pos, drawableVector[ubo_index].dem_coords, drawableVector[ubo_index].dem_scale, tile_pos.y);
    float3 normal = normalize(float3(slope, 1.0));
#endif
    float elev = height - skirt * terrain.skirt_length;
    output.position = projectTileFor3D(pos, elev);
    float2 drape_pos = tile_pos * drawableVector[ubo_index].drape_coords.x + drawableVector[ubo_index].drape_coords.yz;
    output.drape_pos = drape_pos;
"
);

#[doc(hidden)]
pub const SURFACE_VERTEX_TAIL: &str = mln_gfx::minify_hlsl!(
    r"
#ifdef SHADOWS
#ifdef PROJECTION_GLOBE
    float3 radial = normalize(MLN_PROJECTION.anchor.xyz + projectToSphere(pos + MLN_PROJECTION.translate, pos));
    float sun = lerp(terrain.light_dir.z, dot(terrain.globe_light_dir.xyz, radial), terrain.globe_light_dir.w);
    output.shadow_coord.w = smoothstep(0.0, 0.15, sun);
#else
    output.shadow_coord.w = 1.0;
#endif
    output.shadow_coord.xyz = shadow_coord_3d(
        pos,
        elev,
        drawableVector[ubo_index].shadow_flat,
        terrain.shadow_flat_z,
        drawableVector[ubo_index].shadow_globe.xyz,
        terrain.shadow_globe_row0.xyz,
        terrain.shadow_globe_row1.xyz,
        terrain.shadow_globe_row2.xyz
    );
#endif
#ifdef LIGHTING
#ifdef PROJECTION_GLOBE
    float3 up = normalize(MLN_PROJECTION.anchor.xyz + projectToSphere(pos + MLN_PROJECTION.translate, pos));
    float3 east_raw = float3(up.z, 0.0, -up.x);
    float east_len = length(east_raw);
    float3 east = east_len > 1e-6 ? east_raw / east_len : float3(1.0, 0.0, 0.0);
    float3 south = cross(east, up);
    float3 lg = terrain.globe_light_dir.xyz;
    float3 turned = float3(-dot(lg, east), -dot(lg, south), dot(lg, up));
    float3 local_light = lerp(terrain.light_dir.xyz, turned, terrain.globe_light_dir.w);
    output.ndotl = saturate(dot(normal, local_light));
#else
    output.ndotl = saturate(dot(normal, terrain.light_dir.xyz));
#endif
#endif
    return output;
}
"
);

/// Builds an HLSL terrain surface shader ([`HlslSource`]): with no arguments
/// for plain drapes, or with `($extra_varyings, $vertex_extra, [$defs...],
/// $shade)` to inject extra varyings, vertex computations (`pos`, `tile_pos`,
/// `output`), fragment helper sections, and shading that defines
/// `float4 shaded`.
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_hlsl_surface {
    () => {
        $crate::terrain_hlsl_surface!(
            "",
            "",
            [],
            "    float4 shaded = drape_texture.Sample(drape_sampler, input.drape_pos);\n"
        )
    };
    ($extra_varyings:expr, $vertex_extra:expr, [$($def:expr),* $(,)?], $shade:expr) => {
        mln_gfx::shaders::source::HlslSource {
            shared: mln_gfx::minify_hlsl!(concat!(
                r"
struct Varyings {
    float4 position : SV_Position;
    float2 drape_pos : TEXCOORD0;
#ifdef SHADOWS
    float4 shadow_coord : TEXCOORD1;
#endif
#ifdef LIGHTING
    float ndotl : TEXCOORD2;
#endif
",
                $extra_varyings,
                r"
};
"
            )),
            vertex: &[
                $crate::shaders::terrain::hlsl::GROUND_HEIGHT,
                $crate::shaders::terrain::hlsl::SURFACE_SLOPE,
                mln_gfx::minify_hlsl!("#ifdef SHADOWS\n"),
                $crate::draw::shadow::hlsl::SHADOW_PROJECT,
                mln_gfx::minify_hlsl!("#endif\n"),
                $crate::shaders::terrain::hlsl::SURFACE_VERTEX_HEAD,
                mln_gfx::minify_hlsl!($vertex_extra),
                $crate::shaders::terrain::hlsl::SURFACE_VERTEX_TAIL,
            ],
            fragment: &[
                mln_gfx::minify_hlsl!("#ifdef SHADOWS\n"),
                $crate::draw::shadow::hlsl::SHADOW_SAMPLE,
                mln_gfx::minify_hlsl!("#endif\n"),
                $($def,)*
                mln_gfx::minify_hlsl!(concat!("float4 main(Varyings input) : SV_Target {\n", $shade)),
                $crate::shaders::terrain::hlsl::SURFACE_LIGHTING,
            ],
        }
    };
}

/// Shared grid projection and varyings for terrain surface programs.
pub const TERRAIN: HlslSource = terrain_hlsl_surface!();

pub(crate) const TERRAIN_DEPTH: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float distance : TEXCOORD0;
};
"
    ),
    vertex: &[
        GROUND_HEIGHT,
        mln_gfx::minify_hlsl!(
            r"
// The eye distance, which interpolates exactly across a triangle.

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    float2 pos = float2(input.a_pos.xy);
    float skirt = float(input.a_pos.z);
    float height = surface_height(pos, drawableVector[ubo_index].dem_coords);
    output.position = projectTileFor3D(pos, height - skirt * terrain.skirt_length);
    output.distance = output.position.w;
    return output;
}
"
        ),
    ],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
float4 main(Varyings input) : SV_Target {
    uint bits = asuint(input.distance);
    uint4 bytes = uint4(bits, bits >> 8u, bits >> 16u, bits >> 24u) & (uint4)255u;
    return float4(bytes) / 255.0;
}
"
    )],
};
