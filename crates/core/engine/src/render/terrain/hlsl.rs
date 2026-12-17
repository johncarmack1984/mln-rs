use mln_gfx::shaders::source::HlslSource;

use crate::render::shadow::hlsl::{SHADOW_PROJECT, SHADOW_SAMPLE};

pub const GROUND_HEIGHT: &str = r"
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
";

pub const FOG: &str = r"
// `color`, premultiplied, of the surface `view_depth` pixels along the view,
// covered by the fog of `terrain`: mixed in linear components toward the fog's
// color by the square of how far past the ground blend the fog's depth is. The
// fog's alpha weighs its color; the coverage stays.
float4 fogged(float4 color, float view_depth) {
    float near = terrain.depth_range.x;
    float far = terrain.depth_range.y;
    float depth = min(far / (far - near) * (1.0 - near / view_depth), 1.0);
    if (terrain.ground_blend >= 1.0 || depth <= terrain.ground_blend || color.a == 0.0) {
        return color;
    }
    float horizon = smoothstep(0.0, 1.0, (depth - terrain.horizon_blend) / max(1.0 - terrain.horizon_blend, 1e-6));
    float4 tint = lerp(terrain.fog_color, terrain.horizon_color, horizon);
    float along = (depth - terrain.ground_blend) / (1.0 - terrain.ground_blend);
    float strength = along * along;
    float3 surface = pow(color.rgb / color.a, (float3)2.2);
    float3 mixed = surface * (1.0 - strength * tint.a) + tint.rgb * strength;
    return float4(pow(mixed, 1.0 / 2.2) * color.a, color.a);
}
";

pub(crate) const TERRAIN: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 drape_pos : TEXCOORD0;
    float view_depth : TEXCOORD1;
    float2 tile_pos : TEXCOORD2;
    float cap : TEXCOORD3;
#ifdef SHADOWS
    float3 shadow_coord : TEXCOORD4;
#endif
};
",
    vertex: &[
        GROUND_HEIGHT,
        r"
#ifdef SHADOWS
",
        SHADOW_PROJECT,
        r"
#endif

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    float2 pos = float2(input.a_pos.xy);
    float skirt = float(input.a_pos.z);
    float height = surface_height(pos, drawableVector[ubo_index].dem_coords);
    float elev = height - skirt * terrain.skirt_length;
    float2 tile_pos = clamp(pos / 8192.0, (float2)0.0, (float2)1.0);
    output.position = projectTileFor3D(pos, elev);
    float2 drape_pos = tile_pos * drawableVector[ubo_index].drape_coords.x + drawableVector[ubo_index].drape_coords.yz;
    output.drape_pos = drape_pos;
    output.view_depth = output.position.w;
    output.tile_pos = tile_pos;
    output.cap = pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y ? 1.0 : 0.0;
#ifdef SHADOWS
    output.shadow_coord = shadow_coord_3d(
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
    return output;
}
",
    ],
    fragment: &[
        FOG,
        r"
#ifdef SHADOWS
",
        SHADOW_SAMPLE,
        r"
#endif

float4 main(Varyings input) : SV_Target {
    float4 color = drape_texture.Sample(drape_sampler, input.drape_pos);
    float4 shaded = color;

#ifdef SHADOWS
    float occluded = shadow_occluded(input.shadow_coord, terrain.shadow_params.y);
    float shadow_factor = 1.0 - terrain.shadow_params.x * occluded;
    shaded.rgb *= shadow_factor;
#endif
    return fogged(shaded, input.view_depth);
}
",
    ],
};

pub(crate) const TERRAIN_DEPTH: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float distance : TEXCOORD0;
};
",
    vertex: &[
        GROUND_HEIGHT,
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
",
    ],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
    uint bits = asuint(input.distance);
    uint4 bytes = uint4(bits, bits >> 8u, bits >> 16u, bits >> 24u) & (uint4)255u;
    return float4(bytes) / 255.0;
}
"],
};
