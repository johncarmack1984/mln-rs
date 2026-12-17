use mln_engine::draw::shadow::hlsl::{SHADOW_PROJECT, SHADOW_SAMPLE};
use mln_engine::shaders::terrain::hlsl::{FOG, GROUND_HEIGHT};
use mln_gfx::shaders::source::HlslSource;

const SHADING: &str = r"
#define STANDARD 0
#define COMBINED 1
#define IGOR 2
#define MULTIDIRECTIONAL 3
#define BASIC 4

float get_aspect(float2 deriv) {
    return deriv.x != 0.0 ? atan2(deriv.y, -deriv.x) : PI / 2.0 * (deriv.y > 0.0 ? 1.0 : -1.0);
}

// MapLibre's legacy hillshade algorithm (Method 0: STANDARD), which scales
// the slope exponentially by `curve`, a `HillshadeTilePropsUBO`'s
// `curve_rate` and `curve_scale`.
float4 standard_hillshade(float2 deriv, float intensity, float2 curve) {
    float azimuth = props.azimuths.x + PI;
    float slope = atan(0.625 * length(deriv));
    float aspect = get_aspect(deriv);

    float scaledSlope = curve.x != 0.0 ? (exp2(curve.x * slope) - 1.0) * curve.y : slope;

    float accent = cos(scaledSlope);
    float4 accent_color = (1.0 - accent) * props.accent * clamp(intensity * 2.0, 0.0, 1.0);

    float shade = abs(modulo((aspect + azimuth) / PI + 0.5, 2.0) - 1.0);
    float4 shade_color = lerp(props.shadows[0], props.highlights[0], shade) * sin(scaledSlope) * clamp(intensity * 2.0, 0.0, 1.0);

    return accent_color * (1.0 - shade_color.a) + shade_color;
}

// Basic directional hillshade (Method 4: BASIC)
float4 basic_hillshade(float2 deriv, float exaggeration) {
    deriv = deriv * exaggeration * 2.0;
    float azimuth = props.azimuths.x + PI;
    float cos_az = cos(azimuth);
    float sin_az = sin(azimuth);
    float cos_alt = cos(props.altitudes.x);
    float sin_alt = sin(props.altitudes.x);

    // Calculate the cosine of the angle between the light vector and the surface normal
    float cang = (sin_alt - (deriv.y * cos_az * cos_alt - deriv.x * sin_az * cos_alt)) / sqrt(1.0 + dot(deriv, deriv));
    float shade = clamp(cang, 0.0, 1.0);

    // Blend shadow and highlight based on intensity
    if (shade > 0.5) {
        return props.highlights[0] * (2.0 * shade - 1.0);
    } else {
        return props.shadows[0] * (1.0 - 2.0 * shade);
    }
}

// Multidirectional hillshade (Method 3: MULTIDIRECTIONAL)
float4 multidirectional_hillshade(float2 deriv, float exaggeration, int num_lights) {
    deriv = deriv * exaggeration * 2.0;
    float4 total_color = float4(0.0, 0.0, 0.0, 0.0);

    int count = min(num_lights, 4);

    // Iterate through all light sources
    for (int i = 0; i < 4; i++) {
        if (i >= count) break;

        // Select the light's altitude and azimuth from the float4 UBOs: a local
        // array indexed by the loop can live in scratch memory.
        float altitude = i == 0 ? props.altitudes.x : i == 1 ? props.altitudes.y : i == 2 ? props.altitudes.z : props.altitudes.w;
        float azimuth = i == 0 ? props.azimuths.x : i == 1 ? props.azimuths.y : i == 2 ? props.azimuths.z : props.azimuths.w;

        float cos_alt = cos(altitude);
        float sin_alt = sin(altitude);
        // Negate cos/sin azimuth for correct light direction
        float cos_az = -cos(azimuth);
        float sin_az = -sin(azimuth);

        // Calculate the cosine of the angle between the light vector and the surface normal
        float cang = (sin_alt - (deriv.y * cos_az * cos_alt - deriv.x * sin_az * cos_alt)) / sqrt(1.0 + dot(deriv, deriv));
        float shade = clamp(cang, 0.0, 1.0);

        // Accumulate shadow/highlight contribution from each light
        if (shade > 0.5) {
            total_color += props.highlights[i] * (2.0 * shade - 1.0) / float(count);
        } else {
            total_color += props.shadows[i] * (1.0 - 2.0 * shade) / float(count);
        }
    }

    return total_color;
}

// Combined shadow and highlight method (Method 1: COMBINED)
float4 combined_hillshade(float2 deriv, float exaggeration) {
    // Only supports one light source (index 0)
    deriv = deriv * exaggeration * 2.0;
    float azimuth = props.azimuths.x + PI;
    float cos_az = cos(azimuth);
    float sin_az = sin(azimuth);
    float cos_alt = cos(props.altitudes.x);
    float sin_alt = sin(props.altitudes.x);

    // Calculate the angle between the light vector and the surface normal
    float cang = acos((sin_alt - (deriv.y * cos_az * cos_alt - deriv.x * sin_az * cos_alt)) / sqrt(1.0 + dot(deriv, deriv)));

    cang = clamp(cang, 0.0, PI / 2.0);

    // Calculate shade and highlight components from angle and slope magnitude
    float shade = cang * atan(length(deriv)) * 4.0 / PI / PI;
    float highlight = (PI / 2.0 - cang) * atan(length(deriv)) * 4.0 / PI / PI;

    return props.shadows[0] * shade + props.highlights[0] * highlight;
}

// Igor's shadow/highlight method (Method 2: IGOR)
float4 igor_hillshade(float2 deriv, float exaggeration) {
    // Only supports one light source (index 0)
    deriv = deriv * exaggeration * 2.0;
    float aspect = get_aspect(deriv);
    float azimuth = props.azimuths.x + PI;

    // Slope strength is magnitude of slope vector, normalized to [0, 1]
    float slope_strength = atan(length(deriv)) * 2.0 / PI;

    // Aspect strength is difference between aspect and light azimuth, normalized to [0, 1]
    float aspect_strength = 1.0 - abs(modulo((aspect + azimuth) / PI + 0.5, 2.0) - 1.0);

    float shadow_strength = slope_strength * aspect_strength;
    float highlight_strength = slope_strength * (1.0 - aspect_strength);

    return props.shadows[0] * shadow_strength + props.highlights[0] * highlight_strength;
}

// Returns the color of the slope `deriv`, shaded as
// `method`/`exaggeration`/`curve`/`num_lights` say by the lights of `props`.
float4 hillshade(float2 deriv, float exaggeration, float2 curve, int num_lights, int method) {
    if (method == BASIC) {
        return basic_hillshade(deriv, exaggeration);
    } else if (method == COMBINED) {
        return combined_hillshade(deriv, exaggeration);
    } else if (method == IGOR) {
        return igor_hillshade(deriv, exaggeration);
    } else if (method == MULTIDIRECTIONAL) {
        return multidirectional_hillshade(deriv, exaggeration, num_lights);
    } else {
        return standard_hillshade(deriv, exaggeration, curve);
    }
}
";

pub(crate) const HILLSHADE: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 pos : TEXCOORD0;
    float cap : TEXCOORD1;
};
",
    vertex: &[r"
// Past 0 on a cap to a pole, whose vertex at the pole has 1.

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;

    output.position = projectTile(float2(input.a_pos), float2(input.a_pos));

    output.pos = float2(input.a_texture_pos) / 8192.0;
    output.pos.y = 1.0 - output.pos.y;
    output.cap = float(input.a_pos.y) < GLOBE_POLE_NORTH_Y || float(input.a_pos.y) > GLOBE_POLE_SOUTH_Y ? 1.0 : 0.0;
    return output;
}
"],
    fragment: &[
        SHADING,
        r"
float4 main(Varyings input) : SV_Target {
    float2 dim = float2(texture_size(image_texture));
    float2 sample_pos = (input.pos * (dim - 2.0) + 1.0) / dim;
    float4 pixel = image_texture.Sample(image_sampler, sample_pos);
    int num_lights = tilePropsVector[ubo_index].num_lights;
    // Without lights, the slopes as they were prepared, which the terrain's
    // surface shades.
    if (num_lights == 0) {
        return pixel;
    }

    float row_t = clamp(1.0 - input.pos.y, 0.0, 1.0);
    // The ground's frame, blended across the tile from its corners, turns
    // and scales the slopes into the ground's, facing east and south.
    // Blended as a + (b - a) t, which keeps a constant frame exact. North
    // turns around a pole, so only its direction is blended; the log2
    // stretches blend apart with the vertical midpoint curvature.
    float4 frame0 = tilePropsVector[ubo_index].ground_frames[0];
    float4 frame1 = tilePropsVector[ubo_index].ground_frames[1];
    float4 frame2 = tilePropsVector[ubo_index].ground_frames[2];
    float4 frame3 = tilePropsVector[ubo_index].ground_frames[3];
    float4 top = frame0 + (frame1 - frame0) * input.pos.x;
    float4 bottom = frame2 + (frame3 - frame2) * input.pos.x;
    float4 frame = top + (bottom - top) * row_t;
    float2 north = length(frame.xy) > 1e-6 ? normalize(frame.xy) : float2(0.0, -1.0);
    float2 east = float2(-north.y, north.x);
    float2 stretch = exp2(frame.zw + tilePropsVector[ubo_index].scale_curve * (4.0 * row_t * (1.0 - row_t)));
    // South as -north, not the slope north negated: flat ground's slope
    // stays +0, whose aspect is the same on every GPU.

    // The derivative is scaled back from [0, 1] texture range to world-space slope
    // Texture range [0, 1] corresponds to slope range [-4, 4]
    float2 grid_slope = (pixel.rg - 128.0 / 255.0) * 8.0;
    float2 deriv = float2(dot(grid_slope, east) * stretch.x, dot(grid_slope, -north) * stretch.y);
    // A cap to a pole has no DEM of its own, so it shades as flat ground.
    if (input.cap > 0.0) {
        deriv = (float2)0.0;
    }

    float2 curve = float2(tilePropsVector[ubo_index].curve_rate, tilePropsVector[ubo_index].curve_scale);
    return hillshade(deriv, tilePropsVector[ubo_index].exaggeration, curve, num_lights, tilePropsVector[ubo_index].method);
}
",
    ],
};

pub(crate) const HILLSHADE_PREPARE: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 pos : TEXCOORD0;
};
",
    vertex: &[r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.position = mul(drawable.matrix, float4(float2(input.a_pos), 0.0, 1.0));

    float2 epsilon = (float2)1.0 / tileProps.dimension;
    float scale = (tileProps.dimension.x - 2.0) / tileProps.dimension.x;
    output.pos = float2(input.a_texture_pos) / 8192.0 * scale + epsilon;
    return output;
}
"],
    fragment: &[r"
// The height in meters of the DEM at `coord`, by the rule of
// `mln_engine::tile::dem`. The channels aren't rounded: the decode is linear in
// them, so where a linear sampler interpolates them, it interpolates the
// heights.
float getElevation(float2 coord) {
    float3 rgb = image_texture.Sample(image_sampler, coord).rgb * 255.0;
    float4 unpack = tileProps.unpack;
    return (rgb.r * unpack.x + rgb.g * unpack.y + rgb.b * unpack.z + unpack.w) * tileProps.unpack_scale;
}

float4 main(Varyings input) : SV_Target {
    float2 epsilon = 1.0 / tileProps.dimension;
    float tileSize = tileProps.dimension.x - 4.0;

    // queried pixels (using Sobel operator kernel):
    // +-----------+
    // |   |   |   |
    // | a | b | c |
    // |   |   |   |
    // +-----------+
    // |   |   |   |
    // | d | e | f |
    // |   |   |   |
    // +-----------+
    // |   |   |   |
    // | g | h | i |
    // |   |   |   |
    // +-----------+

    float a = getElevation(input.pos + float2(-epsilon.x, -epsilon.y));
    float b = getElevation(input.pos + float2(0.0, -epsilon.y));
    float c = getElevation(input.pos + float2(epsilon.x, -epsilon.y));
    float d = getElevation(input.pos + float2(-epsilon.x, 0.0));
  //float e = getElevation(input.pos);
    float f = getElevation(input.pos + float2(epsilon.x, 0.0));
    float g = getElevation(input.pos + float2(-epsilon.x, epsilon.y));
    float h = getElevation(input.pos + float2(0.0, epsilon.y));
    float i = getElevation(input.pos + float2(epsilon.x, epsilon.y));

    // Convert the raw pixel-space derivative (slope) into world-space slope:
    // divide it by 8 times the meters a DEM pixel spans, the zoom 0 world's
    // width over the pixels across the zoom's tiles, which is
    // pow(2.0, 3.0 + log2_world_width - zoom) / tileSize.
    // The exaggeration factor is applied to scale the effect at lower zooms.
    float exaggerationFactor = tileProps.zoom < 2.0 ? 0.4 : tileProps.zoom < 4.5 ? 0.35 : 0.3;
    float exaggeration = tileProps.zoom < 15.0 ? (tileProps.zoom - 15.0) * exaggerationFactor : 0.0;

    float2 deriv = float2(
        (c + f + f + i) - (a + d + d + g),
        (g + h + h + i) - (a + b + b + c)
    ) * tileSize / pow(2.0, exaggeration + (3.0 + tileProps.log2_world_width - tileProps.zoom));

    // Encode the derivative into the color channels (r and g)
    // The derivative is scaled from world-space slope to the range [0, 1] for texture storage.
    // The maximum possible world-space derivative is assumed to be 4 (hence division by 8.0).
    // Flat ground is stored as 128/255, which 8 bits hold exactly, so that it
    // reads back as no slope at all.
    return clamp(float4(
        deriv.x / 8.0 + 128.0 / 255.0,
        deriv.y / 8.0 + 128.0 / 255.0,
        1.0,
        1.0), 0.0, 1.0);
}
"],
};

pub(crate) const TERRAIN_HILLSHADE: HlslSource = HlslSource {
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
",
        SHADING,
        r"
float4 main(Varyings input) : SV_Target {
    float4 color = drape_texture.Sample(drape_sampler, input.drape_pos);
    float4 shaded = color;

    int num_lights = lightVector[ubo_index].num_lights;
    if (num_lights != 0 && color.a != 0.0) {
        float row_t = clamp(input.tile_pos.y, 0.0, 1.0);
        float4 frame0 = lightVector[ubo_index].ground_frames[0];
        float4 frame1 = lightVector[ubo_index].ground_frames[1];
        float4 frame2 = lightVector[ubo_index].ground_frames[2];
        float4 frame3 = lightVector[ubo_index].ground_frames[3];
        float4 top = frame0 + (frame1 - frame0) * input.tile_pos.x;
        float4 bottom = frame2 + (frame3 - frame2) * input.tile_pos.x;
        float4 frame = top + (bottom - top) * row_t;
        float2 north = length(frame.xy) > 1e-6 ? normalize(frame.xy) : float2(0.0, -1.0);
        float2 east = float2(-north.y, north.x);
        float2 stretch = exp2(frame.zw + lightVector[ubo_index].scale_curve * (4.0 * row_t * (1.0 - row_t)));
        float2 grid_slope = (color.rg / color.a - 128.0 / 255.0) * 8.0;
        float2 deriv = float2(dot(grid_slope, east) * stretch.x, dot(grid_slope, -north) * stretch.y);
        if (input.cap > 0.0) {
            deriv = (float2)0.0;
        }
        float2 curve = float2(lightVector[ubo_index].curve_rate, lightVector[ubo_index].curve_scale);
        shaded = hillshade(deriv, lightVector[ubo_index].exaggeration, curve, num_lights, lightVector[ubo_index].method) * color.a;
    }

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
