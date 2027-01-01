//! The MSL of the hillshades' programs.

use mln_gfx::shaders::source::MslSource;

macro_rules! hillshade_common {
    () => {
        r"
#define PI 3.141592653589793
#define STANDARD 0
#define COMBINED 1
#define IGOR 2
#define MULTIDIRECTIONAL 3
#define BASIC 4

// Minimax degree-3 approximation of `(0.5 - asin(ax) / PI)` for `ax in [0, 1]`
// (max error < 1.5e-5, exact at 0 and 1).
static float half_minus_asin_over_pi(float ax) {
    const float p = ((-0.006888639 * ax + 0.024822189) * ax - 0.067895900) * ax + 0.5;
    return sqrt(1.0 - ax) * p;
}

// Evaluates `abs(glMod((aspect + az + PI) / PI + 0.5, 2.0) - 1.0)` =
// `0.5 + asin(sin(aspect + az)) / PI` for a non-zero slope vector `v` and
// `inv_len = rsqrt(dot(v, v))`.
static float aspect_shade(float2 v, float inv_len, float2 azimuth_dir) {
    const float sin_phi = clamp(dot(v, azimuth_dir) * inv_len, -1.0, 1.0);
    const float t = half_minus_asin_over_pi(abs(sin_phi));
    return sin_phi < 0.0 ? t : 1.0 - t;
}

// MapLibre's legacy hillshade algorithm (Method 0: STANDARD)
void standard_hillshade(float2 deriv, device const HillshadeEvaluatedPropsUBO& props, thread half4& fragColor) {
    const float2 s = deriv * 0.625;
    const float s2 = dot(s, s);
    if (!(s2 > 0.0)) {
        fragColor = half4(0.0);
        return;
    }
    const float inv_s = rsqrt(s2);
    const float s_len = s2 * inv_s;

    float cos_slope = rsqrt(1.0 + s2);
    float sin_slope = s_len * cos_slope;
    // Uniform branch: at default exaggeration (0.5), curve_rate is 0 and
    // cos/sin(atan(s_len)) are already exact above without exp2, cos, or sin.
    if (props.curve_rate != 0.0) {
        const float slope = PI * (0.5 - half_minus_asin_over_pi(min(sin_slope, 1.0)));
        const float scaled_slope = (exp2(props.curve_rate * slope) - 1.0) * props.curve_scale;
        cos_slope = cos(scaled_slope);
        sin_slope = sin(scaled_slope);
    }

    const float shade = aspect_shade(s, inv_s, props.azimuth_dir);
    const float intensity = props.standard_intensity;
    const float4 shade_color = mix(props.shadows[0], props.highlights[0], shade) * (sin_slope * intensity);
    const float accent_weight = (1.0 - cos_slope) * intensity * (1.0 - shade_color.a);
    fragColor = half4(props.accent * accent_weight + shade_color);
}
"
    };
}

macro_rules! hillshade_all_methods {
    () => {
        r"
// Basic directional hillshade (Method 4: BASIC)
void basic_hillshade(float2 deriv, device const HillshadeEvaluatedPropsUBO& props, thread half4& fragColor) {
    deriv = deriv * props.exaggeration * 2.0;
    float4 light = props.light_dirs[0];

    // Calculate the cosine of the angle between the light vector and the surface normal
    float cang = (light.z - dot(deriv, light.xy)) / sqrt(1.0 + dot(deriv, deriv));
    float shade = clamp(cang, 0.0, 1.0);

    // Blend shadow and highlight based on intensity
    if (shade > 0.5) {
        fragColor = half4(props.highlights[0] * (2.0 * shade - 1.0));
    } else {
        fragColor = half4(props.shadows[0] * (1.0 - 2.0 * shade));
    }
}

inline float4 multidirectional_light(float2 deriv, float denom, float4 light, float4 highlight, float4 shadow) {
    float cang = (light.z - dot(deriv, light.xy)) / denom;
    float shade = clamp(cang, 0.0, 1.0);
    float t = 2.0 * shade - 1.0;
    return highlight * max(t, 0.0) + shadow * max(-t, 0.0);
}

// Multidirectional hillshade (Method 3: MULTIDIRECTIONAL)
void multidirectional_hillshade(float2 deriv, device const HillshadeEvaluatedPropsUBO& props, thread half4& fragColor) {
    deriv = deriv * props.exaggeration * 2.0;
    float denom = sqrt(1.0 + dot(deriv, deriv));
    int count = min(props.num_lights, 4);
    if (count <= 0) {
        fragColor = half4(0);
        return;
    }

    float4 total_color = multidirectional_light(deriv, denom, props.light_dirs[0], props.highlights[0], props.shadows[0]);
    if (count > 1) {
        total_color += multidirectional_light(deriv, denom, props.light_dirs[1], props.highlights[1], props.shadows[1]);
    }
    if (count > 2) {
        total_color += multidirectional_light(deriv, denom, props.light_dirs[2], props.highlights[2], props.shadows[2]);
    }
    if (count > 3) {
        total_color += multidirectional_light(deriv, denom, props.light_dirs[3], props.highlights[3], props.shadows[3]);
    }

    fragColor = half4(total_color / float(count));
}

// Combined shadow and highlight method (Method 1: COMBINED)
void combined_hillshade(float2 deriv, device const HillshadeEvaluatedPropsUBO& props, thread half4& fragColor) {
    // Only supports one light source (index 0)
    deriv = deriv * props.exaggeration * 2.0;
    float4 light = props.light_dirs[0];

    // Calculate the angle between the light vector and the surface normal
    float cang = acos(clamp((light.z - dot(deriv, light.xy)) / sqrt(1.0 + dot(deriv, deriv)), -1.0, 1.0));

    cang = clamp(cang, 0.0, PI / 2.0);

    // Calculate shade and highlight components from angle and slope magnitude
    float shade = cang * atan(length(deriv)) * 4.0 / PI / PI;
    float highlight = (PI / 2.0 - cang) * atan(length(deriv)) * 4.0 / PI / PI;

    fragColor = half4(props.shadows[0] * shade + props.highlights[0] * highlight);
}

// Igor's shadow/highlight method (Method 2: IGOR)
void igor_hillshade(float2 deriv, device const HillshadeEvaluatedPropsUBO& props, thread half4& fragColor) {
    // Only supports one light source (index 0)
    const float2 scaled_deriv = deriv * (props.exaggeration * 2.0);
    const float s2 = dot(scaled_deriv, scaled_deriv);
    if (!(s2 > 0.0)) {
        fragColor = half4(0.0);
        return;
    }
    const float inv_s = rsqrt(s2);

    // Slope strength is magnitude of slope vector, normalized to [0, 1]
    const float slope_strength = atan(s2 * inv_s) * (2.0 / PI);

    // Aspect strength is difference between aspect and light azimuth, normalized to [0, 1]
    const float aspect_strength = 1.0 - aspect_shade(scaled_deriv, inv_s, props.azimuth_dir);

    const float shadow_strength = slope_strength * aspect_strength;
    const float highlight_strength = slope_strength * (1.0 - aspect_strength);

    fragColor = half4(props.shadows[0] * shadow_strength + props.highlights[0] * highlight_strength);
}

// The color of the slope `deriv`, shaded by `props`.
static half4 hillshade_color(float2 deriv, device const HillshadeEvaluatedPropsUBO& props) {
    thread half4 fragColor;
    if (props.method == STANDARD) {
        standard_hillshade(deriv, props, fragColor);
    } else if (props.method == COMBINED) {
        combined_hillshade(deriv, props, fragColor);
    } else if (props.method == IGOR) {
        igor_hillshade(deriv, props, fragColor);
    } else if (props.method == MULTIDIRECTIONAL) {
        multidirectional_hillshade(deriv, props, fragColor);
    } else if (props.method == BASIC) {
        basic_hillshade(deriv, props, fragColor);
    } else {
        standard_hillshade(deriv, props, fragColor);
    }
    return fragColor;
}
"
    };
}

macro_rules! hillshade_shading {
    () => {
        concat!(hillshade_common!(), hillshade_all_methods!())
    };
    (specialize_standard) => {
        concat!(
            hillshade_common!(),
            r"
#if defined(HILLSHADE_STANDARD)
static half4 hillshade_color(float2 deriv, device const HillshadeEvaluatedPropsUBO& props) {
    thread half4 fragColor;
    standard_hillshade(deriv, props, fragColor);
    return fragColor;
}
#else
",
            hillshade_all_methods!(),
            r"
#endif
"
        )
    };
}

pub(crate) const HILLSHADE_PREPARE: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: r"

struct FragmentStage {
    float4 position [[position, invariant]];
    float2 pos;
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    const float4 position = drawable.matrix * float4(float2(vertx.pos), 0, 1);

    float2 epsilon = 1.0 / tileProps.dimension;
    float scale = (tileProps.dimension.x - 2.0) / tileProps.dimension.x;
    float2 pos = (float2(vertx.texture_pos) / 8192.0) * scale + epsilon;

    return {
        .position    = position,
        .pos         = pos,
    };
}

// The height in meters of the DEM at `coord`, by the rule of
// `mln_engine::tile::dem`. The channels aren't rounded: the decode is linear in
// them, so where a linear sampler interpolates them, it interpolates the
// heights.
float getElevation(float2 coord, texture2d<float, access::sample> image, sampler image_sampler, float4 unpack,
                   float unpack_scale) {
    const float3 rgb = image.sample(image_sampler, coord).rgb * 255.0;
    return (rgb.r * unpack.x + rgb.g * unpack.y + rgb.b * unpack.z + unpack.w) * unpack_scale;
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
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
    float a = getElevation(in.pos + float2(-epsilon.x, -epsilon.y), image, image_sampler, tileProps.unpack, tileProps.unpack_scale);
    float b = getElevation(in.pos + float2(0, -epsilon.y), image, image_sampler, tileProps.unpack, tileProps.unpack_scale);
    float c = getElevation(in.pos + float2(epsilon.x, -epsilon.y), image, image_sampler, tileProps.unpack, tileProps.unpack_scale);
    float d = getElevation(in.pos + float2(-epsilon.x, 0), image, image_sampler, tileProps.unpack, tileProps.unpack_scale);
  //float e = getElevation(in.pos, image, image_sampler, tileProps.unpack, tileProps.unpack_scale);
    float f = getElevation(in.pos + float2(epsilon.x, 0), image, image_sampler, tileProps.unpack, tileProps.unpack_scale);
    float g = getElevation(in.pos + float2(-epsilon.x, epsilon.y), image, image_sampler, tileProps.unpack, tileProps.unpack_scale);
    float h = getElevation(in.pos + float2(0, epsilon.y), image, image_sampler, tileProps.unpack, tileProps.unpack_scale);
    float i = getElevation(in.pos + float2(epsilon.x, epsilon.y), image, image_sampler, tileProps.unpack, tileProps.unpack_scale);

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
    float4 color = clamp(float4(
        deriv.x / 8.0 + 128.0 / 255.0,
        deriv.y / 8.0 + 128.0 / 255.0,
        1.0,
        1.0), 0.0, 1.0);

    return half4(color);
}
",
    fast_math: true,
});

pub(crate) const HILLSHADE: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: concat!(
        hillshade_shading!(),
        r"

struct FragmentStage {
    float4 position [[position, invariant]];
    float2 pos;
    // Past 0 on a cap to a pole, whose vertex at the pole has 1.
    float cap;
#if defined(PROJECTION_GLOBE)
    float3 globe_normal;
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    const float4 position = projectTile(float2(vertx.pos), float2(vertx.pos), projectionVector[uboIndex]);
    float2 pos = float2(vertx.texture_pos) / 8192.0;
    // Metal's texture coordinate origin differs from some renderers;
    // restore Y-flip to match prepare pass and historical behavior.
    pos.y = 1.0 - pos.y;

    return {
        .position    = position,
        .pos         = pos,
        .cap         = vertx.pos.y < GLOBE_POLE_NORTH_Y || vertx.pos.y > GLOBE_POLE_SOUTH_Y ? 1.0 : 0.0,
#if defined(PROJECTION_GLOBE)
        .globe_normal = globeSurfaceNormal(float2(vertx.pos), float2(vertx.pos), projectionVector[uboIndex]),
#endif
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    float2 dim = float2(image.get_width(), image.get_height());
    float2 sample_pos = (in.pos * (dim - 2.0) + 1.0) / dim;
    float4 pixel = image.sample(image_sampler, sample_pos);
    // Without lights, the slopes as they were prepared, which the terrain's
    // surface shades, with flat ground moved to 514/1023, which the 10 bits
    // of its drape hold exactly, so that it still reads back as no slope.
    // Blue holds the coverage, since alpha's 2 bits round that of the drape's
    // mips.
    if (props.num_lights == 0) {
        pixel.rg += 514.0 / 1023.0 - 128.0 / 255.0;
        pixel.b = pixel.a;
        return half4(mln_fog_at(float4(pixel), in.position.w, in.position.xy, paintParams));
    }

    device const HillshadeTilePropsUBO& tileProps = tilePropsVector[uboIndex];

    // The ground's frame, blended across the tile from its corners, turns
    // and scales the slopes into the ground's, facing east and south.
    // Blended as a + (b - a) t, which keeps a constant frame exact. North
    // turns around a pole, so only its direction is blended; the log2
    // stretches blend apart with the vertical midpoint curvature.
    const float row_t = clamp(1.0 - in.pos.y, 0.0, 1.0);
    const float4 top = tileProps.ground_frames[0] + (tileProps.ground_frames[1] - tileProps.ground_frames[0]) * in.pos.x;
    const float4 bottom = tileProps.ground_frames[2] + (tileProps.ground_frames[3] - tileProps.ground_frames[2]) * in.pos.x;
    const float4 frame = top + (bottom - top) * row_t;
    const float2 north = length(frame.xy) > 1e-6 ? normalize(frame.xy) : float2(0.0, -1.0);
    const float2 east = float2(-north.y, north.x);
    const float2 stretch = exp2(frame.zw + tileProps.scale_curve * (4.0 * row_t * (1.0 - row_t)));
    // South as -north, not the slope north negated: flat ground's slope
    // stays +0, whose aspect is the same on every GPU.

    // The derivative is scaled back from [0, 1] texture range to world-space slope
    // Texture range [0, 1] corresponds to slope range [-4, 4]
    float2 grid_slope = (pixel.rg - 128.0 / 255.0) * 8.0;
    float2 deriv = float2(dot(grid_slope, east) * stretch.x, dot(grid_slope, -north) * stretch.y);
    // A cap to a pole has no DEM of its own, so it shades as flat ground.
    if (in.cap > 0.0) {
        deriv = float2(0.0);
    }

#if defined(PROJECTION_GLOBE)
    const float ndotl = mln_globe_ndotl(in.globe_normal, paintParams);
#else
    const float ndotl = paintParams.light_ambient.w;
#endif
    return half4(mln_fog_at(mln_light(float4(hillshade_color(deriv, props)), ndotl, props.lighting_mix, paintParams), in.position.w, in.position.xy, paintParams));
}
"
    ),
    fast_math: true,
});

pub(crate) const TERRAIN_HILLSHADE: MslSource = mln_gfx::minify_msl_source!(
    mln_engine::shaders::terrain::msl::surface!(
        r"
    float3 stretch_cap;
    float4 neighbors;
",
        r"
    device const HillshadeTilePropsUBO& light = lightVector[uboIndex];
    const float2 top = light.ground_frames[0].zw + (light.ground_frames[1].zw - light.ground_frames[0].zw) * tile_pos.x;
    const float2 bottom = light.ground_frames[2].zw + (light.ground_frames[3].zw - light.ground_frames[2].zw) * tile_pos.x;
    const float2 log_stretch = top + (bottom - top) * tile_pos.y;
    const float2 stretch = exp2(log_stretch + light.scale_curve * (4.0 * tile_pos.y * (1.0 - tile_pos.y)));
    const float cap = pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y ? 1.0 : 0.0;
    out.stretch_cap = float3(stretch, cap);
    out.neighbors = float4(
        tile_pos * light.below_coords.x + light.below_coords.yz,
        tile_pos * light.above_coords.x + light.above_coords.yz
    );
",
        hillshade_shading!(specialize_standard),
        r"
    const float4 color = drape.sample(drape_sampler, in.drape_pos);
    float4 below = float4(0.0);
    if (props.has_below != 0) {
        below = drape_below.sample(drape_below_sampler, in.neighbors.xy);
    }
    float4 above = float4(0.0);
    if (props.has_above != 0) {
        above = drape_above.sample(drape_above_sampler, in.neighbors.zw);
    }
    float4 shaded = color;
    const float coverage = color.b;
    if (props.num_lights != 0 && coverage != 0.0) {
        const float2 grid_slope = color.rg * (8.0 / coverage) - 4112.0 / 1023.0;
        const float2 deriv = in.stretch_cap.z > 0.0 ? float2(0.0) : grid_slope * in.stretch_cap.xy;
        shaded = float4(hillshade_color(deriv, props)) * coverage;
    }
    if (props.has_below != 0) {
        shaded = shaded + below * (1.0 - shaded.a);
    }
    if (props.has_above != 0) {
        shaded = above + shaded * (1.0 - above.a);
    }
"
    )
);
