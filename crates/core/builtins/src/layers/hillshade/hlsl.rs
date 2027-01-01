use mln_gfx::shaders::source::HlslSource;

macro_rules! hillshade_common {
    () => {
        r"
#define STANDARD 0
#define COMBINED 1
#define IGOR 2
#define MULTIDIRECTIONAL 3
#define BASIC 4

// Minimax degree-3 approximation of `(0.5 - asin(ax) / PI)` for `ax in [0, 1]`
// (max error < 1.5e-5, exact at 0 and 1).
float half_minus_asin_over_pi(float ax) {
    float p = ((-0.006888639 * ax + 0.024822189) * ax - 0.067895900) * ax + 0.5;
    return sqrt(1.0 - ax) * p;
}

// Evaluates `abs(modulo((aspect + az + PI) / PI + 0.5, 2.0) - 1.0)` =
// `0.5 + asin(sin(aspect + az)) / PI` for a non-zero slope vector `v` and
// `inv_len = rsqrt(dot(v, v))`.
float aspect_shade(float2 v, float inv_len) {
    float sin_phi = clamp(dot(v, props.azimuth_dir) * inv_len, -1.0, 1.0);
    float t = half_minus_asin_over_pi(abs(sin_phi));
    return sin_phi < 0.0 ? t : 1.0 - t;
}

// MapLibre's legacy hillshade algorithm (Method 0: STANDARD), which scales
// the slope exponentially by `props.curve_rate` and `props.curve_scale`.
float4 standard_hillshade(float2 deriv) {
    float2 s = deriv * 0.625;
    float s2 = dot(s, s);
    if (!(s2 > 0.0)) {
        return (float4)0.0;
    }
    float inv_s = rsqrt(s2);
    float s_len = s2 * inv_s;

    float cos_slope = rsqrt(1.0 + s2);
    float sin_slope = s_len * cos_slope;
    // Uniform branch: at default exaggeration (0.5), curve_rate is 0 and
    // cos/sin(atan(s_len)) are already exact above without exp2, cos, or sin.
    if (props.curve_rate != 0.0) {
        float slope = PI * (0.5 - half_minus_asin_over_pi(min(sin_slope, 1.0)));
        float scaled_slope = (exp2(props.curve_rate * slope) - 1.0) * props.curve_scale;
        cos_slope = cos(scaled_slope);
        sin_slope = sin(scaled_slope);
    }

    float shade = aspect_shade(s, inv_s);
    float intensity = props.standard_intensity;
    float4 shade_color = lerp(props.shadows[0], props.highlights[0], shade) * (sin_slope * intensity);
    float accent_weight = (1.0 - cos_slope) * intensity * (1.0 - shade_color.a);
    return props.accent * accent_weight + shade_color;
}
"
    };
}

macro_rules! hillshade_all_methods {
    () => {
        r"
// Basic directional hillshade (Method 4: BASIC)
float4 basic_hillshade(float2 deriv) {
    deriv = deriv * props.exaggeration * 2.0;
    float4 light = props.light_dirs[0];

    // Calculate the cosine of the angle between the light vector and the surface normal
    float cang = (light.z - dot(deriv, light.xy)) / sqrt(1.0 + dot(deriv, deriv));
    float shade = clamp(cang, 0.0, 1.0);

    // Blend shadow and highlight based on intensity
    if (shade > 0.5) {
        return props.highlights[0] * (2.0 * shade - 1.0);
    } else {
        return props.shadows[0] * (1.0 - 2.0 * shade);
    }
}

float4 multidirectional_light(float2 deriv, float denom, float4 light, float4 highlight, float4 shadow) {
    float cang = (light.z - dot(deriv, light.xy)) / denom;
    float shade = clamp(cang, 0.0, 1.0);
    float t = 2.0 * shade - 1.0;
    return highlight * max(t, 0.0) + shadow * max(-t, 0.0);
}

// Multidirectional hillshade (Method 3: MULTIDIRECTIONAL)
float4 multidirectional_hillshade(float2 deriv) {
    deriv = deriv * props.exaggeration * 2.0;
    float denom = sqrt(1.0 + dot(deriv, deriv));
    int count = min(props.num_lights, 4);
    if (count <= 0) {
        return float4(0.0, 0.0, 0.0, 0.0);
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

    return total_color / float(count);
}

// Combined shadow and highlight method (Method 1: COMBINED)
float4 combined_hillshade(float2 deriv) {
    // Only supports one light source (index 0)
    deriv = deriv * props.exaggeration * 2.0;
    float4 light = props.light_dirs[0];

    // Calculate the angle between the light vector and the surface normal
    float cang = acos(clamp((light.z - dot(deriv, light.xy)) / sqrt(1.0 + dot(deriv, deriv)), -1.0, 1.0));

    cang = clamp(cang, 0.0, PI / 2.0);

    // Calculate shade and highlight components from angle and slope magnitude
    float shade = cang * atan(length(deriv)) * 4.0 / PI / PI;
    float highlight = (PI / 2.0 - cang) * atan(length(deriv)) * 4.0 / PI / PI;

    return props.shadows[0] * shade + props.highlights[0] * highlight;
}

// Igor's shadow/highlight method (Method 2: IGOR)
float4 igor_hillshade(float2 deriv) {
    // Only supports one light source (index 0)
    float2 scaled_deriv = deriv * (props.exaggeration * 2.0);
    float s2 = dot(scaled_deriv, scaled_deriv);
    if (!(s2 > 0.0)) {
        return (float4)0.0;
    }
    float inv_s = rsqrt(s2);

    // Slope strength is magnitude of slope vector, normalized to [0, 1]
    float slope_strength = atan(s2 * inv_s) * (2.0 / PI);

    // Aspect strength is difference between aspect and light azimuth, normalized to [0, 1]
    float aspect_strength = 1.0 - aspect_shade(scaled_deriv, inv_s);

    float shadow_strength = slope_strength * aspect_strength;
    float highlight_strength = slope_strength * (1.0 - aspect_strength);

    return props.shadows[0] * shadow_strength + props.highlights[0] * highlight_strength;
}

// Returns the color of the slope `deriv`, shaded by `props`.
float4 hillshade_color(float2 deriv) {
    if (props.method == STANDARD) {
        return standard_hillshade(deriv);
    } else if (props.method == COMBINED) {
        return combined_hillshade(deriv);
    } else if (props.method == IGOR) {
        return igor_hillshade(deriv);
    } else if (props.method == MULTIDIRECTIONAL) {
        return multidirectional_hillshade(deriv);
    } else if (props.method == BASIC) {
        return basic_hillshade(deriv);
    } else {
        return standard_hillshade(deriv);
    }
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
#ifdef HILLSHADE_STANDARD
float4 hillshade_color(float2 deriv) {
    return standard_hillshade(deriv);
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

pub(crate) const HILLSHADE: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float2 pos : TEXCOORD0;
    float cap : TEXCOORD1;
#ifdef PROJECTION_GLOBE
    float3 globe_normal : TEXCOORD2;
#endif
};
"
    ),
    vertex: &[mln_gfx::minify_hlsl!(
        r"
// Past 0 on a cap to a pole, whose vertex at the pole has 1.

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;

    output.position = projectTile(float2(input.a_pos), float2(input.a_pos));
#ifdef PROJECTION_GLOBE
    output.globe_normal = globeSurfaceNormal(float2(input.a_pos), float2(input.a_pos));
#endif

    output.pos = float2(input.a_texture_pos) / 8192.0;
    output.pos.y = 1.0 - output.pos.y;
    output.cap = float(input.a_pos.y) < GLOBE_POLE_NORTH_Y || float(input.a_pos.y) > GLOBE_POLE_SOUTH_Y ? 1.0 : 0.0;
    return output;
}
"
    )],
    fragment: &[
        mln_gfx::minify_hlsl!(hillshade_shading!()),
        mln_gfx::minify_hlsl!(
            r"
float4 main(Varyings input) : SV_Target {
    float2 dim = float2(texture_size(image_texture));
    float2 sample_pos = (input.pos * (dim - 2.0) + 1.0) / dim;
    float4 pixel = image_texture.Sample(image_sampler, sample_pos);
    // Without lights, the slopes as they were prepared, which the terrain's
    // surface shades, with flat ground moved to 514/1023, which the 10 bits
    // of its drape hold exactly, so that it still reads back as no slope.
    // Blue holds the coverage, since alpha's 2 bits round that of the drape's
    // mips.
    if (props.num_lights == 0) {
        pixel.rg += 514.0 / 1023.0 - 128.0 / 255.0;
        pixel.b = pixel.a;
        return mln_fog(pixel, input.position);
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

    float4 shaded = hillshade_color(deriv);
#ifdef PROJECTION_GLOBE
    float ndotl = mln_globe_ndotl(input.globe_normal);
#else
    float ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog(mln_light(shaded, ndotl, props.lighting_mix), input.position);
}
"
        ),
    ],
};

pub(crate) const HILLSHADE_PREPARE: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float2 pos : TEXCOORD0;
};
"
    ),
    vertex: &[mln_gfx::minify_hlsl!(
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.position = mul(drawable.matrix, float4(float2(input.a_pos), 0.0, 1.0));

    float2 epsilon = (float2)1.0 / tileProps.dimension;
    float scale = (tileProps.dimension.x - 2.0) / tileProps.dimension.x;
    output.pos = float2(input.a_texture_pos) / 8192.0 * scale + epsilon;
    return output;
}
"
    )],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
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
"
    )],
};

pub(crate) const TERRAIN_HILLSHADE: HlslSource = mln_engine::shaders::terrain::hlsl::surface!(
    r"
    float3 stretch_cap : TEXCOORD3;
    float4 neighbors : TEXCOORD4;
",
    r"
    float2 f0 = lightVector[ubo_index].ground_frames[0].zw;
    float2 f1 = lightVector[ubo_index].ground_frames[1].zw;
    float2 f2 = lightVector[ubo_index].ground_frames[2].zw;
    float2 f3 = lightVector[ubo_index].ground_frames[3].zw;
    float2 top = f0 + (f1 - f0) * tile_pos.x;
    float2 bottom = f2 + (f3 - f2) * tile_pos.x;
    float2 log_stretch = top + (bottom - top) * tile_pos.y;
    float2 stretch = exp2(log_stretch + lightVector[ubo_index].scale_curve * (4.0 * tile_pos.y * (1.0 - tile_pos.y)));
    float cap = pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y ? 1.0 : 0.0;
    output.stretch_cap = float3(stretch, cap);
    float4 below_coords = lightVector[ubo_index].below_coords;
    float4 above_coords = lightVector[ubo_index].above_coords;
    output.neighbors = float4(
        tile_pos * below_coords.x + below_coords.yz,
        tile_pos * above_coords.x + above_coords.yz
    );
",
    hillshade_shading!(specialize_standard),
    r"
    float4 color = drape_texture.Sample(drape_sampler, input.drape_pos);
    float4 below = (float4)0.0;
    if (props.has_below != 0) {
        below = drape_below_texture.Sample(drape_below_sampler, input.neighbors.xy);
    }
    float4 above = (float4)0.0;
    if (props.has_above != 0) {
        above = drape_above_texture.Sample(drape_above_sampler, input.neighbors.zw);
    }
    float4 shaded = color;
    float coverage = color.b;
    if (props.num_lights != 0 && coverage != 0.0) {
        float2 grid_slope = color.rg * (8.0 / coverage) - 4112.0 / 1023.0;
        float2 deriv = input.stretch_cap.z > 0.0 ? (float2)0.0 : grid_slope * input.stretch_cap.xy;
        shaded = hillshade_color(deriv) * coverage;
    }
    if (props.has_below != 0) {
        shaded = shaded + below * (1.0 - shaded.a);
    }
    if (props.has_above != 0) {
        shaded = above + shaded * (1.0 - above.a);
    }
"
);
