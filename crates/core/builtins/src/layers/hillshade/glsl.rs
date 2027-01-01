//! The GLSL (for Vulkan, OpenGL, and OpenGL ES) of the hillshades'
//! programs.

use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSection, GlslSource};

const HILLSHADE_COMMON: GlslSection = mln_gfx::glsl_section!(
    r"
#define STANDARD 0
#define COMBINED 1
#define IGOR 2
#define MULTIDIRECTIONAL 3
#define BASIC 4

// Minimax degree-3 approximation of `(0.5 - asin(ax) / PI)` for `ax in [0, 1]`
// (max error < 1.5e-5, exact at 0 and 1). Defined as a macro so callers keep
// their own precision (`mediump` in `aspect_shade`, `highp` on the curved slope path).
#define HALF_MINUS_ASIN_OVER_PI(ax) (sqrt(1.0 - (ax)) * (((-0.006888639 * (ax) + 0.024822189) * (ax) - 0.067895900) * (ax) + 0.5))

// Evaluates `abs(mod((aspect + az + PI) / PI + 0.5, 2.0) - 1.0)` =
// `0.5 + asin(sin(aspect + az)) / PI` for a non-zero slope vector `v` and
// `inv_len = inversesqrt(dot(v, v))`.
float aspect_shade(highp vec2 v, highp float inv_len) {
    float sin_phi = clamp(dot(v, props.azimuth_dir) * inv_len, -1.0, 1.0);
    float ax = abs(sin_phi);
    float t = HALF_MINUS_ASIN_OVER_PI(ax);
    return sin_phi < 0.0 ? t : 1.0 - t;
}

// MapLibre's legacy hillshade algorithm (Method 0: STANDARD), which scales
// the slope exponentially by `props.curve_rate` and `props.curve_scale`.
vec4 standard_hillshade(vec2 deriv) {
    highp vec2 s = deriv * 0.625;
    highp float s2 = dot(s, s);
    if (!(s2 > 0.0)) {
        return vec4(0.0);
    }
    highp float inv_s = inversesqrt(s2);
    highp float s_len = s2 * inv_s;

    highp float c0 = inversesqrt(1.0 + s2);
    highp float s0 = s_len * c0;
    float cos_slope = c0;
    float sin_slope = s0;
    // Uniform branch: at default exaggeration (0.5), curve_rate is 0 and
    // cos/sin(atan(s_len)) are already exact above without exp2, cos, or sin.
    if (props.curve_rate != 0.0) {
        // `exp2(...) - 1` cancels for a slope or a rate near 0, which `mediump`,
        // a 16-bit float on most phone GPUs, would round to 0.
        highp float s0_clamped = min(s0, 1.0);
        highp float slope = PI * (0.5 - HALF_MINUS_ASIN_OVER_PI(s0_clamped));
        highp float scaled_slope = (exp2(props.curve_rate * slope) - 1.0) * props.curve_scale;
        cos_slope = cos(scaled_slope);
        sin_slope = sin(scaled_slope);
    }

    float shade = aspect_shade(s, inv_s);
    float intensity = props.standard_intensity;
    vec4 shade_color = mix(props.shadows[0], props.highlights[0], shade) * (sin_slope * intensity);
    float accent_weight = (1.0 - cos_slope) * intensity * (1.0 - shade_color.a);
    return props.accent * accent_weight + shade_color;
}
"
);

const HILLSHADE_ALL_METHODS: GlslSection = mln_gfx::glsl_section!(
    r"
// Basic directional hillshade (Method 4: BASIC)
vec4 basic_hillshade(vec2 deriv) {
    deriv = deriv * props.exaggeration * 2.0;
    vec4 light = props.light_dirs[0];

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

vec4 multidirectional_light(vec2 deriv, float denom, vec4 light, vec4 highlight, vec4 shadow) {
    // Calculate the cosine of the angle between the light vector and the surface normal
    float cang = (light.z - dot(deriv, light.xy)) / denom;
    float shade = clamp(cang, 0.0, 1.0);
    float t = 2.0 * shade - 1.0;
    return highlight * max(t, 0.0) + shadow * max(-t, 0.0);
}

// Multidirectional hillshade (Method 3: MULTIDIRECTIONAL)
vec4 multidirectional_hillshade(vec2 deriv) {
    deriv = deriv * props.exaggeration * 2.0;
    float denom = sqrt(1.0 + dot(deriv, deriv));
    int count = min(props.num_lights, 4);
    if (count <= 0) {
        return vec4(0.0);
    }

    // Unroll the up to 4 lights with constant UBO indices: Adreno 830's
    // Vulkan compiler miscompiles dynamically indexed UBO array loads inside
    // a loop bounded by a uniform count, corrupting 16x8 waves.
    vec4 total_color = multidirectional_light(deriv, denom, props.light_dirs[0], props.highlights[0], props.shadows[0]);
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
vec4 combined_hillshade(vec2 deriv) {
    // Only supports one light source (index 0)
    deriv = deriv * props.exaggeration * 2.0;
    vec4 light = props.light_dirs[0];

    // Calculate the angle between the light vector and the surface normal
    float cang = acos(clamp((light.z - dot(deriv, light.xy)) / sqrt(1.0 + dot(deriv, deriv)), -1.0, 1.0));

    cang = clamp(cang, 0.0, PI / 2.0);

    // Calculate shade and highlight components from angle and slope magnitude
    float shade = cang * atan(length(deriv)) * 4.0 / PI / PI;
    float highlight = (PI / 2.0 - cang) * atan(length(deriv)) * 4.0 / PI / PI;

    return props.shadows[0] * shade + props.highlights[0] * highlight;
}

// Igor's shadow/highlight method (Method 2: IGOR)
vec4 igor_hillshade(vec2 deriv) {
    // Only supports one light source (index 0)
    highp vec2 scaled_deriv = deriv * (props.exaggeration * 2.0);
    highp float s2 = dot(scaled_deriv, scaled_deriv);
    if (!(s2 > 0.0)) {
        return vec4(0.0);
    }
    highp float inv_s = inversesqrt(s2);

    // Slope strength is magnitude of slope vector, normalized to [0, 1]
    float slope_strength = atan(s2 * inv_s) * (2.0 / PI);

    // Aspect strength is difference between aspect and light azimuth, normalized to [0, 1]
    float aspect_strength = 1.0 - aspect_shade(scaled_deriv, inv_s);

    float shadow_strength = slope_strength * aspect_strength;
    float highlight_strength = slope_strength * (1.0 - aspect_strength);

    return props.shadows[0] * shadow_strength + props.highlights[0] * highlight_strength;
}

// Returns the color of the slope `deriv`, shaded by `props`.
vec4 hillshade_color(vec2 deriv) {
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
);

/// The DEM, which GL ES samples at `highp`.
const HILLSHADE_PREPARE_DECLARATIONS: GlslEsDeclarations =
    GlslEsDeclarations { highp_samplers: &["image"], ..GlslEsDeclarations::DEFAULT };

pub(crate) const HILLSHADE: GlslSource = GlslSource {
    vertex: &[mln_gfx::glsl_section!(
        r"

MLN_LOC(0) out highp vec2 v_pos;
// Past 0 on a cap to a pole, whose vertex at the pole has 1.
MLN_LOC(1) out float v_cap;
#ifdef PROJECTION_GLOBE
MLN_LOC(2) out highp vec3 v_globe_normal;
#endif

void main() {
    gl_Position = projectTile(vec2(a_pos), vec2(a_pos));
#ifdef PROJECTION_GLOBE
    v_globe_normal = globeSurfaceNormal(vec2(a_pos), vec2(a_pos));
#endif

    v_pos = vec2(a_texture_pos) / 8192.0;
#ifndef MLN_GL
    v_pos.y = 1.0 - v_pos.y;
#endif
    v_cap = float(a_pos.y) < GLOBE_POLE_NORTH_Y || float(a_pos.y) > GLOBE_POLE_SOUTH_Y ? 1.0 : 0.0;
}
"
    )],
    fragment: &[
        mln_gfx::glsl_section!(
            r"

MLN_LOC(0) in highp vec2 v_pos;
MLN_LOC(1) in float v_cap;
#ifdef PROJECTION_GLOBE
MLN_LOC(2) in highp vec3 v_globe_normal;
#endif

"
        ),
        HILLSHADE_COMMON,
        HILLSHADE_ALL_METHODS,
        mln_gfx::glsl_section!(
            r"
void main() {
    highp vec2 dim = vec2(textureSize(u_image, 0));
    highp vec2 sample_pos = (v_pos * (dim - 2.0) + 1.0) / dim;
    vec4 pixel = texture(u_image, sample_pos);
    // Without lights, the slopes as they were prepared, which the terrain's
    // surface shades, with flat ground moved to 514/1023, which the 10 bits
    // of its drape hold exactly, so that it still reads back as no slope.
    // Blue holds the coverage, since alpha's 2 bits round that of the drape's
    // mips.
    if (props.num_lights == 0) {
        pixel.rg += 514.0 / 1023.0 - 128.0 / 255.0;
        pixel.b = pixel.a;
        fragColor = mln_fog(pixel, gl_FragCoord.w);
        return;
    }

#ifdef MLN_GL
    float row_t = clamp(v_pos.y, 0.0, 1.0);
#else
    float row_t = clamp(1.0 - v_pos.y, 0.0, 1.0);
#endif
    // The ground's frame, blended across the tile from its corners, turns
    // and scales the slopes into the ground's, facing east and south.
    // Blended as a + (b - a) t, which keeps a constant frame exact. North
    // turns around a pole, so only its direction is blended; the log2
    // stretches blend apart with the vertical midpoint curvature.
    highp vec4 frame0 = MLN_tilePropsVector_ground_frames(0);
    highp vec4 frame1 = MLN_tilePropsVector_ground_frames(1);
    highp vec4 frame2 = MLN_tilePropsVector_ground_frames(2);
    highp vec4 frame3 = MLN_tilePropsVector_ground_frames(3);
    highp vec4 top = frame0 + (frame1 - frame0) * v_pos.x;
    highp vec4 bottom = frame2 + (frame3 - frame2) * v_pos.x;
    highp vec4 frame = top + (bottom - top) * row_t;
    highp vec2 north = length(frame.xy) > 1e-6 ? normalize(frame.xy) : vec2(0.0, -1.0);
    vec2 east = vec2(-north.y, north.x);
    vec2 stretch = exp2(frame.zw + MLN_tilePropsVector_scale_curve * (4.0 * row_t * (1.0 - row_t)));
    // South as -north, not the slope north negated: flat ground's slope
    // stays +0, whose aspect is the same on every GPU.

    // The derivative is scaled back from [0, 1] texture range to world-space slope
    // Texture range [0, 1] corresponds to slope range [-4, 4]
    vec2 grid_slope = (pixel.rg - 128.0 / 255.0) * 8.0;
    vec2 deriv = vec2(dot(grid_slope, east) * stretch.x, dot(grid_slope, -north) * stretch.y);
    // A cap to a pole has no DEM of its own, so it shades as flat ground.
    if (v_cap > 0.0) {
        deriv = vec2(0.0);
    }

#ifdef PROJECTION_GLOBE
    highp float ndotl = mln_globe_ndotl(v_globe_normal);
#else
    highp float ndotl = paintParams.light_ambient.w;
#endif
    fragColor = mln_fog(mln_light(hillshade_color(deriv), ndotl, props.lighting_mix), gl_FragCoord.w);
}
"
        ),
    ],
};

pub(crate) const HILLSHADE_ES: GlslEsSource = HILLSHADE.es(&GlslEsDeclarations::DEFAULT);

pub(crate) const HILLSHADE_PREPARE: GlslSource = GlslSource {
    vertex: &[mln_gfx::glsl_section!(
        r"

MLN_LOC(0) out vec2 v_pos;

void main() {
    gl_Position = drawable.matrix * vec4(vec2(a_pos), 0.0, 1.0);

    highp vec2 epsilon = vec2(1.0) / tileProps.dimension;
    float scale = (tileProps.dimension.x - 2.0) / tileProps.dimension.x;
    v_pos = vec2(a_texture_pos) / 8192.0 * scale + epsilon;
}
"
    )],
    fragment: &[mln_gfx::glsl_section!(
        r"#ifdef GL_ES
precision highp float;
#endif

MLN_LOC(0) in vec2 v_pos;

// The height in meters of the DEM at `coord`, by the rule of
// `mln_engine::tile::dem`. The channels aren't rounded: the decode is linear in
// them, so where a linear sampler interpolates them, it interpolates the
// heights.
float getElevation(vec2 coord) {
    vec3 rgb = texture(u_image, coord).rgb * 255.0;
    vec4 unpack = tileProps.unpack;
    return (rgb.r * unpack.x + rgb.g * unpack.y + rgb.b * unpack.z + unpack.w) * tileProps.unpack_scale;
}

void main() {
    vec2 epsilon = 1.0 / tileProps.dimension;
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

    float a = getElevation(v_pos + vec2(-epsilon.x, -epsilon.y));
    float b = getElevation(v_pos + vec2(0.0, -epsilon.y));
    float c = getElevation(v_pos + vec2(epsilon.x, -epsilon.y));
    float d = getElevation(v_pos + vec2(-epsilon.x, 0.0));
  //float e = getElevation(v_pos);
    float f = getElevation(v_pos + vec2(epsilon.x, 0.0));
    float g = getElevation(v_pos + vec2(-epsilon.x, epsilon.y));
    float h = getElevation(v_pos + vec2(0.0, epsilon.y));
    float i = getElevation(v_pos + vec2(epsilon.x, epsilon.y));

    // Convert the raw pixel-space derivative (slope) into world-space slope:
    // divide it by 8 times the meters a DEM pixel spans, the zoom 0 world's
    // width over the pixels across the zoom's tiles, which is
    // pow(2.0, 3.0 + log2_world_width - zoom) / tileSize.
    // The exaggeration factor is applied to scale the effect at lower zooms.
    float exaggerationFactor = tileProps.zoom < 2.0 ? 0.4 : tileProps.zoom < 4.5 ? 0.35 : 0.3;
    float exaggeration = tileProps.zoom < 15.0 ? (tileProps.zoom - 15.0) * exaggerationFactor : 0.0;

    vec2 deriv = vec2(
        (c + f + f + i) - (a + d + d + g),
        (g + h + h + i) - (a + b + b + c)
    ) * tileSize / pow(2.0, exaggeration + (3.0 + tileProps.log2_world_width - tileProps.zoom));

    // Encode the derivative into the color channels (r and g)
    // The derivative is scaled from world-space slope to the range [0, 1] for texture storage.
    // The maximum possible world-space derivative is assumed to be 4 (hence division by 8.0).
    // Flat ground is stored as 128/255, which 8 bits hold exactly, so that it
    // reads back as no slope at all.
    fragColor = clamp(vec4(
        deriv.x / 8.0 + 128.0 / 255.0,
        deriv.y / 8.0 + 128.0 / 255.0,
        1.0,
        1.0), 0.0, 1.0);
}
"
    )],
};

pub(crate) const HILLSHADE_PREPARE_ES: GlslEsSource = HILLSHADE_PREPARE.es(&HILLSHADE_PREPARE_DECLARATIONS);

pub(crate) const TERRAIN_HILLSHADE: GlslSource = mln_engine::shaders::terrain::glsl::surface!(
    r"
MLN_LOC(3) out highp vec3 v_stretch_cap;
MLN_LOC(4) out highp vec4 v_neighbors;
",
    r"
    highp vec2 f0 = MLN_lightVector_ground_frames(0).zw;
    highp vec2 f1 = MLN_lightVector_ground_frames(1).zw;
    highp vec2 f2 = MLN_lightVector_ground_frames(2).zw;
    highp vec2 f3 = MLN_lightVector_ground_frames(3).zw;
    highp vec2 top = f0 + (f1 - f0) * tile_pos.x;
    highp vec2 bottom = f2 + (f3 - f2) * tile_pos.x;
    highp vec2 log_stretch = top + (bottom - top) * tile_pos.y;
    highp vec2 stretch = exp2(log_stretch + MLN_lightVector_scale_curve * (4.0 * tile_pos.y * (1.0 - tile_pos.y)));
    float cap = pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y ? 1.0 : 0.0;
    v_stretch_cap = vec3(stretch, cap);
    highp vec4 below_coords = MLN_lightVector_below_coords;
    highp vec4 above_coords = MLN_lightVector_above_coords;
    highp vec2 below_pos = tile_pos * below_coords.x + below_coords.yz;
    highp vec2 above_pos = tile_pos * above_coords.x + above_coords.yz;
#ifdef MLN_GL
    below_pos.y = 1.0 - below_pos.y;
    above_pos.y = 1.0 - above_pos.y;
#endif
    v_neighbors = vec4(below_pos, above_pos);
",
    r"
MLN_LOC(3) in highp vec3 v_stretch_cap;
MLN_LOC(4) in highp vec4 v_neighbors;
",
    [
        HILLSHADE_COMMON,
        mln_gfx::glsl_section!(
            r"
#ifdef HILLSHADE_STANDARD
vec4 hillshade_color(vec2 deriv) {
    return standard_hillshade(deriv);
}
#else
"
        ),
        HILLSHADE_ALL_METHODS,
        mln_gfx::glsl_section!(
            r"
#endif
"
        ),
    ],
    r"
    vec4 color = texture(u_drape, v_drape_pos);
    vec4 below = vec4(0.0);
    if (props.has_below != 0) {
        below = texture(u_drape_below, v_neighbors.xy);
    }
    vec4 above = vec4(0.0);
    if (props.has_above != 0) {
        above = texture(u_drape_above, v_neighbors.zw);
    }
    vec4 shaded = color;
    float coverage = color.b;
    if (props.num_lights != 0 && coverage != 0.0) {
        vec2 grid_slope = color.rg * (8.0 / coverage) - 4112.0 / 1023.0;
        vec2 deriv = v_stretch_cap.z > 0.0 ? vec2(0.0) : grid_slope * v_stretch_cap.xy;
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

/// The DEM and the slopes of the drape, whose 10 bits `lowp` may round, which
/// GL ES samples at `highp`.
const TERRAIN_HILLSHADE_DECLARATIONS: GlslEsDeclarations = GlslEsDeclarations {
    highp_samplers: &["ground_dem", "drape"],
    ..mln_engine::shaders::terrain::glsl::TERRAIN_DECLARATIONS
};

pub(crate) const TERRAIN_HILLSHADE_ES: GlslEsSource = TERRAIN_HILLSHADE.es(&TERRAIN_HILLSHADE_DECLARATIONS);
