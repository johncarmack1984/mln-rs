//! The WGSL of the hillshades' programs.

use mln_gfx::shaders::source::WgslSource;

macro_rules! hillshade_common {
    () => {
        r"
const STANDARD: i32 = 0;
const COMBINED: i32 = 1;
const IGOR: i32 = 2;
const MULTIDIRECTIONAL: i32 = 3;
const BASIC: i32 = 4;

// Minimax degree-3 approximation of `(0.5 - asin(ax) / PI)` for `ax in [0, 1]`
// (max error < 1.5e-5, exact at 0 and 1).
fn half_minus_asin_over_pi(ax: f32) -> f32 {
    let p = ((-0.006888639 * ax + 0.024822189) * ax - 0.067895900) * ax + 0.5;
    return sqrt(1.0 - ax) * p;
}

// Evaluates `abs(glMod((aspect + az + PI) / PI + 0.5, 2.0) - 1.0)` =
// `0.5 + asin(sin(aspect + az)) / PI` for a non-zero slope vector `v` and
// `inv_len = inverseSqrt(dot(v, v))`.
fn aspect_shade(v: vec2<f32>, inv_len: f32) -> f32 {
    let sin_phi = clamp(dot(v, props.azimuth_dir) * inv_len, -1.0, 1.0);
    let t = half_minus_asin_over_pi(abs(sin_phi));
    return select(1.0 - t, t, sin_phi < 0.0);
}

fn standard_hillshade(deriv: vec2<f32>) -> vec4<f32> {
    let s = deriv * 0.625;
    let s2 = dot(s, s);
    if (!(s2 > 0.0)) {
        return vec4<f32>(0.0);
    }
    let inv_s = inverseSqrt(s2);
    let s_len = s2 * inv_s;

    var cos_slope = inverseSqrt(1.0 + s2);
    var sin_slope = s_len * cos_slope;
    // Uniform branch: at default exaggeration (0.5), curve_rate is 0 and
    // cos/sin(atan(s_len)) are already exact above without exp2, cos, or sin.
    if (props.curve_rate != 0.0) {
        let slope = PI * (0.5 - half_minus_asin_over_pi(min(sin_slope, 1.0)));
        let scaled_slope = (exp2(props.curve_rate * slope) - 1.0) * props.curve_scale;
        cos_slope = cos(scaled_slope);
        sin_slope = sin(scaled_slope);
    }

    let shade = aspect_shade(s, inv_s);
    let intensity = props.standard_intensity;
    let shade_color = mix(props.shadows[0], props.highlights[0], shade) * (sin_slope * intensity);
    let accent_weight = (1.0 - cos_slope) * intensity * (1.0 - shade_color.a);
    return props.accent * accent_weight + shade_color;
}
"
    };
}

macro_rules! hillshade_all_methods {
    () => {
        r"
fn basic_hillshade(deriv: vec2<f32>) -> vec4<f32> {
    let scaled_deriv = deriv * props.exaggeration * 2.0;
    let light = props.light_dirs[0];

    let cang = (light.z - dot(scaled_deriv, light.xy)) / sqrt(1.0 + dot(scaled_deriv, scaled_deriv));
    let shade = clamp(cang, 0.0, 1.0);

    return select(props.shadows[0] * (1.0 - 2.0 * shade),
                  props.highlights[0] * (2.0 * shade - 1.0),
                  shade > 0.5);
}

fn multidirectional_light(deriv: vec2<f32>, denom: f32, light: vec4<f32>, highlight: vec4<f32>, shadow: vec4<f32>) -> vec4<f32> {
    let cang = (light.z - dot(deriv, light.xy)) / denom;
    let shade = clamp(cang, 0.0, 1.0);
    let t = 2.0 * shade - 1.0;
    return highlight * max(t, 0.0) + shadow * max(-t, 0.0);
}

fn multidirectional_hillshade(deriv: vec2<f32>) -> vec4<f32> {
    let scaled_deriv = deriv * props.exaggeration * 2.0;
    let denom = sqrt(1.0 + dot(scaled_deriv, scaled_deriv));
    let count = min(props.num_lights, 4);
    if (count <= 0) {
        return vec4<f32>(0.0);
    }

    // Unroll the up to 4 lights with constant UBO indices so mobile Vulkan
    // compilers (Adreno 830) do not miscompile dynamically indexed UBO loads.
    var total_color = multidirectional_light(scaled_deriv, denom, props.light_dirs[0], props.highlights[0], props.shadows[0]);
    if (count > 1) {
        total_color = total_color + multidirectional_light(scaled_deriv, denom, props.light_dirs[1], props.highlights[1], props.shadows[1]);
    }
    if (count > 2) {
        total_color = total_color + multidirectional_light(scaled_deriv, denom, props.light_dirs[2], props.highlights[2], props.shadows[2]);
    }
    if (count > 3) {
        total_color = total_color + multidirectional_light(scaled_deriv, denom, props.light_dirs[3], props.highlights[3], props.shadows[3]);
    }

    return total_color / f32(count);
}

fn combined_hillshade(deriv: vec2<f32>) -> vec4<f32> {
    let scaled_deriv = deriv * props.exaggeration * 2.0;
    let light = props.light_dirs[0];

    let cang = acos(clamp((light.z - dot(scaled_deriv, light.xy)) / sqrt(1.0 + dot(scaled_deriv, scaled_deriv)), -1.0, 1.0));
    let clamped_cang = clamp(cang, 0.0, PI / 2.0);

    let shade = clamped_cang * atan(length(scaled_deriv)) * 4.0 / PI / PI;
    let highlight = (PI / 2.0 - clamped_cang) * atan(length(scaled_deriv)) * 4.0 / PI / PI;

    return props.shadows[0] * shade + props.highlights[0] * highlight;
}

fn igor_hillshade(deriv: vec2<f32>) -> vec4<f32> {
    let scaled_deriv = deriv * (props.exaggeration * 2.0);
    let s2 = dot(scaled_deriv, scaled_deriv);
    if (!(s2 > 0.0)) {
        return vec4<f32>(0.0);
    }
    let inv_s = inverseSqrt(s2);
    let slope_strength = atan(s2 * inv_s) * (2.0 / PI);
    let aspect_strength = 1.0 - aspect_shade(scaled_deriv, inv_s);

    let shadow_strength = slope_strength * aspect_strength;
    let highlight_strength = slope_strength * (1.0 - aspect_strength);

    return props.shadows[0] * shadow_strength + props.highlights[0] * highlight_strength;
}

// The color of the slope `deriv`, shaded by `props`, the program's
// `HillshadeEvaluatedPropsUBO`.
fn hillshade_color(deriv: vec2<f32>) -> vec4<f32> {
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
fn hillshade_color(deriv: vec2<f32>) -> vec4<f32> {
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

pub(crate) const HILLSHADE_PREPARE: WgslSource = mln_gfx::minify_wgsl_source!(WgslSource {
    vertex: Some(
        r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = drawable.matrix * vec4<f32>(f32(in.pos.x), f32(in.pos.y), 0.0, 1.0);

    let epsilon = vec2<f32>(1.0, 1.0) / tileProps.dimension;
    let scale = (tileProps.dimension.x - 2.0) / tileProps.dimension.x;
    out.tex_coord = vec2<f32>(f32(in.texture_pos.x), f32(in.texture_pos.y)) / 8192.0 * scale + epsilon;
    return out;
}
",
    ),
    fragment: Some(
        r"
struct FragmentInput {
    @location(0) tex_coord: vec2<f32>,
};

// The height in meters of the DEM at `coord`, by the rule of
// `mln_engine::tile::dem`. The channels aren't rounded: the decode is linear in
// them, so where a linear sampler interpolates them, it interpolates the
// heights.
fn getElevation(coord: vec2<f32>) -> f32 {
    let rgb = textureSample(image, image_sampler, coord).rgb * 255.0;
    let unpack = tileProps.unpack;
    return (rgb.r * unpack.x + rgb.g * unpack.y + rgb.b * unpack.z + unpack.w) * tileProps.unpack_scale;
}

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    let epsilon = vec2<f32>(1.0, 1.0) / tileProps.dimension;
    let tileSize = tileProps.dimension.x - 4.0;

    let a = getElevation(in.tex_coord + vec2<f32>(-epsilon.x, -epsilon.y));
    let b = getElevation(in.tex_coord + vec2<f32>(0.0, -epsilon.y));
    let c = getElevation(in.tex_coord + vec2<f32>(epsilon.x, -epsilon.y));
    let d = getElevation(in.tex_coord + vec2<f32>(-epsilon.x, 0.0));
    let f = getElevation(in.tex_coord + vec2<f32>(epsilon.x, 0.0));
    let g = getElevation(in.tex_coord + vec2<f32>(-epsilon.x, epsilon.y));
    let h = getElevation(in.tex_coord + vec2<f32>(0.0, epsilon.y));
    let i = getElevation(in.tex_coord + vec2<f32>(epsilon.x, epsilon.y));

    var exaggerationFactor = 0.3;
    if (tileProps.zoom < 4.5) {
        exaggerationFactor = 0.35;
    }
    if (tileProps.zoom < 2.0) {
        exaggerationFactor = 0.4;
    }
    var exaggeration = 0.0;
    if (tileProps.zoom < 15.0) {
        exaggeration = (tileProps.zoom - 15.0) * exaggerationFactor;
    }

    // The slopes are divided by 8 times the meters a DEM pixel spans, the
    // zoom 0 world's width over the pixels across the zoom's tiles.
    let denom = pow(2.0, exaggeration + (3.0 + tileProps.log2_world_width - tileProps.zoom));
    let deriv = vec2<f32>((c + f + f + i) - (a + d + d + g),
                          (g + h + h + i) - (a + b + b + c)) * tileSize / denom;

    // Flat ground is stored as 128/255, which 8 bits hold exactly, so that it
    // reads back as no slope at all.
    let color = clamp(vec4<f32>(deriv.x / 8.0 + 128.0 / 255.0,
                                 deriv.y / 8.0 + 128.0 / 255.0,
                                 1.0,
                                 1.0),
                      vec4<f32>(0.0, 0.0, 0.0, 0.0),
                      vec4<f32>(1.0, 1.0, 1.0, 1.0));
    return color;
}
",
    ),
    prelude: None,
});

pub(crate) const HILLSHADE: WgslSource = mln_gfx::minify_wgsl_source!(WgslSource {
    vertex: Some(
        r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    // Past 0 on a cap to a pole, whose vertex at the pole has 1.
    @location(1) cap: f32,
#ifdef PROJECTION_GLOBE
    @location(2) globe_normal: vec3<f32>,
#endif
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let pos = vec2<f32>(f32(in.pos.x), f32(in.pos.y));
    let projection = projectionVector[globalIndex.value];
    out.position = projectTileWithPoles(pos, pos, projection);
#ifdef PROJECTION_GLOBE
    out.globe_normal = globeSurfaceNormal(pos, pos, projection);
#endif

    var tex = vec2<f32>(f32(in.texture_pos.x), f32(in.texture_pos.y)) / 8192.0;
    tex.y = 1.0 - tex.y;
    out.tex_coord = tex;
    out.cap = select(0.0, 1.0, pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y);
    return out;
}
",
    ),
    fragment: Some(concat!(
        hillshade_shading!(),
        r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) cap: f32,
#ifdef PROJECTION_GLOBE
    @location(2) globe_normal: vec3<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    let dim = vec2<f32>(textureDimensions(image));
    let sample_pos = (in.tex_coord * (dim - 2.0) + 1.0) / dim;
    let pixel = textureSample(image, image_sampler, sample_pos);
    // Without lights, the slopes as they were prepared, which the terrain's
    // surface shades, with flat ground moved to 514/1023, which the 10 bits
    // of its drape hold exactly, so that it still reads back as no slope.
    // Blue holds the coverage, since alpha's 2 bits round that of the drape's
    // mips.
    if (props.num_lights == 0) {
        let slopes = vec4<f32>(pixel.rg + vec2<f32>(514.0 / 1023.0 - 128.0 / 255.0), pixel.a, pixel.a);
        return mln_fog_at(slopes, in.position.w, in.position.xy);
    }

    // The ground's frame, blended across the tile from its corners, turns
    // and scales the slopes into the ground's, facing east and south.
    // Blended as a + (b - a) t, which keeps a constant frame exact. North
    // turns around a pole, so only its direction is blended; the log2
    // stretches blend apart with the vertical midpoint curvature.
    let idx = globalIndex.value;
    let row_t = clamp(1.0 - in.tex_coord.y, 0.0, 1.0);
    let f0 = tilePropsVector[idx].ground_frames[0];
    let f1 = tilePropsVector[idx].ground_frames[1];
    let f2 = tilePropsVector[idx].ground_frames[2];
    let f3 = tilePropsVector[idx].ground_frames[3];
    let top = f0 + (f1 - f0) * in.tex_coord.x;
    let bottom = f2 + (f3 - f2) * in.tex_coord.x;
    let frame = top + (bottom - top) * row_t;
    let north = select(vec2<f32>(0.0, -1.0), normalize(frame.xy), length(frame.xy) > 1e-6);
    let east = vec2<f32>(-north.y, north.x);
    let stretch = exp2(frame.zw + tilePropsVector[idx].scale_curve * (4.0 * row_t * (1.0 - row_t)));
    // South as -north, not the slope north negated: flat ground's slope
    // stays +0, whose aspect is the same on every GPU.
    let grid_slope = (pixel.rg - vec2<f32>(128.0 / 255.0)) * 8.0;
    let slope = vec2<f32>(dot(grid_slope, east) * stretch.x, dot(grid_slope, -north) * stretch.y);
    // A cap to a pole has no DEM of its own, so it shades as flat ground.
    let deriv = select(slope, vec2<f32>(0.0), in.cap > 0.0);
#ifdef PROJECTION_GLOBE
    let ndotl = mln_globe_ndotl(in.globe_normal);
#else
    let ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog_at(mln_light(hillshade_color(deriv), ndotl, props.lighting_mix), in.position.w, in.position.xy);
}
"
    )),
    prelude: None,
});

pub(crate) const TERRAIN_HILLSHADE: WgslSource =
    mln_gfx::minify_wgsl_source!(mln_engine::shaders::terrain::wgsl::surface!(
        r"
    // Ground stretch along east/south (`xy`) and pole cap weight (`z`).
    @location(3) stretch_cap: vec3<f32>,
    // Adjacent plain drape UVs: `xy` = `drape_below`, `zw` = `drape_above`.
    @location(4) neighbors: vec4<f32>,
",
        r"
    let light_idx = globalIndex.value;
    let f0 = lightVector[light_idx].ground_frames[0].zw;
    let f1 = lightVector[light_idx].ground_frames[1].zw;
    let f2 = lightVector[light_idx].ground_frames[2].zw;
    let f3 = lightVector[light_idx].ground_frames[3].zw;
    let top = f0 + (f1 - f0) * tile_pos.x;
    let bottom = f2 + (f3 - f2) * tile_pos.x;
    let log_stretch = top + (bottom - top) * tile_pos.y;
    let stretch = exp2(log_stretch + lightVector[light_idx].scale_curve * (4.0 * tile_pos.y * (1.0 - tile_pos.y)));
    let cap = select(0.0, 1.0, pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y);
    out.stretch_cap = vec3<f32>(stretch, cap);
    let below_coords = lightVector[light_idx].below_coords;
    let above_coords = lightVector[light_idx].above_coords;
    out.neighbors = vec4<f32>(
        tile_pos * below_coords.x + below_coords.yz,
        tile_pos * above_coords.x + above_coords.yz,
    );
",
        hillshade_shading!(specialize_standard),
        r"
    let color = textureSample(drape, drape_sampler, in.drape_pos);
    var below = vec4<f32>(0.0);
    if (props.has_below != 0) {
        below = textureSample(drape_below, drape_below_sampler, in.neighbors.xy);
    }
    var above = vec4<f32>(0.0);
    if (props.has_above != 0) {
        above = textureSample(drape_above, drape_above_sampler, in.neighbors.zw);
    }
    var shaded = color;
    let coverage = color.b;
    if (props.num_lights != 0 && coverage != 0.0) {
        let grid_slope = color.rg * (8.0 / coverage) - vec2<f32>(4112.0 / 1023.0);
        let deriv = select(grid_slope * in.stretch_cap.xy, vec2<f32>(0.0), in.stretch_cap.z > 0.0);
        shaded = hillshade_color(deriv) * coverage;
    }
    if (props.has_below != 0) {
        shaded = shaded + below * (1.0 - shaded.a);
    }
    if (props.has_above != 0) {
        shaded = above + shaded * (1.0 - above.a);
    }
"
    ));
