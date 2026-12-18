//! The fill extrusions' WGSL: the roofs, and the walls instanced as on
//! Metal, one instance per outline vertex.
//!
//! A wall instance reads its outline vertex and the next one as attributes,
//! the same buffer bound twice, one vertex apart. Where the lowest bit of the
//! vertex's `decimals_ed.x` is set, it ends a ring and the instance draws
//! nothing. Where its next bit is set, the walls on either side of the vertex
//! share the normal whose angle the remaining bits hold. The static quad's x picks the vertex (0) or the next one (1), its y
//! the base (0) or the top (1). The wall shaders run the same vertex stages
//! with every input per vertex, for walls whose quads are in the vertex
//! buffer.
//!
//! The pulled walls draw four vertices a wall without vertex attributes. A
//! vertex's index picks its wall and its corner of the quad, and the wall's
//! outline vertex, the next one and its paint values come from the buffers
//! that hold them for the roofs, bound as storage buffers. They draw only
//! under flat roofs.
//!
//! The variants of a bucket with roofs that aren't flat (`PITCHED_ROOFS`)
//! read where each vertex is on its roof (`roof`): a roof's vertices are
//! that far below the extrusion's height, and the walls' tops meet them.
//!
//! The variants that darken the walls near the ground (`WALL_OCCLUSION`)
//! use each fragment's height above the ground to attenuate ambient light.
//! The ground occlusion's instances are the walls': each draws a
//! quad on the ground around its wall, whose fragments are as dark as they
//! are near the wall, into the layer's target, where the darkest stays, and
//! again onto the frame, which darkens by what the target holds there.

use mln_engine::draw::shadow::wgsl::shadow_sample;
use mln_gfx::shaders::source::WgslSource;

use crate::layers::pattern::wgsl::pattern_pos;

/// `wall_occlusion`, which the fragment stages of the variants that darken
/// the walls near the ground read.
macro_rules! wall_occlusion {
    () => {
        r"
#ifdef WALL_OCCLUSION
// The fraction of ambient light reaching the wall at this height in meters.
fn wall_occlusion(height: f32) -> f32 {
    let nearness = 1.0 - clamp(height / props.wall_occlusion_radius, 0.0, 1.0);
    return 1.0 - props.wall_occlusion_intensity * nearness * sqrt(nearness);
}
#endif
"
    };
}

/// The pattern roofs' and walls' fragment stage.
const FILL_EXTRUSION_PATTERN_FRAGMENT: &str = concat!(
    r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) lighting: vec4<f32>,
    @location(1) pos_a: vec2<f32>,
    @location(2) pos_b: vec2<f32>,
#ifndef HAS_UNIFORM_u_pattern_from
    @location(3) @interpolate(flat) pattern_from: vec4<f32>,
#endif
#ifndef HAS_UNIFORM_u_pattern_to
    @location(4) @interpolate(flat) pattern_to: vec4<f32>,
#endif
#ifdef WALL_OCCLUSION
    @location(5) wall_height: f32,
#endif
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
    @location(6) shadow_lighting: vec4<f32>,
#endif
    @location(7) shadow_coord: vec4<f32>,
#endif
};
",
    wall_occlusion!(),
    shadow_sample!(),
    r"
@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    let tileProps = tilePropsVector[globalIndex.value];

#ifdef HAS_UNIFORM_u_pattern_from
    let pattern_from = tileProps.pattern_from;
#else
    let pattern_from = in.pattern_from;
#endif

#ifdef HAS_UNIFORM_u_pattern_to
    let pattern_to = tileProps.pattern_to;
#else
    let pattern_to = in.pattern_to;
#endif

    let pattern_tl_a = pattern_from.xy;
    let pattern_br_a = pattern_from.zw;
    let pattern_tl_b = pattern_to.xy;
    let pattern_br_b = pattern_to.zw;

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    var color_a = vec4<f32>(0.0);
    if (props.fade < 1.0) {
        let imagecoord_a = gl_mod(in.pos_a, vec2<f32>(1.0));
        let pos_a = atlas_pos(pattern_tl_a / tileProps.texsize, (pattern_br_a - pattern_tl_a) / tileProps.texsize * imagecoord_a);
        color_a = textureSample(image, image_sampler, pos_a);
    }
    var color_b = vec4<f32>(0.0);
    if (props.fade > 0.0) {
        let imagecoord_b = gl_mod(in.pos_b, vec2<f32>(1.0));
        let pos_b = atlas_pos(pattern_tl_b / tileProps.texsize, (pattern_br_b - pattern_tl_b) / tileProps.texsize * imagecoord_b);
        color_b = textureSample(image, image_sampler, pos_b);
    }

    var lighting = in.lighting;
#ifdef SHADOWS
    if (in.shadow_coord.w > 0.0) {
        let shadow_bias = props.shadow_params.z + props.shadow_params.w * (1.0 - in.shadow_coord.w);
        let shadow_weight = props.shadow_params.x * shadow_occluded(in.shadow_coord.xyz, shadow_bias);
#ifdef WALL_OCCLUSION
        lighting.x *= 1.0 - shadow_weight;
#else
        lighting = mix(lighting, in.shadow_lighting, shadow_weight);
#endif
    }
#endif
#ifdef WALL_OCCLUSION
    let lit = lit_color(vec3<f32>(1.0), lighting.z, lighting.x, lighting.y, wall_occlusion(in.wall_height));
    lighting = vec4<f32>(lit, 1.0) * lighting.w;
#endif
    return mln_fog(mix(color_a, color_b, props.fade) * lighting, in.position.w);
}
"
);

/// The plain roofs' and walls' fragment stage. The variants that color by
/// elevation read the color at the fragment's height above the ground from
/// its extrusion's run of colors ([`super::elevation`]), whose steps are a
/// quarter of a meter apart, and light it, but for a roof with a color of
/// its own.
const FILL_EXTRUSION_FRAGMENT: &str = concat!(
    r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
#ifdef ELEVATION_COLOR
    @location(1) elevation: f32,
    @location(2) @interpolate(flat) run: vec3<f32>,
    @location(3) light: vec3<f32>,
#else
#ifdef WALL_OCCLUSION
    @location(3) light: vec3<f32>,
#endif
#endif
#ifdef WALL_OCCLUSION
    @location(4) wall_height: f32,
#endif
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
    @location(5) shadow_color: vec4<f32>,
#endif
    @location(6) shadow_coord: vec4<f32>,
#endif
};
",
    wall_occlusion!(),
    shadow_sample!(),
    r"
#ifdef ELEVATION_COLOR
// The texel `index` of the runs, whose rows follow on from each other.
fn elevation_texel(index: u32) -> vec4<f32> {
    let width = textureDimensions(elevation_colors).x;
    return textureLoad(elevation_colors, vec2<u32>(index % width, index / width), 0);
}

// The color `f` of the way from a step's color `here` to the next step's
// `next`: their blend, or one of them on either side of where `here`'s
// alpha says the color changes.
fn elevation_step(here: vec4<f32>, next: vec4<f32>, f: f32) -> vec4<f32> {
    if (here.a < 1.0) {
        return select(here, next, f >= here.a * (255.0 / 254.0));
    }
    return mix(here, next, f);
}

// The color `elevation` meters up of the run that starts at the texel
// `run.x` and has `run.y` steps, `run.z` of the way from the colors at
// its first zoom to those at its second.
fn elevation_color(elevation: f32, run: vec3<f32>) -> vec4<f32> {
    let last = run.y - 1.0;
    let step = clamp(elevation * 4.0, 0.0, last);
    let below = floor(step);
    let start = u32(run.x);
    let i = start + 2u * u32(below);
    let j = start + 2u * u32(min(below + 1.0, last));
    let f = step - below;
    let at_min = elevation_step(elevation_texel(i), elevation_texel(j), f);
    let at_max = elevation_step(elevation_texel(i + 1u), elevation_texel(j + 1u), f);
    return mix(at_min, at_max, run.z);
}
#endif

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
#ifdef SHADOWS
    var shadow_weight = 0.0;
    if (in.shadow_coord.w > 0.0) {
        let shadow_bias = props.shadow_params.z + props.shadow_params.w * (1.0 - in.shadow_coord.w);
        shadow_weight = props.shadow_params.x * shadow_occluded(in.shadow_coord.xyz, shadow_bias);
    }
#endif
#ifdef WALL_OCCLUSION
#ifdef ELEVATION_COLOR
    let base_color = elevation_color(in.elevation, in.run);
#else
    let base_color = in.color;
#endif
    var light = in.light.xy;
#ifdef SHADOWS
    light.x *= 1.0 - shadow_weight;
#endif
    let color = shade(base_color, light, in.light.z, wall_occlusion(in.wall_height));
#else
    var color = in.color;
#ifdef SHADOWS
    color = mix(color, in.shadow_color, shadow_weight);
#endif
#ifdef ELEVATION_COLOR
    // A roof with a color of its own was already lit at the vertices.
    if (color.a <= 0.0) {
#ifdef SHADOWS
        let light_xy = vec2<f32>(in.light.x * (1.0 - shadow_weight), in.light.y);
#else
        let light_xy = in.light.xy;
#endif
        color = shade(elevation_color(in.elevation, in.run), light_xy, in.light.z, 1.0);
    }
#endif
#endif
    return mln_fog(color, in.position.w);
}
"
);

/// Shading shared by solid surfaces, elevation colors and patterns.
const SHADING: &str = r"
// Only the increase above the implicit ambient level comes from the sun.
// The implicit light's minimum color is part of the ambient contribution.
fn lit_color(base: vec3<f32>, peak: f32, facing: f32, gradient: f32, ambient_visibility: f32) -> vec3<f32> {
    let low = 1.0 - props.light_intensity;
    let direct = (peak - low) * facing;
    if (props.ambient_light.w > 0.0) {
        let lighting = props.ambient_light.rgb * ambient_visibility + direct * props.light_color;
        return saturate(base * lighting * gradient);
    }
    let implicit_light = (low * ambient_visibility + direct) * gradient;
    let minimum = 0.3 * ambient_visibility * (1.0 - props.light_color);
    return clamp(base * implicit_light * props.light_color, minimum, vec3<f32>(1.0));
}

fn shade(color: vec4<f32>, light: vec2<f32>, opacity: f32, ambient_visibility: f32) -> vec4<f32> {
    let luminance = dot(color.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let peak = max(1.0 - luminance + props.light_intensity, 1.0);
    let lit = lit_color(color.rgb + 0.03, peak, light.x, light.y, ambient_visibility);
    return vec4<f32>(lit, 1.0) * opacity;
}
";

/// `light_at`, the light on a surface at a point of the tile.
macro_rules! light_at {
    () => {
        r"
// The light on a surface at `pos` of the tile, in the frame of the map
// there, x east, y south and z up: on the flat map, the map's light; on the
// globe, the light in the unit sphere's frame turned into the frame of the
// sphere's surface at `pos`, blended in by the projection's transition.
fn light_at(pos: vec2<f32>, projection: ProjectionUBO) -> vec3<f32> {
#ifdef PROJECTION_GLOBE
    let up = projection.anchor.xyz + projectToSphere(pos + projection.translate, pos, projection);
    let east = normalize(vec3<f32>(up.z, 0.0, -up.x));
    let south = cross(east, up);
    let light = props.globe_light_position;
    let turned = vec3<f32>(dot(light, east), dot(light, south), dot(light, up));
    return mix(props.light_position, turned, projection.projection_transition);
#else
    return props.light_position;
#endif
}
"
    };
}

/// `extrusion_shadow_coord`, the vertex shadow coordinate for a fill extrusion
/// surface with normal bias applied.
macro_rules! extrusion_shadow_coord {
    () => {
        concat!(
            mln_engine::draw::shadow::wgsl::shadow_project!(),
            r#"
#ifdef SHADOWS
fn extrusion_shadow_coord(
    pos: vec2<f32>,
    z: f32,
    normal: vec3<f32>,
    ndotl: f32,
    drawable: FillExtrusionDrawableUBO,
    projection: ProjectionUBO,
) -> vec4<f32> {
    let bias_m = props.shadow_params.y;
    let biased_pos = pos - normal.xy * (bias_m * drawable.shadow_globe.w);
    let biased_z = z + normal.z * bias_m;
    let coord = shadow_coord_3d(
        biased_pos,
        biased_z,
        drawable.shadow_flat,
        props.shadow_flat_z,
        drawable.shadow_globe.xyz,
        props.shadow_globe_row0.xyz,
        props.shadow_globe_row1.xyz,
        props.shadow_globe_row2.xyz,
        projection,
    );
    return vec4<f32>(coord, ndotl);
}
#endif
"#
        )
    };
}

/// The vertex output and the lighting of the plain shaders.
macro_rules! plain_declarations {
    () => {
        concat!(
            r#"
struct VertexOutput {
    @builtin(position) @invariant position: vec4<f32>,
    @location(0) color: vec4<f32>,
#ifdef ELEVATION_COLOR
    @location(1) elevation: f32,
    @location(2) @interpolate(flat) run: vec3<f32>,
    @location(3) light: vec3<f32>,
#else
#ifdef WALL_OCCLUSION
    @location(3) light: vec3<f32>,
#endif
#endif
#ifdef WALL_OCCLUSION
    @location(4) wall_height: f32,
#endif
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
    @location(5) shadow_color: vec4<f32>,
#endif
    @location(6) shadow_coord: vec4<f32>,
#endif
};
"#,
            light_at!(),
            extrusion_shadow_coord!(),
            r#"
// The directional light `light` ([`light_at`]) of a surface facing
// `normal`, at `t` (0 at the base, 1 at the top) of a wall: how much it
// faces the light, and the vertical gradient's factor.
fn light_of(normal: vec3<f32>, light: vec3<f32>, t: f32, baseValue: f32, heightValue: f32) -> vec2<f32> {
    let directionalFraction = clamp(dot(normal, light), 0.0, 1.0);
    var gradient = 1.0;
    if (normal.z == 0.0) {
        let gradientMin = mix(0.7, 0.98, 1.0 - props.light_intensity);
        let factor = clamp((t + max(baseValue, 0.0)) * sqrt(max(heightValue, 0.0) / 150.0), gradientMin, 1.0);
        gradient = (1.0 - props.vertical_gradient) + props.vertical_gradient * factor;
    }
    return vec2<f32>(directionalFraction, gradient);
}

// Sets the output's color of a surface facing `normal` in the light
// `lightPosition`, at `t` of a wall, `elevation` meters above the ground, at
// `opacity`. Elevation colors and wall occlusion need per-fragment lighting.
fn set_color(out: ptr<function, VertexOutput>, color: vec4<f32>, normal: vec3<f32>, lightPosition: vec3<f32>,
             t: f32, baseValue: f32, heightValue: f32, opacity: f32, elevation: f32, colorT: f32,
             pos: vec2<f32>, worldZ: f32, drawable: FillExtrusionDrawableUBO, projection: ProjectionUBO) {
    let light = light_of(normal, lightPosition, t, baseValue, heightValue);
#ifdef ELEVATION_COLOR
    (*out).color = vec4<f32>(0.0);
    (*out).elevation = elevation;
    (*out).run = vec3<f32>(color.xy, colorT);
    (*out).light = vec3<f32>(light, opacity);
#else
#ifdef WALL_OCCLUSION
    (*out).color = color;
    (*out).light = vec3<f32>(light, opacity);
#else
    (*out).color = shade(color, light, opacity, 1.0);
#endif
#endif
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
#ifdef ELEVATION_COLOR
    (*out).shadow_color = vec4<f32>(0.0);
#else
    (*out).shadow_color = shade(color, vec2<f32>(0.0, light.y), opacity, 1.0);
#endif
#endif
    (*out).shadow_coord = extrusion_shadow_coord(pos, worldZ, normal, light.x, drawable, projection);
#endif
}
"#
        )
    };
}

/// The vertex output, the lighting and the pattern of the pattern shaders.
macro_rules! pattern_declarations {
    () => {
        concat!(
            r#"
struct VertexOutput {
    @builtin(position) @invariant position: vec4<f32>,
    @location(0) lighting: vec4<f32>,
    @location(1) pos_a: vec2<f32>,
    @location(2) pos_b: vec2<f32>,
#ifndef HAS_UNIFORM_u_pattern_from
    @location(3) @interpolate(flat) pattern_from: vec4<f32>,
#endif
#ifndef HAS_UNIFORM_u_pattern_to
    @location(4) @interpolate(flat) pattern_to: vec4<f32>,
#endif
#ifdef WALL_OCCLUSION
    @location(5) wall_height: f32,
#endif
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
    @location(6) shadow_lighting: vec4<f32>,
#endif
    @location(7) shadow_coord: vec4<f32>,
#endif
};
"#,
            light_at!(),
            extrusion_shadow_coord!(),
            r#"
// The lighting of a surface facing `normal` in the light `light`
// ([`light_at`]), at `t` (0 at the base, 1 at the top) of a wall, at
// `opacity`.
fn lighting_of(normal: vec3<f32>, light: vec3<f32>, t: f32, baseValue: f32, heightValue: f32, opacity: f32) -> vec4<f32> {
    let facing = clamp(dot(normal, light), 0.0, 1.0);
    let peak = max(0.5 + props.light_intensity, 1.0);
    var gradient = 1.0;
    if (normal.z == 0.0) {
        let gradientMin = mix(0.7, 0.98, 1.0 - props.light_intensity);
        let factor = clamp((t + max(baseValue, 0.0)) * sqrt(max(heightValue, 0.0) / 150.0), gradientMin, 1.0);
        gradient = (1.0 - props.vertical_gradient) + props.vertical_gradient * factor;
    }

#ifdef WALL_OCCLUSION
    return vec4<f32>(facing, gradient, peak, opacity);
#else
    let lit = lit_color(vec3<f32>(1.0), peak, facing, gradient, 1.0);
    return vec4<f32>(lit, 1.0) * opacity;
#endif
}

// Sets the output's pattern positions and data-driven patterns for the point
// `patternPos` of the pattern's plane, with the from and to images' pixel
// ratios `pixelRatios`.
fn set_pattern(out: ptr<function, VertexOutput>, drawable: FillExtrusionDrawableUBO,
               patternFrom: vec4<f32>, patternTo: vec4<f32>, pixelRatios: vec2<f32>,
               patternPos: vec2<f32>) {
#ifndef HAS_UNIFORM_u_pattern_from
    (*out).pattern_from = patternFrom;
#endif
#ifndef HAS_UNIFORM_u_pattern_to
    (*out).pattern_to = patternTo;
#endif

    let display_size_a = (patternFrom.zw - patternFrom.xy) / pixelRatios.x;
    let display_size_b = (patternTo.zw - patternTo.xy) / pixelRatios.y;

    (*out).pos_a = get_pattern_pos(drawable.pixel_coord_upper,
                                   drawable.pixel_coord_lower,
                                   props.from_scale * display_size_a,
                                   drawable.tile_ratio,
                                   patternPos);
    (*out).pos_b = get_pattern_pos(drawable.pixel_coord_upper,
                                   drawable.pixel_coord_lower,
                                   props.to_scale * display_size_b,
                                   drawable.tile_ratio,
                                   patternPos);
}
"#
        )
    };
}

/// The paint values a vertex shader starts from: `baseValue` and
/// `heightValue`, of the attributes or the props. Negative values extrude below
/// ground level, with the top staying at or above the base.
macro_rules! base_and_height {
    () => {
        r#"
#ifndef HAS_UNIFORM_u_base
    let baseValue = unpack_mix_float(in.base, drawable.base_t);
#else
    let baseValue = props.base;
#endif

#ifndef HAS_UNIFORM_u_height
    let heightValue = max(unpack_mix_float(in.height, drawable.height_t), baseValue);
#else
    let heightValue = max(props.height, baseValue);
#endif
"#
    };
}

/// `roofHeight`, how high the extrusion's roof is, and `roofPitchHeight`, how
/// high it is at its shape's pitch, which a negative `roof_height` stands
/// for: of a variant with roofs that aren't flat. No roof is higher than its
/// extrusion, and a flat one, which has no pitch height, has no height.
macro_rules! roof_height {
    () => {
        r#"
#ifndef HAS_UNIFORM_u_roof_height
    // The feature's heights at the zooms its height is mixed from: it has
    // none where either is negative.
    let roofHeightLow = select(in.roof_height.x, in.roof_height.y, drawable.roof_height_t >= 1.0);
    let roofHeightHigh = select(in.roof_height.y, in.roof_height.x, drawable.roof_height_t <= 0.0);
    let roofHeightValue = select(mix(roofHeightLow, roofHeightHigh, drawable.roof_height_t), -1.0,
                                 min(roofHeightLow, roofHeightHigh) < 0.0);
#else
    let roofHeightValue = props.roof_height;
#endif
    let roofPitchHeight = f32(in.roof.y) / 16.0;
    let roofHeight = min(select(roofHeightValue, roofPitchHeight, roofHeightValue < 0.0),
                         select(max(heightValue - baseValue, 0.0), 0.0, in.roof.y == 0u));
"#
    };
}

/// A roof vertex's `topValue`, how high it is, and `normal`, which way its
/// surface faces: at the extrusion's height and up, or on a roof that isn't
/// flat, as far down from there as the vertex is from the roof's top, on a
/// surface with the vertex's slope. The normal leans the way the roof rises,
/// into the extrusion, as the walls' normals point: the light's x and y
/// point away from the light.
macro_rules! roof_surface {
    () => {
        concat!(
            r#"
#ifdef PITCHED_ROOFS
"#,
            roof_height!(),
            r#"
    let topValue = heightValue - roofHeight * (1.0 - f32(in.roof.x) / 65535.0);
    let roofSlope = (vec2<f32>(in.roof.zw) - 32768.0) * (roofHeight / (1024.0 * max(roofPitchHeight, 0.0625)));
    let normal = normalize(vec3<f32>(roofSlope, 1.0));
#else
    let topValue = heightValue;
    let normal = vec3<f32>(0.0, 0.0, 1.0);
#endif
"#
        )
    };
}

/// `topValue`, how high the wall's top is at the vertex's end of it: the
/// extrusion's height, or under a roof that isn't flat, where the roof is
/// over the outline vertex there.
macro_rules! wall_top {
    () => {
        concat!(
            r#"
#ifdef PITCHED_ROOFS
"#,
            roof_height!(),
            r#"
    let topValue = heightValue - roofHeight * (1.0 - f32(select(in.roof.z, in.roof.x, in.pos.x == 0)) / 65535.0);
#else
    let topValue = heightValue;
#endif
"#
        )
    };
}

/// [`wall_top`] of the walls that draw only under flat roofs.
macro_rules! flat_wall_top {
    () => {
        r#"
    let topValue = heightValue;
"#
    };
}

/// `opacity`, the extrusion's opacity times the props', of the attributes or
/// the props. Returns `out` for an extrusion at 0, which draws nothing, so
/// that it hides nothing behind it.
macro_rules! opacity {
    () => {
        r#"
#ifndef HAS_UNIFORM_u_opacity
    let opacity = clamp(unpack_mix_float(in.opacity, drawable.opacity_t), 0.0, 1.0) * props.opacity;
    if (opacity <= 0.0) {
        return out;
    }
#else
    let opacity = props.opacity;
#endif
"#
    };
}

/// The heights the extrusion's base and the vertex's top stand at, `baseZ`
/// and `heightZ`, above `ele`: over terrain, raised by `in.ground_height`,
/// the ground's under its polygon's centroid, and its base 10 m lower where
/// it is at the ground, so that it meets a slope; else `baseValue` and
/// `topValue`.
macro_rules! stand {
    ($anchor:literal) => {
        concat!(
            r#"
#ifdef TERRAIN
    let ele = "#,
            $anchor,
            r#";
    let baseZ = baseValue + ele - select(10.0, 0.0, baseValue != 0.0);
    let heightZ = topValue + ele;
#else
    let ele = 0.0;
    let baseZ = baseValue;
    let heightZ = topValue;
#endif
"#
        )
    };
}

/// The pattern positions in the atlas and the images' pixel ratios, of the
/// attributes or the tile props.
macro_rules! patterns {
    () => {
        r#"
#ifdef HAS_UNIFORM_u_pattern_from
    let patternFrom = tilePropsVector[globalIndex.value].pattern_from;
#else
    let patternFrom = vec4<f32>(in.pattern_from);
#endif

#ifdef HAS_UNIFORM_u_pattern_to
    let patternTo = tilePropsVector[globalIndex.value].pattern_to;
#else
    let patternTo = vec4<f32>(in.pattern_to);
#endif

#ifdef HAS_UNIFORM_u_pattern_pixel_ratio
    let patternPixelRatios = vec2<f32>(tilePropsVector[globalIndex.value].pixel_ratio_from,
                                       tilePropsVector[globalIndex.value].pixel_ratio_to);
#else
    let patternPixelRatios = vec2<f32>(in.pattern_pixel_ratio.x);
#endif
"#
    };
}

/// `wall_normal`, the normal at a wall's end from its outline vertex's
/// `decimals_ed.x`: the one the walls there share, or else `own`, the
/// wall's own.
macro_rules! wall_normal {
    () => {
        r#"
fn wall_normal(bits: u32, own: vec2<f32>) -> vec2<f32> {
    if ((bits & 2u) == 0u) {
        return own;
    }
    let angle = f32(bits >> 2u) * (6.28318530718 / 16384.0) - 3.14159265359;
    return vec2<f32>(cos(angle), sin(angle));
}
"#
    };
}

/// A wall instance's two outline vertices, `p1` and `p2`, the corner's
/// outline vertex `at`, `normal`, `t` and `z`. Returns `out` for an instance
/// that ends a ring.
macro_rules! wall {
    () => {
        r#"
    if (glMod(f32(in.decimals_ed.x), 2.0) > 0.0) {
        return out;
    }

    let p1 = vec2<f32>(in.outline_pos);
    let p2 = vec2<f32>(in.next_outline_pos);
    let edge = normalize(p2 - p1);
    let own = vec2<f32>(-edge.y, edge.x);
    let normal = vec3<f32>(
        select(wall_normal(in.next_decimals_ed.x, own), wall_normal(in.decimals_ed.x, own), in.pos.x == 0),
        0.0,
    );

    let at = select(p2, p1, in.pos.x == 0);
    let t = f32(in.pos.y);
    let z = select(baseZ, heightZ, t > 0.0);

    out.position = projectTileFor3D(at, z, projectionVector[globalIndex.value]);
#ifdef WALL_OCCLUSION
#ifdef TERRAIN
    out.wall_height = z - select(in.ground_height.z, in.ground_height.y, in.pos.x == 0);
#else
    out.wall_height = z;
#endif
#endif
"#
    };
}

/// The fill extrusion roofs.
pub(crate) const FILL_EXTRUSION: WgslSource = WgslSource {
    vertex: Some(concat!(
        r#"
"#,
        plain_declarations!(),
        r#"
@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];
"#,
        base_and_height!(),
        opacity!(),
        roof_surface!(),
        stand!("in.ground_height"),
        r#"
    out.position = projectTileFor3D(vec2<f32>(in.pos), heightZ, projectionVector[globalIndex.value]);

    // The walls' color, which a roof without one of its own has.
#ifdef ELEVATION_COLOR
    var color = in.color;
#else
#ifndef HAS_UNIFORM_u_color
    var color = unpack_mix_color(in.color, drawable.color_t);
#else
    var color = props.color;
#endif
#endif
    // The roof's color: the layer's, or the feature's. It has one unless
    // the values the color is of are negative.
#ifdef HAS_UNIFORM_u_roof_color
    let roofed = props.roof_color.x >= 0.0;
    let roofColor = props.roof_color;
#else
    let roofed = (drawable.roof_color_t >= 1.0 || in.roof_color.x >= 0.0)
        && (drawable.roof_color_t <= 0.0 || in.roof_color.z >= 0.0);
    let roofColor = unpack_mix_color(in.roof_color, drawable.roof_color_t);
#endif
#ifndef ELEVATION_COLOR
    if (roofed) {
        color = roofColor;
    }
#endif
    let projection = projectionVector[globalIndex.value];
    let light = light_at(vec2<f32>(in.pos), projection);
    set_color(&out, color, normal, light, 1.0, baseValue, heightValue, opacity, topValue, drawable.color_t, vec2<f32>(in.pos), heightZ, drawable, projection);
#ifdef WALL_OCCLUSION
    out.wall_height = 1.0e9;
#endif
#ifdef ELEVATION_COLOR
#ifndef WALL_OCCLUSION
    if (roofed) {
        let roof_light = light_of(normal, light, 1.0, baseValue, heightValue);
        out.color = shade(roofColor, roof_light, opacity, 1.0);
#ifdef SHADOWS
        out.shadow_color = shade(roofColor, vec2<f32>(0.0, roof_light.y), opacity, 1.0);
#endif
    }
#endif
#endif
    return out;
}
"#
    )),
    fragment: Some(FILL_EXTRUSION_FRAGMENT),
    prelude: Some(SHADING),
};

/// The instanced fill extrusion walls.
pub(crate) const FILL_EXTRUSION_INSTANCED: WgslSource = WgslSource {
    vertex: Some(concat!(
        r#"
"#,
        plain_declarations!(),
        wall_normal!(),
        r#"
@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];
"#,
        base_and_height!(),
        opacity!(),
        wall_top!(),
        stand!("in.ground_height.x"),
        wall!(),
        r#"

#ifdef ELEVATION_COLOR
    let color = in.color;
#else
#ifndef HAS_UNIFORM_u_color
    let color = unpack_mix_color(in.color, drawable.color_t);
#else
    let color = props.color;
#endif
#endif
    let projection = projectionVector[globalIndex.value];
    let light = light_at(at, projection);
    set_color(&out, color, normal, light, t, baseValue, heightValue, opacity, z - ele, drawable.color_t, at, z, drawable, projection);
    return out;
}
"#
    )),
    fragment: Some(FILL_EXTRUSION_FRAGMENT),
    prelude: Some(SHADING),
};

/// The pulled fill extrusion walls.
pub(crate) const FILL_EXTRUSION_PULLED: WgslSource = WgslSource {
    vertex: Some(concat!(
        r#"
// What the instanced walls read as attributes.
struct VertexInput {
    pos: vec2<i32>,
    outline_pos: vec2<i32>,
    decimals_ed: vec2<u32>,
    next_outline_pos: vec2<i32>,
    next_decimals_ed: vec2<u32>,
#ifndef HAS_UNIFORM_u_color
    color: vec4<f32>,
#endif
#ifndef HAS_UNIFORM_u_base
    base: vec2<f32>,
#endif
#ifndef HAS_UNIFORM_u_height
    height: vec2<f32>,
#endif
#ifndef HAS_UNIFORM_u_opacity
    opacity: vec2<f32>,
#endif
#ifdef TERRAIN
    ground_height: vec3<f32>,
#endif
};
"#,
        plain_declarations!(),
        wall_normal!(),
        r#"
// `wallVertices` holds the bucket's vertices, two words each: the
// position's x and y in the halves of the first, `decimals_ed`'s in those
// of the second. Over terrain, `wallHeights` holds the height of the ground
// under each of the bucket's vertices' polygon's centroid.
@vertex
fn main(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance_index: u32) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];

    // Four vertices a wall, in the order of the static quad's corners. The draw's
    // first wall is its instance index (`RenderStaticData::pulled_quads_segments`).
    let wall = instance_index + vertex_index / 4u;
    let corner = vertex_index % 4u;
    let vertex = 2u * wall;
    let pos = wallVertices[vertex];
    let decimals_ed = wallVertices[vertex + 1u];
    let next_pos = wallVertices[vertex + 2u];
    let next_decimals_ed = wallVertices[vertex + 3u];

    var in: VertexInput;
    in.pos = vec2<i32>(i32(corner < 2u), i32(corner & 1u));
    in.outline_pos = vec2<i32>(i32(pos << 16u) >> 16u, i32(pos) >> 16u);
    in.decimals_ed = vec2<u32>(decimals_ed & 0xffffu, decimals_ed >> 16u);
    in.next_outline_pos = vec2<i32>(i32(next_pos << 16u) >> 16u, i32(next_pos) >> 16u);
    in.next_decimals_ed = vec2<u32>(next_decimals_ed & 0xffffu, next_decimals_ed >> 16u);
#ifdef TERRAIN
#ifdef WALL_OCCLUSION
    in.ground_height = vec3<f32>(wallHeights[2u * wall], wallHeights[2u * wall + 1u], wallHeights[2u * wall + 3u]);
#else
    in.ground_height.x = wallHeights[wall];
#endif
#endif

    // The wall's paint values are its outline vertex's.
    let paint_layout = drawable.paint_layout;
    let paint = wall * (paint_layout & 0x3fu);
#ifndef HAS_UNIFORM_u_base
    let base_at = paint + ((paint_layout >> 6u) & 0x3fu);
    in.base = vec2<f32>(wallPaint[base_at], wallPaint[base_at + 1u]);
#endif
#ifndef HAS_UNIFORM_u_height
    let height_at = paint + ((paint_layout >> 12u) & 0x3fu);
    in.height = vec2<f32>(wallPaint[height_at], wallPaint[height_at + 1u]);
#endif
#ifndef HAS_UNIFORM_u_color
    let color_at = paint + ((paint_layout >> 18u) & 0x3fu);
    in.color = vec4<f32>(wallPaint[color_at], wallPaint[color_at + 1u],
                         wallPaint[color_at + 2u], wallPaint[color_at + 3u]);
#endif
#ifndef HAS_UNIFORM_u_opacity
    let opacity_at = paint + ((paint_layout >> 24u) & 0x3fu);
    in.opacity = vec2<f32>(wallPaint[opacity_at], wallPaint[opacity_at + 1u]);
#endif
"#,
        base_and_height!(),
        opacity!(),
        flat_wall_top!(),
        stand!("in.ground_height.x"),
        wall!(),
        r#"

#ifdef ELEVATION_COLOR
    let color = in.color;
#else
#ifndef HAS_UNIFORM_u_color
    let color = unpack_mix_color(in.color, drawable.color_t);
#else
    let color = props.color;
#endif
#endif
    let projection = projectionVector[globalIndex.value];
    let light = light_at(at, projection);
    set_color(&out, color, normal, light, t, baseValue, heightValue, opacity, z - ele, drawable.color_t, at, z, drawable, projection);
    return out;
}
"#
    )),
    fragment: Some(FILL_EXTRUSION_FRAGMENT),
    prelude: Some(SHADING),
};

/// The fill extrusion pattern roofs.
pub(crate) const FILL_EXTRUSION_PATTERN: WgslSource = WgslSource {
    vertex: Some(concat!(
        pattern_pos!(),
        r#"
"#,
        pattern_declarations!(),
        r#"
@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];
"#,
        base_and_height!(),
        opacity!(),
        patterns!(),
        roof_surface!(),
        stand!("in.ground_height"),
        r#"
    out.position = projectTileFor3D(vec2<f32>(in.pos), heightZ, projectionVector[globalIndex.value]);

    let projection = projectionVector[globalIndex.value];
    let light = light_at(vec2<f32>(in.pos), projection);
    out.lighting = lighting_of(normal, light, 1.0, baseValue, heightValue, opacity);
#ifdef WALL_OCCLUSION
    out.wall_height = 1.0e9;
#endif
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
    out.shadow_lighting = lighting_of(normal, vec3<f32>(0.0), 1.0, baseValue, heightValue, opacity);
#endif
    out.shadow_coord = extrusion_shadow_coord(vec2<f32>(in.pos), heightZ, normal, clamp(dot(normal, light), 0.0, 1.0), drawable, projection);
#endif
    set_pattern(&out, drawable, patternFrom, patternTo, patternPixelRatios, vec2<f32>(in.pos));
    return out;
}
"#
    )),
    fragment: Some(FILL_EXTRUSION_PATTERN_FRAGMENT),
    prelude: Some(SHADING),
};

/// The instanced fill extrusion pattern walls.
pub(crate) const FILL_EXTRUSION_PATTERN_INSTANCED: WgslSource = WgslSource {
    vertex: Some(concat!(
        pattern_pos!(),
        r#"
"#,
        pattern_declarations!(),
        wall_normal!(),
        r#"
@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];
"#,
        base_and_height!(),
        opacity!(),
        patterns!(),
        wall_top!(),
        stand!("in.ground_height.x"),
        wall!(),
        r#"
    // The pattern runs along the outline: p1's side is at the next vertex's
    // edge distance.
    let edgedistance = f32(select(in.decimals_ed.y, in.next_decimals_ed.y, in.pos.x == 0));

    let projection = projectionVector[globalIndex.value];
    let light = light_at(at, projection);
    out.lighting = lighting_of(normal, light, t, baseValue, heightValue, opacity);
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
    out.shadow_lighting = lighting_of(normal, vec3<f32>(0.0), t, baseValue, heightValue, opacity);
#endif
    out.shadow_coord = extrusion_shadow_coord(at, z, normal, clamp(dot(normal, light), 0.0, 1.0), drawable, projection);
#endif
    set_pattern(&out, drawable, patternFrom, patternTo, patternPixelRatios, vec2<f32>(edgedistance, z * drawable.height_factor));
    return out;
}
"#
    )),
    fragment: Some(FILL_EXTRUSION_PATTERN_FRAGMENT),
    prelude: Some(SHADING),
};

/// The ground's occlusion around the walls: an instance is a wall, as the
/// instanced walls', and draws a quad that lies on the ground and reaches
/// the ground occlusion's radius past the wall, on both sides and beyond
/// both ends. A fragment is as dark as it is near the wall; the resolve
/// variant (`OCCLUSION_RESOLVE`) draws the same quads onto the frame, which
/// darkens by what the first drew into the layer's target at its pixel.
pub(crate) const FILL_EXTRUSION_GROUND_OCCLUSION: WgslSource = WgslSource {
    vertex: Some(concat!(
        r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
#ifndef OCCLUSION_RESOLVE
    @location(0) from_wall: vec2<f32>,
    @location(1) @interpolate(flat) wall: vec2<f32>,
#endif
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];

    // An instance that ends a ring has no wall.
    if ((in.decimals_ed.x & 1u) != 0u) {
        return out;
    }
"#,
        base_and_height!(),
        opacity!(),
        r#"
    // What stands on the ground darkens it: buried geometry casts no shadow on
    // z = 0, a base in the air fades as the ground does away from a wall, and a
    // wall lower than the radius darkens less.
    let aboveBase = max(baseValue, 0.0);
    let aboveHeight = max(heightValue, 0.0);
    let radius = drawable.ground_occlusion_radius.x;
    let lifted = 1.0 - clamp(aboveBase / radius, 0.0, 1.0);
    let strength = drawable.ground_occlusion_intensity * opacity * lifted * sqrt(lifted) * clamp((aboveHeight - aboveBase) / radius, 0.0, 1.0);
    if (strength <= 0.0) {
        return out;
    }

    // The quad's corner: x picks the wall's end, y the side of the wall.
    let p1 = vec2<f32>(in.outline_pos);
    let p2 = vec2<f32>(in.next_outline_pos);
    let span = distance(p1, p2);
    var along = vec2<f32>(1.0, 0.0);
    if (span > 0.0) {
        along = (p2 - p1) / span;
    }
    let end = f32(in.pos.x);
    let side = 2.0 * f32(in.pos.y) - 1.0;
    let reach = drawable.ground_occlusion_radius.y;
    let at = mix(p1, p2, end) + (along * (2.0 * end - 1.0) + vec2<f32>(-along.y, along.x) * side) * reach;
    out.position = projectTileFor3D(at, 0.0, projectionVector[globalIndex.value]);

#ifndef OCCLUSION_RESOLVE
    // Along the wall from its first end and across it, in radii, then the
    // wall's length in radii and how much it darkens the ground at it.
    out.from_wall = vec2<f32>(mix(-1.0, span / reach + 1.0, end), side);
    out.wall = vec2<f32>(span / reach, strength);
#endif
    return out;
}
"#
    )),
    fragment: Some(
        r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
#ifndef OCCLUSION_RESOLVE
    @location(0) from_wall: vec2<f32>,
    @location(1) @interpolate(flat) wall: vec2<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
#ifdef OCCLUSION_RESOLVE
    let occluded = textureSample(ground_occlusion, ground_occlusion_sampler, in.position.xy / paintParams.world_size).r;
    return vec4<f32>(0.0, 0.0, 0.0, occluded);
#else
    // The distance to the wall, in radii.
    let beyond = max(max(-in.from_wall.x, in.from_wall.x - in.wall.x), 0.0);
    let nearness = max(1.0 - length(vec2<f32>(beyond, in.from_wall.y)), 0.0);
    return vec4<f32>(in.wall.y * nearness * sqrt(nearness));
#endif
}
",
    ),
    prelude: None,
};
