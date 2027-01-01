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

use mln_engine::draw::shadow::wgsl::{SHADOW_PROJECT, SHADOW_SAMPLE};
use mln_gfx::shaders::source::WgslSource;

use crate::layers::pattern::WGSL_PATTERN_POS;
use crate::layers::tile_coverage::CLIP_WGSL;

const IFDEF_SHADOWS: &str = "#ifdef SHADOWS\n";
const IFDEF_PARTIAL_TILE: &str = "#ifdef PARTIAL_TILE\n";
const IFDEF_DEPTH_ONLY: &str = "#ifdef DEPTH_ONLY\n";
const ELSE: &str = "#else\n";
const ENDIF: &str = "#endif\n";

/// `wall_occlusion`, which the fragment stages of the variants that darken
/// the walls near the ground read.
const WALL_OCCLUSION: &str = mln_gfx::minify_wgsl!(
    r"
#ifdef WALL_OCCLUSION
// The fraction of ambient light reaching the wall at this height in meters.
fn wall_occlusion(height: f32) -> f32 {
    let nearness = 1.0 - clamp(height / props.wall_occlusion_radius, 0.0, 1.0);
    return 1.0 - props.wall_occlusion_intensity * nearness * sqrt(nearness);
}
#endif
"
);

/// The pattern roofs' and walls' fragment stage.
const FILL_EXTRUSION_PATTERN_FRAGMENT: &[&str] = &[
    mln_gfx::minify_wgsl!(
        r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
#ifdef PARTIAL_TILE
    @location(8) v_tile_at: vec2<f32>,
#endif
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
"
    ),
    WALL_OCCLUSION,
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    mln_gfx::minify_wgsl!(
        r"
@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
#ifdef SHADOWS
    let shadow_weight = props.shadow_params.x * shadow_occluded(in.shadow_coord.xyz, props.shadow_params.y, props.shadow_params.z, in.shadow_coord.w > 0.0, true);
#endif
#ifdef PARTIAL_TILE
"
    ),
    CLIP_WGSL,
    mln_gfx::minify_wgsl!(
        r"
#endif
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
#ifdef WALL_OCCLUSION
    lighting.x *= 1.0 - shadow_weight;
#else
    lighting = mix(lighting, in.shadow_lighting, shadow_weight);
#endif
#endif
#ifdef WALL_OCCLUSION
    let lit = lit_color(vec3<f32>(1.0), lighting.z, lighting.x, lighting.y, wall_occlusion(in.wall_height));
    lighting = vec4<f32>(lit, 1.0) * lighting.w;
#endif
    return mln_fog_at(mix(color_a, color_b, props.fade) * lighting, in.position.w, in.position.xy);
}
"
    ),
];

/// Plain fragment header and elevation-color helpers.
const PLAIN_FRAGMENT_HEAD: &str = mln_gfx::minify_wgsl!(
    r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
#ifdef PARTIAL_TILE
    @location(8) v_tile_at: vec2<f32>,
#endif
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
"
);

const PLAIN_FRAGMENT_ELEVATION_AND_MAIN: &str = mln_gfx::minify_wgsl!(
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
    let shadow_weight = props.shadow_params.x * shadow_occluded(in.shadow_coord.xyz, props.shadow_params.y, props.shadow_params.z, in.shadow_coord.w > 0.0, true);
#endif
#ifdef PARTIAL_TILE
"
);

const PLAIN_FRAGMENT_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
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
    return mln_fog_at(color, in.position.w, in.position.xy);
}
"
);

const FILL_EXTRUSION_FRAGMENT: &[&str] = &[
    PLAIN_FRAGMENT_HEAD,
    WALL_OCCLUSION,
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    PLAIN_FRAGMENT_ELEVATION_AND_MAIN,
    CLIP_WGSL,
    mln_gfx::minify_wgsl!(
        r"
#endif
#ifdef WALL_OCCLUSION
#ifdef ELEVATION_COLOR
    let base_color = elevation_color(in.elevation, in.run);
"
    ),
    PLAIN_FRAGMENT_TAIL,
];

const FILL_EXTRUSION_UNIFIED_FRAGMENT: &[&str] = &[
    mln_gfx::minify_wgsl!(
        r"
#ifdef DEPTH_ONLY
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
#ifdef PARTIAL_TILE
    @location(8) v_tile_at: vec2<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
#ifdef PARTIAL_TILE
"
    ),
    CLIP_WGSL,
    mln_gfx::minify_wgsl!(
        r"
#endif
    return vec4<f32>(0.0);
}
#else
"
    ),
    PLAIN_FRAGMENT_HEAD,
    WALL_OCCLUSION,
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    PLAIN_FRAGMENT_ELEVATION_AND_MAIN,
    CLIP_WGSL,
    mln_gfx::minify_wgsl!(
        r"
#endif
#ifdef WALL_OCCLUSION
#ifdef ELEVATION_COLOR
    let base_color = select(elevation_color(in.elevation, in.run), in.color, in.color.a > 0.0);
"
    ),
    PLAIN_FRAGMENT_TAIL,
    ENDIF,
];

const DEPTH_ONLY_VERTEX_OUTPUT: &str = mln_gfx::minify_wgsl!(
    r"
struct VertexOutput {
    @builtin(position) @invariant position: vec4<f32>,
#ifdef PARTIAL_TILE
    @location(8) v_tile_at: vec2<f32>,
#endif
};
"
);

/// Coalesces `SOURCE_ROWS` `base` and `height` lookups into a single `row_quad`
/// fetch when both properties live in the same 4-word quad.
const COALESCED_BASE_AND_HEIGHT: &str = mln_gfx::minify_wgsl!(
    r"
#ifdef SOURCE_ROWS
#ifndef HAS_UNIFORM_u_base
#ifndef HAS_UNIFORM_u_height
    let base_off = (drawable.row_layout >> 4u) & 15u;
    let height_off = (drawable.row_layout >> 8u) & 15u;
    let row_base = feature * (drawable.row_layout & 15u);
    let base_quad = row_quad(row_base + (base_off >> 2u));
    let baseValue = base_quad[base_off & 3u];
    var height_quad: vec4<f32>;
    if ((base_off >> 2u) == (height_off >> 2u)) {
        height_quad = base_quad;
    } else {
        height_quad = row_quad(row_base + (height_off >> 2u));
    }
    let heightValue = max(height_quad[height_off & 3u], baseValue);
#else
    let baseValue = row_number(feature, drawable.row_layout, 4u, drawable.base_t);
    let heightValue = max(props.height, baseValue);
#endif
#else
    let baseValue = props.base;
#ifndef HAS_UNIFORM_u_height
    let heightValue = max(row_number(feature, drawable.row_layout, 8u, drawable.height_t), baseValue);
#else
    let heightValue = max(props.height, baseValue);
#endif
#endif
#else
#ifndef HAS_UNIFORM_u_base
    let baseValue = row_number(feature, drawable.row_layout, 4u, drawable.base_t);
#else
    let baseValue = props.base;
#endif
#ifndef HAS_UNIFORM_u_height
    let heightValue = max(row_number(feature, drawable.row_layout, 8u, drawable.height_t), baseValue);
#else
    let heightValue = max(props.height, baseValue);
#endif
#endif
"
);

/// Shading shared by solid surfaces, elevation colors and patterns.
const SHADING: &str = mln_gfx::minify_wgsl!(
    r"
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
"
);

/// `light_at`, the light on a surface at a point of the tile.
const LIGHT_AT: &str = mln_gfx::minify_wgsl!(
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
    let turned = vec3<f32>(-dot(light, east), -dot(light, south), dot(light, up));
    return mix(props.light_position, turned, projection.projection_transition);
#else
    return props.light_position;
#endif
}
"
);

/// `extrusion_shadow_coord`, the vertex shadow coordinate for a fill extrusion
/// surface at its actual elevation.
const EXTRUSION_SHADOW_COORD: &str = mln_gfx::minify_wgsl!(
    r"
fn extrusion_shadow_coord(
    pos: vec2<f32>,
    z: f32,
    ndotl: f32,
    drawable: FillExtrusionDrawableUBO,
    projection: ProjectionUBO,
) -> vec4<f32> {
    let coord = shadow_coord_3d(
        pos,
        z,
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
"
);

const PLAIN_VERTEX_OUTPUT: &str = mln_gfx::minify_wgsl!(
    r"
struct VertexOutput {
    @builtin(position) @invariant position: vec4<f32>,
#ifdef PARTIAL_TILE
    @location(8) v_tile_at: vec2<f32>,
#endif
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
"
);

const PLAIN_LIGHTING_HELPERS: &str = mln_gfx::minify_wgsl!(
    r"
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
    (*out).shadow_coord = extrusion_shadow_coord(pos, worldZ, light.x, drawable, projection);
#endif
}
"
);

const PATTERN_VERTEX_OUTPUT: &str = mln_gfx::minify_wgsl!(
    r"
struct VertexOutput {
    @builtin(position) @invariant position: vec4<f32>,
#ifdef PARTIAL_TILE
    @location(8) v_tile_at: vec2<f32>,
#endif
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
"
);

const PATTERN_LIGHTING_HELPERS: &str = mln_gfx::minify_wgsl!(
    r"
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
"
);

/// The paint values a vertex shader starts from: `baseValue`, `heightValue`,
/// and `opacity`, from feature rows or uniforms.
const BASE_HEIGHT_OPACITY: &str = mln_gfx::minify_wgsl!(
    r"
#ifndef HAS_UNIFORM_u_base
    let baseValue = row_number(in.feature, drawable.row_layout, 4u, drawable.base_t);
#else
    let baseValue = props.base;
#endif

#ifndef HAS_UNIFORM_u_height
    let heightValue = max(row_number(in.feature, drawable.row_layout, 8u, drawable.height_t), baseValue);
#else
    let heightValue = max(props.height, baseValue);
#endif

#ifndef HAS_UNIFORM_u_opacity
    let opacity = clamp(row_number(in.feature, drawable.row_layout, 12u, drawable.opacity_t), 0.0, 1.0) * props.opacity;
    if (opacity <= 0.0) {
        return out;
    }
#else
    let opacity = props.opacity;
#endif
"
);

const ROOF_HEIGHT: &str = mln_gfx::minify_wgsl!(
    r"
#ifndef HAS_UNIFORM_u_roof_height
    // The feature's heights at the zooms its height is mixed from: it has
    // none where either is negative.
    let roof_heights = row_stops(in.feature, drawable.row_layout, 16u);
    let roofHeightLow = select(roof_heights.x, roof_heights.y, drawable.roof_height_t >= 1.0);
    let roofHeightHigh = select(roof_heights.y, roof_heights.x, drawable.roof_height_t <= 0.0);
    let roofHeightValue = select(mix(roofHeightLow, roofHeightHigh, drawable.roof_height_t), -1.0,
                                 min(roofHeightLow, roofHeightHigh) < 0.0);
#else
    let roofHeightValue = props.roof_height;
#endif
    let roofPitchHeight = f32(in.roof.y) / 16.0;
    let roofHeight = min(select(roofHeightValue, roofPitchHeight, roofHeightValue < 0.0),
                         select(max(heightValue - baseValue, 0.0), 0.0, in.roof.y == 0u));
"
);

const ROOF_SURFACE_HEAD: &str = mln_gfx::minify_wgsl!(
    r"
    var roofPos = vec2<f32>(in.pos);
#ifdef PITCHED_ROOFS
"
);

const ROOF_SURFACE_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
    let topValue = heightValue - roofHeight * (1.0 - f32(in.roof.x) / 65535.0);
    let roofSlope = (vec2<f32>(in.roof.zw) - 32768.0) * (roofHeight / (1024.0 * max(roofPitchHeight, 0.0625)));
    let down = (in.decimals_ed.x & 16u) != 0u && roofHeight > 0.0;
    let normal = normalize(vec3<f32>(roofSlope, 1.0)) * select(1.0, -1.0, down);
    if (in.roof.y != 0u && (in.decimals_ed.x & select(4u, 8u, roofHeight == 0.0)) != 0u) {
        roofPos = vec2<f32>(0.0);
    }
#else
    let topValue = heightValue;
    let normal = vec3<f32>(0.0, 0.0, 1.0);
#endif
#ifdef TERRAIN
    let ele = in.ground_height;
    let baseZ = baseValue + ele - select(10.0, 0.0, baseValue != 0.0);
    let heightZ = topValue + ele;
#else
    let ele = 0.0;
    let baseZ = baseValue;
    let heightZ = topValue;
#endif
"
);

const WALL_TOP_HEAD: &str = "#ifdef PITCHED_ROOFS\n";

const WALL_TOP_AND_BODY: &str = mln_gfx::minify_wgsl!(
    r"
    let topValue = heightValue - roofHeight * (1.0 - f32(select(in.roof.z, in.roof.x, in.pos.x == 0)) / 65535.0);
#else
    let topValue = heightValue;
#endif
#ifdef TERRAIN
    let ele = in.ground_height.x;
    let baseZ = baseValue + ele - select(10.0, 0.0, baseValue != 0.0);
    let heightZ = topValue + ele;
#else
    let ele = 0.0;
    let baseZ = baseValue;
    let heightZ = topValue;
#endif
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

#ifdef PARTIAL_TILE
    out.v_tile_at = (at - drawable.tile_part.xy) * drawable.tile_part.zw;
#endif
    out.position = projectTileFor3D(at, z, projectionVector[globalIndex.value]);
#ifdef WALL_OCCLUSION
#ifdef TERRAIN
    out.wall_height = z - select(in.ground_height.z, in.ground_height.y, in.pos.x == 0);
#else
    out.wall_height = z;
#endif
#endif
"
);

const PATTERNS: &str = mln_gfx::minify_wgsl!(
    r"
#ifdef HAS_UNIFORM_u_pattern_from
    let patternFrom = tilePropsVector[globalIndex.value].pattern_from;
#else
    let patternFrom = row_block(in.feature, drawable.row_layout, 20u);
#endif

#ifdef HAS_UNIFORM_u_pattern_to
    let patternTo = tilePropsVector[globalIndex.value].pattern_to;
#else
    let patternTo = row_block(in.feature, drawable.row_layout, 20u);
#endif

#ifdef HAS_UNIFORM_u_pattern_pixel_ratio
    let patternPixelRatios = vec2<f32>(tilePropsVector[globalIndex.value].pixel_ratio_from,
                                       tilePropsVector[globalIndex.value].pixel_ratio_to);
#else
    let patternPixelRatios = vec2<f32>(row_block(in.feature, drawable.row_layout, 24u).x);
#endif
"
);

/// `wall_normal`, the normal at a wall's end from its outline vertex's
/// `decimals_ed.x`: the one the walls there share, or else `own`, the
/// wall's own.
const WALL_NORMAL: &str = mln_gfx::minify_wgsl!(
    r"
fn wall_normal(bits: u32, own: vec2<f32>) -> vec2<f32> {
    if ((bits & 2u) == 0u) {
        return own;
    }
    let angle = f32(bits >> 2u) * (6.28318530718 / 16384.0) - 3.14159265359;
    return vec2<f32>(cos(angle), sin(angle));
}
"
);

const VERTEX_MAIN_HEAD: &str = mln_gfx::minify_wgsl!(
    r"
@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];
"
);

/// The fill extrusion roofs.
pub(crate) const FILL_EXTRUSION: WgslSource = WgslSource {
    vertex: &[
        PLAIN_VERTEX_OUTPUT,
        LIGHT_AT,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        EXTRUSION_SHADOW_COORD,
        ENDIF,
        PLAIN_LIGHTING_HELPERS,
        VERTEX_MAIN_HEAD,
        BASE_HEIGHT_OPACITY,
        ROOF_SURFACE_HEAD,
        ROOF_HEIGHT,
        ROOF_SURFACE_TAIL,
        mln_gfx::minify_wgsl!(
            r"
#ifdef PARTIAL_TILE
    out.v_tile_at = (roofPos - drawable.tile_part.xy) * drawable.tile_part.zw;
#endif
    out.position = projectTileFor3D(roofPos, heightZ, projectionVector[globalIndex.value]);

    // The walls' color, which a roof without one of its own has.
#ifndef HAS_UNIFORM_u_color
#ifdef ELEVATION_COLOR
    var color = row_block(in.feature, drawable.row_layout, 20u);
#else
    var color = row_color(in.feature, drawable.row_layout, 20u, drawable.color_t);
#endif
#else
    var color = props.color;
#endif
    // The roof's color: the layer's, or the feature's. It has one unless
    // the values the color is of are negative.
#ifdef HAS_UNIFORM_u_roof_color
    let roofed = props.roof_color.x >= 0.0;
    let roofColor = props.roof_color;
#else
    let roof_colors = row_color_stops(in.feature, drawable.row_layout, 24u);
    let roofed = (drawable.roof_color_t >= 1.0 || roof_colors.x >= 0.0)
        && (drawable.roof_color_t <= 0.0 || roof_colors.z >= 0.0);
    let roofColor = unpack_mix_color(roof_colors, drawable.roof_color_t);
#endif
#ifndef ELEVATION_COLOR
    if (roofed) {
        color = roofColor;
    }
#endif
    let projection = projectionVector[globalIndex.value];
    let light = light_at(roofPos, projection);
    set_color(&out, color, normal, light, 1.0, baseValue, heightValue, opacity, topValue, drawable.color_t, roofPos, heightZ, drawable, projection);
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
"
        ),
    ],
    fragment: FILL_EXTRUSION_FRAGMENT,
    prelude: &[SHADING],
};

/// The instanced fill extrusion walls.
pub(crate) const FILL_EXTRUSION_INSTANCED: WgslSource = WgslSource {
    vertex: &[
        PLAIN_VERTEX_OUTPUT,
        LIGHT_AT,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        EXTRUSION_SHADOW_COORD,
        ENDIF,
        PLAIN_LIGHTING_HELPERS,
        WALL_NORMAL,
        VERTEX_MAIN_HEAD,
        BASE_HEIGHT_OPACITY,
        WALL_TOP_HEAD,
        ROOF_HEIGHT,
        WALL_TOP_AND_BODY,
        mln_gfx::minify_wgsl!(
            r"
#ifndef HAS_UNIFORM_u_color
#ifdef ELEVATION_COLOR
    let color = row_block(in.feature, drawable.row_layout, 20u);
#else
    let color = row_color(in.feature, drawable.row_layout, 20u, drawable.color_t);
#endif
#else
    let color = props.color;
#endif
    let projection = projectionVector[globalIndex.value];
    let light = light_at(at, projection);
    set_color(&out, color, normal, light, t, baseValue, heightValue, opacity, z - ele, drawable.color_t, at, z, drawable, projection);
    return out;
}
"
        ),
    ],
    fragment: FILL_EXTRUSION_FRAGMENT,
    prelude: &[SHADING],
};

const UNIFIED_OPACITY: &str = mln_gfx::minify_wgsl!(
    r"
#ifndef HAS_UNIFORM_u_opacity
    let opacity = clamp(row_number(feature, drawable.row_layout, 12u, drawable.opacity_t), 0.0, 1.0) * props.opacity;
    if (opacity <= 0.0) {
        return out;
    }
#else
    let opacity = props.opacity;
#endif
"
);

/// Shared projection, `DEPTH_ONLY` early return, wall occlusion, color/roof
/// shading, and `ELEVATION_COLOR` roof override for unified plain shaders.
const UNIFIED_PLAIN_FINISH_HEAD: &str = mln_gfx::minify_wgsl!(
    r"
#ifdef PARTIAL_TILE
    out.v_tile_at = (at - drawable.tile_part.xy) * drawable.tile_part.zw;
#endif
    let projection = projectionVector[globalIndex.value];
    out.position = projectTileFor3D(at, z, projection);
#ifdef DEPTH_ONLY
    return out;
#else
#ifdef WALL_OCCLUSION
#ifdef TERRAIN
    if (is_roof) {
        out.wall_height = 1.0e9;
    } else {
"
);

const UNIFIED_PLAIN_FINISH_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
    }
#else
    out.wall_height = select(z, 1.0e9, is_roof);
#endif
#endif

#ifndef HAS_UNIFORM_u_color
#ifdef ELEVATION_COLOR
    var color = row_block(feature, drawable.row_layout, 20u);
#else
    var color = row_color(feature, drawable.row_layout, 20u, drawable.color_t);
#endif
#else
    var color = props.color;
#endif

    var roofed = false;
    var roofColor = vec4<f32>(0.0);
    if (is_roof) {
#ifdef HAS_UNIFORM_u_roof_color
        roofed = props.roof_color.x >= 0.0;
        roofColor = props.roof_color;
#else
        let roof_colors = row_color_stops(feature, drawable.row_layout, 24u);
        roofed = (drawable.roof_color_t >= 1.0 || roof_colors.x >= 0.0)
            && (drawable.roof_color_t <= 0.0 || roof_colors.z >= 0.0);
        roofColor = unpack_mix_color(roof_colors, drawable.roof_color_t);
#endif
#ifndef ELEVATION_COLOR
        if (roofed) {
            color = roofColor;
        }
#endif
    }

    let light = light_at(at, projection);
    set_color(&out, color, normal, light, t, baseValue, heightValue, opacity, z - ele, drawable.color_t, at, z, drawable, projection);
#ifdef ELEVATION_COLOR
    if (roofed) {
#ifdef WALL_OCCLUSION
        out.color = vec4<f32>(roofColor.rgb, 1.0);
#else
        let roof_light = light_of(normal, light, 1.0, baseValue, heightValue);
        out.color = shade(roofColor, roof_light, opacity, 1.0);
#ifdef SHADOWS
        out.shadow_color = shade(roofColor, vec2<f32>(0.0, roof_light.y), opacity, 1.0);
#endif
#endif
    }
#endif
    return out;
#endif
}
"
);

/// The unified pulled fill extrusion roofs and walls.
pub(crate) const FILL_EXTRUSION_PULLED: WgslSource = WgslSource {
    vertex: &[
        IFDEF_DEPTH_ONLY,
        DEPTH_ONLY_VERTEX_OUTPUT,
        ELSE,
        PLAIN_VERTEX_OUTPUT,
        LIGHT_AT,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        EXTRUSION_SHADOW_COORD,
        ENDIF,
        PLAIN_LIGHTING_HELPERS,
        WALL_NORMAL,
        ENDIF,
        mln_gfx::minify_wgsl!(
            r"
// An optional third word selects a feature row. Both endpoints have the
// same stride even when a layer uses only uniforms.
@vertex
fn main(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance_index: u32) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];

    // Each bucket vertex occupies 5 contiguous indices (`5 * local + slot`):
    // `0..3` are the 4 wall quad corners and `4` is the roof vertex, keeping
    // the index range dense for mobile TBDR GPUs. Bit 30 of `instance_index`
    // selects wide roof-only indexing (`0 + vertex_index`) for oversized
    // polygons.
    let roof_wide = (instance_index & 0x40000000u) != 0u;
    let base_idx = instance_index & 0x3fffffffu;
    let local = select(vertex_index / 5u, vertex_index, roof_wide);
    let slot = select(vertex_index - local * 5u, 4u, roof_wide);
    let is_roof = slot == 4u;
    let idx = base_idx + local;

    let stride = 2u + (drawable.row_layout >> 31u);
    if (idx >= drawable.vertex_count) {
        return out;
    }
    let vertex = stride * idx;
    let pos_word = wallVertices[vertex];
    let p1 = vec2<f32>(f32(i32(pos_word << 16u) >> 16u), f32(i32(pos_word) >> 16u));

#ifdef MLN_PER_VERTEX
    let feature = wallVertices[vertex + 2u];
#endif
"
        ),
        COALESCED_BASE_AND_HEIGHT,
        UNIFIED_OPACITY,
        mln_gfx::minify_wgsl!(
            r"
#ifdef TERRAIN
#ifdef WALL_OCCLUSION
    let ele = wallHeights[2u * idx];
#else
    let ele = wallHeights[idx];
#endif
    let baseZ = baseValue + ele - select(10.0, 0.0, baseValue != 0.0);
    let heightZ = heightValue + ele;
#else
    let ele = 0.0;
    let baseZ = baseValue;
    let heightZ = heightValue;
#endif

    var at: vec2<f32>;
    var t: f32;
#ifndef DEPTH_ONLY
    var normal: vec3<f32>;
    var pos_x = 0u;
#endif
    if (is_roof) {
        at = p1;
        t = 1.0;
#ifndef DEPTH_ONLY
        normal = vec3<f32>(0.0, 0.0, 1.0);
#endif
    } else {
        let dec1 = wallVertices[vertex + 1u] & 0xffffu;
        if ((dec1 & 1u) != 0u || idx + 1u >= drawable.vertex_count) {
            return out;
        }
        let next_pos_word = wallVertices[vertex + stride];
        let p2 = vec2<f32>(f32(i32(next_pos_word << 16u) >> 16u), f32(i32(next_pos_word) >> 16u));
        let corner_x = select(0u, 1u, slot < 2u);
        at = select(p1, p2, corner_x != 0u);
        t = f32(slot & 1u);
#ifndef DEPTH_ONLY
        pos_x = corner_x;
        let next_dec = wallVertices[vertex + stride + 1u] & 0xffffu;
        let edgevector = normalize(p2 - p1);
        let own = vec2<f32>(-edgevector.y, edgevector.x);
        normal = vec3<f32>(select(wall_normal(next_dec, own), wall_normal(dec1, own), corner_x == 0u), 0.0);
#endif
    }

    let z = select(baseZ, heightZ, t > 0.0);
"
        ),
        UNIFIED_PLAIN_FINISH_HEAD,
        mln_gfx::minify_wgsl!(
            "out.wall_height = z - select(wallHeights[2u * idx + 3u], wallHeights[2u * idx + 1u], pos_x == 0u);"
        ),
        UNIFIED_PLAIN_FINISH_TAIL,
    ],
    fragment: FILL_EXTRUSION_UNIFIED_FRAGMENT,
    prelude: &[SHADING],
};

/// The unified vertex-attribute fill extrusion roofs and walls (WebGL 2 / GLES).
pub(crate) const FILL_EXTRUSION_UNIFIED: WgslSource = WgslSource {
    vertex: &[
        IFDEF_DEPTH_ONLY,
        DEPTH_ONLY_VERTEX_OUTPUT,
        ELSE,
        PLAIN_VERTEX_OUTPUT,
        LIGHT_AT,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        EXTRUSION_SHADOW_COORD,
        ENDIF,
        PLAIN_LIGHTING_HELPERS,
        ENDIF,
        mln_gfx::minify_wgsl!(
            r"
@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];
    let packed_normal = u32(in.normal_t.x);
    let feature = u32(in.normal_t.y);
"
        ),
        COALESCED_BASE_AND_HEIGHT,
        UNIFIED_OPACITY,
        mln_gfx::minify_wgsl!(
            r"
    let is_roof = packed_normal == 0u;
    let t = select(f32(packed_normal & 1u), 1.0, is_roof);
#ifndef DEPTH_ONLY
    var normal = vec3<f32>(0.0, 0.0, 1.0);
    if (!is_roof) {
        let py = (f32(packed_normal >> 3u) - 4095.0) / 4095.0;
        let px = (1.0 - abs(py)) * select(1.0, -1.0, (packed_normal & 4u) != 0u);
        normal = vec3<f32>(normalize(vec2<f32>(px, py)), 0.0);
    }
#endif
#ifdef TERRAIN
    let ele = in.ground_height.x;
    let baseZ = baseValue + ele - select(10.0, 0.0, baseValue != 0.0);
    let heightZ = heightValue + ele;
#else
    let ele = 0.0;
    let baseZ = baseValue;
    let heightZ = heightValue;
#endif
    let at = vec2<f32>(in.pos);
    let z = select(baseZ, heightZ, t > 0.0);
"
        ),
        UNIFIED_PLAIN_FINISH_HEAD,
        mln_gfx::minify_wgsl!("out.wall_height = z - in.ground_height.y;"),
        UNIFIED_PLAIN_FINISH_TAIL,
    ],
    fragment: FILL_EXTRUSION_UNIFIED_FRAGMENT,
    prelude: &[SHADING],
};

/// The fill extrusion pattern roofs.
pub(crate) const FILL_EXTRUSION_PATTERN: WgslSource = WgslSource {
    vertex: &[
        WGSL_PATTERN_POS,
        PATTERN_VERTEX_OUTPUT,
        LIGHT_AT,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        EXTRUSION_SHADOW_COORD,
        ENDIF,
        PATTERN_LIGHTING_HELPERS,
        VERTEX_MAIN_HEAD,
        BASE_HEIGHT_OPACITY,
        PATTERNS,
        ROOF_SURFACE_HEAD,
        ROOF_HEIGHT,
        ROOF_SURFACE_TAIL,
        mln_gfx::minify_wgsl!(
            r"
#ifdef PARTIAL_TILE
    out.v_tile_at = (roofPos - drawable.tile_part.xy) * drawable.tile_part.zw;
#endif
    out.position = projectTileFor3D(roofPos, heightZ, projectionVector[globalIndex.value]);

    let projection = projectionVector[globalIndex.value];
    let light = light_at(roofPos, projection);
    out.lighting = lighting_of(normal, light, 1.0, baseValue, heightValue, opacity);
#ifdef WALL_OCCLUSION
    out.wall_height = 1.0e9;
#endif
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
    out.shadow_lighting = lighting_of(normal, vec3<f32>(0.0), 1.0, baseValue, heightValue, opacity);
#endif
    out.shadow_coord = extrusion_shadow_coord(roofPos, heightZ, clamp(dot(normal, light), 0.0, 1.0), drawable, projection);
#endif
    set_pattern(&out, drawable, patternFrom, patternTo, patternPixelRatios, roofPos);
    return out;
}
"
        ),
    ],
    fragment: FILL_EXTRUSION_PATTERN_FRAGMENT,
    prelude: &[SHADING],
};

/// The instanced fill extrusion pattern walls.
pub(crate) const FILL_EXTRUSION_PATTERN_INSTANCED: WgslSource = WgslSource {
    vertex: &[
        WGSL_PATTERN_POS,
        PATTERN_VERTEX_OUTPUT,
        LIGHT_AT,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        EXTRUSION_SHADOW_COORD,
        ENDIF,
        PATTERN_LIGHTING_HELPERS,
        WALL_NORMAL,
        VERTEX_MAIN_HEAD,
        BASE_HEIGHT_OPACITY,
        PATTERNS,
        WALL_TOP_HEAD,
        ROOF_HEIGHT,
        WALL_TOP_AND_BODY,
        mln_gfx::minify_wgsl!(
            r"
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
    out.shadow_coord = extrusion_shadow_coord(at, z, clamp(dot(normal, light), 0.0, 1.0), drawable, projection);
#endif
    set_pattern(&out, drawable, patternFrom, patternTo, patternPixelRatios, vec2<f32>(edgedistance, z * drawable.height_factor));
    return out;
}
"
        ),
    ],
    fragment: FILL_EXTRUSION_PATTERN_FRAGMENT,
    prelude: &[SHADING],
};

/// The ground's occlusion around the walls: an instance is a wall, as the
/// instanced walls', and draws a quad that lies on the ground and reaches
/// the ground occlusion's radius past the wall, on both sides and beyond
/// both ends. A fragment is as dark as it is near the wall; the resolve
/// variant (`OCCLUSION_RESOLVE`) draws the same quads onto the frame, which
/// darkens by what the first drew into the layer's target at its pixel.
pub(crate) const FILL_EXTRUSION_GROUND_OCCLUSION: WgslSource = WgslSource {
    vertex: &[
        mln_gfx::minify_wgsl!(
            r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
#ifdef PARTIAL_TILE
    @location(8) v_tile_at: vec2<f32>,
#endif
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
"
        ),
        BASE_HEIGHT_OPACITY,
        mln_gfx::minify_wgsl!(
            r"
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
#ifdef PARTIAL_TILE
    out.v_tile_at = (at - drawable.tile_part.xy) * drawable.tile_part.zw;
#endif
    out.position = projectTileFor3D(at, 0.0, projectionVector[globalIndex.value]);

#ifndef OCCLUSION_RESOLVE
    // Along the wall from its first end and across it, in radii, then the
    // wall's length in radii and how much it darkens the ground at it.
    out.from_wall = vec2<f32>(mix(-1.0, span / reach + 1.0, end), side);
    out.wall = vec2<f32>(span / reach, strength);
#endif
    return out;
}
"
        ),
    ],
    fragment: &[
        mln_gfx::minify_wgsl!(
            r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
#ifdef PARTIAL_TILE
    @location(8) v_tile_at: vec2<f32>,
#endif
#ifndef OCCLUSION_RESOLVE
    @location(0) from_wall: vec2<f32>,
    @location(1) @interpolate(flat) wall: vec2<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
"
        ),
        IFDEF_PARTIAL_TILE,
        CLIP_WGSL,
        ENDIF,
        mln_gfx::minify_wgsl!(
            r"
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
"
        ),
    ],
    prelude: &[],
};
