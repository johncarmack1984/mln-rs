//! The GLSL (for Vulkan, OpenGL, and OpenGL ES) of the lines'
//! programs.

use mln_engine::draw::shadow::glsl::{ENDIF, IFDEF_SHADOWS, SHADOW_PROJECT, SHADOW_SAMPLE};
use mln_gfx::shaders::block::{Block, UniformBlock};
use mln_gfx::shaders::source::Precision::{self, Low, Medium};
use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSection, GlslSource};

use super::ubo::{
    LineDrawableUBO, LineEvaluatedPropsUBO, LinePatternDrawableUBO, LinePatternTilePropsUBO, LineSDFDrawableUBO,
};
use crate::layers::tile_coverage::CLIP_GLSL;

/// The precisions of the members of the lines' evaluated properties.
const LINE_PROPS: [(&Block, Precision, &[&str]); 2] = [
    (LineEvaluatedPropsUBO::BLOCK, Medium, &["gapwidth", "width"]),
    (LineEvaluatedPropsUBO::BLOCK, Low, &["blur", "opacity", "offset", "floorwidth"]),
];

/// The precisions of the plain and gradient lines' values.
const LINE_DECLARATIONS: GlslEsDeclarations = GlslEsDeclarations {
    members: &[
        (LineDrawableUBO::BLOCK, Medium, &["ratio"]),
        (LineDrawableUBO::BLOCK, Low, &["color_t", "blur_t", "opacity_t", "gapwidth_t", "offset_t", "width_t"]),
        LINE_PROPS[0],
        LINE_PROPS[1],
    ],
    highp_samplers: &["feature_rows"],
    ..GlslEsDeclarations::DEFAULT
};

/// The precisions of the pattern lines' values.
const LINE_PATTERN_DECLARATIONS: GlslEsDeclarations = GlslEsDeclarations {
    members: &[
        (LinePatternDrawableUBO::BLOCK, Medium, &["ratio"]),
        (
            LinePatternDrawableUBO::BLOCK,
            Low,
            &[
                "blur_t",
                "opacity_t",
                "gapwidth_t",
                "offset_t",
                "width_t",
                "pattern_from_t",
                "pattern_to_t",
                "floorwidth_t",
            ],
        ),
        (LinePatternTilePropsUBO::BLOCK, Medium, &["scale"]),
        LINE_PROPS[0],
        LINE_PROPS[1],
    ],
    highp_samplers: &["feature_rows"],
    ..GlslEsDeclarations::DEFAULT
};

/// The precisions of the members of the dashed lines' draws.
const LINE_SDF_DRAWABLE: [(&Block, Precision, &[&str]); 2] = [
    (LineSDFDrawableUBO::BLOCK, Medium, &["ratio"]),
    (
        LineSDFDrawableUBO::BLOCK,
        Low,
        &["color_t", "blur_t", "opacity_t", "gapwidth_t", "offset_t", "width_t", "floorwidth_t"],
    ),
];

/// The precisions of the dashed and dashed-gradient lines' values.
const LINE_SDF_DECLARATIONS: GlslEsDeclarations = GlslEsDeclarations {
    members: &[LINE_SDF_DRAWABLE[0], LINE_SDF_DRAWABLE[1], LINE_PROPS[0], LINE_PROPS[1]],
    highp_samplers: &["feature_rows"],
    ..GlslEsDeclarations::DEFAULT
};

/// The line programs' `LINE_NORMAL_SCALE`.
const LINE_CONSTANTS: GlslSection = mln_gfx::glsl_section!(
    r#"
// The maximum allowed miter limit is 2.0 at the moment. The extrude normal is stored
// in a byte (-128..127). We scale regular normals up to length 63, but there are also
// "special" normals that have a bigger length (of up to 126 in this case).
#define LINE_NORMAL_SCALE (1.0 / 63.0)

"#
);

/// Receiver derivatives must precede tile/antimeridian/depth discards.
const SAMPLE_LINE_SHADOW: GlslSection = mln_gfx::glsl_section!(
    r"
#ifdef PROJECTION_GLOBE
    highp float ndotl = mln_globe_ndotl(v_globe_normal);
#else
    highp float ndotl = paintParams.light_ambient.w;
#endif
#ifdef SHADOWS
    highp float shadow_occlusion = shadow_occluded(v_shadow_coord, shadow.depth_bias, shadow.penumbra, ndotl > 0.0, true);
#endif
"
);

const FINISH_RAISED_LINE_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"
#if defined(TILE_CLIP) && !defined(PROJECTION_GLOBE)
    // Shift the half-open tile box [0, 8192) by 0.01 px via fwidth so pixel
    // centers on a tile seam land on the right/bottom tile rather than both
    // tiles discarding on f32 interpolation noise.
    highp vec4 tile_clip_eps = fwidth(v_tile_clip) * 0.01;
    if (v_tile_clip.x < -tile_clip_eps.x || v_tile_clip.y <= tile_clip_eps.y
        || v_tile_clip.z < -tile_clip_eps.z || v_tile_clip.w <= tile_clip_eps.w) {
        discard;
    }
#endif
#ifdef LINE_HEIGHT"
);

/// Depth needs paint and coverage only. Shade surviving color fragments.
const FINISH_RAISED_LINE_TAIL: GlslSection = mln_gfx::glsl_section!(
    r"
    // Depth is binary. Keep opaque paint inside the half-coverage
    // contour, including dash edges.
    if (props.line_pass != 0u) {
        if (opacity < 1.0 || color.a < 1.0 || alpha < 0.5) {
            discard;
        }
        fragColor = vec4(0.0);
        return;
    }
#endif
    highp vec4 surface = color * (alpha * opacity);
    highp vec4 lighting = mln_light(surface, ndotl, props.lighting_mix);
#ifdef SHADOWS
    highp vec3 indirect = mln_light(surface, ndotl * (1.0 - shadow.intensity), 1.0).rgb;
    highp vec3 shadowed = mix(surface.rgb * (1.0 - shadow.ground_darkening), indirect, props.lighting_mix);
    lighting.rgb = mix(lighting.rgb, shadowed, shadow_occlusion);
#endif
    fragColor = mln_fog(lighting, gl_FragCoord.w);
#ifdef LINE_HEIGHT
    fragColor *= props.raised_opacity;
#endif
}
"
);

const LINE_RIGHT: GlslSection = mln_gfx::glsl_section!(
    r"
// Project the incoming and outgoing tangents before choosing a join.
// Homogeneous differences preserve direction across the camera plane.
vec3 line_right(vec4 at, vec4 before, vec4 after, vec2 units, float side, float turn, float min_cos, vec2 lengths, float focal) {
    // Which way a point moves, however far it goes, even from behind the camera.
    vec2 arrives = (at.xy * before.w - before.xy * at.w) * units;
    vec2 leaves = (after.xy * at.w - at.xy * after.w) * units;
    float shortest = 1e-4 * at.w * at.w;
    if (length(leaves) <= shortest) {
        leaves = length(arrives) > shortest ? arrives : vec2(1.0, 0.0);
    }
    if (length(arrives) <= shortest) {
        arrives = leaves;
    }
    vec2 per_pixel = lengths * focal * at.w / max(vec2(length(arrives), length(leaves)), vec2(shortest, shortest));
    arrives = normalize(arrives);
    leaves = normalize(leaves);
    float cos_angle = dot(arrives, leaves);
    float cos_half_angle = sqrt(max(0.5 + 0.5 * cos_angle, 0.0));
    vec2 way = (arrives + leaves) / max(2.0 * cos_half_angle * cos_half_angle, 1e-6);
    float sin_angle = arrives.x * leaves.y - arrives.y * leaves.x;
    if (cos_half_angle < (sin_angle * side > 0.0 ? 0.5 : min_cos)) {
        float angle = atan(sin_angle, cos_angle) * turn;
        way = vec2(arrives.x * cos(angle) - arrives.y * sin(angle), arrives.x * sin(angle) + arrives.y * cos(angle));
    }
    vec2 right = vec2(-way.y, way.x);
    float along = mix(dot(right, arrives) * per_pixel.x, dot(right, leaves) * per_pixel.y, turn);
    return vec3(right, along);
}
"
);

const PROJECT_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"

    // x is 1 if it's a round cap, 0 otherwise
    // y is 1 if the normal points up, and -1 if it points down
    // We store these in the least significant bit of a_pos_normal
    mediump vec2 normal = pos_normal - 2.0 * pos;
    normal.y = normal.y * 2.0 - 1.0;
    v_normal = normal;

    float halfwidth = width / 2.0;

    float inset = gapwidth + (gapwidth > 0.0 ? ANTIALIASING : 0.0);
    float outset = gapwidth + halfwidth * (gapwidth > 0.0 ? 2.0 : 1.0) + (halfwidth == 0.0 ? 0.0 : ANTIALIASING);

"
);

const PROJECT_MAP: GlslSection = mln_gfx::glsl_section!(
    r"
    vec2 a_extrude = vec2(a_data.xy);
    // Scale the extrusion vector down to a normal and then up by the line width
    // of this vertex.
    mediump vec2 dist = outset * a_extrude * LINE_NORMAL_SCALE;

    // Offset the line to the side: along the miter vector of a join, which
    // every vertex of the join shares, and the vertex's normal elsewhere.
    mediump vec2 offset2 = offset * vec2(a_data.zw) * LINE_NORMAL_SCALE * normal.y;

    mediump float ratio = MLN_drawableVector_ratio;
#ifdef PROJECTION_GLOBE
    float adjustedThickness = projectLineThickness(pos.y);
    vec2 extrudedPos = pos + (offset2 + dist) / ratio * adjustedThickness;
    vec4 clip_pos;
#ifdef LINE_HEIGHT
    vec4 projected_no_extrude = projectTileFor3D(pos + offset2 / ratio * adjustedThickness, a_height);
    clip_pos = projectTileFor3D(extrudedPos, a_height);
#else
    vec4 projected_no_extrude = projectTile(pos + offset2 / ratio * adjustedThickness);
    clip_pos = projectTile(extrudedPos);
#endif
    v_tile_x = antimeridianClipX(extrudedPos);
    v_globe_normal = globeSurfaceNormal(extrudedPos, vec2(0.0, 0.0));
    vec4 projected_extrude = clip_pos - projected_no_extrude;
#else
    highp float adjustedThickness = 1.0;
    vec4 projected_extrude = MLN_PROJECTION_matrix * vec4(dist / ratio, 0.0, 0.0);
#ifdef LINE_HEIGHT
    vec2 extrudedPos = pos + (offset2 + dist) / ratio;
    vec4 clip_pos = MLN_PROJECTION_matrix * vec4(pos + offset2 / ratio, a_height, 1.0) + projected_extrude;
#else
    vec4 clip_pos = applyLayerDepth(MLN_PROJECTION_matrix * vec4(pos + offset2 / ratio, 0.0, 1.0) + projected_extrude);
#endif
#ifdef TILE_CLIP
    highp vec2 d_clip = (offset2 + dist) / ratio + MLN_PROJECTION_translate;
    v_tile_clip = vec4(pos.x + d_clip.x, (8192.0 - pos.x) - d_clip.x, pos.y + d_clip.y, (8192.0 - pos.y) - d_clip.y);
#endif
#endif
"
);

const PROJECT_VIEWPORT: GlslSection = mln_gfx::glsl_section!(
    r"
    vec4 center = projectTileFor3D(pos, a_heights.y);
    vec4 before = projectTileFor3D(vec2(a_neighbors.xy), a_heights.x);
    vec4 after = projectTileFor3D(vec2(a_neighbors.zw), a_heights.z);
    highp float turn = float(a_join_data.w) / 63.0;
    highp float threshold = float(a_join_data.y) / 65534.0;
    vec2 lengths = a_lengths;
    vec3 sideways = line_right(center, before, after, paintParams.units_to_pixels, -normal.y, turn, threshold, lengths, paintParams.camera_to_center_distance);
    vec2 right = sideways.xy;
    vec2 dist = outset * (-normal.y * right + vec2(right.y, -right.x) * (float(a_join_data.z) - 1.0));
    vec2 to_clip = paintParams.camera_to_center_distance / paintParams.units_to_pixels;
    vec4 projected_extrude = vec4(dist * to_clip, 0.0, 0.0);
    vec4 clip_pos = center + vec4(-offset * right * to_clip, 0.0, 0.0) + projected_extrude;
    vec2 extrudedPos = pos;
#ifdef PROJECTION_GLOBE
    v_tile_x = antimeridianClipX(pos);
    v_globe_normal = globeSurfaceNormal(pos, vec2(0.0, 0.0));
#elif defined(TILE_CLIP)
    v_tile_clip = vec4(4096.0);
#endif
"
);

const PROJECT_TAIL: GlslSection = mln_gfx::glsl_section!(
    r"
#ifdef LINE_HEIGHT
    v_tile_at = (extrudedPos - MLN_drawableVector_tile_part.xy) * MLN_drawableVector_tile_part.zw;
#ifdef PROJECTION_GLOBE
    clip_pos = vec4(clip_pos.xy, min(clip_pos.z, clip_pos.w * 0.999999), clip_pos.w);
#endif
    // Preserve the projected footprint of casters above the shadow volume.
    if (props.line_pass == 2u) {
#ifdef MLN_GL
        clip_pos = vec4(clip_pos.xy, max(clip_pos.z, -clip_pos.w), clip_pos.w);
#else
        clip_pos = vec4(clip_pos.xy, max(clip_pos.z, 0.0), clip_pos.w);
#endif
    }
#endif
    gl_Position = clip_pos;
#ifdef SHADOWS
    v_shadow_coord = shadow_coord_3d(
#ifdef LINE_HEIGHT
        extrudedPos, a_height,
#else
        pos, 0.0,
#endif
        MLN_drawableVector_shadow_flat, shadow.flat_z, MLN_drawableVector_shadow_globe.xyz,
        shadow.row0.xyz, shadow.row1.xyz, shadow.row2.xyz);
#endif

    // calculate how much the perspective view squishes or stretches the extrude
    float extrude_length_without_perspective = length(dist);
    float extrude_length_with_perspective = length(projected_extrude.xy / clip_pos.w * paintParams.units_to_pixels);
    if (props.line_pass == 2u) {
        extrude_length_with_perspective = extrude_length_without_perspective;
    }
    v_gamma_scale = extrude_length_without_perspective / extrude_length_with_perspective;

    v_width2 = vec2(outset, inset);
"
);

const DISTANCE_MAP: GlslSection =
    mln_gfx::glsl_section!("    highp float linesofar = a_path.x - offset * a_path.y * adjustedThickness / ratio;\n");
const DISTANCE_VIEWPORT: GlslSection =
    mln_gfx::glsl_section!("    highp float linesofar = a_path.x + (-normal.y * outset - offset) * sideways.z;\n");

const CLOSE_BRACE: GlslSection = mln_gfx::glsl_section!("}\n");

const LINE_VERTEX_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"

MLN_LOC(0) out vec2 v_normal;
MLN_LOC(1) out vec2 v_width2;
MLN_LOC(2) out float v_gamma_scale;

#ifdef LINE_GRADIENT
MLN_LOC(3) out highp vec2 v_uv;
#else
#if !defined(HAS_UNIFORM_u_color)
MLN_LOC(3) out highp vec4 v_color;
#endif
#endif

#if !defined(HAS_UNIFORM_u_blur)
MLN_LOC(4) out lowp float v_blur;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(5) out lowp float v_opacity;
#endif

#ifdef PROJECTION_GLOBE
MLN_LOC(6) out highp float v_tile_x;
MLN_LOC(7) out highp vec3 v_globe_normal;
#elif defined(TILE_CLIP)
MLN_LOC(6) out highp vec4 v_tile_clip;
#endif

#ifdef LINE_HEIGHT
MLN_LOC(8) out highp vec2 v_tile_at;
#endif
#ifdef SHADOWS
MLN_LOC(9) out highp vec3 v_shadow_coord;
#endif

void main() {
#ifdef LINE_GRADIENT
    // Along the row of the tile's color ramp that covers the clipped line.
    v_uv = vec2(a_progress.x, (a_progress.y + 0.5) / MLN_drawableVector_ramp_height);
#else
#ifndef HAS_UNIFORM_u_color
    v_color = row_color(uint(a_feature), MLN_drawableVector_row_layout, 28u, MLN_drawableVector_color_t);
#endif
#endif

#ifndef HAS_UNIFORM_u_blur
    v_blur = row_number(uint(a_feature), MLN_drawableVector_row_layout, 4u, MLN_drawableVector_blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    v_opacity = row_number(uint(a_feature), MLN_drawableVector_row_layout, 8u, MLN_drawableVector_opacity_t);
#endif

    mediump float gapwidth;
#ifndef HAS_UNIFORM_u_gapwidth
    gapwidth = row_number(uint(a_feature), MLN_drawableVector_row_layout, 12u, MLN_drawableVector_gapwidth_t) / 2.0;
#else
    gapwidth = props.gapwidth / 2.0;
#endif

    lowp float offset;
#ifndef HAS_UNIFORM_u_offset
    offset = row_number(uint(a_feature), MLN_drawableVector_row_layout, 16u, MLN_drawableVector_offset_t) * -1.0;
#else
    offset = props.offset * -1.0;
#endif

    mediump float width;
#ifndef HAS_UNIFORM_u_width
    width = row_number(uint(a_feature), MLN_drawableVector_row_layout, 20u, MLN_drawableVector_width_t);
#else
    width = props.width;
#endif

    // the distance over which the line edge fades out.
    // Retina devices need a smaller distance to avoid aliasing.
    float ANTIALIASING = 1.0 / paintParams.pixel_ratio / 2.0;

    vec2 pos_normal = vec2(a_pos_normal);
    vec2 pos = floor(pos_normal * 0.5);"
);

const LINE_FRAGMENT: &[GlslSection] = &[
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    mln_gfx::glsl_section!(
        r"

MLN_LOC(0) in vec2 v_normal;
MLN_LOC(1) in vec2 v_width2;
MLN_LOC(2) in float v_gamma_scale;

#ifdef LINE_GRADIENT
MLN_LOC(3) in highp vec2 v_uv;
#else
#if !defined(HAS_UNIFORM_u_color)
MLN_LOC(3) in highp vec4 v_color;
#endif
#endif

#if !defined(HAS_UNIFORM_u_blur)
MLN_LOC(4) in lowp float v_blur;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(5) in lowp float v_opacity;
#endif

#ifdef PROJECTION_GLOBE
MLN_LOC(6) in highp float v_tile_x;
MLN_LOC(7) in highp vec3 v_globe_normal;
#elif defined(TILE_CLIP)
MLN_LOC(6) in highp vec4 v_tile_clip;
#endif

#ifdef LINE_HEIGHT
MLN_LOC(8) in highp vec2 v_tile_at;
#endif
#ifdef SHADOWS
MLN_LOC(9) in highp vec3 v_shadow_coord;
#endif

void main() {"
    ),
    SAMPLE_LINE_SHADOW,
    mln_gfx::glsl_section!(
        r"
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(v_tile_x)) {
        discard;
    }
#endif

    highp vec4 color;
#ifdef LINE_GRADIENT
    color = texture(u_color_ramp, v_uv);
#else
#ifdef HAS_UNIFORM_u_color
    color = props.color;
#else
    color = v_color;
#endif
#endif

    lowp float blur;
#ifdef HAS_UNIFORM_u_blur
    blur = props.blur;
#else
    blur = v_blur;
#endif

    lowp float opacity;
#ifdef HAS_UNIFORM_u_opacity
    opacity = props.opacity;
#else
    opacity = v_opacity;
#endif

    // Calculate the distance of the pixel from the line in pixels.
    float dist = length(v_normal) * v_width2.s;

    // Calculate the antialiasing fade factor. This is either when fading in
    // the line in case of an offset line (v_width2.t) or when fading out
    // (v_width2.s)
    float blur2 = (blur + 1.0 / paintParams.pixel_ratio) * v_gamma_scale;
    float alpha = clamp(min(dist - (v_width2.t - blur2), v_width2.s - dist) / blur2, 0.0, 1.0);

"
    ),
    FINISH_RAISED_LINE_HEAD,
    CLIP_GLSL,
    FINISH_RAISED_LINE_TAIL,
];

pub(crate) const LINE: GlslSource = GlslSource {
    vertex: &[
        LINE_CONSTANTS,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        LINE_VERTEX_HEAD,
        PROJECT_HEAD,
        PROJECT_MAP,
        PROJECT_TAIL,
        CLOSE_BRACE,
    ],
    fragment: LINE_FRAGMENT,
};

pub(crate) const LINE_VIEWPORT: GlslSource = GlslSource {
    vertex: &[LINE_CONSTANTS, LINE_RIGHT, LINE_VERTEX_HEAD, PROJECT_HEAD, PROJECT_VIEWPORT, PROJECT_TAIL, CLOSE_BRACE],
    fragment: LINE_FRAGMENT,
};

pub(crate) const LINE_ES: GlslEsSource = LINE.es(&LINE_DECLARATIONS);
pub(crate) const LINE_VIEWPORT_ES: GlslEsSource = LINE_VIEWPORT.es(&LINE_DECLARATIONS);

const LINE_PHASE: GlslSection = mln_gfx::glsl_section!(
    r"
// Each block holds 256 * 256 tile units. Reduce between multiplies
// to keep the fractional repeat at high zoom.
highp float line_phase(highp float blocks, highp float period) {
    if (blocks == 0.0 || period <= 0.0) { return 0.0; }
    highp float part = mod(blocks, period) * 256.0;
    return mod(mod(part, period) * 256.0, period) / period;
}
"
);

const LINE_PATTERN_VERTEX_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"

MLN_LOC(0) out vec2 v_normal;
MLN_LOC(1) out vec2 v_width2;
MLN_LOC(2) out float v_gamma_scale;
MLN_LOC(3) out float v_linesofar;
MLN_LOC(13) flat out highp float v_blocks;

#if !defined(HAS_UNIFORM_u_blur)
MLN_LOC(4) out lowp float v_blur;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(5) out lowp float v_opacity;
#endif

#if !defined(HAS_UNIFORM_u_pattern_from)
MLN_LOC(6) flat out highp vec4 v_pattern_from;
#endif

#if !defined(HAS_UNIFORM_u_pattern_to)
MLN_LOC(7) flat out highp vec4 v_pattern_to;
#endif
#if !defined(HAS_UNIFORM_u_width)
MLN_LOC(8) out float v_floorwidth;
#endif

#ifdef PROJECTION_GLOBE
MLN_LOC(9) out highp float v_tile_x;
MLN_LOC(10) out highp vec3 v_globe_normal;
#elif defined(TILE_CLIP)
MLN_LOC(9) out highp vec4 v_tile_clip;
#endif

#ifdef LINE_HEIGHT
MLN_LOC(11) out highp vec2 v_tile_at;
#endif
#ifdef SHADOWS
MLN_LOC(12) out highp vec3 v_shadow_coord;
#endif

void main() {
#ifndef HAS_UNIFORM_u_blur
    v_blur = row_number(uint(a_feature), MLN_drawableVector_row_layout, 4u, MLN_drawableVector_blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    v_opacity = row_number(uint(a_feature), MLN_drawableVector_row_layout, 8u, MLN_drawableVector_opacity_t);
#endif

    mediump float gapwidth;
#ifndef HAS_UNIFORM_u_gapwidth
    gapwidth = row_number(uint(a_feature), MLN_drawableVector_row_layout, 12u, MLN_drawableVector_gapwidth_t) / 2.0;
#else
    gapwidth = props.gapwidth / 2.0;
#endif

    lowp float offset;
#ifndef HAS_UNIFORM_u_offset
    offset = row_number(uint(a_feature), MLN_drawableVector_row_layout, 16u, MLN_drawableVector_offset_t) * -1.0;
#else
    offset = props.offset * -1.0;
#endif

    mediump float width;
#ifndef HAS_UNIFORM_u_width
    width = row_number(uint(a_feature), MLN_drawableVector_row_layout, 20u, MLN_drawableVector_width_t);
#else
    width = props.width;
#endif

#ifndef HAS_UNIFORM_u_pattern_from
    v_pattern_from = row_block(uint(a_feature), MLN_drawableVector_row_layout, 28u);
#endif

#ifndef HAS_UNIFORM_u_pattern_to
    v_pattern_to = row_block(uint(a_feature), MLN_drawableVector_row_layout, 28u);
#endif
#ifndef HAS_UNIFORM_u_width
    v_floorwidth = row_number(uint(a_feature), MLN_drawableVector_row_layout, 20u, MLN_drawableVector_floorwidth_t);
#endif

    // the distance over which the line edge fades out.
    // Retina devices need a smaller distance to avoid aliasing.
    float ANTIALIASING = 1.0 / paintParams.pixel_ratio / 2.0;

    vec2 pos_normal = vec2(a_pos_normal);
    vec2 pos = floor(pos_normal * 0.5);"
);

const LINE_PATTERN_VERTEX_TAIL: GlslSection = mln_gfx::glsl_section!(
    r"
    v_blocks = a_path.z;
    v_linesofar = linesofar;
}
"
);

const LINE_PATTERN_FRAGMENT: &[GlslSection] = &[
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    LINE_PHASE,
    mln_gfx::glsl_section!(
        r"#ifdef GL_ES
precision highp float;
#endif

MLN_LOC(0) in vec2 v_normal;
MLN_LOC(1) in vec2 v_width2;
MLN_LOC(2) in float v_gamma_scale;
MLN_LOC(3) in float v_linesofar;
MLN_LOC(13) flat in highp float v_blocks;

#if !defined(HAS_UNIFORM_u_blur)
MLN_LOC(4) in lowp float v_blur;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(5) in lowp float v_opacity;
#endif

#if !defined(HAS_UNIFORM_u_pattern_from)
MLN_LOC(6) flat in highp vec4 v_pattern_from;
#endif

#if !defined(HAS_UNIFORM_u_pattern_to)
MLN_LOC(7) flat in highp vec4 v_pattern_to;
#endif
#if !defined(HAS_UNIFORM_u_width)
MLN_LOC(8) in float v_floorwidth;
#endif

#ifdef PROJECTION_GLOBE
MLN_LOC(9) in highp float v_tile_x;
MLN_LOC(10) in highp vec3 v_globe_normal;
#elif defined(TILE_CLIP)
MLN_LOC(9) in highp vec4 v_tile_clip;
#endif

#ifdef LINE_HEIGHT
MLN_LOC(11) in highp vec2 v_tile_at;
#endif
#ifdef SHADOWS
MLN_LOC(12) in highp vec3 v_shadow_coord;
#endif

void main() {"
    ),
    SAMPLE_LINE_SHADOW,
    mln_gfx::glsl_section!(
        r"
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(v_tile_x)) {
        discard;
    }
#endif

    lowp float blur;
#ifdef HAS_UNIFORM_u_blur
    blur = props.blur;
#else
    blur = v_blur;
#endif

    lowp float opacity;
#ifdef HAS_UNIFORM_u_opacity
    opacity = props.opacity;
#else
    opacity = v_opacity;
#endif

    highp vec4 pattern_from;
#ifdef HAS_UNIFORM_u_pattern_from
    pattern_from = MLN_tilePropsVector_pattern_from;
#else
    pattern_from = v_pattern_from;
#endif

    highp vec4 pattern_to;
#ifdef HAS_UNIFORM_u_pattern_to
    pattern_to = MLN_tilePropsVector_pattern_to;
#else
    pattern_to = v_pattern_to;
#endif

    vec2 pattern_tl_a = pattern_from.xy;
    vec2 pattern_br_a = pattern_from.zw;
    vec2 pattern_tl_b = pattern_to.xy;
    vec2 pattern_br_b = pattern_to.zw;

    vec4 tile_scale = MLN_tilePropsVector_scale;
    float tileZoomRatio = tile_scale.x;
    float fromScale = tile_scale.y;
    float toScale = tile_scale.z;
    float fade = tile_scale.w;

    // A line pattern stretches its height to `floorwidth` and keeps its aspect
    // ratio along the line, so any image pixel ratio cancels out.
    vec2 display_size_a = pattern_br_a - pattern_tl_a;
    vec2 display_size_b = pattern_br_b - pattern_tl_b;

    vec2 pattern_size_a = vec2(display_size_a.x * fromScale / tileZoomRatio, display_size_a.y);
    vec2 pattern_size_b = vec2(display_size_b.x * toScale / tileZoomRatio, display_size_b.y);

    float floorwidth;
#if defined(HAS_UNIFORM_u_width)
    floorwidth = props.floorwidth;
#else
    floorwidth = v_floorwidth;
#endif
    float aspect_a = display_size_a.y / floorwidth;
    float aspect_b = display_size_b.y / floorwidth;

    // Calculate the distance of the pixel from the line in pixels.
    float dist = length(v_normal) * v_width2.x;

    // Calculate the antialiasing fade factor. This is either when fading in
    // the line in case of an offset line (v_width2.y) or when fading out
    // (v_width2.x)
    float blur2 = (blur + 1.0 / paintParams.pixel_ratio) * v_gamma_scale;
    float alpha = clamp(min(dist - (v_width2.y - blur2), v_width2.x - dist) / blur2, 0.0, 1.0);

    float y = 0.5 * v_normal.y + 0.5;

    vec2 texel_size = 1.0 / MLN_tilePropsVector_texsize;
    vec2 half_texel = 0.5 * texel_size;
    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    vec4 color_a = vec4(0.0);
    if (fade < 1.0) {
        float phase_a = line_phase(v_blocks, pattern_size_a.x / max(aspect_a, 1e-6));
        float x_a = mod(v_linesofar / pattern_size_a.x * aspect_a + phase_a, 1.0);
        highp vec2 pos_a = atlas_pos((pattern_tl_a - 1.0) * texel_size, (pattern_br_a - pattern_tl_a + 2.0) * texel_size * vec2(x_a, y));
        pos_a = clamp(pos_a, (pattern_tl_a - 1.0) * texel_size + half_texel, (pattern_br_a + 1.0) * texel_size - half_texel);
        color_a = texture(u_image, pos_a);
    }
    vec4 color_b = vec4(0.0);
    if (fade > 0.0) {
        float phase_b = line_phase(v_blocks, pattern_size_b.x / max(aspect_b, 1e-6));
        float x_b = mod(v_linesofar / pattern_size_b.x * aspect_b + phase_b, 1.0);
        highp vec2 pos_b = atlas_pos((pattern_tl_b - 1.0) * texel_size, (pattern_br_b - pattern_tl_b + 2.0) * texel_size * vec2(x_b, y));
        pos_b = clamp(pos_b, (pattern_tl_b - 1.0) * texel_size + half_texel, (pattern_br_b + 1.0) * texel_size - half_texel);
        color_b = texture(u_image, pos_b);
    }

    vec4 color = mix(color_a, color_b, fade);

"
    ),
    FINISH_RAISED_LINE_HEAD,
    CLIP_GLSL,
    FINISH_RAISED_LINE_TAIL,
];

pub(crate) const LINE_PATTERN: GlslSource = GlslSource {
    vertex: &[
        LINE_CONSTANTS,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        LINE_PATTERN_VERTEX_HEAD,
        PROJECT_HEAD,
        PROJECT_MAP,
        PROJECT_TAIL,
        DISTANCE_MAP,
        LINE_PATTERN_VERTEX_TAIL,
    ],
    fragment: LINE_PATTERN_FRAGMENT,
};

pub(crate) const LINE_PATTERN_VIEWPORT: GlslSource = GlslSource {
    vertex: &[
        LINE_CONSTANTS,
        LINE_RIGHT,
        LINE_PATTERN_VERTEX_HEAD,
        PROJECT_HEAD,
        PROJECT_VIEWPORT,
        PROJECT_TAIL,
        DISTANCE_VIEWPORT,
        LINE_PATTERN_VERTEX_TAIL,
    ],
    fragment: LINE_PATTERN_FRAGMENT,
};

pub(crate) const LINE_PATTERN_ES: GlslEsSource = LINE_PATTERN.es(&LINE_PATTERN_DECLARATIONS);
pub(crate) const LINE_PATTERN_VIEWPORT_ES: GlslEsSource = LINE_PATTERN_VIEWPORT.es(&LINE_PATTERN_DECLARATIONS);

const LINE_SDF_VERTEX_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"

MLN_LOC(0) out vec2 v_normal;
MLN_LOC(1) out vec2 v_width2;
MLN_LOC(2) out float v_gamma_scale;
MLN_LOC(3) out highp vec2 v_tex_a;
MLN_LOC(4) out highp vec2 v_tex_b;

#ifdef LINE_GRADIENT
MLN_LOC(5) out highp vec2 v_uv;
#else
#if !defined(HAS_UNIFORM_u_color)
MLN_LOC(5) out highp vec4 v_color;
#endif
#endif

#if !defined(HAS_UNIFORM_u_blur)
MLN_LOC(6) out lowp float v_blur;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(7) out lowp float v_opacity;
#endif

#if !defined(HAS_UNIFORM_u_floorwidth)
MLN_LOC(8) out lowp float v_floorwidth;
#endif

#ifdef PROJECTION_GLOBE
MLN_LOC(9) out highp float v_tile_x;
MLN_LOC(11) out highp vec3 v_globe_normal;
#elif defined(TILE_CLIP)
MLN_LOC(9) out highp vec4 v_tile_clip;
#endif

#ifdef LINE_HEIGHT
MLN_LOC(12) out highp vec2 v_tile_at;
#endif
#ifdef SHADOWS
MLN_LOC(13) out highp vec3 v_shadow_coord;
#endif

#if !defined(HAS_UNIFORM_u_dasharray)
MLN_LOC(10) flat out highp float v_dash_width;
#endif

void main() {
#ifdef LINE_GRADIENT
    // Along the row of the tile's color ramp that covers the clipped line.
    v_uv = vec2(a_progress.x, (a_progress.y + 0.5) / MLN_drawableVector_ramp_height);
#else
#ifndef HAS_UNIFORM_u_color
    v_color = row_color(uint(a_feature), MLN_drawableVector_row_layout, 28u, MLN_drawableVector_color_t);
#endif
#endif

#ifndef HAS_UNIFORM_u_blur
    v_blur = row_number(uint(a_feature), MLN_drawableVector_row_layout, 4u, MLN_drawableVector_blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    v_opacity = row_number(uint(a_feature), MLN_drawableVector_row_layout, 8u, MLN_drawableVector_opacity_t);
#endif

    lowp float floorwidth;
#ifndef HAS_UNIFORM_u_floorwidth
    floorwidth = row_number(uint(a_feature), MLN_drawableVector_row_layout, 24u, MLN_drawableVector_floorwidth_t);
    v_floorwidth = floorwidth;
#else
    floorwidth = props.floorwidth;
#endif

    lowp float offset;
#ifndef HAS_UNIFORM_u_offset
    offset = row_number(uint(a_feature), MLN_drawableVector_row_layout, 16u, MLN_drawableVector_offset_t) * -1.0;
#else
    offset = props.offset * -1.0;
#endif

    mediump float width;
#ifndef HAS_UNIFORM_u_width
    width = row_number(uint(a_feature), MLN_drawableVector_row_layout, 20u, MLN_drawableVector_width_t);
#else
    width = props.width;
#endif

    mediump float gapwidth;
#ifndef HAS_UNIFORM_u_gapwidth
    gapwidth = row_number(uint(a_feature), MLN_drawableVector_row_layout, 12u, MLN_drawableVector_gapwidth_t) / 2.0;
#else
    gapwidth = props.gapwidth / 2.0;
#endif

    // the distance over which the line edge fades out.
    // Retina devices need a smaller distance to avoid aliasing.
    float ANTIALIASING = 1.0 / paintParams.pixel_ratio / 2.0;

    vec2 pos_normal = vec2(a_pos_normal);
    vec2 pos = floor(pos_normal * 0.5);"
);

const LINE_SDF_VERTEX_TAIL: GlslSection = mln_gfx::glsl_section!(
    r"
    highp vec2 patternscale_a;
    highp vec2 patternscale_b;
    highp float tex_y_a;
    highp float tex_y_b;
#ifdef HAS_UNIFORM_u_dasharray
    patternscale_a = MLN_drawableVector_patternscale_a;
    patternscale_b = MLN_drawableVector_patternscale_b;
    tex_y_a = MLN_drawableVector_tex_y_a_or_atlas_height;
    tex_y_b = MLN_drawableVector_tex_y_b;
#else
    // The first texel holds the pattern's middle row, span and length.
    highp vec4 dash = ROW_QUAD(uint(a_feature) * (MLN_drawableVector_row_layout & 15u));
    highp float atlas_height = MLN_drawableVector_tex_y_a_or_atlas_height;
    patternscale_a = vec2(MLN_drawableVector_patternscale_a.x / dash.z, -dash.y / 2.0 / atlas_height);
    patternscale_b = vec2(MLN_drawableVector_patternscale_b.x / dash.z, patternscale_a.y);
    tex_y_a = (dash.x + 0.5) / atlas_height;
    tex_y_b = tex_y_a;
    v_dash_width = dash.z;
#endif
    v_tex_a = vec2(linesofar * patternscale_a.x / floorwidth, normal.y * patternscale_a.y + tex_y_a);
    v_tex_b = vec2(linesofar * patternscale_b.x / floorwidth, normal.y * patternscale_b.y + tex_y_b);
    v_tex_a.x += line_phase(a_path.z, floorwidth / patternscale_a.x);
    v_tex_b.x += line_phase(a_path.z, floorwidth / patternscale_b.x);
}
"
);

const LINE_SDF_FRAGMENT: &[GlslSection] = &[
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    mln_gfx::glsl_section!(
        r"

MLN_LOC(0) in vec2 v_normal;
MLN_LOC(1) in vec2 v_width2;
MLN_LOC(2) in float v_gamma_scale;
MLN_LOC(3) in highp vec2 v_tex_a;
MLN_LOC(4) in highp vec2 v_tex_b;

#ifdef LINE_GRADIENT
MLN_LOC(5) in highp vec2 v_uv;
#else
#if !defined(HAS_UNIFORM_u_color)
MLN_LOC(5) in highp vec4 v_color;
#endif
#endif

#if !defined(HAS_UNIFORM_u_blur)
MLN_LOC(6) in lowp float v_blur;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(7) in lowp float v_opacity;
#endif

#if !defined(HAS_UNIFORM_u_floorwidth)
MLN_LOC(8) in lowp float v_floorwidth;
#endif

#ifdef PROJECTION_GLOBE
MLN_LOC(9) in highp float v_tile_x;
MLN_LOC(11) in highp vec3 v_globe_normal;
#elif defined(TILE_CLIP)
MLN_LOC(9) in highp vec4 v_tile_clip;
#endif

#ifdef LINE_HEIGHT
MLN_LOC(12) in highp vec2 v_tile_at;
#endif
#ifdef SHADOWS
MLN_LOC(13) in highp vec3 v_shadow_coord;
#endif

#if !defined(HAS_UNIFORM_u_dasharray)
MLN_LOC(10) flat in highp float v_dash_width;
#endif

void main() {"
    ),
    SAMPLE_LINE_SHADOW,
    mln_gfx::glsl_section!(
        r"
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(v_tile_x)) {
        discard;
    }
#endif

    highp vec4 color;
#ifdef LINE_GRADIENT
    color = texture(u_color_ramp, v_uv);
#else
#ifdef HAS_UNIFORM_u_color
    color = props.color;
#else
    color = v_color;
#endif
#endif

    lowp float blur;
#ifdef HAS_UNIFORM_u_blur
    blur = props.blur;
#else
    blur = v_blur;
#endif

    lowp float opacity;
#ifdef HAS_UNIFORM_u_opacity
    opacity = props.opacity;
#else
    opacity = v_opacity;
#endif

    lowp float floorwidth;
#ifdef HAS_UNIFORM_u_floorwidth
    floorwidth = props.floorwidth;
#else
    floorwidth = v_floorwidth;
#endif

    // Calculate the distance of the pixel from the line in pixels.
    float dist = length(v_normal) * v_width2.x;

    // Calculate the antialiasing fade factor. This is either when fading in
    // the line in case of an offset line (`v_width2.y`) or when fading out (`v_width2.x`)
    float blur2 = (blur + 1.0 / paintParams.pixel_ratio) * v_gamma_scale;

    float fade = MLN_tilePropsVector_mix;
    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float sdfdist_a = 0.0;
    if (fade < 1.0) {
        sdfdist_a = texture(u_image, v_tex_a).r;
    }
    float sdfdist_b = 0.0;
    if (fade > 0.0) {
        sdfdist_b = texture(u_image, v_tex_b).r;
    }
    float sdfdist = mix(sdfdist_a, sdfdist_b, fade);
    highp float sdfgamma;
#ifdef HAS_UNIFORM_u_dasharray
    sdfgamma = MLN_tilePropsVector_sdfgamma;
#else
    sdfgamma = MLN_tilePropsVector_sdfgamma / v_dash_width;
#endif
    float alpha = clamp(min(dist - (v_width2.y - blur2), v_width2.x - dist) / blur2, 0.0, 1.0) *
                  smoothstep(0.5 - sdfgamma / floorwidth, 0.5 + sdfgamma / floorwidth, sdfdist);

"
    ),
    FINISH_RAISED_LINE_HEAD,
    CLIP_GLSL,
    FINISH_RAISED_LINE_TAIL,
];

pub(crate) const LINE_SDF: GlslSource = GlslSource {
    vertex: &[
        LINE_CONSTANTS,
        LINE_PHASE,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        LINE_SDF_VERTEX_HEAD,
        PROJECT_HEAD,
        PROJECT_MAP,
        PROJECT_TAIL,
        DISTANCE_MAP,
        LINE_SDF_VERTEX_TAIL,
    ],
    fragment: LINE_SDF_FRAGMENT,
};

pub(crate) const LINE_SDF_VIEWPORT: GlslSource = GlslSource {
    vertex: &[
        LINE_CONSTANTS,
        LINE_PHASE,
        LINE_RIGHT,
        LINE_SDF_VERTEX_HEAD,
        PROJECT_HEAD,
        PROJECT_VIEWPORT,
        PROJECT_TAIL,
        DISTANCE_VIEWPORT,
        LINE_SDF_VERTEX_TAIL,
    ],
    fragment: LINE_SDF_FRAGMENT,
};

pub(crate) const LINE_SDF_ES: GlslEsSource = LINE_SDF.es(&LINE_SDF_DECLARATIONS);
pub(crate) const LINE_SDF_VIEWPORT_ES: GlslEsSource = LINE_SDF_VIEWPORT.es(&LINE_SDF_DECLARATIONS);
