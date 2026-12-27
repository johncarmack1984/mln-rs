//! The GLSL (for Vulkan, OpenGL, and OpenGL ES) of the circles'
//! program.

use mln_engine::draw::ground::glsl::ground_visibility;
use mln_gfx::shaders::block::UniformBlock;
use mln_gfx::shaders::source::Precision::{Low, Medium};
use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSource};

use super::ubo::{CircleDrawableUBO, CircleEvaluatedPropsUBO};

/// The precisions of the circles' values.
const CIRCLE_DECLARATIONS: GlslEsDeclarations = GlslEsDeclarations {
    members: &[
        (
            CircleDrawableUBO::BLOCK,
            Low,
            &["color_t", "radius_t", "blur_t", "opacity_t", "stroke_color_t", "stroke_width_t", "stroke_opacity_t"],
        ),
        (CircleEvaluatedPropsUBO::BLOCK, Medium, &["radius", "stroke_width"]),
        (CircleEvaluatedPropsUBO::BLOCK, Low, &["blur", "opacity", "stroke_opacity"]),
    ],
    attributes: &[],
    highp_samplers: &["ground_depth", "feature_rows"],
};

const CIRCLE_VERTEX: &str = concat!(
    ground_visibility!(),
    r"

MLN_LOC(0) out highp vec2 v_extrude;
MLN_LOC(1) out highp float v_antialiasblur;

#if !defined(HAS_UNIFORM_u_color)
MLN_LOC(2) out highp vec4 v_color;
#endif

#if !defined(HAS_UNIFORM_u_radius)
MLN_LOC(3) out mediump float v_radius;
#endif

#if !defined(HAS_UNIFORM_u_blur)
MLN_LOC(4) out lowp float v_blur;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(5) out lowp float v_opacity;
#endif

#if !defined(HAS_UNIFORM_u_stroke_color)
MLN_LOC(6) out highp vec4 v_stroke_color;
#endif

#if !defined(HAS_UNIFORM_u_stroke_width)
MLN_LOC(7) out mediump float v_stroke_width;
#endif

#if !defined(HAS_UNIFORM_u_stroke_opacity)
MLN_LOC(8) out lowp float v_stroke_opacity;
#endif

#ifdef TERRAIN
// How much of the circle the ground in front of its center leaves.
MLN_LOC(9) out highp float v_visibility;
#endif
#ifdef PROJECTION_GLOBE
MLN_LOC(10) out highp vec3 v_globe_normal;
#endif

void main() {
    mediump float radius;
#if defined(HAS_UNIFORM_u_radius)
    radius = props.radius;
#else
    radius = row_number(uint(a_feature), MLN_ELEM(drawableVector).row_layout, 20u, MLN_ELEM(drawableVector).radius_t);
#endif

    mediump float stroke_width;
#if defined(HAS_UNIFORM_u_stroke_width)
    stroke_width = props.stroke_width;
#else
    stroke_width = row_number(uint(a_feature), MLN_ELEM(drawableVector).row_layout, 28u, MLN_ELEM(drawableVector).stroke_width_t);
#endif

    vec2 circle_center = vec2(a_pos);
    vec2 extrude = a_extrude;
    vec2 scaled_extrude = extrude * MLN_ELEM(drawableVector).extrude_scale;

    // Over terrain, the circle stands on the ground under its center.
#ifdef TERRAIN
    highp float ele = a_ground_height;
#else
    highp float ele = 0.0;
#endif
#ifdef PROJECTION_GLOBE
    vec3 center_vector = projectToSphere(circle_center + MLN_PROJECTION.translate, vec2(0.0, 0.0));
#endif
#ifdef TERRAIN
    highp float view_height = paintParams.world_size.y / paintParams.pixel_ratio;
#ifdef PROJECTION_GLOBE
    vec4 projected_center = interpolateProjection(circle_center, center_vector, ele);
#else
    vec4 projected_center = MLN_PROJECTION.matrix * vec4(circle_center, ele, 1.0);
#endif
    v_visibility = ground_visibility(projected_center, view_height);
#endif
    vec4 clip_pos;
    if (props.pitch_with_map != 0) {
#ifdef PROJECTION_GLOBE
        float angle_scale = MLN_ELEM(drawableVector).globe_extrude_scale;
#endif
        vec2 corner_position = circle_center;
        if (props.scale_with_map != 0) {
            corner_position += scaled_extrude * (radius + stroke_width);
#ifdef PROJECTION_GLOBE
            angle_scale *= (radius + stroke_width);
#endif
        } else {
            // Pitching the circle with the map effectively scales it with the map
            // To counteract the effect for pitch-scale: viewport, we rescale the
            // whole circle based on the pitch scaling effect at its central point
#ifndef TERRAIN
#ifdef PROJECTION_GLOBE
            vec4 projected_center = interpolateProjection(circle_center, center_vector, ele);
#else
            vec4 projected_center = MLN_PROJECTION.matrix * vec4(circle_center, ele, 1.0);
#endif
#endif
            float scale_factor = projected_center.w / paintParams.camera_to_center_distance;
#ifdef PROJECTION_GLOBE
            angle_scale *= (radius + stroke_width) * scale_factor;
#endif
            corner_position += scaled_extrude * (radius + stroke_width) * scale_factor;
        }

#ifdef PROJECTION_GLOBE
        vec3 corner_vector = globeRotateVector(center_vector, extrude * angle_scale);
        clip_pos = interpolateProjection(corner_position, corner_vector, ele);
        v_globe_normal = MLN_PROJECTION.anchor.xyz + corner_vector;
#else
        clip_pos = MLN_PROJECTION.matrix * vec4(corner_position, ele, 1.0);
#endif
    } else {
#ifdef TERRAIN
        clip_pos = projected_center;
#else
#ifdef PROJECTION_GLOBE
        clip_pos = interpolateProjection(circle_center, center_vector, ele);
#else
        clip_pos = MLN_PROJECTION.matrix * vec4(circle_center, ele, 1.0);
#endif
#endif
#ifdef PROJECTION_GLOBE
        v_globe_normal = MLN_PROJECTION.anchor.xyz + center_vector;
        if (clip_pos.z / clip_pos.w > 1.0) {
            clip_pos = vec4(10000.0, 10000.0, clip_pos.zw);
        }
#endif

        float factor = props.scale_with_map != 0 ? paintParams.camera_to_center_distance : clip_pos.w;
        clip_pos = vec4(clip_pos.xy + scaled_extrude * (radius + stroke_width) * factor, clip_pos.zw);
    }
#ifdef MLN_GL
    if (props.pitch_with_map != 0 || (clip_pos.z >= -clip_pos.w && clip_pos.z <= clip_pos.w)) {
        clip_pos = applyLayerDepth(clip_pos);
    }
#else
    if (props.pitch_with_map != 0 || (clip_pos.z >= 0.0 && clip_pos.z <= clip_pos.w)) {
        clip_pos = applyLayerDepth(clip_pos);
    }
#endif
    gl_Position = clip_pos;

    // This is a minimum blur distance that serves as a faux-antialiasing for
    // the circle. since blur is a ratio of the circle's size and the intent is
    // to keep the blur at roughly 1px, the two are inversely related.
    v_antialiasblur = 1.0 / paintParams.pixel_ratio / (radius + stroke_width);

    v_extrude = extrude;

#if !defined(HAS_UNIFORM_u_color)
    v_color = row_color(uint(a_feature), MLN_ELEM(drawableVector).row_layout, 4u, MLN_ELEM(drawableVector).color_t);
#endif

#if !defined(HAS_UNIFORM_u_radius)
    v_radius = radius;
#endif

#if !defined(HAS_UNIFORM_u_blur)
    v_blur = row_number(uint(a_feature), MLN_ELEM(drawableVector).row_layout, 12u, MLN_ELEM(drawableVector).blur_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    v_opacity = row_number(uint(a_feature), MLN_ELEM(drawableVector).row_layout, 16u, MLN_ELEM(drawableVector).opacity_t);
#endif

#if !defined(HAS_UNIFORM_u_stroke_color)
    v_stroke_color = row_color(uint(a_feature), MLN_ELEM(drawableVector).row_layout, 8u, MLN_ELEM(drawableVector).stroke_color_t);
#endif

#if !defined(HAS_UNIFORM_u_stroke_width)
    v_stroke_width = stroke_width;
#endif

#if !defined(HAS_UNIFORM_u_stroke_opacity)
    v_stroke_opacity = row_number(uint(a_feature), MLN_ELEM(drawableVector).row_layout, 24u, MLN_ELEM(drawableVector).stroke_opacity_t);
#endif
}
",
);

const CIRCLE_FRAGMENT: &str = r"

MLN_LOC(0) in highp vec2 v_extrude;
MLN_LOC(1) in highp float v_antialiasblur;

#if !defined(HAS_UNIFORM_u_color)
MLN_LOC(2) in highp vec4 v_color;
#endif

#if !defined(HAS_UNIFORM_u_radius)
MLN_LOC(3) in mediump float v_radius;
#endif

#if !defined(HAS_UNIFORM_u_blur)
MLN_LOC(4) in lowp float v_blur;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(5) in lowp float v_opacity;
#endif

#if !defined(HAS_UNIFORM_u_stroke_color)
MLN_LOC(6) in highp vec4 v_stroke_color;
#endif

#if !defined(HAS_UNIFORM_u_stroke_width)
MLN_LOC(7) in mediump float v_stroke_width;
#endif

#if !defined(HAS_UNIFORM_u_stroke_opacity)
MLN_LOC(8) in lowp float v_stroke_opacity;
#endif

#ifdef TERRAIN
MLN_LOC(9) in highp float v_visibility;
#endif
#ifdef PROJECTION_GLOBE
MLN_LOC(10) in highp vec3 v_globe_normal;
#endif

void main() {
    highp vec4 color;
#if defined(HAS_UNIFORM_u_color)
    color = props.color;
#else
    color = v_color;
#endif
    mediump float radius;
#if defined(HAS_UNIFORM_u_radius)
    radius = props.radius;
#else
    radius = v_radius;
#endif
    lowp float blur;
#if defined(HAS_UNIFORM_u_blur)
    blur = props.blur;
#else
    blur = v_blur;
#endif
    lowp float opacity;
#if defined(HAS_UNIFORM_u_opacity)
    opacity = props.opacity;
#else
    opacity = v_opacity;
#endif
    highp vec4 stroke_color;
#if defined(HAS_UNIFORM_u_stroke_color)
    stroke_color = props.stroke_color;
#else
    stroke_color = v_stroke_color;
#endif
    mediump float stroke_width;
#if defined(HAS_UNIFORM_u_stroke_width)
    stroke_width = props.stroke_width;
#else
    stroke_width = v_stroke_width;
#endif
    lowp float stroke_opacity;
#if defined(HAS_UNIFORM_u_stroke_opacity)
    stroke_opacity = props.stroke_opacity;
#else
    stroke_opacity = v_stroke_opacity;
#endif

    highp float extrude_length = length(v_extrude);
    highp float blur_radius = max(max(blur, v_antialiasblur), 1e-6);
    highp float opacity_t = smoothstep(0.0, blur_radius, 1.0 - extrude_length);
    highp float r = radius;
    highp float sw = stroke_width;
    highp float color_t = (stroke_width < 0.01) ? 0.0 :
        smoothstep(-blur_radius, 0.0, extrude_length - r / (r + sw));

    fragColor = opacity_t * mix(color * opacity, stroke_color * stroke_opacity, color_t);
#ifdef TERRAIN
    fragColor *= v_visibility;
#endif
#ifdef PROJECTION_GLOBE
    highp float ndotl = mln_globe_ndotl(v_globe_normal);
#else
    highp float ndotl = paintParams.light_ambient.w;
#endif
    fragColor = mln_fog(mln_light(fragColor, ndotl, props.lighting_mix), gl_FragCoord.w);
}
";

pub(crate) const CIRCLE: GlslSource = GlslSource { vertex: CIRCLE_VERTEX, fragment: CIRCLE_FRAGMENT };

pub(crate) const CIRCLE_ES: GlslEsSource = CIRCLE.es(&CIRCLE_DECLARATIONS);
