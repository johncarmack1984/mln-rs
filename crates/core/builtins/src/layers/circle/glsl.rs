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
    attributes: &[(Medium, &["radius", "stroke_width"]), (Low, &["blur", "opacity", "stroke_opacity"])],
    highp_samplers: &["ground_depth"],
};

macro_rules! circle_vertex {
    ($extrude:literal) => {
        concat!(
            ground_visibility!(),
            r"

MLN_LOC(0) out mediump vec2 v_extrude;
MLN_LOC(1) out lowp float v_antialiasblur;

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

void main() {
    mediump float radius;
#if defined(HAS_UNIFORM_u_radius)
    radius = props.radius;
#else
    radius = unpack_mix_float(a_radius, MLN_ELEM(drawableVector).radius_t);
#endif

    mediump float stroke_width;
#if defined(HAS_UNIFORM_u_stroke_width)
    stroke_width = props.stroke_width;
#else
    stroke_width = unpack_mix_float(a_stroke_width, MLN_ELEM(drawableVector).stroke_width_t);
#endif

    vec2 pos = vec2(a_pos);
",
            $extrude,
            r"
    vec2 scaled_extrude = extrude * MLN_ELEM(drawableVector).extrude_scale;

    // multiply a_pos by 0.5, since we had it * 2 in order to sneak in extrusion data
    vec2 circle_center = floor(pos * 0.5);

    // Over terrain, the circle stands on the ground under its center.
#ifdef TERRAIN
    highp float ele = a_ground_height;
    highp float view_height = paintParams.world_size.y / paintParams.pixel_ratio;
#ifdef PROJECTION_GLOBE
    v_visibility = ground_visibility(projectTileWithElevation(circle_center, ele), view_height);
#else
    v_visibility = ground_visibility(MLN_ELEM(drawableVector).matrix * vec4(circle_center, ele, 1.0), view_height);
#endif
#else
    highp float ele = 0.0;
#endif
    if (props.pitch_with_map != 0) {
#ifdef PROJECTION_GLOBE
        vec3 center_vector = projectToSphere(circle_center + MLN_PROJECTION.translate, vec2(0.0, 0.0));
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
#ifdef PROJECTION_GLOBE
            vec4 projected_center = interpolateProjection(circle_center, center_vector, ele);
            angle_scale *= (radius + stroke_width) * (projected_center.w / paintParams.camera_to_center_distance);
#else
            vec4 projected_center = MLN_ELEM(drawableVector).matrix * vec4(circle_center, ele, 1.0);
#endif
            corner_position += scaled_extrude * (radius + stroke_width) *
                               (projected_center.w / paintParams.camera_to_center_distance);
        }

#ifdef PROJECTION_GLOBE
        vec3 corner_vector = globeRotateVector(center_vector, extrude * angle_scale);
        gl_Position = interpolateProjection(corner_position, corner_vector, ele);
#else
        gl_Position = MLN_ELEM(drawableVector).matrix * vec4(corner_position, ele, 1.0);
#endif
    } else {
#ifdef PROJECTION_GLOBE
        gl_Position = projectTileWithElevation(circle_center, ele);
        if (gl_Position.z / gl_Position.w > 1.0) {
            gl_Position.xy = vec2(10000.0);
        }
#else
        gl_Position = MLN_ELEM(drawableVector).matrix * vec4(circle_center, ele, 1.0);
#endif

        float factor = props.scale_with_map != 0 ? paintParams.camera_to_center_distance : gl_Position.w;
        gl_Position.xy += scaled_extrude * (radius + stroke_width) * factor;
    }
#ifdef MLN_GL
    if (props.pitch_with_map != 0 || (gl_Position.z >= -gl_Position.w && gl_Position.z <= gl_Position.w)) {
        gl_Position = applyLayerDepth(gl_Position);
    }
#else
    if (props.pitch_with_map != 0 || (gl_Position.z >= 0.0 && gl_Position.z <= gl_Position.w)) {
        gl_Position = applyLayerDepth(gl_Position);
    }
#endif

    // This is a minimum blur distance that serves as a faux-antialiasing for
    // the circle. since blur is a ratio of the circle's size and the intent is
    // to keep the blur at roughly 1px, the two are inversely related.
    v_antialiasblur = 1.0 / paintParams.pixel_ratio / (radius + stroke_width);

    v_extrude = extrude;

#if !defined(HAS_UNIFORM_u_color)
    v_color = unpack_mix_color(a_color, MLN_ELEM(drawableVector).color_t);
#endif

#if !defined(HAS_UNIFORM_u_radius)
    v_radius = radius;
#endif

#if !defined(HAS_UNIFORM_u_blur)
    v_blur = unpack_mix_float(a_blur, MLN_ELEM(drawableVector).blur_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    v_opacity = unpack_mix_float(a_opacity, MLN_ELEM(drawableVector).opacity_t);
#endif

#if !defined(HAS_UNIFORM_u_stroke_color)
    v_stroke_color = unpack_mix_color(a_stroke_color, MLN_ELEM(drawableVector).stroke_color_t);
#endif

#if !defined(HAS_UNIFORM_u_stroke_width)
    v_stroke_width = stroke_width;
#endif

#if !defined(HAS_UNIFORM_u_stroke_opacity)
    v_stroke_opacity = unpack_mix_float(a_stroke_opacity, MLN_ELEM(drawableVector).stroke_opacity_t);
#endif
}
",
        )
    };
}

const CIRCLE_FRAGMENT: &str = r"

MLN_LOC(0) in mediump vec2 v_extrude;
MLN_LOC(1) in lowp float v_antialiasblur;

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

    float extrude_length = length(v_extrude);
    float antialiased_blur = -max(blur, v_antialiasblur);
    float opacity_t = smoothstep(0.0, antialiased_blur, extrude_length - 1.0);
    float color_t = (stroke_width < 0.01) ? 0.0 :
        smoothstep(antialiased_blur, 0.0, extrude_length - radius / (radius + stroke_width));

    fragColor = opacity_t * mix(color * opacity, stroke_color * stroke_opacity, color_t);
#ifdef TERRAIN
    fragColor *= v_visibility;
#endif
    fragColor = mln_fog(fragColor, gl_FragCoord.w);
}
";

pub(crate) const CIRCLE: GlslSource =
    GlslSource { vertex: circle_vertex!("    vec2 extrude = mod(pos, 2.0) * 2.0 - 1.0;"), fragment: CIRCLE_FRAGMENT };

pub(crate) const CIRCLE_ES: GlslEsSource = CIRCLE.es(&CIRCLE_DECLARATIONS);

pub(crate) const CIRCLE_GRID: GlslSource =
    GlslSource { vertex: circle_vertex!("    vec2 extrude = a_extrude;"), fragment: CIRCLE_FRAGMENT };

pub(crate) const CIRCLE_GRID_ES: GlslEsSource = CIRCLE_GRID.es(&CIRCLE_DECLARATIONS);
