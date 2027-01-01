use mln_engine::draw::ground::hlsl::GROUND_VISIBILITY;
use mln_gfx::shaders::source::HlslSource;

const VERTEX: &str = mln_gfx::minify_hlsl!(
    r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if defined(HAS_UNIFORM_u_radius)
    float radius = props.radius;
#else
    float radius = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u, drawableVector[ubo_index].radius_t);
#endif

#if defined(HAS_UNIFORM_u_stroke_width)
    float stroke_width = props.stroke_width;
#else
    float stroke_width = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 28u, drawableVector[ubo_index].stroke_width_t);
#endif

    float2 circle_center = float2(input.a_pos);
    float2 extrude = input.a_extrude;
    float2 scaled_extrude = extrude * drawableVector[ubo_index].extrude_scale;

    // Over terrain, the circle stands on the ground under its center.
#ifdef TERRAIN
    float ele = input.a_ground_height;
#else
    float ele = 0.0;
#endif
#ifdef PROJECTION_GLOBE
    float3 center_vector = projectToSphere(circle_center + MLN_PROJECTION.translate, float2(0.0, 0.0));
#endif
#ifdef TERRAIN
    float view_height = paintParams.world_size.y / paintParams.pixel_ratio;
#ifdef PROJECTION_GLOBE
    float4 projected_center = interpolateProjection(circle_center, center_vector, ele);
#else
    float4 projected_center = mul(MLN_PROJECTION.matrix, float4(circle_center, ele, 1.0));
#endif
    output.visibility = ground_visibility(projected_center, view_height);
#endif
    if (props.pitch_with_map != 0) {
#ifdef PROJECTION_GLOBE
        float angle_scale = drawableVector[ubo_index].globe_extrude_scale;
#endif
        float2 corner_position = circle_center;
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
            float4 projected_center = interpolateProjection(circle_center, center_vector, ele);
#else
            float4 projected_center = mul(MLN_PROJECTION.matrix, float4(circle_center, ele, 1.0));
#endif
#endif
            float scale_factor = projected_center.w / paintParams.camera_to_center_distance;
#ifdef PROJECTION_GLOBE
            angle_scale *= (radius + stroke_width) * scale_factor;
#endif
            corner_position += scaled_extrude * (radius + stroke_width) * scale_factor;
        }

#ifdef PROJECTION_GLOBE
        float3 corner_vector = globeRotateVector(center_vector, extrude * angle_scale);
        output.position = interpolateProjection(corner_position, corner_vector, ele);
        output.globe_normal = MLN_PROJECTION.anchor.xyz + corner_vector;
#else
        output.position = mul(MLN_PROJECTION.matrix, float4(corner_position, ele, 1.0));
#endif
    } else {
#ifdef TERRAIN
        output.position = projected_center;
#else
#ifdef PROJECTION_GLOBE
        output.position = interpolateProjection(circle_center, center_vector, ele);
#else
        output.position = mul(MLN_PROJECTION.matrix, float4(circle_center, ele, 1.0));
#endif
#endif
#ifdef PROJECTION_GLOBE
        output.globe_normal = MLN_PROJECTION.anchor.xyz + center_vector;
        if (output.position.z / output.position.w > 1.0) {
            output.position.xy = (float2)10000.0;
        }
#endif

        float factor = props.scale_with_map != 0 ? paintParams.camera_to_center_distance : output.position.w;
        output.position.xy += scaled_extrude * (radius + stroke_width) * factor;
    }
    if (props.pitch_with_map != 0 || (output.position.z >= 0.0 && output.position.z <= output.position.w)) {
        output.position = applyLayerDepth(output.position);
    }

    // This is a minimum blur distance that serves as a faux-antialiasing for
    // the circle. since blur is a ratio of the circle's size and the intent is
    // to keep the blur at roughly 1px, the two are inversely related.
    output.antialiasblur = 1.0 / paintParams.pixel_ratio / (radius + stroke_width);

    output.extrude = extrude;

#if !defined(HAS_UNIFORM_u_color)
    output.color = row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].color_t);
#endif

#if !defined(HAS_UNIFORM_u_radius)
    output.radius = radius;
#endif

#if !defined(HAS_UNIFORM_u_blur)
    output.blur = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].blur_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    output.opacity = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 16u, drawableVector[ubo_index].opacity_t);
#endif

#if !defined(HAS_UNIFORM_u_stroke_color)
    output.stroke_color = row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].stroke_color_t);
#endif

#if !defined(HAS_UNIFORM_u_stroke_width)
    output.stroke_width = stroke_width;
#endif

#if !defined(HAS_UNIFORM_u_stroke_opacity)
    output.stroke_opacity = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 24u, drawableVector[ubo_index].stroke_opacity_t);
#endif
    return output;
}
"
);

pub(crate) const CIRCLE: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float2 extrude : TEXCOORD0;
    float antialiasblur : TEXCOORD1;
#if !defined(HAS_UNIFORM_u_color)
    float4 color : TEXCOORD2;
#endif
#if !defined(HAS_UNIFORM_u_radius)
    float radius : TEXCOORD3;
#endif
#if !defined(HAS_UNIFORM_u_blur)
    float blur : TEXCOORD4;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity : TEXCOORD5;
#endif
#if !defined(HAS_UNIFORM_u_stroke_color)
    float4 stroke_color : TEXCOORD6;
#endif
#if !defined(HAS_UNIFORM_u_stroke_width)
    float stroke_width : TEXCOORD7;
#endif
#if !defined(HAS_UNIFORM_u_stroke_opacity)
    float stroke_opacity : TEXCOORD8;
#endif
#ifdef TERRAIN
    float visibility : TEXCOORD9;
#endif
#ifdef PROJECTION_GLOBE
    float3 globe_normal : TEXCOORD10;
#endif
};
"
    ),
    vertex: &[GROUND_VISIBILITY, VERTEX],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
float4 main(Varyings input) : SV_Target {
    float4 fragColor = 0;
#if defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = input.color;
#endif
#if defined(HAS_UNIFORM_u_radius)
    float radius = props.radius;
#else
    float radius = input.radius;
#endif
#if defined(HAS_UNIFORM_u_blur)
    float blur = props.blur;
#else
    float blur = input.blur;
#endif
#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = input.opacity;
#endif
#if defined(HAS_UNIFORM_u_stroke_color)
    float4 stroke_color = props.stroke_color;
#else
    float4 stroke_color = input.stroke_color;
#endif
#if defined(HAS_UNIFORM_u_stroke_width)
    float stroke_width = props.stroke_width;
#else
    float stroke_width = input.stroke_width;
#endif
#if defined(HAS_UNIFORM_u_stroke_opacity)
    float stroke_opacity = props.stroke_opacity;
#else
    float stroke_opacity = input.stroke_opacity;
#endif

    float extrude_length = length(input.extrude);
    float blur_radius = max(max(blur, input.antialiasblur), 1e-4);
    float opacity_t = smoothstep(0.0, blur_radius, 1.0 - extrude_length);
    float color_t = (stroke_width < 0.01) ? 0.0 :
        smoothstep(-blur_radius, 0.0, extrude_length - radius / (radius + stroke_width));

    fragColor = opacity_t * lerp(color * opacity, stroke_color * stroke_opacity, color_t);
#ifdef TERRAIN
    fragColor *= input.visibility;
#endif
#ifdef PROJECTION_GLOBE
    float ndotl = mln_globe_ndotl(input.globe_normal);
#else
    float ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog(mln_light(fragColor, ndotl, props.lighting_mix), input.position);
}
"
    )],
};
