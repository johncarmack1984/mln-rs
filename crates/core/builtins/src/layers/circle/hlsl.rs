use mln_engine::draw::ground::hlsl::GROUND_VISIBILITY;
use mln_gfx::shaders::source::HlslSource;

const PACKED: &str = "float2 extrusion(VertexInput input) { return modulo(float2(input.a_pos), 2.0) * 2.0 - 1.0; }";

const VERTEX: &str = r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if defined(HAS_UNIFORM_u_radius)
    float radius = props.radius;
#else
    float radius = unpack_mix_float(input.a_radius, drawableVector[ubo_index].radius_t);
#endif

#if defined(HAS_UNIFORM_u_stroke_width)
    float stroke_width = props.stroke_width;
#else
    float stroke_width = unpack_mix_float(input.a_stroke_width, drawableVector[ubo_index].stroke_width_t);
#endif

    float2 pos = float2(input.a_pos);
    float2 extrude = extrusion(input);
    float2 scaled_extrude = extrude * drawableVector[ubo_index].extrude_scale;

    // multiply input.a_pos by 0.5, since we had it * 2 in order to sneak in extrusion data
    float2 circle_center = floor(pos * 0.5);

    // Over terrain, the circle stands on the ground under its center.
#ifdef TERRAIN
    float ele = input.a_ground_height;
    float view_height = paintParams.world_size.y / paintParams.pixel_ratio;
#ifdef PROJECTION_GLOBE
    output.visibility = ground_visibility(projectTileWithElevation(circle_center, ele), view_height);
#else
    output.visibility = ground_visibility(mul(drawableVector[ubo_index].matrix, float4(circle_center, ele, 1.0)), view_height);
#endif
#else
    float ele = 0.0;
#endif
    if (props.pitch_with_map != 0) {
#ifdef PROJECTION_GLOBE
        float3 center_vector = projectToSphere(circle_center + MLN_PROJECTION.translate, float2(0.0, 0.0));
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
#ifdef PROJECTION_GLOBE
            float4 projected_center = interpolateProjection(circle_center, center_vector, ele);
            angle_scale *= (radius + stroke_width) * (projected_center.w / paintParams.camera_to_center_distance);
#else
            float4 projected_center = mul(drawableVector[ubo_index].matrix, float4(circle_center, ele, 1.0));
#endif
            corner_position += scaled_extrude * (radius + stroke_width) *
                               (projected_center.w / paintParams.camera_to_center_distance);
        }

#ifdef PROJECTION_GLOBE
        float3 corner_vector = globeRotateVector(center_vector, extrude * angle_scale);
        output.position = interpolateProjection(corner_position, corner_vector, ele);
#else
        output.position = mul(drawableVector[ubo_index].matrix, float4(corner_position, ele, 1.0));
#endif
    } else {
#ifdef PROJECTION_GLOBE
        output.position = projectTileWithElevation(circle_center, ele);
        if (output.position.z / output.position.w > 1.0) {
            output.position.xy = (float2)10000.0;
        }
#else
        output.position = mul(drawableVector[ubo_index].matrix, float4(circle_center, ele, 1.0));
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
    output.color = unpack_mix_color(input.a_color, drawableVector[ubo_index].color_t);
#endif

#if !defined(HAS_UNIFORM_u_radius)
    output.radius = radius;
#endif

#if !defined(HAS_UNIFORM_u_blur)
    output.blur = unpack_mix_float(input.a_blur, drawableVector[ubo_index].blur_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

#if !defined(HAS_UNIFORM_u_stroke_color)
    output.stroke_color = unpack_mix_color(input.a_stroke_color, drawableVector[ubo_index].stroke_color_t);
#endif

#if !defined(HAS_UNIFORM_u_stroke_width)
    output.stroke_width = stroke_width;
#endif

#if !defined(HAS_UNIFORM_u_stroke_opacity)
    output.stroke_opacity = unpack_mix_float(input.a_stroke_opacity, drawableVector[ubo_index].stroke_opacity_t);
#endif
    return output;
}
";

pub(crate) const CIRCLE: HlslSource = HlslSource {
    shared: r"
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
};
",
    vertex: &[GROUND_VISIBILITY, PACKED, VERTEX],
    fragment: &[r"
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
    float antialiased_blur = -max(blur, input.antialiasblur);
    float opacity_t = smoothstep(0.0, antialiased_blur, extrude_length - 1.0);
    float color_t = (stroke_width < 0.01) ? 0.0 :
        smoothstep(antialiased_blur, 0.0, extrude_length - radius / (radius + stroke_width));

    fragColor = opacity_t * lerp(color * opacity, stroke_color * stroke_opacity, color_t);
#ifdef TERRAIN
    fragColor *= input.visibility;
#endif
    return mln_fog(fragColor, input.position);
}
"],
};

pub(crate) const CIRCLE_GRID: HlslSource = HlslSource {
    shared: CIRCLE.shared,
    vertex: &[GROUND_VISIBILITY, "float2 extrusion(VertexInput input) { return input.a_extrude; }", VERTEX],
    fragment: CIRCLE.fragment,
};
