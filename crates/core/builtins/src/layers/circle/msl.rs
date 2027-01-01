//! The MSL of the circles' program.

use mln_engine::draw::ground::msl::ground_visibility;
use mln_gfx::shaders::source::MslSource;

const CIRCLE_SOURCE: &str = concat!(
    ground_visibility!(),
    r"

struct FragmentStage {
    float4 position [[position, invariant]];
    float2 extrude;
    float antialiasblur;

#if !defined(HAS_UNIFORM_u_color)
    half4 color;
#endif
#if !defined(HAS_UNIFORM_u_radius)
    float radius;
#endif
#if !defined(HAS_UNIFORM_u_blur)
    half blur;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    half opacity;
#endif
#if !defined(HAS_UNIFORM_u_stroke_color)
    half4 stroke_color;
#endif
#if !defined(HAS_UNIFORM_u_stroke_width)
    half stroke_width;
#endif
#if !defined(HAS_UNIFORM_u_stroke_opacity)
    half stroke_opacity;
#endif
#if defined(TERRAIN)
    // How much of the circle the ground in front of its center leaves.
    float visibility;
#endif
#if defined(PROJECTION_GLOBE)
    float3 globe_normal;
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    device const CircleDrawableUBO& drawable = drawableVector[uboIndex];

#if defined(HAS_UNIFORM_u_radius)
    const auto radius       = props.radius;
#else
    const auto radius       = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 20u, drawable.radius_t);
#endif

#if defined(HAS_UNIFORM_u_stroke_width)
    const auto stroke_width = props.stroke_width;
#else
    const auto stroke_width = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 28u, drawable.stroke_width_t);
#endif

    const float2 circle_center = float2(vertx.pos);
    const float2 extrude = vertx.extrude;
    const float2 scaled_extrude = extrude * drawable.extrude_scale;

    // Over terrain, the circle stands on the ground under its center.
    device const ProjectionUBO& projection = projectionVector[uboIndex];
#if defined(TERRAIN)
    const float ele = vertx.ground_height;
#else
    const float ele = 0.0;
#endif
#if defined(PROJECTION_GLOBE)
    const float3 center_vector = projectToSphere(circle_center + projection.translate, float2(0.0, 0.0), projection);
#endif
#if defined(TERRAIN)
    const float view_height = paintParams.world_size.y / paintParams.pixel_ratio;
#if defined(PROJECTION_GLOBE)
    const float4 projected_center = interpolateProjection(circle_center, center_vector, ele, projection);
#else
    const float4 projected_center = projection.matrix * float4(circle_center, ele, 1);
#endif
    const float visibility = ground_visibility(projected_center, view_height, ground_depth);
#endif

    float4 position;
#if defined(PROJECTION_GLOBE)
    float3 globe_normal;
#endif
    if (props.pitch_with_map) {
#if defined(PROJECTION_GLOBE)
        float angle_scale = drawable.globe_extrude_scale;
#endif
        float2 corner_position = circle_center;
        if (props.scale_with_map) {
            corner_position += scaled_extrude * (radius + stroke_width);
#if defined(PROJECTION_GLOBE)
            angle_scale *= (radius + stroke_width);
#endif
        } else {
            // Pitching the circle with the map effectively scales it with the map
            // To counteract the effect for pitch-scale: viewport, we rescale the
            // whole circle based on the pitch scaling effect at its central point
#if !defined(TERRAIN)
#if defined(PROJECTION_GLOBE)
            const float4 projected_center = interpolateProjection(circle_center, center_vector, ele, projection);
#else
            const float4 projected_center = projection.matrix * float4(circle_center, ele, 1);
#endif
#endif
            const float scale_factor = projected_center.w / paintParams.camera_to_center_distance;
#if defined(PROJECTION_GLOBE)
            angle_scale *= (radius + stroke_width) * scale_factor;
#endif
            corner_position += scaled_extrude * (radius + stroke_width) * scale_factor;
        }

#if defined(PROJECTION_GLOBE)
        const float3 corner_vector = globeRotateVector(center_vector, extrude * angle_scale, projection);
        position = interpolateProjection(corner_position, corner_vector, ele, projection);
        globe_normal = projection.anchor.xyz + corner_vector;
#else
        position = projection.matrix * float4(corner_position, ele, 1);
#endif
    } else {
#if defined(TERRAIN)
        position = projected_center;
#else
#if defined(PROJECTION_GLOBE)
        position = interpolateProjection(circle_center, center_vector, ele, projection);
#else
        position = projection.matrix * float4(circle_center, ele, 1);
#endif
#endif
#if defined(PROJECTION_GLOBE)
        globe_normal = projection.anchor.xyz + center_vector;
        if (position.z / position.w > 1.0) {
            position.xy = float2(10000.0);
        }
#endif

        const float factor = props.scale_with_map ? paintParams.camera_to_center_distance : position.w;
        position.xy += scaled_extrude * (radius + stroke_width) * factor;
    }

    // This is a minimum blur distance that serves as a faux-antialiasing for
    // the circle. since blur is a ratio of the circle's size and the intent is
    // to keep the blur at roughly 1px, the two are inversely related.
    const half antialiasblur = 1.0 / paintParams.pixel_ratio / (radius + stroke_width);

    return {
        .position       = (props.pitch_with_map || (position.z >= 0.0 && position.z <= position.w))
                              ? applyLayerDepth(position, projection)
                              : position,
        .extrude        = extrude,
        .antialiasblur  = antialiasblur,

#if !defined(HAS_UNIFORM_u_color)
        .color          = half4(row_color(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.color_t)),
#endif
#if !defined(HAS_UNIFORM_u_radius)
        .radius         = radius,
#endif
#if !defined(HAS_UNIFORM_u_blur)
        .blur           = half(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.blur_t)),
#endif
#if !defined(HAS_UNIFORM_u_opacity)
        .opacity        = half(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 16u, drawable.opacity_t)),
#endif
#if !defined(HAS_UNIFORM_u_stroke_color)
        .stroke_color   = half4(row_color(ROW_DATA, vertx.feature, drawable.row_layout, 8u, drawable.stroke_color_t)),
#endif
#if !defined(HAS_UNIFORM_u_stroke_width)
        .stroke_width   = half(stroke_width),
#endif
#if !defined(HAS_UNIFORM_u_stroke_opacity)
        .stroke_opacity = half(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 24u, drawable.stroke_opacity_t)),
#endif
#if defined(TERRAIN)
        .visibility     = visibility,
#endif
#if defined(PROJECTION_GLOBE)
        .globe_normal   = globe_normal,
#endif
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
#if defined(HAS_UNIFORM_u_color)
    const half4 color = half4(props.color);
#else
    const half4 color = in.color;
#endif
#if defined(HAS_UNIFORM_u_radius)
    const float radius = props.radius;
#else
    const float radius = in.radius;
#endif
#if defined(HAS_UNIFORM_u_blur)
    const float blur = props.blur;
#else
    const float blur = in.blur;
#endif
#if defined(HAS_UNIFORM_u_opacity)
    const float opacity = props.opacity;
#else
    const float opacity = in.opacity;
#endif
#if defined(HAS_UNIFORM_u_stroke_color)
    const half4 stroke_color = half4(props.stroke_color);
#else
    const half4 stroke_color = in.stroke_color;
#endif
#if defined(HAS_UNIFORM_u_stroke_width)
    const float stroke_width = props.stroke_width;
#else
    const float stroke_width = in.stroke_width;
#endif
#if defined(HAS_UNIFORM_u_stroke_opacity)
    const float stroke_opacity = props.stroke_opacity;
#else
    const float stroke_opacity = in.stroke_opacity;
#endif

    const float extrude_length = length(in.extrude);
    const float blur_radius = max(max(blur, in.antialiasblur), 1e-4);
    const float opacity_t = smoothstep(0.0, blur_radius, 1.0 - extrude_length);
    const float color_t = (stroke_width < 0.01) ? 0.0 :
        smoothstep(-blur_radius, 0.0, extrude_length - radius / (radius + stroke_width));

#if defined(TERRAIN)
    const float4 shaded = float4(opacity_t * mix(color * opacity, stroke_color * stroke_opacity, color_t) * in.visibility);
#else
    const float4 shaded = float4(opacity_t * mix(color * opacity, stroke_color * stroke_opacity, color_t));
#endif
#if defined(PROJECTION_GLOBE)
    const float ndotl = mln_globe_ndotl(in.globe_normal, paintParams);
#else
    const float ndotl = paintParams.light_ambient.w;
#endif
    return half4(mln_fog_at(mln_light(shaded, ndotl, props.lighting_mix, paintParams), in.position.w, in.position.xy, paintParams));
}
",
);

pub(crate) const CIRCLE: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: CIRCLE_SOURCE,
    fast_math: true,
});
