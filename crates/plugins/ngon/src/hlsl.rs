pub(crate) const NGON: mln_plugin::HlslSource<'static> = mln_plugin::HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 local : TEXCOORD0;
#if !defined(HAS_UNIFORM_u_radius)
    float radius : TEXCOORD1;
#endif
#if !defined(HAS_UNIFORM_u_corners)
    float corners : TEXCOORD2;
#endif
#if !defined(HAS_UNIFORM_u_rotate)
    float rotate : TEXCOORD3;
#endif
#if !defined(HAS_UNIFORM_u_color)
    float4 color : TEXCOORD4;
#endif
#if !defined(HAS_UNIFORM_u_blur)
    float blur : TEXCOORD5;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity : TEXCOORD6;
#endif
#if !defined(HAS_UNIFORM_u_stroke_width)
    float stroke_width : TEXCOORD7;
#endif
#if !defined(HAS_UNIFORM_u_stroke_color)
    float4 stroke_color : TEXCOORD8;
#endif
#if !defined(HAS_UNIFORM_u_stroke_opacity)
    float stroke_opacity : TEXCOORD9;
#endif
#ifdef TERRAIN
    float visibility : TEXCOORD10;
#endif
};
",
    vertex: r"

static const float NGON_PI = 3.141592653589793;

// The corners of a polygon whose `ngon-corners` is `corners`.
float ngon_corners(float corners) {
    return clamp(floor(corners + 0.5), 3.0, 360.0);
}

// Where the fragment is from the polygon's center, in its pixels, with y
// down: in the tile's plane or the viewport's.


Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if defined(HAS_UNIFORM_u_radius)
    float radius = props.radius;
#else
    float radius = unpack_mix_float(input.a_radius, drawableVector[ubo_index].radius_t);
    output.radius = radius;
#endif
#if defined(HAS_UNIFORM_u_corners)
    float corners = props.corners;
#else
    float corners = unpack_mix_float(input.a_corners, drawableVector[ubo_index].corners_t);
    output.corners = corners;
#endif
#if defined(HAS_UNIFORM_u_rotate)
    float rotate = props.rotate;
#else
    float rotate = unpack_mix_float(input.a_rotate, drawableVector[ubo_index].rotate_t);
    output.rotate = rotate;
#endif
#if defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = unpack_mix_color(input.a_color, drawableVector[ubo_index].color_t);
    output.color = color;
#endif
#if defined(HAS_UNIFORM_u_blur)
    float blur = props.blur;
#else
    float blur = unpack_mix_float(input.a_blur, drawableVector[ubo_index].blur_t);
    output.blur = blur;
#endif
#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
    output.opacity = opacity;
#endif
#if defined(HAS_UNIFORM_u_stroke_width)
    float stroke_width = props.stroke_width;
#else
    float stroke_width = unpack_mix_float(input.a_stroke_width, drawableVector[ubo_index].stroke_width_t);
    output.stroke_width = stroke_width;
#endif
#if defined(HAS_UNIFORM_u_stroke_color)
    float4 stroke_color = props.stroke_color;
#else
    float4 stroke_color = unpack_mix_color(input.a_stroke_color, drawableVector[ubo_index].stroke_color_t);
    output.stroke_color = stroke_color;
#endif
#if defined(HAS_UNIFORM_u_stroke_opacity)
    float stroke_opacity = props.stroke_opacity;
#else
    float stroke_opacity = unpack_mix_float(input.a_stroke_opacity, drawableVector[ubo_index].stroke_opacity_t);
    output.stroke_opacity = stroke_opacity;
#endif

    float2 pos = float2(input.a_pos);
    float2 extrude = modulo(pos, 2.0) * 2.0 - 1.0;
    float2 scaled_extrude = extrude * drawableVector[ubo_index].extrude_scale;
    float2 center = floor(pos * 0.5);

    // The distance from the center to the stroke's corners.
    float size = max(radius, 0.0) + max(stroke_width, 0.0) / cos(NGON_PI / ngon_corners(corners));

    // Over terrain, the polygon stands on the ground under its center.
#ifdef TERRAIN
    float ele = input.a_ground_height;
    float view_height = paintParams.world_size.y / paintParams.pixel_ratio;
#ifdef PROJECTION_GLOBE
    output.visibility = ground_visibility(projectTileWithElevation(center, ele), view_height);
#else
    output.visibility = ground_visibility(mul(drawableVector[ubo_index].matrix, float4(center, ele, 1.0)), view_height);
#endif
#else
    float ele = 0.0;
#endif
    if (props.pitch_with_map != 0) {
#ifdef PROJECTION_GLOBE
        float3 center_vector = projectToSphere(center + MLN_PROJECTION.translate, float2(0.0, 0.0));
        float angle_scale = drawableVector[ubo_index].globe_extrude_scale;
#endif
        float2 corner_position = center;
        if (props.scale_with_map != 0) {
            corner_position += scaled_extrude * size;
#ifdef PROJECTION_GLOBE
            angle_scale *= size;
#endif
        } else {
            // Scaled by how far the center is, against the map's pitch.
#ifdef PROJECTION_GLOBE
            float4 projected_center = interpolateProjection(center, center_vector, ele);
            angle_scale *= size * (projected_center.w / paintParams.camera_to_center_distance);
#else
            float4 projected_center = mul(drawableVector[ubo_index].matrix, float4(center, ele, 1.0));
#endif
            corner_position += scaled_extrude * size * (projected_center.w / paintParams.camera_to_center_distance);
        }
#ifdef PROJECTION_GLOBE
        float3 corner_vector = globeRotateVector(center_vector, extrude * angle_scale);
        output.position = interpolateProjection(corner_position, corner_vector, ele);
#else
        output.position = mul(drawableVector[ubo_index].matrix, float4(corner_position, ele, 1.0));
#endif
    } else {
#ifdef PROJECTION_GLOBE
        output.position = projectTileWithElevation(center, ele);
        if (output.position.z / output.position.w > 1.0) {
            output.position.xy = (float2)10000.0;
        }
#else
        output.position = mul(drawableVector[ubo_index].matrix, float4(center, ele, 1.0));
#endif
        float factor = props.scale_with_map != 0 ? paintParams.camera_to_center_distance : output.position.w;
        output.position.xy += scaled_extrude * size * factor;
    }

    output.local = extrude * size;
    return output;
}
",
    fragment: r"
static const float NGON_PI = 3.141592653589793;

// The corners of a polygon whose `ngon-corners` is `corners`.
float ngon_corners(float corners) {
    return clamp(floor(corners + 0.5), 3.0, 360.0);
}

float4 main(Varyings input) : SV_Target {
    float4 fragColor = 0;
#if defined(HAS_UNIFORM_u_radius)
    float radius = props.radius;
#else
    float radius = input.radius;
#endif
#if defined(HAS_UNIFORM_u_corners)
    float corners = props.corners;
#else
    float corners = input.corners;
#endif
#if defined(HAS_UNIFORM_u_rotate)
    float rotate = props.rotate;
#else
    float rotate = input.rotate;
#endif
#if defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = input.color;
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
#if defined(HAS_UNIFORM_u_stroke_width)
    float stroke_width = props.stroke_width;
#else
    float stroke_width = input.stroke_width;
#endif
#if defined(HAS_UNIFORM_u_stroke_color)
    float4 stroke_color = props.stroke_color;
#else
    float4 stroke_color = input.stroke_color;
#endif
#if defined(HAS_UNIFORM_u_stroke_opacity)
    float stroke_opacity = props.stroke_opacity;
#else
    float stroke_opacity = input.stroke_opacity;
#endif

    float sector = 2.0 * NGON_PI / ngon_corners(corners);

    // The fragment's angle clockwise from the first corner, and how far it
    // is along the normal of the nearest edge.
    float angle = (dot(input.local, input.local) > 0.0 ? atan2(input.local.x, -input.local.y) : 0.0) - rotate * NGON_PI / 180.0;
    float normal = (floor(angle / sector) + 0.5) * sector;
    float along = length(input.local) * cos(angle - normal);

    // The edges' distances from the center: the fill's, and the stroke's
    // outer edge's. The polygon fades in from the outer edge over its blur,
    // and over a pixel at least.
    float stroke = max(stroke_width, 0.0);
    float fill_edge = max(radius, 0.0) * cos(sector * 0.5);
    float outer_edge = fill_edge + stroke;
    float fade = max(blur * outer_edge, fwidth(along));
    float coverage = 1.0 - smoothstep(-fade, 0.0, along - outer_edge);
    float stroke_t = stroke < 0.01 ? 0.0 : smoothstep(-fade, 0.0, along - fill_edge);

    fragColor = coverage * lerp(color * opacity, stroke_color * stroke_opacity, stroke_t);
#ifdef TERRAIN
    fragColor *= input.visibility;
#endif
    return mln_fog(fragColor, input.position);
}
",
};
