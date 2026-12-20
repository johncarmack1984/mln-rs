//! The MSL of the parts' program.

pub(crate) const SOURCE: &str = r"

// How much of a shape's quad lies past its unit square, where its edge
// fades out.
constant float PUCK_MARGIN = 1.15;
#if defined(PROJECTION_GLOBE)
constant float PUCK_GRID_HALF = 8.0;
#endif

struct FragmentStage {
    float4 position [[position, invariant]];
    // Where the fragment is in the shape's unit square.
    float2 point;
    float4 style [[flat]];
    float4 fill [[flat]];
    float4 border [[flat]];
#if defined(TERRAIN)
    // How much of the part the ground in front of its anchor leaves.
    float visibility [[flat]];
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    device const PartDraw& drawable = drawableVector[uboIndex];
    device const ProjectionUBO& projection = projectionVector[uboIndex];

#if defined(PROJECTION_GLOBE)
    const float2 point = float2(vertx.pos) * (PUCK_MARGIN / PUCK_GRID_HALF);
#else
    const float2 point = float2(vertx.pos) * PUCK_MARGIN;
#endif
    // Over terrain, every part stands on the ground under the anchor.
#if defined(TERRAIN)
    const float height = drawable.ground.z;
    const float view_height = paintParams.world_size.y / paintParams.pixel_ratio;
    const float visibility = ground_visibility(projectTileWithElevation(drawable.ground.xy, height, projection), view_height, ground_depth);
#else
    const float height = 0.0;
#endif
    float4 position;
    if (drawable.ground.w > 0.5) {
        position = projectTileWithElevation(drawable.center, height, projection);
        position.xy += (drawable.axis_x * point.x + drawable.axis_y * point.y) * position.w;
    } else {
        const float2 ground = drawable.center + drawable.axis_x * point.x + drawable.axis_y * point.y;
#if defined(PROJECTION_GLOBE)
        const float3 center_offset = projectToSphere(drawable.center + projection.translate, float2(0.0, 0.0), projection);
        const float3 unit_center = projection.anchor.xyz + center_offset;
        const float3 raw_east = float3(unit_center.z, 0.0, -unit_center.x);
        const float east_len = length(raw_east);
        const float3 axis_east = east_len > 1e-6 ? raw_east / max(east_len, 1e-6) : float3(1.0, 0.0, 0.0);
        const float3 axis_south = normalize(cross(axis_east, unit_center));
        const float4 globe_axes = drawable.globe_axes;
        const float2 ang = globe_axes.xy * point.x + globe_axes.zw * point.y;
        const float3 tangent = axis_east * ang.x + axis_south * ang.y;
        const float theta = length(ang);
        const float2 sv = globeSinVersin(theta);
        const float sinc = theta > 1e-6 ? sv.x / max(theta, 1e-6) : 1.0;
        const float3 sphere_offset = center_offset + tangent * sinc - unit_center * sv.y;
        position = interpolateProjection(ground, sphere_offset, height, projection);
#else
        position = projectTileWithElevation(ground, height, projection);
#endif
    }
    return {
        .position = position,
        .point = point,
        .style = drawable.style,
        .fill = drawable.fill,
        .border = drawable.border,
#if defined(TERRAIN)
        .visibility = visibility,
#endif
    };
}

// The color of the part's shape at the fragment.
float4 puck_shape(FragmentStage in, float4 texel) {
    const float2 p = in.point;
    const int shape = int(in.style.x + 0.5);
    const float radius = length(p);

    // Compute derivatives unconditionally to stay in uniform control flow
    // across all shape modes.
    const float sdf_gamma = max(fwidth(texel.a) * 0.5, 0.02);
    const float px_x = max(length(float2(dfdx(p.x), dfdy(p.x))), 0.000001);
    const float px_y = max(length(float2(dfdx(p.y), dfdy(p.y))), 0.000001);
    const float quad_inside = (1.0 - smoothstep(-0.5, 0.5, (abs(p.x) - 1.0) / px_x))
        * (1.0 - smoothstep(-0.5, 0.5, (abs(p.y) - 1.0) / px_y));

    // The arrow's signed distance: a triangle's, negative inside.
    const float2 a = float2(0.0, -1.0);
    const float2 b = float2(0.39, -0.28);
    const float2 d = float2(-0.39, -0.28);
    const float2 e0 = b - a;
    const float2 e1 = d - b;
    const float2 e2 = a - d;
    const float2 v0 = p - a;
    const float2 v1 = p - b;
    const float2 v2 = p - d;
    const float2 q0 = v0 - e0 * clamp(dot(v0, e0) / dot(e0, e0), 0.0, 1.0);
    const float2 q1 = v1 - e1 * clamp(dot(v1, e1) / dot(e1, e1), 0.0, 1.0);
    const float2 q2 = v2 - e2 * clamp(dot(v2, e2) / dot(e2, e2), 0.0, 1.0);
    const float s = sign(e0.x * e2.y - e0.y * e2.x);
    const float2 q = min(min(float2(dot(q0, q0), s * (v0.x * e0.y - v0.y * e0.x)),
                             float2(dot(q1, q1), s * (v1.x * e1.y - v1.y * e1.x))),
                             float2(dot(q2, q2), s * (v2.x * e2.y - v2.y * e2.x)));
    const float arrow = -sqrt(q.x) * sign(q.y);

    // The distance from the edge, in device pixels, so that each edge
    // fades over one, and the angle from north, both with their rates.
    const float distance = shape == 3 ? arrow : radius - 1.0;
    const float pixel = max(length(float2(dfdx(distance), dfdy(distance))), 0.000001);
    const float pixels = distance / pixel;
    const float angle = atan2(abs(p.x), -p.y);
    const float angle_pixel = max(length(float2(dfdx(angle), dfdy(angle))), 0.000001);
    const float inside = 1.0 - smoothstep(-0.5, 0.5, pixels);

    if (shape == 4) {
        return texel * quad_inside;
    }
    if (shape == 5) {
        const float sdf_cov = smoothstep(0.75 - sdf_gamma, 0.75 + sdf_gamma, texel.a);
        return in.fill * sdf_cov * quad_inside;
    }
    if (shape == 0) {
        // A disc with a border inside its edge.
        const float width = in.style.w > 0.0 ? in.style.y / pixel : in.style.y;
        const float ring = width > 0.0 ? smoothstep(-width - 0.5, -width + 0.5, pixels) : 0.0;
        return mix(in.fill, in.border, ring) * inside;
    }
    float coverage = 1.0;
    if (shape == 1) {
        // A sector about north, fading outward.
        const float half_width = in.style.z;
        if (half_width < 3.1415926) {
            coverage = 1.0 - smoothstep(half_width - angle_pixel, half_width + angle_pixel, angle);
        }
        coverage *= 1.0 - smoothstep(0.0, 1.0, radius);
    } else if (shape == 2) {
        // A soft disc.
        coverage = exp(-3.0 * radius * radius) * (1.0 - smoothstep(0.7, 1.0, radius));
    }
    return in.fill * coverage * inside;
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    const float2 uv = clamp(in.point * 0.5 + 0.5, float2(0.0), float2(1.0));
    const float4 texel = float4(sprite_tex.sample(sprite_tex_sampler, uv, level(0.0)));
    float4 color_out = puck_shape(in, texel);
#if defined(TERRAIN)
    color_out *= in.visibility;
#endif
    return half4(mln_fog(float4(color_out), in.position.w, paintParams));
}
";
