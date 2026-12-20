pub(crate) const LOCATION_PUCK: mln_plugin::HlslSource<'static> = mln_plugin::HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 local_pos : TEXCOORD0;
    nointerpolation float4 style : TEXCOORD1;
    nointerpolation float4 fill : TEXCOORD2;
    nointerpolation float4 border : TEXCOORD3;
#ifdef TERRAIN
    nointerpolation float visibility : TEXCOORD4;
#endif
};
",
    vertex: r"

// How much of a shape's quad lies past its unit square, where its edge
// fades out.
static const float PUCK_MARGIN = 1.15;
#ifdef PROJECTION_GLOBE
static const float PUCK_GRID_HALF = 8.0;
#endif

// Where the fragment is in the shape's unit square.


Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#ifdef PROJECTION_GLOBE
    float2 local_pos = float2(input.a_pos) * (PUCK_MARGIN / PUCK_GRID_HALF);
#else
    float2 local_pos = float2(input.a_pos) * PUCK_MARGIN;
#endif
    // Over terrain, every part stands on the ground under the anchor.
#ifdef TERRAIN
    float height = drawableVector[ubo_index].ground.z;
    float view_height = paintParams.world_size.y / paintParams.pixel_ratio;
    output.visibility = ground_visibility(projectTileWithElevation(drawableVector[ubo_index].ground.xy, height), view_height);
#else
    float height = 0.0;
#endif
    if (drawableVector[ubo_index].ground.w > 0.5) {
        float4 pos = projectTileWithElevation(drawableVector[ubo_index].center, height);
        pos.xy += (drawableVector[ubo_index].axis_x * local_pos.x + drawableVector[ubo_index].axis_y * local_pos.y) * pos.w;
        output.position = pos;
    } else {
        float2 ground = drawableVector[ubo_index].center + drawableVector[ubo_index].axis_x * local_pos.x + drawableVector[ubo_index].axis_y * local_pos.y;
#ifdef PROJECTION_GLOBE
        float3 center_offset = projectToSphere(drawableVector[ubo_index].center + MLN_PROJECTION.translate, float2(0.0, 0.0));
        float3 unit_center = MLN_PROJECTION.anchor.xyz + center_offset;
        float3 raw_east = float3(unit_center.z, 0.0, -unit_center.x);
        float east_len = length(raw_east);
        float3 axis_east = east_len > 1e-6 ? raw_east / max(east_len, 1e-6) : float3(1.0, 0.0, 0.0);
        float3 axis_south = normalize(cross(axis_east, unit_center));
        float4 globe_axes = drawableVector[ubo_index].globe_axes;
        float2 ang = globe_axes.xy * local_pos.x + globe_axes.zw * local_pos.y;
        float3 tangent = axis_east * ang.x + axis_south * ang.y;
        float theta = length(ang);
        float2 sv = globeSinVersin(theta);
        float sinc = theta > 1e-6 ? sv.x / max(theta, 1e-6) : 1.0;
        float3 sphere_offset = center_offset + tangent * sinc - unit_center * sv.y;
        output.position = interpolateProjection(ground, sphere_offset, height);
#else
        output.position = projectTileWithElevation(ground, height);
#endif
    }
    output.local_pos = local_pos;
    output.style = drawableVector[ubo_index].style;
    output.fill = drawableVector[ubo_index].fill;
    output.border = drawableVector[ubo_index].border;
    return output;
}
",
    fragment: r"
// The color of the part's shape at the fragment.
float4 puck_shape(Varyings input) {
    float2 p = input.local_pos;
    int shape = int(input.style.x + 0.5);
    float radius = length(p);

    // Sample the sprite and compute derivatives unconditionally to stay in
    // uniform control flow across all shape modes.
    float2 uv = clamp(p * 0.5 + 0.5, float2(0.0, 0.0), float2(1.0, 1.0));
    float4 texel = sprite_tex_texture.SampleLevel(sprite_tex_sampler, uv, 0.0);
    float sdf_gamma = max(fwidth(texel.a) * 0.5, 0.02);
    float px_x = max(length(float2(ddx(p.x), ddy(p.x))), 0.000001);
    float px_y = max(length(float2(ddx(p.y), ddy(p.y))), 0.000001);
    float quad_inside = (1.0 - smoothstep(-0.5, 0.5, (abs(p.x) - 1.0) / px_x))
        * (1.0 - smoothstep(-0.5, 0.5, (abs(p.y) - 1.0) / px_y));

    // The arrow's signed distance: a triangle's, negative inside.
    float2 a = float2(0.0, -1.0);
    float2 b = float2(0.39, -0.28);
    float2 d = float2(-0.39, -0.28);
    float2 e0 = b - a;
    float2 e1 = d - b;
    float2 e2 = a - d;
    float2 v0 = p - a;
    float2 v1 = p - b;
    float2 v2 = p - d;
    float2 q0 = v0 - e0 * clamp(dot(v0, e0) / dot(e0, e0), 0.0, 1.0);
    float2 q1 = v1 - e1 * clamp(dot(v1, e1) / dot(e1, e1), 0.0, 1.0);
    float2 q2 = v2 - e2 * clamp(dot(v2, e2) / dot(e2, e2), 0.0, 1.0);
    float s = sign(e0.x * e2.y - e0.y * e2.x);
    float2 q = min(min(float2(dot(q0, q0), s * (v0.x * e0.y - v0.y * e0.x)),
                           float2(dot(q1, q1), s * (v1.x * e1.y - v1.y * e1.x))),
                           float2(dot(q2, q2), s * (v2.x * e2.y - v2.y * e2.x)));
    float arrow = -sqrt(q.x) * sign(q.y);

    // The distance from the edge, in device pixels, so that each edge
    // fades over one, and the angle from north, both with their rates.
    float distance = shape == 3 ? arrow : radius - 1.0;
    float pixel = max(length(float2(ddx(distance), ddy(distance))), 0.000001);
    float pixels = distance / pixel;
    float angle = atan2(abs(p.x), -p.y);
    float angle_pixel = max(length(float2(ddx(angle), ddy(angle))), 0.000001);
    float inside = 1.0 - smoothstep(-0.5, 0.5, pixels);

    if (shape == 4) {
        return texel * quad_inside;
    }
    if (shape == 5) {
        float sdf_cov = smoothstep(0.75 - sdf_gamma, 0.75 + sdf_gamma, texel.a);
        return input.fill * sdf_cov * quad_inside;
    }
    if (shape == 0) {
        // A disc with a border inside its edge.
        float width = input.style.w > 0.0 ? input.style.y / pixel : input.style.y;
        float ring = width > 0.0 ? smoothstep(-width - 0.5, -width + 0.5, pixels) : 0.0;
        return lerp(input.fill, input.border, ring) * inside;
    }
    float coverage = 1.0;
    if (shape == 1) {
        // A sector about north, fading outward.
        float half_width = input.style.z;
        if (half_width < 3.1415926) {
            coverage = 1.0 - smoothstep(half_width - angle_pixel, half_width + angle_pixel, angle);
        }
        coverage *= 1.0 - smoothstep(0.0, 1.0, radius);
    } else if (shape == 2) {
        // A soft disc.
        coverage = exp(-3.0 * radius * radius) * (1.0 - smoothstep(0.7, 1.0, radius));
    }
    return input.fill * coverage * inside;
}

float4 main(Varyings input) : SV_Target {
    float4 fragColor = 0;
    fragColor = puck_shape(input);
#ifdef TERRAIN
    fragColor *= input.visibility;
#endif
    return mln_fog(fragColor, input.position);
}
",
};
