//! The GLSL (for Vulkan, OpenGL, and OpenGL ES) of the parts'
//! program.

pub(crate) const VERTEX: &str = r"
// How much of a shape's quad lies past its unit square, where its edge
// fades out.
const highp float PUCK_MARGIN = 1.15;
#ifdef PROJECTION_GLOBE
const highp float PUCK_GRID_HALF = 8.0;
#endif

// Where the fragment is in the shape's unit square.
MLN_LOC(0) out highp vec2 v_point;
MLN_LOC(1) flat out highp vec4 v_style;
MLN_LOC(2) flat out highp vec4 v_fill;
MLN_LOC(3) flat out highp vec4 v_border;
#ifdef TERRAIN
// How much of the part the ground in front of its anchor leaves.
MLN_LOC(4) flat out highp float v_visibility;
#endif

void main() {
#ifdef PROJECTION_GLOBE
    highp vec2 point = vec2(a_pos) * (PUCK_MARGIN / PUCK_GRID_HALF);
#else
    highp vec2 point = vec2(a_pos) * PUCK_MARGIN;
#endif
    // Over terrain, every part stands on the ground under the anchor.
#ifdef TERRAIN
    highp float height = MLN_ELEM(drawableVector).ground.z;
    highp float view_height = paintParams.world_size.y / paintParams.pixel_ratio;
    v_visibility = ground_visibility(projectTileWithElevation(MLN_ELEM(drawableVector).ground.xy, height), view_height);
#else
    highp float height = 0.0;
#endif
    if (MLN_ELEM(drawableVector).ground.w > 0.5) {
        highp vec4 pos = projectTileWithElevation(MLN_ELEM(drawableVector).center, height);
        gl_Position = vec4(
            pos.xy + (MLN_ELEM(drawableVector).axis_x * point.x + MLN_ELEM(drawableVector).axis_y * point.y) * pos.w,
            pos.zw
        );
    } else {
        highp vec2 ground = MLN_ELEM(drawableVector).center + MLN_ELEM(drawableVector).axis_x * point.x + MLN_ELEM(drawableVector).axis_y * point.y;
#ifdef PROJECTION_GLOBE
        highp vec3 center_offset = projectToSphere(MLN_ELEM(drawableVector).center + MLN_PROJECTION.translate, vec2(0.0, 0.0));
        highp vec3 unit_center = MLN_PROJECTION.anchor.xyz + center_offset;
        highp vec3 raw_east = vec3(unit_center.z, 0.0, -unit_center.x);
        highp float east_len = length(raw_east);
        highp vec3 axis_east = east_len > 1e-6 ? raw_east / max(east_len, 1e-6) : vec3(1.0, 0.0, 0.0);
        highp vec3 axis_south = normalize(cross(axis_east, unit_center));
        highp vec4 globe_axes = MLN_ELEM(drawableVector).globe_axes;
        highp vec2 ang = globe_axes.xy * point.x + globe_axes.zw * point.y;
        highp vec3 tangent = axis_east * ang.x + axis_south * ang.y;
        highp float theta = length(ang);
        highp vec2 sv = globeSinVersin(theta);
        highp float sinc = theta > 1e-6 ? sv.x / max(theta, 1e-6) : 1.0;
        highp vec3 sphere_offset = center_offset + tangent * sinc - unit_center * sv.y;
        gl_Position = interpolateProjection(ground, sphere_offset, height);
#else
        gl_Position = projectTileWithElevation(ground, height);
#endif
    }
    v_point = point;
    v_style = MLN_ELEM(drawableVector).style;
    v_fill = MLN_ELEM(drawableVector).fill;
    v_border = MLN_ELEM(drawableVector).border;
}
";

pub(crate) const FRAGMENT: &str = r"
MLN_LOC(0) in highp vec2 v_point;
MLN_LOC(1) flat in highp vec4 v_style;
MLN_LOC(2) flat in highp vec4 v_fill;
MLN_LOC(3) flat in highp vec4 v_border;
#ifdef TERRAIN
MLN_LOC(4) flat in highp float v_visibility;
#endif

// The color of the part's shape at the fragment.
highp vec4 puck_shape() {
    highp vec2 p = v_point;
    int shape = int(v_style.x + 0.5);
    highp float radius = length(p);

    // Sample the sprite and compute derivatives unconditionally to stay in
    // uniform control flow across all shape modes.
    highp vec2 uv = clamp(p * 0.5 + 0.5, vec2(0.0), vec2(1.0));
    highp vec4 texel = textureLod(u_sprite_tex, uv, 0.0);
    highp float sdf_gamma = max(fwidth(texel.a) * 0.5, 0.02);
    highp float px_x = max(length(vec2(dFdx(p.x), dFdy(p.x))), 0.000001);
    highp float px_y = max(length(vec2(dFdx(p.y), dFdy(p.y))), 0.000001);
    highp float quad_inside = (1.0 - smoothstep(-0.5, 0.5, (abs(p.x) - 1.0) / px_x))
        * (1.0 - smoothstep(-0.5, 0.5, (abs(p.y) - 1.0) / px_y));

    // The arrow's signed distance: a triangle's, negative inside.
    highp vec2 a = vec2(0.0, -1.0);
    highp vec2 b = vec2(0.39, -0.28);
    highp vec2 d = vec2(-0.39, -0.28);
    highp vec2 e0 = b - a;
    highp vec2 e1 = d - b;
    highp vec2 e2 = a - d;
    highp vec2 v0 = p - a;
    highp vec2 v1 = p - b;
    highp vec2 v2 = p - d;
    highp vec2 q0 = v0 - e0 * clamp(dot(v0, e0) / dot(e0, e0), 0.0, 1.0);
    highp vec2 q1 = v1 - e1 * clamp(dot(v1, e1) / dot(e1, e1), 0.0, 1.0);
    highp vec2 q2 = v2 - e2 * clamp(dot(v2, e2) / dot(e2, e2), 0.0, 1.0);
    highp float s = sign(e0.x * e2.y - e0.y * e2.x);
    highp vec2 q = min(min(vec2(dot(q0, q0), s * (v0.x * e0.y - v0.y * e0.x)),
                           vec2(dot(q1, q1), s * (v1.x * e1.y - v1.y * e1.x))),
                           vec2(dot(q2, q2), s * (v2.x * e2.y - v2.y * e2.x)));
    highp float arrow = -sqrt(q.x) * sign(q.y);

    // The distance from the edge, in device pixels, so that each edge
    // fades over one, and the angle from north, both with their rates.
    highp float distance = shape == 3 ? arrow : radius - 1.0;
    highp float pixel = max(length(vec2(dFdx(distance), dFdy(distance))), 0.000001);
    highp float pixels = distance / pixel;
    highp float angle = atan(abs(p.x), -p.y);
    highp float angle_pixel = max(length(vec2(dFdx(angle), dFdy(angle))), 0.000001);
    highp float inside = 1.0 - smoothstep(-0.5, 0.5, pixels);

    if (shape == 4) {
        return texel * quad_inside;
    }
    if (shape == 5) {
        highp float sdf_cov = smoothstep(0.75 - sdf_gamma, 0.75 + sdf_gamma, texel.a);
        return v_fill * sdf_cov * quad_inside;
    }
    if (shape == 0) {
        // A disc with a border inside its edge.
        highp float width = v_style.w > 0.0 ? v_style.y / pixel : v_style.y;
        highp float ring = width > 0.0 ? smoothstep(-width - 0.5, -width + 0.5, pixels) : 0.0;
        return mix(v_fill, v_border, ring) * inside;
    }
    highp float coverage = 1.0;
    if (shape == 1) {
        // A sector about north, fading outward.
        highp float half_width = v_style.z;
        if (half_width < 3.1415926) {
            coverage = 1.0 - smoothstep(half_width - angle_pixel, half_width + angle_pixel, angle);
        }
        coverage *= 1.0 - smoothstep(0.0, 1.0, radius);
    } else if (shape == 2) {
        // A soft disc.
        coverage = exp(-3.0 * radius * radius) * (1.0 - smoothstep(0.7, 1.0, radius));
    }
    return v_fill * coverage * inside;
}

void main() {
    fragColor = puck_shape();
#ifdef TERRAIN
    fragColor *= v_visibility;
#endif
    fragColor = mln_fog(fragColor, gl_FragCoord.w);
}
";
