use mln_engine::draw::shadow::hlsl::{SHADOW_PROJECT, SHADOW_SAMPLE};
use mln_gfx::shaders::source::HlslSource;

use crate::layers::tile_coverage::CLIP_HLSL;

const IFDEF_SHADOWS: &str = "#ifdef SHADOWS\n";
const IFDEF_LINE_HEIGHT: &str = "#ifdef LINE_HEIGHT\n";
const ENDIF: &str = "#endif\n";

/// Receiver derivatives must precede tile/antimeridian/depth discards.
const SAMPLE_LINE_SHADOW: &str = mln_gfx::minify_hlsl!(
    r"
#ifdef PROJECTION_GLOBE
    float ndotl = mln_globe_ndotl(input.globe_normal);
#else
    float ndotl = paintParams.light_ambient.w;
#endif
#ifdef SHADOWS
    float shadow_occlusion = shadow_occluded(input.shadow_coord, shadow.depth_bias, shadow.penumbra, ndotl > 0.0, true);
#endif
"
);

/// Depth needs paint and coverage only. Shade surviving color fragments.
const FINISH_RAISED_LINE: &str = mln_gfx::minify_hlsl!(
    r"
    // Depth is binary. Keep opaque paint inside the half-coverage
    // contour, including dash edges.
    if (props.line_pass != 0u) {
        if (opacity < 1.0 || color.a < 1.0 || alpha < 0.5) {
            discard;
        }
        return float4(0.0, 0.0, 0.0, 0.0);
    }
#endif
    float4 surface = color * (alpha * opacity);
    float4 lighting = mln_light(surface, ndotl, props.lighting_mix);
#ifdef SHADOWS
    float3 indirect = mln_light(surface, ndotl * (1.0 - shadow.intensity), 1.0).rgb;
    float3 shadowed = lerp(surface.rgb * (1.0 - shadow.ground_darkening), indirect, props.lighting_mix);
    lighting.rgb = lerp(lighting.rgb, shadowed, shadow_occlusion);
#endif
    float4 drawn = mln_fog(lighting, input.position);
#ifdef LINE_HEIGHT
    drawn *= props.raised_opacity;
#endif
    return drawn;
}
"
);

const LINE_RIGHT: &str = mln_gfx::minify_hlsl!(
    r"
// Project the incoming and outgoing tangents before choosing a join.
// Homogeneous differences preserve direction across the camera plane.
float3 line_right(float4 at, float4 before, float4 after, float2 units, float side, float turn, float min_cos, float2 lengths, float focal) {
    // Which way a point moves, however far it goes, even from behind the camera.
    float2 arrives = (at.xy * before.w - before.xy * at.w) * units;
    float2 leaves = (after.xy * at.w - at.xy * after.w) * units;
    float shortest = 1e-4 * at.w * at.w;
    if (length(leaves) <= shortest) {
        leaves = length(arrives) > shortest ? arrives : float2(1.0, 0.0);
    }
    if (length(arrives) <= shortest) {
        arrives = leaves;
    }
    float2 per_pixel = lengths * focal * at.w / max(float2(length(arrives), length(leaves)), float2(shortest, shortest));
    arrives = normalize(arrives);
    leaves = normalize(leaves);
    float cos_angle = dot(arrives, leaves);
    float cos_half_angle = sqrt(max(0.5 + 0.5 * cos_angle, 0.0));
    float2 way = (arrives + leaves) / max(2.0 * cos_half_angle * cos_half_angle, 1e-6);
    float sin_angle = arrives.x * leaves.y - arrives.y * leaves.x;
    if (cos_half_angle < (sin_angle * side > 0.0 ? 0.5 : min_cos)) {
        float angle = atan2(sin_angle, cos_angle) * turn;
        way = float2(arrives.x * cos(angle) - arrives.y * sin(angle), arrives.x * sin(angle) + arrives.y * cos(angle));
    }
    float2 right = float2(-way.y, way.x);
    float along = lerp(dot(right, arrives) * per_pixel.x, dot(right, leaves) * per_pixel.y, turn);
    return float3(right, along);
}
"
);

const PROJECT_LINE_HEAD: &str = mln_gfx::minify_hlsl!(
    r"
// The maximum allowed miter limit is 2.0 at the moment. The extrude normal is stored
// in a byte (-128..127). We scale regular normals up to length 63, but there are also
// 'special' normals that have a bigger length (of up to 126 in this case).
#define LINE_NORMAL_SCALE (1.0 / 63.0)

float project_line(VertexInput input, inout Varyings output, float gapwidth, float offset, float width, float2 path) {
    // the distance over which the line edge fades out.
    // Retina devices need a smaller distance to avoid aliasing.
    float ANTIALIASING = 1.0 / paintParams.pixel_ratio / 2.0;

    float2 pos_normal = float2(input.a_pos_normal);
    float2 pos = floor(pos_normal * 0.5);

    // x is 1 if it's a round cap, 0 otherwise
    // y is 1 if the normal points up, and -1 if it points down
    // We store these in the least significant bit of input.a_pos_normal
    float2 normal = pos_normal - 2.0 * pos;
    normal.y = normal.y * 2.0 - 1.0;
    output.normal = normal;

    float halfwidth = width / 2.0;

    float inset = gapwidth + (gapwidth > 0.0 ? ANTIALIASING : 0.0);
    float outset = gapwidth + halfwidth * (gapwidth > 0.0 ? 2.0 : 1.0) + (halfwidth == 0.0 ? 0.0 : ANTIALIASING);
"
);

const PROJECT_MAP: &str = mln_gfx::minify_hlsl!(
    r"
    float2 a_extrude = float2(input.a_data.xy);
    // Scale the extrusion vector down to a normal and then up by the line width
    // of this vertex.
    float2 dist = outset * a_extrude * LINE_NORMAL_SCALE;

    // Offset the line to the side: along the miter vector of a join, which
    // every vertex of the join shares, and the vertex's normal elsewhere.
    float2 offset2 = offset * float2(input.a_data.zw) * LINE_NORMAL_SCALE * normal.y;

    float ratio = drawableVector[ubo_index].ratio;
#ifdef PROJECTION_GLOBE
    float adjustedThickness = projectLineThickness(pos.y);
    float2 extrudedPos = pos + (offset2 + dist) / ratio * adjustedThickness;
#ifdef LINE_HEIGHT
    float4 projected_no_extrude = projectTileFor3D(pos + offset2 / ratio * adjustedThickness, input.a_height);
    output.position = projectTileFor3D(extrudedPos, input.a_height);
#else
    float4 projected_no_extrude = projectTile(pos + offset2 / ratio * adjustedThickness);
    output.position = projectTile(extrudedPos);
#endif
    output.tile_x = antimeridianClipX(extrudedPos);
    output.globe_normal = globeSurfaceNormal(extrudedPos, float2(0.0, 0.0));
    float4 projected_extrude = output.position - projected_no_extrude;
#else
    float adjustedThickness = 1.0;
    float4 projected_extrude = mul(MLN_PROJECTION.matrix, float4(dist / ratio, 0.0, 0.0));
#ifdef LINE_HEIGHT
    float2 extrudedPos = pos + (offset2 + dist) / ratio;
    output.position = mul(MLN_PROJECTION.matrix, float4(pos + offset2 / ratio, input.a_height, 1.0)) + projected_extrude;
#else
    output.position = applyLayerDepth(mul(MLN_PROJECTION.matrix, float4(pos + offset2 / ratio, 0.0, 1.0)) + projected_extrude);
#endif
#endif
    float linesofar = path.x - offset * path.y * adjustedThickness / ratio;
"
);

const PROJECT_VIEWPORT: &str = mln_gfx::minify_hlsl!(
    r"
    float4 center = projectTileFor3D(pos, input.a_heights.y);
    float4 before = projectTileFor3D(float2(input.a_neighbors.xy), input.a_heights.x);
    float4 after = projectTileFor3D(float2(input.a_neighbors.zw), input.a_heights.z);
    float turn = float(input.a_join_data.w) / 63.0;
    float threshold = float(input.a_join_data.y) / 65534.0;
    float2 lengths = input.a_lengths;
    float3 sideways = line_right(center, before, after, paintParams.units_to_pixels, -normal.y, turn, threshold, lengths, paintParams.camera_to_center_distance);
    float2 right = sideways.xy;
    float2 dist = outset * (-normal.y * right + float2(right.y, -right.x) * (float(input.a_join_data.z) - 1.0));
    float2 to_clip = paintParams.camera_to_center_distance / paintParams.units_to_pixels;
    float4 projected_extrude = float4(dist * to_clip, 0.0, 0.0);
    output.position = center + float4(-offset * right * to_clip, 0.0, 0.0) + projected_extrude;
    float2 extrudedPos = pos;
#ifdef PROJECTION_GLOBE
    output.tile_x = antimeridianClipX(pos);
    output.globe_normal = globeSurfaceNormal(pos, float2(0.0, 0.0));
#endif
    float linesofar = path.x + (-normal.y * outset - offset) * sideways.z;
"
);

const PROJECT_LINE_TAIL: &str = mln_gfx::minify_hlsl!(
    r"
#ifdef LINE_HEIGHT
    output.tile_at = (extrudedPos - drawableVector[ubo_index].tile_part.xy) * drawableVector[ubo_index].tile_part.zw;
#ifdef PROJECTION_GLOBE
    output.position.z = min(output.position.z, output.position.w * 0.999999);
#endif
    // Preserve the projected footprint of casters above the shadow volume.
    if (props.line_pass == 2u) {
        output.position.z = max(output.position.z, 0.0);
    }
#endif
#ifdef SHADOWS
    output.shadow_coord = shadow_coord_3d(
#ifdef LINE_HEIGHT
        extrudedPos, input.a_height,
#else
        pos, 0.0,
#endif
        drawableVector[ubo_index].shadow_flat, shadow.flat_z, drawableVector[ubo_index].shadow_globe.xyz,
        shadow.row0.xyz, shadow.row1.xyz, shadow.row2.xyz);
#endif

    // calculate how much the perspective view squishes or stretches the extrude
    float extrude_length_without_perspective = length(dist);
    float extrude_length_with_perspective = length(projected_extrude.xy / output.position.w * paintParams.units_to_pixels);
    if (props.line_pass == 2u) {
        extrude_length_with_perspective = extrude_length_without_perspective;
    }
    output.gamma_scale = extrude_length_without_perspective / extrude_length_with_perspective;

    output.width2 = float2(outset, inset);
    return linesofar;
}
"
);

const LINE_SHARED: &str = mln_gfx::minify_hlsl!(
    r"
struct Varyings {
    float4 position : SV_Position;
    float2 normal : TEXCOORD0;
    float2 width2 : TEXCOORD1;
    float gamma_scale : TEXCOORD2;
#ifdef LINE_GRADIENT
    float2 uv : TEXCOORD3;
#elif !defined(HAS_UNIFORM_u_color)
    float4 color : TEXCOORD3;
#endif
#if !defined(HAS_UNIFORM_u_blur)
    float blur : TEXCOORD4;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity : TEXCOORD5;
#endif
#ifdef PROJECTION_GLOBE
    float tile_x : TEXCOORD6;
    float3 globe_normal : TEXCOORD7;
#endif
#ifdef LINE_HEIGHT
    float2 tile_at : TEXCOORD8;
#endif
#ifdef SHADOWS
    float3 shadow_coord : TEXCOORD9;
#endif
};
"
);

const LINE_VERTEX_MAIN: &str = mln_gfx::minify_hlsl!(
    r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#ifdef LINE_GRADIENT
    // Along the row of the tile's color ramp that covers the clipped line.
    output.uv = float2(input.a_progress.x, (input.a_progress.y + 0.5) / drawableVector[ubo_index].ramp_height);
#elif !defined(HAS_UNIFORM_u_color)
    output.color = row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 28u, drawableVector[ubo_index].color_t);
#endif

#ifndef HAS_UNIFORM_u_blur
    output.blur = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    output.opacity = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].opacity_t);
#endif

#ifndef HAS_UNIFORM_u_gapwidth
    float gapwidth = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].gapwidth_t) / 2.0;
#else
    float gapwidth = props.gapwidth / 2.0;
#endif

#ifndef HAS_UNIFORM_u_offset
    float offset = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 16u, drawableVector[ubo_index].offset_t) * -1.0;
#else
    float offset = props.offset * -1.0;
#endif

#ifndef HAS_UNIFORM_u_width
    float width = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u, drawableVector[ubo_index].width_t);
#else
    float width = props.width;
#endif

    project_line(input, output, gapwidth, offset, width, float2(0.0, 0.0));
    return output;
}
"
);

const LINE_FRAGMENT: &[&str] = &[
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    mln_gfx::minify_hlsl!("float4 main(Varyings input) : SV_Target {"),
    SAMPLE_LINE_SHADOW,
    mln_gfx::minify_hlsl!(
        r"
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(input.tile_x)) {
        discard;
    }
#endif

#ifdef LINE_GRADIENT
    float4 color = color_ramp_texture.Sample(color_ramp_sampler, input.uv);
#elif defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = input.color;
#endif

#ifdef HAS_UNIFORM_u_blur
    float blur = props.blur;
#else
    float blur = input.blur;
#endif

#ifdef HAS_UNIFORM_u_opacity
    float opacity = props.opacity;
#else
    float opacity = input.opacity;
#endif

    // Calculate the distance of the pixel from the line in pixels.
    float dist = length(input.normal) * input.width2.x;

    // Calculate the antialiasing fade factor. This is either when fading in
    // the line in case of an offset line (input.width2.y) or when fading out
    // (input.width2.x)
    float blur2 = (blur + 1.0 / paintParams.pixel_ratio) * input.gamma_scale;
    float alpha = clamp(min(dist - (input.width2.y - blur2), input.width2.x - dist) / blur2, 0.0, 1.0);
"
    ),
    IFDEF_LINE_HEIGHT,
    CLIP_HLSL,
    FINISH_RAISED_LINE,
];

pub(crate) const LINE: HlslSource = HlslSource {
    shared: LINE_SHARED,
    vertex: &[
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        PROJECT_LINE_HEAD,
        PROJECT_MAP,
        PROJECT_LINE_TAIL,
        LINE_VERTEX_MAIN,
    ],
    fragment: LINE_FRAGMENT,
};

pub(crate) const LINE_VIEWPORT: HlslSource = HlslSource {
    shared: LINE_SHARED,
    vertex: &[
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        LINE_RIGHT,
        PROJECT_LINE_HEAD,
        PROJECT_VIEWPORT,
        PROJECT_LINE_TAIL,
        LINE_VERTEX_MAIN,
    ],
    fragment: LINE_FRAGMENT,
};

const LINE_PHASE: &str = mln_gfx::minify_hlsl!(
    r"
// Each block holds 256 * 256 tile units. Reduce between multiplies
// to keep the fractional repeat at high zoom.
float line_phase(float blocks, float period) {
    if (blocks == 0.0 || period <= 0.0) { return 0.0; }
    float part = modulo(blocks, period) * 256.0;
    return modulo(modulo(part, period) * 256.0, period) / period;
}
"
);

const LINE_PATTERN_SHARED: &str = mln_gfx::minify_hlsl!(
    r"
struct Varyings {
    float4 position : SV_Position;
    float2 normal : TEXCOORD0;
    float2 width2 : TEXCOORD1;
    float gamma_scale : TEXCOORD2;
    float linesofar : TEXCOORD3;
    nointerpolation float blocks : TEXCOORD13;
#if !defined(HAS_UNIFORM_u_blur)
    float blur : TEXCOORD4;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity : TEXCOORD5;
#endif
#if !defined(HAS_UNIFORM_u_pattern_from)
    nointerpolation float4 pattern_from : TEXCOORD6;
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
    nointerpolation float4 pattern_to : TEXCOORD7;
#endif
#if !defined(HAS_UNIFORM_u_width)
    float floorwidth : TEXCOORD8;
#endif
#ifdef PROJECTION_GLOBE
    float tile_x : TEXCOORD9;
    float3 globe_normal : TEXCOORD10;
#endif
#ifdef LINE_HEIGHT
    float2 tile_at : TEXCOORD11;
#endif
#ifdef SHADOWS
    float3 shadow_coord : TEXCOORD12;
#endif
};
"
);

const LINE_PATTERN_VERTEX_MAIN: &str = mln_gfx::minify_hlsl!(
    r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#ifndef HAS_UNIFORM_u_blur
    output.blur = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    output.opacity = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].opacity_t);
#endif

#ifndef HAS_UNIFORM_u_gapwidth
    float gapwidth = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].gapwidth_t) / 2.0;
#else
    float gapwidth = props.gapwidth / 2.0;
#endif

#ifndef HAS_UNIFORM_u_offset
    float offset = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 16u, drawableVector[ubo_index].offset_t) * -1.0;
#else
    float offset = props.offset * -1.0;
#endif

#ifndef HAS_UNIFORM_u_width
    float width = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u, drawableVector[ubo_index].width_t);
#else
    float width = props.width;
#endif

#ifndef HAS_UNIFORM_u_pattern_from
    output.pattern_from = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 28u);
#endif

#ifndef HAS_UNIFORM_u_pattern_to
    output.pattern_to = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 28u);
#endif
#ifndef HAS_UNIFORM_u_width
    output.floorwidth = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u, drawableVector[ubo_index].floorwidth_t);
#endif

    output.linesofar = project_line(input, output, gapwidth, offset, width, input.a_path.xy);
    output.blocks = input.a_path.z;
    return output;
}
"
);

const LINE_PATTERN_FRAGMENT: &[&str] = &[
    LINE_PHASE,
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    mln_gfx::minify_hlsl!("float4 main(Varyings input) : SV_Target {"),
    SAMPLE_LINE_SHADOW,
    mln_gfx::minify_hlsl!(
        r"
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(input.tile_x)) {
        discard;
    }
#endif

#ifdef HAS_UNIFORM_u_blur
    float blur = props.blur;
#else
    float blur = input.blur;
#endif

#ifdef HAS_UNIFORM_u_opacity
    float opacity = props.opacity;
#else
    float opacity = input.opacity;
#endif

#ifdef HAS_UNIFORM_u_pattern_from
    float4 pattern_from = tilePropsVector[ubo_index].pattern_from;
#else
    float4 pattern_from = input.pattern_from;
#endif

#ifdef HAS_UNIFORM_u_pattern_to
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = input.pattern_to;
#endif

    float2 pattern_tl_a = pattern_from.xy;
    float2 pattern_br_a = pattern_from.zw;
    float2 pattern_tl_b = pattern_to.xy;
    float2 pattern_br_b = pattern_to.zw;

    float4 tile_scale = tilePropsVector[ubo_index].scale;
    float tileZoomRatio = tile_scale.x;
    float fromScale = tile_scale.y;
    float toScale = tile_scale.z;
    float fade = tile_scale.w;

    // A line pattern stretches its height to `floorwidth` and keeps its aspect
    // ratio along the line, so any image pixel ratio cancels out.
    float2 display_size_a = pattern_br_a - pattern_tl_a;
    float2 display_size_b = pattern_br_b - pattern_tl_b;

    float2 pattern_size_a = float2(display_size_a.x * fromScale / tileZoomRatio, display_size_a.y);
    float2 pattern_size_b = float2(display_size_b.x * toScale / tileZoomRatio, display_size_b.y);

#if defined(HAS_UNIFORM_u_width)
    float floorwidth = props.floorwidth;
#else
    float floorwidth = input.floorwidth;
#endif
    float aspect_a = display_size_a.y / floorwidth;
    float aspect_b = display_size_b.y / floorwidth;

    // Calculate the distance of the pixel from the line in pixels.
    float dist = length(input.normal) * input.width2.x;

    // Calculate the antialiasing fade factor. This is either when fading in
    // the line in case of an offset line (input.width2.y) or when fading out
    // (input.width2.x)
    float blur2 = (blur + 1.0 / paintParams.pixel_ratio) * input.gamma_scale;
    float alpha = clamp(min(dist - (input.width2.y - blur2), input.width2.x - dist) / blur2, 0.0, 1.0);

    float y = 0.5 * input.normal.y + 0.5;

    float2 texel_size = 1.0 / tilePropsVector[ubo_index].texsize;
    float2 half_texel = 0.5 * texel_size;
    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color_a = (float4)0.0;
    if (fade < 1.0) {
        float phase_a = line_phase(input.blocks, pattern_size_a.x / max(aspect_a, 1e-6));
        float x_a = modulo(input.linesofar / pattern_size_a.x * aspect_a + phase_a, 1.0);
        float2 pos_a = atlas_pos((pattern_tl_a - 1.0) * texel_size, (pattern_br_a - pattern_tl_a + 2.0) * texel_size * float2(x_a, y));
        pos_a = clamp(pos_a, (pattern_tl_a - 1.0) * texel_size + half_texel, (pattern_br_a + 1.0) * texel_size - half_texel);
        color_a = image_texture.Sample(image_sampler, pos_a);
    }
    float4 color_b = (float4)0.0;
    if (fade > 0.0) {
        float phase_b = line_phase(input.blocks, pattern_size_b.x / max(aspect_b, 1e-6));
        float x_b = modulo(input.linesofar / pattern_size_b.x * aspect_b + phase_b, 1.0);
        float2 pos_b = atlas_pos((pattern_tl_b - 1.0) * texel_size, (pattern_br_b - pattern_tl_b + 2.0) * texel_size * float2(x_b, y));
        pos_b = clamp(pos_b, (pattern_tl_b - 1.0) * texel_size + half_texel, (pattern_br_b + 1.0) * texel_size - half_texel);
        color_b = image_texture.Sample(image_sampler, pos_b);
    }

    float4 color = lerp(color_a, color_b, fade);
"
    ),
    IFDEF_LINE_HEIGHT,
    CLIP_HLSL,
    FINISH_RAISED_LINE,
];

pub(crate) const LINE_PATTERN: HlslSource = HlslSource {
    shared: LINE_PATTERN_SHARED,
    vertex: &[
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        PROJECT_LINE_HEAD,
        PROJECT_MAP,
        PROJECT_LINE_TAIL,
        LINE_PATTERN_VERTEX_MAIN,
    ],
    fragment: LINE_PATTERN_FRAGMENT,
};

pub(crate) const LINE_PATTERN_VIEWPORT: HlslSource = HlslSource {
    shared: LINE_PATTERN_SHARED,
    vertex: &[
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        LINE_RIGHT,
        PROJECT_LINE_HEAD,
        PROJECT_VIEWPORT,
        PROJECT_LINE_TAIL,
        LINE_PATTERN_VERTEX_MAIN,
    ],
    fragment: LINE_PATTERN_FRAGMENT,
};

const LINE_SDF_SHARED: &str = mln_gfx::minify_hlsl!(
    r"
struct Varyings {
    float4 position : SV_Position;
    float2 normal : TEXCOORD0;
    float2 width2 : TEXCOORD1;
    float gamma_scale : TEXCOORD2;
    float2 tex_a : TEXCOORD3;
    float2 tex_b : TEXCOORD4;
#ifdef LINE_GRADIENT
    float2 uv : TEXCOORD5;
#elif !defined(HAS_UNIFORM_u_color)
    float4 color : TEXCOORD5;
#endif
#if !defined(HAS_UNIFORM_u_blur)
    float blur : TEXCOORD6;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity : TEXCOORD7;
#endif
#if !defined(HAS_UNIFORM_u_floorwidth)
    float floorwidth : TEXCOORD8;
#endif
#ifdef PROJECTION_GLOBE
    float tile_x : TEXCOORD9;
    float3 globe_normal : TEXCOORD11;
#endif
#if !defined(HAS_UNIFORM_u_dasharray)
    nointerpolation float dash_width : TEXCOORD10;
#endif
#ifdef LINE_HEIGHT
    float2 tile_at : TEXCOORD12;
#endif
#ifdef SHADOWS
    float3 shadow_coord : TEXCOORD13;
#endif
};
"
);

const LINE_SDF_VERTEX_MAIN: &str = mln_gfx::minify_hlsl!(
    r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#ifdef LINE_GRADIENT
    // Along the row of the tile's color ramp that covers the clipped line.
    output.uv = float2(input.a_progress.x, (input.a_progress.y + 0.5) / drawableVector[ubo_index].ramp_height);
#elif !defined(HAS_UNIFORM_u_color)
    output.color = row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 28u, drawableVector[ubo_index].color_t);
#endif

#ifndef HAS_UNIFORM_u_blur
    output.blur = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    output.opacity = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].opacity_t);
#endif

#ifndef HAS_UNIFORM_u_floorwidth
    float floorwidth = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 24u, drawableVector[ubo_index].floorwidth_t);
    output.floorwidth = floorwidth;
#else
    float floorwidth = props.floorwidth;
#endif

#ifndef HAS_UNIFORM_u_offset
    float offset = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 16u, drawableVector[ubo_index].offset_t) * -1.0;
#else
    float offset = props.offset * -1.0;
#endif

#ifndef HAS_UNIFORM_u_width
    float width = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u, drawableVector[ubo_index].width_t);
#else
    float width = props.width;
#endif

#ifndef HAS_UNIFORM_u_gapwidth
    float gapwidth = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].gapwidth_t) / 2.0;
#else
    float gapwidth = props.gapwidth / 2.0;
#endif

    float linesofar = project_line(input, output, gapwidth, offset, width, input.a_path.xy);
#ifdef HAS_UNIFORM_u_dasharray
    float2 patternscale_a = drawableVector[ubo_index].patternscale_a;
    float2 patternscale_b = drawableVector[ubo_index].patternscale_b;
    float tex_y_a = drawableVector[ubo_index].tex_y_a_or_atlas_height;
    float tex_y_b = drawableVector[ubo_index].tex_y_b;
#else
    // The first texel holds the pattern's middle row, span and length.
    float4 dash = row_quad(ROW_DATA, input.a_feature * (drawableVector[ubo_index].row_layout & 15u));
    float atlas_height = drawableVector[ubo_index].tex_y_a_or_atlas_height;
    float2 patternscale_a = float2(drawableVector[ubo_index].patternscale_a.x / dash.z, -dash.y / 2.0 / atlas_height);
    float2 patternscale_b = float2(drawableVector[ubo_index].patternscale_b.x / dash.z, patternscale_a.y);
    float tex_y_a = (dash.x + 0.5) / atlas_height;
    float tex_y_b = tex_y_a;
    output.dash_width = dash.z;
#endif
    output.tex_a = float2(linesofar * patternscale_a.x / floorwidth, output.normal.y * patternscale_a.y + tex_y_a);
    output.tex_b = float2(linesofar * patternscale_b.x / floorwidth, output.normal.y * patternscale_b.y + tex_y_b);
    output.tex_a.x += line_phase(input.a_path.z, floorwidth / patternscale_a.x);
    output.tex_b.x += line_phase(input.a_path.z, floorwidth / patternscale_b.x);
    return output;
}
"
);

const LINE_SDF_FRAGMENT: &[&str] = &[
    IFDEF_SHADOWS,
    SHADOW_SAMPLE,
    ENDIF,
    mln_gfx::minify_hlsl!("float4 main(Varyings input) : SV_Target {"),
    SAMPLE_LINE_SHADOW,
    mln_gfx::minify_hlsl!(
        r"
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(input.tile_x)) {
        discard;
    }
#endif

#ifdef LINE_GRADIENT
    float4 color = color_ramp_texture.Sample(color_ramp_sampler, input.uv);
#elif defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = input.color;
#endif

#ifdef HAS_UNIFORM_u_blur
    float blur = props.blur;
#else
    float blur = input.blur;
#endif

#ifdef HAS_UNIFORM_u_opacity
    float opacity = props.opacity;
#else
    float opacity = input.opacity;
#endif

#ifdef HAS_UNIFORM_u_floorwidth
    float floorwidth = props.floorwidth;
#else
    float floorwidth = input.floorwidth;
#endif

    // Calculate the distance of the pixel from the line in pixels.
    float dist = length(input.normal) * input.width2.x;

    // Calculate the antialiasing fade factor. This is either when fading in the
    // line in case of an offset line (`input.width2.y`) or when fading out (`input.width2.x`)
    float blur2 = (blur + 1.0 / paintParams.pixel_ratio) * input.gamma_scale;

    float fade = tilePropsVector[ubo_index].mix;
    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float sdfdist_a = 0.0;
    if (fade < 1.0) {
        sdfdist_a = image_texture.Sample(image_sampler, input.tex_a).r;
    }
    float sdfdist_b = 0.0;
    if (fade > 0.0) {
        sdfdist_b = image_texture.Sample(image_sampler, input.tex_b).r;
    }
    float sdfdist = lerp(sdfdist_a, sdfdist_b, fade);
#ifdef HAS_UNIFORM_u_dasharray
    float sdfgamma = tilePropsVector[ubo_index].sdfgamma;
#else
    float sdfgamma = tilePropsVector[ubo_index].sdfgamma / input.dash_width;
#endif
    float alpha = clamp(min(dist - (input.width2.y - blur2), input.width2.x - dist) / blur2, 0.0, 1.0) *
                  smoothstep(0.5 - sdfgamma / floorwidth, 0.5 + sdfgamma / floorwidth, sdfdist);
"
    ),
    IFDEF_LINE_HEIGHT,
    CLIP_HLSL,
    FINISH_RAISED_LINE,
];

pub(crate) const LINE_SDF: HlslSource = HlslSource {
    shared: LINE_SDF_SHARED,
    vertex: &[
        LINE_PHASE,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        PROJECT_LINE_HEAD,
        PROJECT_MAP,
        PROJECT_LINE_TAIL,
        LINE_SDF_VERTEX_MAIN,
    ],
    fragment: LINE_SDF_FRAGMENT,
};

pub(crate) const LINE_SDF_VIEWPORT: HlslSource = HlslSource {
    shared: LINE_SDF_SHARED,
    vertex: &[
        LINE_PHASE,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        ENDIF,
        LINE_RIGHT,
        PROJECT_LINE_HEAD,
        PROJECT_VIEWPORT,
        PROJECT_LINE_TAIL,
        LINE_SDF_VERTEX_MAIN,
    ],
    fragment: LINE_SDF_FRAGMENT,
};
