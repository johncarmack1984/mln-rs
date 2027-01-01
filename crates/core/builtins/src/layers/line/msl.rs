//! The MSL of the lines' programs.

use mln_engine::draw::shadow::msl::{SHADOW_PROJECT, SHADOW_SAMPLE};
use mln_gfx::shaders::source::MslSource;

use crate::layers::tile_coverage::CLIP_MSL;

/// The line programs' `LINE_NORMAL_SCALE`.
const LINE_CONSTANTS: &str = mln_gfx::minify_msl!(
    r#"
// The maximum allowed miter limit is 2.0 at the moment. the extrude normal is stored
// in a byte (-128..127). We scale regular normals up to length 63, but there are also
// "special" normals that have a bigger length (of up to 126 in this case).
#define LINE_NORMAL_SCALE (1.0 / (127 / 2))

"#
);

const IFDEF_SHADOWS: &str = "#if defined(SHADOWS)\n";
const ENDIF: &str = "#endif\n";

/// Receiver derivatives must precede tile/antimeridian/depth discards.
const SAMPLE_LINE_SHADOW: &str = mln_gfx::minify_msl!(
    r"
#if defined(PROJECTION_GLOBE)
    const float ndotl = mln_globe_ndotl(in.globe_normal, paintParams);
#else
    const float ndotl = paintParams.light_ambient.w;
#endif
#if defined(SHADOWS)
    const float shadow_occlusion = shadow_occluded(in.shadow_coord, shadow.depth_bias, shadow.penumbra, ndotl > 0.0, true, shadow_map, shadow_map_sampler);
#endif
"
);

const IFDEF_LINE_HEIGHT: &str = "#if defined(LINE_HEIGHT)\n";

/// Depth needs paint and coverage only. Shade surviving color fragments.
const FINISH_RAISED_LINE: &str = mln_gfx::minify_msl!(
    r"
    // Depth is binary. Keep opaque paint inside the half-coverage
    // contour, including dash edges.
    if (props.line_pass != 0u) {
        if (opacity < 1.0 || color.a < 1.0 || alpha < 0.5) {
            discard_fragment();
        }
        return half4(0.0);
    }
#endif
    float4 surface = float4(color * (alpha * opacity));
    float4 lighting = mln_light(surface, ndotl, props.lighting_mix, paintParams);
#if defined(SHADOWS)
    float3 indirect = mln_light(surface, ndotl * (1.0 - shadow.intensity), 1.0, paintParams).rgb;
    float3 shadowed = mix(surface.rgb * (1.0 - shadow.ground_darkening), indirect, props.lighting_mix);
    lighting.rgb = mix(lighting.rgb, shadowed, shadow_occlusion);
#endif
    float4 drawn = mln_fog_at(lighting, in.position.w, in.position.xy, paintParams);
#if defined(LINE_HEIGHT)
    drawn *= props.raised_opacity;
#endif
    return half4(drawn);
}
"
);

const LINE_RIGHT: &str = mln_gfx::minify_msl!(
    r"
// Project the incoming and outgoing tangents before choosing a join.
// Homogeneous differences preserve direction across the camera plane.
inline float3 line_right(float4 at, float4 before, float4 after, float2 units, float side, float turn, float min_cos, float2 lengths, float focal) {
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
    float along = mix(dot(right, arrives) * per_pixel.x, dot(right, leaves) * per_pixel.y, turn);
    return float3(right, along);
}
"
);

const PROJECT_HEAD: &str = mln_gfx::minify_msl!(
    r"
    const float2 pos = floor(float2(vertx.pos_normal) * 0.5);

    // x is 1 if it's a round cap, 0 otherwise
    // y is 1 if the normal points up, and -1 if it points down
    // We store these in the least significant bit of a_pos_normal
    const float2 normal = float2(vertx.pos_normal) - 2.0 * pos;
    const float2 v_normal = float2(normal.x, normal.y * 2.0 - 1.0);

    const float halfwidth = width / 2.0;
    const float inset = gapwidth + (gapwidth > 0.0 ? ANTIALIASING : 0.0);
    const float outset = gapwidth + halfwidth * (gapwidth > 0.0 ? 2.0 : 1.0) + (halfwidth == 0.0 ? 0.0 : ANTIALIASING);
"
);

const PROJECT_MAP: &str = mln_gfx::minify_msl!(
    r"
    float2 a_extrude = float2(vertx.data.xy);
    // Scale the extrusion vector down to a normal and then up by the line width of this vertex.
    const float2 dist = outset * a_extrude * LINE_NORMAL_SCALE;

    // Offset the line to the side: along the miter vector of a join, which
    // every vertex of the join shares, and the vertex's normal elsewhere.
    const float2 offset2 = offset * float2(vertx.data.zw) * LINE_NORMAL_SCALE * v_normal.y;

#if defined(PROJECTION_GLOBE)
    const float adjustedThickness = projectLineThickness(pos.y, projectionVector[uboIndex]);
    const float2 extrudedPos = pos + (offset2 + dist) / drawable.ratio * adjustedThickness;
#if defined(LINE_HEIGHT)
    const float4 projected_no_extrude = projectTileFor3D(pos + offset2 / drawable.ratio * adjustedThickness, vertx.height, projectionVector[uboIndex]);
    const float4 position = projectTileFor3D(extrudedPos, vertx.height, projectionVector[uboIndex]);
#else
    const float4 projected_no_extrude = projectTile(pos + offset2 / drawable.ratio * adjustedThickness, projectionVector[uboIndex]);
    const float4 position = projectTile(extrudedPos, projectionVector[uboIndex]);
#endif
    const float4 projected_extrude = position - projected_no_extrude;
#else
    const float adjustedThickness = 1.0;
    device const ProjectionUBO& projection = projectionVector[uboIndex];
    const float4 projected_extrude = projection.matrix * float4(dist / drawable.ratio, 0.0, 0.0);
#if defined(LINE_HEIGHT)
    const float2 extrudedPos = pos + (offset2 + dist) / drawable.ratio;
    const float4 position = projection.matrix * float4(pos + offset2 / drawable.ratio, vertx.height, 1.0) + projected_extrude;
#else
    const float4 position = applyLayerDepth(projection.matrix * float4(pos + offset2 / drawable.ratio, 0.0, 1.0) + projected_extrude, projection);
#endif
#endif
"
);

const PROJECT_VIEWPORT: &str = mln_gfx::minify_msl!(
    r"
    const float4 center = projectTileFor3D(pos, vertx.heights.y, projectionVector[uboIndex]);
    const float4 before = projectTileFor3D(float2(vertx.neighbors.xy), vertx.heights.x, projectionVector[uboIndex]);
    const float4 after = projectTileFor3D(float2(vertx.neighbors.zw), vertx.heights.z, projectionVector[uboIndex]);
    const float2 units_to_pixels = float2(paintParams.units_to_pixels);
    const float turn = float(vertx.join_data.w) / 63.0;
    const float threshold = float(vertx.join_data.y) / 65534.0;
    const float2 lengths = vertx.lengths;
    const float3 sideways = line_right(center, before, after, units_to_pixels, -v_normal.y, turn, threshold, lengths, paintParams.camera_to_center_distance);
    const float2 right = sideways.xy;
    const float2 dist = outset * (-v_normal.y * right + float2(right.y, -right.x) * (float(vertx.join_data.z) - 1.0));
    const float2 to_clip = paintParams.camera_to_center_distance / units_to_pixels;
    const float4 projected_extrude = float4(dist * to_clip, 0.0, 0.0);
    const float4 position = center + float4(-offset * right * to_clip, 0.0, 0.0) + projected_extrude;
    const float2 extrudedPos = pos;
"
);

const PROJECT_TAIL: &str = mln_gfx::minify_msl!(
    r"
    float4 clip_position = position;
#if defined(LINE_HEIGHT) && defined(PROJECTION_GLOBE)
    clip_position.z = min(position.z, position.w * 0.999999);
#endif
    if (props.line_pass == 2u) {
        clip_position.z = max(clip_position.z, 0.0);
    }
#if defined(SHADOWS)
    const float3 shadow_coord = shadow_coord_3d(
#if defined(LINE_HEIGHT)
        extrudedPos, vertx.height,
#else
        pos, 0.0,
#endif
        drawable.shadow_flat, shadow.flat_z, drawable.shadow_globe.xyz,
        shadow.row0.xyz, shadow.row1.xyz, shadow.row2.xyz, projectionVector[uboIndex]);
#endif
    // calculate how much the perspective view squishes or stretches the extrude
    const float extrude_length_without_perspective = length(dist);
    float extrude_length_with_perspective = length(projected_extrude.xy / position.w * paintParams.units_to_pixels);
    if (props.line_pass == 2u) {
        extrude_length_with_perspective = extrude_length_without_perspective;
    }
"
);

const DISTANCE_MAP: &str = mln_gfx::minify_msl!(
    "    const float linesofar = vertx.path.x - offset * vertx.path.y * adjustedThickness / drawable.ratio;\n"
);
const DISTANCE_VIEWPORT: &str =
    mln_gfx::minify_msl!("    const float linesofar = vertx.path.x + (-v_normal.y * outset - offset) * sideways.z;\n");

const LINE_PHASE: &str = mln_gfx::minify_msl!(
    r"
// Each block holds 256 * 256 tile units. Reduce between multiplies
// to keep the fractional repeat at high zoom.
float line_phase(float blocks, float period) {
    if (blocks == 0.0 || period <= 0.0) { return 0.0; }
    float part = glMod(blocks, period) * 256.0;
    return glMod(glMod(part, period) * 256.0, period) / period;
}
"
);

const LINE_PATTERN_HEAD: &str = mln_gfx::minify_msl!(
    r"
struct FragmentStage {
    float4 position [[position, invariant]];
#if defined(PROJECTION_GLOBE)
    float tile_x;
    float3 globe_normal;
#endif
#if defined(LINE_HEIGHT)
    float2 tile_at;
#endif
#if defined(SHADOWS)
    float3 shadow_coord;
#endif
    float2 width2;
    float linesofar;
    float blocks [[flat]];
    half2 normal;
    half gamma_scale;

#if !defined(HAS_UNIFORM_u_blur)
    half blur;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    half opacity;
#endif
#if !defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from [[flat]];
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to [[flat]];
#endif
#if !defined(HAS_UNIFORM_u_width)
    float floorwidth;
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    device const LinePatternDrawableUBO& drawable = drawableVector[uboIndex];

#if defined(HAS_UNIFORM_u_gapwidth)
    const auto gapwidth = props.gapwidth / 2;
#else
    const auto gapwidth = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.gapwidth_t) / 2;
#endif

#if defined(HAS_UNIFORM_u_offset)
    const auto offset   = props.offset * -1;
#else
    const auto offset   = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 16u, drawable.offset_t) * -1;
#endif

#if defined(HAS_UNIFORM_u_width)
    const auto width    = props.width;
#else
    const auto width    = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 20u, drawable.width_t);
#endif

#if !defined(HAS_UNIFORM_u_width)
    const auto floorwidth = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 20u, drawable.floorwidth_t);
#endif

    // the distance over which the line edge fades out.
    // Retina devices need a smaller distance to avoid aliasing.
    const float ANTIALIASING = 1.0 / paintParams.pixel_ratio / 2.0;
"
);

const LINE_PATTERN_MID: &str = mln_gfx::minify_msl!(
    r"
    return {
        .position     = clip_position,
#if defined(PROJECTION_GLOBE)
        .tile_x       = antimeridianClipX(extrudedPos, projectionVector[uboIndex]),
        .globe_normal = globeSurfaceNormal(extrudedPos, float2(0.0, 0.0), projectionVector[uboIndex]),
#endif
#if defined(LINE_HEIGHT)
        .tile_at      = (extrudedPos - drawable.tile_part.xy) * drawable.tile_part.zw,
#endif
#if defined(SHADOWS)
        .shadow_coord = shadow_coord,
#endif
        .width2       = float2(outset, inset),
        .normal       = half2(v_normal),
        .gamma_scale  = half(extrude_length_without_perspective / extrude_length_with_perspective),
        .linesofar    = linesofar,
        .blocks       = vertx.path.z,

#if !defined(HAS_UNIFORM_u_blur)
        .blur         = half(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.blur_t)),
#endif
#if !defined(HAS_UNIFORM_u_opacity)
        .opacity      = half(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 8u, drawable.opacity_t)),
#endif
#if !defined(HAS_UNIFORM_u_pattern_from)
        .pattern_from = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 28u),
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
        .pattern_to   = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 28u),
#endif
#if !defined(HAS_UNIFORM_u_width)
        .floorwidth   = floorwidth,
#endif
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
"
);

const LINE_PATTERN_FRAG_BODY: &str = mln_gfx::minify_msl!(
    r"
#if defined(PROJECTION_GLOBE)
    if (clippedAtAntimeridian(in.tile_x)) {
        discard_fragment();
    }
#endif

    device const LinePatternTilePropsUBO& tileProps = tilePropsVector[uboIndex];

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

#if defined(HAS_UNIFORM_u_pattern_from)
    const auto pattern_from = float4(tileProps.pattern_from);
#else
    const auto pattern_from = float4(in.pattern_from);
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    const auto pattern_to   = float4(tileProps.pattern_to);
#else
    const auto pattern_to   = float4(in.pattern_to);
#endif

    const float2 pattern_tl_a = pattern_from.xy;
    const float2 pattern_br_a = pattern_from.zw;
    const float2 pattern_tl_b = pattern_to.xy;
    const float2 pattern_br_b = pattern_to.zw;

    const float tileZoomRatio = tileProps.scale.x;
    const float fromScale = tileProps.scale.y;
    const float toScale = tileProps.scale.z;
    const float fade = tileProps.scale.w;

    // A line pattern stretches its height to `floorwidth` and keeps its aspect
    // ratio along the line, so any image pixel ratio cancels out.
    const float2 display_size_a = pattern_br_a - pattern_tl_a;
    const float2 display_size_b = pattern_br_b - pattern_tl_b;

    const float2 pattern_size_a = float2(display_size_a.x * fromScale / tileZoomRatio, display_size_a.y);
    const float2 pattern_size_b = float2(display_size_b.x * toScale / tileZoomRatio, display_size_b.y);

#if defined(HAS_UNIFORM_u_width)
    const float floorwidth = props.floorwidth;
#else
    const float floorwidth = in.floorwidth;
#endif
    const float aspect_a = display_size_a.y / floorwidth;
    const float aspect_b = display_size_b.y / floorwidth;

    // Calculate the distance of the pixel from the line in pixels.
    const float dist = length(in.normal) * in.width2.x;

    // Calculate the antialiasing fade factor. This is either when fading in
    // the line in case of an offset line (in.width2.y) or when fading out
    // (in.width2.x)
    const float blur2 = (blur + 1.0 / paintParams.pixel_ratio) * in.gamma_scale;
    const float alpha = clamp(min(dist - (in.width2.y - blur2), in.width2.x - dist) / blur2, 0.0, 1.0);

    const float y = 0.5 * in.normal.y + 0.5;

    const float2 texel_size = 1.0 / tileProps.texsize;
    const float2 half_texel = 0.5 * texel_size;
    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color_a = float4(0.0);
    if (fade < 1.0) {
        const float phase_a = line_phase(in.blocks, pattern_size_a.x / max(aspect_a, 1e-6));
        const float x_a = glMod(in.linesofar / pattern_size_a.x * aspect_a + phase_a, 1.0);
        float2 pos_a = atlas_pos((pattern_tl_a - 1.0) * texel_size, (pattern_br_a - pattern_tl_a + 2.0) * texel_size * float2(x_a, y));
        pos_a = clamp(pos_a, (pattern_tl_a - 1.0) * texel_size + half_texel, (pattern_br_a + 1.0) * texel_size - half_texel);
        color_a = image.sample(image_sampler, pos_a);
    }
    float4 color_b = float4(0.0);
    if (fade > 0.0) {
        const float phase_b = line_phase(in.blocks, pattern_size_b.x / max(aspect_b, 1e-6));
        const float x_b = glMod(in.linesofar / pattern_size_b.x * aspect_b + phase_b, 1.0);
        float2 pos_b = atlas_pos((pattern_tl_b - 1.0) * texel_size, (pattern_br_b - pattern_tl_b + 2.0) * texel_size * float2(x_b, y));
        pos_b = clamp(pos_b, (pattern_tl_b - 1.0) * texel_size + half_texel, (pattern_br_b + 1.0) * texel_size - half_texel);
        color_b = image.sample(image_sampler, pos_b);
    }

    const float4 color = mix(color_a, color_b, fade);
"
);

pub(crate) const LINE_PATTERN: MslSource = MslSource {
    vertex_main_function: "vertexMain",
    fragment_main_function: "fragmentMain",
    source: &[
        LINE_CONSTANTS,
        LINE_PHASE,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        SHADOW_SAMPLE,
        ENDIF,
        LINE_PATTERN_HEAD,
        PROJECT_HEAD,
        PROJECT_MAP,
        PROJECT_TAIL,
        DISTANCE_MAP,
        LINE_PATTERN_MID,
        SAMPLE_LINE_SHADOW,
        LINE_PATTERN_FRAG_BODY,
        IFDEF_LINE_HEIGHT,
        CLIP_MSL,
        FINISH_RAISED_LINE,
    ],
    fast_math: true,
};

pub(crate) const LINE_PATTERN_VIEWPORT: MslSource = MslSource {
    vertex_main_function: "vertexMain",
    fragment_main_function: "fragmentMain",
    source: &[
        LINE_CONSTANTS,
        LINE_PHASE,
        LINE_RIGHT,
        IFDEF_SHADOWS,
        SHADOW_SAMPLE,
        ENDIF,
        LINE_PATTERN_HEAD,
        PROJECT_HEAD,
        PROJECT_VIEWPORT,
        PROJECT_TAIL,
        DISTANCE_VIEWPORT,
        LINE_PATTERN_MID,
        SAMPLE_LINE_SHADOW,
        LINE_PATTERN_FRAG_BODY,
        IFDEF_LINE_HEIGHT,
        CLIP_MSL,
        FINISH_RAISED_LINE,
    ],
    fast_math: true,
};

const LINE_SDF_HEAD: &str = mln_gfx::minify_msl!(
    r"
struct FragmentStage {
    float4 position [[position, invariant]];
#if defined(PROJECTION_GLOBE)
    float tile_x;
    float3 globe_normal;
#endif
#if defined(LINE_HEIGHT)
    float2 tile_at;
#endif
#if defined(SHADOWS)
    float3 shadow_coord;
#endif
    float2 width2;
    float2 normal;
    float2 tex_a;
    float2 tex_b;
    half gamma_scale;

#if defined(LINE_GRADIENT)
    float2 uv;
#elif !defined(HAS_UNIFORM_u_color)
    float4 color;
#endif
#if !defined(HAS_UNIFORM_u_blur)
    float blur;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity;
#endif
#if !defined(HAS_UNIFORM_u_floorwidth)
    float floorwidth;
#endif
#if !defined(HAS_UNIFORM_u_dasharray)
    float dash_width [[flat]];
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    device const LineSDFDrawableUBO& drawable = drawableVector[uboIndex];

#if defined(HAS_UNIFORM_u_gapwidth)
    const auto gapwidth = props.gapwidth / 2.0;
#else
    const auto gapwidth = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.gapwidth_t) / 2.0;
#endif

#if defined(HAS_UNIFORM_u_offset)
    const auto offset   = props.offset * -1.0;
#else
    const auto offset   = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 16u, drawable.offset_t) * -1.0;
#endif

#if defined(HAS_UNIFORM_u_width)
    const auto width    = props.width;
#else
    const auto width    = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 20u, drawable.width_t);
#endif

#if defined(HAS_UNIFORM_u_floorwidth)
    const auto floorwidth = props.floorwidth;
#else
    const auto floorwidth = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 24u, drawable.floorwidth_t);
#endif

    // the distance over which the line edge fades out.
    // Retina devices need a smaller distance to avoid aliasing.
    const float ANTIALIASING = 1.0 / paintParams.pixel_ratio / 2.0;
"
);

const LINE_SDF_MID: &str = mln_gfx::minify_msl!(
    r"
#if defined(HAS_UNIFORM_u_dasharray)
    const float2 patternscale_a = drawable.patternscale_a;
    const float2 patternscale_b = drawable.patternscale_b;
    const float tex_y_a = drawable.tex_y_a_or_atlas_height;
    const float tex_y_b = drawable.tex_y_b;
#else
    // The first texel holds the pattern's middle row, span and length.
    const float4 dash = row_quad(ROW_DATA, vertx.feature * (drawable.row_layout & 15u));
    const float2 patternscale_a = float2(drawable.patternscale_a.x / dash.z, -dash.y / 2.0 / drawable.tex_y_a_or_atlas_height);
    const float2 patternscale_b = float2(drawable.patternscale_b.x / dash.z, patternscale_a.y);
    const float tex_y_a = (dash.x + 0.5) / drawable.tex_y_a_or_atlas_height;
    const float tex_y_b = tex_y_a;
#endif

    float x_a = linesofar * patternscale_a.x / floorwidth;
    float x_b = linesofar * patternscale_b.x / floorwidth;
    x_a += line_phase(vertx.path.z, floorwidth / patternscale_a.x);
    x_b += line_phase(vertx.path.z, floorwidth / patternscale_b.x);
    return {
        .position     = clip_position,
#if defined(PROJECTION_GLOBE)
        .tile_x       = antimeridianClipX(extrudedPos, projectionVector[uboIndex]),
        .globe_normal = globeSurfaceNormal(extrudedPos, float2(0.0, 0.0), projectionVector[uboIndex]),
#endif
#if defined(LINE_HEIGHT)
        .tile_at      = (extrudedPos - drawable.tile_part.xy) * drawable.tile_part.zw,
#endif
#if defined(SHADOWS)
        .shadow_coord = shadow_coord,
#endif
        .width2       = float2(outset, inset),
        .normal       = v_normal,
        .gamma_scale  = half(extrude_length_without_perspective / extrude_length_with_perspective),
        .tex_a        = float2(x_a, v_normal.y * patternscale_a.y + tex_y_a),
        .tex_b        = float2(x_b, v_normal.y * patternscale_b.y + tex_y_b),

#if defined(LINE_GRADIENT)
        // Along the row of the tile's color ramp that covers the clipped line.
        .uv           = float2(vertx.progress.x, (vertx.progress.y + 0.5) / drawable.ramp_height),
#elif !defined(HAS_UNIFORM_u_color)
        .color        = row_color(ROW_DATA, vertx.feature, drawable.row_layout, 28u, drawable.color_t),
#endif
#if !defined(HAS_UNIFORM_u_blur)
        .blur         = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.blur_t),
#endif
#if !defined(HAS_UNIFORM_u_opacity)
        .opacity      = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 8u, drawable.opacity_t),
#endif
#if !defined(HAS_UNIFORM_u_floorwidth)
        .floorwidth   = floorwidth,
#endif
#if !defined(HAS_UNIFORM_u_dasharray)
        .dash_width   = dash.z,
#endif
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
"
);

const LINE_SDF_FRAG_BODY: &str = mln_gfx::minify_msl!(
    r"
#if defined(PROJECTION_GLOBE)
    if (clippedAtAntimeridian(in.tile_x)) {
        discard_fragment();
    }
#endif

    device const LineSDFTilePropsUBO& tileProps = tilePropsVector[uboIndex];

#if defined(LINE_GRADIENT)
    const float4 color = color_ramp.sample(color_ramp_sampler, in.uv);
#elif defined(HAS_UNIFORM_u_color)
    const auto color     = props.color;
#else
    const float4 color = in.color;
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

#if defined(HAS_UNIFORM_u_floorwidth)
    const auto floorwidth = props.floorwidth;
#else
    const auto floorwidth = in.floorwidth;
#endif

    // Calculate the distance of the pixel from the line in pixels.
    const float dist = length(in.normal) * in.width2.x;

    // Calculate the antialiasing fade factor. This is either when fading in the
    // line in case of an offset line (`v_width2.y`) or when fading out (`v_width2.x`)
    const float blur2 = (blur + 1.0 / paintParams.pixel_ratio) * in.gamma_scale;

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float sdfdist_a = 0.0;
    if (tileProps.mix < 1.0) {
        sdfdist_a = image.sample(image_sampler, in.tex_a).r;
    }
    float sdfdist_b = 0.0;
    if (tileProps.mix > 0.0) {
        sdfdist_b = image.sample(image_sampler, in.tex_b).r;
    }
    const float sdfdist = mix(sdfdist_a, sdfdist_b, tileProps.mix);
#if defined(HAS_UNIFORM_u_dasharray)
    const float sdfgamma = tileProps.sdfgamma;
#else
    const float sdfgamma = tileProps.sdfgamma / in.dash_width;
#endif
    const float alpha = clamp(min(dist - (in.width2.y - blur2), in.width2.x - dist) / blur2, 0.0, 1.0) *
                        smoothstep(0.5 - sdfgamma / floorwidth, 0.5 + sdfgamma / floorwidth, sdfdist);
"
);

pub(crate) const LINE_SDF: MslSource = MslSource {
    vertex_main_function: "vertexMain",
    fragment_main_function: "fragmentMain",
    source: &[
        LINE_CONSTANTS,
        LINE_PHASE,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        SHADOW_SAMPLE,
        ENDIF,
        LINE_SDF_HEAD,
        PROJECT_HEAD,
        PROJECT_MAP,
        PROJECT_TAIL,
        DISTANCE_MAP,
        LINE_SDF_MID,
        SAMPLE_LINE_SHADOW,
        LINE_SDF_FRAG_BODY,
        IFDEF_LINE_HEIGHT,
        CLIP_MSL,
        FINISH_RAISED_LINE,
    ],
    fast_math: true,
};

pub(crate) const LINE_SDF_VIEWPORT: MslSource = MslSource {
    vertex_main_function: "vertexMain",
    fragment_main_function: "fragmentMain",
    source: &[
        LINE_CONSTANTS,
        LINE_PHASE,
        LINE_RIGHT,
        IFDEF_SHADOWS,
        SHADOW_SAMPLE,
        ENDIF,
        LINE_SDF_HEAD,
        PROJECT_HEAD,
        PROJECT_VIEWPORT,
        PROJECT_TAIL,
        DISTANCE_VIEWPORT,
        LINE_SDF_MID,
        SAMPLE_LINE_SHADOW,
        LINE_SDF_FRAG_BODY,
        IFDEF_LINE_HEIGHT,
        CLIP_MSL,
        FINISH_RAISED_LINE,
    ],
    fast_math: true,
};

const LINE_HEAD: &str = mln_gfx::minify_msl!(
    r"
struct FragmentStage {
    float4 position [[position, invariant]];
#if defined(PROJECTION_GLOBE)
    float tile_x;
    float3 globe_normal;
#endif
#if defined(LINE_HEIGHT)
    float2 tile_at;
#endif
#if defined(SHADOWS)
    float3 shadow_coord;
#endif
    float2 width2;
    float2 normal;
    half gamma_scale;

#if defined(LINE_GRADIENT)
    float2 uv;
#elif !defined(HAS_UNIFORM_u_color)
    float4 color;
#endif
#if !defined(HAS_UNIFORM_u_blur)
    float blur;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity;
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    device const LineDrawableUBO& drawable = drawableVector[uboIndex];

#if defined(HAS_UNIFORM_u_gapwidth)
    const auto gapwidth = props.gapwidth / 2;
#else
    const auto gapwidth = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.gapwidth_t) / 2;
#endif

#if defined(HAS_UNIFORM_u_offset)
    const auto offset   = props.offset * -1;
#else
    const auto offset   = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 16u, drawable.offset_t) * -1;
#endif

#if defined(HAS_UNIFORM_u_width)
    const auto width    = props.width;
#else
    const auto width    = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 20u, drawable.width_t);
#endif

    // the distance over which the line edge fades out.
    // Retina devices need a smaller distance to avoid aliasing.
    const float ANTIALIASING = 1.0 / paintParams.pixel_ratio / 2.0;
"
);

const LINE_MID: &str = mln_gfx::minify_msl!(
    r"
    return {
        .position    = clip_position,
#if defined(PROJECTION_GLOBE)
        .tile_x      = antimeridianClipX(extrudedPos, projectionVector[uboIndex]),
        .globe_normal = globeSurfaceNormal(extrudedPos, float2(0.0, 0.0), projectionVector[uboIndex]),
#endif
#if defined(LINE_HEIGHT)
        .tile_at      = (extrudedPos - drawable.tile_part.xy) * drawable.tile_part.zw,
#endif
#if defined(SHADOWS)
        .shadow_coord = shadow_coord,
#endif
        .width2      = float2(outset, inset),
        .normal      = v_normal,
        .gamma_scale = half(extrude_length_without_perspective / extrude_length_with_perspective),

#if defined(LINE_GRADIENT)
        // Along the row of the tile's color ramp that covers the clipped line.
        .uv          = float2(vertx.progress.x, (vertx.progress.y + 0.5) / drawable.ramp_height),
#elif !defined(HAS_UNIFORM_u_color)
        .color       = row_color(ROW_DATA, vertx.feature, drawable.row_layout, 28u, drawable.color_t),
#endif
#if !defined(HAS_UNIFORM_u_blur)
        .blur        = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.blur_t),
#endif
#if !defined(HAS_UNIFORM_u_opacity)
        .opacity     = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 8u, drawable.opacity_t),
#endif
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
"
);

const LINE_FRAG_BODY: &str = mln_gfx::minify_msl!(
    r"
#if defined(PROJECTION_GLOBE)
    if (clippedAtAntimeridian(in.tile_x)) {
        discard_fragment();
    }
#endif

#if defined(LINE_GRADIENT)
    const float4 color = color_ramp.sample(color_ramp_sampler, in.uv);
#elif defined(HAS_UNIFORM_u_color)
    const auto color     = props.color;
#else
    const float4 color = in.color;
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

    // Calculate the distance of the pixel from the line in pixels.
    const float dist = length(in.normal) * in.width2.x;

    // Calculate the antialiasing fade factor. This is either when fading in the
    // line in case of an offset line (v_width2.y) or when fading out (v_width2.x)
    const float blur2 = (blur + 1.0 / paintParams.pixel_ratio) * in.gamma_scale;
    const float alpha = clamp(min(dist - (in.width2.y - blur2), in.width2.x - dist) / blur2, 0.0, 1.0);
"
);

pub(crate) const LINE: MslSource = MslSource {
    vertex_main_function: "vertexMain",
    fragment_main_function: "fragmentMain",
    source: &[
        LINE_CONSTANTS,
        IFDEF_SHADOWS,
        SHADOW_PROJECT,
        SHADOW_SAMPLE,
        ENDIF,
        LINE_HEAD,
        PROJECT_HEAD,
        PROJECT_MAP,
        PROJECT_TAIL,
        LINE_MID,
        SAMPLE_LINE_SHADOW,
        LINE_FRAG_BODY,
        IFDEF_LINE_HEIGHT,
        CLIP_MSL,
        FINISH_RAISED_LINE,
    ],
    fast_math: true,
};

pub(crate) const LINE_VIEWPORT: MslSource = MslSource {
    vertex_main_function: "vertexMain",
    fragment_main_function: "fragmentMain",
    source: &[
        LINE_CONSTANTS,
        LINE_RIGHT,
        IFDEF_SHADOWS,
        SHADOW_SAMPLE,
        ENDIF,
        LINE_HEAD,
        PROJECT_HEAD,
        PROJECT_VIEWPORT,
        PROJECT_TAIL,
        LINE_MID,
        SAMPLE_LINE_SHADOW,
        LINE_FRAG_BODY,
        IFDEF_LINE_HEIGHT,
        CLIP_MSL,
        FINISH_RAISED_LINE,
    ],
    fast_math: true,
};
