//! The MSL of the fills' programs.

use mln_gfx::shaders::source::MslSource;

use crate::layers::pattern::MSL_PATTERN_POS;

/// `round_corner`, where a vertex of a fill with rounded corners is.
const ROUND_CORNER: &str = mln_gfx::minify_msl!(
    r"
// Where the vertex at `pos` is with the corners rounded `distance` tile units
// from them: `arc` is how it moves with the distance (`FillArcVertex`).
float2 round_corner(float2 pos, float4 arc, float distance) {
    return pos + arc.xy / 16384.0 * clamp(distance, arc.w, arc.z);
}
"
);

/// `outline_corner`, the corner of an instanced fill outline's quad.
const OUTLINE_CORNER: &str = mln_gfx::minify_msl!(
    r"
// The width of the outline in pixels.
constant float LINE_WIDTH = 2.0;

struct OutlineCorner {
    float4 position;
    // The corner's end of the segment, from the top left in pixels, and how
    // far along the segment that is, from 0 at its start to 1 at its end.
    float2 pos;
    float t;
};

// A corner of the quad that draws the segment from `start` to `end`, of clip
// space, as a wide line covers it: LINE_WIDTH pixels across its minor axis
// (vertically when it runs more across the screen than down it), from one
// end to the other, with the attributes of its end as a wide line's
// fragments get them.
OutlineCorner outline_corner(float4 start, float4 end, short2 corner, float2 world) {
    OutlineCorner result = {float4(0.0), float2(0.0), 0.0};
    // The part of the segment in front of the camera, which the GPU clips
    // further: its ends have to be on screen to widen it.
    const float near_w = max(start.w, end.w) * 1e-4;
    if (start.w <= near_w && end.w <= near_w) {
        return result;
    }
    float4 a = start;
    float4 b = end;
    float ta = 0.0;
    float tb = 1.0;
    if (a.w < near_w) {
        ta = (a.w - near_w) / (a.w - b.w);
        a = mix(start, end, ta);
    }
    if (b.w < near_w) {
        tb = (start.w - near_w) / (start.w - b.w);
        b = mix(start, end, tb);
    }

    const float2 sa = (a.xy / a.w * float2(1.0, -1.0) + 1.0) / 2.0 * world;
    const float2 sb = (b.xy / b.w * float2(1.0, -1.0) + 1.0) / 2.0 * world;
    const float2 d = sb - sa;
    if (all(d == float2(0.0))) {
        return result;
    }
    const float2 across = abs(d.x) >= abs(d.y) ? float2(0.0, 1.0) : float2(1.0, 0.0);
    const float2 offset = across * (float(corner.y) - 0.5) * LINE_WIDTH;

    const bool at_end = corner.x != 0;
    const float4 clip = at_end ? b : a;
    result.position = clip + float4(offset * float2(2.0, -2.0) / world * clip.w, 0.0, 0.0);
    result.pos = at_end ? sb : sa;
    result.t = at_end ? tb : ta;
    return result;
}
"
);

/// Shared `FragmentStage` for pattern fills and instanced pattern fill outlines.
macro_rules! pattern_stage {
    ($($extra:expr)?) => {
        concat!(
            r"
struct FragmentStage {
    float4 position [[position, invariant]];
    float2 v_pos_a;
    float2 v_pos_b;
",
            $($extra,)?
            r"
#if !defined(HAS_UNIFORM_u_color)
    half4 color;
#endif
#if !defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from [[flat]];
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to [[flat]];
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    half opacity;
#endif
#if defined(PROJECTION_GLOBE)
    float3 globe_normal;
#endif
};
"
        )
    };
}

/// Shared pattern bounds and display-size setup in pattern fill vertex stages.
const PATTERN_VERTEX_SETUP: &str = mln_gfx::minify_msl!(
    r"
    device const FillPatternDrawableUBO& drawable = drawableVector[uboIndex];
    device const FillPatternTilePropsUBO& tileProps = tilePropsVector[uboIndex];

#if defined(HAS_UNIFORM_u_pattern_from)
    const auto pattern_from = float4(tileProps.pattern_from);
#else
    const auto pattern_from = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 16u);
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    const auto pattern_to   = float4(tileProps.pattern_to);
#else
    const auto pattern_to   = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 16u);
#endif

#if defined(HAS_UNIFORM_u_pattern_pixel_ratio)
    const float pixel_ratio_a = tileProps.pixel_ratio_from;
    const float pixel_ratio_b = tileProps.pixel_ratio_to;
#else
    const float pixel_ratio_a = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 20u, 0.0);
    const float pixel_ratio_b = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 20u, 0.0);
#endif
    const float2 display_size_a = (pattern_from.zw - pattern_from.xy) / pixel_ratio_a;
    const float2 display_size_b = (pattern_to.zw - pattern_to.xy) / pixel_ratio_b;
"
);

const PATTERN_FRAGMENT_HEAD: &str = mln_gfx::minify_msl!(
    r"
half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    device const FillPatternTilePropsUBO& tileProps = tilePropsVector[uboIndex];

#if defined(HAS_UNIFORM_u_pattern_from)
    const auto pattern_from   = float4(tileProps.pattern_from);
#else
    const auto pattern_from   = float4(in.pattern_from);
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    const auto pattern_to     = float4(tileProps.pattern_to);
#else
    const auto pattern_to     = float4(in.pattern_to);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    const auto opacity        = props.opacity;
#else
    const auto opacity        = in.opacity;
#endif

#if defined(HAS_UNIFORM_u_color)
    const auto color          = half4(props.color);
#else
    const auto color          = in.color;
#endif

    const float2 pattern_tl_a = pattern_from.xy;
    const float2 pattern_br_a = pattern_from.zw;
    const float2 pattern_tl_b = pattern_to.xy;
    const float2 pattern_br_b = pattern_to.zw;

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color1 = float4(0.0);
    if (props.fade < 1.0) {
        const float2 imagecoord = glMod(in.v_pos_a, 1.0);
        const float2 pos = atlas_pos(pattern_tl_a / tileProps.texsize, (pattern_br_a - pattern_tl_a) / tileProps.texsize * imagecoord);
        color1 = image.sample(image_sampler, pos);
    }
    float4 color2 = float4(0.0);
    if (props.fade > 0.0) {
        const float2 imagecoord_b = glMod(in.v_pos_b, 1.0);
        const float2 pos2 = atlas_pos(pattern_tl_b / tileProps.texsize, (pattern_br_b - pattern_tl_b) / tileProps.texsize * imagecoord_b);
        color2 = image.sample(image_sampler, pos2);
    }
"
);

const PATTERN_FRAGMENT_FINISH: &str = mln_gfx::minify_msl!(
    r"
#if defined(PROJECTION_GLOBE)
    const float ndotl = mln_globe_ndotl(in.globe_normal, paintParams);
#else
    const float ndotl = paintParams.light_ambient.w;
#endif
    return half4(mln_fog_at(mln_light(shaded, ndotl, props.lighting_mix, paintParams), in.position.w, in.position.xy, paintParams));
}
"
);

/// The pattern fill outline, drawn as an instance of a quad per segment.
pub(crate) const FILL_OUTLINE_PATTERN_INSTANCED: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: &[
        MSL_PATTERN_POS,
        ROUND_CORNER,
        mln_gfx::minify_msl!(pattern_stage!("    float2 v_pos;\n")),
        OUTLINE_CORNER,
        mln_gfx::minify_msl!(
            r"
FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
#ifndef ROUNDED_CORNERS
    const float2 start = float2(vertx.outline_pos);
#else
    const float2 start = round_corner(float2(vertx.outline_pos), float4(vertx.outline_pos_arc), drawableVector[uboIndex].corner_distance);
#endif
#ifndef ROUNDED_CORNERS
    const float2 end = float2(vertx.outline_end);
#else
    const float2 end = round_corner(float2(vertx.outline_end), float4(vertx.outline_end_arc), drawableVector[uboIndex].corner_distance);
#endif
    if (all(start == end)) {
        return { .position = float4(0.0) };
    }
"
        ),
        PATTERN_VERTEX_SETUP,
        mln_gfx::minify_msl!(
            r"
    const OutlineCorner corner = outline_corner(projectTile(start, start, projectionVector[uboIndex]),
                                                projectTile(end, end, projectionVector[uboIndex]),
                                                vertx.pos, paintParams.world_size);
    const float2 pos2 = mix(start, end, corner.t);

    return {
        .position       = corner.position,
        .v_pos_a        = get_pattern_pos(drawable.pixel_coord_upper, drawable.pixel_coord_lower, props.from_scale * display_size_a, drawable.tile_ratio, pos2),
        .v_pos_b        = get_pattern_pos(drawable.pixel_coord_upper, drawable.pixel_coord_lower, props.to_scale * display_size_b, drawable.tile_ratio, pos2),
        .v_pos          = corner.pos,
#if !defined(HAS_UNIFORM_u_color)
        .color          = half4(row_color(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.color_t)),
#endif
#if !defined(HAS_UNIFORM_u_pattern_from)
        .pattern_from   = pattern_from,
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
        .pattern_to     = pattern_to,
#endif
#if !defined(HAS_UNIFORM_u_opacity)
        .opacity        = half(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.opacity_t)),
#endif
#if defined(PROJECTION_GLOBE)
        .globe_normal   = globeSurfaceNormal(pos2, pos2, projectionVector[uboIndex]),
#endif
    };
}
"
        ),
        PATTERN_FRAGMENT_HEAD,
        mln_gfx::minify_msl!(
            r"
    // The outline fades over a pixel from the line, as in the GL and Vulkan shaders.
    const float dist = length(in.v_pos - in.position.xy);
    const float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    float4 shaded;
    if (tileProps.sdf > 0.5) {
        const float sdf_edge = (256.0 - 64.0) / 256.0;
        const float sdf_gamma_a = max(fwidth(color1.a) * 0.5, 1.0 / 255.0 / 16.0);
        const float sdf_gamma_b = max(fwidth(color2.a) * 0.5, 1.0 / 255.0 / 16.0);
        const float sdf_alpha_a = smoothstep(sdf_edge - sdf_gamma_a, sdf_edge + sdf_gamma_a, color1.a);
        const float sdf_alpha_b = smoothstep(sdf_edge - sdf_gamma_b, sdf_edge + sdf_gamma_b, color2.a);
        shaded = float4(mix(color * sdf_alpha_a, color * sdf_alpha_b, props.fade) * alpha * opacity);
    } else {
        shaded = float4(mix(color1, color2, props.fade) * alpha * opacity);
    }
"
        ),
        PATTERN_FRAGMENT_FINISH,
    ],
    fast_math: true,
};

/// The outlines' fragment stage and `FragmentStage` struct.
const OUTLINE_FRAGMENT: &str = mln_gfx::minify_msl!(
    r"
struct FragmentStage {
    float4 position [[position, invariant]];
    float2 pos;
#if !defined(HAS_UNIFORM_u_outline_color)
    half4 outline_color;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    half opacity;
#endif
#if defined(PROJECTION_GLOBE)
    float3 globe_normal;
#endif
};

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    // The outline fades over a pixel from the line, as in the GLSL shaders.
    const float dist = length(in.pos - in.position.xy);
    const float alpha = 1.0 - smoothstep(0.0, 1.0, dist);

#if defined(HAS_UNIFORM_u_outline_color)
    const half4 color = half4(props.outline_color);
#else
    const half4 color = in.outline_color;
#endif

#if defined(HAS_UNIFORM_u_opacity)
    const half opacity = props.opacity;
#else
    const half opacity = in.opacity;
#endif

#if defined(PROJECTION_GLOBE)
    const float ndotl = mln_globe_ndotl(in.globe_normal, paintParams);
#else
    const float ndotl = paintParams.light_ambient.w;
#endif
    return half4(mln_fog_at(mln_light(float4(color * opacity * half(alpha)), ndotl, props.lighting_mix, paintParams), in.position.w, in.position.xy, paintParams));
}
"
);

// An instance of the outline shaders is a segment of an outline: a vertex
// and the end of its segment, which the same vertices and a buffer of the
// ends provide. The quad's corner is the vertex. Metal draws no lines wider
// than 1 px, so it draws every outline with these.
pub(crate) const FILL_OUTLINE_INSTANCED: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: &[
        OUTLINE_CORNER,
        OUTLINE_FRAGMENT,
        ROUND_CORNER,
        mln_gfx::minify_msl!(
            r"
FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    device const FillOutlineDrawableUBO& drawable = drawableVector[uboIndex];

#ifndef ROUNDED_CORNERS
    const float2 start = float2(vertx.outline_pos);
#else
    const float2 start = round_corner(float2(vertx.outline_pos), float4(vertx.outline_pos_arc), drawable.corner_distance);
#endif
#ifndef ROUNDED_CORNERS
    const float2 end = float2(vertx.outline_end);
#else
    const float2 end = round_corner(float2(vertx.outline_end), float4(vertx.outline_end_arc), drawable.corner_distance);
#endif
    if (all(start == end)) {
        return { .position = float4(0.0) };
    }
    const OutlineCorner corner = outline_corner(projectTile(start, start, projectionVector[uboIndex]),
                                                projectTile(end, end, projectionVector[uboIndex]),
                                                vertx.pos, paintParams.world_size);
    return {
        .position       = corner.position,
        .pos            = corner.pos,
#if !defined(HAS_UNIFORM_u_outline_color)
        .outline_color  = half4(row_color(ROW_DATA, vertx.feature, drawable.row_layout, 8u, drawable.outline_color_t)),
#endif
#if !defined(HAS_UNIFORM_u_opacity)
        .opacity        = half(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.opacity_t)),
#endif
#if defined(PROJECTION_GLOBE)
        .globe_normal   = globeSurfaceNormal(mix(start, end, corner.t), mix(start, end, corner.t), projectionVector[uboIndex]),
#endif
    };
}
"
        ),
    ],
    fast_math: true,
};

// The pulled outlines read the same vertices, ends and paint values by
// vertex index, four vertices a segment, as storage buffers
// (`FILL_OUTLINE_PULLED`'s `outlineVertices` and on).
pub(crate) const FILL_OUTLINE_PULLED: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: &[
        OUTLINE_CORNER,
        OUTLINE_FRAGMENT,
        mln_gfx::minify_msl!(
            r"
FragmentStage vertex vertexMain(uint vertex_id [[vertex_id]], uint instance_id [[instance_id]] MLN_VERTEX_BINDINGS) {
    // Four vertices a segment, in the order of the instanced quad's corners:
    // a vertex of the fill and the end of the segment that starts there. The draw's
    // first segment is its instance index (`RenderStaticData::pulled_quads_segments`).
    const uint segment = instance_id + vertex_id / 4;
    device const FillOutlineDrawableUBO& drawable = drawableVector[uboIndex];
    const uint vertex_at = segment << (drawable.row_layout >> 31u);
    const uint start_word = outlineVertices[vertex_at];
    const uint end_word = outlineEnds[segment];
    if (start_word == end_word) {
        return { .position = float4(0.0) };
    }

    const uint quad_corner = vertex_id % 4;
    const float2 start = float2(as_type<short2>(start_word));
    const float2 end = float2(as_type<short2>(end_word));
    const OutlineCorner corner = outline_corner(projectTile(start, start, projectionVector[uboIndex]),
                                                projectTile(end, end, projectionVector[uboIndex]),
                                                short2(quad_corner >> 1, quad_corner & 1), paintParams.world_size);


    return {
        .position       = corner.position,
        .pos            = corner.pos,
#if !defined(HAS_UNIFORM_u_outline_color)
        .outline_color  = half4(row_color(ROW_DATA, outlineVertices[vertex_at + 1u], drawable.row_layout, 8u, drawable.outline_color_t)),
#endif
#if !defined(HAS_UNIFORM_u_opacity)
        .opacity        = half(row_number(ROW_DATA, outlineVertices[vertex_at + 1u], drawable.row_layout, 12u, drawable.opacity_t)),
#endif
#if defined(PROJECTION_GLOBE)
        .globe_normal   = globeSurfaceNormal(mix(start, end, corner.t), mix(start, end, corner.t), projectionVector[uboIndex]),
#endif
    };
}
"
        ),
    ],
    fast_math: true,
};

pub(crate) const FILL_PATTERN: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: &[
        MSL_PATTERN_POS,
        ROUND_CORNER,
        mln_gfx::minify_msl!(pattern_stage!()),
        mln_gfx::minify_msl!(
            r"
FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {"
        ),
        PATTERN_VERTEX_SETUP,
        mln_gfx::minify_msl!(
            r"
#ifndef ROUNDED_CORNERS
    const float2 pos = float2(vertx.pos);
#else
    const float2 pos = round_corner(float2(vertx.pos), float4(vertx.arc), drawable.corner_distance);
#endif

    return {
        .position       = projectTile(pos, pos, projectionVector[uboIndex]),
        .v_pos_a        = get_pattern_pos(drawable.pixel_coord_upper, drawable.pixel_coord_lower, props.from_scale * display_size_a, drawable.tile_ratio, pos),
        .v_pos_b        = get_pattern_pos(drawable.pixel_coord_upper, drawable.pixel_coord_lower, props.to_scale * display_size_b, drawable.tile_ratio, pos),
#if !defined(HAS_UNIFORM_u_color)
        .color          = half4(row_color(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.color_t)),
#endif
#if !defined(HAS_UNIFORM_u_pattern_from)
        .pattern_from   = pattern_from,
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
        .pattern_to     = pattern_to,
#endif
#if !defined(HAS_UNIFORM_u_opacity)
        .opacity        = half(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.opacity_t)),
#endif
#if defined(PROJECTION_GLOBE)
        .globe_normal   = globeSurfaceNormal(pos, pos, projectionVector[uboIndex]),
#endif
    };
}
"
        ),
        PATTERN_FRAGMENT_HEAD,
        mln_gfx::minify_msl!(
            r"
    float4 shaded;
    if (tileProps.sdf > 0.5) {
        const float sdf_edge = (256.0 - 64.0) / 256.0;
        const float sdf_gamma_a = max(fwidth(color1.a) * 0.5, 1.0 / 255.0 / 16.0);
        const float sdf_gamma_b = max(fwidth(color2.a) * 0.5, 1.0 / 255.0 / 16.0);
        const float sdf_alpha_a = smoothstep(sdf_edge - sdf_gamma_a, sdf_edge + sdf_gamma_a, color1.a);
        const float sdf_alpha_b = smoothstep(sdf_edge - sdf_gamma_b, sdf_edge + sdf_gamma_b, color2.a);
        shaded = float4(mix(color * sdf_alpha_a, color * sdf_alpha_b, props.fade) * opacity);
    } else {
        shaded = float4(mix(color1, color2, props.fade) * opacity);
    }
"
        ),
        PATTERN_FRAGMENT_FINISH,
    ],
    fast_math: true,
};

pub(crate) const FILL: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: &[
        ROUND_CORNER,
        mln_gfx::minify_msl!(
            r"

struct FragmentStage {
    float4 position [[position, invariant]];

#if !defined(HAS_UNIFORM_u_color)
    half4 color;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    half opacity;
#endif
#if defined(PROJECTION_GLOBE)
    float3 globe_normal;
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    device const FillDrawableUBO& drawable = drawableVector[uboIndex];

#ifndef ROUNDED_CORNERS
    const float2 pos = float2(vertx.pos);
#else
    const float2 pos = round_corner(float2(vertx.pos), float4(vertx.arc), drawable.corner_distance);
#endif
    return {
        .position = projectTile(pos, pos, projectionVector[uboIndex]),
#if !defined(HAS_UNIFORM_u_color)
        .color    = half4(row_color(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.color_t)),
#endif
#if !defined(HAS_UNIFORM_u_opacity)
        .opacity  = half(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.opacity_t)),
#endif
#if defined(PROJECTION_GLOBE)
        .globe_normal = globeSurfaceNormal(pos, pos, projectionVector[uboIndex]),
#endif
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
#if defined(HAS_UNIFORM_u_color)
    const half4 color = half4(props.color);
#else
    const half4 color = in.color;
#endif

#if defined(HAS_UNIFORM_u_opacity)
    const half opacity = props.opacity;
#else
    const half opacity = in.opacity;
#endif

#if defined(PROJECTION_GLOBE)
    const float ndotl = mln_globe_ndotl(in.globe_normal, paintParams);
#else
    const float ndotl = paintParams.light_ambient.w;
#endif
    return half4(mln_fog_at(mln_light(float4(color * opacity), ndotl, props.lighting_mix, paintParams), in.position.w, in.position.xy, paintParams));
}
"
        ),
    ],
    fast_math: true,
};
