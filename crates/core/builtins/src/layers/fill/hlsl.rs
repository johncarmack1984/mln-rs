use mln_gfx::shaders::source::HlslSource;

use crate::layers::pattern::HLSL_PATTERN_POS;

const ROUND_CORNER: &str = r"
// Where the vertex at `pos` is with the corners rounded `distance` tile units
// from them: `arc` is how it moves with the distance (`FillArcVertex`).
float2 round_corner(float2 pos, float4 arc, float distance) {
    return pos + arc.xy / 16384.0 * clamp(distance, arc.w, arc.z);
}
";

const OUTLINE_CORNER: &str = r"
// The width of the outline in pixels.
static const float LINE_WIDTH = 2.0;

// A corner of the quad that draws the segment from `start` to `end`, of clip
// space, as a wide line covers it: LINE_WIDTH pixels across its minor axis
// (vertically when it runs more across the screen than up it), from one end
// to the other, with the attributes of its end as a wide line's fragments get
// them: `pos`, the end in pixels from the bottom left, and `t`, how far along
// the segment that is, from 0 at its start to 1 at its end.
float4 outline_corner(float4 start, float4 end, float2 corner, out float2 pos, out float t) {
    pos = (float2)0.0;
    t = 0.0;
    // The part of the segment in front of the camera, which the GPU clips
    // further: its ends have to be on screen to widen it.
    float near_w = max(start.w, end.w) * 1e-4;
    if (start.w <= near_w && end.w <= near_w) {
        return (float4)0.0;
    }
    float4 a = start;
    float4 b = end;
    float ta = 0.0;
    float tb = 1.0;
    if (a.w < near_w) {
        ta = (a.w - near_w) / (a.w - b.w);
        a = lerp(start, end, ta);
    }
    if (b.w < near_w) {
        tb = (start.w - near_w) / (start.w - b.w);
        b = lerp(start, end, tb);
    }

    float2 world = paintParams.world_size;
    float2 sa = (a.xy / a.w + 1.0) / 2.0 * world;
    float2 sb = (b.xy / b.w + 1.0) / 2.0 * world;
    float2 d = sb - sa;
    if (all(d == 0.0)) {
        return (float4)0.0;
    }
    float2 across = abs(d.x) >= abs(d.y) ? float2(0.0, 1.0) : float2(1.0, 0.0);
    float2 offset = across * (corner.y - 0.5) * LINE_WIDTH;

    bool at_end = corner.x != 0.0;
    float4 clip = at_end ? b : a;
    pos = at_end ? sb : sa;
    t = at_end ? tb : ta;
    return clip + float4(offset * 2.0 / world * clip.w, 0.0, 0.0);
}
";

pub(crate) const FILL: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
#if !defined(HAS_UNIFORM_u_color)
    float4 color : TEXCOORD0;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity : TEXCOORD1;
#endif
};
",
    vertex: &[
        ROUND_CORNER,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if !defined(HAS_UNIFORM_u_color)
    output.color = unpack_mix_color(input.a_color, drawableVector[ubo_index].color_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

#if defined(HAS_UNIFORM_u_arc)
    float2 rounded_pos = float2(input.a_pos);
#else
    float2 rounded_pos = round_corner(float2(input.a_pos), float4(input.a_arc), drawableVector[ubo_index].corner_distance);
#endif
    output.position = projectTile(rounded_pos, rounded_pos);
    return output;
}
",
    ],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
#if defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = input.color;
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = input.opacity;
#endif

    return mln_fog(color * opacity, input.position);
}
"],
};

pub(crate) const FILL_OUTLINE: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
#if !defined(HAS_UNIFORM_u_outline_color)
    float4 color : TEXCOORD0;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity : TEXCOORD1;
#endif
    float2 pos : TEXCOORD2;
};
",
    vertex: &[
        ROUND_CORNER,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if !defined(HAS_UNIFORM_u_outline_color)
    output.color = unpack_mix_color(input.a_outline_color, drawableVector[ubo_index].outline_color_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

#if defined(HAS_UNIFORM_u_arc)
    float2 rounded_pos = float2(input.a_pos);
#else
    float2 rounded_pos = round_corner(float2(input.a_pos), float4(input.a_arc), drawableVector[ubo_index].corner_distance);
#endif
    output.position = projectTile(rounded_pos, rounded_pos);

    // Pixel coordinates start at the top left.
    output.pos = (float2(1.0, -1.0) * output.position.xy / output.position.w + 1.0) / 2.0 * paintParams.world_size;
    return output;
}
",
    ],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
#if defined(HAS_UNIFORM_u_outline_color)
    float4 color = props.outline_color;
#else
    float4 color = input.color;
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = input.opacity;
#endif

    float dist = length(input.pos - input.position.xy);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    return mln_fog(color * (alpha * opacity), input.position);
}
"],
};

pub(crate) const FILL_PATTERN: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 pos_a : TEXCOORD0;
    float2 pos_b : TEXCOORD1;
#if !defined(HAS_UNIFORM_u_color)
    float4 color : TEXCOORD2;
#endif
#if !defined(HAS_UNIFORM_u_pattern_from)
    nointerpolation float4 pattern_from : TEXCOORD3;
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
    nointerpolation float4 pattern_to : TEXCOORD4;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity : TEXCOORD5;
#endif
};
",
    vertex: &[
        HLSL_PATTERN_POS,
        ROUND_CORNER,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if !defined(HAS_UNIFORM_u_color)
    output.color = unpack_mix_color(input.a_color, drawableVector[ubo_index].color_t);
#endif

#if defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from = tilePropsVector[ubo_index].pattern_from;
#else
    float4 pattern_from = float4(input.a_pattern_from);
    output.pattern_from = pattern_from;
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = float4(input.a_pattern_to);
    output.pattern_to = pattern_to;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

    float2 pattern_tl_a = pattern_from.xy;
    float2 pattern_br_a = pattern_from.zw;
    float2 pattern_tl_b = pattern_to.xy;
    float2 pattern_br_b = pattern_to.zw;

#if defined(HAS_UNIFORM_u_pattern_pixel_ratio)
    float pixel_ratio_a = tilePropsVector[ubo_index].pixel_ratio_from;
    float pixel_ratio_b = tilePropsVector[ubo_index].pixel_ratio_to;
#else
    float pixel_ratio_a = input.a_pattern_pixel_ratio.x;
    float pixel_ratio_b = input.a_pattern_pixel_ratio.x;
#endif
    float tileZoomRatio = drawableVector[ubo_index].tile_ratio;
    float fromScale = props.from_scale;
    float toScale = props.to_scale;

    float2 display_size_a = (pattern_br_a - pattern_tl_a) / pixel_ratio_a;
    float2 display_size_b = (pattern_br_b - pattern_tl_b) / pixel_ratio_b;

#if defined(HAS_UNIFORM_u_arc)
    float2 rounded_pos = float2(input.a_pos);
#else
    float2 rounded_pos = round_corner(float2(input.a_pos), float4(input.a_arc), drawableVector[ubo_index].corner_distance);
#endif
    output.pos_a = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper, drawableVector[ubo_index].pixel_coord_lower, fromScale * display_size_a, tileZoomRatio, rounded_pos);
    output.pos_b = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper, drawableVector[ubo_index].pixel_coord_lower, toScale * display_size_b, tileZoomRatio, rounded_pos);

    output.position = projectTile(rounded_pos, rounded_pos);
    return output;
}
",
    ],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
    float4 fragColor = 0;
#if defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from = tilePropsVector[ubo_index].pattern_from;
#else
    float4 pattern_from = input.pattern_from;
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = input.pattern_to;
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = input.opacity;
#endif

#if defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = input.color;
#endif

    float2 pattern_tl_a = pattern_from.xy;
    float2 pattern_br_a = pattern_from.zw;
    float2 pattern_tl_b = pattern_to.xy;
    float2 pattern_br_b = pattern_to.zw;
    float2 texsize = tilePropsVector[ubo_index].texsize;

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color1 = (float4)0.0;
    if (props.fade < 1.0) {
        float2 imagecoord = modulo(input.pos_a, 1.0);
        float2 pos = atlas_pos(pattern_tl_a / texsize, (pattern_br_a - pattern_tl_a) / texsize * imagecoord);
        color1 = image_texture.Sample(image_sampler, pos);
    }
    float4 color2 = (float4)0.0;
    if (props.fade > 0.0) {
        float2 imagecoord_b = modulo(input.pos_b, 1.0);
        float2 pos2 = atlas_pos(pattern_tl_b / texsize, (pattern_br_b - pattern_tl_b) / texsize * imagecoord_b);
        color2 = image_texture.Sample(image_sampler, pos2);
    }

    if (tilePropsVector[ubo_index].sdf > 0.5) {
        float sdf_edge = (256.0 - 64.0) / 256.0;
        float sdf_gamma_a = max(fwidth(color1.a) * 0.5, 1.0 / 255.0 / 16.0);
        float sdf_gamma_b = max(fwidth(color2.a) * 0.5, 1.0 / 255.0 / 16.0);
        float sdf_alpha_a = smoothstep(sdf_edge - sdf_gamma_a, sdf_edge + sdf_gamma_a, color1.a);
        float sdf_alpha_b = smoothstep(sdf_edge - sdf_gamma_b, sdf_edge + sdf_gamma_b, color2.a);
        fragColor = lerp(color * sdf_alpha_a, color * sdf_alpha_b, props.fade) * opacity;
    } else {
        fragColor = lerp(color1, color2, props.fade) * opacity;
    }
    return mln_fog(fragColor, input.position);
}
"],
};

pub(crate) const FILL_OUTLINE_PATTERN: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 pos_a : TEXCOORD0;
    float2 pos_b : TEXCOORD1;
    float2 pos : TEXCOORD2;
#if !defined(HAS_UNIFORM_u_color)
    float4 color : TEXCOORD3;
#endif
#if !defined(HAS_UNIFORM_u_pattern_from)
    nointerpolation float4 pattern_from : TEXCOORD4;
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
    nointerpolation float4 pattern_to : TEXCOORD5;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity : TEXCOORD6;
#endif
};
",
    vertex: &[
        HLSL_PATTERN_POS,
        ROUND_CORNER,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if !defined(HAS_UNIFORM_u_color)
    output.color = unpack_mix_color(input.a_color, drawableVector[ubo_index].color_t);
#endif

#if defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from = tilePropsVector[ubo_index].pattern_from;
#else
    float4 pattern_from = float4(input.a_pattern_from);
    output.pattern_from = pattern_from;
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = float4(input.a_pattern_to);
    output.pattern_to = pattern_to;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

    float2 pattern_tl_a = pattern_from.xy;
    float2 pattern_br_a = pattern_from.zw;
    float2 pattern_tl_b = pattern_to.xy;
    float2 pattern_br_b = pattern_to.zw;

#if defined(HAS_UNIFORM_u_pattern_pixel_ratio)
    float pixel_ratio_a = tilePropsVector[ubo_index].pixel_ratio_from;
    float pixel_ratio_b = tilePropsVector[ubo_index].pixel_ratio_to;
#else
    float pixel_ratio_a = input.a_pattern_pixel_ratio.x;
    float pixel_ratio_b = input.a_pattern_pixel_ratio.x;
#endif
    float tileZoomRatio = drawableVector[ubo_index].tile_ratio;
    float fromScale = props.from_scale;
    float toScale = props.to_scale;

    float2 display_size_a = (pattern_br_a - pattern_tl_a) / pixel_ratio_a;
    float2 display_size_b = (pattern_br_b - pattern_tl_b) / pixel_ratio_b;

#if defined(HAS_UNIFORM_u_arc)
    float2 rounded_pos = float2(input.a_pos);
#else
    float2 rounded_pos = round_corner(float2(input.a_pos), float4(input.a_arc), drawableVector[ubo_index].corner_distance);
#endif
    output.position = projectTile(rounded_pos, rounded_pos);

    output.pos_a = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper, drawableVector[ubo_index].pixel_coord_lower, fromScale * display_size_a, tileZoomRatio, rounded_pos);
    output.pos_b = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper, drawableVector[ubo_index].pixel_coord_lower, toScale * display_size_b, tileZoomRatio, rounded_pos);
    // Pixel coordinates start at the top left.
    output.pos = (float2(1.0, -1.0) * output.position.xy / output.position.w + 1.0) / 2.0 * paintParams.world_size;
    return output;
}
",
    ],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
    float4 fragColor = 0;
#if defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from = tilePropsVector[ubo_index].pattern_from;
#else
    float4 pattern_from = input.pattern_from;
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = input.pattern_to;
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = input.opacity;
#endif

#if defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = input.color;
#endif

    float2 pattern_tl_a = pattern_from.xy;
    float2 pattern_br_a = pattern_from.zw;
    float2 pattern_tl_b = pattern_to.xy;
    float2 pattern_br_b = pattern_to.zw;
    float2 texsize = tilePropsVector[ubo_index].texsize;

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color1 = (float4)0.0;
    if (props.fade < 1.0) {
        float2 imagecoord = modulo(input.pos_a, 1.0);
        float2 pos = atlas_pos(pattern_tl_a / texsize, (pattern_br_a - pattern_tl_a) / texsize * imagecoord);
        color1 = image_texture.Sample(image_sampler, pos);
    }
    float4 color2 = (float4)0.0;
    if (props.fade > 0.0) {
        float2 imagecoord_b = modulo(input.pos_b, 1.0);
        float2 pos2 = atlas_pos(pattern_tl_b / texsize, (pattern_br_b - pattern_tl_b) / texsize * imagecoord_b);
        color2 = image_texture.Sample(image_sampler, pos2);
    }

    float dist = length(input.pos - input.position.xy);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);

    if (tilePropsVector[ubo_index].sdf > 0.5) {
        float sdf_edge = (256.0 - 64.0) / 256.0;
        float sdf_gamma_a = max(fwidth(color1.a) * 0.5, 1.0 / 255.0 / 16.0);
        float sdf_gamma_b = max(fwidth(color2.a) * 0.5, 1.0 / 255.0 / 16.0);
        float sdf_alpha_a = smoothstep(sdf_edge - sdf_gamma_a, sdf_edge + sdf_gamma_a, color1.a);
        float sdf_alpha_b = smoothstep(sdf_edge - sdf_gamma_b, sdf_edge + sdf_gamma_b, color2.a);
        fragColor = lerp(color * sdf_alpha_a, color * sdf_alpha_b, props.fade) * alpha * opacity;
    } else {
        fragColor = lerp(color1, color2, props.fade) * alpha * opacity;
    }
    return mln_fog(fragColor, input.position);
}
"],
};

pub(crate) const FILL_OUTLINE_INSTANCED: HlslSource = HlslSource {
    shared: FILL_OUTLINE.shared,
    vertex: &[
        OUTLINE_CORNER,
        ROUND_CORNER,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if !defined(HAS_UNIFORM_u_outline_color)
    output.color = unpack_mix_color(input.a_outline_color, drawableVector[ubo_index].outline_color_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

#if defined(HAS_UNIFORM_u_outline_pos_arc)
    float2 start = float2(input.a_outline_pos);
#else
    float2 start = round_corner(float2(input.a_outline_pos), float4(input.a_outline_pos_arc), drawableVector[ubo_index].corner_distance);
#endif
#if defined(HAS_UNIFORM_u_outline_end_arc)
    float2 end = float2(input.a_outline_end);
#else
    float2 end = round_corner(float2(input.a_outline_end), float4(input.a_outline_end_arc), drawableVector[ubo_index].corner_distance);
#endif
    float2 pos;
    float t;
    output.position = outline_corner(projectTile(start, start), projectTile(end, end), float2(input.a_pos), pos, t);

    // Pixel coordinates start at the top left.
    output.pos = float2(pos.x, paintParams.world_size.y - pos.y);
    return output;
}
",
    ],
    fragment: FILL_OUTLINE.fragment,
};

pub(crate) const FILL_OUTLINE_PULLED: HlslSource = HlslSource {
    shared: FILL_OUTLINE_INSTANCED.shared,
    vertex: &[
        r"
float2 tile_position(const uint word) {
    return float2(int(word << 16u) >> 16, int(word) >> 16);
}
",
        OUTLINE_CORNER,
        r"
Varyings main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    Varyings output = (Varyings)0;

    // Four vertices a segment, in the order of the instanced quad's corners. The draw's
    // first segment is its instance index (`RenderStaticData::pulled_quads_segments`).
    const uint segment = (instance_id + first_instance) + (vertex_id + first_vertex) / 4u;
    const uint quad_corner = (vertex_id + first_vertex) % 4u;

    // The segment's paint values are its start's.
    const uint paint_layout = drawableVector[ubo_index].paint_layout;
    const uint paint = segment * (paint_layout & 0xffu);
#if !defined(HAS_UNIFORM_u_outline_color)
    const uint color_at = paint + ((paint_layout >> 8u) & 0xffu);
    const float4 outline_color = float4(outlinePaint[color_at], outlinePaint[color_at + 1u],
                                    outlinePaint[color_at + 2u], outlinePaint[color_at + 3u]);
    output.color = unpack_mix_color(outline_color, drawableVector[ubo_index].outline_color_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    const uint opacity_at = paint + ((paint_layout >> 16u) & 0xffu);
    const float2 opacity = float2(outlinePaint[opacity_at], outlinePaint[opacity_at + 1u]);
    output.opacity = unpack_mix_float(opacity, drawableVector[ubo_index].opacity_t);
#endif

    // The fill's vertices and the ends of the outline segments that start at
    // them, a word each: x and y in its halves.
    const float2 start = tile_position(outlineVertices[segment]);
    const float2 end = tile_position(outlineEnds[segment]);
    const float2 corner = float2(float(quad_corner >> 1u), float(quad_corner & 1u));
    float2 pos;
    float t;
    output.position = outline_corner(projectTile(start, start), projectTile(end, end), corner, pos, t);

    // Pixel coordinates start at the top left.
    output.pos = float2(pos.x, paintParams.world_size.y - pos.y);
    return output;
}
",
    ],
    fragment: FILL_OUTLINE_INSTANCED.fragment,
};

pub(crate) const FILL_OUTLINE_PATTERN_INSTANCED: HlslSource = HlslSource {
    shared: FILL_OUTLINE_PATTERN.shared,
    vertex: &[
        HLSL_PATTERN_POS,
        OUTLINE_CORNER,
        ROUND_CORNER,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if !defined(HAS_UNIFORM_u_color)
    output.color = unpack_mix_color(input.a_color, drawableVector[ubo_index].color_t);
#endif

#if defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from = tilePropsVector[ubo_index].pattern_from;
#else
    float4 pattern_from = float4(input.a_pattern_from);
    output.pattern_from = pattern_from;
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = float4(input.a_pattern_to);
    output.pattern_to = pattern_to;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

#if defined(HAS_UNIFORM_u_pattern_pixel_ratio)
    float pixel_ratio_a = tilePropsVector[ubo_index].pixel_ratio_from;
    float pixel_ratio_b = tilePropsVector[ubo_index].pixel_ratio_to;
#else
    float pixel_ratio_a = input.a_pattern_pixel_ratio.x;
    float pixel_ratio_b = input.a_pattern_pixel_ratio.x;
#endif
    float2 display_size_a = (pattern_from.zw - pattern_from.xy) / pixel_ratio_a;
    float2 display_size_b = (pattern_to.zw - pattern_to.xy) / pixel_ratio_b;

#if defined(HAS_UNIFORM_u_outline_pos_arc)
    float2 start = float2(input.a_outline_pos);
#else
    float2 start = round_corner(float2(input.a_outline_pos), float4(input.a_outline_pos_arc), drawableVector[ubo_index].corner_distance);
#endif
#if defined(HAS_UNIFORM_u_outline_end_arc)
    float2 end = float2(input.a_outline_end);
#else
    float2 end = round_corner(float2(input.a_outline_end), float4(input.a_outline_end_arc), drawableVector[ubo_index].corner_distance);
#endif
    float2 pos;
    float t;
    output.position = outline_corner(projectTile(start, start), projectTile(end, end), float2(input.a_pos), pos, t);

    float2 position = lerp(start, end, t);
    output.pos_a = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper, drawableVector[ubo_index].pixel_coord_lower, props.from_scale * display_size_a, drawableVector[ubo_index].tile_ratio, position);
    output.pos_b = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper, drawableVector[ubo_index].pixel_coord_lower, props.to_scale * display_size_b, drawableVector[ubo_index].tile_ratio, position);
    // Pixel coordinates start at the top left.
    output.pos = float2(pos.x, paintParams.world_size.y - pos.y);
    return output;
}
",
    ],
    fragment: FILL_OUTLINE_PATTERN.fragment,
};
