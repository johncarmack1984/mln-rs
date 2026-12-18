use mln_gfx::shaders::source::HlslSource;

const PROJECT_LINE: &str = r"
// The maximum allowed miter limit is 2.0 at the moment. The extrude normal is stored
// in a byte (-128..127). We scale regular normals up to length 63, but there are also
// 'special' normals that have a bigger length (of up to 126 in this case).
#define LINE_NORMAL_SCALE (1.0 / 63.0)

void project_line(VertexInput input, inout Varyings output, float gapwidth, float offset, float width) {
    // the distance over which the line edge fades out.
    // Retina devices need a smaller distance to avoid aliasing.
    float ANTIALIASING = 1.0 / paintParams.pixel_ratio / 2.0;

    float2 a_extrude = float2(input.a_data.xy) - 128.0;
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

    // Scale the extrusion vector down to a normal and then up by the line width
    // of this vertex.
    float2 dist = outset * a_extrude * LINE_NORMAL_SCALE;

    // Offset the line to the side: along the miter vector of a join, which
    // every vertex of the join shares, and the vertex's normal elsewhere.
    float2 offset2 = offset * float2(input.a_offset_normal) * LINE_NORMAL_SCALE * normal.y;

    float ratio = drawableVector[ubo_index].ratio;
#ifdef PROJECTION_GLOBE
    float adjustedThickness = projectLineThickness(pos.y);
    float4 projected_no_extrude = projectTile(pos + offset2 / ratio * adjustedThickness);
    float2 extrudedPos = pos + (offset2 + dist) / ratio * adjustedThickness;
    output.position = projectTile(extrudedPos);
    output.tile_x = antimeridianClipX(extrudedPos);
    float4 projected_extrude = output.position - projected_no_extrude;
#else
    float4 projected_extrude = mul(drawableVector[ubo_index].matrix, float4(dist / ratio, 0.0, 0.0));
    output.position = applyLayerDepth(mul(drawableVector[ubo_index].matrix, float4(pos + offset2 / ratio, 0.0, 1.0)) + projected_extrude);
#endif

    // calculate how much the perspective view squishes or stretches the extrude
    float extrude_length_without_perspective = length(dist);
    float extrude_length_with_perspective = length(projected_extrude.xy / output.position.w * paintParams.units_to_pixels);
    output.gamma_scale = extrude_length_without_perspective / extrude_length_with_perspective;

    output.width2 = float2(outset, inset);
}
";

pub(crate) const LINE: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 normal : TEXCOORD0;
    float2 width2 : TEXCOORD1;
    float gamma_scale : TEXCOORD2;
#if !defined(HAS_UNIFORM_u_color)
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
#endif
};
",
    vertex: &[
        PROJECT_LINE,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#ifndef HAS_UNIFORM_u_color
    output.color = unpack_mix_color(input.a_color, drawableVector[ubo_index].color_t);
#endif

#ifndef HAS_UNIFORM_u_blur
    output.blur = unpack_mix_float(input.a_blur, drawableVector[ubo_index].blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

#ifndef HAS_UNIFORM_u_gapwidth
    float gapwidth = unpack_mix_float(input.a_gapwidth, drawableVector[ubo_index].gapwidth_t) / 2.0;
#else
    float gapwidth = props.gapwidth / 2.0;
#endif

#ifndef HAS_UNIFORM_u_offset
    float offset = unpack_mix_float(input.a_offset, drawableVector[ubo_index].offset_t) * -1.0;
#else
    float offset = props.offset * -1.0;
#endif

#ifndef HAS_UNIFORM_u_width
    float width = unpack_mix_float(input.a_width, drawableVector[ubo_index].width_t);
#else
    float width = props.width;
#endif

    project_line(input, output, gapwidth, offset, width);
    return output;
}
",
    ],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(input.tile_x)) {
        discard;
    }
#endif

#ifdef HAS_UNIFORM_u_color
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

    return mln_fog(color * (alpha * opacity), input.position);
}
"],
};

pub(crate) const LINE_GRADIENT: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 normal : TEXCOORD0;
    float2 width2 : TEXCOORD1;
    float gamma_scale : TEXCOORD2;
    float2 uv : TEXCOORD3;
#if !defined(HAS_UNIFORM_u_blur)
    float blur : TEXCOORD4;
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    float opacity : TEXCOORD5;
#endif
#ifdef PROJECTION_GLOBE
    float tile_x : TEXCOORD6;
#endif
};
",
    vertex: &[
        PROJECT_LINE,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#ifndef HAS_UNIFORM_u_blur
    output.blur = unpack_mix_float(input.a_blur, drawableVector[ubo_index].blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

#ifndef HAS_UNIFORM_u_gapwidth
    float gapwidth = unpack_mix_float(input.a_gapwidth, drawableVector[ubo_index].gapwidth_t) / 2.0;
#else
    float gapwidth = props.gapwidth / 2.0;
#endif

#ifndef HAS_UNIFORM_u_offset
    float offset = unpack_mix_float(input.a_offset, drawableVector[ubo_index].offset_t) * -1.0;
#else
    float offset = props.offset * -1.0;
#endif

#ifndef HAS_UNIFORM_u_width
    float width = unpack_mix_float(input.a_width, drawableVector[ubo_index].width_t);
#else
    float width = props.width;
#endif

    // Along the row of the tile's color ramp that covers the clipped line.
    output.uv = float2(input.a_progress.x, (input.a_progress.y + 0.5) / drawableVector[ubo_index].ramp_height);

    project_line(input, output, gapwidth, offset, width);
    return output;
}
",
    ],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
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

    // Calculate the distance of the pixel from the line in pixels.
    float dist = length(input.normal) * input.width2.x;

    // Calculate the antialiasing fade factor. This is either when fading in
    // the line in case of an offset line (input.width2.y) or when fading out
    // (input.width2.x)
    float blur2 = (blur + 1.0 / paintParams.pixel_ratio) * input.gamma_scale;
    float alpha = clamp(min(dist - (input.width2.y - blur2), input.width2.x - dist) / blur2, 0.0, 1.0);

    float4 color = image_texture.Sample(image_sampler, input.uv);

    return mln_fog(color * (alpha * opacity), input.position);
}
"],
};

pub(crate) const LINE_PATTERN: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 normal : TEXCOORD0;
    float2 width2 : TEXCOORD1;
    float gamma_scale : TEXCOORD2;
    float linesofar : TEXCOORD3;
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
#endif
};
",
    vertex: &[
        PROJECT_LINE,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#ifndef HAS_UNIFORM_u_blur
    output.blur = unpack_mix_float(input.a_blur, drawableVector[ubo_index].blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

#ifndef HAS_UNIFORM_u_gapwidth
    float gapwidth = unpack_mix_float(input.a_gapwidth, drawableVector[ubo_index].gapwidth_t) / 2.0;
#else
    float gapwidth = props.gapwidth / 2.0;
#endif

#ifndef HAS_UNIFORM_u_offset
    float offset = unpack_mix_float(input.a_offset, drawableVector[ubo_index].offset_t) * -1.0;
#else
    float offset = props.offset * -1.0;
#endif

#ifndef HAS_UNIFORM_u_width
    float width = unpack_mix_float(input.a_width, drawableVector[ubo_index].width_t);
#else
    float width = props.width;
#endif

#ifndef HAS_UNIFORM_u_pattern_from
    output.pattern_from = float4(input.a_pattern_from);
#endif

#ifndef HAS_UNIFORM_u_pattern_to
    output.pattern_to = float4(input.a_pattern_to);
#endif
#ifndef HAS_UNIFORM_u_width
    output.floorwidth = unpack_mix_float(input.a_width, drawableVector[ubo_index].floorwidth_t);
#endif

    const float LINE_DISTANCE_SCALE = 2.0;

    float4 data = float4(input.a_data);

    project_line(input, output, gapwidth, offset, width);
    output.linesofar = (floor(data.z / 4.0) + data.w * 64.0) * LINE_DISTANCE_SCALE;
    return output;
}
",
    ],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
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
    float pixelRatio = tile_scale.x;
    float tileZoomRatio = tile_scale.y;
    float fromScale = tile_scale.z;
    float toScale = tile_scale.w;

    float2 display_size_a = float2((pattern_br_a.x - pattern_tl_a.x) / pixelRatio, (pattern_br_a.y - pattern_tl_a.y) / pixelRatio);
    float2 display_size_b = float2((pattern_br_b.x - pattern_tl_b.x) / pixelRatio, (pattern_br_b.y - pattern_tl_b.y) / pixelRatio);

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
    float fade = tilePropsVector[ubo_index].fade;
    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color_a = (float4)0.0;
    if (fade < 1.0) {
        float x_a = modulo(input.linesofar / pattern_size_a.x * aspect_a, 1.0);
        float2 pos_a = atlas_pos((pattern_tl_a - 1.0) * texel_size, (pattern_br_a - pattern_tl_a + 2.0) * texel_size * float2(x_a, y));
        pos_a = clamp(pos_a, (pattern_tl_a - 1.0) * texel_size + half_texel, (pattern_br_a + 1.0) * texel_size - half_texel);
        color_a = image_texture.Sample(image_sampler, pos_a);
    }
    float4 color_b = (float4)0.0;
    if (fade > 0.0) {
        float x_b = modulo(input.linesofar / pattern_size_b.x * aspect_b, 1.0);
        float2 pos_b = atlas_pos((pattern_tl_b - 1.0) * texel_size, (pattern_br_b - pattern_tl_b + 2.0) * texel_size * float2(x_b, y));
        pos_b = clamp(pos_b, (pattern_tl_b - 1.0) * texel_size + half_texel, (pattern_br_b + 1.0) * texel_size - half_texel);
        color_b = image_texture.Sample(image_sampler, pos_b);
    }

    float4 color = lerp(color_a, color_b, fade);

    return mln_fog(color * (alpha * opacity), input.position);
}
"],
};

pub(crate) const LINE_SDF: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 normal : TEXCOORD0;
    float2 width2 : TEXCOORD1;
    float gamma_scale : TEXCOORD2;
    float2 tex_a : TEXCOORD3;
    float2 tex_b : TEXCOORD4;
#if !defined(HAS_UNIFORM_u_color)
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
#endif
#if !defined(HAS_UNIFORM_u_dasharray)
    nointerpolation float dash_width : TEXCOORD10;
#endif
};
",
    vertex: &[
        PROJECT_LINE,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#ifndef HAS_UNIFORM_u_color
    output.color = unpack_mix_color(input.a_color, drawableVector[ubo_index].color_t);
#endif

#ifndef HAS_UNIFORM_u_blur
    output.blur = unpack_mix_float(input.a_blur, drawableVector[ubo_index].blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

#ifndef HAS_UNIFORM_u_floorwidth
    float floorwidth = unpack_mix_float(input.a_floorwidth, drawableVector[ubo_index].floorwidth_t);
    output.floorwidth = floorwidth;
#else
    float floorwidth = props.floorwidth;
#endif

#ifndef HAS_UNIFORM_u_offset
    float offset = unpack_mix_float(input.a_offset, drawableVector[ubo_index].offset_t) * -1.0;
#else
    float offset = props.offset * -1.0;
#endif

#ifndef HAS_UNIFORM_u_width
    float width = unpack_mix_float(input.a_width, drawableVector[ubo_index].width_t);
#else
    float width = props.width;
#endif

#ifndef HAS_UNIFORM_u_gapwidth
    float gapwidth = unpack_mix_float(input.a_gapwidth, drawableVector[ubo_index].gapwidth_t) / 2.0;
#else
    float gapwidth = props.gapwidth / 2.0;
#endif

    const float LINE_DISTANCE_SCALE = 2.0;

    float4 data = float4(input.a_data);
    float linesofar = (floor(data.z / 4.0) + data.w * 64.0) * LINE_DISTANCE_SCALE;

    project_line(input, output, gapwidth, offset, width);

#ifdef HAS_UNIFORM_u_dasharray
    float2 patternscale_a = drawableVector[ubo_index].patternscale_a;
    float2 patternscale_b = drawableVector[ubo_index].patternscale_b;
    float tex_y_a = drawableVector[ubo_index].tex_y_a;
    float tex_y_b = drawableVector[ubo_index].tex_y_b;
#else
    // The dash attribute: the pattern's middle row, row span and length.
    float atlas_height = drawableVector[ubo_index].atlas_height;
    float2 patternscale_a = float2(drawableVector[ubo_index].patternscale_a.x / input.a_dasharray.z, -input.a_dasharray.y / 2.0 / atlas_height);
    float2 patternscale_b = float2(drawableVector[ubo_index].patternscale_b.x / input.a_dasharray.z, patternscale_a.y);
    float tex_y_a = (input.a_dasharray.x + 0.5) / atlas_height;
    float tex_y_b = tex_y_a;
    output.dash_width = input.a_dasharray.z;
#endif
    output.tex_a = float2(linesofar * patternscale_a.x / floorwidth, output.normal.y * patternscale_a.y + tex_y_a);
    output.tex_b = float2(linesofar * patternscale_b.x / floorwidth, output.normal.y * patternscale_b.y + tex_y_b);
    return output;
}
",
    ],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
#ifdef PROJECTION_GLOBE
    if (clippedAtAntimeridian(input.tile_x)) {
        discard;
    }
#endif

#ifdef HAS_UNIFORM_u_color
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

    float sdfdist_a = image_texture.Sample(image_sampler, input.tex_a).r;
    float sdfdist_b = image_texture.Sample(image_sampler, input.tex_b).r;
    float sdfdist = lerp(sdfdist_a, sdfdist_b, tilePropsVector[ubo_index].mix);
#ifdef HAS_UNIFORM_u_dasharray
    float sdfgamma = tilePropsVector[ubo_index].sdfgamma;
#else
    float sdfgamma = tilePropsVector[ubo_index].sdfgamma / input.dash_width;
#endif
    float alpha = clamp(min(dist - (input.width2.y - blur2), input.width2.x - dist) / blur2, 0.0, 1.0) *
                  smoothstep(0.5 - sdfgamma / floorwidth, 0.5 + sdfgamma / floorwidth, sdfdist);

    return mln_fog(color * (alpha * opacity), input.position);
}
"],
};

pub(crate) const LINE_GRADIENT_SDF: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float2 normal : TEXCOORD0;
    float2 width2 : TEXCOORD1;
    float gamma_scale : TEXCOORD2;
    float2 tex_a : TEXCOORD3;
    float2 tex_b : TEXCOORD4;
    float2 uv : TEXCOORD5;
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
#endif
#if !defined(HAS_UNIFORM_u_dasharray)
    nointerpolation float dash_width : TEXCOORD10;
#endif
};
",
    vertex: &[
        PROJECT_LINE,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#ifndef HAS_UNIFORM_u_blur
    output.blur = unpack_mix_float(input.a_blur, drawableVector[ubo_index].blur_t);
#endif

#ifndef HAS_UNIFORM_u_opacity
    output.opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
#endif

#ifndef HAS_UNIFORM_u_floorwidth
    float floorwidth = unpack_mix_float(input.a_floorwidth, drawableVector[ubo_index].floorwidth_t);
    output.floorwidth = floorwidth;
#else
    float floorwidth = props.floorwidth;
#endif

#ifndef HAS_UNIFORM_u_offset
    float offset = unpack_mix_float(input.a_offset, drawableVector[ubo_index].offset_t) * -1.0;
#else
    float offset = props.offset * -1.0;
#endif

#ifndef HAS_UNIFORM_u_width
    float width = unpack_mix_float(input.a_width, drawableVector[ubo_index].width_t);
#else
    float width = props.width;
#endif

#ifndef HAS_UNIFORM_u_gapwidth
    float gapwidth = unpack_mix_float(input.a_gapwidth, drawableVector[ubo_index].gapwidth_t) / 2.0;
#else
    float gapwidth = props.gapwidth / 2.0;
#endif

    const float LINE_DISTANCE_SCALE = 2.0;

    float4 data = float4(input.a_data);
    float linesofar = (floor(data.z / 4.0) + data.w * 64.0) * LINE_DISTANCE_SCALE;
    // Along the row of the tile's color ramp that covers the clipped line.
    output.uv = float2(input.a_progress.x, (input.a_progress.y + 0.5) / drawableVector[ubo_index].ramp_height);

    project_line(input, output, gapwidth, offset, width);

#ifdef HAS_UNIFORM_u_dasharray
    float2 patternscale_a = drawableVector[ubo_index].patternscale_a;
    float2 patternscale_b = drawableVector[ubo_index].patternscale_b;
    float tex_y_a = drawableVector[ubo_index].tex_y_a;
    float tex_y_b = drawableVector[ubo_index].tex_y_b;
#else
    // The dash attribute: the pattern's middle row, row span and length.
    float atlas_height = drawableVector[ubo_index].atlas_height;
    float2 patternscale_a = float2(drawableVector[ubo_index].patternscale_a.x / input.a_dasharray.z, -input.a_dasharray.y / 2.0 / atlas_height);
    float2 patternscale_b = float2(drawableVector[ubo_index].patternscale_b.x / input.a_dasharray.z, patternscale_a.y);
    float tex_y_a = (input.a_dasharray.x + 0.5) / atlas_height;
    float tex_y_b = tex_y_a;
    output.dash_width = input.a_dasharray.z;
#endif
    output.tex_a = float2(linesofar * patternscale_a.x / floorwidth, output.normal.y * patternscale_a.y + tex_y_a);
    output.tex_b = float2(linesofar * patternscale_b.x / floorwidth, output.normal.y * patternscale_b.y + tex_y_b);
    return output;
}
",
    ],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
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

    float sdfdist_a = image_dash_texture.Sample(image_dash_sampler, input.tex_a).r;
    float sdfdist_b = image_dash_texture.Sample(image_dash_sampler, input.tex_b).r;
    float sdfdist = lerp(sdfdist_a, sdfdist_b, tilePropsVector[ubo_index].mix);
#ifdef HAS_UNIFORM_u_dasharray
    float sdfgamma = tilePropsVector[ubo_index].sdfgamma;
#else
    float sdfgamma = tilePropsVector[ubo_index].sdfgamma / input.dash_width;
#endif
    float alpha = clamp(min(dist - (input.width2.y - blur2), input.width2.x - dist) / blur2, 0.0, 1.0) *
                  smoothstep(0.5 - sdfgamma / floorwidth, 0.5 + sdfgamma / floorwidth, sdfdist);

    float4 color = image_texture.Sample(image_sampler, input.uv);

    return mln_fog(color * (alpha * opacity), input.position);
}
"],
};
