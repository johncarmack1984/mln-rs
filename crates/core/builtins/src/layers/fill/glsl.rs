//! The GLSL (for Vulkan, OpenGL, and OpenGL ES) of the fills'
//! programs.

use mln_gfx::shaders::block::UniformBlock;
use mln_gfx::shaders::source::Precision::Low;
use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSection, GlslSource};

use super::ubo::FillPatternTilePropsUBO;
use crate::layers::pattern::GLSL_PATTERN_POS;

/// The precisions of the fills' values.
const FILL_DECLARATIONS: GlslEsDeclarations =
    GlslEsDeclarations { highp_samplers: &["feature_rows"], ..GlslEsDeclarations::DEFAULT };

/// The precisions of the pattern fills' values.
const FILL_PATTERN_DECLARATIONS: GlslEsDeclarations = GlslEsDeclarations {
    members: &[(FillPatternTilePropsUBO::BLOCK, Low, &["sdf"])],
    highp_samplers: &["feature_rows"],
    ..GlslEsDeclarations::DEFAULT
};

/// `round_corner`, where a vertex of a fill with rounded corners is.
const ROUND_CORNER: GlslSection = mln_gfx::glsl_section!(
    r"
// Where the vertex at `pos` is with the corners rounded `distance` tile units
// from them: `arc` is how it moves with the distance (`FillArcVertex`).
highp vec2 round_corner(highp vec2 pos, highp vec4 arc, highp float distance) {
    return pos + arc.xy / 16384.0 * clamp(distance, arc.w, arc.z);
}
"
);

/// Discards fragments outside the half-open tile box `[0, 8192)`.
const CLIP_FILL_TO_TILE: GlslSection = mln_gfx::glsl_section!(
    r"
#ifdef TILE_CLIP
    // Shift the half-open tile box [0, 8192) by 0.01 px via fwidth so pixel
    // centers on a tile seam land on the right/bottom tile rather than both
    // tiles discarding on f32 interpolation noise.
    highp vec4 tile_clip_eps = fwidth(v_tile_clip) * 0.01;
    if (v_tile_clip.x < -tile_clip_eps.x || v_tile_clip.y <= tile_clip_eps.y
        || v_tile_clip.z < -tile_clip_eps.z || v_tile_clip.w <= tile_clip_eps.w) {
        discard;
    }
#endif
"
);

/// Shared varying declarations for pattern fills and pattern fill outlines.
macro_rules! pattern_varyings {
    ($dir:literal, fill) => {
        concat!(
            "MLN_LOC(0) ",
            $dir,
            " vec2 v_pos_a;\n",
            "MLN_LOC(1) ",
            $dir,
            " vec2 v_pos_b;\n",
            "#if !defined(HAS_UNIFORM_u_color)\n",
            "MLN_LOC(2) ",
            $dir,
            " highp vec4 v_color;\n",
            "#endif\n",
            "#if !defined(HAS_UNIFORM_u_pattern_from)\n",
            "MLN_LOC(3) flat ",
            $dir,
            " highp vec4 v_pattern_from;\n",
            "#endif\n",
            "#if !defined(HAS_UNIFORM_u_pattern_to)\n",
            "MLN_LOC(4) flat ",
            $dir,
            " highp vec4 v_pattern_to;\n",
            "#endif\n",
            "#if !defined(HAS_UNIFORM_u_opacity)\n",
            "MLN_LOC(5) ",
            $dir,
            " lowp float v_opacity;\n",
            "#endif\n",
            "#ifdef PROJECTION_GLOBE\n",
            "MLN_LOC(7) ",
            $dir,
            " highp vec3 v_globe_normal;\n",
            "#endif\n",
            "#ifdef TILE_CLIP\n",
            "MLN_LOC(8) ",
            $dir,
            " highp vec4 v_tile_clip;\n",
            "#endif\n",
        )
    };
    ($dir:literal, outline) => {
        concat!(pattern_varyings!($dir, fill), "MLN_LOC(6) ", $dir, " vec2 v_pos;\n",)
    };
}

/// Shared pattern paint-attribute and display-size setup in vertex stages.
const PATTERN_VERTEX_SETUP: GlslSection = mln_gfx::glsl_section!(
    r"
#if !defined(HAS_UNIFORM_u_color)
    v_color = row_color(uint(a_feature), MLN_drawableVector_row_layout, 4u, MLN_drawableVector_color_t);
#endif

    highp vec4 pattern_from;
#if defined(HAS_UNIFORM_u_pattern_from)
    pattern_from = MLN_tilePropsVector_pattern_from;
#else
    pattern_from = row_block(uint(a_feature), MLN_drawableVector_row_layout, 16u);
    v_pattern_from = pattern_from;
#endif

    highp vec4 pattern_to;
#if defined(HAS_UNIFORM_u_pattern_to)
    pattern_to = MLN_tilePropsVector_pattern_to;
#else
    pattern_to = row_block(uint(a_feature), MLN_drawableVector_row_layout, 16u);
    v_pattern_to = pattern_to;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    v_opacity = row_number(uint(a_feature), MLN_drawableVector_row_layout, 12u, MLN_drawableVector_opacity_t);
#endif

    float pixel_ratio_a;
    float pixel_ratio_b;
#if defined(HAS_UNIFORM_u_pattern_pixel_ratio)
    pixel_ratio_a = MLN_tilePropsVector_pixel_ratio_from;
    pixel_ratio_b = MLN_tilePropsVector_pixel_ratio_to;
#else
    pixel_ratio_a = row_number(uint(a_feature), MLN_drawableVector_row_layout, 20u, 0.0);
    pixel_ratio_b = row_number(uint(a_feature), MLN_drawableVector_row_layout, 20u, 0.0);
#endif
    vec2 display_size_a = (pattern_from.zw - pattern_from.xy) / pixel_ratio_a;
    vec2 display_size_b = (pattern_to.zw - pattern_to.xy) / pixel_ratio_b;
"
);

const PATTERN_VERTEX_PROJ: GlslSection = mln_gfx::glsl_section!(
    r"
    highp vec2 rounded_pos;
#ifndef ROUNDED_CORNERS
    rounded_pos = vec2(a_pos);
#else
    rounded_pos = round_corner(vec2(a_pos), vec4(a_arc), MLN_drawableVector_corner_distance);
#endif
    gl_Position = projectTile(rounded_pos, rounded_pos);
#ifdef PROJECTION_GLOBE
    v_globe_normal = globeSurfaceNormal(rounded_pos, rounded_pos);
#endif
#ifdef TILE_CLIP
    highp vec2 tile_t = MLN_PROJECTION_translate;
    v_tile_clip = vec4(rounded_pos.x + tile_t.x, (8192.0 - rounded_pos.x) - tile_t.x, rounded_pos.y + tile_t.y, (8192.0 - rounded_pos.y) - tile_t.y);
#endif

    v_pos_a = get_pattern_pos(MLN_drawableVector_pixel_coord_upper, MLN_drawableVector_pixel_coord_lower, props.from_scale * display_size_a, MLN_drawableVector_tile_ratio, rounded_pos);
    v_pos_b = get_pattern_pos(MLN_drawableVector_pixel_coord_upper, MLN_drawableVector_pixel_coord_lower, props.to_scale * display_size_b, MLN_drawableVector_tile_ratio, rounded_pos);
"
);

const PATTERN_FRAGMENT_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"
void main() {
    highp vec4 pattern_from;
#if defined(HAS_UNIFORM_u_pattern_from)
    pattern_from = MLN_tilePropsVector_pattern_from;
#else
    pattern_from = v_pattern_from;
#endif

    highp vec4 pattern_to;
#if defined(HAS_UNIFORM_u_pattern_to)
    pattern_to = MLN_tilePropsVector_pattern_to;
#else
    pattern_to = v_pattern_to;
#endif

    lowp float opacity;
#if defined(HAS_UNIFORM_u_opacity)
    opacity = props.opacity;
#else
    opacity = v_opacity;
#endif

    highp vec4 color;
#if defined(HAS_UNIFORM_u_color)
    color = props.color;
#else
    color = v_color;
#endif

    vec2 pattern_tl_a = pattern_from.xy;
    vec2 pattern_br_a = pattern_from.zw;
    vec2 pattern_tl_b = pattern_to.xy;
    vec2 pattern_br_b = pattern_to.zw;
    vec2 texsize = MLN_tilePropsVector_texsize;

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    vec4 color1 = vec4(0.0);
    if (props.fade < 1.0) {
        vec2 imagecoord = mod(v_pos_a, 1.0);
        highp vec2 pos = atlas_pos(pattern_tl_a / texsize, (pattern_br_a - pattern_tl_a) / texsize * imagecoord);
        color1 = texture(u_image, pos);
    }
    vec4 color2 = vec4(0.0);
    if (props.fade > 0.0) {
        vec2 imagecoord_b = mod(v_pos_b, 1.0);
        highp vec2 pos2 = atlas_pos(pattern_tl_b / texsize, (pattern_br_b - pattern_tl_b) / texsize * imagecoord_b);
        color2 = texture(u_image, pos2);
    }
"
);

const PATTERN_FRAGMENT_FINISH: GlslSection = mln_gfx::glsl_section!(
    r"#ifdef PROJECTION_GLOBE
    highp float ndotl = mln_globe_ndotl(v_globe_normal);
#else
    highp float ndotl = paintParams.light_ambient.w;
#endif
    fragColor = mln_fog(mln_light(out_color, ndotl, props.lighting_mix), gl_FragCoord.w);
}
"
);

/// Shared vertex and fragment shader for `FILL_PATTERN` and `FILL_OUTLINE_PATTERN`.
macro_rules! fill_pattern_shader {
    (
        kind: $kind:ident,
        vertex_outline: $vertex_outline:expr,
        fragment_alpha: $fragment_alpha:expr,
        alpha_mul: $alpha_mul:expr,
    ) => {
        GlslSource {
            vertex: &[
                GLSL_PATTERN_POS,
                ROUND_CORNER,
                mln_gfx::glsl_section!(concat!("\n", pattern_varyings!("out", $kind), "\nvoid main() {")),
                PATTERN_VERTEX_SETUP,
                PATTERN_VERTEX_PROJ,
                mln_gfx::glsl_section!(concat!($vertex_outline, "}\n")),
            ],
            fragment: &[
                mln_gfx::glsl_section!(concat!(
                    "#ifdef GL_ES\nprecision highp float;\n#endif\n\n",
                    pattern_varyings!("in", $kind)
                )),
                PATTERN_FRAGMENT_HEAD,
                mln_gfx::glsl_section!(concat!(
                    $fragment_alpha,
                    r"
    vec4 out_color;
    if (MLN_tilePropsVector_sdf > 0.5) {
        highp float sdf_edge = (256.0 - 64.0) / 256.0;
        highp float sdf_gamma_a = max(fwidth(color1.a) * 0.5, 1.0 / 255.0 / 16.0);
        highp float sdf_gamma_b = max(fwidth(color2.a) * 0.5, 1.0 / 255.0 / 16.0);
        float sdf_alpha_a = smoothstep(sdf_edge - sdf_gamma_a, sdf_edge + sdf_gamma_a, color1.a);
        float sdf_alpha_b = smoothstep(sdf_edge - sdf_gamma_b, sdf_edge + sdf_gamma_b, color2.a);
        out_color = mix(color * sdf_alpha_a, color * sdf_alpha_b, props.fade)",
                    $alpha_mul,
                    r" * opacity;
    } else {
        out_color = mix(color1, color2, props.fade)",
                    $alpha_mul,
                    r" * opacity;
    }"
                )),
                CLIP_FILL_TO_TILE,
                PATTERN_FRAGMENT_FINISH,
            ],
        }
    };
}

pub(crate) const FILL: GlslSource = GlslSource {
    vertex: &[
        ROUND_CORNER,
        mln_gfx::glsl_section!(
            r"

#if !defined(HAS_UNIFORM_u_color)
MLN_LOC(0) flat out highp vec4 v_color;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(1) flat out lowp float v_opacity;
#endif
#ifdef PROJECTION_GLOBE
MLN_LOC(2) out highp vec3 v_globe_normal;
#endif
#ifdef TILE_CLIP
MLN_LOC(3) out highp vec4 v_tile_clip;
#endif

void main() {
#if !defined(HAS_UNIFORM_u_color)
    v_color = row_color(uint(a_feature), MLN_drawableVector_row_layout, 4u, MLN_drawableVector_color_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    v_opacity = row_number(uint(a_feature), MLN_drawableVector_row_layout, 12u, MLN_drawableVector_opacity_t);
#endif

    highp vec2 rounded_pos;
#ifndef ROUNDED_CORNERS
    rounded_pos = vec2(a_pos);
#else
    rounded_pos = round_corner(vec2(a_pos), vec4(a_arc), MLN_drawableVector_corner_distance);
#endif
    gl_Position = projectTile(rounded_pos, rounded_pos);
#ifdef PROJECTION_GLOBE
    v_globe_normal = globeSurfaceNormal(rounded_pos, rounded_pos);
#endif
#ifdef TILE_CLIP
    highp vec2 tile_t = MLN_PROJECTION_translate;
    v_tile_clip = vec4(rounded_pos.x + tile_t.x, (8192.0 - rounded_pos.x) - tile_t.x, rounded_pos.y + tile_t.y, (8192.0 - rounded_pos.y) - tile_t.y);
#endif
}
"
        ),
    ],
    fragment: &[
        mln_gfx::glsl_section!(
            r"

#if !defined(HAS_UNIFORM_u_color)
MLN_LOC(0) flat in highp vec4 v_color;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(1) flat in lowp float v_opacity;
#endif
#ifdef PROJECTION_GLOBE
MLN_LOC(2) in highp vec3 v_globe_normal;
#endif
#ifdef TILE_CLIP
MLN_LOC(3) in highp vec4 v_tile_clip;
#endif

void main() {"
        ),
        CLIP_FILL_TO_TILE,
        mln_gfx::glsl_section!(
            r"    highp vec4 color;
#if defined(HAS_UNIFORM_u_color)
    color = props.color;
#else
    color = v_color;
#endif

    lowp float opacity;
#if defined(HAS_UNIFORM_u_opacity)
    opacity = props.opacity;
#else
    opacity = v_opacity;
#endif

#ifdef PROJECTION_GLOBE
    highp float ndotl = mln_globe_ndotl(v_globe_normal);
#else
    highp float ndotl = paintParams.light_ambient.w;
#endif
    fragColor = mln_fog(mln_light(color * opacity, ndotl, props.lighting_mix), gl_FragCoord.w);
}
"
        ),
    ],
};

pub(crate) const FILL_ES: GlslEsSource = FILL.es(&FILL_DECLARATIONS);

pub(crate) const FILL_OUTLINE: GlslSource = GlslSource {
    vertex: &[
        ROUND_CORNER,
        mln_gfx::glsl_section!(
            r"

#if !defined(HAS_UNIFORM_u_outline_color)
MLN_LOC(0) flat out highp vec4 v_color;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(1) flat out lowp float v_opacity;
#endif

MLN_LOC(2) out highp vec2 v_pos;
#ifdef PROJECTION_GLOBE
MLN_LOC(3) out highp vec3 v_globe_normal;
#endif
#ifdef TILE_CLIP
MLN_LOC(4) out highp vec4 v_tile_clip;
#endif

void main() {
#if !defined(HAS_UNIFORM_u_outline_color)
    v_color = row_color(uint(a_feature), MLN_drawableVector_row_layout, 8u, MLN_drawableVector_outline_color_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    v_opacity = row_number(uint(a_feature), MLN_drawableVector_row_layout, 12u, MLN_drawableVector_opacity_t);
#endif

    highp vec2 rounded_pos;
#ifndef ROUNDED_CORNERS
    rounded_pos = vec2(a_pos);
#else
    rounded_pos = round_corner(vec2(a_pos), vec4(a_arc), MLN_drawableVector_corner_distance);
#endif
    gl_Position = projectTile(rounded_pos, rounded_pos);
#ifdef PROJECTION_GLOBE
    v_globe_normal = globeSurfaceNormal(rounded_pos, rounded_pos);
#endif
#ifdef TILE_CLIP
    highp vec2 tile_t = MLN_PROJECTION_translate;
    v_tile_clip = vec4(rounded_pos.x + tile_t.x, (8192.0 - rounded_pos.x) - tile_t.x, rounded_pos.y + tile_t.y, (8192.0 - rounded_pos.y) - tile_t.y);
#endif

#ifdef MLN_GL
    v_pos = (gl_Position.xy / gl_Position.w + 1.0) / 2.0 * paintParams.world_size;
#else
    // From the top left, as gl_FragCoord is.
    v_pos = (vec2(1.0, -1.0) * gl_Position.xy / gl_Position.w + 1.0) / 2.0 * paintParams.world_size;
#endif
}
"
        ),
    ],
    fragment: &[
        mln_gfx::glsl_section!(
            r"

#if !defined(HAS_UNIFORM_u_outline_color)
MLN_LOC(0) flat in highp vec4 v_color;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(1) flat in lowp float v_opacity;
#endif

MLN_LOC(2) in highp vec2 v_pos;
#ifdef PROJECTION_GLOBE
MLN_LOC(3) in highp vec3 v_globe_normal;
#endif
#ifdef TILE_CLIP
MLN_LOC(4) in highp vec4 v_tile_clip;
#endif

void main() {"
        ),
        CLIP_FILL_TO_TILE,
        mln_gfx::glsl_section!(
            r"    highp vec4 color;
#if defined(HAS_UNIFORM_u_outline_color)
    color = props.outline_color;
#else
    color = v_color;
#endif

    lowp float opacity;
#if defined(HAS_UNIFORM_u_opacity)
    opacity = props.opacity;
#else
    opacity = v_opacity;
#endif

    float dist = length(v_pos - gl_FragCoord.xy);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
#ifdef PROJECTION_GLOBE
    highp float ndotl = mln_globe_ndotl(v_globe_normal);
#else
    highp float ndotl = paintParams.light_ambient.w;
#endif
    fragColor = mln_fog(mln_light(color * (alpha * opacity), ndotl, props.lighting_mix), gl_FragCoord.w);
}
"
        ),
    ],
};

pub(crate) const FILL_OUTLINE_ES: GlslEsSource = FILL_OUTLINE.es(&FILL_DECLARATIONS);

pub(crate) const FILL_PATTERN: GlslSource = fill_pattern_shader!(
    kind: fill,
    vertex_outline: "",
    fragment_alpha: "",
    alpha_mul: "",
);

pub(crate) const FILL_PATTERN_ES: GlslEsSource = FILL_PATTERN.es(&FILL_PATTERN_DECLARATIONS);

pub(crate) const FILL_OUTLINE_PATTERN: GlslSource = fill_pattern_shader!(
    kind: outline,
    vertex_outline: r"#ifdef MLN_GL
    v_pos = (gl_Position.xy / gl_Position.w + 1.0) / 2.0 * paintParams.world_size;
#else
    // From the top left, as gl_FragCoord is.
    v_pos = (vec2(1.0, -1.0) * gl_Position.xy / gl_Position.w + 1.0) / 2.0 * paintParams.world_size;
#endif
",
    fragment_alpha: r"
    float dist = length(v_pos - gl_FragCoord.xy);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
",
    alpha_mul: " * alpha",
);

pub(crate) const FILL_OUTLINE_PATTERN_ES: GlslEsSource = FILL_OUTLINE_PATTERN.es(&FILL_PATTERN_DECLARATIONS);

/// `outline_corner`, the corner of an instanced outline's quad, in OpenGL's
/// clip space.
const OUTLINE_CORNER: GlslSection = mln_gfx::glsl_section!(
    r"
// The width of the outline in pixels.
const float LINE_WIDTH = 2.0;

// A corner of the quad that draws the segment from `start` to `end`, of clip
// space (with tile coordinates `start_tile` and `end_tile`), as a wide line
// covers it: LINE_WIDTH pixels across its minor axis (vertically when it runs
// more across the screen than up it), from one end to the other, with the
// attributes of its end as a wide line's fragments get them: `pos`, the end in
// pixels from the bottom left, and `t`, how far along the segment that is,
// from 0 at its start to 1 at its end.
vec4 outline_corner(
    highp vec2 start_tile,
    highp vec2 end_tile,
    highp vec4 start,
    highp vec4 end,
    vec2 corner,
    out highp vec2 pos,
    out highp float t
#ifdef TILE_CLIP
    , out highp vec4 tile_clip
#endif
) {
    pos = vec2(0.0);
    t = 0.0;
#ifdef TILE_CLIP
    tile_clip = vec4(0.0);
#endif
    // The part of the segment in front of the camera, which the GPU clips
    // further: its ends have to be on screen to widen it.
    highp float near_w = max(start.w, end.w) * 1e-4;
    if (start.w <= near_w && end.w <= near_w) {
        return vec4(0.0);
    }
    highp vec4 a = start;
    highp vec4 b = end;
    highp float ta = 0.0;
    highp float tb = 1.0;
    if (a.w < near_w) {
        ta = (a.w - near_w) / (a.w - b.w);
        a = mix(start, end, ta);
    }
    if (b.w < near_w) {
        tb = (start.w - near_w) / (start.w - b.w);
        b = mix(start, end, tb);
    }

    highp vec2 world = paintParams.world_size;
    highp vec2 sa = (a.xy / a.w + 1.0) / 2.0 * world;
    highp vec2 sb = (b.xy / b.w + 1.0) / 2.0 * world;
    highp vec2 d = sb - sa;
    if (d == vec2(0.0)) {
        return vec4(0.0);
    }
    highp vec2 across = abs(d.x) >= abs(d.y) ? vec2(0.0, 1.0) : vec2(1.0, 0.0);
    highp vec2 offset = across * (corner.y - 0.5) * LINE_WIDTH;

    bool at_end = corner.x != 0.0;
    highp vec4 clip = at_end ? b : a;
    pos = at_end ? sb : sa;
    t = at_end ? tb : ta;
    highp vec2 rhs = offset * 2.0 / world * clip.w;
    highp vec4 out_pos = clip + vec4(rhs, 0.0, 0.0);
#ifdef TILE_CLIP
    highp vec2 ndc_corner = out_pos.xy / clip.w;
    highp mat4 m = MLN_PROJECTION_matrix;
    highp vec2 j0 = m[0].xy - ndc_corner * m[0].w;
    highp vec2 j1 = m[1].xy - ndc_corner * m[1].w;
    highp float det = j0.x * j1.y - j0.y * j1.x;
    highp vec2 d_tile = abs(det) > 1e-20
        ? vec2(j1.y * rhs.x - j1.x * rhs.y, -j0.y * rhs.x + j0.x * rhs.y) / det
        : vec2(0.0);
    highp vec2 base = mix(start_tile, end_tile, t);
    highp vec2 pos_corner = base + d_tile;
    highp float projected_w = m[0].w * pos_corner.x + m[1].w * pos_corner.y + m[3].w;
    highp float w_ratio = projected_w > 1e-6 ? clip.w / projected_w : 1.0;
    highp vec2 delta = d_tile + MLN_PROJECTION_translate;
    tile_clip = vec4(
        base.x + delta.x,
        (8192.0 - base.x) - delta.x,
        base.y + delta.y,
        (8192.0 - base.y) - delta.y
    ) * w_ratio;
#endif
    return out_pos;
}
"
);

pub(crate) const FILL_OUTLINE_INSTANCED: GlslSource = GlslSource {
    vertex: &[
        mln_gfx::glsl_section!(
            r"

#if !defined(HAS_UNIFORM_u_outline_color)
MLN_LOC(0) flat out highp vec4 v_color;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(1) flat out lowp float v_opacity;
#endif

MLN_LOC(2) out highp vec2 v_pos;
#ifdef PROJECTION_GLOBE
MLN_LOC(3) out highp vec3 v_globe_normal;
#endif
#ifdef TILE_CLIP
MLN_LOC(4) out highp vec4 v_tile_clip;
#endif
"
        ),
        OUTLINE_CORNER,
        ROUND_CORNER,
        mln_gfx::glsl_section!(
            r"
void main() {
    highp vec2 start;
#ifndef ROUNDED_CORNERS
    start = vec2(a_outline_pos);
#else
    start = round_corner(vec2(a_outline_pos), vec4(a_outline_pos_arc), MLN_drawableVector_corner_distance);
#endif
    highp vec2 end;
#ifndef ROUNDED_CORNERS
    end = vec2(a_outline_end);
#else
    end = round_corner(vec2(a_outline_end), vec4(a_outline_end_arc), MLN_drawableVector_corner_distance);
#endif
    if (start == end) {
        gl_Position = vec4(0.0);
        return;
    }

#if !defined(HAS_UNIFORM_u_outline_color)
    v_color = row_color(uint(a_feature), MLN_drawableVector_row_layout, 8u, MLN_drawableVector_outline_color_t);
#endif

#if !defined(HAS_UNIFORM_u_opacity)
    v_opacity = row_number(uint(a_feature), MLN_drawableVector_row_layout, 12u, MLN_drawableVector_opacity_t);
#endif

    highp vec2 pos;
    highp float t;
#ifdef TILE_CLIP
    gl_Position = outline_corner(start, end, projectTile(start, start), projectTile(end, end), vec2(a_pos), pos, t, v_tile_clip);
#else
    gl_Position = outline_corner(start, end, projectTile(start, start), projectTile(end, end), vec2(a_pos), pos, t);
#endif
#ifdef PROJECTION_GLOBE
    highp vec2 globe_pos = mix(start, end, t);
    v_globe_normal = globeSurfaceNormal(globe_pos, globe_pos);
#endif

#ifdef MLN_GL
    v_pos = pos;
#else
    // From the top left, as gl_FragCoord is.
    v_pos = vec2(pos.x, paintParams.world_size.y - pos.y);
#endif
}
"
        ),
    ],
    fragment: FILL_OUTLINE.fragment,
};

pub(crate) const FILL_OUTLINE_INSTANCED_ES: GlslEsSource = FILL_OUTLINE_INSTANCED.es(&FILL_DECLARATIONS);

pub(crate) const FILL_OUTLINE_PATTERN_INSTANCED: GlslSource = GlslSource {
    vertex: &[
        GLSL_PATTERN_POS,
        mln_gfx::glsl_section!(concat!("\n", pattern_varyings!("out", outline))),
        OUTLINE_CORNER,
        ROUND_CORNER,
        mln_gfx::glsl_section!(
            r"
void main() {
    highp vec2 start;
#ifndef ROUNDED_CORNERS
    start = vec2(a_outline_pos);
#else
    start = round_corner(vec2(a_outline_pos), vec4(a_outline_pos_arc), MLN_drawableVector_corner_distance);
#endif
    highp vec2 end;
#ifndef ROUNDED_CORNERS
    end = vec2(a_outline_end);
#else
    end = round_corner(vec2(a_outline_end), vec4(a_outline_end_arc), MLN_drawableVector_corner_distance);
#endif
    if (start == end) {
        gl_Position = vec4(0.0);
        return;
    }
"
        ),
        PATTERN_VERTEX_SETUP,
        mln_gfx::glsl_section!(
            r"
    highp vec2 pos;
    highp float t;
#ifdef TILE_CLIP
    gl_Position = outline_corner(start, end, projectTile(start, start), projectTile(end, end), vec2(a_pos), pos, t, v_tile_clip);
#else
    gl_Position = outline_corner(start, end, projectTile(start, start), projectTile(end, end), vec2(a_pos), pos, t);
#endif

    vec2 position = mix(start, end, t);
#ifdef PROJECTION_GLOBE
    v_globe_normal = globeSurfaceNormal(position, position);
#endif
    v_pos_a = get_pattern_pos(MLN_drawableVector_pixel_coord_upper, MLN_drawableVector_pixel_coord_lower, props.from_scale * display_size_a, MLN_drawableVector_tile_ratio, position);
    v_pos_b = get_pattern_pos(MLN_drawableVector_pixel_coord_upper, MLN_drawableVector_pixel_coord_lower, props.to_scale * display_size_b, MLN_drawableVector_tile_ratio, position);
#ifdef MLN_GL
    v_pos = pos;
#else
    // From the top left, as gl_FragCoord is.
    v_pos = vec2(pos.x, paintParams.world_size.y - pos.y);
#endif
}
"
        ),
    ],
    fragment: FILL_OUTLINE_PATTERN.fragment,
};

pub(crate) const FILL_OUTLINE_PATTERN_INSTANCED_ES: GlslEsSource =
    FILL_OUTLINE_PATTERN_INSTANCED.es(&FILL_PATTERN_DECLARATIONS);

/// The outlines of the instanced outlines as quads without vertex
/// inputs. A vertex reads its segment's ends and paint values from storage
/// buffers, by its index. (Vulkan only. GL ES vertex stages read no
/// storage buffers.)
pub(crate) const FILL_OUTLINE_PULLED: GlslSource = GlslSource {
    vertex: &[
        mln_gfx::glsl_section!(
            r"

#if !defined(HAS_UNIFORM_u_outline_color)
MLN_LOC(0) flat out vec4 v_color;
#endif

#if !defined(HAS_UNIFORM_u_opacity)
MLN_LOC(1) flat out float v_opacity;
#endif

MLN_LOC(2) out vec2 v_pos;
#ifdef PROJECTION_GLOBE
MLN_LOC(3) out highp vec3 v_globe_normal;
#endif
#ifdef TILE_CLIP
MLN_LOC(4) out highp vec4 v_tile_clip;
#endif

vec2 tile_position(const uint word) {
    return vec2(int(word << 16u) >> 16, int(word) >> 16);
}
"
        ),
        OUTLINE_CORNER,
        mln_gfx::glsl_section!(
            r"
void main() {
    // Four vertices a segment, in the order of the instanced quad's corners. The draw's
    // first segment is its instance index (`RenderStaticData::pulled_quads_segments`).
    const uint segment = uint(gl_InstanceIndex) + uint(gl_VertexIndex) / 4u;
    const FillOutlineDrawableUBO drawable = MLN_ELEM(drawableVector);
    const uint vertex_at = segment << (drawable.row_layout >> 31u);
    const uint start_word = outlineVertices.words[vertex_at];
    const uint end_word = outlineEnds.words[segment];
    if (start_word == end_word) {
        gl_Position = vec4(0.0);
        return;
    }

    const uint quad_corner = uint(gl_VertexIndex) % 4u;

#ifndef HAS_UNIFORM_u_outline_color
    v_color = row_color(outlineVertices.words[vertex_at + 1u], drawable.row_layout, 8u, drawable.outline_color_t);
#endif
#ifndef HAS_UNIFORM_u_opacity
    v_opacity = row_number(outlineVertices.words[vertex_at + 1u], drawable.row_layout, 12u, drawable.opacity_t);
#endif

    // The fill's vertices and the ends of the outline segments that start at
    // them, a word each: x and y in its halves.
    const vec2 start = tile_position(start_word);
    const vec2 end = tile_position(end_word);
    const vec2 corner = vec2(float(quad_corner >> 1u), float(quad_corner & 1u));
    vec2 pos;
    float t;
#ifdef TILE_CLIP
    gl_Position = outline_corner(start, end, projectTile(start, start), projectTile(end, end), corner, pos, t, v_tile_clip);
#else
    gl_Position = outline_corner(start, end, projectTile(start, start), projectTile(end, end), corner, pos, t);
#endif
#ifdef PROJECTION_GLOBE
    highp vec2 globe_pos = mix(start, end, t);
    v_globe_normal = globeSurfaceNormal(globe_pos, globe_pos);
#endif

    // From the top left, as gl_FragCoord is.
    v_pos = vec2(pos.x, paintParams.world_size.y - pos.y);
}
"
        ),
    ],
    fragment: FILL_OUTLINE.fragment,
};
