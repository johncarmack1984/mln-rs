//! The GLSL (for Vulkan, OpenGL, and OpenGL ES) of the symbols'
//! programs.

use mln_engine::draw::ground::glsl::GROUND_VISIBILITY;
use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSection, GlslSource};

const SYMBOL_DECLARATIONS: GlslEsDeclarations =
    GlslEsDeclarations { highp_samplers: &["ground_depth", "feature_rows"], ..GlslEsDeclarations::DEFAULT };

/// `unpack_opacity`, a symbol's fade opacity from its packed attribute.
const UNPACK_OPACITY: GlslSection = mln_gfx::glsl_section!(
    r"
vec2 unpack_opacity(const float packedOpacity) {
    int intOpacity = int(packedOpacity) / 2;
    return vec2(float(intOpacity) / 127.0, mod(packedOpacity, 2.0));
}
"
);

/// Shared varying declarations for `SYMBOL_SDF` and `SYMBOL_TEXT_AND_ICON`.
macro_rules! symbol_sdf_varyings {
    ($dir:literal $(, $extra:expr)?) => {
        concat!(
            "MLN_LOC(0) ", $dir, " highp vec2 v_tex;\n",
            "MLN_LOC(11) flat ", $dir, " highp vec2 v_anchor;\n",
            "// The fade opacity, times the opacity when it's per vertex.\n",
            "MLN_LOC(1) ", $dir, " float v_fade_opacity;\n",
            "// A glyph's edge's gamma, scaled by clip w, and the inner edge of its halo:\n",
            "// the same over a quad but for the clip w, which interpolates linearly.\n",
            "MLN_LOC(2) ", $dir, " float v_gamma_scaled;\n",
            "MLN_LOC(3) ", $dir, " float v_halo_edge;\n",
            "// Bit 0: halo pass (first instance when drawing halos); bit 1: text symbol.\n",
            "MLN_LOC(7) flat ", $dir, " lowp uint v_flags;\n",
            "#if !defined(HAS_UNIFORM_u_fill_color)\n",
            "MLN_LOC(4) ", $dir, " highp vec4 v_fill_color;\n",
            "#endif\n",
            "#if !defined(HAS_UNIFORM_u_halo_color)\n",
            "MLN_LOC(5) ", $dir, " highp vec4 v_halo_color;\n",
            "#endif\n",
            "// The texture coordinate is relative to the quad's atlas origin, which\n",
            "// atlas_pos adds back.\n",
            "MLN_LOC(9) flat ", $dir, " highp vec2 v_tex_origin;\n",
            $($extra,)?
        )
    };
}

const VERTEX_MAIN_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"
void main() {
    vec4 data = vec4(a_data);
    vec2 a_tex = data.xy;
    vec2 a_size = data.zw;
    float a_size_min = floor(a_size[0] * 0.5);
"
);

const VERTEX_MAIN_BODY: GlslSection = mln_gfx::glsl_section!(
    r"
    vec2 raw_fade_opacity = unpack_opacity(a_fade_opacity);
    float fade_change = raw_fade_opacity[1] > 0.5 ? paintParams.symbol_fade_change : -paintParams.symbol_fade_change;
    float base_fade = clamp(raw_fade_opacity[0] + fade_change, 0.0, 1.0);
    lowp float opacity = 1.0;
    bool invisible;
#if defined(HAS_UNIFORM_u_opacity)
    invisible = base_fade == 0.0 || a_projected_pos.x < -1e30;
#else
    opacity = row_number(uint(a_feature), MLN_drawableVector_row_layout, 12u, MLN_drawableVector_opacity_t);
    invisible = base_fade == 0.0 || opacity == 0.0 || a_projected_pos.x < -1e30;
#endif
    // A quad that draws nothing goes to one point off screen, so it's never
    // rasterized. All four vertices of a quad share its fade and opacity.
    if (invisible) {
        gl_Position = vec4(-2.0, -2.0, -2.0, 1.0);
        return;
    }

    vec4 pos_offset = vec4(a_pos_offset);
    vec2 a_pos = pos_offset.xy;
    vec2 translation = MLN_drawableVector_translation;
    int pitch_with_map = MLN_drawableVector_pitch_with_map;
    vec2 translated_a_pos = a_pos + translation;
#ifdef PROJECTION_GLOBE
    highp vec3 sphere_offset = projectToSphere(translated_a_pos + MLN_PROJECTION_translate, vec2(0.0));
    vec4 projectedPoint = interpolateProjection(translated_a_pos, sphere_offset, a_height_offset);
#else
    vec4 projectedPoint = projectTileWithElevation(translated_a_pos, a_height_offset);
#endif
    if (pitch_with_map == 0) {
        // A screen-aligned label puts its clip Z at 0 and W at 1 after dividing
        // by the anchor's W, bypassing GPU near/far clipping. Drop anchors at
        // or behind the camera (negative W would invert them into the sky), and
        // anchors past the horizon: on the globe, sea-level anchors past the
        // horizon plane (raised labels are left to placement's line-of-sight
        // test); on a flat map, anchors past the far plane once the horizon is
        // in view.
#ifdef PROJECTION_GLOBE
        bool past_horizon = a_height_offset <= 0.0 && projectedPoint.z > projectedPoint.w;
#else
        bool past_horizon = paintParams.shows_horizon != 0 && projectedPoint.z > projectedPoint.w;
#endif
        if (projectedPoint.w <= 0.0 || past_horizon) {
            gl_Position = vec4(-2.0, -2.0, -2.0, 1.0);
            return;
        }
    }

    // How much of the symbol the ground in front of its anchor leaves.
#ifdef TERRAIN
    highp float ground_visible = ground_visibility(
        projectedPoint,
        paintParams.world_size.y / paintParams.pixel_ratio);
    float fade_opacity = min(ground_visible, base_fade);
    if (fade_opacity == 0.0) {
        gl_Position = vec4(-2.0, -2.0, -2.0, 1.0);
        return;
    }
#else
    float fade_opacity = base_fade;
#endif
    float final_opacity;
#if defined(HAS_UNIFORM_u_opacity)
    final_opacity = fade_opacity;
#else
    final_opacity = fade_opacity * opacity;
#endif

    vec2 a_offset = pos_offset.zw;
    highp float segment_angle = -a_projected_pos[2];


    float size;
    if (MLN_drawableVector_size_stops == 2) {
        size = mix(a_size_min, a_size.y, MLN_drawableVector_size_t) / 128.0;
    } else if (MLN_drawableVector_size_stops == 1) {
        size = a_size_min / 128.0;
    } else {
        size = MLN_drawableVector_size;
    }
    highp float camera_to_anchor_distance = projectedPoint.w;
    // Fog and lighting are constant across a glyph or icon. The anchor's
    // sphere offset also gives its normal, before elevation and projection.
    highp float ndotl = paintParams.light_ambient.w;
#ifdef PROJECTION_GLOBE
    highp vec3 normal = normalize(MLN_PROJECTION_anchor.xyz + sphere_offset);
    ndotl = mix(ndotl, max(dot(normal, paintParams.light_globe_dir.xyz), 0.0), paintParams.light_globe_dir.w);
#endif
    v_anchor = vec2(1.0 / camera_to_anchor_distance, ndotl);
    // If the label is pitched with the map, layout is done in pitched space,
    // which makes labels in the distance smaller relative to viewport space.
    // We counteract part of that effect by multiplying by the perspective ratio.
    // If the label isn't pitched with the map, we do layout in viewport space,
    // which makes labels in the distance larger relative to the features around
    // them. We counteract part of that effect by dividing by the perspective ratio.
    highp float distance_ratio = pitch_with_map != 0 ?
        camera_to_anchor_distance / paintParams.camera_to_center_distance :
        paintParams.camera_to_center_distance / camera_to_anchor_distance;
    highp float perspective_ratio = clamp(
            0.5 + 0.5 * distance_ratio,
            0.0, // Prevents oversized near-field symbols in pitched/overzoomed tiles
            4.0);

    if (MLN_drawableVector_is_offset == 0) {
        size *= perspective_ratio;
    }

    int is_text_prop = MLN_drawableVector_is_text_prop;
    float fontScale = is_text_prop != 0 ? size / 24.0 : size;

    highp float symbol_rotation = 0.0;
    if (MLN_drawableVector_rotate_symbol != 0) {
        // Point labels with 'rotation-alignment: map' are horizontal with respect to tile units
        // To figure out that angle in projected space, we draw a short horizontal line in tile
        // space, project it, and measure its angle in projected space.
        vec4 offsetProjectedPoint = projectTileWithElevation(translated_a_pos + vec2(1.0, 0.0), a_height_offset);

        vec2 a = projectedPoint.xy / projectedPoint.w;
        vec2 b = offsetProjectedPoint.xy / offsetProjectedPoint.w;
        symbol_rotation = atan((b.y - a.y) / paintParams.aspect_ratio, b.x - a.x);
    }

    highp float angle_sin = sin(segment_angle + symbol_rotation);
    highp float angle_cos = cos(segment_angle + symbol_rotation);
    mat2 rotation_matrix = mat2(angle_cos, -1.0 * angle_sin, angle_sin, angle_cos);

    vec2 projected_pos_xy = a_projected_pos.xy;
    int is_along_line = MLN_drawableVector_is_along_line;
    vec4 projected_pos;
    vec2 variable_shift = vec2(0.0);
    if (is_along_line != 0 || MLN_drawableVector_is_variable_anchor == 1) {
        // A glyph along a line stands at its own height, which the label's
        // layout gives it; a label at a variable anchor at its anchor's.
        float height = is_along_line != 0 ? a_projected_pos.w : a_height_offset;
        projected_pos = vec4(projected_pos_xy, height, 1.0);
    } else if (MLN_drawableVector_is_variable_anchor == 2) {
        projected_pos = MLN_drawableVector_label_plane_matrix * projectedPoint;
        float variable_scale = MLN_drawableVector_is_offset != 0 ? fontScale * perspective_ratio : fontScale;
        variable_shift = projected_pos_xy * variable_scale;
    } else if (pitch_with_map != 0) {
        projected_pos = MLN_drawableVector_label_plane_matrix * vec4(projected_pos_xy + translation, a_height_offset, 1.0);
    } else if (projected_pos_xy == a_pos) {
        projected_pos = MLN_drawableVector_label_plane_matrix * projectedPoint;
    } else {
        projected_pos = MLN_drawableVector_label_plane_matrix * projectTileWithElevation(projected_pos_xy + translation, a_height_offset);
    }
    float z = float(pitch_with_map) * projected_pos.z / projected_pos.w;

    float projectionScaling = 1.0;
#ifdef PROJECTION_GLOBE
    if (pitch_with_map != 0) {
        float anchor_pos_tile_y = (MLN_drawableVector_coord_matrix * vec4(projected_pos.xy / projected_pos.w, z, 1.0)).y;
        projectionScaling = mix(projectionScaling, 1.0 / circumferenceRatioAtTileY(anchor_pos_tile_y) * MLN_drawableVector_pitched_scale, MLN_PROJECTION_projection_transition);
    }
#endif
"
);

const VERTEX_POST_OFFSET: GlslSection = mln_gfx::glsl_section!(
    r"
    // Write `gl_Position` once: Intel HD 4000/4600 ANGLE drivers miscompile
    // multiple assignments to `gl_Position`.
    vec4 pos = MLN_drawableVector_coord_matrix * vec4(projected_pos.xy / projected_pos.w + variable_shift + rotation_matrix * posOffset * projectionScaling, z, 1.0);
    if (pitch_with_map != 0) {
        pos = projectTileWithElevation(pos.xy, pos.z);
    }
    pos = applyLayerDepth(pos);
    gl_Position = pos;

    vec2 tex_origin = vec2(a_tex_origin);
"
);

const SYMBOL_SDF_INSTANCE: GlslSection = mln_gfx::glsl_section!(
    r"#ifdef MLN_GL
    uint instance = uint(gl_InstanceID);
#else
    uint instance = uint(gl_InstanceIndex);
#endif
    bool is_halo = MLN_drawableVector_draws_halo != 0 && instance == 0u;
"
);

/// Leave one bilinear footprint beyond the visible edge. For pitched
/// labels the far plane bounds clip w across the entire quad.
const SYMBOL_SDF_OFFSET: GlslSection = mln_gfx::glsl_section!(
    r"
    lowp float halo_width;
#if defined(HAS_UNIFORM_u_halo_width)
    halo_width = is_text_prop != 0 ? props.text_halo_width : props.icon_halo_width;
#else
    halo_width = row_number(uint(a_feature), MLN_drawableVector_row_layout, 16u, MLN_drawableVector_halo_width_t);
#endif
    lowp float halo_blur;
#if defined(HAS_UNIFORM_u_halo_blur)
    halo_blur = is_text_prop != 0 ? props.text_halo_blur : props.icon_halo_blur;
#else
    halo_blur = row_number(uint(a_feature), MLN_drawableVector_row_layout, 20u, MLN_drawableVector_halo_blur_t);
#endif
    vec4 offset = vec4(a_pixeloffset);
    bool outline = is_text_prop != 0 && offset.w != 0.0;
    float EDGE_GAMMA = (outline ? 0.0798 : 0.105) / paintParams.pixel_ratio;
    vec2 posOffset = a_offset / 32.0 * fontScale;
    if (outline) {
        float max_gamma = pitch_with_map != 0 ? paintParams.far_z / MLN_drawableVector_gamma_scale : 1.0;
        float extent = (is_halo ? halo_width : 0.0) + max_gamma * (EDGE_GAMMA * SDF_PX + (is_halo ? 1.19 * halo_blur : 0.0));
        float inset = max(0.0, 5.25 - extent / max(fontScale, 0.001)) * (4.0 / 3.0);
        posOffset += offset.xy * (fontScale * inset / 2048.0);
        a_tex += offset.zw * inset;
    } else if (is_text_prop == 0) {
        posOffset += offset.xy;
    }
"
);

/// Shared SDF vertex tail (`v_gamma_scaled`, `v_halo_edge`, `v_is_halo`, colors).
const SYMBOL_SDF_VERTEX_TAIL: GlslSection = mln_gfx::glsl_section!(
    r"
    v_flags = (is_halo ? 1u : 0u) | (is_text_prop != 0 ? 2u : 0u);
    float haloBlurGamma = is_halo ? halo_blur * 1.19 / SDF_PX : 0.0;
    v_gamma_scaled = (haloBlurGamma + EDGE_GAMMA) / (sdf_scale * MLN_drawableVector_gamma_scale) * pos.w;
    v_halo_edge = (6.0 - halo_width / sdf_scale) / SDF_PX;

#if !defined(HAS_UNIFORM_u_fill_color)
    v_fill_color = row_color(uint(a_feature), MLN_drawableVector_row_layout, 4u, MLN_drawableVector_fill_color_t);
#endif
#if !defined(HAS_UNIFORM_u_halo_color)
    v_halo_color = row_color(uint(a_feature), MLN_drawableVector_row_layout, 8u, MLN_drawableVector_halo_color_t);
#endif
"
);

const SDF_FRAGMENT_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"
void main() {
    bool is_halo = (v_flags & 1u) != 0u;
    bool is_text = (v_flags & 2u) != 0u;

    highp vec4 fill_color;
#if defined(HAS_UNIFORM_u_fill_color)
    fill_color = is_text ? props.text_fill_color : props.icon_fill_color;
#else
    fill_color = v_fill_color;
#endif
    highp vec4 halo_color;
#if defined(HAS_UNIFORM_u_halo_color)
    halo_color = is_text ? props.text_halo_color : props.icon_halo_color;
#else
    halo_color = v_halo_color;
#endif
    lowp float opacity;
#if defined(HAS_UNIFORM_u_opacity)
    opacity = (is_text ? props.text_opacity : props.icon_opacity) * v_fade_opacity;
#else
    opacity = v_fade_opacity;
#endif

    highp vec2 uv = atlas_pos(v_tex_origin, v_tex);
"
);

const SDF_FRAGMENT_MID: GlslSection = mln_gfx::glsl_section!(
    r"
    float gammaScaled = v_gamma_scaled;
    lowp vec4 color = is_halo ? halo_color : fill_color;
    // A halo's inner edge sits a gamma outside the fill's.
    lowp float fillInnerEdge = (256.0 - 64.0) / 256.0;
    lowp float innerEdge = is_halo ? fillInnerEdge + gammaScaled : fillInnerEdge;
"
);

const SDF_FRAGMENT_TAIL: GlslSection = mln_gfx::glsl_section!(
    r"
    highp float alpha = smoothstep(innerEdge - gammaScaled, innerEdge + gammaScaled, dist);
    if (is_halo) {
        // When drawing halos, if the fill is translucent we want
        // the inside of the halo to be translucent as well
        alpha = min(smoothstep(v_halo_edge - gammaScaled, v_halo_edge + gammaScaled, dist), 1.0 - alpha);
    }

    fragColor = mln_fog(mln_light(color * (alpha * opacity), v_anchor.y, props.lighting_mix), v_anchor.x);
}
"
);

const LINEAR_PAINT: GlslSection = mln_gfx::glsl_section!(
    r"highp vec4 linear_paint(highp vec4 color) {
    highp vec3 fg = vec4(color).rgb / max(float(color.a), 0.000001);
    highp vec3 fgLinear = mix(fg / 12.92, pow(max((fg + 0.055) / 1.055, vec3(0.0)), vec3(2.4)), greaterThan(fg, vec3(0.04045)));
    return vec4(fgLinear * float(color.a), float(color.a));
}
"
);

/// Shared vertex stage sections for all three symbol programs.
macro_rules! symbol_vertex {
    (
        decls: [$($decl:expr),+ $(,)?],
        early_cull: [$($cull:expr),* $(,)?],
        pos_offset: [$($pos_offset:expr),+ $(,)?],
        texsize: $texsize:expr,
        tail: [$($tail:expr),* $(,)?],
    ) => {
        &[
            UNPACK_OPACITY,
            GROUND_VISIBILITY,
            mln_gfx::glsl_section!("\n"),
            $($decl,)+
            VERTEX_MAIN_HEAD,
            $($cull,)*
            VERTEX_MAIN_BODY,
            $($pos_offset,)+
            VERTEX_POST_OFFSET,
            mln_gfx::glsl_section!(concat!(
                "    vec2 texsize = ",
                $texsize,
                ";\n    v_tex = (a_tex - tex_origin) / texsize;\n    v_tex_origin = tex_origin / texsize;\n    v_fade_opacity = final_opacity;\n"
            )),
            $($tail,)*
            mln_gfx::glsl_section!("}\n"),
        ]
    };
}

pub(crate) const SYMBOL_ICON: GlslSource = GlslSource {
    vertex: symbol_vertex! {
        decls: [mln_gfx::glsl_section!(
            r"
MLN_LOC(0) out highp vec2 v_tex;
MLN_LOC(11) flat out highp vec2 v_anchor;
// The fade opacity, times the opacity when it's per vertex.
MLN_LOC(1) out float v_fade_opacity;
// The texture coordinate is relative to the quad's atlas origin, which
// atlas_pos adds back.
MLN_LOC(2) flat out highp vec2 v_tex_origin;
"
        )],
        early_cull: [],
        pos_offset: [mln_gfx::glsl_section!(
            "    vec2 posOffset = a_offset * max(vec4(a_pixeloffset).zw / 256.0, fontScale) / 32.0 + vec4(a_pixeloffset).xy / 16.0;\n"
        )],
        texsize: "MLN_drawableVector_texsize",
        tail: [],
    },
    fragment: &[mln_gfx::glsl_section!(
        r"

MLN_LOC(0) in highp vec2 v_tex;
MLN_LOC(11) flat in highp vec2 v_anchor;
MLN_LOC(1) in float v_fade_opacity;

// The texture coordinate is relative to the quad's atlas origin, which
// atlas_pos adds back.
MLN_LOC(2) flat in highp vec2 v_tex_origin;

void main() {
    lowp float opacity;
#if defined(HAS_UNIFORM_u_opacity)
    opacity = props.icon_opacity * v_fade_opacity;
#else
    opacity = v_fade_opacity; // fade_opacity is baked in for this case
#endif

    fragColor = mln_fog(mln_light(texture(u_texture, atlas_pos(v_tex_origin, v_tex)) * opacity, v_anchor.y, props.lighting_mix), v_anchor.x);
}
"
    )],
};

pub(crate) const SYMBOL_ICON_ES: GlslEsSource = SYMBOL_ICON.es(&SYMBOL_DECLARATIONS);

pub(crate) const SYMBOL_SDF: GlslSource = GlslSource {
    vertex: symbol_vertex! {
        decls: [mln_gfx::glsl_section!(concat!("#define SDF_PX 8.0\n", symbol_sdf_varyings!("out")))],
        early_cull: [SYMBOL_SDF_INSTANCE],
        pos_offset: [SYMBOL_SDF_OFFSET, mln_gfx::glsl_section!("    float sdf_scale = fontScale;\n")],
        texsize: "MLN_drawableVector_texsize",
        tail: [SYMBOL_SDF_VERTEX_TAIL],
    },
    fragment: &[
        mln_gfx::glsl_section!(concat!("\n", symbol_sdf_varyings!("in"))),
        SDF_FRAGMENT_HEAD,
        SDF_FRAGMENT_MID,
        mln_gfx::glsl_section!(
            r"    lowp vec4 texel = texture(u_texture, uv);
    lowp float dist = is_text ? texel.r : texel.a;"
        ),
        SDF_FRAGMENT_TAIL,
    ],
};

pub(crate) const SYMBOL_SDF_ES: GlslEsSource = SYMBOL_SDF.es(&SYMBOL_DECLARATIONS);

pub(crate) const SYMBOL_TEXT_AND_ICON: GlslSource = GlslSource {
    vertex: symbol_vertex! {
        decls: [
            LINEAR_PAINT,
            mln_gfx::glsl_section!(concat!(
                "#define SDF_PX 8.0\n",
                symbol_sdf_varyings!("out", r"MLN_LOC(10) flat out highp uint v_planes;
MLN_LOC(6) flat out highp float v_plane_step;
#ifndef HAS_UNIFORM_u_palette
MLN_LOC(13) flat out highp vec4 v_palette_1;
MLN_LOC(14) flat out highp vec4 v_palette_2;
MLN_LOC(8) flat out highp vec4 v_palette_3;
#endif
")
            )),
        ],
        early_cull: [
            SYMBOL_SDF_INSTANCE,
            mln_gfx::glsl_section!(
                r"    bool is_icon = a_size[0] - 2.0 * a_size_min == 0.0;
    uint color_planes = is_icon ? (uint(a_pixeloffset.x) | (uint(a_pixeloffset.y) << 15u)) : 0u;
    if (is_halo && color_planes != 0u) {
        gl_Position = vec4(-2.0, -2.0, -2.0, 1.0);
        return;
    }
"
            ),
        ],
        pos_offset: [
            SYMBOL_SDF_OFFSET,
            mln_gfx::glsl_section!("    float sdf_scale = is_icon && color_planes == 0u ? fontScale * offset.z / 256.0 : fontScale;\n"),
        ],
        texsize: "is_icon ? MLN_drawableVector_texsize_icon : MLN_drawableVector_texsize",
        tail: [
            SYMBOL_SDF_VERTEX_TAIL,
            mln_gfx::glsl_section!(
                r"    v_planes = color_planes;
    v_plane_step = is_icon ? offset.z / texsize.y : 0.0;
#ifndef HAS_UNIFORM_u_palette
    v_palette_1 = (is_icon && (MLN_drawableVector_palette_layout & 65536u) != 0u)
            ? linear_paint(row_color(uint(a_feature), MLN_drawableVector_palette_layout, 4u, MLN_drawableVector_palette_1_t)) : props.palette_1;
    v_palette_2 = (is_icon && (MLN_drawableVector_palette_layout & 131072u) != 0u)
            ? linear_paint(row_color(uint(a_feature), MLN_drawableVector_palette_layout, 8u, MLN_drawableVector_palette_2_t)) : props.palette_2;
    v_palette_3 = (is_icon && (MLN_drawableVector_palette_layout & 262144u) != 0u)
            ? linear_paint(row_color(uint(a_feature), MLN_drawableVector_palette_layout, 12u, MLN_drawableVector_palette_3_t)) : props.palette_3;
#endif
"
            ),
        ],
    },
    fragment: &[
        mln_gfx::glsl_section!("\n"),
        LINEAR_PAINT,
        mln_gfx::glsl_section!(symbol_sdf_varyings!(
            "in",
            r"MLN_LOC(10) flat in highp uint v_planes;
MLN_LOC(6) flat in highp float v_plane_step;
#ifndef HAS_UNIFORM_u_palette
MLN_LOC(13) flat in highp vec4 v_palette_1;
MLN_LOC(14) flat in highp vec4 v_palette_2;
MLN_LOC(8) flat in highp vec4 v_palette_3;
#endif
"
        )),
        SDF_FRAGMENT_HEAD,
        mln_gfx::glsl_section!(
            r"    if (v_planes != 0u) {
        highp vec4 texel = textureLod(u_texture_icon, uv, 0.0);
        highp vec4 shaded = v_planes == 2u ? vec4(fill_color) * texel.a : texel;
        if (v_planes > 2u || (v_planes == 2u && (texel.r + texel.g + texel.b) > 0.0)) {
            // Compose the glyph in linear light before fading it as a unit.
            highp vec4 tint = linear_paint(vec4(fill_color));
            highp vec4 result = vec4(0.0);
            highp vec4 gradient = vec4(0.0);
            highp vec2 coord = uv;
            highp uint planes = v_planes;
            for (;;) {
                highp uint kind = planes & 3u;
                highp vec4 src;
                if (kind == 2u) {
                    // Alpha includes foreground. Filtering and byte rounding
                    // can make the weights exceed the remaining opacity.
                    highp float sum = texel.r + texel.g + texel.b;
                    highp float coverage = min(texel.a, 1.0 - gradient.a);
#ifdef HAS_UNIFORM_u_palette
                    src = props.palette_1 * texel.r + props.palette_2 * texel.g + props.palette_3 * texel.b;
#else
                    src = v_palette_1 * texel.r + v_palette_2 * texel.g + v_palette_3 * texel.b;
#endif
                    src = src * min(1.0, coverage / max(sum, 0.000001)) + tint * max(0.0, coverage - sum);
                } else {
                    src = linear_paint(texel);
                }
                if (kind == 3u) {
                    gradient = src;
                } else {
                    src += gradient;
                    gradient = vec4(0.0);
                    result = src + result * (1.0 - src.a);
                }
                planes >>= 2u;
                if (planes == 0u) { break; }
                coord.y += v_plane_step;
                texel = textureLod(u_texture_icon, coord, 0.0);
            }
            highp vec3 c = result.rgb / max(result.a, 0.000001);
            highp vec3 rgb = mix(c * 12.92, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
            shaded = vec4(rgb * result.a, result.a);
        }
        shaded *= opacity;
        fragColor = mln_fog(mln_light(shaded, v_anchor.y, props.lighting_mix), v_anchor.x);
        return;
    }
"
        ),
        SDF_FRAGMENT_MID,
        mln_gfx::glsl_section!(
            "    lowp float dist = v_plane_step > 0.0 ? textureLod(u_texture_icon, uv, 0.0).a : textureLod(u_texture, uv, 0.0).r;"
        ),
        SDF_FRAGMENT_TAIL,
    ],
};

pub(crate) const SYMBOL_TEXT_AND_ICON_ES: GlslEsSource = SYMBOL_TEXT_AND_ICON.es(&SYMBOL_DECLARATIONS);
