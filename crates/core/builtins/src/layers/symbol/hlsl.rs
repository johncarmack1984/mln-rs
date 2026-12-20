use mln_engine::draw::ground::hlsl::GROUND_VISIBILITY;
use mln_gfx::shaders::source::HlslSource;

const UNPACK_OPACITY: &str = r"
float2 unpack_opacity(const float packedOpacity) {
    int intOpacity = int(packedOpacity) / 2;
    return float2(float(intOpacity) / 127.0, modulo(packedOpacity, 2.0));
}
";

/// Shared `Varyings` struct for `SYMBOL_SDF` and `SYMBOL_TEXT_AND_ICON`.
macro_rules! symbol_sdf_varyings {
    ($($extra:expr)?) => {
        concat!(
            r"
struct Varyings {
    float4 position : SV_Position;
    nointerpolation float anchor_inv_w : TEXCOORD11;
    float2 tex : TEXCOORD0;
    float fade_opacity : TEXCOORD1;
    float gamma_scaled : TEXCOORD2;
    float halo_edge : TEXCOORD3;
    nointerpolation int is_halo : TEXCOORD7;
#if !defined(HAS_UNIFORM_u_fill_color)
    float4 fill_color : TEXCOORD4;
#endif
#if !defined(HAS_UNIFORM_u_halo_color)
    float4 halo_color : TEXCOORD5;
#endif
    nointerpolation float2 tex_origin : TEXCOORD9;
",
            $($extra,)?
            r"};
"
        )
    };
}

/// Shared vertex stage for all three symbol programs.
macro_rules! symbol_vertex {
    (
        header: $header:expr,
        params: $params:expr,
        early_cull: $early_cull:expr,
        pos_offset: $pos_offset:expr,
        texsize: $texsize:expr,
        tail: $tail:expr,
    ) => {
        concat!(
            $header,
            r"
Varyings main(",
            $params,
            r") {
    Varyings output = (Varyings)0;
    float4 data = float4(input.a_data);
    float2 a_tex = data.xy;
    float2 a_size = data.zw;
    float a_size_min = floor(a_size[0] * 0.5);
",
            $early_cull,
            r"
    float4 pos_offset = float4(input.a_pos_offset);
    float2 translation = drawableVector[ubo_index].translation;

    // How much of the symbol the ground in front of its anchor leaves.
#ifdef TERRAIN
    float ground_visible = ground_visibility(
        projectTileWithElevation(pos_offset.xy + translation, input.a_height_offset),
        paintParams.world_size.y / paintParams.pixel_ratio);
#else
    float ground_visible = 1.0;
#endif
    float2 raw_fade_opacity = unpack_opacity(input.a_fade_opacity);
    float fade_change = raw_fade_opacity[1] > 0.5 ? paintParams.symbol_fade_change : -paintParams.symbol_fade_change;
    float fade_opacity = max(0.0, min(ground_visible, raw_fade_opacity[0] + fade_change));
#if defined(HAS_UNIFORM_u_opacity)
    float final_opacity = fade_opacity;
    bool invisible = fade_opacity == 0.0;
#else
    float opacity = unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t);
    float final_opacity = fade_opacity * opacity;
    bool invisible = fade_opacity == 0.0 || opacity == 0.0;
#endif
    // A quad that draws nothing goes to one point off screen, so it's never
    // rasterized. All four vertices of a quad share its fade and opacity.
    if (invisible) {
        output.position = float4(-2.0, -2.0, -2.0, 1.0);
        return output;
    }

    float2 a_pos = pos_offset.xy;
    float2 a_offset = pos_offset.zw;
    float segment_angle = -input.a_projected_pos[2];

    int is_size_zoom_constant = drawableVector[ubo_index].is_size_zoom_constant;
    int is_size_feature_constant = drawableVector[ubo_index].is_size_feature_constant;
    float size;
    if (is_size_zoom_constant == 0 && is_size_feature_constant == 0) {
        size = lerp(a_size_min, a_size[1], drawableVector[ubo_index].size_t) / 128.0;
    } else if (is_size_zoom_constant != 0 && is_size_feature_constant == 0) {
        size = a_size_min / 128.0;
    } else {
        size = drawableVector[ubo_index].size;
    }

    int pitch_with_map = drawableVector[ubo_index].pitch_with_map;
    float2 translated_a_pos = a_pos + translation;
    float4 projectedPoint = projectTileWithElevation(translated_a_pos, input.a_height_offset);
    if (pitch_with_map == 0) {
        // A screen-aligned label puts its clip Z at 0 and W at 1 after dividing
        // by the anchor's W, bypassing GPU near/far clipping. Drop anchors at
        // or behind the camera (negative W would invert them into the sky), and
        // anchors past the horizon: on the globe, sea-level anchors past the
        // horizon plane (raised labels are left to placement's line-of-sight
        // test); on a flat map, anchors past the far plane once the horizon is
        // in view.
#ifdef PROJECTION_GLOBE
        bool past_horizon = input.a_height_offset <= 0.0 && projectedPoint.z > projectedPoint.w;
#else
        bool past_horizon = paintParams.shows_horizon != 0 && projectedPoint.z > projectedPoint.w;
#endif
        if (projectedPoint.w <= 0.0 || past_horizon) {
            output.position = float4(-2.0, -2.0, -2.0, 1.0);
            return output;
        }
    }
    float camera_to_anchor_distance = projectedPoint.w;
    output.anchor_inv_w = 1.0 / camera_to_anchor_distance;
    // If the label is pitched with the map, layout is done in pitched space,
    // which makes labels in the distance smaller relative to viewport space.
    // We counteract part of that effect by multiplying by the perspective ratio.
    // If the label isn't pitched with the map, we do layout in viewport space,
    // which makes labels in the distance larger relative to the features around
    // them. We counteract part of that effect by dividing by the perspective ratio.
    float distance_ratio = pitch_with_map != 0 ?
        camera_to_anchor_distance / paintParams.camera_to_center_distance :
        paintParams.camera_to_center_distance / camera_to_anchor_distance;
    float perspective_ratio = clamp(
            0.5 + 0.5 * distance_ratio,
            0.0, // Prevents oversized near-field symbols in pitched/overzoomed tiles
            4.0);

    if (drawableVector[ubo_index].is_offset == 0) {
        size *= perspective_ratio;
    }

    int is_text_prop = drawableVector[ubo_index].is_text_prop;
    float fontScale = is_text_prop != 0 ? size / 24.0 : size;

    float symbol_rotation = 0.0;
    if (drawableVector[ubo_index].rotate_symbol != 0) {
        // Point labels with 'rotation-alignment: map' are horizontal with respect to tile units
        // To figure out that angle in projected space, we draw a short horizontal line in tile
        // space, project it, and measure its angle in projected space.
        float4 offsetProjectedPoint = projectTileWithElevation(translated_a_pos + float2(1.0, 0.0), input.a_height_offset);

        float2 a = projectedPoint.xy / projectedPoint.w;
        float2 b = offsetProjectedPoint.xy / offsetProjectedPoint.w;
        symbol_rotation = atan2((b.y - a.y) / paintParams.aspect_ratio, b.x - a.x);
    }

    float angle_sin = sin(segment_angle + symbol_rotation);
    float angle_cos = cos(segment_angle + symbol_rotation);
    float2x2 rotation_matrix = float2x2(angle_cos, angle_sin, -angle_sin, angle_cos);

    float2 projected_pos_xy = input.a_projected_pos.xy;
    int is_along_line = drawableVector[ubo_index].is_along_line;
    float4 projected_pos;
    if (is_along_line != 0 || drawableVector[ubo_index].is_variable_anchor != 0) {
        // A glyph along a line stands at its own height, which the label's
        // layout gives it; a label at a variable anchor at its anchor's.
        float height = is_along_line != 0 ? input.a_projected_pos.w : input.a_height_offset;
        projected_pos = float4(projected_pos_xy, height, 1.0);
    } else if (pitch_with_map != 0) {
        projected_pos = mul(drawableVector[ubo_index].label_plane_matrix, float4(projected_pos_xy + translation, input.a_height_offset, 1.0));
    } else {
        projected_pos = mul(drawableVector[ubo_index].label_plane_matrix, projectTileWithElevation(projected_pos_xy + translation, input.a_height_offset));
    }
    float z = float(pitch_with_map) * projected_pos.z / projected_pos.w;

    float projectionScaling = 1.0;
#ifdef PROJECTION_GLOBE
    if (pitch_with_map != 0) {
        float anchor_pos_tile_y = (mul(drawableVector[ubo_index].coord_matrix, float4(projected_pos.xy / projected_pos.w, z, 1.0))).y;
        projectionScaling = lerp(projectionScaling, 1.0 / circumferenceRatioAtTileY(anchor_pos_tile_y) * drawableVector[ubo_index].pitched_scale, MLN_PROJECTION.projection_transition);
    }
#endif
    float2 posOffset = ",
            $pos_offset,
            r";
    float4 pos = mul(drawableVector[ubo_index].coord_matrix, float4(projected_pos.xy / projected_pos.w + mul(rotation_matrix, posOffset) * projectionScaling, z, 1.0));
    if (pitch_with_map != 0) {
        pos = projectTileWithElevation(pos.xy, pos.z);
    }
    pos = applyLayerDepth(pos);
    output.position = pos;

    float2 tex_origin = float2(input.a_tex_origin);
    float2 texsize = ",
            $texsize,
            r";
    output.tex = (a_tex - tex_origin) / texsize;
    output.tex_origin = tex_origin / texsize;
    output.fade_opacity = final_opacity;
",
            $tail,
            r"    return output;
}
"
        )
    };
}

/// Shared SDF vertex tail (`gamma_scaled`, `halo_edge`, `is_halo`, colors).
macro_rules! symbol_sdf_vertex_tail {
    ($($extra:expr)?) => {
        concat!(
            r"
#if defined(HAS_UNIFORM_u_halo_width)
    float halo_width = is_text_prop != 0 ? props.text_halo_width : props.icon_halo_width;
#else
    float halo_width = unpack_mix_float(input.a_halo_width, drawableVector[ubo_index].halo_width_t);
#endif
#if defined(HAS_UNIFORM_u_halo_blur)
    float halo_blur = is_text_prop != 0 ? props.text_halo_blur : props.icon_halo_blur;
#else
    float halo_blur = unpack_mix_float(input.a_halo_blur, drawableVector[ubo_index].halo_blur_t);
#endif
    float EDGE_GAMMA = 0.105 / paintParams.pixel_ratio;
    output.is_halo = is_halo ? 1 : 0;
    float haloBlurGamma = is_halo ? halo_blur * 1.19 / SDF_PX : 0.0;
    output.gamma_scaled = (haloBlurGamma + EDGE_GAMMA) / (fontScale * drawableVector[ubo_index].gamma_scale) * pos.w;
    output.halo_edge = (6.0 - halo_width / fontScale) / SDF_PX;

#if !defined(HAS_UNIFORM_u_fill_color)
    output.fill_color = unpack_mix_color(input.a_fill_color, drawableVector[ubo_index].fill_color_t);
#endif
#if !defined(HAS_UNIFORM_u_halo_color)
    output.halo_color = unpack_mix_color(input.a_halo_color, drawableVector[ubo_index].halo_color_t);
#endif
",
            $($extra,)?
        )
    };
}

/// Shared fragment stage for `SYMBOL_SDF` and `SYMBOL_TEXT_AND_ICON`.
macro_rules! symbol_sdf_fragment {
    ($icon_branch:expr) => {
        concat!(
            r"
// The texture coordinate is relative to the quad's atlas origin, which
// atlas_pos adds back.

float4 main(Varyings input) : SV_Target {
    int is_text = drawableVector[ubo_index].is_text_prop;
    int is_halo = input.is_halo;

#if defined(HAS_UNIFORM_u_fill_color)
    float4 fill_color = is_text != 0 ? props.text_fill_color : props.icon_fill_color;
#else
    float4 fill_color = input.fill_color;
#endif
#if defined(HAS_UNIFORM_u_halo_color)
    float4 halo_color = is_text != 0 ? props.text_halo_color : props.icon_halo_color;
#else
    float4 halo_color = input.halo_color;
#endif
#if defined(HAS_UNIFORM_u_opacity)
    float opacity = (is_text != 0 ? props.text_opacity : props.icon_opacity) * input.fade_opacity;
#else
    float opacity = input.fade_opacity;
#endif

    float2 uv = atlas_pos(input.tex_origin, input.tex);
",
            $icon_branch,
            r"
    float gammaScaled = input.gamma_scaled;
    float4 color = is_halo != 0 ? halo_color : fill_color;
    // A halo's inner edge sits a gamma outside the fill's.
    float fillInnerEdge = (256.0 - 64.0) / 256.0;
    float innerEdge = is_halo != 0 ? fillInnerEdge + gammaScaled : fillInnerEdge;
    float4 texel = texture_texture.Sample(texture_sampler, uv);
    float dist = is_text != 0 ? texel.r : texel.a;
    float alpha = smoothstep(innerEdge - gammaScaled, innerEdge + gammaScaled, dist);
    if (is_halo != 0) {
        // When drawing halos, if the fill is translucent we want
        // the inside of the halo to be translucent as well
        alpha = min(smoothstep(input.halo_edge - gammaScaled, input.halo_edge + gammaScaled, dist), 1.0 - alpha);
    }

    return mln_fog(color * (alpha * opacity), input.anchor_inv_w);
}
"
        )
    };
}

pub(crate) const SYMBOL_ICON: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    nointerpolation float anchor_inv_w : TEXCOORD11;
    float2 tex : TEXCOORD0;
    float fade_opacity : TEXCOORD1;
    nointerpolation float2 tex_origin : TEXCOORD2;
};
",
    vertex: &[
        UNPACK_OPACITY,
        GROUND_VISIBILITY,
        symbol_vertex! {
            header: "",
            params: "VertexInput input",
            early_cull: "",
            pos_offset: "a_offset * max(float4(input.a_pixeloffset).zw / 256.0, fontScale) / 32.0 + float4(input.a_pixeloffset).xy / 16.0",
            texsize: "drawableVector[ubo_index].texsize",
            tail: "",
        },
    ],
    fragment: &[r"
// The texture coordinate is relative to the quad's atlas origin, which
// atlas_pos adds back.

float4 main(Varyings input) : SV_Target {
#if defined(HAS_UNIFORM_u_opacity)
    float opacity = (drawableVector[ubo_index].is_text_prop != 0 ? props.text_opacity : props.icon_opacity) * input.fade_opacity;
#else
    float opacity = input.fade_opacity; // fade_opacity is baked in for this case
#endif

    return mln_fog(texture_texture.Sample(texture_sampler, atlas_pos(input.tex_origin, input.tex)) * opacity, input.anchor_inv_w);
}
"],
};

pub(crate) const SYMBOL_SDF: HlslSource = HlslSource {
    shared: symbol_sdf_varyings!(),
    vertex: &[
        UNPACK_OPACITY,
        GROUND_VISIBILITY,
        symbol_vertex! {
            header: "#define SDF_PX 8.0\n",
            params: "VertexInput input, uint instance_id : SV_InstanceID",
            early_cull: "    bool is_halo = drawableVector[ubo_index].draws_halo != 0 && (instance_id + first_instance) == 0u;\n",
            pos_offset: "a_offset / 32.0 * fontScale + float2(input.a_pixeloffset.xy)",
            texsize: "drawableVector[ubo_index].texsize",
            tail: symbol_sdf_vertex_tail!(),
        },
    ],
    fragment: &[symbol_sdf_fragment!("")],
};

macro_rules! text_and_icon_cull {
    () => {
        r"    bool is_halo = drawableVector[ubo_index].draws_halo != 0 && (instance_id + first_instance) == 0u;
    bool is_icon = a_size[0] - 2.0 * a_size_min == 0.0;
    // Inline RGBA icons have no halo; cull them during the halo pass.
    if (is_halo && is_icon) {
        output.position = float4(-2.0, -2.0, -2.0, 1.0);
        return output;
    }
"
    };
}

macro_rules! text_and_icon_branch {
    () => {
        r"    if (input.is_icon != 0) {
        return mln_fog(texture_icon_texture.Sample(texture_icon_sampler, uv) * opacity, input.anchor_inv_w);
    }
"
    };
}

pub(crate) const SYMBOL_TEXT_AND_ICON: HlslSource = HlslSource {
    shared: symbol_sdf_varyings!("    nointerpolation int is_icon : TEXCOORD10;\n"),
    vertex: &[
        UNPACK_OPACITY,
        GROUND_VISIBILITY,
        symbol_vertex! {
            header: "#define SDF_PX 8.0\n",
            params: "VertexInput input, uint instance_id : SV_InstanceID",
            early_cull: text_and_icon_cull!(),
            pos_offset: "a_offset / 32.0 * fontScale",
            texsize: "is_icon ? drawableVector[ubo_index].texsize_icon : drawableVector[ubo_index].texsize",
            tail: symbol_sdf_vertex_tail!("    output.is_icon = int(is_icon);\n"),
        },
    ],
    fragment: &[symbol_sdf_fragment!(text_and_icon_branch!())],
};
