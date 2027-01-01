use mln_engine::draw::ground::hlsl::GROUND_VISIBILITY;
use mln_gfx::shaders::source::HlslSource;

const UNPACK_OPACITY: &str = mln_gfx::minify_hlsl!(
    r"
float2 unpack_opacity(const float packedOpacity) {
    int intOpacity = int(packedOpacity) / 2;
    return float2(float(intOpacity) / 127.0, modulo(packedOpacity, 2.0));
}
"
);

/// Shared `Varyings` struct for `SYMBOL_SDF` and `SYMBOL_TEXT_AND_ICON`.
macro_rules! symbol_sdf_varyings {
    ($($extra:expr)?) => {
        concat!(
            r"
struct Varyings {
    float4 position : SV_Position;
    nointerpolation float anchor_inv_w : TEXCOORD11;
#ifdef PROJECTION_GLOBE
    nointerpolation float3 globe_normal : TEXCOORD12;
#endif
    float2 tex : TEXCOORD0;
    float fade_opacity : TEXCOORD1;
    float gamma_scaled : TEXCOORD2;
    float halo_edge : TEXCOORD3;
    nointerpolation uint flags : TEXCOORD7;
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

const VERTEX_MAIN_BODY: &str = mln_gfx::minify_hlsl!(
    r"
    float2 raw_fade_opacity = unpack_opacity(input.a_fade_opacity);
    float fade_change = raw_fade_opacity[1] > 0.5 ? paintParams.symbol_fade_change : -paintParams.symbol_fade_change;
    float base_fade = clamp(raw_fade_opacity[0] + fade_change, 0.0, 1.0);
#if defined(HAS_UNIFORM_u_opacity)
    bool invisible = base_fade == 0.0 || input.a_projected_pos.x < -1e30;
#else
    float opacity = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].opacity_t);
    bool invisible = base_fade == 0.0 || opacity == 0.0 || input.a_projected_pos.x < -1e30;
#endif
    // A quad that draws nothing goes to one point off screen, so it's never
    // rasterized. All four vertices of a quad share its fade and opacity.
    if (invisible) {
        output.position = float4(-2.0, -2.0, -2.0, 1.0);
        return output;
    }

    float4 pos_offset = float4(input.a_pos_offset);
    float2 a_pos = pos_offset.xy;
    float2 translation = drawableVector[ubo_index].translation;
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

    // How much of the symbol the ground in front of its anchor leaves.
#ifdef TERRAIN
    float ground_visible = ground_visibility(
        projectedPoint,
        paintParams.world_size.y / paintParams.pixel_ratio);
    float fade_opacity = min(ground_visible, base_fade);
    if (fade_opacity == 0.0) {
        output.position = float4(-2.0, -2.0, -2.0, 1.0);
        return output;
    }
#else
    float fade_opacity = base_fade;
#endif
#if defined(HAS_UNIFORM_u_opacity)
    float final_opacity = fade_opacity;
#else
    float final_opacity = fade_opacity * opacity;
#endif

    float2 a_offset = pos_offset.zw;
    float segment_angle = -input.a_projected_pos[2];


    float size;
    if (drawableVector[ubo_index].size_stops == 2) {
        size = lerp(a_size_min, a_size.y, drawableVector[ubo_index].size_t) / 128.0;
    } else if (drawableVector[ubo_index].size_stops == 1) {
        size = a_size_min / 128.0;
    } else {
        size = drawableVector[ubo_index].size;
    }
    float camera_to_anchor_distance = projectedPoint.w;
    output.anchor_inv_w = 1.0 / camera_to_anchor_distance;
#ifdef PROJECTION_GLOBE
    output.globe_normal = globeSurfaceNormal(translated_a_pos, float2(0.0, 0.0));
#endif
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
    float2 variable_shift = float2(0.0, 0.0);
    if (is_along_line != 0 || drawableVector[ubo_index].is_variable_anchor == 1) {
        // A glyph along a line stands at its own height, which the label's
        // layout gives it; a label at a variable anchor at its anchor's.
        float height = is_along_line != 0 ? input.a_projected_pos.w : input.a_height_offset;
        projected_pos = float4(projected_pos_xy, height, 1.0);
    } else if (drawableVector[ubo_index].is_variable_anchor == 2) {
        projected_pos = mul(drawableVector[ubo_index].label_plane_matrix, projectedPoint);
        float variable_scale = drawableVector[ubo_index].is_offset != 0 ? fontScale * perspective_ratio : fontScale;
        variable_shift = projected_pos_xy * variable_scale;
    } else if (pitch_with_map != 0) {
        projected_pos = mul(drawableVector[ubo_index].label_plane_matrix, float4(projected_pos_xy + translation, input.a_height_offset, 1.0));
    } else if (all(projected_pos_xy == a_pos)) {
        projected_pos = mul(drawableVector[ubo_index].label_plane_matrix, projectedPoint);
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
"
);

const VERTEX_POST_OFFSET: &str = mln_gfx::minify_hlsl!(
    r"
    float4 pos = mul(drawableVector[ubo_index].coord_matrix, float4(projected_pos.xy / projected_pos.w + variable_shift + mul(rotation_matrix, posOffset) * projectionScaling, z, 1.0));
    if (pitch_with_map != 0) {
        pos = projectTileWithElevation(pos.xy, pos.z);
    }
    pos = applyLayerDepth(pos);
    output.position = pos;

    float2 tex_origin = float2(input.a_tex_origin);
"
);

/// Leave one bilinear footprint beyond the visible edge. For pitched
/// labels the far plane bounds clip w across the entire quad.
const SYMBOL_SDF_OFFSET: &str = mln_gfx::minify_hlsl!(
    r"
#if defined(HAS_UNIFORM_u_halo_width)
    float halo_width = is_text_prop != 0 ? props.text_halo_width : props.icon_halo_width;
#else
    float halo_width = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 16u, drawableVector[ubo_index].halo_width_t);
#endif
#if defined(HAS_UNIFORM_u_halo_blur)
    float halo_blur = is_text_prop != 0 ? props.text_halo_blur : props.icon_halo_blur;
#else
    float halo_blur = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u, drawableVector[ubo_index].halo_blur_t);
#endif
    float4 offset = float4(input.a_pixeloffset);
    bool outline = is_text_prop != 0 && offset.w != 0.0;
    float EDGE_GAMMA = (outline ? 0.0798 : 0.105) / paintParams.pixel_ratio;
    float2 posOffset = a_offset / 32.0 * fontScale;
    if (outline) {
        float max_gamma = pitch_with_map != 0 ? paintParams.far_z / drawableVector[ubo_index].gamma_scale : 1.0;
        float extent = (is_halo ? halo_width : 0.0) + max_gamma * (EDGE_GAMMA * SDF_PX + (is_halo ? 1.19 * halo_blur : 0.0));
        float inset = max(0.0, 5.25 - extent / max(fontScale, 0.001)) * (4.0 / 3.0);
        posOffset += offset.xy * (fontScale * inset / 2048.0);
        a_tex += offset.zw * inset;
    } else if (is_text_prop == 0) {
        posOffset += offset.xy;
    }
"
);

/// Shared SDF vertex tail (`gamma_scaled`, `halo_edge`, `is_halo`, colors).
const SYMBOL_SDF_VERTEX_TAIL: &str = mln_gfx::minify_hlsl!(
    r"
    output.flags = (is_halo ? 1u : 0u) | (is_text_prop != 0 ? 2u : 0u);
    float haloBlurGamma = is_halo ? halo_blur * 1.19 / SDF_PX : 0.0;
    output.gamma_scaled = (haloBlurGamma + EDGE_GAMMA) / (sdf_scale * drawableVector[ubo_index].gamma_scale) * pos.w;
    output.halo_edge = (6.0 - halo_width / sdf_scale) / SDF_PX;

#if !defined(HAS_UNIFORM_u_fill_color)
    output.fill_color = row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].fill_color_t);
#endif
#if !defined(HAS_UNIFORM_u_halo_color)
    output.halo_color = row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].halo_color_t);
#endif
"
);

const SDF_FRAGMENT_HEAD: &str = mln_gfx::minify_hlsl!(
    r"
// The texture coordinate is relative to the quad's atlas origin, which
// atlas_pos adds back.

float4 main(Varyings input) : SV_Target {
    bool is_halo = (input.flags & 1u) != 0u;
    bool is_text = (input.flags & 2u) != 0u;

#if defined(HAS_UNIFORM_u_fill_color)
    float4 fill_color = is_text ? props.text_fill_color : props.icon_fill_color;
#else
    float4 fill_color = input.fill_color;
#endif
#if defined(HAS_UNIFORM_u_halo_color)
    float4 halo_color = is_text ? props.text_halo_color : props.icon_halo_color;
#else
    float4 halo_color = input.halo_color;
#endif
#if defined(HAS_UNIFORM_u_opacity)
    float opacity = (is_text ? props.text_opacity : props.icon_opacity) * input.fade_opacity;
#else
    float opacity = input.fade_opacity;
#endif

    float2 uv = atlas_pos(input.tex_origin, input.tex);
"
);

const SDF_FRAGMENT_MID: &str = mln_gfx::minify_hlsl!(
    r"
    float gammaScaled = input.gamma_scaled;
    float4 color = is_halo ? halo_color : fill_color;
    // A halo's inner edge sits a gamma outside the fill's.
    float fillInnerEdge = (256.0 - 64.0) / 256.0;
    float innerEdge = is_halo ? fillInnerEdge + gammaScaled : fillInnerEdge;
"
);

const SDF_FRAGMENT_TAIL: &str = mln_gfx::minify_hlsl!(
    r"
    float alpha = smoothstep(innerEdge - gammaScaled, innerEdge + gammaScaled, dist);
    if (is_halo) {
        // When drawing halos, if the fill is translucent we want
        // the inside of the halo to be translucent as well
        alpha = min(smoothstep(input.halo_edge - gammaScaled, input.halo_edge + gammaScaled, dist), 1.0 - alpha);
    }

#ifdef PROJECTION_GLOBE
    float ndotl = mln_globe_ndotl(input.globe_normal);
#else
    float ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog_at(mln_light(color * (alpha * opacity), ndotl, props.lighting_mix), input.anchor_inv_w, input.position.xy);
}
"
);

/// Shared vertex stage sections for all three symbol programs.
macro_rules! symbol_vertex {
    (
        header: $header:expr,
        params: $params:expr,
        early_cull: $early_cull:expr,
        pos_offset: [$($pos_offset:expr),+ $(,)?],
        texsize: $texsize:expr,
        tail: [$($tail:expr),* $(,)?],
    ) => {
        &[
            UNPACK_OPACITY,
            GROUND_VISIBILITY,
            mln_gfx::minify_hlsl!(concat!(
                $header,
                "Varyings main(",
                $params,
                r") {
    Varyings output = (Varyings)0;
    float4 data = float4(input.a_data);
    float2 a_tex = data.xy;
    float2 a_size = data.zw;
    float a_size_min = floor(a_size[0] * 0.5);
",
                $early_cull
            )),
            VERTEX_MAIN_BODY,
            $($pos_offset,)+
            VERTEX_POST_OFFSET,
            mln_gfx::minify_hlsl!(concat!(
                "    float2 texsize = ",
                $texsize,
                r";
    output.tex = (a_tex - tex_origin) / texsize;
    output.tex_origin = tex_origin / texsize;
    output.fade_opacity = final_opacity;
"
            )),
            $($tail,)*
            mln_gfx::minify_hlsl!("    return output;\n}\n"),
        ]
    };
}

pub(crate) const SYMBOL_ICON: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    nointerpolation float anchor_inv_w : TEXCOORD11;
#ifdef PROJECTION_GLOBE
    nointerpolation float3 globe_normal : TEXCOORD12;
#endif
    float2 tex : TEXCOORD0;
    float fade_opacity : TEXCOORD1;
    nointerpolation float2 tex_origin : TEXCOORD2;
};
"
    ),
    vertex: symbol_vertex! {
        header: "",
        params: "VertexInput input",
        early_cull: "",
        pos_offset: [mln_gfx::minify_hlsl!(
            "    float2 posOffset = a_offset * max(float4(input.a_pixeloffset).zw / 256.0, fontScale) / 32.0 + float4(input.a_pixeloffset).xy / 16.0;\n"
        )],
        texsize: "drawableVector[ubo_index].texsize",
        tail: [],
    },
    fragment: &[mln_gfx::minify_hlsl!(
        r"
// The texture coordinate is relative to the quad's atlas origin, which
// atlas_pos adds back.

float4 main(Varyings input) : SV_Target {
#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.icon_opacity * input.fade_opacity;
#else
    float opacity = input.fade_opacity; // fade_opacity is baked in for this case
#endif

#ifdef PROJECTION_GLOBE
    float ndotl = mln_globe_ndotl(input.globe_normal);
#else
    float ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog_at(mln_light(texture_texture.Sample(texture_sampler, atlas_pos(input.tex_origin, input.tex)) * opacity, ndotl, props.lighting_mix), input.anchor_inv_w, input.position.xy);
}
"
    )],
};

pub(crate) const SYMBOL_SDF: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(symbol_sdf_varyings!()),
    vertex: symbol_vertex! {
        header: "#define SDF_PX 8.0\n",
        params: "VertexInput input, uint instance_id : SV_InstanceID",
        early_cull: "    bool is_halo = drawableVector[ubo_index].draws_halo != 0 && (instance_id + first_instance) == 0u;\n",
        pos_offset: [SYMBOL_SDF_OFFSET, mln_gfx::minify_hlsl!("    float sdf_scale = fontScale;\n")],
        texsize: "drawableVector[ubo_index].texsize",
        tail: [SYMBOL_SDF_VERTEX_TAIL],
    },
    fragment: &[
        SDF_FRAGMENT_HEAD,
        SDF_FRAGMENT_MID,
        mln_gfx::minify_hlsl!(
            r"    float4 texel = texture_texture.Sample(texture_sampler, uv);
    float dist = is_text ? texel.r : texel.a;
"
        ),
        SDF_FRAGMENT_TAIL,
    ],
};

pub(crate) const SYMBOL_TEXT_AND_ICON: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(concat!(
        r"float4 linear_paint(float4 color) {
    float3 fg = float4(color).rgb / max(float(color.a), 0.000001);
    float3 fgLinear = lerp(fg / 12.92, pow(max((fg + 0.055) / 1.055, 0.0), 2.4), step(0.04045, fg));
    return float4(fgLinear * float(color.a), float(color.a));
}
",
        symbol_sdf_varyings!(
            r"    nointerpolation uint planes : TEXCOORD10;
    nointerpolation float plane_step : TEXCOORD6;
#ifndef HAS_UNIFORM_u_palette
    nointerpolation float4 palette_1 : TEXCOORD13;
    nointerpolation float4 palette_2 : TEXCOORD14;
    nointerpolation float4 palette_3 : TEXCOORD15;
#endif
"
        )
    )),
    vertex: symbol_vertex! {
        header: "#define SDF_PX 8.0\n",
        params: "VertexInput input, uint instance_id : SV_InstanceID",
        early_cull: r"    bool is_halo = drawableVector[ubo_index].draws_halo != 0 && (instance_id + first_instance) == 0u;
    bool is_icon = a_size[0] - 2.0 * a_size_min == 0.0;
    uint color_planes = is_icon ? (uint(input.a_pixeloffset.x) | (uint(input.a_pixeloffset.y) << 15u)) : 0u;
    if (is_halo && color_planes != 0u) {
        output.position = float4(-2.0, -2.0, -2.0, 1.0);
        return output;
    }
",
        pos_offset: [
            SYMBOL_SDF_OFFSET,
            mln_gfx::minify_hlsl!("    float sdf_scale = is_icon && color_planes == 0u ? fontScale * offset.z / 256.0 : fontScale;\n"),
        ],
        texsize: "is_icon ? drawableVector[ubo_index].texsize_icon : drawableVector[ubo_index].texsize",
        tail: [
            SYMBOL_SDF_VERTEX_TAIL,
            mln_gfx::minify_hlsl!(
                r"    output.planes = color_planes;
    output.plane_step = is_icon ? offset.z / texsize.y : 0.0;
#ifndef HAS_UNIFORM_u_palette
    output.palette_1 = (is_icon && (drawableVector[ubo_index].palette_layout & 65536u) != 0u)
            ? linear_paint(row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].palette_layout, 4u, drawableVector[ubo_index].palette_1_t)) : props.palette_1;
    output.palette_2 = (is_icon && (drawableVector[ubo_index].palette_layout & 131072u) != 0u)
            ? linear_paint(row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].palette_layout, 8u, drawableVector[ubo_index].palette_2_t)) : props.palette_2;
    output.palette_3 = (is_icon && (drawableVector[ubo_index].palette_layout & 262144u) != 0u)
            ? linear_paint(row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].palette_layout, 12u, drawableVector[ubo_index].palette_3_t)) : props.palette_3;
#endif
"
            ),
        ],
    },
    fragment: &[
        SDF_FRAGMENT_HEAD,
        mln_gfx::minify_hlsl!(
            r"    if (input.planes != 0u) {
        float4 texel = texture_icon_texture.SampleLevel(texture_icon_sampler, uv, 0.0);
        float4 shaded = input.planes == 2u ? float4(fill_color) * texel.a : texel;
        if (input.planes > 2u || (input.planes == 2u && (texel.r + texel.g + texel.b) > 0.0)) {
            // Compose the glyph in linear light before fading it as a unit.
            float4 tint = linear_paint(float4(fill_color));
            float4 result = 0.0;
            float4 gradient = 0.0;
            float2 coord = uv;
            uint planes = input.planes;
            for (;;) {
                uint kind = planes & 3u;
                float4 src;
                if (kind == 2u) {
                    // Alpha includes foreground. Filtering and byte rounding
                    // can make the weights exceed the remaining opacity.
                    float sum = texel.r + texel.g + texel.b;
                    float coverage = min(texel.a, 1.0 - gradient.a);
#ifdef HAS_UNIFORM_u_palette
                    src = props.palette_1 * texel.r + props.palette_2 * texel.g + props.palette_3 * texel.b;
#else
                    src = input.palette_1 * texel.r + input.palette_2 * texel.g + input.palette_3 * texel.b;
#endif
                    src = src * min(1.0, coverage / max(sum, 0.000001)) + tint * max(0.0, coverage - sum);
                } else {
                    src = linear_paint(texel);
                }
                if (kind == 3u) {
                    gradient = src;
                } else {
                    src += gradient;
                    gradient = 0.0;
                    result = src + result * (1.0 - src.a);
                }
                planes >>= 2u;
                if (planes == 0u) { break; }
                coord.y += input.plane_step;
                texel = texture_icon_texture.SampleLevel(texture_icon_sampler, coord, 0.0);
            }
            float3 c = result.rgb / max(result.a, 0.000001);
            float3 rgb = lerp(c * 12.92, 1.055 * pow(max(c, 0.0), (1.0 / 2.4)) - 0.055, step(0.0031308, c));
            shaded = float4(rgb * result.a, result.a);
        }
        shaded *= opacity;
#ifdef PROJECTION_GLOBE
        float ndotl = mln_globe_ndotl(input.globe_normal);
#else
        float ndotl = paintParams.light_ambient.w;
#endif
        return mln_fog_at(mln_light(shaded, ndotl, props.lighting_mix), input.anchor_inv_w, input.position.xy);
    }
"
        ),
        SDF_FRAGMENT_MID,
        mln_gfx::minify_hlsl!(
            "    float dist = input.plane_step > 0.0 ? texture_icon_texture.SampleLevel(texture_icon_sampler, uv, 0.0).a : texture_texture.SampleLevel(texture_sampler, uv, 0.0).r;\n"
        ),
        SDF_FRAGMENT_TAIL,
    ],
};
