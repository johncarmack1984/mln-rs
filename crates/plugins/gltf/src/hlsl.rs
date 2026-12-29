pub(crate) const GLTF: mln_plugin::HlslSource<'static> = mln_plugin::HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
#ifndef DEPTH_ONLY
    float3 normal_esu : TEXCOORD0;
#ifdef HAS_TEXTURE
    float2 uv : TEXCOORD1;
#endif
    float4 color_lin : TEXCOORD2;
    float3 light_dir : TEXCOORD3;
#ifdef SHADOWS
    float3 shadow_coord : TEXCOORD4;
#endif
#endif
};
",
    vertex: r"
static const float GLTF_PI = 3.141592653589793;
static const float GLTF_GLOBE_RADIUS = 6371008.8;

float gltf_srgb_to_linear_ch(float c) {
    float x = clamp(c, 0.0, 1.0);
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}

float3 gltf_srgb_to_linear(float3 c) {
    return float3(
        gltf_srgb_to_linear_ch(c.x),
        gltf_srgb_to_linear_ch(c.y),
        gltf_srgb_to_linear_ch(c.z)
    );
}

float3 gltf_rotate_to_enu(float3 v, float heading_rad, float pitch_rad, float roll_rad) {
    float sr = sin(roll_rad);
    float cr = cos(roll_rad);
    float3 r = float3(v.x * cr - v.y * sr, v.x * sr + v.y * cr, v.z);

    float sp = sin(pitch_rad);
    float cp = cos(pitch_rad);
    float3 p = float3(r.x, r.y * cp + r.z * sp, -r.y * sp + r.z * cp);

    float sh = sin(heading_rad);
    float ch = cos(heading_rad);
    float east = -p.x * ch + p.z * sh;
    float north = p.x * sh + p.z * ch;
    return float3(east, north, p.y);
}

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if defined(HAS_UNIFORM_u_heading)
    float heading_deg = props.heading;
#else
    float heading_deg = unpack_mix_float(input.a_heading, drawableVector[ubo_index].interp_a.x);
#endif
#if defined(HAS_UNIFORM_u_pitch)
    float pitch_deg = props.pitch;
#else
    float pitch_deg = unpack_mix_float(input.a_pitch, drawableVector[ubo_index].interp_a.y);
#endif
#if defined(HAS_UNIFORM_u_roll)
    float roll_deg = props.roll;
#else
    float roll_deg = unpack_mix_float(input.a_roll, drawableVector[ubo_index].interp_a.z);
#endif
#if defined(HAS_UNIFORM_u_scale)
    float scale_val = props.scale;
#else
    float scale_val = unpack_mix_float(input.a_scale, drawableVector[ubo_index].interp_a.w);
#endif
#if defined(HAS_UNIFORM_u_altitude)
    float altitude_m = props.altitude;
#else
    float altitude_m = unpack_mix_float(input.a_altitude, drawableVector[ubo_index].interp_b.x);
#endif
#ifndef DEPTH_ONLY
#if defined(HAS_UNIFORM_u_color)
    float4 tint_premul = props.color;
#else
    float4 tint_premul = unpack_mix_color(input.a_color, drawableVector[ubo_index].interp_b.y);
#endif
#endif

    if (scale_val <= 0.0) {
        output.position = (float4)0.0;
#ifndef DEPTH_ONLY
        output.normal_esu = float3(0.0, 0.0, 1.0);
#ifdef HAS_TEXTURE
        output.uv = (float2)0.0;
#endif
        output.color_lin = (float4)0.0;
        output.light_dir = props.light_dir.xyz;
#ifdef SHADOWS
        output.shadow_coord = (float3)0.0;
#endif
#endif
        return output;
    }

    float2 anchor = float2(input.a_anchor);
#ifdef TERRAIN
    float base_elev = input.a_ground_height + altitude_m;
#else
    float base_elev = altitude_m;
#endif

    // What a meter east and a meter north span in tile units at the anchor,
    // and what a meter of height spans in the frame's projection matrix.
    float2 frame_east = input.a_ground_frame.xy;
    float2 frame_north = input.a_ground_frame.zw;
    float ground_up = max(drawableVector[ubo_index].interp_b.w, 1e-12);

#ifdef PROJECTION_GLOBE
    float3 anchor_offset = projectToSphere(anchor + MLN_PROJECTION.translate, anchor);
    float3 up = normalize(MLN_PROJECTION.anchor.xyz + anchor_offset);
    float3 east_raw = float3(up.z, 0.0, -up.x);
    float east_len = length(east_raw);
    float3 east = east_len > 1e-6 ? east_raw / east_len : float3(1.0, 0.0, 0.0);
    float3 south = cross(east, up);
    float3 north = -south;
    float4 anchor_globe = mul(MLN_PROJECTION.matrix, float4(anchor_offset + up * (base_elev / GLTF_GLOBE_RADIUS), 1.0));
    float4 anchor_clip = MLN_PROJECTION.projection_transition > 0.999
        ? anchor_globe
        : lerp(mul(MLN_PROJECTION.fallback_matrix, float4(anchor, base_elev, 1.0)), anchor_globe, MLN_PROJECTION.projection_transition);
#ifndef DEPTH_ONLY
    float3 light_globe = props.globe_light_dir.xyz;
    float3 light_turned = float3(dot(light_globe, east), dot(light_globe, south), dot(light_globe, up));
    float3 light_dir = normalize(lerp(props.light_dir.xyz, light_turned, MLN_PROJECTION.projection_transition));
#endif
#else
    float4 anchor_clip = mul(MLN_PROJECTION.matrix, float4(anchor, base_elev, 1.0));
#ifndef DEPTH_ONLY
    float3 light_dir = props.light_dir.xyz;
#endif
#endif

    float h_rad = heading_deg * (GLTF_PI / 180.0);
    float p_rad = pitch_deg * (GLTF_PI / 180.0);
    float r_rad = roll_deg * (GLTF_PI / 180.0);

    float meters_per_unit = scale_val;
    if (props.scale_mode != 0) {
        float persp = max(anchor_clip.w, 1e-4) / max(paintParams.camera_to_center_distance, 1e-4);
        float flat_m_per_px = drawableVector[ubo_index].pixels_to_tile_units / ground_up;
#ifdef PROJECTION_GLOBE
        float globe_m_per_px = drawableVector[ubo_index].interp_b.z * GLTF_GLOBE_RADIUS;
        meters_per_unit = scale_val * lerp(flat_m_per_px, globe_m_per_px, MLN_PROJECTION.projection_transition) * persp;
#else
        meters_per_unit = scale_val * flat_m_per_px * persp;
#endif
        // Project the geographic heading through the ground frame so a rigid
        // viewport-sized model points along the same map direction as a
        // meter-sized one without stretching its shape.
        float sh = sin(h_rad);
        float ch = cos(h_rad);
        float2 fwd_dir = normalize(frame_east * sh + frame_north * ch);
        float2 right_dir = float2(-fwd_dir.y, fwd_dir.x);
        frame_north = (ch * fwd_dir - sh * right_dir) * ground_up;
        frame_east = (sh * fwd_dir + ch * right_dir) * ground_up;
    }

    float3 enu_m = gltf_rotate_to_enu(input.a_pos_u.xyz, h_rad, p_rad, r_rad) * meters_per_unit;
    float2 tile_pos = anchor + frame_east * enu_m.x + frame_north * enu_m.y;
    float elev_m = base_elev + enu_m.z;

#ifdef PROJECTION_GLOBE
    float3 sphere_offset = anchor_offset + (east * enu_m.x + north * enu_m.y + up * elev_m) / GLTF_GLOBE_RADIUS;
    float4 globe_pos = mul(MLN_PROJECTION.matrix, float4(sphere_offset, 1.0));
    if (MLN_PROJECTION.projection_transition > 0.999) {
        output.position = globe_pos;
    } else {
        float4 flat_pos = mul(MLN_PROJECTION.fallback_matrix, float4(tile_pos, elev_m, 1.0));
        output.position = lerp(flat_pos, globe_pos, MLN_PROJECTION.projection_transition);
    }
#else
    output.position = mul(MLN_PROJECTION.matrix, float4(tile_pos, elev_m, 1.0));
#endif

#ifndef DEPTH_ONLY
    float3 normal_enu = gltf_rotate_to_enu(input.a_normal_v.xyz, h_rad, p_rad, r_rad);

    // Normals turn by the frame's inverse transpose, scaled by `ground_up` so
    // the varying stays O(1) across zooms and projection extents.
    float2 e = frame_east / ground_up;
    float2 n = frame_north / ground_up;
    float frame_det = e.x * n.y - e.y * n.x;
    float2 normal_tile = float2(
        n.y * normal_enu.x - e.y * normal_enu.y,
        e.x * normal_enu.y - n.x * normal_enu.x
    ) / frame_det;
    float3 flat_normal = float3(normal_tile, normal_enu.z);
#ifdef PROJECTION_GLOBE
    float3 globe_normal = float3(normal_enu.x, -normal_enu.y, normal_enu.z);
    output.normal_esu = lerp(normalize(flat_normal), globe_normal, MLN_PROJECTION.projection_transition);
#else
    output.normal_esu = flat_normal;
#endif
#ifdef SHADOWS
    float3 bias_enu = normal_enu * props.shadow_params.y;
    float2 biased_tile_pos = tile_pos + frame_east * bias_enu.x + frame_north * bias_enu.y;
    float biased_elev_m = elev_m + bias_enu.z;
    float4 s_flat = drawableVector[ubo_index].shadow_flat;
#ifdef PROJECTION_GLOBE
    float3 biased_sphere_offset = anchor_offset
        + (east * (enu_m.x + bias_enu.x) + north * (enu_m.y + bias_enu.y) + up * biased_elev_m) / GLTF_GLOBE_RADIUS;
    float3 shadow_globe = drawableVector[ubo_index].shadow_globe.xyz + float3(
        dot(props.shadow_globe_row0.xyz, biased_sphere_offset),
        dot(props.shadow_globe_row1.xyz, biased_sphere_offset),
        dot(props.shadow_globe_row2.xyz, biased_sphere_offset)
    );
    if (MLN_PROJECTION.projection_transition > 0.999) {
        output.shadow_coord = shadow_globe;
    } else {
        float3 shadow_flat = float3(
            s_flat.x + dot(biased_tile_pos, s_flat.zw),
            s_flat.y + (biased_tile_pos.y * s_flat.z - biased_tile_pos.x * s_flat.w) * props.shadow_flat_z.x + props.shadow_flat_z.y * biased_elev_m,
            props.shadow_flat_z.w + props.shadow_flat_z.z * biased_elev_m
        );
        output.shadow_coord = lerp(shadow_flat, shadow_globe, MLN_PROJECTION.projection_transition);
    }
#else
    output.shadow_coord = float3(
        s_flat.x + dot(biased_tile_pos, s_flat.zw),
        s_flat.y + (biased_tile_pos.y * s_flat.z - biased_tile_pos.x * s_flat.w) * props.shadow_flat_z.x + props.shadow_flat_z.y * biased_elev_m,
        props.shadow_flat_z.w + props.shadow_flat_z.z * biased_elev_m
    );
#endif
#endif

#ifdef HAS_TEXTURE
    output.uv = float2(input.a_pos_u.w, input.a_normal_v.w);
#endif
    float4 mat_factor = drawableVector[ubo_index].base_color_factor;
#if !defined(HAS_UNIFORM_u_material_color)
    float mat_t = drawableVector[ubo_index].shadow_globe.w;
    bool has_mat_color = (mat_t >= 1.0 || input.a_material_color.x >= 0.0)
        && (mat_t <= 0.0 || input.a_material_color.z >= 0.0);
    if (has_mat_color) {
        float4 mat_premul = unpack_mix_color(input.a_material_color, mat_t);
        float3 mat_srgb = mat_premul.a > 0.0 ? clamp(mat_premul.rgb / mat_premul.a, (float3)0.0, (float3)1.0) : (float3)0.0;
        mat_factor = float4(gltf_srgb_to_linear(mat_srgb), mat_premul.a);
    }
#endif
    float3 tint_srgb = tint_premul.a > 0.0 ? clamp(tint_premul.rgb / tint_premul.a, (float3)0.0, (float3)1.0) : (float3)1.0;
    float3 tint_lin = gltf_srgb_to_linear(tint_srgb);
    output.color_lin = float4(mat_factor.rgb * input.a_vertex_color.rgb * tint_lin, mat_factor.a * input.a_vertex_color.a * tint_premul.a);
    output.light_dir = light_dir;
#endif
    return output;
}
",
    fragment: r"
#ifdef DEPTH_ONLY
float4 main(Varyings input) : SV_Target {
    return 0;
}
#else
#ifdef HAS_TEXTURE
float gltf_srgb_to_linear_ch(float c) {
    float x = clamp(c, 0.0, 1.0);
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}

float3 gltf_srgb_to_linear(float3 c) {
    return float3(
        gltf_srgb_to_linear_ch(c.x),
        gltf_srgb_to_linear_ch(c.y),
        gltf_srgb_to_linear_ch(c.z)
    );
}
#endif

float gltf_linear_to_srgb_ch(float c) {
    float x = clamp(c, 0.0, 1.0);
    return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

float3 gltf_linear_to_srgb(float3 c) {
    return float3(
        gltf_linear_to_srgb_ch(c.x),
        gltf_linear_to_srgb_ch(c.y),
        gltf_linear_to_srgb_ch(c.z)
    );
}

float4 main(Varyings input, bool front : SV_IsFrontFace) : SV_Target {
    float4 emissive_cutoff = drawableVector[ubo_index].emissive_and_cutoff;
    int alpha_mode = drawableVector[ubo_index].alpha_mode;
    int unlit = drawableVector[ubo_index].unlit;

    float3 base_rgb = input.color_lin.rgb;
    float base_alpha = input.color_lin.a;

#ifdef HAS_TEXTURE
    float4 texel = base_color_texture.Sample(base_color_sampler, input.uv);
    float3 tex_srgb = texel.a > 0.0 ? clamp(texel.rgb / texel.a, (float3)0.0, (float3)1.0) : (float3)0.0;
    base_rgb *= gltf_srgb_to_linear(tex_srgb);
    base_alpha *= texel.a;
#endif

#ifdef ALPHA_MASK
    if (base_alpha < emissive_cutoff.w) {
        discard;
    }
#endif

    float mat_alpha = alpha_mode == 2 ? base_alpha : 1.0;
    float final_alpha = clamp(mat_alpha * props.globe_light_dir.w, 0.0, 1.0);

    float3 lit_lin = base_rgb;
    if (unlit == 0) {
        float3 n = normalize(input.normal_esu);
        if (!front) {
            n = -n;
        }
        float ndotl = max(dot(n, normalize(input.light_dir)), 0.0);
        float hemi = lerp(0.28, 0.42, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
        float3 ambient = props.ambient_light.rgb + hemi * props.ambient_light.w;
        float direct = ndotl * props.light_dir.w;
#ifdef SHADOWS
        if (ndotl > 0.0) {
            float bias = props.shadow_params.z + props.shadow_params.w * (1.0 - ndotl);
            float occluded = shadow_occluded(input.shadow_coord, bias);
            direct *= 1.0 - props.shadow_params.x * occluded;
        }
#endif
        lit_lin = base_rgb * (ambient + props.light_color.rgb * direct) + emissive_cutoff.xyz;
    }

    float3 out_srgb = gltf_linear_to_srgb(lit_lin);
    return mln_fog(float4(out_srgb * final_alpha, final_alpha), input.position);
}
#endif
",
};
