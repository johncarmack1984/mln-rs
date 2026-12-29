//! MSL shaders for `org.maplibre.mlnrs.plugin.gltf` (Metal backend).

pub(crate) const SOURCE: &str = r"
constant float GLTF_PI = 3.141592653589793;
constant float GLTF_GLOBE_RADIUS = 6371008.8;

static float gltf_srgb_to_linear_ch(float c) {
    const float x = clamp(c, 0.0, 1.0);
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}

static float3 gltf_srgb_to_linear(float3 c) {
    return float3(
        gltf_srgb_to_linear_ch(c.x),
        gltf_srgb_to_linear_ch(c.y),
        gltf_srgb_to_linear_ch(c.z)
    );
}

static float gltf_linear_to_srgb_ch(float c) {
    const float x = clamp(c, 0.0, 1.0);
    return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

static float3 gltf_linear_to_srgb(float3 c) {
    return float3(
        gltf_linear_to_srgb_ch(c.x),
        gltf_linear_to_srgb_ch(c.y),
        gltf_linear_to_srgb_ch(c.z)
    );
}

static float3 gltf_rotate_to_enu(float3 v, float heading_rad, float pitch_rad, float roll_rad) {
    const float sr = sin(roll_rad);
    const float cr = cos(roll_rad);
    const float3 r = float3(v.x * cr - v.y * sr, v.x * sr + v.y * cr, v.z);

    const float sp = sin(pitch_rad);
    const float cp = cos(pitch_rad);
    const float3 p = float3(r.x, r.y * cp + r.z * sp, -r.y * sp + r.z * cp);

    const float sh = sin(heading_rad);
    const float ch = cos(heading_rad);
    const float east = -p.x * ch + p.z * sh;
    const float north = p.x * sh + p.z * ch;
    return float3(east, north, p.y);
}

struct FragmentStage {
    float4 position [[position, invariant]];
#if !defined(DEPTH_ONLY)
    float3 normal_esu;
#if defined(HAS_TEXTURE)
    float2 uv;
#endif
    float4 color_lin;
    float3 light_dir;
#if defined(SHADOWS)
    float3 shadow_coord;
#endif
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    device const GltfDrawableUBO& drawable = drawableVector[uboIndex];
    device const ProjectionUBO& projection = projectionVector[uboIndex];

#if defined(HAS_UNIFORM_u_heading)
    const float heading_deg = props.heading;
#else
    const float heading_deg = unpack_mix_float(vertx.heading, drawable.interp_a.x);
#endif
#if defined(HAS_UNIFORM_u_pitch)
    const float pitch_deg = props.pitch;
#else
    const float pitch_deg = unpack_mix_float(vertx.pitch, drawable.interp_a.y);
#endif
#if defined(HAS_UNIFORM_u_roll)
    const float roll_deg = props.roll;
#else
    const float roll_deg = unpack_mix_float(vertx.roll, drawable.interp_a.z);
#endif
#if defined(HAS_UNIFORM_u_scale)
    const float scale_val = props.scale;
#else
    const float scale_val = unpack_mix_float(vertx.scale, drawable.interp_a.w);
#endif
#if defined(HAS_UNIFORM_u_altitude)
    const float altitude_m = props.altitude;
#else
    const float altitude_m = unpack_mix_float(vertx.altitude, drawable.interp_b.x);
#endif
#if !defined(DEPTH_ONLY)
#if defined(HAS_UNIFORM_u_color)
    const float4 tint_premul = props.color;
#else
    const float4 tint_premul = unpack_mix_color(vertx.color, drawable.interp_b.y);
#endif
#endif

    if (scale_val <= 0.0) {
        return {
            .position = float4(0.0),
#if !defined(DEPTH_ONLY)
            .normal_esu = float3(0.0, 0.0, 1.0),
#if defined(HAS_TEXTURE)
            .uv = float2(0.0),
#endif
            .color_lin = float4(0.0),
            .light_dir = props.light_dir.xyz,
#if defined(SHADOWS)
            .shadow_coord = float3(0.0),
#endif
#endif
        };
    }

    const float2 anchor = float2(vertx.anchor);
#if defined(TERRAIN)
    const float base_elev = vertx.ground_height + altitude_m;
#else
    const float base_elev = altitude_m;
#endif

    // What a meter east and a meter north span in tile units at the anchor,
    // and what a meter of height spans in the frame's projection matrix.
    float2 frame_east = vertx.ground_frame.xy;
    float2 frame_north = vertx.ground_frame.zw;
    const float ground_up = max(drawable.interp_b.w, 1e-12);

#if defined(PROJECTION_GLOBE)
    const float3 anchor_offset = projectToSphere(anchor + projection.translate, anchor, projection);
    const float3 up = normalize(projection.anchor.xyz + anchor_offset);
    const float3 east_raw = float3(up.z, 0.0, -up.x);
    const float east_len = length(east_raw);
    const float3 east = east_len > 1e-6 ? east_raw / east_len : float3(1.0, 0.0, 0.0);
    const float3 south = cross(east, up);
    const float3 north = -south;
    const float4 anchor_clip = interpolateProjectionFor3D(anchor, anchor_offset, base_elev, projection);
#if !defined(DEPTH_ONLY)
    const float3 light_globe = props.globe_light_dir.xyz;
    const float3 light_turned = float3(dot(light_globe, east), dot(light_globe, south), dot(light_globe, up));
    const float3 light_dir = normalize(mix(props.light_dir.xyz, light_turned, projection.projection_transition));
#endif
#else
    const float4 anchor_clip = projection.matrix * float4(anchor, base_elev, 1.0);
#if !defined(DEPTH_ONLY)
    const float3 light_dir = props.light_dir.xyz;
#endif
#endif

    const float h_rad = heading_deg * (GLTF_PI / 180.0);
    const float p_rad = pitch_deg * (GLTF_PI / 180.0);
    const float r_rad = roll_deg * (GLTF_PI / 180.0);

    float meters_per_unit = scale_val;
    if (props.scale_mode != 0) {
        const float persp = max(anchor_clip.w, 1e-4) / max(paintParams.camera_to_center_distance, 1e-4);
        const float flat_m_per_px = drawable.pixels_to_tile_units / ground_up;
#if defined(PROJECTION_GLOBE)
        const float globe_m_per_px = drawable.interp_b.z * GLTF_GLOBE_RADIUS;
        meters_per_unit = scale_val * mix(flat_m_per_px, globe_m_per_px, projection.projection_transition) * persp;
#else
        meters_per_unit = scale_val * flat_m_per_px * persp;
#endif
        // Project the geographic heading through the ground frame so a rigid
        // viewport-sized model points along the same map direction as a
        // meter-sized one without stretching its shape.
        const float sh = sin(h_rad);
        const float ch = cos(h_rad);
        const float2 fwd_dir = normalize(frame_east * sh + frame_north * ch);
        const float2 right_dir = float2(-fwd_dir.y, fwd_dir.x);
        frame_north = (ch * fwd_dir - sh * right_dir) * ground_up;
        frame_east = (sh * fwd_dir + ch * right_dir) * ground_up;
    }

    const float3 enu_m = gltf_rotate_to_enu(vertx.pos_u.xyz, h_rad, p_rad, r_rad) * meters_per_unit;
    const float2 tile_pos = anchor + frame_east * enu_m.x + frame_north * enu_m.y;
    const float elev_m = base_elev + enu_m.z;

    float4 position;
#if defined(PROJECTION_GLOBE)
    const float3 sphere_offset = anchor_offset + (east * enu_m.x + north * enu_m.y + up * elev_m) / GLTF_GLOBE_RADIUS;
    const float4 globe_pos = projection.matrix * float4(sphere_offset, 1.0);
    if (projection.projection_transition > 0.999) {
        position = globe_pos;
    } else {
        const float4 flat_pos = projection.fallback_matrix * float4(tile_pos, elev_m, 1.0);
        position = mix(flat_pos, globe_pos, projection.projection_transition);
    }
#else
    position = projection.matrix * float4(tile_pos, elev_m, 1.0);
#endif

#if defined(DEPTH_ONLY)
    return {
        .position = position,
    };
#else
    const float3 normal_enu = gltf_rotate_to_enu(vertx.normal_v.xyz, h_rad, p_rad, r_rad);

    // Normals turn by the frame's inverse transpose, scaled by `ground_up` so
    // the varying stays O(1) across zooms and projection extents.
    const float2 e = frame_east / ground_up;
    const float2 n = frame_north / ground_up;
    const float frame_det = e.x * n.y - e.y * n.x;
    const float2 normal_tile = float2(
        n.y * normal_enu.x - e.y * normal_enu.y,
        e.x * normal_enu.y - n.x * normal_enu.x
    ) / frame_det;
    const float3 flat_normal = float3(normal_tile, normal_enu.z);
#if defined(PROJECTION_GLOBE)
    const float3 globe_normal = float3(normal_enu.x, -normal_enu.y, normal_enu.z);
    const float3 normal_esu = mix(normalize(flat_normal), globe_normal, projection.projection_transition);
#else
    const float3 normal_esu = flat_normal;
#endif

#if defined(SHADOWS)
    const float3 bias_enu = normal_enu * props.shadow_params.y;
    const float2 biased_tile_pos = tile_pos + frame_east * bias_enu.x + frame_north * bias_enu.y;
    const float biased_elev_m = elev_m + bias_enu.z;
    float3 shadow_coord;
#if defined(PROJECTION_GLOBE)
    const float3 biased_sphere_offset = anchor_offset
        + (east * (enu_m.x + bias_enu.x) + north * (enu_m.y + bias_enu.y) + up * biased_elev_m) / GLTF_GLOBE_RADIUS;
    const float3 shadow_globe = drawable.shadow_globe.xyz + float3(
        dot(props.shadow_globe_row0.xyz, biased_sphere_offset),
        dot(props.shadow_globe_row1.xyz, biased_sphere_offset),
        dot(props.shadow_globe_row2.xyz, biased_sphere_offset)
    );
    if (projection.projection_transition > 0.999) {
        shadow_coord = shadow_globe;
    } else {
        const float3 shadow_flat = float3(
            drawable.shadow_flat.x + dot(biased_tile_pos, drawable.shadow_flat.zw),
            drawable.shadow_flat.y + (biased_tile_pos.y * drawable.shadow_flat.z - biased_tile_pos.x * drawable.shadow_flat.w) * props.shadow_flat_z.x + props.shadow_flat_z.y * biased_elev_m,
            props.shadow_flat_z.w + props.shadow_flat_z.z * biased_elev_m
        );
        shadow_coord = mix(shadow_flat, shadow_globe, projection.projection_transition);
    }
#else
    shadow_coord = float3(
        drawable.shadow_flat.x + dot(biased_tile_pos, drawable.shadow_flat.zw),
        drawable.shadow_flat.y + (biased_tile_pos.y * drawable.shadow_flat.z - biased_tile_pos.x * drawable.shadow_flat.w) * props.shadow_flat_z.x + props.shadow_flat_z.y * biased_elev_m,
        props.shadow_flat_z.w + props.shadow_flat_z.z * biased_elev_m
    );
#endif
#endif

    float4 mat_factor = drawable.base_color_factor;
#if !defined(HAS_UNIFORM_u_material_color)
    const float mat_t = drawable.shadow_globe.w;
    const bool has_mat_color = (mat_t >= 1.0 || vertx.material_color.x >= 0.0)
        && (mat_t <= 0.0 || vertx.material_color.z >= 0.0);
    if (has_mat_color) {
        const float4 mat_premul = unpack_mix_color(vertx.material_color, mat_t);
        const float3 mat_srgb = mat_premul.a > 0.0 ? clamp(mat_premul.rgb / mat_premul.a, float3(0.0), float3(1.0)) : float3(0.0);
        mat_factor = float4(gltf_srgb_to_linear(mat_srgb), mat_premul.a);
    }
#endif
    const float3 tint_srgb = tint_premul.a > 0.0 ? clamp(tint_premul.rgb / tint_premul.a, float3(0.0), float3(1.0)) : float3(1.0);
    const float3 tint_lin = gltf_srgb_to_linear(tint_srgb);

    return {
        .position = position,
        .normal_esu = normal_esu,
#if defined(HAS_TEXTURE)
        .uv = float2(vertx.pos_u.w, vertx.normal_v.w),
#endif
        .color_lin = float4(mat_factor.rgb * vertx.vertex_color.rgb * tint_lin, mat_factor.a * vertx.vertex_color.a * tint_premul.a),
        .light_dir = light_dir,
#if defined(SHADOWS)
        .shadow_coord = shadow_coord,
#endif
    };
#endif
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]], bool front_facing [[front_facing]] MLN_FRAGMENT_BINDINGS) {
#if defined(DEPTH_ONLY)
    return half4(0.0);
#else
    device const GltfDrawableUBO& drawable = drawableVector[uboIndex];

    float3 base_rgb = in.color_lin.rgb;
    float base_alpha = in.color_lin.a;

#if defined(HAS_TEXTURE)
    const float4 texel = base_color.sample(base_color_sampler, in.uv);
    const float3 tex_srgb = texel.a > 0.0 ? clamp(texel.rgb / texel.a, float3(0.0), float3(1.0)) : float3(0.0);
    base_rgb *= gltf_srgb_to_linear(tex_srgb);
    base_alpha *= texel.a;
#endif

#if defined(ALPHA_MASK)
    if (base_alpha < drawable.emissive_and_cutoff.w) {
        discard_fragment();
    }
#endif

    const float mat_alpha = drawable.alpha_mode == 2 ? base_alpha : 1.0;
    const float final_alpha = clamp(mat_alpha * props.globe_light_dir.w, 0.0, 1.0);

    float3 lit_lin = base_rgb;
    if (drawable.unlit == 0) {
        float3 n = normalize(in.normal_esu);
        if (!front_facing) {
            n = -n;
        }
        const float ndotl = max(dot(n, normalize(in.light_dir)), 0.0);
        const float hemi = mix(0.28, 0.42, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
        const float3 ambient = props.ambient_light.rgb + hemi * props.ambient_light.w;
        float direct = ndotl * props.light_dir.w;
#if defined(SHADOWS)
        if (ndotl > 0.0) {
            const float bias = props.shadow_params.z + props.shadow_params.w * (1.0 - ndotl);
            const float occluded = shadow_occluded(in.shadow_coord, bias, shadow_map, shadow_map_sampler);
            direct *= 1.0 - props.shadow_params.x * occluded;
        }
#endif
        lit_lin = base_rgb * (ambient + props.light_color.rgb * direct) + drawable.emissive_and_cutoff.xyz;
    }

    const float3 out_srgb = gltf_linear_to_srgb(lit_lin);
    return half4(mln_fog_at(float4(out_srgb * final_alpha, final_alpha), in.position.w, in.position.xy, paintParams));
#endif
}
";
