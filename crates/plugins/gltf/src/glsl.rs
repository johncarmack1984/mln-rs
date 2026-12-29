//! GLSL 450 and GLSL ES 3.00 shaders for `org.maplibre.mlnrs.plugin.gltf`
//! (Vulkan, OpenGL, OpenGL ES, and WebGL2 backends).

pub(crate) const VERTEX: &str = r"
const highp float GLTF_PI = 3.141592653589793;
const highp float GLTF_GLOBE_RADIUS = 6371008.8;

highp float gltf_srgb_to_linear_ch(highp float c) {
    highp float x = clamp(c, 0.0, 1.0);
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}

highp vec3 gltf_srgb_to_linear(highp vec3 c) {
    return vec3(
        gltf_srgb_to_linear_ch(c.x),
        gltf_srgb_to_linear_ch(c.y),
        gltf_srgb_to_linear_ch(c.z)
    );
}

highp vec3 gltf_rotate_to_enu(highp vec3 v, highp float heading_rad, highp float pitch_rad, highp float roll_rad) {
    highp float sr = sin(roll_rad);
    highp float cr = cos(roll_rad);
    highp vec3 r = vec3(v.x * cr - v.y * sr, v.x * sr + v.y * cr, v.z);

    highp float sp = sin(pitch_rad);
    highp float cp = cos(pitch_rad);
    highp vec3 p = vec3(r.x, r.y * cp + r.z * sp, -r.y * sp + r.z * cp);

    highp float sh = sin(heading_rad);
    highp float ch = cos(heading_rad);
    highp float east = -p.x * ch + p.z * sh;
    highp float north = p.x * sh + p.z * ch;
    return vec3(east, north, p.y);
}

#ifndef DEPTH_ONLY
MLN_LOC(0) out highp vec3 v_normal_esu;
#ifdef HAS_TEXTURE
MLN_LOC(1) out highp vec2 v_uv;
#endif
MLN_LOC(2) out highp vec4 v_color_lin;
MLN_LOC(3) out highp vec3 v_light_dir;
#ifdef SHADOWS
MLN_LOC(4) out highp vec3 v_shadow_coord;
#endif
#endif

void main() {
    highp float heading_deg;
#if defined(HAS_UNIFORM_u_heading)
    heading_deg = props.heading;
#else
    heading_deg = unpack_mix_float(a_heading, MLN_drawableVector_interp_a.x);
#endif
    highp float pitch_deg;
#if defined(HAS_UNIFORM_u_pitch)
    pitch_deg = props.pitch;
#else
    pitch_deg = unpack_mix_float(a_pitch, MLN_drawableVector_interp_a.y);
#endif
    highp float roll_deg;
#if defined(HAS_UNIFORM_u_roll)
    roll_deg = props.roll;
#else
    roll_deg = unpack_mix_float(a_roll, MLN_drawableVector_interp_a.z);
#endif
    highp float scale_val;
#if defined(HAS_UNIFORM_u_scale)
    scale_val = props.scale;
#else
    scale_val = unpack_mix_float(a_scale, MLN_drawableVector_interp_a.w);
#endif
    highp float altitude_m;
#if defined(HAS_UNIFORM_u_altitude)
    altitude_m = props.altitude;
#else
    altitude_m = unpack_mix_float(a_altitude, MLN_drawableVector_interp_b.x);
#endif
#ifndef DEPTH_ONLY
    highp vec4 tint_premul;
#if defined(HAS_UNIFORM_u_color)
    tint_premul = props.color;
#else
    tint_premul = unpack_mix_color(a_color, MLN_drawableVector_interp_b.y);
#endif
#endif

    if (scale_val <= 0.0) {
        gl_Position = vec4(0.0);
#ifndef DEPTH_ONLY
        v_normal_esu = vec3(0.0, 0.0, 1.0);
#ifdef HAS_TEXTURE
        v_uv = vec2(0.0);
#endif
        v_color_lin = vec4(0.0);
        v_light_dir = props.light_dir.xyz;
#ifdef SHADOWS
        v_shadow_coord = vec3(0.0);
#endif
#endif
        return;
    }

    highp vec2 anchor = vec2(a_anchor);
#ifdef TERRAIN
    highp float base_elev = a_ground_height + altitude_m;
#else
    highp float base_elev = altitude_m;
#endif

    // What a meter east and a meter north span in tile units at the anchor,
    // and what a meter of height spans in the frame's projection matrix.
    highp vec2 frame_east = a_ground_frame.xy;
    highp vec2 frame_north = a_ground_frame.zw;
    highp float ground_up = max(MLN_drawableVector_interp_b.w, 1e-12);

#ifdef PROJECTION_GLOBE
    highp vec3 anchor_offset = projectToSphere(anchor + MLN_PROJECTION_translate, anchor);
    highp vec3 up = normalize(MLN_PROJECTION_anchor.xyz + anchor_offset);
    highp vec3 east_raw = vec3(up.z, 0.0, -up.x);
    highp float east_len = length(east_raw);
    highp vec3 east = east_len > 1e-6 ? east_raw / east_len : vec3(1.0, 0.0, 0.0);
    highp vec3 south = cross(east, up);
    highp vec3 north = -south;
    highp vec4 anchor_globe = MLN_PROJECTION_matrix * vec4(anchor_offset + up * (base_elev / GLTF_GLOBE_RADIUS), 1.0);
    highp vec4 anchor_clip = MLN_PROJECTION_projection_transition > 0.999
        ? anchor_globe
        : mix(MLN_PROJECTION_fallback_matrix * vec4(anchor, base_elev, 1.0), anchor_globe, MLN_PROJECTION_projection_transition);
#ifndef DEPTH_ONLY
    highp vec3 light_globe = props.globe_light_dir.xyz;
    highp vec3 light_turned = vec3(dot(light_globe, east), dot(light_globe, south), dot(light_globe, up));
    highp vec3 light_dir = normalize(mix(props.light_dir.xyz, light_turned, MLN_PROJECTION_projection_transition));
#endif
#else
    highp vec4 anchor_clip = MLN_PROJECTION_matrix * vec4(anchor, base_elev, 1.0);
#ifndef DEPTH_ONLY
    highp vec3 light_dir = props.light_dir.xyz;
#endif
#endif

    highp float h_rad = heading_deg * (GLTF_PI / 180.0);
    highp float p_rad = pitch_deg * (GLTF_PI / 180.0);
    highp float r_rad = roll_deg * (GLTF_PI / 180.0);

    highp float meters_per_unit = scale_val;
    if (props.scale_mode != 0) {
        highp float persp = max(anchor_clip.w, 1e-4) / max(paintParams.camera_to_center_distance, 1e-4);
        highp float flat_m_per_px = MLN_drawableVector_pixels_to_tile_units / ground_up;
#ifdef PROJECTION_GLOBE
        highp float globe_m_per_px = MLN_drawableVector_interp_b.z * GLTF_GLOBE_RADIUS;
        meters_per_unit = scale_val * mix(flat_m_per_px, globe_m_per_px, MLN_PROJECTION_projection_transition) * persp;
#else
        meters_per_unit = scale_val * flat_m_per_px * persp;
#endif
        // Project the geographic heading through the ground frame so a rigid
        // viewport-sized model points along the same map direction as a
        // meter-sized one without stretching its shape.
        highp float sh = sin(h_rad);
        highp float ch = cos(h_rad);
        highp vec2 fwd_dir = normalize(frame_east * sh + frame_north * ch);
        highp vec2 right_dir = vec2(-fwd_dir.y, fwd_dir.x);
        frame_north = (ch * fwd_dir - sh * right_dir) * ground_up;
        frame_east = (sh * fwd_dir + ch * right_dir) * ground_up;
    }

    highp vec3 enu_m = gltf_rotate_to_enu(a_pos_u.xyz, h_rad, p_rad, r_rad) * meters_per_unit;
    highp vec2 tile_pos = anchor + frame_east * enu_m.x + frame_north * enu_m.y;
    highp float elev_m = base_elev + enu_m.z;

#ifdef PROJECTION_GLOBE
    highp vec3 sphere_offset = anchor_offset + (east * enu_m.x + north * enu_m.y + up * elev_m) / GLTF_GLOBE_RADIUS;
    highp vec4 globe_pos = MLN_PROJECTION_matrix * vec4(sphere_offset, 1.0);
    if (MLN_PROJECTION_projection_transition > 0.999) {
        gl_Position = globe_pos;
    } else {
        highp vec4 flat_pos = MLN_PROJECTION_fallback_matrix * vec4(tile_pos, elev_m, 1.0);
        gl_Position = mix(flat_pos, globe_pos, MLN_PROJECTION_projection_transition);
    }
#else
    gl_Position = MLN_PROJECTION_matrix * vec4(tile_pos, elev_m, 1.0);
#endif

#ifndef DEPTH_ONLY
    highp vec3 normal_enu = gltf_rotate_to_enu(a_normal_v.xyz, h_rad, p_rad, r_rad);

    // Normals turn by the frame's inverse transpose, scaled by `ground_up` so
    // the varying stays O(1) across zooms and projection extents.
    highp vec2 e = frame_east / ground_up;
    highp vec2 n = frame_north / ground_up;
    highp float frame_det = e.x * n.y - e.y * n.x;
    highp vec2 normal_tile = vec2(
        n.y * normal_enu.x - e.y * normal_enu.y,
        e.x * normal_enu.y - n.x * normal_enu.x
    ) / frame_det;
    highp vec3 flat_normal = vec3(normal_tile, normal_enu.z);
#ifdef PROJECTION_GLOBE
    highp vec3 globe_normal = vec3(normal_enu.x, -normal_enu.y, normal_enu.z);
    v_normal_esu = mix(normalize(flat_normal), globe_normal, MLN_PROJECTION_projection_transition);
#else
    v_normal_esu = flat_normal;
#endif
#ifdef SHADOWS
    highp vec3 bias_enu = normal_enu * props.shadow_params.y;
    highp vec2 biased_tile_pos = tile_pos + frame_east * bias_enu.x + frame_north * bias_enu.y;
    highp float biased_elev_m = elev_m + bias_enu.z;
    highp vec4 s_flat = MLN_drawableVector_shadow_flat;
#ifdef PROJECTION_GLOBE
    highp vec3 biased_sphere_offset = anchor_offset
        + (east * (enu_m.x + bias_enu.x) + north * (enu_m.y + bias_enu.y) + up * biased_elev_m) / GLTF_GLOBE_RADIUS;
    highp vec3 shadow_globe = MLN_drawableVector_shadow_globe.xyz + vec3(
        dot(props.shadow_globe_row0.xyz, biased_sphere_offset),
        dot(props.shadow_globe_row1.xyz, biased_sphere_offset),
        dot(props.shadow_globe_row2.xyz, biased_sphere_offset)
    );
    if (MLN_PROJECTION_projection_transition > 0.999) {
        v_shadow_coord = shadow_globe;
    } else {
        highp vec3 shadow_flat = vec3(
            s_flat.x + dot(biased_tile_pos, s_flat.zw),
            s_flat.y + (biased_tile_pos.y * s_flat.z - biased_tile_pos.x * s_flat.w) * props.shadow_flat_z.x + props.shadow_flat_z.y * biased_elev_m,
            props.shadow_flat_z.w + props.shadow_flat_z.z * biased_elev_m
        );
        v_shadow_coord = mix(shadow_flat, shadow_globe, MLN_PROJECTION_projection_transition);
    }
#else
    v_shadow_coord = vec3(
        s_flat.x + dot(biased_tile_pos, s_flat.zw),
        s_flat.y + (biased_tile_pos.y * s_flat.z - biased_tile_pos.x * s_flat.w) * props.shadow_flat_z.x + props.shadow_flat_z.y * biased_elev_m,
        props.shadow_flat_z.w + props.shadow_flat_z.z * biased_elev_m
    );
#endif
#endif

#ifdef HAS_TEXTURE
    v_uv = vec2(a_pos_u.w, a_normal_v.w);
#endif
    highp vec4 mat_factor = MLN_drawableVector_base_color_factor;
#if !defined(HAS_UNIFORM_u_material_color)
    highp float mat_t = MLN_drawableVector_shadow_globe.w;
    bool has_mat_color = (mat_t >= 1.0 || a_material_color.x >= 0.0)
        && (mat_t <= 0.0 || a_material_color.z >= 0.0);
    if (has_mat_color) {
        highp vec4 mat_premul = unpack_mix_color(a_material_color, mat_t);
        highp vec3 mat_srgb = mat_premul.a > 0.0 ? clamp(mat_premul.rgb / mat_premul.a, vec3(0.0), vec3(1.0)) : vec3(0.0);
        mat_factor = vec4(gltf_srgb_to_linear(mat_srgb), mat_premul.a);
    }
#endif
    highp vec3 tint_srgb = tint_premul.a > 0.0 ? clamp(tint_premul.rgb / tint_premul.a, vec3(0.0), vec3(1.0)) : vec3(1.0);
    highp vec3 tint_lin = gltf_srgb_to_linear(tint_srgb);
    v_color_lin = vec4(mat_factor.rgb * a_vertex_color.rgb * tint_lin, mat_factor.a * a_vertex_color.a * tint_premul.a);
    v_light_dir = light_dir;
#endif
}
";

pub(crate) const FRAGMENT: &str = r"
#ifdef DEPTH_ONLY
void main() {
    fragColor = vec4(0.0);
}
#else
#ifdef HAS_TEXTURE
highp float gltf_srgb_to_linear_ch(highp float c) {
    highp float x = clamp(c, 0.0, 1.0);
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}

highp vec3 gltf_srgb_to_linear(highp vec3 c) {
    return vec3(
        gltf_srgb_to_linear_ch(c.x),
        gltf_srgb_to_linear_ch(c.y),
        gltf_srgb_to_linear_ch(c.z)
    );
}
#endif

highp float gltf_linear_to_srgb_ch(highp float c) {
    highp float x = clamp(c, 0.0, 1.0);
    return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

highp vec3 gltf_linear_to_srgb(highp vec3 c) {
    return vec3(
        gltf_linear_to_srgb_ch(c.x),
        gltf_linear_to_srgb_ch(c.y),
        gltf_linear_to_srgb_ch(c.z)
    );
}

MLN_LOC(0) in highp vec3 v_normal_esu;
#ifdef HAS_TEXTURE
MLN_LOC(1) in highp vec2 v_uv;
#endif
MLN_LOC(2) in highp vec4 v_color_lin;
MLN_LOC(3) in highp vec3 v_light_dir;
#ifdef SHADOWS
MLN_LOC(4) in highp vec3 v_shadow_coord;
#endif

void main() {
    highp vec4 emissive_cutoff = MLN_drawableVector_emissive_and_cutoff;
    int alpha_mode = MLN_drawableVector_alpha_mode;
    int unlit = MLN_drawableVector_unlit;

    highp vec3 base_rgb = v_color_lin.rgb;
    highp float base_alpha = v_color_lin.a;

#ifdef HAS_TEXTURE
    highp vec4 texel = texture(u_base_color, v_uv);
    highp vec3 tex_srgb = texel.a > 0.0 ? clamp(texel.rgb / texel.a, vec3(0.0), vec3(1.0)) : vec3(0.0);
    base_rgb *= gltf_srgb_to_linear(tex_srgb);
    base_alpha *= texel.a;
#endif

#ifdef ALPHA_MASK
    if (base_alpha < emissive_cutoff.w) {
        discard;
    }
#endif

    highp float mat_alpha = alpha_mode == 2 ? base_alpha : 1.0;
    highp float final_alpha = clamp(mat_alpha * props.globe_light_dir.w, 0.0, 1.0);

    highp vec3 lit_lin = base_rgb;
    if (unlit == 0) {
        highp vec3 n = normalize(v_normal_esu);
        if (!gl_FrontFacing) {
            n = -n;
        }
        highp float ndotl = max(dot(n, normalize(v_light_dir)), 0.0);
        highp float hemi = mix(0.28, 0.42, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
        highp vec3 ambient = props.ambient_light.rgb + hemi * props.ambient_light.w;
        highp float direct = ndotl * props.light_dir.w;
#ifdef SHADOWS
        if (ndotl > 0.0) {
            highp float bias = props.shadow_params.z + props.shadow_params.w * (1.0 - ndotl);
            highp float occluded = shadow_occluded(v_shadow_coord, bias);
            direct *= 1.0 - props.shadow_params.x * occluded;
        }
#endif
        lit_lin = base_rgb * (ambient + props.light_color.rgb * direct) + emissive_cutoff.xyz;
    }

    highp vec3 out_srgb = gltf_linear_to_srgb(lit_lin);
    fragColor = mln_fog(vec4(out_srgb * final_alpha, final_alpha), gl_FragCoord.w);
}
#endif
";
