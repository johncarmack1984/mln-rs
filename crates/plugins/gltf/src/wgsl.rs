//! WGSL shaders for `org.maplibre.mlnrs.plugin.gltf` (WebGPU backend).

pub(crate) const PRELUDE: &str = r"
const GLTF_PI: f32 = 3.141592653589793;
const GLTF_GLOBE_RADIUS: f32 = 6371008.8;

fn gltf_srgb_to_linear_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    return select(pow((x + 0.055) / 1.055, 2.4), x / 12.92, x <= 0.04045);
}

fn gltf_srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        gltf_srgb_to_linear_ch(c.x),
        gltf_srgb_to_linear_ch(c.y),
        gltf_srgb_to_linear_ch(c.z),
    );
}

fn gltf_linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    return select(1.055 * pow(x, 1.0 / 2.4) - 0.055, x * 12.92, x <= 0.0031308);
}

fn gltf_linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        gltf_linear_to_srgb_ch(c.x),
        gltf_linear_to_srgb_ch(c.y),
        gltf_linear_to_srgb_ch(c.z),
    );
}
";

pub(crate) const VERTEX: &str = r"
struct VertexOutput {
    @builtin(position) @invariant position: vec4<f32>,
#ifndef DEPTH_ONLY
    @location(0) normal_esu: vec3<f32>,
#ifdef HAS_TEXTURE
    @location(1) uv: vec2<f32>,
#endif
    @location(2) color_lin: vec4<f32>,
    @location(3) light_dir: vec3<f32>,
#ifdef SHADOWS
    @location(4) shadow_coord: vec3<f32>,
#endif
#endif
};

// Rotates a glTF local vector (+X left, +Y up, +Z front) by roll, pitch, and
// clockwise heading into local ENU (East, North, Up).
fn gltf_rotate_to_enu(v: vec3<f32>, heading_rad: f32, pitch_rad: f32, roll_rad: f32) -> vec3<f32> {
    // 1. Roll clockwise around +Z (front).
    let sr = sin(roll_rad);
    let cr = cos(roll_rad);
    let r = vec3<f32>(v.x * cr - v.y * sr, v.x * sr + v.y * cr, v.z);

    // 2. Pitch nose-up around +X (left) by -pitch_rad.
    let sp = sin(pitch_rad);
    let cp = cos(pitch_rad);
    let p = vec3<f32>(r.x, r.y * cp + r.z * sp, -r.y * sp + r.z * cp);

    // 3. Heading clockwise from north: +Z -> (sin h, cos h, 0), +X -> (-cos h, sin h, 0), +Y -> (0, 0, 1).
    let sh = sin(heading_rad);
    let ch = cos(heading_rad);
    let east = -p.x * ch + p.z * sh;
    let north = p.x * sh + p.z * ch;
    return vec3<f32>(east, north, p.y);
}

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let drawable = drawableVector[globalIndex.value];
    let projection = projectionVector[globalIndex.value];

#ifdef HAS_UNIFORM_u_heading
    let heading_deg = props.heading;
#else
    let heading_deg = unpack_mix_float(in.heading, drawable.interp_a.x);
#endif
#ifdef HAS_UNIFORM_u_pitch
    let pitch_deg = props.pitch;
#else
    let pitch_deg = unpack_mix_float(in.pitch, drawable.interp_a.y);
#endif
#ifdef HAS_UNIFORM_u_roll
    let roll_deg = props.roll;
#else
    let roll_deg = unpack_mix_float(in.roll, drawable.interp_a.z);
#endif
#ifdef HAS_UNIFORM_u_scale
    let scale_val = props.scale;
#else
    let scale_val = unpack_mix_float(in.scale, drawable.interp_a.w);
#endif
#ifdef HAS_UNIFORM_u_altitude
    let altitude_m = props.altitude;
#else
    let altitude_m = unpack_mix_float(in.altitude, drawable.interp_b.x);
#endif
#ifndef DEPTH_ONLY
#ifdef HAS_UNIFORM_u_color
    let tint_premul = props.color;
#else
    let tint_premul = unpack_mix_color(in.color, drawable.interp_b.y);
#endif
#endif

    if (scale_val <= 0.0) {
        out.position = vec4<f32>(0.0, 0.0, 0.0, 0.0);
#ifndef DEPTH_ONLY
        out.normal_esu = vec3<f32>(0.0, 0.0, 1.0);
#ifdef HAS_TEXTURE
        out.uv = vec2<f32>(0.0, 0.0);
#endif
        out.color_lin = vec4<f32>(0.0);
        out.light_dir = props.light_dir.xyz;
#ifdef SHADOWS
        out.shadow_coord = vec3<f32>(0.0);
#endif
#endif
        return out;
    }

    let anchor = vec2<f32>(f32(in.anchor.x), f32(in.anchor.y));
#ifdef TERRAIN
    let base_elev = in.ground_height + altitude_m;
#else
    let base_elev = altitude_m;
#endif

    // What a meter east and a meter north span in tile units at the anchor,
    // and what a meter of height spans in the frame's projection matrix.
    var frame_east = in.ground_frame.xy;
    var frame_north = in.ground_frame.zw;
    let ground_up = max(drawable.interp_b.w, 1e-12);

#ifdef PROJECTION_GLOBE
    let anchor_offset = projectToSphere(anchor + projection.translate, anchor, projection);
    let up = normalize(projection.anchor.xyz + anchor_offset);
    let east_raw = vec3<f32>(up.z, 0.0, -up.x);
    let east_len = length(east_raw);
    let east = select(vec3<f32>(1.0, 0.0, 0.0), east_raw / east_len, east_len > 1e-6);
    let south = cross(east, up);
    let north = -south;
    let anchor_clip = interpolateProjectionFor3D(anchor, anchor_offset, base_elev, projection);
#ifndef DEPTH_ONLY
    let light_globe = props.globe_light_dir.xyz;
    let light_turned = vec3<f32>(dot(light_globe, east), dot(light_globe, south), dot(light_globe, up));
    let light_dir = normalize(mix(props.light_dir.xyz, light_turned, projection.projection_transition));
#endif
#else
    let anchor_clip = projection.matrix * vec4<f32>(anchor, base_elev, 1.0);
#ifndef DEPTH_ONLY
    let light_dir = props.light_dir.xyz;
#endif
#endif

    let h_rad = heading_deg * (GLTF_PI / 180.0);
    let p_rad = pitch_deg * (GLTF_PI / 180.0);
    let r_rad = roll_deg * (GLTF_PI / 180.0);

    var meters_per_unit = scale_val;
    if (props.scale_mode != 0) {
        let persp = max(anchor_clip.w, 1e-4) / max(paintParams.camera_to_center_distance, 1e-4);
        let flat_m_per_px = drawable.pixels_to_tile_units / ground_up;
#ifdef PROJECTION_GLOBE
        let globe_m_per_px = drawable.interp_b.z * GLTF_GLOBE_RADIUS;
        meters_per_unit = scale_val * mix(flat_m_per_px, globe_m_per_px, projection.projection_transition) * persp;
#else
        meters_per_unit = scale_val * flat_m_per_px * persp;
#endif
        // Project the geographic heading through the ground frame so a rigid
        // viewport-sized model points along the same map direction as a
        // meter-sized one without stretching its shape.
        let sh = sin(h_rad);
        let ch = cos(h_rad);
        let fwd_dir = normalize(frame_east * sh + frame_north * ch);
        let right_dir = vec2<f32>(-fwd_dir.y, fwd_dir.x);
        frame_north = (ch * fwd_dir - sh * right_dir) * ground_up;
        frame_east = (sh * fwd_dir + ch * right_dir) * ground_up;
    }

    let enu_m = gltf_rotate_to_enu(in.pos_u.xyz, h_rad, p_rad, r_rad) * meters_per_unit;
    let tile_pos = anchor + frame_east * enu_m.x + frame_north * enu_m.y;
    let elev_m = base_elev + enu_m.z;

#ifdef PROJECTION_GLOBE
    let sphere_offset = anchor_offset + (east * enu_m.x + north * enu_m.y + up * elev_m) / GLTF_GLOBE_RADIUS;
    let globe_pos = projection.matrix * vec4<f32>(sphere_offset, 1.0);
    if (projection.projection_transition > 0.999) {
        out.position = globe_pos;
    } else {
        let flat_pos = projection.fallback_matrix * vec4<f32>(tile_pos, elev_m, 1.0);
        out.position = mix(flat_pos, globe_pos, projection.projection_transition);
    }
#else
    out.position = projection.matrix * vec4<f32>(tile_pos, elev_m, 1.0);
#endif

#ifndef DEPTH_ONLY
    let normal_enu = gltf_rotate_to_enu(in.normal_v.xyz, h_rad, p_rad, r_rad);

    // Normals turn by the frame's inverse transpose, scaled by `ground_up` so
    // the varying stays O(1) across zooms and projection extents.
    let e = frame_east / ground_up;
    let n = frame_north / ground_up;
    let frame_det = e.x * n.y - e.y * n.x;
    let normal_tile = vec2<f32>(
        n.y * normal_enu.x - e.y * normal_enu.y,
        e.x * normal_enu.y - n.x * normal_enu.x,
    ) / frame_det;
    let flat_normal = vec3<f32>(normal_tile, normal_enu.z);
#ifdef PROJECTION_GLOBE
    let globe_normal = vec3<f32>(normal_enu.x, -normal_enu.y, normal_enu.z);
    out.normal_esu = mix(normalize(flat_normal), globe_normal, projection.projection_transition);
#else
    out.normal_esu = flat_normal;
#endif
#ifdef SHADOWS
    let bias_enu = normal_enu * props.shadow_params.y;
    let biased_tile_pos = tile_pos + frame_east * bias_enu.x + frame_north * bias_enu.y;
    let biased_elev_m = elev_m + bias_enu.z;
#ifdef PROJECTION_GLOBE
    let biased_sphere_offset = anchor_offset
        + (east * (enu_m.x + bias_enu.x) + north * (enu_m.y + bias_enu.y) + up * biased_elev_m) / GLTF_GLOBE_RADIUS;
    let shadow_globe = drawable.shadow_globe.xyz + vec3<f32>(
        dot(props.shadow_globe_row0.xyz, biased_sphere_offset),
        dot(props.shadow_globe_row1.xyz, biased_sphere_offset),
        dot(props.shadow_globe_row2.xyz, biased_sphere_offset),
    );
    if (projection.projection_transition > 0.999) {
        out.shadow_coord = shadow_globe;
    } else {
        let shadow_flat = vec3<f32>(
            drawable.shadow_flat.x + dot(biased_tile_pos, drawable.shadow_flat.zw),
            drawable.shadow_flat.y + (biased_tile_pos.y * drawable.shadow_flat.z - biased_tile_pos.x * drawable.shadow_flat.w) * props.shadow_flat_z.x + props.shadow_flat_z.y * biased_elev_m,
            props.shadow_flat_z.w + props.shadow_flat_z.z * biased_elev_m,
        );
        out.shadow_coord = mix(shadow_flat, shadow_globe, projection.projection_transition);
    }
#else
    out.shadow_coord = vec3<f32>(
        drawable.shadow_flat.x + dot(biased_tile_pos, drawable.shadow_flat.zw),
        drawable.shadow_flat.y + (biased_tile_pos.y * drawable.shadow_flat.z - biased_tile_pos.x * drawable.shadow_flat.w) * props.shadow_flat_z.x + props.shadow_flat_z.y * biased_elev_m,
        props.shadow_flat_z.w + props.shadow_flat_z.z * biased_elev_m,
    );
#endif
#endif

#ifdef HAS_TEXTURE
    out.uv = vec2<f32>(in.pos_u.w, in.normal_v.w);
#endif
    var mat_factor = drawable.base_color_factor;
#ifndef HAS_UNIFORM_u_material_color
    let mat_t = drawable.shadow_globe.w;
    let has_mat_color = (mat_t >= 1.0 || in.material_color.x >= 0.0)
        && (mat_t <= 0.0 || in.material_color.z >= 0.0);
    if (has_mat_color) {
        let mat_premul = unpack_mix_color(in.material_color, mat_t);
        let mat_srgb = select(vec3<f32>(0.0), clamp(mat_premul.rgb / mat_premul.a, vec3<f32>(0.0), vec3<f32>(1.0)), mat_premul.a > 0.0);
        mat_factor = vec4<f32>(gltf_srgb_to_linear(mat_srgb), mat_premul.a);
    }
#endif
    let tint_srgb = select(vec3<f32>(1.0), clamp(tint_premul.rgb / tint_premul.a, vec3<f32>(0.0), vec3<f32>(1.0)), tint_premul.a > 0.0);
    let tint_lin = gltf_srgb_to_linear(tint_srgb);
    out.color_lin = vec4<f32>(mat_factor.rgb * in.vertex_color.rgb * tint_lin, mat_factor.a * in.vertex_color.a * tint_premul.a);
    out.light_dir = light_dir;
#endif
    return out;
}
";

pub(crate) const FRAGMENT: &str = r"
#ifdef DEPTH_ONLY
@fragment
fn main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
#else
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) normal_esu: vec3<f32>,
#ifdef HAS_TEXTURE
    @location(1) uv: vec2<f32>,
#endif
    @location(2) color_lin: vec4<f32>,
    @location(3) light_dir: vec3<f32>,
#ifdef SHADOWS
    @location(4) shadow_coord: vec3<f32>,
#endif
};

@fragment
fn main(in: FragmentInput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let drawable = drawableVector[globalIndex.value];

    var base_rgb = in.color_lin.rgb;
    var base_alpha = in.color_lin.a;

#ifdef HAS_TEXTURE
    let texel = textureSample(base_color, base_color_sampler, in.uv);
    let tex_srgb = select(vec3<f32>(0.0), clamp(texel.rgb / texel.a, vec3<f32>(0.0), vec3<f32>(1.0)), texel.a > 0.0);
    base_rgb *= gltf_srgb_to_linear(tex_srgb);
    base_alpha *= texel.a;
#endif

#ifdef ALPHA_MASK
    if (base_alpha < drawable.emissive_and_cutoff.w) {
        discard;
    }
#endif

    var mat_alpha = 1.0;
    if (drawable.alpha_mode == 2) {
        mat_alpha = base_alpha;
    }
    let final_alpha = clamp(mat_alpha * props.globe_light_dir.w, 0.0, 1.0);

    var lit_lin = base_rgb;
    if (drawable.unlit == 0) {
        var n = normalize(in.normal_esu);
        if (!front_facing) {
            n = -n;
        }
        let ndotl = max(dot(n, normalize(in.light_dir)), 0.0);
        let hemi = mix(0.28, 0.42, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
        let ambient = props.ambient_light.rgb + hemi * props.ambient_light.w;
        var direct = ndotl * props.light_dir.w;
#ifdef SHADOWS
        if (ndotl > 0.0) {
            let bias = props.shadow_params.z + props.shadow_params.w * (1.0 - ndotl);
            let occluded = shadow_occluded(in.shadow_coord, bias);
            direct *= 1.0 - props.shadow_params.x * occluded;
        }
#endif
        lit_lin = base_rgb * (ambient + props.light_color.rgb * direct) + drawable.emissive_and_cutoff.xyz;
    }

    let out_srgb = gltf_linear_to_srgb(lit_lin);
    return mln_fog_at(vec4<f32>(out_srgb * final_alpha, final_alpha), in.position.w, in.position.xy);
}
#endif
";
