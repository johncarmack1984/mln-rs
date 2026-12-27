//! GLSL shaders (Vulkan, OpenGL, and OpenGL ES) for
//! `org.maplibre.mlnrs.plugin.particle-overlay`.

pub(crate) const VERTEX: &str = r"
const highp float TAU = 6.2831853;

// (u_along, v_across, capsule_span_in_radii, aa_width)
MLN_LOC(0) out highp vec4 v_uv;
MLN_LOC(1) flat out highp vec4 v_color;
// Flat endpoint reciprocal depths (1 / tail.w, 1 / head.w) clamped along centerline.
MLN_LOC(2) flat out highp vec2 v_inv_w_ends;
#ifdef TERRAIN
MLN_LOC(3) out highp vec2 v_terrain_ndc;
#endif

void collapse_vertex() {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_uv = vec4(0.0);
    v_color = vec4(0.0);
    v_inv_w_ends = vec2(0.0);
#ifdef TERRAIN
    v_terrain_ndc = vec2(0.0);
#endif
}

highp float particle_smooth(highp float x) {
    highp float t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Smooth linear prefix weight in [0, 1] matching camera::particle_prefix.
highp float particle_prefix(highp float goal, highp float rank, highp float count) {
    highp float ramp = max(0.125 * count, 1.0);
    return clamp((goal - rank - 0.5) / ramp + 0.5, 0.0, 1.0) * clamp(2.0 * goal / ramp, 0.0, 1.0);
}

// Deterministic 32-bit PCG3D hash.
highp uvec3 particle_hash(highp uvec3 v) {
    v = v * 1664525u + 1013904223u;
    highp uint vx = v.x + v.y * v.z;
    highp uint vy = v.y + v.z * vx;
    highp uint vz = v.z + vx * vy;
    v = uvec3(vx, vy, vz);
    v ^= v >> 16u;
    vx = v.x + v.y * v.z;
    vy = v.y + v.z * vx;
    vz = v.z + vx * vy;
    return uvec3(vx, vy, vz);
}

// Uniform [0, 1) floats from top 24 bits so values never round up to 1.0.
highp vec3 particle_unit(highp uvec3 h) {
    return vec3(h >> 8u) * (1.0 / 16777216.0);
}

highp vec3 particle_dir(highp vec2 u) {
    highp float z = 2.0 * u.x - 1.0;
    highp float r = sqrt(max(0.0, 1.0 - z * z));
    highp float a = TAU * u.y;
    return vec3(r * cos(a), r * sin(a), z);
}

// `x` rounded to a multiple of 1/256.
highp float particle_quantize(highp float x) {
    return floor(x * 256.0 + 0.5) * (1.0 / 256.0);
}

highp vec3 particle_quantize3(highp vec3 x) {
    return floor(x * 256.0 + 0.5) * (1.0 / 256.0);
}

// 3-octave sinusoidal turbulence at time `t` (seconds). Its frequencies are
// multiples of 1/256 Hz, so the clock can wrap at 256 seconds.
highp vec3 particle_wander(
    highp vec3 e0,
    highp vec3 e1,
    highp vec3 e2,
    highp vec3 rho,
    highp float amp,
    highp float t
) {
    highp float w0 = sin(TAU * (0.3515625 * t + rho.x));
    highp float w1 = sin(TAU * (0.76171875 * t + rho.y)) * 0.5;
    highp float w2 = sin(TAU * (1.51171875 * t + rho.z)) * 0.25;
    return (amp / 1.75) * (e0 * w0 + e1 * w1 + e2 * w2);
}

void main() {
    highp uint i = uint(max(a_slot, 0.0));
    bool is_odd = (i & 1u) != 0u;
    highp vec4 pool = is_odd ? props.pool1 : props.pool0;
    highp float weight = is_odd ? props.volume_ctrl.y : props.volume_ctrl.x;
    highp float rank = float(i >> 1u);
    highp float target_count = props.volume_ctrl.z;
    highp float prefix = particle_prefix(target_count * weight, rank, target_count);
    if (prefix <= 0.0) {
        collapse_vertex();
        return;
    }

    highp uint seed_u = uint(max(props.look.z, 0.0));
    highp vec3 r_spawn = particle_unit(particle_hash(uvec3(i, seed_u, 0u)));
    highp vec3 r_motion = particle_unit(particle_hash(uvec3(i, seed_u, 1u)));
    highp vec3 r_look = particle_unit(particle_hash(uvec3(i, seed_u, 2u)));

    // Each particle travels along the layer's mean axis and its own random
    // direction, by the distances the CPU totals in `travel`. Its coefficients
    // on those totals are rounded to multiples of 1/256, so the totals can wrap
    // at 256 boxes without moving it.
    highp float jitter = mix(0.75, 1.25, r_motion.z);
    highp float axis_coef = particle_quantize(jitter);
    highp vec3 scatter_coef = particle_quantize3(jitter * particle_dir(r_motion.xy));
    highp vec3 travel = axis_coef * props.travel.xyz + scatter_coef * props.travel.w;
    highp vec3 v0 = axis_coef * props.motion.xyz + scatter_coef * props.motion.w;

    highp float amp = props.dynamics.x;
    highp float stretch = props.dynamics.z;
    bool stretched = stretch > 0.0;
    highp float wander_s = props.dynamics.w;
    highp vec3 wander_now = vec3(0.0);
    highp vec3 wander_delta = vec3(0.0);
    if (amp > 0.0) {
        highp vec3 h3 = particle_unit(particle_hash(uvec3(i, seed_u, 3u)));
        highp vec3 h4 = particle_unit(particle_hash(uvec3(i, seed_u, 4u)));
        highp vec3 h5 = particle_unit(particle_hash(uvec3(i, seed_u, 5u)));
        highp vec3 e0 = particle_dir(h3.xy);
        highp vec3 e1 = particle_dir(h4.xy);
        highp vec3 e2 = particle_dir(h5.xy);
        highp vec3 rho = vec3(h3.z, h4.z, h5.z);
        wander_now = particle_wander(e0, e1, e2, rho, amp, wander_s);
        if (stretched) {
            wander_delta = wander_now - particle_wander(e0, e1, e2, rho, amp, wander_s - stretch);
        }
    }

    // Wrap head in each octave's anchor lattice so zooming keeps frozen moving
    // particles world-locked, then derive tail directly from velocity and
    // turbulence over `stretch`.
    highp float octave_scale = pool.w;
    highp float box_px = max(props.volume_eye.w, 1e-6);
    highp float box_u = max(octave_scale * box_px, 1e-6);
    highp vec3 window = props.volume_eye.xyz * (0.4 * box_u);
    highp vec3 rel = box_u * (fract(r_spawn - pool.xyz + 0.5 + travel + wander_now / box_px - props.volume_eye.xyz * 0.4) - 0.5) + window;
    highp vec3 tail_rel = rel;
    if (stretched) {
        tail_rel = rel - (v0 * stretch + wander_delta) * octave_scale;
    }

    highp float size_units = props.look.x * mix(0.75, 1.25, r_look.x);

    // Outer box wall, near-camera lens, and optional flat-ground plane fades.
    highp float fade = 1.0;
    highp vec3 in_win = abs(rel - window);
    highp float edge = max(in_win.x, max(in_win.y, in_win.z)) / (0.5 * box_u);
    fade *= 1.0 - particle_smooth((edge - 0.8) * 5.0);
    fade *= particle_smooth((length(rel) / box_u - 0.10) * (1.0 / 0.12));
    if (props.volume_ctrl.w >= 0.0) {
        highp float alt = props.volume_ctrl.w + rel.z;
        highp float ground = 1.0 + alt / max(size_units, 1e-6);
        if (ground <= 0.0) {
            collapse_vertex();
            return;
        }
        fade *= particle_smooth(ground);
    }

    highp vec4 head_clip;
    highp vec4 tail_clip;
#ifdef PROJECTION_GLOBE
    highp vec2 anchor_xy = props.anchor_geo.xy;
    highp float base_h = props.anchor_geo.z;
    highp float tu_per_px = props.anchor_geo.w;
    highp float m_per_px = props.look.w;
    highp vec2 head_xy = anchor_xy + vec2(rel.x * tu_per_px, -rel.y * tu_per_px);
    head_clip = projectTileWithElevation(head_xy, base_h + rel.z * m_per_px);
    tail_clip = head_clip;
    if (stretched) {
        highp vec2 tail_xy = anchor_xy + vec2(tail_rel.x * tu_per_px, -tail_rel.y * tu_per_px);
        tail_clip = projectTileWithElevation(tail_xy, base_h + tail_rel.z * m_per_px);
    }
#else
    head_clip = props.frame_c + rel.x * props.frame_x + rel.y * props.frame_y + rel.z * props.frame_z;
    tail_clip = head_clip;
    if (stretched) {
        tail_clip = props.frame_c + tail_rel.x * props.frame_x + tail_rel.y * props.frame_y + tail_rel.z * props.frame_z;
    }
#endif

    // Clip streaks against the near plane so a tail behind the eye never culls
    // a visible head.
    highp float near_w = max(1.0, 0.01 * props.screen.z);
    if (!stretched) {
        if (head_clip.w < near_w) {
            collapse_vertex();
            return;
        }
    } else {
        if (head_clip.w < near_w && tail_clip.w < near_w) {
            collapse_vertex();
            return;
        }
        if (tail_clip.w < near_w) {
            highp float clip_t = clamp((near_w - tail_clip.w) / max(head_clip.w - tail_clip.w, 1e-6), 0.0, 1.0);
            tail_clip = mix(tail_clip, head_clip, clip_t);
        } else if (head_clip.w < near_w) {
            highp float clip_t = clamp((near_w - head_clip.w) / max(tail_clip.w - head_clip.w, 1e-6), 0.0, 1.0);
            head_clip = mix(head_clip, tail_clip, clip_t);
        }
    }
#ifdef PROJECTION_GLOBE
    // Clip streaks against the globe horizon (`z <= w`) so tails beyond the
    // limb never draw through the globe.
    highp float head_h = head_clip.w - head_clip.z;
    highp float tail_h = tail_clip.w - tail_clip.z;
    if (!stretched) {
        if (head_h < 0.0) {
            collapse_vertex();
            return;
        }
    } else {
        if (head_h < 0.0 && tail_h < 0.0) {
            collapse_vertex();
            return;
        }
        if (tail_h < 0.0) {
            highp float ht = clamp(-tail_h / max(head_h - tail_h, 1e-6), 0.0, 1.0);
            tail_clip = mix(tail_clip, head_clip, ht);
        } else if (head_h < 0.0) {
            highp float ht = clamp(-head_h / max(tail_h - head_h, 1e-6), 0.0, 1.0);
            head_clip = mix(head_clip, tail_clip, ht);
        }
    }
#endif

    highp float size_px = clamp(size_units * (props.screen.z / head_clip.w), 0.0, min(props.look.x * 3.0, 256.0));
    highp float ratio = max(props.screen.w, 1e-6);
    highp float floor_px = (stretched ? 2.0 : 4.0) / ratio;

    // Frustum-cull offscreen particles before computing span, floor energy, or spin trig.
    // Diagonal half-extent (sqrt(2)/2) conservatively covers 45-degree rotated sprites.
    highp vec2 head_ndc = head_clip.xy / head_clip.w;
    highp vec2 tail_ndc = stretched ? tail_clip.xy / tail_clip.w : head_ndc;
    highp vec2 pad = 0.7071068 * max(size_px, floor_px) * abs(props.screen.xy);
    highp vec2 ndc_min = min(head_ndc, tail_ndc);
    highp vec2 ndc_max = max(head_ndc, tail_ndc);
    if (ndc_max.x < -1.0 - pad.x || ndc_min.x > 1.0 + pad.x || ndc_max.y < -1.0 - pad.y || ndc_min.y > 1.0 + pad.y) {
        collapse_vertex();
        return;
    }

    highp vec2 px_head = head_ndc / props.screen.xy;
    highp vec2 px_tail = stretched ? tail_ndc / props.screen.xy : px_head;
    highp float span = stretched ? length(px_head - px_tail) : 0.0;

    // Clamp sub-pixel billboards to a minimum rasterized floor while conserving energy.
    if (size_px < floor_px) {
        highp float s = size_px / floor_px;
        if (stretched) {
            fade *= s * (span + 0.6283185 * size_px) / (span + 0.6283185 * floor_px);
        } else {
            fade *= s * s;
        }
        size_px = floor_px;
    }

    highp float strength = prefix * fade;
    if (strength <= 0.0) {
        collapse_vertex();
        return;
    }

    highp float half_px = 0.5 * size_px;
    highp float aa = 2.0 / (size_px * ratio);
    highp vec2 corner = vec2(a_corner);
    highp float sx = corner.x;
    highp float sy = corner.y;

    highp vec2 px;
    highp vec4 uv;
    if (stretched) {
        highp vec2 streak_dir = span > 0.001 ? (px_head - px_tail) / span : vec2(0.0, -1.0);
        highp float along = sx < 0.0 ? -half_px : span + half_px;
        px = px_tail + streak_dir * along + vec2(-streak_dir.y, streak_dir.x) * (sy * half_px);
        uv = vec4(along / half_px, sy, span / half_px, aa);
    } else {
        highp float spin_rate = particle_quantize(2.0 * r_look.z - 1.0);
        highp float spin_angle = TAU * fract(r_look.y * props.sprite.z + spin_rate * props.dynamics.y);
        highp float c = cos(spin_angle);
        highp float s = sin(spin_angle);
        highp float aspect = max(props.sprite.y, 1e-4);
        highp vec2 local = vec2(sx * half_px * min(aspect, 1.0), sy * half_px * min(1.0 / aspect, 1.0));
        px = px_head + vec2(c * local.x - s * local.y, s * local.x + c * local.y);
        uv = vec4(sx, sy, 0.0, aa);
    }

    highp vec2 ndc = px * props.screen.xy;
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = uv;
    v_color = props.color * strength;
    v_inv_w_ends = vec2(1.0 / tail_clip.w, 1.0 / head_clip.w);
#ifdef TERRAIN
    v_terrain_ndc = ndc;
#endif
}
";

pub(crate) const FRAGMENT: &str = r"
MLN_LOC(0) in highp vec4 v_uv;
MLN_LOC(1) flat in highp vec4 v_color;
MLN_LOC(2) flat in highp vec2 v_inv_w_ends;
#ifdef TERRAIN
MLN_LOC(3) in highp vec2 v_terrain_ndc;
#endif

highp float shape_smooth(highp float x) {
    highp float t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

void main() {
    highp vec2 p = v_uv.xy;
    highp float span = v_uv.z;
    highp float aa = v_uv.w;
    highp float blur = props.look.y;
    highp float sprite_mode = props.sprite.x;

    // Uniform branch keeps procedural particles free of texture fetches and keeps
    // derivatives in uniform control flow across all sprite modes.
    highp vec4 out_color;
    if (sprite_mode > 0.5) {
        highp vec2 sprite_uv = vec2((p.x + 1.0) / (span + 2.0), p.y * 0.5 + 0.5);
        highp vec4 texel = textureLod(u_sprite_tex, sprite_uv, 0.0);
        if (sprite_mode > 1.5) {
            highp float sdf_gamma = max(fwidth(texel.a) * 0.5, 0.02);
            highp float cov = smoothstep(0.75 - sdf_gamma, 0.75 + sdf_gamma, texel.a);
            out_color = v_color * cov;
        } else {
            out_color = vec4(texel.rgb * v_color.rgb, texel.a * v_color.a);
        }
    } else {
        highp float r = length(vec2(p.x - clamp(p.x, 0.0, span), p.y));
        highp float edge = max(blur, max(aa, fwidth(r) * 0.70710678));
        highp float coverage = shape_smooth((1.0 - r) / edge);
        out_color = v_color * coverage;
    }

    highp float t_depth = span > 0.0 ? clamp(p.x / max(span, 1e-6), 0.0, 1.0) : 1.0;
    highp float inv_w = mix(v_inv_w_ends.x, v_inv_w_ends.y, t_depth);
#ifdef TERRAIN
    highp float w = 1.0 / max(inv_w, 1e-6);
    highp float view_height = 2.0 / max(abs(props.screen.y), 1e-6);
    out_color *= ground_visibility(vec4(v_terrain_ndc * w, 0.0, w), view_height);
#endif
    out_color = mln_fog(out_color, inv_w);
    fragColor = out_color;
}
";
