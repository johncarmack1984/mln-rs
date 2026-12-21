//! Metal Shading Language shaders for `org.maplibre.mlnrs.plugin.particle-overlay`.

pub(crate) const VERTEX: &str = r"
constant float TAU = 6.2831853;

struct FragmentStage {
    float4 position [[position, invariant]];
    // (u_along, v_across, capsule_span_in_radii, aa_width)
    float4 uv;
    float4 color [[flat]];
    // Flat endpoint reciprocal depths (1 / tail.w, 1 / head.w) clamped along centerline.
    float2 inv_w_ends [[flat]];
#if defined(TERRAIN)
    float2 terrain_ndc;
#endif
};

static FragmentStage collapsed_vertex() {
    FragmentStage out;
    out.position = float4(2.0, 2.0, 2.0, 1.0);
    out.uv = float4(0.0);
    out.color = float4(0.0);
    out.inv_w_ends = float2(0.0);
#if defined(TERRAIN)
    out.terrain_ndc = float2(0.0);
#endif
    return out;
}

static float particle_smooth(float x) {
    const float t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Smooth linear prefix weight in [0, 1] matching camera::particle_prefix.
static float particle_prefix(float goal, float rank, float count) {
    const float ramp = max(0.125 * count, 1.0);
    return clamp((goal - rank - 0.5) / ramp + 0.5, 0.0, 1.0) * clamp(2.0 * goal / ramp, 0.0, 1.0);
}

// Deterministic 32-bit PCG3D hash.
static uint3 particle_hash(uint3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// Uniform [0, 1) floats from top 24 bits so values never round up to 1.0.
static float3 particle_unit(uint3 h) {
    return float3(h >> 8u) * (1.0 / 16777216.0);
}

static float3 particle_dir(float2 u) {
    const float z = 2.0 * u.x - 1.0;
    const float r = sqrt(max(0.0, 1.0 - z * z));
    const float a = TAU * u.y;
    return float3(r * cos(a), r * sin(a), z);
}

// `x` rounded to a multiple of 1/256.
static float particle_quantize(float x) {
    return floor(x * 256.0 + 0.5) * (1.0 / 256.0);
}

static float3 particle_quantize3(float3 x) {
    return floor(x * 256.0 + 0.5) * (1.0 / 256.0);
}

// 3-octave sinusoidal turbulence at time `t` (seconds). Its frequencies are
// multiples of 1/256 Hz, so the clock can wrap at 256 seconds.
static float3 particle_wander(float3 e0, float3 e1, float3 e2, float3 rho, float amp, float t) {
    if (amp <= 0.0) {
        return float3(0.0);
    }
    const float w0 = sin(TAU * (0.3515625 * t + rho.x));
    const float w1 = sin(TAU * (0.76171875 * t + rho.y)) * 0.5;
    const float w2 = sin(TAU * (1.51171875 * t + rho.z)) * 0.25;
    return (amp / 1.75) * (e0 * w0 + e1 * w1 + e2 * w2);
}

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
#if defined(PROJECTION_GLOBE)
    device const ProjectionUBO& projection = projectionVector[uboIndex];
#endif
    const uint i = uint(max(vertx.slot, 0.0));
    const bool is_odd = (i & 1u) != 0u;
    const float4 pool = is_odd ? props.pool1 : props.pool0;
    const float weight = is_odd ? props.volume_ctrl.y : props.volume_ctrl.x;
    const float rank = float(i >> 1u);
    const float target_count = props.volume_ctrl.z;
    const float prefix = particle_prefix(target_count * weight, rank, target_count);
    if (prefix <= 0.0) {
        return collapsed_vertex();
    }

    const uint seed_u = uint(max(props.look.z, 0.0));
    const float3 r_spawn = particle_unit(particle_hash(uint3(i, seed_u, 0u)));
    const float3 r_motion = particle_unit(particle_hash(uint3(i, seed_u, 1u)));
    const float3 r_look = particle_unit(particle_hash(uint3(i, seed_u, 2u)));
    const float3 h3 = particle_unit(particle_hash(uint3(i, seed_u, 3u)));
    const float3 h4 = particle_unit(particle_hash(uint3(i, seed_u, 4u)));
    const float3 h5 = particle_unit(particle_hash(uint3(i, seed_u, 5u)));
    const float3 e0 = particle_dir(h3.xy);
    const float3 e1 = particle_dir(h4.xy);
    const float3 e2 = particle_dir(h5.xy);
    const float3 rho = float3(h3.z, h4.z, h5.z);

    // Each particle travels along the layer's mean axis and its own random
    // direction, by the distances the CPU totals in `travel`. Its coefficients
    // on those totals are rounded to multiples of 1/256, so the totals can wrap
    // at 256 boxes without moving it.
    const float jitter = mix(0.75, 1.25, r_motion.z);
    const float axis_coef = particle_quantize(jitter);
    const float3 scatter_coef = particle_quantize3(jitter * particle_dir(r_motion.xy));
    const float3 travel = axis_coef * props.travel.xyz + scatter_coef * props.travel.w;
    const float3 v0 = axis_coef * props.motion.xyz + scatter_coef * props.motion.w;

    const float amp = props.dynamics.x;
    const float stretch = props.dynamics.z;
    const bool stretched = stretch > 0.0;
    const float wander_s = props.dynamics.w;
    const float3 wander_now = particle_wander(e0, e1, e2, rho, amp, wander_s);

    // Wrap head in each octave's anchor lattice so zooming keeps frozen moving
    // particles world-locked, then derive tail directly from velocity and
    // turbulence over `stretch`.
    const float octave_scale = pool.w;
    const float box_px = max(props.volume_eye.w, 1e-6);
    const float box_u = max(octave_scale * box_px, 1e-6);
    const float3 window = props.volume_eye.xyz * (0.4 * box_u);
    const float3 rel = box_u * (fract(r_spawn - pool.xyz + 0.5 + travel + wander_now / box_px - props.volume_eye.xyz * 0.4) - 0.5) + window;
    float3 tail_rel = rel;
    if (stretched) {
        const float3 wander_tail = particle_wander(e0, e1, e2, rho, amp, wander_s - stretch);
        tail_rel = rel - (v0 * stretch + (wander_now - wander_tail)) * octave_scale;
    }

    const float size_units = props.look.x * mix(0.75, 1.25, r_look.x);

    // Outer box wall, near-camera lens, and optional flat-ground plane fades.
    float fade = 1.0;
    const float3 in_win = abs(rel - window);
    const float edge = max(in_win.x, max(in_win.y, in_win.z)) / (0.5 * box_u);
    fade *= 1.0 - particle_smooth((edge - 0.8) * 5.0);
    fade *= particle_smooth((length(rel) / box_u - 0.10) * (1.0 / 0.12));
    if (props.volume_ctrl.w >= 0.0) {
        const float alt = props.volume_ctrl.w + rel.z;
        const float ground = 1.0 + alt / max(size_units, 1e-6);
        if (ground <= 0.0) {
            return collapsed_vertex();
        }
        fade *= particle_smooth(ground);
    }

    float4 head_clip;
    float4 tail_clip;
#if defined(PROJECTION_GLOBE)
    const float2 anchor_xy = props.anchor_geo.xy;
    const float base_h = props.anchor_geo.z;
    const float tu_per_px = props.anchor_geo.w;
    const float m_per_px = props.look.w;
    const float2 head_xy = anchor_xy + float2(rel.x * tu_per_px, -rel.y * tu_per_px);
    head_clip = projectTileWithElevation(head_xy, base_h + rel.z * m_per_px, projection);
    tail_clip = head_clip;
    if (stretched) {
        const float2 tail_xy = anchor_xy + float2(tail_rel.x * tu_per_px, -tail_rel.y * tu_per_px);
        tail_clip = projectTileWithElevation(tail_xy, base_h + tail_rel.z * m_per_px, projection);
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
    const float near_w = max(1.0, 0.01 * props.screen.z);
    if (!stretched) {
        if (head_clip.w < near_w) {
            return collapsed_vertex();
        }
    } else {
        if (head_clip.w < near_w && tail_clip.w < near_w) {
            return collapsed_vertex();
        }
        if (tail_clip.w < near_w) {
            const float clip_t = clamp((near_w - tail_clip.w) / max(head_clip.w - tail_clip.w, 1e-6), 0.0, 1.0);
            tail_clip = mix(tail_clip, head_clip, clip_t);
        } else if (head_clip.w < near_w) {
            const float clip_t = clamp((near_w - head_clip.w) / max(tail_clip.w - head_clip.w, 1e-6), 0.0, 1.0);
            head_clip = mix(head_clip, tail_clip, clip_t);
        }
    }
#if defined(PROJECTION_GLOBE)
    // Clip streaks against the globe horizon (`z <= w`) so tails beyond the
    // limb never draw through the globe.
    const float head_h = head_clip.w - head_clip.z;
    const float tail_h = tail_clip.w - tail_clip.z;
    if (!stretched) {
        if (head_h < 0.0) {
            return collapsed_vertex();
        }
    } else {
        if (head_h < 0.0 && tail_h < 0.0) {
            return collapsed_vertex();
        }
        if (tail_h < 0.0) {
            const float ht = clamp(-tail_h / max(head_h - tail_h, 1e-6), 0.0, 1.0);
            tail_clip = mix(tail_clip, head_clip, ht);
        } else if (head_h < 0.0) {
            const float ht = clamp(-head_h / max(tail_h - head_h, 1e-6), 0.0, 1.0);
            head_clip = mix(head_clip, tail_clip, ht);
        }
    }
#endif

    float size_px = clamp(size_units * (props.screen.z / head_clip.w), 0.0, min(props.look.x * 3.0, 256.0));
    const float2 px_head = (head_clip.xy / head_clip.w) / props.screen.xy;
    const float2 px_tail = stretched ? (tail_clip.xy / tail_clip.w) / props.screen.xy : px_head;
    const float span = length(px_head - px_tail);

    // Clamp sub-pixel billboards to a minimum rasterized floor while conserving energy.
    const float ratio = max(props.screen.w, 1e-6);
    const float floor_px = (stretched ? 2.0 : 4.0) / ratio;
    if (size_px < floor_px) {
        const float s = size_px / floor_px;
        if (stretched) {
            fade *= s * (span + 0.6283185 * size_px) / (span + 0.6283185 * floor_px);
        } else {
            fade *= s * s;
        }
        size_px = floor_px;
    }

    const float strength = prefix * fade;
    if (strength <= 0.0) {
        return collapsed_vertex();
    }

    const float half_px = 0.5 * size_px;
    const float aa = 2.0 / (size_px * ratio);
    const float sx = float(vertx.corner.x);
    const float sy = float(vertx.corner.y);

    float2 px;
    float4 uv;
    if (stretched) {
        const float2 streak_dir = span > 0.001 ? (px_head - px_tail) / span : float2(0.0, -1.0);
        const float along = sx < 0.0 ? -half_px : span + half_px;
        px = px_tail + streak_dir * along + float2(-streak_dir.y, streak_dir.x) * (sy * half_px);
        uv = float4(along / half_px, sy, span / half_px, aa);
    } else {
        const float spin_rate = particle_quantize(2.0 * r_look.z - 1.0);
        const float spin_angle = TAU * fract(r_look.y * props.sprite.z + spin_rate * props.dynamics.y);
        const float c = cos(spin_angle);
        const float s = sin(spin_angle);
        const float aspect = max(props.sprite.y, 1e-4);
        const float2 local = float2(sx * half_px * min(aspect, 1.0), sy * half_px * min(1.0 / aspect, 1.0));
        px = px_head + float2(c * local.x - s * local.y, s * local.x + c * local.y);
        uv = float4(sx, sy, 0.0, aa);
    }

    const float2 ndc = px * props.screen.xy;
    FragmentStage out;
    out.position = float4(ndc, 0.0, 1.0);
    out.uv = uv;
    out.color = props.color * strength;
    out.inv_w_ends = float2(1.0 / tail_clip.w, 1.0 / head_clip.w);
#if defined(TERRAIN)
    out.terrain_ndc = ndc;
#endif
    return out;
}
";

pub(crate) const FRAGMENT: &str = r"
static float shape_smooth(float x) {
    const float t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    const float2 p = in.uv.xy;
    const float span = in.uv.z;
    const float aa = in.uv.w;
    const float blur = props.look.y;
    const float sprite_mode = props.sprite.x;

    // Uniform branch keeps procedural particles free of texture fetches and keeps
    // derivatives in uniform control flow across all sprite modes.
    float4 out_color;
    if (sprite_mode > 0.5) {
        const float2 sprite_uv = float2((p.x + 1.0) / (span + 2.0), p.y * 0.5 + 0.5);
        const float4 texel = sprite_tex.sample(sprite_tex_sampler, sprite_uv, level(0.0));
        if (sprite_mode > 1.5) {
            const float sdf_gamma = max(fwidth(texel.a) * 0.5, 0.02);
            const float cov = smoothstep(0.75 - sdf_gamma, 0.75 + sdf_gamma, texel.a);
            out_color = in.color * cov;
        } else {
            out_color = float4(texel.rgb * in.color.rgb, texel.a * in.color.a);
        }
    } else {
        const float r = length(float2(p.x - clamp(p.x, 0.0, span), p.y));
        const float edge = max(blur, max(aa, fwidth(r) * 0.70710678));
        const float coverage = shape_smooth((1.0 - r) / edge);
        out_color = in.color * coverage;
    }

    const float t_depth = span > 0.0 ? clamp(p.x / max(span, 1e-6), 0.0, 1.0) : 1.0;
    const float inv_w = mix(in.inv_w_ends.x, in.inv_w_ends.y, t_depth);
#if defined(TERRAIN)
    const float w = 1.0 / max(inv_w, 1e-6);
    const float view_height = 2.0 / max(abs(props.screen.y), 1e-6);
    out_color *= ground_visibility(float4(in.terrain_ndc * w, 0.0, w), view_height, ground_depth);
#endif
    out_color = mln_fog(out_color, inv_w, paintParams);
    return half4(out_color);
}
";
