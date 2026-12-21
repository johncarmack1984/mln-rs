//! WGSL shaders for `org.maplibre.mlnrs.plugin.particle-overlay`.

pub(crate) const VERTEX: &str = r"
const TAU: f32 = 6.2831853;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    // (u_along, v_across, capsule_span_in_radii, aa_width)
    @location(0) uv: vec4<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    // Flat endpoint reciprocal depths (1 / tail.w, 1 / head.w) clamped along centerline.
    @location(2) @interpolate(flat) inv_w_ends: vec2<f32>,
#ifdef TERRAIN
    @location(3) terrain_ndc: vec2<f32>,
#endif
};

fn collapsed_vertex() -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec4<f32>(0.0);
    out.color = vec4<f32>(0.0);
    out.inv_w_ends = vec2<f32>(0.0);
#ifdef TERRAIN
    out.terrain_ndc = vec2<f32>(0.0);
#endif
    return out;
}

fn particle_smooth(x: f32) -> f32 {
    let t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Smooth linear prefix weight in [0, 1] matching camera::particle_prefix.
fn particle_prefix(goal: f32, rank: f32, count: f32) -> f32 {
    let ramp = max(0.125 * count, 1.0);
    return clamp((goal - rank - 0.5) / ramp + 0.5, 0.0, 1.0) * clamp(2.0 * goal / ramp, 0.0, 1.0);
}

// Deterministic 32-bit PCG3D hash.
fn particle_hash(v_in: vec3<u32>) -> vec3<u32> {
    var v = v_in * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// Uniform [0, 1) floats from top 24 bits so values never round up to 1.0.
fn particle_unit(h: vec3<u32>) -> vec3<f32> {
    return vec3<f32>(h >> vec3<u32>(8u)) * (1.0 / 16777216.0);
}

fn particle_dir(u: vec2<f32>) -> vec3<f32> {
    let z = 2.0 * u.x - 1.0;
    let r = sqrt(max(0.0, 1.0 - z * z));
    let a = TAU * u.y;
    return vec3<f32>(r * cos(a), r * sin(a), z);
}

// `x` rounded to a multiple of 1/256.
fn particle_quantize(x: f32) -> f32 {
    return floor(x * 256.0 + 0.5) * (1.0 / 256.0);
}

fn particle_quantize3(x: vec3<f32>) -> vec3<f32> {
    return floor(x * 256.0 + 0.5) * (1.0 / 256.0);
}

// 3-octave sinusoidal turbulence at time `t` (seconds). Its frequencies are
// multiples of 1/256 Hz, so the clock can wrap at 256 seconds.
fn particle_wander(e0: vec3<f32>, e1: vec3<f32>, e2: vec3<f32>, rho: vec3<f32>, amp: f32, t: f32) -> vec3<f32> {
    if (amp <= 0.0) {
        return vec3<f32>(0.0);
    }
    let w0 = sin(TAU * (0.3515625 * t + rho.x));
    let w1 = sin(TAU * (0.76171875 * t + rho.y)) * 0.5;
    let w2 = sin(TAU * (1.51171875 * t + rho.z)) * 0.25;
    return (amp / 1.75) * (e0 * w0 + e1 * w1 + e2 * w2);
}

@vertex
fn main(in: VertexInput) -> VertexOutput {
#ifdef PROJECTION_GLOBE
    let projection = projectionVector[globalIndex.value];
#endif
    let i = u32(max(in.slot, 0.0));
    let is_odd = (i & 1u) != 0u;
    let pool = select(props.pool0, props.pool1, is_odd);
    let weight = select(props.volume_ctrl.x, props.volume_ctrl.y, is_odd);
    let rank = f32(i >> 1u);
    let target_count = props.volume_ctrl.z;
    let prefix = particle_prefix(target_count * weight, rank, target_count);
    if (prefix <= 0.0) {
        return collapsed_vertex();
    }

    let seed_u = u32(max(props.look.z, 0.0));
    let r_spawn = particle_unit(particle_hash(vec3<u32>(i, seed_u, 0u)));
    let r_motion = particle_unit(particle_hash(vec3<u32>(i, seed_u, 1u)));
    let r_look = particle_unit(particle_hash(vec3<u32>(i, seed_u, 2u)));
    let h3 = particle_unit(particle_hash(vec3<u32>(i, seed_u, 3u)));
    let h4 = particle_unit(particle_hash(vec3<u32>(i, seed_u, 4u)));
    let h5 = particle_unit(particle_hash(vec3<u32>(i, seed_u, 5u)));
    let e0 = particle_dir(h3.xy);
    let e1 = particle_dir(h4.xy);
    let e2 = particle_dir(h5.xy);
    let rho = vec3<f32>(h3.z, h4.z, h5.z);

    // Each particle travels along the layer's mean axis and its own random
    // direction, by the distances the CPU totals in `travel`. Its coefficients
    // on those totals are rounded to multiples of 1/256, so the totals can wrap
    // at 256 boxes without moving it.
    let jitter = mix(0.75, 1.25, r_motion.z);
    let axis_coef = particle_quantize(jitter);
    let scatter_coef = particle_quantize3(jitter * particle_dir(r_motion.xy));
    let travel = axis_coef * props.travel.xyz + scatter_coef * props.travel.w;
    let v0 = axis_coef * props.motion.xyz + scatter_coef * props.motion.w;

    let amp = props.dynamics.x;
    let stretch = props.dynamics.z;
    let stretched = stretch > 0.0;
    let wander_s = props.dynamics.w;
    let wander_now = particle_wander(e0, e1, e2, rho, amp, wander_s);

    // Wrap head in each octave's anchor lattice so zooming keeps frozen moving
    // particles world-locked, then derive tail directly from velocity and
    // turbulence over `stretch`.
    let octave_scale = pool.w;
    let box_px = max(props.volume_eye.w, 1e-6);
    let box_u = max(octave_scale * box_px, 1e-6);
    let window = props.volume_eye.xyz * (0.4 * box_u);
    let rel = box_u * (fract(r_spawn - pool.xyz + 0.5 + travel + wander_now / box_px - props.volume_eye.xyz * 0.4) - 0.5) + window;
    var tail_rel = rel;
    if (stretched) {
        let wander_tail = particle_wander(e0, e1, e2, rho, amp, wander_s - stretch);
        tail_rel = rel - (v0 * stretch + (wander_now - wander_tail)) * octave_scale;
    }

    let size_units = props.look.x * mix(0.75, 1.25, r_look.x);

    // Outer box wall, near-camera lens, and optional flat-ground plane fades.
    var fade = 1.0;
    let in_win = abs(rel - window);
    let edge = max(in_win.x, max(in_win.y, in_win.z)) / (0.5 * box_u);
    fade *= 1.0 - particle_smooth((edge - 0.8) * 5.0);
    fade *= particle_smooth((length(rel) / box_u - 0.10) * (1.0 / 0.12));
    if (props.volume_ctrl.w >= 0.0) {
        let alt = props.volume_ctrl.w + rel.z;
        let ground = 1.0 + alt / max(size_units, 1e-6);
        if (ground <= 0.0) {
            return collapsed_vertex();
        }
        fade *= particle_smooth(ground);
    }

    var head_clip: vec4<f32>;
    var tail_clip: vec4<f32>;
#ifdef PROJECTION_GLOBE
    let anchor_xy = props.anchor_geo.xy;
    let base_h = props.anchor_geo.z;
    let tu_per_px = props.anchor_geo.w;
    let m_per_px = props.look.w;
    let head_xy = anchor_xy + vec2<f32>(rel.x * tu_per_px, -rel.y * tu_per_px);
    head_clip = projectTileWithElevation(head_xy, base_h + rel.z * m_per_px, projection);
    tail_clip = head_clip;
    if (stretched) {
        let tail_xy = anchor_xy + vec2<f32>(tail_rel.x * tu_per_px, -tail_rel.y * tu_per_px);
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
    let near_w = max(1.0, 0.01 * props.screen.z);
    if (!stretched) {
        if (head_clip.w < near_w) {
            return collapsed_vertex();
        }
    } else {
        if (head_clip.w < near_w && tail_clip.w < near_w) {
            return collapsed_vertex();
        }
        if (tail_clip.w < near_w) {
            let clip_t = clamp((near_w - tail_clip.w) / max(head_clip.w - tail_clip.w, 1e-6), 0.0, 1.0);
            tail_clip = mix(tail_clip, head_clip, clip_t);
        } else if (head_clip.w < near_w) {
            let clip_t = clamp((near_w - head_clip.w) / max(tail_clip.w - head_clip.w, 1e-6), 0.0, 1.0);
            head_clip = mix(head_clip, tail_clip, clip_t);
        }
    }
#ifdef PROJECTION_GLOBE
    // Clip streaks against the globe horizon (`z <= w`) so tails beyond the
    // limb never draw through the globe.
    let head_h = head_clip.w - head_clip.z;
    let tail_h = tail_clip.w - tail_clip.z;
    if (!stretched) {
        if (head_h < 0.0) {
            return collapsed_vertex();
        }
    } else {
        if (head_h < 0.0 && tail_h < 0.0) {
            return collapsed_vertex();
        }
        if (tail_h < 0.0) {
            let ht = clamp(-tail_h / max(head_h - tail_h, 1e-6), 0.0, 1.0);
            tail_clip = mix(tail_clip, head_clip, ht);
        } else if (head_h < 0.0) {
            let ht = clamp(-head_h / max(tail_h - head_h, 1e-6), 0.0, 1.0);
            head_clip = mix(head_clip, tail_clip, ht);
        }
    }
#endif

    var size_px = clamp(size_units * (props.screen.z / head_clip.w), 0.0, min(props.look.x * 3.0, 256.0));
    let px_head = (head_clip.xy / head_clip.w) / props.screen.xy;
    let px_tail = select(px_head, (tail_clip.xy / tail_clip.w) / props.screen.xy, stretched);
    let span = length(px_head - px_tail);

    // Clamp sub-pixel billboards to a minimum rasterized floor while conserving energy.
    let ratio = max(props.screen.w, 1e-6);
    let floor_px = select(4.0, 2.0, stretched) / ratio;
    if (size_px < floor_px) {
        let s = size_px / floor_px;
        if (stretched) {
            fade *= s * (span + 0.6283185 * size_px) / (span + 0.6283185 * floor_px);
        } else {
            fade *= s * s;
        }
        size_px = floor_px;
    }

    let strength = prefix * fade;
    if (strength <= 0.0) {
        return collapsed_vertex();
    }

    let half_px = 0.5 * size_px;
    let aa = 2.0 / (size_px * ratio);
    let sx = f32(in.corner.x);
    let sy = f32(in.corner.y);

    var px: vec2<f32>;
    var uv: vec4<f32>;
    if (stretched) {
        let streak_dir = select(vec2<f32>(0.0, -1.0), (px_head - px_tail) / span, span > 0.001);
        let along = select(span + half_px, -half_px, sx < 0.0);
        px = px_tail + streak_dir * along + vec2<f32>(-streak_dir.y, streak_dir.x) * (sy * half_px);
        uv = vec4<f32>(along / half_px, sy, span / half_px, aa);
    } else {
        let spin_rate = particle_quantize(2.0 * r_look.z - 1.0);
        let spin_angle = TAU * fract(r_look.y * props.sprite.z + spin_rate * props.dynamics.y);
        let c = cos(spin_angle);
        let s = sin(spin_angle);
        let aspect = max(props.sprite.y, 1e-4);
        let local = vec2<f32>(sx * half_px * min(aspect, 1.0), sy * half_px * min(1.0 / aspect, 1.0));
        px = px_head + vec2<f32>(c * local.x - s * local.y, s * local.x + c * local.y);
        uv = vec4<f32>(sx, sy, 0.0, aa);
    }

    let ndc = px * props.screen.xy;
    var out: VertexOutput;
    out.position = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = uv;
    out.color = props.color * strength;
    out.inv_w_ends = vec2<f32>(1.0 / tail_clip.w, 1.0 / head_clip.w);
#ifdef TERRAIN
    out.terrain_ndc = ndc;
#endif
    return out;
}
";

pub(crate) const FRAGMENT: &str = r"
struct FragmentInput {
    @location(0) uv: vec4<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) inv_w_ends: vec2<f32>,
#ifdef TERRAIN
    @location(3) terrain_ndc: vec2<f32>,
#endif
};

fn shape_smooth(x: f32) -> f32 {
    let t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    let p = in.uv.xy;
    let span = in.uv.z;
    let aa = in.uv.w;
    let blur = props.look.y;
    let sprite_mode = props.sprite.x;

    // Uniform branch keeps procedural particles free of texture fetches and keeps
    // derivatives in uniform control flow across all sprite modes.
    var out_color: vec4<f32>;
    if (sprite_mode > 0.5) {
        let sprite_uv = vec2<f32>((p.x + 1.0) / (span + 2.0), p.y * 0.5 + 0.5);
        let texel = textureSampleLevel(sprite_tex, sprite_tex_sampler, sprite_uv, 0.0);
        if (sprite_mode > 1.5) {
            let sdf_gamma = max(fwidth(texel.a) * 0.5, 0.02);
            let cov = smoothstep(0.75 - sdf_gamma, 0.75 + sdf_gamma, texel.a);
            out_color = in.color * cov;
        } else {
            out_color = vec4<f32>(texel.rgb * in.color.rgb, texel.a * in.color.a);
        }
    } else {
        let r = length(vec2<f32>(p.x - clamp(p.x, 0.0, span), p.y));
        let edge = max(blur, max(aa, fwidth(r) * 0.70710678));
        let coverage = shape_smooth((1.0 - r) / edge);
        out_color = in.color * coverage;
    }

    let t_depth = select(1.0, clamp(p.x / max(span, 1e-6), 0.0, 1.0), span > 0.0);
    let inv_w = mix(in.inv_w_ends.x, in.inv_w_ends.y, t_depth);
#ifdef TERRAIN
    let w = 1.0 / max(inv_w, 1e-6);
    let view_height = 2.0 / max(abs(props.screen.y), 1e-6);
    out_color *= ground_visibility(vec4<f32>(in.terrain_ndc * w, 0.0, w), view_height);
#endif
    out_color = mln_fog(out_color, inv_w);
    return out_color;
}
";
