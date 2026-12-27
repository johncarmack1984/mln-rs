MLN_LOC(0) out highp vec2 v_uv;
MLN_LOC(1) flat out highp vec4 v_color;

// PCG3D, retaining 24 bits so the result cannot round up to one.
highp vec3 star_random(highp uint slot, highp uint seed, highp uint stream) {
    highp uvec3 v = uvec3(slot, seed, stream) * 1664525u + 1013904223u;
    highp uint vx = v.x + v.y * v.z;
    highp uint vy = v.y + v.z * vx;
    highp uint vz = v.z + vx * vy;
    v = uvec3(vx, vy, vz);
    v ^= v >> 16u;
    vx = v.x + v.y * v.z;
    vy = v.y + v.z * vx;
    vz = v.z + vx * vy;
    v = uvec3(vx, vy, vz);
    return vec3(v >> 8u) * (1.0 / 16777216.0);
}

void main() {
    v_uv = vec2(0.0);
    v_color = vec4(0.0);
    gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
    highp float target_count = props.population.x;
    if (a_slot >= target_count) { return; }
    highp float tau = 6.28318530718;
    highp vec3 p = star_random(uint(a_slot), uint(props.population.y), 0u);
    highp float y = 2.0 * p.x - 1.0;
    highp float r = sqrt(max(0.0, 1.0 - y*y));
    highp float lon = (p.y - 0.5) * tau;
    highp vec3 dir = vec3(r * sin(lon), y, r * cos(lon));
    highp vec4 clip = props.projection * vec4(dir, 0.0);
    if (clip.w <= 0.0) { return; }
    highp vec2 center = clip.xy / clip.w;
    highp vec2 extent = props.shape.xy * vec2(props.appearance.z, 1.0);
    if (any(greaterThan(abs(center), vec2(1.0) + extent))) { return; }

    highp float weight = 1.0;
    if (props.band.w > 0.0) {
        highp float angle = asin(clamp(dot(dir, props.band.xyz), -1.0, 1.0)) * props.band.w;
        weight = exp(-0.5 * angle * angle);
    }
    if (props.appearance.w > 0.0) {
        highp vec2 uv = vec2(p.y, 0.5 - asin(y) * (2.0 / tau));
        weight *= textureLod(u_density_tex, uv, 0.0).r;
    }
    if (p.z >= weight) { return; }

    highp vec3 look = star_random(uint(a_slot), uint(props.population.y), 1u);
    highp float size = mix(1.0, look.x, props.shape.w);
    highp float light = mix(1.0, look.y * look.y, props.population.z);
    highp float pulse = 1.0 - props.population.w * (0.5 + 0.5 * sin(tau * (props.appearance.x + look.z)));
    highp float ramp = max(1.0, target_count * 0.05);
    highp float fade = min(1.0, (target_count - a_slot) / ramp);
    highp vec2 corner = vec2(a_corner);
    gl_Position = vec4(center + corner * extent * size, 0.0, 1.0);
    v_uv = corner * vec2(1.0, -1.0);
    v_color = props.color * (light * pulse * fade);
    return;
}
