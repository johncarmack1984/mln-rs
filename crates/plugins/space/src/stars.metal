struct FragmentStage {
    float4 position [[position, invariant]];
    float2 uv;
    float4 color [[flat]];
};

// PCG3D, retaining 24 bits so the result cannot round up to one.
static float3 star_random(uint slot, uint seed, uint stream) {
    uint3 v = uint3(slot, seed, stream) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return float3(v >> 8u) * (1.0 / 16777216.0);
}

FragmentStage vertex vertexMain(thread const VertexStage in [[stage_in]] MLN_VERTEX_BINDINGS) {
    FragmentStage out = {};
    out.position = float4(2.0, 2.0, 0.0, 1.0);
    float target_count = props.population.x;
    if (in.slot >= target_count) { return out; }
    float tau = 6.28318530718;
    float3 p = star_random(uint(in.slot), uint(props.population.y), 0u);
    float y = 2.0 * p.x - 1.0;
    float r = sqrt(max(0.0, 1.0 - y*y));
    float lon = (p.y - 0.5) * tau;
    float3 dir = float3(r * sin(lon), y, r * cos(lon));
    float4 clip = props.projection * float4(dir, 0.0);
    if (clip.w <= 0.0) { return out; }
    float2 center = clip.xy / clip.w;
    float2 extent = props.shape.xy * float2(props.appearance.z, 1.0);
    if (any(abs(center) > float2(1.0) + extent)) { return out; }

    float weight = 1.0;
    if (props.band.w > 0.0) {
        float angle = asin(clamp(dot(dir, props.band.xyz), -1.0, 1.0)) * props.band.w;
        weight = exp(-0.5 * angle * angle);
    }
    if (props.appearance.w > 0.0) {
        float2 uv = float2(p.y, 0.5 - asin(y) * (2.0 / tau));
        // The iOS simulator can use nearest filtering for vertex samples.
        // Gather the red channel and interpolate it before the density cutoff.
        float2 size = float2(density_tex.get_width(), density_tex.get_height());
        float2 texel = uv * size - 0.5;
        float2 f = fract(texel);
        float4 mask = density_tex.gather(density_tex_sampler, (floor(texel) + 1.0) / size);
        float2 rows = mix(mask.wx, mask.zy, f.x);
        weight *= mix(rows.x, rows.y, f.y);
    }
    if (p.z >= weight) { return out; }

    float3 look = star_random(uint(in.slot), uint(props.population.y), 1u);
    float size = mix(1.0, look.x, props.shape.w);
    float light = mix(1.0, look.y * look.y, props.population.z);
    float pulse = 1.0 - props.population.w * (0.5 + 0.5 * sin(tau * (props.appearance.x + look.z)));
    float ramp = max(1.0, target_count * 0.05);
    float fade = min(1.0, (target_count - in.slot) / ramp);
    float2 corner = float2(in.corner);
    out.position = float4(center + corner * extent * size, 0.0, 1.0);
    out.uv = corner * float2(1.0, -1.0);
    out.color = props.color * (light * pulse * fade);
    return out;
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    if (props.appearance.y > 0.5) {
        float4 texel = sprite_tex.sample(sprite_tex_sampler, in.uv * 0.5 + 0.5, level(0.0));
        if (props.appearance.y > 1.5) {
            float gamma = max(fwidth(texel.a) * 0.5, 0.02);
            return half4(in.color * smoothstep(0.75 - gamma, 0.75 + gamma, texel.a));
        }
        return half4(in.color * texel);
    }
    float r = length(in.uv);
    float edge = max(0.01, max(props.shape.z, 0.5 * fwidth(in.uv.x)));
    return half4(in.color * (1.0 - smoothstep(1.0 - edge, 1.0, r)));
}
