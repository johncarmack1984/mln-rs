// PCG3D, retaining 24 bits so the result cannot round up to one.
float3 star_random(uint slot, uint seed, uint stream) {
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

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.uv = (float2)0.0;
    output.color = (float4)0.0;
    output.position = float4(2.0, 2.0, 0.0, 1.0);
    float target_count = props.population.x;
    if (input.a_slot >= target_count) { return output; }
    float tau = 6.28318530718;
    float3 p = star_random(uint(input.a_slot), uint(props.population.y), 0u);
    float y = 2.0 * p.x - 1.0;
    float r = sqrt(max(0.0, 1.0 - y*y));
    float lon = (p.y - 0.5) * tau;
    float3 dir = float3(r * sin(lon), y, r * cos(lon));
    float4 clip = mul(props.projection, float4(dir, 0.0));
    if (clip.w <= 0.0) { return output; }
    float2 center = clip.xy / clip.w;
    float2 extent = props.shape.xy * float2(props.appearance.z, 1.0);
    if (any(abs(center) > 1.0 + extent)) { return output; }

    float weight = 1.0;
    if (props.band.w > 0.0) {
        float angle = asin(clamp(dot(dir, props.band.xyz), -1.0, 1.0)) * props.band.w;
        weight = exp(-0.5 * angle * angle);
    }
    if (props.appearance.w > 0.0) {
        float2 uv = float2(p.y, 0.5 - asin(y) * (2.0 / tau));
        weight *= density_tex_texture.SampleLevel(density_tex_sampler, uv, 0.0).r;
    }
    if (p.z >= weight) { return output; }

    float3 look = star_random(uint(input.a_slot), uint(props.population.y), 1u);
    float size = lerp(1.0, look.x, props.shape.w);
    float light = lerp(1.0, look.y * look.y, props.population.z);
    float pulse = 1.0 - props.population.w * (0.5 + 0.5 * sin(tau * (props.appearance.x + look.z)));
    float ramp = max(1.0, target_count * 0.05);
    float fade = min(1.0, (target_count - input.a_slot) / ramp);
    float2 corner = float2(input.a_corner);
    output.position = float4(center + corner * extent * size, 0.0, 1.0);
    output.uv = corner * float2(1.0, -1.0);
    output.color = props.color * (light * pulse * fade);
    return output;
}
