float4 main(Varyings input) : SV_Target {
    float4 fragColor = 0;
    float4 base = props.color;
    if (props.axis.z != 0.0) {
        float t = 0.5 + dot(input.local_pos, props.axis.xy);
        if (props.axis.z == 2.0) {
            t = length(input.local_pos * props.axis.xy);
        }
        base = lerp(base, props.end_color, clamp((t - props.axis.w) * props.params.x, 0.0, 1.0));
    }
    if (props.params.y == 0.0) {
        fragColor = base;
        return fragColor;
    }
    float3 dir = normalize(input.ray);
    float lon = 0.0;
    if (dir.x != 0.0 || dir.z != 0.0) {
        lon = atan2(dir.x, dir.z);
    }
    float lat = asin(clamp(dir.y, -1.0, 1.0));
    float2 uv = float2(0.5 + lon / 6.28318530718, 0.5 - lat / 3.14159265359);
    float4 sky = sky_tex_texture.SampleLevel(sky_tex_sampler, uv, 0.0) * props.params.y;
    fragColor = sky + (1.0 - sky.a) * base;
    return fragColor;
}
