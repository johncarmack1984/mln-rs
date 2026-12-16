struct FragmentStage {
    float4 position [[position, invariant]];
    float2 point;
    float3 ray;
};

FragmentStage vertex vertexMain(VertexStage in [[stage_in]] MLN_VERTEX_BINDINGS) {
    float2 corner = float2(in.corner);
    float3 ray = (props.rays * float4(corner, 1.0, 0.0)).xyz;
    return { float4(corner, 0.0, 1.0), corner, ray };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    float4 base = props.color;
    if (props.axis.z != 0.0) {
        float t = 0.5 + dot(in.point, props.axis.xy);
        if (props.axis.z == 2.0) {
            t = length(in.point * props.axis.xy);
        }
        base = mix(base, props.end_color, clamp((t - props.axis.w) * props.params.x, 0.0, 1.0));
    }
    if (props.params.y == 0.0) {
        return half4(base);
    }
    float3 dir = normalize(in.ray);
    float lon = 0.0;
    if (dir.x != 0.0 || dir.z != 0.0) {
        lon = atan2(dir.x, dir.z);
    }
    float lat = asin(clamp(dir.y, -1.0, 1.0));
    float2 uv = float2(0.5 + lon / 6.28318530718, 0.5 - lat / 3.14159265359);
    float4 sky = sky_tex.sample(sky_tex_sampler, uv, level(0.0)) * props.params.y;
    return half4(sky + (1.0 - sky.a) * base);
}
