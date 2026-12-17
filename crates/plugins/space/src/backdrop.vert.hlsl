Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.local_pos = float2(input.a_corner);
    output.ray = (mul(props.rays, float4(output.local_pos, 1.0, 0.0))).xyz;
    output.position = float4(output.local_pos, 0.0, 1.0);
    return output;
}
