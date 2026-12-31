Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    float2 corner = float2(input.a_corner);
    output.uv = float2(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5);
    output.position = float4(corner, 0.0, 1.0);
    return output;
}
