pub(crate) const DEBUG_OVERLAYS: mln_plugin::HlslSource<'static> = mln_plugin::HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float4 color : TEXCOORD0;
};
",
    vertex: r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    // `units_to_pixels` is half the view's size in logical pixels, its y
    // negated: down the view is down clip space.
    output.position = float4(input.a_pos / paintParams.units_to_pixels + float2(-1.0, 1.0), 0.0, 1.0);
    output.color = input.a_color;
    return output;
}
",
    fragment: r"
float4 main(Varyings input) : SV_Target {
    return input.color;
}
",
};
