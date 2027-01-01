use mln_engine::shaders::terrain::hlsl::GROUND_HEIGHT;
use mln_gfx::shaders::source::HlslSource;

pub(crate) const VERTEX_TEXEL: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float4 color : TEXCOORD0;
};
"
    ),
    vertex: &[mln_gfx::minify_hlsl!(
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.color = image_texture.Load(int3(int2(input.a_pos_texel.zw), 0));
    output.position = float4(float2(input.a_pos_texel.xy), 0.0, 1.0);
    return output;
}
"
    )],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
float4 main(Varyings input) : SV_Target {
    return input.color;
}
"
    )],
};

pub(crate) const TERRAIN_PROBE: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    nointerpolation float height : TEXCOORD0;
};
"
    ),
    vertex: &[
        GROUND_HEIGHT,
        mln_gfx::minify_hlsl!(
            r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.height = ground_height(input.a_pos.zw, input.a_dem_coords);
    output.position = float4(input.a_pos.xy, 0.0, 1.0);
    return output;
}
"
        ),
    ],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
float4 main(Varyings input) : SV_Target {
    // Preserve the exact height bits through the RGBA8 readback.
    uint bits = asuint(input.height);
    uint4 bytes = uint4(bits, bits >> 8u, bits >> 16u, bits >> 24u) & (uint4)255u;
    return float4(bytes) / 255.0;
}
"
    )],
};

pub(crate) const DEPTH_COMPARE: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};
"
    ),
    vertex: &[mln_gfx::minify_hlsl!(
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.uv = input.a_pos_uv.zw;
    output.position = float4(input.a_pos_uv.xy, 0.0, 1.0);
    return output;
}
"
    )],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
float4 main(Varyings input) : SV_Target {
    float lit = shadow_texture.SampleCmpLevelZero(shadow_sampler, input.uv, 0.5);
    return float4(lit, lit, lit, 1.0);
}
"
    )],
};
