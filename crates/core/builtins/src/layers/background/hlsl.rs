use mln_gfx::shaders::source::HlslSource;

use crate::layers::pattern::HLSL_PATTERN_POS;

pub(crate) const BACKGROUND: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
#ifdef PROJECTION_GLOBE
    float3 globe_normal : TEXCOORD0;
#endif
};
"
    ),
    vertex: &[mln_gfx::minify_hlsl!(
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.position = projectTile(float2(input.a_pos), float2(input.a_pos));
#ifdef PROJECTION_GLOBE
    output.globe_normal = globeSurfaceNormal(float2(input.a_pos), float2(input.a_pos));
#endif
    return output;
}
"
    )],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
float4 main(Varyings input) : SV_Target {
#ifdef PROJECTION_GLOBE
    float ndotl = mln_globe_ndotl(input.globe_normal);
#else
    float ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog(mln_light(props.color * props.opacity, ndotl, props.lighting_mix), input.position);
}
"
    )],
};

pub(crate) const BACKGROUND_PATTERN: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float2 pos_a : TEXCOORD0;
    float2 pos_b : TEXCOORD1;
#ifdef PROJECTION_GLOBE
    float3 globe_normal : TEXCOORD2;
#endif
};
"
    ),
    vertex: &[
        HLSL_PATTERN_POS,
        mln_gfx::minify_hlsl!(
            r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.pos_a = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper,
                              drawableVector[ubo_index].pixel_coord_lower,
                              props.scale_a * props.pattern_size_a,
                              drawableVector[ubo_index].tile_units_to_pixels,
                              float2(input.a_pos));
    output.pos_b = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper,
                              drawableVector[ubo_index].pixel_coord_lower,
                              props.scale_b * props.pattern_size_b,
                              drawableVector[ubo_index].tile_units_to_pixels,
                              float2(input.a_pos));

    output.position = projectTile(float2(input.a_pos), float2(input.a_pos));
#ifdef PROJECTION_GLOBE
    output.globe_normal = globeSurfaceNormal(float2(input.a_pos), float2(input.a_pos));
#endif
    return output;
}
"
        ),
    ],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
float4 main(Varyings input) : SV_Target {
    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color1 = (float4)0.0;
    if (props.mix < 1.0) {
        float2 imagecoord = modulo(input.pos_a, 1.0);
        float2 pos = atlas_pos(props.pattern_tl_a / props.texsize, (props.pattern_br_a - props.pattern_tl_a) / props.texsize * imagecoord);
        color1 = image_texture.Sample(image_sampler, pos);
    }
    float4 color2 = (float4)0.0;
    if (props.mix > 0.0) {
        float2 imagecoord_b = modulo(input.pos_b, 1.0);
        float2 pos2 = atlas_pos(props.pattern_tl_b / props.texsize, (props.pattern_br_b - props.pattern_tl_b) / props.texsize * imagecoord_b);
        color2 = image_texture.Sample(image_sampler, pos2);
    }

#ifdef PROJECTION_GLOBE
    float ndotl = mln_globe_ndotl(input.globe_normal);
#else
    float ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog(mln_light(lerp(color1, color2, props.mix) * props.opacity, ndotl, props.lighting_mix), input.position);
}
"
    )],
};
