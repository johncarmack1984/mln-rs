//! The MSL of the backgrounds' programs.

use mln_gfx::shaders::source::MslSource;

use crate::layers::pattern::MSL_PATTERN_POS;

pub(crate) const BACKGROUND_PATTERN: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: &[
        MSL_PATTERN_POS,
        mln_gfx::minify_msl!(
            r"

struct FragmentStage {
    float4 position [[position, invariant]];
    float2 pos_a;
    float2 pos_b;
#if defined(PROJECTION_GLOBE)
    float3 globe_normal;
#endif
};

FragmentStage vertex vertexMain(VertexStage in [[stage_in]] MLN_VERTEX_BINDINGS) {

    device const BackgroundPatternDrawableUBO& drawable = drawableVector[uboIndex];

    const float2 pos = float2(in.pos);
    const float2 pos_a = get_pattern_pos(drawable.pixel_coord_upper,
                                         drawable.pixel_coord_lower,
                                         props.scale_a * props.pattern_size_a,
                                         drawable.tile_units_to_pixels,
                                         pos);
    const float2 pos_b = get_pattern_pos(drawable.pixel_coord_upper,
                                         drawable.pixel_coord_lower,
                                         props.scale_b * props.pattern_size_b,
                                         drawable.tile_units_to_pixels,
                                         pos);
    return {
        .position = projectTile(float2(in.pos.xy), float2(in.pos.xy), projectionVector[uboIndex]),
        .pos_a = pos_a,
        .pos_b = pos_b,
#if defined(PROJECTION_GLOBE)
        .globe_normal = globeSurfaceNormal(pos, pos, projectionVector[uboIndex]),
#endif
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    const float2 texsize = props.texsize;
    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color1 = float4(0.0);
    if (props.mix < 1.0) {
        const float2 imagecoord = glMod(float2(in.pos_a), 1.0);
        const float2 pos = atlas_pos(props.pattern_tl_a / texsize, (props.pattern_br_a - props.pattern_tl_a) / texsize * imagecoord);
        color1 = image.sample(image_sampler, pos);
    }
    float4 color2 = float4(0.0);
    if (props.mix > 0.0) {
        const float2 imagecoord_b = glMod(float2(in.pos_b), 1.0);
        const float2 pos2 = atlas_pos(props.pattern_tl_b / texsize, (props.pattern_br_b - props.pattern_tl_b) / texsize * imagecoord_b);
        color2 = image.sample(image_sampler, pos2);
    }

#if defined(PROJECTION_GLOBE)
    const float ndotl = mln_globe_ndotl(in.globe_normal, paintParams);
#else
    const float ndotl = paintParams.light_ambient.w;
#endif
    return half4(mln_fog_at(mln_light(float4(mix(color1, color2, props.mix) * props.opacity), ndotl, props.lighting_mix, paintParams), in.position.w, in.position.xy, paintParams));
}
"
        ),
    ],
    fast_math: true,
};

pub(crate) const BACKGROUND: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: &[mln_gfx::minify_msl!(
        r"

struct FragmentStage {
    float4 position [[position, invariant]];
#if defined(PROJECTION_GLOBE)
    float3 globe_normal;
#endif
};

FragmentStage vertex vertexMain(VertexStage in [[stage_in]] MLN_VERTEX_BINDINGS) {
    return {
        .position = projectTile(float2(in.pos.xy), float2(in.pos.xy), projectionVector[uboIndex]),
#if defined(PROJECTION_GLOBE)
        .globe_normal = globeSurfaceNormal(float2(in.pos.xy), float2(in.pos.xy), projectionVector[uboIndex]),
#endif
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
#if defined(PROJECTION_GLOBE)
    const float ndotl = mln_globe_ndotl(in.globe_normal, paintParams);
#else
    const float ndotl = paintParams.light_ambient.w;
#endif
    return half4(mln_fog_at(mln_light(float4(props.color * props.opacity), ndotl, props.lighting_mix, paintParams), in.position.w, in.position.xy, paintParams));
}
"
    )],
    fast_math: true,
};
