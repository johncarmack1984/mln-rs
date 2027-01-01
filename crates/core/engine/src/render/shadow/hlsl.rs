use mln_gfx::shaders::source::HlslSource;

pub const SHADOW_PROJECT: &str = mln_gfx::minify_hlsl!(
    r"
float3 shadow_coord_3d(
    float2 pos,
    float elevation,
    float4 shadow_flat,
    float4 shadow_flat_z,
    float3 shadow_globe_origin,
    float3 shadow_globe_r0,
    float3 shadow_globe_r1,
    float3 shadow_globe_r2
) {
#ifdef PROJECTION_GLOBE
    float3 sphere_offset = projectToSphere(pos + MLN_PROJECTION.translate, pos);
    float3 elevated_offset = sphere_offset + (MLN_PROJECTION.anchor.xyz + sphere_offset) * (elevation / GLOBE_RADIUS);
    float3 globe_pos = shadow_globe_origin + float3(
        dot(shadow_globe_r0, elevated_offset),
        dot(shadow_globe_r1, elevated_offset),
        dot(shadow_globe_r2, elevated_offset)
    );
    if (MLN_PROJECTION.projection_transition > 0.999) {
        return globe_pos;
    }
    float3 flat_pos = float3(
        shadow_flat.x + dot(pos, shadow_flat.zw),
        shadow_flat.y + (pos.y * shadow_flat.z - pos.x * shadow_flat.w) * shadow_flat_z.x + shadow_flat_z.y * elevation,
        shadow_flat_z.w + shadow_flat_z.z * elevation
    );
    return lerp(flat_pos, globe_pos, MLN_PROJECTION.projection_transition);
#else
    return float3(
        shadow_flat.x + dot(pos, shadow_flat.zw),
        shadow_flat.y + (pos.y * shadow_flat.z - pos.x * shadow_flat.w) * shadow_flat_z.x + shadow_flat_z.y * elevation,
        shadow_flat_z.w + shadow_flat_z.z * elevation
    );
#endif
}
"
);

pub const SHADOW_SAMPLE: &str = mln_gfx::minify_hlsl!(mln_plugin::shadow_sample_hlsl_body!());

pub(crate) const GROUND_SHADOW: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float3 shadow_coord : TEXCOORD0;
#ifdef PROJECTION_GLOBE
    float3 globe_normal : TEXCOORD1;
#endif
};
"
    ),
    vertex: &[
        SHADOW_PROJECT,
        mln_gfx::minify_hlsl!(
            r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    float2 pos = float2(input.a_pos);
    output.position = projectTileFor3D(pos, 0.0);
    output.shadow_coord = shadow_coord_3d(
        pos,
        0.0,
        drawableVector[ubo_index].shadow_flat,
        props.shadow_flat_z,
        drawableVector[ubo_index].shadow_globe.xyz,
        props.shadow_globe_row0.xyz,
        props.shadow_globe_row1.xyz,
        props.shadow_globe_row2.xyz
    );
#ifdef PROJECTION_GLOBE
    output.globe_normal = globeSurfaceNormal(pos, pos);
#endif
    return output;
}
"
        ),
    ],
    fragment: &[
        SHADOW_SAMPLE,
        mln_gfx::minify_hlsl!(
            r"
float4 main(Varyings input) : SV_Target {
#ifdef PROJECTION_GLOBE
    float daylight = smoothstep(0.0, 0.15, mln_globe_ndotl(input.globe_normal));
#else
    float daylight = 1.0;
#endif
    float occluded = shadow_occluded(input.shadow_coord, props.shadow_params.w, props.shadow_filter.x, daylight > 0.0, false) * daylight;
    float3 factor = (float3)1.0 - props.shadow_params.rgb * occluded;
    return float4(factor, 1.0);
}
"
        ),
    ],
};
