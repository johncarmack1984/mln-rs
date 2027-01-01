//! MSL snippets and shaders for shadow projection, sampling, and ground shadow
//! rendering.

use mln_gfx::shaders::source::MslSource;
use mln_plugin::shadow_sample_msl_body;

/// Unconditional vertex-stage MSL helper `shadow_coord_3d` projecting a
/// tile-space point `(pos, elevation)` into shadow-map `(u, v, depth)`
/// coordinates using the compact per-tile + per-frame affine representation.
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_msl_project_body {
    () => {
        r"
static float3 shadow_coord_3d(
    float2 pos,
    float elevation,
    float4 shadow_flat,
    float4 shadow_flat_z,
    float3 shadow_globe_origin,
    float3 shadow_globe_r0,
    float3 shadow_globe_r1,
    float3 shadow_globe_r2,
    device const ProjectionUBO& projection
) {
#if defined(PROJECTION_GLOBE)
    const float3 sphere_offset = projectToSphere(pos + projection.translate, pos, projection);
    const float3 elevated_offset = globeElevate(sphere_offset, elevation, projection);
    const float3 globe_pos = shadow_globe_origin + float3(
        dot(shadow_globe_r0, elevated_offset),
        dot(shadow_globe_r1, elevated_offset),
        dot(shadow_globe_r2, elevated_offset)
    );
    if (projection.projection_transition > 0.999) {
        return globe_pos;
    }
    const float3 flat_pos = float3(
        shadow_flat.x + dot(pos, shadow_flat.zw),
        shadow_flat.y + (pos.y * shadow_flat.z - pos.x * shadow_flat.w) * shadow_flat_z.x + shadow_flat_z.y * elevation,
        shadow_flat_z.w + shadow_flat_z.z * elevation
    );
    return mix(flat_pos, globe_pos, projection.projection_transition);
#else
    return float3(
        shadow_flat.x + dot(pos, shadow_flat.zw),
        shadow_flat.y + (pos.y * shadow_flat.z - pos.x * shadow_flat.w) * shadow_flat_z.x + shadow_flat_z.y * elevation,
        shadow_flat_z.w + shadow_flat_z.z * elevation
    );
#endif
}
"
    };
}

/// Vertex-stage MSL helper `shadow_coord_3d` guarded by `#if defined(SHADOWS)`.
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_msl_project {
    () => {
        concat!("\n#if defined(SHADOWS)", $crate::shadow_msl_project_body!(), "#endif\n")
    };
}

/// Fragment-stage MSL helper `shadow_occluded` guarded by `#if defined(SHADOWS)`.
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_msl_sample {
    () => {
        concat!("\n#if defined(SHADOWS)", $crate::__private::mln_plugin::shadow_sample_msl_body!(), "#endif\n")
    };
}

/// Engine ground-shadow pass over flat Mercator and globe surfaces.
pub(crate) const GROUND_SHADOW: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: "vertexMain",
    fragment_main_function: "fragmentMain",
    source: concat!(
        crate::shadow_msl_project_body!(),
        shadow_sample_msl_body!(),
        r"
struct FragmentStage {
    float4 position [[position, invariant]];
    float3 shadow_coord;
#ifdef PROJECTION_GLOBE
    float3 globe_normal;
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    device const GroundShadowDrawableUBO& drawable = drawableVector[uboIndex];
    device const ProjectionUBO& projection = projectionVector[uboIndex];
    const float2 pos = float2(vertx.pos);
    return {
        .position = projectTileFor3D(pos, 0.0, projection),
        .shadow_coord = shadow_coord_3d(
            pos,
            0.0,
            drawable.shadow_flat,
            props.shadow_flat_z,
            drawable.shadow_globe.xyz,
            props.shadow_globe_row0.xyz,
            props.shadow_globe_row1.xyz,
            props.shadow_globe_row2.xyz,
            projection
        ),
#ifdef PROJECTION_GLOBE
        .globe_normal = globeSurfaceNormal(pos, pos, projection),
#endif
    };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
#ifdef PROJECTION_GLOBE
    const float daylight = smoothstep(0.0, 0.15, mln_globe_ndotl(in.globe_normal, paintParams));
#else
    const float daylight = 1.0;
#endif
    const float occluded = shadow_occluded(in.shadow_coord, props.shadow_params.w, props.shadow_filter.x, daylight > 0.0, false, shadow_map, shadow_map_sampler) * daylight;
    const float3 factor = float3(1.0) - props.shadow_params.rgb * occluded;
    return half4(half3(factor), 1.0h);
}
"
    ),
    fast_math: true,
});
