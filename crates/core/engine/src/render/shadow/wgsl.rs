//! WGSL snippets and shaders for shadow projection, sampling, and ground shadow
//! rendering.

use mln_gfx::shaders::source::WgslSource;
use mln_plugin::shadow_sample_wgsl_body;

/// Unconditional vertex-stage WGSL helper `shadow_coord_3d` projecting a
/// tile-space point `(pos, elevation)` into shadow-map `(u, v, depth)`
/// coordinates using the compact per-tile + per-frame affine representation.
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_wgsl_project_body {
    () => {
        r"
fn shadow_coord_3d(
    pos: vec2<f32>,
    elevation: f32,
    shadow_flat: vec4<f32>,
    shadow_flat_z: vec4<f32>,
    shadow_globe_origin: vec3<f32>,
    shadow_globe_r0: vec3<f32>,
    shadow_globe_r1: vec3<f32>,
    shadow_globe_r2: vec3<f32>,
    projection: ProjectionUBO,
) -> vec3<f32> {
#ifdef PROJECTION_GLOBE
    let sphere_offset = projectToSphere(pos + projection.translate, pos, projection);
    let elevated_offset = globeElevate(sphere_offset, elevation, projection);
    let globe_pos = shadow_globe_origin + vec3<f32>(
        dot(shadow_globe_r0, elevated_offset),
        dot(shadow_globe_r1, elevated_offset),
        dot(shadow_globe_r2, elevated_offset),
    );
    if (projection.projection_transition > 0.999) {
        return globe_pos;
    }
    let flat_pos = vec3<f32>(
        shadow_flat.x + dot(pos, shadow_flat.zw),
        shadow_flat.y + (pos.y * shadow_flat.z - pos.x * shadow_flat.w) * shadow_flat_z.x + shadow_flat_z.y * elevation,
        shadow_flat_z.w + shadow_flat_z.z * elevation,
    );
    return mix(flat_pos, globe_pos, projection.projection_transition);
#else
    return vec3<f32>(
        shadow_flat.x + dot(pos, shadow_flat.zw),
        shadow_flat.y + (pos.y * shadow_flat.z - pos.x * shadow_flat.w) * shadow_flat_z.x + shadow_flat_z.y * elevation,
        shadow_flat_z.w + shadow_flat_z.z * elevation,
    );
#endif
}
"
    };
}

/// Vertex-stage WGSL helper `shadow_coord_3d` guarded by `#ifdef SHADOWS`.
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_wgsl_project {
    () => {
        concat!("\n#ifdef SHADOWS", $crate::shadow_wgsl_project_body!(), "#endif\n")
    };
}

/// Fragment-stage WGSL helper `shadow_occluded` guarded by `#ifdef SHADOWS`.
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_wgsl_sample {
    () => {
        concat!("\n#ifdef SHADOWS", $crate::__private::mln_plugin::shadow_sample_wgsl_body!(), "#endif\n")
    };
}

/// Engine ground-shadow pass over flat Mercator and globe surfaces.
pub(crate) const GROUND_SHADOW: WgslSource = mln_gfx::minify_wgsl_source!(WgslSource {
    vertex: Some(concat!(
        crate::shadow_wgsl_project_body!(),
        r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) shadow_coord: vec3<f32>,
#ifdef PROJECTION_GLOBE
    @location(1) globe_normal: vec3<f32>,
#endif
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    let drawable = drawableVector[globalIndex.value];
    let projection = projectionVector[globalIndex.value];
    let pos = vec2<f32>(in.pos);
    var out: VertexOutput;
    out.position = projectTileFor3D(pos, 0.0, projection);
    out.shadow_coord = shadow_coord_3d(
        pos,
        0.0,
        drawable.shadow_flat,
        props.shadow_flat_z,
        drawable.shadow_globe.xyz,
        props.shadow_globe_row0.xyz,
        props.shadow_globe_row1.xyz,
        props.shadow_globe_row2.xyz,
        projection,
    );
#ifdef PROJECTION_GLOBE
    out.globe_normal = globeSurfaceNormal(pos, pos, projection);
#endif
    return out;
}
"
    )),
    fragment: Some(concat!(
        shadow_sample_wgsl_body!(),
        r"
struct FragmentInput {
    @location(0) shadow_coord: vec3<f32>,
#ifdef PROJECTION_GLOBE
    @location(1) globe_normal: vec3<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
#ifdef PROJECTION_GLOBE
    let daylight = smoothstep(0.0, 0.15, mln_globe_ndotl(in.globe_normal));
#else
    let daylight = 1.0;
#endif
    let occluded = shadow_occluded(in.shadow_coord, props.shadow_params.w, props.shadow_filter.x, daylight > 0.0, false) * daylight;
    let factor = vec3<f32>(1.0) - props.shadow_params.rgb * occluded;
    return vec4<f32>(factor, 1.0);
}
"
    )),
    prelude: None,
});
