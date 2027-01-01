//! GLSL (Vulkan, OpenGL, and OpenGL ES) snippets and shaders for shadow
//! projection, sampling, and ground shadow rendering.

use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSource};
use mln_plugin::shadow_sample_glsl_body;

/// Unconditional vertex-stage GLSL helper `shadow_coord_3d` projecting a
/// tile-space point `(pos, elevation)` into shadow-map `(u, v, depth)`
/// coordinates using the compact per-tile + per-frame affine representation.
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_glsl_project_body {
    () => {
        r"
highp vec3 shadow_coord_3d(
    highp vec2 pos,
    highp float elevation,
    highp vec4 shadow_flat,
    highp vec4 shadow_flat_z,
    highp vec3 shadow_globe_origin,
    highp vec3 shadow_globe_r0,
    highp vec3 shadow_globe_r1,
    highp vec3 shadow_globe_r2
) {
#ifdef PROJECTION_GLOBE
    highp vec3 sphere_offset = projectToSphere(pos + MLN_PROJECTION_translate, pos);
    highp vec3 elevated_offset = sphere_offset + (MLN_PROJECTION_anchor.xyz + sphere_offset) * (elevation / GLOBE_RADIUS);
    highp vec3 globe_pos = shadow_globe_origin + vec3(
        dot(shadow_globe_r0, elevated_offset),
        dot(shadow_globe_r1, elevated_offset),
        dot(shadow_globe_r2, elevated_offset)
    );
    if (MLN_PROJECTION_projection_transition > 0.999) {
        return globe_pos;
    }
    highp vec3 flat_pos = vec3(
        shadow_flat.x + dot(pos, shadow_flat.zw),
        shadow_flat.y + (pos.y * shadow_flat.z - pos.x * shadow_flat.w) * shadow_flat_z.x + shadow_flat_z.y * elevation,
        shadow_flat_z.w + shadow_flat_z.z * elevation
    );
    return mix(flat_pos, globe_pos, MLN_PROJECTION_projection_transition);
#else
    return vec3(
        shadow_flat.x + dot(pos, shadow_flat.zw),
        shadow_flat.y + (pos.y * shadow_flat.z - pos.x * shadow_flat.w) * shadow_flat_z.x + shadow_flat_z.y * elevation,
        shadow_flat_z.w + shadow_flat_z.z * elevation
    );
#endif
}
"
    };
}

/// Vertex-stage GLSL helper `shadow_coord_3d` guarded by `#ifdef SHADOWS`.
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_glsl_project {
    () => {
        concat!("\n#ifdef SHADOWS", $crate::shadow_glsl_project_body!(), "#endif\n")
    };
}

/// Fragment-stage GLSL helper `shadow_occluded` guarded by `#ifdef SHADOWS`.
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_glsl_sample {
    () => {
        concat!("\n#ifdef SHADOWS", $crate::__private::mln_plugin::shadow_sample_glsl_body!(), "#endif\n")
    };
}

/// Engine ground-shadow pass over flat Mercator and globe surfaces.
pub(crate) const GROUND_SHADOW: GlslSource = GlslSource {
    vertex: concat!(
        crate::shadow_glsl_project_body!(),
        r"
MLN_LOC(0) out highp vec3 v_shadow_coord;
#ifdef PROJECTION_GLOBE
MLN_LOC(1) out highp vec3 v_globe_normal;
#endif

void main() {
    highp vec2 pos = vec2(a_pos);
    gl_Position = projectTileFor3D(pos, 0.0);
#ifdef PROJECTION_GLOBE
    v_globe_normal = globeSurfaceNormal(pos, pos);
#endif
    v_shadow_coord = shadow_coord_3d(
        pos,
        0.0,
        MLN_drawableVector_shadow_flat,
        props.shadow_flat_z,
        MLN_drawableVector_shadow_globe.xyz,
        props.shadow_globe_row0.xyz,
        props.shadow_globe_row1.xyz,
        props.shadow_globe_row2.xyz
    );
}
"
    ),
    fragment: concat!(
        shadow_sample_glsl_body!(),
        r"
MLN_LOC(0) in highp vec3 v_shadow_coord;
#ifdef PROJECTION_GLOBE
MLN_LOC(1) in highp vec3 v_globe_normal;
#endif

void main() {
#ifdef PROJECTION_GLOBE
    highp float daylight = smoothstep(0.0, 0.15, mln_globe_ndotl(v_globe_normal));
#else
    highp float daylight = 1.0;
#endif
    highp float occluded = shadow_occluded(v_shadow_coord, props.shadow_params.w, props.shadow_filter.x, daylight > 0.0, false) * daylight;
    highp vec3 factor = vec3(1.0) - props.shadow_params.rgb * occluded;
    fragColor = vec4(factor, 1.0);
}
"
    ),
};

pub(crate) const GROUND_SHADOW_ES: GlslEsSource = mln_gfx::glsl_es_source!(GROUND_SHADOW, &GlslEsDeclarations::DEFAULT);
