//! Shader helpers for plugin layers.
//!
//! # Fog
//!
//! Fragment shaders that read [paint parameters](crate::program::ProgramDesc::paint_params)
//! can call `mln_fog(color, inv_w)` on a premultiplied output color. Pass
//! reciprocal clip `w` from the fragment position's `w` in WGSL, GLSL and
//! MSL. MSL also takes `paintParams` as the third argument. In HLSL pass
//! the whole `SV_Position` vector so the helper takes the reciprocal.
//!
//! Screen-space billboards pass the anchor's reciprocal clip `w` as a
//! scalar in every language. Fog preserves alpha. It is disabled in terrain
//! drapes because the surface applies it when sampling them.
//!
//! Shader helpers require a host that provides them. The plugin ABI version
//! covers the wire format, not the shader prelude.

/// WGSL `ground_visibility(clip, view_height)` helper guarded by `#ifdef TERRAIN`.
///
/// Requires a `ground_depth` texel-read texture binding declared for `Variants::Standing`.
pub const GROUND_VISIBILITY_WGSL: &str = crate::terrain_wgsl_ground_visibility!();

#[doc(hidden)]
#[macro_export]
macro_rules! terrain_wgsl_ground_visibility {
    () => {
        r"
#ifdef TERRAIN
fn ground_depth_at(pos: vec2<f32>) -> f32 {
    let size = vec2<i32>(textureDimensions(ground_depth));
    let texel = clamp(vec2<i32>(floor(pos * vec2<f32>(size))), vec2<i32>(0), size - 1);
    let bytes = vec4<u32>(round(textureLoad(ground_depth, texel, 0) * 255.0));
    return bitcast<f32>(bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u));
}

fn ground_depth_opacity(ndc: vec2<f32>, w: f32, depth_factor: f32) -> f32 {
    if (any(abs(ndc) > vec2<f32>(1.0))) {
        return 1.0;
    }
    let pos = (vec2<f32>(ndc.x, -ndc.y) * 0.5 + 0.5);
    let ground = ground_depth_at(pos);
    if (!(ground > 0.0)) {
        return 1.0;
    }
    let d = depth_factor * (1.0 / w - 1.0 / ground) + 0.0001;
    return 1.0 - clamp(-500.0 * d, 0.0, 1.0);
}

fn ground_visibility(clip: vec4<f32>, view_height: f32) -> f32 {
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let ndc = clip.xy / clip.w;
    let depth_factor = view_height / 25.0;
    let visibility = ground_depth_opacity(ndc, clip.w, depth_factor);
    if (visibility > 0.95) {
        return 1.0;
    }
    return (visibility + ground_depth_opacity(ndc + vec2<f32>(0.0, 0.01), clip.w, depth_factor)) / 2.0;
}
#endif
"
    };
}

/// MSL `ground_visibility(clip, view_height, depth)` helper guarded by `#if defined(TERRAIN)`.
///
/// Requires a `ground_depth` texel-read texture binding declared for `Variants::Standing`.
pub const GROUND_VISIBILITY_MSL: &str = crate::terrain_msl_ground_visibility!();

#[doc(hidden)]
#[macro_export]
macro_rules! terrain_msl_ground_visibility {
    () => {
        r"
#if defined(TERRAIN)
static float ground_depth_at(float2 pos, texture2d<float, access::read> depth) {
    const int2 size = int2(int(depth.get_width()), int(depth.get_height()));
    const int2 texel = clamp(int2(floor(pos * float2(size))), int2(0), size - 1);
    const uint4 bytes = uint4(round(depth.read(uint2(texel)) * 255.0));
    return as_type<float>(bytes.x | (bytes.y << 8) | (bytes.z << 16) | (bytes.w << 24));
}

static float ground_depth_opacity(float2 ndc, float w, float depth_factor, texture2d<float, access::read> depth) {
    if (any(abs(ndc) > float2(1.0))) {
        return 1.0;
    }
    const float2 pos = (float2(ndc.x, -ndc.y) * 0.5 + 0.5);
    const float ground = ground_depth_at(pos, depth);
    if (!(ground > 0.0)) {
        return 1.0;
    }
    const float d = depth_factor * (1.0 / w - 1.0 / ground) + 0.0001;
    return 1.0 - clamp(-500.0 * d, 0.0, 1.0);
}

static float ground_visibility(float4 clip, float view_height, texture2d<float, access::read> depth) {
    if (clip.w <= 0.0) {
        return 1.0;
    }
    const float2 ndc = clip.xy / clip.w;
    const float depth_factor = view_height / 25.0;
    const float visibility = ground_depth_opacity(ndc, clip.w, depth_factor, depth);
    if (visibility > 0.95) {
        return 1.0;
    }
    return (visibility + ground_depth_opacity(ndc + float2(0.0, 0.01), clip.w, depth_factor, depth)) / 2.0;
}
#endif
"
    };
}

/// GLSL / GLSL ES `ground_visibility(clip, view_height)` helper guarded by `#ifdef TERRAIN`.
///
/// Requires a `ground_depth` texel-read texture binding declared for `Variants::Standing`.
pub const GROUND_VISIBILITY_GLSL: &str = crate::terrain_glsl_ground_visibility!();

#[doc(hidden)]
#[macro_export]
macro_rules! terrain_glsl_ground_visibility {
    () => {
        r"
#ifdef TERRAIN
highp float ground_depth_at(highp vec2 pos) {
    ivec2 size = textureSize(u_ground_depth, 0);
    ivec2 texel = clamp(ivec2(floor(pos * vec2(size))), ivec2(0), size - 1);
    highp uvec4 bytes = uvec4(round(texelFetch(u_ground_depth, texel, 0) * 255.0));
    return uintBitsToFloat(bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u));
}

highp float ground_depth_opacity(highp vec2 ndc, highp float w, highp float depth_factor) {
    if (any(greaterThan(abs(ndc), vec2(1.0)))) {
        return 1.0;
    }
#ifdef MLN_GL
    highp vec2 pos = (ndc * 0.5 + 0.5);
#else
    highp vec2 pos = (vec2(ndc.x, -ndc.y) * 0.5 + 0.5);
#endif
    highp float ground = ground_depth_at(pos);
    if (!(ground > 0.0)) {
        return 1.0;
    }
    highp float d = depth_factor * (1.0 / w - 1.0 / ground) + 0.0001;
    return 1.0 - clamp(-500.0 * d, 0.0, 1.0);
}

highp float ground_visibility(highp vec4 clip, highp float view_height) {
    if (clip.w <= 0.0) {
        return 1.0;
    }
    highp vec2 ndc = clip.xy / clip.w;
    highp float depth_factor = view_height / 25.0;
    highp float visibility = ground_depth_opacity(ndc, clip.w, depth_factor);
    if (visibility > 0.95) {
        return 1.0;
    }
    return (visibility + ground_depth_opacity(ndc + vec2(0.0, 0.01), clip.w, depth_factor)) / 2.0;
}
#endif
"
    };
}

/// Shader `#define` flag enabling directional shadow-map sampling.
pub const SHADOWS_DEFINE: &str = "SHADOWS";

/// Unconditional WGSL `shadow_occluded(coord, bias)` helper body (shared with
/// `mln-engine`).
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_sample_wgsl_body {
    () => {
        r"
fn shadow_occluded(coord: vec3<f32>, bias: f32) -> f32 {
    let in_bounds = coord.x > 0.0 && coord.x < 1.0
        && coord.y > 0.0 && coord.y < 1.0
        && coord.z > 0.0 && coord.z < 1.0;
    let edge = min(min(coord.x, 1.0 - coord.x), min(coord.y, 1.0 - coord.y));
    let border_fade = smoothstep(0.0, 0.06, edge);
    let ref_z = clamp(coord.z - bias, 0.0, 1.0);
    let uv = clamp(coord.xy, vec2<f32>(0.0), vec2<f32>(1.0));
    let lit = textureSampleCompareLevel(shadow_map, shadow_map_sampler, uv, ref_z);
    return select(0.0, (1.0 - lit) * border_fade, in_bounds);
}
"
    };
}

/// WGSL `shadow_occluded(coord, bias)` fragment helper guarded by `#ifdef SHADOWS`.
///
/// Requires a `shadow_map` depth-compare texture binding declared for `Variants::Defined("SHADOWS")`.
pub const SHADOW_SAMPLE_WGSL: &str = concat!("\n#ifdef SHADOWS", shadow_sample_wgsl_body!(), "#endif\n");

/// Unconditional MSL `shadow_occluded(coord, bias, map, map_sampler)` helper
/// body (shared with `mln-engine`).
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_sample_msl_body {
    () => {
        r"
static float shadow_occluded(
    float3 coord,
    float bias,
    depth2d<float, access::sample> map,
    sampler map_sampler
) {
    const bool in_bounds = coord.x > 0.0 && coord.x < 1.0
        && coord.y > 0.0 && coord.y < 1.0
        && coord.z > 0.0 && coord.z < 1.0;
    const float edge = min(min(coord.x, 1.0 - coord.x), min(coord.y, 1.0 - coord.y));
    const float border_fade = smoothstep(0.0, 0.06, edge);
    const float ref_z = clamp(coord.z - bias, 0.0, 1.0);
    const float2 uv = clamp(coord.xy, float2(0.0), float2(1.0));
    const float lit = map.sample_compare(map_sampler, uv, ref_z);
    return in_bounds ? (1.0 - lit) * border_fade : 0.0;
}
"
    };
}

/// MSL `shadow_occluded(coord, bias, map, map_sampler)` fragment helper guarded by `#if defined(SHADOWS)`.
pub const SHADOW_SAMPLE_MSL: &str = concat!("\n#if defined(SHADOWS)", shadow_sample_msl_body!(), "#endif\n");

/// Unconditional GLSL / GLSL ES `shadow_occluded(coord, bias)` helper body
/// (shared with `mln-engine`).
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_sample_glsl_body {
    () => {
        r"
highp float shadow_occluded(highp vec3 coord, highp float bias) {
    bool in_bounds = coord.x > 0.0 && coord.x < 1.0
        && coord.y > 0.0 && coord.y < 1.0
        && coord.z > 0.0 && coord.z < 1.0;
    highp float edge = min(min(coord.x, 1.0 - coord.x), min(coord.y, 1.0 - coord.y));
    highp float border_fade = smoothstep(0.0, 0.06, edge);
    highp float ref_z = clamp(coord.z - bias, 0.0, 1.0);
    highp vec2 uv = clamp(coord.xy, vec2(0.0), vec2(1.0));
    highp float lit = MLN_SAMPLE_SHADOW(u_shadow_map, vec3(uv, ref_z));
    return in_bounds ? (1.0 - lit) * border_fade : 0.0;
}
"
    };
}

/// GLSL / GLSL ES `shadow_occluded(coord, bias)` fragment helper guarded by `#ifdef SHADOWS`.
///
/// Requires a `shadow_map` depth-compare texture binding declared for `Variants::Defined("SHADOWS")`.
pub const SHADOW_SAMPLE_GLSL: &str = concat!("\n#ifdef SHADOWS", shadow_sample_glsl_body!(), "#endif\n");

/// HLSL ground visibility for standing layers with a `ground_depth` texel binding.
pub const GROUND_VISIBILITY_HLSL: &str = r"
#ifdef TERRAIN
float ground_depth_at(float2 pos) {
    int2 size = texture_size(ground_depth_texture);
    int2 texel = clamp(int2(floor(pos * float2(size))), (int2)0, size - 1);
    uint4 bytes = uint4(round(ground_depth_texture.Load(int3(texel, 0)) * 255.0));
    return asfloat(bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u));
}

// 1 where a point `w` from the eye, at `ndc`, is in front of the ground drawn
// there, fading to 0 behind it over a short ramp of its NDC depth, which
// `depth_factor` scales; 1 where no ground is drawn there or `ndc` is outside
// the view. Texture rows start at the top.
float ground_depth_opacity(float2 ndc, float w, float depth_factor) {
    if (any(abs(ndc) > 1.0)) {
        return 1.0;
    }
    float2 pos = (float2(ndc.x, -ndc.y) * 0.5 + 0.5);
    float ground = ground_depth_at(pos);
    if (!(ground > 0.0)) {
        return 1.0;
    }
    float d = depth_factor * (1.0 / w - 1.0 / ground) + 0.0001;
    return 1.0 - clamp(-500.0 * d, 0.0, 1.0);
}

// The visibility of the point at `clip`: 1 where the ground drawn in front
// doesn't hide it, 0 where it does, averaged with the point 0.01 NDC above it
// where it is partly hidden. The ramp's scale is `2n` of a near plane `n` a
// fiftieth of the view's height, in pixels, a `GlobalPaintParamsUBO`'s
// `world_size.y / pixel_ratio`.
float ground_visibility(float4 clip, float view_height) {
    if (clip.w <= 0.0) {
        return 1.0;
    }
    float2 ndc = clip.xy / clip.w;
    float depth_factor = view_height / 25.0;
    float visibility = ground_depth_opacity(ndc, clip.w, depth_factor);
    if (visibility > 0.95) {
        return 1.0;
    }
    return (visibility + ground_depth_opacity(ndc + float2(0.0, 0.01), clip.w, depth_factor)) / 2.0;
}
#endif
";

/// Unconditional HLSL `shadow_occluded(coord, bias)` helper body (shared with
/// `mln-engine`).
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_sample_hlsl_body {
    () => {
        r"
float shadow_occluded(float3 coord, float bias) {
    bool in_bounds = coord.x > 0.0 && coord.x < 1.0
        && coord.y > 0.0 && coord.y < 1.0
        && coord.z > 0.0 && coord.z < 1.0;
    float edge = min(min(coord.x, 1.0 - coord.x), min(coord.y, 1.0 - coord.y));
    float border_fade = smoothstep(0.0, 0.06, edge);
    float ref_z = clamp(coord.z - bias, 0.0, 1.0);
    float2 uv = clamp(coord.xy, (float2)0.0, (float2)1.0);
    float lit = shadow_map_texture.SampleCmpLevelZero(shadow_map_sampler, uv, ref_z);
    return in_bounds ? (1.0 - lit) * border_fade : 0.0;
}
"
    };
}

/// HLSL `shadow_occluded(coord, bias)` fragment helper guarded by `#ifdef SHADOWS`.
///
/// Requires a `shadow_map` depth-compare texture binding declared for `Variants::Defined("SHADOWS")`.
pub const SHADOW_SAMPLE_HLSL: &str = concat!("\n#ifdef SHADOWS", shadow_sample_hlsl_body!(), "#endif\n");
