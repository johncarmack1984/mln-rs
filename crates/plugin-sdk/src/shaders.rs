//! Shader helpers for plugin layers.
//!
//! # Fog
//!
//! Fragment shaders that read [paint parameters](crate::program::ProgramDesc::paint_params)
//! can fog a premultiplied output color. Supply the fragment position so
//! distant ground follows the sky gradient during projection transitions.
//!
//! - WGSL: `mln_fog_at(color, position.w, position.xy)`.
//! - MSL: `mln_fog_at(color, position.w, position.xy, paintParams)`.
//! - GLSL: `mln_fog(color, gl_FragCoord.w)`.
//! - HLSL: `mln_fog(color, position)` with the whole `SV_Position`.
//!
//! Screen-space billboards use the anchor's reciprocal clip `w` instead
//! of the fragment's. HLSL takes `mln_fog_at(color, inv_w, position.xy)`
//! for this. Without a pixel position, `mln_fog(color, inv_w)` (with
//! `paintParams` last in MSL) samples the gradient at the screen center.
//!
//! Fog preserves alpha. Terrain drapes leave it to the surface that samples them.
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
    let p = coord.xy - vec2<f32>(0.5);
    let edge = max(abs(p.x), abs(p.y));
    if (coord.z <= 0.0 || coord.z >= 1.0 || edge >= 1.5) {
        return 0.0;
    }
    let size = vec2<f32>(textureDimensions(shadow_map));
    let side = size.y;
    let uv_scale = vec2<f32>(side / size.x, 1.0);
    let ref_z = clamp(coord.z - bias, 0.0, 1.0);
    let far_weight = smoothstep(0.43, 0.49, edge);
    var far_shadow = 0.0;
    if (far_weight > 0.0 && size.x > side) {
        let far_uv = (vec2<f32>(1.25, 0.5) + p / 6.0) * uv_scale;
        let far_lit = textureSampleCompareLevel(shadow_map, shadow_map_sampler, far_uv, ref_z);
        far_shadow = (1.0 - far_lit) * (1.0 - smoothstep(1.02, 1.48, edge));
    }
    if (far_weight >= 1.0) {
        return far_shadow;
    }
    let near_lit = textureSampleCompareLevel(shadow_map, shadow_map_sampler, coord.xy * uv_scale, ref_z);
    return mix(1.0 - near_lit, far_shadow, far_weight);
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
    const float2 p = coord.xy - float2(0.5);
    const float edge = max(abs(p.x), abs(p.y));
    if (coord.z <= 0.0 || coord.z >= 1.0 || edge >= 1.5) {
        return 0.0;
    }
    const float2 size = float2(map.get_width(), map.get_height());
    const float side = size.y;
    const float2 uv_scale = float2(side / size.x, 1.0);
    const float ref_z = clamp(coord.z - bias, 0.0, 1.0);
    const float far_weight = smoothstep(0.43, 0.49, edge);
    float far_shadow = 0.0;
    if (far_weight > 0.0 && size.x > side) {
        const float2 far_uv = (float2(1.25, 0.5) + p / 6.0) * uv_scale;
        const float far_lit = map.sample_compare(map_sampler, far_uv, ref_z, level(0.0));
        far_shadow = (1.0 - far_lit) * (1.0 - smoothstep(1.02, 1.48, edge));
    }
    if (far_weight >= 1.0) {
        return far_shadow;
    }
    const float near_lit = map.sample_compare(map_sampler, coord.xy * uv_scale, ref_z, level(0.0));
    return mix(1.0 - near_lit, far_shadow, far_weight);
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
    highp vec2 p = coord.xy - vec2(0.5);
    highp float edge = max(abs(p.x), abs(p.y));
    if (coord.z <= 0.0 || coord.z >= 1.0 || edge >= 1.5) {
        return 0.0;
    }
    highp vec2 size = vec2(textureSize(u_shadow_map, 0));
    highp float side = size.y;
    highp vec2 uv_scale = vec2(side / size.x, 1.0);
    highp float ref_z = clamp(coord.z - bias, 0.0, 1.0);
    highp float far_weight = smoothstep(0.43, 0.49, edge);
    highp float far_shadow = 0.0;
    if (far_weight > 0.0 && size.x > side) {
        highp vec2 far_uv = (vec2(1.25, 0.5) + p / 6.0) * uv_scale;
        highp float far_lit = MLN_SAMPLE_SHADOW(u_shadow_map, vec3(far_uv, ref_z));
        far_shadow = (1.0 - far_lit) * (1.0 - smoothstep(1.02, 1.48, edge));
    }
    if (far_weight >= 1.0) {
        return far_shadow;
    }
    highp float near_lit = MLN_SAMPLE_SHADOW(u_shadow_map, vec3(coord.xy * uv_scale, ref_z));
    return mix(1.0 - near_lit, far_shadow, far_weight);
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
    float2 p = coord.xy - float2(0.5, 0.5);
    float edge = max(abs(p.x), abs(p.y));
    if (coord.z <= 0.0 || coord.z >= 1.0 || edge >= 1.5) {
        return 0.0;
    }
    uint width, height;
    shadow_map_texture.GetDimensions(width, height);
    float2 size = float2(width, height);
    float side = size.y;
    float2 uv_scale = float2(side / size.x, 1.0);
    float ref_z = clamp(coord.z - bias, 0.0, 1.0);
    float far_weight = smoothstep(0.43, 0.49, edge);
    float far_shadow = 0.0;
    if (far_weight > 0.0 && size.x > side) {
        float2 far_uv = (float2(1.25, 0.5) + p / 6.0) * uv_scale;
        float far_lit = shadow_map_texture.SampleCmpLevelZero(shadow_map_sampler, far_uv, ref_z);
        far_shadow = (1.0 - far_lit) * (1.0 - smoothstep(1.02, 1.48, edge));
    }
    if (far_weight >= 1.0) {
        return far_shadow;
    }
    float near_lit = shadow_map_texture.SampleCmpLevelZero(shadow_map_sampler, coord.xy * uv_scale, ref_z);
    return lerp(1.0 - near_lit, far_shadow, far_weight);
}
"
    };
}

/// HLSL `shadow_occluded(coord, bias)` fragment helper guarded by `#ifdef SHADOWS`.
///
/// Requires a `shadow_map` depth-compare texture binding declared for `Variants::Defined("SHADOWS")`.
pub const SHADOW_SAMPLE_HLSL: &str = concat!("\n#ifdef SHADOWS", shadow_sample_hlsl_body!(), "#endif\n");
