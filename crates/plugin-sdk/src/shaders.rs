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

/// Unconditional WGSL `shadow_occluded(coord, bias, penumbra, sunlit, self_shadow)` helper body (shared with
/// `mln-engine`).
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_sample_wgsl_body {
    () => {
        r"
fn shadow_tap(uv: vec2<f32>, depth: f32, plane: vec2<f32>, offset: vec2<f32>, inv_size: vec2<f32>) -> f32 {
    let at = uv + offset * inv_size;
    let ref_z = clamp(depth + dot(plane, offset), 0.0, 1.0);
    return 1.0 - textureSampleCompareLevel(shadow_map, shadow_map_sampler, at, ref_z);
}

fn shadow_occluded(coord: vec3<f32>, bias: f32, penumbra: f32, sunlit: bool, self_shadow: bool) -> f32 {
    let dx = dpdx(coord);
    let dy = dpdy(coord);
    let p = coord.xy - vec2<f32>(0.5);
    let edge = max(abs(p.x), abs(p.y));
    if (!sunlit || coord.z <= 0.0 || coord.z >= 1.0 || edge >= 1.5) {
        return 0.0;
    }
    let size = vec2<f32>(textureDimensions(shadow_map));
    let inv_size = vec2<f32>(1.0) / size;
    let side = size.y;
    // Reconstruct the receiver plane dz/d(texel) for self-shadowing surfaces;
    // clamp to keep 2x2 silhouette discontinuities from exploding.
    let det = dx.x * dy.y - dx.y * dy.x;
    let slope = vec2<f32>(dx.z * dy.y - dy.z * dx.y, dy.z * dx.x - dx.z * dy.x);
    let raw_plane = select(vec2<f32>(0.0), slope / (det * side), abs(det) > 1e-12);
    let plane = select(vec2<f32>(0.0), clamp(raw_plane, vec2<f32>(-0.05), vec2<f32>(0.05)), self_shadow);
    let margin = abs(plane.x) + abs(plane.y);
    let depth = max(0.0, coord.z - bias - margin);
    let far_weight = smoothstep(0.43, 0.49, edge);
    var far_shadow : f32 = 0.0;
    if (far_weight > 0.0 && size.x > side) {
        let far_uv = vec2<f32>(1.25, 0.5) + p / 6.0;
        let far_depth = max(0.0, depth - 5.0 * margin);
        let far_lit = textureSampleCompareLevel(shadow_map, shadow_map_sampler, far_uv * (side * inv_size), far_depth);
        far_shadow = (1.0 - far_lit) * (1.0 - smoothstep(1.02, 1.48, edge));
    }
    if (far_weight >= 1.0) {
        return far_shadow;
    }
    let uv = coord.xy * (side * inv_size);
    var radius : f32 = 0.55;
    if (penumbra > 0.0 && depth > penumbra) {
        let close_lit = textureSampleCompareLevel(shadow_map, shadow_map_sampler, uv, depth - penumbra);
        radius += 0.4 * (1.0 - close_lit);
    }
    let a = vec2<f32>(radius, radius * 0.5);
    let b = vec2<f32>(-a.y, a.x);
    let near_shadow = 0.25 * (
        shadow_tap(uv, depth, plane, a, inv_size) +
        shadow_tap(uv, depth, plane, -a, inv_size) +
        shadow_tap(uv, depth, plane, b, inv_size) +
        shadow_tap(uv, depth, plane, -b, inv_size));
    return mix(near_shadow, far_shadow, far_weight);
}
"
    };
}

/// WGSL `shadow_occluded(coord, bias, penumbra, sunlit, self_shadow)` fragment helper guarded by `#ifdef SHADOWS`.
///
/// Requires a `shadow_map` depth-compare texture binding declared for `Variants::Defined("SHADOWS")`.
pub const SHADOW_SAMPLE_WGSL: &str = concat!("\n#ifdef SHADOWS", shadow_sample_wgsl_body!(), "#endif\n");

/// Unconditional MSL `shadow_occluded(coord, bias, penumbra, sunlit, self_shadow, map, map_sampler)` helper
/// body (shared with `mln-engine`).
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_sample_msl_body {
    () => {
        r"
static float shadow_tap(float2 uv, float depth, float2 plane, float2 offset, float2 inv_size, depth2d<float, access::sample> map, sampler map_sampler) {
    float2 at = uv + offset * inv_size;
    float ref_z = clamp(depth + dot(plane, offset), 0.0, 1.0);
    return 1.0 - map.sample_compare(map_sampler, at, ref_z, level(0.0));
}

static float shadow_occluded(float3 coord, float bias, float penumbra, bool sunlit, bool self_shadow, depth2d<float, access::sample> map, sampler map_sampler) {
    float3 dx = dfdx(coord);
    float3 dy = dfdy(coord);
    float2 p = coord.xy - float2(0.5);
    float edge = max(abs(p.x), abs(p.y));
    if (!sunlit || coord.z <= 0.0 || coord.z >= 1.0 || edge >= 1.5) {
        return 0.0;
    }
    float2 size = float2(map.get_width(), map.get_height());
    float2 inv_size = float2(1.0) / size;
    float side = size.y;
    float det = dx.x * dy.y - dx.y * dy.x;
    float2 slope = float2(dx.z * dy.y - dy.z * dx.y, dy.z * dx.x - dx.z * dy.x);
    float2 raw_plane = abs(det) > 1e-12 ? slope / (det * side) : float2(0.0, 0.0);
    float2 plane = self_shadow ? clamp(raw_plane, float2(-0.05), float2(0.05)) : float2(0.0, 0.0);
    float margin = abs(plane.x) + abs(plane.y);
    float depth = max(0.0, coord.z - bias - margin);
    float far_weight = smoothstep(0.43, 0.49, edge);
    float far_shadow = 0.0;
    if (far_weight > 0.0 && size.x > side) {
        float2 far_uv = float2(1.25, 0.5) + p / 6.0;
        float far_depth = max(0.0, depth - 5.0 * margin);
        float far_lit = map.sample_compare(map_sampler, far_uv * (side * inv_size), far_depth, level(0.0));
        far_shadow = (1.0 - far_lit) * (1.0 - smoothstep(1.02, 1.48, edge));
    }
    if (far_weight >= 1.0) {
        return far_shadow;
    }
    float2 uv = coord.xy * (side * inv_size);
    float radius = 0.55;
    if (penumbra > 0.0 && depth > penumbra) {
        float close_lit = map.sample_compare(map_sampler, uv, depth - penumbra, level(0.0));
        radius += 0.4 * (1.0 - close_lit);
    }
    float2 a = float2(radius, radius * 0.5);
    float2 b = float2(-a.y, a.x);
    float near_shadow = 0.25 * (
        shadow_tap(uv, depth, plane, a, inv_size, map, map_sampler) +
        shadow_tap(uv, depth, plane, -a, inv_size, map, map_sampler) +
        shadow_tap(uv, depth, plane, b, inv_size, map, map_sampler) +
        shadow_tap(uv, depth, plane, -b, inv_size, map, map_sampler));
    return mix(near_shadow, far_shadow, far_weight);
}
"
    };
}

/// MSL `shadow_occluded(coord, bias, penumbra, sunlit, self_shadow, map, map_sampler)` fragment helper guarded by `#if defined(SHADOWS)`.
pub const SHADOW_SAMPLE_MSL: &str = concat!("\n#if defined(SHADOWS)", shadow_sample_msl_body!(), "#endif\n");

/// Unconditional GLSL / GLSL ES `shadow_occluded(coord, bias, penumbra, sunlit, self_shadow)` helper body
/// (shared with `mln-engine`).
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_sample_glsl_body {
    () => {
        r"
highp float shadow_tap(highp vec2 uv, highp float depth, highp vec2 plane, highp vec2 offset, highp vec2 inv_size) {
    highp vec2 at = uv + offset * inv_size;
    highp float ref_z = clamp(depth + dot(plane, offset), 0.0, 1.0);
    return 1.0 - MLN_SAMPLE_SHADOW(u_shadow_map, vec3(at, ref_z));
}

highp float shadow_occluded(highp vec3 coord, highp float bias, highp float penumbra, bool sunlit, bool self_shadow) {
    highp vec3 dx = dFdx(coord);
    highp vec3 dy = dFdy(coord);
    highp vec2 p = coord.xy - vec2(0.5);
    highp float edge = max(abs(p.x), abs(p.y));
    if (!sunlit || coord.z <= 0.0 || coord.z >= 1.0 || edge >= 1.5) {
        return 0.0;
    }
    highp vec2 size = vec2(textureSize(u_shadow_map, 0));
    highp vec2 inv_size = vec2(1.0) / size;
    highp float side = size.y;
    highp float det = dx.x * dy.y - dx.y * dy.x;
    highp vec2 slope = vec2(dx.z * dy.y - dy.z * dx.y, dy.z * dx.x - dx.z * dy.x);
    highp vec2 raw_plane = abs(det) > 1e-12 ? slope / (det * side) : vec2(0.0);
    highp vec2 plane = self_shadow ? clamp(raw_plane, vec2(-0.05), vec2(0.05)) : vec2(0.0);
    highp float margin = abs(plane.x) + abs(plane.y);
    highp float depth = max(0.0, coord.z - bias - margin);
    highp float far_weight = smoothstep(0.43, 0.49, edge);
    highp float far_shadow = 0.0;
    if (far_weight > 0.0 && size.x > side) {
        highp vec2 far_uv = vec2(1.25, 0.5) + p / 6.0;
        highp float far_depth = max(0.0, depth - 5.0 * margin);
        highp float far_lit = MLN_SAMPLE_SHADOW(u_shadow_map, vec3(far_uv * (side * inv_size), far_depth));
        far_shadow = (1.0 - far_lit) * (1.0 - smoothstep(1.02, 1.48, edge));
    }
    if (far_weight >= 1.0) {
        return far_shadow;
    }
    highp vec2 uv = coord.xy * (side * inv_size);
    highp float radius = 0.55;
    if (penumbra > 0.0 && depth > penumbra) {
        highp float close_lit = MLN_SAMPLE_SHADOW(u_shadow_map, vec3(uv, depth - penumbra));
        radius += 0.4 * (1.0 - close_lit);
    }
    highp vec2 a = vec2(radius, radius * 0.5);
    highp vec2 b = vec2(-a.y, a.x);
    highp float near_shadow = 0.25 * (
        shadow_tap(uv, depth, plane, a, inv_size) +
        shadow_tap(uv, depth, plane, -a, inv_size) +
        shadow_tap(uv, depth, plane, b, inv_size) +
        shadow_tap(uv, depth, plane, -b, inv_size));
    return mix(near_shadow, far_shadow, far_weight);
}
"
    };
}

/// GLSL / GLSL ES `shadow_occluded(coord, bias, penumbra, sunlit, self_shadow)` fragment helper guarded by `#ifdef SHADOWS`.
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

/// Unconditional HLSL `shadow_occluded(coord, bias, penumbra, sunlit, self_shadow)` helper body (shared with
/// `mln-engine`).
#[doc(hidden)]
#[macro_export]
macro_rules! shadow_sample_hlsl_body {
    () => {
        r"
float shadow_tap(float2 uv, float depth, float2 plane, float2 offset, float2 inv_size) {
    float2 at = uv + offset * inv_size;
    float ref_z = clamp(depth + dot(plane, offset), 0.0, 1.0);
    return 1.0 - shadow_map_texture.SampleCmpLevelZero(shadow_map_sampler, at, ref_z);
}

float shadow_occluded(float3 coord, float bias, float penumbra, bool sunlit, bool self_shadow) {
    float3 dx = ddx(coord);
    float3 dy = ddy(coord);
    float2 p = coord.xy - float2(0.5, 0.5);
    float edge = max(abs(p.x), abs(p.y));
    if (!sunlit || coord.z <= 0.0 || coord.z >= 1.0 || edge >= 1.5) {
        return 0.0;
    }
    uint width, height;
    shadow_map_texture.GetDimensions(width, height);
    float2 size = float2(width, height);
    float2 inv_size = float2(1.0, 1.0) / size;
    float side = size.y;
    float det = dx.x * dy.y - dx.y * dy.x;
    float2 slope = float2(dx.z * dy.y - dy.z * dx.y, dy.z * dx.x - dx.z * dy.x);
    float2 raw_plane = abs(det) > 1e-12 ? slope / (det * side) : float2(0.0, 0.0);
    float2 plane = self_shadow ? clamp(raw_plane, float2(-0.05, -0.05), float2(0.05, 0.05)) : float2(0.0, 0.0);
    float margin = abs(plane.x) + abs(plane.y);
    float depth = max(0.0, coord.z - bias - margin);
    float far_weight = smoothstep(0.43, 0.49, edge);
    float far_shadow = 0.0;
    if (far_weight > 0.0 && size.x > side) {
        float2 far_uv = float2(1.25, 0.5) + p / 6.0;
        float far_depth = max(0.0, depth - 5.0 * margin);
        float far_lit = shadow_map_texture.SampleCmpLevelZero(shadow_map_sampler, far_uv * (side * inv_size), far_depth);
        far_shadow = (1.0 - far_lit) * (1.0 - smoothstep(1.02, 1.48, edge));
    }
    if (far_weight >= 1.0) {
        return far_shadow;
    }
    float2 uv = coord.xy * (side * inv_size);
    float radius = 0.55;
    if (penumbra > 0.0 && depth > penumbra) {
        float close_lit = shadow_map_texture.SampleCmpLevelZero(shadow_map_sampler, uv, depth - penumbra);
        radius += 0.4 * (1.0 - close_lit);
    }
    float2 a = float2(radius, radius * 0.5);
    float2 b = float2(-a.y, a.x);
    float near_shadow = 0.25 * (
        shadow_tap(uv, depth, plane, a, inv_size) +
        shadow_tap(uv, depth, plane, -a, inv_size) +
        shadow_tap(uv, depth, plane, b, inv_size) +
        shadow_tap(uv, depth, plane, -b, inv_size));
    return lerp(near_shadow, far_shadow, far_weight);
}
"
    };
}

/// HLSL `shadow_occluded(coord, bias, penumbra, sunlit, self_shadow)` fragment helper guarded by `#ifdef SHADOWS`.
///
/// Requires a `shadow_map` depth-compare texture binding declared for `Variants::Defined("SHADOWS")`.
pub const SHADOW_SAMPLE_HLSL: &str = concat!("\n#ifdef SHADOWS", shadow_sample_hlsl_body!(), "#endif\n");
