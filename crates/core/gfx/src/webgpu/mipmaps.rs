/// A triangle over the target, and each texel of it sampled at its center
/// in the level before, between the four texels it covers there, which the
/// linear sampler averages.
pub const SHADER: &str = crate::minify_wgsl!(
    r"
@group(0) @binding(0) var level: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> Varyings {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return Varyings(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

@fragment
fn fs_main(in: Varyings) -> @location(0) vec4<f32> {
    return textureSampleLevel(level, linear, in.uv, 0.0);
}
"
);

/// Each texel of a level written from the level before, as [`SHADER`]
/// draws it, in a compute pass: one pass for all the levels of a texture
/// whose format a shader can write, where drawing them takes a render pass
/// for each.
pub const COMPUTE_SHADER: &str = crate::minify_wgsl!(
    r"
@group(0) @binding(0) var level: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;
@group(0) @binding(2) var next: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(next);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    textureStore(next, id.xy, textureSampleLevel(level, linear, uv, 0.0));
}
"
);

/// The side of [`COMPUTE_SHADER`]'s workgroups.
pub const WORKGROUP: u32 = 8;
