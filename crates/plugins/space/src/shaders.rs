//! Shaders for both layers. Star positions are uniform in longitude and
//! sine of latitude. A separate random draw thins that population by the band
//! profile and density image, keeping the stars in place as the profile changes.
//!
//! Each disc fills a screen-aligned square. For antialiasing, measure a pixel
//! along the linear U axis. Coarse and fine derivatives of the distance from
//! the center can disagree across a 2×2 group of fragments on a small star.

pub(crate) struct Sources {
    pub wgsl_vertex: &'static str,
    pub wgsl_fragment: &'static str,
    pub glsl_vertex: &'static str,
    pub glsl_fragment: &'static str,
    pub msl: &'static str,
}

pub(crate) const BACKDROP: Sources = Sources {
    wgsl_vertex: r"
@vertex
fn main(in: VertexInput) -> @builtin(position) vec4<f32> {
    return vec4<f32>(vec2<f32>(in.corner), 0.0, 1.0);
}",
    wgsl_fragment: r"
@fragment
fn main() -> @location(0) vec4<f32> {
    return props.color;
}",
    glsl_vertex: "void main() { gl_Position = vec4(vec2(a_corner), 0.0, 1.0); }",
    glsl_fragment: "void main() { fragColor = props.color; }",
    msl: r"
struct FragmentStage {
    float4 position [[position, invariant]];
};

FragmentStage vertex vertexMain(VertexStage in [[stage_in]] MLN_VERTEX_BINDINGS) {
    return { float4(float2(in.corner), 0.0, 1.0) };
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    return half4(props.color);
}",
};

pub(crate) const STARS: Sources = Sources {
    wgsl_vertex: include_str!("stars.vert.wgsl"),
    wgsl_fragment: include_str!("stars.frag.wgsl"),
    glsl_vertex: include_str!("stars.vert.glsl"),
    glsl_fragment: include_str!("stars.frag.glsl"),
    msl: include_str!("stars.metal"),
};
