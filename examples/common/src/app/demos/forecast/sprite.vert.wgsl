struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    let corner = vec2<f32>(in.corner);
    let uv = vec2<f32>(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5);
    return VertexOutput(vec4<f32>(corner, 0.0, 1.0), uv);
}
