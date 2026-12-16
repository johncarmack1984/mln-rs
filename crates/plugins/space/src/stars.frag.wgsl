struct FragmentInput {
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    if (props.appearance.y > 0.5) {
        let texel = textureSampleLevel(sprite_tex, sprite_tex_sampler, in.uv * 0.5 + 0.5, 0.0);
        if (props.appearance.y > 1.5) {
            let gamma = max(fwidth(texel.a) * 0.5, 0.02);
            return in.color * smoothstep(0.75 - gamma, 0.75 + gamma, texel.a);
        }
        return in.color * texel;
    }
    let r = length(in.uv);
    let edge = max(0.01, max(props.shape.z, 0.5 * fwidth(in.uv.x)));
    return in.color * (1.0 - smoothstep(1.0 - edge, 1.0, r));
}
