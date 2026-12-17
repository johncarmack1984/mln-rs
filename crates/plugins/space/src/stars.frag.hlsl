float4 star_color(Varyings input) {
    if (props.appearance.y > 0.5) {
        float4 texel = sprite_tex_texture.SampleLevel(sprite_tex_sampler, input.uv * 0.5 + 0.5, 0.0);
        if (props.appearance.y > 1.5) {
            float gamma = max(fwidth(texel.a) * 0.5, 0.02);
            return input.color * smoothstep(0.75 - gamma, 0.75 + gamma, texel.a);
        }
        return input.color * texel;
    }
    float r = length(input.uv);
    float edge = max(0.01, max(props.shape.z, 0.5 * fwidth(input.uv.x)));
    return input.color * (1.0 - smoothstep(1.0 - edge, 1.0, r));
}

float4 main(Varyings input) : SV_Target {
    return star_color(input);
}
