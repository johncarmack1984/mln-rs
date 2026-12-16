MLN_LOC(0) in highp vec2 v_uv;
MLN_LOC(1) flat in highp vec4 v_color;

highp vec4 star_color() {
    if (props.appearance.y > 0.5) {
        highp vec4 texel = textureLod(u_sprite_tex, v_uv * 0.5 + 0.5, 0.0);
        if (props.appearance.y > 1.5) {
            highp float gamma = max(fwidth(texel.a) * 0.5, 0.02);
            return v_color * smoothstep(0.75 - gamma, 0.75 + gamma, texel.a);
        }
        return v_color * texel;
    }
    highp float r = length(v_uv);
    highp float edge = max(0.01, max(props.shape.z, 0.5 * fwidth(v_uv.x)));
    return v_color * (1.0 - smoothstep(1.0 - edge, 1.0, r));
}

void main() {
    fragColor = star_color();
}
