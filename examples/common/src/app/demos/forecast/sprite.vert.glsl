MLN_LOC(0) out highp vec2 v_uv;

void main() {
    highp vec2 corner = vec2(a_corner);
    v_uv = vec2(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5);
    gl_Position = vec4(corner, 0.0, 1.0);
}
