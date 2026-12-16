MLN_LOC(0) out highp vec2 v_point;
MLN_LOC(1) out highp vec3 v_ray;

void main() {
    v_point = vec2(a_corner);
    v_ray = (props.rays * vec4(v_point, 1.0, 0.0)).xyz;
    gl_Position = vec4(v_point, 0.0, 1.0);
}
