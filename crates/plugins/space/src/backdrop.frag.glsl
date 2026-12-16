MLN_LOC(0) in highp vec2 v_point;
MLN_LOC(1) in highp vec3 v_ray;

void main() {
    highp vec4 base = props.color;
    if (props.axis.z != 0.0) {
        highp float t = 0.5 + dot(v_point, props.axis.xy);
        if (props.axis.z == 2.0) {
            t = length(v_point * props.axis.xy);
        }
        base = mix(base, props.end_color, clamp((t - props.axis.w) * props.params.x, 0.0, 1.0));
    }
    if (props.params.y == 0.0) {
        fragColor = base;
        return;
    }
    highp vec3 dir = normalize(v_ray);
    highp float lon = 0.0;
    if (dir.x != 0.0 || dir.z != 0.0) {
        lon = atan(dir.x, dir.z);
    }
    highp float lat = asin(clamp(dir.y, -1.0, 1.0));
    highp vec2 uv = vec2(0.5 + lon / 6.28318530718, 0.5 - lat / 3.14159265359);
    highp vec4 sky = textureLod(u_sky_tex, uv, 0.0) * props.params.y;
    fragColor = sky + (1.0 - sky.a) * base;
}
