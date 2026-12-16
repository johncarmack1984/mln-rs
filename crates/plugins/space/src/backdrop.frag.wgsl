@fragment
fn main(@location(0) point: vec2<f32>, @location(1) ray: vec3<f32>) -> @location(0) vec4<f32> {
    var base = props.color;
    if (props.axis.z != 0.0) {
        var t = 0.5 + dot(point, props.axis.xy);
        if (props.axis.z == 2.0) {
            t = length(point * props.axis.xy);
        }
        base = mix(base, props.end_color, clamp((t - props.axis.w) * props.params.x, 0.0, 1.0));
    }
    if (props.params.y == 0.0) {
        return base;
    }
    let dir = normalize(ray);
    var lon = 0.0;
    if (dir.x != 0.0 || dir.z != 0.0) {
        lon = atan2(dir.x, dir.z);
    }
    let lat = asin(clamp(dir.y, -1.0, 1.0));
    let uv = vec2<f32>(0.5 + lon / 6.28318530718, 0.5 - lat / 3.14159265359);
    let sky = textureSampleLevel(sky_tex, sky_tex_sampler, uv, 0.0) * props.params.y;
    return sky + (1.0 - sky.a) * base;
}
