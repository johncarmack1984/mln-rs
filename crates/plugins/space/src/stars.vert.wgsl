struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
};

// PCG3D, retaining 24 bits so the result cannot round up to one.
fn random(slot: u32, stream: u32) -> vec3<f32> {
    var v = vec3<u32>(slot, u32(props.population.y), stream) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return vec3<f32>(v >> vec3<u32>(8u)) * (1.0 / 16777216.0);
}

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    let target_count = props.population.x;
    if (in.slot >= target_count) { return out; }
    let tau = 6.28318530718;
    let p = random(u32(in.slot), 0u);
    let y = 2.0 * p.x - 1.0;
    let r = sqrt(max(0.0, 1.0 - y*y));
    let lon = (p.y - 0.5) * tau;
    let dir = vec3<f32>(r * sin(lon), y, r * cos(lon));
    let clip = props.projection * vec4<f32>(dir, 0.0);
    if (clip.w <= 0.0) { return out; }
    let center = clip.xy / clip.w;
    let extent = props.shape.xy * vec2<f32>(props.appearance.z, 1.0);
    if (any(abs(center) > vec2<f32>(1.0) + extent)) { return out; }

    var weight = 1.0;
    if (props.band.w > 0.0) {
        let angle = asin(clamp(dot(dir, props.band.xyz), -1.0, 1.0)) * props.band.w;
        weight = exp(-0.5 * angle * angle);
    }
    if (props.appearance.w > 0.0) {
        let uv = vec2<f32>(p.y, 0.5 - asin(y) * (2.0 / tau));
        weight *= textureSampleLevel(density_tex, density_tex_sampler, uv, 0.0).r;
    }
    if (p.z >= weight) { return out; }

    let look = random(u32(in.slot), 1u);
    let size = mix(1.0, look.x, props.shape.w);
    let light = mix(1.0, look.y * look.y, props.population.z);
    let pulse = 1.0 - props.population.w * (0.5 + 0.5 * sin(tau * (props.appearance.x + look.z)));
    let ramp = max(1.0, target_count * 0.05);
    let fade = min(1.0, (target_count - in.slot) / ramp);
    let corner = vec2<f32>(in.corner);
    out.position = vec4<f32>(center + corner * extent * size, 0.0, 1.0);
    out.uv = corner * vec2<f32>(1.0, -1.0);
    out.color = props.color * (light * pulse * fade);
    return out;
}
