//! The WGSL of the color reliefs' program.

use mln_gfx::shaders::source::WgslSource;

pub(crate) const COLOR_RELIEF: WgslSource = WgslSource {
    vertex: &[mln_gfx::minify_wgsl!(
        r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) frag_position: vec2<f32>,
#ifdef PROJECTION_GLOBE
    @location(1) globe_normal: vec3<f32>,
#endif
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let tileProps = tilePropsVector[globalIndex.value];

    let pos = vec2<f32>(f32(in.pos.x), f32(in.pos.y));
    let projection = projectionVector[globalIndex.value];
    out.position = projectTileWithPoles(pos, pos, projection);
#ifdef PROJECTION_GLOBE
    out.globe_normal = globeSurfaceNormal(pos, pos, projection);
#endif

    let a_pos = pos;
    let epsilon = vec2<f32>(2.0, 2.0) / tileProps.dimension;
    let scale = (tileProps.dimension.x - 4.0) / tileProps.dimension.x;
    out.frag_position = (a_pos / 8192.0) * scale + epsilon;

    // Handle poles
    out.frag_position.y = select(out.frag_position.y, 0.0, a_pos.y < -32767.5);
    out.frag_position.y = select(out.frag_position.y, 1.0, a_pos.y > 32766.5);

    return out;
}
"
    )],
    fragment: &[mln_gfx::minify_wgsl!(
        r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) frag_position: vec2<f32>,
#ifdef PROJECTION_GLOBE
    @location(1) globe_normal: vec3<f32>,
#endif
};

fn getUboElevation(stop: i32) -> f32 {
    let idx = u32(stop);
    return props.elevations[idx >> 2u][idx & 3u];
}

// The stops are read at texel centres, from textures without mipmaps, so
// level 0 is exact. The elevation stops are read in a loop of varying
// length, where WGSL allows no implicit level.
fn getElevationStop(stop: i32, color_ramp_size: i32) -> f32 {
    let x = (f32(stop) + 0.5) / f32(color_ramp_size);
    return textureSampleLevel(elevation_stops, elevation_stops_sampler, vec2<f32>(x, 0.5), 0.0).r;
}

fn getColorStop(stop: i32, color_ramp_size: i32) -> vec4<f32> {
    let x = (f32(stop) + 0.5) / f32(color_ramp_size);
    return textureSampleLevel(color_stops, color_stops_sampler, vec2<f32>(x, 0.5), 0.0);
}

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    // The height in meters of the DEM at this pixel, which the DEM's texture
    // holds decoded.
    let el = textureSample(image, image_sampler, in.frag_position).r;
    let ramp_size = i32(props.stop_count);
    var color: vec4<f32>;

    if (props.ramp_mode == 0u) {
        var l: i32 = 0;
        var r: i32 = max(ramp_size - 1, 0);
        var el_l: f32 = getUboElevation(0);
        var el_r: f32 = getUboElevation(r);
        loop {
            if (r - l <= 1) { break; }
            let m = (r + l) / 2;
            let el_m = getUboElevation(m);
            if (el < el_m) {
                r = m;
                el_r = el_m;
            } else {
                l = m;
                el_l = el_m;
            }
        }
        let denom = el_r - el_l;
        var t: f32 = 0.0;
        if (abs(denom) >= 0.0001) {
            t = clamp((el - el_l) / denom, 0.0, 1.0);
        }
        color = mix(props.colors[l], props.colors[r], t);
    } else if (props.ramp_mode == 1u) {
        let max_idx = f32(max(ramp_size - 1, 0));
        let f = clamp((el - props.min_elevation) * props.inv_step, 0.0, max_idx);
        let x = (f + 0.5) / f32(max(ramp_size, 1));
        color = textureSampleLevel(color_stops, color_stops_sampler, vec2<f32>(x, 0.5), 0.0);
    } else {
        // Binary search to find surrounding elevation stops
        var r: i32 = max(ramp_size - 1, 0);
        var l: i32 = 0;
        // The elevations at l and r, as the search reads them.
        var el_l: f32 = 0.0;
        var el_r: f32 = 0.0;

        loop {
            if (r - l <= 1) { break; }
            let m = (r + l) / 2;
            let el_m = getElevationStop(m, ramp_size);
            if (el < el_m) {
                r = m;
                el_r = el_m;
            } else {
                l = m;
                el_l = el_m;
            }
        }

        // The search never reads the ramp's ends, so read an end that l or r
        // still is.
        if (l == 0) {
            el_l = getElevationStop(0, ramp_size);
        }
        if (r == ramp_size - 1) {
            el_r = getElevationStop(r, ramp_size);
        }

        let color_l = getColorStop(l, ramp_size);
        let color_r = getColorStop(r, ramp_size);

        // Interpolate color based on elevation
        // Guard against division by zero when el_r == el_l
        let denom = el_r - el_l;
        var t: f32 = 0.0;
        if (abs(denom) >= 0.0001) {
            t = clamp((el - el_l) / denom, 0.0, 1.0);
        }
        color = mix(color_l, color_r, t);
    }

#ifdef PROJECTION_GLOBE
    let ndotl = mln_globe_ndotl(in.globe_normal);
#else
    let ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog_at(mln_light(color * props.opacity, ndotl, props.lighting_mix), in.position.w, in.position.xy);
}
"
    )],
    prelude: &[],
};
