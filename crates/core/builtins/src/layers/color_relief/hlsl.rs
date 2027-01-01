use mln_gfx::shaders::source::HlslSource;

pub(crate) const COLOR_RELIEF: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
    float2 pos : TEXCOORD0;
#ifdef PROJECTION_GLOBE
    float3 globe_normal : TEXCOORD1;
#endif
};
"
    ),
    vertex: &[mln_gfx::minify_hlsl!(
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;

    output.position = projectTile(float2(input.a_pos), float2(input.a_pos));
#ifdef PROJECTION_GLOBE
    output.globe_normal = globeSurfaceNormal(float2(input.a_pos), float2(input.a_pos));
#endif

    float2 dimension = tilePropsVector[ubo_index].dimension;
    float2 epsilon = 2.0 / dimension;
    float scale = (dimension.x - 4.0) / dimension.x;
    output.pos = (float2(input.a_pos) / 8192.0) * scale + epsilon;

    // Handle poles
    if (float(input.a_pos.y) < -32767.5) output.pos.y = 0.0;
    if (float(input.a_pos.y) > 32766.5) output.pos.y = 1.0;
    return output;
}
"
    )],
    fragment: &[mln_gfx::minify_hlsl!(
        r"
float getUboElevation(int stop) {
    return props.elevations[stop >> 2][stop & 3];
}

float getElevationStop(int stop, int color_ramp_size) {
    // Elevation stops are plain float values, not terrain-RGB encoded
    float x = (float(stop) + 0.5) / float(color_ramp_size);
    return elevation_stops_texture.SampleLevel(elevation_stops_sampler, float2(x, 0.5), 0.0).r;
}

float4 getColorStop(int stop, int color_ramp_size) {
    float x = (float(stop) + 0.5) / float(color_ramp_size);
    return color_stops_texture.SampleLevel(color_stops_sampler, float2(x, 0.5), 0.0);
}

float4 main(Varyings input) : SV_Target {
    // The height in meters of the DEM at this pixel, which the DEM's texture
    // holds decoded.
    float el = image_texture.Sample(image_sampler, input.pos).r;
    int ramp_size = int(props.stop_count);
    float4 color;

    if (props.ramp_mode == 0u) {
        int l = 0;
        int r = max(ramp_size - 1, 0);
        float el_l = getUboElevation(0);
        float el_r = getUboElevation(r);
        while (r - l > 1) {
            int m = (r + l) / 2;
            float el_m = getUboElevation(m);
            if (el < el_m) {
                r = m;
                el_r = el_m;
            } else {
                l = m;
                el_l = el_m;
            }
        }
        float denom = el_r - el_l;
        float t = (abs(denom) < 0.0001) ? 0.0 : clamp((el - el_l) / denom, 0.0, 1.0);
        color = lerp(props.colors[l], props.colors[r], t);
    } else if (props.ramp_mode == 1u) {
        float max_idx = float(max(ramp_size - 1, 0));
        float f = clamp((el - props.min_elevation) * props.inv_step, 0.0, max_idx);
        float x = (f + 0.5) / float(max(ramp_size, 1));
        color = color_stops_texture.SampleLevel(color_stops_sampler, float2(x, 0.5), 0.0);
    } else {
        // Binary search to find surrounding elevation stops (l and r indices)
        int r = max(ramp_size - 1, 0);
        int l = 0;
        // The elevations at l and r, as the search reads them.
        float el_l = 0.0;
        float el_r = 0.0;

        // Perform binary search
        while (r - l > 1) {
            int m = (r + l) / 2;
            float el_m = getElevationStop(m, ramp_size);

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

        float4 color_l = getColorStop(l, ramp_size);
        float4 color_r = getColorStop(r, ramp_size);

        // Interpolate color based on elevation
        // Guard against division by zero when el_r == el_l
        float denom = el_r - el_l;
        float t = (abs(denom) < 0.0001) ? 0.0 : clamp((el - el_l) / denom, 0.0, 1.0);
        color = lerp(color_l, color_r, t);
    }

#ifdef PROJECTION_GLOBE
    float ndotl = mln_globe_ndotl(input.globe_normal);
#else
    float ndotl = paintParams.light_ambient.w;
#endif
    return mln_fog(mln_light(props.opacity * color, ndotl, props.lighting_mix), input.position);
}
"
    )],
};
