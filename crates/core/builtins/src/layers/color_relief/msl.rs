//! The MSL of the color reliefs' program.

use mln_gfx::shaders::source::MslSource;

pub(crate) const COLOR_RELIEF: MslSource = MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: &[mln_gfx::minify_msl!(
        r"

struct FragmentStage {
    float4 position [[position, invariant]];
    float2 pos;
#if defined(PROJECTION_GLOBE)
    float3 globe_normal;
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    device const ColorReliefTilePropsUBO& tileProps = tilePropsVector[uboIndex];

    const float4 position = projectTile(float2(vertx.pos), float2(vertx.pos), projectionVector[uboIndex]);

    // Calculate texture coordinate
    float2 epsilon = 2.0 / tileProps.dimension;
    float scale = (tileProps.dimension.x - 4.0) / tileProps.dimension.x;
    float2 pos = (float2(vertx.pos) / 8192.0) * scale + epsilon;

    // Handle poles (use vertx.pos, not texture_pos, to match GLSL a_pos)
    if (float(vertx.pos.y) < -32767.5) pos.y = 0.0;
    if (float(vertx.pos.y) > 32766.5) pos.y = 1.0;

    return {
        .position    = position,
        .pos         = pos,
#if defined(PROJECTION_GLOBE)
        .globe_normal = globeSurfaceNormal(float2(vertx.pos), float2(vertx.pos), projectionVector[uboIndex]),
#endif
    };
}

float getUboElevation(int stop, device const ColorReliefEvaluatedPropsUBO& props) {
    return props.elevations[stop >> 2][stop & 3];
}

// Function to get the elevation value at a specific color ramp stop
float getElevationStop(int stop, int color_ramp_size, texture2d<float, access::sample> elevationStops, sampler elevation_sampler) {
    // Elevation stops are plain float values, stored in the R channel
    float x = (float(stop) + 0.5) / float(color_ramp_size);
    return elevationStops.sample(elevation_sampler, float2(x, 0.5), level(0.0)).r;
}

// Function to get the color value at a specific color ramp stop
float4 getColorStop(int stop, int color_ramp_size, texture2d<float, access::sample> colorStops, sampler color_sampler) {
    float x = (float(stop) + 0.5) / float(color_ramp_size);
    return colorStops.sample(color_sampler, float2(x, 0.5), level(0.0));
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
    // The height in meters of the DEM at this pixel, which the DEM's texture
    // holds decoded.
    float el = image.sample(image_sampler, in.pos).r;
    int ramp_size = int(props.stop_count);
    float4 color;

    if (props.ramp_mode == 0u) {
        int l = 0;
        int r = max(ramp_size - 1, 0);
        float el_l = getUboElevation(0, props);
        float el_r = getUboElevation(r, props);
        while (r - l > 1) {
            int m = (r + l) / 2;
            float el_m = getUboElevation(m, props);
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
        color = mix(props.colors[l], props.colors[r], t);
    } else if (props.ramp_mode == 1u) {
        float max_idx = float(max(ramp_size - 1, 0));
        float f = clamp((el - props.min_elevation) * props.inv_step, 0.0, max_idx);
        float x = (f + 0.5) / float(max(ramp_size, 1));
        color = color_stops.sample(color_stops_sampler, float2(x, 0.5), level(0.0));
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
            float el_m = getElevationStop(m, ramp_size, elevation_stops, elevation_stops_sampler);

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
            el_l = getElevationStop(0, ramp_size, elevation_stops, elevation_stops_sampler);
        }
        if (r == ramp_size - 1) {
            el_r = getElevationStop(r, ramp_size, elevation_stops, elevation_stops_sampler);
        }

        float4 color_l = getColorStop(l, ramp_size, color_stops, color_stops_sampler);
        float4 color_r = getColorStop(r, ramp_size, color_stops, color_stops_sampler);

        // Interpolate color based on elevation
        // Guard against division by zero when el_r == el_l
        float denom = el_r - el_l;
        float t = (abs(denom) < 0.0001) ? 0.0 : clamp((el - el_l) / denom, 0.0, 1.0);
        color = mix(color_l, color_r, t);
    }

    color *= props.opacity;
#if defined(PROJECTION_GLOBE)
    const float ndotl = mln_globe_ndotl(in.globe_normal, paintParams);
#else
    const float ndotl = paintParams.light_ambient.w;
#endif
    return half4(mln_fog_at(mln_light(color, ndotl, props.lighting_mix, paintParams), in.position.w, in.position.xy, paintParams));
}
"
    )],
    fast_math: true,
};
