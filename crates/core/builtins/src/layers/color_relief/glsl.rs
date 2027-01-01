//! The GLSL (for Vulkan, OpenGL, and OpenGL ES) of the color reliefs'
//! program.

use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSource};

/// The DEM and the color relief's elevations, which GL ES samples at
/// `highp`.
const COLOR_RELIEF_DECLARATIONS: GlslEsDeclarations =
    GlslEsDeclarations { highp_samplers: &["image", "elevation_stops"], ..GlslEsDeclarations::DEFAULT };

pub(crate) const COLOR_RELIEF: GlslSource = GlslSource {
    vertex: &[mln_gfx::glsl_section!(
        r"

MLN_LOC(0) out vec2 v_pos;
#ifdef PROJECTION_GLOBE
MLN_LOC(1) out highp vec3 v_globe_normal;
#endif

void main() {
    gl_Position = projectTile(vec2(a_pos), vec2(a_pos));
#ifdef PROJECTION_GLOBE
    v_globe_normal = globeSurfaceNormal(vec2(a_pos), vec2(a_pos));
#endif

    vec2 dimension = MLN_tilePropsVector_dimension;
    highp vec2 epsilon = 2.0 / dimension;
    float scale = (dimension.x - 4.0) / dimension.x;
    v_pos = (vec2(a_pos) / 8192.0) * scale + epsilon;

    // Handle poles
    if (float(a_pos.y) < -32767.5) v_pos.y = 0.0;
    if (float(a_pos.y) > 32766.5) v_pos.y = 1.0;
}
"
    )],
    fragment: &[mln_gfx::glsl_section!(
        r"#ifdef GL_ES
precision highp float;
#endif

MLN_LOC(0) in vec2 v_pos;
#ifdef PROJECTION_GLOBE
MLN_LOC(1) in highp vec3 v_globe_normal;
#endif

float getUboElevation(int stop) {
    return props.elevations[stop >> 2][stop & 3];
}

float getElevationStop(int stop, int color_ramp_size) {
    float x = (float(stop) + 0.5) / float(color_ramp_size);
    return textureLod(u_elevation_stops, vec2(x, 0.5), 0.0).r;
}

vec4 getColorStop(int stop, int color_ramp_size) {
    float x = (float(stop) + 0.5) / float(color_ramp_size);
    return textureLod(u_color_stops, vec2(x, 0.5), 0.0);
}

void main() {
    // The height in meters of the DEM at this pixel, which the DEM's texture
    // holds decoded.
    float el = texture(u_image, v_pos).r;
    int ramp_size = int(props.stop_count);
    vec4 color;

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
        color = mix(props.colors[l], props.colors[r], t);
    } else if (props.ramp_mode == 1u) {
        float max_idx = float(max(ramp_size - 1, 0));
        float f = clamp((el - props.min_elevation) * props.inv_step, 0.0, max_idx);
        float x = (f + 0.5) / float(max(ramp_size, 1));
        color = textureLod(u_color_stops, vec2(x, 0.5), 0.0);
    } else {
        int l = 0;
        int r = max(ramp_size - 1, 0);
        float el_l = 0.0;
        float el_r = 0.0;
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
        if (l == 0) {
            el_l = getElevationStop(0, ramp_size);
        }
        if (r == ramp_size - 1) {
            el_r = getElevationStop(r, ramp_size);
        }
        vec4 color_l = getColorStop(l, ramp_size);
        vec4 color_r = getColorStop(r, ramp_size);
        float denom = el_r - el_l;
        float t = (abs(denom) < 0.0001) ? 0.0 : clamp((el - el_l) / denom, 0.0, 1.0);
        color = mix(color_l, color_r, t);
    }

#ifdef PROJECTION_GLOBE
    highp float ndotl = mln_globe_ndotl(v_globe_normal);
#else
    highp float ndotl = paintParams.light_ambient.w;
#endif
    fragColor = mln_fog(mln_light(props.opacity * color, ndotl, props.lighting_mix), gl_FragCoord.w);
}
"
    )],
};

pub(crate) const COLOR_RELIEF_ES: GlslEsSource = COLOR_RELIEF.es(&COLOR_RELIEF_DECLARATIONS);
