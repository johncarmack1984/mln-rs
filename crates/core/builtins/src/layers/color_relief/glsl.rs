//! The GLSL (for Vulkan, OpenGL, and OpenGL ES) of the color reliefs'
//! program.

use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSource};

/// The DEM and the color relief's elevations, which GL ES samples at
/// `highp`.
const COLOR_RELIEF_DECLARATIONS: GlslEsDeclarations =
    GlslEsDeclarations { highp_samplers: &["image", "elevation_stops"], ..GlslEsDeclarations::DEFAULT };

pub(crate) const COLOR_RELIEF: GlslSource = GlslSource {
    vertex: r"

MLN_LOC(0) out vec2 v_pos;

void main() {
#ifndef MLN_GL
    const ColorReliefDrawableUBO drawable = MLN_ELEM(drawableVector);
#endif

    gl_Position = projectTile(vec2(a_pos), vec2(a_pos));

    vec2 dimension = MLN_ELEM(tilePropsVector).dimension;
    highp vec2 epsilon = 2.0 / dimension;
    float scale = (dimension.x - 4.0) / dimension.x;
    v_pos = (vec2(a_pos) / 8192.0) * scale + epsilon;

    // Handle poles
    if (float(a_pos.y) < -32767.5) v_pos.y = 0.0;
    if (float(a_pos.y) > 32766.5) v_pos.y = 1.0;
}
",
    fragment: r"#ifdef GL_ES
precision highp float;
#endif

MLN_LOC(0) in vec2 v_pos;

float getElevationStop(int stop, int color_ramp_size) {
    float x = (float(stop) + 0.5) / float(color_ramp_size);
    return textureLod(u_elevation_stops, vec2(x, 0.5), 0.0).r;
}

vec4 getColorStop(int stop, int color_ramp_size) {
    float x = (float(stop) + 0.5) / float(color_ramp_size);
    return texture(u_color_stops, vec2(x, 0.5));
}

void main() {
    // The height in meters of the DEM at this pixel, which the DEM's texture
    // holds decoded.
    float el = texture(u_image, v_pos).r;
    int ramp_size = MLN_ELEM(tilePropsVector).color_ramp_size;

    // Keep every fragment in the search for the same number of steps.
    // For an odd span the two halves overlap by one interval.
    int l = 0;
    int span = ramp_size - 1;
    while (span > 1) {
        int step_size = span / 2;
        int m = l + step_size;
        l = el < getElevationStop(m, ramp_size) ? l : m;
        span -= step_size;
    }
    int r = l + span;
    float el_l = getElevationStop(l, ramp_size);
    float el_r = getElevationStop(r, ramp_size);
    vec4 color_l = getColorStop(l, ramp_size);
    vec4 color_r = getColorStop(r, ramp_size);

    // Interpolate color based on elevation
    // Guard against division by zero when el_r == el_l
    float denom = el_r - el_l;
    float t = (abs(denom) < 0.0001) ? 0.0 : clamp((el - el_l) / denom, 0.0, 1.0);

    fragColor = mln_fog(props.opacity * mix(color_l, color_r, t), gl_FragCoord.w);
}
",
};

pub(crate) const COLOR_RELIEF_ES: GlslEsSource = COLOR_RELIEF.es(&COLOR_RELIEF_DECLARATIONS);
