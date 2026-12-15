//! The GLSL 450 declarations around the shared GLSL helpers.

pub(crate) const VERTEX: &str = r"
#define lowp
#define mediump
#define highp
#define MLN_LOC(n) layout(location = n)
#define MLN_ELEM(buf) buf.elements[constant.ubo_index]

const float PI = 3.141592653589793;
#define M_PI 3.1415926535897932384626433832795
";

/// The array overloads use the shared color decoder.
pub(crate) const UNPACK: &str = r"
float unpack_mix_float(const float packedValue[2], const float t) {
    return mix(packedValue[0], packedValue[1], t);
}

vec4 unpack_mix_color(const float packedColors[4], const float t) {
    vec4 minColor = decode_color(vec2(packedColors[0], packedColors[1]));
    vec4 maxColor = decode_color(vec2(packedColors[2], packedColors[3]));
    return mix(minColor, maxColor, t);
}

vec2 unpack_int(int value) {
    const int low  = (value << 16) >> 16;
    const int high = value >> 16;

    return vec2(low, high);
}

vec2 unpack_uint(uint value) {
    const uint low  = value & 0xFFFF;
    const uint high = (value >> 16) & 0xFFFF;

    return vec2(low, high);
}
";

pub(crate) const FRAGMENT: &str = r"
#define lowp
#define mediump
#define highp
#define MLN_LOC(n) layout(location = n)
#define MLN_ELEM(buf) buf.elements[constant.ubo_index]
#define MLN_SAMPLE_SHADOW(s, p) textureLod(s, p, 0.0)

layout(location = 0) out vec4 fragColor;

const float PI = 3.141592653589793;
#define M_PI 3.1415926535897932384626433832795
";
