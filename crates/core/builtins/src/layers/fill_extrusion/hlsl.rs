use mln_engine::draw::shadow::hlsl::{SHADOW_PROJECT, SHADOW_SAMPLE};
use mln_gfx::shaders::source::HlslSource;

use crate::layers::pattern::HLSL_PATTERN_POS;

const WALL_NORMAL: &str = r"
// The normal at the end of a fill extrusion wall from its outline vertex's
// packed decimals_ed.x: the one the walls there share, whose angle from -pi
// its bits 2 to 15 hold where bit 1 is set, or else `own`, the wall's.
float2 wall_normal(uint bits, float2 own) {
    if ((bits & 2u) == 0u) {
        return own;
    }
    float angle = float(bits >> 2u) * (6.283185307179586 / 16384.0) - 3.141592653589793;
    return float2(cos(angle), sin(angle));
}
";

const SHADE: &str = r"
// The color of a surface of `color` in the directional light `light`
// (`light_of`), at `opacity`.
float4 shade(float4 color, float2 light, float opacity) {
    // Relative luminance (how dark/bright is the surface color?)
    float luminance = color.r * 0.2126 + color.g * 0.7152 + color.b * 0.0722;

    float4 vcolor = float4(0.0, 0.0, 0.0, 1.0);

    // Add slight ambient lighting so no extrusions are totally black
    color += float4(0.03, 0.03, 0.03, 1.0);

    // Adjust directional so that the range of values for highlight/shading is
    // narrower with lower light intensity and with lighter/brighter surface colors
    float minDirectional = 1.0 - props.light_intensity;
    float maxDirectional = max(1.0 - luminance + props.light_intensity, 1.0);
    float directional = lerp(minDirectional, maxDirectional, light.x) * light.y;

    // Assign final color based on surface + ambient light color, diffuse light directional,
    // and light color with lower bounds adjusted to hue of light so that shading is tinted
    // with the complementary (opposite) color to the light color
    float3 light_color = props.light_color;
    float3 minLight = lerp((float3)0.0, (float3)0.3, 1.0 - light_color.rgb);
    vcolor += float4(clamp(color.rgb * directional * light_color.rgb, minLight, (float3)1.0), 0.0);
    return vcolor * opacity;
}
";

const LIGHT_AT: &str = r"
// The light on a surface at `pos` of the tile, in the frame of the map
// there, x east, y south and z up: on the flat map, the map's light; on the
// globe, the light in the unit sphere's frame turned into the frame of the
// sphere's surface at `pos`, blended in by the projection's transition.
float3 light_at(float2 pos) {
#ifdef PROJECTION_GLOBE
    float3 up = MLN_PROJECTION.anchor.xyz + projectToSphere(pos + MLN_PROJECTION.translate, pos);
    float3 east = normalize(float3(up.z, 0.0, -up.x));
    float3 south = cross(east, up);
    float3 light = props.globe_light_position;
    float3 turned = float3(dot(light, east), dot(light, south), dot(light, up));
    return lerp(props.light_position, turned, MLN_PROJECTION.projection_transition);
#else
    return props.light_position;
#endif
}
";

const PLAIN_COLOR: &str = r"
// The directional light `light` (`light_at`) of a surface facing `normal`,
// at `t` (0 at the base, 1 at the top) of a wall: how much it faces the
// light, and the vertical gradient's factor.
float2 light_of(float3 normal, float3 light, float t, float base, float height) {
    // Calculate cos(theta), where theta is the angle between surface normal and diffuse light ray
    float directionalFraction = clamp(dot(normal, light), 0.0, 1.0);

    // Add gradient along z axis of side surfaces
    float gradient = 1.0;
    if (normal.z == 0.0) {
        float fMin = lerp(0.7, 0.98, 1.0 - props.light_intensity);
        float factor = clamp((t + max(base, 0.0)) * sqrt(max(height, 0.0) / 150.0), fMin, 1.0);
        gradient = (1.0 - props.vertical_gradient) + (props.vertical_gradient * factor);
    }
    return float2(directionalFraction, gradient);
}

#ifdef SHADOWS
float4 extrusion_shadow_coord(float2 pos, float z, float3 normal, float ndotl) {
    float bias_m = props.shadow_params.y;
    float2 biased_pos = pos - normal.xy * (bias_m * drawableVector[ubo_index].shadow_globe.w);
    float biased_z = z + normal.z * bias_m;
    float3 coord = shadow_coord_3d(
        biased_pos,
        biased_z,
        drawableVector[ubo_index].shadow_flat,
        props.shadow_flat_z,
        drawableVector[ubo_index].shadow_globe.xyz,
        props.shadow_globe_row0.xyz,
        props.shadow_globe_row1.xyz,
        props.shadow_globe_row2.xyz
    );
    return float4(coord, ndotl);
}
#endif

// Sets the outputs of a surface of `color` facing `normal` in the light
// `light`, `elevation` meters above the ground, at `opacity`.
void set_plain_color(inout Varyings output, float4 color, float3 normal, float2 light, float opacity, float elevation, float color_t, float2 pos, float world_z) {
#ifdef ELEVATION_COLOR
    output.color = (float4)0.0;
    output.elevation = elevation;
    output.run = float3(color.xy, color_t);
    output.light = float3(light, opacity);
#else
    output.color = shade(color, light, opacity);
#endif
#ifdef SHADOWS
#ifdef ELEVATION_COLOR
    output.shadow_color = (float4)0.0;
#else
    output.shadow_color = shade(color, float2(0.0, light.y), opacity);
#endif
    output.shadow_coord = extrusion_shadow_coord(pos, world_z, normal, light.x);
#endif
}
";

const WALL_OCCLUSION: &str = r"
#ifdef WALL_OCCLUSION

// How much of its color a wall keeps `height` meters above the ground: the
// less the nearer the ground, and all of it from the wall occlusion's radius
// up.
float wall_occlusion(float height) {
    float nearness = 1.0 - clamp(height / props.wall_occlusion_radius, 0.0, 1.0);
    return 1.0 - props.wall_occlusion_intensity * nearness * sqrt(nearness);
}
#endif
";

pub(crate) const FILL_EXTRUSION: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float4 color : TEXCOORD0;
#ifdef ELEVATION_COLOR
    float elevation : TEXCOORD1;
    nointerpolation float3 run : TEXCOORD2;
    float3 light : TEXCOORD3;
#endif
#ifdef SHADOWS
    float4 shadow_color : TEXCOORD5;
    float4 shadow_coord : TEXCOORD6;
#endif
#ifdef WALL_OCCLUSION
    float wall_height : TEXCOORD4;
#endif
};
",
    vertex: &[
        SHADE,
        LIGHT_AT,
        r"
#ifdef SHADOWS
",
        SHADOW_PROJECT,
        r"
#endif
",
        PLAIN_COLOR,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if defined(HAS_UNIFORM_u_base)
    float base = props.base;
#else
    float base = unpack_mix_float(input.a_base, drawableVector[ubo_index].base_t);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, base);
#else
    float height = max(unpack_mix_float(input.a_height, drawableVector[ubo_index].height_t), base);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    if (opacity <= 0.0) {
        output.position = (float4)0.0;
        return output;
    }
#endif

    // The walls' color, which a roof without one of its own has.
#if defined(ELEVATION_COLOR)
    float4 color = input.a_color;
#elif defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = unpack_mix_color(input.a_color, drawableVector[ubo_index].color_t);
#endif
    // The roof's color: the layer's, or the feature's. It has one unless
    // the values the color is of are negative.
#if defined(HAS_UNIFORM_u_roof_color)
    bool roofed = props.roof_color.x >= 0.0;
    float4 roof_color = props.roof_color;
#else
    float roof_color_t = drawableVector[ubo_index].roof_color_t;
    bool roofed = (roof_color_t >= 1.0 || input.a_roof_color.x >= 0.0) && (roof_color_t <= 0.0 || input.a_roof_color.z >= 0.0);
    float4 roof_color = unpack_mix_color(input.a_roof_color, roof_color_t);
#endif
#if !defined(ELEVATION_COLOR)
    if (roofed) {
        color = roof_color;
    }
#endif

    float top = height;
    float3 normal = float3(0.0, 0.0, 1.0);
#ifdef PITCHED_ROOFS

#if defined(HAS_UNIFORM_u_roof_height)
    float roof_height = props.roof_height;
#else
    // The feature's heights at the zooms its height is mixed from: it has
    // none where either is negative.
    float roof_height_t = drawableVector[ubo_index].roof_height_t;
    float roof_height_low = roof_height_t >= 1.0 ? input.a_roof_height.y : input.a_roof_height.x;
    float roof_height_high = roof_height_t <= 0.0 ? input.a_roof_height.x : input.a_roof_height.y;
    float roof_height =
        min(roof_height_low, roof_height_high) < 0.0 ? -1.0 : lerp(roof_height_low, roof_height_high, roof_height_t);
#endif
    float roof_pitch_height = float(input.a_roof.y) / 16.0;
    roof_height = min(roof_height < 0.0 ? roof_pitch_height : roof_height, roof_pitch_height == 0.0 ? 0.0 : max(height - base, 0.0));

    top -= roof_height * (1.0 - float(input.a_roof.x) / 65535.0);
    normal = normalize(float3((float2(input.a_roof.zw) - 32768.0) * (roof_height / (1024.0 * max(roof_pitch_height, 0.0625))), 1.0));
#endif

    float t = 1.0;
    // Over terrain, the extrusion stands on the ground under its polygon's
    // centroid.
#ifdef TERRAIN
    float ele = input.a_ground_height;
#else
    float ele = 0.0;
#endif
    float z = top + ele;
    output.position = projectTileFor3D(float2(input.a_pos), z);
#ifdef WALL_OCCLUSION
    output.wall_height = 1.0e9;
#endif

    float2 light = light_of(normal, light_at(float2(input.a_pos)), t, base, height);
    set_plain_color(output, color, normal, light, opacity, z - ele, drawableVector[ubo_index].color_t, float2(input.a_pos), z);
#if defined(ELEVATION_COLOR)
    if (roofed) {
        output.color = shade(roof_color, light, opacity);
#ifdef SHADOWS
        output.shadow_color = shade(roof_color, float2(0.0, light.y), opacity);
#endif
    }
#endif
    return output;
}
",
    ],
    fragment: &[
        r"
#ifdef ELEVATION_COLOR
",
        SHADE,
        r"
// The texel `index` of the runs, whose rows follow on from each other.
float4 elevation_texel(uint index) {
    uint width = uint(texture_size(elevation_colors_texture).x);
    return elevation_colors_texture.Load(int3(int2(index % width, index / width), 0));
}

// The color `f` of the way from a step's color `here` to the next step's
// `next`: their blend, or one of them on either side of where `here`'s
// alpha says the color changes.
float4 elevation_step(float4 here, float4 next, float f) {
    if (here.a < 1.0) {
        return f >= here.a * (255.0 / 254.0) ? next : here;
    }
    return lerp(here, next, f);
}

// The color `elevation` meters up of the run that starts at the texel
// `run.x` and has `run.y` steps, a quarter of a meter apart, `run.z` of the
// way from the colors at its first zoom to those at its second.
float4 elevation_color(float elevation, float3 run) {
    float last = run.y - 1.0;
    float step = clamp(elevation * 4.0, 0.0, last);
    float below = floor(step);
    uint start = uint(run.x);
    uint i = start + 2u * uint(below);
    uint j = start + 2u * uint(min(below + 1.0, last));
    float f = step - below;
    float4 at_min = elevation_step(elevation_texel(i), elevation_texel(j), f);
    float4 at_max = elevation_step(elevation_texel(i + 1u), elevation_texel(j + 1u), f);
    return lerp(at_min, at_max, run.z);
}
#endif
",
        WALL_OCCLUSION,
        r"
#ifdef SHADOWS
",
        SHADOW_SAMPLE,
        r"
#endif

float4 main(Varyings input) : SV_Target {
#ifdef SHADOWS
    float shadow_weight = 0.0;
    if (input.shadow_coord.w > 0.0) {
        float shadow_bias = props.shadow_params.z + props.shadow_params.w * (1.0 - input.shadow_coord.w);
        shadow_weight = props.shadow_params.x * shadow_occluded(input.shadow_coord.xyz, shadow_bias);
    }
#endif
#ifdef ELEVATION_COLOR
    // A roof with a color of its own, which its vertices lit.
    float4 color = input.color;
    if (color.a <= 0.0) {
#ifdef SHADOWS
        float2 light_xy = float2(input.light.x * (1.0 - shadow_weight), input.light.y);
#else
        float2 light_xy = input.light.xy;
#endif
        color = shade(elevation_color(input.elevation, input.run), light_xy, input.light.z);
    } else {
#ifdef SHADOWS
        color = lerp(color, input.shadow_color, shadow_weight);
#endif
    }
#else
    float4 color = input.color;
#ifdef SHADOWS
    color = lerp(color, input.shadow_color, shadow_weight);
#endif
#endif
#ifdef WALL_OCCLUSION
    color.rgb *= wall_occlusion(input.wall_height);
#endif
    return color;
}
",
    ],
};

pub(crate) const FILL_EXTRUSION_INSTANCED: HlslSource = HlslSource {
    shared: FILL_EXTRUSION.shared,
    vertex: &[
        WALL_NORMAL,
        SHADE,
        LIGHT_AT,
        r"
#ifdef SHADOWS
",
        SHADOW_PROJECT,
        r"
#endif
",
        PLAIN_COLOR,
        r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;

    float2 instancePos = float2(input.a_outline_pos);
    float2 instanceDecimalsEd = float2(input.a_decimals_ed);

#if defined(HAS_UNIFORM_u_base)
    float base = props.base;
#else
    float base = unpack_mix_float(input.a_base, drawableVector[ubo_index].base_t);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, base);
#else
    float height = max(unpack_mix_float(input.a_height, drawableVector[ubo_index].height_t), base);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    if (opacity <= 0.0) {
        output.position = (float4)0.0;
        return output;
    }
#endif

#if defined(ELEVATION_COLOR)
    float4 color = input.a_color;
#elif defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = unpack_mix_color(input.a_color, drawableVector[ubo_index].color_t);
#endif
    bool isDiscarded = modulo(instanceDecimalsEd.x, 2.0) > 0.0;
    if (isDiscarded) {
        output.position = (float4)0.0;
        output.color = (float4)0.0;
        return output;
    }

    float2 nextInstancePos = float2(input.a_next_outline_pos);
    float2 p1 = instancePos;
    float2 p2 = nextInstancePos;
    float2 edgevector = normalize(p2 - p1);
    float2 own = float2(-edgevector.y, edgevector.x);

    float2 pos_xy = float2(input.a_pos);
    float3 normal = float3(pos_xy.x == 0.0 ? wall_normal(uint(input.a_decimals_ed.x), own) : wall_normal(uint(input.a_next_decimals_ed.x), own), 0.0);
    float t = pos_xy.y;

    float top = height;
#ifdef PITCHED_ROOFS

#if defined(HAS_UNIFORM_u_roof_height)
    float roof_height = props.roof_height;
#else
    // The feature's heights at the zooms its height is mixed from: it has
    // none where either is negative.
    float roof_height_t = drawableVector[ubo_index].roof_height_t;
    float roof_height_low = roof_height_t >= 1.0 ? input.a_roof_height.y : input.a_roof_height.x;
    float roof_height_high = roof_height_t <= 0.0 ? input.a_roof_height.x : input.a_roof_height.y;
    float roof_height =
        min(roof_height_low, roof_height_high) < 0.0 ? -1.0 : lerp(roof_height_low, roof_height_high, roof_height_t);
#endif
    float roof_pitch_height = float(input.a_roof.y) / 16.0;
    roof_height = min(roof_height < 0.0 ? roof_pitch_height : roof_height, roof_pitch_height == 0.0 ? 0.0 : max(height - base, 0.0));

    top -= roof_height * (1.0 - float(pos_xy.x == 0.0 ? input.a_roof.x : input.a_roof.z) / 65535.0);
#endif

    // Over terrain, the extrusion stands on the ground under its polygon's
    // centroid, its base 10 m lower where it is at the ground, so that it
    // meets a slope.
#ifdef TERRAIN
    float ele = input.a_ground_height.x;
    float z = t > 0.0 ? top + ele : base + ele - (base != 0.0 ? 0.0 : 10.0);
#else
    float ele = 0.0;
    float z = t > 0.0 ? top : base;
#endif

    float2 at = pos_xy.x == 0.0 ? p1 : p2;
    output.position = projectTileFor3D(at, z);
#ifdef WALL_OCCLUSION
#ifdef TERRAIN
    output.wall_height = z - (pos_xy.x == 0.0 ? input.a_ground_height.y : input.a_ground_height.z);
#else
    output.wall_height = z;
#endif
#endif

    set_plain_color(output, color, normal, light_of(normal, light_at(at), t, base, height), opacity, z - ele, drawableVector[ubo_index].color_t, at, z);
    return output;
}
",
    ],
    fragment: FILL_EXTRUSION.fragment,
};

pub(crate) const FILL_EXTRUSION_PULLED: HlslSource = HlslSource {
    shared: FILL_EXTRUSION_INSTANCED.shared,
    vertex: &[
        WALL_NORMAL,
        SHADE,
        LIGHT_AT,
        r"
#ifdef SHADOWS
",
        SHADOW_PROJECT,
        r"
#endif
",
        PLAIN_COLOR,
        r"
Varyings main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    Varyings output = (Varyings)0;
    // Four vertices a wall, in the order of the static quad's corners. The draw's
    // first wall is its instance index (`RenderStaticData::pulled_quads_segments`).
    const uint wall = (instance_id + first_instance) + (vertex_id + first_vertex) / 4u;
    const uint corner = (vertex_id + first_vertex) % 4u;
    // The bucket's vertices, two words each: the position's x and y in the
    // halves of the first, decimals_ed's in those of the second.
    const uint pos = wallVertices[2u * wall];
    const uint decimals_ed = wallVertices[2u * wall + 1u];
    const uint next_pos = wallVertices[2u * wall + 2u];
    const uint next_decimals_ed = wallVertices[2u * wall + 3u];

    // What the instanced walls read as vertex inputs.
    const int2 a_pos = int2(corner < 2u ? 1 : 0, int(corner & 1u));
    const int2 a_outline_pos = int2(int(pos << 16u) >> 16, int(pos) >> 16);
    const uint2 a_decimals_ed = uint2(decimals_ed & 0xffffu, decimals_ed >> 16u);
    const int2 a_next_outline_pos = int2(int(next_pos << 16u) >> 16, int(next_pos) >> 16);
    const uint2 a_next_decimals_ed = uint2(next_decimals_ed & 0xffffu, next_decimals_ed >> 16u);
#ifdef TERRAIN
    // The height of the ground under the wall's polygon's centroid.
#ifdef WALL_OCCLUSION
    const float3 a_ground_height = float3(wallHeights[2u * wall], wallHeights[2u * wall + 1u], wallHeights[2u * wall + 3u]);
#else
    const float3 a_ground_height = float3(wallHeights[wall], 0.0, 0.0);
#endif
#endif

    // The wall's paint values are its outline vertex's.
    const uint paint_layout = drawableVector[ubo_index].paint_layout;
    const uint paint = wall * (paint_layout & 0x3fu);
#if !defined(HAS_UNIFORM_u_base)
    const uint base_at = paint + ((paint_layout >> 6u) & 0x3fu);
    const float2 a_base = float2(wallPaint[base_at], wallPaint[base_at + 1u]);
#endif
#if !defined(HAS_UNIFORM_u_height)
    const uint height_at = paint + ((paint_layout >> 12u) & 0x3fu);
    const float2 a_height = float2(wallPaint[height_at], wallPaint[height_at + 1u]);
#endif
#if !defined(HAS_UNIFORM_u_color)
    const uint color_at = paint + ((paint_layout >> 18u) & 0x3fu);
    const float4 a_color = float4(wallPaint[color_at], wallPaint[color_at + 1u],
                              wallPaint[color_at + 2u], wallPaint[color_at + 3u]);
#endif
#if !defined(HAS_UNIFORM_u_opacity)
    const uint opacity_at = paint + ((paint_layout >> 24u) & 0x3fu);
    const float2 a_opacity = float2(wallPaint[opacity_at], wallPaint[opacity_at + 1u]);
#endif

    float2 instancePos = float2(a_outline_pos);
    float2 instanceDecimalsEd = float2(a_decimals_ed);

#if defined(HAS_UNIFORM_u_base)
    float base = props.base;
#else
    float base = unpack_mix_float(a_base, drawableVector[ubo_index].base_t);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, base);
#else
    float height = max(unpack_mix_float(a_height, drawableVector[ubo_index].height_t), base);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(unpack_mix_float(a_opacity, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    if (opacity <= 0.0) {
        output.position = (float4)0.0;
        return output;
    }
#endif

#if defined(ELEVATION_COLOR)
    float4 color = a_color;
#elif defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = unpack_mix_color(a_color, drawableVector[ubo_index].color_t);
#endif
    bool isDiscarded = modulo(instanceDecimalsEd.x, 2.0) > 0.0;
    if (isDiscarded) {
        output.position = (float4)0.0;
        output.color = (float4)0.0;
        return output;
    }

    float2 nextInstancePos = float2(a_next_outline_pos);
    float2 p1 = instancePos;
    float2 p2 = nextInstancePos;
    float2 edgevector = normalize(p2 - p1);
    float2 own = float2(-edgevector.y, edgevector.x);

    float2 pos_xy = float2(a_pos);
    float3 normal = float3(pos_xy.x == 0.0 ? wall_normal(uint(a_decimals_ed.x), own) : wall_normal(uint(a_next_decimals_ed.x), own), 0.0);
    float t = pos_xy.y;

    float top = height;

    // Over terrain, the extrusion stands on the ground under its polygon's
    // centroid, its base 10 m lower where it is at the ground, so that it
    // meets a slope.
#ifdef TERRAIN
    float ele = a_ground_height.x;
    float z = t > 0.0 ? top + ele : base + ele - (base != 0.0 ? 0.0 : 10.0);
#else
    float ele = 0.0;
    float z = t > 0.0 ? top : base;
#endif

    float2 at = pos_xy.x == 0.0 ? p1 : p2;
    output.position = projectTileFor3D(at, z);
#ifdef WALL_OCCLUSION
#ifdef TERRAIN
    output.wall_height = z - (pos_xy.x == 0.0 ? a_ground_height.y : a_ground_height.z);
#else
    output.wall_height = z;
#endif
#endif

    set_plain_color(output, color, normal, light_of(normal, light_at(at), t, base, height), opacity, z - ele, drawableVector[ubo_index].color_t, at, z);
    return output;
}
",
    ],
    fragment: FILL_EXTRUSION_INSTANCED.fragment,
};

pub(crate) const FILL_EXTRUSION_PATTERN: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
    float4 lighting : TEXCOORD0;
    float2 pos_a : TEXCOORD1;
    float2 pos_b : TEXCOORD2;
#if !defined(HAS_UNIFORM_u_pattern_from)
    nointerpolation float4 pattern_from : TEXCOORD3;
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
    nointerpolation float4 pattern_to : TEXCOORD4;
#endif
#ifdef SHADOWS
    float4 shadow_lighting : TEXCOORD6;
    float4 shadow_coord : TEXCOORD7;
#endif
#ifdef WALL_OCCLUSION
    float wall_height : TEXCOORD5;
#endif
};
",
    vertex: &[
        HLSL_PATTERN_POS,
        LIGHT_AT,
        r"
#ifdef SHADOWS
",
        SHADOW_PROJECT,
        r"
#endif

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if defined(HAS_UNIFORM_u_base)
    float base = props.base;
#else
    float base = unpack_mix_float(input.a_base, drawableVector[ubo_index].base_t);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, base);
#else
    float height = max(unpack_mix_float(input.a_height, drawableVector[ubo_index].height_t), base);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    if (opacity <= 0.0) {
        output.position = (float4)0.0;
        return output;
    }
#endif

    float top = height;
    float3 normal = float3(0.0, 0.0, 1.0);
#ifdef PITCHED_ROOFS

#if defined(HAS_UNIFORM_u_roof_height)
    float roof_height = props.roof_height;
#else
    // The feature's heights at the zooms its height is mixed from: it has
    // none where either is negative.
    float roof_height_t = drawableVector[ubo_index].roof_height_t;
    float roof_height_low = roof_height_t >= 1.0 ? input.a_roof_height.y : input.a_roof_height.x;
    float roof_height_high = roof_height_t <= 0.0 ? input.a_roof_height.x : input.a_roof_height.y;
    float roof_height =
        min(roof_height_low, roof_height_high) < 0.0 ? -1.0 : lerp(roof_height_low, roof_height_high, roof_height_t);
#endif
    float roof_pitch_height = float(input.a_roof.y) / 16.0;
    roof_height = min(roof_height < 0.0 ? roof_pitch_height : roof_height, roof_pitch_height == 0.0 ? 0.0 : max(height - base, 0.0));

    top -= roof_height * (1.0 - float(input.a_roof.x) / 65535.0);
    normal = normalize(float3((float2(input.a_roof.zw) - 32768.0) * (roof_height / (1024.0 * max(roof_pitch_height, 0.0625))), 1.0));
#endif

    float t = 1.0;
    // Over terrain, the extrusion stands on the ground under its polygon's
    // centroid.
#ifdef TERRAIN
    float ele = input.a_ground_height;
#else
    float ele = 0.0;
#endif
    float z = top + ele;
    output.position = projectTileFor3D(float2(input.a_pos), z);
#ifdef WALL_OCCLUSION
    output.wall_height = 1.0e9;
#endif

#if defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from = tilePropsVector[ubo_index].pattern_from;
#else
    float4 pattern_from = float4(input.a_pattern_from);
    output.pattern_from = pattern_from;
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = float4(input.a_pattern_to);
    output.pattern_to = pattern_to;
#endif

    float2 pattern_tl_a = pattern_from.xy;
    float2 pattern_br_a = pattern_from.zw;
    float2 pattern_tl_b = pattern_to.xy;
    float2 pattern_br_b = pattern_to.zw;

#if defined(HAS_UNIFORM_u_pattern_pixel_ratio)
    float pixel_ratio_a = tilePropsVector[ubo_index].pixel_ratio_from;
    float pixel_ratio_b = tilePropsVector[ubo_index].pixel_ratio_to;
#else
    float pixel_ratio_a = input.a_pattern_pixel_ratio.x;
    float pixel_ratio_b = input.a_pattern_pixel_ratio.x;
#endif
    float tileZoomRatio = drawableVector[ubo_index].tile_ratio;
    float fromScale = props.from_scale;
    float toScale = props.to_scale;

    float2 display_size_a = (pattern_br_a - pattern_tl_a) / pixel_ratio_a;
    float2 display_size_b = (pattern_br_b - pattern_tl_b) / pixel_ratio_b;

    float2 pos = float2(input.a_pos); // extrusion top

    float4 lighting = float4(0.0, 0.0, 0.0, 1.0);
    float ndotl = clamp(dot(normal, light_at(pos)), 0.0, 1.0);
    float directional = lerp((1.0 - props.light_intensity), max((0.5 + props.light_intensity), 1.0), ndotl);
    float gradient = 1.0;

    if (normal.z == 0.0) {
        float fMin = lerp(0.7, 0.98, 1.0 - props.light_intensity);
        float factor = clamp((t + max(base, 0.0)) * sqrt(max(height, 0.0) / 150.0), fMin, 1.0);
        gradient = (1.0 - props.vertical_gradient) + (props.vertical_gradient * factor);
        directional *= gradient;
    }

    float3 min_light = lerp((float3)0.0, (float3)0.3, 1.0 - props.light_color);
    lighting.rgb += clamp(directional * props.light_color, min_light, (float3)1.0);
    lighting *= opacity;

    output.lighting = lighting;
#ifdef SHADOWS
    float4 shadow_lighting = float4(0.0, 0.0, 0.0, 1.0);
    float shadow_directional = (1.0 - props.light_intensity) * gradient;
    shadow_lighting.rgb += clamp(shadow_directional * props.light_color, min_light, (float3)1.0);
    output.shadow_lighting = shadow_lighting * opacity;
    float bias_m = props.shadow_params.y;
    float2 biased_pos = pos - normal.xy * (bias_m * drawableVector[ubo_index].shadow_globe.w);
    float biased_z = z + normal.z * bias_m;
    output.shadow_coord = float4(
        shadow_coord_3d(
            biased_pos,
            biased_z,
            drawableVector[ubo_index].shadow_flat,
            props.shadow_flat_z,
            drawableVector[ubo_index].shadow_globe.xyz,
            props.shadow_globe_row0.xyz,
            props.shadow_globe_row1.xyz,
            props.shadow_globe_row2.xyz
        ),
        ndotl
    );
#endif
    output.pos_a = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper, drawableVector[ubo_index].pixel_coord_lower, fromScale * display_size_a, tileZoomRatio, pos);
    output.pos_b = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper, drawableVector[ubo_index].pixel_coord_lower, toScale * display_size_b, tileZoomRatio, pos);
    return output;
}
",
    ],
    fragment: &[
        WALL_OCCLUSION,
        r"
#ifdef SHADOWS
",
        SHADOW_SAMPLE,
        r"
#endif

float4 main(Varyings input) : SV_Target {
#if defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from = tilePropsVector[ubo_index].pattern_from;
#else
    float4 pattern_from = input.pattern_from;
#endif
#if defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = input.pattern_to;
#endif

    float2 pattern_tl_a = pattern_from.xy;
    float2 pattern_br_a = pattern_from.zw;
    float2 pattern_tl_b = pattern_to.xy;
    float2 pattern_br_b = pattern_to.zw;
    float2 texsize = tilePropsVector[ubo_index].texsize;

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color1 = (float4)0.0;
    if (props.fade < 1.0) {
        float2 imagecoord = modulo(input.pos_a, 1.0);
        float2 pos = atlas_pos(pattern_tl_a / texsize, (pattern_br_a - pattern_tl_a) / texsize * imagecoord);
        color1 = image_texture.Sample(image_sampler, pos);
    }
    float4 color2 = (float4)0.0;
    if (props.fade > 0.0) {
        float2 imagecoord_b = modulo(input.pos_b, 1.0);
        float2 pos2 = atlas_pos(pattern_tl_b / texsize, (pattern_br_b - pattern_tl_b) / texsize * imagecoord_b);
        color2 = image_texture.Sample(image_sampler, pos2);
    }

    float4 lighting = input.lighting;
#ifdef SHADOWS
    if (input.shadow_coord.w > 0.0) {
        float shadow_bias = props.shadow_params.z + props.shadow_params.w * (1.0 - input.shadow_coord.w);
        float shadow_weight = props.shadow_params.x * shadow_occluded(input.shadow_coord.xyz, shadow_bias);
        lighting = lerp(lighting, input.shadow_lighting, shadow_weight);
    }
#endif
    float4 color = lerp(color1, color2, props.fade) * lighting;
#ifdef WALL_OCCLUSION
    color.rgb *= wall_occlusion(input.wall_height);
#endif
    return color;
}
",
    ],
};

pub(crate) const FILL_EXTRUSION_PATTERN_INSTANCED: HlslSource = HlslSource {
    shared: FILL_EXTRUSION_PATTERN.shared,
    vertex: &[
        HLSL_PATTERN_POS,
        WALL_NORMAL,
        LIGHT_AT,
        r"
#ifdef SHADOWS
",
        SHADOW_PROJECT,
        r"
#endif

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    float2 instancePos = float2(input.a_outline_pos);
    float2 instanceDecimalsEd = float2(input.a_decimals_ed);

#if defined(HAS_UNIFORM_u_base)
    float base = props.base;
#else
    float base = unpack_mix_float(input.a_base, drawableVector[ubo_index].base_t);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, base);
#else
    float height = max(unpack_mix_float(input.a_height, drawableVector[ubo_index].height_t), base);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    if (opacity <= 0.0) {
        output.position = (float4)0.0;
        return output;
    }
#endif
    bool isDiscarded = modulo(instanceDecimalsEd.x, 2.0) > 0.0;
    if (isDiscarded) {
        output.position = (float4)0.0;
        return output;
    }

    float2 nextInstancePos = float2(input.a_next_outline_pos);
    float2 nextInstanceDecimalsEd = float2(input.a_next_decimals_ed);

    float2 p1 = instancePos;
    float2 p2 = nextInstancePos;
    float2 edgevector = normalize(p2 - p1);
    float2 own = float2(-edgevector.y, edgevector.x);

    float2 pos_xy = float2(input.a_pos);
    float3 normal = float3(pos_xy.x == 0.0 ? wall_normal(uint(input.a_decimals_ed.x), own) : wall_normal(uint(input.a_next_decimals_ed.x), own), 0.0);
    float edgedistance = pos_xy.x == 0.0 ? nextInstanceDecimalsEd.y : instanceDecimalsEd.y;
    float t = pos_xy.y;

    float top = height;
#ifdef PITCHED_ROOFS

#if defined(HAS_UNIFORM_u_roof_height)
    float roof_height = props.roof_height;
#else
    // The feature's heights at the zooms its height is mixed from: it has
    // none where either is negative.
    float roof_height_t = drawableVector[ubo_index].roof_height_t;
    float roof_height_low = roof_height_t >= 1.0 ? input.a_roof_height.y : input.a_roof_height.x;
    float roof_height_high = roof_height_t <= 0.0 ? input.a_roof_height.x : input.a_roof_height.y;
    float roof_height =
        min(roof_height_low, roof_height_high) < 0.0 ? -1.0 : lerp(roof_height_low, roof_height_high, roof_height_t);
#endif
    float roof_pitch_height = float(input.a_roof.y) / 16.0;
    roof_height = min(roof_height < 0.0 ? roof_pitch_height : roof_height, roof_pitch_height == 0.0 ? 0.0 : max(height - base, 0.0));

    top -= roof_height * (1.0 - float(pos_xy.x == 0.0 ? input.a_roof.x : input.a_roof.z) / 65535.0);
#endif

    // Over terrain, the extrusion stands on the ground under its polygon's
    // centroid, its base 10 m lower where it is at the ground, so that it
    // meets a slope.
#ifdef TERRAIN
    float ele = input.a_ground_height.x;
    float z = t > 0.0 ? top + ele : base + ele - (base != 0.0 ? 0.0 : 10.0);
#else
    float ele = 0.0;
    float z = t > 0.0 ? top : base;
#endif

    float2 at = pos_xy.x == 0.0 ? p1 : p2;
    output.position = projectTileFor3D(at, z);
#ifdef WALL_OCCLUSION
#ifdef TERRAIN
    output.wall_height = z - (pos_xy.x == 0.0 ? input.a_ground_height.y : input.a_ground_height.z);
#else
    output.wall_height = z;
#endif
#endif

#if defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from = tilePropsVector[ubo_index].pattern_from;
#else
    float4 pattern_from = float4(input.a_pattern_from);
    output.pattern_from = pattern_from;
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = float4(input.a_pattern_to);
    output.pattern_to = pattern_to;
#endif

    float2 pattern_tl_a = pattern_from.xy;
    float2 pattern_br_a = pattern_from.zw;
    float2 pattern_tl_b = pattern_to.xy;
    float2 pattern_br_b = pattern_to.zw;

#if defined(HAS_UNIFORM_u_pattern_pixel_ratio)
    float pixel_ratio_a = tilePropsVector[ubo_index].pixel_ratio_from;
    float pixel_ratio_b = tilePropsVector[ubo_index].pixel_ratio_to;
#else
    float pixel_ratio_a = input.a_pattern_pixel_ratio.x;
    float pixel_ratio_b = input.a_pattern_pixel_ratio.x;
#endif
    float tileZoomRatio = drawableVector[ubo_index].tile_ratio;
    float fromScale = props.from_scale;
    float toScale = props.to_scale;

    float2 display_size_a = (pattern_br_a - pattern_tl_a) / pixel_ratio_a;
    float2 display_size_b = (pattern_br_b - pattern_tl_b) / pixel_ratio_b;

    float2 pos = float2(edgedistance, z * drawableVector[ubo_index].height_factor); // extrusion side

    float4 lighting = float4(0.0, 0.0, 0.0, 1.0);
    float ndotl = clamp(dot(normal, light_at(at)), 0.0, 1.0);
    float directional = lerp((1.0 - props.light_intensity), max((0.5 + props.light_intensity), 1.0), ndotl);
    float gradient = 1.0;

    if (normal.z == 0.0) {
        float fMin = lerp(0.7, 0.98, 1.0 - props.light_intensity);
        float factor = clamp((t + max(base, 0.0)) * sqrt(max(height, 0.0) / 150.0), fMin, 1.0);
        gradient = (1.0 - props.vertical_gradient) + (props.vertical_gradient * factor);
        directional *= gradient;
    }

    float3 min_light = lerp((float3)0.0, (float3)0.3, 1.0 - props.light_color);
    lighting.rgb += clamp(directional * props.light_color, min_light, (float3)1.0);
    lighting *= opacity;

    output.lighting = lighting;
#ifdef SHADOWS
    float4 shadow_lighting = float4(0.0, 0.0, 0.0, 1.0);
    float shadow_directional = (1.0 - props.light_intensity) * gradient;
    shadow_lighting.rgb += clamp(shadow_directional * props.light_color, min_light, (float3)1.0);
    output.shadow_lighting = shadow_lighting * opacity;
    float bias_m = props.shadow_params.y;
    float2 biased_pos = at - normal.xy * (bias_m * drawableVector[ubo_index].shadow_globe.w);
    float biased_z = z + normal.z * bias_m;
    output.shadow_coord = float4(
        shadow_coord_3d(
            biased_pos,
            biased_z,
            drawableVector[ubo_index].shadow_flat,
            props.shadow_flat_z,
            drawableVector[ubo_index].shadow_globe.xyz,
            props.shadow_globe_row0.xyz,
            props.shadow_globe_row1.xyz,
            props.shadow_globe_row2.xyz
        ),
        ndotl
    );
#endif
    output.pos_a = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper, drawableVector[ubo_index].pixel_coord_lower, fromScale * display_size_a, tileZoomRatio, pos);
    output.pos_b = get_pattern_pos(drawableVector[ubo_index].pixel_coord_upper, drawableVector[ubo_index].pixel_coord_lower, toScale * display_size_b, tileZoomRatio, pos);
    return output;
}
",
    ],
    fragment: FILL_EXTRUSION_PATTERN.fragment,
};

pub(crate) const FILL_EXTRUSION_GROUND_OCCLUSION: HlslSource = HlslSource {
    shared: r"
struct Varyings {
    float4 position : SV_Position;
#ifndef OCCLUSION_RESOLVE
    float2 from_wall : TEXCOORD0;
    nointerpolation float2 wall : TEXCOORD1;
#endif
};
",
    vertex: &[r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    output.position = (float4)0.0;
#ifndef OCCLUSION_RESOLVE
    output.from_wall = (float2)0.0;
    output.wall = (float2)0.0;
#endif

    // An instance that ends a ring has no wall.
    if (modulo(float(input.a_decimals_ed.x), 2.0) > 0.0) {
        return output;
    }

#if defined(HAS_UNIFORM_u_base)
    float base = max(props.base, 0.0);
#else
    float base = max(unpack_mix_float(input.a_base, drawableVector[ubo_index].base_t), 0.0);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, 0.0);
#else
    float height = max(unpack_mix_float(input.a_height, drawableVector[ubo_index].height_t), 0.0);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(unpack_mix_float(input.a_opacity, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
#endif

    // What stands on the ground darkens it: a base in the air fades as the
    // ground does away from a wall, and a wall lower than the radius darkens
    // less.
    float radius = drawableVector[ubo_index].ground_occlusion_radius.x;
    float lifted = 1.0 - clamp(base / radius, 0.0, 1.0);
    float strength = drawableVector[ubo_index].ground_occlusion_intensity * opacity * lifted * sqrt(lifted) * clamp((height - base) / radius, 0.0, 1.0);
    if (strength <= 0.0) {
        return output;
    }

    // The quad's corner: x picks the wall's end, y the side of the wall.
    float2 p1 = float2(input.a_outline_pos);
    float2 p2 = float2(input.a_next_outline_pos);
    float span = distance(p1, p2);
    float2 along = span > 0.0 ? (p2 - p1) / span : float2(1.0, 0.0);
    float2 corner = float2(input.a_pos);
    float end = corner.x;
    float side = 2.0 * corner.y - 1.0;
    float reach = drawableVector[ubo_index].ground_occlusion_radius.y;
    float2 at = lerp(p1, p2, end) + (along * (2.0 * end - 1.0) + float2(-along.y, along.x) * side) * reach;
    output.position = projectTileFor3D(at, 0.0);

#ifndef OCCLUSION_RESOLVE
    // Along the wall from its first end and across it, in radii, then the
    // wall's length in radii and how much it darkens the ground at it.
    output.from_wall = float2(lerp(-1.0, span / reach + 1.0, end), side);
    output.wall = float2(span / reach, strength);
#endif
    return output;
}
"],
    fragment: &[r"
float4 main(Varyings input) : SV_Target {
    float4 fragColor = 0;
#ifdef OCCLUSION_RESOLVE
    // The target's texel at the fragment's pixel.
    float occluded = ground_occlusion_texture.Sample(ground_occlusion_sampler, input.position.xy / paintParams.world_size).r;
    fragColor = float4(0.0, 0.0, 0.0, occluded);
#else
    // The distance to the wall, in radii.
    float beyond = max(max(-input.from_wall.x, input.from_wall.x - input.wall.x), 0.0);
    float nearness = max(1.0 - length(float2(beyond, input.from_wall.y)), 0.0);
    fragColor = input.wall.y * nearness * sqrt(nearness);
#endif
    return fragColor;
}
"],
};
