use mln_engine::draw::shadow::hlsl::{SHADOW_PROJECT, SHADOW_SAMPLE};
use mln_gfx::shaders::source::HlslSource;

use crate::layers::pattern::HLSL_PATTERN_POS;

const WALL_NORMAL: &str = mln_gfx::minify_hlsl!(
    r"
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
"
);

const SHADE: &str = mln_gfx::minify_hlsl!(
    r"
// Only the increase above the implicit ambient level comes from the sun.
// The implicit light's minimum color is part of the ambient contribution.
float3 lit_color(float3 base, float peak, float facing, float gradient, float ambient_visibility) {
    float low = 1.0 - props.light_intensity;
    float3 sun = props.light_color;
    float direct = (peak - low) * facing;
    if (props.ambient_light.w > 0.0) {
        float3 lighting = props.ambient_light.rgb * ambient_visibility + direct * sun;
        return clamp(base * lighting * gradient, (float3)0.0, (float3)1.0);
    }
    float implicit_light = (low * ambient_visibility + direct) * gradient;
    float3 minimum = 0.3 * ambient_visibility * (1.0 - sun);
    return clamp(base * implicit_light * sun, minimum, (float3)1.0);
}

float4 shade(float4 color, float2 light, float opacity, float ambient_visibility) {
    float luminance = color.r * 0.2126 + color.g * 0.7152 + color.b * 0.0722;
    float peak = max(1.0 - luminance + props.light_intensity, 1.0);
    float3 lit = lit_color(color.rgb + 0.03, peak, light.x, light.y, ambient_visibility);
    return float4(lit, 1.0) * opacity;
}
"
);

const LIGHT_AT: &str = mln_gfx::minify_hlsl!(
    r"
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
    float3 turned = float3(-dot(light, east), -dot(light, south), dot(light, up));
    return lerp(props.light_position, turned, MLN_PROJECTION.projection_transition);
#else
    return props.light_position;
#endif
}
"
);

const PLAIN_COLOR: &str = mln_gfx::minify_hlsl!(
    r"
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
float4 extrusion_shadow_coord(float2 pos, float z, float ndotl) {
    float3 coord = shadow_coord_3d(
        pos,
        z,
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
#elif defined(WALL_OCCLUSION)
    output.color = color;
    output.light = float3(light, opacity);
#else
    output.color = shade(color, light, opacity, 1.0);
#endif
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
#ifdef ELEVATION_COLOR
    output.shadow_color = (float4)0.0;
#else
    output.shadow_color = shade(color, float2(0.0, light.y), opacity, 1.0);
#endif
#endif
    output.shadow_coord = extrusion_shadow_coord(pos, world_z, light.x);
#endif
}
"
);

const WALL_OCCLUSION: &str = mln_gfx::minify_hlsl!(
    r"
#ifdef WALL_OCCLUSION

// The fraction of ambient light reaching the wall at this height in meters.
float wall_occlusion(float height) {
    float nearness = 1.0 - clamp(height / props.wall_occlusion_radius, 0.0, 1.0);
    return 1.0 - props.wall_occlusion_intensity * nearness * sqrt(nearness);
}
#endif
"
);

macro_rules! plain_fragment_hlsl {
    ($elev_base:expr) => {
        concat!(
            r"
#ifdef ELEVATION_COLOR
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

// The extrusion's color at `elevation` meters above the ground, from its
// `run` of colors (start texel, number of steps, interpolation factor), a
// quarter of a meter between steps, each step holding the colors at its
// first zoom and at its second.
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

float4 main(Varyings input) : SV_Target {
#ifdef SHADOWS
    float shadow_weight = props.shadow_params.x * shadow_occluded(input.shadow_coord.xyz, props.shadow_params.y, props.shadow_params.z, input.shadow_coord.w > 0.0, true);
#endif
#ifdef PARTIAL_TILE",
            crate::layers::tile_coverage::clip_hlsl!(),
            r"
#endif
#ifdef WALL_OCCLUSION
#ifdef ELEVATION_COLOR
    float4 base_color = ",
            $elev_base,
            r";
#else
    float4 base_color = input.color;
#endif
    float2 light = input.light.xy;
#ifdef SHADOWS
    light.x *= 1.0 - shadow_weight;
#endif
    float4 color = shade(base_color, light, input.light.z, wall_occlusion(input.wall_height));
#else
    float4 color = input.color;
#ifdef SHADOWS
    color = lerp(color, input.shadow_color, shadow_weight);
#endif
#ifdef ELEVATION_COLOR
    // A roof with a color of its own was already lit at the vertices.
    if (color.a <= 0.0) {
#ifdef SHADOWS
        float2 light_xy = float2(input.light.x * (1.0 - shadow_weight), input.light.y);
#else
        float2 light_xy = input.light.xy;
#endif
        color = shade(elevation_color(input.elevation, input.run), light_xy, input.light.z, 1.0);
    }
#endif
#endif
    return mln_fog(color, input.position);
}
"
        )
    };
}

pub(crate) const FILL_EXTRUSION: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
#ifdef PARTIAL_TILE
    float2 tile_at : TEXCOORD8;
#endif
    float4 color : TEXCOORD0;
#ifdef ELEVATION_COLOR
    float elevation : TEXCOORD1;
    nointerpolation float3 run : TEXCOORD2;
#endif
#if defined(ELEVATION_COLOR) || defined(WALL_OCCLUSION)
    float3 light : TEXCOORD3;
#endif
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
    float4 shadow_color : TEXCOORD5;
#endif
    float4 shadow_coord : TEXCOORD6;
#endif
#ifdef WALL_OCCLUSION
    float wall_height : TEXCOORD4;
#endif
};
"
    ),
    vertex: &[
        SHADE,
        LIGHT_AT,
        mln_gfx::minify_hlsl!(
            r"
#ifdef SHADOWS
"
        ),
        SHADOW_PROJECT,
        mln_gfx::minify_hlsl!(
            r"
#endif
"
        ),
        PLAIN_COLOR,
        mln_gfx::minify_hlsl!(
            r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if defined(HAS_UNIFORM_u_base)
    float base = props.base;
#else
    float base = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].base_t);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, base);
#else
    float height = max(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].height_t), base);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    if (opacity <= 0.0) {
        output.position = (float4)0.0;
        return output;
    }
#endif

    // The walls' color, which a roof without one of its own has.
#if defined(ELEVATION_COLOR) && !defined(HAS_UNIFORM_u_color)
    float4 color = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u);
#elif defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u, drawableVector[ubo_index].color_t);
#endif
    // The roof's color: the layer's, or the feature's. It has one unless
    // the values the color is of are negative.
#if defined(HAS_UNIFORM_u_roof_color)
    bool roofed = props.roof_color.x >= 0.0;
    float4 roof_color = props.roof_color;
#else
    float roof_color_t = drawableVector[ubo_index].roof_color_t;
    float4 roof_colors = row_color_stops(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 24u);
    bool roofed = (roof_color_t >= 1.0 || roof_colors.x >= 0.0) && (roof_color_t <= 0.0 || roof_colors.z >= 0.0);
    float4 roof_color = unpack_mix_color(roof_colors, roof_color_t);
#endif
#if !defined(ELEVATION_COLOR)
    if (roofed) {
        color = roof_color;
    }
#endif

    float top = height;
    float2 roof_pos = float2(input.a_pos);
    float3 normal = float3(0.0, 0.0, 1.0);
#ifdef PITCHED_ROOFS

#if defined(HAS_UNIFORM_u_roof_height)
    float roof_height = props.roof_height;
#else
    // The feature's heights at the zooms its height is mixed from: it has
    // none where either is negative.
    float roof_height_t = drawableVector[ubo_index].roof_height_t;
    float2 roof_heights = row_stops(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 16u);
    float roof_height_low = roof_height_t >= 1.0 ? roof_heights.y : roof_heights.x;
    float roof_height_high = roof_height_t <= 0.0 ? roof_heights.x : roof_heights.y;
    float roof_height =
        min(roof_height_low, roof_height_high) < 0.0 ? -1.0 : lerp(roof_height_low, roof_height_high, roof_height_t);
#endif
    float roof_pitch_height = float(input.a_roof.y) / 16.0;
    roof_height = min(roof_height < 0.0 ? roof_pitch_height : roof_height, roof_pitch_height == 0.0 ? 0.0 : max(height - base, 0.0));

    top -= roof_height * (1.0 - float(input.a_roof.x) / 65535.0);
    bool down = (input.a_decimals_ed.x & 16u) != 0u && roof_height > 0.0;
    normal = normalize(float3((float2(input.a_roof.zw) - 32768.0) * (roof_height / (1024.0 * max(roof_pitch_height, 0.0625))), 1.0)) * (down ? -1.0 : 1.0);
    if (roof_pitch_height > 0.0 && (input.a_decimals_ed.x & (roof_height == 0.0 ? 8u : 4u)) != 0u) {
        roof_pos = float2(0.0, 0.0);
    }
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
#ifdef PARTIAL_TILE
    output.tile_at = (roof_pos - drawableVector[ubo_index].tile_part.xy) * drawableVector[ubo_index].tile_part.zw;
#endif
    output.position = projectTileFor3D(roof_pos, z);
#ifdef WALL_OCCLUSION
    output.wall_height = 1.0e9;
#endif

    float2 light = light_of(normal, light_at(roof_pos), t, base, height);
    set_plain_color(output, color, normal, light, opacity, z - ele, drawableVector[ubo_index].color_t, roof_pos, z);
#if defined(ELEVATION_COLOR) && !defined(WALL_OCCLUSION)
    if (roofed) {
        output.color = shade(roof_color, light, opacity, 1.0);
#ifdef SHADOWS
        output.shadow_color = shade(roof_color, float2(0.0, light.y), opacity, 1.0);
#endif
    }
#endif
    return output;
}
"
        ),
    ],
    fragment: &[
        SHADE,
        WALL_OCCLUSION,
        mln_gfx::minify_hlsl!(
            r"
#ifdef SHADOWS
"
        ),
        SHADOW_SAMPLE,
        mln_gfx::minify_hlsl!(
            r"
#endif
"
        ),
        mln_gfx::minify_hlsl!(plain_fragment_hlsl!("elevation_color(input.elevation, input.run)")),
    ],
};

pub(crate) const FILL_EXTRUSION_INSTANCED: HlslSource = HlslSource {
    shared: FILL_EXTRUSION.shared,
    vertex: &[
        WALL_NORMAL,
        SHADE,
        LIGHT_AT,
        mln_gfx::minify_hlsl!(
            r"
#ifdef SHADOWS
"
        ),
        SHADOW_PROJECT,
        mln_gfx::minify_hlsl!(
            r"
#endif
"
        ),
        PLAIN_COLOR,
        mln_gfx::minify_hlsl!(
            r"
Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;

    float2 instancePos = float2(input.a_outline_pos);
    float2 instanceDecimalsEd = float2(input.a_decimals_ed);

#if defined(HAS_UNIFORM_u_base)
    float base = props.base;
#else
    float base = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].base_t);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, base);
#else
    float height = max(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].height_t), base);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    if (opacity <= 0.0) {
        output.position = (float4)0.0;
        return output;
    }
#endif

#if defined(ELEVATION_COLOR) && !defined(HAS_UNIFORM_u_color)
    float4 color = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u);
#elif defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = row_color(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u, drawableVector[ubo_index].color_t);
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
    float2 roof_heights = row_stops(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 16u);
    float roof_height_low = roof_height_t >= 1.0 ? roof_heights.y : roof_heights.x;
    float roof_height_high = roof_height_t <= 0.0 ? roof_heights.x : roof_heights.y;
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
#ifdef PARTIAL_TILE
    output.tile_at = (at - drawableVector[ubo_index].tile_part.xy) * drawableVector[ubo_index].tile_part.zw;
#endif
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
"
        ),
    ],
    fragment: FILL_EXTRUSION.fragment,
};

macro_rules! coalesced_base_and_height_hlsl {
    ($feature:expr) => {
        concat!(
            r"
#if !defined(HAS_UNIFORM_u_base) && !defined(HAS_UNIFORM_u_height) && defined(SOURCE_ROWS)
    uint base_off = (drawableVector[ubo_index].row_layout >> 4u) & 15u;
    uint height_off = (drawableVector[ubo_index].row_layout >> 8u) & 15u;
    uint row_base = ",
            $feature,
            r" * (drawableVector[ubo_index].row_layout & 15u);
    float4 base_quad = row_quad(ROW_DATA, row_base + (base_off >> 2u));
    float base = base_quad[base_off & 3u];
    float4 height_quad;
    if ((base_off >> 2u) == (height_off >> 2u)) {
        height_quad = base_quad;
    } else {
        height_quad = row_quad(ROW_DATA, row_base + (height_off >> 2u));
    }
    float height = max(height_quad[height_off & 3u], base);
#else
#if defined(HAS_UNIFORM_u_base)
    float base = props.base;
#else
    float base = row_number(ROW_DATA, ",
            $feature,
            r", drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].base_t);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, base);
#else
    float height = max(row_number(ROW_DATA, ",
            $feature,
            r", drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].height_t), base);
#endif
#endif
"
        )
    };
}

macro_rules! unified_plain_finish_hlsl {
    ($feature:expr, $local_ground:expr) => {
        concat!(
            r"
#ifdef PARTIAL_TILE
    output.tile_at = (at - drawableVector[ubo_index].tile_part.xy) * drawableVector[ubo_index].tile_part.zw;
#endif
    output.position = projectTileFor3D(at, z);
#ifdef DEPTH_ONLY
    return output;
#else
#ifdef WALL_OCCLUSION
#ifdef TERRAIN
    if (is_roof) {
        output.wall_height = 1.0e9;
    } else {
        output.wall_height = z - (",
            $local_ground,
            r");
    }
#else
    output.wall_height = is_roof ? 1.0e9 : z;
#endif
#endif

#if defined(ELEVATION_COLOR) && !defined(HAS_UNIFORM_u_color)
    float4 color = row_block(ROW_DATA, ",
            $feature,
            r", drawableVector[ubo_index].row_layout, 20u);
#elif defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = row_color(ROW_DATA, ",
            $feature,
            r", drawableVector[ubo_index].row_layout, 20u, drawableVector[ubo_index].color_t);
#endif

    bool roofed = false;
    float4 roof_color = (float4)0.0;
    if (is_roof) {
#if defined(HAS_UNIFORM_u_roof_color)
        roofed = props.roof_color.x >= 0.0;
        roof_color = props.roof_color;
#else
        float roof_color_t = drawableVector[ubo_index].roof_color_t;
        float4 roof_colors = row_color_stops(ROW_DATA, ",
            $feature,
            r", drawableVector[ubo_index].row_layout, 24u);
        roofed = (roof_color_t >= 1.0 || roof_colors.x >= 0.0) && (roof_color_t <= 0.0 || roof_colors.z >= 0.0);
        roof_color = unpack_mix_color(roof_colors, roof_color_t);
#endif
#if !defined(ELEVATION_COLOR)
        if (roofed) {
            color = roof_color;
        }
#endif
    }

    float2 light = light_of(normal, light_at(at), t, base, height);
    set_plain_color(output, color, normal, light, opacity, z - ele, drawableVector[ubo_index].color_t, at, z);
#ifdef ELEVATION_COLOR
    if (roofed) {
#ifdef WALL_OCCLUSION
        output.color = float4(roof_color.rgb, 1.0);
#else
        output.color = shade(roof_color, light, opacity, 1.0);
#ifdef SHADOWS
        output.shadow_color = shade(roof_color, float2(0.0, light.y), opacity, 1.0);
#endif
#endif
    }
#endif
    return output;
#endif
"
        )
    };
}

const UNIFIED_SHARED: &str = mln_gfx::minify_hlsl!(
    r"
#ifdef DEPTH_ONLY
struct Varyings {
    float4 position : SV_Position;
#ifdef PARTIAL_TILE
    float2 tile_at : TEXCOORD8;
#endif
};
#else
struct Varyings {
    float4 position : SV_Position;
#ifdef PARTIAL_TILE
    float2 tile_at : TEXCOORD8;
#endif
    float4 color : TEXCOORD0;
#ifdef ELEVATION_COLOR
    float elevation : TEXCOORD1;
    nointerpolation float3 run : TEXCOORD2;
#endif
#if defined(ELEVATION_COLOR) || defined(WALL_OCCLUSION)
    float3 light : TEXCOORD3;
#endif
#ifdef SHADOWS
#ifndef WALL_OCCLUSION
    float4 shadow_color : TEXCOORD5;
#endif
    float4 shadow_coord : TEXCOORD6;
#endif
#ifdef WALL_OCCLUSION
    float wall_height : TEXCOORD4;
#endif
};
#endif
"
);

const UNIFIED_FRAGMENT: &[&str] = &[
    mln_gfx::minify_hlsl!(
        r"
#ifdef DEPTH_ONLY
float4 main(Varyings input) : SV_Target {
#ifdef PARTIAL_TILE"
    ),
    mln_gfx::minify_hlsl!(crate::layers::tile_coverage::clip_hlsl!()),
    mln_gfx::minify_hlsl!(
        r"
#endif
    return (float4)0.0;
}
#else
"
    ),
    SHADE,
    WALL_OCCLUSION,
    mln_gfx::minify_hlsl!(
        r"
#ifdef SHADOWS
"
    ),
    SHADOW_SAMPLE,
    mln_gfx::minify_hlsl!(
        r"
#endif
"
    ),
    mln_gfx::minify_hlsl!(plain_fragment_hlsl!(
        "input.color.a > 0.0 ? input.color : elevation_color(input.elevation, input.run)"
    )),
    mln_gfx::minify_hlsl!(
        r"
#endif
"
    ),
];

pub(crate) const FILL_EXTRUSION_PULLED: HlslSource = HlslSource {
    shared: UNIFIED_SHARED,
    vertex: &[
        mln_gfx::minify_hlsl!(
            r"
#ifndef DEPTH_ONLY
"
        ),
        WALL_NORMAL,
        SHADE,
        LIGHT_AT,
        mln_gfx::minify_hlsl!(
            r"
#ifdef SHADOWS
"
        ),
        SHADOW_PROJECT,
        mln_gfx::minify_hlsl!(
            r"
#endif
"
        ),
        PLAIN_COLOR,
        mln_gfx::minify_hlsl!(
            r"
#endif

Varyings main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    Varyings output = (Varyings)0;
    // Each bucket vertex occupies 5 contiguous indices (`5 * local + slot`):
    // `0..3` are the 4 wall quad corners and `4` is the roof vertex, keeping
    // the index range dense for mobile TBDR GPUs. Bit 30 of `first_instance`
    // selects wide roof-only indexing (`0 + vid`) for oversized polygons.
    const uint inst = instance_id + first_instance;
    const uint vid = vertex_id + first_vertex;
    const bool roof_wide = (inst & 0x40000000u) != 0u;
    const uint base_idx = inst & 0x3fffffffu;
    const uint local = roof_wide ? vid : (vid / 5u);
    const uint slot = roof_wide ? 4u : (vid - local * 5u);
    const bool is_roof = slot == 4u;
    const uint idx = base_idx + local;

    const uint stride = 2u + (drawableVector[ubo_index].row_layout >> 31u);
    const uint vertex_count = drawableVector[ubo_index].vertex_count;
    if (idx >= vertex_count) {
        output.position = (float4)0.0;
        return output;
    }
    const uint vertex_at = stride * idx;
    const uint pos_word = wallVertices[vertex_at];
    const uint decimals_ed_word = wallVertices[vertex_at + 1u];
    const float2 p1 = float2(float(int(pos_word << 16u) >> 16), float(int(pos_word) >> 16));
    const uint dec1 = decimals_ed_word & 0xffffu;
#if !defined(HAS_UNIFORM_u_base) || !defined(HAS_UNIFORM_u_color) || !defined(HAS_UNIFORM_u_height) || !defined(HAS_UNIFORM_u_opacity) || !defined(HAS_UNIFORM_u_roof_color)
    const uint a_feature = wallVertices[vertex_at + 2u];
#else
    const uint a_feature = 0u;
#endif
"
        ),
        mln_gfx::minify_hlsl!(coalesced_base_and_height_hlsl!("a_feature")),
        mln_gfx::minify_hlsl!(
            r"
#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(row_number(ROW_DATA, a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
    if (opacity <= 0.0) {
        output.position = (float4)0.0;
        return output;
    }
#endif

    float2 at;
    float t;
#ifndef DEPTH_ONLY
    float3 normal;
    uint pos_x = 0u;
#endif
    if (is_roof) {
        at = p1;
        t = 1.0;
#ifndef DEPTH_ONLY
        normal = float3(0.0, 0.0, 1.0);
#endif
    } else {
        if ((dec1 & 1u) != 0u || idx + 1u >= vertex_count) {
            output.position = (float4)0.0;
            return output;
        }
        const uint next_pos_word = wallVertices[vertex_at + stride];
        const float2 p2 = float2(float(int(next_pos_word << 16u) >> 16), float(int(next_pos_word) >> 16));
        const uint corner_x = slot < 2u ? 1u : 0u;
        at = corner_x != 0u ? p2 : p1;
        t = float(slot & 1u);
#ifndef DEPTH_ONLY
        pos_x = corner_x;
        const uint next_dec = wallVertices[vertex_at + stride + 1u] & 0xffffu;
        float2 edgevector = normalize(p2 - p1);
        float2 own = float2(-edgevector.y, edgevector.x);
        normal = float3(corner_x == 0u ? wall_normal(dec1, own) : wall_normal(next_dec, own), 0.0);
#endif
    }

#ifdef TERRAIN
#ifdef WALL_OCCLUSION
    float ele = wallHeights[2u * idx];
#else
    float ele = wallHeights[idx];
#endif
    float z = t > 0.0 ? height + ele : base + ele - (base != 0.0 ? 0.0 : 10.0);
#else
    float ele = 0.0;
    float z = t > 0.0 ? height : base;
#endif
"
        ),
        mln_gfx::minify_hlsl!(unified_plain_finish_hlsl!(
            "a_feature",
            "pos_x == 0u ? wallHeights[2u * idx + 1u] : wallHeights[2u * idx + 3u]"
        )),
        mln_gfx::minify_hlsl!(
            r"
}
"
        ),
    ],
    fragment: UNIFIED_FRAGMENT,
};

pub(crate) const FILL_EXTRUSION_UNIFIED: HlslSource = HlslSource {
    shared: UNIFIED_SHARED,
    vertex: &[
        mln_gfx::minify_hlsl!(
            r"
#ifndef DEPTH_ONLY
"
        ),
        SHADE,
        LIGHT_AT,
        mln_gfx::minify_hlsl!(
            r"
#ifdef SHADOWS
"
        ),
        SHADOW_PROJECT,
        mln_gfx::minify_hlsl!(
            r"
#endif
"
        ),
        PLAIN_COLOR,
        mln_gfx::minify_hlsl!(
            r"
#endif

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    uint packed_normal = uint(input.a_normal_t.x);
    uint feature = uint(input.a_normal_t.y);
"
        ),
        mln_gfx::minify_hlsl!(coalesced_base_and_height_hlsl!("feature")),
        mln_gfx::minify_hlsl!(
            r"
#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(row_number(ROW_DATA, feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
    if (opacity <= 0.0) {
        output.position = (float4)0.0;
        return output;
    }
#endif

    bool is_roof = packed_normal == 0u;
    float t = is_roof ? 1.0 : float(packed_normal & 1u);
#ifndef DEPTH_ONLY
    float3 normal = float3(0.0, 0.0, 1.0);
    if (!is_roof) {
        float py = (float(packed_normal >> 3u) - 4095.0) / 4095.0;
        float px = (1.0 - abs(py)) * ((packed_normal & 4u) != 0u ? -1.0 : 1.0);
        normal = float3(normalize(float2(px, py)), 0.0);
    }
#endif

#ifdef TERRAIN
    float ele = input.a_ground_height.x;
    float z = t > 0.0 ? height + ele : base + ele - (base != 0.0 ? 0.0 : 10.0);
#else
    float ele = 0.0;
    float z = t > 0.0 ? height : base;
#endif

    float2 at = float2(input.a_pos);
"
        ),
        mln_gfx::minify_hlsl!(unified_plain_finish_hlsl!("feature", "input.a_ground_height.y")),
        mln_gfx::minify_hlsl!(
            r"
}
"
        ),
    ],
    fragment: UNIFIED_FRAGMENT,
};

pub(crate) const FILL_EXTRUSION_PATTERN: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
#ifdef PARTIAL_TILE
    float2 tile_at : TEXCOORD8;
#endif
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
#ifndef WALL_OCCLUSION
    float4 shadow_lighting : TEXCOORD6;
#endif
    float4 shadow_coord : TEXCOORD7;
#endif
#ifdef WALL_OCCLUSION
    float wall_height : TEXCOORD5;
#endif
};
"
    ),
    vertex: &[
        HLSL_PATTERN_POS,
        LIGHT_AT,
        SHADE,
        mln_gfx::minify_hlsl!(
            r"
#ifdef SHADOWS
"
        ),
        SHADOW_PROJECT,
        mln_gfx::minify_hlsl!(
            r"
#endif

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
#if defined(HAS_UNIFORM_u_base)
    float base = props.base;
#else
    float base = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].base_t);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, base);
#else
    float height = max(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].height_t), base);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    if (opacity <= 0.0) {
        output.position = (float4)0.0;
        return output;
    }
#endif

    float top = height;
    float2 roof_pos = float2(input.a_pos);
    float3 normal = float3(0.0, 0.0, 1.0);
#ifdef PITCHED_ROOFS

#if defined(HAS_UNIFORM_u_roof_height)
    float roof_height = props.roof_height;
#else
    // The feature's heights at the zooms its height is mixed from: it has
    // none where either is negative.
    float roof_height_t = drawableVector[ubo_index].roof_height_t;
    float2 roof_heights = row_stops(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 16u);
    float roof_height_low = roof_height_t >= 1.0 ? roof_heights.y : roof_heights.x;
    float roof_height_high = roof_height_t <= 0.0 ? roof_heights.x : roof_heights.y;
    float roof_height =
        min(roof_height_low, roof_height_high) < 0.0 ? -1.0 : lerp(roof_height_low, roof_height_high, roof_height_t);
#endif
    float roof_pitch_height = float(input.a_roof.y) / 16.0;
    roof_height = min(roof_height < 0.0 ? roof_pitch_height : roof_height, roof_pitch_height == 0.0 ? 0.0 : max(height - base, 0.0));

    top -= roof_height * (1.0 - float(input.a_roof.x) / 65535.0);
    bool down = (input.a_decimals_ed.x & 16u) != 0u && roof_height > 0.0;
    normal = normalize(float3((float2(input.a_roof.zw) - 32768.0) * (roof_height / (1024.0 * max(roof_pitch_height, 0.0625))), 1.0)) * (down ? -1.0 : 1.0);
    if (roof_pitch_height > 0.0 && (input.a_decimals_ed.x & (roof_height == 0.0 ? 8u : 4u)) != 0u) {
        roof_pos = float2(0.0, 0.0);
    }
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
#ifdef PARTIAL_TILE
    output.tile_at = (roof_pos - drawableVector[ubo_index].tile_part.xy) * drawableVector[ubo_index].tile_part.zw;
#endif
    output.position = projectTileFor3D(roof_pos, z);
#ifdef WALL_OCCLUSION
    output.wall_height = 1.0e9;
#endif

#if defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from = tilePropsVector[ubo_index].pattern_from;
#else
    float4 pattern_from = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u);
    output.pattern_from = pattern_from;
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u);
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
    float pixel_ratio_a = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 24u).x;
    float pixel_ratio_b = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 24u).x;
#endif
    float tileZoomRatio = drawableVector[ubo_index].tile_ratio;
    float fromScale = props.from_scale;
    float toScale = props.to_scale;

    float2 display_size_a = (pattern_br_a - pattern_tl_a) / pixel_ratio_a;
    float2 display_size_b = (pattern_br_b - pattern_tl_b) / pixel_ratio_b;

    float2 pos = roof_pos; // extrusion top

    float ndotl = clamp(dot(normal, light_at(pos)), 0.0, 1.0);
    float peak = max(0.5 + props.light_intensity, 1.0);
    float gradient = 1.0;

    if (normal.z == 0.0) {
        float fMin = lerp(0.7, 0.98, 1.0 - props.light_intensity);
        float factor = clamp((t + max(base, 0.0)) * sqrt(max(height, 0.0) / 150.0), fMin, 1.0);
        gradient = (1.0 - props.vertical_gradient) + (props.vertical_gradient * factor);
    }

#ifdef WALL_OCCLUSION
    output.lighting = float4(ndotl, gradient, peak, opacity);
#else
    output.lighting = float4(lit_color((float3)1.0, peak, ndotl, gradient, 1.0), 1.0) * opacity;
#ifdef SHADOWS
    output.shadow_lighting = float4(lit_color((float3)1.0, peak, 0.0, gradient, 1.0), 1.0) * opacity;
#endif
#endif
#ifdef SHADOWS
    output.shadow_coord = float4(
        shadow_coord_3d(
            pos,
            z,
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
"
        ),
    ],
    fragment: &[
        SHADE,
        WALL_OCCLUSION,
        mln_gfx::minify_hlsl!(
            r"
#ifdef SHADOWS
"
        ),
        SHADOW_SAMPLE,
        mln_gfx::minify_hlsl!(
            r"
#endif

float4 main(Varyings input) : SV_Target {
#ifdef SHADOWS
    float shadow_weight = props.shadow_params.x * shadow_occluded(input.shadow_coord.xyz, props.shadow_params.y, props.shadow_params.z, input.shadow_coord.w > 0.0, true);
#endif
#ifdef PARTIAL_TILE"
        ),
        mln_gfx::minify_hlsl!(crate::layers::tile_coverage::clip_hlsl!()),
        mln_gfx::minify_hlsl!(
            r"
#endif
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
#ifdef WALL_OCCLUSION
    lighting.x *= 1.0 - shadow_weight;
#else
    lighting = lerp(lighting, input.shadow_lighting, shadow_weight);
#endif
#endif
#ifdef WALL_OCCLUSION
    float3 lit = lit_color((float3)1.0, lighting.z, lighting.x, lighting.y, wall_occlusion(input.wall_height));
    lighting = float4(lit, 1.0) * lighting.w;
#endif
    float4 color = lerp(color1, color2, props.fade) * lighting;
    return mln_fog(color, input.position);
}
"
        ),
    ],
};

pub(crate) const FILL_EXTRUSION_PATTERN_INSTANCED: HlslSource = HlslSource {
    shared: FILL_EXTRUSION_PATTERN.shared,
    vertex: &[
        HLSL_PATTERN_POS,
        WALL_NORMAL,
        LIGHT_AT,
        SHADE,
        mln_gfx::minify_hlsl!(
            r"
#ifdef SHADOWS
"
        ),
        SHADOW_PROJECT,
        mln_gfx::minify_hlsl!(
            r"
#endif

Varyings main(VertexInput input) {
    Varyings output = (Varyings)0;
    float2 instancePos = float2(input.a_outline_pos);
    float2 instanceDecimalsEd = float2(input.a_decimals_ed);

#if defined(HAS_UNIFORM_u_base)
    float base = props.base;
#else
    float base = row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].base_t);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, base);
#else
    float height = max(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].height_t), base);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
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
    float2 roof_heights = row_stops(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 16u);
    float roof_height_low = roof_height_t >= 1.0 ? roof_heights.y : roof_heights.x;
    float roof_height_high = roof_height_t <= 0.0 ? roof_heights.x : roof_heights.y;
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
#ifdef PARTIAL_TILE
    output.tile_at = (at - drawableVector[ubo_index].tile_part.xy) * drawableVector[ubo_index].tile_part.zw;
#endif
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
    float4 pattern_from = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u);
    output.pattern_from = pattern_from;
#endif

#if defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to = tilePropsVector[ubo_index].pattern_to;
#else
    float4 pattern_to = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 20u);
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
    float pixel_ratio_a = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 24u).x;
    float pixel_ratio_b = row_block(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 24u).x;
#endif
    float tileZoomRatio = drawableVector[ubo_index].tile_ratio;
    float fromScale = props.from_scale;
    float toScale = props.to_scale;

    float2 display_size_a = (pattern_br_a - pattern_tl_a) / pixel_ratio_a;
    float2 display_size_b = (pattern_br_b - pattern_tl_b) / pixel_ratio_b;

    float2 pos = float2(edgedistance, z * drawableVector[ubo_index].height_factor); // extrusion side

    float ndotl = clamp(dot(normal, light_at(at)), 0.0, 1.0);
    float peak = max(0.5 + props.light_intensity, 1.0);
    float gradient = 1.0;

    if (normal.z == 0.0) {
        float fMin = lerp(0.7, 0.98, 1.0 - props.light_intensity);
        float factor = clamp((t + max(base, 0.0)) * sqrt(max(height, 0.0) / 150.0), fMin, 1.0);
        gradient = (1.0 - props.vertical_gradient) + (props.vertical_gradient * factor);
    }

#ifdef WALL_OCCLUSION
    output.lighting = float4(ndotl, gradient, peak, opacity);
#else
    output.lighting = float4(lit_color((float3)1.0, peak, ndotl, gradient, 1.0), 1.0) * opacity;
#ifdef SHADOWS
    output.shadow_lighting = float4(lit_color((float3)1.0, peak, 0.0, gradient, 1.0), 1.0) * opacity;
#endif
#endif
#ifdef SHADOWS
    output.shadow_coord = float4(
        shadow_coord_3d(
            at,
            z,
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
"
        ),
    ],
    fragment: FILL_EXTRUSION_PATTERN.fragment,
};

pub(crate) const FILL_EXTRUSION_GROUND_OCCLUSION: HlslSource = HlslSource {
    shared: mln_gfx::minify_hlsl!(
        r"
struct Varyings {
    float4 position : SV_Position;
#ifdef PARTIAL_TILE
    float2 tile_at : TEXCOORD8;
#endif
#ifndef OCCLUSION_RESOLVE
    float2 from_wall : TEXCOORD0;
    nointerpolation float2 wall : TEXCOORD1;
#endif
};
"
    ),
    vertex: &[mln_gfx::minify_hlsl!(
        r"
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
    float base = max(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 4u, drawableVector[ubo_index].base_t), 0.0);
#endif

#if defined(HAS_UNIFORM_u_height)
    float height = max(props.height, 0.0);
#else
    float height = max(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 8u, drawableVector[ubo_index].height_t), 0.0);
#endif

#if defined(HAS_UNIFORM_u_opacity)
    float opacity = props.opacity;
#else
    float opacity = clamp(row_number(ROW_DATA, input.a_feature, drawableVector[ubo_index].row_layout, 12u, drawableVector[ubo_index].opacity_t), 0.0, 1.0) * props.opacity;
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
#ifdef PARTIAL_TILE
    output.tile_at = (at - drawableVector[ubo_index].tile_part.xy) * drawableVector[ubo_index].tile_part.zw;
#endif
    output.position = projectTileFor3D(at, 0.0);

#ifndef OCCLUSION_RESOLVE
    // Along the wall from its first end and across it, in radii, then the
    // wall's length in radii and how much it darkens the ground at it.
    output.from_wall = float2(lerp(-1.0, span / reach + 1.0, end), side);
    output.wall = float2(span / reach, strength);
#endif
    return output;
}
"
    )],
    fragment: &[
        mln_gfx::minify_hlsl!(
            r"
float4 main(Varyings input) : SV_Target {
#ifdef PARTIAL_TILE"
        ),
        mln_gfx::minify_hlsl!(crate::layers::tile_coverage::clip_hlsl!()),
        mln_gfx::minify_hlsl!(
            r"
#endif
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
"
        ),
    ],
};
