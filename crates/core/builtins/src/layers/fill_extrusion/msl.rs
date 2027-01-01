//! The MSL of the fill extrusions' programs.

use mln_engine::draw::shadow::msl::{shadow_project, shadow_sample};
use mln_gfx::shaders::source::MslSource;

use crate::layers::pattern::msl::pattern_pos;

/// `wall_normal`, the normal at a wall's end from its outline vertex's
/// `decimals_ed.x`: the one the walls there share, or else `own`, the
/// wall's own.
macro_rules! wall_normal {
    () => {
        r"
// The normal at the end of a fill extrusion wall from its outline vertex's
// packed decimals_ed.x: the one the walls there share, whose angle from -pi
// its bits 2 to 15 hold where bit 1 is set, or else `own`, the wall's.
float2 wall_normal(const uint bits, const float2 own) {
    if ((bits & 2u) == 0u) {
        return own;
    }
    const float angle = float(bits >> 2) * (2.0 * M_PI_F / 16384.0) - M_PI_F;
    return float2(metal::cos(angle), metal::sin(angle));
}
"
    };
}

/// `roof_height`, how high the extrusion's roof is, and `roof_pitch_height`,
/// how high it is at its shape's pitch, which a negative height stands for:
/// of a variant with roofs that aren't flat. No roof is higher than its
/// extrusion, and a flat one, which has no pitch height, has no height.
macro_rules! roof_height {
    () => {
        r"
#if defined(HAS_UNIFORM_u_roof_height)
    const float roof_height_value = props.roof_height;
#else
    // The feature's heights at the zooms its height is mixed from: it has
    // none where either is negative.
    const float2 roof_heights = row_stops(ROW_DATA, vertx.feature, drawable.row_layout, 16u);
    const float roof_height_low = drawable.roof_height_t >= 1.0 ? roof_heights.y : roof_heights.x;
    const float roof_height_high = drawable.roof_height_t <= 0.0 ? roof_heights.x : roof_heights.y;
    const float roof_height_value = min(roof_height_low, roof_height_high) < 0.0
        ? -1.0 : mix(roof_height_low, roof_height_high, drawable.roof_height_t);
#endif
    const float roof_pitch_height = float(vertx.roof.y) / 16.0;
    const float roof_height = min(roof_height_value < 0.0 ? roof_pitch_height : roof_height_value,
                                  vertx.roof.y == 0 ? 0.0 : max(height - base, 0.0));
"
    };
}

/// A roof vertex's `top`, how high it is, and `normal`, which way its
/// surface faces: at the extrusion's height and up, or on a roof that isn't
/// flat, as far down from there as the vertex is from the roof's top, on a
/// surface with the vertex's slope. The underside of an overhang reverses
/// the normal. At zero roof height the outline replaces the bulb.
macro_rules! roof_surface {
    () => {
        concat!(
            r"
    float2 roof_pos = float2(vertx.pos);
#if defined(PITCHED_ROOFS)
",
            roof_height!(),
            r"
    const float top = height - roof_height * (1.0 - float(vertx.roof.x) / 65535.0);
    bool down = (vertx.decimals_ed.x & 16u) != 0u && roof_height > 0.0;
    const float3 normal = normalize(float3((float2(vertx.roof.zw) - 32768.0) * (roof_height / (1024.0 * max(roof_pitch_height, 0.0625))), 1.0)) * (down ? -1.0 : 1.0);
    if (roof_pitch_height > 0.0 && (vertx.decimals_ed.x & (roof_height == 0.0 ? 8u : 4u)) != 0u) {
        roof_pos = float2(0.0);
    }
#else
    const float top = height;
    const float3 normal = float3(0.0, 0.0, 1.0);
#endif
"
        )
    };
}

/// `top`, how high the wall's top is at the vertex's end of it: the
/// extrusion's height, or under a roof that isn't flat, where the roof is
/// over the outline vertex there.
macro_rules! wall_top {
    () => {
        concat!(
            r"
#if defined(PITCHED_ROOFS)
",
            roof_height!(),
            r"
    const float top = height - roof_height * (1.0 - float(vertx.pos.x == 0 ? vertx.roof.x : vertx.roof.z) / 65535.0);
#else
    const float top = height;
#endif
"
        )
    };
}

/// `light_at`, the light on a surface at a point of the tile.
macro_rules! light_at {
    () => {
        r"
// The light on a surface at `pos` of the tile, in the frame of the map
// there, x east, y south and z up: on the flat map, the map's light; on the
// globe, the light in the unit sphere's frame turned into the frame of the
// sphere's surface at `pos`, blended in by the projection's transition.
float3 light_at(const float2 pos, device const ProjectionUBO& projection, device const FillExtrusionPropsUBO& props) {
#if defined(PROJECTION_GLOBE)
    const float3 up = projection.anchor.xyz + projectToSphere(pos + projection.translate, pos, projection);
    const float3 east = normalize(float3(up.z, 0.0, -up.x));
    const float3 south = cross(east, up);
    const float3 light = float3(props.globe_light_position);
    const float3 turned = float3(-dot(light, east), -dot(light, south), dot(light, up));
    return mix(float3(props.light_position), turned, projection.projection_transition);
#else
    return float3(props.light_position);
#endif
}
"
    };
}

/// The darkening of a wall near the ground.
macro_rules! wall_occlusion {
    () => {
        r"
#if defined(WALL_OCCLUSION)
// The fraction of ambient light reaching the wall at this height in meters.
float wall_occlusion(const float height, device const FillExtrusionPropsUBO& props) {
    const float nearness = 1.0 - clamp(height / props.wall_occlusion_radius, 0.0, 1.0);
    return 1.0 - props.wall_occlusion_intensity * nearness * sqrt(nearness);
}
#endif
"
    };
}

macro_rules! surface_lighting {
    () => {
        r"
// Only the increase above the implicit ambient level comes from the sun.
// The implicit light's minimum color is part of the ambient contribution.
float3 lit_color(const float3 base, const float peak, const float facing, const float gradient, const float ambient_visibility, device const FillExtrusionPropsUBO& props) {
    const float low = 1.0 - props.light_intensity;
    const float3 sun = float3(props.light_color);
    const float direct = (peak - low) * facing;
    if (props.ambient_light.w > 0.0) {
        const float3 lighting = props.ambient_light.rgb * ambient_visibility + direct * sun;
        return clamp(base * lighting * gradient, float3(0.0), float3(1.0));
    }
    const float implicit_light = (low * ambient_visibility + direct) * gradient;
    const float3 minimum = 0.3 * ambient_visibility * (1.0 - sun);
    return clamp(base * implicit_light * sun, minimum, float3(1.0));
}
"
    };
}

macro_rules! plain_stage_decls {
    () => {
        concat!(
            light_at!(),
            surface_lighting!(),
            wall_occlusion!(),
            mln_engine::draw::shadow::msl::shadow_project!(),
            mln_engine::draw::shadow::msl::shadow_sample!(),
            r"
#if defined(SHADOWS)
static float4 extrusion_shadow_coord(
    const float2 pos,
    const float z,
    const float ndotl,
    device const FillExtrusionDrawableUBO& drawable,
    device const ProjectionUBO& projection,
    device const FillExtrusionPropsUBO& props
) {
    const float3 coord = shadow_coord_3d(
        pos,
        z,
        drawable.shadow_flat,
        props.shadow_flat_z,
        drawable.shadow_globe.xyz,
        props.shadow_globe_row0.xyz,
        props.shadow_globe_row1.xyz,
        props.shadow_globe_row2.xyz,
        projection
    );
    return float4(coord, ndotl);
}
#endif

// The directional light `light` (`light_at`) of a surface facing `normal`,
// at `t` (0 at the base, 1 at the top) of a wall: how much it faces the
// light, and the vertical gradient's factor.
float2 light_of(const float3 normal, const float3 light, const float t, const float base, const float height,
                device const FillExtrusionPropsUBO& props) {
    // Calculate cos(theta), where theta is the angle between surface normal and diffuse light ray
    const float directionalFraction = clamp(dot(normal, light), 0.0, 1.0);

    // Add gradient along z axis of side surfaces
    float gradient = 1.0;
    if (normal.z == 0.0) {
        const float fMin = mix(0.7, 0.98, 1.0 - props.light_intensity);
        const float factor = clamp((t + max(base, 0.0)) * sqrt(max(height, 0.0) / 150.0), fMin, 1.0);
        gradient = (1.0 - props.vertical_gradient) + (props.vertical_gradient * factor);
    }
    return float2(directionalFraction, gradient);
}

float4 shade(float4 color, const float2 light, const float opacity, const float ambient_visibility, device const FillExtrusionPropsUBO& props) {
    const float luminance = color.r * 0.2126 + color.g * 0.7152 + color.b * 0.0722;
    const float peak = max(1.0 - luminance + props.light_intensity, 1.0);
    const float3 lit = lit_color(color.rgb + 0.03, peak, light.x, light.y, ambient_visibility, props);
    return float4(lit, 1.0) * opacity;
}

struct FragmentStage {
    float4 position [[position, invariant]];
#ifdef PARTIAL_TILE
    float2 tile_at;
#endif
    half4 color;
#if defined(ELEVATION_COLOR)
    float elevation;
    float3 run [[flat]];
#endif
#if defined(ELEVATION_COLOR) || defined(WALL_OCCLUSION)
    float3 light;
#endif
#if defined(WALL_OCCLUSION)
    float wall_height;
#endif
#if defined(SHADOWS)
#ifndef WALL_OCCLUSION
    half4 shadow_color;
#endif
    float4 shadow_coord;
#endif
};

struct FragmentOutput {
    half4 color [[color(0)]];
    //float depth [[depth(less)]]; // Write depth value if it's less than what's already there
};

// The stage of a vertex at `position` of a surface of `color` facing
// `normal` in the light `light`, `elevation` meters above the ground, at
// `opacity`. Elevation colors and wall occlusion need per-fragment lighting.
FragmentStage plain_stage(const float4 position, const float4 color, const float3 normal, const float2 light,
                          const float opacity, const float elevation, const float color_t,
                          const float2 pos, const float world_z,
                          device const FillExtrusionDrawableUBO& drawable,
                          device const ProjectionUBO& projection,
                          device const FillExtrusionPropsUBO& props) {
    FragmentStage out;
    out.position = position;
#ifdef PARTIAL_TILE
    out.tile_at = (pos - drawable.tile_part.xy) * drawable.tile_part.zw;
#endif
#if defined(ELEVATION_COLOR)
    out.color = half4(0.0);
    out.elevation = elevation;
    out.run = float3(color.xy, color_t);
    out.light = float3(light, opacity);
#elif defined(WALL_OCCLUSION)
    out.color = half4(color);
    out.light = float3(light, opacity);
#else
    out.color = half4(shade(color, light, opacity, 1.0, props));
#endif
#if defined(SHADOWS)
#ifndef WALL_OCCLUSION
#if defined(ELEVATION_COLOR)
    out.shadow_color = half4(0.0);
#else
    out.shadow_color = half4(shade(color, float2(0.0, light.y), opacity, 1.0, props));
#endif
#endif
    out.shadow_coord = extrusion_shadow_coord(pos, world_z, light.x, drawable, projection, props);
#endif
    return out;
}

#if defined(ELEVATION_COLOR)
// The texel `index` of the runs of colors by elevation, whose rows follow on
// from each other.
float4 elevation_texel(texture2d<float, access::read> colors, const uint index) {
    const uint width = colors.get_width();
    return colors.read(uint2(index % width, index / width));
}

// The color `f` of the way from a step's color `here` to the next step's
// `next`: their blend, or one of them on either side of where `here`'s
// alpha says the color changes.
float4 elevation_step(const float4 here, const float4 next, const float f) {
    if (here.a < 1.0) {
        return f >= here.a * (255.0 / 254.0) ? next : here;
    }
    return mix(here, next, f);
}

// The color `elevation` meters up of the run that starts at the texel
// `run.x` and has `run.y` steps, a quarter of a meter apart, `run.z` of the
// way from the colors at its first zoom to those at its second.
float4 elevation_color(texture2d<float, access::read> colors, const float elevation, const float3 run) {
    const float last = run.y - 1.0;
    const float step = clamp(elevation * 4.0, 0.0, last);
    const float below = floor(step);
    const uint start = uint(run.x);
    const uint i = start + 2u * uint(below);
    const uint j = start + 2u * uint(min(below + 1.0, last));
    const float f = step - below;
    const float4 at_min = elevation_step(elevation_texel(colors, i), elevation_texel(colors, j), f);
    const float4 at_max = elevation_step(elevation_texel(colors, i + 1u), elevation_texel(colors, j + 1u), f);
    return mix(at_min, at_max, run.z);
}
#endif
"
        )
    };
}

macro_rules! plain_fragment_body {
    ($elev_base:expr) => {
        concat!(
            r"
#if defined(SHADOWS)
    const float shadow_weight = props.shadow_params.x * shadow_occluded(in.shadow_coord.xyz, props.shadow_params.y, props.shadow_params.z, in.shadow_coord.w > 0.0, true, shadow_map, shadow_map_sampler);
#endif
#ifdef PARTIAL_TILE",
            crate::layers::tile_coverage::clip_msl!(),
            r"
#endif
#if defined(WALL_OCCLUSION)
#if defined(ELEVATION_COLOR)
    const float4 base_color = ",
            $elev_base,
            r";
#else
    const float4 base_color = float4(in.color);
#endif
    float2 light = in.light.xy;
#if defined(SHADOWS)
    light.x *= 1.0 - shadow_weight;
#endif
    const float4 color = shade(base_color, light, in.light.z, wall_occlusion(in.wall_height, props), props);
#else
    float4 color = float4(in.color);
#if defined(SHADOWS)
    color = mix(color, float4(in.shadow_color), shadow_weight);
#endif
#if defined(ELEVATION_COLOR)
    // A roof with a color of its own was already lit at the vertices.
    if (color.a <= 0.0) {
#if defined(SHADOWS)
        const float2 light_xy = float2(in.light.x * (1.0 - shadow_weight), in.light.y);
#else
        const float2 light_xy = in.light.xy;
#endif
        color = shade(elevation_color(elevation_colors, in.elevation, in.run), light_xy, in.light.z, 1.0, props);
    }
#endif
#endif
    return { half4(mln_fog_at(color, in.position.w, in.position.xy, paintParams)) };
"
        )
    };
}

/// The plain roofs' and walls' lighting, their fragment stage and
/// `plain_stage`, which sets a vertex's stage. The variants that color by
/// elevation read the color at the fragment's height above the ground from
/// its extrusion's run of colors ([`super::elevation`]) and light it.
macro_rules! plain_stage {
    () => {
        concat!(
            plain_stage_decls!(),
            r"
fragment FragmentOutput fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
",
            plain_fragment_body!("elevation_color(elevation_colors, in.elevation, in.run)"),
            r"
}
"
        )
    };
}

// The walls' shared text, and `wall`, the vertex of a wall, which reads
// the instanced walls' attributes as the fields of `vertx`, with `$top`, the
// text that gives the wall's `top` (`wall_top`).
macro_rules! extrusion_wall {
    ($top:expr) => {
        concat!(
            r"
",
            plain_stage!(),
            r"

template <typename Vertex>
FragmentStage wall(thread const Vertex& vertx,
                   device const FillExtrusionDrawableUBO& drawable,
                   device const ProjectionUBO& projection,
                   device const FillExtrusionPropsUBO& props
#ifdef MLN_PER_VERTEX
                   , ROWS ROW_DATA
#endif
) {

    bool isDiscarded = glMod(float(vertx.decimals_ed.x), 2.0) > 0.0;
    if (isDiscarded) {
        return {
            .position = float4(0.0),
            .color    = half4(0.0),
        };
    }

#if defined(HAS_UNIFORM_u_base)
    const auto base   = props.base;
#else
    const auto base   = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.base_t);
#endif
#if defined(HAS_UNIFORM_u_height)
    const auto height = max(props.height, base);
#else
    const auto height = max(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 8u, drawable.height_t), base);
#endif
#if defined(HAS_UNIFORM_u_opacity)
    const float opacity = props.opacity;
#else
    const float opacity = clamp(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.opacity_t), 0.0, 1.0) * props.opacity;
#endif

    const float2 p1 = float2(vertx.outline_pos);
    const float2 p2 = float2(vertx.next_outline_pos);
    const float2 edgevector = normalize(p2 - p1);
    const float2 own = float2(-edgevector.y, edgevector.x);

    const float3 normal = float3(vertx.pos.x == 0 ? wall_normal(vertx.decimals_ed.x, own) : wall_normal(vertx.next_decimals_ed.x, own), 0.0);
    const float t = float(vertx.pos.y);
",
            $top,
            r"
    // Over terrain, the extrusion stands on the ground under its polygon's
    // centroid, its base 10 m lower where it is at the ground, so that it
    // meets a slope.
#if defined(TERRAIN)
    const float ele = vertx.ground_height.x;
    const float z = (t != 0.0) ? top + ele : base + ele - (base != 0.0 ? 0.0 : 10.0);
#else
    const float ele = 0.0;
    const float z = (t != 0.0) ? top : base;
#endif

    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    const float2 at = vertx.pos.x == 0.0 ? p1 : p2;
    const float4 position = opacity > 0.0 ? projectTileFor3D(at, z, projection) : float4(0.0);

#if defined(ELEVATION_COLOR) && !defined(HAS_UNIFORM_u_color)
    const float4 color = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 20u);
#elif defined(HAS_UNIFORM_u_color)
    const float4 color = props.color;
#else
    const float4 color = row_color(ROW_DATA, vertx.feature, drawable.row_layout, 20u, drawable.color_t);
#endif

    const float3 light = light_at(at, projection, props);
    FragmentStage out = plain_stage(position, color, normal, light_of(normal, light, t, base, height, props), opacity, z - ele, drawable.color_t, at, z, drawable, projection, props);
#if defined(WALL_OCCLUSION) && defined(TERRAIN)
    out.wall_height = z - (vertx.pos.x == 0 ? vertx.ground_height.y : vertx.ground_height.z);
#elif defined(WALL_OCCLUSION)
    out.wall_height = z;
#endif
    return out;
}
"
        )
    };
}

// An instance of the instanced shaders is an outline vertex, and the vertex
// after it.
pub(crate) const FILL_EXTRUSION_INSTANCED: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: concat!(
        wall_normal!(),
        r"
#if !defined(HAS_UNIFORM_u_base) || !defined(HAS_UNIFORM_u_color) || !defined(HAS_UNIFORM_u_height) || !defined(HAS_UNIFORM_u_opacity) || !defined(HAS_UNIFORM_u_roof_height)
#define MLN_PER_VERTEX
#endif

",
        extrusion_wall!(wall_top!()),
        r"
FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    return wall(vertx, drawableVector[uboIndex], projectionVector[uboIndex], props
#ifdef MLN_PER_VERTEX
                , ROW_DATA
#endif
    );
}

"
    ),
    fast_math: true,
});

/// Unified plain fragment/stage prelude: minimal `FragmentStage` and empty
/// fragment under `DEPTH_ONLY`, full shading otherwise. Keeps one
/// `fragmentMain` signature so `MLN_FRAGMENT_BINDINGS` appears exactly once.
macro_rules! unified_plain_stage {
    () => {
        concat!(
            r"
#if defined(DEPTH_ONLY)
struct FragmentStage {
    float4 position [[position, invariant]];
#ifdef PARTIAL_TILE
    float2 tile_at;
#endif
};

struct FragmentOutput {
    half4 color [[color(0)]];
};
#else
",
            plain_stage_decls!(),
            r"
#endif

fragment FragmentOutput fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
#if defined(DEPTH_ONLY)
#ifdef PARTIAL_TILE",
            crate::layers::tile_coverage::clip_msl!(),
            r"
#endif
    return { half4(0.0h) };
#else
",
            plain_fragment_body!(
                "in.color.a > 0.0h ? float4(in.color) : elevation_color(elevation_colors, in.elevation, in.run)"
            ),
            r"
#endif
}
"
        )
    };
}

macro_rules! coalesced_base_and_height_msl {
    ($feature:expr) => {
        concat!(
            r"
#if !defined(HAS_UNIFORM_u_base) && !defined(HAS_UNIFORM_u_height) && defined(SOURCE_ROWS)
    const uint base_off = (drawable.row_layout >> 4u) & 15u;
    const uint height_off = (drawable.row_layout >> 8u) & 15u;
    const uint row_base = ",
            $feature,
            r" * (drawable.row_layout & 15u);
    const float4 base_quad = row_quad(ROW_DATA, row_base + (base_off >> 2u));
    const float base = base_quad[base_off & 3u];
    float4 height_quad;
    if ((base_off >> 2u) == (height_off >> 2u)) {
        height_quad = base_quad;
    } else {
        height_quad = row_quad(ROW_DATA, row_base + (height_off >> 2u));
    }
    const float height = max(height_quad[height_off & 3u], base);
#else
#if defined(HAS_UNIFORM_u_base)
    const auto base = props.base;
#else
    const auto base = row_number(ROW_DATA, ",
            $feature,
            r", drawable.row_layout, 4u, drawable.base_t);
#endif
#if defined(HAS_UNIFORM_u_height)
    const auto height = max(props.height, base);
#else
    const auto height = max(row_number(ROW_DATA, ",
            $feature,
            r", drawable.row_layout, 8u, drawable.height_t), base);
#endif
#endif
"
        )
    };
}

macro_rules! unified_plain_finish_msl {
    ($feature:expr, $local_ground:expr) => {
        concat!(
            r"
#if defined(DEPTH_ONLY)
    FragmentStage out;
    out.position = position;
#ifdef PARTIAL_TILE
    out.tile_at = (at - drawable.tile_part.xy) * drawable.tile_part.zw;
#endif
    return out;
#else
#if defined(ELEVATION_COLOR) && !defined(HAS_UNIFORM_u_color)
    float4 color = row_block(ROW_DATA, ",
            $feature,
            r", drawable.row_layout, 20u);
#elif defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = row_color(ROW_DATA, ",
            $feature,
            r", drawable.row_layout, 20u, drawable.color_t);
#endif

    bool roofed = false;
    float4 roof_color = float4(0.0);
    if (is_roof) {
#if defined(HAS_UNIFORM_u_roof_color)
        roofed = props.roof_color.x >= 0.0;
        roof_color = props.roof_color;
#else
        const float4 roof_colors = row_color_stops(ROW_DATA, ",
            $feature,
            r", drawable.row_layout, 24u);
        roofed = (drawable.roof_color_t >= 1.0 || roof_colors.x >= 0.0)
            && (drawable.roof_color_t <= 0.0 || roof_colors.z >= 0.0);
        roof_color = unpack_mix_color(roof_colors, drawable.roof_color_t);
#endif
#if !defined(ELEVATION_COLOR)
        if (roofed) {
            color = roof_color;
        }
#endif
    }

    const float2 light = light_of(normal, light_at(at, projection, props), t, base, height, props);
    FragmentStage out = plain_stage(position, color, normal, light, opacity, z - ele, drawable.color_t, at, z, drawable, projection, props);
#if defined(WALL_OCCLUSION)
#if defined(TERRAIN)
    if (is_roof) {
        out.wall_height = 1.0e9;
    } else {
        out.wall_height = z - (",
            $local_ground,
            r");
    }
#else
    out.wall_height = is_roof ? 1.0e9 : z;
#endif
#endif
#if defined(ELEVATION_COLOR)
    if (roofed) {
#if defined(WALL_OCCLUSION)
        out.color = half4(half3(roof_color.rgb), 1.0h);
#else
        out.color = half4(shade(roof_color, light, opacity, 1.0, props));
#if defined(SHADOWS)
        out.shadow_color = half4(shade(roof_color, float2(0.0, light.y), opacity, 1.0, props));
#endif
#endif
    }
#endif
    return out;
#endif
"
        )
    };
}

// Unified flat-roof + wall mesh drawn from storage buffers without vertex
// attributes (`FILL_EXTRUSION_PULLED`'s `wallVertices` and on).
pub(crate) const FILL_EXTRUSION_PULLED: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: concat!(
        r"
#if !defined(DEPTH_ONLY)
",
        wall_normal!(),
        r"
#endif
#if !defined(HAS_UNIFORM_u_base) || !defined(HAS_UNIFORM_u_color) || !defined(HAS_UNIFORM_u_height) || !defined(HAS_UNIFORM_u_opacity) || !defined(HAS_UNIFORM_u_roof_color)
#define MLN_PER_VERTEX
#endif
",
        unified_plain_stage!(),
        r"
FragmentStage vertex vertexMain(uint vertex_id [[vertex_id]], uint instance_id [[instance_id]] MLN_VERTEX_BINDINGS) {
    device const FillExtrusionDrawableUBO& drawable = drawableVector[uboIndex];
    device const ProjectionUBO& projection = projectionVector[uboIndex];

    // Each bucket vertex occupies 5 contiguous indices (`5 * local + slot`):
    // `0..3` are the 4 wall quad corners and `4` is the roof vertex, keeping
    // the index range dense for mobile TBDR GPUs. Bit 30 of `instance_id`
    // selects wide roof-only indexing (`0 + vertex_id`) for oversized polygons.
    const bool roof_wide = (instance_id & 0x40000000u) != 0u;
    const uint base_idx = instance_id & 0x3fffffffu;
    const uint local = roof_wide ? vertex_id : (vertex_id / 5u);
    const uint slot = roof_wide ? 4u : (vertex_id - local * 5u);
    const bool is_roof = slot == 4u;
    const uint idx = base_idx + local;

    const uint stride = 2u + (drawable.row_layout >> 31u);
    if (idx >= drawable.vertex_count) {
        FragmentStage empty{};
        empty.position = float4(0.0);
        return empty;
    }
    const uint start = stride * idx;
    const float2 p1 = float2(as_type<short2>(wallVertices[start]));
    const uint dec1 = wallVertices[start + 1u] & 0xffffu;
#ifdef MLN_PER_VERTEX
    const uint feature = wallVertices[start + 2u];
#else
    const uint feature = 0u;
#endif
",
        coalesced_base_and_height_msl!("feature"),
        r"
#if defined(HAS_UNIFORM_u_opacity)
    const float opacity = props.opacity;
#else
    const float opacity = clamp(row_number(ROW_DATA, feature, drawable.row_layout, 12u, drawable.opacity_t), 0.0, 1.0) * props.opacity;
    if (opacity <= 0.0) {
        FragmentStage empty{};
        empty.position = float4(0.0);
        return empty;
    }
#endif

    float2 at;
    float t;
#if !defined(DEPTH_ONLY)
    float3 normal;
    uint pos_x = 0u;
#endif
    if (is_roof) {
        at = p1;
        t = 1.0;
#if !defined(DEPTH_ONLY)
        normal = float3(0.0, 0.0, 1.0);
#endif
    } else {
        if ((dec1 & 1u) != 0u || idx + 1u >= drawable.vertex_count) {
            FragmentStage empty{};
            empty.position = float4(0.0);
            return empty;
        }
        const float2 p2 = float2(as_type<short2>(wallVertices[start + stride]));
        const uint corner_x = slot < 2u ? 1u : 0u;
        at = corner_x != 0u ? p2 : p1;
        t = float(slot & 1u);
#if !defined(DEPTH_ONLY)
        pos_x = corner_x;
        const uint next_dec = wallVertices[start + stride + 1u] & 0xffffu;
        const float2 edgevector = normalize(p2 - p1);
        const float2 own = float2(-edgevector.y, edgevector.x);
        normal = float3(corner_x == 0u ? wall_normal(dec1, own) : wall_normal(next_dec, own), 0.0);
#endif
    }

#if defined(TERRAIN)
#if defined(WALL_OCCLUSION)
    const float ele = wallHeights[2u * idx];
#else
    const float ele = wallHeights[idx];
#endif
    const float z = (t != 0.0) ? height + ele : base + ele - (base != 0.0 ? 0.0 : 10.0);
#else
    const float ele = 0.0;
    const float z = (t != 0.0) ? height : base;
#endif

    const float4 position = projectTileFor3D(at, z, projection);
",
        unified_plain_finish_msl!("feature", "pos_x == 0u ? wallHeights[2u * idx + 1u] : wallHeights[2u * idx + 3u]"),
        r"
}
"
    ),
    fast_math: true,
});

// Unified flat-roof + wall mesh with compact per-vertex attributes.
pub(crate) const FILL_EXTRUSION_UNIFIED: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: concat!(
        unified_plain_stage!(),
        r"
FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    device const FillExtrusionDrawableUBO& drawable = drawableVector[uboIndex];
    device const ProjectionUBO& projection = projectionVector[uboIndex];
    const uint packed_normal = uint(vertx.normal_t.x);
    const uint feature = uint(vertx.normal_t.y);
",
        coalesced_base_and_height_msl!("feature"),
        r"
#if defined(HAS_UNIFORM_u_opacity)
    const float opacity = props.opacity;
#else
    const float opacity = clamp(row_number(ROW_DATA, feature, drawable.row_layout, 12u, drawable.opacity_t), 0.0, 1.0) * props.opacity;
#endif

    const bool is_roof = packed_normal == 0u;
    const float t = is_roof ? 1.0 : float(packed_normal & 1u);
#if !defined(DEPTH_ONLY)
    float3 normal = float3(0.0, 0.0, 1.0);
    if (!is_roof) {
        const float py = (float(packed_normal >> 3u) - 4095.0) / 4095.0;
        const float px = (1.0 - abs(py)) * ((packed_normal & 4u) != 0u ? -1.0 : 1.0);
        normal = float3(normalize(float2(px, py)), 0.0);
    }
#endif

#if defined(TERRAIN)
    const float ele = vertx.ground_height.x;
    const float z = (t != 0.0) ? height + ele : base + ele - (base != 0.0 ? 0.0 : 10.0);
#else
    const float ele = 0.0;
    const float z = (t != 0.0) ? height : base;
#endif

    const float2 at = float2(vertx.pos);
    const float4 position = opacity > 0.0 ? projectTileFor3D(at, z, projection) : float4(0.0);
",
        unified_plain_finish_msl!("feature", "vertx.ground_height.y"),
        r"
}
"
    ),
    fast_math: true,
});

pub(crate) const FILL_EXTRUSION_PATTERN_INSTANCED: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: concat!(
        pattern_pos!(),
        light_at!(),
        surface_lighting!(),
        wall_occlusion!(),
        wall_normal!(),
        shadow_project!(),
        shadow_sample!(),
        r"

struct FragmentStage {
    float4 position [[position, invariant]];
#ifdef PARTIAL_TILE
    float2 tile_at;
#endif
    float4 lighting;
    float2 pos_a;
    float2 pos_b;

#if !defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from [[flat]];
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to [[flat]];
#endif
#if defined(WALL_OCCLUSION)
    float wall_height;
#endif
#if defined(SHADOWS)
#ifndef WALL_OCCLUSION
    float4 shadow_lighting;
#endif
    float4 shadow_coord;
#endif
};

struct FragmentOutput {
    half4 color [[color(0)]];
    //float depth [[depth(less)]]; // Write depth value if it's less than what's already there
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    bool isDiscarded = glMod(float(vertx.decimals_ed.x), 2.0) > 0.0;
    if (isDiscarded) {
        return {
            .position       = float4(0.0),
            .lighting       = float4(0.0),
            .pos_a          = float2(0.0),
            .pos_b          = float2(0.0),

#if !defined(HAS_UNIFORM_u_pattern_from)
            .pattern_from   = float4(0.0),
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
            .pattern_to     = float4(0.0),
#endif
        };
    }

    device const FillExtrusionDrawableUBO& drawable = drawableVector[uboIndex];
    device const FillExtrusionTilePropsUBO& tileProps = tilePropsVector[uboIndex];

#if defined(HAS_UNIFORM_u_base)
    const auto base   = props.base;
#else
    const auto base   = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.base_t);
#endif
#if defined(HAS_UNIFORM_u_height)
    const auto height = max(props.height, base);
#else
    const auto height = max(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 8u, drawable.height_t), base);
#endif
#if defined(HAS_UNIFORM_u_opacity)
    const float opacity = props.opacity;
#else
    const float opacity = clamp(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.opacity_t), 0.0, 1.0) * props.opacity;
#endif

    const float2 p1 = float2(vertx.outline_pos);
    const float2 p2 = float2(vertx.next_outline_pos);
    const float2 edgevector = normalize(p2 - p1);
    const float2 own = float2(-edgevector.y, edgevector.x);

    const float3 normal = float3(vertx.pos.x == 0 ? wall_normal(vertx.decimals_ed.x, own) : wall_normal(vertx.next_decimals_ed.x, own), 0.0);
    const float edgedistance = vertx.pos.x == 0 ? vertx.next_decimals_ed.y : vertx.decimals_ed.y;
    const float t = float(vertx.pos.y);
",
        wall_top!(),
        r"
    // Over terrain, the extrusion stands on the ground under its polygon's
    // centroid, its base 10 m lower where it is at the ground, so that it
    // meets a slope.
#if defined(TERRAIN)
    const float ele = vertx.ground_height.x;
    const float z = (t != 0.0) ? top + ele : base + ele - (base != 0.0 ? 0.0 : 10.0);
#else
    const float ele = 0.0;
    const float z = (t != 0.0) ? top : base;
#endif

    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    const float2 at = vertx.pos.x == 0.0 ? p1 : p2;
    const float4 position = opacity > 0.0 ? projectTileFor3D(at, z, projectionVector[uboIndex]) : float4(0.0);

#if defined(HAS_UNIFORM_u_pattern_from)
    const auto pattern_from = tileProps.pattern_from;
#else
    const auto pattern_from = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 20u);
#endif
#if defined(HAS_UNIFORM_u_pattern_to)
    const auto pattern_to   = tileProps.pattern_to;
#else
    const auto pattern_to   = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 20u);
#endif

    const float2 pattern_tl_a = pattern_from.xy;
    const float2 pattern_br_a = pattern_from.zw;
    const float2 pattern_tl_b = pattern_to.xy;
    const float2 pattern_br_b = pattern_to.zw;

#if defined(HAS_UNIFORM_u_pattern_pixel_ratio)
    const float pixel_ratio_a = tileProps.pixel_ratio_from;
    const float pixel_ratio_b = tileProps.pixel_ratio_to;
#else
    const float pixel_ratio_a = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 24u).x;
    const float pixel_ratio_b = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 24u).x;
#endif
    const float tileZoomRatio = drawable.tile_ratio;
    const float fromScale = props.from_scale;
    const float toScale = props.to_scale;

    const float2 display_size_a = (pattern_br_a - pattern_tl_a) / pixel_ratio_a;
    const float2 display_size_b = (pattern_br_b - pattern_tl_b) / pixel_ratio_b;

    const float2 pos = float2(edgedistance, z * drawable.height_factor); // extrusion side

    const float ndotl = clamp(dot(normal, light_at(at, projectionVector[uboIndex], props)), 0.0, 1.0);
    const float peak = max(0.5 + props.light_intensity, 1.0);
    float gradient = 1.0;

    if (normal.z == 0.0) {
        const float fMin = mix(0.7, 0.98, 1.0 - props.light_intensity);
        const float factor = clamp((t + max(base, 0.0)) * sqrt(max(height, 0.0) / 150.0), fMin, 1.0);
        gradient = (1.0 - props.vertical_gradient) + (props.vertical_gradient * factor);
    }

#if defined(WALL_OCCLUSION)
    const float4 lighting = float4(ndotl, gradient, peak, opacity);
#else
    const float4 lighting = float4(lit_color(float3(1.0), peak, ndotl, gradient, 1.0, props), 1.0) * opacity;
#if defined(SHADOWS)
    const float4 shadow_lighting = float4(lit_color(float3(1.0), peak, 0.0, gradient, 1.0, props), 1.0) * opacity;
#endif
#endif
#if defined(SHADOWS)
    const float3 shadow_uvw = shadow_coord_3d(
        at,
        z,
        drawable.shadow_flat,
        props.shadow_flat_z,
        drawable.shadow_globe.xyz,
        props.shadow_globe_row0.xyz,
        props.shadow_globe_row1.xyz,
        props.shadow_globe_row2.xyz,
        projectionVector[uboIndex]
    );
#endif

    return {
        .position       = position,
#ifdef PARTIAL_TILE
        .tile_at        = (at - drawable.tile_part.xy) * drawable.tile_part.zw,
#endif
        .lighting       = lighting,
        .pos_a          = get_pattern_pos(drawable.pixel_coord_upper, drawable.pixel_coord_lower, fromScale * display_size_a, tileZoomRatio, pos),
        .pos_b          = get_pattern_pos(drawable.pixel_coord_upper, drawable.pixel_coord_lower, toScale * display_size_b, tileZoomRatio, pos),

#if !defined(HAS_UNIFORM_u_pattern_from)
        .pattern_from   = pattern_from,
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
        .pattern_to     = pattern_to,
#endif
#if defined(WALL_OCCLUSION) && defined(TERRAIN)
        .wall_height    = z - (vertx.pos.x == 0 ? vertx.ground_height.y : vertx.ground_height.z),
#elif defined(WALL_OCCLUSION)
        .wall_height    = z,
#endif
#if defined(SHADOWS)
#ifndef WALL_OCCLUSION
        .shadow_lighting = shadow_lighting,
#endif
        .shadow_coord    = float4(shadow_uvw, ndotl),
#endif
    };
}

fragment FragmentOutput fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
#if defined(SHADOWS)
    const float shadow_weight = props.shadow_params.x * shadow_occluded(in.shadow_coord.xyz, props.shadow_params.y, props.shadow_params.z, in.shadow_coord.w > 0.0, true, shadow_map, shadow_map_sampler);
#endif
#ifdef PARTIAL_TILE",
        crate::layers::tile_coverage::clip_msl!(),
        r"
#endif
    device const FillExtrusionTilePropsUBO& tileProps = tilePropsVector[uboIndex];

#if defined(HAS_UNIFORM_u_pattern_from)
    const auto pattern_from = float4(tileProps.pattern_from);
#else
    const auto pattern_from = float4(in.pattern_from);
#endif
#if defined(HAS_UNIFORM_u_pattern_to)
    const auto pattern_to = float4(tileProps.pattern_to);
#else
    const auto pattern_to = float4(in.pattern_to);
#endif

    const float2 pattern_tl_a = pattern_from.xy;
    const float2 pattern_br_a = pattern_from.zw;
    const float2 pattern_tl_b = pattern_to.xy;
    const float2 pattern_br_b = pattern_to.zw;

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color1 = float4(0.0);
    if (props.fade < 1.0) {
        const float2 imagecoord = glMod(in.pos_a, 1.0);
        const float2 pos = atlas_pos(pattern_tl_a / tileProps.texsize, (pattern_br_a - pattern_tl_a) / tileProps.texsize * imagecoord);
        color1 = image.sample(image_sampler, pos);
    }
    float4 color2 = float4(0.0);
    if (props.fade > 0.0) {
        const float2 imagecoord_b = glMod(in.pos_b, 1.0);
        const float2 pos2 = atlas_pos(pattern_tl_b / tileProps.texsize, (pattern_br_b - pattern_tl_b) / tileProps.texsize * imagecoord_b);
        color2 = image.sample(image_sampler, pos2);
    }

    float4 lighting = in.lighting;
#if defined(SHADOWS)
#if defined(WALL_OCCLUSION)
    lighting.x *= 1.0 - shadow_weight;
#else
    lighting = mix(lighting, in.shadow_lighting, shadow_weight);
#endif
#endif
#if defined(WALL_OCCLUSION)
    const float3 lit = lit_color(float3(1.0), lighting.z, lighting.x, lighting.y, wall_occlusion(in.wall_height, props), props);
    lighting = float4(lit, 1.0) * lighting.w;
#endif
    float4 color = mix(color1, color2, props.fade) * lighting;
    return { half4(mln_fog_at(color, in.position.w, in.position.xy, paintParams)) };
}
",
    ),
    fast_math: true,
});

pub(crate) const FILL_EXTRUSION_PATTERN: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: concat!(
        pattern_pos!(),
        light_at!(),
        surface_lighting!(),
        wall_occlusion!(),
        shadow_project!(),
        shadow_sample!(),
        r"

struct FragmentStage {
    float4 position [[position, invariant]];
#ifdef PARTIAL_TILE
    float2 tile_at;
#endif
    float4 lighting;
    float2 pos_a;
    float2 pos_b;

#if !defined(HAS_UNIFORM_u_pattern_from)
    float4 pattern_from [[flat]];
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
    float4 pattern_to [[flat]];
#endif
#if defined(WALL_OCCLUSION)
    float wall_height;
#endif
#if defined(SHADOWS)
#ifndef WALL_OCCLUSION
    float4 shadow_lighting;
#endif
    float4 shadow_coord;
#endif
};

struct FragmentOutput {
    half4 color [[color(0)]];
    //float depth [[depth(less)]]; // Write depth value if it's less than what's already there
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    device const FillExtrusionDrawableUBO& drawable = drawableVector[uboIndex];
    device const FillExtrusionTilePropsUBO& tileProps = tilePropsVector[uboIndex];

#if defined(HAS_UNIFORM_u_base)
    const auto base   = props.base;
#else
    const auto base   = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.base_t);
#endif
#if defined(HAS_UNIFORM_u_height)
    const auto height = max(props.height, base);
#else
    const auto height = max(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 8u, drawable.height_t), base);
#endif
#if defined(HAS_UNIFORM_u_opacity)
    const float opacity = props.opacity;
#else
    const float opacity = clamp(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.opacity_t), 0.0, 1.0) * props.opacity;
#endif
",
        roof_surface!(),
        r"
    const float t = 1.0;
    // Over terrain, the extrusion stands on the ground under its polygon's
    // centroid.
#if defined(TERRAIN)
    const float ele = vertx.ground_height;
#else
    const float ele = 0.0;
#endif
    const float z = top + ele;
    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    const float4 position = opacity > 0.0 ? projectTileFor3D(roof_pos, z, projectionVector[uboIndex]) : float4(0.0);

#if defined(HAS_UNIFORM_u_pattern_from)
    const auto pattern_from = tileProps.pattern_from;
#else
    const auto pattern_from = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 20u);
#endif
#if defined(HAS_UNIFORM_u_pattern_to)
    const auto pattern_to   = tileProps.pattern_to;
#else
    const auto pattern_to   = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 20u);
#endif

    const float2 pattern_tl_a = pattern_from.xy;
    const float2 pattern_br_a = pattern_from.zw;
    const float2 pattern_tl_b = pattern_to.xy;
    const float2 pattern_br_b = pattern_to.zw;

#if defined(HAS_UNIFORM_u_pattern_pixel_ratio)
    const float pixel_ratio_a = tileProps.pixel_ratio_from;
    const float pixel_ratio_b = tileProps.pixel_ratio_to;
#else
    const float pixel_ratio_a = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 24u).x;
    const float pixel_ratio_b = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 24u).x;
#endif
    const float tileZoomRatio = drawable.tile_ratio;
    const float fromScale = props.from_scale;
    const float toScale = props.to_scale;

    const float2 display_size_a = (pattern_br_a - pattern_tl_a) / pixel_ratio_a;
    const float2 display_size_b = (pattern_br_b - pattern_tl_b) / pixel_ratio_b;

    const float2 pos = roof_pos; // extrusion top

    const float ndotl = clamp(dot(normal, light_at(pos, projectionVector[uboIndex], props)), 0.0, 1.0);
    const float peak = max(0.5 + props.light_intensity, 1.0);
    float gradient = 1.0;

    if (normal.z == 0.0) {
        const float fMin = mix(0.7, 0.98, 1.0 - props.light_intensity);
        const float factor = clamp((t + max(base, 0.0)) * sqrt(max(height, 0.0) / 150.0), fMin, 1.0);
        gradient = (1.0 - props.vertical_gradient) + (props.vertical_gradient * factor);
    }

#if defined(WALL_OCCLUSION)
    const float4 lighting = float4(ndotl, gradient, peak, opacity);
#else
    const float4 lighting = float4(lit_color(float3(1.0), peak, ndotl, gradient, 1.0, props), 1.0) * opacity;
#if defined(SHADOWS)
    const float4 shadow_lighting = float4(lit_color(float3(1.0), peak, 0.0, gradient, 1.0, props), 1.0) * opacity;
#endif
#endif
#if defined(SHADOWS)
    const float3 shadow_uvw = shadow_coord_3d(
        pos,
        z,
        drawable.shadow_flat,
        props.shadow_flat_z,
        drawable.shadow_globe.xyz,
        props.shadow_globe_row0.xyz,
        props.shadow_globe_row1.xyz,
        props.shadow_globe_row2.xyz,
        projectionVector[uboIndex]
    );
#endif

    return {
        .position       = position,
#ifdef PARTIAL_TILE
        .tile_at        = (pos - drawable.tile_part.xy) * drawable.tile_part.zw,
#endif
        .lighting       = lighting,
#if !defined(HAS_UNIFORM_u_pattern_from)
        .pattern_from   = pattern_from,
#endif
#if !defined(HAS_UNIFORM_u_pattern_to)
        .pattern_to     = pattern_to,
#endif
        .pos_a          = get_pattern_pos(drawable.pixel_coord_upper, drawable.pixel_coord_lower, fromScale * display_size_a, tileZoomRatio, pos),
        .pos_b          = get_pattern_pos(drawable.pixel_coord_upper, drawable.pixel_coord_lower, toScale * display_size_b, tileZoomRatio, pos),
#if defined(WALL_OCCLUSION)
        .wall_height    = 1.0e9,
#endif
#if defined(SHADOWS)
#ifndef WALL_OCCLUSION
        .shadow_lighting = shadow_lighting,
#endif
        .shadow_coord    = float4(shadow_uvw, ndotl),
#endif
    };
}

fragment FragmentOutput fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
#if defined(SHADOWS)
    const float shadow_weight = props.shadow_params.x * shadow_occluded(in.shadow_coord.xyz, props.shadow_params.y, props.shadow_params.z, in.shadow_coord.w > 0.0, true, shadow_map, shadow_map_sampler);
#endif
#ifdef PARTIAL_TILE",
        crate::layers::tile_coverage::clip_msl!(),
        r"
#endif
    device const FillExtrusionTilePropsUBO& tileProps = tilePropsVector[uboIndex];

#if defined(HAS_UNIFORM_u_pattern_from)
    const auto pattern_from = float4(tileProps.pattern_from);
#else
    const auto pattern_from = float4(in.pattern_from);
#endif
#if defined(HAS_UNIFORM_u_pattern_to)
    const auto pattern_to = float4(tileProps.pattern_to);
#else
    const auto pattern_to = float4(in.pattern_to);
#endif

    const float2 pattern_tl_a = pattern_from.xy;
    const float2 pattern_br_a = pattern_from.zw;
    const float2 pattern_tl_b = pattern_to.xy;
    const float2 pattern_br_b = pattern_to.zw;

    // A crossfade at 0 or 1 shows one pattern, so skip the other.
    float4 color1 = float4(0.0);
    if (props.fade < 1.0) {
        const float2 imagecoord = glMod(in.pos_a, 1.0);
        const float2 pos = atlas_pos(pattern_tl_a / tileProps.texsize, (pattern_br_a - pattern_tl_a) / tileProps.texsize * imagecoord);
        color1 = image.sample(image_sampler, pos);
    }
    float4 color2 = float4(0.0);
    if (props.fade > 0.0) {
        const float2 imagecoord_b = glMod(in.pos_b, 1.0);
        const float2 pos2 = atlas_pos(pattern_tl_b / tileProps.texsize, (pattern_br_b - pattern_tl_b) / tileProps.texsize * imagecoord_b);
        color2 = image.sample(image_sampler, pos2);
    }

    float4 lighting = in.lighting;
#if defined(SHADOWS)
#if defined(WALL_OCCLUSION)
    lighting.x *= 1.0 - shadow_weight;
#else
    lighting = mix(lighting, in.shadow_lighting, shadow_weight);
#endif
#endif
#if defined(WALL_OCCLUSION)
    const float3 lit = lit_color(float3(1.0), lighting.z, lighting.x, lighting.y, wall_occlusion(in.wall_height, props), props);
    lighting = float4(lit, 1.0) * lighting.w;
#endif
    float4 color = mix(color1, color2, props.fade) * lighting;
    return { half4(mln_fog_at(color, in.position.w, in.position.xy, paintParams)) };
}
",
    ),
    fast_math: true,
});

pub(crate) const FILL_EXTRUSION: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: concat!(
        plain_stage!(),
        r"
FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {

    device const FillExtrusionDrawableUBO& drawable = drawableVector[uboIndex];

#if defined(HAS_UNIFORM_u_base)
    const auto base   = props.base;
#else
    const auto base   = row_number(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.base_t);
#endif
#if defined(HAS_UNIFORM_u_height)
    const auto height = max(props.height, base);
#else
    const auto height = max(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 8u, drawable.height_t), base);
#endif
#if defined(HAS_UNIFORM_u_opacity)
    const float opacity = props.opacity;
#else
    const float opacity = clamp(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.opacity_t), 0.0, 1.0) * props.opacity;
#endif
",
        roof_surface!(),
        r"
    const float t = 1.0;
    // Over terrain, the extrusion stands on the ground under its polygon's
    // centroid.
#if defined(TERRAIN)
    const float ele = vertx.ground_height;
#else
    const float ele = 0.0;
#endif
    const float z = top + ele;
    // An extrusion at 0 draws nothing, so it hides nothing behind it.
    const float4 position = opacity > 0.0 ? projectTileFor3D(roof_pos, z, projectionVector[uboIndex]) : float4(0.0);

    // The walls' color, which a roof without one of its own has.
#if defined(ELEVATION_COLOR) && !defined(HAS_UNIFORM_u_color)
    float4 color = row_block(ROW_DATA, vertx.feature, drawable.row_layout, 20u);
#elif defined(HAS_UNIFORM_u_color)
    float4 color = props.color;
#else
    float4 color = row_color(ROW_DATA, vertx.feature, drawable.row_layout, 20u, drawable.color_t);
#endif
    // The roof's color: the layer's, or the feature's. It has one unless
    // the values the color is of are negative.
#if defined(HAS_UNIFORM_u_roof_color)
    const bool roofed = props.roof_color.x >= 0.0;
    const float4 roof_color = props.roof_color;
#else
    const float4 roof_colors = row_color_stops(ROW_DATA, vertx.feature, drawable.row_layout, 24u);
    const bool roofed = (drawable.roof_color_t >= 1.0 || roof_colors.x >= 0.0)
        && (drawable.roof_color_t <= 0.0 || roof_colors.z >= 0.0);
    const float4 roof_color = unpack_mix_color(roof_colors, drawable.roof_color_t);
#endif
#if !defined(ELEVATION_COLOR)
    if (roofed) {
        color = roof_color;
    }
#endif

    const float2 light = light_of(normal, light_at(roof_pos, projectionVector[uboIndex], props), t, base, height, props);
    FragmentStage out = plain_stage(position, color, normal, light, opacity, z - ele, drawable.color_t, roof_pos, z, drawable, projectionVector[uboIndex], props);
#if defined(WALL_OCCLUSION)
    out.wall_height = 1.0e9;
#endif
#if defined(ELEVATION_COLOR) && !defined(WALL_OCCLUSION)
    if (roofed) {
        out.color = half4(shade(roof_color, light, opacity, 1.0, props));
#if defined(SHADOWS)
        out.shadow_color = half4(shade(roof_color, float2(0.0, light.y), opacity, 1.0, props));
#endif
    }
#endif
    return out;
}
",
    ),
    fast_math: true,
});

// An instance is a wall, as the instanced walls', and draws a quad on the
// ground around it. The resolve variant draws the quads onto the frame,
// which darkens by what the other drew into the layer's target.
pub(crate) const FILL_EXTRUSION_GROUND_OCCLUSION: MslSource = mln_gfx::minify_msl_source!(MslSource {
    vertex_main_function: r"vertexMain",
    fragment_main_function: r"fragmentMain",
    source: concat!(
        r"

struct FragmentStage {
    float4 position [[position]];
#ifdef PARTIAL_TILE
    float2 tile_at;
#endif
#if !defined(OCCLUSION_RESOLVE)
    float2 from_wall;
    float2 wall [[flat]];
#endif
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]] MLN_VERTEX_BINDINGS) {
    device const FillExtrusionDrawableUBO& drawable = drawableVector[uboIndex];
    FragmentStage out = {};

    // An instance that ends a ring has no wall.
    if ((uint(vertx.decimals_ed.x) & 1u) != 0u) {
        return out;
    }

#if defined(HAS_UNIFORM_u_base)
    const float base = max(props.base, 0.0);
#else
    const float base = max(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 4u, drawable.base_t), 0.0);
#endif
#if defined(HAS_UNIFORM_u_height)
    const float height = max(props.height, 0.0);
#else
    const float height = max(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 8u, drawable.height_t), 0.0);
#endif
#if defined(HAS_UNIFORM_u_opacity)
    const float opacity = props.opacity;
#else
    const float opacity = clamp(row_number(ROW_DATA, vertx.feature, drawable.row_layout, 12u, drawable.opacity_t), 0.0, 1.0) * props.opacity;
#endif

    // What stands on the ground darkens it: a base in the air fades as the
    // ground does away from a wall, and a wall lower than the radius darkens
    // less.
    const float radius = drawable.ground_occlusion_radius.x;
    const float lifted = 1.0 - clamp(base / radius, 0.0, 1.0);
    const float strength = drawable.ground_occlusion_intensity * opacity * lifted * sqrt(lifted) * clamp((height - base) / radius, 0.0, 1.0);
    if (strength <= 0.0) {
        return out;
    }

    // The quad's corner: x picks the wall's end, y the side of the wall.
    const float2 p1 = float2(vertx.outline_pos);
    const float2 p2 = float2(vertx.next_outline_pos);
    const float span = distance(p1, p2);
    const float2 along = span > 0.0 ? (p2 - p1) / span : float2(1.0, 0.0);
    const float end = float(vertx.pos.x);
    const float side = 2.0 * float(vertx.pos.y) - 1.0;
    const float reach = drawable.ground_occlusion_radius.y;
    const float2 at = mix(p1, p2, end) + (along * (2.0 * end - 1.0) + float2(-along.y, along.x) * side) * reach;
#ifdef PARTIAL_TILE
    out.tile_at = (at - drawable.tile_part.xy) * drawable.tile_part.zw;
#endif
    out.position = projectTileFor3D(at, 0.0, projectionVector[uboIndex]);

#if !defined(OCCLUSION_RESOLVE)
    // Along the wall from its first end and across it, in radii, then the
    // wall's length in radii and how much it darkens the ground at it.
    out.from_wall = float2(mix(-1.0, span / reach + 1.0, end), side);
    out.wall = float2(span / reach, strength);
#endif
    return out;
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]] MLN_FRAGMENT_BINDINGS) {
#ifdef PARTIAL_TILE",
        crate::layers::tile_coverage::clip_msl!(),
        r"
#endif
#if defined(OCCLUSION_RESOLVE)
    const float occluded = ground_occlusion.sample(ground_occlusion_sampler, in.position.xy / paintParams.world_size).r;
    return half4(0.0, 0.0, 0.0, occluded);
#else
    // The distance to the wall, in radii.
    const float beyond = max(max(-in.from_wall.x, in.from_wall.x - in.wall.x), 0.0);
    const float nearness = max(1.0 - length(float2(beyond, in.from_wall.y)), 0.0);
    return half4(in.wall.y * nearness * sqrt(nearness));
#endif
}
"
    ),
    fast_math: true,
});
