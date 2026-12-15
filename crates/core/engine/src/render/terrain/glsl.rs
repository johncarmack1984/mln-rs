//! The GLSL (for Vulkan, D3D12, OpenGL, and OpenGL ES) of the terrain's
//! programs, and the snippets of the ground that other programs include.

use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSource};

/// The DEM, which GL ES samples at `highp`.
pub const TERRAIN_DECLARATIONS: GlslEsDeclarations =
    GlslEsDeclarations { highp_samplers: &["ground_dem"], ..GlslEsDeclarations::DEFAULT };

/// What the terrain variant of a program that hides behind the ground in
/// front of it reads of the ground's depth, within `#ifdef TERRAIN` of its
/// vertex stage: whether that ground hides a point (`ground_visibility`).
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_glsl_ground_visibility {
    () => {
        r"
#ifdef TERRAIN
// 1 where a point `w` from the eye, at `ndc`, is in front of the ground drawn
// there, fading to 0 behind it over a short ramp of its NDC depth, which
// `depth_factor` scales; 1 where no ground is drawn there or `ndc` is outside
// the view. GL stores rows from the bottom; Vulkan/D3D12 from the top.
highp float ground_depth_opacity(highp vec2 ndc, highp float w, highp float depth_factor) {
    if (any(greaterThan(abs(ndc), vec2(1.0)))) {
        return 1.0;
    }
    ivec2 size = textureSize(u_ground_depth, 0);
#ifdef MLN_GL
    highp vec2 pos = (ndc * 0.5 + 0.5) * vec2(size);
#else
    highp vec2 pos = (vec2(ndc.x, -ndc.y) * 0.5 + 0.5) * vec2(size);
#endif
    ivec2 texel = clamp(ivec2(floor(pos)), ivec2(0), size - 1);
    highp uvec4 bytes = uvec4(round(texelFetch(u_ground_depth, texel, 0) * 255.0));
    highp float ground = uintBitsToFloat(bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u));
    if (!(ground > 0.0)) {
        return 1.0;
    }
    highp float d = depth_factor * (1.0 / w - 1.0 / ground) + 0.0001;
    return 1.0 - clamp(-500.0 * d, 0.0, 1.0);
}

// The visibility of the point at `clip`: 1 where the ground drawn in front
// doesn't hide it, 0 where it does, averaged with the point 0.01 NDC above it
// where it is partly hidden. The ramp's scale is `2n` of a near plane `n` a
// fiftieth of the view's height, in pixels, a `GlobalPaintParamsUBO`'s
// `world_size.y / pixel_ratio`.
highp float ground_visibility(highp vec4 clip, highp float view_height) {
    if (clip.w <= 0.0) {
        return 1.0;
    }
    highp vec2 ndc = clip.xy / clip.w;
    highp float depth_factor = view_height / 25.0;
    highp float visibility = ground_depth_opacity(ndc, clip.w, depth_factor);
    if (visibility > 0.95) {
        return 1.0;
    }
    return (visibility + ground_depth_opacity(ndc + vec2(0.0, 0.01), clip.w, depth_factor)) / 2.0;
}
#endif
"
    };
}

/// The height rule of `crate::tile::dem`, over the DEM tile a draw reads: its
/// RGBA8 texels behind a two-texel border, decoded by the terrain's uniform
/// block, `terrain`. A macro, so that `concat!` puts it in the vertex stages
/// that read the DEM.
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_glsl_ground_height {
    () => {
        r"

// The height in meters of the DEM's bordered texel at `texel`, clamped to the
// texture, decoded by `terrain`.
highp float ground_texel_height(ivec2 texel) {
    ivec2 last = textureSize(u_ground_dem, 0) - 1;
    highp vec3 rgb = round(texelFetch(u_ground_dem, clamp(texel, ivec2(0), last), 0).rgb * 255.0);
    highp vec4 unpack = terrain.unpack;
    return (rgb.r * unpack.x + rgb.g * unpack.y + rgb.b * unpack.z + unpack.w) * terrain.unpack_scale;
}

// The height in meters, exaggerated, at `pos` in tile units of a tile that
// reads its DEM at `dem_coords`: the DEM uv's scale and offset, then the
// DEM's width in pixels, 0 for flat ground.
highp float ground_height(highp vec2 pos, highp vec4 dem_coords) {
    highp float dim = dem_coords.w;
    if (dim == 0.0) {
        return 0.0;
    }
    highp vec2 coord = (pos / 8192.0 * dem_coords.x + dem_coords.yz) * dim + 1.5;
    highp vec2 first = floor(coord);
    highp vec2 f = coord - first;
    ivec2 texel = ivec2(first);
    highp float tl = ground_texel_height(texel);
    highp float tr = ground_texel_height(texel + ivec2(1, 0));
    highp float bl = ground_texel_height(texel + ivec2(0, 1));
    highp float br = ground_texel_height(texel + ivec2(1, 1));
    highp float top = tl * (1.0 - f.x) + tr * f.x;
    highp float bottom = bl * (1.0 - f.x) + br * f.x;
    return (top * (1.0 - f.y) + bottom * f.y) * terrain.exaggeration;
}
"
    };
}

/// `fogged`, which covers a color of the surface with the fog of the
/// terrain's uniform block, `terrain`.
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_glsl_terrain_fog {
    () => {
        r"

// `color`, premultiplied, of the surface `view_depth` pixels along the view,
// covered by the fog of `terrain`: mixed in linear components toward the fog's
// color by the square of how far past the ground blend the fog's depth is. The
// fog's alpha weighs its color; the coverage stays.
highp vec4 fogged(highp vec4 color, highp float view_depth) {
    highp float near = terrain.depth_range.x;
    highp float far = terrain.depth_range.y;
    highp float depth = min(far / (far - near) * (1.0 - near / view_depth), 1.0);
    if (terrain.ground_blend >= 1.0 || depth <= terrain.ground_blend || color.a == 0.0) {
        return color;
    }
    highp float horizon = smoothstep(0.0, 1.0, (depth - terrain.horizon_blend) / max(1.0 - terrain.horizon_blend, 1e-6));
    highp vec4 tint = mix(terrain.fog_color, terrain.horizon_color, horizon);
    highp float along = (depth - terrain.ground_blend) / (1.0 - terrain.ground_blend);
    highp float strength = along * along;
    highp vec3 surface = pow(color.rgb / color.a, vec3(2.2));
    highp vec3 mixed = surface * (1.0 - strength * tint.a) + tint.rgb * strength;
    return vec4(pow(mixed, vec3(1.0 / 2.2)) * color.a, color.a);
}
"
    };
}

/// The surface's and the probe's vertex prelude: the height rule, and the
/// height of the surface's vertices.
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_glsl_terrain_props {
    () => {
        concat!(
            $crate::terrain_glsl_ground_height!(),
            r"

// The height of the surface's vertex at `pos`, in tile units of a tile that
// reads its DEM at `dem_coords`: the ground's, or sea level at a pole.
highp float surface_height(highp vec2 pos, highp vec4 dem_coords) {
    if (pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y) {
        return 0.0;
    }
    return ground_height(pos, dem_coords);
}
"
        )
    };
}
pub(crate) use crate::terrain_glsl_terrain_props as terrain_props;

/// Builds a GLSL terrain surface shader ([`GlslSource`]): with no arguments for
/// plain drapes, or with `($defs, $shade)` to inject custom fragment-stage
/// helpers and shading (`color`, `v_tile_pos`, `v_cap` -> `shaded`).
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_glsl_surface {
    () => {
        $crate::terrain_glsl_surface!("", "")
    };
    ($defs:expr, $shade:expr) => {
        mln_gfx::shaders::source::GlslSource {
            vertex: concat!(
                $crate::terrain_glsl_terrain_props!(),
                $crate::shadow_glsl_project!(),
                r"

MLN_LOC(0) out vec2 v_drape_pos;
// How far along the view, in pixels: the clip w.
MLN_LOC(1) out highp float v_view_depth;
// The position within the tile itself, 0 to 1 from its top left
// corner, for custom surface shading.
MLN_LOC(2) out vec2 v_tile_pos;
// Past 0 on a cap to a pole, whose vertex at the pole has 1.
MLN_LOC(3) out float v_cap;
#ifdef SHADOWS
MLN_LOC(4) out highp vec3 v_shadow_coord;
#endif

void main() {
    vec2 pos = vec2(a_pos.xy);
    float skirt = float(a_pos.z);
    float height = surface_height(pos, MLN_ELEM(drawableVector).dem_coords);
    float elev = height - skirt * terrain.skirt_length;
    vec2 tile_pos = clamp(pos / 8192.0, vec2(0.0), vec2(1.0));
    gl_Position = projectTileFor3D(pos, elev);
    vec2 drape_pos = tile_pos * MLN_ELEM(drawableVector).drape_coords.x + MLN_ELEM(drawableVector).drape_coords.yz;
#ifdef MLN_GL
    v_drape_pos = vec2(drape_pos.x, 1.0 - drape_pos.y);
#else
    v_drape_pos = drape_pos;
#endif
    v_view_depth = gl_Position.w;
    v_tile_pos = tile_pos;
    v_cap = pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y ? 1.0 : 0.0;
#ifdef SHADOWS
    v_shadow_coord = shadow_coord_3d(
        pos,
        elev,
        MLN_ELEM(drawableVector).shadow_flat,
        terrain.shadow_flat_z,
        MLN_ELEM(drawableVector).shadow_globe.xyz,
        terrain.shadow_globe_row0.xyz,
        terrain.shadow_globe_row1.xyz,
        terrain.shadow_globe_row2.xyz
    );
#endif
}
"
            ),
            fragment: concat!(
                $crate::terrain_glsl_terrain_fog!(),
                $crate::shadow_glsl_sample!(),
                r"

MLN_LOC(0) in vec2 v_drape_pos;
MLN_LOC(1) in highp float v_view_depth;
MLN_LOC(2) in vec2 v_tile_pos;
MLN_LOC(3) in float v_cap;
#ifdef SHADOWS
MLN_LOC(4) in highp vec3 v_shadow_coord;
#endif

",
                $defs,
                r"
void main() {
    vec4 color = texture(u_drape, v_drape_pos);
    vec4 shaded = color;
",
                $shade,
                r"
#ifdef SHADOWS
    highp float occluded = shadow_occluded(v_shadow_coord, terrain.shadow_params.y);
    highp float shadow_factor = 1.0 - terrain.shadow_params.x * occluded;
    shaded.rgb *= shadow_factor;
#endif
    fragColor = fogged(shaded, v_view_depth);
}
"
            ),
        }
    };
}

/// The terrain's surface: a tile's grid, raised to the heights of the tile's
/// DEM with its skirts lowered and projected through the tile's projection,
/// in the colors of the tile's drape. A pole's vertices stand at sea level.
/// GL stores the drape's rows bottom first, so GL samples it at `1 - v`.
/// The fog of `terrain` covers it.
pub(crate) const TERRAIN: GlslSource = terrain_glsl_surface!();

pub(crate) const TERRAIN_ES: GlslEsSource = TERRAIN.es(&TERRAIN_DECLARATIONS);

/// The ground's depth: the surface's grid, raised and projected as
/// `TERRAIN` does, writing each pixel's eye distance, an `f32`'s bits,
/// least significant byte first, as the texel's channels.
pub(crate) const TERRAIN_DEPTH: GlslSource = GlslSource {
    vertex: concat!(
        terrain_props!(),
        r"

// The eye distance, which interpolates exactly across a triangle.
MLN_LOC(0) out highp float v_distance;

void main() {
    vec2 pos = vec2(a_pos.xy);
    float skirt = float(a_pos.z);
    float height = surface_height(pos, MLN_ELEM(drawableVector).dem_coords);
    gl_Position = projectTileFor3D(pos, height - skirt * terrain.skirt_length);
    v_distance = gl_Position.w;
}
"
    ),
    fragment: r"

MLN_LOC(0) in highp float v_distance;

void main() {
    highp uint bits = floatBitsToUint(v_distance);
    highp uvec4 bytes = uvec4(bits, bits >> 8u, bits >> 16u, bits >> 24u) & uvec4(255u);
    fragColor = vec4(bytes) / 255.0;
}
",
};

pub(crate) const TERRAIN_DEPTH_ES: GlslEsSource = TERRAIN_DEPTH.es(&TERRAIN_DECLARATIONS);
