//! The GLSL (for Vulkan, OpenGL, and OpenGL ES) of the terrain's
//! programs, and the snippets of the ground that other programs include.

use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSection, GlslSource};

/// The DEM, which GL ES samples at `highp`.
pub const TERRAIN_DECLARATIONS: GlslEsDeclarations =
    GlslEsDeclarations { highp_samplers: &["ground_dem"], ..GlslEsDeclarations::DEFAULT };

/// The surface's and the probe's vertex prelude: the height rule of
/// `crate::tile::dem` over the DEM tile a draw reads, plus `surface_height`.
pub const TERRAIN_PROPS: GlslSection = mln_gfx::glsl_section!(concat!(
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
",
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
));

#[doc(hidden)]
pub const SURFACE_SLOPE: GlslSection = mln_gfx::glsl_section!(
    r"
#ifdef LIGHTING
highp vec2 surface_slope(highp vec2 pos, highp vec4 dem_coords, highp vec4 dem_scale, highp float tile_y) {
    highp float dim = dem_coords.w;
    if (dim == 0.0 || pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y) {
        return vec2(0.0, 0.0);
    }
    highp vec2 coord = (pos / 8192.0 * dem_coords.x + dem_coords.yz) * dim + 1.5;
    highp vec2 first = floor(coord);
    highp vec2 f = coord - first;
    ivec2 texel = ivec2(first);
    highp float c00 = ground_texel_height(texel);
    highp float c10 = ground_texel_height(texel + ivec2(1, 0));
    highp float c01 = ground_texel_height(texel + ivec2(0, 1));
    highp float c11 = ground_texel_height(texel + ivec2(1, 1));
    highp float top = c00 * (1.0 - f.x) + c10 * f.x;
    highp float bottom = c01 * (1.0 - f.x) + c11 * f.x;

    highp float l0 = ground_texel_height(texel + ivec2(-1, 0));
    highp float l1 = ground_texel_height(texel + ivec2(-1, 1));
    highp float r0 = ground_texel_height(texel + ivec2(2, 0));
    highp float r1 = ground_texel_height(texel + ivec2(2, 1));
    highp float u0 = ground_texel_height(texel + ivec2(0, -1));
    highp float u1 = ground_texel_height(texel + ivec2(1, -1));
    highp float d0 = ground_texel_height(texel + ivec2(0, 2));
    highp float d1 = ground_texel_height(texel + ivec2(1, 2));

    highp float h_left = (l0 * (1.0 - f.x) + c00 * f.x) * (1.0 - f.y) + (l1 * (1.0 - f.x) + c01 * f.x) * f.y;
    highp float h_right = (c10 * (1.0 - f.x) + r0 * f.x) * (1.0 - f.y) + (c11 * (1.0 - f.x) + r1 * f.x) * f.y;
    highp float h_up = (u0 * (1.0 - f.x) + u1 * f.x) * (1.0 - f.y) + top * f.y;
    highp float h_down = bottom * (1.0 - f.y) + (d0 * (1.0 - f.x) + d1 * f.x) * f.y;

    highp vec2 inv_m = mix(dem_scale.xy, dem_scale.zw, tile_y);
    highp float slope_x = (h_right - h_left) * 0.5 * terrain.exaggeration * inv_m.x;
    highp float slope_y = (h_down - h_up) * 0.5 * terrain.exaggeration * inv_m.y;
    return vec2(slope_x, slope_y);
}
#endif

MLN_LOC(0) out highp vec2 v_drape_pos;
#ifdef SHADOWS
MLN_LOC(1) out highp vec4 v_shadow_coord;
#endif
#ifdef LIGHTING
MLN_LOC(2) out highp float v_ndotl;
#endif
"
);

#[doc(hidden)]
pub const SURFACE_VERTEX_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"

void main() {
    vec2 pos = vec2(a_pos.xy);
    float skirt = float(a_pos.z);
    vec2 tile_pos = clamp(pos / 8192.0, vec2(0.0), vec2(1.0));
    float height = surface_height(pos, MLN_drawableVector_dem_coords);
#ifdef LIGHTING
    highp vec2 slope = surface_slope(pos, MLN_drawableVector_dem_coords, MLN_drawableVector_dem_scale, tile_pos.y);
    highp vec3 normal = normalize(vec3(slope, 1.0));
#endif
    float elev = height - skirt * terrain.skirt_length;
    gl_Position = projectTileFor3D(pos, elev);
    vec2 drape_pos = tile_pos * MLN_drawableVector_drape_coords.x + MLN_drawableVector_drape_coords.yz;
#ifdef MLN_GL
    v_drape_pos = vec2(drape_pos.x, 1.0 - drape_pos.y);
#else
    v_drape_pos = drape_pos;
#endif
"
);

#[doc(hidden)]
pub const SURFACE_VERTEX_TAIL: GlslSection = mln_gfx::glsl_section!(
    r"
#ifdef SHADOWS
#ifdef PROJECTION_GLOBE
    highp vec3 radial = normalize(MLN_PROJECTION_anchor.xyz + projectToSphere(pos + MLN_PROJECTION_translate, pos));
    highp float sun = mix(terrain.light_dir.z, dot(terrain.globe_light_dir.xyz, radial), terrain.globe_light_dir.w);
    highp float daylight = smoothstep(0.0, 0.15, sun);
#else
    highp float daylight = 1.0;
#endif
    highp vec3 shadow_pos = shadow_coord_3d(
        pos,
        elev,
        MLN_drawableVector_shadow_flat,
        terrain.shadow_flat_z,
        MLN_drawableVector_shadow_globe.xyz,
        terrain.shadow_globe_row0.xyz,
        terrain.shadow_globe_row1.xyz,
        terrain.shadow_globe_row2.xyz
    );
    v_shadow_coord = vec4(shadow_pos, daylight);
#endif
#ifdef LIGHTING
#ifdef PROJECTION_GLOBE
    highp vec3 up = normalize(MLN_PROJECTION_anchor.xyz + projectToSphere(pos + MLN_PROJECTION_translate, pos));
    highp vec3 east_raw = vec3(up.z, 0.0, -up.x);
    highp float east_len = length(east_raw);
    highp vec3 east = east_len > 1e-6 ? east_raw / east_len : vec3(1.0, 0.0, 0.0);
    highp vec3 south = cross(east, up);
    highp vec3 lg = terrain.globe_light_dir.xyz;
    highp vec3 turned = vec3(-dot(lg, east), -dot(lg, south), dot(lg, up));
    highp vec3 local_light = mix(terrain.light_dir.xyz, turned, terrain.globe_light_dir.w);
    v_ndotl = clamp(dot(normal, local_light), 0.0, 1.0);
#else
    v_ndotl = clamp(dot(normal, terrain.light_dir.xyz), 0.0, 1.0);
#endif
#endif
}
"
);

#[doc(hidden)]
pub const SURFACE_FRAGMENT_HEAD: GlslSection = mln_gfx::glsl_section!(
    r"

MLN_LOC(0) in highp vec2 v_drape_pos;
#ifdef SHADOWS
MLN_LOC(1) in highp vec4 v_shadow_coord;
#endif
#ifdef LIGHTING
MLN_LOC(2) in highp float v_ndotl;
#endif
"
);

#[doc(hidden)]
pub const SURFACE_LIGHTING: GlslSection = mln_gfx::glsl_section!(
    r"
#ifdef SHADOWS
    highp float daylight = v_shadow_coord.w;
    highp float occluded = shadow_occluded(v_shadow_coord.xyz, terrain.light_direct.w, terrain.shadow_filter.x, daylight > 0.0, true) * daylight;
    highp float neutral = 1.0 - terrain.ground_darkening * occluded;
#else
    highp float neutral = 1.0;
#endif
#ifdef LIGHTING
    highp float ndotl = clamp(v_ndotl, 0.0, 1.0);
#ifdef SHADOWS
    highp float direct = ndotl * (1.0 - terrain.light_ambient.w * occluded);
#else
    highp float direct = ndotl;
#endif
    highp vec3 lit = min(vec3(1.0), terrain.light_ambient.rgb + terrain.light_direct.rgb * direct);
    shaded = vec4(shaded.rgb * mix(vec3(neutral), lit, terrain.light_dir.w), shaded.a);
#else
    shaded = vec4(shaded.rgb * neutral, shaded.a);
#endif
    fragColor = mln_fog(shaded, gl_FragCoord.w);
}
"
);

/// Builds a GLSL terrain surface shader ([`GlslSource`]): with no arguments for
/// plain drapes, or with `($vertex_outs, $vertex_extra, $fragment_ins,
/// [$defs...], $shade)` to inject extra varyings, vertex computations (`pos`,
/// `tile_pos`), fragment helper sections, and shading that defines `vec4 shaded`.
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_glsl_surface {
    () => {
        $crate::terrain_glsl_surface!(
            "",
            "",
            "",
            [],
            "    vec4 shaded = texture(u_drape, v_drape_pos);\n"
        )
    };
    ($vertex_outs:expr, $vertex_extra:expr, $fragment_ins:expr, [$($def:expr),* $(,)?], $shade:expr) => {
        mln_gfx::shaders::source::GlslSource {
            vertex: &[
                $crate::shaders::terrain::glsl::TERRAIN_PROPS,
                $crate::draw::shadow::glsl::IFDEF_SHADOWS,
                $crate::draw::shadow::glsl::SHADOW_PROJECT,
                $crate::draw::shadow::glsl::ENDIF,
                $crate::shaders::terrain::glsl::SURFACE_SLOPE,
                mln_gfx::glsl_section!($vertex_outs),
                $crate::shaders::terrain::glsl::SURFACE_VERTEX_HEAD,
                mln_gfx::glsl_section!($vertex_extra),
                $crate::shaders::terrain::glsl::SURFACE_VERTEX_TAIL,
            ],
            fragment: &[
                $crate::draw::shadow::glsl::IFDEF_SHADOWS,
                $crate::draw::shadow::glsl::SHADOW_SAMPLE,
                $crate::draw::shadow::glsl::ENDIF,
                $crate::shaders::terrain::glsl::SURFACE_FRAGMENT_HEAD,
                mln_gfx::glsl_section!(concat!($fragment_ins, "\n\n")),
                $($def,)*
                mln_gfx::glsl_section!(concat!("\nvoid main() {\n", $shade)),
                $crate::shaders::terrain::glsl::SURFACE_LIGHTING,
            ],
        }
    };
}

/// The terrain's surface: a tile's grid, raised to the heights of the tile's
/// DEM with its skirts lowered and projected through the tile's projection,
/// in the colors of the tile's drape. A pole's vertices stand at sea level.
/// GL stores the drape's rows bottom first, so GL samples it at `1 - v`.
pub(crate) const TERRAIN: GlslSource = terrain_glsl_surface!();

pub(crate) const TERRAIN_ES: GlslEsSource = TERRAIN.es(&TERRAIN_DECLARATIONS);

/// The ground's depth: the surface's grid, raised and projected as
/// `TERRAIN` does, writing each pixel's eye distance, an `f32`'s bits,
/// least significant byte first, as the texel's channels.
pub(crate) const TERRAIN_DEPTH: GlslSource = GlslSource {
    vertex: &[
        TERRAIN_PROPS,
        mln_gfx::glsl_section!(
            r"

// The eye distance, which interpolates exactly across a triangle.
MLN_LOC(0) out highp float v_distance;

void main() {
    vec2 pos = vec2(a_pos.xy);
    float skirt = float(a_pos.z);
    float height = surface_height(pos, MLN_drawableVector_dem_coords);
    gl_Position = projectTileFor3D(pos, height - skirt * terrain.skirt_length);
    v_distance = gl_Position.w;
}
"
        ),
    ],
    fragment: &[mln_gfx::glsl_section!(
        r"

MLN_LOC(0) in highp float v_distance;

void main() {
    highp uint bits = floatBitsToUint(v_distance);
    highp uvec4 bytes = uvec4(bits, bits >> 8u, bits >> 16u, bits >> 24u) & uvec4(255u);
    fragColor = vec4(bytes) / 255.0;
}
"
    )],
};

pub(crate) const TERRAIN_DEPTH_ES: GlslEsSource = TERRAIN_DEPTH.es(&TERRAIN_DECLARATIONS);
