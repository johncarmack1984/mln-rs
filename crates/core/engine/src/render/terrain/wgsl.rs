//! The WGSL of the terrain's programs, and the snippets of the ground that
//! other programs include.

use mln_gfx::shaders::source::WgslSource;

/// The height rule of `crate::tile::dem`, over the DEM tile a draw reads: its
/// RGBA8 texels behind a two-texel border, decoded by a `TerrainSurfaceUBO`,
/// plus `surface_height` (sea level at a pole).
pub const TERRAIN_PRELUDE: &str = mln_gfx::minify_wgsl!(
    r"
// The height in meters of the DEM's bordered texel at `texel`, clamped to
// the texture, decoded by `terrain`.
fn ground_texel_height(texel: vec2<i32>) -> f32 {
    let last = vec2<i32>(textureDimensions(ground_dem)) - 1;
    let rgb = round(textureLoad(ground_dem, clamp(texel, vec2<i32>(0), last), 0).rgb * 255.0);
    let unpack = terrain.unpack;
    return (rgb.r * unpack.x + rgb.g * unpack.y + rgb.b * unpack.z + unpack.w) * terrain.unpack_scale;
}

// The height in meters, exaggerated, at `pos` in tile units of a tile that
// reads its DEM at `dem_coords`: the DEM uv's scale and offset, then the
// DEM's width in pixels, 0 for flat ground.
fn ground_height(pos: vec2<f32>, dem_coords: vec4<f32>) -> f32 {
    let dim = dem_coords.w;
    if (dim == 0.0) {
        return 0.0;
    }
    let coord = (pos / 8192.0 * dem_coords.x + dem_coords.yz) * dim + 1.5;
    let first = floor(coord);
    let f = coord - first;
    let texel = vec2<i32>(first);
    let tl = ground_texel_height(texel);
    let tr = ground_texel_height(texel + vec2<i32>(1, 0));
    let bl = ground_texel_height(texel + vec2<i32>(0, 1));
    let br = ground_texel_height(texel + vec2<i32>(1, 1));
    let top = tl * (1.0 - f.x) + tr * f.x;
    let bottom = bl * (1.0 - f.x) + br * f.x;
    return (top * (1.0 - f.y) + bottom * f.y) * terrain.exaggeration;
}

// The height of the surface's vertex at `pos`, in tile units of a tile that
// reads its DEM at `dem_coords`: the ground's, or sea level at a pole.
fn surface_height(pos: vec2<f32>, dem_coords: vec4<f32>) -> f32 {
    if (pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y) {
        return 0.0;
    }
    return ground_height(pos, dem_coords);
}
"
);

#[doc(hidden)]
pub const SURFACE_SLOPE: &str = mln_gfx::minify_wgsl!(
    r"
#ifdef LIGHTING
// Surface slope `(dz/dx, dz/dy)` from the 12-texel cross
// centered on `pos`, strictly inside the DEM's two-texel border.
fn surface_slope(pos: vec2<f32>, dem_coords: vec4<f32>, dem_scale: vec4<f32>, tile_y: f32) -> vec2<f32> {
    let dim = dem_coords.w;
    if (dim == 0.0 || pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y) {
        return vec2<f32>(0.0, 0.0);
    }
    let coord = (pos / 8192.0 * dem_coords.x + dem_coords.yz) * dim + 1.5;
    let first = floor(coord);
    let f = coord - first;
    let texel = vec2<i32>(first);
    let c00 = ground_texel_height(texel);
    let c10 = ground_texel_height(texel + vec2<i32>(1, 0));
    let c01 = ground_texel_height(texel + vec2<i32>(0, 1));
    let c11 = ground_texel_height(texel + vec2<i32>(1, 1));
    let top = c00 * (1.0 - f.x) + c10 * f.x;
    let bottom = c01 * (1.0 - f.x) + c11 * f.x;

    let l0 = ground_texel_height(texel + vec2<i32>(-1, 0));
    let l1 = ground_texel_height(texel + vec2<i32>(-1, 1));
    let r0 = ground_texel_height(texel + vec2<i32>(2, 0));
    let r1 = ground_texel_height(texel + vec2<i32>(2, 1));
    let u0 = ground_texel_height(texel + vec2<i32>(0, -1));
    let u1 = ground_texel_height(texel + vec2<i32>(1, -1));
    let d0 = ground_texel_height(texel + vec2<i32>(0, 2));
    let d1 = ground_texel_height(texel + vec2<i32>(1, 2));

    let h_left = (l0 * (1.0 - f.x) + c00 * f.x) * (1.0 - f.y) + (l1 * (1.0 - f.x) + c01 * f.x) * f.y;
    let h_right = (c10 * (1.0 - f.x) + r0 * f.x) * (1.0 - f.y) + (c11 * (1.0 - f.x) + r1 * f.x) * f.y;
    let h_up = (u0 * (1.0 - f.x) + u1 * f.x) * (1.0 - f.y) + top * f.y;
    let h_down = bottom * (1.0 - f.y) + (d0 * (1.0 - f.x) + d1 * f.x) * f.y;

    let inv_m = mix(dem_scale.xy, dem_scale.zw, tile_y);
    let slope_x = (h_right - h_left) * 0.5 * terrain.exaggeration * inv_m.x;
    let slope_y = (h_down - h_up) * 0.5 * terrain.exaggeration * inv_m.y;
    return vec2<f32>(slope_x, slope_y);
}
#endif
"
);

#[doc(hidden)]
pub const SURFACE_VERTEX_HEAD: &str = mln_gfx::minify_wgsl!(
    r"
@vertex
fn main(in: VertexInput) -> VertexOutput {
    let drawable = drawableVector[globalIndex.value];
    let projection = projectionVector[globalIndex.value];
    let pos = vec2<f32>(in.pos.xy);
    let skirt = f32(in.pos.z);
    let tile_pos = clamp(pos / 8192.0, vec2<f32>(0.0), vec2<f32>(1.0));
    let height = surface_height(pos, drawable.dem_coords);
#ifdef LIGHTING
    let slope = surface_slope(pos, drawable.dem_coords, drawable.dem_scale, tile_pos.y);
    let normal = normalize(vec3<f32>(slope, 1.0));
#endif
    let elev = height - skirt * terrain.skirt_length;
    var out: VertexOutput;
    out.position = projectTileFor3D(pos, elev, projection);
    out.drape_pos = tile_pos * drawable.drape_coords.x + drawable.drape_coords.yz;
"
);

#[doc(hidden)]
pub const SURFACE_VERTEX_TAIL: &str = mln_gfx::minify_wgsl!(
    r"
#ifdef SHADOWS
#ifdef PROJECTION_GLOBE
    let radial = normalize(projection.anchor.xyz + projectToSphere(pos + projection.translate, pos, projection));
    let sun = mix(terrain.light_dir.z, dot(terrain.globe_light_dir.xyz, radial), terrain.globe_light_dir.w);
    let daylight = smoothstep(0.0, 0.15, sun);
#else
    let daylight = 1.0;
#endif
    let shadow_pos = shadow_coord_3d(
        pos,
        elev,
        drawable.shadow_flat,
        terrain.shadow_flat_z,
        drawable.shadow_globe.xyz,
        terrain.shadow_globe_row0.xyz,
        terrain.shadow_globe_row1.xyz,
        terrain.shadow_globe_row2.xyz,
        projection,
    );
    out.shadow_coord = vec4<f32>(shadow_pos, daylight);
#endif
#ifdef LIGHTING
#ifdef PROJECTION_GLOBE
    let up = normalize(projection.anchor.xyz + projectToSphere(pos + projection.translate, pos, projection));
    let east_raw = vec3<f32>(up.z, 0.0, -up.x);
    let east_len = length(east_raw);
    let east = select(vec3<f32>(1.0, 0.0, 0.0), east_raw / max(east_len, 1e-6), east_len > 1e-6);
    let south = cross(east, up);
    let lg = terrain.globe_light_dir.xyz;
    let turned = vec3<f32>(-dot(lg, east), -dot(lg, south), dot(lg, up));
    let local_light = mix(terrain.light_dir.xyz, turned, terrain.globe_light_dir.w);
    out.ndotl = clamp(dot(normal, local_light), 0.0, 1.0);
#else
    out.ndotl = clamp(dot(normal, terrain.light_dir.xyz), 0.0, 1.0);
#endif
#endif
    return out;
}
"
);

#[doc(hidden)]
pub const SURFACE_LIGHTING: &str = mln_gfx::minify_wgsl!(
    r"
#ifdef SHADOWS
    let daylight = in.shadow_coord.w;
    let occluded = shadow_occluded(in.shadow_coord.xyz, terrain.light_direct.w, terrain.shadow_filter.x, daylight > 0.0, true) * daylight;
    let neutral = 1.0 - terrain.ground_darkening * occluded;
#else
    let neutral = 1.0;
#endif
#ifdef LIGHTING
    let ndotl = clamp(in.ndotl, 0.0, 1.0);
#ifdef SHADOWS
    let direct = ndotl * (1.0 - terrain.light_ambient.w * occluded);
#else
    let direct = ndotl;
#endif
    let lit = min(vec3<f32>(1.0), terrain.light_ambient.rgb + terrain.light_direct.rgb * direct);
    shaded = vec4<f32>(shaded.rgb * mix(vec3<f32>(neutral), lit, terrain.light_dir.w), shaded.a);
#else
    shaded = vec4<f32>(shaded.rgb * neutral, shaded.a);
#endif
    return mln_fog_at(shaded, in.position.w, in.position.xy);
}
"
);

/// Builds a WGSL terrain surface shader ([`WgslSource`]): with no arguments for
/// plain drapes, or with `($extra_varyings, $vertex_extra, [$defs...], $shade)`
/// to inject extra varyings, vertex computations (`pos`, `tile_pos`, `out`),
/// fragment helper sections, and shading that defines `var shaded: vec4<f32>`.
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_wgsl_surface {
    () => {
        $crate::terrain_wgsl_surface!(
            "",
            "",
            [],
            "    var shaded = textureSample(drape, drape_sampler, in.drape_pos);\n"
        )
    };
    ($extra_varyings:expr, $vertex_extra:expr, [$($def:expr),* $(,)?], $shade:expr) => {
        mln_gfx::shaders::source::WgslSource {
            vertex: &[
                mln_gfx::minify_wgsl!("#ifdef SHADOWS\n"),
                $crate::draw::shadow::wgsl::SHADOW_PROJECT,
                mln_gfx::minify_wgsl!("#endif\n"),
                $crate::shaders::terrain::wgsl::SURFACE_SLOPE,
                mln_gfx::minify_wgsl!(concat!(
                    r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    // Where in the drape texture, its north-west corner at 0 and its rows from
    // the north, as they are drawn.
    @location(0) drape_pos: vec2<f32>,
#ifdef SHADOWS
    @location(1) shadow_coord: vec4<f32>,
#endif
#ifdef LIGHTING
    @location(2) ndotl: f32,
#endif
",
                    $extra_varyings,
                    r"
};
"
                )),
                $crate::shaders::terrain::wgsl::SURFACE_VERTEX_HEAD,
                mln_gfx::minify_wgsl!($vertex_extra),
                $crate::shaders::terrain::wgsl::SURFACE_VERTEX_TAIL,
            ],
            fragment: &[
                $($def,)*
                mln_gfx::minify_wgsl!("#ifdef SHADOWS\n"),
                $crate::draw::shadow::wgsl::SHADOW_SAMPLE,
                mln_gfx::minify_wgsl!("#endif\n"),
                mln_gfx::minify_wgsl!(concat!(
                    r"
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) drape_pos: vec2<f32>,
#ifdef SHADOWS
    @location(1) shadow_coord: vec4<f32>,
#endif
#ifdef LIGHTING
    @location(2) ndotl: f32,
#endif
",
                    $extra_varyings,
                    r"
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
",
                    $shade
                )),
                $crate::shaders::terrain::wgsl::SURFACE_LIGHTING,
            ],
            prelude: &[$crate::shaders::terrain::wgsl::TERRAIN_PRELUDE],
        }
    };
}

/// The terrain's surface: a tile's grid, raised to the heights of the tile's
/// DEM with its skirts lowered and projected through the tile's entry of
/// `projectionVector`, in the colors of the tile's drape. A pole's vertices
/// stand at sea level.
pub(crate) const TERRAIN: WgslSource = terrain_wgsl_surface!();

/// The ground's depth: the surface's grid, raised and projected as
/// `TERRAIN` does, writing each pixel's eye distance, an `f32`'s bits,
/// least significant byte first, as the texel's channels.
pub(crate) const TERRAIN_DEPTH: WgslSource = WgslSource {
    vertex: &[mln_gfx::minify_wgsl!(
        r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    // The eye distance, which interpolates exactly across a triangle.
    @location(0) distance: f32,
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    let drawable = drawableVector[globalIndex.value];
    let projection = projectionVector[globalIndex.value];
    let pos = vec2<f32>(in.pos.xy);
    let skirt = f32(in.pos.z);
    let height = surface_height(pos, drawable.dem_coords);
    var out: VertexOutput;
    out.position = projectTileFor3D(pos, height - skirt * terrain.skirt_length, projection);
    out.distance = out.position.w;
    return out;
}
"
    )],
    fragment: &[mln_gfx::minify_wgsl!(
        r"
@fragment
fn main(@location(0) distance: f32) -> @location(0) vec4<f32> {
    let bits = bitcast<u32>(distance);
    let bytes = vec4<u32>(bits, bits >> 8u, bits >> 16u, bits >> 24u) & vec4<u32>(255u);
    return vec4<f32>(bytes) / 255.0;
}
"
    )],
    prelude: &[TERRAIN_PRELUDE],
};
