//! The WGSL of the terrain's programs, and the snippets of the ground that
//! other programs include.

use mln_gfx::shaders::source::WgslSource;

/// What the terrain variant of a program that hides behind the ground in
/// front of it reads of the ground's depth, within `#ifdef TERRAIN` of its
/// vertex stage: whether that ground hides a point (`ground_visibility`).
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_wgsl_ground_visibility {
    () => {
        r"
#ifdef TERRAIN
// 1 where a point `w` from the eye, at `ndc`, is in front of the ground drawn
// there, fading to 0 behind it over a short ramp of its NDC depth, which
// `depth_factor` scales; 1 where no ground is drawn there or `ndc` is outside
// the view.
fn ground_depth_opacity(ndc: vec2<f32>, w: f32, depth_factor: f32) -> f32 {
    if (any(abs(ndc) > vec2<f32>(1.0))) {
        return 1.0;
    }
    let size = vec2<i32>(textureDimensions(ground_depth));
    // The texels' rows run from the top.
    let pos = (vec2<f32>(ndc.x, -ndc.y) * 0.5 + 0.5) * vec2<f32>(size);
    let texel = clamp(vec2<i32>(floor(pos)), vec2<i32>(0), size - 1);
    let bytes = vec4<u32>(round(textureLoad(ground_depth, texel, 0) * 255.0));
    let ground = bitcast<f32>(bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u));
    if (!(ground > 0.0)) {
        return 1.0;
    }
    let d = depth_factor * (1.0 / w - 1.0 / ground) + 0.0001;
    return 1.0 - clamp(-500.0 * d, 0.0, 1.0);
}

// The visibility of the point at `clip`: 1 where the ground drawn in front
// doesn't hide it, 0 where it does, averaged with the point 0.01 NDC above it
// where it is partly hidden. The ramp's scale is `2n` of a near plane `n` a
// fiftieth of the view's height, in pixels, a `GlobalPaintParamsUBO`'s
// `world_size.y / pixel_ratio`.
fn ground_visibility(clip: vec4<f32>, view_height: f32) -> f32 {
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let ndc = clip.xy / clip.w;
    let depth_factor = view_height / 25.0;
    let visibility = ground_depth_opacity(ndc, clip.w, depth_factor);
    if (visibility > 0.95) {
        return 1.0;
    }
    return (visibility + ground_depth_opacity(ndc + vec2<f32>(0.0, 0.01), clip.w, depth_factor)) / 2.0;
}
#endif
"
    };
}
pub(crate) use crate::terrain_wgsl_ground_height as ground_height;

/// The height rule of `crate::tile::dem`, over the DEM tile a draw reads: its
/// RGBA8 texels behind a two-texel border, decoded by a `TerrainSurfaceUBO`.
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_wgsl_ground_height {
    () => {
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
"
    };
}

/// Builds a WGSL terrain surface shader ([`WgslSource`]): with no arguments for
/// plain drapes, or with `($defs, $shade)` to inject custom fragment-stage
/// helpers and shading (`color`, `in.tile_pos`, `in.cap` -> `shaded`).
#[doc(hidden)]
#[macro_export]
macro_rules! terrain_wgsl_surface {
    () => {
        $crate::terrain_wgsl_surface!("", "")
    };
    ($defs:expr, $shade:expr) => {
        mln_gfx::shaders::source::WgslSource {
            vertex: Some(concat!(
                $crate::shadow_wgsl_project!(),
                r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    // Where in the drape texture, its north-west corner at 0 and its rows from
    // the north, as they are drawn.
    @location(0) drape_pos: vec2<f32>,
    // How far along the view, in pixels: the clip w.
    @location(1) view_depth: f32,
    // The position within the tile itself, 0 to 1 from its top left
    // corner, for custom surface shading.
    @location(2) tile_pos: vec2<f32>,
    // Past 0 on a cap to a pole, whose vertex at the pole has 1.
    @location(3) cap: f32,
#ifdef SHADOWS
    @location(4) shadow_coord: vec3<f32>,
#endif
};

@vertex
fn main(in: VertexInput) -> VertexOutput {
    let drawable = drawableVector[globalIndex.value];
    let projection = projectionVector[globalIndex.value];
    let pos = vec2<f32>(in.pos.xy);
    let skirt = f32(in.pos.z);
    let height = surface_height(pos, drawable.dem_coords);
    let elev = height - skirt * terrain.skirt_length;
    let tile_pos = clamp(pos / 8192.0, vec2<f32>(0.0), vec2<f32>(1.0));
    var out: VertexOutput;
    out.position = projectTileFor3D(pos, elev, projection);
    out.drape_pos = tile_pos * drawable.drape_coords.x + drawable.drape_coords.yz;
    out.view_depth = out.position.w;
    out.tile_pos = tile_pos;
    out.cap = select(0.0, 1.0, pos.y < GLOBE_POLE_NORTH_Y || pos.y > GLOBE_POLE_SOUTH_Y);
#ifdef SHADOWS
    out.shadow_coord = shadow_coord_3d(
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
#endif
    return out;
}
"
            )),
            fragment: Some(concat!(
                $defs,
                $crate::shadow_wgsl_sample!(),
                r"
struct FragmentInput {
    @location(0) drape_pos: vec2<f32>,
    @location(1) view_depth: f32,
    @location(2) tile_pos: vec2<f32>,
    @location(3) cap: f32,
#ifdef SHADOWS
    @location(4) shadow_coord: vec3<f32>,
#endif
};

@fragment
fn main(in: FragmentInput) -> @location(0) vec4<f32> {
    let color = textureSample(drape, drape_sampler, in.drape_pos);
    var shaded = color;
",
                $shade,
                r"
#ifdef SHADOWS
    let occluded = shadow_occluded(in.shadow_coord, terrain.shadow_params.y);
    let shadow_factor = 1.0 - terrain.shadow_params.x * occluded;
    shaded = vec4<f32>(shaded.rgb * shadow_factor, shaded.a);
#endif
    return fogged(shaded, in.view_depth);
}
"
            )),
            prelude: Some($crate::shaders::terrain::wgsl::TERRAIN_PRELUDE),
        }
    };
}

/// The terrain's surface: a tile's grid, raised to the heights of the tile's
/// DEM with its skirts lowered and projected through the tile's entry of
/// `projectionVector`, in the colors of the tile's drape. A pole's vertices
/// stand at sea level. The fog of `terrain` covers it.
pub(crate) const TERRAIN: WgslSource = terrain_wgsl_surface!();

/// The ground's depth: the surface's grid, raised and projected as
/// `TERRAIN` does, writing each pixel's eye distance, an `f32`'s bits,
/// least significant byte first, as the texel's channels.
pub(crate) const TERRAIN_DEPTH: WgslSource = WgslSource {
    vertex: Some(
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
",
    ),
    fragment: Some(
        r"
@fragment
fn main(@location(0) distance: f32) -> @location(0) vec4<f32> {
    let bits = bitcast<u32>(distance);
    let bytes = vec4<u32>(bits, bits >> 8u, bits >> 16u, bits >> 24u) & vec4<u32>(255u);
    return vec4<f32>(bytes) / 255.0;
}
",
    ),
    prelude: Some(TERRAIN_PRELUDE),
};

/// The surface's and the probe's prelude: the terrain's uniform block, the
/// height rule, the height of the surface's vertices, and the fog.
pub const TERRAIN_PRELUDE: &str = concat!(
    ground_height!(),
    r"
// How the terrain's DEM decodes, its exaggeration and its skirts' length,
// then the fog over the surface.

// `color`, premultiplied, of the surface `view_depth` pixels along the view,
// covered by `terrain`'s fog: mixed in linear components toward the fog's color
// by the square of how far past the ground blend the fog's depth is. The fog's
// alpha weighs its color; the coverage stays.
fn fogged(color: vec4<f32>, view_depth: f32) -> vec4<f32> {
    let near = terrain.depth_range.x;
    let far = terrain.depth_range.y;
    let depth = min(far / (far - near) * (1.0 - near / view_depth), 1.0);
    if (terrain.ground_blend >= 1.0 || depth <= terrain.ground_blend || color.a == 0.0) {
        return color;
    }
    let horizon = smoothstep(0.0, 1.0, (depth - terrain.horizon_blend) / max(1.0 - terrain.horizon_blend, 1e-6));
    let tint = mix(terrain.fog_color, terrain.horizon_color, horizon);
    let along = (depth - terrain.ground_blend) / (1.0 - terrain.ground_blend);
    let strength = along * along;
    let gamma = vec3<f32>(2.2);
    let surface = pow(color.rgb / color.a, gamma);
    let mixed = surface * (1.0 - strength * tint.a) + tint.rgb * strength;
    return vec4<f32>(pow(mixed, 1.0 / gamma) * color.a, color.a);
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
