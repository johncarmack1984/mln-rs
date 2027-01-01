//! The pattern snippets that the background, fill and fill extrusion
//! programs share, in each language, and the tile corner they place a
//! pattern from.

use mln_engine::camera::zoom_scale;
use mln_engine::tile::UnwrappedTileID;
use mln_style::constants::TILE_SIZE_D;

/// The upper and lower 16 bits of where `tile_id`'s corner is in pixels at
/// `int_zoom`, the integer zoom patterns are laid out at, from the west
/// edge of world copy 0 and the top of the map, as `get_pattern_pos` takes
/// them. Each half is an integer that an `f32` holds exactly.
pub(crate) fn pattern_pixel_coord(tile_id: &UnwrappedTileID, int_zoom: u8) -> ([f32; 2], [f32; 2]) {
    let canonical = tile_id.canonical;
    let tile_size = (TILE_SIZE_D * zoom_scale(f64::from(int_zoom) - f64::from(canonical.z))).floor();
    let column = f64::from(canonical.x) + f64::from(tile_id.wrap) * zoom_scale(f64::from(canonical.z));
    let pixel = [tile_size * column, tile_size * f64::from(canonical.y)].map(|pixel| pixel as i64);
    (pixel.map(|pixel| (pixel >> 16) as f32), pixel.map(|pixel| (pixel & 0xFFFF) as f32))
}

/// The WGSL snippets.
pub(crate) mod wgsl {
    /// `get_pattern_pos`, the position in a pattern of a point in a tile, for
    /// the programs that draw a pattern.
    macro_rules! pattern_pos {
        () => {
            r"
// Get pattern position for texture atlas lookups
fn get_pattern_pos(pixel_coord_upper: vec2<f32>, pixel_coord_lower: vec2<f32>,
                   pattern_size: vec2<f32>, tile_units_to_pixels: f32, pos: vec2<f32>) -> vec2<f32> {
    let offset_a = gl_mod(pixel_coord_upper, pattern_size) * 256.0;
    let offset_b = gl_mod(offset_a, pattern_size) * 256.0 + pixel_coord_lower;
    let offset = gl_mod(offset_b, pattern_size);
    return (tile_units_to_pixels * pos + offset) / pattern_size;
}
"
        };
    }
    pub(crate) use pattern_pos;
}

/// The MSL snippets.
#[rustfmt::skip]
pub(crate) mod msl {
/// `get_pattern_pos`, the position in a pattern of a point in a tile, for
/// the programs that draw a pattern.
macro_rules! pattern_pos {
    () => {
        r"
// Unpack pattern position
inline float2 get_pattern_pos(const float2 pixel_coord_upper, const float2 pixel_coord_lower,
                     const float2 pattern_size, const float tile_units_to_pixels, const float2 pos) {
    const float2 offset = glMod(glMod(glMod(pixel_coord_upper, pattern_size) * 256.0, pattern_size) * 256.0 + pixel_coord_lower, pattern_size);
    return (tile_units_to_pixels * pos + offset) / pattern_size;
}
"
    };
}
pub(crate) use pattern_pos;
}

/// The GLSL (for Vulkan, OpenGL, and OpenGL ES) snippets.
#[rustfmt::skip]
pub(crate) mod glsl {
/// `get_pattern_pos`, the position in a pattern of a point in a tile, for
/// the programs that draw a pattern.
macro_rules! pattern_pos {
    () => {
        r"
// The offset depends on how many pixels are between the world origin and the edge of the tile:
// vec2 offset = mod(pixel_coord, size)
//
// At high zoom levels there are a ton of pixels between the world origin and the edge of the tile.
// The glsl spec only guarantees 16 bits of precision for highp floats. We need more than that.
//
// The pixel_coord is passed in as two 16 bit values:
// pixel_coord_upper = floor(pixel_coord / 2^16)
// pixel_coord_lower = mod(pixel_coord, 2^16)
//
// The offset is calculated in a series of steps that should preserve this precision:
vec2 get_pattern_pos(const vec2 pixel_coord_upper, const vec2 pixel_coord_lower,
                     const vec2 pattern_size, const float tile_units_to_pixels, const vec2 pos) {
    vec2 offset = mod(mod(mod(pixel_coord_upper, pattern_size) * 256.0, pattern_size) * 256.0 + pixel_coord_lower, pattern_size);
    return (tile_units_to_pixels * pos + offset) / pattern_size;
}
"
    };
}
pub(crate) use pattern_pos;
}

/// Reduce the two 16-bit halves separately to retain precision at high zoom.
pub(crate) const HLSL_PATTERN_POS: &str = mln_gfx::minify_hlsl!(
    r"
float2 get_pattern_pos(const float2 pixel_coord_upper, const float2 pixel_coord_lower,
                     const float2 pattern_size, const float tile_units_to_pixels, const float2 pos) {
    float2 offset = modulo(modulo(modulo(pixel_coord_upper, pattern_size) * 256.0, pattern_size) * 256.0 + pixel_coord_lower, pattern_size);
    return (tile_units_to_pixels * pos + offset) / pattern_size;
}
"
);

#[cfg(test)]
mod tests {
    use mln_style::tile_id::CanonicalTileID;

    use super::*;

    /// A tile's corner is exact past what an `i32` holds, at the zooms the
    /// map reaches and in world copies away from the first, so that
    /// neighboring tiles' patterns meet.
    #[test]
    fn a_tiles_pattern_corner_is_exact_at_every_zoom_and_world_copy() {
        let column = 1 << 22;
        for ((wrap, z, x, y), int_zoom, corner) in [
            ((0, 2, 1, 3), 2, [512, 1536]),
            ((0, 2, 1, 3), 3, [1024, 3072]),
            ((-1, 2, 0, 0), 2, [-2048, 0]),
            ((0, 23, column, column + 1), 23, [1 << 31, (1 << 31) + 512]),
            ((0, 23, column + 1, 0), 23, [(1 << 31) + 512, 0]),
            ((1, 22, 0, 0), 22, [1 << 31, 0]),
            ((0, 25, (1 << 25) - 1, (1 << 25) - 1), 25, [(1 << 34) - 512, (1 << 34) - 512]),
        ] {
            let tile_id = UnwrappedTileID::with_wrap(wrap, CanonicalTileID::new(z, x, y));
            let (upper, lower) = pattern_pixel_coord(&tile_id, int_zoom);
            let pixel = [0, 1].map(|axis| upper[axis] as i64 * 65_536 + lower[axis] as i64);
            assert_eq!(pixel, corner, "{tile_id:?} at zoom {int_zoom}");
        }
    }
}
