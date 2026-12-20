//! The style specification's layer types: their render halves, whose style
//! halves are `mln_style::layers`', through the engine's layer contract
//! (`mln_engine::layer`). Each type's module holds its render layer, its
//! programs, their blocks and shaders, and its layout, bucket and meshes;
//! symbol's holds its participant in placement too, through the engine's
//! placement contract (`mln_engine::placement`).

#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-line", feature = "layer-symbol"))]
mod atlas_binding;
#[cfg(feature = "layer-background")]
pub mod background;
#[cfg(feature = "layer-circle")]
pub mod circle;
#[cfg(any(feature = "layer-heatmap", feature = "layer-symbol"))]
mod clip_lines;
#[cfg(any(feature = "layer-color-relief", feature = "layer-heatmap", feature = "layer-line"))]
mod color_ramp;
#[cfg(feature = "layer-color-relief")]
pub mod color_relief;
#[cfg(feature = "layer-fill")]
pub mod fill;
#[cfg(feature = "layer-fill-extrusion")]
pub mod fill_extrusion;
#[cfg(feature = "layer-heatmap")]
pub mod heatmap;
#[cfg(feature = "layer-hillshade")]
pub mod hillshade;
#[cfg(feature = "layer-line")]
pub mod line;
#[cfg(any(feature = "layer-background", feature = "layer-fill", feature = "layer-fill-extrusion"))]
mod pattern;
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-line"))]
mod pattern_layout;
#[cfg(any(feature = "layer-circle", feature = "layer-heatmap"))]
mod point_grid;
#[cfg(any(
    feature = "layer-background",
    feature = "layer-color-relief",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-heatmap",
    feature = "layer-hillshade",
    feature = "layer-raster"
))]
mod quads;
#[cfg(feature = "layer-raster")]
pub mod raster;
#[cfg(any(
    feature = "layer-circle",
    feature = "layer-color-relief",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-heatmap",
    feature = "layer-hillshade",
    feature = "layer-line",
    feature = "layer-raster",
    feature = "layer-symbol"
))]
mod segments;
#[cfg(any(
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-heatmap",
    feature = "layer-line"
))]
mod subdivision;
#[cfg(feature = "layer-symbol")]
pub mod symbol;
#[cfg(any(
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-heatmap",
    feature = "layer-line"
))]
mod tessellator;

#[cfg(any(
    feature = "layer-circle",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-line",
    feature = "layer-symbol"
))]
use std::cmp::Ordering;
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion"))]
use std::f64::consts::PI;

#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion"))]
use glam::DVec2;
use mln_engine::RegistryBuilder;
#[cfg(any(feature = "layer-color-relief", feature = "layer-raster"))]
use mln_engine::draw::{Depth, Draw, SubLayer};
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion"))]
use mln_engine::geo::constants::{EARTH_RADIUS_M, M2PI};
#[cfg(any(feature = "layer-fill", feature = "layer-line", test))]
use mln_engine::tile::UnwrappedTileID;
#[cfg(any(feature = "layer-fill", feature = "layer-line"))]
use mln_gfx::gpu::Caps;
#[cfg(any(feature = "layer-fill", feature = "layer-line"))]
use mln_gfx::projection_variant::ProjectionVariant;
#[cfg(any(feature = "layer-color-relief", feature = "layer-raster"))]
use mln_gfx::{ColorMode, DepthMaskType};
#[cfg(any(feature = "layer-color-relief", feature = "layer-raster"))]
use mln_style::bitmap::PremultipliedImage;
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion"))]
use mln_style::constants::EXTENT;
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion"))]
use mln_style::crs::WorldMapping;
use mln_style::expression::functions::RegisterError;
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion"))]
use mln_style::geometry::Point;
#[cfg(any(
    feature = "layer-circle",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-line",
    feature = "layer-symbol"
))]
use mln_style::sort;
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion"))]
use mln_style::tile_id::CanonicalTileID;
#[cfg(any(feature = "layer-fill", feature = "layer-line", test))]
use smallvec::SmallVec;

/// Adds the enabled built-in layer types, each as its module's `register`
/// does. Fails for a name that an earlier call took.
#[cfg_attr(
    not(any(
        feature = "layer-background",
        feature = "layer-circle",
        feature = "layer-color-relief",
        feature = "layer-fill",
        feature = "layer-fill-extrusion",
        feature = "layer-heatmap",
        feature = "layer-hillshade",
        feature = "layer-line",
        feature = "layer-raster",
        feature = "layer-symbol"
    )),
    expect(clippy::unnecessary_wraps, reason = "registering any built-in layer type can return RegisterError")
)]
pub fn register_layer_types(builder: &mut RegistryBuilder) -> Result<(), RegisterError> {
    let _ = builder;
    #[cfg(feature = "layer-fill")]
    fill::register(builder)?;
    #[cfg(feature = "layer-line")]
    line::register(builder)?;
    #[cfg(feature = "layer-circle")]
    circle::register(builder)?;
    #[cfg(feature = "layer-raster")]
    raster::register(builder)?;
    #[cfg(feature = "layer-background")]
    background::register(builder)?;
    #[cfg(feature = "layer-hillshade")]
    hillshade::register(builder)?;
    #[cfg(feature = "layer-color-relief")]
    color_relief::register(builder)?;
    #[cfg(feature = "layer-fill-extrusion")]
    fill_extrusion::register(builder)?;
    #[cfg(feature = "layer-heatmap")]
    heatmap::register(builder)?;
    #[cfg(feature = "layer-symbol")]
    symbol::register(builder)?;
    Ok(())
}

/// Orders features by their sort keys, as a layer's `*-sort-key` asks: a
/// later feature goes before earlier ones with an equal key, and features
/// with a NaN key go first.
#[cfg(any(
    feature = "layer-circle",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-line",
    feature = "layer-symbol"
))]
fn sort_by_sort_key<T>(features: &mut [T], sort_key: impl Fn(&T) -> f32) {
    features.reverse();
    // Stable, so the reversal orders the features with equal keys.
    sort::sort_by(features, |a, b| compare_sort_keys(sort_key(a), sort_key(b)));
}

/// The order of two sort keys that [`sort_by_sort_key`] sorts by: NaN
/// first, and zeros of either sign equal.
#[cfg(any(
    feature = "layer-circle",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-line",
    feature = "layer-symbol"
))]
fn compare_sort_keys(a: f32, b: f32) -> Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| b.is_nan().cmp(&a.is_nan()))
}

/// Whether every texel of `image` is opaque, so that a draw of it at full
/// opacity covers what is under it.
#[cfg(any(feature = "layer-color-relief", feature = "layer-raster"))]
fn opaque_image(image: &PremultipliedImage) -> bool {
    !image.data.is_empty() && image.data.as_chunks::<4>().0.iter().all(|texel| texel[3] == u8::MAX)
}

/// How a draw of a 2D layer that is `opaque` blends and draws: an opaque
/// one draws unblended, which its alpha of 1 makes the same as blending it,
/// and writes the layer's depth, in the opaque pass where its layer draws
/// there; another blends, in the translucent pass.
#[cfg(any(feature = "layer-color-relief", feature = "layer-raster"))]
fn opaque_2d(opaque: bool, order: i64) -> (ColorMode, Draw) {
    let (color_mode, mask) = if opaque {
        (ColorMode::unblended(), DepthMaskType::ReadWrite)
    } else {
        (ColorMode::alpha_blended(), DepthMaskType::ReadOnly)
    };
    let draw = Draw { order, opaque, depth: Depth::Layer { sub_layer: SubLayer::L0, mask }, ..Draw::DEFAULT };
    (color_mode, draw)
}

/// Whether flat draws in `projection` on a device of `caps` clip their
/// tiles in their fragment shader (`TILE_CLIP`) by default, rather than to
/// the tiles' stencil masks.
#[cfg(any(feature = "layer-fill", feature = "layer-line"))]
pub(crate) fn shader_tile_clip(caps: &Caps, projection: ProjectionVariant) -> bool {
    caps.shader_tile_clip && !projection.is_globe()
}

/// The defines of the fill and line programs: `TILE_CLIP` clips a draw to its
/// tile in the fragment shader rather than against a stencil mask
/// ([`Caps::shader_tile_clip`](mln_gfx::gpu::Caps::shader_tile_clip)).
#[cfg(any(feature = "layer-fill", feature = "layer-line"))]
pub(crate) const TILE_CLIP_DEFINES: &[&str] = &["TILE_CLIP"];

/// Whether `tiles` are pairwise disjoint in tile space (no duplicates and no
/// ancestor/descendant pair within the same world copy). Flat 2D fill and line
/// layers on backends with [`Caps::shader_tile_clip`](mln_gfx::gpu::Caps::shader_tile_clip)
/// clip disjoint tiles in their shader rather than drawing per-tile stencil masks.
#[cfg(any(feature = "layer-fill", feature = "layer-line", test))]
pub(crate) fn tiles_are_disjoint(tiles: impl IntoIterator<Item = UnwrappedTileID>) -> bool {
    let mut list: SmallVec<[UnwrappedTileID; 64]> = tiles.into_iter().collect();
    if list.len() <= 1 {
        return true;
    }
    let min_z = list.iter().map(|tile| tile.canonical.z).min().unwrap_or(0);
    list.sort_unstable();
    if list.windows(2).any(|pair| pair[0] == pair[1]) {
        return false;
    }
    for &tile in &list {
        let mut z = tile.canonical.z;
        while z > min_z {
            z -= 1;
            let ancestor = UnwrappedTileID::with_wrap(tile.wrap, tile.canonical.scaled_to(z));
            if list.binary_search(&ancestor).is_ok() {
                return false;
            }
        }
    }
    true
}

/// Whether the segment `(a, b)` lies along or beyond one edge of the tile
/// buffer, so it is a tile-cut boundary rather than a real feature edge.
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion"))]
#[must_use]
pub(crate) fn is_boundary_edge(a: Point<i16>, b: Point<i16>) -> bool {
    let outside = |v: i16| v < 0 || i32::from(v) > EXTENT;
    (a.x == b.x && outside(a.x)) || (a.y == b.y && outside(a.y))
}

#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion"))]
pub(crate) fn mercator_tile_units_per_meter(tile: &CanonicalTileID) -> f64 {
    let tiles = 2f64.powi(i32::from(tile.z));
    let latitude = (PI * (1.0 - 2.0 * (f64::from(tile.y) + 0.5) / tiles)).sinh().atan();
    f64::from(EXTENT) * tiles / (latitude.cos() * M2PI * EARTH_RADIUS_M)
}

/// The tile units in a meter on the ground at the center of `tile` in
/// `world`'s projection, or on a Mercator map where the projection gives no
/// frame there.
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion"))]
pub(crate) fn tile_units_per_ground_meter(world: &WorldMapping, tile: &CanonicalTileID) -> f64 {
    let center = f64::from(EXTENT) / 2.0;
    world.tile_ground_frame(tile, [center, center]).map_or_else(
        || mercator_tile_units_per_meter(tile),
        |frame| (DVec2::from_array(frame.east).length() * DVec2::from_array(frame.north).length()).sqrt(),
    )
}

#[cfg(all(
    test,
    any(
        feature = "layer-fill",
        feature = "layer-fill-extrusion",
        feature = "layer-heatmap",
        feature = "layer-line",
        feature = "layer-symbol"
    )
))]
mod test_support;

#[cfg(test)]
mod tests {
    #[cfg(not(any(feature = "layer-fill", feature = "layer-fill-extrusion")))]
    use mln_style::tile_id::CanonicalTileID;

    use super::*;

    fn tile(wrap: i16, z: u8, x: u32, y: u32) -> UnwrappedTileID {
        UnwrappedTileID::with_wrap(wrap, CanonicalTileID::new(z, x, y))
    }

    #[test]
    fn tiles_are_disjoint_handles_uniform_mixed_wrap_and_overlap_cases() {
        assert!(tiles_are_disjoint([]));
        assert!(tiles_are_disjoint([tile(0, 14, 10, 20)]));
        assert!(tiles_are_disjoint([tile(0, 14, 10, 20), tile(0, 14, 11, 20), tile(0, 14, 10, 21)]));
        assert!(!tiles_are_disjoint([tile(0, 14, 10, 20), tile(0, 14, 10, 20)]));
        assert!(tiles_are_disjoint([tile(0, 0, 0, 0), tile(1, 0, 0, 0)]));
        assert!(tiles_are_disjoint([tile(0, 13, 5, 10), tile(0, 14, 12, 20), tile(0, 14, 13, 20)]));
        // A tile overlaps its descendants, but not those in another world copy.
        assert!(!tiles_are_disjoint([tile(0, 13, 5, 10), tile(0, 14, 10, 20)]));
        assert!(!tiles_are_disjoint([tile(0, 12, 2, 5), tile(0, 14, 11, 23)]));
        assert!(tiles_are_disjoint([tile(0, 13, 5, 10), tile(1, 14, 10, 20)]));
    }
}
