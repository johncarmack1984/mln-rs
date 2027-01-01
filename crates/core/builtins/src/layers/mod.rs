//! The style specification's layer types: their render halves, whose style
//! halves are `mln_style::layers`', through the engine's layer contract
//! (`mln_engine::layer`). Each type's module holds its render layer, its
//! programs, their blocks and shaders, and its layout, bucket and meshes;
//! symbol's holds its participant in placement too, through the engine's
//! placement contract (`mln_engine::placement`).

// Shared layer helpers live in this module and its internal submodules; when a
// build enables only a subset of `layer-*` features, some helpers go unused
// here while full `layers` builds still enforce `dead_code`.
#![cfg_attr(
    not(feature = "layers"),
    allow(dead_code, reason = "shared layer helpers may be unused when only a subset of layer-* features is enabled")
)]

mod atlas_binding;
#[cfg(feature = "layer-background")]
pub mod background;
#[cfg(feature = "layer-circle")]
pub mod circle;
mod clip_lines;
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
mod pattern_layout;
mod point_grid;
mod quads;
#[cfg(feature = "layer-raster")]
pub mod raster;
mod rows;
mod segments;
mod subdivision;
#[cfg(feature = "layer-symbol")]
pub mod symbol;
mod tessellator;
#[cfg(any(feature = "layer-fill-extrusion", feature = "layer-line"))]
mod tile_coverage;

use std::cmp::Ordering;
use std::f64::consts::PI;
#[cfg(any(feature = "layer-fill-extrusion", feature = "layer-symbol"))]
use std::sync::Arc;

use glam::DVec2;
use mln_engine::RegistryBuilder;
use mln_engine::draw::{Depth, Draw, LayerFrame, SubLayer};
use mln_engine::geo::constants::{EARTH_RADIUS_M, M2PI};
use mln_gfx::gpu::Caps;
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::{ColorMode, DepthMaskType};
use mln_style::bitmap::PremultipliedImage;
use mln_style::constants::EXTENT;
use mln_style::crs::WorldMapping;
use mln_style::expression::functions::RegisterError;
use mln_style::geometry::Point;
use mln_style::interpolate::NO_NUMBER;
#[cfg(any(feature = "layer-fill-extrusion", feature = "layer-symbol"))]
use mln_style::property::{EvalProp, PropValue, ScalarType};
use mln_style::property::{TransitioningProp, TransitioningProperties};
use mln_style::sort;
use mln_style::tile_id::CanonicalTileID;

/// An explicit per-layer `*-lighting-mix` override, or `None` when unset
/// ([`NO_NUMBER`]) so a draped layer inherits `light.ground-lighting-mix`.
pub(crate) fn draped_lighting_mix(raw: f32) -> Option<f32> {
    (raw > NO_NUMBER).then_some(raw)
}

/// The resolved lighting mix for a draped layer's fragment shader: `0` when
/// deferring lighting to the terrain surface (which uses DEM
/// normals instead), otherwise the layer's override or `light.ground-lighting-mix`.
pub(crate) fn layer_lighting_mix(frame: &LayerFrame<'_>, raw: f32) -> f32 {
    if frame.defers_ground_lighting() { 0.0 } else { frame.light.resolved_ground_lighting_mix(raw) }
}

/// Whether the style leaves the paint property at `slot` undefined.
pub(crate) fn is_undefined(transitioning: &TransitioningProperties, slot: usize) -> bool {
    transitioning.get(slot).is_none_or(TransitioningProp::is_undefined)
}

/// Whether the cross-faded paint property at `slot` is set, or in transition.
pub(crate) fn may_crossfade(transitioning: &TransitioningProperties, slot: usize) -> bool {
    transitioning.get(slot).is_some_and(|property| !property.is_undefined() || property.has_transition())
}

/// The style's `value` to evaluate for each feature, at any zoom: its
/// constant or its expression, which stays one even if it is the same for
/// every feature, or `default` where it is undefined or gives no value.
#[cfg(any(feature = "layer-fill-extrusion", feature = "layer-symbol"))]
pub(crate) fn per_feature<T: ScalarType>(value: &PropValue, default: T) -> EvalProp {
    match value {
        PropValue::Constant(constant) => EvalProp::Constant(constant.clone()),
        PropValue::Expression(expression) => {
            EvalProp::PerFeature { expression: Arc::clone(expression), default: default.into_scalar() }
        }
        PropValue::Undefined | PropValue::Map(_) | PropValue::ColorRamp(_) => EvalProp::constant(default),
    }
}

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
fn sort_by_sort_key<T>(features: &mut [T], sort_key: impl Fn(&T) -> f32) {
    features.reverse();
    // Stable, so the reversal orders the features with equal keys.
    sort::sort_by(features, |a, b| compare_sort_keys(sort_key(a), sort_key(b)));
}

/// The order of two sort keys that [`sort_by_sort_key`] sorts by: NaN
/// first, and zeros of either sign equal.
fn compare_sort_keys(a: f32, b: f32) -> Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| b.is_nan().cmp(&a.is_nan()))
}

/// Whether every texel of `image` is opaque, so that a draw of it at full
/// opacity covers what is under it.
fn opaque_image(image: &PremultipliedImage) -> bool {
    !image.data.is_empty() && image.data.as_chunks::<4>().0.iter().all(|texel| texel[3] == u8::MAX)
}

/// How a draw of a 2D layer that is `opaque` blends and draws: an opaque
/// one draws unblended, which its alpha of 1 makes the same as blending it,
/// and writes the layer's depth, in the opaque pass where its layer draws
/// there; another blends, in the translucent pass.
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
pub(crate) fn shader_tile_clip(caps: &Caps, projection: ProjectionVariant) -> bool {
    caps.shader_tile_clip() && !projection.is_globe()
}

/// Whether the segment `(a, b)` lies along or beyond one edge of the tile
/// buffer, so it is a tile-cut boundary rather than a real feature edge.
#[must_use]
pub(crate) fn is_boundary_edge(a: Point<i16>, b: Point<i16>) -> bool {
    let outside = |v: i16| v < 0 || i32::from(v) > EXTENT;
    (a.x == b.x && outside(a.x)) || (a.y == b.y && outside(a.y))
}

pub(crate) fn mercator_tile_units_per_meter(tile: &CanonicalTileID) -> f64 {
    let tiles = 2f64.powi(i32::from(tile.z));
    let latitude = (PI * (1.0 - 2.0 * (f64::from(tile.y) + 0.5) / tiles)).sinh().atan();
    f64::from(EXTENT) * tiles / (latitude.cos() * M2PI * EARTH_RADIUS_M)
}

/// The tile units in a meter on the ground at the center of `tile` in
/// `world`'s projection, or on a Mercator map where the projection gives no
/// frame there.
pub(crate) fn tile_units_per_ground_meter(world: &WorldMapping, tile: &CanonicalTileID) -> f64 {
    let center = f64::from(EXTENT) / 2.0;
    world.tile_ground_frame(tile, [center, center]).map_or_else(
        || mercator_tile_units_per_meter(tile),
        |frame| (DVec2::from_array(frame.east).length() * DVec2::from_array(frame.north).length()).sqrt(),
    )
}

#[cfg(test)]
mod test_support;
