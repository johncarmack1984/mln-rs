// A render layer is the renderer's side of a style layer: its type's layer
// (`Layer`), whose hooks see the frame's tiles and what they hold for
// the type (`TileInput`), and what the engine keeps of it around them
// (`Hosted`): its base, its values of its type, its value of each tile it
// draws and its draws. `RenderLayer` is what the engine does with a render
// layer of any type. The orchestrator owns the render layers, in the
// style's order.

use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use mln_gfx::Size;
use mln_gfx::gpu::{Gpu, ShaderKey};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::types::TextureChannelDataType;
use mln_style::color::Color;
use mln_style::expression::Dependency;
use mln_style::layer::{ErasedLayerStyle, LayerStyle, PaintSet, SourceKind, StyleLayerType};
use mln_style::tile_id::CanonicalTileID;
use mln_style::time::Instant;
use mln_style::types::{LayerBlendType, TranslateAnchorType, VisibilityType};
use mln_style::{PropertyEvaluationParameters, TransitionParameters};
use smallvec::SmallVec;

use crate::camera::View;
use crate::draw::context::Context;
use crate::draw::draws::{ClipLayerDepth, DrawOrder, Draws, Group, LayerFrame, LendAt, Lent};
use crate::draw::dynamic_texture_atlas::{DynamicTextureAtlas, PatternLease};
use crate::draw::resources::Resources;
use crate::draw::store::Texture;
use crate::draw::vertex_attribute::Uniforms;
use crate::geo::ScreenCoordinate;
use crate::image::image_store::{ImageDependencies, ImageStore, ImageType};
use crate::layer::bucket::ErasedBucket;
use crate::layer::dynamic::DynamicLayerType;
use crate::layer::layer_drawing::{ChangedBuckets, TileMap};
use crate::layer::layer_resource::{DrawResourceRef, HeldResources};
use crate::layer::layer_type::{ErasedEvaluatedLayer, EvaluatedLayer, entry};
use crate::layer::tile_input::input::Find;
use crate::layer::tile_input::{TileData, TileInput};
use crate::placement::{Overlap, Placement, Placements};
use crate::query::feature_index::{Hit, QueryRegion};
use crate::render::events::Repaint;
use crate::render::paint_parameters::{DrawFrameEpochs, PaintParameters};
use crate::render::pass::{Pass, Passes};
use crate::render::shared_targets::SharedTargets;
use crate::render::terrain::{SurfaceShading, TerrainElevation, TileGround};
use crate::render::tile::{FoundTile, FrameTile, RenderTile, TILE_BOUNDS, TileContent, TileFade, TileStamp, overlaps};
use crate::render::update_parameters::UpdateParameters;
use crate::shaders::programs;
use crate::source::render_source::{RenderSource, TileOrder};
use crate::tile::feature::Feature;
use crate::tile::{OverscaledTileID, UnwrappedTileID};
use crate::tile_store::tile_mask::TileMask;

/// A layer's bucket in a layout, which the layers of its layout group
/// share, with the layer's values it was laid out with, whichever the
/// layer's type.
#[derive(Clone, Copy)]
pub(crate) struct ErasedLayerBucket<'a> {
    pub(crate) bucket: &'a dyn ErasedBucket,
    /// The index of the bucket among the layout's buckets.
    pub(crate) bucket_index: usize,
    /// The values of the layer that the bucket was laid out with.
    pub(crate) layer: &'a dyn ErasedEvaluatedLayer,
}

/// A source's render tiles in a frame, with what each of them shows, and
/// the tiles that the frame's updates of the layers found
/// ([`LayerUpdateParameters::found`]), as the engine sees them.
#[derive(Clone, Copy)]
pub struct FrameSourceTiles<'a> {
    tiles: &'a [RenderTile],
    /// What each of `tiles` shows, at its index.
    contents: &'a [Option<TileContent<'a>>],
    found: &'a [FoundTile],
    /// Uncovered ideal regions overlapping a rendered ancestor, sorted by id.
    occluders: &'a [UnwrappedTileID],
}

/// Reuses an emptied `Vec`'s heap allocation for a type of identical layout
/// (such as `FrameTile<'static, L>` ↔ `FrameTile<'a, L>`) without `unsafe`,
/// via `std::vec::Vec`'s in-place `FromIterator` specialization.
pub(crate) fn recycle_empty<T, U>(mut vec: Vec<T>) -> Vec<U> {
    vec.clear();
    vec.into_iter().filter_map(|_| None).collect()
}

impl<'a> FrameSourceTiles<'a> {
    /// The render tiles `tiles`, which show `contents`, at their indexes,
    /// the tiles of them that the frame's layers found, and any uncovered
    /// ideal regions overlapping a rendered ancestor.
    #[must_use]
    pub(crate) fn new(
        tiles: &'a [RenderTile],
        contents: &'a [Option<TileContent<'a>>],
        found: &'a [FoundTile],
        occluders: &'a [UnwrappedTileID],
    ) -> Self {
        FrameSourceTiles { tiles, contents, found, occluders }
    }

    /// Uncovered ideal regions overlapping a rendered ancestor, sorted by id.
    #[must_use]
    pub(crate) fn occluders(self) -> &'a [UnwrappedTileID] {
        self.occluders
    }

    /// Uncovered ideal regions that overlap `tile`, each in the world copy
    /// that overlaps it.
    pub(crate) fn overlapping_occluders(
        self,
        tile: UnwrappedTileID,
        globe: bool,
    ) -> impl Iterator<Item = UnwrappedTileID> + 'a {
        self.occluders.iter().copied().flat_map(move |occ| {
            let wraps = if globe { tile.wrap - 1..=tile.wrap + 1 } else { occ.wrap..=occ.wrap };
            wraps
                .map(move |wrap| UnwrappedTileID::with_wrap(wrap, occ.canonical))
                .filter(move |copy| overlaps(copy, TILE_BOUNDS, &tile))
        })
    }

    /// What the tile at `index` shows.
    pub(crate) fn content(self, index: usize) -> Option<TileContent<'a>> {
        self.contents.get(index).copied().flatten()
    }

    /// The render tile at `index`.
    pub(crate) fn tile(self, index: usize) -> Option<&'a RenderTile> {
        self.tiles.get(index)
    }

    /// Fills `tiles` with the tiles at the indexes of `order`, in that order,
    /// as the layer `layer_id` of the type `L` sees them, each with what it
    /// shows the layer, found by the layer's id. `found` keeps where. Leaves
    /// `tiles` empty without pushing to `found` when no tile in `order` holds
    /// data or an active fade for the layer.
    fn find_into<L: Layer>(
        self,
        order: &[usize],
        layer_id: &str,
        found: &mut Vec<FoundTile>,
        tiles: &mut Vec<FrameTile<'a, L>>,
    ) {
        tiles.clear();
        let mut first_active = None;
        for (pos, &index) in order.iter().enumerate() {
            let Some(tile) = self.tiles.get(index) else { continue };
            let (frame_tile, view) = FrameTile::<L>::find(tile, self.content(index), layer_id);
            if view.is_some() || tile.fade.is_some() {
                first_active = Some((pos, index, frame_tile, view));
                break;
            }
        }
        let Some((first_pos, first_index, first_frame_tile, first_view)) = first_active else {
            return;
        };
        tiles.reserve(order.len());
        for &index in &order[..first_pos] {
            let Some(tile) = self.tiles.get(index) else { continue };
            tiles.push(FrameTile::<L>::empty(tile));
            found.push(FoundTile { tile: index, view: None });
        }
        tiles.push(first_frame_tile.with_fade(self.fade(first_frame_tile.tile, layer_id)));
        found.push(FoundTile { tile: first_index, view: first_view });
        for &index in &order[first_pos + 1..] {
            let Some(tile) = self.tiles.get(index) else { continue };
            let (frame_tile, view) = FrameTile::find(tile, self.content(index), layer_id);
            tiles.push(frame_tile.with_fade(self.fade(tile, layer_id)));
            found.push(FoundTile { tile: index, view });
        }
    }

    /// Finds the tiles of `order` for layer `layer_id` without materializing
    /// `FrameTile`s, pushing their [`FoundTile`] entries to `found` and
    /// returning the union of their layout passes. Returns `None` when no tile
    /// in `order` holds data or an active fade for the layer.
    fn find_found<L: Layer>(self, order: &[usize], layer_id: &str, found: &mut Vec<FoundTile>) -> Option<Passes> {
        let mut first_active = None;
        for (pos, &index) in order.iter().enumerate() {
            let Some(tile) = self.tiles.get(index) else { continue };
            let entry = self.content(index).and_then(|content| <L::Input as Find<L::Style>>::find(content, layer_id));
            if entry.is_some() || tile.fade.is_some() {
                first_active = Some((pos, index, entry));
                break;
            }
        }
        let (first_pos, first_index, first_entry) = first_active?;
        let mut passes = Passes::EMPTY;
        found.reserve(order.len());
        for &index in &order[..first_pos] {
            if self.tiles.get(index).is_some() {
                found.push(FoundTile { tile: index, view: None });
            }
        }
        if let Some((data, place)) = first_entry {
            passes |= <L::Input as Find<L::Style>>::passes(data);
            found.push(FoundTile { tile: first_index, view: Some(place) });
        } else {
            found.push(FoundTile { tile: first_index, view: None });
        }
        for &index in &order[first_pos + 1..] {
            if self.tiles.get(index).is_none() {
                continue;
            }
            if let Some((data, place)) =
                self.content(index).and_then(|content| <L::Input as Find<L::Style>>::find(content, layer_id))
            {
                passes |= <L::Input as Find<L::Style>>::passes(data);
                found.push(FoundTile { tile: index, view: Some(place) });
            } else {
                found.push(FoundTile { tile: index, view: None });
            }
        }
        Some(passes)
    }

    /// The found tiles at `found`, a range of them.
    pub(crate) fn found(self, found: Range<usize>) -> &'a [FoundTile] {
        self.found.get(found).unwrap_or_default()
    }

    /// Fills `tiles` with the tiles of `found`, as [`find_into`](Self::find_into)
    /// found them for the layer `layer_id` of the type `L` in the same frame.
    pub(crate) fn at_into<'f, L: Layer>(
        self,
        found: impl IntoIterator<Item = &'f FoundTile>,
        layer_id: &str,
        tiles: &mut Vec<FrameTile<'a, L>>,
    ) {
        tiles.clear();
        let iter = found.into_iter();
        tiles.reserve(iter.size_hint().0);
        for &FoundTile { tile, view } in iter {
            let render_tile = self.tiles.get(tile);
            debug_assert!(render_tile.is_some(), "a tile found past the frame's render tiles");
            let Some(render_tile) = render_tile else { continue };
            let mut frame_tile = FrameTile::at(render_tile, self.content(tile), layer_id, view);
            if render_tile.fade.is_some() {
                frame_tile = frame_tile.with_fade(self.fade(render_tile, layer_id));
            }
            tiles.push(frame_tile);
        }
    }

    /// How `tile` fades for the layer `layer_id` of the type `L`, with what
    /// its parent holds for the layer.
    fn fade<L: Layer>(self, tile: &RenderTile, layer_id: &str) -> Option<TileFade<'a, L>> {
        let fade = tile.fade?;
        let parent = fade.parent.and_then(|index| {
            let parent = self.tiles.get(index)?;
            let (parent_tile, _) = FrameTile::<L>::find(parent, self.content(index), layer_id);
            Some((parent.overscaled_tile_id(), parent_tile.data()?))
        });
        Some(TileFade::new(parent, fade.elapsed, fade.fade_in))
    }

    /// Fills `tiles` with the tiles of the found tiles at `found`, as
    /// [`at_into`](Self::at_into) gives them, that overlap `tile` (what they
    /// show covers part of it), each in the world copy that does: on Mercator
    /// their own, so those of `tile`'s copy; on the `globe`, which has no
    /// copies, whatever their copy, one by `tile`'s. A drape of `tile` draws
    /// each in that copy ([`FrameTile::draw_id`]).
    pub(crate) fn overlapping_into<L: Layer>(
        self,
        found: Range<usize>,
        layer_id: &str,
        tile: UnwrappedTileID,
        globe: bool,
        tiles: &mut Vec<FrameTile<'a, L>>,
    ) {
        tiles.clear();
        let found = self.found(found);
        for (&FoundTile { tile: index, view }, render_tile, wrap) in self.overlaps(found, tile, globe) {
            tiles.push(FrameTile::at(render_tile, self.content(index), layer_id, view).in_copy(wrap));
        }
    }

    /// What a layer draws of the tiles that
    /// [`overlapping`](Self::overlapping) gives, in its order, under the ids
    /// it draws them in, with each partial mask restricted to `tile`'s
    /// footprint so edits to distant sub-tiles do not invalidate a drape key.
    pub(crate) fn stamps(
        self,
        found: Range<usize>,
        tile: UnwrappedTileID,
        globe: bool,
    ) -> impl Iterator<Item = TileStamp> {
        let found = self.found(found);
        self.overlaps(found, tile, globe)
            .filter_map(move |(&FoundTile { tile: index, view }, render_tile, wrap)| {
                let restricted;
                let mask = if render_tile.mask.is_whole() || render_tile.fade.is_some() {
                    &render_tile.mask
                } else {
                    restricted = restrict_mask_to_drape(render_tile.id.canonical, &render_tile.mask, tile.canonical)?;
                    &restricted
                };
                let stamp = self.content(index).zip(view).and_then(|(content, place)| content.stamp(place, mask));
                Some(TileStamp {
                    tile: OverscaledTileID { wrap, ..render_tile.overscaled_tile_id() },
                    source_wrap: render_tile.id.wrap,
                    bucket: stamp.map(|(bucket, _)| bucket),
                    generations: stamp.map_or([0, 0], |(_, generations)| generations),
                    fading: render_tile.fade.is_some(),
                })
            })
            .chain(self.overlapping_occluders(tile, globe).map(|occ| TileStamp {
                tile: occ.overscale_to(occ.canonical.z),
                source_wrap: occ.wrap,
                bucket: None,
                generations: [0, 0],
                fading: false,
            }))
    }

    /// The tiles of `found` that overlap `tile`, with their render tiles and
    /// the world copies they overlap it in: on Mercator their own; on the
    /// `globe`, any of `tile`'s and the copies either side, which an image
    /// source's image that crosses the antimeridian reaches into.
    pub(crate) fn overlaps<'f>(
        self,
        found: &'f [FoundTile],
        tile: UnwrappedTileID,
        globe: bool,
    ) -> impl Iterator<Item = (&'f FoundTile, &'a RenderTile, i16)> {
        let found = found.iter().filter_map(move |found| Some((found, self.tiles.get(found.tile)?)));
        found.flat_map(move |(found, render_tile)| {
            let bounds = self.content(found.tile).map_or(TILE_BOUNDS, TileContent::bounds);
            let canonical = render_tile.id.canonical;
            let wraps = if globe { tile.wrap - 1..=tile.wrap + 1 } else { render_tile.id.wrap..=render_tile.id.wrap };
            wraps
                .filter(move |&wrap| overlaps(&UnwrappedTileID::with_wrap(wrap, canonical), bounds, &tile))
                .map(move |wrap| (found, render_tile, wrap))
        })
    }
}

/// Restricts `mask` (relative to `tile`) to `drape`'s footprint: returns
/// `None` when no unmasked part of `tile` overlaps `drape`, `Some(Whole)` when
/// an unmasked part covers all of `drape`, or `Some(Parts(..))` containing
/// only the parts intersecting `drape`.
fn restrict_mask_to_drape(tile: CanonicalTileID, mask: &TileMask, drape: CanonicalTileID) -> Option<TileMask> {
    match mask {
        TileMask::Whole => Some(TileMask::Whole),
        TileMask::Empty => None,
        TileMask::Parts(parts) => {
            let mut overlapping = SmallVec::<[CanonicalTileID; 4]>::new();
            for &part in parts {
                let Some(abs_z) = tile.z.checked_add(part.z) else {
                    continue;
                };
                if part.z >= 32 || abs_z > 31 {
                    continue;
                }
                let abs_x = (tile.x << part.z) + part.x;
                let abs_y = (tile.y << part.z) + part.y;
                let abs_part = CanonicalTileID::new(abs_z, abs_x, abs_y);
                if abs_z <= drape.z {
                    if drape.scaled_to(abs_z) == abs_part {
                        return Some(TileMask::Whole);
                    }
                } else if abs_part.is_child_of(&drape) {
                    overlapping.push(part);
                }
            }
            (!overlapping.is_empty()).then(|| TileMask::from_parts(overlapping))
        }
    }
}

/// What a layer reads in the frame's update, besides its tiles.
pub struct LayerUpdateParameters<'a> {
    /// The frame's camera.
    pub view: &'a View,
    /// The update the frame draws.
    pub update_parameters: &'a UpdateParameters,
    /// The layer's source, `None` for a layer without one or a source type
    /// the renderer has no render source for.
    pub(crate) source: Option<&'a RenderSource>,
    /// The underlying tile cache of the layer's source, when present.
    pub(crate) source_tiles: Option<&'a crate::tile_store::source_tiles::SourceTiles>,
    /// Whether layers should retain recently departed tiles in their offscreen
    /// cache (enabled only in continuous mode with the tile cache enabled).
    pub(crate) retain_offscreen: bool,
    /// What each of the source's render tiles shows, at its index.
    pub(crate) contents: &'a [Option<TileContent<'a>>],
    /// Uncovered ideal regions overlapping a rendered ancestor, sorted by id.
    pub(crate) occluders: &'a [UnwrappedTileID],
    /// The images of the style.
    pub images: &'a ImageStore,
    /// The shared texture atlas for packing layer-owned pattern images.
    pub(crate) atlas: &'a mut DynamicTextureAtlas,
    /// Per-layer-type placement participants holding the latest committed
    /// placement state for each world copy.
    pub(crate) placements: &'a Placements,
    /// The tiles of the frame's layers, as their updates find them, which
    /// the update adds the layer's to: those the encode draws.
    pub(crate) found: &'a mut Vec<FoundTile>,
}

/// Drops offscreen `TileMap` entries whose underlying tile has been evicted
/// from the source's tile cache.
pub(crate) fn prune_evicted_offscreen<T>(
    map: &mut TileMap<T>,
    parameters: &LayerUpdateParameters<'_>,
    eviction_epoch: &mut u64,
) {
    if !parameters.retain_offscreen || !map.has_offscreen() {
        return;
    }
    let Some(source_tiles) = parameters.source_tiles else {
        return;
    };
    let epoch = source_tiles.eviction_epoch();
    if epoch != *eviction_epoch {
        *eviction_epoch = epoch;
        map.retain_offscreen(|id| source_tiles.contains_tile(&id.data_id()));
    }
}

/// Shared read-only frame stores passed into layer draw updates.
#[derive(Clone, Copy)]
pub struct FrameStores<'a> {
    pub(crate) images: &'a ImageStore,
    pub(crate) atlas: &'a DynamicTextureAtlas,
    pub(crate) placements: &'a Placements,
}

impl<'a> LayerUpdateParameters<'a> {
    /// The source's tiles, and their indexes in `order`; `None` for a layer
    /// without a source.
    #[must_use]
    pub(crate) fn tiles(&self, order: TileOrder, casters: bool) -> Option<(FrameSourceTiles<'a>, &'a [usize])> {
        let source = self.source?;
        Some((
            FrameSourceTiles::new(source.render_tiles(), self.contents, &[], self.occluders),
            source.tile_order(order, casters),
        ))
    }
}

/// What every render layer has, whatever its type.
pub struct RenderLayerBase {
    pub(crate) evaluated_properties: Arc<dyn ErasedEvaluatedLayer>,
    pub style: Arc<dyn ErasedLayerStyle>,

    pub(crate) passes: Passes,
    /// What the layer's last evaluation said of how it draws.
    pub(crate) evaluation: Evaluation,
    pub(crate) style_dependencies: Dependency,
    /// Whether the frame draws the layer.
    pub(crate) is_renderable: bool,

    /// The projection variant this layer's draws are built with.
    pub projection_variant: ProjectionVariant,

    /// The shared target that the frame's draws of the layer draw into
    /// instead of the map, if any.
    pub(crate) route: Option<usize>,

    /// Whether this layer draws its source layer's vertex heights this frame.
    pub raised: bool,
    /// Whether a volume later in the style needs this raised layer's depth.
    pub writes_late_depth: bool,

    /// Where the tiles the layer's update found are among the frame's
    /// ([`LayerUpdateParameters::found`]).
    found: Range<usize>,

    /// Per-frame conservative `(min, max)` content elevation bounds in meters
    /// relative to ground, optionally reported by a layer during its update
    /// (for example once decoded draw resources such as 3D models are loaded).
    pub(crate) elevation_bounds: (f32, f32),

    /// Style images requested directly by this layer (outside tile layouts),
    /// for on-demand sprite provider resolution and animated pattern tracking.
    pub(crate) image_dependencies: ImageDependencies,
}

impl RenderLayerBase {
    /// The passes the layer draws in, as its last evaluation said.
    #[must_use]
    pub fn passes(&self) -> Passes {
        self.passes
    }

    /// Where the tiles the layer's update found are among the frame's
    /// ([`LayerUpdateParameters::found`]).
    pub(crate) fn found(&self) -> Range<usize> {
        self.found.clone()
    }

    pub(crate) fn set_found(&mut self, found: Range<usize>) {
        self.found = found;
    }

    pub(crate) fn new(properties: Arc<dyn ErasedEvaluatedLayer>) -> Self {
        let style = properties.shared_style();
        RenderLayerBase {
            evaluated_properties: properties,
            style,
            passes: Passes::EMPTY,
            evaluation: Evaluation::NONE,
            style_dependencies: Dependency::NONE,
            is_renderable: false,
            projection_variant: ProjectionVariant::Mercator,
            route: None,
            raised: false,
            writes_late_depth: false,
            found: 0..0,
            elevation_bounds: (0.0, 0.0),
            image_dependencies: ImageDependencies::default(),
        }
    }
}

/// A layer's values of its style half `T`: its style, its paint values in
/// transition, and their evaluation for the last frame.
pub struct LayerValues<T: StyleLayerType> {
    pub style: Arc<LayerStyle<T>>,
    pub transitioning: <T::PaintProperties as PaintSet>::Transitioning,
    pub evaluated: Arc<EvaluatedLayer<T>>,
}

impl<T: StyleLayerType> LayerValues<T> {
    /// The values of the layer `style` of `layer_type`, before any
    /// transition, and the base of a render layer that holds them.
    pub(crate) fn new(
        style: Arc<LayerStyle<T>>,
        layer_type: Arc<dyn crate::layer::layer_type::ErasedLayerType>,
    ) -> (RenderLayerBase, Self) {
        let transitioning = T::paint_for_evaluation(&style).untransitioned();
        let evaluated = Arc::new(EvaluatedLayer::new(Arc::clone(&style), layer_type));
        let mut base = RenderLayerBase::new(Arc::<EvaluatedLayer<T>>::clone(&evaluated));
        base.style_dependencies = T::PaintProperties::dependencies(&transitioning);
        (base, LayerValues { style, transitioning, evaluated })
    }

    /// The paint values evaluated for a frame, copying from the last
    /// evaluation each value that can't have changed, with the frame's
    /// cross-fade where the type `crossfades`, and no render passes yet.
    pub(crate) fn evaluate(
        &mut self,
        parameters: &PropertyEvaluationParameters,
        crossfades: bool,
    ) -> EvaluatedLayer<T> {
        let paint =
            T::PaintProperties::evaluate_with_previous(&mut self.transitioning, parameters, &self.evaluated.paint);
        let layer_type = Arc::clone(&self.evaluated.layer_type);
        let mut evaluated = EvaluatedLayer::with_paint(Arc::clone(&self.style), paint, layer_type);
        if crossfades {
            evaluated.crossfade = parameters.crossfade_parameters();
        }
        evaluated
    }

    /// Makes `evaluated` the layer's values, drawing in `base`'s passes.
    pub(crate) fn set_evaluated(&mut self, base: &mut RenderLayerBase, mut evaluated: EvaluatedLayer<T>) {
        evaluated.render_passes = base.passes;
        self.evaluated = Arc::new(evaluated);
        base.evaluated_properties = Arc::<EvaluatedLayer<T>>::clone(&self.evaluated);
    }
}

/// Per-frame placement parameters for a dynamic layer whose
/// `participates_in_placement` is `true`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicPlacementParams {
    pub overlap: Overlap,
    pub ignore_placement: bool,
    pub pitch_with_map: bool,
    pub rotate_with_map: bool,
    pub translate_px: [f32; 2],
    pub translate_anchor: TranslateAnchorType,
    pub box_scale: f32,
}

impl Default for DynamicPlacementParams {
    fn default() -> Self {
        DynamicPlacementParams {
            overlap: Overlap::Never,
            ignore_placement: false,
            pitch_with_map: false,
            rotate_with_map: false,
            translate_px: [0.0, 0.0],
            translate_anchor: TranslateAnchorType::Map,
            box_scale: 1.0,
        }
    }
}

/// What a layer's evaluation says of how it draws with its values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Evaluation {
    /// Whether the layer draws anything.
    pub draws: bool,
    /// Whether the layer may draw in the opaque pass, which the frame draws
    /// front to back before it blends the rest.
    pub opaque: bool,
    /// The one solid color the layer is, which the frame clears to instead
    /// of drawing the layer when it is the style's bottom layer.
    pub solid: Option<Color>,
    /// Whether the layer draws a drape by the map's bearing: something of
    /// it is anchored to the viewport.
    pub drapes_by_bearing: bool,
    /// Whether the layer draws a drape by the map's zoom beyond its evaluated
    /// paint properties (e.g. screen-space line widths, patterns, or
    /// translations).
    pub drapes_by_zoom: bool,
    /// Whether a layer of a [`Layer`] type that stands on terrain
    /// ([`OnTerrain::Stands`]) also draws onto the ground under it. Over
    /// terrain, the engine then also prepares it for each drape of the
    /// draped layers under it ([`LayerFrame::is_drape`]), where it draws
    /// over them, flat, by its `drapes_by_bearing` and `drapes_by_zoom`.
    ///
    /// [`LayerFrame::is_drape`]: crate::draw::draws::LayerFrame::is_drape
    pub draws_on_ground: bool,
    /// [`Repaint::Now`], or when the layer changes next on its own (in
    /// continuous mode): [`Repaint::At`], where the map schedules a repaint.
    pub repaint: Repaint,
    /// Whether the layer draws the shapes the frame's placement tested
    /// ([`LayerFrame::collision_shapes`]): the placement records them
    /// while a layer the frame draws reads them.
    ///
    /// [`LayerFrame::collision_shapes`]: crate::draw::draws::LayerFrame::collision_shapes
    pub reads_collision_shapes: bool,
    /// How the layer blends with what is drawn below it.
    /// For a [`Layer`], the engine sets this from its style.
    pub blend: LayerBlendType,
    /// Placement parameters for a placing dynamic layer (`None` skips
    /// placement for this frame).
    pub placement: Option<DynamicPlacementParams>,
    /// The layer's lowest constant or zoom-evaluated elevation in meters (0 or
    /// negative), used to extend the far plane below ground.
    pub min_elevation: f32,
    /// The layer's highest constant or zoom-evaluated elevation in meters (0 or
    /// positive), used to bound the shadow volume when a camera-only height
    /// expression exceeds a tile's layout-zoom estimate.
    pub max_elevation: f32,
    /// Whether the layer's tile buckets may hold data-driven elevations below
    /// 0 m (`Bucket::min_elevation`).
    pub min_elevation_from_buckets: bool,
    /// Whether the layer casts directional shadows into the frame's shadow map
    /// when `light.shadow-intensity > 0`.
    pub casts_shadow: bool,
    /// Explicit layer lighting mix in `[0, 1]`, or `None` to inherit
    /// `light.org.maplibre.mlnrs:ground-lighting-mix` for draped ground layers.
    pub lighting_mix: Option<f32>,
    /// Whether the layer updated separately evaluated state (such as a color
    /// ramp) during [`Layer::evaluate`], so the engine must publish a fresh
    /// [`EvaluatedLayer`] even when `paint`, `crossfade`, and `render_passes`
    /// compare equal.
    pub changed: bool,
}

impl Evaluation {
    /// The layer draws nothing.
    pub const NONE: Evaluation = Evaluation {
        draws: false,
        opaque: false,
        solid: None,
        drapes_by_bearing: false,
        drapes_by_zoom: false,
        draws_on_ground: false,
        repaint: Repaint::Idle,
        reads_collision_shapes: false,
        blend: LayerBlendType::Normal,
        placement: None,
        min_elevation: 0.0,
        max_elevation: 0.0,
        min_elevation_from_buckets: false,
        casts_shadow: false,
        lighting_mix: None,
        changed: false,
    };
    /// The layer draws, translucent.
    pub const TRANSLUCENT: Evaluation = Evaluation { draws: true, drapes_by_zoom: true, ..Evaluation::NONE };
    /// The layer draws, and may draw in the opaque pass.
    pub const OPAQUE: Evaluation = Evaluation { opaque: true, ..Evaluation::TRANSLUCENT };

    /// The passes a layer of this evaluation draws in.
    pub(crate) fn passes(self) -> Passes {
        match self {
            Evaluation { draws: false, .. } => Passes::EMPTY,
            Evaluation { opaque: true, .. } => Passes::ALL,
            Evaluation { opaque: false, .. } => Passes::only(Pass::Translucent),
        }
    }
}

/// What a layer's [`Layer::evaluate`] reads and completes.
pub struct EvaluateCx<'a, L: Layer> {
    /// The layer's values before the evaluation: its style, its paint values
    /// in transition and their last evaluation.
    pub values: &'a LayerValues<L::Style>,
    /// What the values were evaluated for.
    pub parameters: &'a PropertyEvaluationParameters,
    /// The new evaluation of the values, which becomes the layer's once the
    /// hook returns.
    pub evaluated: &'a mut EvaluatedLayer<L::Style>,
}

impl<L: Layer> EvaluateCx<'_, L> {
    /// The frame's time, from the host's clock; `None` in still modes, which
    /// have no clock and show transitions and animations as ended.
    #[must_use]
    pub fn time_point(&self) -> Option<Instant> {
        self.parameters.now
    }
}

/// How a layer type meets terrain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnTerrain {
    /// The layer draws flat, at sea level.
    Flat,
    /// The layer drapes over terrain: it draws flat into the terrain tiles'
    /// textures (`RenderLayer::update_drape_draws`) rather than onto the
    /// frame.
    Drapes,
    /// The layer draws at the height of the terrain under each point.
    /// Its program can read [ground heights](crate::draw::ground::GROUND_HEIGHT)
    /// and request a [depth texture](crate::draw::ground::GROUND_DEPTH).
    Stands(GroundDepth),
}

/// When a standing layer needs the terrain's depth texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroundDepth {
    /// The geometry supplies its own depth.
    None,
    /// Hide features behind nearer terrain.
    Occlusion,
    /// Fog a screen-space pass by the depth of the ground at each pixel.
    Fog,
}

impl OnTerrain {
    /// Whether the layer drapes over terrain.
    pub(crate) fn drapes(self) -> bool {
        self == OnTerrain::Drapes
    }

    /// Whether the layer stands on terrain.
    pub(crate) fn stands(self) -> bool {
        matches!(self, OnTerrain::Stands(_))
    }

    pub(crate) fn reads_ground_depth(self, fog: bool) -> bool {
        matches!(self, Self::Stands(GroundDepth::Occlusion)) || (fog && self == Self::Stands(GroundDepth::Fog))
    }
}

/// What a layer's [`Layer::prepare`] reads and changes: its base and
/// values, its values of the tiles it draws (`TileMap`), which the frame
/// and its drapes share, by the tiles' own ids ([`FrameTile::id`]), and the
/// frame it makes its draws for, the map's or a drape's.
pub struct PrepareCx<'a, 'f, L: Layer> {
    pub base: &'a RenderLayerBase,
    pub values: &'a LayerValues<L::Style>,
    pub tiles: &'a mut TileMap<L::Tile>,
    /// For a layer that picks its tiles ([`Layer::PICKS_TILES`]),
    /// those the frame draws, in id order: those it picked, or a drape's
    /// tile. Empty for another layer.
    pub picked: &'a [OverscaledTileID],
    /// What the layer makes its meshes and targets with.
    pub res: Resources<'a>,
    pub frame: &'a LayerFrame<'f>,
    /// The frame's shared targets, in the map's frame.
    pub(crate) targets: Option<&'a mut SharedTargets>,
    /// The renderer's placement participants, holding per-world-copy placement
    /// state for placing layer types.
    placements: &'a Placements,
    /// The shared texture atlas for resolving [`PatternLease`] pages to textures.
    atlas: &'a DynamicTextureAtlas,
}

impl<'a, L: Layer> PrepareCx<'a, '_, L> {
    /// Returns the registered [`Placement`] participant of type `P`, if any.
    #[must_use]
    pub fn placement<P: Placement>(&self) -> Option<&'a P> {
        self.placements.get::<P>()
    }

    /// Resolves a [`PatternLease`] acquired during [`Layer::update`] to its
    /// uploaded atlas texture.
    #[must_use]
    pub fn pattern_texture(&self, lease: &PatternLease) -> Option<Texture> {
        self.atlas.page_texture(lease.page()).cloned()
    }

    /// The texture of the frame's shared target `name`. Its texel at
    /// `(x, y)` is what the layers routed into it
    /// drew at the frame's device pixel `(x, y)`; the read orders the
    /// target's pass before the layer's draws. A layer reads the targets only
    /// in the map's frame, for its draws over the map: `None` in a drape,
    /// and, with a warning, for a name that the frame has no target of.
    pub fn read_target(&mut self, name: &str) -> Option<Texture> {
        self.targets.as_deref_mut()?.read(&self.base.style.base().id, name)
    }

    /// Pixel dimensions of the attachment that `draws.main()` draws into: the
    /// routed shared target's size if routed, or the frame's renderable size.
    #[must_use]
    pub fn destination_size(&self) -> Size {
        self.base
            .route
            .and_then(|target| self.targets.as_deref().map(|targets| targets.size(target)))
            .unwrap_or(self.frame.renderable_size)
    }

    /// Resolved pixel dimensions and channel precision of the declared shared
    /// target `name`, without recording a read dependency.
    #[must_use]
    pub fn target_info(&self, name: &str) -> Option<(Size, TextureChannelDataType)> {
        self.targets.as_deref()?.info(name)
    }
}

/// What a layer's [`Layer::tile`] reads to make a tile's value.
pub struct TileCx<'a, 'f, L: Layer> {
    pub base: &'a RenderLayerBase,
    pub values: &'a LayerValues<L::Style>,
    /// What the layer makes its meshes and targets with.
    pub res: Resources<'a>,
    /// The frame the value is made in: the map's, or for a layer that
    /// drapes, the drape's that first draws it, whose value every drape
    /// the tile overlaps draws.
    pub frame: &'a LayerFrame<'f>,
}

/// Frame-level environment that affects which shader variants a layer predicts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderEnv {
    pub(crate) globe: bool,
    pub(crate) terrain: bool,
    pub(crate) shadows: bool,
    pub(crate) ground_lighting: bool,
}

/// What a layer's [`Layer::shaders`] reads, and the keys it adds.
pub struct ShadersCx<'a, 'r, L: Layer> {
    pub base: &'a RenderLayerBase,
    pub values: &'a LayerValues<L::Style>,
    /// What the layer makes the keys with
    /// ([`Resources::shader_key`]).
    pub res: Resources<'r>,
    /// The projection the layer's draws would draw in: the frame's, on
    /// terrain where the layer stands on it, or Mercator where it drapes
    /// over it.
    pub projection: ProjectionVariant,
    env: ShaderEnv,
    keys: &'a mut Vec<ShaderKey>,
}

impl<L: Layer> ShadersCx<'_, '_, L> {
    /// Whether the frame's projection is the globe.
    #[must_use]
    pub fn is_globe(&self) -> bool {
        self.env.globe
    }

    /// Whether the frame draws over 3D terrain.
    #[must_use]
    pub fn has_terrain(&self) -> bool {
        self.env.terrain
    }

    /// Whether directional shadows can draw in this frame.
    #[must_use]
    pub fn shadows(&self) -> bool {
        self.env.shadows
    }

    /// Whether the style's light enables ground lighting (`ground-lighting-mix > 0`).
    #[must_use]
    pub fn ground_lighting(&self) -> bool {
        self.env.ground_lighting
    }

    /// Adds `key` to the shaders the renderer compiles ahead.
    pub fn add(&mut self, key: ShaderKey) {
        self.keys.push(key);
    }

    /// Adds the shader of the masks of the layer's tiles, for a layer whose
    /// draws clip to them ([`Draw::clip`](crate::draw::draws::Draw::clip)).
    pub fn add_clip_masks(&mut self) {
        let variant = if self.projection.is_globe() { ProjectionVariant::Globe } else { ProjectionVariant::Mercator };
        let key = self.res.shader_key(&programs::CLIPPING_MASK, Uniforms::default(), variant);
        self.add(key);
    }

    /// Adds the shader that composites a layer's draws onto the frame, for
    /// a layer whose draws composite ([`Group::composite`]).
    pub fn add_composite(&mut self) {
        let key = self.res.shader_key(&programs::LAYER_COMPOSITE, Uniforms::default(), ProjectionVariant::Mercator);
        self.add(key);
    }
}

/// What a layer's [`Layer::update`] reads, besides its tiles.
pub struct UpdateCx<'a, 'p, L: Layer> {
    pub values: &'a LayerValues<L::Style>,
    pub parameters: &'a mut LayerUpdateParameters<'p>,
    picked: &'a mut Vec<OverscaledTileID>,
    draws_dirty: &'a mut bool,
    image_dependencies: &'a mut ImageDependencies,
}

impl<L: Layer> UpdateCx<'_, '_, L> {
    /// Looks up style image `id` and records a layer-level dependency on it as
    /// `kind`, so on-demand sprite providers resolve and update it.
    #[must_use]
    pub fn style_image(&mut self, id: &str, kind: ImageType) -> Option<&Arc<mln_style::image::StyleImage>> {
        if self.parameters.images.owns_sprite(id) {
            self.image_dependencies
                .entry(id.to_owned())
                .and_modify(|want| want.merge(kind.into()))
                .or_insert(kind.into());
        }
        self.parameters.images.image(id)
    }
    /// The deepest zoom the layer's source has tiles of; `None` for a layer
    /// without a source or a source without tiles.
    #[must_use]
    pub fn source_max_zoom(&self) -> Option<u8> {
        self.parameters.source.and_then(RenderSource::max_zoom)
    }

    /// Makes `tiles` those that a layer that picks its tiles
    /// ([`Layer::PICKS_TILES`]) draws in the map's frame.
    pub fn pick_tiles(&mut self, tiles: impl IntoIterator<Item = OverscaledTileID>) {
        debug_assert!(L::PICKS_TILES, "a layer that doesn't pick its tiles picked some");
        self.picked.clear();
        self.picked.extend(tiles);
        self.picked.sort();
        self.picked.dedup();
    }

    /// Packs `patterns` onto one shared RGBA atlas page and marks the layer's
    /// draws dirty so [`Layer::prepare`] rebinds the updated texture and UBO.
    pub fn pack_patterns(&mut self, patterns: &[Arc<mln_style::image::StyleImage>]) -> Option<PatternLease> {
        let lease = self.parameters.atlas.pack_patterns(patterns)?;
        *self.draws_dirty = true;
        Some(lease)
    }

    /// Marks the layer's retained draws dirty so [`Layer::prepare`] runs on the
    /// next encode even when tiles and epochs haven't changed.
    pub fn mark_draws_dirty(&mut self) {
        *self.draws_dirty = true;
    }
}

/// A drape a layer draws in: its terrain tile, whether the frame is on the
/// globe, and the tiles of every drape of the frame, in id order, which a
/// layer that picks its tiles keeps values of.
#[derive(Clone, Copy)]
pub struct DrapeTile<'a> {
    pub(crate) tile: OverscaledTileID,
    pub(crate) globe: bool,
    pub(crate) tiles: &'a [OverscaledTileID],
    pub(crate) stores: FrameStores<'a>,
}

/// The draws a layer makes in a frame: the map's, which read the frame's
/// shared targets, or a drape's, into the drape's draws of the layer.
enum DrawsFor<'d> {
    Map(&'d mut SharedTargets),
    Drape(&'d mut Draws, &'d OverscaledTileID),
}

/// A layer type's render half: what it makes of its values, its tiles'
/// data and the frame, whose hooks the engine calls on a render layer of the
/// type (`Hosted`). The engine keeps the layer's base, its values of the
/// layer type `Type`, its value of each tile it draws, a `Tile`, which the
/// map's frame and every drape the tile overlaps draw, and its draws
/// ([`Draws`]) in the frame and in each drape it draws in.
pub trait Layer: Sized + 'static {
    /// The type's style half: its name, its kind of source and its
    /// properties.
    type Style: StyleLayerType;

    /// What the type's layers draw from: the features of a geometry
    /// source's tiles, which a layout lays out into a bucket per tile
    /// ([`Features`](crate::layer::tile_input::Features)), a raster or
    /// raster-dem source's tiles, or none, for a type without a source
    /// ([`NoTiles`](crate::layer::tile_input::NoTiles)). Of another kind of
    /// source than the style half names, the registration doesn't compile.
    type Input: TileInput<Self::Style>;

    /// What the engine keeps of each tile the layer draws for it, from when
    /// the layer makes it ([`tile`](Self::tile)) until what the tile shows
    /// the layer changes.
    type Tile: 'static;

    /// The order the layer draws its source's tiles in.
    const TILE_ORDER: TileOrder = TileOrder::ById;

    /// Whether the layer draws geometry with Z directly in 3D. With
    /// two-dimensional data the usual terrain and routing rules apply.
    const DRAWS_HEIGHTS: bool = false;

    /// How the layer meets terrain.
    const TERRAIN: OnTerrain = OnTerrain::Flat;

    /// Whether the layer draws 3D geometry, whose depth it writes in the
    /// range of `PaintParameters::depth_mode_for_3d`. The layers above the
    /// lowest such layer that draws draw without a depth test, and on the
    /// globe the planet's depth hides its geometry behind the horizon.
    const VOLUME: bool = false;

    /// Whether the frame's draws of the layer can draw into a shared target
    /// instead of the map. 3D geometry draws only on the map.
    const ROUTES: bool = !Self::VOLUME;

    /// Whether a layer of a type without a source draws tiles it picks in
    /// its update ([`UpdateCx::pick_tiles`]), and in a drape the drape's
    /// tile ([`PrepareCx::picked`]); one that picks none draws nothing. One
    /// that doesn't pick draws without tiles.
    const PICKS_TILES: bool = false;

    /// Whether the layer's tile values hold nothing of its style's values,
    /// so that they stay through a restyle.
    const RESTYLE_KEEPS_TILES: bool = false;

    /// Whether this layer currently uses cross-faded properties (such as a
    /// pattern or line dasharray) whose evaluation takes the frame's
    /// cross-fade.
    fn crossfades(_values: &LayerValues<Self::Style>) -> bool {
        false
    }

    /// Whether the type's layers draw on the tiles that are fading out
    /// while a placement fades their marks out.
    const FADES_TILES: bool = false;

    /// How long a tile that a layer of `values` draws takes to fade in once
    /// it can draw, from the tile it replaces or from nothing, and a tile it
    /// replaces takes to fade out (`FrameTile::fade`); zero for none, the
    /// default. A source's tiles fade for the longest of its layers'.
    fn tile_fade(_values: &EvaluatedLayer<Self::Style>) -> Duration {
        Duration::ZERO
    }

    /// Whether the type's layers place their marks, with a participant in
    /// placement ([`Placement`](crate::placement::Placement)) that registers
    /// with the type
    /// ([`add_placing_layer_type`](crate::RegistryBuilder::add_placing_layer_type)).
    const PLACES: bool = false;

    /// Whether the engine may retain the layer's map draws across frames when
    /// the frame's camera/target state, the layer's evaluated properties, and
    /// its tiles haven't changed. Opt in only for layers whose [`prepare`](Self::prepare)
    /// depends solely on those inputs (not `time_point`, `collision_shapes`,
    /// shared targets, or external state).
    const RETAIN_DRAWS: bool = false;

    /// The layer of the values `values`, before they transition.
    fn new(values: &LayerValues<Self::Style>) -> Self;

    /// Called once the layer's paint values are evaluated for a frame,
    /// before they become the layer's: the layer derives the values of
    /// `cx.evaluated` that its type derives from others, remakes what it
    /// makes of them, such as a color ramp, and says how it draws with them.
    fn evaluate(&mut self, _cx: EvaluateCx<'_, Self>) -> Evaluation {
        Evaluation::TRANSLUCENT
    }

    /// Custom terrain surface shading for this layer's drapes in `frame`,
    /// whose draws then put view-independent data in them while
    /// [`LayerFrame::drape_lit`] is true; `None` for a layer whose drapes
    /// hold its final colors.
    fn surface_shading(
        &mut self,
        _values: &LayerValues<Self::Style>,
        _frame: &LayerFrame<'_>,
    ) -> Option<&mut dyn SurfaceShading> {
        None
    }

    /// Adds to `cx` the keys of the shaders that the layer's draws are
    /// likely to draw with in `cx.projection`, from its values, which the
    /// engine asks for once the layer has values, before it has tiles, and
    /// again after a restyle or for another projection. The renderer
    /// compiles them ahead of the layer's first draws, off the thread that
    /// draws where the backend can (`Gpu::prepare_shader`). A guess: a key
    /// that no draw uses costs a compile, and a draw of a key not added
    /// compiles it as it draws. None by default.
    fn shaders(&self, _cx: &mut ShadersCx<'_, '_, Self>) {}

    /// Whether [`update`](Self::update) needs to run with the frame's tiles.
    /// Layers whose `update` is a no-op (or currently inactive) can return
    /// `false` so the engine skips materializing `FrameTiles` during update.
    fn wants_update(&self, _values: &LayerValues<Self::Style>) -> bool {
        true
    }

    /// Called in the frame's update of the layer with `tiles`, the frame's
    /// tiles of its source in the order the layer draws them, each with
    /// what it holds for the layer; none for a type without a source
    /// ([`NoTiles`](crate::layer::tile_input::NoTiles)). The layer collects
    /// here what the update needs of its tiles' data; a type that places
    /// collects what it places in its participant instead
    /// (`Placement::collect`). One
    /// without a source that picks its tiles picks them here.
    fn update(&mut self, _cx: UpdateCx<'_, '_, Self>, _tiles: &[FrameTile<'_, Self>]) {}

    /// Whether `tile`, a tile's value the layer made, still draws the tile
    /// in the current frame. The engine retires a value
    /// the layer doesn't keep before the layer makes the frame's draws.
    fn keeps(&self, _cx: &TileCx<'_, '_, Self>, _tile: &Self::Tile) -> bool {
        true
    }

    /// The value of `tile`, which holds `data` for the layer, for a tile
    /// the engine keeps no value of: none where the tile shows nothing to
    /// draw. The engine keeps it until the tile shows the layer something
    /// else (another bucket, or contents of another generation), leaves the
    /// frame, or the layer's draws drop. The map's frame and every drape
    /// the tile overlaps, in any world copy, draw the same value, so it
    /// holds nothing of the frame or the copy it is first drawn in.
    ///
    /// `previous` is the tile's value before, if the engine retired it
    /// rather than dropped it: when the tile came to show other contents or
    /// another generation of them, the layer stopped keeping it
    /// ([`keeps`](Self::keeps)), or its draws dropped for a restyle or the
    /// frame's projection. A layer takes from it what it made of contents
    /// that are still the tile's, such as a texture of the tile's image,
    /// rather than making them again.
    fn tile(
        &mut self,
        _cx: &mut TileCx<'_, '_, Self>,
        _tile: FrameTile<'_, Self>,
        _data: TileData<'_, Self>,
        _previous: Option<Self::Tile>,
    ) -> Option<Self::Tile> {
        None
    }

    /// Makes the layer's draws of the frame, the map's or a drape's, in the
    /// frame's encode, of a layer that draws in a pass and has tiles to draw,
    /// once the engine made the values of the tiles that had none
    /// ([`tile`](Self::tile)): from `tiles`, the frame's tiles of the layer,
    /// in the order the update gave them, each with what it holds for the
    /// layer, or in a drape those that overlap the drape's tile, each in the
    /// world copy the drape draws it in ([`FrameTile::draw_id`]); none for a
    /// type without a source, which draws the tiles it picked
    /// ([`PrepareCx::picked`]). The layer pushes its draws, with the values
    /// of their blocks, into `out`, which holds no draws yet, and copies
    /// again into the tile values what changed of their buckets
    /// (`TileMap::take_changes`), which every frame that draws them
    /// then draws. The engine then writes, uploads and draws them, and draws
    /// the masks of the layer's tiles where a draw clips.
    fn prepare(&mut self, _cx: &mut PrepareCx<'_, '_, Self>, _tiles: &[FrameTile<'_, Self>], _out: &mut Draws) {}

    /// Draws with the backend's commands that the frame lends the layer
    /// `at` its time in the frame, where its draws asked for them
    /// ([`Draws::lend`]): `lent`, which the layer may use only until this
    /// returns. A frame without commands to lend, such as one outside a
    /// pass at [`LendAt::Pass`], lends none.
    ///
    /// What the layer makes with the commands, the engine doesn't know of:
    /// the layer frees it through work it queues for after the GPU
    /// ([`Lent::after_gpu`]), at the latest as it drops, which is when it
    /// leaves the renderer.
    fn lend(&mut self, _at: LendAt, _lent: Lent<'_>) {}

    /// How far outside a feature of `data`, a tile's bucket of the layer, a
    /// query still hits it, from `layer`'s current values and the bucket's
    /// statistics of them. The engine asks only a type whose input lays
    /// out.
    fn query_radius(_data: TileData<'_, Self>, _layer: &EvaluatedLayer<Self::Style>) -> f32 {
        0.0
    }

    /// Whether a query hits the feature `feature` with `geometry`, with
    /// `feature_state`: whether it intersects `region` of its tile as the
    /// layer of `values` draws it at the view's zoom; a miss unless a layer
    /// type overrides it. A type whose features stand at points and hide
    /// behind the ground ([`OnTerrain::Stands`]) hits only those that show,
    /// which [`QueryRegion::shows`] tells. A type that draws 3D geometry
    /// ([`Layer::VOLUME`]) tells how far from the camera it hits
    /// ([`Hit::At`]).
    fn hit(
        &self,
        _values: &LayerValues<Self::Style>,
        _region: &QueryRegion<'_>,
        _feature: &dyn mln_style::feature::GeometryTileFeature,
        _geometry: mln_style::feature::GeometryRef<'_>,
        _feature_state: &mln_style::feature::FeatureState,
    ) -> Hit {
        Hit::Miss
    }

    /// Adds to `hits` the features that `query`'s geometry hits of what the
    /// layer shows other than its tiles' features, such as a mark it places
    /// itself, topmost first. As for tiles' features, a query answers for
    /// the last update: the engine asks a layer that the update would draw,
    /// with its view and values, which may come before a frame draws them,
    /// so a layer answers from `query` rather than from what it kept from
    /// drawing. The engine names the features' layer and source and keeps
    /// those that the query's filter takes.
    fn hit_frame(&self, _query: &FrameQuery<'_, Self>, _hits: &mut Vec<Feature>) {}
}

/// A rendered-feature query of a layer `L`, for what it shows other than
/// its tiles' features, as of the last update ([`Layer::hit_frame`]).
pub struct FrameQuery<'a, L: Layer> {
    values: &'a LayerValues<L::Style>,
    view: &'a View,
    geometry: &'a [ScreenCoordinate],
    ground: Option<&'a TerrainElevation>,
}

impl<'a, L: Layer> FrameQuery<'a, L> {
    /// The layer's values of the last update.
    #[must_use]
    pub fn values(&self) -> &'a LayerValues<L::Style> {
        self.values
    }

    /// The last update's camera and projection.
    #[must_use]
    pub fn view(&self) -> &'a View {
        self.view
    }

    /// The query's geometry, in the view's logical pixels from its top left:
    /// one point, or a closed ring.
    #[must_use]
    pub fn geometry(&self) -> &'a [ScreenCoordinate] {
        self.geometry
    }

    /// Over terrain, the ground the frame drew under the points of `tile`,
    /// for a layer that meets terrain ([`Layer::TERRAIN`]); `None` without
    /// terrain or for a layer that draws flat.
    #[must_use]
    pub fn ground(&self, tile: UnwrappedTileID) -> Option<TileGround<'a>> {
        self.ground.map(|ground| TileGround::new(ground, tile))
    }
}

/// A render layer of a [`Layer`] `L`: the layer, and what the engine
/// keeps of it, its base, its values, its tile values and its draws of the
/// map's frame.
pub(crate) struct Hosted<L: Layer> {
    base: RenderLayerBase,
    values: LayerValues<L::Style>,
    tiles: TileMap<L::Tile>,
    /// The tiles that a layer that picks its tiles picked in its update,
    /// in id order, which it draws in the map's frame.
    picked: Vec<OverscaledTileID>,
    draws: Draws,
    /// Whether the layer's map draws must be rebuilt on the next frame.
    draws_dirty: bool,
    /// The relevant frame epochs that `draws` was last prepared against.
    prepared_epochs: Option<DrawFrameEpochs>,
    /// The uncovered-region occluders last merged into `draws`'s stencil masks.
    clip_occluders: Vec<UnwrappedTileID>,
    /// The shader environment whose shaders the layer added while active
    /// ([`Layer::shaders`]), until a restyle.
    shaders_added: Option<(ProjectionVariant, ShaderEnv)>,
    /// The shader environment whose shaders the layer added during deferred
    /// prewarming ([`Layer::shaders`]), kept separate from `shaders_added` so
    /// active and deferred passes with different environments (e.g. shadows)
    /// do not invalidate each other.
    deferred_shaders_added: Option<(ProjectionVariant, ShaderEnv)>,
    /// The last `SourceTiles::eviction_epoch` pruned from `tiles`'s offscreen cache.
    offscreen_eviction_epoch: u64,
    /// Whether the last frame allowed offscreen tile retention in `tiles`.
    retain_offscreen: bool,
    /// Reusable scratch buffer for per-frame `FrameTile` slices, kept empty
    /// between calls so its heap capacity is reused in place.
    frame_tiles: Vec<FrameTile<'static, L>>,
    layer: L,
}

impl<L: Layer> Hosted<L> {
    /// The render layer of the layer `style`, before its values transition.
    pub(crate) fn new(style: Arc<LayerStyle<L::Style>>) -> Self {
        let (base, values) = LayerValues::new(style, entry::<L>());
        let layer = L::new(&values);
        Hosted {
            base,
            values,
            tiles: TileMap::default(),
            picked: Vec::new(),
            draws: Draws::default(),
            draws_dirty: true,
            prepared_epochs: None,
            clip_occluders: Vec::new(),
            shaders_added: None,
            deferred_shaders_added: None,
            offscreen_eviction_epoch: 0,
            retain_offscreen: true,
            frame_tiles: Vec::new(),
            layer,
        }
    }

    /// The subset of `epochs` that affect layers of type `L`.
    fn relevant_epochs(&self, epochs: DrawFrameEpochs) -> DrawFrameEpochs {
        DrawFrameEpochs {
            base: epochs.base,
            light: epochs.light,
            ground: if self.terrain().stands() { epochs.ground } else { 0 },
            shadow: epochs.shadow,
            images: epochs.images,
        }
    }

    /// [`new`](Self::new), boxed as a [`RenderLayer`].
    pub(crate) fn boxed(style: Arc<LayerStyle<L::Style>>) -> Box<dyn RenderLayer> {
        Box::new(Self::new(style))
    }

    /// The layer and its values, which benchmarks fill as the layer's
    /// update would.
    #[cfg(feature = "bench")]
    pub(crate) fn layer_mut(&mut self) -> (&mut L, &LayerValues<L::Style>) {
        (&mut self.layer, &self.values)
    }

    /// Makes `variant` the projection the layer draws in: where its draws
    /// were of another, drops them and retires its tile values.
    fn use_projection_variant(&mut self, variant: ProjectionVariant) {
        if variant != self.base.projection_variant {
            self.base.projection_variant = variant;
            self.retire_draws();
        }
    }

    /// Drops the frame's draws of the layer and retires its tile values,
    /// which the next values of their tiles may take from: until the
    /// layer's next draws are done, the draws keep what they kept for the
    /// retired values' meshes. The tiles stay.
    fn retire_draws(&mut self) {
        self.tiles.retire();
        self.draws.clear();
        self.draws_dirty = true;
        self.prepared_epochs = None;
    }

    /// Readies the values of `tiles`, the tiles the layer draws, before the
    /// layer makes its draws of them: retires each that was made from
    /// something else than what its tile shows the layer, or that the layer
    /// doesn't keep ([`Layer::keeps`]), and makes those the layer has
    /// none of ([`Layer::tile`]), from their previous values. For a
    /// layer that picks its tiles, retires those of its picked tiles that it
    /// doesn't keep.
    ///
    /// Returns `(changed, fading)`: whether any tile's value, bucket data, or
    /// active fade changed since the previous frame, and whether any tile is
    /// currently fading (so the next frame rebuilds once the fade ends).
    fn ready_tiles(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        frame: &LayerFrame<'_>,
        tiles: &[FrameTile<'_, L>],
        can_skip_empty: bool,
    ) -> (bool, bool) {
        let Hosted { base, values, tiles: map, layer, .. } = self;
        let mut changed = false;
        let mut fading = false;
        let mut cx = TileCx { base, values, res: Resources::new(gpu, context), frame };
        if !has_tiles::<L>() {
            for (_, mut entry) in map.entries() {
                if entry.get().is_some_and(|value| !layer.keeps(&cx, value)) {
                    entry.retire();
                    changed = true;
                }
            }
            return (changed, false);
        }
        for &tile in tiles {
            let Some(mut entry) = map.entry(&tile.id()) else { continue };
            if tile.fade().is_some() {
                changed = true;
                fading = true;
            }
            if entry.show(tile.made_from()) {
                changed = true;
            }
            if entry.has_changes() {
                changed = true;
            }
            if entry.get().is_some_and(|value| !layer.keeps(&cx, value)) {
                entry.retire();
                changed = true;
            }
            if entry.get().is_none()
                && (!can_skip_empty || !entry.tile_built())
                && let Some(data) = tile.data()
            {
                // A new value copies its bucket as it is.
                entry.take_changes();
                let previous = entry.take_previous();
                let built = layer.tile(&mut cx, tile, data, previous);
                let built_some = built.is_some();
                entry.set(built);
                entry.mark_tile_built();
                if built_some {
                    changed = true;
                }
            }
        }
        (changed, fading)
    }

    /// Makes the layer's draws of `into`'s frame, the map's or a drape's,
    /// if it draws in a pass: starts them, readies its tile values of
    /// `tiles` ([`ready_tiles`](Self::ready_tiles)), runs its
    /// [`Layer::prepare`] and writes the buffers of the draws it made,
    /// with the paint parameters of `parameters`' frame where it has its own
    /// (a drape's), and the masks of `tiles` where a draw clips. One that
    /// draws in no pass with its values of the frame draws nothing, and
    /// keeps its tile values.
    fn draw(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        tiles: &[FrameTile<'_, L>],
        occluders: &[UnwrappedTileID],
        into: DrawsFor<'_>,
        stores: FrameStores<'_>,
    ) {
        let epochs = self.relevant_epochs(parameters.draw_epochs);
        let is_map = matches!(into, DrawsFor::Map(_));
        let can_retain = L::RETAIN_DRAWS
            && matches!(into, DrawsFor::Map(ref targets) if !targets.is_active())
            && !self.draws_dirty
            && self.prepared_epochs == Some(epochs)
            && self.clip_occluders.as_slice() == occluders
            && self.draws.is_started()
            && !self.draws.has_targets()
            && !self.draws.lends_any()
            && self.base.evaluation.repaint == Repaint::Idle
            && !self.base.evaluation.reads_collision_shapes;

        if self.base.passes.is_empty() {
            if !can_retain {
                match into {
                    DrawsFor::Map(_) => {
                        self.draws.begin();
                        self.draws_dirty = false;
                        self.prepared_epochs = Some(epochs);
                        self.clip_occluders.clear();
                    }
                    DrawsFor::Drape(draws, _) => draws.begin(),
                }
            }
            return;
        }
        let frame = parameters.frame();
        let (tiles_changed, has_fading_tile) = self.ready_tiles(gpu, parameters.context, &frame, tiles, can_retain);
        if can_retain && !tiles_changed {
            return;
        }
        let Hosted { base, values, tiles: map, picked, draws, layer, .. } = self;
        let (draws, picked, targets) = match into {
            DrawsFor::Map(targets) => (draws, &picked[..], Some(targets)),
            DrawsFor::Drape(draws, tile) => (draws, std::slice::from_ref(tile), None),
        };
        draws.begin();
        let res = Resources::new(&mut *gpu, &mut *parameters.context);
        layer.prepare(
            &mut PrepareCx {
                base,
                values,
                tiles: map,
                picked,
                res,
                frame: &frame,
                targets,
                placements: stores.placements,
                atlas: stores.atlas,
            },
            tiles,
            draws,
        );
        let camera_tiles = tiles.iter().filter(|tile| !tile.shadow_only()).map(|tile| tile.draw_id().to_unwrapped());
        finish_layer_draws(draws, gpu, parameters, camera_tiles, occluders);
        if is_map {
            // Keep dirty while any tile is fading so the first frame after
            // expiry rebuilds with final opacity instead of reusing a partial fade.
            self.draws_dirty = has_fading_tile;
            self.prepared_epochs = Some(epochs);
            self.clip_occluders.clear();
            self.clip_occluders.extend_from_slice(occluders);
        }
    }
}

/// Finalizes `draws` after a layer's `prepare` hook, attaching the frame's
/// paint parameters and deduplicated clip tiles when `occluders` are present.
pub(crate) fn finish_layer_draws(
    draws: &mut Draws,
    gpu: &mut dyn Gpu,
    parameters: &mut PaintParameters<'_>,
    draw_tiles: impl Iterator<Item = UnwrappedTileID>,
    occluders: &[UnwrappedTileID],
) {
    let paint_params = parameters.own_paint_params();
    if parameters.shadow.as_deref().is_some_and(crate::render::shadow::FrameShadow::cascades) {
        draws.project_cascades();
    }
    if occluders.is_empty() {
        draws.finish(gpu, parameters.context, paint_params.as_ref(), draw_tiles);
    } else {
        let mut clip_tiles: Vec<UnwrappedTileID> = draw_tiles.chain(occluders.iter().copied()).collect();
        clip_tiles.sort_unstable();
        clip_tiles.dedup();
        draws.finish(gpu, parameters.context, paint_params.as_ref(), clip_tiles);
    }
}

/// Lends the backend's commands of `gpu` `at` its time in the frame of
/// `parameters` to `callback`, where the frame has them to lend: in a pass,
/// the open one. A lend that fails fails the frame.
pub(crate) fn lend_layer_commands(
    gpu: &mut dyn Gpu,
    parameters: &mut PaintParameters<'_>,
    at: LendAt,
    callback: impl FnOnce(Lent<'_>),
) {
    let Some(transform) = parameters.lent_transform else { return };
    let frame = parameters.frame();
    let layer_depth = match at {
        LendAt::BeforePasses => None,
        LendAt::Pass if parameters.pass_target().is_some() => Some(f64::from(parameters.layer_depth())),
        LendAt::Pass => return,
    };
    let after_gpu = parameters.context.after_gpu().handle();
    let mut callback = Some(callback);
    let lent = gpu.lend(&mut |raw| {
        if let Some(callback) = callback.take() {
            callback(Lent { raw, frame: &frame, transform: &transform, layer_depth, after_gpu });
        }
    });
    if let Err(error) = lent {
        parameters.context.fail(format!("Lending a layer the frame's commands failed: {error}"));
    }
}

/// Lends `layer` the backend's commands of `gpu` `at` its time in the frame
/// of `parameters`.
fn lend<L: Layer>(layer: &mut L, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, at: LendAt) {
    lend_layer_commands(gpu, parameters, at, |lent| layer.lend(at, lent));
}

/// Whether layers of `L`'s type draw from their source's tiles: false for a
/// type without a source.
fn has_tiles<L: Layer>() -> bool {
    <L::Input as Find<L::Style>>::KIND != SourceKind::None
}

/// How the layer participates in the scene's depth ordering this frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SceneGeometry {
    /// Uses style order, including layers draped on terrain.
    Planar,
    /// Draws at source heights, preserving style order between raised layers.
    Raised,
    /// Occludes and is occluded by other geometry in scene depth.
    Volume,
}

impl SceneGeometry {
    pub(crate) fn uses_scene_depth(self) -> bool {
        self != Self::Planar
    }
}

/// What the engine does with a render layer, whatever its type: its base,
/// its values, which this transitions without knowing their type, its tile
/// values and its draws, which it writes, uploads and draws. It runs
/// the layer's [`Layer`] hooks with what is common to every layer type
/// around them.
pub trait RenderLayer {
    fn base(&self) -> &RenderLayerBase;

    /// The layer's id.
    fn id(&self) -> &str {
        &self.base().style.base().id
    }

    /// The order the layer draws its source's tiles in.
    fn tile_order(&self) -> TileOrder;

    /// Whether this layer renders its own source's tiles (false for data-only
    /// modifier layers such as `LayerInput::GeometryData`).
    fn renders_source(&self) -> bool {
        true
    }

    /// Makes `style`, the changed style of the layer (of the same id and
    /// type), the layer's, drops the draws, which were built for the
    /// previous style's values, with the tile values unless the layer keeps
    /// them ([`Layer::RESTYLE_KEEPS_TILES`]), and begins transitions to
    /// the new values. A style of another type leaves the layer's. The next
    /// encode builds the draws again from the tiles' buckets.
    fn restyle(&mut self, parameters: &TransitionParameters, style: &Arc<dyn ErasedLayerStyle>);

    /// Begins transitions for the paint values that changed since the last
    /// frame, to those of the layer's style.
    fn transition(&mut self, parameters: &TransitionParameters);

    /// Evaluates the layer's paint values for a frame of `parameters`,
    /// which the layer completes ([`Layer::evaluate`]), and sets the
    /// passes the layer draws in with them.
    fn evaluate(&mut self, parameters: &PropertyEvaluationParameters);

    /// Whether a paint value of the layer is still in transition.
    fn has_transition(&self) -> bool;

    /// Whether the layer currently has a cross-faded property (such as a
    /// pattern or line dasharray) that cross-fades across integer zoom levels.
    fn uses_crossfade(&self) -> bool {
        false
    }

    /// Whether the layer has a pattern or dasharray property and is in a
    /// cross-fade.
    fn has_crossfade(&self) -> bool;

    /// The frame's update of the layer: finds the tiles of `parameters`'
    /// source the layer draws, which it adds to `parameters.found`, adds the
    /// passes their buckets were laid out for to the layer's, runs the
    /// layer's [`Layer::update`], and keeps entries for the tiles; or,
    /// for a type without a source, runs its update without tiles.
    fn update(&mut self, parameters: &mut LayerUpdateParameters<'_>);

    /// Adds to `keys` the keys of the shaders the layer's draws are likely
    /// to draw with in `env` ([`Layer::shaders`]): once the layer has values
    /// and draws in a pass, and again after a restyle or for another
    /// projection or environment. When `deferred` is true, also prewarms a
    /// visible layer outside its zoom range or whose zoom-dependent opacity
    /// currently evaluates to empty passes. None by default: the layer's
    /// draws compile their shaders as they draw.
    fn add_shaders(&mut self, _res: Resources<'_>, _env: ShaderEnv, _deferred: bool, _keys: &mut Vec<ShaderKey>) {}

    /// The encode's update of the layer's draws: picks the shader variant
    /// for the frame's projection, standing on the frame's ground where the
    /// layer stands and the frame has one, dropping the draws and tile values
    /// when it changed; drops them of a layer that has nothing to draw, and
    /// otherwise starts its draws of the frame; for a layer that draws in a
    /// pass, readies the tile values and runs the layer's
    /// [`Layer::prepare`] with the tiles of its type that its update
    /// found in `source`, or none for a type without a source, and writes
    /// the buffers of its draws.
    fn update_draws(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        source: Option<FrameSourceTiles<'_>>,
        targets: &mut SharedTargets,
        stores: FrameStores<'_>,
    );

    /// Updates the bounds of vertex heights a layer draws, before the
    /// frame sets the far plane, and whether another volume follows it.
    fn set_height_range(&mut self, _range: Option<mln_style::range::Range<f32>>, _under_volume: bool) {}

    /// How the layer meets terrain ([`Layer::TERRAIN`], standing when raised).
    fn terrain(&self) -> OnTerrain;

    /// Whether the layer stands on terrain and, with its values of the
    /// frame, draws onto the ground under it
    /// ([`Evaluation::draws_on_ground`]): only a layer of a [`Layer`] type
    /// does.
    fn draws_on_ground(&self) -> bool {
        false
    }

    /// The geometry drawn with this frame's source data.
    fn geometry(&self) -> SceneGeometry;

    /// Whether the layer casts directional shadows into the frame's shadow map.
    fn casts_shadow(&self) -> bool {
        self.base().evaluation.casts_shadow
    }

    /// Explicit layer lighting mix in `[0, 1]`, or `None` to inherit
    /// `light.org.maplibre.mlnrs:ground-lighting-mix` for draped ground layers.
    fn lighting_mix(&self) -> Option<f32> {
        self.base().evaluation.lighting_mix
    }

    /// Whether the layer's draws can draw into a shared target
    /// ([`Layer::ROUTES`]).
    fn routes(&self) -> bool;

    /// Makes `route` the shared target that the frame's draws of the layer
    /// draw into instead of the map, or with `None` the map.
    fn set_route(&mut self, route: Option<usize>);

    /// Whether the layer currently draws into a shared target instead of the
    /// map.
    fn is_routed(&self) -> bool;

    /// Whether the frame lends the layer its pass after the layer's main
    /// group ([`LendAt::Pass`]), where the layer draws what the engine
    /// doesn't know the depth of.
    fn lends_in_pass(&self) -> bool;

    /// Whether the layer's blend with its values of the frame reads what is
    /// drawn beneath it, which a shared target's pass can't give it.
    fn reads_backdrop(&self) -> bool {
        crate::render::layer_composite::reads_backdrop(self.base().evaluation.blend)
    }

    /// Whether the layer blends with what is under it otherwise than by
    /// covering it, with its values of the frame: a layer blend
    /// ([`StyleLayerType::layer_blend`]) other than `normal`.
    fn blends(&self) -> bool {
        self.base().evaluation.blend != LayerBlendType::Normal
    }

    /// Custom terrain surface shading for the layer's drapes
    /// ([`Layer::surface_shading`]).
    fn surface_shading(&mut self, frame: &LayerFrame<'_>) -> Option<&mut dyn SurfaceShading>;

    /// Where the tiles the layer's update found are among the frame's
    /// ([`LayerUpdateParameters::found`]); `None` for a type without a
    /// source.
    fn found(&self) -> Option<Range<usize>>;

    /// The encode's update of the layer's draws into `drape`, `draws`, as
    /// [`update_draws`](Self::update_draws) makes the frame's, with the
    /// drape's `parameters`, from the tiles of `source` the layer's update
    /// found that overlap the drape's tile
    /// ([`FrameSourceTiles::overlapping`]), or from the drape's tile itself
    /// for a type without a source that picks its tiles, in the Mercator
    /// projection, a drape's. The drape draws the layer's tile values,
    /// which the frame's other drapes share: for a layer that picks its
    /// tiles, those of the tiles of every drape.
    fn update_drape_draws(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        source: Option<FrameSourceTiles<'_>>,
        drape: DrapeTile<'_>,
        draws: &mut Draws,
    );

    /// Records that the buckets in `changed` changed, for the tiles whose
    /// values were made from them.
    fn mark_changed(&mut self, changed: &ChangedBuckets);

    /// Moves the layer's value of each tile to the tile `wrap_delta` world
    /// copies east of it: the tiles are the same ones under new ids once the
    /// map's center has crossed the antimeridian, and their values stay
    /// rather than being made again.
    fn handle_wrap_jump(&mut self, wrap_delta: i16);

    /// Includes the layer in the frame's drawing or excludes it. A layer
    /// excluded drops its draws and its tiles with their values, previous
    /// ones too: its updates don't run until it is included again, and they
    /// then rebuild everything from the source's tiles.
    fn set_renderable(&mut self, renderable: bool);

    /// Holds the files that the layer's paint resource properties name, of
    /// its dynamic layer type, through `hold`, when the frame draws the
    /// layer (`drawn`), and lets go of them otherwise. When `retry_failed` is
    /// set, restarts any transiently failed resources in the reconciled set.
    /// Returns whether every held paint resource has settled (loaded or
    /// failed).
    fn update_paint_resources(
        &mut self,
        _drawn: bool,
        _retry_failed: bool,
        _hold: &mut dyn FnMut(&DynamicLayerType, &[DrawResourceRef]) -> HeldResources,
    ) -> bool {
        true
    }

    /// Changes whenever the layer's paint resources change, load, or fail
    /// (for terrain drape cache invalidation).
    fn paint_resources_revision(&self) -> (u64, u64) {
        (0, 0)
    }

    /// Drops the layer's tile values, previous ones too, and the frame's
    /// draws of the layer, which then let go of what they kept for the
    /// values' meshes. The tiles stay.
    fn remove_all_draws(&mut self);

    /// Drops the map frame's draws of the layer, which a frame over terrain
    /// draws only in drapes; its tile values stay, for the drapes.
    fn remove_frame_draws(&mut self);

    /// Drops any offscreen cached tile values while preserving active tiles.
    fn clear_offscreen(&mut self) {}

    /// The main draw group, where an isolated ground receiver takes its shadow.
    fn main_group(&mut self) -> &mut Group;

    fn frame_draws(&self) -> Option<&Draws>;

    /// Visits the groups of the layer's draws of the frame that take a place
    /// in the layers' order and depth, in drawing order: none unless the
    /// frame draws the layer. They are the groups `upload` and `render`
    /// upload and draw.
    fn visit_draw_groups<'a>(&'a self, visit: &mut dyn FnMut(&'a Group)) {
        if let Some(draws) = self.frame_draws() {
            draws.visit_groups(visit);
        }
    }

    /// Visits the layer's shadow-caster draw group, if it has any shadow draws.
    fn visit_shadow_group<'a>(&'a self, visit: &mut dyn FnMut(&'a Group)) {
        if let Some(draws) = self.frame_draws() {
            draws.visit_shadow_group(visit);
        }
    }

    /// Uploads the meshes and per-draw projections of the layer's draws,
    /// before the frame draws them.
    fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context, clip_depth: Option<ClipLayerDepth>);

    /// Draws the layer's shadow-caster draws for one cascade into the open depth-only shadow pass.
    fn render_shadows(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, far: bool);

    /// Draws the pass's draws of the layer's groups into the open pass of
    /// `gpu`, the context's, in `order`, each at its depth, and, in the
    /// translucent pass, lends the layer the pass after its main group where
    /// its draws asked for it ([`LendAt::Pass`]): the map's pass, or with
    /// `routed` the pass of the shared target the layer is routed into. In
    /// the other, the layer takes its depth and draws nothing.
    fn render(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, order: DrawOrder, routed: bool);

    /// Before the frame's passes, outside any pass of `gpu`, the context's:
    /// draws into the targets of the layer's draws of the frame
    /// ([`Draws::target`]), and then lends the layer the frame's commands
    /// where its draws asked for them ([`LendAt::BeforePasses`]).
    fn before_passes(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>);

    /// See [`Layer::hit`].
    fn hit(
        &self,
        region: &QueryRegion<'_>,
        feature: &dyn mln_style::feature::GeometryTileFeature,
        geometry: mln_style::feature::GeometryRef<'_>,
        feature_state: &mln_style::feature::FeatureState,
    ) -> Hit;

    /// See [`Layer::hit_frame`]: what `geometry`, in `view`'s logical pixels,
    /// hits of what the layer shows, over `ground` where the map has
    /// terrain. Nothing for a layer the last update wouldn't draw.
    fn hit_frame(
        &self,
        view: &View,
        geometry: &[ScreenCoordinate],
        ground: Option<&TerrainElevation>,
        hits: &mut Vec<Feature>,
    );

    /// Whether the layer draws in a pass and is visible.
    fn needs_rendering(&self) -> bool {
        !self.base().passes.is_empty() && self.base().style.base().visibility != VisibilityType::None
    }

    /// What the layer's last evaluation asked for: another frame on the next
    /// vsync, or when it changes next on its own.
    fn repaint(&self) -> Repaint {
        self.base().evaluation.repaint
    }

    /// Whether the layer draws at `zoom`. A minimum zoom of 0 is no
    /// minimum: the globe zooms below 0 toward the poles.
    fn supports_zoom(&self, zoom: f64) -> bool {
        let zoom_or_zero = if zoom < 0.0 { 0.0 } else { zoom };
        let style = self.base().style.base();
        style.min_zoom <= zoom_or_zero && zoom < style.max_zoom
    }

    /// Whether the frame draws the layer.
    fn is_renderable(&self) -> bool {
        self.base().is_renderable
    }

    /// What the layer's paint values depend on.
    fn style_dependencies(&self) -> Dependency {
        self.base().style_dependencies
    }
}

impl<L: Layer> RenderLayer for Hosted<L> {
    fn base(&self) -> &RenderLayerBase {
        &self.base
    }

    fn tile_order(&self) -> TileOrder {
        L::TILE_ORDER
    }

    fn restyle(&mut self, parameters: &TransitionParameters, style: &Arc<dyn ErasedLayerStyle>) {
        self.shaders_added = None;
        self.deferred_shaders_added = None;
        if L::RESTYLE_KEEPS_TILES {
            self.draws.clear();
            self.draws_dirty = true;
            self.prepared_epochs = None;
            self.tiles.reset_built();
        } else {
            self.retire_draws();
        }
        if let Some(recovered) = LayerStyle::recover(style) {
            self.values.style = recovered;
            self.base.style = Arc::clone(style);
        }
        self.transition(parameters);
    }

    fn transition(&mut self, parameters: &TransitionParameters) {
        let values = &mut self.values;
        let prior = std::mem::take(&mut values.transitioning);
        values.transitioning = L::Style::paint_for_evaluation(&values.style).transitioned(parameters, prior);
        self.base.style_dependencies =
            <L::Style as StyleLayerType>::PaintProperties::dependencies(&values.transitioning);
    }

    fn evaluate(&mut self, parameters: &PropertyEvaluationParameters) {
        let mut evaluated = self.values.evaluate(parameters, L::crossfades(&self.values));
        let mut evaluation =
            self.layer.evaluate(EvaluateCx { values: &self.values, parameters, evaluated: &mut evaluated });
        evaluation.blend = L::Style::layer_blend(&evaluated.paint);
        let changed = evaluation.changed;
        let passes = evaluation.passes();
        self.base.passes = passes;
        self.base.evaluation = evaluation;
        self.draws_dirty = true;
        evaluated.render_passes = passes;
        if !changed
            && Arc::ptr_eq(&self.values.style, &self.values.evaluated.style)
            && evaluated.paint == self.values.evaluated.paint
            && evaluated.crossfade == self.values.evaluated.crossfade
            && evaluated.render_passes == self.values.evaluated.render_passes
        {
            return;
        }
        self.values.set_evaluated(&mut self.base, evaluated);
        self.tiles.reset_built();
    }

    fn has_transition(&self) -> bool {
        <L::Style as StyleLayerType>::PaintProperties::has_transition(&self.values.transitioning)
    }

    fn uses_crossfade(&self) -> bool {
        L::crossfades(&self.values)
    }

    fn has_crossfade(&self) -> bool {
        L::crossfades(&self.values) && self.values.evaluated.crossfade.t != 1.0
    }

    fn update(&mut self, parameters: &mut LayerUpdateParameters<'_>) {
        let casts_shadow = self.casts_shadow();
        let Hosted {
            base,
            values,
            tiles: map,
            picked,
            draws_dirty,
            offscreen_eviction_epoch,
            retain_offscreen,
            frame_tiles: stored_frame_tiles,
            layer,
            ..
        } = self;
        *retain_offscreen = parameters.retain_offscreen;
        base.image_dependencies.clear();
        if !has_tiles::<L>() {
            if !parameters.retain_offscreen {
                map.clear_offscreen();
            }
            layer.update(
                UpdateCx { values, parameters, picked, draws_dirty, image_dependencies: &mut base.image_dependencies },
                &[],
            );
            return;
        }
        let start = parameters.found.len();
        let prev_passes = base.passes;
        base.passes = base.evaluation.passes();
        if !layer.wants_update(values) {
            let found_tiles = parameters.tiles(L::TILE_ORDER, casts_shadow).and_then(|(source_tiles, order)| {
                let tile_passes = source_tiles.find_found::<L>(order, &base.style.base().id, parameters.found)?;
                Some((source_tiles, tile_passes))
            });
            let Some((source_tiles, tile_passes)) = found_tiles else {
                base.found = start..start;
                if base.passes != prev_passes {
                    *draws_dirty = true;
                }
                if !map.is_empty() {
                    map.set_tiles_with_cache(std::iter::empty(), parameters.retain_offscreen);
                    *draws_dirty = true;
                } else if !parameters.retain_offscreen {
                    map.clear_offscreen();
                }
                prune_evicted_offscreen(map, parameters, offscreen_eviction_epoch);
                return;
            };
            base.found = start..parameters.found.len();
            base.passes |= tile_passes;
            if base.passes != prev_passes {
                *draws_dirty = true;
            }
            if map.set_tiles_with_cache(
                parameters.found[start..]
                    .iter()
                    .filter_map(|found| source_tiles.tile(found.tile).map(RenderTile::overscaled_tile_id)),
                parameters.retain_offscreen,
            ) {
                *draws_dirty = true;
            }
            prune_evicted_offscreen(map, parameters, offscreen_eviction_epoch);
            return;
        }
        let mut tiles: Vec<FrameTile<'_, L>> = recycle_empty(std::mem::take(stored_frame_tiles));
        if let Some((source_tiles, order)) = parameters.tiles(L::TILE_ORDER, casts_shadow) {
            source_tiles.find_into::<L>(order, &base.style.base().id, parameters.found, &mut tiles);
        }
        base.found = start..parameters.found.len();
        if tiles.is_empty() {
            if base.passes != prev_passes {
                *draws_dirty = true;
            }
            if !map.is_empty() {
                layer.update(
                    UpdateCx {
                        values,
                        parameters,
                        picked,
                        draws_dirty,
                        image_dependencies: &mut base.image_dependencies,
                    },
                    &[],
                );
                map.set_tiles_with_cache(std::iter::empty(), parameters.retain_offscreen);
                *draws_dirty = true;
            } else if !parameters.retain_offscreen {
                map.clear_offscreen();
            }
        } else {
            for data in tiles.iter().filter_map(|tile| tile.data()) {
                base.passes |= <L::Input as Find<L::Style>>::passes(data);
            }
            if base.passes != prev_passes {
                *draws_dirty = true;
            }
            layer.update(
                UpdateCx { values, parameters, picked, draws_dirty, image_dependencies: &mut base.image_dependencies },
                &tiles,
            );
            if map.set_tiles_with_cache(tiles.iter().map(|tile| tile.id()), parameters.retain_offscreen) {
                *draws_dirty = true;
            }
        }
        prune_evicted_offscreen(map, parameters, offscreen_eviction_epoch);
        *stored_frame_tiles = recycle_empty(tiles);
    }

    fn add_shaders(&mut self, res: Resources<'_>, env: ShaderEnv, deferred: bool, keys: &mut Vec<ShaderKey>) {
        let projection = if env.terrain && self.terrain().drapes() {
            ProjectionVariant::Mercator
        } else {
            ProjectionVariant::new(env.globe, env.terrain && self.terrain().stands())
        };
        if deferred {
            if self.shaders_added == Some((projection, env))
                || self.deferred_shaders_added == Some((projection, env))
                || (self.values.evaluated.render_passes.is_empty()
                    && !self.base.style_dependencies.intersects(Dependency::ZOOM))
            {
                return;
            }
            self.deferred_shaders_added = Some((projection, env));
        } else {
            if self.shaders_added == Some((projection, env)) || self.values.evaluated.render_passes.is_empty() {
                return;
            }
            self.shaders_added = Some((projection, env));
        }
        let Hosted { base, values, layer, .. } = self;
        layer.shaders(&mut ShadersCx { base, values, res, projection, env, keys });
    }

    fn update_draws(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        source: Option<FrameSourceTiles<'_>>,
        targets: &mut SharedTargets,
        stores: FrameStores<'_>,
    ) {
        if !has_tiles::<L>() {
            let stands = self.terrain().stands() && parameters.ground.is_some();
            self.use_projection_variant(ProjectionVariant::new(parameters.view().is_globe(), stands));
            // A layer that picks tiles draws those its update picked.
            if L::PICKS_TILES && self.tiles.set_tiles_with_cache(self.picked.iter().copied(), self.retain_offscreen) {
                self.draws_dirty = true;
            }
            if L::PICKS_TILES && self.tiles.is_empty() {
                self.remove_frame_draws();
            } else {
                self.draw(gpu, parameters, &[], &[], DrawsFor::Map(targets), stores);
            }
            return;
        }
        let Some((source, found)) =
            source.map(|source| (source, source.found(self.base.found.clone()))).filter(|(_, found)| !found.is_empty())
        else {
            self.remove_frame_draws();
            return;
        };
        let stands = self.terrain().stands() && parameters.ground.is_some();
        self.use_projection_variant(ProjectionVariant::new(parameters.view().is_globe(), stands));
        let mut tiles: Vec<FrameTile<'_, L>> = recycle_empty(std::mem::take(&mut self.frame_tiles));
        source.at_into::<L>(found, self.id(), &mut tiles);
        self.draw(gpu, parameters, &tiles, source.occluders(), DrawsFor::Map(targets), stores);
        self.frame_tiles = recycle_empty(tiles);
    }

    fn set_height_range(&mut self, range: Option<mln_style::range::Range<f32>>, under_volume: bool) {
        let writes_late_depth = range.is_some() && under_volume;
        if self.base.writes_late_depth != writes_late_depth {
            self.base.writes_late_depth = writes_late_depth;
            self.draws_dirty = true;
        }
        if self.base.raised != range.is_some() {
            self.retire_draws();
            self.shaders_added = None;
            self.deferred_shaders_added = None;
            self.base.raised = range.is_some();
        }
        self.base.elevation_bounds = range.map_or_default(|r| (r.min, r.max));
    }

    fn terrain(&self) -> OnTerrain {
        if self.base.raised { OnTerrain::Stands(GroundDepth::None) } else { L::TERRAIN }
    }

    fn draws_on_ground(&self) -> bool {
        self.terrain().stands() && self.base.evaluation.draws_on_ground
    }

    fn casts_shadow(&self) -> bool {
        self.base.evaluation.casts_shadow && (!L::DRAWS_HEIGHTS || self.base.raised)
    }

    fn geometry(&self) -> SceneGeometry {
        if L::VOLUME {
            SceneGeometry::Volume
        } else if self.base.raised {
            SceneGeometry::Raised
        } else {
            SceneGeometry::Planar
        }
    }

    fn routes(&self) -> bool {
        L::ROUTES && !self.base.raised
    }

    fn set_route(&mut self, route: Option<usize>) {
        if self.base.route != route {
            self.base.route = route;
            self.draws_dirty = true;
        }
    }

    fn is_routed(&self) -> bool {
        self.base.route.is_some()
    }

    fn lends_in_pass(&self) -> bool {
        self.base.is_renderable && self.draws.lends(LendAt::Pass)
    }

    fn surface_shading(&mut self, frame: &LayerFrame<'_>) -> Option<&mut dyn SurfaceShading> {
        self.layer.surface_shading(&self.values, frame)
    }

    fn found(&self) -> Option<Range<usize>> {
        has_tiles::<L>().then(|| self.base.found.clone())
    }

    fn update_drape_draws(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        source: Option<FrameSourceTiles<'_>>,
        drape: DrapeTile<'_>,
        draws: &mut Draws,
    ) {
        // Only a layer that drapes, or that draws onto the ground it stands
        // on, builds the code of its draws in a drape.
        if self.terrain().drapes() {
            // A drape is flat: the layer's draws are Mercator's.
            self.use_projection_variant(ProjectionVariant::Mercator);
        } else if !self.draws_on_ground() {
            debug_assert!(false, "a layer that doesn't drape in a drape");
            return;
        }
        if !has_tiles::<L>() {
            if L::PICKS_TILES {
                self.tiles.set_tiles(drape.tiles.iter().copied());
            }
            self.draw(gpu, parameters, &[], &[], DrawsFor::Drape(draws, &drape.tile), drape.stores);
            return;
        }
        let mut tiles: Vec<FrameTile<'_, L>> = recycle_empty(std::mem::take(&mut self.frame_tiles));
        let occluders: Vec<UnwrappedTileID> = match source {
            Some(source) => {
                let drape_id = drape.tile.to_unwrapped();
                source.overlapping_into::<L>(self.base.found.clone(), self.id(), drape_id, drape.globe, &mut tiles);
                if source.occluders().is_empty() {
                    Vec::new()
                } else {
                    source.overlapping_occluders(drape_id, drape.globe).collect()
                }
            }
            None => Vec::new(),
        };
        if tiles.is_empty() {
            draws.clear();
        } else {
            self.draw(gpu, parameters, &tiles, &occluders, DrawsFor::Drape(draws, &drape.tile), drape.stores);
        }
        self.frame_tiles = recycle_empty(tiles);
    }

    fn mark_changed(&mut self, changed: &ChangedBuckets) {
        if self.tiles.mark_changed(changed) {
            self.draws_dirty = true;
        }
    }

    fn handle_wrap_jump(&mut self, wrap_delta: i16) {
        self.tiles.shift_wraps(wrap_delta);
        self.draws_dirty = true;
    }

    fn set_renderable(&mut self, renderable: bool) {
        self.base.is_renderable = renderable;
        self.draws_dirty = true;
        self.prepared_epochs = None;
        if !renderable {
            self.base.image_dependencies.clear();
            self.tiles.clear_tiles();
            self.draws.clear();
            self.clip_occluders.clear();
        }
    }

    fn remove_all_draws(&mut self) {
        self.tiles.clear();
        if self.draws.is_started() {
            self.draws.clear();
        }
        self.draws_dirty = true;
        self.prepared_epochs = None;
        self.clip_occluders.clear();
        self.frame_tiles = Vec::new();
    }

    fn remove_frame_draws(&mut self) {
        self.draws.clear();
        self.draws_dirty = true;
        self.prepared_epochs = None;
        self.clip_occluders.clear();
    }

    fn clear_offscreen(&mut self) {
        self.tiles.clear_offscreen();
        self.draws.sweep_bindings();
    }

    fn main_group(&mut self) -> &mut Group {
        self.draws.main()
    }

    fn frame_draws(&self) -> Option<&Draws> {
        self.base.is_renderable.then_some(&self.draws)
    }

    fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context, clip_depth: Option<ClipLayerDepth>) {
        if self.base.is_renderable {
            self.draws.upload(gpu, context, clip_depth);
        }
    }

    fn render_shadows(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, far: bool) {
        if self.base.is_renderable {
            self.draws.render_shadows(gpu, parameters, far);
        }
    }

    fn render(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, order: DrawOrder, routed: bool) {
        let Hosted { base, draws, layer, .. } = self;
        if base.is_renderable && base.route.is_some() != routed {
            draws.skip(parameters, order);
        } else if base.is_renderable {
            let lends = draws.lends(LendAt::Pass) && parameters.pass_state.pass == Pass::Translucent;
            let mut lend_pass = |gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>| {
                lend(layer, gpu, parameters, LendAt::Pass);
            };
            draws.render(gpu, parameters, order, lends.then_some(&mut lend_pass));
        }
    }

    fn before_passes(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        if self.base.is_renderable {
            self.draws.render_targets(gpu, parameters);
            if self.draws.lends(LendAt::BeforePasses) {
                lend(&mut self.layer, gpu, parameters, LendAt::BeforePasses);
            }
        }
    }

    fn hit(
        &self,
        region: &QueryRegion<'_>,
        feature: &dyn mln_style::feature::GeometryTileFeature,
        geometry: mln_style::feature::GeometryRef<'_>,
        feature_state: &mln_style::feature::FeatureState,
    ) -> Hit {
        self.layer.hit(&self.values, region, feature, geometry, feature_state)
    }

    fn hit_frame(
        &self,
        view: &View,
        geometry: &[ScreenCoordinate],
        ground: Option<&TerrainElevation>,
        hits: &mut Vec<Feature>,
    ) {
        if self.base.is_renderable {
            let ground = ground.filter(|_| self.terrain() != OnTerrain::Flat);
            self.layer.hit_frame(&FrameQuery { values: &self.values, view, geometry, ground }, hits);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recycle_empty_reuses_heap_allocation_in_place() {
        let mut stored: Vec<&'static u64> = Vec::with_capacity(16);
        let ptr = stored.as_ptr() as usize;
        let cap = stored.capacity();

        let local = 42_u64;
        let mut borrowed: Vec<&u64> = recycle_empty(std::mem::take(&mut stored));
        assert_eq!(borrowed.as_ptr() as usize, ptr);
        assert_eq!(borrowed.capacity(), cap);
        borrowed.push(&local);

        stored = recycle_empty(borrowed);
        assert_eq!(stored.len(), 0);
        assert_eq!(stored.as_ptr() as usize, ptr);
        assert_eq!(stored.capacity(), cap);
    }
}
