//! The renderer's side of a style source: [`RenderSourceBase`] is shared across
//! all sources, and [`RenderSource`] dispatches between tile-backed sources
//! (whose tiles live in [`TileStore`]) and image sources.

use std::sync::Arc;

use glam::DVec2;
use mln_style::hash::HashMap;
use mln_style::{Source, sort};

use crate::draw::context::Context;
use crate::layer::feature_transform::SourceTransforms;
use crate::layer::layer_type::ErasedEvaluatedLayer;
use crate::registry::Registry;
use crate::render::paint_parameters::TransformParameters;
use crate::render::tile::{RenderFade, RenderTile, TileContent};
use crate::render::update_parameters::UpdateParameters;
use crate::source::render_image_source::RenderImageSource;
use crate::source::{Cover, MapSettings, Supplied};
use crate::tile::{DataTileID, OverscaledTileID, UnwrappedTileID};
use crate::tile_store::source_tiles::{CoverUpdate, SourceTiles};
use crate::tile_store::store::TileStore;
use crate::tile_store::tile_parameters::TileParameters;
use crate::worker::job::SourceKey;

/// A failed source has settled. Only a pending source needs another frame.
pub(crate) enum UploadStatus {
    Pending,
    Unchanged,
    Updated { rebound: bool },
    Failed(String),
}

pub(crate) struct RenderTileParameters<'a> {
    pub(crate) transform: &'a TransformParameters,
    /// Whether a layer of the frame draws the source's tiles in
    /// [`TileOrder::ByY`], which `update_render_tiles` then sorts them in.
    pub(crate) sort_by_y: bool,
}

/// What every render source has, whatever its type.
pub(crate) struct RenderSourceBase {
    pub(crate) style_source: Source,
    pub(crate) enabled: bool,
}

impl RenderSourceBase {
    pub(crate) fn new(style_source: Source) -> Self {
        RenderSourceBase { style_source, enabled: false }
    }
}

/// An order a layer draws its source's tiles in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileOrder {
    /// By tile id, without the tiles held for fade.
    ById,
    /// By opposite y position, so that the lower of two tiles' overlapping
    /// symbols draw over the higher's.
    ByY,
}

pub(crate) struct TileSource {
    base: RenderSourceBase,
    key: SourceKey,
    max_zoom: Option<u8>,
    /// Whether an update that needed relayout arrived while the origin had no
    /// cover; applied on the next update that produces a cover.
    relayout_pending: bool,
    /// Result of an earlier [`RenderSource::update_origin`] call in the same
    /// frame, consumed by [`RenderSource::update`] so the origin does not run
    /// twice.
    prepared_origin: Option<(Source, Option<Cover>)>,
    render_tiles: Vec<RenderTile>,
    order_by_id: Vec<usize>,
    with_casters: Vec<usize>,
    order_by_y: Vec<usize>,
}

impl TileSource {
    fn sort_by_y(&mut self, bearing: f64) {
        let tiles = &self.render_tiles;
        let rotation = DVec2::from_angle(bearing);
        let order = &mut self.order_by_y;
        order.extend(
            (0..tiles.len())
                .filter(|&i| !tiles[i].fade_parent_only && (!tiles[i].shadow_only || tiles[i].hold_for_fade())),
        );
        let unwrapped = |id: &UnwrappedTileID| {
            let x = f64::from(id.wrap) * 2.0f64.powi(i32::from(id.canonical.z)) + f64::from(id.canonical.x);
            rotation.rotate(DVec2::new(x, f64::from(id.canonical.y)))
        };
        sort::sort_indices_by(order, |a, b| {
            let (a, b) = (&tiles[a].id, &tiles[b].id);
            let pa = unwrapped(a);
            let pb = unwrapped(b);
            b.canonical.z.cmp(&a.canonical.z).then(pa.y.total_cmp(&pb.y)).then(pa.x.total_cmp(&pb.x))
        });
    }

    fn fade_parent(
        &mut self,
        source: &SourceTiles,
        parent: OverscaledTileID,
        parameters: &RenderTileParameters<'_>,
        tile_index: &mut HashMap<OverscaledTileID, usize>,
    ) -> Option<usize> {
        if let Some(&index) = tile_index.get(&parent) {
            return Some(index);
        }
        let (slot, tile) = source.tile_at(&parent.data_id())?;
        let mut render_tile = RenderTile::new(parent.to_unwrapped(), tile, slot, false);
        render_tile.fade_parent_only = true;
        render_tile.set_projection(parameters.transform);
        let index = self.render_tiles.len();
        self.render_tiles.push(render_tile);
        tile_index.insert(parent, index);
        Some(index)
    }
}

fn map_settings(
    mode: crate::map::MapMode,
    pixel_ratio: f32,
    view: &crate::camera::View,
    max_zoom: f64,
    file_source: Option<&Arc<dyn crate::storage::FileSource>>,
) -> MapSettings {
    MapSettings { mode, pixel_ratio, world: view.world().clone(), max_zoom, file_source: file_source.cloned() }
}

pub(crate) enum RenderSource {
    Tiles(TileSource),
    Image(RenderImageSource),
}

impl RenderSource {
    pub(crate) fn base(&self) -> &RenderSourceBase {
        match self {
            Self::Tiles(source) => &source.base,
            Self::Image(source) => &source.base,
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.base().enabled
    }

    pub(crate) fn is_loaded(&self, store: &TileStore) -> bool {
        match self {
            Self::Tiles(source) => store.source(source.key).is_none_or(SourceTiles::is_loaded),
            Self::Image(source) => source.is_loaded(),
        }
    }

    #[cfg(test)]
    pub(crate) fn update(
        &mut self,
        store: &mut TileStore,
        style_source: Source,
        layers: &[Arc<dyn ErasedEvaluatedLayer>],
        needs_rendering: bool,
        needs_relayout: bool,
        parameters: &TileParameters<'_>,
    ) {
        self.update_with_transforms(
            store,
            style_source,
            layers,
            &SourceTransforms::default(),
            &[],
            needs_rendering,
            needs_relayout,
            parameters,
        );
    }

    #[expect(clippy::too_many_arguments, reason = "source cover update inputs")]
    pub(crate) fn update_with_transforms(
        &mut self,
        store: &mut TileStore,
        style_source: Source,
        layers: &[Arc<dyn ErasedEvaluatedLayer>],
        transforms: &SourceTransforms,
        aux_reads: &[DataTileID],
        needs_rendering: bool,
        needs_relayout: bool,
        parameters: &TileParameters<'_>,
    ) {
        match self {
            Self::Tiles(ts) => {
                ts.base.style_source = style_source;
                ts.base.enabled = needs_rendering;
                let prepared = ts.prepared_origin.take();
                let Some((source, ctx)) = store.source_mut(ts.key) else {
                    return;
                };
                let needs_relayout = needs_relayout || std::mem::take(&mut ts.relayout_pending);
                let cover = match prepared {
                    Some((prepared_source, cover))
                        if !needs_relayout && Source::ptr_eq(&prepared_source, &ts.base.style_source) =>
                    {
                        cover
                    }
                    _ => {
                        let map = map_settings(
                            parameters.mode,
                            parameters.pixel_ratio,
                            parameters.view,
                            parameters.max_zoom,
                            parameters.file_source.as_ref(),
                        );
                        source.update_origin(&ts.base.style_source, ctx, &map, needs_relayout)
                    }
                };
                let Some(cover) = cover else {
                    ts.relayout_pending = needs_relayout;
                    return;
                };
                ts.max_zoom = Some(cover.zoom_range.max);
                let source_id = ts.base.style_source.id();
                let terrain_reads = parameters.terrain.filter(|terrain| terrain.source_id == source_id);
                let update = CoverUpdate {
                    layers,
                    transforms,
                    needs_rendering,
                    needs_relayout,
                    terrain_reads: terrain_reads.map_or(&[], |terrain| &terrain.dem_tiles),
                    aux_reads,
                    parameters,
                    style_source: &ts.base.style_source,
                    cover,
                };
                source.update_cover(&update, ctx);
            }
            Self::Image(source) => source.update(style_source, needs_rendering, parameters),
        }
    }

    /// Makes the source's render tiles of the frame.
    pub(crate) fn update_render_tiles(&mut self, store: &mut TileStore, parameters: &RenderTileParameters<'_>) {
        match self {
            Self::Tiles(ts) => {
                ts.render_tiles.clear();
                if let Some(source) = store.source(ts.key) {
                    ts.render_tiles.reserve(source.rendered_count());
                    let mut fades = Vec::new();
                    for rendered in source.rendered() {
                        let mut render_tile =
                            RenderTile::new(*rendered.id, rendered.tile, rendered.slot, rendered.hold_for_fade)
                                .with_mask(rendered.mask.clone());
                        render_tile.shadow_only = rendered.shadow_only;
                        render_tile.set_projection(parameters.transform);
                        if let Some(fade) = rendered.fade {
                            fades.push((ts.render_tiles.len(), fade));
                        }
                        ts.render_tiles.push(render_tile);
                    }
                    if !fades.is_empty() {
                        let mut tile_index: HashMap<OverscaledTileID, usize> = HashMap::default();
                        tile_index.reserve(ts.render_tiles.len());
                        for (i, tile) in ts.render_tiles.iter().enumerate() {
                            tile_index.entry(tile.overscaled_tile_id()).or_insert(i);
                        }
                        for (index, fade) in fades {
                            let wrap = ts.render_tiles.get(index).map_or(0, |tile| tile.id().wrap);
                            let parent = fade.parent.and_then(|parent| {
                                ts.fade_parent(source, parent.unwrap_to(wrap), parameters, &mut tile_index)
                            });
                            if let Some(tile) = ts.render_tiles.get_mut(index) {
                                tile.fade = Some(RenderFade { parent, elapsed: fade.elapsed, fade_in: fade.fade_in });
                            }
                        }
                    }
                }
                let tiles = &ts.render_tiles;
                ts.order_by_id.clear();
                ts.order_by_id.extend(
                    (0..tiles.len())
                        .filter(|&i| !tiles[i].hold_for_fade() && !tiles[i].fade_parent_only && !tiles[i].shadow_only),
                );
                ts.with_casters.clear();
                if tiles.iter().any(|tile| tile.shadow_only) {
                    ts.with_casters.extend((0..tiles.len()).filter(|&i| {
                        !tiles[i].fade_parent_only && (!tiles[i].hold_for_fade() || tiles[i].shadow_only)
                    }));
                }
                ts.order_by_y.clear();
                if parameters.sort_by_y {
                    ts.sort_by_y(-parameters.transform.view.bearing_rad());
                }
            }
            Self::Image(source) => source.update_render_tiles(parameters),
        }
    }

    /// Readies the buckets or image mesh the frame draws, before its layers
    /// make their draws, uploading their buffers through `context`.
    pub(crate) fn upload(
        &mut self,
        gpu: &mut dyn mln_gfx::gpu::Gpu,
        store: &mut TileStore,
        context: &mut Context,
    ) -> UploadStatus {
        match self {
            Self::Tiles(source) => {
                store.upload(source.key, &source.render_tiles, context);
                UploadStatus::Unchanged
            }
            Self::Image(source) => source.upload(gpu, context),
        }
    }

    /// Updates a dynamic frame bound to an image source; returns whether the
    /// frame changed.
    pub(crate) fn set_image_frame(&mut self, frame: Option<&Arc<crate::image::ImageFrame>>) -> bool {
        match self {
            Self::Tiles(_) => false,
            Self::Image(source) => source.set_frame(frame),
        }
    }

    /// Releases GPU-backed dynamic frames held by an image source.
    pub(crate) fn clear_gpu_frames(&mut self) {
        if let Self::Image(source) = self {
            source.clear_gpu_frames();
        }
    }

    /// Releases the render data from the last `update_render_tiles` while
    /// the source is disabled.
    pub(crate) fn release_render_data(&mut self) {
        match self {
            Self::Tiles(ts) => {
                ts.render_tiles.clear();
                ts.order_by_id.clear();
                ts.with_casters.clear();
                ts.order_by_y.clear();
            }
            Self::Image(source) => source.release_render_data(),
        }
    }

    /// The source's tiles in the tile store, for a source with tiles.
    pub(crate) fn tiles(&self) -> Option<SourceKey> {
        match self {
            Self::Tiles(source) => Some(source.key),
            Self::Image(_) => None,
        }
    }

    /// The source's current tile cover descriptor (prepared for this update if
    /// [`Self::update_origin`] ran, otherwise the last stored cover).
    pub(crate) fn cover(&self, store: &TileStore) -> Option<Cover> {
        match self {
            Self::Tiles(source) => source
                .prepared_origin
                .as_ref()
                .and_then(|(_, cover)| *cover)
                .or_else(|| store.source(source.key)?.info.cover),
            Self::Image(_) => None,
        }
    }

    /// The source's render tiles, as of the last `update_render_tiles`.
    pub(crate) fn render_tiles(&self) -> &[RenderTile] {
        match self {
            Self::Tiles(source) => &source.render_tiles,
            Self::Image(source) => source.render_tiles(),
        }
    }

    /// Uncovered ideal regions that overlap a rendered ancestor of a geometry
    /// source, sorted by id, so clipped layers stencil them out.
    pub(crate) fn clip_occluders<'a>(&'a self, sources: &'a HashMap<SourceKey, SourceTiles>) -> &'a [UnwrappedTileID] {
        match self {
            Self::Tiles(source) if source.base.enabled => {
                sources.get(&source.key).map_or(&[], SourceTiles::clip_occluders)
            }
            Self::Tiles(_) | Self::Image(_) => &[],
        }
    }

    /// The source's tiles in `order`, as indexes into `render_tiles`, as of
    /// the last `update_render_tiles`.
    pub(crate) fn tile_order(&self, order: TileOrder, casters: bool) -> &[usize] {
        match self {
            Self::Tiles(source) => match order {
                TileOrder::ById if casters && !source.with_casters.is_empty() => &source.with_casters,
                TileOrder::ById => &source.order_by_id,
                TileOrder::ByY => &source.order_by_y,
            },
            Self::Image(source) => source.tile_order(),
        }
    }

    /// Adds to `contents` what each of the source's render tiles shows, at
    /// its index, from `sources`.
    pub(crate) fn tile_contents<'a>(
        &'a self,
        sources: &'a HashMap<SourceKey, SourceTiles>,
        contents: &mut Vec<Option<TileContent<'a>>>,
    ) {
        match self {
            Self::Tiles(source) => {
                let tiles = sources.get(&source.key);
                let content_of = |tile: &RenderTile| tiles?.contents_at(&tile.data_id(), tile.slot());
                contents.extend(source.render_tiles.iter().map(|tile| content_of(tile).map(TileContent::Tile)));
            }
            Self::Image(source) => source.tile_contents(contents),
        }
    }

    /// Has the source's origin take in `style_source`, as `update` does
    /// first, so that its tiles' cover is of that version: for a source
    /// another part of the update reads before the sources update.
    pub(crate) fn update_origin(
        &mut self,
        store: &mut TileStore,
        style_source: &Source,
        parameters: &UpdateParameters,
    ) {
        if let Self::Tiles(ts) = self {
            let map = map_settings(
                parameters.mode,
                parameters.pixel_ratio,
                &parameters.view,
                parameters.max_zoom,
                parameters.file_source.as_ref(),
            );
            if let Some((source, ctx)) = store.source_mut(ts.key) {
                let cover = source.update_origin(style_source, ctx, &map, false);
                if let Some(cover) = cover {
                    ts.max_zoom = Some(cover.zoom_range.max);
                }
                ts.prepared_origin = Some((style_source.clone(), cover));
            }
        }
    }

    pub(crate) fn dump_debug_logs(&self) {
        if let Self::Image(source) = self {
            source.dump_debug_logs();
        }
    }

    pub(crate) fn max_zoom(&self) -> Option<u8> {
        match self {
            Self::Tiles(source) => source.max_zoom,
            Self::Image(_) => None,
        }
    }
}

/// Creates the render source of a style source through its type in
/// `registry`, whose tiles, if it has any, `store` keeps. `None` for a type
/// that the registry lacks, which breaks the contract that a map and its
/// renderer register the same types.
pub(crate) fn create(registry: &Registry, source: &Source, store: &mut TileStore) -> Option<RenderSource> {
    let info = source.info();
    let name = info.name();
    let render_source = registry.source_type(name).map(|source_type| match source_type.supply(source) {
        Supplied::Tiles(origin) => {
            let key = store.add_source(source.id().to_owned(), origin);
            RenderSource::Tiles(TileSource {
                base: RenderSourceBase::new(source.clone()),
                key,
                max_zoom: None,
                relayout_pending: false,
                prepared_origin: None,
                render_tiles: Vec::new(),
                order_by_id: Vec::new(),
                with_casters: Vec::new(),
                order_by_y: Vec::new(),
            })
        }
        Supplied::Image(image_of) => RenderSource::Image(RenderImageSource::new(source.clone(), image_of)),
    });
    debug_assert!(render_source.is_some(), "the renderer's registry has no source type '{name}'");
    render_source
}
