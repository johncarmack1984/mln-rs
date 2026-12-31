//! A source's tiles, in its cover or its cache, and which of them each
//! update renders. `update_cover` is the pyramid update: the ideal and
//! prefetched covers of the view, the tiles that stand in for those that
//! haven't loaded, the cache, wrap jumps and fade holds.

mod cover;
mod query;

use std::sync::Arc;
use std::time::Duration;

use mln_style::collections::VecMap;
use mln_style::crs::{WorldBox, WorldMapping};
use mln_style::geo::{LatLngBounds, WrapMode};
use mln_style::property::value::PropertyValue;
use mln_style::range::Range;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::tile_id::CanonicalTileID;
use mln_style::time::Instant;
use mln_style::{Source, constants};

use self::cover::{
    CoverScratch, CoverTileStorage, DesiredCovers, fade_tiles, keeps_globe_base_level, refresh_if_stale_fallback,
};
use crate::camera::ApparentZoom;
use crate::draw::context::Context;
use crate::draw::dynamic_texture_atlas::DynamicTextureAtlas;
use crate::layer::feature_transform::SourceTransforms;
use crate::layer::layer_drawing::ChangedBuckets;
use crate::layer::layer_type::ErasedEvaluatedLayer;
use crate::layer::tile_layout::LayoutParams;
use crate::log_target;
use crate::map::MapMode;
use crate::source::erased::UpdateParts;
use crate::source::{Cover, MapSettings, TileKind};
use crate::tile::tile_range::TileRange;
use crate::tile::{DataTileID, OverscaledTileID, UnwrappedTileID};
use crate::tile_store::contents::Contents;
use crate::tile_store::dem;
use crate::tile_store::store::{SourceInfo, StoreContext};
use crate::tile_store::tile::{Tile, TileLoadOrder, TileNecessity};
use crate::tile_store::tile_cover::{
    TileCoverParameters, covering_zoom_level, globe_level_cover, terrain_tile_cover, tile_cover,
};
use crate::tile_store::tile_mask::TileMask;
use crate::tile_store::tile_mut::{TileMut, retire};
use crate::tile_store::tile_parameters::TileParameters;
use crate::tile_store::update_renderables::{CoverRequest, plan_cover};
use crate::tile_store::update_tile_masks::update_tile_masks;
use crate::worker::job::SourceStyle;

/// How many times the tiles in view the cache keeps, at least.
const VIEWS_CACHED: usize = 3;

/// Upper bound on the horizontal-FOV wedge multiplier applied to pitched views,
/// so narrow portrait viewports retain tiles across a full 360-degree orbit
/// without growing unboundedly on extreme aspect ratios.
const MAX_ORBIT_WEDGES: f64 = 20.0;

/// Cap on the view-derived tile cache size for pitched orbits.
const MAX_VIEW_CACHE_SIZE: usize = 256;

/// The coarsest zoom a source can start at and still have its whole first
/// level kept loaded on the globe: four tiles, no more than a view's prefetch
/// cover holds.
const GLOBE_BASE_LEVEL_MAX_ZOOM: u8 = 1;

/// The largest planet, as its radius over the viewport's longer side, whose
/// base level is kept loaded. Up to here that side spans about 29 degrees of
/// arc or more, so a fling across a few view widths reaches ground that no
/// tile loaded for the view covers.
const GLOBE_BASE_LEVEL_MAX_RADIUS: f64 = 2.0;

pub(crate) struct CoverUpdate<'a, 'p> {
    /// The source's visible layers, in style order.
    pub(crate) layers: &'a [Arc<dyn ErasedEvaluatedLayer>],
    /// Feature transforms attached to `layers` in this style version.
    pub(crate) transforms: &'a SourceTransforms,
    pub(crate) needs_rendering: bool,
    pub(crate) needs_relayout: bool,
    /// The DEM tiles that the terrain reads, of the terrain's source: they
    /// are kept loaded, with or without a layer, and render nothing.
    pub(crate) terrain_reads: &'a [DataTileID],
    /// Auxiliary geometry tiles kept loaded for feature transforms on other
    /// sources, with or without visible layers of their own.
    pub(crate) aux_reads: &'a [DataTileID],
    pub(crate) parameters: &'a TileParameters<'p>,
    pub(crate) style_source: &'a Source,
    /// What the source's origin said its tiles cover.
    pub(crate) cover: Cover,
}

pub(crate) struct Slot {
    pub(crate) tile: Tile,
    place: Place,
}

impl Slot {
    pub(crate) fn place(&self) -> Place {
        self.place
    }

    /// Moves the tile to `place`, whose order its requests take.
    fn set_place(&mut self, place: Place) {
        self.place = place;
        self.tile.load.set_order(place.order());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// `order` is `UNWANTED` until the cover retains the tile.
    Cover { order: TileLoadOrder },
    /// The cache lets go of the lowest `since` first.
    Cached { since: u64 },
}

impl Place {
    /// A cached tile's requests and jobs come after the cover's.
    pub(crate) fn order(self) -> TileLoadOrder {
        match self {
            Place::Cover { order } => order,
            Place::Cached { .. } => TileLoadOrder::UNWANTED,
        }
    }

    pub(crate) fn is_cached(self) -> bool {
        matches!(self, Place::Cached { .. })
    }
}

/// How many placements an entry the view leaves stays rendered for: the
/// first fades its symbols out and the second ends the fade.
const PLACEMENTS_HELD_FOR_FADE: u64 = 2;

/// A tile an update renders under one unwrapped id.
#[derive(Clone, Debug)]
struct Rendered {
    key: DataTileID,
    /// For an entry the view left, held so that its symbols fade out, how
    /// many placements had committed when it left.
    held_since: Option<u64>,
    /// Whether only the sun sees this tile; symbols may still fade out if
    /// `held_since` is set.
    shadow_only: bool,
    /// The time of the continuous update that started rendering the entry,
    /// since it last did, from which a layer that fades tiles in fades it.
    shown_since: Option<Instant>,
    /// Whether the tile draws a visible layer here.
    needs_rendering: bool,
    /// How the tile fades, while it does.
    fade: Option<TileFade>,
    /// The parts of the tile's extent drawn here.
    mask: TileMask,
}

/// How a raster tile that an update renders fades, for the layers that fade
/// tiles ([`Layer::tile_fade`](crate::layer::Layer::tile_fade)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileFade {
    /// The loaded tile above it, whose image it blends with: the tile it
    /// fades in from, or out to. `None` for a tile that fades in over what
    /// is under it.
    pub(crate) parent: Option<DataTileID>,
    /// How long the fade has run at the update's time: since the tile first
    /// showed, for one that fades in, or since the parent did.
    pub(crate) elapsed: Duration,
    /// Whether the tile fades in, rather than out to its parent, which
    /// replaces it.
    pub(crate) fade_in: bool,
}

impl Rendered {
    fn ideal(key: DataTileID) -> Self {
        Rendered {
            key,
            shadow_only: false,
            held_since: None,
            shown_since: None,
            needs_rendering: false,
            fade: None,
            mask: TileMask::Whole,
        }
    }

    fn is_held(&self) -> bool {
        self.held_since.is_some()
    }

    /// Held exclusively for symbol fade-out, not actively casting shadows.
    fn is_held_only(&self) -> bool {
        self.held_since.is_some() && !self.shadow_only
    }
}

pub(crate) struct RenderedTile<'a> {
    pub(crate) id: &'a UnwrappedTileID,
    pub(crate) tile: &'a Tile,
    /// Where the tile is among the source's tiles (`contents_at`).
    pub(crate) slot: usize,
    /// The entry is no longer ideal, and stays so that its symbols fade out.
    pub(crate) hold_for_fade: bool,
    pub(crate) shadow_only: bool,
    /// How the tile fades, while it does.
    pub(crate) fade: Option<TileFade>,
    /// The parts of the tile's extent drawn here.
    pub(crate) mask: &'a TileMask,
}

pub(crate) struct SourceTiles {
    pub(crate) info: SourceInfo,
    tiles: VecMap<DataTileID, Slot>,
    /// Stamps the tiles that enter the cache.
    cache_clock: u64,
    animated: Vec<crate::draw::identity::SimpleIdentity>,
    cache_size: usize,
    /// Peak view-derived cache size observed while pitched, preventing mid-orbit
    /// eviction when `ideal.len()` dips at shallower pitch or cardinal bearings.
    /// Cleared when pitch returns to zero, memory is reduced, or tiles clear.
    pitched_cache_high_water: usize,
    /// Number of tiles currently in `Place::Cached`.
    cached_count: usize,
    /// Whether the active world wraps horizontally across the antimeridian.
    world_wraps: bool,
    rendered: VecMap<UnwrappedTileID, Rendered>,
    /// Scratch space for the sunward extension of this update's cover.
    shadow_only: Vec<UnwrappedTileID>,
    /// Ideal regions whose search for a stand-in stopped without finding one,
    /// sorted by id, so coarser ancestors standing in for neighbors don't
    /// paint over them.
    occluders: Vec<UnwrappedTileID>,
    /// The subset of `occluders` that overlap a rendered ancestor of a
    /// geometry source, so clipped layers stencil them out.
    clip_occluders: Vec<UnwrappedTileID>,
    cache_enabled: bool,
    /// Incremented whenever a tile is removed from `tiles` (evicted or cleared),
    /// so layers with offscreen `TileMap` entries prune dead tiles in O(1) on
    /// steady-state frames.
    eviction_epoch: u64,
    last_subdivision_granularity: SubdivisionGranularitySetting,
    /// The highest `symbol-height-offset` seen since the tiles were last
    /// cleared, in meters. It doesn't fall when the tile that held it
    /// unloads, or the tile could not come back while its symbols show.
    max_content_elevation: f32,
    style: Option<Arc<SourceStyle>>,
    /// The live per-frame evaluated layers last synced into rendered tiles'
    /// `LayoutBuckets`, and their version for `GeometryContents::synced_style`.
    /// Kept separate from `style` so zoom-only constant paint updates still
    /// refresh rendered buckets on the main thread without invalidating the
    /// worker-side `SourceStyle`.
    evaluated_layers: Vec<Arc<dyn ErasedEvaluatedLayer>>,
    evaluated_version: u64,
    /// The source's bounds in the world square of a registered projection,
    /// with the mapping and the bounds it was found for.
    bounds_world_box: Option<(WorldMapping, LatLngBounds, WorldBox)>,
    /// The source-bounds tile range computed by the last cover update, used
    /// when resolving auxiliary tiles against this source.
    last_tile_range: Option<TileRange>,
    /// What each cover update builds, kept for the allocations.
    scratch: CoverScratch,
    /// The last update's ideal cover, inside the source's bounds, for the
    /// benchmarks' measure of what a frame shows (`crate::bench`).
    #[cfg(feature = "bench")]
    pub(crate) ideal: Vec<OverscaledTileID>,
}

impl SourceTiles {
    pub(crate) fn new(info: SourceInfo) -> Self {
        SourceTiles {
            info,
            tiles: VecMap::default(),
            cache_clock: 0,
            animated: Vec::new(),
            cache_size: 0,
            pitched_cache_high_water: 0,
            cached_count: 0,
            world_wraps: true,
            rendered: VecMap::default(),
            shadow_only: Vec::new(),
            occluders: Vec::new(),
            clip_occluders: Vec::new(),
            cache_enabled: true,
            eviction_epoch: 0,
            last_subdivision_granularity: SubdivisionGranularitySetting::none(),
            max_content_elevation: 0.0,
            style: None,
            evaluated_layers: Vec::new(),
            evaluated_version: 0,
            bounds_world_box: None,
            last_tile_range: None,
            scratch: CoverScratch::default(),
            #[cfg(feature = "bench")]
            ideal: Vec::new(),
        }
    }

    /// The tiles from `min_zoom` to `max_zoom` inside the source's `bounds`
    /// in `world`, caching the projected rectangle while the mapping and the
    /// bounds stay unchanged.
    fn tile_range(&mut self, world: &WorldMapping, bounds: &LatLngBounds, min_zoom: u8, max_zoom: u8) -> TileRange {
        let world_box = match &self.bounds_world_box {
            Some((mapping, kept, world_box)) if mapping == world && kept == bounds => *world_box,
            _ => {
                let world_box = world.lng_lat_box_to_world_box(bounds);
                self.bounds_world_box = Some((world.clone(), *bounds, world_box));
                world_box
            }
        };
        TileRange::from_world_box_for(world, &world_box, min_zoom, max_zoom)
    }

    pub(crate) fn tile(&self, id: &DataTileID) -> Option<&Tile> {
        self.tiles.get(id).map(|slot| &slot.tile)
    }

    /// The tile selected for this terrain read by the latest cover.
    pub(crate) fn terrain_read(&self, id: &DataTileID) -> Option<DataTileID> {
        self.scratch.plan.terrain.get(id).copied()
    }

    pub(crate) fn is_in_cover(&self, id: &DataTileID) -> bool {
        self.tiles.get(id).is_some_and(|slot| !slot.place.is_cached())
    }

    pub(crate) fn source_style_ref(&self) -> Option<&Arc<SourceStyle>> {
        self.style.as_ref()
    }

    /// Whether `canonical` lies within the source bounds computed by the last
    /// cover update (always `true` for unbounded sources).
    pub(crate) fn contains_in_bounds(&self, canonical: &CanonicalTileID) -> bool {
        self.last_tile_range.is_none_or(|range| range.contains(canonical))
    }

    /// Tile `id`, with where it is among the tiles (`contents_at`).
    pub(crate) fn tile_at(&self, id: &DataTileID) -> Option<(usize, &Tile)> {
        let slot = self.tiles.index_of(id)?;
        Some((slot, &self.tiles.get_index(slot)?.1.tile))
    }

    /// What tile `id` shows, which is at `slot` of the tiles if they haven't
    /// changed since `rendered` said so.
    pub(crate) fn contents_at(&self, id: &DataTileID, slot: Option<usize>) -> Option<&Contents> {
        match slot.and_then(|slot| self.tiles.get_index(slot)) {
            Some((key, slot)) if key == id => slot.tile.contents(),
            _ => self.tile(id)?.contents(),
        }
    }

    /// The index of tile `id` among the tiles, which is `slot` if they
    /// haven't changed since `rendered` said so.
    fn index_at(&self, id: &DataTileID, slot: Option<usize>) -> Option<usize> {
        match slot.filter(|&slot| self.tiles.get_index(slot).is_some_and(|(key, _)| key == id)) {
            Some(slot) => Some(slot),
            None => self.tiles.index_of(id),
        }
    }

    /// Readies the buckets of what tile `id` shows for the frame's draws,
    /// finding its atlas pages' textures in `atlas`.
    pub(crate) fn upload_at(
        &mut self,
        id: &DataTileID,
        slot: Option<usize>,
        atlas: &DynamicTextureAtlas,
        context: &mut Context,
    ) {
        let Some(index) = self.index_at(id, slot) else {
            return;
        };
        let Some((_, slot)) = self.tiles.get_index_mut(index) else {
            return;
        };
        if let Some(Contents::Geometry(geometry)) = slot.tile.contents_mut() {
            geometry.textures.resolve(atlas);
            if geometry.needs_upload() {
                geometry.bucket_geometry.sparse = self.info.sparse;
                geometry.upload(context);
            }
        }
    }

    /// Adds a new tile `id` to the cover, laid out with `params`, which its
    /// origin starts before it joins the tiles. `None` while the source has no
    /// origin.
    pub(crate) fn add_tile(&mut self, id: DataTileID, params: LayoutParams, store: &mut StoreContext) -> Option<()> {
        let mut tile = self.info.new_tile(id, params)?;
        let ((), installed) = TileMut::with(&mut self.info, &mut tile, store, TileMut::start);
        self.insert(tile);
        if installed {
            self.contents_installed(&id);
        }
        Some(())
    }

    /// Shifts the world-copy wraps of rendered entries and occluders by
    /// `wrap_delta` when the camera's longitude wraps across the antimeridian.
    /// Canonical tiles in `self.tiles` are wrap-free and stay untouched.
    ///
    /// The occluders move with the entries they are of: a source whose
    /// origin gives no cover, as one whose data is loading, draws with both
    /// as they were until its cover updates.
    ///
    /// The cover clamps root wraps tightly around the camera, so a wrap jump
    /// never overflows `i16` and shifting uniformly preserves sorted order.
    pub(crate) fn shift_rendered_wraps(&mut self, wrap_delta: i16) {
        self.rendered.map_keys_monotonic(|id| *id = id.shifted(wrap_delta));
        for id in self.occluders.iter_mut().chain(&mut self.clip_occluders) {
            *id = id.shifted(wrap_delta);
        }
    }
}

impl SourceTiles {
    pub(crate) fn slots(&self) -> impl Iterator<Item = &Slot> + '_ {
        self.tiles.values()
    }

    pub(crate) fn cover(&self) -> impl Iterator<Item = &Tile> + '_ {
        self.tiles.values().filter(|slot| !slot.place.is_cached()).map(|slot| &slot.tile)
    }

    pub(crate) fn insert(&mut self, tile: Tile) {
        tile.load.set_order(TileLoadOrder::UNWANTED);
        if let Some(old) =
            self.tiles.insert(tile.id, Slot { tile, place: Place::Cover { order: TileLoadOrder::UNWANTED } })
            && old.place.is_cached()
        {
            self.cached_count = self.cached_count.saturating_sub(1);
        }
    }

    #[must_use]
    pub(crate) fn is_loaded(&self) -> bool {
        self.cover().all(|tile| tile.is_complete() && tile.resources_settled())
    }

    /// Changes each tile whose slot `filter` picks through `f`, as `update`.
    pub(crate) fn update_each(
        &mut self,
        store: &mut StoreContext,
        filter: impl Fn(&Slot) -> bool,
        mut f: impl FnMut(&mut TileMut<'_>),
    ) {
        let SourceTiles { info, tiles, .. } = self;
        let mut installed = Vec::new();
        for slot in tiles.values_mut().filter(|slot| filter(slot)) {
            if TileMut::with(info, &mut slot.tile, store, &mut f).1 {
                installed.push(slot.tile.id);
            }
        }
        for id in installed {
            self.contents_installed(&id);
        }
    }

    /// Changes tile `id` through `f`: the only way to change its load, its
    /// pipeline and what it shows. A DEM tile that shows new contents trades
    /// borders with its neighbours.
    pub(crate) fn update<R>(
        &mut self,
        id: &DataTileID,
        store: &mut StoreContext,
        f: impl FnOnce(&mut TileMut<'_>) -> R,
    ) -> Option<R> {
        let SourceTiles { info, tiles, .. } = self;
        let (result, installed) = TileMut::with(info, &mut tiles.get_mut(id)?.tile, store, f);
        if installed {
            self.contents_installed(id);
        }
        Some(result)
    }

    fn contents_installed(&mut self, id: &DataTileID) {
        let dem = self.info.kind == TileKind::Dem;
        if !dem || !self.tile(id).is_some_and(Tile::is_renderable) {
            return;
        }
        // Out of its slot while it trades borders with the neighbours'.
        let Some(mut shown) = self.tiles.get_mut(id).and_then(|slot| slot.tile.shown.take()) else {
            return;
        };
        for (offset, neighbor) in dem::neighbors(*id, self.world_wraps) {
            if let Some(border) = self.tiles.get_mut(&neighbor).and_then(|slot| slot.tile.shown.as_mut()) {
                dem::backfill_pair(&mut shown.contents, &mut border.contents, offset);
            }
        }
        if let Some(slot) = self.tiles.get_mut(id) {
            slot.tile.shown = Some(shown);
        }
    }

    /// The continuous update's time, with how long the source's layers fade
    /// its tiles for, if they do: raster tiles, not under terrain, whose
    /// drapes keep what they drew.
    fn tile_fade(&self, update: &CoverUpdate<'_, '_>) -> Option<(Instant, Duration)> {
        let parameters = update.parameters;
        let now = parameters.time.filter(|_| self.info.kind == TileKind::Raster && parameters.terrain.is_none())?;
        let duration = update.layers.iter().map(|layer| layer.entry().tile_fade(layer)).max().unwrap_or_default();
        (!duration.is_zero()).then_some((now, duration))
    }

    pub(crate) fn update_cover(&mut self, update: &CoverUpdate<'_, '_>, ctx: &mut StoreContext) {
        let parameters = update.parameters;
        self.world_wraps = parameters.view.world().wraps();
        let subdivision_granularity = parameters.subdivision_granularity;
        let transforms_changed = self.style.as_ref().is_some_and(|prev| *prev.transforms != *update.transforms);
        let relayout =
            update.needs_relayout || transforms_changed || subdivision_granularity != self.last_subdivision_granularity;
        self.last_subdivision_granularity = subdivision_granularity;
        self.info.synchronous = update.cover.synchronous;

        if relayout {
            self.cache_clear(ctx);
            self.max_content_elevation = 0.0;
        }

        // Nothing renders or reads them: the cover's tiles go to the cache,
        // or go.
        if !update.needs_rendering && update.terrain_reads.is_empty() && update.aux_reads.is_empty() {
            self.release_cover_when_idle(relayout, ctx);
            return;
        }

        self.update_raster_pixels(update.layers, ctx);

        let fade = self.tile_fade(update);
        let desired = self.compute_desired_covers(update);
        self.last_tile_range = desired.tile_range;

        #[cfg(feature = "bench")]
        {
            self.ideal.clear();
            let inside =
                |id: &&OverscaledTileID| desired.tile_range.as_ref().is_none_or(|range| range.contains(&id.canonical));
            self.ideal.extend(desired.ideal.iter().filter(inside));
        }

        // A tile that failed in the cache goes before the cover could take it
        // back: there it would wait for a retry that may never come.
        self.cache_release_loading(ctx, |_| true);

        let mut scratch = std::mem::take(&mut self.scratch);
        self.apply_cover(update, &desired, relayout, fade, &mut scratch, ctx);
        self.reconcile_cache_and_stale_tiles(update, &desired, &mut scratch, relayout, ctx);
        self.update_rendered_layers_and_masks(update, relayout, ctx, &mut scratch);
        self.scratch = scratch;
    }

    fn release_cover_when_idle(&mut self, relayout: bool, ctx: &mut StoreContext) {
        let cover: Vec<DataTileID> = self.cover().map(|tile| tile.id).collect();
        for id in cover {
            if relayout {
                self.release(&id, ctx);
                continue;
            }
            // Optional, so that their expiry requests nothing; one that
            // hasn't loaded stops loading, and goes.
            self.set_necessity(&id, ctx, TileNecessity::Optional);
            if self.tile(&id).is_some_and(Tile::is_renderable) {
                self.cache_add_untrimmed(id, ctx);
            } else {
                self.release(&id, ctx);
            }
        }
        self.cache_trim(ctx);
        // So are the tiles that went on loading in the cache.
        self.cache_release_loading(ctx, |_| false);
        self.rendered.clear();
        self.occluders.clear();
        self.clip_occluders.clear();
        self.last_tile_range = None;
        #[cfg(feature = "bench")]
        self.ideal.clear();
    }

    fn compute_desired_covers(&mut self, update: &CoverUpdate<'_, '_>) -> DesiredCovers {
        let parameters = update.parameters;
        let view = parameters.view;
        let min_zoom = view
            .params()
            .projection
            .zoom_for_apparent(
                ApparentZoom::from_limit(parameters.min_zoom),
                view.center(WrapMode::Unwrapped).latitude(),
            )
            .as_f64();
        let zoom =
            mln_style::math::clamp_f64(view.zoom() + parameters.tile_lod_zoom_shift, min_zoom, parameters.max_zoom);

        let style_source = update.style_source;
        let zoom_range = update.cover.zoom_range;
        let tile_size = update.cover.tile_size;
        let info = update.cover;
        let overscaled_zoom = covering_zoom_level(zoom, info.round_zoom, tile_size);
        let mut tile_zoom: i32 = overscaled_zoom.max(0);
        let mut pan_zoom: i32 = i32::from(zoom_range.max);

        let source_prefetch_zoom_delta = style_source.common().prefetch_zoom_delta;
        let max_parent_tile_overscale_factor = style_source.common().max_overscale_factor;

        self.shadow_only.clear();
        let mut ideal_tiles: Vec<OverscaledTileID> = Vec::new();
        let mut pan_tiles: Vec<OverscaledTileID> = Vec::new();

        let requested_zoom = zoom + (constants::TILE_SIZE_D / f64::from(tile_size)).log2();
        let content = self.content_elevations(update.layers);
        let extended;
        let view = if f64::from(content.min) < view.params().min_content_elevation {
            extended = view.with_min_content_elevation(f64::from(content.min));
            &extended
        } else {
            view
        };
        let tile_cover_parameters = TileCoverParameters {
            zoom_tolerance: parameters.tile_lod_zoom_tolerance,
            requested_zoom: Some(requested_zoom),
            round_zoom: info.round_zoom,
            max_content_elevation: f64::from(content.max),
            // A raster tile's pixels stay inside it, and in tile mode the one
            // tile draws its neighbors' features from its buffer.
            content_overflows: self.info.kind == TileKind::Geometry && parameters.mode != MapMode::Tile,
            ..TileCoverParameters::new(view)
        };

        // While terrain draws, every source's cover holds the tiles under
        // raised ground, as the terrain's does. Only a source that cuts
        // overscaled tiles loads them at a deeper zoom.
        let cover = |parameters: &TileCoverParameters<'_>, z: u8, overscaled_z: Option<u8>| {
            let overscaled_z = overscaled_z.filter(|_| info.overscale);
            match update.parameters.terrain {
                Some(terrain) => terrain_tile_cover(parameters, z, zoom_range, overscaled_z, &terrain.ranges),
                None => tile_cover(parameters, z, zoom_range, overscaled_z),
            }
        };

        // A source that only the terrain reads covers nothing of the view.
        // Tiles near the camera can be finer than the nominal zoom, so a
        // view below the source's lowest zoom is covered too, and the cover
        // skips the tiles below that zoom one by one.
        if update.needs_rendering {
            let ideal_zoom: i32 = std::cmp::min(i32::from(zoom_range.max), tile_zoom);

            // Past the highest zoom level, draw that level's tiles larger.
            if !info.overscale {
                tile_zoom = ideal_zoom;
            }

            if parameters.mode == MapMode::Continuous && info.prefetch {
                // Lower zoom levels show something sooner, for some bandwidth.
                let prefetch_zoom_delta: u8 = source_prefetch_zoom_delta.unwrap_or(parameters.prefetch_zoom_delta);
                if prefetch_zoom_delta != 0 {
                    pan_zoom = std::cmp::max(tile_zoom - i32::from(prefetch_zoom_delta), i32::from(zoom_range.min));
                }

                if pan_zoom < ideal_zoom {
                    // The prefetch's level of detail falls off from its own,
                    // coarser zoom, using the same shifted/clamped zoom base as
                    // the ideal cover (clamped at `pan_zoom` when `min_zoom`
                    // bounds the prefetch zoom).
                    let pan_requested_zoom = f64::from(pan_zoom) + (requested_zoom - requested_zoom.floor());
                    let pan_parameters = TileCoverParameters {
                        requested_zoom: Some(pan_requested_zoom),
                        round_zoom: false,
                        ..tile_cover_parameters
                    };
                    pan_tiles = cover(&pan_parameters, pan_zoom as u8, None);
                }
            }

            ideal_tiles = if parameters.shadow_displacement != glam::DVec2::ZERO
                && self.info.kind == TileKind::Geometry
                && !view.is_globe()
                && ideal_zoom > 0
            {
                super::tile_cover::shadow_tile_cover(
                    &tile_cover_parameters,
                    ideal_zoom as u8,
                    zoom_range,
                    info.overscale.then_some(tile_zoom as u8),
                    parameters.terrain.map(|terrain| &terrain.ranges),
                    parameters.shadow_displacement,
                    &mut self.shadow_only,
                )
            } else {
                cover(&tile_cover_parameters, ideal_zoom as u8, Some(tile_zoom as u8))
            };

            // The globe cover leaves out the far side of the planet, so a
            // view turned there would find no parent to draw until its tiles
            // load. The source's whole first level stays loaded with the
            // prefetched tiles, ahead of them, and is drawn only where the
            // search for a loaded parent reaches it.
            if parameters.mode == MapMode::Continuous
                && info.prefetch
                && keeps_globe_base_level(parameters, zoom_range, tile_zoom, max_parent_tile_overscale_factor)
            {
                let mut base_tiles =
                    globe_level_cover(&tile_cover_parameters, zoom_range.min, zoom_range, Some(tile_zoom as u8));
                base_tiles.append(&mut pan_tiles);
                pan_tiles = base_tiles;
            }
            if parameters.mode == MapMode::Tile
                && !info.round_zoom
                && ideal_tiles.len() > 1
                && let Some(&first) = ideal_tiles.first()
            {
                tracing::warn!(
                    target: log_target::GENERAL,
                    count = ideal_tiles.len(),
                    tile = %first,
                    "The camera options cover several tiles, but Tile mode takes only one"
                );
                ideal_tiles = vec![first];
            }
        }

        // A cover gives a tile near the camera a zoom finer than the nominal
        // one where its size on screen calls for it, up to the source's
        // maximum.
        let tile_range = update
            .cover
            .bounds
            .as_ref()
            .map(|bounds| self.tile_range(parameters.view.world(), bounds, zoom_range.min, zoom_range.max));

        let coarse: Vec<DataTileID> = pan_tiles.into_iter().map(OverscaledTileID::data_id).collect();

        DesiredCovers { ideal: ideal_tiles, coarse, tile_range }
    }

    fn apply_cover(
        &mut self,
        update: &CoverUpdate<'_, '_>,
        desired: &DesiredCovers,
        relayout: bool,
        fade: Option<(Instant, Duration)>,
        scratch: &mut CoverScratch,
        ctx: &mut StoreContext,
    ) {
        let parameters = update.parameters;
        let style = self.source_style(update.layers, update.transforms, parameters);

        let request = CoverRequest {
            ideal: &desired.ideal,
            coarse: &desired.coarse,
            terrain_reads: update.terrain_reads,
            aux_reads: update.aux_reads,
            zoom_range: update.cover.zoom_range,
            max_parent_overscale_factor: update.style_source.common().max_overscale_factor,
            tile_range: desired.tile_range.as_ref(),
        };
        let is_globe = parameters.view.is_globe();
        let has_placing_layers = update.layers.iter().any(|layer| layer.entry().places());
        let commits = parameters.placement_commits;

        scratch.previously_rendered.clear();
        std::mem::swap(&mut self.rendered, &mut scratch.previously_rendered);
        scratch.relocated_prev.clear();
        scratch.newly_added.clear();
        scratch.wanted.set(
            desired
                .ideal
                .iter()
                .map(|id| id.data_id())
                .chain(desired.coarse.iter().copied())
                .chain(update.terrain_reads.iter().copied())
                .chain(update.aux_reads.iter().copied()),
        );

        // `CoverTileStorage` runs inline creation, non-downgrading necessity
        // hooks, and stale-version refreshes before returning tile statuses, so
        // `plan_cover` resolves the final cover and ancestor fallbacks in one
        // pass.
        {
            let mut storage = CoverTileStorage {
                source: self,
                ctx,
                style: &style,
                parameters,
                wanted: &scratch.wanted,
                newly_added: &mut scratch.newly_added,
            };
            plan_cover(&mut storage, &request, &mut scratch.plan);
        }

        self.occluders.clear();
        self.occluders.extend_from_slice(&scratch.plan.occluders);

        for (&id, &key) in &scratch.plan.rendered {
            let previous = scratch.previously_rendered.get(&id).filter(|previous| previous.key == key).or_else(|| {
                if !is_globe {
                    return None;
                }
                // On the globe a canonical tile occupies one wrap at a time;
                // when blending into or out of Mercator moves it to another
                // wrap, transfer its rendered state so it neither re-fades nor
                // holds the departed wrap for fade-out.
                let (&prev_id, prev) = scratch.previously_rendered.iter().find(|(prev_id, prev)| {
                    prev_id.canonical == id.canonical
                        && prev.key == key
                        && !scratch.plan.rendered.contains_key(prev_id)
                        && !scratch.relocated_prev.contains(prev_id)
                })?;
                scratch.relocated_prev.insert(prev_id);
                Some(prev)
            });
            // Fades start from the update that starts rendering the entry, and
            // keep their start time and fade-in parent while it stays rendered.
            let shown_since = previous.map_or(parameters.time, |previous| previous.shown_since);
            let fade = previous.and_then(|previous| previous.fade).filter(|fade| fade.fade_in);
            let shadow_only = desired.shadow_only(id, &self.shadow_only);
            self.rendered.insert(id, Rendered { shadow_only, shown_since, fade, ..Rendered::ideal(key) });
        }

        // An entry the view left stays, held, until enough placements have
        // committed since it left, when the source draws any placing layers.
        // A camera tile that moved into the sunward margin keeps its fade-out
        // lifetime independent of shadow residency.
        scratch.previously.clear();
        if has_placing_layers {
            scratch.previously.extend(
                scratch
                    .previously_rendered
                    .iter()
                    .filter(|(id, entry)| {
                        (!entry.shadow_only || entry.is_held())
                            && self.rendered.get(*id).is_none_or(|cur| cur.shadow_only)
                            && !scratch.relocated_prev.contains(id)
                    })
                    .map(|(&id, entry)| (id, entry.key, entry.held_since)),
            );
        }
        for &(unwrapped, key, held_since) in &scratch.previously {
            refresh_if_stale_fallback(self, &key, &scratch.wanted, ctx);
            let Some(tile) = self.tile(&key).filter(|tile| tile.is_renderable()) else {
                continue;
            };
            let held_since = held_since.unwrap_or(commits);
            if tile.fades_out() && commits < held_since + PLACEMENTS_HELD_FOR_FADE {
                if let Some(current) = self.rendered.get_mut(&unwrapped) {
                    if current.key == key {
                        current.held_since = Some(held_since);
                    }
                } else {
                    let entry = Rendered { held_since: Some(held_since), ..Rendered::ideal(key) };
                    // Optional, so that it requests nothing.
                    scratch.plan.retain_optional_tail(key);
                    self.rendered.insert(unwrapped, entry);
                }
            }
        }

        match fade {
            Some((now, duration)) => fade_tiles(self, now, duration, scratch, ctx),
            None => self.rendered.values_mut().for_each(|entry| entry.fade = None),
        }

        // Finalize retained tiles once per canonical tile: apply final merged
        // priority, any `Required -> Optional` downgrades, and relayout,
        // pixel-ratio and glyph style updates for tiles not already styled
        // on creation.
        // Every rendered, held, and fade tile was already refreshed before
        // entering `self.rendered`.
        for &(key, retained) in &scratch.plan.retained {
            if let Some(slot) = self.tiles.get_mut(&key).filter(|slot| !slot.place.is_cached()) {
                slot.set_place(Place::Cover { order: retained.order });
            } else {
                continue;
            }
            let already_styled = scratch.newly_added.contains(&key);
            self.update(&key, ctx, |tile| {
                tile.set_necessity(retained.necessity);
                if already_styled {
                    return;
                }
                // A new pixel ratio lays the tile out again, as do a new
                // glyphs URL and new font faces, whose glyphs its labels then
                // get, without the relayout that drops the cached tiles.
                let laid_out_otherwise = tile.tile().pipeline.layout().is_some_and(|layout| {
                    layout.params.pixel_ratio != parameters.pixel_ratio
                        || layout.style.as_ref().is_some_and(|laid| !laid.glyphs_as(&style))
                });
                if relayout || laid_out_otherwise {
                    tile.set_style(&style, parameters.pixel_ratio, parameters.subdivision_granularity);
                }
            });
        }
    }

    fn reconcile_cache_and_stale_tiles(
        &mut self,
        update: &CoverUpdate<'_, '_>,
        desired: &DesiredCovers,
        scratch: &mut CoverScratch,
        relayout: bool,
        ctx: &mut StoreContext,
    ) {
        let parameters = update.parameters;
        let tile_size = update.cover.tile_size;
        if self.cache_enabled {
            let size = parameters.view.size();
            // Add one tile per axis for grid-boundary straddling so narrow
            // portrait viewports retain enough zoom levels across zoom cycles.
            let width_tiles = f64::from(size.width) / f64::from(tile_size) + 1.0;
            let height_tiles = f64::from(size.height) / f64::from(tile_size) + 1.0;
            let conservative_cache_size =
                (width_tiles * height_tiles * (parameters.max_zoom - parameters.min_zoom + 1.0) * 0.5) as usize;
            // A tilted view sees farther along a narrower horizontal wedge; as
            // it orbits 360 degrees it visits a ring of tiles proportional to
            // `2π / hfov`. Hold the pitched high-water mark while tilted so
            // momentary dips in `ideal.len()` do not evict warm orbit tiles.
            let pitch = parameters.view.pitch().abs();
            let pitch_factor = 1.0 - pitch.cos();
            let orbit_views = if pitch_factor > 0.0 && size.width > 0 && size.height > 0 {
                let aspect = f64::from(size.width) / f64::from(size.height);
                let hfov = 2.0 * ((parameters.view.fov() * 0.5).tan() * aspect).atan();
                let wedges = if hfov > 0.0 {
                    (std::f64::consts::TAU / hfov).clamp(VIEWS_CACHED as f64, MAX_ORBIT_WEDGES)
                } else {
                    VIEWS_CACHED as f64
                };
                VIEWS_CACHED as f64 + pitch_factor * (wedges - VIEWS_CACHED as f64) * 0.75
            } else {
                VIEWS_CACHED as f64
            };
            let view_tiles = desired.ideal.len() + update.terrain_reads.len() + update.aux_reads.len();
            let view_cache_size = ((view_tiles as f64 * orbit_views).ceil() as usize).min(MAX_VIEW_CACHE_SIZE);
            let pitched_cache_size = if pitch > 0.0 {
                self.pitched_cache_high_water = self.pitched_cache_high_water.max(view_cache_size);
                self.pitched_cache_high_water
            } else {
                self.pitched_cache_high_water = 0;
                view_cache_size
            };
            self.cache_set_size(conservative_cache_size.max(pitched_cache_size), ctx);
        } else {
            self.pitched_cache_high_water = 0;
            self.cache_set_size(0, ctx);
        }

        // A tile that leaves the view while it loads goes on loading in the
        // cache while it is next to the view's tiles: a view that turns back
        // and forth needs the tiles at its corners for moments too short to
        // load them each time. A tile the view has left further behind, such
        // as one of a zoom level that a fast zoom passed, stops loading, since
        // it would hold up the requests and workers the view's tiles need. A
        // tile whose load failed isn't loading: it goes, and is requested
        // anew if the view comes back, rather than wait out a backoff.
        let CoverScratch { plan, wanted, stale, .. } = scratch;
        self.cache_release_loading(ctx, |id| wanted.is_near(id));

        // The cover's tiles that weren't retained go to the cache, or go.
        stale.clear();
        stale.extend(self.cover().map(|tile| tile.id).filter(|id| !plan.is_retained(id)));
        for &id in stale.iter() {
            let Some(tile) = self.tile(&id) else {
                continue;
            };
            let renderable = tile.is_renderable();
            let loading_near = tile.load.necessity() == TileNecessity::Required
                && !tile.load.is_failed_retrying()
                && wanted.is_near(&id);
            if relayout {
                self.release(&id, ctx);
            } else if renderable {
                self.set_necessity(&id, ctx, TileNecessity::Optional);
                self.cache_add_untrimmed(id, ctx);
            } else if loading_near {
                // Still loading, near the view: it keeps its necessity and
                // goes on loading in the cache.
                self.cache_add_untrimmed(id, ctx);
            } else {
                // A fallback that looked only in the cache, and found nothing
                // there, loads nothing: kept, it would only push the tiles
                // that the view needed out of the cache. A tile still loading
                // far from the view stops loading, and so does one that failed.
                self.set_necessity(&id, ctx, TileNecessity::Optional);
                self.release(&id, ctx);
            }
        }
        self.cache_trim(ctx);
    }

    fn update_rendered_layers_and_masks(
        &mut self,
        update: &CoverUpdate<'_, '_>,
        relayout_requested: bool,
        ctx: &mut StoreContext,
        scratch: &mut CoverScratch,
    ) {
        let layers = update.layers;
        let parameters = update.parameters;
        let world = parameters.view.world();
        let layers_changed = self.evaluated_layers.len() != layers.len()
            || self.evaluated_layers.iter().zip(layers).any(|(a, b)| !Arc::ptr_eq(a, b));
        if layers_changed {
            self.evaluated_layers.clear();
            self.evaluated_layers.extend(layers.iter().cloned());
            self.evaluated_version = self.evaluated_version.wrapping_add(1);
        }
        let style_version = Some(self.evaluated_version);
        let mut relayout: Vec<DataTileID> = Vec::new();
        let SourceTiles { tiles, rendered, info, .. } = self;
        let states = info.feature_state.current_states();
        for entry in rendered.values_mut() {
            entry.needs_rendering = false;
            let Some(Slot { tile, .. }) = tiles.get_mut(&entry.key) else {
                continue;
            };
            debug_assert!(tile.is_renderable());
            if !relayout_requested
                && !entry.is_held_only()
                && let Some(version) = style_version
                && let Some(Contents::Geometry(geometry)) = tile.contents()
                && let Some((synced, draws)) = geometry.synced_style
                && synced == version
            {
                entry.needs_rendering = draws;
                continue;
            }
            let place = crate::tile_store::contents::RepaintPlace {
                tile: &entry.key,
                world,
                states,
                transforms: update.transforms,
            };
            for layer_properties in layers {
                if entry.is_held_only() && !layer_properties.entry().fades_tiles() {
                    continue;
                }
                let updated = tile.layer_properties_updated(layer_properties, &place);
                entry.needs_rendering |= updated.draws;
                self.animated.extend(updated.animated);
                if updated.relayout {
                    relayout.push(entry.key);
                }
            }
            if !entry.is_held_only()
                && let Some(version) = style_version
                && let Some(Contents::Geometry(geometry)) = tile.contents_mut()
            {
                geometry.synced_style = Some((version, entry.needs_rendering));
            }
        }
        // A tile whose buckets couldn't write a layer's new values lays out
        // with them.
        if !relayout.is_empty() {
            let style = self.source_style(layers, update.transforms, parameters);
            for key in relayout {
                self.update(&key, ctx, |tile| {
                    tile.set_style(&style, parameters.pixel_ratio, parameters.subdivision_granularity);
                });
            }
        }

        let geometry = self.info.kind == TileKind::Geometry;
        if geometry {
            self.clip_occluders.clear();
            if !self.occluders.is_empty() && !self.rendered.is_empty() {
                for &occ in &self.occluders {
                    let has_rendered_ancestor = (0..occ.canonical.z).any(|z| {
                        self.rendered.contains_key(&UnwrappedTileID::with_wrap(occ.wrap, occ.canonical.scaled_to(z)))
                    });
                    if has_rendered_ancestor {
                        self.clip_occluders.push(occ);
                    }
                }
            }
            // A finer tile can replace part of a fallback on any source,
            // even while ordinary tiles load. At one zoom with no empty
            // descendants, every tile still has its initial whole mask.
            let mut zooms = self.rendered.iter().map(|(id, _)| id.canonical.z);
            if self.clip_occluders.is_empty() && zooms.next().is_none_or(|z| zooms.all(|other| other == z)) {
                return;
            }
        }
        // Every rendered tile that draws, every shown empty tile (204),
        // and every ideal region whose stand-in search came up empty
        // occludes coarser ancestors above it.
        let CoverScratch { mask_renderables, mask_occluders, mask_results, .. } = scratch;
        mask_renderables.clear();
        mask_occluders.clear();
        for (id, entry) in &self.rendered {
            // A shown vector tile owns its area even if it has no
            // features for the layer. A tile held only for symbols owns none.
            let shown = !entry.is_held_only() && entry.fade.is_none_or(|fade| fade.fade_in);
            let occludes = if geometry {
                shown
            } else {
                entry.needs_rendering
                    || (shown
                        && self
                            .tiles
                            .get(&entry.key)
                            .and_then(|slot| slot.tile.contents())
                            .is_some_and(|contents| matches!(contents, Contents::Empty)))
            };
            mask_renderables.push((*id, entry.needs_rendering && occludes));
            if occludes {
                mask_occluders.push(*id);
            }
        }
        if !self.occluders.is_empty() {
            mask_occluders.extend_from_slice(&self.occluders);
            mask_occluders.sort_unstable();
            mask_occluders.dedup();
        }
        update_tile_masks(mask_renderables, mask_occluders, mask_results);
        for (entry, mask) in self.rendered.values_mut().zip(mask_results.drain(..)) {
            entry.mask = mask;
        }
    }

    /// The highest content elevation (in meters) seen across this source's
    /// active layers and tiles.
    #[must_use]
    pub(crate) fn max_content_elevation(&self) -> f32 {
        self.max_content_elevation
    }

    /// Vertex heights affect only layers that draw them.
    pub(crate) fn height_range(&self, layer: &dyn ErasedEvaluatedLayer) -> Option<Range<f32>> {
        if self.info.height_ranges.is_empty() || !layer.entry().draws_heights() {
            return None;
        }
        self.info.height_ranges.get(&layer.style().base().source_layer).copied()
    }

    /// Raises the high-water mark of the content elevation, such as
    /// `symbol-height-offset` or `fill-extrusion-height`, to `layers`' and the
    /// cover's. Vertex heights have their own lifetime, as the source can
    /// replace them without a change to the style.
    fn content_elevations(&mut self, layers: &[Arc<dyn ErasedEvaluatedLayer>]) -> Range<f32> {
        let mut heights = Range::new(0.0_f32, 0.0_f32);
        let mut max = self.max_content_elevation;
        // Only the buckets know the heights of an expression.
        let mut expression_layers = Vec::new();
        for layer in layers {
            max = max.max(layer.evaluated_content_elevation());
            if let Some(range) = self.height_range(&**layer) {
                heights.min = heights.min.min(range.min);
                heights.max = heights.max.max(range.max);
            }
            match layer.style().content_elevation() {
                Some(PropertyValue::Constant(height_offset)) => max = max.max(*height_offset),
                Some(PropertyValue::Expression(_)) => expression_layers.push(layer.style()),
                Some(PropertyValue::Undefined) | None if layer.style().reports_bucket_elevation() => {
                    expression_layers.push(layer.style());
                }
                Some(PropertyValue::Undefined) | None => {}
            }
        }
        if !expression_layers.is_empty() {
            let contents = self.cover().filter_map(Tile::contents);
            for contents in contents {
                for layer in &expression_layers {
                    if let Some(bucket) = contents.bucket(*layer) {
                        max = max.max(bucket.max_elevation());
                    }
                }
            }
        }
        self.max_content_elevation = max;
        Range::new(heights.min, heights.max.max(max))
    }

    fn set_necessity(&mut self, id: &DataTileID, ctx: &mut StoreContext, necessity: TileNecessity) {
        self.update(id, ctx, |tile| tile.set_necessity(necessity));
    }

    pub(crate) fn release(&mut self, id: &DataTileID, ctx: &mut StoreContext) {
        if let Some(slot) = self.tiles.remove(id) {
            if slot.place.is_cached() {
                self.cached_count = self.cached_count.saturating_sub(1);
            }
            self.eviction_epoch = self.eviction_epoch.wrapping_add(1);
            retire(&self.info, slot.tile, ctx);
        }
    }

    /// Monotonic counter incremented whenever a tile is removed from this
    /// source's tile table.
    #[must_use]
    pub(crate) fn eviction_epoch(&self) -> u64 {
        self.eviction_epoch
    }

    /// Whether `id` is currently held in this source (either active or cached).
    #[must_use]
    pub(crate) fn contains_tile(&self, id: &DataTileID) -> bool {
        self.tiles.contains_key(id)
    }

    /// Lets go of cached tile `id`. One still loading is made optional
    /// first, so that a custom source hears its load stop.
    fn evict(&mut self, id: &DataTileID, ctx: &mut StoreContext) {
        if self.tile(id).is_some_and(|tile| !tile.is_renderable()) {
            self.set_necessity(id, ctx, TileNecessity::Optional);
        }
        self.release(id, ctx);
    }

    fn oldest_cached(&self) -> Option<DataTileID> {
        self.tiles
            .values()
            .filter_map(|slot| match slot.place {
                Place::Cached { since } => Some((since, slot.tile.id)),
                Place::Cover { .. } => None,
            })
            .min_by_key(|(since, _)| *since)
            .map(|(_, id)| id)
    }

    fn cache_trim(&mut self, ctx: &mut StoreContext) {
        if self.cached_count <= self.cache_size {
            return;
        }
        let excess = self.cached_count - self.cache_size;
        if excess == 1 {
            if let Some(oldest) = self.oldest_cached() {
                self.evict(&oldest, ctx);
            }
            return;
        }
        let mut cached: Vec<(u64, DataTileID)> = self
            .tiles
            .values()
            .filter_map(|slot| match slot.place {
                Place::Cached { since } => Some((since, slot.tile.id)),
                Place::Cover { .. } => None,
            })
            .collect();
        if cached.len() > excess {
            cached.select_nth_unstable_by_key(excess, |(since, _)| *since);
            cached.truncate(excess);
        }
        for (_, id) in cached {
            self.evict(&id, ctx);
        }
    }

    /// Moves cover tile `id` into the cache without trimming; the caller trims
    /// once after moving a batch of departing tiles.
    fn cache_add_untrimmed(&mut self, id: DataTileID, ctx: &mut StoreContext) {
        if self.cache_size == 0 {
            self.evict(&id, ctx);
            return;
        }
        let Some(slot) = self.tiles.get_mut(&id) else {
            return;
        };
        if !slot.place.is_cached() {
            self.cached_count += 1;
        }
        self.cache_clock += 1;
        slot.set_place(Place::Cached { since: self.cache_clock });
    }

    /// Moves cached tile `id` back into the cover, unless caching rules
    /// forbid using its data: then the tile goes, and one made anew holds its
    /// data back until it revalidates.
    fn cache_pop(&mut self, id: &DataTileID, ctx: &mut StoreContext) -> bool {
        let Some(slot) = self.tiles.get_mut(id).filter(|slot| slot.place.is_cached()) else {
            return false;
        };
        if !slot.tile.load.times.is_usable(crate::storage::chrono::now()) {
            self.evict(id, ctx);
            return false;
        }
        slot.set_place(Place::Cover { order: TileLoadOrder::UNWANTED });
        self.cached_count = self.cached_count.saturating_sub(1);
        true
    }

    fn cache_set_size(&mut self, size: usize, ctx: &mut StoreContext) {
        self.cache_size = size;
        self.cache_trim(ctx);
    }

    fn cache_clear(&mut self, ctx: &mut StoreContext) {
        let cached: Vec<DataTileID> =
            self.tiles.values().filter(|slot| slot.place.is_cached()).map(|slot| slot.tile.id).collect();
        for id in cached {
            self.evict(&id, ctx);
        }
    }

    /// Lets go of the cached tiles still loading that `keep` turns down, and
    /// of those whose load failed.
    fn cache_release_loading(&mut self, ctx: &mut StoreContext, keep: impl Fn(&DataTileID) -> bool) {
        let released: Vec<DataTileID> = self
            .tiles
            .values()
            .filter(|slot| {
                slot.place.is_cached()
                    && !slot.tile.is_renderable()
                    && (slot.tile.load.is_failed_retrying() || !keep(&slot.tile.id))
            })
            .map(|slot| slot.tile.id)
            .collect();
        for id in released {
            self.evict(&id, ctx);
        }
    }

    pub(crate) fn rendered(&self) -> impl Iterator<Item = RenderedTile<'_>> + '_ {
        self.rendered.iter().filter_map(|(id, entry)| {
            let slot = self.tiles.index_of(&entry.key)?;
            let tile = &self.tiles.get_index(slot)?.1.tile;
            Some(RenderedTile {
                id,
                tile,
                slot,
                hold_for_fade: entry.is_held(),
                shadow_only: entry.shadow_only,
                fade: entry.fade,
                mask: &entry.mask,
            })
        })
    }

    #[must_use]
    pub(crate) fn rendered_count(&self) -> usize {
        self.rendered.len()
    }

    /// Uncovered ideal regions of a geometry source that overlap a rendered
    /// ancestor, sorted by id, so clipped layers stencil them out.
    #[must_use]
    pub(crate) fn clip_occluders(&self) -> &[UnwrappedTileID] {
        &self.clip_occluders
    }

    /// Brings the rendered tiles' buckets up to date with the source's
    /// feature state, and adds the buckets whose vertex data that changed to
    /// `changed`.
    pub(crate) fn coalesce_feature_state(&mut self, changed: &mut ChangedBuckets) {
        let SourceTiles { info, tiles, rendered, .. } = self;
        for id in self.animated.drain(..) {
            changed.mark(id, crate::layer::layer_drawing::BucketChanges { paint: true, ..Default::default() });
        }
        info.feature_state.coalesce_changes(
            |apply| {
                for entry in rendered.values() {
                    if let Some(shown) = tiles.get_mut(&entry.key).and_then(|slot| slot.tile.shown.as_mut()) {
                        apply(shown);
                    }
                }
            },
            changed,
        );
    }

    pub(crate) fn set_cache_enabled(&mut self, enable: bool) {
        self.cache_enabled = enable;
    }

    pub(crate) fn reduce_memory_use(&mut self, ctx: &mut StoreContext) {
        self.pitched_cache_high_water = 0;
        self.cache_clear(ctx);
    }

    pub(crate) fn dump_debug_logs(&self) {
        for tile in self.cover() {
            tile.dump_debug_logs(self.info.kind);
        }
    }

    /// Has the raster tiles decode to texels in memory while a plugin layer,
    /// which reads them, draws the source. In the browser the tiles decoded
    /// without them load again once one does.
    fn update_raster_pixels(&mut self, layers: &[Arc<dyn ErasedEvaluatedLayer>], ctx: &mut StoreContext) {
        let pixels = self.info.kind == TileKind::Raster && layers.iter().any(|layer| layer.entry().dynamic().is_some());
        if pixels == self.info.raster_pixels {
            return;
        }
        self.info.raster_pixels = pixels;
        if pixels && cfg!(target_family = "wasm") {
            self.clear_all(ctx);
        }
    }

    /// The source's layout style: the last one while its layout-relevant
    /// values stay the same.
    fn source_style(
        &mut self,
        layers: &[Arc<dyn ErasedEvaluatedLayer>],
        transforms: &SourceTransforms,
        parameters: &TileParameters<'_>,
    ) -> Arc<SourceStyle> {
        let style = SourceStyle::resolve(
            self.style.as_ref(),
            layers,
            transforms,
            parameters.global_state.as_ref(),
            parameters.font_faces.as_ref(),
            parameters.glyph_url,
            parameters.view.world(),
        );
        if self.style.as_ref().is_none_or(|prev| !Arc::ptr_eq(prev, &style)) {
            self.style = Some(Arc::clone(&style));
        }
        style
    }

    /// Has the origin take in `source` as the style has it now, and keeps
    /// the cover it returns.
    pub(crate) fn update_origin(
        &mut self,
        source: &Source,
        ctx: &mut StoreContext,
        map: &MapSettings,
        needs_relayout: bool,
    ) -> Option<Cover> {
        self.world_wraps = map.world.wraps();
        let mut origin = self.info.origin.take()?;
        let cover = origin.update(UpdateParts { source, tiles: self, ctx, map, needs_relayout });
        self.info.origin = Some(origin);
        self.info.cover = cover;
        cover
    }

    pub(crate) fn clear_all(&mut self, ctx: &mut StoreContext) {
        self.info.data_version += 1;
        self.info.height_ranges.clear();
        self.max_content_elevation = 0.0;
        self.pitched_cache_high_water = 0;
        self.cached_count = 0;
        self.rendered.clear();
        self.occluders.clear();
        self.clip_occluders.clear();
        self.last_tile_range = None;
        let removed = std::mem::take(&mut self.tiles);
        if !removed.is_empty() {
            self.eviction_epoch = self.eviction_epoch.wrapping_add(1);
        }
        for (_, slot) in removed {
            retire(&self.info, slot.tile, ctx);
        }
    }

    /// Whether the last update held an entry the view left, which waits for
    /// placements to fade its symbols out, or for the next update to drop
    /// it once they have.
    #[must_use]
    pub(crate) fn has_fading_tiles(&self) -> bool {
        self.rendered.values().any(Rendered::is_held)
    }

    /// Whether a tile of the last update fades in or out.
    #[must_use]
    pub(crate) fn has_tile_fades(&self) -> bool {
        self.rendered.values().any(|entry| entry.fade.is_some())
    }
}
