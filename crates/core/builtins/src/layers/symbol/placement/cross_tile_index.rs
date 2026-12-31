//! The cross-tile symbol index gives a label one id in every tile that has
//! it, so placement can fade it continuously as tiles of other zooms, newer
//! buckets or other wraps replace the ones that showed it.
//!
//! Each symbol layer has a [`LayerIndex`] of the tiles it places. A symbol
//! a bucket adds takes the id of a symbol already indexed when they:
//!
//! - are in the same tile (an earlier bucket), a parent tile or a child
//!   tile, from buckets with the same leader layer,
//! - have the same key (their text, or icon),
//! - and lie within one cell of each other on a grid of 256 cells per tile
//!   side at the coarser tile's zoom (2 to 4 px as the tile shows).
//!
//! The tiles are matched from the lowest zoom up, and each tile's symbols in
//! its bucket's order. Each id goes to at most one symbol per zoom, so two
//! symbols of a child never take one parent symbol's id. A symbol without a
//! match takes a new id. In an overscaled tile, symbols outside the viewport
//! take no id until a placement refreshes the tile's viewport with them in
//! view; each refresh gives up the ids of symbols that left the viewport while
//! symbols that stay in view keep theirs.
//!
//! The index runs in the frame's placement step, reading buckets immutably
//! ([`LaidBuckets`]) and writing per-world-copy ids into
//! [`SymbolPlacementState`].

use std::num::NonZeroU32;
use std::sync::Arc;

use glam::{I64Vec2, Vec2};
use mln_engine::camera::{TileProjector, View};
use mln_engine::draw::ground::TerrainElevation;
use mln_engine::placement::{LaidBuckets, SimpleIdentity};
use mln_engine::tile::OverscaledTileID;
use mln_style::constants::EXTENT;
use mln_style::geometry::Point;
use mln_style::hash::{HashMap, HashSet};
use mln_style::tile_id::CanonicalTileID;

use super::BucketPlacementData;
use super::state::SymbolPlacementState;
use crate::layers::symbol::bucket::SymbolBucket;
use crate::layers::symbol::instance::{SymbolInstance, SymbolInstancePools};
use crate::layers::symbol::projection::SymbolHeights;

/// What adding a layer to the index changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AddLayerResult {
    pub(crate) buckets_added: bool,
    pub(crate) buckets_removed: bool,
}

/// The index of every symbol layer the renderer places.
#[derive(Debug, Default)]
pub(crate) struct CrossTileSymbolIndex {
    layers: HashMap<String, LayerIndex>,
    /// Ids are unique across layers, and outlive [`reset`](Self::reset).
    ids: IdAllocator,
    /// The instance ids of the buckets a layer places, as `index_layer`
    /// collects them.
    current_bucket_ids: HashSet<u32>,
}

impl CrossTileSymbolIndex {
    /// Gives the symbols of new buckets the layer `id` places, `placed`, of
    /// `buckets`, their cross-tile ids in `bucket_states`, and forgets the
    /// buckets of the layer that are no longer live. When `live_bucket_ids` is
    /// `Some`, buckets still retained in that set (e.g. cached offscreen tiles)
    /// stay indexed instead of being dropped and re-indexed as they rotate out
    /// and back into the frustum. Already-indexed buckets keep their ids until
    /// [`update_layer_viewports`](Self::update_layer_viewports) runs before a
    /// placement. `ground` is the ground the symbols stand on, where terrain
    /// draws.
    #[expect(clippy::too_many_arguments, reason = "takes layer id, buckets, view, ground, states, and live set")]
    pub(crate) fn index_layer(
        &mut self,
        id: &str,
        placed: &[BucketPlacementData],
        view: &View,
        ground: Option<&TerrainElevation>,
        buckets: &dyn LaidBuckets,
        bucket_states: &mut HashMap<(SimpleIdentity, i16), SymbolPlacementState>,
        mut live_bucket_ids: Option<&mut HashSet<u32>>,
    ) -> AddLayerResult {
        let index = match self.layers.get_mut(id) {
            Some(index) => index,
            None => self.layers.entry(id.to_owned()).or_default(),
        };

        let track_current = live_bucket_ids.is_none();
        if track_current {
            self.current_bucket_ids.clear();
        }
        let mut buckets_added = false;
        for item in placed {
            // A bucket split by sort key indexes once, from its first range.
            if item.sort_key_range.is_some_and(|range| range.start != 0) {
                continue;
            }
            let Some(bucket_id) = buckets.id(&item.bucket) else {
                continue;
            };
            let Some(state) = bucket_states.get_mut(&(bucket_id, item.tile.id.wrap)) else {
                continue;
            };
            let tile = &item.tile;
            if state.bucket_instance_id != 0 && index.mark_existing(tile.overscaled_id, state.bucket_instance_id) {
                if track_current {
                    self.current_bucket_ids.insert(state.bucket_instance_id);
                }
                continue;
            }
            let Some(bucket) = buckets.get::<SymbolBucket>(&item.bucket) else {
                continue;
            };
            if state.bucket_instance_id == 0 {
                state.bucket_instance_id = mln_engine::placement::next_bucket_instance_id();
            }
            buckets_added |= index.add_bucket(tile.overscaled_id, bucket, state, &mut self.ids, || {
                (
                    TileProjector::with_data(view, &tile.id, tile.projection),
                    SymbolHeights::new(ground, tile.id, &bucket.layout),
                )
            });
            if let Some(live) = live_bucket_ids.as_deref_mut() {
                live.insert(state.bucket_instance_id);
            } else {
                self.current_bucket_ids.insert(state.bucket_instance_id);
            }
        }
        let live: &HashSet<u32> = live_bucket_ids.as_deref().unwrap_or(&self.current_bucket_ids);
        let buckets_removed = index.remove_stale_buckets(live);
        AddLayerResult { buckets_added, buckets_removed }
    }

    /// Refreshes viewport-scoped cross-tile ids for already-indexed overscaled
    /// buckets of layer `id` right before a placement runs.
    pub(crate) fn update_layer_viewports(
        &mut self,
        id: &str,
        placed: &[BucketPlacementData],
        view: &View,
        ground: Option<&TerrainElevation>,
        buckets: &dyn LaidBuckets,
        bucket_states: &mut HashMap<(SimpleIdentity, i16), SymbolPlacementState>,
    ) {
        let Some(index) = self.layers.get_mut(id) else {
            return;
        };
        for item in placed {
            if item.sort_key_range.is_some_and(|range| range.start != 0) {
                continue;
            }
            let tile = &item.tile;
            if tile.overscaled_id.overscale_factor() <= 1 {
                continue;
            }
            let Some(bucket_id) = buckets.id(&item.bucket) else {
                continue;
            };
            let Some(state) = bucket_states.get_mut(&(bucket_id, tile.id.wrap)) else {
                continue;
            };
            let Some(bucket) = buckets.get::<SymbolBucket>(&item.bucket) else {
                continue;
            };
            index.refresh_viewport(tile.overscaled_id, bucket, state, &mut self.ids, || {
                (
                    TileProjector::with_data(view, &tile.id, tile.projection),
                    SymbolHeights::new(ground, tile.id, &bucket.layout),
                )
            });
        }
    }

    /// Shifts every indexed tile's wrap by `wrap_delta` when the camera crosses
    /// the antimeridian so labels keep their cross-tile ids across the jump.
    pub(crate) fn handle_wrap_jump(&mut self, wrap_delta: i16) {
        for layer in self.layers.values_mut() {
            layer.handle_wrap_jump(wrap_delta);
        }
    }

    /// Forgets indexed buckets across every layer whose `bucket_instance_id`
    /// is not in `live`.
    pub(crate) fn remove_stale_buckets(&mut self, live: &HashSet<u32>) {
        for layer in self.layers.values_mut() {
            layer.remove_stale_buckets(live);
        }
    }

    /// How many tiles are currently indexed for layer `id`.
    #[cfg(test)]
    pub(crate) fn indexed_tile_count(&self, id: &str) -> usize {
        self.layers.get(id).map_or(0, |layer| layer.tiles.len())
    }

    /// Forgets the layers whose ids `keep` refuses.
    pub(crate) fn retain_layers(&mut self, mut keep: impl FnMut(&str) -> bool) {
        self.layers.retain(|id, _| keep(id));
    }

    /// Forgets every layer.
    pub(crate) fn reset(&mut self) {
        self.layers.clear();
    }
}

/// Hands out cross-tile ids, each new until the `u32`s wrap around.
#[derive(Debug, Default)]
pub(crate) struct IdAllocator {
    last: u32,
}

impl IdAllocator {
    fn allocate(&mut self) -> NonZeroU32 {
        self.last = self.last.wrapping_add(1);
        NonZeroU32::new(self.last).unwrap_or_else(|| {
            self.last = 1;
            NonZeroU32::MIN
        })
    }
}

/// One layer's indexed tiles.
#[derive(Debug, Default)]
pub(crate) struct LayerIndex {
    /// Sorted by tile, so by zoom first.
    tiles: Vec<TileIndex>,
    /// The ids the symbols of each zoom have, as `(zoom, id)`.
    used: HashSet<(u8, NonZeroU32)>,
}

impl LayerIndex {
    /// Moves the indexed tiles by `wrap_delta` world copies east when the
    /// camera wraps across the antimeridian, so that labels don't flash out
    /// and in. Uniformly shifting wraps preserves sorted tile order.
    fn handle_wrap_jump(&mut self, wrap_delta: i16) {
        for index in &mut self.tiles {
            index.tile = index.tile.shifted(wrap_delta);
        }
    }

    fn position(&self, tile: &OverscaledTileID) -> Result<usize, usize> {
        self.tiles.binary_search_by(|index| index.tile.cmp(tile))
    }

    /// Returns `true` if `bucket_instance_id` is already indexed for `tile`
    /// (rewrapping an existing entry across globe-to-Mercator wrap changes if
    /// needed), marking overscaled entries due for a viewport refresh on the
    /// next placement.
    fn mark_existing(&mut self, tile: OverscaledTileID, bucket_instance_id: u32) -> bool {
        let previous = match self.position(&tile) {
            Ok(at) => Some(at),
            // During globe-to-Mercator blending, individual tiles can change
            // wrap without a global wrap jump; `SymbolPlacement::prepare`
            // migrates their state (and `bucket_instance_id`), so rekey the
            // matching index entry here.
            Err(_) => self.rewrap(tile, bucket_instance_id),
        };
        if let Some(at) = previous
            && self.tiles[at].bucket_instance_id == bucket_instance_id
        {
            if tile.overscale_factor() > 1 {
                self.tiles[at].viewport_current = false;
            }
            return true;
        }
        false
    }

    /// Gives `bucket`'s symbols, in `tile`, their ids in `state`, and indexes
    /// them in place of the bucket indexed for `tile` before. Returns `false`
    /// immediately when `bucket` is already indexed for `tile` (deferring
    /// overscaled viewport refreshes to [`refresh_viewport`](Self::refresh_viewport)).
    fn add_bucket<'a>(
        &mut self,
        tile: OverscaledTileID,
        bucket: &SymbolBucket,
        state: &mut SymbolPlacementState,
        ids: &mut IdAllocator,
        viewport: impl FnOnce() -> (TileProjector<'a>, SymbolHeights<'a>),
    ) -> bool {
        if self.mark_existing(tile, state.bucket_instance_id) {
            return false;
        }
        if let Ok(at) = self.position(&tile) {
            // The new bucket replaces this one, and may take its ids. Its
            // symbols stay indexed until the new ones have matched them.
            for id in self.tiles[at].ids() {
                self.used.remove(&(tile.overscaled_z, id));
            }
        }

        if state.cross_tile_ids.len() != bucket.symbol_instances.len() {
            state.cross_tile_ids.resize(bucket.symbol_instances.len(), None);
        }
        let mut changed = false;
        // The symbols still without an id, in the bucket's order.
        let mut unmatched: Vec<usize> = Vec::with_capacity(bucket.symbol_instances.len());
        state.has_uninitialized_symbols = false;
        if tile.overscale_factor() > 1 {
            let (projector, heights) = viewport();
            for (i, symbol) in bucket.symbol_instances.iter().enumerate() {
                // An overscaled tile might be only partly in view: the symbols
                // out of view, where they stand, wait for a later viewport
                // refresh.
                if symbol_in_viewport(&projector, heights, symbol) {
                    unmatched.push(i);
                } else {
                    changed |= state.set_cross_tile_id(i, None);
                    state.has_uninitialized_symbols = true;
                }
            }
        } else {
            unmatched.extend(0..bucket.symbol_instances.len());
        }
        changed |= self.match_symbols(tile, bucket, state, unmatched, ids);
        if changed {
            state.cross_tile_ids_revision = state.cross_tile_ids_revision.wrapping_add(1);
        }
        self.store(tile, bucket, state);
        true
    }

    /// Refreshes the viewport-scoped ids of an already-indexed overscaled
    /// bucket for `tile`, skipping buckets whose viewport was already checked
    /// in the same frame's [`add_bucket`](Self::add_bucket). Returns whether
    /// any id changed.
    fn refresh_viewport<'a>(
        &mut self,
        tile: OverscaledTileID,
        bucket: &SymbolBucket,
        state: &mut SymbolPlacementState,
        ids: &mut IdAllocator,
        viewport: impl FnOnce() -> (TileProjector<'a>, SymbolHeights<'a>),
    ) -> bool {
        if tile.overscale_factor() <= 1 && !state.has_uninitialized_symbols {
            return false;
        }
        let Ok(at) = self.position(&tile) else {
            return false;
        };
        if self.tiles[at].bucket_instance_id != state.bucket_instance_id || self.tiles[at].viewport_current {
            return false;
        }
        let (projector, heights) = viewport();
        let changed = self.update_viewport(at, &projector, bucket, state, ids, heights);
        self.tiles[at].viewport_current = true;
        changed
    }

    /// Brings the ids of `bucket`, indexed already for `tile`, an
    /// overscaled tile with symbols out of view, to the view: a symbol that
    /// left it gives up its id, and one that came into it takes one, as a
    /// new bucket's symbols do. The symbols that stayed in view keep theirs,
    /// so a label doesn't fade out and in while the view pans over it.
    /// Returns whether an id changed; the index stays as it is if none did.
    fn update_viewport(
        &mut self,
        at: usize,
        projector: &TileProjector<'_>,
        bucket: &SymbolBucket,
        state: &mut SymbolPlacementState,
        ids: &mut IdAllocator,
        heights: SymbolHeights<'_>,
    ) -> bool {
        if state.cross_tile_ids.len() != bucket.symbol_instances.len() {
            state.cross_tile_ids.resize(bucket.symbol_instances.len(), None);
        }
        let tile = self.tiles[at].tile;
        // The symbols that came into view, in the bucket's order.
        let mut entered: Vec<usize> = Vec::new();
        let mut left = false;
        let mut out_of_view = false;
        for (i, symbol) in bucket.symbol_instances.iter().enumerate() {
            let in_view = symbol_in_viewport(projector, heights, symbol);
            out_of_view |= !in_view;
            match (state.cross_tile_id(i), in_view) {
                (Some(id), false) => {
                    self.used.remove(&(tile.overscaled_z, id));
                    state.set_cross_tile_id(i, None);
                    left = true;
                }
                (None, true) => entered.push(i),
                _ => {}
            }
        }
        state.has_uninitialized_symbols = out_of_view;
        if !left && entered.is_empty() {
            return false;
        }
        // Every symbol that came into view takes an id, so the ids changed.
        self.match_symbols(tile, bucket, state, entered, ids);
        state.cross_tile_ids_revision = state.cross_tile_ids_revision.wrapping_add(1);
        self.tiles[at].rebuild(bucket, state);
        true
    }

    /// Gives the symbols `unmatched` of `bucket`, in `tile`, the ids of
    /// their matches in the tiles indexed, from the lowest zoom up, or new
    /// ones. Returns whether that changed an id.
    fn match_symbols(
        &mut self,
        tile: OverscaledTileID,
        bucket: &SymbolBucket,
        state: &mut SymbolPlacementState,
        mut unmatched: Vec<usize>,
        ids: &mut IdAllocator,
    ) -> bool {
        let symbols = &bucket.symbol_instances;
        let mut changed = false;
        let Self { tiles, used } = self;
        for index in tiles.iter() {
            if unmatched.is_empty() {
                break;
            }
            let z = index.tile.overscaled_z;
            let related =
                if z > tile.overscaled_z { index.tile.is_child_of(&tile) } else { index.tile == tile.scaled_to(z) };
            if related && index.bucket_leader_id == bucket.bucket_leader_id {
                unmatched.retain(|&i| {
                    let Some(symbol) = symbols.get(i) else {
                        return false;
                    };
                    let key = bucket.symbol_instance_pools.key(symbol);
                    let id = index.find_match(key, symbol.anchor().point, tile.canonical, |id| {
                        used.insert((tile.overscaled_z, id))
                    });
                    changed |= id.is_some() && state.set_cross_tile_id(i, id);
                    id.is_none()
                });
            }
        }

        for i in unmatched {
            let id = ids.allocate();
            self.used.insert((tile.overscaled_z, id));
            changed |= state.set_cross_tile_id(i, Some(id));
        }
        changed
    }

    /// Indexes `bucket`'s symbols with ids for `tile`, in place of what was
    /// indexed for it.
    fn store(&mut self, tile: OverscaledTileID, bucket: &SymbolBucket, state: &SymbolPlacementState) {
        let index = TileIndex::new(tile, bucket, state);
        match self.position(&tile) {
            Ok(at) => {
                if let Some(slot) = self.tiles.get_mut(at) {
                    *slot = index;
                }
            }
            Err(at) => self.tiles.insert(at, index),
        }
    }

    /// Moves the index of the bucket `bucket_instance_id` at `tile`'s zoom
    /// and canonical tile, in another wrap, to `tile`, and returns where it
    /// is now.
    fn rewrap(&mut self, tile: OverscaledTileID, bucket_instance_id: u32) -> Option<usize> {
        let from = self.tiles.iter().position(|index| {
            index.bucket_instance_id == bucket_instance_id
                && index.tile.overscaled_z == tile.overscaled_z
                && index.tile.canonical == tile.canonical
        })?;
        let mut index = self.tiles.remove(from);
        index.tile = tile;
        let to = self.position(&tile).unwrap_or_else(|at| at);
        self.tiles.insert(to, index);
        Some(to)
    }

    /// Forgets the buckets not in `current`. Returns whether it forgot any.
    fn remove_stale_buckets(&mut self, current: &HashSet<u32>) -> bool {
        let before = self.tiles.len();
        let used = &mut self.used;
        self.tiles.retain(|index| {
            let current = current.contains(&index.bucket_instance_id);
            if !current {
                for id in index.ids() {
                    used.remove(&(index.tile.overscaled_z, id));
                }
            }
            current
        });
        self.tiles.len() != before
    }
}

/// Whether `symbol`'s anchor, standing at `heights`, is in the viewport as
/// [`is_in_viewport`] tells.
fn symbol_in_viewport(projector: &TileProjector<'_>, heights: SymbolHeights<'_>, symbol: &SymbolInstance) -> bool {
    let point = symbol.anchor().point;
    is_in_viewport(projector, point, heights.at(point, symbol.height_offset()))
}

/// Whether `point`, `elevation` meters above sea level, is in the viewport
/// or within a viewport's width or height of it, which covers the area of
/// the zoom below.
fn is_in_viewport(projector: &TileProjector<'_>, point: Vec2, elevation: f32) -> bool {
    const EDGE: f64 = 2.0;
    let projected =
        projector.project_as_drawn(&Point::new(f64::from(point.x), f64::from(point.y)), f64::from(elevation));
    let p = &projected.point;
    !projector.is_behind_camera_or_horizon(&projected) && p.x.abs() < EDGE && p.y.abs() < EDGE
}

/// The cell, on the grid of tiles at zoom `grid_z`, of `anchor` in `tile`.
/// The grid has 256 cells per tile side.
fn grid_cell(anchor: Vec2, tile: CanonicalTileID, grid_z: u8) -> I64Vec2 {
    let scale = 256.0 / f64::from(EXTENT) * 2f64.powi(i32::from(grid_z) - i32::from(tile.z));
    let extent = f64::from(EXTENT);
    let x = f64::from(tile.x) * extent + f64::from(anchor.x);
    let y = f64::from(tile.y) * extent + f64::from(anchor.y);
    I64Vec2::new((x * scale).floor() as i64, (y * scale).floor() as i64)
}

/// A bucket's symbols that have an id, in one tile.
#[derive(Clone, Debug)]
struct TileIndex {
    tile: OverscaledTileID,
    bucket_instance_id: u32,
    bucket_leader_id: Arc<str>,
    /// Whether this bucket's viewport-scoped ids were already evaluated for the
    /// current frame (by a fresh `add_bucket` or by `refresh_viewport`).
    viewport_current: bool,
    /// The keys of `symbols`, end to end, in one allocation rather than one
    /// each.
    keys: Vec<u8>,
    /// Sorted by key, and in the bucket's order among equal keys.
    symbols: Vec<IndexedSymbol>,
}

#[derive(Clone, Copy, Debug)]
struct IndexedSymbol {
    /// Where its key is in `keys`.
    key_start: u32,
    key_len: u32,
    id: NonZeroU32,
    /// Its cell on the tile's grid.
    cell: I64Vec2,
}

impl TileIndex {
    fn new(tile: OverscaledTileID, bucket: &SymbolBucket, state: &SymbolPlacementState) -> Self {
        let mut index = TileIndex {
            tile,
            bucket_instance_id: state.bucket_instance_id,
            bucket_leader_id: Arc::clone(&bucket.bucket_leader_id),
            viewport_current: true,
            keys: Vec::new(),
            symbols: Vec::new(),
        };
        index.rebuild(bucket, state);
        index
    }

    /// Reuse the same bucket's storage as symbols enter and leave the view.
    fn rebuild(&mut self, bucket: &SymbolBucket, state: &SymbolPlacementState) {
        let pools: &SymbolInstancePools = &bucket.symbol_instance_pools;
        let with_ids = || {
            bucket.symbol_instances.iter().enumerate().filter_map(|(i, symbol)| Some((symbol, state.cross_tile_id(i)?)))
        };
        let Self { tile, keys, symbols, .. } = self;
        keys.clear();
        symbols.clear();
        if symbols.capacity() == 0 {
            keys.reserve_exact(with_ids().map(|(symbol, _)| pools.key(symbol).len()).sum());
            symbols.reserve_exact(with_ids().count());
        }
        for (symbol, id) in with_ids() {
            let key = pools.key(symbol);
            symbols.push(IndexedSymbol {
                key_start: keys.len() as u32,
                key_len: key.len() as u32,
                id,
                cell: grid_cell(symbol.anchor().point, tile.canonical, tile.canonical.z),
            });
            keys.extend_from_slice(key);
        }
        // A stable sort, so symbols with one key stay in the bucket's order.
        symbols.sort_by(|a, b| key_of(keys, a).cmp(key_of(keys, b)));
    }

    fn ids(&self) -> impl Iterator<Item = NonZeroU32> + '_ {
        self.symbols.iter().map(|symbol| symbol.id)
    }

    /// The id of the first symbol here that matches a symbol with `key` at
    /// `anchor` in `tile` and that `claim` takes, which it does if no symbol
    /// at `tile`'s zoom has the id yet.
    fn find_match(
        &self,
        key: &[u8],
        anchor: Vec2,
        tile: CanonicalTileID,
        mut claim: impl FnMut(NonZeroU32) -> bool,
    ) -> Option<NonZeroU32> {
        let start = self.symbols.partition_point(|symbol| key_of(&self.keys, symbol) < key);
        let len = self.symbols[start..].partition_point(|symbol| key_of(&self.keys, symbol) == key);
        let candidates = &self.symbols[start..][..len];
        if candidates.is_empty() {
            return None;
        }
        // Match on the coarser tile's grid within one cell, so parent-after-child
        // matches symmetrically with child-after-parent.
        let grid_z = self.tile.canonical.z.min(tile.z);
        let shift = u32::from(self.tile.canonical.z - grid_z);
        let cell = grid_cell(anchor, tile, grid_z);
        candidates
            .iter()
            .find(|symbol| {
                let indexed = if shift < 64 {
                    I64Vec2::new(symbol.cell.x >> shift, symbol.cell.y >> shift)
                } else {
                    I64Vec2::ZERO
                };
                (indexed - cell).abs().max_element() <= 1 && claim(symbol.id)
            })
            .map(|symbol| symbol.id)
    }
}

/// The key of `symbol`, in its index's `keys`.
fn key_of<'a>(keys: &'a [u8], symbol: &IndexedSymbol) -> &'a [u8] {
    &keys[symbol.key_start as usize..][..symbol.key_len as usize]
}

#[cfg(test)]
pub(super) mod tests {
    use mln_engine::camera::ViewProjection;
    use mln_style::collections::VecMap;
    use mln_style::geo::UnwrappedLatLng;
    use mln_style::layers::symbol_layer_properties::SymbolLayoutProperties;
    use mln_style::property::stage::PossiblyEvaluated;
    use mln_style::property::value::PropertyValue;
    use mln_style::size::Size;

    use super::*;
    use crate::layers::symbol::anchor::Anchor;
    use crate::layers::symbol::bucket::{SymbolBucketStyle, SymbolLayoutFlags};
    use crate::layers::symbol::pool::PoolRange;

    /// A bucket and its placement state, numbered `bucket_instance_id`, of
    /// symbols at `(x, y)` with the text `key`.
    pub(crate) fn bucket(
        symbols: &[(f32, f32, &str)],
        bucket_instance_id: u32,
    ) -> (SymbolBucket, SymbolPlacementState) {
        let mut pools = SymbolInstancePools::default();
        let instances = symbols
            .iter()
            .map(|&(x, y, key)| SymbolInstance {
                anchor: Anchor::new(x, y, 0.0, Some(0)),
                key: PoolRange::extend(&mut pools.keys, key.bytes()),
                data_feature_index: 0,
                sort_index: 0,
                height_offset: 0.0,
                text: None,
                icon: None,
            })
            .collect();
        let bucket = SymbolBucket::new(
            SymbolBucketStyle {
                layout: Arc::new(SymbolLayoutProperties::<PossiblyEvaluated>::default()),
                paint_properties: &VecMap::new(),
                text_size: &PropertyValue::Constant(16.0),
                icon_size: &PropertyValue::Constant(1.0),
                zoom: 0.0,
                canonical: CanonicalTileID::new(0, 0, 0),
                tile_pixel_ratio: 1.0,
                leader_id: Arc::from("test"),
                source_layer_name: Arc::from(""),
                camera_filter: None,
            },
            SymbolLayoutFlags::default(),
            instances,
            pools,
            Vec::new(),
        );
        let mut state = SymbolPlacementState::new(&bucket);
        state.bucket_instance_id = bucket_instance_id;
        (bucket, state)
    }

    /// The cross-tile ids of `state`.
    fn ids_of(state: &SymbolPlacementState) -> Vec<Option<u32>> {
        state.cross_tile_ids.iter().map(|id| id.map(NonZeroU32::get)).collect()
    }

    fn camera_at(lat: f64, lon: f64, zoom: f64, globe: bool) -> View {
        let mut state = mln_engine::camera::TransformState::default();
        state.set_size(Size { width: 512, height: 512 });
        if globe {
            state.set_projection(ViewProjection::vertical_perspective());
        }
        state.set_lat_lng_zoom(&UnwrappedLatLng::new(lat, lon).expect("valid LatLng"), zoom);
        state.view().clone()
    }

    /// A layer's index and its ids, under a camera.
    struct Fixture {
        index: LayerIndex,
        ids: IdAllocator,
        camera: View,
    }

    impl Fixture {
        /// Only overscaled tiles check the viewport, so any camera does for
        /// the others.
        fn new() -> Self {
            Fixture {
                index: LayerIndex::default(),
                ids: IdAllocator::default(),
                camera: camera_at(0.0, 0.0, 0.0, false),
            }
        }

        /// Adds `bucket` for the tile `z/x/y`, whose ids it returns.
        fn add(
            &mut self,
            (z, x, y): (u8, u32, u32),
            (bucket, state): &mut (SymbolBucket, SymbolPlacementState),
        ) -> Vec<Option<u32>> {
            self.add_tile(OverscaledTileID::with_zxy(z, 0, z, x, y), bucket, state);
            ids_of(state)
        }

        fn add_tile(
            &mut self,
            tile: OverscaledTileID,
            bucket: &SymbolBucket,
            state: &mut SymbolPlacementState,
        ) -> bool {
            let camera = &self.camera;
            self.index.add_bucket(tile, bucket, state, &mut self.ids, || {
                (TileProjector::new(camera, &tile.to_unwrapped()), SymbolHeights::default())
            })
        }

        fn refresh_viewport(
            &mut self,
            tile: OverscaledTileID,
            bucket: &SymbolBucket,
            state: &mut SymbolPlacementState,
        ) -> bool {
            let camera = &self.camera;
            self.index.refresh_viewport(tile, bucket, state, &mut self.ids, || {
                (TileProjector::new(camera, &tile.to_unwrapped()), SymbolHeights::default())
            })
        }

        fn keep_only(&mut self, buckets: &[u32]) -> bool {
            self.index.remove_stale_buckets(&buckets.iter().copied().collect())
        }
    }

    #[test]
    fn symbols_take_the_ids_of_their_matches_in_parent_and_child_tiles() {
        let mut fixture = Fixture::new();
        let mut main = bucket(&[(1000.0, 1000.0, "Detroit"), (2000.0, 2000.0, "Toronto")], 1);
        assert_eq!(fixture.add((6, 8, 8), &mut main), [Some(1), Some(2)]);

        let mut child = bucket(
            &[
                (2000.0, 2000.0, "Detroit"),
                (2000.0, 2000.0, "Windsor"),
                (3000.0, 3000.0, "Toronto"),
                (4001.0, 4001.0, "Toronto"),
            ],
            2,
        );
        // Detroit matches, Windsor has another key, the first Toronto stands
        // elsewhere, and the second stands near enough.
        assert_eq!(fixture.add((7, 16, 16), &mut child), [Some(1), Some(3), Some(4), Some(2)]);

        let mut parent = bucket(&[(500.0, 500.0, "Detroit")], 3);
        assert_eq!(fixture.add((5, 4, 4), &mut parent), [Some(1)]);

        // Once the child is gone, its Windsor matches nothing.
        fixture.keep_only(&[1]);
        let mut grandchild = bucket(&[(4000.0, 4000.0, "Detroit"), (4000.0, 4000.0, "Windsor")], 4);
        assert_eq!(fixture.add((8, 32, 32), &mut grandchild), [Some(1), Some(5)]);
    }

    #[test]
    fn a_tile_moved_to_another_wrap_keeps_its_symbols() {
        // The globe moves a loaded tile to another wrap instead of loading it
        // again: its bucket keeps the ids.
        let mut fixture = Fixture::new();
        let (bucket, mut state) = bucket(&[(1000.0, 1000.0, "Detroit"), (2000.0, 2000.0, "Toronto")], 1);
        let tile = OverscaledTileID::with_zxy(0, 0, 0, 0, 0);
        assert!(fixture.add_tile(tile, &bucket, &mut state));
        assert_eq!(ids_of(&state), [Some(1), Some(2)]);

        assert!(!fixture.add_tile(tile.unwrap_to(1), &bucket, &mut state));
        assert_eq!(ids_of(&state), [Some(1), Some(2)]);
        assert!(!fixture.keep_only(&[1]));
    }

    #[test]
    fn a_bucket_added_again_takes_the_ids_of_the_tiles_indexed_since() {
        let mut fixture = Fixture::new();
        let mut main = bucket(&[(1000.0, 1000.0, "Detroit")], 1);
        assert_eq!(fixture.add((6, 8, 8), &mut main), [Some(1)]);
        fixture.keep_only(&[]);

        let mut child = bucket(&[(2000.0, 2000.0, "Detroit")], 2);
        assert_eq!(fixture.add((7, 16, 16), &mut child), [Some(2)]);
        assert_eq!(fixture.add((6, 8, 8), &mut main), [Some(2)]);
    }

    #[test]
    fn matching_symbols_take_each_id_once_within_a_tile() {
        // The same tile's next bucket, or a child's.
        for second_tile in [(6, 8, 8), (7, 16, 16)] {
            let mut fixture = Fixture::new();
            let mut first = bucket(&[(1000.0, 1000.0, ""), (1000.0, 1000.0, "")], 1);
            assert_eq!(fixture.add((6, 8, 8), &mut first), [Some(1), Some(2)]);
            let at = if second_tile.0 == 6 { 1000.0 } else { 2000.0 };
            let mut second = bucket(&[(at, at, ""), (at, at, ""), (at, at, "")], 2);
            assert_eq!(fixture.add(second_tile, &mut second), [Some(1), Some(2), Some(3)], "{second_tile:?}");
        }
    }

    #[test]
    fn symbols_off_the_screen_of_an_overscaled_tile_get_no_id() {
        // On the globe the anchors go through the sphere, not the tile matrix.
        for globe in [false, true] {
            let mut fixture = Fixture::new();
            let tile = OverscaledTileID::with_zxy(7, 0, 6, 18, 24);
            let (bucket, mut state) = bucket(&[(1000.0, 1000.0, "Washington"), (2000.0, 2000.0, "Richmond")], 1);
            fixture.camera = camera_at(60.0, 25.0, 7.0, globe);
            assert!(fixture.add_tile(tile, &bucket, &mut state));
            assert_eq!(ids_of(&state), [None, None], "globe {globe}");

            // Prepare skips viewport reindexing for already-indexed buckets;
            // placement refreshes the viewport right before placing.
            fixture.camera = camera_at(39.0, -76.0, 7.0, globe);
            assert!(!fixture.add_tile(tile, &bucket, &mut state), "globe {globe}");
            assert_eq!(ids_of(&state), [None, None], "globe {globe}");

            assert!(fixture.refresh_viewport(tile, &bucket, &mut state), "globe {globe}");
            assert_eq!(ids_of(&state), [Some(1), Some(2)], "globe {globe}");
        }
    }

    // Re-adding an already-indexed overscaled tile leaves its ids untouched
    // until a placement refreshes its viewport. Under the same camera that
    // changes nothing, and the index says so; a camera that leaves a symbol
    // and comes back gives it a new one. Placement keys symbols by their ids,
    // so the bucket's revision counts the changes.
    #[test]
    fn refreshing_viewport_revises_the_ids_only_when_they_change() {
        let mut fixture = Fixture::new();
        let tile = OverscaledTileID::with_zxy(7, 0, 6, 18, 24);
        let (bucket, mut state) = bucket(&[(1000.0, 1000.0, "Pittsburgh"), (8000.0, 8000.0, "Norfolk")], 1);
        let over = camera_at(40.5, -78.0, 7.0, false);
        let away = camera_at(60.0, 25.0, 7.0, false);
        let mut frame = |camera: &View, refresh: bool| {
            fixture.camera = camera.clone();
            let added = fixture.add_tile(tile, &bucket, &mut state);
            let refreshed = refresh && fixture.refresh_viewport(tile, &bucket, &mut state);
            (added || refreshed, ids_of(&state), state.cross_tile_ids_revision)
        };

        let (changed, ids, revision) = frame(&over, true);
        assert!(changed);
        assert_eq!(ids[1], None, "a symbol off the screen");
        assert_eq!(frame(&over, true), (false, ids.clone(), revision), "the same camera");

        // A non-placement frame only calls `add_tile`, leaving ids unchanged.
        assert_eq!(frame(&away, false), (false, ids.clone(), revision));

        assert_eq!(frame(&away, true), (true, vec![None, None], revision.wrapping_add(1)));
        assert!(!frame(&away, true).0, "the same camera, away");
        let (changed, back, back_revision) = frame(&over, true);
        assert!(changed);
        assert_ne!(back, ids, "a new id for the symbol the camera left");
        assert_ne!(back_revision, revision);
    }

    // As the view pans back and forth over an overscaled tile, a symbol
    // that stays in view keeps its id, one that comes into view takes one,
    // and one that leaves gives its id up — even after every symbol in the
    // bucket had entered view; placements between change nothing.
    #[test]
    fn panning_over_an_overscaled_tile_changes_only_the_ids_that_enter_or_leave_the_view() {
        let mut fixture = Fixture::new();
        let tile = OverscaledTileID::with_zxy(7, 0, 6, 18, 24);
        // Only Pittsburgh (west) and Norfolk (east), so at `middle` every
        // symbol in the bucket is in view and `has_uninitialized_symbols`
        // becomes false before panning back west.
        let (symbols, mut state) = bucket(&[(1000.0, 1000.0, "Pittsburgh"), (8000.0, 8000.0, "Norfolk")], 1);
        let west = camera_at(40.5, -78.0, 7.0, false);
        let middle = camera_at(38.5, -76.0, 7.0, false);
        let mut place_at = |camera: &View| {
            fixture.camera = camera.clone();
            let added = fixture.add_tile(tile, &symbols, &mut state);
            let refreshed = fixture.refresh_viewport(tile, &symbols, &mut state);
            (added || refreshed, ids_of(&state), state.has_uninitialized_symbols)
        };

        assert_eq!(place_at(&west), (true, vec![Some(1), None], true));
        assert_eq!(place_at(&west), (false, vec![Some(1), None], true), "a frame that moves nothing");
        assert_eq!(place_at(&middle), (true, vec![Some(1), Some(2)], false), "Norfolk comes into view");
        assert_eq!(place_at(&middle), (false, vec![Some(1), Some(2)], false));
        assert_eq!(place_at(&west), (true, vec![Some(1), None], true), "Norfolk leaves the view");
        assert_eq!(place_at(&west), (false, vec![Some(1), None], true));
        assert_eq!(place_at(&middle), (true, vec![Some(1), Some(3)], false), "Norfolk comes back");
    }

    // A parent arriving after a child matches symmetrically even when their
    // anchors are 1 parent cell (3 child cells) apart across a cell boundary.
    #[test]
    fn parent_arriving_after_child_matches_within_one_parent_cell() {
        let mut fixture = Fixture::new();
        // One grid cell at z=6 is 8192/256 = 32 tile units; at z=7, 16 z=6 units.
        // Parent anchor 1000.0 -> z=6 cell 31 (range [992, 1024)).
        // Child anchor 2096.0 -> z=7 cell 65 (z=6 cell 32, 1 parent cell away,
        // while 2096 vs 2000 is 3 child cells apart).
        let mut child = bucket(&[(2096.0, 2000.0, "Detroit")], 1);
        assert_eq!(fixture.add((7, 16, 16), &mut child), [Some(1)]);

        let mut parent = bucket(&[(1000.0, 1000.0, "Detroit")], 2);
        assert_eq!(fixture.add((6, 8, 8), &mut parent), [Some(1)]);
    }

    #[test]
    fn overscaled_tile_skips_symbols_behind_the_camera() {
        for globe in [false, true] {
            let mut state = mln_engine::camera::TransformState::default();
            state.set_size(Size { width: 512, height: 512 });
            state
                .set_limits(mln_engine::camera::CameraLimits {
                    max_pitch: mln_engine::camera::PitchLimit::Fixed(85.0),
                    ..mln_engine::camera::CameraLimits::default()
                })
                .unwrap();
            if globe {
                state.set_projection(ViewProjection::vertical_perspective());
            }
            let tile_id = OverscaledTileID::with_zxy(17, 0, 14, 8192, 8192);
            let n = std::f64::consts::PI * (1.0 - 2.0 * 8192.5 / 16384.0);
            let center = UnwrappedLatLng::new(n.sinh().atan().to_degrees(), 8192.5 / 16384.0 * 360.0 - 180.0).unwrap();
            state.set_lat_lng_zoom(&center, 17.5);
            state.set_pitch(85f64.to_radians());

            let projector = TileProjector::new(state.view(), &tile_id.to_unwrapped());
            let behind = projector.project_as_drawn(&Point::new(4096.0, 7500.0), 0.0);
            assert!(behind.signed_distance_from_camera < 0.0, "globe={globe}: {behind:?}");
            assert!(behind.point.x.abs() < 2.0 && behind.point.y.abs() < 2.0, "globe={globe}: {behind:?}");

            let mut fixture = Fixture::new();
            fixture.camera = state.view().clone();
            let (bucket, mut placed) = bucket(&[(4096.0, 4096.0, "center"), (4096.0, 7500.0, "behind")], 1);
            fixture.add_tile(tile_id, &bucket, &mut placed);

            assert_eq!(ids_of(&placed), [Some(1), None], "globe={globe}");
        }
    }
}
