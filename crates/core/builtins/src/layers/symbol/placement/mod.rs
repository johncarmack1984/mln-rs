//! The symbol layer type's part of placement ([`SymbolPlacement`]): which of
//! the frame's symbols show, each where its text and its icon collide with
//! none placed before it, and how they fade between placements.
//!
//! Each frame, the participant collects the buckets each symbol layer places,
//! or draws as another layer of its layout places them, and gives their
//! symbols their cross-tile ids (`cross_tile_index`). A placement places the
//! buckets of each layer (`symbol`; tile mode first places the symbols that
//! cross tile borders, `tile`), each as its bucket, tile and layer say
//! (`context`), its shapes projected into the collision index
//! (`collision`), and commits its results against the placement it
//! replaces. A symbol whose layer's filter reads the camera places only
//! where it passes in the view (`camera_filter`). The buckets' opacity and position vertices then follow it
//! (`vertices`).

mod camera_filter;
pub(crate) mod collision;
pub(crate) mod collision_feature;
mod context;
pub(crate) mod cross_tile_index;
pub(crate) mod state;
mod symbol;
mod tile;
mod vertices;

use std::num::NonZeroU32;
use std::sync::Arc;

use mln_engine::MapMode;
use mln_engine::camera::View;
use mln_engine::draw::ground::TerrainElevation;
use mln_engine::layer::{BucketChanges, EvaluatedLayer, FrameTile};
use mln_engine::placement::{
    BucketKey, CollectCx, CollisionGroup, CollisionIndex, CommitCx, LaidBuckets, PlaceCx, Placed, PlacedSymbolData,
    Placement, PlacingLayer, PrepareCx, Prepared, RetainedQueryData, Shape, SimpleIdentity, TestedShape, UpdateCx,
};
pub(crate) use mln_engine::placement::{OpacityState, PlacedTile};
use mln_engine::query::FeatureIndex;
use mln_style::hash::{HashMap, HashSet};
use mln_style::layer::{ErasedLayerStyle as _, LayerStyle};
use mln_style::layers::Symbol;
use mln_style::sort;
use mln_style::types::{SymbolAnchorType, TextWritingModeType, TranslateAnchorType};

use self::context::{BucketOptions, PlacementContext};
use self::cross_tile_index::CrossTileSymbolIndex;
use self::state::SymbolPlacementState;
use self::tile::TilePlacementState;
pub(crate) use self::vertices::PositionsStamp;
use self::vertices::{PositionsInputs, Shown};
use crate::layers::symbol::bucket::{SortKeyRange, SymbolBucket};
use crate::layers::symbol::layer::RenderSymbolLayer;
use crate::layers::symbol::projection::LinePlacerScratch;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct JointOpacityState {
    pub(crate) icon: OpacityState,
    pub(crate) text: OpacityState,
}

impl JointOpacityState {
    #[must_use]
    pub(crate) fn new(placed: JointPlacement) -> Self {
        JointOpacityState {
            icon: OpacityState::new(placed.icon, placed.skip_fade),
            text: OpacityState::new(placed.text, placed.skip_fade),
        }
    }

    #[must_use]
    pub(crate) fn from_prev(prev: &JointOpacityState, increment: f32, placed: JointPlacement) -> Self {
        JointOpacityState {
            icon: OpacityState::from_prev(prev.icon, increment, placed.icon),
            text: OpacityState::from_prev(prev.text, increment, placed.text),
        }
    }

    #[must_use]
    pub(crate) fn is_hidden(&self) -> bool {
        self.icon.is_hidden() && self.text.is_hidden()
    }

    fn is_settled(&self) -> bool {
        self.icon.is_settled() && self.text.is_settled()
    }
}

/// Where a label placed at a variable anchor is: the anchor and what its
/// shift is made from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VariableOffset {
    pub(crate) offset: [f32; 2],
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) anchor: SymbolAnchorType,
    pub(crate) text_box_scale: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JointPlacement {
    pub(crate) text: bool,
    pub(crate) icon: bool,
    /// Outside the viewport, but within the collision index's viewport
    /// padding of its edge. Because these symbols aren't onscreen yet, we can
    /// skip the "fade in" animation, and if a subsequent viewport change
    /// brings them into view, they'll be fully visible right away.
    pub(crate) skip_fade: bool,
    pub(crate) icon_offscreen: bool,
    pub(crate) text_offscreen: bool,
}

impl JointPlacement {
    pub(crate) const UNPLACED: JointPlacement =
        JointPlacement { text: false, icon: false, skip_fade: false, icon_offscreen: false, text_offscreen: false };

    #[must_use]
    pub(crate) fn placed(self) -> bool {
        self.text || self.icon
    }
}

/// A symbol layer's `*-translate` in pixels, which placement moves the
/// layer's symbols' collision geometry by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SymbolTranslate {
    pub(crate) offset: [f32; 2],
    pub(crate) anchor: TranslateAnchorType,
}

impl Default for SymbolTranslate {
    fn default() -> Self {
        SymbolTranslate { offset: [0.0, 0.0], anchor: TranslateAnchorType::Map }
    }
}

/// The translations of the text and of the icons of the layer of `values`,
/// as its evaluated paint properties set them.
pub(crate) fn symbol_translates(values: &EvaluatedLayer<Symbol>) -> (SymbolTranslate, SymbolTranslate) {
    let evaluated = &values.paint;
    let text_translate = SymbolTranslate {
        offset: *evaluated.text_translate.uniform(),
        anchor: *evaluated.text_translate_anchor.uniform(),
    };
    let icon_translate = SymbolTranslate {
        offset: *evaluated.icon_translate.uniform(),
        anchor: *evaluated.icon_translate_anchor.uniform(),
    };
    (text_translate, icon_translate)
}

/// A symbol bucket a layer places or draws, with its tile.
#[derive(Clone)]
pub(crate) struct BucketPlacementData {
    pub(crate) bucket: BucketKey,
    pub(crate) tile: PlacedTile,
    pub(crate) feature_index: Option<Arc<FeatureIndex>>,
    pub(crate) source_id: Arc<str>,
    pub(crate) sort_key_range: Option<SortKeyRange>,
    pub(crate) text_translate: SymbolTranslate,
    pub(crate) icon_translate: SymbolTranslate,
}

impl PartialEq for BucketPlacementData {
    fn eq(&self, other: &Self) -> bool {
        let BucketPlacementData {
            bucket,
            tile,
            feature_index,
            source_id,
            sort_key_range,
            text_translate,
            icon_translate,
        } = self;
        *bucket == other.bucket
            && *tile == other.tile
            && match (feature_index, &other.feature_index) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
            && *source_id == other.source_id
            && *sort_key_range == other.sort_key_range
            && *text_translate == other.text_translate
            && *icon_translate == other.icon_translate
    }
}

/// What the participant collected of one of the frame's symbol layers: the
/// buckets it places, and those another layer places and it draws.
#[derive(Clone)]
pub(crate) struct SymbolLayer {
    /// What the engine names the layer by.
    key: usize,
    style: Arc<LayerStyle<Symbol>>,
    /// The layer's source, which its buckets' placement data shares.
    source_id: Arc<str>,
    /// The buckets the layer places, in placement order.
    placement_data: Vec<BucketPlacementData>,
    /// The buckets another layer places and this layer draws.
    follower_data: Vec<BucketPlacementData>,
    /// Whether this layer's cross-tile index changed in the current frame.
    reindexed: bool,
}

impl SymbolLayer {
    fn id(&self) -> &str {
        &self.style.base().id
    }

    /// Adds `bucket`, `key`'s, of `tile`, to what the layer of `values`
    /// places: when the layer leads the bucket, to its placement data, with
    /// the tile's feature index, in order of sort key; otherwise to its
    /// follower data.
    pub(crate) fn add_bucket(
        &mut self,
        values: &EvaluatedLayer<Symbol>,
        tile: &PlacedTile,
        key: BucketKey,
        bucket: &SymbolBucket,
        feature_index: impl FnOnce() -> Option<Arc<FeatureIndex>>,
        (text_translate, icon_translate): (SymbolTranslate, SymbolTranslate),
    ) {
        let source = &values.style.base().source;
        if *self.source_id != **source {
            self.source_id = Arc::from(source.as_str());
        }
        let source_id = &self.source_id;
        let data = |feature_index, sort_key_range| BucketPlacementData {
            bucket: key,
            tile: *tile,
            feature_index,
            source_id: Arc::clone(source_id),
            sort_key_range,
            text_translate,
            icon_translate,
        };
        if *bucket.bucket_leader_id != *values.style.base().id {
            let data = data(None, None);
            self.follower_data.push(data);
            return;
        }
        // Only place this layer if it's the "group leader" for the bucket
        let feature_index = feature_index();

        if bucket.sort_key_ranges.is_empty() {
            let data = data(feature_index, None);
            self.placement_data.push(data);
            return;
        }
        for sort_key_range in &bucket.sort_key_ranges {
            let layer_data = data(feature_index.clone(), Some(*sort_key_range));
            if self
                .placement_data
                .last()
                .is_none_or(|last| last.sort_key_range.is_some_and(|last| last.sort_key <= sort_key_range.sort_key))
            {
                // Already in order, as ranges with a constant sort key always are.
                self.placement_data.push(layer_data);
                continue;
            }
            // After every range of a sort key no greater, as ranges of
            // equal keys keep their order.
            let sort_position = self.placement_data.partition_point(|lhs| {
                lhs.sort_key_range.is_none_or(|lhs| {
                    sort_key_range.sort_key.partial_cmp(&lhs.sort_key) != Some(std::cmp::Ordering::Less)
                })
            });
            self.placement_data.insert(sort_position, layer_data);
        }
    }
}

/// A bucket a placement places.
#[derive(Clone, PartialEq)]
struct PlacedBucket {
    /// The position of the bucket's layer among the layers placed, topmost
    /// first: a symbol shows once per layer, from the first of its layer's
    /// buckets that has it.
    layer: usize,
    bucket_id: SimpleIdentity,
    instance_id: u32,
    cross_tile_ids_revision: u32,
    data: BucketPlacementData,
}

/// What a placement placed of the symbols, by cross-tile id: which show, at
/// what opacity, and where labels at variable anchors or in either writing
/// mode went.
#[derive(Default)]
pub(crate) struct Symbols {
    text_line_orientations: super::projection::LineOrientations,
    icon_line_orientations: super::projection::LineOrientations,
    placements: HashMap<NonZeroU32, JointPlacement>,
    opacities: HashMap<NonZeroU32, JointOpacityState>,
    variable_offsets: HashMap<NonZeroU32, VariableOffset>,
    placed_orientations: HashMap<NonZeroU32, TextWritingModeType>,
}

impl Symbols {
    /// Forgets every symbol, and keeps the allocations.
    fn clear(&mut self) {
        let Symbols {
            text_line_orientations,
            icon_line_orientations,
            placements,
            opacities,
            variable_offsets,
            placed_orientations,
        } = self;
        text_line_orientations.clear();
        icon_line_orientations.clear();
        placements.clear();
        opacities.clear();
        variable_offsets.clear();
        placed_orientations.clear();
    }

    pub(crate) fn symbol_placement(&self, id: Option<NonZeroU32>) -> Option<&JointPlacement> {
        self.placements.get(&id?)
    }

    /// Makes the placement's opacities the symbols', fading them on by
    /// `increment` from `prev`'s, and says what changed.
    fn continuous_commit(&mut self, prev: &Symbols, increment: f32) -> Placed {
        let mut placement_changed = false;

        // The symbols placed now fade on from where they were.
        for (id, &placement) in &self.placements {
            let opacity = if let Some(prev_opacity) = prev.opacities.get(id) {
                placement_changed |=
                    placement.icon != prev_opacity.icon.placed || placement.text != prev_opacity.text.placed;
                JointOpacityState::from_prev(prev_opacity, increment, placement)
            } else {
                placement_changed |= placement.icon || placement.text;
                JointOpacityState::new(placement)
            };
            self.opacities.insert(*id, opacity);
        }

        // Those not placed now fade out, until they are hidden.
        for (id, prev_opacity) in &prev.opacities {
            if !self.opacities.contains_key(id) {
                let opacity = JointOpacityState::from_prev(prev_opacity, increment, JointPlacement::UNPLACED);
                if !opacity.is_hidden() {
                    self.opacities.insert(*id, opacity);
                    placement_changed |= prev_opacity.icon.placed || prev_opacity.text.placed;
                }
            }
        }

        // A symbol still showing keeps where it was.
        let showing = |opacities: &HashMap<NonZeroU32, JointOpacityState>, id| {
            opacities.get(id).is_some_and(|opacity| !opacity.is_hidden())
        };
        for (id, offset) in &prev.variable_offsets {
            if !self.variable_offsets.contains_key(id) && showing(&self.opacities, id) {
                self.variable_offsets.insert(*id, *offset);
            }
        }
        for (id, orientation) in &prev.placed_orientations {
            if !self.placed_orientations.contains_key(id) && showing(&self.opacities, id) {
                self.placed_orientations.insert(*id, *orientation);
            }
        }

        Placed { changed: placement_changed, settled: self.opacities.values().all(JointOpacityState::is_settled) }
    }

    fn static_commit(&mut self) {
        for (id, placement) in &self.placements {
            self.opacities.insert(*id, JointOpacityState::new(*placement));
        }
    }
}

/// What a placement keeps while it places.
#[derive(Default)]
pub(crate) struct Run {
    /// What the placement places, which holds, between placements, the
    /// allocations of what the last one replaced.
    next: Symbols,
    /// What the placement it replaces placed, which it reads while it
    /// places; `None` in a still image.
    prev: Option<Symbols>,
    /// The placement's zoom.
    placement_zoom: f32,
    /// The view's pitch factor ([`PartCollision::pitch_factor`]).
    ///
    /// [`PartCollision::pitch_factor`]: collision::PartCollision::pitch_factor
    pitch_factor: f32,
    /// Tile mode's state; `None` in other modes.
    tile: Option<TilePlacementState>,
    /// The cross-tile ids of the symbols placed, of the layer being placed
    /// or, in tile mode, across layers.
    seen_cross_tile_ids: HashSet<NonZeroU32>,
    /// The order to place the symbols of the bucket being placed in.
    order: Vec<usize>,
    /// The projected boxes of the symbol being placed, kept between
    /// symbols for their allocations.
    text_boxes: Vec<Option<Shape>>,
    icon_boxes: Vec<Option<Shape>>,
    /// Scratch buffers for [`LinePlacer`](crate::layers::symbol::projection::LinePlacer),
    /// reused across every line symbol in a placement run.
    line_placer: LinePlacerScratch,
}

/// A placement placing: what it keeps, and the engine's index, records and
/// tested shapes.
pub(crate) struct Placer<'a> {
    pub(crate) index: &'a mut CollisionIndex,
    pub(crate) records: Option<&'a mut Vec<PlacedSymbolData>>,
    pub(crate) tested: Option<&'a mut Vec<TestedShape>>,
    pub(crate) run: &'a mut Run,
    pub(crate) view: &'a View,
    pub(crate) ground: Option<&'a TerrainElevation>,
}

/// The symbol layer type's participant in placement.
#[derive(Default)]
pub(crate) struct SymbolPlacement {
    /// The frame's symbol layers, in the order they draw: the first
    /// `active` of them; the rest keep their allocations.
    layers: Vec<SymbolLayer>,
    active: usize,
    /// The frame's placing layers, bottom to top, as `prepare` got them.
    placing: Vec<PlacingLayer>,
    index: CrossTileSymbolIndex,
    /// Per-world-copy mutable placement state, keyed by `(bucket_id, wrap)`.
    bucket_states: HashMap<(SimpleIdentity, i16), SymbolPlacementState>,
    /// Reusable set of `(bucket_id, wrap)` keys active in the current frame,
    /// used to retain only live entries in `bucket_states`.
    active_bucket_states: HashSet<(SimpleIdentity, i16)>,
    /// Reusable set of `bucket_instance_id`s currently retained in
    /// `bucket_states` (active and cached offscreen), passed to
    /// `CrossTileSymbolIndex::index_layer` so offscreen cached tiles stay
    /// indexed across frustum churn. Retaining offscreen tiles avoids
    /// layer-wide re-indexing on orbit churn; if an earlier tile rotates
    /// offscreen, un-hiding a cross-tile duplicate in a later tile is bounded
    /// to at most one placement cycle (~300 ms) rather than immediate.
    live_bucket_ids: HashSet<u32>,
    /// The buckets the frame's placement places from, topmost layer first.
    buckets: Vec<PlacedBucket>,
    /// The buckets the current placement placed from; `None` for the empty
    /// placement.
    placed: Option<Vec<PlacedBucket>>,
    /// What the current placement placed.
    current: Symbols,
    run: Run,
    /// The cross-tile ids of the symbols a layer's buckets have, as an
    /// update goes through them.
    update_seen_cross_tile_ids: HashSet<NonZeroU32>,
    /// What the updates lay the buckets' positions out from: what
    /// placement shows, and the view.
    positions_inputs: PositionsInputs,
    /// Scratch buffers for [`reproject_line_labels`](crate::layers::symbol::projection::reproject_line_labels),
    /// reused across buckets and frames.
    line_placer: LinePlacerScratch,
}

impl SymbolPlacement {
    /// Returns the per-world-copy placement state for `(bucket, wrap)`, if any.
    pub(crate) fn bucket_state(&self, bucket: SimpleIdentity, wrap: i16) -> Option<&SymbolPlacementState> {
        self.bucket_states.get(&(bucket, wrap))
    }

    /// A layer to collect into, by `key`, of the layer `style`.
    fn next_layer(&mut self, key: usize, style: &Arc<LayerStyle<Symbol>>) -> &mut SymbolLayer {
        if self.active == self.layers.len() {
            self.layers.push(SymbolLayer {
                key,
                style: Arc::clone(style),
                source_id: Arc::from(""),
                placement_data: Vec::new(),
                follower_data: Vec::new(),
                reindexed: false,
            });
        }
        let layer = &mut self.layers[self.active];
        self.active += 1;
        layer.key = key;
        if !Arc::ptr_eq(&layer.style, style) {
            layer.style = Arc::clone(style);
        }
        layer.placement_data.clear();
        layer.follower_data.clear();
        layer.reindexed = false;
        layer
    }

    /// Whether the frame's buckets to place match those of the last committed
    /// placement, without cloning [`BucketPlacementData`] on non-placement
    /// frames.
    fn buckets_unchanged(&self, layers: &[PlacingLayer], buckets: &dyn LaidBuckets) -> bool {
        let Some(placed) = &self.placed else {
            return false;
        };
        let mut iter = placed.iter();
        for placing in layers.iter().rev() {
            let Some(layer) = self.layers[..self.active].iter().find(|layer| layer.key == placing.key) else {
                continue;
            };
            for data in &layer.placement_data {
                let Some(bucket_id) = buckets.id(&data.bucket) else { continue };
                if buckets.get::<SymbolBucket>(&data.bucket).is_none() {
                    continue;
                }
                let Some(state) = self.bucket_states.get(&(bucket_id, data.tile.id.wrap)) else {
                    return false;
                };
                let Some(prev) = iter.next() else {
                    return false;
                };
                if prev.layer != placing.position
                    || prev.bucket_id != bucket_id
                    || prev.instance_id != state.bucket_instance_id
                    || prev.cross_tile_ids_revision != state.cross_tile_ids_revision
                    || prev.data != *data
                {
                    return false;
                }
            }
        }
        iter.next().is_none()
    }

    /// Syncs `self.bucket_states` with the `(bucket_id, wrap)` keys active in
    /// the current frame while retaining nearby offscreen states whose bucket
    /// is still live in `buckets` (e.g. cached in `SourceTiles`). Inactive
    /// wraps more than one world copy outside the active wrap span are evicted
    /// so repeated world-wrapping pans do not accumulate unboundedly. When
    /// `migrate_wraps` is true (on the globe, where a canonical tile occupies
    /// one wrap at a time), a departing state is migrated to the tile's new
    /// wrap in O(1) so its `bucket_instance_id` and cross-tile symbol
    /// identities survive globe-to-Mercator blending; on flat maps, world
    /// copies never inherit state across wraps.
    fn sync_bucket_states(&mut self, buckets: &dyn LaidBuckets, migrate_wraps: bool, retain_offscreen: bool) {
        self.active_bucket_states.clear();
        let mut has_missing = false;
        let mut active_wrap_bounds: Option<(i16, i16)> = None;
        for layer in &self.layers[..self.active] {
            for data in layer.placement_data.iter().chain(&layer.follower_data) {
                if let Some(bucket_id) = buckets.id(&data.bucket) {
                    let wrap = data.tile.id.wrap;
                    let key = (bucket_id, wrap);
                    self.active_bucket_states.insert(key);
                    active_wrap_bounds = Some(match active_wrap_bounds {
                        Some((lo, hi)) => (lo.min(wrap), hi.max(wrap)),
                        None => (wrap, wrap),
                    });
                    if let Some(state) = self.bucket_states.get_mut(&key) {
                        state.bucket_key = Some(data.bucket);
                    } else {
                        has_missing = true;
                    }
                }
            }
        }
        let (min_retain_wrap, max_retain_wrap) = match active_wrap_bounds {
            Some((lo, hi)) => (lo.saturating_sub(1), hi.saturating_add(1)),
            None => (-1, 1),
        };
        // Drop offscreen states whose bucket has been evicted or replaced in
        // the tile store, or whose world copy is far from the active wraps;
        // in continuous mode keep nearby states whose bucket is still cached
        // offscreen so rotating tiles preserve their cross-tile ids and
        // placement state.
        self.bucket_states.retain(|&(bucket_id, wrap), state| {
            self.active_bucket_states.contains(&(bucket_id, wrap))
                || (retain_offscreen
                    && (min_retain_wrap..=max_retain_wrap).contains(&wrap)
                    && state.bucket_key.is_some_and(|bk| buckets.id(&bk) == Some(bucket_id)))
        });
        if !has_missing {
            return;
        }
        for layer in &self.layers[..self.active] {
            for data in layer.placement_data.iter().chain(&layer.follower_data) {
                let Some(bucket_id) = buckets.id(&data.bucket) else {
                    continue;
                };
                let key = (bucket_id, data.tile.id.wrap);
                if self.bucket_states.contains_key(&key) {
                    continue;
                }
                if migrate_wraps {
                    // On the globe, migrate an inactive wrap copy of the same
                    // canonical bucket (preferring wraps closest to 0).
                    let old_wrap = self
                        .bucket_states
                        .keys()
                        .copied()
                        .filter(|&(id, wrap)| id == bucket_id && !self.active_bucket_states.contains(&(id, wrap)))
                        .min_by_key(|&(_, wrap)| (wrap.abs(), wrap))
                        .map(|(_, wrap)| wrap);
                    if let Some(old_wrap) = old_wrap
                        && let Some(mut state) = self.bucket_states.remove(&(bucket_id, old_wrap))
                    {
                        state.bucket_key = Some(data.bucket);
                        self.bucket_states.insert(key, state);
                        continue;
                    }
                }
                if let Some(bucket) = buckets.get::<SymbolBucket>(&data.bucket) {
                    let mut state = SymbolPlacementState::new(bucket);
                    state.bucket_key = Some(data.bucket);
                    self.bucket_states.insert(key, state);
                }
            }
        }
    }

    /// The buckets placement places from: of `self.placing`, bottom to top,
    /// those of `buckets`, topmost layer first.
    fn collect_buckets(&mut self, buckets: &dyn LaidBuckets) {
        self.buckets.clear();
        for placing in self.placing.iter().rev() {
            let Some(layer) = self.layers[..self.active].iter().find(|layer| layer.key == placing.key) else {
                continue;
            };
            for data in &layer.placement_data {
                let Some(bucket_id) = buckets.id(&data.bucket) else { continue };
                let Some(state) = self.bucket_states.get(&(bucket_id, data.tile.id.wrap)) else { continue };
                self.buckets.push(PlacedBucket {
                    layer: placing.position,
                    bucket_id,
                    instance_id: state.bucket_instance_id,
                    cross_tile_ids_revision: state.cross_tile_ids_revision,
                    data: data.clone(),
                });
            }
        }
    }

    /// The buckets placement places of the layer at `position`.
    fn layer_buckets(buckets: &[PlacedBucket], position: usize) -> &[PlacedBucket] {
        let start = buckets.partition_point(|bucket| bucket.layer < position);
        let end = buckets.partition_point(|bucket| bucket.layer <= position);
        &buckets[start..end]
    }

    /// Splits the participant into what a placement reads and what it
    /// changes, with the engine's `cx`.
    fn placer<'a>(
        &'a mut self,
        cx: &'a mut PlaceCx<'_>,
    ) -> (Placer<'a>, &'a [PlacedBucket], &'a HashMap<(SimpleIdentity, i16), SymbolPlacementState>) {
        let placer = Placer {
            index: cx.index,
            records: cx.records.as_deref_mut(),
            tested: cx.tested.as_deref_mut(),
            run: &mut self.run,
            view: cx.view,
            ground: cx.ground,
        };
        (placer, &self.buckets, &self.bucket_states)
    }
}

impl Placement for SymbolPlacement {
    type Layer = RenderSymbolLayer;

    fn collect(
        &mut self,
        layer: &CollectCx<'_, RenderSymbolLayer>,
        tiles: &[FrameTile<'_, RenderSymbolLayer>],
    ) -> bool {
        let Some(source) = layer.source else {
            return false;
        };
        let translates = symbol_translates(layer.values);
        let symbol_layer = self.next_layer(layer.key, &layer.values.style);
        for tile in tiles {
            let Some(bucket) = tile.data() else {
                continue;
            };
            let render_tile = tile.render_tile();
            let key = BucketKey {
                source,
                tile: render_tile.data_id(),
                slot: render_tile.slot(),
                bucket: bucket.bucket_index,
            };
            let feature_index = || Some(Arc::clone(bucket.feature_index()));
            let placed_tile = PlacedTile::new(render_tile);
            symbol_layer.add_bucket(layer.values, &placed_tile, key, bucket.bucket, feature_index, translates);
        }
        !symbol_layer.placement_data.is_empty()
    }

    fn begin_frame(&mut self) {
        self.active = 0;
    }

    fn prepare(&mut self, layers: &[PlacingLayer], cx: &mut PrepareCx<'_>) -> Prepared {
        // The layers the frame didn't collect let go of what they held, the
        // tiles' feature indexes among it, and keep their allocations.
        for layer in &mut self.layers[self.active..] {
            layer.placement_data.clear();
            layer.follower_data.clear();
        }
        self.placing.clear();
        self.placing.extend_from_slice(layers);

        let retain_offscreen = cx.mode == MapMode::Continuous;
        self.sync_bucket_states(cx.buckets, cx.view.is_globe(), retain_offscreen);

        if retain_offscreen {
            self.live_bucket_ids.clear();
            for state in self.bucket_states.values() {
                if state.bucket_instance_id != 0 {
                    self.live_bucket_ids.insert(state.bucket_instance_id);
                }
            }
        }

        let current_placement = self.positions_inputs.placement();
        let mut added = false;
        for placing in layers.iter().rev() {
            let Some(layer) = self.layers[..self.active].iter_mut().find(|layer| layer.key == placing.key) else {
                continue;
            };
            let result = self.index.index_layer(
                layer.id(),
                &layer.placement_data,
                cx.view,
                cx.ground,
                cx.buckets,
                &mut self.bucket_states,
                retain_offscreen.then_some(&mut self.live_bucket_ids),
            );
            layer.reindexed = result.buckets_added || result.buckets_removed;
            added |= result.buckets_added;
            // On flat views, a cached tile re-entering from an older placement
            // also merits the shorter placement cadence so its labels appear
            // promptly.
            if !added && cx.view.pitch() == 0.0 {
                for data in &layer.placement_data {
                    if data.sort_key_range.is_some_and(|range| range.start != 0) {
                        continue;
                    }
                    if let Some(id) = cx.buckets.id(&data.bucket)
                        && let Some(state) = self.bucket_states.get(&(id, data.tile.id.wrap))
                        && state.opacities_placement != Some(current_placement)
                    {
                        added = true;
                        break;
                    }
                }
            }
        }
        Prepared { added, changed: !self.buckets_unchanged(layers, cx.buckets) }
    }

    fn begin(&mut self, cx: &mut PlaceCx<'_>) {
        for placing in self.placing.iter().rev() {
            let Some(layer) = self.layers[..self.active].iter().find(|layer| layer.key == placing.key) else {
                continue;
            };
            self.index.update_layer_viewports(
                layer.id(),
                &layer.placement_data,
                cx.view,
                cx.ground,
                cx.buckets,
                &mut self.bucket_states,
            );
        }
        self.collect_buckets(cx.buckets);
        let current = std::mem::take(&mut self.current);
        let run = &mut self.run;
        run.next.clear();
        run.prev = (cx.mode == MapMode::Continuous).then_some(current);
        run.placement_zoom = cx.view.zoom() as f32;
        run.pitch_factor = (cx.view.pitch().cos() * cx.view.camera_to_center_distance()) as f32;
        run.tile = (cx.mode == MapMode::Tile).then(TilePlacementState::default);
        run.seen_cross_tile_ids.clear();
    }

    fn place_crossing(&mut self, layers: &[PlacingLayer], cx: &mut PlaceCx<'_>) {
        let store = cx.buckets;
        let (mut placer, buckets, bucket_states) = self.placer(cx);
        placer.place_crossing(layers, buckets, bucket_states, store);
    }

    fn place(&mut self, layer: &PlacingLayer, cx: &mut PlaceCx<'_>) {
        let store = cx.buckets;
        let (mut placer, buckets, bucket_states) = self.placer(cx);
        // A symbol shows once per layer, and in tile mode once.
        let tile_mode = placer.run.tile.is_some();
        let mut seen_cross_tile_ids = std::mem::take(&mut placer.run.seen_cross_tile_ids);
        if !tile_mode {
            seen_cross_tile_ids.clear();
        }
        for placed in Self::layer_buckets(buckets, layer.position) {
            if let Some(bucket) = store.get::<SymbolBucket>(&placed.data.bucket)
                && let Some(state) = bucket_states.get(&(placed.bucket_id, placed.data.tile.id.wrap))
            {
                let ctx = placer.context(&placed.data, bucket, state, layer.group);
                placer.place_bucket(&ctx, &mut seen_cross_tile_ids);
            }
        }
        placer.run.seen_cross_tile_ids = seen_cross_tile_ids;
    }

    fn commit(&mut self, cx: &mut CommitCx<'_>) -> Placed {
        let run = &mut self.run;
        let mut next = std::mem::take(&mut run.next);
        let placed = match run.prev.take() {
            Some(mut prev) if cx.mode == MapMode::Continuous => {
                let placed = next.continuous_commit(&prev, cx.fade);
                std::mem::swap(&mut next.text_line_orientations, &mut prev.text_line_orientations);
                std::mem::swap(&mut next.icon_line_orientations, &mut prev.icon_line_orientations);
                next.text_line_orientations.retain(|id, _| next.opacities.get(id).is_some_and(|o| !o.text.is_hidden()));
                next.icon_line_orientations.retain(|id, _| next.opacities.get(id).is_some_and(|o| !o.icon.is_hidden()));
                // The next placement fills what this one replaced.
                prev.clear();
                run.next = prev;
                placed
            }
            _ => {
                next.static_commit();
                Placed::default()
            }
        };
        self.current = next;
        for placed in &self.buckets {
            if let Some(bucket) = cx.buckets.get::<SymbolBucket>(&placed.data.bucket) {
                bucket.just_reloaded.clear();
            }
        }
        let placed_buckets = self.placed.get_or_insert_with(Vec::new);
        std::mem::swap(placed_buckets, &mut self.buckets);
        self.buckets.clear();
        if cx.mode == MapMode::Continuous {
            let layers = &self.layers[..self.active];
            let placing = &self.placing;
            self.index.retain_layers(|id| {
                placing.iter().any(|placing| layers.iter().any(|layer| layer.key == placing.key && layer.id() == id))
            });
        }
        placed
    }

    fn update(&mut self, cx: &mut UpdateCx<'_>) {
        let stamps = self.positions_inputs.update(cx.placed, cx.view, cx.ground.map(TerrainElevation::id));
        let mut shown = Shown {
            continuous: cx.mode == MapMode::Continuous,
            symbols: &mut self.current,
            ground: cx.ground,
            stamps,
            line_placer: &mut self.line_placer,
        };
        let layers = &self.layers[..self.active];
        let seen_cross_tile_ids = &mut self.update_seen_cross_tile_ids;
        let bucket_states = &mut self.bucket_states;
        // The buckets of the layers that place, topmost first, then the
        // positions of the layers that draw buckets other layers place.
        for placing in self.placing.iter().rev() {
            let Some(layer) = layers.iter().find(|layer| layer.key == placing.key) else { continue };
            let mut update_all_opacities = cx.placed || (cx.mode == MapMode::Continuous && layer.reindexed);
            if !update_all_opacities {
                let has_stale_bucket = layer.placement_data.iter().any(|data| {
                    data.sort_key_range.is_none_or(|range| range.start == 0)
                        && cx.buckets.id(&data.bucket).is_some_and(|id| {
                            bucket_states
                                .get(&(id, data.tile.id.wrap))
                                .is_some_and(|state| state.opacities_placement != Some(stamps.placement))
                        })
                });
                update_all_opacities |= has_stale_bucket;
            }
            let any_just_reloaded = update_all_opacities
                && layer.placement_data.iter().any(|data| {
                    data.sort_key_range.is_none_or(|range| range.start == 0)
                        && cx.buckets.get::<SymbolBucket>(&data.bucket).is_some_and(|b| b.just_reloaded.get())
                });
            seen_cross_tile_ids.clear();
            // Active tiles claim cross-tile ids before departing hold-for-fade
            // tiles, which `TileOrder::ByY` sorts first on zoom-out.
            let active = layer.placement_data.iter().filter(|d| !d.tile.hold_for_fade);
            let fading = layer.placement_data.iter().filter(|d| d.tile.hold_for_fade);
            for data in active.chain(fading) {
                // A bucket split by sort key updates once, from its first range.
                if data.sort_key_range.is_some_and(|range| range.start != 0) {
                    continue;
                }
                let Some(id) = cx.buckets.id(&data.bucket) else {
                    continue;
                };
                let Some(bucket) = cx.buckets.get::<SymbolBucket>(&data.bucket) else {
                    continue;
                };
                let wrap = data.tile.id.wrap;
                let Some(state) = bucket_states.get_mut(&(id, wrap)) else {
                    continue;
                };
                let mut changes = if update_all_opacities {
                    shown.update_bucket_opacities(
                        bucket,
                        state,
                        bucket.just_reloaded.get(),
                        any_just_reloaded,
                        cx.placed,
                        cx.view,
                        data,
                        seen_cross_tile_ids,
                    )
                } else {
                    BucketChanges::default()
                };
                for image in &bucket.symbol_instance_pools.images {
                    if cx.visible_images.contains(&image.name) {
                        continue;
                    }
                    let Some(id) = state.cross_tile_id(image.symbol) else { continue };
                    let Some(opacity) = shown.symbols.opacities.get(&id) else { continue };
                    let placement = shown.symbols.placements.get(&id);
                    let visible = if image.inline {
                        !opacity.text.is_hidden() && !placement.is_some_and(|p| p.text_offscreen)
                    } else {
                        !opacity.icon.is_hidden() && !placement.is_some_and(|p| p.icon_offscreen)
                    };
                    if visible {
                        cx.visible_images.insert(image.name.clone());
                    }
                }
                let translates = (&data.text_translate, &data.icon_translate);
                changes.dynamic = shown.update_bucket_positions(bucket, state, cx.view, &data.tile, translates, None);
                cx.changed.mark_wrap(id, wrap, changes);
                if update_all_opacities {
                    cx.index.set_query_order(state.bucket_instance_id, state.feature_sort_order.as_ref());
                }
            }
        }
        for layer in layers {
            for data in &layer.follower_data {
                let Some(id) = cx.buckets.id(&data.bucket) else {
                    continue;
                };
                let Some(bucket) = cx.buckets.get::<SymbolBucket>(&data.bucket) else {
                    continue;
                };
                let wrap = data.tile.id.wrap;
                let Some(state) = bucket_states.get_mut(&(id, wrap)) else {
                    continue;
                };
                let translates = (&data.text_translate, &data.icon_translate);
                if shown.update_bucket_positions(bucket, state, cx.view, &data.tile, translates, Some(layer.id())) {
                    cx.changed.mark_wrap(id, wrap, BucketChanges { dynamic: true, ..BucketChanges::default() });
                }
            }
        }
    }

    fn forget_buckets(&mut self) {
        self.index.reset();
        self.positions_inputs.forget_placement();
    }

    fn forget_placement(&mut self) {
        self.placed = None;
        self.bucket_states.clear();
        self.active_bucket_states.clear();
        self.live_bucket_ids.clear();
        self.positions_inputs.forget_placement();
        if !self.current.placements.is_empty() || !self.current.opacities.is_empty() {
            self.current = Symbols::default();
        }
    }

    fn clear_offscreen(&mut self) {
        self.bucket_states.retain(|key, _| self.active_bucket_states.contains(key));
        self.live_bucket_ids.clear();
        self.live_bucket_ids
            .extend(self.bucket_states.values().map(|state| state.bucket_instance_id).filter(|&id| id != 0));
        self.index.remove_stale_buckets(&self.live_bucket_ids);
    }

    fn handle_wrap_jump(&mut self, wrap_delta: i16) {
        self.index.handle_wrap_jump(wrap_delta);
        let old = std::mem::take(&mut self.bucket_states);
        self.bucket_states = old
            .into_iter()
            .map(|((bucket_id, wrap), state)| ((bucket_id, wrap.wrapping_add(wrap_delta)), state))
            .collect();
        let old_active = std::mem::take(&mut self.active_bucket_states);
        self.active_bucket_states =
            old_active.into_iter().map(|(bucket_id, wrap)| (bucket_id, wrap.wrapping_add(wrap_delta))).collect();
    }
}

impl<'a> Placer<'a> {
    /// The context for placing `bucket`, `data`'s bucket, whose layer's
    /// shapes are in `group`.
    fn context<'b>(
        &self,
        data: &'b BucketPlacementData,
        bucket: &'b SymbolBucket,
        state: &'b SymbolPlacementState,
        group: CollisionGroup,
    ) -> PlacementContext<'b>
    where
        'a: 'b,
    {
        let (tile_borders, avoid_edges) = self.tile_borders(bucket, &data.tile.matrix);
        let options = BucketOptions {
            just_reloaded: bucket.just_reloaded.get(),
            collision_group: group,
            tile_borders,
            avoid_edges,
            pitch_factor: self.run.pitch_factor,
            records_shapes: self.tested.is_some(),
        };
        PlacementContext::new(data, bucket, state, self.view, self.ground, self.run.placement_zoom, options)
    }

    /// Places the symbols of `ctx`'s bucket that no bucket of their layer
    /// placed before, by `seen_cross_tile_ids`.
    fn place_bucket(&mut self, ctx: &PlacementContext<'_>, seen_cross_tile_ids: &mut HashSet<NonZeroU32>) {
        let symbols = &ctx.bucket.symbol_instances;
        let mut order = std::mem::take(&mut self.run.order);
        self.placement_order(ctx, &mut order);
        for &index in &order {
            let Some(symbol) = symbols.get(index) else {
                continue;
            };
            let cross_tile_id = ctx.state.cross_tile_id(index);
            if cross_tile_id.is_some_and(|id| seen_cross_tile_ids.contains(&id)) {
                continue;
            }
            self.place_symbol(index, symbol, ctx);
            // A symbol of a tile held to fade out doesn't keep the tile that
            // replaces it from placing the symbol.
            if let Some(id) = cross_tile_id
                && !ctx.tile().hold_for_fade
            {
                seen_cross_tile_ids.insert(id);
            }
        }
        self.run.order = order;

        // Queries read the bucket's features for as long as the placement
        // shows its symbols.
        let bucket_instance_id = ctx.state.bucket_instance_id;
        self.index.retain(bucket_instance_id, || RetainedQueryData {
            bucket_instance_id,
            feature_index: ctx.data.feature_index.clone(),
            tile_id: ctx.tile().overscaled_id,
            source: ctx.data.bucket.source,
            feature_sort_order: None,
        });
    }

    /// Puts the indices of the symbols of `ctx`'s bucket in `order`, in the
    /// order to place them. In a tilted view, those shown before go first,
    /// then the new ones, then those hidden before.
    fn placement_order(&self, ctx: &PlacementContext<'_>, order: &mut Vec<usize>) {
        ctx.bucket_symbols_into(order);
        if let Some(prev) = &self.run.prev
            && ctx.view.pitch() != 0.0
        {
            let rank = |i: usize| match prev.symbol_placement(ctx.state.cross_tile_id(i)) {
                Some(placement) if placement.placed() => 0,
                None => 1,
                Some(_) => 2,
            };
            sort::sort_indices_by(order, |a, b| rank(a).cmp(&rank(b)));
        }
    }
}

/// What the benchmarks run of the participant (`crate::bench`).
#[cfg(feature = "bench")]
impl SymbolLayer {
    /// The layer `style`, by `key`, with no buckets yet.
    pub(crate) fn new(key: usize, style: Arc<LayerStyle<Symbol>>) -> Self {
        SymbolLayer {
            key,
            style,
            source_id: Arc::from(""),
            placement_data: Vec::new(),
            follower_data: Vec::new(),
            reindexed: false,
        }
    }

    /// Whether the layer places or draws no bucket.
    pub(crate) fn is_empty(&self) -> bool {
        self.placement_data.is_empty() && self.follower_data.is_empty()
    }

    /// Whether the layer places a bucket.
    pub(crate) fn places(&self) -> bool {
        !self.placement_data.is_empty()
    }

    /// The layer by its key and its style, as placement orders it.
    pub(crate) fn placing(&self) -> (usize, Arc<dyn mln_style::layer::ErasedLayerStyle>) {
        (self.key, Arc::<LayerStyle<Symbol>>::clone(&self.style))
    }
}

#[cfg(feature = "bench")]
impl SymbolPlacement {
    /// The participant of the frame's `layers`, collected.
    pub(crate) fn with_layers(layers: Vec<SymbolLayer>) -> Self {
        SymbolPlacement { active: layers.len(), layers, ..SymbolPlacement::default() }
    }

    /// Indexes all collected layers into `index`, syncing per-wrap placement
    /// states first. Returns how many layers added a bucket.
    pub(crate) fn index_with(
        &mut self,
        index: &mut CrossTileSymbolIndex,
        view: &View,
        buckets: &dyn LaidBuckets,
    ) -> usize {
        self.sync_bucket_states(buckets, view.is_globe(), true);
        let mut added = 0;
        for layer in self.layers[..self.active].iter().rev() {
            let result = index.index_layer(
                layer.id(),
                &layer.placement_data,
                view,
                None,
                buckets,
                &mut self.bucket_states,
                None,
            );
            if result.buckets_added {
                added += 1;
            }
        }
        added
    }

    /// How many symbols the current placement shows.
    pub(crate) fn shown(&self) -> usize {
        self.current.placements.values().filter(|placement| placement.placed()).count()
    }

    /// Readies a placement of `layers` of `buckets` after one that placed
    /// nothing, as `prepare` does once the cross-tile index gave the
    /// symbols their ids. Preserves indexed `bucket_states`.
    pub(crate) fn prepare_alone(&mut self, layers: &[PlacingLayer], buckets: &dyn LaidBuckets) {
        self.placed = None;
        self.positions_inputs.forget_placement();
        if !self.current.placements.is_empty() || !self.current.opacities.is_empty() {
            self.current = Symbols::default();
        }
        self.placing.clear();
        self.placing.extend_from_slice(layers);
        self.sync_bucket_states(buckets, false, true);
        self.collect_buckets(buckets);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_opacity_settles_once_it_reaches_its_target() {
        let state = OpacityState::new(true, true);
        assert_eq!(state.opacity, 1.0);
        assert!(state.is_settled());
        let faded = OpacityState::from_prev(OpacityState::new(false, false), 0.5, false);
        assert_eq!(faded.opacity, 0.0);
        assert!(faded.is_hidden());
        assert!(faded.is_settled());
        let fading_in = OpacityState::from_prev(OpacityState::new(true, false), 0.25, true);
        assert_eq!(fading_in.opacity, 0.25);
        assert!(!fading_in.is_settled());
    }

    #[test]
    fn a_placement_settles_once_its_symbols_fade_in() {
        let id = NonZeroU32::MIN;
        let shown = JointPlacement { text: true, icon: true, ..JointPlacement::UNPLACED };
        let place = |prev: Symbols, fade| {
            let mut next = Symbols::default();
            next.placements.insert(id, shown);
            let placed = next.continuous_commit(&prev, fade);
            (next, placed)
        };
        let (fading, placed) = place(Symbols::default(), 1.0);
        assert_eq!(placed, Placed { changed: true, settled: false }, "a symbol fading in");
        let (faded, placed) = place(fading, 1.0);
        assert_eq!(placed, Placed { changed: false, settled: true }, "a symbol faded in");
        let placed = Symbols::default().continuous_commit(&faded, 0.5);
        assert_eq!(placed, Placed { changed: true, settled: false }, "a symbol fading out");
    }

    #[test]
    fn sync_bucket_states_evicts_distant_inactive_world_copies() {
        use glam::{DMat4, Vec2};
        use mln_engine::camera::ProjectionData;
        use mln_engine::layer::bucket::{Bucket, ErasedBucket, Upload, erase};
        use mln_engine::placement::SourceKey;
        use mln_engine::tile::{DataTileID, OverscaledTileID, UnwrappedTileID};
        use mln_style::collections::VecMap;
        use mln_style::tile_id::CanonicalTileID;

        use super::state::BufferPlacementState;

        #[derive(Clone, mln_wire::Wire)]
        struct DummyBucket;

        impl Bucket for DummyBucket {
            fn upload<'a>(&'a mut self, _up: &mut Upload<'a>) {}
        }

        struct FakeBuckets {
            live: Option<(BucketKey, SimpleIdentity)>,
        }

        impl LaidBuckets for FakeBuckets {
            fn id(&self, key: &BucketKey) -> Option<SimpleIdentity> {
                self.live.filter(|(k, _)| k == key).map(|(_, id)| id)
            }

            fn bucket(&self, _key: &BucketKey) -> Option<&dyn ErasedBucket> {
                None
            }
        }

        let canonical = CanonicalTileID::new(1, 0, 0);
        let key =
            BucketKey { bucket: 0, slot: None, tile: DataTileID::new(1, canonical), source: SourceKey::default() };
        let bucket_id = erase(DummyBucket).id();
        let make_state = || SymbolPlacementState {
            bucket_instance_id: 1,
            cross_tile_ids: Vec::new(),
            cross_tile_ids_revision: 0,
            hidden_revision: 0,
            bucket_key: Some(key),
            opacities_placement: None,
            has_uninitialized_symbols: false,
            has_variable_placement: false,
            sorted_angle: f32::MAX,
            dynamic_text_translation: Vec2::ZERO,
            dynamic_icon_translation: Vec2::ZERO,
            positions_stamp: None,
            layer_positions_stamps: VecMap::new(),
            feature_sort_order: None,
            text: BufferPlacementState::default(),
            icon: BufferPlacementState::default(),
            sdf_icon: BufferPlacementState::default(),
        };
        let make_data = |wrap: i16| BucketPlacementData {
            bucket: key,
            tile: PlacedTile {
                id: UnwrappedTileID::with_wrap(wrap, canonical),
                overscaled_id: OverscaledTileID::new(1, wrap, canonical),
                hold_for_fade: false,
                projection: ProjectionData::default(),
                matrix: DMat4::IDENTITY,
            },
            feature_index: None,
            source_id: Arc::from("src"),
            sort_key_range: None,
            text_translate: SymbolTranslate::default(),
            icon_translate: SymbolTranslate::default(),
        };

        let mut placement = SymbolPlacement::default();
        let style = Arc::new(LayerStyle::<Symbol>::new("sym".to_owned(), "src".to_owned()));
        let layer = placement.next_layer(0, &style);
        layer.placement_data.push(make_data(0));

        for wrap in -2..=2 {
            placement.bucket_states.insert((bucket_id, wrap), make_state());
        }

        let live_buckets = FakeBuckets { live: Some((key, bucket_id)) };
        placement.sync_bucket_states(&live_buckets, false, true);

        // Active wrap 0 plus adjacent inactive wraps -1 and 1 stay; distant wraps -2 and 2 are evicted.
        assert!(placement.bucket_states.contains_key(&(bucket_id, -1)));
        assert!(placement.bucket_states.contains_key(&(bucket_id, 0)));
        assert!(placement.bucket_states.contains_key(&(bucket_id, 1)));
        assert!(!placement.bucket_states.contains_key(&(bucket_id, -2)));
        assert!(!placement.bucket_states.contains_key(&(bucket_id, 2)));

        // Shifting across a wrap jump moves -1 -> -2, which is evicted on the next sync.
        placement.handle_wrap_jump(-1);
        placement.sync_bucket_states(&live_buckets, false, true);
        assert!(placement.bucket_states.contains_key(&(bucket_id, -1)));
        assert!(placement.bucket_states.contains_key(&(bucket_id, 0)));
        assert!(!placement.bucket_states.contains_key(&(bucket_id, -2)));

        // Disabling offscreen retention (e.g. tile/static modes) drops even live inactive wraps.
        placement.sync_bucket_states(&live_buckets, false, false);
        assert!(placement.bucket_states.contains_key(&(bucket_id, 0)));
        assert!(!placement.bucket_states.contains_key(&(bucket_id, -1)));

        // Re-populate adjacent wrap and verify evicting the canonical bucket drops it even with retention on.
        placement.bucket_states.insert((bucket_id, -1), make_state());
        placement.layers[0].placement_data.clear();
        let evicted_buckets = FakeBuckets { live: None };
        placement.sync_bucket_states(&evicted_buckets, false, true);
        assert!(placement.bucket_states.is_empty());
    }

    #[test]
    fn clear_offscreen_drops_inactive_states_and_index_entries() {
        use glam::DMat4;
        use mln_engine::camera::ProjectionData;
        use mln_engine::layer::bucket::{ErasedBucket, erase};
        use mln_engine::placement::{CollisionGroup, SourceKey};
        use mln_engine::tile::{DataTileID, OverscaledTileID, UnwrappedTileID};
        use mln_style::tile_id::CanonicalTileID;

        struct MapBuckets(HashMap<BucketKey, (SimpleIdentity, Box<dyn ErasedBucket>)>);
        impl LaidBuckets for MapBuckets {
            fn id(&self, key: &BucketKey) -> Option<SimpleIdentity> {
                self.0.get(key).map(|(id, _)| *id)
            }
            fn bucket(&self, key: &BucketKey) -> Option<&dyn ErasedBucket> {
                self.0.get(key).map(|(_, b)| b.as_ref())
            }
        }

        let make = |canonical: CanonicalTileID, label: &str| {
            let (bucket, _) = cross_tile_index::tests::bucket(&[(1000.0, 1000.0, label)], 0);
            let erased = erase(bucket);
            let id = erased.id();
            let key =
                BucketKey { bucket: 0, slot: None, tile: DataTileID::new(1, canonical), source: SourceKey::default() };
            let data = BucketPlacementData {
                bucket: key,
                tile: PlacedTile {
                    id: UnwrappedTileID::with_wrap(0, canonical),
                    overscaled_id: OverscaledTileID::new(canonical.z, 0, canonical),
                    hold_for_fade: false,
                    projection: ProjectionData::default(),
                    matrix: DMat4::IDENTITY,
                },
                feature_index: None,
                source_id: Arc::from("src"),
                sort_key_range: None,
                text_translate: SymbolTranslate::default(),
                icon_translate: SymbolTranslate::default(),
            };
            (key, id, erased, data)
        };

        let (active_key, active_id, active_bucket, active_data) = make(CanonicalTileID::new(2, 1, 1), "Active");
        let (offscreen_key, offscreen_id, offscreen_bucket, offscreen_data) =
            make(CanonicalTileID::new(2, 2, 1), "Offscreen");
        let buckets = MapBuckets(HashMap::from_iter([
            (active_key, (active_id, active_bucket)),
            (offscreen_key, (offscreen_id, offscreen_bucket)),
        ]));

        let mut placement = SymbolPlacement::default();
        let style = Arc::new(LayerStyle::<Symbol>::new("test".to_owned(), "src".to_owned()));
        let view = View::default();
        let placing = [PlacingLayer { key: 0, position: 0, group: CollisionGroup::default() }];
        let prepare = |placement: &mut SymbolPlacement, tiles: &[BucketPlacementData]| {
            placement.begin_frame();
            placement.next_layer(0, &style).placement_data.extend_from_slice(tiles);
            placement.prepare(
                &placing,
                &mut PrepareCx { view: &view, ground: None, buckets: &buckets, mode: MapMode::Continuous },
            )
        };

        // Frame 1: both tiles active; Frame 2: offscreen tile leaves view while staying cached.
        prepare(&mut placement, &[active_data.clone(), offscreen_data.clone()]);
        let active_instance_id = placement.bucket_state(active_id, 0).unwrap().bucket_instance_id;
        prepare(&mut placement, std::slice::from_ref(&active_data));
        assert_eq!(2, placement.bucket_states.len());
        assert_eq!(2, placement.index.indexed_tile_count("test"));

        // `clear_offscreen` drops inactive state and index entry while keeping active state intact.
        Placement::clear_offscreen(&mut placement);
        assert_eq!(1, placement.bucket_states.len());
        assert!(placement.bucket_state(offscreen_id, 0).is_none());
        assert_eq!(active_instance_id, placement.bucket_state(active_id, 0).unwrap().bucket_instance_id);
        assert_eq!(1, placement.index.indexed_tile_count("test"));

        // Frame 3: returning offscreen tile re-indexes cleanly while active state is preserved.
        let prepared = prepare(&mut placement, &[active_data, offscreen_data]);
        assert!(prepared.added);
        assert_eq!(2, placement.bucket_states.len());
        assert_eq!(2, placement.index.indexed_tile_count("test"));
        assert_eq!(active_instance_id, placement.bucket_state(active_id, 0).unwrap().bucket_instance_id);
    }
}

#[cfg(test)]
mod terrain_labels_test;
