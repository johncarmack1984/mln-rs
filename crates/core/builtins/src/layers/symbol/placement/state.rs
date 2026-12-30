//! Per-world-copy mutable placement state for a canonical [`SymbolBucket`],
//! owned by [`SymbolPlacement`](super::SymbolPlacement) and keyed by
//! `(bucket_id, wrap)`.

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use glam::Vec2;
use mln_engine::placement::BucketKey;

use super::PositionsStamp;
use crate::layers::symbol::alignment::Alignment;
use crate::layers::symbol::bucket::{
    Buffer, SymbolBucket, SymbolDynamicLayoutVertex, SymbolOpacityVertex, add_placed_symbol, symbols_by_viewport_y,
};

/// Mutable render-thread placement state for one of a bucket's buffers
/// (`text`, `icon`, or `sdf_icon`) in a single world copy.
#[derive(Clone, Debug, Default)]
pub(crate) struct BufferPlacementState {
    /// Dynamic layout vertices for the leader layer; empty until placement lays
    /// them out.
    pub(crate) dynamic_attribute_data: Vec<SymbolDynamicLayoutVertex>,
    /// Positions for each follower layer that shares the bucket at another
    /// translation than its leader's.
    pub(crate) layer_dynamic_attribute_data: BTreeMap<String, Vec<SymbolDynamicLayoutVertex>>,
    /// Per-vertex opacity values written by placement; empty until the first
    /// opacity update.
    pub(crate) opacity_attribute_data: Vec<SymbolOpacityVertex>,
    /// Per-vertex heights above sea level, in meters, where symbols stand on
    /// terrain ground; empty otherwise.
    pub(crate) elevation_attribute_data: Vec<f32>,
    /// Per-placed-symbol hidden flag (parallel to `Buffer::placed_symbols`).
    pub(crate) hidden: Vec<bool>,
    /// Cross-tile ids by glyph run for line labels that can turn over.
    pub(crate) line_ids: Vec<Option<NonZeroU32>>,
    /// Whether every placed symbol in this buffer was hidden on the last
    /// opacity update.
    pub(crate) all_hidden: bool,
    /// Indices of placed symbols in this buffer that are not hidden
    /// (`!hidden[run]`), populated for line-placed buffers during opacity
    /// updates so per-frame line reprojection skips hidden runs.
    pub(crate) visible_runs: Vec<u32>,
    /// Whether the last line reprojection of the leader layer clipped or
    /// dropped every line-following run so no line glyph is onscreen.
    pub(crate) all_clipped: bool,
    /// Per-follower `all_clipped` flags for follower layers that compute their
    /// own translated dynamic positions.
    pub(crate) layer_all_clipped: BTreeMap<String, bool>,
    /// Sorted indices for non-map-aligned triangles when `sort_features_by_y`
    /// has sorted this world copy.
    pub(crate) sorted_indexes: Option<Vec<u16>>,
    /// Sorted indices for map-aligned triangles when `sort_features_by_y` has
    /// sorted this world copy.
    pub(crate) sorted_map_indexes: Option<Vec<u16>>,
}

/// Borrowed dynamic vertex buffer and placement visibility metadata for
/// in-place line-label reprojection.
pub(crate) struct LinePositions<'a> {
    pub(crate) positions: &'a mut Vec<SymbolDynamicLayoutVertex>,
    pub(crate) hidden: &'a [bool],
    pub(crate) visible_runs: &'a [u32],
    pub(crate) line_ids: &'a [Option<NonZeroU32>],
    pub(crate) has_opacities: bool,
}

impl BufferPlacementState {
    pub(crate) fn new(placed_symbols_len: usize) -> Self {
        BufferPlacementState { hidden: vec![false; placed_symbols_len], ..Default::default() }
    }

    /// Mutable leader or follower positions (cleared and pre-sized to
    /// `vertex_count`) alongside the per-run hidden flags.
    pub(crate) fn positions_and_hidden_mut(
        &mut self,
        layer_id: Option<&str>,
        vertex_count: usize,
    ) -> (&mut Vec<SymbolDynamicLayoutVertex>, &[bool], &[Option<NonZeroU32>]) {
        let positions = match layer_id {
            None => &mut self.dynamic_attribute_data,
            Some(layer_id) => self.layer_dynamic_attribute_data.entry(layer_id.to_owned()).or_default(),
        };
        positions.clear();
        positions.reserve_exact(vertex_count);
        (positions, &self.hidden, &self.line_ids)
    }

    /// Mutable leader or follower positions kept intact for in-place line
    /// reprojection, alongside per-run hidden flags, visible run indices, and
    /// line orientation ids.
    pub(crate) fn line_positions_mut(&mut self, layer_id: Option<&str>) -> LinePositions<'_> {
        let has_opacities = !self.opacity_attribute_data.is_empty();
        let positions = match layer_id {
            None => &mut self.dynamic_attribute_data,
            Some(layer_id) => self.layer_dynamic_attribute_data.entry(layer_id.to_owned()).or_default(),
        };
        LinePositions {
            positions,
            hidden: &self.hidden,
            visible_runs: &self.visible_runs,
            line_ids: &self.line_ids,
            has_opacities,
        }
    }

    pub(crate) fn set_all_clipped(&mut self, layer_id: Option<&str>, clipped: bool) {
        match layer_id {
            None => self.all_clipped = clipped,
            Some(layer_id) => {
                if let Some(slot) = self.layer_all_clipped.get_mut(layer_id) {
                    *slot = clipped;
                } else {
                    self.layer_all_clipped.insert(layer_id.to_owned(), clipped);
                }
            }
        }
    }

    pub(crate) fn is_all_clipped(&self, layer_id: &str) -> bool {
        if let Some(&clipped) = self.layer_all_clipped.get(layer_id) {
            return clipped;
        }
        self.all_clipped
    }

    pub(crate) fn dynamic_attribute_data(&self, layer_id: &str) -> &[SymbolDynamicLayoutVertex] {
        if let Some(layer_data) = self.layer_dynamic_attribute_data.get(layer_id) {
            return layer_data;
        }
        &self.dynamic_attribute_data
    }

    pub(crate) fn opacity_attribute_data(&self) -> &[SymbolOpacityVertex] {
        &self.opacity_attribute_data
    }

    pub(crate) fn elevation_attribute_data(&self) -> &[f32] {
        &self.elevation_attribute_data
    }

    pub(crate) fn indexes<'a>(&'a self, buffer: &'a Buffer, map_aligned: bool) -> &'a [u16] {
        let sorted = if map_aligned { self.sorted_map_indexes.as_deref() } else { self.sorted_indexes.as_deref() };
        sorted.unwrap_or(&buffer.triangles(map_aligned).indexes)
    }
}

/// Per-world-copy mutable placement state for one `(bucket_id, wrap)`.
#[derive(Clone, Debug)]
pub(crate) struct SymbolPlacementState {
    /// The id by which the cross-tile index and placement tell symbol bucket
    /// world copies apart, assigned the first time the index indexes it; 0
    /// until then.
    pub(crate) bucket_instance_id: u32,
    /// Cross-tile id for each symbol instance (parallel to
    /// `SymbolBucket::symbol_instances`); `None` until assigned or for skipped
    /// symbols.
    pub(crate) cross_tile_ids: Vec<Option<NonZeroU32>>,
    /// Counts the times the cross-tile index changed `cross_tile_ids`, which
    /// placement keys its symbols by.
    pub(crate) cross_tile_ids_revision: u32,
    /// Counts the times any run in this bucket changed its `hidden` flag (or
    /// initialized its opacity buffer), so line-label reprojection can stay
    /// in-place across placements when this bucket's hidden set is unchanged.
    pub(crate) hidden_revision: u32,
    /// Key to check whether this bucket is still live in `LaidBuckets` (e.g.
    /// cached offscreen in `SourceTiles`) when its tile leaves the frustum.
    pub(crate) bucket_key: Option<BucketKey>,
    /// The `PositionsInputs::placement` revision at which this state's
    /// opacities were last synced to the current placement; `None` until the
    /// first opacity update.
    pub(crate) opacities_placement: Option<u64>,
    pub(crate) has_uninitialized_symbols: bool,
    pub(crate) has_variable_placement: bool,
    pub(crate) sorted_angle: f32,
    /// The tile-unit translations the leader's dynamic positions carry, which
    /// layers sharing the bucket compare.
    pub(crate) dynamic_text_translation: Vec2,
    pub(crate) dynamic_icon_translation: Vec2,
    /// What placement laid the leader's dynamic positions out from, and each
    /// follower layer's own; `None` until it lays them out.
    pub(crate) positions_stamp: Option<PositionsStamp>,
    pub(crate) layer_positions_stamps: BTreeMap<String, PositionsStamp>,
    pub(crate) feature_sort_order: Option<Arc<Vec<usize>>>,
    pub(crate) text: BufferPlacementState,
    pub(crate) icon: BufferPlacementState,
    pub(crate) sdf_icon: BufferPlacementState,
}

impl SymbolPlacementState {
    pub(crate) fn new(bucket: &SymbolBucket) -> Self {
        SymbolPlacementState {
            bucket_instance_id: 0,
            cross_tile_ids: vec![None; bucket.symbol_instances.len()],
            cross_tile_ids_revision: 0,
            hidden_revision: 0,
            bucket_key: None,
            opacities_placement: None,
            has_uninitialized_symbols: false,
            has_variable_placement: false,
            sorted_angle: f32::MAX,
            dynamic_text_translation: Vec2::ZERO,
            dynamic_icon_translation: Vec2::ZERO,
            positions_stamp: None,
            layer_positions_stamps: BTreeMap::new(),
            feature_sort_order: None,
            text: BufferPlacementState::new(bucket.text.placed_symbols.len()),
            icon: BufferPlacementState::new(bucket.icon.placed_symbols.len()),
            sdf_icon: BufferPlacementState::new(bucket.sdf_icon.placed_symbols.len()),
        }
    }

    pub(crate) fn cross_tile_id(&self, index: usize) -> Option<NonZeroU32> {
        self.cross_tile_ids.get(index).copied().flatten()
    }

    /// Sets the cross-tile id of symbol `index` and returns whether it changed.
    pub(crate) fn set_cross_tile_id(&mut self, index: usize, id: Option<NonZeroU32>) -> bool {
        let Some(slot) = self.cross_tile_ids.get_mut(index) else {
            return false;
        };
        let changed = *slot != id;
        *slot = id;
        changed
    }

    pub(crate) fn has_layer_dynamic_attribute_data(&self, layer_id: &str) -> bool {
        self.text.layer_dynamic_attribute_data.contains_key(layer_id)
            || self.icon.layer_dynamic_attribute_data.contains_key(layer_id)
            || self.sdf_icon.layer_dynamic_attribute_data.contains_key(layer_id)
    }

    /// Sorts `bucket`'s symbols by their position along the screen's y axis at
    /// the map's bearing `angle`, writing sorted index buffers into this
    /// world copy's placement state, and returns whether that changed the
    /// order of the triangles.
    pub(crate) fn sort_features(&mut self, bucket: &SymbolBucket, angle: f32) -> bool {
        if !bucket.sort_features_by_y {
            return false;
        }
        debug_assert!(angle != f32::MAX);

        if self.sorted_angle == angle {
            return false;
        }
        self.sorted_angle = angle;

        let buffers = [&bucket.text, &bucket.icon, &bucket.sdf_icon];
        if buffers.iter().any(|buffer| {
            !buffer.mixes_alignments()
                && (buffer.triangles.segments.len() > 1 || buffer.map_triangles.segments.len() > 1)
        }) {
            return false;
        }
        let sorts_icons = !bucket.icon.mixes_alignments();
        let sorts_sdf_icons = !bucket.sdf_icon.mixes_alignments();

        let text_indexes = self.text.sorted_indexes.get_or_insert_with(Vec::new);
        text_indexes.clear();
        text_indexes.reserve_exact(bucket.text.triangles.indexes.len());
        if sorts_icons {
            let idx = self.icon.sorted_indexes.get_or_insert_with(Vec::new);
            idx.clear();
            idx.reserve_exact(bucket.icon.triangles.indexes.len());
            let map_idx = self.icon.sorted_map_indexes.get_or_insert_with(Vec::new);
            map_idx.clear();
            map_idx.reserve_exact(bucket.icon.map_triangles.indexes.len());
        }
        if sorts_sdf_icons {
            let idx = self.sdf_icon.sorted_indexes.get_or_insert_with(Vec::new);
            idx.clear();
            idx.reserve_exact(bucket.sdf_icon.triangles.indexes.len());
            let map_idx = self.sdf_icon.sorted_map_indexes.get_or_insert_with(Vec::new);
            map_idx.clear();
            map_idx.reserve_exact(bucket.sdf_icon.map_triangles.indexes.len());
        }

        let mut symbols_sort_order = Vec::with_capacity(bucket.symbol_instances.len());

        for index in symbols_by_viewport_y(&bucket.symbol_instances, angle) {
            let Some(symbol) = bucket.symbol_instances.get(index) else {
                continue;
            };
            symbols_sort_order.push(symbol.data_feature_index);
            if let Some(text) = &symbol.text {
                for (run, _) in text.runs.all() {
                    if let Some(placed) = bucket.text.placed_symbols.get(run) {
                        add_placed_symbol(text_indexes, placed);
                    }
                }
            }
            if let Some(icon) = symbol.icon.as_ref().filter(|icon| if icon.sdf { sorts_sdf_icons } else { sorts_icons })
            {
                let (bucket_buffer, state_buffer) =
                    if icon.sdf { (&bucket.sdf_icon, &mut self.sdf_icon) } else { (&bucket.icon, &mut self.icon) };
                let target = if icon.rotation == Alignment::Map {
                    state_buffer.sorted_map_indexes.get_or_insert_with(Vec::new)
                } else {
                    state_buffer.sorted_indexes.get_or_insert_with(Vec::new)
                };
                for (run, _) in icon.runs() {
                    if let Some(placed) = bucket_buffer.placed_symbols.get(run) {
                        add_placed_symbol(target, placed);
                    }
                }
            }
        }

        self.feature_sort_order = Some(Arc::new(symbols_sort_order));
        true
    }
}
