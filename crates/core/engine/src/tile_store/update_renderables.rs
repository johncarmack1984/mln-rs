//! Single-pass tile cover planning: decides which canonical [`DataTileID`]s to
//! retain (with monotonically merged necessity and load priority), which
//! renderable tiles stand in for unready ideal tiles (per world copy), and
//! which uncovered ideal regions occlude coarser ancestors.

use std::collections::hash_map::Entry;

use mln_style::collections::VecMap;
use mln_style::hash::HashMap;
use mln_style::range::Range;

use crate::tile::tile_range::TileRange;
use crate::tile::{DataTileID, OverscaledTileID, UnwrappedTileID};
use crate::tile_store::loading::StandIn;
use crate::tile_store::tile::{TileLoadOrder, TileNecessity};

/// State of an existing cover tile observed in a single lookup during cover
/// planning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TileStatus {
    pub(crate) renderable: bool,
    pub(crate) tried_optional: bool,
    pub(crate) loaded: bool,
    /// Which tiles may stand in while this tile is non-renderable.
    pub(crate) stand_in: StandIn,
}

/// How strongly a tile should be kept and loaded after cover planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RetainedTile {
    pub(crate) necessity: TileNecessity,
    pub(crate) order: TileLoadOrder,
}

/// Storage callbacks used by [`plan_cover`].
pub(crate) trait CoverStorage {
    /// Current status of `id` in the active cover (`None` if absent or cached).
    /// Refreshes a stale tile before reading its status.
    fn status(&mut self, id: &DataTileID) -> Option<TileStatus>;

    /// Ensures `id` is in the active cover (popping from cache or adding a new
    /// tile), applies non-downgrading necessity / priority / refresh hooks, and
    /// returns its resulting status (`None` if creation was declined).
    fn ensure(&mut self, id: &DataTileID, necessity: TileNecessity, order: TileLoadOrder) -> Option<TileStatus>;

    /// Visits every currently renderable tile in the active cover with
    /// `canonical.z <= max_zoom`.
    fn for_each_renderable(&mut self, max_zoom: u8, f: &mut dyn FnMut(DataTileID));
}

/// All inputs to [`plan_cover`].
pub(crate) struct CoverRequest<'a> {
    /// Ideal view cover tiles, ordered nearest-first (may span multiple wraps).
    pub(crate) ideal: &'a [OverscaledTileID],
    /// Coarse prefetch tiles (pan-ahead + globe base level), load-only.
    pub(crate) coarse: &'a [DataTileID],
    /// DEM reads, each served by a single tile covering the read.
    pub(crate) terrain_reads: &'a [DataTileID],
    /// Geometry reads for feature transforms, with the same fallback as rendered tiles.
    pub(crate) aux_reads: &'a [DataTileID],
    /// Source's zoom range.
    pub(crate) zoom_range: Range<u8>,
    /// Maximum overscale factor allowed for parent stand-ins.
    pub(crate) max_parent_overscale_factor: Option<u8>,
    /// Optional source bounds in canonical tile coordinates.
    pub(crate) tile_range: Option<&'a TileRange>,
}

/// Reusable scratch buffers and output of [`plan_cover`].
#[derive(Default)]
pub(crate) struct CoverPlan {
    /// Index of each retained tile in `retained`, for O(1) monotonic merges.
    retained_index: HashMap<DataTileID, usize>,
    /// Retained canonical tiles in deterministic first-retained order, with
    /// their monotonically merged necessity and load priority.
    pub(crate) retained: Vec<(DataTileID, RetainedTile)>,
    /// The response serving each terrain read. A missing read with no
    /// eligible parent keeps its own response, which means flat ground.
    pub(crate) terrain: HashMap<DataTileID, DataTileID>,
    /// Tiles to render, keyed by unwrapped position (first tile wins).
    pub(crate) rendered: VecMap<UnwrappedTileID, DataTileID>,
    /// Sorted, deduplicated ideal regions whose ancestor search came up empty.
    pub(crate) occluders: Vec<UnwrappedTileID>,
    /// Next ideal-band rank available for post-plan fade holds.
    pub(crate) next_ideal_rank: usize,
}

impl CoverPlan {
    fn clear(&mut self) {
        self.retained_index.clear();
        self.retained.clear();
        self.terrain.clear();
        self.rendered.clear();
        self.occluders.clear();
        self.next_ideal_rank = 0;
    }

    /// Whether `id` is retained in this plan.
    #[must_use]
    pub(crate) fn is_retained(&self, id: &DataTileID) -> bool {
        self.retained_index.contains_key(id)
    }

    /// Looks up the retained entry for `id`, if any.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn get_retained(&self, id: &DataTileID) -> Option<&RetainedTile> {
        let &index = self.retained_index.get(id)?;
        self.retained.get(index).map(|(_, entry)| entry)
    }

    /// Retains `id` with monotonic merging: `Required` upgrades `Optional`,
    /// and a lower `TileLoadOrder` (higher priority) wins. Returns whether `id`
    /// was newly inserted.
    pub(crate) fn retain(&mut self, id: DataTileID, necessity: TileNecessity, order: TileLoadOrder) -> bool {
        match self.retained_index.entry(id) {
            Entry::Occupied(occupied) => {
                if let Some((_, entry)) = self.retained.get_mut(*occupied.get()) {
                    if necessity == TileNecessity::Required {
                        entry.necessity = TileNecessity::Required;
                    }
                    if order < entry.order {
                        entry.order = order;
                    }
                }
                false
            }
            Entry::Vacant(vacant) => {
                let index = self.retained.len();
                vacant.insert(index);
                self.retained.push((id, RetainedTile { necessity, order }));
                true
            }
        }
    }

    /// Returns the merged load order `id` would have if retained now.
    pub(crate) fn merged_order(&self, id: &DataTileID, order: TileLoadOrder) -> TileLoadOrder {
        self.retained_index
            .get(id)
            .and_then(|&index| self.retained.get(index))
            .map_or(order, |(_, entry)| entry.order.min(order))
    }

    /// Retains a post-plan fallback tile (held for symbol fade-out or raster
    /// tile fade) as `Optional` at the tail of the ideal load band.
    pub(crate) fn retain_optional_tail(&mut self, id: DataTileID) {
        let order = TileLoadOrder::ideal(self.next_ideal_rank);
        if self.retain(id, TileNecessity::Optional, order) {
            self.next_ideal_rank += 1;
        }
    }
}

fn next_order(render: bool, rank: usize) -> TileLoadOrder {
    if render { TileLoadOrder::ideal(rank) } else { TileLoadOrder::coarse(rank) }
}

fn retain_in_band(plan: &mut CoverPlan, id: DataTileID, necessity: TileNecessity, render: bool, rank: &mut usize) {
    if plan.retain(id, necessity, next_order(render, *rank)) {
        *rank += 1;
    }
}

fn ensure_tile<S: CoverStorage>(
    storage: &mut S,
    id: &DataTileID,
    necessity: TileNecessity,
    order: TileLoadOrder,
    tile_range: Option<&TileRange>,
    plan: &CoverPlan,
) -> Option<TileStatus> {
    if tile_range.is_some_and(|range| !range.contains(&id.canonical)) && storage.status(id).is_none() {
        return None;
    }
    storage.ensure(id, necessity, plan.merged_order(id, order))
}

/// Checks whether renderable direct children (or an overzoomed child) already
/// cover `ideal_data_tile_id`. Returns `(fully_covered, found_any_child)`.
#[expect(
    clippy::too_many_arguments,
    reason = "child probe takes canonical id, world copy wrap, bounds, and plan state"
)]
fn probe_children<S: CoverStorage>(
    storage: &mut S,
    ideal_data_tile_id: DataTileID,
    ideal_render_tile_id: UnwrappedTileID,
    wrap: i16,
    zoom_range_max: u8,
    stand_in: StandIn,
    render: bool,
    plan: &mut CoverPlan,
    rank: &mut usize,
) -> (bool, bool) {
    if matches!(stand_in, StandIn::Missing { .. }) {
        return (false, false);
    }
    let child_z = i32::from(ideal_data_tile_id.overscaled_z) + 1;
    if child_z > i32::from(zoom_range_max) {
        let Ok(child_z_u8) = u8::try_from(child_z) else {
            return (false, false);
        };
        let child_data_tile_id = ideal_data_tile_id.scaled_to(child_z_u8);
        if storage.status(&child_data_tile_id).is_some_and(|s| s.renderable) {
            retain_in_band(plan, child_data_tile_id, TileNecessity::Optional, render, rank);
            if render {
                plan.rendered.entry(ideal_render_tile_id).or_insert(child_data_tile_id);
            }
            return (true, true);
        }
        return (false, false);
    }

    let child_z_u8 = child_z as u8;
    let mut covered = true;
    let mut found_any = false;
    for child_tile_id in ideal_data_tile_id.canonical.children() {
        let child_data_tile_id = DataTileID::new(child_z_u8, child_tile_id);
        if storage.status(&child_data_tile_id).is_some_and(|s| s.renderable) {
            retain_in_band(plan, child_data_tile_id, TileNecessity::Optional, render, rank);
            if render {
                plan.rendered.entry(UnwrappedTileID::with_wrap(wrap, child_tile_id)).or_insert(child_data_tile_id);
            }
            found_any = true;
        } else {
            covered = false;
        }
    }
    (covered, found_any)
}

/// Walks ancestors of `ideal_data_tile_id` down to the allowed stand-in zoom.
/// Returns the first renderable ancestor.
fn ascend_parents<S: CoverStorage>(
    storage: &mut S,
    ideal_data_tile_id: DataTileID,
    ideal_status: TileStatus,
    request: &CoverRequest<'_>,
    render: bool,
    plan: &mut CoverPlan,
    rank: &mut usize,
) -> Option<DataTileID> {
    let mut parent_has_tried_optional = ideal_status.tried_optional;
    let mut parent_is_loaded = ideal_status.loaded;
    let parents = ideal_status.stand_in.parent_zooms(
        ideal_data_tile_id.overscaled_z,
        request.zoom_range.min,
        request.max_parent_overscale_factor,
    );
    for z in parents {
        let parent_data_tile_id = ideal_data_tile_id.scaled_to(z);
        let necessity = if parent_is_loaded { TileNecessity::Required } else { TileNecessity::Optional };
        let parent_status = if parent_has_tried_optional || parent_is_loaded {
            ensure_tile(storage, &parent_data_tile_id, necessity, next_order(render, *rank), request.tile_range, plan)
        } else {
            storage.status(&parent_data_tile_id)
        };

        if let Some(parent_status) = parent_status {
            retain_in_band(plan, parent_data_tile_id, necessity, render, rank);

            // Adopt an existing parent's cache probe so a ready grandparent in
            // cache can stand in, but only escalate to network (`Required`)
            // once every finer tile down to this parent finished without data.
            parent_has_tried_optional = parent_status.tried_optional;
            parent_is_loaded &= parent_status.loaded;

            if parent_status.renderable {
                return Some(parent_data_tile_id);
            }
        }
    }

    None
}

fn plan_targets<S: CoverStorage>(
    storage: &mut S,
    targets: impl IntoIterator<Item = (DataTileID, i16)>,
    request: &CoverRequest<'_>,
    render: bool,
    plan: &mut CoverPlan,
    rank: &mut usize,
) {
    let zoom_range = request.zoom_range;

    for (ideal_data_tile_id, wrap) in targets {
        debug_assert!(ideal_data_tile_id.canonical.z >= zoom_range.min);
        debug_assert!(ideal_data_tile_id.canonical.z <= zoom_range.max);
        debug_assert!(ideal_data_tile_id.overscaled_z >= ideal_data_tile_id.canonical.z);

        let ideal_render_tile_id = UnwrappedTileID::with_wrap(wrap, ideal_data_tile_id.canonical);
        let Some(ideal_status) = ensure_tile(
            storage,
            &ideal_data_tile_id,
            TileNecessity::Required,
            next_order(render, *rank),
            request.tile_range,
            plan,
        ) else {
            continue;
        };

        retain_in_band(plan, ideal_data_tile_id, TileNecessity::Required, render, rank);
        if ideal_status.renderable {
            if render {
                plan.rendered.entry(ideal_render_tile_id).or_insert(ideal_data_tile_id);
            }
            continue;
        }

        let (covered, child_found) = probe_children(
            storage,
            ideal_data_tile_id,
            ideal_render_tile_id,
            wrap,
            zoom_range.max,
            ideal_status.stand_in,
            render,
            plan,
            rank,
        );
        if covered {
            continue;
        }

        let parent = ascend_parents(storage, ideal_data_tile_id, ideal_status, request, render, plan, rank);
        if let Some(parent) = parent {
            if render {
                plan.rendered.entry(UnwrappedTileID::with_wrap(wrap, parent.canonical)).or_insert(parent);
            }
            continue;
        }
        let is_missing = matches!(ideal_status.stand_in, StandIn::Missing { .. });
        if render && !child_found && !is_missing {
            storage.for_each_renderable(zoom_range.max, &mut |prefetched_id| {
                if prefetched_id.is_child_of(&ideal_data_tile_id) {
                    retain_in_band(plan, prefetched_id, TileNecessity::Optional, true, rank);
                    plan.rendered
                        .entry(UnwrappedTileID::with_wrap(wrap, prefetched_id.canonical))
                        .or_insert(prefetched_id);
                }
            });
        }
        if render {
            plan.occluders.push(ideal_render_tile_id);
        }
    }
}

/// Plans cover retention, renderable stand-ins, and occluders for coarse
/// prefetch, terrain reads, and ideal tiles in a single pass with shared
/// scratch buffers.
pub(crate) fn plan_cover<S: CoverStorage>(storage: &mut S, request: &CoverRequest<'_>, plan: &mut CoverPlan) {
    plan.clear();
    let mut coarse_rank = 0usize;
    let mut ideal_rank = 0usize;

    for &id in request.coarse {
        debug_assert!(id.canonical.z >= request.zoom_range.min);
        debug_assert!(id.canonical.z <= request.zoom_range.max);
        debug_assert!(id.overscaled_z >= id.canonical.z);

        let order = TileLoadOrder::coarse(coarse_rank);
        if ensure_tile(storage, &id, TileNecessity::Required, order, request.tile_range, plan).is_some()
            && plan.retain(id, TileNecessity::Required, order)
        {
            coarse_rank += 1;
        }
    }

    // A terrain mesh samples one texture. Even a full set of children
    // cannot serve that read.
    for &id in request.terrain_reads {
        let order = TileLoadOrder::coarse(coarse_rank);
        let Some(status) = ensure_tile(storage, &id, TileNecessity::Required, order, request.tile_range, plan) else {
            continue;
        };
        retain_in_band(plan, id, TileNecessity::Required, false, &mut coarse_rank);
        let selected = if status.renderable {
            Some(id)
        } else {
            ascend_parents(storage, id, status, request, false, plan, &mut coarse_rank)
        };
        if let Some(selected) = selected {
            plan.terrain.insert(id, selected);
        } else if matches!(status.stand_in, StandIn::Missing { .. }) {
            plan.terrain.insert(id, id);
        }
    }

    if !request.aux_reads.is_empty() {
        plan_targets(storage, request.aux_reads.iter().map(|&id| (id, 0)), request, false, plan, &mut coarse_rank);
    }

    if !request.ideal.is_empty() {
        plan_targets(
            storage,
            request.ideal.iter().map(|&id| (id.data_id(), id.wrap)),
            request,
            true,
            plan,
            &mut ideal_rank,
        );
    }

    plan.occluders.sort_unstable();
    plan.occluders.dedup();
    plan.next_ideal_rank = ideal_rank;
}

#[cfg(test)]
#[path = "update_renderables_test.rs"]
mod tests;
