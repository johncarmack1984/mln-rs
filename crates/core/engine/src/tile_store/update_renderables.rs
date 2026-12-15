//! Single-pass tile cover planning: decides which tiles to retain (with
//! monotonically merged necessity and load priority), which renderable tiles
//! stand in for unready ideal tiles, and which uncovered ideal regions occlude
//! coarser ancestors.

use std::collections::hash_map::Entry;

use mln_style::collections::VecMap;
use mln_style::hash::HashMap;
use mln_style::range::Range;

use crate::tile::tile_range::TileRange;
use crate::tile::{OverscaledTileID, UnwrappedTileID};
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

/// Storage access needed by [`plan_cover`] to inspect and lazily create cover
/// tiles.
pub(crate) trait CoverStorage {
    /// Single-lookup status of `id` in the cover (`None` if absent or cached).
    fn status(&self, id: &OverscaledTileID) -> Option<TileStatus>;

    /// Pops `id` from cache or creates it in the cover and returns its status
    /// (`None` if creation was declined, e.g. while the source has no origin).
    fn create(&mut self, id: &OverscaledTileID) -> Option<TileStatus>;

    /// Visits every currently renderable cover tile with
    /// `canonical.z <= max_zoom`.
    fn for_each_renderable(&self, max_zoom: u8, f: &mut dyn FnMut(OverscaledTileID));
}

/// Inputs describing what [`plan_cover`] should retain and render.
pub(crate) struct CoverRequest<'a> {
    /// Renderable targets, ordered nearest-first.
    pub(crate) ideal: &'a [OverscaledTileID],
    /// Coarse prefetch targets (`pan` + `globe_level_cover`), load-only at
    /// coarse load priority.
    pub(crate) coarse: &'a [OverscaledTileID],
    /// DEM tiles read by terrain, load-only with child/ancestor fallback at
    /// coarse load priority.
    pub(crate) terrain_reads: &'a [OverscaledTileID],
    pub(crate) zoom_range: Range<u8>,
    pub(crate) max_parent_overscale_factor: Option<u8>,
    pub(crate) tile_range: Option<&'a TileRange>,
}

/// Reusable scratch buffers and output of [`plan_cover`].
#[derive(Default)]
pub(crate) struct CoverPlan {
    /// Index of each retained tile in `retained`, for O(1) monotonic merges.
    retained_index: HashMap<OverscaledTileID, usize>,
    /// Retained tiles in deterministic first-retained order, with their
    /// monotonically merged necessity and load priority.
    pub(crate) retained: Vec<(OverscaledTileID, RetainedTile)>,
    /// Tiles to render, keyed by unwrapped position (first tile wins).
    pub(crate) rendered: VecMap<UnwrappedTileID, OverscaledTileID>,
    /// Sorted, deduplicated ideal regions whose ancestor search came up empty.
    pub(crate) occluders: Vec<UnwrappedTileID>,
    /// Next ideal-band rank available for post-plan fade holds.
    pub(crate) next_ideal_rank: usize,
}

impl CoverPlan {
    fn clear(&mut self) {
        self.retained_index.clear();
        self.retained.clear();
        self.rendered.clear();
        self.occluders.clear();
        self.next_ideal_rank = 0;
    }

    /// Whether `id` is retained in this plan.
    #[must_use]
    pub(crate) fn is_retained(&self, id: &OverscaledTileID) -> bool {
        self.retained_index.contains_key(id)
    }

    /// Looks up the retained entry for `id`, if any.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn get_retained(&self, id: &OverscaledTileID) -> Option<&RetainedTile> {
        let &index = self.retained_index.get(id)?;
        self.retained.get(index).map(|(_, entry)| entry)
    }

    /// Retains `id` with monotonic merging: `Required` upgrades `Optional`,
    /// and a lower `TileLoadOrder` (higher priority) wins. Returns whether `id`
    /// was newly inserted.
    pub(crate) fn retain(&mut self, id: OverscaledTileID, necessity: TileNecessity, order: TileLoadOrder) -> bool {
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

    /// Retains a post-plan fallback tile (held for symbol fade-out or raster
    /// tile fade) as `Optional` at the tail of the ideal load band.
    pub(crate) fn retain_optional_tail(&mut self, id: OverscaledTileID) {
        let order = TileLoadOrder::ideal(self.next_ideal_rank);
        if self.retain(id, TileNecessity::Optional, order) {
            self.next_ideal_rank += 1;
        }
    }
}

fn retain_in_band(
    plan: &mut CoverPlan,
    id: OverscaledTileID,
    necessity: TileNecessity,
    render: bool,
    rank: &mut usize,
) {
    let order = if render { TileLoadOrder::ideal(*rank) } else { TileLoadOrder::coarse(*rank) };
    if plan.retain(id, necessity, order) {
        *rank += 1;
    }
}

fn ensure_tile<S: CoverStorage>(
    storage: &mut S,
    id: &OverscaledTileID,
    tile_range: Option<&TileRange>,
) -> Option<TileStatus> {
    if let Some(status) = storage.status(id) {
        return Some(status);
    }
    if tile_range.is_some_and(|range| !range.contains(&id.canonical)) {
        return None;
    }
    storage.create(id)
}

/// Checks whether renderable direct children (or an overzoomed child) already
/// cover `ideal_data_tile_id`. Returns `(fully_covered, found_any_child)`.
#[expect(clippy::too_many_arguments, reason = "child probe takes target tile, bounds, and plan state")]
fn probe_children<S: CoverStorage>(
    storage: &S,
    ideal_data_tile_id: OverscaledTileID,
    ideal_render_tile_id: UnwrappedTileID,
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
        let child_data_tile_id = OverscaledTileID::new(child_z_u8, ideal_render_tile_id.wrap, child_tile_id);
        if storage.status(&child_data_tile_id).is_some_and(|s| s.renderable) {
            retain_in_band(plan, child_data_tile_id, TileNecessity::Optional, render, rank);
            if render {
                plan.rendered.entry(child_data_tile_id.to_unwrapped()).or_insert(child_data_tile_id);
            }
            found_any = true;
        } else {
            covered = false;
        }
    }
    (covered, found_any)
}

/// Walks ancestors of `ideal_data_tile_id` down to the allowed stand-in zoom.
/// Returns whether a renderable ancestor was found.
fn ascend_parents<S: CoverStorage>(
    storage: &mut S,
    ideal_data_tile_id: OverscaledTileID,
    ideal_status: TileStatus,
    request: &CoverRequest<'_>,
    render: bool,
    plan: &mut CoverPlan,
    rank: &mut usize,
) -> bool {
    let mut parent_has_tried_optional = ideal_status.tried_optional;
    let mut parent_is_loaded = ideal_status.loaded;
    let mut overscaled_z = i32::from(ideal_data_tile_id.overscaled_z) - 1;
    let lowest_stand_in = match ideal_status.stand_in {
        StandIn::Normal => None,
        StandIn::Missing { lowest_zoom } => lowest_zoom,
    };
    let mut lowest_z = i32::from(request.zoom_range.min).max(lowest_stand_in.map_or(0, i32::from));
    if let Some(max_parent_overscale_factor) = request.max_parent_overscale_factor {
        lowest_z = lowest_z.max(i32::from(ideal_data_tile_id.overscaled_z) - i32::from(max_parent_overscale_factor));
    }

    while overscaled_z >= lowest_z {
        let parent_data_tile_id = ideal_data_tile_id.scaled_to(overscaled_z as u8);
        let parent_status = if parent_has_tried_optional || parent_is_loaded {
            ensure_tile(storage, &parent_data_tile_id, request.tile_range)
        } else {
            storage.status(&parent_data_tile_id)
        };

        if let Some(parent_status) = parent_status {
            // Once the child has finished loading without data, request the
            // parent from the network; otherwise only probe cache.
            let necessity = if parent_is_loaded { TileNecessity::Required } else { TileNecessity::Optional };
            retain_in_band(plan, parent_data_tile_id, necessity, render, rank);

            // Adopt an existing parent's cache probe so a ready grandparent in
            // cache can stand in, but only escalate to network (`Required`)
            // once every finer tile down to this parent finished without data.
            parent_has_tried_optional = parent_status.tried_optional;
            parent_is_loaded &= parent_status.loaded;

            if parent_status.renderable {
                if render {
                    plan.rendered.entry(parent_data_tile_id.to_unwrapped()).or_insert(parent_data_tile_id);
                }
                return true;
            }
        }
        overscaled_z -= 1;
    }

    false
}

fn plan_targets<S: CoverStorage>(
    storage: &mut S,
    targets: &[OverscaledTileID],
    request: &CoverRequest<'_>,
    render: bool,
    plan: &mut CoverPlan,
    rank: &mut usize,
) {
    let zoom_range = request.zoom_range;

    for &ideal_data_tile_id in targets {
        debug_assert!(ideal_data_tile_id.canonical.z >= zoom_range.min);
        debug_assert!(ideal_data_tile_id.canonical.z <= zoom_range.max);
        debug_assert!(ideal_data_tile_id.overscaled_z >= ideal_data_tile_id.canonical.z);

        let ideal_render_tile_id = ideal_data_tile_id.to_unwrapped();
        let Some(ideal_status) = ensure_tile(storage, &ideal_data_tile_id, request.tile_range) else {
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
            zoom_range.max,
            ideal_status.stand_in,
            render,
            plan,
            rank,
        );
        if covered {
            continue;
        }

        let parent_found = ascend_parents(storage, ideal_data_tile_id, ideal_status, request, render, plan, rank);
        let is_missing = matches!(ideal_status.stand_in, StandIn::Missing { .. });
        if render && !(child_found || parent_found) && !is_missing {
            storage.for_each_renderable(zoom_range.max, &mut |prefetched_id| {
                if prefetched_id.is_child_of(&ideal_data_tile_id) {
                    retain_in_band(plan, prefetched_id, TileNecessity::Optional, true, rank);
                    plan.rendered.entry(prefetched_id.to_unwrapped()).or_insert(prefetched_id);
                }
            });
        }
        if render && !parent_found {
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

    // Coarse prefetch tiles (`pan` + `globe_level_cover`): load-only at coarse
    // priority.
    for &id in request.coarse {
        debug_assert!(id.canonical.z >= request.zoom_range.min);
        debug_assert!(id.canonical.z <= request.zoom_range.max);
        debug_assert!(id.overscaled_z >= id.canonical.z);

        if ensure_tile(storage, &id, request.tile_range).is_some()
            && plan.retain(id, TileNecessity::Required, TileLoadOrder::coarse(coarse_rank))
        {
            coarse_rank += 1;
        }
    }

    // Terrain DEM reads: load-only with child/ancestor fallback at coarse
    // priority.
    if !request.terrain_reads.is_empty() {
        plan_targets(storage, request.terrain_reads, request, false, plan, &mut coarse_rank);
    }

    // Ideal tiles: renderable targets ordered nearest-first.
    if !request.ideal.is_empty() {
        plan_targets(storage, request.ideal, request, true, plan, &mut ideal_rank);
    }

    plan.occluders.sort_unstable();
    plan.occluders.dedup();
    plan.next_ideal_rank = ideal_rank;
}

#[cfg(test)]
#[path = "update_renderables_test.rs"]
mod tests;
