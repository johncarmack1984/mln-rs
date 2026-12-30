//! Pyramid cover planning and fade helpers for [`SourceTiles`].

use std::sync::Arc;
use std::time::Duration;

use mln_style::collections::VecMap;
use mln_style::hash::HashSet;
use mln_style::range::Range;
use mln_style::time::Instant;

use super::{GLOBE_BASE_LEVEL_MAX_RADIUS, GLOBE_BASE_LEVEL_MAX_ZOOM, Place, Rendered, SourceTiles, TileFade};
use crate::layer::tile_layout::LayoutParams;
use crate::source::erased::ErasedOrigin;
use crate::tile::tile_range::TileRange;
use crate::tile::{DataTileID, OverscaledTileID, UnwrappedTileID};
use crate::tile_store::store::StoreContext;
use crate::tile_store::tile::{Tile, TileLoadOrder, TileNecessity};
use crate::tile_store::tile_mask::TileMask;
use crate::tile_store::tile_parameters::TileParameters;
use crate::tile_store::update_renderables::{CoverPlan, CoverStorage, TileStatus};
use crate::worker::job::SourceStyle;

/// What a cover update builds and drops by its end, which the next update
/// fills again rather than allocating anew.
#[derive(Default)]
pub(super) struct CoverScratch {
    /// Reusable planning buffers and output of `plan_cover`.
    pub(super) plan: CoverPlan,
    /// What the update before rendered.
    pub(super) previously_rendered: VecMap<UnwrappedTileID, Rendered>,
    /// Previous-frame entries relocated to another wrap on the globe in the
    /// current planning pass.
    pub(super) relocated_prev: HashSet<UnwrappedTileID>,
    /// Canonical tiles newly added during `plan_cover` that already received
    /// `set_style` inline, so finalization does not lay them out a second time.
    pub(super) newly_added: HashSet<DataTileID>,
    /// Snapshot of entries left behind from `previously_rendered` for fade-out holds.
    pub(super) previously: Vec<(UnwrappedTileID, DataTileID, Option<u64>)>,
    /// Snapshot of currently rendered entries during [`fade_tiles`].
    pub(super) fade_rendered: Vec<(UnwrappedTileID, DataTileID, Option<Instant>, Option<TileFade>)>,
    /// Snapshot of previously rendered entries during [`fade_tiles`].
    pub(super) fade_previously: Vec<(UnwrappedTileID, DataTileID, Option<Instant>)>,
    /// Scratch renderables list for `update_tile_masks`.
    pub(super) mask_renderables: Vec<(UnwrappedTileID, bool)>,
    /// Scratch occluders list for `update_tile_masks`.
    pub(super) mask_occluders: Vec<UnwrappedTileID>,
    /// Scratch output masks for `update_tile_masks`.
    pub(super) mask_results: Vec<TileMask>,
    pub(super) wanted: WantedTiles,
    /// The cover's tiles the plan didn't retain.
    pub(super) stale: Vec<DataTileID>,
}

/// Whether every tile of the source's minimum zoom is kept loaded: on the
/// globe, for a source whose first level is a few tiles, while the planet is
/// small enough in the view that it soon turns to its far side, and while the
/// search for a loaded parent reaches that level from the tiles of the view.
pub(super) fn keeps_globe_base_level(
    parameters: &TileParameters<'_>,
    zoom_range: Range<u8>,
    tile_zoom: i32,
    max_parent_overscale_factor: Option<u8>,
) -> bool {
    let state = parameters.view;
    if !state.is_globe() || zoom_range.min > GLOBE_BASE_LEVEL_MAX_ZOOM {
        return false;
    }
    if max_parent_overscale_factor.is_some_and(|factor| tile_zoom - i32::from(zoom_range.min) > i32::from(factor)) {
        return false;
    }
    let size = state.size();
    let radius = state.globe_radius();
    radius <= GLOBE_BASE_LEVEL_MAX_RADIUS * f64::from(std::cmp::max(size.width, size.height))
}

/// The tiles a view wants: its ideal, prefetched, and terrain-read tiles.
#[derive(Default)]
pub(super) struct WantedTiles(HashSet<DataTileID>);

impl WantedTiles {
    /// Makes `ids` the wanted tiles.
    pub(super) fn set(&mut self, ids: impl IntoIterator<Item = DataTileID>) {
        self.0.clear();
        self.0.extend(ids);
    }

    /// Whether `id` is a direct wanted target of the current cover update.
    pub(super) fn contains(&self, id: &DataTileID) -> bool {
        self.0.contains(id)
    }

    /// Whether `id` is a wanted tile or next to one at its zoom level. A view
    /// that turns or swings back and forth shows such tiles at its edges for
    /// moments at a time.
    pub(super) fn is_near(&self, id: &DataTileID) -> bool {
        let tiles = 1i64 << id.canonical.z;
        let (x, y) = (i64::from(id.canonical.x), i64::from(id.canonical.y));
        (y - 1..=y + 1).filter(|y| (0..tiles).contains(y)).any(|ny| {
            (x - 1..=x + 1).any(|nx| {
                let nx = nx.rem_euclid(tiles) as u32;
                self.0.contains(&DataTileID::with_zxy(id.overscaled_z, id.canonical.z, nx, ny as u32))
            })
        })
    }
}

/// The ideal and prefetched tile covers and source-bounds range computed for
/// one cover update.
pub(super) struct DesiredCovers {
    pub(super) ideal: Vec<OverscaledTileID>,
    pub(super) coarse: Vec<DataTileID>,
    pub(super) tile_range: Option<TileRange>,
}

impl DesiredCovers {
    /// A stand-in inherits the visibility of the region it covers. A
    /// parent shared with a camera tile still belongs in the camera pass.
    pub(super) fn shadow_only(&self, id: UnwrappedTileID, extra: &[UnwrappedTileID]) -> bool {
        if extra.is_empty() {
            return false;
        }
        if extra.binary_search(&id).is_ok() {
            return true;
        }
        for tile in extra {
            if id.is_child_of(tile) {
                return true;
            }
            if tile.is_child_of(&id) {
                return !self.ideal.iter().any(|ideal| {
                    let region = ideal.to_unwrapped();
                    region.is_child_of(&id) && extra.binary_search(&region).is_err()
                });
            }
        }
        false
    }
}

/// Refreshes an active cover tile if its recorded `source_version` lags behind
/// its origin, applying `Optional` necessity first when `id` is not a direct
/// target of the current cover update.
pub(super) fn refresh_if_stale_fallback(
    source: &mut SourceTiles,
    id: &DataTileID,
    wanted: &WantedTiles,
    ctx: &mut StoreContext,
) {
    let Some(version) = source.info.origin.as_deref().map(ErasedOrigin::source_version) else {
        return;
    };
    let stale =
        source.tiles.get(id).is_some_and(|slot| !slot.place.is_cached() && slot.tile.load.source_version != version);
    if stale {
        let downgrade = !wanted.contains(id);
        source.update(id, ctx, |tile| {
            if downgrade {
                tile.set_necessity(TileNecessity::Optional);
            }
            tile.refresh_if_stale();
        });
    }
}

/// [`CoverStorage`] adapter over [`SourceTiles`] for `plan_cover`.
pub(super) struct CoverTileStorage<'s, 'p> {
    pub(super) source: &'s mut SourceTiles,
    pub(super) ctx: &'s mut StoreContext,
    pub(super) style: &'s Arc<SourceStyle>,
    pub(super) parameters: &'s TileParameters<'p>,
    pub(super) wanted: &'s WantedTiles,
    pub(super) newly_added: &'s mut HashSet<DataTileID>,
}

impl CoverTileStorage<'_, '_> {
    fn read_status(&self, id: &DataTileID) -> Option<TileStatus> {
        match self.source.tiles.get(id) {
            Some(slot) if !slot.place.is_cached() => Some(TileStatus {
                renderable: slot.tile.is_renderable(),
                tried_optional: slot.tile.load.tried_optional,
                loaded: slot.tile.is_complete(),
                stand_in: slot.tile.load.stand_in,
            }),
            _ => None,
        }
    }
}

impl CoverStorage for CoverTileStorage<'_, '_> {
    fn status(&mut self, id: &DataTileID) -> Option<TileStatus> {
        refresh_if_stale_fallback(self.source, id, self.wanted, self.ctx);
        self.read_status(id)
    }

    fn ensure(&mut self, id: &DataTileID, necessity: TileNecessity, order: TileLoadOrder) -> Option<TileStatus> {
        let existing = self.source.tiles.get(id).is_some_and(|slot| !slot.place.is_cached());
        let mut newly_added = false;
        if !existing && !self.source.cache_pop(id, self.ctx) {
            let params = LayoutParams {
                mode: self.parameters.mode,
                pixel_ratio: self.parameters.pixel_ratio,
                subdivision_granularity: self.parameters.subdivision_granularity,
                has_sprite_providers: false,
                first_load: true,
            };
            self.source.add_tile(*id, params, self.ctx)?;
            newly_added = true;
            self.newly_added.insert(*id);
        }
        if let Some(slot) = self.source.tiles.get_mut(id) {
            slot.set_place(Place::Cover { order });
        }
        let style = self.style;
        let parameters = self.parameters;
        let is_direct_target = self.wanted.contains(id);
        let origin_version = self.source.info.origin.as_deref().map(ErasedOrigin::source_version);
        self.source.update(id, self.ctx, |tile| {
            if newly_added {
                tile.set_style(style, parameters.pixel_ratio, parameters.subdivision_granularity);
            }
            let stale = origin_version.is_some_and(|version| tile.tile().load.source_version != version);
            if tile.tile().load.necessity.is_none()
                || necessity == TileNecessity::Required
                || (stale && !is_direct_target)
            {
                tile.set_necessity(necessity);
            }
            tile.refresh_if_stale();
        });
        self.read_status(id)
    }

    fn for_each_renderable(&mut self, max_zoom: u8, f: &mut dyn FnMut(DataTileID)) {
        if let Some(version) = self.source.info.origin.as_deref().map(ErasedOrigin::source_version) {
            let stale: Vec<DataTileID> = self
                .source
                .cover()
                .filter(|tile| tile.id.canonical.z <= max_zoom && tile.load.source_version != version)
                .map(|tile| tile.id)
                .collect();
            for id in stale {
                refresh_if_stale_fallback(self.source, &id, self.wanted, self.ctx);
            }
        }
        for tile in self.source.cover() {
            if tile.is_renderable() && tile.id.canonical.z <= max_zoom {
                f(tile.id);
            }
        }
    }
}

/// Fades the rendered tiles that started rendering less than `duration` before
/// `now` in, each from the nearest loaded parent it started from, which stays
/// loaded for it, or from nothing. A tile rendered before that one of them now
/// covers stays rendered, fading out to it, while it fades in.
pub(super) fn fade_tiles(
    source: &mut SourceTiles,
    now: Instant,
    duration: Duration,
    scratch: &mut CoverScratch,
    ctx: &mut StoreContext,
) {
    scratch.fade_rendered.clear();
    scratch
        .fade_rendered
        .extend(source.rendered.iter().map(|(&id, entry)| (id, entry.key, entry.shown_since, entry.fade)));
    for i in 0..scratch.fade_rendered.len() {
        let Some(&(id, key, shown_since, started)) = scratch.fade_rendered.get(i) else {
            break;
        };
        let elapsed = shown_since.map(|since| now.saturating_duration_since(since));
        let fade = match elapsed {
            Some(elapsed) if elapsed < duration => {
                let parent = match started {
                    Some(started) => started
                        .parent
                        .filter(|parent| keep_parent(source, parent, &mut scratch.plan, &scratch.wanted, ctx)),
                    None => keep_loaded_parent(source, &key, &mut scratch.plan, &scratch.wanted, ctx),
                };
                Some(TileFade { parent, elapsed, fade_in: true })
            }
            _ => None,
        };
        if let Some(entry) = source.rendered.get_mut(&id) {
            entry.fade = fade;
        }
    }

    scratch.fade_previously.clear();
    scratch
        .fade_previously
        .extend(scratch.previously_rendered.iter().map(|(&id, entry)| (id, entry.key, entry.shown_since)));
    for i in 0..scratch.fade_previously.len() {
        let Some(&(id, key, shown_since)) = scratch.fade_previously.get(i) else {
            break;
        };
        if source.rendered.contains_key(&id) || scratch.relocated_prev.contains(&id) {
            continue;
        }
        refresh_if_stale_fallback(source, &key, &scratch.wanted, ctx);
        if !source.tile(&key).is_some_and(Tile::is_renderable) {
            continue;
        }
        let Some((parent, fade)) = rendered_above(source, &id).filter(|(_, fade)| fade.fade_in) else {
            continue;
        };
        // Optional, so that it requests nothing.
        scratch.plan.retain_optional_tail(key);
        let fade = TileFade { parent: Some(parent), elapsed: fade.elapsed, fade_in: false };
        source.rendered.insert(id, Rendered { shown_since, fade: Some(fade), ..Rendered::ideal(key) });
    }
}

/// The nearest loaded tile above `key`, which stays in the cover for this
/// update ([`keep_parent`]).
fn keep_loaded_parent(
    source: &mut SourceTiles,
    key: &DataTileID,
    plan: &mut CoverPlan,
    wanted: &WantedTiles,
    ctx: &mut StoreContext,
) -> Option<DataTileID> {
    for z in (0..key.overscaled_z).rev() {
        let parent = key.scaled_to(z);
        if keep_parent(source, &parent, plan, wanted, ctx) {
            return Some(parent);
        }
    }
    None
}

/// Keeps `parent`, a tile that another fades with, in the cover for this
/// update, from the cache if need be; whether it can, loaded.
fn keep_parent(
    source: &mut SourceTiles,
    parent: &DataTileID,
    plan: &mut CoverPlan,
    wanted: &WantedTiles,
    ctx: &mut StoreContext,
) -> bool {
    let in_cover = source.tiles.get(parent).is_some_and(|slot| !slot.place.is_cached());
    if !source.tile(parent).is_some_and(Tile::is_renderable) || (!in_cover && !source.cache_pop(parent, ctx)) {
        return false;
    }
    refresh_if_stale_fallback(source, parent, wanted, ctx);
    if !source.tile(parent).is_some_and(Tile::is_renderable) {
        return false;
    }
    // Optional, so that it requests nothing.
    plan.retain_optional_tail(*parent);
    true
}

/// The nearest tile above `id` that the update renders, past those that fade
/// out, with its fade, if it has one; `None` if an uncovered ideal region sits
/// between them.
fn rendered_above(source: &SourceTiles, id: &UnwrappedTileID) -> Option<(DataTileID, TileFade)> {
    for z in (0..id.canonical.z).rev() {
        let above = UnwrappedTileID::with_wrap(id.wrap, id.canonical.scaled_to(z));
        if source.occluders.binary_search(&above).is_ok() {
            return None;
        }
        if let Some(entry) = source.rendered.get(&above)
            && entry.fade.is_none_or(|fade| fade.fade_in)
        {
            return Some((entry.key, entry.fade?));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stand_ins_for_offscreen_shadows_stay_out_of_the_camera_unless_shared() {
        let extra = OverscaledTileID::from_zxy(3, 2, 2);
        let camera = OverscaledTileID::from_zxy(3, 4, 2);
        let mut cover = DesiredCovers { ideal: vec![extra, camera], coarse: Vec::new(), tile_range: None };
        let sun = [extra.to_unwrapped()];
        let parent = UnwrappedTileID::new(2, 1, 1);
        assert!(cover.shadow_only(parent, &sun));
        assert!(cover.shadow_only(UnwrappedTileID::new(4, 4, 5), &sun));
        assert!(!cover.shadow_only(UnwrappedTileID::new(4, 20, 5), &sun));
        assert!(!cover.shadow_only(camera.to_unwrapped(), &sun));
        cover.ideal.push(OverscaledTileID::from_zxy(3, 3, 2));
        assert!(!cover.shadow_only(parent, &sun));
    }
}
