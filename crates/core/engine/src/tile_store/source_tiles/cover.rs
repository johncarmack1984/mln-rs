//! Pyramid cover planning and fade helpers for [`SourceTiles`].

use std::sync::Arc;
use std::time::Duration;

use mln_style::collections::VecMap;
use mln_style::hash::HashSet;
use mln_style::range::Range;
use mln_style::time::Instant;

use super::{GLOBE_BASE_LEVEL_MAX_RADIUS, GLOBE_BASE_LEVEL_MAX_ZOOM, Rendered, SourceTiles, TileFade};
use crate::layer::tile_layout::LayoutParams;
use crate::tile::tile_range::TileRange;
use crate::tile::{OverscaledTileID, UnwrappedTileID};
use crate::tile_store::store::StoreContext;
use crate::tile_store::tile::Tile;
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
    /// Snapshot of entries left behind from `previously_rendered` for fade-out holds.
    pub(super) previously: Vec<(UnwrappedTileID, OverscaledTileID, Option<u64>)>,
    /// Snapshot of currently rendered entries during [`fade_tiles`].
    pub(super) fade_rendered: Vec<(UnwrappedTileID, OverscaledTileID, Option<Instant>, Option<TileFade>)>,
    /// Snapshot of previously rendered entries during [`fade_tiles`].
    pub(super) fade_previously: Vec<(UnwrappedTileID, OverscaledTileID, Option<Instant>)>,
    /// Scratch renderables list for `update_tile_masks`.
    pub(super) mask_renderables: Vec<(UnwrappedTileID, bool)>,
    /// Scratch occluders list for `update_tile_masks`.
    pub(super) mask_occluders: Vec<UnwrappedTileID>,
    /// Scratch output masks for `update_tile_masks`.
    pub(super) mask_results: Vec<TileMask>,
    pub(super) wanted: WantedTiles,
    /// The cover's tiles the plan didn't retain.
    pub(super) stale: Vec<OverscaledTileID>,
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

/// The tiles a view wants: its ideal and prefetched tiles.
#[derive(Default)]
pub(super) struct WantedTiles(HashSet<(u8, u8, u32, u32)>);

impl WantedTiles {
    /// Makes `ids` the wanted tiles.
    pub(super) fn set<'a>(&mut self, ids: impl Iterator<Item = &'a OverscaledTileID>) {
        self.0.clear();
        self.0.extend(ids.map(|id| (id.overscaled_z, id.canonical.z, id.canonical.x, id.canonical.y)));
    }

    /// Whether `id` is a wanted tile or next to one at its zoom level, in any
    /// world copy. A view that turns or swings back and forth shows such
    /// tiles at its edges for moments at a time.
    pub(super) fn is_near(&self, id: &OverscaledTileID) -> bool {
        let tiles = 1i64 << id.canonical.z;
        let (x, y) = (i64::from(id.canonical.x), i64::from(id.canonical.y));
        (y - 1..=y + 1).filter(|y| (0..tiles).contains(y)).any(|ny| {
            (x - 1..=x + 1).any(|nx| {
                let nx = nx.rem_euclid(tiles);
                self.0.contains(&(id.overscaled_z, id.canonical.z, nx as u32, ny as u32))
            })
        })
    }
}

/// The ideal and prefetched tile covers and source-bounds range computed for
/// one cover update.
pub(super) struct DesiredCovers {
    pub(super) ideal: Vec<OverscaledTileID>,
    pub(super) pan: Vec<OverscaledTileID>,
    pub(super) tile_range: Option<TileRange>,
}

/// [`CoverStorage`] adapter over [`SourceTiles`] for `plan_cover`.
pub(super) struct CoverTileStorage<'s, 'p> {
    pub(super) source: &'s mut SourceTiles,
    pub(super) ctx: &'s mut StoreContext,
    pub(super) style: &'s Arc<SourceStyle>,
    pub(super) parameters: &'s TileParameters<'p>,
}

impl CoverStorage for CoverTileStorage<'_, '_> {
    fn status(&self, id: &OverscaledTileID) -> Option<TileStatus> {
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

    fn create(&mut self, id: &OverscaledTileID) -> Option<TileStatus> {
        let parameters = self.parameters;
        let mut found = self.source.cache_pop(id, self.ctx);
        if !found && parameters.view.is_globe() {
            found = self.source.cache_pop_any_wrap(id, self.ctx);
        }
        // A tile cached before the pixel ratio changed lays out again when
        // retained tiles are applied after planning.
        if found {
            return self.status(id);
        }
        let params = LayoutParams {
            mode: parameters.mode,
            pixel_ratio: parameters.pixel_ratio,
            subdivision_granularity: parameters.subdivision_granularity,
            first_load: true,
        };
        // A flat map draws each world copy of a tile from a tile of its own,
        // which starts from a loaded copy rather than leave its world bare
        // until it has loaded and laid out the same data.
        self.source.add_tile(*id, params, !parameters.view.is_globe(), self.ctx)?;
        let style = self.style;
        self.source.update(id, self.ctx, |tile| {
            tile.set_style(style, params.pixel_ratio, params.subdivision_granularity);
        });
        self.status(id)
    }

    fn for_each_renderable(&self, max_zoom: u8, f: &mut dyn FnMut(OverscaledTileID)) {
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
                    Some(started) => {
                        started.parent.filter(|parent| keep_parent(source, parent, &mut scratch.plan, ctx))
                    }
                    None => keep_loaded_parent(source, &key, &mut scratch.plan, ctx),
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
        if source.rendered.contains_key(&id) || !source.tile(&key).is_some_and(Tile::is_renderable) {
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
    key: &OverscaledTileID,
    plan: &mut CoverPlan,
    ctx: &mut StoreContext,
) -> Option<OverscaledTileID> {
    let parent = (0..key.overscaled_z)
        .rev()
        .map(|z| key.scaled_to(z))
        .find(|parent| source.tile(parent).is_some_and(Tile::is_renderable))?;
    keep_parent(source, &parent, plan, ctx).then_some(parent)
}

/// Keeps `parent`, a tile that another fades with, in the cover for this
/// update, from the cache if need be; whether it can, loaded.
fn keep_parent(
    source: &mut SourceTiles,
    parent: &OverscaledTileID,
    plan: &mut CoverPlan,
    ctx: &mut StoreContext,
) -> bool {
    let in_cover = source.tiles.get(parent).is_some_and(|slot| !slot.place.is_cached());
    if !source.tile(parent).is_some_and(Tile::is_renderable) || (!in_cover && !source.cache_pop(parent, ctx)) {
        return false;
    }
    // Optional, so that it requests nothing.
    plan.retain_optional_tail(*parent);
    true
}

/// The nearest tile above `id` that the update renders, past those that fade
/// out, with its fade, if it has one; `None` if an uncovered ideal region sits
/// between them.
fn rendered_above(source: &SourceTiles, id: &UnwrappedTileID) -> Option<(OverscaledTileID, TileFade)> {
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
