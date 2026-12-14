//! Pyramid cover planning and `RenderablesContext` implementation for [`SourceTiles`].

use std::sync::Arc;
use std::time::Duration;

use mln_style::collections::VecMap;
use mln_style::hash::HashSet;
use mln_style::range::Range;
use mln_style::time::Instant;

use super::{
    CoverUpdate, GLOBE_BASE_LEVEL_MAX_RADIUS, GLOBE_BASE_LEVEL_MAX_ZOOM, Place, Rendered, SourceTiles, TileFade,
};
use crate::layer::tile_layout::LayoutParams;
use crate::tile::tile_range::TileRange;
use crate::tile::{OverscaledTileID, UnwrappedTileID};
use crate::tile_store::store::StoreContext;
use crate::tile_store::tile::{Tile, TileLoadOrder, TileNecessity};
use crate::tile_store::tile_parameters::TileParameters;
use crate::tile_store::update_renderables::{PrefetchedTile, RenderablesContext};
use crate::worker::job::SourceStyle;

/// What a cover update builds and drops by its end, which the next update
/// fills again rather than allocating anew.
#[derive(Default)]
pub(super) struct CoverScratch {
    /// The tiles the passes retained.
    pub(super) retain: HashSet<OverscaledTileID>,
    /// The tiles the passes cover ([`CoverContext::pass_tiles`]).
    pub(super) pass_tiles: HashSet<OverscaledTileID>,
    /// What the update before rendered.
    pub(super) previously_rendered: VecMap<UnwrappedTileID, Rendered>,
    /// What the update before rendered, as the passes left it.
    pub(super) previously: Vec<(UnwrappedTileID, Rendered)>,
    pub(super) wanted: WantedTiles,
    /// The cover's tiles the passes didn't retain.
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

pub(super) struct CoverContext<'s, 'a, 'p> {
    pub(super) source: &'s mut SourceTiles,
    pub(super) ctx: &'s mut StoreContext,
    pub(super) previously_rendered: &'s mut VecMap<UnwrappedTileID, Rendered>,
    pub(super) retain: &'s mut HashSet<OverscaledTileID>,
    pub(super) style: &'s Arc<SourceStyle>,
    pub(super) update: &'s CoverUpdate<'a, 'p>,
    /// The tiles the passes cover: the coarse cover's, the terrain's reads
    /// and the view's.
    pub(super) pass_tiles: &'s HashSet<OverscaledTileID>,
    pub(super) tile_range: Option<&'s TileRange>,
    pub(super) needs_relayout: bool,
    /// The ideal pass renders; the pan pass doesn't.
    pub(super) render: bool,
    /// The tiles the pass has retained, nearest the view's centre first,
    /// each followed by the parents that stand in for it.
    pub(super) pass_rank: usize,
}

impl CoverContext<'_, '_, '_> {
    pub(super) fn tile(&self, key: &OverscaledTileID) -> Option<&Tile> {
        self.source.tile(key)
    }

    pub(super) fn in_cover(&self, key: &OverscaledTileID) -> bool {
        self.source.tiles.get(key).is_some_and(|slot| !slot.place.is_cached())
    }

    /// Fades the rendered tiles that started rendering less than `duration`
    /// before `now` in, each from the nearest loaded parent it started
    /// from, which stays loaded for it, or from nothing. A tile rendered
    /// before that one of them now covers stays rendered, fading out to it,
    /// while it fades in.
    pub(super) fn fade_tiles(&mut self, now: Instant, duration: Duration) {
        let rendered: Vec<(UnwrappedTileID, OverscaledTileID, Option<TileFade>)> =
            self.source.rendered.iter().map(|(id, entry)| (*id, entry.key, entry.fade)).collect();
        for (id, key, started) in rendered {
            let elapsed =
                self.tile(&key).and_then(|tile| tile.shown_since).map(|since| now.saturating_duration_since(since));
            let fade = match elapsed {
                Some(elapsed) if elapsed < duration => {
                    let parent = match started {
                        Some(started) => started.parent.filter(|parent| self.keep_parent(parent)),
                        None => self.keep_loaded_parent(&key),
                    };
                    Some(TileFade { parent, elapsed, fade_in: true })
                }
                _ => None,
            };
            if let Some(entry) = self.source.rendered.get_mut(&id) {
                entry.fade = fade;
            }
        }

        let previously: Vec<(UnwrappedTileID, OverscaledTileID)> =
            self.previously_rendered.iter().map(|(id, entry)| (*id, entry.key)).collect();
        for (id, key) in previously {
            if self.source.rendered.contains_key(&id) || !self.is_renderable(&key) {
                continue;
            }
            let Some((parent, fade)) = self.rendered_above(&id).filter(|(_, fade)| fade.fade_in) else {
                continue;
            };
            // Optional, so that it requests nothing.
            self.retain_tile(&key, TileNecessity::Optional);
            let fade = TileFade { parent: Some(parent), elapsed: fade.elapsed, fade_in: false };
            self.source.rendered.insert(id, Rendered { fade: Some(fade), ..Rendered::ideal(key) });
        }
    }

    /// The nearest loaded tile above `key`, which stays in the cover for
    /// this update ([`keep_parent`](Self::keep_parent)).
    pub(super) fn keep_loaded_parent(&mut self, key: &OverscaledTileID) -> Option<OverscaledTileID> {
        let parent = (0..key.overscaled_z).rev().map(|z| key.scaled_to(z)).find(|parent| self.is_renderable(parent))?;
        self.keep_parent(&parent).then_some(parent)
    }

    /// Keeps `parent`, a tile that another fades with, in the cover for this
    /// update, from the cache if need be; whether it can, loaded.
    pub(super) fn keep_parent(&mut self, parent: &OverscaledTileID) -> bool {
        if !self.is_renderable(parent) || (!self.in_cover(parent) && !self.source.cache_pop(parent, self.ctx)) {
            return false;
        }
        // Optional, so that it requests nothing.
        self.retain_tile(parent, TileNecessity::Optional);
        true
    }

    /// The nearest tile above `id` that the update renders, past those that
    /// fade out, with its fade, if it has one; `None` if an uncovered ideal
    /// region sits between them.
    pub(super) fn rendered_above(&self, id: &UnwrappedTileID) -> Option<(OverscaledTileID, TileFade)> {
        for z in (0..id.canonical.z).rev() {
            let above = UnwrappedTileID::with_wrap(id.wrap, id.canonical.scaled_to(z));
            if self.source.occluders.binary_search(&above).is_ok() {
                return None;
            }
            if let Some(entry) = self.source.rendered.get(&above)
                && entry.fade.is_none_or(|fade| fade.fade_in)
            {
                return Some((entry.key, entry.fade?));
            }
        }
        None
    }
}

impl RenderablesContext for CoverContext<'_, '_, '_> {
    fn existing_tile(&mut self, id: &OverscaledTileID) -> Option<OverscaledTileID> {
        self.in_cover(id).then_some(*id)
    }

    fn create_tile(&mut self, id: &OverscaledTileID) -> Option<OverscaledTileID> {
        if let Some(tile_range) = self.tile_range
            && !tile_range.contains(&id.canonical)
        {
            return None;
        }
        let parameters = self.update.parameters;
        let mut found = self.source.cache_pop(id, self.ctx);
        if !found && parameters.view.is_globe() {
            found = self.source.cache_pop_any_wrap(id, self.ctx);
        }
        // A tile cached before the pixel ratio changed lays out again as
        // it is retained.
        if found {
            return Some(*id);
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
        Some(*id)
    }

    fn retain_tile(&mut self, key: &OverscaledTileID, necessity: TileNecessity) {
        if self.tile(key).is_none() {
            return;
        }
        let first = self.retain.insert(*key);
        // A tile that a pass covers is required, also where a pass reaches
        // it first as a fallback, such as a view's tile that stands in for
        // the coarse tile above it until that loads: its necessity is set
        // only once a pass, and an optional one would stop it loading and
        // drop the request that keeps its data fresh.
        let necessity = if self.pass_tiles.contains(key) { TileNecessity::Required } else { necessity };
        if first {
            // The pan pass comes first, so a tile of both covers loads with
            // the coarse ones.
            let order =
                if self.render { TileLoadOrder::ideal(self.pass_rank) } else { TileLoadOrder::coarse(self.pass_rank) };
            self.pass_rank += 1;
            if let Some(slot) = self.source.tiles.get_mut(key).filter(|slot| !slot.place.is_cached()) {
                slot.set_place(Place::Cover { order });
            }
        }
        let parameters = self.update.parameters;
        let (style, needs_relayout) = (self.style, self.needs_relayout);
        self.source.update(key, self.ctx, |tile| {
            if first {
                tile.set_necessity(necessity);
            }
            // A new pixel ratio lays the tile out again, without the
            // relayout that drops the cached tiles.
            let pixel_ratio_changed =
                tile.tile().pipeline.layout().is_some_and(|layout| layout.params.pixel_ratio != parameters.pixel_ratio);
            if needs_relayout || pixel_ratio_changed {
                tile.set_style(style, parameters.pixel_ratio, parameters.subdivision_granularity);
            }
        });
    }

    fn render_tile(&mut self, id: &UnwrappedTileID, key: &OverscaledTileID) {
        if !self.render {
            return;
        }
        debug_assert!(self.tile(key).is_some_and(Tile::is_renderable));
        if self.source.rendered.contains_key(id) {
            return;
        }
        // Still rendering this tile, no need for special fading logic.
        let previous = self.previously_rendered.remove(id).filter(|previous| previous.key == *key);
        if previous.is_none() {
            // Fades start from the update that starts rendering the tile.
            if let Some(slot) = self.source.tiles.get_mut(key) {
                slot.tile.shown_since = self.update.parameters.time;
            }
        }
        // A fade in keeps the image it started from.
        let fade = previous.and_then(|previous| previous.fade).filter(|fade| fade.fade_in);
        self.source.rendered.insert(*id, Rendered { fade, ..Rendered::ideal(*key) });
    }

    fn occlude_tile(&mut self, id: &UnwrappedTileID) {
        if !self.render {
            return;
        }
        self.source.occluders.push(*id);
    }

    fn prefetched_tiles(&self) -> Vec<PrefetchedTile> {
        if !self.render {
            // The pan pass prefetches none.
            return Vec::new();
        }
        // The ideal pass: the cover's tiles.
        self.source.cover().map(|tile| (tile.id, tile.id)).collect()
    }

    fn is_renderable(&self, key: &OverscaledTileID) -> bool {
        self.tile(key).is_some_and(Tile::is_renderable)
    }

    fn has_tried_cache(&self, key: &OverscaledTileID) -> bool {
        self.tile(key).is_some_and(|tile| tile.load.tried_optional)
    }

    fn is_loaded(&self, key: &OverscaledTileID) -> bool {
        self.tile(key).is_some_and(Tile::is_settled)
    }

    fn lowest_stand_in(&self, key: &OverscaledTileID) -> Option<u8> {
        let tile = self.tile(key)?;
        tile.load.lowest_stand_in
    }
}
