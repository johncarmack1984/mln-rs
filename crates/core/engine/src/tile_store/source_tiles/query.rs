//! Rendered/source feature queries and world-wrap transitions for [`SourceTiles`].

use std::collections::{BTreeMap, BTreeSet};

use mln_style::collections::VecMap;
use mln_style::crs::WorldMapping;
use mln_style::{constants, sort};

use super::{Rendered, Slot, SourceTiles, TileFade};
use crate::camera::VerticalPerspectiveProjection;
use crate::query::feature_index::map_aligned_padding_scale;
use crate::tile::{OverscaledTileID, UnwrappedTileID};
use crate::tile_store::contents::{Contents, RenderedFeatureQuery};
use crate::tile_store::store::StoreContext;
use crate::tile_store::tile_mut::retire;

impl SourceTiles {
    /// The features the source's rendered tiles draw in `query.screen`, screen
    /// points from the top left, traced past the globe's limb
    /// ([`query_screen_geometry`](crate::query::feature_index::query_screen_geometry)).
    /// With `query.ground`, the ground a frame drew of the terrain, a point finds
    /// features where its line of sight first meets the ground; else, and
    /// where it meets none, on the flat map at sea level. Every rendered
    /// tile is a candidate for layers that stand on the ground
    /// ([`QueryGround::standing`](crate::query::feature_index::QueryGround::standing)).
    /// For `volume` layers, which draw 3D geometry, the candidates are those
    /// that stand anywhere along the query's lines of sight
    /// ([`QueryRegion::geometry`](crate::query::feature_index::QueryRegion::geometry)).
    pub(crate) fn query_rendered_features(
        &self,
        query: &RenderedFeatureQuery<'_>,
        volume: bool,
    ) -> Result<crate::query::feature_index::QueryResults, mln_style::error::Error> {
        use crate::camera::tile_coordinate::TileCoordinate;

        let &RenderedFeatureQuery { screen: geometry, ground, view, layers, .. } = query;
        let feature_state = &self.info.feature_state;

        let mut result = crate::query::feature_index::QueryResults::default();
        if self.rendered.is_empty() || geometry.is_empty() {
            return Ok(result);
        }

        let globe = view.is_globe();
        let on_ground = |p: &crate::geo::ScreenCoordinate| {
            let ground = ground?;
            view.ground_at_pixel(p, ground.elevation)
        };
        let mut whole_tiles = ground.is_some_and(|ground| ground.standing);
        let to_world = |p: &crate::geo::ScreenCoordinate| match on_ground(p) {
            // On the main world, where the globe's sea-level points are.
            Some(hit) if globe => mln_style::geometry::Point::new(hit.world.x.rem_euclid(1.0), hit.world.y),
            Some(hit) => mln_style::geometry::Point::new(hit.world.x, hit.world.y),
            None => view.tile_at_pixel(p, 0).p,
        };
        let on_planet = |p: &crate::geo::ScreenCoordinate| {
            VerticalPerspectiveProjection::screen_coordinate_hits_globe(view, p, 0.0) || on_ground(p).is_some()
        };

        let mut query_geometry: Vec<mln_style::geometry::Point<f64>> = geometry.iter().map(to_world).collect();

        // The bounding box of points, of which the geometry has at least one.
        let envelope = |points: &mut dyn Iterator<Item = (f64, f64)>| {
            let (mut min, mut max) = ((f64::INFINITY, f64::INFINITY), (f64::NEG_INFINITY, f64::NEG_INFINITY));
            for (x, y) in points {
                min = (f64::min(min.0, x), f64::min(min.1, y));
                max = (f64::max(max.0, x), f64::max(max.1, y));
            }
            (min, max)
        };

        if globe {
            // The globe has no world copies, so a box across the
            // antimeridian lands on the rest of the world, which shows when
            // its slightly shrunken corners fall outside it. It moves to the
            // copy west of the main world.
            let (mut screen_min, mut screen_max) = envelope(&mut geometry.iter().map(|p| (p.x, p.y)));
            let shrink = f64::min(screen_max.0 - screen_min.0, screen_max.1 - screen_min.1) * 0.001;
            screen_min.0 += shrink;
            screen_min.1 += shrink;
            screen_max.0 -= shrink;
            screen_max.1 -= shrink;
            let (bounds_min, bounds_max) = envelope(&mut query_geometry.iter().map(|p| (p.x, p.y)));
            // A corner past the planet stands for the nearest point on the
            // horizon, which tells nothing about the antimeridian: a check of
            // the corners alone would lose boxes that reach into space, such
            // as the whole view of a small globe. Such corners are left out,
            // and the box's center, when it is on the planet, decides by
            // longitude for them.
            let mut covered = true;
            let mut reaches_into_space = false;
            for corner in [
                crate::geo::ScreenCoordinate::new(screen_min.0, screen_min.1),
                crate::geo::ScreenCoordinate::new(screen_max.0, screen_min.1),
                crate::geo::ScreenCoordinate::new(screen_min.0, screen_max.1),
                crate::geo::ScreenCoordinate::new(screen_max.0, screen_max.1),
            ] {
                if !on_planet(&corner) {
                    reaches_into_space = true;
                    continue;
                }
                let c = to_world(&corner);
                covered =
                    covered && bounds_min.0 <= c.x && c.x <= bounds_max.0 && bounds_min.1 <= c.y && c.y <= bounds_max.1;
            }
            let center = crate::geo::ScreenCoordinate::new(
                f64::midpoint(screen_min.0, screen_max.0),
                f64::midpoint(screen_min.1, screen_max.1),
            );
            if reaches_into_space && on_planet(&center) {
                // The box's horizon points include the one due north or south
                // of the center, at its longitude: a center within rounding
                // of the box's edge is past it.
                const EDGE: f64 = 1e-9;
                let c = to_world(&center);
                covered = covered && bounds_min.0 + EDGE < c.x && c.x < bounds_max.0 - EDGE;
            }
            if !covered {
                for c in &mut query_geometry {
                    if c.x > 0.5 {
                        c.x -= 1.0;
                    }
                }
            }
        }

        // What a 3D layer draws in a line of sight stands between where the
        // view starts drawing at the near plane and either ground level or,
        // when content extends below ground, `min_content_elevation` along the
        // ray. On the globe, which draws no straight lines of sight to the
        // ground, every feature of a rendered tile is a candidate.
        if volume {
            let min_z = view.params().min_content_elevation;
            let mut endpoints = Vec::with_capacity(geometry.len() * (1 + usize::from(min_z < 0.0)));
            let mut all_valid = true;
            for p in geometry {
                let Some((near, far)) = view.line_of_sight(p) else {
                    all_valid = false;
                    break;
                };
                endpoints.push(mln_style::geometry::Point::new(near.x, near.y));
                if min_z < 0.0 {
                    let below = if far.z < min_z && near.z != far.z {
                        near.lerp(far, ((min_z - near.z) / (far.z - near.z)).clamp(0.0, 1.0))
                    } else {
                        far
                    };
                    endpoints.push(mln_style::geometry::Point::new(below.x, below.y));
                }
            }
            if all_valid {
                query_geometry.extend(endpoints);
            } else {
                whole_tiles = true;
            }
        }

        // The bounding box of the query.
        let (box_min, box_max) = envelope(&mut query_geometry.iter().map(|p| (p.x, p.y)));
        let box_min = mln_style::geometry::Point::new(box_min.0, box_min.1);
        let box_max = mln_style::geometry::Point::new(box_max.0, box_max.1);

        // Sorted by (z, y, x, wrap), so that a tile's world copies follow
        // one another.
        let mut sorted_tiles: Vec<(&UnwrappedTileID, &OverscaledTileID)> =
            self.rendered.iter().map(|(id, entry)| (id, &entry.key)).collect();
        sorted_tiles.sort_by_key(|(id, _)| (id.canonical.z, id.canonical.y, id.canonical.x, id.wrap));

        let max_pitch_scale_factor = view.max_pitch_scale_factor() as f32;

        // A feature is returned once per tile, though a flat map renders the
        // tile in each world copy, and the globe tests it at three copies and
        // can render it at two wraps: each rendered tile's features, less
        // those an earlier copy of its tile found, and where its tile's
        // first copy starts among them.
        let mut found_by_tile: Vec<(&UnwrappedTileID, crate::query::feature_index::QueryResults)> = Vec::new();
        let mut canonical_tile_start = 0;

        for (id, key) in sorted_tiles {
            let Some(tile) = self.tile(key) else {
                continue;
            };
            let Some(contents) = tile.contents().and_then(Contents::geometry) else {
                continue;
            };

            // 2 to the power of the zoom's distance above the tile's.
            let scale = (view.scale() / f64::from(1u32 << id.canonical.z)) as f32;
            let query_padding =
                f64::from(max_pitch_scale_factor * contents.query_padding(layers) * constants::EXTENT as f32)
                    / constants::TILE_SIZE_D
                    / f64::from(scale)
                    * map_aligned_padding_scale(view, id);

            if found_by_tile.get(canonical_tile_start).is_none_or(|(first, _)| first.canonical != id.canonical) {
                canonical_tile_start = found_by_tile.len();
            }
            let mut tile_found = crate::query::feature_index::QueryResults::default();

            // The query geometry lies on the main world or, across the
            // antimeridian, west of it, and its padding reaches past either
            // side of it: a globe tile is tested at its copies west of, on and
            // east of the main world, so that a query just west of the
            // antimeridian finds the features just east of it.
            let globe_copies = [
                UnwrappedTileID::with_wrap(-1, id.canonical),
                UnwrappedTileID::with_wrap(0, id.canonical),
                UnwrappedTileID::with_wrap(1, id.canonical),
            ];
            let copies: &[UnwrappedTileID] = if globe { &globe_copies } else { std::slice::from_ref(id) };
            for copy in copies {
                let tile_space_bounds_min = TileCoordinate::to_geometry_coordinate(copy, &box_min);
                if !whole_tiles
                    && (f64::from(tile_space_bounds_min.x) - query_padding >= f64::from(constants::EXTENT)
                        || f64::from(tile_space_bounds_min.y) - query_padding >= f64::from(constants::EXTENT))
                {
                    continue;
                }

                let tile_space_bounds_max = TileCoordinate::to_geometry_coordinate(copy, &box_max);
                if !whole_tiles
                    && (f64::from(tile_space_bounds_max.x) + query_padding < 0.0
                        || f64::from(tile_space_bounds_max.y) + query_padding < 0.0)
                {
                    continue;
                }

                let tile_space_query_geometry: mln_style::feature::GeometryCoordinates =
                    query_geometry.iter().map(|c| TileCoordinate::to_geometry_coordinate(copy, c)).collect();

                let mut found = crate::query::feature_index::QueryResults::default();
                contents.query_rendered_features(
                    &tile.id,
                    &mut found,
                    &tile_space_query_geometry,
                    whole_tiles,
                    query,
                    feature_state,
                )?;
                for (layer_id, features) in found {
                    let earlier: Vec<&[crate::query::feature_index::Found]> = found_by_tile[canonical_tile_start..]
                        .iter()
                        .filter_map(|(_, earlier)| earlier.get(&layer_id).map(Vec::as_slice))
                        .collect();
                    let layer_found = tile_found.entry(layer_id).or_default();
                    let end = layer_found.len();
                    for feature in features {
                        // `other == feature` compares the GeoJSON feature
                        // base: id, geometry and properties.
                        let same = |other: &crate::query::feature_index::Found| {
                            let (other, feature) = (&other.feature, &feature.feature);
                            other.id == feature.id
                                && other.geometry == feature.geometry
                                && other.properties == feature.properties
                        };
                        if !layer_found[..end].iter().chain(earlier.iter().copied().flatten()).any(same) {
                            layer_found.push(feature);
                        }
                    }
                }
            }
            found_by_tile.push((id, tile_found));
        }

        // A flat map returns the world copies' features west to east, by
        // (z, y, wrap, x).
        if !globe {
            sort::sort_by_key(&mut found_by_tile, |(id, _)| (id.canonical.z, id.canonical.y, id.wrap, id.canonical.x));
        }
        for (_, found) in found_by_tile {
            for (layer_id, features) in found {
                result.entry(layer_id).or_default().extend(features);
            }
        }

        Ok(result)
    }

    /// The features of the source's tiles that `options` select, in
    /// longitude/latitude as `world`, the map's mapping, gives them.
    pub(crate) fn query_source_features(
        &self,
        options: &crate::query::SourceQueryOptions,
        global_state: Option<&mln_style::expression::GlobalStateMap>,
        world: &WorldMapping,
    ) -> Result<Vec<crate::tile::feature::Feature>, mln_style::error::Error> {
        let mut result = Vec::new();
        for tile in self.cover() {
            if let Some(contents) = tile.contents().and_then(Contents::geometry) {
                contents.query_source_features(&tile.id, &mut result, options, global_state, world)?;
            }
        }
        Ok(result)
    }

    /// On the full globe every tile lives at wrap 0. When a view returns from
    /// the Mercator handover, move any cover tile left at another wrap back to
    /// wrap 0 instead of loading it again.
    pub(super) fn normalize_globe_wraps(&mut self, ctx: &mut StoreContext) {
        if !self.cover().any(|tile| tile.id.wrap != 0) {
            return;
        }
        let non_zero: Vec<OverscaledTileID> = self.cover().map(|tile| tile.id).filter(|id| id.wrap != 0).collect();
        for id in non_zero {
            let target = id.unwrap_to(0);
            if self.tiles.get(&target).is_some_and(|slot| !slot.place.is_cached()) {
                continue;
            }
            let rendered_id = id.to_unwrapped();
            self.rekey(&id, target, ctx);
            if let Some(entry) = self.rendered.remove(&rendered_id) {
                let fade =
                    entry.fade.map(|fade| TileFade { parent: fade.parent.map(|parent| parent.unwrap_to(0)), ..fade });
                self.rendered.entry(target.to_unwrapped()).or_insert(Rendered { key: target, fade, ..entry });
            }
        }
    }

    /// While the globe blends into Mercator, tiles follow the world copy the
    /// center has reached. A tile the cover now wants under another wrap moves
    /// there instead of loading again, which would leave its part of the globe
    /// bare until it did.
    pub(super) fn move_tiles_to_wanted_wraps(
        &mut self,
        ideal_tiles: &[OverscaledTileID],
        pan_tiles: &[OverscaledTileID],
        ctx: &mut StoreContext,
    ) {
        let mut wanted: BTreeSet<OverscaledTileID> = ideal_tiles.iter().copied().collect();
        wanted.extend(pan_tiles.iter().copied());
        for id in &wanted {
            if self.tiles.get(id).is_some_and(|slot| !slot.place.is_cached()) {
                continue;
            }
            let Some(loaded) = self
                .cover()
                .find(|tile| {
                    tile.id.overscaled_z == id.overscaled_z
                        && tile.id.canonical == id.canonical
                        && !wanted.contains(&tile.id)
                })
                .map(|tile| tile.id)
            else {
                continue;
            };
            let rendered_id = loaded.to_unwrapped();
            self.rekey(&loaded, *id, ctx);
            // An entry already at the key stays.
            if let Some(entry) = self.rendered.remove(&rendered_id) {
                self.rendered.entry(id.to_unwrapped()).or_insert(Rendered { key: *id, ..entry });
            }
        }
    }

    /// Reassigns the cover's tiles' wrap values when the map pans by whole
    /// worlds.
    ///
    /// On top of the regular z/x/y values, `TileIDs` have a `wrap` value that
    /// specify which copy of the world the tile belongs to. For example, at
    /// `lng: 10` you might render z/x/y/0 while at `lng: 370` you would
    /// render z/x/y/1.
    ///
    /// When lng values get wrapped (going from `lng: 370` to `long: 10`) you
    /// expect to see the same thing on the screen (370 degrees and 10
    /// degrees is the same place in the world) but all the `TileIDs` will have
    /// different wrap values.
    ///
    /// In order to make this transition seamless, we calculate the rounded
    /// difference of "worlds" between the last frame and the current frame.
    /// If the map panned by a world, then we can assign all the tiles new
    /// `TileIDs` with updated wrap values. For example, assign z/x/y/1 a new
    /// id: z/x/y/0. It is the same tile, just rendered in a different
    /// position.
    ///
    /// This enables us to reuse the tiles at more ideal locations and
    /// prevent flickering.
    pub(crate) fn handle_wrap_jump(&mut self, lng: f32, ctx: &mut StoreContext) {
        let lng_difference = lng - self.prev_lng;
        let world_difference = lng_difference / 360.0f32;
        let wrap_delta = world_difference.round() as i16;
        self.prev_lng = lng;
        if wrap_delta == 0 {
            return;
        }

        let cover: Vec<OverscaledTileID> = self.cover().map(|tile| tile.id).collect();
        let mut moved: Vec<Slot> = Vec::with_capacity(cover.len());
        let mut key_map: BTreeMap<OverscaledTileID, OverscaledTileID> = BTreeMap::new();
        for id in cover {
            if let Some(mut slot) = self.tiles.remove(&id) {
                let new_id = id.unwrap_to(id.wrap.wrapping_add(wrap_delta));
                key_map.insert(id, new_id);
                slot.tile.id = new_id;
                moved.push(slot);
            }
        }
        for slot in moved {
            let id = slot.tile.id;
            match self.tiles.get(&id) {
                // A cached tile at the id makes way for the cover's.
                Some(existing) if existing.place.is_cached() => self.release(&id, ctx),
                // `emplace` keeps the first tile with an id.
                Some(_) => {
                    retire(&self.info, slot.tile, ctx);
                    continue;
                }
                None => {}
            }
            self.tiles.insert(id, slot);
        }

        let mut new_render_tiles: VecMap<UnwrappedTileID, Rendered> = VecMap::default();
        for (id, entry) in std::mem::take(&mut self.rendered) {
            let new_id = id.unwrap_to(id.wrap.wrapping_add(wrap_delta));
            let moved = |key: OverscaledTileID| key_map.get(&key).copied().unwrap_or(key);
            let fade = entry.fade.map(|fade| TileFade { parent: fade.parent.map(moved), ..fade });
            new_render_tiles.entry(new_id).or_insert(Rendered { key: moved(entry.key), fade, ..entry });
        }
        self.rendered = new_render_tiles;
    }
}
