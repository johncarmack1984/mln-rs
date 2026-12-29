//! Rendered and source feature queries for [`SourceTiles`].

use mln_style::crs::WorldMapping;
use mln_style::{constants, sort};

use super::SourceTiles;
use crate::camera::VerticalPerspectiveProjection;
use crate::query::feature_index::map_aligned_padding_scale;
use crate::tile::UnwrappedTileID;
use crate::tile_store::contents::{Contents, RenderedFeatureQuery};

impl SourceTiles {
    /// The features the source's rendered tiles draw in `query.screen`, screen
    /// points from the top left. The candidate footprint follows `geometry`,
    /// traced over terrain and past the globe's limb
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
        geometry: &[crate::geo::ScreenCoordinate],
        volume: bool,
    ) -> Result<crate::query::feature_index::QueryResults, mln_style::error::Error> {
        use crate::camera::tile_coordinate::TileCoordinate;

        let &RenderedFeatureQuery { ground, view, layers, .. } = query;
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
        let mut sorted_tiles: Vec<_> = self.rendered.iter().filter(|(_, entry)| !entry.shadow_only).collect();
        sorted_tiles.sort_by_key(|(id, _)| (id.canonical.z, id.canonical.y, id.canonical.x, id.wrap));

        let max_pitch_scale_factor = view.max_pitch_scale_factor() as f32;

        // A feature is returned once per tile, though a flat map renders the
        // tile in each world copy, and the globe tests it at three copies and
        // can render it at two wraps: each rendered tile's features, less
        // those an earlier copy of its tile found, and where its tile's
        // first copy starts among them.
        let mut found_by_tile: Vec<(&UnwrappedTileID, crate::query::feature_index::QueryResults)> = Vec::new();
        let mut canonical_tile_start = 0;

        for (id, entry) in sorted_tiles {
            let Some(tile) = self.tile(&entry.key) else {
                continue;
            };
            let Some(contents) = tile.contents().and_then(Contents::geometry) else {
                continue;
            };

            // 2 to the power of the zoom's distance above the tile's.
            let scale = (view.scale() / (1u64 << id.canonical.z) as f64) as f32;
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
                let copy_id = copy.overscale_to(tile.id.overscaled_z);
                contents.query_rendered_features(
                    (&copy_id, &entry.mask),
                    &mut found,
                    &tile_space_query_geometry,
                    whole_tiles,
                    query,
                    feature_state,
                )?;
                if found_by_tile.len() == canonical_tile_start && tile_found.is_empty() {
                    tile_found = found;
                    continue;
                }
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
            if result.is_empty() {
                result = found;
                continue;
            }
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
}
