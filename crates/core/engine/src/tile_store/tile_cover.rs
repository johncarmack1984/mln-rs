#[cfg(any(test, feature = "sqlite-cache"))]
use geo_types::Geometry;
#[cfg(test)]
use geo_types::{Coord, LineString, Polygon};
use glam::DVec3;
use mln_style::crs::MERCATOR;
#[cfg(test)]
use mln_style::error::Error;
use mln_style::geo::{LatLng, LatLngBounds, WrapMode};
use mln_style::geometry::Point;
use mln_style::math::{fmax, fmin};
use mln_style::range::Range;
use mln_style::tile_id::CanonicalTileID;
use mln_style::{constants, sort};

use crate::camera::{TileCoordinate, View};
use crate::geo::bounding_volumes::{Aabb, Frustum, IntersectionResult};
use crate::geo::world_size;
use crate::render::terrain::ElevationRanges;
use crate::tile::{OverscaledTileID, UnwrappedTileID};
#[cfg(any(test, feature = "sqlite-cache"))]
use crate::tile_store::tile_cover_impl::ScanCover;
use crate::tile_store::tile_lod::{DEFAULT_ZOOM_TOLERANCE, TileZoomFunction, elevation_for_tile_culling};

/// A corner of a `LatLngBounds` with its latitude clamped to
/// ±`LATITUDE_MAX`.
fn bounds_lat_lng(lat: f64, lon: f64) -> LatLng {
    LatLng::saturating(lat, lon, WrapMode::Unwrapped)
}

/// A callback for each span of a scan line: `(x0, x1, y)`.
type ScanLine<'a> = dyn FnMut(i32, i32, i32) + 'a;

// Taken from polymaps src/Layer.js
// https://github.com/simplegeo/polymaps/blob/master/src/Layer.js#L333-L383
#[derive(Clone, Copy, Debug)]
struct Edge {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    dx: f64,
    dy: f64,
}

impl Edge {
    fn new(mut a: Point<f64>, mut b: Point<f64>) -> Self {
        if a.y > b.y {
            std::mem::swap(&mut a, &mut b);
        }
        Edge { x0: a.x, y0: a.y, x1: b.x, y1: b.y, dx: b.x - a.x, dy: b.y - a.y }
    }
}

/// scan-line conversion
fn scan_spans(mut e0: Edge, mut e1: Edge, ymin: i32, ymax: i32, scan_line: &mut ScanLine<'_>) {
    let y0 = fmax(f64::from(ymin), e1.y0.floor());
    let y1 = fmin(f64::from(ymax), e1.y1.ceil());

    // sort edges by x-coordinate
    let swap = if e0.x0 == e1.x0 && e0.y0 == e1.y0 {
        e0.x0 + e1.dy / e0.dy * e0.dx < e1.x1
    } else {
        e0.x1 - e1.dy / e0.dy * e0.dx < e1.x0
    };
    if swap {
        std::mem::swap(&mut e0, &mut e1);
    }

    // scan lines!
    let m0 = e0.dx / e0.dy;
    let m1 = e1.dx / e1.dy;
    let d0 = if e0.dx > 0.0 { 1.0 } else { 0.0 }; // use y + 1 to compute x0
    let d1 = if e1.dx < 0.0 { 1.0 } else { 0.0 }; // use y + 1 to compute x1
    // `y0` and `y1` are whole numbers within `ymin..=ymax`.
    for y in (y0 as i32)..(y1 as i32) {
        let yf = f64::from(y);
        let x0 = m0 * fmax(0.0, fmin(e0.dy, yf + d0 - e0.y0)) + e0.x0;
        let x1 = m1 * fmax(0.0, fmin(e1.dy, yf + d1 - e1.y0)) + e1.x0;
        // Spans past the `i32` range saturate.
        scan_line(x1.floor() as i32, x0.ceil() as i32, y);
    }
}

/// scan-line conversion
fn scan_triangle(a: &Point<f64>, b: &Point<f64>, c: &Point<f64>, ymin: i32, ymax: i32, scan_line: &mut ScanLine<'_>) {
    let mut ab = Edge::new(*a, *b);
    let mut bc = Edge::new(*b, *c);
    let mut ca = Edge::new(*c, *a);

    // sort edges by y-length
    if ab.dy > bc.dy {
        std::mem::swap(&mut ab, &mut bc);
    }
    if ab.dy > ca.dy {
        std::mem::swap(&mut ab, &mut ca);
    }
    if bc.dy > ca.dy {
        std::mem::swap(&mut bc, &mut ca);
    }

    // scan span! scan span!
    // A NaN `dy` isn't flat and scans too.
    if ab.dy != 0.0 {
        scan_spans(ca, ab, ymin, ymax, scan_line);
    }
    if bc.dy != 0.0 {
        scan_spans(ca, bc, ymin, ymax, scan_line);
    }
}

/// The tiles at zoom `z` inside the quad `tl, tr, br, bl`, in tile units,
/// nearest `c` first.
fn tile_cover_points(
    tl: &Point<f64>,
    tr: &Point<f64>,
    br: &Point<f64>,
    bl: &Point<f64>,
    c: &Point<f64>,
    z: u8,
) -> Vec<UnwrappedTileID> {
    #[derive(Clone, Copy, Debug)]
    struct ID {
        x: i32,
        y: i32,
        sq_dist: f64,
    }

    let tiles = 1i32.wrapping_shl(u32::from(z));

    // skip the first few allocations, assuming we usually end up with at least a few tiles
    let mut t: Vec<ID> = Vec::with_capacity(8);

    {
        let mut scan_line = |x0: i32, x1: i32, y: i32| {
            if y >= 0 && y < tiles {
                let mut x = x0;
                while x < x1 {
                    let dx = f64::from(x) + 0.5 - c.x;
                    let dy = f64::from(y) + 0.5 - c.y;
                    t.push(ID { x, y, sq_dist: dx * dx + dy * dy });
                    x += 1;
                }
            }
        };

        // Divide the screen up in two triangles and scan each of them:
        // \---+
        // | \ |
        // +---\.
        scan_triangle(tl, tr, br, 0, tiles, &mut scan_line);
        scan_triangle(br, bl, tl, 0, tiles, &mut scan_line);
    }

    // Sort first by distance, then by x/y.
    sort::sort_by(&mut t, |a, b| a.sq_dist.total_cmp(&b.sq_dist).then((a.x, a.y).cmp(&(b.x, b.y))));

    // Erase duplicate tile IDs (they typically occur at the common side of both triangles).
    t.dedup_by(|b, a| a.x == b.x && a.y == b.y);

    let mut result = Vec::with_capacity(t.len());
    for id in &t {
        result.push(UnwrappedTileID::new(z, i64::from(id.x), i64::from(id.y)));
    }
    result
}

/// Helper class to stream tile-cover results per row
#[cfg(any(test, feature = "sqlite-cache"))]
pub(crate) struct TileCover {
    #[cfg(test)]
    scan: ScanCover,
}

#[cfg(any(test, feature = "sqlite-cache"))]
impl TileCover {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_from_bounds(bounds_: &LatLngBounds, z: u8) -> TileCover {
        let mut bounds = LatLngBounds::hull(
            bounds_lat_lng(f64::max(bounds_.south(), -constants::LATITUDE_MAX), bounds_.west()),
            bounds_lat_lng(f64::min(bounds_.north(), constants::LATITUDE_MAX), bounds_.east()),
        );

        if bounds.is_empty() || bounds.south() > constants::LATITUDE_MAX || bounds.north() < -constants::LATITUDE_MAX {
            bounds = LatLngBounds::world();
        }

        let sw = TileCoordinate::from_lat_lng(f64::from(z), &bounds.southwest(), &MERCATOR).p;
        let ne = TileCoordinate::from_lat_lng(f64::from(z), &bounds.northeast(), &MERCATOR).p;
        let se = TileCoordinate::from_lat_lng(f64::from(z), &bounds.southeast(), &MERCATOR).p;
        let nw = TileCoordinate::from_lat_lng(f64::from(z), &bounds.northwest(), &MERCATOR).p;

        let p = Polygon::new(LineString([sw, nw, ne, se, sw].map(Coord::from).to_vec()), Vec::new());
        TileCover { scan: ScanCover::new(i32::from(z), &Geometry::Polygon(p)) }
    }

    /// The cover at zoom `z` of `geom` in longitudes and latitudes. Fails
    /// with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a point
    /// that isn't a valid `LatLng`.
    #[cfg(test)]
    pub(crate) fn new_from_geometry(geom: &Geometry<f64>, z: u8) -> Result<TileCover, Error> {
        Ok(TileCover { scan: ScanCover::new_projected(i32::from(z), geom)? })
    }

    /// Calls `f` with each canonical tile of `world` at zoom `z` covered by
    /// `geom` (in world-square coordinates), respecting `world.valid_world_box()`
    /// and horizontal wrapping (`world.wraps()`, deduplicating wrapped columns).
    #[cfg(feature = "sqlite-cache")]
    pub(crate) fn cover_world_geometry(
        geom: &Geometry<f64>,
        world: &mln_style::crs::WorldMapping,
        z: u8,
        mut f: impl FnMut(CanonicalTileID),
    ) {
        let valid = world.valid_world_box();
        let wraps = world.wraps();
        let grid = 1i64 << u32::from(z.min(32));
        let mut seen_row: Option<u32> = None;
        let mut seen_x: mln_style::hash::HashSet<u32> = mln_style::hash::HashSet::default();
        let mut scan = ScanCover::new_in_world_square(i32::from(z), geom, world);
        while let Some((raw_x, y)) = scan.next_tile() {
            let x = if wraps {
                raw_x.rem_euclid(grid) as u32
            } else if (0..grid).contains(&raw_x) {
                raw_x as u32
            } else {
                continue;
            };
            if !valid.overlaps_tile(z, x, y) {
                continue;
            }
            if wraps {
                if seen_row != Some(y) {
                    seen_row = Some(y);
                    seen_x.clear();
                }
                if !seen_x.insert(x) {
                    continue;
                }
            }
            f(CanonicalTileID::new(z, x, y));
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn has_next(&self) -> bool {
        self.scan.has_next()
    }
}

#[cfg(test)]
impl Iterator for TileCover {
    type Item = UnwrappedTileID;

    fn next(&mut self) -> Option<UnwrappedTileID> {
        self.scan.next()
    }
}

/// The parameters of a tile cover, with a copy of the view they cover.
#[derive(Clone, Debug)]
pub struct TileCoverParameters {
    pub view: View,
    /// How many zoom levels a tile's zoom may be from the one its size on
    /// screen calls for before the cover picks it another: 0 gives every
    /// tile the zoom its size on screen calls for, and infinity gives every
    /// tile the nominal zoom.
    pub zoom_tolerance: f64,
    /// The zoom the source loads at the center of the view, shifted for its
    /// tile size and not yet clamped to its zoom range; the tiles' level of
    /// detail falls off from it.
    pub requested_zoom: Option<f64>,
    /// Whether the source rounds zooms to whole tiles, as raster sources do,
    /// instead of flooring them.
    pub round_zoom: bool,
    /// The highest the source's content may reach above the ground, in
    /// meters, such as its largest `symbol-height-offset`. On the globe,
    /// tiles under content this high stay while the content is in view.
    pub max_content_elevation: f64,
    /// Whether the content draws past its tiles' edges, as circles, lines
    /// and labels do. Mercator's cover then holds the tiles that only touch
    /// the view, as their content can reach into it.
    pub content_overflows: bool,
}

impl TileCoverParameters {
    /// Parameters for `view`, with the defaults for the other
    /// fields.
    pub(crate) fn new(view: View) -> Self {
        TileCoverParameters {
            view,
            zoom_tolerance: DEFAULT_ZOOM_TOLERANCE,
            requested_zoom: None,
            round_zoom: false,
            max_content_elevation: 0.0,
            content_overflows: true,
        }
    }
}

/// The zoom level of the tiles, `size` pixels wide, that cover a view at
/// `zoom`: the nearest level if `round_zoom`, else the level below.
#[must_use]
pub(crate) fn covering_zoom_level(zoom: f64, round_zoom: bool, size: u16) -> i32 {
    let mut zoom = zoom;
    zoom += (constants::TILE_SIZE_D / f64::from(size)).log2();
    if round_zoom { zoom.round() as i32 } else { zoom.floor() as i32 }
}

/// The globe tile cover. Tiles are tested against the camera
/// frustum in unit-sphere space with a convex bounding volume each, and
/// against the horizon plane, so the far side of the planet loads nothing.
mod globe {
    use std::cmp::Ordering;
    use std::f64::consts::PI;

    use glam::{DVec3, DVec4, Vec3Swizzles, Vec4Swizzles};
    use mln_style::geometry::Point;
    use mln_style::range::Range;
    use mln_style::tile_id::CanonicalTileID;
    use mln_style::{constants, sort};

    use super::TileCoverParameters;
    use crate::camera::VerticalPerspectiveProjection;
    use crate::geo::bounding_volumes::{Frustum, IntersectionResult};
    use crate::render::terrain::ElevationRanges;
    use crate::tile::{OverscaledTileID, UnwrappedTileID};
    use crate::tile_store::tile_lod::{
        MAX_MERCATOR_HORIZON_ANGLE_DEGREES, TileZoomFunction, elevation_for_tile_culling,
    };

    /// A tile's bounding volume in unit-sphere space: a box at zoom 0 and 1,
    /// a wedge with up to eight corners after.
    struct ConvexVolume {
        points: [DVec3; 8],
        point_count: usize,
        planes: [DVec4; 6],
    }

    impl ConvexVolume {
        fn new() -> Self {
            ConvexVolume { points: [DVec3::ZERO; 8], point_count: 0, planes: [DVec4::ZERO; 6] }
        }

        fn add_point(&mut self, point: DVec3) {
            debug_assert!(self.point_count < self.points.len());
            self.points[self.point_count] = point;
            self.point_count += 1;
        }

        fn points(&self) -> &[DVec3] {
            &self.points[..self.point_count]
        }
    }

    fn passes(plane: &DVec4, point: &DVec3) -> bool {
        plane.dot(point.extend(1.0)) >= 0.0
    }

    fn intersects_frustum(volume: &ConvexVolume, frustum: &Frustum) -> IntersectionResult {
        let mut fully_inside = true;
        for plane in frustum.planes() {
            let passed = volume.points().iter().filter(|point| passes(plane, point)).count();
            if passed == 0 {
                return IntersectionResult::Separate;
            }
            if passed < volume.point_count {
                fully_inside = false;
            }
        }
        if fully_inside {
            return IntersectionResult::Contains;
        }
        for plane in &volume.planes {
            let passed = frustum.points().iter().filter(|point| passes(plane, point)).count();
            if passed == 0 {
                return IntersectionResult::Separate;
            }
        }
        IntersectionResult::Intersects
    }

    /// The edge-cross-edge separating axes that [`intersects_frustum`] skips,
    /// matching [`Frustum::intersects_precise`] on Mercator.
    fn intersects_frustum_edges(volume: &ConvexVolume, frustum: &Frustum) -> bool {
        let p = frustum.points();
        let frustum_edges = [p[2] - p[3], p[0] - p[3], p[4] - p[0], p[5] - p[1], p[6] - p[2], p[7] - p[3]];
        let n_up = volume.planes[0].xyz();
        let n_north = volume.planes[2].xyz();
        let n_east = volume.planes[4].xyz();
        let n_west = volume.planes[5].xyz();
        let volume_edges =
            [n_up.cross(n_north), n_up.cross(n_east), n_up.cross(n_west), n_north.cross(n_east), n_north.cross(n_west)];
        for v_edge in &volume_edges {
            for f_edge in &frustum_edges {
                let axis = v_edge.cross(*f_edge);
                if axis.length_squared() <= 1e-24 {
                    continue;
                }
                let (v_min, v_max) = axis_min_max(axis, volume.points());
                let (f_min, f_max) = axis_min_max(axis, p);
                if f_max < v_min || f_min > v_max {
                    return false;
                }
            }
        }
        true
    }

    fn intersects_plane(volume: &ConvexVolume, plane: &DVec4) -> IntersectionResult {
        let positive = volume.points().iter().filter(|point| passes(plane, point)).count();
        if positive == volume.point_count {
            return IntersectionResult::Contains;
        }
        if positive == 0 {
            return IntersectionResult::Separate;
        }
        IntersectionResult::Intersects
    }

    fn is_tile_visible(frustum: &Frustum, volume: &ConvexVolume, plane: &DVec4) -> IntersectionResult {
        let frustum_test = intersects_frustum(volume, frustum);
        if frustum_test == IntersectionResult::Separate {
            return frustum_test;
        }
        let plane_test = intersects_plane(volume, plane);
        if plane_test == IntersectionResult::Separate {
            return IntersectionResult::Separate;
        }
        if frustum_test == IntersectionResult::Contains && plane_test == IntersectionResult::Contains {
            return IntersectionResult::Contains;
        }
        IntersectionResult::Intersects
    }

    fn three_plane_intersection(p0: DVec4, p1: DVec4, p2: DVec4) -> DVec3 {
        let (n0, n1, n2) = (p0.xyz(), p1.xyz(), p2.xyz());
        let det = n0.dot(n1.cross(n2));
        if det == 0.0 {
            return DVec3::ZERO;
        }
        (n1.cross(n2) * -p0.w - n2.cross(n0) * p1.w - n0.cross(n1) * p2.w) / det
    }

    fn aabb_volume(min: DVec3, max: DVec3) -> ConvexVolume {
        let mut volume = ConvexVolume::new();
        for i in 0..8 {
            volume.add_point(DVec3::new(
                if i & 1 != 0 { max.x } else { min.x },
                if i & 2 != 0 { max.y } else { min.y },
                if i & 4 != 0 { max.z } else { min.z },
            ));
        }
        volume.planes = [
            DVec4::new(-1.0, 0.0, 0.0, max.x),
            DVec4::new(1.0, 0.0, 0.0, -min.x),
            DVec4::new(0.0, -1.0, 0.0, max.y),
            DVec4::new(0.0, 1.0, 0.0, -min.y),
            DVec4::new(0.0, 0.0, -1.0, max.z),
            DVec4::new(0.0, 0.0, 1.0, -min.z),
        ];
        volume
    }

    fn axis_min_max(axis: DVec3, points: &[DVec3]) -> (f64, f64) {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for point in points {
            let dot = axis.dot(*point);
            min = f64::min(min, dot);
            max = f64::max(max, dot);
        }
        (min, max)
    }

    fn to_sphere(x: f64, y: f64, tile: &CanonicalTileID) -> DVec3 {
        VerticalPerspectiveProjection::tile_coordinates_to_sphere(
            &Point::new(x, y),
            &UnwrappedTileID::with_wrap(0, *tile),
        )
    }

    /// The volume of `tile` from `min_elevation` to `max_elevation`, in
    /// meters above the sphere's surface.
    fn tile_bounding_volume(tile: &CanonicalTileID, (min_elevation, max_elevation): (f64, f64)) -> ConvexVolume {
        // Distances from the planet's center in a world where the surface is
        // at 1.
        let min_radius = min_elevation / crate::geo::constants::EARTH_RADIUS_M + 1.0;
        let max_radius = max_elevation / crate::geo::constants::EARTH_RADIUS_M + 1.0;
        if tile.z == 0 {
            return aabb_volume(DVec3::splat(-max_radius), DVec3::splat(max_radius));
        }
        if tile.z == 1 {
            // X is 1 at lng 90E, Y is 1 at the north pole, Z is 1 at null
            // island.
            return aabb_volume(
                DVec3::new(
                    if tile.x == 0 { -max_radius } else { 0.0 },
                    if tile.y == 0 { 0.0 } else { -max_radius },
                    -max_radius,
                ),
                DVec3::new(
                    if tile.x == 0 { 0.0 } else { max_radius },
                    if tile.y == 0 { max_radius } else { 0.0 },
                    max_radius,
                ),
            );
        }
        let extent = f64::from(constants::EXTENT);
        let corners: [DVec3; 4] = [
            to_sphere(0.0, 0.0, tile),
            to_sphere(extent, 0.0, tile),
            to_sphere(extent, extent, tile),
            to_sphere(0.0, extent, tile),
        ];
        // Corners at both radii, a pole if the tile touches one, the center,
        // and the bulging edge midpoint.
        let mut extremes = [DVec3::ZERO; 11];
        let mut extreme_count = 0;
        for corner in &corners {
            extremes[extreme_count] = *corner * max_radius;
            extreme_count += 1;
        }
        if max_radius != min_radius {
            for corner in &corners {
                extremes[extreme_count] = *corner * min_radius;
                extreme_count += 1;
            }
        }
        let last_row: u32 = (1u32 << tile.z) - 1;
        if tile.y == 0 {
            extremes[extreme_count] = DVec3::Y;
            extreme_count += 1;
        }
        if tile.y == last_row {
            extremes[extreme_count] = DVec3::NEG_Y;
            extreme_count += 1;
        }

        // The up/down axis is the tile center; north/south is orthogonal to
        // it; the east and west planes follow the tile's meridian edges and
        // are not parallel, so the volume is a wedge rather than a box.
        let center = to_sphere(extent / 2.0, extent / 2.0, tile);
        let center_east = DVec3::Y.cross(center).normalize();
        let north = center.cross(center_east).normalize();
        let axis_east = corners[2].cross(corners[1]).normalize();
        let axis_west = corners[0].cross(corners[3]).normalize();

        extremes[extreme_count] = center * max_radius;
        extreme_count += 1;
        // The edge midpoint that bulges away from the center: the north edge
        // in the south hemisphere, the south edge in the north.
        extremes[extreme_count] = if tile.y >= (1u32 << tile.z) / 2 {
            to_sphere(extent / 2.0, 0.0, tile) * max_radius
        } else {
            to_sphere(extent / 2.0, extent, tile) * max_radius
        };
        extreme_count += 1;
        let extreme_span = &extremes[..extreme_count];

        let (up_min, up_max) = axis_min_max(center, extreme_span);
        let (north_min, north_max) = axis_min_max(north, extreme_span);
        let plane_up = (-center).extend(up_max);
        let plane_down = center.extend(-up_min);
        let plane_north = (-north).extend(north_max);
        let plane_south = north.extend(-north_min);
        let plane_east = axis_east.extend(0.0);
        let plane_west = axis_west.extend(0.0);

        let mut volume = ConvexVolume::new();
        if tile.y == 0 {
            volume.add_point(three_plane_intersection(plane_west, plane_east, plane_up));
            volume.add_point(three_plane_intersection(plane_west, plane_east, plane_down));
        } else {
            volume.add_point(three_plane_intersection(plane_north, plane_east, plane_up));
            volume.add_point(three_plane_intersection(plane_north, plane_east, plane_down));
            volume.add_point(three_plane_intersection(plane_north, plane_west, plane_up));
            volume.add_point(three_plane_intersection(plane_north, plane_west, plane_down));
        }
        if tile.y == last_row {
            volume.add_point(three_plane_intersection(plane_west, plane_east, plane_up));
            volume.add_point(three_plane_intersection(plane_west, plane_east, plane_down));
        } else {
            volume.add_point(three_plane_intersection(plane_south, plane_east, plane_up));
            volume.add_point(three_plane_intersection(plane_south, plane_east, plane_down));
            volume.add_point(three_plane_intersection(plane_south, plane_west, plane_up));
            volume.add_point(three_plane_intersection(plane_south, plane_west, plane_down));
        }
        volume.planes = [plane_up, plane_down, plane_north, plane_south, plane_east, plane_west];
        volume
    }

    // Distances below are in a world of size 1, to the nearer tile edge.
    fn distance_to_tile_simple(point: f64, tile: f64, tile_size: f64) -> f64 {
        let delta = point - tile;
        if delta < 0.0 { -delta } else { f64::max(0.0, delta - tile_size) }
    }

    /// The cosine of the latitude closest to the equator inside `tile`, where
    /// the Mercator tile spans the most arc on the unit sphere. Monotonically
    /// non-increasing down the quadtree.
    fn tile_max_cos_lat(tile: &CanonicalTileID) -> f64 {
        let scale = 1.0 / f64::from(1u32 << tile.z);
        let y_north = f64::from(tile.y) * scale;
        let y_south = f64::from(tile.y + 1) * scale;
        let y_eq = 0.5_f64.clamp(y_north, y_south);
        1.0 / (PI * (1.0 - 2.0 * y_eq)).cosh()
    }

    /// The point on `tile`'s unit-sphere patch nearest to the camera direction
    /// `camera_dir` (a unit vector from the planet's center toward the camera).
    fn nearest_point_on_tile_sphere(tile: &CanonicalTileID, camera_dir: DVec3) -> DVec3 {
        let scale = 1.0 / f64::from(1u32 << tile.z);
        let cam_lon = camera_dir.x.atan2(camera_dir.z);
        let lon = if tile.z == 0 {
            cam_lon
        } else {
            let lon_west = f64::from(tile.x) * scale * 2.0 * PI - PI;
            let lon_half = scale * PI;
            let lon_mid = lon_west + lon_half;
            let mut delta = (cam_lon - lon_mid).rem_euclid(2.0 * PI);
            if delta > PI {
                delta -= 2.0 * PI;
            }
            lon_mid + delta.clamp(-lon_half, lon_half)
        };

        let y_north = f64::from(tile.y) * scale;
        let y_south = f64::from(tile.y + 1) * scale;
        let lat_north = (PI * (1.0 - 2.0 * y_north)).sinh().atan();
        let lat_south = (PI * (1.0 - 2.0 * y_south)).sinh().atan();

        let cam_sin_lat = camera_dir.y.clamp(-1.0, 1.0);
        let cam_cos_lat = camera_dir.xz().length();
        let cos_dlon = (lon - cam_lon).cos();
        let lat = if cos_dlon > 0.0 {
            cam_sin_lat.atan2(cam_cos_lat * cos_dlon).clamp(lat_south, lat_north)
        } else {
            let dot_south = lat_south.sin() * cam_sin_lat + lat_south.cos() * cam_cos_lat * cos_dlon;
            let dot_north = lat_north.sin() * cam_sin_lat + lat_north.cos() * cam_cos_lat * cos_dlon;
            if dot_north >= dot_south { lat_north } else { lat_south }
        };
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = lon.sin_cos();
        DVec3::new(sin_lon * cos_lat, sin_lat, cos_lon * cos_lat)
    }

    /// The wrap that keeps a tile loaded while the view crosses the
    /// antimeridian.
    fn wrap_for(center_x: f64, tile: &CanonicalTileID) -> i16 {
        let scale = f64::from(1u32 << tile.z);
        let tile_size = 1.0 / scale;
        let tile_x = f64::from(tile.x) / scale;
        let current = distance_to_tile_simple(center_x, tile_x, tile_size);
        let left = distance_to_tile_simple(center_x, tile_x - 1.0, tile_size);
        let right = distance_to_tile_simple(center_x, tile_x + 1.0, tile_size);
        let smallest = f64::min(f64::min(current, left), right);
        if smallest == right {
            return 1;
        }
        if smallest == left {
            return -1;
        }
        0
    }

    /// The tiles of the globe view of `state`, each culled by the volume
    /// over the elevation range of the ground under it in `ranges`, while
    /// terrain draws, up to the flat culling allowance at least, or else
    /// over that allowance.
    pub(super) fn tile_cover(
        state: &TileCoverParameters,
        z: u8,
        zoom_range: Range<u8>,
        overscaled_z: Option<u8>,
        ranges: Option<&ElevationRanges>,
    ) -> Vec<OverscaledTileID> {
        #[derive(Clone, Copy, Debug)]
        struct Node {
            zoom: u8,
            x: u32,
            y: u32,
            fully_visible: bool,
        }

        #[derive(Clone, Copy, Debug)]
        struct ResultTile {
            id: OverscaledTileID,
            sqr_dist: f64,
        }

        let transform = &state.view;
        let projection = transform.projection_data(&UnwrappedTileID::new(0, 0, 0));
        let Some(inverse) = projection.main_matrix.try_inverse() else {
            return Vec::new();
        };
        // The globe matrix has no Mercator y flip, which reverses the winding
        // the plane normals come from. The far plane stops at the horizon, so
        // the frustum's corners bound the visible cap and not the space behind
        // the planet.
        let horizon = projection.clipping_plane;
        let frustum = Frustum::from_inv_proj_matrix(&inverse, 1.0, 0.0, /*flipped_y*/ true, Some(horizon));
        // Both the horizon plane and the far plane assume ground at sea
        // level. A point raised to radius r, in planet radii, stays in view
        // up to acos(1/r) past the sea-level horizon and sqrt(r^2 - 1)
        // farther away, so for a tile whose ground and content reach
        // `elevation` meters both move back by as much.
        let normal_length = horizon.xyz().length();
        let camera = transform.globe_camera_position();
        let camera_length = camera.length();
        if !camera_length.is_finite() || camera_length <= 0.0 {
            return Vec::new();
        }
        let camera_dir = camera / camera_length;
        let culling_limits = |elevation: f64| {
            if elevation <= 0.0 || normal_length <= 0.0 {
                return (frustum.clone(), horizon);
            }
            let shell_radius = 1.0 + elevation / crate::geo::constants::EARTH_RADIUS_M;
            let horizon_cos = (-horizon.w / normal_length).clamp(-1.0, 1.0);
            let shell_cos = (horizon_cos.acos() + (1.0 / shell_radius).acos()).cos();
            let culling_horizon = DVec4::from((horizon.xyz(), -shell_cos * normal_length));
            (frustum.with_far_plane_pushed((shell_radius * shell_radius - 1.0).sqrt(), camera), culling_horizon)
        };
        let flat_limits = culling_limits(state.max_content_elevation);

        // Tiles nearer the camera or closer to the equator than the center
        // may load finer than the nominal zoom, up to the source's maximum.
        let max_zoom = zoom_range.max;
        let min_zoom = zoom_range.min;
        let overscaled_zoom = std::cmp::max(overscaled_z.unwrap_or(z), max_zoom);
        let transform_zoom = transform.zoom();
        let requested_center_zoom =
            state.requested_zoom.unwrap_or(transform_zoom + (f64::from(z) - transform_zoom.floor()));
        let whole_zoom = |zoom: f64| if state.round_zoom { zoom.round() } else { zoom.floor() };

        let center_lat_lng = transform.center(mln_style::geo::WrapMode::Unwrapped);
        let equator_shift = transform.params().projection.zoom_delta_for_latitudes(center_lat_lng.latitude(), 0.0);
        let center_unit = VerticalPerspectiveProjection::surface_vector(&center_lat_lng);
        // Over terrain, the center at its altitude, where the camera stands
        // it on the ground. Without terrain the ground is at sea level, as
        // Mercator's cover measures it.
        let center_altitude = if ranges.is_some() { transform.center_altitude() } else { 0.0 };
        let center_radius = 1.0 + center_altitude / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS;
        let center_to_camera = camera - center_unit * center_radius;
        let distance_to_center_3d = center_to_camera.length();
        let center_cos_pitch = if distance_to_center_3d > 0.0 {
            (center_unit.dot(center_to_camera) / distance_to_center_3d).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let distance_z = distance_to_center_3d * center_cos_pitch;

        // Wraps follow the center only while blending into Mercator, whose
        // flat projection places tiles by wrap; on the full globe every tile
        // stays at wrap 0.
        let uses_wraps = transform.projection_transition() < 1.0;
        let center_world_x = transform.world().world_from_lat_lng(&center_lat_lng).x;
        let center_world = center_world_x.floor();
        let first_copy_center_x = center_world_x - center_world;

        let fov_degrees = transform.fov() * 180.0 / PI;
        let tile_zoom = TileZoomFunction::new(
            fov_degrees,
            state.zoom_tolerance,
            requested_center_zoom,
            distance_z,
            distance_to_center_3d,
        );
        let min_cos_incidence = mln_style::math::deg2rad(MAX_MERCATOR_HORIZON_ANGLE_DEGREES).cos();
        let culling_elevation = elevation_for_tile_culling(
            transform.upright_pitch_and_roll().0 * 180.0 / PI,
            fov_degrees,
            center_altitude,
            state.max_content_elevation,
        );
        let allowance = (f64::min(0.0, culling_elevation), f64::max(0.0, culling_elevation));

        let mut stack: Vec<Node> = Vec::with_capacity(64);
        let mut result: Vec<ResultTile> = Vec::with_capacity(64);
        stack.push(Node { zoom: 0, x: 0, y: 0, fully_visible: false });

        while let Some(mut node) = stack.pop() {
            let tile = CanonicalTileID::new(node.zoom, node.x, node.y);
            // A volume reaches up to the content on its highest ground, and
            // to the allowance, and so to sea level, at least: the horizon
            // plane is the sea-level sphere's, which ground wholly below sea
            // level under a camera near the surface can lie behind.
            let range = ranges.and_then(|ranges| ranges.range(tile));
            let elevations = range.map_or(allowance, |(lowest, highest)| {
                (lowest, (highest + state.max_content_elevation).max(allowance.1))
            });
            let volume = tile_bounding_volume(&tile, elevations);

            let raised_limits = if node.fully_visible {
                None
            } else {
                range.map(|(_, highest)| culling_limits(highest + state.max_content_elevation))
            };
            if !node.fully_visible {
                // The content stands on the ground, as high as that reaches.
                let (frustum, culling_horizon) = raised_limits.as_ref().unwrap_or(&flat_limits);
                let intersection = is_tile_visible(frustum, &volume, culling_horizon);
                if intersection == IntersectionResult::Separate {
                    continue;
                }
                node.fully_visible = intersection == IntersectionResult::Contains;
            }

            let nearest = nearest_point_on_tile_sphere(&tile, camera_dir);
            let to_camera = camera - nearest * center_radius;
            let dist_3d = to_camera.length();
            let cos_incidence =
                if dist_3d > 0.0 { (nearest.dot(to_camera) / dist_3d).clamp(min_cos_incidence, 1.0) } else { 1.0 };
            let latitude_offset = tile_max_cos_lat(&tile).log2() + equator_shift;
            let desired_z = whole_zoom(tile_zoom.zoom_for_sphere(dist_3d, cos_incidence, latitude_offset));
            let target_zoom = desired_z.clamp(0.0, f64::from(max_zoom)) as u8;

            if node.zoom >= target_zoom {
                if node.zoom < min_zoom {
                    continue;
                }
                if !node.fully_visible {
                    let (frustum, _) = raised_limits.as_ref().unwrap_or(&flat_limits);
                    if !intersects_frustum_edges(&volume, frustum) {
                        continue;
                    }
                }
                let wrap = if uses_wraps {
                    (f64::from(wrap_for(first_copy_center_x, &tile)) + center_world) as i16
                } else {
                    0
                };
                // Nearest the view's center on the sphere first: `1 - dot`
                // equals half the squared chord distance and stays exact across
                // a row around a pole, where `center_unit` is `(0, ±1, 0)`.
                let extent = f64::from(constants::EXTENT);
                let tile_center = to_sphere(extent / 2.0, extent / 2.0, &tile);
                let sqr_dist = 1.0 - tile_center.dot(center_unit);
                result.push(ResultTile {
                    id: OverscaledTileID::with_zxy(
                        if node.zoom == max_zoom { overscaled_zoom } else { node.zoom },
                        wrap,
                        node.zoom,
                        node.x,
                        node.y,
                    ),
                    sqr_dist,
                });
                continue;
            }
            for i in 0..4u32 {
                stack.push(Node {
                    zoom: node.zoom + 1,
                    x: (node.x << 1) + (i % 2),
                    y: (node.y << 1) + (i >> 1),
                    fully_visible: node.fully_visible,
                });
            }
        }

        // The sort is stable: equally distant tiles, as around a pole, keep
        // the order they were found in.
        sort::sort_by(&mut result, |a, b| {
            if a.sqr_dist < b.sqr_dist {
                Ordering::Less
            } else if b.sqr_dist < a.sqr_dist {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        });
        result.iter().map(|tile| tile.id).collect()
    }

    pub(super) fn level_cover(
        state: &TileCoverParameters,
        z: u8,
        zoom_range: Range<u8>,
        overscaled_z: Option<u8>,
    ) -> Vec<OverscaledTileID> {
        let uses_wraps = state.view.projection_transition() < 1.0;
        let center = state.view.world().world_from_lat_lng(&state.view.center(mln_style::geo::WrapMode::Unwrapped));
        let center_world = center.x.floor();
        let first_copy_center_x = center.x - center_world;
        let overscaled_zoom =
            if z == zoom_range.max { std::cmp::max(overscaled_z.unwrap_or(z), zoom_range.max) } else { z };
        let tiles_per_side = 1u32 << z;
        let mut result = Vec::with_capacity((tiles_per_side * tiles_per_side) as usize);
        for y in 0..tiles_per_side {
            for x in 0..tiles_per_side {
                let wrap = if uses_wraps {
                    (f64::from(wrap_for(first_copy_center_x, &CanonicalTileID::new(z, x, y))) + center_world) as i16
                } else {
                    0
                };
                result.push(OverscaledTileID::with_zxy(overscaled_zoom, wrap, z, x, y));
            }
        }
        result
    }
}

/// Every tile of zoom `z`, the ones behind the planet too, under the ids the
/// globe's [`tile_cover`] gives the visible ones: the same wraps, and the same
/// overscaled zoom for `zoom_range` and `overscaled_z`.
pub(crate) fn globe_level_cover(
    state: &TileCoverParameters,
    z: u8,
    zoom_range: Range<u8>,
    overscaled_z: Option<u8>,
) -> Vec<OverscaledTileID> {
    globe::level_cover(state, z, zoom_range, overscaled_z)
}

/// The tiles that cover the view of `state`, nearest its center first: on
/// the globe, the globe's cover.
///
/// `z` is the cover's nominal zoom, the zoom of a tile at the view's
/// center, at most `zoom_range.max`. A tile's own zoom, within `zoom_range`,
/// is finer or coarser than that where its size on screen calls for a zoom
/// more than the tolerance away ([`TileCoverParameters::zoom_tolerance`]). A
/// tile at the range's maximum takes the overscaled zoom `overscaled_z`, the
/// nominal zoom before the clamp, for a source that cuts overscaled tiles;
/// `None` keeps every tile at its own zoom.
#[must_use]
pub fn tile_cover(
    state: &TileCoverParameters,
    z: u8,
    zoom_range: Range<u8>,
    overscaled_z: Option<u8>,
) -> Vec<OverscaledTileID> {
    if state.view.is_globe() {
        return globe::tile_cover(state, z, zoom_range, overscaled_z, None);
    }
    mercator_tile_cover(state, z, zoom_range, overscaled_z, None)
}

/// The cover of a view over terrain, and of every source while terrain
/// draws: [`tile_cover`], with each tile culled by the elevation range of
/// its ground in `ranges` and the content standing on it.
pub(crate) fn terrain_tile_cover(
    state: &TileCoverParameters,
    z: u8,
    zoom_range: Range<u8>,
    overscaled_z: Option<u8>,
    ranges: &ElevationRanges,
) -> Vec<OverscaledTileID> {
    if state.view.is_globe() {
        return globe::tile_cover(state, z, zoom_range, overscaled_z, Some(ranges));
    }
    mercator_tile_cover(state, z, zoom_range, overscaled_z, Some(ranges))
}

/// The Mercator cover of [`tile_cover`] and [`terrain_tile_cover`]. Each
/// tile is culled by a box from its ground to the content standing on it:
/// the elevation range of its ground in `ranges` raised by the content,
/// or, where the range isn't known, the flat culling allowance.
fn mercator_tile_cover(
    state: &TileCoverParameters,
    z: u8,
    zoom_range: Range<u8>,
    overscaled_z: Option<u8>,
    ranges: Option<&ElevationRanges>,
) -> Vec<OverscaledTileID> {
    #[derive(Clone, Copy, Debug)]
    struct Node {
        zoom: u8,
        x: u32,
        y: u32,
        wrap: i16,
        fully_visible: bool,
    }

    let transform = &state.view;
    let num_tiles = 2.0f64.powi(i32::from(z));
    let world_size = world_size(transform.scale());
    // The camera, in units of the world's width; it is above the center,
    // which over terrain is at its altitude.
    let Some(camera) = transform.free_camera_options().position else {
        return Vec::new();
    };
    // x and y in tiles of zoom `z`, z in meters, as the boxes are.
    let frustum =
        Frustum::from_inv_proj_matrix_metres(&transform.inverse_projection_matrix(), world_size, f64::from(z));

    let center = transform.center_world();
    let meters_per_world = transform.meters_per_pixel() * world_size;
    let center = DVec3::new(center.x, center.y, transform.center_altitude() / meters_per_world);
    let distance_z = (center.z - camera.z).abs();
    let distance_to_center_3d = (center.x - camera.x).hypot(center.y - camera.y).hypot(distance_z);
    let requested_center_zoom =
        state.requested_zoom.unwrap_or(transform.zoom() + (f64::from(z) - transform.zoom().floor()));
    let tile_zoom = TileZoomFunction::new(
        transform.fov().to_degrees(),
        state.zoom_tolerance,
        requested_center_zoom,
        distance_z,
        distance_to_center_3d,
    );
    let whole_zoom = |zoom: f64| if state.round_zoom { zoom.round() } else { zoom.floor() };

    // A tile reaches from its ground (extended down by any below-ground
    // content) to the content standing on it. Where its ground isn't known,
    // near the horizon it reaches up to the tallest feature a tile might hold,
    // so a building near the camera is kept while its roof is on screen.
    let min_content = transform.params().min_content_elevation.min(0.0);
    let culling_elevation = elevation_for_tile_culling(
        transform.upright_pitch_and_roll().0.to_degrees(),
        transform.fov().to_degrees(),
        transform.center_altitude(),
        state.max_content_elevation,
    );
    let allowance = (f64::min(min_content, culling_elevation), f64::max(0.0, culling_elevation));
    let elevations = |tile: CanonicalTileID| {
        ranges
            .and_then(|ranges| ranges.range(tile))
            .map_or(allowance, |(lowest, highest)| (lowest + min_content, highest + state.max_content_elevation))
    };

    // A tile that touches the view's edge is in it when its content
    // overflows. The frustum's planes land only to within a tiny fraction of
    // a pixel, so a touching tile grows by a sixteenth of one to reach them.
    let edge = if state.content_overflows { num_tiles / world_size / 16.0 } else { 0.0 };
    let edge = DVec3::new(edge, edge, 0.0);

    let mut stack: Vec<Node> = Vec::with_capacity(128);
    let mut result: Vec<(OverscaledTileID, f64)> = Vec::with_capacity(64);
    // In a world that wraps, the cover reaches three copies of the world to
    // both sides of the one the center is in, as far as tile IDs reach.
    let wraps = transform.world().wraps();
    let home = if wraps { transform.center_world().x.floor() } else { 0.0 };
    let root = |offset: i16| {
        let wrap = home + f64::from(offset);
        (f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&wrap).then_some(Node {
            zoom: 0,
            x: 0,
            y: 0,
            wrap: wrap as i16,
            fully_visible: false,
        })
    };
    if wraps {
        for i in 1..=3i16 {
            stack.extend(root(-i));
            stack.extend(root(i));
        }
    }
    stack.extend(root(0));

    let valid = transform.world().valid_world_box();

    while let Some(mut node) = stack.pop() {
        if !valid.overlaps_tile(node.zoom, node.x, node.y) {
            continue;
        }
        let tile = CanonicalTileID::new(node.zoom, node.x, node.y);
        let (min_elevation, max_elevation) = elevations(tile);
        let side = num_tiles / 2.0f64.powi(i32::from(node.zoom));
        let corner = DVec3::new(
            f64::from(node.wrap) * num_tiles + f64::from(node.x) * side,
            f64::from(node.y) * side,
            min_elevation,
        );
        let culling_box = Aabb::new(corner - edge, DVec3::new(corner.x + side, corner.y + side, max_elevation) + edge);

        if !node.fully_visible {
            let intersection = frustum.intersects(&culling_box);
            if intersection == IntersectionResult::Separate {
                continue;
            }
            node.fully_visible = intersection == IntersectionResult::Contains;
        }

        // A tile's detail goes by its ground footprint.
        let ground = Aabb::new(corner.with_z(0.0), DVec3::new(corner.x + side, corner.y + side, 0.0));
        let distance = (ground.distance_xyz(camera * num_tiles) / num_tiles).truncate();
        let desired_z = f64::max(0.0, whole_zoom(tile_zoom.zoom_for(distance.length())));
        let target_zoom = f64::min(desired_z, f64::from(zoom_range.max)) as u8;

        if node.zoom < target_zoom {
            for i in 0..4u32 {
                stack.push(Node {
                    zoom: node.zoom + 1,
                    x: (node.x << 1) + (i % 2),
                    y: (node.y << 1) + (i >> 1),
                    wrap: node.wrap,
                    fully_visible: node.fully_visible,
                });
            }
            continue;
        }
        // Too coarse for the source, which has no tile to show there.
        if node.zoom < zoom_range.min {
            continue;
        }
        // The precise test culls the few boxes the quick one lets through.
        if !node.fully_visible && frustum.intersects_precise(&culling_box, true) == IntersectionResult::Separate {
            continue;
        }
        // A tile at the source's finest zoom holds the same data whatever
        // zoom it is laid out for, so it keeps the map's.
        let overscaled_zoom =
            if node.zoom == zoom_range.max { overscaled_z.map_or(node.zoom, |z| z.max(node.zoom)) } else { node.zoom };
        // The sort key: the tile's own x and y, whatever its zoom, against
        // the center at the nominal zoom.
        let dx = f64::from(node.wrap) * num_tiles + f64::from(node.x) + 0.5 - center.x * num_tiles;
        let dy = f64::from(node.y) + 0.5 - center.y * num_tiles;
        result.push((
            OverscaledTileID::with_zxy(overscaled_zoom, node.wrap, node.zoom, node.x, node.y),
            dx * dx + dy * dy,
        ));
    }

    sort_by_distance(&mut result, |tile| tile.1);
    result.into_iter().map(|tile| tile.0).collect()
}

/// Sorts `tiles` nearest first by `sqr_dist`. The sort is stable: equally
/// distant tiles keep the order they were found in.
fn sort_by_distance<T>(tiles: &mut [T], sqr_dist: impl Fn(&T) -> f64) {
    sort::sort_by(tiles, |a, b| sqr_dist(a).total_cmp(&sqr_dist(b)));
}

#[must_use]
pub fn tile_cover_bounds(bounds_: &LatLngBounds, z: u8) -> Vec<UnwrappedTileID> {
    if bounds_.is_empty() || bounds_.south() > constants::LATITUDE_MAX || bounds_.north() < -constants::LATITUDE_MAX {
        return Vec::new();
    }

    let bounds = LatLngBounds::hull(
        bounds_lat_lng(f64::max(bounds_.south(), -constants::LATITUDE_MAX), bounds_.west()),
        bounds_lat_lng(f64::min(bounds_.north(), constants::LATITUDE_MAX), bounds_.east()),
    );

    let zoom = f64::from(z);
    tile_cover_points(
        &TileCoordinate::from_lat_lng(zoom, &bounds.northwest(), &MERCATOR).p,
        &TileCoordinate::from_lat_lng(zoom, &bounds.northeast(), &MERCATOR).p,
        &TileCoordinate::from_lat_lng(zoom, &bounds.southeast(), &MERCATOR).p,
        &TileCoordinate::from_lat_lng(zoom, &bounds.southwest(), &MERCATOR).p,
        &TileCoordinate::from_lat_lng(zoom, &bounds.center(), &MERCATOR).p,
        z,
    )
}

#[cfg(test)]
pub(crate) fn tile_cover_geometry(geometry: &Geometry<f64>, z: u8) -> Result<Vec<UnwrappedTileID>, Error> {
    let mut result = Vec::new();
    let mut tc = TileCover::new_from_geometry(geometry, z)?;
    while tc.has_next() {
        result.push(tc.next().expect("has_next"));
    }

    Ok(result)
}

/// Compute only the count of tiles needed for [`tile_cover_bounds`].
///
/// Taken from <https://github.com/mapbox/sphericalmercator#xyzbbox-zoom-tms_style-srs>
/// Computes the projected tiles for the lower left and upper right points of the bounds
/// and uses that to compute the tile cover count
#[cfg(test)]
#[must_use]
pub(crate) fn tile_count_bounds(bounds: &LatLngBounds, zoom: u8) -> u64 {
    if zoom == 0 {
        return 1;
    }
    let sw = TileCoordinate::from_lat_lng(f64::from(zoom), &bounds.southwest(), &MERCATOR).p;
    let ne = TileCoordinate::from_lat_lng(f64::from(zoom), &bounds.northeast(), &MERCATOR).p;
    let max_tile = 2.0f64.powf(f64::from(zoom));
    let x1 = sw.x.floor();
    let x2 = ne.x.ceil() - 1.0;
    let y1 = mln_style::math::clamp_f64(sw.y.floor(), 0.0, max_tile - 1.0);
    let y2 = mln_style::math::clamp_f64(ne.y.floor(), 0.0, max_tile - 1.0);

    let dx = if x1 > x2 { (max_tile - x1) + x2 } else { x2 - x1 };
    let dy = y1 - y2;
    // Negative and too large counts saturate.
    ((dx + 1.0) * (dy + 1.0)) as u64
}

#[cfg(test)]
pub(crate) fn tile_count_geometry(geometry: &Geometry<f64>, z: u8) -> Result<u64, Error> {
    let mut tile_count: u64 = 0;

    let mut tc = TileCover::new_from_geometry(geometry, z)?;
    while tc.next().is_some() {
        tile_count += 1;
    }
    Ok(tile_count)
}

#[cfg(test)]
#[path = "tile_cover_test.rs"]
mod tests;
