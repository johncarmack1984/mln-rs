use glam::{DVec2, DVec3};
use mln_style::crs::WorldBox;
use mln_style::range::Range;
use mln_style::tile_id::CanonicalTileID;
use mln_style::{constants, sort};
use smallvec::SmallVec;

use crate::camera::View;
use crate::geo::bounding_volumes::{Aabb, Frustum, IntersectionResult};
use crate::geo::world_size;
use crate::render::terrain::ElevationRanges;
use crate::tile::OverscaledTileID;
use crate::tile_store::tile_lod::{DEFAULT_ZOOM_TOLERANCE, TileZoomFunction, elevation_for_tile_culling};

/// The parameters of a tile cover, borrowing the view they cover.
#[derive(Clone, Copy, Debug)]
pub struct TileCoverParameters<'a> {
    pub view: &'a View,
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

impl<'a> TileCoverParameters<'a> {
    /// Parameters for `view`, with the defaults for the other fields.
    pub(crate) fn new(view: &'a View) -> Self {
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

/// A quadtree node visited during view tile cover traversal.
#[derive(Clone, Copy, Debug)]
struct Node {
    zoom: u8,
    x: u32,
    y: u32,
    wrap: i16,
    fully_visible: bool,
}

/// Projection-specific geometry for the shared quadtree view cover traversal.
trait CoverSpace {
    type Volume;

    /// Seeds `stack` with the root nodes to traverse.
    fn push_roots(&self, stack: &mut SmallVec<[Node; 128]>);

    /// Whether `node` overlaps the projection's valid domain.
    fn overlaps_valid(&self, node: &Node) -> bool {
        let _ = node;
        true
    }

    /// Builds the culling volume for `node` given its ground elevation range.
    fn tile_volume(&self, node: &Node, tile: CanonicalTileID, range: Option<(f64, f64)>) -> Self::Volume;

    /// Quick frustum (and horizon on the globe) visibility test.
    fn test_visible(&self, volume: &Self::Volume) -> IntersectionResult;

    /// Precise visibility test for leaf tiles that are not `fully_visible`.
    fn test_visible_precise(&self, volume: &Self::Volume) -> bool;

    /// Desired unrounded zoom level for `node` according to `tile_zoom`.
    fn desired_zoom(&self, node: &Node, tile: CanonicalTileID, tile_zoom: &TileZoomFunction) -> f64;

    /// Final `(wrap, sqr_dist_to_center)` for an accepted leaf tile.
    fn leaf_wrap_and_distance(&self, node: &Node, tile: CanonicalTileID) -> (i16, f64);
}

/// Planar (Mercator and registered flat projections) cover space.
struct PlanarSpace {
    num_tiles: f64,
    camera: DVec3,
    frustum: Frustum,
    center: DVec3,
    min_content: f64,
    max_content_elevation: f64,
    allowance: (f64, f64),
    edge: DVec3,
    shadow: DVec3,
    wraps: bool,
    home: f64,
    valid: WorldBox,
}

impl PlanarSpace {
    fn new(state: &TileCoverParameters<'_>, z: u8, fov_degrees: f64, pitch_degrees: f64) -> Option<(Self, f64, f64)> {
        let view = state.view;
        let num_tiles = 2.0f64.powi(i32::from(z));
        let world_size = world_size(view.scale());
        // The camera, in units of the world's width; it is above the center,
        // which over terrain is at its altitude.
        let camera = view.free_camera_options().position?;
        // x and y in tiles of zoom `z`, z in meters, as the boxes are.
        let frustum = Frustum::from_inv_proj_matrix_metres(&view.inverse_projection_matrix(), world_size, f64::from(z));

        let center_world = view.center_world();
        let meters_per_world = view.meters_per_pixel() * world_size;
        let center = DVec3::new(center_world.x, center_world.y, view.center_altitude() / meters_per_world);
        let distance_z = (center.z - camera.z).abs();
        let distance_to_center_3d = (center.x - camera.x).hypot(center.y - camera.y).hypot(distance_z);

        // A tile reaches from its ground (extended down by any below-ground
        // content) to the content standing on it. Where its ground isn't known,
        // near the horizon it reaches up to the tallest feature a tile might hold,
        // so a building near the camera is kept while its roof is on screen.
        let min_content = view.params().min_content_elevation.min(0.0);
        let culling_elevation =
            elevation_for_tile_culling(pitch_degrees, fov_degrees, view.center_altitude(), state.max_content_elevation);
        let allowance = (
            (view.center_altitude().min(0.0) + min_content).min(culling_elevation),
            state.max_content_elevation.max(culling_elevation),
        );

        // A tile that touches the view's edge is in it when its content
        // overflows. The frustum's planes land only to within a tiny fraction of
        // a pixel, so a touching tile grows by a sixteenth of one to reach them.
        let edge_xy = if state.content_overflows { num_tiles / world_size / 16.0 } else { 0.0 };
        let wraps = view.world().wraps();
        let home = if wraps { center_world.x.floor() } else { 0.0 };
        let valid = view.world().valid_world_box();

        Some((
            PlanarSpace {
                num_tiles,
                camera,
                frustum,
                center,
                min_content,
                max_content_elevation: state.max_content_elevation,
                allowance,
                edge: DVec3::new(edge_xy, edge_xy, 0.0),
                shadow: DVec3::ZERO,
                wraps,
                home,
                valid,
            },
            distance_z,
            distance_to_center_3d,
        ))
    }
}

impl CoverSpace for PlanarSpace {
    type Volume = Aabb;

    fn push_roots(&self, stack: &mut SmallVec<[Node; 128]>) {
        // In a world that wraps, the cover reaches three copies of the world to
        // both sides of the one the center is in, as far as tile IDs reach.
        let root = |offset: i16| {
            let wrap = self.home + f64::from(offset);
            (f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&wrap).then_some(Node {
                zoom: 0,
                x: 0,
                y: 0,
                wrap: wrap as i16,
                fully_visible: false,
            })
        };
        if self.wraps {
            for i in 1..=3i16 {
                stack.extend(root(-i));
                stack.extend(root(i));
            }
        }
        stack.extend(root(0));
    }

    fn overlaps_valid(&self, node: &Node) -> bool {
        self.valid.overlaps_tile(node.zoom, node.x, node.y)
    }

    fn tile_volume(&self, node: &Node, _tile: CanonicalTileID, range: Option<(f64, f64)>) -> Aabb {
        let (min_elevation, max_elevation) = range.map_or(self.allowance, |(lowest, highest)| {
            // The tallest content may stand above sea level even where
            // the ground is lower. Anything below the ground is hidden.
            (lowest + self.min_content, highest.max(0.0) + self.max_content_elevation)
        });
        let side = self.num_tiles / 2.0f64.powi(i32::from(node.zoom));
        let corner = DVec3::new(
            f64::from(node.wrap) * self.num_tiles + f64::from(node.x) * side,
            f64::from(node.y) * side,
            min_elevation,
        );
        Aabb::new(
            corner - self.edge + self.shadow.min(DVec3::ZERO),
            DVec3::new(corner.x + side, corner.y + side, max_elevation) + self.edge + self.shadow.max(DVec3::ZERO),
        )
    }

    fn test_visible(&self, volume: &Aabb) -> IntersectionResult {
        self.frustum.intersects(volume)
    }

    fn test_visible_precise(&self, volume: &Aabb) -> bool {
        self.frustum.intersects_precise(volume, true) != IntersectionResult::Separate
    }

    fn desired_zoom(&self, node: &Node, _tile: CanonicalTileID, tile_zoom: &TileZoomFunction) -> f64 {
        let side = self.num_tiles / 2.0f64.powi(i32::from(node.zoom));
        let x = f64::from(node.wrap) * self.num_tiles + f64::from(node.x) * side;
        let y = f64::from(node.y) * side;
        // A tile's detail goes by its ground footprint.
        let ground = Aabb::new(DVec3::new(x, y, 0.0), DVec3::new(x + side, y + side, 0.0));
        let distance = (ground.distance_xyz(self.camera * self.num_tiles) / self.num_tiles).truncate();
        tile_zoom.zoom_for(distance.length())
    }

    fn leaf_wrap_and_distance(&self, node: &Node, _tile: CanonicalTileID) -> (i16, f64) {
        // Deliberately compares the leaf's own `(x, y)` (at its own zoom)
        // against `center * num_tiles` (at the nominal zoom): changing this
        // mixed-zoom draw order alters semi-transparent terrain skirt blending
        // (such as `static/terrain/skirts-auto`) where the coarser tile must
        // draw before the finer neighbor.
        let dx = f64::from(node.wrap) * self.num_tiles + f64::from(node.x) + 0.5 - self.center.x * self.num_tiles;
        let dy = f64::from(node.y) + 0.5 - self.center.y * self.num_tiles;
        (node.wrap, dx * dx + dy * dy)
    }
}

/// The globe tile cover space. Tiles are tested against the camera frustum in
/// unit-sphere space with a convex bounding volume each, and against the
/// horizon plane, so the far side of the planet loads nothing.
mod globe {
    use std::f64::consts::PI;

    use glam::{DVec3, DVec4, Vec3Swizzles, Vec4Swizzles};
    use mln_style::constants;
    use mln_style::geometry::Point;
    use mln_style::range::Range;
    use mln_style::tile_id::CanonicalTileID;
    use smallvec::SmallVec;

    use super::{CoverSpace, Node, TileCoverParameters};
    use crate::camera::VerticalPerspectiveProjection;
    use crate::geo::bounding_volumes::{Frustum, IntersectionResult};
    use crate::tile::{OverscaledTileID, UnwrappedTileID};
    use crate::tile_store::tile_lod::{
        MAX_MERCATOR_HORIZON_ANGLE_DEGREES, TileZoomFunction, elevation_for_tile_culling,
    };

    /// A tile's bounding volume in unit-sphere space: a box at zoom 0 and 1,
    /// a wedge with up to eight corners after.
    pub(super) struct ConvexVolume {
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

    pub(super) struct GlobeVolume {
        volume: ConvexVolume,
        raised_limits: Option<(Frustum, DVec4)>,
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
        let min_radius = min_elevation / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS + 1.0;
        let max_radius = max_elevation / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS + 1.0;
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
        let tiles = 1u64 << tile.z;
        let last_row: u32 = (tiles - 1) as u32;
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
        extremes[extreme_count] = if u64::from(tile.y) >= tiles / 2 {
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
        let scale = 1.0 / (1u64 << tile.z) as f64;
        let y_north = f64::from(tile.y) * scale;
        let y_south = (u64::from(tile.y) + 1) as f64 * scale;
        let y_eq = 0.5_f64.clamp(y_north, y_south);
        1.0 / (PI * (1.0 - 2.0 * y_eq)).cosh()
    }

    /// The point on `tile`'s unit-sphere patch nearest to the camera direction
    /// `camera_dir` (a unit vector from the planet's center toward the camera).
    fn nearest_point_on_tile_sphere(tile: &CanonicalTileID, camera_dir: DVec3) -> DVec3 {
        let scale = 1.0 / (1u64 << tile.z) as f64;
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
        let y_south = (u64::from(tile.y) + 1) as f64 * scale;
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
        let scale = (1u64 << tile.z) as f64;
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

    /// Both the horizon plane and the far plane assume ground at sea level. A
    /// point raised to radius `r` (in planet radii) stays in view up to
    /// `acos(1/r)` past the sea-level horizon and `sqrt(r^2 - 1)` farther away,
    /// so for a tile whose ground and content reach `elevation` meters both
    /// move back by as much.
    fn culling_limits(
        frustum: &Frustum,
        horizon: DVec4,
        normal_length: f64,
        camera: DVec3,
        elevation: f64,
    ) -> (Frustum, DVec4) {
        if elevation <= 0.0 || normal_length <= 0.0 {
            return (frustum.clone(), horizon);
        }
        let shell_radius = 1.0 + elevation / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS;
        let horizon_cos = (-horizon.w / normal_length).clamp(-1.0, 1.0);
        let shell_cos = (horizon_cos.acos() + (1.0 / shell_radius).acos()).cos();
        let culling_horizon = DVec4::from((horizon.xyz(), -shell_cos * normal_length));
        (frustum.with_far_plane_pushed((shell_radius * shell_radius - 1.0).sqrt(), camera), culling_horizon)
    }

    pub(super) struct GlobeSpace {
        frustum: Frustum,
        horizon: DVec4,
        normal_length: f64,
        flat_limits: (Frustum, DVec4),
        camera: DVec3,
        camera_dir: DVec3,
        center_unit: DVec3,
        center_radius: f64,
        equator_shift: f64,
        latitude_weight: f64,
        uses_wraps: bool,
        center_world: f64,
        first_copy_center_x: f64,
        min_cos_incidence: f64,
        min_content: f64,
        max_content_elevation: f64,
        allowance: (f64, f64),
    }

    impl GlobeSpace {
        pub(super) fn new(
            state: &TileCoverParameters<'_>,
            fov_degrees: f64,
            pitch_degrees: f64,
            has_terrain: bool,
        ) -> Option<(Self, f64, f64)> {
            const LOCAL_SPAN: f64 = 1.0 / 256.0;
            const WIDE_SPAN: f64 = 1.0 / 64.0;

            let view = state.view;
            let projection = view.projection_data(&UnwrappedTileID::new(0, 0, 0));
            let inverse = projection.main_matrix.try_inverse()?;
            // The globe matrix has no Mercator y flip, which reverses the winding
            // the plane normals come from. The far plane stops at the horizon, so
            // the frustum's corners bound the visible cap and not the space behind
            // the planet.
            let horizon = projection.clipping_plane;
            let frustum = Frustum::from_inv_proj_matrix(&inverse, 1.0, 0.0, /*flipped_y*/ true, Some(horizon));
            let normal_length = horizon.xyz().length();
            let camera = view.globe_camera_position();
            let camera_length = camera.length();
            if !camera_length.is_finite() || camera_length <= 0.0 {
                return None;
            }
            let camera_dir = camera / camera_length;
            let flat_limits = culling_limits(&frustum, horizon, normal_length, camera, state.max_content_elevation);

            let center_lat_lng = view.center(mln_style::geo::WrapMode::Unwrapped);
            let equator_shift = view.params().projection.zoom_delta_for_latitudes(center_lat_lng.latitude(), 0.0);
            // At the center's scale, what fraction of the planet's circumference
            // fits along the viewport's longer side? This stays fixed during a
            // pan. Use one latitude scale for local views and blend into each
            // tile's own scale over two doublings of the span.
            let size = view.size();
            let span = f64::from(size.width.max(size.height)) / (2.0 * PI * view.globe_radius());
            let latitude_weight = ((span - LOCAL_SPAN) / (WIDE_SPAN - LOCAL_SPAN)).clamp(0.0, 1.0);
            let center_unit = VerticalPerspectiveProjection::surface_vector(&center_lat_lng);
            // Over terrain, the center at its altitude, where the camera stands
            // it on the ground. Without terrain the ground is at sea level, as
            // Mercator's cover measures it.
            let center_altitude = if has_terrain { view.center_altitude() } else { 0.0 };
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
            let uses_wraps = view.projection_transition() < 1.0;
            let center_world_x = view.world().world_from_lat_lng(&center_lat_lng).x;
            let center_world = center_world_x.floor();
            let first_copy_center_x = center_world_x - center_world;

            let min_cos_incidence = mln_style::math::deg2rad(MAX_MERCATOR_HORIZON_ANGLE_DEGREES).cos();
            let culling_elevation =
                elevation_for_tile_culling(pitch_degrees, fov_degrees, center_altitude, state.max_content_elevation);
            let min_content = view.params().min_content_elevation;
            let allowance = (
                (center_altitude.min(0.0) + min_content).min(culling_elevation),
                state.max_content_elevation.max(culling_elevation),
            );

            Some((
                GlobeSpace {
                    frustum,
                    horizon,
                    normal_length,
                    flat_limits,
                    camera,
                    camera_dir,
                    center_unit,
                    center_radius,
                    equator_shift,
                    latitude_weight,
                    uses_wraps,
                    center_world,
                    first_copy_center_x,
                    min_cos_incidence,
                    min_content,
                    max_content_elevation: state.max_content_elevation,
                    allowance,
                },
                distance_z,
                distance_to_center_3d,
            ))
        }
    }

    impl CoverSpace for GlobeSpace {
        type Volume = GlobeVolume;

        fn push_roots(&self, stack: &mut SmallVec<[Node; 128]>) {
            stack.push(Node { zoom: 0, x: 0, y: 0, wrap: 0, fully_visible: false });
        }

        fn tile_volume(&self, _node: &Node, tile: CanonicalTileID, range: Option<(f64, f64)>) -> GlobeVolume {
            // A volume reaches up to the content on its highest ground, and
            // to the allowance, and so to sea level, at least: the horizon
            // plane is the sea-level sphere's, which ground wholly below sea
            // level under a camera near the surface can lie behind.
            let elevations = range.map_or(self.allowance, |(lowest, highest)| {
                (lowest + self.min_content, (highest + self.max_content_elevation).max(self.allowance.1))
            });
            let volume = tile_bounding_volume(&tile, elevations);
            let raised_limits = range.map(|(_, highest)| {
                culling_limits(
                    &self.frustum,
                    self.horizon,
                    self.normal_length,
                    self.camera,
                    highest.max(0.0) + self.max_content_elevation,
                )
            });
            GlobeVolume { volume, raised_limits }
        }

        fn test_visible(&self, volume: &GlobeVolume) -> IntersectionResult {
            // The content stands on the ground, as high as that reaches.
            let (frustum, culling_horizon) = volume.raised_limits.as_ref().unwrap_or(&self.flat_limits);
            is_tile_visible(frustum, &volume.volume, culling_horizon)
        }

        fn test_visible_precise(&self, volume: &GlobeVolume) -> bool {
            let (frustum, _) = volume.raised_limits.as_ref().unwrap_or(&self.flat_limits);
            intersects_frustum_edges(&volume.volume, frustum)
        }

        fn desired_zoom(&self, _node: &Node, tile: CanonicalTileID, tile_zoom: &TileZoomFunction) -> f64 {
            let nearest = nearest_point_on_tile_sphere(&tile, self.camera_dir);
            let to_camera = self.camera - nearest * self.center_radius;
            let dist_3d = to_camera.length();
            let cos_incidence =
                if dist_3d > 0.0 { (nearest.dot(to_camera) / dist_3d).clamp(self.min_cos_incidence, 1.0) } else { 1.0 };
            let latitude_offset = if self.latitude_weight == 0.0 {
                0.0
            } else {
                // Undoing the camera's latitude shift can leave an exact
                // zoom boundary a few ulps below the split on some frames.
                const ZOOM_EPSILON: f64 = 1e-12;
                (tile_max_cos_lat(&tile).log2() + self.equator_shift + ZOOM_EPSILON) * self.latitude_weight
            };
            tile_zoom.zoom_for_sphere(dist_3d, cos_incidence, latitude_offset)
        }

        fn leaf_wrap_and_distance(&self, _node: &Node, tile: CanonicalTileID) -> (i16, f64) {
            let wrap = if self.uses_wraps {
                (f64::from(wrap_for(self.first_copy_center_x, &tile)) + self.center_world) as i16
            } else {
                0
            };
            // Nearest the view's center on the sphere first: `1 - dot`
            // equals half the squared chord distance and stays exact across
            // a row around a pole, where `center_unit` is `(0, ±1, 0)`.
            let extent = f64::from(constants::EXTENT);
            let tile_center = to_sphere(extent / 2.0, extent / 2.0, &tile);
            (wrap, 1.0 - tile_center.dot(self.center_unit))
        }
    }

    pub(super) fn level_cover(
        state: &TileCoverParameters<'_>,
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

/// Shared quadtree traversal for planar and globe view covers.
fn run_tile_cover<S: CoverSpace>(
    space: &S,
    state: &TileCoverParameters<'_>,
    zoom_range: Range<u8>,
    overscaled_z: Option<u8>,
    ranges: Option<&ElevationRanges>,
    tile_zoom: &TileZoomFunction,
) -> Vec<OverscaledTileID> {
    let max_zoom = zoom_range.max;
    let min_zoom = zoom_range.min;
    // A tile at the source's finest zoom holds the same data whatever zoom it
    // is laid out for, so it keeps the map's overscaled zoom when requested.
    let overscaled_zoom = overscaled_z.map_or(max_zoom, |oz| oz.max(max_zoom));
    let whole_zoom = |zoom: f64| if state.round_zoom { zoom.round() } else { zoom.floor() };

    let mut stack: SmallVec<[Node; 128]> = SmallVec::new();
    let mut result: SmallVec<[(OverscaledTileID, f64); 64]> = SmallVec::new();
    space.push_roots(&mut stack);

    while let Some(mut node) = stack.pop() {
        if !space.overlaps_valid(&node) {
            continue;
        }
        let tile = CanonicalTileID::new(node.zoom, node.x, node.y);
        let volume = if node.fully_visible {
            None
        } else {
            let range = ranges.and_then(|ranges| ranges.culling_range(tile));
            let volume = space.tile_volume(&node, tile, range);
            match space.test_visible(&volume) {
                IntersectionResult::Separate => continue,
                IntersectionResult::Contains => {
                    node.fully_visible = true;
                    None
                }
                IntersectionResult::Intersects => Some(volume),
            }
        };

        let desired_z = whole_zoom(space.desired_zoom(&node, tile, tile_zoom));
        let target_zoom = desired_z.clamp(0.0, f64::from(max_zoom)) as u8;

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
        if node.zoom < min_zoom {
            continue;
        }
        // The precise test culls the few boxes/wedges the quick one lets through.
        if let Some(volume) = &volume
            && !space.test_visible_precise(volume)
        {
            continue;
        }
        let (wrap, sqr_dist) = space.leaf_wrap_and_distance(&node, tile);
        let tile_overscaled_z = if node.zoom == max_zoom { overscaled_zoom } else { node.zoom };
        result.push((OverscaledTileID::with_zxy(tile_overscaled_z, wrap, node.zoom, node.x, node.y), sqr_dist));
    }

    sort_by_distance(&mut result, |tile| tile.1);
    result.into_iter().map(|tile| tile.0).collect()
}

/// A caster can reach into the view from a tile on the sunward side.
/// Extend the culling volumes only, keeping the camera's level of detail
/// and the original tile order for everything drawn in the main pass.
pub(crate) fn shadow_tile_cover(
    state: &TileCoverParameters<'_>,
    z: u8,
    zoom_range: Range<u8>,
    overscaled_z: Option<u8>,
    ranges: Option<&ElevationRanges>,
    displacement: DVec2,
    extra: &mut Vec<crate::tile::UnwrappedTileID>,
) -> Vec<OverscaledTileID> {
    if zoom_range.min > zoom_range.max {
        return Vec::new();
    }
    let view = state.view;
    let fov = view.fov().to_degrees();
    let pitch = view.upright_pitch_and_roll().0.to_degrees();
    let Some((mut space, distance_z, distance)) = PlanarSpace::new(state, z, fov, pitch) else {
        return Vec::new();
    };
    let transform_zoom = view.zoom();
    let requested = state.requested_zoom.unwrap_or(transform_zoom + (f64::from(z) - transform_zoom.floor()));
    let zoom = TileZoomFunction::new(fov, state.zoom_tolerance, requested, distance_z, distance);
    // Bound streaming cost for tall objects and near-horizontal sunlight.
    // Observed heights are only a lower bound while sunward tiles are still
    // unloaded, so keep a conservative floor even after short buildings load.
    let size = view.size();
    let limit = 0.5 * f64::from(size.width.max(size.height));
    let height = state.max_content_elevation.max(64.0);
    let reach = (displacement * (height / view.meters_per_pixel())).clamp_length_max(limit);
    space.shadow = (reach * (space.num_tiles / world_size(view.scale()))).extend(0.0);
    let tiles = run_tile_cover(&space, state, zoom_range, overscaled_z, ranges, &zoom);
    space.shadow = DVec3::ZERO;
    for id in &tiles {
        let tile = id.canonical;
        let node = Node { zoom: tile.z, x: tile.x, y: tile.y, wrap: id.wrap, fully_visible: false };
        let volume = space.tile_volume(&node, tile, ranges.and_then(|r| r.culling_range(tile)));
        if space.test_visible(&volume) == IntersectionResult::Separate || !space.test_visible_precise(&volume) {
            extra.push(id.to_unwrapped());
        }
    }
    extra.sort_unstable();
    tiles
}

fn view_tile_cover(
    state: &TileCoverParameters<'_>,
    z: u8,
    zoom_range: Range<u8>,
    overscaled_z: Option<u8>,
    ranges: Option<&ElevationRanges>,
) -> Vec<OverscaledTileID> {
    if zoom_range.min > zoom_range.max {
        return Vec::new();
    }
    let view = state.view;
    let transform_zoom = view.zoom();
    let requested_center_zoom =
        state.requested_zoom.unwrap_or(transform_zoom + (f64::from(z) - transform_zoom.floor()));
    let fov_degrees = view.fov().to_degrees();
    let pitch_degrees = view.upright_pitch_and_roll().0.to_degrees();
    // When `max_zoom == 0`, every tile clamps to zoom 0 regardless of LOD, so
    // skip the quadrature in `TileZoomFunction::new`.
    let tolerance = if zoom_range.max == 0 { f64::INFINITY } else { state.zoom_tolerance };

    if view.is_globe() {
        let Some((space, distance_z, distance_to_center_3d)) =
            globe::GlobeSpace::new(state, fov_degrees, pitch_degrees, ranges.is_some())
        else {
            return Vec::new();
        };
        let tile_zoom =
            TileZoomFunction::new(fov_degrees, tolerance, requested_center_zoom, distance_z, distance_to_center_3d);
        run_tile_cover(&space, state, zoom_range, overscaled_z, ranges, &tile_zoom)
    } else {
        let Some((space, distance_z, distance_to_center_3d)) = PlanarSpace::new(state, z, fov_degrees, pitch_degrees)
        else {
            return Vec::new();
        };
        let tile_zoom =
            TileZoomFunction::new(fov_degrees, tolerance, requested_center_zoom, distance_z, distance_to_center_3d);
        run_tile_cover(&space, state, zoom_range, overscaled_z, ranges, &tile_zoom)
    }
}

/// Every tile of zoom `z`, the ones behind the planet too, under the ids the
/// globe's [`tile_cover`] gives the visible ones: the same wraps, and the same
/// overscaled zoom for `zoom_range` and `overscaled_z`.
pub(crate) fn globe_level_cover(
    state: &TileCoverParameters<'_>,
    z: u8,
    zoom_range: Range<u8>,
    overscaled_z: Option<u8>,
) -> Vec<OverscaledTileID> {
    globe::level_cover(state, z, zoom_range, overscaled_z)
}

/// The world copy offsets (`UnwrappedTileID::wrap`) of the root tile `0/0/0`
/// visible in `view`, nearest the center first.
///
/// On the full globe and in non-wrapping worlds there is at most one copy
/// (`[0]`); on a globe blending into Mercator it follows the center's world
/// copy. Returns empty when the view is invalid or shows none of the valid
/// world square.
#[must_use]
pub fn visible_world_copies(view: &View) -> SmallVec<[i16; 4]> {
    if !view.is_valid() || view.inverse_projection_matrix() == glam::DMat4::ZERO {
        return SmallVec::new();
    }
    let state = TileCoverParameters { content_overflows: false, ..TileCoverParameters::new(view) };
    let fov_degrees = view.fov().to_degrees();
    let pitch_degrees = view.upright_pitch_and_roll().0.to_degrees();
    if view.is_globe() {
        let Some((space, _, _)) = globe::GlobeSpace::new(&state, fov_degrees, pitch_degrees, false) else {
            return SmallVec::new();
        };
        return root_wraps(&space);
    }
    let Some((space, _, _)) = PlanarSpace::new(&state, 0, fov_degrees, pitch_degrees) else {
        return SmallVec::new();
    };
    root_wraps(&space)
}

fn root_wraps<S: CoverSpace>(space: &S) -> SmallVec<[i16; 4]> {
    let mut stack: SmallVec<[Node; 128]> = SmallVec::new();
    let mut result: SmallVec<[(i16, f64); 7]> = SmallVec::new();
    space.push_roots(&mut stack);
    while let Some(node) = stack.pop() {
        if !space.overlaps_valid(&node) {
            continue;
        }
        let tile = CanonicalTileID::new(node.zoom, node.x, node.y);
        let volume = space.tile_volume(&node, tile, None);
        match space.test_visible(&volume) {
            IntersectionResult::Separate => continue,
            IntersectionResult::Intersects if !space.test_visible_precise(&volume) => continue,
            IntersectionResult::Contains | IntersectionResult::Intersects => {}
        }
        result.push(space.leaf_wrap_and_distance(&node, tile));
    }
    sort_by_distance(&mut result, |item| item.1);
    result.into_iter().map(|(wrap, _)| wrap).collect()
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
    state: &TileCoverParameters<'_>,
    z: u8,
    zoom_range: Range<u8>,
    overscaled_z: Option<u8>,
) -> Vec<OverscaledTileID> {
    view_tile_cover(state, z, zoom_range, overscaled_z, None)
}

/// The cover of a view over terrain, and of every source while terrain
/// draws: [`tile_cover`], with each tile culled by the elevation range of
/// its ground in `ranges` and the content standing on it.
pub(crate) fn terrain_tile_cover(
    state: &TileCoverParameters<'_>,
    z: u8,
    zoom_range: Range<u8>,
    overscaled_z: Option<u8>,
    ranges: &ElevationRanges,
) -> Vec<OverscaledTileID> {
    view_tile_cover(state, z, zoom_range, overscaled_z, Some(ranges))
}

/// Sorts `tiles` nearest first by `sqr_dist`. The sort is stable: equally
/// distant tiles keep the order they were found in.
fn sort_by_distance<T>(tiles: &mut [T], sqr_dist: impl Fn(&T) -> f64) {
    sort::sort_by(tiles, |a, b| sqr_dist(a).total_cmp(&sqr_dist(b)));
}

#[cfg(test)]
#[path = "tile_cover_test.rs"]
mod tests;
