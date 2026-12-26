//! Cut a fallback tile's input to the parts that its descendants leave it.
//! A kernel can still spread past the cut, including into an empty tile.

use std::f32::consts::{SQRT_2, TAU};

use glam::{Mat4, Vec3, Vec4};
use mln_engine::camera::VerticalPerspectiveProjection as Globe;
use mln_engine::draw::LayerFrame;
use mln_engine::draw::projection::{TileTransform, globe_extrude_scale, tile_projection_ubo};
use mln_engine::draw::rows::FeatureRowVertex;
use mln_engine::layer::TileMask;
use mln_engine::tile::UnwrappedTileID;
use mln_engine::tile::cut::clip_ring;
use mln_style::constants::EXTENT;
use mln_style::feature::GeometryCoordinate as Point;
use mln_style::geometry::Point as TilePoint;
use smallvec::SmallVec;

use super::bucket::{HeatmapBucket, HeatmapLayoutVertex};
use super::shape::{Shape, ShapeBucket};
use crate::layers::clip_lines::clip_to_box;
use crate::layers::segments::add_point_quads;

pub(super) type Bounds = SmallVec<[[i16; 4]; 4]>;

/// Maximum signed distance (before division by W) of a box to each
/// viewport side. A negative component puts the entire box outside.
fn sides(matrix: &Mat4, center: Vec3, half: Vec3) -> Vec4 {
    let (x, y, w) = (matrix.row(0), matrix.row(1), matrix.row(3));
    Vec4::from_array(
        [w + x, w - x, w + y, w - y].map(|plane| plane.dot(center.extend(1.0)) + plane.truncate().abs().dot(half)),
    )
}

/// Keep whole mask rectangles so the mesh stays reusable as the camera
/// moves. A kernel centered outside the viewport can still reach into it.
pub(super) fn visible_bounds(mask: &TileMask, id: UnwrappedTileID, frame: &LayerFrame<'_>, reach: f32) -> Bounds {
    let projection = tile_projection_ubo(&id, frame, TileTransform::NONE);
    let flat = Mat4::from_cols_array(&projection.fallback_matrix);
    let height = frame.ground.as_ref().map_or(0.0, |ground| ground.height_limit());
    let pad = reach * id.pixels_to_tile_units(1.0, frame.view.zoom() as f32);
    let globe = frame.view.is_globe().then(|| {
        let mid = f64::from(EXTENT) / 2.0;
        let [dx, dy] = projection.translate.map(f64::from);
        let anchor = Globe::tile_coordinates_to_sphere(&TilePoint::new(mid - dx, mid - dy), &id);
        (Mat4::from_cols_array(&projection.matrix), anchor, reach * globe_extrude_scale(frame.view, &id))
    });
    mask.iter()
        .filter_map(|part| {
            let edge = |x| ((i64::from(x) * i64::from(EXTENT)) >> part.z) as i16;
            let rect = [edge(part.x), edge(part.y), edge(part.x + 1), edge(part.y + 1)];
            let [l, t, r, b] = rect.map(f32::from);
            if l >= r || t >= b {
                return None;
            }
            let x = l.midpoint(r);
            let y = t.midpoint(b);
            // Leave a tile unit for rounding at the cut and in the shader.
            let half = (r - l).max(b - t) * 0.5 + 1.0;
            let planar = || sides(&flat, Vec3::new(x, y, 0.0), Vec3::new(half + pad, half + pad, height));
            let limits = if let Some((matrix, anchor, angle)) = &globe {
                let center = Globe::tile_coordinates_to_sphere(&TilePoint::new(f64::from(x), f64::from(y)), &id);
                let up = center.as_vec3();
                let east = Vec3::Y.cross(up);
                let cos_lat = east.length();
                let east = east / cos_lat;
                let local = Mat4::from_cols(
                    east.extend(0.0),
                    up.cross(east).extend(0.0),
                    up.extend(0.0),
                    (center - *anchor).as_vec3().extend(1.0),
                );
                // The tangent square scales by cos(latitude). Each second
                // partial of the unit sphere in Mercator radians has length
                // at most one, so the Taylor remainder is at most (2h)² / 2.
                let h = half * TAU * projection.tile_mercator_coords[2];
                let kernel = SQRT_2 * angle;
                let elevation = height / Globe::GLOBE_RADIUS_METERS as f32;
                let width = (h * cos_lat + 2.0 * h * h + kernel) * (1.0 + elevation);
                // At chord distance d from the center the surface drops by
                // d² / 2. The equatorial half diagonal bounds that distance.
                let chord = SQRT_2 * h + kernel;
                let depth = chord * chord * 0.5 + elevation;
                let sphere = sides(&(*matrix * local), Vec3::ZERO, Vec3::new(width, width, depth));
                // The shader blends clip positions. Both projections must
                // exclude the patch on the same side during the transition.
                if projection.projection_transition < 1.0 { sphere.max(planar()) } else { sphere }
            } else {
                planar()
            };
            (!limits.cmplt(Vec4::ZERO).any()).then_some(rect)
        })
        .collect()
}

/// Clipped pieces read the original feature's paint. The GPU owns the
/// per-vertex indices, so keep only the end of each feature's run on the CPU.
fn rows(ends: &[u32]) -> impl Iterator<Item = FeatureRowVertex> {
    let mut start = 0;
    ends.iter().enumerate().flat_map(move |(row, &end)| {
        let range = start..end;
        start = end;
        range.map(move |_| FeatureRowVertex { row: row as u32 })
    })
}

/// The uncovered rectangles are disjoint. Most segments fit entirely
/// in one of them, so stop as soon as one keeps the whole segment.
fn clip_segment(lines: &mut ShapeBucket, a: [i16; 2], b: [i16; 2], bounds: &[[i16; 4]]) {
    let segment = [a, b].map(|[x, y]| Point::new(x, y));
    let [min_x, min_y] = [a[0].min(b[0]), a[1].min(b[1])];
    let [max_x, max_y] = [a[0].max(b[0]), a[1].max(b[1])];
    for &[left, top, right, bottom] in bounds {
        if max_x < left || min_x >= right || max_y < top || min_y > bottom {
            continue;
        }
        if let Some(clipped) = clip_to_box(segment, left, top, right, bottom, bottom == EXTENT as i16) {
            lines.segment(clipped);
            if clipped == segment {
                break;
            }
        }
    }
}

/// The intersection of a triangle with a box is convex. The internal
/// edges of its triangle fan cancel in the density.
fn clip_triangle(fills: &mut ShapeBucket, edges: &mut ShapeBucket, triangle: [[i16; 2]; 3], bounds: [i16; 4]) {
    let [l, t, r, b] = bounds;
    if triangle.iter().all(|p| p[0] <= l)
        || triangle.iter().all(|p| p[0] >= r)
        || triangle.iter().all(|p| p[1] <= t)
        || triangle.iter().all(|p| p[1] >= b)
    {
        return;
    }
    if triangle.iter().all(|&[x, y]| (l..=r).contains(&x) && (t..=b).contains(&y)) {
        fills.triangle(edges, triangle.map(|[x, y]| Point::new(x, y)));
        return;
    }
    let [a, b, c] = triangle;
    let ring = clip_ring(&[a, b, c, a].map(|p| p.map(f64::from)), bounds.map(f64::from));
    let [first, tail @ .., _] = ring.as_slice() else { return };
    for pair in tail.windows(2) {
        fills.triangle(edges, [*first, pair[0], pair[1]].map(|[x, y]| Point::new(x.round() as i16, y.round() as i16)));
    }
}

impl HeatmapBucket {
    pub(super) fn masked(&self, bounds: &[[i16; 4]]) -> Self {
        let mut result = Self::default();
        if !self.centers.is_empty() {
            let mut features = rows(&self.row_ends);
            let points = self.centers.iter().filter_map(|&[x, y]| {
                let row = features.next();
                if !bounds.iter().any(|&[l, t, r, b]| (l..r).contains(&x) && (t..b).contains(&y)) {
                    return None;
                }
                if let Some(row) = row {
                    result.features.get_mut().extend([row; 4]);
                }
                Some(Point::new(x, y))
            });
            add_point_quads(result.vertices.get_mut(), &mut result.segments, 0.0, points, |a1| HeatmapLayoutVertex {
                a1,
            });
        }
        for shape in &self.shapes {
            if matches!(shape.shape, Shape::Boundary | Shape::Fold) {
                continue;
            }
            let mut features = rows(&shape.row_ends);
            let mut pieces = ShapeBucket::new(shape.shape);
            let mut edges = ShapeBucket::new(Shape::Boundary);
            for &[a, b, c] in shape.positions.as_chunks::<3>().0 {
                if matches!(shape.shape, Shape::Line) {
                    clip_segment(&mut pieces, a, b, bounds);
                } else {
                    for &rect in bounds {
                        clip_triangle(&mut pieces, &mut edges, [a, b, c], rect);
                    }
                }
                if let Some(row) = features.next() {
                    pieces.features.get_mut().resize(pieces.instances.len(), row);
                    edges.features.get_mut().resize(edges.instances.len(), row);
                }
            }
            for group in [pieces, edges] {
                if !group.instances.is_empty() {
                    result.shapes.push(group);
                }
            }
        }
        result
    }
}
