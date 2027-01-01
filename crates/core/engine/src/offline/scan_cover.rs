// Tile coordinates outside the `i64` range (or NaN) saturate (`as i64`).

use std::collections::{BTreeMap, VecDeque, btree_map};
use std::iter::Peekable;

use geo_types::{Coord, Geometry, LineString, MultiLineString, MultiPoint, MultiPolygon, Polygon};
use mln_style::crs::{WorldBox, WorldMapping};
use mln_style::geometry::{FeatureType, Point, to_feature_type};
use mln_style::hash::HashSet;
use mln_style::math::clamp_f64;
use mln_style::tile_id::CanonicalTileID;

use crate::tile::cut::clip_line;

type Bounds = Vec<Bound>;
type BoundsMap = BTreeMap<u64, Bounds>;

/// A chain of points from a local minimum to a local maximum. `winding`
/// indicates the direction of the original geometry.
#[derive(Clone, Debug, Default, PartialEq)]
struct Bound {
    points: Vec<Point<f64>>,
    current_point: usize,
    winding: i8,
}

impl Bound {
    /// Compute the interpolated x coordinate at `yf` for the current edge.
    #[must_use]
    fn interpolate(&self, yf: f64) -> f64 {
        let p0 = &self.points[self.current_point];
        let p1 = &self.points[self.current_point + 1];

        let dx = p1.x - p0.x;
        let dy = p1.y - p0.y;
        let x = p0.x;
        if dx == 0.0 {
            return x;
        } else if dy == 0.0 {
            return if yf <= p0.y { p0.x } else { p1.x };
        }
        if yf < p0.y {
            return x;
        }
        if yf > p1.y {
            return p1.x;
        }
        (dx / dy) * (yf - p0.y) + p0.x
    }
}

type PointList = Vec<Point<f64>>;

#[derive(Clone, Copy, Debug, PartialEq)]
struct FloatSpan {
    xmin: f64,
    xmax: f64,
    winding: i8,
}

/// Reorder a ring of points such that it starts at a point with a local
/// minimum y-coordinate.
fn start_list_on_local_minimum(points: &mut PointList) {
    // Iterators are indices; the caller guarantees `points.len() >= 2`.
    let end = points.len();
    let mut prev_pt = end - 2;
    let mut pt = 0;
    let mut next_pt = pt + 1;
    while pt != end {
        if (points[pt].y <= points[prev_pt].y) && (points[pt].y < points[next_pt].y) {
            break;
        }
        prev_pt = pt;
        pt += 1;
        next_pt += 1;
        if next_pt == end {
            next_pt = 1;
        }
    }
    if pt == end {
        return;
    }
    // Re-close linear rings with first_pt = last_pt
    if points.last() == points.first() {
        points.pop();
    }
    points.rotate_left(pt);
    if let Some(&first) = points.first() {
        points.push(first);
    }
}

/// Create a bound towards a local maximum point, starting from `pt`.
/// Traverse from current `pt` until the next point changes y-direction, and
/// copy all points from start to end (inclusive) into a `Bound`.
fn create_bound_towards_maximum(points: &PointList, pt: &mut usize) -> Bound {
    if points.len() - *pt < 2 {
        return Bound::default();
    }

    let begin = *pt;
    let mut next_pt = begin + 1;
    while points[*pt].y <= points[next_pt].y {
        *pt += 1;
        next_pt += 1;
        if next_pt == points.len() {
            *pt += 1;
            break;
        }
    }

    let pt_distance = next_pt - begin;
    if pt_distance < 2 {
        return Bound::default();
    }

    let mut bnd = Bound::default();
    bnd.points.reserve(next_pt - begin);
    bnd.points.extend_from_slice(&points[begin..next_pt]);
    // Purely horizontal bounds (first.y == last.y) do not cross scanlines and
    // must not alter the non-zero winding count.
    if let (Some(first), Some(last)) = (bnd.points.first(), bnd.points.last()) {
        bnd.winding = i8::from(first.y < last.y);
    }
    bnd
}

/// Create a bound towards a local minimum point, starting from `pt`.
/// Traverse from current `pt` until the next point changes y-direction, and
/// copy all points from start to end (inclusive) into a `Bound`.
fn create_bound_towards_minimum(points: &PointList, pt: &mut usize) -> Bound {
    if points.len() - *pt < 2 {
        return Bound::default();
    }

    let begin = *pt;
    let mut next_pt = begin + 1;
    while points[*pt].y > points[next_pt].y {
        *pt += 1;
        next_pt += 1;
        if next_pt == points.len() {
            *pt += 1;
            break;
        }
    }

    let pt_distance = next_pt - begin;
    if pt_distance < 2 {
        return Bound::default();
    }
    let mut bnd = Bound::default();
    bnd.points.reserve(next_pt - begin);
    // For bounds that start at a max, reverse copy so that all bounds start at a min
    bnd.points.extend(points[begin..next_pt].iter().rev().copied());
    if let (Some(first), Some(last)) = (bnd.points.first(), bnd.points.last()) {
        bnd.winding = -i8::from(first.y < last.y);
    }
    bnd
}

/// The tile row of a bound's first point at `y`, clamped to `0..=max_tile`.
/// A NaN `y` gives row 0.
fn start_row(y: f64, max_tile: f64) -> u64 {
    clamp_f64(y, 0.0, max_tile).floor() as u64
}

fn push_bound(mut bnd: Bound, max_tile: u64, et: &mut BoundsMap, closed: bool, y_bounds: Option<(f64, f64)>) {
    if bnd.points.len() < 2 {
        return;
    }
    if closed && bnd.winding == 0 {
        return;
    }
    let (Some(first), Some(last)) = (bnd.points.first().copied(), bnd.points.last().copied()) else {
        return;
    };
    let start_y = if let Some((y_min, y_max)) = y_bounds {
        if closed && (last.y <= y_min || first.y >= y_max || y_min >= y_max) {
            return;
        }
        let num_edges = bnd.points.len() - 1;
        while bnd.current_point + 1 < num_edges && bnd.points[bnd.current_point + 1].y <= y_min {
            bnd.current_point += 1;
        }
        first.y.max(y_min)
    } else {
        first.y
    };
    // Projections may result in values beyond the bounds, clamp to max tile coordinates
    let y = start_row(start_y, max_tile as f64);
    et.entry(y).or_default().push(bnd);
}

/// Given a set of points (ring or list) representing a shape, compute a set
/// of `Bound`s, where each `Bound` represents edges going from a local minima
/// to a local maxima point. The `BoundsMap` is an edge table indexed on the
/// starting Y-tile of each `Bound`.
fn build_bounds_map(
    points: &mut PointList,
    max_tile: u64,
    et: &mut BoundsMap,
    closed: bool,
    y_bounds: Option<(f64, f64)>,
) {
    if points.len() < 2 {
        return;
    }
    // While traversing closed rings, start the bounds at a local minimum.
    // (For linestrings the starting point is always a local maxima/minima)
    if closed {
        start_list_on_local_minimum(points);
    }

    let mut points_iter = 0;
    while points_iter != points.len() {
        let to_max = create_bound_towards_maximum(points, &mut points_iter);
        let to_min = create_bound_towards_minimum(points, &mut points_iter);

        push_bound(to_max, max_tile, et, closed, y_bounds);
        push_bound(to_min, max_tile, et, closed, y_bounds);
    }
    debug_assert_eq!(points_iter, points.len());
}

/// Use the active bounds, an accumulation of all bounds that enter the y tile
/// row, or start in that row.
/// Iterate all points of a bound until it exits the row (or ends) and compute
/// the continuous X interval it spans across. The winding direction of the
/// bound is also captured for each span to later fill tiles between bounds for
/// polygons.
fn scan_row(y: u64, active_bounds: &mut Bounds, is_closed: bool, y_bounds: Option<(f64, f64)>) -> Vec<FloatSpan> {
    let (row_top, row_bot) = match y_bounds {
        Some((y_min, y_max)) => ((y as f64).max(y_min), ((y + 1) as f64).min(y_max)),
        None => (y as f64, (y + 1) as f64),
    };
    if is_closed && row_top >= row_bot {
        active_bounds.clear();
        return Vec::new();
    }

    let mut spans: Vec<FloatSpan> = Vec::with_capacity(active_bounds.len());
    for b in active_bounds.iter_mut() {
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let num_edges = b.points.len().saturating_sub(1);
        if is_closed {
            // Skip edges that end at or above `row_top` (including horizontal
            // shelves lying on `row_top`), which do not enter `(row_top, row_bot)`.
            while b.current_point < num_edges && b.points[b.current_point + 1].y <= row_top {
                b.current_point += 1;
            }
        }
        while b.current_point < num_edges {
            let x = b.interpolate(row_top);
            xmin = xmin.min(x);
            xmax = xmax.max(x);

            // If this edge ends beyond the current row (or at `row_bot` for a
            // closed polygon, so a horizontal shelf on `row_bot` isn't pulled
            // into this row), find the x-intercept where it exits the row.
            let p1 = b.points[b.current_point + 1];
            if p1.y > row_bot {
                let x = b.interpolate(row_bot);
                xmin = xmin.min(x);
                xmax = xmax.max(x);
                break;
            }
            if is_closed && p1.y == row_bot {
                xmin = xmin.min(p1.x);
                xmax = xmax.max(p1.x);
                b.current_point += 1;
                break;
            }
            if b.current_point == num_edges - 1 {
                // For last edge, consider x-intercept at the end of the edge.
                xmin = xmin.min(p1.x);
                xmax = xmax.max(p1.x);
            }
            b.current_point += 1;
        }
        if xmin.is_finite() && xmax.is_finite() {
            spans.push(FloatSpan { xmin, xmax, winding: b.winding });
        }
    }
    // Erase bounds in the active table whose current edge ends inside this row,
    // or there are no more edges
    active_bounds.retain(|bound| {
        !(bound.current_point == bound.points.len().saturating_sub(1) && bound.points[bound.current_point].y <= row_bot)
    });
    // Sort the X-extents of each crossing bound by xmin, xmax
    spans.sort_by(|a, b| a.xmin.total_cmp(&b.xmin).then_with(|| a.xmax.total_cmp(&b.xmax)));

    spans
}

/// The geometry visitor that builds the edge table, mapping each point through
/// `project`.
struct BuildBoundsMap<P> {
    max_tile: u64,
    y_bounds: Option<(f64, f64)>,
    project: P,
}

impl<P: Fn(Point<f64>) -> Point<f64>> BuildBoundsMap<P> {
    fn build_table(&self, points: &[Coord<f64>], et: &mut BoundsMap, closed: bool) {
        let mut projected_points: PointList = Vec::with_capacity(points.len());
        for &p in points {
            projected_points.push((self.project)(Point::from(p)));
        }
        build_bounds_map(&mut projected_points, self.max_tile, et, closed, self.y_bounds);
    }

    fn build_polygon_table(&self, polygon: &Polygon<f64>, et: &mut BoundsMap) {
        for ring in std::iter::once(polygon.exterior()).chain(polygon.interiors()) {
            self.build_table(&ring.0, et, true);
        }
    }

    /// Adds `p` as a bound of one zero-length edge.
    fn point(&self, p: Coord<f64>, et: &mut BoundsMap) {
        let mut bnd = Bound::default();
        let point = (self.project)(Point::from(p));
        bnd.points.extend([point, point]);
        bnd.winding = 0;
        let y = start_row(point.y, self.max_tile as f64);
        et.entry(y).or_default().push(bnd);
    }

    fn multi_point(&self, points: &MultiPoint<f64>, et: &mut BoundsMap) {
        for p in points {
            self.point(p.0, et);
        }
    }

    fn apply(&self, geom: &Geometry<f64>) -> BoundsMap {
        let mut et = BoundsMap::new();
        match geom {
            Geometry::GeometryCollection(collection) => {
                for member in collection {
                    let sub = self.apply(member);
                    for (y, mut bounds) in sub {
                        et.entry(y).or_default().append(&mut bounds);
                    }
                }
            }
            Geometry::Point(p) => self.point(p.0, &mut et),
            Geometry::MultiPoint(points) => self.multi_point(points, &mut et),
            Geometry::Line(line) => self.build_table(&[line.start, line.end], &mut et, false),
            Geometry::LineString(line) => self.build_table(&line.0, &mut et, false),
            Geometry::MultiLineString(lines) => {
                for line in lines {
                    self.build_table(&line.0, &mut et, false);
                }
            }
            Geometry::Rect(rect) => self.build_polygon_table(&rect.to_polygon(), &mut et),
            Geometry::Triangle(triangle) => self.build_polygon_table(&triangle.to_polygon(), &mut et),
            Geometry::Polygon(polygon) => self.build_polygon_table(polygon, &mut et),
            Geometry::MultiPolygon(polygons) => {
                for polygon in polygons {
                    self.build_polygon_table(polygon, &mut et);
                }
            }
        }
        et
    }
}

/// Prepares a world-square geometry for [`ScanCover`]: clips points and open
/// lines to `valid` (always on `y`, and on `x` when `!wraps`), validates
/// polygons for finite coordinates, and when `wraps` is true shifts each
/// connected component by an integer world copy so its start lies in `[0, 1)`.
/// Polygons are clipped against `valid` directly during scanline conversion
/// rather than via boolean polygon clipping.
fn prepare_world_geometry(geom: &Geometry<f64>, valid: WorldBox, wraps: bool) -> Option<Geometry<f64>> {
    let in_y = |y: f64| y.is_finite() && (valid.min.y..=valid.max.y).contains(&y);
    let in_x = |x: f64| x.is_finite() && (wraps || (valid.min.x..=valid.max.x).contains(&x));
    let shift_x = |x: f64, shift: f64| if wraps { x - shift } else { x };

    let clip_open_chain = |coords: &[Coord<f64>], shift: f64| -> Vec<Vec<[f64; 2]>> {
        if coords.len() < 2 || !coords.iter().all(|c| c.x.is_finite() && c.y.is_finite()) {
            return Vec::new();
        }
        let pts: Vec<[f64; 2]> = coords.iter().map(|c| [shift_x(c.x, shift), c.y]).collect();
        let y_clipped = clip_line(&pts, valid.min.y, valid.max.y, 1, false);
        if wraps {
            y_clipped
        } else {
            y_clipped.into_iter().flat_map(|part| clip_line(&part, valid.min.x, valid.max.x, 0, false)).collect()
        }
    };

    let to_ls = |pts: Vec<[f64; 2]>| LineString(pts.into_iter().map(|[x, y]| Coord { x, y }).collect());

    let prepare_poly = |poly: &Polygon<f64>| -> Option<Polygon<f64>> {
        let shift = poly.exterior().0.first().map_or(0.0, |c| c.x.floor());
        let mut rings = Vec::with_capacity(1 + poly.interiors().len());
        let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
        for ring in std::iter::once(poly.exterior()).chain(poly.interiors()) {
            if !ring.0.iter().all(|c| c.x.is_finite() && c.y.is_finite()) {
                return None;
            }
            let distinct =
                if ring.0.len() > 1 && ring.0.first() == ring.0.last() { ring.0.len() - 1 } else { ring.0.len() };
            if distinct < 3 {
                continue;
            }
            let coords: Vec<Coord<f64>> = ring
                .0
                .iter()
                .map(|c| {
                    min_x = min_x.min(c.x);
                    max_x = max_x.max(c.x);
                    min_y = min_y.min(c.y);
                    max_y = max_y.max(c.y);
                    Coord { x: shift_x(c.x, shift), y: c.y }
                })
                .collect();
            rings.push(LineString(coords));
        }
        if max_y <= valid.min.y || min_y >= valid.max.y || (!wraps && (max_x <= valid.min.x || min_x >= valid.max.x)) {
            return None;
        }
        let mut iter = rings.into_iter();
        let exterior = iter.next()?;
        Some(Polygon::new(exterior, iter.collect()))
    };

    match geom {
        Geometry::GeometryCollection(collection) => {
            let kept: Vec<_> = collection.iter().filter_map(|g| prepare_world_geometry(g, valid, wraps)).collect();
            (!kept.is_empty()).then_some(Geometry::GeometryCollection(geo_types::GeometryCollection(kept)))
        }
        Geometry::Point(p) => (in_x(p.x()) && in_y(p.y())).then(|| {
            let x = if wraps { p.x() - p.x().floor() } else { p.x() };
            Geometry::Point(geo_types::Point::new(x, p.y()))
        }),
        Geometry::MultiPoint(pts) => {
            let kept: Vec<_> = pts
                .iter()
                .filter(|p| in_x(p.x()) && in_y(p.y()))
                .map(|p| {
                    let x = if wraps { p.x() - p.x().floor() } else { p.x() };
                    geo_types::Point::new(x, p.y())
                })
                .collect();
            (!kept.is_empty()).then_some(Geometry::MultiPoint(MultiPoint(kept)))
        }
        Geometry::Line(line) => {
            let shift = line.start.x.floor();
            let parts: Vec<_> = clip_open_chain(&[line.start, line.end], shift)
                .into_iter()
                .filter(|p| p.len() >= 2)
                .map(to_ls)
                .collect();
            (!parts.is_empty()).then_some(Geometry::MultiLineString(MultiLineString(parts)))
        }
        Geometry::LineString(ls) => {
            let shift = ls.0.first().map_or(0.0, |c| c.x.floor());
            let parts: Vec<_> = clip_open_chain(&ls.0, shift).into_iter().filter(|p| p.len() >= 2).map(to_ls).collect();
            (!parts.is_empty()).then_some(Geometry::MultiLineString(MultiLineString(parts)))
        }
        Geometry::MultiLineString(mls) => {
            let parts: Vec<_> = mls
                .iter()
                .flat_map(|ls| {
                    let shift = ls.0.first().map_or(0.0, |c| c.x.floor());
                    clip_open_chain(&ls.0, shift)
                })
                .filter(|p| p.len() >= 2)
                .map(to_ls)
                .collect();
            (!parts.is_empty()).then_some(Geometry::MultiLineString(MultiLineString(parts)))
        }
        Geometry::Rect(r) => prepare_poly(&r.to_polygon()).map(Geometry::Polygon),
        Geometry::Triangle(t) => prepare_poly(&t.to_polygon()).map(Geometry::Polygon),
        Geometry::Polygon(p) => prepare_poly(p).map(Geometry::Polygon),
        Geometry::MultiPolygon(mp) => {
            let polys: Vec<_> = mp.iter().filter_map(prepare_poly).collect();
            (!polys.is_empty()).then_some(Geometry::MultiPolygon(MultiPolygon(polys)))
        }
    }
}

type TileSpans = VecDeque<(i64, i64)>;

/// Implements a modified scan-line algorithm to provide a streaming iterator
/// over `(raw_x, y)` tile coordinates covered by an arbitrary shape.
///
/// A `BoundsMap` edge table is built from the input geometry, indexed by the
/// starting tile row of each monotonic `Bound`. For each row, `active_bounds`
/// aggregates all bounds entering or starting in that row and scans their x
/// extents; closed polygons merge spans using the non-zero winding rule and
/// clip each row/span directly against the valid world bounds.
struct ScanCover {
    max_tile: u64,
    is_closed: bool,
    y_bounds: Option<(f64, f64)>,
    x_bounds: Option<(f64, f64)>,

    /// The bounds map's entries not yet moved into `active_bounds`, in key
    /// order.
    current_bounds: Peekable<btree_map::IntoIter<u64, Bounds>>,
    /// List of bounds that begin at or before `tile_y`.
    active_bounds: Bounds,

    tile_x_spans: TileSpans,
    tile_y: u64,
    tile_x: i64,
}

impl ScanCover {
    fn max_tile(z: u8) -> u64 {
        1u64 << u32::from(z.min(32))
    }

    /// An empty cover at zoom `z`.
    fn empty(z: u8) -> ScanCover {
        ScanCover {
            max_tile: Self::max_tile(z),
            is_closed: false,
            y_bounds: None,
            x_bounds: None,
            current_bounds: BoundsMap::new().into_iter().peekable(),
            active_bounds: Bounds::new(),
            tile_x_spans: TileSpans::new(),
            tile_y: 0,
            tile_x: 0,
        }
    }

    /// The cover at zoom `z` of `geom` in tile coordinates.
    #[cfg(test)]
    fn new(z: u8, geom: &Geometry<f64>) -> ScanCover {
        Self::build(z, geom, None, None, |p| p)
    }

    /// The cover at zoom `z` of `geom` in the world square of `world`, clipped
    /// to `world.valid_world_box()` (horizontally only when `!world.wraps()`).
    /// Open geometries lying on the south (or, for non-wrapping CRSs, east)
    /// edge of `world.valid_world_box()` are nudged into the adjacent
    /// in-bounds tile so boundary geometries match
    /// [`TileRange::from_world_box_for`](crate::tile::tile_range::TileRange::from_world_box_for).
    fn new_in_world_square(z: u8, geom: &Geometry<f64>, world: &WorldMapping) -> ScanCover {
        let valid = world.valid_world_box();
        let wraps = world.wraps();
        let Some(prepared) = prepare_world_geometry(geom, valid, wraps) else {
            return Self::empty(z);
        };
        let scale = 2f64.powi(i32::from(z));
        if to_feature_type(Some(&prepared)) == FeatureType::Polygon {
            let y_bounds = Some((valid.min.y * scale, valid.max.y * scale));
            let x_bounds = (!wraps).then_some((valid.min.x * scale, valid.max.x * scale));
            Self::build(z, &prepared, y_bounds, x_bounds, |p: Point<f64>| Point::new(p.x * scale, p.y * scale))
        } else {
            Self::build(z, &prepared, None, None, |mut p: Point<f64>| {
                if p.y == valid.max.y {
                    p.y = p.y.next_down().max(valid.min.y);
                }
                if !wraps && p.x == valid.max.x {
                    p.x = p.x.next_down().max(valid.min.x);
                }
                Point::new(p.x * scale, p.y * scale)
            })
        }
    }

    fn build(
        z: u8,
        geom: &Geometry<f64>,
        y_bounds: Option<(f64, f64)>,
        x_bounds: Option<(f64, f64)>,
        project: impl Fn(Point<f64>) -> Point<f64>,
    ) -> ScanCover {
        let is_closed = to_feature_type(Some(geom)) == FeatureType::Polygon;
        let max_tile = Self::max_tile(z);

        let bounds_map = BuildBoundsMap { max_tile, y_bounds, project }.apply(geom);
        let empty = bounds_map.is_empty();
        let mut this = ScanCover {
            max_tile,
            is_closed,
            y_bounds,
            x_bounds,
            current_bounds: bounds_map.into_iter().peekable(),
            active_bounds: Bounds::new(),
            tile_x_spans: TileSpans::new(),
            tile_y: 0,
            tile_x: 0,
        };
        if empty {
            return this;
        }

        // Initialize the active edge table and current row span
        this.tile_y = 0;
        this.next_row();
        if let Some(&(first, _)) = this.tile_x_spans.front() {
            this.tile_x = first;
        }
        this
    }

    /// Aggregate all bounds that start in or enter into the next `tile_y` row,
    /// skipping empty rows between disjoint geometries (or rows clipped empty
    /// by `x_bounds`), scan their x extents, and merge spans using the
    /// non-zero winding rule for polygons.
    fn next_row(&mut self) {
        while self.tile_x_spans.is_empty() && self.tile_y < self.max_tile {
            if let Some((_, y_max)) = self.y_bounds
                && (self.tile_y as f64) >= y_max
            {
                break;
            }
            if self.active_bounds.is_empty() {
                let Some(&(first, _)) = self.current_bounds.peek() else {
                    break;
                };
                if first > self.tile_y {
                    self.tile_y = first;
                }
            }
            let tile_y = self.tile_y;
            if let Some((_, bounds)) = self.current_bounds.next_if(|&(first, _)| first == tile_y) {
                self.active_bounds.extend(bounds);
            }
            let xps = scan_row(self.tile_y, &mut self.active_bounds, self.is_closed, self.y_bounds);
            if let Some((first, rest)) = xps.split_first() {
                if self.is_closed {
                    self.merge_closed_spans(first, rest);
                } else {
                    self.merge_open_spans(first, rest);
                }
            }
            if self.tile_x_spans.is_empty() {
                self.tile_y = self.next_excluded_row();
            }
        }
    }

    /// Next row to inspect after a row produced no spans. When active closed
    /// bounds all lie outside `x_bounds`, jumps straight to the earliest row
    /// where a bound turns, crosses into `x_bounds`, or a new bound starts,
    /// avoiding row-by-row scans across tall excluded regions at high zooms.
    fn next_excluded_row(&mut self) -> u64 {
        let next = self.tile_y + 1;
        let Some((x_min, x_max)) = self.x_bounds else {
            return next;
        };
        if !self.is_closed || self.active_bounds.is_empty() {
            return next;
        }
        let mut jump = self.current_bounds.peek().map_or(self.max_tile, |&(first, _)| first);
        if let Some((_, y_max)) = self.y_bounds {
            jump = jump.min(y_max.ceil().max(0.0) as u64);
        }
        let next_y_f = next as f64;
        for b in &self.active_bounds {
            let (Some(&p0), Some(&p1)) = (b.points.get(b.current_point), b.points.get(b.current_point + 1)) else {
                return next;
            };
            let x_next = b.interpolate(next_y_f);
            let event_y = if (x_next <= x_min && p1.x <= x_min) || (x_next >= x_max && p1.x >= x_max) {
                p1.y
            } else if x_next < x_min && p1.x > x_min {
                p0.y + (x_min - p0.x) * (p1.y - p0.y) / (p1.x - p0.x)
            } else if x_next > x_max && p1.x < x_max {
                p0.y + (x_max - p0.x) * (p1.y - p0.y) / (p1.x - p0.x)
            } else {
                return next;
            };
            let row = event_y.floor().max(0.0) as u64;
            jump = jump.min(row);
            if jump <= next {
                return next;
            }
        }
        jump.max(next)
    }

    fn merge_open_spans(&mut self, first: &FloatSpan, rest: &[FloatSpan]) {
        let to_tile = |xp: &FloatSpan| {
            let xmin = xp.xmin.floor() as i64;
            let mut xmax = xp.xmax.ceil() as i64;
            // An open geometry (point or vertical line) on an exact tile-column
            // boundary produces `floor(x) == ceil(x)`; assign it to column `floor(x)`.
            if xmin == xmax {
                xmax = xmin.saturating_add(1);
            }
            (xmin, xmax)
        };
        let (mut x_min, mut x_max) = to_tile(first);
        for xp in rest {
            let (xmin, xmax) = to_tile(xp);
            if xmin > x_max && xmax >= x_max {
                self.tile_x_spans.push_back((x_min, x_max));
                x_min = xmin;
            }
            x_max = std::cmp::max(x_max, xmax);
        }
        self.tile_x_spans.push_back((x_min, x_max));
    }

    fn merge_closed_spans(&mut self, first: &FloatSpan, rest: &[FloatSpan]) {
        let mut push_span = |mut lo: f64, mut hi: f64| {
            if let Some((x_min, x_max)) = self.x_bounds {
                if hi <= x_min || lo >= x_max {
                    return;
                }
                lo = lo.max(x_min);
                hi = hi.min(x_max);
            }
            let tile_min = lo.floor() as i64;
            let tile_max = hi.ceil() as i64;
            if tile_min < tile_max {
                if let Some(last) = self.tile_x_spans.back_mut()
                    && tile_min <= last.1
                {
                    last.1 = last.1.max(tile_max);
                } else {
                    self.tile_x_spans.push_back((tile_min, tile_max));
                }
            }
        };

        let mut x_min = first.xmin;
        let mut x_max = first.xmax;
        let mut nz_rule: i32 = i32::from(first.winding);
        for xp in rest {
            if nz_rule == 0 && xp.xmin > x_max && xp.xmax >= x_max {
                push_span(x_min, x_max);
                x_min = xp.xmin;
            }
            nz_rule += i32::from(xp.winding);
            x_max = x_max.max(xp.xmax);
        }
        push_span(x_min, x_max);
    }
}

impl Iterator for ScanCover {
    type Item = (i64, u32);

    fn next(&mut self) -> Option<(i64, u32)> {
        let &(_, end) = self.tile_x_spans.front()?;
        if self.tile_x >= end || self.tile_y >= self.max_tile {
            return None;
        }

        let x = self.tile_x;
        let y = self.tile_y as u32;
        self.tile_x += 1;
        if self.tile_x >= end {
            self.tile_x_spans.pop_front();
            if self.tile_x_spans.is_empty() {
                self.tile_y += 1;
                self.next_row();
            }
            if let Some(&(first, _)) = self.tile_x_spans.front() {
                self.tile_x = first;
            }
        }
        Some((x, y))
    }
}

/// Calls `f` with each canonical tile of `world` at zoom `z` covered by `geom`
/// (in world-square coordinates), respecting `world.valid_world_box()` and
/// horizontal wrapping (`world.wraps()`, deduplicating wrapped columns).
pub(crate) fn cover_world_geometry(
    geom: &Geometry<f64>,
    world: &WorldMapping,
    z: u8,
    mut f: impl FnMut(CanonicalTileID),
) {
    if let Geometry::GeometryCollection(collection) = geom {
        let mut tiles = std::collections::BTreeSet::new();
        let mut stack: Vec<&Geometry<f64>> = collection.0.iter().collect();
        while let Some(member) = stack.pop() {
            if let Geometry::GeometryCollection(nested) = member {
                stack.extend(nested.0.iter());
            } else {
                cover_single_world_geometry(member, world, z, |id| {
                    tiles.insert(id);
                });
            }
        }
        for id in tiles {
            f(id);
        }
        return;
    }
    cover_single_world_geometry(geom, world, z, f);
}

fn cover_single_world_geometry(geom: &Geometry<f64>, world: &WorldMapping, z: u8, mut f: impl FnMut(CanonicalTileID)) {
    let wraps = world.wraps();
    let grid = 1i64 << u32::from(z.min(32));
    let mut seen_row: Option<u32> = None;
    let mut seen_x: HashSet<u32> = HashSet::default();
    for (raw_x, y) in ScanCover::new_in_world_square(z, geom, world) {
        let x = if wraps {
            raw_x.rem_euclid(grid) as u32
        } else if (0..grid).contains(&raw_x) {
            raw_x as u32
        } else {
            continue;
        };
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
mod tests {
    use geo_types::{Geometry, LineString, MultiLineString, MultiPoint, MultiPolygon, Polygon};
    use mln_style::crs::{MERCATOR, WorldMapping};
    use mln_style::feature::Feature;
    use mln_style::sources::geojson::features_to_world;
    use mln_style::tile_id::CanonicalTileID;

    use super::{ScanCover, cover_world_geometry};

    fn cn(z: u8, x: u32, y: u32) -> CanonicalTileID {
        CanonicalTileID::new(z, x, y)
    }

    fn line(coords: &[(f64, f64)]) -> LineString<f64> {
        coords.iter().copied().collect()
    }

    fn polygon(rings: Vec<LineString<f64>>) -> Polygon<f64> {
        let mut rings = rings.into_iter();
        Polygon::new(rings.next().expect("an exterior"), rings.collect())
    }

    fn cover_lng_lat(geom: Geometry<f64>, z: u8) -> Vec<CanonicalTileID> {
        let features = features_to_world(vec![Feature::new(geom)], &MERCATOR);
        let mut tiles = Vec::new();
        if let Some(world_geom) = features.into_iter().next().and_then(|f| f.geometry) {
            cover_world_geometry(&world_geom, &MERCATOR, z, |id| tiles.push(id));
        }
        tiles
    }

    #[test]
    fn a_span_inside_another_keeps_the_outer_end() {
        let lines = Geometry::MultiLineString(MultiLineString(vec![
            LineString::from(vec![(0.5, 0.5), (9.5, 0.5)]),
            LineString::from(vec![(2.5, 0.5), (3.5, 0.5)]),
        ]));
        let tiles: Vec<_> = ScanCover::new(4, &lines).collect();
        assert_eq!(tiles, (0..10).map(|x| (x, 0)).collect::<Vec<_>>());
    }

    #[test]
    fn a_span_west_of_the_world_ends_at_its_last_tile() {
        let line = Geometry::LineString(LineString::from(vec![(-5.5, 0.5), (-3.5, 0.5)]));
        let tiles: Vec<_> = ScanCover::new(4, &line).collect();
        assert_eq!(tiles, vec![(-6, 0), (-5, 0), (-4, 0)]);
    }

    #[test]
    fn a_cover_of_a_geometry_lists_the_tiles_it_touches() {
        let row = |z, y, xs: std::ops::RangeInclusive<u32>| xs.map(move |x| cn(z, x, y));
        let cases: Vec<(&str, Geometry<f64>, u8, Vec<CanonicalTileID>)> = vec![
            ("a point", Geometry::Point(geo_types::Point::new(-122.5744, 37.6609)), 2, vec![cn(2, 0, 1)]),
            (
                "points",
                Geometry::MultiPoint(MultiPoint(line(&[(-122.5, 37.76), (-122.4, 37.76)]).into_points())),
                20,
                vec![cn(20, 167_480, 405_351), cn(20, 167_772, 405_351)],
            ),
            (
                "a line",
                Geometry::LineString(line(&[
                    (-121.493_682_861_328_12, 38.579_037_146_674_59),
                    (-122.442_283_630_371_1, 37.773_157_169_570_695),
                ])),
                10,
                vec![
                    cn(10, 166, 392),
                    cn(10, 165, 393),
                    cn(10, 166, 393),
                    cn(10, 164, 394),
                    cn(10, 165, 394),
                    cn(10, 163, 395),
                    cn(10, 164, 395),
                ],
            ),
            (
                "a line crossing the antimeridian",
                Geometry::LineString(line(&[
                    (-179.933_429_145_813, 38.892_101_707_724_315),
                    (-180.023_944_854_736_33, 38.892_034_903_118_32),
                ])),
                10,
                vec![cn(10, 1023, 391), cn(10, 0, 391)],
            ),
            (
                "lines",
                Geometry::MultiLineString(MultiLineString(vec![
                    line(&[(-122.5, 37.76), (-122.4, 37.76)]),
                    line(&[(-122.5, 37.72), (-122.4, 37.72)]),
                ])),
                14,
                row(14, 6333, 2616..=2621).chain(row(14, 6335, 2616..=2621)).collect(),
            ),
            (
                "an open polygon",
                Geometry::Polygon(polygon(vec![line(&[(1.0, 34.2), (1.0, 34.4), (0.5, 34.3)])])),
                10,
                vec![cn(10, 513, 407), cn(10, 514, 407), cn(10, 513, 408), cn(10, 514, 408)],
            ),
            ("a line of one point", Geometry::LineString(line(&[(1.0, 35.0)])), 16, vec![]),
            ("a polygon of one point", Geometry::Polygon(polygon(vec![line(&[(1.0, 35.0)])])), 16, vec![]),
        ];
        for (what, geometry, zoom, expected) in cases {
            assert_eq!(expected, cover_lng_lat(geometry, zoom), "{what}");
        }
    }

    #[test]
    fn a_cover_of_a_polygon_leaves_out_its_holes() {
        let europe = line(&[
            (5.097_656_25, 53.067_626_642_387_374),
            (2.373_046_875, 43.389_081_939_117_496),
            (-4.746_093_75, 48.458_351_882_808_66),
            (-1.494_140_625, 37.090_239_803_072_08),
            (22.587_890_625, 36.244_273_184_939_09),
            (31.640_625, 46.134_170_046_243_26),
            (17.841_796_875, 54.724_620_194_924_5),
            (5.097_656_25, 53.067_626_642_387_374),
        ]);
        let hole = line(&[
            (19.6875, 49.667_627_822_621_94),
            (22.851_562_5, 43.516_688_535_029_06),
            (13.623_046_875, 45.089_035_564_831_036),
            (16.347_656_25, 39.095_962_936_305_476),
            (5.185_546_875, 41.244_772_343_082_076),
            (8.701_171_874_999_998, 50.233_151_832_472_245),
            (19.6875, 49.667_627_822_621_94),
        ]);
        let asia = line(&[
            (59.150_390_625, 45.460_130_637_921_004),
            (65.126_953_125, 41.112_468_789_180_88),
            (69.169_921_875, 47.457_808_530_750_31),
            (63.896_484_375, 50.064_191_736_659_104),
            (59.150_390_625, 45.460_130_637_921_004),
        ]);

        let holed = cover_lng_lat(Geometry::Polygon(polygon(vec![europe.clone(), hole])), 8);
        assert!(holed.contains(&cn(8, 134, 87)));
        assert!(holed.contains(&cn(8, 139, 87)));
        assert!(!holed.contains(&cn(8, 136, 87)), "in the hole");

        let multi = MultiPolygon(vec![polygon(vec![europe]), polygon(vec![asia])]);
        let both = cover_lng_lat(Geometry::MultiPolygon(multi), 8);
        assert_eq!(424, both.len());
        for tile in [cn(8, 139, 87), cn(8, 136, 87), cn(8, 174, 94)] {
            assert!(both.contains(&tile), "{tile:?}");
        }
    }

    /// Clipping polygons against valid bounds uses the same non-zero winding
    /// fill rule as the scanline pass, so concentric same-winding rings stay
    /// filled instead of turning into an even-odd hole.
    #[test]
    fn clipped_same_winding_rings_keep_nonzero_interior() {
        // Outer ring extends past y < 0 to force clipping; inner ring has the
        // same winding direction as the outer ring.
        let outer = line(&[(0.1, -0.1), (0.9, -0.1), (0.9, 0.9), (0.1, 0.9), (0.1, -0.1)]);
        let inner = line(&[(0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7), (0.3, 0.3)]);
        let poly = Geometry::Polygon(polygon(vec![outer, inner]));
        let mut tiles = Vec::new();
        cover_world_geometry(&poly, &WorldMapping::default(), 4, |id| tiles.push(id));
        // Tile (4, 8, 8) lies strictly inside the inner ring [0.3, 0.7]^2 -> [4.8, 11.2]^2.
        assert!(tiles.contains(&cn(4, 8, 8)), "interior tile must remain filled under non-zero rule");
    }

    #[test]
    fn clipped_concave_polygon_does_not_bridge_disconnected_pieces() {
        // U-shape whose connecting bar lies north of y = 0; only the two
        // disjoint arms enter [0, 1]^2, leaving the middle gap uncovered.
        let u_shape = Geometry::Polygon(polygon(vec![line(&[
            (0.1, -0.2),
            (0.9, -0.2),
            (0.9, 0.5),
            (0.7, 0.5),
            (0.7, -0.1),
            (0.3, -0.1),
            (0.3, 0.5),
            (0.1, 0.5),
            (0.1, -0.2),
        ])]));
        let mut tiles = Vec::new();
        cover_world_geometry(&u_shape, &WorldMapping::default(), 4, |id| tiles.push(id));
        assert!(tiles.contains(&cn(4, 2, 0)));
        assert!(tiles.contains(&cn(4, 12, 0)));
        assert!(!tiles.contains(&cn(4, 8, 0)), "gap between arms must stay empty on top row");

        // C-shape whose connecting bar lies west of x_min = 2.0 on a bounded
        // non-wrapping plane; the middle row between the two arms must stay empty
        // and scanning must still reach the bottom arm.
        let c_shape = Geometry::Polygon(polygon(vec![line(&[
            (0.0, 1.0),
            (6.0, 1.0),
            (6.0, 2.0),
            (1.0, 2.0),
            (1.0, 4.0),
            (6.0, 4.0),
            (6.0, 5.0),
            (0.0, 5.0),
            (0.0, 1.0),
        ])]));
        let covered: Vec<_> = ScanCover::build(3, &c_shape, Some((0.0, 8.0)), Some((2.0, 8.0)), |p| p).collect();
        assert!(covered.contains(&(2, 1)));
        assert!(covered.contains(&(5, 1)));
        assert!(covered.contains(&(2, 4)));
        assert!(covered.contains(&(5, 4)));
        assert!(!covered.iter().any(|&(_, y)| y == 2 || y == 3), "middle gap rows must stay empty");
        assert!(!covered.iter().any(|&(x, _)| x < 2), "columns west of x_min must be excluded");

        // At high zoom, a tall excluded gap between arms jumps past excluded
        // rows without walking O(2^z) rows.
        let s = f64::from(1u32 << 22);
        let tall_c = Geometry::Polygon(polygon(vec![line(&[
            (-10.0, 1.0),
            (3.0, 1.0),
            (3.0, 2.0),
            (-1.0, 2.0),
            (-1.0, s - 2.0),
            (3.0, s - 2.0),
            (3.0, s - 1.0),
            (-10.0, s - 1.0),
            (-10.0, 1.0),
        ])]));
        let tall: Vec<_> = ScanCover::build(22, &tall_c, Some((0.0, s)), Some((0.0, s)), |p| p).collect();
        assert_eq!(tall, vec![(0, 1), (1, 1), (2, 1), (0, (1 << 22) - 2), (1, (1 << 22) - 2), (2, (1 << 22) - 2)]);
    }

    #[test]
    fn geometry_collection_covers_union_of_members_preserving_fill_semantics() {
        let pt = Geometry::Point(geo_types::Point::new(-122.5744, 37.6609));
        let poly =
            Geometry::Polygon(polygon(vec![line(&[(0.0, 0.0), (45.0, 0.0), (45.0, 45.0), (0.0, 45.0), (0.0, 0.0)])]));
        let gc = Geometry::GeometryCollection(geo_types::GeometryCollection(vec![pt.clone(), poly.clone()]));
        let tiles = cover_lng_lat(gc, 2);
        let mut expected = cover_lng_lat(pt, 2);
        expected.extend(cover_lng_lat(poly, 2));
        expected.sort();
        expected.dedup();
        assert_eq!(tiles, expected);
    }
}
