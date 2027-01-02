//! Fill polygons whose corners `fill-rounded-corner-distance` rounds.
//!
//! The distance follows the zoom, so a bucket meshes its polygons for any
//! distance, and each vertex carries how it moves with it ([`FillArcVertex`]):
//! the vertex shaders put it on its corner's arc for the distance a frame
//! draws with. Each corner becomes an arc that meets its edges
//! `min(distance, max_cut)` from it, where `max_cut` keeps the corner's
//! triangle clear of the rest of the polygon. As the distance changes, each
//! arc scales about its corner.
//!
//! A polygon's mesh is a core that doesn't move and, at each rounded corner,
//! triangles that move with it alone. The core's rings run through two points
//! on the edges of each rounded corner, just past where its arc can meet
//! them, and through a concave corner itself. A convex corner fills between
//! those points with an ear to the middle vertex of its arc and fans from
//! each point to its half of the arc; a concave corner fans from itself to
//! its arc. As each corner's triangles move with one corner only, they stay
//! whole at every distance, and so do the pieces that the globe subdivides
//! them into.

use std::ops::Range;

use glam::DVec2;
use mln_style::geometry::Point;

use crate::layers::fill::bucket::FillLayoutVertex;
use crate::layers::is_boundary_edge;
use crate::layers::tessellator::trim_vec;

/// High-water capacities kept in thread-local rounding scratch across tiles.
const MAX_SCRATCH_VERTICES: usize = 4096;
const MAX_SCRATCH_RINGS: usize = 256;
const MAX_SCRATCH_GRID_EDGES: usize = 8192;

/// How a rounded fill's vertex moves with the corner distance, in the
/// attribute `arc`: x and y are how far it moves per tile unit of distance,
/// in units of 2⁻¹⁴, for the distance clamped between w and z tile units. A
/// vertex that doesn't move has zeros, which a draw without the attribute
/// binds; one with w and z alike stays put that far along x and y, which
/// places it between whole tile units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct FillArcVertex {
    pub(crate) a1: [i16; 4],
}

mln_engine::vertex_attributes!(FillArcVertex { a1 => "arc": Short4 });

/// The scale of [`FillArcVertex`]'s offsets.
const ARC_OFFSET_SCALE: f64 = 16384.0;

/// Tile units between where a corner's arc can meet an edge and the core's
/// point on the edge, so that the two never round to the same point.
const EDGE_MARGIN: f64 = 2.0;

/// How far, in tile units, an arc's chords may stray from its circle; a
/// corner whose arc would stray no further from it stays sharp. At a tile's
/// own zoom a tile unit is 1/16 of a pixel, so this is at most 1/8 of a
/// pixel before the next zoom's tile takes over (and larger only when a
/// tile draws overscaled past its last zoom).
const ARC_TOLERANCE: f64 = 1.0;

/// Fewest edges a polygon has before [`EdgeIndex`] builds a grid over them
/// instead of checking them directly.
const MIN_GRID_EDGES: usize = 12;

/// Sine of the smallest turn, 5°, that a corner rounds: a ring that runs on
/// almost straight, or turns back almost onto itself, keeps the corner sharp.
const MIN_TURN_SINE: f64 = 0.087_155_742_747_658_17;

/// A vertex of a rounded polygon: `base`, and `offset` for each tile unit
/// of the corner distance clamped between `min_cut` and `max_cut`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Moving {
    pub(crate) base: DVec2,
    pub(crate) offset: DVec2,
    pub(crate) min_cut: f64,
    pub(crate) max_cut: f64,
    /// The corner it moves with, unique in the polygon; `None` for a vertex
    /// that doesn't move.
    pub(crate) corner: Option<u32>,
}

impl Moving {
    #[must_use]
    pub(crate) fn fixed(p: DVec2) -> Moving {
        Moving { base: p, offset: DVec2::ZERO, min_cut: 0.0, max_cut: 0.0, corner: None }
    }

    /// A vertex that stays `distance` along the unit vector `direction`
    /// from `from`.
    #[must_use]
    pub(crate) fn along(from: DVec2, direction: DVec2, distance: f64) -> Moving {
        Moving { base: from, offset: direction, min_cut: distance, max_cut: distance, corner: None }
    }

    /// Where it is at a corner distance of `cut` tile units.
    #[must_use]
    pub(crate) fn at(&self, cut: f64) -> DVec2 {
        self.base + self.offset * cut.clamp(self.min_cut, self.max_cut)
    }

    /// Where it is when the distance reaches its corner's `max_cut`, which a
    /// mesh is triangulated and subdivided at.
    #[must_use]
    pub(crate) fn at_max(&self) -> DVec2 {
        self.base + self.offset * self.max_cut
    }

    /// The weighted sum of `vertices`, if they move with the same corner or
    /// not at all; `None` otherwise.
    #[must_use]
    pub(crate) fn mix(vertices: &[(f64, &Moving)]) -> Option<Moving> {
        let mut moving = vertices.iter().map(|(_, v)| v).filter(|v| v.corner.is_some());
        let first = moving.next().copied();
        if moving.any(|v| Some(v.corner) != first.map(|f| f.corner)) {
            return None;
        }
        // A vertex that stays put adds its place.
        let base = vertices.iter().map(|&(w, v)| if v.corner.is_some() { v.base } else { v.at(0.0) } * w).sum();
        let offset = vertices.iter().filter(|(_, v)| v.corner.is_some()).map(|&(w, v)| v.offset * w).sum();
        Some(match first {
            Some(first) => Moving { base, offset, ..*first },
            None => Moving::fixed(base),
        })
    }

    /// The vertex's attributes.
    #[must_use]
    pub(crate) fn vertex(&self) -> (FillLayoutVertex, FillArcVertex) {
        let round = |v: f64| v.round() as i16;
        let pos = FillLayoutVertex { a1: [round(self.base.x), round(self.base.y)] };
        if self.offset == DVec2::ZERO {
            return (pos, FillArcVertex::default());
        }
        let offset = self.offset * ARC_OFFSET_SCALE;
        (pos, FillArcVertex { a1: [round(offset.x), round(offset.y), round(self.max_cut), round(self.min_cut)] })
    }
}

/// A polygon with rounded corners, before it is drawn: its vertices, the
/// rings of its core, the triangles of its corners, and its outlines.
#[derive(Debug, Default)]
pub(crate) struct RoundedPolygon {
    pub(crate) vertices: Vec<Moving>,
    /// The core's rings concatenated as indices of `vertices` that don't move,
    /// sliced by `core_ranges`.
    pub(crate) core_indices: Vec<u32>,
    pub(crate) core_ranges: Vec<Range<usize>>,
    /// The corners' triangles, each of vertices that move with one corner or
    /// not at all.
    pub(crate) corners: Vec<[u32; 3]>,
    /// The outline of each ring along its arcs concatenated, sliced by
    /// `outline_ranges`.
    pub(crate) outline_indices: Vec<u32>,
    pub(crate) outline_ranges: Vec<Range<usize>>,
}

impl RoundedPolygon {
    pub(crate) fn clear(&mut self) {
        self.vertices.clear();
        self.core_indices.clear();
        self.core_ranges.clear();
        self.corners.clear();
        self.outline_indices.clear();
        self.outline_ranges.clear();
    }

    pub(crate) fn trim(&mut self) {
        trim_vec(&mut self.vertices, MAX_SCRATCH_VERTICES);
        trim_vec(&mut self.core_indices, MAX_SCRATCH_VERTICES);
        trim_vec(&mut self.core_ranges, MAX_SCRATCH_RINGS);
        trim_vec(&mut self.corners, MAX_SCRATCH_VERTICES);
        trim_vec(&mut self.outline_indices, MAX_SCRATCH_VERTICES);
        trim_vec(&mut self.outline_ranges, MAX_SCRATCH_RINGS);
    }

    pub(crate) fn outlines(&self) -> impl Iterator<Item = &[u32]> + '_ {
        self.outline_ranges.iter().map(|range| &self.outline_indices[range.clone()])
    }
}

/// Reusable scratch buffers for rounding polygons across features in a fill
/// bucket.
#[derive(Default)]
pub(crate) struct RoundedScratch {
    ring_points: Vec<DVec2>,
    ring_ranges: Vec<Range<usize>>,
    grid: EdgeGrid,
    arcs: Vec<Option<Arc>>,
    offsets: Vec<DVec2>,
    pub(crate) rounded: RoundedPolygon,
}

impl RoundedScratch {
    pub(crate) fn trim(&mut self) {
        trim_vec(&mut self.ring_points, MAX_SCRATCH_VERTICES);
        trim_vec(&mut self.ring_ranges, MAX_SCRATCH_RINGS);
        self.grid.trim();
        trim_vec(&mut self.arcs, MAX_SCRATCH_VERTICES);
        trim_vec(&mut self.offsets, MAX_SCRATCH_VERTICES);
        self.rounded.trim();
    }
}

/// The arc that rounds a corner, at a distance of one tile unit.
struct Arc {
    /// Where its vertices' offsets from the corner lie in the polygon's
    /// offsets, from the edge before it to the edge after it.
    offsets: Range<usize>,
    max_cut: f64,
    /// Whether the polygon's interior lies inside the angle at the corner:
    /// rounding cuts area away from a convex corner and adds area to a
    /// concave one.
    convex: bool,
}

/// Rounds the corners of `polygon`, an outer ring and its holes, into
/// `scratch.rounded`, returning `true` if any corner rounded.
///
/// A corner stays sharp where either of its edges lies on a line the tile
/// was clipped at, since the neighbouring tile draws the rest of the feature
/// and the two have to meet; where the ring turns by under 5° or turns back
/// within 5° of itself; where the rest of the polygon comes too close to
/// round it; and where its arc would stay within [`ARC_TOLERANCE`] of it. A
/// corner rounds over at most half its shorter edge, and no further than
/// the triangle it cuts or adds stays clear of the polygon's other edges.
#[cfg_attr(mln_opt_speed, optimize(speed))]
pub(crate) fn round_polygon<R: AsRef<[Point<i16>]>>(polygon: &[R], scratch: &mut RoundedScratch) -> bool {
    scratch.ring_points.clear();
    scratch.ring_ranges.clear();
    for ring in polygon {
        let start = scratch.ring_points.len();
        push_distinct_points(ring.as_ref(), &mut scratch.ring_points);
        scratch.ring_ranges.push(start..scratch.ring_points.len());
    }
    let total_points = scratch.ring_points.len();
    let grid = if total_points >= MIN_GRID_EDGES {
        scratch.grid.build(&scratch.ring_points, &scratch.ring_ranges);
        Some(&scratch.grid)
    } else {
        None
    };
    let edges = EdgeIndex { points: &scratch.ring_points, ranges: &scratch.ring_ranges, grid };
    scratch.arcs.clear();
    scratch.arcs.reserve(total_points);
    scratch.offsets.clear();
    for (ring_index, range) in scratch.ring_ranges.iter().enumerate() {
        ring_arcs(&scratch.ring_points[range.clone()], ring_index, &edges, &mut scratch.arcs, &mut scratch.offsets);
    }
    if scratch.offsets.is_empty() {
        return false;
    }
    // A corner that rounds adds its arc and up to two vertices besides its
    // own: the core's points on its edges, and a concave corner keeps its
    // own.
    let rounding = scratch.arcs.iter().flatten().count();
    let rounded = &mut scratch.rounded;
    rounded.clear();
    rounded.vertices.reserve(total_points + 2 * rounding + scratch.offsets.len());
    rounded.core_indices.reserve(total_points + 2 * rounding);
    rounded.core_ranges.reserve(scratch.ring_ranges.len());
    rounded.corners.reserve(scratch.offsets.len());
    rounded.outline_indices.reserve(total_points + rounding + scratch.offsets.len());
    rounded.outline_ranges.reserve(scratch.ring_ranges.len());

    let mut corners = 0;
    let mut arc_start = 0;
    for range in &scratch.ring_ranges {
        let points = &scratch.ring_points[range.clone()];
        let arc_end = arc_start + points.len();
        add_ring(rounded, points, &scratch.arcs[arc_start..arc_end], &scratch.offsets, &mut corners);
        arc_start = arc_end;
    }
    true
}

/// Appends the points of `ring` to `out` without the ones that repeat the one
/// before, or its first at the end.
fn push_distinct_points(ring: &[Point<i16>], out: &mut Vec<DVec2>) {
    let start = out.len();
    out.reserve(ring.len());
    for &p in ring {
        let p = DVec2::new(f64::from(p.x), f64::from(p.y));
        if out[start..].last() != Some(&p) {
            out.push(p);
        }
    }
    while out.len() > start + 1 && out.get(start) == out.last() {
        out.pop();
    }
}

/// Adds to `arcs` the arc of each corner of the ring `points`, the
/// polygon's ring `ring_index` (a hole after the first), that rounds, with
/// their vertices' offsets added to `offsets`.
#[cfg_attr(mln_opt_speed, optimize(speed))]
fn ring_arcs(
    points: &[DVec2],
    ring_index: usize,
    edges: &EdgeIndex<'_>,
    arcs: &mut Vec<Option<Arc>>,
    offsets: &mut Vec<DVec2>,
) {
    let n = points.len();
    if n < 3 {
        arcs.resize_with(arcs.len() + n, || None);
        return;
    }
    let area: f64 = (0..n).map(|i| points[(i + n - 1) % n].perp_dot(points[i])).sum();
    if area == 0.0 {
        arcs.resize_with(arcs.len() + n, || None);
        return;
    }
    // A hole's interior is outside the polygon, so its corners turn the
    // other way.
    let interior_turn = if ring_index > 0 { -area.signum() } else { area.signum() };
    arcs.extend((0..n).map(|i| {
        let (previous, corner, next) = (points[(i + n - 1) % n], points[i], points[(i + 1) % n]);
        if on_clip_line(previous, corner) || on_clip_line(corner, next) {
            return None;
        }
        let (incoming, outgoing) = (corner - previous, next - corner);
        let (incoming_length, outgoing_length) = (incoming.length(), outgoing.length());
        let turn = incoming.perp_dot(outgoing);
        if turn.abs() < MIN_TURN_SINE * incoming_length * outgoing_length {
            return None;
        }
        let (towards_previous, towards_next) = (-incoming / incoming_length, outgoing / outgoing_length);
        // The core's points on the edges lie `EDGE_MARGIN` past the
        // cut, within half of each edge and short of anything else.
        let half_edge = 0.5 * incoming_length.min(outgoing_length);
        let clearance = edges.clearance(corner, towards_previous, towards_next, half_edge, (ring_index, i));
        let max_cut = (half_edge.min(clearance - 1.0) - EDGE_MARGIN).floor();
        if max_cut < 1.0 {
            return None;
        }
        let start = offsets.len();
        add_arc_offsets(towards_previous, towards_next, max_cut, 4 * n, offsets)?;
        Some(Arc { offsets: start..offsets.len(), max_cut, convex: turn.signum() == interior_turn })
    }));
}

/// Whether the edge from `a` to `b` runs along a line the tile was clipped
/// at ([`is_boundary_edge`]).
fn on_clip_line(a: DVec2, b: DVec2) -> bool {
    // The points are a ring's, of tile coordinates.
    let point = |p: DVec2| Point::new(p.x as i16, p.y as i16);
    is_boundary_edge(point(a), point(b))
}

/// The edges of a polygon's rings, on a grid over their bounds when there
/// are enough edges to pay for one.
struct EdgeIndex<'a> {
    points: &'a [DVec2],
    ranges: &'a [Range<usize>],
    grid: Option<&'a EdgeGrid>,
}

/// A grid over a polygon's bounds holding its edges cell by cell.
#[derive(Default)]
struct EdgeGrid {
    min: DVec2,
    cell_size: f64,
    cells_per_side: usize,
    /// The edges, as (ring, first vertex), cell by cell.
    edges: Vec<(usize, usize)>,
    /// Where each cell's edges start in `edges`, and after the last cell's,
    /// where they end.
    cell_starts: Vec<usize>,
    /// Next write position per cell while populating `edges`.
    next: Vec<usize>,
}

impl EdgeIndex<'_> {
    fn ring(&self, index: usize) -> &[DVec2] {
        &self.points[self.ranges[index].clone()]
    }

    /// How far, up to `reach`, the triangle of the corner `corner` (the
    /// vertex `corner_at` of a ring) and the points that far along its
    /// edges, towards `towards_previous` and `towards_next`, grows before
    /// it meets another edge of the polygon.
    #[cfg_attr(mln_opt_speed, optimize(speed))]
    fn clearance(
        &self,
        corner: DVec2,
        towards_previous: DVec2,
        towards_next: DVec2,
        reach: f64,
        corner_at: (usize, usize),
    ) -> f64 {
        let (r, i) = corner_at;
        let n = self.ring(r).len();
        let adjacent = [(r, (i + n - 1) % n), (r, i)];
        let mut clearance = reach;
        let mut check = |er: usize, ei: usize| {
            if adjacent.contains(&(er, ei)) {
                return;
            }
            let ring = self.ring(er);
            let (a, b) = (ring[ei], ring[(ei + 1) % ring.len()]);
            clearance = clearance.min(cone_distance(corner, towards_previous, towards_next, a, b));
        };
        if let Some(grid) = self.grid {
            let (p, q) = (corner + towards_previous * reach, corner + towards_next * reach);
            for cell in grid.cells_over(corner.min(p).min(q), corner.max(p).max(q)) {
                for &(er, ei) in &grid.edges[grid.cell_starts[cell]..grid.cell_starts[cell + 1]] {
                    check(er, ei);
                }
            }
        } else {
            for (er, range) in self.ranges.iter().enumerate() {
                for ei in 0..range.len() {
                    check(er, ei);
                }
            }
        }
        clearance
    }
}

impl EdgeGrid {
    fn build(&mut self, points: &[DVec2], ranges: &[Range<usize>]) {
        let min = points.iter().fold(DVec2::splat(f64::INFINITY), |a, &b| a.min(b));
        let max = points.iter().fold(DVec2::splat(f64::NEG_INFINITY), |a, &b| a.max(b));
        let cells_per_side = ((points.len() as f64).sqrt().ceil() as usize).clamp(1, 64);
        let cell_size = ((max - min).max_element() / cells_per_side as f64).max(1.0);
        let cell_count = cells_per_side * cells_per_side;
        self.min = min;
        self.cell_size = cell_size;
        self.cells_per_side = cells_per_side;
        self.cell_starts.clear();
        self.cell_starts.resize(cell_count + 1, 0);
        let ring_edges = || {
            ranges.iter().enumerate().flat_map(|(r, range)| {
                let ring = &points[range.clone()];
                (0..ring.len()).map(move |i| (r, i, ring[i], ring[(i + 1) % ring.len()]))
            })
        };
        // Counts each cell's edges, then places them after those of the
        // cells before it.
        for (_, _, a, b) in ring_edges() {
            for cell in self.cells_over(a.min(b), a.max(b)) {
                self.cell_starts[cell + 1] += 1;
            }
        }
        for cell in 0..cell_count {
            self.cell_starts[cell + 1] += self.cell_starts[cell];
        }
        self.next.clear();
        self.next.extend_from_slice(&self.cell_starts);
        self.edges.clear();
        self.edges.resize(self.cell_starts[cell_count], (0, 0));
        for (r, i, a, b) in ring_edges() {
            for cell in self.cells_over(a.min(b), a.max(b)) {
                self.edges[self.next[cell]] = (r, i);
                self.next[cell] += 1;
            }
        }
    }

    fn trim(&mut self) {
        trim_vec(&mut self.edges, MAX_SCRATCH_GRID_EDGES);
        trim_vec(&mut self.cell_starts, MAX_SCRATCH_VERTICES);
        trim_vec(&mut self.next, MAX_SCRATCH_VERTICES);
    }

    /// The cells that the box from `min` to `max` overlaps.
    fn cells_over(&self, min: DVec2, max: DVec2) -> impl Iterator<Item = usize> + use<> {
        let last = self.cells_per_side - 1;
        let cell = |v: f64| (((v / self.cell_size).floor().max(0.0)) as usize).min(last);
        let (from, to) = (min - self.min, max - self.min);
        let (x0, y0, x1, y1) = (cell(from.x), cell(from.y), cell(to.x), cell(to.y));
        let side = self.cells_per_side;
        (y0..=y1).flat_map(move |y| (x0..=x1).map(move |x| y * side + x))
    }
}

/// The least `s` for which the segment from `a` to `b` meets the triangle
/// of `corner` and the points `s` along `u` and `v` from it, or infinity if
/// it lies outside their angle.
#[cfg_attr(mln_opt_speed, optimize(speed))]
fn cone_distance(corner: DVec2, u: DVec2, v: DVec2, a: DVec2, b: DVec2) -> f64 {
    // A point's coordinates along u and v, which the triangle bounds by
    // x ≥ 0, y ≥ 0 and x + y ≤ s.
    let det = u.perp_dot(v);
    let coordinates = |p: DVec2| {
        let d = p - corner;
        DVec2::new(d.perp_dot(v) / det, u.perp_dot(d) / det)
    };
    let (a, b) = (coordinates(a), coordinates(b));
    // The part of the segment in the angle, from t0 to t1.
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for (from, to) in [(a.x, b.x), (a.y, b.y)] {
        if from < 0.0 && to < 0.0 {
            return f64::INFINITY;
        }
        let t = from / (from - to);
        if from < 0.0 {
            t0 = t0.max(t);
        } else if to < 0.0 {
            t1 = t1.min(t);
        }
    }
    if t0 > t1 {
        return f64::INFINITY;
    }
    let at = |t: f64| a + (b - a) * t;
    at(t0).element_sum().min(at(t1).element_sum()).max(0.0)
}

/// Adds to `offsets` the offsets from a corner of the vertices of its arc
/// at a distance of one, where `towards_previous` and `towards_next` are
/// the unit vectors along its edges: a circle's arc that meets each edge
/// one unit from the corner, tangent to it, in as few steps as keep the arc
/// within [`ARC_TOLERANCE`] of the circle at a distance of `max_cut`. Adds
/// none, and returns `None`, if that arc would stay within the tolerance of
/// the corner itself.
fn add_arc_offsets(
    towards_previous: DVec2,
    towards_next: DVec2,
    max_cut: f64,
    initial_capacity: usize,
    offsets: &mut Vec<DVec2>,
) -> Option<()> {
    let cos = towards_previous.dot(towards_next);
    // The centre lies on the bisector, 1 / cos(θ/2) from the corner.
    let bisector = (towards_previous + towards_next).normalize();
    let center = bisector / f64::midpoint(1.0, cos).sqrt();
    let (from, to) = (towards_previous - center, towards_next - center);
    let sweep = from.perp_dot(to).atan2(from.dot(to));
    let radius = from.length() * max_cut;
    // The arc's middle lies radius·(1 / cos(sweep/2) - 1) from the corner.
    if radius * ((0.5 * sweep).cos().recip() - 1.0) <= ARC_TOLERANCE {
        return None;
    }
    // A chord that turns by `step` strays radius·(1 - cos(step/2)) from
    // the circle.
    let step = if ARC_TOLERANCE < radius { 2.0 * (1.0 - ARC_TOLERANCE / radius).acos() } else { std::f64::consts::PI };
    // The epsilon keeps rounding error from adding a step at a multiple of
    // the step.
    let steps = (sweep.abs() / step - 1e-6).ceil().max(1.0) as usize;
    if offsets.is_empty() {
        offsets.reserve(initial_capacity.max(steps + 1));
    }
    let rotation = DVec2::from_angle(sweep / steps as f64);
    offsets.push(towards_previous);
    let mut radial = from;
    for _ in 1..steps {
        radial = rotation.rotate(radial);
        offsets.push(center + radial);
    }
    offsets.push(towards_next);
    Some(())
}

/// Adds the ring `points`, with the `arcs` of its corners and their
/// `offsets`, to `rounded`, numbering the corners on from `corners`.
#[cfg_attr(mln_opt_speed, optimize(speed))]
fn add_ring(
    rounded: &mut RoundedPolygon,
    points: &[DVec2],
    arcs: &[Option<Arc>],
    offsets: &[DVec2],
    corners: &mut u32,
) {
    let core_start = rounded.core_indices.len();
    let outline_start = rounded.outline_indices.len();
    let mut ring = Ring {
        vertices: &mut rounded.vertices,
        core: &mut rounded.core_indices,
        core_start,
        outline: &mut rounded.outline_indices,
    };
    for (&corner, arc) in points.iter().zip(arcs) {
        let Some(arc) = arc else {
            ring.push_core(Moving::fixed(corner));
            continue;
        };
        let id = Some(*corners);
        *corners += 1;
        let reach = arc.max_cut + EDGE_MARGIN;
        let arc_offsets = &offsets[arc.offsets.clone()];
        let (first, last) = (arc_offsets[0], arc_offsets[arc_offsets.len() - 1]);
        let before = ring.push_core(Moving::along(corner, first, reach));
        // The arc's vertices follow each other.
        let arc_start = ring.vertices.len() as u32;
        for &offset in arc_offsets {
            ring.push(Moving { base: corner, offset, min_cut: 0.0, max_cut: arc.max_cut, corner: id });
        }
        let arc_vertices = arc_start..ring.vertices.len() as u32;
        ring.outline.extend(arc_vertices.clone());
        let concave_corner = (!arc.convex).then(|| {
            let vertex = ring.push(Moving::fixed(corner));
            ring.core.push(vertex);
            vertex
        });
        let after = ring.push_core(Moving::along(corner, last, reach));
        if let Some(vertex) = concave_corner {
            rounded.corners.extend(fan(vertex, arc_vertices));
        } else {
            let middle = arc_vertices.start + arc_vertices.len() as u32 / 2;
            rounded.corners.push([before, middle, after]);
            rounded.corners.extend(fan(before, arc_vertices.start..middle + 1));
            rounded.corners.extend(fan(after, middle..arc_vertices.end));
        }
    }
    rounded.core_ranges.push(core_start..rounded.core_indices.len());
    rounded.outline_ranges.push(outline_start..rounded.outline_indices.len());
}

/// A ring that [`add_ring`] is adding.
struct Ring<'a> {
    vertices: &'a mut Vec<Moving>,
    core: &'a mut Vec<u32>,
    core_start: usize,
    outline: &'a mut Vec<u32>,
}

impl Ring<'_> {
    fn push(&mut self, vertex: Moving) -> u32 {
        self.vertices.push(vertex);
        (self.vertices.len() - 1) as u32
    }

    /// Adds `point`, a point of the core that stays put, which the outline
    /// runs through too, unless the core's last point is there, and returns
    /// its vertex.
    fn push_core(&mut self, point: Moving) -> u32 {
        if let Some(&last) = self.core[self.core_start..].last()
            && (self.vertices[last as usize].at(0.0) - point.at(0.0)).length() < 1e-6
        {
            return last;
        }
        let vertex = self.push(point);
        self.core.push(vertex);
        self.outline.push(vertex);
        vertex
    }
}

/// The triangles from the vertex `from` to each step between the
/// consecutive vertices `steps` of an arc.
fn fan(from: u32, steps: Range<u32>) -> impl Iterator<Item = [u32; 3]> {
    (steps.start..steps.end.saturating_sub(1)).map(move |v| [from, v, v + 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(points: &[(i16, i16)]) -> Vec<Point<i16>> {
        points.iter().map(|&(x, y)| Point::new(x, y)).collect()
    }

    fn round(polygon: &[Vec<Point<i16>>]) -> Option<RoundedPolygon> {
        let mut scratch = RoundedScratch::default();
        round_polygon(polygon, &mut scratch).then_some(scratch.rounded)
    }

    /// Twice the signed area of `triangles` over `vertices` at `cut` tile
    /// units of distance.
    fn area_at(polygon: &RoundedPolygon, triangles: &[[u32; 3]], cut: f64) -> f64 {
        let at = |i: u32| polygon.vertices[i as usize].at(cut);
        triangles.iter().map(|t| (at(t[1]) - at(t[0])).perp_dot(at(t[2]) - at(t[0])).abs()).sum()
    }

    /// Twice the area that `polygon`'s outlines enclose at `cut` tile units
    /// of distance: its outer ring's less its holes'.
    fn outlined_area_at(polygon: &RoundedPolygon, cut: f64) -> f64 {
        let ring_area = |outline: &[u32]| {
            let at = |i: u32| polygon.vertices[i as usize].at(cut);
            let n = outline.len();
            (0..n).map(|k| at(outline[k]).perp_dot(at(outline[(k + 1) % n]))).sum::<f64>().abs()
        };
        let mut outlines = polygon.outlines();
        let outer = outlines.next().expect("an outer ring");
        ring_area(outer) - outlines.map(ring_area).sum::<f64>()
    }

    fn core_triangles(polygon: &RoundedPolygon) -> Vec<[u32; 3]> {
        let points: Vec<Point<f64>> = polygon
            .core_indices
            .iter()
            .map(|&i| {
                let p = polygon.vertices[i as usize].at_max();
                Point::new(p.x, p.y)
            })
            .collect();
        crate::layers::tessellator::Earcut::default()
            .triangulate_flat(&points, &polygon.core_ranges)
            .iter()
            .map(|t| t.map(|i| polygon.core_indices[i as usize]))
            .collect()
    }

    /// The triangles of `polygon`: its core's and its corners'.
    fn triangles(polygon: &RoundedPolygon) -> Vec<[u32; 3]> {
        let mut triangles = core_triangles(polygon);
        triangles.extend_from_slice(&polygon.corners);
        triangles
    }

    #[test]
    fn a_square_rounds_to_the_area_its_arcs_leave_at_every_distance() {
        let square = ring(&[(100, 100), (1100, 100), (1100, 1100), (100, 1100), (100, 100)]);
        let polygon = round(&[square]).expect("rounds");
        let triangles = triangles(&polygon);
        // Each corner's cut stops 3 units short of the edge's middle.
        let max_cut = 497.0;
        for cut in [0.0, 10.0, 100.0, max_cut, 2000.0] {
            let cut = f64::min(cut, max_cut);
            // A square less four corners, each the square of the cut less a
            // quarter of a circle of its radius. The arcs' chords cut a
            // little more.
            let exact = 2.0 * (1e6 - 4.0 * (cut * cut - std::f64::consts::FRAC_PI_4 * cut * cut));
            let area = area_at(&polygon, &triangles, cut);
            assert!(area <= exact + 1e-6 && area >= exact - 0.04 * cut * cut - 1e-6, "{cut}: {area} vs {exact}");
        }
    }

    #[test]
    fn an_arc_strays_from_its_circle_by_at_most_a_tile_unit() {
        for (side, single_step) in [(12, true), (20, false), (200, false), (2000, false), (8000, false)] {
            let square = ring(&[(0, 0), (side, 0), (side, side), (0, side)]);
            let polygon = round(&[square]).expect("rounds");
            // The first corner's arc, from the edge before it to the one
            // after, at its largest: a quarter circle about (cut, cut).
            let arc: Vec<&Moving> = polygon.vertices.iter().filter(|v| v.corner == Some(0)).collect();
            if single_step {
                assert_eq!(arc.len(), 2, "{side}: expected a single step");
            }
            let cut = arc[0].max_cut;
            let center = DVec2::splat(cut);
            for pair in arc.windows(2) {
                let (a, b) = (pair[0].at_max(), pair[1].at_max());
                assert!(((a - center).length() - cut).abs() < 1e-6, "{side}: {a} is off the circle");
                let stray = cut - (a.midpoint(b) - center).length();
                assert!(stray <= ARC_TOLERANCE + 1e-9, "{side}: a chord strays {stray}");
            }
            let triangles = triangles(&polygon);
            let mesh = area_at(&polygon, &triangles, cut);
            let outlined = outlined_area_at(&polygon, cut);
            assert!((mesh - outlined).abs() < 1e-6 * outlined, "{side}: {mesh} vs {outlined}");
        }
        // A sharp corner (~11°) whose arc's radius is under ARC_TOLERANCE
        // still rounds (its corner lies more than a unit from the arc) in a
        // single step.
        let spike = ring(&[(100, 100), (120, 104), (120, 100)]);
        let polygon = round(&[spike]).expect("rounds");
        let arc: Vec<&Moving> = polygon.vertices.iter().filter(|v| v.corner == Some(0)).collect();
        assert_eq!(arc.len(), 2);
        let cut = arc[0].max_cut;
        let triangles = triangles(&polygon);
        let mesh = area_at(&polygon, &triangles, cut);
        let outlined = outlined_area_at(&polygon, cut);
        assert!((mesh - outlined).abs() < 1e-6 * outlined, "spike: {mesh} vs {outlined}");
    }

    #[test]
    fn a_corner_rounds_only_as_far_as_the_rest_of_the_polygon_allows() {
        let square = ring(&[(100, 100), (1100, 100), (1100, 1100), (100, 1100)]);
        // A hole 20 units in from the square's first corner, and a slot
        // down from the top that ends 30 units above its second.
        let hole = ring(&[(120, 120), (120, 150), (150, 150), (150, 120)]);
        let slotted = ring(&[
            (100, 100),
            (1100, 100),
            (1100, 1100),
            (1080, 1100),
            (1080, 130),
            (1060, 130),
            (1060, 1100),
            (100, 1100),
        ]);
        // Enough edges to exercise the grid index alongside a hole near a corner.
        let many_holes: Vec<Vec<Point<i16>>> = std::iter::once(square.clone())
            .chain((0..6).map(|k| {
                let x = 120 + k * 140;
                ring(&[(x, 120), (x, 150), (x + 30, 150), (x + 30, 120)])
            }))
            .collect();
        let cases = [
            ("hole", vec![square, hole], 1e6 - 900.0),
            ("slot", vec![slotted], 1e6 - 20.0 * 970.0),
            ("many holes", many_holes, 1e6 - 6.0 * 900.0),
        ];
        for (name, polygon, area) in cases {
            let rounded = round(&polygon).expect("rounds");
            let triangles = triangles(&rounded);
            // With no distance the mesh covers the polygon once, and at any
            // distance it covers what its outlines enclose once: its
            // triangles don't overlap.
            assert!((area_at(&rounded, &triangles, 0.0) - 2.0 * area).abs() < 1e-6, "{name}");
            for cut in [10.0, 30.0, 1000.0] {
                let mesh = area_at(&rounded, &triangles, cut);
                let outlined = outlined_area_at(&rounded, cut);
                assert!((mesh - outlined).abs() < 1e-6 * outlined, "{name} at {cut}: {mesh} vs {outlined}");
            }
        }
    }

    #[test]
    fn with_no_distance_the_vertices_draw_the_polygon_as_it_is() {
        // Edges that no whole tile unit between their ends lies on.
        let triangle = ring(&[(100, 100), (1100, 403), (100, 1207)]);
        let rounded = round(std::slice::from_ref(&triangle)).expect("rounds");
        // Where the shaders put each vertex with no distance.
        let drawn: Vec<Moving> = rounded
            .vertices
            .iter()
            .map(|v| {
                let (pos, arc) = v.vertex();
                let [x, y, max, min] = arc.a1.map(f64::from);
                let offset = DVec2::new(x, y) / ARC_OFFSET_SCALE;
                Moving::fixed(DVec2::new(f64::from(pos.a1[0]), f64::from(pos.a1[1])) + offset * 0.0_f64.clamp(min, max))
            })
            .collect();
        let drawn = RoundedPolygon { vertices: drawn, ..RoundedPolygon::default() };
        let mut points = Vec::new();
        push_distinct_points(&triangle, &mut points);
        let area = (0..3).map(|i| points[(i + 2) % 3].perp_dot(points[i])).sum::<f64>().abs();
        let mesh = area_at(&drawn, &triangles(&rounded), 0.0);
        assert!((mesh - area).abs() < 1.0, "{mesh} vs {area}");
        // Each point of the outline lies on the polygon's edges.
        for &i in rounded.outlines().next().expect("an outline") {
            let p = drawn.vertices[i as usize].base;
            let off_edges = (0..3)
                .map(|k| {
                    let (a, b) = (points[k], points[(k + 1) % 3]);
                    (p - a).perp_dot(b - a).abs() / (b - a).length()
                })
                .fold(f64::INFINITY, f64::min);
            assert!(off_edges < 0.05, "{p} is {off_edges} off the edges");
        }
    }

    #[test]
    fn a_concave_corner_adds_the_area_its_arc_leaves() {
        // An L, whose corner at (500, 500) turns into the polygon.
        let l = ring(&[(100, 100), (1000, 100), (1000, 500), (500, 500), (500, 1000), (100, 1000)]);
        let polygon = round(&[l]).expect("rounds");
        let fans_of_concave: Vec<[u32; 3]> = polygon
            .corners
            .iter()
            .copied()
            .filter(|t| polygon.vertices[t[0] as usize].base == DVec2::new(500.0, 500.0))
            .collect();
        // The concave corner's fan spans its arc from the corner, and so
        // grows with the distance from nothing.
        assert_eq!(area_at(&polygon, &fans_of_concave, 0.0), 0.0);
        assert!(area_at(&polygon, &fans_of_concave, 100.0) > 0.0);
    }

    #[test]
    fn corners_stay_sharp_on_clip_lines_and_short_edges() {
        let cases = [
            ("inside the tile", ring(&[(100, 100), (1000, 100), (1000, 1000), (100, 1000)]), 4),
            // The edge at x = -64 is where the tile's buffer clipped it.
            ("clipped in the buffer", ring(&[(-64, 100), (1000, 100), (1000, 1000), (-64, 1000)]), 2),
            // The edges at x = 0 and y = 0 lie on the tile's border, inside
            // its buffer.
            ("on the border", ring(&[(0, 0), (1000, 0), (1000, 1000), (0, 1000)]), 4),
            ("too short", ring(&[(100, 100), (105, 100), (105, 105), (100, 105)]), 0),
            // Each corner could round 2 units along its edges, which strays
            // under a unit from it.
            ("within a unit of its arc", ring(&[(100, 100), (108, 100), (108, 108), (100, 108)]), 0),
            // The ring runs on almost straight at (500, 101).
            ("nearly straight", ring(&[(100, 100), (500, 101), (1000, 100), (1000, 1000), (100, 1000)]), 4),
        ];
        for (name, points, rounded_corners) in cases {
            let rounded = round(&[points]);
            let corners: mln_style::hash::HashSet<u32> =
                rounded.iter().flat_map(|p| p.vertices.iter().filter_map(|v| v.corner)).collect();
            assert_eq!(corners.len(), rounded_corners, "{name}");
        }
    }
}
