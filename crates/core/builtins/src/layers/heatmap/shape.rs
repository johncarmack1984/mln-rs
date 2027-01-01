//! A line integrates the Gaussian between its endpoints. Splitting
//! a segment at a vertex or tile boundary preserves the integral.
//!
//! A Gaussian convolved with a polygon is its solid fill minus a boundary
//! integral. In polar coordinates about the fragment, the Gaussian mass
//! beyond radius r per radian is exp(-r²/2) / (2π), in units of sigma.
//! Each directed edge subtracts that tail on the inside and adds it on the
//! outside. Oppositely directed edges of adjacent tile pieces cancel.
//!
//! Over terrain, a polygon is a mesh of triangles that stand on the ground,
//! and its heat is the sum of theirs. Where two triangles that share an
//! edge lie on either side of it on the screen, their strips of the edge
//! cancel. Where a ridge folds the mesh onto itself on the screen, the two
//! lie on one side, and their strips add up. So an edge that two triangles
//! share has one strip, which knows both third vertices and draws, for
//! both triangles, only where they fold.
//!
//! Adding many short edges to a fill loses their tails at half precision.
//! Keep points in red, multiples of 1/256 in green (exact through 8), and
//! the signed remainder in blue. On unsigned targets red and green store
//! positive and negative mass in units of the layer's density range. Blue
//! and alpha store the rounding residuals at 32 times that scale so short
//! edges can contribute less than a byte step.

use std::f64::consts::TAU;

use half::f16;
use mln_engine::draw::rows::FeatureRowVertex;
use mln_engine::draw::{DrawRange, IndexBuffer, Resources, VertexAttribute, VertexBuffer};
use mln_engine::layer::{GeometryVec, Upload};
use mln_engine::tile::geometry_tile_data::limit_holes;
use mln_gfx::gfx_types::AttributeDataType;
use mln_style::constants::EXTENT;
use mln_style::feature::{GeometryCollection, GeometryCoordinate, GeometryCoordinates, classify_rings, signed_area};

use crate::layers::clip_lines::clip_to_box;
use crate::layers::subdivision::{subdivide_polygon_grid, subdivide_vertex_line};
use crate::layers::tessellator::Tessellator;

/// The four meshes share a program. Each instance supplies one triangle
/// or segment and the row of its feature, regardless of strip size.
#[derive(Clone, Copy, mln_wire::Wire)]
pub(crate) enum Shape {
    Fill,
    Boundary,
    /// Shared interior edges of a terrain mesh, drawn only on standing
    /// projections where adjacent triangles fold onto the same side.
    Fold,
    Line,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct ShapeInstance {
    a: [i16; 2],
    b: [i16; 2],
    c: [i16; 2],
}

mln_engine::vertex_attributes!(ShapeInstance {
    a => "start_pos": Short2,
    b => "end_pos": Short2,
    c => "third_pos": Short2,
});

impl ShapeInstance {
    fn new([a, b, c]: [GeometryCoordinate; 3]) -> Self {
        Self { a: [a.x, a.y], b: [b.x, b.y], c: [c.x, c.y] }
    }
}

/// The third vertex of the triangle across a strip's edge, from the start
/// to the end. A strip whose edge only one triangle has repeats its own
/// third vertex.
#[repr(transparent)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Neighbor {
    pos: [i16; 2],
}

mln_engine::vertex_attributes!(Neighbor { pos => "neighbor_pos": Short2 });

/// An instance's neighbor position where it has none: its third vertex.
pub(crate) const OWN_THIRD: VertexAttribute = VertexAttribute {
    name: "neighbor_pos",
    format: AttributeDataType::Short2,
    offset: std::mem::offset_of!(ShapeInstance, c) as u32,
};

#[derive(Clone, mln_wire::Wire)]
pub(crate) struct ShapeBucket {
    pub(crate) shape: Shape,
    pub(crate) instances: GeometryVec<ShapeInstance>,
    /// One for each instance, or none where no instance has a neighbor.
    pub(crate) neighbors: GeometryVec<Neighbor>,
    pub(crate) features: GeometryVec<FeatureRowVertex>,
    /// Exclusive end instance index for each paint row of lines or fill triangles.
    pub(super) row_ends: Vec<u32>,
    /// Each instance's start, end and third position, plus its neighbor when
    /// `has_neighbors()`, kept before the instances move so terrain heights
    /// and fallback masks can read them.
    #[wire(skip)]
    pub(crate) positions: Vec<[i16; 2]>,
}

impl ShapeBucket {
    pub(crate) fn new(shape: Shape) -> Self {
        Self {
            shape,
            features: GeometryVec::default(),
            row_ends: Vec::new(),
            instances: GeometryVec::default(),
            neighbors: GeometryVec::default(),
            positions: Vec::new(),
        }
    }

    /// Whether each instance has a neighbor position of its own.
    pub(crate) fn has_neighbors(&self) -> bool {
        !self.neighbors.is_empty() && self.neighbors.len() == self.instances.len()
    }

    pub(crate) fn upload(&mut self, up: &mut Upload<'_>) {
        if up.caps().is_some() && !self.instances.is_moved() {
            if self.has_neighbors() {
                self.positions = self
                    .instances
                    .data()
                    .iter()
                    .zip(self.neighbors.data().iter())
                    .flat_map(|(v, n)| [v.a, v.b, v.c, n.pos])
                    .collect();
            } else {
                self.positions = self.instances.data().iter().flat_map(|v| [v.a, v.b, v.c]).collect();
            }
        }
        up.vec(&mut self.instances);
        if !self.neighbors.is_empty() {
            up.vec(&mut self.neighbors);
        }
        if !self.features.is_empty() {
            up.vec(&mut self.features);
        }
    }

    pub(crate) fn add_lines(
        &mut self,
        geometry: &GeometryCollection,
        close: bool,
        granularity: u32,
        clip: bool,
        include_bottom: bool,
    ) {
        for line in geometry.iter() {
            // Close the original ring before clipping. Closing a clipped
            // ring would draw a hot line down every tile boundary.
            let subdivided;
            let line = if granularity >= 2 || (close && line.first() != line.last()) {
                subdivided = subdivide_vertex_line(line, granularity, close);
                &subdivided
            } else {
                line
            };
            for pair in line.windows(2) {
                let segment = [pair[0], pair[1]];
                let [a, b] = if clip {
                    let Some(clipped) = clip_to_box(segment, 0, 0, EXTENT as i16, EXTENT as i16, include_bottom) else {
                        continue;
                    };
                    clipped
                } else {
                    segment
                };
                self.segment([a, b]);
            }
        }
    }

    pub(crate) fn add_polygons(
        &mut self,
        edges: &mut Self,
        mut folds: Option<&mut Self>,
        geometry: &GeometryCollection,
        granularity: u32,
        clip: bool,
    ) {
        Tessellator::with_shared(|t| {
            for polygon in classify_rings(geometry) {
                if clip
                    && polygon
                        .iter()
                        .flatten()
                        .any(|p| !(0..=TILE_MAX).contains(&p.x) || !(0..=TILE_MAX).contains(&p.y))
                {
                    for part in clip_polygon_to_tile(polygon, t) {
                        self.polygon(edges, folds.as_deref_mut(), part, granularity, t);
                    }
                } else {
                    self.polygon(edges, folds.as_deref_mut(), polygon, granularity, t);
                }
            }
        });
    }

    pub(super) fn triangle(&mut self, edges: &mut Self, points: [GeometryCoordinate; 3]) {
        if let Some([a, b, c]) = self.fill_triangle(points) {
            edges.instances.get_mut().extend([[a, b, c], [b, c, a], [c, a, b]].map(ShapeInstance::new));
        }
    }

    /// Fills the triangle, unless it has no area, and returns its points
    /// clockwise with y down (positive `signed_area`), which is back-facing in
    /// clip space.
    fn fill_triangle(&mut self, mut points: [GeometryCoordinate; 3]) -> Option<[GeometryCoordinate; 3]> {
        let winding = signed_area(&points);
        if winding == 0.0 {
            return None;
        }
        if winding < 0.0 {
            points.swap(0, 1);
        }
        self.instances.get_mut().push(ShapeInstance::new(points));
        Some(points)
    }

    /// Adds a strip for each edge of `triangles`, counterclockwise triangles
    /// of a mesh: shared opposite-direction edges go into `folds` with the
    /// adjacent triangle's third vertex as neighbor, and outer edges go into
    /// `self`.
    fn mesh_edges(&mut self, folds: &mut Self, triangles: &[[GeometryCoordinate; 3]]) {
        let key = |p: GeometryCoordinate| (p.x, p.y);
        let mut sides: Vec<_> = triangles.iter().flat_map(|&[a, b, c]| [[a, b, c], [b, c, a], [c, a, b]]).collect();
        sides.sort_unstable_by_key(|&[a, b, _]| (key(a).min(key(b)), key(a).max(key(b))));
        let outer = self.instances.get_mut();
        let (fold_instances, fold_neighbors) = (folds.instances.get_mut(), folds.neighbors.get_mut());
        let mut rest = sides.as_slice();
        while let [first, ..] = rest {
            let same = |side: &&[GeometryCoordinate; 3]| {
                (side[0] == first[0] && side[1] == first[1]) || (side[0] == first[1] && side[1] == first[0])
            };
            let count = rest.iter().take_while(same).count();
            let (group, tail) = rest.split_at(count);
            rest = tail;
            if let [[a, b, c], [b2, a2, d]] = *group
                && a == a2
                && b == b2
            {
                fold_instances.push(ShapeInstance::new([a, b, c]));
                fold_neighbors.push(Neighbor { pos: [d.x, d.y] });
                continue;
            }
            for &side in group {
                outer.push(ShapeInstance::new(side));
            }
        }
    }

    pub(super) fn segment(&mut self, [a, b]: [GeometryCoordinate; 2]) {
        if a != b {
            self.instances.get_mut().push(ShapeInstance::new([a, b, b]));
        }
    }

    fn polygon(
        &mut self,
        edges: &mut Self,
        folds: Option<&mut Self>,
        mut polygon: GeometryCollection,
        granularity: u32,
        t: &mut Tessellator,
    ) {
        let Some(outer) = polygon.first() else { return };
        let area = signed_area(outer);
        if area == 0.0 {
            return;
        }
        limit_holes(&mut polygon, 500);
        if let Some(folds) = folds {
            // A ridge can fold the projected surface back onto itself.
            // The triangles then overlap and both add heat. The edges
            // they share keep strips in `folds`, which smooth the fold.
            let mesh = subdivide_polygon_grid(&polygon, granularity, false, t);
            let triangles: Vec<_> = mesh
                .triangles
                .iter()
                .filter_map(|triangle| self.fill_triangle(triangle.map(|i| mesh.vertices[i as usize])))
                .collect();
            edges.mesh_edges(folds, &triangles);
            return;
        }
        let mut boundary = |a, b| {
            if a != b {
                let (a, b) = if area > 0.0 { (a, b) } else { (b, a) };
                edges.instances.get_mut().push(ShapeInstance::new([a, b, b]));
            }
        };
        let mut fill = |points: &[GeometryCoordinate], triangles: &[[u32; 3]]| {
            self.instances.get_mut().reserve(triangles.len());
            for tri in triangles {
                self.fill_triangle(tri.map(|i| points[i as usize]));
            }
        };
        if granularity >= 2 {
            let mesh = subdivide_polygon_grid(&polygon, granularity, true, t);
            fill(&mesh.vertices, &mesh.triangles);
            for [i, j] in mesh.lines {
                boundary(mesh.vertices[i as usize], mesh.vertices[j as usize]);
            }
        } else {
            let points: Vec<_> = polygon.iter().flatten().copied().collect();
            fill(&points, t.triangulate(&polygon));
            for ring in polygon.iter() {
                for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                    boundary(a, b);
                }
            }
        }
    }
}

const TILE_MAX: i16 = EXTENT as i16;
const TILE_MAX_F64: f64 = EXTENT as f64;

fn ring_overlaps_tile(ring: &[GeometryCoordinate]) -> bool {
    let (mut min_x, mut max_x) = (i16::MAX, i16::MIN);
    let (mut min_y, mut max_y) = (i16::MAX, i16::MIN);
    for p in ring {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    max_x > 0 && min_x < TILE_MAX && max_y > 0 && min_y < TILE_MAX
}

/// Clips a convex polygon (at most 7 vertices) against one axis-aligned
/// half-plane (`p[axis] >= bound` if `keep_ge`, else `<= bound`). Intersections
/// canonicalize endpoint order so shared edges between adjacent triangles
/// produce bit-identical vertices.
fn clip_plane(src: &[[f64; 2]], out: &mut [[f64; 2]; 8], axis: usize, bound: f64, keep_ge: bool) -> usize {
    let Some(&last) = src.last() else { return 0 };
    let inside = |p: [f64; 2]| if keep_ge { p[axis] >= bound } else { p[axis] <= bound };
    let intersect = |p0: [f64; 2], p1: [f64; 2]| {
        let (a, b) = if p0 <= p1 { (p0, p1) } else { (p1, p0) };
        let t = (bound - a[axis]) / (b[axis] - a[axis]);
        let other = 1 - axis;
        let mut p = [0.0; 2];
        p[axis] = bound;
        p[other] = a[other] + (b[other] - a[other]) * t;
        p
    };
    let mut len = 0;
    let mut prev = last;
    let mut prev_in = inside(prev);
    for &curr in src {
        let curr_in = inside(curr);
        if curr_in {
            if !prev_in && len < out.len() {
                out[len] = intersect(prev, curr);
                len += 1;
            }
            if len < out.len() {
                out[len] = curr;
                len += 1;
            }
        } else if prev_in && len < out.len() {
            out[len] = intersect(prev, curr);
            len += 1;
        }
        prev = curr;
        prev_in = curr_in;
    }
    len
}

/// Packs a clipped tile point (`0..=EXTENT` on each axis) into 28 bits.
fn pack_tile_point(p: GeometryCoordinate) -> u32 {
    ((p.x as u32) << 14) | (p.y as u32)
}

fn unpack_tile_point(packed: u32) -> GeometryCoordinate {
    GeometryCoordinate::new((packed >> 14) as i16, (packed & 0x3FFF) as i16)
}

fn push_undirected_edge(edges: &mut Vec<u64>, a: GeometryCoordinate, b: GeometryCoordinate) {
    let (pa, pb) = (pack_tile_point(a), pack_tile_point(b));
    let (lo, hi, bwd) = if pa < pb { (pa, pb, 0u64) } else { (pb, pa, 1u64) };
    edges.push((u64::from(lo) << 29) | (u64::from(hi) << 1) | bwd);
}

/// Clips a triangle to `[0, EXTENT] × [0, EXTENT]` and appends the packed
/// half-edges of its non-empty clockwise pieces to `edges`.
fn clip_triangle_edges(mut tri: [GeometryCoordinate; 3], edges: &mut Vec<u64>) {
    if tri.iter().all(|p| p.x <= 0)
        || tri.iter().all(|p| p.x >= TILE_MAX)
        || tri.iter().all(|p| p.y <= 0)
        || tri.iter().all(|p| p.y >= TILE_MAX)
    {
        return;
    }
    if tri.iter().all(|p| (0..=TILE_MAX).contains(&p.x) && (0..=TILE_MAX).contains(&p.y)) {
        let area = signed_area(&tri);
        if area != 0.0 {
            if area < 0.0 {
                tri.swap(0, 1);
            }
            push_undirected_edge(edges, tri[0], tri[1]);
            push_undirected_edge(edges, tri[1], tri[2]);
            push_undirected_edge(edges, tri[2], tri[0]);
        }
        return;
    }
    let mut buf_a = [[0.0f64; 2]; 8];
    let mut buf_b = [[0.0f64; 2]; 8];
    for (dst, p) in buf_a.iter_mut().zip(tri) {
        *dst = [f64::from(p.x), f64::from(p.y)];
    }
    let n = clip_plane(&buf_a[..3], &mut buf_b, 0, 0.0, true);
    let n = clip_plane(&buf_b[..n], &mut buf_a, 0, TILE_MAX_F64, false);
    let n = clip_plane(&buf_a[..n], &mut buf_b, 1, 0.0, true);
    let n = clip_plane(&buf_b[..n], &mut buf_a, 1, TILE_MAX_F64, false);
    if n < 3 {
        return;
    }
    let mut pts = [GeometryCoordinate::new(0, 0); 8];
    let mut count = 0;
    for &[x, y] in &buf_a[..n] {
        let p = GeometryCoordinate::new(
            (x.round() as i32).clamp(0, EXTENT) as i16,
            (y.round() as i32).clamp(0, EXTENT) as i16,
        );
        if count == 0 || pts[count - 1] != p {
            pts[count] = p;
            count += 1;
        }
    }
    while count > 1 && pts[count - 1] == pts[0] {
        count -= 1;
    }
    if count < 3 {
        return;
    }
    for i in 1..count - 1 {
        let mut piece = [pts[0], pts[i], pts[i + 1]];
        let area = signed_area(&piece);
        if area == 0.0 {
            continue;
        }
        if area < 0.0 {
            piece.swap(0, 1);
        }
        push_undirected_edge(edges, piece[0], piece[1]);
        push_undirected_edge(edges, piece[1], piece[2]);
        push_undirected_edge(edges, piece[2], piece[0]);
    }
}

/// Clips a polygon (outer ring and holes) to `[0, EXTENT] × [0, EXTENT]` by
/// triangulating, clipping each triangle to the tile box, cancelling shared
/// interior edges, tracing simplified boundary rings, and pairing holes with
/// their enclosing outer rings.
fn clip_polygon_to_tile(mut polygon: GeometryCollection, t: &mut Tessellator) -> Vec<GeometryCollection> {
    const USED: u64 = 1 << 63;
    const PT_MASK: u64 = (1 << 28) - 1;

    let Some(outer) = polygon.first() else { return Vec::new() };
    if signed_area(outer) == 0.0 || !ring_overlaps_tile(outer) {
        return Vec::new();
    }
    if polygon.len() > 1 {
        let mut idx = 1;
        while idx < polygon.len() {
            if ring_overlaps_tile(&polygon[idx]) {
                idx += 1;
            } else {
                polygon.swap_remove(idx);
            }
        }
    }
    limit_holes(&mut polygon, 500);
    let points: Vec<_> = polygon.iter().flatten().copied().collect();
    let raw_triangles = t.triangulate(&polygon);
    let mut edges: Vec<u64> = Vec::with_capacity(raw_triangles.len() * 3);
    for tri in raw_triangles {
        clip_triangle_edges(tri.map(|i| points[i as usize]), &mut edges);
    }
    if edges.is_empty() {
        return Vec::new();
    }

    // Cancel opposite half-edges and compact net boundary edges in place as
    // `(start << 28) | end`.
    edges.sort_unstable();
    let mut write = 0usize;
    let mut read = 0usize;
    while read < edges.len() {
        let key = edges[read] >> 1;
        let (mut fwd, mut bwd) = (0usize, 0usize);
        while read < edges.len() && (edges[read] >> 1) == key {
            if edges[read] & 1 == 0 {
                fwd += 1;
            } else {
                bwd += 1;
            }
            read += 1;
        }
        let lo = key >> 28;
        let hi = key & PT_MASK;
        for _ in 0..fwd.saturating_sub(bwd) {
            edges[write] = (lo << 28) | hi;
            write += 1;
        }
        for _ in 0..bwd.saturating_sub(fwd) {
            edges[write] = (hi << 28) | lo;
            write += 1;
        }
    }
    edges.truncate(write);
    if edges.is_empty() {
        return Vec::new();
    }

    // Sort directed boundary edges by start vertex and trace closed rings.
    edges.sort_unstable();
    let mut outers: Vec<(f64, GeometryCollection)> = Vec::new();
    let mut holes: Vec<GeometryCoordinates> = Vec::new();

    for start_idx in 0..edges.len() {
        if edges[start_idx] & USED != 0 {
            continue;
        }
        let e = edges[start_idx];
        edges[start_idx] = e | USED;
        let start = (e >> 28) as u32;
        let mut curr = (e & PT_MASK) as u32;
        let mut prev = start;
        let mut ring: GeometryCoordinates = vec![unpack_tile_point(start)];
        while curr != start {
            ring.push(unpack_tile_point(curr));
            let range_start = edges.partition_point(|&x| ((x & !USED) >> 28) < u64::from(curr));
            let mut range_end = range_start;
            while range_end < edges.len() && ((edges[range_end] & !USED) >> 28) == u64::from(curr) {
                range_end += 1;
            }
            let Some(next_idx) = pick_rightmost_edge(&edges, range_start..range_end, prev, curr) else {
                break;
            };
            let next_e = edges[next_idx];
            edges[next_idx] = next_e | USED;
            prev = curr;
            curr = (next_e & PT_MASK) as u32;
        }
        simplify_closed_ring(&mut ring);
        if ring.len() < 3 {
            continue;
        }
        let area = signed_area(&ring);
        if area == 0.0 {
            continue;
        }
        ring.push(ring[0]);
        if area > 0.0 {
            outers.push((area, GeometryCollection::from(vec![ring])));
        } else {
            holes.push(ring);
        }
    }

    if outers.is_empty() {
        return Vec::new();
    }
    if outers.len() == 1 {
        for hole in holes {
            outers[0].1.push(hole);
        }
    } else if !holes.is_empty() {
        // Assign each hole to the smallest-area outer ring that contains it.
        for hole in holes {
            let probe = hole[0];
            let owner = outers
                .iter()
                .enumerate()
                .filter(|(_, (_, poly))| point_in_ring(probe, &poly[0]))
                .min_by(|(_, (a, _)), (_, (b, _))| a.total_cmp(b))
                .map(|(idx, _)| idx);
            if let Some(idx) = owner {
                outers[idx].1.push(hole);
            }
        }
    }
    outers.into_iter().map(|(_, poly)| poly).collect()
}

/// Picks the unused outgoing edge from `curr` with the sharpest right turn
/// relative to `prev -> curr` (smallest CCW angle from `curr -> prev` in
/// y-down coordinates), keeping the filled interior immediately to the right.
fn pick_rightmost_edge(edges: &[u64], range: std::ops::Range<usize>, prev: u32, curr: u32) -> Option<usize> {
    const USED: u64 = 1 << 63;
    const PT_MASK: u64 = (1 << 28) - 1;

    let mut first = None;
    let mut count = 0usize;
    for idx in range.clone() {
        if edges[idx] & USED == 0 {
            first = Some(idx);
            count += 1;
        }
    }
    if count <= 1 {
        return first;
    }
    let prev = unpack_tile_point(prev);
    let curr = unpack_tile_point(curr);
    let back_x = f64::from(prev.x) - f64::from(curr.x);
    let back_y = f64::from(prev.y) - f64::from(curr.y);
    let mut best_idx = None;
    let mut best_angle = f64::INFINITY;
    for idx in range {
        let e = edges[idx];
        if e & USED != 0 {
            continue;
        }
        let next = unpack_tile_point((e & PT_MASK) as u32);
        let out_x = f64::from(next.x) - f64::from(curr.x);
        let out_y = f64::from(next.y) - f64::from(curr.y);
        let cross = back_x * out_y - back_y * out_x;
        let dot = back_x * out_x + back_y * out_y;
        let mut angle = (-cross).atan2(dot);
        if angle <= 0.0 {
            angle += TAU;
        }
        if angle < best_angle {
            best_angle = angle;
            best_idx = Some(idx);
        }
    }
    best_idx
}

/// Drops consecutive collinear vertices from an open cycle of ring vertices.
fn simplify_closed_ring(ring: &mut GeometryCoordinates) {
    let is_collinear = |a: GeometryCoordinate, b: GeometryCoordinate, c: GeometryCoordinate| {
        let abx = i64::from(b.x) - i64::from(a.x);
        let aby = i64::from(b.y) - i64::from(a.y);
        let bcx = i64::from(c.x) - i64::from(b.x);
        let bcy = i64::from(c.y) - i64::from(b.y);
        abx * bcy - aby * bcx == 0 && abx * bcx + aby * bcy >= 0
    };
    let mut write = 0usize;
    for read in 0..ring.len() {
        let p = ring[read];
        while write >= 2 && is_collinear(ring[write - 2], ring[write - 1], p) {
            write -= 1;
        }
        if write == 0 || ring[write - 1] != p {
            ring[write] = p;
            write += 1;
        }
    }
    ring.truncate(write);
    loop {
        let n = ring.len();
        if n < 3 {
            break;
        }
        if is_collinear(ring[n - 2], ring[n - 1], ring[0]) {
            ring.pop();
        } else if is_collinear(ring[n - 1], ring[0], ring[1]) {
            ring.remove(0);
        } else {
            break;
        }
    }
}

fn point_in_ring(p: GeometryCoordinate, ring: &[GeometryCoordinate]) -> bool {
    let (px, py) = (f64::from(p.x), f64::from(p.y));
    let mut inside = false;
    for pair in ring.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let (ax, ay) = (f64::from(a.x), f64::from(a.y));
        let (bx, by) = (f64::from(b.x), f64::from(b.y));
        if ((ay > py) != (by > py)) && (px < (bx - ax) * (py - ay) / (by - ay) + ax) {
            inside = !inside;
        }
    }
    inside
}

#[repr(transparent)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Corner {
    corner: [i16; 2],
}
mln_engine::vertex_attributes!(Corner { corner => "corner": Short2 });

/// X selects the start (−), end (+) or third vertex (0). A fill has
/// Y = 0. Boundary strips use ±1 at the edge and ±2 at the strip's reach,
/// at most four sigma, which the vertex shader shortens where the edge's
/// tail stays below 1/16 of a color ramp step, and narrows at the
/// ends to the circle of that reach around each endpoint. They share the
/// fill's endpoints so the rasterizer chooses the side even when the
/// sample is exactly on an edge.
#[rustfmt::skip]
const POLYGON: [[i16;2];15] = [
    [-1,0], [1,0], [0,0],
    [-2,-1], [-1,-1], [1,-1], [2,-1], [-2,-2], [2,-2],
    [-2, 1], [-1, 1], [1, 1], [2, 1], [-2, 2], [2, 2],
];
#[rustfmt::skip]
const POLYGON_INDEXES: [u16;27] = [
    0, 1, 2,
    3, 4, 7,  4, 5, 7,   5, 8, 7,   5, 6, 8,
    9,10,13, 10,11,13,  11,14,13,  11,12,14,
];

/// The line grid steps by half the strip's reach (Y = 3..7) across the
/// strip and past each endpoint. The source line is already subdivided lengthwise.
/// Small kernels use only the four outer corners.
const LINE_COLUMNS: [i16; 6] = [-3, -2, -1, 1, 2, 3];
const LINE_ROWS: [i16; 5] = [3, 4, 5, 6, 7];

pub(crate) struct ShapeTemplate {
    pub(crate) vertices: VertexBuffer,
    pub(crate) indexes: IndexBuffer,
}

impl ShapeTemplate {
    pub(crate) const VERTEX_COUNT: usize = POLYGON.len() + LINE_COLUMNS.len() * LINE_ROWS.len();

    pub(crate) fn new(res: &mut Resources<'_>) -> Self {
        let mut vertices: Vec<_> = POLYGON.map(|corner| Corner { corner }).into();
        for y in LINE_ROWS {
            vertices.extend(LINE_COLUMNS.map(|x| Corner { corner: [x, y] }));
        }
        let mut indexes = POLYGON_INDEXES.to_vec();
        let cols = LINE_COLUMNS.len() as u16;
        let rows = LINE_ROWS.len() as u16;
        let mut quad = |x, y, width, height| {
            let a = POLYGON.len() as u16 + y * cols + x;
            let b = a + height * cols;
            indexes.extend([a, a + width, b + width, a, b + width, b]);
        };
        quad(0, 0, cols - 1, rows - 1);
        for y in 0..rows - 1 {
            for x in 0..cols - 1 {
                quad(x, y, 1, 1);
            }
        }
        Self { vertices: res.vertices(&vertices), indexes: res.indexes(&indexes) }
    }

    pub(crate) fn ranges(bucket: &ShapeBucket) -> Vec<DrawRange> {
        let range = |first_index, index_count| DrawRange {
            first_index,
            index_count,
            base_vertex: 0,
            first_instance: 0,
            instance_count: bucket.instances.len() as u32,
        };
        match bucket.shape {
            Shape::Fill => vec![range(0, 3)],
            Shape::Boundary | Shape::Fold => vec![range(3, 24)],
            Shape::Line => {
                let first = POLYGON_INDEXES.len() as u32;
                let cells = (LINE_COLUMNS.len() - 1) * (LINE_ROWS.len() - 1);
                vec![range(first, 6), range(first + 6, 6 * cells as u32)]
            }
        }
    }
}

pub(crate) const INTEGRAL_TABLE_SIDE: u32 = 33;

/// Owen's T for an endpoint at tangential distance t and perpendicular
/// distance h. Columns sample u = t / (h + t), so the shader needs no atan.
/// Rows cover h in [0, 4] standard deviations. T is in [0, 1/4].
///
/// Stored as half floats (`R16Float`) so GPUs filter it in floating point
/// rather than quantizing 8-bit channels independently. The table is 33
/// texels on a side, which the shaders' lookups assume.
pub(crate) fn integral_table() -> Vec<f16> {
    const SIDE: usize = INTEGRAL_TABLE_SIDE as usize;
    const SUBSTEPS: usize = 8;
    const STEP: f64 = 1.0 / (SIDE - 1) as f64;
    let mut table = vec![f16::ZERO; SIDE * SIDE];
    let angles: [f64; SIDE] = std::array::from_fn(|i| {
        let u = i as f64 * STEP;
        u.atan2(1.0 - u)
    });
    let intervals: [[(f64, f64); SUBSTEPS]; SIDE - 1] = std::array::from_fn(|i| {
        let (start, end) = (angles[i], angles[i + 1]);
        let width = (end - start) / SUBSTEPS as f64;
        std::array::from_fn(|k| {
            let scale = (start + (k as f64 + 0.5) * width).cos().recip();
            (width / TAU, -0.5 * scale * scale)
        })
    });
    for (row, cells) in table.as_chunks_mut::<SIDE>().0.iter_mut().enumerate() {
        let h = 4.0 * row as f64 * STEP;
        let mut mass = 0.0;
        cells[0] = f16::ZERO;
        for (cell, subintervals) in cells[1..].iter_mut().zip(&intervals) {
            for &(width, exponent) in subintervals {
                mass += (h * h * exponent).exp() * width;
            }
            *cell = f16::from_f64(mass);
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::test_support::collection;

    #[test]
    fn clip_polygon_to_tile_simplifies_tile_border_and_opens_crossing_holes() {
        let mut t = Tessellator::default();

        // A rectangle crossing the right tile border simplifies to a 4-vertex
        // closed rectangle without extra diagonal-crossing vertices on x = EXTENT.
        let rect = collection(&[&[(4000, 1000), (9000, 1000), (9000, 7000), (4000, 7000), (4000, 1000)]]);
        let parts = clip_polygon_to_tile(rect, &mut t);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].len(), 1);
        assert_eq!(parts[0][0].len(), 5);
        assert_eq!(signed_area(&parts[0][0]), 2.0 * (8192.0 - 4000.0) * 6000.0);

        // A hole crossing the left tile border merges into the outer ring.
        let with_crossing_hole = collection(&[
            &[(-100, -100), (9000, -100), (9000, 9000), (-100, 9000), (-100, -100)],
            &[(-50, 2000), (-50, 6000), (3000, 6000), (3000, 2000), (-50, 2000)],
        ]);
        let parts = clip_polygon_to_tile(with_crossing_hole, &mut t);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].len(), 1, "crossing hole becomes part of outer boundary");
        assert_eq!(signed_area(&parts[0][0]), 2.0 * (8192.0 * 8192.0 - 3000.0 * 4000.0));
    }

    #[test]
    fn clip_polygon_to_tile_splits_concave_polygon_and_pairs_holes() {
        let mut t = Tessellator::default();

        // U-shape extending above y = 0 splits into two pieces; the hole inside
        // the right arm stays paired with the right arm.
        let u_with_hole = collection(&[
            &[
                (1000, -500),
                (7000, -500),
                (7000, 4000),
                (5000, 4000),
                (5000, -100),
                (3000, -100),
                (3000, 4000),
                (1000, 4000),
                (1000, -500),
            ],
            &[(5500, 1000), (5500, 3000), (6500, 3000), (6500, 1000), (5500, 1000)],
        ]);
        let parts = clip_polygon_to_tile(u_with_hole, &mut t);
        assert_eq!(parts.len(), 2);
        let mut hole_counts: Vec<usize> = parts.iter().map(|p| p.len() - 1).collect();
        hole_counts.sort_unstable();
        assert_eq!(hole_counts, [0, 1]);
        let total_area: f64 = parts.iter().flat_map(|p| p.iter()).map(|r| signed_area(r)).sum();
        assert_eq!(total_area, 2.0 * (2.0 * 2000.0 * 4000.0 - 1000.0 * 2000.0));
    }
}
