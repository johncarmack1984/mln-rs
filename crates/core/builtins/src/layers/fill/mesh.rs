//! Fill meshes: the triangles that fill polygons, and the lines that
//! outline them, over the same vertices.

use glam::DVec2;
use mln_style::constants::EXTENT;
use mln_style::feature::{GeometryCollection, signed_area};
use mln_style::geometry::Point;
use mln_style::tile_id::CanonicalTileID;
use smallvec::SmallVec;

use crate::layers::fill::bucket::FillLayoutVertex;
use crate::layers::fill::corners::{FillArcVertex, Moving, RoundedPolygon, RoundedScratch, round_polygon};
use crate::layers::segments::{Indexed, SegmentBase, VertexBuffer};
use crate::layers::subdivision::{
    TILE_BORDER_STRIP_WIDTH, add_tile_border_strips, subdivide_polygon, subdivide_triangles, subdivide_vertex_line,
};
use crate::layers::tessellator::{Tessellator, trim_vec};

/// High-water capacities kept in thread-local fill scratch across tiles.
const MAX_SCRATCH_ELEMENTS: usize = 4096;
const MAX_SCRATCH_STARTED_WORDS: usize = 256;

/// Reusable scratch buffers for meshing fill polygons across features in a
/// bucket.
#[derive(Default)]
pub(crate) struct FillScratch {
    pub(crate) rounded: RoundedScratch,
    core_points: Vec<Point<f64>>,
    triangles: Vec<[u32; 3]>,
    lines: Vec<[u32; 2]>,
    started: Vec<u64>,
}

impl FillScratch {
    pub(crate) fn trim(&mut self) {
        self.rounded.trim();
        trim_vec(&mut self.core_points, MAX_SCRATCH_ELEMENTS);
        trim_vec(&mut self.triangles, MAX_SCRATCH_ELEMENTS);
        trim_vec(&mut self.lines, MAX_SCRATCH_ELEMENTS);
        trim_vec(&mut self.started, MAX_SCRATCH_STARTED_WORDS);
    }
}

/// The buffers of a fill bucket that its polygons' meshes go in.
pub(crate) struct FillBuffers<'a> {
    pub(crate) vertices: &'a mut Vec<FillLayoutVertex>,
    pub(crate) triangles: Indexed<'a>,
    /// Outline lines, `None` when no layer in the group draws outlines.
    pub(crate) lines: Option<Indexed<'a>>,
    /// Of a bucket whose fills round their corners, how each vertex moves
    /// with the corner distance.
    pub(crate) arcs: Option<&'a mut Vec<FillArcVertex>>,
}

/// For each vertex in `values`, the value at the end of the outline segment
/// starting at that vertex, or the vertex's own value where none does.
///
/// Every vertex in a fill mesh starts at most one outline segment, so each
/// line `[a, b]` in `lines` uniquely sets `ends[from] = values[to]`.
pub(crate) fn outline_ends<T: Copy>(values: &[T], lines: &[u16], segments: &[SegmentBase]) -> Vec<T> {
    mapped_outline_ends(values, lines, segments, |v| *v)
}

pub(crate) fn mapped_outline_ends<T, U>(
    values: &[T],
    lines: &[u16],
    segments: &[SegmentBase],
    map: impl Fn(&T) -> U,
) -> Vec<U> {
    let mut ends: Vec<_> = values.iter().map(&map).collect();
    for segment in segments {
        let Some(slice) = lines.get(segment.index_offset..segment.index_offset + segment.index_length) else {
            continue;
        };
        for &[a, b] in slice.as_chunks::<2>().0 {
            let from = segment.vertex_offset + usize::from(a);
            let to = segment.vertex_offset + usize::from(b);
            if let (Some(dst), Some(src)) = (ends.get_mut(from), values.get(to)) {
                *dst = map(src);
            }
        }
    }
    ends
}

/// A bucket's vertices and their arcs, which [`Indexed`] copies together.
struct WithArcs<'a> {
    vertices: &'a mut Vec<FillLayoutVertex>,
    arcs: &'a mut Vec<FillArcVertex>,
}

impl VertexBuffer for WithArcs<'_> {
    fn len(&self) -> usize {
        self.vertices.len()
    }

    fn push_copy(&mut self, source: usize) {
        self.vertices.push(self.vertices[source]);
        self.arcs.push(self.arcs[source]);
    }
}

impl FillBuffers<'_> {
    /// Adds the meshes of the polygons of `geometry`, a tile's rings. A
    /// `granularity` of 2 or more subdivides them on a grid of that many
    /// cells per axis, for the globe. Otherwise a geometry that carries
    /// triangles, as MLT tiles' do, is filled with them unless they point
    /// past its vertices or the bucket rounds corners.
    #[cfg_attr(mln_opt_speed, optimize(speed))]
    pub(crate) fn add_polygons(
        &mut self,
        geometry: &GeometryCollection,
        canonical: &CanonicalTileID,
        granularity: u32,
        tessellator: &mut Tessellator,
    ) {
        const MAX_HOLES: usize = 500;

        if granularity < 2 && self.arcs.is_none() && self.add_carried_triangles(geometry) {
            return;
        }
        if geometry.is_empty() {
            return;
        }
        if geometry.len() == 1 {
            self.add_polygon(&[geometry[0].as_slice()], Some(geometry), canonical, granularity, tessellator);
            return;
        }

        // Stream-classify multi-ring geometries into polygons (outer ring and
        // its holes) without cloning their rings.
        let mut exterior = None;
        let mut polygon: SmallVec<[&[Point<i16>]; 8]> = SmallVec::new();
        let mut flush = |polygon: &mut SmallVec<[&[Point<i16>]; 8]>| {
            if polygon.len() > 1 + MAX_HOLES {
                // Bounds earcut's work on polygons with very many holes.
                mln_style::sort::sort_by(&mut polygon[1..], |a, b| {
                    signed_area(b).abs().total_cmp(&signed_area(a).abs())
                });
                polygon.truncate(1 + MAX_HOLES);
            }
            self.add_polygon(polygon, None, canonical, granularity, tessellator);
            polygon.clear();
        };
        for ring in geometry.iter() {
            let area = signed_area(ring);
            if area == 0.0 {
                continue;
            }
            let clockwise = area > 0.0;
            if *exterior.get_or_insert(clockwise) == clockwise && !polygon.is_empty() {
                flush(&mut polygon);
            }
            polygon.push(ring.as_slice());
        }
        if !polygon.is_empty() {
            flush(&mut polygon);
        }
    }

    /// Adds one classified polygon (outer ring and its holes), borrowing its
    /// rings directly without cloning whenever possible.
    #[cfg_attr(mln_opt_speed, optimize(speed))]
    fn add_polygon(
        &mut self,
        polygon: &[&[Point<i16>]],
        owned: Option<&GeometryCollection>,
        canonical: &CanonicalTileID,
        granularity: u32,
        tessellator: &mut Tessellator,
    ) {
        if self.arcs.is_some() && round_polygon(polygon, &mut tessellator.fill.rounded) {
            self.add_rounded(canonical, granularity, tessellator);
            return;
        }
        let first = self.vertices.len();
        if granularity >= 2 {
            let owned_poly;
            let collection = if let Some(collection) = owned {
                collection
            } else {
                owned_poly = GeometryCollection::from(polygon.iter().map(|r| r.to_vec()).collect::<Vec<_>>());
                &owned_poly
            };
            let mut mesh = subdivide_polygon(collection, canonical, granularity, self.lines.is_some(), tessellator);
            add_tile_border_strips(&mut mesh, canonical, TILE_BORDER_STRIP_WIDTH);
            if mesh.triangles.is_empty() && mesh.lines.is_empty() {
                return;
            }
            split_shared_line_starts(&mut mesh.vertices, &mut mesh.lines, &mut tessellator.fill.started);
            self.vertices.extend(mesh.vertices.iter().map(|&p| FillLayoutVertex::new(p)));
            self.triangles.add(self.vertices, first, mesh.triangles.iter().copied());
            if let Some(lines) = &mut self.lines {
                lines.add(self.vertices, first, mesh.lines.iter().copied());
            }
        } else {
            self.add_rings(polygon, tessellator.triangulate(polygon), |_| true);
        }
        self.extend_arcs();
    }

    /// Gives the vertices added since the arcs last were arcs that don't move,
    /// in a bucket that rounds corners.
    fn extend_arcs(&mut self) {
        if let Some(arcs) = &mut self.arcs {
            arcs.resize(self.vertices.len(), FillArcVertex::default());
        }
    }

    /// Adds the mesh of `tessellator.fill.rounded.rounded`, the polygon of the
    /// tile `canonical` with its corners rounded, subdivided as
    /// [`FillBuffers::add_polygons`] subdivides with `granularity`.
    #[cfg_attr(mln_opt_speed, optimize(speed))]
    fn add_rounded(&mut self, canonical: &CanonicalTileID, granularity: u32, tessellator: &mut Tessellator) {
        let Tessellator { earcut, fill, .. } = tessellator;
        let FillScratch { rounded: rounded_scratch, core_points, triangles, lines, started } = fill;
        let rounded = &mut rounded_scratch.rounded;

        core_points.clear();
        core_points.extend(rounded.core_indices.iter().map(|&i| point(rounded.vertices[i as usize].at_max())));
        let core_triangles = earcut.triangulate_flat(core_points, &rounded.core_ranges);
        triangles.clear();
        triangles.reserve(core_triangles.len() + rounded.corners.len());
        triangles.extend(core_triangles.iter().map(|t| t.map(|i| rounded.core_indices[i as usize])));
        triangles.extend_from_slice(&rounded.corners);

        let needs_outlines = self.lines.is_some();
        lines.clear();
        let mut subdivided_vertices;
        let vertices: &mut Vec<Moving> = if granularity < 2 {
            if needs_outlines {
                lines.reserve(rounded.outline_indices.len());
                for outline in rounded.outlines() {
                    lines.extend(closed_lines(outline));
                }
            }
            &mut rounded.vertices
        } else {
            let (mut verts, subdivided) = subdivide_rounded(rounded, triangles, canonical, granularity);
            *triangles = subdivided;
            if needs_outlines {
                add_subdivided_outlines(rounded, granularity, &mut verts, lines);
                if canonical.z == 0 {
                    let inside = |i: &u32| (0.0..=f64::from(EXTENT)).contains(&verts[*i as usize].at_max().x);
                    lines.retain(|line| line.iter().all(inside));
                }
            }
            subdivided_vertices = verts;
            &mut subdivided_vertices
        };
        if triangles.is_empty() && lines.is_empty() {
            return;
        }
        split_shared_line_starts(vertices, lines, started);

        self.extend_arcs();
        let Some(arcs) = &mut self.arcs else {
            return;
        };
        let first = self.vertices.len();
        self.vertices.reserve(vertices.len());
        arcs.reserve(vertices.len());
        for vertex in vertices.iter() {
            let (pos, arc) = vertex.vertex();
            self.vertices.push(pos);
            arcs.push(arc);
        }
        let mut buffer = WithArcs { vertices: self.vertices, arcs };
        self.triangles.add(&mut buffer, first, triangles.iter().copied());
        if let Some(line_indexes) = &mut self.lines {
            line_indexes.add(&mut buffer, first, lines.iter().copied());
        }
    }

    /// Adds the mesh of `geometry` with the triangles it carries, over all
    /// its rings, and the outline of each ring with an area, unless the
    /// triangles point past its vertices. Returns whether it did.
    fn add_carried_triangles(&mut self, geometry: &GeometryCollection) -> bool {
        let (triangles, []) = geometry.triangles().as_chunks::<3>() else {
            return false;
        };
        let vertex_count: usize = geometry.iter().map(Vec::len).sum();
        if triangles.is_empty() || triangles.iter().flatten().any(|&i| i as usize >= vertex_count) {
            return false;
        }
        // The rings that earcut would outline: classify_rings drops those
        // without an area, unless there is only one.
        let single = geometry.len() <= 1;
        self.add_rings(geometry, triangles, |ring| single || signed_area(ring) != 0.0);
        true
    }

    /// Adds the mesh of `rings`, filled with `triangles` and outlined
    /// around each ring that `outlined` picks.
    #[cfg_attr(mln_opt_speed, optimize(speed))]
    fn add_rings<R: AsRef<[Point<i16>]>>(
        &mut self,
        rings: &[R],
        triangles: &[[u32; 3]],
        outlined: impl Fn(&[Point<i16>]) -> bool,
    ) {
        let first = self.vertices.len();
        for ring in rings {
            self.vertices.extend(ring.as_ref().iter().map(|&p| FillLayoutVertex::new(p)));
        }
        self.triangles.add(self.vertices, first, triangles.iter().copied());
        if let Some(lines) = &mut self.lines {
            lines.add(self.vertices, first, ring_outlines(rings, outlined));
        }
    }
}

/// Ensures every outline segment starts at its own vertex by duplicating any
/// vertex that begins a second line (for example, where a subdivided hole
/// touches an outer ring), so [`outline_ends`] can map each vertex to at most
/// one segment end.
fn split_shared_line_starts<V: Copy>(vertices: &mut Vec<V>, lines: &mut [[u32; 2]], started: &mut Vec<u64>) {
    if lines.is_empty() {
        return;
    }
    started.clear();
    started.resize(vertices.len().div_ceil(64), 0);
    for [from, _] in lines.iter_mut() {
        let i = *from as usize;
        let Some(&vertex) = vertices.get(i) else {
            continue;
        };
        let word = i >> 6;
        let mask = 1u64 << (i & 63);
        if started[word] & mask != 0 {
            *from = vertices.len() as u32;
            vertices.push(vertex);
        } else {
            started[word] |= mask;
        }
    }
}

/// `p` as a point for earcut.
fn point(p: DVec2) -> Point<f64> {
    Point::new(p.x, p.y)
}

/// The lines that join `ring`'s vertices in order, and its last to its
/// first.
fn closed_lines(ring: &[u32]) -> impl Iterator<Item = [u32; 2]> + '_ {
    (0..ring.len()).map(|k| [ring[k], ring[(k + 1) % ring.len()]])
}

/// The vertices and `triangles` of `rounded`, triangulated with its
/// vertices at their corners' greatest distances, subdivided on the tile
/// `canonical`'s grid of `granularity` cells per axis, with tile border
/// strips.
///
/// A vertex that subdivision adds moves with the triangle it lies in,
/// interpolated from its vertices, which move with one corner or not at
/// all: each piece of a triangle moves as the triangle does, and so stays
/// inside it at every distance.
fn subdivide_rounded(
    rounded: &RoundedPolygon,
    triangles: &[[u32; 3]],
    canonical: &CanonicalTileID,
    granularity: u32,
) -> (Vec<Moving>, Vec<[u32; 3]>) {
    let points: Vec<Point<i16>> = rounded.vertices.iter().map(|v| tile_point(v.at_max())).collect();
    let (mut mesh, sources) = subdivide_triangles(&points, triangles, canonical, granularity);
    let position = |p: Point<i16>| DVec2::new(f64::from(p.x), f64::from(p.y));
    let mut vertices: Vec<Moving> = mesh
        .vertices
        .iter()
        .zip(&sources)
        .enumerate()
        .map(|(i, (&p, &source))| {
            // The polygon's own vertices come first, each its own.
            if let Some(vertex) = rounded.vertices.get(i) {
                return *vertex;
            }
            let p = position(p);
            triangles
                .get(source as usize)
                .and_then(|triangle| {
                    let corners = triangle.map(|i| position(points[i as usize]));
                    let weights = weights(p, corners)?;
                    let vertices = triangle.map(|i| &rounded.vertices[i as usize]);
                    Moving::mix(&[(weights[0], vertices[0]), (weights[1], vertices[1]), (weights[2], vertices[2])])
                })
                .unwrap_or_else(|| Moving::fixed(p))
        })
        .collect();
    add_tile_border_strips(&mut mesh, canonical, TILE_BORDER_STRIP_WIDTH);
    vertices.extend(mesh.vertices[vertices.len()..].iter().map(|&p| Moving::fixed(position(p))));
    (vertices, mesh.triangles)
}

/// The weights of the `corners` of a triangle that sum to `p`, or `None`
/// for a triangle without an area. Subdivision rounds the vertices it adds
/// to whole units, so `p` takes the weights of the nearest point on an edge
/// that it lies within a unit of: the triangles of an arc can be thin
/// enough that the rounding would otherwise throw their weights far off.
fn weights(p: DVec2, corners: [DVec2; 3]) -> Option<[f64; 3]> {
    const ON_EDGE: f64 = 1.0;

    let area = (corners[1] - corners[0]).perp_dot(corners[2] - corners[0]);
    if area == 0.0 {
        return None;
    }
    let nearest_edge = (0..3)
        .filter_map(|k| {
            let (a, b) = (corners[(k + 1) % 3], corners[(k + 2) % 3]);
            let edge = b - a;
            let length_squared = edge.length_squared();
            (length_squared > 0.0).then(|| {
                let t = ((p - a).dot(edge) / length_squared).clamp(0.0, 1.0);
                ((a + edge * t - p).length(), k, t)
            })
        })
        .filter(|&(distance, _, _)| distance < ON_EDGE)
        .min_by(|a, b| a.0.total_cmp(&b.0));
    if let Some((_, k, t)) = nearest_edge {
        let mut weights = [0.0; 3];
        weights[(k + 1) % 3] = 1.0 - t;
        weights[(k + 2) % 3] = t;
        return Some(weights);
    }
    let weight =
        |k: usize| ((corners[(k + 2) % 3] - corners[(k + 1) % 3]).perp_dot(p - corners[(k + 1) % 3]) / area).max(0.0);
    let weights = [weight(0), weight(1), weight(2)];
    let sum: f64 = weights.iter().sum();
    (sum > 0.0).then(|| weights.map(|w| w / sum))
}

/// Appends to `vertices` the outlines of `rounded`, subdivided on a grid of
/// `granularity` cells per axis, and to `lines` the lines between them. A
/// vertex that subdivision adds moves with the ends of its line.
fn add_subdivided_outlines(
    rounded: &RoundedPolygon,
    granularity: u32,
    vertices: &mut Vec<Moving>,
    lines: &mut Vec<[u32; 2]>,
) {
    for outline in rounded.outlines() {
        let ring_first = vertices.len() as u32;
        for [from, to] in closed_lines(outline) {
            let (a, b) = (&rounded.vertices[from as usize], &rounded.vertices[to as usize]);
            vertices.push(*a);
            let (pa, pb) = (a.at_max(), b.at_max());
            let edge = pb - pa;
            let crossings = subdivide_vertex_line(&[tile_point(pa), tile_point(pb)], granularity, false);
            for p in crossings.iter().skip(1).take(crossings.len().saturating_sub(2)) {
                let p = DVec2::new(f64::from(p.x), f64::from(p.y));
                let t = ((p - pa).dot(edge) / edge.length_squared()).clamp(0.0, 1.0);
                vertices.push(Moving::mix(&[(1.0 - t, a), (t, b)]).unwrap_or_else(|| Moving::fixed(p)));
            }
        }
        let ring_end = vertices.len() as u32;
        if ring_end > ring_first {
            lines.extend((ring_first..ring_end).map(|i| [i, if i + 1 == ring_end { ring_first } else { i + 1 }]));
        }
    }
}

/// `p` rounded to a tile coordinate.
fn tile_point(p: DVec2) -> Point<i16> {
    Point::new(p.x.round() as i16, p.y.round() as i16)
}

/// The lines around each of `rings` that `outlined` picks, between the
/// vertices of all of them laid end to end.
fn ring_outlines<R: AsRef<[Point<i16>]>, F: Fn(&[Point<i16>]) -> bool>(
    rings: &[R],
    outlined: F,
) -> RingOutlines<'_, R, F> {
    RingOutlines { rings, outlined, start: 0, next: 0, end: 0, closing: None }
}

/// The iterator of [`ring_outlines`].
#[derive(Clone)]
struct RingOutlines<'a, R, F> {
    rings: &'a [R],
    outlined: F,
    /// Where the next ring's vertices start.
    start: u32,
    /// The current ring's next line starts at `next`, until `end`, and then
    /// the line that closes it, if it doesn't repeat its first point.
    next: u32,
    end: u32,
    closing: Option<[u32; 2]>,
}

impl<R: AsRef<[Point<i16>]>, F: Fn(&[Point<i16>]) -> bool> Iterator for RingOutlines<'_, R, F> {
    type Item = [u32; 2];

    fn next(&mut self) -> Option<[u32; 2]> {
        loop {
            if self.next + 1 < self.end {
                self.next += 1;
                return Some([self.next - 1, self.next]);
            }
            if let Some(closing) = self.closing.take() {
                return Some(closing);
            }
            let (ring, rest) = self.rings.split_first()?;
            let ring = ring.as_ref();
            self.rings = rest;
            let start = self.start;
            self.start += ring.len() as u32;
            if (self.outlined)(ring) {
                (self.next, self.end) = (start, self.start);
                self.closing = (ring.first() != ring.last()).then(|| [self.start - 1, start]);
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        // The current ring's lines; later rings may add more.
        let lines = self.end.saturating_sub(self.next + 1) as usize + usize::from(self.closing.is_some());
        (lines, None)
    }
}

#[cfg(test)]
#[path = "mesh_test.rs"]
mod tests;
