//! The features that tiles are cut from: GeoJSON features put in the unit
//! square, and the pieces that cutting leaves of them, stored in flat
//! contiguous pools indexed by ranges.

use std::sync::Arc;

use geo_types::Coord;
use mln_style::feature::{Identifier, PropertyMap};
use mln_style::types::HeightMode;

/// The x axis, for the functions generic over an axis.
pub(super) const X: usize = 0;
/// The y axis.
pub(super) const Y: usize = 1;

/// Half-open index range into one of a pool's flat arrays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Range {
    pub(super) start: u32,
    pub(super) end: u32,
}

impl Range {
    pub(super) fn new(start: usize, end: usize) -> Self {
        Range { start: start as u32, end: end as u32 }
    }

    pub(super) fn as_usize(self) -> std::ops::Range<usize> {
        self.start as usize..self.end as usize
    }

    pub(super) fn len(self) -> usize {
        self.end.saturating_sub(self.start) as usize
    }

    pub(super) fn is_empty(self) -> bool {
        self.start >= self.end
    }

    pub(super) fn shift(self, delta: u32) -> Self {
        Range { start: self.start + delta, end: self.end + delta }
    }
}

/// A projected point, and how much it matters to its line's shape.
#[derive(Clone, Copy, Debug)]
pub(super) struct Vertex {
    pub(super) x: f64,
    pub(super) y: f64,
    /// Height in meters, zero for two-dimensional sources.
    pub(super) meters: f32,
    /// The first zoom that keeps this vertex, or `u8::MAX` if none does.
    pub(super) min_zoom: u8,
}

impl Vertex {
    pub(super) fn new(x: f64, y: f64, meters: f32) -> Self {
        Vertex { x, y, meters, min_zoom: u8::MAX }
    }

    pub(super) fn distance(self, other: Self, height_scale: f64) -> f64 {
        let xy = (other.x - self.x).hypot(other.y - self.y);
        if height_scale == 0.0 {
            return xy;
        }
        xy.hypot((f64::from(other.meters) - f64::from(self.meters)) * height_scale)
    }

    /// The coordinate on `AXIS`.
    pub(super) fn get<const AXIS: usize>(self) -> f64 {
        if AXIS == X { self.x } else { self.y }
    }

    pub(super) fn same_position(self, other: Vertex) -> bool {
        self.x == other.x && self.y == other.y && self.meters == other.meters
    }
}

/// Structure-of-arrays vertex storage: `coords` (16 B) and `min_zoom` (1 B)
/// for every source, plus `meters` (4 B) only for 3D sources.
#[derive(Clone, Debug, Default)]
pub(super) struct Vertices {
    pub(super) coords: Vec<[f64; 2]>,
    pub(super) min_zoom: Vec<u8>,
    pub(super) meters: Vec<f32>,
}

impl Vertices {
    pub(super) const fn new() -> Self {
        Vertices { coords: Vec::new(), min_zoom: Vec::new(), meters: Vec::new() }
    }

    pub(super) fn len(&self) -> usize {
        self.coords.len()
    }

    pub(super) fn has_heights(&self) -> bool {
        !self.meters.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.coords.clear();
        self.min_zoom.clear();
        self.meters.clear();
    }

    pub(super) fn reserve_exact_total(&mut self, total: usize, has_heights: bool) {
        if self.coords.capacity() < total {
            self.coords.reserve_exact(total - self.coords.len());
        }
        if self.min_zoom.capacity() < total {
            self.min_zoom.reserve_exact(total - self.min_zoom.len());
        }
        if has_heights && self.meters.capacity() < total {
            self.meters.reserve_exact(total - self.meters.len());
        }
    }

    pub(super) fn shrink_to_fit(&mut self) {
        self.coords.shrink_to_fit();
        self.min_zoom.shrink_to_fit();
        self.meters.shrink_to_fit();
    }

    pub(super) fn truncate(&mut self, len: usize) {
        self.coords.truncate(len);
        self.min_zoom.truncate(len);
        if !self.meters.is_empty() {
            self.meters.truncate(len);
        }
    }

    pub(super) fn get(&self, idx: usize) -> Option<Vertex> {
        let &[x, y] = self.coords.get(idx)?;
        let min_zoom = self.min_zoom.get(idx).copied().unwrap_or(u8::MAX);
        let meters = self.meters.get(idx).copied().unwrap_or_default();
        Some(Vertex { x, y, meters, min_zoom })
    }

    #[inline]
    pub(super) fn push(&mut self, v: Vertex, has_heights: bool) {
        self.coords.push([v.x, v.y]);
        self.min_zoom.push(v.min_zoom);
        if has_heights {
            self.meters.push(v.meters);
        }
    }

    pub(super) fn extend_from_range(&mut self, src: &Vertices, range: Range) {
        let r = range.as_usize();
        self.coords.extend_from_slice(src.coords.get(r.clone()).unwrap_or_default());
        self.min_zoom.extend_from_slice(src.min_zoom.get(r.clone()).unwrap_or_default());
        if !src.meters.is_empty() {
            self.meters.extend_from_slice(src.meters.get(r).unwrap_or_default());
        }
    }
}

/// A box that bounds features. The empty box bounds nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Bbox {
    pub(super) min: Coord,
    pub(super) max: Coord,
}

impl Default for Bbox {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Bbox {
    pub(super) const EMPTY: Bbox = Bbox {
        min: Coord { x: f64::INFINITY, y: f64::INFINITY },
        max: Coord { x: f64::NEG_INFINITY, y: f64::NEG_INFINITY },
    };

    #[inline]
    pub(super) fn extend(&mut self, other: Bbox) {
        self.min.x = self.min.x.min(other.min.x);
        self.min.y = self.min.y.min(other.min.y);
        self.max.x = self.max.x.max(other.max.x);
        self.max.y = self.max.y.max(other.max.y);
    }

    #[inline]
    pub(super) fn extend_xy(&mut self, xy: [f64; 2]) {
        self.min.x = self.min.x.min(xy[0]);
        self.min.y = self.min.y.min(xy[1]);
        self.max.x = self.max.x.max(xy[0]);
        self.max.y = self.max.y.max(xy[1]);
    }

    #[inline]
    pub(super) fn extend_vertex(&mut self, v: Vertex) {
        self.extend_xy([v.x, v.y]);
    }

    /// The range on `AXIS`.
    pub(super) fn range<const AXIS: usize>(self) -> (f64, f64) {
        if AXIS == X { (self.min.x, self.max.x) } else { (self.min.y, self.max.y) }
    }
}

/// A line, or a piece of one that cutting left.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Line {
    /// Range into the owning pool's `vertices`.
    pub(super) points: Range,
    pub(super) bbox: Bbox,
    /// World units per meter, held constant across pieces of a line.
    pub(super) height_scale: f64,
    /// The length of the whole line.
    pub(super) length: f64,
    /// How far along the whole line this piece starts and ends. Cutting
    /// tracks them only with line metrics.
    pub(super) start: f64,
    pub(super) end: f64,
    /// Length change per unit of offset at the start of this piece.
    pub(super) offset: f64,
}

/// A polygon's ring, or what cutting left of one.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Ring {
    /// Range into the owning pool's `vertices` (or [`Whole::vertices`]).
    pub(super) points: Range,
    /// The area of the whole ring.
    pub(super) area: f64,
}

/// A polygon before it was cut.
#[derive(Clone, Debug)]
pub(super) struct Whole {
    pub(super) vertices: Vertices,
    pub(super) rings: Vec<Ring>,
    /// The outer ring's bounds.
    pub(super) bbox: Bbox,
}

impl Whole {
    /// Whether a polygon of bounds `bbox` is less than `size` across, both
    /// ways.
    pub(super) fn is_under(bbox: Bbox, size: f64) -> bool {
        bbox.max.x - bbox.min.x < size && bbox.max.y - bbox.min.y < size
    }

    /// Copies the polygon's rings and their vertices out of `src` into an
    /// independent [`Whole`].
    pub(super) fn from_pool(src: &FeaturePool, rings: Range, bbox: Bbox) -> Arc<Self> {
        let src_rings = src.rings(rings);
        let span = contiguous_ring_vertices(src_rings);
        let mut vertices = Vertices::new();
        vertices.extend_from_range(&src.vertices, span);
        let rings = src_rings
            .iter()
            .map(|&ring| Ring {
                points: Range {
                    start: ring.points.start.saturating_sub(span.start),
                    end: ring.points.end.saturating_sub(span.start),
                },
                area: ring.area,
            })
            .collect();
        Arc::new(Whole { vertices, rings, bbox })
    }
}

/// A polygon, or what cutting left of one.
#[derive(Clone, Debug)]
pub(super) struct Polygon {
    /// Range into the owning pool's `rings`, the outer ring first.
    pub(super) rings: Range,
    /// Bounds of all vertices in this polygon's rings.
    pub(super) bbox: Bbox,
    /// Whether the rings are what cutting left of the polygon's.
    pub(super) cut: bool,
    /// The polygon before it was cut, which its parts in each tile share,
    /// unless it was too large to keep whole.
    pub(super) whole: Option<Arc<Whole>>,
}

/// A feature's geometry: a range into one of the owning pool's arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Geometry {
    Points(Range),
    Lines(Range),
    Polygons(Range),
}

/// A feature with at least one point.
#[derive(Clone, Debug)]
pub(super) struct Feature {
    pub(super) geometry: Geometry,
    pub(super) properties: Arc<PropertyMap>,
    pub(super) id: Identifier,
    pub(super) bbox: Bbox,
    pub(super) num_points: u32,
    pub(super) height_mode: Option<HeightMode>,
}

/// Flat contiguous geometry pool used for feature conversion, axis clipping,
/// and unexpanded tile storage.
#[derive(Clone, Debug, Default)]
pub(super) struct FeaturePool {
    pub(super) features: Vec<Feature>,
    pub(super) vertices: Vertices,
    pub(super) lines: Vec<Line>,
    pub(super) rings: Vec<Ring>,
    pub(super) polygons: Vec<Polygon>,
}

impl FeaturePool {
    pub(super) fn empty() -> &'static FeaturePool {
        static EMPTY: FeaturePool = FeaturePool {
            features: Vec::new(),
            vertices: Vertices::new(),
            lines: Vec::new(),
            rings: Vec::new(),
            polygons: Vec::new(),
        };
        &EMPTY
    }

    pub(super) fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.features.clear();
        self.vertices.clear();
        self.lines.clear();
        self.rings.clear();
        self.polygons.clear();
    }

    pub(super) fn shrink_to_fit(&mut self) {
        self.features.shrink_to_fit();
        self.vertices.shrink_to_fit();
        self.lines.shrink_to_fit();
        self.rings.shrink_to_fit();
        self.polygons.shrink_to_fit();
    }

    pub(super) fn lines(&self, range: Range) -> &[Line] {
        self.lines.get(range.as_usize()).unwrap_or_default()
    }

    pub(super) fn rings(&self, range: Range) -> &[Ring] {
        self.rings.get(range.as_usize()).unwrap_or_default()
    }

    pub(super) fn polygons(&self, range: Range) -> &[Polygon] {
        self.polygons.get(range.as_usize()).unwrap_or_default()
    }

    pub(super) fn bbox(&self) -> Bbox {
        let mut bbox = Bbox::EMPTY;
        for f in &self.features {
            bbox.extend(f.bbox);
        }
        bbox
    }

    /// Reserves exact additional space so appending `a` and `b` does not
    /// trigger amortized doubling on a large root pool.
    pub(super) fn reserve_exact_for(&mut self, a: &FeaturePool, b: &FeaturePool) {
        let has_heights = self.vertices.has_heights() || a.vertices.has_heights() || b.vertices.has_heights();
        self.features.reserve_exact(a.features.len() + b.features.len());
        self.vertices.reserve_exact_total(self.vertices.len() + a.vertices.len() + b.vertices.len(), has_heights);
        self.lines.reserve_exact(a.lines.len() + b.lines.len());
        self.rings.reserve_exact(a.rings.len() + b.rings.len());
        self.polygons.reserve_exact(a.polygons.len() + b.polygons.len());
    }

    /// Moves every feature in the pool by `dx` along the x axis, including any
    /// attached whole polygons.
    pub(super) fn shift_x(&mut self, dx: f64) {
        for xy in &mut self.vertices.coords {
            xy[0] += dx;
        }
        for line in &mut self.lines {
            line.bbox.min.x += dx;
            line.bbox.max.x += dx;
        }
        for polygon in &mut self.polygons {
            polygon.bbox.min.x += dx;
            polygon.bbox.max.x += dx;
            if let Some(whole) = &mut polygon.whole {
                let whole = Arc::make_mut(whole);
                for xy in &mut whole.vertices.coords {
                    xy[0] += dx;
                }
                whole.bbox.min.x += dx;
                whole.bbox.max.x += dx;
            }
        }
        for f in &mut self.features {
            f.bbox.min.x += dx;
            f.bbox.max.x += dx;
        }
    }

    /// Appends all features and geometry from `other` into `self`, rebasing
    /// `other`'s index ranges.
    pub(super) fn append_pool(&mut self, other: FeaturePool) {
        if other.is_empty() {
            return;
        }
        let v_off = self.vertices.len() as u32;
        let l_off = self.lines.len() as u32;
        let r_off = self.rings.len() as u32;
        let p_off = self.polygons.len() as u32;

        self.vertices.extend_from_range(&other.vertices, Range::new(0, other.vertices.len()));
        self.lines.extend(other.lines.into_iter().map(|line| Line { points: line.points.shift(v_off), ..line }));
        self.rings.extend(other.rings.into_iter().map(|ring| Ring { points: ring.points.shift(v_off), ..ring }));
        self.polygons.extend(other.polygons.into_iter().map(|poly| Polygon { rings: poly.rings.shift(r_off), ..poly }));
        self.features.extend(other.features.into_iter().map(|f| {
            let geometry = match f.geometry {
                Geometry::Points(r) => Geometry::Points(r.shift(v_off)),
                Geometry::Lines(r) => Geometry::Lines(r.shift(l_off)),
                Geometry::Polygons(r) => Geometry::Polygons(r.shift(p_off)),
            };
            Feature { geometry, ..f }
        }));
    }

    /// Copies a contiguous range of rings and their vertices from `src` into
    /// `self`, returning the new ring range and vertex count.
    fn copy_rings(&mut self, src: &FeaturePool, rings: Range) -> (Range, u32) {
        let src_rings = src.rings(rings);
        let out_r = self.rings.len();
        if src_rings.is_empty() {
            return (Range::new(out_r, out_r), 0);
        }
        let span = contiguous_ring_vertices(src_rings);
        let out_v = self.vertices.len() as u32;
        self.vertices.extend_from_range(&src.vertices, span);
        let mut pts = 0u32;
        for &ring in src_rings {
            pts += ring.points.len() as u32;
            self.rings.push(Ring {
                points: Range {
                    start: out_v + ring.points.start.saturating_sub(span.start),
                    end: out_v + ring.points.end.saturating_sub(span.start),
                },
                area: ring.area,
            });
        }
        (Range::new(out_r, self.rings.len()), pts)
    }

    /// Copies a single unchanged line from `src` into `self`.
    pub(super) fn copy_line(&mut self, src: &FeaturePool, line: &Line) {
        let out_v = self.vertices.len();
        self.vertices.extend_from_range(&src.vertices, line.points);
        self.lines.push(Line { points: Range::new(out_v, self.vertices.len()), ..*line });
    }

    /// Copies a single unchanged polygon from `src` into `self`, returning the
    /// number of vertices copied.
    pub(super) fn copy_polygon(&mut self, src: &FeaturePool, polygon: &Polygon, whole_under: f64) -> u32 {
        let (rings, pts) = self.copy_rings(src, polygon.rings);
        if rings.is_empty() {
            return 0;
        }
        let whole = if polygon.cut {
            polygon.whole.as_ref().filter(|w| Whole::is_under(w.bbox, whole_under)).map(Arc::clone)
        } else {
            None
        };
        self.polygons.push(Polygon { rings, bbox: polygon.bbox, cut: polygon.cut, whole });
        pts
    }

    /// Copies an unchanged feature from `src` into `self` using bulk slice copies.
    pub(super) fn copy_feature(&mut self, src: &FeaturePool, feature: &Feature, whole_under: f64) {
        let geometry = match feature.geometry {
            Geometry::Points(range) => {
                let out_v = self.vertices.len();
                self.vertices.extend_from_range(&src.vertices, range);
                Geometry::Points(Range::new(out_v, self.vertices.len()))
            }
            Geometry::Lines(range) => {
                let src_lines = src.lines(range);
                let out_l = self.lines.len();
                if let (Some(first), Some(last)) = (src_lines.first(), src_lines.last())
                    && first.points.start <= last.points.end
                {
                    let span = Range { start: first.points.start, end: last.points.end };
                    let out_v = self.vertices.len() as u32;
                    self.vertices.extend_from_range(&src.vertices, span);
                    for &line in src_lines {
                        self.lines.push(Line {
                            points: Range {
                                start: out_v + line.points.start.saturating_sub(span.start),
                                end: out_v + line.points.end.saturating_sub(span.start),
                            },
                            ..line
                        });
                    }
                }
                Geometry::Lines(Range::new(out_l, self.lines.len()))
            }
            Geometry::Polygons(range) => {
                let src_polys = src.polygons(range);
                let out_p = self.polygons.len();
                if let (Some(first_p), Some(last_p)) = (src_polys.first(), src_polys.last())
                    && first_p.rings.start <= last_p.rings.end
                {
                    let r_start = first_p.rings.start;
                    let (copied_rings, _) = self.copy_rings(src, Range { start: r_start, end: last_p.rings.end });
                    let out_r = copied_rings.start;
                    for poly in src_polys {
                        let whole = if poly.cut {
                            poly.whole.as_ref().filter(|w| Whole::is_under(w.bbox, whole_under)).map(Arc::clone)
                        } else {
                            None
                        };
                        self.polygons.push(Polygon {
                            rings: Range {
                                start: out_r + poly.rings.start.saturating_sub(r_start),
                                end: out_r + poly.rings.end.saturating_sub(r_start),
                            },
                            bbox: poly.bbox,
                            cut: poly.cut,
                            whole,
                        });
                    }
                }
                Geometry::Polygons(Range::new(out_p, self.polygons.len()))
            }
        };
        self.features.push(Feature {
            geometry,
            properties: Arc::clone(&feature.properties),
            id: feature.id.clone(),
            bbox: feature.bbox,
            num_points: feature.num_points,
            height_mode: feature.height_mode,
        });
    }
}

/// The contiguous vertex span covered by `rings`, whose vertices are laid out
/// consecutively in the pool.
fn contiguous_ring_vertices(rings: &[Ring]) -> Range {
    match (rings.first(), rings.last()) {
        (Some(first), Some(last)) if first.points.start <= last.points.end => {
            Range { start: first.points.start, end: last.points.end }
        }
        _ => Range::default(),
    }
}
