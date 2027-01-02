//! The scratch of tessellating a bucket's features.

use std::cell::Cell;
#[cfg(feature = "layer-fill")]
use std::ops::Range;

#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
use mln_style::geometry::Point;

#[cfg(feature = "layer-fill")]
use crate::layers::fill::mesh::FillScratch;
#[cfg(all(feature = "layer-fill-extrusion", feature = "fill-extrusion-roof"))]
use crate::layers::fill_extrusion::roof::RoofScratch;
#[cfg(feature = "layer-line")]
use crate::layers::line::mesh::LineScratch;

/// Maximum capacities kept in thread-local earcut scratch after a tile finishes.
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
const MAX_HOLES_CAPACITY: usize = 1024;
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
const MAX_INDICES_CAPACITY: usize = 16_384;

/// Clears `v` and shrinks its allocation to `max_capacity` when an outlier
/// polygon grew it past the thread-local high-water mark.
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
pub(crate) fn trim_vec<T>(v: &mut Vec<T>, max_capacity: usize) {
    v.clear();
    if v.capacity() > max_capacity {
        v.shrink_to(max_capacity);
    }
}

/// Earcut triangulator and its scratch index buffers.
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
#[derive(Default)]
pub(crate) struct Earcut {
    earcut: earcut::Earcut<f64>,
    holes: Vec<u32>,
    indices: Vec<u32>,
}

#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
impl Earcut {
    /// Triangulates `polygon`, an outer ring followed by its holes.
    ///
    /// The indices point into the polygon's rings concatenated in order. A
    /// ring may repeat its first point at the end. A polygon whose outer
    /// ring is empty has no triangles.
    #[cfg_attr(mln_opt_speed, optimize(speed))]
    pub(crate) fn triangulate<T: Copy + Into<f64>, R: AsRef<[Point<T>]>>(&mut self, polygon: &[R]) -> &[[u32; 3]] {
        // earcut indexes out of bounds on an empty outer ring with holes.
        if polygon.first().is_none_or(|ring| ring.as_ref().is_empty()) {
            return &[];
        }
        self.holes.clear();
        let mut n_vertices = 0;
        for ring in polygon {
            self.holes.push(n_vertices);
            n_vertices += ring.as_ref().len() as u32;
        }
        let points = polygon.iter().flat_map(|ring| ring.as_ref().iter().map(|p| [p.x.into(), p.y.into()]));
        self.earcut.earcut(points, &self.holes[1..], &mut self.indices);
        self.indices.as_chunks().0
    }

    /// Triangulates flat `points` partitioned contiguously into an outer ring
    /// and its holes by `ring_ranges`.
    #[cfg(feature = "layer-fill")]
    #[cfg_attr(mln_opt_speed, optimize(speed))]
    pub(crate) fn triangulate_flat(&mut self, points: &[Point<f64>], ring_ranges: &[Range<usize>]) -> &[[u32; 3]] {
        if ring_ranges.first().is_none_or(Range::is_empty) {
            return &[];
        }
        self.holes.clear();
        for range in ring_ranges.iter().skip(1) {
            self.holes.push(range.start as u32);
        }
        self.earcut.earcut(points.iter().map(|p| [p.x, p.y]), &self.holes, &mut self.indices);
        self.indices.as_chunks().0
    }

    fn trim(&mut self) {
        if self.indices.capacity() > MAX_INDICES_CAPACITY {
            self.earcut = earcut::Earcut::default();
        }
        trim_vec(&mut self.holes, MAX_HOLES_CAPACITY);
        trim_vec(&mut self.indices, MAX_INDICES_CAPACITY);
    }
}

/// Triangulates polygons with earcut and holds the fill, line, and roof
/// meshers' scratch, keeping their buffers from one feature to the next.
#[derive(Default)]
pub(crate) struct Tessellator {
    #[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
    pub(crate) earcut: Earcut,
    #[cfg(feature = "layer-fill")]
    pub(crate) fill: FillScratch,
    #[cfg(feature = "layer-line")]
    pub(crate) line: LineScratch,
    /// The scratch of the fill extrusions' roofs.
    #[cfg(all(feature = "layer-fill-extrusion", feature = "fill-extrusion-roof"))]
    pub(crate) roof: RoofScratch,
}

thread_local! {
    /// The tessellator that the buckets built on this thread share, while
    /// none of them holds it.
    static SHARED: Cell<Option<Tessellator>> = const { Cell::new(None) };
}

impl Tessellator {
    /// Runs `f` with this thread's shared tessellator, so that the buckets a
    /// thread builds, of every tile it lays out, reuse its buffers rather
    /// than growing their own. Buffers grown past their high-water caps are
    /// shrunk when `f` returns. While `f` holds it, a nested call gets a new
    /// one.
    pub(crate) fn with_shared<R>(f: impl FnOnce(&mut Tessellator) -> R) -> R {
        let mut tessellator = SHARED.try_with(Cell::take).ok().flatten().unwrap_or_default();
        let result = f(&mut tessellator);
        #[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
        tessellator.trim();
        // A thread that is exiting drops it.
        let _ = SHARED.try_with(|shared| shared.set(Some(tessellator)));
        result
    }

    #[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
    fn trim(&mut self) {
        self.earcut.trim();
        #[cfg(feature = "layer-fill")]
        self.fill.trim();
    }

    /// Triangulates `polygon`, an outer ring followed by its holes.
    ///
    /// The indices point into the polygon's rings concatenated in order. A
    /// ring may repeat its first point at the end. A polygon whose outer
    /// ring is empty has no triangles.
    #[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
    pub(crate) fn triangulate<T: Copy + Into<f64>, R: AsRef<[Point<T>]>>(&mut self, polygon: &[R]) -> &[[u32; 3]] {
        self.earcut.triangulate(polygon)
    }
}

#[cfg(test)]
#[cfg(any(feature = "layer-fill", feature = "layer-fill-extrusion", feature = "layer-heatmap"))]
mod tests {
    use super::*;

    fn area(points: &[Point<i16>], triangles: &[[u32; 3]]) -> f64 {
        triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| (f64::from(points[i as usize].x), f64::from(points[i as usize].y)));
                ((b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1)).abs() / 2.0
            })
            .sum()
    }

    #[test]
    fn holes_index_into_the_concatenated_rings() {
        let square = |min: i16, max: i16| {
            vec![
                Point::new(min, min),
                Point::new(max, min),
                Point::new(max, max),
                Point::new(min, max),
                Point::new(min, min),
            ]
        };
        // A closed outer ring, an empty ring and a closed hole.
        let polygon = [square(0, 10), Vec::new(), square(2, 8)];
        let mut tessellator = Tessellator::default();
        let triangles = tessellator.triangulate(&polygon);
        let points: Vec<Point<i16>> = polygon.concat();
        assert!(triangles.iter().flatten().all(|&i| (i as usize) < points.len()));
        assert_eq!(area(&points, triangles), 100.0 - 36.0);
    }

    #[test]
    fn an_empty_outer_ring_has_no_triangles() {
        let hole = vec![Point::new(2i16, 2), Point::new(8, 2), Point::new(8, 8)];
        let none: &[[u32; 3]] = &[];
        assert_eq!(Tessellator::default().triangulate(&[Vec::new(), hole]), none);
    }

    #[test]
    fn with_shared_trims_oversized_scratch_buffers() {
        Tessellator::with_shared(|t| {
            t.earcut.indices.reserve(MAX_INDICES_CAPACITY * 4);
            t.earcut.holes.reserve(MAX_HOLES_CAPACITY * 4);
            #[cfg(feature = "layer-fill")]
            t.fill.rounded.rounded.vertices.reserve(32_768);
        });
        Tessellator::with_shared(|t| {
            assert!(t.earcut.indices.capacity() <= MAX_INDICES_CAPACITY);
            assert!(t.earcut.holes.capacity() <= MAX_HOLES_CAPACITY);
            #[cfg(feature = "layer-fill")]
            assert!(t.fill.rounded.rounded.vertices.capacity() <= 4096);
        });
    }
}
