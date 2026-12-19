//! Cut a fallback tile's input to the parts that its descendants leave it.
//! A kernel can still spread past the cut, including into an empty tile.

use mln_engine::layer::TileMask;
use mln_engine::layer::binders::{InterleavedVertexBuffer, LayerBinders};
use mln_engine::tile::cut::clip_ring;
use mln_style::constants::EXTENT;
use mln_style::feature::GeometryCoordinate as Point;

use super::bucket::{HeatmapBinders, HeatmapBucket, HeatmapLayoutVertex};
use super::shape::{Shape, ShapeBucket};
use crate::layers::clip_lines::clip_to_box;
use crate::layers::segments::{Indexed, add_point_quads};

/// The paint of the original vertices or instances at the given indexes,
/// in the order the pieces use them.
fn paint(layer: &str, source: &HeatmapBinders, indexes: &[usize]) -> Option<LayerBinders<HeatmapBinders>> {
    let stride = source.interleaved_vertex_buffer.stride;
    let mut values = Vec::with_capacity(indexes.len() * stride);
    if stride != 0 {
        let data = source.interleaved_vertex_buffer.shared_vertex_vector.data();
        for &i in indexes {
            values.extend_from_slice(data.get(i * stride..(i + 1) * stride)?);
        }
    }
    let result = HeatmapBinders {
        heatmap_radius: source.heatmap_radius.clone(),
        heatmap_weight: source.heatmap_weight.clone(),
        interleaved_vertex_buffer: InterleavedVertexBuffer {
            stride,
            vertex_count: indexes.len(),
            shared_vertex_vector: values.into(),
        },
    };
    Some(LayerBinders::from_layers(vec![(layer.to_owned(), result)]))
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
    pub(super) fn masked(&self, layer: &str, mask: &TileMask) -> Option<Self> {
        let mut result = Self::default();
        let bounds: Vec<_> = mask
            .iter()
            .filter_map(|part| {
                let edge = |x| ((i64::from(x) * i64::from(EXTENT)) >> part.z) as i16;
                let rect = [edge(part.x), edge(part.y), edge(part.x + 1), edge(part.y + 1)];
                (rect[0] < rect[2] && rect[1] < rect[3]).then_some(rect)
            })
            .collect();
        if let Some(binders) = self.paint_property_binders.get(layer) {
            let mut indexes = Vec::new();
            let points = self.centers.iter().step_by(4).enumerate().filter_map(|(i, &[x, y])| {
                if !bounds.iter().any(|&[l, t, r, b]| (l..r).contains(&x) && (t..b).contains(&y)) {
                    return None;
                }
                indexes.extend(i * 4..i * 4 + 4);
                Some(Point::new(x, y))
            });
            let mut triangles = Indexed { indexes: result.triangles.get_mut(), segments: &mut result.segments };
            add_point_quads(result.vertices.get_mut(), &mut triangles, 0.0, points, |a1| HeatmapLayoutVertex { a1 });
            result.paint_property_binders = paint(layer, binders, &indexes)?;
        }
        for shape in &self.shapes {
            if matches!(shape.shape, Shape::Boundary | Shape::Fold) {
                continue;
            }
            let Some(binders) = shape.binders.get(layer) else { continue };
            let mut pieces = ShapeBucket::new(shape.shape, LayerBinders::default());
            let mut indexes = Vec::new();
            let mut edges = ShapeBucket::new(Shape::Boundary, LayerBinders::default());
            let mut edge_indexes = Vec::new();
            for (i, &[a, b, c]) in shape.positions.as_chunks::<3>().0.iter().enumerate() {
                for &rect @ [left, top, right, bottom] in &bounds {
                    if matches!(shape.shape, Shape::Line) {
                        let segment = [a, b].map(|[x, y]| Point::new(x, y));
                        if let Some(clipped) = clip_to_box(segment, left, top, right, bottom) {
                            pieces.segment(clipped);
                        }
                    } else {
                        clip_triangle(&mut pieces, &mut edges, [a, b, c], rect);
                    }
                }
                indexes.resize(pieces.instances.len(), i);
                edge_indexes.resize(edges.instances.len(), i);
            }
            for (mut group, indices) in [(pieces, indexes), (edges, edge_indexes)] {
                if !indices.is_empty() {
                    group.binders = paint(layer, binders, &indices)?;
                    result.shapes.push(group);
                }
            }
        }
        Some(result)
    }
}
