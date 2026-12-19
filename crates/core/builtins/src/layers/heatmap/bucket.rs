// As in circle_bucket.rs, the vertices and indices are `GeometryVec`s, which
// a worker fills and the bucket's upload moves into the context's stores,
// which its draws read.

use mln_engine::draw::ground::point_center;
use mln_engine::layer::binders::{LayerBinders, PaintBinders as _, PaintPropertyBinder};
use mln_engine::layer::{Bucket, EvaluatedLayer, GeometryVec, Upload};
use mln_style::constants::EXTENT;
use mln_style::feature::{GeometryCollection, GeometryCoordinate};
use mln_style::geometry::Point;
use mln_style::layers::Heatmap;
use mln_style::layers::heatmap_layer_properties::HeatmapPaintProperties;
use mln_style::property::stage::PossiblyEvaluated;

use super::shape::ShapeBucket;
use crate::layers::segments::{Indexed, SegmentBase, add_point_quads};

mln_engine::paint_property_binders!(
    pub struct HeatmapBinders for HeatmapPaintProperties<PossiblyEvaluated> {
        heatmap_radius: PaintPropertyBinder<f32> => ["radius"],
        heatmap_weight: PaintPropertyBinder<f32> => ["weight"],
    }
);

/// A heatmap layout vertex, also used for the heatmap texture's quad.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct HeatmapLayoutVertex {
    pub(crate) a1: [i16; 2],
}

mln_engine::vertex_attributes!(HeatmapLayoutVertex { a1 => "pos": Short2 });

pub(crate) type HeatmapTextureLayoutVertex = HeatmapLayoutVertex;

#[derive(Clone, Default, mln_wire::Wire)]
pub(crate) struct HeatmapBucket {
    pub(crate) shapes: Vec<ShapeBucket>,
    pub(crate) vertices: GeometryVec<HeatmapLayoutVertex>,
    /// The center of each vertex's point, which the upload keeps before the
    /// vertices move: where the heights of the ground under them are.
    #[wire(skip)]
    pub(crate) centers: Vec<[i16; 2]>,
    pub(crate) triangles: GeometryVec<u16>,
    pub(crate) segments: Vec<SegmentBase>,
    pub(crate) paint_property_binders: LayerBinders<HeatmapBinders>,
}

impl HeatmapBucket {
    #[must_use]
    pub(crate) fn texture_vertex(p: GeometryCoordinate) -> HeatmapTextureLayoutVertex {
        HeatmapLayoutVertex { a1: [p.x, p.y] }
    }

    /// Adds a quad for each point of `geometry` in the tile; points outside
    /// it are left to the tiles they're in.
    pub(crate) fn add_points(&mut self, geometry: &GeometryCollection) {
        let in_tile = |p: &&Point<i16>| (0..EXTENT).contains(&i32::from(p.x)) && (0..EXTENT).contains(&i32::from(p.y));
        let points = geometry.iter().flatten().filter(in_tile).copied();
        let mut triangles = Indexed { indexes: self.triangles.get_mut(), segments: &mut self.segments };
        add_point_quads(self.vertices.get_mut(), &mut triangles, 0.0, points, |a1| HeatmapLayoutVertex { a1 });
    }

    /// How far outside a feature a query for `layer` still hits it, from
    /// the layer's current values and the bucket's statistics of them.
    pub(crate) fn query_radius(&self, layer: &EvaluatedLayer<Heatmap>) -> f32 {
        let max = self
            .paint_property_binders
            .get(&layer.style.id)
            .into_iter()
            .chain(self.shapes.iter().filter_map(|shape| shape.binders.get(&layer.style.id)))
            .filter_map(|binders| binders.heatmap_radius.statistics.max())
            .reduce(f32::max);
        let radius = max.unwrap_or_else(|| {
            layer.paint.heatmap_radius.constant_or(&HeatmapPaintProperties::default_heatmap_radius())
        });
        let min = if self.shapes.is_empty() { 0.0 } else { 1.0 };
        radius.max(min)
    }
}

impl Bucket for HeatmapBucket {
    fn upload(&mut self, up: &mut Upload<'_>) {
        if up.caps().is_some() && !self.vertices.is_moved() {
            self.centers = self.vertices.data().iter().map(|vertex| point_center(vertex.a1)).collect();
        }
        for shapes in &mut self.shapes {
            shapes.upload(up);
        }
        up.vec(&mut self.vertices);
        up.indexes(&mut self.triangles);
        upload_paint(up, &mut self.paint_property_binders);
    }
}

// Clipping a sparse parent can split an instance into several. Keep its
// paint available to copy to those pieces, just as we keep its positions.
pub(super) fn upload_paint(up: &mut Upload<'_>, binders: &mut LayerBinders<HeatmapBinders>) {
    if !up.sparse() {
        up.binders(binders);
        return;
    }
    for binder in binders.values() {
        if !binder.depends_on_feature_state() {
            up.vec(&mut binder.interleaved_vertex_buffer.shared_vertex_vector.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use mln_engine::layer::EvaluatedLayer;
    use mln_engine::layer::binders::{LayerBinders, PopulateContext};
    use mln_engine::text::atlas::ImagePositions;
    use mln_style::conversion::{Convertible, Error as ConversionError};
    use mln_style::crs::WorldMapping;
    use mln_style::feature::Value;
    use mln_style::geometry::FeatureType;
    use mln_style::layer::{LayerStyle, convert_layer};
    use mln_style::layers::Heatmap;
    use mln_style::layers::heatmap_layer_properties::HeatmapPaintProperties;
    use mln_style::property::evaluated::Evaluated;
    use mln_style::property::stage::PossiblyEvaluated;
    use mln_style::tile_id::CanonicalTileID;

    use super::HeatmapBucket;
    use crate::layers::heatmap::shape::{Shape, ShapeBucket};
    use crate::layers::test_support::{TestFeature, collection};

    fn heatmap_layer(radius_json: &serde_json::Value) -> Arc<EvaluatedLayer<Heatmap>> {
        let json = serde_json::json!({
            "type": "heatmap",
            "id": "heat",
            "source": "s",
            "paint": { "heatmap-radius": radius_json },
        });
        let mut error = ConversionError::default();
        let layer = convert_layer(crate::registry().style(), &Convertible::from(&json), &mut error)
            .unwrap_or_else(|| panic!("{}", error.message));
        let style = LayerStyle::<Heatmap>::recover(layer.style()).expect("a heatmap layer");
        let heatmap_radius = match style.paint.heatmap_radius.value.as_expression() {
            Some(expression) => Evaluated::PerFeature {
                expression: expression.clone(),
                default: HeatmapPaintProperties::default_heatmap_radius(),
            },
            None => Evaluated::Constant(
                style
                    .paint
                    .heatmap_radius
                    .value
                    .as_constant()
                    .copied()
                    .unwrap_or_else(HeatmapPaintProperties::default_heatmap_radius),
            ),
        };
        let evaluated = HeatmapPaintProperties::<PossiblyEvaluated> {
            heatmap_radius,
            ..HeatmapPaintProperties::<PossiblyEvaluated>::default()
        };
        Arc::new(EvaluatedLayer::<Heatmap>::with_paint(
            style,
            evaluated,
            crate::registry().layer_type("heatmap").expect("the heatmap layer type"),
        ))
    }

    fn populate_radius(
        binders: &mut LayerBinders<super::HeatmapBinders>,
        index: usize,
        kind: FeatureType,
        radius: f64,
        length: usize,
    ) {
        let (canonical, world, positions) =
            (CanonicalTileID::new(0, 0, 0), WorldMapping::default(), ImagePositions::default());
        let geometry = collection(&[&[(10, 10), (20, 20)]]);
        let mut feature = TestFeature::new(kind, &geometry);
        feature.properties.insert("r".to_owned(), Value::Double(radius));
        binders.populate(
            PopulateContext {
                feature: &feature,
                length,
                index,
                pattern_positions: &positions,
                pattern_dependencies: None,
                canonical: &canonical,
                world: &world,
                formatted_section: &mln_style::expression::Value::Null,
            },
            None,
        );
    }

    #[test]
    fn query_radius_uses_the_largest_radius_across_points_and_shapes() {
        let layer = heatmap_layer(&serde_json::json!(["get", "r"]));
        let mut bucket = HeatmapBucket {
            paint_property_binders: LayerBinders::new(&[Arc::clone(&layer)], 10.0),
            ..HeatmapBucket::default()
        };
        let mut lines = ShapeBucket::new(Shape::Line, LayerBinders::new(&[Arc::clone(&layer)], 10.0));
        populate_radius(&mut bucket.paint_property_binders, 0, FeatureType::Point, 24.0, 4);
        populate_radius(&mut lines.binders, 1, FeatureType::LineString, 48.0, 1);
        bucket.shapes.push(lines);
        assert_eq!(bucket.query_radius(&layer), 48.0);
    }
}
