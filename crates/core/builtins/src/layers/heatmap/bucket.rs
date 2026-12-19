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

use super::shape::{Shape, ShapeBucket};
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

    /// The smallest radius held by populated point/line geometry and populated
    /// polygon geometry in this bucket for `layer_id`, returned as
    /// `(point_or_line, polygon)`. Uses `constant_radius` when the property is
    /// uniform, or each binder's `data_min()` when data-driven. Shape shaders
    /// clamp radius to at least 1 pixel.
    pub(crate) fn min_radius_by_kind(
        &self,
        layer_id: &str,
        constant_radius: Option<f32>,
    ) -> (Option<f32>, Option<f32>) {
        let mut point_or_line = (!self.vertices.is_empty())
            .then(|| {
                constant_radius.or_else(|| {
                    let binders = self.paint_property_binders.get(layer_id)?;
                    binders.heatmap_radius.data_min()
                })
            })
            .flatten();
        let mut polygon: Option<f32> = None;
        for shape in &self.shapes {
            if shape.instances.is_empty() {
                continue;
            }
            let Some(radius) = constant_radius
                .or_else(|| {
                    let binders = shape.binders.get(layer_id)?;
                    binders.heatmap_radius.data_min()
                })
                .map(|radius| radius.max(1.0))
            else {
                continue;
            };
            let slot = match shape.shape {
                Shape::Line => &mut point_or_line,
                Shape::Fill | Shape::Boundary | Shape::Fold => &mut polygon,
            };
            *slot = Some(slot.map_or(radius, |current| current.min(radius)));
        }
        (point_or_line, polygon)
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

    #[test]
    fn min_radius_by_kind_separates_point_line_and_polygon_geometry() {
        let layer = heatmap_layer(&serde_json::json!(["get", "r"]));
        let mut bucket = HeatmapBucket {
            paint_property_binders: LayerBinders::new(&[Arc::clone(&layer)], 10.0),
            ..HeatmapBucket::default()
        };
        bucket.add_points(&collection(&[&[(100, 100)]]));
        populate_radius(&mut bucket.paint_property_binders, 0, FeatureType::Point, 24.0, bucket.vertices.len());

        let mut lines = ShapeBucket::new(Shape::Line, LayerBinders::new(&[Arc::clone(&layer)], 10.0));
        lines.add_lines(&collection(&[&[(100, 100), (200, 200)]]), false, 1, true);
        populate_radius(&mut lines.binders, 1, FeatureType::LineString, 6.0, lines.instances.len());
        bucket.shapes.push(lines);

        let mut fills = ShapeBucket::new(Shape::Fill, LayerBinders::new(&[Arc::clone(&layer)], 10.0));
        let mut edges = ShapeBucket::new(Shape::Boundary, LayerBinders::new(&[Arc::clone(&layer)], 10.0));
        fills.add_polygons(
            &mut edges,
            None,
            &collection(&[&[(100, 100), (200, 100), (200, 200), (100, 200), (100, 100)]]),
            1,
            true,
        );
        populate_radius(&mut fills.binders, 2, FeatureType::Polygon, 10.0, fills.instances.len());
        populate_radius(&mut edges.binders, 2, FeatureType::Polygon, 10.0, edges.instances.len());
        bucket.shapes.push(fills);
        bucket.shapes.push(edges);

        assert_eq!(bucket.min_radius_by_kind(&layer.style.id, None), (Some(6.0), Some(10.0)));
        assert_eq!(bucket.min_radius_by_kind(&layer.style.id, Some(18.0)), (Some(18.0), Some(18.0)));
    }

    #[test]
    fn min_radius_by_kind_floors_shape_radius_at_one_and_ignores_empty_groups() {
        let layer = heatmap_layer(&serde_json::json!(["get", "r"]));
        let mut bucket = HeatmapBucket {
            paint_property_binders: LayerBinders::new(&[Arc::clone(&layer)], 10.0),
            ..HeatmapBucket::default()
        };
        // Empty point vertices: its binder should not contribute.
        populate_radius(&mut bucket.paint_property_binders, 0, FeatureType::Point, 0.25, 0);

        let mut lines = ShapeBucket::new(Shape::Line, LayerBinders::new(&[Arc::clone(&layer)], 10.0));
        lines.add_lines(&collection(&[&[(100, 100), (200, 200)]]), false, 1, true);
        populate_radius(&mut lines.binders, 1, FeatureType::LineString, 0.25, lines.instances.len());
        bucket.shapes.push(lines);

        // An empty shape bucket must also be ignored.
        let mut empty_shape = ShapeBucket::new(Shape::Fill, LayerBinders::new(&[Arc::clone(&layer)], 10.0));
        populate_radius(&mut empty_shape.binders, 2, FeatureType::Polygon, 0.1, 0);
        bucket.shapes.push(empty_shape);

        assert_eq!(bucket.min_radius_by_kind(&layer.style.id, None), (Some(1.0), None));
    }

    #[test]
    fn min_radius_by_kind_is_none_for_constant_binder_without_override_and_tracks_composite_zoom_stops() {
        let constant_layer = heatmap_layer(&serde_json::json!(12));
        let mut constant_bucket = HeatmapBucket {
            paint_property_binders: LayerBinders::new(&[Arc::clone(&constant_layer)], 10.0),
            ..HeatmapBucket::default()
        };
        constant_bucket.add_points(&collection(&[&[(100, 100)]]));
        populate_radius(
            &mut constant_bucket.paint_property_binders,
            0,
            FeatureType::Point,
            12.0,
            constant_bucket.vertices.len(),
        );
        assert_eq!(constant_bucket.min_radius_by_kind(&constant_layer.style.id, None), (None, None));
        assert_eq!(constant_bucket.min_radius_by_kind(&constant_layer.style.id, Some(12.0)), (Some(12.0), None));

        let composite_layer = heatmap_layer(&serde_json::json!([
            "interpolate",
            ["linear"],
            ["zoom"],
            10,
            ["get", "r"],
            11,
            ["*", ["get", "r"], 2]
        ]));
        let mut composite_bucket = HeatmapBucket {
            paint_property_binders: LayerBinders::new(&[Arc::clone(&composite_layer)], 10.0),
            ..HeatmapBucket::default()
        };
        composite_bucket.add_points(&collection(&[&[(100, 100)]]));
        populate_radius(
            &mut composite_bucket.paint_property_binders,
            0,
            FeatureType::Point,
            5.0,
            composite_bucket.vertices.len(),
        );
        assert_eq!(composite_bucket.min_radius_by_kind(&composite_layer.style.id, None), (Some(5.0), None));
    }

    #[test]
    fn layout_skips_out_of_tile_features_when_recording_min_radius() {
        use geo_types::Geometry;
        use mln_engine::bench::TileLayout;
        use mln_engine::tile::TileData;
        use mln_style::Style;
        use mln_style::feature::{Feature, Identifier, PropertyMap};

        let style = serde_json::json!({
            "version": 8,
            "sources": { "source": { "type": "vector", "tiles": ["tiles"] } },
            "layers": [{
                "id": "heat",
                "type": "heatmap",
                "source": "source",
                "paint": { "heatmap-radius": ["get", "r"] }
            }]
        });
        let registry = crate::registry();
        let style = Style::from_json(registry.style(), &style.to_string()).expect("valid style");
        let features = vec![
            // Outside [0, EXTENT) so no point quad is emitted.
            Feature {
                geometry: Some(Geometry::Point(geo_types::Point::new(-100, 100))),
                properties: Arc::new(PropertyMap::from_iter([("r".to_owned(), Value::Double(1.0))])),
                id: Identifier::Null,
            },
            // Inside the tile with radius 24.
            Feature {
                geometry: Some(Geometry::Point(geo_types::Point::new(100, 100))),
                properties: Arc::new(PropertyMap::from_iter([("r".to_owned(), Value::Double(24.0))])),
                id: Identifier::Null,
            },
        ];
        let data = TileData::Features(Arc::new(features));
        let layout =
            TileLayout::new(&registry, &style, "source", |_| true, (0, 0, 0), &data, |_| None).expect("layout");
        let laid_out = layout.run(data).expect("buckets");
        let bucket = laid_out.bucket::<HeatmapBucket>("heat").expect("heatmap bucket");
        assert_eq!(bucket.min_radius_by_kind("heat", None), (Some(24.0), None));
    }
}
