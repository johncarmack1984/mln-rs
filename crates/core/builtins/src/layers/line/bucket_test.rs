use std::sync::Arc;

use mln_engine::layer::binders::{LayerBinders, PopulateContext};
use mln_engine::layer::{Bucket as _, BucketGeometry, EvaluatedLayer, Upload, bucket_indexes};
use mln_engine::text::atlas::ImagePositions;
use mln_engine::tile::OverscaledTileID;
use mln_style::conversion::{Convertible, Error as ConversionError};
use mln_style::crs::WorldMapping;
use mln_style::feature::Value;
use mln_style::geometry::FeatureType;
use mln_style::layer::{LayerStyle, convert_layer};
use mln_style::layers::Line;
use mln_style::layers::line_layer_properties::{LineLayoutProperties, LinePaintProperties};
use mln_style::property::evaluated::Evaluated;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::tile_id::CanonicalTileID;

use super::LineBucket;
use crate::layers::tessellator::Tessellator;
use crate::layers::test_support::{TestFeature, collection, with_resources};

/// A line bucket of a tile at zoom 10 with each line of `features`.
fn line_bucket(features: &[(FeatureType, &[(i16, i16)])]) -> LineBucket {
    let tile = OverscaledTileID::new(10, 0, CanonicalTileID::new(10, 0, 0));
    let layout = LineLayoutProperties::<PossiblyEvaluated>::default();
    let mut bucket =
        LineBucket::new(layout, LayerBinders::default(), tile, SubdivisionGranularitySetting::none(), false);
    for &(kind, line) in features {
        let geometry = collection(&[line]);
        add_feature(&mut bucket, &TestFeature::new(kind, &geometry));
    }
    bucket
}

fn add_feature(bucket: &mut LineBucket, feature: &TestFeature) {
    let canonical = CanonicalTileID::new(0, 0, 0);
    let world = WorldMapping::default();
    bucket.add_geometry(&feature.geometry, feature, &canonical, &world, &mut Tessellator::default());
}

#[test]
fn a_line_bucket_with_a_clipped_line_has_progress_for_every_vertex() {
    let (half, other_half) = (Some((0.0, 0.5)), Some((0.5, 1.0)));
    // The parts of their whole lines that the features' lines are, from and
    // to a fraction of its length, and the rows of the ramp they make.
    let cases = [
        (&[None, None][..], &[][..]),
        (&[None, half], &[(0.0, 0.5)]),
        (&[half, None], &[(0.0, 0.5)]),
        // Lines of the same part of a whole line share a row.
        (&[half, half, other_half], &[(0.0, 0.5), (0.5, 1.0)]),
        // A part that ends before it starts isn't one.
        (&[Some((0.5, 0.0))], &[]),
    ];
    for (clips, rows) in cases {
        let tile = OverscaledTileID::new(10, 0, CanonicalTileID::new(10, 0, 0));
        let layout = LineLayoutProperties::<PossiblyEvaluated>::default();
        let mut bucket =
            LineBucket::new(layout, LayerBinders::default(), tile, SubdivisionGranularitySetting::none(), false);
        for clip in clips {
            let mut feature = TestFeature::new(FeatureType::LineString, &collection(&[&[(0, 0), (100, 0)]]));
            if let Some((start, end)) = *clip {
                feature.properties.insert("mapbox_clip_start".to_owned(), Value::Double(start));
                feature.properties.insert("mapbox_clip_end".to_owned(), Value::Double(end));
            }
            add_feature(&mut bucket, &feature);
        }
        assert_eq!(bucket.clips, rows, "{clips:?}");
        let progress = if rows.is_empty() { 0 } else { bucket.mesh.len() };
        assert_eq!(bucket.progress.len(), progress, "{clips:?}");
    }
}

#[test]
fn a_line_bucket_skips_lines_too_short_to_draw() {
    assert!(!line_bucket(&[(FeatureType::Point, &[(0, 0)])]).has_data());
    assert!(!line_bucket(&[(FeatureType::LineString, &[(0, 0)])]).has_data());
    assert!(!line_bucket(&[(FeatureType::Polygon, &[(0, 0), (1, 1)])]).has_data());
    assert!(line_bucket(&[(FeatureType::LineString, &[(0, 0), (1, 1)])]).has_data());
}

#[test]
fn static_heights_move_to_the_tiles_shared_geometry() {
    use mln_engine::layer::derived_vertices;
    use mln_style::feature::Heights;
    use mln_style::types::HeightMode;

    let mut bucket = line_bucket(&[]);
    let mut line = collection(&[&[(10, 20), (30, 40)]]);
    line.set_heights(Arc::new(Heights { mode: HeightMode::Absolute, meters: vec![10.0, 20.0] })).unwrap();
    add_feature(&mut bucket, &TestFeature::new(FeatureType::LineString, &line));
    with_resources(|res| {
        let mut geometry = BucketGeometry::default();
        bucket.upload(&mut Upload::geometry(&mut geometry, res));
        let super::LineMesh::Map { positions, .. } = &bucket.mesh else { panic!("map-aligned line") };
        assert!(positions.is_moved());
        assert!(derived_vertices(&geometry, positions).is_some());
    });
}

#[test]
fn line_draws_build_from_the_counts_of_freed_indexes() {
    let mut bucket = line_bucket(&[(FeatureType::LineString, &[(0, 0), (100, 100), (200, 0)])]);
    let index_count = bucket.triangles.len();
    with_resources(|res| {
        let mut geometry = BucketGeometry::default();
        bucket.upload(&mut Upload::geometry(&mut geometry, res));

        // Moving the indexes frees the bucket's CPU vector while keeping its
        // count so a layer rebuilding its draws shares the stored handle.
        assert!(bucket.triangles.is_moved() && bucket.triangles.data().is_empty());
        assert_eq!(bucket.triangles.len(), index_count);
        let triangles = bucket_indexes(&geometry, &bucket.triangles).expect("moved");
        assert_eq!(bucket_indexes(&geometry, &bucket.triangles), Some(triangles));
    });
}

/// The values of a line layer whose `line-offset` is its features' `offset`.
fn layer_offset_by_feature() -> Arc<EvaluatedLayer<Line>> {
    let json = mln_wire::json!({
        "type": "line", "id": "line", "source": "s", "paint": {"line-offset": ["get", "offset"]},
    });
    let mut error = ConversionError::default();
    let layer = convert_layer(crate::registry().style(), &Convertible::from(&json), &mut error)
        .unwrap_or_else(|| panic!("{}", error.message));
    let style = LayerStyle::<Line>::recover_ref(&**layer.style()).expect("a line layer");
    let evaluated = LinePaintProperties::<PossiblyEvaluated> {
        line_offset: Evaluated::PerFeature {
            expression: style.paint.line_offset.value.as_expression().expect("an expression").clone(),
            default: LinePaintProperties::default_line_offset(),
        },
        ..LinePaintProperties::<PossiblyEvaluated>::default()
    };
    Arc::new(EvaluatedLayer::<Line>::with_paint(
        LayerStyle::recover(layer.style()).unwrap(),
        evaluated,
        crate::registry().layer_type("line").expect("the line layer type"),
    ))
}

#[test]
fn a_query_reaches_the_lines_offset_farthest_either_way() {
    let layer = layer_offset_by_feature();
    let tile = OverscaledTileID::new(10, 0, CanonicalTileID::new(10, 0, 0));
    let layout = LineLayoutProperties::<PossiblyEvaluated>::default();
    let binders = LayerBinders::new(&[Arc::clone(&layer)], 10.0);
    let mut bucket = LineBucket::new(layout, binders, tile, SubdivisionGranularitySetting::none(), false);
    let (canonical, world, positions) =
        (CanonicalTileID::new(0, 0, 0), WorldMapping::default(), ImagePositions::default());
    for (index, offset) in [-10.0, 2.0].into_iter().enumerate() {
        let mut feature = TestFeature::new(FeatureType::LineString, &collection(&[&[(0, 0), (100, 0)]]));
        feature.properties.insert("offset".to_owned(), Value::Double(offset));
        add_feature(&mut bucket, &feature);
        bucket.paint_property_binders.populate(
            PopulateContext {
                feature: &feature,
                length: bucket.mesh.len(),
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
    // These values have no width or translation: the radius is the offset's.
    assert_eq!(bucket.query_radius(&layer), 10.0);
}
