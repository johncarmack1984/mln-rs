use std::fmt::{self, Write as _};
use std::sync::Arc;

use mln_engine::draw::Resources;
use mln_engine::draw::rows::FeatureRows;
use mln_engine::layer::binders::{LayerBinders, PaintBinders as _};
use mln_engine::layer::{
    Bucket as _, BucketGeometry, EvaluatedLayer, Upload, bucket_indexes, bucket_vertices, derived_vertices,
};
use mln_engine::text::atlas::ImagePositions;
use mln_style::conversion::{Convertible, Error as ConversionError};
use mln_style::crs::WorldMapping;
use mln_style::feature::Value;
use mln_style::geometry::FeatureType;
use mln_style::layer::{LayerStyle, convert_layer};
use mln_style::layers::Fill;
use mln_style::layers::fill_layer_properties::FillPaintProperties;
use mln_style::property::evaluated::Evaluated;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::tile_id::CanonicalTileID;
use parking_lot::Mutex;
use tracing_subscriber::layer::{Context, SubscriberExt as _};
use tracing_subscriber::{Layer, Registry};

use super::FillBucket;
use crate::layers::tessellator::Tessellator;
use crate::layers::test_support::{TestFeature, collection, with_resources};

/// A fill bucket whose `fill-color` is the data-driven expression
/// `fill_color`, with one triangle of a feature whose `c` is "red".
fn data_driven_fill_bucket(fill_color: &mln_wire::json::Value) -> FillBucket {
    let json = mln_wire::json!({"type": "fill", "id": "fill", "source": "s", "paint": {"fill-color": fill_color}});
    let mut error = ConversionError::default();
    let layer = convert_layer(crate::registry().style(), &Convertible::from(&json), &mut error)
        .unwrap_or_else(|| panic!("{}", error.message));
    let style = LayerStyle::<Fill>::recover_ref(&**layer.style()).expect("a fill layer");
    let evaluated = FillPaintProperties::<PossiblyEvaluated> {
        fill_color: Evaluated::PerFeature {
            expression: style.paint.fill_color.value.as_expression().expect("an expression").clone(),
            default: FillPaintProperties::default_fill_color(),
        },
        ..FillPaintProperties::<PossiblyEvaluated>::default()
    };
    let properties = Arc::new(EvaluatedLayer::<Fill>::with_paint(
        LayerStyle::recover(layer.style()).unwrap(),
        evaluated,
        crate::registry().layer_type("fill").expect("the fill layer type"),
    ));
    let mut bucket =
        FillBucket::new(LayerBinders::new(&[properties], 5.0), SubdivisionGranularitySetting::none(), false, true, 0.0);

    let polygon = collection(&[&[(0, 0), (0, 1), (1, 1)]]);
    let mut feature = TestFeature::new(FeatureType::Polygon, &polygon);
    feature.properties.insert("c".to_owned(), Value::String("red".to_owned()));
    let canonical = CanonicalTileID::new(0, 0, 0);
    let length = bucket.add_geometry(&polygon, &canonical, &mut Tessellator::default()).unwrap();
    bucket.finish();
    let positions = ImagePositions::default();
    let world = WorldMapping::default();
    bucket.paint_property_binders.populate(
        mln_engine::layer::binders::PopulateContext {
            feature: &feature,
            length,
            index: 0,
            pattern_positions: &positions,
            pattern_dependencies: None,
            canonical: &canonical,
            world: &world,
            formatted_section: &mln_style::expression::Value::Null,
        },
        None,
    );
    bucket
}

/// Uploads `bucket`, keeping its geometry in `geometry`, through `res`.
fn upload(bucket: &mut FillBucket, geometry: &mut BucketGeometry, res: &mut Resources<'_>) {
    bucket.upload(&mut Upload::geometry(geometry, res));
}

#[test]
fn a_fill_bucket_frees_its_cpu_geometry_once_uploaded() {
    let mut bucket = data_driven_fill_bucket(&mln_wire::json!(["to-color", ["get", "c"]]));
    let vertex_count = bucket.row_vertices.len();
    let index_count = bucket.triangles.len();
    assert!(vertex_count > 0 && index_count > 0);

    with_resources(|res| {
        // The bucket's upload moves its data to the context's stores, freeing
        // the CPU vectors on the bucket while preserving counts.
        let mut geometry = BucketGeometry::default();
        upload(&mut bucket, &mut geometry, res);
        let vertices = bucket_vertices(&geometry, &bucket.row_vertices).expect("moved");
        assert!(bucket.row_vertices.is_moved() && bucket.row_vertices.data().is_empty());
        assert_eq!(bucket.row_vertices.len(), vertex_count);
        assert_eq!(vertices.count(), vertex_count);

        let triangles = bucket_indexes(&geometry, &bucket.triangles).expect("moved");
        assert!(bucket.triangles.is_moved() && bucket.triangles.data().is_empty());
        assert_eq!(bucket.triangles.len(), index_count);

        // A second draw over the same bucket shares the stored handles without
        // reading the freed bucket vectors.
        assert_eq!(bucket_vertices(&geometry, &bucket.row_vertices), Some(vertices));
        assert_eq!(bucket_indexes(&geometry, &bucket.triangles), Some(triangles));

        // Data-driven paint values are freed too when nothing can rewrite them.
        let binders = bucket.paint_property_binders.get("fill").unwrap();
        assert!(!binders.depends_on_feature_state());
        let buffer = &binders.interleaved_vertex_buffer;
        assert!(FeatureRows::upload(res, &geometry, buffer).is_some());
        assert_eq!(buffer.shared_vertex_vector.len(), 16);
        assert!(buffer.shared_vertex_vector.is_moved() && buffer.shared_vertex_vector.data().is_empty());
    });
}

/// A fill bucket's upload frees its outline indices from the bucket, and
/// stores the kind that the context's outlines draw: line indexes, or the
/// derived ends of instanced/pulled quads.
#[test]
fn a_fill_bucket_frees_its_outlines_and_stores_the_kind_it_draws() {
    use crate::layers::fill::layer::draws_outline_quads;

    let mut bucket = data_driven_fill_bucket(&mln_wire::json!(["to-color", ["get", "c"]]));
    assert!(!bucket.basic_lines.data().is_empty());
    let segments = bucket.basic_line_segments.len();
    with_resources(|res| {
        let quads = draws_outline_quads(res.caps());
        let mut geometry = BucketGeometry::default();
        upload(&mut bucket, &mut geometry, res);
        assert!(bucket.basic_lines.data().is_empty());
        assert_eq!(bucket.basic_line_segments.len(), segments);
        if quads {
            assert!(derived_vertices(&geometry, &bucket.row_vertices).is_some());
        } else {
            assert!(bucket_indexes(&geometry, &bucket.basic_lines).is_some());
        }
    });
}

#[test]
fn a_fill_bucket_without_outlines_builds_no_outline_geometry() {
    let mut bucket = FillBucket::new(LayerBinders::default(), SubdivisionGranularitySetting::none(), false, false, 0.0);
    let polygon = collection(&[&[(0, 0), (0, 100), (100, 100), (0, 0)]]);
    bucket.add_geometry(&polygon, &CanonicalTileID::new(0, 0, 0), &mut Tessellator::default());
    assert!(bucket.has_data());
    assert!(bucket.basic_lines.is_empty());
    assert_eq!(bucket.basic_line_segments, []);
}

#[test]
fn a_fill_bucket_keeps_the_paint_data_that_feature_state_rewrites() {
    let mut bucket = data_driven_fill_bucket(&mln_wire::json!([
        "to-color",
        ["case", ["boolean", ["feature-state", "hover"], false], "red", "blue"]
    ]));

    with_resources(|res| {
        let mut geometry = BucketGeometry::default();
        upload(&mut bucket, &mut geometry, res);
        let binders = bucket.paint_property_binders.get("fill").unwrap();
        assert!(binders.depends_on_feature_state());
        let buffer = &binders.interleaved_vertex_buffer;
        assert!(FeatureRows::upload(res, &geometry, buffer).is_some());
        assert!(!buffer.shared_vertex_vector.is_moved());
        assert_eq!(buffer.shared_vertex_vector.data().len(), 16);
    });
}

/// Collects the warnings logged while it is the default subscriber, each as
/// its message and then its fields.
#[derive(Clone, Default)]
struct Warnings(Arc<Mutex<Vec<String>>>);

impl<S: tracing::Subscriber> Layer<S> for Warnings {
    fn on_event(&self, event: &tracing::Event<'_>, _cx: Context<'_, S>) {
        struct Line(String, String);
        impl tracing::field::Visit for Line {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
                if field.name() == "message" {
                    let _ = write!(self.0, "{value:?}");
                } else {
                    let _ = write!(self.1, " {}={value:?}", field.name());
                }
            }
        }
        if *event.metadata().level() == tracing::Level::WARN {
            let mut line = Line(String::new(), String::new());
            event.record(&mut line);
            self.0.lock().push(format!("{}{}", line.0, line.1));
        }
    }
}

#[test]
fn a_bucket_warns_once_for_each_layer_that_mixes_sdf_and_rgba_patterns() {
    let warnings = Warnings::default();
    tracing::subscriber::with_default(Registry::default().with(warnings.clone()), || {
        let mut first =
            FillBucket::new(LayerBinders::default(), SubdivisionGranularitySetting::none(), false, true, 0.0);
        first.record_sdf_pattern("sdf", true);
        first.record_sdf_pattern("rgba", false);
        assert!(first.is_sdf_pattern("sdf"));
        assert!(!first.is_sdf_pattern("rgba"));
        assert!(!first.is_sdf_pattern("missing"));

        first.record_sdf_pattern("mixed", true);
        first.record_sdf_pattern("mixed", false);
        first.record_sdf_pattern("mixed", false);
        let mut second =
            FillBucket::new(LayerBinders::default(), SubdivisionGranularitySetting::none(), false, true, 0.0);
        second.record_sdf_pattern("mixed", true);
        second.record_sdf_pattern("mixed", false);
    });
    let mixed = "Cannot mix SDF and non-SDF fill patterns in a layer layer_id=mixed";
    assert_eq!(*warnings.0.lock(), [mixed, mixed]);
}
