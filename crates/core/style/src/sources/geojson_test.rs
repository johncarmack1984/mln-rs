use super::*;
use crate::source::convert_source;
use crate::tests::util::parse_json;
use crate::{Style, StyleRegistry};

fn synchronous(source: &Source) -> bool {
    SourceData::<GeoJsonSourceType>::recover(source).expect("a GeoJSON source").options.synchronous_update
}

/// The override replaces the `synchronousUpdate` option in later versions of
/// the source only, and setting the mode the source has changes nothing.
#[test]
fn the_synchronous_override_replaces_the_option() {
    let mut style = Style::new(StyleRegistry::with_builtins());
    let options = GeoJSONOptions { synchronous_update: true, ..GeoJSONOptions::default() };
    style.apply(Edit::AddSource(geojson_source("source", Arc::new(options)))).unwrap();
    assert!(synchronous(style.source("source").unwrap()));

    let published = style.source("source").unwrap().clone();
    style.apply(GeoJsonSourceType::set_synchronous("source", false)).unwrap();
    assert!(!synchronous(style.source("source").unwrap()));
    assert!(synchronous(&published));

    let before = style.clone();
    style.apply(GeoJsonSourceType::set_synchronous("source", false)).unwrap();
    assert!(before.is_same_version(&style));

    style.apply(GeoJsonSourceType::set_synchronous("source", true)).unwrap();
    assert!(synchronous(style.source("source").unwrap()));
}

/// GeoJSON that the style gives converts with the style, and whatever it
/// holds fails only the source, as it loads.
#[test]
fn inline_data_that_isnt_geojson_fails_only_the_source() {
    let inline = |json: &str| {
        let mut error = crate::conversion::Error::default();
        let value = parse_json(json);
        let source = convert_source(&Convertible::from(&value), &mut error, "source", &StyleRegistry::with_builtins())
            .unwrap_or_else(|| panic!("{json}: {}", error.message));
        let options = &SourceData::<GeoJsonSourceType>::recover(&source).unwrap().options;
        let Some(GeoJsonInput::Inline(inline)) = &options.input else { panic!("{json}: no inline data") };
        Arc::clone(inline)
    };
    assert!(inline(r#"{"type": "geojson", "data": {"type": "Point", "coordinates": [1, 2]}}"#).is_ok());
    assert!(inline(r#"{"type": "geojson", "data": {"type": "Nothing"}}"#).is_err());
    // A clustered line is GeoJSON, which fails to cluster as it loads.
    let clustered_line = inline(
        r#"{"type": "geojson", "cluster": true, "data": {"type": "Feature", "properties": {},
            "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}}}"#,
    );
    assert!(clustered_line.is_ok());
}

#[test]
fn filtering_keeps_heights_with_their_feature_before_numbering() {
    let filter = crate::filter::convert_filter(
        &Convertible::from(&parse_json(r#"["==", ["id"], 5]"#)),
        &Functions::with_builtins(),
        &mut ConversionError::default(),
    )
    .unwrap();
    let options = GeoJSONOptions { filter: Some(filter), generate_id: true, ..Default::default() };
    let data: GeoJson = r#"{"type":"FeatureCollection","features":[
        {"type":"Feature","id":4,"geometry":{"type":"Point","coordinates":[0,0,50]}},
        {"type":"Feature","id":5,"geometry":{"type":"MultiLineString","coordinates":[
            [[1,2,-3],[1,2],[2,3,4,5]], [[3,3,6],[4,3,1e50]]
        ]}}
    ]}"#
    .parse()
    .unwrap();
    let flat = SourceFeatures::new(data.clone(), &options);
    let raised = SourceFeatures::new(data, &GeoJSONOptions { height_mode: Some(HeightMode::Ground), ..options });
    assert_eq!(flat.features(), raised.features());
    assert_eq!(flat.heights(), None);
    assert_eq!(raised.features()[0].id, Identifier::Uint(0));
    assert_eq!(raised.heights().unwrap(), &[Heights { mode: HeightMode::Ground, meters: vec![-3., 0., 4., 6., 0.] }]);
}

#[test]
fn heights_follow_the_parallel_across_the_longitude_wrap() {
    let data = r#"{"type":"GeometryCollection","geometries":[
        {"type":"Point","coordinates":[0,95,100]},
        {"type":"LineString","coordinates":[[0,89,-10],[390,89,20]]}
    ]}"#
    .parse()
    .unwrap();
    let projected =
        SourceFeatures::new(data, &GeoJSONOptions { height_mode: Some(HeightMode::Absolute), ..Default::default() })
            .into_world(&crate::crs::MERCATOR);
    assert_eq!(projected.heights().unwrap()[0].meters, [-10., 0., 10., 20.]);
}
