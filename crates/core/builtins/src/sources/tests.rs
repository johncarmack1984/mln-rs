//! How the source types' sources load: what they describe their fetched
//! data and the style's GeoJSON as, and what they report. `mln-rs`'s
//! integration tests cover how their tiles load.

use std::sync::Arc;

use mln_engine::query::FeatureExtensionValue;
use mln_engine::source::{Described, Fetch, Load, SourceType};
use mln_style::conversion::{Convertible, Error};
use mln_style::error::ErrorKind;
use mln_style::feature::{Feature, Identifier, PropertyMap, Value};
use mln_style::source::{SourceData, convert_source};
use mln_style::sources::geojson::{GeoJSONOptions, GeoJsonSourceType};
use mln_style::sources::tileset::{TilesetSourceType, VectorKind, vector_source};
use mln_style::tileset::PartialTileset;
use mln_style::{Edit, Source, Style};
use rstest::rstest;

use crate::registry;
use crate::sources::geojson::{GeoJSONData, create_geojson_data, geojson_data, set_data};
use crate::sources::{GeoJsonSource, VectorSource};

/// What the source type `T` describes `data` as, for a source of `options`
/// on a Mercator map: a fetched resource, or `None` for what it makes of the
/// options alone.
fn describe<T: SourceType>(
    options: &mln_engine::source::OptionsOf<T>,
    data: Option<&[u8]>,
) -> Described<T::Description> {
    let (sender, receiver) = std::sync::mpsc::channel();
    T::describe(
        options,
        &mln_style::crs::WorldMapping::default(),
        data.map(|data| Arc::new(data.to_vec())),
        Box::new(move |described| {
            let _ = sender.send(described);
        }),
    );
    receiver.recv().expect("an answer")
}

/// The options of `source`, a GeoJSON source.
fn geojson_options(source: &Source) -> &mln_style::sources::geojson::GeoJsonSourceOptions {
    &SourceData::<GeoJsonSourceType>::recover(source).expect("a GeoJSON source").options
}

/// `source`, a GeoJSON source, with the description `data` gives it.
fn described_geojson(source: &Source, data: Option<&[u8]>) -> Source {
    let description = describe::<GeoJsonSource>(geojson_options(source), data).unwrap_or_else(|e| panic!("{e}"));
    source.with_description(description.map(|data| -> mln_style::source::ErasedDescription { Arc::new(data) }))
}

fn style_with(source: Source) -> Style {
    let mut style = Style::new(Arc::clone(registry().style()));
    style.apply(Edit::AddSource(source)).unwrap();
    style
}

/// The source the style JSON `json` converts to.
fn converted_source(json: &str) -> Result<Source, String> {
    let value: mln_wire::json::Value = mln_wire::json::parse_str(json).expect("JSON");
    let mut error = Error::default();
    convert_source(&Convertible::from(&value), &mut error, "source", registry().style()).ok_or(error.message)
}

// A vector source with a URL fetches its TileJSON, and a TileJSON that
// isn't JSON fails it with the parser's message.
#[test]
fn a_corrupt_tilejson_fails_the_vector_source() {
    let source = vector_source("source", Some("url".to_owned()), PartialTileset::default());
    let data = SourceData::<TilesetSourceType<VectorKind>>::recover(&source).unwrap();
    let Load::Fetch(fetch) = VectorSource::load(data) else { panic!("a TileJSON to fetch") };
    assert_eq!(Fetch::Source("url".to_owned()), fetch);
    let error = describe::<VectorSource>(&data.options, Some(b"CORRUPTED")).expect_err("an error");
    assert_eq!("expected value at byte 0", error.to_string());
}

// A vector source's TileJSON gives it its tileset, which changes its metadata.
#[test]
fn a_tilejson_describes_a_vector_source() {
    let source = vector_source("source", Some("url".to_owned()), PartialTileset::default());
    let data = SourceData::<TilesetSourceType<VectorKind>>::recover(&source).unwrap();
    let tileset = describe::<VectorSource>(&data.options, Some(br#"{"tiles": ["tiles"], "attribution": "a"}"#))
        .unwrap()
        .expect("a tileset");
    assert_eq!(vec!["tiles".to_owned()], tileset.tiles);
    assert!(VectorSource::metadata_changed(None, Some(&tileset)));
    assert!(!VectorSource::metadata_changed(Some(&tileset), Some(&tileset.clone())));

    let source = source.with_description(Some(Arc::new(tileset)));
    assert_eq!(Some("a".to_owned()), registry().source_attribution(&source));
}

// An inline tileset is the source's description, known without a fetch.
#[test]
fn an_inline_tileset_is_ready() {
    let source = converted_source(r#"{"type": "vector", "tiles": ["tiles"], "sparse": true}"#).unwrap();
    let data = SourceData::<TilesetSourceType<VectorKind>>::recover(&source).unwrap();
    let Load::Ready(tileset) = VectorSource::load(data) else { panic!("an inline tileset") };
    assert!(tileset.sparse);
    assert_eq!(vec!["tiles".to_owned()], tileset.tiles);
}

// The style's attribution stays through data the API sets and data fetched
// from a URL.
#[test]
fn a_geojson_source_keeps_the_styles_attribution() {
    let source = converted_source(
        r#"{"type": "geojson", "attribution": "Fixture data", "data": {"type": "FeatureCollection", "features": []}}"#,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(Some("Fixture data".to_owned()), registry().source_attribution(&source));

    let mut style = style_with(source);
    let data = create_geojson_data(r#"{"type": "Point", "coordinates": [1.1, 1.1]}"#.parse().unwrap(), &{
        GeoJSONOptions::default_options()
    });
    style.apply(set_data("source", Some(data.unwrap()))).unwrap();
    assert_eq!(Some("Fixture data".to_owned()), registry().source_attribution(style.source("source").unwrap()));

    style.apply(GeoJsonSourceType::set_url("source", "url")).unwrap();
    let source =
        described_geojson(style.source("source").unwrap(), Some(br#"{"type": "Point", "coordinates": [2.2, 2.2]}"#));
    assert!(geojson_data(&source).is_some());
    assert_eq!(Some("Fixture data".to_owned()), registry().source_attribution(&source));
}

// The style's GeoJSON is indexed as the source loads, from its options
// alone.
#[test]
fn inline_geojson_describes_its_source() {
    let source = converted_source(r#"{"type": "geojson", "data": {"type": "Point", "coordinates": [1, 2]}}"#).unwrap();
    let data = SourceData::<GeoJsonSourceType>::recover(&source).unwrap();
    assert!(matches!(GeoJsonSource::load(data), Load::Describe));
    let source = described_geojson(&source, None);
    let features =
        geojson_data(&source).expect("the GeoJSON's data").tile(&mln_style::tile_id::CanonicalTileID::new(0, 0, 0));
    assert_eq!(1, features.len());
}

// GeoJSON, fetched or in the style, that doesn't parse, convert or index
// fails the source, which loads empty, rather than the style.
#[rstest]
#[case::fetched_data_that_is_not_json(r#"{"type": "geojson", "data": "url"}"#, Some(&b"not json"[..]))]
#[case::data_of_no_geojson_type(r#"{"type": "geojson", "data": {"type": "Nothing"}}"#, None)]
#[case::a_clustered_line(
    r#"{"type": "geojson", "cluster": true, "data": {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}}]}}"#,
    None,
)]
fn geojson_that_does_not_parse_or_index_describes_no_data(#[case] json: &str, #[case] fetched: Option<&[u8]>) {
    let source = converted_source(json).unwrap();
    let style = style_with(source);
    let source = style.source("source").unwrap();
    assert!(matches!(describe::<GeoJsonSource>(geojson_options(source), fetched), Ok(None)));
}

// Data that the API gives replaces the style's GeoJSON, which no longer
// loads.
#[test]
fn set_data_replaces_inline_geojson() {
    let source = converted_source(r#"{"type": "geojson", "data": {"type": "Point", "coordinates": [1, 2]}}"#).unwrap();
    let mut style = style_with(source);
    let data: Arc<dyn GeoJSONData> = create_geojson_data(
        r#"{"type": "Point", "coordinates": [3, 4]}"#.parse().unwrap(),
        &GeoJSONOptions::default_options(),
    )
    .unwrap();
    style.apply(set_data("source", Some(Arc::clone(&data)))).unwrap();
    let source = style.source("source").unwrap();
    assert!(geojson_options(source).input.is_none());
    assert!(matches!(GeoJsonSource::load(SourceData::<GeoJsonSourceType>::recover(source).unwrap()), Load::Done));
    assert!(Arc::ptr_eq(&data, geojson_data(source).unwrap()));
}

/// The ids of the features of `geojson`'s tile 0/0/0, built with `options`.
fn tile_ids(geojson: &str, options: GeoJSONOptions) -> Vec<Identifier> {
    let data = create_geojson_data(geojson.parse().unwrap(), &Arc::new(options)).unwrap();
    let mut ids: Vec<_> = data
        .tile(&mln_style::tile_id::CanonicalTileID::new(0, 0, 0))
        .iter()
        .map(|feature| feature.id.clone())
        .collect();
    ids.sort_by_key(|id| format!("{id:?}"));
    ids
}

// `generateId` numbers the features in order, in place of their ids, and
// `promoteId` gives them the values of its property instead.
#[test]
fn geojson_features_take_generated_or_promoted_ids() {
    let point = |id: &str, foo: &str| {
        format!(
            r#"{{"type": "Feature", "id": {id}, "properties": {{"foo": {foo}}}, "geometry": {{"type": "Point", "coordinates": [0, 0]}}}}"#
        )
    };
    let features = [point("7", r#""a""#), point(r#""x""#, "true"), point("9", "1.5"), point("10", "{}")];
    let geojson = format!(r#"{{"type": "FeatureCollection", "features": [{}]}}"#, features.join(","));
    let options = GeoJSONOptions::default;
    assert_eq!(
        [Identifier::Uint(0), Identifier::Uint(1), Identifier::Uint(2), Identifier::Uint(3)],
        *tile_ids(&geojson, GeoJSONOptions { generate_id: true, ..options() })
    );
    let promote_id = Some("foo".to_owned());
    for generate_id in [false, true] {
        assert_eq!(
            [Identifier::Double(1.5), Identifier::Null, Identifier::String("a".to_owned()), Identifier::Uint(1)],
            *tile_ids(&geojson, GeoJSONOptions { generate_id, promote_id: promote_id.clone(), ..options() }),
            "promoteId wins over generateId: {generate_id}"
        );
    }
}

// A clustered source's clusters don't take the ids that `generateId` gives
// its points: here the cluster of points 0 and 1 at zoom 1 has the
// `cluster_id` 2, the id of point 2. Points with promoted ids leave the
// clusters their own.
#[test]
fn generated_ids_leave_clusters_ids_of_their_own() {
    let point = |lng: f64| {
        format!(
            r#"{{"type": "Feature", "properties": {{}}, "geometry": {{"type": "Point", "coordinates": [{lng}, 10]}}}}"#
        )
    };
    let geojson =
        format!(r#"{{"type": "FeatureCollection", "features": [{}, {}, {}]}}"#, point(10.0), point(10.01), point(80.0));
    let tile = |promote_id: Option<&str>| {
        let options = GeoJSONOptions {
            cluster: true,
            cluster_max_zoom: 1,
            generate_id: true,
            promote_id: promote_id.map(str::to_owned),
            ..GeoJSONOptions::default()
        };
        let data = create_geojson_data(geojson.parse().unwrap(), &Arc::new(options)).unwrap();
        data.tile(&mln_style::tile_id::CanonicalTileID::new(1, 1, 0))
    };
    let cluster_id = |features: &[Feature<i16, Arc<PropertyMap>>]| {
        let cluster = features.iter().find(|feature| feature.properties.contains_key("cluster")).expect("a cluster");
        (cluster.properties.get("cluster_id").cloned(), cluster.id.clone())
    };
    let generated = tile(None);
    assert_eq!((Some(Value::Uint(2)), Identifier::Uint(5)), cluster_id(&generated));
    let point = generated.iter().find(|feature| !feature.properties.contains_key("cluster")).expect("a point");
    assert_eq!(Identifier::Uint(2), point.id);
    assert_eq!((Some(Value::Uint(2)), Identifier::Uint(2)), cluster_id(&tile(Some("name"))));
}

// A source's filter drops the features that fail it, at zoom 0, before
// `generateId` numbers the rest; a lone feature, too.
#[test]
fn geojson_filter_drops_features_before_they_take_ids() {
    let source = converted_source(
        r#"{"type": "geojson", "data": "url", "generateId": true, "filter": [">", ["get", "n"], ["zoom"]]}"#,
    )
    .unwrap();
    let options = || (*geojson_options(&source).options).clone();
    let point = |n: u32| {
        format!(
            r#"{{"type": "Feature", "properties": {{"n": {n}}}, "geometry": {{"type": "Point", "coordinates": [0, 0]}}}}"#
        )
    };
    let features = [point(0), point(1), point(0), point(2)];
    let geojson = format!(r#"{{"type": "FeatureCollection", "features": [{}]}}"#, features.join(","));
    assert_eq!([Identifier::Uint(0), Identifier::Uint(1)], *tile_ids(&geojson, options()));
    assert_eq!(Vec::<Identifier>::new(), tile_ids(&point(0), options()));
    assert_eq!([Identifier::Uint(0)], *tile_ids(&point(1), options()));
}

#[test]
fn unclustered_geojson_answers_cluster_queries_with_null() {
    let point = r#"{"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [0, 0]}}"#;
    let feature = mln_engine::tile::feature::Feature {
        properties: PropertyMap::from_iter([("cluster_id".to_owned(), Value::Uint(1))]),
        ..Default::default()
    };
    for json in [
        format!(r#"{{"type": "geojson", "data": {{"type": "FeatureCollection", "features": [{point}]}}}}"#),
        format!(r#"{{"type": "geojson", "cluster": true, "data": {point}}}"#),
        r#"{"type": "geojson", "cluster": true, "data": {"type": "FeatureCollection", "features": []}}"#.to_owned(),
    ] {
        let source = described_geojson(&converted_source(&json).unwrap(), None);
        assert!(geojson_data(&source).expect("data").clusters().is_none(), "{json}");
        for field in ["children", "leaves", "expansion-zoom"] {
            let value = GeoJsonSource::query_feature_extension(&source, &feature, "supercluster", field, None);
            assert_eq!(Ok(FeatureExtensionValue::default()), value, "{json} {field}");
        }
    }
}

#[test]
fn a_cluster_id_above_u32_is_an_unknown_cluster() {
    let point = r#"{"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [0, 0]}}"#;
    let json = format!(
        r#"{{"type": "geojson", "cluster": true, "data": {{"type": "FeatureCollection", "features": [{point}, {point}]}}}}"#
    );
    let source = described_geojson(&converted_source(&json).unwrap(), None);
    let tile = geojson_data(&source).expect("data").tile(&mln_style::tile_id::CanonicalTileID::new(0, 0, 0));
    let [cluster] = &tile[..] else { panic!("one cluster: {tile:?}") };
    let Some(Value::Uint(id)) = cluster.properties.get("cluster_id") else { panic!("a cluster ID") };
    let query = |id: u64| {
        let feature = mln_engine::tile::feature::Feature {
            properties: PropertyMap::from_iter([("cluster_id".to_owned(), Value::Uint(id))]),
            ..Default::default()
        };
        ["children", "leaves", "expansion-zoom"]
            .map(|field| GeoJsonSource::query_feature_extension(&source, &feature, "supercluster", field, None))
    };
    for value in query(*id) {
        assert!(value.is_ok(), "{value:?}");
    }
    for value in query(u64::from(u32::MAX) - 1).iter().chain(&query(*id + (1 << 32))) {
        assert_eq!(Err(ErrorKind::NotFound), value.as_ref().map_err(mln_style::error::Error::kind), "{value:?}");
    }
}

/// A source serializes as style JSON that converts back to it, with the
/// defaults that its type fills in.
#[rstest]
#[case::a_raster_source_with_a_url(
    r#"{"type": "raster", "url": "fixture://tiles.json", "volatile": true}"#,
    r#"{"type": "raster", "url": "fixture://tiles.json", "tileSize": 512, "volatile": true}"#
)]
#[case::an_inline_raster_dem_source(
    r#"{"type": "raster-dem", "attribution": "Fixture tiles", "tiles": ["fixture://a/{z}/{x}/{y}.png"], "encoding": "custom", "redFactor": 2, "greenFactor": 3, "blueFactor": 4, "baseShift": 5}"#,
    r#"{"type": "raster-dem", "tiles": ["fixture://a/{z}/{x}/{y}.png"], "attribution": "Fixture tiles", "encoding": "custom", "redFactor": 2.0, "greenFactor": 3.0, "blueFactor": 4.0, "baseShift": 5.0, "tileSize": 512}"#
)]
fn a_source_serializes_as_its_style_json(#[case] json: &str, #[case] expected: &str) {
    let source = converted_source(json).unwrap();
    let expected: mln_wire::json::Value = mln_wire::json::parse_str(expected).unwrap();
    assert_eq!(source.serialize(), expected);
    assert_eq!(converted_source(&expected.to_string()).unwrap().serialize(), expected);
}

/// A GeoJSON source serializes its options as JSON that adds a source of the
/// same options, and its data only when it loads it from a URL, so that
/// reading a source never copies its GeoJSON.
#[test]
fn a_geojson_source_serializes_its_options_and_only_a_url_for_data() {
    let clustered = converted_source(
        r#"{"type": "geojson", "data": {"type": "FeatureCollection", "features": []}, "minzoom": 3, "maxzoom": 12, "buffer": 64, "tolerance": 0.5, "cluster": true, "clusterRadius": 40, "clusterMaxZoom": 10, "clusterMinPoints": 3, "clusterProperties": {"total": ["+", ["get", "weight"]]}, "attribution": "Fixture data"}"#,
    )
    .unwrap();
    let json = clustered.serialize();
    assert_eq!((&json["minzoom"], &json["maxzoom"], &json["clusterMinPoints"]), (&3.into(), &12.into(), &3.into()));
    assert!(json["clusterProperties"]["total"].is_array(), "{json}");
    assert_eq!(json.get("data"), None);

    let mut style = style_with(converted_source(&json.to_string()).unwrap());
    assert_eq!(style.source("source").unwrap().serialize(), json);
    let data = create_geojson_data(
        r#"{"type": "FeatureCollection", "features": []}"#.parse().unwrap(),
        &GeoJSONOptions::default_options(),
    );
    style.apply(set_data("source", Some(data.unwrap()))).unwrap();
    assert_eq!(style.source("source").unwrap().serialize(), json);
    style.apply(GeoJsonSourceType::set_url("source", "fixture://points.geojson")).unwrap();
    assert_eq!(style.source("source").unwrap().serialize()["data"], "fixture://points.geojson");
}
