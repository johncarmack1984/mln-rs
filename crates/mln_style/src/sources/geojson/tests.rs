//! A GeoJSON source's style half in a style drawn in a registered
//! projection: the projection it takes, and when its GeoJSON loads again.
//! How the data is tiled is `mln_builtins`' tests'.

use std::sync::Arc;

use super::{GeoJSONOptions, GeoJsonSourceOptions, GeoJsonSourceType, geojson_source};
use crate::conversion::Convertible;
use crate::projection::Projection;
use crate::source::{Source, SourceData};
use crate::tests::util::parse_json;
use crate::{Edit, Style, StyleRegistry};

/// The style of `json`, against the registry of these tests.
fn style(json: &str) -> Style {
    Style::from_json(&StyleRegistry::with_builtins(), json).expect("a style")
}

/// A style drawn in `projection`, a projection type's style JSON, with a
/// GeoJSON source "inline" of the style's GeoJSON, "url" of a URL's and
/// "set", whose data the app sets.
fn style_in(projection: &str) -> Style {
    style(&format!(
        r#"{{"version": 8, "projection": {{"type": {projection}}},
            "sources": {{
                "inline": {{"type": "geojson", "data": {{"type": "Point", "coordinates": [45, 45]}}}},
                "url": {{"type": "geojson", "data": "http://example.com/point.geojson"}},
                "set": {{"type": "geojson", "data": {{"type": "FeatureCollection", "features": []}}}}}},
            "layers": []}}"#
    ))
}

/// The options and the load of the style's GeoJSON source `id`.
fn source(style: &Style, id: &str) -> (GeoJsonSourceOptions, u64) {
    let data = SourceData::<GeoJsonSourceType>::recover(style.get_source(id).expect("the source")).expect("GeoJSON");
    (data.options.clone(), data.load)
}

/// The name of the projection whose world square the style's GeoJSON
/// source `id` tiles in.
fn tiled_in(style: &Style, id: &str) -> String {
    source(style, id).0.world.name().to_owned()
}

/// The projection whose `type` is the style JSON `type_`.
fn projection(type_: &str) -> Projection {
    let mut projection = Projection::new();
    let functions = Arc::clone(StyleRegistry::with_builtins().functions());
    assert!(projection.set_property("type", &Convertible::from(&parse_json(type_)), &functions).is_none());
    projection
}

/// The edit that gives the style's GeoJSON source `id` data, as the
/// runtime sets data.
fn set(id: &str) -> Edit {
    Edit::update_source::<GeoJsonSourceType>(id, "a GeoJSON source", move |data| {
        data.options.url = None;
        data.options.inline = None;
        data.description = Some(Arc::new(()));
        data.load += 1;
        true
    })
}

// gtest: Source.GeoJSONSourceTilesInlineDataInTheStylesProjection
#[test]
fn a_parsed_source_tiles_in_the_styles_registered_projection() {
    let style = style_in(r#""identity""#);
    for id in ["inline", "url", "set"] {
        assert_eq!("identity", tiled_in(&style, id), "{id}");
    }
    let mercator = style_in(r#""mercator""#);
    assert_eq!("mercator", tiled_in(&mercator, "inline"));
}

// gtest: Source.GeoJSONSourceTilesDataItGotBeforeJoiningAStyleInTheStylesProjection
#[test]
fn a_source_that_joins_a_style_tiles_in_its_projection() {
    let mut style = style_in(r#""identity""#);
    style.apply(Edit::AddSource(geojson_source("added", GeoJSONOptions::default_options()))).unwrap();
    assert_eq!("identity", tiled_in(&style, "added"));
}

// GL JS's guide lists a change of projection after the sources load as
// unsupported:
// https://github.com/maplibre/maplibre-gl-js/blob/8a0091c64a25265a5c3883aeedcea96687c00d52/docs/guides/custom-crs.md?plain=1#L221
// A source here loads its GeoJSON again in the new projection from its URL,
// which it requests again, or from the style, as MapLibre Native's port of
// registered projections does
// (https://github.com/maplibre/maplibre-native/pull/5148). A source whose
// data was set on it keeps no GeoJSON in any projection, and keeps its load.
#[test]
fn a_projection_change_loads_again_the_geojson_a_source_has() {
    let mut style = style_in(r#""identity""#);
    style.apply(set("set")).unwrap();
    style.apply(Edit::AddSource(geojson_source("empty", GeoJSONOptions::default_options()))).unwrap();
    let before = ["inline", "url", "set", "empty"].map(|id| source(&style, id).1);

    style.apply(Edit::SetProjection(projection(r#""mercator""#))).unwrap();
    let after = ["inline", "url", "set", "empty"].map(|id| source(&style, id).1);
    assert_eq!([before[0] + 1, before[1] + 1, before[2], before[3]], after);
    for id in ["inline", "url", "set", "empty"] {
        assert_eq!("mercator", tiled_in(&style, id), "{id}");
    }
}

// A change between built-in projections leaves the sources as they are.
#[test]
fn a_change_between_built_in_projections_keeps_the_sources() {
    let mut style = style_in(r#""mercator""#);
    let before: Source = style.get_source("inline").unwrap().clone();

    style.apply(Edit::SetProjection(projection(r#""globe""#))).unwrap();
    assert!(Source::ptr_eq(&before, style.get_source("inline").unwrap()));
}
