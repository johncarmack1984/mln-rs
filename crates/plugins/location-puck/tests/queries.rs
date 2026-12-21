//! A rendered-feature query of a puck, which has no tile: the query's
//! filter takes or drops it, a spatial filter places it where it is, and it
//! comes in the layers' order with the features of tiles.

use mln_builtins::register_builtins;
use mln_engine::geo::ScreenCoordinate;
use mln_engine::map::MapMode;
use mln_engine::query::{RenderedQueryGeometry, RenderedQueryOptions};
use mln_engine::{Context, ContextOptions, Map, MapOptions, MapTarget, RegistryBuilder};
use mln_style::conversion::{Convertible, Error};
use mln_style::expression::Functions;
use mln_style::filter::convert_filter;
use mln_style::size::Size;

const SIDE: u32 = 256;

/// A puck a degree west of the center of a map at zoom 3.
const PUCK: &str =
    r#"{"id": "puck", "type": "org.maplibre.mlnrs.plugin.location-puck", "paint": {"puck-position": [-1, 0]}}"#;

/// A circle where [`PUCK`] is, of the GeoJSON source `point`.
const CIRCLE: &str = r#"{"id": "circle", "type": "circle", "source": "point", "paint": {"circle-radius": 20}}"#;

/// A static map at zoom 3 whose layers are `layers`, over a GeoJSON source
/// `point` of a point where [`PUCK`] is, after drawing a still of it.
fn render_layers(layers: &[&str]) -> Map {
    let mut builder = RegistryBuilder::new();
    register_builtins(&mut builder).unwrap();
    builder.add_layer_plugin(mln_location_puck::LocationPuckPlugin::new()).unwrap();
    let context = Context::with_registry(&ContextOptions::default(), builder.build()).unwrap();
    let size = Size::new(SIDE, SIDE);
    let options = MapOptions { map_mode: MapMode::Static, size, scale_factor: 1.0, ..Default::default() };
    let mut map = context.create_map(options).unwrap();
    map.set_target(MapTarget::Offscreen { size, device: Some(render_test::harness_device().unwrap()) }).unwrap();
    let style = format!(
        r#"{{"version": 8, "zoom": 3, "layers": [{}], "sources": {{
            "point": {{"type": "geojson", "data": {{"type": "Point", "coordinates": [-1, 0]}}}}
        }}}}"#,
        layers.join(", ")
    );
    map.set_style_json(&style).unwrap();
    map.render_still().expect("a frame");
    map
}

/// A static map of [`PUCK`] alone after drawing a still of it.
fn render() -> Map {
    render_layers(&[PUCK])
}

/// The ids of the layers of what a query at the puck finds with `filter`.
fn found(map: &mut Map, filter: &str) -> Vec<String> {
    let json: serde_json::Value = serde_json::from_str(filter).expect("filter JSON");
    let mut error = Error::default();
    let filter = convert_filter(&Convertible::from(&json), &Functions::with_builtins(), &mut error)
        .unwrap_or_else(|| panic!("filter: {}", error.message));
    // Zoom 3 draws a degree 4096 / 360 pixels wide.
    let puck = ScreenCoordinate::new(f64::from(SIDE) / 2.0 - 4096.0 / 360.0, f64::from(SIDE) / 2.0);
    let options = RenderedQueryOptions::new(None, Some(filter));
    let features = map.query_rendered_features(&RenderedQueryGeometry::Point(puck), &options).unwrap();
    features.into_iter().map(|feature| feature.layer).collect()
}

#[test]
fn a_query_finds_the_puck_where_its_filter_takes_it() {
    let mut map = render();
    assert_eq!(found(&mut map, "true"), ["puck"]);
    assert_eq!(found(&mut map, "false"), Vec::<String>::new());
}

#[test]
fn a_query_finds_the_puck_within_a_polygon_around_it() {
    let mut map = render();
    let within = |west: f64, east: f64| {
        let ring = format!("[[{west},-1],[{east},-1],[{east},1],[{west},1],[{west},-1]]");
        format!(r#"["within", {{"type": "Polygon", "coordinates": [{ring}]}}]"#)
    };
    assert_eq!(found(&mut map, &within(-1.5, -0.5)), ["puck"]);
    assert_eq!(found(&mut map, &within(0.5, 1.5)), Vec::<String>::new());
}

#[test]
fn a_query_finds_the_puck_in_the_layers_order_with_tile_features() {
    let mut map = render_layers(&[CIRCLE, PUCK]);
    assert_eq!(found(&mut map, "true"), ["puck", "circle"]);
    let mut map = render_layers(&[PUCK, CIRCLE]);
    assert_eq!(found(&mut map, "true"), ["circle", "puck"]);
}
