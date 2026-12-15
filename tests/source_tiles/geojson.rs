//! How a GeoJSON source's tiles follow the style that lays them out.

use std::sync::Arc;

use mln_rs::mln_engine::map::MapMode;
use mln_rs::mln_engine::storage::Response;

use super::host::Host;

const URL: &str = "https://example.test/line.geojson";

const LINE: &str = r#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"kind":"route"},
    "geometry":{"type":"LineString","coordinates":[[-20,0],[20,0]]}}]}"#;

const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

/// A map at zoom 0 of a line across its center, of a GeoJSON source "line"
/// whose data is at [`URL`], colored `color` by its feature's "kind".
fn style(color: &str) -> String {
    format!(
        r##"{{"version":8,"transition":{{"duration":0}},"zoom":0,"center":[0,0],"sources":{{"line":{{"type":"geojson","data":"{URL}"}}}},
        "layers":[{{"id":"background","type":"background","paint":{{"background-color":"#ffffff"}}}},
        {{"id":"line","type":"line","source":"line","paint":{{"line-width":8,
        "line-color":["match",["get","kind"],"route","{color}","#000000"]}}}}]}}"##
    )
}

fn line() -> Response {
    Response::ok(Arc::new(LINE.as_bytes().to_vec()))
}

/// A style that changes only a feature-dependent color lays the tiles there
/// are out again, also when a frame renders before the source has the new
/// style's data.
#[test]
fn a_new_style_lays_out_the_tiles_its_source_keeps() {
    for frame_before_data in [false, true] {
        let mut host = Host::new(MapMode::Continuous, &style("#00ff00"));
        host.answer(URL, line());
        host.settle_forced();
        assert_eq!(host.pixel(32, 32), GREEN);
        host.map.set_style_json(&style("#0000ff")).unwrap();
        if frame_before_data {
            host.frame();
        }
        host.answer(URL, line());
        host.wait_for_data("line");
        host.map.request_repaint().unwrap();
        host.settle_forced();
        assert_eq!(host.pixel(32, 32), BLUE, "frame before data: {frame_before_data}");
    }
}
