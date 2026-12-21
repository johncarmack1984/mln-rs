//! End-to-end validation of `mln_clip` (`org.maplibre.mlnrs.plugin.clip`) over the C Plugin
//! ABI (`mln_plugin_c`), verifying `StyleView` layer metadata, `TransformPlan`,
//! `FeatureTransformCx`, `FeatureTransformBuilder`, and `LayerInput::GeometryData`
//! across the memory-isolated RPC boundary.

use mln_engine::geo::ScreenCoordinate;
use mln_engine::map::MapMode;
use mln_engine::query::{RenderedQueryGeometry, RenderedQueryOptions};
use mln_engine::{Context, ContextOptions, MapOptions, MapTarget};
use mln_style::size::Size;

use crate::common::RegistryBuilder;

#[test]
fn clip_plugin_works_across_c_plugin_abi() {
    let mut builder = RegistryBuilder::with_builtins().expect("registry builder");
    builder.load_plugin(|reg| mln_clip::register(reg)).expect("register clip plugin over C ABI");
    let registry = builder.build().expect("build registry");
    let extracted = maplibre_native_c::extract_registry(registry.raw()).expect("resolve registry handle");
    let engine_registry = extracted.registry();

    let size = Size::new(256, 256);
    let context = Context::with_registry(&ContextOptions::default(), engine_registry).expect("context");
    let options = MapOptions { map_mode: MapMode::Static, size, scale_factor: 1.0, ..Default::default() };
    let mut map = context.create_map(options).expect("map");
    map.set_target(MapTarget::Offscreen { size, device: Some(render_test::harness_device().expect("device")) })
        .expect("target");

    let style = r##"{
      "version": 8,
      "center": [0.0, 0.0],
      "zoom": 13,
      "sources": {
        "buildings": {
          "type": "geojson",
          "data": {
            "type": "Feature",
            "id": 7,
            "properties": { "height": 30 },
            "geometry": {
              "type": "MultiPolygon",
              "coordinates": [
                [[[-0.008, -0.004], [-0.002, -0.004], [-0.002, 0.004], [-0.008, 0.004], [-0.008, -0.004]]],
                [[[0.002, -0.004], [0.008, -0.004], [0.008, 0.004], [0.002, 0.004], [0.002, -0.004]]]
              ]
            }
          }
        },
        "clip": {
          "type": "geojson",
          "data": {
            "type": "Feature",
            "properties": {},
            "geometry": {
              "type": "Polygon",
              "coordinates": [[[-0.010, -0.006], [0.0, -0.006], [0.0, 0.006], [-0.010, 0.006], [-0.010, -0.006]]]
            }
          }
        }
      },
      "layers": [
        { "id": "bg", "type": "background", "paint": { "background-color": "#101820" } },
        {
          "id": "buildings-3d",
          "type": "fill-extrusion",
          "source": "buildings",
          "paint": { "fill-extrusion-color": "#e04030", "fill-extrusion-height": ["get", "height"] }
        },
        {
          "id": "clip-layer",
          "type": "org.maplibre.mlnrs.plugin.clip",
          "source": "clip",
          "org.maplibre.mlnrs.plugin:clip-layers": ["buildings-3d"],
          "org.maplibre.mlnrs.plugin:clip-mode": "exclude"
        }
      ]
    }"##;

    map.set_style_json(style).expect("set style");
    let img = map.render_still().expect("render still");

    let px = |x: u32, y: u32| -> [u8; 3] {
        let idx = ((y * img.size.width + x) * 4) as usize;
        [img.data[idx], img.data[idx + 1], img.data[idx + 2]]
    };

    let west = px(70, 128);
    assert!(
        west[0].abs_diff(16) <= 4 && west[1].abs_diff(24) <= 4 && west[2].abs_diff(32) <= 4,
        "west clipped: {west:?}"
    );
    let east = px(186, 128);
    assert!(east[0] > 140 && east[1] < 100, "east building preserved: {east:?}");

    let opts = RenderedQueryOptions { layer_ids: Some(vec!["buildings-3d".into()]), filter: None };
    let west_hits = map
        .query_rendered_features(&RenderedQueryGeometry::Point(ScreenCoordinate { x: 70.0, y: 128.0 }), &opts)
        .expect("query west");
    assert!(west_hits.is_empty(), "west building clipped over C ABI should not hit");
    let east_hits = map
        .query_rendered_features(&RenderedQueryGeometry::Point(ScreenCoordinate { x: 186.0, y: 128.0 }), &opts)
        .expect("query east");
    assert_eq!(east_hits.len(), 1, "east building preserved over C ABI should hit");
}
