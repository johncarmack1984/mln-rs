//! A map whose registry lacks the crate still draws a style written for it.

use mln_engine::map::MapMode;
use mln_engine::{Context, ContextOptions, MapOptions, MapTarget, RegistryBuilder};
use mln_style::bitmap::PremultipliedImage;
use mln_style::size::Size;

/// The image of `style` and the style parse warnings, drawn with the built-in
/// types alone.
fn render(style: &str) -> (PremultipliedImage, Vec<String>) {
    let size = Size::new(96, 64);
    let mut builder = RegistryBuilder::new();
    mln_builtins::register_builtins(&mut builder).unwrap();
    let context = Context::with_registry(&ContextOptions::default(), builder.build()).unwrap();
    let options = MapOptions { map_mode: MapMode::Static, size, scale_factor: 1.0, ..Default::default() };
    let mut map = context.create_map(options).unwrap();
    map.set_target(MapTarget::Offscreen { size, device: Some(render_test::harness_device().unwrap()) }).unwrap();
    map.set_style_json(style).unwrap();
    let image = map.render_still().expect("a still image");
    (image, map.style().warnings().to_vec())
}

const SHAPES: &str = r#""shapes":{"type":"geojson","data":{"type":"FeatureCollection","features":[
    {"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[-30,-30],[30,-30],[30,30],[-30,30],[-30,-30]]]}},
    {"type":"Feature","properties":{},"geometry":{"type":"LineString","coordinates":[[-50,-40],[50,40]]}}]}}"#;

#[test]
fn a_registry_without_the_crate_leaves_out_its_layers_and_draws_routed_layers_on_the_map() {
    let background = r##"{"id":"background","type":"background","paint":{"background-color":"#ffffff"}}"##;
    let fill = r##"{"id":"fill","type":"fill","source":"shapes","filter":["==",["geometry-type"],"Polygon"],
        "paint":{"fill-color":"#3080c0"}}"##;
    let line = r##"{"id":"line","type":"line","source":"shapes","filter":["==",["geometry-type"],"LineString"],
        "paint":{"line-color":"#c03020","line-width":4}}"##;
    let style = |root: &str, layers: &[&str]| {
        format!(r#"{{"version":8,"zoom":0.5,{root}"sources":{{{SHAPES}}},"layers":[{}]}}"#, layers.join(","))
    };

    let routed = fill.replacen('{', r#"{"org.maplibre.mlnrs:destination-target":"t","#, 1);
    let process = r#"{"id":"glow","type":"org.maplibre.mlnrs.plugin.image-process","org.maplibre.mlnrs.plugin:source-target":"t",
        "org.maplibre.mlnrs.plugin:operations":[{"type":"blur","size":4}]}"#;
    let (image, warnings) =
        render(&style(r#""org.maplibre.mlnrs:targets":[{"id":"t"}],"#, &[background, &routed, process, line]));
    let (expected, _) = render(&style("", &[background, fill, line]));
    assert!(image.data != render(&style("", &[background, line])).0.data, "the routed fill draws");
    assert!(image.data == expected.data, "the image differs from the style's without the crate's layers");

    for says in [
        "org.maplibre.mlnrs.plugin.image-process",
        "org.maplibre.mlnrs:targets",
        "org.maplibre.mlnrs:destination-target",
    ] {
        assert!(warnings.iter().any(|warning| warning.contains(says)), "no warning of {says} in {warnings:#?}");
    }
}
