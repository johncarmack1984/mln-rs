//! Runtime integration tests for style images in `org.maplibre.location-puck`:
//! late image loading and replacement, dynamic style-image frame updates, and
//! viewport vs map pitch-alignment hit-testing.

use mln_builtins::register_builtins;
use mln_engine::geo::ScreenCoordinate;
use mln_engine::image::ImageFrame;
use mln_engine::map::MapMode;
use mln_engine::query::{RenderedQueryGeometry, RenderedQueryOptions};
use mln_engine::target::{DemandMode, FrameDisposition};
use mln_engine::{Context, ContextOptions, Map, MapOptions, MapTarget, RegistryBuilder};
use mln_style::bitmap::PremultipliedImage;
use mln_style::image::{StyleImage, StyleImageSource};
use mln_style::size::Size;

const SIDE: u32 = 128;

fn make_map(style: &str) -> Map {
    let mut builder = RegistryBuilder::new();
    register_builtins(&mut builder).unwrap();
    builder.add_layer_plugin(mln_location_puck::LocationPuckPlugin::new()).unwrap();
    let context = Context::with_registry(&ContextOptions::default(), builder.build()).unwrap();
    let size = Size::new(SIDE, SIDE);
    let options = MapOptions { map_mode: MapMode::Continuous, size, scale_factor: 1.0, ..Default::default() };
    let mut map = context.create_map(options).unwrap();
    map.set_target(MapTarget::Offscreen { size, device: Some(render_test::harness_device().unwrap()) }).unwrap();
    map.set_style_json(style).unwrap();
    map
}

fn render_pixels(map: &mut Map) -> PremultipliedImage {
    map.request_repaint().unwrap();
    let frame = map.render(DemandMode::Force).unwrap();
    assert_eq!(frame.disposition, FrameDisposition::Rendered);
    map.read_pixels().unwrap()
}

fn solid_bitmap(size: Size, rgba: [u8; 4]) -> PremultipliedImage {
    let mut data = Vec::with_capacity((size.width * size.height * 4) as usize);
    for _ in 0..(size.width * size.height) {
        data.extend_from_slice(&rgba);
    }
    PremultipliedImage::from_vec(size, data)
}

fn solid_image(id: &str, size: Size, rgba: [u8; 4]) -> StyleImage {
    StyleImage::new(id.to_owned(), solid_bitmap(size, rgba), 1.0, false, Vec::new(), Vec::new(), None, None, None)
        .unwrap()
}

fn pixel_at(img: &PremultipliedImage, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * img.size.width + x) * 4) as usize;
    [img.data[idx], img.data[idx + 1], img.data[idx + 2], img.data[idx + 3]]
}

fn hits_puck(map: &mut Map, x: f64, y: f64) -> bool {
    let features = map
        .query_rendered_features(
            &RenderedQueryGeometry::Point(ScreenCoordinate::new(x, y)),
            &RenderedQueryOptions::default(),
        )
        .unwrap();
    features.iter().any(|f| f.layer == "puck")
}

#[test]
fn late_added_and_replaced_style_image_updates_render_and_hit_testing() {
    let style = r##"{
        "version": 8,
        "center": [0, 0],
        "zoom": 14,
        "sources": {},
        "layers": [
            {"id": "bg", "type": "background", "paint": {"background-color": "#000000"}},
            {
                "id": "puck",
                "type": "org.maplibre.location-puck",
                "paint": {
                    "puck-position": [0, 0],
                    "puck-image": "avatar"
                }
            }
        ]
    }"##;
    let mut map = make_map(style);

    // Missing image draws nothing and does not hit-test.
    let missing = render_pixels(&mut map);
    assert_eq!(pixel_at(&missing, SIDE / 2, SIDE / 2), [0, 0, 0, 255]);
    assert!(!hits_puck(&mut map, f64::from(SIDE) / 2.0, f64::from(SIDE) / 2.0));

    // Adding the image renders it and enables hit-testing.
    map.set_style_image(solid_image("avatar", Size::new(24, 24), [255, 0, 0, 255])).unwrap();
    let red = render_pixels(&mut map);
    let center = pixel_at(&red, SIDE / 2, SIDE / 2);
    assert!(center[0] > 200 && center[1] < 20 && center[2] < 20, "expected red puck pixel, got {center:?}");
    assert!(hits_puck(&mut map, f64::from(SIDE) / 2.0, f64::from(SIDE) / 2.0));
    assert!(!hits_puck(&mut map, f64::from(SIDE) / 2.0 + 20.0, f64::from(SIDE) / 2.0));

    // Replacing the image updates the rendered texture.
    map.set_style_image(solid_image("avatar", Size::new(24, 24), [0, 255, 0, 255])).unwrap();
    let green = render_pixels(&mut map);
    let center = pixel_at(&green, SIDE / 2, SIDE / 2);
    assert!(center[1] > 200 && center[0] < 20 && center[2] < 20, "expected green puck pixel, got {center:?}");
}

#[test]
fn dynamic_style_image_frame_updates_render_without_style_change() {
    let style = r##"{
        "version": 8,
        "center": [0, 0],
        "zoom": 14,
        "sources": {},
        "layers": [
            {"id": "bg", "type": "background", "paint": {"background-color": "#000000"}},
            {
                "id": "puck",
                "type": "org.maplibre.location-puck",
                "paint": {
                    "puck-position": [0, 0],
                    "puck-image": "live-puck"
                }
            }
        ]
    }"##;
    let mut map = make_map(style);
    let img_size = Size::new(24, 24);
    let dynamic = StyleImage::new(
        "live-puck".to_owned(),
        StyleImageSource::Dynamic(img_size),
        1.0,
        false,
        Vec::new(),
        Vec::new(),
        None,
        None,
        None,
    )
    .unwrap();
    map.set_style_image(dynamic).unwrap();

    map.update_style_image("live-puck", ImageFrame::Pixels(solid_bitmap(img_size, [0, 0, 255, 255]))).unwrap();
    let blue = render_pixels(&mut map);
    let px = pixel_at(&blue, SIDE / 2, SIDE / 2);
    assert!(px[2] > 200 && px[0] < 20 && px[1] < 20, "expected blue dynamic frame, got {px:?}");

    map.update_style_image("live-puck", ImageFrame::Pixels(solid_bitmap(img_size, [255, 255, 0, 255]))).unwrap();
    let yellow = render_pixels(&mut map);
    let px = pixel_at(&yellow, SIDE / 2, SIDE / 2);
    assert!(px[0] > 200 && px[1] > 200 && px[2] < 20, "expected yellow dynamic frame, got {px:?}");
}

#[test]
fn pitch_alignment_controls_billboard_vs_foreshortened_hit_bounds() {
    let make_style = |alignment: &str| {
        format!(
            r##"{{
                "version": 8,
                "center": [0, 0],
                "zoom": 14,
                "pitch": 60,
                "sources": {{}},
                "layers": [
                    {{"id": "bg", "type": "background", "paint": {{"background-color": "#000000"}}}},
                    {{
                        "id": "puck",
                        "type": "org.maplibre.location-puck",
                        "paint": {{
                            "puck-position": [0, 0],
                            "puck-image": "tall",
                            "puck-image-pitch-alignment": "{alignment}"
                        }}
                    }}
                ]
            }}"##
        )
    };
    let cx = f64::from(SIDE) / 2.0;
    let cy = f64::from(SIDE) / 2.0;

    // 20x40 logical sprite: upright half-height is 20px; at 60 deg pitch, map-aligned
    // half-height foreshortens to ~10px.
    let mut viewport_map = make_map(&make_style("viewport"));
    viewport_map.set_style_image(solid_image("tall", Size::new(20, 40), [255, 255, 255, 255])).unwrap();
    render_pixels(&mut viewport_map);
    assert!(hits_puck(&mut viewport_map, cx, cy - 16.0), "billboarded puck must hit 16px above center");
    assert!(!hits_puck(&mut viewport_map, cx, cy - 24.0), "billboarded puck must miss outside 20px half-height");

    let mut ground_map = make_map(&make_style("map"));
    ground_map.set_style_image(solid_image("tall", Size::new(20, 40), [255, 255, 255, 255])).unwrap();
    render_pixels(&mut ground_map);
    assert!(hits_puck(&mut ground_map, cx, cy), "map-aligned puck must hit at center");
    assert!(!hits_puck(&mut ground_map, cx, cy - 16.0), "foreshortened map-aligned puck must miss 16px above center");
}
