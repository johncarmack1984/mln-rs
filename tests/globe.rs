//! The tiles and symbols of maps drawn as a globe.

use std::sync::Arc;

use approx::assert_abs_diff_eq;
use mln_rs::ContextOptions;
use mln_rs::mln_engine::TileOperation;
use mln_rs::mln_engine::camera::CameraOptions;
use mln_rs::mln_engine::map::{MapEvent, MapMode};
use mln_rs::mln_engine::storage::Response;
use mln_rs::mln_engine::tile::OverscaledTileID;
use mln_rs::mln_style::bitmap::PremultipliedImage;
use mln_rs::mln_style::size::Size;

use crate::support::{StillMap, StillOptions, fixtures_root, ll, read_bytes, read_file, serve};

/// The tiles of `source`, or of every source, that the map started to parse
/// after the first `from` of its events.
fn parsed_since(map: &StillMap, from: usize, source: Option<&str>) -> Vec<OverscaledTileID> {
    map.events[from..]
        .iter()
        .filter_map(|event| match event {
            MapEvent::TileAction { op: TileOperation::StartParse, id, source_id }
                if source.is_none_or(|source| source == source_id) =>
            {
                Some(*id)
            }
            _ => None,
        })
        .collect()
}

/// Renders a still image, and returns the tiles of `source`, or of every
/// source, that the map started to parse for it.
fn render_parsing(map: &mut StillMap, source: Option<&str>) -> Vec<OverscaledTileID> {
    let from = map.events.len();
    map.render();
    parsed_since(map, from, source)
}

fn globe_rendering(map: &StillMap) -> bool {
    map.map.snapshot().globe_rendering
}

/// Crossing the globe's hand-off to Mercator lays the tiles on screen out
/// again, without the globe's subdivision, once: the frames after it parse
/// none of them again.
#[test]
fn the_globes_hand_off_lays_its_tiles_out_again_once() {
    let mut map = StillMap::new(StillOptions {
        size: Size::new(512, 512),
        context_options: ContextOptions {
            asset_path: Some(fixtures_root().join("test/fixtures/api/assets")),
            ..ContextOptions::default()
        },
        ..StillOptions::default()
    });
    map.load_json(&read_file("test/fixtures/api/water.json"));
    map.map.set_style_root_property("projection", r#"{"type":"globe"}"#).unwrap();
    // The fixtures have tile 10/163/395.
    let center = ll(37.8, -122.5);
    map.jump(CameraOptions { center: Some(center), zoom: Some(10.5), ..Default::default() });
    let first_visit = render_parsing(&mut map, Some("mapbox"));
    assert!(globe_rendering(&map));
    assert_ne!(first_visit, Vec::<OverscaledTileID>::new());

    // Zoom 12.5 is Mercator. The zoom 10 tiles stay on screen while their
    // children load.
    map.jump(CameraOptions { center: Some(center), zoom: Some(12.5), ..Default::default() });
    let parsed = render_parsing(&mut map, Some("mapbox"));
    assert!(!globe_rendering(&map));
    let on_screen = OverscaledTileID::with_zxy(10, 0, 10, 163, 395);
    assert!(first_visit.contains(&on_screen) && parsed.contains(&on_screen), "{parsed:?}");

    let again = render_parsing(&mut map, Some("mapbox"));
    assert_eq!(again, Vec::<OverscaledTileID>::new());
}

/// The globe's zoom 0 tile takes the wrap of the world copy that the center
/// is in, so it changes wrap whenever the center crosses the antimeridian.
/// It is the same piece of the sphere in either, and isn't parsed again.
#[test]
fn the_globe_keeps_its_tiles_across_the_antimeridian() {
    let mut map = StillMap::new(StillOptions { size: Size::new(512, 512), ..StillOptions::default() });
    let ocean = Arc::new(read_bytes("test/fixtures/map/globe_tile_masks/ocean.mvt"));
    serve(&map.context, move |_| Response::ok(Arc::clone(&ocean)));
    map.load_json(
        r#"{"version": 8, "projection": {"type": "globe"},
            "sources": {"ocean": {"type": "vector", "tiles": ["a/{z}/{x}/{y}"]}},
            "layers": [{"id": "ocean", "type": "fill", "source": "ocean", "source-layer": "water",
                        "paint": {"fill-color": "blue"}}]}"#,
    );

    map.jump(CameraOptions { center: Some(ll(0.0, 179.0)), zoom: Some(0.0), ..Default::default() });
    let parsed = render_parsing(&mut map, None);
    assert!(globe_rendering(&map));
    assert_ne!(parsed, Vec::<OverscaledTileID>::new());
    for id in &parsed {
        assert_eq!(OverscaledTileID::with_zxy(0, 0, 0, 0, 0), *id);
    }

    map.jump(CameraOptions { center: Some(ll(0.0, 181.0)), ..Default::default() });
    let parsed = render_parsing(&mut map, None);
    // The map reports the center in the world copy that it wraps to.
    let center = map.map.snapshot().view.camera.center;
    let turns = (center.longitude() - 181.0) / 360.0;
    assert_abs_diff_eq!(turns, turns.round(), epsilon = 1e-9);
    assert!(parsed.is_empty(), "{} tiles parsed again, the first {}", parsed.len(), parsed[0]);
}

/// A screen-aligned icon hides once the globe turns its anchor behind the
/// planet, in the first frame after the turn.
#[test]
fn the_globe_hides_a_screen_aligned_icon_once_its_anchor_is_behind_the_planet() {
    const SIDE: u32 = 24;

    let mut map = StillMap::new(StillOptions { mode: MapMode::Continuous, ..StillOptions::default() });
    map.load_json(
        r#"{"version": 8, "projection": {"type": "vertical-perspective"},
            "sources": {"point": {"type": "geojson", "data": {"type": "Point", "coordinates": [30, 0]}}},
            "layers": [{"id": "background", "type": "background", "paint": {"background-color": "white"}},
                       {"id": "icon", "type": "symbol", "source": "point",
                        "layout": {"icon-image": "square", "icon-allow-overlap": true}}]}"#,
    );
    let red = PremultipliedImage::from_vec(Size::new(SIDE, SIDE), [255, 0, 0, 255].repeat((SIDE * SIDE) as usize));
    let square = mln_style::image::StyleImage::new(
        "square".to_owned(),
        red,
        1.0,
        false,
        Vec::new(),
        Vec::new(),
        None,
        None,
        None,
    )
    .expect("a style image");
    map.map.set_style_image(square).unwrap();
    map.jump(CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(1.0), ..Default::default() });

    let red_pixels = |map: &mut StillMap| {
        let image = map.image();
        image.data.as_chunks::<4>().0.iter().filter(|pixel| pixel[0] > 200 && pixel[1] < 60 && pixel[2] < 60).count()
    };
    map.settle();
    assert!(red_pixels(&mut map) > (SIDE * SIDE / 2) as usize);

    // Turn the planet so that the icon's anchor is 130 degrees from the
    // center. A long fade keeps placement showing it at full opacity on the
    // next frame, so only the horizon test in the shader can hide it there.
    map.map.set_style_root_property("transition", r#"{"duration":30000}"#).unwrap();
    map.jump(CameraOptions { center: Some(ll(0.0, -100.0)), ..Default::default() });
    let turned = map.map.update_generation();
    let frame = map.frame();
    assert!(frame.map_update_generation >= turned);
    assert_eq!(0, red_pixels(&mut map));
}
