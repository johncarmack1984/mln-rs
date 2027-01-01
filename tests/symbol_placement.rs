//! Symbol placement in a continuous map: it runs again when something it
//! places from changes, and only then, and the symbols it hides fade out,
//! draw nothing once hidden, and draw again once it shows them.

use std::time::Duration;

use mln_rs::geojson::GeoJson;
use mln_rs::mln_engine::RenderMode;
use mln_rs::mln_engine::camera::CameraOptions;
use mln_rs::mln_engine::geo::ScreenCoordinate;
use mln_rs::mln_style::bitmap::PremultipliedImage;
use mln_rs::mln_style::feature::{FeatureState, Identifier, Value};
use mln_rs::mln_style::geo::LatLng;
use mln_rs::mln_style::size::Size;
use mln_rs::{
    BearingLimit, BuiltinSourcesExt as _, DemandMode, FeatureStateSelector, Map, RenderedQueryGeometry,
    RenderedQueryOptions,
};
use serde_json::json;

use crate::support::StillOptions;
use crate::support::display::Display;

/// A white icon 16 pixels a side.
fn marker() -> mln_style::image::StyleImage {
    let image = PremultipliedImage::from_vec(Size::new(16, 16), vec![255; 16 * 16 * 4]);
    mln_style::image::StyleImage::new("marker".to_owned(), image, 1.0, false, Vec::new(), Vec::new(), None, None, None)
        .expect("a style image")
}

fn lat_lng(latitude: f64, longitude: f64) -> LatLng {
    LatLng::new(latitude, longitude).expect("a coordinate")
}

/// All rendered features across the 256×256 viewport, optionally restricted to `layer_id`.
fn visible_symbols(map: &mut Display, layer_id: Option<&str>) -> usize {
    let view =
        RenderedQueryGeometry::Box { min: ScreenCoordinate::new(0.0, 0.0), max: ScreenCoordinate::new(256.0, 256.0) };
    let options =
        RenderedQueryOptions { layer_ids: layer_id.map(|id| vec![id.to_owned()]), ..RenderedQueryOptions::default() };
    map.query(&view, &options).len()
}

#[test]
fn an_animated_icon_only_requests_frames_while_on_screen() {
    use mln_plugin::{PreparedSprite, SpriteInstance, SpritePlugin, SpriteRenderCx, SpriteRequest, StyleImageInfo};

    struct Marker;

    impl SpritePlugin for Marker {
        fn name(&self) -> &'static str {
            "marker"
        }

        fn prepare(&self, _: SpriteRequest<'_>) -> mln_plugin::Result<PreparedSprite> {
            let info = StyleImageInfo { width: 1, height: 1, pixel_ratio: 1., sdf: false };
            Ok(PreparedSprite::Render { info, recipe: Vec::new() })
        }

        fn create_instance(&self, _: StyleImageInfo, _: &[u8]) -> mln_plugin::Result<Box<dyn SpriteInstance>> {
            Ok(Box::new(Marker))
        }
    }

    impl SpriteInstance for Marker {
        fn render(&mut self, cx: &mut SpriteRenderCx<'_>) -> mln_plugin::Result<()> {
            cx.request_repaint();
            cx.write_pixels(&[255; 4])
        }
    }

    let mut builder = mln_engine::RegistryBuilder::new();
    mln_builtins::register_builtins(&mut builder).unwrap();
    builder.add_sprite_plugin(Marker).unwrap();
    let mut map = Display::new(StillOptions { registry: Some(builder.build()), ..StillOptions::default() });
    map.load_json(
        r#"{
        "version": 8,
        "sprite": [{"id":"status","org.maplibre.mlnrs:type":"marker","org.maplibre.mlnrs:assets":{"live":{}}}],
        "sources": {"point":{"type":"geojson","data":{"type":"Point","coordinates":[120,0]}}},
        "layers": [{"id":"icon","type":"symbol","source":"point",
            "layout":{"icon-image":"status:live","icon-allow-overlap":true}}]
    }"#,
    );
    // At zoom zero the same tile stays in view throughout.
    map.frames_until(0, |_| false, |status| status.mode == RenderMode::Full);
    for (longitude, animating) in [(0., false), (120., true), (0., false)] {
        map.jump(CameraOptions { center: Some(lat_lng(0., longitude)), ..CameraOptions::default() });
        // Let placement finish fading symbols before checking animation demand.
        let repaint = loop {
            map.advance(Duration::from_secs(1));
            let (frame, status) = map.frame(DemandMode::Force);
            if !status.unwrap().placement_changed && frame.mode == RenderMode::Full {
                break frame.needs_repaint;
            }
        };
        assert_eq!(repaint, animating, "center longitude {longitude}");
    }
}

// MARK: - Collisions

/// A continuous 256 by 256 map of `count` icons `spacing` degrees of
/// longitude apart from (5, 5), each with its own sort key, centered on
/// (5, 5) at zoom 4.
fn colliding_icons(count: usize, spacing: f64) -> Display {
    let mut builder = mln_engine::RegistryBuilder::new();
    mln_builtins::register_builtins(&mut builder).unwrap();
    builder.enable_experimental_style();
    let mut map = Display::new(StillOptions { registry: Some(builder.build()), ..StillOptions::default() });
    let features: Vec<_> = (0..count)
        .map(|i| {
            json!({
                "type": "Feature",
                "properties": {"rank": i},
                "geometry": {"type": "Point", "coordinates": [5.0 + i as f64 * spacing, 5.0]},
            })
        })
        .collect();
    let style = json!({
        "version": 8,
        "sources": {
            "points": {"type": "geojson", "maxzoom": 0, "data": {"type": "FeatureCollection", "features": features}},
        },
        "layers": [{
            "id": "symbols",
            "type": "symbol",
            "source": "points",
            "layout": {"symbol-sort-key": ["get", "rank"], "icon-image": "marker"},
        }],
    });
    map.load_json(&style.to_string());
    map.map.set_style_image(marker()).unwrap();
    map.jump(CameraOptions { center: Some(lat_lng(5.0, 5.0)), zoom: Some(4.0), ..CameraOptions::default() });
    map
}

/// A symbol that a camera change makes collide fades out, and draws again
/// as it was once the change is undone.
#[test]
fn a_colliding_symbol_fades_out_and_reappears() {
    let mut map = colliding_icons(2, 0.5);
    map.jump(CameraOptions { center: Some(lat_lng(5.0, 5.25)), zoom: Some(4.9), ..CameraOptions::default() });

    map.settle();
    assert_eq!(visible_symbols(&mut map, Some("symbols")), 2, "initial");
    let initial_image = map.image();

    // Zooming out makes the two icons collide: the lower-priority icon fades
    // out over multiple frames until only one symbol remains visible.
    map.jump(CameraOptions { zoom: Some(4.1), ..CameraOptions::default() });
    let colliding = map.settle();
    assert_eq!(visible_symbols(&mut map, Some("symbols")), 1, "the map went idle with both symbols visible");
    let fade_out = colliding
        .iter()
        .any(|status| status.mode == RenderMode::Full && status.placement_changed && status.needs_repaint);
    assert!(fade_out, "the colliding symbol didn't fade out");

    map.jump(CameraOptions { zoom: Some(4.9), ..CameraOptions::default() });
    map.settle();
    assert_eq!(visible_symbols(&mut map, Some("symbols")), 2, "reappeared");
    assert!(map.image() == initial_image, "the reappeared frame differs from the initial one");
}

/// A layer whose every symbol another layer hides draws again once that
/// layer is hidden.
#[test]
fn a_fully_hidden_layer_can_reappear() {
    let mut map = colliding_icons(256, 0.0);
    map.settle();
    let initial = map.image();
    assert_eq!(visible_symbols(&mut map, Some("symbols")), 1);

    let blocker = json!({"id": "blocker", "type": "symbol", "source": "points", "layout": {"icon-image": "marker"}});
    map.map.add_style_layer_json(&blocker.to_string(), None).unwrap();
    map.settle();
    assert_eq!(visible_symbols(&mut map, Some("symbols")), 0);
    assert_eq!(visible_symbols(&mut map, Some("blocker")), 1);
    assert!(map.image() == initial, "the blocker draws otherwise than the layer it hides");

    map.map.set_style_layer_property("blocker", "visibility", r#""none""#).unwrap();
    map.settle();
    assert_eq!(visible_symbols(&mut map, Some("symbols")), 1);
    assert!(map.image() == initial, "the layer draws otherwise once it shows again");
}

/// Layers collide where they share a collision group, a layer that sets
/// none shares the default one, and placement runs again when a layer's
/// groups change.
#[test]
fn layers_collide_where_they_share_a_collision_group() {
    const GROUPS: &str = "org.maplibre.mlnrs:symbol-collision-groups";
    let mut map = colliding_icons(256, 0.0);
    let pins = json!({
        "id": "pins",
        "type": "symbol",
        "source": "points",
        "layout": {"icon-image": "marker", GROUPS: ["pins"]},
    });
    map.map.add_style_layer_json(&pins.to_string(), None).unwrap();
    let shown = |map: &mut Display| {
        map.settle();
        (visible_symbols(map, Some("pins")), visible_symbols(map, Some("symbols")))
    };
    // Each layer's icons still collide with each other.
    assert_eq!(shown(&mut map), (1, 1), "the layers share no group");

    map.map.set_style_layer_property("symbols", GROUPS, r#"["labels", "pins"]"#).unwrap();
    assert_eq!(shown(&mut map), (1, 0), "the layers share a group");

    map.map.set_style_layer_property("pins", GROUPS, "null").unwrap();
    assert_eq!(shown(&mut map), (1, 1), "the upper layer is back in the default group");

    map.map.set_style_layer_property("symbols", GROUPS, "null").unwrap();
    assert_eq!(shown(&mut map), (1, 0), "both layers are in the default group");

    map.map.set_style_layer_property("symbols", GROUPS, "[]").unwrap();
    assert_eq!(shown(&mut map), (1, 256), "a layer in no group collides with nothing");

    map.map.set_style_layer_property("symbols", GROUPS, r#"["default"]"#).unwrap();
    assert_eq!(shown(&mut map), (1, 0), "explicit \"default\" collides with an unmodified layer");

    map.map.set_style_layer_property("pins", GROUPS, r#"["pins"]"#).unwrap();
    map.map.set_style_layer_property("symbols", GROUPS, "null").unwrap();
    let both = json!({
        "id": "both",
        "type": "symbol",
        "source": "points",
        "layout": {"icon-image": "marker", GROUPS: ["default", "pins"]},
    });
    map.map.add_style_layer_json(&both.to_string(), None).unwrap();
    assert_eq!(shown(&mut map), (0, 0), "[\"default\", \"pins\"] collides with both unmodified layers and \"pins\"");
    assert_eq!(visible_symbols(&mut map, Some("both")), 1);
}

/// Zoom and `global-state` expressions in `symbol-collision-groups` re-place
/// symbols when the zoom or global state changes, and fall back to the default
/// group when runtime evaluation fails.
#[test]
fn collision_group_expressions_re_place_on_zoom_and_global_state_changes() {
    const GROUPS: &str = "org.maplibre.mlnrs:symbol-collision-groups";
    let mut map = colliding_icons(1, 0.0);
    let pins = json!({
        "id": "pins",
        "type": "symbol",
        "source": "points",
        "layout": {"icon-image": "marker", GROUPS: ["pins"]},
    });
    let dynamic = json!({
        "id": "dynamic",
        "type": "symbol",
        "source": "points",
        "layout": {
            "icon-image": "marker",
            GROUPS: ["step", ["zoom"], ["literal", ["pins"]], 5, ["literal", ["default"]]],
        },
    });
    map.map.add_style_layer_json(&pins.to_string(), None).unwrap();
    map.map.add_style_layer_json(&dynamic.to_string(), None).unwrap();
    let shown = |map: &mut Display| {
        map.settle();
        (
            visible_symbols(map, Some("dynamic")),
            visible_symbols(map, Some("pins")),
            visible_symbols(map, Some("symbols")),
        )
    };

    assert_eq!(shown(&mut map), (1, 0, 1), "at zoom 4, dynamic is in \"pins\"");

    map.jump(CameraOptions { zoom: Some(6.0), ..CameraOptions::default() });
    assert_eq!(shown(&mut map), (1, 1, 0), "at zoom 6, dynamic switches to \"default\"");

    map.map.set_style_layer_property("dynamic", GROUPS, r#"["global-state", "groups"]"#).unwrap();
    assert_eq!(shown(&mut map), (1, 1, 0), "unset global-state falls back to \"default\"");

    map.map.set_global_state_property("groups", r#"["pins"]"#).unwrap();
    assert_eq!(shown(&mut map), (1, 0, 1), "global-state switches dynamic to \"pins\"");

    map.map.set_global_state_property("groups", r#"["default", "pins"]"#).unwrap();
    assert_eq!(shown(&mut map), (1, 0, 0), "global-state puts dynamic in both groups");

    map.map.set_global_state_property("groups", "[]").unwrap();
    assert_eq!(shown(&mut map), (1, 1, 1), "global-state [] disables collisions for dynamic");

    map.map.set_global_state_property("groups", "123").unwrap();
    assert_eq!(shown(&mut map), (1, 1, 0), "invalid global-state type falls back to \"default\"");
}

/// Layers that differ only in their collision groups place apart, each in
/// its own groups.
#[test]
fn layers_alike_but_for_their_collision_groups_place_apart() {
    const GROUPS: &str = "org.maplibre.mlnrs:symbol-collision-groups";
    let mut map = colliding_icons(1, 0.0);
    let layer = |id: &str, groups: &[&str]| {
        json!({"id": id, "type": "symbol", "source": "points", "layout": {"icon-image": "marker", GROUPS: groups}})
            .to_string()
    };
    // Under them, a layer in the lower one's group alone.
    map.map.add_style_layer_json(&layer("lower", &["a"]), Some("symbols")).unwrap();
    map.map.add_style_layer_json(&layer("upper", &["b"]), None).unwrap();
    map.map.set_style_layer_property("symbols", GROUPS, r#"["b"]"#).unwrap();
    map.settle();
    assert_eq!(visible_symbols(&mut map, Some("upper")), 1);
    assert_eq!(visible_symbols(&mut map, Some("lower")), 1, "the lower layer shares no group with the upper");
    assert_eq!(visible_symbols(&mut map, Some("symbols")), 0, "the middle layer shares the upper layer's group");
}

// MARK: - What placement reads

/// A `FeatureCollection` of points at `coordinates` (longitude, latitude),
/// with their indexes as their ids.
fn points_json(coordinates: &[(f64, f64)]) -> serde_json::Value {
    let features: Vec<_> = coordinates
        .iter()
        .enumerate()
        .map(|(id, (longitude, latitude))| {
            json!({
                "type": "Feature",
                "id": id,
                "properties": {},
                "geometry": {"type": "Point", "coordinates": [longitude, latitude]},
            })
        })
        .collect();
    json!({"type": "FeatureCollection", "features": features})
}

fn points(coordinates: &[(f64, f64)]) -> GeoJson {
    mln_rs::parse_geojson(&points_json(coordinates).to_string()).expect("GeoJSON")
}

/// A continuous map of icons, from two sources, over circles from a third.
/// Paint properties don't transition, so only placement and its fades keep
/// the map drawing.
fn labels_and_vehicles() -> Display {
    let mut map = Display::new(StillOptions::default());
    let source = |coordinates: &[(f64, f64)]| json!({"type": "geojson", "data": points_json(coordinates)});
    let style = json!({
        "version": 8,
        "transition": {"duration": 0},
        "sources": {
            "labels": source(&[(4.0, 5.0), (6.0, 5.0)]),
            "more-labels": source(&[(5.0, 4.0)]),
            "vehicles": source(&[(5.0, 6.0), (4.0, 4.0)]),
        },
        "layers": [
            {"id": "vehicles", "type": "circle", "source": "vehicles",
             "paint": {"circle-color": ["case", ["boolean", ["feature-state", "hover"], false], "red", "blue"]}},
            {"id": "labels", "type": "symbol", "source": "labels", "layout": {"icon-image": "marker"}},
            {"id": "more-labels", "type": "symbol", "source": "more-labels", "layout": {"icon-image": "marker"}},
        ],
    });
    map.load_json(&style.to_string());
    map.map.set_style_image(marker()).unwrap();
    map.map
        .set_camera_settings(&mln_engine::camera::CameraSettingsOptions {
            bearing: Some(BearingLimit::Free),
            ..Default::default()
        })
        .unwrap();
    map.jump(CameraOptions { center: Some(lat_lng(5.0, 5.0)), zoom: Some(4.0), ..CameraOptions::default() });
    map
}

/// Settles the map with every symbol at the end of its fade: until a frame
/// that it draws unasked, well after the last, places nothing and asks for
/// no frames. A change made next finds no placement to finish.
fn settle_placed(map: &mut Display) {
    map.settle();
    for _ in 0..100 {
        let before = map.event_count();
        map.advance(Duration::from_secs(1));
        let (_, status) = map.frame(DemandMode::Force);
        let status = status.expect("a forced frame renders");
        if !status.placement_changed && !status.needs_repaint {
            return;
        }
        map.settle_since(before);
    }
    panic!("the map's placement didn't settle");
}

/// A change to a map, by name.
type Change = (&'static str, fn(&mut Map));

fn set_points(map: &mut Map, source_id: &str, coordinates: &[(f64, f64)]) {
    map.set_geojson_source_data(source_id, points(coordinates)).unwrap();
}

/// Changes that no symbol's placement reads.
fn changes_that_move_no_label() -> Vec<Change> {
    vec![
        ("new data for the circles", |map| set_points(map, "vehicles", &[(5.5, 6.0), (4.5, 4.0)])),
        ("a circle paint property", |map| {
            map.set_style_layer_property("vehicles", "circle-radius", "8").unwrap();
        }),
        ("a symbol paint property placement doesn't read", |map| {
            map.set_style_layer_property("labels", "icon-opacity", "0.5").unwrap();
        }),
        ("a circle's feature state", |map| {
            let mut state = FeatureState::new();
            state.insert("hover".into(), Value::Bool(true));
            map.set_feature_state(&FeatureStateSelector::feature("vehicles", Identifier::Uint(0)), state).unwrap();
        }),
    ]
}

/// Changes to what placement places from.
fn changes_to_placement_inputs() -> Vec<Change> {
    vec![
        ("the camera", |map| {
            let camera = CameraOptions { bearing: Some(30.0), ..CameraOptions::default() };
            map.jump_to(&camera);
        }),
        ("new data for the labels", |map| set_points(map, "labels", &[(4.5, 5.0), (6.0, 5.0)])),
        ("a symbol layer's icon-translate", |map| {
            map.set_style_layer_property("labels", "icon-translate", "[10, 0]").unwrap();
        }),
        ("a symbol layer's visibility", |map| {
            map.set_style_layer_property("more-labels", "visibility", r#""none""#).unwrap();
        }),
        ("the symbol layers' order", |map| {
            map.edit_loaded_style(|style| style.move_layer("more-labels", Some("labels"))).unwrap();
        }),
    ]
}

#[test]
fn a_change_that_moves_no_label_asks_for_no_frames() {
    for (name, change) in changes_that_move_no_label() {
        let mut map = labels_and_vehicles();
        settle_placed(&mut map);
        change(&mut map.map);
        let frames = map.settle();
        assert!(!frames.iter().any(|status| status.placement_changed), "{name}: a placement ran");
        assert!(
            !frames.iter().any(|status| status.mode == RenderMode::Full && status.needs_repaint),
            "{name}: the map asked for frames after loading"
        );
    }
}

/// Draws each frame that `map` asks for until one places its symbols again.
#[track_caller]
fn place_again(map: &mut Display) {
    let since = map.event_count();
    map.frames_until(since, |_| false, |status| status.placement_changed);
}

#[test]
fn a_change_to_what_placement_reads_places_again() {
    for (name, change) in changes_to_placement_inputs() {
        eprintln!("case: {name}");
        let mut map = labels_and_vehicles();
        settle_placed(&mut map);
        change(&mut map.map);
        place_again(&mut map);
    }
}

/// The tiles of zoom 4 stay after the map shows zoom 5's, held while their
/// symbols fade out over the next two placements, which run although
/// nothing placement reads changes in between.
#[test]
fn tiles_held_for_their_fade_let_the_map_go_idle() {
    let mut map = labels_and_vehicles();
    settle_placed(&mut map);
    map.jump(CameraOptions { zoom: Some(5.0), ..CameraOptions::default() });
    let frames = map.settle();
    let placements = frames.iter().filter(|status| status.placement_changed).count();
    assert!(placements >= 2, "{placements} placements");
}

/// With no symbols to place, each frame commits the empty placement: the
/// tiles of zoom 4 are held for the two frames after the map shows zoom
/// 5's, and the map goes idle.
#[test]
fn tiles_held_with_no_symbols_to_place_let_the_map_go_idle() {
    let mut map = labels_and_vehicles();
    for layer in ["labels", "more-labels"] {
        map.map.set_style_layer_property(layer, "visibility", r#""none""#).unwrap();
    }
    map.settle();
    map.jump(CameraOptions { zoom: Some(5.0), ..CameraOptions::default() });
    map.settle();
}

/// Zooming out across integer zoom levels keeps a symbol visible on every
/// frame while departing higher-zoom tiles are held for fade-out.
#[test]
fn symbols_stay_visible_while_zooming_out_across_tile_zooms() {
    let mut map = Display::new(StillOptions::default());
    let style = json!({
        "version": 8,
        "transition": {"duration": 0},
        "sources": {
            "point": {"type": "geojson", "data": {"type": "Point", "coordinates": [5.0, 5.0]}},
        },
        "layers": [
            {"id": "bg", "type": "background", "paint": {"background-color": "#000000"}},
            {
                "id": "symbols",
                "type": "symbol",
                "source": "point",
                "layout": {"icon-image": "marker", "icon-allow-overlap": true},
            },
        ],
    });
    map.load_json(&style.to_string());
    map.map.set_style_image(marker()).unwrap();
    map.jump(CameraOptions { center: Some(lat_lng(5.0, 5.0)), zoom: Some(3.5), ..CameraOptions::default() });
    settle_placed(&mut map);

    // Visit each zoom level so tiles at z3..=z6 are loaded and cached.
    for zoom in [4.5, 5.5, 6.5] {
        map.jump(CameraOptions { zoom: Some(zoom), ..CameraOptions::default() });
        settle_placed(&mut map);
    }

    // Zoom out smoothly and quickly across cached tile zoom boundaries,
    // plus a rapid reversal across a zoom boundary.
    let zooms = (35..65)
        .rev()
        .chain((36..=55).step_by(2))
        .chain((35..55).rev().step_by(3))
        .chain([48, 52, 48, 47, 46, 45, 44, 43, 42, 41, 40])
        .map(|z| f64::from(z) / 10.0);
    for (step, zoom) in zooms.enumerate() {
        map.jump(CameraOptions { zoom: Some(zoom), ..CameraOptions::default() });
        map.advance(Duration::from_millis(16));
        map.frame(DemandMode::Force);
        let visible = map.image().data.as_chunks::<4>().0.iter().any(|p| p[0] > 0);
        assert!(visible, "symbol disappeared at step {step} (zoom {zoom:.1})");
    }
}
