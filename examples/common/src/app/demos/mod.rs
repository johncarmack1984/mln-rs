//! Registered showcases, one self-contained module per scene.

mod aerial_video;
mod city_flights;
mod data_driven;
mod drone_flight;
mod elevated_streets;
mod forecast;
mod global_atmosphere;
pub(crate) use self::forecast::sprite as forecast_sprite;
mod heat_spread;
mod highway_shields;
mod image_effects;
mod landmarks;
mod live_location;
mod open_now;
mod playback;
mod roof_gallery;
mod starfield;
mod street_names;
mod sunlight;
mod true_width;
mod weather;
mod world_flags;

use crate::app::Entry;

/// Returns every registered showcase in gallery display order.
#[must_use]
pub(super) fn gallery() -> Vec<Entry> {
    vec![
        Entry::of::<landmarks::Landmarks>(),
        Entry::of::<sunlight::Sunlight>(),
        Entry::of::<live_location::LiveLocation>(),
        Entry::of::<global_atmosphere::GlobalAtmosphere>(),
        Entry::of::<elevated_streets::ElevatedStreets>(),
        Entry::of::<drone_flight::DroneFlight>(),
        Entry::of::<aerial_video::AerialVideo>(),
        Entry::of::<forecast::Forecast>(),
        Entry::of::<weather::Weather>(),
        Entry::of::<starfield::Starfield>(),
        Entry::of::<image_effects::ImageEffects>(),
        Entry::of::<data_driven::DataDriven>(),
        Entry::of::<true_width::TrueWidth>(),
        Entry::of::<street_names::StreetNames>(),
        Entry::of::<highway_shields::HighwayShields>(),
        Entry::of::<world_flags::WorldFlags>(),
        Entry::of::<open_now::OpenNow>(),
        Entry::of::<city_flights::CityFlights>(),
        Entry::of::<roof_gallery::RoofGallery>(),
        Entry::of::<heat_spread::HeatSpread>(),
    ]
}

#[cfg(test)]
mod tests {
    use mln_style::Style;
    use mln_style::hash::HashSet;

    use super::*;
    use crate::app::{App, Panel, StyleLoad};
    use crate::registry;

    #[test]
    fn every_showcase_has_a_unique_id_plain_copy_and_serializable_controls() {
        let mut app = App::new();
        let snapshot = app.snapshot();

        let forbidden = ["org.", "EPSG", "expression", "shader", "fragment", "GeoJSON", "HOST"];
        let mut ids = HashSet::default();
        for item in &App::gallery().showcases {
            assert!(ids.insert(item.id), "duplicate showcase id: {}", item.id);
            assert_ne!(item.title, "");
            assert_ne!(item.icon, "");
            assert!(item.description.chars().count() <= 70, "description too long: {}", item.description);
            for term in forbidden {
                assert!(!item.title.contains(term), "jargon '{term}' in title: {}", item.title);
                assert!(!item.description.contains(term), "jargon '{term}' in description: {}", item.description);
            }
        }

        for entry in gallery() {
            let mut ui = crate::app::Ui::describe(crate::app::LiveCamera::default());
            (entry.create)().ui(&mut ui);
            let mut ids = HashSet::default();
            let rows = ui.rows();
            let json = serde_json::to_string(&rows).unwrap();
            assert_eq!(serde_json::from_str::<Vec<crate::app::Control>>(&json).unwrap(), rows);
            for control in rows {
                assert!(ids.insert(control.id.clone()), "{} duplicates {}", entry.info.id, control.id);
                for term in forbidden {
                    assert!(!control.label.contains(term), "jargon '{term}' in label: {}", control.label);
                }
            }
        }

        let json = serde_json::to_string(&snapshot).expect("AppSnapshot serializes to JSON");
        let round_trip: crate::app::AppSnapshot = serde_json::from_str(&json).expect("AppSnapshot deserializes");
        assert_eq!(round_trip, snapshot);
    }

    #[test]
    fn gallery_groups_cover_the_style_catalog_once_in_provider_order() {
        let gallery = App::gallery();
        let mut seen = HashSet::default();
        for group in &gallery.style_groups {
            let mut matching = crate::catalog::styles()
                .iter()
                .filter(|style| group.heading == "Other" || group.heading == style.provider);
            for key in &group.keys {
                assert!(seen.insert(key), "duplicate style {key}");
                assert!(matching.any(|style| style.key.as_ref() == Some(key)), "unexpected style {key}");
            }
        }
        assert_eq!(seen.len(), crate::catalog::styles().len());
    }

    #[test]
    fn standalone_showcase_styles_parse_against_app_registry() {
        let reg = registry();
        let style_reg = reg.style();

        let mut effects = image_effects::ImageEffects::default();
        Style::from_json(style_reg, &effects.build_style_json()).expect("image-effects neon style parses");
        effects.look = "watercolor";
        Style::from_json(style_reg, &effects.build_style_json()).expect("image-effects watercolor style parses");

        let sky = starfield::Starfield::default();
        Style::from_json(style_reg, &sky.build_style_json()).expect("night sky style parses");

        let gallery = roof_gallery::RoofGallery::default();
        Style::from_json(style_reg, &gallery.build_style_json()).expect("roof-gallery style parses");

        Style::from_json(style_reg, &forecast::Forecast::build_style_json()).expect("forecast style parses");

        let data_driven = data_driven::DataDriven::default();
        Style::from_json(style_reg, &data_driven.build_style_json()).expect("data-driven style parses");

        let true_width = true_width::TrueWidth::default();
        Style::from_json(style_reg, &true_width.build_style_json()).expect("true-width style parses");

        let street_names = street_names::StreetNames::default();
        Style::from_json(style_reg, &street_names.build_style_json()).expect("street-names style parses");

        let heat = heat_spread::HeatSpread::default();
        Style::from_json(style_reg, &heat.build_style_json()).expect("heat-spread style parses");

        let flags = world_flags::WorldFlags::default();
        Style::from_json(style_reg, &flags.build_style_json()).expect("world-flags style parses");
    }

    #[test]
    fn runtime_overlay_layers_validate_against_app_registry() {
        let reg = registry();
        let style_reg = reg.style();
        let mut style = Style::from_json(style_reg, r#"{"version":8,"sources":{},"layers":[]}"#).expect("base style");

        // `live-location`: verifies real `puck-*` paint properties parse cleanly.
        let puck = live_location::LiveLocation::default();
        style.add_layer_json(&puck.puck_layer_json(), None).expect("location puck layer parses");

        // `weather`: verifies every preset's layers parse against `org.maplibre.mlnrs.plugin.particle-overlay`
        // and live together in one style.
        let weather = weather::Weather::default();
        for json in weather.layers_json() {
            style.add_layer_json(&json, None).unwrap_or_else(|e| panic!("weather layer parses: {e}\n{json}"));
        }

        // `global-atmosphere`: verifies all three NASA video sources and blended raster layers parse.
        let atmosphere = global_atmosphere::GlobalAtmosphere::default();
        for (source_id, source_json, layer_json) in atmosphere.validation_specs() {
            let doc = format!(r#"{{"version":8,"sources":{{"{source_id}":{source_json}}},"layers":[{layer_json}]}}"#);
            Style::from_json(style_reg, &doc).unwrap_or_else(|e| panic!("atmosphere spec parses: {e}\n{doc}"));
        }

        // `aerial-video`: verifies the drone video source, raster layer, and corner-frame outline parse.
        let aerial = aerial_video::AerialVideo::default();
        let aerial_doc = format!(
            r#"{{"version":8,"sources":{{"{}":{},"app-aerial-outline":{}}},"layers":[{},{}]}}"#,
            aerial_video::VIDEO_SOURCE,
            aerial.video_source_json(),
            aerial.outline_source_json(),
            aerial.video_layer_json(),
            aerial.outline_layer_json(),
        );
        Style::from_json(style_reg, &aerial_doc).unwrap_or_else(|e| panic!("aerial spec parses: {e}\n{aerial_doc}"));
    }

    #[test]
    fn open_now_default_timestamp_is_wednesday_afternoon() {
        let demo = open_now::OpenNow::default();
        assert_eq!(demo.unix_seconds(), crate::DEFAULT_OPENING_HOURS_UNIX_SECONDS);
    }

    #[test]
    fn follow_gesture_options_anchor_zoom_and_rotate_at_camera_center() {
        use mln_engine::gestures::GestureAnchor;

        let free = crate::app::gesture_options_for_follow(false);
        assert_eq!(free.gestures.pinch.zoom_anchor, GestureAnchor::FocalPoint);
        assert_eq!(free.gestures.double_tap.anchor, GestureAnchor::FocalPoint);

        let follow = crate::app::gesture_options_for_follow(true);
        assert_eq!(follow.gestures.pinch.zoom_anchor, GestureAnchor::CameraCenter);
        assert_eq!(follow.gestures.pinch.rotate_anchor, GestureAnchor::CameraCenter);
        assert_eq!(follow.gestures.double_tap.anchor, GestureAnchor::CameraCenter);
        assert_eq!(follow.gestures.two_finger_tap.anchor, GestureAnchor::CameraCenter);
        assert_eq!(follow.gestures.tap_drag.anchor, GestureAnchor::CameraCenter);
        assert_eq!(follow.gestures.drag.rotate_anchor, GestureAnchor::CameraCenter);
    }

    #[test]
    fn live_location_ticks_smoothly_and_unlocks_on_pan() {
        use mln_engine::map::{CameraChange, CameraChangeMode, CameraChangeSource, CameraParts};
        use mln_engine::{Context, ContextOptions, MapOptions};

        use crate::app::{App, ControlKind, ControlValue, HostRequest};

        let context = Context::with_registry(&ContextOptions::default(), registry()).expect("context starts");
        let mut map = context.create_map(MapOptions::default()).expect("create map");

        let mut app = App::new();
        let _ = app.select_demo(Some("live-location"), &mut map);

        // Entering Heading mode enables center-anchored zoom and eases onto the puck.
        let effects = app.set_control("follow", ControlValue::String("heading".to_owned()), &mut map);
        assert!(effects.iter().any(|e| matches!(e, HostRequest::SetCenterAnchoredZoom(true))));

        // After the short recenter ease finishes, a single 16 ms frame steps smoothly with Jump.
        let _ = app.tick(300.0, &mut map);
        let center = map.camera().center;
        app.tick(16.0, &mut map);
        assert_ne!(map.camera().center, center);

        let follow_value = |app: &mut App| -> String {
            app.snapshot()
                .active
                .expect("active demo")
                .controls
                .into_iter()
                .find_map(|c| match (c.id.as_str(), c.kind) {
                    ("follow", ControlKind::Segmented { value, .. }) => Some(value),
                    _ => None,
                })
                .expect("follow control")
        };

        // Zoom gesture alone keeps Heading locked.
        let zoom_change = CameraChange {
            mode: CameraChangeMode::Immediate,
            source: CameraChangeSource::Gesture,
            parts: CameraParts { zoom: true, ..CameraParts::default() },
            ..CameraChange::default()
        };
        let zoom_effects = app.on_camera_change(zoom_change, &mut map);
        assert!(zoom_effects.is_empty());
        assert_eq!(follow_value(&mut app), "heading");

        // Bearing gesture steps Heading down to Follow (keeping center-anchored zoom).
        let rotate_change = CameraChange {
            mode: CameraChangeMode::Immediate,
            source: CameraChangeSource::Gesture,
            parts: CameraParts { bearing: true, ..CameraParts::default() },
            ..CameraChange::default()
        };
        let _ = app.on_camera_change(rotate_change, &mut map);
        assert_eq!(follow_value(&mut app), "follow");

        // Pan gesture disengages Follow back to Free and restores focal-point zoom.
        let pan_change = CameraChange {
            mode: CameraChangeMode::Immediate,
            source: CameraChangeSource::Gesture,
            parts: CameraParts { pan: true, ..CameraParts::default() },
            ..CameraChange::default()
        };
        let pan_effects = app.on_camera_change(pan_change, &mut map);
        assert!(pan_effects.iter().any(|e| matches!(e, HostRequest::SetCenterAnchoredZoom(false))));
        assert_eq!(follow_value(&mut app), "free");
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum PlayerEvent {
        Open(Vec<String>),
        Play,
        Pause,
        SeekMs(u128),
        Drop,
    }

    #[derive(Debug, Default)]
    struct RecordingPlayers {
        events: std::sync::Arc<parking_lot::Mutex<Vec<(usize, PlayerEvent)>>>,
        sinks: std::sync::Arc<parking_lot::Mutex<Vec<mln_engine::video::FrameSink>>>,
        next_id: std::sync::atomic::AtomicUsize,
    }

    impl RecordingPlayers {
        fn push_frame(&self, player_id: usize, time_s: f64) {
            let sink = self.sinks.lock()[player_id].clone();
            let size = mln_gfx::Size::new(1, 1);
            sink.push(mln_engine::video::VideoFrame {
                size,
                pixels: mln_engine::video::VideoPixels::rgba(size, vec![0, 0, 0, 255]),
                time: Some(time_s),
            });
        }
    }

    struct RecordingPlayer {
        id: usize,
        events: std::sync::Arc<parking_lot::Mutex<Vec<(usize, PlayerEvent)>>>,
    }

    impl mln_engine::video::VideoPlayers for RecordingPlayers {
        fn open(
            &self,
            request: mln_engine::video::OpenRequest,
        ) -> Result<Box<dyn mln_engine::video::VideoPlayer>, String> {
            let id = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.sinks.lock().push(request.frames);
            self.events.lock().push((id, PlayerEvent::Open(request.urls)));
            Ok(Box::new(RecordingPlayer { id, events: std::sync::Arc::clone(&self.events) }))
        }
    }

    impl mln_engine::video::VideoPlayer for RecordingPlayer {
        fn play(&mut self) {
            self.events.lock().push((self.id, PlayerEvent::Play));
        }

        fn pause(&mut self) {
            self.events.lock().push((self.id, PlayerEvent::Pause));
        }

        fn seek(&mut self, position: std::time::Duration) {
            self.events.lock().push((self.id, PlayerEvent::SeekMs(position.as_millis())));
        }
    }

    impl Drop for RecordingPlayer {
        fn drop(&mut self) {
            self.events.lock().push((self.id, PlayerEvent::Drop));
        }
    }

    fn loaded_map_with_players(players: std::sync::Arc<RecordingPlayers>) -> mln_engine::Map {
        use mln_engine::{Context, ContextOptions, MapOptions};

        let context = Context::with_registry(&ContextOptions::default(), registry()).expect("context starts");
        let options = MapOptions { video_players: Some(players), ..Default::default() };
        let mut map = context.create_map(options).expect("create map");
        map.load_style_json(
            r#"{
                "version": 8,
                "sources": { "pts": { "type": "geojson", "data": { "type": "FeatureCollection", "features": [] } } },
                "layers": [
                    { "id": "bg", "type": "background" },
                    { "id": "labels", "type": "symbol", "source": "pts" }
                ]
            }"#,
        );
        map
    }

    #[test]
    fn global_atmosphere_plays_concurrent_feeds_scrubs_and_reorders_without_reopening() {
        use crate::app::{App, ControlValue, HostRequest};

        let players = std::sync::Arc::new(RecordingPlayers::default());
        let mut map = loaded_map_with_players(std::sync::Arc::clone(&players));

        let mut app = App::new();
        let effects = app.select_demo(Some("global-atmosphere"), &mut map);
        assert!(effects.iter().any(|e| matches!(e, HostRequest::LoadStyle(StyleLoad::Catalog("dark")))));
        let effects = app.on_style_loaded(&mut map);
        assert!(effects.iter().any(|e| matches!(e, HostRequest::SetProjection(Some(p)) if p == "globe")));

        // Default `Both` (Clouds + Rain) preset opens two concurrent players.
        let opened_count = || players.events.lock().iter().filter(|(_, e)| matches!(e, PlayerEvent::Open(_))).count();
        assert_eq!(opened_count(), 2);

        // Layers sit beneath the symbol `labels` layer by default.
        let layer_ids =
            |map: &mln_engine::Map| -> Vec<String> { map.style().layers().map(|l| l.id().to_owned()).collect() };
        let ids = layer_ids(&map);
        let labels_pos = ids.iter().position(|id| id == "labels").expect("labels layer");
        let clouds_pos = ids.iter().position(|id| id == "app-atmosphere-clouds-layer").expect("clouds layer");
        assert!(clouds_pos < labels_pos);

        // Pausing and scrubbing while paused dispatches pause + seek to both active players.
        let _ = app.set_control("playback", ControlValue::Trigger, &mut map);
        let _ = app.set_control("timeline", ControlValue::Number(5.0), &mut map);
        {
            let log = players.events.lock();
            assert!(log.contains(&(0, PlayerEvent::Pause)));
            assert!(log.contains(&(1, PlayerEvent::Pause)));
            assert!(log.contains(&(0, PlayerEvent::SeekMs(5000))));
            assert!(log.contains(&(1, PlayerEvent::SeekMs(5000))));
        }

        // Toggling `under-labels` moves layers above labels without reopening the video players.
        let _ = app.set_control("under-labels", ControlValue::Bool(false), &mut map);
        assert_eq!(opened_count(), 2);
        let ids = layer_ids(&map);
        let labels_pos = ids.iter().position(|id| id == "labels").expect("labels layer");
        let clouds_pos = ids.iter().position(|id| id == "app-atmosphere-clouds-layer").expect("clouds layer");
        assert!(clouds_pos > labels_pos);

        // Switching to `vapor` drops the two prior players and opens a paused player sought to 5.0 s.
        let _ = app.set_control("feed", ControlValue::String("vapor".to_owned()), &mut map);
        assert_eq!(opened_count(), 3);
        {
            let log = players.events.lock();
            assert!(log.contains(&(0, PlayerEvent::Drop)));
            assert!(log.contains(&(1, PlayerEvent::Drop)));
            assert!(log.contains(&(2, PlayerEvent::Pause)));
            assert!(log.contains(&(2, PlayerEvent::SeekMs(5000))));
        }

        // Deactivating cleans up sources and restores the projection.
        let deactivate = app.select_demo(None, &mut map);
        assert!(deactivate.iter().any(|e| matches!(e, HostRequest::SetProjection(None))));
        assert!(map.source(global_atmosphere::VAPOR_SOURCE).is_none());
    }

    #[test]
    fn aerial_video_updates_coordinates_and_scrubs_without_reopening_player() {
        use mln_style::source::SourceData;
        use mln_style::sources::VideoSourceType;

        use crate::app::{App, ControlValue, HostRequest};

        let players = std::sync::Arc::new(RecordingPlayers::default());
        let mut map = loaded_map_with_players(std::sync::Arc::clone(&players));

        let mut app = App::new();
        let effects = app.select_demo(Some("aerial-video"), &mut map);
        assert!(effects.iter().any(|e| matches!(e, HostRequest::LoadStyle(StyleLoad::Catalog("liberty-3d")))));

        assert!(players.events.lock().is_empty());
        app.on_style_loaded(&mut map);
        // Opens one player with both MP4 and WebM URLs for codec fallback.
        {
            let log = players.events.lock();
            let opens: Vec<_> = log
                .iter()
                .filter_map(|(_, e)| match e {
                    PlayerEvent::Open(urls) => Some(urls.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(opens.len(), 1);
            assert_eq!(opens[0].len(), 2);
            assert!(std::path::Path::new(&opens[0][0]).extension().is_some_and(|ext| ext.eq_ignore_ascii_case("mp4")));
            assert!(std::path::Path::new(&opens[0][1]).extension().is_some_and(|ext| ext.eq_ignore_ascii_case("webm")));
        }

        let current_coords = |map: &mln_engine::Map| {
            let source = map.source(aerial_video::VIDEO_SOURCE).expect("video source");
            SourceData::<VideoSourceType>::recover(source).expect("video data").options.coordinates
        };
        let anchored = current_coords(&map);

        // Switching to oblique updates coordinates without reopening the video player.
        let _ = app.set_control("footprint", ControlValue::String("oblique".to_owned()), &mut map);
        let oblique = current_coords(&map);
        assert_ne!(oblique, anchored);

        // Buffering ticks before any decoded frame arrives do not move sweep corners.
        let _ = app.set_control("footprint", ControlValue::String("sweep".to_owned()), &mut map);
        let sweep_start = current_coords(&map);
        let _ = app.tick(500.0, &mut map);
        assert_eq!(current_coords(&map), sweep_start);

        // Once a decoded video frame arrives, sweep corners advance to its playback timestamp.
        players.push_frame(0, 2.5);
        let _ = app.tick(16.0, &mut map);
        let sweep_after_frame = current_coords(&map);
        assert_ne!(sweep_after_frame, sweep_start);

        // Pausing stops ticking, and scrubbing while paused updates both player seek and sweep corners.
        let _ = app.set_control("playback", ControlValue::Trigger, &mut map);
        assert!(!app.needs_tick());
        let _ = app.set_control("timeline", ControlValue::Number(10.0), &mut map);
        let sweep_after_scrub = current_coords(&map);
        assert_ne!(sweep_after_scrub, sweep_after_frame);
        {
            let log = players.events.lock();
            let open_count = log.iter().filter(|(_, e)| matches!(e, PlayerEvent::Open(_))).count();
            assert_eq!(open_count, 1, "coordinate updates must not reopen the video player");
            assert!(log.contains(&(0, PlayerEvent::Pause)));
            assert!(log.contains(&(0, PlayerEvent::SeekMs(10_000))));
        }
    }
    #[test]
    fn reopening_starts_fresh_and_drops_edits_from_the_previous_visit() {
        use crate::app::{ControlKind, ControlValue};
        let mut app = App::new();
        let mut map = loaded_map_with_players(std::sync::Arc::default());
        app.select_demo(Some("weather"), &mut map);
        let first = app.snapshot().active.unwrap();
        let wind = first.controls.iter().find(|c| c.id == "wind").unwrap();
        let ControlKind::Slider { value, min, max, .. } = wind.kind else { panic!("wind slider") };
        let edit = ControlValue::Number(if value == max { min } else { max });
        app.edit(Panel::Demo(first.visit).edit(&wind.id, edit.clone()), &mut map);
        assert_ne!(app.snapshot().active.unwrap().controls, first.controls);

        app.select_demo(None, &mut map);
        app.select_demo(Some(&first.id), &mut map);
        app.edit(Panel::Demo(first.visit).edit(&wind.id, edit), &mut map);
        assert_eq!(app.snapshot().active.unwrap().controls, first.controls);
    }

    #[test]
    fn changing_a_palette_keeps_the_other_controls_and_duration() {
        use crate::app::ControlValue;
        let mut app = App::new();
        let mut map = loaded_map_with_players(std::sync::Arc::default());
        let requests = app.select_demo(Some("data-driven"), &mut map);
        finish_load(&mut app, &mut map, requests);
        let _ = app.set_control("duration", ControlValue::Number(1700.0), &mut map);
        for (key, value) in [("roads", "class"), ("width", "minor"), ("buildings", "height"), ("roads", "surface")] {
            let _ = app.set_control(key, ControlValue::String(value.to_owned()), &mut map);
        }
        let read = |id, name| {
            let json = map.style().layer_property_json(id, name).unwrap().unwrap();
            serde_json::from_str::<serde_json::Value>(&json).unwrap()
        };
        assert_eq!(read("dd-roads", "line-color")[1][1], "surface");
        assert_eq!(read("dd-roads", "line-width")[0], "interpolate");
        assert_eq!(read("dd-buildings", "fill-extrusion-color")[0], "interpolate");
        for (layer, property) in [
            ("dd-roads", "line-width-transition"),
            ("dd-roads", "line-color-transition"),
            ("dd-buildings", "fill-extrusion-color-transition"),
        ] {
            assert_eq!(read(layer, property)["duration"].as_f64(), Some(1700.0));
        }
    }

    #[test]
    fn heat_radius_slider_updates_the_layer_within_its_advertised_range() {
        use crate::app::ControlValue;
        let mut app = App::new();
        let mut map = loaded_map_with_players(std::sync::Arc::default());
        let requests = app.select_demo(Some("heat-spread"), &mut map);
        finish_load(&mut app, &mut map, requests);
        let sheet = app.snapshot().active.unwrap();
        for (input, expected) in [(23.0, 23.0), (200.0, 60.0)] {
            app.edit(Panel::Demo(sheet.visit).edit("radius", ControlValue::Number(input)), &mut map);
            let radius = map.style().layer_property_json("heat", "heatmap-radius").unwrap().unwrap();
            assert_eq!(radius.parse::<f64>().unwrap(), expected);
        }
    }

    fn finish_load(app: &mut App, map: &mut mln_engine::Map, requests: Vec<crate::app::HostRequest>) {
        for request in requests {
            if let crate::app::HostRequest::LoadStyle(load) = request {
                app.load_style(load, map);
            }
        }
        app.finish_style(map, None);
    }

    #[test]
    fn picking_a_style_keeps_overlays_but_replaces_standalone_scenes_and_their_cameras() {
        let mut app = App::new();
        let mut map = loaded_map_with_players(std::sync::Arc::default());
        app.select_demo(Some("weather"), &mut map);
        let visit = app.snapshot().active.unwrap().visit;
        let requests = app.pick_style(crate::catalog::style_for("osm-carto"), &mut map);
        finish_load(&mut app, &mut map, requests);
        assert_eq!(app.snapshot().active.unwrap().visit, visit);
        assert_eq!(app.active_demo_id(), Some("weather"));

        let requests = app.select_demo(Some("roof-gallery"), &mut map);
        finish_load(&mut app, &mut map, requests);
        let arctic = crate::catalog::style_for("arctic");
        let camera = arctic.camera.unwrap();
        let requests = app.pick_style(arctic, &mut map);
        finish_load(&mut app, &mut map, requests);
        assert_eq!(app.active_demo_id(), None);
        assert_eq!(app.style().key.as_deref(), Some("arctic"));
        let actual = map.camera();
        assert!((actual.center.latitude() - camera.center.latitude()).abs() < 1e-8);
        assert!((actual.center.longitude() - camera.center.longitude()).abs() < 1e-8);
        assert!((actual.zoom - camera.zoom).abs() < 1e-8);
    }

    #[test]
    fn switching_between_standalone_demos_keeps_the_original_catalog_view() {
        use mln_engine::camera::{CameraOptions, CameraUpdate};
        use mln_style::geo::LatLng;

        let mut app = App::with_style(crate::catalog::style_for("osm-carto"));
        let mut map = loaded_map_with_players(std::sync::Arc::default());
        let center = LatLng::new(41.0, 12.0).unwrap();
        map.update_camera(&CameraUpdate {
            camera: CameraOptions { center: Some(center), zoom: Some(11.0), ..Default::default() },
            ..Default::default()
        });
        let original = map.camera();
        for name in ["roof-gallery", "true-width"] {
            let requests = app.select_demo(Some(name), &mut map);
            finish_load(&mut app, &mut map, requests);
        }
        assert_ne!(map.camera().center, original.center);
        let requests = app.select_demo(None, &mut map);
        finish_load(&mut app, &mut map, requests);
        assert_eq!(app.style().key.as_deref(), Some("osm-carto"));
        assert!(map.source("osm").is_some());
        assert_eq!(map.camera().center, original.center);
        assert_eq!(map.camera().zoom, original.zoom);
    }

    #[test]
    fn a_video_button_toggles_the_playback_shown_in_the_sheet() {
        use crate::app::{ControlKind, ControlValue};
        let mut app = App::new();
        let mut map = loaded_map_with_players(std::sync::Arc::default());
        app.select_demo(Some("aerial-video"), &mut map);
        app.finish_style(&mut map, None);
        let sheet = app.snapshot().active.unwrap();
        let button = sheet.controls.iter().find(|c| matches!(c.kind, ControlKind::Play { .. })).unwrap();
        for expected in [false, true] {
            app.edit(Panel::Demo(sheet.visit).edit(&button.id, ControlValue::Trigger), &mut map);
            let snapshot = app.snapshot().active.unwrap();
            assert!(
                snapshot
                    .controls
                    .iter()
                    .any(|row| matches!(row.kind, ControlKind::Play { playing, .. } if playing == expected))
            );
            assert_eq!(app.needs_tick(), expected);
        }
    }
}
