//! Registered showcases, one self-contained module per scene.

mod aerial_video;
mod city_flights;
mod forecast;
mod global_atmosphere;
mod heat_spread;
mod image_effects;
mod landmarks;
mod live_location;
mod open_now;
mod roof_gallery;
mod starfield;
mod street_names;
mod true_width;
mod weather;

use crate::lab::Probe;

/// Returns every registered showcase in gallery display order.
#[must_use]
pub(crate) fn all_probes() -> Vec<Box<dyn Probe>> {
    vec![
        Box::new(landmarks::LandmarksProbe::default()),
        Box::new(live_location::LiveLocationProbe::default()),
        Box::new(global_atmosphere::GlobalAtmosphereProbe::default()),
        Box::new(aerial_video::AerialVideoProbe::default()),
        Box::new(forecast::ForecastProbe::default()),
        Box::new(weather::WeatherProbe::default()),
        Box::new(starfield::StarfieldProbe::default()),
        Box::new(image_effects::ImageEffectsProbe::default()),
        Box::new(true_width::TrueWidthProbe::default()),
        Box::new(street_names::StreetNamesProbe::default()),
        Box::new(open_now::OpenNowProbe::default()),
        Box::new(city_flights::CityFlightsProbe::default()),
        Box::new(roof_gallery::RoofGalleryProbe::default()),
        Box::new(heat_spread::HeatSpreadProbe::default()),
    ]
}

#[cfg(test)]
mod tests {
    use mln_style::Style;
    use mln_style::hash::HashSet;

    use super::*;
    use crate::lab::{HostState, Lab};
    use crate::registry;

    #[test]
    fn every_showcase_has_a_unique_id_plain_copy_and_serializable_controls() {
        let lab = Lab::new();
        let snapshot = lab.snapshot();
        assert_eq!(snapshot.showcases.len(), 14);

        let forbidden = ["org.", "EPSG", "expression", "shader", "fragment", "GeoJSON", "HOST"];
        let mut ids = HashSet::default();
        for item in &snapshot.showcases {
            assert!(ids.insert(item.id.as_str()), "duplicate showcase id: {}", item.id);
            assert_ne!(item.title, "");
            assert_ne!(item.icon, "");
            assert!(item.description.chars().count() <= 70, "description too long: {}", item.description);
            for term in forbidden {
                assert!(!item.title.contains(term), "jargon '{term}' in title: {}", item.title);
                assert!(!item.description.contains(term), "jargon '{term}' in description: {}", item.description);
            }
        }

        let host = HostState::default();
        for probe in all_probes() {
            for control in probe.controls(&host) {
                for term in forbidden {
                    assert!(!control.label.contains(term), "jargon '{term}' in label: {}", control.label);
                }
            }
        }

        let json = serde_json::to_string(&snapshot).expect("LabSnapshot serializes to JSON");
        let round_trip: crate::lab::LabSnapshot = serde_json::from_str(&json).expect("LabSnapshot deserializes");
        assert_eq!(round_trip, snapshot);
    }

    #[test]
    fn standalone_showcase_styles_parse_against_lab_registry() {
        let reg = registry();
        let style_reg = reg.style();

        let mut effects = image_effects::ImageEffectsProbe::default();
        Style::from_json(style_reg, &effects.build_style_json()).expect("image-effects neon style parses");
        effects.look = "watercolor".to_owned();
        Style::from_json(style_reg, &effects.build_style_json()).expect("image-effects watercolor style parses");

        let sky = starfield::StarfieldProbe::default();
        Style::from_json(style_reg, &sky.build_style_json()).expect("night sky style parses");

        let gallery = roof_gallery::RoofGalleryProbe::default();
        Style::from_json(style_reg, &gallery.build_style_json()).expect("roof-gallery style parses");

        Style::from_json(style_reg, &forecast::ForecastProbe::build_style_json()).expect("forecast style parses");

        let true_width = true_width::TrueWidthProbe::default();
        Style::from_json(style_reg, &true_width.build_style_json()).expect("true-width style parses");

        let street_names = street_names::StreetNamesProbe::default();
        Style::from_json(style_reg, &street_names.build_style_json()).expect("street-names style parses");

        let heat = heat_spread::HeatSpreadProbe::default();
        Style::from_json(style_reg, &heat.build_style_json()).expect("heat-spread style parses");
    }

    #[test]
    fn runtime_overlay_layers_validate_against_lab_registry() {
        let reg = registry();
        let style_reg = reg.style();
        let mut style = Style::from_json(style_reg, r#"{"version":8,"sources":{},"layers":[]}"#).expect("base style");

        // `live-location`: verifies real `puck-*` paint properties parse cleanly.
        let puck = live_location::LiveLocationProbe::default();
        style.add_layer_json(&puck.puck_layer_json(), None).expect("location puck layer parses");

        // `weather`: verifies every preset's layers parse against `org.maplibre.mlnrs.plugin.particle-overlay`
        // and live together in one style.
        let weather = weather::WeatherProbe::default();
        for json in weather.layers_json() {
            style.add_layer_json(&json, None).unwrap_or_else(|e| panic!("weather layer parses: {e}\n{json}"));
        }

        // `global-atmosphere`: verifies all three NASA video sources and blended raster layers parse.
        let atmosphere = global_atmosphere::GlobalAtmosphereProbe::default();
        for (source_id, source_json, layer_json) in atmosphere.validation_specs() {
            let doc = format!(r#"{{"version":8,"sources":{{"{source_id}":{source_json}}},"layers":[{layer_json}]}}"#);
            Style::from_json(style_reg, &doc).unwrap_or_else(|e| panic!("atmosphere spec parses: {e}\n{doc}"));
        }

        // `aerial-video`: verifies the drone video source, raster layer, and corner-frame outline parse.
        let aerial = aerial_video::AerialVideoProbe::default();
        let aerial_doc = format!(
            r#"{{"version":8,"sources":{{"{}":{},"lab-aerial-outline":{}}},"layers":[{},{}]}}"#,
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
        let probe = open_now::OpenNowProbe::default();
        assert_eq!(probe.unix_seconds(), crate::DEFAULT_OPENING_HOURS_UNIX_SECONDS);
    }

    #[test]
    fn follow_gesture_options_anchor_zoom_and_rotate_at_camera_center() {
        use mln_engine::gestures::GestureAnchor;

        let free = crate::lab::gesture_options_for_follow(false);
        assert_eq!(free.gestures.pinch.zoom_anchor, GestureAnchor::FocalPoint);
        assert_eq!(free.gestures.double_tap.anchor, GestureAnchor::FocalPoint);

        let follow = crate::lab::gesture_options_for_follow(true);
        assert_eq!(follow.gestures.pinch.zoom_anchor, GestureAnchor::CameraCenter);
        assert_eq!(follow.gestures.pinch.rotate_anchor, GestureAnchor::CameraCenter);
        assert_eq!(follow.gestures.double_tap.anchor, GestureAnchor::CameraCenter);
        assert_eq!(follow.gestures.two_finger_tap.anchor, GestureAnchor::CameraCenter);
        assert_eq!(follow.gestures.tap_drag.anchor, GestureAnchor::CameraCenter);
        assert_eq!(follow.gestures.drag.rotate_anchor, GestureAnchor::CameraCenter);
    }

    #[test]
    fn live_location_ticks_smoothly_and_unlocks_on_pan() {
        use mln_engine::camera::CameraUpdateMode;
        use mln_engine::map::{CameraChange, CameraChangeMode, CameraChangeSource, CameraParts};
        use mln_engine::{Context, ContextOptions, MapOptions};

        use crate::lab::{ControlKind, ControlValue, Lab, LabEffect};

        let context = Context::with_registry(&ContextOptions::default(), registry()).expect("context starts");
        let mut map = context.create_map(MapOptions::default()).expect("create map");

        let mut lab = Lab::new();
        let _ = lab.select_probe(Some("live-location"), &mut map);

        // Entering Heading mode enables center-anchored zoom and eases onto the puck.
        let effects = lab.set_control("follow", ControlValue::String("heading".to_owned()), &mut map);
        assert!(effects.iter().any(|e| matches!(e, LabEffect::SetCenterAnchoredZoom(true))));
        assert!(effects.iter().any(|e| matches!(e, LabEffect::Camera(u) if u.mode == CameraUpdateMode::Ease)));

        // After the short recenter ease finishes, a single 16 ms frame steps smoothly with Jump.
        let _ = lab.tick(300.0, &mut map);
        let frame_effects = lab.tick(16.0, &mut map);
        assert!(
            frame_effects.iter().any(|e| matches!(e, LabEffect::Camera(u) if u.mode == CameraUpdateMode::Jump)),
            "expected per-frame Jump camera update in Heading mode"
        );

        let follow_value = |lab: &Lab| -> String {
            lab.snapshot()
                .active
                .expect("active probe")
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
        let zoom_effects = lab.on_camera_change(zoom_change, &mut map);
        assert!(zoom_effects.is_empty());
        assert_eq!(follow_value(&lab), "heading");

        // Bearing gesture steps Heading down to Follow (keeping center-anchored zoom).
        let rotate_change = CameraChange {
            mode: CameraChangeMode::Immediate,
            source: CameraChangeSource::Gesture,
            parts: CameraParts { bearing: true, ..CameraParts::default() },
            ..CameraChange::default()
        };
        let _ = lab.on_camera_change(rotate_change, &mut map);
        assert_eq!(follow_value(&lab), "follow");

        // Pan gesture disengages Follow back to Free and restores focal-point zoom.
        let pan_change = CameraChange {
            mode: CameraChangeMode::Immediate,
            source: CameraChangeSource::Gesture,
            parts: CameraParts { pan: true, ..CameraParts::default() },
            ..CameraChange::default()
        };
        let pan_effects = lab.on_camera_change(pan_change, &mut map);
        assert!(pan_effects.iter().any(|e| matches!(e, LabEffect::SetCenterAnchoredZoom(false))));
        assert_eq!(follow_value(&lab), "free");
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
        use crate::lab::{ControlValue, Lab, LabEffect};

        let players = std::sync::Arc::new(RecordingPlayers::default());
        let mut map = loaded_map_with_players(std::sync::Arc::clone(&players));

        let mut lab = Lab::new();
        let effects = lab.select_probe(Some("global-atmosphere"), &mut map);
        assert!(effects.iter().any(|e| matches!(e, LabEffect::LoadCatalogStyle("dark"))));
        assert!(effects.iter().any(|e| matches!(e, LabEffect::SetProjection(Some(p)) if p == "globe")));

        // Default `Both` (Clouds + Rain) preset opens two concurrent players.
        let opened_count = || players.events.lock().iter().filter(|(_, e)| matches!(e, PlayerEvent::Open(_))).count();
        assert_eq!(opened_count(), 2);

        // Layers sit beneath the symbol `labels` layer by default.
        let layer_ids =
            |map: &mln_engine::Map| -> Vec<String> { map.style().layers().map(|l| l.id().to_owned()).collect() };
        let ids = layer_ids(&map);
        let labels_pos = ids.iter().position(|id| id == "labels").expect("labels layer");
        let clouds_pos = ids.iter().position(|id| id == "lab-atmosphere-clouds-layer").expect("clouds layer");
        assert!(clouds_pos < labels_pos);

        // Pausing and scrubbing while paused dispatches pause + seek to both active players.
        let _ = lab.set_control("playback", ControlValue::Bool(false), &mut map);
        let _ = lab.set_control("timeline", ControlValue::Number(5.0), &mut map);
        {
            let log = players.events.lock();
            assert!(log.contains(&(0, PlayerEvent::Pause)));
            assert!(log.contains(&(1, PlayerEvent::Pause)));
            assert!(log.contains(&(0, PlayerEvent::SeekMs(5000))));
            assert!(log.contains(&(1, PlayerEvent::SeekMs(5000))));
        }

        // Toggling `under-labels` moves layers above labels without reopening the video players.
        let _ = lab.set_control("under-labels", ControlValue::Bool(false), &mut map);
        assert_eq!(opened_count(), 2);
        let ids = layer_ids(&map);
        let labels_pos = ids.iter().position(|id| id == "labels").expect("labels layer");
        let clouds_pos = ids.iter().position(|id| id == "lab-atmosphere-clouds-layer").expect("clouds layer");
        assert!(clouds_pos > labels_pos);

        // Switching to `vapor` drops the two prior players and opens a paused player sought to 5.0 s.
        let _ = lab.set_control("feed", ControlValue::String("vapor".to_owned()), &mut map);
        assert_eq!(opened_count(), 3);
        {
            let log = players.events.lock();
            assert!(log.contains(&(0, PlayerEvent::Drop)));
            assert!(log.contains(&(1, PlayerEvent::Drop)));
            assert!(log.contains(&(2, PlayerEvent::Pause)));
            assert!(log.contains(&(2, PlayerEvent::SeekMs(5000))));
        }

        // Deactivating cleans up sources and restores the projection.
        let deactivate = lab.select_probe(None, &mut map);
        assert!(deactivate.iter().any(|e| matches!(e, LabEffect::SetProjection(None))));
        assert!(map.source(global_atmosphere::VAPOR_SOURCE).is_none());
    }

    #[test]
    fn aerial_video_updates_coordinates_and_scrubs_without_reopening_player() {
        use mln_style::source::SourceData;
        use mln_style::sources::VideoSourceType;

        use crate::lab::{ControlValue, Lab, LabEffect};

        let players = std::sync::Arc::new(RecordingPlayers::default());
        let mut map = loaded_map_with_players(std::sync::Arc::clone(&players));

        let mut lab = Lab::new();
        let effects = lab.select_probe(Some("aerial-video"), &mut map);
        assert!(effects.iter().any(|e| matches!(e, LabEffect::LoadCatalogStyle("liberty-3d"))));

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
        let _ = lab.set_control("footprint", ControlValue::String("oblique".to_owned()), &mut map);
        let oblique = current_coords(&map);
        assert_ne!(oblique, anchored);

        // Buffering ticks before any decoded frame arrives do not move sweep corners.
        let _ = lab.set_control("footprint", ControlValue::String("sweep".to_owned()), &mut map);
        let sweep_start = current_coords(&map);
        let _ = lab.tick(500.0, &mut map);
        assert_eq!(current_coords(&map), sweep_start);

        // Once a decoded video frame arrives, sweep corners advance to its playback timestamp.
        players.push_frame(0, 2.5);
        let _ = lab.tick(16.0, &mut map);
        let sweep_after_frame = current_coords(&map);
        assert_ne!(sweep_after_frame, sweep_start);

        // Pausing stops ticking, and scrubbing while paused updates both player seek and sweep corners.
        let _ = lab.set_control("playback", ControlValue::Bool(false), &mut map);
        assert!(!lab.needs_tick());
        let _ = lab.set_control("timeline", ControlValue::Number(10.0), &mut map);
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
}
