//! Registered showcases, one self-contained module per scene.

mod city_flights;
mod forecast;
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
        assert_eq!(snapshot.showcases.len(), 12);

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

        // `weather`: verifies every preset's layers parse against `org.maplibre.particle-overlay`
        // and live together in one style.
        let weather = weather::WeatherProbe::default();
        for json in weather.layers_json() {
            style.add_layer_json(&json, None).unwrap_or_else(|e| panic!("weather layer parses: {e}\n{json}"));
        }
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
}
