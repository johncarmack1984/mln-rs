//! An illustrative terrain-following route around the Monument Valley buttes.

use std::sync::Arc;

use geo_types::{Geometry, LineString};
use mln_builtins::sources::geojson as geojson_source;
use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_style::feature::geojson::GeoJson;
use mln_style::geo::LatLng;
use mln_style::sources::geojson::GeoJSONOptions;
use mln_style::types::HeightMode;
use serde_json::json;

use crate::app::{Base, Demo, DemoInfo, Scene, Ui};

const FLIGHT: &str = "app-flight";
const TRACK: &str = "app-ground-track";
const EDGE: &str = "app-flight-edge";
const ALIGNMENT: &str = "org.maplibre.mlnrs:line-pitch-alignment";

// Synthetic waypoints, in longitude and latitude. Both ends have a
// vertical leg between the terrain and cruising height.
const PATH: [[f64; 2]; 16] = [
    [-110.099, 36.9835],
    [-110.096, 36.987],
    [-110.092, 36.9886],
    [-110.0914, 36.991],
    [-110.094, 36.993],
    [-110.098, 36.992],
    [-110.0995, 36.989],
    [-110.091, 36.981],
    [-110.087, 36.978],
    [-110.082, 36.98],
    [-110.079, 36.984],
    [-110.069, 36.984],
    [-110.065, 36.9865],
    [-110.066, 36.991],
    [-110.071, 36.992],
    [-110.075, 36.988],
];

pub(crate) struct DroneFlight {
    clearance: f64,
    alignment: &'static str,
    track: bool,
}

impl Default for DroneFlight {
    fn default() -> Self {
        Self { clearance: 240.0, alignment: "viewport", track: true }
    }
}

impl DroneFlight {
    fn route_json(&self) -> serde_json::Value {
        let mut coordinates = Vec::with_capacity(PATH.len() + 2);
        coordinates.push(json!(PATH[0]));
        coordinates.extend(PATH.map(|[x, y]| json!([x, y, self.clearance])));
        coordinates.push(json!(PATH[PATH.len() - 1]));
        json!({ "type": "LineString", "coordinates": coordinates })
    }

    fn route(&self) -> GeoJson {
        let mut coords = Vec::with_capacity(PATH.len() + 2);
        let mut heights = Vec::with_capacity(PATH.len() + 2);
        coords.push(geo_types::Coord { x: PATH[0][0], y: PATH[0][1] });
        heights.push(0.0_f32);
        for [x, y] in PATH {
            coords.push(geo_types::Coord { x, y });
            heights.push(self.clearance as f32);
        }
        let last = PATH[PATH.len() - 1];
        coords.push(geo_types::Coord { x: last[0], y: last[1] });
        heights.push(0.0_f32);
        GeoJson::Geometry { geometry: Geometry::LineString(LineString::new(coords)), heights: Some(heights) }
    }

    fn attach(&self, cx: &mut Scene<'_>) {
        if cx.map.source(FLIGHT).is_some() {
            return;
        }
        cx.add_source_json(
            TRACK,
            &json!({
                "type": "geojson", "data": { "type": "LineString", "coordinates": PATH }
            })
            .to_string(),
        );
        cx.add_layer_json(
            &json!({
                "id": TRACK, "source": TRACK, "type": "line",
                "layout": { "visibility": if self.track { "visible" } else { "none" } },
                "paint": { "line-color": "#fff9df", "line-width": 3, "line-dasharray": [2, 2] }
            })
            .to_string(),
            None,
        );
        cx.add_source_json(
            FLIGHT,
            &json!({
                "type": "geojson", "heightMode": "ground", "lineMetrics": true, "data": self.route_json()
            })
            .to_string(),
        );
        for (id, paint) in [
            (EDGE, json!({ "line-color": "#102039", "line-width": 10 })),
            (
                FLIGHT,
                json!({
                    "line-width": 6,
                    "line-gradient": ["interpolate", ["linear"], ["line-progress"],
                        0, "#15c1ff", 0.48, "#23ffbc", 1, "#ffdf42"]
                }),
            ),
        ] {
            cx.add_layer_json(
                &json!({
                    "id": id, "type": "line", "source": FLIGHT, "paint": paint,
                    "layout": { "line-join": "round", "line-cap": "round", (ALIGNMENT): self.alignment }
                })
                .to_string(),
                None,
            );
        }
    }
}

impl Demo for DroneFlight {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "drone-flight",
            title: "Drone flight",
            icon: "navigation",
            description: "Raise a flight path above the buttes of Monument Valley.",
            base: Base::Catalog("satellite-3d"),
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        ui.stat("route", "Simulated flight · Blue takeoff to yellow landing");
        if let Some(cx) = ui.slider("clearance", "Height above ground", &mut self.clearance, 0.0..=500.0, 10.0, " m") {
            let options = Arc::new(GeoJSONOptions {
                height_mode: Some(HeightMode::Ground),
                line_metrics: true,
                ..Default::default()
            });
            cx.edit_style(|style| {
                let data = geojson_source::create_geojson_data(self.route(), &options)?;
                style.apply(geojson_source::set_data(FLIGHT, Some(data)))
            });
        }
        if let Some(cx) =
            ui.choice("alignment", "Line faces", &mut self.alignment, [("viewport", "Screen"), ("map", "Map")])
        {
            for layer in [EDGE, FLIGHT] {
                cx.set_layer_property(layer, ALIGNMENT, &json!(self.alignment).to_string());
            }
        }
        if let Some(cx) = ui.switch("track", "Show ground track", &mut self.track) {
            cx.set_layer_property(TRACK, "visibility", if self.track { r#""visible""# } else { r#""none""# });
        }
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        cx.camera(CameraUpdate {
            mode: CameraUpdateMode::Jump,
            camera: CameraOptions {
                center: LatLng::new(36.985, -110.0835).ok(),
                zoom: Some(13.7),
                pitch: Some(60.0),
                bearing: Some(20.0),
                roll: Some(0.0),
                ..Default::default()
            },
            ..Default::default()
        });
    }

    fn setup(&mut self, cx: &mut Scene<'_>) {
        self.attach(cx);
    }

    fn close(&mut self, cx: &mut Scene<'_>) {
        for layer in [FLIGHT, EDGE, TRACK] {
            cx.remove_layer(layer);
        }
        cx.remove_source(FLIGHT);
        cx.remove_source(TRACK);
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};

    use super::*;
    use crate::app::{App, ControlValue};

    #[test]
    fn changing_clearance_moves_the_flight_and_leaves_the_ground_track_in_place() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        map.set_style_json(r#"{"version":8,"sources":{},"layers":[]}"#).unwrap();
        let mut app = App::new();
        app.select_demo(Some("drone-flight"), &mut map);
        app.on_style_loaded(&mut map);
        app.set_control("clearance", ControlValue::Number(320.0), &mut map);
        app.set_control("alignment", ControlValue::String("map".into()), &mut map);
        let flight = geojson_source::geojson_data(map.source(FLIGHT).unwrap()).unwrap();
        assert_eq!(flight.height_range().unwrap().max, 320.0);
        for layer in [EDGE, FLIGHT] {
            assert_eq!(map.style().layer_property_json(layer, ALIGNMENT).unwrap().as_deref(), Some(r#""map""#));
        }
        assert!(map.style().layer(TRACK).is_some());
        app.select_demo(None, &mut map);
        assert!(map.source(FLIGHT).is_none());
        assert!(map.source(TRACK).is_none());
    }
}
