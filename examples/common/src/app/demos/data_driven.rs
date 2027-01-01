//! Showcase: "Data-driven transitions".
//!
//! Switches real OpenFreeMap roads and buildings between constant and
//! data-driven paint values, which fade feature by feature instead of
//! jumping, colors and widths alike. Picking another option before a fade
//! ends starts the next fade from what shows.

use mln_wire::json;
use mln_wire::json::Value;

use crate::app::{Base, Demo, DemoInfo, Scene, Ui};

const ROADS: &str = "dd-roads";
const BUILDINGS: &str = "dd-buildings";

pub(crate) struct DataDriven {
    roads: &'static str,
    width: &'static str,
    buildings: &'static str,
    duration_ms: f64,
}

impl Default for DataDriven {
    fn default() -> Self {
        Self { roads: "plain", width: "even", buildings: "plain", duration_ms: 1000.0 }
    }
}

impl DataDriven {
    fn road_color(&self) -> Value {
        match self.roads {
            "class" => json!([
                "match",
                ["get", "class"],
                ["motorway", "trunk"],
                "#e8590c",
                "primary",
                "#f59f00",
                "secondary",
                "#37b24d",
                "tertiary",
                "#1c7ed6",
                "minor",
                "#7048e8",
                "#adb5bd"
            ]),
            "surface" => json!(["match", ["get", "surface"], "unpaved", "#a0522d", "paved", "#343a40", "#ced4da"]),
            "brunnel" => json!(["match", ["get", "brunnel"], "bridge", "#d6336c", "tunnel", "#1098ad", "#ced4da"]),
            _ => json!("#7c8796"),
        }
    }

    fn road_width(&self) -> Value {
        let at = |z12: Value, z18: Value| json!(["interpolate", ["exponential", 1.5], ["zoom"], 12, z12, 18, z18]);
        match self.width {
            "class" => at(
                json!(["match", ["get", "class"], ["motorway", "trunk", "primary"], 2, 1]),
                json!([
                    "match",
                    ["get", "class"],
                    ["motorway", "trunk", "primary"],
                    26,
                    ["secondary", "tertiary"],
                    16,
                    5
                ]),
            ),
            "minor" => at(
                json!(["match", ["get", "class"], ["minor", "service"], 2, 0.5]),
                json!(["match", ["get", "class"], ["minor", "service"], 22, 4]),
            ),
            _ => at(json!(1), json!(8)),
        }
    }

    fn building_color(&self) -> Value {
        match self.buildings {
            "height" => json!([
                "interpolate",
                ["linear"],
                ["coalesce", ["get", "render_height"], 0],
                0,
                "#fff3bf",
                30,
                "#ffa94d",
                100,
                "#e8590c",
                300,
                "#862e9c"
            ]),
            "colour" => json!(["to-color", ["coalesce", ["get", "colour"], "#d0d4db"], "#d0d4db"]),
            _ => json!("#d0d4db"),
        }
    }

    fn transition(&self) -> Value {
        json!({ "duration": self.duration_ms.round(), "delay": 0 })
    }

    pub(super) fn build_style_json(&self) -> String {
        let transition = self.transition();
        json!({
            "version": 8,
            "name": "OpenFreeMap · Data-driven transitions",
            "sources": {
                "openmaptiles": { "type": "vector", "url": "https://tiles.openfreemap.org/planet" }
            },
            "layers": [
                { "id": "bg", "type": "background", "paint": { "background-color": "#f4f5f7" } },
                {
                    "id": "water", "type": "fill", "source": "openmaptiles", "source-layer": "water",
                    "paint": { "fill-color": "#cfe2f3" }
                },
                {
                    "id": "parks", "type": "fill", "source": "openmaptiles", "source-layer": "park",
                    "paint": { "fill-color": "#dcecd8" }
                },
                {
                    "id": ROADS, "type": "line", "source": "openmaptiles", "source-layer": "transportation",
                    "layout": { "line-cap": "round", "line-join": "round" },
                    "paint": {
                        "line-width": self.road_width(),
                        "line-width-transition": &transition,
                        "line-color": self.road_color(),
                        "line-color-transition": &transition,
                    }
                },
                {
                    "id": BUILDINGS, "type": "fill-extrusion", "source": "openmaptiles", "source-layer": "building",
                    "minzoom": 14,
                    "paint": {
                        "fill-extrusion-color": self.building_color(),
                        "fill-extrusion-color-transition": &transition,
                        "fill-extrusion-height": ["coalesce", ["get", "render_height"], 0],
                        "fill-extrusion-base": ["coalesce", ["get", "render_min_height"], 0],
                        "fill-extrusion-opacity": 0.9
                    }
                }
            ]
        })
        .to_string()
    }

    fn sync_transitions(&self, cx: &mut Scene<'_>) {
        let transition = self.transition().to_string();
        cx.set_layer_property(ROADS, "line-color-transition", &transition);
        cx.set_layer_property(ROADS, "line-width-transition", &transition);
        cx.set_layer_property(BUILDINGS, "fill-extrusion-color-transition", &transition);
    }
}

impl Demo for DataDriven {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "data-driven",
            title: "Data-driven transitions",
            icon: "palette",
            description: "Change road widths and colors as buildings fade between palettes.",
            base: Base::Standalone,
        }
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        cx.load_json(self.build_style_json(), false);
        cx.ease_to(40.7549, -73.9840, 15.5, 50.0, -29.0);
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        if let Some(cx) = ui.choice(
            "roads",
            "Road color",
            &mut self.roads,
            [("plain", "Plain"), ("class", "Class"), ("surface", "Surface"), ("brunnel", "Bridges")],
        ) {
            cx.set_layer_property(ROADS, "line-color", &self.road_color().to_string());
        }
        if let Some(cx) = ui.choice(
            "width",
            "Road width",
            &mut self.width,
            [("even", "Even"), ("class", "Major roads"), ("minor", "Side streets")],
        ) {
            cx.set_layer_property(ROADS, "line-width", &self.road_width().to_string());
        }
        if let Some(cx) = ui.choice(
            "buildings",
            "Building color",
            &mut self.buildings,
            [("plain", "Plain"), ("height", "Height"), ("colour", "OSM color")],
        ) {
            cx.set_layer_property(BUILDINGS, "fill-extrusion-color", &self.building_color().to_string());
        }
        if let Some((v, cx)) = ui.slider_display(
            "duration",
            "Transition",
            self.duration_ms,
            0.0..=4000.0,
            100.0,
            format!("{:.1} s", self.duration_ms / 1000.0),
        ) {
            self.duration_ms = v;
            self.sync_transitions(cx);
        }
        ui.stat("hint", "Try another color while the first change is still fading.");
    }
}
