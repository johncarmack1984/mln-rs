//! Showcase: "Line and area heatmaps" (`heatmap-geometry-mode`).
//!
//! Heatmaps of real points, lines and polygons, each drawn as points at
//! their vertices, spread along lines, or spread over areas. Every scene
//! has a natural mode, and switching modes shows what the others draw.

use mln_wire::json;
use mln_wire::json::{Object, Value};

use crate::app::{Base, Demo, DemoInfo, PlaceItem, Scene, Ui};

/// USGS earthquakes, the data of GL JS's heatmap example.
const EARTHQUAKES_URL: &str = "https://maplibre.org/maplibre-gl-js/docs/assets/earthquakes.geojson";

/// The layer this showcase edits.
const HEAT_LAYER: &str = "heat";

/// Where a scene's features come from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Data {
    Earthquakes,
    Tiles(&'static str),
}

struct Location {
    id: &'static str,
    name: &'static str,
    subtitle: &'static str,
    data: Data,
    lat: f64,
    lng: f64,
    zoom: f64,
    /// The mode that suits the scene's geometry.
    mode: &'static str,
    radius: f64,
    /// The density that the color ramp's top stands for, in overlapping
    /// features: the scene's heat goes red where this many overlap.
    saturation: f64,
}

const SCENES: &[Location] = &[
    Location {
        id: "earthquakes",
        name: "Earthquakes",
        subtitle: "Points · USGS",
        data: Data::Earthquakes,
        lat: 45.0,
        lng: -140.0,
        zoom: 1.6,
        mode: "point",
        radius: 16.0,
        saturation: 1.0,
    },
    Location {
        id: "roads",
        name: "San Francisco roads",
        subtitle: "Lines · OpenStreetMap",
        data: Data::Tiles("transportation"),
        lat: 37.765,
        lng: -122.43,
        zoom: 12.6,
        mode: "line",
        radius: 10.0,
        saturation: 6.0,
    },
    Location {
        id: "buildings",
        name: "San Francisco buildings",
        subtitle: "Areas · OpenStreetMap",
        data: Data::Tiles("building"),
        lat: 37.789,
        lng: -122.401,
        zoom: 15.0,
        mode: "polygon",
        radius: 9.0,
        saturation: 1.0,
    },
];

fn scene(id: &str) -> &'static Location {
    SCENES.iter().find(|scene| scene.id == id).unwrap_or(&SCENES[0])
}

const ROAD_CLASSES: &[&str] = &["motorway", "trunk", "primary", "secondary", "tertiary", "minor", "service"];

/// A road's traffic, roughly, by its class.
fn by_road_class(major: f64, arterial: f64, tertiary: f64, minor: f64, other: f64) -> Value {
    json!([
        "match",
        ["get", "class"],
        ["motorway", "trunk"],
        major,
        ["primary", "secondary"],
        arterial,
        "tertiary",
        tertiary,
        "minor",
        minor,
        other
    ])
}

pub(crate) struct HeatSpread {
    scene: &'static str,
    mode: &'static str,
    radius: f64,
    saturation: f64,
    radius_by_feature: bool,
}

impl Default for HeatSpread {
    fn default() -> Self {
        let first = &SCENES[0];
        Self {
            scene: first.id,
            mode: first.mode,
            radius: first.radius,
            saturation: first.saturation,
            radius_by_feature: false,
        }
    }
}

impl HeatSpread {
    fn scene(&self) -> &'static Location {
        scene(self.scene)
    }

    /// The scene's filter, if it draws only some of its source's features.
    fn filter(&self) -> Option<Value> {
        match self.scene {
            "roads" => Some(json!(["in", ["get", "class"], ["literal", ROAD_CLASSES]])),
            _ => None,
        }
    }

    fn weight(&self) -> Value {
        match self.scene {
            "earthquakes" => json!(["interpolate", ["linear"], ["get", "mag"], 0, 0, 6, 1]),
            "roads" => by_road_class(1.0, 0.6, 0.4, 0.25, 0.1),
            _ => json!(0.8),
        }
    }

    /// How much larger or smaller than the radius a feature's kernel is.
    fn radius_factor(&self) -> Value {
        match self.scene {
            "earthquakes" => json!(["interpolate", ["linear"], ["get", "mag"], 0, 0.5, 6, 2]),
            "roads" => by_road_class(2.0, 1.5, 1.2, 1.0, 0.8),
            _ => json!(["interpolate", ["linear"], ["coalesce", ["get", "render_height"], 0], 0, 0.6, 60, 2.5]),
        }
    }

    fn radius_json(&self) -> Value {
        if self.radius_by_feature { json!(["*", self.radius, self.radius_factor()]) } else { json!(self.radius) }
    }

    fn heat_layer(&self) -> Value {
        let mut layer = json!({
            "id": HEAT_LAYER,
            "type": "heatmap",
            "layout": { "heatmap-geometry-mode": self.mode },
            "paint": {
                "heatmap-weight": self.weight(),
                "heatmap-radius": self.radius_json(),
                "heatmap-intensity": 1.0 / self.saturation,
                "heatmap-opacity": 0.85,
                "heatmap-color": [
                    "interpolate", ["linear"], ["heatmap-density"],
                    0, "rgba(0, 0, 255, 0)",
                    0.1, "royalblue",
                    0.3, "cyan",
                    0.5, "lime",
                    0.7, "yellow",
                    1, "red"
                ]
            }
        });
        match self.scene().data {
            Data::Earthquakes => layer["source"] = json!("earthquakes"),
            Data::Tiles(source_layer) => {
                layer["source"] = json!("openmaptiles");
                layer["source-layer"] = json!(source_layer);
            }
        }
        if let Some(filter) = self.filter() {
            layer["filter"] = filter;
        }
        layer
    }

    pub(crate) fn build_style_json(&self) -> String {
        let mut sources = Object::new();
        sources.insert(
            "openmaptiles".to_owned(),
            json!({ "type": "vector", "url": "https://tiles.openfreemap.org/planet" }),
        );
        match self.scene().data {
            Data::Earthquakes => {
                sources.insert("earthquakes".to_owned(), json!({ "type": "geojson", "data": EARTHQUAKES_URL }));
            }
            Data::Tiles(_) => {}
        }

        let layers = json!([
            { "id": "background", "type": "background", "paint": { "background-color": "#eef0f2" } },
            {
                "id": "park", "type": "fill", "source": "openmaptiles", "source-layer": "park",
                "paint": { "fill-color": "#e2eadf" }
            },
            {
                "id": "water", "type": "fill", "source": "openmaptiles", "source-layer": "water",
                "paint": { "fill-color": "#c8d5df" }
            },
            {
                "id": "roads", "type": "line", "source": "openmaptiles", "source-layer": "transportation",
                "minzoom": 9,
                "filter": ["in", ["get", "class"], ["literal", ROAD_CLASSES]],
                "paint": {
                    "line-color": "#ffffff",
                    "line-width": ["interpolate", ["exponential", 1.5], ["zoom"], 10, 0.5, 16, 4]
                }
            },
            {
                "id": "buildings", "type": "fill", "source": "openmaptiles", "source-layer": "building",
                "minzoom": 14,
                "paint": { "fill-color": "#dfe2e6" }
            },
            {
                "id": "boundaries", "type": "line", "source": "openmaptiles", "source-layer": "boundary",
                "filter": ["all", ["<=", ["get", "admin_level"], 4], ["!=", ["get", "maritime"], 1]],
                "paint": { "line-color": "#a3acb6", "line-width": 0.7 }
            },
            self.heat_layer(),
            {
                "id": "places", "type": "symbol", "source": "openmaptiles", "source-layer": "place",
                "filter": ["in", ["get", "class"], ["literal", ["country", "state", "city", "suburb"]]],
                "layout": {
                    "text-field": ["coalesce", ["get", "name:en"], ["get", "name"]],
                    "text-font": ["Noto Sans Regular"],
                    "text-size": ["match", ["get", "class"], "country", 12, 11]
                },
                "paint": { "text-color": "#3b4652", "text-halo-color": "#eef0f2", "text-halo-width": 1.4 }
            }
        ]);

        json!({
            "version": 8,
            "name": "Line and area heatmaps",
            "glyphs": "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
            "sources": sources,
            "layers": layers
        })
        .to_string()
    }

    fn load(&self, cx: &mut Scene<'_>) {
        cx.load_json(self.build_style_json(), false);
        let scene = self.scene();
        cx.top_down(scene.lat, scene.lng, scene.zoom);
    }
}

impl Demo for HeatSpread {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "heat-spread",
            title: "Line and area heatmaps",
            icon: "flame",
            description: "Heat along roads and over buildings, not only at points.",
            base: Base::Standalone,
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        if let Some((id, cx)) = ui.places(
            "scene",
            "Data",
            SCENES.iter().map(|scene| PlaceItem::new(scene.id, scene.name, scene.subtitle)).collect(),
            Some(self.scene.to_owned()),
        ) {
            let next = scene(&id);
            self.scene = next.id;
            self.mode = next.mode;
            self.radius = next.radius;
            self.saturation = next.saturation;
            self.load(cx);
        }
        if let Some(cx) = ui.choice(
            "mode",
            "Spread heat",
            &mut self.mode,
            [("point", "At points"), ("line", "Along lines"), ("polygon", "Over areas")],
        ) {
            cx.set_layer_property(HEAT_LAYER, "heatmap-geometry-mode", &json!(self.mode).to_string());
        }
        if let Some(cx) = ui.slider("radius", "Radius", &mut self.radius, 1.0..=60.0, 1.0, "px") {
            cx.set_layer_property(HEAT_LAYER, "heatmap-radius", &self.radius_json().to_string());
        }
        if let Some(cx) = ui.switch("by-feature", "Radius by feature size", &mut self.radius_by_feature) {
            cx.set_layer_property(HEAT_LAYER, "heatmap-radius", &self.radius_json().to_string());
        }
        if let Some((saturation, cx)) = ui.slider_display(
            "saturation",
            "Full heat at",
            self.saturation,
            1.0..=100.0,
            1.0,
            format!("{} overlapping", self.saturation),
        ) {
            self.saturation = saturation;
            cx.set_layer_property(HEAT_LAYER, "heatmap-intensity", &(1.0 / self.saturation).to_string());
        }
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        self.load(cx);
    }
}
