//! Elevated roads in Liberty, with the same paint as the roads they join.

use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_engine::map::CameraChange;
use mln_style::geo::LatLng;
use mln_wire::json;
use mln_wire::json::Value;

use crate::app::{Base, Demo, DemoInfo, Scene, Ui, log_err};
use crate::catalog::{StyleSource, style_for};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum City {
    #[default]
    Dallas,
    Seattle,
}

impl City {
    fn camera(self) -> CameraOptions {
        let (lat, lon, zoom, bearing) = match self {
            Self::Dallas => (32.92423, -96.76337, 16.8, -40.0),
            Self::Seattle => (47.62795, -122.32846, 17.3, 67.0),
        };
        CameraOptions {
            center: LatLng::new(lat, lon).ok(),
            zoom: Some(zoom),
            bearing: Some(bearing),
            pitch: Some(60.0),
            roll: Some(0.0),
            ..Default::default()
        }
    }

    fn roads(self) -> &'static str {
        match self {
            Self::Dallas => include_str!("elevated_streets/dallas.geojson"),
            Self::Seattle => include_str!("elevated_streets/seattle.geojson"),
        }
    }
}

pub(crate) struct ElevatedStreets {
    city: City,
    raised: bool,
    piers: bool,
    shadows: bool,
    orbit: bool,
    request: Option<u64>,
    liberty: Option<Value>,
}

impl Default for ElevatedStreets {
    fn default() -> Self {
        Self {
            city: City::Dallas,
            raised: true,
            piers: true,
            shadows: true,
            orbit: false,
            request: None,
            liberty: None,
        }
    }
}

fn piers(points: Vec<[f64; 3]>) -> Value {
    let features: Vec<_> = points
        .into_iter()
        .map(|[x, y, h]| {
            // A square column about 1.3 metres across.
            let dy = 0.65 / 111_320.0;
            let dx = dy / y.to_radians().cos();
            json!({
                "type": "Feature", "properties": {"height": h},
                "geometry": {"type": "Polygon", "coordinates": [[
                    [x-dx, y-dy], [x+dx, y-dy], [x+dx, y+dy], [x-dx, y+dy], [x-dx, y-dy]
                ]]}
            })
        })
        .collect();
    json!({"type": "geojson", "data": {"type": "FeatureCollection", "features": features}})
}

impl ElevatedStreets {
    fn light(&self) -> Value {
        json!({
            "anchor": "map", "position": [1.5, 220, 48], "intensity": 0.4,
            "shadow-intensity": if self.shadows { 0.35 } else { 0.0 }
        })
    }

    fn style(&self, mut style: Value) -> Option<Value> {
        let mut roads = json::parse_str(self.city.roads()).ok()?;
        let data = roads.as_object_mut()?;
        let ids = data.remove("replaces")?;
        let points: Vec<[f64; 3]> = data
            .remove("piers")?
            .as_array()?
            .iter()
            .map(|p| {
                let [x, y, h] = p.as_array()? else { return None };
                Some([x.as_f64()?, y.as_f64()?, h.as_f64()?])
            })
            .collect::<Option<Vec<_>>>()?;
        let sources = style.get_mut("sources")?.as_object_mut()?;
        sources.insert("piers".into(), piers(points));
        sources.insert(
            "decks".into(),
            json!({
                "type": "geojson", "heightMode": "absolute", "tolerance": 0, "data": &roads
            }),
        );
        if self.city == City::Seattle {
            let terrain = style_for("liberty-3d").terrain?;
            sources.insert("terrain".into(), json::parse_str(&terrain.source).ok()?);
            // The absolute deck elevations and the ground must share a vertical scale.
            style["terrain"] = json!({"source": "terrain", "exaggeration": 1});
        }
        style["light"] = self.light();
        style["state"] = json!({"raised": {"default": self.raised}, "piers": {"default": self.piers}});
        let enabled = json!(["==", ["global-state", "raised"], true]);
        let layers = style.get_mut("layers")?.as_array_mut()?;
        let mut decks = vec![json!({
            "id": "piers", "type": "fill-extrusion", "source": "piers", "minzoom": 14,
            "filter": ["all", &enabled, ["==", ["global-state", "piers"], true]],
            "paint": {"fill-extrusion-color": "hsl(35,8%,75%)", "fill-extrusion-height": ["get", "height"]}
        })];
        // At lower zooms Liberty uses generalized roads with different feature IDs.
        let replaced = json!(["all", &enabled, [">=", ["zoom"], 14], ["in", ["id"], ["literal", ids]]]);
        for layer in layers.iter_mut() {
            self.adapt_layer(layer, &replaced)?;
        }
        // Each level covers the casing as well as the surface of the one below it.
        for road in roads["features"].as_array()? {
            let kind = road["properties"]["kind"].as_str()?;
            let level = road["properties"]["level"].as_u64()?;
            for suffix in ["_casing", ""] {
                let base = format!("bridge_{kind}{suffix}");
                let paint = layers.iter().find(|l| l["id"] == base)?.get("paint")?;
                decks.push(json!({
                    "id": format!("deck-{level}{suffix}"), "type": "line", "source": "decks", "minzoom": 14,
                    "filter": ["all", &enabled, ["==", ["get", "level"], level]],
                    "layout": {"line-join": "round", "org.maplibre.mlnrs:line-pitch-alignment": "map"},
                    "paint": paint
                }));
            }
        }
        let at = layers.iter().position(|l| l["id"] == "building-3d")?;
        layers.splice(at..at, decks);
        Some(style)
    }

    fn adapt_layer(&self, layer: &mut Value, replaced: &Value) -> Option<()> {
        let id = layer.get("id")?.as_str()?.to_owned();
        let seattle = self.city == City::Seattle;
        match id.as_str() {
            "building-3d" => {
                layer.get_mut("paint")?.as_object_mut()?.insert("fill-extrusion-opacity".into(), json!(1));
            }
            "highway-shield-us-interstate" | "road_shield_us" => {
                layer.get_mut("layout")?.as_object_mut()?.insert("symbol-spacing".into(), json!(760));
            }
            // Dozens of adjacent art installations are mapped under I-5.
            _ if seattle && id.starts_with("poi_") => {
                layer["filter"] = json!(["all", &layer["filter"], ["!=", ["get", "subclass"], "artwork"]]);
            }
            // A road label follows the terrain underneath the viaduct.
            "highway-name-major" if seattle => {
                layer["filter"] = json!(["all", &layer["filter"], ["!=", ["get", "name"], "Lakeview Boulevard East"]]);
            }
            _ if layer["source-layer"] == "transportation" => {
                if id.contains("motorway") || id.contains("secondary_tertiary") {
                    // Widen approaches and decks together at street zooms.
                    let main = id.contains("motorway") && !id.contains("link");
                    let edge = if id.ends_with("_casing") { 2 } else { 0 };
                    let (at_16, at_19) = if main { (11, 62) } else { (7, 34) };
                    let width = json!([
                        "interpolate",
                        ["exponential", 1.75],
                        ["zoom"],
                        5,
                        0,
                        14,
                        3 + edge,
                        16,
                        at_16 + edge,
                        19,
                        at_19 + edge
                    ]);
                    layer.get_mut("paint")?.as_object_mut()?.insert("line-width".into(), width);
                }
                if id.starts_with("bridge_motorway")
                    || id.starts_with("road_one_way_arrow")
                    || (seattle
                        && (id.starts_with("road_motorway_link")
                            || id.starts_with("bridge_secondary_tertiary")
                            || id.starts_with("bridge_path_pedestrian")))
                {
                    layer["filter"] = json!(["all", &layer["filter"], ["!", replaced]]);
                }
            }
            _ => {}
        }
        Some(())
    }

    fn load(&mut self, cx: &mut Scene<'_>) {
        let Some(style) = self.liberty.clone().and_then(|s| self.style(s)) else {
            self.liberty = None;
            return;
        };
        cx.load_json(style.to_string(), false);
        cx.camera(CameraUpdate { mode: CameraUpdateMode::Jump, camera: self.city.camera(), ..Default::default() });
    }
}

impl Demo for ElevatedStreets {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "elevated-streets",
            title: "Elevated streets",
            icon: "navigation",
            description: "Follow flyovers in Dallas and bridges on a Seattle hillside.",
            base: Base::Standalone,
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        if self.request.is_some() {
            ui.stat("status", "Loading Liberty…");
            return;
        }
        if self.liberty.is_none() {
            ui.stat("status", "Could not load Liberty. Reopen this scene to try again.");
            return;
        }
        let location = match self.city {
            City::Dallas => "High Five interchange · Illustrative heights",
            City::Seattle => "I-5 at Lakeview Boulevard · Heights estimated from USGS lidar",
        };

        if let Some(cx) = ui.select(
            "city",
            "City",
            &mut self.city,
            &[(City::Dallas, "dallas", "Dallas"), (City::Seattle, "seattle", "Seattle")],
        ) {
            self.load(cx);
        }
        if let Some(cx) = ui.switch("raised", "Elevated roads", &mut self.raised) {
            log_err(cx.map.set_global_state_property("raised", if self.raised { "true" } else { "false" }));
        }
        if let Some(cx) = ui.switch("piers", "Bridge piers", &mut self.piers) {
            log_err(cx.map.set_global_state_property("piers", if self.piers { "true" } else { "false" }));
        }
        if let Some(cx) = ui.switch("shadows", "Shadows", &mut self.shadows) {
            cx.set_root_property("light", &self.light().to_string());
        }
        let _ = ui.switch("orbit", "Orbit", &mut self.orbit);
        ui.stat("location", location);
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        if let StyleSource::Url(url) = style_for("liberty").source {
            self.request = Some(cx.fetch_json(url));
        }
    }

    fn on_fetch_result(&mut self, id: u64, result: Result<String, String>, cx: &mut Scene<'_>) -> bool {
        if self.request != Some(id) {
            return false;
        }
        self.request = None;
        self.liberty = result.ok().and_then(|s| json::parse_str(&s).ok());
        self.load(cx);
        true
    }

    fn needs_tick(&self) -> bool {
        self.orbit && self.liberty.is_some()
    }

    fn tick(&mut self, dt_ms: f64, cx: &mut Scene<'_>) -> bool {
        let bearing = cx.map.camera().bearing + dt_ms * 0.004;
        cx.camera(CameraUpdate {
            mode: CameraUpdateMode::Jump,
            camera: CameraOptions { bearing: Some(bearing), ..Default::default() },
            ..Default::default()
        });
        false
    }

    fn on_camera_change(&mut self, change: CameraChange, _: &mut Scene<'_>) -> bool {
        change.gesture_in_progress && std::mem::take(&mut self.orbit)
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};

    use super::*;
    use crate::app::{App, ControlKind, ControlValue, HostRequest, StyleLoad};

    fn liberty() -> String {
        let mut layers = vec![json!({"id":"building-3d","type":"fill-extrusion","source":"map","paint":{}})];
        for kind in ["motorway", "motorway_link", "secondary_tertiary"] {
            for suffix in ["_casing", ""] {
                layers.push(json!({
                    "id": format!("bridge_{kind}{suffix}"), "type":"line", "source":"map",
                    "source-layer":"transportation", "filter":["has","class"], "paint":{"line-width": 3}
                }));
            }
        }
        json!({"version":8, "sources":{"map":{"type":"vector","tiles":["https://example.org/{z}/{x}/{y}.pbf"]}},
            "layers":layers})
        .to_string()
    }

    #[test]
    fn changing_cities_keeps_the_road_controls_and_only_seattle_has_terrain() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        let mut app = App::new();
        let effects = app.select_demo(Some("elevated-streets"), &mut map);
        let [HostRequest::FetchJson { request_id, .. }] = effects.as_slice() else { panic!("missing Liberty request") };
        let effects = app.on_fetch_result(*request_id, Ok(liberty()), &mut map);
        let [HostRequest::LoadStyle(StyleLoad::Demo { json, .. }), ..] = effects.as_slice() else {
            panic!("missing city style")
        };
        map.set_style_json(json).unwrap();
        assert!(map.style().terrain().is_none());
        for key in ["raised", "piers", "shadows"] {
            app.set_control(key, ControlValue::Bool(false), &mut map);
        }
        let state = json!({"raised": false, "piers": false});
        assert_eq!(json::parse_str(&map.style().global_state_json()).unwrap(), state);
        let effects = app.set_control("city", ControlValue::String("seattle".into()), &mut map);
        let [HostRequest::LoadStyle(StyleLoad::Demo { json, .. }), ..] = effects.as_slice() else {
            panic!("missing city style")
        };
        map.set_style_json(json).unwrap();
        assert!(map.style().terrain().is_some());
        assert_eq!(json::parse_str(&map.style().global_state_json()).unwrap(), state);
        assert_eq!(json::parse_str(json).unwrap()["light"]["shadow-intensity"], 0.0);
    }

    #[test]
    fn an_invalid_liberty_response_does_not_replace_the_map() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        let mut app = App::new();
        let effects = app.select_demo(Some("elevated-streets"), &mut map);
        let [HostRequest::FetchJson { request_id, .. }] = effects.as_slice() else { panic!("missing Liberty request") };
        let effects = app.on_fetch_result(*request_id, Ok("[]".into()), &mut map);
        assert!(effects.is_empty());
        assert!(!app.needs_tick());
        let controls = app.snapshot().active.unwrap().controls;
        assert!(matches!(&controls[0].kind, ControlKind::Stat { text } if text.contains("Could not load Liberty")));
    }
}
