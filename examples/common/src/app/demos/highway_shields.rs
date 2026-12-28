//! Showcase: "Highway shields" on OpenStreetMap Americana.
//!
//! Fetches Americana's live style and replaces its `styleimagemissing` route
//! shields (`highway-shield`) and POI/airport icons (`poi`, `airport_label`,
//! `airport_ref_label`) with one OpenType COLR/GSUB/GPOS color font
//! (`americana-shields.woff2`).

use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_style::geo::LatLng;
use serde_json::{Value, json};

use crate::app::{Base, Demo, DemoInfo, PlaceItem, Scene, Ui};
use crate::catalog::{StyleSource, style_for};

const FONT_NAME: &str = "Americana-Shields";
const FONT_ASSET: &str = "highway-shields/americana-shields.woff2";
const SHIELD_LAYER: &str = "highway-shield";
const FIELD_SEP: &str = "\u{E001}";
const ROUTE_SEP: &str = "\u{E000}";

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Region {
    #[default]
    WashingtonDc,
    LosAngeles,
    Toronto,
    Brussels,
    Tokyo,
}

impl Region {
    const ALL: [Self; 5] = [Self::WashingtonDc, Self::LosAngeles, Self::Toronto, Self::Brussels, Self::Tokyo];

    fn key(self) -> &'static str {
        match self {
            Self::WashingtonDc => "dc",
            Self::LosAngeles => "la",
            Self::Toronto => "toronto",
            Self::Brussels => "brussels",
            Self::Tokyo => "tokyo",
        }
    }

    fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.key() == key)
    }

    fn place_item(self) -> PlaceItem {
        let (title, subtitle) = match self {
            Self::WashingtonDc => ("Washington, D.C.", "Interstates, US Highways & MD/VA routes"),
            Self::LosAngeles => ("Los Angeles", "California spades, 3-digit Interstates & US-101"),
            Self::Toronto => ("Toronto", "Ontario King's Highways, QEW & ETR 407"),
            Self::Brussels => ("Brussels", "European E-roads & Benelux motorways"),
            Self::Tokyo => ("Tokyo", "Japanese Expressways, National & Shuto routes"),
        };
        PlaceItem::new(self.key(), title, subtitle)
    }

    fn camera(self) -> CameraOptions {
        let (lat, lon, zoom) = match self {
            Self::WashingtonDc => (38.905, -77.04, 10.6),
            Self::LosAngeles => (34.04, -118.24, 10.5),
            Self::Toronto => (43.69, -79.42, 10.2),
            Self::Brussels => (50.85, 4.36, 9.2),
            Self::Tokyo => (35.68, 139.75, 10.5),
        };
        CameraOptions {
            center: LatLng::new(lat, lon).ok(),
            zoom: Some(zoom),
            bearing: Some(0.0),
            pitch: Some(0.0),
            roll: Some(0.0),
            ..Default::default()
        }
    }
}

const SHIELD_SIZE: f64 = 22.0;

pub(crate) struct HighwayShields {
    region: Region,
    shields: bool,
    zoom_scale: bool,
    request: Option<u64>,
    americana: Option<Value>,
}

impl Default for HighwayShields {
    fn default() -> Self {
        Self { region: Region::WashingtonDc, shields: true, zoom_scale: false, request: None, americana: None }
    }
}

fn shield_text_size(zoom_scale: bool) -> Value {
    if zoom_scale { json!(["interpolate", ["linear"], ["zoom"], 6, 16, 10, 22, 14, 34]) } else { json!(SHIELD_SIZE) }
}

/// Mechanically unwraps Americana's `["image", ["concat", "shield", "\n", net, "\n", ref, ...]]`
/// entries into plain text tokens separated by PUA delimiters so the color font's
/// OpenType ligature and contextual lookups turn them into multi-color shields.
fn unwrap_shield_images(expr: &mut Value) {
    let Some(arr) = expr.as_array_mut() else {
        return;
    };
    if arr.len() == 2
        && arr[0] == "image"
        && let Some(concat) = arr[1].as_array()
        && concat.len() >= 6
        && concat[0] == "concat"
        && concat[1] == "shield"
    {
        let network = concat[3].clone();
        let route_ref = concat[5].clone();
        *expr = json!([
            "concat",
            format!("shield{FIELD_SEP}"),
            network,
            FIELD_SEP,
            route_ref,
            format!("{FIELD_SEP}{ROUTE_SEP}")
        ]);
        return;
    }
    for item in arr.iter_mut() {
        unwrap_shield_images(item);
    }
}

/// Replaces `\n` with `FIELD_SEP` inside every string literal of a POI `icon-image`
/// expression so HarfBuzz shapes `poi\u{E001}sprite=...\u{E001}color=...` on one line.
fn rewrite_poi_newlines(expr: &mut Value) {
    match expr {
        Value::String(s) if s.contains('\n') => {
            *s = s.replace('\n', FIELD_SEP);
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                rewrite_poi_newlines(item);
            }
        }
        _ => {}
    }
}

/// Wraps a POI `text-field` expression with a leading color-font icon span,
/// preserving top-level `["step", ["zoom"], ...]` branches as required by the
/// style spec.
fn wrap_poi_text(icon_expr: &Value, orig_text: &Value, icon_scale: f64) -> Value {
    if let Some(arr) = orig_text.as_array()
        && arr.len() >= 3
        && arr[0] == "step"
        && arr[1] == json!(["zoom"])
    {
        let mut out = Vec::with_capacity(arr.len());
        out.push(arr[0].clone());
        out.push(arr[1].clone());
        out.push(wrap_poi_text(icon_expr, &arr[2], icon_scale));
        for [stop, branch] in arr[3..].as_chunks::<2>().0 {
            out.push(stop.clone());
            out.push(wrap_poi_text(icon_expr, branch, icon_scale));
        }
        return Value::Array(out);
    }
    let token_expr = json!(["concat", icon_expr, FIELD_SEP]);
    let icon_fmt = json!({ "text-font": ["literal", [FONT_NAME]], "font-scale": icon_scale });
    let empty_icon = format!("poi{FIELD_SEP}poi{FIELD_SEP}");
    json!([
        "let",
        "poi_icon",
        token_expr,
        "poi_text",
        ["coalesce", orig_text, ""],
        [
            "case",
            ["any", ["==", ["var", "poi_icon"], ""], ["==", ["var", "poi_icon"], empty_icon]],
            "",
            ["==", ["var", "poi_text"], ""],
            ["format", ["var", "poi_icon"], icon_fmt],
            ["format", ["var", "poi_icon"], icon_fmt, "\n", {}, ["var", "poi_text"], {}]
        ]
    ])
}

/// Moves a POI or airport layer's dynamic `icon-image` into `text-field` as a
/// formatted color-font span tinted by the layer's `text-color` (`0xFFFF`).
fn patch_poi_layer(layout: &mut serde_json::Map<String, Value>, icon_scale: f64) {
    let Some(mut icon_expr) = layout.remove("icon-image") else {
        return;
    };
    layout.remove("icon-optional");
    layout.remove("text-variable-anchor");
    layout.remove("text-radial-offset");
    layout.insert("text-anchor".to_owned(), json!("center"));
    layout.insert("text-justify".to_owned(), json!("center"));
    rewrite_poi_newlines(&mut icon_expr);
    let orig_text = layout.get("text-field").cloned().unwrap_or_else(|| json!(""));
    layout.insert("text-field".to_owned(), wrap_poi_text(&icon_expr, &orig_text, icon_scale));
}

impl HighwayShields {
    fn patch_style(&self, mut style: Value, font_url: &str) -> Option<Value> {
        if !self.shields {
            return Some(style);
        }
        let root = style.as_object_mut()?;
        let font_faces =
            root.entry("font-faces").or_insert_with(|| Value::Object(serde_json::Map::new())).as_object_mut()?;
        font_faces.insert(FONT_NAME.to_owned(), json!(font_url));

        let layers = root.get_mut("layers")?.as_array_mut()?;
        for layer in layers.iter_mut() {
            let Some(id) = layer.get("id").and_then(Value::as_str).map(str::to_owned) else {
                continue;
            };
            let Some(layout) = layer.get_mut("layout").and_then(Value::as_object_mut) else {
                continue;
            };
            match id.as_str() {
                SHIELD_LAYER => {
                    if let Some(text_field) = layout.get_mut("text-field") {
                        unwrap_shield_images(text_field);
                    }
                    layout.insert("text-font".to_owned(), json!([FONT_NAME]));
                    layout.insert("text-size".to_owned(), shield_text_size(self.zoom_scale));
                    layout.insert("text-letter-spacing".to_owned(), json!(0));
                }
                "airport_ref_label" => patch_poi_layer(layout, 1.8),
                "airport_label" => patch_poi_layer(layout, 1.7),
                "poi" => patch_poi_layer(layout, 1.6),
                _ => {}
            }
        }
        Some(style)
    }

    fn load(&mut self, cx: &mut Scene<'_>, move_camera: bool) {
        let font_url = cx.asset_url(FONT_ASSET);
        let Some(style) = self.americana.clone().and_then(|s| self.patch_style(s, &font_url)) else {
            self.americana = None;
            return;
        };
        cx.load_json(style.to_string(), false);
        if move_camera {
            cx.camera(CameraUpdate {
                mode: CameraUpdateMode::Jump,
                camera: self.region.camera(),
                ..Default::default()
            });
        }
    }
}

impl Demo for HighwayShields {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "highway-shields",
            title: "Highway shields",
            icon: "shield",
            description: "Worldwide route shields and POI icons from one color font.",
            base: Base::Standalone,
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        if self.request.is_some() {
            ui.stat("status", "Loading Americana…");
            return;
        }
        if self.americana.is_none() {
            ui.stat("status", "Could not load Americana. Reopen this scene to try again.");
            return;
        }

        if let Some(cx) = ui.switch("shields", "Color font symbols", &mut self.shields) {
            self.load(cx, false);
        }
        if self.shields
            && let Some(cx) = ui.switch("zoom-scale", "Zoom-scaled shields", &mut self.zoom_scale)
        {
            cx.set_layer_property(SHIELD_LAYER, "text-size", &shield_text_size(self.zoom_scale).to_string());
        }
        if let Some((key, cx)) = ui.places(
            "region",
            "Regions",
            Region::ALL.into_iter().map(Region::place_item).collect(),
            Some(self.region.key().to_owned()),
        ) && let Some(next) = Region::from_key(&key)
        {
            self.region = next;
            cx.camera(CameraUpdate {
                mode: CameraUpdateMode::Jump,
                camera: self.region.camera(),
                ..Default::default()
            });
        }
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        if let StyleSource::Url(url) = style_for("americana").source {
            self.request = Some(cx.fetch_json(url));
        }
    }

    fn on_fetch_result(&mut self, id: u64, result: Result<String, String>, cx: &mut Scene<'_>) -> bool {
        if self.request != Some(id) {
            return false;
        }
        self.request = None;
        self.americana = result.ok().and_then(|s| serde_json::from_str(&s).ok());
        self.load(cx, true);
        true
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};
    use mln_style::Style;

    use super::*;
    use crate::app::{App, ControlValue, HostRequest, StyleLoad};

    fn sample_americana() -> String {
        json!({
            "version": 8,
            "sources": {
                "openmaptiles": { "type": "vector", "tiles": ["https://example.org/{z}/{x}/{y}.pbf"] }
            },
            "layers": [
                { "id": "bg", "type": "background", "paint": { "background-color": "#f6f0e6" } },
                {
                    "id": "highway-shield",
                    "type": "symbol",
                    "source": "openmaptiles",
                    "source-layer": "transportation_name",
                    "layout": {
                        "text-font": ["Americana-Regular"],
                        "text-rotation-alignment": "viewport-glyph",
                        "text-letter-spacing": 0.7,
                        "symbol-placement": "line",
                        "text-field": [
                            "format",
                            [
                                "case",
                                ["has", "route_1_network"],
                                [
                                    "image",
                                    [
                                        "concat",
                                        "shield",
                                        "\n",
                                        ["coalesce", ["get", "route_1_network"], ""],
                                        "\n",
                                        ["coalesce", ["get", "route_1_ref"], ""],
                                        "\n",
                                        ["coalesce", ["get", "route_1_name"], ""],
                                        "\n",
                                        ["coalesce", ["get", "route_1_color"], ""]
                                    ]
                                ],
                                ["literal", ""]
                            ]
                        ]
                    }
                },
                {
                    "id": "airport_ref_label",
                    "type": "symbol",
                    "source": "openmaptiles",
                    "source-layer": "aerodrome_label",
                    "layout": {
                        "text-field": ["coalesce", ["get", "iata"], ["get", "icao"]],
                        "text-font": ["Americana-Bold"],
                        "text-size": 10,
                        "icon-image": [
                            "match",
                            ["get", "class"],
                            "military",
                            "poi\nsprite=poi_military_plane\ncolor=hsl(273, 100%, 28%)",
                            "poi\nsprite=poi_plane\ncolor=hsl(273, 100%, 28%)"
                        ]
                    },
                    "paint": { "text-color": "hsl(250, 71%, 29%)" }
                },
                {
                    "id": "poi",
                    "type": "symbol",
                    "source": "openmaptiles",
                    "source-layer": "poi",
                    "layout": {
                        "text-font": ["Americana-Regular"],
                        "icon-optional": false,
                        "text-field": ["step", ["zoom"], "", 16, ["coalesce", ["get", "name"], ""]],
                        "icon-image": [
                            "concat",
                            "poi\n",
                            ["match", ["get", "class"], "cafe", "sprite=poi_coffee_cup\ncolor=#bf5700", "poi"]
                        ]
                    },
                    "paint": { "text-color": "#bf5700" }
                }
            ]
        })
        .to_string()
    }

    #[test]
    fn patches_americana_shields_and_pois_with_color_font() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        let mut app = App::new();

        let open_effects = app.select_demo(Some("highway-shields"), &mut map);
        let req_id = open_effects
            .iter()
            .find_map(|e| match e {
                HostRequest::FetchJson { request_id, .. } => Some(*request_id),
                _ => None,
            })
            .expect("requests Americana style JSON");

        let effects = app.on_fetch_result(req_id, Ok(sample_americana()), &mut map);
        let style_json = effects
            .iter()
            .find_map(|e| match e {
                HostRequest::LoadStyle(StyleLoad::Demo { json, .. }) => Some(json.as_str()),
                _ => None,
            })
            .expect("loads patched Americana style");

        let parsed: Value = serde_json::from_str(style_json).unwrap();
        assert_eq!(parsed["font-faces"][FONT_NAME], json!("asset://highway-shields/americana-shields.woff2"));
        let shield = &parsed["layers"][1]["layout"];
        assert_eq!(shield["text-font"], json!([FONT_NAME]));
        assert_eq!(shield["text-letter-spacing"], json!(0));
        assert_eq!(shield["text-rotation-alignment"], json!("viewport-glyph"));
        assert!(!shield["text-field"].to_string().contains("\"image\""));
        assert!(shield["text-field"].to_string().contains("route_1_network"));
        assert!(shield["text-field"].to_string().contains("route_1_ref"));
        assert!(!shield["text-field"].to_string().contains("route_1_name"));

        let airport = &parsed["layers"][2]["layout"];
        assert!(airport.get("icon-image").is_none());
        assert!(airport["text-field"].to_string().contains("poi_plane"));

        let poi = &parsed["layers"][3]["layout"];
        assert!(poi.get("icon-image").is_none());
        assert!(poi.get("icon-optional").is_none());
        assert!(poi["text-field"].to_string().contains("poi_coffee_cup"));

        // Must parse cleanly against the app registry.
        let reg = crate::registry();
        Style::from_json(reg.style(), style_json).expect("patched Americana style parses");

        // Disabling the toggle restores raw Americana without font-faces.
        let off_effects = app.set_control("shields", ControlValue::Bool(false), &mut map);
        let off_json = off_effects
            .iter()
            .find_map(|e| match e {
                HostRequest::LoadStyle(StyleLoad::Demo { json, .. }) => Some(json.as_str()),
                _ => None,
            })
            .expect("reloads unpatched Americana");
        let off_parsed: Value = serde_json::from_str(off_json).unwrap();
        assert!(off_parsed.get("font-faces").is_none());
        assert!(off_parsed["layers"][1]["layout"]["text-field"].to_string().contains("\"image\""));
        assert!(off_parsed["layers"][2]["layout"].get("icon-image").is_some());
    }
}
