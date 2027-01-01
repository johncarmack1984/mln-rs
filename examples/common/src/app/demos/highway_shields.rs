//! Showcase: "Highway shields" on OpenStreetMap Americana.
//!
//! Fetches Americana's live style and resolves its `styleimagemissing` route
//! shields (`highway-shield`) and POI/airport icons (`poi`, `airport_label`,
//! `airport_ref_label`) through a built-in `font` sprite collection backed by
//! one OpenType COLR/GSUB/GPOS color font (`americana-shields.woff2`).

use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_style::geo::LatLng;
use mln_wire::json;
use mln_wire::json::{Object, Value};

use crate::app::{Base, Demo, DemoInfo, PlaceItem, Scene, Ui};
use crate::catalog::{StyleSource, style_for};

const FONT_NAME: &str = "Americana-Shields";
const FONT_ASSET: &str = "highway-shields/americana-shields.woff2";
const SPRITE_COLLECTION: &str = "shields";
const SPRITE_PREFIX: &str = "shields:";
const SHIELD_LAYER: &str = "highway-shield";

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

pub(crate) struct HighwayShields {
    region: Region,
    shields: bool,
    request: Option<u64>,
    americana: Option<Value>,
}

impl Default for HighwayShields {
    fn default() -> Self {
        Self { region: Region::WashingtonDc, shields: true, request: None, americana: None }
    }
}

/// Rewrites Americana's `["image", ["concat", "shield", "\n", net, "\n", ref, ...]]`
/// entries in place so each image resolves through the `shields:` font sprite
/// collection (`shields:shield|<net>|<ref>|`).
fn rewrite_shield_images(expr: &mut Value) {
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
        arr[1] = json!(["concat", format!("{SPRITE_PREFIX}shield|"), network, "|", route_ref, "|"]);
        return;
    }
    for item in arr.iter_mut() {
        rewrite_shield_images(item);
    }
}

/// Replaces `\n` with `|` inside every string literal of an expression so font
/// sprite local names stay single-line and match `generate.py`'s GSUB lookups.
fn replace_newlines(expr: &mut Value) {
    match expr {
        Value::String(s) if s.contains('\n') => {
            *s = s.replace('\n', "|");
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                replace_newlines(item);
            }
        }
        _ => {}
    }
}

/// Rewrites a POI or airport `icon-image` expression in place to address the
/// `shields:` font sprite collection with `|` delimiters and a trailing `|`.
fn rewrite_poi_icon_image(icon_image: &mut Value) {
    replace_newlines(icon_image);
    let inner = icon_image.take();
    *icon_image = json!(["concat", SPRITE_PREFIX, inner, "|"]);
}

impl HighwayShields {
    fn patch_style(&self, mut style: Value, font_url: &str) -> Option<Value> {
        if !self.shields {
            return Some(style);
        }
        let root = style.as_object_mut()?;
        if !root.contains_key("font-faces") {
            root.insert("font-faces".to_owned(), Value::Object(Object::new()));
        }
        let font_faces = root.get_mut("font-faces")?.as_object_mut()?;
        font_faces.insert(FONT_NAME.to_owned(), json!(font_url));

        let font_sprite = json!({
            "id": SPRITE_COLLECTION,
            "org.maplibre.mlnrs:type": "font",
            "org.maplibre.mlnrs:font": FONT_NAME,
        });
        match root.get_mut("sprite") {
            Some(Value::String(url)) => {
                let default_sheet = json!({ "id": "default", "url": url.clone() });
                root.insert("sprite".to_owned(), Value::Array(vec![default_sheet, font_sprite]));
            }
            Some(Value::Array(arr)) => {
                arr.retain(|entry| entry.get("id").and_then(Value::as_str) != Some(SPRITE_COLLECTION));
                arr.push(font_sprite);
            }
            _ => {
                root.insert("sprite".to_owned(), Value::Array(vec![font_sprite]));
            }
        }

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
                        rewrite_shield_images(text_field);
                    }
                }
                "airport_ref_label" | "airport_label" | "poi" => {
                    if let Some(icon_image) = layout.get_mut("icon-image") {
                        rewrite_poi_icon_image(icon_image);
                    }
                }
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
        self.americana = result.ok().and_then(|s| json::parse_str(&s).ok());
        self.load(cx, true);
        true
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};
    use mln_style::Style;
    use mln_style::sprite::SpriteSource;

    use super::*;
    use crate::app::{App, ControlValue, HostRequest, StyleLoad};

    fn sample_americana() -> String {
        json!({
            "version": 8,
            "sprite": "https://americanamap.org/sprites/sprite",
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
                        "text-variable-anchor": ["bottom", "right", "left"],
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
                    "id": "airport_label",
                    "type": "symbol",
                    "source": "openmaptiles",
                    "source-layer": "aerodrome_label",
                    "layout": {
                        "text-field": ["get", "name"],
                        "text-font": ["Americana-Bold"],
                        "text-size": 10,
                        "text-variable-anchor": ["bottom", "right", "left"],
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
                        "text-variable-anchor": ["left", "right", "bottom"],
                        "text-radial-offset": 1.2,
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
    fn patches_americana_shields_and_pois_with_font_sprite_collection() {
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

        let parsed = json::parse_str(style_json).unwrap();
        assert_eq!(parsed["font-faces"][FONT_NAME], json!("asset://highway-shields/americana-shields.woff2"));
        assert_eq!(
            parsed["sprite"],
            json!([
                { "id": "default", "url": "https://americanamap.org/sprites/sprite" },
                {
                    "id": SPRITE_COLLECTION,
                    "org.maplibre.mlnrs:type": "font",
                    "org.maplibre.mlnrs:font": FONT_NAME,
                }
            ])
        );

        let shield = &parsed["layers"][1]["layout"];
        assert_eq!(shield["text-font"], json!(["Americana-Regular"]));
        assert_eq!(shield["text-letter-spacing"], json!(0.7));
        assert_eq!(shield["text-rotation-alignment"], json!("viewport-glyph"));
        assert_eq!(
            shield["text-field"][1][2],
            json!([
                "image",
                [
                    "concat",
                    "shields:shield|",
                    ["coalesce", ["get", "route_1_network"], ""],
                    "|",
                    ["coalesce", ["get", "route_1_ref"], ""],
                    "|"
                ]
            ])
        );
        assert!(!shield["text-field"].to_string().contains("route_1_name"));

        for idx in [2, 3] {
            let airport = &parsed["layers"][idx]["layout"];
            assert_eq!(airport["text-variable-anchor"], json!(["bottom", "right", "left"]));
            assert_eq!(
                airport["icon-image"],
                json!([
                    "concat",
                    "shields:",
                    [
                        "match",
                        ["get", "class"],
                        "military",
                        "poi|sprite=poi_military_plane|color=hsl(273, 100%, 28%)",
                        "poi|sprite=poi_plane|color=hsl(273, 100%, 28%)"
                    ],
                    "|"
                ])
            );
        }

        let poi = &parsed["layers"][4]["layout"];
        assert_eq!(poi["icon-optional"], json!(false));
        assert_eq!(poi["text-variable-anchor"], json!(["left", "right", "bottom"]));
        assert_eq!(poi["text-radial-offset"], json!(1.2));
        assert_eq!(poi["text-field"], json!(["step", ["zoom"], "", 16, ["coalesce", ["get", "name"], ""]]));
        assert_eq!(
            poi["icon-image"],
            json!([
                "concat",
                "shields:",
                ["concat", "poi|", ["match", ["get", "class"], "cafe", "sprite=poi_coffee_cup|color=#bf5700", "poi"]],
                "|"
            ])
        );

        // Must parse cleanly against the app registry with both sprites intact.
        let reg = crate::registry();
        let parsed_style = Style::from_json(reg.style(), style_json).expect("patched Americana style parses");
        assert_eq!(parsed_style.sprites().len(), 2);
        assert_eq!(
            parsed_style.sprites()[1].source(),
            &SpriteSource::Font { family: FONT_NAME.to_owned(), assets: None }
        );

        // Disabling the toggle restores raw Americana without font-faces or the font sprite.
        let off_effects = app.set_control("shields", ControlValue::Bool(false), &mut map);
        let off_json = off_effects
            .iter()
            .find_map(|e| match e {
                HostRequest::LoadStyle(StyleLoad::Demo { json, .. }) => Some(json.as_str()),
                _ => None,
            })
            .expect("reloads unpatched Americana");
        let off_parsed = json::parse_str(off_json).unwrap();
        assert!(off_parsed.get("font-faces").is_none());
        assert_eq!(off_parsed["sprite"], json!("https://americanamap.org/sprites/sprite"));
        assert!(off_parsed["layers"][1]["layout"]["text-field"].to_string().contains("\"image\""));
        assert!(!off_parsed["layers"][1]["layout"]["text-field"].to_string().contains("shields:"));
        assert!(!off_parsed["layers"][2]["layout"]["icon-image"].to_string().contains("shields:"));
    }

    #[test]
    fn patch_style_appends_to_existing_sprite_array() {
        let demo = HighwayShields::default();
        let input = json!({
            "version": 8,
            "sprite": [{ "id": "default", "url": "https://example.org/sheet" }],
            "sources": {},
            "layers": []
        });
        let patched = demo.patch_style(input, "asset://shields.woff2").unwrap();
        assert_eq!(
            patched["sprite"],
            json!([
                { "id": "default", "url": "https://example.org/sheet" },
                {
                    "id": SPRITE_COLLECTION,
                    "org.maplibre.mlnrs:type": "font",
                    "org.maplibre.mlnrs:font": FONT_NAME,
                }
            ])
        );
    }
}
