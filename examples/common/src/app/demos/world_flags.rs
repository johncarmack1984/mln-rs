//! Showcase: "World flags" (`mln-rs-vector-sprites`).
//!
//! Fetches Natural Earth world capitals and resolves each country's vector SVG
//! flag on demand from jsDelivr (`lipis/flag-icons` or `HatScripts/circle-flags`)
//! using a normalized logical `size` option, re-rasterizing sharply as icons
//! grow with zoom or scale.

use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_style::geo::LatLng;
use mln_wire::json;
use mln_wire::json::Value;

use crate::app::{Base, Demo, DemoInfo, PlaceItem, Scene, Ui};

const FLAGS_LAYER: &str = "world-flags-capitals";
const CAPITALS_URL: &str =
    "https://cdn.jsdelivr.net/gh/nvkelso/natural-earth-vector@v5.1.2/geojson/ne_110m_populated_places_simple.geojson";
const RECT_FLAGS_TEMPLATE: &str = "https://cdn.jsdelivr.net/gh/lipis/flag-icons@7.3.2/flags/4x3/{name}.svg";
const CIRCLE_FLAGS_TEMPLATE: &str = "https://cdn.jsdelivr.net/gh/HatScripts/circle-flags@2.9.0/flags/{name}.svg";
const RECT_COLLECTION: &str = "flags-rect";
const CIRCLE_COLLECTION: &str = "flags-circle";
const LOGICAL_SIZE_PX: u32 = 36;
const LABEL_TEXT_SIZE: f64 = 11.0;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum FlagStyle {
    #[default]
    Rectangular,
    Circular,
}

impl FlagStyle {
    fn collection(self) -> &'static str {
        match self {
            Self::Rectangular => RECT_COLLECTION,
            Self::Circular => CIRCLE_COLLECTION,
        }
    }

    /// Half-height in logical pixels at `icon-size: 1`, used to keep the
    /// capital label clear of the flag at any scale.
    fn half_height_px(self) -> f64 {
        match self {
            Self::Rectangular => f64::from(LOGICAL_SIZE_PX) * 0.75 * 0.5,
            Self::Circular => f64::from(LOGICAL_SIZE_PX) * 0.5,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Region {
    #[default]
    Europe,
    CentralAmerica,
    SouthAmerica,
    Asia,
    World,
}

impl Region {
    const ALL: [Self; 5] = [Self::Europe, Self::CentralAmerica, Self::SouthAmerica, Self::Asia, Self::World];

    fn key(self) -> &'static str {
        match self {
            Self::Europe => "europe",
            Self::CentralAmerica => "central-america",
            Self::SouthAmerica => "south-america",
            Self::Asia => "asia",
            Self::World => "world",
        }
    }

    fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.key() == key)
    }

    fn place_item(self) -> PlaceItem {
        let (title, subtitle) = match self {
            Self::Europe => ("Europe", "Vatican, Spain, Serbia & Croatia"),
            Self::CentralAmerica => ("Central America", "Mexico, Guatemala, Belize & Costa Rica"),
            Self::SouthAmerica => ("South America", "Brazil, Ecuador, Peru & Bolivia"),
            Self::Asia => ("South & East Asia", "Bhutan, Cambodia, Japan & Sri Lanka"),
            Self::World => ("World", "Global view of all capitals"),
        };
        PlaceItem::new(self.key(), title, subtitle)
    }

    fn camera(self) -> CameraOptions {
        let (lat, lon, zoom) = match self {
            Self::Europe => (46.5, 10.5, 4.3),
            Self::CentralAmerica => (16.0, -92.5, 4.3),
            Self::SouthAmerica => (-14.0, -65.0, 3.3),
            Self::Asia => (23.0, 105.0, 3.6),
            Self::World => (22.0, 12.0, 1.7),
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

pub(crate) struct WorldFlags {
    style: FlagStyle,
    zoom_scale: bool,
    scale: f64,
    region: Region,
}

impl Default for WorldFlags {
    fn default() -> Self {
        Self { style: FlagStyle::Rectangular, zoom_scale: true, scale: 1.0, region: Region::Europe }
    }
}

impl WorldFlags {
    fn icon_image_expr(&self) -> Value {
        let prefix = format!("{}:", self.style.collection());
        json!(["concat", prefix, ["downcase", ["case", ["==", ["get", "adm0_a3"], "KOS"], "xk", ["get", "iso_a2"]]]])
    }

    fn scaled_expr(&self, value_at: impl Fn(f64) -> f64) -> Value {
        let s = self.scale;
        if self.zoom_scale {
            json!([
                "interpolate",
                ["linear"],
                ["zoom"],
                1,
                value_at(0.55 * s),
                5,
                value_at(1.35 * s),
                9,
                value_at(3.0 * s)
            ])
        } else {
            json!(value_at(s))
        }
    }

    fn icon_size_expr(&self) -> Value {
        self.scaled_expr(|icon_size| icon_size)
    }

    fn text_radial_offset_expr(&self) -> Value {
        let per_size = self.style.half_height_px() / LABEL_TEXT_SIZE;
        self.scaled_expr(|icon_size| icon_size * per_size + 0.55)
    }

    pub(crate) fn build_style_json(&self) -> String {
        json!({
            "version": 8,
            "name": "World Flags",
            "glyphs": "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
            "sprite": [
                {
                    "id": RECT_COLLECTION,
                    "org.maplibre.mlnrs:type": "svg",
                    "url": RECT_FLAGS_TEMPLATE,
                    "org.maplibre.mlnrs:options": { "size": LOGICAL_SIZE_PX }
                },
                {
                    "id": CIRCLE_COLLECTION,
                    "org.maplibre.mlnrs:type": "svg",
                    "url": CIRCLE_FLAGS_TEMPLATE,
                    "org.maplibre.mlnrs:options": { "size": LOGICAL_SIZE_PX }
                }
            ],
            "sources": {
                "earth": {
                    "type": "vector",
                    "url": "https://tiles.openfreemap.org/planet"
                },
                "capitals": {
                    "type": "geojson",
                    "attribution": "Natural Earth",
                    "data": CAPITALS_URL
                }
            },
            "layers": [
                {
                    "id": "land",
                    "type": "background",
                    "paint": { "background-color": "#263445" }
                },
                {
                    "id": "ice",
                    "type": "fill",
                    "source": "earth",
                    "source-layer": "landcover",
                    "filter": ["==", "class", "ice"],
                    "paint": { "fill-color": "#384a5e" }
                },
                {
                    "id": "water",
                    "type": "fill",
                    "source": "earth",
                    "source-layer": "water",
                    "paint": { "fill-color": "#1a2533" }
                },
                {
                    "id": "borders",
                    "type": "line",
                    "source": "earth",
                    "source-layer": "boundary",
                    "filter": ["all", ["==", "admin_level", 2], ["!=", "maritime", 1]],
                    "paint": { "line-color": "#485b70", "line-width": 0.9 }
                },
                {
                    "id": FLAGS_LAYER,
                    "type": "symbol",
                    "source": "capitals",
                    "filter": [
                        "all",
                        ["==", ["get", "adm0cap"], 1],
                        ["any", ["!=", ["get", "iso_a2"], "-99"], ["==", ["get", "adm0_a3"], "KOS"]]
                    ],
                    "layout": {
                        "icon-image": self.icon_image_expr(),
                        "icon-size": self.icon_size_expr(),
                        "icon-padding": 3,
                        "text-field": ["get", "name"],
                        "text-font": ["Noto Sans Regular"],
                        "text-size": LABEL_TEXT_SIZE,
                        "text-anchor": "top",
                        "text-radial-offset": self.text_radial_offset_expr(),
                        "text-optional": true,
                        "symbol-sort-key": ["-", ["coalesce", ["get", "pop_max"], 0]]
                    },
                    "paint": {
                        "text-color": "#eef2f6",
                        "text-halo-color": "#1a2533",
                        "text-halo-width": 1.3
                    }
                }
            ]
        })
        .to_string()
    }

    fn update_size(&self, cx: &mut Scene<'_>) {
        cx.set_layer_property(FLAGS_LAYER, "icon-size", &self.icon_size_expr().to_string());
        cx.set_layer_property(FLAGS_LAYER, "text-radial-offset", &self.text_radial_offset_expr().to_string());
    }
}

impl Demo for WorldFlags {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "world-flags",
            title: "World flags",
            icon: "flag",
            description: "Vector country flags rasterized on demand at any scale.",
            base: Base::Standalone,
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        if let Some(cx) = ui.select(
            "style",
            "Flag style",
            &mut self.style,
            &[(FlagStyle::Rectangular, "rect", "Rectangular"), (FlagStyle::Circular, "circle", "Circular")],
        ) {
            cx.set_layer_property(FLAGS_LAYER, "icon-image", &self.icon_image_expr().to_string());
            cx.set_layer_property(FLAGS_LAYER, "text-radial-offset", &self.text_radial_offset_expr().to_string());
        }
        if let Some(cx) = ui.switch("zoom-scale", "Zoom scaling", &mut self.zoom_scale) {
            self.update_size(cx);
        }
        if let Some(cx) = ui.slider("scale", "Flag scale", &mut self.scale, 0.5..=4.0, 0.25, "×") {
            self.update_size(cx);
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
        ui.stat("credit", "Natural Earth · flag-icons · circle-flags");
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        cx.load_json(self.build_style_json(), false);
        cx.camera(CameraUpdate { mode: CameraUpdateMode::Jump, camera: self.region.camera(), ..Default::default() });
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};

    use super::*;
    use crate::app::{App, ControlValue, HostRequest, StyleLoad};

    #[test]
    fn world_flags_controls_update_style_properties_in_place() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        let mut app = App::new();

        let open_effects = app.select_demo(Some("world-flags"), &mut map);
        let style_json = open_effects
            .iter()
            .find_map(|e| match e {
                HostRequest::LoadStyle(StyleLoad::Demo { json, .. }) => Some(json.as_str()),
                _ => None,
            })
            .expect("loads world-flags style");
        map.set_style_json(style_json).unwrap();

        let prop = |map: &mln_engine::Map, name: &str| {
            let raw = map.style().layer_property_json(FLAGS_LAYER, name).unwrap().expect("property is set");
            json::parse_str(&raw).unwrap()
        };

        let initial_offset = prop(&map, "text-radial-offset");
        assert_eq!(prop(&map, "icon-image")[1], json!("flags-rect:"));

        // Switching flag style updates icon-image and text-radial-offset without reloading.
        assert!(app.set_control("style", ControlValue::String("circle".to_owned()), &mut map).is_empty());
        assert_eq!(prop(&map, "icon-image")[1], json!("flags-circle:"));
        let circle_offset = prop(&map, "text-radial-offset");
        assert_ne!(circle_offset, initial_offset, "circular flags are taller and shift text-radial-offset");

        // Adjusting scale updates icon-size and text-radial-offset without reloading.
        assert!(app.set_control("scale", ControlValue::Number(3.0), &mut map).is_empty());
        let scaled_size = prop(&map, "icon-size");
        assert_eq!(scaled_size[0], json!("interpolate"));
        assert!((scaled_size[8].as_f64().unwrap() - 9.0).abs() < 1e-4);
        assert_ne!(prop(&map, "text-radial-offset"), circle_offset);

        // Disabling zoom scaling switches icon-size and text-radial-offset to constants.
        assert!(app.set_control("zoom-scale", ControlValue::Bool(false), &mut map).is_empty());
        assert_eq!(prop(&map, "icon-size"), json!(3.0));
        let expected_offset = 3.0 * (f64::from(LOGICAL_SIZE_PX) * 0.5 / LABEL_TEXT_SIZE) + 0.55;
        assert!((prop(&map, "text-radial-offset").as_f64().unwrap() - expected_offset).abs() < 1e-4);
    }
}
