//! Showcase: "3D Landmarks" (`mln-rs-gltf` + Open Landmarks API).
//!
//! Fetches the live Open Landmarks catalogue from `open-landmarks.benmaps.fr`
//! and overlays its binary glTF 2.0 (`.glb`) models onto Protomaps Light
//! using `org.maplibre.gltf`. It extrudes Protomaps' buildings from z15,
//! leaving out the ones a landmark replaces: by the feature ids in its
//! `basemapReplacement`, or, for a landmark without them, with a
//! `["distance", ...]` filter on its `replacementFootprint`.

use std::collections::BTreeMap;
use std::time::Duration;

use mln_engine::camera::{AnimationOptions, CameraOptions, CameraUpdate, CameraUpdateMode, GesturePhase};
use mln_gltf::LAYER_TYPE as GLTF_LAYER_TYPE;
use mln_style::geo::LatLng;
use serde::Deserialize;

use crate::lab::{
    Control, ControlValue, HostState, LabEffect, MapPopup, PlaceItem, Probe, ProbeCx, ProbeMeta, QueryHit,
    SegmentOption, TapEvent,
};

const OPEN_LANDMARKS_ORIGIN: &str = "https://open-landmarks.benmaps.fr";
const SOURCE_ID: &str = "lab-landmarks-source";
const LAYER_LOW_MAJOR: &str = "lab-landmarks-low-major";
const LAYER_DETAIL_MAJOR: &str = "lab-landmarks-detail-major";
const LAYER_LOW_STD: &str = "lab-landmarks-low";
const LAYER_DETAIL_STD: &str = "lab-landmarks-detail";
const ALL_LAYERS: [&str; 4] = [LAYER_LOW_MAJOR, LAYER_DETAIL_MAJOR, LAYER_LOW_STD, LAYER_DETAIL_STD];

/// The catalogue style the showcase runs on.
const BASE_STYLE: &str = "protomaps-light";
/// Protomaps' vector source and its buildings layer.
const PROTOMAPS_SOURCE: &str = "protomaps";
const PROTOMAPS_BUILDINGS: &str = "buildings";
/// Open Landmarks lists the buildings a landmark replaces by their feature ids
/// in a Protomaps tileset. Protomaps derives feature ids from OSM ids, so they
/// match any Protomaps build that still has those OSM elements.
const PROTOMAPS_TILESET_PREFIX: &str = "protomaps-";

/// The 3D buildings the showcase adds; Protomaps Light draws buildings flat.
const LAYER_BUILDINGS_3D: &str = "lab-landmarks-buildings-3d";
/// Protomaps has one feature per building only at z15, its last zoom. Below
/// it, buildings with the same properties share a feature, and a filter
/// can't drop one building of a feature without the rest. So buildings
/// stand from z15, where the landmarks' buildings can be left out, and stay
/// flat below.
const BUILDINGS_3D_MIN_ZOOM: f64 = 15.0;
/// The height of a building whose data has none.
const DEFAULT_BUILDING_HEIGHT_M: f64 = 8.0;

/// Protomaps Light's first label layers, which the 3D buildings and landmarks go under.
const INSERT_BEFORE_CANDIDATES: &[&str] = &["address_label", "water_waterway_label", "roads_oneway", "pois"];

/// Open Landmarks models use X east / Y up / Z south with heading baked in.
/// `org.maplibre.gltf` maps (+X, +Y, +Z) at heading 0 to (West, Up, North), so
/// 180 degrees aligns (+X, +Y, +Z) cleanly to (East, Up, South).
const OPEN_LANDMARKS_HEADING_DEG: f64 = 180.0;

/// Inward inset (meters) applied to carve-out footprints so neighboring
/// buildings that only share a wall aren't dropped by `distance == 0`.
const FOOTPRINT_INSET_M: f64 = 0.5;
/// Ramer-Douglas-Peucker simplification tolerance (meters) for carve-out rings.
const FOOTPRINT_SIMPLIFY_M: f64 = 0.8;
const METERS_PER_DEG_LAT: f64 = 111_320.0;

struct Preset {
    id: &'static str,
    name: &'static str,
    subtitle: &'static str,
    lat: f64,
    lon: f64,
    zoom: f64,
    pitch: f64,
    bearing: f64,
    requires_preview: bool,
}

const PRESETS: &[Preset] = &[
    Preset {
        id: "eiffel",
        name: "Eiffel Tower",
        subtitle: "Paris · 330 m",
        lat: 48.8588,
        lon: 2.2945,
        zoom: 15.4,
        pitch: 56.0,
        bearing: 28.0,
        requires_preview: false,
    },
    Preset {
        id: "notre-dame",
        name: "Notre-Dame de Paris",
        subtitle: "Paris · 96 m",
        lat: 48.8530,
        lon: 2.3499,
        zoom: 16.8,
        pitch: 58.0,
        bearing: -35.0,
        requires_preview: false,
    },
    Preset {
        id: "arc-de-triomphe",
        name: "Arc de Triomphe",
        subtitle: "Paris · 50 m",
        lat: 48.8738,
        lon: 2.2950,
        zoom: 17.0,
        pitch: 56.0,
        bearing: 42.0,
        requires_preview: false,
    },
    Preset {
        id: "westminster",
        name: "Westminster & Big Ben",
        subtitle: "London · Preview",
        lat: 51.5000,
        lon: -0.1246,
        zoom: 16.3,
        pitch: 60.0,
        bearing: -45.0,
        requires_preview: true,
    },
    Preset {
        id: "london-eye",
        name: "London Eye",
        subtitle: "London · Preview",
        lat: 51.5033,
        lon: -0.1197,
        zoom: 16.4,
        pitch: 58.0,
        bearing: 125.0,
        requires_preview: true,
    },
    Preset {
        id: "golden-gate",
        name: "Golden Gate Bridge",
        subtitle: "San Francisco · Preview",
        lat: 37.8198,
        lon: -122.4786,
        zoom: 14.8,
        pitch: 62.0,
        bearing: 36.0,
        requires_preview: true,
    },
    Preset {
        id: "transamerica",
        name: "Transamerica Pyramid",
        subtitle: "San Francisco · Preview",
        lat: 37.7952,
        lon: -122.4028,
        zoom: 16.4,
        pitch: 60.0,
        bearing: -25.0,
        requires_preview: true,
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FetchStep {
    Pointer,
    Catalogue,
    Assets,
}

#[derive(Clone, Debug)]
struct PendingFetch {
    request_id: u64,
    channel: String,
    step: FetchStep,
    attribution: String,
}

#[derive(Clone, Debug)]
struct LandmarkAsset {
    id: String,
    name: String,
    city: &'static str,
    lon: f64,
    lat: f64,
    min_zoom: f64,
    detail_zoom: f64,
    height_m: u32,
    approved: bool,
    low_url: String,
    detail_url: String,
    attribution: String,
    /// The Protomaps feature ids of the buildings the landmark replaces.
    replaced_building_ids: Vec<u64>,
    /// Prepared carve-out polygons (each polygon is a list of closed `[lon, lat]` rings).
    footprints: Vec<Vec<Vec<[f64; 2]>>>,
}

#[derive(Clone, Debug)]
struct LoadedChannel {
    attribution: String,
    assets: Vec<LandmarkAsset>,
    source_json: String,
    /// The filter that keeps the buildings no landmark replaces; `None` when
    /// the landmarks replace none.
    carve_out_filter: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct ReleasePointer {
    release: Option<String>,
    catalogue: Option<String>,
}

#[derive(Deserialize)]
struct CatalogueResponse {
    assets: String,
    #[serde(default)]
    attribution: String,
}

#[derive(Deserialize)]
struct AssetsResponse {
    assets: Vec<RawAsset>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawAsset {
    id: String,
    name: String,
    anchor: [f64; 2],
    #[serde(default = "default_min_zoom")]
    min_zoom: f64,
    #[serde(default = "default_detail_zoom")]
    detail_zoom: f64,
    #[serde(default)]
    approved: bool,
    #[serde(default)]
    bounds_blender_m: Option<[[f64; 3]; 2]>,
    lods: RawLods,
    #[serde(default)]
    attribution: Option<String>,
    #[serde(default)]
    replacement_footprint: Option<RawFootprint>,
    #[serde(default)]
    bridge_replacement: Option<RawBridgeReplacement>,
    #[serde(default)]
    basemap_replacement: Option<RawBasemapReplacement>,
}

const fn default_min_zoom() -> f64 {
    15.0
}

const fn default_detail_zoom() -> f64 {
    17.0
}

#[derive(Deserialize)]
struct RawLods {
    low: RawLod,
    detail: RawLod,
}

#[derive(Deserialize)]
struct RawLod {
    url: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawBridgeReplacement {
    #[serde(default)]
    building_footprint: Option<RawFootprint>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawBasemapReplacement {
    tileset: String,
    #[serde(default)]
    feature_ids: Vec<u64>,
}

#[derive(Deserialize)]
#[serde(tag = "type", content = "coordinates")]
enum RawFootprint {
    Polygon(Vec<Vec<[f64; 2]>>),
    MultiPolygon(Vec<Vec<Vec<[f64; 2]>>>),
}

pub(crate) struct LandmarksProbe {
    channel: String,
    detail_mode: String,
    carve_out: bool,
    shadow_intensity: f64,
    sun_azimuth: f64,
    sun_polar: f64,
    active_place: Option<String>,
    cache: BTreeMap<String, LoadedChannel>,
    pending: Option<PendingFetch>,
    last_error: Option<String>,
}

impl Default for LandmarksProbe {
    fn default() -> Self {
        Self {
            channel: "latest".to_owned(),
            detail_mode: "auto".to_owned(),
            carve_out: true,
            shadow_intensity: 0.75,
            sun_azimuth: 225.0,
            sun_polar: 52.0,
            active_place: Some("eiffel".to_owned()),
            cache: BTreeMap::new(),
            pending: None,
            last_error: None,
        }
    }
}

impl LandmarksProbe {
    fn light_json(&self) -> serde_json::Value {
        serde_json::json!({
            "anchor": "map",
            "color": "#ffffff",
            "intensity": 0.5,
            "position": [1.5, self.sun_azimuth, self.sun_polar],
            "shadow-intensity": self.shadow_intensity
        })
    }

    fn apply_light(&self, cx: &mut ProbeCx<'_>) {
        cx.set_root_property("light", &self.light_json().to_string());
    }

    fn reset_light(cx: &mut ProbeCx<'_>) {
        cx.set_root_property(
            "light",
            r##"{"anchor":"viewport","color":"#ffffff","intensity":0.5,"position":[1.15,210,30],"shadow-intensity":0}"##,
        );
    }
    fn active_data(&self) -> Option<&LoadedChannel> {
        self.cache.get(&self.channel)
    }

    fn ensure_channel_loaded(&mut self, cx: &mut ProbeCx<'_>) {
        if self.cache.contains_key(&self.channel) {
            return;
        }
        if self.pending.as_ref().is_some_and(|p| p.channel == self.channel) {
            return;
        }
        self.last_error = None;
        let url = format!("{OPEN_LANDMARKS_ORIGIN}/api/v1/{}.json", self.channel);
        let request_id = cx.fetch_json(url);
        self.pending = Some(PendingFetch {
            request_id,
            channel: self.channel.clone(),
            step: FetchStep::Pointer,
            attribution: String::new(),
        });
    }

    fn clear_overlay(cx: &mut ProbeCx<'_>) {
        for layer in ALL_LAYERS {
            cx.remove_layer(layer);
        }
        cx.remove_layer(LAYER_BUILDINGS_3D);
        cx.remove_source(SOURCE_ID);
    }

    /// The filter that keeps the buildings no landmark replaces, when the
    /// carve-out is on.
    fn carve_out_filter(&self) -> Option<&serde_json::Value> {
        if !self.carve_out {
            return None;
        }
        self.active_data()?.carve_out_filter.as_ref()
    }

    /// Adds the 3D buildings to a style that has Protomaps' buildings.
    fn add_buildings_3d(&self, cx: &mut ProbeCx<'_>) {
        let layer_json = buildings_3d_layer_json(self.carve_out_filter());
        cx.edit_style(move |style| {
            if style.source(PROTOMAPS_SOURCE).is_none() {
                return Ok(());
            }
            let before = INSERT_BEFORE_CANDIDATES.iter().copied().find(|id| style.layer(id).is_some());
            style.add_layer_json(&layer_json, before)
        });
    }

    fn apply_carve_outs(&self, cx: &mut ProbeCx<'_>) {
        let filter = buildings_3d_filter(self.carve_out_filter()).to_string();
        cx.edit_style(move |style| {
            if style.layer(LAYER_BUILDINGS_3D).is_none() {
                return Ok(());
            }
            style.set_layer_property_json(LAYER_BUILDINGS_3D, "filter", &filter)
        });
    }

    fn attach(&self, cx: &mut ProbeCx<'_>) {
        Self::clear_overlay(cx);
        self.add_buildings_3d(cx);
        let Some(data) = self.active_data() else {
            return;
        };

        cx.add_source_json(SOURCE_ID, &data.source_json);
        for layer_json in self.layer_specs() {
            cx.add_layer_json_before_first(&layer_json, INSERT_BEFORE_CANDIDATES);
        }
    }

    fn attach_layers_only(&self, cx: &mut ProbeCx<'_>) {
        for layer in ALL_LAYERS {
            cx.remove_layer(layer);
        }
        if self.active_data().is_none() {
            return;
        }
        for layer_json in self.layer_specs() {
            cx.add_layer_json_before_first(&layer_json, INSERT_BEFORE_CANDIDATES);
        }
    }

    pub(crate) fn layer_specs(&self) -> Vec<String> {
        match self.detail_mode.as_str() {
            "low" => vec![gltf_layer_json(LAYER_LOW_STD, "low_url", 13.0, None, None)],
            "detail" => vec![gltf_layer_json(LAYER_DETAIL_STD, "detail_url", 13.0, None, None)],
            _ => vec![
                gltf_layer_json(LAYER_LOW_MAJOR, "low_url", 13.0, Some(15.0), Some("major")),
                gltf_layer_json(LAYER_DETAIL_MAJOR, "detail_url", 15.0, None, Some("major")),
                gltf_layer_json(LAYER_LOW_STD, "low_url", 14.0, Some(15.0), Some("standard")),
                gltf_layer_json(LAYER_DETAIL_STD, "detail_url", 15.0, None, Some("standard")),
            ],
        }
    }

    fn fly_to_preset(preset: &Preset, cx: &mut ProbeCx<'_>) {
        if let Ok(center) = LatLng::new(preset.lat, preset.lon) {
            cx.camera(CameraUpdate {
                mode: CameraUpdateMode::Ease,
                camera: CameraOptions {
                    center: Some(center),
                    zoom: Some(preset.zoom),
                    pitch: Some(preset.pitch),
                    bearing: Some(preset.bearing),
                    roll: Some(0.0),
                    ..Default::default()
                },
                animation: AnimationOptions::new(Duration::from_millis(750)),
                phase: GesturePhase::None,
            });
        }
    }

    fn status_text(&self) -> String {
        if let Some(ref err) = self.last_error {
            return format!("Could not load Open Landmarks ({err})");
        }
        if self.pending.is_some() {
            return "Fetching Open Landmarks catalogue…".to_owned();
        }
        if let Some(data) = self.active_data() {
            let count = data.assets.len();
            let scope = if self.channel == "latest" { "approved" } else { "preview" };
            let carve = if self.carve_out { "cutouts on" } else { "cutouts off" };
            let credit = if data.attribution.is_empty() {
                "Open Landmarks; © OpenStreetMap contributors"
            } else {
                data.attribution.as_str()
            };
            format!("{count} {scope} models · {carve} · {credit}")
        } else {
            "Loading Open Landmarks…".to_owned()
        }
    }
}

impl Probe for LandmarksProbe {
    fn meta(&self) -> ProbeMeta {
        ProbeMeta {
            id: "landmarks",
            title: "3D Landmarks",
            icon: "landmark",
            description: "Open Landmarks overlaid on Protomaps with building cutouts.",
            needs_tap: true,
            owns_style: false,
        }
    }

    fn controls(&self, _host: &HostState) -> Vec<Control> {
        let items = PRESETS.iter().map(|p| PlaceItem::new(p.id, p.name, p.subtitle)).collect();
        let shadow_display = if self.shadow_intensity <= 0.005 {
            "Off".to_owned()
        } else {
            format!("{}%", (self.shadow_intensity * 100.0).round() as i32)
        };
        vec![
            Control::places("places", "Jump to landmark", items, self.active_place.clone()),
            Control::slider_display(
                "shadow_intensity",
                "Shadows",
                self.shadow_intensity,
                0.0,
                1.0,
                0.05,
                shadow_display,
            ),
            Control::slider("sun_azimuth", "Sun angle", self.sun_azimuth, 0.0, 360.0, 5.0, "°"),
            Control::slider("sun_polar", "Sun tilt", self.sun_polar, 10.0, 80.0, 5.0, "°"),
            Control::switch("carve-out", "Carve out base buildings", self.carve_out),
            Control::segmented(
                "channel",
                "Catalogue",
                &self.channel,
                vec![SegmentOption::new("preview", "Preview"), SegmentOption::new("latest", "Approved")],
            ),
            Control::segmented(
                "detail",
                "Model detail",
                &self.detail_mode,
                vec![
                    SegmentOption::new("auto", "Auto"),
                    SegmentOption::new("low", "Low"),
                    SegmentOption::new("detail", "Detail"),
                ],
            ),
            Control::stat("status", self.status_text()),
        ]
    }

    fn activate(&mut self, cx: &mut ProbeCx<'_>) {
        cx.emit(LabEffect::LoadCatalogStyle(BASE_STYLE));
        self.apply_light(cx);
        self.ensure_channel_loaded(cx);
        self.attach(cx);
        let target =
            self.active_place.as_deref().and_then(|id| PRESETS.iter().find(|p| p.id == id)).unwrap_or(&PRESETS[0]);
        Self::fly_to_preset(target, cx);
    }

    fn on_style_loaded(&mut self, cx: &mut ProbeCx<'_>) {
        self.apply_light(cx);
        self.ensure_channel_loaded(cx);
        self.attach(cx);
    }

    fn on_control(&mut self, id: &str, value: ControlValue, cx: &mut ProbeCx<'_>) {
        match (id, value) {
            ("places", ControlValue::String(place)) => {
                if let Some(preset) = PRESETS.iter().find(|p| p.id == place) {
                    self.active_place = Some(place);
                    if preset.requires_preview && self.channel != "preview" {
                        self.channel = "preview".to_owned();
                        self.ensure_channel_loaded(cx);
                        if self.active_data().is_some() {
                            self.attach(cx);
                        }
                    }
                    Self::fly_to_preset(preset, cx);
                }
            }
            ("shadow_intensity", ControlValue::Number(v)) => {
                self.shadow_intensity = v.clamp(0.0, 1.0);
                self.apply_light(cx);
            }
            ("sun_azimuth", ControlValue::Number(v)) => {
                self.sun_azimuth = v.rem_euclid(360.0);
                self.apply_light(cx);
            }
            ("sun_polar", ControlValue::Number(v)) => {
                self.sun_polar = v.clamp(10.0, 80.0);
                self.apply_light(cx);
            }
            ("carve-out", ControlValue::Bool(on)) => {
                self.carve_out = on;
                self.apply_carve_outs(cx);
            }
            ("channel", ControlValue::String(ch)) if (ch == "preview" || ch == "latest") && self.channel != ch => {
                self.channel = ch;
                self.last_error = None;
                self.ensure_channel_loaded(cx);
                if self.active_data().is_some() {
                    self.attach(cx);
                }
            }
            ("detail", ControlValue::String(mode))
                if matches!(mode.as_str(), "auto" | "low" | "detail") && self.detail_mode != mode =>
            {
                self.detail_mode = mode;
                self.attach_layers_only(cx);
            }
            _ => {}
        }
    }

    fn on_fetch_result(&mut self, request_id: u64, result: Result<String, String>, cx: &mut ProbeCx<'_>) -> bool {
        let Some(pending) = self.pending.as_ref() else {
            return false;
        };
        if pending.request_id != request_id {
            return false;
        }
        let pending = self.pending.take().unwrap_or(PendingFetch {
            request_id,
            channel: self.channel.clone(),
            step: FetchStep::Pointer,
            attribution: String::new(),
        });

        let body = match result {
            Ok(body) => body,
            Err(err) => {
                self.last_error = Some(err);
                return true;
            }
        };

        match pending.step {
            FetchStep::Pointer => match serde_json::from_str::<ReleasePointer>(&body) {
                Ok(pointer) => match (pointer.release, pointer.catalogue) {
                    (Some(_), Some(catalogue_path)) => {
                        let url = resolve_url(&catalogue_path);
                        let next_id = cx.fetch_json(url);
                        self.pending = Some(PendingFetch {
                            request_id: next_id,
                            channel: pending.channel,
                            step: FetchStep::Catalogue,
                            attribution: String::new(),
                        });
                    }
                    _ => {
                        self.last_error = Some("channel has no published release".to_owned());
                    }
                },
                Err(e) => {
                    self.last_error = Some(format!("invalid release pointer: {e}"));
                }
            },
            FetchStep::Catalogue => match serde_json::from_str::<CatalogueResponse>(&body) {
                Ok(catalogue) => {
                    let url = resolve_url(&catalogue.assets);
                    let next_id = cx.fetch_json(url);
                    self.pending = Some(PendingFetch {
                        request_id: next_id,
                        channel: pending.channel,
                        step: FetchStep::Assets,
                        attribution: catalogue.attribution,
                    });
                }
                Err(e) => {
                    self.last_error = Some(format!("invalid catalogue: {e}"));
                }
            },
            FetchStep::Assets => match parse_assets_channel(&body, &pending.attribution) {
                Ok(loaded) => {
                    self.last_error = None;
                    self.cache.insert(pending.channel.clone(), loaded);
                    if pending.channel == self.channel {
                        self.attach(cx);
                    }
                }
                Err(err) => {
                    self.last_error = Some(err);
                }
            },
        }
        true
    }

    fn on_tap(&mut self, tap: TapEvent, cx: &mut ProbeCx<'_>) {
        cx.emit(LabEffect::QueryRenderedFeatures {
            screen: tap.screen,
            layers: Some(ALL_LAYERS.iter().map(|s| (*s).to_owned()).collect()),
        });
    }

    fn on_query_result(&mut self, tap: TapEvent, hits: &[QueryHit], cx: &mut ProbeCx<'_>) {
        let Some(hit) = hits.iter().find(|h| ALL_LAYERS.contains(&h.layer.as_str())) else {
            cx.set_popup(None);
            return;
        };
        let title = hit.prop("name").unwrap_or("Landmark").to_owned();
        let city = hit.prop("city").unwrap_or("Landmark");
        let height = hit.prop("height_m").unwrap_or("?");
        let status = if hit.prop("approved") == Some("true") { "Approved" } else { "Preview" };
        let subtitle = format!("{city} · {height} m · {status}");
        let mut rows = Vec::new();
        if let Some(z) = hit.prop("min_zoom") {
            rows.push(("Visible from".to_owned(), format!("z{z}")));
        }
        if let Some(z) = hit.prop("detail_zoom") {
            rows.push(("Detail from".to_owned(), format!("z{z}")));
        }
        let attribution = hit.prop("attribution").unwrap_or("Open Landmarks; © OpenStreetMap contributors");
        rows.push(("Credit".to_owned(), attribution.to_owned()));
        cx.set_popup(Some(MapPopup { screen_x: tap.screen.x, screen_y: tap.screen.y, title, subtitle, rows }));
    }

    fn deactivate(&mut self, cx: &mut ProbeCx<'_>) {
        self.pending = None;
        Self::clear_overlay(cx);
        Self::reset_light(cx);
    }
}

fn resolve_url(path: &str) -> String {
    if path.starts_with("http://") || path.starts_with("https://") {
        path.to_owned()
    } else if path.starts_with('/') {
        format!("{OPEN_LANDMARKS_ORIGIN}{path}")
    } else {
        format!("{OPEN_LANDMARKS_ORIGIN}/{path}")
    }
}

fn classify_city(lon: f64, lat: f64) -> &'static str {
    if (-123.0..=-122.0).contains(&lon) && (37.5..=38.0).contains(&lat) {
        "San Francisco"
    } else if (-0.5..=0.3).contains(&lon) && (51.3..=51.7).contains(&lat) {
        "London"
    } else if (2.0..=2.6).contains(&lon) && (48.7..=49.0).contains(&lat) {
        "Paris"
    } else {
        "Landmark"
    }
}

fn parse_assets_channel(body: &str, catalogue_attribution: &str) -> Result<LoadedChannel, String> {
    let response: AssetsResponse = serde_json::from_str(body).map_err(|e| format!("invalid assets payload: {e}"))?;
    let mut assets = Vec::with_capacity(response.assets.len());
    for raw in response.assets {
        let [lon, lat] = raw.anchor;
        if !lon.is_finite() || !lat.is_finite() {
            continue;
        }
        let height_m = raw.bounds_blender_m.map_or(0, |[min, max]| (max[2] - min[2]).max(0.0).round() as u32);
        let footprint_src = raw.bridge_replacement.and_then(|br| br.building_footprint).or(raw.replacement_footprint);
        let footprints = footprint_src.map(prepare_footprint_polygons).unwrap_or_default();
        let replaced_building_ids = raw
            .basemap_replacement
            .filter(|r| r.tileset.starts_with(PROTOMAPS_TILESET_PREFIX))
            .map(|r| r.feature_ids)
            .unwrap_or_default();
        assets.push(LandmarkAsset {
            id: raw.id,
            name: raw.name,
            city: classify_city(lon, lat),
            lon,
            lat,
            min_zoom: raw.min_zoom,
            detail_zoom: raw.detail_zoom,
            height_m,
            approved: raw.approved,
            low_url: resolve_url(&raw.lods.low.url),
            detail_url: resolve_url(&raw.lods.detail.url),
            attribution: raw.attribution.unwrap_or_else(|| catalogue_attribution.to_owned()),
            replaced_building_ids,
            footprints,
        });
    }

    let attribution = if catalogue_attribution.is_empty() {
        "Open Landmarks; © OpenStreetMap contributors".to_owned()
    } else {
        catalogue_attribution.to_owned()
    };

    let features: Vec<serde_json::Value> = assets
        .iter()
        .enumerate()
        .map(|(idx, a)| {
            let tier = if a.min_zoom < 14.5 { "major" } else { "standard" };
            serde_json::json!({
                "type": "Feature",
                "id": idx + 1,
                "geometry": { "type": "Point", "coordinates": [a.lon, a.lat] },
                "properties": {
                    "id": a.id,
                    "name": a.name,
                    "city": a.city,
                    "tier": tier,
                    "min_zoom": a.min_zoom,
                    "detail_zoom": a.detail_zoom,
                    "height_m": a.height_m,
                    "approved": a.approved,
                    "low_url": a.low_url,
                    "detail_url": a.detail_url,
                    "attribution": a.attribution,
                }
            })
        })
        .collect();

    let source_json = serde_json::json!({
        "type": "geojson",
        "attribution": attribution,
        "data": { "type": "FeatureCollection", "features": features }
    })
    .to_string();

    let carve_out_filter = carve_out_filter(&assets);
    Ok(LoadedChannel { attribution, assets, source_json, carve_out_filter })
}

/// The filter that keeps the buildings none of `assets` replaces: those
/// without a replaced feature id, and away from the footprints of the
/// landmarks that list no ids. `None` when `assets` replace no buildings.
fn carve_out_filter(assets: &[LandmarkAsset]) -> Option<serde_json::Value> {
    let mut ids: Vec<u64> = assets.iter().flat_map(|a| a.replaced_building_ids.iter().copied()).collect();
    ids.sort_unstable();
    ids.dedup();
    let unlisted: Vec<&Vec<Vec<[f64; 2]>>> =
        assets.iter().filter(|a| a.replaced_building_ids.is_empty()).flat_map(|a| a.footprints.iter()).collect();

    let mut keep = Vec::new();
    if !ids.is_empty() {
        keep.push(serde_json::json!(["match", ["id"], ids, false, true]));
    }
    if !unlisted.is_empty() {
        keep.push(serde_json::json!([">", ["distance", multipolygon_geojson(&unlisted)], 0]));
    }
    match keep.len() {
        0 => None,
        1 => keep.pop(),
        _ => Some(serde_json::Value::Array([serde_json::json!("all")].into_iter().chain(keep).collect())),
    }
}

fn multipolygon_geojson(polygons: &[&Vec<Vec<[f64; 2]>>]) -> serde_json::Value {
    serde_json::json!({
        "type": "MultiPolygon",
        "coordinates": polygons,
    })
}

/// The 3D buildings' filter: Protomaps' buildings and building parts, less
/// those `carve_out` leaves out.
fn buildings_3d_filter(carve_out: Option<&serde_json::Value>) -> serde_json::Value {
    let buildings = serde_json::json!(["match", ["get", "kind"], ["building", "building_part"], true, false]);
    match carve_out {
        Some(keep) => serde_json::json!(["all", buildings, keep]),
        None => buildings,
    }
}

fn buildings_3d_layer_json(carve_out: Option<&serde_json::Value>) -> String {
    serde_json::json!({
        "id": LAYER_BUILDINGS_3D,
        "type": "fill-extrusion",
        "source": PROTOMAPS_SOURCE,
        "source-layer": PROTOMAPS_BUILDINGS,
        "minzoom": BUILDINGS_3D_MIN_ZOOM,
        "filter": buildings_3d_filter(carve_out),
        "paint": {
            "fill-extrusion-color": "#d9d6d1",
            "fill-extrusion-height": ["coalesce", ["get", "height"], DEFAULT_BUILDING_HEIGHT_M],
            "fill-extrusion-base": ["coalesce", ["get", "min_height"], 0],
        }
    })
    .to_string()
}

fn gltf_layer_json(id: &str, url_prop: &str, minzoom: f64, maxzoom: Option<f64>, tier: Option<&str>) -> String {
    let mut obj = serde_json::Map::new();
    obj.insert("id".to_owned(), serde_json::json!(id));
    obj.insert("type".to_owned(), serde_json::json!(GLTF_LAYER_TYPE));
    obj.insert("source".to_owned(), serde_json::json!(SOURCE_ID));
    obj.insert("minzoom".to_owned(), serde_json::json!(minzoom));
    if let Some(maxzoom) = maxzoom {
        obj.insert("maxzoom".to_owned(), serde_json::json!(maxzoom));
    }
    if let Some(tier) = tier {
        obj.insert("filter".to_owned(), serde_json::json!(["==", ["get", "tier"], tier]));
    }
    obj.insert(
        "layout".to_owned(),
        serde_json::json!({
            "model-url": ["get", url_prop],
        }),
    );
    obj.insert(
        "paint".to_owned(),
        serde_json::json!({
            "model-heading": OPEN_LANDMARKS_HEADING_DEG,
            "model-scale": 1.0,
            "model-scale-mode": "meters",
            "model-occlusion": true,
        }),
    );
    serde_json::Value::Object(obj).to_string()
}

/// Converts a raw GeoJSON `Polygon` or `MultiPolygon` into slightly inset and
/// simplified polygon rings suitable for `["distance", ...]` carve-out filters.
fn prepare_footprint_polygons(raw: RawFootprint) -> Vec<Vec<Vec<[f64; 2]>>> {
    let raw_polys = match raw {
        RawFootprint::Polygon(rings) => vec![rings],
        RawFootprint::MultiPolygon(polys) => polys,
    };
    let mut out = Vec::with_capacity(raw_polys.len());
    for rings in raw_polys {
        let Some(exterior_raw) = rings.first() else {
            continue;
        };
        let Some(exterior) = prepare_ring(exterior_raw, true) else {
            continue;
        };
        let mut prepared_rings = Vec::with_capacity(rings.len());
        prepared_rings.push(exterior);
        for hole_raw in rings.iter().skip(1) {
            if let Some(hole) = prepare_ring(hole_raw, false) {
                prepared_rings.push(hole);
            }
        }
        out.push(prepared_rings);
    }
    out
}

/// Insets a ring into the polygon interior (inward for exterior rings, outward
/// for holes) by [`FOOTPRINT_INSET_M`] when safe, then simplifies it with RDP.
fn prepare_ring(ring: &[[f64; 2]], is_exterior: bool) -> Option<Vec<[f64; 2]>> {
    // Strip consecutive duplicates and the closing point.
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(ring.len());
    for &p in ring {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if pts.last().is_none_or(|&prev| (prev[0] - p[0]).abs() > 1e-11 || (prev[1] - p[1]).abs() > 1e-11) {
            pts.push(p);
        }
    }
    if pts.len() >= 2 {
        let first = pts[0];
        let last = *pts.last()?;
        if (first[0] - last[0]).abs() <= 1e-11 && (first[1] - last[1]).abs() <= 1e-11 {
            pts.pop();
        }
    }
    if pts.len() < 3 {
        return None;
    }

    let n = pts.len() as f64;
    let lon0 = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let lat0 = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let m_per_deg_lon = (METERS_PER_DEG_LAT * lat0.to_radians().cos()).max(1.0);

    let local: Vec<[f64; 2]> =
        pts.iter().map(|p| [(p[0] - lon0) * m_per_deg_lon, (p[1] - lat0) * METERS_PER_DEG_LAT]).collect();

    let orig_area = signed_area(&local);
    if orig_area.abs() < 1.0 {
        return None;
    }

    // Simplify first so tiny jagged edges don't create noisy miter normals.
    let simplified = simplify_closed_ring(&local, FOOTPRINT_SIMPLIFY_M);
    if simplified.len() < 3 {
        return None;
    }
    let simp_area = signed_area(&simplified);
    if simp_area.abs() < 1.0 {
        return None;
    }

    // Offset toward the polygon interior: inward for exterior rings, outward for holes.
    let offset_dist = if is_exterior { FOOTPRINT_INSET_M } else { -FOOTPRINT_INSET_M };
    let final_local = inset_ring(&simplified, offset_dist)
        .filter(|candidate| {
            let area = signed_area(candidate);
            area.signum() == simp_area.signum() && area.abs() >= simp_area.abs() * 0.25
        })
        .unwrap_or(simplified);

    let mut geo: Vec<[f64; 2]> =
        final_local.into_iter().map(|[x, y]| [lon0 + x / m_per_deg_lon, lat0 + y / METERS_PER_DEG_LAT]).collect();
    if geo.len() < 3 {
        return None;
    }
    geo.push(geo[0]);
    Some(geo)
}

fn signed_area(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn inset_ring(ring: &[[f64; 2]], inward_dist: f64) -> Option<Vec<[f64; 2]>> {
    let n = ring.len();
    if n < 3 {
        return None;
    }
    // Positive signed area = CCW; left normal (-dy, dx) points inward for CCW.
    let ccw_sign = if signed_area(ring) >= 0.0 { 1.0 } else { -1.0 };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = ring[(i + n - 1) % n];
        let curr = ring[i];
        let next = ring[(i + 1) % n];

        let e1 = [curr[0] - prev[0], curr[1] - prev[1]];
        let e2 = [next[0] - curr[0], next[1] - curr[1]];
        let len1 = e1[0].hypot(e1[1]);
        let len2 = e2[0].hypot(e2[1]);
        if len1 < 1e-6 || len2 < 1e-6 {
            out.push(curr);
            continue;
        }
        let n1 = [-e1[1] / len1 * ccw_sign, e1[0] / len1 * ccw_sign];
        let n2 = [-e2[1] / len2 * ccw_sign, e2[0] / len2 * ccw_sign];

        let bx = n1[0] + n2[0];
        let by = n1[1] + n2[1];
        let blen = bx.hypot(by);
        if blen < 1e-6 {
            out.push([curr[0] + n1[0] * inward_dist, curr[1] + n1[1] * inward_dist]);
            continue;
        }
        let bisector = [bx / blen, by / blen];
        let denom = (bisector[0] * n1[0] + bisector[1] * n1[1]).max(0.5);
        let scale = (inward_dist / denom).clamp(-inward_dist.abs() * 1.5, inward_dist.abs() * 1.5);
        out.push([curr[0] + bisector[0] * scale, curr[1] + bisector[1] * scale]);
    }
    Some(out)
}

fn simplify_closed_ring(ring: &[[f64; 2]], tolerance: f64) -> Vec<[f64; 2]> {
    if ring.len() <= 4 {
        return ring.to_vec();
    }
    // Split at the vertex farthest from vertex 0 so RDP handles the closed loop cleanly.
    let mut split = 1usize;
    let mut max_d2 = -1.0;
    for (i, p) in ring.iter().enumerate().skip(1) {
        let dx = p[0] - ring[0][0];
        let dy = p[1] - ring[0][1];
        let d2 = dx * dx + dy * dy;
        if d2 > max_d2 {
            max_d2 = d2;
            split = i;
        }
    }
    let tol2 = tolerance * tolerance;
    let mut first_half = rdp(&ring[..=split], tol2);
    let mut second_chain = Vec::with_capacity(ring.len() - split + 1);
    second_chain.extend_from_slice(&ring[split..]);
    second_chain.push(ring[0]);
    let second_half = rdp(&second_chain, tol2);

    // Join both simplified chains without duplicating endpoints `split` and `0`.
    first_half.pop();
    first_half.extend_from_slice(&second_half[..second_half.len().saturating_sub(1)]);
    if first_half.len() < 3 { ring.to_vec() } else { first_half }
}

fn rdp(points: &[[f64; 2]], tol2: f64) -> Vec<[f64; 2]> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let start = points[0];
    let end = points[points.len() - 1];
    let mut max_idx = 0;
    let mut max_d2 = -1.0;
    for (i, &p) in points.iter().enumerate().skip(1).take(points.len() - 2) {
        let d2 = point_to_segment_dist2(p, start, end);
        if d2 > max_d2 {
            max_d2 = d2;
            max_idx = i;
        }
    }
    if max_d2 > tol2 {
        let mut left = rdp(&points[..=max_idx], tol2);
        let right = rdp(&points[max_idx..], tol2);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![start, end]
    }
}

fn point_to_segment_dist2(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-12 {
        let px = p[0] - a[0];
        let py = p[1] - a[1];
        return px * px + py * py;
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    let proj_x = a[0] + t * dx;
    let proj_y = a[1] + t * dy;
    let ex = p[0] - proj_x;
    let ey = p[1] - proj_y;
    ex * ex + ey * ey
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use mln_style::expression::{EvaluationContext, Functions, Value, create_expression_from_str};
    use mln_style::feature::{
        FeatureType, GeometryCollection, GeometryTileFeature, Identifier, ValueRef, convert_geometry_to_tile,
    };
    use mln_style::tile_id::CanonicalTileID;

    use super::*;

    const SAMPLE_ASSETS_JSON: &str = r#"{
        "schemaVersion": 1,
        "release": "preview-test",
        "assets": [
            {
                "id": "eiffel-tower",
                "name": "Tour Eiffel",
                "anchor": [2.2945, 48.85826],
                "minZoom": 15,
                "detailZoom": 17,
                "approved": true,
                "boundsBlenderM": [[-62, -62, 0], [62, 62, 330]],
                "lods": {
                    "low": { "url": "/models/eiffel-tower/abc/low.glb" },
                    "detail": { "url": "/models/eiffel-tower/def/detail.glb" }
                },
                "replacementFootprint": {
                    "type": "Polygon",
                    "coordinates": [[
                        [2.2938, 48.8578],
                        [2.2952, 48.8578],
                        [2.2952, 48.8587],
                        [2.2938, 48.8587],
                        [2.2938, 48.8578]
                    ]]
                },
                "basemapReplacement": {
                    "tileset": "protomaps-20260911",
                    "featureIds": [35184377102196, 52776562248087],
                    "toleranceM": 0.75,
                    "sourceZoom": 15
                }
            },
            {
                "id": "golden-gate-bridge",
                "name": "Golden Gate Bridge",
                "anchor": [-122.47856, 37.81976],
                "minZoom": 13,
                "detailZoom": 16,
                "approved": false,
                "boundsBlenderM": [[-200, -1400, 0], [200, 1400, 229]],
                "lods": {
                    "low": { "url": "/models/golden-gate-bridge/abc/low.glb" },
                    "detail": { "url": "/models/golden-gate-bridge/def/detail.glb" }
                },
                "replacementFootprint": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-122.49, 37.80], [-122.46, 37.80], [-122.46, 37.84], [-122.49, 37.84], [-122.49, 37.80]
                    ]]
                },
                "bridgeReplacement": {
                    "buildingFootprint": {
                        "type": "MultiPolygon",
                        "coordinates": [
                            [[[-122.4795, 37.8254], [-122.4790, 37.8254], [-122.4790, 37.8256], [-122.4795, 37.8256], [-122.4795, 37.8254]]],
                            [[[-122.4781, 37.8139], [-122.4776, 37.8139], [-122.4776, 37.8141], [-122.4781, 37.8141], [-122.4781, 37.8139]]]
                        ]
                    }
                }
            }
        ]
    }"#;

    #[test]
    fn parses_assets_and_builds_layers_that_parse() {
        let loaded = parse_assets_channel(SAMPLE_ASSETS_JSON, "Open Landmarks; © OpenStreetMap contributors")
            .expect("assets parse");
        assert_eq!(loaded.assets.len(), 2);
        assert_eq!(loaded.assets[0].city, "Paris");
        assert_eq!(loaded.assets[0].height_m, 330);
        assert_eq!(loaded.assets[0].low_url, "https://open-landmarks.benmaps.fr/models/eiffel-tower/abc/low.glb");
        assert_eq!(loaded.assets[0].replaced_building_ids, [35_184_377_102_196, 52_776_562_248_087]);
        // Bridge uses the two tower bases from bridgeReplacement.buildingFootprint, not the wide strait box.
        assert_eq!(loaded.assets[1].footprints.len(), 2);

        let reg = crate::registry();
        let source: serde_json::Value = serde_json::from_str(&loaded.source_json).expect("source json");
        let base = serde_json::json!({
            "version": 8,
            "sources": {
                PROTOMAPS_SOURCE: { "type": "vector", "tiles": ["https://example.com/{z}/{x}/{y}.mvt"] },
                SOURCE_ID: source
            },
            "layers": []
        })
        .to_string();
        let mut style = mln_style::Style::from_json(reg.style(), &base).expect("base style parses");
        style
            .add_layer_json(&buildings_3d_layer_json(loaded.carve_out_filter.as_ref()), None)
            .expect("3D buildings parse");
        for layer_json in LandmarksProbe::default().layer_specs() {
            style.add_layer_json(&layer_json, None).expect("glTF layer parses");
        }
    }

    /// A Protomaps building at `lon`/`lat` with feature id `id`.
    struct Building {
        id: u64,
        tile: CanonicalTileID,
        geometry: GeometryCollection,
    }

    impl Building {
        fn at(id: u64, lon: f64, lat: f64) -> Self {
            let z = 15u8;
            let n = f64::from(1u32 << z);
            let x = ((lon + 180.0) / 360.0 * n).floor() as u32;
            let lat_rad = lat.to_radians();
            let y = ((1.0 - lat_rad.tan().asinh() / std::f64::consts::PI) / 2.0 * n).floor() as u32;
            let tile = CanonicalTileID { z, x, y };
            let d = 0.00005;
            let ring = vec![
                (lon - d, lat - d),
                (lon + d, lat - d),
                (lon + d, lat + d),
                (lon - d, lat + d),
                (lon - d, lat - d),
            ];
            let square = geo_types::Polygon::new(ring.into(), Vec::new());
            let geometry = convert_geometry_to_tile(&square.into(), &tile);
            Self { id, tile, geometry }
        }

        fn drawn_with(&self, filter: &serde_json::Value) -> bool {
            let expression =
                create_expression_from_str(&filter.to_string(), &Functions::with_builtins()).expect("filter parses");
            let cx = EvaluationContext::from_feature(Some(self)).with_canonical_tile_id(Some(&self.tile));
            expression.evaluate(&cx).expect("filter evaluates") == Value::Bool(true)
        }
    }

    impl GeometryTileFeature for Building {
        fn feature_type(&self) -> FeatureType {
            FeatureType::Polygon
        }
        fn value_ref(&self, key: &str) -> Option<ValueRef<'_>> {
            (key == "kind").then_some(ValueRef::String("building"))
        }
        fn id(&self) -> Identifier {
            Identifier::Uint(self.id)
        }
        fn geometries(&self) -> Result<Cow<'_, GeometryCollection>, mln_style::error::Error> {
            Ok(Cow::Borrowed(&self.geometry))
        }
    }

    #[test]
    fn carve_out_leaves_out_listed_buildings_and_those_under_unlisted_footprints() {
        let loaded = parse_assets_channel(SAMPLE_ASSETS_JSON, "").expect("assets parse");
        let filter = buildings_3d_filter(loaded.carve_out_filter.as_ref());

        // Listed by id, wherever it is.
        assert!(!Building::at(35_184_377_102_196, 2.30, 48.86).drawn_with(&filter));
        // Unlisted, but on a Golden Gate tower base: that landmark lists no ids.
        assert!(!Building::at(1, -122.47925, 37.8255).drawn_with(&filter));
        // Unlisted, on the Eiffel Tower's footprint: that landmark lists its buildings by id.
        assert!(Building::at(2, 2.2945, 48.8582).drawn_with(&filter));
        assert!(Building::at(3, 2.30, 48.86).drawn_with(&filter));
        assert!(Building::at(35_184_377_102_196, 2.30, 48.86).drawn_with(&buildings_3d_filter(None)));
    }

    #[test]
    fn inset_shrinks_exterior_ring_without_inverting_thin_shapes() {
        // 100 m x 100 m square around the equator shrinks inward by ~0.5 m on each side.
        let d = 50.0 / METERS_PER_DEG_LAT;
        let square = vec![[-d, -d], [d, -d], [d, d], [-d, d], [-d, -d]];
        let prepared = prepare_ring(&square, true).expect("square prepares");
        assert_eq!(prepared.first(), prepared.last());
        let max_x = prepared.iter().map(|p| p[0].abs()).fold(0.0f64, f64::max);
        assert!(max_x < d && max_x > d * 0.95, "expected slight inward inset: max_x={max_x}, d={d}");

        // A 0.6 m wide sliver must not invert or disappear when inset by 0.5 m.
        let w = 0.3 / METERS_PER_DEG_LAT;
        let h = 20.0 / METERS_PER_DEG_LAT;
        let sliver = vec![[-w, -h], [w, -h], [w, h], [-w, h], [-w, -h]];
        let prepared_sliver = prepare_ring(&sliver, true).expect("sliver falls back safely");
        assert!(prepared_sliver.len() >= 4);
    }
}
