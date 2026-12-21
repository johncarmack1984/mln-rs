//! Showcase: "3D Landmarks" (`mln-rs-gltf` + `mln-rs-clip` + Open Landmarks API).
//!
//! Fetches the live Open Landmarks catalogue from `open-landmarks.benmaps.fr`,
//! overlays its binary glTF 2.0 (`.glb`) models onto Liberty using
//! `org.maplibre.mlnrs.plugin.gltf`, and clips Liberty's overlapping `building` and
//! `building-3d` footprints in place with `org.maplibre.mlnrs.plugin.clip`.

use std::collections::BTreeMap;
use std::time::Duration;

use mln_clip::{CLIP_LAYERS_MEMBER, CLIP_MODE_MEMBER, LAYER_TYPE as CLIP_LAYER_TYPE};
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
const CLIP_SOURCE_ID: &str = "lab-landmarks-clip-source";
const LAYER_LOW_MAJOR: &str = "lab-landmarks-low-major";
const LAYER_DETAIL_MAJOR: &str = "lab-landmarks-detail-major";
const LAYER_LOW_STD: &str = "lab-landmarks-low";
const LAYER_DETAIL_STD: &str = "lab-landmarks-detail";
const ALL_LAYERS: [&str; 4] = [LAYER_LOW_MAJOR, LAYER_DETAIL_MAJOR, LAYER_LOW_STD, LAYER_DETAIL_STD];

const LAYER_CLIP_ALL: &str = "lab-landmarks-clip";
const LAYER_CLIP_MAJOR: &str = "lab-landmarks-clip-major";
const LAYER_CLIP_STD: &str = "lab-landmarks-clip-standard";
const ALL_CLIP_LAYERS: [&str; 3] = [LAYER_CLIP_ALL, LAYER_CLIP_MAJOR, LAYER_CLIP_STD];

/// The catalogue style the showcase runs on.
const BASE_STYLE: &str = "liberty";
/// Liberty's building layers clipped under landmark footprints.
const LIBERTY_BUILDING_LAYERS: &[&str] = &["building", "building-3d"];
/// Layers right above Liberty's `building-3d` so labels stay legible over 3D landmarks.
const INSERT_BEFORE_CANDIDATES: &[&str] = &["boundary_3", "waterway_line_label", "poi_r20"];

/// Open Landmarks models use X east / Y up / Z south with heading baked in.
/// `org.maplibre.mlnrs.plugin.gltf` maps (+X, +Y, +Z) at heading 0 to (West, Up, North), so
/// 180 degrees aligns (+X, +Y, +Z) cleanly to (East, Up, South).
const OPEN_LANDMARKS_HEADING_DEG: f64 = 180.0;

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
    /// Footprint polygons clipped out of Liberty's building layers (each polygon
    /// is a list of closed `[lon, lat]` rings).
    footprints: Vec<Vec<Vec<[f64; 2]>>>,
}

#[derive(Clone, Debug)]
struct LoadedChannel {
    attribution: String,
    assets: Vec<LandmarkAsset>,
    source_json: String,
    clip_source_json: String,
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
        for layer in ALL_CLIP_LAYERS {
            cx.remove_layer(layer);
        }
        cx.remove_source(SOURCE_ID);
        cx.remove_source(CLIP_SOURCE_ID);
    }

    fn apply_carve_outs(&self, cx: &mut ProbeCx<'_>) {
        for layer in ALL_CLIP_LAYERS {
            cx.remove_layer(layer);
        }
        if !self.carve_out || self.active_data().is_none() {
            return;
        }
        let detail_mode = self.detail_mode.clone();
        cx.edit_style(move |style| {
            if style.source(CLIP_SOURCE_ID).is_none() {
                return Ok(());
            }
            let targets: Vec<&str> =
                LIBERTY_BUILDING_LAYERS.iter().copied().filter(|id| style.layer(id).is_some()).collect();
            if targets.is_empty() {
                return Ok(());
            }
            for layer_json in clip_layer_specs(&detail_mode, &targets) {
                style.add_layer_json(&layer_json, None)?;
            }
            Ok(())
        });
    }

    fn attach(&self, cx: &mut ProbeCx<'_>) {
        Self::clear_overlay(cx);
        let Some(data) = self.active_data() else {
            return;
        };

        cx.add_source_json(SOURCE_ID, &data.source_json);
        cx.add_source_json(CLIP_SOURCE_ID, &data.clip_source_json);
        for layer_json in self.layer_specs() {
            cx.add_layer_json_before_first(&layer_json, INSERT_BEFORE_CANDIDATES);
        }
        self.apply_carve_outs(cx);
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
        self.apply_carve_outs(cx);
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
            description: "Open Landmarks overlaid on Liberty with building cutouts.",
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

fn asset_tier(min_zoom: f64) -> &'static str {
    if min_zoom < 14.5 { "major" } else { "standard" }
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
        let footprints = footprint_src.map(clean_footprint_polygons).unwrap_or_default();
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
            serde_json::json!({
                "type": "Feature",
                "id": idx + 1,
                "geometry": { "type": "Point", "coordinates": [a.lon, a.lat] },
                "properties": {
                    "id": a.id,
                    "name": a.name,
                    "city": a.city,
                    "tier": asset_tier(a.min_zoom),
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

    let clip_features: Vec<serde_json::Value> = assets
        .iter()
        .filter(|a| !a.footprints.is_empty())
        .map(|a| {
            let geometry = if a.footprints.len() == 1 {
                serde_json::json!({ "type": "Polygon", "coordinates": &a.footprints[0] })
            } else {
                serde_json::json!({ "type": "MultiPolygon", "coordinates": &a.footprints })
            };
            serde_json::json!({
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    "id": a.id,
                    "tier": asset_tier(a.min_zoom),
                }
            })
        })
        .collect();

    let clip_source_json = serde_json::json!({
        "type": "geojson",
        "tolerance": 0,
        "data": { "type": "FeatureCollection", "features": clip_features }
    })
    .to_string();

    Ok(LoadedChannel { attribution, assets, source_json, clip_source_json })
}

/// Tiny outward buffer applied to clip footprints so z14 vector-tile
/// quantization and simplification differences along curved building outlines
/// don't leave tall, razor-thin extrusion slivers behind.
const CLIP_MARGIN_M: f64 = 1.5;

/// Validates, closes, and slightly expands rings of a raw GeoJSON `Polygon` or
/// `MultiPolygon` footprint so malformed entries don't break GeoJSON tiling and
/// vector-tile quantization jitter along curved edges is cleanly absorbed.
fn clean_footprint_polygons(raw: RawFootprint) -> Vec<Vec<Vec<[f64; 2]>>> {
    let raw_polys = match raw {
        RawFootprint::Polygon(rings) => vec![rings],
        RawFootprint::MultiPolygon(polys) => polys,
    };
    let mut out = Vec::with_capacity(raw_polys.len());
    for rings in raw_polys {
        let Some(exterior) = rings.first().and_then(|r| clean_ring(r)) else {
            continue;
        };
        let mut cleaned = Vec::with_capacity(rings.len());
        cleaned.push(offset_ring(&exterior, CLIP_MARGIN_M));
        for hole in rings.iter().skip(1) {
            if let Some(hole) = clean_ring(hole) {
                cleaned.push(offset_ring(&hole, -CLIP_MARGIN_M));
            }
        }
        out.push(cleaned);
    }
    out
}

/// Offsets a closed `[lon, lat]` ring outward by `margin_m` meters (or inward
/// when negative) with miter clamping. Falls back to the original ring if
/// degenerate.
fn offset_ring(ring: &[[f64; 2]], margin_m: f64) -> Vec<[f64; 2]> {
    if margin_m == 0.0 || ring.len() < 4 {
        return ring.to_vec();
    }
    // Strip closing vertex and deduplicate consecutive identical points.
    let mut open: Vec<[f64; 2]> = Vec::with_capacity(ring.len());
    for &p in &ring[..ring.len() - 1] {
        if open.last() != Some(&p) {
            open.push(p);
        }
    }
    if open.len() < 3 {
        return ring.to_vec();
    }
    let ref_lon = open.iter().map(|p| p[0]).sum::<f64>() / open.len() as f64;
    let ref_lat = open.iter().map(|p| p[1]).sum::<f64>() / open.len() as f64;
    let m_per_lat = 111_320.0;
    let m_per_lon = (111_320.0 * ref_lat.to_radians().cos()).max(1.0);

    let pts: Vec<[f64; 2]> =
        open.iter().map(|&[lon, lat]| [(lon - ref_lon) * m_per_lon, (lat - ref_lat) * m_per_lat]).collect();
    let n = pts.len();
    let mut area2 = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    if area2.abs() < 1e-6 {
        return ring.to_vec();
    }
    // For CCW rings (area2 > 0), the right-hand normal (+dy, -dx) points outward.
    let sign = if area2 > 0.0 { 1.0 } else { -1.0 };

    let edge_normal = |a: [f64; 2], b: [f64; 2]| -> Option<[f64; 2]> {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len < 1e-6 {
            return None;
        }
        Some([sign * dy / len, -sign * dx / len])
    };

    let mut shifted = Vec::with_capacity(n + 1);
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        let offset = match (edge_normal(prev, curr), edge_normal(curr, next)) {
            (Some(n0), Some(n1)) => {
                let bx = n0[0] + n1[0];
                let by = n0[1] + n1[1];
                let blen = bx.hypot(by);
                if blen < 1e-6 {
                    [n0[0] * margin_m, n0[1] * margin_m]
                } else {
                    let ux = bx / blen;
                    let uy = by / blen;
                    let cos_half = (ux * n0[0] + uy * n0[1]).max(0.5);
                    let scale = margin_m / cos_half;
                    [ux * scale, uy * scale]
                }
            }
            (Some(n0), None) => [n0[0] * margin_m, n0[1] * margin_m],
            (None, Some(n1)) => [n1[0] * margin_m, n1[1] * margin_m],
            (None, None) => [0.0, 0.0],
        };
        shifted.push([ref_lon + (curr[0] + offset[0]) / m_per_lon, ref_lat + (curr[1] + offset[1]) / m_per_lat]);
    }
    if let Some(&first) = shifted.first() {
        shifted.push(first);
    }
    shifted
}

fn clean_ring(ring: &[[f64; 2]]) -> Option<Vec<[f64; 2]>> {
    let mut pts: Vec<[f64; 2]> = ring.iter().copied().filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
    if pts.len() < 3 {
        return None;
    }
    if pts.first() != pts.last() {
        pts.push(pts[0]);
    }
    (pts.len() >= 4).then_some(pts)
}

fn clip_layer_specs(detail_mode: &str, target_layers: &[&str]) -> Vec<String> {
    match detail_mode {
        "low" | "detail" => vec![clip_layer_json(LAYER_CLIP_ALL, target_layers, 13.0, None)],
        _ => vec![
            clip_layer_json(LAYER_CLIP_MAJOR, target_layers, 13.0, Some("major")),
            clip_layer_json(LAYER_CLIP_STD, target_layers, 14.0, Some("standard")),
        ],
    }
}

fn clip_layer_json(id: &str, target_layers: &[&str], minzoom: f64, tier: Option<&str>) -> String {
    let mut obj = serde_json::Map::new();
    obj.insert("id".to_owned(), serde_json::json!(id));
    obj.insert("type".to_owned(), serde_json::json!(CLIP_LAYER_TYPE));
    obj.insert("source".to_owned(), serde_json::json!(CLIP_SOURCE_ID));
    obj.insert("minzoom".to_owned(), serde_json::json!(minzoom));
    if let Some(tier) = tier {
        obj.insert("filter".to_owned(), serde_json::json!(["==", ["get", "tier"], tier]));
    }
    obj.insert(CLIP_LAYERS_MEMBER.to_owned(), serde_json::json!(target_layers));
    obj.insert(CLIP_MODE_MEMBER.to_owned(), serde_json::json!("exclude"));
    serde_json::Value::Object(obj).to_string()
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

#[cfg(test)]
mod tests {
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
    fn parses_assets_and_builds_liberty_layers_with_clip() {
        let loaded = parse_assets_channel(SAMPLE_ASSETS_JSON, "Open Landmarks; © OpenStreetMap contributors")
            .expect("assets parse");
        assert_eq!(loaded.assets.len(), 2);
        assert_eq!(loaded.assets[0].city, "Paris");
        assert_eq!(loaded.assets[0].height_m, 330);
        assert_eq!(loaded.assets[0].low_url, "https://open-landmarks.benmaps.fr/models/eiffel-tower/abc/low.glb");
        // Bridge uses the two tower bases from bridgeReplacement.buildingFootprint, not the wide strait box.
        assert_eq!(loaded.assets[1].footprints.len(), 2);

        let reg = crate::registry();
        let source: serde_json::Value = serde_json::from_str(&loaded.source_json).expect("source json");
        let clip_source: serde_json::Value = serde_json::from_str(&loaded.clip_source_json).expect("clip source json");
        assert_eq!(clip_source["tolerance"], 0);
        assert_eq!(clip_source["data"]["features"].as_array().unwrap().len(), 2);

        let base = serde_json::json!({
            "version": 8,
            "sources": {
                "openmaptiles": { "type": "vector", "tiles": ["https://example.com/{z}/{x}/{y}.mvt"] },
                SOURCE_ID: source,
                CLIP_SOURCE_ID: clip_source
            },
            "layers": [
                {
                    "id": "building",
                    "type": "fill",
                    "source": "openmaptiles",
                    "source-layer": "building",
                    "minzoom": 13
                },
                {
                    "id": "building-3d",
                    "type": "fill-extrusion",
                    "source": "openmaptiles",
                    "source-layer": "building",
                    "minzoom": 14,
                    "filter": ["!", ["has", "hide_3d"]]
                }
            ]
        })
        .to_string();
        let mut style = mln_style::Style::from_json(reg.style(), &base).expect("base style parses");
        let probe = LandmarksProbe::default();
        for layer_json in probe.layer_specs() {
            style.add_layer_json(&layer_json, None).expect("glTF layer parses");
        }
        for clip_json in clip_layer_specs(&probe.detail_mode, LIBERTY_BUILDING_LAYERS) {
            style.add_layer_json(&clip_json, None).expect("clip layer parses");
        }
        assert!(style.layer(LAYER_CLIP_MAJOR).is_some());
        assert!(style.layer(LAYER_CLIP_STD).is_some());
    }

    #[test]
    fn offset_ring_expands_outward_regardless_of_winding() {
        let ccw = [[2.2940, 48.8580], [2.2950, 48.8580], [2.2950, 48.8585], [2.2940, 48.8585], [2.2940, 48.8580]];
        let mut cw = ccw;
        cw.reverse();

        for ring in [&ccw, &cw] {
            let expanded = offset_ring(ring, CLIP_MARGIN_M);
            assert_eq!(expanded.first(), expanded.last());
            assert!(expanded.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min) < 2.2940);
            assert!(expanded.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max) > 2.2950);
            assert!(expanded.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min) < 48.8580);
            assert!(expanded.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max) > 48.8585);
        }
    }
}
