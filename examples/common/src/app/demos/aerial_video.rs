//! Showcase: "Aerial video" (drone video over 3D terrain with live corner updates).
//!
//! Drapes the Pacifica, California drone loop (MP4 + WebM multi-URL fallback)
//! onto Liberty's 3D terrain, with anchored, oblique (perspective trapezoid),
//! and continuously moving footprint modes updated via `VideoSourceType::set_coordinates`.

use std::f64::consts::TAU;

use geo_types::{Geometry, LineString};
use mln_builtins::sources::geojson as geojson_source;
use mln_style::feature::geojson::GeoJson;
use mln_style::geo::LatLng;
use mln_style::sources::VideoSourceType;
use mln_style::sources::geojson::GeoJSONOptions;
use serde_json::json;

use super::playback::Playback;
use crate::app::{Base, Demo, DemoInfo, Scene, Ui};

const BASE_STYLE: &str = "liberty-3d";

pub(crate) const VIDEO_SOURCE: &str = "app-aerial-video";
const VIDEO_LAYER: &str = "app-aerial-video-layer";
const OUTLINE_SOURCE: &str = "app-aerial-outline";
const OUTLINE_LAYER: &str = "app-aerial-outline-layer";

const DRONE_MP4_URL: &str = "https://static-assets.mapbox.com/mapbox-gl-js/drone.mp4";
const DRONE_WEBM_URL: &str = "https://static-assets.mapbox.com/mapbox-gl-js/drone.webm";

/// Length of the Pacifica drone clip in seconds.
const CLIP_DURATION_S: f64 = 19.7;

/// Canonical georeferenced corners of the Pacifica drone clip (clockwise from top-left).
const ANCHORED_COORDS: [[f64; 2]; 4] = [
    [-122.515_963_912_010_19, 37.562_388_167_660_53],
    [-122.514_676_451_683_04, 37.564_101_833_129_65],
    [-122.513_093_948_364_26, 37.563_391_708_549_425],
    [-122.514_231_204_986_57, 37.561_618_493_666_71],
];

const LABEL_INSERT_BEFORE: &[&str] = &["boundary_3", "waterway_line_label", "road_label", "poi_r20", "place_other"];

/// Builds the 4-corner quad `[top_left, top_right, bottom_right, bottom_left]`
/// for the active footprint mode and clip position.
pub(crate) fn footprint_coords(mode: &str, position_s: f64) -> [[f64; 2]; 4] {
    match mode {
        "oblique" => oblique_coords(),
        "sweep" => sweep_coords(position_s / CLIP_DURATION_S),
        _ => ANCHORED_COORDS,
    }
}

/// Foreshortened camera-frustum trapezoid centered on the Pacifica ridge so
/// projective warping over 3D terrain is clearly visible.
fn oblique_coords() -> [[f64; 2]; 4] {
    let [tl, tr, br, bl] = ANCHORED_COORDS;
    let top_mid = [f64::midpoint(tl[0], tr[0]), f64::midpoint(tl[1], tr[1])];
    let bot_mid = [f64::midpoint(bl[0], br[0]), f64::midpoint(bl[1], br[1])];
    let top_half = [(tr[0] - tl[0]) * 0.5, (tr[1] - tl[1]) * 0.5];
    let bot_half = [(br[0] - bl[0]) * 0.5, (br[1] - bl[1]) * 0.5];
    let forward = [top_mid[0] - bot_mid[0], top_mid[1] - bot_mid[1]];

    let far_center = [top_mid[0] + forward[0] * 0.35, top_mid[1] + forward[1] * 0.35];
    let near_center = [bot_mid[0] - forward[0] * 0.1, bot_mid[1] - forward[1] * 0.1];

    [
        [far_center[0] - top_half[0] * 1.45, far_center[1] - top_half[1] * 1.45],
        [far_center[0] + top_half[0] * 1.45, far_center[1] + top_half[1] * 1.45],
        [near_center[0] + bot_half[0] * 0.55, near_center[1] + bot_half[1] * 0.55],
        [near_center[0] - bot_half[0] * 0.55, near_center[1] - bot_half[1] * 0.55],
    ]
}

/// Smoothly glides and banks the 4-corner quad along a closed coastal flight
/// loop synchronized with `phase` in `[0, 1)`.
fn sweep_coords(phase: f64) -> [[f64; 2]; 4] {
    let theta = phase.rem_euclid(1.0) * TAU;
    let center = [
        ANCHORED_COORDS.iter().map(|p| p[0]).sum::<f64>() * 0.25,
        ANCHORED_COORDS.iter().map(|p| p[1]).sum::<f64>() * 0.25,
    ];
    // Figure-eight flight path hugging the coastal hills around Pacifica.
    let offset_lon = 0.0020 * theta.sin();
    let offset_lat = 0.0014 * (2.0 * theta).sin();
    let cos_lat = center[1].to_radians().cos();
    let bank = 0.35 * theta.cos();
    let (sin_b, cos_b) = bank.sin_cos();

    ANCHORED_COORDS.map(|[lon, lat]| {
        let dx = (lon - center[0]) * cos_lat;
        let dy = lat - center[1];
        let rx = dx * cos_b - dy * sin_b;
        let ry = dx * sin_b + dy * cos_b;
        [center[0] + offset_lon + rx / cos_lat, center[1] + offset_lat + ry]
    })
}

fn to_lat_lngs(coords: [[f64; 2]; 4]) -> Option<[LatLng; 4]> {
    Some([
        LatLng::new(coords[0][1], coords[0][0]).ok()?,
        LatLng::new(coords[1][1], coords[1][0]).ok()?,
        LatLng::new(coords[2][1], coords[2][0]).ok()?,
        LatLng::new(coords[3][1], coords[3][0]).ok()?,
    ])
}

pub(crate) struct AerialVideo {
    playback: Playback,
    footprint: &'static str,
    opacity: f64,
    show_outline: bool,
    under_labels: bool,
}

impl Default for AerialVideo {
    fn default() -> Self {
        Self {
            playback: Playback::new(CLIP_DURATION_S),
            footprint: "anchored",
            opacity: 0.95,
            show_outline: true,
            under_labels: true,
        }
    }
}

impl AerialVideo {
    fn current_coords(&self) -> [[f64; 2]; 4] {
        footprint_coords(self.footprint, self.playback.position)
    }

    pub(crate) fn video_source_json(&self) -> String {
        json!({
            "type": "video",
            "urls": [DRONE_MP4_URL, DRONE_WEBM_URL],
            "coordinates": self.current_coords(),
        })
        .to_string()
    }

    pub(crate) fn video_layer_json(&self) -> String {
        json!({
            "id": VIDEO_LAYER,
            "type": "raster",
            "source": VIDEO_SOURCE,
            "paint": {
                "raster-opacity": self.opacity,
                "raster-fade-duration": 0,
            },
        })
        .to_string()
    }

    fn outline_geojson(coords: [[f64; 2]; 4]) -> serde_json::Value {
        let [tl, tr, br, bl] = coords;
        json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [tl, tr, br, bl, tl],
                },
                "properties": {},
            }],
        })
    }

    pub(crate) fn outline_source_json(&self) -> String {
        json!({
            "type": "geojson",
            "synchronousUpdate": true,
            "data": Self::outline_geojson(self.current_coords()),
        })
        .to_string()
    }

    pub(crate) fn outline_layer_json(&self) -> String {
        json!({
            "id": OUTLINE_LAYER,
            "type": "line",
            "source": OUTLINE_SOURCE,
            "layout": {
                "visibility": if self.show_outline { "visible" } else { "none" },
            },
            "paint": {
                "line-color": "#ffffff",
                "line-width": 2.0,
                "line-opacity": 0.9,
                "line-dasharray": [3, 2],
            },
        })
        .to_string()
    }

    fn clear_all(cx: &mut Scene<'_>) {
        cx.remove_layer(OUTLINE_LAYER);
        cx.remove_layer(VIDEO_LAYER);
        cx.remove_source(OUTLINE_SOURCE);
        cx.remove_source(VIDEO_SOURCE);
    }

    fn add_layers(&self, cx: &mut Scene<'_>) {
        let video_layer = self.video_layer_json();
        let outline_layer = self.outline_layer_json();
        if self.under_labels {
            cx.add_layer_json_before_labels(&video_layer, LABEL_INSERT_BEFORE);
            cx.add_layer_json_before_labels(&outline_layer, LABEL_INSERT_BEFORE);
        } else {
            cx.add_layer_json(&video_layer, None);
            cx.add_layer_json(&outline_layer, None);
        }
    }

    fn attach(&mut self, cx: &mut Scene<'_>) {
        Self::clear_all(cx);
        cx.add_source_json(VIDEO_SOURCE, &self.video_source_json());
        cx.add_source_json(OUTLINE_SOURCE, &self.outline_source_json());
        self.add_layers(cx);
        self.playback.attach(cx, [VIDEO_SOURCE]);
    }

    fn apply_coordinates(coords: [[f64; 2]; 4], cx: &mut Scene<'_>) {
        if let Some(lat_lngs) = to_lat_lngs(coords) {
            let [tl, tr, br, bl] = coords;
            let outline = GeoJson::from_geometry(Geometry::LineString(LineString::from(vec![
                geo_types::Coord { x: tl[0], y: tl[1] },
                geo_types::Coord { x: tr[0], y: tr[1] },
                geo_types::Coord { x: br[0], y: br[1] },
                geo_types::Coord { x: bl[0], y: bl[1] },
                geo_types::Coord { x: tl[0], y: tl[1] },
            ])));
            let outline_data = geojson_source::create_geojson_data(outline, &GeoJSONOptions::default_options()).ok();
            cx.edit_style(|style| {
                style.apply(VideoSourceType::set_coordinates(VIDEO_SOURCE, lat_lngs))?;
                if let Some(data) = outline_data {
                    let _ = style.apply(geojson_source::set_data(OUTLINE_SOURCE, Some(data)));
                }
                Ok(())
            });
        }
    }
}

impl Demo for AerialVideo {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "aerial-video",
            title: "Aerial video",
            icon: "video",
            description: "Georeferenced drone footage draped over 3D coastal terrain.",
            base: Base::Catalog(BASE_STYLE),
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        let mode = self.footprint;
        self.playback.ui(ui, [VIDEO_SOURCE], |time, cx| {
            if mode == "sweep" {
                Self::apply_coordinates(footprint_coords(mode, time), cx);
            }
        });
        if let Some(cx) = ui.choice(
            "footprint",
            "Footprint",
            &mut self.footprint,
            [("anchored", "Anchored"), ("oblique", "Oblique"), ("sweep", "Moving")],
        ) {
            Self::apply_coordinates(self.current_coords(), cx);
        }
        if let Some((opacity, cx)) = ui.slider_display(
            "opacity",
            "Opacity",
            self.opacity,
            0.2..=1.0,
            0.05,
            format!("{}%", (self.opacity * 100.0).round() as i32),
        ) {
            self.opacity = opacity;
            cx.set_layer_property(VIDEO_LAYER, "raster-opacity", &json!(self.opacity).to_string());
        }
        if let Some(cx) = ui.switch("outline", "Show corner frame", &mut self.show_outline) {
            let visibility = if self.show_outline { "\"visible\"" } else { "\"none\"" };
            cx.set_layer_property(OUTLINE_LAYER, "visibility", visibility);
        }
        if let Some(cx) = ui.switch("under-labels", "Under labels", &mut self.under_labels) {
            cx.remove_layer(OUTLINE_LAYER);
            cx.remove_layer(VIDEO_LAYER);
            self.add_layers(cx);
        }
        ui.stat("info", "Pacifica, California · MP4 + WebM draped on 3D terrain");
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        cx.ease_to(37.5629, -122.5145, 16.2, 58.0, 35.0);
    }

    fn setup(&mut self, cx: &mut Scene<'_>) {
        self.attach(cx);
    }

    fn needs_tick(&self) -> bool {
        self.playback.playing
    }

    fn tick(&mut self, _dt_ms: f64, cx: &mut Scene<'_>) -> bool {
        let previous = self.playback.position;
        let ui_changed = self.playback.advance(cx, VIDEO_SOURCE);
        if previous != self.playback.position && self.footprint == "sweep" {
            Self::apply_coordinates(self.current_coords(), cx);
        }
        ui_changed
    }

    fn close(&mut self, cx: &mut Scene<'_>) {
        Self::clear_all(cx);
    }
}
