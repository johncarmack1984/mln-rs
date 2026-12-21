//! Showcase: "Roof gallery" (`fill-extrusion` roofs + `mln-rs-projections`:
//! the style spec's roof shapes on a `200 × 100 m` `org.maplibre.mlnrs.plugin.planar`
//! table).
//!
//! Displays the eleven `fill-extrusion-roof-shape` values, on L-shaped,
//! T-shaped, courtyard-holed, circular and square-base footprints too, with
//! live roof-height scaling, sun azimuth, opacity, ambient occlusion, camera
//! presets, and roof-aware tap inspection.

use core::f64::consts::TAU;

use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_plugin::{CrsPoint, LatLng as PluginLatLng, ProjectionPlugin as _};
use mln_projections::{PLANAR_NAME, PlanarPlugin};
use mln_style::geo::LatLng;

use crate::lab::{
    Control, ControlValue, HostState, LabEffect, MapPopup, Probe, ProbeCx, ProbeMeta, QueryHit, SegmentOption, TapEvent,
};
use crate::{PLANAR_HEIGHT_METERS, PLANAR_WIDTH_METERS};

const BUILDINGS_LAYER: &str = "gallery-buildings";

/// The deepest zoom with tiles of the pavilions. Its tiles are 12.5 m wide,
/// and a tile holds a polygon whole that is under two tiles across: every
/// pavilion, the widest being 20 m. A deeper tile would hold only a part of
/// a pavilion, and the roof over a part isn't the roof over the whole.
const BUILDINGS_MAX_ZOOM: u8 = 4;

/// Ambient occlusion's wall and ground intensity while the switch is on.
const AMBIENT_OCCLUSION_INTENSITY: f64 = 0.3;

#[derive(Clone, Copy)]
enum FootprintKind {
    Rect { w: f64, d: f64 },
    LShape { w: f64, d: f64, arm_w: f64, arm_d: f64 },
    TShape { w: f64, d: f64, stem_w: f64, bar_d: f64 },
    Courtyard { w: f64, d: f64, hole_w: f64, hole_d: f64 },
    Circle { radius: f64, sides: usize },
}

#[derive(Clone, Copy)]
struct Pavilion {
    name: &'static str,
    label: &'static str,
    shape: &'static str,
    footprint_note: &'static str,
    cx: f64,
    cy: f64,
    footprint: FootprintKind,
    wall_height: f64,
    roof_height: f64,
    wall_color: &'static str,
    roof_color: &'static str,
}

const PAVILIONS: &[Pavilion] = &[
    // Row 1 (North, y = 79): classic pitched & multi-slope roofs
    Pavilion {
        name: "Gabled Hall",
        label: "Gabled",
        shape: "gabled",
        footprint_note: "17 × 11 m",
        cx: 26.0,
        cy: 79.0,
        footprint: FootprintKind::Rect { w: 17.0, d: 11.0 },
        wall_height: 7.0,
        roof_height: 5.5,
        wall_color: "#e8e1d3",
        roof_color: "#b85a3a",
    },
    Pavilion {
        name: "Hipped Wing",
        label: "Hipped (L-plan)",
        shape: "hipped",
        footprint_note: "17 × 14 m L-plan",
        cx: 63.0,
        cy: 79.0,
        footprint: FootprintKind::LShape { w: 17.0, d: 14.0, arm_w: 8.5, arm_d: 7.5 },
        wall_height: 7.0,
        roof_height: 5.0,
        wall_color: "#ebe5d8",
        roof_color: "#52697d",
    },
    Pavilion {
        name: "Half-Hipped House",
        label: "Half-hipped",
        shape: "half_hipped",
        footprint_note: "17 × 11 m",
        cx: 100.0,
        cy: 79.0,
        footprint: FootprintKind::Rect { w: 17.0, d: 11.0 },
        wall_height: 7.0,
        roof_height: 5.5,
        wall_color: "#e6d8be",
        roof_color: "#a84f37",
    },
    Pavilion {
        name: "Gambrel Barn",
        label: "Gambrel",
        shape: "gambrel",
        footprint_note: "17 × 12 m",
        cx: 137.0,
        cy: 79.0,
        footprint: FootprintKind::Rect { w: 17.0, d: 12.0 },
        wall_height: 7.0,
        roof_height: 6.5,
        wall_color: "#ded6c8",
        roof_color: "#9d3b32",
    },
    Pavilion {
        name: "Saltbox Cottage",
        label: "Saltbox",
        shape: "saltbox",
        footprint_note: "16 × 12 m",
        cx: 174.0,
        cy: 79.0,
        footprint: FootprintKind::Rect { w: 16.0, d: 12.0 },
        wall_height: 6.5,
        roof_height: 6.0,
        wall_color: "#e9e4d9",
        roof_color: "#8b5a3c",
    },
    // Row 2 (Middle, y = 50): courtyard mansard, vaulted, tilted & flat roofs
    Pavilion {
        name: "Courtyard Mansard",
        label: "Mansard",
        shape: "mansard",
        footprint_note: "20 × 14 m courtyard",
        cx: 26.0,
        cy: 50.0,
        footprint: FootprintKind::Courtyard { w: 20.0, d: 14.0, hole_w: 8.0, hole_d: 5.5 },
        wall_height: 8.0,
        roof_height: 5.0,
        wall_color: "#e6dfd2",
        roof_color: "#4a5a6a",
    },
    Pavilion {
        name: "Skillion Studio",
        label: "Skillion",
        shape: "skillion",
        footprint_note: "17 × 11 m",
        cx: 63.0,
        cy: 50.0,
        footprint: FootprintKind::Rect { w: 17.0, d: 11.0 },
        wall_height: 6.5,
        roof_height: 6.0,
        wall_color: "#dcd9d2",
        roof_color: "#475569",
    },
    Pavilion {
        name: "Barrel Vault",
        label: "Round",
        shape: "round",
        footprint_note: "19 × 11 m",
        cx: 100.0,
        cy: 50.0,
        footprint: FootprintKind::Rect { w: 19.0, d: 11.0 },
        wall_height: 7.0,
        roof_height: 6.0,
        wall_color: "#e8e0d0",
        roof_color: "#467d70",
    },
    Pavilion {
        name: "Pyramid Pavilion",
        label: "Pyramidal",
        shape: "pyramidal",
        footprint_note: "13 × 13 m",
        cx: 137.0,
        cy: 50.0,
        footprint: FootprintKind::Rect { w: 13.0, d: 13.0 },
        wall_height: 7.0,
        roof_height: 7.5,
        wall_color: "#e3d5bd",
        roof_color: "#c27d38",
    },
    Pavilion {
        name: "Modernist Terrace",
        label: "Flat (T-plan)",
        shape: "flat",
        footprint_note: "17 × 13 m T-plan",
        cx: 174.0,
        cy: 50.0,
        footprint: FootprintKind::TShape { w: 17.0, d: 13.0, stem_w: 7.5, bar_d: 6.0 },
        wall_height: 9.5,
        roof_height: 0.0,
        wall_color: "#e2e0da",
        roof_color: "#8f98a3",
    },
    // Row 3 (South, y = 21): domes, spires & complex footprints
    Pavilion {
        name: "Rotunda Dome",
        label: "Dome",
        shape: "dome",
        footprint_note: "14 m diameter",
        cx: 26.0,
        cy: 21.0,
        footprint: FootprintKind::Circle { radius: 7.0, sides: 24 },
        wall_height: 7.5,
        roof_height: 7.5,
        wall_color: "#ece8e0",
        roof_color: "#3e7c71",
    },
    Pavilion {
        name: "Gabled Wing",
        label: "Gabled (L-plan)",
        shape: "gabled",
        footprint_note: "15 × 13 m L-plan",
        cx: 63.0,
        cy: 21.0,
        footprint: FootprintKind::LShape { w: 15.0, d: 13.0, arm_w: 7.0, arm_d: 6.5 },
        wall_height: 7.0,
        roof_height: 4.5,
        wall_color: "#ede6d8",
        roof_color: "#c89332",
    },
    Pavilion {
        name: "Conical Tower",
        label: "Pyramidal (round)",
        shape: "pyramidal",
        footprint_note: "11 m diameter",
        cx: 100.0,
        cy: 21.0,
        footprint: FootprintKind::Circle { radius: 5.5, sides: 24 },
        wall_height: 8.0,
        roof_height: 10.0,
        wall_color: "#ddd6ca",
        roof_color: "#3b4d61",
    },
    Pavilion {
        name: "T-Plan Villa",
        label: "Hipped (T-plan)",
        shape: "hipped",
        footprint_note: "19 × 14 m T-plan",
        cx: 137.0,
        cy: 21.0,
        footprint: FootprintKind::TShape { w: 19.0, d: 14.0, stem_w: 8.0, bar_d: 7.0 },
        wall_height: 7.0,
        roof_height: 5.5,
        wall_color: "#eadcd0",
        roof_color: "#b4533c",
    },
    Pavilion {
        name: "Square-Base Dome",
        label: "Dome (square)",
        shape: "dome",
        footprint_note: "13 × 13 m",
        cx: 174.0,
        cy: 21.0,
        footprint: FootprintKind::Rect { w: 13.0, d: 13.0 },
        wall_height: 7.5,
        roof_height: 6.5,
        wall_color: "#e4d8c5",
        roof_color: "#7c5c43",
    },
];

const CAMERA_PRESETS: [(&str, &str); 3] = [("iso", "Isometric"), ("low", "Low angle"), ("top", "Top down")];

pub(crate) struct RoofGalleryProbe {
    roof_scale: f64,
    sun_azimuth: f64,
    sun_polar: f64,
    shadow_intensity: f64,
    opacity: f64,
    ambient_occlusion: bool,
    view: String,
    planar: PlanarPlugin,
}

impl Default for RoofGalleryProbe {
    fn default() -> Self {
        Self {
            roof_scale: 1.0,
            sun_azimuth: 215.0,
            sun_polar: 52.0,
            shadow_intensity: 0.75,
            opacity: 1.0,
            ambient_occlusion: true,
            view: "iso".to_owned(),
            planar: PlanarPlugin::new(PLANAR_WIDTH_METERS, PLANAR_HEIGHT_METERS),
        }
    }
}

impl RoofGalleryProbe {
    fn meter_to_lnglat(&self, x: f64, y: f64) -> [f64; 2] {
        let ll = self.planar.inverse(CrsPoint { x, y }).unwrap_or(PluginLatLng { latitude: 0.0, longitude: 0.0 });
        [ll.longitude, ll.latitude]
    }

    fn ring_lnglat(&self, pts: &[(f64, f64)]) -> Vec<[f64; 2]> {
        let mut ring: Vec<[f64; 2]> = pts.iter().map(|&(x, y)| self.meter_to_lnglat(x, y)).collect();
        if let Some(&first) = ring.first() {
            ring.push(first);
        }
        ring
    }

    fn pavilion_rings(&self, p: &Pavilion) -> (Vec<Vec<[f64; 2]>>, f64) {
        let (cx, cy) = (p.cx, p.cy);
        match p.footprint {
            FootprintKind::Rect { w, d } => {
                let (hw, hd) = (w * 0.5, d * 0.5);
                let outer =
                    self.ring_lnglat(&[(cx - hw, cy - hd), (cx + hw, cy - hd), (cx + hw, cy + hd), (cx - hw, cy + hd)]);
                (vec![outer], cy - hd)
            }
            FootprintKind::LShape { w, d, arm_w, arm_d } => {
                let (x0, x1) = (cx - w * 0.5, cx + w * 0.5);
                let (y0, y1) = (cy - d * 0.5, cy + d * 0.5);
                let outer = self.ring_lnglat(&[
                    (x0, y0),
                    (x1, y0),
                    (x1, y0 + arm_d),
                    (x0 + arm_w, y0 + arm_d),
                    (x0 + arm_w, y1),
                    (x0, y1),
                ]);
                (vec![outer], y0)
            }
            FootprintKind::TShape { w, d, stem_w, bar_d } => {
                let (x0, x1) = (cx - w * 0.5, cx + w * 0.5);
                let (y0, y1) = (cy - d * 0.5, cy + d * 0.5);
                let (sx0, sx1) = (cx - stem_w * 0.5, cx + stem_w * 0.5);
                let y_bar = y1 - bar_d;
                let outer = self.ring_lnglat(&[
                    (sx0, y0),
                    (sx1, y0),
                    (sx1, y_bar),
                    (x1, y_bar),
                    (x1, y1),
                    (x0, y1),
                    (x0, y_bar),
                    (sx0, y_bar),
                ]);
                (vec![outer], y0)
            }
            FootprintKind::Courtyard { w, d, hole_w, hole_d } => {
                let (hw, hd) = (w * 0.5, d * 0.5);
                let (ihw, ihd) = (hole_w * 0.5, hole_d * 0.5);
                let outer =
                    self.ring_lnglat(&[(cx - hw, cy - hd), (cx + hw, cy - hd), (cx + hw, cy + hd), (cx - hw, cy + hd)]);
                let hole = self.ring_lnglat(&[
                    (cx - ihw, cy - ihd),
                    (cx - ihw, cy + ihd),
                    (cx + ihw, cy + ihd),
                    (cx + ihw, cy - ihd),
                ]);
                (vec![outer, hole], cy - hd)
            }
            FootprintKind::Circle { radius, sides } => {
                let pts: Vec<(f64, f64)> = (0..sides)
                    .map(|i| {
                        let a = TAU * (i as f64) / (sides as f64);
                        (cx + radius * a.cos(), cy + radius * a.sin())
                    })
                    .collect();
                (vec![self.ring_lnglat(&pts)], cy - radius)
            }
        }
    }

    fn roof_height_expr(&self) -> serde_json::Value {
        serde_json::json!(["*", ["get", "roof_height"], self.roof_scale])
    }

    fn total_height_expr(&self) -> serde_json::Value {
        serde_json::json!(["+", ["get", "wall_height"], ["*", ["get", "roof_height"], self.roof_scale]])
    }

    fn ambient_occlusion_intensity(&self) -> f64 {
        if self.ambient_occlusion { AMBIENT_OCCLUSION_INTENSITY } else { 0.0 }
    }

    fn light_json(&self) -> serde_json::Value {
        serde_json::json!({
            "anchor": "map",
            "color": "#fff8ee",
            "intensity": 0.48,
            "position": [1.5, self.sun_azimuth, self.sun_polar],
            "shadow-intensity": self.shadow_intensity
        })
    }

    pub(crate) fn build_style_json(&self) -> String {
        let mut building_features = Vec::with_capacity(PAVILIONS.len());
        let mut label_features = Vec::with_capacity(PAVILIONS.len());

        for p in PAVILIONS {
            let (rings, min_y) = self.pavilion_rings(p);
            building_features.push(serde_json::json!({
                "type": "Feature",
                "geometry": { "type": "Polygon", "coordinates": rings },
                "properties": {
                    "name": p.name,
                    "shape": p.shape,
                    "footprint": p.footprint_note,
                    "wall_height": p.wall_height,
                    "roof_height": p.roof_height,
                    "wall_color": p.wall_color,
                    "roof_color": p.roof_color,
                }
            }));
            label_features.push(serde_json::json!({
                "type": "Feature",
                "geometry": { "type": "Point", "coordinates": self.meter_to_lnglat(p.cx, min_y - 2.6) },
                "properties": { "label": p.label }
            }));
        }

        let mut minor_grid = Vec::new();
        let mut major_grid = Vec::new();
        for x in (0..=200).step_by(10) {
            let feat = serde_json::json!({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [self.meter_to_lnglat(f64::from(x), 0.0), self.meter_to_lnglat(f64::from(x), 100.0)]
                },
                "properties": {}
            });
            if x % 20 == 0 {
                major_grid.push(feat);
            } else {
                minor_grid.push(feat);
            }
        }
        for y in (0..=100).step_by(10) {
            let feat = serde_json::json!({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [self.meter_to_lnglat(0.0, f64::from(y)), self.meter_to_lnglat(200.0, f64::from(y))]
                },
                "properties": {}
            });
            if y % 20 == 0 {
                major_grid.push(feat);
            } else {
                minor_grid.push(feat);
            }
        }

        let plinth = self.ring_lnglat(&[(6.0, 6.0), (194.0, 6.0), (194.0, 94.0), (6.0, 94.0)]);

        serde_json::json!({
            "version": 8,
            "name": "Roof gallery · 200 × 100 m",
            "glyphs": "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
            "projection": { "type": PLANAR_NAME },
            "light": self.light_json(),
            "sources": {
                "plinth": {
                    "type": "geojson",
                    "data": {
                        "type": "Feature",
                        "geometry": { "type": "Polygon", "coordinates": [plinth] },
                        "properties": {}
                    }
                },
                "grid-minor": { "type": "geojson", "data": { "type": "FeatureCollection", "features": minor_grid } },
                "grid-major": { "type": "geojson", "data": { "type": "FeatureCollection", "features": major_grid } },
                "buildings": {
                    "type": "geojson",
                    "maxzoom": BUILDINGS_MAX_ZOOM,
                    "data": { "type": "FeatureCollection", "features": building_features }
                },
                "labels": { "type": "geojson", "data": { "type": "FeatureCollection", "features": label_features } }
            },
            "layers": [
                { "id": "bg", "type": "background", "paint": { "background-color": "#f4f1ea" } },
                { "id": "plinth-fill", "type": "fill", "source": "plinth", "paint": { "fill-color": "#ece7dc" } },
                { "id": "grid-minor", "type": "line", "source": "grid-minor", "paint": { "line-color": "#e3ddd0", "line-width": 0.75 } },
                { "id": "grid-major", "type": "line", "source": "grid-major", "paint": { "line-color": "#d5ccb9", "line-width": 1.1 } },
                { "id": "plinth-border", "type": "line", "source": "plinth", "paint": { "line-color": "#b4a894", "line-width": 2.0 } },
                {
                    "id": "pavilion-labels",
                    "type": "symbol",
                    "source": "labels",
                    "layout": {
                        "text-field": ["get", "label"],
                        "text-font": ["Noto Sans Regular"],
                        "text-size": 10.5,
                        "text-pitch-alignment": "map",
                        "text-rotation-alignment": "map",
                        "text-allow-overlap": true
                    },
                    "paint": {
                        "text-color": "#443c32",
                        "text-halo-color": "#ece7dc",
                        "text-halo-width": 1.3
                    }
                },
                {
                    "id": BUILDINGS_LAYER,
                    "type": "fill-extrusion",
                    "source": "buildings",
                    "layout": {
                        "fill-extrusion-roof-shape": ["get", "shape"]
                    },
                    "paint": {
                        "fill-extrusion-height": self.total_height_expr(),
                        "fill-extrusion-roof-height": self.roof_height_expr(),
                        "fill-extrusion-color": ["get", "wall_color"],
                        "fill-extrusion-roof-color": ["get", "roof_color"],
                        "fill-extrusion-opacity": self.opacity,
                        "fill-extrusion-ambient-occlusion-wall-intensity": self.ambient_occlusion_intensity(),
                        "fill-extrusion-ambient-occlusion-wall-radius": 4.0,
                        "fill-extrusion-ambient-occlusion-ground-intensity": self.ambient_occlusion_intensity(),
                        "fill-extrusion-ambient-occlusion-ground-radius": 2.5
                    }
                }
            ]
        })
        .to_string()
    }

    fn apply_camera(&self, cx: &mut ProbeCx<'_>, mode: CameraUpdateMode) {
        let (cx_m, cy_m, zoom, bearing, pitch) = match self.view.as_str() {
            "low" => (PLANAR_WIDTH_METERS * 0.38, PLANAR_HEIGHT_METERS * 0.44, 0.92, -16.0, 65.0),
            "top" => (PLANAR_WIDTH_METERS * 0.30, PLANAR_HEIGHT_METERS * 0.50, 0.78, 0.0, 0.0),
            _ => (PLANAR_WIDTH_METERS * 0.34, PLANAR_HEIGHT_METERS * 0.50, 0.72, -15.0, 48.0),
        };
        let center = self.meter_to_lnglat(cx_m, cy_m);
        if let Ok(lat_lng) = LatLng::new(center[1], center[0]) {
            cx.camera(CameraUpdate {
                mode,
                camera: CameraOptions {
                    center: Some(lat_lng),
                    zoom: Some(zoom),
                    bearing: Some(bearing),
                    pitch: Some(pitch),
                    ..Default::default()
                },
                ..Default::default()
            });
        }
    }
}

impl Probe for RoofGalleryProbe {
    fn meta(&self) -> ProbeMeta {
        ProbeMeta {
            id: "roof-gallery",
            title: "Roof gallery",
            icon: "building-2",
            description: "The style spec's roof shapes on a 200 × 100 m flat meter grid.",
            needs_tap: true,
            owns_style: true,
        }
    }

    fn controls(&self, _host: &HostState) -> Vec<Control> {
        let scale_display =
            if self.roof_scale <= 0.01 { "Flat".to_owned() } else { format!("{:.1}×", self.roof_scale) };
        let shadow_display = if self.shadow_intensity <= 0.005 {
            "Off".to_owned()
        } else {
            format!("{}%", (self.shadow_intensity * 100.0).round() as i32)
        };
        let opacity_display = format!("{}%", (self.opacity * 100.0).round() as i32);
        vec![
            Control::segmented_compact(
                "view",
                "Camera",
                &self.view,
                CAMERA_PRESETS.iter().map(|(v, l)| SegmentOption::new(*v, *l)).collect(),
            ),
            Control::slider_display("roof_scale", "Roof height", self.roof_scale, 0.0, 2.0, 0.1, scale_display),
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
            Control::slider_display("opacity", "Opacity", self.opacity, 0.3, 1.0, 0.05, opacity_display),
            Control::switch("ambient_occlusion", "Ambient occlusion", self.ambient_occlusion),
            Control::stat("hint", "200 × 100 m grid · Drag to orbit · Tap any roof to inspect"),
        ]
    }

    fn activate(&mut self, cx: &mut ProbeCx<'_>) {
        cx.emit(LabEffect::SetProjection(None));
        cx.emit(LabEffect::LoadStyleJson { json: self.build_style_json(), dark: false });
        self.apply_camera(cx, CameraUpdateMode::Jump);
    }

    fn on_control(&mut self, id: &str, value: ControlValue, cx: &mut ProbeCx<'_>) {
        match (id, value) {
            ("view", ControlValue::String(v)) => {
                self.view = v;
                self.apply_camera(cx, CameraUpdateMode::Ease);
            }
            ("roof_scale", ControlValue::Number(v)) => {
                self.roof_scale = v.clamp(0.0, 2.0);
                cx.set_layer_property(
                    BUILDINGS_LAYER,
                    "fill-extrusion-roof-height",
                    &self.roof_height_expr().to_string(),
                );
                cx.set_layer_property(BUILDINGS_LAYER, "fill-extrusion-height", &self.total_height_expr().to_string());
            }
            ("shadow_intensity", ControlValue::Number(v)) => {
                self.shadow_intensity = v.clamp(0.0, 1.0);
                cx.set_root_property("light", &self.light_json().to_string());
            }
            ("sun_azimuth", ControlValue::Number(v)) => {
                self.sun_azimuth = v.rem_euclid(360.0);
                cx.set_root_property("light", &self.light_json().to_string());
            }
            ("sun_polar", ControlValue::Number(v)) => {
                self.sun_polar = v.clamp(10.0, 80.0);
                cx.set_root_property("light", &self.light_json().to_string());
            }
            ("opacity", ControlValue::Number(v)) => {
                self.opacity = v.clamp(0.3, 1.0);
                cx.set_layer_property(BUILDINGS_LAYER, "fill-extrusion-opacity", &format!("{:.2}", self.opacity));
            }
            ("ambient_occlusion", ControlValue::Bool(on)) => {
                self.ambient_occlusion = on;
                let intensity = self.ambient_occlusion_intensity().to_string();
                cx.set_layer_property(BUILDINGS_LAYER, "fill-extrusion-ambient-occlusion-wall-intensity", &intensity);
                cx.set_layer_property(BUILDINGS_LAYER, "fill-extrusion-ambient-occlusion-ground-intensity", &intensity);
            }
            _ => {}
        }
    }

    fn on_tap(&mut self, tap: TapEvent, cx: &mut ProbeCx<'_>) {
        cx.emit(LabEffect::QueryRenderedFeatures {
            screen: tap.screen,
            layers: Some(vec![BUILDINGS_LAYER.to_owned()]),
        });
    }

    fn on_query_result(&mut self, tap: TapEvent, hits: &[QueryHit], cx: &mut ProbeCx<'_>) {
        let Some(hit) = hits.iter().find(|h| h.layer == BUILDINGS_LAYER) else {
            cx.set_popup(None);
            return;
        };
        let title = hit.prop("name").unwrap_or("Pavilion").to_owned();
        let shape = hit.prop("shape").unwrap_or("flat");
        let footprint = hit.prop("footprint").unwrap_or("—").to_owned();
        let wall_h: f64 = hit.prop("wall_height").and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let base_roof_h: f64 = hit.prop("roof_height").and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let roof_h = base_roof_h * self.roof_scale;
        let total_h = wall_h + roof_h;

        let mut rows = vec![
            ("Footprint".to_owned(), footprint),
            ("Total height".to_owned(), format!("{total_h:.1} m")),
            ("Roof height".to_owned(), format!("{roof_h:.1} m")),
        ];
        if let Some(pos) = tap.lng_lat
            && let Some(pt) = self.planar.forward(PluginLatLng { latitude: pos.latitude(), longitude: pos.longitude() })
        {
            rows.push(("Planar pos".to_owned(), format!("x = {:.1} m, y = {:.1} m", pt.x, pt.y)));
        }
        cx.set_popup(Some(MapPopup {
            screen_x: tap.screen.x,
            screen_y: tap.screen.y,
            title,
            subtitle: format!("{shape} roof"),
            rows,
        }));
    }

    fn deactivate(&mut self, cx: &mut ProbeCx<'_>) {
        // Return to Amsterdam so closing the non-geographic planar showcase
        // doesn't leave the map stranded at (0°, 0°) in the Atlantic.
        if let Ok(center) = LatLng::new(52.37, 4.89) {
            cx.camera(CameraUpdate {
                mode: CameraUpdateMode::Jump,
                camera: CameraOptions {
                    center: Some(center),
                    zoom: Some(13.0),
                    bearing: Some(0.0),
                    pitch: Some(0.0),
                    ..Default::default()
                },
                ..Default::default()
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::PAVILIONS;

    #[test]
    fn the_gallery_shows_every_roof_shape_of_the_style_spec() {
        let present: BTreeSet<&str> = PAVILIONS.iter().map(|p| p.shape).collect();
        let expected = BTreeSet::from([
            "flat",
            "skillion",
            "gabled",
            "hipped",
            "half_hipped",
            "pyramidal",
            "mansard",
            "gambrel",
            "saltbox",
            "round",
            "dome",
        ]);
        assert_eq!(present, expected);
    }
}
