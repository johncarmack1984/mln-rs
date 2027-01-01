//! Showcase: "Roof gallery" (`fill-extrusion` roofs + `mln-rs-projections`:
//! all 17 `fill-extrusion-roof-shape` values organized by architectural family
//! on a `200 × 140 m` `org.maplibre.mlnrs.plugin.planar` table).
//!
//! Switches every pavilion live across Standard, L-plan, T-plan, and Courtyard
//! footprints, exercises `fill-extrusion-roof-orientation`,
//! `fill-extrusion-roof-direction`, and omitted-height default pitch vs custom
//! `fill-extrusion-roof-height`, and supports roof-aware tap inspection.

use core::f64::consts::{PI, TAU};

use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_plugin::{CrsPoint, LatLng as PluginLatLng, ProjectionPlugin as _};
use mln_projections::{PLANAR_NAME, PlanarPlugin};
use mln_style::geo::LatLng;
use mln_wire::json;
use mln_wire::json::{Object, Value};

use crate::app::{Base, Demo, DemoInfo, HostRequest, MapPopup, QueryHit, Scene, TapEvent, Ui};
use crate::{PLANAR_HEIGHT_METERS, PLANAR_WIDTH_METERS};

const BUILDINGS_LAYER: &str = "gallery-buildings";
const ROOF_ORIENTATION_PROP: &str = "org.maplibre.mlnrs:fill-extrusion-roof-orientation";

/// The deepest zoom with tiles of the pavilions. Its tiles are 12.5 m wide
/// (`max(200, 140) / 16`), and a tile holds a polygon whole that is under two
/// tiles across: every pavilion, the widest being 16 m. A deeper tile would
/// hold only a part of a pavilion, and the roof over a part isn't the roof
/// over the whole.
const BUILDINGS_MAX_ZOOM: u8 = 4;

/// Wall height (in meters) used when an explicit custom roof height is active,
/// and for the flat reference pavilion.
const BASE_WALL_HEIGHT: f64 = 7.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FootprintSet {
    Standard,
    LPlan,
    TPlan,
    Courtyard,
}

impl FootprintSet {
    const ALL: [Self; 4] = [Self::Standard, Self::LPlan, Self::TPlan, Self::Courtyard];

    const fn key(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::LPlan => "l_plan",
            Self::TPlan => "t_plan",
            Self::Courtyard => "courtyard",
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::LPlan => "L-plan",
            Self::TPlan => "T-plan",
            Self::Courtyard => "Courtyard",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OrientationMode {
    Along,
    Across,
    Bearing,
}

#[derive(Clone, Copy)]
enum Family {
    Pitched,
    Hipped,
    MansardSaltbox,
    Radial,
}

impl Family {
    const fn row_y(self) -> f64 {
        match self {
            Self::Pitched => 117.0,
            Self::Hipped => 86.0,
            Self::MansardSaltbox => 55.0,
            Self::Radial => 24.0,
        }
    }

    const fn title(self) -> &'static str {
        match self {
            Self::Pitched => "PITCHED & VAULTED",
            Self::Hipped => "HIPPED",
            Self::MansardSaltbox => "MANSARD & SALTBOX",
            Self::Radial => "RADIAL & DOMED",
        }
    }

    const fn roof_color(self) -> &'static str {
        match self {
            Self::Pitched => "#b85a3a",
            Self::Hipped => "#4f6d84",
            Self::MansardSaltbox => "#8a5a3c",
            Self::Radial => "#3e7c71",
        }
    }

    const ALL: [Self; 4] = [Self::Pitched, Self::Hipped, Self::MansardSaltbox, Self::Radial];
}

#[derive(Clone, Copy)]
struct Specimen {
    label: &'static str,
    shape: &'static str,
    family: Family,
    cx: f64,
    /// Total building height in meters used in default-pitch mode so every
    /// roof clears its walls at its spec pitch without clamping.
    default_total_height: f64,
    /// Optional roof color override (used for `flat`).
    roof_color_override: Option<&'static str>,
}

impl Specimen {
    const fn cy(self) -> f64 {
        self.family.row_y()
    }

    const fn roof_color(self) -> &'static str {
        match self.roof_color_override {
            Some(color) => color,
            None => self.family.roof_color(),
        }
    }

    fn needs_side_bearing(self) -> bool {
        matches!(self.shape, "side_hipped" | "side_half_hipped")
    }
}

const WALL_COLOR: &str = "#e9e3d7";

const SPECIMENS: &[Specimen] = &[
    // Row 1 (North): Pitched & vaulted
    Specimen {
        label: "Flat",
        shape: "flat",
        family: Family::Pitched,
        cx: 46.0,
        default_total_height: BASE_WALL_HEIGHT,
        roof_color_override: Some("#8f98a3"),
    },
    Specimen {
        label: "Skillion",
        shape: "skillion",
        family: Family::Pitched,
        cx: 79.5,
        default_total_height: 10.0,
        roof_color_override: None,
    },
    Specimen {
        label: "Gabled",
        shape: "gabled",
        family: Family::Pitched,
        cx: 113.0,
        default_total_height: 10.0,
        roof_color_override: None,
    },
    Specimen {
        label: "Gambrel",
        shape: "gambrel",
        family: Family::Pitched,
        cx: 146.5,
        default_total_height: 12.0,
        roof_color_override: None,
    },
    Specimen {
        label: "Round",
        shape: "round",
        family: Family::Pitched,
        cx: 180.0,
        default_total_height: 10.0,
        roof_color_override: None,
    },
    // Row 2: Hipped
    Specimen {
        label: "Hipped",
        shape: "hipped",
        family: Family::Hipped,
        cx: 52.0,
        default_total_height: 10.0,
        roof_color_override: None,
    },
    Specimen {
        label: "Half-hipped",
        shape: "half_hipped",
        family: Family::Hipped,
        cx: 93.0,
        default_total_height: 10.0,
        roof_color_override: None,
    },
    Specimen {
        label: "Side-hipped",
        shape: "side_hipped",
        family: Family::Hipped,
        cx: 134.0,
        default_total_height: 10.0,
        roof_color_override: None,
    },
    Specimen {
        label: "Side half-hipped",
        shape: "side_half_hipped",
        family: Family::Hipped,
        cx: 175.0,
        default_total_height: 10.0,
        roof_color_override: None,
    },
    // Row 3: Mansard & saltbox
    Specimen {
        label: "Mansard",
        shape: "mansard",
        family: Family::MansardSaltbox,
        cx: 52.0,
        default_total_height: 12.0,
        roof_color_override: None,
    },
    Specimen {
        label: "Saltbox",
        shape: "saltbox",
        family: Family::MansardSaltbox,
        cx: 93.0,
        default_total_height: 10.0,
        roof_color_override: None,
    },
    Specimen {
        label: "Double saltbox",
        shape: "double_saltbox",
        family: Family::MansardSaltbox,
        cx: 134.0,
        default_total_height: 10.0,
        roof_color_override: None,
    },
    Specimen {
        label: "Quadruple saltbox",
        shape: "quadruple_saltbox",
        family: Family::MansardSaltbox,
        cx: 175.0,
        default_total_height: 10.0,
        roof_color_override: None,
    },
    // Row 4 (South): Radial & domed
    Specimen {
        label: "Pyramidal",
        shape: "pyramidal",
        family: Family::Radial,
        cx: 52.0,
        default_total_height: 10.5,
        roof_color_override: None,
    },
    Specimen {
        label: "Cone",
        shape: "cone",
        family: Family::Radial,
        cx: 93.0,
        default_total_height: 10.5,
        roof_color_override: None,
    },
    Specimen {
        label: "Dome",
        shape: "dome",
        family: Family::Radial,
        cx: 134.0,
        default_total_height: 12.5,
        roof_color_override: None,
    },
    Specimen {
        label: "Onion",
        shape: "onion",
        family: Family::Radial,
        cx: 175.0,
        default_total_height: 16.5,
        roof_color_override: None,
    },
];

const CAMERA_PRESETS: [(&str, &str); 3] = [("iso", "Isometric"), ("low", "Low angle"), ("top", "Top down")];

pub(crate) struct RoofGallery {
    footprint: FootprintSet,
    orientation: OrientationMode,
    bearing: f64,
    use_default_pitch: bool,
    roof_height: f64,
    view: &'static str,
    planar: PlanarPlugin,
}

impl Default for RoofGallery {
    fn default() -> Self {
        Self {
            footprint: FootprintSet::Standard,
            orientation: OrientationMode::Along,
            bearing: 90.0,
            use_default_pitch: true,
            roof_height: 5.0,
            view: "iso",
            planar: PlanarPlugin::new(PLANAR_WIDTH_METERS, PLANAR_HEIGHT_METERS),
        }
    }
}

impl RoofGallery {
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

    fn specimen_rings(&self, s: Specimen, set: FootprintSet) -> (Vec<Vec<[f64; 2]>>, &'static str) {
        let (cx, cy) = (s.cx, s.cy());
        match (set, s.family) {
            (FootprintSet::Standard, Family::Radial) => {
                // 12-gon so flat-faceted `pyramidal` contrasts clearly against
                // smooth-shaded `cone`, `dome`, and overhanging `onion`.
                let radius = 6.0;
                let sides = 12usize;
                let pts: Vec<(f64, f64)> = (0..sides)
                    .map(|i| {
                        let a = TAU * (i as f64) / (sides as f64) + PI / (sides as f64);
                        (cx + radius * a.cos(), cy + radius * a.sin())
                    })
                    .collect();
                (vec![self.ring_lnglat(&pts)], "12-gon · 12 m")
            }
            (FootprintSet::Standard, _) => {
                let (hw, hd) = (7.5, 5.0);
                let outer =
                    self.ring_lnglat(&[(cx - hw, cy - hd), (cx + hw, cy - hd), (cx + hw, cy + hd), (cx - hw, cy + hd)]);
                (vec![outer], "Rectangle · 15 × 10 m")
            }
            (FootprintSet::LPlan, _) => {
                let (w, d, arm_w, arm_d) = (15.5, 13.0, 7.5, 6.5);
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
                (vec![outer], "L-plan · 15.5 × 13 m")
            }
            (FootprintSet::TPlan, _) => {
                let (w, d, stem_w, bar_d) = (16.0, 13.0, 7.0, 6.0);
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
                (vec![outer], "T-plan · 16 × 13 m")
            }
            (FootprintSet::Courtyard, _) => {
                let (hw, hd) = (8.0, 6.5);
                let (ihw, ihd) = (3.5, 2.75);
                let outer =
                    self.ring_lnglat(&[(cx - hw, cy - hd), (cx + hw, cy - hd), (cx + hw, cy + hd), (cx - hw, cy + hd)]);
                let hole = self.ring_lnglat(&[
                    (cx - ihw, cy - ihd),
                    (cx - ihw, cy + ihd),
                    (cx + ihw, cy + ihd),
                    (cx + ihw, cy - ihd),
                ]);
                (vec![outer, hole], "Courtyard · 16 × 13 m")
            }
        }
    }

    fn footprint_filter(&self) -> Value {
        json!(["==", ["get", "footprint"], self.footprint.key()])
    }

    fn roof_orientation_json(&self) -> Value {
        match self.orientation {
            OrientationMode::Across => json!("across"),
            OrientationMode::Along | OrientationMode::Bearing => json!("along"),
        }
    }

    fn roof_direction_json(&self) -> Value {
        match self.orientation {
            // `side_hipped` and `side_half_hipped` need a bearing to pick a hip
            // end; all other shapes omit the property so `orientation` applies.
            OrientationMode::Along => json!(["get", "side_dir_along"]),
            OrientationMode::Across => json!(["get", "side_dir_across"]),
            OrientationMode::Bearing => json!(self.bearing),
        }
    }

    fn total_height_json(&self) -> Value {
        if self.use_default_pitch {
            json!(["get", "default_height"])
        } else {
            json!(BASE_WALL_HEIGHT + self.roof_height)
        }
    }

    fn roof_height_json(&self) -> Value {
        if self.use_default_pitch { Value::Null } else { json!(self.roof_height) }
    }

    fn sync_orientation(&self, cx: &mut Scene<'_>) {
        cx.set_layer_property(BUILDINGS_LAYER, ROOF_ORIENTATION_PROP, &self.roof_orientation_json().to_string());
        cx.set_layer_property(
            BUILDINGS_LAYER,
            "fill-extrusion-roof-direction",
            &self.roof_direction_json().to_string(),
        );
    }

    fn sync_height(&self, cx: &mut Scene<'_>) {
        cx.set_layer_property(BUILDINGS_LAYER, "fill-extrusion-height", &self.total_height_json().to_string());
        cx.set_layer_property(BUILDINGS_LAYER, "fill-extrusion-roof-height", &self.roof_height_json().to_string());
    }

    pub(crate) fn build_style_json(&self) -> String {
        let mut building_features = Vec::with_capacity(SPECIMENS.len() * FootprintSet::ALL.len());
        let mut label_features = Vec::with_capacity(SPECIMENS.len());

        for &s in SPECIMENS {
            for set in FootprintSet::ALL {
                let (rings, footprint_desc) = self.specimen_rings(s, set);
                let mut props = Object::new();
                props.insert("label".to_owned(), json!(s.label));
                props.insert("shape".to_owned(), json!(s.shape));
                props.insert("footprint".to_owned(), json!(set.key()));
                props.insert("footprint_desc".to_owned(), json!(footprint_desc));
                props.insert("default_height".to_owned(), json!(s.default_total_height));
                props.insert("roof_color".to_owned(), json!(s.roof_color()));
                if s.needs_side_bearing() {
                    props.insert("side_dir_along".to_owned(), json!(90.0));
                    props.insert("side_dir_across".to_owned(), json!(0.0));
                }
                building_features.push(json!({
                    "type": "Feature",
                    "geometry": { "type": "Polygon", "coordinates": rings },
                    "properties": Value::Object(props),
                }));
            }
            label_features.push(json!({
                "type": "Feature",
                "geometry": { "type": "Point", "coordinates": self.meter_to_lnglat(s.cx, s.cy() - 9.4) },
                "properties": { "label": s.label }
            }));
        }

        let mut bay_features = Vec::with_capacity(Family::ALL.len());
        let mut header_features = Vec::with_capacity(Family::ALL.len());
        for family in Family::ALL {
            let cy = family.row_y();
            let bay = self.ring_lnglat(&[(10.0, cy - 11.5), (192.0, cy - 11.5), (192.0, cy + 12.0), (10.0, cy + 12.0)]);
            bay_features.push(json!({
                "type": "Feature",
                "geometry": { "type": "Polygon", "coordinates": [bay] },
                "properties": {}
            }));
            header_features.push(json!({
                "type": "Feature",
                "geometry": { "type": "Point", "coordinates": self.meter_to_lnglat(13.0, cy - 0.5) },
                "properties": { "title": family.title() }
            }));
        }

        let mut minor_grid = Vec::new();
        let mut major_grid = Vec::new();
        for x in (0..=200).step_by(10) {
            let feat = json!({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [self.meter_to_lnglat(f64::from(x), 0.0), self.meter_to_lnglat(f64::from(x), PLANAR_HEIGHT_METERS)]
                },
                "properties": {}
            });
            if x % 20 == 0 {
                major_grid.push(feat);
            } else {
                minor_grid.push(feat);
            }
        }
        for y in (0..=140).step_by(10) {
            let feat = json!({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [self.meter_to_lnglat(0.0, f64::from(y)), self.meter_to_lnglat(PLANAR_WIDTH_METERS, f64::from(y))]
                },
                "properties": {}
            });
            if y % 20 == 0 {
                major_grid.push(feat);
            } else {
                minor_grid.push(feat);
            }
        }

        let plinth = self.ring_lnglat(&[
            (6.0, 6.0),
            (PLANAR_WIDTH_METERS - 6.0, 6.0),
            (PLANAR_WIDTH_METERS - 6.0, PLANAR_HEIGHT_METERS - 6.0),
            (6.0, PLANAR_HEIGHT_METERS - 6.0),
        ]);

        let mut layout = Object::new();
        layout.insert("fill-extrusion-roof-shape".to_owned(), json!(["get", "shape"]));
        layout.insert(ROOF_ORIENTATION_PROP.to_owned(), self.roof_orientation_json());
        layout.insert("fill-extrusion-roof-direction".to_owned(), self.roof_direction_json());

        let mut paint = Object::new();
        paint.insert("fill-extrusion-height".to_owned(), self.total_height_json());
        if !self.use_default_pitch {
            paint.insert("fill-extrusion-roof-height".to_owned(), self.roof_height_json());
        }
        paint.insert("fill-extrusion-color".to_owned(), json!(WALL_COLOR));
        paint.insert("fill-extrusion-roof-color".to_owned(), json!(["get", "roof_color"]));
        paint.insert("fill-extrusion-ambient-occlusion-wall-intensity".to_owned(), json!(0.25));
        paint.insert("fill-extrusion-ambient-occlusion-wall-radius".to_owned(), json!(3.5));
        paint.insert("fill-extrusion-ambient-occlusion-ground-intensity".to_owned(), json!(0.25));
        paint.insert("fill-extrusion-ambient-occlusion-ground-radius".to_owned(), json!(2.5));

        json!({
            "version": 8,
            "name": "Roof gallery · 200 × 140 m",
            "glyphs": "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
            "projection": { "type": PLANAR_NAME },
            "light": {
                "anchor": "map",
                "color": "#fff8ee",
                "intensity": 0.54,
                "position": [1.5, 132.0, 50.0],
                "shadow-intensity": 0.55
            },
            "sources": {
                "plinth": {
                    "type": "geojson",
                    "data": {
                        "type": "Feature",
                        "geometry": { "type": "Polygon", "coordinates": [plinth] },
                        "properties": {}
                    }
                },
                "bays": { "type": "geojson", "data": { "type": "FeatureCollection", "features": bay_features } },
                "grid-minor": { "type": "geojson", "data": { "type": "FeatureCollection", "features": minor_grid } },
                "grid-major": { "type": "geojson", "data": { "type": "FeatureCollection", "features": major_grid } },
                "buildings": {
                    "type": "geojson",
                    "maxzoom": BUILDINGS_MAX_ZOOM,
                    "data": { "type": "FeatureCollection", "features": building_features }
                },
                "labels": { "type": "geojson", "data": { "type": "FeatureCollection", "features": label_features } },
                "headers": { "type": "geojson", "data": { "type": "FeatureCollection", "features": header_features } }
            },
            "layers": [
                { "id": "bg", "type": "background", "paint": { "background-color": "#f4f1ea" } },
                { "id": "plinth-fill", "type": "fill", "source": "plinth", "paint": { "fill-color": "#ece7dc" } },
                { "id": "bay-fill", "type": "fill", "source": "bays", "paint": { "fill-color": "#e6e0d2" } },
                { "id": "grid-minor", "type": "line", "source": "grid-minor", "paint": { "line-color": "#dfd8ca", "line-width": 0.7 } },
                { "id": "grid-major", "type": "line", "source": "grid-major", "paint": { "line-color": "#d2c8b6", "line-width": 1.0 } },
                { "id": "bay-border", "type": "line", "source": "bays", "paint": { "line-color": "#cfc4b1", "line-width": 1.0 } },
                { "id": "plinth-border", "type": "line", "source": "plinth", "paint": { "line-color": "#b4a894", "line-width": 2.0 } },
                {
                    "id": "row-headers",
                    "type": "symbol",
                    "source": "headers",
                    "layout": {
                        "text-field": ["get", "title"],
                        "text-font": ["Noto Sans Bold"],
                        "text-size": 9.5,
                        "text-letter-spacing": 0.08,
                        "text-max-width": 7.5,
                        "text-justify": "left",
                        "text-anchor": "left",
                        "text-pitch-alignment": "map",
                        "text-rotation-alignment": "map",
                        "text-allow-overlap": true
                    },
                    "paint": {
                        "text-color": "#6e6456",
                        "text-halo-color": "#e6e0d2",
                        "text-halo-width": 1.2
                    }
                },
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
                        "text-color": "#3d362d",
                        "text-halo-color": "#e6e0d2",
                        "text-halo-width": 1.3
                    }
                },
                {
                    "id": BUILDINGS_LAYER,
                    "type": "fill-extrusion",
                    "source": "buildings",
                    "filter": self.footprint_filter(),
                    "layout": Value::Object(layout),
                    "paint": Value::Object(paint)
                }
            ]
        })
        .to_string()
    }

    fn apply_camera(&self, cx: &mut Scene<'_>, mode: CameraUpdateMode) {
        let (cx_m, cy_m, zoom, bearing, pitch) = match self.view {
            "low" => (PLANAR_WIDTH_METERS * 0.41, PLANAR_HEIGHT_METERS * 0.44, 0.78, -30.0, 64.0),
            "top" => (PLANAR_WIDTH_METERS * 0.36, PLANAR_HEIGHT_METERS * 0.50, 0.64, 0.0, 0.0),
            _ => (PLANAR_WIDTH_METERS * 0.40, PLANAR_HEIGHT_METERS * 0.49, 0.66, -28.0, 47.0),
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

impl Demo for RoofGallery {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "roof-gallery",
            title: "Roof gallery",
            icon: "building-2",
            description: "All 17 roof shapes across simple and complex building footprints.",
            base: Base::Standalone,
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        let bearing_display = match self.orientation {
            OrientationMode::Bearing => format!("{:.0}°", self.bearing),
            OrientationMode::Along => "Along".to_owned(),
            OrientationMode::Across => "Across".to_owned(),
        };
        let height_display = if self.use_default_pitch {
            "Default pitch".to_owned()
        } else if self.roof_height <= 0.01 {
            "0 m (Flat)".to_owned()
        } else {
            format!("{:.1} m", self.roof_height)
        };

        if let Some(cx) = ui.select(
            "footprint",
            "Footprint",
            &mut self.footprint,
            &FootprintSet::ALL.map(|set| (set, set.key(), set.label())),
        ) {
            cx.set_popup(None);
            cx.set_layer_property(BUILDINGS_LAYER, "filter", &self.footprint_filter().to_string());
        }
        if let Some(cx) = ui.select(
            "orientation",
            "Orientation",
            &mut self.orientation,
            &[
                (OrientationMode::Along, "along", "Along"),
                (OrientationMode::Across, "across", "Across"),
                (OrientationMode::Bearing, "bearing", "Bearing"),
            ],
        ) {
            cx.set_popup(None);
            self.sync_orientation(cx);
        }
        if let Some((v, cx)) =
            ui.slider_display("bearing", "Roof bearing", self.bearing, 0.0..=360.0, 5.0, bearing_display)
        {
            cx.set_popup(None);
            self.bearing = v;
            self.orientation = OrientationMode::Bearing;
            self.sync_orientation(cx);
        }
        if let Some(cx) = ui.switch("default_pitch", "Default pitch", &mut self.use_default_pitch) {
            cx.set_popup(None);
            self.sync_height(cx);
        }
        if let Some((v, cx)) =
            ui.slider_display("roof_height", "Roof height", self.roof_height, 0.0..=12.0, 0.5, height_display)
        {
            cx.set_popup(None);
            self.roof_height = v;
            self.use_default_pitch = false;
            self.sync_height(cx);
        }
        if let Some(cx) = ui.choice("view", "Camera", &mut self.view, CAMERA_PRESETS) {
            cx.set_popup(None);
            self.apply_camera(cx, CameraUpdateMode::Ease);
        }
        ui.stat("hint", "17 roof shapes · Drag to orbit · Tap any roof to inspect");
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        cx.emit(HostRequest::SetProjection(None));
        cx.load_json(self.build_style_json(), false);
        self.apply_camera(cx, CameraUpdateMode::Jump);
    }

    fn pick_layers(&self) -> &'static [&'static str] {
        &[BUILDINGS_LAYER]
    }

    fn popup(&self, tap: TapEvent, hit: &QueryHit) -> Option<MapPopup> {
        let title = hit.prop("label").unwrap_or("Roof").to_owned();
        let shape = hit.prop("shape").unwrap_or("flat");
        let footprint = hit.prop("footprint_desc").unwrap_or("—").to_owned();

        let height_setting = if shape == "flat" {
            "Flat (0 m)".to_owned()
        } else if self.use_default_pitch {
            "Default pitch".to_owned()
        } else {
            format!("{:.1} m", self.roof_height)
        };

        let orientation_setting = if shape == "flat" {
            "—".to_owned()
        } else {
            match self.orientation {
                OrientationMode::Bearing => format!("{:.0}°", self.bearing),
                OrientationMode::Along if matches!(shape, "side_hipped" | "side_half_hipped") => {
                    "90° (hip end)".to_owned()
                }
                OrientationMode::Across if matches!(shape, "side_hipped" | "side_half_hipped") => {
                    "0° (hip end)".to_owned()
                }
                OrientationMode::Along => "Along".to_owned(),
                OrientationMode::Across => "Across".to_owned(),
            }
        };

        let rows = vec![
            ("Footprint".to_owned(), footprint),
            ("Height setting".to_owned(), height_setting),
            ("Orientation setting".to_owned(), orientation_setting),
        ];
        Some(MapPopup { screen_x: tap.screen.x, screen_y: tap.screen.y, title, subtitle: shape.to_owned(), rows })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use mln_engine::{Context, ContextOptions, MapOptions};

    use super::{BUILDINGS_LAYER, ROOF_ORIENTATION_PROP, SPECIMENS};
    use crate::app::{App, ControlKind, ControlValue};

    #[test]
    fn the_gallery_shows_every_roof_shape_of_the_style_spec() {
        let present: BTreeSet<&str> = SPECIMENS.iter().map(|s| s.shape).collect();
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
            "side_hipped",
            "side_half_hipped",
            "double_saltbox",
            "quadruple_saltbox",
            "cone",
            "onion",
        ]);
        assert_eq!(present, expected);
        assert_eq!(SPECIMENS.len(), expected.len());
    }

    #[test]
    fn roof_gallery_controls_update_footprint_orientation_and_height_live() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        let mut app = App::new();
        let effects = app.select_demo(Some("roof-gallery"), &mut map);
        let style_json = effects
            .iter()
            .find_map(|e| match e {
                crate::app::HostRequest::LoadStyle(crate::app::StyleLoad::Demo { json, .. }) => Some(json.as_str()),
                _ => None,
            })
            .expect("roof-gallery loads a standalone style");
        map.set_style_json(style_json).expect("roof-gallery style loads");
        app.on_style_loaded(&mut map);

        let prop = |map: &mln_engine::Map, name: &str| {
            map.style()
                .layer_property_json(BUILDINGS_LAYER, name)
                .unwrap()
                .map(|raw| mln_wire::json::parse_str(&raw).unwrap())
        };

        // Switching footprint updates the layer filter in place.
        let _ = app.set_control("footprint", ControlValue::String("courtyard".to_owned()), &mut map);
        let filter = map.style().layer_json(BUILDINGS_LAYER).unwrap();
        assert!(filter.contains(r#""courtyard""#), "expected courtyard filter in {filter}");

        // Dragging the bearing slider switches orientation to bearing and applies a numeric direction.
        let _ = app.set_control("bearing", ControlValue::Number(135.0), &mut map);
        assert_eq!(prop(&map, "fill-extrusion-roof-direction"), Some(mln_wire::json!(135.0)));
        let orientation = app
            .snapshot()
            .active
            .unwrap()
            .controls
            .into_iter()
            .find_map(|c| match (c.id.as_str(), c.kind) {
                ("orientation", ControlKind::Segmented { value, .. }) => Some(value),
                _ => None,
            })
            .unwrap();
        assert_eq!(orientation, "bearing");

        // Dragging the bearing slider to 360° preserves 360° without wrapping to 0°.
        let _ = app.set_control("bearing", ControlValue::Number(360.0), &mut map);
        assert_eq!(prop(&map, "fill-extrusion-roof-direction"), Some(mln_wire::json!(360.0)));
        let bearing = app
            .snapshot()
            .active
            .unwrap()
            .controls
            .into_iter()
            .find_map(|c| match (c.id.as_str(), c.kind) {
                ("bearing", ControlKind::Slider { value, .. }) => Some(value),
                _ => None,
            })
            .unwrap();
        assert_eq!(bearing, 360.0);

        // Returning to `across` restores the orientation property and per-feature side-hip bearing.
        let _ = app.set_control("orientation", ControlValue::String("across".to_owned()), &mut map);
        assert_eq!(prop(&map, ROOF_ORIENTATION_PROP), Some(mln_wire::json!("across")));
        assert!(prop(&map, "fill-extrusion-roof-direction").unwrap().to_string().contains("side_dir_across"));

        // Dragging roof height disables default pitch, and re-enabling default pitch omits roof height.
        assert_eq!(prop(&map, "fill-extrusion-roof-height"), None);
        let _ = app.set_control("roof_height", ControlValue::Number(6.5), &mut map);
        assert_eq!(prop(&map, "fill-extrusion-roof-height"), Some(mln_wire::json!(6.5)));
        assert_eq!(prop(&map, "fill-extrusion-height"), Some(mln_wire::json!(13.5)));
        let _ = app.set_control("default_pitch", ControlValue::Bool(true), &mut map);
        assert_eq!(prop(&map, "fill-extrusion-roof-height"), None);
    }
}
