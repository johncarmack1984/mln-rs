//! Showcase: "Sunlight & shadows" (3D terrain & ground lighting, ambient-tinted
//! cast shadows, building ambient occlusion, per-layer lighting mix, and
//! time-of-day sky/fog over hilly cities with rich OSM 3D buildings).

use mln_wire::json;

use crate::app::{Base, Demo, DemoInfo, PlaceItem, Scene, Ui};
use crate::style::TERRAIN_HILLSHADE;

const BASE_STYLE: &str = "liberty-3d";
const BUILDING_3D_LAYER: &str = "building-3d";
const GROUND_LIGHTING_MIX: &str = "org.maplibre.mlnrs:ground-lighting-mix";
const SYMBOL_LIGHTING_MIX: &str = "org.maplibre.mlnrs:symbol-lighting-mix";
const PLANET_LIGHT_ANCHOR: &str = "org.maplibre.mlnrs:planet";
const ATMOSPHERE_RIM_BLEND: &str = "org.maplibre.mlnrs:atmosphere-rim-blend";
const ATMOSPHERE_HALO_COLOR: &str = "org.maplibre.mlnrs:atmosphere-halo-color";
const ATMOSPHERE_HALO_SIZE: &str = "org.maplibre.mlnrs:atmosphere-halo-size";

const MIN_HOUR: f64 = 5.5;
const MAX_HOUR: f64 = 20.0;
/// Full daylight cycle (05:30 -> 20:00) takes ~18 seconds when animated.
const HOURS_PER_SECOND: f64 = 0.8;
const PRESET_TRANSITION_MS: u32 = 350;

fn building_paint(ao: bool) -> [(&'static str, &'static str); 7] {
    [
        ("fill-extrusion-opacity", "1"),
        ("fill-extrusion-color", r##""#dedede""##),
        ("fill-extrusion-vertical-gradient", "false"),
        ("fill-extrusion-ambient-occlusion-wall-intensity", if ao { "0.15" } else { "0" }),
        ("fill-extrusion-ambient-occlusion-wall-radius", "2"),
        ("fill-extrusion-ambient-occlusion-ground-intensity", if ao { "0.18" } else { "0" }),
        ("fill-extrusion-ambient-occlusion-ground-radius", "2.5"),
    ]
}

struct CityPreset {
    id: &'static str,
    name: &'static str,
    subtitle: &'static str,
    lat: f64,
    lon: f64,
    zoom: f64,
    pitch: f64,
    bearing: f64,
}

const CITIES: &[CityPreset] = &[
    CityPreset {
        id: "san-francisco",
        name: "San Francisco",
        subtitle: "Nob Hill & Financial District",
        lat: 37.7930,
        lon: -122.4060,
        zoom: 15.1,
        pitch: 65.0,
        bearing: 12.0,
    },
    CityPreset {
        id: "hong-kong",
        name: "Hong Kong",
        subtitle: "Central & Victoria Peak",
        lat: 22.2785,
        lon: 114.1565,
        zoom: 15.1,
        pitch: 64.0,
        bearing: 195.0,
    },
    CityPreset {
        id: "innsbruck",
        name: "Innsbruck",
        subtitle: "Old Town & Nordkette",
        lat: 47.2692,
        lon: 11.3940,
        zoom: 14.8,
        pitch: 66.0,
        bearing: 10.0,
    },
    CityPreset {
        id: "seattle",
        name: "Seattle",
        subtitle: "Downtown & First Hill",
        lat: 47.6075,
        lon: -122.3335,
        zoom: 15.2,
        pitch: 62.0,
        bearing: 35.0,
    },
];

/// Atmospheric and lighting keyframe for a solar hour of day.
#[derive(Clone, Copy)]
struct DayKeyframe {
    hour: f64,
    azimuth: f64,
    polar: f64,
    sun_rgb: [f64; 3],
    sun_intensity: f64,
    ambient_rgb: [f64; 3],
    ambient_intensity: f64,
    sky_rgb: [f64; 3],
    horizon_rgb: [f64; 3],
    fog_rgb: [f64; 3],
}

/// Ordered keyframes spanning early dawn through blue-hour twilight.
/// Polar angles stay within `26°..=78°` so cast shadows stay crisp and
/// unbroken inside the shadow frustum's grazing limit.
const KEYFRAMES: &[DayKeyframe] = &[
    DayKeyframe {
        hour: 5.5,
        azimuth: 84.0,
        polar: 78.0,
        sun_rgb: [232.0, 128.0, 104.0],
        sun_intensity: 0.72,
        ambient_rgb: [88.0, 114.0, 174.0],
        ambient_intensity: 0.66,
        sky_rgb: [36.0, 56.0, 102.0],
        horizon_rgb: [224.0, 146.0, 128.0],
        fog_rgb: [158.0, 134.0, 152.0],
    },
    DayKeyframe {
        hour: 6.5,
        azimuth: 96.0,
        polar: 72.0,
        sun_rgb: [255.0, 176.0, 136.0],
        sun_intensity: 0.92,
        ambient_rgb: [138.0, 166.0, 212.0],
        ambient_intensity: 0.68,
        sky_rgb: [90.0, 130.0, 186.0],
        horizon_rgb: [244.0, 188.0, 154.0],
        fog_rgb: [234.0, 198.0, 178.0],
    },
    DayKeyframe {
        hour: 9.5,
        azimuth: 132.0,
        polar: 46.0,
        sun_rgb: [255.0, 244.0, 228.0],
        sun_intensity: 0.82,
        ambient_rgb: [176.0, 206.0, 242.0],
        ambient_intensity: 0.56,
        sky_rgb: [104.0, 172.0, 244.0],
        horizon_rgb: [220.0, 238.0, 255.0],
        fog_rgb: [228.0, 240.0, 252.0],
    },
    DayKeyframe {
        hour: 12.5,
        azimuth: 178.0,
        polar: 26.0,
        sun_rgb: [255.0, 253.0, 248.0],
        sun_intensity: 0.72,
        ambient_rgb: [184.0, 212.0, 245.0],
        ambient_intensity: 0.52,
        sky_rgb: [92.0, 166.0, 242.0],
        horizon_rgb: [230.0, 243.0, 255.0],
        fog_rgb: [238.0, 246.0, 255.0],
    },
    DayKeyframe {
        hour: 16.75,
        azimuth: 248.0,
        polar: 68.0,
        sun_rgb: [255.0, 184.0, 108.0],
        sun_intensity: 0.78,
        ambient_rgb: [126.0, 163.0, 216.0],
        ambient_intensity: 0.72,
        sky_rgb: [74.0, 115.0, 178.0],
        horizon_rgb: [245.0, 176.0, 118.0],
        fog_rgb: [232.0, 190.0, 158.0],
    },
    DayKeyframe {
        hour: 19.25,
        azimuth: 276.0,
        polar: 77.0,
        sun_rgb: [232.0, 122.0, 94.0],
        sun_intensity: 0.75,
        ambient_rgb: [77.0, 108.0, 168.0],
        ambient_intensity: 0.68,
        sky_rgb: [27.0, 44.0, 82.0],
        horizon_rgb: [134.0, 94.0, 122.0],
        fog_rgb: [82.0, 82.0, 122.0],
    },
    DayKeyframe {
        hour: 20.0,
        azimuth: 284.0,
        polar: 78.0,
        sun_rgb: [204.0, 98.0, 92.0],
        sun_intensity: 0.55,
        ambient_rgb: [58.0, 84.0, 144.0],
        ambient_intensity: 0.64,
        sky_rgb: [18.0, 30.0, 62.0],
        horizon_rgb: [96.0, 74.0, 110.0],
        fog_rgb: [58.0, 62.0, 98.0],
    },
];

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn lerp_rgb(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]
}

fn rgb_hex(rgb: [f64; 3]) -> String {
    let [r, g, b] = rgb.map(|component| component.round().clamp(0.0, 255.0) as u8);
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn sample_day(hour: f64) -> DayKeyframe {
    let hour = hour.clamp(MIN_HOUR, MAX_HOUR);
    let next = KEYFRAMES.partition_point(|frame| frame.hour < hour).clamp(1, KEYFRAMES.len() - 1);
    let (a, b) = (KEYFRAMES[next - 1], KEYFRAMES[next]);
    let t = (hour - a.hour) / (b.hour - a.hour);
    DayKeyframe {
        hour,
        azimuth: lerp(a.azimuth, b.azimuth, t),
        polar: lerp(a.polar, b.polar, t),
        sun_rgb: lerp_rgb(a.sun_rgb, b.sun_rgb, t),
        sun_intensity: lerp(a.sun_intensity, b.sun_intensity, t),
        ambient_rgb: lerp_rgb(a.ambient_rgb, b.ambient_rgb, t),
        ambient_intensity: lerp(a.ambient_intensity, b.ambient_intensity, t),
        sky_rgb: lerp_rgb(a.sky_rgb, b.sky_rgb, t),
        horizon_rgb: lerp_rgb(a.horizon_rgb, b.horizon_rgb, t),
        fog_rgb: lerp_rgb(a.fog_rgb, b.fog_rgb, t),
    }
}

fn format_clock(hours: f64) -> String {
    let total_minutes = (hours.clamp(0.0, 24.0) * 60.0).round() as u32;
    let h = (total_minutes / 60) % 24;
    let m = total_minutes % 60;
    format!("{h:02}:{m:02}")
}

/// Converts a local `(azimuth, polar)` sun direction at `(lat_deg, lon_deg)`
/// into Earth's fixed planetary frame (`org.maplibre.mlnrs:planet`).
fn local_to_planet_position(lat_deg: f64, lon_deg: f64, azimuth_deg: f64, polar_deg: f64) -> [f64; 3] {
    let (sin_lng, cos_lng) = lon_deg.to_radians().sin_cos();
    let (sin_lat, cos_lat) = lat_deg.to_radians().sin_cos();
    let east = [cos_lng, 0.0, -sin_lng];
    let south = [sin_lng * sin_lat, -cos_lat, cos_lng * sin_lat];
    let up = [sin_lng * cos_lat, sin_lat, cos_lng * cos_lat];

    let (sin_az, cos_az) = azimuth_deg.to_radians().sin_cos();
    let (sin_p, cos_p) = polar_deg.to_radians().sin_cos();
    let le = sin_az * sin_p;
    let ls = -cos_az * sin_p;
    let lu = cos_p;
    let sx = east[0] * le + south[0] * ls + up[0] * lu;
    let sy = east[1] * le + south[1] * ls + up[1] * lu;
    let sz = east[2] * le + south[2] * ls + up[2] * lu;

    let planet_polar = sz.clamp(-1.0, 1.0).acos().to_degrees();
    let planet_azimuth = sx.atan2(sy).to_degrees().rem_euclid(360.0);
    [1.5, planet_azimuth, planet_polar]
}

/// Snapshot of style state captured before patching so [`Demo::deactivate`]
/// restores the host catalog style cleanly.
#[derive(Default)]
struct SavedStyle {
    light: Option<String>,
    sky: Option<String>,
    layers: Vec<(String, &'static str, Option<String>)>,
}

pub(crate) struct Sunlight {
    active_city: String,
    time_hours: f64,
    animate: bool,
    directional_intensity: Option<f64>,
    ambient_intensity: Option<f64>,
    ground_mix: f64,
    viewport_light: bool,
    shadow_intensity: f64,
    ambient_occlusion: bool,
    shade_labels: bool,
    last_ui_minute_bucket: i32,
    saved: Option<SavedStyle>,
}

impl Default for Sunlight {
    fn default() -> Self {
        Self {
            active_city: "san-francisco".to_owned(),
            time_hours: 16.75,
            animate: false,
            directional_intensity: None,
            ambient_intensity: None,
            ground_mix: 1.0,
            viewport_light: false,
            shadow_intensity: 0.85,
            ambient_occlusion: true,
            shade_labels: false,
            last_ui_minute_bucket: (16.75 * 12.0) as i32,
            saved: None,
        }
    }
}

impl Sunlight {
    fn preset_key(&self) -> &'static str {
        if self.time_hours < 9.0 {
            "dawn"
        } else if self.time_hours < 15.0 {
            "noon"
        } else if self.time_hours < 18.25 {
            "golden"
        } else {
            "twilight"
        }
    }

    fn daylight(&self) -> DayKeyframe {
        let mut sample = sample_day(self.time_hours);
        sample.sun_intensity = self.directional_intensity.unwrap_or(sample.sun_intensity);
        sample.ambient_intensity = self.ambient_intensity.unwrap_or(sample.ambient_intensity);
        sample
    }

    fn active_city_preset(&self) -> &'static CityPreset {
        CITIES.iter().find(|c| c.id == self.active_city).unwrap_or(&CITIES[0])
    }

    fn light_json(&self, s: &DayKeyframe, transition_ms: u32) -> String {
        let tr = json!({ "duration": transition_ms, "delay": 0 });
        let (anchor, position) = if self.viewport_light {
            ("viewport", [1.5, s.azimuth, s.polar])
        } else {
            let city = self.active_city_preset();
            (PLANET_LIGHT_ANCHOR, local_to_planet_position(city.lat, city.lon, s.azimuth, s.polar))
        };
        json!({
            "anchor": anchor,
            "position": position,
            "position-transition": &tr,
            "color": rgb_hex(s.sun_rgb),
            "color-transition": &tr,
            "intensity": s.sun_intensity,
            "intensity-transition": &tr,
            "ambient-color": rgb_hex(s.ambient_rgb),
            "ambient-color-transition": &tr,
            "ambient-intensity": s.ambient_intensity,
            "ambient-intensity-transition": &tr,
            "shadow-intensity": self.shadow_intensity,
            "shadow-intensity-transition": &tr,
            GROUND_LIGHTING_MIX: self.ground_mix,
            format!("{GROUND_LIGHTING_MIX}-transition"): &tr,
        })
        .to_string()
    }

    fn sky_json(s: &DayKeyframe, transition_ms: u32) -> String {
        let tr = json!({ "duration": transition_ms, "delay": 0 });
        json!({
            "sky-color": rgb_hex(s.sky_rgb),
            "sky-color-transition": &tr,
            "horizon-color": rgb_hex(s.horizon_rgb),
            "horizon-color-transition": &tr,
            "fog-color": rgb_hex(s.fog_rgb),
            "fog-color-transition": &tr,
            "sky-horizon-blend": 0.65,
            "horizon-fog-blend": 0.75,
            "fog-ground-blend": 0.6,
            "atmosphere-blend": ["interpolate", ["linear"], ["zoom"], 5, 0.15, 7, 0],
            ATMOSPHERE_RIM_BLEND: ["interpolate", ["linear"], ["zoom"], 5, 1.0, 7, 0],
            ATMOSPHERE_HALO_COLOR: "rgba(100, 175, 255, 0.4)",
            ATMOSPHERE_HALO_SIZE: 0.08,
        })
        .to_string()
    }

    fn apply_light(&self, cx: &mut Scene<'_>) {
        cx.set_root_property("light", &self.light_json(&self.daylight(), 0));
    }

    fn apply_atmosphere(&self, cx: &mut Scene<'_>, transition_ms: u32) {
        let sample = self.daylight();
        let light = self.light_json(&sample, transition_ms);
        let sky = Self::sky_json(&sample, transition_ms);
        cx.edit_style(|style| {
            style.set_root_property_json("light", &light)?;
            style.set_root_property_json("sky", &sky)
        });
    }

    fn apply_buildings(&self, cx: &mut Scene<'_>) {
        cx.edit_style(|style| {
            if style.layer(BUILDING_3D_LAYER).is_some() {
                for (property, value) in building_paint(self.ambient_occlusion) {
                    style.set_layer_property_json(BUILDING_3D_LAYER, property, value)?;
                }
            }
            Ok(())
        });
    }

    fn hide_hillshade(cx: &mut Scene<'_>) {
        cx.edit_style(|style| {
            if style.layer(TERRAIN_HILLSHADE).is_some() {
                // Hide the catalog's baked NW hillshade so 3D terrain relief is
                // lit solely by the dynamic sun and cast shadows.
                style.set_layer_property_json(TERRAIN_HILLSHADE, "visibility", r#""none""#)?;
            }
            Ok(())
        });
    }

    fn apply_label_mix(&self, cx: &mut Scene<'_>) {
        let mix = if self.shade_labels { self.ground_mix } else { 0.0 };
        let value_json = format!("{mix:.2}");
        cx.edit_style(|style| {
            let symbol_ids: Vec<String> = style
                .layers()
                .filter(|layer| layer.info().name() == "symbol")
                .map(|layer| layer.id().to_owned())
                .collect();
            for id in symbol_ids {
                style.set_layer_property_json(&id, SYMBOL_LIGHTING_MIX, &value_json)?;
            }
            Ok(())
        });
    }

    fn capture_and_apply_all(&mut self, cx: &mut Scene<'_>) {
        self.saved = None;
        cx.edit_style(|style| {
            let mut saved = SavedStyle {
                light: style.root_property_json("light")?,
                sky: style.root_property_json("sky")?,
                layers: Vec::new(),
            };
            for layer in style.layers() {
                let id = layer.id();
                let mut save = |property: &'static str| {
                    let value = style.layer_property_json(id, property)?;
                    saved.layers.push((id.to_owned(), property, value));
                    Ok::<_, mln_style::error::Error>(())
                };
                if id == BUILDING_3D_LAYER {
                    for (property, _) in building_paint(self.ambient_occlusion) {
                        save(property)?;
                    }
                } else if id == TERRAIN_HILLSHADE {
                    save("visibility")?;
                } else if layer.info().name() == "symbol" {
                    save(SYMBOL_LIGHTING_MIX)?;
                }
            }
            self.saved = Some(saved);
            Ok(())
        });
        if self.saved.is_some() {
            self.apply_atmosphere(cx, 0);
            Self::hide_hillshade(cx);
            self.apply_buildings(cx);
            self.apply_label_mix(cx);
        }
    }

    fn restore_style(&mut self, cx: &mut Scene<'_>) {
        let Some(saved) = self.saved.take() else { return };
        cx.edit_style(|style| {
            style.set_root_property_json("light", saved.light.as_deref().unwrap_or("null"))?;
            style.set_root_property_json("sky", saved.sky.as_deref().unwrap_or("null"))?;
            for (id, property, value) in saved.layers {
                if style.layer(&id).is_some() {
                    style.set_layer_property_json(&id, property, value.as_deref().unwrap_or("null"))?;
                }
            }
            Ok(())
        });
    }

    fn fly_to_city(city: &CityPreset, cx: &mut Scene<'_>) {
        cx.ease_to(city.lat, city.lon, city.zoom, city.pitch, city.bearing);
    }
}

impl Demo for Sunlight {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "sunlight",
            title: "Sunlight & shadows",
            icon: "sun",
            description: "Sunlit hills, cast shadows, and ambient occlusion over 3D cities.",
            base: Base::Catalog(BASE_STYLE),
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        let items = CITIES.iter().map(|c| PlaceItem::new(c.id, c.name, c.subtitle)).collect();

        let sample = self.daylight();
        let altitude = (90.0 - sample.polar).round() as i32;
        let azimuth = sample.azimuth.round() as i32;

        let mut preset = self.preset_key();
        if let Some(cx) = ui.choice(
            "preset",
            "Lighting preset",
            &mut preset,
            [("dawn", "Dawn"), ("noon", "Noon"), ("golden", "Golden"), ("twilight", "Twilight")],
        ) {
            self.animate = false;
            self.directional_intensity = None;
            self.ambient_intensity = None;
            self.time_hours = match preset {
                "dawn" => 6.5,
                "noon" => 12.5,
                "twilight" => 19.25,
                _ => 16.75,
            };
            self.last_ui_minute_bucket = (self.time_hours * 12.0).round() as i32;
            self.apply_atmosphere(cx, PRESET_TRANSITION_MS);
        }
        if let Some((hour, cx)) = ui.slider_display(
            "time",
            "Time of day",
            self.time_hours,
            MIN_HOUR..=MAX_HOUR,
            0.25,
            format_clock(self.time_hours),
        ) {
            self.animate = false;
            self.time_hours = hour;
            self.last_ui_minute_bucket = (self.time_hours * 12.0).round() as i32;
            self.apply_atmosphere(cx, 0);
        }
        if let Some(cx) = ui.switch("viewport_light", "Anchor light to viewport", &mut self.viewport_light) {
            self.apply_light(cx);
        }
        if let Some((v, cx)) = ui.slider_display(
            "directional_intensity",
            "Directional intensity",
            sample.sun_intensity,
            0.0..=1.0,
            0.01,
            format!("{:.0}%", sample.sun_intensity * 100.0),
        ) {
            self.directional_intensity = Some(v);
            self.apply_light(cx);
        }
        if let Some((v, cx)) = ui.slider_display(
            "ambient_intensity",
            "Ambient intensity",
            sample.ambient_intensity,
            0.0..=1.0,
            0.01,
            format!("{:.0}%", sample.ambient_intensity * 100.0),
        ) {
            self.ambient_intensity = Some(v);
            self.apply_light(cx);
        }
        if let Some((v, cx)) = ui.slider_display(
            "ground_mix",
            "Ground light mix",
            self.ground_mix,
            0.0..=1.0,
            0.01,
            format!("{:.0}%", self.ground_mix * 100.0),
        ) {
            self.ground_mix = v;
            self.apply_light(cx);
            if self.shade_labels {
                self.apply_label_mix(cx);
            }
        }
        if let Some((v, cx)) = ui.slider_display(
            "shadow_intensity",
            "Shadow intensity",
            self.shadow_intensity,
            0.0..=1.0,
            0.01,
            format!("{:.0}%", self.shadow_intensity * 100.0),
        ) {
            self.shadow_intensity = v;
            self.apply_light(cx);
        }
        let _ = ui.switch("animate", "Animate day", &mut self.animate);
        if let Some(cx) = ui.switch("ambient_occlusion", "Ambient occlusion", &mut self.ambient_occlusion) {
            self.apply_buildings(cx);
        }
        if let Some(cx) = ui.switch("shade_labels", "Shade map labels", &mut self.shade_labels) {
            self.apply_label_mix(cx);
        }
        ui.stat("sun_info", format!("Azimuth {azimuth}° · Elevation {altitude}°"));
        if let Some((place, cx)) = ui.places("places", "Cities", items, Some(self.active_city.clone()))
            && let Some(city) = CITIES.iter().find(|c| c.id == place)
        {
            self.active_city = place;
            if !self.viewport_light {
                self.apply_light(cx);
            }
            Self::fly_to_city(city, cx);
        }
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        let city = CITIES.iter().find(|c| c.id == self.active_city).unwrap_or(&CITIES[0]);
        Self::fly_to_city(city, cx);
    }

    fn setup(&mut self, cx: &mut Scene<'_>) {
        self.capture_and_apply_all(cx);
    }

    fn needs_tick(&self) -> bool {
        self.animate
    }

    fn tick(&mut self, dt_ms: f64, cx: &mut Scene<'_>) -> bool {
        if !self.animate {
            return false;
        }
        let span = MAX_HOUR - MIN_HOUR;
        let next = self.time_hours + dt_ms.max(0.0) * 1e-3 * HOURS_PER_SECOND;
        self.time_hours = MIN_HOUR + (next - MIN_HOUR).rem_euclid(span);
        self.apply_atmosphere(cx, 0);
        let bucket = (self.time_hours * 12.0).round() as i32;
        if bucket == self.last_ui_minute_bucket {
            false
        } else {
            self.last_ui_minute_bucket = bucket;
            true
        }
    }

    fn close(&mut self, cx: &mut Scene<'_>) {
        self.animate = false;
        self.restore_style(cx);
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};

    use super::*;
    use crate::app::{App, ControlKind, ControlValue, HostRequest, StyleLoad};

    fn test_map_with_liberty_like_layers() -> mln_engine::Map {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        map.set_style_json(
            r##"{
                "version": 8,
                "sources": {
                    "vec": { "type": "geojson", "data": { "type": "FeatureCollection", "features": [] } },
                    "terrain": { "type": "raster-dem", "tiles": ["https://example.com/{z}/{x}/{y}.png"] }
                },
                "light": { "intensity": 0.3 },
                "sky": { "sky-color": "#88c6fc", "horizon-color": "#ffffff", "fog-color": "#ffffff" },
                "layers": [
                    { "id": "bg", "type": "background", "paint": { "background-color": "#f4f2ec" } },
                    { "id": "terrain-hillshade", "type": "hillshade", "source": "terrain" },
                    {
                        "id": "building-3d",
                        "type": "fill-extrusion",
                        "source": "vec",
                        "paint": { "fill-extrusion-color": "#d8d3cb", "fill-extrusion-opacity": 0.8, "fill-extrusion-vertical-gradient": true }
                    },
                    { "id": "place-labels", "type": "symbol", "source": "vec" }
                ]
            }"##,
        )
        .unwrap();
        map
    }

    #[test]
    fn daylight_keyframes_parse_into_light_and_sky_properties() {
        let mut map = test_map_with_liberty_like_layers();
        let mut demo = Sunlight::default();
        for hour in [5.5, 6.5, 9.5, 12.5, 16.75, 19.25, 20.0] {
            demo.time_hours = hour;
            map.set_style_root_property("light", &demo.light_json(&demo.daylight(), 0)).unwrap_or_else(|e| {
                panic!("light JSON at {hour}h should parse: {e}");
            });
            map.set_style_root_property("sky", &Sunlight::sky_json(&demo.daylight(), 0)).unwrap_or_else(|e| {
                panic!("sky JSON at {hour}h should parse: {e}");
            });
        }
    }

    fn light(map: &mln_engine::Map) -> json::Value {
        json::parse_str(&map.style().root_property_json("light").unwrap().unwrap()).unwrap()
    }

    fn paint(map: &mln_engine::Map, layer: &str, property: &str) -> json::Value {
        json::parse_str(&map.style().layer_property_json(layer, property).unwrap().unwrap()).unwrap()
    }

    #[test]
    fn light_sliders_keep_manual_intensities_during_animation_until_a_preset_is_selected() {
        let mut map = test_map_with_liberty_like_layers();
        let mut app = App::new();
        app.select_demo(Some("sunlight"), &mut map);
        app.on_style_loaded(&mut map);
        let settings = [
            ("directional_intensity", "intensity", 0.25),
            ("ambient_intensity", "ambient-intensity", 0.75),
            ("ground_mix", GROUND_LIGHTING_MIX, 0.5),
        ];
        for (id, _, value) in settings {
            app.set_control(id, ControlValue::Number(value), &mut map);
        }
        assert_eq!(light(&map)["anchor"], PLANET_LIGHT_ANCHOR);
        app.set_control("viewport_light", ControlValue::Bool(true), &mut map);
        let position = light(&map)["position"].clone();
        app.set_control("animate", ControlValue::Bool(true), &mut map);
        let _ = app.tick(1000.0, &mut map);
        let animated = light(&map);
        assert_ne!(animated["position"], position);
        assert_eq!(animated["anchor"], "viewport");
        let controls = app.snapshot().active.unwrap().controls;
        for (id, property, expected) in settings {
            let slider = controls.iter().find(|control| control.id == id).unwrap();
            let ControlKind::Slider { value, .. } = slider.kind else { panic!("{id} must be a slider") };
            assert_eq!(value, expected);
            assert_eq!(animated[property], expected);
        }

        app.set_control("preset", ControlValue::String("noon".into()), &mut map);
        let noon = light(&map);
        let sample = sample_day(12.5);
        assert!((noon["intensity"].as_f64().unwrap() - sample.sun_intensity).abs() < 1e-5);
        assert!((noon["ambient-intensity"].as_f64().unwrap() - sample.ambient_intensity).abs() < 1e-5);
        assert_eq!(noon[GROUND_LIGHTING_MIX], 0.5);
    }

    #[test]
    fn sunlight_uses_neutral_buildings_and_restores_the_catalog_style() {
        let mut map = test_map_with_liberty_like_layers();
        let original_light = light(&map);
        let original_color = paint(&map, BUILDING_3D_LAYER, "fill-extrusion-color");
        let mut app = App::new();
        let effects = app.select_demo(Some("sunlight"), &mut map);
        app.on_style_loaded(&mut map);
        assert!(effects.iter().any(|e| matches!(e, HostRequest::LoadStyle(StyleLoad::Catalog("liberty-3d")))));
        assert_eq!(light(&map)[GROUND_LIGHTING_MIX], 1.0);
        assert_eq!(paint(&map, TERRAIN_HILLSHADE, "visibility"), "none");
        assert_eq!(paint(&map, BUILDING_3D_LAYER, "fill-extrusion-color"), "rgba(222,222,222,1)");
        assert_eq!(paint(&map, BUILDING_3D_LAYER, "fill-extrusion-opacity").as_f64(), Some(1.0));
        let ao =
            ["fill-extrusion-ambient-occlusion-wall-intensity", "fill-extrusion-ambient-occlusion-ground-intensity"];
        for property in ao {
            let strength = paint(&map, BUILDING_3D_LAYER, property).as_f64().unwrap();
            assert!(strength > 0.0 && strength <= 0.2);
        }
        app.set_control("ambient_occlusion", ControlValue::Bool(false), &mut map);
        for property in ao {
            assert_eq!(paint(&map, BUILDING_3D_LAYER, property).as_f64(), Some(0.0));
        }
        assert_eq!(paint(&map, "place-labels", SYMBOL_LIGHTING_MIX).as_f64(), Some(0.0));
        app.set_control("shade_labels", ControlValue::Bool(true), &mut map);
        app.set_control("ground_mix", ControlValue::Number(0.5), &mut map);
        assert_eq!(paint(&map, "place-labels", SYMBOL_LIGHTING_MIX), 0.5);

        app.set_control("animate", ControlValue::Bool(true), &mut map);
        assert!(app.needs_tick());
        let _ = app.select_demo(None, &mut map);
        assert!(!app.needs_tick());
        assert_eq!(map.style().layer_property_json(TERRAIN_HILLSHADE, "visibility").unwrap(), None);
        let sky = json::parse_str(&map.style().root_property_json("sky").unwrap().unwrap()).unwrap();
        assert_eq!(sky["sky-color"], "rgba(136,198,252,1)");
        assert_eq!(light(&map), original_light);
        assert_eq!(paint(&map, BUILDING_3D_LAYER, "fill-extrusion-color"), original_color);
        assert_eq!(paint(&map, BUILDING_3D_LAYER, "fill-extrusion-vertical-gradient"), true);
        assert!((paint(&map, BUILDING_3D_LAYER, "fill-extrusion-opacity").as_f64().unwrap() - 0.8).abs() < 1e-4);
    }
}
