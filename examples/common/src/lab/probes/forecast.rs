//! A live forecast for the world's large cities, drawn with animated
//! weather icons and a shimmering animated ocean pattern.
//!
//! Each weather condition and the ocean fill-pattern are dynamic style images
//! rendered on the GPU into one shared RGBA8 texture sheet per frame on
//! whichever backend the map uses (Metal, Vulkan, D3D12, OpenGL/WebGL2, wgpu,
//! or browser WebGPU). Cities (Natural Earth) and forecast data (Open-Meteo)
//! are fetched at runtime when the showcase opens.

use mln_engine::camera::{CameraOptions, CameraUpdate, CameraUpdateMode};
use mln_engine::image::ImageFrame;
use mln_style::bitmap::PremultipliedImage;
use mln_style::geo::LatLng;
use mln_style::image::{StyleImage, StyleImageSource};
use mln_style::size::Size;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::lab::{Control, ControlValue, HostState, LabEffect, Probe, ProbeCx, ProbeMeta, log_err};

mod gpu;

const SOURCE: &str = "lab-forecast";
const LAYER: &str = "lab-forecast";
const WATER_LAYER: &str = "ocean";
const WATER_PATTERN_ID: &str = "forecast-water-pattern";
const SIDE: u16 = gpu::SIDE as u16;
const PIXEL_RATIO: f32 = 2.0;
/// Seconds that each forecast hour stays up during playback.
const HOUR_SECONDS: f64 = 2.0;

const CITIES_URL: &str =
    "https://cdn.jsdelivr.net/gh/nvkelso/natural-earth-vector@v5.1.2/geojson/ne_110m_populated_places_simple.geojson";

const ICONS: [&str; 18] = [
    "clear-day",
    "clear-night",
    "mostly-clear-day",
    "mostly-clear-night",
    "partly-cloudy-day",
    "partly-cloudy-night",
    "overcast",
    "fog",
    "drizzle",
    "rain",
    "sleet",
    "snow",
    "partly-cloudy-day-rain",
    "partly-cloudy-night-rain",
    "partly-cloudy-day-snow",
    "partly-cloudy-night-snow",
    "thunderstorms-rain",
    "thunderstorms-hail",
];

/// The icon name for a WMO weather interpretation code.
fn icon(code: u8, day: bool) -> &'static str {
    let by_sun = |day_icon, night_icon| if day { day_icon } else { night_icon };
    match code {
        0 => by_sun("clear-day", "clear-night"),
        1 => by_sun("mostly-clear-day", "mostly-clear-night"),
        2 => by_sun("partly-cloudy-day", "partly-cloudy-night"),
        45 | 48 => "fog",
        51 | 53 | 55 => "drizzle",
        56 | 57 | 66 | 67 => "sleet",
        61 | 63 | 65 => "rain",
        71 | 73 | 75 | 77 => "snow",
        80..=82 => by_sun("partly-cloudy-day-rain", "partly-cloudy-night-rain"),
        85 | 86 => by_sun("partly-cloudy-day-snow", "partly-cloudy-night-snow"),
        95 => "thunderstorms-rain",
        96 | 99 => "thunderstorms-hail",
        _ => "overcast",
    }
}

#[derive(Deserialize)]
struct PlacesCollection {
    features: Vec<PlaceFeature>,
}

#[derive(Deserialize)]
struct PlaceFeature {
    geometry: Option<PlaceGeometry>,
    properties: PlaceProperties,
}

#[derive(Deserialize)]
struct PlaceGeometry {
    coordinates: [f64; 2],
}

#[derive(Deserialize)]
struct PlaceProperties {
    name: Option<String>,
    pop_max: Option<f64>,
}

/// Parses Natural Earth populated places into `(name, lon, lat)` sorted largest
/// first, with coordinates rounded to two decimal places for the forecast query.
fn parse_cities(body: &str) -> Option<Vec<(String, f64, f64)>> {
    let collection: PlacesCollection = serde_json::from_str(body).ok()?;
    let mut ranked: Vec<(f64, String, f64, f64)> = collection
        .features
        .into_iter()
        .filter_map(|feature| {
            let [lon, lat] = feature.geometry?.coordinates;
            let name = feature.properties.name?;
            let round = |v: f64| (v * 100.0).round() / 100.0;
            Some((feature.properties.pop_max.unwrap_or(0.0), name, round(lon), round(lat)))
        })
        .collect();
    if ranked.is_empty() {
        return None;
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    Some(ranked.into_iter().map(|(_, name, lon, lat)| (name, lon, lat)).collect())
}

#[derive(Deserialize)]
struct Place {
    hourly: Hourly,
}

#[derive(Deserialize)]
struct Hourly {
    time: Vec<i64>,
    temperature_2m: Vec<Option<f64>>,
    weather_code: Vec<Option<u8>>,
    is_day: Vec<Option<u8>>,
}

struct Sheet {
    ids: Vec<String>,
    seconds: f64,
    gpu: Option<gpu::Painter>,
}

impl Sheet {
    fn new() -> Self {
        Self { ids: ICONS.iter().map(|name| format!("forecast-{name}")).collect(), seconds: 0.0, gpu: None }
    }

    fn register(&self, cx: &mut ProbeCx<'_>) {
        let size = Size::new(u32::from(SIDE), u32::from(SIDE));
        for id in self.ids.iter().map(String::as_str).chain([WATER_PATTERN_ID]) {
            let source = StyleImageSource::Dynamic(size);
            if let Ok(image) =
                StyleImage::new(id.to_owned(), source, PIXEL_RATIO, false, vec![], vec![], None, None, None)
            {
                cx.set_style_image(image);
            }
        }
    }

    fn publish(&mut self, cx: &mut ProbeCx<'_>) {
        if !cx.map.style_document_loaded() {
            return;
        }
        if cx.map.device().is_some() {
            if self.gpu.as_ref().is_none_or(|painter| !painter.matches(cx.map)) {
                self.gpu = gpu::Painter::new(cx.map);
            }
            if let Some(frames) = self
                .gpu
                .as_mut()
                .and_then(|painter| painter.render_frames(cx.map, &self.ids, WATER_PATTERN_ID, self.seconds as f32))
            {
                log_err(cx.map.update_style_images(frames));
            }
            return;
        }
        self.gpu = None;

        // Headless fallback only when no GPU target is attached (e.g. unit tests).
        let size = Size::new(u32::from(SIDE), u32::from(SIDE));
        let phase = ((self.seconds * 40.0) as u32 & 0xff) as u8;
        let frames: Vec<_> = self
            .ids
            .iter()
            .map(String::as_str)
            .chain([WATER_PATTERN_ID])
            .enumerate()
            .map(|(i, id)| {
                let mut data = vec![0u8; (size.width * size.height * 4) as usize];
                let pixel = [phase.wrapping_add(i as u8 * 11), 120, 200, 255];
                for chunk in data.as_chunks_mut::<4>().0 {
                    chunk.copy_from_slice(&pixel);
                }
                (id, ImageFrame::pixels(PremultipliedImage::from_vec(size, data)))
            })
            .collect();
        log_err(cx.map.update_style_images(frames));
    }

    fn remove(&mut self, cx: &mut ProbeCx<'_>) {
        for id in self.ids.iter().map(String::as_str).chain([WATER_PATTERN_ID]) {
            cx.remove_style_image(id);
        }
        self.gpu = None;
    }
}

pub(crate) struct ForecastProbe {
    cities: Vec<(String, f64, f64)>,
    sheet: Sheet,
    /// The hours of the loaded forecast, as Unix seconds.
    hours: Vec<i64>,
    features: Option<String>,
    images_registered: bool,
    attached: bool,
    cities_request: Option<u64>,
    forecast_request: Option<u64>,
    failed: bool,
    hour: usize,
    playing: bool,
    since_hour: f64,
}

impl Default for ForecastProbe {
    fn default() -> Self {
        Self {
            cities: vec![],
            sheet: Sheet::new(),
            hours: vec![],
            features: None,
            images_registered: false,
            attached: false,
            cities_request: None,
            forecast_request: None,
            failed: false,
            hour: 0,
            playing: false,
            since_hour: 0.0,
        }
    }
}

impl ForecastProbe {
    pub(crate) fn build_style_json() -> String {
        json!({
            "version": 8,
            "name": "Forecast",
            "glyphs": "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
            "sources": { "earth": { "type": "vector", "url": "https://tiles.openfreemap.org/planet" } },
            "layers": [
                { "id": "land", "type": "background", "paint": { "background-color": "#2c3c4e" } },
                {
                    "id": "ice", "type": "fill", "source": "earth", "source-layer": "landcover",
                    "filter": ["==", "class", "ice"], "paint": { "fill-color": "#3a4b5e" }
                },
                {
                    "id": WATER_LAYER, "type": "fill", "source": "earth", "source-layer": "water",
                    "paint": { "fill-color": "#17222f", "fill-pattern": WATER_PATTERN_ID }
                },
                {
                    "id": "borders", "type": "line", "source": "earth", "source-layer": "boundary",
                    "filter": ["all", ["==", "admin_level", 2], ["!=", "maritime", 1]],
                    "paint": { "line-color": "#465a70", "line-width": 0.8 }
                }
            ]
        })
        .to_string()
    }

    fn forecast_url(&self) -> String {
        let join = |pick: fn(&(String, f64, f64)) -> f64| {
            self.cities.iter().map(|city| pick(city).to_string()).collect::<Vec<_>>().join(",")
        };
        format!(
            "https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}\
             &hourly=temperature_2m,weather_code,is_day&forecast_hours=48&timeformat=unixtime",
            join(|city| city.2),
            join(|city| city.1)
        )
    }

    /// Keeps the forecast as one feature per city carrying all 48 hours, so
    /// switching hours updates only two layout properties.
    fn load_forecast(&mut self, body: &str) -> Option<()> {
        let places: Vec<Place> = serde_json::from_str(body).ok()?;
        let hours = places.first()?.hourly.time.clone();
        let features: Vec<_> = self
            .cities
            .iter()
            .zip(&places)
            .enumerate()
            .filter(|(_, (_, place))| {
                let h = &place.hourly;
                [h.temperature_2m.len(), h.weather_code.len(), h.is_day.len()] == [hours.len(); 3]
            })
            .map(|(rank, ((name, longitude, latitude), place))| {
                let h = &place.hourly;
                let icons: Vec<_> = h
                    .weather_code
                    .iter()
                    .zip(&h.is_day)
                    .map(|(code, day)| {
                        let name = icon(code.unwrap_or(3), day.unwrap_or(1) == 1);
                        ICONS.iter().position(|&icon| icon == name).unwrap_or(0)
                    })
                    .collect();
                let degrees: Vec<_> = h.temperature_2m.iter().map(|t| t.unwrap_or(0.0).round() as i32).collect();
                json!({
                    "type": "Feature",
                    "geometry": { "type": "Point", "coordinates": [longitude, latitude] },
                    "properties": { "name": name, "rank": rank, "icons": icons, "degrees": degrees }
                })
            })
            .collect();
        self.features = Some(json!({ "type": "FeatureCollection", "features": features }).to_string());
        self.hours = hours;
        self.hour = 0;
        Some(())
    }

    fn ensure_images(&mut self, cx: &mut ProbeCx<'_>) {
        if self.images_registered || !cx.map.style_document_loaded() {
            return;
        }
        self.sheet.register(cx);
        self.images_registered = true;
        self.sheet.publish(cx);
    }

    fn attach(&mut self, cx: &mut ProbeCx<'_>) {
        self.ensure_images(cx);
        let Some(features) = &self.features else { return };
        if self.attached || !cx.map.style_document_loaded() {
            return;
        }
        cx.add_source_json(
            SOURCE,
            &format!(r#"{{"type":"geojson","attribution":"Weather data by Open-Meteo.com","data":{features}}}"#),
        );
        cx.add_layer_json(
            &json!({
                "id": LAYER, "source": SOURCE, "type": "symbol",
                "layout": {
                    "icon-image": icon_image_expr(&self.sheet.ids, self.hour),
                    "icon-size": ["interpolate", ["linear"], ["zoom"], 1, 0.55, 5, 0.85],
                    "text-field": text_field_expr(self.hour),
                    "text-font": ["Noto Sans Regular"],
                    "text-size": 12, "text-anchor": "top", "text-offset": [0, 1.5], "text-line-height": 1.15,
                    "symbol-sort-key": ["get", "rank"]
                },
                "paint": { "text-color": "#eef2f6", "text-halo-color": "#1c2836", "text-halo-width": 1.4 }
            })
            .to_string(),
            None,
        );
        self.attached = true;
        self.sheet.publish(cx);
    }

    fn show_hour(&mut self, hour: usize, cx: &mut ProbeCx<'_>) {
        if hour == self.hour || hour >= self.hours.len() {
            return;
        }
        self.hour = hour;
        cx.set_layer_property(LAYER, "icon-image", &icon_image_expr(&self.sheet.ids, self.hour).to_string());
        cx.set_layer_property(LAYER, "text-field", &text_field_expr(self.hour).to_string());
    }

    /// "Wed 14:00 UTC" for the selected hour.
    fn hour_label(&self) -> String {
        let Some(time) = self.hours.get(self.hour) else { return String::new() };
        let day = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"][time.div_euclid(86_400).rem_euclid(7) as usize];
        format!("{day} {:02}:00 UTC", time.rem_euclid(86_400) / 3600)
    }
}

fn icon_image_expr(ids: &[String], hour: usize) -> Value {
    json!(["image", ["at", ["at", hour, ["get", "icons"]], ["literal", ids]]])
}

fn text_field_expr(hour: usize) -> Value {
    json!(["format",
        ["concat", ["to-string", ["at", hour, ["get", "degrees"]]], "°"],
        { "font-scale": 1.3, "text-font": ["literal", ["Noto Sans Bold"]] },
        "\n", {},
        ["get", "name"], {}])
}

impl Probe for ForecastProbe {
    fn meta(&self) -> ProbeMeta {
        ProbeMeta {
            id: "forecast",
            title: "Forecast",
            icon: "cloud-sun",
            description: "Standard symbol icons and fill-pattern water from one GPU texture.",
            needs_tap: false,
            owns_style: true,
        }
    }

    fn controls(&self, _: &HostState) -> Vec<Control> {
        if self.hours.is_empty() {
            let status = if self.failed { "The forecast could not be loaded" } else { "Loading the forecast…" };
            return vec![Control::stat("status", status)];
        }
        vec![
            Control::slider_display(
                "hour",
                "Time",
                self.hour as f64,
                0.0,
                (self.hours.len() - 1) as f64,
                1.0,
                self.hour_label(),
            ),
            Control::play("play", "Play", "Pause", self.playing),
            Control::stat("credit", "Open-Meteo · Natural Earth"),
        ]
    }

    fn activate(&mut self, cx: &mut ProbeCx<'_>) {
        self.cities_request = Some(cx.fetch_json(CITIES_URL));
        cx.emit(LabEffect::SetProjection(None));
        cx.emit(LabEffect::LoadStyleJson { json: Self::build_style_json(), dark: true });
        cx.camera(CameraUpdate {
            mode: CameraUpdateMode::Jump,
            camera: CameraOptions {
                center: LatLng::new(48.0, 9.0).ok(),
                zoom: Some(3.4),
                pitch: Some(0.0),
                bearing: Some(0.0),
                ..Default::default()
            },
            ..Default::default()
        });
    }

    fn on_style_loaded(&mut self, cx: &mut ProbeCx<'_>) {
        self.images_registered = false;
        self.attached = false;
        self.attach(cx);
    }

    fn on_fetch_result(&mut self, request_id: u64, result: Result<String, String>, cx: &mut ProbeCx<'_>) -> bool {
        if self.cities_request == Some(request_id) {
            self.cities_request = None;
            if let Some(cities) = result.ok().and_then(|body| parse_cities(&body)) {
                self.cities = cities;
                self.forecast_request = Some(cx.fetch_json(self.forecast_url()));
            } else {
                self.failed = true;
            }
            return true;
        }
        if self.forecast_request == Some(request_id) {
            self.forecast_request = None;
            self.failed = result.ok().and_then(|body| self.load_forecast(&body)).is_none();
            self.attach(cx);
            return true;
        }
        false
    }

    fn on_control(&mut self, id: &str, value: ControlValue, cx: &mut ProbeCx<'_>) {
        match (id, value) {
            ("play", ControlValue::Trigger | ControlValue::Bool(_)) => {
                self.playing = !self.playing;
                self.since_hour = 0.0;
            }
            ("hour", ControlValue::Number(hour)) => {
                self.playing = false;
                self.show_hour(hour.round().max(0.0) as usize, cx);
            }
            _ => {}
        }
    }

    fn needs_tick(&self) -> bool {
        self.images_registered && !self.failed
    }

    fn tick(&mut self, dt_ms: f64, cx: &mut ProbeCx<'_>) -> bool {
        self.sheet.seconds += dt_ms / 1000.0;
        if self.images_registered {
            self.sheet.publish(cx);
        }
        if self.playing && self.hours.len() > 1 {
            self.since_hour += dt_ms / 1000.0;
            if self.since_hour >= HOUR_SECONDS {
                let steps = (self.since_hour / HOUR_SECONDS) as usize;
                self.since_hour %= HOUR_SECONDS;
                self.show_hour((self.hour + steps) % self.hours.len(), cx);
                return true;
            }
        }
        false
    }

    fn deactivate(&mut self, cx: &mut ProbeCx<'_>) {
        self.cities_request = None;
        self.forecast_request = None;
        if self.attached {
            cx.remove_layer(LAYER);
            cx.remove_source(SOURCE);
        }
        if self.images_registered {
            self.sheet.remove(cx);
        }
        self.cities.clear();
        self.hours.clear();
        self.features = None;
        self.images_registered = false;
        self.attached = false;
        self.failed = false;
        self.hour = 0;
        self.playing = false;
        self.since_hour = 0.0;
        cx.emit(LabEffect::RestoreCatalogStyle);
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};

    use super::*;
    use crate::lab::Lab;

    const SAMPLE_CITIES: &str = r#"{
        "type": "FeatureCollection",
        "features": [
            {"type":"Feature","geometry":{"type":"Point","coordinates":[-73.981,40.752]},"properties":{"name":"New York","pop_max":19000000}},
            {"type":"Feature","geometry":{"type":"Point","coordinates":[139.749,35.687]},"properties":{"name":"Tokyo","pop_max":37000000}}
        ]
    }"#;

    fn fetch_effects(effects: &[LabEffect]) -> Vec<(u64, String)> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                LabEffect::FetchJson { request_id, url } => Some((*request_id, url.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn forecast_publishes_dynamic_frames_without_editing_the_style() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        map.set_style_json(r#"{"version":8,"sources":{},"layers":[]}"#).unwrap();
        let reader = map.update_reader();

        let mut lab = Lab::new();
        let fetches = fetch_effects(&lab.select_probe(Some("forecast"), &mut map));
        let (cities_req, _) = fetches.iter().find(|(_, url)| url == CITIES_URL).unwrap();
        assert_eq!(fetches.len(), 1);
        let _ = lab.on_style_loaded(&mut map);
        assert!(lab.needs_tick());

        // Deliver cities -> triggers Open-Meteo request ordered by population.
        let after_cities = lab.on_fetch_result(*cities_req, Ok(SAMPLE_CITIES.to_owned()), &mut map);
        let (forecast_req, forecast_url) = fetch_effects(&after_cities).into_iter().next().unwrap();
        assert!(
            forecast_url
                .starts_with("https://api.open-meteo.com/v1/forecast?latitude=35.69,40.75&longitude=139.75,-73.98")
        );

        let body = r#"[
            {"hourly":{"time":[1797408000,1797411600],"temperature_2m":[5.4,6.6],"weather_code":[0,63],"is_day":[1,1]}},
            {"hourly":{"time":[1797408000,1797411600],"temperature_2m":[-2.0,null],"weather_code":[73,73],"is_day":[0,0]}}
        ]"#;
        let _ = lab.on_fetch_result(forecast_req, Ok(body.to_owned()), &mut map);
        assert!(lab.needs_tick());
        let first = reader.latest().unwrap();
        assert_eq!(first.parameters.image_frames.len(), ICONS.len() + 1);

        let _ = lab.tick(100.0, &mut map);
        let moved = reader.latest().unwrap();
        assert!(std::sync::Arc::ptr_eq(&first.parameters.style, &moved.parameters.style));
        assert_ne!(first.generation, moved.generation);

        let _ = lab.set_control("hour", ControlValue::Number(1.0), &mut map);
        let next_hour = reader.latest().unwrap();
        assert!(!std::sync::Arc::ptr_eq(&moved.parameters.style, &next_hour.parameters.style));
        assert_eq!(next_hour.parameters.image_frames.len(), ICONS.len() + 1);
    }

    #[cfg(all(
        not(target_family = "wasm"),
        any(feature = "webgpu", feature = "vulkan", feature = "gl", all(feature = "metal", target_os = "macos"))
    ))]
    #[test]
    fn a_gpu_map_draws_the_icons_and_pattern_from_one_shared_texture() {
        use mln_engine::MapTarget;
        use mln_engine::map::MapMode;
        use mln_engine::target::Device;

        let size = Size::new(256, 256);
        let mut devices: Vec<(&str, Device)> = Vec::new();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Ok(dev) = mln_mtl::Device::new(None) {
            devices.push(("metal", Device::Metal(dev)));
        }
        #[cfg(feature = "webgpu")]
        if let Ok(dev) = mln_wgpu::Device::new(None) {
            devices.push(("wgpu", Device::WebGpu(dev)));
        }
        #[cfg(all(feature = "vulkan", not(all(target_vendor = "apple", not(target_os = "macos")))))]
        if let Ok(dev) = mln_vulkan::Device::new(None) {
            devices.push(("vulkan", Device::Vulkan(dev)));
        }
        #[cfg(feature = "gl")]
        if let Ok(dev) = mln_gl::Device::with_options(mln_gl::DeviceOptions::default()) {
            devices.push(("gl", Device::Gl(dev)));
        }
        assert!(!devices.is_empty(), "expected at least one GPU backend");

        for (backend, device) in devices {
            let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
            let mut map =
                context.create_map(MapOptions { map_mode: MapMode::Static, size, ..Default::default() }).unwrap();
            map.set_target(MapTarget::Offscreen { size, device: Some(device) }).unwrap();
            map.set_style_json(
                r##"{
                    "version": 8,
                    "sources": {
                        "ocean": {
                            "type": "geojson",
                            "data": {
                                "type": "Feature",
                                "geometry": {
                                    "type": "Polygon",
                                    "coordinates": [[[-180, -85], [180, -85], [180, 85], [-180, 85], [-180, -85]]]
                                }
                            }
                        }
                    },
                    "layers": [
                        { "id": "land", "type": "background", "paint": { "background-color": "#ff00ff" } },
                        {
                            "id": "water", "type": "fill", "source": "ocean",
                            "paint": { "fill-color": "#17222f", "fill-pattern": "forecast-water-pattern" }
                        }
                    ]
                }"##,
            )
            .unwrap();
            let mut lab = Lab::new();
            let fetches = fetch_effects(&lab.select_probe(Some("forecast"), &mut map));
            let (cities_req, _) = fetches.iter().find(|(_, url)| url == CITIES_URL).unwrap();
            let _ = lab.on_style_loaded(&mut map);
            let after_cities = lab.on_fetch_result(*cities_req, Ok(SAMPLE_CITIES.to_owned()), &mut map);
            let (forecast_req, _) = fetch_effects(&after_cities).into_iter().next().unwrap();
            let body = r#"[{"hourly":{"time":[1797408000],"temperature_2m":[5.4],"weather_code":[63],"is_day":[1]}}]"#;
            let _ = lab.on_fetch_result(forecast_req, Ok(body.to_owned()), &mut map);
            map.update_camera(&CameraUpdate {
                camera: CameraOptions {
                    center: LatLng::new(35.69, 139.75).ok(),
                    zoom: Some(3.4),
                    ..Default::default()
                },
                ..Default::default()
            });

            let first = map.render_still().unwrap();
            let corner_first = [first.data[0], first.data[1], first.data[2], first.data[3]];
            assert_ne!(corner_first, [255, 0, 255, 255], "{backend}: water fill-pattern did not draw (saw background)");
            assert_ne!(
                corner_first,
                [23, 34, 47, 255],
                "{backend}: water drew flat fill-color instead of fill-pattern"
            );
            let update = map.update_reader().latest().unwrap();
            let mut sources = update.parameters.image_frames.values().map(|frame| match &**frame {
                ImageFrame::Texture { source, .. } => Some(source),
                ImageFrame::Pixels(_) => None,
            });
            assert_eq!(update.parameters.image_frames.len(), ICONS.len() + 1, "{backend}");
            let head = sources.next().flatten().unwrap_or_else(|| panic!("{backend}: expected GPU texture frame"));
            assert!(
                sources.all(|source| source.is_some_and(|s| s.ptr_eq(head))),
                "{backend}: frames must share texture"
            );

            let _ = lab.tick(400.0, &mut map);
            let second = map.render_still().unwrap();
            let top_strip = 256 * 32 * 4;
            assert_ne!(
                &first.data[..top_strip],
                &second.data[..top_strip],
                "{backend}: water fill-pattern did not animate (corner={corner_first:?})"
            );
            assert_ne!(first.data, second.data, "{backend}: animation did not change frame");
        }
    }

    #[test]
    fn a_failed_forecast_says_so() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        let mut lab = Lab::new();
        let fetches = fetch_effects(&lab.select_probe(Some("forecast"), &mut map));
        let (cities_req, _) = fetches.iter().find(|(_, url)| url == CITIES_URL).unwrap();
        let _ = lab.on_fetch_result(*cities_req, Err("offline".to_owned()), &mut map);
        let controls = lab.snapshot().active.unwrap().controls;
        assert_eq!(controls.len(), 1);
        assert!(!lab.needs_tick());
    }
}
