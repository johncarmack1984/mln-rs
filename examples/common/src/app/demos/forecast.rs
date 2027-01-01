//! A live forecast for the world's large cities, drawn with animated
//! weather icons and a shimmering animated ocean pattern.
//!
//! Weather icons and the ocean fill-pattern come from a portable animated
//! [`mln_plugin::SpritePlugin`] (`forecast`) that renders each requested sprite
//! on demand across every GPU backend. Cities (Natural Earth) and forecast data
//! (Open-Meteo) are fetched at runtime when the showcase opens.

use mln_wire::json;
use mln_wire::json::{Object as JsonMap, Value};
use serde::Deserialize;

use crate::app::{Base, Demo, DemoInfo, HostRequest, Scene, Ui};

pub(crate) mod sprite;

const SOURCE: &str = "app-forecast";
const LAYER: &str = "app-forecast";
const WATER_LAYER: &str = "ocean";
const SPRITE_COLLECTION: &str = "forecast";
const WATER_PATTERN_LOCAL: &str = "water-pattern";
const WATER_PATTERN_ID: &str = "forecast:water-pattern";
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

fn sprite_collection_json() -> Value {
    let assets: JsonMap =
        ICONS.iter().copied().chain([WATER_PATTERN_LOCAL]).map(|name| (name.to_owned(), json!({}))).collect();
    json!({
        "id": SPRITE_COLLECTION,
        "org.maplibre.mlnrs:type": sprite::SPRITE_TYPE,
        "org.maplibre.mlnrs:assets": assets
    })
}

fn icon_ids() -> Vec<String> {
    ICONS.iter().map(|name| format!("{SPRITE_COLLECTION}:{name}")).collect()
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

pub(crate) struct Forecast {
    cities: Vec<(String, f64, f64)>,
    icon_ids: Vec<String>,
    /// The hours of the loaded forecast, as Unix seconds.
    hours: Vec<i64>,
    features: Option<String>,
    attached: bool,
    cities_request: Option<u64>,
    forecast_request: Option<u64>,
    failed: bool,
    hour: usize,
    playing: bool,
    since_hour: f64,
}

impl Default for Forecast {
    fn default() -> Self {
        Self {
            cities: vec![],
            icon_ids: icon_ids(),
            hours: vec![],
            features: None,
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

impl Forecast {
    pub(crate) fn build_style_json() -> String {
        json!({
            "version": 8,
            "name": "Forecast",
            "sprite": [sprite_collection_json()],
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
                    "geometry": { "type": "Point", "coordinates": [*longitude, *latitude] },
                    "properties": { "name": name, "rank": rank, "icons": icons, "degrees": degrees }
                })
            })
            .collect();
        self.features = Some(json!({ "type": "FeatureCollection", "features": features }).to_string());
        self.hours = hours;
        self.hour = 0;
        Some(())
    }

    fn attach(&mut self, cx: &mut Scene<'_>) {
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
                    "icon-image": icon_image_expr(&self.icon_ids, self.hour),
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
    }

    fn show_hour(&mut self, hour: usize, cx: &mut Scene<'_>) {
        if hour == self.hour || hour >= self.hours.len() {
            return;
        }
        self.hour = hour;
        cx.set_layer_property(LAYER, "icon-image", &icon_image_expr(&self.icon_ids, self.hour).to_string());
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

impl Demo for Forecast {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "forecast",
            title: "Forecast",
            icon: "cloud-sun",
            description: "Animated weather icons and ocean waves from a sprite plugin.",
            base: Base::Standalone,
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        if self.hours.is_empty() {
            let status = if self.failed { "The forecast could not be loaded" } else { "Loading the forecast…" };
            ui.stat("status", status);
            return;
        }

        if let Some((hour, cx)) = ui.slider_display(
            "hour",
            "Time",
            self.hour as f64,
            0.0..=(self.hours.len() - 1) as f64,
            1.0,
            self.hour_label(),
        ) {
            self.playing = false;
            self.show_hour(hour.round().max(0.0) as usize, cx);
        }
        if let Some((playing, _)) = ui.play("play", "Play", "Pause", self.playing) {
            self.playing = playing;
            self.since_hour = 0.0;
        }
        ui.stat("credit", "Open-Meteo · Natural Earth");
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        self.cities_request = Some(cx.fetch_json(CITIES_URL));
        cx.emit(HostRequest::SetProjection(None));
        cx.load_json(Self::build_style_json(), true);
        cx.top_down(48.0, 9.0, 3.4);
    }

    fn setup(&mut self, cx: &mut Scene<'_>) {
        self.attached = false;
        self.attach(cx);
    }

    fn on_fetch_result(&mut self, request_id: u64, result: Result<String, String>, cx: &mut Scene<'_>) -> bool {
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

    fn needs_tick(&self) -> bool {
        self.playing && self.hours.len() > 1
    }

    fn tick(&mut self, dt_ms: f64, cx: &mut Scene<'_>) -> bool {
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

    fn close(&mut self, cx: &mut Scene<'_>) {
        if self.attached {
            cx.remove_layer(LAYER);
            cx.remove_source(SOURCE);
        }
    }
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};

    use super::*;
    use crate::app::{App, ControlValue};

    const SAMPLE_CITIES: &str = r#"{
        "type": "FeatureCollection",
        "features": [
            {"type":"Feature","geometry":{"type":"Point","coordinates":[-73.981,40.752]},"properties":{"name":"New York","pop_max":19000000}},
            {"type":"Feature","geometry":{"type":"Point","coordinates":[139.749,35.687]},"properties":{"name":"Tokyo","pop_max":37000000}}
        ]
    }"#;

    fn fetch_effects(effects: &[HostRequest]) -> Vec<(u64, String)> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                HostRequest::FetchJson { request_id, url } => Some((*request_id, url.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn forecast_uses_sprite_collection_and_ticks_only_during_hour_playback() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        map.set_style_json(r#"{"version":8,"sources":{},"layers":[]}"#).unwrap();
        let reader = map.update_reader();

        let mut app = App::new();
        let fetches = fetch_effects(&app.select_demo(Some("forecast"), &mut map));
        let (cities_req, _) = fetches.iter().find(|(_, url)| url == CITIES_URL).unwrap();
        assert_eq!(fetches.len(), 1);
        let _ = app.on_style_loaded(&mut map);
        assert!(!app.needs_tick(), "sprite animation should not require host Demo::tick");

        // Deliver cities -> triggers Open-Meteo request ordered by population.
        let after_cities = app.on_fetch_result(*cities_req, Ok(SAMPLE_CITIES.to_owned()), &mut map);
        let (forecast_req, forecast_url) = fetch_effects(&after_cities).into_iter().next().unwrap();
        assert!(
            forecast_url
                .starts_with("https://api.open-meteo.com/v1/forecast?latitude=35.69,40.75&longitude=139.75,-73.98")
        );

        let body = r#"[
            {"hourly":{"time":[1797408000,1797411600],"temperature_2m":[5.4,6.6],"weather_code":[0,63],"is_day":[1,1]}},
            {"hourly":{"time":[1797408000,1797411600],"temperature_2m":[-2.0,null],"weather_code":[73,73],"is_day":[0,0]}}
        ]"#;
        let _ = app.on_fetch_result(forecast_req, Ok(body.to_owned()), &mut map);
        assert!(!app.needs_tick());
        let first = reader.latest().unwrap();
        assert!(first.parameters.image_frames.is_empty(), "forecast must not push manual image_frames");
        let icon_prop = map.style().layer_property_json(LAYER, "icon-image").unwrap().unwrap();
        assert!(icon_prop.contains("forecast:clear-day"), "expected forecast sprite collection ids: {icon_prop}");

        // Playback ticks the selected forecast hour; pausing stops ticking.
        let _ = app.set_control("play", ControlValue::Trigger, &mut map);
        assert!(app.needs_tick());
        let _ = app.tick(HOUR_SECONDS * 1000.0, &mut map);
        let advanced = reader.latest().unwrap();
        assert!(!std::sync::Arc::ptr_eq(&first.parameters.style, &advanced.parameters.style));
        let _ = app.set_control("play", ControlValue::Trigger, &mut map);
        assert!(!app.needs_tick());

        let _ = app.set_control("hour", ControlValue::Number(0.0), &mut map);
        let rewound = reader.latest().unwrap();
        assert!(!std::sync::Arc::ptr_eq(&advanced.parameters.style, &rewound.parameters.style));
        assert!(rewound.parameters.image_frames.is_empty());
    }

    #[cfg(all(
        not(target_family = "wasm"),
        any(
            feature = "webgpu",
            feature = "vulkan",
            feature = "gl",
            all(feature = "metal", target_os = "macos"),
            all(feature = "d3d12", target_os = "windows"),
        )
    ))]
    #[test]
    fn a_gpu_map_draws_and_animates_forecast_icons_and_ocean_pattern() {
        use std::sync::Arc;
        use std::time::Duration;

        use mln_engine::camera::{CameraOptions, CameraUpdate};
        use mln_engine::map::{MapEvent, MapMode};
        use mln_engine::target::{BackendType, DemandMode, Device, DeviceOptions};
        use mln_engine::{MapTarget, RenderMode};
        use mln_style::bitmap::PremultipliedImage;
        use mln_style::geo::LatLng;
        use mln_style::size::Size;
        use mln_style::time::Instant;
        use parking_lot::{Condvar, Mutex};

        let render_at = |map: &mut mln_engine::Map, time: Instant| -> PremultipliedImage {
            let signal = Arc::new((Mutex::new(false), Condvar::new()));
            let wake_signal = Arc::clone(&signal);
            map.set_waker(Some(Arc::new(move || {
                *wake_signal.0.lock() = true;
                wake_signal.1.notify_one();
            })));
            map.frame_clock().hold(Some(time));
            map.trigger_repaint();
            let mut rendered = false;
            let mut needs_repaint = false;
            for _ in 0..32 {
                map.process_events();
                let _ = map.render(DemandMode::IfChanged).unwrap();
                for event in map.drain_events() {
                    if let MapEvent::RenderFrameFinished(status) = event
                        && status.mode == RenderMode::Full
                    {
                        rendered = true;
                        needs_repaint = status.needs_repaint;
                    }
                }
                if rendered {
                    break;
                }
                let mut woken = signal.0.lock();
                if !*woken && !map.has_pending_update() {
                    signal.1.wait(&mut woken);
                }
                *woken = false;
            }
            map.set_waker(None);
            assert!(rendered, "frame never settled");
            assert!(needs_repaint, "animated forecast sprites should request repaint");
            map.read_pixels().unwrap()
        };

        let size = Size::new(256, 256);
        let backends: &[(&str, BackendType)] = &[
            #[cfg(all(feature = "metal", target_os = "macos"))]
            ("metal", BackendType::Metal),
            #[cfg(feature = "webgpu")]
            ("wgpu", BackendType::WebGPU),
            #[cfg(all(feature = "vulkan", not(all(target_vendor = "apple", not(target_os = "macos")))))]
            ("vulkan", BackendType::Vulkan),
            #[cfg(all(feature = "d3d12", target_os = "windows"))]
            ("d3d12", BackendType::D3D12),
            #[cfg(feature = "gl")]
            ("gl", BackendType::OpenGL),
        ];

        let devices: Vec<(&str, Device)> = backends
            .iter()
            .copied()
            .filter_map(|(name, kind)| Device::with_backend(kind, DeviceOptions::default()).ok().map(|d| (name, d)))
            .collect();
        assert!(!devices.is_empty(), "expected at least one GPU backend");

        let style_json = json!({
            "version": 8,
            "sprite": [sprite_collection_json()],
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
                    "paint": { "fill-color": "#17222f", "fill-pattern": WATER_PATTERN_ID }
                }
            ]
        })
        .to_string();

        let t0 = Instant::now();
        for (backend, device) in devices {
            let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
            let mut map =
                context.create_map(MapOptions { map_mode: MapMode::Continuous, size, ..Default::default() }).unwrap();
            map.frame_clock().hold(Some(t0));
            map.set_target(MapTarget::Offscreen { size, device: Some(device) }).unwrap();
            map.set_style_json(&style_json).unwrap();

            let mut app = App::new();
            let fetches = fetch_effects(&app.select_demo(Some("forecast"), &mut map));
            let (cities_req, _) = fetches.iter().find(|(_, url)| url == CITIES_URL).unwrap();
            let _ = app.on_style_loaded(&mut map);
            let after_cities = app.on_fetch_result(*cities_req, Ok(SAMPLE_CITIES.to_owned()), &mut map);
            let (forecast_req, _) = fetch_effects(&after_cities).into_iter().next().unwrap();
            let body = r#"[{"hourly":{"time":[1797408000],"temperature_2m":[5.4],"weather_code":[63],"is_day":[1]}}]"#;
            let _ = app.on_fetch_result(forecast_req, Ok(body.to_owned()), &mut map);
            map.update_camera(&CameraUpdate {
                camera: CameraOptions {
                    center: LatLng::new(35.69, 139.75).ok(),
                    zoom: Some(3.4),
                    ..Default::default()
                },
                ..Default::default()
            });

            let first = render_at(&mut map, t0);
            let corner_first = [first.data[0], first.data[1], first.data[2], first.data[3]];
            assert_ne!(corner_first, [255, 0, 255, 255], "{backend}: water fill-pattern did not draw (saw background)");
            assert_ne!(
                corner_first,
                [23, 34, 47, 255],
                "{backend}: water drew flat fill-color instead of fill-pattern"
            );
            assert!(
                map.update_reader().latest().unwrap().parameters.image_frames.is_empty(),
                "{backend}: sprite plugin must not require host-pushed image_frames"
            );

            // Center patch contains Tokyo's rain icon (white/gray cloud over dark ocean).
            let patch = |img: &PremultipliedImage| -> Vec<u8> {
                let mut out = Vec::with_capacity(64 * 64 * 4);
                for y in 96..160 {
                    let row = (y * 256 + 96) * 4;
                    out.extend_from_slice(&img.data[row..row + 64 * 4]);
                }
                out
            };
            let center_first = patch(&first);
            assert!(
                center_first.as_chunks::<4>().0.iter().any(|px| px[0] > 160 && px[1] > 160 && px[2] > 160),
                "{backend}: expected bright cloud icon pixels near viewport center"
            );

            let second = render_at(&mut map, t0 + Duration::from_millis(400));
            let top_strip = 256 * 32 * 4;
            assert_ne!(
                &first.data[..top_strip],
                &second.data[..top_strip],
                "{backend}: water fill-pattern did not animate (corner={corner_first:?})"
            );
            assert_ne!(center_first, patch(&second), "{backend}: weather icon did not animate");
        }
    }

    #[test]
    fn a_failed_forecast_says_so() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        let mut app = App::new();
        let fetches = fetch_effects(&app.select_demo(Some("forecast"), &mut map));
        let (cities_req, _) = fetches.iter().find(|(_, url)| url == CITIES_URL).unwrap();
        let _ = app.on_fetch_result(*cities_req, Err("offline".to_owned()), &mut map);
        let controls = app.snapshot().active.unwrap().controls;
        assert_eq!(controls.len(), 1);
        assert!(!app.needs_tick());
    }
}
